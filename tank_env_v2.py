"""tank_env_v2.py - rsl_rl 3.0 VecEnv wrapper around the analytic TankTask.

Decision D1 deleted the PhysX body, so there is no DirectRLEnv, no USD and no
AppLauncher here: the environment IS `sim/tank_task.py`, batched pure torch on
the GPU, and this file only adapts it to the interface `OnPolicyRunner`
expects (verified against the installed rsl_rl 3.0.1 source):

    get_observations() -> TensorDict            step() -> (TensorDict,
    num_envs / num_actions / max_episode_length     rewards, dones, extras)
    episode_length_buf / device / cfg           extras["time_outs"], ["log"]

WHAT THE WRAPPER OWNS (and TankTask deliberately does not):

- AUTO-RESET. rsl_rl never calls reset(); done environments must come back
  reborn inside step(), and the observation returned for them must be the
  POST-reset one, because the runner feeds it straight to the next act().
- THE CURRICULUM (plan L.6). Per-env level 0..7 over room complexity and map
  error: promote at most +1 per episode that reached a goal, demote -1 on
  any episode that bumped something, hold on a clean timeout. Read skill by
  mean_level, never by the training bump rate - promote/demote curricula
  equilibrate where success equals failure BY DESIGN (CLAUDE.md section 5).
- TIMEOUT BOOKKEEPING. A timeout is a truncation, not a failure: it goes out
  in extras["time_outs"] so PPO bootstraps the cut-off future instead of
  pricing it at zero.

Run under isaaclab.bat's python (needs rsl_rl + tensordict); the sim/ package
itself stays importable under plain python.
"""

from __future__ import annotations

import os
import sys

import torch
from tensordict import TensorDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import tank_spec_sim as S               # noqa: E402
from sim.tank_task import N_ACT, OBS_DIM, TankTask  # noqa: E402
from sim import world_gen                        # noqa: E402
from sim.world_gen import N_LEVELS               # noqa: E402


class TankVecEnv:
    """TankTask -> rsl_rl 3.0 VecEnv. One instance owns all environments."""

    def __init__(self,
                 num_envs: int,
                 device: str = "cuda:0",
                 n_cells: int = 160,
                 episode_steps: int = S.EPISODE_STEPS,
                 seed: int = 42,
                 start_level: int = 0,
                 max_level: int = N_LEVELS - 1,
                 freeze_curriculum: bool = False):
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        # DERIVED. 2 with the gimbal off, 4 with it on, and rsl_rl sizes
        # the actor's output layer and the action-noise vector from this, so
        # a stale literal here would build a 2-output network for a 4-action
        # task without a word.
        self.num_actions = N_ACT
        self.max_episode_length = int(episode_steps)
        self.cfg = {
            "obs_dim": OBS_DIM,
            "n_cells": n_cells,
            "episode_steps": episode_steps,
            "seed": seed,
            "v_max": S.V_MAX, "w_max": S.W_MAX, "v_min": S.V_MIN,
        }
        self.freeze_curriculum = bool(freeze_curriculum)
        # THE CURRICULUM CEILING. Levels are CUMULATIVE (world_gen's ladder:
        # each contains every level below it), so capping at 4 is not
        # "training on less" - a level-4 room has the perimeter, the doorway,
        # the wall clutter, the alcove AND the thin obstacles. What it drops
        # is level 5's dynamic obstacles and 6/7's map lies, which inherit
        # the movers.
        #
        # WHY A CEILING AT ALL. The promote/demote rule is +1 for reaching
        # ANY of 3-5 goals and -1 for bumping anything, and those are wildly
        # unequal: reaching one goal happens in ~85% of episodes at every
        # level, while a whole 60 s episode without touching anything is
        # hard. So promotion is nearly free and the level runs up until the
        # BUMP RATE rises to meet it. Measured: model_1300's run parked at
        # mean_level 6.5 with a 77% bump rate (CLAUDE.md 15.1), while frozen
        # grading of model_1999 meets the contact bar at level 3 and misses
        # at level 4 (CLAUDE.md 18). Two independent measurements about
        # three levels apart.
        #
        # With the ceiling at 4 the same rule parks the fleet AT the ceiling
        # instead, and the equilibrium bump rate becomes level 4's ~22%
        # rather than level 6's ~78%. The rule itself is untouched, which is
        # the point: one explicit number beats a re-tuned feedback law.
        self.max_level = max(0, min(int(max_level), N_LEVELS - 1))

        self.task = TankTask(num_envs, n_cells=n_cells, res=S.GRID_RES_M,
                             device=device, seed=seed,
                             episode_steps=episode_steps)

        # episode statistics, accumulated between logs
        z = lambda: torch.zeros(self.num_envs, dtype=torch.float32,
                                device=self.device)
        self._ep_rew = z()
        self._obs = None

        lv = torch.full((self.num_envs,),
                        min(int(start_level), self.max_level),
                        dtype=torch.long, device=self.device)
        self.task.reset_idx(torch.arange(self.num_envs, device=self.device),
                            level=lv)
        self._obs = self.task.observations()

    # --------------------------------------------------------- rsl_rl needs

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.task.steps

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        # the runner assigns random initial lengths (init_at_random_ep_len)
        self.task.steps[:] = value.to(self.task.steps.device,
                                      self.task.steps.dtype)

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self._obs}, batch_size=[self.num_envs])

    # ---------------------------------------------------------------- step

    def step(self, actions: torch.Tensor
             ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        obs, rew, done, info = self.task.step(actions.to(self.device))

        # `bumped` is "entered contact at least once this episode" - the
        # flag the curriculum demotes on. The old demotion read `collision`
        # (entered-contact on the DONE step), which is near-permanently
        # False now that contact is not terminal: a stuck episode entered
        # contact 500 steps earlier, and a success or timeout almost never
        # coincides with a fresh bump. mean_level was a one-way ratchet
        # (aug20night 2.1) - CLAUDE.md 12.4 biting a second time: the reward
        # was repriced when termination changed, the curriculum was not.
        bumped = info["bumped"]
        timeout = info["timeout"]
        # a settled arrival at the FINAL goal is the only success; the task
        # computes this against its own goal index, so a settled intermediate
        # goal on a timeout step cannot masquerade as one
        # An episode that ends by arriving is still a success even if the
        # tank scraped something on the way, but a wedged one never is.
        success = info["success"] & ~info["stuck"]

        self._ep_rew += rew

        log: dict[str, torch.Tensor | float] = {}
        for k, v in info["terms"].items():
            log[f"Reward / {k}"] = v.mean()
        log["Curriculum / mean_level"] = self.task.level.float().mean()
        # A run that cannot say what ceiling it trained under cannot be
        # compared with one that had a different ceiling - the mistake 17.3
        # records about vsrc, applied to the curriculum.
        log["Curriculum / max_level"] = float(self.max_level)
        # ROOM SIZE, for the same reason max_level is here: two runs at
        # different room sizes produce checkpoints that look identical from
        # the outside. Read from world_gen rather than stored, so it reports
        # what the generator ACTUALLY used - a caller that set the module
        # constants directly is recorded too, not just one that passed the
        # train_v2 flags.
        log["Curriculum / room_min_m"] = float(world_gen.ROOM_MIN_M)
        log["Curriculum / room_max_m"] = float(world_gen.ROOM_MAX_M)
        # THE GIMBAL MODE, for the identical reason max_level and the room
        # size are here (CLAUDE.md 25.5): a run trained with the gimbal
        # scripted and one trained with it learned produce checkpoints that
        # are IDENTICAL FROM THE OUTSIDE - same OBS_DIM, same action width,
        # same file name - and nothing else in the run folder would say
        # which was which. Logged as the index into S.GIMBAL_MODES, because
        # tensorboard takes scalars and not strings.
        log["Curriculum / gimbal_mode"] = float(
            S.GIMBAL_MODES.index(S.gimbal_mode()))
        # WHICH GIMBAL DID THIS RUN TRAIN AGAINST. 1.0 means the bench file
        # was loaded, 0.0 means placeholders - and until 2026-09-08 it was
        # always 0.0, because only the control node ever called
        # `load_calibration`. The sweep period differs by 1.55x between the
        # two, so a run that cannot say which it used cannot be compared with
        # one that used the other. CLAUDE.md 17.3's `vsrc` lesson: a log that
        # cannot name its own contract is how a fault survives for months.
        import gimbal as _GBL
        log["Curriculum / gimbal_limits_measured"] = float(
            bool(_GBL.LIMITS_MEASURED))
        log["Curriculum / gimbal_pan_rate_dps"] = float(_GBL.MAX_PAN_RATE_DPS)

        done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_idx.numel():
            n_done = float(done_idx.numel())
            log["Episode / success_rate"] = float(success.sum()) / n_done
            log["Episode / bump_rate"] = \
                float(bumped[done_idx].sum()) / n_done
            log["Episode / timeout_rate"] = \
                float((timeout & ~success).sum()) / n_done
            log["Episode / goals_reached"] = \
                info["reached"][done_idx].float().mean()
            log["Episode / reward_sum"] = self._ep_rew[done_idx].mean()
            self._ep_rew[done_idx] = 0.0

            # CURRICULUM, repriced 2026-08-20 (aug20night 2.1, chnages.md 4):
            # promote AT MOST +1 per episode that reached a goal, demote -1
            # on any episode that BUMPED anything. The old rule promoted by
            # the whole goal count (up to +5) and demoted on a flag that had
            # become near-permanently False, so mean_level ratcheted upward
            # faster than skill and read as level-5 competence that did not
            # exist. Promote-only-on-full-route stays wrong for the original
            # reason: it is effectively unreachable early and the curriculum
            # goes inert.
            lv = self.task.level[done_idx]
            if not self.freeze_curriculum:
                lv = (lv + (info["reached"][done_idx] > 0).long()
                      - bumped[done_idx].long()).clamp(0, self.max_level)
            self.task.reset_idx(done_idx, level=lv)
            # the runner feeds this observation to the next act(), so done
            # envs must already show their post-reset world
            obs = self.task.observations()

        self._obs = obs
        td = TensorDict({"policy": obs}, batch_size=[self.num_envs])
        extras = {"time_outs": timeout.float(), "log": log}
        return td, rew, done, extras

    # ------------------------------------------------------------- optional

    def reset(self):
        idx = torch.arange(self.num_envs, device=self.device)
        self.task.reset_idx(idx)
        self._obs = self.task.observations()
        return self.get_observations()

    def close(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"TankVecEnv({self.num_envs} envs on {self.device}, {self.task!r})"


__all__ = ["TankVecEnv"]
