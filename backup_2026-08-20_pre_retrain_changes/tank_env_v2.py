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
  error: promote on a settled FINAL-goal arrival, demote on collision, hold
  on timeout. Read skill by mean_level, never by the training collision rate
  - promote/demote curricula equilibrate where success equals failure BY
  DESIGN (CLAUDE.md section 5).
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
from sim.tank_task import OBS_DIM, TankTask      # noqa: E402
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
                 freeze_curriculum: bool = False):
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        self.num_actions = 2
        self.max_episode_length = int(episode_steps)
        self.cfg = {
            "obs_dim": OBS_DIM,
            "n_cells": n_cells,
            "episode_steps": episode_steps,
            "seed": seed,
            "v_max": S.V_MAX, "w_max": S.W_MAX, "v_min": S.V_MIN,
        }
        self.freeze_curriculum = bool(freeze_curriculum)

        self.task = TankTask(num_envs, n_cells=n_cells, res=S.GRID_RES_M,
                             device=device, seed=seed,
                             episode_steps=episode_steps)

        # episode statistics, accumulated between logs
        z = lambda: torch.zeros(self.num_envs, dtype=torch.float32,
                                device=self.device)
        self._ep_rew = z()
        self._obs = None

        lv = torch.full((self.num_envs,), int(start_level), dtype=torch.long,
                        device=self.device)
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

        collision = info["collision"]
        timeout = info["timeout"]
        # a settled arrival at the FINAL goal is the only success; the task
        # computes this against its own goal index, so a settled intermediate
        # goal on a timeout step cannot masquerade as one
        # `collision` is now "bumped something this step", which is no longer
        # terminal; `stuck` is the terminal wedged-for-2-seconds case. An
        # episode that ends by arriving is still a success even if the tank
        # scraped something on the way, but a wedged one never is.
        success = info["success"] & ~info["stuck"]

        self._ep_rew += rew

        log: dict[str, torch.Tensor | float] = {}
        for k, v in info["terms"].items():
            log[f"Reward / {k}"] = v.mean()
        log["Curriculum / mean_level"] = self.task.level.float().mean()

        done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_idx.numel():
            n_done = float(done_idx.numel())
            log["Episode / success_rate"] = float(success.sum()) / n_done
            log["Episode / collision_rate"] = float(collision.sum()) / n_done
            log["Episode / timeout_rate"] = \
                float((timeout & ~success).sum()) / n_done
            log["Episode / goals_reached"] = \
                info["reached"][done_idx].float().mean()
            log["Episode / reward_sum"] = self._ep_rew[done_idx].mean()
            self._ep_rew[done_idx] = 0.0

            # CURRICULUM: promote on EACH GOAL reached, demote on collision.
            #
            # Promoting only on full-route success (all 3-5 goals settled
            # inside one 30 s episode) is effectively unreachable - a route
            # is 6-15 m of driving plus turns and settles, against 9.3 m of
            # travel budget - so success_rate stays 0.0000, mean_level never
            # leaves 0, and the whole L.6 curriculum is inert. That is
            # exactly what the first 4096-env run showed for 66 iterations.
            # CLAUDE.md section 4 records the rule that actually worked:
            # "promote on each goal, demote on each collision".
            lv = self.task.level[done_idx]
            if not self.freeze_curriculum:
                lv = (lv + info["reached"][done_idx]
                      - collision[done_idx].long()).clamp(0, N_LEVELS - 1)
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
