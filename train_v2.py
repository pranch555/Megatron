"""train_v2.py - PPO training for the single flat policy (rsl_rl 3.0).

Run FROM C:/IsaacLab so isaaclab.bat resolves. No AppLauncher: the body is
analytic (decision D1), so nothing here needs Isaac Sim - isaaclab.bat is
used purely for its python environment (torch + CUDA + rsl_rl + tensordict).

  Sanity gate (MANDATORY before any long run, ~2 minutes):
    .\\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 64 --max_iterations 200

  Full headless run:
    .\\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 2000

  Resume (--max_iterations then means ADDITIONAL iterations):
    .\\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 800 ^
        --resume_ckpt checkpoints/2026-08-30_15-40-11/model_4000.pt

Checkpoints land in <log_root>/<timestamp>/model_*.pt every 100 iterations.
TensorBoard:
    .\\isaaclab.bat -p -m tensorboard.main --logdir C:/IsaacLab/logs/tank_v2

ON GOOGLE COLAB (see colab_setup.md) nothing needs isaaclab.bat either - only
torch, rsl-rl-lib==3.0.1 and tensordict:

    !python /content/Megatron/train_v2.py --num_envs 64 --max_iterations 200
    !python /content/Megatron/train_v2.py --num_envs 4096 --max_iterations 2000

`--log_root` now DEFAULTS TO AUTO, so the same command is correct on both
machines: see default_log_root() below for the resolution order. Windows is
unchanged, Colab writes to the mounted Drive, anything else writes to
<repo>/logs/tank_v2.

The recipe is RETRAIN_PLAN section N with the 2026-08-20 12.5 Hz rescale:
[128,128,64] ELU, entropy_coef 0.0 with a MIN_NOISE_STD 0.15 floor clamped
after every update, lr 5e-4 adaptive at desired_kl 0.01, gamma 0.99 and lam
0.88 IN 80 ms POLICY STEPS (see the note in make_train_cfg), 5 epochs, 4
minibatches, 24 steps per env. Run 1 proved the floor is mandatory; run 2
proved exploration was never the constraint.

Read the training, in order of importance:
  Curriculum / mean_level     THE skill meter. Success ~ failure at any skill
                              level is BY DESIGN of a promote/demote
                              curriculum; never read the collision rate.
  Policy/mean_noise_std       must sit at or above 0.15; at 0.15 exactly is
                              the floor doing its job, not a bug.
  Episode / goals_reached     multi-goal episodes: 3 to 5 is a full route.
  Reward / progress           the geodesic term; should go positive early.
"""

import argparse
import datetime
import math
import os
import sys

# rsl_rl opens a tensorboard SummaryWriter, and torch's writer probes for
# tensorflow purely to decide whether tf.io.gfile has a join() - a GCS path
# helper that is never used when logging to a local directory or a Drive
# mount. If tensorflow IS installed but broken, that probe raises something
# other than ImportError and tensorboard's fallback does not catch it, so the
# run dies. Measured 2026-08-22 on macOS: tensorflow built against NumPy 1.x
# under NumPy 2.2.6, "`np.complex_` was removed in the NumPy 2.0 release".
#
# It dies inside runner.learn(), which is AFTER every environment is built, so
# at 4096 envs this burns the whole startup before failing - the same shape as
# the CLAUDE.md 12.5 note about a missing tensorboard killing a run late.
# Colab ships tensorflow preinstalled and its numpy pin drifts, so this is not
# only a local problem. Hiding the module makes the probe raise ImportError,
# which tensorboard handles by using its own no-tf path.
sys.modules.setdefault("tensorflow", None)

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rsl_rl.runners import OnPolicyRunner

from sim import tank_spec_sim as S
from sim import world_gen
from sim.world_gen import N_LEVELS
# The one spelling of the key a checkpoint records its own contract under.
# `tank_api` is standard library only, so this costs the training machine
# nothing, and it is the module `control_node_v3` - the READER, which cannot
# import this file because it has no rsl_rl - already imports.
from tank_api import CKPT_META_KEY

# `from tank_env_v2 import TankVecEnv` USED TO LIVE HERE AND CANNOT ANY MORE.
# `sim/tank_task.py` DERIVES OBS_DIM, N_ACT and PRICED_ACT from the gimbal
# flags AT IMPORT, because they are the observation and action contract, so
# `--gimbal` has to be applied before anything pulls the task in. Importing
# it inside main() after `configure_gimbal` is what makes the flag mean
# something; leaving it up here would have made `--gimbal learned` train a
# 2-action policy while logging that it was 4, which is CLAUDE.md 18.1's
# silent stale default with a different costume. `configure_gimbal` REFUSES
# if it is called too late, so getting this wrong fails loudly rather than
# training for thirty hours on the wrong contract.

# Exploration floor - the run 1 lesson. With entropy_coef 0 the learned std
# annealed to ~0 by iteration 1000 and learning stalled. The floor keeps
# meaningful variation flowing through the advantage estimates; play and
# eval are unaffected because they use the deterministic mean action.
MIN_NOISE_STD = 0.15

HERE = os.path.dirname(os.path.abspath(__file__))

# Where a Drive mount shows up on Colab. Checkpoints written here survive the
# runtime being recycled, which is the whole point: a Colab session can vanish
# mid-run and everything on the local disk goes with it.
COLAB_DRIVE = "/content/drive/MyDrive"
COLAB_LOG_ROOT = os.path.join(COLAB_DRIVE, "tank_rl", "logs", "tank_v2")
WINDOWS_LOG_ROOT = "C:/IsaacLab/logs/tank_v2"


def default_log_root() -> str:
    """Pick a log root for whatever machine this is, in priority order.

      1. $TANK_LOG_ROOT, if set - the manual override, no detection involved
      2. C:/IsaacLab/logs/tank_v2 when C:/IsaacLab/logs exists. The Windows
         training machine keeps behaving exactly as before.
      3. /content/drive/MyDrive/tank_rl/logs/tank_v2 when Drive is mounted.
         Colab, checkpoints landing somewhere that outlives the runtime.
      4. <repo>/logs/tank_v2 otherwise.

    Note the Colab branch requires the Drive mount to already exist. Mount it
    BEFORE starting training, or the run silently logs to the local disk and
    a disconnect takes the checkpoints with it.
    """
    override = os.environ.get("TANK_LOG_ROOT", "").strip()
    if override:
        return override
    if os.path.isdir("C:/IsaacLab/logs"):
        return WINDOWS_LOG_ROOT
    if os.path.isdir(COLAB_DRIVE):
        return COLAB_LOG_ROOT
    return os.path.join(HERE, "logs", "tank_v2")


def install_noise_floor(runner: OnPolicyRunner, min_std: float) -> None:
    """Clamp the policy's action noise std after every PPO update.

    Handles both rsl_rl parameter layouts, `std` (sigma directly, the 3.0.1
    default) and `log_std`. Raises if neither is found, because a silently
    missing floor would reproduce the run 1 collapse.
    """
    ac = getattr(runner.alg, "policy", None) or getattr(
        runner.alg, "actor_critic", None)
    if ac is None:
        raise RuntimeError("install_noise_floor: no actor-critic on "
                           "runner.alg (.policy / .actor_critic)")

    if isinstance(getattr(ac, "std", None), torch.nn.Parameter):
        param, floor, kind = ac.std, min_std, "std"
    elif isinstance(getattr(ac, "log_std", None), torch.nn.Parameter):
        param, floor, kind = ac.log_std, math.log(min_std), "log_std"
    else:
        raise RuntimeError("install_noise_floor: actor-critic has neither "
                           ".std nor .log_std as nn.Parameter")

    orig_update = runner.alg.update

    def update_with_floor(*args, **kwargs):
        out = orig_update(*args, **kwargs)
        with torch.no_grad():
            param.data.clamp_(min=floor)
        return out

    runner.alg.update = update_with_floor
    print(f"[tank_v2] noise floor active: {kind} clamped to min sigma {min_std}")


# `env` is a tank_env_v2.TankVecEnv; the annotation is a STRING because
# that class can only be imported after --gimbal has been applied, and a
# module-level annotation would evaluate it at import time.
def install_iteration_hook(runner: OnPolicyRunner, env: "TankVecEnv") -> None:
    """Tell the task which iteration it is, so the bootstrap forward bonus
    (tank_task.W_BOOT_FORWARD) can decay. Piggybacks on alg.update, which
    runs exactly once per learning iteration. Resume: the runner restores
    current_learning_iteration from the checkpoint, so the decay resumes
    where it left off rather than restarting the bonus."""
    orig_update = runner.alg.update
    state = {"n": int(getattr(runner, "current_learning_iteration", 0))}

    def update_and_count(*args, **kwargs):
        out = orig_update(*args, **kwargs)
        state["n"] += 1
        env.task.set_iteration(state["n"])
        return out

    runner.alg.update = update_and_count
    env.task.set_iteration(state["n"])
    print(f"[tank_v2] bootstrap forward bonus active from iteration {state['n']}, "
          f"decays to 0 at {__import__('sim.tank_task', fromlist=['BOOT_ITERS']).BOOT_ITERS}")


def install_run_metadata(runner: OnPolicyRunner, meta: dict) -> None:
    """Write this run's CONTRACT into every checkpoint the runner saves.

    THE PROBLEM IT SOLVES, and it is CLAUDE.md 18.1 pointed at a contract
    instead of a path. `--gimbal scripted` and `--gimbal learned` produce
    checkpoints of IDENTICAL shape - 263 observation dims and 4 actions,
    deliberately, so phase B warm-starts from phase A with a plain
    --resume_ckpt - and they differ only in WHO AIMS THE CAMERA. No weight in
    the file can tell those two apart, so a deployment that has to pick one
    is guessing unless the run says which it was. It says so here.

    `Curriculum / gimbal_mode` already goes to TensorBoard, and that is the
    wrong place for this: the event file stays in the run folder while the
    .pt travels alone to the robot, which is exactly how `model_1300` and
    `model_1999` became indistinguishable at the point of loading (15.1).

    HOW. rsl_rl's `save(path, infos=None)` stores `infos` verbatim and never
    reads it, and `learn()` calls `self.save(path)` with no infos at all - so
    the slot is free and this fills it. Wrapping the bound method rather than
    subclassing keeps every rsl_rl code path unchanged: an explicit `infos`
    from some future caller still wins, because overwriting it would be this
    function doing to somebody else what it exists to prevent.

    Nothing downstream is required to read it. `control_node_v3` treats a
    checkpoint with no metadata exactly as it treats today's four, which all
    predate this - it falls back to the OBSERVATION WIDTH and says so.
    """
    orig_save = runner.save

    def save_with_meta(path: str, infos=None):
        return orig_save(path, infos if infos is not None
                         else {CKPT_META_KEY: dict(meta)})

    runner.save = save_with_meta
    print(f"[tank_v2] checkpoints will carry their own contract: {meta}")


def make_train_cfg(max_iterations: int) -> dict:
    # Section N. KEEP IN SYNC with play_v2.py (network sizes must match).
    return {
        "num_steps_per_env": 24,
        "max_iterations": max_iterations,
        "save_interval": 100,
        "experiment_name": "tank_v2",
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 1.0,
            "actor_hidden_dims": [128, 128, 64],
            "critic_hidden_dims": [128, 128, 64],
            "activation": "elu",
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.0,   # Task B lesson: nonzero entropy -> std runaway
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 5.0e-4,
            "schedule": "adaptive",
            # Credit window, RESCALED FOR 12.5 Hz POLICY STEPS 2026-08-20.
            #
            # A policy step is now 80 ms (S.POLICY_DECIM body steps), so the
            # same physical horizons need different gamma/lam than at 50 Hz:
            #
            #   VALUE horizon: 1/(1-gamma) steps. gamma 0.99 at 12.5 Hz is
            #   100 steps = 8 s - long enough that the +10 arrival bonus at
            #   a goal several seconds out is worth ~0.4 rather than the
            #   0.0066 the old 50 Hz gamma 0.99 left it (chnages.md item 3).
            #
            #   GAE window: 1/(1 - gamma x lam) steps. The 2026-08-17 lesson
            #   stands: the window must cover the 0.190 m perceive-decide-
            #   stop chain (~0.61 s), or braking in time can never earn
            #   credit. 0.99 x 0.88 = 0.8712 -> 7.8 steps = 0.62 s. The old
            #   lam 0.97 here would give 30 steps = 2.4 s = 0.75 m, 4x the
            #   chain, and smear credit far beyond what any single decision
            #   controls.
            "gamma": 0.99,
            "lam": 0.88,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }


def main():
    p = argparse.ArgumentParser(description="Tank v2 single-policy training")
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--max_iterations", type=int, default=2000)
    p.add_argument("--resume_ckpt", type=str, default="",
                   help="checkpoint to continue from; --max_iterations then "
                        "means ADDITIONAL iterations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--episode_steps", type=int, default=3000,
                   help="60 s at 50 Hz. Run 1 used 1500 and the routes were not completable - see tank_spec_sim EPISODE BUDGET")
    p.add_argument("--start_level", type=int, default=0)
    p.add_argument("--max_level", type=int, default=N_LEVELS - 1,
                   help="curriculum CEILING, 0..7. Levels are cumulative, so "
                        "--max_level 4 still trains the perimeter, the "
                        "doorway, the wall clutter, the alcove and the thin "
                        "obstacles - it drops level 5's DYNAMIC obstacles and "
                        "6/7's map lies, which inherit them. Use it to learn "
                        "static rooms properly first and resume with a higher "
                        "ceiling later. It also fixes the over-promotion: the "
                        "promote/demote rule parks the fleet AT the ceiling, "
                        "so a cap of 4 gives a ~22%% equilibrium bump rate "
                        "instead of level 6's ~78%%. See tank_env_v2.")
    p.add_argument("--room_min", type=float, default=world_gen.ROOM_MIN_M,
                   help="shortest room side, metres. The real tank drives a "
                        "2.44 m corridor; training rooms were never narrower "
                        "than 3.0 m on either side until 2026-08-27, so every "
                        "drive was out of distribution on the one dimension "
                        "that decides how much room there is to turn around "
                        "in. Below about 1.6 m the goal sampler starts "
                        "failing to place goals at the required clearance.")
    p.add_argument("--gimbal", type=str, default=S.gimbal_mode(),
                   choices=list(S.GIMBAL_MODES),
                   help="off: 258 obs, 2 actions, byte-identical to a "
                        "pre-gimbal run and the only mode model_4000 loads "
                        "in. scripted: 263 obs, 4 actions, the camera runs "
                        "gimbal.sweep_angles and actions 2-3 are ignored "
                        "(phase A). learned: same widths, the policy aims "
                        "it (phase B). The widths MATCH ACROSS BOTH PHASES "
                        "on purpose, so phase B warm-starts from phase A "
                        "with a plain --resume_ckpt and no input surgery."),
    p.add_argument("--room_max", type=float, default=world_gen.ROOM_MAX_M,
                   help="longest room side, metres")
    p.add_argument("--log_root", type=str, default="",
                   help="where the timestamped run folder goes. Empty means "
                        "auto: $TANK_LOG_ROOT, else C:/IsaacLab/logs/tank_v2 "
                        "on the Windows machine, else the Colab Drive mount, "
                        "else <repo>/logs/tank_v2")
    args = p.parse_args()

    log_root = args.log_root or default_log_root()

    # ROOM SIZE IS A RUN PARAMETER, not a constant somebody edited. Two runs
    # trained at different room sizes produce checkpoints that are identical
    # from the outside, and nothing in the run folder would say which was
    # which - the mistake 17.3 records about vsrc and 20.16 about the
    # curriculum ceiling, one level out. Set before the envs are built,
    # because world_gen reads these at generation time.
    if not (0.5 <= args.room_min <= args.room_max):
        raise SystemExit(f"--room_min {args.room_min} / --room_max "
                         f"{args.room_max}: need 0.5 <= min <= max")
    world_gen.ROOM_MIN_M = float(args.room_min)
    world_gen.ROOM_MAX_M = float(args.room_max)

    # BEFORE the task import below, and it raises if it is not.
    S.configure_gimbal(args.gimbal)

    # AND LOAD THE MEASURED GIMBAL LIMITS, or training runs a different
    # gimbal from the one the robot has. Found 2026-09-08: only
    # `control_node_v3` called this, so the sim was using the PLACEHOLDER
    # rates while the robot used the bench file:
    #
    #     pan rate     180.00 deg/s placeholder   279.55 measured   1.553x
    #     tilt rate    180.00 deg/s placeholder   164.17 measured   0.912x
    #     CRUISE sweep  12.06 s                     7.77 s          0.644x
    #
    # Both phases care. Scripted aiming fills the 63 low dims from a sweep
    # that completes 1.55x sooner on the robot; learned aiming reads
    # `MAX_PAN_RATE_DPS` straight out of `action_to_target`, so the policy
    # would learn a servo gain that is half again too small. That is
    # CLAUDE.md section 22 with a new device - a channel that behaves one way
    # in training and another on the tank.
    #
    # It is called AFTER configure_gimbal only because the print below reads
    # both; the two are independent.
    import gimbal as _GB                                      # noqa: E402
    _GB.load_calibration()
    if not _GB.LIMITS_MEASURED and args.gimbal != "off":
        print("[tank_v2] WARNING: gimbal limits are PLACEHOLDERS "
              f"({_GB.limits_source()}). The sweep and the policy's own aim "
              "rate will not match the robot. Run measure_gimbal.py.")
    from tank_env_v2 import TankVecEnv                       # noqa: E402
    from sim.tank_task import N_ACT, OBS_DIM                 # noqa: E402
    from sim.camera_sim import CAM_FOLD_HZ                   # noqa: E402
    print(f"[tank_v2] gimbal {args.gimbal}: obs {OBS_DIM}, {N_ACT} actions"
          + ("" if args.gimbal == "off" else
             f", camera folding at {CAM_FOLD_HZ:g} Hz into the LOW channel"))
    print(f"[tank_v2] rooms {args.room_min:.2f} to {args.room_max:.2f} m "
          f"per side")
    if args.gimbal != "off":
        print(f"[tank_v2] gimbal limits {_GB.limits_source()}: pan "
              f"{_GB.MAX_PAN_RATE_DPS:.0f} deg/s, tilt "
              f"{_GB.MAX_TILT_RATE_DPS:.0f} deg/s, CRUISE sweep "
              f"{_GB.sweep_period_s(_GB.SweepRegime.CRUISE):.2f} s")

    torch.manual_seed(args.seed)

    print(f"[tank_v2] building {args.num_envs} envs on {args.device} "
          f"(initial world generation is a per-env loop; at 4096 envs "
          f"expect a short wait)...")
    env = TankVecEnv(args.num_envs, device=args.device, seed=args.seed,
                     episode_steps=args.episode_steps,
                     start_level=args.start_level,
                     max_level=args.max_level)
    print(f"[tank_v2] {env}")

    log_dir = os.path.join(
        log_root, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)
    print(f"[tank_v2] logging to: {log_dir}")
    if log_root == COLAB_LOG_ROOT:
        print("[tank_v2] that is Google Drive, so this run survives a "
              "disconnect. Resume with --resume_ckpt and --start_level.")
    elif os.path.isdir("/content") and not os.path.isdir(COLAB_DRIVE):
        print("[tank_v2] WARNING: this looks like Colab with NO Drive mount, "
              "so these checkpoints die with the runtime. Mount Drive first.")

    runner = OnPolicyRunner(env, make_train_cfg(args.max_iterations),
                            log_dir=log_dir, device=args.device)
    # RECORD THIS REPO'S GIT STATE WITH THE RUN. rsl_rl's default
    # git_status_repos is [rsl_rl.__file__], i.e. its own pip-installed
    # package, which has no .git - so every run so far wrote an EMPTY git/
    # directory and the 2026-08-21 checkpoint had to be tied to a commit by
    # counting its reward tags (CLAUDE.md 15.1). Pointing it at this file
    # stores the commit hash and the full uncommitted diff next to the
    # checkpoints, which is the only way to know what a model was trained on.
    runner.add_git_repo_to_log(os.path.abspath(__file__))
    # AND THE CONTRACT, IN THE CHECKPOINT ITSELF. The git diff beside the run
    # says what the code was; this says what this run configured it to be, and
    # it is the half that travels with the .pt to the robot. `gimbal` is the
    # one the deployment cannot infer for itself - scripted and learned are
    # both OBS_DIM wide - and the other four are here so a checkpoint can be
    # read at all without its run folder.
    install_run_metadata(runner, {
        "gimbal": S.gimbal_mode(),
        "obs_dim": int(OBS_DIM),
        "n_act": int(N_ACT),
        "max_level": int(args.max_level),
        "room_min_m": float(args.room_min),
        "room_max_m": float(args.room_max),
    })
    if args.resume_ckpt:
        runner.load(args.resume_ckpt.replace("\\", "/"), load_optimizer=True)
        print(f"[tank_v2] resumed policy + optimizer from: {args.resume_ckpt}")
    install_noise_floor(runner, MIN_NOISE_STD)
    install_iteration_hook(runner, env)

    runner.learn(num_learning_iterations=args.max_iterations,
                 init_at_random_ep_len=True)
    print(f"[tank_v2] done. Checkpoints in: {log_dir}")


if __name__ == "__main__":
    main()
