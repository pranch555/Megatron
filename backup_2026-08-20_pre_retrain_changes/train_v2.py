"""train_v2.py - PPO training for the single 112-dim policy (rsl_rl 3.0).

Run FROM C:/IsaacLab so isaaclab.bat resolves. No AppLauncher: the body is
analytic (decision D1), so nothing here needs Isaac Sim - isaaclab.bat is
used purely for its python environment (torch + CUDA + rsl_rl + tensordict).

  Sanity gate (MANDATORY before any long run, ~2 minutes):
    .\\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 64 --max_iterations 200

  Full headless run:
    .\\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 2000

  Resume (--max_iterations then means ADDITIONAL iterations):
    .\\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 800 ^
        --resume_ckpt C:/IsaacLab/logs/tank_v2/<timestamp>/model_1999.pt

Checkpoints land in <log_root>/<timestamp>/model_*.pt every 100 iterations.
TensorBoard:
    .\\isaaclab.bat -p -m tensorboard.main --logdir C:/IsaacLab/logs/tank_v2

ON GOOGLE COLAB (see colab_setup.md) nothing needs isaaclab.bat either - only
torch, rsl-rl-lib==3.0.1 and tensordict:

    !python /content/simTankJetson/train_v2.py --num_envs 64 --max_iterations 200
    !python /content/simTankJetson/train_v2.py --num_envs 4096 --max_iterations 2000

`--log_root` now DEFAULTS TO AUTO, so the same command is correct on both
machines: see default_log_root() below for the resolution order. Windows is
unchanged, Colab writes to the mounted Drive, anything else writes to
<repo>/logs/tank_v2.

The recipe is RETRAIN_PLAN section N, unchanged from what worked:
[128,128,64] ELU, entropy_coef 0.0 with a MIN_NOISE_STD 0.15 floor clamped
after every update, lr 5e-4 adaptive at desired_kl 0.01, gamma 0.997, lam
0.95, 5 epochs, 4 minibatches, 24 steps per env. Run 1 proved the floor is
mandatory; run 2 proved exploration was never the constraint.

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

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rsl_rl.runners import OnPolicyRunner

from tank_env_v2 import TankVecEnv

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


def install_iteration_hook(runner: OnPolicyRunner, env: TankVecEnv) -> None:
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
            # Credit window, WIDENED 2026-08-17.
            #
            # gamma 0.99 x lam 0.95 gives a GAE window of 1/(1 - 0.9405) =
            # 16.8 steps = 0.336 s = 0.104 m at V_MAX. The tank's own
            # perceive-decide-stop chain is 0.190 m: 0.081 m of ray age,
            # 0.031 m in the command filter, 0.079 m of coast. So an action
            # taken early enough to actually avoid a collision retained
            # almost none of the -20, and the policy could not learn to brake
            # in time no matter how the reward was weighted. Measured on the
            # deployed checkpoint: it decelerated at goals exactly as late as
            # the 0.104 m window permitted and not one step earlier.
            #
            # gamma 0.997 x lam 0.97 gives 1/(1 - 0.967) = 30.3 steps =
            # 0.61 s = 0.188 m, which matches the stopping chain.
            "gamma": 0.997,
            "lam": 0.97,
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
    p.add_argument("--log_root", type=str, default="",
                   help="where the timestamped run folder goes. Empty means "
                        "auto: $TANK_LOG_ROOT, else C:/IsaacLab/logs/tank_v2 "
                        "on the Windows machine, else the Colab Drive mount, "
                        "else <repo>/logs/tank_v2")
    args = p.parse_args()

    log_root = args.log_root or default_log_root()

    torch.manual_seed(args.seed)

    print(f"[tank_v2] building {args.num_envs} envs on {args.device} "
          f"(initial world generation is a per-env loop; at 4096 envs "
          f"expect a short wait)...")
    env = TankVecEnv(args.num_envs, device=args.device, seed=args.seed,
                     episode_steps=args.episode_steps,
                     start_level=args.start_level)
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
