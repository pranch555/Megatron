# colab_setup.md - training the v2 policy on Google Colab

The simulator is pure torch. There is no Isaac Sim, no Isaac Lab, no USD and no
`isaaclab.bat` anywhere in the training path, so Colab needs nothing exotic:
torch (already installed), plus three pip packages.

Everything below is copy-paste ready with real paths already substituted. The
matching notebook is `Tank_Train.ipynb` in this folder; this file is the
explanation, the notebook is the buttons.

**One decision baked into every path here:** the master copy of the repo lives
in Drive, the working copy is on the Colab local disk, and the logs go back to
Drive. That is the only layout where a disconnect costs you nothing.

```
/content/drive/MyDrive/Megatron         master copy, you edit this
/content/Megatron                                   working copy, runs from here
/content/drive/MyDrive/tank_rl/logs/tank_v2     checkpoints and TensorBoard
```

---

## 1. Pick a GPU first

Runtime menu, then "Change runtime type", then a GPU. Free tier gives a T4;
Pro gives L4 or A100 when they are free. Section 12 has the numbers, but the
short version is:

| GPU | num_envs | 2000 iterations |
|---|---|---|
| T4 (free tier) | 4096 | **plan on 15 to 30 hours and MULTIPLE resumes** |
| L4 | 4096 | roughly 8 to 13 hours |
| A100 | 4096 | roughly 4 to 6 hours |

**These are 3.6x the numbers this table used to give, and section 12 explains
why.** The old figures came from a throughput measurement taken 2026-08-13,
before the policy started deciding at 12.5 Hz. Measure your own number off
the section 7 sanity run before committing to a session.

**Keep `--num_envs 4096` on all three.** VRAM is not the constraint on any of
them (4096 envs needs about 2.6 GiB). What num_envs actually controls is the
PPO batch: the recipe collects `24 x num_envs` transitions per iteration and
splits them into 4 minibatches, so halving num_envs halves the batch and
changes the learning dynamics of a recipe that was tuned at 4096. Change it to
fit memory, never to go faster.

---

## 2. Install the packages

```python
!pip install -q "rsl-rl-lib==3.0.1" tensordict tensorboard
```

Three notes, all of which cost time if you get them wrong:

- **The PyPI name is `rsl-rl-lib`, not `rsl_rl`.** The import name is `rsl_rl`.
- **Pin 3.0.1.** `tank_env_v2.py` targets the rsl_rl 3.0 VecEnv API: it returns
  a `TensorDict` from `get_observations()` and `train_v2.py` passes
  `obs_groups` in the config. rsl_rl 2.x has neither (it wants plain tensors
  and `num_obs` / `num_privileged_obs`), so 2.x fails immediately, and 4.x and
  5.x have moved on again. 3.0.1 is what the code was written and verified
  against.
- **`tensorboard` is not optional, and rsl-rl-lib does not declare it.**
  3.0.1's dependency list is torch, torchvision, tensordict, numpy, GitPython
  and onnx. But `OnPolicyRunner.learn()` imports
  `torch.utils.tensorboard.SummaryWriter`, which needs the `tensorboard`
  package, and it does that AFTER the environments are built. Without it a
  4096-env run dies with `ModuleNotFoundError: No module named 'tensorboard'`
  several minutes in, having done nothing. Colab normally ships tensorboard
  already; naming it in the install line costs nothing and removes the case.

Then verify, in a fresh cell:

```python
import torch, rsl_rl, tensordict
print("torch      ", torch.__version__)
print("cuda        ", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("tensordict ", tensordict.__version__)
from rsl_rl.runners import OnPolicyRunner
print("rsl_rl OnPolicyRunner imported")
```

If `torch.cuda.is_available()` is now `False`, or the pip output said
`Successfully installed torch-...`, then pip replaced Colab's CUDA torch build.
Restart the runtime (Runtime, then "Restart session") and re-run the verify
cell WITHOUT re-running the install. Colab's preinstalled torch satisfies
`torch>=2.6.0`, so pip normally leaves it alone.

---

## 3. Mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

Do this **before** starting training. `train_v2.py` chooses its log root by
looking for the mount, so if you train first and mount second, the run writes
to the local disk and the disconnect takes it with it. The script prints a
warning when it detects Colab with no Drive mount, but do not rely on catching
it.

---

## 4. Get the repo onto the machine

**Take the `mid360-retrain` branch, not `main`.** The Mid-360 sim is only on that branch.

Upload the folder to Drive once (drag it into `MyDrive/` in the Drive
web UI, or zip and upload). Then copy it to the local disk before every run:

```python
!mkdir -p /content/Megatron
!rsync -a --delete --exclude '__pycache__' --exclude 'logs' \
       /content/drive/MyDrive/Megatron/ /content/Megatron/
!ls /content/Megatron/sim
```

Why copy instead of running from Drive: the Drive mount is a FUSE filesystem,
so every import and every `.npz` read goes over a network round trip, and
`__pycache__` writes land in your Drive. The local disk has none of that.

The rsync is re-runnable and idempotent, so after editing files in Drive from
VS Code, run that cell again and your edits are live. Nothing is lost when the
runtime dies, because the master copy was never on the runtime.

---

## 5. Gate 0: is the code up to date with both fix lists?

```python
!python /content/Megatron/verify_fixlists.py
```

Fifty checks, no GPU, under a minute. It cross-references every actionable
item in `chnages.md` and `aug20night.md` against the **live code**, and each
line names the document item it came from, so a failure tells you exactly
what to go read. It also prints the still-open decisions at the end.

Run it first, because it is the cheapest way to catch a stale working copy:
if the sync cell did not run, this fails before you spend anything.

---

## 5b. Gate 1: the twelve test suites

Run these before any training, every time you change `sim/`. They need only
torch and numpy and take a couple of minutes:

```python
%cd /content/Megatron
!python test_retrain_fixes.py          # every 2026-08-17/18 fix, pinned to its measurement
!python test_floor_plane.py
!python test_map_hygiene.py            # the 2026-08-19 evidence rules the sim now shares
!python test_runtime_v3.py             # the sim and the deployment twin build one vector
!python tests/test_wavefront.py
!python tests/test_waypoint_bearing.py
!python tests/test_startup_scan.py
!python sim/tests/test_dynamics.py
!python sim/tests/test_sim_grid.py
!python sim/tests/test_footprint.py
!python sim/tests/test_world_gen.py
!python sim/tests/test_tank_task.py
```

Each ends in `ALL CHECKS PASSED` or `FAILED: n check(s)`. Do not start a long
run on a red suite: every one of these pins a bug that previously produced
plausible-looking training and a useless policy.

`run_all_tests.py` is the OTHER suite list, the Jetson deployment one (motor
bridge, safety layer, calibration). It is not the training gate and most of it
skips off the dev machine.

---

## 6. Gate 2: the scripted expert

```python
!python /content/Megatron/expert_gate.py --num_envs 64 --episodes 200 --gimbal off
```

Also mandatory, and it is the gate that has caught the most. A hand-written
pure-pursuit driver drives the task reading ONLY the observation vector, so a
broken observation fails it exactly as it would fail training.

    If a simple hand-written driver cannot do the task, the neural network
    definitely cannot, and you have a TASK bug rather than an RL problem.

It asserts levels 0 and 1 only - 90 percent success and a path ratio under
1.20 - and PRINTS the rest. A blind waypoint follower has no obstacle
reflexes, so its scores from level 2 up are the baseline the trained policy
exists to beat, not a bar for the task. Measured 2026-08-20 on 64 envs and
200 episodes per level: level 0 99.0 percent at ratio 0.861, level 1 95.5
percent at ratio 0.862. Re-measured after the cold-start change the same day
(64 envs, 96 episodes, CPU): level 0 99.0 percent at ratio 0.862, level 1
97.9 percent at ratio 0.864 - removing the boot pivot scan did not move it.

The cluttered levels are slow because their episodes run the full 60 seconds
instead of finishing early. For the verdict alone, add `--levels 0,1`.

---

## 7. Gate 3: the 64-env sanity run, 200 iterations, about 2.5 minutes

```python
!python /content/Megatron/train_v2.py --num_envs 64 --max_iterations 200 --max_level 4 --gimbal off
```

This is mandatory before any long run. What you are checking:

- it reaches `Learning iteration 1/200` at all, meaning obs shapes, the
  TensorDict wrapper and the reward terms all agree
- the actor prints as `258 -> 128 -> 128 -> 64 -> 2`. 258 is DERIVED from
  `sensor_fan.py` - 19 head dims plus 4 x 50 fan channels plus 3 x 13 rear -
  so if it prints 144 or 212 the working copy is stale and the sync cell did
  not run
- **`Reward / unknown_caution` must NOT appear.** It was deleted 2026-08-20.
  If you see it, the working copy is stale.
- `Reward / progress` is clearly POSITIVE and RISING by iteration 200, and
  `Mean reward` has turned upward. A gate that only proves "not broken" is
  not the gate - see TRAINING_CHANGES section 9b. The specific thing to
  watch this time is that the policy does not learn to spin in place:
  `W_MAX` went 0.6 -> 2.0, so spinning is 3.3x easier to reach than when
  that defence was last validated.
- `[tank_v2] noise floor active: std clamped to min sigma 0.15` appears. If it
  raised instead, the rsl_rl version is wrong.
- the log line `[tank_v2] logging to: /content/drive/MyDrive/...` confirms
  Drive was picked up
- the printed `Computation: N steps/s` gives you this GPU's real throughput.
  Scale it: at 64 envs the per-iteration overhead dominates, so expect the
  4096-env figure to be considerably higher.

Delete that sanity run folder from Drive afterwards, or leave it; play's
auto-discovery picks the newest folder, so a stale sanity run can shadow a real
one if you forget which is which.

---

## 8. The full run

```python
!python /content/Megatron/train_v2.py --num_envs 4096 --max_iterations 2000 --max_level 4 --gimbal off
```

Startup: the initial world generation is a per-env python loop, measured at
about 9 ms per env, so 4096 envs take somewhere between one and several minutes
before iteration 1 prints. That is not a hang.

Checkpoints land in
`/content/drive/MyDrive/tank_rl/logs/tank_v2/<timestamp>/model_*.pt`, written
every 100 iterations plus one at the end. The final file of a 2000-iteration
run is `model_1999.pt` (rsl_rl names by the closing iteration index).

Keep the browser tab alive. Colab kills idle sessions at roughly 90 minutes and
caps free sessions at about 12 hours total, which is why section 9 exists.

---

## 9. Resuming after a disconnect

Two flags matter and both are easy to get wrong:

- `--resume_ckpt` restores the policy AND the optimizer, and continues the
  iteration numbering from the checkpoint.
- `--max_iterations` then means **additional** iterations, not a target total.
- `--start_level` is separate and is NOT restored by the checkpoint. The
  curriculum level lives in the environment, not in the weights, so a plain
  resume restarts all 4096 envs at level 0 and throws away the curriculum
  progress you paid hours for. Pass the last `Curriculum / mean_level` you saw,
  rounded down.

Never type the run folder by hand. This cell finds the newest checkpoint and
runs the resume itself:

```python
import glob, os, re, subprocess

ROOT = "/content/drive/MyDrive/tank_rl/logs/tank_v2"
MORE_ITERATIONS = 700     # ADDITIONAL, on top of what the checkpoint already did
START_LEVEL = 5           # floor of the last Curriculum / mean_level you saw

ck = max(glob.glob(os.path.join(ROOT, "*", "model_*.pt")),
         key=lambda p: (os.path.getmtime(os.path.dirname(p)),
                        int(re.search(r"model_(\d+)\.pt$", p).group(1))))
print("resuming from:", ck)

subprocess.run(["python", "/content/Megatron/train_v2.py",
                "--num_envs", "4096",
                "--max_iterations", str(MORE_ITERATIONS),
                "--resume_ckpt", ck,
                "--start_level", str(START_LEVEL)])
```

The resumed run writes to a NEW timestamped folder. That is rsl_rl's behaviour,
not a bug, and the iteration numbers inside continue where the checkpoint left
off, so nothing is ambiguous later.

---

## 10. TensorBoard

In a notebook cell, browser or VS Code:

```python
%load_ext tensorboard
%tensorboard --logdir /content/drive/MyDrive/tank_rl/logs/tank_v2
```

Run it in a cell ABOVE the training cell and it keeps updating while training
runs below it. Reading event files off the Drive mount lags by a few seconds;
that is the FUSE mount, not the run.

If TensorBoard shows nothing, check that the run folder actually contains an
`events.out.tfevents.*` file. An empty run folder means the process died before
`learn()` started, and the traceback is in the training cell's output.

---

## 11. Reading the run

In order of importance, all of it from `train_v2.py`'s own docstring:

| line | what it means |
|---|---|
| `Curriculum / mean_level` | THE skill meter, 0 to 7. Success roughly equal to failure is BY DESIGN of a promote/demote curriculum. |
| `Episode / collision_rate` | **Not** the collision rate. Measured before: 0.65 in training against 8.3 percent at fixed difficulty. Ignore it and use `play_v2.py`. |
| `Mean action noise std` | must sit at or above 0.15. Exactly 0.15 is the floor working, not a bug. |
| `Episode / goals_reached` | 3 to 5 is a full route. |
| `Reward / progress` | the geodesic term, should go positive early. |

Grade the result with `play_v2.py`, never with the training log:

```python
!python /content/Megatron/play_v2.py --level 3 --num_envs 64 --episodes 200
!python /content/Megatron/play_v2.py --room --num_envs 64 --episodes 100
```

With no `--checkpoint` it finds the newest `model_*.pt` under the Drive log
root by itself. Bars: level 3 wants 3.0:1 goals to collisions, level 4 wants
2.5:1, collisions under 10 percent.

**`--room` needs a data file this repo does not contain.** `sim/room_eval.py`
hardcodes `C:/tank_rl/room_band.npz`, the Polycam scan of the real room, which
exists only on the Windows machine. `play_v2.py` now searches for it next to
itself, then at `/content/drive/MyDrive/tank_rl/room_band.npz`, then at the
Windows path, and takes `--room_npz <path>` to override; but you still have to
copy the file. Put it in `MyDrive/tank_rl/` once and the `--room` cell works
from then on. Without it, `--room` exits with a message naming all three
locations, and every other mode is unaffected.

---

## 12. GPU sizing and timing

Measured facts this is built on:

- Persistent GPU memory is **327 KiB per environment** (measured directly by
  summing the task's tensor storages: 160x160 occupancy, truth and map grids,
  the sensor grid, the geodesic field and the 80x80 plan field).
- On top of that sits roughly 1 GiB that does NOT scale with num_envs: the ray
  update is tiled to a 6M element budget and the field solvers are chunked at
  `FIELD_CHUNK = 512` envs, both deliberately, plus the CUDA context.
- So **4096 envs is about 2.6 GiB** and 8192 is about 3.9 GiB.
- Baseline throughput: **16.2k steps/s at 4096 envs** on an RTX 4000 Ada laptop
  card under Windows. **MEASURED 2026-08-13 AND NOW STALE BY ABOUT 3.6x - see
  the correction below before using it.**

Wall clock is exactly:

```
hours = iterations x 24 x num_envs / steps_per_second / 3600
```

so 2000 iterations at 4096 envs is 196.6M steps: 3.4 hours at 16.2k steps/s,
6.8 hours at 8k, 1.4 hours at 40k.

### THE 16.2k FIGURE IS STALE. Correction, 2026-08-20.

That measurement was taken **2026-08-13**, which is BEFORE two changes that
both made an `env.step()` call more expensive:

- **`POLICY_DECIM` 1 -> 4** (2026-08-20). One env.step() is now one policy
  decision held for FOUR 50 Hz body steps, so it runs four dynamics
  integrations, four collision checks and four reward evaluations instead of
  one. Directly measured on CPU at 64 envs: **97.9 ms per step against
  27.1 ms, a factor of 3.62.**
- **the ray fan 32 -> 63 rays** (50 forward plus 13 rear), which roughly
  doubles the raycasting inside each sensor refresh. The refresh rate is
  unchanged, so this lands on top of the 3.62x rather than multiplying it.

The GPU ratio will not be exactly 3.62 - kernel-launch overhead and the
raycast tiling shift the balance - but it is well above 1, so treat every
hour figure in this section as **at least 3x** what it says until the sanity
run gives you a real number. That is the difference between a T4 run
finishing inside a free-tier session and needing four resumes.

The formula itself is still correct. Only the steps/s input is stale.

| GPU | VRAM | fits 4096 envs | estimated steps/s | 2000 iterations |
|---|---|---|---|---|
| T4 | 16 GB | yes, 2.6 of 15 GiB | 6k to 10k | 5.5 to 9 h |
| L4 | 24 GB | yes | 15k to 22k | 2.5 to 3.6 h |
| A100 40 GB | 40 GB | yes | 30k to 45k | 1.2 to 1.8 h |

The steps/s columns are **estimates**, not measurements. Two things make them
uncertain in opposite directions: the baseline was measured under Windows,
where the per-kernel-launch cost dominated this workload and is much higher
than on Colab's Linux, which helps the T4; but the T4 has roughly a third of
the FP32 throughput of the baseline card, which hurts. The sanity run in
section 7 prints the real number in two minutes, so measure rather than trust
this table.

On memory: none of these three GPUs is memory limited at 4096 envs, and a T4
would fit well over 20000 envs on paper. Do not do that. Beyond the batch-size
argument in section 1, the OOM that killed a previous 4096-env run at iteration
66 was **fragmentation**, not size: 3.4 GiB live against 6.2 GiB reserved,
because a boolean-mask index allocated a differently sized tensor on every
call. That is fixed (fixed-size scatters with a sentinel slot, plus
`FIELD_CHUNK = 512`, HANDOFF.md section D), and reserved memory came down from
6.21 to 3.14 GiB, but headroom is still the cheapest insurance you can buy.

If you do hit an OOM, in this order: drop to 2048 envs, set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the environment, and
report the iteration number it died at, because the iteration number
distinguishes fragmentation (dies late, after hundreds of iterations) from
plain over-allocation (dies immediately).

---

## 13. Troubleshooting

| symptom | cause |
|---|---|
| `ModuleNotFoundError: No module named 'rsl_rl'` | installed `rsl_rl`, needed `rsl-rl-lib` |
| `ModuleNotFoundError: No module named 'tensorboard'`, minutes into a run | section 2, add tensorboard to the install line |
| `install_noise_floor: actor-critic has neither .std nor .log_std` | wrong rsl_rl version, pin 3.0.1 |
| `KeyError: 'obs_groups'` or the runner wanting `num_obs` | rsl_rl 2.x installed |
| training runs, checkpoints vanish on reconnect | Drive was not mounted when training started |
| `torch.cuda.is_available()` is False after installing | pip replaced torch, restart the runtime |
| run folder exists but is empty, no event file | the process died before `learn()`, read the cell output |
| resumed run has `mean_level` 0.0 | forgot `--start_level` |
| `--room` exits asking for `room_band.npz` | copy the scan to `MyDrive/tank_rl/`, section 11 |

---

## 14. What was actually verified, and where

Verified by running it, on a Mac with CPU torch and a scratch venv holding
`rsl-rl-lib==3.0.1` and `tensordict`:

- `train_v2.py` runs end to end against real rsl_rl 3.0.1: observation groups
  resolve, the actor builds as 258-128-128-64-2 ELU, the noise floor installs
  on the `std` parameter, checkpoints are written, and `--resume_ckpt`
  continues both the iteration count and the optimizer state.
- `tensorboard` being an undeclared hard requirement of rsl-rl-lib 3.0.1 was
  found this way, by the run dying on it.
- The log root resolves correctly for all five cases: Windows, Colab with
  Drive, Colab without Drive, plain Linux or Mac, and `$TANK_LOG_ROOT` set.
- `play_v2.py` finds the newest checkpoint across all three roots and loads an
  rsl_rl 3.0.1 checkpoint's actor with `strict=True`, and `--room` fails with
  an actionable message instead of a bare `FileNotFoundError` on the Windows
  path.
- Five of the six test suites pass under plain python3. `sim/tests/
  test_tank_task.py` was failing 4 reward checks at the time of writing,
  because the reward terms were being edited in parallel. Re-run it before you
  train.
- Per-env memory, 327 KiB, measured by summing tensor storages at two fleet
  sizes.

**Not verified here, because no GPU and no Colab runtime were available:** the
pip install behaving on Colab specifically, CUDA throughput, and every steps/s
and hours figure in section 12.
