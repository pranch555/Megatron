# HANDOFF - the gimbal, the camera in the driving loop, and the hand signals
# 2026-09-07

**Read this before touching the gimbal, the camera channel or the retrain.**
`CLAUDE.md` still ends at section 27 (2026-09-04) and knows nothing in here.

Everything below is on `main`, commit `2813214`, pushed. 58 files, 32 220
insertions.

> **2026-09-09: THE RETRAIN HAPPENED AND IS NOW THE DEPLOYED POLICY.**
> `checkpoints/2026-09-09_04-44-42/model_3400.pt` - phase B, `--gimbal
> learned`, trained FROM SCRATCH rather than resumed off a scripted phase A.
> `tank_api.DEPLOYED_CKPT` names it and every launcher follows. Section 0's
> `test_runtime_v3` gap was closed before it trained (the file now covers
> the 263-dim state), and it trained against the MEASURED gimbal limits, so
> section 3's "every gimbal limit is a PLACEHOLDER" and section 4's
> placeholder slew rate are **out of date**: `tank_gimbal_calib.json` of
> 2026-09-07 is real, `LIMITS_MEASURED` is true, pan rate is 279.55 deg/s
> and `PAN_SIGN` was resolved on the bench at -1.
>
> **WIRING IT UP FOUND TWO HOLES, BOTH THE SHAPE THIS FILE WARNS ABOUT.**
> Neither was a wrong value; both were a correct thing with nothing calling
> it, which is precisely why 34 green suites did not notice.
>
> 1. **THE AIM WENT OUT AND NOTHING CAME BACK.** `GimbalWorker.set_aim`
>    carries the policy's aim to the servo and its own docstring describes
>    the hole it was written to close. The MIRROR of it was still open:
>    nothing in the node ever called `tank_runtime_v3.push_gimbal`, so the
>    five gimbal observation dims sat at the boot `GimbalState(0,0,0,0)` for
>    a whole drive while the simulator fed the policy a live one. It is not
>    cosmetic, because `gimbal.action_to_target` INTEGRATES:
>    `target = angle_now + a * rate * POLICY_DT_S`. With `angle_now` frozen
>    the integration cannot accumulate. Measured against the bench limits,
>    60 decisions at `a = +1`:
>
>        state tracked   pan +180.0 deg      the stop
>        state frozen    pan  +22.4 deg      12.4% of a 360 deg range
>
>    Fixed: `GimbalWorker.measured_state()` (measured angles, rates
>    DIFFERENCED between board reports, `None` and never a zero pose when
>    the board is silent) and `TankController._feed_gimbal_obs()`, called
>    every step immediately before the decision. Pinned by
>    `tests/test_gimbal_node.py` group 11 - including a real 1 s controller
>    run asserting 50 pushes at the 50 Hz loop rate, mutation tested by
>    deleting the call site - and by `verify_fixlists` 33.3/33.4.
>
> 2. **THE CONSOLE WOULD HAVE DRIVEN PURE PURSUIT.** `sim_server.py`
>    imported `tank_runtime_v3` in its module header, which derives OBS_DIM
>    at import, so the width was frozen at 258 before `load_pilot` ever read
>    the checkpoint. The first 263-dim policy therefore failed on a size
>    mismatch and fell back to `StubPilot` - with a banner, but with an
>    error message blaming "a v2 (112/144-dim) checkpoint", pointing two
>    contracts the wrong way. Fixed with the same deferred bind the node
>    uses; `--gimbal-contract` added for symmetry. `verify_fixlists`
>    33.1/33.2, the second in a subprocess because by then this file has
>    already imported the task.
>
> **AND THE GRADING TOOLS WERE MEASURING AGAINST THE WRONG SERVO.**
> `train_v2.py` calls `gimbal.load_calibration()`; `play_v2.py`,
> `play_v2_deadband.py`, `expert_gate.py` and `sim_server.py` did not. So a
> policy trained at a measured 279.55 deg/s was graded against the 180 deg/s
> placeholder - `action_to_target` scales the aim action BY that ceiling and
> `obs_block` normalises the achieved rates by it, and `tank_env_v2` already
> records the sweep period differing 1.55x between the two. All four load it
> now; `verify_fixlists` 33.5 pins all six files.
>
> Suites after all of it: `run_all_tests.py` 35 passed 0 failed 3 skipped,
> `verify_fixlists.py` **452**. Still NOTHING ON HARDWARE - no gimbal, no
> board, no tank on the machine this was wired on.
>
> One thing to know before grading: `play_v2_deadband.py --gimbal` defaults
> to `off`, not `auto` like `play_v2.py`, so a 263-dim checkpoint needs
> `--gimbal learned` spelled out. It fails loudly by size if you forget.

---

## 0. THE ONE THING THAT MUST HAPPEN BEFORE THE RETRAIN

**`test_runtime_v3.py` does not exercise the new observation contract.** It
pins the simulator and the deployment twin to 1e-6 on every dimension, it is
the most valuable test in this repo, and it covers only the 258-dim state. The
263-dim state that phase A will train has NEVER been compared between the two
sides.

```
   grep -c "GIMBAL_ENABLED\|263" test_runtime_v3.py     ->  0
```

Training bakes in the sim's version of the five gimbal dims. If the runtime
builds them differently, the deployed policy reads garbage there and nothing
catches it. That is CLAUDE.md section 22's exact shape, on the exact contract
about to be trained.

The risk is smaller than it sounds - both sides go through `gimbal.py`, and
`sim/tests/test_tank_task.py` group 15 DOES pin the batched torch port against
the scalar version - but unverified is unverified.

**Three more gaps in the same class**, all left by agents that died mid-task:

| missing | why it matters |
|---|---|
| no `GIMBAL_POLICY_AIMS` test | nothing proves phase A actually IGNORES actions 2 and 3, so nothing proves phase A trains what we think |
| `model_4000` regression is not a test | it was verified by hand, which does not survive the person who did it |
| zero tests for the sim self-occlusion | the code works when poked; nothing guards it |

**And a green suite is not coverage.** 34 suites and 395 checks passed
throughout, and all of the above was missing the whole time, because MISSING
TESTS DO NOT FAIL. The totals were a count, not a guarantee. It was found by
asking which agents finished, not by reading the numbers.

---

## 1. WHAT WAS BUILT

Nine packages. None of them needed a retrain to be useful; the RL contract is
the only one that changes training.

```
  gimbal.py              the ONE definition: limits, kinematics, the sweep,
                         the RL action mapping. numpy only, imported by sim
                         and robot so they cannot drift.
  gimbal_driver.py       Waveshare ESP32 over USB serial, write-verify-retry
  measure_gimbal.py      the bench gate. Writes tank_gimbal_calib.json
  sim/gimbal_sim.py      the batched torch port, pinned against gimbal.py

  sim/camera_sim.py      the sim depth camera. Refills the 63 dead low dims
  camera_channel.py      the ROBOT's half of the same channel
  camera_planner.py      camera evidence into the PLANNER, so a gap the LiDAR
                         wrongly calls blocked can open

  self_mask.py           the tank's own body in the camera frame, a FIFTH
                         outcome on colour_fusion's existing keep mask

  box_detector.py        YOLO11 ONNX runtime, verified on the real weights
  box_goal.py            detection -> depth median -> cluster -> oriented box
  box_mission.py         the state machine, pure, no I/O
  box_range_study.py     the offline range study, and the protocol to record

  gesture_detector.py    YOLO11-pose keypoints
  gesture_vocab.py       FOLLOW / SCAN_AND_STORE / POINT_TO_GO / STOP
  point_to_go.py         a pointed ray into an odom goal
  gesture_mission.py     the state machine

  control_node_v3.py     --gimbal PORT, on its own thread
```

### The RL contract, and why it is shaped this way

```
GIMBAL_ENABLED      False -> OBS_DIM 258, 2 actions, BYTE-IDENTICAL to before
                    True  -> OBS_DIM 258 + GIMBAL_OBS_N (5) = 263, 4 actions
GIMBAL_POLICY_AIMS  False -> the scripted sweep aims (phase A)
                    True  -> the policy aims (phase B)
```

Four actions in BOTH phases and identical observation widths, so **phase B is
a plain `--resume_ckpt` warm start off phase A with no input surgery** (section
5 declined input-surgery warm starts on plasticity grounds; this design avoids
needing one). Phase A stays deployable if phase B does not beat it.

`W_LOOK` is potential-based, which Ng, Harada and Russell (1999) proves cannot
change the optimal policy, so it cannot be farmed - the reward around any
closed loop telescopes to zero. That property is why this shape was chosen:
16.13 records a reward change that broke the policy outright, and an
asymmetric-progress alternative rejected as a farming exploit. The weight was
MEASURED per 17.4, not chosen: 4.06% of reward mass for a scripted sweep
against 3.11% for random aiming, so it is not inert and it discriminates. It
is exactly 0.0 in phase A, gated and asserted, because there the policy cannot
influence it and the term would be pure variance in the advantage estimate.

---

## 2. THE FINDINGS THAT COST SOMETHING

### 2.1 THE SIMULATOR'S BODY ERASER HAS BEEN MIRRORED SINCE 2026-08-24

`SimOccupancyGrid.clear_footprint` built its index as `cx * n + cy` while
`rays`, `low_rays` and `update` all build `iy * n + ix`. So the sim cleared the
**mirror image of the footprint about the grid diagonal**: the phantom cells
under the tank were never cleared, and real cells at the mirrored position
were. The robot's `ray_extractor_v2` was correct all along.

**Every training run since 2026-08-24 had it, `model_3000` and `model_4000`
included.** They trained against a simulator that did not model the fix
CLAUDE.md 20.21 built to kill the phantom cage, while the robot had it.

Controlled experiment, expert gate, bug restored versus fixed:

```
   level 4      with the bug     fixed
   success          71.6%        85.9%
   timeouts         14.9%         0.0%
```

**Why nothing caught it**, and this is the reusable part. `verify_fixlists`
25.3 exists specifically to guard this and was blind twice over: it placed the
tank at `x = y = 1.0`, ON the diagonal where `ix == iy` and a transposition
cannot show, AND it read back with `grid[ix, iy]`, the same transposed
convention the buggy code wrote. Either alone would have hidden it.

> **A test that shares the bug's assumption cannot see the bug.**

Both halves are fixed and the mutation now fails the check.

### 2.2 THE TANK'S OWN LIDAR MAST BLINDS THE CAMERA, AND RAISING IT IS WORTH 45%

Derived from the mount file, and it independently reproduces `self_mask`'s
measured 0.77 m:

```
   lens height    floor blind disc    mast shadow (floor visible from)
   0.3564 m           0.379 m              1.395 m
   0.4064 m  TODAY    0.324 m              0.768 m
   0.5000 m           0.143 m              0.457 m
   0.5200 m           0.000 m              0.426 m     45% closer
   0.5700 m           0.000 m              0.368 m
```

Shadow is `LENS_X + h/(h - MAST_TOP) * (MAST_X - LENS_X)` and it goes to
INFINITY as the lens approaches the mast top (0.3048 m). **This is the THIRD
independent reason to raise the camera to about 0.52 m** - REALSENSE_PLAN 18.3
already had the rear guard and the minimum-range blind disc. For a robot whose
job is getting out of tight spaces, being blind to the floor for the first
0.77 m directly ahead is the worst possible place to be blind.

Consequence measured by `camera_planner`: **the 20 mm crossable class has no
usable range at all** - resolvable to 0.39 m, occluded by the deck inside
0.49 m, an empty window. Raising the camera is what opens it.

### 2.3 THE FLOOR-REFERENCE BIAS IS A PROPERTY OF SPARSE SENSORS, NOT OF LOW CHANNELS

CLAUDE.md 22 turned the low channel off because it read the FLOOR, and 22.10
found the deeper reason: `floor_plane` fits to the per-patch MINIMUM, so it is
a lower envelope and points read high by about +42.9 mm at typical density,
with the bias GROWING with density. 22.10 concluded "that needs a SECOND,
mean-or-median floor reference".

**A depth camera IS that reference.** A sparse rosette cannot support a robust
median in a small patch; a dense frame can. `camera_channel` estimates the
floor per-patch MEDIAN then RANSAC across patches, moving clutter rejection up
one level where it costs no bias. It measures the old bias live for free:
`floor_minus_min_m` reproduces 22.10's density trend on a different sensor,
+6.2 mm at 42 points per patch to +11.0 mm at 1495.

Result, 8 seeds x 7 tilts on a flat floor: **0.0% of bearings fire.** The
mount-tilt bound is 10 degrees against the LiDAR channel's 0.5. The real limit
turned out to be elsewhere: **floor roughness, knee at 7 mm RMS**, and what
degrades first is the floor FIT, not the gate.

### 2.4 POINTING IS SHORT RANGE, AND IT IS PHYSICS

`point_to_go` solves to `MAX_POINT_RANGE_M = 2.19 m`. Elevation error beats
azimuth by 2.3x at 2 m and 6.8x at 8 m and grows with the SQUARE of range: an
11 degree ray error puts an 8 m goal 4.8 m off. This is not a tuning problem
and no better detector fixes it.

A pointed goal is **never nudged**. `world_planner.build_route` nudges up to
0.40 m, which is right for a typed goal and wrong for a ray, so a nudge is
returned as a NAMED REFUSAL instead.

### 2.5 TWO CLAIMS THAT DID NOT SURVIVE CHECKING

- **A "false positive at conf 0.335" on `capture_study/samples/000201.jpg`
  DOES NOT REPRODUCE.** Letterboxed through the real ONNX at conf 0.05, the
  only detections across all 14 frames are 000036 at 0.1439 and 000094 at
  0.1537. **Max confidence anywhere is 0.154**, so there are no false
  positives above the 0.25 threshold on that set. If that figure is quoted
  anywhere, it is wrong.
- **I claimed the camera height was randomised. IT IS NOT.** See section 4.

### 2.6 THE INTRINSICS ARE MEASURED NOW, AND THE SPEC WAS RIGHT

`capture_study/frames.jsonl` carries device-reported intrinsics on all 277
rows: `fx 643.3673`, `fy 641.6324`, `ppx 646.8617`, `ppy 406.3028`,
inverse_brown_conrady with real non-zero coefficients.

```
   measured / spec = 643.3673 / 640 = 1.0053   (+0.53%)
   10 cm code decode range   1.524 m -> 1.532 m
```

So unlike REALSENSE_PLAN 10.3's 1.62x correction, **this spec figure was
right**, and every conclusion resting on it stands. A confirmation is worth
recording as much as a correction.

---

## 3. VERIFIED, AND WHAT IS NOT

Verified on the Mac (python3.10, torch 2.6, numpy 2.2, onnxruntime 1.23.2):

```
   run_all_tests.py     34 passed, 0 failed, 3 skipped
   verify_fixlists.py   192 -> 395 checks
   sim/tests            all six pass
   expert gate          PASSED. path ratio 0.851-0.887 (gimbal scripted),
                        0.826-0.900 (gimbal off)
   64-env sanity run    PASSED on every CLAUDE.md 13.8 criterion, 6m14s
   box detector         verified end to end on the REAL ONNX weights
```

Both gates now cover section 25's narrow rooms for the FIRST time - 25.7
recorded that no suite had ever been run against them.

**NOT verified: NOTHING HAS TOUCHED HARDWARE.** No gimbal, no serial port, no
camera, no tank on the machine any of this was written on. Specifically:

- every gimbal limit is a PLACEHOLDER, `LIMITS_MEASURED` is False, and the
  Waveshare wire protocol is read out of the vendor's firmware source rather
  than measured. The two highest-risk assumptions are **`PAN_SIGN`** (firmware
  X right-positive, inferred from a UI label, and NOT resolvable by read-back
  because a flip flips both sides self-consistently) and **`SPD:0, ACC:0`
  meaning board-default speed rather than zero**.
- the extrinsic calibration is tape with `calibrated: false`, and **there is
  no tool in this repo that solves LiDAR-to-camera extrinsics**. Checked.
- `measure_near_field.py` has still never been run, so `MIN_RANGE_M` 0.52 is
  a spec sheet in four places.

---

## 4. THE CAMERA HEIGHT IS NOT RANDOMISED, AND IT SHOULD BE

Pranav asked for `RAND_CAM_HEIGHT_M = (0.3564, 0.5700)` - the current height
minus 0.05, up to 0.57 - so the policy learns across the range and **the camera
can be raised later without retraining**. The agent for it died before landing
anything.

```
   LENS_HEIGHT_M      0.4064      a single fixed value
   RAND_CAM_HEIGHT_M  ABSENT
```

What IS randomised: `RAND_CAM_HFOV_DEG`, `RAND_CAM_VFOV_DEG`,
`RAND_CAM_MIN_RANGE_M (0.52, 0.65)`, `RAND_CAM_SIGMA_SCALE (1.0, 2.0)`,
`RAND_CAM_FLOOR_TILT_DEG (0, 0.5)`, `RAND_CAM_FLOOR_BIAS_M (+/-0.005)`,
`RAND_CAM_TILT_BIAS_DEG (+/-1.0)`.

The gimbal SLEW RATE is also a single placeholder (180 deg/s, a spec sheet
derated by a third), and **both sweep periods scale as 1/rate** - CRUISE
12.06 s, SCAN 4.44 s. So a slower servo means the trained sweep is a fiction.

**Consequence: training now is correct for the tank AS IT STANDS, and raising
the camera or finding a slow servo costs a second run.** Landing both
randomisations is about an hour and removes the gimbal bench from the critical
path entirely.

---

## 5. WHAT TO DO, IN ORDER

1. **Close the test gaps in section 0.** `test_runtime_v3` on the 263 state
   first; it is the section-22 guard.
2. **Land `RAND_CAM_HEIGHT_M` and the slew randomisation** (section 4).
3. **Phase A:**
   `python train_v2.py --num_envs 4096 --max_iterations 1500 --max_level 4 --gimbal scripted`
   1500 not 2000: the last run was flat from about iteration 1800. Read the
   printed `steps/s` rather than any wall-clock table; `colab_setup.md`'s was
   stale by 3.6x once. Colab clones the DEFAULT BRANCH, so the work must be on
   `main` (it is).
4. **Phase B:** the same with `--gimbal learned --resume_ckpt <phase A>`.
5. **Bench work, in parallel with training, none of it needing a box, an empty
   room or a raised camera:**
   - `measure_gimbal.py --self-test`, then `--port /dev/ttyUSB0 --phase afbcs`.
     The tank does NOT move; the camera does. Watch the USB cable - a 360 pan
     unit with a cabled payload can wrap it.
   - `measure_camera_tilt.py`, `measure_near_field.py` - camera only, no ROS.
   - a driving recording, `./run_tank.sh --drive --camera local
     --camera-record sessions --camera-record-hz 2 --gimbal /dev/ttyUSB0`,
     **bookended by two stationary periods in the SAME PLACE**. That control
     is worth more than the driving data: a near return that survives a full
     stop is memory, not geometry (20.1).
6. **Write the extrinsic calibration tool.** It does not exist and every box
   position and every coloured voxel inherits its error.
7. Raise the camera to 0.52 m (section 2.2).

**Still open from before and untouched:** the I2C harness wants reseating
(16.4), there is no hardware kill on the motor supply (16.12), and the LiDAR
mount wants threadlock rather than a fourth tightening (20.14).

---

## 6. THINGS THAT WILL MISLEAD YOU

- **`CLAUDE.md` stops at section 27** and describes a world with no gimbal and
  no camera in the driving loop. This file supersedes it on those subjects.
- **A green suite is not coverage.** See section 0.
- **`box_detector` reports the class name `item`, not `box`**, because
  `single_cls=True` renamed it. `data.yaml` says `box`. Nothing matches on the
  name today.
- **`box_detector_out/` is in LFS**, scoped to that directory on purpose:
  there are 124 checkpoint `.pt` files tracked as ordinary blobs and a
  repo-wide `*.pt` pattern would try to convert every one.
- **Do not quote 264, 278, 316, 367 or 381 as the check count.** Every one was
  true when measured and the file grew underneath. It is 395 now, and it will
  move again. Quote what you measure, when you measure it.
