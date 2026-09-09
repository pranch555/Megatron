# HANDOFF.md - start here in a new session

Last updated **2026-08-18**, after a full diagnosis of the failed 2026-08-17
drive and a rebuild of the reward, the sensing and the training world.

**Everything below section 0 is older. Read section 0 first: it supersedes
parts of it.**

> **2026-08-20: `CLAUDE.md` sections 12 and 13 are NEWER THAN THIS FILE and
> supersede parts of section 0.** The two changes that matter most when
> reading anything below:
>
> - **The observation is 258 dims, not 144.** The sensing geometry moved to a
>   150 deg forward fan of 50 rays plus 13 coarse rear sectors, and every
>   offset is DERIVED from `sensor_fan.py`. Wherever section 0 says 112, 144
>   or "32 rays", read the current formula out of the code instead.
> - **The policy decides at 12.5 Hz**, one decision per sensor refresh, held
>   for 4 body steps. `gamma`/`lam` are 0.99 / 0.88 in 80 ms steps, which is
>   not the 0.997 / 0.97 section 0.5 records for 50 Hz steps.
>
> Section 0's DIAGNOSES are all still valid - they are why the current code
> looks the way it does. It is the NUMBERS that have moved on.

---

# 0. SESSION OF 2026-08-17/18

## 0.1 What happened, in one paragraph

The v2 one-network policy was deployed for the first time and drove into a bag
instead of around it. Diagnosing that turned up **eight defects in the deployed
code and thirteen in the training**, nearly all of them the same shape:
information that was thrown away, or a number that was wrong. All the training
defects are fixed and test-pinned. Three deployment defects are found but NOT
yet fixed. The whole stack now runs on plain python plus torch with no Isaac
Sim anywhere, so it trains on Colab.

## 0.2 THE DRIVE ITSELF - the logs do not contain a drive

`logs/drive_v2_2026-08-17_17-22-54.jsonl` and `..._17-26-17.jsonl` are the only
v2 drives. Measured from them:

| | 08-12 drives (worked) | 08-17 drives |
|---|---|---|
| Net displacement | 1.73 m and 1.94 m | **0.007 m and 0.003 m** |
| Max per-odom-frame jump | 50 to 59 mm | **9 mm** |

Over 120 seconds the pose wandered inside a 17 x 15 mm box. That is FAST-LIO's
stationary jitter. `ray[0]` sat at exactly 0.600 m and `ray[1]` at 0.550 m for
the entire two minutes, so the scene never changed either. **The tank was
commanded at 5.89 / 8.18 rad/s continuously and did not move.** The morning of
that day was spent writing `i2c_continuity.py`, `pinprobe.py` and
`wiretest.py`, which are harness-continuity tools, so look at the motor path
first.

Replaying every logged observation through `v2b_model_3999_FINAL.pt`
reproduced the logged wheel commands to **+-0.002 rad/s**, which confirms the
pipeline model. The policy output was **a = [+1.000, +1.000]** on 94% and 99.7%
of steps: saturated, for two minutes.

Geometry read off the rays: a flat face at x ~ 0.52 to 0.60 m spanning
y = -0.69 to +0.11, and a second at y ~ -1.05 m. A corner, with the goal 2 m
ahead through it. The safety layer never fired: min forward ray 0.525 m against
a 0.25 m stop distance.

## 0.3 DEPLOYMENT DEFECTS - three are still open

| # | Defect | Status |
|---|---|---|
| 1 | **Time dilation inverted AND should not exist.** `control_node.py:261-264` does `policy.step(v*k, w*k)` then `wl /= k`. `control_node_v2.py:333-335` does `policy.step(v/k, w/k)` then `cmd_to_wheels(cv*k, cw*k)`. Both directions flipped. Below saturation this makes per-step displacement **2.31x** what training used. And `RETRAIN_PLAN` G.5.9 says plainly "no time dilation needed at V_MAX 0.31", so `--time-scale` should be **1.0**, not the 1.52 it defaults to. | **OPEN** |
| 2 | **`--floor-z` defaulted to 0.0**, correct value about -0.25. That puts the 0.07-0.35 m band at **0.32-0.60 m above the real floor**. The tank is 0.3048 m tall with the LiDAR fitted, so it is blind to essentially everything it can hit. Measured against generated worlds: it would see **0.4%** of what can stop it. | FIXED, floor now tracked |
| 3 | **Level calibration 3 to 4 degrees stale.** `tank_level_calib.json` says 29.719 deg; `tank_range_accuracy.json` measured 32.754 to 33.87 the same day by the identical method. 4 degrees displaces a point at 3 m by **21 cm** against a 28 cm band. | FIXED, plane fit absorbs it |
| 4 | **Range accuracy FAILED.** range_scale 1.065 to 1.070, height_scale 1.045, verdict "FAIL" in the file. The L2 reads 6.5 to 7% long against tape. | recorded, not corrected |
| 5 | **No `--vel-from-wheels`.** `TANK_SPEC` lists it as on. Pose differentiation on a STATIONARY tank showed up to 0.109 m/s (35% of V_MAX) and 0.266 rad/s (44% of W_MAX) of pure noise on obs idx 10/11. | **OPEN** |
| 6 | **The v2 logger writes no config header.** v1 saved ckpt, goals, dry_run, max_wheel, stop_distance. v2 saves nothing, so a run is not reconstructible - which is why it is still unknown which `--floor-z` was actually used. | **OPEN** |
| 7 | **`control_node_v2.py` has zero tests.** `test_runtime_v2.py` passes 26/26 but covers only `tank_runtime_v2.py` and `ray_extractor_v2.py`. Both of the top defects live in the untested file. | OPEN |
| 8 | **The planner commits to a 0.38 m gap.** Measured. The chassis diagonal is 0.3594 m and the narrowest doorway in the whole curriculum is 0.70 m, so the planner routes through gaps half the width of anything the policy ever practised. | recorded |

**Two numbers in rows 2 and 3 are dated, not current** (noted 2026-09-08, rows
left as written). The tank measured 0.3048 m with only the LiDAR fitted; the
gimbal, the RealSense and the riser that lifts the lens clear of the LiDAR take
it to a taped **0.4318 m**. The sensing band followed it: the lid is
`0.4318 + 0.048 = 0.480 m`, so the band is 0.07-0.48 m and 0.41 m tall rather
than the 0.07-0.35 m and 28 cm quoted above. The DEFECTS those rows describe
are unaffected - a band in the wrong place relative to the floor is wrong at
any lid - and both are still fixed.

## 0.4 TRAINING DEFECTS FOUND, all measured, all fixed

Measured by loading `v2b_model_3999_FINAL.pt` into the real task and running
144,000 control steps, plus direct probing of the network.

1. **The throttle escaped its own action box.** Median raw output **+1.65**,
   clipped on **76.7%** of steps, and P(a sampled throttle lands below full
   speed) = **0.03**. rsl_rl emits an unsquashed Gaussian and the env clamps
   it, so beyond the clip the reward is flat and nothing stops the mean
   walking off. In 97% of samples the body executed V_MAX regardless of the
   network. **The speed gradient was identically zero.**
2. **Slowing down cost double.** The clearance penalty was charged per STEP,
   and time in the band is inversely proportional to speed: same wall, same
   lane, 95 steps and -15.27 at full speed against 190 steps and -30.55 at
   half. Conditional on being near an obstacle, maximum throttle was optimal.
   Confirmed behaviourally: mean speed 0.276 m/s at under 5 cm clearance
   against 0.279 m/s in the open, and all 16 recorded collisions at 85% of
   top speed with no deceleration in the preceding half second.
3. **No term anywhere rewarded braking.** `unknown_caution` was the only
   speed-dependent term and it keys on map validity, not proximity.
4. **The policy could not observe what it was charged for.** `SELF_RADIUS`
   0.20 masks ray returns inside 0.20 m of the CENTRE, and rays are cast from
   the centre while the chassis half-width is 0.0953 m. So it was blind within
   0.105 m of its own flanks, which is **64%** of the shaping band. A ridge
   fit of the clearance penalty against the full observation gave
   **R^2 = 0.026**: 97.4% of that penalty was unpredictable noise.
5. **The credit window was shorter than the stopping distance.** gamma 0.99 x
   lam 0.95 gives 16.8 steps = **0.104 m** at V_MAX. The perceive-decide-stop
   chain is **0.190 m** (0.081 ray age + 0.031 command filter + 0.079 coast).
   Braking had to begin 0.065 m before the reward said anything.
6. **Progress fired one step in eight.** The tank covers 6.2 mm per step and
   the geodesic grid is 50 mm, so it read the same number about eight times
   running: `progress` was exactly zero on **90.2%** of steps. An audit blamed
   over-inflation of the reward field; measuring it showed **0.0%** of those
   zeros came from an infinite geodesic. The diagnosis was wrong and the
   change made on it was reverted. The real cause was grid quantisation.
7. **Collision was terminal**, so the policy had never once acted from a state
   in which it was touching something. Everything after a real bump was drawn
   from a distribution with zero training mass. It is also why the
   `V_MIN = -0.10` reverse gear, described in the code as "for extraction",
   was never learned: extraction ended the episode.
8. **The map erased what it could not see.** Every cell faded 2% per scan
   regardless of whether the sensor was pointed at it. With a 157.5 deg rear
   blind arc, anything turned away from fell below the occupied threshold in
   46 scans = **3.7 s = 1.1 m of driving**, and measured end to end, at 4.7 s
   the planner routed straight back through a barrier it had just avoided.
9. **Nothing in the world had a height.** Every obstacle was a 2D cell,
   infinitely tall, always in the band, always seen. Across 22,400 audited
   sensor frames there was **essentially no case** of solid-but-unseen. The
   policy had no defence because it had never needed one.
10. **Nothing ever landed in the 0.033 to 0.07 m trap** - taller than the
    ground clearance so it stops the tank, shorter than the band floor so it
    cannot be seen. Measured over 300 rooms: **zero** such obstacles.
11. `centering` units bug: `self.rays` are normalised by RAY_MAX_M, so the
    bare `< 0.5` threshold meant **1.5 m** and the effective weight was
    -0.0167 per metre rather than -0.05.
12. `unknown_caution` was dead: fwd_known >= 0.999 on 99.9% of steps, term
    mean -0.0000025, and even at its theoretical maximum charging full speed
    into fully unmapped space still paid **+0.021** per step.
13. The quadratic half of the dither term was 1540x smaller than the flat
    per-flip half and never decided anything.

## 0.5 WHAT CHANGED

### Reward, `sim/tank_task.py`

| Constant | Was | Now | Why |
|---|---|---|---|
| `W_ACTION_OOB` | did not exist | **-0.5** | defect 1; without it there is no speed gradient |
| `W_CLEARANCE` | -2.0 flat | **-0.25** x speed, with a `CLEARANCE_STATIC_FRAC` 0.35 floor | defect 2 |
| `W_APPROACH` | did not exist | **-0.5** x speed squared | defect 3; this is the term that pays for braking |
| `CLEARANCE_TARGET_M` | 0.15 | **0.30** | defect 5; 0.125 m is 1.52x too narrow to brake in |
| `W_COLLISION` | -20.0 | **-8.0** | repriced once it stopped being terminal, see 0.6 |
| `W_CONTACT` | did not exist | **-0.15** per step | drip while wedged |
| `CONTACT_LIMIT_STEPS` | n/a | **500 (10 s)** | set on request; getting unstuck is a manoeuvre, not a reflex |
| `W_UNKNOWN_CAUTION` | -0.1 | **-0.5** | defect 12 |
| `W_DITHER` quadratic | active | retired | defect 13 |
| `_lookup` | nearest cell | **bilinear** | defect 6; zeros fell 90.2% to 24% |
| collision | terminal | **non-terminal**, motion into geometry refused, yaw retained | defect 7 |

### PPO, `train_v2.py`

`gamma` 0.99 -> **0.997**, `lam` 0.95 -> **0.97**. GAE window 0.104 m -> **0.188 m**,
which finally covers the 0.190 m stopping chain. Value half-life 1.38 s -> 4.61 s.

### Sensing, changed IDENTICALLY in sim and on the robot

- **`RAY_MIN_M = 0.10`** split out of `SELF_RADIUS`. The 0.20 stays as the
  CLOUD self-filter, because the chassis circumradius is 0.1797; only the ray
  march floor drops. Blind fraction of the shaping band: **64% -> 1.7%**. An
  object against the front bumper used to read **3.000 m**; it now reads 0.100.
- **Decay applies only to cells the current scan looked through.** A wall
  survives 19 s of looking away (tested); a thing that genuinely moved is
  still forgotten in about 4 s (tested).
- **New low-obstacle channel**, observation **112 -> 144**. Indices 112..143
  are 32 ray distances to the nearest thing below the band, same convention,
  normalised by **1.5 m not 3.0**. Sim and robot implementations cross-checked
  to **0.00e+00** over 15 random poses, and that check is permanent.
- **`floor_plane.py` (new)** fits a PLANE to the cloud every scan, so it
  corrects the floor offset and residual mount tilt together. Exact to 0.0 mm
  with up to **95% of the floor covered in objects**, because an object can
  only push a return UP, so the lowest return in each 0.25 m patch is unbiased
  under clutter. `--floor-z` now defaults to tracking.

### World, `sim/world_gen.py`

Obstacles carry a **height**. `WALL_HEIGHT_M` 2.0, `CLUTTER_HEIGHT_M`
(0.035, 0.60), `LEG_HEIGHT_M` (0.15, 0.80), `DYN_HEIGHT_M` 0.50, and new
`LOW_HEIGHT_M` (0.004, 0.030) for cables and small items. Solid is
`height > GROUND_CLEARANCE_M`; visible is `height >= band_lo`, where band_lo is
drawn per episode from `BAND_LO_RANGE_M` (0.05, 0.25) to model the calibration
error the robot actually meets.

Measured: **~45% of rooms from level 2 up now hold something solid the tank
cannot see**, and **16%** hold an object in the 0.033 to 0.07 m trap. Both were
0%.

Crossing low clutter costs momentum (`CROSS_DECEL` 0.55 m/s^2 scaled by height
over clearance), applies a per-episode-signed yaw kick (`CROSS_YAW_KICK` 2.5),
and **stalls** the tank below `CLIMB_V_MIN` 0.08 m/s on anything over
`CLIMB_FREE_H` 0.012 m. Measured: a cable crosses at any speed and pushes it
1.7 deg off course; a 30 mm item crosses at speed but stalls it if it crawls.

## 0.6 TWO BUGS THE 64-ENV SANITY GATE CAUGHT, both introduced by these changes

**This is the strongest argument for never skipping the gate.** Both were
invisible to reasoning and obvious within 60 iterations.

1. **`W_COLLISION` -20 was priced for a terminal event.** Once contact stopped
   ending the episode, a random policy re-entered contact **6.4 times per
   episode** and was charged **-128** against about +150 for a whole good
   episode. Collisions were 85% of the entire signal. Repriced to -8.
2. **The policy learned to sit completely still.** Mean speed **-0.0006 m/s**.
   Scaling BOTH clearance terms by speed made stopping free of them, and the
   widened band meant driving near a wall cost **8.7x** what progress paid.
   Fixed with the `CLEARANCE_STATIC_FRAC` floor and a rescale to about 2.4x.

After both fixes the gate shows: moving again, curriculum off zero,
`action_oob` decaying to ~0 within 40 iterations, no NaN, all terms present.

**Honest limit: 120 iterations at 64 envs is about two iterations' worth of
experience at 4096.** The gate proves it is not broken. It cannot prove it
learns well. Expect to tune the reward once after the first real run.

## 0.7 NEW FILES

| File | What |
|---|---|
| `floor_plane.py` | fits the floor plane from the cloud every scan |
| `test_floor_plane.py` | including the cluttered-floor case, up to 95% covered |
| `test_retrain_fixes.py` | **run this before any retrain.** Every check names the measured defect it guards |
| `measure_floor_noise.py` | one stationary scan; recommends the band floor. Writes nothing |
| `colab_setup.md` | the Colab guide |
| `Tank_Train.ipynb` | install, mount Drive, gate, train, resume |

## 0.8 TRAINING ON COLAB - there was never an Isaac Sim dependency

Verified: the only mentions of Isaac anywhere in `sim/`, `train_v2.py` and
`tank_env_v2.py` are Windows paths in docstrings. All suites run under plain
`python3` with torch and numpy alone.

```
pip install -q "rsl-rl-lib==3.0.1" tensordict tensorboard
```

The PyPI name is `rsl-rl-lib`, the import is `rsl_rl`. **`tensorboard` must be
in that line**: rsl-rl-lib 3.0.1 does not declare it but imports it partway
through `learn()`, so without it the run dies AFTER building every environment.

| GPU | num_envs | 2000 iterations |
|---|---|---|
| T4 16 GB | 4096 | 5.5 to 9 h |
| L4 24 GB | 4096 | 2.5 to 3.6 h |
| A100 40 GB | 4096 | 1.2 to 1.8 h |

Memory is ~327 KiB per env plus about 1 GiB fixed, so 4096 envs is about
2.6 GiB and none of these cards is memory limited. **Keep num_envs at 4096
regardless**: it is really the PPO batch knob (24 x num_envs into 4
minibatches) and the recipe was tuned there. Wall-clock figures are
extrapolated from the 16.2k steps/s Windows measurement and are the softest
numbers here; trust the 2-minute gate's printed steps/s over them.

## 0.9 COMPUTE IS NOT A CONSTRAINT

Timed on a laptop with a realistic 20,000 point cloud:

| Step | Time | Rate |
|---|---|---|
| Floor plane fit | 2.58 ms | 12 Hz |
| Occupancy grid update | 1.18 ms | 12 Hz |
| 32 rays | 0.08 ms | 12 Hz |
| 64 rays (with the low channel) | 0.13 ms | 12 Hz |
| Wavefront + waypoints | 0.29 ms | 10 Hz |
| Policy forward pass | 0.08 ms | 50 Hz |

**53.7 ms per second of driving = 5.4% of one core**, single threaded, on a
6-core Orin Nano. The low channel costs 0.05 ms. Every failure so far has been
a wrong number or discarded information, never a lack of compute. The 33 Hz
loop rate is the time-dilation setting, not a compute limit.

## 0.10 WHAT THE TANK CAN SEE NOW

| Height | Stops the tank? | Saw it before | Sees it now |
|---|---|---|---|
| under 33 mm | no, drives over | no | **yes**, low channel |
| **33 to 70 mm** | **yes** | **no** | **yes**, low channel |
| 70 to 350 mm | yes | yes | yes, main band |
| over 350 mm | yes unless it fits under | yes | yes |

Range 3 m main, 1.5 m low, across the forward half. **1.5 m is physics, not
caution**: the beam rings land on the floor at a spacing growing with the
SQUARE of range (52 mm at 1 m, 447 mm at 3 m), so past ~1.5 m a small object
falls between rings. Claiming range beyond that would report "clear" about
ground never sampled, which is exactly what lost the bag.

Permanently invisible, physics not software: glass and mirrors; very dark or
soft surfaces at grazing angles; the rear arc until it turns.

## 0.11 OPEN, IN ORDER

1. **Why the tank did not move.** Bench it with tracks in the air. Nothing
   else is testable until it drives.
2. **The caution dial, UNDECIDED.** One extra observation input, a
   runtime-settable careful-versus-fast value randomised during training.
   Costs one dimension now, costs a whole retrain later.
3. **Run `measure_floor_noise.py`.** One stationary scan decides whether the
   band floor can drop from 7 cm to about 5 cm, shrinking the trap window.
   NOT blocking: `BAND_LO_RANGE_M` already covers 0.05 to 0.25.
4. **The three open deployment defects** in 0.3: time dilation, the config
   header, `--vel-from-wheels`.
5. `room_band.npz` **is missing from this folder.** `play_v2.py --room` needs
   it. It only ever existed at `C:\tank_rl\room_band.npz`. Not needed to
   train; it is the held-out exam.

## 0.12 SUGGESTED, NOT YET BUILT

Ranked by value:

1. **Turn on arrival headings.** Observation slots 6, 7 and 8 already exist
   for "arrive facing this way" and are permanently zero. The camera goal
   source on the roadmap needs them. Switching them on now is structurally
   free; later it is another retrain.
2. **Spawn ~10% of episodes already in contact**, so extraction is practised
   from step 0 rather than met by accident.
3. **Drop the occasional scan.** Real LiDAR loses frames; the sim always
   delivers. A dropped scan means driving on stale rays for 80 ms.
4. **Randomise the ray noise** instead of pinning it at the one measured value.
5. **Model straight-line wheel slip.** Turning gain is randomised, forward
   slip is not, and a 2.8 kg tank on carpet slips.

Judged not worth it for now: moving obstacles that stop and block a doorway;
in-episode battery sag.

---

# ARCHIVE: everything below is from 2026-08-13 or earlier

---

## Do I still need the robot? NO - but copy these first

**The hardware characterisation is complete.** Every constant the simulator uses
was measured, cross-checked, and written to a JSON on this machine. Nothing in
the remaining build needs the tank or the LiDAR.

**Copy the WHOLE folder** (6.3 MB excluding `.venv`), not just the sim files.
Two things in it cannot be regenerated without the robot:

| What | Why it cannot be recreated later |
|---|---|
| `logs/*.jsonl` (3.6 MB, 6 drives) | Real hardware step logs. **Plan section P item 5** validates the retrained policy by replaying these through the sim and checking the commands match. Without the robot there is no way to make more. |
| `tank_*.json` (7 files) | The provenance for every number in `sim/tank_spec_sim.py`. The constants are already hardcoded, but if a sim/real mismatch shows up in training these are the only record of how each was obtained. |

The one accepted risk: if validation reveals a mismatch that needs a NEW
measurement, that needs the robot back. Given every constant was cross-checked
by at least two independent methods, that is unlikely but not impossible.

Still unmeasured, and deliberately dropped: **where the mass sits fore/aft**.
It only affects tipping, which this tank does not do.

---

## State of play

The tank **drives autonomously on real hardware** using the ORIGINAL
checkpoints: reaches goals, avoids real obstacles, best run traced a path 1.02x
the straight-line distance. Everything that was wrong turned out to be plumbing,
and all of it is fixed and documented.

The project is now mid-way through a **full retrain from scratch**. No existing
checkpoint will be reused; `model_2200.pt`, `model_2999.pt` and `model_3798.pt`
are reference baselines only.

---

## Read these first

| File | What it is |
|---|---|
| `TANK_SPEC.md` | Every measured property of the real robot, with the method for each. Nothing in it is a guess. |
| `RETRAIN_PLAN.md` | Every assumption to fix, rated HIGH/MED/LOW, plus **Q0 build status** and **Q build order**. |
| `CLAUDE.md` section 11 | Hardware bring-up: the four silent perception bugs and the quirks that cost the most time. |
| `CONTROL_API.md` | The seams `control_node.py` v2 must have for a future UI. |

---

## The architecture, decided

**ONE network, not two. The Task A driver is deleted.**

```
[goal] + [32 rays] -> POLICY (112-dim -> v_cmd, w_cmd) -> arithmetic -> wheels
```

The Hiwonder board closes its own wheel-speed loop to 1% (measured), which is
the job the driver network did. See `RETRAIN_PLAN.md` section 0.

**Mission:** map an unfamiliar room, store the map, then drive to any point in
it. Only local following is learned; mapping, frontier exploration and planning
are classical.

---

## BUILD STATUS

Everything is pure torch with no Isaac Lab dependency, so every suite runs under
plain `python` as well as `isaaclab.bat`.

| Module | Status | Verification |
|---|---|---|
| `wavefront.py` | **DONE** | 43 checks, 200 random maps vs independent Dijkstra, exact |
| `sim/tank_spec_sim.py` | **DONE** | every constant sourced from TANK_SPEC.md |
| `sim/tank_dynamics.py` | **DONE** | 51 checks against MEASURED behaviour |
| `sim/sim_grid.py` | **DONE** | 33 checks, rays match the deployed extractor exactly |
| `sim/footprint.py` | **DONE** | 20 checks, SDF vs polygon reference to 9e-8 m |
| `sim/world_gen.py` | **DONE** | 33 checks, rooms sealed + drivable at all 8 levels |
| `sim/tank_task.py` | **DONE 2026-08-13** | 95 checks: all 112 obs indices field by field, all 12 reward terms, the F.2 magnitude ratios, geodesic-positive-around-a-wall, the settle gate, the replan clamp, ray-hold refresh semantics |
| `tank_env_v2.py` + `train_v2.py` | **DONE 2026-08-13** | rsl_rl 3.0.1 VecEnv + PPO, trained 12 smoke iterations end to end on the GPU; 28.4k steps/s at 4096 envs, ~3.5 s/iteration |
| Play / eval with smoothness metrics | to do | **THE NEXT TASK** |

### What verifying tank_task found (2026-08-13)

The suite proved all seven items it was written to prove, and found two real
defects on the way. Both are fixed and now pinned by permanent checks:

1. **The sensor saw a TRANSPOSED world** - the second silent transpose, see
   CONVENTIONS 1b below. Collision and clearance were correct the whole time;
   only the rays and validity flags were wrong. Training on it would have
   taught the tank to swerve around obstacles that are not there.
2. **The grid was built at 128 sensor rays**, half the 256 that `sim_grid.py`
   requires. The observed mask developed holes at range, the measured 9/16
   stationary coverage collapsed to 2/16, and forward validity while driving
   sat at 89% instead of 100% - corrupting exactly the signal the flags carry.
   `tank_task` no longer pins the count; it inherits the module default.

### MODULE 4, BUILT AND SMOKE-TESTED 2026-08-13

Two new files at the repo root (they need rsl_rl + tensordict, so they run
under isaaclab.bat's python; `sim/` itself stays plain-python importable):

- `tank_env_v2.py` - `TankVecEnv`, the rsl_rl **3.0.1** adapter (TensorDict
  obs, `obs_groups`, `time_outs` extras - written against the INSTALLED
  rsl_rl source, not remembered API). It owns auto-reset (done envs return
  post-reset observations, as the runner requires), the L.6 curriculum
  (promote on settled final-goal arrival, demote on collision, hold on
  timeout, meter = `Curriculum / mean_level`), and timeout bootstrapping.
- `train_v2.py` - section N recipe verbatim: [128,128,64] ELU, entropy 0.0
  + MIN_NOISE_STD 0.15 floor clamped after every update, lr 5e-4 adaptive at
  desired_kl 0.01, 24 steps/env, save every 100. `--resume_ckpt` = additional
  iterations. Logs to `C:/IsaacLab/logs/tank_v2/<timestamp>/`.

Integration changes made to verified modules (suites re-run, all green):

- `tank_task._replan(idx)` is now PARTIAL: fields recompute only for envs
  that reset or advanced a goal. `prev_geo` / `prev_rays` reseed for those
  envs ONLY - the previous full-batch overwrite would have zeroed every
  env's progress reward on nearly every training step at 4096 envs.
- **Rays now refresh every `RAY_HOLD_STEPS` (4) control steps and HOLD in
  between**, per spec D 3.3 (12 Hz cloud vs 50 Hz loop). This makes the
  frame stack a genuine previous-refresh frame (per-step stacking carried no
  motion signal) and roughly doubled training throughput. Collision and
  clearance remain per-step - physics, not sensing.
- `world_gen._rasterise` vectorised: the per-env python loop would have
  dominated every step once the curriculum reached level 5.

Measured on the RTX 4000 Ada: 28.4k steps/s at 4096 envs (~3.5 s/iteration,
2000 iterations in about 2 hours), 3.8k at 256, build time 26 s at 4096
(per-env numpy room generation, one-time). Trained 12 smoke iterations end
to end: episodes flow, resets stagger, progress term positive, std anneals.

Commands (no viewer exists for the analytic body - the sanity gate is the
printed metrics, `Curriculum / mean_level` above all):

```bat
cd C:\IsaacLab
:: sanity gate, ~2 min - MANDATORY before any long run
.\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 64 --max_iterations 30
:: full run
.\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 2000
:: tensorboard
.\isaaclab.bat -p -m tensorboard.main --logdir C:/IsaacLab/logs/tank_v2
```

### TRAINING RUN 1, in progress 2026-08-13

Live at `C:/IsaacLab/logs/tank_v2/2026-08-13_16-06-26/` (resumed from
`2026-08-13_15-09-18/model_300.pt` after an accidental interrupt).

Backed up in `checkpoints/`: **`v2_model_1300.pt`** and `v2_model_1200.pt`.
These are the run-1 keepers so far; they are NOT yet validated.

Resume the run (`--max_iterations` means ADDITIONAL iterations):

```bat
cd C:\IsaacLab
.\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 700 ^
    --resume_ckpt C:/IsaacLab/logs/tank_v2/2026-08-13_16-06-26/model_1300.pt ^
    --start_level 5
```

**Progress observed** (iteration : mean_level : progress/step):

```
  100 : 0.77 : 0.0358      the curriculum fix working - it was pinned at
  367 : 4.62 : 0.0286      0.0000 for the whole first attempt
  429 : 4.64 : 0.0276
  713 : 4.68 : 0.0316      apparent plateau: +0.04 over 284 iterations
  978 : 4.95 : 0.0343      plateau BROKE - the fleet was redistributing
 1300 : ~5.2 : -           (extrapolated; run stopped here by hand)
```

The curriculum plateau at ~4.67 was NOT a wall. `progress` kept climbing
throughout, which is the real learning signal: getting more efficient while
the rooms get harder.

**Fixed-difficulty baseline, `model_700`, level 3, 12 episodes** (indicative
only, tiny sample, measured with `play_v2.py`):

| | value | bar |
|---|---|---|
| collisions | 8.3% | under 10% - PASSES |
| goals : collisions | 21 : 1 | D3 >= 3:1 - PASSES |
| path ratio median | 1.074x | hardware best 1.02x |
| path ratio p90 | 4.48x | 1 leg in 10 wanders badly |
| **slows on approach** | **19%** | **the worst number - blocks the camera pose** |
| time per goal | 10.9 s | slow; 75% of episodes time out |
| min clearance p5 | 0.032 m | passes within 3 cm, no margin |

The headline: training-log `collision_rate` of 0.65-0.75 is NOT the real
collision rate. At fixed difficulty with the deterministic action it is
8.3%. That is the selection effect CLAUDE.md warns about, and it means the
training numbers UNDERSTATE the policy.

### RUN 1 FINISHED, AND WHY RUN 2 IS NEEDED (2026-08-13)

Run 1: **2300 iterations, 98.3M timesteps**, final `mean_level` 4.94 of 7.
Keeper `checkpoints/v2_model_2299_FINAL.pt`. It is a competent driver.

**500-episode evaluation, level 3, deterministic, curriculum frozen:**

| | value | bar | |
|---|---|---|---|
| goals : collisions | **13.98 : 1** | >= 3:1 | PASSES, 4.7x over |
| collisions | 12.8% | under 10% | misses |
| path ratio median | 1.093x | hardware best 1.02x | good |
| path ratio p90 | 2.93x | | 1 leg in 10 wanders |
| slows on approach | 35.3% | | the weak one |
| timeouts | 76.2% | | see below |
| min clearance p5 | 0.023 m | | no margin |

**THE TASK WAS IMPOSSIBLE, AND IT WAS MY BUG.** Measured after the run:

```
policy drives at        91% of V_MAX at the median (56% of steps > 0.9 V_MAX)
mean generated route    9.88 m  (p90 14.9 m)
time a PERFECT driver needs   39.2 s
episode cap                   30.0 s
=> only 34% of generated routes were completable AT ALL
```

`reset_idx` drew 3-5 goals uniformly from the room with no check against the
clock. The tank was never slow - it was being graded on a clock it could not
beat, which is the whole 76% timeout rate. Worse, it spent most of every
episode in a state where arriving was impossible, so "hurry" and "stop
cleanly" were rarely both available - which is very likely why the
deceleration number never moved off ~35% in 2300 iterations.

**THE FIX (applied, test-pinned, 117 checks green):**

- `EPISODE_STEPS` 1500 -> **3000** (60 s), in `tank_spec_sim.py`
- `reset_idx` now trims the goal count to a ROUTE BUDGET: it estimates
  `route x PATH_RATIO_EST / V_MAX + goals x GOAL_OVERHEAD_S` and keeps only
  as many goals as fit in `ROUTE_TIME_FRAC` (75%) of the episode
- Measured after the fix: **100% of routes completable** (was 34%), worst
  case 45 s of a 60 s budget, still **3.48 goals** per episode so L.5's
  multi-goal training survives
- `test_tank_task.py` section 10 pins all four properties

### THE ZIGZAG, diagnosed 2026-08-13 (visible in the viewer)

The tank weaves instead of driving straight. Measured: **1.71 yaw sign
changes per METRE**, mean |w| 0.423 rad/s (70% of W_MAX). Two causes, both
fixed, both needing the retrain to take effect:

**1. The dither penalty was structurally blind to dither.**
`W_DITHER * max(0, -w_t x w_(t-1))` is QUADRATIC in w, and real oscillation
crosses zero SMOOTHLY. Measured |w| at the moment of a flip: **0.017 rad/s**,
so the term charged **0.00001 per step - 0.02% of a step of progress**. It
only bites on a violent instant reversal the policy never performs. Run 1
logged `dither: -0.0000` on every line while reversing steering 1.71 times
per metre; that zero was the term failing to measure, not the tank behaving.
FIX: added `W_DITHER_FLIP = -0.05`, a FLAT cost per sign change, which sees
every reversal regardless of amplitude. One flip now costs 81% of a step of
progress; a smooth route needing a few genuine reversals still pays almost
nothing.

**2. The waypoint was jittering 15 degrees, and it was a sim-real mismatch.**
`_descend_waypoints` measured arc length from the robot's CELL CENTRE and
snapped the result to a 10 cm plan cell, so the waypoint hopped a mean
**0.136 m** on every 10 Hz refresh - 15.2 deg of bearing swing at the 0.5 m
lookahead. The DEPLOYED `wavefront.waypoints()` interpolates, so the robot
would have received a smoother stream than the policy trained on.
FIX: the polyline now starts at the robot's TRUE position and interpolates
onto the exact lookahead. Measured after: a 5 mm robot move shifts the
waypoint **8.8 mm** instead of jumping a whole 100 mm cell.

**Honest caveat:** re-running the RUN-1 policy with jitter-free waypoints
gave **1.80 flips/m, i.e. no change**. The wobble is a LEARNED behaviour,
acquired because nothing ever charged for it - not a direct response to the
jitter. So fix 2 is correct on its own merits (sim-real parity) but fix 1 is
the one expected to straighten the driving, and only after retraining.

---

## CHANGE LOG, 2026-08-13/14 - every change, why, and how it was verified

Fifteen changes across one session. Grouped by what caused them. Every one is
pinned by a check in `sim/tests/test_tank_task.py` (122 checks) unless noted.

### A. Found by WRITING the tank_task test suite (before any training)

| # | Change | Why | Verified by |
|---|---|---|---|
| A1 | `tank_task.to_sensor()` added; truth grid transposed on its way to the SENSOR | **The policy's rays saw a TRANSPOSED world** while collision and clearance saw the true one. `sim_grid` indexes `[iy, ix]` (it copies the deployed `ray_extractor`), but `world_gen`'s header wrongly listed it as `[ix, iy]`. Training on this teaches the tank to swerve around obstacles that are not there and drive into ones that are. | test sections 1 and 9: an asymmetric off-diagonal slab must be sensed where it actually is, and ray 29 must NOT report the transposed copy |
| A2 | `SimOccupancyGrid` no longer pinned to 128 sensor rays | `sim_grid` documents 256 as the minimum; below it the observed mask develops holes at range. At 128 the measured 9/16 stationary coverage **collapsed to 2/16** and forward validity read 89% instead of 100%, corrupting the exact signal the validity flags exist to carry | test section 9: 9/16 stationary with sectors 5-11 blind, 16/16 after a pivot |
| A3 | `world_gen.py` header comment corrected | It was the source of A1. An earlier version listed `sim_grid` on the `[ix, iy]` side | comment only |

### B. Found by the three-agent PRE-TRAINING AUDIT

| # | Change | Why | Verified by |
|---|---|---|---|
| B1 | Waypoint `+2` now pays ONCE per goal leg (`wp_paid`) | It paid **every step** inside the radius. Measured: **+100 per second** of hovering versus +10 for actually settling - a direct reward for the 0.155 m orbiting the settle gate exists to kill | test section 10: 50 steps of hovering pays exactly +2 |
| B2 | **Decision D2 implemented**: the plan field is built from the policy's OWN accumulated grid, on a 10 cm grid, replanned ~2 s per env; the grid boots from `world.map` (which lies at levels 6-7) | The plan was descending waypoints on the pre-generated stored map, so below level 6 the policy trained on PERFECT waypoints - the opposite of D2 - and plan item L.4 (stale waypoints) did not exist at all | test section 10: an unobserved wall gives a straight-at-it waypoint, and after two refreshes the same planner routes around it |
| B3 | `COLD_START_FRAC = 0.30` | Every episode began with a full pivot scan, so validity flags sat at ~1 forever and `unknown_caution` / `reverse_blind` got almost no training signal | test section 10: cold 53% valid vs warm 100% |
| B4 | Latency frame ring, per-episode delay of 1-2 refreshes | Plan D 3.4, rated HIGH, was unimplemented. Total observation age is now 80-240 ms, bracketing the measured 60-210 ms | test section 10: delay 0 vs 1 delivery, and history ageing |
| B5 | Measured ray noise 0.0145 m now APPLIED at refresh | `RAY_NOISE_STD_M` was defined and never used; sim rays were exact | test section 10: hit-ray std 0.0139 m, a max-range miss stays exactly 3.0 |
| B6 | Mechanical pull remodelled as `yaw_pull` (rad of yaw per metre), applied AFTER the wheels | The old `+-0.04 rad/s` wheel bias was **smaller than the 0.2046 rad/s int8 quantisation step**, so each episode realised either NO pull or a full-count 5x pull, never the measured smooth +1.9 deg/m. The pull is track slip, so it belongs after the board where the speed loop cannot cancel it | `test_dynamics.py`: a commanded straight line curves at +1.90 deg/m |
| B7 | Pose drift (K 4.1): believed pose random-walks; observations and waypoint descent use it, reward and collision do not | The sim's believed pose was exact while FAST-LIO drifts | test section 10: drift moves the observation and changes NOTHING in the reward |
| B8 | Goal count drawn PER ENV; `success` requires the FINAL goal | One `randint` was shared by a whole reset batch; the wrapper's success flag did not actually check the final goal | test section 10 / code |

### C. Performance work (same behaviour, faster)

| # | Change | Why |
|---|---|---|
| C1 | `wavefront_torch(check_every=32)` | Every convergence test is a GPU sync; at one per sweep the syncs dominated |
| C2 | Padded-view neighbour reads in the wavefront | 8 materialised shifted tensors -> 8 views of one pad |
| C3 | Rotating replans batched (1/6 of the fleet every 16 steps) | Cost is kernel launches, not tensor size |
| C4 | Descent rewritten: one gather for all 8 neighbours, 24 iterations, no boolean-mask writes | Mask writes hide a `nonzero()` GPU sync. Also 80 -> 24 iterations: the descent only ever needs 1.2 m of route |
| C5 | `world_gen._rasterise` vectorised | A per-env python loop ran EVERY step once dynamic obstacles existed |
| C6 | Rays refresh every `RAY_HOLD_STEPS` (4) and hold | Spec D 3.3 (12 Hz cloud vs 50 Hz loop). Also makes the frame stack a genuine previous-refresh frame |

Net: **28.4k -> 3.8k (after D2) -> 16.2k steps/s** at 4096 envs. This machine
pays roughly **0.3-0.8 ms PER KERNEL LAUNCH**, so reducing the NUMBER of
operations beats reducing arithmetic. Remember that before optimising anything
here.

### D. Found by the first 4096-env run crashing

| # | Change | Why | Verified by |
|---|---|---|---|
| D1 | `sim_grid.update` rewritten: fixed-size scatters with a sentinel slot, plus env tiling (`_elem_budget`) | **CUDA OOM at iteration 66.** Not size - FRAGMENTATION. `flat[seen]` allocated a differently-sized tensor on every call, so the allocator could never reuse blocks: 3.4 GiB live but 6.2 GiB reserved on a **12 GiB laptop** card (CLAUDE.md's "RTX 4000 Ada" implied the 20 GB desktop part) | `test_sim_grid.py` still exact vs the deployed extractor over 4600 rays; reserved 6.21 -> 3.14 GiB |
| D2 | `_field` / `_plan_field` chunked at `FIELD_CHUNK = 512` envs | A whole-fleet reset peaked over 3 GiB | peak 3.43 -> 2.17 GiB |

### E. Found by reading the first run's own logs

| # | Change | Why | Verified by |
|---|---|---|---|
| E1 | Curriculum promotes on **EACH GOAL**, demotes on collision | Promoting only on full-route success was unreachable, so `success_rate` stayed 0.0000 and `mean_level` never left 0 for 66 iterations - the entire L.6 curriculum was inert. CLAUDE.md section 4 records the rule that worked | `mean_level` went 0 -> 4.94 immediately after |

### F. THE RUN-2 CHANGES (this is what is training tonight)

| # | Change | Why | Verified by |
|---|---|---|---|
| F1 | `EPISODE_STEPS` 1500 -> **3000** (60 s) | See F2 | test section 10 |
| F2 | `reset_idx` trims the goal count to a ROUTE BUDGET (`ROUTE_TIME_FRAC`, `PATH_RATIO_EST`, `GOAL_OVERHEAD_S`) | **THE TASK WAS IMPOSSIBLE.** Measured after run 1: the policy drives at **91% of V_MAX at the median**, but the mean generated route was **9.88 m**, needing **39.2 s** against a **30 s** cap. A PERFECT driver could finish only **34%** of routes. The tank was never slow; it was graded on a clock it could not beat, which is the whole 76% timeout rate. It also spent most of every episode where arriving was impossible, so "hurry" and "stop cleanly" were rarely both available | test section 10: **100% of routes now completable** (was 34%), worst 45 s of 60 s, still 3.48 goals/episode. **Live result: timeout rate 76% -> ~3%, success 1-8% -> 13-28%** |
| F3 | `W_DITHER_FLIP = -0.05`, a FLAT cost per yaw sign change | **The dither penalty was structurally blind to dither.** `max(0, -w_t x w_(t-1))` is QUADRATIC and real oscillation crosses zero SMOOTHLY: measured `\|w\|` at a flip is **0.017 rad/s**, so it charged **0.00001 - 0.02% of a step of progress**. Run 1 logged `dither: -0.0000` on every line while reversing steering **1.71 times per METRE**. That zero meant "not measuring", not "not dithering" | test section 6: a realistic low-amplitude flip is now charged 81% of a step of progress; easing off a turn without reversing is still free. **Live result: `dither` now reads -0.0007, non-zero for the first time** |
| F4 | `_descend_waypoints` measures arc length from the ROBOT's true position and INTERPOLATES onto the lookahead | It measured from the robot's CELL CENTRE and snapped to a 10 cm cell, so the waypoint hopped a mean **0.136 m** per 10 Hz refresh = **15.2 deg** of bearing swing. Also a sim-real mismatch: the deployed `wavefront.waypoints()` interpolates | test section 10: a 5 mm robot move now shifts the waypoint **8.8 mm**, not a whole cell |

**Honest note on F4:** re-running the RUN-1 policy with jitter-free waypoints
gave **1.80 flips/m, i.e. no change**. The wobble is a LEARNED habit, formed
because nothing charged for it. F4 is correct on sim-real parity grounds; **F3
is the change expected to straighten the driving**, and only via retraining.

### The next task, precisely

**Module 5: play / eval with the section P smoothness metrics** - path length
ratio, mean and peak |dw/dt|, yaw sign changes per metre, monotone approach
profile over the final 1 m, minimum-clearance distribution, plus the
100-pair point-to-point exam (P.4). Deterministic (mean action, curriculum
frozen via `TankVecEnv(freeze_curriculum=True)`), loading `model_*.pt` from
`logs/tank_v2`.

### THE PRE-TRAINING AUDIT, 2026-08-13 (before the first long run)

A three-way audit (constants vs TANK_SPEC, plan coverage vs implementation,
training-stack readiness) found nine issues. All nine are fixed, pinned by
18 new checks (suite now 113), all six suites green, smoke-trained:

1. **The waypoint +2 paid EVERY STEP inside the radius** - measured at +100
   per second of hovering vs +10 for settling, a direct reward for the
   0.155 m orbiting failure. Now pays once per goal leg (`wp_paid`).
2. **D2 implemented as decided**: waypoints descend on a field built from
   the policy's OWN accumulated grid, on the 10 cm PLAN grid (B.1), replan
   rotating ~2 s per env. The grid boots from `world.map` (the stored map,
   which lies at levels 6-7) and live sensing corrects it - L.4 for free,
   including unreachable-goal -> hold-at-robot.
3. **Cold starts**: `COLD_START_FRAC` = 30% of episodes begin with the
   measured 9/16 forward-only coverage instead of the boot pivot. Without
   this the validity flags sat at 1 forever and `unknown_caution` /
   `reverse_blind` never fired (they now show nonzero in training logs).
4. **Latency (D 3.4, HIGH)**: a per-episode delay of 1-2 whole refresh
   frames (U(80,180) ms) via a frame ring; with the ray hold the total
   observation age spans 80-240 ms, bracketing the measured 60-210.
5. **Measured ray noise 0.0145 m now actually applied** at refresh, on hits
   only (a max-range miss stays exact).
6. **Mechanical pull remodelled**: the +-0.04 rad/s wheel bias was SMALLER
   than the 0.2046 rad/s int8 step, so episodes realised no pull or 5x
   pull. Now a yaw-rate bias per metre (`yaw_pull`), applied after the
   wheels where the board's speed loop cannot cancel it.
7. **Pose drift (K 4.1)**: believed pose random-walks away from true;
   observations and waypoint descent use believed, reward stays privileged.
8. Wrapper `success` now requires the FINAL goal (task-computed), and goal
   counts are drawn per env, not per reset batch.
9. **Performance recovered after D2**: 28.4k -> 3.8k -> **16.2k steps/s**
   at 4096 envs. This stack pays ~0.3-0.8 ms PER KERNEL LAUNCH, so:
   convergence checks every 32 sweeps (`wavefront_torch(check_every=)`),
   padded-view neighbour reads, replans in 1/6-fleet batches every 16
   steps, and a descent rewrite (one gather for all 8 neighbours, 24
   iterations - it only ever needs 1.2 m of route, and boolean-mask writes
   are hidden GPU syncs). Full run ~3.5 h for 2000 iterations.

**Still open, accepted for run 1** (recorded, not forgotten): battery sag is
a static per-episode scalar, not in-episode decay; velocity/yaw-rate obs
noise (K 4.2/4.3) absent; pose-jump (K 4.5) is safety.py's job by design;
the 2D world cannot test overhangs (band top is moot on flat rooms); the
64-env sanity run prints sparse `Episode /` metrics (few dones per rollout
window - not breakage); `play_v2.py` (module 5) must pass
`TankVecEnv(start_level=D, freeze_curriculum=True)` for fixed-difficulty
eval.

---

## CONVENTIONS - two that already caused bugs

### 1. Grid indexing

```
world_gen, footprint, tank_task:            occ[ix, iy]
wavefront.py (shared with the Jetson):      blocked[iy, ix]
sim_grid.py (copies ray_extractor.py):      occ[iy, ix]   <- NOT [ix, iy]
```

Both sides are internally consistent, both suites passed, and **neither
noticed**, because on a square grid the mismatch transposes the world instead
of crashing. It even looks correct in a centred empty room and only fails once
the room is off-centre - which is exactly how it was found.

**Cross it by name:** `world_gen.to_planner()` / `from_planner()`.
`test_world_gen.py` section 10 asserts the unadapted call silently returns
all-INF rather than raising.

### 1b. The SECOND transpose, found 2026-08-13 by test_tank_task.py

An earlier version of `world_gen.py`'s convention comment listed `sim_grid` on
the [ix, iy] side. It is not: it copies the deployed `ray_extractor.py`, which
indexes `grid[iy, ix]`. Trusting that comment, `tank_task.py` handed
`world.truth` to the sensor untransposed, so **the policy's rays and validity
flags were computed against a transposed world while collision and clearance
- reading the same tensor in [ix, iy] - stayed correct.**

Even nastier than the first one: nothing crashes, nothing is NaN, coverage
signatures look plausible, and in a symmetric room it is invisible. It was
caught only by an ASYMMETRIC slab placed dead ahead: rays 0-3 read clear while
ray 29 reported an obstacle at exactly the transposed position.

**Cross it by name:** `tank_task.to_sensor()`. `test_tank_task.py` sections 1
and 9 pin it with off-diagonal scenes, including a check that the sensor and
the collision model agree about which axis is x.

The rule that generalises: **any tensor crossing between a sim [ix, iy] module
and wavefront/ray_extractor/sim_grid territory goes through a named adapter,
and every new consumer gets an asymmetric off-centre test.**

### 2. Imports

Repo root on `sys.path`, then `from sim.X import Y`. Modules use relative
imports (`from . import tank_spec_sim as S`). A second convention briefly
existed and was removed for being the same shape of hazard.

### 3. Wheel radius - two conventions 1.60x apart

```
VIRTUAL (everything uses this):  0.044 m,  max 8.68 rad/s, counts_per_radps 4.8886
physical rolling radius:         0.02743 m
```

Both are correct and they agree on body speed. **Mixing them is a 1.6x error.**
Keep everything virtual; the physical radius has no other consumer.

---

## FILE LAYOUT ON WINDOWS

```
C:\tank_rl\
  wavefront.py            shared with the Jetson, do NOT fork it
  ray_extractor.py        test_sim_grid.py imports it from the ROOT
  tests\test_wavefront.py
  sim\
    __init__.py           must exist, may be empty
    tank_spec_sim.py      constants; EVERY new module adds to this
    tank_dynamics.py
    sim_grid.py
    footprint.py
    world_gen.py
    tank_task.py
    tests\
      test_dynamics.py  test_sim_grid.py  test_footprint.py  test_world_gen.py
```

Verified on Windows under torch 2.11.0+cu128 and under Isaac Lab's own
interpreter. `wavefront.py` has no `__main__` - do not put it in a run list.

```bat
cd C:\IsaacLab
.\isaaclab.bat -p C:/tank_rl/tests/test_wavefront.py
.\isaaclab.bat -p C:/tank_rl/sim/tests/test_dynamics.py
.\isaaclab.bat -p C:/tank_rl/sim/tests/test_sim_grid.py
.\isaaclab.bat -p C:/tank_rl/sim/tests/test_footprint.py
.\isaaclab.bat -p C:/tank_rl/sim/tests/test_world_gen.py
```

---

## THE MEASURED ROBOT, in one table

| | |
|---|---|
| Driven wheels | **2**, one motor per side, tracks |
| Chassis | 0.3048 long x 0.1905 wide m, radius 0.1797 m, **1.60:1** |
| Height | **0.4318 m** (17 in), taped 2026-09-08 with the camera stack on. This cell read 0.3302 m until then, which was never a height at all - it is an old chassis LENGTH copied across by hand. With only the LiDAR fitted the tank stood 0.3048 m |
| Mass | **2.8 kg** loaded (1.4 bare) - 40% above anything ever trained |
| Track width | 0.1524 m geometric, **0.168 m effective**, skid factor 1.10 |
| Sprocket | 0.0508 m dia, rolling radius 0.02743 m, 1980 counts/rev |
| Top speed | 8.68 rad/s = **0.36 m/s**; V_MAX set to **0.31** so the action box is reachable |
| Rise tau | 0.061 s at speed, 0.161-0.221 s at low command |
| Fall tau | **0.195 s** on the floor, coast 0.079 m |
| Yaw response | `yaw = 0.2583 x wheel_diff`, R^2 **0.99993** |
| Mechanical pull | +1.9 deg/m leftward |
| LiDAR tilt | 29.72 deg; height 0.245-0.253 m |
| LiDAR offset | +0.0575 m forward, on the centreline |
| LiDAR yaw | **-5.33 deg** off the chassis axis |
| Blind arc | **157.5 deg rear**, 9/16 sectors valid standing still, all 16 after a pivot |
| Ray noise | 0.0145 m (the old sim used 0.05, 3.4x too much) |
| Observation age | ~210 ms |

---

## THE FOUR SILENT KILLERS (CLAUDE.md 11.3)

Each produced plausible output while being completely wrong. None would have
been caught by testing software alone.

1. **FAST-LIO does not gravity-align.** With a 29.7 deg mount, a point 0.30 m up
   reported at 1.25 m and the sensing band rejected **everything**. The robot saw
   no obstacles at all.
2. **FAST-LIO never populates the twist field.** `v` and `w` arrived as zeros;
   the driver believed the robot never moved and railed both wheels.
3. **FAST-LIO reports the SENSOR pose, not the chassis centre.** A 180 deg pivot
   swung the reported position 11.6 cm.
4. **The LiDAR is mounted 5.33 deg off axis.** Gravity gives pitch and roll but
   says nothing about yaw, so this survived every other calibration.

Plus the counterintuitive one: **capping wheel speed made steering worse.** The
safety layer scales after the policy has decided, and with the driver railed the
differential was 1% of output. Fixed by time dilation, `k = 1.52`, which makes
per-step displacement identical to training.

---

## STILL ON THE JETSON, for when the robot comes back

These run the CURRENT robot and are untouched by the retrain. They will need
rewriting once a new checkpoint exists, because they assume the old
architecture:

```
tank_runtime.py   TWO networks, 28-dim driver, 18 rad/s scale, 5-step history
ray_extractor.py  16 rays, no validity flags; the new obs needs 32 + flags
control_node.py   v1; CONTROL_API.md specifies a v2 with three seams
```

Dead, and one is misleading: `motor_calibrate.py` (4-motor, open-loop PWM, could
never work) and `tests/test_calibrate.py`, which **passes** while validating it.
`run_all_tests.py` reports 3 passed and one of those three is that.
