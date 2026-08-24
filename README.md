# Megatron - Jetson deployment stack

> ## THIS FILE DESCRIBES THE v1 DEPLOYMENT STACK. IT IS SUPERSEDED.
>
> It documents `tank_runtime.py`, a 16-ray observation and the two-checkpoint
> architecture with a frozen Task A driver. All three are gone: the driver
> was deleted (the motor board's own speed loop tracks to 1%), the ray fan is
> now 50 forward plus 13 rear, and the observation is 258 dims. Nothing here
> is wrong about the v1 stack; it is simply not what is being trained or
> deployed now. **The contract quick reference in section 5 in particular
> will mislead you.**
>
> Current, in reading order:
>
> | file | what it is |
> |---|---|
> | `CLAUDE.md` sections 20 and 21 | newest state; 21 names the deployed checkpoint |
> | `TRAINING_EXPLAINED.md` | how the observation, reward, PPO loop and curriculum actually work, with measured numbers |
> | `TRAINING_CHANGES.md` | what changed for the retrain and the measurement that forced each change |
> | `colab_setup.md` | running the training on Colab, with the three gates |
> | `sim/tank_task.py` docstring | THE observation layout, authoritative |
> | `tank_runtime_v3.py` docstring | THE deployment contract for the retrained policy |
> | `sensor_fan.py` | THE ray geometry, shared by sim and robot |
>
> Kept as-is rather than rewritten, because the v1 hardware notes in
> sections 3, 4 and 6 are still accurate and still useful.

Everything needed to run the trained hierarchical navigator on the real tank.
No Isaac Sim, Isaac Lab, rsl_rl or warp dependency: this tree loads the two
rsl_rl checkpoints directly with plain torch.

Built 2026-08-08. The sim side stays in `C:\tank_rl\`; nothing here modifies it.

```
LiDAR cloud ---> OccupancyGrid (5 cm, 0.07-0.50 m band) ---> 16 rays @ 10 Hz --.
FAST-LIO2 -----> pose, body v, yaw rate w -------------------------------->    |
goal list -----> dist, bearing ------------------------------------------> TankPolicy @ 50 Hz
                                                                               |
                                     navigator (25-dim) -> EMA 0.8 -> frozen driver (28-dim)
                                                                               |
                                                                        SafetyLayer
                                                                               |
                                                              MotorBridge -> Hiwonder 0x34
```

---

## 1. Files

**Core runtime**
- `tank_runtime.py` - `TankPolicy`. Loads both checkpoints, owns the EMA and
  history state, `step(dist, bearing, v, w, jl, jr, rays16) -> (wl, wr)` in
  rad/s at 50 Hz. **Its module docstring is the authoritative units and signs
  contract.** Read it before wiring anything.
- `ray_extractor.py` - `OccupancyGrid`: rolling 5 cm grid over the 0.07-0.50 m
  height band, plus the 16-ray extractor.
- `motor_bridge.py` - `HiwonderEMM` (register level) and `MotorBridge`
  (rad/s in and out, via `tank_hw_config.json`).
- `safety.py` - `SafetyLayer`: latched estop, odom/scan watchdogs, forward
  hard stop, proportional speed cap.
- `step_logger.py` - JSONL logger and replay summariser. Also runnable:
  `python3 step_logger.py logs/drive_....jsonl`.
- `control_node.py` - the 50 Hz loop plus the ROS 2 wiring for FAST-LIO2.

**Setup**
- `motor_calibrate.py` - interactive 6-step calibration, writes
  `tank_hw_config.json`.

**Verification** (`tests/`, all runnable with plain python)
- `run_all_tests.py` runs everything and prints one verdict.

**Checkpoints** (`checkpoints/`, already staged for copying)
- `model_2200.pt` - frozen Task A driver
- `model_3798.pt` - room-tuned navigator, the deploy candidate
- `model_2999.pt` - obstacle-world navigator, the generalist alternative

---

## 2. Verification status

All six suites pass on the dev machine. Run them yourself with
`python C:/simTankJetson/run_all_tests.py`.

**Verified here, against independent references:**
- `TankPolicy` reproduces the Isaac Lab control path **exactly**: 0.0 rad/s
  divergence over 600 closed-loop steps against a transcription built on the
  simulator's own `obstacle_math.py`. Not "close" - bit identical.
- Checkpoint loading rejects a checkpoint put in the wrong slot.
- The occupancy grid agrees with `obstacle_math.ray_distances` on the same
  obstacles: median error 0.000 m, no phantom obstacles (every grid hit lies
  within one cell diagonal of a real surface), and it never reads an obstacle
  as farther than it is. 5% of rays disagree at grazing corners, always
  reading short, which is the safe direction.
- The Hiwonder register map, channel mapping, per-wheel signs, saturation,
  int32 encoder wraparound and speed recovery, all against a simulated board
  wired with a deliberately scrambled channel map.
- The calibration procedure recovers a known physical truth exactly (channel
  map, both sign sets, counts per revolution to 0.000%, speed scale to
  0.000%), refuses encoder-less motors, and reports a saturating drivetrain.
- Safety precedence, the pivot-preserving forward stop, and the
  turn-ratio-preserving speed cap.
- Full stack driving a simulated robot to goals through the real MotorBridge
  conversion and back through encoder differentiation: open floor, one box,
  a three-waypoint route, a 5 rad/s cap, mid-drive estop, and dry run.

**Only hardware can confirm:**
- That the L2 plus FAST-LIO2 velocity conventions match the contract
  (validation ladder step 1 exists for exactly this).
- The Hiwonder speed register's true unit and linearity. Nothing depends on
  the unit being pulses per 10 ms, because `counts_per_radps` is measured,
  but a badly non-linear board would show up as a bent curve in step 6.
- Whether the motors have encoders at all. Calibration step 5 is the go/no-go.
- `ROBOT_RADIUS = 0.18 m` against the real footprint.
- Whether the tank reaches the ~12.4 rad/s the policy asks for.

---

## 3. Setup on the Jetson

```bash
# on the Windows machine
scp -r C:/simTankJetson pranav@<jetson>:/home/pranav/

# on the Jetson
sudo apt install -y python3-smbus i2c-tools
pip3 install smbus2 numpy torch

# confirm the board is on the bus (expect 0x34)
i2cdetect -y -r 7

# the suites that do not need the sim tree should pass here too
python3 ~/simTankJetson/run_all_tests.py
```

Wiring is unchanged from the plan: board IIC SCL/SDA/GND to the 40-pin header
pins 5/3/6, separate power, shared ground only.

---

## 4. Validation ladder

Do these in order. Each one is cheap and rules out a whole class of bug.

**Step 0 - calibrate. Tank on a stand, TRACKS IN THE AIR.**
```bash
cd ~/simTankJetson
python3 motor_calibrate.py
```
Report back the printed `channels`, `signs`, `encoder_signs`,
`counts_per_rev`, `counts_per_radps`, `max_wheel_radps` and the battery
voltage. If it aborts saying there are no encoders, stop and tell me: that
invalidates the closed-loop speed assumption the whole stack rests on.

**Step 1 - bench, tracks still in the air. Confirms sensor signs.**
```bash
python3 control_node.py --dry-run --goal 2.0 0.0
```
Nothing is commanded to the motors. While it runs, check:
- spin the tank counter-clockwise by hand: `w` in the printout goes **positive**
- put a hand about 0.5 m in front: `minray` **shrinks** toward 0.5

Then replay the log:
```bash
python3 step_logger.py logs/drive_*.jsonl
```
Turn direction agreement below about 90% means a swapped left/right or a
flipped yaw sign. Fix that before putting the tank on the floor.

**Step 2 - open floor, goal 2 m ahead, nothing in the way.**
```bash
python3 control_node.py --goal 2.0 0.0 --max-wheel 8.0
```
This tests the driver and the calibration alone. Keep the cap low.

**Step 3 - one box between the tank and the goal.**
```bash
python3 control_node.py --goal 3.0 0.0 --max-wheel 8.0
```

**Step 4 - the full room.** Raise `--max-wheel` toward 18.0 as confidence grows.

`Ctrl-C` always stops the motors. `--dry-run` works at every step.

---

## 5. Contract quick reference

Full detail is in the `tank_runtime.py` docstring. The parts most likely to
bite:

- **bearing** = `atan2(goal_y - y, goal_x - x) - yaw`. Zero is dead ahead,
  positive is to the LEFT. Wrapping does not matter.
- **w** is positive counter-clockwise.
- **jl, jr** are the MEAN of each side's two wheels, in rad/s, positive when
  that side drives the robot forward.
- **rays[0]** is dead ahead and the index advances counter-clockwise, 22.5 deg
  per step, clipped at 3.0 m, nothing seen reads 3.0.
- **Do not add noise to the rays** and do not resample them per step. The
  extractor runs at 10 Hz and the same values naturally repeat about five
  times, which is exactly what training did.
- **Call step() at 50 Hz.** The EMA and the 5-step history are tuned for it.
- **Call `policy.reset()` and `bridge.reset_odometry()`** on start, after an
  estop release, and any time the tank is picked up.

---

## 6. Design decisions worth knowing

**Rays are raycast, not sector-min.** The original plan said "nearest occupied
cell per sector". That is not what the policy trained on: sim uses 16
infinitely thin rays that genuinely miss obstacles sitting between them
(adjacent rays are 1.18 m apart at 3 m). Sector-min would hand the policy
systematically shorter readings than anything in its training distribution.
`extract_rays()` marches the grid instead. `extract_rays_sector_min()` is
there if you want to try the conservative variant, and the test measures the
difference: it reads 0.21 m shorter on average in a cluttered scene.

**A blocked forward arc does not zero both wheels.** The navigator has no
reverse gear (`v_cmd` is 0 to 0.5 m/s by construction), so a tank stopped
nose-to-wall could never earn its way out. The safety layer removes only the
common forward component and lets the differential turn through, so the robot
pivots until the arc clears.

**The speed cap scales both wheels by one factor** instead of clipping each
independently, which would silently straighten out turns exactly when the
robot is moving fastest.

**The 2D grid is the column-min.** Flattening the 0.07-0.50 m band into one
2D grid reproduces what the sim does by taking the min over three height
slices, which preserves the training invariant that everything collidable is
ray-visible.

---

## 7. Still open

Carried over from the main handoff, plus what this build surfaced:

- **Tape-measure one wall-to-wall span.** `ROOM_SCALE` in
  `C:/tank_rl/tank_room_env.py` is 1.0 and unverified against a mesh
  predicting 4.53 m across and 6.20 m along. FAST-LIO2 reports true metres, so
  hardware will expose any error as the tank consistently over or under
  shooting goals.
- **Confirm `ROBOT_RADIUS = 0.18 m`** against the real footprint. It sets both
  the collision threshold and the safety stop distance.
- **BLOCK 1 physics mismatch.** `tank_obstacle_env.py` was trained with half
  the wheel torque `tank_env.py` gave the frozen driver: damping 5.0 vs 10.0,
  effort limit 1.0 vs 2.0, spawn z 0.05 vs 0.10, velocity limit 18 vs 25.
  Timing (1/200, decimation 4) was guessed correctly. The trained stack is
  self-consistent, so do not "fix" the constants without retraining the
  navigator. Two consequences worth watching on hardware: the real board's
  closed-loop control may make the tank respond *stronger* than the world the
  navigator trained in, not weaker; and this is a plausible cause of the known
  33% slalom collision rate at 1.0 kg payload.
- **Floor offset.** `--floor-z` defaults to 0. If the FAST-LIO2 origin is not
  the floor, get the offset from `ray_extractor.calibrate_floor_offset()` on a
  stationary scan and pass it, otherwise the whole sensing band is wrong.
- Glass and mirrors are invisible to LiDAR, there is no cliff sensor, and the
  L2 has a rear blind sector until the grid has swept a region.
