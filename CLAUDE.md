# CLAUDE.md - Tank Robot RL Project Handoff

Autonomous tracked tank: LiDAR navigation via hierarchical RL trained in Isaac Lab,
deploying to a Jetson Orin Nano.

> **START A NEW SESSION BY READING `HANDOFF.md`, THEN SECTION 14 OF THIS
> FILE.** Section 14 (2026-08-20 evening) is the newest state: it records a
> real observation defect that was found and fixed, four deliberate task
> changes, and the one gate still outstanding. `TRAINING_EXPLAINED.md` is
> the companion walk-through of how the reward and the training loop
> actually work, with measured numbers.
>
> **2026-08-12: the robot now drives autonomously on real hardware.** Section 11
> at the end corrects several things this file says about the ROBOT (two motors
> not four, wrong footprint radius, unreachable arrival radius) and records the
> hardware quirks that cost the most time. Read it before touching deployment.
> See also `TANK_SPEC.md` and `RETRAIN_PLAN.md` on the Jetson. This file transfers everything a future session
needs: contracts, verified facts, run history, lessons, open items, and the roadmap.
Written 2026-08-07 at the end of the Task C + room stage + hardware-prep session.

---

## 1. Who this is for and how to work with Pranav

- AI/ML engineering intern (LTTS, Peoria IL), CS grad, strong builder, moves fast.
- Deliver **plug-and-play files with real paths baked in** (C:/tank_rl/... style).
  Never use placeholders like `<run_folder>` in commands - he copies them literally
  (this bit us twice). Always substitute actual values or tell him exactly which
  printed line to copy from.
- **No em-dashes or en-dashes anywhere**, including inside code comments. Hyphens only.
- Formatting: headers, bullets, bold. Explain reasoning and trade-offs, not just
  conclusions. Flag issues proactively.
- Methodology he expects (and that earned trust):
  - Verify everything possible before delivery: py_compile all files, unit-test all
    pure math in the container with real torch, test against independent references
    (brute-force marchers, trimesh, simulated boards, sim-side reimplementations).
  - State honestly what was verified here vs what his machine tests on first run.
  - Gate every long training run behind a ~2 minute **64-env viewer sanity run**.
  - No avoidable retrains: fix the diagnosis before burning GPU time.
  - He pastes console logs and screenshots; interpret them quantitatively.

---

## 2. Machine and environment facts

- Windows. Isaac Sim 5.1 at `C:\issacsim5.1`. Isaac Lab 2.3.1 at `C:\IsaacLab`.
- Everything runs FROM `C:\IsaacLab` via `.\isaaclab.bat -p C:/tank_rl/<script>.py`.
  Scripts and data live in `C:\tank_rl\`. Forward slashes in paths passed to python.
- GPU: RTX 4000 Ada. 4096 envs run ~100-150k steps/s, ~0.65-0.95 s/iteration.
- Robot USD: `C:/tank_rl/Final_Tank_Tuned.usd`. Joints: front_left_joint,
  front_right_joint, rear_left_joint, rear_right_joint. Body: base_link. No payload
  body in the USD yet (backlog item).
  **WARNING: those four joints describe the SIM MODEL, not the robot.** The real
  tank has exactly **TWO driven wheels, one motor per side**, driving tracks.
  The USD's 4-joint layout is a sim-only artifact and is one of the things the
  retrain must change. See section 11 and `TANK_SPEC.md`.
- Isaac Lab / rsl_rl quirks (all confirmed in practice):
  - `torch.load` needs `weights_only=False` for rsl_rl checkpoints.
  - `env.get_observations()` may return obs only OR a tuple - handle both.
  - Use `effort_limit_sim` / `velocity_limit_sim` (old names deprecated).
  - `find_bodies` / `find_joints` RAISE on no match.
  - rsl_rl saves the final checkpoint at the closing iteration index:
    a 2000-iter run ends at `model_1999.pt`, a resumed +800 run at `model_3798.pt`.
  - USD `/visuals` warnings and obs_groups warnings are cosmetic.
  - Checkpoints save every 100 iterations.
  - TensorBoard works: `.\isaaclab.bat -p -m tensorboard.main --logdir C:/IsaacLab/logs/<exp>`.

---

## 3. Architecture (three layers)

```
[goal source]  ->  NAVIGATOR (trained, 25-dim -> v_cmd,w_cmd @ 50 Hz, EMA 0.8)
                   -> FROZEN DRIVER (Task A, 28-dim -> wheel targets)
                   -> 2 DRIVEN WHEELS, one motor per side (the sim USD's four
                      joints do not match the robot; see section 11)
```

A third, global layer (waypoint planner over the occupancy grid) is designed but
not built; it is the answer to maze topology / dead-ends, which a reactive
navigator structurally cannot solve. Do not try to fix topology with more PPO.

### Frozen driver contract (Task A) - NEVER change without retraining Task A
- Network: `nn.Sequential` 28-128-128-64-2, ELU. Load rsl_rl ckpt, keep keys
  starting with `actor.`, strip prefix, strict=True.
- Keeper: `C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt`
- 28-dim obs, EXACT order:
  `[cmd_v, cmd_w, v, w, jl/18, jr/18, prev_action(2), 5 x (action(2), v, w) oldest-first]`
  - v = body forward velocity (m/s), w = yaw rate (rad/s, CCW+).
  - jl/jr = MEAN of the two left / two right wheel joint velocities (rad/s).
  - build() the obs BEFORE push()ing the new action into history.
- Driver output: channel 0 = left, 1 = right; clip [-1,1]; scale by 18 rad/s.
- Known footnote: spin LEFT tracking err ~0.05 vs RIGHT ~0.016 (watch on hardware).
- **OPEN ITEM**: tank_obstacle_env.py BLOCK 1 contains GUESSED physics values
  (SIM_DT 1/200, DECIMATION 4, SPAWN_Z 0.05, WHEEL_DAMPING 5.0, WHEEL_EFFORT_LIMIT
  1.0) that were supposed to be merged from tank_goal_env.py. Pranav never
  confirmed doing the merge. Everything trained and evaluated consistently within
  these values, so the trained stack is self-consistent - but if the real
  tank_env.py values differ, sim dynamics differ from Task A's original world.
  If hardware driving is sloppy, revisit this first.

### Navigator contract (Task C / room)
- Network: 25-128-128-64-2 ELU (critic same, 1 output).
- 25-dim obs, EXACT order:
  `[dist_to_goal_m, sin(bearing), cos(bearing), v, w, cmd_v, cmd_w, prev_nav_action(2), 16 rays / 3.0]`
  - bearing = atan2(goal_y - y, goal_x - x) - yaw (robot frame, CCW+, 0 = ahead).
  - cmd_v/cmd_w are the EMA-filtered commands (state, not raw action).
- Action: a in [-1,1]^2; v_cmd = (a0+1)*0.5*0.5 (0..0.5 m/s, NO reverse);
  w_cmd = a1*0.6. EMA: cmd = 0.8*cmd_prev + 0.2*target, at 50 Hz.
- Rays: 16, index 0 = forward, CCW, 22.5 deg spacing, clip 3.0 m, Gaussian noise
  sigma 0.05 m at refresh, refreshed at 10 Hz (held 5 control steps). In the room
  world (v2) rays are the MIN over three heights (0.10/0.22/0.34 m) - mimics the
  column-min the real occupancy grid performs and guarantees the invariant that
  everything collidable is ray-visible. Preserve that invariant in any new world.
- ROBOT_RADIUS 0.18 m footprint circle (never tape-confirmed against the real
  tank - check when hardware is in hand). ARRIVAL_RADIUS 0.15 m.

---

## 4. Training recipe (what finally worked)

rsl_rl PPO, per train_obstacle.py / train_room.py:
- [128,128,64] ELU actor+critic, init_noise_std 1.0, **entropy_coef 0.0** plus a
  hard **MIN_NOISE_STD = 0.15 floor** clamped after every update (install_noise_floor
  wraps alg.update; handles both `std` and `log_std` layouts; fails loudly if neither).
- lr 5e-4 adaptive (desired_kl 0.01), clip 0.2, gamma 0.99, lam 0.95, epochs 5,
  minibatches 4, num_steps_per_env 24, save_interval 100.
- `--resume_ckpt` flag resumes navigator + optimizer; `--max_iterations` then means
  ADDITIONAL iterations.
- Rewards (rev 2 - the version that broke the plateau):
  - progress: +10 per meter of approach (prev_dist - dist each step)
  - arrival: +10, goal respawns mid-episode (episodes 20 s, timeout is truncation)
  - collision: **-20**, terminates (was -10; with gamma 0.99 @ 50 Hz the value
    horizon is ~1.5 s so the lost future must be priced explicitly)
  - clearance shaping: **-2.0 per meter of deficit below 0.15 m rim clearance,
    computed on TRUE analytic clearance (privileged sim state), not on rays.**
    The policy sees only rays; the reward may know more. This single change was
    the biggest unlock (see lessons).
  - action rate: -0.02 * ||nav_a - prev_nav_a||^2
- Domain randomization per reset: payload +U(0.02,1.0) kg onto base_link
  (chassis mass overridden to 1.0), wheel damping x U(0.8,1.2), friction x U(0.8,1.2).
- Curriculum (obstacle world): per-env level 0..6 = active box count; promote on
  each goal, demote on each collision. Spawn clearance 0.50 m (rev 2; 0.28 caused
  spawn-kills on moving robots after arrivals), goal clearance 0.38 m.

---

## 5. Run history and lessons (the expensive knowledge)

- **Run 1** (entropy 0, no floor): action noise std collapsed to 0.00 by iter
  ~1000; plateaued at mean_level ~2.3. Lesson: with entropy_coef 0, a std FLOOR
  is mandatory. (Task B had the opposite failure: entropy > 0 caused std runaway.)
- **Run 2** (floor 0.15): std held, entropy stable, SAME plateau ~2.15 at iter 500.
  Lesson: exploration was not the constraint; when two runs with different
  exploration regimes hit the same ceiling, the cap is structural (task/reward).
- **Run 3** (rev 2 rewards): plateau broken; mean_level 4.98 and climbing at the
  2000-iter cutoff. Fixed-difficulty play: D5 142:108 (1.3:1), D4 83:51 (1.6:1).
- **Run 4** (fresh 3000 iters): curriculum oscillated around its frontier
  (5.5 -> pullback 4.9 -> 5.0 climbing at end; value-loss spike during pullback is
  the critic re-fitting, normal). D4 117:65 (1.8:1, ~2.1 steady), D3 174:57
  (3.05:1). **KEEPER: tank_obstacle/2026-08-07_09-20-40/model_2999.pt**.
- Curriculum reading rule: promote/demote curricula equilibrate where success ~
  failure, so goals ~= collisions per episode is BY DESIGN, at any skill level.
  The skill meter is mean_level (and fixed-difficulty play ratios), never the
  training collision rate. Adaptive-population ratios overstate fixed-difficulty
  performance (selection effect).
- Scripted eval courses (eval_obstacle.py, model_2999): walls and rear-goal
  effectively 100% traversal reliability; doorway 0.5 m gap ZERO collisions in
  458 trials at near full speed. One real limitation: **slalom at 1.0 kg payload
  collides ~33%** (9% at 0 kg) - heavy-payload agility gap in tight S-curves.
  Accepted; fix if ever needed = mix scripted tight slaloms into training spawns.
  Eval accounting lesson: the first eval charged truncated end-of-episode attempts
  as "timeouts" producing exact-2/3 artifacts; current script counts a stall only
  when a whole episode has zero arrivals.
- **Measure the instrument before blaming the policy.** The room stage's apparent
  failure (1.23:1 after fine-tune) tripled to ~3:1 purely by fixing two unfair
  test constructions: goals allowed at 0.25 m clearance (training guaranteed
  0.38) and sub-7 cm scan floor noise that was collidable but ray-invisible.
- Warm starts: cross-task input-surgery warm starts were declined (cheap tasks,
  plasticity risk); same-task resume via --resume_ckpt works well and the noise
  floor removes the collapsed-std resume hazard.

---

## 6. Room stage (Polycam scan pipeline)

- Scan: Polycam Space Mode GLB (`8_7_2026.glb`), 72k verts / 115k faces.
  Room 4.53 x 6.20 m footprint, ~2.83 m clear height. Preprocessing (done in a
  Claude container, would need redoing from the GLB if regenerating): Y-up -> Z-up
  via (x,y,z)->(x,-z,y), floor leveled to z=0 (floor plane was y=-1.3467), XY
  centered.
- **room_band.npz** (v2): sensing-band triangles (z 0.07-0.50 m; the 7 cm floor
  cutoff removes scan-noise tripwires), spawn free_cells (>0.28 m clearance,
  3869 cells ~9.7 m^2), goal_cells (>0.40 m, 2659 cells), bounds.
- **room_visual.npz**: full mesh + vertex normals + height-coded colors (dark
  floor, ORANGE 5-45 cm sensing band, grey walls) - built directly as a USD mesh
  prim at runtime (UsdGeom + Vt.FromNumpy). The asset-converter route failed;
  do not go back to it.
- warp_room.py: wp.Mesh + kernels (mesh_query_ray struct API, mesh_query_point_no_sign);
  rays = min over 3 slices; clearance = min over 3 slices; samplers. Verified vs
  trimesh to 2e-6 m on the real scan.
- No PhysX room collider exists or is needed: collision terminates analytically
  at 0.18 m clearance, same pattern as the box world.
- Results: model_2999 zero-shot 65:74 (0.88:1, on the pre-v2 harsh world);
  room fine-tune (+800 iters resumed) -> 1.23:1 on harsh world -> **~3:1 on the
  corrected v2 world. ROOM KEEPER: tank_room/2026-08-07_17-19-43/model_3798.pt**.
- Zero-shot gap cause: the box-world training distribution had NO enclosing
  walls or concave corners. Any future generalist training must include
  perimeter walls, partition walls with doorways, and wall-adjacent clutter.
- **OPEN ITEM (asked ~5 times, never done): tape-measure one wall-to-wall span.**
  Mesh predicts 4.53 m across / 6.20 m along. ROOM_SCALE in tank_room_env.py is
  1.0 and unverified. Hardware (FAST-LIO2 true meters) will expose any error.
- Branch discipline: any future ANY-ROOM generalist trains from **model_2999**,
  never from model_3798, so the scanned room stays a clean held-out benchmark.

---

## 7. File inventory (all in C:\tank_rl\ unless noted)

Sim - Task C obstacle world:
- `obstacle_math.py` - pure-torch core: FrozenDriver, DriverObsBuffer (28-dim,
  exact indices), analytic ray/collision/clearance vs oriented boxes,
  sample_obstacles with rejection. Unit-tested (test_obstacle_logic.py, 10 groups,
  incl. 2 mm brute-force ray march and synthetic-ckpt loader round trip).
- `tank_obstacle_env.py` - DirectRLEnv; BLOCK 1 must-match constants (see open
  item), BLOCK 2 design constants, rev 2 rewards, curriculum, markers.
- `train_obstacle.py` - training + MIN_NOISE_STD floor + --resume_ckpt.
- `play_obstacle.py` - deterministic play, --difficulty pins level and freezes
  curriculum, prints totals per 200 steps.
- `eval_obstacle.py` - scripted courses (centered/offset wall, 0.5 m doorway,
  3-box slalom, rear goal) x payloads (0.0/1.0 kg); stall-based accounting, S/ep.
- `test_obstacle_logic.py` - runnable via isaaclab.bat or plain python.

Sim - room stage:
- `warp_room.py`, `tank_room_env.py` (subclasses TankObstacleEnv; ROOM_SCALE
  constant), `train_room.py`, `play_room.py`, `room_band.npz`, `room_visual.npz`.

Deployment (Jetson):
- `tank_runtime.py` - self-contained TankPolicy: loads BOTH rsl_rl checkpoints
  directly, manages EMA/history state, step(dist,bearing,v,w,jl,jr,rays16) ->
  (wl,wr) rad/s at 50 Hz. Verified against sim-side implementations in closed
  loop to 4e-7. Docstring = the units/signs contract; treat it as authoritative.
- `motor_bridge.py` - HiwonderEMM (register-level, map sourced from the PX4
  hiwonder_emm driver) + MotorBridge (rad/s in/out via tank_hw_config.json).
  Verified against a simulated board (signs, clamping, decode).
- `motor_calibrate.py` - interactive 6-step calibration writing tank_hw_config.json.

Checkpoints (keep all):
- Task A driver: `logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt` (FROZEN)
- Task C keeper / generalist base: `logs/tank_obstacle/2026-08-07_09-20-40/model_2999.pt`
- Room keeper / deploy candidate: `logs/tank_room/2026-08-07_17-19-43/model_3798.pt`
- Task B (superseded): `logs/tank_goal/2026-08-06_00-41-30/model_500.pt`

---

## 8. Hardware state and deployment plan

Known hardware: Jetson Orin Nano; Unitree L2 LiDAR (mount tilted 45 deg planned);
**Hiwonder 4-Channel Encoder Motor Driver** (I2C 0x34, 400 kHz, ONBOARD closed-loop
wheel speed control - matches the driver's velocity-control assumption; motor
types 0 none / 1 TT / 2 N20 / 3 JGB37-520; registers: 0x00 battery mV, 0x14 type,
0x15 polarity, 0x1F PWM x4 int8, 0x33 speed x4 int8, 0x3C encoder totals x4 int32 LE).
Chassis cannot be opened - encoder presence is checked at the board-end connectors
(6 wires = encoders, 2 = none) and everything else measured by motor_calibrate.py.

Wiring: board IIC (SCL/SDA/GND) to Orin Nano 40-pin I2C (pins 3/5, usually bus 7;
`i2cdetect -y -r 7` expect 0x34). Separate power, shared ground only.

Jetson pipeline (block 5 = tank_runtime, block 6 partially = motor_bridge):
1. L2 driver (Unitree SDK / ROS 2) -> cloud + IMU
2. FAST-LIO2 -> pose, body velocity v, yaw rate w (Pranav has run this before)
3. Rolling occupancy grid: 5 cm cells, ~8 m window, cloud points z in 0.07-0.50 m
   above floor (deliberately matches sim band v2)
4. Ray extractor ~10 Hz: 16 sectors, nearest occupied cell per sector, clip 3 m
5. TankPolicy at 50 Hz (goals: hardcoded odom-frame points first, detected
   objects later)
6. Safety layer: min-ray hard stop, watchdog, speed cap, kill switch
Speed sanity: policy peaks need ~12.4 rad/s wheel speed (0.5 m/s + turn
differential at wheel radius ~0.044 m); calibration step 5 measures actual max.

Validation ladder (cheap gates before expensive ones):
1. Bench, tracks in air: obs signs (spin CCW -> w>0; hand in front -> ray 0 shrinks)
2. Open floor, goal 2 m ahead, no obstacles (tests driver + calibration alone)
3. One box between tank and goal
4. Full room
Log every step() input/output for replay debugging (logger not yet written -
offer it at bench stage).

## 9. Roadmap

Immediate (blocked on Pranav):
- Motor connector wire count; run motor_calibrate.py; report config + battery mV.
- Tape measurement (see section 6 open item).
Next builds (in order):
- 50 Hz control node: FAST-LIO2 odom + occupancy grid + ray extractor +
  TankPolicy + MotorBridge + safety layer + step logger. ROS 2 for LiDAR/FAST-LIO2,
  rclpy or plain-python control loop.
- First drives up the validation ladder; interpret logs; expect sign/frame bugs
  first, then calibration issues, then (maybe) BLOCK 1 physics mismatch.
Later:
- Any-room generalist: procedural room generator (perimeter + partition walls +
  doorways + wall-biased clutter, analytic tensors, curriculum = room complexity),
  train from model_2999, scanned room as held-out exam (target ~3:1 zero-shot).
- Waypoint/global layer over the occupancy grid (A*) feeding the navigator, for
  topology the reactive layer cannot solve. Scripted breadcrumb stuck-escape is
  the interim fallback.
- Object-detection goal source (goal = detected object pose in odom frame).
- Optional polish: bake Polycam texture onto the room visual; recurrent (LSTM)
  navigator or 32 rays if real-room corner clips appear; tight-slalom training
  mix if heavy-payload weaving matters; add payload cube body to USD; weigh the
  tank (~1.4 kg expected); rear-ray dropout (designed, never implemented).
Known deployment cautions (sensor physics, not policy): glass/mirrors invisible
to LiDAR; no cliff sensor for floor drop-offs; L2 rear blind sector before the
grid has swept a region.

## 10. Quick command reference

```
cd C:\IsaacLab
:: unit tests (no sim needed)
.\isaaclab.bat -p C:/tank_rl/test_obstacle_logic.py
:: obstacle-world play at fixed difficulty
.\isaaclab.bat -p C:/tank_rl/play_obstacle.py --num_envs 32 --difficulty 3 --low_ckpt C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt --checkpoint C:/IsaacLab/logs/tank_obstacle/2026-08-07_09-20-40/model_2999.pt
:: room play (deploy candidate)
.\isaaclab.bat -p C:/tank_rl/play_room.py --num_envs 32 --low_ckpt C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt --checkpoint C:/IsaacLab/logs/tank_room/2026-08-07_17-19-43/model_3798.pt
:: scripted eval courses
.\isaaclab.bat -p C:/tank_rl/eval_obstacle.py --num_envs 40 --low_ckpt <driver> --checkpoint <navigator>
:: resume-style fine-tune template
.\isaaclab.bat -p C:/tank_rl/train_room.py --num_envs 4096 --max_iterations 800 --headless --low_ckpt <driver> --resume_ckpt <navigator>
```

Judgment bars used so far: obstacle world D3 >= 3:1 and D4 >= 2.5:1 for the
deployment band; room >= 2.5:1; eval courses - walls 90%+, doorway 70%+,
slalom 75%+, rear 85%+, collisions under 10%, payload rows within 10 points.

---

## 11. HARDWARE BRING-UP, 2026-08-08 to 08-12 (READ THIS FIRST)

The tank now drives autonomously to goals on real hardware, avoiding real
obstacles, using the trained checkpoints unchanged. Nothing above section 11 is
wrong about the training, but several things it says about the ROBOT are.

**Two companion files, both authoritative over this one for hardware:**
- `TANK_SPEC.md` - every measured property of the real robot, with the method
- `RETRAIN_PLAN.md` - every assumption to fix before training from scratch

### 11.1 Corrections to earlier sections

- **The tank has TWO motors, not four driven wheels.** One per side, driving
  tracks. Section 3's four-joint picture describes the USD, not the robot.
- **`ROBOT_RADIUS` 0.18 is wrong**: the chassis measures 0.3302 x 0.1905 m, so
  the bounding radius is **0.1906 m**. The circular footprint is also 2.00x too
  wide for straight-line gap passage on a 1.73:1 chassis.
- **`ARRIVAL_RADIUS` 0.15 is unreachable on hardware.** The robot plateaus at
  ~0.155 m and then orbits. Use **0.25 m**.
- **The 12.4 rad/s wheel-speed figure assumed a 0.044 m wheel.** The real
  rolling radius is **0.02743 m** (2.0 in sprocket + a 4 mm track belt), and the
  drivetrain tops out at **8.68 rad/s / 0.36 m/s**.

### 11.2 Hardware facts that cost real time to find

- **Motor type register 0x14 is volatile.** It resets to 0 ("no motor") on every
  power cycle, and with type 0 the board silently refuses to drive. Any bench
  script must set it explicitly. `configure_board()` already does.
- **The open-loop PWM path (0x1F) does not turn these motors at all.** Only the
  closed-loop speed path (0x33) works. This is why `motor_calibrate.py` could
  never have worked - its probes are open-loop.
- **The board closes its own speed loop and tracks commands to 1%.** This is a
  strong argument for deleting the Task A driver entirely; see RETRAIN_PLAN
  section 0.
- Confirmed map: **right = ch0, left = ch1**, both command signs +1, both
  encoder signs +1. `counts_per_rev` physically **1980** (11 PPR x4 x 45:1),
  confirmed three independent ways.

### 11.3 Three silent killers in the perception chain

Each of these produced plausible-looking output while being completely wrong:

1. **FAST-LIO2 does not gravity-align its world frame.** `IMU_Processing.hpp`
   line 195 has the alignment commented out, so odom +Z inherits the sensor's
   mounting tilt - 29.72 deg here. Uncorrected, a point 0.30 m above the floor
   reports at 1.25 m and the 0.07-0.50 m band rejects **everything**. The robot
   sees no obstacles at all. Fixed by `measure_tilt.py` + `load_level_rotation`.
2. **FAST-LIO2 never populates the Odometry twist field.** `v` and `w` arrive as
   zeros. The driver's 28-dim observation carries them twelve times over, so it
   believes the robot never moves and rails both wheels. Fixed by differentiating
   the pose, or better `--vel-from-wheels`.
3. **FAST-LIO reports the SENSOR's pose, not the chassis centre.** The LiDAR sits
   0.0575 m forward, so a 180 deg pivot swings the reported position 11.6 cm -
   comparable to the arrival radius. Fixed by `measure_lidar_offset.py`.
4. **The LiDAR is mounted -5.33 deg off the tank's forward axis.** Gravity gives
   pitch and roll but nothing about yaw, so this survived every other
   calibration. It rotates the entire 16-ray fan off the chassis centreline and
   makes the tank drive at a constant angle to where it thinks it points. Fixed
   by `measure_yaw_align.py`; both corrections load automatically.

### 11.4 The speed gap and time dilation

The policy wants 0.5 m/s; the tank does 0.36. Capping wheel speed makes it
WORSE: the safety layer scales after the policy has decided, and with the driver
already railed the steering differential was **1% of output**. The tank could
not turn.

The fix is **time dilation**: run the loop k times slower and scale every
velocity by k. Per-step displacement is then identical to training:

    (v_policy / k) x (k / 50) = v_policy / 50

Distances stay in real metres. `k = 1.52` for this drivetrain. This is exact,
not an approximation, and it is why retraining for speed alone buys nothing.

### 11.5 The working deployment command

```
cd /mnt/ssd/simTankJetson
.venv/bin/python control_node.py --goal 2.0 0.0 --floor-z -0.25 \
  --time-scale 1.52 --max-wheel 8.2 --vel-from-wheels --relative-goals \
  --track-width 0.168 --stop-distance 0.20 --arrival-radius 0.25
```

Needs, in separate terminals: the L2 node (`unitree_lidar_ros2 launch.py`) and
FAST-LIO (`fast_lio mapping.launch.py config_file:=unilidar_l2.yaml`).

**START ORDER MATTERS: LiDAR FIRST, then FAST-LIO.** Started into silence,
FAST-LIO stalls at "Node init finished" and never reaches "IMU Initial Done",
and /Odometry never appears. It does not recover when data starts later; restart
it. Wait for both "IMU Initial Done" and "Initialize the map kdtree".
Keep `--max-wheel` at or below 8.18: above that the bridge clips each wheel
independently and destroys the differential, where the safety layer scales both
together and preserves it.

`--track-width 0.168` comes from five direct pivot measurements (spread 2.4%).
An earlier 0.22, inferred from closed-loop drive logs, was 31% too large and
made the policy believe it was turning slower than it was.

### 11.6 New files on the Jetson (/mnt/ssd/simTankJetson)

- `calibrate_2motor.py` - the working calibrator. `--counts-per-rev N` skips the
  unreliable hand count.
- `measure_tilt.py`, `measure_floor.py`, `measure_lidar_offset.py`,
  `verify_geometry.py` - the calibration suite, each writing a JSON the control
  node loads automatically. Nothing to copy by hand.
- `characterize.py` - actuator time constants and the skid-steer yaw curve, for
  the retrain. NOT YET RUN.
- `motor_probe.py`, `motor_id.py`, `motor_drive_test.py`, `motor_spin_test.py` -
  diagnostics from the bring-up; keep for reference.
- FAST-LIO2 is built at `/mnt/ssd/fastlio_ws`, config `unilidar_l2.yaml`.
  Note `blind: 0.3` - the stock velodyne value of 2.0 discards an entire room.

### 11.7 ALL CHECKPOINTS SUPERSEDED (decision 2026-08-12)

**Everything is being retrained from scratch. No existing checkpoint will be
reused.** `model_2200.pt`, `model_2999.pt` and `model_3798.pt` are reference
baselines for comparison only - do not deploy or fine-tune from them.

**ARCHITECTURE DECIDED: one network, not two.** The Task A driver is deleted.
The new stack is `[goal] + [16 rays] -> policy -> (v_cmd, w_cmd) -> arithmetic
-> wheels`, because the board's own speed loop tracks to 1%. See RETRAIN_PLAN
section 0.

Consequences for anything written above:

- Section 3's **"frozen driver contract - NEVER change without retraining Task
  A"** no longer binds. Task A is being retrained, or deleted entirely; see
  RETRAIN_PLAN.md section 0, which argues the board's own 1%-accurate speed loop
  already does the driver's job.
- The **28-dim and 25-dim observation contracts** are open for redesign.
- Section 6's **branch discipline** (train generalists from model_2999) is moot.
- Section 4's recipe and section 5's lessons still stand - they are about HOW to
  train, not about these weights. Keep the noise floor and the rev 2 rewards.

The scanned room remains a **held-out** benchmark. Do not train on it.

### 11.8 What is still structurally missing

A 550-step stall was observed against a local trap on 2026-08-08. This is the
case section 3 predicted, and it remains true:

> Do not try to fix topology with more PPO.

The **A\* waypoint layer** and a **breadcrumb stuck-escape** are the answers.
Neither needs a GPU, and they may be worth more than the retrain.

---

## 12. THE 2026-08-17 DRIVE, AND THE REBUILD IT FORCED

`HANDOFF.md` section 0 is the full record. This is what a future session must
not re-learn the hard way.

### 12.1 Corrections to section 11

- Section 11.4 says time dilation `k = 1.52` is "exact, not an
  approximation". **That was true for the OLD 0.5 m/s policy and is wrong for
  v2.** `RETRAIN_PLAN` G.5.9 says it plainly: V_MAX is now 0.31 m/s,
  deliberately chosen so the entire action box is executable, so there is no
  saturation and **no dilation is needed**. `--time-scale` must be 1.0.
- Worse, `control_node_v2.py` applies it **backwards** relative to
  `control_node.py`, which is the version that actually drove. v1 does
  `policy.step(v*k, w*k)` then `wl /= k`. v2 does `policy.step(v/k, w/k)`
  then `cmd_to_wheels(cv*k, cw*k)`. Both halves inverted, which below
  saturation makes per-step displacement 2.31x what training used.
- Section 11.5's deployed command includes `--floor-z -0.25`. `control_node_v2`
  defaulted that to **0.0**, which lifts the 0.07-0.35 m sensing band to
  0.32-0.60 m above the real floor. The tank is 0.3048 m tall with the LiDAR
  fitted. It is now tracked from the cloud instead and the flag is an override.

### 12.2 A FIFTH SILENT KILLER, and it is the same shape as the other four

**The mount tilt drifted and nothing noticed.** `tank_level_calib.json` records
29.719 deg from bring-up. `tank_range_accuracy.json`, measured 2026-08-17 by
the identical accelerometer method on the identical topic, records 32.754 to
33.87 deg. Three to four degrees of residual displaces a point at 3 m by
**21 cm**, against a sensing band only 28 cm tall.

Like the other four it produced entirely plausible output. Obstacles simply
drifted out of the band with distance.

**The fix is structural, not another calibration run.** `floor_plane.py` fits a
PLANE to the cloud every scan, so the floor height and the residual tilt are
corrected together and continuously. Measured exact to 0.0 mm with up to 95% of
the floor covered in clutter, and it absorbs a 4 degree tilt error to within
0.6 mm. It works because **an object lying on the floor can only push a return
UP, never below the floor**, so the LOWEST return in each 0.25 m patch is
unbiased however cluttered the floor gets.

The generalisable rule, and it now has five instances behind it:

> **Any constant the sensing chain depends on that is typed by a human, or
> measured once and stored, WILL drift or be wrong. Measure it from the data
> every scan if you possibly can.**

### 12.3 The lesson about reward shaping

Section 4's recipe still stands, but two of its terms were measurably
inert and one was actively backwards. All three were found the same way:
**load the trained checkpoint into the real task, run it, and log every reward
term.** Not by reading the code.

- `unknown_caution` fired on 0.10% of steps and contributed 0.00% of the
  reward mass. Exactly the same failure the dither term had in section 11: a
  term multiplied by a quantity that is near zero precisely when it should
  bite.
- The clearance penalty was charged **per step**, and time spent near an
  obstacle is inversely proportional to speed, so **slowing down doubled the
  penalty**. Maximum throttle was the reward-optimal way to pass anything, and
  the policy learned exactly that: all 16 recorded collisions happened at 85%
  of top speed with no deceleration in the preceding half second.
- The policy was being charged for a distance **it could not measure**. A
  ridge fit of the clearance penalty against the entire observation returned
  **R^2 = 0.026**. You cannot learn to avoid a penalty you cannot see coming.

> **Before trusting any reward term, measure its actual contribution over a
> real rollout. A term that reads -0.0000 in the log is not a term that is
> behaving; it is a term that is not measuring.**

### 12.4 THE SANITY GATE EARNS ITS KEEP, twice in one session

Section 1 says to gate every long run behind a ~2 minute 64-env run. That gate
caught **two serious bugs introduced by the very fixes above**, both invisible
to reasoning:

1. `W_COLLISION` -20 was priced for a TERMINAL event. Once contact stopped
   ending the episode, a random policy re-entered contact 6.4 times per
   episode and was charged -128 against about +150 for a whole good episode.
2. **The policy learned to sit completely still**, mean speed -0.0006 m/s,
   because scaling both clearance terms by speed made parking free of them.

> **When you change what terminates an episode, every reward weight priced
> against that termination is now wrong. And any penalty that vanishes at zero
> speed makes "stop moving" a free lunch.**

### 12.5 Facts worth carrying forward

- **There is no Isaac Sim dependency.** The whole simulator is pure torch.
  Every suite runs under plain `python3`. Isaac Lab was only ever a convenient
  interpreter that already had rsl_rl in it. It trains on Colab:
  `pip install "rsl-rl-lib==3.0.1" tensordict tensorboard`, and tensorboard
  must be in that line or the run dies after building every environment.
- **Compute has never been the constraint.** The whole deployed pipeline is
  5.4% of one core on a 20,000 point cloud, single threaded, on a 6-core
  device. The 33 Hz loop is the time-dilation setting, not a limit.
- **The observation is now 144 dims**, not 112. Indices 112..143 are the
  low-obstacle channel, normalised by 1.5 m and not 3.0. That 1.5 m is
  physics: the beam rings land on the floor at a spacing growing with the
  SQUARE of range, so past ~1.5 m a small object falls between them.
- **The hardware design is frozen.** The 32 degree downward mount is
  deliberate: it is what lets the tank see the floor near itself. The 157.5
  deg rear blind arc is its accepted price. Solve sensing problems in
  software.
- **Driving under furniture is required**, so the band keeps its 0.35 m lid
  and cannot simply be widened into a robust tall slab.

---

## 13. THE 2026-08-20 SIM REWRITE - what the fix lists actually changed

`chnages.md` (2026-08-19) and `aug20night.md` (2026-08-20) diagnosed why the
tank drove badly. **Everything in both fix lists is now applied**, plus four
problems found while applying them. Nothing has been trained yet: the next
step is the expert gate, then a 64-env sanity run, then a real run.

Every suite is green: 8/8 repo, 141 checks in test_tank_task, 35 in
test_sim_grid, 49 in test_world_gen, 52 in test_dynamics, plus map hygiene,
floor plane, retrain fixes and the new runtime parity suite.

### 13.1 The two headline defects

- **The waypoint bearing was up to 35 deg wrong in an EMPTY room.** The
  octile field makes "all diagonal then all straight" cost the same as the
  straight line, so steepest descent always emitted a dog-leg and the 0.5 m
  lookahead landed on the diagonal leg. The tank was not driving badly, it
  was following bad directions perfectly. Fixed with a **line-of-sight
  string pull** in BOTH generators (`wavefront.waypoints(blocked=...)` and
  `TankTask._descend_waypoints`): re-anchor the route at the furthest point
  whose straight line from the robot is clear on the inflated plan grid.
  Measured worst-case bearing error over a full-circle sweep: **39.9 deg
  before, 1.1 deg after** (numpy) and **0.00 deg** (sim).
- **`W_MAX` 0.6 -> 2.0, `V_MAX` pinned at 0.3096 and DECOUPLED.** The policy
  had 14% of the tank and a 0.52 m minimum turn radius against a 0.25 m
  arrival circle, so it physically could not enter its own goal above
  0.15 m/s. The orbiting was the policy correctly optimising a reward that
  made tight turning expensive. V_MAX had to be decoupled because the old
  formula DERIVED it from W_MAX and would have cut speed 38%.

### 13.2 The new sensing contract

- **`sensor_fan.py` is the ONE definition** of ray directions, the sensor
  offset and the dead zone, shared by the sim, both extractors, the runtime
  and now the viewer. Reward sector groups are DERIVED FROM ANGLES at
  import, never index literals - that is the structural fix for the
  aug20night 2.6 trap where three reward terms silently read the wrong
  compass direction after a layout change.
- **50 rays over the front 150 deg, plus 13 coarse rear sectors.** Revised
  twice on 2026-08-20, each time on Pranav's direct instruction:
  120/32/4 -> 150/40/11 -> **150/50/13**. Spacing is what buys resolution,
  not the count: at 150/50 the spacing is 3.00 deg and a 5 cm chair leg is
  resolvable from **0.96 m**, five times the 0.190 m perceive-decide-stop
  chain, against 0.76 m at 40 rays and the 0.25 m the old full circle
  managed, which was INSIDE the stopping distance. Adjacent rays stop
  sharing a 5 cm cell past 0.95 m, so these rays are not resampling each
  other. N_REAR must be ODD (`sensor_fan.py` asserts it); 13 buys 0.68 m of
  body-width rear resolution against 0.57 m at 11. 150 deg sits entirely
  inside the 200 deg live FOV, so no fan dim is structurally dead. The rear
  keeps range, validity AND the low channel so reversing for extraction is
  not blind.
  **The ceiling on all of this**: at range the binding constraint is the
  physical rosette, not the fan. A 5 cm leg is grazed about one scan in four
  (`S.THIN_HIT_PROB`). More rays sharpen WHERE a thing is once it is in the
  map; they do not make the beams hit it more often.
- **Rays are cast FROM THE SENSOR**, the same origin that fills the grid, in
  sim and on the robot. Both used to agree with each other and disagree with
  the hardware.
- **The near-field dead zone is modelled**: a 36 cm disc on the SENSOR, so
  nothing can be freshly seen inside it. Rays still READ remembered cells
  there, which is exactly what the accumulated map is for.
- **`sim_grid` is synced to the 2026-08-19 map-hygiene rules** (OCCUPIED_AT
  3.0, one scan one vote per cell, UNCONFIRMED_DECAY 0.80). The sim had
  drifted and was confirming obstacles instantly; a policy trained on
  instant confirmation never learns the ~0.33 s appearance lag every real
  obstacle has. Consequence: **PIVOT_PASSES 2 -> 4 and cold-start scans
  3 -> 5**, or the boot map comes up empty.

### 13.3 Observation: 144 -> 258 dims, decided at 12.5 Hz

Layout is derived from `sensor_fan.py`: 19 head dims + 4 x N_FAN fan
channels + 3 x N_REAR rear channels, which is **258** at the current
50 + 13 geometry. **Never retype that number** - both the sim and the
runtime compute it, and the suites assert the FORMULA as well as the value.
(It read 212 while the fan was 40 + 11 earlier the same day, which is
exactly why the formula is the contract and the integer is not.) **Indices 10..12 are new: distance and bearing to the
current goal.** The old policy had no concept of the goal at all, so when the
waypoint stream was wrong it was structurally unable to notice.

**The policy now decides at 12.5 Hz** (`S.POLICY_DECIM`), one decision per
sensor refresh, with the action held for 4 body steps at 50 Hz while the EMA
keeps filtering per body step. At 50 Hz three of every four decisions saw a
byte-identical observation. `gamma`/`lam` were rescaled into 80 ms steps
(0.99 / 0.88): the value horizon is 8 s and the GAE window is 0.62 s, still
matched to the 0.190 m perceive-decide-stop chain.

`tank_runtime_v3.py` is the deployment twin. **`tank_runtime_v2.py` is
untouched on purpose** - it carries the contract of the checkpoints that
actually drove. `test_runtime_v3.py` asserts the two implementations build
the same vector to 3e-8 on a shared scene.

### 13.4 Reward and curriculum

- **The dither penalty is DELETED.** Two attempts failed: the quadratic form
  measured 1540x too small to decide anything, and the flat per-flip cost
  made dithering 37% WORSE. Its causes were geometric (the dog-leg and
  W_MAX 0.6) and are now fixed at the source. If wobble survives, penalise
  `|dw/dt|`, never a count of zero crossings.
- **The braking teacher is gated by observability.** `approach` now charges
  only when the nearest obstacle is where the fan (or, reversing, the rear
  sectors) can actually see it. Narrowing the fan while keeping a 360 deg
  braking penalty would have widened the exact gap CLAUDE.md 12.3 records as
  "charged for a distance it could not measure". `clearance` stays
  all-around: it is deliberate privileged shaping, and dropping flank
  shaping would make sideswipes free.
- **`reverse_blind` reads ONLY the rear sectors beyond the live FOV.** The
  flank sectors sit inside the 200 deg FOV and are usually live, so
  averaging them in pins `rear_known` well above zero on a completely
  unswept rear and permanently weakens the penalty on the exact case it
  exists for. The set is DERIVED (`REAR_BLIND_IDX`), never typed: with 11
  sectors it is 9 of them, and a literal would go stale the next time the
  count moves.
- **The curriculum ratchet is fixed.** Demotion read a flag that was
  near-permanently False once contact stopped being terminal, so mean_level
  climbed faster than skill. Now: promote at most +1 per episode that
  reached a goal, demote on `bumped` (entered contact at any point this
  episode). This was CLAUDE.md 12.4 biting a second time - the reward was
  repriced when termination changed, the curriculum was not.
- **Dynamic obstacle speed ramps with level**: 0.15-0.30 at level 5, up to
  the full 0.15-0.60 at level 7, so the first mover a policy meets is not
  twice its own top speed.

### 13.4b Thin obstacles are HARD TO SEE now, as they really are

The sim marched rays against ground truth, so a chair leg in front of a ray
was hit on every single scan. The real L2 is a rosette of rings and only
grazes a 3-5 cm leg about one scan in five: measured live 2026-08-19,
conveyor legs at 1.8-3.2 m were hit in **17% of scans**. That measurement
is the same one behind the `UNCONFIRMED_DECAY` tuning in
`ray_extractor.py` - the "thin object grazed every 5th or 6th scan" note
there - so it is on the hardware side of the stack and reproducible from
the 2026-08-19 map-hygiene work, not an assumption made here. Under the shared
evidence rules that is the difference between confirming in 4 scans
(0.33 s) and about 16 (1.3 s), and a braking margin tuned against the
optimistic 4 leaves the real tank meeting a leg a full second late - 0.3 m
of unplanned approach at V_MAX, on exactly the obstacle class world_gen
calls "the classic indoor-robot killer".

`S.THIN_HIT_PROB` (0.25) drops thin objects from each scan's visible set.
A dropped leg is not merely unseen: rays pass THROUGH it and mark the space
behind as observed, which is what the real sensor does when a ring misses.
It stays fully solid to collision and clearance.

**"One scan in five" is PER CELL, not per object.** The draw is independent
per cell, so an extended thin object is much easier to see than a lone one:
a 4-cell table edge is hit somewhere along its length on 68% of scans and a
9-cell edge on 92%, while a single-cell chair leg really does sit at 25%.
That is physically right - a rosette is far more likely to graze a 40 cm
table edge than a 5 cm leg - and the lone leg is the case this models.

Confirmation latency is therefore STOCHASTIC, and the test measures it over
a batch rather than from one draw. The distribution under DECAY 0.98 and
OCCUPIED_AT 3.0 is mean 16.0 scans, median 15, p5 7, with a HARD floor of 4
(three consecutive hits reach only 2.94, so a fourth is always required).
An earlier single-draw assertion of ">= 8 scans" would have flaked 7% of
the time, and it would have failed reading "thin obstacles confirm too
fast" - pointing at the sensing model, which is the wrong place to look.

**Thinness is recorded by the generator, never inferred from shape.** The
obvious test - "few solid neighbours" - cannot tell a chair leg from a
PARTITION WALL, since both are one cell thick, and it silently made a 3 m
wall as hard to see as a table leg. The test suite caught that within
minutes. What governs whether the rosette keeps hitting something is its
extent in AZIMUTH, not its thickness in depth.

### 13.5 The planner plans on its own map now

The observation grid forgets what it stops looking at in seconds - it must,
it matches the deployed extractor. Planning on it meant the wavefront routed
through walls it had already seen and the waypoint stream snapped whenever
one came back into view. `SimOccupancyGrid.plan_occ` mirrors the deployed
`world_map.integrate_grid`: votes gated by the cumulative observed mask,
+1.0 occupied / -0.5 observed-and-clear, rate-scaled 2/12.5 from the robot's
fold cadence, occupied at 2.0. A new wall reaches the plan map about 1.3 s
after first sight, matching hardware.

### 13.6 THE EXPERT GATE - run this before every training run

```
python expert_gate.py --num_envs 64 --episodes 200
```

A scripted pure-pursuit driver on the task's own waypoint stream, reading
ONLY the observation. **If a simple hand-written driver cannot do the task,
the neural network definitely cannot, and you have a task bug rather than an
RL problem.** That distinction has cost this project more time than anything
else.

Current result, re-measured 2026-08-20 on the 150 deg / **50 ray**
geometry, 64 envs and 200 episodes per level. **GATE PASSED.**

```
lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals
 0  200    99.0%  0.861     1.03   0.403   0.0%   0.0%   1.0%   3.42
 1  200    95.5%  0.862     1.37   0.200   3.0%   2.0%   2.5%   3.38
 2  200    61.5%  0.871     2.70   0.219   5.5%   3.0%  35.5%   2.61
 3  200    61.5%  0.866     2.80   0.226   2.0%   1.0%  37.5%   2.53
 4  200    61.0%  0.874     4.08   0.145   9.0%   2.5%  36.5%   2.40
 5  205    42.9%  0.905     3.89   0.051  62.0%   5.4%  51.7%   2.29
 6  205    50.2%  0.907     3.63   0.043  68.3%   2.0%  47.8%   2.39
 7  203    44.8%  0.914     3.86   0.035  73.9%   2.5%  52.7%   2.22
```

Read it in two halves, because the failure MODE changes:

- **Levels 2 to 4 fail on the CLOCK.** Timeouts are 35 to 38 percent while
  bumps stay at 2 to 9 percent. The wider fan gives the scripted reflex more
  to see, so it slows for clutter it could have passed and runs out of the
  60 s episode. That is the hand-tuned follower being over-cautious, not the
  task being broken.
- **Levels 5 to 7 fail on CONTACT.** The bump rate steps from 9.0 percent at
  level 4 to **62.0 percent at level 5**, which is exactly where dynamic
  obstacles switch on (13.4: 0.15-0.30 m/s at level 5, up to 0.15-0.60 at
  level 7). A stateless reflex that steers away from whichever side is
  nearer has no answer to something that moves; it needs to predict, and it
  does not. Min clearance collapses to 0.035 m in step with it.

Path ratio never leaves 0.86 to 0.91 at any level, so the WAYPOINT STREAM is
sound everywhere - which is the thing this gate exists to prove. The gate
asserts only levels 0 and 1 for that reason. Level 2 and above are the
BASELINE the trained policy exists to beat, and levels 5 to 7 are where it
has the most room: beating 62 to 74 percent bump rates is the whole point of
learning something a reflex cannot express.

It earned its keep immediately. The first version had NO obstacle response
at all and wedged itself on door frames; the diagnosis (every stuck event
already TOUCHING a wall, clearance 4-27 mm, waypoint dead ahead) showed that
was the follower's limitation, not a task bug, so the expert now gets the
same rays the policy gets - two lines, still stateless.

### 13.6b THE ASSERTION THAT CAN BE CHECKED VS THE ONE THAT IS TRUSTED

Four independent review passes on this session's work found three defects,
and every one was the same shape: **a number that reads as measured but was
not quite measured.**

- A latency test asserted `>= 8 scans` on ONE stochastic draw. The true
  distribution is mean 16.0, median 15, p5 7, so it would have failed 7% of
  the time - and it would have failed reading "thin obstacles confirm too
  fast", pointing at the sensing model, which is the wrong place to look.
  Fixed by measuring a batch and asserting the mean, plus the hard floor of
  4 that has no flake in it.
- The same test capped its loop at 80 scans, commented "captures 100% of the
  tail". The measured slowest is 93. It censored one run in 4,200. Now 100,
  with the 93 and the censoring probability written into the comment.
- A geometry table gave 0.523 m where an independent derivation gave
  0.514 m. It was dismissed as rounding. It was not: the ratio is exactly
  `1/cos(spacing/2)`, the difference between a CHORD criterion and a
  perpendicular-PLATE one. Now the comment names the form and the equation.

The rule that falls out, and it is worth more than any of the three fixes:

> **Write down the distribution, the criterion, or the derivation NEXT TO
> the number.** The flake above was findable only because the test recorded
> what it expected; a single-draw assertion with no stated distribution
> looks equally fine to every reviewer, including the one who wrote it. A
> bare constant can only be trusted. A constant with its derivation beside
> it can be CHECKED, and checking is what caught all three.

This is section 12.2 ("any constant a human types will drift") one level up:
it is not enough to derive constants in code, the reasoning behind the
numbers in prose has to be re-derivable too.

### 13.7 Four problems found while applying the lists

1. **The yaw kick fired while STALLED.** A tank wedged against a 30 mm item
   rotated itself free at 4.3 deg/s after ~35 s instead of having to back
   off for a run-up, silently deleting the stall lesson. The kick now scales
   with speed: one track climbing while the other is on the floor requires
   motion. Full-speed magnitude unchanged.
2. **`_inflate` wrapped at the grid edge** (`torch.roll`), Pac-Man style.
   Benign only because every generated room has a solid outer ring. Now
   clipped, matching the numpy `inflate()`.
3. **`reset_idx` refreshed the WHOLE fleet's waypoints**, so at 4096 envs
   waypoints effectively refreshed at 50 Hz against 10 Hz on the robot and
   `WAYPOINT_EVERY` was never in force. Now only the envs that replanned.
4. **The viewer would have silently lied.** `web/app.js` hard-coded
   `i * 2pi / n` in two places, so a narrowed fan would draw every ray
   pointing somewhere the robot never looked, and it would look entirely
   normal. The backend now ships `caps.ray_angles_deg` from the real table
   and the frontend draws that. `control_node_v3.RAY_SPEC` is the node's
   single source: it still reports the legacy full circle because the node
   still runs the v2 policy, and switching to the fan is one line.

### 13.8 What is NOT done, and what to check first

- **Nothing has been trained.** BOTH GATES ARE GREEN as of 2026-08-20, so
  the next step is a real run - 4096 envs, 2000 iterations, per section 13.6
  and `colab_setup.md`.
  - Expert gate: PASSED, table in 13.6.
  - 64-env sanity run, 200 iterations: PASSED. `action_oob` decayed
    -0.685 -> about -0.01 within 25 iterations, `progress` positive and
    rising throughout, `arrival` nonzero from iteration 50 and 1.33 goals
    per episode at the end, `mean_level` 0 -> 2.72, mean reward -141 -> -7,
    noise std settled at 0.28 above the 0.15 floor, mean episode length
    grew to 706 steps, no NaN. Neither 12.4 failure came back: the policy
    is not parking, and collision is a small share of the signal rather
    than 85 percent of it.
  - Also re-checked at the grid size training actually uses. The suites
    build worlds at `n_cells` 140 (`test_world_gen`) and 100
    (`test_tank_task`), but `train_v2.py`, `expert_gate.py` and
    `play_v2.py` all run at **160**. Re-ran the sealed and drivable checks
    there: 0 leaks and 99 to 100 percent reachable at all 8 levels.
- **`test_runtime_v2.py` PASSES, 26/26** - re-run 2026-08-20. It picks up
  `checkpoints/2026-08-18_23-05-45/model_1999.pt`, a 112-dim model that
  `tank_runtime_v2.py` builds a 112-dim observation for, so the dimension
  mismatch recorded here earlier does not happen. It is not part of the
  training gate either way: it pins the SUPERSEDED v2 contract on purpose,
  which is why `tank_runtime_v2.py` stays untouched.
- **The rotation-centre question is still open** (aug20night 2.2). Tape says
  the LiDAR is ~9 cm forward, the pivot fit says 5.75 cm, and both are
  probably right because a tracked vehicle rotates about its pressure
  centre, not its geometric middle. **Five-minute test: put a marker under
  the geometric centre of the chassis and pivot 360 deg.** A ~3 cm circle
  confirms it, and then `RectFootprint` needs the same offset - the rear
  corner would sweep a circle 21% bigger than the sim models.
- **`W_WAYPOINT` 2.0 is still close to a constant** and is doing no work.
  Harmless, left alone.
- The `--time-scale` / dilation question is settled and unchanged: V_MAX is
  executable, so it stays 1.0.

---

## 14. THE 2026-08-20 EVENING CHANGES - read before training

Section 13 ends with "BOTH GATES ARE GREEN, the next step is a real run".
Before that run happened, a review pass over the whole training path found
one real defect and Pranav made four deliberate changes to the task. All
five are applied, every suite is green, and the expert gate was re-measured
afterwards. **Nothing has been trained yet.**

`TRAINING_EXPLAINED.md` is new and is the companion to this section: it is
the full walk-through of the observation, the reward, the PPO loop and the
curriculum, with measured contributions rather than intended ones.

### 14.1 THE DEFECT: obs 6/7 were a WORLD-frame angle, and unreadable

The arrival-heading requirement handed the policy `sin(req_heading)` and
`cos(req_heading)` of an **absolute world yaw**. The policy has no absolute
yaw input anywhere - every other angle in the 258 has already had yaw
subtracted and is relative to its own nose - so it could not compute the
error it was being paid on.

Measured: with the required heading held at 1.0 rad and the robot rotated
through 8 yaws, **obs 6/7 were byte-identical every time** while the reward
bonus swung -4.89 to +4.89. Over 143 real arrivals the bonus came out mean
-0.22, std **3.54**: i.e. 35% irreducible noise on the +10 arrival, the
sparsest and most valuable event in the reward, on a third of all legs.

This is CLAUDE.md 12.3 again - charged for a quantity it cannot measure -
and it survived because the test that pinned it asserted `sin^2 + cos^2 = 1`,
which is true in either frame.

> **The rule: a unit-circle assertion does not test a FRAME. When an angle
> enters an observation, the test that matters is that it MOVES when the
> robot turns.** That check now exists in two suites.

### 14.2 Arrival facing: every leg, and it selects a SIDE

On instruction, and folded into the same fix:

- `heading_task_frac` **0.30 -> 1.0**. Every goal leg now carries a facing
  requirement, not 30% of them.
- The requirement is no longer a random absolute yaw. It is **"this side of
  the tank points at the goal"**, set by one constant,
  `S.ARRIVAL_FACE_OFFSET_RAD`, which is the bearing the goal must sit at in
  the robot frame on arrival:

  ```
  0.0      FRONT faces the goal    <- the default, and the camera case
  +pi/2    LEFT side faces the goal
  -pi/2    RIGHT side faces the goal
  pi       REAR faces the goal     (backing into a dock)
  ```

- obs 6/7 now carry the robot-frame error STILL TO TURN, from the believed
  pose; the reward uses the identical function on the true pose. One
  definition, `TankTask._heading_error()`, so they cannot drift apart.
- The constant lives in `sim/tank_spec_sim.py`, not `tank_task.py`, because
  `tank_runtime_v3.py` on the Jetson needs the same value and does not
  import the sim package. `test_runtime_v3.py` confirms the two build
  identical vectors to **3e-8**.
- `tank_runtime_v3` now takes `require_heading: bool` instead of
  `req_heading: float`. There is no angle to hand over any more, so there is
  no frame for a caller to get wrong.

Arriving correctly pays +15, backwards +5. Changing the offset changes what
the policy is trained to do, so change it BEFORE training.

Measured over 432 real arrivals, expert driver, before and after:

| | arrival payout | noise share | could the policy see the error |
|---|---|---|---|
| before (world frame, 30% of legs) | +10 **-0.22 +/- 3.54** | 35% | **no** - obs 6/7 did not move when the tank turned |
| after (robot frame, every leg) | +10 **+4.92 +/- 0.60** | 6% | yes, obs 6/7, mean error seen 2.6 deg |

90.5% of arrivals now pay the full +5 and 0.5% pay anything negative.

**Be honest about what this term is at offset 0.0:** a driver that drives at
its goal mostly arrives facing it anyway, so this is a "do not arrive
crooked" correctness guard rather than a hard new skill. It becomes a real
learned skill at +/-pi/2 or pi, where the tank has to deliberately present a
different side. The machinery is identical either way - one constant.

### 14.3 The boot pivot scan is OUT of training

`COLD_START_FRAC` **0.30 -> 1.0**, on instruction. No training episode is
handed a pre-swept map. Every episode now starts the way a robot dropped
into an unknown room starts: it sees what is in front of it and builds the
rest by driving.

**The `prefill(pivot=True)` path is deliberately KEPT and still tested.** It
is the same mechanism that would seed the grid from a pre-scanned room, and
deleting it would delete that capability. See 14.6.

Measured effect, expert driver, 150 steps per level:

| | with pivot | without |
|---|---|---|
| rear-blind sectors valid | 0.97 | **0.72** |
| steps with any invalid fan ray, level 6 | 11.5% | **16.4%** |
| forward fan valid | 0.996 | **0.993** |

So `reverse_blind` finally has a live signal (its multiplier went 0.03 ->
0.28, about 9x) and it is now 7.1% of a random policy's reward mass, up from
1.8%. **If the trained policy refuses to reverse out of a wedge, that is the
first term to look at.**

The forward fan barely moved, which is the point below.

**Deployment consequence:** `startup_scan.py` still pivots at boot on the
real robot, so the tank will arrive at its first step with a BETTER map than
any training episode had. That direction of mismatch is safe - same format,
more true information - but launch with `--skip-scan` if you want an exact
match.

### 14.4 `unknown_caution` is deleted

On instruction: "I only want to train it to drive around any room and avoid
obstacles as it tries to reach its goal."

It was also doing nothing. Measured over real rollouts: **0.16% of the total
reward mass, firing on 2.6% of steps.** The forward cone reads 99.0 to
99.98% observed at every curriculum level, and **still does with the pivot
scan removed**, because the fan points where the tank is driving and fills
itself in. Someone had already raised it -0.1 -> -0.5 to "make it bite";
that was 5x on almost nothing.

TRAINING_CHANGES section 8 item 8 ("to be careful in the fog") is therefore
**withdrawn**. That capability will not be learned, by decision.

Note this IS a behavioural choice now, not a cleanup: with cold starts the
term would finally have had signal. What still protects the tank in unmapped
space is `clearance` and `approach` (privileged true clearance, all-around),
`collision`, `contact`, and the map filling in ahead of it as it goes.

Two terms remain measurably inert and are left alone: `centering` (0.03% of
mass) and `waypoint` (near-constant). Neither is harmful.

### 14.5 The Colab wall-clock table was stale by 3.6x

`colab_setup.md` section 12 was built on **16.2k steps/s measured
2026-08-13** - before `POLICY_DECIM` went 1 -> 4 and before the fan went 32
-> 63 rays. One `env.step()` now runs four body steps: **directly measured
at 97.9 ms against 27.1 ms, a factor of 3.62.**

The T4 row said "5.5 to 9 hours". Realistically it is 15 to 30. Both
`colab_setup.md` and `Tank_Train.ipynb` now say so and point at the sanity
run's printed `steps/s` as the number to trust.

### 14.6 Importing a pre-scanned room LATER still works

Asked directly, and the answer is yes, with no architectural change.

The policy never touches a map. It reads rays, waypoints and a goal bearing;
the map sits upstream of all three. Seeding it from a room scan leaves every
downstream number with the same meaning, in the same units, only more
correct. From the policy's point of view it is the same state it reaches a
few seconds into any episode once it has looked around, handed over at step
1. Training on cold starts does not close that door - it is the harder half
of the same distribution.

Two constraints when doing it: seed **through the raycaster** so the sensor
model, the decay and live correction all still apply, and **keep sensing
on**, because a stored map is allowed to be wrong (curriculum levels 6 and 7
train exactly that case). Full write-up in `TRAINING_EXPLAINED.md` section 9.

The real prize there is not obstacle avoidance, which the policy already
does. It is that the PLANNER stops having to discover topology - which is
section 11.8's open item, and the thing PPO structurally cannot solve.

### 14.7 What was verified, and what was not

Verified on this machine after the changes:

- every suite green: 5 `sim/tests` suites, `test_retrain_fixes`,
  `test_map_hygiene`, `test_floor_plane`, `test_runtime_v2` (26/26),
  `test_runtime_v3`, `test_waypoint_bearing`, `test_wavefront`,
  `test_safety`, `test_motor_bridge`, `test_startup_scan`
- sim and deployment runtime build identical 258-dim vectors to **3e-8**,
  including the new obs 6/7
- **expert gate re-run in full after the cold-start change**, 64 envs, 96
  episodes per level, all 8 levels, **GATE PASSED**:

  ```
  lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals
   0   96    99.0%  0.862     0.98   0.423   0.0%   0.0%   1.0%   3.39
   1   96    97.9%  0.864     1.41   0.207   1.0%   0.0%   2.1%   3.44
   2   97    64.9%  0.878     3.41   0.212   5.2%   3.1%  32.0%   2.70
   3   96    69.8%  0.868     2.64   0.235   2.1%   2.1%  28.1%   2.75
   4   96    62.5%  0.858     3.15   0.153   9.4%   4.2%  33.3%   2.48
   5   96    40.6%  0.911     3.88   0.047  62.5%   4.2%  55.2%   2.12
   6   96    50.0%  0.910     3.61   0.045  66.7%   3.1%  46.9%   2.41
   7   96    51.0%  0.880     4.02   0.037  72.9%   4.2%  44.8%   2.39
  ```

  Compare 13.6: this tracks the pre-change table within sampling noise at
  every level, and levels 2, 3 and 6 came out slightly better. **Removing
  the boot pivot scan did not make the task harder to drive.** Path ratio
  never leaves 0.858 to 0.911, so the waypoint stream is still sound
  everywhere, which is the thing this gate exists to prove.
- reward balance re-measured: expert **+0.19**/policy step, parked **-0.05**,
  random **-0.31**. `progress` is 49% of the mass and `arrival` 26%.
- `tank_env_v2.py`, the one file in the training path with no suite, smoke
  tested: obs shape, auto-reset, curriculum, all 20 log keys, `time_outs`,
  `freeze_curriculum`, no non-finite values over 400 random steps.

NOT verified here, and the one thing left to do:

- **THE 64-ENV SANITY RUN HAS NOT BEEN RE-RUN.** It needs rsl_rl, which is
  not installed on this machine. It is 2.5 minutes and it is mandatory:
  the observation changed (obs 6/7), a reward term was removed, and the map
  regime changed. It has caught four run-ending bugs that were invisible to
  reading the code.

### 14.8 Still open, still baked in by training

Updated from 13.8 after the 2026-08-20 measurement pass. The near-field
sensor model and chassis dimensions are now settled for this run; the
deployment handoff below is still open.

- **`SENSOR_DEAD_ZONE_M = 0.36`** is now the training and deployment value.
  This is the conservative near-field value from the real blind-zone
  observations. Do not train at 0.15 while hardware may be blind to about
  0.36 m. Re-measure later if needed, but treat 0.36 as settled for this
  retrain.
- **`control_node_v3.py` is not yet on the fan.** `RAY_SPEC = N_RAYS` is
  still the legacy full circle and it imports `TankPolicyV2`. Post-training
  work, but do not discover it on drive day.

**Length settled 2026-08-20:** the bare body is about **27 cm** long, and
the LiDAR/front extension brings the total physical envelope to **1 ft**.
The sim keeps `LENGTH_M = 0.3048` as the collision footprint envelope and
records `BARE_BODY_LENGTH_M = 0.2700` separately. That resolves the earlier
"23 cm from the back" mismatch without moving the LiDAR origin.

**Range scale decided off for this run:** `TANK_SPEC.md` still records the L2
range scale failure, but do not change it in the training sim unless Pranav
explicitly reopens it.

### 14.9 THE ROTATION CENTRE IS SETTLED, and the LiDAR is where it should be

Pranav tape-measured it directly on 2026-08-20: **the LiDAR is 9 cm ahead of
the centre of the tank**, 23 cm forward of the back. That is the measurement
aug20night 2.2 was waiting for, and it closes the last geometry question.

The two readings were never in conflict, they were measured from different
origins:

| | |
|---|---|
| 0.0900 m | LiDAR ahead of the **geometric centre**, tape |
| 0.0575 m | LiDAR ahead of the **centre of rotation**, 144-sample circle fit over 650 deg, rms 8.1 mm |

A tracked vehicle turns about its **pressure centre**, and this one carries
mass high and forward, so the rotation centre sits 0.0325 m ahead of the
middle of the box.

**Applied:** `S.BODY_OFFSET_X_M = -0.0325`, threaded through `RectFootprint`
(SDF, clearance, bearing, `max_height`, `corners`, window sizing). The
dynamics rotate about `(x, y)`, so `(x, y)` IS the rotation centre; the
chassis box is now drawn 3.25 cm behind it and the ray origin stays
0.0575 m ahead of it. Net effect, which is the point:

```
rays now originate 0.0575 + 0.0325 = 0.0900 m ahead of the CHASSIS CENTRE
```

exactly where the LiDAR physically is. `S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M`
records the tape value and `tank_spec_sim._check_lidar_geometry()` asserts
the identity **at import**, so changing either offset alone now fails loudly
instead of silently moving the sensor.

**`SENSOR_FORWARD_OFFSET_M` STAYS 0.0575 AND MUST NOT BE SET TO 0.09.** It is
measured from the rotation centre, which is also the point FAST-LIO's pivot
swing is undone about (`control_node_v2.py:186`). aug20night 2.2:
"Substituting 9 cm would over-correct and reintroduce a swing the other way."
Both numbers are now true at once.

**What it fixes.** The sim believed every corner swept the same 0.1797 m
bounding radius:

```
modelled sweep (centred)   0.1797 m, every corner alike
real REAR corner           0.2080 m   +15.7%,  28.3 mm further out
real FRONT corner          0.1531 m   -14.8%
```

The tank believed it was longer in front than it is and **shorter behind than
it is**, and the rear is the half that matters, because pivoting out of a
wedge is what the reverse gear exists for. A full pivot sweeps 41.6 cm
across, not the 35.9 cm modelled. 28.3 mm is over half a grid cell.

`S.SWEPT_RADIUS_M` (0.2080, derived) now sizes spawn and goal placement, so
the tank is never dropped somewhere it cannot turn. Field inflation still
uses `FOOTPRINT_RADIUS_M` deliberately - that is a routing heuristic, and
widening it would make the planner refuse gaps the tank drives through
forwards.

**A second defect fell out of it.** `clearance_and_bearing` returned the
bearing of the nearest obstacle measured from the same origin as the
clearance. But those two answer different questions: the clearance is to the
RECTANGLE, because that is what collides, while the bearing feeds
`approach`'s observability gate, which only asks **"could the fan have seen
this"** - and the fan is cast from the LiDAR, 0.09 m further forward. At
close range that is not a rounding error:

```
obstacle 0.25 m out, 60 deg from the chassis centre
   bearing from the chassis   64.5 deg   -> INSIDE  a +/-75 deg fan
   bearing from the SENSOR    85.6 deg   -> OUTSIDE it
```

Every combination of 0.25 to 0.50 m and 60 to 75 deg flips the gate, and
0.25 to 0.50 m near the fan edge is exactly the braking regime `approach`
exists for. It would have charged for obstacles the fan never looked at,
which is the CLAUDE.md 12.3 R^2 = 0.026 failure creeping back in through the
geometry rather than through the reward. `clearance_and_bearing` now takes
`bearing_from_x` and `tank_task` passes the sensor offset. At 1.5 m the two
origins agree to 3.1 deg, as they should.

Pinned by `sim/tests/test_footprint.py` group 8, including brute-force
collision and clearance references rebuilt around the offset, and the
close-range gate flip above.

**Expert gate re-run in full with the offset geometry LIVE, GATE PASSED:**

```
lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals
 0   96   100.0%  0.859     0.92   0.447   0.0%   0.0%   0.0%   3.46
 1   96    96.9%  0.866     1.38   0.253   1.0%   1.0%   2.1%   3.44
 2   96    62.5%  0.860     2.38   0.235   3.1%   3.1%  34.4%   2.64
 3   96    64.6%  0.869     3.09   0.251   2.1%   1.0%  34.4%   2.67
 4   96    68.8%  0.848     2.64   0.198   7.3%   3.1%  28.1%   2.83
 5   96    43.8%  0.900     4.95   0.045  68.8%   9.4%  46.9%   2.17
 6   96    45.8%  0.888     3.98   0.039  68.8%   2.1%  52.1%   2.29
 7   96    56.2%  0.889     4.75   0.042  69.8%   5.2%  38.5%   2.60
```

Within sampling noise of both earlier tables at every level - the corrected
geometry (spawns sized by the swept radius, the rectangle shifted back, the
sensor-origin bearing) did not make the task harder to drive.

### 14.10 `verify_fixlists.py` - the cross-reference, as code

```
python3 verify_fixlists.py        # 50 checks, no GPU, under a minute
```

Every actionable item in `chnages.md` and `aug20night.md`, plus section 14,
checked against the **live code** rather than against prose. Each line names
the document item it came from, so a failure tells you what to go read.
**Currently 50/50.**

It exists because this project's recurring failure is a document that stops
being true while still reading as authoritative. Two of the checks were
written as text greps first and were wrong: `_inflate` "contains no roll"
failed on the docstring that explains the old bug. Both are now behavioural -
put an obstacle on the grid edge, assert nothing appears on the opposite
edge. **A grep tests the prose; only running the code tests the code.**

It also prints the still-open items at the end, so they cannot quietly drop
off the list.
