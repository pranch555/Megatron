# CLAUDE.md - Tank Robot RL Project Handoff

Autonomous tracked tank: LiDAR navigation via hierarchical RL trained in Isaac Lab,
deploying to a Jetson Orin Nano.

> **2026-11-17: THE FIRST MID-360 DRIVE, READ, AND FOUR FIXES MADE WITHOUT THE
> AMR.** Section 48. The model drove well whenever the map was right; FAST-LIO's
> POSITION (not its heading) slipped from about 5:40 and smeared real walls onto
> open floor. New: a wheel check that stops autonomy and freezes the map when the
> pose moves further than the tracks allow (`pose_slip.py`), every Mid-360 run
> recorded, near cells now forgotten using floor returns (the cause of three
> minutes of "walled off"), and arrival at the end of a route the planner moved.
> All tested off the robot; NOTHING DRIVEN. **Section 49: phase 2 is prepared and
> gated** (the sim now forgets a mover's trail as the robot does, which doubled the
> scripted driver's success at levels 5-7); `tools/mid360/rtx_run_phase2.ps1`
> starts it, but **phase 2 is ON HOLD** until phase 1 is complete enough. **Section 50
> and `DATA_SESSION.md`: the next session with the AMR, ready to run** (obstacle
> checks, the late pose, motor gaps, a recorded test course).
>
> **2026-11-12: ONE BRANCH AGAIN.** `main` now holds everything: the Mid-360
> work from the Jetson (sections 40 to 44; read `HANDOFF_MID360.md` first) and the
> laptop's faces, LOCK sign and gimbal follow (sections 45 and 46, which were
> numbered 40 and 41 before the merge). Section 47 is the merge, what stayed on the
> Jetson, and what to check. Section 42, the iPhone app, is still lost; a stand-in
> written from the code holds its place.
>
> **2026-11-06: LOCKING ON. A HAND FLAT ON THE CHEST LOCKS THE CAMERA ON YOU,
> AND THE GIMBAL KEEPS IT THERE WHILE THE AMR DRIVES.** Section 46.
> `person_lock.py`, `gimbal_tracker.py`. Built and tested against stand-ins:
> no real person, gimbal, D455 or AMR. Voice commands were built the same day
> and REMOVED on Pranav's instruction (46.6); nothing of them remains.
>
> **2026-11-04: FACES AND HAND SIGNALS ARE BUILT, FOR THE PI, AND HAVE NOT MET A
> REAL PERSON, THE PI OR THE AMR.** Section 45. `vision_node.py` and `face_id.py`.
> Armed, it can send `cancel` and nothing else. The rear guard (REALSENSE_PLAN
> 13.1) is declined by Pranav.
>
> **2026-11-03: A NEW SESSION READS `HANDOFF_MID360.md` FIRST.** It says what is
> running right now, what Pranav has decided, what is left before the retrain, and
> the exact commands. The driving data on the Mid-360 is collected; the parked checks
> and every simulator change are not done. Nothing from that session is committed.
>
> **2026-11-02: THE LIDAR IS NOW A LIVOX MID-360 THAT REPORTS DEVICE TYPE 35, SO
> USE `msg_MID360s_launch.py`. THE UNITREE L2 IS GONE, AND `./run_tank.sh` NO
> LONGER NEEDS ANY LIDAR.** It defaults to `--lidar none`:
> hand driving from the console, pose from the wheels, no obstacle stop, goals
> refused. Everything below about the L2 chain needs `--lidar l2`. Section 40 is
> this change; `MID360_PLAN.md` is what has been measured about the new sensor.
>
> **2026-10-15: THE D455 CAMERA IS REMOVED AND THE DEPLOYED POLICY IS
> `model_4000` AGAIN, NOT `model_3400`.** Everything below about the camera
> and the gimbal describes hardware that is no longer on the AMR. Sections 38
> and 39 are the lag work now in progress (phase 1, no retrain); 39 names the
> loop stall (the 10 Hz publish waits on the cloud map's lock) and corrects
> two of 38.1's readings.
>
> **READ `HANDOFF_GIMBAL.md` FIRST (2026-09-07).** It is newer than every
> section of this file and it supersedes them on the gimbal, the camera in the
> driving loop, the self mask, the box mission and the hand signals. It also
> records a SIMULATOR BUG that every training run since 2026-08-24 was affected
> by, `model_3000` and `model_4000` included: `SimOccupancyGrid.clear_footprint`
> indexed the grid transposed, so the sim's body eraser cleared the mirror image
> of the footprint while the robot's cleared the right cells. Fixed, and
> measured at +14.3 points of success and 14.9% -> 0.0% timeouts at level 4.
> Its section 0 names four test gaps that must be closed BEFORE the next
> retrain.
>
> **START A NEW SESSION BY READING SECTION 27 OF THIS FILE**, then 26, then
> 25, then 23. Section 27 (2026-09-04) is the newest state; section 23
> (2026-08-24 night) is the last state that was actually DRIVEN, and it is
> still the one the hardware is in. Sections 25 to 27 have all been written
> since, and none of them has been driven.
>
> **SECTION 27 IS THE COLOUR POINT CLOUD, AND IT IS TESTED BUT NOT
> CONNECTED.** `pi_camera_node.py` -> `camera_link.py` -> `camera_client.py`
> -> `colour_fusion.py` -> the `CloudMap.colour()` that had been waiting for
> a camera since the carving rewrite. 70 checks in
> `tests/test_colour_fusion.py`, `verify_fixlists` **187/187**, and the
> occlusion test measured on a synthetic wall-behind-box scene: **441 wall
> voxels in the box's shadow, 0 of them coloured.** But there is no camera,
> no Pi, no Jetson and no `pyzmq` on the machine it was written on, so the
> CODEC is tested and the TRANSPORT is not, and **the extrinsics are tape
> measurements rather than a calibration** - the room will colour slightly
> wrong until a board is solved for (REALSENSE_PLAN 2.1). Bring it up with
> `--fake` first; 27.8 is the order. It also reverses REALSENSE_PLAN 16.1
> (fuse on the Pi) on a measurement, and fixes a 25% error in
> `measure_near_field.py`'s range column before anyone ran it.
>
> **SECTION 25 IS UNVERIFIED CODE. NO SUITE HAS BEEN RUN AGAINST IT** - there
> is no torch on the Mac it was written on - and twelve of its
> `verify_fixlists` checks have never executed. Run `verify_fixlists.py` and
> `run_all_tests.py` BEFORE anything else, expect **154** checks, and
> read 25.7 before quoting any of it. The ROOM finding is measured on both
> sides; the other three changes are transfer hypotheses with mechanisms and
> no measured effect on driving.
>
> **THE SIM AND THE ROBOT DISAGREED ABOUT THE ROOM.** Pranav watched it drive
> in Isaac Sim, found it crisp where the real tank is not, and named the
> cause: the real room is about 2.1 m. Measured, the space is a **2.44 x
> 5.84 m corridor** while `ROOM_MIN_M` was **3.0**, so **no training room was
> ever as narrow as any room this tank has driven**. `obs[10]` saturates on
> 9.2% of sim steps and 0.0% of real ones; the median yaw rate is **24x**
> higher on the robot. Rooms are now 1.8 to 7.5 m with the sides drawn short
> then long, and 29.2% of them are at or under the real corridor width
> against 0.0% before. Three more sim/robot gaps went in with it: the SAFETY
> VETO, the BODY ERASER and a stale obs 15/16 on every mode change.
>
> **IT DRIVES. THE TWO-WEEK OVERTURNING IS FIXED, AND NEITHER FIX WAS A
> RETRAIN.** `model_3000` unchanged, same weights that reached nothing at
> 439 deg/m, now reaches **7 goals of 7 set** at 176 deg/m, 98.1% of AUTO
> steps `ok`, **0.0% `blocked`**, best leg 83 deg/m. The two faults were
> (1) the LOW channel reading the floor, section 22, and (2) the PLANNER
> running on the control thread, 22.12 - median replan 115.6 ms -> 1.3 ms,
> loop 30.1 -> 51.2 Hz, board latched 75.7% -> 12.2% of driving time.
>
> **THE OBSTACLE DEADLOCK WAS CADENCE, NOT THE REWARD, AND I CALLED IT
> WRONG** (23.2). 22.12 said it needed the retrain because reverse is priced
> at 3.4-8.9x a forward run. It resolved with a timing fix and no reward
> change: inside 0.35 m the tank went from 20% driving at +0.026 m/s to
> **90% driving at +0.151 m/s**. The reward asymmetry is real and was not
> the binding constraint.
>
> The **stall watch fired on hardware for the first time** and the escape
> worked (23.3). **Do NOT re-derive `POSE_LEAD_S` from one log** - 23.4
> records a 311 ms "finding" that was a single-segment fit artefact, killed
> by measuring the odom publish rate, which is flat at 39-41 Hz.
>
> **Before phase 2 of the retrain, re-run BOTH gates** - the observation
> changed when the low channel went off (22.10 defect 4, 14.7).
>
> **THE LOW-OBSTACLE CHANNEL WAS READING THE FLOOR, AND THAT IS THE
> OVERTURNING.** Fifty of the 258 observation dims report "nothing low
> within 1.5 m" on 97.3% of fan rays in TRAINING and fire on 80-96% of them
> on the ROBOT, median 0.525 m, on 98-100% of the dead-ahead rays, and they
> keep firing with the tank PARKED. `_accumulate_low` kept every return with
> `0.0 < z < 0.07` while the floor plane is fitted to z = 0 and the measured
> floor RMS is 0.023 m, so half of every floor return was folded in and
> three scans confirmed it. Closed loop, open floor, goal 2 m STRAIGHT
> AHEAD, only this channel changed: **`model_3000` rotates 15 deg with it
> silent and 169 deg with the real profile.** `model_1999` goes 52 -> 53 and
> barely notices, because the retrain made the heading loop 2.17x stiffer -
> which is why the newer, better policy drives worse. **FIXED in
> `ray_extractor_v2`, no retrain needed, NOT YET DRIVEN** (22.7 item 1).
>
> Section 21's planner block, the pose lead and the waypoint stream were all
> ELIMINATED by controlled experiment (22.5). The planner block is real and
> still worth fixing; it is not the spin.
>
> **THE RETRAIN LANDED AND THE TANK STILL OVERTURNS.**
> `checkpoints/2026-08-24_10-37-12/model_3000.pt` is the best policy this
> project has produced in SIMULATION - 2.54 yaw sign changes per metre
> against 4.55 for `model_1999` - and it turns 439 deg per metre on carpet.
> The first drive log ever taken with per-stage loop timing says why the
> simulator cannot see it: **`_replan` runs on the control thread and blocks
> it for 67% of every autonomous second**, 476 replans at 99.7 ms each,
> 6.8 Hz, with the wheels holding their last command and the board latching
> it forever. The sim plans in zero time, so none of that is in any policy's
> training distribution. **The fix is a deployment change, needs no retrain,
> and IS NOT YET WRITTEN** - it is item 1 of 21.7. It also overturns 17.7,
> which measured replan steps as faster than average and cleared them.
>
> Two suspects were ELIMINATED by that same log, which is why the search
> narrowed: the map is clean (`blocked` on 30 of 40100 steps, `clear_swept`
> holding) and the pose lag at 152-381 ms sits inside the 40-400 ms the sim
> trains.
>
> Section 20 (2026-08-24) is the previous state: **the tank was being caged
> by its own occupancy grid.** Cells in
> a ring 0.14 to 0.36 m out could be painted and never cleared, so it laid
> down phantom obstacles as it drove and then executed the trained
> wedge-escape manoeuvre against a wedge that did not exist. That is the
> erratic turning. Parked in the same spot four minutes apart, the nearest
> return read 0.70 m and then 0.15 m on a tank that had not moved.
> `_visibility` now returns a separate FADE mask so the ring can be
> forgotten without any free space being invented, and the pose the policy
> steers on is predicted forward by its measured 0.26 s of lateness.
> **It has now been driven and the map fix holds** - the cage went from 13.0x
> pinned at the ray-march floor to 2.4x with nothing below 0.30 m (20.9).
> What survived is the heading overshoot, and 20.10 budgets it to 68 deg
> against 63 measured with the pose lag as only 21% of it: the rest is the
> command EMA and the yaw coast. **That budget is now known to be
> INCOMPLETE** - it omitted the planner block of 21.4, which adds ~11 deg
> per replan at 6.8 Hz and takes it to roughly 79 deg.
> **20.8 called the retrain the only item in front of the driving. It has
> since been run (section 21) and it was not sufficient.**
>
> Section 19 (2026-08-23 night) is the previous state: the tank was
> structurally BLIND to anything tall within 0.29 m of the sensor, because
> FAST-LIO's `preprocess.blind` was 0.3 and deleted those returns before the
> cloud was ever published. That value lives in the ROS workspace, OUTSIDE
> this repo and outside version control. It is now 0.10 and `run_tank.sh`
> refuses to arm the motors if it drifts back. **19.6b predicted section
> 20's fault** and listed it as the next item; it turned out to be the whole
> story.
>
> Section 17 (2026-08-23 day): `model_1999` drove, avoided obstacles well, and could
> not hold a heading. Four defects were measured, three of which had never
> been modelled in the simulator at all, and the largest of them is that
> the policy's own yaw rate on the robot is a model of its own COMMAND
> rather than a measurement. Section 17.14 is the ordered next-action list,
> and the first three items are BENCH work, not training.
>
> **Section 18 names the CURRENT CHECKPOINT**,
> `checkpoints/2026-08-23_04-00-45/model_1999.pt`, and records the two stale
> default strings that were still loading the superseded `model_1300`.
>
> Section 14 (2026-08-20 evening) is still the reference for the
> observation contract and the arrival-facing task.
> `TRAINING_EXPLAINED.md` is the companion walk-through of how the reward
> and the training loop actually work, with measured numbers.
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
- ~~**OPEN ITEM**~~ **SUPERSEDED 2026-08-22, not an open item.** This is the
  Isaac stack that section 11.7 retired; `tank_obstacle_env.py` is not in the
  training path and nothing reads these values. Left in place only so the
  history reads straight. Original text: tank_obstacle_env.py BLOCK 1 contains GUESSED physics values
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
- ~~**OPEN ITEM (asked ~5 times, never done): tape-measure one wall-to-wall
  span.**~~ **SUPERSEDED 2026-08-22, not an open item.** `ROOM_SCALE` lives in
  `tank_room_env.py`, part of the Isaac room stage retired by 11.7. Nothing in
  the current stack reads it. Do not go and measure this; it buys nothing.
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
- ~~**`control_node_v3.py` is not yet on the fan.**~~ **CLOSED 2026-08-21**,
  see section 15. It now casts `sensor_fan.all_angles_rad()` (63 entries),
  builds `TankPolicyV3`, and derives its safety arc from the ray ANGLES.
  Pinned by six behavioural checks in `verify_fixlists.py`.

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


---

## 15. THE 2026-08-21 DEPLOYMENT SWITCH - the node runs the v3 policy

A 258-dim policy was trained (`checkpoints/2026-08-21_05-54-06`) and the
deployment path was switched onto it. Section 14.8's last open item is closed.
**Nothing here has been run against hardware** - the tank was disconnected.

### 15.1 The checkpoint

`checkpoints/2026-08-21_05-54-06/model_1300.pt`, `actor.0.weight` (128, **258**).

**The run stopped at iteration 1319 without writing its final checkpoint.**
The event file logs steps 0..1319; checkpoints land every 100, so `model_1300`
is the newest and it is 19 iterations shy of where the run ended. The Colab
target was 2000, so this is about 65% of the planned run. There is no
`model_1319.pt` and no `git/` metadata (that directory exists but is empty).

**It was trained from THIS tree, and that is provable.** The event file has 14
`Reward /` tags and no `unknown_caution`. Only the Megatron tree deletes that
term (14.4); `/mnt/ssd/simTankJetson101` still has it. The 14 tags match
`sim/tank_task.py`'s term set exactly.

Training curve, averaged over windows - flattening, not collapsed:

```
  window     mean_level  success  bump   goals  reward  noise_std
   0-99          0.57      11.3%  13.4%   1.15  -15.7     0.36
 300-499         4.84      22.1%  61.6%   1.75  -41.9     0.15
 700-899         6.25      47.6%  78.0%   2.47  -23.9     0.15
1100-1199        6.51      55.9%  77.4%   2.66   -5.1     0.15
1200-1319        6.54      57.2%  77.0%   2.67   -6.2     0.15
```

Noise std sits ON the 0.15 floor from iteration ~300, which is the floor doing
its job (section 5, run 1). `mean_level` gained 0.03 over the last 200
iterations, so the curriculum is at its frontier.

**Bump rate 77% at mean_level 6.5 looks alarming and is not, quite.** Compare
the expert gate at fixed level 6 (14.9): 68.8% bump, 45.8% success. The policy
is at 57.2% success against a 50.2% baseline while bumping ~8 points more.
It beats the reflex on the metric the curriculum promotes on and does not yet
beat it on contact. Levels 5-7 are where dynamic obstacles run at full speed
and 13.6 names them as the case a reflex cannot express - so this is the gap
the remaining ~700 iterations were meant to close.

### 15.2 Measured in sim, which is the real quality evidence

`play_v2.py --level 3 --episodes 40 --num_envs 32`, on CPU:

```
  success (settled at final goal)      85.0%
  goals : contacts                 11.91 : 1      bar: D3 >= 3.0
  episodes that touched anything      12.5%       bar: under 10%
  path length ratio          median 1.016x   mean 1.286x
  yaw sign changes                3.11 per metre
  min clearance              p5 0.009   p50 0.212 m
```

Comfortably over the section 10 judgment bar. Contact episodes are 12.5%
against a "under 10%" bar - the one number that misses, and it is the same
contact gap the training curve shows.

### 15.3 What changed in the deployment path

`control_node_v3.py`, `sim_server.py`, `run_tank.sh`, `verify_fixlists.py`.

1. **`RAY_SPEC = tuple(FAN.all_angles_rad())`** - 63 entries, 50 fan +
   13 rear, replacing the 32-ray full circle. `ray_extractor_v2` already
   accepted an angle list, and `web/app.js` already drew `caps.ray_angles_deg`
   (13.7 item 4), so both followed from this one line.
2. **`TankPolicyV3`** replaces `TankPolicyV2`, and `policy.step()` now passes
   the **goal** - the v3 observation carries it at indices 10-12 and derives
   the arrival-facing error at 6-8 from it (14.1, 14.2). `step()`
   self-decimates to 12.5 Hz, so the 50 Hz call site is unchanged.
3. **THE SAFETY FORWARD ARC IS NOW DERIVED FROM ANGLES.** This is the one
   that would have hurt. `safety.FORWARD_ARC` is `(0,1,2,14,15)`, a SIXTEEN-ray
   literal; `V2_FORWARD_ARC` is `(0,1,2,3,4,28,29,30,31)`, the 32-ray
   correction. Under the 63-entry fan that second literal watches
   **-73.5..-61.5 deg and +10.5..+19.5 deg, and MISSES DEAD AHEAD ENTIRELY**:

   ```
   dead-ahead ray is index 24, at -1.50 deg   -> not in the literal
   derived +/-45 deg set: 30 rays, idx 10..39, -43.5..+43.5 deg
   ```

   The emergency stop would have been staring at the right flank while the
   tank drove into a wall, and every suite would still have passed, because
   `test_safety.py` asserts on indices and never on directions. This is
   13.2's rule ("derive sector groups from ANGLES, never index literals") and
   14.1's rule ("a unit-circle assertion does not test a FRAME") arriving
   together in the last line of defence. `forward_arc()` derives it at call
   time; `V2_FORWARD_ARC` stays for `control_node_v2.py`.
4. **`run_tank.sh` pointed at the WRONG TREE.** `TANK_HOME` was
   `/mnt/ssd/simTankJetson101`, the pre-08-20-evening copy, which differs in
   two silent ways: `SENSOR_DEAD_ZONE_M` is **0.15** there against the 0.36
   this model trained under (14.8), and its `tank_runtime_v3.py` still takes
   the **world-frame `req_heading`** that 14.1 records as the defect. Neither
   raises. Both just drive badly. Now `/mnt/ssd/Megatron`, and `CKPT` is the
   new checkpoint.

### 15.4 A SIXTH SILENT KILLER, and this one is in the simulator

`sim_server.py`'s `SimSource` stamps odom with the tank's **sim** clock
(`tank.t`), while `SafetyLayer` ages timestamps against the **wall** clock.
The difference is not sensor silence, it is the loop's real-time deficit -
and that only ever grows. On a host that cannot hold 50 Hz the watchdog
latches `watchdog_odom` permanently and never recovers.

It presents exactly as a dead sensor. Measured here: goal 1 arrived normally
(loop held 50 Hz); goal 2 froze at (3.70, 2.16) for 56 s with `plan.ok=True`,
`mode=AUTO`, a valid route and zero contacts, while the loop kept stepping.
Every plausible explanation - planner, policy, goal handling - was wrong.

`TankController` now takes a `clock` argument and passes it to `SafetyLayer`;
`sim_server` passes `lambda: tank.t`. On the robot both clocks are wall time
and the default is unchanged. With it matched, both goals arrive:

```
  goto (4.3, 3.4)   ARRIVED  1008 steps  0 contacts
  goto (1.2, 1.2)   ARRIVED   958 steps  0 contacts   (back through the doorway)
```

This is 12.2's rule again, one turn further out: it is not enough for a
constant to be measured from the data, **two clocks that get compared have to
be the same clock**, and nothing in either module said which one it was.

### 15.5 Verified here, and what is NOT

Green after the changes: `run_all_tests.py` 8/8, all 5 `sim/tests` suites,
`verify_fixlists.py` **57/57** (six new behavioural checks pin the fan, the
caps, the policy class and the derived arc), `test_runtime_v3`,
`test_runtime_v2` 26/26, `test_retrain_fixes`, `test_map_hygiene`,
`test_floor_plane`. Plus the two-goal closed-loop drive above, through the
real grid, planner, policy, safety layer and control loop.

**NOT verified - nothing was connected:**

- no I2C, no LiDAR, no FAST-LIO. Every hardware claim is untested.
- **the bench ladder in section 8 still applies and has not been walked.**
  Start at tracks-in-air sign checks: spin CCW -> w > 0, hand in front ->
  the ray near index 24 shrinks, **not index 0** - index 0 is now -73.5 deg,
  the right flank. That single change will trip anyone reading old notes.
- `startup_scan.py` still pivots at boot, so the robot's first step has a
  better map than any training episode had (14.3). Safe direction; launch
  with `--no-scan` for an exact match.
- **`--time-scale` / `speed` must stay 1.0** (13.1). V_MAX 0.3096 is
  executable; dilation is for the old 0.5 m/s policy and would rescale
  per-step displacement away from training.
- `--max-wheel` stays at or below **8.18** (11.5): above it the bridge clips
  each wheel independently and destroys the steering differential.

### 15.6 The judgment call left open

`model_1300` is a 65%-complete run whose curriculum was still inching up. It
clears the sim bar at level 3 and it is honestly worse than the scripted
expert on CONTACT at levels 5-7. **Finishing the run to 2000 iterations is
the cheapest way to close that**, and it costs nothing but Colab time, since
`train_v2.py --resume_ckpt` exists and the noise floor removes the
collapsed-std resume hazard (section 5). Driving `model_1300` first is a
reasonable way to shake out the hardware path - it is a real, working policy -
but do not read a contact on carpet as a hardware fault before checking
whether it is the 77% bump rate showing up.

### 15.7 THE CONSOLE NOW SHOWS BOTH MAPS, AND THE REAL FAN

Switching the node to the fan (15.3) left the viewer honest but incomplete: it
drew the right ray angles onto a single map, and the single map was the
PLANNER's. That hides the one comparison worth having.

**Two map layers on one channel.** `TMAP` frames now carry `layer` in the
header: `plan` is `world_map.WorldMap`, `obs` is the rolling
`ray_extractor_v2.OccupancyGridV2`. The console draws the observation grid as
a cyan overlay ON TOP of the planner's map, with a "Live map" toggle.

Why it earns its place: the two maps disagree by design, about 1.3 s for a new
wall (13.5), and without both on screen "the tank is ignoring that wall" and
"the tank cannot see that wall yet" look identical. With both, it is one
glance:

```
cyan present, route unchanged   it sees it, planner catching up   -> normal
no cyan                         it genuinely cannot see it        -> sensing
amber, no cyan over it          remembered, not currently visible -> expected
```

Rules that keep the two from drifting, all pinned by tests:

- **One cell code space.** 0 unknown, 1 free, 2 occupied, 3 low hazard, the
  last emitted only by `obs`. One JS decoder reads both layers.
- **One encoder.** `world_map.rle_encode` was pulled out to module level so
  the observation grid reuses it rather than growing a second copy of the
  format. `WorldMap.encode_rle` now delegates to it.
- **`obs` free space draws TRANSPARENT.** An overlay that paints its own free
  cells opaque is a second floor over the planner's map, and the comparison
  is gone. This is the one that would look fine and be useless, so
  `tests/test_frontend.py` runs the real `app.js` under node and asserts
  alpha 0 on codes 0 and 1 and nonzero on 2 and 3.
- **`obs` rolls with the robot**, so its origin moves even when no cell
  changes. Its revision is a SCAN COUNTER, not a content hash, or the overlay
  lags the tank across the floor.
- `map_source()` may return one `(rev, header, blob)` or a list; the server
  keys its "already sent" bookkeeping on `layer`. A single shared counter
  would have made each layer's arrival suppress the other's.

**The fan is now drawn as what it is.** Three fixes, all the same shape as
13.7 item 4 - a viewer that looks normal while lying:

1. **Rays originate at the SENSOR**, not at the pose. The pose is the rotation
   centre and the LiDAR sits ahead of it (14.9); drawing from the pose slid
   the whole fan backwards by that offset, worst exactly where it matters.
2. **The 13 rear entries are drawn as WEDGES**, not lines. Each covers 16.2
   deg, about five fan spacings. A hairline claims a bearing the sensor never
   measured, and drawn identically to fan rays it overstates rear resolution
   about fivefold.
3. **The 0.36 m blind disc is drawn**, because a short reading inside it is
   memory rather than a live return, and the radar marks which rays are in the
   safety arc.

`caps` gained `n_fan`, `n_rear`, `fan_deg`, `rear_sector_deg`,
`sensor_forward_offset_m`, `sensor_dead_zone_m` and `forward_arc_idx` - all
derived, never typed, same rule as `ray_angles_deg`.

**Verified:** `run_all_tests.py` 8/8 including `test_frontend` and
`test_web_console`, `verify_fixlists.py` **64/64** (seven new checks on the
two-layer path), all 5 `sim/tests`, and a browser stand-in connected over a
real websocket to `sim_server` confirming both layers arrive tagged, decode to
100% of their grids and match the node's own `codes()`.

**Still not verified against hardware.** Nothing was connected.

### 15.8 A SEVENTH SILENT KILLER: the divergence check was firing on jitter

Found 2026-08-21 by reading the two real drive logs in `logs/`, both of which
ran `model_1300` on the 63-ray fan. It is the same shape as the other six.

`SafetyLayer.feed_pose` rejected any pose implying more than 1.2 m/s and
LATCHED on a single sample. Its `dt` is the gap between message ARRIVALS
(`Ros2SourceV2` sets `t_odom = time.monotonic()` in the callback), not between
the measurements. Measured over those drives that gap ran **21 ms to 410 ms
around a median of 80 ms**. An ordinary 2 to 3 cm step reported after a short
gap divides out at 1.3 to 2.0 m/s and trips a check meant for teleportation.

```
                          drive 11:55     drive 13:11
  false divergence trips        9               5
  tank's actual average     0.124 m/s      0.085 m/s     (max 0.36)
  largest genuine step        6.2 cm         8.1 cm      (jump limit 30 cm)
  longest run of bad samples     1              1
```

Every trip latched and needed a human to clear the estop, which is most of why
those drives are 84% and 19% ESTOP with only 4.6% and 27.2% in AUTO. For
contrast the OBSTACLE stop (`blocked`) fired on 0.27% and 0.6% of steps: the
tank was almost never stopped by something it could see.

**The fix is persistence, not a looser limit.** A diverged estimator does not
emit one bad sample, it emits nothing but bad samples, and the measured
longest run of consecutive over-speed samples was 1. So:

- the JUMP test (0.30 m) still latches on ONE sample, and it is the half that
  catches the real thing: the recorded failure moved about 600 m per sample.
- the SPEED test now needs `max_plausible_speed_run` (3) consecutive samples,
  which still latches within about 240 ms of a genuine blow-up.

Replaying both logs through the real `SafetyLayer`: **14 trips -> 0**, while a
sustained 1.37 m/s with only 11 cm steps is still caught at sample 3.
`tests/test_safety.py` groups 15 to 19 pin all of it, including the log replay
itself, so the threshold is tied to measured data rather than to an argument.

> **The rule, again: a rate is only as good as the clock under it. `dt` from
> message ARRIVAL is not `dt` from measurement, and dividing by it turns
> scheduling jitter into physics.**

Note the loop timing this exposed and did not fix: median 19.7 ms, but 9.3% of
steps take over 40 ms (p95 112 ms, max 262 ms), mostly replans. That is worth
attention on its own.

### 15.9 THE OVERSHOOT DIAGNOSED: the sim stops in half the distance the tank does

The 2026-08-21 armed drive oscillated +/-150 deg in heading while advancing
1.8 m in 34 s. Three hypotheses fell in sequence, each killed by a controlled
measurement after a log inference had pointed the wrong way:

1. **"Right track weak in reverse" - FALSE.** `motor_symmetry_test.py` (new,
   bench, tracks in air): both tracks 0.98-1.02 of command, both directions,
   0.01 rad/s mismatch. The log's apparent 27%-in-reverse was ENCODER
   QUANTISATION: at a 1.7 ms loop step a wheel at 4 rad/s accrues 3.4 integer
   counts, and 28% of driving steps read exactly zero.
2. **"Yaw gain is 2x off" - FALSE.** `characterize.py` phase B, 3 runs:
   yaw gain 0.261-0.273 at diff >= 8 vs 0.2583 assumed (1-6%), effective
   track width 0.157-0.162 vs 0.168. The 0.10-0.12 estimate came from
   regressing the lagged command model against pose during the oscillation
   itself - r 0.49, slope attenuated to meaninglessness.
3. **The real gap: the CHASSIS coasts 0.164 m; the sim coasts 0.060 m.**

The third one had been measured before and DISMISSED. `tank_spec_sim.py`'s
fall-tau note recorded phase B's 0.164 m, correctly identified that the method
(summed |delta pose|) turns FAST-LIO jitter into distance - a parked tank
accrues 0.033 m/s of fake path, 7.8 m over a 236 s dry-run log - and then
drew the wrong conclusion: it kept the ENCODER number (0.079 m, tau 0.195)
instead. Re-measured with NET displacement (jitter cancels; parked tank reads
12 mm): 0.132 / 0.155 / 0.205 m over three runs, mean 0.164 m. The same
number, from a method the noise argument does not touch.

**Both measurements are real. The wheels turn 0.079 m worth while the chassis
travels 0.164 m: the tank SKIDS 2.1x as it stops.** The sim couples chassis to
wheels rigidly (`v = r * mean(wl, wr)`), so feeding it the encoder tau halves
the stopping distance and the policy learns to brake a factor of two late. At
W_MAX that is ~80 deg of unmodelled pivot overshoot - the oscillation, exactly.

Applied (nothing trained yet):

- `FALL_TAU_S` 0.195 -> **0.4556** (reproduces the chassis coast;
  phenomenological - it fakes skid by coasting the wheels longer).
  `FALL_TAU_S_WHEELS = 0.195` and both stopping distances recorded separately.
- `SafetyConfig.stop_distance` 0.25 -> **0.30**: worst measured coast is
  0.205 m; 0.25 left 45 mm.
- `characterize.py` B2 rewritten to NET displacement + 2 cm settle ball
  (validated on synthetic data: old method +33% error and 0.132 m on a tank
  that never moved; new -7% and 0.006 m).
- B1 sweep gains diffs 2, 3, 5, 6: three runs showed the yaw gain sagging 27%
  at diff 4 (0.199 vs 0.273) - the small-correction regime - and one point is
  not a curve. Re-run before deciding whether the sim needs the knee.
- `test_dynamics` stopping-distance check now tracks S.STOPPING_DISTANCE_M.

> **The rule this time: two instruments measuring different things do not
> disagree. Encoders measure the wheels; the pose measures the chassis; the
> difference IS the skid, and it was the signal, not the noise.**

Suites all green after the change. **Expert gate re-run in full on the new
coast dynamics (FALL_TAU_S 0.4556), 64 envs, 64 episodes per level, on the
Orin GPU (15.10). GATE PASSED.**

```
lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals   secs
 0   64   100.0%  0.878     0.99   0.434   0.0%   0.0%   0.0%   3.47    305
 1   65    98.5%  0.882     1.36   0.255   1.5%   1.5%   0.0%   3.48    354
 2   72    54.2%  0.881     3.56   0.208   6.9%   5.6%  40.3%   2.51    395
 3   71    67.6%  0.888     4.74   0.263   5.6%   2.8%  29.6%   2.58    373
 4   75    68.0%  0.875     2.95   0.195   5.3%   4.0%  28.0%   2.84    389
 5   66    37.9%  0.903     4.95   0.036  72.7%   6.1%  56.1%   2.15    369
 6   67    37.3%  0.898     4.56   0.039  73.1%   4.5%  58.2%   2.07    360
 7   66    50.0%  0.908     3.99   0.031  72.7%   3.0%  47.0%   2.47    378
```

Against the last pre-change table (14.9, coast 0.060 m): levels 0-1 identical
within noise (100/96.9 -> 100/98.5), path ratio still 0.875-0.908 everywhere
so the waypoint stream is untouched, and the failure MODES are unchanged:
levels 2-4 on the clock, 5-7 on contact. The one consistent shift is bumps
at levels 2-4: 3.1/2.1/7.3% -> 6.9/5.6/5.3%. A driver tuned for a 6 cm coast
now meets clutter with 16 cm of coast, and that is the gap a retrained policy
is expected to close by braking earlier. Level 5-6 success dipped 44/46 ->
38/37% at 64 episodes; sampling noise at this count is about +/-6 points, so
it is suggestive, not established.

**A 64-env sanity run (200 iterations) is the remaining gate before training.**
Its dependencies are now in the GPU venv (15.10 trap 4 for how):
`rsl-rl-lib 3.0.1`, `tensordict 0.12.4`, `tensorboard 2.21.0`, GitPython,
with torch verified still at 2.11.0 afterwards and `rsl_rl.runners`,
`rsl_rl.algorithms`, `tensordict` and `tensorboard` all importing.
torchvision was NOT needed at import and was not installed; the jp6/cu126
index carries 0.26.0 for torch 2.11 if a future rsl_rl version demands it.
The run itself: `./gpu_python.sh train_v2.py --num_envs 64 --max_iterations 200`.

**64-env sanity run on the new coast dynamics: PASSED, 2026-08-22.** 200
iterations in 38 min on the Orin (10-12 s/iteration, collection-bound),
checkpoints in `logs/tank_v2/2026-08-22_16-27-05/` (`model_199.pt`).
Against the 13.8 criteria, the reference being the last passing sanity run
on the 0.060 m coast:

```
                              reference (13.8)      this run
  action_oob, final            about -0.01           -0.001
  progress                     positive throughout   NEGATIVE for 40 iters, then +0.04..0.07
  arrival nonzero from iter    50                    ~50 (0.003 at 40-59, 0.030 at 60-79)
  goals per episode, final     1.33                  1.67
  mean_level, final            2.72                  2.92
  noise std, final             0.28 (floor 0.15)     0.31
  mean episode length, final   706                   731
  mean reward                  -141 -> -7            -83 -> +6
  NaN                          none                  none
  parked (12.4 failure)        no                    no: bump 33%, goals reached
```

Every criterion holds and most land slightly ahead of the reference. **The
one visible effect of the 2.7x longer coast is the start:** progress sat
negative for the first 40 iterations where the reference was positive from
the beginning, and `action_oob` took twice as long to decay. A random policy
now overshoots everything, so the first thing it has to learn is to brake.
It learned it.

Flagged, not failed: `success_rate` is 0.000 and `timeout_rate` 1.000 at the
end, while goals per episode is 1.67 and `arrival` pays out. Success means
settled at the FINAL goal; at 200 iterations x 64 envs the policy collects
respawning goals but has not learned to finish the last one. The real run
at 4096 envs had 11% success in its first 100 iterations, so watch that
this climbs there rather than assuming it.

**Both gates are green. The retrain is cleared.** It is a Colab job: at the
benchmarked 890 env-steps/s the Orin would need about 2.5 days for
4096 envs x 2000 iterations, against 15-30 h on a Colab T4 (14.5).

### 15.11 Two small things fixed before the run that matters

**Every run's `git/` directory was empty, and now it will not be.** The
sanity run above wrote an empty `git/` exactly as the 2026-08-21 run did.
Cause: rsl_rl's `OnPolicyRunner` defaults `git_status_repos` to
`[rsl_rl.__file__]`, its own pip-installed package, which has no `.git`.
`train_v2.py` now calls `runner.add_git_repo_to_log(os.path.abspath(__file__))`
right after building the runner, so each run stores this repo's commit hash
and full uncommitted diff beside its checkpoints. 15.1 had to prove the
checkpoint's provenance by counting reward tags; that should never be
necessary again.

**`tank_spec.json` is a record of the LAST `characterize.py` run, not the
source of truth.** After the three Phase B runs it holds the final run only:
`stopping_distance_m 0.2052`, five `turn_response` rows (diffs 4-20), and
no `fall_tau_s` / `rise_tau_s` keys (they were never written by this
version). The sim reads NONE of that: `FALL_TAU_S` and `STOPPING_DISTANCE_M`
in `tank_spec_sim.py` carry the 3-run means and are what training uses. The
only consumer is `sim/tests/test_dynamics.py` group 2, which checks the
sim's yaw curve against whatever `turn_response` rows exist - its loop is
generic, so the upgraded B1 sweep (9 rows) will not break it; only its
"all five rows" wording was stale and is fixed.

**Committed 2026-08-22 as `9b8a31b`** on `main`, on instruction: 54 files,
every change in sections 15.3 to 15.11, the `checkpoints/2026-08-21_05-54-06`
run, and the five 2026-08-21 drive logs with their FAST-LIO and LiDAR logs.
**NOT pushed** - that was not asked. Colab trains from GitHub, so the push
has to happen before the retrain or it trains on the old 0.195 s coast.

Two machine-side things that had to be done to make that commit honest,
both reversible, neither global:

- **`git-lfs` was not installed**, while `.gitattributes` routes every
  `logs/*.jsonl` and `logs/*.log` through LFS and HEAD stores the old logs
  as 128-byte pointers (the old logs on disk here ARE pointers; their
  content was never fetched to this machine). Without the binary, `git add`
  would have committed 125 MB of raw JSON, a 77 MB blob among it, into
  history forever. Installed the official v3.7.1 linux-arm64 build into
  `~/.local/bin` (on PATH; sha256 verified against the release manifest)
  and ran `git lfs install --local`, so the filter is configured for THIS
  repo only. The commit was guarded: every staged log was checked to be a
  pointer before committing, and all 15 were. 126 MB sits in `.git/lfs`
  waiting for the push; with the ~280 MB already on GitHub that is well
  inside the 1 GB free LFS quota.
- **No git identity was configured.** Set `user.name`/`user.email`
  repo-locally to the identity on the two existing commits.

`logs/tank_v2/` (the sanity run) stays out by `.gitignore`, deliberately.

### 15.10 GPU venv for the sim, separate from the deployment venv

`/mnt/ssd/tank_venv` carries `torch 2.13.0+cpu` - the generic pip wheel, which
cannot see the Orin's GPU. The JetPack 6 (L4T R36.4.7, CUDA 12.6) CUDA build
comes from NVIDIA's own index, `https://pypi.jetson-ai-lab.io/jp6/cu126`.

Installed into a SEPARATE venv, `/mnt/ssd/tank_venv_gpu`, on purpose: the
deployment venv is what the robot drives on and swapping its torch is not a
change to make on a drive day. Use the GPU venv for `expert_gate.py`,
`play_v2.py` and any sim work; keep `run_tank.sh` on `tank_venv`.

**Two traps hit on the way, both logged so they are not re-hit:**

1. `python3 -m venv` fails here: `ensurepip` is not installed and adding it
   needs `sudo apt install python3.10-venv`. No-root workaround that works:
   `python3 -m venv --without-pip`, then drive installs with the deployment
   venv's pip pointed at the new interpreter,
   `/mnt/ssd/tank_venv/bin/python -m pip --python /mnt/ssd/tank_venv_gpu/bin/python install ...`.
2. **Do NOT add pypi.org as an extra index when installing torch.** pip takes
   the highest version across all indexes, and pypi now ships aarch64 CUDA
   wheels, so it chose `torch 2.13.0+cu130` over the JetPack builds. That
   wheel imports fine and then reports `cuda: False` with "NVIDIA driver too
   old (found 12060)" - the Orin driver is CUDA 12.6 and cannot run a CUDA
   13 build. The jp6/cu126 index offers exactly 2.11.0, 2.10.0, 2.9.1 and
   2.8.0; install the pin from that index ONLY with `--no-deps`, then fetch
   the pure-Python deps (filelock, sympy, networkx, jinja2,
   typing_extensions, fsspec, numpy) from pypi in a second step.
3. **The JetPack torch wheel links `libcudss.so.0` and does not declare it**,
   so `--no-deps` leaves `import torch` failing with that name. The index has
   `nvidia-cudss-cu12 0.8.0.10`. But that package's RPATH is
   `$ORIGIN:$ORIGIN/../../cublas/lib` and it NEEDs `libcublas.so.12`, so
   installing it drags in pip's `nvidia-cublas-cu12 12.9` and torch then
   LOADS cuBLAS 12.9 instead of the system 12.6 - `cudaMalloc` of 2 GB
   works, elementwise ops work, and every matmul dies with
   `CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate`. The tell was
   `CUBLAS_LOGINFO_DBG=1 CUBLAS_LOGDEST_DBG=stderr`, which printed
   `cuBLAS (v12.9.2)` while `ldd` swore torch linked 12.6.1.4 - both were in
   the process and the 12.9 symbols won. **Fix:** uninstall
   `nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 cuda-toolkit` from the venv and
   expose ONLY cuDSS through a directory holding a single symlink,
   `/mnt/ssd/tank_venv_gpu/cudss_only/libcudss.so.0`, on `LD_LIBRARY_PATH`.
   Every other CUDA library then resolves to the system's 12.6 copy.

**The working recipe is wrapped in `gpu_python.sh`** so the `LD_LIBRARY_PATH`
requirement cannot be forgotten:

```
./gpu_python.sh expert_gate.py --num_envs 64 --episodes 64
./gpu_python.sh play_v2.py --checkpoint checkpoints/2026-08-21_05-54-06/model_1300.pt --level 3
```

4. **`pip install rsl-rl-lib` would silently REPLACE the CUDA torch.**
   `rsl-rl-lib 3.0.1` declares `torchvision>=0.5.0`; pypi has no torchvision
   for an aarch64 CUDA-12.6 torch, so the resolver picks torchvision 0.28,
   which pins torch 2.13.0 (CUDA 13), and a `--dry-run` showed it would
   install `torch-2.13.0` plus the entire cu13 library set over the working
   2.11.0. Caught by `pip install --dry-run` before it ran. Install the
   training deps with `--no-deps` (`rsl-rl-lib==3.0.1`, `tensordict==0.12.*`
   which is the pairing for torch 2.11) and fetch their pure-Python deps
   (tensorboard, GitPython, cloudpickle, packaging, orjson, pyvers)
   separately. **Always `--dry-run` first in this venv**; pip's resolver will
   take any excuse to "upgrade" torch off the JetPack build.

Verified: `torch 2.11.0`, built against CUDA 12.6, `cuda: True`, device
`Orin`, 1024x1024 matmul correct, 2 GB device allocation succeeds. The
`NvMapMemAllocInternalTagged: error 12` lines printed at CUDA init are benign
(a pinned-memory probe that falls back) and are filtered by the wrapper's
callers where they would clutter a table.

Expectation, stated before measuring: at 64 envs the sim is kernel-launch
bound, not FLOP bound, so the Orin's 1024-core GPU may not beat its 6 CPU
cores by much. The GPU earns its keep at 4096 envs, which is the training
size.

**Measured, expert gate level 0, 64 envs x 64 episodes, same seed:**

```
                 success  ratio  goals   secs
  CPU (tank_venv)  100.0%  0.871   3.34    325
  GPU (Orin)       100.0%  0.878   3.47    305     6% faster, i.e. not faster
```

During the GPU run the worker thread sat at 94% of one CPU core while GR3D
swung 16-89%: the CPU issuing kernel launches is the bottleneck, and the GPU
is waiting on it. **At 64 envs, run the gate wherever is convenient; the
device does not matter.**

**Throughput of the bare `TankTask.step()` vs batch size**, built and stepped
exactly as `expert_gate.run_level` does, level 2, 30 timed steps. Measured
WHILE the GPU gate was running, so both columns are contended and the
absolute numbers are pessimistic; the ratios are what matter:

```
                   64 envs            512 envs
  CPU               75 env-steps/s     229 env-steps/s
  GPU (Orin)       187 env-steps/s     890 env-steps/s
  GPU / CPU         2.5x               3.9x
  GPU 512 / GPU 64                     4.8x per env-step
```

Two conclusions:

- The GPU gate was only 6% faster than the CPU gate at 64 envs while the
  bare step is 2.5x faster there, so the gate's time is NOT in the sim: it is
  in the scripted driver's per-step CPU work around it. A bigger batch does
  not shrink that, which is why the gate saw no gain.
- The GPU's advantage grows with batch (4.8x more env-steps per second at
  512 than at 64), so for anything that is sim-bound - `play_v2.py`, the
  64-env sanity run, any future training on this box - use the GPU venv and
  the largest batch memory allows. For the GATE, if more statistical power is
  wanted, raise `--num_envs` and `--episodes` together (e.g. 256/256) rather
  than expecting the same 64 episodes to finish sooner.

---

## 16. THE COAST WAS THE ESTIMATOR, NOT THE TANK (2026-08-22)

Section 15.9 raised `FALL_TAU_S` 0.195 -> 0.4556 on the finding that "the
chassis coasts 0.164 m while the sim coasts 0.060 m: the tank SKIDS 2.1x".
**That was wrong, and the retrain was nearly launched on it.** Pranav
questioned it on physical grounds - the 2026-08-21 drives were on CARPET, and
a tracked vehicle does not slide on carpet - and he was right.

### 16.1 What 0.164 m actually was

`measure_coast_3way.py` (new) watches ONE stop with three instruments -
encoders, FAST-LIO, and a TAPE MEASURE - and the tape is the referee. Six
runs, 2026-08-22. With FAST-LIO healthy:

```
   pose reads SHORT during the drive    7.2 / 7.8 / 7.8 cm
   pose reads LONG  during the coast    6.7 / 5.8 / 4.8 cm
   pose error over the whole run                  -1.8 cm
```

**FAST-LIO lags while the tank accelerates and unwinds that lag after it
stops.** Its total for a run is nearly right; the SPLIT between "driving" and
"coasting" is wrong, and a coast measurement lands entirely on the wrong side
of it. Phase B was measuring the estimator relaxing.

The 2026-08-21 defence was that 0.164 could not be pose noise because a
parked tank reads 12 mm over 236 s. That is true and it answers the wrong
question: it measures STATIC jitter, while this error is a TRANSIENT at the
jerk. Same shape as 12.2 and 15.8.

> **A noise figure only bounds the error under the conditions it was
> measured in. Quiet when parked says nothing about honest under a jerk.**

### 16.2 What the tape says, on two surfaces

Both columns are wheel-rolled distance, so encoder scale cancels and only the
surface differs. Carpet is 2 clean stops recovered from the 2026-08-21 drive
logs, normalised to the same speed:

```
   carpet, wheels                       6.8 cm
   wood,   wheels                       8.0 cm    (6 runs, spread 7.9-8.3)
   wood,   chassis by tape          8.4-11.1 cm
   the sim, before this                16.4 cm
```

**Wood coasts only 17% further than carpet.** The two surfaces are close, not
a gulf, so the wood measurement is a fair proxy.

The wood chassis figure is a RANGE because a tape cannot separate a few per
cent of ENCODER SCALE error from a few cm of per-stop SKID: a scale error
grows with distance driven, a skid does not, and over 40-100 cm runs with
+-1 cm of tape noise the two models sit 2.6 cm apart. Combined 6-run fit:
scale 1.015 +/- 0.015, chassis coast **10.2 +/- 1.1 cm**.

**A trap worth recording:** the first version fitted each session separately
and got 8.4 cm and 11.4 cm from the same rig. Not the tank being
inconsistent - the fit extrapolates from runs at 35-90 cm back to zero, so a
4.6% slope wobble swings the intercept 3 cm. Do not read an intercept off a
short lever arm and call it a measurement.

### 16.3 Applied, and why the ambiguity does not matter

Rescaled to `MAX_BODY_SPEED_MS`, the four measurements span **7.1 to 11.7 cm**.

```
FALL_TAU_S        0.4556 -> 0.2609     midpoint of that span
STOPPING_DISTANCE_M 0.164 -> 0.0939
```

`RAND_TAU_SCALE` (0.7, 1.4) about the new centre spans **6.6 to 13.2 cm**,
which CONTAINS every measurement on both surfaces under both models. So the
unresolved scale-vs-skid question is **smaller than the domain randomisation
already applied** and cannot change what the policy learns. That is why it
did not get more bench time. Carpet, wood, wheels and the two tape readings
are all recorded as named constants beside `FALL_TAU_S`.

All suites green after the change: 8/8 repo, all 5 `sim/tests`,
`verify_fixlists.py` 64/64.

**The expert gate and the 64-env sanity run must be re-run before training** -
15.9's green gates were measured on the 0.4556 coast.

### 16.4 The motor board drops and truncates I2C writes

Found while getting the above. Bus to itself, battery 11.35-11.36 V:

| what happened | how it showed |
|---|---|
| zero-speed write lost | tank drove at full speed through the whole 2.5 s coast window |
| drive write lost | tank never started |
| drive write TRUNCATED to its first byte | only channel 0 (RIGHT track) ran; the tank pivoted ~170 deg |

`smbus2` raised nothing - the board ACKed and did not apply. Three failures
in six attempts.

**Why this never bit before:** the control node rewrites its command every
20 ms, so a lost write self-heals before anyone notices. Single-shot bench
scripts are fully exposed.

> **OPEN, AND IT IS A SAFETY ITEM: `MotorBridge.stop()` and the node's
> `finally: self.act.stop()` are single-shot writes on a board that
> demonstrably drops them.** The board's speed controller holds its last
> command forever - no timeout, no deadman - so a dropped stop write at
> shutdown leaves the tank driving with every piece of software that could
> correct it already exited. Harden `stop()` (repeat, then verify from the
> encoders that the wheels are decaying) before the next armed drive.

`measure_coast_3way.py` shows the pattern: every speed write repeated 3x
4 ms apart, obeyed-ness verified PER TRACK from the encoders. A mean test is
not enough - a truncated zero write leaves one track running and the mean
sits at exactly half of v0, which scored as a 49 cm "coast" until the
per-track check caught it.

**IT IS NOT THE BATTERY - THAT GUESS WAS TESTED AND FAILED.** The obvious
reading was a supply sagging under load, since the clean 2026-08-21 session
ran at 11.58 V and the failures clustered at 11.35. Then on 2026-08-22
`motor_symmetry_test.py` died with `OSError 121` (the board not acknowledging
at all) at **11.31 V**, and on an immediate retry ran perfectly at **11.30 V**.
Lower voltage, clean run. Voltage does not separate the cases.

**The evidence fits an INTERMITTENT CONNECTION on the I2C harness**, and the
truncated write is the tell:

| symptom | what it implies |
|---|---|
| whole block write silently ignored | the transfer was lost |
| **only the FIRST BYTE of a 4-byte block applied** | contact lost PARTWAY THROUGH a transfer |
| total NAK, then fine on retry | contact absent, then present |

A sagging supply tends to fail a transaction outright or corrupt it broadly.
Losing SDA or SCL mid-block is what applies byte one and drops the rest. That
is mechanical, and it is consistent with the other loose thing on this robot
(the LiDAR mount, 12.2) and with the board having been seen to shut down with
the tank still running.

**Before the next armed drive: reseat and mechanically secure the four IIC
wires** (SCL, SDA, GND, and confirm the shared ground), then wiggle-test them
with `i2cdetect -y -r 7` in a loop. `i2c_continuity.py` and `wiretest.py` were
written for exactly this during the 2026-08-17 bring-up.

### 16.5 Two things that will trip a bench session

- **The tank cannot be pushed by hand with the board powered.** A
  closed-loop speed controller commanded to zero does not coast, it actively
  holds. `measure_encoder_scale.py` sets motor type 0 ("no motor") to release
  it and restores type 3 on exit.
- **Do NOT lift the tank and roll the tracks by hand to calibrate distance.**
  That measures the belt's own perimeter travel, not what the track does
  against the floor, and the difference between those two is exactly the
  quantity in question.

### 16.6 New files

- `measure_coast_3way.py` - the three-instrument coast test
- `measure_encoder_scale.py` - hand-push scale test, motors released
- `COAST_HANDOFF.md` - the bench procedure, both failed attempts and why,
  the decision table, and a multi-stop fallback that needs no pushing

### 16.7 The carpet yaw gain is FINE - a fourth log inference killed by measurement

Suspected 2026-08-22 from the three 2026-08-21 carpet drive logs: over every
1 s window in which the policy believed it had turned more than 10 deg, the
pose reported only 0.33 / 0.45 / 0.58 of that, correlation 0.52 to 0.70. The
worry was that the real carpet yaw gain sat outside `RAND_YAW_GAIN`
(0.8, 1.25), which would have made a 30 h Colab run train on the wrong
distribution - and `control_node_v3` MODELS `w` as `YAW_GAIN x (wr - wl)`
rather than measuring it, so the policy could not have noticed.

`characterize.py --floor-only`, ON CARPET, settles it:

```
     YAW GAIN HERE: 0.2625     sim trains on 0.2583 x U(0.8, 1.25)
     measured / sim = 1.02     -> INSIDE the range, change nothing
```

**The hypothesis was wrong.** This is the FOURTH time a log inference has been
killed by a controlled measurement (15.9 killed three), and it is the same
shape every time: the aggregate signal in a drive log was real, but a drive
log cannot isolate a variable, and reading a mechanism out of one is guessing
with numbers attached.

> **A drive log tells you SOMETHING is wrong. It does not tell you WHAT.
> Only a bench measurement that moves one variable can do that. Budget the
> ten minutes.**

Two more results from the same sweep:

- **The board tracks commanded wheel speed to 1.0% on carpet**, diff 3 to 20,
  re-confirming 11.2 on the deployment surface.
- **15.9's "yaw gain sags 27% at low differential" is resolved, and it was
  misdiagnosed.** From diff 3 up the gain is flat at 0.2647 +/- 0.0066. Only
  diff 2 sags (0.187) - and there the WHEELS reached just 28% of the
  commanded speed, so it is a MOTOR DEADBAND, not a skid-steer knee. 15.9
  looked for a curve in the yaw response; the curve is in the drivetrain.
  The policy does live near there: W_MAX 2.0 rad/s needs diff 18, so small
  heading corrections sit at diff 2 to 4. Not modelled in the sim; recorded,
  not blocking.

**B2 independently confirms the 16.1 lag correction on a surface it was not
derived from.** Its pose coast on carpet reads 0.132 m; subtract the 5.8 cm
lag unwind measured on WOOD and the implied true coast is 7.4 cm, against
6.8 cm from the carpet drive logs measured a different way.

### 16.8 BOTH GATES GREEN ON THE CORRECTED DYNAMICS - the retrain is cleared

Re-run 2026-08-22 after the `FALL_TAU_S` change, on the Mac (see 16.9):

- **Expert gate PASSED.** Path ratio 0.861 to 0.905 at every level, so the
  waypoint stream is sound on the new dynamics; levels 0 and 1 at 100% and
  98.4%. Levels 5 and 6 came in about 7 points below the previous table
  (29.7 / 30.8 against 37.9 / 37.3) - about 1.3 sigma at 64 episodes, an
  independent draw on a different machine, and NOT monotonic in the coast
  constant (16.4 cm scored higher than both 6 and 9.4), so noise. Worth a
  glance if the trained policy underperforms at 5-6.
- **64-env sanity run PASSED**, 200 iterations in 5 min 49 s. Every 13.8
  criterion holds, and the predicted diagnostic came true: **`progress` goes
  positive at iteration 2**, where the 16.4 cm coast held it negative for 40
  iterations while a random policy learned to brake. `arrival` nonzero from
  iteration 10 rather than 50; `action_oob` decays -0.63 to -0.03 in 20
  iterations rather than 40; noise std 0.25 on a 0.15 floor; no NaN; not
  parked. That is confirmation of the coast finding from a completely
  different measurement than the tape.

### 16.9 The Mac is the fastest sim machine, and MPS is a trap

Bare `TankTask.step()`, level 2, after warmup:

```
                      64 envs      512 envs
  Mac M1 Max CPU      1080 e/s      1617 e/s
  Mac MPS              319 e/s      2034 e/s
  Orin CPU (15.10)      75 e/s       229 e/s
  Orin GPU (15.10)     187 e/s       890 e/s
```

**Use `--device cpu` on the Mac.** At 64 envs MPS is 3.4x SLOWER than the CPU
- the batch is too small to cover kernel launch overhead, the same reason the
Orin's GPU barely beat its own CPU on the gate - and it pays ~13 s of one-time
kernel compilation. MPS only leads at 512 envs, by 1.26x. The Mac CPU is 5.8x
faster than the Orin GPU at gate size: expert gate 8 min against 49, sanity
run 5:49 against 38. `gpu_python.sh` is Jetson-only by design; on the Mac just
run `python3 <script> --device cpu`.

### 16.10 Two NumPy 2 traps around tensorboard

Both bite on any machine with NumPy 2, and one of them would have killed a
Colab run late.

- **Writing:** rsl_rl opens a `SummaryWriter`; torch's writer probes for
  tensorflow only to see whether `tf.io.gfile` has a `join()`, a GCS helper
  never used when logging locally. A tensorflow built against NumPy 1.x
  raises `AttributeError`, which tensorboard's own no-tf fallback does not
  catch. It dies inside `runner.learn()` - AFTER every environment is built,
  so at 4096 envs it burns the whole startup first. `train_v2.py` now does
  `sys.modules.setdefault("tensorflow", None)` before importing torch.
  **Colab ships tensorflow preinstalled and its numpy pin drifts**, so this
  was a live hazard for the real run, not a local quirk.
- **Reading:** tensorboard's `EventAccumulator` imports a compat stub using
  `np.string_`, also removed in NumPy 2, so the READER fails even when the
  writer works. **`read_events.py`** (new) parses the TFRecord stream and the
  Event protobuf directly - no tensorboard import - and produced the sanity
  table above. 15.1 had to establish a checkpoint's provenance by counting
  reward tags in an event file; that should not have to be improvised again.

      python3 read_events.py logs/tank_v2/<timestamp> --list
      python3 read_events.py logs/tank_v2/<timestamp> --every 20

### 16.11 What is still open, triaged 2026-08-22

**CLOSED this session:**

- `MotorBridge.stop()` is now REPEAT-AND-CONFIRM (16.12).
- Two long-standing "open items" above are SUPERSEDED, not open: the
  `tank_obstacle_env.py` BLOCK 1 physics and the room tape measurement. Both
  belong to the Isaac stack 11.7 retired. They are struck through in place.
  Neither should ever be worked on.
- 15.9's low-differential yaw-gain question: resolved, and misdiagnosed
  (16.7).

**DECIDED, so do not reopen without meaning to:**

- `ARRIVAL_FACE_OFFSET_RAD = 0.0` - the FRONT faces the goal. Confirmed by
  Pranav 2026-08-22. Changing it after training means retraining.
- The retrain is FROM SCRATCH, not resumed from `model_1300`, so the policy
  does not carry habits learned against the 6 cm coast.

**STILL OPEN, in the order they are worth doing:**

1. **THE BENCH LADDER HAS NEVER BEEN WALKED ON THE v3 FAN** (15.5). The
   largest untested gap in the stack: no sign check has been done since the
   sensor geometry changed. Tracks in air, spin CCW -> `w > 0`; hand in front
   shrinks **ray 24**, NOT ray 0 (ray 0 is the right flank at -73.5 deg).
   Anyone working from older notes reads the wrong ray and concludes the
   sensor is broken.
2. **The loop stalls on replans** (15.8). Median step 19.7 ms, but 9.3% of
   steps exceed 40 ms, p95 112 ms, max 262 ms, and the long ones are
   replans. The policy trains at a fixed 12.5 Hz decision rate and a 262 ms
   step is three decisions missed while the tank keeps rolling - about 8 cm
   at V_MAX. The fix is to move planning off the control thread, or cap the
   work per replan.
3. **Stall detection on the ROBOT** - the small remaining half of 11.8.
   **11.8's "A\* waypoint layer" is BUILT and section 13 superseded that
   entry; do not go and write an A\*.** `wavefront.py` is a wavefront on
   purpose (its own docstring argues the case): A\* gives one path from one
   start, a wavefront gives the geodesic distance from EVERY cell, which is
   what the reward needs and what parallelises across 4096 environments.
   It is Dijkstra on an 8-connected grid, so the route is the same one A\*
   would find. The 550-step trap is fixed at its actual cause - Euclidean
   distance made driving around a wall score as NEGATIVE progress, and the
   geodesic does not. Expert gate path ratio 0.86-0.91 at every level.

   What is missing is only the ESCAPE half, and only on the robot. The sim
   already treats getting unstuck as a manoeuvre (`tank_task.py`: back off,
   turn, go around, `CONTACT_LIMIT_STEPS`, staying wedged costs -75).
   `control_node_v3.py` has NO stuck handling - no `stuck`, `escape` or
   `recover` anywhere in it. It computes `plan.geodesic_m`, logs it every
   step and ships it to the console, but **nothing watches whether it is
   falling**, so the one signal the wavefront was built to provide is
   measured and then ignored. Watch it; if it has not dropped in N seconds
   while the tank is commanded to move, declare a stall and reverse a fixed
   distance or hand over to EXPLORE. About an hour, no GPU.
4. **THE OSCILLATION IS UNDIAGNOSED.** Four candidate causes have now been
   measured and eliminated: weak track (bench), yaw gain 2x (15.9), coast 2x
   (16.1), surface yaw gain (16.7). Nothing measured connects the retrain to
   that drive, so do not expect it to be fixed by training. The next lead is
   16.4 - the board drops writes, and it can apparently lose power with the
   motors still latched.
5. The scale-vs-skid ambiguity in the wood coast, unresolved BY DECISION -
   it is smaller than `RAND_TAU_SCALE` (16.3). The push test brackets it at
   1.000 <= scale <= 1.069, containing the coast fit's 1.015 +/- 0.015.

### 16.12 stop() IS NOW REPEAT-AND-CONFIRM, and the board can outlive it

Pranav, 2026-08-22: **"i had instances where the board shuts down and the tank
would still keep running."** That is worse than the dropped-write case and it
bounds what software can promise.

`MotorBridge.stop()` now writes `STOP_WRITES` times back to back to beat a
dropped or truncated block, then polls the encoders until both wheels are
under `STOP_CONFIRM_RADPS`, re-asserting the stop on every poll, and returns
True/False. `control_node_v3` prints a banner telling the operator to CUT
POWER if it comes back False, and logs a `stop_unconfirmed` event. It never
raises - it runs in shutdown paths, where a stop that throws is worse than one
that fails - and never blocks past its deadline.

**A bug in the first version, caught only by the test:** it polled 5 x 20 ms
= 100 ms. A real coast from 8.18 rad/s at fall tau 0.195 s takes
`0.195 * ln(8.18/0.5) = 0.55 s` to reach the threshold, so it would have
reported failure on a board that obeyed perfectly - screaming CUT POWER on
every clean shutdown, which trains the operator to ignore it. The deadline is
now 1.5 s, nearly 3x the real coast, and the test asserts BOTH directions:
that an obedient board is confirmed despite the coast, and that a board which
never obeys returns False without hanging.

> **A safety check that false-alarms is worse than no check, because people
> learn to ignore it. Whenever a check has a deadline, test that it passes on
> the honest case as well as failing on the dishonest one.**

**WHAT THIS CANNOT FIX.** If the board loses power or hangs, no I2C write
reaches it and the motor driver can stay latched at its last command. Software
has no authority there. The tank needs a **hardware kill** - an inline switch
or relay on the motor supply, reachable without chasing it. Until that exists,
`stop()` returning False is a request for a human to pull power, and the drive
should be treated as needing one.

### 16.12b BENCH LADDER STEP 1 PASSED, 2026-08-22

`motor_symmetry_test.py`, tracks in the air, 11.30 V: both tracks track
command to **0.98-1.02 in both directions at 2, 4 and 6 rad/s**, largest
left/right mismatch **0.02 rad/s (1%)**. The drivetrain is not a suspect in
anything. Re-confirms 11.2 for the third time.

Note the script's closing line still says "the next suspect is the policy and
how it was trained". That text predates the elimination of four separate
oscillation hypotheses (16.7, 16.11) and should not be read as a live
diagnosis.

Steps 2 to 5 of the section 8 ladder are still unwalked, and step 2 - the
sensing dry run - is the one that matters: nothing in the sensing chain has
been checked against the physical robot since the fan went from 32 rays to
63. **Dead ahead is ray 24, not ray 0.**

### 16.12c THE TRUNCATED WRITE HAS A DIRECTION, AND IT EXPLAINS THE DRIVE

Pranav, 2026-08-22, after running the current policy: *"the right track always
starts first and left is either slow or barely moving at all."*

`set_speed` is ONE 4-byte block to register 0x33, ordered by the channel map.
`tank_hw_config.json` has **right = ch0, left = ch1**, so the block is
**`[right, left, 0, 0]`** and **byte 0 is the RIGHT track**. A write that loses
contact partway through applies byte 0 and drops the rest: the right track
gets its command, the left holds whatever it had - zero, at the start of a
drive. Once rolling, the 50 Hz loop rewrites, so the left gets intermittent
commands and looks SLOW rather than dead.

That is exactly the reported symptom, and exactly the failure measured earlier
the same day (16.4), where a truncated write pivoted the tank ~170 deg about
its stationary left track.

**THIS IS THE FIRST CANDIDATE THAT FITS THE 2026-08-21 OSCILLATION.** Four
causes had been measured and eliminated (weak track, yaw gain 2x, coast 2x,
surface yaw gain - 16.11). A random fraction of writes truncating makes the
tank veer RIGHT whenever the left track misses its command; the policy
corrects; the next truncation veers it again. That is the wandering-and-
overcorrecting in those logs.

It also explains why every steady-state bench measurement came back clean.
`motor_symmetry_test.py` passed at 0.98-1.02 both directions because during
that test the writes happened to land. **The fault is intermittent and only
appears under a continuous command stream** - which is why a bench test could
never find it and a drive log could never isolate it.

And it explains the asymmetry nobody could pin down: there is a STRUCTURAL
reason for right to be favoured over left. It is not a weak motor, it is byte
ordering.

**Fixed in software, but the real repair is mechanical.** The board echoes the
applied command back from 0x33, so `MotorBridge.set_wheel_speeds` now writes,
reads back, and retries until both bytes read correct (`WRITE_ATTEMPTS` 4).
Cost is about 1% of the 20 ms control period at 400 kHz. Bounded, so a dead
bus degrades to write-and-carry-on rather than stalling the loop; a board that
cannot echo 0x33 is detected once and never polled again. Counters
(`write_retries`, `write_truncated`, `write_failures`, `write_errors`) are
logged every step as `i2c` in the drive log, so a run can be read for how
often the harness actually glitched instead of inferring it from motion.

`tests/test_motor_bridge.py` group 14 pins all of it, including that byte 0 is
the right track, against boards that truncate, drop, permanently fail, and
cannot echo.

> **Note both wheels were ALWAYS commanded together - it is a single I2C
> transaction and there is no per-wheel ordering to fix. What was missing was
> any check that the transaction LANDED. "Send it to both at once" was already
> true; "make sure both got it" was not.**

**STILL DO THE MECHANICAL REPAIR.** Retrying compensates for a harness that
glitches; it does not fix one. Reseat and secure the four IIC wires and
wiggle-test with `i2cdetect -y -r 7` in a loop before the next armed drive.

### 16.13 A FAILED EXPERIMENT: waiving the reverse penalties during an escape

Tried and REVERTED 2026-08-22. Recorded so nobody retries it, and because the
way it failed is more useful than the change would have been.

**The idea.** Pranav: *"moving away from the goal should not be that
discouraged. i need the tank to learn how to get out of situations apart from
being boxed in."* The proposal was to zero `reverse` and `reverse_blind`
while in contact and for 150 body steps (3.0 s, one full 30 cm extraction at
V_MIN) afterwards - the window being the point, since contact breaks after the
first centimetre of backing off and a bare contact gate would restore the
penalty 1 cm into a 30 cm extraction.

Implemented, unit-verified (gate zero while touching and through the window,
full weight outside it, forward motion unaffected in every state), all five
sim suites green. Then the 64-env gate:

```
iter          mean_level         arrival           progress
           before   after    before   after    before   after
   0        0.000   0.000    0.0000  0.0000   -0.0046 -0.0046   identical
  20        0.007   0.007    0.0000  0.0000    0.0004  0.0039   identical
  80        0.385   0.031    0.0309  0.0000    0.0741  0.0554
 180        2.579   0.094    0.0206  0.0000    0.0563  0.0264
```

`arrival` fired on **145 of 200 iterations before and 16 after**; `mean_level`
reached 2.58 and now reaches 0.09. Same seed - the runs are identical at
iterations 0 and 20 and diverge from about 40. **The policy stopped reaching
goals.** It was not crashing: `bump_rate` and `collision` stayed near zero. It
drove around and never arrived.

**WHY, and this is the transferable part.** The reverse penalties were priced
as an extraction tax and evaluated only in that role. They are also **the main
thing keeping the policy pointed forward.** `boot_forward` decays to zero over
training (see W_BOOT_FORWARD), and after it does, the reverse penalty is most
of what makes forward the default direction. Opening a state the policy can
enter at will - touch anything, collect 3 s of free reverse - removed a
load-bearing part of that pressure.

> **A reward term does not have one job. Before weakening one, measure what it
> does on the 99% of steps that are NOT the case you are thinking about.**

That is CLAUDE.md 12.3 arriving from the opposite direction: 12.3 is about
terms that read -0.0000 and are doing nothing, this is about a term that looks
like a nuisance tax and is quietly holding the policy together. Both are the
same instruction - measure the contribution, do not reason about it.

**The premise was also weaker than it was presented.** The measured cost of a
30 cm extraction was -7.13 (cold start, unswept rear) against -27 for staying
wedged for 10 s. That is already a **4:1 preference for escaping**, which is a
working incentive, not a policy being taught to sit still. It was described as
"only 4:1" and treated as a defect.

**If the concern is real, measure it rather than reweighting.** Train the full
run, then log `reverse` / `reverse_blind` mass and wedge-escape events over a
real rollout. 14.3 already names `reverse_blind` as the first term to look at
"if the trained policy refuses to reverse out of a wedge" - and then the
tuning would be against a measurement.

**Do NOT make `progress` asymmetric instead.** It is the obvious alternative
expression of the same idea and it is a farming exploit: +10/m out and -5/m
back nets +5 per out-and-back cycle, repeatable forever without ever reaching
a goal. Symmetric progress telescopes to net displacement and cannot be
farmed. Note also that geodesic progress already PAYS about +3.0 for a 30 cm
exit from a dead end, because the path out is the shortest path to the goal -
retreat in the Euclidean sense is already approach in the geodesic one.

---

## 17. THE 2026-08-23 DRIVING SESSION - the loop was the fault, not the reward

Pranav drove `model_1999` and reported: obstacle avoidance and the map are
good and need no changes; the DRIVING is unchanged. The tank moves a few
inches and then rotates, a lot. A goal 1 to 2 ft straight ahead works
perfectly. Put an obstacle in front of it, or ask for a 180, and it
overshoots, goes the wrong way, and never recovers. "It thinks its turning a
certain amount but it ends up being more than it has to." And: the tank drawn
on the web page lags behind where the real tank is pointing.

He asked for a reward change and a policy-output change. **The reward was not
the main fault and the output parameterisation was not the fault at all.**
Both were investigated and the reward defect that IS real has been fixed; the
output question is answered in 17.8 and the answer is "do not change it, and
here is the arithmetic".

Everything below is measured, from the code and from the 17 drive logs in
`logs/`, not inferred.

### 17.0 THE SHORT VERSION

The tank overshoots because it is flying on a **fiction plus a delay**.
Four suspects were measured; **three survived and one shrank to a minor
effect once it was measured at the chassis (17.1)**:

| | what the sim gave the policy | what the robot gives it |
|---|---|---|
| `obs[14]`, its own yaw rate | the TRUE instantaneous value | a model of its own COMMAND |
| pose / goal bearing | the TRUE instantaneous value | FAST-LIO, ~300 ms late |
| fine steering | perfectly linear | 1 count short, 84% (see 17.1) |
| one policy decision | exactly 80 ms | 80 ms median, 160-450 ms tail |

Measured across the drive logs, on steps commanding more than 1.0 rad/s:

```
   commanded    what the policy is TOLD    what the chassis DID
     1.46             1.32                       0.25
     1.52             1.41                       0.51
     1.63             1.46                       0.52
     1.41             1.36                       1.05
```

and the told-value LEADS the chassis by **263 to 386 ms**. So the policy
believes it is turning 1.3 to 1.5 rad/s while the tank turns at a quarter to
two thirds of that, and believes it a third of a second early, while the only
channel carrying reality - the pose - arrives 150 ms late. That is roughly
**450 ms of phase error around a heading loop**, and a heading loop closed on
450 ms of phase with no real rate feedback does exactly one thing.

The consequences, measured:

```
  overshoot at a command reversal    median 25-50 deg, p90 85-165, worst 214
  goal bearing between zero crossings  median PEAK 145-180 deg
  rotation per metre of path          131 to 494 deg
  net displacement per drive          0.19 to 1.07 m after 35-212 s
```

That last row is Pranav's description in numbers: **the tank rotates in place
and translates as a by-product.**

And it explains the thing that looked like a contradiction. A goal 1 to 2 ft
straight ahead needs almost no yaw, so none of the four defects bite and it
drives perfectly. A 180, or an obstacle, needs large yaw, and every one of
them scales with yaw rate. It cannot recover because the faster it turns the
worse its own estimate of the turn gets.

### 17.1 THE MOTOR DEADBAND - REAL, BUT FAR SMALLER THAN THIS SECTION FIRST CLAIMED

**This section was wrong when first written, and the bench corrected it the
same evening. The wrong version is described at the end because the reason it
was wrong is the useful part.**

`measure_steering_response.py` phase C, 2026-08-23, on the floor: command a
known pivot, read the angle off the floor with a protractor, and read the
encoders as cumulative counts either side of the window.

```
   counts  expected  tape  enc   tape/exp  enc/exp
      1       95      70    80      74%      84%
      2       95     105    93     110%      98%
      3       89      90    92     101%     103%
      5       95      80    94      84%      99%
      9       86      83    86      97%     100%

   tape     mean 0.93  sd 0.13    a hand protractor on a pivoting tank
   encoder  mean 0.97  sd 0.07    2x tighter, and agrees on the mean to 5%
```

**Two counts and up deliver 98 to 103 percent. One count delivers 84.** The
deadband is real, it is ONE COUNT wide, and it is 84% deep.

`EXPECTED` is against the QUANTISED command, not the raw one. The board takes
an integer count, so at these rates rounding alone moves the answer by up to
6% - which is most of the effect being measured. Scoring against the raw
nominal makes an obedient tank look like it under-delivers at some rates and
over-delivers at others, and that is exactly what the first pass of this
analysis did.

**WHAT THIS SECTION SAID BEFORE, AND WHY IT WAS WRONG.** It modelled a 28%
deadband across one and two counts, on the strength of a single row of
`characterize.py` phase B1 in `tank_spec.json`, and concluded that "the bottom
16% of the steering range is dead or badly attenuated". That is not true. The
attenuated band is 11% of W_MAX, it is one count wide, and even there the tank
delivers 84%.

The old row loses on its own table, not merely on being older:

```
   diff  rotation_deg  eff_track_width_m   vs the other rows
      2       4.3          0.2326               +40%
      3      44.3          0.1593                -4%
      4      50.0          0.1654                -1%
     ...     ...           ...                  within 4%
```

The diff-2 row - the ONLY source of the 28% - derives an effective track
width 40% off every other row in the same table, from a rotation of 4.3
degrees. Today's rotations were 70 to 105 degrees, five trials, two
instruments agreeing to 5%. A 4.3 degree rotation is at the edge of what that
method resolves, and the track-width outlier is the table saying so.

> **The rule: when two measurements disagree, look for the one whose own
> internal consistency check fails. It is usually there, and it is more
> decisive than which one is newer.**

**WHERE IT STILL BITES.** Stiction is a per-motor effect on that motor's own
speed and it was measured in a pivot, so it is modelled on ABSOLUTE wheel
speed. Above about 0.10 m/s both tracks are well clear of one count and fine
steering executes normally; the shortfall is a pivot and near-standstill
effect. At 84% it is a minor one.

Applied: `TankDynamics._stiction()`, floor at one count (0.2046 rad/s), knee
at two (0.4091), delivering `STICTION_FRAC` 0.84. Randomised
`RAND_STICTION_FRAC` (0.55, 1.00) - one trial at one count, so wide - which
**contains the measurement, where the retired (0.15, 0.70) excluded it
entirely.** That is the part that mattered: a randomisation that excludes
reality trains the policy against a machine that does not exist.

**WHAT THIS COSTS THE DIAGNOSIS IN 17.0.** One of the four defects listed
there shrank to a minor effect. The other three are untouched by this
measurement and stand: obs 13/14 are still a fiction on the robot (17.3), the
pose is still late (17.2), and the runtime still stretched decisions (17.5).
The same run also **validated the fix for the largest of them** - encoders
over tape came out 1.05, so the encoders do represent the chassis on this
surface and `--vel-source encoder` is measuring the right thing.

### 17.2 THE POSE WAS NEVER LATE IN SIMULATION

`believed_pose()` returned the true pose plus a drift walk worth **0.63 deg
of yaw over a whole 3000-step episode**. Noisy, never late. The ray block has
carried a modelled age since the fan landed (`LATENCY_MS_RANGE`), so this was
the one obviously-delayed channel that had been done and the obviously-delayed
channel that had not.

On the robot, measured: FAST-LIO estimator lag ~218 ms (7.2-7.8 cm short at
0.345 m/s, `tank_coast_3way.json`), `/Odometry` publishing at a median 80 ms
with p90 100-168 and a maximum of 410, plus up to one loop period of sampling
quantisation. **Pose age at the policy: ~45 ms best, ~300 ms typical, ~800 ms
worst.** The yaw half has its own signature in the same file:
`yaw_swing_after_cut_deg` is 3.89 / 3.91 / 4.78 deg, the estimator still
catching up after the wheels stopped.

Why it matters in one line: **a heading estimate `tau` seconds old under-reads
a turn by `w * tau`**, so at W_MAX a 300 ms lag is 34 deg of rotation the
policy cannot see until it has already happened. It compounds, because the
faster it turns the more it under-reads.

**A SIMPLIFICATION THAT IS DELIBERATE, so it is not mistaken for a defect.**
The rays are still cast from the TRUE pose and then delivered late, which is
what the LiDAR physically does - it scanned from where the tank actually was.
The waypoints and the goal bearing come from the BELIEVED pose. On the robot
both are downstream of the same FAST-LIO estimate, so a registration error
would shift the map and the pose TOGETHER, and here they are independent
draws. The dominant effect - a heading loop closing on a late pose - is
modelled; the second-order coupling between map and pose error is not. Do not
"fix" it without a measurement showing it matters.

Applied: a ring of past true poses, delivered `pose_lag` body steps late,
drawn per episode from `POSE_LAG_STEPS_RANGE` (2, 20) = 40 to 400 ms. Yaw is
stored as sin/cos so the ring cannot have a wrap bug. `prime_pose_ring()` is
called on every reset, because **a teleport is not a lag** - without it a
fresh env spends its first `pose_lag` steps believing it is still in the
previous room, which would read as a catastrophic localisation failure the
robot never has.

### 17.3 THE HEADLINE: obs 13 and 14 are a fiction on the robot

`control_node_v3.BridgeActuator.wheel_speeds()` returns `self._est`, a
first-order lag applied to the last **commanded** wheel speeds. The encoder
read sits on the next line, labelled *"telemetry only, never fed forward"*.
Then `v = 0.5(wl+wr) * R` and `w = YAW_GAIN * (wr - wl)`.

Note `YAW_GAIN * TRACK_WIDTH_EFF_M / WHEEL_RADIUS_M = 0.986`. **The policy's
sense of its own rotation is a 0.986x echo of its own command, by
construction.** It cannot disagree with the command about anything: not a
slipping track, not a stalled one, not a wrong surface gain, not a dropped
write.

In the simulator the same two slots were the exact, instantaneous, noise-free
true body velocities - the only two channels in the whole 258-dim vector with
neither delay nor noise. **So the policy trained with perfect proprioception
and deploys with none.**

The 2026-08-19 decision that put the model there was correct about its
evidence and wrong about its conclusion. The encoders differenced over one
20 ms tick really are garbage: the board batches its registers, and during a
boot pivot that demonstrably delivered **96% of its commanded rotation**,
17.3% of individual ticks read BOTH tracks as stopped. Differenced over
**150 ms** instead, the same data tracks the chassis at **slope 0.79-1.01,
r >= 0.94, lag 110-214 ms**. They were not garbage, they were read too often.

The defence written into that docstring - that `RAND_YAW_GAIN` (0.8, 1.25)
covers the error - does not hold. Randomising the TRUE gain trains a policy to
cope with a gain it can still observe, because in sim `obs[14]` is the truth.
It does not train it to cope with an observation that lies. This is
CLAUDE.md 12.3 and 14.1 arriving together for the third time: **charged for,
or acting on, a quantity it cannot measure.**

Applied, on both sides:

- **Robot:** `MotorBridge.read_wheel_speeds_windowed()` and
  `--vel-source encoder` (now the default), with a fallback to the model
  whenever the window is not yet full or the read raises. The fallback is not
  politeness: a confident ZERO here is CLAUDE.md 11.3 defect 2, which railed
  both wheels because the policy believed the tank never moved.
  `vel_source_live` is logged every step as `vsrc`, so a drive log can say
  where its proprioception came from. **A log that cannot say that is how the
  model survived four months.**
- **Sim:** `believed_vel()` delivers `VEL_LAG_STEPS_RANGE` (5, 12) = 100 to
  240 ms late, scaled by `RAND_VEL_OBS_GAIN` (0.79, 1.01) - the measured
  encoder-versus-chassis slope. The REWARD still reads the true velocity;
  only the observation is late. `sim/tests/test_tank_task.py` group 14
  asserts exactly that split.

### 17.4 THE REWARD DEFECT THAT IS REAL

`action_rate` measured **0.14% of the reward mass** for the expert driver at
the end of the 2000-iteration run. That is the CLAUDE.md 12.3 signature: a
term that reads -0.0000 is not behaving, it is not measuring. It was the only
term in the whole set with any smoothness pressure in it, and `model_1999`
came out WORSE than `model_1300` on yaw sign changes, 3.11 to 4.55 per metre.

Added `W_YAW_RATE`, the `|dw/dt|` form CLAUDE.md 13.4 prescribes and has been
waiting for. Both previous attempts are on the record and they name the shape
this one had to take:

- the QUADRATIC form measured 1540x too small to decide anything, so this is
  **linear** in `|dw|`, which keeps a gradient where wobble actually lives
- the FLAT PER-FLIP cost made dithering 37% WORSE, so this prices the total
  variation of the yaw rate, a continuous quantity that reduces by degrees,
  never a threshold that can be gamed

And it is `|dw|`, **not `|w|`**. A penalty on the yaw rate itself makes
turning expensive, and 13.1 records what that cost: W_MAX was 0.6 precisely
because turning was priced as a nuisance, the tank could not curve into its
own arrival circle, and it orbited. A penalty on the CHANGE is free for a
steady turn of any size and bites only on shaking.

**The weight was measured, not chosen.** 64 envs over all 8 levels, 200
policy steps:

```
                     per policy step    share of |reward mass|
   expert driver         -0.00719              1.80%
   random policy         -0.01342              4.71%
```

Three things that table has to show, and does: it is **not inert** (13x
`action_rate`); it **discriminates** (2.6x heavier for a policy at 37.2 yaw
sign changes per metre than one at 4.03); and it **does not re-rank good
driving** (the expert's net reward is +0.177 with it and +0.175 without, and
`progress` still leads at 34%). A full 180 at W_MAX pays it twice, spin up and
spin down, about -0.29 against the +10 arrival it is on the way to.

If wobble survives the next run, **raise this before inventing a fourth
form**: -0.25 was measured at 2.96% expert / 7.61% random and left on the
table deliberately.

### 17.5 THE RUNTIME WAS WALL-CLOCK BLIND

`TankPolicyV3.step()` decimated by CALL COUNT and `tick()` applied
`CMD_EMA = 0.8` once per CALL. Both are correct only if the calls really are
20 ms apart. Measured, they are not: median 20 ms but p95 41-122 ms and max
233-363 ms across the drives. Consequences, neither of them subtle:

- **one decision held 160-450 ms instead of 80.** In the worst logs 19.5% of
  decisions were held past 160 ms. At the rates the policy commands, a
  decision held 450 ms is over 30 deg of rotation on one unchanged action
  with no feedback in between, and the board holds its last command forever
  (16.12), so nothing stops during a stall.
- **the command filter the policy sees itself through became a 180 to 1600 ms
  filter** instead of the 90 ms one it trained against, with nothing saying so.

Applied: `step(..., dt=)` and `tick(dt)`. With `dt` the policy decides once
per `S.POLICY_DT` of WALL time and the EMA coefficient is rescaled to the
elapsed time, `keep = CMD_EMA ** (dt / CONTROL_DT)`, clamped at 8 steps so a
pathological stall cannot snap the command straight to target. **At exactly
`CONTROL_DT` it reduces to the old arithmetic bit for bit**, and without `dt`
the old behaviour is unchanged, so this is a late-loop fix and not a silent
behaviour edit. `test_runtime_v3.py` group 5 asserts both halves.

### 17.6 THE ODOM WATCHDOG WAS SET FROM A BELIEVED RATE

`safety.py` had `odom_max_age = 0.15  # s, FAST-LIO2 runs well above 50 Hz`.
It runs at **12.5 Hz**, median gap 80.1 ms, p90 100-168 ms, max 410 ms. So
the threshold sat below the p90 of a perfectly healthy publish interval.
Measured consequence, wheels zeroed with `state == "watchdog_odom"`: 660
steps in one drive, 105 in another, and **800 of 4582 - 17.5% - in a third.**
That is not a watchdog, it is a stutter.

Now 0.45 s: three median intervals, above the measured maximum gap, so a
healthy estimator never trips it while a genuinely silent one is caught in
under half a second. The divergence test catches a LYING estimator; this one
only has to catch a SILENT one, and those two jobs want different numbers.

This is CLAUDE.md 15.8 for the second time, and the rule is unchanged:
**a threshold set from a believed rate is a bug waiting for a log to be read.**

### 17.7 WHAT WAS MEASURED AND CAME BACK CLEAN

Three hypotheses were tested against the logs and REJECTED. Recording them so
nobody re-chases them:

- **There is no yaw-gain mismatch.** The boot pivot is a constant command held
  for ~10 s, so the gain needs no differentiation at all: commanded angle
  versus unwrapped pose angle over five drives gives **0.92, 0.96, 0.96, 0.97,
  0.98**. The tank delivers what it is told, when it is told it steadily.
  Independent confirmation of the bench result in 16.7.
- **Replans do NOT cause the loop stalls.** CLAUDE.md 15.8 attributes the long
  steps to replans. In every log, replan steps are FASTER than non-replan
  steps (p95 39-40 ms against 108-130 ms), and they are only 4-11% of the long
  steps against the 20% chance alone would give. **The real stalls recur at
  ~6 Hz, last ~115 ms and consume 36-45% of wall time**, which points at the
  5 Hz map cache or the 10 Hz cloud path. The logs record no per-stage timing,
  so this **cannot be settled from them** - it needs one instrumented run, and
  it is the top open item.
- **The logs show no I2C write truncation.** 16.12c's story predicts an
  ASYMMETRIC failure, byte 0 being the RIGHT track. Measured, the one-sided
  dead reads are symmetric (left 2.2-5.4%, right 2.4-3.9%) and the two-sided
  ones are 22-33%, which is the board batching its registers - proven by the
  boot pivot control above, where 17.3% of ticks read both tracks stopped
  during a rotation that delivered 96%. Note these drives PREDATE the
  read-back-and-retry fix and carry no `i2c` counters, so truncation is not
  ruled out, only unsupported. The next drive log will have the counters.

### 17.8 THE POLICY OUTPUT: the honest answer is DO NOT CHANGE IT

Asked for: more controls, so the model can manipulate the tank exactly how it
wants. Three things are true, in order of how much they matter:

**1. A two-motor tank has exactly two controls.** Left track and right track.
Any action space is a re-parameterisation of those two numbers; there is no
third to add, and outputting per-track speeds instead of (v, w) is a change of
basis, not more authority.

**2. The change of basis would make it WORSE, and here is the arithmetic.**
The policy is a diagonal Gaussian with the noise floor at 0.15. Put the same
noise through both bases:

```
                              (v, w) basis     per-track
   heading noise, std           0.300 rad/s     0.447 rad/s     1.49x
   to command a straight line   a1 = 0          a0 = a1
                                one coordinate  a DIAGONAL
```

In `(v, w)` the action axes line up with the task's natural modes, translate
and rotate, so exploration in one does not corrupt the other, and "drive
straight" is one coordinate being zero. In wheel space "drive straight" is a
diagonal constraint that a diagonal Gaussian **cannot express** - it has to
correlate two independent outputs - and the same exploration noise lands 1.49x
more heading disturbance on the tank.

**3. The reason the tank does not do what the policy asks is none of this.**
It is the deadband (17.1), the pose lag (17.2), the fictional proprioception
(17.3) and the stretched decisions (17.5). All four are now measured, and
three of the four had never been modelled at all.

If more authority over the tank is genuinely wanted later, the lever is the
**decision rate**, not the number of outputs: at 12.5 Hz with a 4-step hold
the policy cannot correct anything inside 80 ms. That is a real constraint and
a real thing to change. The output count is not.

### 17.9 THE CONSOLE LAG PRANAV SAW IS REAL, AND MOSTLY NOT COSMETIC

He reported the drawn tank lagging the real one. It does, and the split
matters:

```
   FAST-LIO estimator lag ~218 ms         console YES   policy YES
   odom sampling, 0-410 ms (median 40)    console YES   policy YES
   PUBLISH_HZ 10 quantisation, 0-100 ms   console YES   policy no
   STATE_HZ 10, unsynchronised, 0-100 ms  console YES   policy no
   network + rAF, 5-20 ms                 console YES   policy no
   -------------------------------------------------------------
   total pose age            console ~420-830 ms    policy ~300 ms
```

**About 70 to 75% of what he saw on the screen is lag the policy is also
flying on.** Making the display faster would remove ~120 ms and leave the
300 ms that actually causes the overshoot. So the answer to "is the lag making
it rotate more than it has to" is **yes, and the console was showing you the
real thing.**

Separately: commit `a379a40` ("console map redraw 2 -> 5 Hz") **never took
effect.** It changed `MAP_CACHE_HZ` in `control_node_v3.py`, but the wire rate
is gated by `MAP_HZ = 2.0` in `webserver.py`, which the node never passes.
Both map layers still ship at 2 Hz; the only thing the change bought was 2.5x
the RLE encoding cost on the control thread. Not fixed here, flagged.

### 17.10 NEW FILE, AND THE MEASUREMENT THAT MATTERS MOST

`measure_steering_response.py`, three phases. **Phase C is the one to run**,
and it exists because Pranav asked the right question about the first two:
*"what is the point of the deadband curve - how about it turning in place a
certain amount of degrees and asking me how much it turned."*

He was right, and the reasoning is worth keeping.

- **Phase A** sweeps the deadband at the WHEELS, refereed by the encoders. It
  is mostly a CHECK, not a refinement: the sim already randomises the deadband
  over 0.15-0.70 delivered and a 0.49-0.98 rad/s knee, and by 16.3's argument,
  if reality is anywhere inside that range then pinning it exactly cannot
  change what the policy learns. Only its rolling half (A2) can invalidate the
  model, by separating stiction from a differential deadband.
- **Phase C** commands a known pivot and a HUMAN measures the angle with a
  protractor. It measures the CHASSIS, not the wheels, and the difference
  between those two is exactly the track slip no instrument on this robot can
  see. It is 16.1's pattern - make the tape the referee and watch the other
  instruments disagree with it - and every other instrument here has already
  been caught lying: the encoders read a stopped track 17% of ticks during a
  pivot that delivered 96%, and FAST-LIO has reported 3837 m on a stationary
  tank.

  It answers three questions in one five-minute run: does the tank turn what
  it is told, do the encoders represent the chassis (which is whether
  `--vel-source encoder` is measuring the right thing), and does it turn the
  right way at all.

**The verdict separates three faults that need three different fixes**, and
conflating them is how a bench script sends the next session to change the
wrong constant:

```
   rate-dependent shortfall     DEADBAND            -> S.STICTION_FRAC
   uniform, encoders agree      GAIN error          -> YAW_GAIN / track width
   uniform, encoders disagree   TRACK SLIP          -> nothing models it
```

The first version reported a uniform 55% shortfall as "THE DEADBAND IS REAL",
which is the wrong fault with the wrong fix behind it.
`tests/test_steering_response.py` pins all four verdicts, the encoder
arithmetic, and that the default trial plan puts rates on BOTH sides of the
modelled knee - one side alone cannot tell a deadband from a gain error.

**Phase A and C both want the tracks ON THE FLOOR.** Stiction is a property of
the motor under load, and measuring it in the air measures a different
machine. Phase B additionally needs the LiDAR node and FAST-LIO, in that start
order.

### 17.10b THE BENCH RUN, 2026-08-23 evening - and what it settled

`measure_steering_response.py`, phase C, five pivots, battery 11.28 V, no
ROS running so tape and encoders only. Three results, in order of what they
are worth:

**1. THE ENCODER PATH IS VALIDATED.** `encoders / tape = 1.05`. The encoders
do represent the chassis on this surface, so `--vel-source encoder` is
measuring the right thing and there is no significant track slip to hide
behind it. That is the single most valuable fix in section 17 confirmed by
direct measurement, and it needed no retrain.

**2. THE DEADBAND IS MINOR**, and 17.1 has been rewritten around it. One
count delivers 84%, everything above delivers in full.

**3. NO SIGN ERRORS.** All five turns went the commanded direction. That is
bench-ladder step 1 for the v3 fan, closed.

**A defect in the script itself, found by its own output.** It first reported
this data as "A DEADBAND, and it is real at the CHASSIS... as little as 78%",
reading one low row among five while the row beside it read 117%. Two things
were wrong and both are fixed:

- **It scored against the RAW command, not the quantised one.** The board
  takes an integer count; at these rates rounding alone moves the answer up
  to 6%, so an obedient tank appeared to under-deliver at some rates and
  over-deliver at others. Scoring against what the board can EXPRESS turns
  a scattered table into a clean one: 84, 98, 103, 99, 100.
- **It had no monotonicity test.** A deadband is rate dependent by
  definition, and **a deadband cannot over-deliver**. One low reading beside
  a 110% reading is scatter. The verdict now requires every short row to be
  slower than every good row, reports `scatter` when they are not, and says
  which rows over-delivered.

It also now reads the trend off whichever series scatters less - here the
encoders, at sd 0.07 against the tape's 0.13 - while still using the tape to
keep the encoders' MEAN honest. That is the right division of labour: the
protractor is unbiased and imprecise, the encoders are precise and could be
biased, and each covers the other's weakness.

> **A bench script that cannot tell a deadband from measurement noise sends
> the next session to change the wrong constant. Test the VERDICT, not just
> the arithmetic.** `tests/test_steering_response.py` now pins all five
> verdicts against synthetic data, including the scatter case this run was.

### 17.10c THE DRY RUN COULD NOT CHECK THE THING IT EXISTS TO CHECK

Found the moment Pranav tried to use it. Section 17.14 said "dry run, confirm
`vsrc` reads encoder". It came back `"enc":null,"vsrc":null,"i2c":null`, on
every step, and the instruction was impossible to follow.

`--dry-run` used `NullActuator`, which **does not open I2C at all**. So the
one bench check worth doing before arming the motors - is the encoder
velocity path actually working - could only be done by arming the motors.
That is exactly backwards.

**READING IS NOT DRIVING.** The encoder registers are read-only; polling them
cannot turn a wheel. `ReadOnlyActuator` now subclasses `BridgeActuator` for
the whole READ path - windowed differencing, health check, fallback - and
overrides only the write, which it counts and discards. `--no-board` keeps the
old open-nothing behaviour for desk work, and an unplugged board falls back to
it automatically rather than killing the run.

It also **stops the board once at startup**, which `NullActuator` never did
and should have. The board's speed controller holds its last command forever,
no timeout and no deadman (16.12), so a previous run that ended badly can
leave it latched and driving. A dry run that writes nothing at all would let
that continue while printing "motors disabled".

`verify_fixlists` 17.8 pins all four properties behaviourally, against a fake
board that would happily drive: no writes however hard it is asked, encoders
still read, exactly one stop at startup, and the ARMED path untouched.

> **A check that cannot be run in the mode you told someone to run it in is
> not a check. Follow your own instructions once before writing them down.**

**Confirmed working armed, 2026-08-23:** `vsrc` reads `encoder` on a real
drive. The proprioception fix of 17.3 is live on the tank.

### 17.11 THE EXPERT GATE ON THE NEW DYNAMICS - PASSED, and it VALIDATES

Re-run in full after all four changes, 64 envs, 64 episodes per level, Mac
CPU. **GATE PASSED.**

```
lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals   secs
 0   64   100.0%  0.886     2.47   0.426   0.0%   0.0%   0.0%   3.53     79
 1   64   100.0%  0.887     2.67   0.254   4.7%   0.0%   0.0%   3.47     78
 2   68    54.4%  0.901     3.09   0.201  13.2%   2.9%  42.6%   2.56     73
 3   66    66.7%  0.917     3.60   0.261   9.1%   1.5%  31.8%   2.59     80
 4   67    61.2%  0.897     3.59   0.179  22.4%   3.0%  35.8%   2.84     81
 5   65    38.5%  0.936     4.69   0.033  80.0%  12.3%  49.2%   2.23     80
 6   65    32.3%  0.937     4.87   0.031  73.8%   1.5%  66.2%   1.88     89
 7   65    43.1%  0.931     4.09   0.027  83.1%   3.1%  53.8%   2.22     97
```

**Path ratio never leaves 0.886 to 0.937**, against 0.875 to 0.908 in the last
full table (15.9) and 0.861 to 0.905 in the 16.8 re-run, so the WAYPOINT
STREAM is sound at every level - which is the thing
this gate exists to prove, and it is the thing that must not break. Levels 0
and 1 are at 100%, against 100% and 98.4%. Levels 5 and 6 come in at 38.5%
and 32.3% against 29.7% and 30.8%. Nothing got harder in a way that matters.

**And the degradation that DID appear is the one the changes predict, which
is the point:**

```
                    before      after            (before = the 15.9 table,
   flips/m, level 0   0.99       2.47      2.5x    the last one with a
   flips/m, level 1   1.36       2.67      2.0x    flips column in it)
   bump, level 2      6.9%      13.2%
   bump, level 4      5.3%      22.4%
```

The scripted pure-pursuit follower now WOBBLES, in a simulator that did not
make it wobble yesterday, because its heading feedback is late, its rate
feedback is late and low, and its fine corrections do not execute. **That is
the hardware behaviour, reproduced.** A hand-tuned reflex meeting these four
defects for the first time behaves exactly like the tank Pranav drove.

Read the honest caveat with it: the expert's constants were tuned against the
old dynamics, so part of that degradation is its own tuning rather than the
task. The gate's load-bearing claim is the path ratio, and that improved.

The trained policy has something the expert does not: `W_YAW_RATE` pays it to
stop doing this. Beating 2.47 flips per metre at level 0 is now a thing the
policy can be measured against.

### 17.12 THE 64-ENV SANITY RUN - PASSED

200 iterations, 64 envs, Mac CPU, run after every change in this section.
Graded against the CLAUDE.md 13.8 criteria, reference being the two most
recent passing sanity runs (15.9 and 16.8):

```
  criterion                       this run   reference
  ----------------------------------------------------------------
  action_oob, final                -0.0065   about -0.01
    decayed below 0.05 by          iter 12   20 to 40
  progress first positive           iter 0   2 to 40
  progress, final                  +0.0791   positive and rising
  arrival nonzero from             iter 14   10 to 50
  goals/episode, final                1.66   1.33 to 1.67
  mean_level, final                   2.11   2.72 to 2.92
  noise std, final                    0.20   above the 0.15 floor
  episode length, final                688   706 to 731
  mean reward, final                 +16.3   -7 to +6
  bump rate, final                    0.16   not parked (12.4)
  yaw_rate term, final            -0.00536   NEW this session
  NaN                                     0   none
```

**Neither 12.4 failure came back:** the policy is not parked (bump rate 0.16,
goals reached), and collision is a small share of the signal. `action_oob`
decayed FASTER than the reference and `mean reward` finished at +16.3 against
a reference band of -7 to +6, so the reward landscape is if anything easier to
climb than before, not harder.

**One number lands below reference and it is the one that should:**
`mean_level` 2.11 against 2.72 to 2.92. The curriculum promotes on reaching a
goal and demotes on any contact, and the tank is now harder to steer, so it
sits at a lower level for the same skill. It was still rising linearly at the
cutoff (1.49 at 170, 1.72 at 180, 1.99 at 190), which is the shape of a
curriculum that has not plateaued rather than one that has stalled. Watch it
at 4096 envs; the concern would be a FLAT mean_level, not a lower one.

The new `yaw_rate` term reads -0.00536 per policy step on a learning policy,
between the -0.00719 measured for the expert and the -0.01342 for a random
one. It is doing work and it is not dominating anything.

### 17.13 VERIFIED HERE, AND WHAT IS NOT

**The additions cost nothing.** Measured at 512 envs, the two lag rings, the
stiction model and the extra `believed_*` reads together come to **0.32 ms
against a 473 ms env.step(), 0.1% of it.** The Colab wall-clock estimate in
`colab_setup.md` is unchanged. Worth stating because four new per-body-step
tensor operations at 4096 envs is exactly the kind of change that quietly
adds a day to a training run, and this one does not.

Green after every change: all 5 `sim/tests` suites, `run_all_tests.py` 9/9,
`verify_fixlists.py` **77/77** (13 new behavioural checks on this section),
`test_runtime_v3` including the new time-aware group, `test_runtime_v2` 26/26,
`test_retrain_fixes`, `test_map_hygiene`, `test_floor_plane`,
`test_waypoint_bearing`.

The runtime parity contract MOVED, deliberately, and this is the thing to
understand before touching it: `test_runtime_v3` now feeds the deployment twin
`believed_pose()` and `believed_vel()` rather than the sim's truth. **The
runtime applies no delay of its own, because on the robot the delay is
physical**; the simulator has ground truth, so it has to manufacture the same
lateness. Comparing the runtime against the sim's true pose would be comparing
it against something the robot never sees.

Several exact-scene tests now pin the two new delays OFF, the same way they
already pinned ray latency and pose drift off. Every one of them is a
geometry or frame test, and each is commented with why. The delays have their
own dedicated groups: `test_tank_task` 11 (pose lag), 12 (deadband), 13 (yaw
smoothness), 14 (proprioception), and `test_runtime_v3` 5 (time-aware loop).
**A lag that is not asserted to be LATE is not tested** - that is 14.1's rule
one level out, and every check in those groups is about lateness, never about
mere difference.

NOT verified, and it is the whole hardware side:

- **NOTHING HAS BEEN RUN ON THE TANK.** `--vel-source encoder` is now the
  default and has never touched hardware. Walk it on the bench first: tracks
  in the air, spin by hand, confirm `vsrc` reads `encoder` in the log and that
  `w` follows the wheels.
- **NOTHING HAS BEEN TRAINED.** The sim is four changes different from the one
  `model_1999` came out of, so `model_1999` is not comparable and the retrain
  is required.
- The ~6 Hz / 115 ms loop stall (17.7) is **undiagnosed** and needs one
  instrumented run.

### 17.14 WHAT TO DO NEXT, in order

1. **`measure_steering_response.py`, on the floor.** Five minutes, no ROS:

   ```
   cd /mnt/ssd/Megatron
   /mnt/ssd/tank_venv/bin/python measure_steering_response.py
   ```

   Five pivots, and you measure each one with a protractor. It says whether
   the tank turns what it is told, whether the encoders represent the chassis
   (which is whether step 2 below is even measuring the right thing), and
   whether it turns the right way. The whole 17.1 story rests on two data
   points until this is run. Add `--phase ca` for the wheel-level sweep too.
2. ~~**Bench step 2 with `--vel-source encoder`.**~~ **DONE 2026-08-23**:
   `vsrc` reads `encoder` on an armed drive, and phase C measured
   encoders/tape at 1.05, so they represent the chassis. The proprioception
   fix is live. (A dry run now checks this too - see 17.10c - which it could
   not do when this item was written.)
3. **A short armed drive, same goals as before.** Send the log. It will carry
   `vsrc` and `i2c` for the first time.
4. **Then retrain.** **BOTH GATES ARE ALREADY GREEN** (17.11, 17.12), so this
   is the full 4096-env, 2000-iteration Colab run and nothing stands in front
   of it. The sim now models the deadband, the pose lag, the proprioception
   lag and the yaw-smoothness cost. **Push to GitHub first** - Colab trains
   from the repo, and without the push it trains on yesterday's simulator.
5. Instrument the loop to find the ~6 Hz stall.

**Do 1 to 3 before 4.** The retrain is 15 to 30 hours of Colab, and three of
the four defects above are fixed on the ROBOT, not in the policy. If the
driving comes good at step 2 or 3, the retrain is still worth doing - the sim
was lying to the policy in four separate ways - but it stops being urgent, and
you will know which fix did it.

---

## 18. THE COMPLETED RETRAIN, AND THE STALE DEFAULT IT EXPOSED (2026-08-23)

**`checkpoints/2026-08-23_04-00-45/model_1999.pt` is the current policy.** The
full 2000-iteration run, trained on the corrected coast (`FALL_TAU_S` 0.2609,
16.1) and with the L2's measured 6.5% long range modelled per episode. It
supersedes `2026-08-21_05-54-06/model_1300.pt`, which was a 65%-complete run
(15.1) trained against the wrong coast.

Verified on this machine: `actor.0.weight` is **(128, 258)**, `iter` 1999. The
258 is DERIVED from `sensor_fan` (19 head + 4 x 50 fan + 3 x 13 rear), so a 144
or a 212 would have proved a stale tree trained it. `git/Megatron.diff` records
the tree as **clean** at the training commit, which is 15.11's fix working: no
future session has to establish provenance by counting reward tags the way 15.1
had to.

Graded frozen, 200 episodes, curriculum off, deterministic mean action:

```
             goals:contacts   bar     episodes touching   bar
  level 3        17.91 : 1    3.0            8.0%         10%
  level 4         6.00 : 1    2.5           20.5%         10%
```

**Level 3 is the first checkpoint in this project to meet the CONTACT bar.**
Against `model_1300` at the same level: goals:contacts 11.9 -> 17.9 and
touching 12.5% -> 8.0%, on 5x the episodes. The nominally lower success rate
(85% on n=40 against 78% on n=200) is 1.1 sigma and is not a real difference.

Level 4 misses the touching bar, and that is where THIN obstacles switch on.
Chair and table legs are this policy's weak point, and it is substantially a
sensor fact rather than a policy fault: `S.THIN_HIT_PROB` is 0.25 because the
real rosette grazes a 5 cm leg about one scan in four (13.4b). Expect the real
tank to be worse around chair legs than around walls.

### 18.1 AN EIGHTH SILENT KILLER, and it was two stale default strings

`run_tank.sh` was updated to the new checkpoint. **Two other entry points were
not**, and both would have loaded the superseded policy without a word of
complaint:

```
control_node_v3.py:66   DEFAULT_CKPT = ".../2026-08-21_05-54-06/model_1300.pt"
sim_server.py:384       --checkpoint default, the same path
```

**The reason this is a silent killer and not a typo: model_1300 is ALSO
258-dim.** Every dimension check in the stack passes, the network loads
strict=True, the node prints its usual banner, and the tank drives the older,
worse policy. There is no error to notice. Both defaults now point at
`model_1999`, with the reason written beside them so the next checkpoint bump
does not miss them again.

`run_tank.sh` was never exposed, because it passes `--checkpoint` explicitly.
Anyone launching `control_node_v3.py` directly was, and CLAUDE.md 11.5 shows a
direct launch, so that is the likely path.

> **The rule: a default that names a specific artefact goes stale silently,
> because a stale name is still a valid name. Version-bumping one caller is
> not version-bumping the project - grep for the old string.**

**The runtime check that costs nothing:** the node logs the checkpoint it
actually loaded as the `config` event on line 2 of every drive log.

```
head -2 logs/drive_v3_<stamp>.jsonl | grep -o '"checkpoint":"[^"]*"'
```

Read it once at the start of every drive rather than trusting the launcher.

### 18.2 What this does NOT change

- **The bench ladder still has not been walked on the v3 fan** (16.11 item 1,
  16.12b). Step 1 (drivetrain symmetry) passed. Step 2, the sensing dry run, is
  still the largest untested gap in the stack, and a new checkpoint does not
  touch it. **Dead ahead is ray 24, not ray 0.**
- **The oscillation is still undiagnosed** (16.11 item 4), and the leading
  candidate is mechanical: the I2C harness truncating writes so that byte 0,
  the RIGHT track, lands and the left does not (16.12c). `set_wheel_speeds` now
  verifies by read-back, but **the harness still needs reseating**. Do not read
  a clean drive as proof that the harness is fixed, and do not read a bad one
  as proof that the policy is.
- `--speed` stays **1.0** and `--max-wheel` stays at or below **8.18** (13.1,
  11.5). Neither is affected by the retrain.

---

## 19. THE TANK WAS BLIND AT CLOSE RANGE, AND THE CAUSE WAS OUTSIDE THIS REPO (2026-08-23 night)

`model_1999` drove. Pranav reported the obstacle avoidance and the map as
good, needing no changes, and then: an 18 cm box **right in front of the
tank** was not detected. Section 18.2 still listed the oscillation as
undiagnosed.

It was **FAST-LIO's `preprocess.blind`, set to 0.3 m**, deleting every return
closer than that to the sensor before `/cloud_registered` was ever published.
Not one line of Python in this repo could see past it, report it, or even
name it.

### 19.0 THE MEASUREMENT, in one table

`dump_near_field.py` (new), tank stationary, 18 cm box 20 to 30 cm ahead,
counting returns inside 0.30 m of SLANT range from the sensor:

```
                        /unilidar/cloud      /cloud_registered
  blind 0.3, capture 1        1127                    0
  blind 0.3, capture 2        3474                   89   (all at the boundary)
  blind 0.3, capture 3           0                    0   (box at 0.35 m)
  blind 0.10                 10014                 9745   97.3% match
```

**Zero. Not "fewer".** Capture 3 is the control that makes it airtight: with
the box outside the cut the two topics agree cell for cell, so the pipeline
was never lossy, it had a wall at exactly 0.30 m.

The box's own cells, rows +0.15 and +0.20 at columns 0.20 to 0.30 m:

```
  raw 3695     registered 3670     99.3%
  before the change those six cells were EMPTY on /cloud_registered
```

The deleted returns sat at **+0.150 to +0.207 m above the floor**, dead centre
of the 0.07 to 0.35 m sensing band. Not floor, not noise: the obstacle class
the tank exists to avoid.

### 19.1 WHY IT PRESENTED AS "SHORT GOALS FINE, OBSTACLES CATASTROPHIC"

`blind` cuts a 3-D SLANT range, so what it deletes depends on obstacle HEIGHT.
With the sensor measured at 0.255 m up and the floor first returning at 0.40
to 0.45 m horizontal:

```
                    physically visible from    blind 0.3 deleted out to
  7 cm object            0.29 to 0.33 m               0.24 m
  18 cm object           0.11 to 0.13 m               0.29 m
  22 cm object           0.05 to 0.06 m               0.30 m
```

For a **short** object `blind` cost nothing, because the physical cone already
hid it. For a **tall** one it threw away everything from 0.13 m out to 0.29 m,
which is inside the tank's own 0.208 m swept radius plus a hand's width.

That is the whole reported symptom. A low goal a couple of feet ahead needs
no near-field sight and drove perfectly. A box, a chair or a doorway edge
close in vanished at the exact range where avoiding it was still possible.

### 19.1b WHAT IT ACTUALLY DID TO THE DRIVING, and what it did NOT

The reported symptom was: *"put an obstacle in front of it and it freaks out
and starts rotating and overshooting and going in the complete wrong
direction... it cant recover at all."* Here is the mechanism, and it is worse
than "the tank could not see the box".

```
  obstacle at 1.00 m     painted normally, the ray reads 1.00
  closes to 0.35 m       still fine, the ray reads 0.35
  closes to 0.28 m       blind DELETES it. The ray finds nothing until the
                         wall behind, so it reads 3.00 m
```

Three consequences, all of them measured or read straight out of the code:

1. **The ray jumps from 0.35 m to 3.00 m as the obstacle gets CLOSER.** The
   policy is told the road is clear at the exact moment it is not.
2. **The map actively forgets the obstacle.** The cells it occupied at 0.4 to
   1.0 m are now swept by a ray that passes straight through them, so they are
   marked observed-and-clear and decay at `UNCONFIRMED_DECAY` 0.80 per scan.
   Within a few scans the obstacle is gone from the plan map too.
3. **The safety layer never fires.** `SafetyConfig.stop_distance` 0.30 reads
   the same rays, so a box at 0.28 m looks like open floor to it as well.

And it does not settle. Back off 10 cm and the obstacle reappears at 0.35 m,
the policy steers hard, it closes, it vanishes again. **That is an oscillator
driven by the sensor**, and it is the first candidate for the oscillation
(16.11 item 4) that has survived a bench measurement. Four earlier ones did
not: weak track, yaw gain 2x, coast 2x, surface yaw gain.

**WHAT IT DOES NOT EXPLAIN**, and this must not get lost in the good news:

> *"it thinks its turning a certain amount but it ends up being more than it
> has to"*

That is section 17's heading chain and `blind` is irrelevant to it. The pose
is about 300 ms late, that is FAST-LIO and it is physical, and
**`model_1999` was trained BEFORE it was modelled** - the checkpoint is
`2026-08-23_04-00-45` and the sim changes that add the pose lag, the
proprioception lag, the deadband and the yaw-smoothness cost are 17.13's
day's work, done after it. It has never seen a lagged pose in training. Only
the proprioception half is fixed on the robot (`--vel-source encoder`, 17.3).

**THE TEST THAT SEPARATES THEM, and it costs two minutes:**

> **Drive a 180 in the middle of an open floor, nothing within two metres.**
> No obstacle, no near field, none of this section in play. If it still
> overturns, that is the heading loop and it needs the retrain. If it turns
> cleanly, `blind` was most of the story and the retrain drops from urgent to
> merely worthwhile.

Run that BEFORE the cluttered goals. The difference between the two runs is
worth more than either run alone, and nobody has ever separated these two
failure modes on this robot.

### 19.2 THE NINTH SILENT KILLER, and it is a new SHAPE

The eight before it were all inside code this repo owns. This one is a single
number in a YAML file in a different workspace, **outside version control**:

```
/mnt/ssd/tank_ros_ws/install/fast_lio/share/fast_lio/config/unilidar_l2.yaml
```

Note CLAUDE.md 11.6's `/mnt/ssd/fastlio_ws` path is **stale**.

It has every property of the other eight - plausible output, no error, no log
line - plus one they do not have: **nothing in this repository can observe
it.** `run_tank.sh` now greps every copy under `$FASTLIO_WS` in preflight and
**refuses to arm the motors** if any reads above `BLIND_MAX` 0.15, warning and
continuing on a dry run. Six behavioural cases are exercised, including the
two honest ones per 16.12's rule: 0.10 passes, exactly 0.15 passes, and
install-fixed-but-src-still-0.3 fails, because a `colcon build` copies `src/`
over `install/` and would silently restore the fault months later.

> **The rule: a value your software depends on and cannot read is not a
> configuration, it is an unverifiable assumption. Either read it at startup
> and refuse, or accept that it will be wrong one day with nothing to connect
> the symptom to the cause.**

### 19.3 THE TOOL HAD TO STOP HAVING AN OPINION

Three versions of `measure_dead_zone.py` produced confident wrong answers in
one evening, each from a different piece of cleverness:

1. the `seen` test checked a return's HEIGHT but never its RANGE, so it
   counted the floor and reported SEEN for every placement
2. it read the cloud RAW, with no gravity rotation, so heights were 13 cm out
   and the floor came back at +0.046 m instead of -0.25 m. That is 11.3's
   first silent killer, walked straight into by the tool built to find killers
3. after both were fixed it still could not see the box, and said so

Every one was a TEST that could be wrong about frames, filters or thresholds.
`dump_near_field.py` has **no test, no verdict, no threshold, and no `if` that
produces an English conclusion.** It prints a 2-D histogram of returns, range
across and height down, for both cloud topics side by side in the same
seconds, and a human reads it. It got the answer on its first clean run.

> **When three instrumented tests in a row disagree with the operator, stop
> writing tests. Print the raw distribution and let a human look at it. A
> verdict can be wrong in ways a histogram cannot.**

Pranav was right, from driving the robot, four separate times before this:
about the deadband (17.1), the coast (16.1), the carpet yaw gain (16.7), and
now the near field. Every one of those was a log inference or a stored
constant losing to a direct observation.

### 19.4 FOUR BUGS IN THE TOOL ITSELF, all frame errors, all caught by review

Recorded because they are the same class as the thing being hunted:

1. **The sensor origin was 5.75 cm off.** It ADDED `SENSOR_FORWARD_OFFSET_M`
   to the odom position. FAST-LIO publishes the SENSOR pose, so odom IS the
   sensor; `control_node_v2._odom` SUBTRACTS the offset to reach the chassis
   and `ray_extractor_v2._sensor_xy` adds it back. Every `/cloud_registered`
   range printed was short by that much.
2. **A raw odom position was subtracted from a levelled cloud**, mixing two
   frames.
3. **Bearings on the world topic were in ODOM AXES with yaw never
   subtracted.** At a heading of 90 deg an object dead ahead lands at
   **+84.7 deg** and falls outside a +-25 deg wedge entirely. Neither chain
   applied the -5.33 deg mount yaw either. The captures already taken were
   not invalidated: the tank sat at FAST-LIO's init pose so yaw was near zero,
   AND both topics kept 32 to 33 percent of their points inside their wedges,
   which they could not have done if one wedge were pointing at a flank.
4. **The floor was a 1st-percentile scalar** over the whole unbounded cloud,
   the construction 12.2 retired, biased low by far grazing returns; and the
   slant profile used a TYPED sensor height. Both now measured per scan by
   `floor_plane.FloorPlane`, with the residual plane tilt reported.

Both chains now return (range from the SENSOR, height above the MEASURED
floor, bearing off the NOSE) so the two tables are comparable cell by cell,
verified against a synthetic scene at four headings to 0.09 deg and 1 mm.

**Topic roles are explicit flags, never a substring match.** The first version
branched on `"registered" in topic`; the two chains are OPPOSITE, and a remap
would have sent a sensor-frame cloud down the world-frame path, moving every
point without a word.

### 19.5 WHAT ELSE THE RUNS MEASURED

- **THE MOUNT TILT DRIFT WAS A LOOSE SCREW, and tightening it fixed it.**
  See 19.5b below. This is the biggest thing in this section after `blind`.
- **The sensor sits 0.242 to 0.268 m above the floor** over eight independent
  per-scan fits. The typed `floor_plane.LIDAR_HEIGHT_M` 0.249 is within 0.02 m
  of every one of them, so that constant is fine.
- **The raw sensor's own nearest return was 0.15 m** (225 points at the 0.15
  to 0.20 m column). `blind` 0.10 therefore sits below the sensor's own floor
  and has stopped being the binding constraint rather than moving it.

### 19.5b THE FIFTH SILENT KILLER HAD A MECHANICAL CAUSE ALL ALONG

Section 12.2 named the drifting mount tilt the fifth silent killer, measured
it at 32.75 to 33.87 deg against a stored 29.719, and fixed it STRUCTURALLY:
`floor_plane.py` fits a plane every scan so the height and the residual tilt
are corrected together and continuously. That fix is right and it stays.

**Nobody tried tightening the mount.** Pranav did, on 2026-08-23 night,
between two runs of `dump_near_field.py` with nothing else changed. Measured
by the identical live-IMU method on the identical topic:

```
  mount tilt, live IMU        vs stored 29.719 deg
    loose   32.037 deg              2.318 deg apart
    firm    29.498 deg              0.221 deg apart

  /cloud_registered floor, residual off level
    loose   1.16, 1.19, 3.01, 3.78 deg
    firm    0.19, 0.03 deg

  displacement of a point 3 m out, 12.2's own arithmetic
    loose (3.78 deg)   19.8 cm      against a 28 cm tall sensing band
    firm  (0.19 deg)    1.0 cm
```

Two things follow, and both matter.

**`tank_level_calib.json` IS NOT STALE. It is correct to 0.22 deg**, and it
has been correct the whole time - the mount was moving away from it and has
now been moved back. Do NOT re-run `measure_tilt.py` on the strength of 12.2
or of anything written earlier in this section; that instruction was issued
here and then withdrawn by this measurement.

**FAST-LIO's world frame stopped drifting off gravity.** The residual is the
gap between the attitude FAST-LIO froze its world frame at and gravity now, so
a mount that wanders makes it grow without bound while a firm one pins it near
zero. 19.8 cm of displacement at 3 m against a 28 cm band is 11.3's first
defect and 12.2's fifth killer arriving together; 1.0 cm is neither. Note
FAST-LIO was also restarted between the two runs, so the restart is a
confounder for the residual - but not for the TILT, which moved 2.5 deg and
landed on the stored value, and that is the measurement that points at the
mount.

> **The rule: a constant that keeps drifting may not have a software problem.
> Five sessions of this project treated a wandering mount tilt as a
> calibration-hygiene issue and built real machinery to absorb it. It was a
> loose screw. Before automating around a drifting physical constant, spend
> two minutes checking whether the physical thing is loose.**

The structural fix keeps earning its place regardless: it is what let the tank
drive at all while the mount was wandering, and it is what will absorb the
next loosening before anyone notices. But it was compensating, not curing.

### 19.6 "10 CM IN FRONT OF THE TANK" IS NOT 10 CM FROM THE SENSOR

Worth carrying, because it makes a knife-edge out of a constant nobody was
watching. The sensor sits 4.5 cm behind the bare-body bumper, so a box 0.10 m
in front of the tank is:

```
  0.1450 m from the SENSOR
  0.2025 m from the ROTATION CENTRE
```

and `ray_extractor.py:96` has `SELF_RADIUS = 0.20`, a hard cloud filter on
range from the rotation centre. **It clears by 2.5 mm.** One centimetre closer
and our own code deletes the obstacle, before `blind`, before the dead zone,
before anything. Any near-field claim has to say which origin it is measured
from.

### 19.6b LOWERING BLIND WIDENED A LEAK, from 6 cm to 22 cm

Stated because it is a cost of the fix, not a pre-existing item, and the next
session must not discover it by surprise.

Cells are **painted** when they are at least `SELF_RADIUS` 0.20 m from the
ROTATION CENTRE (`ray_extractor.py:96`) and can only be **cleared** when they
are at least `SENSOR_DEAD_ZONE_M` 0.36 m from the SENSOR
(`ray_extractor_v2._visibility`). Those are different origins, 0.0575 m apart,
so the gap between them is a function of BEARING and never a constant:

```
   bearing off the nose   paint starts   clear starts   trap width
              0 deg          0.143 m        0.360 m       0.217 m
             45 deg          0.155 m        0.360 m       0.205 m
             90 deg          0.192 m        0.360 m       0.168 m
            135 deg          0.236 m        0.360 m       0.124 m
            180 deg          0.258 m        0.360 m       0.102 m
```

A cell painted in that band can never decay and never be re-observed, so it is
permanent and it follows the robot around the map.

**With `blind` at 0.3 nothing existed inside 0.30 m at all, so the trap was
only 0.30 to 0.36 m, about 6 cm wide.** It is now up to 22 cm.

Do NOT put `blind` back on the strength of this. Two reasons: an obstacle the
tank cannot see is strictly worse than a smear it can route around, and the
empty-scene capture measured **zero** returns inside 0.30 m slant, so in open
space nothing paints there at all. The leak only bites when the tank passes
close to something real, and then it leaves a trail behind it.

What it does change is priority: the clear-gate question in 19.7 item 3 moves
from "worth doing" to "next". `clear_footprint` already erases the cells the
chassis stands on every scan, which covers about 0.13 m of the rotation
centre, so the surviving trap is the ring outside the body and inside 0.36 m.

### 19.7 WHAT IS OPEN AFTER THIS

1. **The empty-scene capture has not been taken.** With `blind` at 0.10 the
   raw topic showed 10014 returns inside 0.30 m slant, of which **6820 were
   BEHIND the tank at heights up to +0.537 m** - and no earlier capture had a
   single rear point there. It is probably the room, since at 0.30 m slant a
   return at +0.537 m sits 0.28 m ABOVE the sensor and the tank's structure is
   below it. But the entire safety case for lowering `blind` was "the tank
   does not return off itself", so it needs the control: clear a metre in
   every direction, one capture, read the same line.
2. **The mount was made firmer on 2026-08-23 night, and the tilt came back
   to the stored calibration** (19.5b), so `tank_level_calib.json` needs no
   re-run. `tank_yaw_align.json` (-5.33 deg) and `tank_lidar_offset.json`
   (0.0575 m) were NOT measured by this tool and are unverified since the
   tightening. The tilt landing back on its calibrated value is evidence the
   geometry returned to where it was calibrated rather than moving somewhere
   new, so this is a watch item, not a blocker: if the tank drives at a
   constant angle to where it believes it points, `measure_yaw_align.py`
   first.
3. **`SENSOR_DEAD_ZONE_M = 0.36` is still unchanged**, and it was never a
   measurement: `sensor_fan.py:119` derives it as `0.3302/2 - 0.0575` off a
   chassis length 11.1 superseded with `BARE_BODY_LENGTH_M` 0.2700. The
   measured worst case, for the shortest thing the band can hold, is 0.29 to
   0.33 m. It is the CLEAR gate, so it is what blocks the map-decay fix. Not
   changed here on purpose: `model_1999` trained under 0.36, and both gates
   would need re-running.
4. The oscillation (16.11 item 4, 18.2). **This is the first cause found that
   is upstream of everything measured so far**, and unlike the four eliminated
   candidates it explains the shape of the failure: an obstacle that vanishes
   inside 0.29 m makes the policy commit to a turn it cannot see the reason
   for, then re-see the obstacle only after backing off. Do not treat it as
   diagnosed until a drive log says so.

### 19.8 VERIFIED HERE, AND WHAT IS NOT

Verified on this machine: `dump_near_field.py` both chains against a synthetic
floor-plus-box-plus-body scene at four headings; `run_tank.sh` syntax plus six
behavioural cases of the new `check_fastlio_blind` (0.3 armed dies, 0.3 dry
warns, 0.10 passes, 0.15 exactly passes, install-fixed-src-stale dies, no
config found warns).

Verified ON THE ROBOT, which is rarer and matters more: the whole `blind`
finding, before and after, from four captures on the bench.

NOT verified: nothing has been driven since the change. **The retrain is
untouched and unnecessary for this** - the fault was never in the policy.

---

## 20. THE TANK WAS CAGED BY ITS OWN MAP (2026-08-24)

`SESSION_2026-08-24_turning.md` is the full record. Pranav drove `model_1999`
with the `blind` fix in and reported: less erratic, and *"the turning part is
still the same. it turns way more than it has to and starts driving the wrong
way."* Plus a hypothesis: *"the turn command and the going straight command is
being sent at the same time."*

**The dominant cause is the OCCUPANCY GRID, and section 19.6b predicted it.**
The leak it flagged - painted from 0.20 m of the rotation centre, clearable
only from 0.36 m of the SENSOR - is not a cosmetic smear. It is a ring of
immortal obstacles that the tank paints as it drives and can never erase, so
it drives itself into a cage and then executes the trained wedge-escape
manoeuvre against a wedge that does not exist.

### 20.1 THE CONTROL THAT SETTLES IT, and it needed no new hardware run

The evidence was already sitting in `logs/drive_v3_2026-08-23_20-26-18.jsonl`.
The tank, parked and motionless, in the same place four minutes apart:

```
   t   2-33 s, before driving anywhere   at (-0.06, +0.00)   nearest ray 0.70 m
   t 244-304 s, after 27 m of driving    at (-0.27, -0.09)   nearest ray 0.15 m
```

**21 cm apart, 4.7x closer, on a tank that had not moved for a minute.** The
room did not change. It grows monotonically with distance DRIVEN - median
nearest ray 0.70, 0.70, 0.28, 0.10, 0.10 over the first five 30 s windows -
and it never recovers.

> **The rule: to tell a sensing fault from a real obstacle, find the two
> moments when the robot was in the SAME PLACE and compare. A near return
> that appears with distance driven and survives a full stop is memory. This
> log had been read twice already for other things; the control was free.**

### 20.1b A SECOND LOG CONFIRMS IT, AND MY OWN TOOL GOT IT WRONG FIRST

`logs/drive_v3_2026-08-23_23-35-45.jsonl`, pulled from the Jetson after
section 20 was written. It is a better log for this than the one above,
because it BOOTS CLEAN: the nearest fan ray reads 1.30 m before the tank has
driven a metre.

```
   driven (encoders)     nearest fan ray, median
        0-1 m                   1.30
        1-2 m                   0.90
        2-3 m                   0.42
        4-5 m                   0.50
        5-6 m                   0.17
        7-8 m                   0.10        <- the RAY_MIN_M floor
```

**13.0x closer after driving 7 m, on a map that started clean**, and it then
held 0.10 m through **33,078 consecutive stationary steps**. A near return
that survives a full stop is not something the tank is approaching.

The steering split is sharper here than in 20.2, and it is the cleanest form
of the whole argument:

```
   map clean (>= 0.35 m)   turns TOWARD the waypoint   70.3%
   map caged (<  0.35 m)                               50.1%   <- a coin flip
```

**And the pose lag re-measures at 273 to 330 ms** on this log - two usable
segments at 198 and 255 ms of lead, corr 0.963 and 0.859, with the third
rejected at the sweep boundary. `POSE_LEAD_S` 0.26 sits inside that, from a
log it was not fitted to.

**THREE DEFECTS IN `analyse_drive.py`, and it printed a confident WRONG
verdict before they were fixed.** It said *"no growth (0.4x). The near
returns are real geometry."* about the 13x collapse above.

1. **It summed POSE deltas for distance driven.** That is the construction
   16.1 retired, walked straight back into by the tool written to stop
   exactly this. Measured on this log: over a stretch the tank spent latched
   in ESTOP, the pose claims **26.9 m** of travel and the encoders correctly
   say **0.000 m**. Now integrated from `|v| * dt` off the encoders.
2. **It binned by log DURATION over ten.** This log is 84 minutes with 8
   minutes of driving, so the buckets were 505 s wide and the entire ramp
   collapsed into bucket one. Now binned by DISTANCE DRIVEN, which is the
   axis the question actually lives on.
3. **Its "control" compared the first and last fifth of the tank's IDLE
   time**, and 95% of this log is idle with a dead estimator, so "first
   fifth" landed at t ~ 200 s with the cage already formed. Now it compares
   a live-estimator baseline before 1 m driven against the worst afterwards,
   and it **refuses a verdict** when there is no clean baseline or under 2 m
   of driving.

> **The rule: a diagnostic that can only ever answer, answers wrongly.
> 19.3 said stop writing tests and print the distribution; this is the same
> lesson for a tool that has to have an opinion - make it able to say NO
> VERDICT, and make it say WHY. All three defects were invisible on the log
> it was developed against and fired on the first log it had not seen.**

Also in that log, and not a map fault: **`watchdog_odom` on 84% of steps**
(211,294 of 251,097). FAST-LIO stopped publishing about 10 minutes in and
the node sat there for another 80 minutes. Every section of the analyser now
excludes dead-estimator and pose-frozen steps, because they are not
measurements of anything.

### 20.2 WHAT THE CAGE DID TO THE STEERING, measured

Split every AUTO step on whether the map was clean (nearest ray >= 0.35 m):

| | map CLEAN | map CAGED |
|---|---|---|
| turns TOWARD the waypoint | 73.6% | 65.4% |
| mean \|w_cmd\| | 0.71 | **1.17** |
| mean v_cmd | +0.166 | **+0.051** |
| overshoot past the waypoint bearing | **median 17 deg** | **median 152 deg** |

Rotation per metre over the five AUTO legs: 57 -> 172 -> 218 -> 420 -> 332,
against net displacements of 1.69, 1.53, 1.09, 0.98 and **0.49 m**. `no_goal`
ran 744 steps and `blocked` 399 - 32% of AUTO. The planner agreed the tank
was boxed in.

**The split is the diagnosis.** A frame or sign error fails in both rows
equally; this fails in one. That is what rules out the yaw-align and
ray-index suspects without touching the robot.

### 20.3 THE FIX: separate "may I call this free" from "may I forget this"

`_visibility` now returns TWO masks. `seen` keeps its 0.36 m floor and is
still the only thing allowed to claim free space, so **no observation is
invented**. `fade` is floored at RAY_MIN_M 0.10 and only permits a cell to be
FORGOTTEN.

That is what makes it different from the fix written and REVERTED on
2026-08-23, which made the paint gate match the clear gate and blinded the
tank to anything tall at 0.15-0.36 m. Nothing here refuses a paint.

**The fade mask is not a blanket**, and this is the part that makes the
weaker claim sound. It is built from the same per-bearing ray stops, and near
returns are excluded from the anchor set, so a real object at 0.20 m that
BLOCKS the beam leaves its bearing bin with no anchor and is not faded. A
phantom lets the beam through and is. The geometry backs it: a beam reaching
1.5 m passes 0.20 m range at ~0.217 m of height, inside the sensing band,
exactly where a tall near obstacle would have stopped it.

> **The rule: when one gate is doing two jobs with different evidence
> requirements, the answer is usually two gates, not a different threshold.
> "This cell is free" and "stop remembering this cell" are not the same
> claim, and the reverted fix failed because it tried to serve both with one
> number.**

Measured on the real grid: a phantom at HIT_MAX falls below OCCUPIED_AT in 26
scans (2.6 s at 10 Hz); a real obstacle closing from the 0.32 m where a 7 cm
object goes blind to the 0.21 m swept radius takes 3.5 scans, so the memory
that matters outlasts the approach 7x. Cost 2.19 ms per 20,000-point scan.

**Closed loop, same room, same seed, same policy, phantom ring injected:**

```
                       path in 25 s   rotation     overshoot p90
   old single mask        0.29 m       1085 deg/m      60 deg
   two masks             4.35 m          94 deg/m      33 deg
   (no phantom at all)   4.29 m          98 deg/m      54 deg
```

0.29 m in 25 s at 1085 deg/m is the reported symptom exactly.

### 20.4 THE SECOND FIX: the pose is a quarter of a second late

`control_node_v3.POSE_LEAD_S = 0.26`, `--pose-lead`, and `0` restores the old
behaviour byte for byte. The policy and the planner now steer on a pose
advanced by its own measured lateness, using the encoder yaw rate.

Measured pose age **139 to 407 ms**, and the method matters more than the
number: `analyse_drive.py` section 4 cross-correlates the pose-differenced
yaw rate against obs 14 per segment and **rejects any peak sitting at the
edge of the sweep**, because a near-constant-rate spin correlates at every
lag. The three usable segments give 160 / 64 / 332 ms of lead; the two
spinning segments peak at the boundary with corr 0.73-0.76 and are thrown
out. Keeping them would have given 0.42 s.

> **The rule, and it is 13.6b again: a cross-correlation peak at the edge of
> its own sweep is not a measurement, it is the window. Print the whole curve
> and let the boundary case fail loudly.**

At W_MAX that lag is 30 deg of rotation the policy cannot see, against a
measured clean-map overshoot of 17 deg median. **And `model_1999` trained
with no pose lag at all** - the sim handed it the true pose plus 0.63 deg of
drift per episode, and 17.2's lag model was added AFTER this checkpoint was
trained. So predicting forward moves the robot TOWARD its training
distribution, not away from it.

The raw pose still feeds `grid.update`, `extract_rays` and
`safety.feed_pose`, and `_lead_pose`'s docstring says why for each: the cloud
was registered at the pose FAST-LIO reported, and the divergence check has to
see the raw stream or it launders the jumps it exists to catch.

**Closed loop, 0.26 s of lag injected with the pose and the cloud delayed
TOGETHER** (which is what FAST-LIO does), 4 near-replicate seeds:

```
                           goal 1 reached   path     rotation      overshoot
   no lag, no lead              yes        4.29 m   98/95 deg/m    18/39 deg
   lag 0.26, lead 0            1 of 4    2.46-4.60  119-135        28-34
   lag 0.26, lead 0.26         4 of 4    4.51-4.53  117-124        30-33
   no lag,   lead 0.26            -       4.25 m   98/89 deg/m    17/33 deg
```

**Report the negative result with the positive one.** The lag wedges the tank
in 3 of 4 runs and the lead restores arrival in 4 of 4 - but the lead does
NOT reduce per-crossing overshoot. So the lag is measured and real, and that
cancelling it improves driving is SUGGESTIVE rather than established.

The last row is the one that makes a single constant safe: leading by 0.26 s
against a source only ~40 ms stale lands exactly on the reference. The
measured age spans 139-407 ms and being wrong by +/-140 ms costs nothing
measurable. `sim_server.py` still sets its own lead to `0.5 / ODOM_HZ`,
because the lead should match the pose's actual age on the platform it runs
on, and there that age is known rather than measured.

### 20.5 obs 15/16 were describing a command that was not being applied

Sim's obs 15/16 are `dyn.cmd_v / cmd_w`, and nothing in sim sits between the
policy and the wheels. On the robot two things do, and both were invisible:

- **the node returns (0, 0) without calling `step()` at all** on no route, no
  goal, IDLE or MANUAL, so the EMA FREEZES mid-turn. 744 steps of `no_goal`
  in that drive, up to 8 s at a stretch, after which the policy resumed from
  a command it had issued one full spin earlier.
- `SafetyLayer.filter` strips forward motion when the arc is blocked and
  keeps the pivot, and zeroes both wheels on any watchdog.

`TankPolicyV3.set_command` now writes the APPLIED command back, called only
when `st.state != STATE_OK`. **Gated on purpose:** ordinary `cmd_to_wheels`
saturation is left alone because `TankDynamics.cmd_to_wheels` saturates
identically in sim while keeping `cmd_v`/`cmd_w` pre-saturation. Syncing
there would have OPENED the gap this closes - which is only knowable by
reading what the sim actually does, not by reasoning about what is "honest".

### 20.6 HIS HYPOTHESIS WAS THE RIGHT OBSERVATION AND THE WRONG MECHANISM

*"the turn command and the going straight command is being sent at the same
time"* - measured, no. Only 1-13% of steps command both v > 0.05 and
|w| > 1.0, and forward speed IS gated on heading error:

```
   |wp bearing|    0-15    15-45   45-90   90-135  135-180 deg
   mean v_cmd     +0.193  +0.190  +0.094  +0.004  +0.012
   driving on        83%     80%     39%      2%      1%
```

What he saw is that table's tolerance being wide: the tank commits forward
anywhere inside about 45 deg of error, and with a pose 0.26 s late it is
often further off than it believes. It finishes a spin pointing somewhere
arbitrary, reads a bearing that looks acceptable, and drives. Section 17.8's
answer on the action space stands unchanged.

### 20.7 NEW FILE: `analyse_drive.py`

```
/mnt/ssd/tank_venv/bin/python analyse_drive.py logs/drive_v3_<stamp>.jsonl
```

Five measurements, each carrying the control that makes it mean something:
map cage (with the same-place comparison), steering sign (split clean vs
caged), overshoot, pose lag (with the boundary guard), and whether forward
speed is gated on heading error at all.

It exists because four of this project's diagnoses have been log inferences
that a bench measurement later killed (16.7), and every one of them read an
aggregate without its control. This session's whole finding came out of a log
that had already been read twice - the data was never the problem.

### 20.7b THE STOP DISTANCE: 16.3 DECIDED 0.30 AND THE ROBOT RAN 0.25

Noticed while reading the two logs, and it is 18.1's shape exactly.
`safety.SafetyConfig.stop_distance` is 0.30 - that is 16.3's raise. But
`control_node_v3` builds `SafetyConfig(stop_distance=c["stop_distance"])`
from `RuntimeConfig` and **re-writes it from that snapshot every step**, and
`tank_api.RuntimeConfig.stop_distance` was still **0.25**. So the
`SafetyConfig` default is dead code, and every drive log since reads 0.25.

**And 16.3's own justification had since been retired.** It argued 0.30 from
"worst measured coast is 0.205 m", which is the FAST-LIO-lag figure 16.1
replaced with 0.0939 m. So the number was right and its reason was not.
Re-derived from the corrected coast:

```
   rays are cast from the SENSOR; the collision envelope's front face is
   0.5 * LENGTH_M - LIDAR_AHEAD_OF_CHASSIS_CENTRE_M = 0.0624 m ahead of it,
   so a forward ray reading R is R - 0.062 m of air in front of the bumper

   worst-case coast, STOPPING_DISTANCE_M x RAND_TAU_SCALE[1]      0.1315 m
   reaction over a 120 ms stale ray at V_MAX                      0.0372 m
   needed in front of the bumper                                  0.1686 m
   => minimum honest ray threshold                                0.2310 m

   0.25 leaves 19 mm.   0.30 leaves 69 mm.
```

**0.30 refuses nothing.** The forward arc is +/-45 deg, so a gap's frames
leave the arc before the tank is close enough to trip on them - 0.42 m for a
0.6 m gap, 0.64 m for a 0.9 m doorway. Nothing down to 0.6 m wide can trip
it. It also matches what the sensor can SEE: a 7 cm object is invisible
inside 0.32 m, so 0.30 fires about when a short obstacle first becomes
visible, and going lower spends visibility the tank does not have. And the
response is mild - safety.py case 5 removes the forward component and keeps
the pivot - so erring high costs a slower approach while erring low costs a
contact.

`RuntimeConfig.stop_distance` is now **0.30** with that derivation beside it,
and `verify_fixlists` 20.4 pins three things behaviourally: that the value
reaching the safety layer is RuntimeConfig's, that it clears the DERIVED
floor rather than a remembered one, and that the two defaults agree so
neither can drift alone.

### 20.9 THE FIRST DRIVE WITH THE FIX: THE CAGE IS GONE, THE OVERSHOOT IS NOT

`logs/drive_v3_2026-08-24_01-45-18.jsonl`, 106 s, `pose_lead_s` 0.26 and
`stop_distance` 0.3 both live. Pranav: the goal in front was driven in a
straight line, a goal behind it was reached, and a second goal behind it
failed - *"it over turned once and then kept over turning and driving the
wrong direction."*

**The cage is gone.** Nearest fan ray by encoder distance driven:

```
                    2026-08-23_23-35-45      2026-08-24_01-45-18
   baseline               1.30 m                   0.72 m
   worst after driving    0.10 m  (the floor)      0.30 m
   ratio                  13.0x                    2.4x
   deepest bin median     0.10 m, pinned there     0.30 m, no bin below it
```

0.10 m is `RAY_MIN_M`, the ray-march floor: a cell touching the sensor,
inside the chassis, where nothing real can be. **No bin in the new log goes
below 0.30 m**, which is 0.24 m off the bumper and exactly where a real
obstacle the tank drove up to would sit. `blocked` fired 102 steps of 4712
and `no_goal` 21, against 32% of AUTO before. The three AUTO legs read 51,
143 and 362 deg/m - the first two are normal driving.

**AND MY OWN TOOL OVER-CALLED THE RESIDUAL.** It read 2.4x and printed
"MEMORY, not geometry" about a drive whose cage had just been fixed. Driving
toward a wall legitimately reduces the nearest ray, so a baseline taken in
open floor against a worst taken next to something gives a ratio with no
fault in it. **DEPTH is the discriminator the ratio was missing**, and the
verdict now uses it: a median AT the march floor is unambiguous, a median at
0.30 m is not, and the section says NOT DECISIVE instead of guessing.

Recovery was considered as the discriminator and REJECTED: the ray median
recovers in the pre-fix logs too, because the tank turns and the fan points
at different cells while the immortal ones sit behind it. **Recovery of the
FAN does not prove recovery of the MAP.**

### 20.10 THE OVERSHOOT IS THE WHOLE CHAIN, AND THE POSE WAS A FIFTH OF IT

Measured clean-map overshoot in that drive: median 63 deg, p90 167. The
budget at the yaw rate the policy actually commands past 90 deg of heading
error (section 5: |w_cmd| 1.52-1.54):

```
   decision hold, S.POLICY_DT                 80 ms    7.0 deg    10%
   pose age measured THIS drive              167 ms   14.6 deg    21%
   command EMA spin-down, ~3 x tau           269 ms   23.6 deg    35%
   yaw coast after the command drops         261 ms   22.9 deg    34%
   TOTAL                                             68.1 deg
```

**68 deg predicted against 63 measured, and no single term dominates.** That
is why the pose lead did not move the per-crossing overshoot in the sim
sweep (20.4): it can only ever remove that 21%.

**So the remaining fault is not a bug, it is a POLICY that has not learned to
lead its turns against this chain.** 69% of the budget - the EMA and the
coast - was already in `model_1999`'s training. What was NOT was late
feedback: in its simulator obs 13/14 were the exact instantaneous true body
velocities and the pose was true-plus-drift, so it could time its
deceleration perfectly. On the robot obs 14 is ~75 ms old and the pose
160-330 ms, so the same learned lead fires late by exactly the amount it
cannot see.

**THERE IS NO GOOD CHEAP DEPLOYMENT LEVER, and this is worth writing down so
it is not re-attempted.** A raw yaw cap has to go below 1.24 rad/s to help
meaningfully, and `V_MAX / 1.24 = 0.25 m` is the arrival radius - which is
13.1's orbiting trap exactly. `speed_scale` scales the physical terms but
**preserves the loop-step ones by design** (that is what time dilation is
for), so `--speed 0.6` cuts the budget from 68 to 53 deg, a 22% gain, and
buys nothing structural. The four defects are modelled in the simulator as
of 17.13 and both gates are green (17.11, 17.12). **The retrain is the
answer, and it is now the only item in front of it.**

### 20.11 THE POSE AGE VARIES BY DRIVE, so the lead should not be a constant

```
   2026-08-23_23-35-45   pose age 273 to 330 ms   (84% watchdog_odom, sick loop)
   2026-08-24_01-45-18   pose age 160 to 174 ms   (states 97% ok, healthy loop)
```

A flat `POSE_LEAD_S` 0.26 under-leads on one and over-leads on the other.
The total is FAST-LIO's internal lag plus the odom ARRIVAL age, and only the
first is a constant - the second is measurable live, at every step.

**It was not made adaptive here, on purpose.** The split has never been
separated because the arrival age was never logged. It is now (`oage`), and
`analyse_drive.py` section 4 reports the split and the implied internal lag
whenever the field is present. Two or three logs agreeing on that remainder
turns `POSE_LEAD_S` into `internal + (now - t_odom)` from a measurement.
**Instrument first, then tune, or the new constant is just another guess** -
which is 20.1b's lesson applied before making the mistake instead of after.

Over-leading is measured benign (20.4's last row), so the current 0.26 is
safe on a healthy loop in the meantime.

### 20.13 THE EMPTY-ROOM CONTROL, TAKEN AT LAST - and it killed my hypothesis

19.7 item 1 has been open since the night `blind` was lowered: *"the entire
safety case for lowering blind was 'the tank does not return off itself', so
it needs the control."* Taken 2026-08-24, tank in clear floor, four captures
across both topics:

```
   inside 0.30 m slant:  0 points  (0.00% of the cloud)   x4
   first return of any kind in the band: 0.45 m horizontal
   closest return overall: 0.004-0.008 m at height +2.58 m  = the CEILING
```

**Every cell inside 0.45 m horizontal is empty on both topics.** So the
safety case for `blind` 0.10 is now MEASURED rather than assumed, and 19.7
item 1 is closed.

**AND THE OTHER HALF WAS TAKEN TOO**, which is what makes it a test rather
than an observation. Pranav then ran it again with an object inside 0.30 m
and it reported the object present, at the correct height band and range.
So:

```
   nothing there      ->  0 returns inside 0.30 m     no false positive
   object there       ->  returns, right height       no false negative
```

That is 16.12's rule applied to a sensing chain: **test that it passes on the
honest case as well as failing on the dishonest one.** A near-field check
that only ever saw an empty room would prove the returns were filtered, not
that they were correct. Section 19 established the `blind` fix by inference
from before-and-after counts; this is the same claim closed from both sides
by the operator.

**What it eliminates.** The near-field sensing is correct AND specific, so
the ring is not the sensor mis-reporting close range, and it is not the tank
seeing itself. By elimination the ring can only be cells painted while the
tank was ELSEWHERE, that the fade is failing to clear as it drives onto them.
That is a much smaller search space than it was this morning.

**AND IT KILLED THE HYPOTHESIS THIS RUN WAS TAKEN TO TEST.** The story was
that `SELF_RADIUS` 0.20 (the cloud self-filter, from the rotation centre) is
8 mm INSIDE `S.SWEPT_RADIUS_M` 0.2080, so the tank's own rear corners escape
the filter and paint themselves - and that `blind` 0.3 had been hiding it,
since returns inside 0.30 m were deleted upstream. The arithmetic is real,
the timing fit, and it explained every symptom: worse with ROTATION rather
than distance, a complete 360 deg ring, survival through a stop, and immunity
to the fade because +1.0 per scan beats a 0.98 decay.

**There are no returns there at all.** The 8 mm gap is real and nothing is in
it. The tank does not see itself.

That is the FIFTH log-or-reasoning inference on this project killed by a
bench measurement (15.9 killed three, 16.7 the fourth). The rule holds and it
was followed this time BEFORE anything was changed:

> **Do not move a constant on the strength of a story, however well the story
> fits. `SELF_RADIUS` would have gone 0.20 -> 0.22 on an argument, and the
> cost of being wrong is blinding the tank to real obstacles at exactly the
> range where it matters most. The measurement was two minutes.**

**What the control DOES leave standing**: the near cells cannot be painted
from a stationary tank's cloud, so they can only be painted when the tank was
ELSEWHERE and the cells were further away. That is the smear, and the open
question is why the fade does not clear it - see 20.14.

### 20.14 A SECOND THING THE CONTROL FOUND: the mount has drifted again

```
                              2026-08-23 (19.5b)      2026-08-24 (this run)
   mount tilt, live IMU        29.498 deg              28.929 deg
   vs tank_level_calib.json     0.221 deg apart         0.790 deg apart
   /cloud_registered floor,
     residual off level        0.19, 0.03 deg          1.56, 1.82 deg
```

`dump_near_field` raised it by itself: `** RESIDUAL FLOOR TILT 1.82 deg - the
level rotation is stale or wrong`. 19.5b established that this constant does
not drift on its own - the MOUNT moves - and that tightening the screw put it
back within 0.22 deg. It is now 0.79 deg off and the floor residual is ~10x
what it was straight after tightening.

**Go and check the screw again.** And this time treat a mount that has
loosened twice in two days as wanting a mechanical fix - threadlock, a lock
washer, something - rather than a third tightening. 12.2's structural fix
(`floor_plane.py` fitting a plane every scan) is what keeps absorbing this,
and it is still compensating rather than curing.

At 1.8 deg a point at 3 m is displaced 9.4 cm against a 28 cm band, so this
is not yet the 19.8 cm catastrophe of the loose case - but it is heading
back that way, and it is NOT the cage: the cage is a near-field effect and
the near field is measurably empty.

### 20.15 THE CURRICULUM WAS PROMOTING ~3 LEVELS PAST THE SKILL

Pranav, 2026-08-24: *"the tank ends up leveling up too quickly... i want it
to spend a little more time in each so it learns fully and not guess."*
Measured, and he is right.

The rule is one line in `tank_env_v2.py`:

```
   lv = (lv + (reached > 0) - bumped).clamp(0, N_LEVELS - 1)
```

**+1 for reaching ANY of 3-5 goals, -1 for bumping anything.** Those are
wildly unequal: reaching one goal happens in ~85% of episodes at every level,
while a whole 60 s episode without touching anything is hard. So promotion is
nearly free, and the level climbs until the BUMP RATE rises to meet it.

Where it parks, from the measured per-level bump rates (expert gate 17.11):

```
   rule                                  mean lv   time at 5-7   equil. bump
   current                                 5.43        73%          ~78%
   promote only on a CLEAN episode         4.41        44%          ~45%
   demote twice as hard                    4.84        57%          ~60%
```

**The cross-check is the strongest part**, because it is two completely
independent measurements:

```
   the curriculum said        mean_level 6.5     (model_1300 run, 15.1)
   frozen grading said        meets the contact bar at level 3,
                              MISSES it at 4     (model_1999, CLAUDE.md 18)
```

About three levels apart. CLAUDE.md 5 already warned that promote/demote
curricula equilibrate where success ~ failure and that mean_level is the
skill meter - but the DESIGNER chooses where that equilibrium sits, and this
one sits at a 78% bump rate. At that rate the gradient is dominated by
contact rather than progress, and 15.1 shows the symptom: at mean_level 6.5
the policy beat the scripted reflex on success and was **8 points WORSE on
contact**. It learned to collect goals despite hitting things.

### 20.16 THE FIX IS A CEILING, NOT A RE-TUNED FEEDBACK LAW

Pranav's call, and it is the better framing: *"first we perfect avoiding
obstacles in a room and new ones added. after that we can move onto the
moving obstacles... we can train ontop of the model we already perfected."*
And: *"i just dont want to complicate it too much."*

`train_v2.py --max_level N`, default 7 so nothing else moves.

**THE LEVELS ARE CUMULATIVE** (`world_gen`: each contains every level below),
so a cap is not "training on less":

```
   0  open room, perimeter walls          |
   1  + partition wall with a doorway     |  ALL OF THIS is in a
   2  + wall clutter, free-standing       |  level-4 room
   3  + concave corner / alcove           |
   4  + thin obstacles; doorway 0.9 -> 0.7 m
   ------------------------------------- the cap
   5  + DYNAMIC obstacles                 <- humans and the like
   6  + real obstacles MISSING from the map
   7  + phantom obstacles in the map
```

So `--max_level 4` drops the movers and the map lies, and keeps every static
feature. Note 6 and 7 inherit 5, so there is no way to get the map lies
without the movers - and they matter less than they look here anyway, because
`COLD_START_FRAC` is 1.0 and every episode already starts from an empty map
built by driving.

**And the ceiling fixes the over-promotion by itself, with the rule
untouched.** The fleet parks AT the ceiling, so the equilibrium bump rate
becomes level 4's ~22% instead of level 6's ~78%. One explicit number beats
a re-tuned feedback law: the promote/demote rule keeps working exactly as
written and there is nothing new to re-derive later.

`Curriculum / max_level` is logged every step, because a run that cannot say
what ceiling it trained under cannot be compared with one that had a
different ceiling - 17.3's `vsrc` lesson applied to the curriculum.

**THE TWO-PHASE PLAN:**

```
   phase 1   train_v2.py --num_envs 4096 --max_iterations 2000 --max_level 4
   phase 2   train_v2.py --num_envs 4096 --max_iterations 1000 \
                         --resume_ckpt <phase 1> --max_level 7
```

`--resume_ckpt` restores the optimizer too, and the noise floor removes the
collapsed-std resume hazard (section 5, run 1), so phase 2 is a supported
path rather than a hope.

### 20.12 `spot_check.py` - is this patch of floor clear enough to test on

The open-floor 180 only measures the heading loop if the policy is not ALSO
steering around furniture; otherwise avoidance and overshoot land in one
number and neither can be read. "Is there enough space" is a judgement call
by eye and a MEASUREMENT by sensor, and the sensor is the one that agrees
with what the policy sees.

```
./run_tank.sh          # no --drive, let it sit 15 s, Ctrl-C
/mnt/ssd/tank_venv/bin/python spot_check.py
```

Prints the nearest return per 30 deg sector from the last ~100 scans (the min
over a second or two, not one frame: a thin object is grazed about one scan
in four by `S.THIN_HIT_PROB`, so a single frame under-reports a chair leg by
design). One of its bars is anchored rather than chosen:

```
   >= 0.70 m   FINE - measured. The first AUTO leg of
               drive_v3_2026-08-24_01-45-18 drove a straight line at
               51 deg/m with the nearest return at 0.68-0.72 m.
   0.45-0.70   usable, but some of the heading error will be avoidance
   < 0.45 m    move. stop_distance is 0.30 m from the SENSOR so `blocked`
               fires mid-turn and strips the forward command, and under
               SWEPT_RADIUS_M + SENSOR_FORWARD_OFFSET_M = 0.27 m a pivot
               cannot clear it at all.
```

**And the goal does not have to be far.** A goal 1.2 m behind demands exactly
the same 180 deg of heading change as one 2 m behind, and needs much less
clear floor. The test is about the ANGLE, not the distance.

### 20.20 THE RING IS PHANTOM, PROVEN WITH GEOMETRY AND THE ENCODERS ALONE

`drive_v3_2026-08-24_02-20-43` is the drive after 20.9's fix. The cage came
back: nearest fan ray 0.68 m before 1 m driven, **0.10 m - the ray-march
floor - after 6 m**, and it held 0.15 m over 1073 steps while STOPPED.

The proof needs no sensor model and no threshold. Over the 53 s the tank
spent wedged at (-2.4, +1.9):

```
   total rotation                                    1103 deg (net +479)
   position spread                            74 x 91 cm, the whole time
   `blocked` steps                                     114 of 1450
   distinct cells called obstacles INSIDE the
     0.208 m swept radius                                       77
   of those, cells the CHASSIS RECTANGLE drove over
     during that same window                             57  (74%)
```

**A body cannot pivot through a solid object.** Two supporting measurements:
39.2% of near returns were inside the swept circle AT THE SAME INSTANT, and
2.2% were inside the chassis rectangle itself.

> **The rule: to prove a return is a phantom, do not argue about the sensor -
> show the robot was standing there. The chassis is the one instrument on
> this vehicle that cannot be wrong about occupancy.**

The first version of this test asked whether the chassis had EVER covered the
cell, over the whole drive, and got 89.2%. That number is nearly guaranteed
by construction: a tank rotating inside a 40 cm patch sweeps everything
within 0.6 m of it. Same-instant is the version that means anything.

**Pose slip is measured and is the likely painter, but is NOT established as
the dominant one.** Compared over 1 s windows (per-step is meaningless - odom
arrives at 12.5 Hz into a 50 Hz loop, the 15.8 trap), the pose NET
displacement exceeds the encoder PATH length in 30 windows, by up to 13 cm,
clustered in the rotation-heavy stretch just before the phantoms appear. Net
can never exceed path for honest motion, so that is unexplained motion.

### 20.21 THE FIX: `clear_swept`, and A FAILED EXPERIMENT BESIDE IT

**`OccupancyGridV2.clear_swept` claims the whole path the chassis swept since
the last call, at the CONTROL rate.** `clear_footprint` already made the
strongest claim the robot has - "the body is here, so nothing else is" - but
only about one pose, at the 10 Hz scan cadence. A tank pivoting at W_MAX
turns 11.5 deg between scans and its rear corner travels 4.2 cm, and that
sliver is where the ring lives. The claim needs no cloud, so there was never
a reason to make it at the scan rate. Cost measured at 0.1 ms per step.

Be honest about what sampling poses can do: it sub-samples, so a cell the
body only grazes with a corner tip for under one substep can still be missed.
Measured over a 30 deg pivot, 10% of such grazes survive even at 32
substeps. They are not the failure this exists for.

**AND A FIX THAT WAS WRITTEN, TESTED AND REVERTED THE SAME HOUR.** Recorded
because the measurement behind it is real and someone will find it again.

The measurement stands: a bearing bin with no anchor is never marched, and
OUTSIDE the live 200 deg FOV no bin ever has an anchor. Probed on the real
class - phantom at HIT_MAX, 60 scans, tank still - it decays normally at
every bearing inside +/-100 deg and sits at **exactly 5.00 at 110, 135, 180
and -135 deg, at EVERY range from 0.15 to 1.00 m**. Since the robot rotates,
every bearing eventually passes through that arc, so an occupied cell out
there is immortal. That is a one-way ratchet.

The fix was to march the blind bearings into the FADE mask, returning expired
cells to UNKNOWN rather than to free. **`test_retrain_fixes` section 9 killed
it within minutes.** The FOV gate on decay is itself a measured fix: before
it, "stare at a barrier, turn away, and at 4.7 s the planner routes straight
back through it." Fading the blind arc reinstates exactly that.

> **The error is CLAUDE.md 16.13 arriving for the second time: a rule does
> not have one job. "Do not fade what you cannot see" was judged only on the
> phantoms it preserves and never on the walls it exists to keep. Blindness
> cannot distinguish a phantom from a real wall behind the tank, so no
> threshold on it ever will.**

What DOES distinguish them is where the phantoms actually were - inside the
swept radius, on cells the body drove over - which is what `clear_swept`
targets, with no sensor model and no real information discarded. What still
bounds a genuine rear phantom is `clear_swept` plus recentring, which clears
anything leaving the 8 m window.

### 20.22 SOMETHING FINALLY WATCHES THE GEODESIC (16.11 item 3, closed)

`stall_watch.py`. `control_node_v3` has computed `plan.geodesic_m`, logged it
every step and shipped it to the console since the wavefront landed, and
nothing ever asked whether it was falling.

**Why the geodesic and not speed, position or contact.** The measured wedge
defeats all three: it was moving, so a speed test says fine; it was turning
1103 deg, so a yaw test says fine; `blocked` fired on 7.9% of steps, so a
contact test says fine. The only thing that had stopped happening was getting
closer to the goal THROUGH THE MAP.

**And the first version scored ZERO on that wedge.** It gated on the
commanded motion, and **930 of the 2288 AUTO steps were `no_goal`** - the
route kept vanishing, the command went to zero with it, and every one of
those steps reset the clock. The longest unbroken run of "finite geodesic and
actually driving" was 6.7 s, under the 8 s window.

> **A ROUTE THAT KEEPS DISAPPEARING IS THE STALL, not an excuse for one. It
> is what a map full of phantoms does to the planner, and gating the
> detector on "are the wheels turning" makes it blind to precisely the
> failure it was built for.**

The gate is now `wants_to_move` - there is a goal and it has not been reached
- which is about the TASK. A goal that was NEVER routable is still not a
stall: that is an unreachable goal, already reported and already stopped, and
backing up blindly would not help it.

Replayed through the real class:

```
   drive_v3_2026-08-24_02-20-43   6 stalls, 4 of them at the wedge
   drive_v3_2026-08-24_01-45-18   1 stall, near the end - where the
                                  operator reported it starting to overturn
   drive_v3_2026-08-23_20-26-18   7 stalls  (the pre-fix caged drive)
```

**The escape is deliberately timid, and the constraint that makes it so is
worth knowing: `safety.py` guards the FORWARD arc only, and the sensor is
blind over 157.5 deg behind.** A reverse is therefore unguarded by the safety
layer AND unobserved. It is bounded to 0.18 m - under `SWEPT_RADIUS_M`
0.2080, so a lying rear map means a touch rather than a crash - at 0.10 m/s,
with a 4 s deadline, then a 60 deg pivot. It refuses to reverse at all on a
VALID rear return inside 0.45 m, and goes anyway on an INVALID one, because
the rear returns to unknown seconds after the tank stops looking and refusing
on unknown would mean never escaping.

### 20.23 THE POSE LEAD IS TWO TERMS, AND ONLY ONE IS A CONSTANT

20.11 said instrument first, then tune. The instrument (`oage`) has now
produced data, so this is the tune.

```
   2026-08-23_23-35-45   total pose age 273-330 ms   84% watchdog_odom
   2026-08-24_01-45-18   total pose age 160-174 ms   states 97% ok
   2026-08-24_02-20-43   ARRIVAL age median 18 ms, p90 134, max 198
```

`POSE_LEAD_S` is now **0.24**, FAST-LIO's internal lag alone (0.26 measured
total minus the 18 ms median arrival age), and the node ADDS the arrival age
it measures at that step. **That is also the answer to "what if a read takes
300 ms" - a 300 ms arrival age produces a 300 ms larger lead by
construction**, with nobody choosing a number for it. Clamped at
`POSE_LEAD_CEILING_S` 0.5, and the `POSE_LEAD_MAX_RAD`/`_MAX_M` caps are now
priced against the CEILING rather than the nominal, or they would clip
exactly the stale-message case the dynamic term exists to serve.
`--pose-lead 0` still disables the whole correction byte for byte.

**A NEW INSTANCE OF THE 15.4 KILLER, caught before it shipped.** `_odom_age`
first used `time.monotonic()`. `SimSource` stamps `t_odom` with the tank's
SIM clock, so the difference would have been the loop's real-time deficit -
which only ever grows - pinning the lead at its ceiling and predicting half a
second ahead against a source with no lag at all. It now ages on
`self._clock`, the same clock the safety layer was given for the same reason.

> **The rule, third time: two clocks that get compared have to be the same
> clock. Every new field that ages a timestamp is a fresh chance to get it
> wrong, and nothing in the type system says which clock a float came from.**

### 20.24 THE LOOP IS INSTRUMENTED AT LAST (17.7, still open but measurable)

Every stage is timed and logged as `tms`: poll, grid, rays, world, sweep,
plan, policy, act, log, pub, and the loop step itself. About 3 us a step.

17.7 measured stalls recurring at ~6 Hz, lasting ~115 ms and eating 36-45% of
wall time, and could not say WHERE because nothing was timed. It also
DISPROVED the standing explanation - 16.11 item 2 blames replans, and replan
steps measured FASTER than average. `analyse_drive.py` section 6 reads the
breakdown, reports what dominates the slow steps, and reports the
UNACCOUNTED remainder separately, because a large remainder means the stall
is not in the stages at all. On a log without `tms` it says so rather than
inventing a breakdown.

The last pre-instrumentation figure, for comparison: median 15.7 ms, p95
140.1, max 190.8, **19.1% of steps over 40 ms**.

### 20.25 DETECTION WAS NEVER GATED AT 0.36 m

Asked directly, and worth pinning because the two numbers are constantly
confused. They have DIFFERENT ORIGINS as well as different jobs:

```
  SELF_RADIUS        0.20 m from the ROTATION CENTRE   may I PAINT this cell
  SENSOR_DEAD_ZONE_M 0.36 m from the SENSOR            may I call it FREE
```

Measured on the real grid - a solid object dead ahead, 12 scans, then read
the fan:

```
   range from sensor    0.12   0.15   0.20   0.25   0.30   0.35   0.40
   ray 24 reads         1.90   0.15   0.20   0.25   0.30   0.35   0.40
   cell painted           no    YES    YES    YES    YES    YES    YES
```

**Detection works from 0.143 m dead ahead** - the `SELF_RADIUS` floor
expressed from the sensor - and the ray reports the true range throughout.
0.36 has never blocked a detection; it blocks CLAIMING FREE SPACE, which is
the conservative direction. 19.7 item 3's point stands unchanged: 0.36 was
never a measurement, it is `0.3302/2 - 0.0575` off a chassis length 11.1
superseded. It is now much less urgent, since the 20.3 fade no longer waits
on it.

### 20.26 THIRTEEN BENCH SCRIPTS SENT YOU TO A RETIRED TREE

Found while answering "what is the command to run that". Every calibration
and measurement script's usage block said `cd /mnt/ssd/simTankJetson` and
`.venv/bin/python`, against the live `/mnt/ssd/Megatron` and
`/mnt/ssd/tank_venv`. `measure_yaw_align.py`, `measure_tilt.py`,
`characterize.py`, `verify_geometry.py` and nine others.

This is 15.3 item 4 (`run_tank.sh` pointing at `simTankJetson101`, whose
`SENSOR_DEAD_ZONE_M` is 0.15 and whose runtime still takes the world-frame
`req_heading`) and 18.1 (two stale checkpoint defaults) for the third time.
CLAUDE.md section 1 says commands are copy-pasted verbatim, so a stale one
either fails loudly or - far worse - runs the OLD tree's copy of the script
against the OLD tree's constants.

`verify_fixlists` 20.19 now parses every top-level script's docstring and
fails on either token. **It found five more the moment it was written**
(`measure_fall_tau.py`, `measure_floor.py`, `motor_calibrate.py`,
`motor_drive_test.py`, `run_all_tests.py`), which is the whole argument for
making it a check instead of a careful afternoon.

### 20.8 VERIFIED, AND WHAT IS NOT

Green: `run_all_tests.py` 10 passed, `verify_fixlists.py` **102/102** (18 new
behavioural checks in section 20), all 5 `sim/tests`, `test_map_hygiene`,
`test_floor_plane`, `test_retrain_fixes`, `test_runtime_v3`,
`test_runtime_v2` 26/26. Plus the four fade-mask properties on the real grid
and the closed-loop drives above.

**IT HAS NOW BEEN DRIVEN - see 20.9.** The map fix holds: the cage went from
13.0x pinned at the 0.10 m ray-march floor to 2.4x with no bin below 0.30 m,
and the first two goals of that drive were driven properly. What survived is
the heading overshoot, which 20.10 budgets to 68 deg against 63 measured,
with the pose lag as only 21% of it.

**AND THE NEXT DRIVE CAGED AGAIN, WHICH 20.20 TO 20.26 ANSWER.** The ring is
now PROVEN phantom with geometry and the encoders alone - 57 of the 77 cells
the tank called obstacles inside its own swept radius were cells its chassis
had driven over, while it rotated 1103 deg without being in contact.
`clear_swept` is the fix; a blind-arc fade was written, tested, and reverted
the same hour (20.21). `stall_watch.py` closes 16.11 item 3, the pose lead is
adaptive (20.23), and every loop stage is timed (20.24).

Green after all of it: `run_all_tests.py` **11 passed**,
`verify_fixlists.py` **121/121**, all 5 `sim/tests`, `test_map_hygiene`,
`test_floor_plane`, `test_retrain_fixes`, `test_runtime_v3`,
`test_runtime_v2`, plus closed-loop drives through the real node arriving at
112-115 deg/m on two seeds. **NOT driven on hardware since.**

**THE RETRAIN IS NOW THE ANSWER AND IT IS THE ONLY ITEM IN FRONT OF IT.**
Both gates are green (17.11, 17.12), all four defects are modelled as of
17.13, and 20.10 shows there is no cheap deployment lever left to try. Push
before starting it - Colab trains from the repo.

Still worth doing first, and it is two minutes: **the open-floor 180 that
19.1b asked for**, nothing within two metres. With the cage gone that now
isolates the heading loop cleanly, and it is the measurement the retrained
policy will be graded against.

`--speed` stays 1.0, `--max-wheel` at or below 8.18.

---

## 21. THE RETRAIN LANDED, AND THE PLANNER OWNS THE CONTROL THREAD (2026-08-24)

### 21.0 THE SHORT VERSION

`checkpoints/2026-08-24_10-37-12/model_3000.pt` is the current policy and it
is the best this project has produced **in simulation**: 2.54 yaw sign
changes per metre against 4.55 for `model_1999`, level 3 clearing both bars
by a wide margin.

**It still overturns on the tank.** And the first drive log ever taken with
per-stage loop timing says why the sim cannot see it:

```
   THE PLANNER, which runs ON the control thread
     476 replans, median 99.7 ms each, 6.8 Hz
     blocking AUTO for 46.9 s of 70.4 s  =  67% OF THE TIME IT WAS DRIVING
     at W_MAX that is 11 deg per replan on a command the policy did not choose
```

**Two thirds of every autonomous second is spent inside `_replan` with the
wheels holding their last command.** The simulator plans instantaneously, so
none of this is in any policy's training distribution. **The fix is a
deployment change and needs no retrain. It is not yet written.**

### 21.1 THE RETRAIN: phase 1, static rooms, level-4 ceiling

3000 iterations at 4096 envs with `--max_level 4` - CLAUDE.md 20.16's phase
1. `actor.0.weight` is (128, 258), `iter` 3000, and `git/Megatron.diff`
records a clean tree at the training commit, so 15.11's provenance fix is
working and no future session has to count reward tags.

**It converged at about iteration 1800, and the ceiling is why.**

```
   iter    mean_level   progress   mean_reward
    300      3.66        0.0218       -34.2      <- ceiling nearly reached
    600      3.95        0.1008       +40.9
   1200      3.97        0.1670       +71.7
   1800      3.98        0.1706       +81.2
   2100      3.98        0.1669       +84.3      <- flat from here
   3000      3.98        0.1761       +82.4
```

The curriculum saturated the cap in a fifth of the run; everything after
~600 was pure level-4 refinement, and everything after ~1800 bought nothing
measurable. **Budget ~1500 iterations for phase 2, not 5000.**

**What the ceiling bought, against the last comparable run** (`model_1300`
at its own iterations 1200-1319, section 15.1):

```
                    model_1300     model_3000
   mean_level          6.54           3.98   (capped)
   success            57.2%          ~88%
   bump               77.0%          ~17%
   goals/episode       2.67           ~3.3
   mean reward         -6.2           ~+85
```

20.15 predicted a level-4 ceiling would settle the equilibrium bump rate near
22% instead of 78%. Measured **~17%**, better than predicted, with success
going the other way at the same time. That is the whole argument for the cap
confirmed: the old curriculum was buying `mean_level` by paying in contact.

### 21.2 THE GRADING - one bar missed, and the smoothness is the story

200 episodes, curriculum frozen, deterministic mean action:

```
                        bar    model_1300  model_1999  model_3000
   L3 goals:contacts    3.0       11.91       17.91       33.43
   L3 touching         <10%       12.5%        8.0%        5.5%
   L3 success             -       85.0%         78%       96.5%
   L4 goals:contacts    2.5           -        6.00       12.30
   L4 touching         <10%           -       20.5%       13.5%   <- MISSES
   L3 yaw flips/m         -        3.11        4.55        2.54
   L3 min clearance p5    -       0.009           -       0.026
```

**THE HEADLINE IS THE DITHER METER.** 2.54 yaw sign changes per metre is the
lowest recorded on this task, and it is the number section 17 was written
about - `model_1999` came out WORSE than `model_1300` on it (4.55 against
3.11), which is what prompted `W_YAW_RATE` in the first place. 17.4 argued a
LINEAR `|dw|` penalty would bite where the quadratic form measured 1540x too
small and the flat per-flip form made dithering 37% worse. It did. Supporting
it: min clearance p5 went 0.009 -> 0.026 m, and 67.6% of arrivals decelerate
over the final 0.5 m, so the braking teacher is working rather than flooring
it (12.3).

**Level 4 touching is 13.5% against a 10% bar**, down from 20.5%. Level 4 is
where THIN obstacles switch on, and `S.THIN_HIT_PROB` 0.25 shows a chair leg
on one scan in four, so part of that residual is the sensor model rather than
the policy. How much is **not measured** - do not assume 13.5% is at the
floor, and do not assume it is not.

### 21.3 IT STILL OVERTURNS, and that is the useful result

`logs/drive_v3_2026-08-24_14-34-47.jsonl`, checkpoint confirmed from the log
as `model_3000`, `vel source encoder`, `pose lead 0.24`, `speed 1.0`,
`i2c` counters all zero.

```
   AUTO   20.9-31.5  s    431 deg over 2.22 m  (194 deg/m)  net 1.66 m
   AUTO   34.6-68.8  s   1969 deg over 5.44 m  (362 deg/m)  net 0.45 m
   AUTO  116.5-122.2 s    124 deg over 0.58 m  (212 deg/m)  net 0.20 m
   AUTO  134.8-154.4 s   1224 deg over 2.79 m  (439 deg/m)  net 0.27 m

   overshoot, CLEAN map:  13 crossings, median 105 deg, p90 177, max 179
```

That is the same or worse than `model_1999`'s drives. **A policy measuring
2.54 flips/m in sim and 439 deg/m on carpet is not a policy problem** - it is
a sim/real gap, and it localises the search.

**Two suspects were eliminated by this log, which is progress:**

- **THE MAP IS CLEAN.** Baseline 0.62 m, worst median 0.17 m, no walk down to
  the 0.10 m ray-march floor, and `blocked` fired on **30 of 40100 steps**
  (0.07%) against 32% of AUTO before. `clear_swept` (20.21) is holding. The
  cage is not what is turning the tank.
- **THE POSE LAG IS IN-DISTRIBUTION.** Measured 152 to 381 ms over four
  usable segments (none at the sweep boundary), with FAST-LIO's internal
  share about 254 ms against `POSE_LEAD_S` 0.24. The sim trains
  `POSE_LAG_STEPS_RANGE` 40 to 400 ms, so the measured value sits inside what
  `model_3000` learned against.

**Also in that log, and not a driving fault: FAST-LIO died.** 28724 of 40100
steps are `watchdog_odom` (72%). The AUTO legs all precede it, so the driving
analysis stands, but the estimator quit and nobody noticed at the time.

### 21.4 A TENTH SILENT KILLER: the planner owns the control thread

`WAYPOINT_EVERY = 5` asks for a replan every 5 steps - 10 Hz, "matches
sim/tank_task.py". Each replan costs **99.7 ms median**, which IS five loop
steps at 20 ms. The loop physically cannot keep up, so it settles at 6.8 Hz
and spends most of its life inside `_replan`:

```
   replans                476
   each one costs         median 99.7 ms   p95 106.2   max 116.3
   in AUTO                476 over 70.4 s = 6.8 Hz
   blocking AUTO for      46.9 s of 70.4 s = 67%
   loop step overall      median 20.0 ms, p95 25.0, max 161.5
```

While `_replan` runs, the policy is not deciding, the wheels hold their last
command, and **the board holds a command forever - no timeout, no deadman**
(16.12). At W_MAX that is 11 deg of rotation per replan that the policy never
chose, 6.8 times a second.

It has every property of the other nine: plausible output, no error, no log
line, and nothing in the stack could observe it until `tms` was added. It
also **inflates the 20.10 overshoot budget from 68 deg to roughly 79**,
against 105 measured here.

> **The rule: a planner on the control thread is not a slow planner, it is a
> POLICY THAT IS NOT RUNNING. The simulator plans in zero time, so every
> millisecond the real one takes is time the policy has never trained
> against - and it is spent with the wheels latched.**

**BE HONEST ABOUT THE STRENGTH OF THIS.** It is the best-evidenced
overshoot candidate this project has had, it is measured rather than
inferred, and it is a genuine defect regardless of whether it is the whole
story. It is NOT proven to be the whole cause. Five hypotheses have already
been killed here by a measurement after a log pointed the wrong way (15.9
killed three, 16.7 a fourth, 20.13 a fifth). Fix it, drive again, and
re-measure before declaring victory.

### 21.5 IT ALSO OVERTURNS 17.7, AND THE RULE IS THE OLD ONE

16.11 item 2 blamed replans for the loop stalls. **17.7 measured replan STEPS
as FASTER than average (p95 39-40 ms against 108-130) and rejected it**,
concluding the stalls "cannot be settled from [the logs] - it needs one
instrumented run".

17.7 was right that it needed an instrumented run and wrong in its
conclusion. With per-stage timing, `plan` is **93% of the work on every slow
step**. The earlier inference compared whole-step durations without being
able to see inside a step.

> **This is 16.7's rule for the sixth time, one level further out: a drive
> log tells you SOMETHING is wrong, not WHAT. That applies to the diagnosis
> that CLEARS a suspect exactly as much as to the one that convicts it -
> 17.7's rejection has stood as fact for a day and sent this session looking
> elsewhere.**

### 21.6 TWO MORE BUGS IN `analyse_drive.py`, both mine, both found by absurdity

Recorded because 20.1b already logged three of these and the pattern has not
stopped.

- **The loop rows were 1000x wrong.** `_stage_ms()` already converts every
  stage to milliseconds, INCLUDING `loop`, and section 6 multiplied it by
  1000 again - reporting a 20 ms control loop as **20000 ms** and an
  unaccounted remainder of **20 seconds**. It printed without complaint. The
  tell was only that a 50 Hz loop cannot take 20 s a step.
- **The odom arrival age was averaged over a dead estimator.** `oage` is
  `now - t_odom`, so once FAST-LIO stops publishing it grows without bound.
  On a log that is 72% `watchdog_odom` it reported a median arrival age of
  **174 SECONDS**, then subtracted it and recommended a **negative**
  `POSE_LEAD_S` of -173 s. Same defect as 20.1b item 3: a statistic computed
  over the steps where the thing being measured was not running.

Both now fixed; the second prints how many steps it excluded.

### 21.7 WHAT TO DO NEXT, in order

1. **MOVE PLANNING OFF THE CONTROL THREAD.** This is the whole item. No
   retrain, no GPU. The argument is not merely speed: in sim the plan
   refreshes every 100 ms at zero control cost, so a background planner
   makes the robot MORE like the simulator, not less. Today it gets a plan
   every 147 ms AND pays 100 ms of control time for it.

   `_replan` calls `wp.build_field` (which renders `world.codes()` over the
   whole map and downsamples) then `wp.plan_to`. The map grows as the tank
   explores, so this gets worse with time. Thread it against a SNAPSHOT so
   the control thread only ever blocks for the copy. **Build it switchable
   so one drive can A/B it** - a flag that runs the planner inline exactly as
   now.

2. **Drive again and re-measure.** `analyse_drive.py` section 6 will say
   whether the block is gone; section 3 will say whether the overshoot
   followed it. Prefer the **open-floor 180** that 19.1b asked for and which
   has STILL never been taken: nothing within two metres, `spot_check.py` to
   confirm >= 0.70 m in every sector, then a goal ~1.2 m BEHIND the tank.
   That isolates the heading loop from obstacle avoidance, which no drive on
   this robot has ever done.

3. **Why did FAST-LIO die?** 72% of that log is `watchdog_odom`. It has now
   happened on two long drives (this one and 2026-08-23_23-35-45, 84%).

4. **`POSE_LEAD_S` can be fitted properly** once two or three logs agree on
   the arrival-age split. This log says FAST-LIO's internal lag is ~254 ms
   against the 240 ms currently typed - close, so this is a refinement, not a
   fault.

5. Level 4 touching at 13.5%. Do NOT reach for more phase-1 iterations: the
   run was converged from ~1800. Measure how much of it is `THIN_HIT_PROB`
   first.

6. Phase 2 (`--max_level 7`, movers and map lies) is unchanged and waiting,
   ~1500 iterations. It is NOT the answer to the overturning.

**Hardware items, none of which gate anything above:** the LiDAR mount had
drifted again as of 20.14 and wants threadlock rather than a third tightening;
`measure_yaw_align.py` is unverified since the last tightening; the I2C
harness still wants reseating even though this drive's `i2c` counters are
clean.

### 21.8 VERIFIED, AND WHAT IS NOT

Green: `run_all_tests.py` **11 passed**, `verify_fixlists.py` **121/121**,
all 5 `sim/tests`, `test_map_hygiene`, `test_floor_plane`,
`test_retrain_fixes`, `test_runtime_v2`, `test_runtime_v3`,
`tests/test_stall_watch` (new). `model_3000` verified to LOAD through
`TankPolicyV3` from the deployed default, not merely to exist.

**All three checkpoint defaults are on `model_3000`** - `control_node_v3.py`,
`sim_server.py`, `run_tank.sh` - which is 18.1's lesson: a stale checkpoint
name is still a VALID name and loads `strict=True` without complaint, because
the superseded model is also 258-dim. Read the checkpoint back from line 2 of
the drive log rather than trusting the launcher.

**The nine pre-v3 checkpoints were deleted** on instruction (superseded by
11.7). `control_node_v2.DEFAULT_CKPT` still names one and is annotated
rather than edited: that node is KEPT because `control_node_v3` imports
`Ros2SourceV2` from it, but running it directly now fails on the missing
file. The blobs remain in git history.

NOT verified:

- **THE PLANNER FIX DOES NOT EXIST.** Everything in 21.4 is a measurement,
  not a change.
- **`stall_watch.py` has never fired on hardware.** It is pinned by unit
  tests and by replay against three real logs, but no armed drive has
  triggered an escape.
- **The open-floor 180 has still never been taken.**


---

## 22. THE LOW CHANNEL WAS READING THE FLOOR (2026-08-24 evening)

Pranav drove `model_3000` and reported it is WORSE than `model_1999`: it
overturns, and it now does so **even for a goal in a straight line in front**.
That last clause is the one that mattered, because it is fatal to every
standing hypothesis - at a heading error of zero there is nothing for a pose
lag, a planner block or a yaw-gain error to act on.

### 22.0 THE SHORT VERSION

**Fifty of the 258 observation dimensions - the LOW-obstacle channel - are a
CONSTANT in training and a permanent, all-around, near-field hazard field on
the robot. The robot's low channel is reading the FLOOR.**

```
   fan LOW readings          SIMULATOR (levels 0-4)      REAL ROBOT (AUTO)
   reporting "nothing"            97.3%                       17.7%
   below 1.0 m                     1.7%                       76.2%
   below 0.5 m                     0.7%                       43.1%
   median                          1.5 m (the max)            0.525 m
```

Closed loop, open floor, goal 2.0 m STRAIGHT AHEAD, same policy, same
timing, same everything - **only this channel changed**:

```
                                    total rotation      deg per metre
   low channel silent (as trained)        15 deg              8
   low channel as the robot sends it     169 deg             71     11x
```

**That 11x is the BEST-CASE construction and must not be quoted alone.** An
independent replication reproduced it closely in its own from-scratch
open-floor loop (12 deg against 185) and then measured the effect in the
REAL `TankTask` across 5 levels, 3 seeds and 15 of 15 cells, where it is
**2.3 to 2.5x more rotation per metre**. Both are true: the open floor is
where the channel has nothing to compete with, and a cluttered room is
where it has plenty. The honest range is 2.3x in a real room to 11x on the
open floor the operator was actually testing on.

**AND IT CANNOT BE THE WHOLE STORY, BY ITS OWN EVIDENCE.** `model_1999`
barely responds to the phantom field (52 -> 53 deg on the same test) and
`model_1999` overturned too. So the low channel explains why `model_3000`
is WORSE and why an open-floor straight-line goal fails now - it does NOT
explain the overturning that predates it. At least one other cause is
still out there, and 22.7 items 2 and 4 are where to look.

**And it is why the retrain made it worse.** On the same test `model_1999`
goes 52 -> 53 deg and barely notices. `model_3000` has a heading loop
**2.17x stiffer** (22.4), so it reacts 11x harder to the same phantom field.
The retrain did not break the policy; it sharpened a policy that is being
fed a lie.

**FIXED, no retrain needed.** `ray_extractor_v2` now gates the low band and
ships it OFF; `sim/tank_spec_sim.LOW_CHANNEL_ENABLED` matches, so the two
sides cannot drift apart again. `verify_fixlists` 125/125,
`run_all_tests` 12/12, all 5 `sim/tests`.

### 22.1 THE MECHANISM, in three lines of code

`ray_extractor_v2._accumulate_low` kept every return with:

```python
   keep = (z > 0.0) & (z < self.z_min)          # z_min = BAND_Z_MIN = 0.07
```

**The floor plane is fitted to z = 0 every scan** (12.2's structural fix,
which is right and stays). So that band's floor sat at the exact CENTRE of
the floor's own noise distribution and **half of every floor return landed
in it**. One scan one vote, `OCCUPIED_AT` 3.0, and three scans later the
whole visible floor is a confirmed low obstacle.

The measured floor RMS on this robot is **0.023 m** - it is written in
`floor_plane.RANSAC_TOL_M`'s own comment and has been there since August 19.
The band's floor was one sigma below it.

Measured on the real extractor with a synthetic EMPTY room, flat floor,
nothing else in it, no tilt:

```
   floor noise    fan rays reporting a low obstacle    median reading
      0 mm                    0.0%                        nothing
      5 mm                  100.0%                        0.300 m
     15 mm                  100.0%                        0.300 m
```

**Five millimetres is enough.** The real sensor's own range noise is 14.5 mm
(`S.RAY_NOISE_STD_M`) before the floor fit's residual is added.

### 22.2 THE PROOF IT IS THE FLOOR AND NOT PRANAV'S ROOM

Six independent readings off the real drive logs, and each one on its own
rules out furniture:

```
   fires on 80-96% of all fan readings              a room is not that full
   fires on 98-100% of the DEAD-AHEAD rays          a permanent feature
   mode of the distribution 0.42-0.55 m             19.5 and 20.13 measured
                                                    the floor first returning
                                                    at 0.40-0.45 m
   keeps firing with the tank PARKED (84%)          it is not being approached
   31-45% of firings have no band return            open floor called a hazard
     within 1.5 m; 14% have the band at its
     3.0 m maximum, i.e. genuinely open floor
   nearer than the band return on 74% of cases      always between the tank
     (median 0.52 m vs 1.20 m)                      and the real wall
```

The per-ray fire rate is 0.98-1.00 across the centre of the fan and falls
only at the EDGES (0.21-0.46), which is exactly where a 32 deg downward
mount's floor coverage thins. Nothing about that shape is furniture.

> **The rule: a channel that fires on 98% of its dead-ahead rays and keeps
> firing with the robot PARKED is not detecting anything. The parked control
> costs nothing and it is decisive - it is 20.1's same-place test applied to
> a sensor channel instead of a map.**

### 22.3 WHY IT SURVIVED, and it is a new SHAPE of the old failure

CLAUDE.md 12.3's rule is "a term that reads -0.0000 is not behaving, it is
not measuring". This is that rule **inverted**: a channel that reads nothing
in TRAINING and shouts on the ROBOT. Both are the same instruction - measure
the actual distribution - and only one half of it had ever been run.

Three reasons nobody caught it:

- **The simulator has no floor.** `world_gen.low_visible()` returns only the
  low boxes the generator placed, so there is no surface for the fault to
  appear on. The sim could not have shown it however long it ran.
- **Every existing low-channel test builds its scene out of explicit
  obstacles**, which is a world the fault cannot exist in. No test had ever
  handed this module a FLOOR. That is 14.1's rule one level out: a
  unit-circle assertion does not test a frame, and an obstacle test does not
  test an empty room.
- **`test_runtime_v3`'s 3e-8 parity contract does not cover it.** It feeds
  the deployment twin the SIM's own rays, valid and low arrays, so it pins
  the observation BUILDER and never the two things that produce the
  observation. Two implementations agreeing on arithmetic says nothing about
  them being fed the same distribution.

> **The rule: parity between a simulator and a robot is not a property of
> the code that builds the observation. It is a property of the NUMBERS in
> it. Print the distribution of every channel from a real log beside the
> same channel from a rollout, and look at the two columns. It took one
> table to find this and the table had never been made.**

### 22.4 THE RETRAIN DOUBLED THE HEADING GAIN, which is why it got worse

Measured by replaying `logs/drive_v3_2026-08-24_01-45-18.jsonl` through both
networks. **The replay is validated**: rebuilding the observation from the
log and running `model_1999` reproduces the log's own commands to a median
|cmd_w| error of 0.031 rad/s against a median command of 0.55, and 0.0018
m/s on cmd_v. So this is an instrument, not an argument.

On byte-identical REAL observations:

```
                              model_1999    model_3000
   mean |cmd_w|                  0.773        1.258      1.63x
   steps commanding |w| > 1       30.3%        63.5%
   mean cmd_v                     0.154        0.155     unchanged
```

And the control law itself, on open floor:

```
   proportional gain d(w_target)/d(bearing)      1.005       1.709
   self-feedback    d(w_target)/d(cmd_w)         0.254       0.424
   EFFECTIVE steady gain  Kp/(1-Kc)              1.35        2.97     2.2x
   damping          d(w_target)/d(w_measured)   -0.194      -0.196   unchanged
```

**The retrain more than doubled the proportional gain and left the damping
where it was.** An ablation on the real observations puts the whole change in
one place: the waypoint block's influence on the yaw command went 0.430 ->
0.933 rms, a factor of 2.17, while the ray channels went slightly DOWN.

That is not a defect by itself - with a clean input `model_3000` is the
better policy, and with the low channel silenced it drives the straight-ahead
goal in 15 deg of rotation against `model_1999`'s 52. A stiffer loop is only
dangerous when the input is lying, which is exactly the situation it was
deployed into.

### 22.5 WHAT WAS ELIMINATED, and these were the leading suspects

All three were killed by controlled experiment, not by argument. Recording
them so they are not re-chased.

**THE LOOP TIMING AND THE PLANNER BLOCK ARE NOT THE CAUSE OF THIS.** A
closed-loop heading test - the real policy, the real `TankDynamics`, an open
floor, the measured robot cycle of one 138.6 ms replan iteration plus four
of 3.5-9.1 ms - is STABLE for both checkpoints at every goal:

```
   goal straight ahead 2.0 m          model_1999   model_3000
     SIM contract, 50 Hz, 12.5 Hz decisions    28 deg/m      9 deg/m
     ROBOT as measured, 6.1 Hz decisions       28            8
     ROBOT with the block removed              25            8
```

Overshoot is 0.0 deg in every one of those rows. **21.4's finding is real
and worth fixing - the decision rate really is 6.1 Hz against a trained 12.5,
and the board really does hold one command for 82% of every cycle - but it
is not what makes the tank spin.** 21.4 says so itself: "it is NOT proven to
be the whole story". It is now measured not to be.

**THE POSE LEAD IS FINE AND MUST STAY ON.** The double-compensation is real
and measured - the sim trains a pose 40-400 ms late, the lead leaves the
robot's at 25-27 ms - but its sign is UNDERSHOOT (+12 to +17 deg at
w = 1.5 rad/s), and a sim sweep with the lag pinned is monotone in the other
direction for both checkpoints: `model_3000` scores 10.3 deg median overshoot
and 1.80 flips/m at zero lag against 17.8 and 2.12 at 400 ms. **`--pose-lead 0`
would make it worse.** And a straight-ahead goal has w ~ 0, so the whole
`w x tau` term vanishes and the hypothesis cannot explain the reported
symptom at all.

**THE WAYPOINT STREAM IS SOUND.** Measured over 534 refreshes in AUTO: the
unexplained bearing jump is 0.8-1.6 deg median, 6.7-9.3 deg p90, ZERO jumps
above 60 deg, and wp0 never collapses toward the robot (min 0.29 m against a
0.5 m lookahead). It agrees with the goal bearing to 0.6-3.1 deg median. The
sim's own stream is noisier.

**THE PLANT IS RIGHT.** Feeding the logged wheel commands into the sim's own
`TankDynamics` and comparing against FAST-LIO: the real tank rotates
0.77-0.87x of what the sim predicts, i.e. an effective yaw gain inside
`RAND_YAW_GAIN` (0.8, 1.25). The sim does not think the tank turns less than
it does.

### 22.6 THE FIX, and what it can and cannot do

`ray_extractor_v2`:

- **`LOW_Z_MIN_M = 0.050`**, not 0.0. That is 2.17 sigma of the measured
  0.023 m floor RMS. **One seed is not a measurement** and it caught this
  one: the first value tried, 0.045 (1.96 sigma), reads 0.0% on a single
  draw and fires on 5 of 12 seeds.
- **`LOW_MIN_POINTS = 3`**, not 1. `hit = flat > 0` accepted a single
  return, and with ~20k points per cloud a 2 sigma tail paints everywhere.
  A real 5 cm object puts many returns in one 5 cm cell.
- **`LOW_ENABLED_DEFAULT = False`**, with `--low-channel` to turn it on.

Swept over 12 seeds, gate 50 mm and 3 points, against what each setting can
still see:

```
   floor RMS   tilt    worst   mean   seeds firing
     20 mm     0.0      0%     0.0%      0 of 12
     23 mm     0.0      0%     0.0%      0 of 12    <- the MEASURED value
     26 mm     0.0      6%     0.5%      1 of 12
     30 mm     0.0     40%    31.5%     12 of 12
     23 mm     0.9      0%     0.0%      0 of 12
     23 mm     1.8     32%    21.0%     12 of 12
     23 mm     3.0     96%    84.7%     12 of 12
```

**THE GATE IS NECESSARY AND NOT SUFFICIENT, and that is why the channel
ships OFF rather than merely re-tuned.** Two reasons, both measured:

1. **The mount tilt breaks it.** 20.14 measured the residual at 1.56-1.82
   deg on 2026-08-24, and at 1.8 deg the floor genuinely climbs 4.7 cm over
   1.5 m - no threshold inside a 7 cm band can reject that. At 0.9 deg the
   gate is clean. So the mount must be under about 1 deg first, which is
   MECHANICAL. 20.14 already asks for threadlock rather than a third
   tightening; this is the second thing waiting on it.
2. **The usable window is 20 mm wide.** Above the floor's noise is 0.050 m,
   below the main band's floor is 0.070 m. Ground clearance is 0.033 m, so
   **obstacles between 33 and 50 mm stop the tank and are invisible to BOTH
   channels.** That gap is not closable by moving a threshold; it needs a
   better floor estimate.

**Turning the channel off loses nothing that currently works.** At the
shipped setting it did not detect real low obstacles either - the phantom
floor at 0.30 m is always nearer than the object, so the nearest-hit
extractor returned the floor every time. The channel had no detection value
and a large cost. Off is a strict improvement.

`sim/tank_spec_sim.LOW_CHANNEL_ENABLED = False` mirrors it, because a policy
trained against a channel the robot does not send is this same fault with
the sign flipped. They cannot be a shared import - `ray_extractor_v2` has to
load on the Jetson without the sim package - so `verify_fixlists` 21.9
asserts the pair agrees instead.

`tests/test_low_channel.py` (new, in `run_all_tests`) pins all of it, and
group 1 is the test that would have caught it: **an EMPTY ROOM must give an
EMPTY CHANNEL.**

### 22.7 WHAT IS STILL OPEN, in the order it is worth doing

1. **DRIVE IT.** No hardware has been touched. The one command:

   ```
   cd /mnt/ssd/Megatron && ./run_tank.sh
   ```

   The banner now prints `LOW CHAN  : OFF` and the drive log's `config`
   event carries `low_channel`, so a log can say which observation contract
   it ran under - 17.3's `vsrc` lesson, and the reason this fault went
   unnoticed for two weeks.

   **Take the open-floor 180 first** (19.1b asked for it, 20.12 built
   `spot_check.py` for it, and it has still never been taken). Nothing
   within two metres, `spot_check.py` reporting >= 0.70 m in every sector,
   then a goal about 1.2 m BEHIND the tank. That isolates the heading loop,
   which no drive on this robot has ever done.

2. **Move the planner off the control thread** (21.7 item 1). Still real,
   still worth it, now known NOT to be the spin: the decision rate is 6.1 Hz
   against a trained 12.5 and the board latches one command for 82% of every
   cycle. Cheapest version is not a thread at all - **91-98% of `_replan` is
   `wp.build_field`, and the descent that must stay anchored to the robot is
   0.4-1.4 ms.** The sim rebuilds its field every 1.92 s and descends at
   10 Hz; the robot rebuilds it every 163 ms. Cache the field, re-descend
   every 5 steps, and the robot becomes MORE like the simulator.

3. **Fix the LiDAR mount properly.** Threadlock, not a third tightening
   (20.14). It gates the low channel coming back and it is 12.2's fifth
   silent killer still compensated rather than cured.

4. **Four reward asymmetries, all measured, none of them the primary cause.**
   The reward does NOT pay for spinning - driving out-earns spinning by
   +0.93 per second and geodesic `progress` is exactly 0.00000 for pure
   rotation - but it is close to indifferent:
   - **`reverse_blind` prices a reverse at 3.4-8.9x a full-speed forward run
     while a pivot is free at any rate.** The largest asymmetry in the set.
     16.13 records that deleting it broke the policy, so this is a
     re-pricing question, not a deletion one: scale it by how LONG the rear
     has been unswept rather than firing at full strength from step 1.
   - **No `|w|` penalty exists anywhere.** Spinning at W_MAX for a whole
     60 s episode costs 2.92 more than standing still, which is 0.49 cm of
     progress per second. W_MAX tripled to 2.0 on 2026-08-20 and the three
     anti-parking defences were last validated before that; none of them
     distinguishes parking from spinning.
   - **`approach`'s observability gate is a hard boolean at +/-75 deg**
     worth up to 1.61x the entire progress reward, crossable by yaw with
     zero translation, and 16.6% of near-obstacle steps at level 4 sit
     within 15 deg of it. A cosine roll-off removes the cliff without
     changing the intent.
   - **`yaw_rate` scores R^2 = 0.029** against the observation - statistically
     the same as the 0.026 that 12.3 records for the clearance penalty that
     had to be rewritten. It is charged on the TRUE `w` at 50 Hz while the
     policy sees `w` 100-240 ms late, gain-scaled, at 12.5 Hz. It
     demonstrably worked in sim (2.54 flips/m, the best on this task), so
     this is a transfer concern, not evidence it failed.

5. ~~Two stale diagnostics that will mislead the next session.~~
   **CLOSED, see 22.9.**

6. ~~**`DESCENT_STEPS = 24`** costs up to 25 deg of bearing bias.~~
   **CHECKED AND WITHDRAWN. DO NOT CHANGE IT.**

   The asymmetry is real in the code - `sim/tank_task.py:145` caps the
   string-pull candidate walk at 24 cells while `wavefront.descend` walks
   `4*(h+w)` - and a cross-implementation harness on 300 cluttered scenes
   measured p90 11.5 deg and max 25.2 deg of disagreement, growing with room
   size. **In the worlds the simulator actually generates it is worth
   nothing.** Measured here, identical seeds and identical worlds, only the
   constant changed, waypoint-0 bearing as the policy reads it:

   ```
     levels    samples   median   p90    p99    max   frac > 5 deg
     0-4 mix    12800     0.00   0.00   0.66   0.70      0.0%
     2          12800     0.00   0.00   0.00   0.00      0.0%
     3          12800     0.00   0.00   2.24   3.30      0.0%
     4          12800     0.00   0.00   2.72   2.72      0.0%
   ```

   The reason is the one the constant's own comment already gives: **the
   GOAL is always a candidate too.** Training rooms are 160 cells x 0.05 m =
   8 m, so 24 steps of route plus the goal covers every case; the harness
   that found 25 deg used 16 m grids, which the sim never builds. And 128
   costs **10% of env.step()** (1184 -> 1301 ms at 512 envs), which is one
   to three hours of a Colab run, for a measured zero.

   > **The rule, and it is 16.7's for the seventh time: a number measured in
   > a regime the system never enters is not a finding about the system. The
   > harness was right about the algorithm and wrong about the world. Check
   > the constant in the worlds it actually runs in before spending a
   > retrain on it.**

7. Level 4 touching at 13.5% (21.2), and phase 2. Note one thing before
   treating phase 2 as unrelated: **levels 5-7 are the only place in the
   curriculum where anything can hit a STATIONARY tank**, so the level-4
   ceiling removed the only feature that makes standing still dangerous, and
   ~80% of the retrain ran at the static level with the highest measured
   spin-favouring exposure.

### 22.9 THE DIAGNOSTIC WAS MEASURING THE WRONG POSE, and could not see the right one

Found while auditing the pose lead, and fixed, because a tool that answers
confidently and wrongly is how this project loses days (20.1b).

`analyse_drive.py` section 4 is titled **"HOW OLD IS THE POSE THE POLICY
STEERS ON?"** and read `yaw` - FAST-LIO's raw output. The policy, the planner
and the arrival check all steer on `yawp`, the LED pose
(`control_node_v3._lead_pose`). Worse, its cross-correlation swept
`range(0, 31)` - **non-negative lags only** - so a pose predicted FORWARD past
the encoder rate could not register as anything but 0 ms with a mediocre
correlation. **The tool structurally could not see the thing it exists to
measure.**

That is where 21.3's "measured 152 to 381 ms, so the measured value sits
inside what `model_3000` learned against" came from. It is the RAW pose.
Re-measured on the same log with a signed sweep, both poses side by side:

```
   drive_v3_2026-08-24_01-45-18, pose_lead_s 0.26, vel_source encoder

     segment      RAW pose (`yaw`)        LED pose (`yawp`, the policy's)
     44-52 s       +99 ms  corr 0.950      -62 ms  corr 0.953
     61-70 s       +85 ms  corr 0.975      -60 ms  corr 0.971
     74-97 s      +367 ms  AT BOUNDARY    +367 ms  AT BOUNDARY  (rejected)

     RAW pose age    160 to 174 ms      what the lead has to cancel
     LED pose age     13 to  15 ms      what the POLICY actually reads
     sim trains       40 to 400 ms      S.POSE_LAG_STEPS_RANGE
```

**The robot is OVER-LED, not under-led.** The pose reaching the policy is
fresher than anything the simulator ever showed it. Section 4 now prints both
blocks, labels which is which, and says `OVER-LED` when the led age falls
below the trained minimum.

**Do NOT respond by setting `--pose-lead 0`.** A sim sweep with the lag pinned
is monotone in the other direction for BOTH checkpoints - `model_3000` scores
10.3 deg median overshoot and 1.80 flips/m at zero lag against 17.8 and 2.12
at 400 ms - so less lag is strictly better and the lead is helping. The lag is
a difficulty the sim adds, not a phase the policy learned to rely on. The
algebra says the lead breaks training parity; the sweep says the lead wins.
**The sweep wins.**

**And the constant's written justification had gone stale.** The paragraph
above `POSE_LEAD_S` argued the lead from "`model_1999`'s simulator had no pose
lag, so predicting forward moves the robot TOWARD the training distribution".
Provable from git:

```
   model_1999    trained 2026-08-23 04:00   sim had NO pose lag
   POSE_LAG      added to the sim  18:54    (4f1c1c9)
   POSE_LEAD_S   added to the node 2026-08-24 01:21   (c75b347)
   model_3000    trained           10:37    WITH the lag
```

`DEFAULT_CKPT` is `model_3000`, so that reason expired 15 hours before the
checkpoint it is now applied to existed. **This is 18.1 one level in: a
default that names a specific artefact goes stale silently, and so does a
REASON that names one.** Nothing could catch it - `control_node_v3` contains
no reference to `POSE_LAG`, `believed_pose` or `tank_task`; `tank_spec_sim`
none to the lead; and `test_runtime_v3`'s 3e-8 parity contract FEEDS the
runtime the sim's own `believed_pose()`, so it pins the observation builder
and never the node's pose pipeline.

`verify_fixlists` 22.9 now ties `POSE_LEAD_S` to `S.POSE_LAG_STEPS_RANGE`
numerically, and asserts the rationale names the current checkpoint. The
second is deliberately a TEXT check, which 14.10 normally forbids: here the
prose IS the artefact under test, because the constant was right and only its
stated reason was wrong. **127/127.**

### 22.10 THE ADVERSARIAL PASS FOUND FIVE REAL DEFECTS IN 22.1-22.8

Five skeptics were run against section 22, each told to default to REFUTED,
each followed by an independent checker. **Three of the five never ran - the
session hit its rate limit - so THIS VERIFICATION IS INCOMPLETE.** What did
run:

```
   is it really the floor?          NOT refuted, high confidence, checker HOLDS
   does it cause the spin?          NOT refuted, high confidence, checker did not run
   is turning it off safe?          NEVER RAN
   is the shipped code correct?     REFUTED - five defects, checker did not run
   is there a better explanation?   NEVER RAN
```

The diagnosis survives. **The code I shipped for it did not, and the review
was right on every count I could re-measure.**

**DEFECT 1, and it kills the gate's justification.** Every sweep behind
`LOW_Z_MIN_M` levelled the floor as `z ~ N(0, sigma)` - zero-mean about the
plane. **The robot does not do that.** `floor_plane.FloorPlane` fits to the
PER-PATCH MINIMUM, deliberately, because an object on the floor can only push
a return UP and a minimum is the one estimator clutter cannot bias. The price
is that it is a LOWER ENVELOPE of the floor's own noise. Re-measured here
with the real `FloorPlane` in the loop, flat floor, sigma 23 mm:

```
   cloud points   mean levelled height   p99.5    above the 50 mm gate
       2 000            +10.4 mm         +69 mm         4.3%
      20 000            +42.9 mm        +102 mm        37.8%    <- typical
      40 000            +48.4 mm        +108 mm        47.1%
```

So the gate sits **+0.3 sigma above the true post-levelling mean, not 2.17**,
and end to end the shipped gate fires on 100% of fan rays at the measured
floor RMS - unchanged from before the fix. **And the bias scales with cloud
density**, so no fixed height threshold can work at all.

> **The deeper conflict, and it is the thing to carry: the floor plane is a
> lower envelope SO THAT SMALL THINGS STANDING ON THE FLOOR CANNOT BIAS IT.
> The low channel's entire job is to detect small things standing on the
> floor. It asks a clutter-rejecting estimator to discriminate at exactly the
> scale the estimator exists to be blind to. That needs a SECOND,
> mean-or-median floor reference - not a different constant.**

None of this changes the shipping decision: the channel is OFF and the OFF
path is bit-exact. It changes what happens to anyone who follows 22.6's
instructions to turn it back on. `tests/test_low_channel.py` group 8 now puts
the real estimator in the loop and asserts the limitation.

**DEFECT 2: my own test had the 13.6b flake its docstring claims to avoid.**
Group 5 asserted `== 0.0` over 4 seeds at 0.9 deg of tilt - which is INSIDE
the knee. Swept over 40 seeds: 0.5 deg 0/40, 0.7 deg 0/40, **0.9 deg 2/40**,
1.3 deg 24/40, 1.8 deg 40/40. So the honest mount bound is **0.5 deg**, not
the "about 1 deg" I wrote and 22.6 repeated. The assertion is now on the two
ENDS, which are 0/40 and 40/40 and cannot flake; the knee is documented
rather than asserted, because asserting inside a knee is what went wrong.

**DEFECT 3: turning the sim channel off blinded the policy to SOLID
obstacles.** `world_gen.low_visible()` is `height > 0 AND height < band_lo`,
and `band_lo` is randomised to **0.25 m** - so it covered the solid
33-250 mm class, not just the crossable 4-30 mm clutter my justification
described. Measured at level 4, 128 envs: **28.9 cells/env in 87.5% of
rooms**, every one previously visible only via the low channel, 0% of them
crossable. Expert gate, same seed: bump 12.3 -> 17.8% at level 2, 21.1 ->
25.0% at level 4; stuck 3.1 -> 9.6% and 7.0 -> 12.5%. Charging collision for
an obstacle in NEITHER channel is 12.3 with the sign flipped - not a term
reading -0.0000, but a penalty with no observable antecedent at all.

**The fix needed a split I got wrong on the first attempt**, and the split is
the useful part:

```
   0.033-0.070 m   the TRAP. BAND_Z_MIN is 0.070, so the REAL robot really
                   is blind to it. A real hazard, 30% of FREE_HEIGHT_BANDS
                   on purpose, and with the channel off what it teaches is
                   RECOVERY rather than avoidance.        LEFT ALONE.
   >= 0.070 m      visible on the robot; invisible here ONLY because band_lo
                   is randomised past it. A SIM ARTEFACT.  LIFTED into band.
```

My first version lifted both and deleted the trap curriculum outright -
`sim/tests/test_world_gen.py` caught it within a minute ("well over a quarter
of rooms hold a trap-window object"). After the split: 18.4 of the 28.9 cells
go back into the band, the 10.5 that remain are **100% the real trap**, and
trap-window rooms read 78% against a 28% bar.

**DEFECT 4: neither training gate has been re-run**, and 14.7 makes the
64-env sanity run mandatory on exactly this trigger - the observation
changed. 22.8's verified list contains neither. **Do both before the next
retrain.**

**DEFECT 5: my `verify_fixlists` check was a grep in Python clothing.** It
asserted `LOW_Z_MIN_M >= 0.050 and LOW_MIN_POINTS >= 3`. Mutation-tested by
the reviewer and re-confirmed here: setting them to **0.500 and 300** -
values that make the channel structurally incapable of detecting anything -
still printed ALL CHECKS PASSED. A one-sided `>=` on a tuning constant can
only catch it moving one way. It now exercises the gate on both sides
(rejects below, accepts above, refuses a single return) and the same mutation
FAILS it.

> **Any `>=` assertion on a tuning constant has this shape. Assert the
> behaviour on both sides.**

**Stale numbers corrected**: `_accumulate_low`'s docstring claimed "the same
rule as the main grid" (the main grid paints on one return, this one needs
three); `test_map_hygiene` said 0.045; `tank_spec_sim` said 0.046-0.070 and
"0.5 deg" against the test's "1 deg". `sim_server.py` had no `--low-channel`
flag, so the ON case was unreachable through the console sim; it has one now.

**AND TWO OF MY OWN CLAIMS IN 22.1-22.8 WERE OVERSTATED**, both now corrected
in place: the "11x" is the best-case open-floor construction and the real
`TankTask` figure is **2.3-2.5x**; and "45% of firings have no band return
out to 3 m" conflated two criteria - it is 31-45% within 1.5 m and **14%**
with the band at its full 3.0 m.

**The single most important qualification, from the replication:** `model_1999`
barely responds to the phantom field and `model_1999` overturned too.
**So the low channel explains why `model_3000` is worse and why an
open-floor straight-line goal fails - it does NOT explain the overturning
that predates it.** At least one cause is still out there.

### 22.12 THE PLANNER IS OFF THE CONTROL THREAD (21.7 item 1, closed)

The 2026-08-24 19:33 drive is the first with the low channel fixed, and it
answered two things at once. The fix works, and what is left is a CADENCE
fault, exactly as Pranav guessed from watching the tank.

**What the fix bought**, same model, same room, only the channel changed:

```
                             BEFORE 14:34      AFTER 19:33
   low channel firing            89.9%             0.0%
   rotation per metre         485 deg/m        225 deg/m
   overshoot past the waypoint  121 deg           38 deg
   goals reached                     0                3
```

2.2x on rotation, 3.2x on overshoot, and the best segment drove 1.91 m at
**25 deg/m**, which is the first clean driving this project has recorded on
hardware. That matches the 2.3-2.5x predicted for a real cluttered room.

**WHAT WAS LEFT, and the operator's own words were the lead:** *"it is getting
too many commands or commands it receives too quickly."* Measured over 80 s of
contiguous AUTO driving, the direction is inverted and the effect is real:

```
   wheel writes             31.9 Hz    gap median 14 ms, p90 109, max 254
   POLICY DECISIONS          6.6 Hz    against a trained 12.5 Hz
   the board holds ONE command for 74% of driving time, in gaps over 80 ms
```

80 ms is the ENTIRE trained decision period. Four fast writes 14 ms apart,
then a 103-148 ms silence in which the board latches its last command and the
tank keeps turning: about **13 deg of rotation nobody asked for**, then a
correction computed from sensor data sampled BEFORE the silence. That is the
domino, and it is not the policy.

Per-stage timing from that same log makes the cause unambiguous:

```
   poll  1.4 ms   grid 0.0   rays 0.0   world 0.0   sweep 0.4   policy 0.1
   plan  103.5 ms median, p95 139.9, max 148.0
   659 replans, 69.9 s spent inside the planner
```

**THE SPLIT THAT FIXES IT.** `wp.build_field` is NOT the cost - it is 0.73 ms.
97% is `wf.distance_field_m` flooding the geodesic out from the GOAL, and that
does not depend on where the robot is standing. The descent that does is
**0.14 ms**. So `world_planner` is now two halves:

```
   build_route(world, goal)   -> RouteField   22.5 ms   CACHED, on a timer
   route_from(rf, robot_xy)   -> Plan          0.14 ms  every control step
```

`plan_to` is kept as `build_route + route_from`, so all ten existing callers
and every test are untouched.

**THIS MAKES THE ROBOT MORE LIKE TRAINING, NOT LESS**, and that is the whole
argument for it. `sim/tank_task` rebuilds its plan field every
`S.REPLAN_PERIOD_S` (2.0 s) and re-descends at `WAYPOINT_EVERY` (10 Hz). The
robot was rebuilding it at 6 Hz and paying for it on the control thread.
`control_node_v3.FIELD_REBUILD_S` IS `S.REPLAN_PERIOD_S`, imported rather
than retyped, so the robot's plan is exactly as fresh as the trained one.

Loop budget per 5 iterations, measured at both map sizes the robot reaches:

```
     map     full replan    amortised     budget / 5 steps
     8 m        21.4 ms       1.18 ms         73 -> 53 ms
    16 m        26.5 ms       1.54 ms         79 -> 54 ms
```

The loop targets 20 ms and sleeps to hit it, so once nothing exceeds 20 ms it
returns to 50 Hz and the policy decides at 12.5 Hz. Confirmed end to end:
`sim_server` closed loop, 3000 steps in 60 s, **exactly 50.0 Hz**, 0 contacts.

**THE CACHE KEY IS THE PART TO GET RIGHT.** `wp.route_key` covers the goal,
the geofence, the through-unknown flag, AND the map's origin and shape,
because `world_map.py:215` moves `_ox` when the map pads as the tank explores.
A field cached across that would index the wrong cells silently. EXPLORE
rebuilds every call regardless, since its goal comes from the frontier each
time.

`tests/test_plan_cache.py` (new, in `run_all_tests`) pins it, and group 1 is
the one that matters: **a cached descent must be byte-identical to a fresh
`plan_to` at every robot position** - 225 of 225 - or this is a behaviour
change wearing a performance change's clothes.

**Green:** `run_all_tests` **13 passed**, `verify_fixlists` **135/135**, all 5
`sim/tests`, `test_map_hygiene`, `test_floor_plane`, `test_retrain_fixes`,
`test_runtime_v3`.

**NOT DRIVEN.** And note what this does NOT address: the reward still prices a
reverse at 3.4-8.9x a forward run while a pivot is free, so a tank nose-on to
an obstacle inside `stop_distance` still pivots rather than backing off, and
pivoting cannot change the distance - measured mean 0.224 m, std 0.070, while
stuck. Inside 0.35 m the policy commands 0.022 m/s and 1.28 rad/s and is
driving on 14% of steps, which is 26% of the drive. That one needs the
retrain, and it is the next thing to look at after this drive.

### 22.8 VERIFIED, AND WHAT IS NOT

Green after every change, INCLUDING after the 22.10 corrections:
`run_all_tests.py` **12 passed** (including the new `test_low_channel.py`,
now 12 groups), `verify_fixlists.py` **127/127** (6 new behavioural
checks, 4 on the low channel and 2 on the pose-lead coupling), all 5
`sim/tests`, `test_map_hygiene`, `test_floor_plane`, `test_retrain_fixes`,
`test_runtime_v3`, `test_runtime_v2` 26/26. `analyse_drive.py` re-run clean on
all three recent logs, including a pre-`yawp` one so both branches are
exercised.

Verified by measurement, not by reading: the empty-room false-fire rate
before and after, through the REAL extractor; the real-log distributions of
every observation channel against a sim rollout at the trained levels; the
replay fidelity of 0.031 rad/s that makes the two-checkpoint comparison an
instrument; the closed-loop before/after on three goals.

**NOT verified: nothing has been driven.** The whole finding is from the
existing logs, the real extractor and the real policies, on this Mac. The
drive is item 1.

**And be honest about the size of the claim.** The low channel is measured
to take a straight-ahead goal from 169 deg of rotation to 15. It is the
largest measured cause and it explains the specific symptom that was
reported. It is NOT proven to be the only one - 105 deg of median overshoot
was measured on carpet and the timing items in 22.7 are real and untouched.
Five hypotheses on this project have already been killed by a measurement
after a log pointed the wrong way (15.9 killed three, 16.7 a fourth, 20.13 a
fifth), and 21.4's own caution applies here unchanged: fix it, drive again,
re-measure before declaring victory.

---

## 23. IT DRIVES (2026-08-24 night)

Pranav, after pulling `5e4a6c6`: *"it doesnt overturn as much now and doesnt
freak out if tehres an obstacle in front of it. it goes to teh goal and gets
tehre correctly withh no issue."*

The log agrees, and it is the first drive in this project's history where
every goal set was reached.

### 23.0 THE SHORT VERSION

```
                                19:33     20:06     20:33
                              low fix   low fix   low fix + PLANNER CACHE

   goals set                       8         2         7
   GOALS REACHED                   3         0         7      100%
   AUTO steps `ok`              75.0%     83.0%     98.1%
   AUTO steps `blocked`          7.4%      2.0%      0.0%
   AUTO steps `no_goal`         17.3%     14.9%      1.9%
   rotation per metre, whole      389       336       176
   aimed within 45 deg of wp      43%       40%       72%
   loop rate in AUTO                -    30.1 Hz   51.2 Hz
   replan cost, median              -    115.6 ms    1.3 ms
   planner blocking AUTO            -       69%        9%
```

Per-leg rotation in the 20:33 drive is **83 to 173 deg/m** against 194 to 439
before any of this session's fixes, with net displacements of 0.67 to 2.33 m.
The best leg drove 1.46 m at **83 deg/m**.

### 23.1 THE PLANNER FIX IS THE HALF THAT IS NOT CONFOUNDED

Three of the measurements above are direct mechanical consequences of the code
change and cannot be explained by a different room, different goals or a
kinder operator. They are the load-bearing evidence:

```
   replan cost           median 115.6 ms  ->  1.3 ms
   loop rate in AUTO         30.1 Hz      ->  51.2 Hz     (target 50)
   time the board spent latched on ONE command in gaps
   longer than 80 ms, which is a whole trained decision
                             75.7%        ->  12.2%
   steps over 40 ms of accounted work
                             6.0%         ->  0.2%
```

665 replans in the 20:33 drive against 225 in the shorter 20:06 one, and the
new ones cost 1.3 ms because 97% of the work is now a cached geodesic field
rebuilt on the same 2.0 s timer the simulator uses. **The robot's plan is now
exactly as fresh as the trained one, and the control thread no longer pays for
it.**

The driving OUTCOMES (deg/m, arrivals, obstacle behaviour) could in principle
be confounded by room layout. The reason they are not read that way here is
that **two independent pre-cache drives** with the low channel already fixed
scored 336 and 389 deg/m at a 0 of 2 and 3 of 8 goal rate, against 176 deg/m
and 7 of 7 after. One drive would be an anecdote; the pair either side of a
single commit is not.

### 23.2 THE OBSTACLE DEADLOCK WAS CADENCE, NOT THE REWARD

**This is the part I got wrong, and it is worth more than the part I got
right.**

CLAUDE.md 22.12 recorded the obstacle behaviour as needing the retrain: *"the
reward still prices a reverse at 3.4-8.9x a forward run while a pivot is free,
so a tank nose-on to an obstacle inside `stop_distance` still pivots rather
than backing off... That one needs the retrain."* I told Pranav the planner fix
would not touch it.

It fixed it, with no reward change and no retrain:

```
   nearest fan ray under 0.35 m        20:06          20:33
     samples                            165            260
     mean forward speed             +0.026 m/s     +0.151 m/s
     mean |yaw rate|                 0.58 rad/s     0.37 rad/s
     steps actually driving (v>0.05)   20.0%          90.0%

   sustained encounters inside 0.35 m
     longest single run                 2.9 s          1.1 s
     runs of 2 s or longer                  1              0
     mean forward speed in the longest  -0.006 m/s    (none that long)
```

A mean forward speed of **-0.006 m/s over 2.9 s** is the deadlock: parked
against something, pivoting, going nowhere. At 90% driving and no encounter
lasting past 1.1 s, the tank now passes obstacles instead of stopping at them.
`blocked` fired on **0.0% of AUTO steps** across the whole drive.

**The mechanism, and why the reward was the wrong suspect.** Nose-on to an
obstacle the policy needs to modulate its turn against a closing distance. At
6 Hz decisions with the board latched 76% of the time it could not: it
committed to a turn, held it 160 ms or more while the sensor data that
justified it went stale, and re-decided from a position it had already left.
Pivoting cannot change the distance to the obstacle, so that state has no exit.
At 12.5 Hz it modulates and drives out.

The reward asymmetry is still real in the code and still measures 3.4 to 8.9x.
**What is now known is that it was not the binding constraint on hardware.**

> **The rule, and it is 16.7's for the eighth time: a drive log tells you
> SOMETHING is wrong, not WHAT. I read a behaviour (pivoting at obstacles),
> found a reward term whose pricing predicted it, and attributed one to the
> other without a controlled test. The story fit perfectly and it was wrong.
> A reward attribution needs an experiment that changes the reward - not a
> mechanism that sounds right.**

### 23.3 THE STALL WATCH FIRED ON HARDWARE, AND THE ESCAPE WORKED

CLAUDE.md 21.8 listed this as unverified: *"`stall_watch.py` has never fired
on hardware."* It has now, once, and the tank reached the goal 7.5 s later.

```
   t 308.0-311.0   driving, geodesic falling 1.32 -> 1.02 m
   t 311.03        geodesic stops falling at 1.02
   t 311.21        `stall` fires, phase "back", geodesic_m 1.02
   t 311.5-312.0   BOTH wheels -2.27 rad/s          the bounded reverse
   t 312.5-313.5   -1.72 / +1.72 rad/s              the 60 deg pivot
   t 313.69        `escape_end`, phase "escape_done"
   t 314.0-318.6   driving, geodesic 1.11 -> 0.28 m
   t 318.77        ARRIVED
```

The geodesic rising 1.02 -> 1.22 during the reverse is correct and expected:
backing away from the goal costs distance, and it is the price of the exit.
It then falls monotonically to arrival. That is the closed loop the wavefront
was built for (16.11 item 3), working end to end for the first time.

### 23.4 A FINDING I NEARLY REPORTED, KILLED BY THE OBVIOUS CONTROL

`analyse_drive.py` section 4 put FAST-LIO's internal lag at **311 ms** in the
20:06 drive and **126 ms** in the 20:33 one. The story wrote itself: a control
thread spending 69% of its life inside the planner was starving the estimator
of a CPU core, so fixing the planner made FAST-LIO faster too. Tidy, plausible,
and it would have gone in this file.

The control is one line - measure how often odom messages actually arrive:

```
   19:33   odom 11562 msgs   interval median 24.1 ms   41.4 Hz
   20:06   odom  2070 msgs   interval median 25.4 ms   39.4 Hz
   20:33   odom  8870 msgs   interval median 25.8 ms   38.8 Hz
```

**Flat.** FAST-LIO was never starved. The 311 ms figure rested on ONE usable
correlation segment out of two in a short log; the 126 ms figure rests on six
segments agreeing at 64 to 118 ms. The difference was the fit, not the robot.

> **A cross-correlation lag from one segment is not a measurement, it is a
> draw. 20.4 already added a boundary guard for exactly this class of error
> and the guard passed both - the segment was usable, it was just alone.
> Require agreement across segments before believing a lag, and when a
> derived quantity changes, go and measure the thing it was derived from.**

Note in passing, since it contradicts a number that is still in this file:
**FAST-LIO now publishes at 39 to 41 Hz**, not the 12.5 Hz that 17.6 measured
and sized the 0.45 s odom watchdog against. The watchdog is simply generous
now. Nobody recorded that changing; do not size anything new off 17.6's rate.

### 23.5 WHAT IS STILL OPEN

1. **The pose lead is now fittable, and the tank is slightly OVER-LED.** Six
   agreeing segments put FAST-LIO's internal lag at about 126 ms against the
   240 ms `POSE_LEAD_S` assumes, and the led pose reaching the policy measures
   **-84 to -5 ms**, i.e. very slightly in the future, against a sim that
   trains 40 to 400 ms of lag. **Do not change it on this one log.** 22.9's
   sim sweep is monotone - less lag measures strictly better - and this drive
   is the best on record. It is a refinement with a real number behind it now,
   not a fault.
2. **Level 4 touching at 13.5% in sim** (21.2), and how much of it is
   `THIN_HIT_PROB` rather than the policy. Unchanged.
3. **Phase 2 of the retrain** (`--max_level 7`, movers and map lies), about
   1500 iterations. **Both gates must be re-run first** - 22.10 defect 4: the
   observation changed when the low channel went off, and 14.7 makes the
   64-env sanity run mandatory on exactly that trigger. Expert gate is about
   8 minutes on the Mac, sanity run about 6.
4. **The LiDAR mount still wants threadlock**, not a fourth tightening
   (20.14). It gates the low channel ever coming back, and the honest bound
   from 22.10 defect 2 is **0.5 deg**, not the 1 deg written earlier.
5. The low channel stays OFF, so the 33 to 70 mm class is unsensed. That is a
   real limit of the band floor, not a tuning choice.
6. The I2C harness still wants reseating, though `i2c` counters were all zero
   on this drive as on the last three.

### 23.6 WHAT ACTUALLY FIXED THE DRIVING, for the record

Two changes, both deployment-side, neither a retrain:

- **`ray_extractor_v2`: the low channel was reading the floor** (section 22).
  Fifty of 258 observation dims were a constant in training and a permanent
  near-field hazard field on the robot. Measured 89.9% firing -> 0.0%.
- **`world_planner` / `control_node_v3`: the planner ran on the control
  thread** (22.12). The geodesic field is now cached on the sim's own 2.0 s
  timer and only the 0.14 ms descent runs per step.

Neither was in the policy. `model_3000` is unchanged from the checkpoint that
drove at 439 deg/m and reached nothing; the same weights now reach 7 of 7 at
176 deg/m. **Both faults were the simulator and the robot disagreeing about
what the policy was being shown and how often it was allowed to think.**

---

## 25. THE SIM AND THE ROBOT DISAGREED ABOUT THE ROOM (2026-08-27)

Pranav opened the tank in Isaac Sim to watch it drive and reported: *"it
drives a lot better than the actual tank does. its 100% sure of how much to
turn and is very crisp in how it moves. its on point everytime and looks like
a robot with super high precision is driving the tank."* And he named a cause
himself: *"the real tank runs in a way smaller room. i think the room i ran it
on was around 2.1 m or even smaller."*

He was right, it is the largest gap in the set, and looking for the others
found three more. **Nothing has been trained and nothing has been driven.**

### 25.0 THE SHORT VERSION

Every fault in this section is the same shape, and it is the shape of section
22: **the simulator and the robot show the policy different worlds.**

```
                         the ROBOT does           the SIM did
   room                  2.44 x 5.84 m corridor   3.0 to 7.5 m per side
   safety layer          deletes forward inside   obeys every command
                         0.30 m, keeps the pivot
   map                   erases cells the body    never erases
                         has driven over
   obs 15/16 on a stop   held a stale command     n/a
```

The room is the one Pranav found and it is the one with numbers behind it.
The other three are transfer hypotheses with mechanisms, not measured causes -
see 25.7 before quoting any of them as established.

### 25.1 THE ROOM, MEASURED ON BOTH SIDES

This is CLAUDE.md 22.3's rule applied to the rest of the observation:

> **Print the distribution of every channel from a real log beside the same
> channel from a rollout, and look at the two columns.**

22.3 wrote that after the low channel, and did it for the low channel only.
Doing it for the REST of the vector is what put a number on the room.

Real column: `logs/drive_v3_2026-08-24_20-33-56.jsonl`, 3405 AUTO steps, the
7-of-7 drive. Sim column: `model_3000`, level 3, 32 envs, 19200 env-steps,
deterministic mean action, taken BEFORE any change in this section.

```
                              SIM (level 3)      ROBOT (AUTO)
   fan ray, median                2.07 m            1.20 m
   fan ray, p10                   0.85              0.55
   fraction pinned at the
     3.0 m clip                  24.8%             14.1%
   forward 10 rays, median        2.10              1.35
   goal distance, median          0.60              1.10
   goal distance, p90             2.90              1.64
   obs[10] SATURATED at its
     3.0 m clip                   9.2%              0.0%
   |w|, median                    0.02 rad/s        0.49 rad/s
   |w|, p90                       0.40              1.06
   driving (v > 0.05 m/s)        56.1%             84.5%
   ray validity                   1.000             0.986
```

Two rows are worth more than the rest.

**`obs[10]` saturates on 9.2% of sim steps and NEVER on the robot.** The goal
distance is normalised by 3.0 m and clipped, so in a big room the policy
regularly reads "the goal is at least 3 m away, direction unknown in
magnitude" - and in the real corridor it never once does. That is not a small
difference in a number, it is a channel that is live on one side and pinned on
the other.

**The median yaw rate is 24x higher on the robot** (0.49 against 0.02 rad/s).
In an open sim room most of a leg is a straight run; in a 2.44 m corridor the
tank is turning almost continuously. The policy's whole experience of "what
fraction of my life is spent turning" is wrong.

**The room itself**, from the pose extent of that drive:

```
   x  -0.34 .. 5.50 m     5.84 m long
   y  -1.06 .. 1.38 m     2.44 m across
   goal legs commanded    0.78, 1.53, 1.32, 1.55, 1.63, 2.20, 2.11 m
                          median 1.55 m
```

Against `world_gen.ROOM_MIN_M` 3.0. **The narrowest room ever generated for
training was wider than any room this tank has driven**, and the goal legs are
about half the sim's own p90.

**APPLIED.** `ROOM_MIN_M` 3.0 -> **1.8**, and the two sides are now drawn as a
SHORT side and a LONG side rather than independently from one uniform.
The second half matters as much as the first: over 1.8-7.5 drawn
independently, a corridor is a coincidence of two dice.

```
                              old (3.0-7.5)   new
   rooms with a side <= 2.5 m      0.0%       32.0%
   rooms at or under the real
     2.44 m corridor width         0.0%       29.2%
   short side, median              n/a        2.90 m
   aspect ratio, median            1.29       1.78
```

**Why 1.8 and not lower.** The tank has to be able to TURN in the narrowest
room or it is a trap rather than training data. 1.8 m minus two 5 cm walls
leaves 1.70 m of floor against a 0.416 m swept circle (2 x `SWEPT_RADIUS_M`),
so it can pivot anywhere in it with 0.64 m to spare each side. Below about
1.6 m the goal sampler starts failing to place goals at the
`SWEPT_RADIUS_M + 0.05` clearance it requires.

### 25.2 THE SAFETY VETO WAS NOT IN THE SIMULATOR

On the robot a referee sits between the policy and the wheels. `safety.py`
case 5, line 280: if any ray in the forward arc reads inside `stop_distance`
(0.30 m), it removes `common = 0.5*(wl + wr)` and keeps
`turn = 0.5*(wr - wl)`. For a differential drive that is exactly "v to zero, w
untouched". **The policy is overruled and never told.**

The simulator had no referee at all. Whatever the policy asked for went
straight to the wheels.

**The failure that produces is the one already in this file.** 22.12 measured
it: nose-on to an obstacle inside 0.35 m, the tank drove on 14% of steps at
+0.022 m/s while commanding 1.28 rad/s of yaw. It was asking for forward,
forward was being deleted, and **a pivot cannot change the distance to the
thing in front of it**, so the state has no exit. 23.2 then showed the
cadence fix resolved it on hardware - but the policy still has no idea the
veto exists, because it has never met one.

Applied in `tank_task._substep`, before the command becomes motion. Two
details that are deliberate:

- **Reverse is never vetoed.** The robot's `if common > 0.0` leaves a reverse
  alone, because backing away is the one motion that resolves the state.
  Dropping that clause would teach the policy that reverse does not work
  either, and 16.13 records what happens when the reverse incentives are
  disturbed - the policy stopped reaching goals entirely.
- **The arc is DERIVED, never typed.** `TT.SAFETY_ARC` is built from
  `sensor_fan.all_angles_rad()` by the same formula
  `control_node_v3.forward_arc()` uses. Verified equal: 30 of 63 entries,
  indices 10..39, -43.5..+43.5 deg, dead-ahead ray 24 included. A typed
  literal has gone stale here twice already, and the 32-ray one watched
  -73.5..-61.5 deg while missing dead ahead entirely (15.3).

`S.STOP_DISTANCE_M` and `S.SAFETY_ARC_HALF_DEG` are MIRRORS of
`tank_api.RuntimeConfig.stop_distance` and
`control_node_v3.FORWARD_ARC_HALF_DEG`. They cannot be shared imports -
`tank_spec_sim` has to load on the Jetson without `safety.py`, and `safety.py`
is deliberately dependency-free - so `verify_fixlists` 25.2 pins the pairs
equal, the same way 21.9 pins `LOW_CHANNEL_ENABLED`.

**This matters more at `ROOM_MIN_M` 1.8 than it ever did at 3.0.** In a 7 m
room a wall is rarely inside 0.30 m; in a 2.44 m corridor it is constantly.
The two changes are coupled, which is why they went in together.

### 25.3 THE BODY ERASER WAS NOT IN THE SIMULATOR EITHER

`ray_extractor_v2.clear_footprint` and `clear_swept` are the robot's answer to
the phantom cage of section 20, and they rest on the only unarguable claim in
the whole stack:

> **the body is physically there, so nothing else is.**

Everywhere else the grid reasons from absence of evidence. This is positive
evidence, it needs no cloud and no sensor model, and 20.20 proved the ring was
phantom with it: 57 of the 77 cells the tank called obstacles inside its own
swept radius were cells its chassis had driven over.

`SimOccupancyGrid` had neither method. So the sim's map behaved differently
from the robot's, the planner routed differently, and the policy read a
waypoint stream it will not meet on hardware.

Ported, with four things kept faithful:

- **the RECTANGLE, not the bounding circle.** The circle is 0.1797 m and the
  body is 0.3048 x 0.1905, so a circle covers corners the tank does not
  occupy and would erase real obstacles alongside it.
- **`plan_occ` is NOT written directly.** On the robot the planner's layer is
  fed by votes from the observation grid, so a cleared cell reaches the plan
  through the normal fold at the normal rate. Zeroing it here would make the
  sim's planner forget FASTER than the robot's - the opposite of the point.
- **a reset env cannot sweep a line from its previous room.**
  `SimOccupancyGrid.reset_idx` invalidates the stored pose; without that,
  every reset would erase a corridor across the new room.
- **the sub-step count comes from the CONSTANTS, not from the batch.** Reading
  the worst travel off the data would force a device sync every body step at
  4096 envs, to answer a question the limits already settle: the fastest point
  of the body is a corner at `SWEPT_RADIUS_M`, so one 50 Hz step moves it at
  most `(V_MAX + W_MAX * SWEPT_RADIUS_M) * CONTROL_DT` = 0.0145 m, under the
  0.025 m half-cell that guarantees consecutive rectangles overlap. **So it
  evaluates to 1 at the body rate** and this reduces to one `clear_footprint`
  call. The interpolation is kept anyway so the claim stays rate-independent.

### 25.4 obs 15/16 WERE STALE ON EVERY MODE CHANGE (deployment)

20.5 added the writeback that makes obs 15/16 describe the command that was
APPLIED rather than the one the policy asked for, and gated it on
`st.state != STATE_OK`.

**That gate missed the commonest case by far.** Every zero-command early
return in `_command_wheels` - `idle`, `manual`, `manual_stale`, `arrived`,
`explore_hop`, `no_route`, `stalled` - sends (0, 0) through a safety layer
that reports OK, because a stopped tank with a fresh estimator and a valid
goal is not a safety event. So the sync never ran, and the EMA held whatever
the policy last asked for, mid-turn, across the whole gap.

It is not a rare path. In `drive_v3_2026-08-24_20-33-56` **every one of the 7
goal legs is preceded by a MANUAL stretch**, and 20.5 measured one `no_goal`
run at 744 steps - up to 8 s - after which the policy resumed filtering from a
command it had issued a full spin earlier.

Now gated on `st.state != STATE_OK or phase not in POLICY_PHASES`, where
`POLICY_PHASES = ("auto", "explore")` is exactly what `_command_wheels`
returns on the policy path. Ordinary `cmd_to_wheels` saturation is still
deliberately NOT synced, for 20.5's original reason: the sim saturates
identically while keeping `cmd_v`/`cmd_w` pre-saturation, so syncing there
would OPEN the gap this closes.

> **The rule: a gate written for one failure mode is not a gate on the
> quantity. "Is the safety layer unhappy" and "did the policy choose this
> command" are different questions, and only the second one is the one obs
> 15/16 is about.**

### 25.5 ROOM SIZE IS A RUN PARAMETER NOW

`train_v2.py --room_min` / `--room_max`, logged as
`Curriculum / room_min_m` and `room_max_m` beside `Curriculum / max_level`.

Two runs trained at different room sizes produce checkpoints that are
identical from the outside, and nothing in the run folder would say which was
which. That is 17.3's `vsrc` lesson and 20.16's curriculum-ceiling lesson,
one level out. The log reads `world_gen` directly rather than the flag, so a
caller that sets the module constants some other way is recorded too.

### 25.6 THE DITHER METER WAS COUNTING NOISE, AND MY FIRST TWO METRICS WERE WRONG

Two throwaway metrics failed in this session before either produced a number
worth keeping. Both are recorded because the failures are more useful than the
metrics.

**1. "Excess rotation" = actual turn / initial heading error.** It divides by
about zero on a goal that is already dead ahead, and it reported **235x** on
one real leg. Tracing that leg step by step, the tank was faithfully following
a waypoint stream that legitimately S-curved around clutter. The metric was
garbage; the driving was fine.

**2. The flips-per-metre comparison was not comparing the same rule.** The sim
side used `sign(dyn.w)` with no deadband and the log side used 0.05 rad/s,
which inflated the sim by about 1.5x. With `obs[14]` and the same 0.05
deadband on both sides:

```
   real tank                              1.21 flips/m
   this policy, sim room its size         2.84 flips/m
```

**The real tank dithers LESS than the policy does in a sim room its own size,
not more.** That inverts the reading the raw numbers first suggested.

The rule mismatch is in the repo, not just in a scratchpad. `play_v2.py:340`
counts `(dyn.w * prev_w) < 0` with no deadband, while `expert_gate.py:157` and
`analyse_drive.py` both require `|w| > 0.05` on both sides of the reversal. So
**a `play_v2` flips/m has never been comparable to an `expert_gate` one**, and
the two sit in adjacent tables throughout this file.

`play_v2_deadband.py` is a COPY of `play_v2.py` with the counter replaced by
`expert_gate`'s, line for line - same variable (`dyn.w`), same threshold, same
`last_sign` latch, same per-episode reset. **It is a copy on purpose:**
`play_v2.py` is left alone so the historical figures in sections 18, 21 and 22
stay reproducible with the tool that produced them.

Expect every `play_v2_deadband` dither figure to come out roughly 2.6x lower
than the `play_v2` one. `model_3000`'s 2.54 flips/m at level 3 should land
near 1.0. **That is the same driving, counted honestly** - and the old numbers
stay valid against EACH OTHER, since one rule produced all of them.

> **The rule: two numbers in adjacent tables are not comparable because they
> share a name. Check that they share a DEFINITION. This one differed by a
> deadband for months, in two files that are run back to back.**

### 25.7 VERIFIED, AND WHAT IS NOT - READ THIS BEFORE QUOTING ANY OF IT

**Verified on this machine:**

- every edited file compiles
- the room draw, on the real formula: 29.2% of generated rooms are at or
  under the real 2.44 m corridor width, against 0.0% before; aspect ratio
  median 1.29 -> 1.78
- the derived safety arc equals the node's: 30 rays, indices 10..39,
  contiguous, -43.5..+43.5 deg, dead-ahead ray 24 included
- the geometry of the 1.8 m floor: 1.70 m of floor against a 0.416 m swept
  circle
- the two real-versus-sim distribution columns in 25.1, from the real log and
  a real `model_3000` rollout

**NOT verified, and it is most of it. THERE IS NO TORCH ON THE MAC.** Every
python on this machine was probed - Homebrew 3.9/3.11/3.14, `/usr/local`
3.12/3.13, `/usr/bin/python3` - and none has it. So:

- **no suite has been run.** Not `run_all_tests.py`, not `verify_fixlists.py`,
  not `sim/tests`.
- **`verify_fixlists` section 25 has never executed.** Twelve new checks
  written in the file's style and run zero times, which by 14.10's own rule
  makes them prose until they run. **RUN 2026-08-30 on the DGX: 153 of 154
  passed.** The count is 154, not the 133 predicted here - section 24's
  cloud-map work had already taken the baseline from 121 to 142, and that
  was never written down, which is this file's own recurring failure showing
  up in this file.

  **The one failure was mine and it was the check, not the change**, exactly
  as predicted: 25.2's "the PIVOT survives it" asserted the blocked and clear
  yaw rates were EQUAL to 1e-6. They are not, and should not be. The sim's
  yaw is `yaw_gain * (wr - wl) + yaw_pull * v`, so zeroing v removes the
  MECH_PULL_DEG_PER_M term outright, and it also moves both wheel targets
  toward zero where `_quantise` rounds to different integer counts and
  `_stiction` attenuates. Three physical mechanisms, all intended. The check
  now asserts what case 5 actually claims - the turn SURVIVES: same sign,
  over half the magnitude - and `_veto_probe` calls `set_nominal()` so the
  per-episode dynamics randomisation cannot make it seed-dependent.

  > **A test that pins an EQUALITY where the system only promises
  > PRESERVATION will fail on the first real machine that runs it. Assert
  > the property the code claims, not the strongest thing that happened to
  > be true when you wrote it.**
- **nothing has been trained and nothing has been driven.**

**And be honest about the size of the claim.** The ROOM is measured on both
sides and the fix is measured on the generator. The safety veto, the body
eraser and the obs 15/16 gate are **transfer hypotheses with mechanisms**:
each is a real difference between the sim and the robot, each has a plausible
path to the reported behaviour, and **none of them has been shown to change
how the tank drives.** Six hypotheses on this project have already been killed
by a measurement after a story fitted perfectly (15.9 killed three, 16.7 a
fourth, 20.13 a fifth, 23.2 a sixth - and the sixth was mine). Train, drive,
re-measure.

### 25.8 WHAT TO DO NEXT, in order

1. **Run the suites**, on the machine that has torch. This is not optional
   and it is the first thing, because twelve of the checks have never run:

   ```
   cd /Users/pranav/Downloads/Megatron
   python3 verify_fixlists.py
   python3 run_all_tests.py
   ```

2. **Re-run BOTH gates.** 22.10 defect 4 and 14.7 make this mandatory - the
   observation changed when the low channel went off and neither gate has run
   since, and now the rooms have changed too.

   ```
   python3 expert_gate.py --num_envs 64 --episodes 64 --device cpu
   python3 train_v2.py --num_envs 64 --max_iterations 200 --device cpu
   ```

   **The expert gate's path ratio is the load-bearing number**, not its
   success rates: 0.86 to 0.94 at every level in the last four tables. If it
   drops, the narrow rooms broke the waypoint stream and nothing else in this
   section matters until that is fixed. Watch the bump rate at levels 2-4 as
   well - a 1.8 m room with clutter in it is genuinely harder, and some
   increase is the point rather than a regression.

3. **Grade `model_3000` with the corrected dither meter**, so the retrain has
   a like-for-like baseline to beat:

   ```
   python3 play_v2_deadband.py --level 3 --num_envs 16 --episodes 16 \
       --device cpu --checkpoint checkpoints/2026-08-24_10-37-12/model_3000.pt
   ```

4. **Push, then phase 1 on Colab.** ~1500 iterations, not 2000 - the last run
   was flat from about iteration 1800 and gained nothing measurable after it.

   ```
   python train_v2.py --num_envs 4096 --max_iterations 1500 --max_level 4
   ```

5. **Then drive it, and take the open-floor 180 first.** 19.1b asked for it,
   20.12 built `spot_check.py` for it, and it has STILL never been taken.

**STILL OPEN, and deliberately not touched here:**

- **The arrival contract disagrees between the two sides.** The sim needs
  distance AND `|v| < 0.05` AND `|w| < 0.2` held for 10 steps, plus the
  arrival-facing bonus; `control_node_v3` arrives on DISTANCE ALONE. Either
  add the settle and facing test to the node or drop `W_ARRIVAL_HEADING` from
  the task. **This changes what the policy is trained to do, so it is a
  decision to make BEFORE training, and it is Pranav's to make.**
- The RealSense camera work - using it to scan and command the tank out of a
  stuck state, among other uses. Explicitly deferred by Pranav to a later
  session; `stall_watch.py` already owns the detection half (23.3).
- Level 4 touching at 13.5% in sim (21.2), and how much of it is
  `THIN_HIT_PROB` rather than the policy.
- The LiDAR mount still wants threadlock rather than a fourth tightening
  (20.14). The honest bound for the low channel ever coming back is 0.5 deg
  of residual (22.10 defect 2).
- The I2C harness still wants reseating.

---

## 26. THE CONSOLE CLOUD FROZE, AND SILENCE LOOKED THE SAME AS WORKING (2026-09-02)

Pranav: *"in the cloud map on the webpage the map does not update in real
time. it updates after a couple of minites or sometimes doesnt at all."*

The cause is in `cloud_map.py` and it is structural: **`CloudMap` is strictly
append-only and evicts nothing.** `MAX_VOXELS` 400 000 is a hard ceiling, and
at that ceiling the map stops publishing new geometry PERMANENTLY. Measured on
the real class:

```
   after filling            count 5000   full True   dropped 10000
   then 30 scans of a BRAND NEW obstacle directly ahead
                            count 5000   (unchanged)
   => new geometry published: 0
```

Not "slower". Zero, forever. The robot keeps seeing and the console is never
told again.

### 26.1 WHY IT WAS UNREADABLE, which is the actual defect

Three things were true at once, and it took all three:

1. **`CloudMap.delta()` returns None to a caught-up client**, so a cloud that
   has stopped GROWING sends no map frames at all.
2. On the wire that silence is **byte-identical** to a dead link, a crashed
   worker, or a LiDAR that stopped publishing. Those want four different
   responses from an operator and they looked the same.
3. `CloudMap.stats()` computes `voxels`, `dropped`, `scans`, `scans_dropped`
   and `full` every single scan, and **not one of them was ever logged or
   shipped.**

The `full` flag DID ride the cloud frame header. The cloud frame is exactly
what stops being sent when it freezes, so the one signal that says "frozen"
was broadcast only on the channel that goes quiet when it happens.

> **The rule: a health flag that travels on the channel it reports the health
> OF cannot report that channel stopping. Liveness has to ride something that
> keeps transmitting when the thing being watched does not.**

That is CLAUDE.md 17.3's `vsrc` and 20.24's `tms` for the third time - a fault
nothing records survives for months - with a twist worth keeping: here the
telemetry EXISTED and was thrown away at the last step.

### 26.2 THE FIX: liveness rides the STATE channel

`snap["cloud"]` in `control_node_v3._publish`, from a new `_cloud_health()`.
The state snapshot ships at `STATE_HZ` unconditionally, so `scans` ticking is
positive proof the robot is still folding scans while the voxel count stands
still. The PAIR names the fault, which no single counter does:

```
   scans ticking, vox growing     LIVE
   scans ticking, vox static      live, nothing new in view
   full                           FULL - it will never publish again
   scans static                   STALLED - worker or LiDAR stopped
   no state at all                offline
```

Plus `cloud` events in the drive log at `CLOUD_LOG_HZ` 1.0, as an EVENT and
not a per-step field: these logs already reach 778 MB for one session, so nine
more numbers at 50 Hz is not free.

Console side: a `cloud-live` chip in `cloud-bar`, which is the toolbar shown
while the operator is in the 3-D view - the place the complaint came from.
The dot blinks in step with the scan counter, so liveness reads without
reading. Green `+N pts/s`, amber near the cap or when scans are being dropped,
red `FULL - frozen` or `STALLED`.

`tests/test_cloud_map.py::test_liveness_is_observable`, 8 checks, and it
asserts BOTH directions per 16.12: a healthy cloud must report healthy, or the
operator learns to ignore the indicator. It went there rather than into
`verify_fixlists.py` because that file currently CRASHES in the 26.1 WIP block
(see 26.4), so anything appended after it would never run.

### 26.3 THE CAP WAS NOT RAISED, AND READING ITS OWN COMMENT IS WHY

Raising `MAX_VOXELS` was the obvious stopgap and it was offered. Then the
constant's own comment:

> *"A hard ceiling on memory, not a tuning value. 400 000 voxels is about
> 4.8 MB of index arrays plus the python set, and it is four times what a room
> this size settles at. Reaching it means something is wrong - a drifting
> estimator smearing the room, or a floor fit that has come loose - so it is
> reported rather than silently forgotten."*

**The cap is a tripwire, not a budget.** Raising it deletes the signal. The
corridor of section 25 should settle near 44 000 voxels at 4 cm - a ninth of
the ceiling - so if it is reaching 400 000 the fault is upstream and the
likeliest candidate is drift smear repainting the same walls.

This is 13.6b earning its keep from the other side: the comment carried its
derivation, so the constant could be CHECKED rather than trusted, and checking
it reversed the decision.

**So the freeze is now LOUD, and NOT yet fixed.** The eviction policy is
deliberately deferred until one drive says what actually fills it - 20.11's
rule, instrument first, then tune, applied before the mistake instead of
after. Read it straight out of the next log:

```
grep -o '"kind":"cloud".*' logs/drive_v3_<stamp>.jsonl | tail -5

  vox pinned at cap, drop climbing   the tripwire is right, chase the drift
  vox low, sdrop climbing            the cloud worker is not keeping up
  both healthy and the map still lags  it is the 48 000 voxel/s wire
```

Ruled out on the way, so nobody re-chases them: the worker is fast (7-18 ms
per scan against a 100 ms scan interval, so scans are not dropped for CPU),
`MIN_HITS` 2 costs only 0.2 s, the frontend runs a continuous
`requestAnimationFrame` loop, and the cursor/delta protocol is correct. The
wire at `MAX_PER_FRAME` 24 000 x `MAP_HZ` 2.0 = 48 000 voxels/s does fall 1 to
2 s behind while exploring and then catches up. Real, but seconds, not
minutes.

### 26.4 OPEN, and the first one blocks a tool

1. **`verify_fixlists.py` CRASHES at the cropping block.** Two checks in it
   contradict each other: one asserts a zero normal must be REFUSED (and
   `parse_planes` duly refuses it), and the layer-boundary check then passes
   `[[0.0, 0.0, 0.0, -0.001]]`, which is a zero normal, intending "crop the
   ENTIRE cloud away". 161 checks pass before it. A plane with a real normal
   crops everything and keeps both checks honest. **One line, and until it is
   fixed the repo's cross-reference tool does not run to the end.**
2. **The `diverged` latch is back.** Sampled over the untracked 2026-08-28
   drives: `drive_v3_2026-08-28_09-52-20` **82.7%**, `..._10-39-30` **34.8%**.
   15.8 made the SPEED test require 3 consecutive samples but left the JUMP
   test latching on one. An 82.7% divergence rate is not a tank teleporting,
   and every trip latches until a human clears the estop - so `model_4000`
   would be graded on drives that are mostly estop, and a safety fault would
   read as a policy fault. Sampled, not diagnosed; 16.7's rule applies.
3. **1.7 GB of untracked drive logs**, deliberately NOT committed.
   `logs/*.jsonl` routes through LFS and two of them are 778 MB and 566 MB,
   3 h 36 m and 3 h 18 m sessions that are **93.9% and 80.7% ESTOP** with 2.9%
   and 3.5% AUTO. That is 1.3 GB of LFS quota for about six minutes of
   driving. Decide per file rather than `git add logs/`.
4. `maps/room.npz` is left untracked: `MAP_DIR` is runtime output from the
   console's save command and nothing under `maps/` has ever been tracked.

### 26.5 THE BATTERY CHANGED, AND THE GUARDS DID NOT

Pranav moved from a 3S 5200 mAh pack to a **4S 6200 mAh** one. Answered in
full but NOT acted on, because one item outranks it.

**The motors are labelled 12 V** (`TANK_SPEC.md`: JGB37-3865-520, 45:1, 12 V,
150 RPM rated). The old pack ran them at 11.28 to 11.58 V in the logs. A 4S
pack is 14.8 V nominal and **16.8 V fully charged, which is 140% of rated**,
and free speed scales with voltage. The Hiwonder board's own input rating is
**not recorded anywhere in this repo** and must be read off the hardware
before 4S is connected.

**Every voltage guard in the tree is a LOW guard sized for 3S, and there is no
high guard anywhere:**

```
   calibrate_2motor.py:228, motor_spin_test.py:65   11.00 V  = 2.75 V/cell on 4S
   motor_symmetry_test.py:101                       10.00 V  = 2.50 V/cell on 4S
   measure_coast_3way.py:484                        11.50 V  = 2.88 V/cell on 4S
```

2.75 V per cell is deep over-discharge that permanently damages LiPo cells,
and all three would call it fine. A 4S low warning belongs near 14.0 V.

**NO RETRAIN IS NEEDED**, and the reason is the board: it closes its own speed
loop on encoder feedback and tracks commands to 1% (confirmed four times -
11.2, 16.7, 16.12b), so more supply voltage means LESS duty for the same
speed. `max_wheel_radps` 8.18 clamps the ceiling in software, the policy's
proprioception is `--vel-source encoder` which measures real wheel speed, and
nothing in the 258 dims is a function of supply voltage. `RAND_BATTERY`
(0.85, 1.0) scales the ceiling DOWN only, so a 4S pack pins it at 1.0 - the
safe direction, since the policy never learned to depend on speed it cannot
get.

What DOES need attention is calibration, not training. `counts_per_radps`
4.8886 is a *"linear-region fit, commands 5-40"* taken at about 11.7 V; if the
loop does not fully absorb the change, every commanded speed is scaled by a
constant and no log would name it. `FALL_TAU_S` 0.2609 is untouched - coasting
is motors-off and voltage is irrelevant. The deadband (17.1's 84% at one
count, 16.7's 28% at diff 2) should IMPROVE with more torque at low duty,
which moves the real tank toward the linearity the sim already assumes. And
a heavier pack may move the pressure centre, which is `S.BODY_OFFSET_X_M`
-0.0325 (14.9); the 360 deg pivot-marker test says whether it did.

### 26.6 VERIFIED

`run_all_tests.py` **14 passed, 0 failed**, 3 skipped, including
`test_cloud_map.py` with the 8 new liveness checks and `test_frontend.py`
running the real `app.js` under node. All 5 `sim/tests` pass.
`verify_fixlists.py` reaches **161 checks** and then hits 26.4 item 1.

**NOT verified: nothing has been driven.** The whole finding is from the real
`CloudMap` class and the real publish path on this Jetson.

---

## 27. THE COLOUR POINT CLOUD (2026-09-04)

Pranav, after the carving cloud map landed: *"i now want to add the color
point cloud. it should look like the actual room has been reconstructed in
the webpage. i will then pass along the raw data to dgx so that can make an
even better color point cloud with all the trimmings and final touch and
polishing."*

Built, and every part of it is tested against synthetic scenes on the dev
box. **NOTHING HAS BEEN RUN ON HARDWARE. There is no camera, no Pi, no
ZeroMQ and no Jetson on the machine this was written on.**

### 27.0 THE SHORT VERSION

**Most of this was already here.** `cloud_map.colour()` has existed since the
carving rewrite, `vox16c` already carries RGBA on the wire, and `web/app.js`
already has a `camera` colour mode whose shader blends true colour in BY
CONFIDENCE so an uncoloured voxel falls back to the height ramp rather than
rendering black. What was missing was the one thing in the middle: something
that turns a camera frame into `(points, rgb)`.

```
   pi_camera_node.py      D455 -> aligned depth + colour -> four-part frame
        |                 ON THE PI. It never builds a cloud.
   camera_link.py         JPEG + zstd over ZeroMQ. Depth stays LOSSLESS.
        |
   camera_client.py       ON THE JETSON. Pose at the shutter, then fuse.
        |
   colour_fusion.py       project, OCCLUSION TEST, sample, return (pts, rgb)
        |
   CloudMap.colour()      running mean per voxel, already built
        |
   the browser            already built
        +
   camera_session.py      the RAW frames, for the DGX
```

`--camera tcp://<pi>:5556` turns it on. Off by default, and off is
bit-identical to before.

### 27.1 THE ONE THING THAT MATTERS MOST: the occlusion test

REALSENSE_PLAN 3.2 calls it "not optional" and "the single biggest source of
ugly artifacts in every system of this shape". The LiDAR sits at 0.255 m and
the camera at 0.4064 m, so the two viewpoints genuinely differ: **a wall
behind a box projects into the same pixels as the box**, and without the test
the wall wears the box's colour. The room comes out striped, and striped in a
way that reads as a calibration fault rather than as a missing test.

The test compares the voxel's range in the camera frame against the DEPTH the
camera measured at that pixel. Four outcomes, one of them colours:

```
   depth AGREES with the voxel      colour it
   depth NEARER                     occluded, something is in the way
   depth FURTHER                    the camera sees THROUGH where the LiDAR
                                    says there is surface. Refuse: colouring
                                    paints the far wall onto a near voxel.
   depth INVALID                    the test cannot be run, so it is not
                                    passed. Refuse.
```

**Measured on a synthetic wall-behind-box scene** (`tests/test_colour_fusion`
group 3): 1681 wall voxels, 441 of them geometrically in the box's shadow,
and **0 of the 441 are coloured**. All 1240 outside the shadow are. No wall
voxel wears green and no box voxel wears red.

Two refinements that are not decoration:

- **the depth is MIN-FILTERED over 3x3 first.** A single pixel is a hole or a
  spike often enough to matter, and at a silhouette the pixel a voxel projects
  into can belong to the foreground while the voxel belongs to the background.
  The minimum makes the test conservative in the same direction as everything
  else: if anything nearby is nearer, treat the voxel as hidden.
- **voxels at a depth EDGE are refused outright.** Where the patch's max and
  min disagree by more than the tolerance it straddles a silhouette, the
  colour pixel belongs to neither side, and one pixel of misalignment paints a
  box's colour onto the floor beside it. It costs a one-voxel rim around every
  object and buys the whole class of fringe artifact.

An invalid pixel arrives as `+inf`, so it never wins the minimum and always
wins the maximum. That asymmetry is deliberate: **a hole must not make a
neighbour look occluded, and it MUST make the patch read as an edge.**

### 27.2 I REVERSED A DECISION, AND THE MEASUREMENT IS WHY

Two documents disagreed about where the colour fusion runs, and both were
written by me a day apart.

```
   REALSENSE_PLAN 16.1      fuse ON THE PI. Ship voxel centres out, colours
                            back. Because raw RGB-D is 933 Mbit/s and gigabit
                            is 880, so frames CANNOT cross the link.
   pi5-jetson-link-plan 3   ship COMPRESSED depth + colour, rebuild on the
                            Jetson. Measured on the real D455: 188 Mbps at
                            720p30, 74 at 848x480.
```

16.1's arithmetic is right and its premise was superseded by a measurement
taken the next day. Compressed, the frames fit in a fifth of the link.

**Two further reasons decide it even if the bandwidth were marginal**, and the
first is Pranav's own requirement:

- **THE DGX NEEDS THE FRAMES.** REALSENSE_PLAN 18.2: *"A colour pipeline that
  only keeps the fused result throws away exactly the inputs the DGX pass
  would want. Record the inputs, not just the output."* A Pi that fuses
  locally and sends only colours produces no such recording anywhere.
- **THE POSE LIVES ON THE JETSON.** Fusing on the Pi means shipping the pose
  stream across and interpolating it there, which puts the tightest clock
  budget in the design - about 4 ms - on the far side of the link. Fusing on
  the Jetson leaves pose and voxels in one process and only the frame's
  capture timestamp has to cross.

> **The rule: a design decision derived from an ESTIMATE is provisional until
> the measurement lands, even when the arithmetic is faultless. 16.1 was not
> wrong about 933 Mbit/s; it was wrong that 933 Mbit/s was the number.**

### 27.3 THE CLOCK CHAIN, WRITTEN AS LIKE-FOR-LIKE SUBTRACTIONS

CLAUDE.md 15.4 and 20.23 are the same bug twice, both with the two clocks in
ONE process. There are now three and they are on two machines. So the
conversion from "when the photons landed" to "when that was, on the clock the
poses carry" is one named cross-machine subtraction and two same-clock ones:

```
   age_s  = (t_rx_ns        - (t_capture_ns + clock_offset_ns)) * 1e-9
             Jetson realtime    Pi realtime    THE ONE CROSSING

   t_node = clock()         - age_s
             the node's own clock, the same one the poses are stamped with
```

`--clock-offset-ms` is Jetson-realtime minus Pi-realtime and it **defaults to
zero and has never been measured.** It is printed in the banner and written to
the drive log's `config` event for exactly that reason: a zero that was
checked and a zero that was assumed colour identically. REALSENSE_PLAN 16.2
derives the budget at about 4 ms (rotation at 5 m at W_MAX) and chrony over
the link reaches about 1 ms, so it is comfortable AND ONLY IF IT IS MEASURED.

Three more things that follow the same discipline:

- **the pose pushed to the camera is the RAW pose, not the LED one.** The
  camera colours geometry that was registered at the raw pose; the lead is a
  prediction for steering (20.4). Colouring against a predicted pose would
  smear every surface by the lead distance in the direction of travel. This is
  the identical reasoning that gives `cloud.submit` the raw pose.
- **a frame that cannot be BRACKETED by two poses is dropped, never
  extrapolated.** 20.4 again: a fit past the end of its own evidence is the
  window, not a measurement. A wrongly placed colour is permanent because it
  enters a running mean; a dropped frame costs 200 ms of one wall.
- **yaw is interpolated as sin/cos**, so a frame taken while the tank crosses
  pi cannot be smeared across the room by a wrap bug.

### 27.4 WHAT THE FUSION IS NOT ALLOWED TO DO

`CloudMap.colour()` already discards any sample landing where it has no voxel,
and nothing here weakens that. The boundary in one line:

> **the LiDAR owns the geometry, the camera owns the colour, and a camera that
> is wrong about where it is pointing must produce a WRONGLY COLOURED room and
> never an INVENTED one.**

`verify_fixlists` section 29 pins it behaviourally, along with the frame
directions on BOTH signs, the occlusion test on BOTH sides, and the BGR to RGB
swap - which survives every geometric check ever written and turns a red box
blue.

### 27.5 THE RECORDING FOR THE DGX

`camera_session.py` writes the four wire parts VERBATIM, beside the pose the
Jetson resolved for each frame:

```
   meta.json      intrinsics, mount, depth scale, clock offsets, and WHICH
                  CLOCK each timestamp is on
   frames.jsonl   per frame: all four clocks, the pose USED, gimbal angles
   frames/*.jpg   colour, byte for byte as it crossed the wire
   frames/*.zst   depth, byte for byte, lossless uint16
```

Nothing is re-encoded. An offline pass can then make different and better
choices than the live one did - a different occlusion tolerance, a bundle
adjustment over the whole session, a TSDF, a mesh, splats - and none of those
is reachable from a coloured voxel array.

**The size is named rather than discovered.** 26.4 item 3 records 1.7 GB of
drive logs for six minutes of driving, and frames are far larger than JSONL:
0.29 MB each at 848x480, so 5 Hz for ten minutes is 870 MB. `--camera-record-hz`
defaults to **2**, below the fuse rate on purpose (colour wants every frame,
reconstruction gains little from near-duplicates), and the recorder STOPS at
`max_bytes` and says so rather than filling the SSD. A recorder that dies at
100% full takes the drive log and the cloud save with it, and those are the
things that explain the drive.

### 27.6 A DEFECT FOUND IN `measure_near_field.py` BEFORE IT WAS RUN

That script is the one that answers Pranav's third question - how close can
the D455 see, backing the tank into a wall - and its `beam m` column was
wrong whenever the gimbal was tilted.

```
   it computed        hypot(D, h sin t)
   the wall is at     D / cos(t)
   the FLOOR is at    h / sin(t)         and the ray reaches whichever is first

   at t = 30 deg, h = 0.4064, D = 1.0 m
     printed   1.020 m
     wall      1.155 m   the ray never gets there
     FLOOR     0.813 m   this is what it actually hit
```

25% long, in a table whose entire purpose is a near-field threshold. Fixed,
with the derivation written beside it, and the table now prints a `hits`
column saying **wall** or **FLOOR** per row - because with the gimbal tilted
down the image centre often lands on the floor, and a table that does not say
which surface it measured is two different experiments in one grid.

### 27.6b `control_node_v3.py --help` HAS BEEN DEAD SINCE 2026-08-24

Found by running it, once, to check the flags this section adds were listed.

```
TypeError: %o format: an integer is required, not dict
```

`--low-channel`'s help text contains "it fired on 80-96% of fan readings".
argparse runs `help % params` in `_expand_help`, so a bare `% o` is read as
the format spec `%o`. **And it takes the WHOLE help output with it**, not just
that one line, so every flag in the node has been undiscoverable since the low
channel was turned off. Fixed by doubling the four percent signs in that
string.

Nothing could have caught it. The node runs perfectly; only `--help` crashes,
and that is the one path no test and no drive ever takes. It is invisible to
reading, too, because a percent sign in prose looks like prose.

`verify_fixlists` 29 now parses every `add_argument` help string and fails on
any percent that is neither doubled nor part of a `%(name)s` key, naming the
offending flag rather than reporting one TypeError. **Mutation tested**: put
the bare `%` back and the check fails; that is CLAUDE.md 22.10 defect 5's rule
applied on the way in rather than after a reviewer finds it.

> **The rule: a `--help` that has never been run is not documentation. And a
> string that is displayed through a format function is CODE, however much of
> it is prose.**

### 27.6c THE FIRST BRING-UP DIED ON A SOCKET OPTION THAT DOES NOT EXIST

`Publisher` and `Subscriber` both set `zmq.TCP_NODELAY`, taken from
`pi5-jetson-link-plan` section 5's tuning list. On the Jetson, the moment a
socket was opened:

```
AttributeError: module 'zmq' has no attribute 'TCP_NODELAY'
```

**There is no such ZeroMQ socket option.** libzmq sets `TCP_NODELAY` itself on
every TCP connection it opens (`tcp.cpp: tune_tcp_socket`), so the plan is
right about the GOAL and wrong about the MECHANISM, and deleting the line
loses nothing. Both call sites are gone and the plan is struck through.

**Every one of the 70 checks passed with this bug in.** None of them opened a
socket, because `pyzmq` was not installed on the machine the code was written
on, and the module is careful to import zmq lazily so that everything else
still runs. That carefulness is what let it through: the codec was tested
exhaustively and the SOCKET was not tested at all.

Fixed by installing pyzmq on the dev box and adding group 12, a real
loopback - publish a frame on a real socket, receive it on another, and assert
the depth is still bit-exact. It is SKIPPED where pyzmq is absent, and the
skip prints that the sockets are untested rather than passing quietly, because
"passed quietly" is precisely what happened here.

> **The rule: a lazy import keeps a module loadable on a machine that cannot
> exercise it, and then the tests report green about a path they never
> entered. If a dependency is optional for IMPORT, the test that needs it must
> say out loud that it was skipped.**

Mutation tested: put `TCP_NODELAY` back and the suite dies the same way the
Jetson did.

### 27.6d THE LINK WORKS, AND IT MEASURED THE CLOCK OFFSET BY ITSELF

First real bring-up, 2026-09-04, Pi and Jetson over Wi-Fi with the `--fake`
producer. 20 frames, **0 malformed**, 99.2% valid depth - which is exactly the
0.78% of pixels `FakeSource` punches out, so the depth arrived intact to the
pixel. The transport, the codec and the whole Jetson receive path are proven.

**And the link latency came back NEGATIVE**, -1.2 to -6.6 ms on 18 of 20
frames. A frame cannot arrive before it was sent. That number is `t_rx`
(Jetson realtime) minus `t_pi` (Pi realtime), so it is carrying the two
machines' CLOCK OFFSET as a bias - the Jetson is behind the Pi by that much
plus the true transit, so roughly 5 to 10 ms. REALSENSE_PLAN 16.2 derives the
budget at about 4 ms.

**Uncorrected this is not a small error, it is total and silent:**

```
   age_s  = t_rx - t_capture        NEGATIVE, about -3.5 ms
   t_node = clock() - age_s         a time in the FUTURE
   PoseBuffer.at(future)            None. Every frame. Forever.
```

Every frame would be dropped as `no_pose` while both machines worked
perfectly, and the console would report a symptom that also means "the
estimator is down". Two entirely different faults, one message.

So the worker now NAMES it: a negative age increments `clock_skew`, and the
first one logs what it is, what it will do, and the `--clock-offset-ms` value
to use as a stopgap - once, not per frame. The console puts the clock case
ahead of the estimator case for the same reason. `tests/test_colour_fusion`
group 13 pins both directions and that the warning fires exactly once.

> **A quantity that can only be produced by a fault should be tested for its
> IMPOSSIBLE values, not just its plausible ones. "Frames arrive slightly
> early" is not a fast network and there is no benign reading of it - so the
> code should say the one thing it can mean rather than letting it flow into
> an arithmetic that quietly produces nothing.**

Two things that gate did NOT prove, and they are worth being explicit about:

- **bandwidth.** The synthetic room JPEGs to 18 kB a frame at 2.4 Mbps; a real
  848x480 D455 frame is about 302 kB and 74 Mbps (pi5-jetson-link-plan section
  3). That is 17x, and it is phase 2's gate, not this one.
- **frame rate.** 16.6 fps, not 30, because `FakeSource` sleeps a full frame
  period and then renders. It is a stand-in artifact and says nothing about
  the camera.

### 27.6e THE SKEW WAS 15 ms, AND THE LINK MEASURED IT BY SUBTRACTION

chrony over Wi-Fi, then the same `--fake` probe again. 20 frames, 0
malformed, and the link latency came back POSITIVE and tight:

```
   before chrony   link = transit + (jetson - pi)   median  -3.5 ms
   after  chrony   link = transit                   median +11.3 ms
                                                    (a few Wi-Fi outliers
                                                     to 24 ms)
   => the Jetson's clock was about 15 ms BEHIND the Pi's
```

**Roughly 4x REALSENSE_PLAN 16.2's ~4 ms budget**, and it confirms 27.6d's
prediction exactly: nothing would have coloured, ever, with both machines
working.

The subtraction is the nice part. Neither number is directly observable on
its own - a one-way latency between two machines is not measurable without a
synchronised clock, and a clock offset is not measurable without knowing the
latency - but running the SAME measurement either side of chrony separates
them, because chrony drives one term to zero and leaves the other alone.

**AND 11 ms OF TRANSIT COSTS NOTHING, which is the point of measuring it
rather than minimising it.** The fusion looks up the pose at the SHUTTER
time, so latency is compensated and what survives is only chrony's residual,
about 1 ms. At 3 m turning at W_MAX that is 6 mm, comfortably inside a 4 cm
voxel. An uncompensated 11 ms would have been 6.7 cm at the same range, which
is nearly two voxels - so this is entirely a story about the CLOCK and not
about the network.

A practical note for the direct Cat6 link when it is run: the Pi ended up
following a public pool server rather than the Jetson, because a freshly
started chrony on the Jetson advertises a huge root dispersion and will not
be selected. That is fine while both machines have internet - they converge
on the same true time and agree with each other, which is all this needs. It
stops being fine on an isolated link, and the fix there is `local stratum 8`
on the Jetson so it serves confidently with no upstream.

### 27.6f THE CAMERA MOVED ONTO THE JETSON, AND THE CLOCK PROBLEM WENT WITH IT

Pranav, 2026-09-04: *"i connected the intel cam directly to the jetson so it
does not have to transfer that data to pi and then to jetson. it removes a
middle man."*

`--camera local` reads a D455 on this machine; `--camera tcp://<pi>:5556`
still reads one on the Pi. `LocalCamera` wears `camera_link.Subscriber`'s
shape - same `recv`, `close`, `received`, `malformed` - so the worker and
everything downstream is identical either way.

**For the colour cloud it is the better topology, and the reason is the
clock.** 27.6d and 27.6e are a 15 ms skew that would have dropped every frame
forever, found and fixed over two rounds of bring-up. With one machine there
is one realtime clock: `clock_offset_ns` is **0 by construction rather than by
measurement**, and there is nothing left to drift. The whole cross-machine
chain simply does not apply.

Two more things it buys:

```
   no JPEG      the network path pays q85 to fit 74 Mbps down the wire.
                Locally the frames never leave the process, so the colour
                is pristine.
   no ceiling   848x480 was chosen to fit Wi-Fi. 1280x720 is affordable
                here and is not affordable there.
```

**WHAT IT GIVES UP, and a document says otherwise so it is worth naming.**
REALSENSE_PLAN section 0 and 16.1 argued the Pi made the isolation a property
of the WIRING: *"a crash, a hung USB device, a librealsense wedge: none of it
can stop the tank."* That is discipline in code again. `CameraColourWorker`
runs on its own daemon thread and `_run` catches everything, so a wedge blocks
the camera thread alone - but it is now a promise this repo makes rather than
one the topology makes, and those fail differently.

**THE PI IS NOT RETIRED.** Its Hailo-8 is 26 TOPS of detector on a machine
with a camera port free, which is step 2 of REALSENSE_PLAN 18.5. The wire
format's part 3 is still a detection list, and a Pi publishing BOXES needs
neither depth nor colour to cross the link - which is the shape 16.1 was
right about all along.

**One thing the local path had to be taught.** It never encodes anything, so
`raw_parts` is None and the DGX recorder had nothing to write. It now encodes
ON DEMAND at the RECORD cadence - two frames a second, not thirty, and only
when someone is recording. Group 14 pins that the resulting session is
byte-identical to a networked one, depth included, with no schema drift, so an
offline pass never has to know which topology took it.

### 27.6g THE CONSOLE WAS ALWAYS ON EVERY IP - IT ONLY EVER NAMED ONE

Pranav, 2026-09-04: *"the url with the ip of the jetson never opens. i always
have to use tailscale IP for it to open the webpage. why is that."*

**The server was never the problem.** `TankServer` binds `0.0.0.0` and has
always listened on every interface. What was wrong is what it PRINTED:

```python
   s.connect(("8.8.8.8", 80))       # no packet is sent; this picks a route
   return s.getsockname()[0]        # the source address for INTERNET traffic
```

On a machine running Tailscale, that is the **tunnel**. So the banner
advertised 100.91.139.105, the operator used it because it was the address on
offer, and the LAN address looked broken - while the LAN address was working
the whole time and is the faster of the two.

`urls()` now enumerates every address (`ip -4 -o addr` on Linux, falling back
to `getaddrinfo` and then the route pick), labels each one, drops loopback and
duplicates, and sorts **LAN first and Tailscale last**, because an operator
reads the first line and the direct path belongs on it. Both banners print all
of them. An explicit `--host` still reports that address alone - offering
others would be a lie about what is bound.

The label needs no help from Tailscale itself: it hands out RFC 6598 CGNAT
space, `100.64.0.0/10`, so the range identifies it even when tailscaled is
down. `tests/test_web_console.test_addresses` pins both ENDS of that block and
both sides of it - `100.63` and `100.128` are public space and must not be
claimed - plus the 172.16-172.31 boundary, which is the other range that is
easy to get one octet wrong.

> **The rule: a service that binds a wildcard knows what it is LISTENING on
> and does not know what an operator can REACH. The honest thing is to print
> every candidate and let them pick, not to guess one and present the guess
> as the answer. This one cost nothing to find only because it was reported;
> nothing in the stack could have noticed a banner naming a working address
> while a better one went unmentioned.**

### 27.6h THE CONSOLE KEPT RESETTING, AND IT WAS THE CONFIDENCE BYTE

Pranav, 2026-09-04, with the camera on: *"its dropping everything and
scanning it again ... the point cloud is going back and forth by filling the
room and then resetting it."*

**Reproduced and measured before anything was changed**, which matters
because the first plausible suspect was the carving that landed the night
before, and it was not that. A 114k-voxel room coloured at 5 Hz:

```
   epoch bumps (every client redownloads the room)   one every 3.8 s
   cost of each                                      2.4 s of resend
   -> the console spent 63% of its life refilling a room that had not changed
```

**The chain, and no single step of it looks wrong on its own:**

```
   the wire has an ADD stream and a DEAD list and NO MODIFY, so a new colour
   on a published voxel travels as retire-then-append
     -> every re-colour adds a dead slot
   `a` was min(sample_count, 255), and the renderer blends by a/255, so a
   voxel needed 255 looks before it showed the colour the camera saw
     -> 255 retire-and-appends PER VOXEL
   dead slots reach DEAD_COMPACT_FRAC of the array
     -> compaction renumbers slots and BUMPS THE EPOCH
   an epoch bump invalidates every client cursor
     -> the whole room is resent, and the operator watches it refill
```

**The root cause is that the `a` byte was DOCUMENTED as a sample count and
CONSUMED as a blend factor.** Both halves were reasonable in isolation. Put
together they meant a voxel had to be seen 255 separate times to look right,
and each of those 254 increments cost a slot.

Two changes, and both are needed:

- **`_conf_byte()` saturates at `COLOUR_FULL_N` = 8 looks**, and it is now one
  function rather than the same expression written at three call sites with a
  fourth comparing against it. 8 is set against `PROMOTE_HITS` = 5: a
  comparable handful of camera looks to the LiDAR evidence that publishes a
  voxel at all. A real frame puts many pixels in one 4 cm voxel, so it is one
  or two frames in practice.
- **`colour()` only marks a slot dirty when the bytes it would send actually
  differ from the bytes already sent.** Exact, not a tolerance: if the byte is
  identical, sending it again is provably pointless.

Measured after, on a faithful camera - a cone of the room, many samples per
voxel, panning and revisiting - over two minutes of driving:

```
   epoch bumps    2, at 3.8 s and 8.6 s, then NONE for the remaining 111 s
   voxels fully coloured   113 967 of 113 967
```

Two resets while the room is first coloured, which is a genuine large change,
and then silence. The running mean is untouched: `k / new_n` still uses the
full unsaturated count, so REALSENSE_PLAN 3.2's "one bad glance cannot
overwrite a well-seen voxel" holds - a well-seen voxel shown a new colour
moves about two bytes toward it per frame, and `test_colour_fusion` group 15
asserts that rather than asserting it jumps.

**Two existing assertions had to change, and they were asserting the bug.**
`test_cloud_map` said "the confidence byte counts SAMPLES" and pinned `a == 1`
after one glance. The PROPERTY it was defending - one glance is not trusted
like a hundred - is unchanged and is what it asserts now: one look is
partial, `COLOUR_FULL_N` looks is full. Only the scale moved.

> **The rule: when one field is described one way by its producer and used
> another way by its consumer, both can be individually defensible and the
> system still cannot work. The renderer was the authority here - it decides
> what the byte MEANS - and nothing in the stack compared the two.**

### 27.6i I BLAMED THE MOUNT AND THE MOUNT WAS FINE

Pranav, 2026-09-04: *"its dropping everything and scanning it again ... the
point cloud is going back and forth by filling the room and then resetting
it"*, and separately *"the mount is secured and did not move for sure."*

He was right, and I had told him to go and check it. The reasoning behind
that was a claim I made up and then measured only afterwards:

> "The carve only fires when a ray demonstrably passes THROUGH a voxel, so a
> room that is not changing cannot carve."

**That is false.** Measured against the real class, parked tank, room that
never changes:

```
   identical rays every scan, no noise         0 voxels/s carved
   identical rays, 1.45 cm range noise        63
   RESAMPLED rays every scan, no noise       706
   resampled rays + 1.45 cm noise           1277      <- a real LiDAR
```

A spinning sensor does not put its beams in the same places twice. The
nearest return in an angular bin moves between scans, so voxels are carved
and re-observed continuously. **Four figures a second is what healthy looks
like**, and the robot's 1592/s is that number. The control that separates it
is the first row: freeze the ray directions and the churn goes to exactly
zero, which says the churn is SAMPLING, not geometry and not pose.

> **The rule, and it is 16.7's for the ninth time: I had a measurement
> (1592/s), invented a mechanism that explained it (drift), and sent the
> operator to inspect hardware - without ever measuring what the healthy
> value was. A rate is not evidence of anything until you know what the same
> rate looks like when nothing is wrong.**

**THE ACTUAL CAUSE OF THE RESET.** Every carve retires a slot and every
re-observation appends a new one, so `_dead` grows at the churn rate forever.
`DEAD_COMPACT_FRAC` alone compacted a 123k-voxel room every EIGHT SECONDS,
and a compaction renumbers slots and bumps the epoch, which invalidates every
browser's cursor and resends the whole room. 159 resets in a 21-minute drive.

`DEAD_COMPACT_MIN` (250 000) is an absolute floor that only binds above
`CHEAP_RESEND_VOXELS`, because **the resend cost scales with the map and the
memory saved by compacting does not**. Projected on the robot's own numbers:
one reset every 159 s instead of every 8, for 6.5 MB of held slots.

**AND THE DRIFT SIGNAL IS THE VOXEL COUNT, NOT THE CARVE RATE.** A 6 x 5 m
room is about 34 000 voxels at 4 cm; several times that means the same wall
painted at several positions. `cloud_map.MAX_VOXELS` already makes exactly
this argument for its own cap. `cloud_health.py` now says so and its old
verdict is deleted.

**LEFT ON THE TABLE, DELIBERATELY.** The carve margin is
`half-diagonal + 2 sigma of range noise` and has **no term for the angular
width of a bin**, which is what the 706/s row is. Widening it cuts churn 2.6x
(1539 -> 583/s) and measured ZERO cost to removal latency - a person's voxels
cleared in 26 scans at every setting, because the beams that pass where they
stood reach a wall metres further and a 12 cm margin cannot matter to them.
It is not applied because a more conservative carve risks the lingering
ghosts that are the whole reason the carve exists, and that trade is
Pranav's to make rather than mine.

### 27.7 VERIFIED, AND WHAT IS NOT

**Verified on this machine** (Windows, python 3.12, numpy 2.4.6, cv2 4.13,
zstandard):

- `tests/test_colour_fusion.py` **96 checks**, and it runs clean under
  `-W error::RuntimeWarning`. Group 12 is a REAL ZeroMQ round trip (27.6c)
  and group 13 pins the clock-skew warning (27.6d), group 14 the
  direct-attach recording path (27.6f), group 15 that a settled room stops
  churning the wire (27.6h)
- `verify_fixlists.py` **188/188**, 14 of them new in section 29, and the
  argparse-percent check is MUTATION TESTED: put the bare `%` back and it
  fails
- `run_all_tests.py` green with the new suite registered
- the occlusion result in 27.1, measured rather than argued
- end to end, synthetic room through the real codec into the real `CloudMap`:
  15 763 fused samples, **every one landed on a voxel the map already had**,
  the box's colour confined to 1.78-1.82 m against a box at 1.80, and every
  coloured voxel within 15.8 of 255 of one of the room's three true colours
  (which is JPEG q85 and nothing else)
- depth survives the wire **bit for bit**; colour is lossy by design
- `control_node_v3.py` imports and parses with the camera wired in, and
  `--help` renders all 26 flags again (27.6b)

**NOT verified, and it is the whole hardware half:**

- **no camera, no Pi, no Jetson, no ZeroMQ.** `pyzmq` is not installed on this
  machine, so `Publisher` and `Subscriber` have never opened a socket. The
  CODEC underneath them is tested; the transport is not.
- `pi_camera_node.RealSenseSource` has never run. `--fake` exists precisely so
  the whole link can be proved before a camera is involved.
- **THE EXTRINSICS ARE TAPE MEASUREMENTS, NOT A CALIBRATION.** REALSENSE_PLAN
  2.1: *"one pose gives a transform that is right at that pose and wrong
  everywhere else, and it will look correct in the one photo you check."*
  Until a board is solved for at five or six pan/tilt pairs the room will
  colour slightly wrong - hard to see in a screenshot, obvious as a smear
  where two walls meet. The banner says so on every launch.
- the clock offset has never been measured (27.3).

### 27.8 HOW TO BRING IT UP, in order

1. **Prove the transport with no camera.** On the Pi:

   ```
   python3 pi_camera_node.py --bind tcp://*:5556 --fake
   ```

   and on the Jetson:

   ```
   /mnt/ssd/tank_venv/bin/python camera_client.py --probe \
       --endpoint tcp://192.168.94.68:5556
   ```

   That is pi5-jetson-link-plan phase 1's gate and it needs neither a D455 nor
   a tank. Expect frames, a link latency, and no malformed count.

2. **Swap in the real camera**: drop `--fake`. `pyzmq` and
   `opencv-python-headless` have to be in the Jetson's `tank_venv`, and the
   node refuses to start the camera and says which one is missing rather than
   discovering it per frame.

3. **Fuse against a saved cloud**, still with no tank driving: `--probe
   --cloud maps/room.cloud.npz --x --y --yaw-deg`. The refusal columns are the
   diagnosis. All of them at once is an extrinsic error; `no_depth` in
   quantity is a glossy floor or a dark surface.

4. **Then arm it.** `./run_tank.sh` with `--camera tcp://<pi>:5556`, open the
   console's Cloud view, and switch the point colour to **Camera**. The hint
   line under it says how many voxels carry colour and, when none do, WHY -
   no frames, no pose, malformed, or every voxel refused.

5. **Record for the DGX** with `--camera-record sessions`. Read the size back
   off the `camera` event in the drive log before leaving it running.

**Note the wire is bounded and the room fills in progressively.**
`REISSUE_PER_SCAN` is 2000, so one colour call re-publishes at most 2000
voxels and the rest carry their colour on later calls. At 5 Hz that is 10 000
voxels a second, so a 100 000-voxel room takes about 10 seconds to finish
colouring. Measured, and it looks like a stall if you do not know it.

### 27.9 WHAT IS STILL OPEN

1. **Calibrate the extrinsics** (27.7). Everything else here is correct and
   this is the thing that decides whether the room looks right.
2. ~~**Measure the clock offset** and pass `--clock-offset-ms`.~~ **CLOSED
   2026-09-04.** Measured at about 15 ms, fixed with chrony rather than with
   the flag, and re-measured through the probe at +11.3 ms of honest transit
   (27.6e). `--clock-offset-ms` stays at 0 and should stay there: it is a
   stopgap for a link with no time sync, not a substitute for one.
3. **`measure_near_field.py` has still not been run**, and its answer replaces
   `colour_fusion.MIN_RANGE_M` - currently the 0.52 m SPEC figure, which
   `verify_fixlists` 29 pins against `box_inspect.CodeSpec`. When the measured
   table exists, BOTH move.
4. **The camera height is 0.4064 m and REALSENSE_PLAN 18.3 wants 0.50 to
   0.52.** Two independent physics arrive at the same threshold: the rear
   view, and having no floor blind disc at all. Raising it moves
   `CameraMount.base_z_m` and `measure_near_field.CAMERA_HEIGHT_M` together,
   and `verify_fixlists` 29 fails if only one moves.
5. **No gimbal is connected**, so `pan_left_deg` and `tilt_down_deg` ride the
   header as null and the fusion reads them as zero. That is correct for a
   bolted camera and it is recorded as null rather than as zero so a session
   can say which it was.
6. The Hailo detector (`pi5-jetson-link-plan` phase 3, proven at 87.5 fps) is
   not wired in. Part 3 of the wire format is reserved for it and carries an
   empty list today.

---

## 28. THE GIMBAL ON THE BENCH, AND WHAT THE 09-09 DRIVES SAY ABOUT THE CAMERA (2026-09-28)

`HANDOFF_GIMBAL.md` is still the reference for the gimbal and the camera
contract. This section is one tool fix and five findings read out of the two
2026-09-09 gimbal drives. **Nothing here has been driven.**

### 28.1 `gimbal_point.py` OVER THE NETWORK COULD NOT HOLD AN ANGLE (FIXED)

Pranav ran it at `--pan 180` against the real gimbal on the Pi, to measure the
camera's roll looking backwards:

```
   target     pan +180.00  tilt +0.00   confirmed
   MEASURED   pan  +84.87               <- averaged while still swinging
   hold       +173.63, +179.25, SILENT, SILENT, +0.44, +0.44, ...
```

Three defects with one root. `NetworkGimbal.set_target` returns as soon as the
socket has the bytes, and says so in its docstring. The tool read that as
arrival.

1. **The hold only READ.** `gimbal_server.py` parks the servo after
   `DEADMAN_S` 2.0 s without a command, so the camera swung home about two
   seconds after arriving, and `measure_camera_tilt.py` measured the FRONT
   floor as if it were the rear. At `--pan 0` this is invisible, because park
   IS 0/0, which is how it survived its first use.
2. **MEASURED averaged a camera in motion**: -95.41 on the pan-0 run and
   +84.87 on the pan-180 run.
3. **The backlash approach never happened**: the target overtook the approach
   point 0.1 s after it was sent.

Fix: one shared keepalive clock (`_Feeder`, `KEEPALIVE_S` 0.25 s, half the
server's 0.5 s warn threshold) fed through every phase, and `_arrive`, which
waits for the READ-BACK to sit inside the calibrated 1.96 deg settle band for
`STILL_S` 0.3 s under a bounded deadline, and refuses the row when it never
does. `--read` still commands nothing. The pan error is wrapped.

Verified: `tests/test_gimbal_point.py`, 10 checks, against a fake Pi with the
2.0 s deadman, the measured 0.17 s latency and 18 Hz feedback. Its group 1
reproduces the field failure before any check leans on the fake. Mutation
tested: disable the keepalive and the two deadman checks fail. **My own first
version failed check 3**: a timer per phase let the silences add up across
the hand-overs to 0.615 s, over the warn threshold. `--fake` (the serial path)
is unchanged. **Not yet run against the real gimbal.**

Suites on this Jetson after the change: `run_all_tests.py` **35 passed, 1
failed, 3 skipped**, the new suite registered and passing; the one failure is
28.8 and predates this. `verify_fixlists.py` **186 ok, 0 FAIL**, then stops
at section 29 on a missing OpenCV. Neither venv here runs it end to end: the
GPU venv has no `cv2` and the deployment venv has no `tensordict`.

### 28.2 THE PI MOVED ADDRESS - use Tailscale, `100.127.194.60`

The 09-09 drives used `tcp://192.168.94.68:5557`. The Jetson is now on
10.0.0.233 with no interface on that subnet, and the Pi took 10.0.0.133 by
DHCP, so every command went nowhere. The Pi's Tailscale address does not
move: measured one-way 6.5 to 20.6 ms on the direct path. If Tailscale falls
back to a relay the first packet measured 47 ms round trip, still inside the
sim's gimbal command-lag band. The old address is not hard-coded anywhere.

### 28.3 THE CAMERA'S 63 OBSERVATION DIMS ARE DEAD ON THE ROBOT

`camera_channel.CameraLowChannel` is built and tested and its own docstring
says it is NOT wired into `control_node_v3`. In
`drive_v3_2026-09-09_19-28-43`, camera live, the low channel read "nothing"
on **74,170 of 74,170 steps**. `model_3400` trained with `camera_low=True`,
so it trained with a live camera channel and drives with it pinned at clear.
Section 22's shape with the quiet sign. `camera_planner` is not wired either.
**Until it is, the learned aim points the camera at nothing the policy
reads.**

### 28.4 THE LEARNED AIM IS A STAIRCASE ON THE ROBOT (diagnosed, NOT fixed)

Pranav: *"it would move a couple cm and stop and repeat this super fast so it
looks very jerky."* Measured over the 961 policy-path steps (about 19 s) in
the two 09-09 gimbal drives:

```
   commanded pan FLAT inside a slew        61.8% of steps
   servo under 10 deg/s mid-slew           26.0% of report intervals
   average pan speed while moving          27 deg/s, p90 50   (ceiling 280)
   tilt on its 30 deg-down stop            90.7%
```

The cause is where `gimbal.action_to_target` integrates FROM. The sim adds
`a * rate * POLICY_DT_S` to the TRUE angle every body step. The robot adds it
to the MEASURED angle once per decision, and that lags the command by the
measured 0.17 s, 8 to 13 deg mid-slew. So each new target lands barely ahead
of the pose already commanded, the command reaches it and holds until the
next decision, and a servo at SPD 0 / ACC 0 does each stair as a burst and a
stop. The proposed fix is deployment-side: integrate from the COMMANDED pose
on every worker tick, cap its lead over the read-back, and match the rate to
what the sim trained. With a command lag of L body steps the sim's servo runs
at `22.4 a / (L + 1)` deg per body step, about 140 deg/s at `|a| = 1` and the
nominal L 7. Small sample; the staircase is in the commands themselves, which
is arithmetic rather than noise.

### 28.5 FAST-LIO DIED AGAIN, ten minutes in

`drive_v3_2026-09-09_19-28-43`: `watchdog_odom` on every step from about 600 s
to the end at 1733 s, and **40,974 of 49,655 camera frames (82%) had no
pose**. The third long drive to lose the estimator (21.7 item 3). Keep camera
recordings under about 8 minutes and check `no_pose` before trusting one.

### 28.6 CAMERA ROLL AND TILT, measured at pan 0 twice

Roll -3.78 and -3.83 deg (sd 0.01), matching 09-05's -3.76, so the camera has
not moved. **The pan-180 half was not taken** (28.1), so whether the roll is
the camera on its bracket or the base below it is still open.

Tilt read 4.39 with the gimbal reporting +0.26 down, and 4.19 with it
reporting -0.09, so the mount's own zero is 4.13 and 4.28. The 0.15 deg
spread is inside the 0.98 deg backlash that the approach step exists to pin,
and the approach was not happening (28.1). **`measure_camera_tilt.py --write`
does not subtract the gimbal's reported tilt**, while
`colour_fusion.camera_to_odom` adds it (`tilt_down_deg + tilt_zero_deg`), so
the number it writes double counts whatever the gimbal reads. Not written:
`tank_camera_mount.json` still says 4.63.

The roll error at the image edge is `lateral * sin(roll)`, and at 3 m depth
the edge of the 88.97 deg frame is 2.95 m out: **12.9 cm at 2.5 deg, 19 cm at
3.78**. `colour_fusion.load_mount`'s "2 degrees of roll is 3.5 cm" and the
mount file's "6.6 cm" are about 3x low; `measure_camera_tilt.py`'s own
printout is right. For the obstacle channel roll costs nothing, because it
fits its own floor plane every frame up to 12 deg.

### 28.7 DIRECTION, 2026-09-28

Pranav: box detection first, gimbal-assisted escape from tight spaces last.
Agreed, with an ownership split so nothing competes: the RL policy drives the
wheels, the box mission owns the gimbal and only ever hands out goals through
the console's command queue. Proposed, not yet confirmed: drive the box phase
with `model_3000`, which has no gimbal in its contract and the best hardware
record (7 of 7, section 23), because `model_3400` would aim the camera itself.
Missing for the box phase: a QR decoder (none exists in the repo), the node
wiring for `box_mission`, and the inventory log.

### 28.8 THE CAMERA PLANNER'S FOLD DOES NOT FIT 5 Hz ON THE JETSON

`tests/test_camera_planner.py` fails here and passed on the Mac it was
written on. One 848x480 fold at stride 2 takes **463.1 ms** uncontended
(437.8 ms under load) against the 200 ms a 5 Hz fold allows, 83,708 rays
marched. Stride 8 takes 54.5 ms and fits. The test's own message anticipated
exactly this ("the Jetson is slower, so re-measure there and raise
`stride`"). Nothing is affected today because `camera_planner` is not wired
(28.3), but the stride has to be chosen on this machine before it is.

---

## 29. THE WAREHOUSE DIGITAL TWIN (2026-09-29)

Pranav: *"i want to add a digital twin to the frontend. this will be for
managers that want to check their warehouse"*, then, rejecting a mesh or
splat twin: *"i want something that will look like its made from software"*
(a Sewio-style isometric cutaway was the reference), and finally the scope:
*"for now it does not have to depict a real thing... if the AMR scans the qr
code it should just add that item on one of the racks... each qr code should
associate with a given space on the racks."*

**Built, tested, rendered in a real browser engine. NOT run on the tank.**

### 29.1 What it is

A DRAWN warehouse whose racks fill in live. Nothing in the scene is
captured: walls, zones and racks come from `web/twin/demo_warehouse.json`,
and the only live input is "code X was read". ONE CODE, ONE SLOT: every one
of the 240 slots has exactly one catalogue code. A read FILLS an empty slot
(a box slides in), VERIFIES a stocked one (its tag and a lid sticker turn
green) or RESCANS a verified one; an unknown code is REJECTED and shown as
rejected, never dropped.

```
   camera frame -> twin_qr.QrFrameTap -> POST /api/scan -> twin_server.py
                   (own thread, 3 Hz)                      |
                                        Server-Sent Events v
                                        web/twin/ (three.js r186, vendored)
```

| file | what |
|---|---|
| `twin_layout.py` | the JSON expanded into racks, slots, codes; refuses overlaps, off-floor racks, a rack loaded along its axis |
| `twin_server.py` | stdlib HTTP + SSE on port 8090; state saved to `twin_data/state.json` (gitignored); `/labels` prints QR sheets |
| `twin_qr.py` | decoder, debouncer, background poster, the frame tap |
| `twin_scan.py` | read codes WITHOUT the robot stack: `--source d455`, `webcam`, `image`, `fake` |
| `twin_qr_sheet.py` | printable 8 cm labels, `--empty` for the codes that make a box appear |
| `web/twin/` | the page; `twin_logic.js` is the part with no three.js in it, tested under node |
| `camera_client.py` | `CameraColourWorker(frame_tap=...)`: every frame is offered to the tap before any gate. None, the default, is byte for byte the old worker |
| `control_node_v3.py` | `--twin URL`, `--twin-hz`, `--twin-token`; `twin` and `twin_live` in the drive log's `config` event |

**Nothing in it can drive the tank.** It is a separate process on a separate
port with no route to `tank_api.CommandQueue`, which is the reason it is not
a page on the operator console.
**Superseded 2026-10-13 (section 37):** the room twin can now send the AMR
`goto` and `cancel`, and nothing else; `--view-only` restores this.

**The AMR drawn in the twin is a STAND-IN.** The warehouse is fictional, so
there is no real pose to put it at; it drives to the slot just read so a
viewer sees where the item went. "Animate AMR" off applies every read at once.

### 29.2 How to run it

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python twin_server.py            # prints every URL
# on the robot, reading codes while driving:
./run_tank.sh --camera local --twin http://localhost:8090
# or with the robot stack NOT running (only one process can open the D455):
/mnt/ssd/tank_venv/bin/python twin_scan.py --source d455
# no camera at all:
/mnt/ssd/tank_venv/bin/python twin_scan.py --source fake --every 4
```

Labels: `http://<jetson>:8090/labels?empty=1&limit=24`, print at 100%.

### 29.3 The QR detector, measured

`cv2.QRCodeDetectorAruco`, not `cv2.QRCodeDetector`. This Orin, OpenCV 5.0.0,
one 25-module code in a noisy 1280x800 frame, 10-run means:

```
                          code 60 px      code 110 px     empty frame
    QRCodeDetector        85.7 ms MISSED  152.8 ms        64.7 ms
    QRCodeDetectorAruco  124.5 ms read    122.6 ms        11.6 ms
```

At the default 3 Hz that is about 3.5% of one core with nothing in view and
about 37% with a code in view, on the tap's own thread. **Its cost alongside a
running control loop has NOT been measured**; `--twin-hz` is the knob.

### 29.4 Five things found on the way

1. **Chrome's `--screenshot` headless mode does not run the page.** It drew
   one frame and never ticked `requestAnimationFrame`, so a working page
   screenshotted as "Connecting" with no boxes, four times, and it looked
   exactly like a broken event stream. Driving the same headless browser
   over the DevTools protocol showed the page live in 12 s with no errors.
   `?debug=1` now draws the page's own state (stage, rev, fps, AMR phase,
   last error) so a screenshot can say why. SwiftShader renders it at 1 to 5
   frames a second; `?lite=1` drops shadows for weak GPUs.
2. **A lying `Content-Length` held a handler thread forever.** Found by a bad
   test of mine. `_Handler.timeout = 15`.
3. **`hidden` loses to a CSS `display` rule**, so the demo menu showed on
   load. `[hidden] { display: none !important; }`.
4. **Two TIMING checks failed under load and pass on a quiet machine.**
   `test_cloud_map` "control thread pays under 1 ms" read 6.74 ms while a
   software-rendering browser held every core, and 0.48 ms rerun alone.
   `verify_fixlists` 24.1 read 1.06 ms on its single run of 8 submits;
   repeated six times alone it reads 0.31 to 0.47 ms. Neither file was
   touched. 24.1 is a single-draw bar with no stated distribution, which is
   13.6b's shape; left as it is, flagged here.
5. **`demo_warehouse.json` was edited outside my patches** mid-session: the
   three `label_at` positions and the dock (now 14.0, 12.6 facing 90). Kept
   as found. At `[19.5, 6.6]` "ZONE B" sits behind rack C4 from the
   default view; `[24.0, 6.7]` is visible.

### 29.5 Verified, and what is not

- `tests/test_twin.py` **43 checks**, registered in `run_all_tests.py`: the
  layout, what a scan means and that it persists, the server over real HTTP
  (event stream, token, traversal), a real OpenCV encode read back, the
  debouncer, the tap's rate limit (mutation tested: remove it and check 28
  fails, 30 copies of 30), a scan held while the server is down and
  delivered after, the tap in `CameraColourWorker` including one that
  throws, `--twin` in the node, one end-to-end frame-to-slot, and the page
  logic under node (all 240 routes from the dock clear of every rack).
- `run_all_tests.py` with `tank_venv`: **36 passed** (test_cloud_map on the
  quiet rerun), 3 skipped, 1 failed, and that one is 28.8's camera planner
  fold timing, unchanged.
- `verify_fixlists.py` via `gpu_python.sh`: 185 ok, 24.1 as in 29.4 item 4,
  then stops at section 29 on missing cv2, as 28.1 records.
- `control_node_v3.py --help` renders with the three new flags.
- The page rendered in headless Chromium through a full cycle: snapshot,
  scan, AMR drives to the slot, box placed, AMR docks, view returns to the
  overview 14 s later.

**NOT verified:** a real D455 reading a printed label at a real distance;
`--twin` on an armed drive; any browser with a real GPU; the phone layout.

### 29.6 Next, if the demo lands

The twin's frame is fictional, and a real warehouse needs the robot's pose in
the SITE frame, which is OFFICE_PLAN section 5 (no relocalisation exists).
The inventory mission (28.7: QR decoder, node wiring, inventory log) can now
use `twin_qr.QrDecoder` as its decoder rather than writing a second one.

---

## 30. ONE LOOK FOR EVERY PAGE, AND THE DOORS BETWEEN THEM (2026-09-30, IN PROGRESS)

Pranav picked the design over two rounds of mockups (artifacts
`BbaqvqvFNhcD5s8p2ow3f7` and `Ef6EWtXzVozW7ANhC7EcHP`): a welcome page of
roller-shutter DOORS (round 1, D) that also plays as the transition between
views, **Clean suite** by day, and **Night shift's colours and fonts** by
night, which follows the device's dark setting with a moon button as a
remembered override. His hard constraint: *"I want all the things i have
available to stay the same from the tank map."* So the AMR map keeps every
control, panel and view; only the palette, the Megatron name with an
**AMR map / Warehouse twin** switch, a night button and the AMR wording
change. Standing rule from him: user-facing copy says **AMR**, never tank.
Code identifiers are not renamed.

### 30.1 What landed

- `web/theme/theme.css` and `theme.js`: ONE palette for every page, the
  token names being the console's own so `web/style.css` kept its rules and
  only lost its palette. Fonts are bundled under `web/theme/fonts/` (SIL OFL,
  licences beside them), because the robot's network may have no internet.
  Night is `:root[data-mode="night"]`; at night amber means the AMR and teal
  means the warehouse, on every page.
- **The map canvas is themed.** `app.js` had its cell colours in a literal
  `COLOR` table; they now come from `--map-*` tokens through `loadPalette()`,
  re-read on every mode change, and fall back to the pre-theme colours so a
  page without theme.css (the node test stub) draws exactly as before.
- **Two origins, one choice.** The map is on :8080 (the robot) and the doors
  and twin on :8090 (`twin_server.py`), and browser storage is per origin, so
  the night choice rides the link as `?megatron_mode=` and theme.js strips it
  on arrival, leaving the console's `?token=` alone.
- `twin_server.py` is the front door: `/` serves `web/home/`, the twin moved
  to `/twin/`, `/theme/` is shared, `/api/links` reports both ports and
  whether the console answers (`probe_console`, 401/403 counts as up and
  locked). `control_node_v3` hands the console the twin's port
  (`twin_page_port`, from `--twin` or 8090) so the switch links the right
  place.
- The twin page sits on the shared bar and tokens, and its 3D scene has day
  and night palettes. A mode change RECOLOURS the scene in place
  (`onPaint`) rather than rebuilding it, so the boxes, the AMR mid-drive and
  the camera stay where they were. Lettering painted into the scene is
  redrawn in the page's own font.

### 30.2 NOT done yet

- ~~**`web/home/` (the doors page) does not exist yet**, so `/` on :8090 has
  nothing to serve.~~ **CLOSED 2026-10-01, see section 33.**
- ~~The twin's night palette has not been looked at in a browser.~~ Seen in
  headless Chromium 2026-10-01 (section 33).
- No drive, no armed run. Nothing here touches the control path beyond one
  caps field.

Verified: `tests/test_twin.py` **45 checks** (the two route checks moved to
`/twin/`, plus `/twin` without the slash and `/theme/theme.css`),
`test_frontend.py`, `test_web_console.py`, `test_gimbal_point.py` all green;
`node --check` on twin.js, theme.js and app.js.

---

## 31. THE WELD INSPECTION TWIN, AND ONE TWIN TAB WITH A CHOOSER (2026-09-30)

Pranav: *"now i want to make one similar that is a digital twin for welding.
So the AMR will have lets say 3 zones and in the zones there will be welds
present on the floor that the AMR has to go to and scan the welds for
inspection... i dont want to see both the wharehouse and the weld digital twin
so there should be an option to choose between them."*

**Built, tested, rendered and driven in real Chrome on the Mac. NOT run on
the tank.**

### 31.1 What it is

A drawn fabrication bay, `web/weld/demo_weld.json` expanded by
`weld_layout.py`: 3 zones (pipe spools, structural beams, plate seams), 16
workpieces on the floor, **48 welds, one QR code each** (`WLD-30001..30048`).
The AMR drives to a weld, reads the tag on the floor beside it, and that weld
is recorded as **PASS** (green ring and pin) or **DEFECT** (red ring, red bead,
red pin, a breathing halo, the defect type). A second read is a RE-CHECK.
Unknown codes are shown, never dropped. The opening state is "the previous
shift finished zone 1": 12 inspected, 2 defects found, 7 more waiting.

**THE GRADE IS DEMO DATA.** The AMR only reads the tag. Each weld has a fixed
seeded condition (`inspection.defect_rate` 0.16), and a scan with no grade of
its own is graded from it. A scanner that does judge welds POSTs
`{"code", "grade": "pass"|"fail", "defect"}` and that wins. The card says which
("Graded by: Demo data" or "AMR inspection"). `/api/weld/layout` never sends
the condition, so the page cannot show which welds will fail.

### 31.2 One server, two twins, the robot unchanged

`twin_server.py` serves both: warehouse at `/twin/` + `/api/...` exactly as
before, weld at `/weld/` + `/api/weld/{layout,state,events,scan,simulate,reset}`.
**The robot still POSTs only `/api/scan {"code"}`** and the server ROUTES it by
catalogue: a `SKU-` code to the warehouse, a `WLD-` code to the weld twin,
anything else recorded as unknown in BOTH feeds. A code in both catalogues
refuses to start (`CatalogueClash`). ONE AMR liveness shared by both twins.
Weld state saves to `twin_data/weld_state.json`. "Simulate inspection" walks
the round in order (`layout.order`), so repeated clicks tour the bay
methodically. `twin_scan.py --source fake --twin weld` does the same through
the real POST path. Labels: `/labels?twin=weld&pending=1&limit=24`.

### 31.3 The chooser

The switch stays `AMR map | <chosen twin>`. A chevron on the twin tab opens a
menu (Warehouse twin / Weld twin); on a twin page, clicking the current tab
opens it too. The choice is remembered in `megatron-twin` and rides every link
as `?megatron_twin=` (same mechanism as the night mode, because the console on
:8080 and the twins on :8090 are different origins). A twin page declares
itself with `<meta name="megatron-twin">`, so a bookmark sets the choice.

### 31.4 twin_kit.js, and a bug it fixed

The hall, camera, pretend AMR, effects, chips, toasts, controls, search,
picking, event stream and boot moved out of `twin.js` into
`web/twin/twin_kit.js`; `twin.js` (racks) and `web/weld/weld.js` (welds) are
only what is on the floor and what a read means. The warehouse renders the
same before and after the move, MEASURED: 16% of pixels differ between them,
and 16% differ between two renders of the SAME page (ambient-occlusion speckle
inside the racks), so the move added nothing. A single-pair pixel diff here is
not a test; it needs the same-page control beside it.

**The moon button never recoloured the 3D scene.** 30.1 says a mode change
"RECOLOURS the scene in place (onPaint)"; the painters existed but nothing
listened for `megatron:mode`. The kit does now, for both twins, and repaints
again once the night font has loaded.

### 31.5 Found on the way

- **A welding screen sealed an aisle**: 6 welds (S3, S4) had no route from
  the dock and the pretend AMR would have driven through plates. Caught by
  `tests/js_weld.mjs` route check; the screen is shorter now.
- Every closed event stream printed a `ConnectionResetError` traceback on the
  server console (the warehouse too). The stream now closes its connection.

### 31.6 Verified, and what is not

- `tests/test_weld.py` **66 checks** (49 server/state/HTTP + 17 page-logic
  under node via `tests/js_weld.mjs`), registered in `run_all_tests.py`.
  `tests/test_twin.py` still 45/45, `test_frontend` 153, `test_web_console` 150.
- Real Chrome (playwright, headless): weld page live at 60 fps, three
  simulated inspections walked B1-1 pass, B1-2 defect (Crack), B1-3 pass;
  search, card, night mode, and switching warehouse to weld and back.

**NOT verified:** a printed weld tag read by the D455; `--twin` on an armed
drive; the console's phone layout has no chevron (its button goes to the
chosen twin, whose own bar has one).

---

## 32. THE ROOM TWIN: THE LAB, DRAWN FROM PHOTOS (2026-09-30)

Pranav: *"can you make a digital twin of the room im in based on images?... i
want it to look like how the wharehouse and weld looks like nothing else. i
dont have measurements but i have images... Its a square room."*

A third twin at `/room/`, chosen from the same top-bar chooser (now Warehouse,
Weld, Room; theme.js keeps the twins in ONE table, so a fourth is one row).

**THE LAYOUT IS AN ESTIMATE FROM 13 PHOTOS, NOT A SURVEY.**
`web/room/demo_room.json` sizes the room at 5.2 x 5.2 m from things of known
size (a 0.9 x 2.1 m office door, 0.9 m lateral files, 0.74 m desk tops) and
from which wall each thing stands on. Expect furniture within roughly 10-30
cm of reality. Two tape measurements (wall to wall, both ways) would fix the
scale. The photos are in `romm images/` at the repo root: PRIVATE, untracked,
and not to be committed.

The walls, so a photo can be matched to the scene (the camera looks from the
south-east, so north and west stand). **The north and west walls below are
SUPERSEDED by section 35 (2026-10-13): the furniture was re-laid from seven
new photos.**

```
  west   whiteboard between two pinboards; wood standing desk + white desk
  north  two TVs; UR arm on its black extrusion table; filing cabinet in
         the NE corner (the photos' white work table was removed on request)
  east   oak door with a frosted sidelight; glass whiteboard
  south  two wood standing desks (3 monitors each) with a filing cabinet
```

**ITS LIVE JOB IS WELD INSPECTION, in four taped zones.** Pranav, the same
day: *"divide the space in the center of the room into 4 zones for weld
inspection. the AMR is supposed to go to each of those zones and inspect the
welds made."* This REPLACED a first version whose job was an asset check (10
QR-tagged desks and cabinets); nothing of that remains. The middle of the
floor is a 2 x 2 grid of taped zones with 0.5 m aisles for the AMR, each
holding three welded test pieces (coupons), 12 welds, `WLD-31001..31012`:

```
  zone 1 butt joints    zone 2 fillet (T) joints
  zone 4 pipe joints    zone 3 lap joints          (round order 1, 2, 3, 4)
```

It speaks the weld bay's contract exactly (pass / defect, demo grading,
re-inspection), served at `/api/room/...` by the same `WeldState`, and the
page draws inspections with `web/weld/weld_view.js`, now shared by the weld
bay and the room (rings, tags, pins, defect halos, KPIs, feed, card, search).
The zones are where Pranav asked for them; the real floor has no tape yet.
Zone rectangles are OBSTACLES for the pretend AMR: it drives the aisles and
never over a coupon.

**The robot table was turned 90 degrees and pushed flat against the TV
wall** on request ("so it does not protrude much"), freeing the middle.

**A steeper camera for the room** (`ui.iso`, 52 degrees down instead of
35): at the halls' angle the desk row along the near wall hid zone 4 behind
its monitors. The azimuth is unchanged, so the same walls stand.

**THE KIT LEARNED SCALE.** A 28 m hall and a 5 m room fill the same screen,
but lettering, the dock, the pretend AMR, its speed, the scan beam and the
route grid are sized in metres. A layout's optional `ui` block scales them
(`twin_kit.js`, "SCALE"); a layout without one draws exactly as before. Also
new in the kit: `walls.style: "office"` (no cladding ribs, a skirting strip),
door `height` and `hatch: false`, and `mountOnWall(name, obj)` so a TV or a
board folds away with its wall.

Also in the kit: `ui.zone_style: "tape"` (a see-through fill inside a
yellow and black taped edge, for zones marked on a carpet) and
`ui.zone_label_h`.

**Verified:** rendered and driven in real Chrome (overview, an orbit to the
door wall, the robot cell, a simulated round across zones 2 and 3 with a
defect, night mode); the weld bay re-checked after `weld_view.js` was split
out of it. Routes to all 12 scan points checked under node
(`tests/js_room.mjs`). **NOT verified:** a printed weld tag read by the D455;
real dimensions.

---

## 33. THE DOORS, AND THE WHOLE FRONTEND UP (2026-10-01)

Pranav: *"can you bring up the entire frontend, not just one page but the
whole thing"*. Two servers were started, and the one page that was still
missing, the doors at `/` (30.2), was built. **Nothing here touches the
control path. Not driven, not run against the real robot.**

### 33.1 How to bring the whole frontend up

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python sim_server.py     # the AMR map on :8080, a SIMULATED AMR
/mnt/ssd/tank_venv/bin/python twin_server.py    # the doors at / and every twin on :8090
```

Open `http://<jetson>:8090/`. Both print every address they listen on
(27.6g); on the LAN that is `http://192.168.94.77:8090/`. `sim_server.py`
runs the real console, controller and policy against a fake AMR in a
synthetic room and touches no hardware. On the robot, `run_tank.sh` serves the
same console on :8080 instead, and the doors find it the same way.
**Since 2026-10-06 `run_tank.sh` also starts `twin_server.py` itself**
(section 34), so on the robot one command brings up everything.

As started 2026-10-01: both detached (`setsid nohup`), `sim_server` loaded
`model_3400` through `deployed_ckpt_path()` and printed the "gimbal is not
reporting a position" warning, which is expected with no gimbal board.

### 33.2 The doors page (`web/home/`)

Round 2's design (artifact Ef6EWtXzVozW7ANhC7EcHP): a greeting, two
roller-shutter doors resting a third open, a name plate under each, and a
footer with "Open my last view next time" and the night button. **What is
behind each door is real, not a sample:**

- **01 AMR map** draws the AMR's live ray fan, heading up: the console's own
  ranges paired with `sensor_fan`'s own angles, fan rays as lines, the 13 rear
  sectors as WEDGES (15.7), the 0.36 m dead zone, the speed in the corner. The
  plate says the console's mode, battery and safety. Offline, the shutter
  stays down and says "AMR offline".
- **02 the chosen twin** draws that twin's real layout as a small isometric
  model with its live state on it, re-read every 3 s. "Choose twin" opens
  theme.js's own menu (31.3) and changes door 02 in place: the shutter rolls
  down, the new twin loads behind it, it rolls back up.
- **"Open my last view"** jumps on a fresh visit only. Arriving through any
  Megatron link (the brand button on every page) always shows the doors, and
  the AMR map is only jumped to once the console has ANSWERED, so a robot that
  is off can never trap the doors behind a dead redirect.

`home_logic.js` holds every decision with no DOM in it (status wording, the
scene built from a layout, the iso fit, the fan pairing); `home.js` only
fetches, draws and wires. The page is served at both `/` and `/home/`, so it
asks for its files by ABSOLUTE path.

### 33.3 What changed outside `web/home/`

- **`twin_server.py`.** `probe_console` now also returns `radar` (the rays to
  the millimetre, which are live, v and w), and `/api/links` carries `fan`: the
  ray directions, fan and rear counts, rear sector width, sensor offset and
  dead zone, all DERIVED from `sensor_fan` (which imports only `math`, so the
  server stays standard library only). A viewer with its own copy of the
  angles draws a fan that looks right and points somewhere the robot never
  looked (13.7 item 4). `CONSOLE_POLL_S` 2.0 -> **1.0**: a fan that jumps
  every 2 s reads as a stall, and one GET of a ~3 kB snapshot a second costs
  the console nothing measurable.
- **`web/theme/theme.js`**, four small hooks, every existing page unchanged:
  the twin menu now hangs off whatever button opened it (below it, or above
  it when more of the list fits there; right edges lined up near the screen
  edge); choosing a twin dispatches a CANCELABLE `megatron:choose`, which the
  doors cancel to stay put; `aria-expanded` and the outside-press close now
  apply to anything with `aria-controls="mg-twin-menu"`, not only the bar's
  chevron; and `window.Megatron` gained `twins()` (the TWINS table without
  icons) and `arrived` (reached through a Megatron link).

### 33.4 Found on the way

1. **A guard nobody could see fail.** `fanRays` refuses a ray list whose
   length differs from the angle list. Removing that test left the suite
   green: a SHORT list is already caught by the NaN check, so the length test
   only matters for a LONG one, and nothing tested a long one. The harness now
   does (n + 1 rays), and with the guard removed it fails. 22.10 defect 5's
   rule, met on the way in.
2. **The room's taped zones are obstacles in its layout**, for the pretend
   AMR's routing, so the first model drew them as 0.9 m blocks. And a
   cabinet's `top` is the LIST of what stands on it, not a height. Both are
   pinned by `tests/js_home.mjs`.
3. **On a phone, door 02 was wider than door 01**: its plate's one-line
   status set a min-content width the grid honoured. `minmax(0, 1fr)` on the
   door's inner grid.
4. **`pkill -f "python twin_server.py"` killed the shell running it**, because
   the pattern matched its own command line. Kill servers by PID.
5. **SIX OPEN TWIN TABS HANG THE SEVENTH :8090 PAGE, and this predates the
   doors.** Every twin page holds one Server-Sent Events stream, and browsers
   allow six HTTP/1.1 connections per host. Measured in headless Chromium:
   five held streams and a new doors page loads normally; six and it never
   runs a script. The doors page holds no stream (it polls), and eight doors
   tabs at once load fine. A manager with six twin tabs open in one browser
   will see the next one hang. **Not fixed here.** The cheap fix is for a twin
   page to close its stream while hidden and reopen it when shown; the real
   one is HTTP/2, which the standard library server does not speak.
6. **Two Claude sessions ran this same request in parallel** and both ran
   `run_all_tests.py` into ONE log file. The interleaved file ended "38
   passed, 2 failed" written over "39 passed, 1 failed", which read as a new
   failure. A solo rerun to a fresh file settled it. Give every run its own
   log, and check `ps` for a second run before reading one.

### 33.5 Verified, and what is not

- `tests/test_home.py` **34 checks** (registered in `run_all_tests.py`): the
  page at `/` and `/home/`, the fan geometry against `sensor_fan` (dead ahead
  is ray 24), the probe live, locked, malformed and offline against a fake
  console, the relay through a running server, every twin API the page uses,
  and the page logic under node against the three real layouts
  (`tests/js_home.mjs`). Mutation tested twice (33.4 items 1 and 2).
- `run_all_tests.py`, run alone: **39 passed, 1 failed, 3 skipped**. The
  failure is `test_camera_planner.py`'s fold timing, 482 ms against 200 ms,
  exactly 28.8 and untouched by this.
- Headless Chromium over DevTools, no script errors: day and night; every twin
  behind door 02 with the shutters rolled up; the AMR offline (a second twin
  server pointed at a dead console); the chooser on desktop and on a 390 px
  phone with no horizontal scroll; door 01 opening the console on :8080 and its
  switch linking back; door 02 opening the twin; the brand button back to the
  doors; and all five "Open my last view" cases (map, twin, arrived by link,
  brand with the option on, map with the AMR offline).

**NOT verified:** a real phone or a browser with a real GPU; the doors against
`run_tank.sh` on the armed robot (the probe reads the same `/api/state`, but
that has not been watched); the six-tab limit (item 5) is open.

---

## 34. `run_tank.sh` STARTS THE WHOLE FRONTEND (2026-10-06)

Pranav: *"when i run the start script with drive it only starts up the 2d
AMR map and the cloud map. It should launch everything in the frontend and
backend as well."* It started the LiDAR, FAST-LIO and `control_node_v3`
(whose console on :8080 IS the AMR map and the cloud view) and never the
doors page or the twins, which are a separate server, `twin_server.py` on
:8090 (33.1).

**Now step 0/3 starts `twin_server.py`**, before the LiDAR because it needs
nothing from the AMR (the doors page is up while the L2 spins up), with
`--console http://127.0.0.1:$PORT` so a `--port` change follows. Its log is
`logs/twin_<stamp>.log`. Rules:

- **a twin server already answering on :8090 is REUSED and left running on
  exit**; one started here stops with Ctrl-C with the rest. Decided by
  asking the PORT (`/api/links` answers 200), never by process name.
- **a failure is a warning, never a stop**: the AMR does not depend on it.
  Port held by something else: skipped and said. Not up within 15 s: its log
  tail is shown and the AMR carries on.
- `--no-twin` leaves it out. The banner now names the doors
  (`http://<ip>:8090/`) first and the AMR map second.

**A PRE-EXISTING BUG THE TEST FOUND: a stop during startup did not stop the
script.** `trap cleanup INT TERM EXIT` runs cleanup and then bash RESUMES
where it was, so Ctrl-C while waiting for the LiDAR stopped everything and
then kept waiting, up to 180 s, before dying. It never showed in normal use
because the last step is the foreground control node, whose own exit ends
the script. Now `trap 'cleanup; exit 130' INT TERM` plus `trap cleanup EXIT`.
Measured: stopped mid-startup, the script exits in 2 s (the cleanup's own
`sleep 2`) with code 130.

**And a fragility it did NOT fix, worth knowing:** preflight's "already
running" checks are `pgrep -f unitree_lidar_ros2 / fastlio_mapping /
control_node_v3`, which match ANY process whose command line mentions those
names, a shell included. It refused twice during this test because the test
command itself contained them. Harmless for an operator at a terminal; a
Claude session that launches `run_tank.sh` must not mention those names
anywhere in the same command line. Matching the real executables
(`lib/unitree_lidar_ros2/unitree_lidar_ros2_node`, `pgrep -x
fastlio_mapping`) would fix it; not done here.

**Verified on the Jetson**, LiDAR link down so with `--skip-checks` (motors
disabled), from a script file: twins started by the script answered on `/`,
`/twin/`, `/weld/`, `/room/` and `/api/links` 2 s after start and were
stopped by the cleanup (port 8090 dead afterwards); a hand-started twin
server was reused and survived the script's exit; no process left over.
`verify_fixlists` 21.1 (the CKPT literal) is untouched. **NOT exercised:**
the new banner (it prints only after `/Odometry` is live, which needs the
LiDAR), and an armed `--drive` run.

---

## 35. THE ROOM TWIN RE-LAID FROM NEW PHOTOS, TABLES KEPT CLEAR (2026-10-13)

Pranav sent seven new photos of the lab: *"This is the room layout and I want
this in the room twin. Make sure to not include the dirty things on the
tables keep it clear for the 3 tables not desks they can have a mouse
keyboard and monitor. Keep the robot arm on the table how it is and the
conveyor belt where it is but don't add anything else on them."*

**The room changed since section 32's photos.** The arm now stands on a
white table, not the black extrusion table; a conveyor belt runs along the
front of that table; the table under the TVs and the one under the
whiteboard are grey-topped white tables. Re-laid in
`web/room/demo_room.json` (still an estimate from photos, same 10-30 cm
caveat as 32):

```
  north  table-TV, grey top, bare          x 1.75-2.95  z 0.00-0.80
         robot-cell, white table + arm     x 2.95-4.15  z 0.00-0.72, arm (3.27, 0.40)
         conveyor, belt top 0.80 m         x 3.00-4.80  z 0.76-1.22, motor at the west end
         cabinet-B, now 1.0 m, 2 drawers   x 4.22-5.10  z 0.00-0.50, a monitor on top
  west   desk-A1 (wood), monitors doc + terminal, mat, keyboard, mouse
         table-W (was desk-A2), grey top, bare, same footprint z 2.10-3.30
  south  desk-D1, desk-D2: monitors (D2's east one is portrait), mat,
         keyboard, mouse. cabinet-D: nothing on top
```

**Kept clear, as asked.** Nothing from the real tables is drawn (the AMR, a
carton, a laptop, steel offcuts, the camera rig over the belt, the tripod).
The arm's table holds only the arm, which is now drawn white with grey joint
bands and a black gripper as in the photos (was UR silver and blue); the
teach pendant, paper sheets and Oreo box are gone. Desks hold monitors, a
desk mat, a keyboard and a mouse only; the spray, router, notebook, bottle,
headphones and cabinet clutter are gone, and the code that drew them was
deleted with them (no layout names them any more).

**Zone 2 had to move: the conveyor took its aisle.** Zone 2's welds are
inspected from the north, from scan points at z 1.18, which is now inside
the conveyor. Zone 2 is now z 1.85-2.55 (was 1.45-2.55), its welds at
z 2.15 (was 2.00) and its scan points at z 1.55: 0.33 m from the conveyor
and 0.30 m from the zone, against `SCAN_CLEAR_M` 0.25. The other three
zones did not move. `room_layout.py` refused nothing; the page's own route
grid (`tests/js_room.mjs`) finds every scan-to-scan and dock leg clear.

**Doors-page thumbnail.** `web/home/home_logic.js` now draws `table`
(grey or white top on legs) and `conveyor` (steel frame, black belt), puts
the arm block at the arm's own position rather than the table centre, and
stands a cabinet at its `height`. New tones `desk-grey` and `belt` in
`home.js`; the arm tone went from UR blue to light grey.

**Saved room state resets once.** The layout digest changed, so the twin
server starts the room from its opening state next time it starts (by
design, 31/32: a saved state from another layout would grade the wrong
welds). **The twin server already running on :8090 (started 11:37) still
serves the OLD room until it is restarted.**

**Verified:** `tests/test_room.py` all pass (three refusal checks updated:
the dock case names `table-W`, the near-scan case names the `conveyor`, the
zone-over-furniture case stretches zone 2 to z0 0.50 so it lands on
`robot-cell`), `test_home.py` 34/34, `test_weld.py`, `test_twin.py`,
`test_frontend.py`, `test_web_console.py` all pass. Rendered in headless
Chromium over DevTools from a private twin server on :8097, day and night,
no page errors: the three tables bare, the arm on its table over the belt,
desks with screens, keyboard and mouse only. **NOT verified:** a real GPU
browser; the furniture positions against a tape measure.


**Follow-up the same day: chairs only at the brown desks.** Pranav, from a
screenshot: *"remove the chair on the white table and only keep the chairs
on teh brown tables."* `chair-A2` (at `table-W`, the bare white table on the
west wall) is deleted from `demo_room.json`. Three chairs remain: `chair-A1`
at `desk-A1`, `chair-D1` at `desk-D1`, `chair-D2` at `desk-D2`, all wood
desks. Nothing referenced `chair-A2` by name. The doors-page thumbnail draws
chairs from the layout, so it follows on its own. The room's layout digest
is the hash of the whole file, so a saved room state resets ONCE more on the
next twin-server start. `test_room.py`, `test_home.py` 34/34 and
`test_weld.py` pass; rendered in headless Chromium from a private server on
:8097, no page errors, the white table with no chair. (No twin server
was running on :8090 by the end of this session.)

**The AMR starts where it really starts: 220 cm from the TV wall, 67 cm
from the door wall** (Pranav's tape, 2026-10-13). TV wall = north (z 0),
door wall = east (x 5.2), so `dock` is now x **4.53**, z **2.20** (was
4.85, 2.30). Read as the distance to the AMR's CENTRE, because `dock` is
where the twin draws the AMR's centre; if the tape went to the nearest
edge instead, the centre is about 0.15 m further in. `heading_deg` 180
(facing west, into the room) is unchanged and was not measured.

**All four zones moved 0.20 m west to make room for it**, welds, scan
points and labels with them; z unchanged. The measured start was 0.08 m
from zone 2's east edge against `SCAN_CLEAR_M` 0.25, and the zones are a
drawing (no tape on the real floor) while the start is a measurement.
Now zones 1/4 x 1.30-2.55 and 2/3 x 3.05-4.25, the dock 0.28 m from
zone 2, and the 0.5 m aisle between the columns kept. The block is also
more central than before (offset east 0.18 m, was 0.38). Rejected:
shrinking zones 2 and 3 (crowds the coupons) and moving only 2 and 3
(the middle aisle would drop to 0.30 m, under two route inflations).
`test_room.py` check 19's coupon-outside-zone probe moved by the same
0.20 m (x 1.60 -> 1.40), since 1.60 is now inside zone 1. All 80 room
checks pass, including every route from the new dock (js_room [71]-[74]);
`test_home` 34/34, `test_weld`, `test_twin`, `test_flowchart` pass.
Rendered overview and top view from a private :8097 server, no page
errors, the AMR level with zone 2's middle and clear of its tape. Layout
digest changed again, so the saved room state resets once.

---

## 36. THE ROOM TWIN'S AMR IS THE REAL ONE (2026-10-13)

Pranav: *"when the AMR moves the AMR in the room twin should also move
exactly like that so it will look like the AMR is driving in the twin room
and will be easier for the user to know what room and where it is located
at."* Built, tested end to end against a stand-in console, rendered in
headless Chromium. **NOT run on the robot.**

### 36.1 How the pose gets there

```
control_node_v3 snapshot: pose (chassis, FAST-LIO frame) + odom_origin
   -> webserver /ws?maps=0&readonly=1      state only, commands refused
   -> twin_server.stream_console           10 Hz, one connection
   -> twin_server.room_pose                room x, z, yaw, anchored at `dock`
   -> SSE `pose` on /api/room/events only  and `room_pose` in /api/links
   -> twin_kit.js live AMR                 and the doors page's room door
```

**THE ANCHOR.** FAST-LIO's frame starts where the LiDAR was when FAST-LIO
started, and the node turns the sensor pose into the chassis by subtracting
the 5.75 cm offset and adding the -5.33 deg mount yaw, so at the start spot
it publishes (-0.0575, +0.0091, -5.33 deg), not zero.
`control_node_v3.odom_origin(source)` publishes exactly that pose in every
snapshot (`snap["odom_origin"]`), from the same `off`/`yaw_off` the source
applies. `room_pose` takes the pose relative to it, turns it by the dock's
heading, and adds the dock. Anchoring at zero instead puts a metre of driving
**10.4 cm** sideways (measured, test group 2).

**HOW TO USE IT: put the AMR on its start spot BEFORE `./run_tank.sh`,
facing the dock's heading.** The dock is the tape-measured start (35, follow-up:
x 4.53, z 2.20). **`heading_deg` 180 (facing west, toward zone 2) has NOT been
measured**; if the AMR really starts facing another way, every drive is drawn
rotated by the difference, so set `dock.heading_deg` to match. FAST-LIO
restarted somewhere else moves the anchor with it; restart the stack with the
AMR back on the dock.

### 36.2 Why a stream and not a faster poll

`webserver._Handler.log_message` prints every HTTP request in the operator's
terminal, so the twin server's old 1 Hz `/api/state` probe already printed a
line a second there, and 10 Hz polling would print ten. `/ws?maps=0` sends
state frames only (the console otherwise pushes the map and colour cloud to
every client, with per-client cloud deltas); `?readonly=1` makes the robot
refuse every command on that connection with an ack, before the queue. Two
lines per connection on the robot's terminal, measured. The HTTP probe stays
as the fallback (`stream` in `/api/links`' console status says which:
`live`, `no-ws`, `down`, `locked`...); an HTTP-only console still moves the
AMR once a probe without flapping to lost.

**Found on the way:** the console's websocket write loop slept `min(next_state,
next_map) - now`, and `next_map` never advances when no maps are sent, so with
no `map_source` it was a busy loop. Fixed for both cases.

### 36.3 What the page does

- From the first pose a page sees, the AMR is the robot's: the stand-in is
  off, reads land at once with the scan beam drawn from the robot when the
  target is in reach, and nothing else moves it. It eases toward each pose
  over ~0.12 s and jumps rather than slides past 1 m.
- **Stale** after 3 s with no pose (`LIVE_STALE_S`; 10 a second expected), or
  at once when the robot reports `watchdog_odom` or `diverged`, or when the
  server loses the console. The AMR stays where it was last seen, its ring
  dims, and the chip says **AMR position lost** with the reason. It never goes
  back to pretending; a reload does.
- The chip reads **AMR live** with the robot's mode in its tooltip. A page
  opened mid-drive is handed the last pose right after its snapshot.
- The doors page's room door draws the AMR where it is (eased between its
  1 Hz polls) instead of parked at the dock, and its plate says "AMR live" or
  "AMR position lost".
- `amr_scale` 0.36 -> **0.305**: the AMR is now drawn at its real 1 ft length.
- **sim_server is never drawn in the room.** Its source has no LiDAR
  calibration, so `odom_origin` is None and the twin moves nothing;
  `/api/links` says `room_pose_note: "unanchored"`.

### 36.4 Verified, and what is not

- `tests/test_room_live.py` **18 checks**, registered in `run_all_tests.py`:
  the conversion over 3 frames x 4 docks x 6 motions; the anchor through the
  REAL `Ros2SourceV2._odom` with the real calibration files; the stream flags
  on a real `TankServer` (zero `map_source` calls, a command refused); the
  twin following a real console (10.0 poses/s, room stream only, 2 printed
  lines, late joiner, distrusted pose, console loss said once, unanchored
  console drawn nowhere); the HTTP-only fallback. **Mutation tested**: a
  flipped room axis, the read-only refusal removed, the maps flag ignored and
  a zero anchor each fail it.
- `tests/js_home.mjs` 3 new checks (37/37 in `test_home.py`); `test_twin`,
  `test_weld`, `test_room`, `test_web_console`, `test_frontend`,
  `test_flowchart` pass; `test_cloud_map` passes ALONE (its sub-millisecond
  check failed while the software-rendering browser held the CPU, 29.4 item 4);
  `verify_fixlists` via `gpu_python.sh`, run alone, 186 ok and 0 FAIL, then
  stops at section 29 on `zstandard` missing from the GPU venv, as before.
- Headless Chromium against a stand-in console (`webserver.TankServer`
  publishing a scripted drive with the real calibration's origin): the AMR
  started on the dock, turned left into the aisle south of zone 2, right, and
  stopped at x 2.78, z 2.80 facing west, exactly the script's 1.75 m forward
  and 0.60 m left; mid right-turn it was drawn between south and west; after
  the console stopped the chip read "AMR position lost". With full shadows
  SwiftShader drew under 1 frame a second and the page fell behind the
  stream; `?lite=1&ao=0` kept up (5.6 fps, every pose fresh).

**NOT verified:** a drive on the real AMR; the dock's heading; how far
FAST-LIO drift moves the drawn AMR over a long drive (nothing re-anchors it).

---

## 37. TAP THE ROOM TWIN AND THE AMR DRIVES THERE (2026-10-13)

Pranav: *"i want to be able to click on the room twin and have the AMR drive
there. It should act like a goal and like the AMR map."* Built, tested end
to end against stand-in consoles, driven in headless Chromium. **NOT run on
the robot.** This REVERSES 29.1's "nothing on :8090 can drive the tank", on
his request, as narrowly as it could be done.

### 37.1 What it does

The AMR map's own flow (`web/app.js` proposeGoal), so the two screens behave
alike:

```
tap the room's floor   -> amber pin, bar: "Drive to this spot · 2.46 m away"
                          (+ "on a table in the drawing; the AMR's own map
                          decides" when the tap lands on drawn furniture/zone)
Go                     -> the ROBOT answers: "Driving 2.5 m", "moved clear of
                          a wall", or "Can't go there: <its reason>"
while driving          -> green pin + route ribbon from the robot's OWN goal
                          and path, bar "1.6 m to go by its route" + Stop
arrival                -> robot clears its goal, note "arrived": "Arrived"
Stop / Esc             -> the robot's cancel / drop the pending tap
```

The pin and route are drawn from the robot's state, not the tap, so a goal
set on the AMR map shows on the twin too.

### 37.2 The path, and what can and cannot get through

```
room page  POST /api/room/goal {x, z}   twin_server.do_room_goal
           POST /api/room/stop          twin_server.do_room_stop
   -> room_to_odom (exact inverse of odom_to_room, round trip 2e-15 m)
   -> console POST /api/cmd?wait=1 {"cmd": "goto", x, y}   (or "cancel")
   -> the robot's queue, arbiter, planner and safety layer, unchanged
   <- the robot's Ack, its accepted goal turned back into the room
```

- **Only `goto` and `cancel`** (`twin_server.TWIN_COMMANDS`), only from the
  room twin. No estop, manual drive, mode or map commands.
- **Only on a live position**: refused (409) with no pose, a pose over 3 s
  old, or one the robot distrusts (`watchdog_odom`, `diverged`). A goal is
  turned into the robot's frame through the anchor, so a tap on a page
  drawing a lost AMR was aimed at a picture. Stop needs no pose.
- **Off the floor or not numbers**: refused (400) before anything is sent.
- **`twin_server.py --view-only`** (`run_tank.sh --twin-view-only`): both
  refused (403); the page says the screen only watches.
- **The robot's map decides reachability**, not the drawing (furniture is
  estimated from photos, the zones have no tape yet).
- `run_tank.sh --token X` now also hands X to the twin server
  (`--console-token`), or it could neither follow nor drive a locked console.

**`webserver.py` `POST /api/cmd?wait=1`** returns the control loop's ack
(it waits on the same reply closure as the WebSocket), or 504 after
`CMD_WAIT_S` 3 s. Without `?wait=1` it is the old fire-and-forget 202. An
older console answering 202 makes the twin say the goal was SENT, never that
the robot took it.

### 37.3 Found on the way

- **The chip's mode words never matched**: 36 keyed them lowercase and the
  robot sends `AUTO`/`IDLE`. Fixed.
- **`test_room.py` and `test_weld.py` followed the machine's own console**
  (the default :8080). With Pranav's live robot running there, its real pose
  appeared on the test's room stream and two checks failed. Their server
  helper now passes `console=""`. Nothing in any suite sends a command to
  :8080; every drive test uses its own stand-in console.
- **A live session ran on old code during this work.** `run_tank.sh` was
  started at 18:23:48; `twin_server.py`'s goal code and `webserver.py`'s
  `?wait=1` landed after, so that session's twin server has no goal endpoint
  (a tap answers "unknown endpoint") and its node has the old `/api/cmd`.
  **Restart `run_tank.sh` fully** (Ctrl-C, run again) before using it; do not
  restart only the twin server against a node from before 18:25.

### 37.4 Verified, and what is not

- `tests/test_room_live.py` **33 checks** (15 new): the goal reaches the
  robot as 1 m along its own heading to the millimetre, its ack verbatim, a
  nudged goal drawn where the robot put it, a refusal and its reason, the goal
  and route back on the stream, Stop as cancel; and nothing reaches the robot
  off the floor, on a lost or distrusted pose, from a view-only server, for
  any other command, or to a locked console without its token; a loop that
  never answers is a 502 after 3.0 s; an older 202 console is "sent".
  **Mutation tested**: dropping the command whitelist or the freshness check
  each fails it.
- `test_room` 80/80, `test_weld`, `test_twin`, `test_home` 37/37,
  `test_web_console`, `test_frontend`, `test_flowchart` pass.
- Headless Chromium against a stand-in console that drives to its goal (the
  real `TankServer`, `CommandQueue` and `Ack`): tap at (2.80, 3.95) -> bar
  "2.46 m away" -> Go -> the robot received goto (1.8276, 1.5908), matching
  the hand calculation (1.73 m forward, 1.75 m left, turned by -5.33 deg);
  "Driving 2.5 m", route drawn, "1.6 m to go", arrived 0.247 m from the tap,
  bar gone; a second goal stopped with Stop (robot got `cancel`), a third
  arrived with the "Arrived" toast.

**NOT verified:** a goal on the real AMR; that the robot's planner accepts
spots the drawing shows as free (its map, not the drawing, decides); a phone.

---

## 38. THE LAG, AND model_4000 AGAIN (2026-10-15)

Pranav: *"the biggest problem i have is the lag ... the model thinks that it
moved before it actually did and sometimes overshoots it by a lot."* The
answer was asked for first, with no code changed; then a plan was agreed:
**stay on FAST-LIO (no Point-LIO), do the fixes that need no retrain first,
one per drive, and only then the training changes.** Phase 2 (sim latencies
matched to the robot, action history or a recurrent policy, lighter command
EMA, 25 Hz decisions) is deliberately NOT being prepared in parallel.

### 38.1 THE CONTROL LOOP STALLS AGAIN, the August shape

`analyse_drive.py` on the AUTO steps of the two newest drives with autonomy
(model_3400 in both):

```
                              09-09 19:28     10-13 18:24     section 23
   AUTO loop rate               23.1 Hz         31.4 Hz         51.2 Hz
   AUTO time in steps > 80 ms     70%             55%            (12.2% latched)
   steps over 40 ms of work      25.8%           20.5%            0.2%
   `pub` stage p95             129.4 ms         90.6 ms
   route rebuild p95 / max    248 / 309 ms    184 / 249 ms    22-27 ms (22.12)
   overshoot, clean map           -          median 78, p90 129 (14 crossings)
```

At 2 rad/s every 100 ms stall is 11.5 deg on a latched command nobody chose,
and the simulator has no stalls. This is the fault whose fix took the AMR from
0 of 2 goals to 7 of 7 in section 23, back through a different stage.

**What `pub` is.** The timer covers `_publish`, `_refresh_map_cache` and the
1 Hz cloud/camera log events. The slow steps come at about 5.5/s, matching
`MAP_CACHE_HZ` 5 and not the 10 Hz snapshot; they happen in AUTO, MANUAL and
IDLE alike while the map is changing (10-13: 17.5%, 16.4%, 5.5% of steps over
40 ms) and vanish once it stops (the AMR sat in ESTOP from minute 8 for ~2.8 h:
0.0%). 10-13 had the camera, gimbal and twin flag all OFF, so none of those is
required for it.

**The work itself is small.** Measured on the Jetson, quiet: `encode_rle` on
`maps/room.npz` (320 x 400, 2553 runs) 2.8 ms; synthetic 300 x 300 at 15%
speckle, 23013 runs, 18.9 ms. The pure-Python loop costs ~0.8 us per run.
Two unrelated stages running 8-10x slower on the robot than standalone (this
and the route rebuild) reads as the CONTROL THREAD BEING STARVED by other work
in the same process, not one slow function. **A hypothesis, not yet tested.**

**Prime suspect: the 3-D cloud map**, display only, nothing steers on it.
`fold` 74 -> 142 ms per scan as it grows to 157k voxels, and 562 scans
dropped by minute 7.5 of 10-13. But 10-07 (MANUAL only) carried the same cloud
load with 0.1% of steps over 40 ms, so something else also differed; the most
likely is a browser with the console open, which the drive log does not
record (the node's stdout is not saved). **The test needs no code:**
`--no-cloud` exists and `run_tank.sh` passes it through. If the stalls go,
the cloud map is the cause; if not, drive once with no console page open.

### 38.2 FAST-LIO does work on its only thread that nobody reads

`FAST_LIO_ROS2` spins one node on one thread (`rclcpp::spin`). With
`map_en: true` a 1 Hz timer on that thread appends the current scan to
`pcl_wait_pub`, which is never cleared, and `toROSMsg`-copies the WHOLE cloud
every second (`laserMapping.cpp` `publish_map`). Its cost grows for the whole
drive and the next scan and `/Odometry` wait behind it. Nothing in this repo
subscribes to `/Laser_map`, `/path` or `/cloud_registered_body`. Planned:
`map_en`, `path_en`, `scan_bodyframe_pub_en` false in BOTH the `src` and
`install` copies of `unilidar_l2.yaml`; keep `scan_publish_en` and
`dense_publish_en`. **Read from the source, not measured**; check with
`ros2 topic delay /Odometry` over 15 minutes, before and after. It may also
be behind FAST-LIO dying ~10 minutes into long drives (21.7 item 3, 28.5);
that is a guess. (The per-scan PCD save block is commented out in this
source; `pcd_save_en` only writes at shutdown.)

Two facts from the L2 driver (`lidar_headless.launch.py`), both useful later:
`use_system_timestamp: True`, so `/Odometry`'s `header.stamp` (FAST-LIO's
`lidar_end_time`) is on the Jetson's clock and the pose's true age is
measurable per message; and `cloud_scan_num: 18` per cloud message.
`time_offset_lidar_to_imu` is 0.0 with `time_sync_en: false` and no record
here says it was ever calibrated.

### 38.3 Point-LIO, considered and not adopted

Same lab as FAST-LIO; it fuses every point at its own time and treats the IMU
as a measurement. Its "4k-8kHz" odometry (README) is still emitted when a
whole cloud message is processed (`sync_packages` waits for
`last_timestamp_imu >= lidar_end_time`), so it is time resolution, not
freshness, and the L2 already gives FAST-LIO small batches (odom 39-41 Hz,
arrival age median 14 ms on 10-13). What it could fix is estimator lag in
transients (16.1: FAST-LIO 7-8 cm short while accelerating, ~218 ms). Costs:
Unitree's L2 version is ROS 1 Noetic; it has a `gravity_align` switch that
would double-correct the 29.5 deg mount tilt the node already removes (11.3);
every FAST-LIO calibration would need re-verifying; it publishes no twist
either. Pranav: stay on FAST-LIO. If ever revisited: an offline bag A/B.

### 38.4 THE CAMERA IS GONE, AND model_4000 DRIVES AGAIN

Pranav removed the Intel D455 on 2026-10-15. `model_3400` (263 inputs, 4
actions) trained with a live camera channel and two gimbal outputs, so on a
camera-less AMR those inputs never fire and the aim outputs go nowhere.
`model_3000` and `model_4000` are both 258 inputs, 2 actions, no camera. On
every drive log of each whose loop ran at 43.5 to 50 Hz:

```
                          model_3000              model_4000
   drives, distance       8, 207 m                3, 66 m
   goals reached          40 of 70 (57%)          13 of 22 (59%)
   rotation per metre     123 deg/m               117 deg/m
   overshoot, median      18-56 deg (6 drives),   5, 12, 21 deg
                          1 deg on a 7th
   best drive             7/7, ovs 34/68          6/7, ovs 5/24 (09-03 17:49)
```

Goals are understated for both (goals cancelled, estop and diverged
latches). `model_4000`'s two bad drives (09-03 21:24, 1 of 4; 09-04 12:45,
0 of 5) ran with the loop at 31 and 21 Hz, the second with the camera live.
Small samples on different days: "at least as good", not a measured win.
`model_4000` has still never been graded frozen in sim.

**Applied:** `tank_api.DEPLOYED_CKPT` and `run_tank.sh`'s `CKPT` are
`checkpoints/2026-08-30_15-40-11/model_4000.pt`, each with the reason beside
it; the `POSE_LEAD_S` rationale names it (verify_fixlists 22.9). The
`model_3400` text in both files is kept as the record of 09-09 to 10-15.
Sim-tool usage examples (`play_v2`, `play_v2_deadband`, `view_v2`,
`profile_sim_step`, `gpu_python.sh`, `train_v2 --resume_ckpt`) still show
`model_3400` as an example path, deliberately: they are about passing a
checkpoint, and which one phase 2 resumes from is not decided.

**Verified:** `bash -n run_tank.sh`; `py_compile`; the node's own startup
sequence (`checkpoint_gimbal_mode` -> `configure_gimbal` -> `bind_runtime` ->
`TankPolicyV3`) loads it as contract `off`, OBS_DIM 258, N_ACT 2, the policy
aiming no camera; `verify_fixlists` via `gpu_python.sh` 186 ok, 0 FAIL,
including all five 21.1 checks and both 22.9, stopping at section 29 on the
missing `zstandard` exactly as in 36.4. 32.2 sits past that stop and was
checked by hand: the file has 258 inputs and the node infers `off` with
"258" in its reason. **NOT driven.** Read line 2 of the next drive log for
the checkpoint before anything else (18.1).

### 38.5 Phase 1, in order

1. One baseline drive on `model_4000`, then the same goals with `--no-cloud`
   (38.1). Grade both with `analyse_drive.py` sections 3 and 6.
2. FAST-LIO yaml (38.2).
3. Fix the loop stall at its measured cause; target under 1% of steps over
   40 ms and ~50 Hz in AUTO. Plus `nvpmodel -m 0`, `jetson_clocks`, RT
   priority for the control process.
4. `ros2 topic delay /Odometry` to split FAST-LIO's ~126 ms into processing
   and filter lag; check the LiDAR-IMU time offset.
5. `--pose-lead` 0.24 against 0.13 on the open-floor 180 (the led pose was
   5-84 ms in the FUTURE in August, 22.9/23.5).
6. The L2 IMU gyro for obs 14 and for bringing the heading up to date from
   `header.stamp` (code, behind a flag).

---

## 39. PHASE 1 STARTED: THE STALL HAS A NAME (2026-10-15, later)

Pranav: *"start phase 1 for the lag work."* Before the baseline drive, the
38.1 stall was taken apart on the bench and in the existing logs. **Nothing
here has been driven, and no control-path code has changed yet.**

### 39.1 THE PUBLISH STAGE WAITS ON THE CLOUD MAP'S LOCK

`_publish` (10 Hz) and the 1 Hz `cloud` log event both call
`_cloud_health()`, which calls `CloudMap.stats()`, which takes
`CloudMap._lock`. The cloud worker holds that same lock across
`_observe_locked + _reissue_locked + _compact_locked`, the bulk of every
fold, and a fold costs 74-152 ms on the robot by minute 6. So the control
thread sits in `stats()` until the worker lets go. Not CPU starvation and
not the GIL: a plain lock wait on a display-only map.

**From the logs**, per 1 s window between `cloud` events, the mean `pub`
cost against the worker's busy time (fold ms x scans folded per second):

```
                          corr(busy, pub)   corr(fold alone, pub)
   drive 2026-10-13 18:24      +0.79              -0.43
   drive 2026-09-09 19:28      +0.88              -0.30
```

Busy time predicts it and fold time alone does not, which is what a lock
wait predicts: the chance of arriving while the lock is held is the
fraction of time it is held. Where the worker stopped folding (FAST-LIO
silent, 39.4) `pub` fell to 0.3 ms.

**On the bench** (scratch script, synthetic 5.2 m room, 20 000-point scans
at 10 Hz into a real `CloudMap`, a 50 Hz stand-in loop calling the same
`stats()` at 10 Hz, fold 61 ms):

```
                         stats() p50   p95     max     steps over 20 ms
   blocking (today)        0.07 ms    40.5    50.5        5.25%
   try-lock, else cached   0.05 ms     0.1     0.13       1.0%   (all route rebuild)
```

A first bench run showed NO wait, because its scan and its publish ran on
the same 100 ms clock and the publish always landed before the worker took
the lock. Jittering the scan period by +/-10 ms, as a real LiDAR drifts
against a 10 Hz timer, brought it back. A bench with two timers on one clock
can hide a lock wait completely.

### 39.2 `analyse_drive.py` SECTION 6 NEVER SHOWED THE PUBLISH STAGE (FIXED)

It took the stage names from the FIRST timed record, and the node fills
`log` and `pub` only after writing a step, so the first record never has
them. Every section 6 table ever printed left `pub` out and counted it as
"unaccounted". 38.1's "10-07 carried the same cloud load with 0.1% of steps
over 40 ms" came from that: with the fix, **10-07 has 10.9% of steps over
40 ms, `pub` 84% of their work, `pub` p95 54 ms.** 10-07 was not an
exception; it had the same stall, milder because its fold was smaller.
Now the union of every record's stages. Note `log` and `pub` in a record
are the PREVIOUS iteration's.

### 39.3 THE ROUTE REBUILD IS ITS OWN COST, NOT STARVATION (hypothesis killed)

38.1 read the 184-249 ms rebuild against 22.12's 22-27 ms as the control
thread being starved. Measured alone on this Jetson, no cloud worker, no
robot, on `maps/room.npz`: **196 ms**. With the cloud worker folding beside
it: 193-196 ms. Starvation adds nothing measurable.

The cost is `wavefront.wavefront`, min-plus relaxation over the whole plan
grid: 163 of the 175 ms, 158 iterations x eight shifted copies of a
200 x 160 grid (the map is 16 x 20 m at 5 cm, planned at 0.1 m, and
`through_unknown` makes all of it reachable). 22.12's 22-27 ms were on 8
and 16 m maps; work grows with cells x iterations, so it grows faster than
the map. It runs every `FIELD_REBUILD_S` (2 s) on the control thread, which
is the whole of the remaining 1% of slow steps on the bench.

scipy cannot replace it here: the system scipy 1.8 refuses numpy 2.2.6.

### 39.4 FAST-LIO, read from its source before anything is changed

- **`map_en: true` feeds `map_save`.** `publish_map` appends the current
  scan to `pcl_wait_pub` once a second and re-serialises all of it;
  `save_to_pcd` (the `map_save` service, to `map_file_path`
  `/home/jetson1/scan_output.pcd`) writes that same buffer. Turning
  `map_en` off empties any map saved that way. The file there is dated
  2026-06-27. Nothing in this repo calls the service or reads the file.
- **`pcd_save_en` saves nothing per scan**: its per-scan block is
  commented out, so `pcl_wait_save` stays empty (38.2 had this right).
- **In 10-13 FAST-LIO went silent at t = 404 s of the drive log** (the
  last odom; `oage` 253.7 s at t = 658) and the cloud worker's scan
  counter froze at 3992 at the same moment, while the process printed no
  error and was not reported dead. Its log holds 4930 cloud conversions,
  about 8 minutes of scans. The operator's ESTOP was at 399 s, 5 s
  earlier. `map_en`'s buffer at that point is about 420 scans; whether it
  is the cause is NOT measured. Recording FAST-LIO's memory over a drive
  would settle it.

### 39.5 The power mode in 38.5 item 3 names the wrong mode

`/etc/nvpmodel.conf` here is `nvpmodel_p3767_0003_super.conf`. Mode 0 is
**15W** (CPU max 1.498 GHz), the CURRENT mode 1 is 25W (CPU max
**1.344 GHz**, the lowest CPU cap of the three), mode 2 is MAXN_SUPER (CPU
uncapped, 1.728 GHz on this part). The governor is `schedutil`. 38.5's
`nvpmodel -m 0` would lower total power while raising the CPU clock 11%;
MAXN_SUPER raises it 29%. Which one, and whether the supply allows it, is
Pranav's call (asked).

### 39.6 DECIDED, AND THE LOOP FIX IS WRITTEN (not driven)

Pranav, 2026-10-15, four answers:

- **Drive order:** (1) baseline on `model_4000` with the OLD loop, (2) the
  loop fix, (3) the FAST-LIO yaml, each its own drive. No `--no-cloud`
  drive: the bench already explains the stall. Both loop fixes share drive
  2 because `tms` times each stage, so the log separates them.
- **Route rebuild:** background thread, with a switch that runs it inline.
- **FAST-LIO:** `/Laser_map` and `scan_output.pcd` are not used, so
  `map_en`, `path_en` and `scan_bodyframe_pub_en` go off in both copies.
  **NOT APPLIED YET, on purpose:** it is drive 3, and editing it now would
  put it under drives 1 and 2.
- **Power mode:** stays at 25W until the loop fix is measured.

**What changed** (`cloud_map.py`, `world_planner.py`, `control_node_v3.py`):

1. `CloudMap.stats(block=False)` takes the lock only if it is free, and
   otherwise returns the last answer (at most one fold old) with fresh
   `scans_dropped` and `stale: True`. `_cloud_health()` uses it.
2. The route REFRESH (every `FIELD_REBUILD_S`, or when the map pads under
   the field) runs on a one-thread `ThreadPoolExecutor`. The control thread
   builds the field copy and the key (about 3 ms; `build_route` gained
   `key=`, so the worker never reads the live map) and keeps descending the
   old field until the new one lands. The new field is stamped with the
   time its map was copied. `wp.same_goal` decides whether a field is for
   the current goal whatever the map did.
3. A NEW goal still builds inline, so the console's "Can't go there"
   answer is unchanged. `goto` now SEEDS the cache with the field it built:
   before, the first replan after a goto built the same field again, two
   ~200 ms blocks per goal.
4. A goal that `build_route` refuses (off the map, inside an obstacle,
   outside the fence) is retried on the worker, not inline every 5th step.
5. `--blocking-loop` restores the old refresh, the old goto and the
   blocking read byte for byte. Printed in the banner (`LOOP      :`),
   logged as `blocking_loop` in the `config` event. EXPLORE still rebuilds
   inline on every call (its goal moves to a new frontier each time); not
   used in phase 1.
6. Each background build writes a `route` event: `ms`, `lag_ms`, `ok`,
   `reason`. The build is no longer in `tms`.

**Measured on the bench, this Jetson, `maps/room.npz`** (scratch
`bench_gil.py`; per-step work = a descent, a 258 x 128 matmul, some
python):

```
                      step work p95   p99    max     steps > 20 ms   build
   no build              3.01 ms     3.16    39.7       0.07%          -
   build inline          2.94        5.07   195.0       1.0%       167-191 ms
   build on the worker   3.34        3.96     9.2       0.0%       186-284 ms
```

The worker build runs ~50% longer because it shares the GIL with the loop,
which only means it lands later; the loop pays 0.3 ms at p95.

**Tests:** `tests/test_plan_cache.py` groups 6 to 9 (12 new checks) drive
the real `TankController` with a wavefront slowed to 300 ms: one build per
goto against two with `--blocking-loop`; a due refresh returns in 4 ms
while the old field keeps driving, and the landed field gives the same plan
a fresh inline build gives; `--blocking-loop` takes 387 ms; a build for an
old goal is discarded; an obstacle that clears gets its route from the
worker. `tests/test_cloud_map.py::test_stats_never_blocks_the_loop` (4
checks, both directions). **Mutation tested:** refresh forced inline (6
checks fail), goto seed removed (3), stale-goal guard removed (2), failure
forgotten (1), stats always blocking (3).

**Suites after the change:** `run_all_tests.py` 40 passed, 1 failed, the
failure `test_camera_planner.py`'s fold timing (436.7 ms against 200),
which is 28.8 and untouched by this. `verify_fixlists.py` via
`gpu_python.sh`, run alone: 186 ok, 0 FAIL, then stops at section 29 on
`zstandard` missing from the GPU venv, as in 36.4 and 38.4.
`tests/test_flowchart.py` passes after `tools/flowchart.py`.

**NOT driven.** The commands for the three drives are in 39.7.

### 39.7 THE THREE DRIVES

Same room, same goals each time, open floor where possible. Read line 2 of
each log for the checkpoint and `blocking_loop` before anything else.

```
1. baseline   cd /mnt/ssd/Megatron && ./run_tank.sh --drive --blocking-loop
2. loop fix   cd /mnt/ssd/Megatron && ./run_tank.sh --drive
3. FAST-LIO   edit both unilidar_l2.yaml copies (39.6), then as drive 2
```

Grade each with `analyse_drive.py` sections 3 and 6 on the AUTO steps
(39.2's fix means `pub` now shows). Drive 2 should read under 1% of steps
over 40 ms of accounted work and about 50 Hz in AUTO; if not, section 6
names the stage.

### 39.8 DRIVES 1 AND 2 TAKEN; THE FAST-LIO YAML EDITED FOR DRIVE 3 (2026-10-19)

Pranav ran drives 1 and 2 of 39.7. Line 2 of each log checked before
anything else:

```
   drive_v3_2026-10-19_11-18-14   model_4000   blocking_loop true    (baseline)
   drive_v3_2026-10-19_11-22-06   model_4000   blocking_loop false   (loop fix)
```

**Not analysed yet**; all three are to be compared together after drive 3.

**The yaml change, applied to BOTH copies** (outside this repo,
`/mnt/ssd/tank_ros_ws/src/FAST_LIO_ROS2/config/unilidar_l2.yaml` and
`/mnt/ssd/tank_ros_ws/install/fast_lio/share/fast_lio/config/unilidar_l2.yaml`,
both last changed 2026-08-23 for `blind`, 19.2):

```
   path_en                true -> false     /path, nothing reads it
   map_en                 true -> false     /Laser_map, the growing 1 Hz copy (38.2, 39.4)
   scan_bodyframe_pub_en  true -> false     /cloud_registered_body, nothing reads it
   scan_publish_en        true, unchanged   /cloud_registered, the node's cloud
   dense_publish_en       true, unchanged
   blind                  0.10, unchanged   run_tank.sh's 19.2 check still passes
```

Exactly those three lines changed (diff against a copy taken first); the two
copies are byte-identical and both parse as YAML. FAST-LIO was not running,
so the change takes effect at the next `run_tank.sh`. To undo, set the
three back to `true` in both copies. The cost, accepted by Pranav 2026-10-15
(39.6): FAST-LIO's `map_save` service writes `pcl_wait_pub`, which only
`map_en` fills, so it now saves an empty map; nothing in this repo uses it.

**What drive 3 can and cannot show.** FAST-LIO stops re-serialising a map
that grows by one scan a second on its only thread. Whether that changes
`/Odometry` timing, or FAST-LIO going silent 7-10 minutes in (39.4), is read
from the source, NOT measured; drive 3 is that measurement. Drive 3 is the
same command as drive 2: `cd /mnt/ssd/Megatron && ./run_tank.sh --drive`.

### 39.9 THE THREE DRIVES, READ (2026-10-19)

All three on `model_4000`, line 2 checked. **The goals were clicked on the
map, not the scripted ones**, so each drive went to different places and the
driving outcomes are confounded; the LOOP numbers are not, because they are
a mechanical consequence of the code and do not depend on where it drove.

```
                                 drive 1          drive 2         drive 3
                                 11-18-14         11-22-06        11-29-49
                                 OLD loop         loop fix        + FAST-LIO yaml
   loop rate in AUTO             29.6-31.6 Hz     50.4-50.5 Hz    50.3-50.7 Hz
   AUTO steps over 40 ms         23%              1.0-1.2%        1.2-1.5%
   AUTO time in steps > 80 ms    51-61%           1%              0-1%
   `pub` stage p95 (all steps)   76.6 ms          5.1 ms          5.8 ms
   route refresh                 inline, p95 160  worker, 311 ms  worker, 381 ms
                                                  lands ~0.4 s    lands ~0.4 s
   overshoot, clean map          median 36 deg    18              14
                                 p90 124          53              54
   rotation per metre, per leg   386, 122         82, 99          79, 111, 91, 95
   goals                         0 of 2           2 of 2          2 of 4 clean, one
                                 (cancelled,      (26 s, 18 s)    stopped 0.34 m short
                                 taken over)                      when the next goal
                                                                  was sent, one after
                                                                  a manual nudge
```

**The loop fix does what it was built to do, measured on the robot**:
50 Hz in AUTO and the board latched on one command 1% of the time against
51-61%. Section 6 of `analyse_drive.py` (with 39.2's fix) reads 14.7% of
all steps over 40 ms on drive 1 and 0.5% / 0.9% on drives 2 and 3.

**Drive 1's failure is NOT cleanly the loop's**, for two measured reasons:

1. **A harder start.** Its legs began with the forward fan reading
   0.42-0.45 m (something directly ahead, goal 3.4 m beyond it); drives 2
   and 3 began at 0.82-0.85 m. It drove into `blocked`, pivoted, and spun
   full circles at 1.1-1.7 rad/s; two escapes timed out.
2. **Its pose was wrong.** One-second windows where the pose moved more
   than the encoders allow (20.20's net-versus-path test):

   ```
                          pose > wheels + 5 cm     heading > wheels + 10 deg
      drive 1             33 of 210 (worst 31 cm)  27 (worst 89 deg)
      drive 2              3 of  99 (worst  8 cm)   0 (worst  9 deg)
      drive 3              7 of 166 (worst 13 cm)   4 (worst 16 deg)
   ```

   At 138.7-143.8 s the wheels read 0 while the heading went 62 -> 0 deg,
   and at 148.9-150.2 s the pose advanced 0.4 m with the wheels stopped;
   three `diverged` latches followed at 159 s. FAST-LIO is a separate
   process and the node's loop cannot move its output, so unless the AMR
   was moved by hand this is the estimator, and it alone can wedge a drive.
   Asked.

**The FAST-LIO yaml shows nothing measurable in a 2.8-minute drive**:
pose updates 12.0/s and odom arrival age median 38 ms in both drives 2 and
3. Expected: what `map_en` cost grows with the length of the drive (39.4),
so its test is a drive over 10 minutes, not this one. Kept.

**The 1% of slow steps that remain** are a scan arriving (`poll` ~17 ms:
the cloud conversion and floor fit on the control thread) on the same step
as a policy decision (`policy` ~10 ms). Neither is new: decisions cost
10.2 ms on drive 1 too, and 4-9 ms on every drive since 2026-08-24 (a
background build adds ~3 ms). A 258-to-2 network should take well under a
millisecond, so the 10 ms is worth a look later (torch runs 6 intra-op
threads here); it is under 40 ms and nowhere near the old 150-300 ms
stalls.

### 39.10 THE LONG RUN FOR THE FAST-LIO CHANGE (2026-10-19 afternoon)

`drive_v3_2026-10-19_14-45-50` (model_4000, new loop, yaml from 39.8),
8.4 minutes of drive log and about 8.7 of FAST-LIO uptime: goals for 1.5
minutes, MANUAL/parked about 3 minutes, goals again. Recorded alongside:
`logs/fastlio_mem_2026-10-19_14-45-39.log` (FAST-LIO memory once a minute)
and a bag, `/mnt/ssd/bags/l2_2026-10-19_14-45-46` (1.0 GB, 508 s,
`/unilidar/cloud` and `/Odometry` 6091 each, `/unilidar/imu` 128129), which
is also the recording for an offline Point-LIO comparison.

**FAST-LIO, measured from the bag, so the node's loop is not in it**
(latency = bag receive time minus the `/Odometry` stamp, which is
`lidar_end_time` on the Jetson's clock, 38.2):

```
   minute   msgs/s   latency p50  p95  max    gap p99  max    memory
     0       12.0          29     41   66       102   125     142 MB
     1-3     12.0        24-29  33-40  52-59    99-101 107-112  150-154 MB
     4-7     12.0        29-30  37-42  56-65   100-102 107-125  154 MB, flat
```

Steady for the whole run, memory flat from minute 3, and it ran past the
~7 minutes at which it went silent on 10-13. It did NOT reach the ~10
minutes of 09-09, so the silence question is answered for 7 minutes and
open past that. There is no bag from a run with `map_en` on, so this is an
"after" with no matching "before": 10-13's node-side numbers do degrade
from minute 4 (position updates 12 -> 8.4 a second, gaps to 576 ms, pose
running ahead of the wheels 0 -> 17 windows a minute) before going silent,
but they came through the old stalling loop and cannot be split from it.

**A NEW FACT: FAST-LIO takes about 28 ms per scan, not ~126.** Median 28 ms
from the end of a scan to its pose being published, flat over 8 minutes;
the L2's cloud itself arrives 85 ms after its header stamp (the scan's own
duration plus transport). 23.4's ~126 ms "FAST-LIO internal lag" came from
cross-correlating pose yaw rate against the ENCODER rate, which is itself a
150 ms window (17.3), so it was never a processing time. Two consequences:
`POSE_LEAD_S` 0.24 is built on that figure and very likely over-leads
(23.5 already measured the led pose 5-84 ms in the future), which makes the
pose-lead A/B (38.5 item 5) the next test; and for Point-LIO, faster
processing is not the gain to look for, only less trailing of real motion.

**Node side: one stall per NEW goal, 0.23-0.46 s.** All five loop steps over
200 ms land on a `goto` (t 55.8, 75.9, 355.6, 385.5, 432.9). That is the one
route build 39.6 deliberately left inline so the console can answer
"Can't go there", and it has grown with the map: the AMR drove out to
x 8, y -5. Fix candidate: answer `goto` after the worker builds the route.

**The home goal: circled ~100 s without arriving** (t 116-178, then taken
over). The route kept ending 0.3-0.4 m from where the clicked goal had been
placed: waypoint 0 flipped between (-0.35, -0.25), with the geodesic at
0.1-0.2 m, and points beyond a close obstacle (min ray 0.12-0.25 m,
`blocked`), while arrival is judged against `self.goal`, set once at goto.
So the AMR reached the end of its route, never came within 0.25 m of the
arrival point, the geodesic stopped falling, and `stall_watch` fired five
times. NOT caused by 39.6: the old loop rebuilt the route for `self.goal` the
same way and judged arrival the same way. Fix candidate: judge arrival
against where the route actually ends (`plan.goal_xy`) when the goal sits
in or beside an obstacle. Advice meanwhile: keep goals about 0.5 m clear of
furniture; the start spot is beside something (drive 1 began 0.42 m from it).

Goals over the run: 7 sent, 3 arrived (one after an escape), 2 replaced
before arriving, 1 stalled 0.28 m short, and the home goal above.

---

## 40. THE AMR RUNS WITH NO LIDAR (2026-11-02)

Pranav: *"fix the connection so i can run it even without the need to turn on
lidar so its not dependent on it."* The L2 is gone, the Mid-360 has no FAST-LIO
chain yet (`MID360_PLAN.md`), and hand driving is how the motion data for the
retrain gets collected. **Driven on the real motors from Safari on the Mac,
2026-11-02 (40.4). With no LiDAR in the loop, and no obstacle stop.**

### 40.1 What tied it to the LiDAR, and what replaced each

```
   run_tank.sh quit with no Ethernet link      --lidar none, the new default;
                                               --lidar l2 is the old chain
   the loop waited forever for a pose          wheel_odom.WheelOdomSource, encoder
                                               speeds integrated from (0, 0, 0)
   watchdog_odom held the wheels at zero       that source is as fresh as the loop
   watchdog_scan held the wheels at zero       SafetyConfig.require_scan, False
                                               only in this mode
```

`./run_tank.sh --drive`, then Manual in the console. Up in 5 s against minutes
for the L2 chain. ROS is not sourced in this mode and does not need to exist.
`--drive` still refuses if the motor board does not answer.

### 40.2 What this mode is NOT

**Nothing stops the AMR for obstacles.** The forward-arc stop reads rays that
come from the LiDAR, so it never fires. The stick's heartbeat, STOP, the speed
cap and the motor board check all still work (`tests/test_no_lidar.py` checks
each). The console and the doors page say "no LiDAR" so this cannot be forgotten.

**Only a person can move the wheels, and that is structural.**
`TankController.__init__` reads `source.no_lidar` and drops the policy, whoever
built it, so goals, AUTO and EXPLORE take the existing "no policy" refusal with a
reason naming the LiDAR. The console's "Spin and scan" and any startup scan are
refused too. A dead-reckoned pose drifts without bound (a pivot alone is
0.77-0.87x of the wheel model on carpet, 22.5), so nothing may steer on it.

The room twin draws nothing and refuses taps: `odom_origin` is None, the path
`sim_server` already takes. The drive log's `config` event carries
`lidar: "none"` or `"fastlio"`, because a wheel-only path and a FAST-LIO path are
the same fields in the same log (17.3's `vsrc` lesson).

**With a LiDAR chain nothing changed:** `require_scan` defaults to True and a
source without `no_lidar` behaves exactly as before. Group 5 of the suite drives a
plain source with quiet scans and the wheels stay at zero.

### 40.3 Found on the way

**The doors page drew "no LiDAR" as a green all-clear fan.** Door 01 filled the
fan from every ray's range and ignored `valid`, so a ray that measured nothing
drew out to its 3.0 m clip. The AMR map has always drawn those dashed. Seen only
by rendering it. `home_logic.seenRange` now gives no green where nothing was
measured, and the unmeasured rays are dashed. This predates the mode: it applied
to any invalid ray on a real LiDAR too, just never to all of them at once.

**A background process ignores SIGINT.** Non-interactive shells start `&` jobs
with SIGINT ignored, so `kill -INT` on my test launch did nothing and a "restart"
quietly kept talking to the old node, which read as a code bug. Interactive
Ctrl-C is not affected.

**SIGTERM IS NOT A SAFE STOP WITH THE MOTORS ARMED, AND THIS IS STILL OPEN.** The
node has no signal handlers, so SIGTERM kills it without running `act.stop()`,
and the board holds its last speed with no timeout (16.12). Only SIGINT reaches
the clean stop. To run it detached, reset SIGINT to default before exec and stop
it with SIGINT: `/mnt/ssd/tank_tmp/amr_start.py --drive` and
`/mnt/ssd/tank_tmp/amr_stop.sh` do that (outside the repo). The fix in the node is
a SIGTERM handler that sets `ctl._stop`.

**Run `run_tank.sh` from a script file when automating it** (34): preflight's
`pgrep -f` still matches any shell whose command line mentions the node's name.

### 40.4 Verified, and what is not

- `tests/test_no_lidar.py` **49 checks**, in `run_all_tests.py`: the dead
  reckoning against closed forms, the safety switch on both sides, the real
  control loop driven by hand, every autonomy command refused, a LiDAR chain
  still stopping on quiet scans, the real node as a process with no ROS in its
  environment, and the launcher. **Mutation tested six ways**: policy kept, scan
  watchdog not lifted, lifted for everyone, pose not advanced, scan button not
  refused, yaw sign flipped. Each fails it.
- The real `run_tank.sh` on the Jetson: 5 s to a live console, `--drive` refused
  with the board off, and in a real browser W drove forward (x 0.427 m in 1.5 s,
  wheels 7.04), A pivoted left (yaw +1.66 rad), letting go stopped both wheels.
- `run_all_tests.py` on the Jetson: 40 passed, 2 failed. One is 28.8's camera
  planner fold timing, untouched. The other was `test_flowchart.py` wanting
  `wheel_odom.py` and `mid360_capture.py` in SUBSYSTEMS; fixed and passing when
  rerun alone, the full suite not rerun after it. `verify_fixlists.py` via
  `gpu_python.sh`: 186 ok, 0 FAIL, then stops at section 29 on `zstandard`
  missing from the GPU venv, as in 36.4 and 38.4.

- **Driven on the real motors**, `logs/drive_v3_2026-11-02_22-16-52.jsonl`, Pranav
  from Safari on the Mac: *"ok i can move it from my mac"*. At the time it was
  read: loop 50.0 Hz (dt median 20.0 ms, p95 20.3, max 33.7), `vsrc` encoder on
  every manual step, `i2c` all zero, safety `ok` throughout, battery 12.76 V.

**NOT verified:** how far the wheel pose drifts on a real drive, and `--lidar l2`,
whose steps moved inside a function and were only syntax checked because there is
no L2 left to run them against.

### 40.5 Next

**The driver connection is fixed, measured the same evening.** The sensor reports
device type 35, the SDK's Mid-360S, while its product string says Mid-360. The
plain config only sets up type 9 and the SDK silently drops any other, so the
driver waited forever with no error, and it had looked like a network fault for
two days. `msg_MID360s_launch.py` gives `/livox/lidar` at 10.0 Hz and `/livox/imu`
at 200.0 Hz (`MID360_PLAN` section 0). A read-only probe that needs no root found
it in one run, by sending the search and printing what came back.

Next: FAST-LIO on it (`mid360.yaml` still has `blind: 0.5`, and its stock
extrinsics are for the plain Mid-360, unchecked for type 35), then a hand drive
with it running, which is where the pose lag gets measured.

**Mount re-measured after the first hand drive**, `mid360_2026-11-02_22-21-11`:
+x 14.12 deg (14.42 on 10-31), +y **1.47** (0.38), height 0.264 m (0.260), floor
against gravity 0.46 deg. About 1.1 deg of roll has moved relative to the floor.

**The AMR rests up to about 2 deg off, by Pranav's account**: a tracked chassis
can stop leaning on its front or back, depending on how it came to a halt. So a
parked tilt is not a fixed constant and the retrain has to account for it; by
calculation the forward reach swings about 1.7 to 3.0 m (MID360_PLAN section 2
item 7). The sim has no chassis pitch, so this is NOT modelled yet. Most of the
change above is on +y rather than +x, which that lean does not explain if +x is
the nose, and the nose direction is still an inference.

**The battery is 3S**, Pranav 2026-11-02, matching `motor_bridge.BATTERY_CELLS`.
26.5's 4S pack is not what is fitted now.

**The second hand drive was not captured by the LiDAR recording, and the live pose
was 1.3 s late** (`MID360_PLAN` section 4). The bag stopped at its 20 minute limit
11 minutes before the driving began, so it is a 20 minute parked baseline: 2.3 cm
net move, about 6 mm jitter. In that live run `/Odometry` arrived 1335 ms after
its stamp, against 28 ms on the L2 (39.10); replaying the same bag gives 23 ms, and
27 ms with the recorder running, so FAST-LIO's speed, its settings and the recorder
are ruled out and the live driver path is the suspect. NOT diagnosed: it needs the
sensor on (`/mnt/ssd/tank_tmp/lag_trials.sh`). Rule out this delay before reading
any pose lag from a drive.

> **The rule: when a recording exists to capture a person doing something later,
> confirm it is still running when they start. A clean close and the right file
> size said nothing about whether the drive was in it. Only lining the driving
> minutes up against the bag's time range did.**

**The 1.3 s delay flips per driver start, cause NOT found** (`MID360_PLAN` section
5): clean starts read 17-25 ms, bad ones 1319-1336 ms, on identical settings. Check
the pose age after every start and restart the driver until it is clean, before
anyone drives. Never read a recording's `.db3` while it records: that killed the
recorder (`database is locked`), and the third drive has no LiDAR data either.

**First motion data on the Mid-360, 2026-11-03** (`MID360_PLAN` section 6): on a
clean start the pose is 25 ms old and matches the gyro, yaw gain 1.002x sim, the
nose is sensor +x (-2.1 deg), the sensor sits 11.0 cm ahead of the turning point.
Start with `/mnt/ssd/tank_tmp/mid360_go.sh`.

**The stops drive, 2026-11-03** (`MID360_PLAN` section 7): letting go of a key zeroes
the command within 20 ms. A stop is worth about 230 ms on every motion, inside the
163-430 ms the sim trains. Two gaps to the sim, neither applied: a hard start from
rest has tau 180 ms on the floor against 98 (the knots were measured with the tracks
in the air, and the sim trains up to 162), and every start and stop has 70-110 ms of
dead time the sim does not model.

---

## 41. THE SIM MATCHES THE MID-360 (2026-11-03). NOT TRAINED, NOT DRIVEN

`MID360_PLAN.md` section 8 is the full record. Pranav asked for everything to be cross-checked before
training, and it found the sim's view of the world far from this sensor.

**Measured against the real pipeline:** drive 4 replayed through real FAST-LIO, the real floor fit and the
real grid. An obstacle dead ahead first appeared at p50 0.80 m (max 1.23) against 2.92 m in the sim, and
rays ahead read valid 74% against 99.9%. Only returns in the band mark space as looked through, and the top
beam ahead leaves the band at 1.60-1.66 m, not the 2.2 m where it meets the floor.

**Corrections to the handoff:** the pivot fit's "11-12 cm ahead, 2 cm right" is the IMU, since `/Odometry`
reports it. The LiDAR is 10.1 cm ahead on the centre line, so pose and rays now need two numbers.
`floor_plane` anchors on the IMU's 0.30 m. `dense_publish_en: false` would have left the map 206 points a
scan. `POSE_LEAD_S` 0.24 would read the pose 109-209 ms in the future, so it is 0.

**The tank paints itself** (8.4, 8.10): returns behind the LiDAR reach the map and swing ahead when it turns,
the phantom cage of section 20 with a new painter. A body-shaped mask does nothing, a wedge by bearing from
the LiDAR (145+ deg within 0.60 m) fixes it at no cost to forward reach: 5.8% -> 2.8% of scans inside the
stop. NOT yet in the robot's filter; the sim treats that wedge as blind.

**Decided by Pranav:** all points, 5 cm band floor, ignore all of the AMR, enclosure on, wood floor only,
facing on arrival later, tape 11.5 x 8 x 18 in with LiDAR 8 cm ahead of the chassis centre.

**Applied:** `sim/mid360_view.py`, the view model, per-episode lean, wheel dead time 40-120 ms, floor rise and
fall, 10 Hz sensor and pose, geometry and wood-only ranges, with the mirrors on the robot side. The low channel
and the camera are frozen where they were, since neither runs.

**Verified:** `run_all_tests.py` 42 of 42, `verify_fixlists.py` 463 of 463, all `sim/tests`. Expert gate PASSED,
path ratio 0.845-0.969, a new baseline (8.11). 64-env sanity run PASSED: arrival on 162 of 200 iterations, mean
level 3.00, no non-finite values. `test_no_lidar` failed once under load on `Ctrl-C stops it cleanly` and passes
49 of 49 alone, and the node did crash on exit once on the robot after a good stop (8.10).

**NOT done:** training; a Mid-360 chain in `run_tank.sh`; a level calibration for the upside-down mount; the
wedge in the robot's filter; the L2's calibration files replaced. The 1.3 s pose delay's cause is still unknown.
**Open, 8.12:** where the 70-110 ms motor delay comes from. `tools/mid360/delay_test.py` is written, tested only
against a fake, and should run before training. **Answered in 41.1.**

### 41.1 THE MOTOR DELAY IS SLACK, AND THE FIX IS WRITTEN BUT OFF (2026-11-04). TRAINING WAITS

`MID360_PLAN.md` 8.13 is the full record. Pranav: *"why is there a delay on the motors? fix that."* He ran
`delay_test.py` himself, one command per direction, five runs on wood with the enclosure on. On one clock the
shaft turns about 35 ms after a command, and the chassis reaches 63% of a pivot at 350-410 ms: the slack between
motor and body. It is not software (at most about 20 ms) and not the clock doubt in 8.2. A flat 1.6x for the
first 60 ms took 350-410 to 235-245 ms, with chassis peak still 1.03-1.08.

**That test was a raw step, and the policy's command never is one.** It goes through `S.CMD_EMA` 0.8, which
removes 80 ms of command-time on a step, so those numbers are not what the policy feels.

**Added:** `cmd_lead.py`, a filter that pushes while the command is changing and adds nothing to a steady one, so
it never changes the speed the AMR settles at. `TankController._apply_lead` runs it after the safety layer, only
on the policy's phases: a safety stop writes exactly what the layer said, hand driving and the escape skip it, and
it resets in all of those. **Behind `--cmd-lead`, off.** Logged as `cmd_lead` in the drive log's `config` event.
`delay_test.py` now tests four variants through the real smoothing: today's, today's plus the push, lighter
smoothing (`CMD_EMA` 0.5, a training change), and lighter plus the push. Its report was rewritten: the first one
printed false "15" values from a filter edge at the start of the array. The raw data was fine.

**The sim is NOT changed yet.** It is too fast against a raw step (80 ms + 155-170 against 135-160 + 205-235 on the
chassis), but what it should be depends on which variant is chosen.

**Verified:** `tests/test_delay_test.py` 35 of 35 on a fake AMR, on the Mac and the Jetson, including all three
bypasses and each variant's peak and stop against the table in `cmd_lead.py`. `--help` renders. **NOT verified:**
the four variants have not run on the real motors, and `--cmd-lead` has never driven anything. `--check` on the
Jetson 2026-11-04 01:04 read 12.53 V and the LiDAR's link down. **Next:** Pranav runs left, right, forward and
reverse with the LiDAR on, then choose, match the sim, re-run the suites and both gates, and only then train.

---

## 42. THE IPHONE APP AND `amr_status.py` (2026-11-04). THE ORIGINAL TEXT IS LOST; THIS IS A STAND-IN

**Written 2026-11-12 from the code, not from the original.** The section written on 11-04
at about 21:20 never reached a commit (44 records how the working copy was cut) and survives
only in session `3b955dc3`'s log. That log is on neither the Jetson nor the Windows laptop; the
macOS `._*` files that arrived beside the app's code say it came from a Mac. If the log turns
up, put the original back in place of this. `amr_status.py` cites **42.8** for its memory
measurements, and that subsection is part of what is lost.

**What is in the repo** (committed from the Jetson on 2026-11-12, `eb0fd91`; it had sat
uncommitted there since 11-04):

- **`ios/`**, the iPhone app, SwiftUI. A home screen of what is online on the AMR, Start and
  Stop for its software, and the AMR map and the twins in a web view. It tries
  `10.0.0.233` then the Tailscale `100.91.139.105` (`Status.swift`, `Prefs.defaultHosts`). A
  token goes in Settings only if `run_tank.sh` or `amr_status.py` was started with `--token`.
  HANDOFF_MID360 2: built and on the phone.
- **`amr_status.py`**, port 8091, standard library only. `GET /api/status` gives one row per
  part of the AMR, each saying what it read and what that does and does not prove.
  `POST /api/run` starts or stops `./run_tank.sh` and nothing else; `--no-control` removes it.
  It cannot move a wheel: it has no path to `tank_api.CommandQueue`, and it follows the console
  through the read-only `/ws?maps=0&readonly=1` the twins use. Stop is SIGINT only. Its
  docstring gives the reason as "the node has no SIGTERM handler (40.3)"; that was true when it
  was written and stopped being true on 11-05, when 44.1 gave the node SIGTERM and SIGHUP
  handlers. SIGINT is still the right signal; only the stated reason is out of date. It does no
  work while nobody is asking, because it shares the Jetson with the 50 Hz loop (21.4, 38.1).
- **`tools/amr-status.service`**, a user service with `KillMode=process`, so a restart of the
  service cannot SIGTERM the AMR software it started. Install steps are in its header.
  **Not installed**: checked on the Jetson 2026-11-12, no unit in `~/.config/systemd/user` and
  `Linger=no`, matching HANDOFF_MID360 2 ("not installed at boot until Pranav says so").
- **`tests/test_amr_status.py`**, 207 checks, 207 passed on the Jetson 2026-11-12. Registered
  in `run_all_tests.py` on the merge (section 47); it had never been registered.
- **`web/twin`**: on a phone the feed is pinned to the bottom, and `fitFrustum` never gives the
  scene a negative height, which had drawn an empty page on any phone with no error.

**NOT verified here:** the app itself. Neither machine this was checked from has Xcode.

---

## 43. THE TRACKS HAVE SLACK, AND THE SIM NOW KNOWS (2026-11-04 night). GATED, NOT TRAINED, NOT DRIVEN

`MID360_PLAN.md` 8.14 and 8.15 are the full record. Pranav ran the four settings, the turn check and left-right flips by hand, on wood, with the enclosure on.

**THE TRACKS HAVE ABOUT 1.5 CM OF SLACK, AND IT IS A DISTANCE, NOT A TIME.** On a reversal the wheels travel 0.53-0.59 real radians before the body turns, against 0.04 going the same way, and it adds 243-272 ms on every
setting. Printed raw, the wheels reach 4-4.7 rad/s by 250 ms with the body at zero, then dip as the load lands. **Obs 14 is encoders, so it reads full speed about 300 ms before the body moves.** That fits Pranav's complaint in section 38, and it is NOT proven to be the cause until something drives on it.

**THE DEAD ZONE IS FAR LARGER THAN 17.1 SAID, ON A TURN ON THE SPOT.** 3, 15, 20, 42, 85, 98, 99% at 1, 2, 3, 4, 5, 6, 8 counts, 2 s holds. Yaw below about 0.5 rad/s barely happens from a standstill. Rolling is fine from 2 counts (97-102%). This reopens 17.1, whose 84% came from holds up to 15 s on carpet at 2.8 kg.

**CHOSEN: `light_lead`, `CMD_EMA` 0.5 with `cmd_lead` on by default.** 63% same way 358 -> 232 ms, reversal 612 -> 504, stop 355 -> 251, turn after a stop 35 -> 24 deg. **A policy trained on this chain needs the push on; `--no-cmd-lead` is for comparisons.** `model_4000` was trained on the old chain.

**`delay_test.py`'s "roll on" read 1.6x long**: it used the virtual 0.044 m with real radians. Real is 1980 counts a turn at 0.02743 m; virtual is 3177 at 0.044. Same metres per count.

> **The rule: when every setting adds the same time, look for a distance. The first table read as a delay because it was measured in time. Dividing by wheel speed is what showed a constant, and a constant length has a physical cause.**

**Before it can drive itself, unchanged and none needed for training:** a Mid-360 chain in `run_tank.sh` with the pose age check, a level calibration, the rear wedge in the robot's filter, the new offsets, the 1.3 s pose delay.

**THE LAPTOP RAN AT A THIRD OF ITS SPEED UNTIL THE PROCESS WAS MOVED OFF THE SLOW CORES.** Started detached with no window, `train_v2.py` got 1,400 steps/s, 70 s an iteration, using exactly one core with the GPU at 50%. This chip has 8 fast and 12 slow cores, and Windows had it on the slow ones. Turning power throttling off, AboveNormal priority and fast cores only (`tools/mid360/rtx_fast_cores.ps1`, on the laptop as `C:\Megatron_mid360_runs\fast_cores.ps1`) gave 4,000 steps/s at once, 24.6 s an iteration, GPU 90%, no restart. **It lasts as long as the process, so run it after any start or resume.** 64 envs on that GPU run 19.7 s an iteration, so the 200-iteration check runs on the CPU beside the long run and stops it if it fails (`tools/mid360/rtx_run_train.ps1`). Training started 23:34:32 on `4099f84`, in `C:\Megatron_mid360_runs\logs\tank_v2_mid360\2026-11-04_23-35-09`.

---

## 44. THE MID-360 MODEL IS DEPLOYED (2026-11-05). GRADED IN THE SIM, NOT DRIVEN

Pranav: *"the new model is trained and i now want the latest model that was trained to be wired into everything."*

**Which model.** `checkpoints/2026-11-05_21-37-48/model_1999.pt`, sha256 `476008e9...`. NOT the August `model_1999` in
`2026-08-18_23-05-45` and `2026-08-23_04-00-45`: same file name, so name it by its run folder. One curve in two runs on commit
`4099f84`, clean tree: the RTX laptop from scratch to iteration 937 (`checkpoints/2026-11-04_23-35-09/model_900.pt`, sha256
`339f7dcb...`, kept as the resume point), then Colab's A100 from model_900 at start level 3 for 1100 more. Both event files and
both `git/Megatron.diff` are committed beside them. From the Colab event file: `mean_level` 3.97 from iteration 1000 on, reward
flat at 37 to 56. Fetched from Drive `tank_rl/logs/tank_v2_mid360/2026-11-05_21-37-48`, byte count matched.

**Same contract as model_4000** (`gimbal off`, 258 inputs, 2 actions, recorded in the file), so the node loads it unchanged; it
needs `cmd_lead` on, the default, since it trained on that chain (43). `tank_api.DEPLOYED_CKPT` and `run_tank.sh` `CKPT` both
name it; the node, `sim_server` and `play_v2` follow the constant.

**Graded frozen on the Mac,** `play_v2_deadband.py`, 64 episodes, 32 envs, deterministic, seed 7, against model_900 the same way:

```
                         level 3              level 4 (its ceiling)
                    model_900  model_1999   model_900  model_1999   bar
success                89.1%     95.3%        78.1%     85.9%
touching anything      15.6%      7.8%        23.4%     15.6%      under 10% (level 3)
goals : contacts      12.2:1    37.8:1        4.8:1     6.9:1      3.0 at 3, 2.5 at 4
yaw flips / m          1.38      1.15         2.89      2.19
```

Better on everything except slowing on approach (77% to 54% of arrivals). Not comparable with the model_4000 and model_3400
grades: those ran on the L2 sim, which saw an obstacle at 2.9 m where this one sees it at about 0.8 (41).

**`verify_fixlists` 22.9 now names the run folder.** It checked that the paragraph above `POSE_LEAD_S` names the deployed model by
FILE name, and "model_1999" is already in that paragraph as August history, so it would have passed with the new model never
written in. 18.1 again, inside the check written for it.

**Verified:** `verify_fixlists.py` 463 of 463; the node's default is the constant, it infers `off` from 258 inputs, and
`tank_runtime_v3` loads the file and gives finite (4, 2) outputs.

**NOT DONE, and the robot cannot drive this model yet.** `run_tank.sh` runs a policy only with `--lidar l2`, and the L2 is gone;
`--lidar none` drives by hand and refuses goals. Still needed, unchanged from 43: a Mid-360 chain in `run_tank.sh` with the pose
age check, a level calibration for the upside-down mount, the rear wedge in the robot's filter, the Mid-360 offsets in place of
the L2's files with a guard, and the exit crash (MID360_PLAN 8.10). **Hand signs do not reach the robot at all:**
`gesture_mission.GestureAdapter` is hosted nowhere, the finger signs live only in `d455_vision/` on the Mac and need MediaPipe,
which `gesture_detector.py` avoided on JetPack on purpose, and the D455 has been off the AMR since 10-15.

**Found on the way:** the working copy of this file had been cut to its last paragraph since 11-04 23:48 (two seconds before
`42c489d`, which committed the whole file). Restored from that commit; the cut copy is in this session's scratchpad. **The
iPhone app's section 42 is in neither:** it was written to the working copy on 11-04 about 21:20 and is not in `42c489d`. Its
text survives in session `3b955dc3`'s log. Not restored yet.

### 44.1 THE MID-360 CHAIN: `run_tank.sh --lidar mid360` (2026-11-05). WRITTEN, TESTED OFF THE ROBOT, NOT YET RUN ON IT

Pranav, with the Jetson on: *"make sure that works when im trying out the model."* Everything 43 listed as needed before the
model can drive itself, except the 1.3 s delay's cause, which the chain now refuses rather than explains.

**The chain:** the Livox driver, then `measure_tilt.py --check` (the AMR must rest within 4 deg of its level file; over that
refuses `--drive`), then FAST-LIO on `mid360.yaml`, then a 6 s pose age probe (`tools/mid360/odom_probe.py`) that throws the start
away and restarts the pair, up to 6 times, until the pose is under 100 ms behind the IMU, then the node with `--lidar-model mid360`.
Preflight requires the three Mid-360 files and that FAST-LIO's installed `mid360.yaml` is byte for byte the repo's copy (it is,
and so is the driver's `MID360s_config.json`, checked by md5 on the Jetson). The pattern in `mid360_go.sh` read `p1 [0-9]+` and
would have read a negative p1 as unreadable; this one allows it.

**THE LEVEL ROTATION WOULD HAVE REVERSED THE AMR.** `measure_tilt.py` wrote the SHORTEST ARC that turns up onto +z. For the L2's
30 deg tilt that is right to 0.4 deg. The Mid-360 is upside down, so the shortest arc is a 165 deg turn about its side axis, and
on drive 5's IMU it sends +x to (-0.97, -0.04, -0.26): the node, which takes levelled +x as the nose, would have driven on a
mirrored world with no error anywhere. Now `sensor_geom.level_rotation_from_up` keeps +x as forward (the cross-check's own
construction, which drive 5 validated: nose 14.78, side -0.27), and `load_level_rotation` refuses any file whose +x does not stay
ahead (L2 0.869, Mid-360 0.967).

**The guard on the calibration files.** One set per sensor (`sensor_geom.SENSOR_CALIB_FILES`), the Mid-360's the default and STRICT:
missing, or not tagged `"sensor": "mid360"`, is a `CalibrationError` at startup. Before, the L2's files loaded by a fixed name and a
missing one fell back to "level", which on this sensor is the floor above the AMR. The node takes `--lidar-model` and logs it.
Values: level from drive 5's first 3 s parked (`tank_level_calib_mid360.json`, to be re-measured live), pose offset 12.3 cm ahead
and 2.0 right (the IMU, which `/Odometry` reports), nose -2.0 deg (MID360_PLAN 8.10).

**The rear wedge** is in the robot's grid now (`ray_extractor_v2.OccupancyGridV2.drop_rear_wedge`): |bearing from the LiDAR| >=
145 deg within 0.60 m, the angle DERIVED from the sim's `LIVE_FOV_DEG` 290, the test identical to `xc_streak.py`'s. It sits before
paint, visibility, the low channel and the world map; only the display cloud still gets the raw scan.

**The SIGTERM hole and the exit crash are closed.** SIGTERM and SIGHUP (a dropped ssh) now set `ctl.stop()` and take Ctrl-C's path to
`act.stop()`; the node exits through `os._exit` after its cleanup, so the `_enter_buffered_busy` abort at shutdown cannot happen.

**Verified (Mac):** `test_no_lidar` 56 of 56, with a new group that sends SIGTERM and SIGHUP to the real node mid-drive and finds the
log's `stopped` event (written right after `act.stop()`) and exit 0; `verify_fixlists` 20.3 now runs its fade grid with the wedge
off, since its object sits inside the wedge, and 44.1 adds seven checks. **NOT verified:** the chain has not run on the robot,
because the LiDAR was unpowered.

### 44.2 THE SIGNS ON THE AMR: `d455_vision/sign_host.py` (2026-11-05). TESTED WITH FAKES, NOT YET WITH THE CAMERA

`gesture_mission.GestureMission` was written to be hosted and never was. `sign_host.py` hosts it: the same per-frame pipeline as
`live_gestures.py` (pose model, `classify`, MediaPipe hands with wrist close-ups, `merge`, `Bridge`, `GestureTracker`), depth from
the D455 aligned to colour, the person placed on the map from the torso's depth (a wrist when too close) through
`colour_fusion.camera_to_odom`, and the mission's intents sent to `/api/cmd`. It sends only `goto`, `cancel` and `save_map`, never
wheel speeds; in MANUAL or ESTOP it sends nothing, and resumes into ARMED only. A separate process in `/mnt/ssd/vision_venv`, never
`tank_venv`, at nice 10. The node must not take `--camera local`: one process opens the D455.

**Measured on the Jetson:** `vision_venv` needed pip bootstrapped (no `python3-venv` without sudo). The pose model 300 ms a frame on
the CPU (p95 917), 38 ms on the GPU with `onnxruntime-gpu` 1.24.0 from the Jetson AI Lab index; MediaPipe's hand model 121 ms on the
CPU. Both model files copied to the Jetson, sha256 matching the README.

**Verified:** `test_sign_host.py` 9 of 9: placement against hand arithmetic, left and right included, no position without depth,
FOLLOW sends one goal 0.65 m short, STOP sends cancel, MANUAL and `--dry-run` send nothing. A run on a real drill photo with the real
models and mission sent goto then cancel. **NOT done:** the D455's place on the AMR (`d455_mount.json`, without which FOLLOW and
POINT are off and STOP and SCAN still work), and any run with the camera on the robot.

---

## 45. FACES AND HAND SIGNALS, ON THE PI (2026-11-04)

Pranav wants the gimbal camera used for vision that "greets people, recognizes
them individually", and named "the hand sign commands and face recognition" as
the main thing, with no new load on the Jetson. **Built and tested on the laptop.
It has not met a real person, the Pi, the D455, the AI cam or the AMR.**

### 45.1 Decided

- **All of it runs on the Pi.** The Jetson gets no camera and no vision work, only
  the same `cancel` the console's button sends. This is why: 39's loop stall.
- **Anyone can stop the AMR; only an enrolled person can send it anywhere.**
  Faces are an intent filter, not security. A printed photo will probably pass.
- **RECOMMENDED, NOT YET CONFIRMED: the D455 back on the gimbal, on the Pi**, rather
  than buying an OAK-D Lite. A GoPro was also asked about and is a poor fit for live
  use: webcam mode is reported at 1080p30 H.264 over a USB network device, with no
  official Linux support.
- **No rear guard, REALSENSE_PLAN 13.1 declined.** Pranav does not want the depth
  camera looking behind the AMR because it has a minimum distance, recalled as about
  30 cm. The repo's figure is worse, which supports the call: 0.52 m spec, with a
  1st percentile hint of 0.469 m, never properly measured (HANDOFF_NEARFIELD).

### 45.2 Built

`face_id.py`: YuNet and SFace through OpenCV on the CPU, `Gallery`, `IdentityVote`
(3 matches in 5 looks, a 5 s hold with no face in view, 3 strangers' faces revoke
at once), `head_crop` (faces are only looked for where the pose model found a
person), `PersonTracker` (a new track starts with no identity), `CommandGate`.

`vision_node.py`: camera (`webcam`, `d455` colour only with no depth or alignment,
`picam`, `image:PATH`) to pose to face to `gesture_vocab` to `CommandGate` to
`GestureTracker` to `GestureMission` to `ConsoleLink`. Dry run by default. `--armed`
needs `--console`. **`ALLOWED_COMMANDS` is `("cancel",)`**, so armed, a STOP signal
cancels the goal and that is all. FOLLOW and POINT_TO_GO are recognised and refused
by the mission, because they need a position in odom from depth and the gimbal,
which is not written. SCAN_AND_STORE stops the AMR and its `save_map` is refused
here, because a hand signal would overwrite `maps/room.npz` with no way to name it.
**A STOP does nothing while an operator holds MANUAL or ESTOP** (`gesture_mission`
rule 5), so this is not an emergency stop.

Stranger embeddings are never kept. Enrolled ones are in `face_data/gallery.npz`,
no images, and `face_data/` is gitignored because it is biometric data, as are the
logs that name people. `models/vision/` is also gitignored, 50 MB, checksummed at
startup. **Enrolling needs `--consent-on-file`, and matching still scans whoever
walks past: Illinois's BIPA applies, so ask LTTS legal before running this where
other people work.**

### 45.3 Measured, on this laptop

**The repo's pose code had never met a real model, and it is correct.** Against
Ultralytics decoding the same ONNX file on the same input, 20 people: all matched,
0.63 px mean keypoint distance, no systematic offset (+0.15, +0.43 px). A first
comparison read 7.4 px, which was only Ultralytics' different padding of the `.pt`
input. Against COCO labels: 16 of 19 people matched, median error 4.5% of body
size. Nothing in those photos read as a command by accident. 36 ms a frame here.

**How small a face can be**, LFW, 1000 same and 1000 different pairs, enrolled from
one full-size photo, the other scaled so the face is N px wide on a 640 x 480 frame
with noise (sigma 4) and JPEG q85, at `MATCH_COS` 0.363:

```
   face width, px       100    60    40    32    24    16
   face found, %        100   100   100   100    99    85
   same person kept, %   97    96    96    95    91    59
   stranger passed, %   0.1   0.1   0.0   0.0   0.0   0.0
```

So `MIN_FACE_PX` is 32, about 3 m on a D455 and about 7 m on the AI cam at
2028 x 1520, on paper. **This is the best case**: scaling a good photo has no motion
blur, no bad light and no turned heads. 0.363 survived: at 32 px, 0.45 takes the
same person from 95% to 88% for no gain on strangers. YuNet 24 ms on a full 640 x
480 frame and SFace 13 ms here. **Nothing is measured on the Pi.**

### 45.4 ULTRALYTICS BROKE THE LAPTOP'S PYTHON, AND I CAUSED IT

`YOLO("x.onnx")` calls `check_requirements`, which tried to `pip install
onnxruntime-gpu` from inside the run that already had `onnxruntime` loaded. On
Windows the loaded `.pyd` cannot be replaced, so pip died after overwriting the
Python files and adding a 194 MB CUDA DLL, and left no record of the attempt: pip
still said 1.28.0, `__version__` said 1.31.1, and every `InferenceSession.run`
raised `AttributeError: is_webgpu_graph_capture_enabled`. It presented as three
tests failing in a suite that had just passed. Repaired with `pip install
--force-reinstall --no-deps onnxruntime==1.28.0` and deleting the stray DLL. The
earlier export also auto-installed `onnxslim` 0.1.99, which was left in place.

> **Set `YOLO_AUTOINSTALL=false` around any Ultralytics call on a machine you care
> about, the Jetson's and the Pi's venvs above all (CLAUDE.md 15.10 trap 4 is pip
> replacing torch there). When a test fails with an impossible attribute on a
> compiled module, compare the package's file dates with your own recent runs
> before reading the code.**

### 45.5 Verified, and what is not

`tests/test_face_id.py` **129 checks**, with real faces when `LFW_DIR` is set, and
**mutation tested**: 14 of 14 deliberately broken rules were caught (on a copy).
The real program ran on photos: the right person was greeted, somebody else was
not, and enrolling without the consent flag was refused. `verify_fixlists.py` 451
ok, 1 skipped for data this machine lacks, in full on Windows, before the repair
below.

`run_all_tests.py` 39 passed and 3 failed, BEFORE the repair above: `test_face_id`
was the broken install and passes now, with `test_gesture_vocab`,
`test_gesture_mission` and `test_flowchart` re-run after it. **The whole suite was
not re-run after the repair.** `test_camera_planner` is 28.8's fold timing, 476 ms
against 200. `test_twin` check 33 is a Windows-only artefact, untouched by this
work: a refused localhost connection takes 2.04 s here and the check looks at 0.8 s.

NOT verified: a real person's arm signals, which is the whole of `gesture_vocab`'s
thresholds (its own header says none is a measurement), `--view` on a real webcam, the
Pi's OpenCV (Bookworm's apt 4.6 is too old for this YuNet file and `face_id`
refuses by name), `D455ColourSource`, `AiCamSource`, CPU load on the Pi, `--armed`
against the real console. Whether the LiDAR mount blocks the camera's forward view
is unchecked. The Pi and Jetson were offline on Tailscale all session.

### 45.6 Next

1. Try it on a laptop webcam: enrol, then each sign (commands in `vision_node.py`'s
   header). That is the first real data on `gesture_vocab`'s thresholds.
2. D455 on the gimbal, into the Pi. Set up a venv with
   `--system-site-packages` for `pyrealsense2` and `picamera2`, add `onnxruntime`
   and `opencv-python-headless`, copy `models/vision/`. Measure the rate. If it
   cannot hold 5 Hz, that is the reason to move pose to the Hailo.
3. A short armed drive: one STOP signal against a real goal, read the `signal` and
   `sent` lines in `face_data/vision_<stamp>.jsonl`.
4. Feedback: the gimbal nods when a sign is accepted, and a spoken or on-screen
   greeting, which today is only a log line. There is no speaker.
5. FOLLOW, once the person's position comes from D455 depth, the gimbal angles and
   `colour_fusion.camera_to_odom`. Widening `ALLOWED_COMMANDS` to `goto` is that
   decision, and it gets its own armed test.

---

## 46. LOCKING ON: THE GIMBAL FOLLOWS ONE PERSON (2026-11-06)

Pranav: *"when it detects me it should lock onto me if i show a hand sign and
whereever the AMR drives the gimble should lock onto my body so that i can give
it signs to move."* **Built and tested on the laptop against stand-ins. It has
not met a real person, the gimbal, the D455 or the AMR.** The Jetson and the Pi
were both offline all session.

Face recognition is section 45's, unchanged except two additions (46.3). Nobody
is enrolled on any machine yet, which is the first step (46.5).

### 46.1 The LOCK sign

One hand flat on the chest, the other arm hanging down ("this is me"), held for
`GESTURE_DWELL_S` (0.8 s). The camera NODS. The same sign again lets go and the
camera SHAKES; there is no screen and no speaker, so the camera answers.

`gesture_vocab.C_LOCK`, the fifth rule. It is the only rule with a wrist INBOARD
of its own shoulder, so it cannot share a frame with STOP, FOLLOW, SCAN_AND_STORE
or POINT_TO_GO by construction: `test_gesture_vocab.py` group 5 now sweeps 14,400
arm pairs including inboard wrists, none satisfies two rules, and LOCK is reached
96 times. Gates, all ASSUMED geometry with the derivation beside each constant:
wrist at least 0.35 shoulder widths inboard (`LOCK_INBOARD_FRAC`), not above the
shoulder and at most 1.0 below it (`LOCK_DROP_MAX_FRAC`), elbow bent to 120 deg or
less (`LOCK_MAX_ELBOW_DEG`); the other arm down, not out and NOT inboard, which
refuses folded arms and two hands on the chest.

### 46.2 The lock, `person_lock.py`

UNLOCKED, LOCKED (the locked track in view), SEARCHING (not in view; given up
after `LOCK_GIVE_UP_S` 20 s). While locked, only the locked person's signs count,
STOP still from anyone (`face_id.CommandGate.choose(locked_track=)`), and their
face must have been seen inside `IDENTITY_HOLD_S`.

**RE-FOUND BY FACE, NEVER BY PLACE.** A dropped track returns as a new track with
no identity (section 45's rule), and the lock follows it only once the same NAME
is recognised. A stranger stepping into the spot gets neither the camera nor the
gate. The other way round: if strangers' faces outvote the locked track's
identity, the body is somebody else and the lock lets go of it.
`face_id.IdentityVote.revoked` was added for exactly that, because an identity
that merely EXPIRED (a face turned away) must keep the lock on the body.

Aim point: the shoulder midpoint plus 0.25 shoulder widths down
(`AIM_DROP_FRAC`), so raised hands stay in frame for the signs.

### 46.3 The camera follows, `gimbal_tracker.py`

```
pixel -> the exact ray through it
      +  the gimbal's angle AT THE FRAME'S CAPTURE TIME (an angle history)
      +  the AMR's yaw then (the console's read-only websocket, CLAUDE.md 36)
      =  the person's bearing in the ROOM
every 50 ms: bearing - the AMR's yaw predicted 0.17 s ahead = pan
```

The AMR turning under the camera is cancelled from its own yaw at 20 Hz without
waiting for the 5 Hz frames. Without `--console` it is plain visual servoing.
Also: a dead band (frozen within 1.5 deg, moves past 4, under the servo's
measured 1.96 deg settle band), slew limits under the measured servo rates, a
gentle search sweep, a home pose, and limits from `tank_gimbal_calib.json`.

**The ray is written out because the small-angle form is wrong at tilt:** more
than 10% short in pan at 30 deg of tilt (group 5 of the test, against a
brute-force camera built from rotation matrices; 334 random targets, worst
error under 1e-6 deg).

**A CLOSED LOOP, simulated** (group 9): servo with the measured 0.17 s lag and
280/164 deg/s, frames at 5 Hz arriving 0.2 s late, the person 40 deg left, the
AMR pivoting 86 deg at 1.5 rad/s as a STEP:

```
                       max    rms    mid-pivot
   yaw fed forward    27.5    8.2      2.6 deg
   frames only        47.9   23.4     47.9 deg     (briefly out of shot)
```

The remaining 17 to 27 deg are the pivot's start and stop, and they are the
information delay, not the controller: about 0.3 s (stream, snapshot cadence,
servo) times 86 deg/s. The real AMR cannot step its turn rate, so this is a bound.

**TWO BUGS OF MINE, caught by that test and by a measurement:**

1. **The yaw lead counted the stream lag twice.** Samples are already stamped
   `STREAM_LAG_S` early, so the lead is the servo lag alone. Double counted, every
   stop overshot 35 deg.
2. **The thread ran at 17.3 Hz on Windows for a 20 Hz target**, every wait rounding
   up to the OS timer tick. Now on absolute deadlines: 20.0 Hz.

### 46.4 Wiring, `vision_node.py`

`--gimbal tcp://127.0.0.1:5557` (gimbal_server.py on the same Pi) or a serial
port. `--console` also feeds the yaw. One clock for frames, gimbal angles and
yaw. `ALLOWED_COMMANDS` is still `("cancel",)`: the lock and the gimbal touch no
wheel. **Do not also pass `--gimbal` to `run_tank.sh`**: two owners fight.

### 46.5 How to bring it up

1. **Enrol and try the sign on the LAPTOP, with a D455 plugged into it**, no
   AMR. Measured 2026-11-06: `pyrealsense2` 2.59.1 installed (it replaced
   nothing), D455 serial 261422304758 on USB 3.2, colour 1280x720 with its own
   intrinsics (fx 643.4), and the whole vision node held 4.93 Hz with pose at
   58 ms. That serial is NOT the AMR's D455 (313522303117, gesture_vocab's
   HFOV note), so `tank_camera_mount.json` does not describe it.

   ```
   cd C:\Users\user\Desktop\Megatron
   python vision_node.py --source d455 --enroll "Pranav" --consent-on-file --view
   python vision_node.py --source d455 --view
   ```

   Enrolment shows a ring round your face: look straight until it moves on,
   then roll your head slowly until every segment is green (46.5b). Expect
   `[hello] Pranav`, then hand on chest: `[lock] Pranav: LOCK sign` and
   "LOCKED on Pranav" over the picture, and soon after `[faces] model released`.
2. **The machines, as HANDOFF_NEARFIELD section 1 records them:** the D455 is
   on the JETSON (`ssh jetson1@100.91.139.105`), the gimbal on the PI's GPIO
   UART (`ssh ras1@100.127.194.60`, `/dev/ttyAMA0`, folder `~/megatron_bench`).
   So the gimbal is served from the Pi and the vision node runs where the
   camera is. On the Pi:

   ```
   cd ~/megatron_bench
   python3 gimbal_server.py --port /dev/ttyAMA0 --bind tcp://*:5557
   ```

3. **Copy the gallery and the models to the Jetson** (both are gitignored):

   ```
   ssh jetson1@100.91.139.105 "mkdir -p /mnt/ssd/Megatron/face_data /mnt/ssd/Megatron/models"
   scp face_data/gallery.npz jetson1@100.91.139.105:/mnt/ssd/Megatron/face_data/
   scp -r models/vision jetson1@100.91.139.105:/mnt/ssd/Megatron/models/
   ```

4. **On the Jetson**, dry run first:

   ```
   cd /mnt/ssd/Megatron
   /mnt/ssd/tank_venv/bin/python vision_node.py --source d455 --console http://127.0.0.1:8080 --gimbal tcp://100.127.194.60:5557
   ```

   Then add `--armed` (that only lets STOP send `cancel`; the gimbal moves
   either way). `onnxruntime` may not be in `tank_venv`: install it with
   `--dry-run` first (15.10 trap 4).

**THIS PUTS VISION ON THE JETSON, which 45.1 chose against** because of the
loop stalls of sections 38 and 39. It may be fine (pose about 50 ms a frame at
5 Hz on this laptop's CPU, unmeasured on the Orin), but it is the thing to
check: drive once with the vision node running and read `analyse_drive.py`
section 6 for the loop rate and slow steps before trusting it.

### 46.5b Three changes on request, same day: unloading, enrolment, range

Pranav: *"after it recognizes me the face recognition model should offload"*,
*"it should move one by one like the iphone face ID enrolling"*, and *"the model
should be able to detect my face from a far distance as well"*.

**THE FACE MODEL LEAVES MEMORY ONCE EVERYBODY IN VIEW IS KNOWN.** Measured on
the laptop: YuNet and SFace hold about 90 MB and give all but 6 MB back on
release, steady over four cycles; a reload is 125 to 175 ms plus 60 to 110 ms
for the first recognition. `face_id.LazyFaceEngine` loads on first use;
`face_id.FaceScheduler` says whose face to look at and keeps a KNOWN person's
identity alive on their tracked body (`IdentityVote.keep`), which is the price
of the model leaving: permission rides on track continuity, not on seeing the
face every 5 s. It comes back for a new person, two people CROSSING (boxes
overlapping, IoU 0.10, where a tracker can swap them; neither identity is kept
then), a stranger walking closer (1.5x bigger) or every 5 s, and a 60 s
re-check that only revokes on contradiction. Released 2 s after the last look.
`--view` shows "face model: in memory / released"; the log has `faces` events.

**ENROLMENT IS GUIDED** (`face_enroll.py`). Look straight, three straight views,
then roll the head slowly: twelve segments round the face, each turning GREEN
once that side is taken, each taken ONCE, after holding 0.3 s, at least 0.5 s
apart, and only if as sharp as the straight views (a moving head blurs). The
direction comes from YuNet's five landmarks (nose against eyes and mouth),
mirrored like a phone's front camera. A timeout keeps the set if the centre
and 9 of 12 sides are done. Enrolling a name again REPLACES it.

**RECOGNITION RANGE.** Measured on LFW test pairs (500 same, 500 different),
the probe shrunk to N px and cut out as a head crop, then CONFIRMED with the
shipped code. Per look, same person kept:

```
                  16 px   20 px   24 px   32 px    strangers passed
   before          57.8    79.2    87.6    93.8     0.0 to 0.2 %
   now             80.6    92.8    96.2    97.6     0.0 to 0.4 %
```

Two changes: small head crops are enlarged to 240 px before YuNet and SFace
(inside `OpenCvFaceEngine`), and enrolment also stores each straight view as
it looks from afar (24 and 32 px, `far_views`; 21 templates in all). So
`MIN_FACE_PX` went 32 -> 20: the same per-look quality at about **4.8 m on
a D455 where it was 3.0 m**. 16 px (about 6 m) still keeps 81% a look.

**Verified:** `tests/test_face_enroll.py` (new, registered), `test_face_id` with
a new group 8b on unloading, `test_person_lock`, `test_gesture_vocab`,
`test_flowchart` all pass. **Mutation tested: 6 of 6** (identities never kept,
crossing ignored, a stranger coming closer not re-checked, the model never
released, a filled side taken again, a blurred face taken). The live node on
the D455 loads the model once at start-up, releases it, and with nobody
enrolled never reloads it. **NOT verified:** the ring on a real head (the
landmark direction constants are generic face geometry), and range on a real
person at real distance: LFW scaled down has no motion blur or bad light.

### 46.6 Voice commands: built, measured, and REMOVED

Built the same day on request (Whisper small.en on the RTX laptop, a wake word,
commands to the console, a lock endpoint on the vision node), then cancelled by
Pranav: *"lets keep everythign else except for the Voice commands. lets cancel
that completly."* The modules, test, endpoint, logs, the three pip packages and
the downloaded model were all removed. Two measurements worth keeping if it is
ever revisited: small.en ran at 70 to 100 ms per utterance on this GPU, and
**Whisper PRIMED with the command phrases said them on silence and noise and
once acted on a click burst**; unprimed it heard all six test phrases and
returned empty text on every noise case.

### 46.7 Verified, and what is not

- `tests/test_person_lock.py` **93 checks**, registered in `run_all_tests.py`.
  **Mutation tested on copies: 7 of 7** (yaw feed-forward removed, small-angle
  pan, dead band never holding, re-find by place, a revoked body kept, the gate
  ignoring the lock, folded arms as LOCK).
- `test_face_id` 126, `test_gesture_vocab` 74, `test_gesture_mission` 89,
  `test_flowchart` all pass. FLOWCHART.md regenerated.
- `run_all_tests.py`, on this laptop with nothing else running: **41 passed, 2
  failed**, both pre-existing and untouched by this: `test_twin` check 33 (the
  Windows refused-connection timing, 45.5) and `test_camera_planner` (28.8's
  fold timing, 654 ms against 200). `verify_fixlists.py`: **all 451 checks
  passed, 1 skipped**, the same as 45.5.
- The real processes, on a blank image: the vision node with a `--gimbal` that
  nothing answers starts, says so, and keeps sending; nothing crashed.

**NOT verified:** a real person (every `gesture_vocab` threshold, the new ones
included, is still unmeasured), the gimbal, the D455, the Pi's CPU with pose,
faces and the tracker together, the console's yaw stream from the real AMR, and
whether the LiDAR mount blocks the camera at some pans. BIPA (45.2) still
applies.

### 46.8 Open

1. **"Signs to move" do not move it yet.** FOLLOW and POINT_TO_GO are still
   refused, because they need the person's position in the map: D455 depth at
   the aim point, the gimbal angle and the AMR pose through
   `colour_fusion.camera_to_odom`. The lock and the yaw stream are now in place;
   depth is the missing piece, and widening `ALLOWED_COMMANDS` to `goto` is
   Pranav's decision (45.6 item 5).
2. **Where the D455 is plugged in.** The request said "connected to the
   docker", and nothing in this repo runs in Docker. The last record
   (HANDOFF_NEARFIELD) has it on the Jetson, which 46.5 assumes; section 45.1
   had planned the Pi. Confirm before the first run.
3. Tune on a real person: `SETTLE_IN/OUT_DEG`, the gains, `AIM_DROP_FRAC`, the
   LOCK gates, `HOME_TILT_DOWN_DEG`.

---

## 47. ONE BRANCH AGAIN: THE JETSON AND THE LAPTOP MERGED INTO `main` (2026-11-12)

Pranav, with the Jetson online: *"get everything from there and update this. i want a upto
date repo."* He chose `main` as the place for it, and every new log except the 2.39 GB one.

### 47.1 What was where

```
                    branch              what only it had
   Jetson           mid360-retrain      469dd9d, already on GitHub, plus UNCOMMITTED since
                                        11-04: ios/, amr_status.py, its test and service,
                                        the twin's phone fix, 67 new logs
   Windows laptop   vision-lock-faces   239084f: faces, the LOCK sign, gimbal follow
   main                                 9695352 (10-15), behind both
```

Both branches started from `9695352`. Nothing COMMITTED was missing from GitHub; the gap was
the Jetson's working copy and the split between the two branches.

### 47.2 What was done

1. **On the Jetson:** its uncommitted work committed on `mid360-retrain` as `eb0fd91` and
   pushed, 54 LFS objects, 454 MB. Every staged log was checked to be an LFS pointer first
   (15.11's guard). The twelve that are not are empty files, which LFS leaves alone. The
   macOS `._*` files that came with the app went into `.gitignore`, not into git.
2. **On the laptop:** `main` fast-forwarded to `eb0fd91`, then `vision-lock-faces` merged in.
   All code merged with no conflict; four documentation files conflicted, and
   `FLOWCHART.md` was regenerated rather than hand-merged. `amr_status.py` got a flowchart
   group of its own (`phone`), and `test_amr_status.py` was registered in `run_all_tests.py`,
   which it never had been. `test_delay_test.py` there had been carrying `test_no_lidar.py`'s
   description; it has its own now.
3. `main`, `mid360-retrain` and `vision-lock-faces` all point at the merge, so whichever one a
   machine has checked out, a `git pull` brings it everything.

### 47.3 Renumbered, and why it is the vision side that moved

Both branches had written a section 40 and a 41. The Mid-360 ones keep their numbers, because
`HANDOFF_MID360.md`, `MID360_PLAN.md`, `amr_status.py`, `control_node_v3.py`, `tank_api.py`
and the tests all cite them. The vision ones moved:

```
   faces and hand signals (11-04)           40 -> 45
   locking on, the gimbal follows (11-06)   41 -> 46
```

with every reference to them updated: inside 45 and 46, the banner, `decision.md` 17.11's
entries, `vision_node.py` and `gimbal_tracker.py`. So from 43 on the numbers are not in date
order: 45 is older than 44.

### 47.4 A bug that only the merge could make

The vision branch gave `gesture_vocab` a fifth command, `C_LOCK`. `d455_vision/live_gestures.py`,
written on the other branch a day earlier, colours every reading from a table of the four older
commands, so the first frame that read LOCK would have raised `KeyError` and killed the drill
viewer. Neither branch was wrong on its own. LOCK has a colour now, and the module asserts at
import that every command in `gesture_vocab.COMMANDS` has one. Mutation tested: drop the entry
and the import fails, naming `LOCK`.

**On the AMR, LOCK does nothing.** `d455_vision/sign_host.py` hands a fired LOCK to
`gesture_mission`, whose `_on_gesture` returns None for it, so it is logged as a sign and
ignored. The lock itself exists only in `vision_node.py` (46).

**Two sign stacks now sit side by side**, both on `gesture_vocab`: `d455_vision/` (arm and
finger signs; `sign_host.py` hosts the mission on the AMR, 44.2) and the laptop's
`vision_node.py` (faces, the LOCK, the gimbal following, 45 and 46). They were built a day apart
on different machines and know nothing of each other. Do not run both against one console and
one gimbal: two owners fight (46.4).

### 47.5 What stayed on the Jetson, and why two logs end in zeros

- `logs/drive_v3_2026-11-02_22-16-52.jsonl`, **2.39 GB**: 10.5 h of MANUAL with no LiDAR. Over
  GitHub's 2 GB per-file LFS limit, so it cannot be pushed at all. Listed in the Jetson's own
  `.git/info/exclude` (local, not versioned) so it no longer shows in `git status` there.
- The Jetson's three stashes: untouched. Its `Megatron-weld` worktree held weld work from
  10-07 to 10-15 that had never been committed (WELD_INSPECTION.md 8.24 to 8.35: the defect
  model, `weld_send.py`, the review page, the liquid lens). It was committed on its own branch
  as `c111a6e` and pushed, after `test_weld_orbit` 66 of 66, `test_weld_send` 12 of 12 and
  `test_liquid_lens` passed there. `weld-inspection` is still NOT merged into `main`. The
  only thing left out is an empty stray file named `dgx`.

**That log and `drive_v3_2026-11-09_22-21-05.jsonl` (about 80 min, mostly IDLE) both end in a
run of zero bytes.** Both sessions ended in a power cut, and the file's new length reached the
disk before its last contents did. `step_logger.py` flushes to the OS every 25 steps and never
fsyncs, deliberately, since it runs on the control thread, so any session a power cut ends can
look like this. `analyse_drive.py` already drops any line that is not JSON, so it reads them; any
new reader must stop at the first NUL rather than trust the length.

### 47.6 Verified, and what is not

- `verify_fixlists.py` on the Windows laptop, merged tree: **469 passed, 1 skipped**, the same
  skip as before (`capture_study/frames.jsonl` is gitignored, so no clone can answer it).
- `run_all_tests.py` on the laptop: **41 passed, 6 failed, and none of the six is the merge.**
  `test_twin` check 33 and `test_camera_planner`'s fold (342 ms against 200, 28.8) are the known
  Windows timing failures (45.5, 46.7). The other four, `test_amr_status`, `test_no_lidar`,
  `test_delay_test` and `test_steering_response`, stop on POSIX-only calls (`signal.SIGHUP`,
  `os.killpg`, `os.getuid`) that Windows does not have.
- **Those four pass on Linux.** On the Jetson, merged tree in a throwaway worktree:
  `test_amr_status` 207 of 207, `test_no_lidar` 56 of 56. On the Jetson's own checkout, whose
  copies of the other two tests and of everything they import are identical to the merge:
  `test_delay_test` 41 of 41, `test_steering_response` all passed.
- Also on the Jetson, merged tree: `test_gesture_vocab`, `test_gesture_mission`,
  `test_person_lock` and `test_flowchart` pass, and in `vision_venv`
  `d455_vision/test_sign_host.py` 9 of 9 and `test_hand_signs.py` pass with the LOCK rule in;
  `live_gestures.py` imports there with all six commands coloured.
- `tools/flowchart.py --check`: current, 309 files.
- `CLAUDE.md` against the Jetson's side of the merge: 540 lines added and **none removed**, so
  no Mid-360 text was lost in the hand merge.

**NOT verified:** nothing was driven or run on hardware, and the Jetson's checkout was not
moved. The iPhone app was not built (no Xcode on either machine). `d455_vision/test_*.py` sit
outside `tests/`, so `run_all_tests.py` does not run them; they were run by hand above.

### 47.7 Open

1. ~~**The Jetson's checkout is `eb0fd91`, one commit behind `main`.**~~ **CLOSED the same
   evening.** With nothing running on the AMR, its checkout was fast-forwarded to the merge,
   which changes no file of the driving stack. Still on branch `mid360-retrain`, which now
   points where `main` does.
2. **Section 42's original text** is in session `3b955dc3`'s log, which looks to be on the Mac.
3. **The two sign stacks** (47.4) want one owner of the camera and the gimbal before either runs
   with the other on the AMR. That is a decision, not a fix.

---

## 48. THE FIRST MID-360 DRIVE, AND WHAT COULD BE FIXED WITHOUT THE AMR (2026-11-17)

Pranav, about `drive_v3_2026-11-09_23-57-28`: *"There was a lot of things that went wrong in it
like IMU drifting, phantom objects, etc., so what was found from this?"*, then, with the AMR away:
*"what can we do that does not need it now"*. He chose all four fixes offered. **None of this has
been driven.** The Jetson was offline all session, so the log read is the copy committed on 11-12.

### 48.1 What the drive showed

The only armed drive on the Mid-360 and `2026-11-05_21-37-48/model_1999` (`cmd_lead` on), 502 s.
9 goals accepted, 3 reached; 21 more refused ("walled off", "boxed in", "inside an obstacle").

- **The model drives well when the map is right.** Leg 1: 2.38 m at 12 deg/m. Clean-map overshoot
  median 4 deg against 105 for `model_3000` (21.3) and 18-56 for `model_4000` (38.4); 87.8%
  toward the waypoint. 16 crossings, so encouraging rather than settled.
- **"IMU drift" is FAST-LIO losing POSITION, not heading.** Pose yaw over wheel yaw on 81 turning
  windows: 0.964. Position, lag-corrected 1 s windows where the pose moved over 5 cm more than the
  tracks rolled: 0 of 39 in the first 240 s, then 16 of 100, 15 of 41, and 45 of 80 after 420 s.
  At 466.0-469.5 s both tracks were stopped and the pose slid 1.25 m at about 0.35 m/s; through a
  pivot inside it the pose's heading followed the tracks (-58 deg) while the position kept
  sliding. An estimator coasting on a wrong velocity, not a person carrying the AMR.
- **Parked, it holds.** The dry run 4 minutes earlier: 2 minutes parked, 2.8 x 2.1 cm, 0.7 deg,
  nothing under 0.6 m. In the drive the parked pose wandered (10-15 cm, 3 deg) only while
  something stood within 10 cm of the AMR.
- **The pivot fit decays with it.** The reported centre sat 0-5 cm from the turning point (scatter
  under 1 cm) until 304 s, and 8-25 cm in changing directions after 340 s. An unsigned version of
  this fit first read "12.2 cm offset error"; the signed per-pivot fit retracted it.
- **Cause not found.** The slips were in the narrow lower passages, but the unexplained motion was
  only 57-72% along the passage axis, so not the textbook corridor degeneracy, and no recording
  existed to replay. 48.3 is that.
- **Phantoms have two sources.** (a) The slip: real walls painted where the wrong pose put them.
  The goal at (0.20, -4.06) became "inside an obstacle" at 468.3 s, mid-slide, and the 3-D map
  grew 110k to 136k voxels inside a 2 x 3 m patch. (b) Near returns while parked with a steady
  pose, 48.4.
- **Carried by hand at 251-254 s** (133 deg and 0.84 m, smooth, tracks stopped). Pranav: *"i moved
  the AMR towards the beginning and nothing after that."* So the jumps from about 8:03 (483-500 s,
  about 1 m in 2 s with the tracks nearly still) were FAST-LIO too, not handling.
- Loop 50 Hz median, 3.9% of steps over 40 ms, mostly the denser cloud on the control thread.
  Pose age 105-141 ms, inside the 40-400 ms the model trained on.

### 48.2 `pose_slip.py`: the wheels as a referee for FAST-LIO

On every new pose: how far the pose moved over 1 s against how far the tracks rolled, the encoders
shifted by `LAG_S` 0.05 (the measured 30-66 ms lead). Over `XY_TOL_M` 0.12 m per second the excess
is integrated, and at `ACC_M` 0.8 m it speaks, once per run. Heading is not compared.

Why accumulated metres and not one sample or a duration, replayed over 56 encoder-era drive logs,
counting AUTO only:

| | worst run |
|---|---|
| drives that went fine (08-24 x2, 08-25, 08-28 10:14, 10-13, 10-19) | 0.37-0.66 m |
| estimator failures (08-28 10:39, 09-02, 09-03 x2, 09-04) | 1.08-3.38 m |
| 11-09 Mid-360 | 0.99 m at 347 s, 2.16 m at 465 s |

Durations overlapped (healthy runs to 2.8 s, the shortest failure 3.4 s). The margin did not move
with `LAG_S` from 0 to 0.1; `XY_TOL_M` from 0.10 to 0.15 moved the worst healthy run between 0.59
and 0.72 m while every failure stayed at 1.98 m or more. **The L2's FAST-LIO overstated motion
too**: on the 7-of-7 drive (08-24 20:33) it read 0.49 m/s at 315 s against the encoders' 0.23,
for two seconds, and recovered. On 11-09 it would have latched at 349.3 s and 467.9 s.

`TankController._watch_slip`: under the policy (AUTO, EXPLORE) it latches the existing divergence
stop through the new `SafetyLayer.latch_diverged`; under a human it only warns, because lifting or
pushing the AMR is the usual cause there. Skipped with no LiDAR, and when the speed came from the
command model. **While the divergence latch is set nothing is painted** (3-D cloud, live grid,
planner's map, body sweep), whatever set it; clearing the estop clears it and restarts the count.
Drive logs gain a per-step `slip` (metres) and a `pose_slip` event.

`tests/test_pose_slip.py`, 9 groups, the replay above and the real loop's freeze among them.
Mutation tested 4 ways (fire on one sample, judge the command model, keep painting while latched,
latch under a human): 7, 2, 1 and 2 checks fail.

### 48.3 Every `--lidar mid360` run is recorded

`tools/mid360/bag_record.sh`, started by `run_tank.sh` once the pose age check has passed:
`/livox/lidar /livox/imu /Odometry` to `/mnt/ssd/bags/mid360_<stamp>`, in its own process group,
under `timeout -s INT` at `--record-minutes` (60), refused under 20 GB free, confirmed by SIZE
only (40.5: reading the `.db3` killed a recorder), a warning and never a stop when it fails, and
closed FIRST in `cleanup` with SIGINT. `--no-record` turns it off; the banner prints the path.

**`timeout` turned out to be the guard that matters.** It installs its own SIGINT handler whatever
it inherited and starts its child with the default, so restoring SIGINT is the SECOND guard: a
mutation removing only the restore passed, which is how that was found, and group 5 now removes
each guard alone. `tests/test_bag_record.py` under WSL Ubuntu 22.04 on the laptop: all pass,
including a recorder that ignores SIGINT (escalated after 15 s and reported "NOT closed" with the
`ros2 bag reindex` repair). It SKIPS on Windows and says so. **Not run against a real `ros2`.**

### 48.4 Three minutes of "walled off": near cells that nothing could forget

A cell is forgotten only on a bearing where a beam demonstrably passed it, and `_visibility` only
counted IN-BAND returns as that proof. The Mid-360 looks down: its top beam dead ahead leaves the
band floor at (0.259 - 0.05) / 0.1257 = 1.66 m. Parked 1.7 m from a wall after goal 2, the returns
at -17 to +2 deg, 0.22-0.32 m, stayed from 46 s to past 178 s, and every goal was refused.

Reproduced on the real `OccupancyGridV2`, `WorldMap` and planner with a synthetic Mid-360 scan
(`sim/mid360_view` slopes, the 59 deg field): a person 0.30 m ahead for 3 s, then gone. Wall at
1.70 m: still a full obstacle in the planner's map 10 s later. Wall at 1.20 m, the control: gone
in 5 s. In a 0.8 m corridor the planner said exactly "no route - it is walled off". (The synthetic
phantom clears by 15 s because its 1 cm noise occasionally lifts a wall return into the band; the
real one lasted minutes.)

**Fix: `ray_extractor_v2.FLOOR_FADE_FRAC` 0.80.** A floor return at range D proves its beam was
above the band floor for the first (1 - 0.05 / h) of its length, 0.807 at the Mid-360's 0.259 m.
It only adds to the FADE mask (never `seen`, so nothing is newly called free), only on bearings
this scan put on the floor, and never on a bearing with any in-band return, dead zone included.
The departed person: gone in 5 s with the wall at 1.70 m, like the control. A person who stays, a
10 cm box and a 3 cm pole that stay: occupied on every scan, as before. The corridor: routed
within 5 s. `tests/test_mid360_fade.py`, 6 groups, mutation tested 2 ways; `test_map_hygiene`,
`test_retrain_fixes` (its section 9 killed the blind-arc fade of 20.21), `test_low_channel` and
`test_self_mask` all pass with it.

**The simulator does NOT do this.** `sim_grid`'s view model marks a bearing "ONLY when it has an
in-band return". In phase 1 nothing ever leaves, so nothing differs; **mirror it in `sim_grid`
before phase 2 trains moving obstacles.**

### 48.5 Arrival at the end of a route the planner moved

`goto` already stores a goal nudged at the click, but the 2 s refresh nudges again when the goal
has become blocked since, without telling `self.goal`. Leg 2: the route's end walked
(4.85,-0.05) -> -0.15 -> -0.25 as the wall filled in; the AMR was within 0.25 m of it for 16.4 s
of 27.6 s, never closer than 0.280 m to `self.goal`, stalled, and was cancelled. Now arriving
within the radius of the route's end counts when the plan is `nudged`, and the `arrived` event
gains `at` (`goal` or `route_end`) and `goal_m`. `tests/test_arrival.py`, through the real
background refresh, both directions; removing the clause fails 3 checks.

### 48.6 Verified, and what is not

On this laptop: `verify_fixlists.py` **469 passed, 1 skipped**, unchanged. `run_all_tests.py`
**45 passed, 6 failed**, the same six as 47.6: `test_no_lidar`, `test_amr_status`,
`test_delay_test` and `test_steering_response` stop on `signal.SIGHUP` / `os.killpg`, `test_twin`
check 33 is the Windows refused-connection timing, and `test_camera_planner`'s fold read 898 ms.
`test_no_lidar`'s in-process loop groups, which run the new slip path, all pass. The four new
suites pass; `test_bag_record` passes under WSL and skips on Windows. `FLOWCHART.md` regenerated.

**Not verified:** any of it on the AMR. The POSIX-only suites have not run on Linux against these
changes (WSL has no torch, so the node cannot start there); run them on the Jetson. The recorder
has not met a real `ros2 bag`. The slip thresholds rest mostly on L2 drives plus one Mid-360 drive.
The floor fade has only met a modelled Mid-360 scan.

### 48.7 Open

1. **Why FAST-LIO slipped.** Drive with the recording on (48.3), then replay it.
2. Was anything really about 20 cm ahead of the AMR when it stopped after goal 2? (The carry is
   answered in 48.1.)
3. ~~Mirror `FLOOR_FADE_FRAC` in `sim_grid` before phase 2 (48.4).~~ Done, section 49.
4. A person pushing the AMR while the policy drives also stops it. That is intended.

---

## 49. PHASE 2 PREPARED: THE SIM FORGETS WHAT THE ROBOT FORGETS (2026-11-17)

Pranav: *"lets move onto phase2 as well, lets prepare for that"*. Phase 2 is 20.16's plan: resume
the phase 1 model (`checkpoints/2026-11-05_21-37-48/model_1999.pt`) with the level ceiling at 7,
moving obstacles (5) and maps that lie (6, 7). **Prepared and gated here. NOT STARTED, NOT
COMMITTED.**

### 49.1 The sim could not forget a mover's trail, and the robot now can

`sim_grid`'s view model only faded what it marked SEEN: beyond the 0.36 m dead zone and up to an
in-band hit. So a mover's trail near the tank, or over open floor ahead (1.66 m of view), stayed
until the episode ended. The robot has forgotten near cells since 20.3 and, since 48.4, over open
floor too. In phase 1 nothing ever leaves, so it never showed; phase 2 is all leaving.

Measured with the scripted driver, cells the sim's map held occupied where nothing was solid or
visible, per env (compared in the grid's own `[iy, ix]` layout; the first count compared against
`world.truth` untransposed and read 29 at level 3, which was the transpose, not the sim):

| | within 0.6 m | within 1.5 m |
|---|---|---|
| level 3, static | 0.0 -> 0.0 | 0.0 -> 0.0 |
| level 5 | 11.8 -> 4.8 | 28.4 -> 19.0 |
| level 7 | 8.7 -> 3.5 | 21.0 -> 14.0 |

**Applied, under the view model only** (the exact view, and every exact-scene test, unchanged):
a separate fade mask, from `RAY_MIN_M` up to an in-band return beyond the dead zone, or on a
bearing with none, up to `FLOOR_FADE_FRAC` (0.80, the robot's, pinned equal) of where that
bearing's top beam meets the floor, stretched by the episode's lean and never at or past the first
solid cell. Unconfirmed expiry still keys on SEEN and compounds, the robot's order. `observed`
never takes it. `sim/tests/test_sim_grid.py` group 9, both directions: a departed thing over open
floor is forgotten (and is not with the floor rule off), a wall anchors the near fade (which the
exact view does not do), real obstacles at 0.25 and 0.60 m that stay are never forgotten, and
`observed` is identical.

**The expert gate is the controlled measure of what it changes.** Same laptop, same seed, only
`SimOccupancyGrid.update` swapped back to the committed one:

| level | success, old -> new | timeouts | bumps |
|---|---|---|---|
| 5 | 17.2% -> 34.3% | 75.0% -> 56.7% | 89.1% -> 86.6% |
| 6 | 25.4% -> 36.4% | 68.7% -> 56.1% | 77.6% -> 78.8% |
| 7 | 18.8% -> 38.5% | 71.9% -> 53.8% | 95.3% -> 86.2% |

The reflex was timing out, held up by trails of obstacles that had gone. Phase 2 on the old grid
would have taught the policy to work around phantoms the robot no longer has.

Cost: `env.step` at 4096 envs, level 5, CUDA, three alternating runs each: 493-528 ms committed,
519-539 ms new, **+2.5%**. A first single pair read +31%; that was warm-up.

### 49.2 Both gates, on this tree

- **Sim suites:** `test_sim_grid`, `test_tank_task`, `test_world_gen`, `test_dynamics`,
  `test_footprint`, `test_camera_sim`, all pass.
- **Expert gate PASSED**, 64 envs, 64 episodes, CPU:

```
lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals
 0   64   100.0%  0.842     2.80   0.351   0.0%   0.0%   0.0%   3.72
 1   64    95.3%  0.857     3.36   0.196  17.2%   4.7%   0.0%   3.70
 2   64    92.2%  0.838     3.43   0.199  12.5%   7.8%   0.0%   3.48
 3   64    95.3%  0.837     3.59   0.129  17.2%   4.7%   0.0%   3.66
 4   64    82.8%  0.829     4.13   0.119  29.7%  17.2%   0.0%   3.19
 5   67    34.3%  0.801     5.85   0.017  86.6%   9.0%  56.7%   2.09
 6   66    36.4%  0.852     5.95   0.030  78.8%   7.6%  56.1%   2.32
 7   65    38.5%  0.912     6.15   0.012  86.2%   7.7%  53.8%   2.37
```

- **The 200-iteration check, RESUMED as phase 2 will run it** (`--resume_ckpt` model_1999,
  `--start_level 4 --max_level 7`, 64 envs, CPU), graded by the new
  `tools/mid360/grade_phase2_check.py`: every check passes. Arrival paid on 199 of 200 iterations,
  progress on 200 of 200, mean_level 4.51 -> 5.68, noise 0.154. **Read the rest as the starting
  point, not a failure:** first fifth to last fifth, success 61% -> 15%, bumps 22% -> 92%, mean
  reward +26 -> -64. A model that has never met a mover is promoted straight into them (any goal
  promotes) and mostly bumps; the scripted reflex bumps 79-87% at levels 5-7 too.

Phase 1's grader required mean_level never above 4, which is wrong for a run whose point is to go
above it; hence the new grader (ceiling 7, the curriculum must pass 4.2, no collapse under 3).

### 49.3 How to start it

On this laptop, from a clean copy pinned to a commit, as phase 1 ran (8.16):

```
git -C C:\Megatron_mid360 fetch C:\Users\user\Desktop\Megatron main
git -C C:\Megatron_mid360 checkout <commit>
powershell -ExecutionPolicy Bypass -File C:\Megatron_mid360\tools\mid360\rtx_run_phase2.ps1 -Commit <commit>
```

`tools/mid360/rtx_run_phase2.ps1` refuses a copy at another commit or with changes, runs the
200-iteration check on the CPU beside 4096 envs x 1500 iterations on the GPU, applies the
fast-cores fix itself a minute in, and stops the long run if the check fails. `STATUS_phase2.txt`
and `train_phase2.log` in `C:\Megatron_mid360_runs`. At phase 1's 24.6 s an iteration that is
about 10.5 hours; a Colab A100 would be about a third of that, but needs a notebook pinned to the
new commit, and so a push.

### 49.4 Watch, and what is NOT changed

- **The curriculum's equilibrium.** +1 on any goal and -1 on any bump (20.15) settles where bumps
  roughly match goals; with movers that may sit at a high bump rate and make contact the main
  gradient. Watch `Episode / bump_rate` against `mean_level`; if the level climbs while bumps stay
  above about 80%, it is buying level with contact, as 20.15 measured on the L2.
- **A mover can hit a STATIONARY tank** (22.7 item 7). Levels 5-7 are the first place parking is
  not safe. Not changed here.
- Rewards, observation and action are unchanged from phase 1: the same contract, so the resumed
  weights load and the robot needs nothing new to run the result.

### 49.5 Verified, and what is not

Phase 2 is ON HOLD by Pranav until phase 1 is complete enough (section 50). Everything above stays
ready.

Verified: everything in 49.1 and 49.2, on this laptop's RTX GPU and CPU; after the sim change,
`verify_fixlists.py` 469 passed and 1 skipped (unchanged) and `test_camera_parity` passes. **Not verified:** the
phase 2 run itself; the launcher end to end (it has not been run; it reuses phase 1's pattern);
the sim's forgetting against a real Mid-360 cloud with a person walking past.

---

## 50. THE NEXT DATA SESSION IS READY (2026-11-17)

Pranav: *"i wont go ahead with phase 2 yet until phase 1 is done to a certain level of
completness. so have everything ready for phase 1 so that i can get the data i need to train a
new model"*. Phase 1 here is the loop `HANDOFF_MID360.md` section 1 names: measure what the
retrain needs from the AMR, change the simulator to match, train. He chose all four parts
offered. **`DATA_SESSION.md` is the checklist, in order, with every command. Nothing in it has run
on the AMR; every tool is tested on stand-ins.**

| Part | Tool | What it feeds | Tested |
|---|---|---|---|
| Obstacle checks: board, pole, box, a person walking past, parked | `tools/mid360/obstacle_check.py` (`plan`, `report`, `walkpast`, `summary`) | `sim/mid360_view.HIT_PROB` and `THIN_RATIO`, the range scale (`S.RAND_RANGE_SCALE`), and 48.4's forgetting on a real cloud | `tests/test_obstacle_check.py`, 67 checks on synthetic captures in `mid360_capture`'s exact packet format; mutation tested 5 ways |
| The late pose: six fresh starts | `tools/mid360/lag_watch.sh`, now repo-relative with a clean/late count | the 1.3 s start of MID360_PLAN 5 (driving, not training) | syntax only |
| Motor gaps | `tools/mid360/motor_gaps.py` (`reversal-straight`, `long-hold`, `first-move`), reusing `delay_test.py`'s stops and checks | `TRACK_SLACK_RAD`, `DEAD_ZONE_PIVOT`, `CMD_DEAD_STEPS_*` (8.15's "still assumed") | `tests/test_motor_gaps.py`, 57 of 57 on Windows, 60 of 60 under WSL; mutation tested 8 ways |
| The test course, recorded | `tools/mid360/course.py` (built-in `open180`, `square`, `straight`; room courses `mark`ed by hand) and `tools/mid360/session_report.py` | the FAST-LIO slip (48.1), replayed from the recording, and the per-leg score a new model must beat | `tests/test_course.py`, a fake console: start-frame maths, refusal, ESTOP, timeout cancels, marked course refused in another FAST-LIO session; the report against a synthetic log |

Three decisions inside the tools, worth knowing before reading their numbers:

- **The obstacle plan has no board 3 m dead ahead.** The beams leave the band by 1.66 m dead ahead
  and end on the floor by about 2.2 m, so the range scale is measured at 2 and 3 m at 90 deg
  left, where they reach. An EMPTY-room capture comes first and every later capture is compared
  with it, so **the AMR must not be touched for the whole part**.
- **Straight chassis motion is read from the IMU accelerometer** integrated along the line of
  travel (the gyro cannot see a straight, the encoders are on the wrong side of the slack, and
  FAST-LIO cannot run while the tool holds the IMU port), with the wheel-speed dip as an
  encoder-only cross-check. It refuses a verdict when the two disagree.
- **A course marked by hand only runs in the FAST-LIO session it was marked in**, because the
  frame restarts with FAST-LIO.

`session_report.py` on the 2026-11-09 drive (no course file, so AUTO stretches): three arrivals,
the 45% `blocked` of leg 2, slip 0.99 m at 276 s and 2.16 m at 418 s, the same as 48.1 found by
hand. Its loop rate is steps over the run (50.0 Hz), not the median gap, which read 57.7.

**Not verified:** none of the four has met the AMR. `obstacle_check`'s frames and `motor_gaps`'s
IMU socket drain are new code against real data; `DATA_SESSION.md` section 0 includes one free
check on a real capture that already exists. The Linux-only suites run on the Jetson first.

**GITHUB'S HISTORY WAS REWRITTEN between 11-12 and 11-17, by someone else.** On fetching, `main`,
`mid360-retrain` and `vision-lock-faces` on GitHub were all at `8ac80d8`: the same 173 commits,
messages, author and dates as this laptop's `d65f8e7` history, with new ids and no common
ancestor, and an identical tip tree (`18deac0d`). The shape of a cleanup that removed something
from old commits. So the old history was NOT pushed back: this laptop's `main` was moved onto
`origin/main` (`git reset --mixed`, nothing lost, identical files), and today's work went up on
top of it as `43467c9`, a plain fast-forward on all three branches. Any machine still on the old
history (the Jetson, the Mac) will see "unrelated histories" on `git pull`; `DATA_SESSION.md`
step 0 has the safe way through. Who rewrote it, and why, is not recorded here.
