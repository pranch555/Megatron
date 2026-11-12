# decision.md - why Megatron is built the way it is

Every task this project has worked through, what was decided, and why. It is
the "why" companion to two other files:

- `CLAUDE.md` is the full lab notebook: every measurement, in the order it
  happened, at full length. When a record here says "CLAUDE.md 17.3", that is
  where the evidence lives.
- `FLOWCHART.md` is the map: which file talks to which, and how the pieces
  run.

This file sits between them. It is short enough to read in one sitting and
it answers one question per entry: **why is it like this, and what else was
tried.**

### How to read an entry

> **The decision, in bold.** Why: the reason, with the number that decided
> it. Rejected: what else was considered and why it lost. Status: whether it
> still holds. (Source: where the evidence is.)

Status words used throughout:

- **in force** - the code works this way today
- **superseded** - replaced by a later decision, which is named
- **reverted** - tried, measured, and backed out; kept here so nobody retries it
- **open** - decided in principle, not yet done

### How it stays current

A decision is recorded here **when it is made**, not reconstructed later. A
new section is added per task, at the bottom of the task list, in the same
format. The full measurement record still goes into `CLAUDE.md` as before.

---

## Contents

0. [The rules that came out of the decisions](#0-the-rules-that-came-out-of-the-decisions)
1. [The Isaac-era stack (2026-08-05 to 08-07)](#1-the-isaac-era-stack-2026-08-05-to-08-07)
2. [First hardware bring-up (2026-08-08 to 08-12)](#2-first-hardware-bring-up-2026-08-08-to-08-12)
3. [The rebuild and the retrain design (2026-08-12 to 08-18)](#3-the-rebuild-and-the-retrain-design-2026-08-12-to-08-18)
4. [The 08-17 drive, the reward rebuild and the training recipe](#4-the-08-17-drive-the-reward-rebuild-and-the-training-recipe)
5. [The 08-20 simulator rewrite](#5-the-08-20-simulator-rewrite)
6. [The 08-20 evening changes](#6-the-08-20-evening-changes)
7. [Switching the robot to the v3 policy (08-21)](#7-switching-the-robot-to-the-v3-policy-08-21)
8. [The coast, the motor board and the stop (08-22)](#8-the-coast-the-motor-board-and-the-stop-08-22)
9. [The overshoot: four sim-to-real gaps (08-23)](#9-the-overshoot-four-sim-to-real-gaps-08-23)
10. [Blind at close range: FAST-LIO blind (08-23 night)](#10-blind-at-close-range-fast-lio-blind-08-23-night)
11. [Caged by its own map (08-24)](#11-caged-by-its-own-map-08-24)
12. [The curriculum ceiling and model_3000 (08-24)](#12-the-curriculum-ceiling-and-model_3000-08-24)
13. [The low channel and the planner thread (08-24 evening)](#13-the-low-channel-and-the-planner-thread-08-24-evening)
14. [The room was too big (08-27)](#14-the-room-was-too-big-08-27)
15. [The console cloud and the battery (09-02 to 09-03)](#15-the-console-cloud-and-the-battery-09-02-to-09-03)
16. [The colour point cloud (09-04)](#16-the-colour-point-cloud-09-04)
17. [Camera, gimbal, missions and rooms (09-01 to 09-28)](#17-camera-gimbal-missions-and-rooms-09-01-to-09-28)
18. [Digital twins, the theme and the doors (09-29 to 10-06)](#18-digital-twins-the-theme-and-the-doors-09-29-to-10-06)
19. [Backup, cleanup and the flowchart (10-13)](#19-backup-cleanup-and-the-flowchart-10-13)
20. [The weld captures folder lives in the project, ignored (10-13)](#20-the-weld-captures-folder-lives-in-the-project-ignored-10-13)
21. [The room twin re-laid from new photos (10-13)](#21-the-room-twin-re-laid-from-new-photos-10-13)
22. [The room twin's AMR follows the real AMR (10-13)](#22-the-room-twins-amr-follows-the-real-amr-10-13)
23. [Tap the room twin and the AMR drives there (10-13)](#23-tap-the-room-twin-and-the-amr-drives-there-10-13)
24. [The lag, phase 1, and model_4000 again (10-15)](#24-the-lag-phase-1-and-model_4000-again-10-15)
25. [The Mid-360 in the simulator (11-03)](#25-the-mid-360-in-the-simulator-11-03)
27. [The motor chain, the slack and the dead zone (11-04 night)](#27-the-motor-chain-the-slack-and-the-dead-zone-11-04-night)
28. [The D455 on the laptop (11-05)](#28-the-d455-on-the-laptop-11-05)
29. [The Mid-360 model is the deployed model (11-05)](#29-the-mid-360-model-is-the-deployed-model-11-05)
30. [The Mid-360 chain and the signs on the AMR (11-05)](#30-the-mid-360-chain-and-the-signs-on-the-amr-11-05)

Appendix A. [Calls that turned out wrong](#appendix-a-calls-that-turned-out-wrong)

---

## 0. The rules that came out of the decisions

These are not style preferences. Each one is a lesson the project paid for,
usually more than once, and each is the reason behind several entries below.

- **A drive log tells you SOMETHING is wrong, not WHAT.** Nine diagnoses read
  out of drive logs were later killed by a controlled measurement: weak
  track, yaw gain 2x, coast 2x (15.9), carpet yaw gain (16.7), the tank
  seeing itself (20.13), the reward causing the obstacle deadlock (23.2), a
  311 ms estimator lag (23.4), the mount drifting (27.6i). A bench test that
  moves one variable beats any amount of log reading. (CLAUDE.md 16.7)
- **Any constant typed by a human, or measured once and stored, will drift
  or be wrong.** Measure it from the data every scan if possible. Five
  silent killers in the sensing chain had this shape before the rule was
  written down. (12.2)
- **Derive groups from ANGLES, never from index literals.** A typed index
  list went stale twice; once it would have pointed the emergency stop at the
  right flank and missed dead ahead entirely. (13.2, 15.3)
- **Write the derivation next to the number.** A bare constant can only be
  trusted; one with its reasoning beside it can be checked, and checking is
  what caught three defects in one review. (13.6b)
- **Two clocks that are compared have to be the same clock.** Broke three
  times: the sim watchdog (15.4), the pose lead (20.23), the camera across two
  machines (27.6d).
- **A reward term does not have one job.** Weakening a term judged only on
  the case you are thinking about broke the policy twice. Measure what it
  does on the other 99% of steps first. (16.13, 20.21)
- **Sim-to-real parity is a property of the NUMBERS, not the code.** Print
  every observation channel's distribution from a real log beside the same
  channel from a rollout. One table found the low-channel fault; it had
  never been made. (22.3)
- **A check must pass on the honest case as well as fail on the dishonest
  one.** A safety check that false-alarms trains people to ignore it.
  (16.12, 20.13)
- **A diagnostic that can only ever answer, answers wrongly.** Tools must be
  able to say "no verdict" and why. (20.1b)
- **Gate every long training run** behind the expert gate (can a scripted
  driver do the task) and a 64-env sanity run. Both caught run-ending bugs
  that reading the code could not. (13.6, 12.4, 14.7)
- **Commands are copy-paste ready.** Real paths, no placeholders, because
  they are run verbatim. Hyphens only, never em or en dashes. (Section 1)

---

## 1. The Isaac-era stack (2026-08-05 to 08-07)

The first navigator was trained in Isaac Lab on Windows. All of its
checkpoints were retired on 2026-08-12 (section 3), but the training lessons
carried over.

- **Two layers: a frozen low-level "Task A" driver under a trained
  navigator.** Why: separate wheel control from navigation so each could be
  trained cheaply. Rejected: one end-to-end network (revisited and adopted
  in section 3). Status: superseded by section 3. (CLAUDE.md 3)
- **Rewards "rev 2": collision -20 and terminal, clearance shaping on TRUE
  analytic clearance rather than on the rays.** Why: at gamma 0.99 and 50 Hz
  the value horizon is about 1.5 s, so the lost future has to be priced
  explicitly; and the policy may see only rays while the reward knows more.
  The privileged clearance term was the single biggest unlock: run 3 broke a
  plateau at mean_level 2.2 that two runs with different exploration had
  both hit. Status: the principle (privileged reward, observable inputs) is
  in force; the weights were repriced in section 4. (CLAUDE.md 4, 5)
- **entropy_coef 0 plus a hard noise floor, MIN_NOISE_STD 0.15.** Why: with
  entropy 0 the action std collapsed to 0.00 by iteration ~1000 (run 1);
  with entropy above 0 it ran away (Task B). Status: in force. (CLAUDE.md 4, 5)
- **Read skill off mean_level and fixed-difficulty play, never off the
  training collision rate.** Why: a promote/demote curriculum equilibrates
  where success roughly equals failure, at any skill level, by design.
  Status: in force. (CLAUDE.md 5)
- **Measure the instrument before blaming the policy.** The room stage's
  "failure" (1.23:1) became about 3:1 purely by fixing two unfair test
  constructions. Status: in force as a rule. (CLAUDE.md 5)
- **Train any generalist with enclosing walls, partitions and concave
  corners.** Why: the zero-shot gap to the scanned room came from a box world
  with no walls. Status: in force; it is why `world_gen` builds rooms.
  (CLAUDE.md 6)
- **The v1 robot runtime (README section 6, 2026-08-08):** rays are
  RAY-CAST, not sector-min, because training used thin rays and sector-min
  read 0.21 m short in clutter; a blocked forward arc removes only the
  forward component and keeps the pivot, because the navigator had no
  reverse gear; the speed cap scales both wheels by one factor so turns are
  not straightened; the 2-D grid is the column minimum of the height band, to
  keep "everything collidable is ray-visible". Status: all four survive in
  the v3 stack. The v1 node itself was removed in section 19.

## 2. First hardware bring-up (2026-08-08 to 08-12)

- **Two motors, not four; drive the board only through its closed-loop
  speed register (0x33).** Why: the chassis has one motor per side, and the
  open-loop PWM path (0x1F) does not turn these motors at all. Motor type
  register 0x14 resets to 0 on every power cycle, so every script sets it.
  Status: in force. (CLAUDE.md 11.1, 11.2)
- **ARRIVAL_RADIUS 0.25 m, not 0.15.** Why: the robot plateaued at ~0.155 m
  and then orbited. Status: in force. (11.1)
- **Correct four sensing-chain faults in software, each from a measurement:**
  FAST-LIO does not gravity-align (29.72 deg mount tilt made the band reject
  everything), never fills the twist field (v and w arrived as zeros),
  reports the SENSOR pose not the chassis (0.0575 m swing on a pivot), and
  the LiDAR sits -5.33 deg off the forward axis. Status: in force, loaded
  from `tank_level_calib.json`, `tank_lidar_offset.json`,
  `tank_yaw_align.json`. (11.3)
- **Time dilation k = 1.52 for the old 0.5 m/s policy.** Why: capping wheel
  speed after the policy decided left 1% of output for steering; running the
  loop k times slower keeps per-step displacement exact. Status: superseded;
  the v2 policy's V_MAX is executable, so `--time-scale` stays 1.0. (11.4,
  12.1)
- **Track width 0.168 m from five direct pivot measurements.** Rejected: 0.22
  inferred from drive logs, 31% too large. Status: in force. (11.5)
- **Start the LiDAR first, then FAST-LIO.** Why: started into silence,
  FAST-LIO never reaches "IMU Initial Done" and does not recover. Status: in
  force in `run_tank.sh`. (11.5)

## 3. The rebuild and the retrain design (2026-08-12 to 08-18)

Everything was to be retrained from scratch for the real robot. The design
work is in RETRAIN_PLAN, HANDOFF, TRAINING_CHANGES and TRAINING_EXPLAINED;
the record below keeps the decisions that still shape the code.

### 3.1 Mission and architecture

- **The mission: map an unfamiliar room, store the map, then drive to any
  point in it; a scanning pose in front of a detected box comes later.** Why:
  indoor inventory. "Go to any point" cannot be done by a reactive policy at
  any amount of training. (RETRAIN_PLAN "THE MISSION", A)
- **Only local route following (and later the arrival pose) is learned.
  Mapping, frontier exploration, map storage, planning and detection stay
  classical.** Why: those are solved, deterministic and debuggable, and a
  planner underneath makes the policy's job easier. Rejected: learning
  exploration or planning, which "turns a hard project into an open-ended
  one". Status: in force. (RETRAIN_PLAN A)
- **Retrain everything from scratch; no existing checkpoint is reused.**
  Why: the sim's 4-joint USD, radius, arrival radius and wheel radius were all
  wrong for the real robot. Status: in force. (11.7)
- **One network: goal + rays -> (v, w) -> arithmetic -> wheels. The Task A
  driver is deleted.** Why: the board's own speed loop tracks commands to 1%,
  so a learned driver adds nothing. Status: in force. (11.7, RETRAIN_PLAN 0)
- **The simulator is pure torch, with no Isaac dependency.** Why: Isaac Lab
  was only ever a convenient interpreter that already had rsl_rl; pure torch
  runs under plain python3, on the Jetson, a Mac and Colab. Status: in force.
  (12.5)
- **Keep the (v, w) action space; do not output per-track speeds.** Why: a
  two-motor tank has exactly two controls, so any action space is a change of
  basis; in wheel space "drive straight" is a diagonal a diagonal Gaussian
  cannot express, and the same exploration noise lands 1.49x more heading
  disturbance. Status: in force; if more authority is wanted, raise the
  decision rate instead. (17.8)
- **Keep the network at [128, 128, 64] ELU.** Why: runs 1 and 2 plateaued at
  the same place under different exploration, so the reward was binding, not
  capacity; growing the input adds few parameters. Status: in force at 258
  (later 263) inputs. (RETRAIN_PLAN A0 D3)
- **The scanned Polycam room is held out and never trained on.** Why: it is
  the only honest generalisation test. Status: in force; the exam itself was
  never built. (RETRAIN_PLAN O, P.4)
- **A home dock instead of relocalisation, a geofence as the first
  containment, and the policy as one box inside a supervisor state machine.**
  Why: FAST-LIO does not relocalise; an open door leads to the whole building.
  Status: the geofence exists; dock and portals not built. (RETRAIN_PLAN B.3
  to B.5)

### 3.2 The body model

- **Integrate the body analytically from the measured model, not PhysX:**
  asymmetric actuator lag (rise 0.061 s, fall slower), yaw = 0.2583 x wheel
  difference (R^2 0.99993), 50 Hz. Why: rays, collision and clearance were
  already analytic, and this deletes every guessed physics constant. Mass
  enters through lag constants measured on the robot. Accepted loss: tipping,
  ramps and contact dynamics. Rejected: a PhysX articulation, payload-mass
  randomisation. (RETRAIN_PLAN A0 D1, I)
- **A single symmetric lag was rejected** because a differential drive turns
  by slowing one track, so it gets steering wrong in the direction that
  matters. (RETRAIN_PLAN I 2.1)
- **Rectangle footprint (0.3048 x 0.1905 m), evaluated at the actual
  heading.** Why: the circle was 1.89x too wide driving straight; the radius
  was right, the shape was wrong. (RETRAIN_PLAN H)
- **Keep every number in the virtual 0.044 m wheel convention; effective
  track width 0.168, not the geometric 0.1524.** Why: the board scale, the
  speed ceiling and the yaw gain were all fitted in it; mixing in the
  physical 0.02743 m radius is a 1.6x error, and the geometric width turns
  10.4% slow. (RETRAIN_PLAN H, J)
- **V_MAX 0.31 m/s so the whole action box executes inside the board's
  linear region.** Why: 0.36 m/s and a full turn cannot both be commanded, and
  saturation eats the steering differential. (RETRAIN_PLAN G.1)
- **Allow reverse, deliberately asymmetric (v in -0.10 to +0.31), for
  extraction only.** Why: a rectangle can drive into places it cannot pivot
  out of. Reverse must cost something and never go into unknown space; a
  rear hard stop in the safety layer was required. Status: reverse in force;
  the rear hard stop is NOT built (open). (RETRAIN_PLAN E)
- **Arrival pays only when the AMR has settled (|v| < 0.05, |w| < 0.2 for
  ~10 steps).** Why: forces a planned deceleration, kills the orbit, and a
  camera scans from a standstill. Status: in force in the sim; the robot node
  arrives on distance alone (open, Pranav's call, CLAUDE.md 25.8).
  (RETRAIN_PLAN F.2)
- **Grid index conventions ([ix,iy] and [iy,ix]) meet only through named
  adapters, each with an asymmetric off-centre test.** Why: two silent
  transposes, one of which showed the rays a transposed world. A third was
  found on 09-07 in the sim body eraser (17.9). (HANDOFF Conventions 1)

### 3.3 Observation and sensing

- **Freeze the observation once, before writing sim code.** Why: every change
  costs a full retrain. The contract still moved 112 -> 144 -> 258 -> 263,
  each time for a measured reason. (RETRAIN_PLAN C)
- **The first v2 layout (112 dims): two waypoints, validity flags, one
  stacked previous ray frame.** Why: two waypoints take a corner in one arc;
  a range of 3.0 meant both "clear" and "never looked"; with 60 to 210 ms of
  latency a single frame cannot tell approaching from receding. Rejected: an
  LSTM. Status: the blocks survive in the 258 layout. (RETRAIN_PLAN C)
- **No "caution dial" input.** Why: every other input measures the world; a
  knob has nothing to validate it against and becomes a second speed limit.
  (TRAINING_CHANGES 10)
- **Effective LiDAR FOV 200 deg, not 180.** Why: derived from the coverage
  measurement. (RETRAIN_PLAN Q0)
- **Ray noise 0.0145 m (measured), not 0.05.** (RETRAIN_PLAN D 3.6)
- **`RAY_MIN_M` 0.10 split from `SELF_RADIUS` 0.20.** Why: one constant was
  doing two jobs; a 0.20 m march floor blinded 64% of the clearance band, and
  an object on the bumper read 3.0 m. Blind fraction 64% -> 1.7%.
  (TRAINING_CHANGES 1.2)
- **Randomise the band floor per episode (0.05 to 0.25 m) rather than lower
  it.** Why: a lower fixed cutoff trades a blind window for floor-noise false
  obstacles; randomising models the miscalibration actually met. (TRAINING_CHANGES 4.2)
- **Randomise the L2's range scale (1.00 to 1.10) rather than correct it.**
  Why: it reads 6.5% long; a correction applied in two places would make the
  map and rays disagree. (TANK_SPEC 4)
- **Model a 80 to 240 ms observation latency ring.** Why: measured 60 to 210
  ms. (HANDOFF B4)

### 3.4 Map and planner

- **Model the accumulating occupancy grid in the sim, with the robot's own
  hit and decay rules, and march rays over it.** Why: memory was confirmed
  essential on the robot; one build closed five sim-to-real gaps. Sim rays
  match the deployed extractor over 4600 rays. (RETRAIN_PLAN D.3)
- **Decay only the cells the current scan looked through.** Why: with a
  157.5 deg rear blind arc anything turned away from faded in 3.7 s and the
  planner routed back through a just-avoided barrier. A wall now survives 19
  s of looking away. (TRAINING_CHANGES 5.1)
- **Training waypoints come from the policy's own grid; the reward geodesic
  stays on ground truth.** Why: below level 6 the policy had trained on
  perfect waypoints. (RETRAIN_PLAN A0 D2)
- **A wavefront, not A\*.** Why: the reward needs the geodesic from EVERY
  cell, and a flood batches across 4096 environments; the same code runs on
  the Jetson. Plan on 10 cm, collide on 5 cm. (RETRAIN_PLAN B.1)
- **Waypoints interpolated from the true position; the +2 waypoint bonus pays
  once per leg; descent capped at 24 steps.** Why: hovering paid +100/s
  against +10 for settling. (HANDOFF B1, F4, C4)
- **Startup pivot scan: two turns in about 10 s.** Why: cells confirm only
  after repeated hits; the first turn maps, the second hardens. (TRAINING_CHANGES 7)

## 4. The 08-17 drive, the reward rebuild and the training recipe

- **Fit the floor PLANE every scan (`floor_plane.py`) instead of trusting a
  stored tilt.** Why: the mount tilt read 29.7 deg at bring-up and 32.8 to
  33.9 deg on 08-17; 3 to 4 deg of residual moves a point at 3 m by 21 cm
  against a 28 cm band. The per-patch minimum is unbiased by clutter because
  an object on the floor can only push a return up. Status: in force.
  (12.2)
- **Fix the reward terms by measuring their contribution over a real
  rollout.** `unknown_caution` carried 0.00% of the mass; the per-step
  clearance penalty made slowing down cost more, so full throttle past
  obstacles was optimal (all 16 recorded collisions at 85% speed); the
  clearance penalty had R^2 = 0.026 against the observation. Status: the
  method is in force; individual terms changed again in sections 5 to 6.
  (12.3)
- **When contact stopped terminating episodes, reprice everything priced
  against termination.** Why: the sanity gate caught a random policy
  re-entering contact 6.4 times per episode for -128, and a policy that
  learned to park because speed-scaled clearance terms made stopping free.
  Status: in force as a rule. (12.4)
- **The hardware design is frozen; solve sensing problems in software.** The
  32 deg downward mount is deliberate (it sees the floor near the tank) and
  the 157.5 deg rear blind arc is its accepted price. The band keeps a 0.35 m
  lid because driving under furniture is required. Status: in force. (12.5)

### 4.1 The reward terms, as rebuilt (08-13 to 08-18)

- **Progress is GEODESIC, +10 per metre, and symmetric.** Why: Euclidean
  progress punished driving around a wall, which was the 550-step trap.
  Symmetric progress telescopes to net displacement and cannot be farmed by
  driving out and back. Sampled bilinearly, because nearest-cell lookup made
  progress exactly zero on 90.2% of steps. (RETRAIN_PLAN F.1, R.3)
- **Clearance is charged as -0.25 x (0.35 + 0.65 x speed) per metre of
  deficit, target 0.30 m.** Why: a flat per-step charge doubled the bill for
  slowing down; fully speed-scaled, the policy parked. The 0.30 target fits
  the 0.190 m perceive-decide-stop chain. (TRAINING_CHANGES 2.2, 2.4)
- **`approach` (-0.5 x deficit x speed^2) pays for braking.** Why: nothing
  did; speed squared makes the total over a stretch proportional to speed.
  (TRAINING_CHANGES 2.3)
- **Collision -8 and non-terminal; contact -0.15 per step, released after 10
  s.** Why: the policy had never acted from a touching state, so reverse was
  unlearnable; getting unstuck is a manoeuvre, and staying wedged costs -75.
  (TRAINING_CHANGES 2.5, 2.6)
- **`action_oob` -0.5.** Why: the throttle was clipped on 76.7% of steps, so
  the speed gradient was identically zero. (TRAINING_CHANGES 2.1)
- **Time -0.01 per step** so standing still is not free. (RETRAIN_PLAN F.2)
- **Reverse penalties scale with reverse speed, not its sign.** Why: the
  policy crept backwards at 1.4 cm/s paying both on every step and the reward
  fell to -280. (TRAINING_CHANGES 9b.2)
- **`boot_forward` +0.03, decaying to zero by iteration 300.** Why: a gate run
  learned to spin in place; the landscape was fine but the policy never found
  the driving region before its noise hit the floor. An on-ramp, not a
  repricing. (TRAINING_CHANGES 9b.1)

### 4.2 The world and the curriculum

- **Levels span room complexity and map error, not box count:** clutter and
  low items at 2, thin legs at 4, movers at 5, a lying map at 6 and 7.
  (RETRAIN_PLAN L.6)
- **Every obstacle has a height; solid above 0.033 m of ground clearance,
  visible above the episode's band floor; free-standing floor clutter with
  30% in the trap window.** Why: 300 audited rooms had no solid-but-unseen
  object, while the 08-17 failure was a bag mid-floor. (TRAINING_CHANGES 4.1)
- **Crossing low clutter costs speed and kicks the yaw the same way every
  time; the AMR stalls on anything over 12 mm below 0.08 m/s.** Why: tracks
  climb with momentum or not at all. (TRAINING_CHANGES 4.3)
- **Movers 0.15 to 0.60 m/s, ramped by level.** Why: a 1.5 m/s mover is 5x
  the AMR's top speed and teaches that collisions are random. (TRAINING_CHANGES 4.1c)
- **60 s episodes with 3 to 5 goals and a route budget.** Why: only 34% of
  routes were completable in 30 s; after, 100%, and timeouts fell 76% -> 3%.
  (HANDOFF F1, F2)
- **Randomise actuator lag, track width, yaw gain, latency, battery, pose
  drift, a per-metre yaw pull and map staleness, not mass, damping and
  friction.** Why: mass is already in the measured lag constants; the pull is
  track slip the board cannot cancel. (RETRAIN_PLAN M, HANDOFF B6)

### 4.3 PPO, compute and Colab

- **rsl_rl 3.0.1 with the Isaac-era recipe kept; num_envs 4096 because it is
  the PPO batch size, not a speed knob.** (RETRAIN_PLAN N, colab_setup 1)
- **The 64-env sanity gate runs 200 iterations, not 30.** Why: the spin and
  creep bugs only appear around iteration 100 to 150. (TRAINING_CHANGES 9)
- **A CUDA out-of-memory was fragmentation, fixed with fixed-size scatters
  (6.21 -> 3.14 GiB); then optimise for fewer kernel launches.** (HANDOFF D1, C1)
- **On Colab: master copy in Drive, working copy on local disk; pin
  `rsl-rl-lib==3.0.1` and install tensorboard explicitly** (it is imported
  inside `learn()`, after every env is built). Plan 15 to 30 h on a T4.
  (colab_setup 2 to 4, 12)

## 5. The 08-20 simulator rewrite

- **Line-of-sight string pull in both waypoint generators.** Why: the octile
  field made every route a dog-leg; the 0.5 m lookahead landed on the
  diagonal and the bearing was up to 39.9 deg wrong in an empty room. After:
  1.1 deg (numpy), 0.00 (sim). Status: in force. (13.1)
- **W_MAX 0.6 -> 2.0 with V_MAX pinned at 0.3096 and decoupled.** Why: a
  0.52 m minimum turn radius against a 0.25 m arrival circle made the goal
  physically unenterable above 0.15 m/s, so orbiting was correct behaviour.
  The old formula derived V_MAX from W_MAX and would have cut speed 38%.
  Status: in force. (13.1)
- **`sensor_fan.py` is the ONE definition of ray directions, sensor offset
  and dead zone**, shared by sim, extractors, runtime and viewer; reward
  sector groups are derived from angles at import. Status: in force. (13.2)
- **50 rays over the front 150 deg plus 13 rear sectors.** Why: spacing buys
  resolution, not count; at 3.00 deg a 5 cm chair leg resolves from 0.96 m,
  five times the stopping chain, where the old full circle managed 0.25 m,
  inside it. Rejected: 120/32/4 and 150/40/11 (both revised on Pranav's
  instruction the same day). Status: in force. (13.2)
- **Cast rays from the SENSOR in sim and on the robot; model the 0.36 m
  near-field dead zone.** Why: both sides agreed with each other and
  disagreed with the hardware. Status: in force; 0.36 was later shown to be a
  derived worst case, not a measurement (20.25). (13.2)
- **Sync the sim grid to the robot's map-hygiene rules** (confirm at 3.0,
  one scan one vote, decay 0.80). Why: the sim confirmed obstacles
  instantly, so the policy never met the ~0.33 s appearance lag every real
  obstacle has. Status: in force. (13.2)
- **Thin obstacles are hit on 25% of scans (`THIN_HIT_PROB`), and thinness
  is recorded by the generator, never inferred from shape.** Why: measured
  live, conveyor legs were hit on 17% of scans; shape inference made a
  partition wall as hard to see as a chair leg. Status: in force. (13.4b)
- **The planner plans on its own accumulated map (`plan_occ`).** Why: the
  observation grid forgets in seconds, so planning on it routed through walls
  already seen. Status: in force. (13.5)
- **Observation 258 dims, layout derived from `sensor_fan`; the goal is in
  it (indices 10 to 12); the policy decides at 12.5 Hz.** Why: at 50 Hz three
  decisions in four saw an identical observation; without the goal the
  policy could not notice a wrong waypoint stream. Never retype 258; the
  suites assert the formula. Status: in force. (13.3)
- **Delete the dither penalty.** Why: the quadratic form was 1540x too small
  to matter and the per-flip form made dithering 37% worse; the causes were
  geometric and were fixed at the source. Status: in force; smoothness came
  back as `W_YAW_RATE` in section 9. (13.4)
- **Gate the braking teacher on observability; keep clearance all-around.**
  Why: charging for an obstacle the fan cannot see repeats the R^2 = 0.026
  failure; clearance stays all-around on purpose so sideswipes are not free.
  Status: in force. (13.4)
- **Fix the curriculum ratchet: promote at most +1 per goal episode, demote
  on any contact.** Why: demotion read a flag that was almost never true once
  contact stopped terminating. Status: superseded in part by the level
  ceiling (section 12). (13.4)
- **The expert gate: a scripted pure-pursuit driver on the task's own
  waypoints must pass levels 0 and 1 before any training run.** Why: if a
  hand-written driver cannot do the task, a network cannot, and you have a
  task bug, not an RL problem. Path ratio 0.86 to 0.94 at every level is the
  load-bearing number. Status: in force. (13.6)
- **Four bugs fixed on the way:** yaw kick scaled by speed (it freed stalled
  tanks for free), `_inflate` clipped instead of wrapping, waypoint refresh
  per env instead of fleet-wide, viewer draws real ray angles. (13.7)

## 6. The 08-20 evening changes

- **obs 6/7 carry the robot-frame heading error still to turn.** Why: they
  carried an absolute world yaw the policy had no way to read; with the robot
  rotated through 8 yaws they were byte-identical while the reward swung
  -4.89 to +4.89. A unit-circle test cannot catch a frame error; the test now
  checks the value MOVES when the robot turns. Status: in force. (14.1)
- **Arrival facing on every leg, offset 0.0 (the front faces the goal).**
  Why: Pranav's instruction; the offset is one constant
  (`ARRIVAL_FACE_OFFSET_RAD`) so a side or rear arrival is a retrain away.
  Confirmed 2026-08-22. Status: in force. (14.2, 16.11)
- **No training episode gets a pre-swept map (`COLD_START_FRAC` 1.0).** Why:
  Pranav's instruction; it is the harder half of the same distribution, and
  a pre-scanned room can still be fed in later through the raycaster.
  Status: in force; the robot still pivots at boot, which gives it a better
  map than training, the safe direction. (14.3, 14.6)
- **Delete `unknown_caution`.** Why: 0.16% of reward mass on 2.6% of steps,
  and Pranav: "I only want to train it to drive around any room and avoid
  obstacles". A behavioural choice: caution in fog will not be learned.
  Status: in force. (14.4)
- **The rotation centre is 0.0325 m ahead of the chassis centre
  (`BODY_OFFSET_X_M`), and `SENSOR_FORWARD_OFFSET_M` stays 0.0575.** Why: the
  tape (LiDAR 9 cm ahead of the box centre) and the pivot fit (5.75 cm ahead
  of the rotation centre) were both right, from different origins. The real
  rear corner sweeps 15.7% wider than modelled. Status: in force, asserted at
  import. (14.9)
- **The approach gate's bearing is measured from the SENSOR.** Why: at 0.25 m
  and 60 deg the chassis-centre bearing says "inside the fan" and the sensor
  bearing says "outside". Status: in force. (14.9)
- **`verify_fixlists.py`: every fix-list item checked against live code,
  behaviourally.** Why: a document that stops being true still reads as
  authoritative; two checks first written as text greps were wrong. Status:
  in force, 188 checks. (14.10)

## 7. Switching the robot to the v3 policy (08-21)

- **The safety forward arc is derived from ray angles at call time.** Why:
  the 32-ray index literal under the 63-entry fan watched -73.5 to -61.5 deg
  and missed dead ahead entirely, with every suite green. Status: in force.
  (15.3)
- **`run_tank.sh` points at this tree.** Why: it pointed at
  `simTankJetson101`, whose dead zone (0.15) and world-frame heading would
  have driven badly without an error. Status: in force; `verify_fixlists`
  20.19 forbids retired trees in usage lines. (15.3, 20.26)
- **The safety layer ages timestamps on the clock the source stamped them
  with.** Why: the console sim stamped odom with sim time and the watchdog
  aged it in wall time, latching forever on a slow host. (15.4)
- **Divergence needs 3 consecutive over-speed samples; the 0.30 m jump test
  still trips on one.** Why: `dt` was message ARRIVAL time, 21 to 410 ms, so
  ordinary 2 to 3 cm steps divided out at 1.3 to 2.0 m/s. 14 false trips ->
  0 on replay. Rejected: a looser limit. Status: in force. (15.8)
- **A separate GPU venv (`tank_venv_gpu`) for sim work; the robot keeps its
  CPU venv.** Why: swapping the deployment venv's torch on a drive day is not
  a change to make; and the JetPack wheel needs cuDSS exposed alone or cuBLAS
  12.9 hijacks matmul. Status: in force, wrapped in `gpu_python.sh`. (15.10)
- **Every run stores this repo's commit and diff.** Why: one checkpoint's
  provenance had to be proven by counting reward tags. Status: in force.
  (15.11)
- **Drive logs through Git LFS, scoped to `logs/*`.** Why: one log was over
  GitHub's 100 MB blob limit. Status: in force. (15.11)

## 8. The coast, the motor board and the stop (08-22)

- **FALL_TAU_S 0.2609 (coast 9.4 cm), not 0.4556 (16.4 cm).** Why: a tape
  measure refereeing the encoders and FAST-LIO showed the "skid" was
  FAST-LIO lagging while accelerating and unwinding after the stop. Pranav
  questioned it on physical grounds (tracks do not slide on carpet) and was
  right. The randomisation span 6.6 to 13.2 cm contains every measurement on
  both surfaces, so the unresolved scale-vs-skid question cannot change what
  the policy learns. Status: in force; 0.4556 is the reverted value. (16.1
  to 16.3)
- **`MotorBridge.stop()` repeats the stop and confirms it from the encoders,
  with a 1.5 s deadline.** Why: the board dropped or truncated 3 writes in 6
  and holds its last command forever; the first version's 100 ms deadline
  would have screamed CUT POWER on every clean stop. Status: in force; a
  hardware kill switch is still needed. (16.12)
- **Every speed write is read back and retried (up to 4 attempts).** Why: a
  truncated block applies byte 0, the RIGHT track, and drops the left; that
  matched "the right track always starts first". Status: in force; the
  harness still wants reseating. (16.12c)
- **On the Mac use `--device cpu`, not MPS.** Why: at 64 envs MPS is 3.4x
  slower than the CPU. (16.9)
- **Stub tensorflow out before importing torch in `train_v2.py`.** Why: a
  NumPy-1 tensorflow kills the run inside `runner.learn()`, after every env
  is built, and Colab ships tensorflow. (16.10)
- **REVERTED: waiving the reverse penalties during an escape.** Why it
  failed: `arrival` fired on 145 of 200 iterations before and 16 after; the
  reverse penalties were also what kept the policy pointed forward. Also
  rejected: asymmetric progress, which is farmable. Status: reverted. (16.13)
- **The carpet yaw gain is inside the trained range (measured 1.02 of
  nominal).** The hypothesis that it was not was killed by a bench run.
  (16.7)

## 9. The overshoot: four sim-to-real gaps (08-23)

- **Model the motor deadband as one count at 84%, randomised 0.55 to 1.00.**
  Why: a protractor plus encoders measured 1 count -> 84%, 2 and up -> 98 to
  103%. Rejected: the earlier 28% two-count model, which rested on one 4.3
  deg row whose own track-width check was 40% off. Status: in force. (17.1)
- **Model the pose arriving 40 to 400 ms late in the sim.** Why: FAST-LIO
  lag ~218 ms plus publish jitter; a heading `tau` seconds old under-reads a
  turn by `w * tau`. Status: in force. (17.2)
- **Feed the policy measured encoder velocity (`--vel-source encoder`), and
  deliver velocity 100 to 240 ms late in the sim.** Why: obs 13/14 on the
  robot were a 0.986x echo of the policy's own command; encoders differenced
  over 150 ms track the chassis at slope 0.79 to 1.01. Validated on the
  bench: encoders/tape 1.05. Status: in force. (17.3, 17.10b)
- **Add `W_YAW_RATE`, linear in |dw|, not |w|.** Why: `action_rate` was 0.14%
  of mass; |w| would price turning itself and recreate the orbiting trap.
  Weight measured: 1.8% of expert mass, 2.6x heavier for a dithering policy.
  Status: in force; model_3000 reached 2.54 flips/m, the project's best.
  (17.4, 21.2)
- **The runtime decides on wall-clock time and rescales the EMA by elapsed
  time.** Why: decisions held 160 to 450 ms instead of 80 when the loop
  stalled. Exact at 20 ms, so not a silent behaviour change. (17.5)
- **Odom watchdog 0.45 s, not 0.15.** Why: FAST-LIO published at 12.5 Hz,
  so the old threshold sat below a healthy p90 and zeroed the wheels on
  17.5% of steps in one drive. (17.6)
- **`--dry-run` reads the encoders and writes nothing.** Why: the one check
  worth doing before arming was impossible without arming. (17.10c)

## 10. Blind at close range: FAST-LIO blind (08-23 night)

- **FAST-LIO `preprocess.blind` 0.3 -> 0.10, and `run_tank.sh` refuses to arm
  above 0.15.** Why: zero returns inside 0.30 m reached `/cloud_registered`;
  an 18 cm box at 0.29 m vanished, the ray jumped from 0.35 m to 3.00 m as
  the box got CLOSER, and the map forgot it. The value lives outside this
  repo, so the launcher reads it and refuses. Status: in force. (19.0 to
  19.2)
- **`dump_near_field.py` prints raw histograms and has no verdict.** Why:
  three instrumented versions of `measure_dead_zone.py` gave confident wrong
  answers from frame errors; a histogram cannot be wrong in those ways.
  (19.3)
- **Tighten the LiDAR mount rather than recalibrate.** Why: the "drifting
  tilt" of 12.2 was a loose screw: tightening put it back within 0.22 deg of
  the stored calibration. Status: in force; threadlock still wanted. (19.5b)
- **Do not move `SELF_RADIUS` on the strength of a story.** The empty-room
  control showed zero returns inside 0.30 m: the tank does not see itself.
  (20.13)

## 11. Caged by its own map (08-24)

- **Two masks: `seen` may call a cell free (0.36 m floor), `fade` may only
  let a cell be forgotten (0.10 m floor).** Why: cells painted inside 0.36 m
  could never be cleared, so the tank built a ring of immortal phantoms and
  drove a wedge-escape against nothing. Same place, four minutes apart, the
  nearest ray read 0.70 m and then 0.15 m. Rejected: one threshold for both
  jobs (reverted 08-23, it blinded the tank). Status: in force. (20.1 to
  20.3)
- **`clear_swept`: the body claims every cell it swept since the last step,
  at the control rate.** Why: 57 of 77 phantom cells were cells the chassis
  had driven over; a body cannot pivot through a solid object. Status: in
  force. (20.20, 20.21)
- **REVERTED: fading the blind rear arc.** Why: it reinstated "stare at a
  wall, turn away, and the planner routes back through it at 4.7 s". (20.21)
- **Predict the pose forward by its lateness (`POSE_LEAD_S` + measured
  arrival age, capped at 0.5 s).** Why: the pose was ~0.26 s late. The
  constant was split into a fixed internal lag plus the measured arrival age
  once `oage` was logged; instrument first, then tune. Status: in force;
  later measured to over-lead slightly, which the sim sweep says is the safe
  direction (22.9). (20.4, 20.23)
- **obs 15/16 are synced to the APPLIED command whenever the policy is not
  what drove.** Status: in force, gate widened in section 14. (20.5)
- **`stop_distance` 0.30, re-derived from the corrected coast.** Why: the
  minimum honest threshold is 0.231 m; 0.25 left 19 mm. `RuntimeConfig`
  overwrote the safety default every step, so the default was dead code.
  (20.7b)
- **`stall_watch.py` watches the geodesic distance to the goal, gated on the
  TASK (a goal exists), not on wheel motion.** Why: the measured wedge was
  moving, turning and rarely blocked; only "getting closer through the map"
  had stopped, and a vanishing route is the stall, not an excuse. The escape
  is a timid bounded reverse because the rear is unguarded and unobserved.
  Status: in force; fired on hardware once and worked (23.3). (20.22)
- **Time every loop stage (`tms`).** Why: 17.7 could not say where stalls
  came from. (20.24)

## 12. The curriculum ceiling and model_3000 (08-24)

- **`train_v2.py --max_level N`, phase 1 at 4, phase 2 at 7.** Why: promotion
  was nearly free and demotion hard, so the fleet parked about three levels
  above its skill, at a 78% bump rate; frozen grading met the bar at level 3
  while the curriculum said 6.5. A ceiling fixes it without touching the
  rule: the fleet parks at level 4's ~22% bump rate (measured ~17%). Pranav:
  "first we perfect avoiding obstacles in a room ... after that the moving
  obstacles". Rejected: retuning the promote/demote law. Status: in force.
  (20.15, 20.16, 21.1)
- **Budget ~1500 iterations for a phase, not 5000.** Why: the 3000-iteration
  run was flat from ~1800. (21.1)
- **All three checkpoint defaults move together; read the checkpoint back
  from line 2 of the drive log.** Why: a stale checkpoint name is still a
  valid name and loads strict=True, because the superseded model has the same
  dims. (18.1, 21.8)

## 13. The low channel and the planner thread (08-24 evening)

Pranav reported model_3000 overturning even for a goal straight ahead. At a
heading error of zero, no pose-lag or yaw-gain story can act, which is what
pointed somewhere else.

- **Turn the low-obstacle channel OFF on the robot and in the sim, as a
  matched pair (`LOW_CHANNEL_ENABLED`).** Why: 50 of the 258 dims read
  "nothing low" on 97.3% of sim rays and fired on 80 to 96% of robot rays,
  including with the tank parked: the band `0 < z < 0.07` sat at the centre
  of the floor's own noise. Closed loop, goal 2 m ahead, only this channel
  changed: 15 deg of rotation silent, 169 deg with the robot's profile (2.3
  to 2.5x in a cluttered room). Measured 89.9% firing -> 0.0%. Rejected:
  re-tuning the gate (`LOW_Z_MIN_M`), because the floor fit is a lower
  envelope by design, so its bias scales with cloud density and no fixed
  height can work; and it breaks above ~0.5 deg of mount tilt. Status: in
  force; the 33 to 70 mm class is unsensed until a second, median floor
  reference exists. (22.0 to 22.10)
- **In the sim, lift solid obstacles of 0.070 m and up back into the main
  band; leave 0.033 to 0.070 m as the real trap.** Why: turning the channel
  off would otherwise have hidden solid obstacles the robot really can see,
  and the trap class is what teaches recovery. The first version lifted both
  and deleted the trap curriculum; a test caught it. Status: in force.
  (22.10 defect 3)
- **Keep the pose lead ON despite it over-leading.** Why: the robot's led
  pose is 13 to 15 ms old against a trained 40 to 400 ms, but a sim sweep is
  monotone: less lag is strictly better (10.3 deg median overshoot at 0 lag
  against 17.8 at 400 ms). The algebra says the lead breaks parity; the sweep
  wins. Status: in force. (22.9)
- **Leave `DESCENT_STEPS = 24` alone.** Why: a harness found 25 deg of
  bearing bias on 16 m grids; in the 8 m rooms the sim actually builds it is
  0.0% above 5 deg, and 128 would cost 10% of env.step. A number measured in
  a regime the system never enters is not a finding about the system.
  (22.7 item 6)
- **Split the planner: cache the geodesic field per goal on the sim's own
  2.0 s timer, descend from the robot every step.** Why: 97% of a 103.5 ms
  replan was flooding the field from the GOAL, which does not depend on where
  the robot is; the descent is 0.14 ms. The planner blocked 67 to 69% of
  autonomous time with the board latched. The cache key includes the map
  origin and shape because the map pads as it explores. Rejected: a
  background thread (the split made it unnecessary). Result: replan 115.6 ms
  -> 1.3 ms, loop 30.1 -> 51.2 Hz, 7 of 7 goals. Status: in force. (22.12,
  23.1)
- **The obstacle deadlock was cadence, not the reward; the reward was left
  unchanged.** Why: after the planner fix, the tank drove on 90% of steps
  inside 0.35 m instead of 20%, with no reward change. The attribution of the
  deadlock to the reverse-pricing asymmetry was wrong. (23.2)

## 14. The room was too big (08-27)

Pranav watched the sim drive in Isaac Sim, found it "very crisp" where the
real tank was not, and named the cause: the real room is about 2.1 m.

- **`ROOM_MIN_M` 3.0 -> 1.8, and draw a short side and a long side instead of
  two independent sides.** Why: measured, the real space is a 2.44 x 5.84 m
  corridor and no training room had ever been that narrow; obs[10] saturated
  on 9.2% of sim steps and 0.0% of real ones, and the median yaw rate was 24x
  higher on the robot. Now 29.2% of rooms are at or under the real corridor
  width. 1.8 is the floor because the tank must be able to pivot anywhere in
  it (1.70 m of floor against a 0.416 m swept circle). Status: in force.
  (25.1)
- **Put the robot's safety veto in the sim: inside 0.30 m in the derived
  forward arc, delete forward motion and keep the pivot; never veto reverse.**
  Why: the policy was being overruled on the robot and had never met the
  referee. Reverse is exempt because backing away is the one move that
  resolves the state, and disturbing reverse incentives broke the policy
  once before. Status: in force; a transfer hypothesis, not yet shown to
  change driving. (25.2)
- **Put the body eraser in the sim, as the rectangle, feeding the plan map
  through the normal votes.** Why: the robot's map forgets cells the body has
  driven over and the sim's did not; zeroing `plan_occ` directly would make
  the sim forget faster than the robot. (25.3)
- **Sync obs 15/16 on every non-policy phase, not only on safety events.**
  Why: idle, manual, arrived and no-route all send (0, 0) through a safety
  layer that reports OK, so the EMA froze mid-turn across every manual
  stretch. (25.4)
- **Room size is a logged run parameter (`--room_min`, `--room_max`).** Why:
  two checkpoints trained at different room sizes are otherwise
  indistinguishable. (25.5)
- **`play_v2_deadband.py` is a copy of `play_v2.py` with the expert gate's
  0.05 rad/s flip deadband.** Why: the two tools counted dither differently
  for months; the original is kept so every historical number stays
  reproducible with the tool that made it. (25.6)
- **Assert what a check promises (preservation), not the strongest thing
  that was true when written (equality).** Why: 25.2's check failed on the
  first real machine for three intended physical reasons. (25.7)

## 15. The console cloud and the battery (09-02 to 09-03)

- **Cloud liveness rides the STATE channel, not the cloud channel.** Why:
  `CloudMap` stopped publishing permanently at its cap, and the only flag
  saying so travelled on the cloud frames, which are exactly what stop.
  Status: in force, shown as the `cloud-live` chip. (26.1, 26.2)
- **Do NOT raise `MAX_VOXELS`.** Why: its own comment says it is a tripwire
  at four times what a room settles at; reaching it means drift smear
  upstream. Raising it would delete the signal. (26.3)
- **No retrain for the 4S pack; the voltage guards must follow the pack.**
  Why: the board closes its own speed loop, so more voltage means less duty
  for the same speed; but every guard was a 3S low guard and the motors are
  rated 12 V. Status: the pack later went back to 3S and the high guard
  follows the pack (commit 21145d7). (26.5)
- **The carving cloud map forgets what it can see is gone.** Why: a purely
  append-only map kept people and moved objects forever. Status: in force.
  (commits 2ab6c60, 65ba65f)

## 16. The colour point cloud (09-04)

- **The LiDAR owns the geometry and the camera owns only the colour.** A
  camera that is wrong about where it points must produce a wrongly coloured
  room, never an invented one. Status: in force, pinned by `verify_fixlists`
  29. (27.4)
- **An occlusion test against the camera's own depth, min-filtered over 3x3,
  and voxels on a depth edge refused.** Why: the LiDAR and camera viewpoints
  differ, so a wall behind a box projects into the box's pixels; measured,
  441 shadowed wall voxels, 0 coloured. A hole must not make a neighbour
  look occluded, and must make the patch read as an edge. (27.1)
- **Fuse on the Jetson from compressed frames, not on the Pi.** Why: the
  "frames cannot cross the link" argument (933 Mbit/s raw) was superseded by
  a measurement (74 to 188 Mbps compressed); the DGX needs the raw frames,
  and the pose lives on the Jetson. Rejected: REALSENSE_PLAN 16.1's Pi
  fusion. (27.2)
- **Colour against the RAW pose at the shutter time; drop a frame that two
  poses cannot bracket; interpolate yaw as sin/cos.** Why: the lead is a
  steering prediction and would smear colour along the direction of travel;
  a wrong colour is permanent in a running mean, a dropped frame costs 200
  ms of one wall. (27.3)
- **Record the raw wire parts verbatim for the DGX, at 2 Hz, with a size
  cap.** Why: an offline pass can then make better choices than the live
  one; a recorder that fills the SSD takes the drive log with it. (27.5)
- **The camera can attach directly to the Jetson (`--camera local`).** Why:
  one machine has one clock, so the 15 ms skew that silently dropped every
  frame cannot exist; no JPEG; 1280x720 affordable. Given up: isolation by
  wiring, now isolation by thread. The Pi keeps the Hailo detector role.
  (27.6f)
- **A frame "arriving before it was taken" is reported as clock skew, once,
  with the fix.** Why: it otherwise reads as "no pose" forever, the same
  message as a dead estimator. (27.6d, 27.6e)
- **The console prints every address it listens on, LAN first.** Why: the
  banner named the Tailscale address only, so the faster LAN address looked
  broken. (27.6g)
- **The colour confidence byte saturates at 8 looks, and a slot is only
  re-sent when its bytes change.** Why: the byte was produced as a sample
  count and consumed as a blend factor, so each voxel needed 255 looks and
  the dead slots forced a full room resend every 3.8 s. After: two resets
  while colouring, then none for 111 s. (27.6h)
- **`DEAD_COMPACT_MIN` 250 000: compact on an absolute floor, not only a
  fraction.** Why: carve churn of ~1600 voxels/s is normal sampling, not
  drift (frozen ray directions take it to exactly zero); compaction every 8
  s was the reset. The voxel COUNT, not the carve rate, is the drift signal.
  Left on the table for Pranav: widening the carve margin, which cuts churn
  2.6x at no measured cost but risks lingering ghosts. (27.6i)
- **`--help` must render; percent signs in help strings are code.** (27.6b)
- **No `zmq.TCP_NODELAY` (it does not exist; libzmq sets it itself), and a
  skipped socket test says it was skipped.** (27.6c)

## 17. Camera, gimbal, missions and rooms (09-01 to 09-28)

The sources for this section are mostly outside CLAUDE.md: REALSENSE_PLAN,
pi5-jetson-link-plan, CLOUD_REFRESH, HANDOFF_COLOUR, HANDOFF_ROOMS,
HANDOFF_NEARFIELD, HANDOFF_GIMBAL, GIMBAL_TRAINING_REVIEW, OFFICE_PLAN, the
console docs, and the commit messages (hashes given).

### 17.1 Which machine does what

- **No camera or vision work on the 50 Hz control thread; vision reaches the
  AMR only through the same `goto` command queue the browser uses.** Why: the
  inline planner had just been measured blocking 67% of driving (21.4); a
  vision crash should stop a mission, never the AMR. Status: in force.
  (REALSENSE_PLAN 0, 1)
- **The DGX does offline work only: reconstruction, detector training, sim
  training. The live cloud map stays on the Jetson.** Why: the cloud fold is
  2 to 3% of one core; offloading it would cost 2.4 MB/s and make the console
  depend on the DGX. Everything with a latency or safety role stays on the
  Jetson. Status: in force, confirmed by Pranav. (REALSENSE_PLAN 12, 18.2)
- **Camera topology: D455 on the Pi (09-03), then attached directly to the
  Jetson (09-04); the gimbal stays on the Pi's UART.** See 16 for why.
  (50a2eb8, b56a2d2)

### 17.2 The Pi to Jetson link

- **Send compressed depth plus colour and rebuild the cloud on the receiver;
  never send a point cloud.** Why: XYZRGB at 720p30 is 3.54 Gbps; compressed
  measured 188 Mbps (720p30) and 74 Mbps (848x480). (pi5-jetson-link-plan 3)
- **Colour JPEG q85, depth lossless zstd.** Why: lossy depth wrecks geometry;
  the Pi 5 has no hardware H.264 encoder. Local recordings use q95. (link
  plan 3, HANDOFF_COLOUR 4.3)
- **ZeroMQ PUB/SUB with a four-part frame, freshest frame only.** Why: no
  official ROS 2 Humble on the Pi's OS; only the newest frame matters.
  Rejected: ROS 2 end to end, ROS in Docker. Proven with `--fake`, 20 frames,
  0 malformed. (link plan 4, 6)
- **Machines must agree to about 4 ms, by chrony, and it must be measured.**
  Why: at W_MAX a colour sample leaves its 4 cm voxel after 4.0 ms at 5 m.
  Measured skew 15 ms, fixed by chrony. (REALSENSE_PLAN 16.2, 390ca13)
- **Detection on the Pi's Hailo-8 (87.5 fps) as wire part 3.** Status:
  proposed, not wired; part 3 is an empty list. Unresolved conflict:
  REALSENSE_PLAN 16.3 argues for the IMX500 on-sensor detector instead.

### 17.3 The carving cloud map

- **Retire a voxel only when a return in its OWN angular bin came back
  nearer than it ("carve by contradiction"), never on silence.** Why: fading
  on silence deletes everything behind every wall, which is the reverted
  blind-arc fade of 20.21 again. Rejected: REALSENSE_PLAN 16.5's decided
  "the cloud fades" (time decay). First bench: voxels plateau at 39,760 with
  34,349 carved and 0 dropped. (CLOUD_REFRESH 2, 3; 2ab6c60)
- **Line of sight at the voxels through a 0.5 deg per-scan depth image built
  from every return; empty bins never carve.** Why: O(voxels) rather than ray
  marching, and a minimum can only under-carve. (CLOUD_REFRESH 3.1)
- **Gradual retirement (decay 0.80, floor 0.20) and probation (5 hits,
  ratio 0.10).** Why: a chair leg seen 17% of scans troughs at 0.444 and
  survives, a ghost goes in 1.5 s, and a person walking at 1.2 m/s is not
  promoted to furniture. (CLOUD_REFRESH 3.4, 3.5)
- **Stable slots, a paged dead list, compaction bumps the epoch.** Why: an
  append count cannot express a deletion. (CLOUD_REFRESH 4)
- **Move `scans_dropped` under the mail lock.** Why: `submit()` was waiting
  on the fold, p95 214 ms on the control thread; now 0.094 ms. Found only on
  the Jetson. (787be89)
- **Accept the carving fold cost; the lever is `--cloud-voxel`.** Status: the
  0.06 m run has not been taken. (CLOUD_REFRESH 6)

### 17.4 Room reconstruction, splats and the DGX room service

- **The photoreal room is built OFFLINE from recorded frames (splats or a
  textured mesh); the live coloured voxels stay the robot's instrument.** Why:
  Pranav: "i just see colors on the dots"; a 4 cm grid can never look like a
  photograph. (HANDOFF_COLOUR 0)
- **Record the full 6-DOF pose alongside the 3-DOF path.** Why: the same
  frames placed with 3-DOF poses smear walls from 0.54 to 46.65 mm rms, and
  lost pose data cannot be recovered. (f4581b9)
- **Two independent pose chains (`session_to_colmap`, `session_to_mesh`),
  each pinned to `colour_fusion.camera_to_odom`, not merged.** Why: cross-
  checking them found a 5.4 mm lever-arm bug a self-consistent test could not
  see. (HANDOFF_COLOUR 4.1)
- **Own TSDF plus surface nets at 2 cm.** Why: Open3D has no aarch64 Linux
  wheel; 1 cm is worse than 2 cm under this noise. (f4581b9)
- **Uncoloured init points go in grey, never dropped.** Why: grey 0.36 dB
  behind true colour at 30k iterations, dropping 1.1 dB behind. (20c58da)
- **The reconstruction is limited by per-frame inconsistency, not coverage.**
  Why: 4x training plus 2x gaussians bought +0.10 dB; two offline fixes (pose
  at shutter plus FAST-LIO lag, lens undistortion) bought +1.12 dB.
  Exonerated: exposure, tape extrinsics, roll. Undistort the images and
  declare PINHOLE, because trainers ignore distortion coefficients. Do not
  pick the sharpest frames: that was 1.05 dB worse than random. (HANDOFF_ROOMS
  0.1, 2, 3; 38c2849, 2813214)
- **Capture protocol: latch exposure on the brightest wall, walk 5 to 10
  cm/s, never turn while moving, two loops at different standoffs.** Status:
  proposed; no second capture recorded. (HANDOFF_ROOMS 3)
- **Splat viewer: WebGL2 only, a toggle chip, file picker first, the service
  worker never caches `.ply`, one camera derivation, clamp the off-axis ratio
  before the Jacobian.** Why: the clamp took screen sigma p99 from 6,938 to
  431 px. Fit uses the splat's 2nd to 98th percentile bounds and the capture
  path stored in the PLY header. (SPLAT_VIEWER; 2f52a3f, 03682fd, 1890353)
- **`roomstore` renders on the DGX GPU and ships JPEGs; a directory per room,
  no database; binds localhost by default; read-only routes.** Why: a phone
  never downloads 528k gaussians; an index goes stale. Running at
  `100.84.99.64:8777`. (8265a35, HANDOFF_ROOMS 1)
- **`capture_study/` commits only scripts, the results table and two PNGs.**
  Why: the rest is 28 MB of regenerable intermediates against the LFS quota.
  (38c2849)

### 17.5 Drift watch

- **Cross-check FAST-LIO against camera visual odometry over short windows,
  accumulating residuals, alarming on translation only.** Why: noise grows
  with sqrt(N) and drift with N; pose lag makes rotation error up to 18 deg.
  ORB, not optical flow (LK failed on 8 to 20% of pairs). Verified on replay:
  honest 0 of 270 windows, real 09-03 drift caught 5.3 s after onset.
  Status: built and tested, NOT wired into the node; phone push described, not
  built. (HANDOFF_ROOMS 4, driftwatch/INTEGRATION.md)

### 17.6 The gimbal hardware

- **One definition (`gimbal.py`, numpy) of limits, kinematics, sweep and
  action mapping, imported by both sim and robot.** Why: the same drift rule
  as `sensor_fan`. The driver confirms by "is the error closing", not "has it
  arrived". (HANDOFF_GIMBAL 1)
- **The gimbal is `/dev/ttyAMA0` on the Pi; the Waveshare app is stopped and
  its reboot job commented out.** Why: it held the port exclusively.
  (HANDOFF_NEARFIELD 1)
- **Measured calibration replaces placeholders:** pan sign -1 (operator
  refereed), pan 279.6 deg/s, feedback 17.97 Hz, latency 0.120 to 0.180 s,
  backlash 0.98 deg. Tilt limit 25 -> 30 deg down: the firmware, the board,
  the vendor UI and the operator agree, and the earlier bench "found no stop"
  because our own 25 cut it. (277d4e2, b56a2d2)
- **Model gimbal command and observation latency in the sim, asserted LATE;
  command lag widened for the network path (3 to 11 steps).** Why: 17.2 and
  17.3 again; the Jetson-to-Pi round trip measured p95 41 ms. (277d4e2,
  b56a2d2)
- **The scripted sweep dwells 3x longer on the flanks than astern, and
  switches to a full scan when threading clutter.** Why: the flank silhouette
  is about half the rear's shadow. Pranav's sweep idea won over "point
  backwards during an escape". (REALSENSE_PLAN 18.4, 2813214)
- **`--no-sweep` holds the last measured angle; `aimed` is logged.** Why: the
  sweep ran whenever the aim was stale, so a learned aim could not be tested.
  (6833f58)
- **`gimbal_point.py` commands a known angle, approaches from one side,
  waits for the read-back, and keeps the Pi's 2.0 s deadman fed.** Why:
  backlash is 1.7 cm at 1 m; the network version first let the gimbal park
  mid-measurement. (7524268, CLAUDE.md 28.1)

### 17.7 The camera in the driving observation

- **The camera refills the 63 dead low-channel dims rather than adding a new
  contract.** Why: shapes and wire formats stay unchanged. Status: the sim
  side is built; on the robot `CameraLowChannel` has no production caller, so
  those dims read "nothing" on 74,170 of 74,170 steps of a live drive.
  (REALSENSE_PLAN 13.0, CLAUDE.md 28.3)
- **Camera floor reference: per-patch MEDIAN, then RANSAC.** Why: the LiDAR
  low channel died on a lower-envelope bias; the median version fires on 0.0%
  of bearings in an empty room across 8 seeds and 7 tilts. (HANDOFF_GIMBAL
  2.3)
- **The policy gets 4 actions always and 263 inputs when the gimbal is on;
  "off" is byte-identical 258.** Why: avoid input-surgery warm starts; one
  width lets phase B resume phase A. The plan (scripted phase A, then
  learned phase B) was NOT followed: `model_3400` trained learned from
  scratch. The review calls the "provably unfarmable" `W_LOOK` claim too
  strong. (HANDOFF_GIMBAL 1, 5; GIMBAL_TRAINING_REVIEW)
- **Grading tools read the contract recorded in the checkpoint, not a flag.**
  Why: scripted and learned are both 263x4, so width alone can only guess.
  (51271de)
- **Every tool loads the measured gimbal calibration.** Why: training and
  grading ran a 180 deg/s placeholder against a measured 279.55. (b56a2d2)
- **Close the aim loop both ways (`set_aim` and `_feed_gimbal_obs`).** Why:
  nothing pushed the measured gimbal state, so its 5 dims sat at zero and a
  frozen integration reached 22.4 deg instead of 180. (c04f0b9)
- **Deploy `model_3400` (09-09).** Why: at level 3, touching fell 14.1% ->
  7.8% (first under the 10% bar since model_1999) and goals:contacts rose
  15.1 -> 26.2. Dither rose 1.59 -> 1.90 flips/m, recorded as undiagnosed.
  Status: deployed; on the robot the learned aim is a staircase (CLAUDE.md
  28.4) and the camera dims are dead (28.3). (c04f0b9)
- **The camera planner may only CLEAR planner cells, never mark them.** Why:
  a phantom gap opens in 2.6 s while a real wall stays shut over 39 folds.
  Status: built, not wired; too slow at stride 2 on the Jetson (28.8).
- **GIMBAL_TRAINING_REVIEW's recommendations (wire camera-to-navigation
  first, separate a view controller from a servo controller, a deterministic
  attention baseline before learning).** Status: proposed, none done.
  (2a86fda)

### 17.8 Camera near field, height and extrinsics

- **Camera minimum range 0.52 -> 0.35 m, in three files together.** Why:
  backing the bumper into a wall measured nothing below 0.330 m and usable
  frames from 0.35; the spec was out by 37%. Rejected: fixing on an
  uncontrolled 0.469 m hint. (28056f7, HANDOFF_NEARFIELD)
- **Randomise camera height 0.356 to 0.570 m.** Why: raising the lens later
  should not cost a retrain. Camera FOV randomisation re-centred on the
  measured 88.97 deg, because the old range excluded the real camera.
  (47237ef, 277d4e2)
- **Raise the camera to about 0.52 m.** Status: proposed, not done; the
  "no blind disc" reason was withdrawn once the disc measured zero already.
  (REALSENSE_PLAN 18.3)
- **Solve camera-LiDAR extrinsics against a target at five or six pan/tilt
  pairs; leave the IMU out.** Why: gravity says nothing about yaw. Status:
  proposed; no tool exists; extrinsics are still tape. (REALSENSE_PLAN 2.1)
- **`measure_near_field.py` asks which face is at the wall and reports wall
  or FLOOR per row, with no verdict.** Why: the old beam column was 25% long.
  (CLAUDE.md 27.6)

### 17.9 Sim parity fixes found on the way

- **The sim body eraser indexed the grid transposed; fixed.** Why: it erased
  the mirror image of the footprint for every run since 08-24; level 4
  success 71.6% -> 85.9%, timeouts 14.9% -> 0.0%. (HANDOFF_GIMBAL 2.1)
- **The sim eraser uses the bare body length (0.270 m), like the robot.**
  (6f45aa8)
- **Sensing lid `BAND_Z_MAX` 0.35 -> 0.48 m; no retrain.** Why: the AMR tapes
  at 17 in (0.4318 m), so 0.35 dropped 8 cm of real hazards. (6f45aa8)
- **Mass measured 3.0 kg; the coast randomisation derived from the mass
  range.** Supersedes a 3.6 kg estimate. (b56a2d2)
- **Deploy `model_4000` (09-02), the first policy trained on the section-14
  world.** Superseded by `model_3400`. (5e9992d)

### 17.10 Boxes and the box mission

- **10 cm QR codes.** Why: the first table used a D435 focal length, 1.62x
  optimistic; with the D455 a 5 cm code decodes only to 0.76 m against a 0.60
  to 0.70 m standoff. (REALSENSE_PLAN 10.3)
- **The goal is a STANDOFF in front of the box, not the box.** Why: routing
  into the box reproduces the inside-0.35 m deadlock. Goals stay 2-D; the
  gimbal tilt supplies height; box search uses the 3-D cloud. (REALSENSE_PLAN
  2.4, 11.1)
- **Fit the box with the closeness criterion, not minimum area.** Why:
  min-area was 31 to 90 deg wrong in yaw; closeness 0 to 2. (cb8c916)
- **Plan the face tour with named rejection reasons and one route build for
  all faces.** Status: built (62 checks), never given a real detection.
- **Train the box detector on 27 merged datasets with provenance, resolving
  class lists by name, truncating long filenames with a digest.** Why: an
  override emptied every dataset; a 262-byte filename silently dropped 37% of
  the data an hour in. (d46b0f5, c613279, f4e61bf)
- **The box mission is a pure state machine that issues goals; not wired.**

### 17.11 Gestures

- **Gestures are goal sources only (FOLLOW, SCAN_AND_STORE, POINT_TO_GO,
  STOP); gesture modules may not import torch, the sim or the runtime.** Why:
  no retrain needed. Pointing range capped at 2.19 m, and a pointed goal is
  never nudged (a nudge becomes a named refusal), because elevation error
  grows with range squared. Status: built, not driven. (HANDOFF_GIMBAL 2.4)
- **Anyone can stop the AMR; only an enrolled person can send it anywhere.**
  Why: a false stop costs a stopped AMR, a false go costs a moving one. Faces are
  an intent filter, not security. Status: built, no real person yet. (CLAUDE 45)
- **All vision runs on the Pi; the Jetson gets no camera and no vision work.**
  Why: the loop stalls of CLAUDE 38 and 39. It receives the same `cancel` the
  console's button sends. (CLAUDE 45)
- **Faces use YuNet and SFace on the CPU through OpenCV, not the Hailo.** Why: no
  per-chip compile, and the identity layer only knows the `FaceEngine` interface,
  so Hailo can replace it later. Stranger embeddings are never kept. (CLAUDE 45)
- **No camera guards the rear.** Why: Pranav declined it 2026-11-04 because a
  depth camera cannot read close range. Reverses REALSENSE_PLAN 13.1's "build
  this first". (CLAUDE 45)
- **Locking on is a sign: a hand flat on the chest, the other arm down.** The
  same sign again lets go. Why: it is the only pose with a wrist INBOARD of its
  shoulder, so it cannot overlap the four existing signs (swept, 14,400 arm
  pairs), and it reads as "this is me". While locked only that person's signs
  count, STOP still from anyone. Status: built, no real person. (CLAUDE 46)
- **A lost lock is re-found by face, never by place.** Why: whoever steps into
  the spot would otherwise get the camera and the command gate. Strangers'
  faces outvoting the locked track make the lock let go of that body. (CLAUDE 46)
- **The gimbal cancels the AMR's own turn from the console's yaw stream, at
  20 Hz.** Why: frames arrive at 5 Hz, 0.2 s late. In simulation an 86 deg
  pivot held 2.6 deg mid-turn with the yaw fed forward against 48 deg without.
  Status: built, no real gimbal or AMR. (CLAUDE 46)
- **The face model is in memory only while somebody needs recognising.** Why:
  90 MB held, 85 MB given back on release, a quarter second to reload. A known
  person's identity rides on their tracked body instead, re-checked when two
  people cross, when a stranger comes closer, and every 60 s. (CLAUDE 46.5b)
- **Enrolment is guided like a phone's: twelve sides, each once, slowly.** Why:
  the old fixed-interval sampling took the same view again whenever the head
  paused. (CLAUDE 46.5b)
- **MIN_FACE_PX 32 -> 20, with small crops enlarged and far templates stored.**
  Why: measured on LFW and confirmed on the shipped code, 20 px now matches
  what 32 px was, about 4.8 m on the D455 where it was 3.0. (CLAUDE 46.5b)
- **No voice commands.** Built 2026-11-06 (Whisper small.en on the RTX
  laptop, a wake word, commands to the console) and removed the same day on
  Pranav's instruction. Nothing of it remains in the tree. One finding worth
  keeping if it is ever revisited: Whisper PRIMED with the command phrases said
  them on noise, and once acted on a click burst. (CLAUDE 46)

### 17.12 The console and control API (designed 08-12, built 08-18)

- **The control loop owns no interface: commands in, snapshots out; nothing
  operational in argv; a log line is a state snapshot.** (CONTROL_API)
- **Modes ESTOP > MANUAL > AUTO/EXPLORE > IDLE; ESTOP latches; the safety
  layer sits under every mode, manual included; manual drives through the
  same (v, w) path as the policy.** (CONTROL_API, WEB_CONSOLE 4)
- **One responsive web page served by the Jetson, not native apps.** (WEB_CONSOLE 1)
- **The speed slider is time dilation; the wheel ceiling is separate and
  capped at 8.18.** Why: a wheel cap collapsed steering to 1%. (WEB_CONSOLE 5)
- **The drawn route is string-pulled too.** Why: it sat 35 deg off the
  waypoints the AMR actually followed. (2ab6c60)

### 17.13 Office scale (all proposed, nothing built)

- **Do not grow the training rooms.** Why: from more than 3 m inside a 2.44 m
  corridor the fan is bit-identical whether the building is 6 m or 40 m; a
  16 m world halves throughput. The work is in the planner (resolution,
  off-thread build) and localisation (offline loop-closing survey, then a
  low-rate map correction kept out of the safety layer's pose check).
  (OFFICE_PLAN 0, 3, 5)

### 17.14 Battery guards

- **Derive every voltage threshold from one constant, `BATTERY_CELLS`; the
  high guard warns rather than refuses.** Why: 3S low guards read 2.5 to 2.9
  V per cell on 4S, deep over-discharge. Back to 3S on 09-09 with the high
  guard derived. The 09-03 edit broke four bench scripts (fixed in section
  19). (65ba65f, 21145d7)

### 17.15 Training gates and Colab

- **Every Colab command names `--gimbal` explicitly.** Why: the default
  `off` silently trains a 258x2 world. (6f45aa8)
- **The notebook gates on the suites' exit codes, not a hand-typed list.**
  Why: the list named 13 of 35 suites. (ac9ca68)
- **A check that cannot run on a fresh clone is a SKIP, counted and printed,
  not a failure.** (abfb29f)
- **No GPU training on the Mac** (the task allocates float64, which MPS
  cannot). (ac9ca68)

## 18. Digital twins, the theme and the doors (09-29 to 10-06)

- **A DRAWN warehouse that fills in live, not a captured mesh or splat.**
  Why: Pranav, rejecting a captured twin: "I want something that will look
  like its made from software", with a Sewio-style isometric cutaway as the
  reference; and "it does not have to depict a real thing". The only live
  input is "code X was read". Status: in force. (CLAUDE.md 29.1)
- **One code, one slot: a read fills, verifies or rescans; an unknown code is
  shown as rejected, never dropped.** Why: Pranav: "each qr code should
  associate with a given space on the racks". (29.1)
- **The twin server is a separate process on a separate port (:8090) with no
  route to the robot's command queue.** Why: a page for managers must not be
  able to drive the AMR, by construction rather than by care. Status:
  **superseded 2026-10-13 by section 23**: on Pranav's request the room twin
  can send `goto` and `cancel`, and nothing else; `--view-only` restores this.
  (29.1)
- **`cv2.QRCodeDetectorAruco`, not `QRCodeDetector`.** Why: measured on the
  Orin, the classic detector missed a 60 px code and cost 64.7 ms on an empty
  frame; Aruco read it and costs 11.6 ms empty. The tap runs on its own
  thread at 3 Hz. (29.3)
- **The AMR drawn in the twin is a stand-in that drives to the slot just
  read.** Why: the warehouse is fictional, so there is no real pose to show;
  relocalisation in a site frame is the open item (OFFICE_PLAN 5). (29.1,
  29.6)
- **One palette for every page (`web/theme/`), with the console's own token
  names, bundled fonts, and night following the device with a remembered
  override.** Why: Pranav chose "Clean suite" by day and "Night shift" by
  night over two rounds of mockups; tokens with the console's names meant
  `style.css` kept its rules. Fonts are bundled because the robot's network
  may have no internet. The choice crosses origins (:8080 and :8090) as a
  URL parameter because browser storage is per origin. Hard constraint from
  Pranav: everything on the AMR map stays the same; only the palette and the
  naming change. User-facing copy says AMR, never tank. (30)
- **The map canvas colours come from theme tokens, with the pre-theme
  colours as the fallback.** Why: the cell colours were a literal table; the
  fallback keeps a page without the theme drawing exactly as before. (30.1)
- **Weld inspection twin: each weld has a seeded demo condition, and a
  scanner that grades welds can POST its own grade, which wins.** Why: the
  AMR only reads the tag today; the card says which source graded it, and
  the layout API never sends the hidden condition. (31.1)
- **One server serves all twins and routes `/api/scan` by catalogue.** Why:
  the robot keeps posting only `{"code"}`; a code in two catalogues refuses
  to start. (31.2)
- **One twin tab with a chooser, remembered and carried in links.** Why:
  Pranav: "i dont want to see both the wharehouse and the weld digital twin".
  (31.3)
- **`twin_kit.js` holds everything twins share; each twin keeps only what is
  on its floor.** Verified by a same-page pixel control: the move changed 16%
  of pixels, and two renders of the same page also differ by 16%. (31.4)
- **The room twin is drawn from 13 photos and sized from objects of known
  size; its job is weld inspection in four taped zones.** Why: Pranav had
  photos and no measurements; then asked for four zones in the middle of the
  room. Expect 10 to 30 cm error until two tape measurements are taken. The
  photos are private and never committed. (32)
- **The doors page at `/` shows real data behind each door:** the AMR's live
  ray fan from the console, and the chosen twin's real layout. Ray directions
  come from `sensor_fan` via the server, never a second copy of the angles.
  "Open my last view" only redirects to the AMR map once the console has
  answered, so an offline robot cannot trap the doors. (33.2)
- **`run_tank.sh` starts the twin server too, reuses one already on :8090,
  and never lets it stop the AMR.** Why: Pranav: "It should launch everything
  in the frontend and backend as well." (34)
- **`trap 'cleanup; exit 130' INT TERM`.** Why: Ctrl-C during startup ran the
  cleanup and then carried on waiting for up to 180 s. (34)
- **Weld work stays on the `weld-inspection` branch (`/mnt/ssd/Megatron-weld`);
  main keeps what it has.** Why: Pranav's instruction; the YOLOE weld defect
  detector was put on main by request (commit 419d679). (memory, commit log)

## 19. Backup, cleanup and the flowchart (10-13)

Pranav: *"i need a decision.md of why you made the changes you did ... Make a
flow chart that shows which connects to what and how each file is connected
... and also from now keep track of it. clean this repo from top to bottom
and remove any unnecessary files but first make a backup of everything to
the dgx once."*

### 19.1 The backup

- **Back up everything to the DGX before touching anything, and prove the
  copy with a checksum pass.** What went: the whole repo including `.git`
  (with its LFS objects), ignored files (`sessions/`, `maps/`, `twin_data/`,
  caches) and the untracked 10-07 drive logs; the `Megatron-weld` worktree,
  which has uncommitted work on its branch; and both copies of FAST-LIO's
  `unilidar_l2.yaml`, which live outside version control and carry the
  `blind` setting (decision 10). Where: `dgx@100.84.99.64:
  /home/dgx/backups/megatron_2026-10-13/`. Why the checksum pass: a copy
  that has not been compared is a hope; `rsync -c --dry-run` re-reads both
  sides and lists any file that differs. Rejected: a tarball (one corrupt
  byte loses the archive, and it cannot be compared file by file); copying
  only the repo (the out-of-repo config is exactly the kind of thing that
  gets lost).

### 19.2 What counted as "unnecessary"

The rule used: a file goes only if it is **junk, a duplicate, or dead code
that cannot run on any machine any more**, AND nothing still in the repo
needs it. Evidence and records stay, even when old: drive logs, measurement
JSONs, training event files, the final checkpoint of every run, and every
document that CLAUDE.md or a code comment cites by name. Everything removed
is in git history and in the DGX backup.

- **Removed: six zero-byte files at the root** (`0.15s`, `blocked_`,
  `capped_`, `Error_`, `ok_`, `watchdog_odom_`). Why: empty since 08-19,
  referenced by nothing; the names are safety-state words, so they look like
  an accidental shell redirect.
- **Removed: `backup_2026-08-20_pre_retrain_changes/` (30 files).** Why: a
  hand copy of the tree from before the 08-20 changes; git history holds that
  exact state, and its `sim/` copy shadowed the real one in searches.
- **Removed: the v1 stack that can never run again**: `control_node.py`,
  `tank_runtime.py`, `tests/test_runtime.py`, `tests/test_integration.py`,
  `tests/test_ray_extractor.py`. Why: the three tests need `C:/tank_rl` and
  Isaac-era checkpoints on a Windows machine that the 08-12 decision
  retired; they were the "3 skipped" in every test run. The two modules were
  only imported by those tests. `ray_extractor.py` (v1) STAYS: sixteen live
  modules import its grid and constants. `control_node_v2.py` and
  `tank_runtime_v2.py` STAY: the v3 node imports from both.
- **Removed: `motor_calibrate.py` and `tests/test_calibrate.py`.** Why: the
  script's own header says "DO NOT USE ON THIS ROBOT"; it assumes four wheels
  and open-loop PWM, neither true here; HANDOFF.md already called the pair
  dead, the test "passes while validating it". `calibrate_2motor.py`
  replaced it. The two error messages in `motor_bridge.py` that told the
  operator to run it now name `calibrate_2motor.py` steps 3 and 4.
- **Removed: the two root icons `icon-192.png` and `icon-512.png`.** Why:
  older copies; the console uses the ones in `web/`, and the root copies
  differ from them.
- **Removed: intermediate checkpoints, keeping the final model of each run**
  (`model_1999`, `model_1300`, `model_1999`, `model_3000`, `model_4000`,
  `model_3400`) plus every event file and `git/` provenance folder. Why:
  nothing in the code, the notebooks or the docs loads an intermediate; they
  are recoverable from git history (`git checkout <commit> -- <path>`).
- **Removed: regenerable output**: every `__pycache__/`, the three empty
  camera sessions (no frames recorded), the two empty twin logs, and
  `logs/tank_v2/` (the 08-22 sanity run on a coast value that was later
  reverted; ignored by git).
- **Kept on purpose:** all drive, LiDAR and FAST-LIO logs (unreproducible
  without the robot, and the analysis tools replay them); the one real camera
  session (the input to the room reconstruction); every measurement JSON;
  `view_v2.py` (Pranav watches the policy in Isaac Sim with it); the bench
  diagnostics `pinprobe.py`, `wiretest.py`, `i2c_continuity.py` (still the
  tools for the open I2C harness item); `measure_dead_zone.py` (superseded
  in method by `dump_near_field.py` but still the writer of
  `tank_dead_zone.json`); every document (the README's table now says how
  far to trust each one).
- **Not reorganised into folders.** Why: the top-level scripts import each
  other as siblings, CLAUDE.md commands run them by bare name, and
  `verify_fixlists.py` reads top-level docstrings. Moving them would break
  copy-paste commands for a tidier listing. The flowchart groups them
  instead.

### 19.3 Found while cleaning, and fixed

- **Four bench scripts could not run at all since 2026-09-03:**
  `calibrate_2motor.py`, `measure_coast_3way.py`, `motor_spin_test.py`,
  `motor_symmetry_test.py`. Why: the battery-guard edit (commit 2ab6c60)
  inserted `from motor_bridge import battery_state` INSIDE another import's
  parentheses. Nothing caught it because no test imports those scripts and
  `verify_fixlists` 20.19 skips any file that fails to parse. Fixed by moving
  the line out. The flowchart test now fails on any `.py` that does not
  parse, so this cannot recur silently.
- **The README described the retired v1 stack** and told people to run
  `motor_calibrate.py` and `control_node.py`. Rewritten as a current front
  page with a status line for every document.

### 19.4 The flowchart, and how it stays current

- **Two halves: hand-written for what code cannot say (machines, processes,
  ports, the control loop, the training path), generated for what it can
  (every import, page asset, launched script and data-file reference).** Why:
  a hand-drawn import graph of 238 files is stale the day after it is drawn;
  a generated one cannot explain why the planner field is cached.
- **The generator (`tools/flowchart.py`) reads the code: Python imports with
  `ast`, JS imports, HTML `<script>`/`<link>`, the scripts a shell script or
  notebook launches, and which code names each data file.** Standard library
  only, so it runs on the Jetson, the Mac and the DGX.
- **Every file must belong to a named subsystem, and an unassigned file fails
  the check.** Why: that is the moment someone has to decide where a new file
  sits, and the chart is only worth having if that decision is made every
  time.
- **Kept current two ways:** `tests/test_flowchart.py` in `run_all_tests.py`
  (a stale chart, an unparseable file, an unassigned file, or prose naming a
  missing file all fail it; it also proves the checker can fail), and a
  standing rule for future Claude sessions to regenerate the chart and update
  its hand-written half and `decision.md` with each change. A Claude Code hook
  that regenerates the chart automatically at the end of each turn was
  considered; setting it up was refused as Claude changing its own
  configuration, so it is left for Pranav to add if wanted (the snippet is in
  CLAUDE.md 35).
- **Mermaid, in Markdown.** Why: GitHub renders it, VS Code renders it with
  the Markdown Preview Mermaid Support extension, and it diffs as text.
  Rejected: an image (cannot be regenerated or diffed) and a separate HTML
  page as the source of truth (a second copy to keep in step).

## 20. The weld captures folder lives in the project, ignored (10-13)

- **`weld_captures/` is a real folder in this tree, listed in `.gitignore`,
  and `/mnt/ssd/weld_captures` is a symlink to it.** Why: Pranav, "let the
  capture folder be here but make sure to include that into gitignore", so
  the laps show in the project he has open; 917 MB at the move, about 120 MB
  more per lap (24 raw 5 MB frames), which has no place in git history
  against the LFS quota recorded in CLAUDE.md 26.4. The ignore line went in
  BEFORE the move, so git never listed the folder as untracked. Rejected:
  rewriting every weld tool's capture path to the new place (the link gives
  the same result, and every path already written into old laps' meta files
  and `weld_aim.json` keeps resolving). Status: done; `tests/test_flowchart.py`
  passes and the chart is unchanged, since git does not list ignored files.
  Source: the weld-inspection branch's WELD_INSPECTION.md 8.28.


## 21. The room twin re-laid from new photos (10-13)

- **The room twin's furniture follows the seven 2026-10-13 photos, and the
  three tables are drawn bare.** Why: Pranav, "Make sure to not include the
  dirty things on the tables keep it clear for the 3 tables ... desks ...
  can have a mouse keyboard and monitor ... the conveyor belt where it is
  but don't add anything else on them." The room had changed since the
  first photos: the arm stands on a white table with a conveyor in front of
  it, and the TV and whiteboard tables are grey-topped. Rejected: keeping the
  real clutter (the AMR, cartons, laptop, camera rig, tripod), by his
  instruction. Status: in force. (CLAUDE.md 35)
- **The arm is drawn white with grey joint bands, not UR silver and blue.**
  Why: "keep the robot arm on the table how it is", and the arm in the
  photos is white with grey bands; same pose and size as before. Its teach
  pendant, paper and box were dropped as table clutter. Status: in force. (35)
- **Zone 2 moved 0.40 m south (z0 1.45 -> 1.85, welds z 2.00 -> 2.15, scan
  points z 1.18 -> 1.55) rather than moving the conveyor.** Why: the conveyor
  sits where the photos put it (z 0.76-1.22), and zone 2's old scan points
  at z 1.18 fell inside it. At z 1.55 they clear the belt by 0.33 m and the
  zone by 0.30 m against the 0.25 m rule, and the page's route grid finds
  every leg. Rejected: shifting all four zones south (zone 4's scan points
  would end 0.18 m from the south desks) and flipping zone 2 to face south
  (its scan points would land on zone 3's). Status: in force. (35)
- **Item and furniture code with no caller was deleted with the clutter.**
  Why: no layout names the spray, router, notebook, bottle, headphones,
  cabinet-top case, bag, pens, box or pc any more, nor the extrusion robot
  table; dead drawing code is a second description of the room that can
  drift. Status: in force. (35)
- **`desk-A2` was renamed `table-W`.** Why: it is now a bare table, and an id
  that says "desk" would mislead whoever reads the layout next. The test that
  named it was updated. Status: in force. (35)
- **Chairs stand only at the three wood desks; the chair at `table-W` is
  gone.** Why: Pranav, from a screenshot of the room twin, "remove the chair
  on the white table and only keep the chairs on teh brown tables." It
  matches the bare-table rule above: `table-W` is a table, not a desk.
  Rejected: nothing else. Consequence: the layout digest is the file's
  hash, so the saved room state resets once more. Status: in force.
  (CLAUDE.md 35, follow-up)
- **The room's dock is the AMR's measured start: x 4.53, z 2.20, read as
  the AMR's centre.** Why: Pranav, "the AMR starts 220 cm from the tv wall
  and 67cm from the door wall"; TV wall is z 0, door wall x 5.2, and `dock`
  is the point the twin draws the AMR's centre at. Rejected: reading it as
  the nearest edge (would put the centre ~0.15 m further in); not measured
  either way, so flagged. Heading kept at 180, unmeasured. Status: in force.
  (CLAUDE.md 35, follow-up)
- **All four zones moved 0.20 m west, rather than moving the dock or only
  zones 2 and 3.** Why: the measured start sat 0.08 m from zone 2 against
  the 0.25 m stand-clear rule, and the zones are drawn (no tape on the real
  floor) while the start is measured, so the drawing gives way. 0.20 leaves
  0.28 m, above the page grid's inflate + cell = 0.24. Rejected: shifting
  only 2 and 3 (middle aisle 0.30 m, under two 0.16 m inflations) and
  narrowing 2 and 3 (crowds three coupons). Side effect: the zone block is
  now 0.18 m east of centre instead of 0.38. Status: in force. (35)

## 22. The room twin's AMR follows the real AMR (10-13)

- **The room twin's AMR is drawn at the real AMR's pose, about 10 times a
  second; the warehouse and weld bay keep their stand-in.** Why: Pranav, "when
  the AMR moves the AMR in the room twin should also move exactly like that ...
  easier for the user to know what room and where it is located at". The room
  is a drawn copy of the real lab; the other two sites are fictional, so a
  real pose means nothing there. Status: in force. (CLAUDE.md 36)
- **The pose is anchored at the room's `dock` through `odom_origin`, a field
  the node publishes, rather than at (0, 0, 0) or at the first pose seen.**
  Why: FAST-LIO's frame starts on the LiDAR, so at the start spot the node
  publishes (-0.0575, +0.0091, -5.33 deg), not zero; anchoring at zero puts a
  metre of driving 10.4 cm off (measured in tests/test_room_live.py group 2).
  The node derives it from the same `off` and `yaw_off` it applies, so the two
  cannot drift. Rejected: the twin server reading the calibration JSON files
  itself (a second copy of the loader, and wrong when the twin server runs on
  another machine); anchoring at the first pose seen (wrong whenever the twin
  server starts mid-drive). Status: in force; it is only as right as the start
  (FAST-LIO must start with the AMR on the dock, facing the dock's heading).
  (36)
- **The twin server follows the node over a state-only, read-only websocket
  (`/ws?maps=0&readonly=1`) instead of polling `/api/state`.** Why: the
  console prints every HTTP request in the operator's terminal, so 10 Hz
  polling would print 10 lines a second (the old 1 Hz probe already printed
  one); the stream prints two lines per connection. `maps=0` because the
  console otherwise pushes the map and the colour cloud to every client, with
  per-client cloud deltas; `readonly=1` so the robot itself refuses commands
  on that connection, so the STATE stream can never carry a command whatever
  the twin's code does (the goals of section 23 go a separate, named way).
  Rejected: keep-alive polling
  plus muting the log (still a thread per request on the robot, and samples
  alias against the 10 Hz publish). The HTTP probe stays as the fallback for
  a console that cannot stream. Status: in force. (36)
- **A console with a pose and no `odom_origin` (sim_server) moves nothing in
  the room twin.** Why: its frame is a synthetic room; drawing it in the real
  lab would show a simulated AMR driving through real furniture as if it were
  the robot. `/api/links` says `room_pose_note: unanchored`. Status: in force.
  (36)
- **Once a page has seen a real pose it never goes back to the stand-in; a
  lost pose freezes the AMR where it was last seen and says so.** Why: an AMR
  that drove off on its own after the robot stopped reporting would be the
  silence that looks like working (CLAUDE.md 26.1). Stale after 3 s without a
  pose (10 expected), or at once when the robot reports `watchdog_odom` or
  `diverged`, or when the server loses the console. Status: in force. (36)
- **The room's AMR is drawn at its real length, `amr_scale` 0.36 -> 0.305.**
  Why: it now stands where the robot really is, and a model 18% too long
  misstates how close it is to the furniture. Status: in force. (36)
- **The console's websocket loop no longer spins when it has no maps to
  send.** Why: found while adding `maps=0`; with no `map_source` (some test
  servers) `next_map` never advanced and the loop slept 0 s. Status: in force.
  (36)

## 23. Tap the room twin and the AMR drives there (10-13)

- **A tap on the room twin's floor sends the real AMR there, through the
  robot's own `goto`, with the AMR map's flow: a bar says how far, Go sends
  it, the robot's answer is shown, Stop cancels.** Why: Pranav, "click on the
  room twin and have the AMR drive there. It should act like a goal and like
  the AMR map". Same flow as the AMR map (`web/app.js` proposeGoal) so the two
  screens behave alike, and the confirm step keeps a stray tap from moving the
  robot. Rejected: driving on the tap itself (no confirm); the warehouse and
  weld twins (fictional sites, a goal there is meaningless). Status: in force.
  (CLAUDE.md 37)
- **This reverses 18's "no route to the command queue", as narrowly as it
  can.** Only `goto` and `cancel` can leave the twin server (`TWIN_COMMANDS`),
  only from the room twin, only while the AMR's pose is live (under 3 s old)
  and not distrusted by the robot, and only through the console's own
  `POST /api/cmd`, so the robot's arbiter, planner and safety layer judge them
  exactly as they judge the AMR map's. `--view-only` (`run_tank.sh
  --twin-view-only`) turns both off for a watch-only screen. Default ON
  because he asked for it to act like the AMR map, which is itself open to
  anyone on the network unless the console has `--token`. Rejected: estop,
  manual drive or mode changes from the twin (not asked for, and a latched
  estop the twin could set but nobody there could see to clear is worse than
  none). Status: in force. (37)
- **`POST /api/cmd?wait=1` returns the robot's ack instead of a bare 202.**
  Why: CONTROL_API.md, "goto MUST be able to say no, and the operator must be
  told why"; the fire-and-forget REST path could not. It waits on the same
  reply closure the WebSocket uses, bounded by CMD_WAIT_S 3 s (a goto plans
  in about 25 ms on the robot), and a loop that never answers is a 504.
  Rejected: a second, command-carrying WebSocket per goal (more code, two
  printed lines per goal on the robot's terminal). A console older than this
  still answers 202; the twin then says the goal was SENT and does not claim
  the robot took it. Status: in force. (37)
- **The goal is converted back into the robot's frame on the twin server
  (`room_to_odom`, the exact inverse of `odom_to_room`, round trip 2e-15 m),
  and the accepted goal is converted forward again for the reply.** Why: the
  robot may nudge a goal clear of a wall, and the page must draw where the
  robot will actually go. Status: in force. (37)
- **The goal pin and route drawn come from the robot's own state, not from
  the tap.** Why: a goal set on the AMR map then shows on the twin too, and a
  refused or cancelled goal disappears because the robot dropped it, not
  because the page guessed. Route thinned to at most 40 points to keep 10 Hz
  pose events small. Status: in force. (37)
- **The robot's map decides reachability, not the drawing.** The bar says
  when a tap lands on drawn furniture or a taped zone, and sends it anyway if
  confirmed. Why: the drawing is an estimate from photos (10-30 cm) and the
  zones have no tape on the real floor yet; refusing on the drawing would
  block real goals and allow none the robot would refuse. Status: in force.
  (37)

## 24. The lag, phase 1, and model_4000 again (10-15)

- **Deploy `model_4000` again; `model_3400` retired from the AMR.** Why:
  Pranav removed the Intel D455 (10-15) and asked for the best policy that
  never used it. `model_3400` trained with a live camera channel and two
  gimbal outputs, so on a camera-less AMR it drives on inputs that never fire.
  Between the camera-less pair, on drives whose loop ran at 43.5 to 50 Hz:
  goals 13 of 22 (59%) against 40 of 70 (57%), 117 against 123 deg/m, overshoot
  medians 5/12/21 deg against 18-56; and it trained in the section 25 rooms.
  Rejected: `model_3000` (a tie on goals, more overshoot, never saw a room
  under 3.0 m); keeping `model_3400` (better in sim only with the camera and
  gimbal live). Status: in force; small samples, read as "at least as good".
  (CLAUDE.md 38)
- **Point-LIO not adopted.** Why: its 4-8 kHz odometry is still emitted per
  cloud message, so it is not lower latency; the L2 already sends small
  batches (FAST-LIO odom at 39-41 Hz). Its real promise is less estimator lag
  in transients, unmeasured here, at the cost of a ROS 1 port, re-verifying
  every FAST-LIO calibration, and a `gravity_align` switch that would
  double-correct the mount tilt. Rejected for now by Pranav; only ever via an
  offline bag A/B. Status: decided. (38)
- **Phase 1 only: the lag fixes that need no retrain, one per drive; phase 2
  not prepared in parallel.** Why: Pranav, "i want to see if its makes a
  difference". The August precedent: two deployment fixes, no retrain, took
  the AMR from 0 of 2 goals to 7 of 7. Status: in progress. (38)
- **The control-loop stall is read as starvation, not one slow function;
  hypothesis, not yet tested.** Why: the publish stage takes 70-120 ms on the
  robot while the map encoding it runs costs 3 ms (19 ms worst) on a quiet
  Jetson, and the route rebuild shows the same 8-10x gap (184-249 ms against
  22-27). First test: one drive with `--no-cloud` (the display-only cloud map
  costs 74-142 ms per scan in the same process). Rejected: optimising the RLE
  encoder first (it is not where the time goes). Status: open. (38)
- **The publish stall is a lock wait on the cloud map, not starvation.** Why:
  `_publish` and the 1 Hz cloud event call `CloudMap.stats()`, which waits on
  the lock the cloud worker holds for most of a 74-152 ms fold. Per 1 s
  window the `pub` cost tracks the worker's busy time (corr +0.79 on 10-13,
  +0.88 on 09-09) and not the fold time alone (-0.43, -0.30); on the bench a
  blocking `stats()` waits p95 40.5 ms at a 61 ms fold, a try-lock 0.1 ms.
  Rejected: starvation (the bench route rebuild and RLE ran no slower with
  the worker folding). Status: measured; fix not yet made (asked: drive
  order). (CLAUDE.md 39.1)
- **The route rebuild is slow on its own; the starvation reading is
  withdrawn.** Why: 196 ms alone on `maps/room.npz` with no cloud worker,
  163 ms of it the min-plus wavefront over a 200 x 160 plan grid. Status:
  measured; how to fix it asked. (39.3)
- **`analyse_drive.py` section 6 now reads every record's stages.** Why: it
  took them from the first record, which never has `log` or `pub`, so the
  publish stage was missing from every table; 10-07 reads 10.9% of steps
  over 40 ms, not 0.1%. Rejected: changing the node to log `pub` on the same
  step (a record format change for a reporting bug). Status: in force. (39.2)
- **`nvpmodel -m 0` in 38.5 is the wrong mode on this board.** Why: mode 0
  is 15W (CPU 1.498 GHz), the current mode 1 is 25W (CPU 1.344 GHz), mode 2
  MAXN_SUPER is 1.728 GHz. Status: Pranav kept 25W until the loop
  fix is measured. (39.5, 39.6)
- **Drive order: baseline (old loop), loop fix, FAST-LIO yaml; no
  `--no-cloud` drive.** Why: the bench and the logs already explain the
  publish stall; `tms` separates the two loop fixes inside one drive.
  Rejected: today's morning order (an extra drive to confirm a measured
  cause). Status: Pranav's choice. (39.6)
- **The route refresh runs on a worker thread; a new goal still builds
  inline; `goto` seeds the cache.** Why: 196 ms per refresh on the control
  thread; on the bench the loop's work stays at p95 3.3 ms with the build on
  the worker. Inline for a new goal keeps the console's refusal answer and
  stall_watch unchanged; the seed removes the second build per goal.
  Rejected: a cheaper wavefront kept inline (still grows with the map,
  still on the control thread; cropping can change routes through unmapped
  space); scipy Dijkstra (the system scipy refuses numpy 2.2.6). Status:
  written, tested, not driven. (39.6)
- **`CloudMap.stats(block=False)` for the control thread, last answer when
  busy.** Why: 39.1. Rejected: logging cloud health less often (still waits
  whenever it runs); dropping the cloud map (it is the console's 3-D view).
  Status: written, tested, not driven. (39.6)
- **One switch, `--blocking-loop`, restores the old loop byte for byte.**
  Why: drive 1 is the baseline and must run the old loop; the August
  precedent (21.7) was an inline switch for the same reason. Status: in
  force. (39.6)
- **The FAST-LIO yaml change waits for drive 3.** Why: one change per drive;
  editing it now would put it under the baseline. Status: APPLIED 2026-10-19
  after drives 1 and 2, both copies; drive 3 not yet taken. (39.6, 39.8)
- **The loop fix stays on (the default); `--blocking-loop` only for A/B.**
  Why: on the robot, AUTO 30 -> 50 Hz and the board latched on one command
  1% of the time against 51-61%; overshoot median 36 -> 14-18 deg. The
  driving gain is confounded (drive 1 had a harder start and a pose that
  jumped up to 89 deg without the wheels turning), the loop gain is not.
  Status: in force. (39.9)
- **The FAST-LIO yaml change is kept though drive 3 showed no difference.**
  Why: its cost grows with drive length and drive 3 lasted 2.8 min; it costs
  nothing the AMR uses. Test with a drive over 10 minutes. Status: in force.
  (39.9)
- **FAST-LIO's processing time is ~28 ms; the ~126 ms "internal lag" is
  withdrawn as a processing figure.** Why: measured per message from the bag,
  flat over 8 minutes; the 126 ms was a cross-correlation against a 150 ms
  encoder window. Consequence: the 0.24 s pose lead is likely too large, so
  the pose-lead A/B is next. Status: measured. (39.10)
- **The long-run FAST-LIO test is half done.** Why: the run reached ~8.7
  minutes of FAST-LIO uptime, past 10-13's ~7 but short of 09-09's ~10, and
  there is no bag from a run with `map_en` on to compare against. Status:
  open past 10 minutes. (39.10)

---

## 25. The Mid-360 in the simulator (11-03)

- **Sim view from real beam directions, not a flat 3 m.** Why: first sight dead ahead p50 0.80 m on the
  robot against 2.92 m in the sim; rays ahead valid 74% against 99.9%. Rejected: floor returns as free
  space, the 10-27 plan, which moved validity 74.4% -> 73.6% in a real replay. Status: in the sim, a model
  no real pole or box has refereed. (MID360_PLAN 8.1)
- **All LiDAR points and a 5 cm band floor.** Why: Pranav's choice. All points costs FAST-LIO 20 -> 27% of a
  core and the map 13.3 -> 17.4 ms a scan; first sight ahead reaches 1.65 m against 1.25. Floor returns are gone
  by 3 cm. Rejected: 4 cm, because only one floor was measured. Status: in force. (MID360_PLAN 8.4)
- **Self mask by bearing from the LiDAR, not a body box.** Why: a box changed nothing, the wedge took scans
  inside the stop 5.8% -> 2.8% with no loss of forward reach. Status: sim blind there; NOT in the robot's
  filter yet. (MID360_PLAN 8.10)
- **Two sensor offsets.** Why: /Odometry is the IMU, 2.2 cm ahead and 2.3 cm right of the LiDAR, which the pivot
  fit and the 0.301 m height both show. Status: ray origin applied, pose offset waits for the Mid-360 chain.
- **POSE_LEAD_S 0.** Why: pose 31 ms late on arrival with no trailing, so 0.24 would read it 109-209 ms ahead.
  Status: in force, not driven. (MID360_PLAN 8.2)
- **Wheel dead time 40-120 ms in the sim, FALL_TAU_S 0.18.** Why: measured 70-110 ms, and no tau could absorb
  the gyro's 140-160 ms. The coast stays 9.4 cm. Status: applied; where it comes from is OPEN. (MID360_PLAN 8.12)
- **THIN_HIT_PROB 0.70, not the modelled 0.96.** Why: no real pole was tested. Status: a chosen margin.
- **Wood-only ranges.** Why: Pranav will drive on wood only. Status: in force. (MID360_PLAN 8.9)
- **Reduce the motor delay at the command, not by modelling it alone.** Why: shaft moves in about 35 ms, chassis
  63% at 350-410 ms, so it is slack, and a flat 1.6x for 60 ms took it to 235-245 ms with peak still 1.03-1.08.
  Rejected: accepting it as fixed, which the kick disproves. Rejected: adopting the kick as tested, because it was
  a raw step and the policy's command goes through `CMD_EMA`, which removes 80 ms of command-time. Status: filter
  written, `--cmd-lead` off; four variants through the real smoothing not yet run. (MID360_PLAN 8.13)
- **Push only the policy's command, after the safety layer.** Why: a safety stop must reach the board exactly as
  ordered, and a key press would hit the filter as a full step, 3x at gain 2.0, which nobody measured. Rejected:
  applying it to everything, the first version. Status: in the code, pinned by test. (MID360_PLAN 8.13)
- **Hold training until the variant is chosen.** Why: the sim's motor timing is too fast against a raw step, and
  the right values depend on the choice; `CMD_EMA` itself is a contract the policy trains under. Status: Pranav
  told, waiting on his runs. (MID360_PLAN 8.13)
- **Low channel and camera frozen, not re-derived.** Why: neither runs. Status: frozen with notes.

## 27. The motor chain, the slack and the dead zone (11-04 night)

**Train with `CMD_EMA` 0.5 and the push on, `light_lead`.** Why: on the real chassis, on one clock, it took 63% of a same-way turn from 358 to 232 ms, a reversal from 612 to 504, a stop from 355 to 251, and the turn after a stop from 35 to 24 deg, with no swing back. Rejected: `lead` (same start, stop 40 ms slower), `light` (no robot filter, start 70 ms slower). The cost is a filter on the robot and its twin in the sim, pinned to 1e-3 rad/s.

**Keep the track slack and train with it.** Why: 1.5 cm on each track, the same on both, and Pranav checked by hand and believes it is by design. Rejected: tightening, which he did not want.

**Model the dead zone as two tables, not one.** Why: a pivot delivers 20% at 3 counts where a straight line delivers 79% and rolling delivers 102%. One curve on wheel speed cannot hold all three.

**Fit the plant to the chosen chain only.** Why: the plant does not reach all four settings at once (`now` 340 / 358 before the refit, `light_lead` 180 / 232), and only one of them will run.

**Weight 3.5 kg, estimated, no scale.** Why: the timing was measured at that weight, so it only centres a range that barely moves, 0.625-1.65 to 0.6-1.6.

**Train on the RTX laptop.** Why: Pranav wanted the Mac to sleep, the laptop never sleeps on mains, and another session measured about 4,000 steps/s at 6.7 GB there. Rejected: Colab, which needs the browser. It stays ready as the fallback.

**Run the 200-iteration check on the CPU, beside the long run, and pin training to the fast cores.** Why: 64 envs on this GPU take 19.7 s an iteration, 66 minutes of delay, and the fast cores took the run from 1,400 to 4,000 steps/s. The check stops the long run if it fails.

## 28. The D455 on the laptop (11-05)

- **Hand signs, faces and follow are tried on the Mac first, in their own folder `d455_vision/` with its own Python
  environment.** Why: Pranav asked for it not to be mixed with anything else, and the Mac's packages (pyrealsense2-macosx
  2.56.5, OpenCV 5) must never reach the Jetson's `tank_venv` or the training. Rejected: new files in the repo root beside
  `gesture_*.py`. Status: in force. (d455_vision/README.md)
- **The D455 is found by the one mode only it has, 1280x800, not by the camera list's order.** Why: ffmpeg named it
  device [1], and OpenCV's 1 was the FaceTime camera at 1920x1080; the first check passed on the wrong camera. Status: in
  force, seen working: OpenCV index 0, 1280x800 at 15.0 fps measured.
- **Depth on the Mac runs under sudo.** Why: without root the SDK finds the camera and then fails with "failed to set power
  state", a macOS 12+ USB rule that a udev rule removes on Linux. Status: waiting on Pranav's first run.
- **Follow needs no retrain.** Why: the Mid-360 policy still drives to goals (`sim/tank_task.py`, 3 to 5 an episode) and
  `gesture_mission.py` FOLLOW is a goal source. Status: in force; the detection side has not yet run on real frames.
- **Open: the camera is on USB 2** (480 Mb/s through the WD22TB4 dock, and still after it moved ports), which caps the modes.
  Status: Pranav to try the cable from the D455 box.
- **Arm signs first, by running the robot's own `gesture_detector.py` and `gesture_vocab.py` unchanged** in
  `d455_vision/live_gestures.py`. Why: they are what FOLLOW is built on and read from metres away; Pranav said start after
  that was recommended. Rejected for now: finger signs (MediaPipe hands), which need the person within about 2 m. Status:
  built, runs on photos and the camera path; not yet tried on a person.
- **The pose model's ONNX decode is right.** Why: against ultralytics' own decode of the same file, the worst confident
  keypoint was 0.5 px apart on its two sample photos. Status: verified.
- **Open: the repo's ultralytics backend swaps red and blue** (`gesture_detector.UltralyticsPoseDetector` and
  `box_detector`'s twin hand RGB to an API that expects BGR; one wrist moved 108 px). The robot runs ONNX, so nothing live is
  affected. Status: not fixed, it is robot code outside the folder; Pranav to decide.
- **CoreML by default on the Mac.** Why: 36.7 ms median against 93.4 ms on the CPU, same keypoints within 0.6 px. Status: in force.
- **The biggest person is the one read.** Why: no robot code chooses yet; it is a laptop choice, not a robot decision.
  Status: in force on the laptop only.
- **A second way to the colour picture, through Intel's SDK under sudo.** Why: after the camera moved ports macOS attached
  to its depth half ("Depth Camera 455 Depth", the projector's dots in false colour) and the webcam route had no colour to
  read; nothing in software chooses which half macOS takes. The SDK also gives the real focal length. On USB 2 it takes the
  biggest size that still runs at 15 fps, because a held sign needs frames more than pixels. Status: **does not work on
  this Mac**: under sudo the SDK segfaults on the line that opens the camera, on USB 2 and USB 3 (20:17), matching
  librealsense issue 14302 (D455, Apple Silicon, IMU set-up, 2.56.5 and 2.57.3). Kept for Linux. On the Mac, colour is the
  webcam route only and there is no depth.
- **The first cable was USB 2 only.** Why: 480 Mb/s on it in two ports, 5 Gb/s at once on the short cable. Status: use the
  short cable.
- **Finger signs as well as arm signs, read on every frame** (`d455_vision/hand_signs.py`, `hand_detector.py`). Why: Pranav
  wants his fingers to give commands, and close to the camera the arms and shoulders are out of the picture, so arm signs
  refuse exactly when the AMR is near. OPEN_PALM is STOP, THUMB_UP is FOLLOW, VICTORY is SCAN_AND_STORE; FIST, POINTING and
  THUMB_DOWN are shown and command nothing. Rejected: MediaPipe's own learned gesture recognizer, which returns a label and a
  score but never a reason (gesture_vocab's argument); POINTING as POINT_TO_GO, because a fingertip is a few centimetres of
  baseline against the shoulder-to-wrist ray. Status: 37 synthetic checks pass; runs live at 14.1 fps with both models; not
  yet tried on a real hand. The mapping is one table, `HAND_COMMANDS`, for Pranav to change.
- **Finger angles are measured on MediaPipe's 3D hand shape, not the image.** Why: a finger bent toward the camera looks
  straight in the image; the test shows a half-bent hand reading as OPEN_PALM from the image alone and refused from the 3D
  shape. The thumb's UP uses the image, because up means up in the room. Status: in force, pinned by test.
- **STOP from arms or hand wins at once; any other two commands must agree or nothing fires.** Why: the abort must not be
  outvoted, and a tracked vehicle should not pick between FOLLOW and SCAN_AND_STORE on a guess. Both go through the same
  `GestureTracker`, so a finger STOP holds for the same 0.4 s as an arm STOP. Status: in force, pinned by test.
- **A dropped frame no longer restarts a sign's hold** (`hand_signs.Bridge`, 0.25 s). Why: Pranav found the finger signs hit or
  miss; `GestureTracker` restarts on ONE differing reading and was sized for 5 Hz, and at 14.1 fps a 0.8 s hold is about 12
  readings in a row. Pinned: a STOP with every third frame lost never fired in 2 s; with the bridge it fires at 0.43 s. 0.25 s
  is 3 frames at 14.1 fps and keeps at least gesture_vocab's own DWELL_FRAMES of real sightings in every hold. It never makes a
  sign from nothing, never delays a different sign, and does not bridge a disagreement. Status: in force, pinned by test.
- **Search a close-up around each wrist the body model sees when the full frame found no hand there** (MediaPipe Holistic's
  answer). Why: MediaPipe shrinks the frame to 192x192 to find a palm, and at 1 m a palm is about 9 px after that. Measured on a
  real pointing hand: full frame 0 of 15 frames, close-ups 15 of 15, read correctly as POINTING. Cost about 20 ms per close-up,
  so about 10 to 11 fps with a person in view. Status: in force; `--no-closeups` turns it off for comparison.
- **Thresholds were not retuned on one photo; `--drill` measured first.** Status: superseded by the next entry.
- **Finger thresholds set from Pranav's drill (21:01): straight 150 -> 145, curled 110 -> 120, thumb in 0.40 -> 0.60, thumb
  out 0.60 -> 0.68, and one unclear finger allowed (MAX_UNCLEAR 1).** Why: his hand was found in 100% of frames, and every
  miss was a threshold: open palm 62% (straight fingers 150 to 152 deg, on the line), thumbs-up 4% (the ring finger hidden in
  a sideways fist read 112 to 134 deg), fist 10% (tucked thumb 0.47 palms). Replayed on the same frames: 100%, 92%, 100%, 100%,
  with no frame read as a different sign. The replay tool was checked first: with the old thresholds it reproduced three
  signs exactly and open palm to 2 of 42 frames, 0.1 deg rounding on the 150 line. Rejected: lowering the limits without the
  one-unclear allowance, which would have to put the curled limit above 134 and leave 11 deg to the straight one. Caveat: the
  replay is scored on the frames that chose the numbers. Status: the straight, curled and one-unclear values in force; the
  thumb values superseded below.
- **Second drill (21:08), on unseen frames: open palm 100%, V 100%, fist 100%, thumbs-up 74%, and a FALSE STOP with hands down
  (14% of frames read a hanging hand as OPEN_PALM).** The replay tool reproduced all four signs exactly (files keep 0.01 deg).
- **Thumb in 0.60 -> 0.58, out 0.68 -> 0.60.** Why: the thumbs-up misses were all the thumb 0.61 to 0.67 palms out and plainly
  up; over both drills fist thumbs sat 0.30 to 0.58 and thumbs-up 0.61 to 1.04. Distance alone is too close to trust, so
  THUMB_UP also needs the thumb within 40 deg of up, and no fist frame in either drill had both. Replayed: thumbs-up 98% and
  96%. Status: in force; scored on the frames that chose it.
- **OPEN_PALM must be raised: wrist to middle knuckle within 60 deg of up in the image.** Why: the false STOP; a hand held up
  to say stop points up, a hand hanging at the side points down. Rejected: raising the straight limit back, which would undo
  the open palm's 62% -> 100%. 60 is ASSUMED and the drill now keeps the hands-down frames and the hand's direction, which it
  did not, so it could not be replayed. Status: in force; the third drill's hands-down step replays at 100% with it (hanging
  hand 79 to 102 deg from up); the raised open palm itself is still unmeasured.
- **Third drill (21:15): open palm 0% (no hand found in any frame), thumbs-up 88% (misses read as FIST), V and fist 100%,
  hands down 100% read right, but two stray STOPs fired** (0.5 s after the open-palm step, and 0.12 s into hands down).
- **Thumbs-up is decided by the thumb's direction, not its distance: within 35 deg of up, a refused band to 45, otherwise FIST;
  distance only as a 0.40 floor so a thumb jammed against the fist never counts.** Why: distance drifted between drills and
  overlapped (thumbs-up as low as 0.42, fist as high as 0.58), and each distance limit was beaten by the next drill; direction
  did not drift (thumbs-up at most 38, 27, 22 deg; fist at least 38, 88, 110). Rejected: another distance limit. Replayed:
  94%, 98%, 100%, no fist read as a thumbs-up. THUMB_IN_FRAC removed. Status: in force; scored on the drills that chose it.
- **The drill waits until it sees you, saves one picture per step, and records each fire's source.** Why: the open-palm 0% and
  both stray STOPs could not be explained from what the drill had kept. `replay_drill --as-recorded` now says when a file was
  recorded under a rule shape that no longer exists. Status: in force.
- **Fourth drill (21:27): open palm 100% (raised, hand 4 to 9 deg from up), thumbs-up 88%, V 100%, hands down 100% with
  nothing fired, every fire from the hand.** Fist 64%: Pranav was not looking at the camera for that step. The raised open palm
  is now measured. His one complaint: the no-sign step.
- **FIST must be tight: every finger at or under 95 deg.** Why: his hand resting loosely closed at his chest was labelled FIST
  on 25 of 50 no-sign frames. Harmless (FIST commands nothing) but it reads as a misdetection. A resting hand's least-curled
  finger measured 116 to 132 deg, a real fist's 56 to 77 over three drills; 95 is halfway. THUMB_UP keeps the loose fist test,
  because it also needs the thumb deliberately up and the resting thumb pointed 51 to 103 deg from up. Replayed: real fists
  100%, 100%, 98% as before; the resting hand is no sign on all 50 frames. Status: in force.
- **MediaPipe on the laptop; the robot is open.** The repo refused it for the Jetson. The camera is planned for the Pi, where
  it installs from pip, untried. Only `hand_detector.py` knows MediaPipe exists, so a different hand model replaces one file.
  On the Mac it brings opencv-contrib-python, which replaced opencv-python (both install cv2).

## 29. The Mid-360 model is the deployed model (11-05)

- **Deploy `checkpoints/2026-11-05_21-37-48/model_1999.pt`, the Colab continuation of the laptop run, as the one policy the
  node loads.** Why: graded frozen at level 3 it reaches 95.3% success, 7.8% of episodes touching anything (bar under 10%)
  and 37.8 goals a contact (bar 3.0), against 89.1%, 15.6% and 12.2 for model_900, where the laptop stopped; at level 4,
  85.9% against 78.1%. Rejected: model_900 (worse on every bar), model_4000 (trained on the L2 sim and the old motor chain).
  Status: in force in `tank_api.DEPLOYED_CKPT` and `run_tank.sh`; NOT driven. Source: Pranav, "the latest model that was
  trained to be wired into everything"; CLAUDE.md 44.
- **Name it by its run folder, never by `model_1999` alone.** Why: two August checkpoints have the same file name, and
  `verify_fixlists` 22.9 passed on the old name already in the comment it reads. Status: in force; 22.9 now reads the folder.
- **Commit model_900 and the laptop's event file beside it.** Why: model_1999's curve starts at 900, so the first half of
  its history is that run. Status: done.
- **Open: no chain on the robot runs a policy on the Mid-360, and the hand signs are not hosted on the robot.** Why: CLAUDE.md
  43's list is unchanged, and `gesture_mission.GestureAdapter` is hosted nowhere. Status: waiting on Pranav's choice of how
  to build it, and on the Jetson.

## 30. The Mid-360 chain and the signs on the AMR (11-05)

- **Build the Mid-360 chain and the sign host with the Jetson on, measuring as we go.** Why: Pranav's choice; the level check,
  MediaPipe's install and the camera can only be proved there. Rejected: writing it all blind on the Mac. Status: built and
  tested off the robot; the LiDAR and camera were not connected yet. Source: CLAUDE.md 44.1, 44.2.
- **Level by keeping the sensor's +x as forward, never by the shortest arc.** Why: on drive 5's IMU the shortest arc sends +x to
  (-0.97, -0.04, -0.26), the nose backwards on an upside-down sensor; the forward-keeping rotation is the one the cross-check
  validated (nose 14.78, side -0.27). Rejected: the old `measure_tilt.py` method. Status: in force, and the loader refuses a
  rotation that reverses the nose.
- **One calibration set per sensor, the Mid-360's strict and the default.** Why: the L2's 29.7 deg, 5.75 cm and -5.33 deg would
  have loaded silently, and a missing file meant "level", the floor above the AMR. Rejected: overwriting the L2's files (loses
  the record) and a warning (prints are not read). Status: in force.
- **The rear wedge in the grid, its angle derived from the sim's 290 deg.** Why: drive 5, scans with something inside the 0.30 m
  stop 5.8% to 2.8% at no cost ahead. Status: in force; 44.1 checks it.
- **Throw away a Mid-360 start whose pose is over 100 ms late, up to six tries.** Why: the 1.3 s delay of MID360_PLAN 5 flips
  between starts and its cause is unknown; the model trained on 20-140 ms. Status: in force, not yet run on the robot.
- **SIGTERM and SIGHUP stop the AMR like Ctrl-C.** Why: the board holds its last speed with no timeout, and a dropped ssh is a
  SIGHUP. Status: in force, tested on the real node.
- **The signs run in their own process and environment, at nice 10, with the pose model on the GPU.** Why: 300 ms a frame on the
  CPU against 38 on the GPU, measured on the Jetson, and the node's 50 Hz loop must not compete with a camera. Rejected: hosting
  the mission inside the control node, and MediaPipe in `tank_venv`. Status: in force.
- **Open: where the D455 sits on the AMR.** Why: FOLLOW and POINT place the person with it; STOP and SCAN do not need it. Status:
  waiting on Pranav's numbers for `d455_vision/d455_mount.json`.

## Appendix A. Calls that turned out wrong

Kept in one place because the pattern matters more than any single entry:
most were confident, most were plausible, and every one was caught by a
measurement rather than by re-reading the reasoning.

| the call | what replaced it | where |
|---|---|---|
| FALL_TAU_S 0.4556, "the tank skids 2.1x" | 0.2609; it was FAST-LIO lag unwinding | 8 |
| The deadband is 28% over two counts | 84% at one count only | 9 |
| W_MAX 0.6, "keep, ok" | 2.0; 0.6 made the goal unenterable | 5 |
| Flat per-flip dither cost "is the fix for the weaving" | made dither 37% worse; the weave was geometric | 5 |
| Raise `unknown_caution` to -0.5 to make it bite | deleted; 0.16% of reward mass | 6 |
| Arrival heading as a world-frame angle | robot-frame error the policy can read | 6 |
| Waive reverse penalties during an escape | reverted; the policy stopped reaching goals | 8 |
| "Replans do not cause the loop stalls" | the planner was 93% of every slow step | 13 |
| "The retrain is the only item left" (08-24) | both real fixes were on the robot side | 13 |
| The obstacle deadlock is the reward's reverse pricing | it was decision cadence | 13 |
| The tank sees itself through `SELF_RADIUS` | zero returns inside 0.30 m | 10 |
| The mount tilt drifts and needs recalibrating | a loose screw | 10 |
| One threshold for "may paint" and "may clear" | two masks | 11 |
| Fade the blind rear arc | reverted; walls behind the AMR vanished | 11 |
| A 311 ms FAST-LIO lag | a one-segment fit; publish rate was flat | 13 |
| Fuse colour on the Pi; ship results, not frames | fuse on the Jetson; frames measured at 74 to 188 Mbps | 16 |
| `zmq.TCP_NODELAY` | the option does not exist | 16 |
| The confidence byte as a sample count | a blend factor, saturating at 8 | 16 |
| "A room that is not changing cannot carve" | churn of ~1600/s is normal sampling | 16 |
| The cloud should fade on silence | carve by contradiction | 17.3 |
| Camera minimum range 0.52 m (spec) | 0.35 m measured | 17.8 |
| Min-area box fit | closeness criterion | 17.10 |
| Reconstruction is limited by coverage | by per-frame inconsistency | 17.4 |
| A 60 ms colour pose gate | 0.25 s plus a yaw budget; 60 ms threw away ~90% of frames | 17.4 |
| Gimbal training at a 180 deg/s placeholder | measured 279.55 | 17.7 |
| Phase A scripted, then phase B learned | model_3400 trained learned from scratch | 17.7 |
| Sim body eraser correct | it indexed the grid transposed for every run since 08-24 | 17.9 |
| Battery high guard typed at 17.00 V | derived from the pack | 17.14 |
| The route rebuild is slow because the control thread is starved | 196 ms on its own; the wavefront grows with the map | 24 |
| 10-07 drove with 0.1% of steps over 40 ms | 10.9%; the analyser never counted the publish stage | 24 |
| FAST-LIO lags ~126 ms (23.4) | ~28 ms of processing, measured per message; 126 was a fit against a 150 ms encoder window | 24 |
| The pivot fit gives the LiDAR's position | it gives the IMU's, 2.2 cm ahead and 2.3 cm right of it | 25 |
| The view ahead ends at 2.2 m | that is the floor; the sensing limit is 1.60-1.66 m | 25 |
| Stopping the motor server protects the battery | the Jetson and LiDAR run off the same pack | 25 |
| The 40-80 ms between wheels and gyro may be a clock error | real: on one clock the chassis is 100-115 ms behind the wheels | 25 |
| Test the push as a raw step | the policy's command is smoothed first, so that test could not say what the policy gets | 25 |
| The dead zone is one count wide, 84% (17.1) | 3% at 1 count and 42% at 4 on a pivot at 2 s holds; rolling is fine | 27 |
| The reversal delay is a time | it is about 1.5 cm of track slack, the same time on every setting by accident of the speed | 27 |
| Lead the AMR's yaw by the stream lag plus the servo lag | the servo lag only; the stream lag was already in the stamps, a 35 deg overshoot at every stop | 17.11 |
