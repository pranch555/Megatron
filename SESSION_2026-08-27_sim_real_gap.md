# WHY THE SIM TANK DRIVES BETTER THAN THE REAL TANK (2026-08-27)

Question asked: the sim tank at level 4 turns and avoids beautifully, the real
tank drives well but visibly worse. Where does the difference come from, what
is the sim missing, and what should change in training or on the robot?

Method: the CLAUDE.md 22.3 rule - **print the distribution of every channel the
policy reads from a real drive log beside the same channel from a sim rollout,
and look at the two columns.** That is the method that found the low channel.
Everything below is measured. Nothing in the repo was changed.

Sources: `logs/drive_v3_2026-08-24_20-33-56.jsonl` (the 7-of-7 drive, section
23) plus eight earlier drives, against `model_3000` rollouts in the real
`TankTask` at level 4 - 57 episodes, 86% success, 14% bump, which matches the
21.2 grading, so the rollout is an instrument and not a guess.

---

## 0. THE SHORT VERSION

**The real tank never stops steering, and the sim tank does.** Both sides
post-EMA, binned by how far the waypoint sits off the nose:

```
   |waypoint bearing|     SIM |w_cmd|   REAL |w_cmd|   ratio
      0 -  5 deg              0.067        0.360       5.4x
      5 - 10 deg              0.131        0.417       3.2x
     10 - 15 deg              0.224        0.683       3.1x
     15 - 30 deg              0.300        0.632       2.1x
     30 - 45 deg              0.534        0.728       1.4x
     45 - 90 deg              1.164        1.016       0.87x
```

**They agree at large heading errors and diverge completely at small ones.** At
45-90 deg the real tank turns slightly LESS than the sim. So this is not a gain
error, not saturation, and not "the policy behaves differently". It is a
**FLOOR on the steering command that exists only on the robot**: pointed dead at
its waypoint, the real tank still holds 0.36 rad/s.

The tank also spends **11.8% of its driving time within 5 deg of its waypoint
against the sim's 40.1%**, which is the same fact from the other end.

Three causes were tested by controlled injection into the sim. Ranked by what
they actually cost, which is NOT the order they were found in:

1. **THE ROOM.** Level-4 rooms are 3.0 to 7.5 m; the real room is a 1.65 m
   corridor. Shrinking the sim rooms reproduces the real sensing distribution
   almost exactly and closes **about half** the steering floor (0.108 ->
   0.212 against the real 0.440). Section 3.
2. **THE ROLLING DEADBAND**, unmeasured, the leading candidate for the other
   half. `S.STICTION_FRAC` was fitted on PIVOTS and 17.10 says only the
   rolling half of the sweep can invalidate it. It has never been run.
   Section 5.
3. **A STALE LIDAR MOUNT YAW of 7 to 10 deg**, confirmed on nine drives and
   modelled nowhere in the sim. Real, unmodelled, free to fix - and measured
   at only +5% of deg/m in an open room and roughly nothing in a tight one.
   Fix it because it is a defect, not because it is the lever. Section 1.

---

## 1. THE LIDAR MOUNT YAW IS STALE - A CONFIRMED DEFECT, A MODEST LEVER

**Read section 3 before acting on this one.** The finding below is solid and
the sim models nothing like it, but when it was injected into the sim it cost
+5% of deg/m in an open room and about nothing in a tight one. It is worth
fixing because a frame error that nothing can observe will bite something else
later, not because it is what makes the tank drive worse.


`tank_yaw_align.json` stores **-5.33 deg** and `control_node_v2._odom` adds it
to every reported yaw. The statistic it was calibrated with is written in the
file: *"course-over-ground minus reported yaw"*. Applying that same statistic to
the drive logs - with the turn rate regressed out explicitly, so the intercept
is the value at w = 0 - says what is LEFT after the correction:

```
   drive                AUTO intercept        MANUAL intercept
   2026-08-23 17:07     +10.01 +- 0.25        +6.41 +- 0.55
   2026-08-23 20:26      +9.32 +- 0.36       +11.52 +- 0.72
   2026-08-23 23:35      -3.38 +- 0.30        -1.20 +- 0.39   <- mount tightened
   2026-08-24 01:45      -2.52 +- 0.30        -4.52 +- 0.47
   2026-08-24 19:33      +6.56 +- 0.42        +8.44 +- 0.29   <- drifted again
   2026-08-24 20:06         (short)           +9.99 +- 0.30
   2026-08-24 20:33      +7.48 +- 0.32        +9.64 +- 0.24
```

**The tank travels 7 to 10 degrees to the LEFT of the heading it reports**, and
it flips to -1 to -5 deg for exactly the three drives between the 2026-08-23
night mount tightening (19.5b) and the 2026-08-24 re-drift that 20.14 caught in
the tilt. Two tight clusters, 11 to 12 deg apart, switching at the two
documented mechanical events.

**`measure_yaw_align.py`'s docstring objects to this method**: *"The policy
cannot be used to measure this: it steers continuously, so there is never a long
enough straight segment."* Three things answer that objection:

- the turn rate is regressed out rather than filtered out, over 600 to 5000
  samples per drive, and the standard error is 0.2 to 0.7 deg
- **MANUAL and AUTO segments of the same drive agree.** Under the operator's own
  thumb the offset is the same, so it is not the policy steering
- the value is bimodal across nine drives and switches at the mount events

It still wants the bench confirmation. This project has killed five log
inferences with a bench measurement (15.9 killed three, 16.7 a fourth, 20.13 a
fifth) and this one should be treated the same way until `measure_yaw_align.py`
has been re-run. Note it is the SAME instrument, not a different one - only the
driving is closed-loop instead of open-loop.

**What it does.** The mount yaw rotates the sensor frame relative to the
chassis. `/cloud_registered` is unaffected, so the MAP stays correct; what moves
is everything derived from `yaw + yaw_off`: the 63-ray fan is cast 9 deg off the
chassis centreline, and the waypoint and goal bearings are rotated with it. The
policy points what it believes is its nose at the waypoint, the tank travels
9 deg to one side of that, and the bearing error regenerates continuously -
which is the steering floor in section 0, and it is CLAUDE.md 11.3 defect 4 word
for word: *"makes the tank drive at a constant angle to where it thinks it
points."*

19.7 item 2 predicted precisely this test and left it open: *"if the tank drives
at a constant angle to where it believes it points, `measure_yaw_align.py`
first."* It does.

**THE SIMULATOR MODELS NO SENSOR YAW ERROR AT ALL.** There is no such term
anywhere in `sim/`. `MECH_PULL_DEG_PER_M` is a yaw DISTURBANCE, which the policy
can see in its own pose; this is a frame ROTATION, which it structurally cannot.

---

## 2. THE REAL ROOM IS 2 TO 3 TIMES TIGHTER THAN ANY LEVEL-4 ROOM

Measured on the policy's own rays on both sides, so it is one instrument:

```
                                              SIM level 4     REAL 20:33
   nearest fan ray, median                       0.84 m         0.50 m
   nearest fan ray, p05                          0.35 m         0.33 m
   steps with something inside 0.6 m              25.9%          69.1%
   steps with something inside 1.0 m              61.2%          98.7%
   mean fan ray                                  2.03 m         1.48 m
   fraction of ALL fan rays under 1.0 m           14.7%          38.8%
```

The 20:33 drive ran down a **corridor**: 5.5 m of travel in x against 1.7 m of
spread in y, and the fan's left-plus-right lateral clearance reads a median
**1.65 m**. `world_gen` draws rooms from `ROOM_MIN_M` 3.0 to `ROOM_MAX_M` 7.5
with a partition and a 0.7 m doorway. The doorway is a one-off traversal; the
tank has never trained in a sustained tight passage.

---

## 3. WHAT EACH GAP ACTUALLY COSTS - CONTROLLED, IN THE SIM

Same policy, same seeds, level 4, only the named thing injected. `deg/m` is
rotation per metre of path, the number the drive logs report.

```
   injection                 deg/m   bump%   near p50   |bear|p50   |w| @ <15 deg
   baseline level 4           88.2    11.1     0.91 m       7.9        0.093
   mount yaw +9 deg           93.0    18.5     0.91 m       9.5        0.118
   bare corridor 1.65 m      100.2     0.0     0.75 m       5.7        0.065
   corridor + yaw 9 deg      108.3     0.0     0.75 m       8.8        0.094
   ----------------------------------------------------------------------------
   REAL 20:33 drive          132.0      -      0.50 m      28.2        0.440
```

The bare corridor is a weak proxy and it says so itself: with no furniture the
tank reads 0.75 m of clearance where the real drive read 0.50, and its "inside
0.6 m" share is 23% against the real 69%. So the same test was re-run with the
**full level-4 generator** - partition, wall clutter, alcove, thin legs - in
rooms shrunk to the real one's size:

```
   world                      deg/m  succ%  bump%  near p50   <0.6m  |bear|   |w|  |w|@<15
   rooms 3.0-7.5 as trained    90.7   96.2   11.5    0.88 m   25.3%    8.8  0.393   0.108
   rooms 1.6-3.5 TIGHT        266.2   82.5   28.6    0.47 m   75.9%   22.5  0.680   0.212
   tight + mount yaw 9 deg    268.1   79.4   26.5    0.49 m   72.1%   22.9  0.696   0.235
   ---------------------------------------------------------------------------------------
   REAL 20:33 drive           132.0      -      -    0.50 m   69.1%   28.2  0.750   0.440
```

**Shrinking the room reproduces the real sensing world almost exactly.**
Nearest ray 0.47 against 0.50, inside-0.6 m 75.9% against 69.1%, mean |w| 0.680
against 0.750, waypoint bearing 22.5 deg against 28.2. Four channels that were
all wrong in the open room land on the real numbers together, from one change.

And it closes **about half the steering floor**: `|w| @ <15 deg` goes 0.108 ->
0.212 against the real 0.440. The mount yaw adds 0.212 -> 0.235 on top and is
nearly free here - its effect is swamped by the room.

Three cautions, because this table is easy to over-read:

- **`deg/m` is NOT comparable across room sizes.** In a 2 m room the goals are
  close together, so a large share of every leg is the initial turn toward the
  next goal, and the ratio inflates. 266 deg/m does not mean the sim tank
  drives twice as badly as the real one; it means the legs are shorter. The
  statistics conditioned on bearing - `|w|`, `|w| @ <15 deg`, `|bear|` - are
  the comparable ones and they are the ones that landed.
- **the shape is wrong in both proxies.** The real room is 1.65 m wide and
  5.5 m long. The bare corridor had the right shape and no clutter; the tight
  rooms have the clutter and draw BOTH dimensions from 1.6-3.5, so many of
  them are closets rather than corridors. The two bracket the real room; the
  change to make is one NARROW dimension with the other left long.
- **success falls 96.2% -> 82.5% and touching rises 11.5% -> 28.6%.** In rooms
  the size of the one it drives in, the level-4 contact rate is not 13.5%. See
  section 5b.

**About half the steering floor is still unexplained** - 0.235 against the real
0.440 - and section 5 says where to look.

A separate controlled run on the pose lead:

```
   config              deg/m   |bear|p50   |w| @ <15 deg
   as trained           88.2       7.9         0.093
   pose lag 0           89.5       7.7         0.093
   pose LED 0.24 s      94.4      10.2         0.106
   pose LED 0.40 s      93.6       8.7         0.096
```

so the fan-versus-pose register error is **real but second order**, about +7% on
deg/m.

---

## 4. THE REGISTER ERROR: THE FAN AND THE POSE ARE IN DIFFERENT FRAMES

`POSE_LEAD_S` leads the pose the policy steers on but deliberately does not lead
the ray origin (`_lead_pose`'s docstring says why, and it is right about the
map). The consequence it does not mention is that in the SIMULATOR both are late
by a similar amount and therefore stay in register, while on the robot one is
led to about 0 ms and the other is not:

```
   |believed yaw - yaw the delivered frame was cast at|
      SIM     mean 2.3 deg   p50 0.5   p90  7.1   p99 21.8
      REAL    mean 9.7 deg   p50 8.5   p90 18.8   p99 30.8
```

93% of the real figure is the lead itself, not the raw pose's staleness. At
3.0 deg of fan spacing that is three rays of misalignment on the median step and
six at p90; above 1.5 rad/s of turn it reads 29.4 deg. It costs about 7% of
deg/m (section 3), so it is worth fixing and it is not the headline.

Related, and already flagged by `analyse_drive.py` section 4: the tank is
**OVER-LED**. Pose age at the policy measures -84 to -5 ms against the 40 to
400 ms the sim trains, i.e. fresher than anything in the training distribution.

---

## 5. WHAT IS STILL UNEXPLAINED, AND THE ONE BENCH TEST THAT WOULD SETTLE IT

The steering floor - 0.36 rad/s commanded with the waypoint dead ahead, 5.4x the
sim - survives every injection above. The remaining candidate is the one place
the sim's actuation model was never measured in the regime the policy lives in.

`S.STICTION_FRAC` 0.84 comes from 17.1: **five PIVOTS**, refereed by a
protractor, one command count delivering 84%. 17.10 is explicit that only the
ROLLING half of the sweep can invalidate the model:

> *Only its rolling half (A2) can invalidate the model, by separating stiction
> from a differential deadband.*

**Phase A2 has never been run.** And the policy lives exactly there: W_MAX
2.0 rad/s needs a wheel differential of 18 counts, so a 0.1 rad/s heading
correction is under 2 counts - inside the deadband 16.7 measured at 0.187 gain
with the wheels reaching 28% of command. If fine steering under-executes while
ROLLING by more than the 16% the sim models, the policy has to wind the command
up before anything moves, and that is a floor of exactly this shape.

```
   cd /mnt/ssd/Megatron
   /mnt/ssd/tank_venv/bin/python measure_steering_response.py --phase ca
```

Tracks ON THE FLOOR - stiction is a property of the motor under load, and
measuring it in the air measures a different machine.

Two smaller unmodelled things, recorded rather than acted on:

- **parked, the real fan is quiet** - p50 change 0.000 m and p90 0.025 m between
  consecutive scans - but it has a tail the sim has nothing like: 2.2% of rays
  move more than 0.25 m and 1.4% more than 0.5 m per scan, where the sim's noise
  is a 1.45 cm Gaussian that can never produce a 0.5 m jump. So the "the real
  fan is 4.6x jumpier frame to frame" figure from the first pass is **mostly the
  tighter world, not sensor noise** - the same motion against nearer geometry.
  Corrected here rather than left standing.
- rear sector validity is 0.90 to 0.99 on the robot against 0.95 in sim: no gap.

**ELIMINATED, cleanly:** the ray refresh rate. The robot refreshes the fan at
**11.7 Hz, p50 interval 80 ms**, against the sim's `RAY_HOLD_STEPS` 4 at 50 Hz =
12.5 Hz and 80 ms. Identical. The loop holds 50.0 Hz.

---

## 5b. MAKING LEVEL 4 PERFECT: THE THIN-OBJECT EXCUSE IS DEAD

21.7 item 5 has been open since 2026-08-24: level 4 misses the contact bar at
13.5% touching against 10%, and *"do NOT reach for more phase-1 iterations: the
run was converged from ~1800. Measure how much of it is `THIN_HIT_PROB`
first."*

Measured. Same policy, same seeds, only `S.THIN_HIT_PROB` changed - 0.25 is the
deployed sensor model (the real rosette grazes a 5 cm leg about one scan in
four), 1.00 makes every thin object visible on every single scan:

```
   THIN_HIT_PROB   level   eps   goals   touching%   success%
        0.25         4      38    125       10.5        92.1
        1.00         4      39    116       15.4        87.2
        0.25         3      39    127       10.3        92.3
        1.00         3      41    133        9.8        92.7
```

**Handing the policy perfect sight of every thin object does not reduce level-4
contact.** It goes the other way at level 4 and is flat at level 3, and neither
move is significant at 38 to 41 episodes per cell (about +-5 points). What this
rules out is a LARGE effect; it cannot rule out a point or two.

So the residual level-4 contact is **not** a sensing limit the policy is
helpless against. It is avoidable behaviour, which means it is worth training
for - and it also means the honest ceiling on level 4 is lower than 13.5% and
phase 1 has room left in it that more of the same iterations will not find,
because 21.1 shows the run flat from iteration 1800.

**But "perfect at level 4" is currently measuring the wrong level 4.** Section
3: in rooms the size of the one the tank actually drives in, the same policy
scores **82.5% success and 28.6% touching**, against 96.2% and 11.5% in the
3.0-7.5 m rooms it trains and is graded in. The 13.5% figure is a fact about
the room distribution as much as about the policy.

So the lever is not more iterations at level 4. It is making level 4 mean the
real task: **tighten the room distribution first, then grade, then train.**
Expect the starting numbers to look worse and the deployed driving to be
better. That is the trade this whole document argues for.

---

## 6. WHAT TO DO, IN ORDER

### On the robot, before any training - minutes, no GPU

1. **Secure the LiDAR mount mechanically and re-run `measure_yaw_align.py`.**
   Threadlock or a lock washer, not a fourth tightening - 20.14 already asked
   for this and the yaw is the second thing riding on that screw. The mount is
   now shown to move in YAW by 11 to 12 deg, not only in tilt. Re-run
   `measure_tilt.py` in the same session.
2. **`measure_steering_response.py --phase ca`, tracks on the floor.** Phase A2
   is the only unmeasured part of the actuation model and it is where the
   steering floor would live.
3. **Re-drive the same room and re-measure.** The course-minus-yaw intercept
   should come back near zero and `|w_cmd|` inside 5 deg of bearing should fall
   toward the sim's 0.07. If it does, the mount was most of it.

### In the simulator, before the next training run

4. **MAKE LEVEL 4 THE ROOM THE TANK ACTUALLY DRIVES IN.** This is the biggest
   measured lever and it is one constant. `ROOM_MIN_M` 3.0 never generates the
   corridor the tank drives in; draw ONE dimension narrow (about 1.4 to 2.5 m)
   and leave the other long, keeping every level-4 feature. Section 3 shows
   this alone lands four observation channels on the real numbers at once and
   closes half the steering floor.
   **Re-grade before retraining.** The same policy reads 82.5% success and
   28.6% touching there; that is the honest baseline the next run has to beat,
   and 13.5% never was.

5. **Randomise the sensor yaw.** This is the "what am I missing from the sim
   tank" answer. A per-episode constant applied to BOTH the ray-cast angles and
   `believed_pose`'s yaw - they come from the same sensor, so they must move
   together - and NOT to the map, because `/cloud_registered` is correct however
   the mount sits. Measured range is about +-12 deg, so `RAND_SENSOR_YAW_RAD =
   (-0.20, 0.20)`. `sim/tank_task.py` already has the right shape for this in
   `drift_yaw`, which is added to the believed yaw in `believed_pose()`; it
   needs a constant sibling that also rotates `self._angles` in `_scan()`.
   **Do this even after the mount is fixed.** A calibration measured once and
   stored will drift again - CLAUDE.md 12.2's rule, with five instances behind
   it and this is the sixth.
6. **Re-run BOTH gates before training.** 22.10 defect 4 and 14.7: the
   observation changed when the low channel went off and neither gate has been
   re-run since. `expert_gate.py`, then a 64-env 200-iteration sanity run.
7. Optionally reduce `POSE_LEAD_S` toward the 0.126 s that 23.5 and
   `analyse_drive.py` now agree on. It removes most of the register error in
   section 4 and moves the pose age back INTO the trained band instead of past
   it. Worth about 7% of deg/m, so do it, but not first.

### Not worth doing

- **Retraining to fix the overturning.** `model_3000` is the best policy this
  project has produced and it commands LESS yaw than the sim at large heading
  errors. The gap is in what it is being shown, not in what it learned.
- **Changing the reward.** 23.2 already records one reward attribution that was
  wrong, and the steering floor is not a reward shape: it is present at zero
  heading error, where every reward term is flat.
