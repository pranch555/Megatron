# Handoff - the 2026-08-23 driving session

Full record: `CLAUDE.md` section 17. This is the short version.

## What was asked

`model_1999` drove. Obstacle avoidance and the map are GOOD and were left
alone, on instruction. The driving was unchanged: the tank moves a few inches
and rotates, a lot; a goal 1 to 2 ft straight ahead is perfect; an obstacle or
a 180 makes it overshoot, go the wrong way, and never recover. Asked for a
reward change and a policy-output change, and asked whether the map/console
lag is causing the over-rotation.

## The answer to the lag question: YES, and it is worse than the console shows

```
   FAST-LIO estimator lag ~218 ms          console YES   policy YES
   odom sampling 0-410 ms (median 40)      console YES   policy YES
   two unsynchronised 10 Hz display stages console YES   policy no
   ------------------------------------------------------------
   pose age              console 420-830 ms      policy ~300 ms
```

**70 to 75% of the lag on the screen is lag the policy is also flying on.**

## The defects. Four suspects, three survived; the fourth shrank at the bench

1. **`obs[14]`, the tank's own yaw rate, is a FICTION on the robot.**
   `BridgeActuator.wheel_speeds()` returns a first-order model of the last
   COMMAND; the encoder read beside it says "telemetry only, never fed
   forward". And `YAW_GAIN * TRACK_WIDTH / WHEEL_RADIUS = 0.986`, so it is a
   0.986x echo of the command **by construction** and cannot disagree with it
   about anything. Measured: it says 1.3-1.5 rad/s while the chassis does
   0.25-1.05, and it LEADS the chassis by 263-386 ms. In the sim that slot was
   the exact instantaneous truth. **The policy trained with perfect
   proprioception and deploys with none.**
2. **The pose was never late in simulation.** Drift only, worth 0.63 deg of
   yaw over a whole episode. On the robot it is ~300 ms late. A heading
   estimate `tau` old under-reads a turn by `w * tau`: 34 deg at W_MAX.
3. **A motor deadband, but a MINOR one - this was overstated at first and
   the bench corrected it.** Measured at the chassis with a protractor:
   two board counts and up deliver 98-103%, one count delivers 84%. The
   original claim - 28% across two counts, "the bottom 16% of the steering
   range is dead" - came from a single `characterize.py` row that derives an
   effective track width **+40% off every other row in its own table**, off a
   4.3 degree rotation. Today's rotations were 70-105 degrees, five trials,
   two agreeing instruments. The sim now models 84% at one count, and the
   randomised range CONTAINS the measurement where the old one excluded it.
   **Not one of the reasons the tank cannot hold a heading.**
4. **The runtime decimated by CALL COUNT.** Measured loop p95 41-122 ms, max
   363, so one decision was held 160-450 ms against a trained 80, on up to
   19.5% of decisions, with the board holding its last command throughout.

Together: ~450 ms of phase error round a heading loop with no real rate
feedback. Measured overshoot 25-50 deg median, p90 85-165, worst 214; the tank
turns 131-494 deg per metre and nets 0.19-1.07 m per drive. **That is
"rotating in place with translation as a by-product", in numbers.**

## Fixed

**Sim** (all randomised, all with dedicated test groups that assert LATENESS,
not mere difference): motor deadband `_stiction()`, two-point fit to the
measured table; pose lag ring 40-400 ms; proprioception lag 100-240 ms at gain
0.79-1.01; `W_YAW_RATE` the `|dw/dt|` smoothness term.

**Robot**: `--vel-source encoder` (new default) using
`read_wheel_speeds_windowed(0.15)`, with fallback to the model and `vsrc`
logged every step; `TankPolicyV3.step(dt=)` decimating on wall time with a
dt-rescaled EMA; `odom_max_age` 0.15 -> 0.45.

**`W_YAW_RATE = -0.15` was MEASURED, not chosen:** expert 1.80% of reward
mass, random 4.71%, expert net reward +0.177 with it against +0.175 without.
Not inert (13x `action_rate`), discriminates 2.6x, does not re-rank good
driving. If wobble survives, raise it to -0.25 (measured 2.96/7.61%) before
inventing a fourth form.

## The output-space question: DO NOT change it

A two-motor tank has exactly two controls; per-track output is a change of
basis, not more authority, and it is a WORSE basis. Same Gaussian noise:
`(v,w)` gives 0.300 rad/s of heading disturbance, per-track gives 0.447, and
"drive straight" stops being one coordinate at zero and becomes a diagonal a
diagonal Gaussian cannot express. **The reason the tank does not do what the
policy asks is the four defects above, not the parameterisation.** If more
authority is wanted later, the lever is the 12.5 Hz decision rate.

## Three hypotheses TESTED AND REJECTED - do not re-chase

- **No yaw-gain mismatch.** Held-command pivots deliver 0.92-0.98 of command
  over five drives. Confirms the 16.7 bench result independently.
- **Replans do NOT cause the loop stalls** (contra 15.8). Replan steps are
  FASTER in every log. The real stalls recur at ~6 Hz, cost ~115 ms and eat
  36-45% of wall time. Undiagnosed - needs one instrumented run.
- **No I2C truncation visible.** 16.12c predicts an ASYMMETRIC failure; the
  dead reads are symmetric and are the board batching its registers. Note
  these drives predate the retry fix and carry no `i2c` counters, so it is
  unsupported, not ruled out.

## New file

`measure_steering_response.py`. **Phase C is the one to run** and it is
Pranav's idea, which is better than the two I wrote first: command a known
pivot, measure the angle with a protractor. It measures the CHASSIS rather
than the wheels, and the gap between those is exactly the track slip no
instrument here can see. Every other instrument on this robot has been caught
lying; a tape measure has not (16.1).

The verdict separates three faults that need three different fixes:
rate-dependent shortfall = DEADBAND (STICTION_FRAC); uniform with the encoders
agreeing = GAIN error (YAW_GAIN / track width); uniform with them disagreeing
= TRACK SLIP (nothing models it). The first version called a uniform 55%
shortfall a deadband, which is the wrong fault with the wrong fix behind it.
`tests/test_steering_response.py` pins all four verdicts.

Phase A (wheel-level deadband sweep) and B (loop-delay cross-correlation) are
still there behind `--phase ca` and `--phase cab`.

## Verified

All 5 `sim/tests`, `run_all_tests.py` 9/9, `verify_fixlists.py` **77/77** (13
new behavioural checks), `test_runtime_v3` + new time-aware group,
`test_runtime_v2` 26/26, `test_retrain_fixes`, `test_map_hygiene`,
`test_floor_plane`, `test_waypoint_bearing`.

The runtime parity contract MOVED deliberately: `test_runtime_v3` now feeds
the deployment twin `believed_pose()` / `believed_vel()`, because the runtime
applies no delay of its own - on the robot the delay is physical, and the sim
has to manufacture it.

**Expert gate re-run in full on the new dynamics: PASSED.** Path ratio
0.886-0.937 at every level (was 0.861-0.905), levels 0 and 1 at 100%, so the
waypoint stream is sound. The degradation that did appear is the one the
changes predict and it VALIDATES them: the scripted follower's yaw sign
changes per metre went 0.99 -> 2.47 at level 0 and 1.36 -> 2.67 at level 1.
**A hand-tuned reflex now wobbles in a simulator that did not make it wobble
yesterday** - that is the hardware behaviour, reproduced. The trained policy
has `W_YAW_RATE` paying it to do better; the expert does not.

**64-env sanity run: PASSED**, 200 iterations. Every 13.8 criterion holds and
several land ahead of the reference: `action_oob` decayed below 0.05 by
iteration 12 (reference 20-40), `arrival` nonzero from 14, goals/episode 1.66
at the top of the 1.33-1.67 band, mean reward **+16.3** against a reference of
-7 to +6, no NaN, not parked. The one number below reference is `mean_level`
2.11 against 2.72-2.92, and it should be: the curriculum promotes on goals and
demotes on contact, the tank is harder to steer now, and it was still rising
linearly at the cutoff (1.49 / 1.72 / 1.99 at 170 / 180 / 190). A FLAT
mean_level at 4096 envs would be the worry; a lower one is not.

**BOTH GATES ARE GREEN. The retrain is cleared** - and push to GitHub before
starting it, or Colab trains yesterday's simulator.

**Nothing has been run on hardware. Nothing has been trained.**

## Next, in order - the first three are BENCH, not training

1. `measure_steering_response.py`, tracks ON THE FLOOR. Five minutes, no ROS,
   five pivots you measure with a protractor.
2. Bench with `--vel-source encoder`: confirm `vsrc` reads `encoder` and that
   `w` follows the wheels when you turn the tank by hand. **This one needs no
   retrain** - `model_1999` trained on TRUE `w`, and the encoders are far
   closer to true than the command model.
3. A short armed drive, same goals. Send the log: it carries `vsrc` and `i2c`
   for the first time.
4. Then retrain: both gates are ALREADY green, so this is the full 4096-env
   2000-iteration Colab run. Push first.
5. Instrument the loop to find the ~6 Hz stall.

Do 1 to 3 before 4. The retrain is 15-30 h of Colab and three of the four
defects are fixed on the ROBOT, not in the policy.
