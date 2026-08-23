# COAST_HANDOFF.md - read this on the Jetson before the retrain

Written 2026-08-22 on the Mac, for a session ON THE JETSON. It supersedes
CLAUDE.md 15.9 ("the chassis coasts 0.164 m, the tank skids 2.1x") until the
measurement below is done. **Do not launch the Colab retrain until it is.**

## 1. What is in question, in one paragraph

The sim's stopping distance was raised from 0.079 m (what the ENCODERS
measured, three runs, 2.6% spread) to 0.164 m (what the FAST-LIO POSE
measured, three runs, 55% spread) on the theory that the tank skids as it
stops. `FALL_TAU_S` went 0.195 -> 0.4556 on that basis, the expert gate and
the sanity run were re-passed on it, and the retrain was declared cleared.
Pranav pointed out the drives were on CARPET, where a tracked vehicle does
not slide, and that the LiDAR is not firmly mounted. Both points hold up:

- To coast 0.164 m from 0.33 m/s the chassis would need track-to-carpet
  friction of about **0.02**, which is ice. A freely sliding object on
  carpet at that speed stops in about 1 cm.
- In the 2026-08-21 carpet drive logs, the pose reports 16-22 cm of "coast"
  at real stops where the encoders read 5-6 cm, **with 10 cm of it sideways
  and 6 deg of yaw creep after the wheels had provably stopped**. A tank
  does not slide sideways on carpet. That is the estimator ringing at the
  jerk, and a loose mount makes it worse. The mount tilt already drifted
  29.7 -> 33.9 deg between calibrations (CLAUDE.md 12.2), so it moves.
- On 2026-08-22, FAST-LIO reported **2,221 metres** of travel on a 60 cm run.

If the pose was the liar, the sim currently brakes twice as early as the
real tank and a policy trained on it will be wrong in the opposite direction
from the one 15.9 diagnosed. The fix is a tape measure.

## 2. The instrument: `measure_coast_3way.py`

One stop, three instruments, tape as referee. Per run it drives forward at
full speed, cuts the command, records encoders at 100 Hz and every FAST-LIO
pose through a 2.5 s coast, then asks for the tape reading. It prints, per
run and averaged:

```
                        TAPE   ENCODERS    POSE
  before the cut           -     xx.x c   xx.x c
  total distance        xx.x c   xx.x c   xx.x c
  coast after the cut    x.x c    x.x c   xx.x c
```

**The three runs drive DIFFERENT distances (1.2 / 2.0 / 2.8 s) on purpose.**
The one valid run so far read tape 60.0 cm against encoders 56.3 cm. That
3.7 cm is EITHER a 6.6% encoder scale error OR 3.7 cm of skid, and one run
cannot tell: a scale error grows with distance driven, a skid does not.
Across runs of different lengths a straight-line fit separates them,

    tape_total = scale x encoder_distance_before_cut + CHASSIS COAST

and the script prints both. The intercept is the answer with the scale
question removed. Verified here on a simulated board: recovers a planted
scale of 1.066 to within 0.02 and the coast to within 1.2 cm with +/-5 mm
of tape noise. Real tape noise is more like +/-1 cm, so expect +/-3% on the
scale and +/-2 cm on the coast from three runs; `--runs 6` halves that.

## 3. What went wrong in the two attempts so far - read before running

### 3a. The motor board drops and truncates I2C block writes

With the bus to itself (the script checks), on battery 11.36 V:

| | what the board did | how it showed |
|---|---|---|
| zero-speed write lost | tank drove at full speed through the whole 2.5 s coast | `wheels stopped nan`, 88 cm "coast" |
| drive write lost | tank never started | `0.00 rad/s` |
| drive write TRUNCATED | only channel 0 (RIGHT track) got the command, left got nothing | tank pivoted ~170 deg about its left track |

The speed command is one 4-byte block `[right, left, 0, 0]` to register
0x33; the truncation case is the first byte landing and the rest not.
`smbus2` raised nothing, so the board ACKed and did not apply.

Why this never bit before: the control node rewrites its command every
20 ms, so a lost write self-heals before anyone notices. Single-shot
scripts (`measure_fall_tau.py`, `characterize.py`, this one) are exposed,
and `measure_fall_tau.py` got 3 clean runs out of 3 on 2026-08-21 at
11.58 V - so either the drop rate is voltage dependent or it got lucky.

The script now repeats every speed write three times 4 ms apart, checks
from the encoders that BOTH tracks started and that the wheels are decaying
after the cut, and marks a run INVALID (not scored, no tape prompt) if the
board still did not obey. Verified on a simulated board dropping 40% and
truncating 20% of writes: every run was either correctly scored or INVALID,
none was scored wrong.

**Deployment consequence, not yet fixed:** `MotorBridge.stop()` and the
node's `finally: self.act.stop()` are single-shot. A lost write there means
the tank keeps driving after the node exits. Harden `stop()` (repeat, then
verify from the encoders that the wheels are decaying) before the next
armed drive. Not done in this session because it was not asked for.

First thing to do about the drops themselves: **charge the battery**. Good
sessions were at 11.58-11.65 V; this one was 11.36 V. If the drops persist
at full charge, the 400 kHz bus speed and the I2C wiring are next.

### 3b. FAST-LIO was diverged

2,221 m on a 60 cm run, yaw swinging 59 deg. The script now flags a run's
pose as DIVERGED (a jump over 0.5 m between messages, or over 50 m from the
start), excludes it from that run's verdict and says so. The tape vs
encoder comparison does not need the pose. **Restart FAST-LIO before the
session** and again if you see the flag; it does not recover on its own.

### 3c. Things that looked like problems and are not

- "After run 1 it went very slightly left": `MECH_PULL_DEG_PER_M` 1.9 deg
  per metre leftward, measured at bring-up, expected.
- The first attempt's "tape agrees with ENCODERS" verdict was a comparison
  of total drive distances on runs where the coast never happened. Ignore
  it.

## 4. Procedure

```
cd /mnt/ssd/Megatron
git pull
```

Charge the battery. If `run_tank.sh` is up, Ctrl-C it (the node owns the
board; the script refuses to run while anything else has /dev/i2c-7 open
and names the process). Then, LiDAR FIRST (CLAUDE.md 11.5):

Terminal 1:
```
source /mnt/ssd/tank_ros_ws/tank_env.sh
cd /mnt/ssd/Megatron
ros2 launch /mnt/ssd/Megatron/lidar_headless.launch.py
```

Terminal 2, once the L2 is streaming:
```
source /mnt/ssd/tank_ros_ws/tank_env.sh
cd /mnt/ssd/Megatron
ros2 launch fast_lio mapping.launch.py config_file:=unilidar_l2.yaml
```
Wait for "IMU Initial Done" with the tank still.

Terminal 3:
```
source /mnt/ssd/tank_ros_ws/tank_env.sh
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python measure_coast_3way.py
```

Per run: tape mark on the floor at the **REAR EDGE** of the chassis, same
carpet, 1.5 m clear ahead, hands off, Enter, then type the mark-to-rear-edge
distance in cm when asked (plain number, no "cm"). Three runs, ~3 minutes.
Output also lands in `tank_coast_3way.json`. `--no-pose` runs without
FAST-LIO if it will not come up; the decisive comparison is tape vs encoders.

## 5. How to read the result and what to change

The block at the end that matters:

```
  FIT over the different drive lengths:
     encoder scale  s.sss
     CHASSIS COAST  xx.x cm   (rms residual x.x cm)
     encoder coast  xx.x cm   at that scale
```

| CHASSIS COAST | meaning | action |
|---|---|---|
| **about 8 cm** (6-11) | no skid; the 0.164 m was the pose | in `sim/tank_spec_sim.py`: `FALL_TAU_S = FALL_TAU_S_WHEELS` (0.195) and `STOPPING_DISTANCE_M` = the measured coast. Update the comment block above them (it currently argues the opposite). `safety.py` `stop_distance` can go back to 0.25 or stay at 0.30 as margin. Then re-run the gates: `./gpu_python.sh expert_gate.py --num_envs 64 --episodes 64` and `./gpu_python.sh train_v2.py --num_envs 64 --max_iterations 200`, commit, push, THEN Colab. |
| **about 16 cm** (14+) | the skid is real | leave `tank_spec_sim.py` alone; the retrain is cleared as CLAUDE.md 15.9 says. Then explain the carpet. |
| **11-14 cm** | ambiguous at three runs | `--runs 6`, and check the rms residual: over 2 cm means a bad tape reading in the set. |

If the **encoder scale** comes out more than 3% from 1.000, that is a
separate calibration finding: the 0.02743 m rolling radius (2.0 in
sprocket plus half a belt) is off by that factor, every encoder distance
and every encoder-derived speed (`--vel-from-wheels`, and wherever
`MAX_BODY_SPEED_MS` 0.36 came from) is off with it, and the sim's
`WHEEL_RADIUS_M` / `counts_per_rev` pairing in `tank_hw_config.json` needs
the same factor. Record it; decide separately; do not fold it into the
coast change silently.

Whichever way it goes, write the numbers into CLAUDE.md as a section 15.12
with the table, the same way 15.9 recorded the measurement it is correcting.

## 6. Where the evidence lives

- `logs/drive_v3_2026-08-21_13-11-06.jsonl` - the two carpet stops at
  t=57 s and t=180 s (pose 16.5 / 22 cm, encoders 4.8 / 6.0 cm, 9.5 cm
  sideways, yaw creep after wheel stop). The analysis was a 40-line numpy
  script over the `step` rows; easy to redo.
- `tank_fall_tau.json` - the encoder coast, 0.0792 / 0.0777 / 0.0797 m.
- `sim/tank_spec_sim.py` lines ~110-165 - the argument for 0.164, as it
  stood. Read it before rewriting it; the "parked tank reads 12 mm" defence
  is true and answers the wrong noise (static jitter, not the transient at
  the jerk).
- Commits: `5e8add7` first version of the script, `f1734de` obeyed-command
  checks, and the one carrying this file.

## 7. THE MULTI-STOP TEST - the fallback that needs no pushing

Use this if `measure_encoder_scale.py` reports that the tracks will not turn
even with the motors released (a non-backdrivable gearbox). It answers the
same question using only the motors.

**The idea.** The tape reads about 3 cm more than the encoders account for on
every run. Either the encoder scale is a few per cent off, or every STOP
loses about 3 cm to skid. So:

    drive the same distance, but stop 4 times instead of once.

A scale error does not care how many times you stopped. Skid is charged per
stop. Four stops would put the tape 9 cm further along than one stop over the
same encoder distance, which is unmissable against 1 cm of tape noise.

**The runs.** Four of them, so the number of stops varies independently of
the distance driven (otherwise the two are collinear and the fit is no better
than the one that already disagreed with itself):

| run | drive | stops | roughly |
|---|---|---|---|
| A | 2.8 s in one go | 1 | 103 cm |
| B | 0.7 s x 4, 1.0 s still between | 4 | 127 cm |
| C | 1.2 s in one go | 1 | 49 cm |
| D | 0.3 s x 4, 1.0 s still between | 4 | 73 cm |

0.3 s is five rise time constants at cmd 40, so even the short segments reach
full speed and every stop is from the same speed. Wait a full second between
segments: the wheels take 0.55 s to stop.

Tape mark at the rear edge, measure at the end of the whole run, and record
the encoder total. Then fit

    tape_total = scale x encoder_total + n_stops x skid

Predictions, so it is clear what a result looks like:

| | A | B | C | D |
|---|---|---|---|---|
| if scale 1.000 and skid 3 cm | 106 | 139 | 52 | 85 |
| if scale 1.048 and skid 0 | 108 | 133 | 51 | 77 |

The two 4-stop runs separate the models by 6 to 8 cm. That is the measurement.

Not scripted yet - `measure_coast_3way.run_once` already does one
drive-and-cut with the write repetition and the per-track obeyed check, so
this is a loop around it plus a tape prompt.

## 8. If you would rather not spend more bench time

The six runs already in hand give **chassis coast 10.2 +/- 1.1 cm**
(combined fit, scale 1.015 +/- 0.015, rms 0.8 cm). Taking 10.2 cm and
setting `FALL_TAU_S = 0.283` is defensible and is 6x closer to the truth
than the 16.4 cm in the sim now. Record the uncertainty next to it, per the
CLAUDE.md 13.6b rule, so the next person knows it is a fitted number with a
1 cm error bar and not a measurement.

The whole reason to spend the extra half hour is that adopting 0.164 m on
thin evidence is exactly what caused this, and doing the same thing again
with a different number would not be an improvement.
