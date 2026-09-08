# HANDOFF - measure how close the D455 can actually see, on the tank
# 2026-09-07

**This is ONE self-contained bench task.** It needs an operator, a flat wall
and a tape measure. It does not need the sim, the policy, training, or any of
the gimbal work happening in parallel. Nothing here touches a motor.

Read section 1 before touching anything, then section 3 is the procedure.

---

## 0. WHAT THIS IS AND WHY IT BLOCKS THE RETRAIN

Every stereo depth camera is blind closer than some distance, because up close
the two lenses see views too different to match. **Nobody has ever measured
that distance on this robot.** The number in the code is `0.52`, and it is a
spec sheet.

It is not a harmless default. It is a TRAINING constant:

```
   colour_fusion.MIN_RANGE_M = 0.52          <- the source of truth
   sim/camera_sim.CAM_MIN_RANGE_M            <- reads it
   sim/camera_sim.RAND_CAM_MIN_RANGE_M = (0.52, 0.65)
```

That last line is the problem. The randomisation uses the spec figure as its
**floor**, so if the real camera sees nearer than 0.52 m then reality sits
**outside the range the policy trains on**. That is the exact failure CLAUDE.md
17.1 records for `RAND_STICTION_FRAC`, which excluded a measured 0.84 and had
to be widened:

> a randomisation that excludes reality trains the policy against a machine
> that does not exist

**There is already evidence it is wrong.** A quick uncontrolled look on
2026-09-07 (camera pointed at whatever happened to be in front of it, 30
frames at 848x480) returned depth at the 1st percentile of **0.469 m** and the
0.1st percentile of **0.416 m**, both nearer than 0.52. That is a hint and not
a measurement, because the scene was not controlled and the very low
percentiles are probably noise. **This bench is what turns it into a number.**

What it buys: the constant also sets the floor blind disc,
`sqrt(min_range^2 - lens_height^2)`. At 0.52 m and a 0.4064 m lens that is a
**32 cm** disc around the camera in which the floor is invisible. At 0.45 m it
would be **19 cm**. That difference is entirely inside the near field where
this tank gets stuck, which is the whole reason the camera is on it.

---

## 1. THE MACHINES, AND THEIR STATE RIGHT NOW

Two boxes. Get this wrong and you will spend an hour confused.

| | where | how |
|---|---|---|
| **the CAMERA** (D455) | **Jetson** | `ssh jetson1@100.91.139.105`, repo `/mnt/ssd/Megatron`, python `/mnt/ssd/tank_venv/bin/python` |
| **the GIMBAL** (ESP32) | **Pi** | `ssh ras1@100.127.194.60`, port **`/dev/ttyAMA0`** (GPIO UART, NOT USB), bench dir `~/megatron_bench` |

Things already done for you on 2026-09-07, so do not redo them:

- The D455 is plugged into the Jetson and free. Nothing is running against it.
- **Waveshare's `ugv_rpi/app.py` is stopped and its `@reboot` cron line is
  commented out.** It used to hold `/dev/ttyAMA0` exclusively. If a reboot
  happens it will NOT come back. Jupyter's autostart is untouched.
- The gimbal is **calibrated**: `tank_gimbal_calib.json` exists on the Pi, the
  Jetson and in the repo. Signs were confirmed by a human, so a commanded
  tilt of +25 really does point the camera DOWN by 25 degrees.
- `pyserial` is installed in `/mnt/ssd/tank_venv` on the Jetson.

**Every usage line in this repo says `--port /dev/ttyUSB0` for the gimbal and
that is wrong for this robot.** There is no USB serial device on either
machine. It is `/dev/ttyAMA0` on the Pi.

---

## 2. SET THE TILT PRECISELY - do not eyeball it

`measure_near_field.py` asks you for the gimbal's tilt below horizontal, and
the whole second table is meaningless if that number is wrong. Set it from the
Pi and read it back:

```
ssh ras1@100.127.194.60
cd ~/megatron_bench
python3 set_tilt.py 0        # level
python3 set_tilt.py 30       # 30 degrees BELOW horizontal
```

It prints `commanded tilt +30.00   read back +29.87`. **Type the READ BACK
number into `measure_near_field.py`, not the commanded one.** The servo stops
a fraction short and there is about 1.0 degree of backlash, both measured.

Tilt is DOWN-POSITIVE here. A positive number lowers the view. (Note
`box_inspect.py` uses the opposite convention, up-positive. That is deliberate
and documented in `gimbal.py`'s header; you will not meet it in this task.)

---

## 3. THE PROCEDURE

Park the tank on the floor facing a flat wall, with nothing else in the
camera's view. No ROS, no FAST-LIO, no control node.

```
ssh jetson1@100.91.139.105
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python measure_near_field.py
```

It asks two things first:

**"which face are you driving into the wall, front or rear"** - answer
whichever end actually points at the wall. This is NOT cosmetic. The camera
sits 0.0889 m behind the rear face and 0.2159 m behind the front one, so a
wrong answer biases **every row by 12.7 cm**, which is larger than the effect
being measured.

**"gimbal tilt below horizontal, in degrees"** - the read-back from section 2.

Then it walks you through 1.50, 1.20, 1.00, 0.80, 0.60, 0.50, 0.40, 0.30,
0.25, 0.20, 0.15 and 0.10 m, measured as **ground distance from the bumper to
the wall**. Enter to sample, `s` to skip, `q` to stop.

**Run it twice: once at tilt 0, once at about 30 degrees down.** The tilted
table is the one that decides whether the camera can help when the tank is
boxed in, because tilting down buys back near field for free (a spot 0.30 m
ahead on the floor is 0.50 m away along the beam at 45 degrees).

### The rows that matter

**0.60 m and below.** That is where the blind point lives. But take at least
one far row, 1.00 m, as a **control**: if the camera reads roughly the right
distance there, the whole table is trustworthy. If it does not, stop and say
so, because something else is wrong and the near-field rows will not mean
anything.

### Two traps

- **With the gimbal tilted down the image centre often lands on the FLOOR, not
  the wall.** The script prints a `hits` column saying `wall` or `FLOOR` per
  row. A table that mixes them is two different experiments in one grid and
  cannot be read as one.
- The script prints a table and **has no verdict in it, on purpose**. CLAUDE.md
  19.3: three instrumented versions of a near-field tool produced confident
  wrong answers in one evening on this project, and the one that got it right
  had no threshold in it at all. Do not add one. Print the numbers, let a
  human look.

---

## 4. WHAT TO DO WITH THE ANSWER

The number you want is the **ground distance at which the centre depth goes to
0**, and the beam range that corresponds to, at each tilt. The script prints
`the centre went blank at: ... m of ground distance`.

If the measured minimum beam range differs from 0.52, **three files move
together** and `verify_fixlists` pins them so you cannot move one alone:

```
colour_fusion.py:158        MIN_RANGE_M = 0.52        <- the source
gimbal.py:137               MIN_RANGE_M = 0.52        <- pinned by 30G.3
box_inspect.py:171          min_range_m: float = 0.52 <- pinned by check 29
```

Everything else is derived and follows for free: `camera_channel`,
`sim/camera_sim.CAM_MIN_RANGE_M`, both `FLOOR_BLIND_DISC_M`s and
`gimbal.NEAR_FIELD_BLIND_M`.

**And then the randomisation has to be reconsidered, which is the actual point
of the exercise.** `sim/camera_sim.RAND_CAM_MIN_RANGE_M` is currently
`(CAM_MIN_RANGE_M, 1.25 * CAM_MIN_RANGE_M)`, i.e. the spec value as the FLOOR.
If the truth is nearer than the spec, that construction is wrong in shape and
not just in value: the range must CONTAIN the measurement, not start at it.
`verify_fixlists` 30SC.12 is the check that enforces "every range contains its
spec value" and it will need updating with the new value.

Record the table, with the tilt beside it, next to `SENSOR_DEAD_ZONE_M`. A
near-field number with no tilt beside it is not a measurement of anything.

---

## 5. WHAT NOT TO DO

- **Do not change `SENSOR_DEAD_ZONE_M` (0.36).** Different sensor, different
  job: that is the LiDAR's gate on claiming free space, and CLAUDE.md 20.25
  explains why it is constantly confused with this one. It has nothing to do
  with the camera.
- **Do not restart `ugv_rpi/app.py`.** It takes `/dev/ttyAMA0` exclusively and
  the gimbal work needs that port.
- **Do not "fix" the 0.52 on the strength of the 0.469 hint in section 0.**
  That reading came from an uncontrolled scene. Five separate hypotheses on
  this project have been killed by a bench measurement after a plausible story
  fitted perfectly (CLAUDE.md 15.9 killed three, 16.7 a fourth, 20.13 a
  fifth). Measure it.
- **Do not run this at the same time as anything else that opens the camera.**
  The D455 is exclusive; a second opener fails with an unhelpful error.

---

## 6. CONTEXT YOU MIGHT WANT, AND WHERE IT IS

- `measure_near_field.py`'s own docstring is the authority on the procedure
  and carries the slant-range derivation. It had a 25% error in its `beam m`
  column that was fixed on 2026-09-04 before anyone ran it; the fix is
  described in CLAUDE.md 27.6.
- `HANDOFF_GIMBAL.md` section 2.2 is why raising the camera to about 0.52 m is
  wanted, and it interacts with this measurement: at a lens height at or above
  the minimum range the floor blind disc **vanishes entirely**. So the value
  you measure decides how high the camera has to go.
- The camera is at **0.4064 m** today. There is separate work in flight to
  randomise that height in training so it can be raised later without a
  retrain; it does not block or depend on this task.

**Nothing in this task has been run. The camera has never been walked into a
wall on this robot.**
