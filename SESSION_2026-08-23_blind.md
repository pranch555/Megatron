# Handoff - session of 2026-08-23, night

`CLAUDE.md` section 19 is the full record. This is the short version and the
ordered next-action list.

Previous sessions today: `SESSION_2026-08-23.md` (the trained checkpoint) and
`SESSION_2026-08-23_driving.md` (the four heading defects). Both still stand.
Nothing here contradicts them.

---

## STATE: a real fault was found, measured, and fixed. Nothing has been driven since.

**The tank was structurally blind to anything tall within 0.29 m of the
sensor.** Not a policy problem, not a reward problem, not a calibration
problem. A single number in a YAML file in a different ROS workspace,
outside this repository and outside version control.

```
/mnt/ssd/tank_ros_ws/install/fast_lio/share/fast_lio/config/unilidar_l2.yaml
preprocess.blind:  0.3   ->   0.10
```

CLAUDE.md 11.6 points at `/mnt/ssd/fastlio_ws`. That path is **stale**.

---

## THE MEASUREMENT

`dump_near_field.py` (new), tank stationary, 18 cm box 20 to 30 cm ahead,
counting returns inside 0.30 m of SLANT range from the sensor:

| | `/unilidar/cloud` | `/cloud_registered` |
|---|---|---|
| blind 0.3, box at 0.15-0.25 m | 1127 | **0** |
| blind 0.3, box at 0.20-0.30 m | 3474 | 89, all at the boundary |
| blind 0.3, box at 0.30-0.40 m | 0 | 0 |
| **blind 0.10, box at 0.20-0.30 m** | **10014** | **9745** (97.3%) |
| blind 0.10, EMPTY room | **0** | **0** |

Zero, not "fewer". The box's own cells went from empty to a 99.3% match.
The deleted returns sat at **+0.150 to +0.207 m above the floor**, dead centre
of the 0.07 to 0.35 m sensing band.

The empty-room row is the control that made it safe to lower: **the tank does
not return off itself inside 30 cm**, so `blind` was protecting FAST-LIO from
nothing.

### Why it presented as "short goals fine, obstacles catastrophic"

`blind` cuts a SLANT range, so what it deletes depends on obstacle HEIGHT.
Sensor measured at 0.255 m up, floor first returning at 0.40 to 0.45 m:

| obstacle | physically visible from | blind 0.3 deleted out to |
|---|---|---|
| 7 cm | 0.29 to 0.33 m | 0.24 m |
| 18 cm | 0.11 to 0.13 m | 0.29 m |
| 22 cm | 0.05 to 0.06 m | 0.30 m |

For a short object it cost nothing. For a tall one it deleted everything from
0.13 m out to 0.29 m, inside the tank's own 0.208 m swept radius.

### The mechanism, which is worse than "could not see it"

```
  obstacle at 1.00 m    ray reads 1.00, painted normally
  closes to 0.35 m      ray reads 0.35
  closes to 0.28 m      DELETED. Ray now reads 3.00 m.
```

1. the ray jumps from 0.35 to 3.00 as the obstacle gets CLOSER
2. the cells it occupied at 0.4 to 1.0 m are now swept by a ray passing
   through them, so they are marked clear and decay at 0.80 per scan. The map
   forgets the obstacle while it is 28 cm from the bumper.
3. `SafetyConfig.stop_distance` 0.30 reads the same rays, so it never fires

Back off and the obstacle reappears at 0.35 m. **That is an oscillator driven
by the sensor**, and it is the first oscillation candidate to survive a bench
measurement. Four earlier ones did not (16.11 item 4).

---

## SECOND FINDING: the drifting mount tilt was a loose screw

Pranav tightened the LiDAR mount between two captures with nothing else
changed. Same live-IMU method, same topic:

| | loose | firm |
|---|---|---|
| mount tilt | 32.037 deg | **29.498 deg** |
| vs `tank_level_calib.json` (29.719) | 2.318 deg apart | **0.221 deg apart** |
| `/cloud_registered` floor, off level | 1.16, 1.19, 3.01, 3.78 deg | **0.19, 0.03 deg** |
| displacement at 3 m, vs a 28 cm band | 19.8 cm | **1.0 cm** |

**`tank_level_calib.json` IS NOT STALE.** It is correct to 0.22 deg and always
was. The mount was walking away from it. **Do NOT re-run `measure_tilt.py`** -
that instruction was issued during this session and is withdrawn by this
measurement.

CLAUDE.md 12.2 named this the fifth silent killer in August and fixed it
structurally with `floor_plane.py`. That fix is right and stays: it is what
let the tank drive while the mount wandered. But it was compensating, not
curing, and five sessions treated a loose screw as a calibration problem.

FAST-LIO restarted between the two runs, so it is a confounder for the
residual. It is not a confounder for the tilt, which moved 2.5 deg and landed
on the stored value.

---

## WHAT CHANGED

| where | what |
|---|---|
| ROS workspace, **not this repo** | `preprocess.blind` 0.3 -> 0.10 in the `install/` AND `src/` copies |
| `run_tank.sh` | `check_fastlio_blind()` preflight: greps every copy under `$FASTLIO_WS`, **refuses to arm the motors** above `BLIND_MAX` 0.15, warns and continues on a dry run |
| `dump_near_field.py` | new. No detection test, no verdict, no threshold. Prints a 2-D histogram of returns per cloud topic side by side |
| `CLAUDE.md` | section 19, and the header pointer now sends a new session to 19 first |
| hardware | LiDAR mount tightened |

Commits: `15413de`, `bc59c70`, `bba8acb`, `c4002f3`, `3567a57`, `a5f76b8`.
All pushed.

---

## WHAT IS **NOT** FIXED

> *"it thinks its turning a certain amount but it ends up being more than it
> has to"*

Section 17's heading chain, and `blind` is irrelevant to it.

- the pose is about **300 ms late**. That is FAST-LIO, it is physical, no
  config fixes it.
- **`model_1999` was trained BEFORE that was modelled.** The checkpoint is
  `2026-08-23_04-00-45`; the sim changes adding the pose lag, the
  proprioception lag, the deadband and the yaw-smoothness cost are 17.13's
  work, done after it. **It has never seen a lagged pose in training.**
- only the proprioception half is fixed on the robot: `--vel-source encoder`
  is default and confirmed live (`vsrc` reads `encoder` in the drive log).

---

## NEXT ACTIONS, IN ORDER

**1. Drive a 180 in the middle of an open floor, nothing within two metres.**

This is the whole point of the ordering. No obstacle, no near field, none of
tonight's fix in play.

- still overturns -> the heading loop, and the retrain is the answer
- turns cleanly -> `blind` was most of the story, and the retrain drops from
  urgent to merely worthwhile

Nobody has ever separated these two failure modes on this robot. The
difference between run 1 and run 2 is worth more than either alone.

**2. Then the cluttered goals**, same ones as before: something two feet
ahead, then one with a box in the way, then one needing a 180. Send the log.
It carries `vsrc` and `i2c` counters for the first time.

Expect contacts around thin obstacles regardless. `model_1999` is at 20.5%
touching on level 4, where chair and table legs switch on, and that is
substantially a sensor fact (`THIN_HIT_PROB` 0.25).

**3. The clear gate.** `SENSOR_DEAD_ZONE_M` 0.36 was never a measurement:
`sensor_fan.py:119` derives it as `0.3302/2 - 0.0575` off a chassis length
11.1 superseded. Measured worst case is 0.29 to 0.33 m. See the leak below,
which raises its priority.

**4. Retrain decision, after 1 and 2, not before.** Both gates are green
(17.11, 17.12) so nothing blocks it technically. Whether it is urgent depends
entirely on what run 1 shows.

---

## OPEN, AND ONE OF THEM IS NEW TONIGHT

1. **Lowering `blind` widened a leak, 6 cm to 22 cm.** Cells are PAINTED from
   0.20 m of the ROTATION CENTRE and cleared only from 0.36 m of the SENSOR.
   Different origins, so the trap is bearing-dependent: 0.217 m wide dead
   ahead, 0.102 m at the rear. With `blind` at 0.3 nothing existed inside
   0.30 m so the trap was 6 cm. **Do not put `blind` back**: an unseen
   obstacle is worse than a smear, and the empty room measured zero returns
   in there. But item 3 above is now "next", not "worth doing".
2. **`tank_yaw_align.json` (-5.33 deg) and `tank_lidar_offset.json` (0.0575 m)
   are unverified since the mount was tightened.** The tilt landing back on
   its calibrated value suggests the geometry returned to where it was
   calibrated rather than moving somewhere new. Watch item, not a blocker: if
   the tank drives at a constant angle to where it believes it points, run
   `measure_yaw_align.py` first.
3. **The I2C harness still needs reseating** (16.12c). `set_wheel_speeds` now
   verifies by read-back, which compensates for a glitching harness but does
   not repair one. Do not read a clean drive as proof it is fixed.
4. **The ~6 Hz, ~115 ms loop stall is undiagnosed** (17.7). Not replans: those
   are FASTER than average. Needs one instrumented run.
5. A `SENSOR_DEAD_ZONE_M` analysis was running when this was written and had
   not reported.

---

## TRAPS FOR THE NEXT SESSION

- **`blind` lives outside version control.** A fresh Jetson, a clean checkout,
  or a `colcon build` copying `src/` over `install/` silently restores 0.3.
  `run_tank.sh` now catches it. If you ever see the tank drive into things
  directly ahead again, check this before anything else.
- **Dead ahead is ray 24, not ray 0.** Ray 0 is the right flank at -73.5 deg.
  Anyone working from pre-2026-08-20 notes reads the wrong ray and concludes
  the sensor is broken.
- **"10 cm in front of the tank" is 0.145 m from the SENSOR and 0.2025 m from
  the ROTATION CENTRE**, and `ray_extractor.SELF_RADIUS` is 0.20. It clears by
  **2.5 mm**. State which origin any near-field claim is measured from.
- **Do not re-run `measure_tilt.py`** on the strength of CLAUDE.md 12.2. See
  the second finding above.
- **`dump_near_field.py` takes topic ROLES as flags**, `--sensor-topics` and
  `--world-topics`. The two chains are opposite: a world-frame cloud must have
  the sensor pose subtracted and a sensor-frame cloud must not. A substring
  match on the topic name was the first version and a remap would have broken
  it silently.

---

## THE TWO LESSONS WORTH KEEPING

> **A value your software depends on and cannot read is not a configuration,
> it is an unverifiable assumption.** Either read it at startup and refuse, or
> accept that it will be wrong one day with nothing connecting the symptom to
> the cause.

> **When three instrumented tests in a row disagree with the operator, stop
> writing tests.** Three versions of `measure_dead_zone.py` produced confident
> wrong answers in one evening. The fourth tool had no verdict at all, printed
> the raw distribution, and got the answer on its first clean run.

Pranav has now been right from driving the robot four separate times against a
log inference or a stored constant: the deadband (17.1), the coast (16.1), the
carpet yaw gain (16.7), and the near field. **A drive log tells you something
is wrong. Only a bench measurement tells you what.**
