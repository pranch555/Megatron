# TANK_SPEC.md - the real robot, measured

Every property of the physical tank that the simulator needs. Rebuilt
2026-08-12 from the calibration JSONs after an editor overwrite. Updated
2026-08-17/18 with range accuracy, the mount-tilt drift, per-scan floor
tracking, the low-obstacle sampling limit and the compute budget.

**The tank has TWO driven wheels, one motor per side, driving tracks.** Not
four. The sim USD's four wheel joints are a modelling artifact the retrain must
replace.

Nothing in section 1 is a guess. Each value names the method that produced it,
and the source JSON sits on disk next to this file.

---

## 1. QUICK REFERENCE - every measured value

### Chassis

| Property | Value | Source |
|---|---|---|
| **Driven wheels** | **2**, one motor per side | direct |
| Bare body length | **0.270 m** | tape, re-measured 2026-08-20 |
| Total length, including LiDAR/front extension | **0.3048 m** (12 in) | tape, re-measured 2026-08-20 |
| Width | **0.1905 m** (7.5 in) | tape, re-measured 2026-08-12 |
| Height, floor to top of the camera stack | **0.4318 m** (17 in) | tape, 2026-09-08 |
| Height, floor to top with only the LiDAR fitted | 0.3048 m (12 in) | tape, 2026-08-20; superseded as the tank's height by the row above |
| Footprint radius | **0.1797 m** | computed; sim's 0.18 is right to 0.2% |
| Aspect ratio | **1.60 : 1** | circle model is 1.89x too wide for straight gaps |
| Track width, geometric | **0.1524 m** (6 in) | tape |
| Track width, effective | **0.168 m** | 5 pivot tests, spread 2.4% |
| Skid factor | **1.10** | effective / geometric |
| Track ground-contact length | **0.1524 m** (6 in) | tape |
| Track belt width | **0.0381 m** (1.5 in) | 0.1905 - 0.1524, a clean 1.5 in |
| Drive sprocket diameter | **0.0508 m** (2.0 in) | tape |
| Effective rolling radius | **0.02743 m** | sprocket + 4.1 mm belt |
| Ground clearance | **0.0330 m** (1.3 in) | tape; sim `SPAWN_Z` 0.05 is 51% high |
| Mass, bare chassis | **1.4 kg** | scales |
| Mass, as it drove until 2026-09-07 | **2.8 kg** | scales (1.4 bare + 1.4 additions) |
| Mass, as it drives TODAY | **3.6 kg** | **METHOD NOT RECORDED - see below** |

> **THE 3.6 kg HAS NO METHOD BESIDE IT AND THAT IS A PROBLEM.** Payload was
> added on the second layer on 2026-09-07, shifted forward toward the LiDAR,
> and `sim/tank_spec_sim.MASS_KG` was set to 3.6 with the note "bare chassis
> 1.4 kg, additions now 2.2 kg". Nothing records whether the 2.2 kg was
> weighed on these same scales or added up from component labels. The 2.8 kg
> above can be checked; the 3.6 cannot. Two minutes on the scales closes it,
> and CLAUDE.md 13.6b is the rule: write the method next to the number.
>
> **WHAT IT DOES AND DOES NOT INVALIDATE.** Every dynamics constant in this
> file was fitted on the 2.8 kg robot, so a 1.286x heavier tank makes them
> suspect - but only within a bracket. A first-order coast has tau = m/b, and
> the braking force is somewhere between fully mass-proportional (coast
> unchanged) and fully mass-independent (coast x1.286). Measured in the real
> `TankDynamics`, the worst case is a 0.1226 m coast against a randomised
> span of 0.0766 to 0.1630 m, so it is contained. `RAND_TAU_SCALE` was
> already widened (0.7, 1.4) -> (0.7, 1.8) for exactly this reason. CLAUDE.md
> 16.3's argument applies: the unresolved question is smaller than the
> randomisation already applied.
>
> **THE ONE THING NOT COVERED is the PRESSURE CENTRE.** The load went on
> FORWARD, and `S.BODY_OFFSET_X_M` -0.0325 is where the tank rotates, which
> follows the centre of mass. Nothing randomises it. A 2 cm forward shift
> grows `SWEPT_RADIUS_M` about 8.6% and forces `SENSOR_FORWARD_OFFSET_M`
> 0.0575 -> 0.0375, which the DEPLOYED node uses to undo FAST-LIO's pivot
> swing. Settle it with the 360 degree pivot-marker test in CLAUDE.md 14.9
> before trusting any of the three.

### Drivetrain

| Property | Value | Source |
|---|---|---|
| Motor | JGB37-3865-520, 45:1, 12 V, 150 RPM rated | label |
| Measured top speed | 135 RPM at 11.68 V | 7% under label, correct under load |
| `counts_per_rev`, physical | **1980** (11 PPR x4 x 45:1) | confirmed 3 independent ways |
| `counts_per_rev`, virtual 0.044 m wheel | **3177** | what the config uses |
| Metres per encoder count | **8.703e-5 m** | 0.81 m tape travel / 9221 counts, twice |
| `counts_per_radps` | **4.8886** | linear-region fit, commands 5-40 |
| Linear command region | **5 to 45** | saturates above |
| Max wheel speed | **8.68 rad/s** (8.18 at the linear cap) | ladder |
| Max body speed | **0.36 m/s** at 11.65 V | ladder x wheel radius |
| Side-to-side match | within **0.01 rad/s** | ladder |
| Deadband | **none** - command 1 gives 0.35-0.40 rad/s | `characterize.py` A1 |
| Rise tau, cmd 40 | **0.061 s** (operating speed) | A2, reproduced twice |
| Rise tau, cmd 25 / cmd 10 | 0.161-0.181 s / 0.201-0.221 s | A2 |
| Fall tau, tracks in the air | 0.261 s | A3 |
| **Fall tau, ON THE FLOOR** | **0.195 s** (runs 0.215/0.181/0.188) | `measure_fall_tau.py`, 100 Hz, 3 runs |
| Decay model | **exponential and linear are indistinguishable** (R^2 0.946 vs 0.965) | same |
| Linear alternative | 17.10 rad/s^2 constant deceleration | same |
| **Stopping distance** | **0.079 m** from 0.34 m/s | encoder-integrated, 3 runs |
| ~~Stopping distance~~ | ~~0.164 m in 1.82 s~~ **SUPERSEDED**, see below | B2, pose-integrated |
| Yaw response | **yaw = 0.2583 x (wheel differential)**, R^2 **0.99993** | B1 |

### LiDAR (Unitree L2) and state estimation

| Property | Value | Source |
|---|---|---|
| Link | Ethernet UDP, lidar 192.168.123.110:6101, host 192.168.123.120:6201 | working config |
| Cloud rate | 12.0 Hz | `ros2 topic hz` |
| IMU rate | 174-251 Hz | `ros2 topic hz` |
| Point fields | x, y, z, intensity, ring, time (seconds) | SDK source |
| Mount tilt, bring-up | 29.72 deg (pitch +29.69, roll -1.32) | accelerometer, 3 repeats, `tank_level_calib.json` |
| **Mount tilt, 2026-08-17** | **32.75 deg** (repeats 33.80, 33.87) | same accelerometer method, `tank_range_accuracy.json`. **The stored calibration is 3 to 4 deg stale** |
| Height, floor to bottom face | **0.245-0.253 m** | floor-plane peak |
| Floor z, sensor frame | **-0.2408 / -0.2469 / -0.2119 m** | 3 runs 2026-08-17; the deployed `--floor-z -0.25` is consistent |
| **Range scale, L2 / tape** | **1.0649 and 1.0700** | room span 4.56-4.61 m vs 4.3053 m tape, `verdict: FAIL` |
| **Height scale, L2 / tape** | **1.0448** | ceiling 2.866 m vs 2.7432 m tape |
| Mount offset, forward | **+0.0575 m** ahead of the centre of rotation | pivot circle fit, 650 deg |
| Mount offset, lateral | **-0.0091 m** (centreline within 9 mm noise) | same |
| **Yaw mounting rotation** | **-5.33 deg** | 3 straight runs, 6 estimates, spread 0.73 deg |
| Mechanical pull | **+1.9 deg per metre leftward** | same runs, both wheels commanded equally |
| FAST-LIO odom rate | 12 Hz; **twist field never populated** | source inspection |
| Divergence limit | diverges above ~2-4 rad/s pivots (19 deg inside one 12 Hz scan) | observed |
| Divergence behaviour | **SILENT** - kept publishing, reached 9791 m while stationary | observed |
| Startup order | **LiDAR node FIRST, then FAST-LIO** | it stalls if started into silence |

### Sensing - what the policy actually sees

| Property | Value |
|---|---|
| **Blind arc, stationary** | **sectors 5-11, a 157.5 deg arc centred on the rear.** 44% of the fan |
| Valid sectors, stationary | **9 of 16** |
| Blind arc while pivoting | **NONE** - grid memory fills every sector to 70-94% |
| Forward sectors while pivoting | degrade: sector 4 falls 100% -> 76%, sector 3 99% -> 86% |
| Cold-start settle time | **5.54 s** to reach the steady 9/16 |
| Ray noise, median std | **0.0145 m** - the sim's 0.05 m sigma is **3.4x too much** |
| Cloud latency | **59.7 ms** sensor stamp to arrival |
| Total observation age | up to **~210 ms** (60 ms + 5-step ray hold at k=1.52) |
| Beam ring spacing on the floor | 11 mm at 0.4 m, 21 at 0.6, 35 at 0.8, **52 at 1.0**, 114 at 1.5, 200 at 2.0, **447 at 3.0** (grows as range^2) |
| Rings across a 0.10 m object | **9.1** at 0.4 m, 1.9 at 1.0 m, **0.9 at 1.5 m**, 0.2 at 3.0 m |
| Height resolution from range noise | 3 to 8 mm over 0.4 to 3.0 m, so **sampling density binds, not noise** |
| Low-obstacle channel range | **clipped at 1.5 m** (`LOW_RAY_MAX`, `ray_extractor_v2.py:61`) |

### Motor board

| Property | Value |
|---|---|
| Bus / address | I2C bus 7, `0x34` |
| Channels | **right = ch0, left = ch1** |
| Command signs / encoder signs | both +1 / both +1 |
| Motor type register `0x14` | **volatile**, resets to 0 on power cycle, and type 0 silently disables driving |
| Open-loop PWM path `0x1F` | **does not drive these motors at all** |
| Closed-loop speed path `0x33` | works, tracks commands to **1%** |
| Battery | 3S, 11.65 V working, 12.6 V full |

### Deployed config

| Flag | Value | Note |
|---|---|---|
| `--time-scale` | 1.52 | 12.4 / 8.18. **v1 only. WRONG for the v2 one-network policy, which must run 1.0** - see `RETRAIN_PLAN.md` section G.5.9 |
| `--max-wheel` | 8.2 | keep at or below 8.18 |
| `--track-width` | 0.168 | effective, not the 0.1524 geometric |
| `--floor-z` | -0.25 | **v1 only. Do not pass it on v2**: `control_node_v2.py` defaults to tracking the floor plane every scan, and a number pins it instead |
| `--stop-distance` | 0.20 | trained radius is 0.18 |
| `--arrival-radius` | 0.25 | 0.15 is physically unreachable |
| `--vel-from-wheels` | on | pose differentiation is far noisier |

### Calibration files, all loaded automatically

`tank_hw_config.json`, `tank_level_calib.json`, `tank_lidar_offset.json`,
`tank_yaw_align.json`, `tank_spec.json`, `tank_sensing_spec.json`.

`tank_level_calib.json` is the stale one. The v2 path does not depend on it
because it fits the floor plane per scan; the v1 path still does.

Measurement records, read by humans and not loaded by anything:
`tank_range_accuracy.json`, `tank_range_ramp.json`, `tank_fall_tau.json`.

---

## 2. THE FINDINGS THAT MATTER MOST

### The circular footprint is costing real capability

At a 0.3048 x 0.1905 m total envelope, the bounding circle is **0.359 m across** while the tank is
only **0.191 m wide** driving straight. The sim's collision model believes the
robot is **1.89x wider than it is**.

| Gap | Circle model leaves | Reality leaves |
|---|---|---|
| 0.5 m | +0.070 m per side | +0.155 m per side |
| 0.6 m | +0.120 m per side | +0.205 m per side |

CLAUDE.md's 458-trial doorway result was achieved with only ~7 cm of modelled
margin. A capsule or rectangle footprint would let this tank thread gaps down to
about 0.27 m instead of needing 0.40 m.

Caveat: **pivoting in place does sweep the full 0.1797 m radius**, so a
non-circular footprint must be evaluated at the robot's actual heading, not just
its position.

**DECIDED 2026-08-12: use a rectangle.** This is the same class of error as the
sensing band, in the other axis. The robot's model of its own size was wrong in
all three dimensions at once:

| Axis | It believed | Reality | Error |
|---|---|---|---|
| Height | 0.50 m (band top) | **0.3048 m** | 0.20 m too tall |
| Width | 0.359 m (bounding circle) | **0.1905 m** | **1.89x too wide** |
| Length | 0.359 m (bounding circle) | 0.3048 m | 0.054 m too long |

The height row is the 2026-08-12 reading and is kept as written. Both of its
numbers have since moved: the tank grew to **0.4318 m** when the camera stack
went on, and the band top followed it to **0.48 m**, so the height error is now
about 5 cm rather than 20. See the sensing-band row in section 6.

Width is by far the worst of the three, and it is the one that decides whether
a doorway is passable.

**Note on `ROBOT_RADIUS`:** after the 2026-08-12 re-measure the true bounding
radius is **0.1797 m** against the sim's 0.18, so the *radius* was right all
along, to 0.2%. Earlier notes calling it "4.2% too small" were based on the
superseded 13 in body-length reading. **The error was never the radius, it is
the shape.**

### The 0.164 m stopping distance was a measurement artifact

Phase B2 summed `|delta position|` over 2.0 s of 12 Hz FAST-LIO poses. But the
tank stops in about **0.44 s**, so roughly **19 of those 24 samples were taken
after it had already stopped** and contributed nothing but position noise. At a
3 mm noise floor that adds ~0.09 m of path length that never happened.

```
encoder-integrated coast          0.079 m
exponential prediction, tau 0.195 0.064 m
linear prediction, 17.1 rad/s^2   0.072 m
B2 pose-integrated                0.164 m   <- no decay model predicts this
```

The encoder measurement agrees with both physical models; the pose one agrees
with neither. **0.079 m is the real figure**, and the 1.82 s "settling time"
from the same run is an artifact of the same growing-path integral. The honest
settling figure is `tau x ln(50) = 0.76 s`.

**Lesson worth keeping: never integrate path length from a noisy pose to measure
a small distance.** The noise does not average out, because `|delta|` is
strictly positive. Differentiating the encoders has no such floor.

### The actuator is asymmetric, and that is what breaks steering

Speeding up takes **0.061 s**; slowing down takes **0.261 s**. Acceleration is
motor-driven; deceleration is a coast against friction, because the board sets
PWM to zero rather than braking.

A differential drive turns by **slowing one track**. That takes 8.6 control
steps at the k=1.52 deploy rate, while speeding the other up takes 2. Every turn
that relies on deceleration arrives a quarter second late.

**For the sim: model an ASYMMETRIC lag.** A single time constant gets the
steering dynamics wrong in the direction that matters.

### Skid steering is simpler than feared

Across a 6x range of turn rates the effective track width varies only **2.4%**
and the yaw response is linear to **R^2 = 0.99993**. The skid factor is **1.10**.

**No PhysX track model is needed.** A 2-wheel differential body with an
effective track width of 0.168 m reproduces the real kinematics.

### The robot is blind behind, and cannot tell

Standing still, **sectors 5-11 return nothing** - a 157.5 degree arc centred on
the rear, 44% of the ray fan. They fill to 70-94% the moment the robot pivots,
which proves the occupancy grid's memory is doing essential work.

**An unseen sector returns RAY_MAX, which is identical to "clear out to 3 m".**
The policy cannot distinguish "nothing there" from "never looked", so a
stationary tank believes its rear is open.

Two consequences: the sim **must model grid accumulation** rather than
instantaneous ray casts, and unseen sectors need a validity signal of some kind.

### The mass is outside everything ever trained

Sim: chassis forced to 1.0 kg plus payload U(0.02, 1.0) = **1.02 to 2.00 kg**.
Real: **2.8 kg**. The robot is **40% heavier than the heaviest episode ever run**,
and its 1.4 kg payload is 1.4x the sampling ceiling. Mass compounds with the
0.261 s deceleration lag: this tank is harder to stop than the trained one in
two independent ways at once.

### The mount tilt has drifted 3 to 4 degrees since bring-up

`tank_level_calib.json` records **29.719 deg**, measured once at bring-up and
loaded by every v1 control node since. Three accelerometer measurements on
2026-08-17, by the identical method, give **32.754, 33.80 and 33.87 deg**. The
cleanest of the three by a wide margin (`accel_spread` 0.0099 against 0.0572
and 0.3648) is 32.754, so the loaded rotation is **stale by 3 to 4 degrees**.

Why a few degrees matter: a residual tilt `theta` displaces a point at
horizontal range `r` vertically by `r * sin(theta)`.

| Horizontal range | Error at 3 deg residual | Error at 4 deg residual |
|---|---|---|
| 1.0 m | 0.052 m | 0.070 m |
| 2.0 m | 0.105 m | 0.140 m |
| 3.0 m | 0.157 m | **0.209 m** |

The sensing band is **0.41 m tall** (0.07 to 0.48). It was 0.28 m (0.07 to
0.35) when the table above was measured, and the lid rose to 0.48 on
2026-09-08 to follow the tank's own taped 0.4318 m height. At 3 m the drift
alone consumed three quarters of the old band and consumes half of the
current one, and it does so silently either way: obstacles do not read
as closer or farther, they walk out of the band and vanish. This is the same
failure as silent killer 1 in `CLAUDE.md` 11.3, just smaller in magnitude.

The wider lesson is that a once-measured mount rotation is not a durable
calibration. The mount is rigid over minutes, not over months. That is the
argument for tracking rather than re-measuring, which is the next finding.
`tank_level_calib.json` has deliberately NOT been rewritten with 32.754,
because re-typing a number that drifts is the practice being retired.

### The L2 reads 6.5 to 7 percent long, and that is a FAIL

Two independent tape comparisons on 2026-08-17, both recorded with
`verdict: FAIL`:

| Quantity | L2 reports | Tape | Scale |
|---|---|---|---|
| Room span, run 1 | 4.5846 m | 4.3053 m | **1.0649** |
| Room span, run 2 | 4.6067 m | 4.3053 m | **1.0700** |
| Room span, run 3 | 4.5605 m | (no tape logged) | - |
| Ceiling height | 2.866 m | 2.7432 m | **1.0448** |

Scan-to-scan repeatability on those spans is 5.6 to 10.4 mm, so this is a bias
in the sensor and not measurement scatter. The three spans agree with each
other far better than any of them agrees with the tape.

Three things follow:

- The error is **multiplicative**, so it inflates every range uniformly. The
  tank believes it is farther from obstacles than it is, which is conservative
  for collisions and optimistic for arrival: it stops about 6.5 percent short
  of a goal given in true metres, which is 0.13 m at 2 m.
- **The two odometry sources are now in different units.** Wheel odometry is
  tape-calibrated (8.703e-5 m per count), while LiDAR ranges and the FAST-LIO
  pose derived from them carry the 6.5 percent inflation. Anything that mixes
  `--vel-from-wheels` with LiDAR-frame distances mixes two metres that differ
  by 6.5 percent.
- The **height scale 1.0448 does not match the range scale 1.065**. A clean
  radial scale error would inflate both equally, so part of this is something
  else, plausibly the stale tilt feeding into the vertical measurement.

Correcting it is an open decision, not a done fix, and it must be made in ONE
place: dividing the ray ranges by 1.065 while leaving the pose alone would
leave the map and the rays disagreeing.

### The floor is tracked now, not typed

`floor_plane.py` fits a **plane** to the cloud on every scan rather than
trusting a hand-typed `--floor-z` plus a stored rotation. A scalar height
corrects the offset and leaves the tilt; a plane corrects both together, and
tilt is the part that grows with range, which is precisely the part that
empties the band.

It bins the cloud into 0.25 m patches, offers only the **lowest** return in
each patch to a RANSAC fit, and refuses to fit at all when there are too few
inliers. The minimum is the right estimator because the error from clutter is
one-sided: **an object on the floor can only push a return UP, never below the
floor.** Clutter thins the sample set without biasing it. A histogram or a mean
has no such property, which is why `measure_floor.py` is fine for a one-shot
calibration and wrong for a live loop.

Measured by `test_floor_plane.py`:

| Condition | Result |
|---|---|
| Floor height, 20 to **95 percent** of the floor covered in objects | off by **0.0 mm** at every level |
| 4 deg tilt error injected, 0 / 40 / 80 percent clutter | absorbed to **0.6 mm**, recovers 4.00 deg |
| Scan-to-scan jitter, 20 scans at 50 percent clutter | **0.00 mm** spread |
| Boxed in with no floor visible | **refuses to refit**, holds the previous plane |

So the tilt drift above is not a live hazard on the v2 path, and `--floor-z`
no longer needs to be passed: `control_node_v2.py --floor-z` defaults to
tracking, and passing a number pins it.

### Low obstacles are limited by sampling density, not by noise

The LiDAR sits **0.249 m** up, tilted about **32 deg** down. Its beam rings
therefore land on the floor at a spacing that grows with the **square** of
range, because both the beam fan and the grazing angle work against you:

| Horizontal range | Ring spacing | Rings across a 0.10 m object |
|---|---|---|
| 0.4 m | 11 mm | 9.1 |
| 0.6 m | 21 mm | 4.8 |
| 0.8 m | 35 mm | 2.9 |
| 1.0 m | 52 mm | 1.9 |
| 1.5 m | 114 mm | **0.9** |
| 2.0 m | 200 mm | 0.5 |
| 3.0 m | 447 mm | **0.2** |

Height resolution from range noise over the same span is only **3 to 8 mm**, so
noise is nowhere near binding. Past about 1.5 m a 10 cm object is hit by fewer
than one ring, which means detection becomes a coin flip on where the rings
happen to fall, not a matter of measurement quality.

**This is why the low-obstacle channel is clipped at 1.5 m** and not at the
3.0 m used for the main fan. Reporting a low obstacle at 2.5 m would be
reporting a sample the sensor did not take. The honest signal is "no low
obstacle within 1.5 m", not "clear to 3 m".

### Compute is not a constraint anywhere in this system

Timed 2026-08-17 on a laptop against a realistic 20000-point cloud:

| Stage | Per call |
|---|---|
| Floor plane fit | 2.58 ms |
| Occupancy grid update | 1.18 ms |
| Ray extraction, 32 rays | 0.08 ms |
| Ray extraction, 64 rays | 0.13 ms |
| Wavefront plus waypoints | 0.29 ms |
| Policy forward pass | 0.08 ms |

Total work per second of driving is **53.7 ms**, which is about **5.4 percent
of one core**, single threaded, on a 6-core Orin Nano.

Nothing in the perception or planning stack needs optimising, and no design
choice in the retrain should be made to save time. Doubling the ray count costs
0.05 ms per call. **Note that the deployed loop runs at 33 Hz rather than 50 Hz.
That is the time-dilation setting, not a compute limit**, and it must not be
read as evidence that the Jetson is short of headroom.

---

## 3. SOFTWARE CONSTANTS THAT MUST MATCH

| Constant | Sim | Real | Status |
|---|---|---|---|
| Driven wheels | 4 joints in the USD | **2** | **FIX** |
| `wheel_radius_m` | 0.044 | **0.02743 m** physical | virtual scaling keeps it consistent |
| `ROBOT_RADIUS` | 0.18 | **0.1797 m** | ok, right to 0.2% |
| Footprint | circle | **1.60:1 rectangle**, 0.3048 x 0.1905 m | **FIX**, circle is 1.89x too wide |
| `ARRIVAL_RADIUS` | 0.15 | unreachable; plateaus at 0.155 | **use 0.25** |
| Mass | 1.02-2.0 kg | **2.8 kg** | **FIX**, outside the range |
| `SPAWN_Z` | 0.05 guessed | clearance **0.0330 m** | **FIX** |
| V_MAX | 0.5 m/s | **0.36 m/s** | exact via time dilation k=1.52 |
| W_MAX | 0.6 rad/s | achievable | ok |
| Ray count / spacing | 16 at 22.5 deg | **32 at 11.25 deg** | **FIX**, 16 rays are 0.39 m apart at 1 m and miss chair legs |
| Ray max range | 3.0 m | same | ok |
| Sensing band | 0.07-0.50 m | **0.07-0.48 m** | **FIXED 2026-08-12, RE-DERIVED 2026-09-08.** The lid is the tank's own height plus the headroom an overhang must leave to be passed: `0.4318 + 0.048 = 0.480 m`. It was **0.35** from 2026-08-12 to 2026-09-08, argued from a 0.3048 m tank with only the LiDAR fitted, which was true until the gimbal, the RealSense and the riser that lifts the lens clear of the LiDAR took the tank to 17 in. A lid below the tank's own height reports an overhang the tank hits as open floor; a lid far above it refuses overhangs it fits under, which is what the old 0.50 did |
| Ray noise sigma | 0.05 m | **0.0145 m** | **FIX**, 3.4x too noisy |
| Ray coverage | perfect 360 | **9/16 stationary** | **FIX** |
| Low-obstacle sensing | not modelled | fewer than **1 ring** across a 0.10 m object beyond 1.5 m | **FIX**, clip the low channel at 1.5 m in sim too |
| Floor reference | exact, sim knows z=0 | plane fitted per scan, **0.0 mm** under clutter | ok, no sim change needed |
| Range scale | exact | L2 reads **6.5 to 7% long** | open, see section 2 |
| Observation latency | zero | **~210 ms** | **FIX** |
| Control rate | 50 Hz | 50/k with velocity scaling | exact |
| Wheel response | near-instant | **asymmetric lag** | **FIX** |
| Turn dynamics | 4 driven wheels | **2-wheel skid steer, near-kinematic** | **FIX**, but simply |

---

## 4. STILL UNMEASURED

- Where the mass sits fore/aft of centre - minor, affects tipping only

Everything else has been measured.

**Measured but not acted on** (a different kind of open item):

- The **6.5 percent range inflation**. Measured twice, `verdict: FAIL`, but no
  correction is applied anywhere. Deciding where to apply it, if at all, is the
  open part.
- The **mount tilt is now 32.75 deg**, while `tank_level_calib.json` still says
  29.719. Left alone on purpose: v2 tracks the floor plane and does not read the
  file, and re-typing a value that drifts is the habit being retired. The v1
  path still reads it and is still 3 to 4 deg wrong.

See `RETRAIN_PLAN.md` for what to do with all of it.
