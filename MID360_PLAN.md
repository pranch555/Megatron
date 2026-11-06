# MID360_PLAN.md - the Livox Mid-360, measured parked, for the retrain

Started 2026-10-31. The Unitree L2 is gone; a Livox Mid-360 is on the
Jetson's built-in Ethernet port (enP8p1s0). Section 1 is from a PARKED robot.
Since 2026-11-02 the AMR can be driven by hand with no LiDAR chain at all
(./run_tank.sh --drive, CLAUDE.md 40), so the motion items in section 2 are now
reachable: mid360_capture.py records raw points and IMU during a hand drive. Raw captures live in
`/mnt/ssd/mid360_captures/` (outside the repo); `mid360_capture.py` records
and reports them.

## 0. Bring-up state

- Sensor at **192.168.1.167** (factory 192.168.1.1XX, XX = serial tail),
  streaming to its factory host **192.168.1.50**: points to :56301 (2083
  packets/s, 96 points each, 200 000 points/s), IMU to :56401 (200 Hz).
- The Jetson has 192.168.1.50/24 on enP8p1s0 in BOTH NetworkManager profiles
  (`Lidar` and `lidar-static`, both autoconnect at equal priority, so either
  can win at boot). 192.168.123.120 is kept beside it.
- `MID360_config.json` (src and install copies) points at .50 / .167; stock
  copies saved as `*.bak-stock-2026-10-31`. Extrinsics left at zero on
  purpose: the mount is corrected in this repo's code, as the L2 was.
- **THE DRIVER CONNECTS, FIXED 2026-11-02. THE SENSOR IS DEVICE TYPE 35.** The
  SDK names type 35 Mid-360S; the sensor's own product string says Mid-360,
  firmware 35.1.1.8, SN ARMCP970038567. `MID360_config.json` only sets up type
  9, and `device_manager.cpp OnData` silently returns on a search reply whose
  type has no config, so the driver waited forever with no error. The sensor had
  been answering all along (reply measured on 255.255.255.255:56000).
  Use **`ros2 launch livox_ros_driver2 msg_MID360s_launch.py`** with
  `MID360s_config.json` (src and install copies at .50 / .167, stock saved as
  `*.bak-stock-2026-11-02`). Measured: `/livox/lidar` 10.0 Hz, 19968 points a
  message; `/livox/imu` 200.0 Hz. Log: `logs/livox_s_2026-11-02_22-22-37.log`.
  Nothing runs it yet: `run_tank.sh` has no Mid-360S chain.
- `mid360_capture.py` still reads the raw packets on :56301 and :56401 with no
  driver. It cannot run beside the driver, which binds the same ports.
- **Timestamps.** The raw packets are NOT synced (time_type 0, ns since sensor
  power-on), and the sensor's gPTP requests go unanswered. The driver's message
  stamps do read the Jetson's clock (cloud stamp 1793679787.02, `date` printed
  1793679787 just after). How close they are is NOT measured, and that decides
  whether linuxptp is still needed before end-to-end latency can be read.

## 1. Measured, capture mid360_2026-10-31_20-09-04_parked (30 s)

| Quantity | Mid-360 as mounted | Sim today (L2) | Method |
|---|---|---|---|
| Mount | **upside down**, +x axis 14.42 deg below horizon, +y 0.38 deg | ~29.5 deg nose down | IMU gravity, 6000 samples |
| Floor vs IMU tilt | agree to **0.34 deg** | - | floor plane normal vs gravity |
| Optical centre height | **0.260 m** | `LIDAR_HEIGHT_M` 0.249 | floor plane, 1.59 M inliers |
| Floor first returns | **0.25-0.29 m** horizontal, all but the rear | 0.40-0.45 m | 2nd pct of floor inliers per 30 deg sector |
| Floor residual std | **4.9 mm** (noise + floor roughness, upper bound) | `RAY_NOISE_STD_M` 14.5 mm | plane residual |
| Blind wedge | rear of the sensor (-x), ~180 +- 45 deg, hits at **0.10 m** | `LIVE_FOV_DEG` 200 | 100% of returns < 0.30 m at 180; never-hit cells |
| Forward reach along +x | **all beams end on the floor by 2.2-2.8 m**; farthest return 2.07 m | `RAY_MAX_M` 3.0 | highest beam -5.3 to -6.7 deg at 0 +- 30 |
| Side reach | highest beam +6 to +19 deg, sees > 5 m | - | |
| Pattern fill | 36% of its 1x1 deg FOV per 0.1 s, 54% / 0.2 s, 77% / 1 s | - | non-repetitive |
| Thin pole hit / 100 ms | 3 cm: ~1.00 at <= 1 m (rear 0.58-0.82); 2 m: 1.00 at sides, 0.32-0.45 at +-45, 0 ahead | `THIN_HIT_PROB` 0.25 flat | real beam directions, direction only |
| No-return points | 47.4% | - | Cartesian zeros; directions unknown |
| Wire latency | packet spans 0.475 ms; arrival jitter p99 1.2 ms | - | relative only (no clock sync) |
| IMU | 200 Hz; gyro bias z 0.59 deg/s | - | |

Near-field visibility, sensor-horizontal distance at which an object H tall
is first seen, from the lowest beam per direction (d = (h - H) / tan(-e_low)):
3 cm 0.13-0.25 m, 7 cm 0.11-0.20 m, 10 cm 0.09-0.17 m on every side but the
blind rear. Against the L2's 0.29-0.33 m for a 7 cm object and
`SENSOR_DEAD_ZONE_M` 0.36. Must be refereed with a real box (step 2).

## 2. Still to measure, all parked

1. **Which way the nose points** relative to the sensor's +x (yaw). The
   blind wedge at -x looks like the tank body, which would make +x the nose,
   but that is an inference. Test: a box 0.5 m dead ahead of the nose, then
   a wall-squaring capture for the fine yaw.
2. **Where the sensor sits on the chassis**: tape, sensor centre to chassis
   centre (forward, left), plus the Mid-360 optical-centre offset from its
   mounting face (Livox manual). Replaces `SENSOR_FORWARD_OFFSET_M`,
   `LIDAR_AHEAD_OF_CHASSIS_CENTRE_M`. The rotation centre (`BODY_OFFSET_X_M`)
   needed a pivot and stays as it is.
3. Range scale: a flat board at 0.5 / 1 / 2 / 3 m by tape.
4. A real 3-5 cm pole at 0.5 / 1 / 2 m to referee section 1's virtual pole.
5. A real box at 0.15-0.5 m, front and sides, to referee the near-field table.
6. FAST-LIO parked (the handshake is fixed, section 0): processing time per
   frame and pose jitter. FAST-LIO's `mid360.yaml` has `blind: 0.5`; set it to
   0.10 first (CLAUDE.md 19: blind 0.3 made the L2 tank blind up close). Its stock
   extrinsics are for the plain Mid-360 and are unchecked for device type 35.
7. THE AMR RESTS UP TO ABOUT 2 DEG OFF, and the retrain has to account for it.
   Pranav 2026-11-02: a tracked chassis can stop leaning on its front or its back,
   depending on how it came to a halt. So one parked tilt is not a fixed constant:
   2026-11-02 after a hand drive it read +x 14.12 deg, +y 1.47 deg, height 0.264 m,
   against 14.42, 0.38, 0.260 on 10-31. What it changes, by calculation from the
   top forward beam (-6.9 deg) at 0.26 m: the forward reach swings from about
   1.7 m leaning 2 deg forward to about 3.0 m leaning 2 deg back. The robot's
   floor fit already refits every scan, so the sensing band follows the lean. The
   sim does NOT model it: it has no chassis pitch, so the forward horizon must be
   randomised per episode. NOT applied yet.
   Unexplained: most of the 10-31 to 11-02 change is on +y (1.09 deg), and +x only
   moved 0.30 deg. If +x is the nose, a front or back lean should show on +x. Item
   1 (which way the nose points) settles it.

Needs motion, keeps current values, flagged: pose lag while turning
(`POSE_LAG_STEPS_RANGE`), estimator lag in transients, rotation centre.

## 3. The mount trade-off: DECIDED 2026-11-02, IT STAYS AS IT IS

Pranav: "i wont change anything from what it is right now". The numbers in
section 1 stand, and the retrain has to model the ~2.2 m forward horizon. The
reasoning that was put to them is kept below.

Inverted, the measured sensor elevations (-7.5 to +47 deg) map along +x to
level elevations (-47 - p) to (7.5 - p) for a pitch p. At p = 14.4 the top
forward beam is -6.9 deg, so straight ahead it sees nothing past ~2.2 m. At
p ~ 7 the top forward beam is level, the forward floor still starts at
0.26 / tan(54) = 0.19 m, and forward reach matches the sides. Keep the
mount and train for a 2.2 m forward horizon, or reduce the pitch before
training. Every number in section 1 changes if the mount moves.

## 4. The second drive, 2026-11-02: THE RECORDING MISSED IT

Bag `/mnt/ssd/bags/mid360_2026-11-02_22-31-33` (4.6 GB) ran 22:31:49 to 22:51:47
and stopped at its then 20 minute limit. The driving was 23:02 to 23:06, so the
bag is 20 minutes PARKED and holds no motion. Only the wheel log has the drive.
The limit is now 60 minutes (`/mnt/ssd/tank_tmp/mid360_drive.sh`); start it just
before driving and confirm it is running.

**Parked baseline from it.** FAST-LIO net move 2.3 cm in 20 min, farthest 6.8 cm
(mostly the first minute's height settling), position sd about 6 mm, attitude
within 1.3 deg of the start. Nose 14.67 deg, side 0.03 deg. 10.00 Hz, no scans lost.

**THE POSE ARRIVED 1.3 s AFTER ITS STAMP IN THAT LIVE RUN**, flat for all 20 min
(p50 1335 ms, p99 1672), in bursts (gap p50 89, p95 281, max 810 ms), against
28 ms on the L2 (CLAUDE.md 39.10). Cloud and IMU reached the recorder on time.
Not explained yet. Replaying the SAME bag into FAST-LIO on the SAME settings:

```
   replay, current settings            age p50 23 ms  gaps 100 ms  CPU 20%
   replay, voxel 0.5                       23 ms
   replay, every 6th point                 18 ms
   replay, current, recorder running       27 ms (24 ms read from its own bag)
```

So it is not FAST-LIO's speed, not these settings and not the recorder. Only the
live driver path is left. NEXT, needs the LiDAR on and the AMR parked, about 2
minutes: `/mnt/ssd/tank_tmp/lag_trials.sh` (live, no recorder, then with it). Do
this before the next drive, or the pose lag read from it means nothing.
Replay age is measured against the newest IMU stamp (`odom_probe.py`).

**The wheel log, whole session:** 289 s of driving, about 65 m, loop 50 Hz with
0.003% of steps over 40 ms, I2C errors all zero, encoder over command 0.993 on 47
steady holds. No clean stops or starts for the coast and rise numbers, because
the steering was mixed. The next drive needs held keys and full stops.

## 5. The 1.3 s delay flips between driver starts (2026-11-03, cause NOT found)

Pose age against the newest IMU stamp (`/mnt/ssd/tank_tmp/odom_probe.py`), AMR
parked unless noted, live sensor:

```
   one driver start, FAST-LIO restarted 4 times    22, 22, 17, 23 ms   all clean
   the real start script                           1331 ms
   fresh driver: E 1319, F 24, G 1331, H 25, I 1336 ms
```

E, the first bad one, ran before any driving, so motion is not it. The differences
those runs tested (polling `/Odometry` at startup, the recorder, `timeout`) do not
line up with the results, and I repeats A's recipe and came out bad. So it flips
per DRIVER START. Bad starts read about 2.4x the FAST-LIO CPU and bursty pose
gaps; good ones read 20% and a steady 100 ms. Replay never showed it.

Untested lead: a cloud is about 380 KB against `net.core.rmem_max` 212 992, so a
start that falls back from shared memory to UDP would lose fragments. Forcing
shared memory with `fastdds_shm.xml` stopped programs finding each other, so that
A/B was INVALID and says nothing. `lag_watch.sh` records per start: age, UDP drops,
shm maps, Recv-Q and core. It needs the LiDAR on. Not yet run.

**Workaround that needs no cause:** a bad start shows within seconds, so check the
age after starting and restart the driver until it reads clean, before anyone
drives. Any later autonomy chain needs the same gate.

**Three traps hit getting here:**
- NEVER read a recording's `.db3` while it records. `bag_age.py` did, and the
  recorder died with `SQLite error (5): database is locked` at 00:06:13. The check
  that was meant to confirm the recording killed it.
- Never type a process pattern on the command line that holds the text it matches
  (33.4). It killed its own shell twice here. Stop things from a script file.
- A cleanup that only signals the launcher can leave drivers behind: one run left
  8. Several drivers fight over the sensor and spoil every later measurement.

**The WASD drive** was at 00:09, 27 s and 4.9 m, wheels only, during the tests, with
no LiDAR recording running. One clean pivot stop: coast worth 291 ms of the rate,
against sim tau 261 ms. One sample, not a measurement.

## 6. The third drive, 2026-11-03 00:57: FIRST MOTION DATA ON THIS SENSOR

Bag `/mnt/ssd/bags/mid360_2026-11-03_00-57-07` (514 MB, 132 s), started through
`/mnt/ssd/tank_tmp/mid360_go.sh`, which restarts until the pose age is clean and
confirms the recorder without opening its file. Clean on try 1. 59 s of driving,
7.3 m by the wheels, about 3350 deg of turning. Small sample: gyro lag figures
rest on 3 stretches, the yaw gain on 4 pivots and 6 arcs, the nose on 8 straights,
the sensor position on 4 pivots. Scripts are in `tools/mid360/`.

```
   pose age on arrival          25 ms (p99 30), FAST-LIO itself 11 ms
   pose against the gyro        -5 ms on its stamps, 25 ms on arrival, corr 0.999
   rotation, gyro 3354 deg      FAST-LIO 1.018x, wheel model 0.994x
   heading off gyro, any 1 s    worst 4.4 deg
   yaw gain                     0.2589 against sim 0.2583 (1.002x)
   encoder / command            0.994
   gyro behind the command      285 ms (269-333), about, see the clock note
   speed on straights           FAST-LIO / wheels 0.982
   NOSE                         sensor +x, off by -2.1 deg (n 8, conc. 0.999)
   SENSOR                       11.0 cm ahead, 2.1 cm right of the turning point
   lean while driving           nose 13.7 to 15.7, side -0.6 to 1.6 deg (p5-p95)
```

Section 2 items 1 and 2 are answered by measurement, pending a tape check. 11.0 cm
replaces the L2's `SENSOR_FORWARD_OFFSET_M` 0.0575 for this sensor; NOT applied.

FAST-LIO's path reads 2.02x the wheels (14.8 m against 7.3 m), and that is not a
scale error: 3.1 m is parked jitter summed (2.4 cm/s), and the sensor sweeping an
11 cm circle over 58 rad of turning adds about 6.5 m. Do not use summed pose path.

**Clock note:** the encoder rate reads only 25 ms behind the gyro, while its 150 ms
window alone should give 75 ms. So the wheel log to sensor alignment may be about
50 ms off, or the gyro has its own delay. Do not quote wheel-against-gyro lags until
that is settled. The sensor-only figures above do not depend on it.

**Still missing at this point:** coast and rise, because the pauses were short.
Section 7 measured them. The one stop here took 320 ms for the command to reach
zero, and I wrote that letting go may not stop the wheels at once. Section 7 does
not support that: a plain key release reaches zero within 20 ms. Also still open:
the delay's cause (section 5, `lag_watch.sh` never run), and the board, pole and
box checks.

## 7. The stops drive, 2026-11-03 01:08

Bag `/mnt/ssd/bags/mid360_2026-11-03_01-07-50` (700 MB, 179 s, 124 s of driving).
`mid360_go.sh` hit the delay on tries 1 to 3 (1344, 1353, 1341 ms) and was clean on
try 4, with UDP drops +0 in all four, so lost fragments do not look like the cause.
Pose age 31 ms; against the gyro -5 ms on its stamps and 25 ms on arrival, over 8
stretches at corr 0.998. Yaw gain on 9 pivots 0.2600 (1.006x sim), left 0.2558,
right 0.2624. Encoder / command 0.995. Nose -1.0 deg on 25 straights (-2.1 before),
sensor 12.3 cm ahead and 2.3 cm right on 9 pivots (11.0 and 2.1 before).
Releasing a key zeroes the command within 20 ms in the clean stops. Pivot starts:
first motion 103 ms, 63% in 275 ms, n 8. The wheel-log clock note in section 6 still
applies to those timings.

**Coast and rise, from the wheels on the log's own clock**, so the clock note does
not touch them. Dead time plus first order, seen through the 150 ms encoder window,
fitted to the median of each group. Dead time includes up to one 20 ms loop step.
Script: `/mnt/ssd/tank_tmp/edges.py <npz>`.

```
                 n   wheel rad/s   dead ms   tau ms   sim tau   sim trains
   rise forward  7      7.04          90      180        98       61-162   OUTSIDE
   rise reverse  3      2.81         110      140       191      119-315
   rise pivot    8      3.82          80      160       178      111-294
   fall forward  6      7.04          70      160       261      163-430
   fall reverse  3      2.81          90      140       261      163-430
   fall pivot    8      3.82          80      150       261      163-430
```

Drive 3's 2 forward starts agree (120, 170). Small groups, one floor, one battery
level (about 12.65 V). What it says:

1. **A stop is inside what the sim trains.** Dead plus tau is 230 ms in all three
   fall rows, against a sim coast of 261 ms that trains 163-430. Two other routes
   agree: the gyro over 8 pivots integrates to 227 ms (26 deg from W_MAX, sim 30),
   and the encoders to 303 ms less the window's 75. Forward from 0.31 m/s the wheels
   roll 7.1 cm once the window's 2.3 cm is taken off, which is 8.2 cm at 0.36 m/s
   against the sim's 9.4 (trains 5.9-15.5). Straights are wheels only; a chassis
   skid on top of that is not measured here (CLAUDE.md 16.2 has the tape).
2. **A hard start from rest is about 2x slower than the sim, and outside its range.**
   `RISE_TAU_KNOTS` reaches 0.061 s at the top end, but those were measured with the
   tracks in the air. On the floor tau hardly changes with speed: 140-180 ms.
3. **Every start and stop has 70-110 ms where nothing happens, and the sim has
   none.** The gyro's first motion on pivot starts, 103 ms, says the chassis waits
   too, though that one figure is subject to the clock note. Cause not known (board,
   backlash, track slack). It is a delay inside the heading loop about the size of
   one policy decision.

Neither 2 nor 3 is applied to the sim.

## 8. Cross-check before the retrain, 2026-11-03

Asked: is everything collected and read correctly, so the sim matches the real
software, its delays, its view and its paths. Short answer: the motion data is good and
reproduces, but THE SIM'S VIEW OF THE WORLD IS FAR FROM THIS SENSOR, several readings in
sections 1 to 7 need correcting, and physical checks are still missing. Nothing in the
sim or the robot was changed. Scripts: `tools/mid360/xc_*.py`.

**Method.** Drive 4 replayed through real FAST-LIO with a temporary config
(`dense_publish_en: true`, live config untouched; 1784 clouds, 3539 points each), then
through the real `floor_plane`, `ray_extractor_v2` and the grid, with the node's `_odom`
and `_cb` arithmetic and Mid-360 values. Sim column: `model_4000`, levels 3 and 4, 16 envs,
500 decisions, same statistics. Limits: ONE drive, 179 s, one floor, a path 4.75 x 0.66 m,
hand driven, so close objects are over-represented in the real column.

### 8.1 The sim sees much further ahead than the robot does

```
   how far away a cell was when it FIRST became an obstacle, from the sensor
   |bearing|    real p50 (max), n        sim level 3 p50     model, real beams, head on
     0-15       0.80 (1.23), 33              2.92                 1.32
    15-30       0.98 (1.70), 73              2.91                 1.34-1.55
    30-45       1.14 (2.16), 126             2.94                 1.55-1.68
    45-60       1.64 (3.07), 338             2.95                 1.68-2.55
    60-90       1.44 (3.51), 727             2.47                 2.55-3.48
    90-135      1.33 (3.51), 1020            2.14                 3.48

   ray reads VALID, percent         real      sim level 3
     ahead 0-15                     74.4        99.9
     15-30                          80.2        99.9
     30-45                          89.0        99.8
     45-60                          96.7        99.7
     60-75                          99.3        99.6
     75-120                         99.8        94.2
     120-150                        99.9        85.6
     150-180                        83.1        85.1
```

The sim lets every solid be seen from 3 m with certainty across 200 deg. The robot is
short-sighted ahead and sees better than the sim behind. Fan ray median 0.95 m real against
1.64 sim, though the narrow path accounts for part of that.

**Why.** Only returns inside the 0.07-0.48 m band count, and they alone mark space as
looked through (`ray_extractor_v2._visibility`). Floor returns are thrown away. Section 1's
"about 2.2 m" is where the top beam meets the FLOOR. The limit for sensing is where it
drops below the band floor:

```
   bearing (+-1.5 deg)   top beam       floor reach    band limit 7 cm
       0                 -6.79 deg        2.18 m          1.60 m
     +-10                -6.60            2.25            1.64
     +-20                -6.10            2.44            1.78
     +-30                -5.25 to -5.29   2.81-2.83       2.05-2.07
     +-45                -4.06 to -4.26   3.49-3.66       2.55-2.68
     +-60                -1.47 to -1.87   7.9-10.1        5.81-7.38
   A nose lean of 2 deg moves the dead-ahead limit to about 1.25 m (down) or 2.35 m (up).
   The 2026-10-27 ray trace from the spec sheet at 0.25 m gave 1.46, 2.0 and 3.55 m at 0,
   30 and 45 deg. The measured figures above replace it: the sensor is 0.26 m up.
```

In the 30 s parked capture, **0 of 266 152 returns within +-15 deg of dead ahead were in
band**. Measured, 5 cm cell of a tall object, chance of a hit in one scan, cloud as FAST-LIO
publishes it, from the real beam directions:

```
   range      0     15    30    45    60    90   120   150   170 deg
   0.5 m    1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  0.80
   0.9 m    1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  0.56
   1.1 m    0.98  0.95  0.99  1.00  1.00  1.00  1.00  1.00  0.52
   1.3 m    0.57  0.51  0.77  0.86  0.97  1.00  1.00  1.00  0.42
   1.5 m    0.50  0.34  0.51  0.75  0.91  1.00  1.00  1.00  0.32
   1.7 m    0.00  0.00  0.39  0.43  0.87  0.99  1.00  1.00  0.36
   2.0 m    0.00  0.00  0.14  0.19  0.69  0.96  1.00  1.00  0.27
   2.5 m    0.00  0.00  0.00  0.06  0.46  0.96  0.98  0.97  0.17
   3.0 m    0.00  0.00  0.00  0.00  0.27  0.88  0.99  0.93  0.12
```

Virtual objects from real beams, 60 draws a cell, so a model. The real board, pole and box
referee it. **This table is the sensor model the sim needs**, in place of the flat 3 m view
and the flat `THIN_HIT_PROB`. A 3 cm pole head on confirms at about 1.15 m, and is hit far
more often than 0.25 inside 1 m and never past 1.63 m ahead.

**A fix tried and rejected.** Letting floor returns mark space as seen moved ahead validity
74.4% -> 73.6%, nothing. A ray needs 90% of its path to 3.0 m observed, and floor reach
stops at 2.24 m, so it fails either way. Simplest honest route for the first run: mirror the
robot as it is. On a bearing with no in-band return inside the limit the sim marks nothing,
and the ray reads invalid, as on the robot.

### 8.2 Corrections to sections 1 to 7

1. **The pivot fit found the IMU, not the LiDAR.** Section 6, 7 and the handoff read "11.0
   and 12.3 cm ahead, 2.1-2.3 cm right" as the sensor, and proposed it for
   `SENSOR_FORWARD_OFFSET_M`. `/Odometry` is the IMU's position. Through the stock
   extrinsic and this mount the IMU sits 2.16 cm ahead, 2.33 cm right and 4.00 cm above the
   LiDAR origin. So the **LiDAR is 8.8-10.1 cm ahead and on the centre line** (+0.2, +0.0
   cm). Independent check: LiDAR 0.260 m + 0.040 = 0.300 predicted, /Odometry reads 0.301 m
   above the fitted floor. The L2 had one number here, this sensor has TWO: the pose offset
   (IMU to turning point) and the ray origin (LiDAR to turning point).
2. **`floor_plane.LIDAR_HEIGHT_M` should be 0.30, not 0.26.** It anchors against /Odometry
   z. Harmless inside its +-0.20 m window, but wrong.
3. **The floor fit works on this sensor:** 0 refusals in 1784 scans, residual tilt p50 0.60,
   p95 1.26 deg. Heights within +-1 cm of the floor are 62% of returns under 1 m, and by 3 cm
   the floor's tail has gone (1 cm bins read flat from 3 to 7 cm).
4. **`dense_publish_en: false` in `mid360.yaml` would starve the map.** It publishes
   `feats_down_body`, the 0.3 m voxel cloud (`laserMapping.cpp:493`). The L2 config has
   `true`. Measured by a real replay, first 70 s of drive 4: 206 points a scan against 3539,
   rays ahead valid 21.4% against 32.5%, at 30-45 deg 51.6% against 71.0%, floor height off
   by 1.5 cm. No drive so far depended on it, because no chain reads the cloud yet.
5. **The rear is less blind than "180 +- 45".** Hit chance is about 1.0 to 3 m at 150 deg,
   0.12-0.97 at 170. `LIVE_FOV_DEG` 200 is far too small, but raising it has two traps:
   `sim_grid.SENSOR_FOV_RAD` is a SEPARATE literal, and `REAR_BLIND_IDX` shrinks 9 -> 3 of 13
   sectors at 300-320 deg and to 1 at 340, where `sensor_fan`'s assert fails at import. It
   also weakens `reverse_blind` without anyone touching a weight, which is CLAUDE.md 16.13.
   Watch `arrival` in the sanity run.
6. **The robot sees part of itself outside the 0.20 m filter.** On moving scans only, where
   no world object can stay still in the robot frame: rear right cells (-12.5, -17.5) 25%,
   (-17.5, -12.5) 24%, (-17.5, -17.5) 18%, rear left (-17.5, +17.5) 9% (cm from the turning
   point), more at a lower band floor. Those are up to 17.5 cm to the side against a 9.5 cm
   half-width, so something sticks out, or the taped envelope is out of date. What it is, is
   not known. CLAUDE.md 20.13 found no such thing on the L2, and it does not carry over.
   **THESE RETURNS PAINT THE MAP AND CAUSE NEAR PHANTOMS, see 8.4.**
7. **Pose age is 31-131 ms, not 25.** That is arrival p50 31 plus 0-100 of 10 Hz hold, mean
   81. **`POSE_LEAD_S` 0.24 as shipped would read the pose 109-209 ms in the future**, which
   no training has seen. The sim draws 40-400 ms and refreshes at 50 Hz with no hold.
8. **No sign of the L2's trailing pose.** Straight starts, n 7: FAST-LIO 2.5, 8.6, 19.0,
   31.4 cm at 0.3, 0.5, 0.8, 1.2 s, encoders 1.3, 5.2, 14.2, 27.1. It reads ahead, not 7-8
   cm short as the L2 did (CLAUDE.md 16.1), though the encoder window and the clock doubt
   account for some of that, and there was no tape.
9. **The wheel-log clock doubt is now bounded.** Encoder against gyro reads 25-40 ms, and
   its 150 ms window cannot give under 75, so at least 35-50 ms. Fitted plant against gyro
   leaves 60-80 ms. So about 40-80 ms, and still unknown whether it is the alignment or a late
   gyro stamp. If it is the gyro, pose stamps are late by that too. Cover it with randomised
   ranges (CLAUDE.md 16.3) rather than assuming either.

### 8.3 The motor model against the gyro, real commands through `sim/tank_dynamics.py`

```
   yaw rate error, rad/s rms, and the shift that best lines it up
                                         drive 3                drive 4
   sim nominal                    0.353, +160 ms -> 0.176   0.264, +140 ms -> 0.172
   sim tau x0.625, fastest        0.461, +200 ms -> 0.230   0.340, +180 ms -> 0.191
   sim tau x1.65, slowest         0.233, +100 ms -> 0.145   0.210,  +80 ms -> 0.183
   rise 160, fall 150, 80 ms dead 0.248,  +80 ms -> 0.178   0.194,  +80 ms -> 0.155
   encoder yaw rate (obs 14)      0.125,  -20 ms -> 0.119   0.128,  -40 ms -> 0.114
```

Every sim setting answers too early, including the slowest it trains, so a slower tau alone
cannot absorb the delay. **If dead time goes in, `FALL_TAU_S` must come down to about 0.15**
or the stop is counted twice (0.31 m/s x (0.08 + 0.15) = 7.1 cm, as measured). Encoder over
gyro on pivots is 1.001, at the top of the sim's obs gain range 0.79-1.01. Straight-line
pull: drive 4 median +3.0 deg/m, per hold -7.3 to +7.5, n 14; drive 3 n 4 scattered more,
against a trained +-3.4. Small sample, and a turn still dying away may feed it.

### 8.4 The tank paints itself into the map, and fixing that frees two settings

Real replays of drive 4 through FAST-LIO at both point filters, then the real grid. The
mask drops returns behind the turning point within 0.32 m of it. Nothing else changes.

```
   cloud       band  mask   time under 0.30 m   nearest fan p5   first seen ahead p50 (max)   30-45 deg p50
   every 3rd   7 cm   no          3.5%              0.28 m           0.91 (1.25)                 1.14
   every 3rd   7 cm  yes          3.4%              0.28             0.91 (1.25)                 1.14
   every 3rd   4 cm   no          5.7%              0.17             1.01 (1.68)                 1.31
   every 3rd   4 cm  yes          3.5%              0.28             1.01 (1.68)                 1.31
   all points  7 cm   no          9.4%              0.12             0.99 (1.56)                 1.52
   all points  7 cm  yes          4.4%              0.28             0.99 (1.56)                 1.52
   all points  4 cm   no         14.9%              0.10             1.11 (1.90)                 1.61
   all points  4 cm  yes          4.8%              0.28             1.11 (1.90)                 1.61
```

**The near hits were the tank's own rear corners**, painted into the map, then swung ahead
of it when it turned: forward reach does not change at all with the mask, and 89% of the
all-points near hits had no live return behind them, on a moving tank. That is the August
phantom cage (CLAUDE.md 20) with a new painter. `clear_swept` does not reach them because
they are outside the 0.27 x 0.19 m rectangle. So the earlier worry that a lower band floor
or more points paint phantoms is answered from existing data: not once the mask is on.

The mask here is a blunt test: it also blinds the rear half inside 0.32 m. The real one
should follow what actually sticks out, and the sim must mirror it.

**Cost of all points, measured on the Jetson:** FAST-LIO 20 -> 27% of a core. Map work per
scan on the control thread, at the clock it was running (1.11 GHz):

```
                      cloud and floor   grid    total p50   p95    max
   every 3rd, 7 cm        7.7           5.0       13.3      14.1   62.1 (one spike)
   all points, 7 cm       9.9           6.4       17.0      18.1   19.1
   all points, 4 cm       9.9           6.9       17.4      18.6   19.5
```

About 4 ms more, once per scan, excluding the message conversion. A scan landing on a policy
decision (about 10 ms) would then be about 28 ms, over the 20 ms period and under the 40 ms
slow line. Not yet run in the real node. Floor spread ends by 3 cm (8.2 item 3) and ground
clearance is 3.3 cm, so 4 cm closes nearly the whole 3.3-7 cm trap. One floor only.

**Recommended sensing for the retrain, Pranav's call: all points, 4 cm band floor, rear
self mask.** With no change at all the fallback is every 3rd point and 7 cm, which needs the
mask too on any floor where near hits matter.

### 8.5 What the sim still needs, nothing applied

| Item | Today | Change to | Basis |
|---|---|---|---|
| View | every solid, 3 m, P 1, 200 deg | P(hit) table above; nothing marked past the limit | Measured beams, model |
| Lean | none | per episode, nose and side, shifts the limit | Parked and driving spread, Pranav's +-2 deg |
| Refresh | 12.5 Hz (`RAY_HOLD_STEPS` 4, `PLAN_VOTE_SCALE` 2/12.5) | 10 Hz, policy can stay 12.5 Hz | Measured 10.00 Hz |
| Near field | sim paints only past 0.36 m | robot paints from 0.20 m of the turning point | Code, CLAUDE.md 20.25 |
| Ray origin / pose offset | one 0.0575 | two numbers, section 8.2 item 1 | Pending tape |
| Wheels | no dead time, rise 61-162 at speed, fall 163-430 | dead 40-120 ms, rise about 140-180, fall about 150 | Sections 7, 8.3 |
| Pose lag | 40-400 ms, no hold | about 20-200 ms, with 10 Hz hold | Section 8.2 items 7, 9 |
| Obs 13/14 | gain 0.79-1.01, lag 100-240 ms | gain range reaching past 1.0, lag from 60 ms | Section 8.3; low end kept until the floor is known |
| `RAND_RANGE_SCALE` | 1.00-1.10, the L2's error | after the board check | FAST-LIO / wheels 0.98-1.00 is only a hint |
| `RAY_NOISE_STD_M` | 14.5 mm | about 5-7 mm | Floor spread, an upper bound |
| Body | `HEIGHT_M` 0.4318 with camera, `LENGTH_M`, `WIDTH_M`, mass | tape and scale | Camera gone, section 8.2 item 6 |
| Yaw pull | +-3.4 deg/m | wider, once more straights exist | Small sample |

Unchanged and fine: yaw gain, encoder scale, loop timing, policy shape, reward weights (bar
the `reverse_blind` watch). `BAND_LO_RANGE_M` 0.05-0.25 looks too wide and is NOT a problem:
measured, it hides as many solid non-wall cells per room as a fixed 7 cm would (8 against 9
at level 3, 11 against 11 at level 4), since CLAUDE.md 22.10 already lifts them into band. Recipe that made `model_4000`, read from its event file: level
ceiling 4, rooms 1.8-7.5 m, about 4000 iterations, no camera. Train from scratch, because
what forward rays mean has changed.

### 8.6 Still open

- **Arrival contract, CLAUDE.md 25.8, still open.** The sim needs distance, stopped for 10
  steps, and pays for facing; the robot arrives on distance alone. Decide before training.
- **Before it drives itself:** `run_tank.sh` has no Mid-360 chain; `dense_publish_en` true;
  a new level rotation for the upside-down mount (`measure_tilt.py` reads the L2's topic);
  the nose yaw; both offsets; pose lead; the age check; a guard so the L2's calibration files
  cannot load silently.
- **Needs the LiDAR on, not training blockers:** `lag_watch.sh` for the 1.3 s delay, which
  blocks self-driving only. Box and pole: the closest real in-band return ahead in these drives
  is 0.29 m, so nothing confirms the view inside that with a real object, and the thin-object
  column rests on the model. Board: odometry against the wheels (0.98-1.00) says the range scale
  is close to 1, which is a hint only, so train about 0.97-1.03 instead of the L2's 1.00-1.10.
- **Needs hands, before training:** tape (LiDAR to chassis centre, overall length, width, height),
  what sticks out at the rear corners, and whether the gimbal tower stays. It blocks the rear:
  in-band returns sit 8-9 cm behind the LiDAR, 21 cm up. Which floors it will run on.

### 8.7 Is the data good, 2026-11-03

**Yes for what it covers.** Drive 3 and drive 4, measured:

```
                         drive 3         drive 4
   LiDAR / IMU / pose    10.00 / 200.0 / 10.05 Hz   10.00 / 200.0 / 10.04 Hz
   longest gaps, ms      104 / 14 / 110  105 / 15 / 262
   stamps in order       yes             yes
   pose jumps, max       4.5 cm          4.4 cm
   pose age p50          25 ms           31 ms
   gyro peak             2.24 rad/s      2.26 rad/s, no clipping
   accel peak            2.64 g          2.84 g, vibration, limit 8 g
   wheel log dt p50/max  20.0 / 39.2 ms  20.0 / 39.2 ms
   I2C errors            0               0
   safety state          ok, all         ok, all
   floor fit refusals    0 of 1311       0 of 1784
```

Two runs of FAST-LIO on the same data agree to 2.8 cm p50, 6.9 cm p95, 14 cm max after a rigid
fit, a fair measure of pose noise and of the same order as the sim's drift. The battery running
flat at about 08:46 came about 7 hours after the last drive; those drives were at about 12.65 V.

**Its limits, and they are limits rather than faults:** about 171 s of driving, one floor, one
battery level, hand driving, only the stick's wheel speeds (1.0, 2.4, 2.8, 3.8, 7.0, 8.2 rad/s),
so small commands are not covered and the deadband stays from CLAUDE.md 17.1. Coverage of the
view rests on 3 parked captures. These are handled by randomised ranges, not by more driving.

**Not found:** a message saying everything is ready. The newest transcript on the Jetson is
2026-10-27, and this file's own status said the motion data was enough while listing the sim
changes as not started. Both hold: **the DATA is nearly enough, and the SIM IS NOT READY.**

**Where it is:** everything now also on the Mac, `/Users/pranav/Downloads/Megatron_mid360_data/`,
10 GB, 13 of 13 checksums matching the Jetson: `bags/`, `captures/`, `extracted/`, `logs/`.

### 8.8 Pranav's answers, 2026-11-03

- **Full enclosure is going on, so wires and loose parts stop sticking out.** Everything about
  the body waits until it is fitted: tape, weight and the self mask. It changes the collision
  box, the mass, what the LiDAR sees of itself and possibly which beams get through, so the
  rear-corner cells in 8.2 item 6 and the mask in 8.4 are for the bare robot and do not carry
  over. Needed AFTER it is on: one 30 s parked capture and one short hand drive.
- **Floors: randomise for wood, carpet and similar. Nothing rough.** The sim has no terrain
  and needs none. Keep the wide ranges: `RAND_YAW_GAIN`, `RAND_TAU_SCALE`, the low end of the
  obs gain, a wider yaw pull. Only one floor has been recorded with this sensor, so a short
  drive on the other surface would check that the ranges contain it.
- **It should face a certain way or side on arrival.** Whether that is chosen per goal, and
  whether the model or a simple scripted turn does it, is NOT decided. Today the sim pays a
  bonus for facing, one fixed side for every goal, and the robot stops as soon as it is within
  the radius, so it never does any of it. Recommended: the robot gains the sim's stop-and-settle
  test, then does a plain measured turn in place, with a clearance check. No training change,
  and it can be changed later without retraining.
- **Sensor setup: still to be confirmed.** Recommendation moved from a 4 cm to a **5 cm** band
  floor, because it has to hold on carpet and only one floor was measured. All points, 5 cm,
  mask: 4.6% under 0.30 m, nearest ray 0.28 m, first seen ahead 1.09 m p50, 1.65 m max.

### 8.9 Decisions, 2026-11-03 evening. These replace 8.8 where they differ.

- **Sensor: all points, 5 cm band floor, the LiDAR ignores all of the AMR.** Applied so far:
  `point_filter_num: 1` and `dense_publish_en: true` in both live copies of `mid360.yaml`
  (backups `*.bak-before-allpoints`, snapshot in `tools/mid360/ros_config/`). Nothing in the
  sim or the node is changed yet.
- **Wood floor only.** No other floor will be driven. This narrows 8.8's floor note.
- **Facing on arrival: later.** It blocks nothing if it ends up as a scripted turn. If the model
  has to do it, that means training for it, so it should be settled before a final retrain.
- **The gimbal tower stays,** so its points are ignored. Ignoring them does not restore the view
  it blocks: the wedge directly behind stays blind and the sim must keep it blind.
- **Tape, Pranav:** LiDAR 8 cm from chassis centre (read as AHEAD, unconfirmed), length 11.5 in
  (0.2921 m), width 8 in (0.2032 m), height 18 in (0.4572 m), with the enclosure on (confirmed by
  Pranav). Against the pivot fit (LiDAR 8.8-10.1 cm ahead of the turning point, bare robot)
  the chassis centre sits 0.8-2.1 cm AHEAD of the turning point, so `BODY_OFFSET_X_M` flips from
  -0.0325 to about +0.0145, swept radius about 19.0 cm (was 20.8). Re-measure after the enclosure.
- **The rear-corner cells are probably the loose wires Pranav reports.** They fall outside the
  taped body. Not proven until a drive with the enclosure on shows them gone.
- **The recording starts only when Pranav says ready.** Preflight: `tools/mid360/record_preflight.sh`,
  read only. Stop the motor server as soon as the drive is extracted: it has no low-voltage stop.

### 8.10 The enclosure drive, 2026-11-03 22:23: DRIVE 5, the reference from here on

Bag `mid360_2026-11-03_22-23-17` (634 MB, 155 s, 62 s of driving), capture
`mid360_2026-11-03_22-23-03_enclosure`, wood floor, enclosure on, all points live, clean on try 1,
pose age 33 ms (max 60), all copied to the Mac. Replay through FAST-LIO: 10 246 points a scan.

**Unchanged by the enclosure:** mount nose 14.78, side -0.28 deg, LiDAR 0.259 m up, every beam
ahead and to the sides. **Changed:** the view directly behind. Everything at 150-165 deg from the
nose now stops within 0.30 m (11.5% before). The AMR blocks the rear from about +-145-150 deg.

```
   Measured on drive 5                 value                earlier drives
   IMU from the turning point          12.3 cm ahead, 2.0 right   11.0-12.3, 2.1-2.3
   LiDAR from the turning point        10.1 cm ahead, on centre   8.8-10.1
   nose                                -2.0 deg             -1.0, -2.1
   chassis centre from turning point   +2.1 cm, with 8 cm tape    (was -3.25 on the L2)
   swept radius                        about 19.6 cm        (was 20.8)
   yaw gain, pivots                    0.2559, 0.991x sim   0.2589, 0.2600
   encoder / command                   0.989                0.994, 0.995
   rise forward, dead + tau            100 + 160 ms         90 + 180
   rise pivot                          100 + 150 ms         80 + 160
   fall forward                         70 + 170 ms         70 + 160
   fall pivot                           80 + 150 ms         80 + 150
   pose against gyro                   -5 ms stamps, 33 on arrival, corr 0.998
   yaw pull, straights                 median +4.3 deg/m, p10 -4.2, p90 7.2, n 10
   floor fit                           0 refused of 1530, IMU height 0.302 m
   band limit 5 cm                     1.66 m ahead, 2.10-2.14 at 30 deg, 2.62-2.72 at 45, 5-6 at 60
```

The tape's direction is confirmed by the data: 8 cm BEHIND the chassis centre would put the centre
18 cm ahead of the turning point, which cannot be right.

**Does it still see the AMR? Yes, and now it can be ignored by direction.** On moving scans the
left-rear returns are gone. What remains: the tower and enclosure at 0.09-0.16 m behind the LiDAR
at 0.18-0.29 m height (|bearing| 150-180), and a right-rear streak at 145-150 deg, 10 returns a
scan against 2 on the left, range 0.11-0.41 m. It lies along ONE bearing from the LiDAR and spreads
in range, the signature of beams grazing an edge, not of a wire. Most likely, not proven: a wire
running straight out from the LiDAR would look the same.

```
   real grid, all points         under 0.30 m   under 0.20 m   nearest fan p5   ahead valid
   7 cm, 0.20 m radius only          3.0%           1.8%           0.28 m          53.2%
   5 cm, 0.20 m radius only          5.8%           3.5%           0.20 m          62.5%
   5 cm, body box + 0, 3, 5 cm       5.8%           3.5%           0.20 m          62.5%
   5 cm, bearing 145+ within 0.60    2.8%           1.7%           0.33 m          62.5%
```

**A body-shaped box does nothing. A wedge by bearing from the LiDAR fixes it,** costs no forward
reach, and gives up only a sector the AMR already blocks. First seen ahead at 5 cm, all points: p50
1.00 m, max 1.80 m. So the self mask is: inside the 0.20 m radius, plus |bearing from the LiDAR| >=
145 deg within 0.60 m. The sim must treat that wedge as blind, so `LIVE_FOV_DEG` is 290.

**The node crashed on exit once:** it logged a normal stop, then `_enter_buffered_busy` at
interpreter shutdown, core dumped, and `amr_stop.sh` waited out its 20 s. Speed registers read 0 and
the encoders were still, so the stop itself worked. Not fixed.

### 8.11 The sim now matches, 2026-11-03: APPLIED, TESTED, NOT TRAINED, NOT DRIVEN

Applied: `sim/mid360_view.py` (generated from the enclosure capture by
`tools/mid360/xc_make_view_table.py`), the view model in `sim_grid.update`, chassis lean per episode,
wheel dead time, floor rise and fall, 10 Hz sensor and pose, the Mid-360 geometry, 5 cm band floor,
290 deg live view, wood-only ranges (`sim/tank_spec_sim.py`, `sensor_fan.py`). Copies of those numbers
followed on the robot side: `ray_extractor`, `ray_extractor_v2`, `floor_plane`, `world_planner`,
`box_inspect`, `self_mask`, and `POSE_LEAD_S` 0. The low channel and the camera are frozen where they
were, since neither runs. Exact-scene tests keep the old view through `view_model=False`.

**Expert gate PASSED, 64 envs, 64 episodes. The first table on this sensor, a new baseline:**

```
lv  eps  success  ratio  flips/m  minclr   bump  stuck  tmout  goals
 0   64   100.0%  0.847     3.10   0.339   0.0%   0.0%   0.0%   3.64
 1   64    96.9%  0.866     3.54   0.211   7.8%   3.1%   0.0%   3.56
 2   64    93.8%  0.847     4.07   0.178  15.6%   6.2%   0.0%   3.80
 3   64    96.9%  0.851     4.06   0.122  17.2%   3.1%   0.0%   3.75
 4   78    71.8%  0.845     5.95   0.096  32.1%   7.7%  20.5%   3.10
 5   64    20.3%  0.930     7.04   0.011  89.1%   6.2%  73.4%   1.66
 6   65    23.1%  0.867     7.51   0.027  84.6%   7.7%  69.2%   1.57
 7   65    26.2%  0.969     6.21   0.007  93.8%  10.8%  63.1%   1.58
```

Path ratio 0.845-0.969, so the waypoint stream is sound. Levels 2-3 gain on the clock, because a reflex
that sees less slows for less, and bump more. Levels 5-7, the movers, are clearly harder: anything
closing at 0.6 m/s from 1.66 m is 1.8 s away. They are outside the level 4 ceiling.

**64-env sanity run PASSED, 200 iterations, 12.6 min on the Mac,** `logs/tank_v2/2026-11-03_22-57-27`:
progress positive from iteration 0, on 198 of 200; arrival on 162 of 200 (145 was the reference, so the
smaller `reverse_blind` did not repeat CLAUDE.md 16.13); action_oob under 0.05 by iteration 8; mean_level
3.00, reference 2.11-2.92; noise std 0.151 on the 0.15 floor; no non-finite values; not parked.

**Next, on a machine with a GPU, from scratch, after a push:**
`python train_v2.py --num_envs 4096 --max_iterations 2000 --max_level 4`, the recipe of `model_4000`.
Stop when mean_level and reward go flat. Facing on arrival stays as the sim's small bonus for now.

**Before the new model can drive itself, none of it needed for training:** a Mid-360 chain in
`run_tank.sh` with the pose age check; a level calibration for the upside-down mount; the rear wedge
mask in the robot's cloud filter (8.10), which the sim already treats as blind; pose offset 12.3 cm
ahead, 2.0 right and nose -2.0 deg in place of the L2's files, plus a guard so those cannot load
silently; the node's exit crash and the SIGTERM hole.

### 8.12 Where does the motor delay come from? ANSWERED IN 8.13, Pranav asked 2026-11-03

The sim's 40-120 ms copies what was measured on the AMR. It does not create a delay. Models that never
trained on one reach the robot and turn late, which feeds overshoot (CLAUDE.md 17). Whether the real
delay can be cut depends on where it lives, and that is not known yet.

Read from the code: no ramp or filter sits between the wheel command and the board, and the write happens
in the same 20 ms step (`control_node_v3` line 990, `MotorBridge.set_wheel_speeds`). So software accounts
for at most about 20 ms. The encoders are on the motor shaft, so gear backlash and track slack cannot
explain the 70-110 ms they read, though the board's own speed loop could. It is also possibly overstated:
every figure went through the 150 ms encoder window and the 40-80 ms clock doubt.

`tools/mid360/delay_test.py` times the whole chain on one clock, command to raw encoder to gyro and
accelerometer. Pranav runs it by hand: one command per direction (forward, reverse, left, right), moving the
AMR back between runs; runs combine. Its stops are tested on Ctrl-C, SIGTERM and a dropped ssh
(`tests/test_delay_test.py`, fake AMR only). It needs the LiDAR on. Forward needs about 0.8 m of run, reverse
about 0.4 m, each turn a clear circle about 0.5 m across; `--moves 2` halves a straight.

### 8.13 The motor delay, timed on one clock, 2026-11-04 (raw steps. The four settings ran later: 8.14)

Five runs by Pranav on wood, enclosure on, battery 12.29-12.55 V, in `/mnt/ssd/mid360_captures/delay_*.npz` and
`Megatron_mid360_data/delay/` on the Mac. `plain` is a raw step. `kick` is a raw step at a flat 1.6x for the
first 60 ms, on the start only (capped at 1.16x going forward, by the 8.18 rad/s limit). I2C write 0.6 ms,
encoder polled every 0.7 ms and its registers update every 9.6 ms. Milliseconds from the command:

```
   starts            n   shaft first turns   wheels 63%   chassis first   chassis 63%   chassis peak
   left    plain     2          35              250            105            350           1.04
   left    kick      2          33              195             80            235           1.03
   right   plain     2          37              295            222            410           1.06
   right   kick      2          33              195             77            245           1.08
   forward plain     3          32              315              -              -              -
   forward kick      3          37              255              -              -              -
   reverse plain     2          58              280              -              -              -
   reverse kick      2          34              255              -              -              -

   stops             wheels at 37%   chassis at 37%   rolls on
   left, right            240-260          260-275   about 26 deg
   forward                255-260                -   6.9 cm of wheel
   reverse                    250                -   2.6 cm of wheel
```

Pairs of moves, so read the sizes and not the small differences: the 222 is one direction on two moves.
Only a turn times the chassis, because the gyro sees a turn and nothing here sees a straight.

**The answers to 8.12:**

- **It is the mechanical chain, not the software.** The shaft moves about 35 ms after the command, and the
  node adds at most about 20 ms. The rest is the slack between motor and body being taken up.
- **It is not a clock error.** On one clock the chassis reaches 63% 100-115 ms after the wheels on a plain
  start, so the 40-80 ms doubt in 8.2 item 9 was real chassis lag.
- **The sim is too fast for a raw step:** nominal 80 ms dead plus 155-170 ms tau, against 135-160 ms plus
  205-235 ms fitted on the plain chassis. Not changed yet, because it depends on the next point.
- **Pushing harder takes up the slack sooner.** The kick cut chassis 63% by about 130 ms with no real change
  in chassis overshoot. Stops did not change, since the kick is only on the start.
- Obs 14 is about 25-45 ms behind the chassis, so `VEL_LAG_STEPS_RANGE` (3, 8) looks too high. Not changed.

**WHY THAT IS NOT YET THE FIX.** The kick was a raw step, and the policy's command never is one. It goes through
`S.CMD_EMA` 0.8 at 50 Hz, a 90 ms filter that removes 80 ms of command-time on a step, so the numbers above are
not what the policy feels. `cmd_lead.CommandLead` is the push written for any command, and it only touches the
policy's command, after the safety layer. It is behind `--cmd-lead`, **off**. `delay_test.py` now goes round four
variants through the real smoothing, on starts and stops:

```
   name         smoothing   gain up, down   extra command-time   peak    on a stop, past zero
   now             0.8           -                -80 ms         1.00x          none
   lead            0.8        2.0, 1.0            +61 ms         1.35x          0.07x
   light           0.5           -                -20 ms         1.00x          none
   light_lead      0.5        1.2, 0.6            +65 ms         1.55x          0.22x
```

`light` is a training change rather than a filter, one number in the sim and the runtime. It is free only
because a retrain is next, and CLAUDE.md 20.10 budgeted the smoothing at 35% of the heading overshoot. Nothing
measured says why 0.8 was chosen; it came with the first Isaac navigator.

**Run next, by hand, LiDAR on:** `delay_test.py left`, `right`, `forward`, `reverse`. Then choose by chassis 63%
and chassis peak, set `CMD_DEAD_STEPS_RANGE`, `RISE_TAU_KNOTS`, `FALL_TAU_S` and `VEL_LAG_STEPS_RANGE` from what
the chosen chain really does, and re-run the suites and both gates. **Training waits for this.**

### 8.14 The four settings, the track slack and the dead zone, 2026-11-04 evening. MEASURED, NOTHING APPLIED

Runs by Pranav, wood, enclosure on, 12.27-12.30 V: `delay_{left,right,forward,reverse}_2026-11-04_20-3*`,
`delay_flip_2026-11-04_20-58-50`, `steering_2026-11-04.json`, on the Jetson and in `Megatron_mid360_data/delay/`.
Per-move numbers, left and right, n 4 per setting (2 for the first-move row; flip n 2):

```
   body reaches 63%, ms    same way   reversal   added     body slows to 37%   keeps turning after a stop
   now                        358        612      +254          340-365             35-37 deg
   lead                       238        510      +272          275-305             28-29 deg
   light                      301        544      +243          280-310             27-29 deg
   light_lead                 232        504      +272          240-265             24-25 deg
```

**Choice so far: `light_lead`.** Best or tied on every line. Peak 1.09-1.14x against 1.06-1.07x, and no swing back at
the stop (gyro under 2% backwards). Its stop goes 0.22x past zero, and that does not open the slack: the `now` move after
it reads 0.041-0.048 rad of travel, the same as every other same-way move.

**THE TRACKS HAVE SLACK, AND IT IS A DISTANCE, NOT A TIME.** The added time above is the same on every setting. Wheel travel
from the command until the body first turns, against the gyro on one clock:

```
   same way     n 14   0.042 rad   0.12 cm of track   first motion 101 ms
   reversal     n 8    0.561 rad   1.54 cm of track   first motion 363 ms   (6 of 8 at 0.53-0.59 rad)
```

Printed raw, `light_lead`, a reversal: wheels reach 4.05-4.68 rad/s (real radians) by 250 ms, body 0.00-0.02 rad/s until 300 ms.
At 350 ms the body jumps to 0.73 and the wheels DIP to 2.54 as the load lands. That is backlash. Both tracks read the same.
By calculation two tracks each travelling 1.56 cm over 0.168 m is about 10.6 deg of motor turning that never reaches the body,
per reversal. **Obs 14 is encoders, so it reads full speed about 300 ms before the body moves.** That fits the complaint in
CLAUDE.md 38 (the model thinks it moved before it did), and it is NOT proven to be the cause until something is driven.

The sim has no slack: with today's numbers it gives 340 ms against 358 same way, and its slowest corner (dead 6 steps, tau x 1.65)
is 460 ms against 504-612 on a reversal. Where the slack sits is not known: gearbox, hub or belt. 33 deg at the sprocket is far more
than gearbox play should be. It is assumed, not measured, that a straight-line reversal has the same slack. Straights were not flipped.

**Same-way numbers, sim against real, today's settings:** start 340 / 358, stop 360 / 355, turn on 36.5 / 35.3 deg. So 8.13's "the sim
is too fast" held for a raw step only, which the policy never sends. For the other settings the sim is mostly 20-55 ms fast.

**THE DEAD ZONE IS FAR LARGER THAN THE SIM'S, on a turn on the spot.** `measure_steering_response.py --phase a`, 2 s holds, 12.27 V:

```
   counts       1      2      3      4      5      6      8
   rad/s      0.20   0.41   0.61   0.82   1.02   1.23   1.64
   delivered   3%    15%    20%    42%    85%    98%    99%     mean of both ways; 2 counts read 4% and 25%
```

The sim has 84% at 1 count and 100% from 2, trained over 55-100%, so reality is OUTSIDE the range. Yaw below about 0.5-0.6 rad/s
barely happens from a standstill. **This reopens CLAUDE.md 17.1,** which threw out `characterize.py`'s 28% at 2 counts for 84% at 1. The
84% came from phase C: holds up to 15 s, carpet, 2.8 kg. Today: 2 s, wood, about 3.5 kg. Both can be true if a long hold breaks free,
which is NOT tested. 2 s is the one that matters at 80 ms decisions.

**Not known yet, and it decides the model:** whether this is pivot-only (dragging both tracks sideways) or bites when rolling too.
`--phase rs` measures it, added today.

**First move of a run:** `now` 534-540 ms against 354-362. On the right run the wheels went BACKWARDS first, -0.95 rad/s at 100 ms, positive
by 200 ms, with almost no slack travel (0.003 rad). The left run does not show that as clearly. So it is not the reversal slack. Cause not known.

**A bug in `delay_test.py`, fixed:** "roll on" used the virtual 0.044 m with real radians, so it read 1.6x long. The tool output pasted before
the fix carries the old scale. Corrected in 8.13's table. Forward `now` is 9.6 cm, inside the 8.4-11.1 cm taped.

**Weight:** no scale. Pranav's estimate is about 500 g over the sim's 3.0 kg, so 3.5 kg. Not applied yet.

**Next:** find out if the slack can be taken up by hand. If anything is tightened, run `flip` again. `--phase rs`. Then put the slack, the dead
zone and `light_lead` in the sim, re-run the suites and both gates, and train.

### 8.15 What went into the sim, 2026-11-04 night. APPLIED, GATED, NOT TRAINED, NOT DRIVEN

**Rolling and slow straights, 8.14's open question, measured** (`steering_rolling_2026-11-04.json`, wood, enclosure on, 12.27 V):

```
   counts                              1      2      3      4      5      6      8
   small turn while rolling at 2.5    35%   101%   102%    97%                        one trial each, 1.5 s holds
   slow straight, forward            113%    68%    75%    93%    97%    97%    99%
   slow straight, back                 0%    39%    83%   101%    99%   100%    98%
```

So the large dead zone is a turn-on-the-spot effect: a pivot drags both tracks sideways. `--phase rs` first printed "the deadband survives at
speed", from the mean of 35% and 101%, one trial each. That verdict was wrong and is fixed (`rolling_verdict`). Pranav checked the tracks by hand: both
have the same free movement and he believes it is by design, so nothing was tightened and the slack is trained.

**Applied.** `CMD_EMA` 0.5 and the push (`light_lead`), in the sim as `TankDynamics._lead` and on the robot as `cmd_lead.CommandLead`, on by default with
`--no-cmd-lead` for comparisons. Track slack per track. The dead zone as two tables by count, blended by how much the tracks oppose. Obs 13/14 from the motor
side, so they read speed through the slack as the encoders do. Weight 3.5 kg, an estimate; the timing was measured at that weight, so it only centres a range.

**Fit through the real class, chain `light_lead`, real / sim:** first motion same way 82 / 120, 63% same way 232 / 220, first motion reversal 324 / 320, 63% reversal
504 / 480-500, 37% on a stop 251 / 260, turn after it 24.4 / 25.5 deg. Dead 100 ms, rise 0.19 s on a pivot, fall 0.14 s, slack 0.55 virtual rad. **The 0.55 is a fit to the delay,
about 1.5x the 0.355 measured,** because the real wheels start up to 100 ms later on a reversal than the model's motor side does. Forward stop 7.2 cm against 6.4.

**With the randomisation, 1024 draws, p2/p50/p98 against real:** same way 160/240/340 ms (232), reversal 340/500/640 (504), stop 180/260/360 (251), turn after a stop 18/28/38 deg (24.4).

**Reward by term still favours driving,** levels 0-4, per decision: expert +0.286, parked -0.052, spinning -0.060, random -0.117. `yaw_rate` is 1.4% of the expert's mass.
The motor model costs 0.2% of a step on CPU.

**An independent review of the diff found, all fixed:** the sim turned the push off on any step inside the stop, where the robot only does so when forward was actually removed, so reverses
and pivots near obstacles were wrong (`lead_off` is now `vetoed`). **The push ignored a lowered speed cap**, so with the cap at 4.0 a command of 3.9 could write 8.18; `_apply_lead` now takes the cap from the
safety layer. The drive log did not record what reached the board (`wout` now does). `xc_plant.py` called a removed method. A crossing stall stopped reaching obs 13.

**Traps in the way to a run, all fixed:** `Tank_Train.ipynb` cloned `main`, which is the L2 world. Every command in it and in `colab_setup.md` said `--gimbal learned`, for a camera that has been removed, and the setup
notes had no `--max_level 4`. `verify_fixlists` 20.20 now requires `--gimbal off`. **`Tank_Train_Mid360.ipynb` in Drive, made before these tests, was pinned to `63d8110` with the old chain;** it carried one fix this tree lacked, `RAND_LEAN_SIDE_DEG`
had the wrong sign (+y is the robot's right on this inverted sensor), now applied here.

**Still assumed:** straight-line reversals have the same slack as turns. A long hold may break free of the dead zone (August's 84% came from holds up to 15 s), not tested. 1 count of differential while rolling read 35% on one trial, not modelled.
The first move after sitting still (534-540 ms against 354-362) is not modelled and its cause is not known.

### 8.16 Where the run is, 2026-11-04 night

**Commit `4099f84`. Running on the RTX laptop** (`user@100.99.140.65`, Precision 7680, RTX 4000 Ada 12 GB), started detached at 22:54 from `C:\Megatron_mid360_runs\run_train.ps1`, on its own copy
in `C:\Megatron_mid360`. It runs the sim suites, the scripted driver and 200 iterations on that GPU, then starts 4096 envs, 2000 iterations, level ceiling 4, gimbal off, and stops at the first failed gate.
Gates 1 and 2 passed there on CUDA (level 0 100.0%, ratio 0.847; level 1 96.9%, 0.855). Read it with `Get-Content C:\Megatron_mid360_runs\STATUS.txt` and `train.log` beside it. Checkpoints: `C:\Megatron_mid360_runs\logs\tank_v2_mid360`.

**Colab is the fallback,** not started: `Tank_Train_Mid360_4099f84.ipynb` in Drive (a copy in the repo), pinned to the same commit, with the A100 picked by hand. The Windows lock screen stops anyone starting it remotely, and Drive and the
secret need Pranav's own approval. The notebook `OLD_do_not_run_Tank_Train_Mid360_63d8110.ipynb` is the earlier copy, on the older chain.

**Speeds, from the event files:** the two earlier Colab runs 9,969 and 10,788 steps/s (08-24, 09-09), GPU not recorded; the Spark 2,669 (08-30). The laptop about 4,000 on earlier code, from a note in the old notebook. Nothing has been measured on `4099f84` yet.
**Past runs flattened early:** `mean_level` 3.9 by iteration 300-600, reward still climbing to about 2000.

**The real speed, `4099f84` on the laptop:** 1,400 steps/s on the slow cores, 4,000 on the fast ones (CLAUDE.md 43), 6.8 GB of 12. So about 24.6 s an iteration and 13.7 hours for 2000. Started 23:34:32 on 11-04, moved to the fast cores at 23:44.

**STOPPED BY PRANAV at 11:23 on 11-05, iteration 937 of 2000. The last checkpoint is `model_900.pt`,** on the laptop in `C:\Megatron_mid360_runs\logs\tank_v2_mid360\2026-11-04_23-35-09` and copied to the Mac in `Megatron_mid360_data/training/2026-11-04_23-35-09`. At iterations 881-921, with exploration noise: 78% finished, 21% bumped, 17% timed out, 3.31 goals an episode, level 3.96. Not graded frozen yet.
**The speed halved from iteration 524, about 04:15:** 3,100 to 1,200-2,100 steps/s, GPU 65 W to 38 W, while the battery fell from 94% to 8% on mains, then charged at only 2-3 W. So the charger most likely could not carry the load. Not proven; which charger was fitted is not known. Resume with `--resume_ckpt`, `--start_level 3`, `--max_level 4`, `--gimbal off`, then `fast_cores.ps1`.
