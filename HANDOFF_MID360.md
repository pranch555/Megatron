# HANDOFF_MID360.md - where the Mid-360 data collection stands

Written 2026-11-03, about 01:30 CST, at the end of session
`084d202e-2d71-4a64-973c-fa745bf0654f`. Full transcript, if a detail is missing here:
`~/.claude/projects/-Users-pranav-Downloads-Megatron/084d202e-2d71-4a64-973c-fa745bf0654f.jsonl`

> **2026-11-04 night: THE RETRAIN IS RUNNING ON THE RTX LAPTOP, COMMIT `4099f84`. READ `MID360_PLAN.md` 8.16 FIRST, then 8.14 and 8.15.**
>
> **2026-11-04: TRAINING WAITS ON THE MOTOR DELAY TEST.** `MID360_PLAN.md` 8.13 says what is measured, what
> is not, and the four commands Pranav runs next, with the LiDAR on.
>
> **2026-11-03 cross-check: read `MID360_PLAN.md` section 8 before using any number below.**
> It corrects several of them. The sim's view of the world is the largest gap.
> All recordings are now also on the Mac, `/Users/pranav/Downloads/Megatron_mid360_data/`, 10 GB,
> checksums matched. Section 3 below is out of date: **the 3S pack ran flat at about 08:46 on
> 2026-11-03 with the motor server still up, about 10.5 h after it started, so nothing is
> running.** The node has no low-voltage stop. Do not leave it running unattended on the pack.

**Read order:** this file, then `MID360_PLAN.md` sections 1, 6 and 7, then `CLAUDE.md`
section 40. Section 3 below is a snapshot, so check it before acting on it:

```
ssh jetson1@100.91.139.105 'bash /mnt/ssd/tank_tmp/state.sh'
```

## 1. The goal

Measure everything the retrain needs from the AMR with its new Livox LiDAR, change
the simulator to match, then train. Where it stands:

```
   hand driving with no LiDAR needed          DONE, driven (CLAUDE.md 40)
   Livox driver and FAST-LIO running          DONE (the sensor is device type 35)
   motion data: lag, yaw, stops, starts       DONE, enough for the retrain (PLAN 6, 7)
   parked checks: tape done; board, pole, box SKIPPED, Pranav's call, in the model instead
   why the pose is 1.3 s late on some starts  NOT FOUND, worked around
   simulator changed to match                 DONE 2026-11-03, MID360_PLAN 8.11
   both gates on the new sim                  PASSED 2026-11-03
   retrain                                    NOT STARTED, needs a push first
```

## 2. What Pranav decided. Do not reopen these.

- **The LiDAR mount stays as it is**: upside down, about 14.4 deg tilt. Train for it.
  Do not suggest moving it.
- **The iPhone app** is built and on the phone, CLAUDE.md 42. Its status service is not
  installed at boot until Pranav says so.
- **The AMR can rest up to about 2 deg off**, leaning front or back depending on how it
  stopped. Training has to account for that.
- **The battery is 3S.** The 4S note in CLAUDE.md 26.5 is not what is fitted.
- **FAST-LIO stays** (no Point-LIO), from CLAUDE.md 38.
- Earlier standing rules: no em or en dashes anywhere; user-facing copy says AMR, never
  tank (code names stay); commit or push only when asked; `romm images/` is private and
  never committed. In chat, Pranav wants plain language.

## 3. State right now (snapshot, 2026-11-03 01:24)

| What | State |
|---|---|
| Motor server | **RUNNING, ARMED.** `run_tank.sh --drive`, no-LiDAR mode, up since 11-02 22:16. Node pid 12853 on :8080, doors and twins pid 12829 on :8090. Wheels are at zero until someone holds a key in the console. |
| Its log | `logs/drive_v3_2026-11-02_22-16-52.jsonl`, 711 MB and growing about 230 MB an hour |
| Battery | 12.62 V |
| LiDAR | powered, answering at 192.168.1.167 |
| Driver, FAST-LIO, recorder | all stopped, nothing recording |
| Git | Mac and Jetson both on `9695352`. **NOTHING FROM THIS SESSION IS COMMITTED.** |
| Files | Every changed file is the same on both machines (checked by md5) |
| Console | http://10.0.0.233:8080 (AMR map), http://10.0.0.233:8090 (doors). Tailscale 100.91.139.105 works too. Pranav drives from Safari on the Mac. |

The uncommitted work: `CLAUDE.md FLOWCHART.md README.md control_node_v3.py run_all_tests.py
run_tank.sh safety.py tests/js_home.mjs tools/flowchart.py twin_server.py web/app.js
web/home/home.js web/home/home_logic.js`, plus new `HANDOFF_MID360.md MID360_PLAN.md
mid360_capture.py tests/test_no_lidar.py wheel_odom.py tools/mid360/`.

**Tests, on the Mac, 2026-11-03:** `verify_fixlists.py` ALL 452 pass, the first time it
has run to the end since 28.1. `run_all_tests.py` 41 passed, 1 failed: the failure was
`test_flowchart.py`, because I added `tools/mid360/` while the suite ran and the chart went
stale. Regenerated, and that test then passes alone; the full suite was not run again after
it. On the Jetson the same suite last read 40 passed, 2 failed (the camera planner timing,
CLAUDE.md 28.8, plus the same flowchart check, since fixed). **Nothing here has been driven
since those last edits, but none of them touch the control path.**

## 4. Two questions Pranav has not answered

Ask these first.

1. **Stop the motor server?** The parked checks do not need it. I recommended stopping
   it. Once it stops, `extract_drive3.py` cannot be run again on this log (section 7).
   That costs nothing: every drive with LiDAR data is already extracted.
2. **Commit this session's work?** I offered and got no answer. Keep the recordings and
   the 711 MB log out of git. Check for another session's work first
   (`parallel-sessions-same-tree` in memory).

## 5. What is left, in order

**1. Parked checks. LiDAR on, no driving, Pranav places things.** MID360_PLAN section 2.

- A flat board at 0.5, 1, 2 and 3 m by tape (range scale).
- A real pole, 3-5 cm wide, at 0.5, 1 and 2 m (referees the virtual pole).
- A real box at 0.15 to 0.5 m, front and sides (referees the near-field table).
- Tape: LiDAR centre to chassis centre, forward and left.

The tool is `mid360_capture.py record --seconds 30`. It reads raw packets, so the driver
must be stopped first because they bind the same ports. **Its `report` has no reader for
a real board, pole or box**: only floor numbers and a virtual pole. Write that reader; it
needs the object's returns picked out of the capture's npz.

**2. Why the pose is 1.3 s late on some starts.** Same sitting, since it also needs the
LiDAR on and the AMR parked. `/mnt/ssd/tank_tmp/lag_watch.sh` has never been run: six
fresh starts, each recording age, UDP drops, shared memory maps and CPU. What is known
(PLAN section 5, 7): it flips per DRIVER START, clean 17-31 ms, bad 1319-1353 ms; replay
never shows it; it happened before any driving; UDP drops were +0 on bad and clean
starts alike, which weakens the lost-fragments idea. It does not block training. It does
block the AMR driving itself on this sensor, unless the age check stays in the chain.

**3. Change the simulator.** Nothing below is applied. "Measured" means on this sensor.

| Sim name | Today | What we found | Note |
|---|---|---|---|
| `SENSOR_FORWARD_OFFSET_M` (`sensor_fan.py`) | 0.0575 | **Two numbers now (PLAN 8.2).** Pose offset (IMU) 11.0-12.3 cm ahead, 2.1-2.3 cm right. Ray origin (LiDAR) 8.8-10.1 cm ahead, on the centre line | Tape first. `LIDAR_AHEAD_OF_CHASSIS_CENTRE_M` 0.09 must move with it or the import check fails (CLAUDE.md 14.9) |
| `floor_plane.LIDAR_HEIGHT_M` | 0.249 | **0.30**: it anchors on /Odometry z, which is the IMU (0.301 m measured). The LiDAR itself is 0.260-0.264 m | PLAN 8.2 |
| `RAY_MAX_M` | 3.0, no pitch | **Band limit dead ahead is 1.63 m, not 2.2** (that is the floor). Model reach 1.32 m, real first sight p50 0.80 m. Use the hit table in PLAN 8.1 | Measured |
| Chassis lean | not modelled | parked nose 14.12-14.87 deg, side 0.03-1.47 deg over the day | By calculation 2 deg swings forward reach 1.7-3.0 m. Randomise per episode |
| `SENSOR_DEAD_ZONE_M` | 0.36 | 0.09-0.25 m by calculation | Box check referees it |
| `LIVE_FOV_DEG` | 200 | **Blind only about 180 +- 15-30 deg** (PLAN 8.2). `sim_grid.SENSOR_FOV_RAD` is a separate literal, and raising it trips an assert and weakens `reverse_blind` | Measured parked |
| `RAY_NOISE_STD_M` | 14.5 mm | floor residual 4.9 mm, an upper bound | |
| `THIN_HIT_PROB` | 0.25 flat | about 1.0 up to 1 m, then depends on direction | Virtual pole; the real pole referees it |
| `RISE_TAU_KNOTS` | 0.201, 0.161, 0.061 s, tracks in the air | 140-180 ms on the floor, nearly flat with speed | **A hard start is outside the trained range** (PLAN 7) |
| Wheel dead time | none | 70-110 ms on every start and stop | **Not in the sim at all.** Cause unknown |
| `FALL_TAU_S` | 0.2609, trains 163-430 ms | dead plus tau 230 ms, gyro 227 ms | Inside the range. Its shape differs, its size does not |
| `POSE_LAG_STEPS_RANGE` | 40-400 ms | clean pose age 25-31 ms, 10 Hz | The lag inside the estimator during transients is not separated yet |
| `YAW_GAIN` | 0.2583 | pivots 0.2589-0.2600, arcs 0.2636 | No change needed |

One design question comes with the horizon: the rays ahead will now run out at about 2.2 m
while the side rays reach their 3.0 m clip. Check what that does to the observation before
training. **The L2 calibration files do not apply to this sensor**: `tank_level_calib.json`,
`tank_yaw_align.json`, `tank_lidar_offset.json`.

**4. Both gates, then the retrain.** CLAUDE.md 14.7 and 22.10 defect 4 make them mandatory
when the observation changes. The Mac now has torch 2.6.0, rsl_rl and tensordict on
`python3` (pyenv 3.10.9), so 25.7's "no torch on the Mac" is out of date:

```
python3 expert_gate.py --num_envs 64 --episodes 64 --device cpu
python3 train_v2.py --num_envs 64 --max_iterations 200 --device cpu
```

**5. Before the AMR drives itself on this sensor.** `run_tank.sh --lidar` only knows `none`
and `l2`, so it needs a Mid-360 chain, with the pose age check from `mid360_go.sh` in it.
With no LiDAR **nothing stops the AMR for obstacles**. And the SIGTERM hole below.

**6. The iPhone app** is built: CLAUDE.md 42 says what is left.

## 6. How to do things

Edit on the Mac in `/Users/pranav/Downloads/Megatron`, then `scp` to
`jetson1@100.91.139.105:/mnt/ssd/Megatron/`. The scripts run from `/mnt/ssd/tank_tmp/` on
the Jetson; `tools/mid360/` is the saved copy, so they survive and can be read here.

```
# Motor server (hand driving, no LiDAR needed)
ssh jetson1@100.91.139.105 'nohup python3 /mnt/ssd/tank_tmp/amr_start.py --drive > /dev/null 2>&1 < /dev/null &'
ssh jetson1@100.91.139.105 '/mnt/ssd/tank_tmp/amr_stop.sh'               # clean stop

# Record a drive. Restarts until the pose is clean, then prints READY.
ssh jetson1@100.91.139.105 'rm -f /mnt/ssd/tank_tmp/mid360_drive.pids; /mnt/ssd/tank_tmp/mid360_go.sh'
ssh jetson1@100.91.139.105 '/mnt/ssd/tank_tmp/mid360_drive.sh stop'      # bag closes first

# Read a drive: extract on the Jetson, copy the npz, run the tools here
python3 /mnt/ssd/tank_tmp/extract_drive3.py <bag>/<name>.db3 <drive log> <out.npz>
python3 tools/mid360/drive2_report.py <npz>    # streams, lag, yaw gain, lean, starts
python3 tools/mid360/drive3_more.py <npz>      # nose direction, sensor position
python3 tools/mid360/edges.py <npz>            # dead time and tau, on the log's clock
python3 tools/mid360/stops.py <npz>            # coast after a key release

# Raw parked capture. The driver must be stopped.
/mnt/ssd/tank_venv/bin/python mid360_capture.py record --seconds 30
/mnt/ssd/tank_venv/bin/python mid360_capture.py report /mnt/ssd/mid360_captures/<name>.npz
```

The extractor sources ROS, so on the Jetson run `source /mnt/ssd/tank_ros_ws/tank_env.sh`
first. `tools/mid360/mid360_probe.py` asks the sensor who it is, read only, no root.

**What makes a good drive for stops and starts:** hold one key, let go, wait about 2 s fully
stopped. Pressing two keys gives an arc, which is neither a straight nor a pivot.

## 7. Traps that cost real time here

- **Never open a recording's `.db3` while it records.** `bag_age.py` did, and the recorder
  died with `database is locked`, losing a drive. Check with `stat` only.
- **Confirm the recording covers the drive.** One bag hit its limit 11 minutes before the
  driving began and closed cleanly, so it looked fine. Start right before driving, and tell
  Pranav plainly when to start. Never end a turn silently at that point.
- **Check the pose age after every driver start** (`mid360_go.sh` does).
- **SIGTERM on the node leaves the motors running.** It has no handler, skips the stop, and
  the board holds its last speed with no timeout. Use `amr_stop.sh`. Not fixed in the node:
  the fix is a SIGTERM handler that sets `ctl._stop`.
- **Never type a process pattern on a command line containing that same text.** `pgrep -f`
  or `pkill -f` then matches your own shell; it killed mine twice. Put it in a file and run
  the file. `lw_clean.sh` exists for this.
- **`extract_drive3.py` needs the same motor server still alive.** It works out the wheel
  log's clock from the live `/api/state`. A restarted server gives a different clock, and
  an extract after that would be wrong or fail. The existing npz files already hold theirs.
- **Wheel-log time against gyro time may be 40-50 ms off**, or the gyro has its own delay
  (PLAN 6). Do not quote wheel-against-gyro lags. `edges.py` stays on one clock on purpose.
- **Logged encoder speeds are a 150 ms window**, so they lag by 75 ms and smear 75 ms of
  speed past a stop. `stops.py` wheel figures still include that; PLAN 7 removes it.
- **Do not use FAST-LIO's summed path**: jitter plus the sensor swinging 11-12 cm in pivots.
  Use net displacement. The "fake path" line in `drive3_more.py` is only valid if the first
  45 s are parked, and drive 4's are not.
- **`lag_ab.sh` and `fastdds_shm.xml` are invalid**: forcing shared memory stopped programs
  finding each other, and they left 8 drivers running. Not saved to `tools/mid360/`, nor is
  `bag_age.py`.
- **A GateGuard hook** blocks the first Bash of a session and the first edit of each file,
  asking for facts. State them and retry; it then lets the call through.

## 8. Where everything is

**Jetson only, not backed up, not in git:**

| What | Where |
|---|---|
| Parked 20 min baseline, delay present | `/mnt/ssd/bags/mid360_2026-11-02_22-31-33` (4.6 GB) |
| Crashed, ignore | `/mnt/ssd/bags/mid360_2026-11-03_00-05-45` |
| Drive 3: 59 s driving | `/mnt/ssd/bags/mid360_2026-11-03_00-57-07` (514 MB) |
| Drive 4: stops, 124 s driving | `/mnt/ssd/bags/mid360_2026-11-03_01-07-50` (700 MB) |
| The L2's last bag, for reference | `/mnt/ssd/bags/l2_2026-10-19_14-45-46` |
| Extracted drives | `/mnt/ssd/tank_tmp/drive2.npz`, `drive3.npz`, `drive4.npz` |
| Wheel log for all of it | `/mnt/ssd/Megatron/logs/drive_v3_2026-11-02_22-16-52.jsonl` |
| Raw captures | `/mnt/ssd/mid360_captures/` (169 MB): `parked`, `mountcheck`, `afterdrive2` |
| Per-start logs | `/mnt/ssd/Megatron/logs/`: `livox_s_*`, `fastlio_mid360_*`, `bag_mid360_*` |

**ROS workspace, outside the repo.** Snapshots with the stock versions beside them are in
`tools/mid360/ros_config/`. The live copies are in both `src` and `install`:

- `FAST_LIO_ROS2/config/mid360.yaml`: blind 0.10, filter sizes 0.3, `extrinsic_est_en`,
  `path_en`, `map_en`, `scan_bodyframe_pub_en` all false.
- `livox_ros_driver2/config/MID360s_config.json`: host 192.168.1.50, sensor 192.168.1.167.
- The launch that works is `msg_MID360s_launch.py`. The plain Mid-360 config silently waits
  forever, because the sensor reports device type 35.

**In the repo:** `wheel_odom.py` (dead reckoning), `tests/test_no_lidar.py` (49 checks),
`MID360_PLAN.md` (every measurement), `mid360_capture.py`, `tools/mid360/`.

**Memory:** `iphone-app-after-training-data`, `mid360-mount-frozen`,
`explain-in-simple-terms`, `parallel-sessions-same-tree`, `mid360-handoff`,
`recording-discipline`.
