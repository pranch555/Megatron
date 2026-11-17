# The next data session with the AMR (prepared 2026-11-17)

What it is for: the data a new phase-1 model needs, so the simulator can be
corrected before the retrain. CLAUDE.md sections 48 and 50 say why each part
exists. Four parts, in this order, because the first three need the LiDAR's raw
ports and an AMR that is not moving under its own power:

| Part | What it answers | Time |
|---|---|---|
| 1. Obstacle checks | is the sim's view of the Mid-360 (`sim/mid360_view.py`) right, and does a person walking past get forgotten | about 30 min |
| 2. The late pose | why FAST-LIO starts 1.3 s late on some starts | about 6 min |
| 3. Motor gaps | the three motor behaviours the sim still guesses | about 6 min of tests, 10 with setup |
| 4. Test course | why FAST-LIO's position slipped, and the score a new model must beat | about 30 min |

Every command below runs on the Jetson. Paste them as they are.

## 0. Before the AMR is in the room

- Battery charged (3S, at least 11.8 V; `motor_bridge` reads it).
- On the Jetson: `cd /mnt/ssd/Megatron && git pull`
  **If it says "refusing to merge unrelated histories"**: GitHub's history was rewritten
  between 11-12 and 11-17 (same files, new commit ids; CLAUDE.md 50). Check nothing tracked
  is changed with `git status` (new logs are fine), then:
  ```
  cd /mnt/ssd/Megatron && git fetch origin && git reset --keep origin/mid360-retrain
  ```
  `--keep` refuses rather than lose any change you have not committed.
- Run the suites that only run on Linux, which have not run against the 2026-11-17 changes:
  ```
  cd /mnt/ssd/Megatron
  /mnt/ssd/tank_venv/bin/python run_all_tests.py
  ```
  `test_bag_record`, `test_no_lidar`, `test_motor_gaps`, `test_delay_test` and
  `test_amr_status` must pass here. The camera planner's fold timing fails on the
  Jetson as it always has (CLAUDE.md 28.8).
- At least 20 GB free on `/mnt/ssd`: `df -h /mnt/ssd`
- One free check on real data, before anything is placed (it reads the capture the
  sim's view table was made from, and should say NOT_FOUND):
  ```
  cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py report /mnt/ssd/mid360_captures/mid360_2026-11-03_22-23-03_enclosure.npz --object pole --range 1.30 --bearing 0 --width 0.05 --empty none
  ```

## 1. Obstacle checks (parked, LiDAR on, NOTHING else running)

The capture reads the LiDAR's raw packets, so `./run_tank.sh` must be stopped.
Park the AMR on the wood floor with about 1.5 m clear in front and to each side,
and **do not touch it again until the last capture**: every capture is compared
with the first, empty one.

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py plan
```

It prints 21 captures in order, each with its own `record` command, the tape
distances and the gap to the AMR's body: the empty room first, then a board, a
3-5 cm pole, a 10-20 cm box, and last a person walking past (stay behind the AMR
for 10 s, stop 2 s at three spots about 1 m in front, then leave out of view).
Pass the real object sizes to `plan` (`--board-width` and the others it lists).

Afterwards, the whole folder at once (this picks the newest obstacles folder):

```
cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py summary $(ls -d /mnt/ssd/mid360_captures/obstacles_* | tail -1)
```

## 2. The late pose (parked, nothing running)

```
cd /mnt/ssd/Megatron && bash tools/mid360/lag_watch.sh
```

Six fresh starts of the driver and FAST-LIO. The last line counts clean starts
against late ones; the logs are in `logs/lag_watch_<stamp>/`.

## 3. Motor gaps (on the floor, LiDAR powered for its IMU, driver and motor server off)

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py --check
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py reversal-straight
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py long-hold --counts 1
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py long-hold --counts 2
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py long-hold --counts 3
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py first-move
/mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py --report-all
```

`--check` moves nothing. reversal-straight needs 0.5 m clear ahead and 0.3 m
behind and takes about 32 s; each long-hold about 42 s turning on the spot (0.5 m
circle); first-move about 2.3 min, mostly sitting still on purpose. Move the AMR
back to its spot between runs if it has wandered. Each prints the sim's current
value beside the measurement and names the constant to change.

## 4. The test course (the AMR drives itself; recording is automatic)

```
cd /mnt/ssd/Megatron && ./run_tank.sh --lidar mid360 --drive
```

Check the banner says `RECORDING:` with a path, and open the console. In a second
terminal, find a clear spot first (`spot_check.py`: at least 0.7 m in every
sector), then run the built-in courses from it:

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python spot_check.py
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py run open180
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py run square
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py run straight
```

Then a course through the narrow passage where the 2026-11-09 drive slipped, and
one through the cluttered part of the room. Drive each route once by hand in
MANUAL, marking the spots as you go, then let it run:

```
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py mark passage start
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py mark passage middle
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py mark passage end
/mnt/ssd/tank_venv/bin/python tools/mid360/course.py run passage
```

Repeat each course two or three times if the battery allows. If the AMR stops
with "FAST-LIO's pose disagrees with the wheels", that is the slip this session
is here to catch: note the time, clear the estop on the console, and carry on.
Ctrl-C on `run_tank.sh` at the end closes the recording first.

## 5. After

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python tools/mid360/session_report.py
```

It scores every course leg against the drive log and checks the recording
closed. Then copy everything off before anything else touches the SSD:

- the newest `/mnt/ssd/bags/mid360_*` folder (the LiDAR, IMU and pose recording)
- the newest `/mnt/ssd/mid360_captures/obstacles_*` folder and every `/mnt/ssd/mid360_captures/gaps_*`
- `logs/` (the drive log and its `.report.json`, `logs/courses/`, `logs/lag_watch_*`)

The recording is what lets FAST-LIO be replayed offline to find the slip, and the
captures and motor numbers are what the simulator gets corrected with before the
new phase-1 model is trained.
