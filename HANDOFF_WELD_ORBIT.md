# HANDOFF_WELD_ORBIT.md - pick up the weld orbit exactly where Pranav left off

Rewritten 2026-10-06 11:10 for the next Claude session; every state line
below was checked on the robot at that time. The full design and every
measurement are in `WELD_INSPECTION.md` sections 7 and 8 (8.10 to 8.16
are the 2026-10-05 hardware day). This file is the STATE, the open
questions and the order of work.

---

## 0. Rules, read before touching anything

- **Branch `weld-inspection`, worktree `/mnt/ssd/Megatron-weld`.**
  `/mnt/ssd/Megatron` stays on `main` and runs the robot stack
  (`run_tank.sh`); never `git switch` it, other sessions share it.
- **Weld work is logged in `WELD_INSPECTION.md`**, not in main's CLAUDE.md,
  not in memory files, not in published artifacts (Pranav, 2026-10-01).
  Log each change there as it is made.
- **NOTHING FROM 2026-10-02 OR 2026-10-05 IS COMMITTED.** Commit only when
  Pranav asks; he has not been asked again since 10-02. Uncommitted:

  ```
   M CLAUDE.md                     3 lines: points at this file first
   M WELD_INSPECTION.md            sections 7 and 8 (8.1 to 8.16)
   M run_all_tests.py              registers test_weld_orbit/_lock/_base
   M gimbal_driver.py / gimbal_link.py / gimbal_server.py   the lamp command (T:132)
   M tests/test_gimbal_driver.py / tests/test_gimbal_link.py
  ?? weld_orbit.py         the maths: geometry, gimbal lock, controller, mission
  ?? weld_orbit_run.py     THE PROGRAM: --mode plan / track / orbit / boresight
  ?? weld_orbit_sim.py     simulated AMR + node + gimbal + rendered camera
  ?? weld_lock.py          the IMAGE lock: floor patch, or an ArUco marker
  ?? weld_base.py          drive the AMR on wheel odometry with the LiDAR OFF
  ?? lens_view.py          live camera page :8092: focus, exposure, "Record this aim"
  ?? blackfly.py           camera wrapper;  weld_develop.py: raw frames -> pictures
  ?? weld_aim.json         THE RECORDED AIM (the run defaults), + .bak
  ?? weld_camera_mount.json  the Blackfly's pan/tilt zeros, + .bak
  ?? tests/test_weld_orbit.py (55)  test_weld_lock.py (40)  test_weld_base.py (20)
  ?? HANDOFF_WELD_ORBIT.md  this file
  ```

- House style: say **AMR**, never "tank", in anything Pranav reads; **no em
  or en dashes** anywhere, comments included; commands with **real paths**;
  numbers with their derivation beside them.

---

## 1. Where Pranav left off (2026-10-05 evening)

He is trying to get **one full real lap**: the AMR drives a circle round a
13 x 14.5 cm weld plate (about 1 cm thick) while the Blackfly on the gimbal
stays locked and centred on the weld and captures 36 stations (one every
10 deg). Four real attempts on 10-05, none finished:

| run | how far | why it stopped | fixed? |
|---|---|---|---|
| 13:06 | 18 deg, 6 frames | auto lock sat on carpet beside the plate, then the match faded | yes: Start now requires the operator to CLICK the weld (8.14) |
| 14:38 | 2 s | believed heading jumped 8 deg on an encoder spike; then ONE blank gimbal reading aborted | yes: pose bracketing, clamped rate model, blank readings ignored (8.15) |
| 15:08, 15:10 (+1) | 0 | "no progress... watchdog_odom": **the LiDAR's network link went down at 14:45:38** and the pose froze | the cause is PHYSICAL; the runner now says so and refuses Start (8.16) |

**None of the 8.14/8.15 fixes has run on the AMR yet**, because every
attempt since was stopped by the dead LiDAR link. The last thing he was told:
reseat the LiDAR's network cable at both ends, check the LiDAR is powered and
spinning, check the link, then say so and Claude restarts the stack.

His last question, answered: **with or without the printed markers?** Answer
given: accuracy is the same (sim: weld 2.5 to 3.5 mm from frame centre either
way); the difference is whether the lap FINISHES. Try without first, it costs
nothing: `--lock auto` (the default) uses a marker if one is in the picture
when he clicks. If the AMR stops on "weak match" or "lost", tape a marker on
the PLATE TOP (not the carpet: the 1 cm step makes the weld wander ~1.5 cm),
within ~5 cm of the weld, matte paper. Sheet:
`/mnt/ssd/weld_captures/aruco_markers_A4.png` (ids 0 to 5, 3 cm, print at 100%).

---

## 2. State right now (checked 2026-10-06 11:10)

| thing | state | what to do |
|---|---|---|
| Jetson | **rebooted 2026-10-06 10:27**: nothing of ours running (no node, no FAST-LIO, no runner) | start the stack when the link is up, section 3 |
| **LiDAR link** `enP8p1s0` | **STILL DOWN**: `carrier` 0, last kernel event `link down` 2026-10-05 14:45:38, and a reboot did not bring it back | physical: cable or LiDAR power. Blocks every lap with the LiDAR. Check: `cat /sys/class/net/enP8p1s0/carrier` must print 1 |
| **system disk `/`** | **36 MB free of 56 GB (100%)** | DANGER: Claude Code writes tool output under `/tmp/claude-1000` on `/`; at 0 bytes every tool call fails (happened 10-02). Pranav must free space (no passwordless sudo): `sudo apt clean` (apt caches ~190 MB incl. a 36 MB tailscale .deb), `sudo snap remove chromium` (~1.5 GB), `~/.vscode-server` (5.3 GB). `~/scans` is his data, never touch |
| SSD `/mnt/ssd` | 816 GB free | ALL output goes here |
| Pi 5 | rebooted 10-06, `gimbal_server.py` running (pid 1000) from `~/megatron_bench` | `ssh pi5` works from the Jetson with no password (key `~/.ssh/id_ed25519_pi`, Tailscale 100.127.194.60) |
| Blackfly | plugged in (`lsusb` 1e10:4000), `usbfs_memory_mb` 1000 | free to open |
| lamp on the gimbal | **does not light**. `T:132 {"IO4","IO5"}` is accepted by the board and changes nothing | ASK Pranav how he switches it from the Pi (script, GPIO pin, command) |
| DGX | key `~/.ssh/id_ed25519` still not accepted | only if he wants Isaac Sim |

---

## 3. How to run the next lap (exact commands)

The recorded aim (`weld_aim.json`, 2026-10-05 12:36) IS the run's defaults:
**AMR centre 0.5953 m from the weld (50 cm from the AMR's SIDE), weld on the
AMR's RIGHT, so it circles clockwise**, gimbal held at pan -80 / tilt 30,
weld height 1 cm, zone side 0.145 m. Nothing to type for those.

1. LiDAR link up (`cat /sys/class/net/enP8p1s0/carrier` prints 1).
2. Robot stack, from main's tree, **without `--gimbal`** (the runner owns
   the gimbal; the node's gimbal thread would fight it). It handles the
   LiDAR-then-FAST-LIO start order. Last time it was run in the background
   with its log at `/mnt/ssd/weld_captures/run_tank.log`:

   ```
   cd /mnt/ssd/Megatron && ./run_tank.sh --drive
   ```

   Check it: `curl -s localhost:8080/api/state` shows `"safety":{"state":"ok"`.
3. Pranav parks the AMR as recorded (50 cm from its right side to the weld).
4. The orbit (needs the camera free: stop `lens_view.py` first):

   ```
   cd /mnt/ssd/Megatron-weld
   /mnt/ssd/tank_venv/bin/python weld_orbit_run.py --mode orbit --exposure-us 8000 --gain-db 40
   ```

   8 ms / 40 dB is what lap 2 used with no lamp (5 ms / 44 dB was too
   grainy). Smear while moving at 8 ms is several pixels; that is the cost
   of having no light.
5. He opens `http://192.168.94.77:8092/` (Tailscale `100.91.139.105:8092`),
   **clicks on the weld bead** (not the carpet, not the plate edge), waits
   for "locked", presses **Start**. Start is refused with a reason if he has
   not clicked or if the node's safety state stops the wheels.
6. Results land in `/mnt/ssd/weld_captures/orbit_<date>/`. Develop:
   `/mnt/ssd/tank_venv/bin/python weld_develop.py /mnt/ssd/weld_captures/<run folder> --best-only`

**Without the LiDAR** (link still dead, or he wants a bench test):
`weld_base.py` stands in for the node on :8080, driving on wheel odometry.
NOTHING STOPS FOR OBSTACLES in that mode, and it refuses to start if :8080
is busy or the motor board is missing (8.13):

```
cd /mnt/ssd/Megatron-weld && /mnt/ssd/tank_venv/bin/python weld_base.py
```

then the same orbit command; the runner detects wheel odometry and widens
how far the image lock may move the weld (0.25 m instead of 0.10).

**To change focus, exposure or the aim**: `lens_view.py` (same :8092 page,
holds the gimbal and the lamp, "Record this aim" writes `weld_aim.json` and
`weld_camera_mount.json` with backups). 8.10 to 8.12.

---

## 4. Open, in order

1. **LiDAR link** (blocking). If it drops again when touched or when the AMR
   moves, the connector needs securing, not reseating. CLAUDE.md 21.7/28.5's
   "FAST-LIO died ten minutes in" may have been this same link; check with
   `journalctl -k | grep enP8p1s0` the next time it happens.
2. **Free the system disk** (section 2).
3. **The first full lap**, without markers, then with one if it stops.
   Read the run's `track.jsonl` and the console output: the lock score per
   station, aim error, radial error, where it stopped and why.
4. **The lamp**: how is it switched? Wire that into `LightKeeper` /
   `gimbal_server.py` (copied to the Pi by hand, `~/megatron_bench`, originals
   kept as `*.bak-2026-10-05`). With light, exposure can drop toward 2 ms.
5. **Stop-and-shoot** every 30 to 45 deg: Pranav's SECOND test, after a
   moving lap works: `--station-deg 45 --pause-s 0.6`.
6. Later, asked for but not started: the AMR drives to the zone by itself,
   and from one weld to the next.
7. Commit, when he asks.

---

## 5. Traps that cost time

- **Only ONE process can open the camera**: `lens_view.py`,
  `weld_orbit_run.py`, `focus_assist.py`, `blackfly_probe.py`. Stop one
  before the next or it fails "no GenICam camera found".
- **`pkill -f lens_view.py` killed Claude's own shell** (the pattern matched
  the shell's command line, exit 144). Kill by PID:
  `pgrep -f "^/mnt/ssd/tank_venv/bin/python -u lens_view.py"`.
- **Do not open a browser on the Jetson's own screen**: the system disk is
  full. Give Pranav the URL for his laptop.
- **The gimbal**: parks after 2 s without a command (anything holding an
  angle must keep sending); **30 deg down is a firmware stop**, and the
  recorded aim sits AT it (30.77 measured: the servo sags past the command),
  so drifting inside the circle drops the weld low and the stop cannot
  follow (shots wait); backlash ~1 to 2 deg; ~2.5% of server readings are
  blank (now ignored up to 1 s).
- **FAST-LIO's pose is ~0.29 s old and the encoder yaw rate spikes as the
  AMR starts.** The runner places each camera frame between the two poses
  that bracket it (never extrapolates) and clamps the measured rate to a band
  round its own command. Do not "simplify" either away (8.15).
- **After any LiDAR silence, restart the whole stack**: FAST-LIO started
  into silence does not recover (CLAUDE.md 11.5).
- `tank_camera_mount.json` is the D455's; the Blackfly uses
  `weld_camera_mount.json`.
- Aravis must run in ASYNC USB mode; GenICam `BayerRG8` is OpenCV's
  `COLOR_BayerBG2BGR`.
- One simulated run is a draw: assert over several seeds.
- The Pi's `date` reads one hour ahead of the Jetson's (timezone setting);
  the weld path stamps gimbal readings on arrival, so it does not matter
  here.

---

## 6. Verified, and not

Verified on 2026-10-05 (final code): `tests/test_weld_orbit.py` **55/55**
(incl. the new "LiDAR goes silent" case), `tests/test_weld_lock.py` **40/40**
(incl. the marker lock: found from all 36 sides, weld within ~1 mm; a full
marker lap 36/36), `tests/test_weld_base.py` **20/20**, gimbal link and
driver suites with the lamp checks. `run_all_tests.py` was last run earlier
on 10-05 (41 passed, 1 known failure: `test_camera_planner.py` fold timing,
CLAUDE.md 28.8, 3 skipped), NOT after the last changes.

NOT verified:

- **no lap has finished on the AMR**; the 8.15 fixes, the marker lock and
  the refuse-Start-on-safety check have never run on hardware
- the lamp has never lit from software
- pan/tilt zeros come from one taught pose (Newton solve on the recorded
  aim), not a multi-pose calibration; camera height 0.4064 m is tape;
  intrinsics are the spec sheet (9124 px)
- track vibration is not in the sim; real smear is unmeasured beyond the
  13:06 lap's 6 frames (`orbit_2026-10-05_13-06-13/contact_sheet.jpg`)
