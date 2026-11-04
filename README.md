# Megatron

An autonomous tracked AMR. A LiDAR (Unitree L2) and FAST-LIO2 give it a pose
and a point cloud; an occupancy grid turns the cloud into a fan of 63 ray
ranges; an RL policy trained in this repo's own pure-torch simulator turns
rays, waypoints and a goal into speed and turn commands at 12.5 Hz; a safety
layer and a motor bridge drive two tracks through a Hiwonder board. It runs on
a Jetson Orin Nano. A RealSense D455 on a pan/tilt gimbal colours the point
cloud, and a web console, a doors page and three digital twins sit on top.

## Start here

| read | for |
|---|---|
| `CLAUDE.md`, the banner at the top, then the newest sections | the current state, and every measurement in the order it was taken |
| `decision.md` | WHY each part is the way it is, what else was tried, and what turned out wrong |
| `FLOWCHART.md` | which file talks to which, the machines and processes, the control loop, the training path |
| `TANK_SPEC.md` | measured properties of the real robot (see the caveats in the table below) |
| `TRAINING_EXPLAINED.md` | the observation, reward, PPO loop and curriculum, with measured numbers |

## Run it

On the Jetson, the control node and its console, and the doors and twins.
No LiDAR is needed: the AMR is driven by hand from the console, with no obstacle
stop and no goals (CLAUDE.md 40). Motors stay disabled unless you add `--drive`:

```
cd /mnt/ssd/Megatron
./run_tank.sh
./run_tank.sh --drive
```

`--lidar l2` also starts the old Unitree L2 driver and FAST-LIO. The Livox
Mid-360 that replaced the L2 has no chain yet (MID360_PLAN.md).

The camera and the gimbal are off unless asked for: add `--camera local` for
the D455 on the Jetson and `--gimbal tcp://100.127.194.60:5557` for the gimbal on the
Pi (FLOWCHART.md section 1).

The banner prints every address it listens on, LAN first. Open the first
line's address in a browser: port **8090** is the doors page (pick the AMR map
or a twin), port **8080** is the AMR map directly.

Without the robot (a simulated AMR in a synthetic room, no hardware touched):

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python sim_server.py
/mnt/ssd/tank_venv/bin/python twin_server.py
```

Checks:

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python run_all_tests.py
python3 tools/flowchart.py --check
```

Training runs on Colab or the DGX, behind two gates (the expert gate and a
64-env sanity run): see `colab_setup.md` and CLAUDE.md 13.6.

## Keeping the docs true

- **A decision goes into `decision.md` when it is made**, with what else was
  considered. The measurements behind it go into `CLAUDE.md`.
- **`FLOWCHART.md` has a generated half.** After adding, removing or
  rewiring a file, run `python3 tools/flowchart.py`. A new file must be given
  a subsystem in `tools/flowchart.py` or the check fails, and
  `tests/test_flowchart.py` (part of `run_all_tests.py`) fails when the chart
  is stale, when any `.py` file does not parse, or when the hand-written half
  names a file that no longer exists.

## Every document, and how far to trust it

Status comes from each file's own banners and from what later sections of
CLAUDE.md say about it.

| file | status | what it is |
|---|---|---|
| `CLAUDE.md` | current | the full project record; newest sections first in its banner |
| `decision.md` | current | why things are built the way they are |
| `FLOWCHART.md` | current | how the files connect and run; half of it is generated |
| `TANK_SPEC.md` | current, with stale rows | measured robot properties. Stale: "deadband none" (84% at one count, CLAUDE.md 17.1); fall tau 0.195 is a measurement, the sim uses 0.2609; FAST-LIO odom is 39 to 41 Hz now, not 12; the deployed-config table is the v1 one |
| `TRAINING_EXPLAINED.md` | current, missing later changes | how training works; predates the low channel going off (CLAUDE.md 22) and the section-25 rooms, veto and eraser |
| `colab_setup.md` | current | the Colab procedure; its section 12 wall-clock table is stale (plan 15 to 30 h) |
| `HANDOFF_GIMBAL.md` | current, partly stale | the gimbal, the camera channel and the gimbal RL contract; its own 09-09 addendum marks sections 3 and 4 out of date |
| `GIMBAL_TRAINING_REVIEW.md` | current | the standing review of the gimbal work; none of its recommendations are done yet |
| `HANDOFF_ROOMS.md` | current, partly stale | room reconstruction, roomstore, capture protocol, drift watch; its section 2 "fixes not applied" were applied in 2813214 |
| `CLOUD_REFRESH.md` | current | how the cloud map carves; predates `DEAD_COMPACT_MIN` |
| `WEB_CONSOLE.md` | current, cloud section stale | console usage; its cloud section predates carving |
| `OFFICE_PLAN.md` | proposal | scaling to an office; nothing in it is built |
| `REALSENSE_PLAN.md` | history | the camera design record; several of its decisions were reversed later (decision.md 16, 17) |
| `HANDOFF_COLOUR.md` | history | colour cloud bring-up; summarised in CLAUDE.md 27 and superseded by HANDOFF_ROOMS |
| `HANDOFF_NEARFIELD.md` | history | the camera near-field task, done (0.35 m) |
| `pi5-jetson-link-plan.md` | history | the Pi link; the camera now attaches to the Jetson directly |
| `SPLAT_VIEWER.md` | history | splat viewer integration, carried out |
| `CONTROL_API.md` | history | the console/control-loop interface design, built 08-18 |
| `RETRAIN_PLAN.md` | history | the 08-12 retrain design; sections A and B still explain the architecture, its tables are stale |
| `TRAINING_CHANGES.md` | history | what changed for the retrain and why; summarised in CLAUDE.md 12 to 14 |
| `HANDOFF.md` | history | the 08-13 to 08-18 training sessions; its archive half describes the v1 contracts |
| `chnages.md`, `aug20night.md` | history | the 08-19 and 08-20 fix lists, all applied and pinned by `verify_fixlists.py` |
| `COAST_HANDOFF.md` | history | the coast investigation, resolved (CLAUDE.md 16.1) |
| `SESSION_2026-08-23*.md`, `SESSION_2026-08-24_turning.md` | history | session records behind CLAUDE.md 16 to 20 |
| `SESSION_2026-08-27_sim_real_gap.md` | history with live items | the room finding (applied); its re-measure-yaw-align, sensor-yaw randomisation and rolling-deadband items are still open |

"History" files are kept because CLAUDE.md and the code comments cite them by
name, and because they hold the full reasoning behind entries in
`decision.md`. Do not act on a number in one without checking CLAUDE.md first.
