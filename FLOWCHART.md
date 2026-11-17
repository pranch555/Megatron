# FLOWCHART.md - how Megatron fits together

Which file talks to which, which machine runs what, and how the pieces work
at run time. The **why** behind each piece is in `decision.md`; the
measurements are in `CLAUDE.md`.

This file has two halves:

- **Sections 1 to 7 are written by hand.** They cover what the code alone
  cannot tell you: machines, processes, ports, topics, threads, the order of
  the control loop, and how a checkpoint gets from training to the robot.
- **Section 8 is generated** by `python3 tools/flowchart.py` from the code
  itself: every Python import, every web page's scripts and styles, every
  script a shell script or notebook launches, and which code names each data
  file. Do not edit it by hand; regenerate it. `tests/test_flowchart.py`
  fails when it is stale, when a new file has not been given a subsystem,
  when any `.py` does not parse, or when this hand-written half names a file
  that no longer exists.

The diagrams are Mermaid. GitHub renders them; in VS Code install "Markdown
Preview Mermaid Support" and open the preview.

---

## 1. Machines and processes

```mermaid
flowchart LR
  subgraph JET["Jetson Orin Nano (on the AMR)"]
    L2node["unitree_lidar_ros2_node<br/>(lidar_headless.launch.py)"]
    FLIO["FAST-LIO2<br/>fastlio_mapping"]
    NODE["control_node_v3.py<br/>50 Hz control loop<br/>+ console server :8080"]
    TWIN["twin_server.py<br/>doors + twins :8090"]
  end
  subgraph HW["Hardware on the AMR"]
    L2[("Unitree L2 LiDAR")]
    BOARD[("Hiwonder motor board<br/>I2C bus 7, 0x34")]
    MOT[("2 motors / tracks")]
    D455[("RealSense D455")]
  end
  subgraph PI["Raspberry Pi 5 (on the gimbal)"]
    GSRV["gimbal_server.py"]
    PCAM["pi_camera_node.py<br/>(only when the camera is on the Pi)"]
    GIM[("pan/tilt gimbal board<br/>/dev/ttyAMA0, UART")]
  end
  subgraph DGX["DGX (spark-381b, Tailscale 100.84.99.64)"]
    ROOM["roomstore :8777<br/>(roomstore/run_roomstore.sh)"]
    TRAIN["training runs, gsplat,<br/>detector training"]
  end
  BROWSER(["browser:<br/>console, doors, twins"])
  COLAB(["Google Colab<br/>Tank_Train.ipynb"])

  L2 -->|"UDP on enP8p1s0<br/>192.168.123.x"| L2node
  L2node -->|"/unilidar/cloud, /unilidar/imu"| FLIO
  FLIO -->|"/cloud_registered, /Odometry"| NODE
  NODE -->|"speed writes + read-back"| BOARD --> MOT
  BOARD -->|"encoders, battery"| NODE
  D455 -.->|"USB, only with --camera local"| NODE
  D455 -.->|"or USB to the Pi"| PCAM -.->|"ZeroMQ :5556, only with --camera tcp://"| NODE
  NODE <-.->|"ZeroMQ: targets to :5558,<br/>positions back on :5557<br/>only with --gimbal tcp://"| GSRV --> GIM
  NODE <-->|"one WebSocket /ws on :8080"| BROWSER
  NODE -->|"state stream /ws?maps=0&readonly=1, 10 Hz<br/>(GET /api/state 1 Hz if no stream)"| TWIN
  TWIN -.->|"goto / cancel only, POST /api/cmd?wait=1<br/>room twin taps; off with --view-only"| NODE
  NODE -.->|"POST /api/scan per QR read<br/>only with --twin and a camera"| TWIN
  TWIN <-->|"HTTP + SSE :8090"| BROWSER
  BROWSER -.->|"GET /api/render (JPEG)"| ROOM
  COLAB -.->|"run folder copied into checkpoints/ by hand"| NODE
  TRAIN -.->|"same"| NODE
```

Solid arrows are always there when the AMR runs; dashed ones exist only with
the flag named on them, or are done by hand.

- **`run_tank.sh` starts the Jetson side in order.** Preflight first: the
  checkpoint exists, the calibration files are present, FAST-LIO's `blind` is
  at most 0.15 in every copy of `unilidar_l2.yaml` under
  `/mnt/ssd/tank_ros_ws` (outside this repo; it refuses to arm otherwise), the
  LiDAR network port has its address, and the motor board answers on I2C.
  Then step 0, the twin server (reused if one already answers on :8090); step
  1, the LiDAR node, waiting for its cloud and IMU; step 2, FAST-LIO, waiting
  for "IMU Initial Done" and the first `/Odometry` (FAST-LIO started into
  silence never initialises, decision.md 2); step 3, `control_node_v3.py` in
  the foreground, with `--dry-run` unless `--drive` was given. Ctrl-C stops
  FAST-LIO, then the LiDAR, then the twins.
- **FAST-LIO publishes only what the node reads**: `/Odometry` and
  `/cloud_registered`. `map_en`, `path_en` and `scan_bodyframe_pub_en` are
  off in both copies of `unilidar_l2.yaml` since 2026-10-19 (CLAUDE.md 39.8),
  so `/Laser_map`, `/path` and `/cloud_registered_body` no longer exist, and
  FAST-LIO's own `map_save` writes an empty file.
- **`run_tank.sh` passes neither `--camera` nor `--gimbal`**, so by default
  the AMR drives on the LiDAR alone. The camera, the gimbal and the QR-to-twin
  link are each turned on by a flag passed through `run_tank.sh`.
- **The Pi is started by hand.** `gimbal_server.py` runs from
  `~/megatron_bench` on the Pi, a hand-copied folder, not a clone.
- **The DGX and Colab never talk to the AMR.** A trained run folder is copied
  into `checkpoints/` and `tank_api.DEPLOYED_CKPT` is bumped by hand; camera
  sessions go to the DGX by a manual rsync; room renders are viewed in a
  browser. Nothing in the repo automates those three hops.
- **Without hardware:** `sim_server.py` serves the same console on :8080
  against a simulated AMR, and `twin_server.py` is started by hand.

## 2. The control loop inside `control_node_v3.py`

`TankController.run`, one loop at 50 Hz on the control thread, sleeping to a
deadline. The cloud map, the camera, the gimbal and the web server run on
their own threads, and the loop only hands work to them.

```mermaid
flowchart TB
  subgraph CT["control thread, 50 Hz (20 ms budget)"]
    C0["1. drain the command queue<br/>tank_api.CommandQueue, from the console"]
    A["2. poll ROS: rclpy spin_once ON THIS THREAD<br/>Ros2SourceV2 (control_node_v2.py)<br/>levels the cloud and pose, undoes the sensor offset,<br/>tracks the floor (floor_plane.py)"]
    S0["3. safety: feed the pose<br/>divergence check (safety.py)"]
    B["4. on a new scan, about 10 Hz:<br/>occupancy grid OccupancyGridV2 (ray_extractor_v2.py)<br/>63 rays, angles from sensor_fan.py<br/>world map fold (world_map.py)<br/>hand the scan to the cloud worker"]
    V["5. own speed and yaw rate from the encoders<br/>(windowed 0.15 s, motor_bridge.py)"]
    E["6. body eraser: clear_swept"]
    L["7. lead the pose: POSE_LEAD_S + odom age"]
    F["8. plan, every 5th step (10 Hz):<br/>world_planner.route_from on the cached field<br/>a NEW goal builds here (goto seeds it);<br/>the 2.0 s refresh and map-shape rebuilds go<br/>to the route worker (EXPLORE and --blocking-loop<br/>still rebuild here)"]
    G["9. decide: arrival, stall escape (stall_watch.py),<br/>or the policy at 12.5 Hz TankPolicyV3 (tank_runtime_v3.py)"]
    H["10. safety filter (safety.py):<br/>forward-arc stop 0.30 m, watchdogs, estop"]
    I["11. act: MotorBridge write, read back, retry<br/>(motor_bridge.py); aim the gimbal"]
    J["12. log one line: step_logger.py<br/>logs/drive_v3_*.jsonl"]
    K["13. publish: snapshot 10 Hz, map cache 5 Hz,<br/>cloud and camera health events 1 Hz"]
    C0 --> A --> S0 --> B --> V --> E --> L --> F --> G --> H --> I --> J --> K
  end
  subgraph WT["other threads"]
    CM["cloud_map: fold, carve, promote<br/>CloudMap (cloud_map.py)"]
    CAM["camera-colour: GimbalCameraWorker (control_node_v3.py)<br/>on CameraColourWorker (camera_client.py)<br/>colour_fusion.py, camera_session.py recorder"]
    QR["twin-qr + twin-poster (twin_qr.py)"]
    GW["gimbal-sweep: GimbalWorker (control_node_v3.py)<br/>over gimbal_link.py or gimbal_driver.py"]
    WEB["tank-web + two threads per browser<br/>(webserver.py): state 10 Hz, maps 2 Hz"]
    RT["route worker: the expensive half of build_route<br/>(wavefront.py), ~200 ms on a 16 x 20 m map,<br/>on a field copied by the control thread"]
  end
  B -.->|"submit scan"| CM
  F -.->|"field + key, every 2 s"| RT
  RT -.->|"new route field"| F
  CAM -.->|"colours"| CM
  CAM -.->|"every frame"| QR
  G -.->|"aim"| GW
  GW -.->|"measured gimbal state"| G
  K -.->|"snapshot, map frames"| WEB
  WEB -.->|"commands"| C0
```

- **Every stage is timed every step** and logged as `tms`;
  `analyse_drive.py` section 6 reads it. The route worker's builds are not
  in `tms`; each one is a `route` event (cost and how late it landed).
- **Nothing on the control thread waits for another thread's lock.** The
  snapshot and the 1 Hz cloud event read `CloudMap.stats(block=False)`
  (CLAUDE.md 39.1). `--blocking-loop` puts the route refresh and the
  blocking read back, for baseline drives only.
- **What the policy sees (258 numbers, 263 with the gimbal):** distance and
  bearing to the goal and to two waypoints, its own speed and yaw rate from
  the encoders, the commands it last applied, and the ray fan with validity
  flags. The layout is derived from `sensor_fan.py`; `sim/tank_task.py`'s
  docstring is the authority.
- **Rates:** loop 50 Hz; policy decisions 12.5 Hz (`S.POLICY_DT`); scans
  about 10 Hz; planning 10 Hz with the field rebuilt every 2.0 s on the
  route worker; console
  snapshots 10 Hz (`STATE_HZ` in `webserver.py`); map layers rebuilt 5 Hz but
  sent at 2 Hz (`MAP_HZ`); the drive log is flushed every 25 steps.
- **Modes:** ESTOP > MANUAL > AUTO / EXPLORE > IDLE, set from the console
  through `tank_api.py`. The safety layer sits under every mode, manual
  driving included.
- **Built and tested but not wired into this loop:** `camera_channel.py`
  (camera into the observation), `camera_planner.py` (camera into the
  planner), `box_mission.py`, `gesture_mission.py`, `driftwatch/`
  (CLAUDE.md 28.3, 28.8).

## 3. Training, and how a checkpoint reaches the robot

```mermaid
flowchart LR
  NB["Tank_Train.ipynb<br/>(Colab) or a DGX shell"] --> G0["verify_fixlists.py<br/>run_all_tests.py"]
  G0 --> G1["expert_gate.py<br/>can a scripted driver do the task"]
  G1 --> G2["train_v2.py --num_envs 64<br/>200-iteration sanity run"]
  G2 --> TR["train_v2.py --num_envs 4096<br/>rsl_rl PPO"]
  TR --> ENV["tank_env_v2.py"] --> TASK["sim/tank_task.py"]
  TASK --> WG["sim/world_gen.py rooms"]
  TASK --> DYN["sim/tank_dynamics.py body"]
  TASK --> SG["sim/sim_grid.py map + rays"]
  TASK --> FP["sim/footprint.py"]
  TASK --> CS["sim/camera_sim.py, sim/gimbal_sim.py"]
  TASK --> SPEC["sim/tank_spec_sim.py<br/>every measured constant"]
  TR --> RUN[("run folder on Drive or the DGX<br/>model_N.pt every 100 iterations")]
  RUN -.->|"copied by hand"| CK[("checkpoints/RUN/model_N.pt")]
  CK --> GR["play_v2.py, play_v2_deadband.py<br/>frozen grading"]
  CK -.->|"bumped by hand"| API["tank_api.DEPLOYED_CKPT<br/>+ CKPT in run_tank.sh"]
  API --> NODE["control_node_v3.py<br/>run_tank.sh, sim_server.py"]
```

- **Sim and robot share code on purpose:** `sensor_fan.py` (ray angles),
  `wavefront.py` (planner), `gimbal.py` (gimbal limits and kinematics),
  `stall_watch.py`, `safety` constants mirrored in `sim/tank_spec_sim.py` and
  pinned equal by `verify_fixlists.py`.
- **Which checkpoint drives** is one constant, `tank_api.DEPLOYED_CKPT`,
  resolved by `deployed_ckpt_path()`, and `run_tank.sh`'s `CKPT` must name
  the same file (`verify_fixlists.py` 21.1 checks they agree). The node reads
  the observation and action contract (258x2 or 263x4) out of the checkpoint
  itself before it imports the policy code. Read the loaded checkpoint back
  from line 2 of every drive log.
- **Each checkpoint records how it was trained** in `infos["tank"]` (gimbal
  mode, observation width, level ceiling, room sizes) and its run folder
  holds the event file and `git/Megatron.diff`.
- **`sim_server.py`** runs the real controller, policy and console against a
  simulated AMR, so the console can be used with no hardware.

## 4. Camera, colour cloud and room reconstruction

```mermaid
flowchart LR
  D455[("D455")] --> SRC["LocalCamera in camera_client.py<br/>or pi_camera_node.py + camera_link.py"]
  SRC --> W["CameraColourWorker<br/>camera_client.py"]
  W -->|"pose at the shutter"| CF["colour_fusion.py<br/>project, occlusion test, self mask"]
  CF --> CM["CloudMap.colour()<br/>cloud_map.py"] --> WEB["console Cloud view<br/>web/app.js"]
  W --> QR["twin_qr.QrFrameTap"] --> TS["twin_server.py /api/scan"]
  W --> REC["camera_session.py<br/>sessions/cam_*/"]
  REC --> COL["session_to_colmap.py"] --> SPL["DGX: gsplat training"] --> RS["roomstore on the DGX :8777"]
  REC --> MESH["session_to_mesh.py + tsdf_volume.py"]
  REC --> DW["drift_check.py + driftwatch/<br/>FAST-LIO vs camera VO, offline"]
```

- The LiDAR owns the geometry and the camera only colours voxels that
  already exist (decision.md 16).
- The camera is off unless `--camera local` (D455 on the Jetson, the current
  layout) or `--camera tcp://...` (D455 on the Pi) is passed. With it on, the
  worker colours the cloud at about 5 Hz and, with `--camera-record`, records
  frames at 2 Hz for the DGX.
- Camera sessions reach the DGX by a manual rsync; `session_to_colmap.py`
  and the gsplat training run there.

## 5. The web pages

```mermaid
flowchart LR
  subgraph P8080[":8080 control_node_v3.py or sim_server.py, via webserver.py"]
    IDX["web/index.html<br/>web/app.js, web/style.css, web/splat.js"]
  end
  subgraph P8090[":8090 twin_server.py"]
    HOME["/ doors<br/>web/home/"]
    WH["/twin/ warehouse<br/>web/twin/"]
    WE["/weld/ weld bay<br/>web/weld/"]
    RO["/room/ the lab<br/>web/room/"]
  end
  THEME["web/theme/<br/>theme.css + theme.js<br/>day / night, twin chooser"]
  KIT["web/twin/twin_kit.js<br/>three.js scene, AMR, events"]
  IDX --- THEME
  HOME --- THEME
  WH --- THEME
  WE --- THEME
  RO --- THEME
  WH --> KIT
  WE --> KIT
  RO -->|"weld_view.js"| WE
  HOME -->|"/api/links: the AMR's live fan and room pose, relayed"| P8090
  P8080 -->|"state-only, read-only /ws, 10 Hz"| P8090
  P8090 -->|"SSE pose events, room only"| RO
  RO -->|"tap the floor: /api/room/goal, /api/room/stop"| P8090
  P8090 -.->|"goto / cancel, POST /api/cmd?wait=1"| P8080
```

- The console talks to the node over one WebSocket (snapshots, map layers,
  cloud frames, commands). The twins get their state over Server-Sent Events
  and post scans to `/api/scan`, which `twin_server.py` routes by catalogue to
  the warehouse, weld or room twin.
- The twin server can send the AMR exactly two commands, `goto` and `cancel`,
  and only for a tap on the ROOM twin's floor while the AMR's position is live
  and anchored (`twin_server.do_room_goal`, CLAUDE.md 37). They go through the
  console's `POST /api/cmd?wait=1`, so the robot's arbiter, planner and safety
  layer judge them as they judge the AMR map's, and the robot's ack comes back
  to the page. `twin_server.py --view-only` (`run_tank.sh --twin-view-only`)
  turns both off. Nothing else on :8090 can reach the command queue. It
  follows the node's state on `/ws?maps=0&readonly=1`, where the node sends no
  map or cloud and refuses every command.
- The room twin's AMR is the real one: `twin_server.room_pose` turns each
  snapshot's `pose` into room coordinates, anchored at the room's `dock`
  through the snapshot's `odom_origin`, and sends it as `pose` events on the
  room's stream only. The warehouse and weld bay AMR stays a stand-in.
- The console's splat viewer (`web/splat.js`) loads a `.ply` from a file
  picker only; it is not connected to `roomstore` on the DGX.
- The console server also serves the twin pages' files from :8080, but their
  `/api/` calls only answer on :8090, so open the twins on :8090.

## 6. Calibration files: who writes them, who reads them

| file | written by | read by |
|---|---|---|
| `tank_hw_config.json` | `calibrate_2motor.py` | `motor_bridge.py` on every drive (channel map, signs, speed scale) |
| `tank_level_calib.json` | `measure_tilt.py` | `sensor_geom.py`: the node levels every cloud and pose with it |
| `tank_lidar_offset.json` | `measure_lidar_offset.py` | `sensor_geom.py` (the node), `session_to_colmap.py`, `session_to_mesh.py` |
| `tank_yaw_align.json` | `measure_yaw_align.py` | `sensor_geom.py`, `camera_client.py`, `camera_session.py`, `session_to_colmap.py`, `session_to_mesh.py` |
| `tank_gimbal_calib.json` | `measure_gimbal.py` | `gimbal.py` `load_calibration()`, called by the node, `gimbal_server.py`, `train_v2.py`, `expert_gate.py`, the graders and the console sim |
| `tank_camera_mount.json` | `measure_camera_tilt.py --write` | `colour_fusion.py` `load_mount()` (the camera worker), `self_mask.py`, `gimbal_point.py`, `session_to_colmap.py`, `session_to_mesh.py` |
| `tank_spec.json`, `tank_steering_response.json`, `tank_coast_3way.json`, `tank_fall_tau.json`, `tank_dead_zone.json`, `tank_range_accuracy.json`, `tank_range_ramp.json`, `tank_sensing_spec.json` | `characterize.py`, `measure_steering_response.py`, `measure_coast_3way.py`, `measure_fall_tau.py`, `measure_dead_zone.py`, `measure_range_accuracy.py`, `characterize_sensing.py` | **nothing at run time.** They are records of a measurement; the sim's values are copied into `sim/tank_spec_sim.py` as constants with the reasoning beside them (only `sim/tests/test_dynamics.py` reads `tank_spec.json`) |
| `maps/*.npz`, `maps/*.cloud.npz` | the console's save command | load map, `--map`, `camera_client.py --probe --cloud` |
| `twin_data/*.json` | `twin_server.py` (shelf and inspection state) | `twin_server.py` on restart |
| `sessions/cam_*/` | `camera_session.py` (`--camera-record`) | `session_to_colmap.py`, `session_to_mesh.py`, `splat_viewpath.py`, `drift_check.py`, `driftwatch/` |
| `logs/drive_v3_*.jsonl` | the node's step logger | `analyse_drive.py`, `cloud_health.py`, `spot_check.py` |
| `web/twin/demo_warehouse.json`, `web/weld/demo_weld.json`, `web/room/demo_room.json` | by hand | `twin_layout.py`, `weld_layout.py`, `room_layout.py` |

The generated table in section 8 lists every data file with the code that
names it, so a file nobody reads stands out.

## 7. Tests and checks

- `run_all_tests.py` runs the suites in `tests/`, each in its own process.
- `verify_fixlists.py` checks every fix-list item against the live code,
  behaviourally (about 190 checks).
- The root `test_*.py` files and `sim/tests/` are run directly; see CLAUDE.md
  for which ones gate what.
- `tests/test_flowchart.py` keeps this file honest.

---

## 8. Generated from the code

Everything below is rebuilt by `python3 tools/flowchart.py`. To move a file
to a different group, edit `SUBSYSTEMS` in `tools/flowchart.py`.

<!-- BEGIN GENERATED by tools/flowchart.py - do not edit by hand -->

**323 source files, 823 links between them.** Regenerate with `python3 tools/flowchart.py`; `tests/test_flowchart.py` fails when this half is stale.

### G1. Subsystems and how many links run between them

An arrow `A --> B` means files in A import, load or launch files in B; the number is how many such links. Tests are left off (they reach everything); see the tables for what tests what.

```mermaid
flowchart LR
  tooling["Repo tooling<br/>(55 files)"]
  drive["Driving stack on the Jetson (the control node and its pipeline)<br/>(26 files)"]
  console["AMR console (web/, served by the control node on :8080)<br/>(6 files)"]
  camera["Camera, colour point cloud and gimbal<br/>(13 files)"]
  missions["Box and gesture missions<br/>(14 files)"]
  vision_lab["D455 hand signs, faces and follow, tried on the laptop first (d455_vision/)<br/>(10 files)"]
  sim["Simulator, training and grading<br/>(22 files)"]
  twins["Doors page and digital twins (twin_server.py on :8090)<br/>(26 files)"]
  phone["iPhone app's status service (amr_status.py on :8091; the app itself is ios/)<br/>(1 files)"]
  recon["Room reconstruction, drift watch and the DGX room service<br/>(41 files)"]
  weld_ai["Weld defect detector (YOLOE)<br/>(2 files)"]
  bench["Bench measurement and calibration scripts<br/>(34 files)"]
  analysis["Drive-log and training-run analysis<br/>(3 files)"]
  analysis -->|1| camera
  analysis -->|2| drive
  analysis -->|1| sim
  bench -->|8| camera
  bench -->|37| drive
  bench -->|3| sim
  camera -->|10| drive
  camera -->|1| twins
  console -->|2| twins
  drive -->|1| bench
  drive -->|10| camera
  drive -->|4| sim
  drive -->|1| tooling
  drive -->|2| twins
  missions -->|6| camera
  missions -->|7| drive
  phone -->|1| drive
  recon -->|6| camera
  recon -->|3| drive
  sim -->|1| analysis
  sim -->|9| camera
  sim -->|17| drive
  tooling -->|1| analysis
  tooling -->|6| bench
  tooling -->|51| drive
  tooling -->|14| sim
  twins -->|1| camera
  twins -->|2| drive
  vision_lab -->|2| camera
  vision_lab -->|1| drive
  vision_lab -->|9| missions
```

### G-tooling. Repo tooling

```mermaid
flowchart LR
  subgraph tooling_box["Repo tooling"]
    n_tools_mid360_amr_start_py["tools/mid360/amr_start.py"]
    n_tools_mid360_delay_test_py["tools/mid360/delay_test.py"]
    n_tools_mid360_drive2_report_py["tools/mid360/drive2_report.py"]
    n_tools_mid360_drive3_more_py["tools/mid360/drive3_more.py"]
    n_tools_mid360_edges_py["tools/mid360/edges.py"]
    n_tools_mid360_extract_drive3_py["tools/mid360/extract_drive3.py"]
    n_tools_mid360_grade_phase2_check_py["tools/mid360/grade_phase2_check.py"]
    n_tools_mid360_lag_diff_sh["tools/mid360/lag_diff.sh"]
    n_tools_mid360_lag_watch_sh["tools/mid360/lag_watch.sh"]
    n_tools_mid360_mid360_go_sh["tools/mid360/mid360_go.sh"]
    n_tools_mid360_motor_gaps_py["tools/mid360/motor_gaps.py"]
    n_tools_mid360_obstacle_check_py["tools/mid360/obstacle_check.py"]
    n_tools_mid360_odom_probe_py["tools/mid360/odom_probe.py"]
    n_tools_mid360_record_start_sh["tools/mid360/record_start.sh"]
    n_tools_mid360_record_stop_sh["tools/mid360/record_stop.sh"]
    n_tools_mid360_session_report_py["tools/mid360/session_report.py"]
    n_tools_mid360_xc_allpts_sh["tools/mid360/xc_allpts.sh"]
    n_tools_mid360_xc_bandfloor_py["tools/mid360/xc_bandfloor.py"]
    n_tools_mid360_xc_bandlo_py["tools/mid360/xc_bandlo.py"]
    n_tools_mid360_xc_beams_py["tools/mid360/xc_beams.py"]
    n_tools_mid360_xc_cloud_dump_py["tools/mid360/xc_cloud_dump.py"]
    n_tools_mid360_xc_compare_caps_py["tools/mid360/xc_compare_caps.py"]
    n_tools_mid360_xc_extra_py["tools/mid360/xc_extra.py"]
    n_tools_mid360_xc_final_view_py["tools/mid360/xc_final_view.py"]
    n_tools_mid360_xc_looptime_py["tools/mid360/xc_looptime.py"]
    n_tools_mid360_xc_make_view_table_py["tools/mid360/xc_make_view_table.py"]
    n_tools_mid360_xc_misc_py["tools/mid360/xc_misc.py"]
    n_tools_mid360_xc_nearhits_py["tools/mid360/xc_nearhits.py"]
    n_tools_mid360_xc_pipeline_py["tools/mid360/xc_pipeline.py"]
    n_tools_mid360_xc_plant_py["tools/mid360/xc_plant.py"]
    n_tools_mid360_xc_reach_py["tools/mid360/xc_reach.py"]
    n_tools_mid360_xc_replay_dense_sh["tools/mid360/xc_replay_dense.sh"]
    n_tools_mid360_xc_selfcheck_py["tools/mid360/xc_selfcheck.py"]
    n_tools_mid360_xc_selfmask_py["tools/mid360/xc_selfmask.py"]
    n_tools_mid360_xc_simside_py["tools/mid360/xc_simside.py"]
    n_tools_mid360_xc_streak_py["tools/mid360/xc_streak.py"]
  end
  n_cmd_lead_py(["cmd_lead.py<br/><i>drive</i>"]):::ext
  n_floor_plane_py(["floor_plane.py<br/><i>drive</i>"]):::ext
  n_mid360_capture_py(["mid360_capture.py<br/><i>bench</i>"]):::ext
  n_motor_bridge_py(["motor_bridge.py<br/><i>drive</i>"]):::ext
  n_pose_slip_py(["pose_slip.py<br/><i>drive</i>"]):::ext
  n_ray_extractor_py(["ray_extractor.py<br/><i>drive</i>"]):::ext
  n_ray_extractor_v2_py(["ray_extractor_v2.py<br/><i>drive</i>"]):::ext
  n_read_events_py(["read_events.py<br/><i>analysis</i>"]):::ext
  n_sensor_fan_py(["sensor_fan.py<br/><i>drive</i>"]):::ext
  n_sensor_geom_py(["sensor_geom.py<br/><i>drive</i>"]):::ext
  n_sim_mid360_view_py(["sim/mid360_view.py<br/><i>sim</i>"]):::ext
  n_sim_tank_dynamics_py(["sim/tank_dynamics.py<br/><i>sim</i>"]):::ext
  n_sim_tank_spec_sim_py(["sim/tank_spec_sim.py<br/><i>sim</i>"]):::ext
  n_sim_tank_task_py(["sim/tank_task.py<br/><i>sim</i>"]):::ext
  n_sim_world_gen_py(["sim/world_gen.py<br/><i>sim</i>"]):::ext
  n_world_map_py(["world_map.py<br/><i>drive</i>"]):::ext
  n_tools_mid360_delay_test_py --> n_cmd_lead_py
  n_tools_mid360_delay_test_py --> n_mid360_capture_py
  n_tools_mid360_delay_test_py --> n_motor_bridge_py
  n_tools_mid360_drive2_report_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_drive3_more_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_edges_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_grade_phase2_check_py --> n_read_events_py
  n_tools_mid360_lag_diff_sh --> n_tools_mid360_odom_probe_py
  n_tools_mid360_lag_watch_sh --> n_tools_mid360_odom_probe_py
  n_tools_mid360_mid360_go_sh --> n_tools_mid360_odom_probe_py
  n_tools_mid360_motor_gaps_py --> n_motor_bridge_py
  n_tools_mid360_motor_gaps_py --> n_sim_tank_dynamics_py
  n_tools_mid360_motor_gaps_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_motor_gaps_py --> n_tools_mid360_delay_test_py
  n_tools_mid360_obstacle_check_py --> n_floor_plane_py
  n_tools_mid360_obstacle_check_py --> n_mid360_capture_py
  n_tools_mid360_obstacle_check_py --> n_ray_extractor_py
  n_tools_mid360_obstacle_check_py --> n_ray_extractor_v2_py
  n_tools_mid360_obstacle_check_py --> n_sensor_fan_py
  n_tools_mid360_obstacle_check_py --> n_sensor_geom_py
  n_tools_mid360_obstacle_check_py --> n_sim_mid360_view_py
  n_tools_mid360_obstacle_check_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_obstacle_check_py --> n_world_map_py
  n_tools_mid360_record_start_sh --> n_tools_mid360_amr_start_py
  n_tools_mid360_record_stop_sh --> n_tools_mid360_extract_drive3_py
  n_tools_mid360_session_report_py --> n_pose_slip_py
  n_tools_mid360_xc_allpts_sh --> n_tools_mid360_xc_cloud_dump_py
  n_tools_mid360_xc_bandfloor_py --> n_floor_plane_py
  n_tools_mid360_xc_bandfloor_py --> n_ray_extractor_py
  n_tools_mid360_xc_bandfloor_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_bandfloor_py --> n_sensor_fan_py
  n_tools_mid360_xc_bandfloor_py --> n_sensor_geom_py
  n_tools_mid360_xc_bandlo_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_xc_bandlo_py --> n_sim_tank_task_py
  n_tools_mid360_xc_bandlo_py --> n_sim_world_gen_py
  n_tools_mid360_xc_beams_py --> n_mid360_capture_py
  n_tools_mid360_xc_compare_caps_py --> n_mid360_capture_py
  n_tools_mid360_xc_extra_py --> n_floor_plane_py
  n_tools_mid360_xc_extra_py --> n_sensor_geom_py
  n_tools_mid360_xc_final_view_py --> n_floor_plane_py
  n_tools_mid360_xc_final_view_py --> n_ray_extractor_py
  n_tools_mid360_xc_final_view_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_final_view_py --> n_sensor_fan_py
  n_tools_mid360_xc_final_view_py --> n_sensor_geom_py
  n_tools_mid360_xc_looptime_py --> n_floor_plane_py
  n_tools_mid360_xc_looptime_py --> n_ray_extractor_py
  n_tools_mid360_xc_looptime_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_looptime_py --> n_sensor_fan_py
  n_tools_mid360_xc_looptime_py --> n_sensor_geom_py
  n_tools_mid360_xc_make_view_table_py --> n_mid360_capture_py
  n_tools_mid360_xc_misc_py --> n_sensor_fan_py
  n_tools_mid360_xc_nearhits_py --> n_floor_plane_py
  n_tools_mid360_xc_nearhits_py --> n_ray_extractor_py
  n_tools_mid360_xc_nearhits_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_nearhits_py --> n_sensor_fan_py
  n_tools_mid360_xc_nearhits_py --> n_sensor_geom_py
  n_tools_mid360_xc_pipeline_py --> n_floor_plane_py
  n_tools_mid360_xc_pipeline_py --> n_ray_extractor_py
  n_tools_mid360_xc_pipeline_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_pipeline_py --> n_sensor_fan_py
  n_tools_mid360_xc_pipeline_py --> n_sensor_geom_py
  n_tools_mid360_xc_plant_py --> n_sim_tank_dynamics_py
  n_tools_mid360_xc_plant_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_xc_reach_py --> n_mid360_capture_py
  n_tools_mid360_xc_replay_dense_sh --> n_tools_mid360_xc_cloud_dump_py
  n_tools_mid360_xc_selfcheck_py --> n_floor_plane_py
  n_tools_mid360_xc_selfcheck_py --> n_sensor_geom_py
  n_tools_mid360_xc_selfmask_py --> n_floor_plane_py
  n_tools_mid360_xc_selfmask_py --> n_ray_extractor_py
  n_tools_mid360_xc_selfmask_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_selfmask_py --> n_sensor_fan_py
  n_tools_mid360_xc_selfmask_py --> n_sensor_geom_py
  n_tools_mid360_xc_simside_py --> n_sensor_fan_py
  n_tools_mid360_xc_simside_py --> n_sim_tank_spec_sim_py
  n_tools_mid360_xc_simside_py --> n_sim_tank_task_py
  n_tools_mid360_xc_streak_py --> n_floor_plane_py
  n_tools_mid360_xc_streak_py --> n_ray_extractor_py
  n_tools_mid360_xc_streak_py --> n_ray_extractor_v2_py
  n_tools_mid360_xc_streak_py --> n_sensor_fan_py
  n_tools_mid360_xc_streak_py --> n_sensor_geom_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `tools/flowchart.py` | keep FLOWCHART.md's generated half true to the code. | - | - | `tests/test_flowchart.py` |
| `tools/mid360/amr_start.py` | Start run_tank.sh detached, with Ctrl-C (SIGINT) working. | - | `tools/mid360/record_start.sh` | - |
| `tools/mid360/amr_stop.sh` | Stop the AMR the way Ctrl-C does, so the motors get their stop command. | - | - | - |
| `tools/mid360/bag_record.sh` | Record the Mid-360's raw data for one run, so FAST-LIO can be replayed offline against it. | - | - | - |
| `tools/mid360/course.py` | drive a fixed test course through the console, and keep the result. | - | - | `tests/test_course.py` |
| `tools/mid360/delay_test.py` | Where does the motor delay come from? | `cmd_lead.py`, `mid360_capture.py`, `motor_bridge.py` | `tools/mid360/motor_gaps.py` | `tests/test_delay_test.py` |
| `tools/mid360/drive2_report.py` | What the second hand drive says, with the IMU gyro as the referee. | `sim/tank_spec_sim.py` | - | - |
| `tools/mid360/drive3_more.py` | Nose direction, sensor position, and stops, from the third drive. | `sim/tank_spec_sim.py` | - | - |
| `tools/mid360/edges.py` | Rise and fall of the wheels, on the log's own clock, so the wheel-log to gyro question cannot touch it. | `sim/tank_spec_sim.py` | - | - |
| `tools/mid360/extract_drive3.py` | Pull /Odometry, /livox/imu, /livox/lidar stamps and the wheel log into one npz. | - | `tools/mid360/record_stop.sh` | - |
| `tools/mid360/grade_phase2_check.py` | Grade phase 2's 200-iteration check from its own event file. | `read_events.py` | - | - |
| `tools/mid360/lag_diff.sh` | - | `tools/mid360/odom_probe.py` | - | - |
| `tools/mid360/lag_replay.sh` | - | - | - | - |
| `tools/mid360/lag_replay2.sh` | - | - | - | - |
| `tools/mid360/lag_trials.sh` | - | - | - | - |
| `tools/mid360/lag_watch.sh` | Why is FAST-LIO's pose 1.3 s late on some starts? | `tools/mid360/odom_probe.py` | - | - |
| `tools/mid360/livox_s_test.sh` | Point the Mid-360S config at this sensor, start the driver, and measure its topics. | - | - | - |
| `tools/mid360/lw_clean.sh` | Stop leftover test processes. | - | - | - |
| `tools/mid360/mid360_drive.sh` | Record a hand drive on the Mid-360: driver, FAST-LIO and a bag, beside the running motor server, which this never touches. | - | - | - |
| `tools/mid360/mid360_go.sh` | Bring the Mid-360 chain up CLEAN, then record. | `tools/mid360/odom_probe.py` | - | - |
| `tools/mid360/mid360_probe.py` | does the Mid-360 answer, on which port, and what does it say? | - | - | - |
| `tools/mid360/motor_gaps.py` | Three motor gaps the simulator still GUESSES, measured on the bench (MID360_PLAN 8.15, "Still assumed"). | `motor_bridge.py`, `sim/tank_dynamics.py`, `sim/tank_spec_sim.py`, `tools/mid360/delay_test.py` | - | `tests/test_motor_gaps.py` |
| `tools/mid360/obstacle_check.py` | what the Mid-360 really sees of a board, a pole, a box and a person. | `floor_plane.py`, `mid360_capture.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py`, `sim/mid360_view.py`, `sim/tank_spec_sim.py`, `world_map.py` | - | `tests/test_obstacle_check.py` |
| `tools/mid360/odom_probe.py` | - | - | `run_tank.sh`, `tools/mid360/lag_diff.sh`, `tools/mid360/lag_watch.sh`, `tools/mid360/mid360_go.sh` | - |
| `tools/mid360/pull_all.sh` | Copy every Mid-360 era recording from the Jetson. | - | - | - |
| `tools/mid360/record_preflight.sh` | Run when Pranav says ready, BEFORE starting anything. | - | - | - |
| `tools/mid360/record_start.sh` | After Pranav says ready: preflight, motor server, 30 s parked capture, recording. | `tools/mid360/amr_start.py` | - | - |
| `tools/mid360/record_stop.sh` | After Pranav says done: close the bag first, extract while the motor server is alive (extract_drive3 reads its clock from /api/state), then stop the ... | `tools/mid360/extract_drive3.py` | - | - |
| `tools/mid360/session_report.py` | score a data session's drive log, leg by leg. | `pose_slip.py` | - | `tests/test_course.py` |
| `tools/mid360/state.sh` | - | - | - | - |
| `tools/mid360/stops.py` | Coast after a key release, from a drive's npz (extract_drive3.py). | - | - | - |
| `tools/mid360/xc_allpts.sh` | Same drive through FAST-LIO with point_filter_num 1, dense cloud. | `tools/mid360/xc_cloud_dump.py` | - | - |
| `tools/mid360/xc_bandfloor.py` | Does a lower band floor paint phantoms? | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_bandlo.py` | - | `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py` | - | - |
| `tools/mid360/xc_beams.py` | What the Mid-360 can actually see, per direction, in the level frame. | `mid360_capture.py` | - | - |
| `tools/mid360/xc_cloud_dump.py` | Dump /cloud_registered and /Odometry from a replay into one npz. | - | `tools/mid360/xc_allpts.sh`, `tools/mid360/xc_replay_dense.sh` | - |
| `tools/mid360/xc_compare_caps.py` | Old parked capture against the new one with the enclosure on: mount, height, floor, and for each direction how much the view is blocked. | `mid360_capture.py` | - | - |
| `tools/mid360/xc_extra.py` | From existing data only: estimator repeatability, real near-field reach, the robot's own outline, and range scale inferred from odometry against the ... | `floor_plane.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_final_view.py` | The enclosure drive with Pranav's chosen sensing: all points, 5 cm floor. | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_health.py` | Is each recording fit to use? | - | - | - |
| `tools/mid360/xc_looptime.py` | Per-scan cost on the control thread on THIS machine: the node's cloud handling (convert, level, floor fit), then grid.update and ray extraction, as ... | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_make_view_table.py` | Write sim/mid360_view.py: what the Mid-360 can see, from REAL beam directions. | `mid360_capture.py` | - | - |
| `tools/mid360/xc_misc.py` | - | `sensor_fan.py` | - | - |
| `tools/mid360/xc_nearhits.py` | When the forward arc reads under 0.30 m: which cells, how tall, and do they stay put in the WORLD (real object) or in the ROBOT frame (itself), or ... | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_pipeline.py` | The real drive through the REAL floor fit, occupancy grid and ray extraction. | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_plant.py` | Feed the REAL wheel commands through the sim's own wheel model and compare the yaw rate it predicts against the gyro. | `sim/tank_dynamics.py`, `sim/tank_spec_sim.py` | - | - |
| `tools/mid360/xc_queue.sh` | - | - | - | - |
| `tools/mid360/xc_queue2.sh` | The two replays that need no LiDAR. | - | - | - |
| `tools/mid360/xc_reach.py` | Per-scan hit probability and confirmation range for a real obstacle, from the sensor's REAL beam directions. | `mid360_capture.py` | - | - |
| `tools/mid360/xc_replay_dense.sh` | Replay a recorded drive through FAST-LIO with a TEMPORARY config, dumping the cloud the map would read. | `tools/mid360/xc_cloud_dump.py` | - | - |
| `tools/mid360/xc_selfcheck.py` | Is the robot seeing itself? | `floor_plane.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_selfmask.py` | If the near hits come from the robot's own rear corners being painted into the map, masking those returns must remove them while leaving what is ... | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `tools/mid360/xc_simside.py` | What the policy sees in the simulator, with the same statistics as pipeline.py, so the two columns are comparable. | `sensor_fan.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py` | - | - |
| `tools/mid360/xc_sparse.py` | dense_publish_en false publishes one point per 0.3 m voxel. | - | - | - |
| `tools/mid360/xc_streak.py` | Is the right-rear streak a real thing or a grazing-edge artefact? | `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |

### G-drive. Driving stack on the Jetson (the control node and its pipeline)

```mermaid
flowchart LR
  subgraph drive_box["Driving stack on the Jetson (the control node and its pipeline)"]
    n_cloud_map_py["cloud_map.py"]
    n_cmd_lead_py["cmd_lead.py"]
    n_control_node_v2_py["control_node_v2.py"]
    n_control_node_v3_py["control_node_v3.py"]
    n_floor_plane_py["floor_plane.py"]
    n_lidar_headless_launch_py["lidar_headless.launch.py"]
    n_motor_bridge_py["motor_bridge.py"]
    n_pose_slip_py["pose_slip.py"]
    n_ray_extractor_py["ray_extractor.py"]
    n_ray_extractor_v2_py["ray_extractor_v2.py"]
    n_run_tank_sh["run_tank.sh"]
    n_safety_py["safety.py"]
    n_self_mask_py["self_mask.py"]
    n_sensor_fan_py["sensor_fan.py"]
    n_sensor_geom_py["sensor_geom.py"]
    n_stall_watch_py["stall_watch.py"]
    n_startup_scan_py["startup_scan.py"]
    n_step_logger_py["step_logger.py"]
    n_tank_api_py["tank_api.py"]
    n_tank_runtime_v2_py["tank_runtime_v2.py"]
    n_tank_runtime_v3_py["tank_runtime_v3.py"]
    n_wavefront_py["wavefront.py"]
    n_webserver_py["webserver.py"]
    n_wheel_odom_py["wheel_odom.py"]
    n_world_map_py["world_map.py"]
    n_world_planner_py["world_planner.py"]
  end
  n_camera_client_py(["camera_client.py<br/><i>camera</i>"]):::ext
  n_camera_link_py(["camera_link.py<br/><i>camera</i>"]):::ext
  n_camera_session_py(["camera_session.py<br/><i>camera</i>"]):::ext
  n_colour_fusion_py(["colour_fusion.py<br/><i>camera</i>"]):::ext
  n_gimbal_py(["gimbal.py<br/><i>camera</i>"]):::ext
  n_gimbal_driver_py(["gimbal_driver.py<br/><i>camera</i>"]):::ext
  n_gimbal_link_py(["gimbal_link.py<br/><i>camera</i>"]):::ext
  n_measure_tilt_py(["measure_tilt.py<br/><i>bench</i>"]):::ext
  n_pi_camera_node_py(["pi_camera_node.py<br/><i>camera</i>"]):::ext
  n_sim_tank_spec_sim_py(["sim/tank_spec_sim.py<br/><i>sim</i>"]):::ext
  n_tools_mid360_odom_probe_py(["tools/mid360/odom_probe.py<br/><i>tooling</i>"]):::ext
  n_twin_qr_py(["twin_qr.py<br/><i>twins</i>"]):::ext
  n_twin_server_py(["twin_server.py<br/><i>twins</i>"]):::ext
  n_cloud_map_py --> n_floor_plane_py
  n_cloud_map_py --> n_ray_extractor_py
  n_cloud_map_py --> n_sensor_fan_py
  n_control_node_v2_py --> n_floor_plane_py
  n_control_node_v2_py --> n_motor_bridge_py
  n_control_node_v2_py --> n_ray_extractor_v2_py
  n_control_node_v2_py --> n_safety_py
  n_control_node_v2_py --> n_sensor_geom_py
  n_control_node_v2_py --> n_sim_tank_spec_sim_py
  n_control_node_v2_py --> n_startup_scan_py
  n_control_node_v2_py --> n_step_logger_py
  n_control_node_v2_py --> n_tank_runtime_v2_py
  n_control_node_v2_py --> n_wavefront_py
  n_control_node_v3_py --> n_camera_client_py
  n_control_node_v3_py --> n_camera_link_py
  n_control_node_v3_py --> n_camera_session_py
  n_control_node_v3_py --> n_cloud_map_py
  n_control_node_v3_py --> n_cmd_lead_py
  n_control_node_v3_py --> n_colour_fusion_py
  n_control_node_v3_py --> n_control_node_v2_py
  n_control_node_v3_py --> n_gimbal_py
  n_control_node_v3_py --> n_gimbal_driver_py
  n_control_node_v3_py --> n_gimbal_link_py
  n_control_node_v3_py --> n_motor_bridge_py
  n_control_node_v3_py --> n_pi_camera_node_py
  n_control_node_v3_py --> n_pose_slip_py
  n_control_node_v3_py --> n_ray_extractor_v2_py
  n_control_node_v3_py --> n_safety_py
  n_control_node_v3_py --> n_sensor_fan_py
  n_control_node_v3_py --> n_sensor_geom_py
  n_control_node_v3_py --> n_sim_tank_spec_sim_py
  n_control_node_v3_py --> n_stall_watch_py
  n_control_node_v3_py --> n_startup_scan_py
  n_control_node_v3_py --> n_step_logger_py
  n_control_node_v3_py --> n_tank_api_py
  n_control_node_v3_py --> n_tank_runtime_v3_py
  n_control_node_v3_py --> n_twin_qr_py
  n_control_node_v3_py --> n_webserver_py
  n_control_node_v3_py --> n_wheel_odom_py
  n_control_node_v3_py --> n_world_map_py
  n_control_node_v3_py --> n_world_planner_py
  n_ray_extractor_py --> n_sensor_fan_py
  n_ray_extractor_v2_py --> n_ray_extractor_py
  n_ray_extractor_v2_py --> n_sensor_fan_py
  n_run_tank_sh --> n_control_node_v3_py
  n_run_tank_sh --> n_lidar_headless_launch_py
  n_run_tank_sh --> n_measure_tilt_py
  n_run_tank_sh --> n_tools_mid360_odom_probe_py
  n_run_tank_sh --> n_twin_server_py
  n_self_mask_py --> n_colour_fusion_py
  n_self_mask_py --> n_floor_plane_py
  n_self_mask_py --> n_sensor_fan_py
  n_tank_runtime_v2_py --> n_sim_tank_spec_sim_py
  n_tank_runtime_v3_py --> n_gimbal_py
  n_tank_runtime_v3_py --> n_sensor_fan_py
  n_tank_runtime_v3_py --> n_sim_tank_spec_sim_py
  n_tank_runtime_v3_py --> n_tank_runtime_v2_py
  n_world_planner_py --> n_wavefront_py
  n_world_planner_py --> n_world_map_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `cloud_map.py` | the LiDAR's own map: every point it has ever returned, voxelised, accumulated, carved by what the sensor can currently see, coloured by the camera ... | `floor_plane.py`, `ray_extractor.py`, `sensor_fan.py` | `camera_client.py`, `control_node_v3.py`, `measure_gimbal.py`, `session_to_colmap.py`, `sim_server.py` | `tests/test_box_inspect.py`, `tests/test_cloud_map.py`, `tests/test_colour_fusion.py`, `tests/test_frontend.py`, `tests/test_session_to_colmap.py`, `verify_fixlists.py` |
| `cmd_lead.py` | makes the chassis answer the policy sooner, by pushing harder while a command is changing. | - | `control_node_v3.py`, `tools/mid360/delay_test.py` | `sim/tests/test_dynamics.py`, `tests/test_delay_test.py` |
| `control_node_v2.py` | 50 Hz control node for the ONE-network v2 policy. | `floor_plane.py`, `motor_bridge.py`, `ray_extractor_v2.py`, `safety.py`, `sensor_geom.py`, `sim/tank_spec_sim.py`, `startup_scan.py`, `step_logger.py`, `tank_runtime_v2.py`, `wavefront.py` | `control_node_v3.py` | `tests/test_colour_fusion.py`, `tests/test_room_live.py`, `tests/test_session_to_mesh.py` |
| `control_node_v3.py` | the control loop, rebuilt to CONTROL_API.md. | `camera_client.py`, `camera_link.py`, `camera_session.py`, `cloud_map.py`, `cmd_lead.py`, `colour_fusion.py`, `control_node_v2.py`, `gimbal.py`, `gimbal_driver.py`, `gimbal_link.py`, `motor_bridge.py`, `pi_camera_node.py`, `pose_slip.py`, `ray_extractor_v2.py`, `safety.py`, `sensor_fan.py`, `sensor_geom.py`, `sim/tank_spec_sim.py`, `stall_watch.py`, `startup_scan.py`, `step_logger.py`, `tank_api.py`, `tank_runtime_v3.py`, `twin_qr.py`, `webserver.py`, `wheel_odom.py`, `world_map.py`, `world_planner.py` | `run_tank.sh`, `sim_server.py` | `tests/test_arrival.py`, `tests/test_cloud_map.py`, `tests/test_delay_test.py`, `tests/test_gimbal_link.py`, `tests/test_gimbal_node.py`, `tests/test_no_lidar.py`, `tests/test_plan_cache.py`, `tests/test_pose_slip.py`, `tests/test_room_live.py`, `tests/test_twin.py`, `tests/test_web_console.py`, `verify_fixlists.py` |
| `floor_plane.py` | measure where the floor is, every scan, from the cloud. | - | `camera_channel.py`, `cloud_map.py`, `control_node_v2.py`, `dump_near_field.py`, `measure_floor_noise.py`, `measure_glossy.py`, `self_mask.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_bandfloor.py`, `tools/mid360/xc_extra.py`, `tools/mid360/xc_final_view.py`, `tools/mid360/xc_looptime.py`, `tools/mid360/xc_nearhits.py`, `tools/mid360/xc_pipeline.py`, `tools/mid360/xc_selfcheck.py`, `tools/mid360/xc_selfmask.py`, `tools/mid360/xc_streak.py` | `test_floor_plane.py`, `tests/test_cloud_map.py`, `tests/test_low_channel.py`, `verify_fixlists.py` |
| `lidar_headless.launch.py` | the Unitree L2 node, without rviz. | - | `run_tank.sh` | - |
| `motor_bridge.py` | Hiwonder 4-Channel Encoder Motor Driver bridge for the tank. | - | `amr_status.py`, `calibrate_2motor.py`, `characterize.py`, `characterize_sensing.py`, `control_node_v2.py`, `control_node_v3.py`, `measure_coast_3way.py`, `measure_encoder_scale.py`, `measure_fall_tau.py`, `measure_lidar_offset.py`, `measure_steering_response.py`, `measure_yaw_align.py`, `motor_drive_test.py`, `motor_id.py`, `motor_probe.py`, `motor_spin_test.py`, `motor_symmetry_test.py`, `release_tracks.py`, `tools/mid360/delay_test.py`, `tools/mid360/motor_gaps.py`, `verify_geometry.py` | `tests/test_motor_bridge.py`, `verify_fixlists.py` |
| `pose_slip.py` | Notice when FAST-LIO's pose stops agreeing with the wheels. | - | `control_node_v3.py`, `tools/mid360/session_report.py` | `tests/test_pose_slip.py` |
| `ray_extractor.py` | Rolling occupancy grid and 16-ray extractor for the tank navigator. | `sensor_fan.py` | `analyse_drive.py`, `camera_channel.py`, `camera_planner.py`, `characterize_sensing.py`, `cloud_map.py`, `measure_dead_zone.py`, `ray_extractor_v2.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_bandfloor.py`, `tools/mid360/xc_final_view.py`, `tools/mid360/xc_looptime.py`, `tools/mid360/xc_nearhits.py`, `tools/mid360/xc_pipeline.py`, `tools/mid360/xc_selfmask.py`, `tools/mid360/xc_streak.py` | `sim/tests/test_sim_grid.py`, `test_map_hygiene.py`, `test_retrain_fixes.py`, `tests/test_camera_channel.py`, `tests/test_camera_planner.py`, `tests/test_obstacle_check.py`, `verify_fixlists.py` |
| `ray_extractor_v2.py` | ray ranges plus the validity flags. | `ray_extractor.py`, `sensor_fan.py` | `camera_channel.py`, `control_node_v2.py`, `control_node_v3.py`, `measure_glossy.py`, `sim_server.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_bandfloor.py`, `tools/mid360/xc_final_view.py`, `tools/mid360/xc_looptime.py`, `tools/mid360/xc_nearhits.py`, `tools/mid360/xc_pipeline.py`, `tools/mid360/xc_selfmask.py`, `tools/mid360/xc_streak.py` | `sim/tests/test_sim_grid.py`, `test_map_hygiene.py`, `test_retrain_fixes.py`, `test_runtime_v2.py`, `tests/test_arrival.py`, `tests/test_camera_channel.py`, `tests/test_camera_planner.py`, `tests/test_cloud_map.py`, `tests/test_frontend.py`, `tests/test_low_channel.py`, `tests/test_mid360_fade.py`, `tests/test_plan_cache.py`, `verify_fixlists.py` |
| `run_tank.sh` | bring the whole tank up with one command. | `control_node_v3.py`, `lidar_headless.launch.py`, `measure_tilt.py`, `tools/mid360/odom_probe.py`, `twin_server.py` | - | - |
| `safety.py` | Safety layer sitting between TankPolicy and the motors. | - | `control_node_v2.py`, `control_node_v3.py` | `tests/test_amr_status.py`, `tests/test_camera_planner.py`, `tests/test_delay_test.py`, `tests/test_no_lidar.py`, `tests/test_safety.py`, `verify_fixlists.py` |
| `self_mask.py` | which pixels and which points are the TANK ITSELF. | `colour_fusion.py`, `floor_plane.py`, `sensor_fan.py` | `camera_channel.py`, `camera_client.py`, `camera_planner.py`, `sim/camera_sim.py` | `tests/test_camera_channel.py`, `tests/test_camera_planner.py`, `tests/test_self_mask.py`, `verify_fixlists.py` |
| `sensor_fan.py` | THE ray-fan geometry, shared by the sim and the robot. | - | `Tank_Train.ipynb`, `analyse_drive.py`, `camera_channel.py`, `cloud_map.py`, `control_node_v3.py`, `measure_dead_zone.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `self_mask.py`, `sim/sim_grid.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `spot_check.py`, `tank_runtime_v3.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_bandfloor.py`, `tools/mid360/xc_final_view.py`, `tools/mid360/xc_looptime.py`, `tools/mid360/xc_misc.py`, `tools/mid360/xc_nearhits.py`, `tools/mid360/xc_pipeline.py`, `tools/mid360/xc_selfmask.py`, `tools/mid360/xc_simside.py`, `tools/mid360/xc_streak.py`, `twin_server.py` | `sim/tests/test_camera_sim.py`, `sim/tests/test_footprint.py`, `sim/tests/test_sim_grid.py`, `sim/tests/test_tank_task.py`, `test_map_hygiene.py`, `test_retrain_fixes.py`, `test_runtime_v3.py`, `tests/test_box_inspect.py`, `tests/test_camera_channel.py`, `tests/test_camera_parity.py`, `tests/test_cloud_map.py`, `tests/test_home.py`, `tests/test_low_channel.py`, `tests/test_mid360_fade.py`, `verify_fixlists.py` |
| `sensor_geom.py` | Pure-numpy sensor geometry and calibration loaders. | - | `characterize.py`, `characterize_sensing.py`, `control_node_v2.py`, `control_node_v3.py`, `dump_near_field.py`, `measure_coast_3way.py`, `measure_dead_zone.py`, `measure_floor.py`, `measure_floor_noise.py`, `measure_glossy.py`, `measure_lidar_offset.py`, `measure_range_accuracy.py`, `measure_tilt.py`, `measure_yaw_align.py`, `session_to_colmap.py`, `session_to_mesh.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_bandfloor.py`, `tools/mid360/xc_extra.py`, `tools/mid360/xc_final_view.py`, `tools/mid360/xc_looptime.py`, `tools/mid360/xc_nearhits.py`, `tools/mid360/xc_pipeline.py`, `tools/mid360/xc_selfcheck.py`, `tools/mid360/xc_selfmask.py`, `tools/mid360/xc_streak.py` | `tests/test_colour_fusion.py`, `tests/test_obstacle_check.py`, `tests/test_room_live.py`, `tests/test_session_to_colmap.py`, `tests/test_session_to_mesh.py`, `verify_fixlists.py` |
| `stall_watch.py` | Notice that the tank has stopped getting anywhere, and get it out. | - | `control_node_v3.py`, `sim/tank_task.py` | `tests/test_stall_watch.py`, `verify_fixlists.py` |
| `startup_scan.py` | rotate in place to map the room before driving. | - | `control_node_v2.py`, `control_node_v3.py` | `tests/test_startup_scan.py` |
| `step_logger.py` | Append-only JSONL logger for every control step, plus a replay reader. | - | `control_node_v2.py`, `control_node_v3.py` | `tests/test_safety.py` |
| `tank_api.py` | the boundary between the 50 Hz control loop and any frontend. | - | `box_mission.py`, `control_node_v3.py`, `d455_vision/sign_host.py`, `gesture_mission.py`, `play_v2.py`, `play_v2_deadband.py`, `sim_server.py`, `train_v2.py`, `vision_node.py` | `tests/test_amr_status.py`, `tests/test_arrival.py`, `tests/test_box_inspect.py`, `tests/test_box_mission.py`, `tests/test_frontend.py`, `tests/test_gesture_mission.py`, `tests/test_point_to_go.py`, `tests/test_pose_slip.py`, `tests/test_room_live.py`, `tests/test_web_console.py`, `verify_fixlists.py` |
| `tank_runtime_v2.py` | the deployed side of the 144-dim v2 policy. | `sim/tank_spec_sim.py` | `control_node_v2.py`, `tank_runtime_v3.py` | `test_runtime_v2.py` |
| `tank_runtime_v3.py` | deployment runtime for the RETRAINED (v3) policy. | `gimbal.py`, `sensor_fan.py`, `sim/tank_spec_sim.py`, `tank_runtime_v2.py` | `control_node_v3.py` | `test_retrain_fixes.py`, `test_runtime_v3.py`, `verify_fixlists.py` |
| `wavefront.py` | Wavefront geodesic planner - shared by the simulator and the robot. | - | `box_inspect.py`, `control_node_v2.py`, `sim/room_eval.py`, `sim/tank_task.py`, `world_planner.py` | `sim/tests/test_world_gen.py`, `tests/test_camera_planner.py`, `tests/test_plan_cache.py`, `tests/test_wavefront.py`, `tests/test_waypoint_bearing.py`, `verify_fixlists.py` |
| `webserver.py` | the frontend transport. | - | `control_node_v3.py`, `sim_server.py`, `twin_server.py` | `tests/test_amr_status.py`, `tests/test_cloud_map.py`, `tests/test_frontend.py`, `tests/test_room_live.py`, `tests/test_web_console.py`, `verify_fixlists.py` |
| `wheel_odom.py` | where the AMR is when no LiDAR is running. | - | `control_node_v3.py` | `tests/test_no_lidar.py` |
| `world_map.py` | the persistent, whole-room map, in the dock frame. | - | `box_inspect.py`, `camera_planner.py`, `control_node_v3.py`, `sim_server.py`, `tools/mid360/obstacle_check.py`, `world_planner.py` | `test_map_hygiene.py`, `tests/test_arrival.py`, `tests/test_box_goal.py`, `tests/test_box_inspect.py`, `tests/test_box_mission.py`, `tests/test_camera_planner.py`, `tests/test_frontend.py`, `tests/test_mid360_fade.py`, `tests/test_plan_cache.py`, `tests/test_point_to_go.py`, `tests/test_web_console.py`, `verify_fixlists.py` |
| `world_planner.py` | routes over the WHOLE room map, not the rolling window. | `wavefront.py`, `world_map.py` | `box_inspect.py`, `control_node_v3.py`, `point_to_go.py` | `tests/test_box_inspect.py`, `tests/test_camera_planner.py`, `tests/test_mid360_fade.py`, `tests/test_plan_cache.py`, `tests/test_web_console.py`, `verify_fixlists.py` |

### G-console. AMR console (web/, served by the control node on :8080)

```mermaid
flowchart LR
  subgraph console_box["AMR console (web/, served by the control node on :8080)"]
    n_web_app_js["web/app.js"]
    n_web_index_html["web/index.html"]
    n_web_splat_js["web/splat.js"]
    n_web_style_css["web/style.css"]
  end
  n_web_theme_theme_css(["web/theme/theme.css<br/><i>twins</i>"]):::ext
  n_web_theme_theme_js(["web/theme/theme.js<br/><i>twins</i>"]):::ext
  n_web_index_html --> n_web_app_js
  n_web_index_html --> n_web_splat_js
  n_web_index_html --> n_web_style_css
  n_web_index_html --> n_web_theme_theme_css
  n_web_index_html --> n_web_theme_theme_js
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `web/app.js` | app.js - the tank console. | - | `web/index.html` | - |
| `web/index.html` | page: Megatron · AMR map | `web/app.js`, `web/splat.js`, `web/style.css`, `web/theme/theme.css`, `web/theme/theme.js` | - | - |
| `web/make_icons.py` | draw the PWA icons with numpy and zlib. | - | - | - |
| `web/splat.js` | splat.js - a 3D Gaussian Splatting viewer for the tank console. | - | `web/index.html` | - |
| `web/style.css` | style.css - the AMR console. | - | `web/index.html` | - |
| `web/sw.js` | sw.js - caches the shell so the console opens instantly and, when the robot is off, shows its own "reconnecting" state instead of a browser error ... | - | - | - |

### G-camera. Camera, colour point cloud and gimbal

```mermaid
flowchart LR
  subgraph camera_box["Camera, colour point cloud and gimbal"]
    n_camera_channel_py["camera_channel.py"]
    n_camera_client_py["camera_client.py"]
    n_camera_link_py["camera_link.py"]
    n_camera_planner_py["camera_planner.py"]
    n_camera_session_py["camera_session.py"]
    n_colour_fusion_py["colour_fusion.py"]
    n_gimbal_py["gimbal.py"]
    n_gimbal_driver_py["gimbal_driver.py"]
    n_gimbal_link_py["gimbal_link.py"]
    n_gimbal_point_py["gimbal_point.py"]
    n_gimbal_server_py["gimbal_server.py"]
    n_gimbal_tracker_py["gimbal_tracker.py"]
    n_pi_camera_node_py["pi_camera_node.py"]
  end
  n_cloud_map_py(["cloud_map.py<br/><i>drive</i>"]):::ext
  n_floor_plane_py(["floor_plane.py<br/><i>drive</i>"]):::ext
  n_ray_extractor_py(["ray_extractor.py<br/><i>drive</i>"]):::ext
  n_ray_extractor_v2_py(["ray_extractor_v2.py<br/><i>drive</i>"]):::ext
  n_self_mask_py(["self_mask.py<br/><i>drive</i>"]):::ext
  n_sensor_fan_py(["sensor_fan.py<br/><i>drive</i>"]):::ext
  n_twin_server_py(["twin_server.py<br/><i>twins</i>"]):::ext
  n_world_map_py(["world_map.py<br/><i>drive</i>"]):::ext
  n_camera_channel_py --> n_colour_fusion_py
  n_camera_channel_py --> n_floor_plane_py
  n_camera_channel_py --> n_ray_extractor_py
  n_camera_channel_py --> n_ray_extractor_v2_py
  n_camera_channel_py --> n_self_mask_py
  n_camera_channel_py --> n_sensor_fan_py
  n_camera_client_py --> n_camera_link_py
  n_camera_client_py --> n_camera_session_py
  n_camera_client_py --> n_cloud_map_py
  n_camera_client_py --> n_colour_fusion_py
  n_camera_client_py --> n_pi_camera_node_py
  n_camera_client_py --> n_self_mask_py
  n_camera_planner_py --> n_camera_channel_py
  n_camera_planner_py --> n_colour_fusion_py
  n_camera_planner_py --> n_ray_extractor_py
  n_camera_planner_py --> n_self_mask_py
  n_camera_planner_py --> n_world_map_py
  n_camera_session_py --> n_camera_client_py
  n_gimbal_driver_py --> n_gimbal_py
  n_gimbal_link_py --> n_gimbal_driver_py
  n_gimbal_point_py --> n_gimbal_py
  n_gimbal_point_py --> n_gimbal_driver_py
  n_gimbal_point_py --> n_gimbal_link_py
  n_gimbal_server_py --> n_gimbal_driver_py
  n_gimbal_server_py --> n_gimbal_link_py
  n_gimbal_tracker_py --> n_gimbal_py
  n_gimbal_tracker_py --> n_gimbal_driver_py
  n_gimbal_tracker_py --> n_gimbal_link_py
  n_gimbal_tracker_py --> n_twin_server_py
  n_pi_camera_node_py --> n_camera_link_py
  n_pi_camera_node_py --> n_gimbal_driver_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `camera_channel.py` | the ROBOT's half of the depth-camera LOW channel. | `colour_fusion.py`, `floor_plane.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `self_mask.py`, `sensor_fan.py` | `camera_planner.py` | `tests/test_camera_channel.py`, `tests/test_camera_parity.py`, `tests/test_camera_planner.py`, `verify_fixlists.py` |
| `camera_client.py` | take camera frames, find the pose they were taken at, colour the LiDAR's voxels, record the inputs. | `camera_link.py`, `camera_session.py`, `cloud_map.py`, `colour_fusion.py`, `pi_camera_node.py`, `self_mask.py` | `camera_session.py`, `control_node_v3.py`, `session_to_colmap.py`, `twin_scan.py` | `tests/test_camera_capture.py`, `tests/test_colour_fusion.py`, `tests/test_twin.py`, `verify_fixlists.py` |
| `camera_link.py` | the Pi-to-Jetson RGB-D wire, and the only definition of it. | - | `box_range_study.py`, `camera_client.py`, `control_node_v3.py`, `pi_camera_node.py`, `session_to_colmap.py`, `session_to_mesh.py` | `tests/test_box_range_study.py`, `tests/test_colour_fusion.py`, `tests/test_gimbal_node.py`, `tests/test_session_to_colmap.py`, `tests/test_session_to_mesh.py`, `verify_fixlists.py` |
| `camera_planner.py` | camera evidence into the PLANNER's map, under the LiDAR's own evidence rules. | `camera_channel.py`, `colour_fusion.py`, `ray_extractor.py`, `self_mask.py`, `world_map.py` | - | `tests/test_camera_planner.py`, `verify_fixlists.py` |
| `camera_session.py` | record the INPUTS a better reconstruction would need, not the output this robot managed. | `camera_client.py` | `camera_client.py`, `control_node_v3.py` | `tests/test_colour_fusion.py`, `tests/test_session_to_colmap.py`, `tests/test_session_to_mesh.py`, `verify_fixlists.py` |
| `colour_fusion.py` | turn one RGB-D frame into colours for voxels that already exist, and refuse to do anything else. | - | `box_goal.py`, `box_range_study.py`, `camera_channel.py`, `camera_client.py`, `camera_planner.py`, `control_node_v3.py`, `d455_vision/sign_host.py`, `d455_vision/test_sign_host.py`, `driftwatch/replay.py`, `measure_gimbal.py`, `point_to_go.py`, `self_mask.py`, `session_to_colmap.py`, `session_to_mesh.py`, `sim/camera_sim.py` | `tests/test_box_goal.py`, `tests/test_box_mission.py`, `tests/test_camera_channel.py`, `tests/test_camera_parity.py`, `tests/test_camera_planner.py`, `tests/test_colour_fusion.py`, `tests/test_gimbal.py`, `tests/test_point_to_go.py`, `tests/test_self_mask.py`, `tests/test_session_to_colmap.py`, `tests/test_session_to_mesh.py`, `verify_fixlists.py` |
| `gimbal.py` | the ONE definition of the pan-tilt gimbal, imported by both sides. | - | `analyse_drive.py`, `control_node_v3.py`, `expert_gate.py`, `gesture_mission.py`, `gimbal_driver.py`, `gimbal_point.py`, `gimbal_tracker.py`, `measure_gimbal.py`, `net_sweep.py`, `play_v2.py`, `play_v2_deadband.py`, `sim/gimbal_sim.py`, `sim/tank_task.py`, `sim_server.py`, `tank_env_v2.py`, `tank_runtime_v3.py`, `train_v2.py` | `sim/tests/test_tank_task.py`, `tests/test_gesture_mission.py`, `tests/test_gimbal.py`, `tests/test_gimbal_driver.py`, `tests/test_gimbal_node.py`, `tests/test_gimbal_point.py`, `verify_fixlists.py` |
| `gimbal_driver.py` | the Waveshare pan-tilt over USB serial, with the write CHECKED. | `gimbal.py` | `control_node_v3.py`, `gimbal_link.py`, `gimbal_point.py`, `gimbal_server.py`, `gimbal_tracker.py`, `measure_gimbal.py`, `pi_camera_node.py` | `tests/test_gimbal_driver.py`, `tests/test_gimbal_link.py`, `tests/test_gimbal_node.py`, `verify_fixlists.py` |
| `gimbal_link.py` | the gimbal on ANOTHER MACHINE, with the latency MEASURED. | `gimbal_driver.py` | `control_node_v3.py`, `gimbal_point.py`, `gimbal_server.py`, `gimbal_tracker.py`, `net_sweep.py`, `rtt_probe.py` | `tests/test_amr_status.py`, `tests/test_gimbal_link.py`, `tests/test_gimbal_point.py`, `verify_fixlists.py` |
| `gimbal_point.py` | put the camera at a KNOWN angle and hold it there. | `gimbal.py`, `gimbal_driver.py`, `gimbal_link.py`, `tests/test_gimbal_driver.py` | - | `tests/test_gimbal_point.py` |
| `gimbal_server.py` | the pan-tilt board, served over the network from the Pi. | `gimbal_driver.py`, `gimbal_link.py` | - | `tests/test_gimbal_link.py`, `verify_fixlists.py` |
| `gimbal_tracker.py` | keep the camera on one person while the AMR drives. | `gimbal.py`, `gimbal_driver.py`, `gimbal_link.py`, `twin_server.py` | `vision_node.py` | `tests/test_person_lock.py` |
| `pi_camera_node.py` | the Raspberry Pi end: D455 in, four-part frames out. | `camera_link.py`, `gimbal_driver.py` | `camera_client.py`, `control_node_v3.py`, `measure_camera_capture.py`, `measure_camera_tilt.py` | `tests/test_camera_capture.py`, `tests/test_colour_fusion.py`, `verify_fixlists.py` |

### G-missions. Box and gesture missions

```mermaid
flowchart LR
  subgraph missions_box["Box and gesture missions"]
    n_Box_Detector_Train_ipynb["Box_Detector_Train.ipynb"]
    n_box_detector_py["box_detector.py"]
    n_box_goal_py["box_goal.py"]
    n_box_inspect_py["box_inspect.py"]
    n_box_mission_py["box_mission.py"]
    n_box_range_study_py["box_range_study.py"]
    n_face_enroll_py["face_enroll.py"]
    n_face_id_py["face_id.py"]
    n_gesture_detector_py["gesture_detector.py"]
    n_gesture_mission_py["gesture_mission.py"]
    n_gesture_vocab_py["gesture_vocab.py"]
    n_person_lock_py["person_lock.py"]
    n_point_to_go_py["point_to_go.py"]
    n_vision_node_py["vision_node.py"]
  end
  n_camera_link_py(["camera_link.py<br/><i>camera</i>"]):::ext
  n_colour_fusion_py(["colour_fusion.py<br/><i>camera</i>"]):::ext
  n_gimbal_py(["gimbal.py<br/><i>camera</i>"]):::ext
  n_gimbal_tracker_py(["gimbal_tracker.py<br/><i>camera</i>"]):::ext
  n_tank_api_py(["tank_api.py<br/><i>drive</i>"]):::ext
  n_wavefront_py(["wavefront.py<br/><i>drive</i>"]):::ext
  n_world_map_py(["world_map.py<br/><i>drive</i>"]):::ext
  n_world_planner_py(["world_planner.py<br/><i>drive</i>"]):::ext
  n_Box_Detector_Train_ipynb --> n_box_inspect_py
  n_box_goal_py --> n_box_detector_py
  n_box_goal_py --> n_box_inspect_py
  n_box_goal_py --> n_colour_fusion_py
  n_box_inspect_py --> n_wavefront_py
  n_box_inspect_py --> n_world_map_py
  n_box_inspect_py --> n_world_planner_py
  n_box_mission_py --> n_box_goal_py
  n_box_mission_py --> n_box_inspect_py
  n_box_mission_py --> n_tank_api_py
  n_box_range_study_py --> n_box_detector_py
  n_box_range_study_py --> n_box_goal_py
  n_box_range_study_py --> n_box_inspect_py
  n_box_range_study_py --> n_camera_link_py
  n_box_range_study_py --> n_colour_fusion_py
  n_face_id_py --> n_face_enroll_py
  n_face_id_py --> n_gesture_detector_py
  n_face_id_py --> n_gesture_vocab_py
  n_gesture_detector_py --> n_box_detector_py
  n_gesture_mission_py --> n_box_inspect_py
  n_gesture_mission_py --> n_box_mission_py
  n_gesture_mission_py --> n_gesture_vocab_py
  n_gesture_mission_py --> n_gimbal_py
  n_gesture_mission_py --> n_point_to_go_py
  n_gesture_mission_py --> n_tank_api_py
  n_gesture_vocab_py --> n_gesture_detector_py
  n_person_lock_py --> n_face_id_py
  n_person_lock_py --> n_gesture_detector_py
  n_point_to_go_py --> n_box_goal_py
  n_point_to_go_py --> n_colour_fusion_py
  n_point_to_go_py --> n_gesture_detector_py
  n_point_to_go_py --> n_gesture_vocab_py
  n_point_to_go_py --> n_world_planner_py
  n_vision_node_py --> n_face_enroll_py
  n_vision_node_py --> n_face_id_py
  n_vision_node_py --> n_gesture_detector_py
  n_vision_node_py --> n_gesture_mission_py
  n_vision_node_py --> n_gesture_vocab_py
  n_vision_node_py --> n_gimbal_tracker_py
  n_vision_node_py --> n_person_lock_py
  n_vision_node_py --> n_tank_api_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `Box_Detector_Train.ipynb` | Box detector for the tank - Colab training notebook | `box_inspect.py` | - | - |
| `box_detector.py` | the trained box detector, behind one interface, with every missing dependency named AT STARTUP and never per frame. | - | `box_goal.py`, `box_range_study.py`, `gesture_detector.py` | `tests/test_box_goal.py`, `tests/test_box_mission.py`, `tests/test_box_range_study.py`, `tests/test_gesture_vocab.py`, `verify_fixlists.py` |
| `box_goal.py` | a detection in PIXELS becomes an oriented box in the ROOM, or a NAMED reason why it cannot. | `box_detector.py`, `box_inspect.py`, `colour_fusion.py` | `box_mission.py`, `box_range_study.py`, `point_to_go.py` | `tests/test_box_goal.py`, `tests/test_box_mission.py`, `tests/test_box_range_study.py`, `tests/test_point_to_go.py`, `verify_fixlists.py` |
| `box_inspect.py` | a box is a POSE and up to FIVE faces, and which of them the tank can actually get to is computed, never assumed. | `wavefront.py`, `world_map.py`, `world_planner.py` | `Box_Detector_Train.ipynb`, `box_goal.py`, `box_mission.py`, `box_range_study.py`, `gesture_mission.py` | `tests/test_box_goal.py`, `tests/test_box_inspect.py`, `tests/test_box_mission.py`, `tests/test_box_range_study.py`, `tests/test_gesture_mission.py`, `tests/test_gimbal.py`, `verify_fixlists.py` |
| `box_mission.py` | SEARCH, CANDIDATE, PLAN_FACES, APPROACH, ALIGN, READ, LOG, as a PURE state machine that has never heard of a tank. | `box_goal.py`, `box_inspect.py`, `tank_api.py` | `gesture_mission.py` | `tests/test_box_mission.py`, `tests/test_gesture_mission.py`, `verify_fixlists.py` |
| `box_range_study.py` | how close, how far, and at what confidence does the box detector actually work. | `box_detector.py`, `box_goal.py`, `box_inspect.py`, `camera_link.py`, `colour_fusion.py` | - | `tests/test_box_range_study.py`, `verify_fixlists.py` |
| `face_enroll.py` | enrolling a face the way a phone does: every side, one at a time. | - | `face_id.py`, `vision_node.py` | `tests/test_face_enroll.py`, `tests/test_face_id.py` |
| `face_id.py` | who is this person, and are they allowed to give orders. | `face_enroll.py`, `gesture_detector.py`, `gesture_vocab.py` | `person_lock.py`, `vision_node.py` | `tests/test_face_id.py`, `tests/test_person_lock.py` |
| `gesture_detector.py` | person KEYPOINTS, produced exactly the way boxes are. | `box_detector.py` | `d455_vision/live_gestures.py`, `d455_vision/sign_host.py`, `d455_vision/test_sign_host.py`, `face_id.py`, `gesture_vocab.py`, `person_lock.py`, `point_to_go.py`, `vision_node.py` | `tests/test_face_id.py`, `tests/test_gesture_vocab.py`, `tests/test_person_lock.py`, `tests/test_point_to_go.py`, `verify_fixlists.py` |
| `gesture_mission.py` | FOLLOW, SCAN_AND_STORE and POINT_TO_GO, as a PURE state machine that has never heard of a tank. | `box_inspect.py`, `box_mission.py`, `gesture_vocab.py`, `gimbal.py`, `point_to_go.py`, `tank_api.py` | `d455_vision/sign_host.py`, `vision_node.py` | `tests/test_face_id.py`, `tests/test_gesture_mission.py`, `verify_fixlists.py` |
| `gesture_vocab.py` | keypoints to a command, by a handful of angles. | `gesture_detector.py` | `d455_vision/hand_signs.py`, `d455_vision/live_gestures.py`, `d455_vision/sign_host.py`, `d455_vision/test_sign_host.py`, `face_id.py`, `gesture_mission.py`, `point_to_go.py`, `vision_node.py` | `tests/test_face_id.py`, `tests/test_gesture_mission.py`, `tests/test_gesture_vocab.py`, `tests/test_person_lock.py`, `tests/test_point_to_go.py`, `verify_fixlists.py` |
| `person_lock.py` | who the camera is locked on, and where to aim at them. | `face_id.py`, `gesture_detector.py` | `vision_node.py` | `tests/test_person_lock.py` |
| `point_to_go.py` | a pointed arm becomes a place on the floor, or a REFUSAL. | `box_goal.py`, `colour_fusion.py`, `gesture_detector.py`, `gesture_vocab.py`, `world_planner.py` | `d455_vision/sign_host.py`, `gesture_mission.py` | `tests/test_gesture_mission.py`, `tests/test_point_to_go.py`, `verify_fixlists.py` |
| `vision_node.py` | faces and hand signals, on the Pi, off the Jetson. | `face_enroll.py`, `face_id.py`, `gesture_detector.py`, `gesture_mission.py`, `gesture_vocab.py`, `gimbal_tracker.py`, `person_lock.py`, `tank_api.py` | - | `tests/test_face_id.py`, `tests/test_person_lock.py` |

### G-vision_lab. D455 hand signs, faces and follow, tried on the laptop first (d455_vision/)

```mermaid
flowchart LR
  subgraph vision_lab_box["D455 hand signs, faces and follow, tried on the laptop first (d455_vision/)"]
    n_d455_vision_check_camera_py["d455_vision/check_camera.py"]
    n_d455_vision_d455_camera_py["d455_vision/d455_camera.py"]
    n_d455_vision_hand_detector_py["d455_vision/hand_detector.py"]
    n_d455_vision_hand_signs_py["d455_vision/hand_signs.py"]
    n_d455_vision_live_gestures_py["d455_vision/live_gestures.py"]
    n_d455_vision_replay_drill_py["d455_vision/replay_drill.py"]
    n_d455_vision_sign_drill_py["d455_vision/sign_drill.py"]
    n_d455_vision_sign_host_py["d455_vision/sign_host.py"]
    n_d455_vision_test_hand_signs_py["d455_vision/test_hand_signs.py"]
    n_d455_vision_test_sign_host_py["d455_vision/test_sign_host.py"]
  end
  n_colour_fusion_py(["colour_fusion.py<br/><i>camera</i>"]):::ext
  n_gesture_detector_py(["gesture_detector.py<br/><i>missions</i>"]):::ext
  n_gesture_mission_py(["gesture_mission.py<br/><i>missions</i>"]):::ext
  n_gesture_vocab_py(["gesture_vocab.py<br/><i>missions</i>"]):::ext
  n_point_to_go_py(["point_to_go.py<br/><i>missions</i>"]):::ext
  n_tank_api_py(["tank_api.py<br/><i>drive</i>"]):::ext
  n_d455_vision_check_camera_py --> n_d455_vision_d455_camera_py
  n_d455_vision_hand_detector_py --> n_d455_vision_hand_signs_py
  n_d455_vision_hand_signs_py --> n_gesture_vocab_py
  n_d455_vision_live_gestures_py --> n_d455_vision_d455_camera_py
  n_d455_vision_live_gestures_py --> n_d455_vision_hand_detector_py
  n_d455_vision_live_gestures_py --> n_d455_vision_hand_signs_py
  n_d455_vision_live_gestures_py --> n_d455_vision_sign_drill_py
  n_d455_vision_live_gestures_py --> n_gesture_detector_py
  n_d455_vision_live_gestures_py --> n_gesture_vocab_py
  n_d455_vision_replay_drill_py --> n_d455_vision_hand_signs_py
  n_d455_vision_sign_drill_py --> n_d455_vision_hand_signs_py
  n_d455_vision_sign_host_py --> n_colour_fusion_py
  n_d455_vision_sign_host_py --> n_d455_vision_hand_detector_py
  n_d455_vision_sign_host_py --> n_d455_vision_hand_signs_py
  n_d455_vision_sign_host_py --> n_d455_vision_live_gestures_py
  n_d455_vision_sign_host_py --> n_gesture_detector_py
  n_d455_vision_sign_host_py --> n_gesture_mission_py
  n_d455_vision_sign_host_py --> n_gesture_vocab_py
  n_d455_vision_sign_host_py --> n_point_to_go_py
  n_d455_vision_sign_host_py --> n_tank_api_py
  n_d455_vision_test_hand_signs_py --> n_d455_vision_hand_detector_py
  n_d455_vision_test_hand_signs_py --> n_d455_vision_hand_signs_py
  n_d455_vision_test_sign_host_py --> n_colour_fusion_py
  n_d455_vision_test_sign_host_py --> n_d455_vision_hand_signs_py
  n_d455_vision_test_sign_host_py --> n_d455_vision_sign_host_py
  n_d455_vision_test_sign_host_py --> n_gesture_detector_py
  n_d455_vision_test_sign_host_py --> n_gesture_vocab_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `d455_vision/check_camera.py` | is the Intel RealSense D455 reachable from this Mac, and what does it deliver. | `d455_vision/d455_camera.py` | - | - |
| `d455_vision/d455_camera.py` | open the D455's colour stream on a Mac, as a plain webcam. | - | `d455_vision/check_camera.py`, `d455_vision/live_gestures.py` | - |
| `d455_vision/hand_detector.py` | MediaPipe's hand landmarker, returning `hand_signs.Hand`s. | `d455_vision/hand_signs.py` | `d455_vision/live_gestures.py`, `d455_vision/sign_host.py`, `d455_vision/test_hand_signs.py` | - |
| `d455_vision/hand_signs.py` | finger signs to a command, by joint angles. | `gesture_vocab.py` | `d455_vision/hand_detector.py`, `d455_vision/live_gestures.py`, `d455_vision/replay_drill.py`, `d455_vision/sign_drill.py`, `d455_vision/sign_host.py`, `d455_vision/test_hand_signs.py`, `d455_vision/test_sign_host.py` | - |
| `d455_vision/live_gestures.py` | the robot's own arm signs, run live on the D455 on this Mac. | `d455_vision/d455_camera.py`, `d455_vision/hand_detector.py`, `d455_vision/hand_signs.py`, `d455_vision/sign_drill.py`, `gesture_detector.py`, `gesture_vocab.py` | `d455_vision/sign_host.py` | - |
| `d455_vision/replay_drill.py` | re-score a saved drill under hand_signs.py's rules, current or overridden. | `d455_vision/hand_signs.py` | - | - |
| `d455_vision/sign_drill.py` | a guided accuracy test for the finger signs: prompt, record, score. | `d455_vision/hand_signs.py` | `d455_vision/live_gestures.py` | - |
| `d455_vision/sign_host.py` | the arm and finger signs, on the AMR, telling the AMR what to do. | `colour_fusion.py`, `d455_vision/hand_detector.py`, `d455_vision/hand_signs.py`, `d455_vision/live_gestures.py`, `gesture_detector.py`, `gesture_mission.py`, `gesture_vocab.py`, `point_to_go.py`, `tank_api.py` | `d455_vision/test_sign_host.py` | - |
| `d455_vision/test_hand_signs.py` | every finger sign, every refusal and the merge, on synthetic hands. | `d455_vision/hand_detector.py`, `d455_vision/hand_signs.py` | - | - |
| `d455_vision/test_sign_host.py` | sign_host.py without a camera, a model or a robot. | `colour_fusion.py`, `d455_vision/hand_signs.py`, `d455_vision/sign_host.py`, `gesture_detector.py`, `gesture_vocab.py` | - | - |

### G-sim. Simulator, training and grading

```mermaid
flowchart LR
  subgraph sim_box["Simulator, training and grading"]
    n_Tank_Train_ipynb["Tank_Train.ipynb"]
    n_Tank_Train_Mid360_ipynb["Tank_Train_Mid360.ipynb"]
    n_expert_gate_py["expert_gate.py"]
    n_play_v2_py["play_v2.py"]
    n_play_v2_deadband_py["play_v2_deadband.py"]
    n_profile_sim_step_py["profile_sim_step.py"]
    n_sim_camera_sim_py["sim/camera_sim.py"]
    n_sim_footprint_py["sim/footprint.py"]
    n_sim_gimbal_sim_py["sim/gimbal_sim.py"]
    n_sim_mid360_view_py["sim/mid360_view.py"]
    n_sim_room_eval_py["sim/room_eval.py"]
    n_sim_sim_grid_py["sim/sim_grid.py"]
    n_sim_tank_dynamics_py["sim/tank_dynamics.py"]
    n_sim_tank_spec_sim_py["sim/tank_spec_sim.py"]
    n_sim_tank_task_py["sim/tank_task.py"]
    n_sim_world_gen_py["sim/world_gen.py"]
    n_sim_server_py["sim_server.py"]
    n_tank_env_v2_py["tank_env_v2.py"]
    n_train_v2_py["train_v2.py"]
    n_view_v2_py["view_v2.py"]
  end
  n_cloud_map_py(["cloud_map.py<br/><i>drive</i>"]):::ext
  n_colour_fusion_py(["colour_fusion.py<br/><i>camera</i>"]):::ext
  n_control_node_v3_py(["control_node_v3.py<br/><i>drive</i>"]):::ext
  n_gimbal_py(["gimbal.py<br/><i>camera</i>"]):::ext
  n_ray_extractor_v2_py(["ray_extractor_v2.py<br/><i>drive</i>"]):::ext
  n_read_events_py(["read_events.py<br/><i>analysis</i>"]):::ext
  n_self_mask_py(["self_mask.py<br/><i>drive</i>"]):::ext
  n_sensor_fan_py(["sensor_fan.py<br/><i>drive</i>"]):::ext
  n_stall_watch_py(["stall_watch.py<br/><i>drive</i>"]):::ext
  n_tank_api_py(["tank_api.py<br/><i>drive</i>"]):::ext
  n_wavefront_py(["wavefront.py<br/><i>drive</i>"]):::ext
  n_webserver_py(["webserver.py<br/><i>drive</i>"]):::ext
  n_world_map_py(["world_map.py<br/><i>drive</i>"]):::ext
  n_Tank_Train_ipynb --> n_expert_gate_py
  n_Tank_Train_ipynb --> n_play_v2_py
  n_Tank_Train_ipynb --> n_read_events_py
  n_Tank_Train_ipynb --> n_sensor_fan_py
  n_Tank_Train_ipynb --> n_train_v2_py
  n_Tank_Train_Mid360_ipynb --> n_expert_gate_py
  n_Tank_Train_Mid360_ipynb --> n_play_v2_py
  n_Tank_Train_Mid360_ipynb --> n_sim_tank_task_py
  n_Tank_Train_Mid360_ipynb --> n_train_v2_py
  n_expert_gate_py --> n_gimbal_py
  n_expert_gate_py --> n_sim_tank_spec_sim_py
  n_expert_gate_py --> n_sim_tank_task_py
  n_expert_gate_py --> n_sim_world_gen_py
  n_play_v2_py --> n_gimbal_py
  n_play_v2_py --> n_sim_room_eval_py
  n_play_v2_py --> n_sim_tank_spec_sim_py
  n_play_v2_py --> n_sim_tank_task_py
  n_play_v2_py --> n_tank_api_py
  n_play_v2_deadband_py --> n_gimbal_py
  n_play_v2_deadband_py --> n_sim_room_eval_py
  n_play_v2_deadband_py --> n_sim_tank_spec_sim_py
  n_play_v2_deadband_py --> n_sim_tank_task_py
  n_play_v2_deadband_py --> n_tank_api_py
  n_profile_sim_step_py --> n_sim_tank_spec_sim_py
  n_profile_sim_step_py --> n_sim_tank_task_py
  n_sim_camera_sim_py --> n_colour_fusion_py
  n_sim_camera_sim_py --> n_self_mask_py
  n_sim_camera_sim_py --> n_sim_sim_grid_py
  n_sim_camera_sim_py --> n_sim_tank_spec_sim_py
  n_sim_footprint_py --> n_sim_tank_spec_sim_py
  n_sim_gimbal_sim_py --> n_gimbal_py
  n_sim_room_eval_py --> n_sim_tank_spec_sim_py
  n_sim_room_eval_py --> n_sim_world_gen_py
  n_sim_room_eval_py --> n_wavefront_py
  n_sim_sim_grid_py --> n_sensor_fan_py
  n_sim_sim_grid_py --> n_sim_footprint_py
  n_sim_sim_grid_py --> n_sim_mid360_view_py
  n_sim_sim_grid_py --> n_sim_tank_spec_sim_py
  n_sim_tank_dynamics_py --> n_sim_tank_spec_sim_py
  n_sim_tank_spec_sim_py --> n_sensor_fan_py
  n_sim_tank_spec_sim_py --> n_sim_gimbal_sim_py
  n_sim_tank_task_py --> n_gimbal_py
  n_sim_tank_task_py --> n_sensor_fan_py
  n_sim_tank_task_py --> n_sim_camera_sim_py
  n_sim_tank_task_py --> n_sim_footprint_py
  n_sim_tank_task_py --> n_sim_gimbal_sim_py
  n_sim_tank_task_py --> n_sim_sim_grid_py
  n_sim_tank_task_py --> n_sim_tank_dynamics_py
  n_sim_tank_task_py --> n_sim_tank_spec_sim_py
  n_sim_tank_task_py --> n_sim_world_gen_py
  n_sim_tank_task_py --> n_stall_watch_py
  n_sim_tank_task_py --> n_wavefront_py
  n_sim_world_gen_py --> n_sim_tank_spec_sim_py
  n_sim_server_py --> n_cloud_map_py
  n_sim_server_py --> n_control_node_v3_py
  n_sim_server_py --> n_gimbal_py
  n_sim_server_py --> n_ray_extractor_v2_py
  n_sim_server_py --> n_sim_tank_spec_sim_py
  n_sim_server_py --> n_tank_api_py
  n_sim_server_py --> n_webserver_py
  n_sim_server_py --> n_world_map_py
  n_tank_env_v2_py --> n_gimbal_py
  n_tank_env_v2_py --> n_sim_tank_spec_sim_py
  n_tank_env_v2_py --> n_sim_tank_task_py
  n_tank_env_v2_py --> n_sim_world_gen_py
  n_train_v2_py --> n_gimbal_py
  n_train_v2_py --> n_sim_camera_sim_py
  n_train_v2_py --> n_sim_tank_spec_sim_py
  n_train_v2_py --> n_sim_tank_task_py
  n_train_v2_py --> n_sim_world_gen_py
  n_train_v2_py --> n_tank_api_py
  n_train_v2_py --> n_tank_env_v2_py
  n_view_v2_py --> n_sim_tank_spec_sim_py
  n_view_v2_py --> n_sim_tank_task_py
  n_view_v2_py --> n_sim_world_gen_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `Tank_Train.ipynb` | Tank v2 - training on Colab | `expert_gate.py`, `play_v2.py`, `read_events.py`, `run_all_tests.py`, `sensor_fan.py`, `test_retrain_fixes.py`, `train_v2.py`, `verify_fixlists.py` | - | - |
| `Tank_Train_Mid360.ipynb` | AMR retrain on the Mid-360 | `expert_gate.py`, `play_v2.py`, `sim/tank_task.py`, `sim/tests/test_dynamics.py`, `sim/tests/test_footprint.py`, `sim/tests/test_sim_grid.py`, `sim/tests/test_tank_task.py`, `sim/tests/test_world_gen.py`, `test_floor_plane.py`, `test_map_hygiene.py`, `test_retrain_fixes.py`, `test_runtime_v3.py`, `train_v2.py` | - | - |
| `expert_gate.py` | the scripted pure-pursuit expert, and the pre-run gate. | `gimbal.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py` | `Tank_Train.ipynb`, `Tank_Train_Mid360.ipynb` | `verify_fixlists.py` |
| `gpu_python.sh` | run a sim script on the Orin's GPU. | - | - | - |
| `play_v2.py` | grade a trained policy. | `gimbal.py`, `sim/room_eval.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `tank_api.py` | `Tank_Train.ipynb`, `Tank_Train_Mid360.ipynb` | - |
| `play_v2_deadband.py` | play_v2.py - grade a trained policy. | `gimbal.py`, `sim/room_eval.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `tank_api.py` | - | `verify_fixlists.py` |
| `profile_sim_step.py` | where does a training step's time go, and is the GPU actually busy? | `sim/tank_spec_sim.py`, `sim/tank_task.py` | - | - |
| `sim/__init__.py` | - | - | - | - |
| `sim/camera_sim.py` | A faithful batched depth-camera sensor model, for the LOW observation channel. | `colour_fusion.py`, `self_mask.py`, `sim/sim_grid.py`, `sim/tank_spec_sim.py` | `sim/tank_task.py`, `train_v2.py` | `sim/tests/test_camera_sim.py`, `tests/test_camera_parity.py`, `verify_fixlists.py` |
| `sim/footprint.py` | the tank is a RECTANGLE, not a disc. | `sim/tank_spec_sim.py` | `sim/sim_grid.py`, `sim/tank_task.py` | `sim/tests/test_footprint.py`, `sim/tests/test_world_gen.py`, `verify_fixlists.py` |
| `sim/gimbal_sim.py` | sim/gimbal_sim.py - gimbal.py's arithmetic, batched in torch. | `gimbal.py` | `sim/tank_spec_sim.py`, `sim/tank_task.py` | `sim/tests/test_tank_task.py`, `verify_fixlists.py` |
| `sim/mid360_view.py` | What the Livox Mid-360 sees on this AMR. | - | `sim/sim_grid.py`, `tools/mid360/obstacle_check.py` | `sim/tests/test_tank_task.py`, `tests/test_mid360_fade.py`, `tests/test_obstacle_check.py`, `verify_fixlists.py` |
| `sim/room_eval.py` | the HELD-OUT scanned room, as an occupancy grid. | `sim/tank_spec_sim.py`, `sim/world_gen.py`, `wavefront.py` | `play_v2.py`, `play_v2_deadband.py` | - |
| `sim/sim_grid.py` | Accumulating occupancy grid with visibility marking, batched in torch. | `sensor_fan.py`, `sim/footprint.py`, `sim/mid360_view.py`, `sim/tank_spec_sim.py` | `sim/camera_sim.py`, `sim/tank_task.py` | `sim/tests/test_camera_sim.py`, `sim/tests/test_sim_grid.py`, `sim/tests/test_tank_task.py`, `test_retrain_fixes.py`, `test_runtime_v2.py`, `tests/test_camera_parity.py`, `tests/test_obstacle_check.py`, `verify_fixlists.py` |
| `sim/tank_dynamics.py` | Analytic tank body, batched in torch. | `sim/tank_spec_sim.py` | `sim/tank_task.py`, `tools/mid360/motor_gaps.py`, `tools/mid360/xc_plant.py` | `sim/tests/test_dynamics.py`, `sim/tests/test_tank_task.py`, `test_runtime_v2.py`, `tests/test_motor_gaps.py`, `verify_fixlists.py` |
| `sim/tank_spec_sim.py` | Every measured constant the simulator needs, in one place. | `sensor_fan.py`, `sim/gimbal_sim.py` | `analyse_drive.py`, `characterize.py`, `control_node_v2.py`, `control_node_v3.py`, `expert_gate.py`, `measure_steering_response.py`, `play_v2.py`, `play_v2_deadband.py`, `profile_sim_step.py`, `sim/camera_sim.py`, `sim/footprint.py`, `sim/room_eval.py`, `sim/sim_grid.py`, `sim/tank_dynamics.py`, `sim/tank_task.py`, `sim/world_gen.py`, `sim_server.py`, `spot_check.py`, `tank_env_v2.py`, `tank_runtime_v2.py`, `tank_runtime_v3.py`, `tools/mid360/drive2_report.py`, `tools/mid360/drive3_more.py`, `tools/mid360/edges.py`, `tools/mid360/motor_gaps.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_bandlo.py`, `tools/mid360/xc_plant.py`, `tools/mid360/xc_simside.py`, `train_v2.py`, `view_v2.py` | `sim/tests/test_camera_sim.py`, `sim/tests/test_dynamics.py`, `sim/tests/test_footprint.py`, `sim/tests/test_tank_task.py`, `sim/tests/test_world_gen.py`, `test_retrain_fixes.py`, `test_runtime_v2.py`, `test_runtime_v3.py`, `tests/test_box_inspect.py`, `tests/test_camera_planner.py`, `tests/test_delay_test.py`, `tests/test_plan_cache.py`, `verify_fixlists.py` |
| `sim/tank_task.py` | the observation and the reward set (v3 contract). | `gimbal.py`, `sensor_fan.py`, `sim/camera_sim.py`, `sim/footprint.py`, `sim/gimbal_sim.py`, `sim/sim_grid.py`, `sim/tank_dynamics.py`, `sim/tank_spec_sim.py`, `sim/world_gen.py`, `stall_watch.py`, `wavefront.py` | `Tank_Train_Mid360.ipynb`, `expert_gate.py`, `play_v2.py`, `play_v2_deadband.py`, `profile_sim_step.py`, `tank_env_v2.py`, `tools/mid360/xc_bandlo.py`, `tools/mid360/xc_simside.py`, `train_v2.py`, `view_v2.py` | `sim/tests/test_camera_sim.py`, `sim/tests/test_tank_task.py`, `test_retrain_fixes.py`, `test_runtime_v3.py`, `tests/test_waypoint_bearing.py`, `verify_fixlists.py` |
| `sim/world_gen.py` | procedural rooms for training, and the map that lies. | `sim/tank_spec_sim.py` | `expert_gate.py`, `sim/room_eval.py`, `sim/tank_task.py`, `tank_env_v2.py`, `tools/mid360/xc_bandlo.py`, `train_v2.py`, `view_v2.py` | `sim/tests/test_tank_task.py`, `sim/tests/test_world_gen.py`, `test_retrain_fixes.py`, `verify_fixlists.py` |
| `sim_server.py` | the whole console, driven by a fake tank, on any laptop. | `cloud_map.py`, `control_node_v3.py`, `gimbal.py`, `ray_extractor_v2.py`, `sim/tank_spec_sim.py`, `tank_api.py`, `webserver.py`, `world_map.py` | - | `tests/test_cloud_map.py`, `verify_fixlists.py` |
| `tank_env_v2.py` | rsl_rl 3.0 VecEnv wrapper around the analytic TankTask. | `gimbal.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py` | `train_v2.py` | `verify_fixlists.py` |
| `train_v2.py` | PPO training for the single flat policy (rsl_rl 3.0). | `gimbal.py`, `sim/camera_sim.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py`, `tank_api.py`, `tank_env_v2.py` | `Tank_Train.ipynb`, `Tank_Train_Mid360.ipynb` | - |
| `view_v2.py` | WATCH the analytic sim drive, inside Isaac Sim. | `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py` | - | - |

### G-twins. Doors page and digital twins (twin_server.py on :8090)

```mermaid
flowchart LR
  subgraph twins_box["Doors page and digital twins (twin_server.py on :8090)"]
    n_room_layout_py["room_layout.py"]
    n_twin_layout_py["twin_layout.py"]
    n_twin_qr_py["twin_qr.py"]
    n_twin_qr_sheet_py["twin_qr_sheet.py"]
    n_twin_scan_py["twin_scan.py"]
    n_twin_server_py["twin_server.py"]
    n_web_home_home_css["web/home/home.css"]
    n_web_home_home_js["web/home/home.js"]
    n_web_home_home_logic_js["web/home/home_logic.js"]
    n_web_home_index_html["web/home/index.html"]
    n_web_room_index_html["web/room/index.html"]
    n_web_room_room_css["web/room/room.css"]
    n_web_room_room_js["web/room/room.js"]
    n_web_theme_theme_css["web/theme/theme.css"]
    n_web_theme_theme_js["web/theme/theme.js"]
    n_web_twin_index_html["web/twin/index.html"]
    n_web_twin_twin_css["web/twin/twin.css"]
    n_web_twin_twin_js["web/twin/twin.js"]
    n_web_twin_twin_kit_js["web/twin/twin_kit.js"]
    n_web_twin_twin_logic_js["web/twin/twin_logic.js"]
    n_web_weld_index_html["web/weld/index.html"]
    n_web_weld_weld_css["web/weld/weld.css"]
    n_web_weld_weld_js["web/weld/weld.js"]
    n_web_weld_weld_logic_js["web/weld/weld_logic.js"]
    n_web_weld_weld_view_js["web/weld/weld_view.js"]
    n_weld_layout_py["weld_layout.py"]
  end
  n_camera_client_py(["camera_client.py<br/><i>camera</i>"]):::ext
  n_sensor_fan_py(["sensor_fan.py<br/><i>drive</i>"]):::ext
  n_three_js__vendored__web_twin_vendor_(["three.js (vendored, web/twin/vendor)"]):::ext
  n_webserver_py(["webserver.py<br/><i>drive</i>"]):::ext
  n_room_layout_py --> n_weld_layout_py
  n_twin_qr_sheet_py --> n_room_layout_py
  n_twin_qr_sheet_py --> n_twin_layout_py
  n_twin_qr_sheet_py --> n_weld_layout_py
  n_twin_scan_py --> n_camera_client_py
  n_twin_scan_py --> n_twin_qr_py
  n_twin_server_py --> n_room_layout_py
  n_twin_server_py --> n_sensor_fan_py
  n_twin_server_py --> n_twin_layout_py
  n_twin_server_py --> n_twin_qr_sheet_py
  n_twin_server_py --> n_webserver_py
  n_twin_server_py --> n_weld_layout_py
  n_web_home_home_js --> n_web_home_home_logic_js
  n_web_home_index_html --> n_web_home_home_css
  n_web_home_index_html --> n_web_home_home_js
  n_web_home_index_html --> n_web_theme_theme_css
  n_web_home_index_html --> n_web_theme_theme_js
  n_web_room_index_html --> n_web_room_room_css
  n_web_room_index_html --> n_web_room_room_js
  n_web_room_index_html --> n_web_theme_theme_css
  n_web_room_index_html --> n_web_theme_theme_js
  n_web_room_index_html --> n_web_twin_twin_css
  n_web_room_index_html --> n_web_weld_weld_css
  n_web_room_room_js --> n_web_twin_twin_kit_js
  n_web_room_room_js --> n_web_weld_weld_view_js
  n_web_twin_index_html --> n_web_theme_theme_css
  n_web_twin_index_html --> n_web_theme_theme_js
  n_web_twin_index_html --> n_web_twin_twin_css
  n_web_twin_index_html --> n_web_twin_twin_js
  n_web_twin_twin_js --> n_web_twin_twin_kit_js
  n_web_twin_twin_kit_js --> n_three_js__vendored__web_twin_vendor_
  n_web_twin_twin_kit_js --> n_web_twin_twin_logic_js
  n_web_weld_index_html --> n_web_theme_theme_css
  n_web_weld_index_html --> n_web_theme_theme_js
  n_web_weld_index_html --> n_web_twin_twin_css
  n_web_weld_index_html --> n_web_weld_weld_css
  n_web_weld_index_html --> n_web_weld_weld_js
  n_web_weld_weld_js --> n_web_twin_twin_kit_js
  n_web_weld_weld_js --> n_web_weld_weld_view_js
  n_web_weld_weld_view_js --> n_web_twin_twin_kit_js
  n_web_weld_weld_view_js --> n_web_weld_weld_logic_js
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `room_layout.py` | the demo lab room, expanded from a small JSON file into its furniture, its four taped weld-inspection zones, the test coupons lying in them, and the ... | `weld_layout.py` | `twin_qr_sheet.py`, `twin_server.py` | `tests/test_home.py`, `tests/test_room.py` |
| `twin_layout.py` | the demo warehouse, expanded from a small JSON file into every rack, every slot and the QR catalogue that maps a code to a slot. | - | `twin_qr_sheet.py`, `twin_server.py` | `tests/test_home.py`, `tests/test_room.py`, `tests/test_twin.py`, `tests/test_weld.py` |
| `twin_qr.py` | read QR codes off camera frames and tell the twin server. | - | `control_node_v3.py`, `twin_scan.py` | `tests/test_twin.py` |
| `twin_qr_sheet.py` | printable QR labels for the demo warehouse, the demo weld bay and the demo room's weld-inspection coupons. | `room_layout.py`, `twin_layout.py`, `weld_layout.py` | `twin_server.py` | - |
| `twin_scan.py` | read QR codes with a camera and fill the digital twin, WITHOUT the rest of the robot stack running. | `camera_client.py`, `twin_qr.py` | - | - |
| `twin_server.py` | the digital twin's server. | `room_layout.py`, `sensor_fan.py`, `twin_layout.py`, `twin_qr_sheet.py`, `webserver.py`, `weld_layout.py` | `gimbal_tracker.py`, `run_tank.sh` | `tests/test_home.py`, `tests/test_no_lidar.py`, `tests/test_room.py`, `tests/test_room_live.py`, `tests/test_twin.py`, `tests/test_weld.py` |
| `web/home/home.css` | home.css - the doors. | - | `web/home/index.html` | - |
| `web/home/home.js` | home.js - the doors page: what is behind each door, the name plates, the twin chooser and the "open my last view" option. | `web/home/home_logic.js` | `web/home/index.html` | - |
| `web/home/home_logic.js` | home_logic.js - the doors page's pure logic: no DOM, no canvas, nothing that needs a browser, so tests/js_home.mjs runs every function here under ... | - | `web/home/home.js` | - |
| `web/home/index.html` | page: Megatron | `web/home/home.css`, `web/home/home.js`, `web/theme/theme.css`, `web/theme/theme.js` | - | - |
| `web/room/index.html` | page: Megatron · Room twin | `web/room/room.css`, `web/room/room.js`, `web/theme/theme.css`, `web/theme/theme.js`, `web/twin/twin.css`, `web/weld/weld.css` | - | - |
| `web/room/room.css` | room.css - the room twin's own few differences. | - | `web/room/index.html` | - |
| `web/room/room.js` | room.js - the room digital twin: a DRAWN copy of the robotics lab, laid out from Pranav's photos of it, in the same software look as the warehouse ... | `web/twin/twin_kit.js`, `web/weld/weld_view.js` | `web/room/index.html` | - |
| `web/theme/theme.css` | theme.css - the one look shared by the doors, the AMR map and the digital twins. | - | `web/home/index.html`, `web/index.html`, `web/room/index.html`, `web/twin/index.html`, `web/weld/index.html` | - |
| `web/theme/theme.js` | theme.js - day or night, the view switch, the twin chooser and the roller shutter, for every page that links theme.css. | - | `web/home/index.html`, `web/index.html`, `web/room/index.html`, `web/twin/index.html`, `web/weld/index.html` | - |
| `web/twin/index.html` | page: Megatron · Warehouse twin | `web/theme/theme.css`, `web/theme/theme.js`, `web/twin/twin.css`, `web/twin/twin.js` | - | - |
| `web/twin/twin.css` | twin.css - the manager-facing twin. | - | `web/room/index.html`, `web/twin/index.html`, `web/weld/index.html` | - |
| `web/twin/twin.js` | twin.js - the warehouse digital twin: a DRAWN warehouse whose racks fill in live as the AMR reads QR codes. | `web/twin/twin_kit.js` | `web/twin/index.html` | - |
| `web/twin/twin_kit.js` | twin_kit.js - what every Megatron digital twin page draws and does the same way: the hall (floor, zones, walls, the dock), the camera, the pretend ... | `three.js (vendored, web/twin/vendor)`, `web/twin/twin_logic.js` | `web/room/room.js`, `web/twin/twin.js`, `web/weld/weld.js`, `web/weld/weld_view.js` | - |
| `web/twin/twin_logic.js` | twin_logic.js - everything in the twin page that is not drawing. | - | `web/twin/twin_kit.js` | - |
| `web/weld/index.html` | page: Megatron · Weld twin | `web/theme/theme.css`, `web/theme/theme.js`, `web/twin/twin.css`, `web/weld/weld.css`, `web/weld/weld.js` | - | - |
| `web/weld/weld.css` | weld.css - what the weld twin adds to the warehouse twin's panels (../twin/twin.css). | - | `web/room/index.html`, `web/weld/index.html` | - |
| `web/weld/weld.js` | weld.js - the weld inspection digital twin: a DRAWN fabrication bay in three zones, with workpieces on the floor whose welds the AMR drives to and ... | `web/twin/twin_kit.js`, `web/weld/weld_view.js` | `web/weld/index.html` | - |
| `web/weld/weld_logic.js` | weld_logic.js - everything in the weld inspection page that is not drawing. | - | `web/weld/weld_view.js` | - |
| `web/weld/weld_view.js` | weld_view.js - the weld-inspection half of a twin page: what a weld LOOKS like once inspected and how the panels report it. | `web/twin/twin_kit.js`, `web/weld/weld_logic.js` | `web/room/room.js`, `web/weld/weld.js` | - |
| `weld_layout.py` | the demo weld bay, expanded from a small JSON file into every workpiece, every weld, and the QR catalogue that maps a code to a weld. | - | `room_layout.py`, `twin_qr_sheet.py`, `twin_server.py` | `tests/test_home.py`, `tests/test_room.py`, `tests/test_weld.py` |

### G-phone. iPhone app's status service (amr_status.py on :8091; the app itself is ios/)

```mermaid
flowchart LR
  subgraph phone_box["iPhone app's status service (amr_status.py on :8091; the app itself is ios/)"]
    n_amr_status_py["amr_status.py"]
  end
  n_motor_bridge_py(["motor_bridge.py<br/><i>drive</i>"]):::ext
  n_amr_status_py --> n_motor_bridge_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `amr_status.py` | what is online on the AMR, and start and stop for its software. | `motor_bridge.py` | - | `tests/test_amr_status.py` |

### G-recon. Room reconstruction, drift watch and the DGX room service

```mermaid
flowchart LR
  subgraph recon_box["Room reconstruction, drift watch and the DGX room service"]
    n_capture_study_analyse_capture_py["capture_study/analyse_capture.py"]
    n_capture_study_blur_estimate_py["capture_study/blur_estimate.py"]
    n_capture_study_compare_runs_py["capture_study/compare_runs.py"]
    n_capture_study_coverage_detail_py["capture_study/coverage_detail.py"]
    n_capture_study_dgx_ref_colmap_io_py["capture_study/dgx_ref/colmap_io.py"]
    n_capture_study_dgx_ref_flythrough_py["capture_study/dgx_ref/flythrough.py"]
    n_capture_study_dgx_ref_make_synth_colmap_py["capture_study/dgx_ref/make_synth_colmap.py"]
    n_capture_study_dgx_ref_train_colmap_py["capture_study/dgx_ref/train_colmap.py"]
    n_capture_study_diag_pose_py["capture_study/diag_pose.py"]
    n_capture_study_diag_residual_py["capture_study/diag_residual.py"]
    n_capture_study_eval_lead_py["capture_study/eval_lead.py"]
    n_capture_study_make_lead_py["capture_study/make_lead.py"]
    n_capture_study_refine_all_py["capture_study/refine_all.py"]
    n_capture_study_render_compare_py["capture_study/render_compare.py"]
    n_capture_study_train_pose_py["capture_study/train_pose.py"]
    n_capture_study_undistort_py["capture_study/undistort.py"]
    n_drift_check_py["drift_check.py"]
    n_driftwatch___init___py["driftwatch/__init__.py"]
    n_driftwatch_detector_py["driftwatch/detector.py"]
    n_driftwatch_replay_py["driftwatch/replay.py"]
    n_driftwatch_thresholds_py["driftwatch/thresholds.py"]
    n_driftwatch_vo_py["driftwatch/vo.py"]
    n_roomstore___main___py["roomstore/__main__.py"]
    n_roomstore_benchvideo_py["roomstore/benchvideo.py"]
    n_roomstore_plyio_py["roomstore/plyio.py"]
    n_roomstore_posemath_py["roomstore/posemath.py"]
    n_roomstore_renderer_py["roomstore/renderer.py"]
    n_roomstore_server_py["roomstore/server.py"]
    n_roomstore_splatdeps_py["roomstore/splatdeps.py"]
    n_roomstore_store_py["roomstore/store.py"]
    n_session_to_colmap_py["session_to_colmap.py"]
    n_session_to_mesh_py["session_to_mesh.py"]
    n_splat_viewpath_py["splat_viewpath.py"]
    n_tsdf_volume_py["tsdf_volume.py"]
  end
  n_camera_client_py(["camera_client.py<br/><i>camera</i>"]):::ext
  n_camera_link_py(["camera_link.py<br/><i>camera</i>"]):::ext
  n_cloud_map_py(["cloud_map.py<br/><i>drive</i>"]):::ext
  n_colour_fusion_py(["colour_fusion.py<br/><i>camera</i>"]):::ext
  n_sensor_geom_py(["sensor_geom.py<br/><i>drive</i>"]):::ext
  n_capture_study_analyse_capture_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_blur_estimate_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_compare_runs_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_coverage_detail_py --> n_capture_study_analyse_capture_py
  n_capture_study_dgx_ref_flythrough_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_dgx_ref_flythrough_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_dgx_ref_make_synth_colmap_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_dgx_ref_train_colmap_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_diag_pose_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_diag_residual_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_diag_residual_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_eval_lead_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_eval_lead_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_make_lead_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_refine_all_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_render_compare_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_train_pose_py --> n_capture_study_dgx_ref_colmap_io_py
  n_capture_study_train_pose_py --> n_capture_study_dgx_ref_train_colmap_py
  n_capture_study_undistort_py --> n_capture_study_dgx_ref_colmap_io_py
  n_drift_check_py --> n_driftwatch_detector_py
  n_drift_check_py --> n_driftwatch_replay_py
  n_drift_check_py --> n_driftwatch_thresholds_py
  n_driftwatch___init___py --> n_driftwatch_detector_py
  n_driftwatch___init___py --> n_driftwatch_thresholds_py
  n_driftwatch___init___py --> n_driftwatch_vo_py
  n_driftwatch_detector_py --> n_driftwatch_thresholds_py
  n_driftwatch_detector_py --> n_driftwatch_vo_py
  n_driftwatch_replay_py --> n_colour_fusion_py
  n_driftwatch_replay_py --> n_driftwatch_detector_py
  n_driftwatch_replay_py --> n_driftwatch_thresholds_py
  n_driftwatch_replay_py --> n_driftwatch_vo_py
  n_roomstore___main___py --> n_roomstore_benchvideo_py
  n_roomstore___main___py --> n_roomstore_posemath_py
  n_roomstore___main___py --> n_roomstore_renderer_py
  n_roomstore___main___py --> n_roomstore_server_py
  n_roomstore___main___py --> n_roomstore_store_py
  n_roomstore_benchvideo_py --> n_roomstore_posemath_py
  n_roomstore_benchvideo_py --> n_roomstore_renderer_py
  n_roomstore_benchvideo_py --> n_roomstore_store_py
  n_roomstore_renderer_py --> n_roomstore_plyio_py
  n_roomstore_renderer_py --> n_roomstore_posemath_py
  n_roomstore_renderer_py --> n_roomstore_splatdeps_py
  n_roomstore_renderer_py --> n_roomstore_store_py
  n_roomstore_server_py --> n_roomstore_posemath_py
  n_roomstore_server_py --> n_roomstore_renderer_py
  n_roomstore_server_py --> n_roomstore_store_py
  n_roomstore_splatdeps_py --> n_capture_study_dgx_ref_colmap_io_py
  n_roomstore_splatdeps_py --> n_capture_study_dgx_ref_train_colmap_py
  n_roomstore_store_py --> n_roomstore_plyio_py
  n_roomstore_store_py --> n_roomstore_posemath_py
  n_roomstore_store_py --> n_roomstore_splatdeps_py
  n_session_to_colmap_py --> n_camera_client_py
  n_session_to_colmap_py --> n_camera_link_py
  n_session_to_colmap_py --> n_cloud_map_py
  n_session_to_colmap_py --> n_colour_fusion_py
  n_session_to_colmap_py --> n_sensor_geom_py
  n_session_to_mesh_py --> n_camera_link_py
  n_session_to_mesh_py --> n_colour_fusion_py
  n_session_to_mesh_py --> n_sensor_geom_py
  n_session_to_mesh_py --> n_tsdf_volume_py
  n_splat_viewpath_py --> n_session_to_colmap_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `capture_study/analyse_capture.py` | Measure what the room1/room2 capture actually saw. | `capture_study/dgx_ref/colmap_io.py` | `capture_study/coverage_detail.py` | - |
| `capture_study/blur_estimate.py` | How soft is the reconstruction, in pixels and in millimetres of scene? | `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/clipscan.py` | - | - | - | - |
| `capture_study/compare_runs.py` | Per-test-view comparison between two checkpoints, split by TEST-VIEW quality. | `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/coverage_detail.py` | How much of the room was seen, and from how many genuinely different angles. | `capture_study/analyse_capture.py` | - | - |
| `capture_study/dgx_ref/colmap_io.py` | Minimal, dependency-free COLMAP sparse-model reader and writer. | - | `capture_study/analyse_capture.py`, `capture_study/dgx_ref/flythrough.py`, `capture_study/dgx_ref/make_synth_colmap.py`, `capture_study/dgx_ref/train_colmap.py`, `capture_study/diag_residual.py`, `capture_study/eval_lead.py`, `capture_study/make_lead.py`, `capture_study/train_pose.py`, `capture_study/undistort.py`, `roomstore/splatdeps.py` | - |
| `capture_study/dgx_ref/flythrough.py` | Render a fly-through of a trained splat along its own capture path. | `capture_study/dgx_ref/colmap_io.py`, `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/dgx_ref/make_synth_colmap.py` | Generate a small synthetic COLMAP dataset: the inside of a textured room. | `capture_study/dgx_ref/colmap_io.py` | - | - |
| `capture_study/dgx_ref/train_colmap.py` | Self-contained 3D Gaussian Splatting trainer on top of gsplat. | `capture_study/dgx_ref/colmap_io.py` | `capture_study/blur_estimate.py`, `capture_study/compare_runs.py`, `capture_study/dgx_ref/flythrough.py`, `capture_study/diag_pose.py`, `capture_study/diag_residual.py`, `capture_study/eval_lead.py`, `capture_study/refine_all.py`, `capture_study/render_compare.py`, `capture_study/train_pose.py`, `roomstore/splatdeps.py` | - |
| `capture_study/diag_pose.py` | How much of the residual is POSE error? | `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/diag_residual.py` | Attribute a trained 3DGS model's residual to its causes. | `capture_study/dgx_ref/colmap_io.py`, `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/eval_lead.py` | Evaluate a FROZEN trained model against time-shifted poses. | `capture_study/dgx_ref/colmap_io.py`, `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/make_lead.py` | Rebuild a COLMAP model with the camera poses advanced in TIME by `lead`. | `capture_study/dgx_ref/colmap_io.py` | - | - |
| `capture_study/protocol_budget.py` | The capture protocol's numbers, derived rather than asserted. | - | - | - |
| `capture_study/psnr_curves.py` | - | - | - | - |
| `capture_study/refine_all.py` | Refine every Nth camera pose against a FROZEN trained model, and record the correction VECTOR (not just its norm), so the error can be split into: | `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/render_compare.py` | Render the same held-out view from several checkpoints, side by side with the ground truth, so the difference can be looked at rather than only ... | `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/results.py` | Collect every run into one table. | - | - | - |
| `capture_study/train_pose.py` | train_colmap.py plus three interventions, so each can be measured alone. | `capture_study/dgx_ref/colmap_io.py`, `capture_study/dgx_ref/train_colmap.py` | - | - |
| `capture_study/undistort.py` | Rewrite a scene's images and intrinsics as a true PINHOLE camera. | `capture_study/dgx_ref/colmap_io.py` | - | - |
| `drift_check.py` | cross-check FAST-LIO's odometry against the D455, offline. | `driftwatch/detector.py`, `driftwatch/replay.py`, `driftwatch/thresholds.py` | - | `driftwatch/test_driftwatch.py` |
| `driftwatch/__init__.py` | driftwatch - cross-check FAST-LIO's odometry against the D455. | `driftwatch/detector.py`, `driftwatch/thresholds.py`, `driftwatch/vo.py` | - | - |
| `driftwatch/detector.py` | The windowed comparison, and the verdict. | `driftwatch/thresholds.py`, `driftwatch/vo.py` | `drift_check.py`, `driftwatch/__init__.py`, `driftwatch/replay.py` | `driftwatch/test_driftwatch.py` |
| `driftwatch/replay.py` | Run the detector offline over a recorded camera session. | `colour_fusion.py`, `driftwatch/detector.py`, `driftwatch/thresholds.py`, `driftwatch/vo.py` | `drift_check.py` | `driftwatch/test_driftwatch.py` |
| `driftwatch/thresholds.py` | The constants, each with the distribution it came from beside it. | - | `drift_check.py`, `driftwatch/__init__.py`, `driftwatch/detector.py`, `driftwatch/replay.py` | `driftwatch/test_driftwatch.py` |
| `driftwatch/vo.py` | RGB-D visual odometry for ONE pair of frames. | - | `driftwatch/__init__.py`, `driftwatch/detector.py`, `driftwatch/replay.py` | `driftwatch/test_driftwatch.py` |
| `roomstore/__init__.py` | roomstore: a library of reconstructed rooms, and a service that renders them. | - | - | - |
| `roomstore/__main__.py` | roomstore command line: add, list, rename, rm, thumb, serve, selftest, bench. | `roomstore/benchvideo.py`, `roomstore/posemath.py`, `roomstore/renderer.py`, `roomstore/server.py`, `roomstore/store.py` | - | - |
| `roomstore/benchvideo.py` | Would an encoded video stream beat one JPEG per frame? | `roomstore/posemath.py`, `roomstore/renderer.py`, `roomstore/store.py` | `roomstore/__main__.py` | - |
| `roomstore/plyio.py` | Read a 3DGS .ply: the header, the capture viewpath, and the gaussians. | - | `roomstore/renderer.py`, `roomstore/store.py` | `roomstore/tests/test_roomstore.py` |
| `roomstore/posemath.py` | Camera pose and intrinsics, in ONE definition. | - | `roomstore/__main__.py`, `roomstore/benchvideo.py`, `roomstore/renderer.py`, `roomstore/server.py`, `roomstore/store.py` | `roomstore/tests/test_roomstore.py` |
| `roomstore/renderer.py` | SERVER-SIDE rendering: the gaussians stay on the DGX, pixels go to the phone. | `roomstore/plyio.py`, `roomstore/posemath.py`, `roomstore/splatdeps.py`, `roomstore/store.py` | `roomstore/__main__.py`, `roomstore/benchvideo.py`, `roomstore/server.py` | `roomstore/tests/test_roomstore.py` |
| `roomstore/run_roomstore.sh` | Start the room render service on the DGX. | - | - | - |
| `roomstore/server.py` | The HTTP service. | `roomstore/posemath.py`, `roomstore/renderer.py`, `roomstore/store.py` | `roomstore/__main__.py` | `roomstore/tests/test_roomstore.py` |
| `roomstore/splatdeps.py` | Locate and import the existing splat code, in ONE place. | `capture_study/dgx_ref/colmap_io.py`, `capture_study/dgx_ref/train_colmap.py` | `roomstore/renderer.py`, `roomstore/store.py` | `roomstore/tests/test_roomstore.py` |
| `roomstore/static/index.html` | page: Room library | - | - | - |
| `roomstore/store.py` | The ROOM LIBRARY: a directory per room, a JSON manifest inside each one. | `roomstore/plyio.py`, `roomstore/posemath.py`, `roomstore/splatdeps.py` | `roomstore/__main__.py`, `roomstore/benchvideo.py`, `roomstore/renderer.py`, `roomstore/server.py` | `roomstore/tests/test_roomstore.py` |
| `session_to_colmap.py` | a recorded camera session becomes a COLMAP model, so a 3D Gaussian Splatting trainer can read it. | `camera_client.py`, `camera_link.py`, `cloud_map.py`, `colour_fusion.py`, `sensor_geom.py` | `splat_viewpath.py` | `tests/test_session_to_colmap.py`, `verify_fixlists.py` |
| `session_to_mesh.py` | a recorded camera session in, a textured mesh out. | `camera_link.py`, `colour_fusion.py`, `sensor_geom.py`, `tsdf_volume.py` | - | `tests/test_session_to_mesh.py` |
| `splat_viewpath.py` | Write the CAPTURE VIEWPOINTS into a trained .ply, as header comments. | `session_to_colmap.py` | - | - |
| `tsdf_volume.py` | a sparse truncated-signed-distance volume, an isosurface extractor, and the two mesh files a browser and a measuring tape both want. | - | `session_to_mesh.py` | `tests/test_session_to_mesh.py` |

### G-weld_ai. Weld defect detector (YOLOE)

No links inside this group; each file runs on its own. See the table below.

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/detect_defects.py` | Find spatter, porosity and slag on weld photos with YOLOE. | - | - | - |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/make_classes.py` | Make your own class vectors from boxed examples: teach it your welds. | - | - | - |

### G-bench. Bench measurement and calibration scripts

```mermaid
flowchart LR
  subgraph bench_box["Bench measurement and calibration scripts"]
    n_calibrate_2motor_py["calibrate_2motor.py"]
    n_characterize_py["characterize.py"]
    n_characterize_sensing_py["characterize_sensing.py"]
    n_dump_near_field_py["dump_near_field.py"]
    n_measure_camera_capture_py["measure_camera_capture.py"]
    n_measure_camera_tilt_py["measure_camera_tilt.py"]
    n_measure_coast_3way_py["measure_coast_3way.py"]
    n_measure_dead_zone_py["measure_dead_zone.py"]
    n_measure_encoder_scale_py["measure_encoder_scale.py"]
    n_measure_fall_tau_py["measure_fall_tau.py"]
    n_measure_floor_py["measure_floor.py"]
    n_measure_floor_noise_py["measure_floor_noise.py"]
    n_measure_gimbal_py["measure_gimbal.py"]
    n_measure_glossy_py["measure_glossy.py"]
    n_measure_lidar_offset_py["measure_lidar_offset.py"]
    n_measure_range_accuracy_py["measure_range_accuracy.py"]
    n_measure_steering_response_py["measure_steering_response.py"]
    n_measure_tilt_py["measure_tilt.py"]
    n_measure_yaw_align_py["measure_yaw_align.py"]
    n_motor_drive_test_py["motor_drive_test.py"]
    n_motor_id_py["motor_id.py"]
    n_motor_probe_py["motor_probe.py"]
    n_motor_spin_test_py["motor_spin_test.py"]
    n_motor_symmetry_test_py["motor_symmetry_test.py"]
    n_net_sweep_py["net_sweep.py"]
    n_release_tracks_py["release_tracks.py"]
    n_rtt_probe_py["rtt_probe.py"]
    n_spot_check_py["spot_check.py"]
    n_verify_geometry_py["verify_geometry.py"]
  end
  n_cloud_map_py(["cloud_map.py<br/><i>drive</i>"]):::ext
  n_colour_fusion_py(["colour_fusion.py<br/><i>camera</i>"]):::ext
  n_floor_plane_py(["floor_plane.py<br/><i>drive</i>"]):::ext
  n_gimbal_py(["gimbal.py<br/><i>camera</i>"]):::ext
  n_gimbal_driver_py(["gimbal_driver.py<br/><i>camera</i>"]):::ext
  n_gimbal_link_py(["gimbal_link.py<br/><i>camera</i>"]):::ext
  n_motor_bridge_py(["motor_bridge.py<br/><i>drive</i>"]):::ext
  n_pi_camera_node_py(["pi_camera_node.py<br/><i>camera</i>"]):::ext
  n_ray_extractor_py(["ray_extractor.py<br/><i>drive</i>"]):::ext
  n_ray_extractor_v2_py(["ray_extractor_v2.py<br/><i>drive</i>"]):::ext
  n_sensor_fan_py(["sensor_fan.py<br/><i>drive</i>"]):::ext
  n_sensor_geom_py(["sensor_geom.py<br/><i>drive</i>"]):::ext
  n_sim_tank_spec_sim_py(["sim/tank_spec_sim.py<br/><i>sim</i>"]):::ext
  n_calibrate_2motor_py --> n_motor_bridge_py
  n_calibrate_2motor_py --> n_motor_id_py
  n_characterize_py --> n_motor_bridge_py
  n_characterize_py --> n_sensor_geom_py
  n_characterize_py --> n_sim_tank_spec_sim_py
  n_characterize_sensing_py --> n_motor_bridge_py
  n_characterize_sensing_py --> n_ray_extractor_py
  n_characterize_sensing_py --> n_sensor_geom_py
  n_dump_near_field_py --> n_floor_plane_py
  n_dump_near_field_py --> n_measure_range_accuracy_py
  n_dump_near_field_py --> n_sensor_geom_py
  n_measure_camera_capture_py --> n_pi_camera_node_py
  n_measure_camera_tilt_py --> n_pi_camera_node_py
  n_measure_coast_3way_py --> n_motor_bridge_py
  n_measure_coast_3way_py --> n_sensor_geom_py
  n_measure_dead_zone_py --> n_ray_extractor_py
  n_measure_dead_zone_py --> n_sensor_fan_py
  n_measure_dead_zone_py --> n_sensor_geom_py
  n_measure_encoder_scale_py --> n_motor_bridge_py
  n_measure_fall_tau_py --> n_motor_bridge_py
  n_measure_floor_py --> n_sensor_geom_py
  n_measure_floor_noise_py --> n_floor_plane_py
  n_measure_floor_noise_py --> n_sensor_geom_py
  n_measure_gimbal_py --> n_cloud_map_py
  n_measure_gimbal_py --> n_colour_fusion_py
  n_measure_gimbal_py --> n_gimbal_py
  n_measure_gimbal_py --> n_gimbal_driver_py
  n_measure_glossy_py --> n_floor_plane_py
  n_measure_glossy_py --> n_ray_extractor_v2_py
  n_measure_glossy_py --> n_sensor_geom_py
  n_measure_lidar_offset_py --> n_motor_bridge_py
  n_measure_lidar_offset_py --> n_sensor_geom_py
  n_measure_range_accuracy_py --> n_sensor_geom_py
  n_measure_steering_response_py --> n_motor_bridge_py
  n_measure_steering_response_py --> n_sim_tank_spec_sim_py
  n_measure_tilt_py --> n_sensor_geom_py
  n_measure_yaw_align_py --> n_motor_bridge_py
  n_measure_yaw_align_py --> n_sensor_geom_py
  n_motor_drive_test_py --> n_motor_bridge_py
  n_motor_id_py --> n_motor_bridge_py
  n_motor_probe_py --> n_motor_bridge_py
  n_motor_spin_test_py --> n_motor_bridge_py
  n_motor_spin_test_py --> n_motor_id_py
  n_motor_symmetry_test_py --> n_motor_bridge_py
  n_net_sweep_py --> n_gimbal_py
  n_net_sweep_py --> n_gimbal_link_py
  n_release_tracks_py --> n_motor_bridge_py
  n_rtt_probe_py --> n_gimbal_link_py
  n_spot_check_py --> n_sensor_fan_py
  n_spot_check_py --> n_sim_tank_spec_sim_py
  n_verify_geometry_py --> n_motor_bridge_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `calibrate_2motor.py` | full calibration for the 2-motor tracked chassis. | `motor_bridge.py`, `motor_id.py` | - | - |
| `characterize.py` | measure every dynamic property the simulator needs. | `motor_bridge.py`, `sensor_geom.py`, `sim/tank_spec_sim.py` | - | - |
| `characterize_sensing.py` | measure what the policy actually sees. | `motor_bridge.py`, `ray_extractor.py`, `sensor_geom.py` | - | - |
| `dump_near_field.py` | show what the LiDAR actually returns close in. | `floor_plane.py`, `measure_range_accuracy.py`, `sensor_geom.py` | - | - |
| `i2c_continuity.py` | Continuity tester for the I2C harness, using no instruments. | - | - | - |
| `measure_camera_capture.py` | what the D455 can actually do, for the DGX. | `pi_camera_node.py` | - | - |
| `measure_camera_tilt.py` | Measure the D455's tilt from its OWN depth, by fitting the floor plane. | `pi_camera_node.py` | - | - |
| `measure_coast_3way.py` | does the tank really skid when it stops? | `motor_bridge.py`, `sensor_geom.py` | - | - |
| `measure_dead_zone.py` | how close can the tank see, and does it depend on the object's HEIGHT? | `ray_extractor.py`, `sensor_fan.py`, `sensor_geom.py` | - | - |
| `measure_encoder_scale.py` | how many real metres is an encoder metre? | `motor_bridge.py` | - | - |
| `measure_fall_tau.py` | how the tank slows down, ON THE FLOOR. | `motor_bridge.py` | - | - |
| `measure_floor.py` | find the floor's z in the FAST-LIO odom frame. | `sensor_geom.py` | - | - |
| `measure_floor_noise.py` | how flat does the floor actually read? | `floor_plane.py`, `sensor_geom.py` | - | - |
| `measure_gimbal.py` | REALSENSE_PLAN 14 step 1, the gimbal bench gate. | `cloud_map.py`, `colour_fusion.py`, `gimbal.py`, `gimbal_driver.py` | - | `tests/test_gimbal_driver.py`, `verify_fixlists.py` |
| `measure_glossy.py` | what does a glossy surface actually do to this L2? | `floor_plane.py`, `ray_extractor_v2.py`, `sensor_geom.py` | - | - |
| `measure_lidar_offset.py` | where is the LiDAR relative to the tank's centre? | `motor_bridge.py`, `sensor_geom.py` | - | - |
| `measure_near_field.py` | how close can the D455 actually see, on the tank. | - | - | - |
| `measure_range_accuracy.py` | the one LiDAR property that was never measured. | `sensor_geom.py` | `dump_near_field.py` | - |
| `measure_steering_response.py` | does the tank turn what it is told to? | `motor_bridge.py`, `sim/tank_spec_sim.py` | - | - |
| `measure_tilt.py` | how far is the LiDAR's frame from level? | `sensor_geom.py` | `run_tank.sh` | - |
| `measure_yaw_align.py` | is the LiDAR rotated relative to the tank? | `motor_bridge.py`, `sensor_geom.py` | - | - |
| `mid360_capture.py` | read the Livox Mid-360 straight off the wire, no driver. | - | `tools/mid360/delay_test.py`, `tools/mid360/obstacle_check.py`, `tools/mid360/xc_beams.py`, `tools/mid360/xc_compare_caps.py`, `tools/mid360/xc_make_view_table.py`, `tools/mid360/xc_reach.py` | `tests/test_obstacle_check.py` |
| `motor_drive_test.py` | is the board driving the motor outputs at all? | `motor_bridge.py` | - | - |
| `motor_id.py` | clean wiring identification for a 2-motor tracked chassis. | `motor_bridge.py` | `calibrate_2motor.py`, `motor_spin_test.py` | - |
| `motor_probe.py` | encoder-based channel discovery for the Hiwonder 0x34 board. | `motor_bridge.py` | - | - |
| `motor_spin_test.py` | replacement for calibration steps 2 to 4, 2-motor tank. | `motor_bridge.py`, `motor_id.py` | - | - |
| `motor_symmetry_test.py` | do the two tracks do what they are told? | `motor_bridge.py` | - | - |
| `net_sweep.py` | drive the REAL sweep from the Jetson, over the network. | `gimbal.py`, `gimbal_link.py` | - | - |
| `pinprobe.py` | Locate 40-pin header pins empirically, with no instruments. | - | - | - |
| `release_tracks.py` | Release the motors so the tank can be PUSHED BY HAND, and hold them released. | `motor_bridge.py` | - | - |
| `rtt_probe.py` | measure the gimbal link's round trip, properly. | `gimbal_link.py` | - | - |
| `spot_check.py` | is this patch of floor clear enough for a bench test? | `sensor_fan.py`, `sim/tank_spec_sim.py` | - | - |
| `verify_geometry.py` | settle counts_per_rev and the effective wheel radius. | `motor_bridge.py` | - | - |
| `wiretest.py` | Prove a jumper wire conducts, using the Jetson's own UART as a loopback. | - | - | - |

### G-analysis. Drive-log and training-run analysis

```mermaid
flowchart LR
  subgraph analysis_box["Drive-log and training-run analysis"]
    n_analyse_drive_py["analyse_drive.py"]
  end
  n_gimbal_py(["gimbal.py<br/><i>camera</i>"]):::ext
  n_ray_extractor_py(["ray_extractor.py<br/><i>drive</i>"]):::ext
  n_sensor_fan_py(["sensor_fan.py<br/><i>drive</i>"]):::ext
  n_sim_tank_spec_sim_py(["sim/tank_spec_sim.py<br/><i>sim</i>"]):::ext
  n_analyse_drive_py --> n_gimbal_py
  n_analyse_drive_py --> n_ray_extractor_py
  n_analyse_drive_py --> n_sensor_fan_py
  n_analyse_drive_py --> n_sim_tank_spec_sim_py
  classDef ext fill:#eee,stroke:#999,color:#333
```

| file | what it does | uses | used by | tested by |
|---|---|---|---|---|
| `analyse_drive.py` | read a drive log and say WHY the tank steered badly. | `gimbal.py`, `ray_extractor.py`, `sensor_fan.py`, `sim/tank_spec_sim.py` | - | - |
| `cloud_health.py` | is the point cloud resetting, and is the estimator drifting? | - | - | - |
| `read_events.py` | read a training run's tensorboard event file, no tensorboard. | - | `Tank_Train.ipynb`, `tools/mid360/grade_phase2_check.py` | - |

### G-tests. Tests and cross-checks

`run_all_tests.py` runs the suites under `tests/`; the root `test_*.py`, `sim/tests/` and `verify_fixlists.py` are run directly (see CLAUDE.md).

| file | what it checks | exercises |
|---|---|---|
| `driftwatch/test_driftwatch.py` | driftwatch tests. | `drift_check.py`, `driftwatch/detector.py`, `driftwatch/replay.py`, `driftwatch/thresholds.py`, `driftwatch/vo.py` |
| `roomstore/tests/__init__.py` | - | - |
| `roomstore/tests/test_roomstore.py` | Everything in roomstore that can be checked without a GPU. | `roomstore/plyio.py`, `roomstore/posemath.py`, `roomstore/renderer.py`, `roomstore/server.py`, `roomstore/splatdeps.py`, `roomstore/store.py` |
| `run_all_tests.py` | Run every verification suite and report a single verdict. | - |
| `sim/tests/test_camera_sim.py` | Verification for sim/camera_sim.py. | `sensor_fan.py`, `sim/camera_sim.py`, `sim/sim_grid.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py` |
| `sim/tests/test_dynamics.py` | Verification for sim/tank_dynamics.py. | `cmd_lead.py`, `sim/tank_dynamics.py`, `sim/tank_spec_sim.py` |
| `sim/tests/test_footprint.py` | verify the rectangle footprint against brute force. | `sensor_fan.py`, `sim/footprint.py`, `sim/tank_spec_sim.py` |
| `sim/tests/test_sim_grid.py` | Verification for sim/sim_grid.py. | `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sim/sim_grid.py` |
| `sim/tests/test_tank_task.py` | the observation contract and the twelve reward terms. | `gimbal.py`, `sensor_fan.py`, `sim/gimbal_sim.py`, `sim/mid360_view.py`, `sim/sim_grid.py`, `sim/tank_dynamics.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py` |
| `sim/tests/test_world_gen.py` | the generated rooms must actually be rooms. | `sim/footprint.py`, `sim/tank_spec_sim.py`, `sim/world_gen.py`, `wavefront.py` |
| `test_floor_plane.py` | the floor tracker, including the cluttered-floor case. | `floor_plane.py` |
| `test_map_hygiene.py` | the map must not lie, in either direction. | `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `world_map.py` |
| `test_retrain_fixes.py` | pins every change made on 2026-08-17. | `ray_extractor.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sim/sim_grid.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/tests/test_tank_task.py`, `sim/world_gen.py`, `tank_runtime_v3.py` |
| `test_runtime_v2.py` | the deployed v2 stack against the sim it trained in. | `ray_extractor_v2.py`, `sim/sim_grid.py`, `sim/tank_dynamics.py`, `sim/tank_spec_sim.py`, `tank_runtime_v2.py` |
| `test_runtime_v3.py` | the deployed v3 runtime must agree with the sim. | `sensor_fan.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `tank_runtime_v3.py` |
| `tests/test_amr_status.py` | What the app's home screen is told, and that it is true. | `amr_status.py`, `gimbal_link.py`, `safety.py`, `tank_api.py`, `webserver.py` |
| `tests/test_arrival.py` | Arrival at the END OF THE ROUTE when the planner has had to move the goal. | `control_node_v3.py`, `ray_extractor_v2.py`, `tank_api.py`, `world_map.py` |
| `tests/test_bag_record.py` | tools/mid360/bag_record.sh, and run_tank.sh's use of it. | - |
| `tests/test_box_dataset_merge.py` | the Colab notebook's dataset merge, on a synthetic Roboflow-shaped tree. | - |
| `tests/test_box_goal.py` | tests/test_box_goal.py - a detection in pixels becomes a box in the room. | `box_detector.py`, `box_goal.py`, `box_inspect.py`, `colour_fusion.py`, `world_map.py` |
| `tests/test_box_inspect.py` | tests/test_box_inspect.py - the face predicate and the tour. | `box_inspect.py`, `cloud_map.py`, `sensor_fan.py`, `sim/tank_spec_sim.py`, `tank_api.py`, `world_map.py`, `world_planner.py` |
| `tests/test_box_mission.py` | tests/test_box_mission.py - the mission loop, and the loop CLOSING. | `box_detector.py`, `box_goal.py`, `box_inspect.py`, `box_mission.py`, `colour_fusion.py`, `tank_api.py`, `tests/test_box_goal.py`, `world_map.py` |
| `tests/test_box_range_study.py` | tests/test_box_range_study.py - the offline range study, and its right to say NO VERDICT. | `box_detector.py`, `box_goal.py`, `box_inspect.py`, `box_range_study.py`, `camera_link.py` |
| `tests/test_camera_capture.py` | the D455 capture settings, without a D455. | `camera_client.py`, `pi_camera_node.py` |
| `tests/test_camera_channel.py` | The CAMERA low channel must not report the FLOOR. | `camera_channel.py`, `colour_fusion.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `self_mask.py`, `sensor_fan.py` |
| `tests/test_camera_parity.py` | PARITY: the SIMULATOR's camera channel and the ROBOT's, on one scene. | `camera_channel.py`, `colour_fusion.py`, `sensor_fan.py`, `sim/camera_sim.py`, `sim/sim_grid.py`, `tests/test_camera_channel.py` |
| `tests/test_camera_planner.py` | Camera evidence into the PLANNER's map: a PHANTOM gap opens and a REAL wall does not. | `camera_channel.py`, `camera_planner.py`, `colour_fusion.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `safety.py`, `self_mask.py`, `sim/tank_spec_sim.py`, `tests/test_camera_channel.py`, `wavefront.py`, `world_map.py`, `world_planner.py` |
| `tests/test_cloud_map.py` | the LiDAR cloud layer: the map, the wire, and the guarantee that none of it can reach the policy. | `cloud_map.py`, `control_node_v3.py`, `floor_plane.py`, `ray_extractor_v2.py`, `sensor_fan.py`, `sim_server.py`, `webserver.py` |
| `tests/test_colour_fusion.py` | The colour point cloud: the frame chain, the occlusion test, and the wire. | `camera_client.py`, `camera_link.py`, `camera_session.py`, `cloud_map.py`, `colour_fusion.py`, `control_node_v2.py`, `pi_camera_node.py`, `sensor_geom.py` |
| `tests/test_course.py` | tools/mid360/course.py and session_report.py, against a fake console. | `tools/mid360/course.py`, `tools/mid360/session_report.py` |
| `tests/test_delay_test.py` | tools/mid360/delay_test.py moves the AMR and is run by hand, so its stops are what matter. | `cmd_lead.py`, `control_node_v3.py`, `safety.py`, `sim/tank_spec_sim.py`, `tools/mid360/delay_test.py` |
| `tests/test_face_enroll.py` | tests/test_face_enroll.py - the phone-style enrolment, without a camera. | `face_enroll.py` |
| `tests/test_face_id.py` | tests/test_face_id.py - who counts, and what a signal is allowed to do. | `face_enroll.py`, `face_id.py`, `gesture_detector.py`, `gesture_mission.py`, `gesture_vocab.py`, `vision_node.py` |
| `tests/test_flowchart.py` | FLOWCHART.md stays true to the code, and the check that says so can fail. | `tools/flowchart.py` |
| `tests/test_frontend.py` | the browser half, checked from python. | `cloud_map.py`, `ray_extractor_v2.py`, `tank_api.py`, `webserver.py`, `world_map.py` |
| `tests/test_gesture_mission.py` | tests/test_gesture_mission.py - the three behaviours, and what stops them. | `box_inspect.py`, `box_mission.py`, `gesture_mission.py`, `gesture_vocab.py`, `gimbal.py`, `point_to_go.py`, `tank_api.py`, `tests/test_gesture_vocab.py` |
| `tests/test_gesture_vocab.py` | tests/test_gesture_vocab.py - the vocabulary, and everything it REFUSES. | `box_detector.py`, `gesture_detector.py`, `gesture_vocab.py` |
| `tests/test_gimbal.py` | The gimbal: one definition, two regimes, and a servo that cannot teleport. | `box_inspect.py`, `colour_fusion.py`, `gimbal.py` |
| `tests/test_gimbal_driver.py` | gimbal_driver and measure_gimbal, against a SIMULATED Waveshare board. | `gimbal.py`, `gimbal_driver.py`, `measure_gimbal.py` |
| `tests/test_gimbal_link.py` | gimbal_link and gimbal_server: the gimbal on ANOTHER MACHINE. | `control_node_v3.py`, `gimbal_driver.py`, `gimbal_link.py`, `gimbal_server.py`, `tests/test_gimbal_driver.py` |
| `tests/test_gimbal_node.py` | The gimbal wired into control_node_v3: ITS OWN THREAD, and the angle matched to the SHUTTER. | `camera_link.py`, `control_node_v3.py`, `gimbal.py`, `gimbal_driver.py`, `tests/test_gimbal_driver.py` |
| `tests/test_gimbal_point.py` | gimbal_point.py: the bench tool that puts the camera at a KNOWN angle. | `gimbal.py`, `gimbal_link.py`, `gimbal_point.py` |
| `tests/test_home.py` | the DOORS: the welcome page twin_server.py serves at /, and what it relays so the page can show the AMR without a cross-origin request. | `room_layout.py`, `sensor_fan.py`, `twin_layout.py`, `twin_server.py`, `weld_layout.py` |
| `tests/test_low_channel.py` | The LOW channel must not report the FLOOR. | `floor_plane.py`, `ray_extractor_v2.py`, `sensor_fan.py` |
| `tests/test_mid360_fade.py` | Near cells the Mid-360 painted from something that LEFT must be forgotten. | `ray_extractor_v2.py`, `sensor_fan.py`, `sim/mid360_view.py`, `world_map.py`, `world_planner.py` |
| `tests/test_motor_bridge.py` | motor_bridge verification against a simulated Hiwonder board. | `motor_bridge.py` |
| `tests/test_motor_gaps.py` | tools/mid360/motor_gaps.py moves the AMR and is run by hand, so its stops matter as much as its sums. | `sim/tank_dynamics.py`, `tools/mid360/motor_gaps.py` |
| `tests/test_no_lidar.py` | The AMR runs and drives by hand with NO LiDAR, and only by hand. | `control_node_v3.py`, `safety.py`, `twin_server.py`, `wheel_odom.py` |
| `tests/test_notebook.py` | the training notebook is valid JSON AND valid Python. | - |
| `tests/test_obstacle_check.py` | tools/mid360/obstacle_check.py against SYNTHETIC captures with known answers. | `mid360_capture.py`, `ray_extractor.py`, `sensor_geom.py`, `sim/mid360_view.py`, `sim/sim_grid.py`, `tools/mid360/obstacle_check.py` |
| `tests/test_person_lock.py` | tests/test_person_lock.py - the LOCK sign, the lock, and the camera that follows. | `face_id.py`, `gesture_detector.py`, `gesture_vocab.py`, `gimbal_tracker.py`, `person_lock.py`, `tests/test_gesture_vocab.py`, `vision_node.py` |
| `tests/test_plan_cache.py` | The geodesic field is cached; the descent is not. | `control_node_v3.py`, `ray_extractor_v2.py`, `sim/tank_spec_sim.py`, `wavefront.py`, `world_map.py`, `world_planner.py` |
| `tests/test_point_to_go.py` | tests/test_point_to_go.py - a pointed ray becomes a place, or a REFUSAL. | `box_goal.py`, `colour_fusion.py`, `gesture_detector.py`, `gesture_vocab.py`, `point_to_go.py`, `tank_api.py`, `world_map.py` |
| `tests/test_pose_slip.py` | pose_slip: does the wheel check catch the 2026-11-09 runaway, and stay quiet on honest driving? | `control_node_v3.py`, `pose_slip.py`, `tank_api.py` |
| `tests/test_room.py` | The room twin: four taped zones of weld coupons, inspected under EXACTLY the weld bay's contract. | `room_layout.py`, `twin_layout.py`, `twin_server.py`, `weld_layout.py` |
| `tests/test_room_live.py` | The room twin's REAL AMR: where the robot is, drawn where it is. | `control_node_v2.py`, `control_node_v3.py`, `sensor_geom.py`, `tank_api.py`, `twin_server.py`, `webserver.py` |
| `tests/test_safety.py` | Unit tests for safety.py and step_logger.py. | `safety.py`, `step_logger.py` |
| `tests/test_self_mask.py` | The self mask: which pixels are the TANK, and which are the room. | `colour_fusion.py`, `self_mask.py` |
| `tests/test_session_to_colmap.py` | A recorded session becomes a COLMAP model: the pose chain, and the one convention that will silently invert. | `camera_link.py`, `camera_session.py`, `cloud_map.py`, `colour_fusion.py`, `sensor_geom.py`, `session_to_colmap.py` |
| `tests/test_session_to_mesh.py` | The textured mesh: the 6 DOF frame chain, the isosurface, and a room whose true dimensions are known. | `camera_link.py`, `camera_session.py`, `colour_fusion.py`, `control_node_v2.py`, `sensor_geom.py`, `session_to_mesh.py`, `tsdf_volume.py` |
| `tests/test_splat_viewer.py` | the gaussian splat viewer in web/splat.js. | - |
| `tests/test_stall_watch.py` | stall_watch: does it fire on the real wedge, and stay quiet on honest driving? | `stall_watch.py` |
| `tests/test_startup_scan.py` | Tests for startup_scan.PivotScan. | `startup_scan.py` |
| `tests/test_steering_response.py` | measure_steering_response.py - the pure logic, without a robot attached. | - |
| `tests/test_twin.py` | The warehouse digital twin: layout, server, QR reading, and the node hook. | `camera_client.py`, `control_node_v3.py`, `twin_layout.py`, `twin_qr.py`, `twin_server.py` |
| `tests/test_wavefront.py` | Verification for wavefront.py. | `wavefront.py` |
| `tests/test_waypoint_bearing.py` | the empty-room golden-scene sweep. | `sim/tank_task.py`, `wavefront.py` |
| `tests/test_web_console.py` | the frontend boundary, verified without a robot. | `control_node_v3.py`, `tank_api.py`, `webserver.py`, `world_map.py`, `world_planner.py` |
| `tests/test_weld.py` | The weld inspection twin: layout, what an inspection means, the shared server, and the page's logic. | `twin_layout.py`, `twin_server.py`, `weld_layout.py` |
| `verify_fixlists.py` | is the training code actually up to date? | `box_detector.py`, `box_goal.py`, `box_inspect.py`, `box_mission.py`, `box_range_study.py`, `camera_channel.py`, `camera_client.py`, `camera_link.py`, `camera_planner.py`, `camera_session.py`, `cloud_map.py`, `colour_fusion.py`, `control_node_v3.py`, `expert_gate.py`, `floor_plane.py`, `gesture_detector.py`, `gesture_mission.py`, `gesture_vocab.py`, `gimbal.py`, `gimbal_driver.py`, `gimbal_link.py`, `gimbal_server.py`, `measure_gimbal.py`, `motor_bridge.py`, `pi_camera_node.py`, `play_v2_deadband.py`, `point_to_go.py`, `ray_extractor.py`, `ray_extractor_v2.py`, `safety.py`, `self_mask.py`, `sensor_fan.py`, `sensor_geom.py`, `session_to_colmap.py`, `sim/camera_sim.py`, `sim/footprint.py`, `sim/gimbal_sim.py`, `sim/mid360_view.py`, `sim/sim_grid.py`, `sim/tank_dynamics.py`, `sim/tank_spec_sim.py`, `sim/tank_task.py`, `sim/world_gen.py`, `sim_server.py`, `stall_watch.py`, `tank_api.py`, `tank_env_v2.py`, `tank_runtime_v3.py`, `tests/test_camera_channel.py`, `wavefront.py`, `webserver.py`, `world_map.py`, `world_planner.py` |

### G-data. Data files and the code that names them

Calibration results, demo layouts and settings. Whether each one is READ or WRITTEN is in the hand-written section above; this table only says who names it, so a file nobody names stands out.

| data file | named by |
|---|---|
| `ios/Megatron/Assets.xcassets/AppIcon.appiconset/Contents.json` | **nobody** |
| `ios/Megatron/Assets.xcassets/Contents.json` | **nobody** |
| `tank_camera_mount.json` | `colour_fusion.py`, `gimbal_point.py`, `measure_camera_tilt.py`, `self_mask.py`, `session_to_colmap.py`, `session_to_mesh.py`, `sim/camera_sim.py` |
| `tank_coast_3way.json` | `measure_coast_3way.py` |
| `tank_dead_zone.json` | `measure_dead_zone.py` |
| `tank_fall_tau.json` | `measure_fall_tau.py` |
| `tank_gimbal_calib.json` | `control_node_v3.py`, `gimbal.py`, `gimbal_driver.py`, `gimbal_point.py`, `gimbal_tracker.py`, `measure_gimbal.py`, `net_sweep.py`, `rtt_probe.py`, `sim/tank_spec_sim.py`, `tank_api.py` |
| `tank_hw_config.json` | `amr_status.py`, `calibrate_2motor.py`, `control_node_v2.py`, `control_node_v3.py`, `measure_encoder_scale.py`, `motor_bridge.py`, `motor_spin_test.py`, `run_tank.sh`, `tools/mid360/delay_test.py`, `tools/mid360/motor_gaps.py` |
| `tank_level_calib.json` | `dump_near_field.py`, `measure_dead_zone.py`, `measure_tilt.py`, `ray_extractor_v2.py`, `run_tank.sh`, `sensor_geom.py` |
| `tank_level_calib_mid360.json` | `measure_tilt.py`, `run_tank.sh`, `sensor_geom.py`, `tools/mid360/obstacle_check.py` |
| `tank_lidar_offset.json` | `dump_near_field.py`, `measure_lidar_offset.py`, `run_tank.sh`, `sensor_fan.py`, `sensor_geom.py`, `session_to_colmap.py`, `session_to_mesh.py`, `sim/tank_spec_sim.py` |
| `tank_lidar_offset_mid360.json` | `run_tank.sh`, `sensor_geom.py` |
| `tank_range_accuracy.json` | `measure_range_accuracy.py`, `sim/tank_spec_sim.py` |
| `tank_range_ramp.json` | `measure_range_accuracy.py` |
| `tank_sensing_spec.json` | `characterize_sensing.py` |
| `tank_spec.json` | `characterize.py`, `roomstore/store.py`, `sim/tank_spec_sim.py` |
| `tank_steering_response.json` | `measure_steering_response.py` |
| `tank_yaw_align.json` | `camera_client.py`, `camera_session.py`, `dump_near_field.py`, `measure_yaw_align.py`, `run_tank.sh`, `sensor_geom.py`, `session_to_colmap.py`, `session_to_mesh.py` |
| `tank_yaw_align_mid360.json` | `run_tank.sh`, `sensor_geom.py`, `tools/mid360/obstacle_check.py` |
| `tools/mid360/ros_config/MID360s_config.json` | `run_tank.sh`, `tools/mid360/livox_s_test.sh`, `tools/mid360/state.sh` |
| `tools/mid360/ros_config/mid360.yaml` | `run_tank.sh`, `tools/mid360/lag_diff.sh`, `tools/mid360/lag_replay.sh`, `tools/mid360/lag_replay2.sh`, `tools/mid360/lag_trials.sh`, `tools/mid360/lag_watch.sh`, `tools/mid360/mid360_drive.sh`, `tools/mid360/mid360_go.sh`, `tools/mid360/record_preflight.sh`, `tools/mid360/state.sh`, `tools/mid360/xc_allpts.sh`, `tools/mid360/xc_replay_dense.sh` |
| `web/room/demo_room.json` | `room_layout.py`, `twin_server.py`, `web/room/room.js` |
| `web/twin/demo_warehouse.json` | `twin_layout.py`, `twin_server.py`, `web/twin/twin.js` |
| `web/weld/demo_weld.json` | `twin_server.py`, `web/weld/weld.js`, `weld_layout.py` |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/examples/my_examples_template.json` | **nobody** |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/examples/output/booth_plate_2_defects.json` | **nobody** |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/examples/output/booth_plate_3_defects.json` | **nobody** |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/examples/output/booth_spatter_porosity_defects.json` | **nobody** |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/examples/output/phone_too_cold_plate_defects.json` | **nobody** |
| `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/model/settings.json` | `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/detect_defects.py`, `weld_defects_yoloe/weld_defects_yoloe_2026-10-06/make_classes.py` |

<!-- END GENERATED -->
