"""Run every verification suite and report a single verdict.

On the dev machine (Windows, plain python with torch):
    python C:/Megatron/run_all_tests.py

On the Jetson, after copying the tree over:
    python3 ~/Megatron/run_all_tests.py

Nothing here needs Isaac Sim to be running, but test_runtime.py and
test_integration.py DO need C:/tank_rl on the same machine (they compare
against the simulator's own obstacle_math.py) and the checkpoints under
C:/IsaacLab/logs. They are skipped automatically when those are absent, which
is the normal situation on the Jetson.
"""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = [
    ("test_motor_bridge.py", "motor board register map and unit conversion", []),
    ("test_safety.py", "safety layer and step logger", []),
    ("test_notebook.py", "Tank_Train.ipynb parses, and its scripts exist", []),
    ("test_calibrate.py", "calibration procedure against a simulated board", []),
    ("test_ray_extractor.py", "occupancy grid vs the simulator's raycaster",
     ["C:/tank_rl/obstacle_math.py"]),
    ("test_runtime.py", "policy runtime vs the simulator, closed loop",
     ["C:/tank_rl/obstacle_math.py",
      "C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt"]),
    ("test_integration.py", "full stack driving a simulated robot",
     ["C:/tank_rl/obstacle_math.py",
      "C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt"]),
    ("test_wavefront.py", "planner: wavefront, descent, waypoints, frontiers", []),
    ("test_waypoint_bearing.py",
     "waypoint GENERATOR bearing accuracy, empty-room golden scene", []),
    ("test_startup_scan.py", "startup pivot scan state machine", []),
    ("test_web_console.py",
     "console boundary: arbiter, config, world map, planner, websocket", []),
    ("test_session_to_mesh.py",
     "textured mesh: 6 DOF frame chain, TSDF, known room", []),
    ("test_session_to_colmap.py",
     "session -> COLMAP: the 6 DOF pose chain and the world-to-camera flip", []),
    ("test_splat_viewer.py",
     "the gaussian splat viewer: PLY decode, covariance projection, sort", []),
    ("test_frontend.py",
     "the browser half: assets, JS syntax, map decoder vs python", []),
    ("test_steering_response.py",
     "bench script: encoder maths, and deadband vs gain vs slip", []),
    ("test_stall_watch.py",
     "stall detection and the bounded escape, replayed against real drives",
     []),
    ("test_plan_cache.py",
     "the geodesic field is cached, the descent is not - the planner is off "
     "the control thread", []),
    ("test_low_channel.py",
     "the LOW channel must not report the floor - an EMPTY room must give "
     "an EMPTY channel", []),
    ("test_cloud_map.py",
     "the LiDAR cloud layer: voxels, the append-only wire, and that none of "
     "it can reach the policy", []),
    ("test_self_mask.py",
     "the self mask: the tank telling its own body from the room, and the "
     "fifth fuse outcome", []),
    ("test_colour_fusion.py",
     "the colour point cloud: the frame chain, the OCCLUSION test, the "
     "Pi-to-Jetson wire and the DGX recording", []),
    ("test_camera_capture.py",
     "D455 capture settings: the exposure UNIT, the latch, the blur ceiling "
     "and that an empty config writes nothing to the camera", []),
    ("test_box_inspect.py",
     "box faces, the reachability predicate and the inspection tour - every "
     "REJECTION REASON pinned by name", []),
    ("test_camera_channel.py",
     "the CAMERA low channel must not report the floor - an EMPTY room "
     "must give an EMPTY channel", []),
    ("test_camera_parity.py",
     "the sim's camera channel and the robot's, on one scene: exact where "
     "it is one formula twice, bracketed where it is two sensors", []),
    ("test_box_dataset_merge.py",
     "Colab box-dataset merge: class filter, polygons, dedup, splits", []),
    ("test_box_goal.py",
     "a detection in PIXELS becomes a box in the ROOM: the letterbox round "
     "trip, the depth MEDIAN, and the two-surface refusal", []),
    ("test_box_mission.py",
     "the mission loop end to end - a rendered room to a goto at the "
     "STANDOFF, and the operator outranking it", []),
    ("test_gimbal_driver.py",
     "the gimbal DRIVER: the Waveshare serial protocol, and a write that is "
     "checked against the servo's own reported position", []),
    ("test_gimbal.py",
     "the gimbal: one definition, two sweep regimes, and a servo that "
     "reports what it DID rather than what it was told", []),
    ("test_gimbal_node.py",
     "the gimbal in the NODE: its own thread, so a wedged port cannot stall "
     "the loop, and the angle matched to the SHUTTER", []),
    ("test_gimbal_link.py",
     "the gimbal on ANOTHER MACHINE: the Pi-to-Jetson wire, the latency "
     "measured on named clocks, and the deadman that parks a latched servo",
     []),
    ("test_gimbal_point.py",
     "the bench pointing tool over the NETWORK: it feeds the Pi's deadman "
     "while holding, and measures only once the read-back has ARRIVED", []),
    ("test_twin.py",
     "the warehouse digital twin: one code one slot, the live event stream, "
     "the QR reader on the camera thread, and --twin in the node", []),
    ("test_weld.py",
     "the weld inspection twin: one code one weld, /api/scan routed by "
     "catalogue, one AMR shown in both twins, and the page logic", []),
    ("test_room.py",
     "the room twin's four weld inspection zones: one code one weld, /api/scan "
     "routed across three twins, every scan point reachable, and the page logic",
     []),
    ("test_weld_orbit.py",
     "the weld orbit: the camera locked on the weld while the AMR drives a "
     "circle round it, closed loop against the training plant and the "
     "measured gimbal, scored on the TRUE camera", []),
    ("test_weld_base.py",
     "weld_base, the AMR with the LiDAR OFF: the node's wheel v/w integrated "
     "into a pose (a lap closes on itself), the 0.30 s deadman, speed caps, "
     "MANUAL only, a latched ESTOP, the HTTP surface weld_orbit_run uses", []),
    ("test_weld_lock.py",
     "the weld IMAGE lock at 50 cm: frames rendered through the TRUE camera, "
     "the weld kept centred and the circle re-centred through a wrong tape "
     "and wrong zeros, the AMR stopping when the weld is lost", []),
    ("test_live_record.py",
     "the camera's whole live view recorded during a weld run: real time kept "
     "(gaps repeated, late frames dropped), never stopping the lap, and a run "
     "killed partway still leaving a playable video", []),
    ("test_weld_send.py",
     "a lap sent to the DGX: byte for byte, checked by sha256sum ON the far "
     "side, one flipped bit caught and repaired, a lap still running never "
     "sent", []),
    ("test_liquid_lens.py",
     "the liquid lens: a MAX14574 code that never reads back is never "
     "applied, a chip that resets when woken is refused, the sensor noise "
     "subtracted from the score, and the fast up/down sweep landing on a "
     "peak it was not told about through a lens lag it measures", []),
    ("test_weld_lens.py",
     "the lap sets the liquid lens's focus: the code recorded with the aim, "
     "a loud reason when there is no code or no driver, a lens that drops "
     "asleep mid-lap woken again, --lens-code over weld_aim.json", []),
    ("test_weld_approach.py",
     "the AMR drives itself to the weld: --mark saves the weld's place from "
     "a parked AMR with a trustworthy pose, in that run only; --approach is "
     "one goal to the lap's start with the camera on the weld, cancelled on "
     "a stop or a timeout, refused when it arrives too far off", []),
    ("test_home.py",
     "the DOORS at /: the AMR's live fan relayed with angles from sensor_fan, "
     "the console probe live, locked and offline, and the page logic", []),
    ("test_camera_planner.py",
     "camera evidence into the PLANNER's map: a PHANTOM gap opens and a "
     "REAL wall does not", []),
    ("test_gesture_vocab.py",
     "hand signals: the geometric vocabulary, every NEAR MISS that must be "
     "NONE, and the dwell that stops a one-frame flicker firing", []),
    ("test_point_to_go.py",
     "a pointed arm into a floor goal: the known answer, the elbow "
     "cross-check, and every refusal by name", []),
    ("test_gesture_mission.py",
     "FOLLOW, SCAN_AND_STORE and POINT_TO_GO as GOAL SOURCES - the standoff "
     "the tank never closes inside, and STOP from any state", []),
    ("test_box_range_study.py",
     "detection range OFFLINE on a recording: the two near limits, the "
     "standoff, and the right to say NO VERDICT", []),
]


def main() -> int:
    passed, failed, skipped = [], [], []
    for fname, desc, needs in TESTS:
        path = os.path.join(HERE, "tests", fname)
        missing = [p for p in needs if not os.path.exists(p)]
        print(f"\n{'=' * 72}\n{fname}  -  {desc}\n{'=' * 72}")
        if missing:
            print(f"SKIPPED: needs {missing[0]} (expected when off the dev machine)")
            skipped.append(fname)
            continue
        r = subprocess.run([sys.executable, path], cwd=HERE)
        (passed if r.returncode == 0 else failed).append(fname)

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    for f in passed:
        print(f"  PASS    {f}")
    for f in skipped:
        print(f"  skipped {f}")
    for f in failed:
        print(f"  FAIL    {f}")
    print(f"\n{len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
