"""Run every verification suite and report a single verdict.

On the dev machine (Windows, plain python with torch):
    python C:/Megatron/run_all_tests.py

On the Jetson, after copying the tree over:
    python3 ~/Megatron/run_all_tests.py

Nothing here needs Isaac Sim. The three v1 suites that needed C:/tank_rl
(test_runtime, test_integration, test_ray_extractor) and the test of the
retired 4-motor calibrator were removed on 2026-10-13 (decision.md 19.2).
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
    ("test_pose_slip.py",
     "the wheels as a referee for FAST-LIO: the 2026-11-09 runaway stops the "
     "AMR and freezes the map, drives that went fine are never stopped", []),
    ("test_bag_record.py",
     "every --lidar mid360 run is recorded, and Ctrl-C closes the recording "
     "properly (POSIX only: skips on Windows)", []),
    ("test_mid360_fade.py",
     "the Mid-360 looks down, so a FLOOR return may let a near cell be "
     "forgotten: the 2026-11-09 'walled off' reproduced and fixed", []),
    ("test_course.py",
     "the data session's test course: it drives through the console's API, "
     "cancels a stuck leg, stops on an ESTOP, and the report scores each leg", []),
    ("test_obstacle_check.py",
     "parked captures of a real board, pole, box and person against the "
     "sim's view of the Mid-360, on synthetic captures in the real format", []),
    ("test_motor_gaps.py",
     "bench tests for the three motor behaviours the sim still guesses, on a "
     "fake AMR: every exit stops the motors (POSIX signal parts skip on "
     "Windows)", []),
    ("test_arrival.py",
     "reaching the end of a route the planner had to MOVE is arriving: "
     "the 2026-11-09 leg 2 stall, through the real refresh", []),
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
    ("test_no_lidar.py",
     "the AMR runs and drives BY HAND with no LiDAR, and nothing but a person "
     "can move it; with a LiDAR chain, quiet scans still stop it", []),
    ("test_delay_test.py",
     "the motor delay bench script, run against its fake AMR: it moves the "
     "AMR, so every way it can end must stop the motors", []),
    ("test_amr_status.py",
     "the iPhone app's status service: every row says what is on and how it "
     "knows, in both directions, and it cannot move a wheel", []),
    ("test_room_live.py",
     "the room twin's AMR is the REAL one: its pose anchored at the dock "
     "through the node's odom_origin, from a state-only read-only stream "
     "that prints nothing per frame on the robot", []),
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
    ("test_face_id.py",
     "who counts: anyone can stop the AMR, only an enrolled person can send "
     "it, what is kept about a face, and vision_node's console link", []),
    ("test_face_enroll.py",
     "the phone-style enrolment: the head's direction from five landmarks, "
     "every side taken once, the pace, and blurred or foreign views refused",
     []),
    ("test_person_lock.py",
     "the LOCK sign, a lock re-found by face only, the gimbal ray against a "
     "brute-force camera, and the AMR pivoting under a locked camera", []),
    ("test_flowchart.py",
     "FLOWCHART.md is current, every .py parses, every file has a subsystem, "
     "and the prose names only files that exist", []),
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
