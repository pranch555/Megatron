"""measure_tilt.py - how far is the LiDAR's frame from level?

FAST-LIO2 does NOT gravity-align its world frame. IMU_Processing.hpp line 195
has the alignment rotation commented out, so the odom frame is simply the
IMU's orientation at startup. If the sensor is mounted tilted, odom +Z is
tilted by the same amount and the floor is not a plane of constant z.

That matters because ray_extractor.py keeps points in a height band above the
floor. In a tilted frame that band is a wedge, not a slab, and the robot's
obstacle picture becomes nonsense.

This reads the stationary IMU. While at rest the accelerometer measures only
gravity, so its direction in the sensor frame IS the tilt.

Run with the AMR COMPLETELY STILL on its usual floor, the LiDAR driver running:

    source /mnt/ssd/tank_ros_ws/tank_env.sh
    python3 measure_tilt.py                  # the Mid-360: /livox/imu -> tank_level_calib_mid360.json
    python3 measure_tilt.py --check          # compare the resting attitude with that file, write nothing
    python3 measure_tilt.py --sensor l2      # the old Unitree L2: /unilidar/imu -> tank_level_calib.json

2026-11-05, TWO CHANGES FOR THE MID-360 (CLAUDE.md 44.1):

THE ROTATION KEEPS THE SENSOR'S +x AS FORWARD (sensor_geom.level_rotation_from_up).
Until now this wrote the SHORTEST ARC that turns up onto +z. For the L2's 30 deg
tilt that is the same rotation to 0.4 deg. The Mid-360 is mounted UPSIDE DOWN,
so the shortest arc is a 165 deg turn about the sensor's side axis, and it
carries +x to (-0.97, -0.04, -0.26): the control node would have taken the
AMR's tail for its nose. sensor_geom.load_level_rotation now refuses any file
that does that.

THE FILE IS TAGGED WITH ITS SENSOR, and the Mid-360's set refuses a file with
any other tag, so the L2's numbers cannot load on the Mid-360 by name.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

import sensor_geom as SG

TOPICS = {"mid360": "/livox/imu", "l2": "/unilidar/imu"}
HERE = os.path.dirname(os.path.abspath(__file__))
# Still means still. Parked on wood with the motors idle the Mid-360 read
# 0.0019-0.0061 g of per-axis spread over 3 s (drive 5); a hand on the deck
# or a motor creeping is several times that.
STILL_STD_G = 0.03
# How far the resting attitude may sit from the file before --check fails.
# The AMR rests up to about 2 deg off depending on how it stopped (HANDOFF_MID360
# section 2), which the floor fit absorbs and the sim randomises; 4 deg is past that.
CHECK_LIMIT_DEG = 4.0


def collect(topic: str, n: int, timeout_s: float) -> np.ndarray:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Imu

    class TiltFinder(Node):
        def __init__(self):
            super().__init__("measure_tilt")
            self.acc = []
            self.create_subscription(Imu, topic, self.cb, 200)

        def cb(self, msg):
            a = msg.linear_acceleration
            self.acc.append((a.x, a.y, a.z))

    rclpy.init()
    node = TiltFinder()
    t0 = time.monotonic()
    while rclpy.ok() and len(node.acc) < n and time.monotonic() - t0 < timeout_s:
        rclpy.spin_once(node, timeout_sec=0.5)
    acc = list(node.acc)
    node.destroy_node()
    rclpy.shutdown()
    return np.asarray(acc, dtype=np.float64)


def in_g(a: np.ndarray):
    """The Livox IMU reports in g, the L2 in m/s^2. Return samples in g."""
    norm = float(np.linalg.norm(a.mean(axis=0)))
    if 8.0 < norm < 11.5:
        return a / 9.80665, "m/s^2"
    if 0.8 < norm < 1.2:
        return a, "g"
    raise SystemExit(f"  the mean acceleration is {norm:.3f}, neither 1 g nor 9.81 m/s^2: "
                     "the AMR was moving, or this is not an IMU at rest. Nothing written.")


def angle_between_deg(u, v) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))))


def main() -> int:
    ap = argparse.ArgumentParser(description="How far is the LiDAR's frame from level?")
    ap.add_argument("--sensor", choices=sorted(TOPICS), default="mid360")
    ap.add_argument("--samples", type=int, default=600,
                    help="IMU samples to average (600 is 3 s on the Mid-360's 200 Hz)")
    ap.add_argument("--check", action="store_true",
                    help="compare the resting attitude with the sensor's file and exit 1 "
                         f"if it is more than {CHECK_LIMIT_DEG} deg off; writes nothing")
    ap.add_argument("--out", default="", help="write here instead of the sensor's own file")
    a = ap.parse_args()

    SG.use_sensor(a.sensor)
    topic = TOPICS[a.sensor]
    out = a.out or os.path.join(HERE, SG.LEVEL_CALIB_PATH)

    print(f"listening on {topic}, collecting {a.samples} samples. HOLD STILL ...")
    acc = collect(topic, a.samples, timeout_s=15.0)
    if len(acc) < a.samples // 2:
        print(f"  only {len(acc)} IMU samples on {topic} in 15 s. Is the LiDAR driver running?")
        return 2
    acc_g, units = in_g(acc)
    mean = acc_g.mean(axis=0)
    std = acc_g.std(axis=0)
    norm = float(np.linalg.norm(mean))
    up = mean / norm
    print(f"\n  samples           : {len(acc_g)} (reported in {units})")
    print(f"  mean acceleration : [{mean[0]:+.4f} {mean[1]:+.4f} {mean[2]:+.4f}] g, |a| {norm:.4f}")
    print(f"  per-axis std dev  : [{std[0]:.4f} {std[1]:.4f} {std[2]:.4f}] g (still is under {STILL_STD_G})")
    if float(std.max()) > STILL_STD_G:
        print("  NOT STILL: the AMR moved or something touched it. Nothing written.")
        return 2

    R = SG.level_rotation_from_up(up)
    nose = math.degrees(math.asin(max(-1.0, min(1.0, -up[0]))))
    side = math.degrees(math.asin(max(-1.0, min(1.0, -up[1]))))
    tilt = angle_between_deg(up, np.array([0.0, 0.0, 1.0]))
    print(f"\n  unit 'up' in sensor frame : [{up[0]:+.5f} {up[1]:+.5f} {up[2]:+.5f}]")
    print(f"  sensor +z from level up   : {tilt:.2f} deg"
          + ("  (UPSIDE DOWN)" if up[2] < 0 else ""))
    print(f"  nose (+x below horizon)   : {nose:+.2f} deg, side (+y below horizon) {side:+.2f} deg")
    print(f"  level rotation, +x kept forward: forward -> {np.round(R @ [1, 0, 0], 4)}, "
          f"up -> {np.round(R @ up, 4)}")

    old_up, d = None, None
    if os.path.exists(out):
        try:
            with open(out, "r", encoding="utf-8") as f:
                old = json.load(f)
            old_up = np.asarray(old["up_sensor_frame"], dtype=np.float64)
            d = angle_between_deg(up, old_up / np.linalg.norm(old_up))
            print(f"\n  against {os.path.basename(out)} "
                  f"(nose {old.get('nose_down_deg', '?')}, side {old.get('side_down_deg', '?')}): "
                  f"{d:.2f} deg apart")
        except (ValueError, KeyError) as e:
            print(f"\n  {out} exists but could not be compared: {e}")

    if a.check:
        if d is None:
            print(f"  --check: no readable {out} to compare with.")
            return 1
        ok = d <= CHECK_LIMIT_DEG
        print(f"  --check: {'OK' if ok else 'FAIL'}, limit {CHECK_LIMIT_DEG} deg. Nothing written.")
        return 0 if ok else 1

    cal = {
        "sensor": a.sensor,
        "source": f"measure_tilt.py, {topic}, {len(acc_g)} samples at rest, "
                  f"{time.strftime('%Y-%m-%d %H:%M')}",
        "construction": "rows [ex, ey, up], sensor +x kept as forward "
                        "(sensor_geom.level_rotation_from_up)",
        "nose_down_deg": round(nose, 3),
        "side_down_deg": round(side, 3),
        "tilt_deg": round(tilt, 3),
        "up_sensor_frame": [round(float(u), 8) for u in up],
        "R_sensor_to_level": [[round(float(v), 10) for v in row] for row in R],
        "samples": int(len(acc_g)),
        "accel_g_norm": round(norm, 5),
        "accel_std": [round(float(v), 5) for v in std],
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
        f.write("\n")
    # Read it back through the loader the node uses, so a file this writes is a
    # file the node will accept.
    SG.load_level_rotation(out)
    print(f"\n  WROTE {out}; the control node loads it at startup.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
