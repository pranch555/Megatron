"""measure_tilt.py - how far is the LiDAR's frame from level?

FAST-LIO2 does NOT gravity-align its world frame. IMU_Processing.hpp line 195
has the alignment rotation commented out, so the odom frame is simply the
IMU's orientation at startup. If the sensor is mounted tilted, odom +Z is
tilted by the same amount and the floor is not a plane of constant z.

That matters because ray_extractor.py keeps points 0.07 to 0.50 m above the
floor. In a tilted frame that band is a wedge, not a slab, and the robot's
obstacle picture becomes nonsense.

This reads the stationary IMU. While at rest the accelerometer measures only
gravity, so its direction in the sensor frame IS the tilt.

Run with the tank COMPLETELY STILL, LiDAR node running:

    source /opt/ros/humble/setup.bash
    python3 /mnt/ssd/simTankJetson/measure_tilt.py
"""

import json
import math
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

TOPIC = "/unilidar/imu"
N = 400
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "tank_level_calib.json")


class TiltFinder(Node):
    def __init__(self):
        super().__init__("measure_tilt")
        self.acc = []
        self.create_subscription(Imu, TOPIC, self.cb, 200)

    def cb(self, msg):
        a = msg.linear_acceleration
        self.acc.append((a.x, a.y, a.z))


def main():
    rclpy.init()
    node = TiltFinder()
    print(f"listening on {TOPIC}, collecting {N} samples. HOLD STILL ...")
    while rclpy.ok() and len(node.acc) < N:
        rclpy.spin_once(node, timeout_sec=2.0)
    node.destroy_node()
    rclpy.shutdown()

    if not node.acc:
        print(f"no IMU data on {TOPIC}. Is the LiDAR node running?")
        return 1

    a = np.asarray(node.acc, dtype=np.float64)
    mean = a.mean(axis=0)
    std = a.std(axis=0)
    norm = np.linalg.norm(mean)

    print(f"\n  samples: {len(a)}")
    print(f"  mean acceleration : [{mean[0]:+.3f} {mean[1]:+.3f} {mean[2]:+.3f}] m/s^2")
    print(f"  per-axis std dev  : [{std[0]:.3f} {std[1]:.3f} {std[2]:.3f}]")
    print(f"  magnitude         : {norm:.3f} m/s^2  (gravity is 9.81)")

    if norm < 8.0 or norm > 11.5:
        print("\n  WARNING: that is not 1 g. Either the tank was moving or the")
        print("  IMU reports in units of g rather than m/s^2.")
        if 0.8 < norm < 1.2:
            print("  It looks like UNITS OF G. Scaling by 9.81 for the angles.")
            mean = mean * 9.80665
            norm = np.linalg.norm(mean)

    # Gravity direction in the sensor frame. At rest the accelerometer reads
    # +g along the axis pointing UP (specific force), so up = mean / |mean|.
    up = mean / norm
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(up[2])))))

    print(f"\n  unit 'up' in sensor frame: [{up[0]:+.3f} {up[1]:+.3f} {up[2]:+.3f}]")
    print(f"  TILT FROM LEVEL: {tilt_deg:.1f} degrees")

    # Decompose into roll and pitch of the sensor frame.
    pitch = math.degrees(math.atan2(-up[0], math.hypot(up[1], up[2])))
    roll = math.degrees(math.atan2(up[1], up[2]))
    print(f"    pitch {pitch:+.1f} deg, roll {roll:+.1f} deg")

    print("\n  what this means:")
    if tilt_deg < 5.0:
        print("    Sensor is effectively LEVEL. FAST-LIO's odom frame is")
        print("    gravity-aligned by luck, and the floor will be a clean")
        print("    constant-z plane. No correction needed.")
    else:
        print(f"    FAST-LIO's odom +Z is {tilt_deg:.1f} deg off vertical.")
        print("    The floor will NOT be a plane of constant odom z, so the")
        print("    0.07-0.50 m sensing band cannot be applied as-is.")
        print("    Fix: rotate pose and cloud into a gravity-aligned frame")
        print("    before the ray extractor sees them.")

    # The rotation that takes the tilted frame to a gravity-aligned one:
    # rotate `up` onto +Z by the shortest arc.
    target = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, target)
    c = float(np.dot(up, target))
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        R = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    print("\n  gravity-alignment rotation (sensor frame -> level frame):")
    for r in R:
        print(f"    [{r[0]:+.6f} {r[1]:+.6f} {r[2]:+.6f}]")
    print("\n  check, R @ up should be [0 0 1]:", np.round(R @ up, 6))

    # Written to disk rather than printed for copying: control_node.py loads it
    # automatically, so there is no matrix to retype and no chance of a typo.
    cal = {
        "tilt_deg": round(tilt_deg, 3),
        "pitch_deg": round(pitch, 3),
        "roll_deg": round(roll, 3),
        "up_sensor_frame": [round(float(u), 8) for u in up],
        "R_sensor_to_level": [[round(float(v), 10) for v in row] for row in R],
        "samples": int(len(a)),
        "accel_std": [round(float(v), 5) for v in std],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
        f.write("\n")
    print(f"\n  WROTE {OUT}")
    print("  control_node.py picks this up automatically. Nothing to copy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
