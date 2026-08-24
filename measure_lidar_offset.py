"""measure_lidar_offset.py - where is the LiDAR relative to the tank's centre?

FAST-LIO reports the SENSOR's pose, not the chassis centre. Every goal distance
and every ray origin inherits that offset, so it has to be known.

No tape measure needed. When the tank pivots in place, a LiDAR mounted off
centre sweeps a circle about the centre of rotation, and the radius of that
circle is exactly its horizontal distance from that centre. Fitting the circle
gives the magnitude; rotating each sample back through the reported yaw gives
the forward/left decomposition.

If the LiDAR sat exactly on the centre of rotation the path would be a point.

Needs FAST-LIO running and about 0.6 m of clear floor all round. The tank spins
in place for roughly one and a half turns.

    cd /mnt/ssd/Megatron
    source /opt/ros/humble/setup.bash
    /mnt/ssd/tank_venv/bin/python measure_lidar_offset.py
"""

import json
import math
import sys
import time

import numpy as np

from motor_bridge import MOTOR_TYPE_JGB37_520, HiwonderEMM, load_config, open_smbus

SPIN_CMD = 10          # board units per side, opposite signs
SPIN_S = 11.0          # long enough for >1 full revolution
OUT = "tank_lidar_offset.json"


def fit_circle(x, y):
    """Algebraic (Kasa) circle fit. Returns (cx, cy, r, rms residual)."""
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r = math.sqrt(max(0.0, sol[2] + cx * cx + cy * cy))
    resid = np.hypot(x - cx, y - cy) - r
    return cx, cy, r, float(np.sqrt(np.mean(resid ** 2)))


class PoseReader:
    def __init__(self):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node

        from sensor_geom import (load_level_rotation, quat_to_matrix,
                                 yaw_from_matrix)
        self.rclpy = rclpy
        self._q2m, self._yfm = quat_to_matrix, yaw_from_matrix
        self.R = load_level_rotation()
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("measure_lidar_offset")
        self.samples = []
        self.node.create_subscription(Odometry, "/Odometry", self._cb, 20)

    def _cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        xyz = self.R @ np.array([p.x, p.y, p.z])
        yaw = self._yfm(self.R @ self._q2m(q.x, q.y, q.z, q.w) @ self.R.T)
        self.samples.append((time.monotonic(), float(xyz[0]), float(xyz[1]), yaw))

    def spin_for(self, seconds):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)


def main():
    cfg = load_config()
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(int(cfg["encoder_polarity"]))
    time.sleep(0.2)

    ch_l, ch_r = int(cfg["channels"]["left"]), int(cfg["channels"]["right"])
    sg_l, sg_r = int(cfg["signs"]["left"]), int(cfg["signs"]["right"])

    try:
        pose = PoseReader()
    except Exception as e:                                   # noqa: BLE001
        print(f"could not start the pose reader: {e}")
        print("Is FAST-LIO running?")
        return 1

    print("Clear about 0.6 m all round. The tank will spin in place for "
          f"{SPIN_S:.0f} s.")
    input("press Enter to start ")

    pose.spin_for(1.0)
    if not pose.samples:
        print("no /Odometry received. Is FAST-LIO running?")
        return 1

    try:
        vec = [0, 0, 0, 0]
        vec[ch_l] = -SPIN_CMD * sg_l
        vec[ch_r] = SPIN_CMD * sg_r
        pose.samples.clear()
        board.set_speed(vec)
        pose.spin_for(SPIN_S)
    finally:
        board.stop()
    pose.spin_for(1.0)

    s = np.array(pose.samples, dtype=float)
    if len(s) < 30:
        print(f"only {len(s)} pose samples, not enough. Is FAST-LIO healthy?")
        return 1
    x, y, yaw = s[:, 1], s[:, 2], s[:, 3]
    turned = float(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0])
    print(f"\n  {len(s)} samples, rotated {math.degrees(turned):+.0f} deg")
    if abs(turned) < math.radians(200):
        print("  WARNING: less than 200 deg of rotation. The circle fit is")
        print("  poorly conditioned on a short arc; results may be unreliable.")

    cx, cy, r, rms = fit_circle(x, y)
    print(f"  circle centre ({cx:+.3f}, {cy:+.3f}), radius {r:.4f} m, "
          f"fit rms {rms * 1000:.1f} mm")

    # Rotate each sample's displacement-from-centre back through its own yaw:
    # in the sensor's body frame the offset is constant.
    dx, dy = x - cx, y - cy
    c, sn = np.cos(-yaw), np.sin(-yaw)
    px = dx * c - dy * sn
    py = dx * sn + dy * c

    px_m, py_m = float(np.median(px)), float(np.median(py))
    px_s, py_s = float(np.std(px)), float(np.std(py))

    print(f"\n  OFFSET IN THE ROBOT'S BODY FRAME")
    print(f"    forward (x): {px_m:+.4f} m   (spread {px_s * 1000:.0f} mm)")
    print(f"    left    (y): {py_m:+.4f} m   (spread {py_s * 1000:.0f} mm)")
    print(f"    magnitude  : {math.hypot(px_m, py_m):.4f} m "
          f"(circle radius said {r:.4f} m)")

    consistent = abs(math.hypot(px_m, py_m) - r) < 0.02
    print(f"\n  consistency: {'OK' if consistent else 'MISMATCH - treat with care'}")
    if max(px_s, py_s) > 0.03:
        print("  WARNING: the body-frame offset is not constant. Either the")
        print("  tank translated while spinning (skid), or the yaw estimate is")
        print("  poor. Re-run on a smoother surface.")

    out = {
        "offset_forward_m": round(px_m, 4),
        "offset_left_m": round(py_m, 4),
        "magnitude_m": round(float(math.hypot(px_m, py_m)), 4),
        "circle_radius_m": round(r, 4),
        "circle_fit_rms_m": round(rms, 5),
        "rotation_deg": round(math.degrees(turned), 1),
        "samples": int(len(s)),
        "spread_forward_m": round(px_s, 4),
        "spread_left_m": round(py_s, 4),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"\n  WROTE {OUT}")
    board.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
