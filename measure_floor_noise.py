"""measure_floor_noise.py - how flat does the floor actually read?

ONE stationary scan answers one question: how far below the sensing band's
floor can we safely go?

The band starts at 0.07 m to reject scatter bouncing off the floor. Anything
between the tank's 0.0330 m ground clearance and that 0.07 m is SOLID but
INVISIBLE: it stops the tank and never appears in a single ray. A shoe, a
thick book, a power brick. That is a 3.7 cm trap and it is the same failure
class as the bag.

The 0.07 m came from a floor RMS of 0.023 m, but that number was measured
with a tilt calibration that had drifted 3 to 4 degrees, and a residual tilt
shows up in a flat-plane fit as scatter. So most of that 2.3 cm was probably
tilt, not noise, and the band floor may be sitting far higher than it needs
to. This script separates the two by fitting the PLANE first, exactly as
floor_plane.py does in the control loop, and then measuring what is left.

RUN IT with the tank STATIONARY on a normal floor, LiDAR node and FAST-LIO
both already up:

    source /opt/ros/humble/setup.bash
    cd /mnt/ssd/simTankJetson
    python3 measure_floor_noise.py

It prints the band floor it recommends and why. Nothing is written to disk and
nothing is changed; bring the output back and we set the constant together.
"""

from __future__ import annotations

import math
import sys

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
except ImportError:
    print("no rclpy. Run this on the Jetson with the ROS environment sourced.")
    raise SystemExit(1)

from floor_plane import FloorPlane
from sensor_geom import load_level_rotation, pointcloud2_to_xyz

TOPIC = "/cloud_registered"
N_CLOUDS = 20
RINGS_M = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]


class Grab(Node):
    def __init__(self):
        super().__init__("measure_floor_noise")
        self.clouds = []
        self.create_subscription(PointCloud2, TOPIC, self._cb, 10)

    def _cb(self, msg):
        p = pointcloud2_to_xyz(msg)
        if p is not None and len(p):
            self.clouds.append(np.asarray(p, dtype=np.float32))


def main() -> int:
    rclpy.init()
    node = Grab()
    print(f"listening on {TOPIC}, collecting {N_CLOUDS} scans ...")
    while rclpy.ok() and len(node.clouds) < N_CLOUDS:
        rclpy.spin_once(node, timeout_sec=2.0)
        if not node.clouds and not rclpy.ok():
            break
    node.destroy_node()
    rclpy.shutdown()

    if not node.clouds:
        print(f"no points on {TOPIC}. Start the L2 node first, then FAST-LIO.")
        return 1

    R = load_level_rotation()
    pts = np.concatenate(node.clouds, axis=0) @ R.T
    print(f"  {len(pts)} points from {len(node.clouds)} scans\n")

    floor = FloorPlane()
    if not floor.update(pts, (0.0, 0.0)):
        print("  could not fit a floor plane. Is the tank on the floor and "
              "is anything visible around it?")
        return 1

    h = floor.height_above(pts)
    rng_xy = np.hypot(pts[:, 0], pts[:, 1])

    print(f"  fitted floor      : {floor.floor_z_at(0, 0):+.4f} m below the sensor")
    print(f"  implied mount ht  : {-floor.floor_z_at(0, 0):.4f} m")
    print(f"  residual tilt     : {floor.residual_tilt_deg():.2f} deg   "
          f"(if this is above ~1 deg, rerun measure_tilt.py)")
    print(f"  patches used      : {floor.n_inliers}/{floor.n_patches}, "
          f"confidence {floor.confidence() * 100:.0f}%\n")

    print("  SCATTER OF THE FLOOR ITSELF, by distance from the tank")
    print("  (points within 4 cm of the plane, so real objects are excluded)")
    print("    ring        n      std      p99.5 above the plane")
    worst = 0.0
    for lo, hi in RINGS_M:
        m = (rng_xy >= lo) & (rng_xy < hi) & (np.abs(h) < 0.04)
        if m.sum() < 200:
            print(f"   {lo:.1f}-{hi:.1f} m   too few points")
            continue
        hh = h[m]
        p995 = float(np.percentile(hh, 99.5))
        worst = max(worst, p995)
        print(f"   {lo:.1f}-{hi:.1f} m  {int(m.sum()):7d}   "
              f"{hh.std() * 1000:5.1f} mm    {p995 * 1000:6.1f} mm")

    # A band floor has to sit above the floor's own scatter or bare ground
    # starts reading as an obstacle. p99.5 across the useful rings, rounded up.
    rec = max(0.03, math.ceil(worst * 1.3 * 100) / 100)
    print(f"\n  worst p99.5 across the rings : {worst * 1000:.1f} mm")
    print(f"  RECOMMENDED band floor       : {rec:.2f} m   (currently 0.07 m)")
    if rec < 0.07:
        gap_now = 0.07 - 0.0330
        gap_new = max(0.0, rec - 0.0330)
        print(f"\n  That shrinks the solid-but-invisible window from "
              f"{gap_now * 100:.1f} cm to {gap_new * 100:.1f} cm.")
    else:
        print("\n  The floor is noisier than 0.07 m allows for, so leave the "
              "band floor where it is and let the low-obstacle channel "
              "cover everything underneath it.")
    print("\n  Bring this whole output back before changing any constant.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
