"""measure_floor.py - find the floor's z in the FAST-LIO odom frame.

FAST-LIO's odom origin sits wherever the LiDAR was when it started, which on
this tank is the LiDAR mount height above the ground. So the floor is NOT at
z = 0 in the odom frame, it is at minus the mount height.

That value has to go into control_node.py's --floor-z, because the ray
extractor subtracts it before applying the 0.07 to 0.50 m sensing band
(control_node.py line 333, ray_extractor.py lines 43-44). Leaving it at the
default 0.0 would sample a slice 39 to 82 cm above the real floor and miss
every obstacle in the robot's actual collision band.

Measuring it beats taping the mount: it is the number the algorithm actually
sees, and it absorbs any tilt in the mount.

Run with the tank STATIONARY on the floor, with FAST-LIO already running:

    source /opt/ros/humble/setup.bash
    python3 /mnt/ssd/simTankJetson/measure_floor.py
"""

import sys

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from sensor_geom import load_level_rotation

TOPIC = "/cloud_registered"
N_CLOUDS = 15
BIN_M = 0.02          # histogram resolution


class FloorFinder(Node):
    def __init__(self):
        super().__init__("measure_floor")
        self.pts = []
        self.n = 0
        self.create_subscription(PointCloud2, TOPIC, self.cb, 10)

    def cb(self, msg):
        pts = point_cloud2.read_points_numpy(
            msg, field_names=("x", "y", "z"), skip_nans=True)
        if len(pts):
            self.pts.append(np.asarray(pts, dtype=np.float64)[:, :3])
            self.n += 1


def main():
    rclpy.init()
    node = FloorFinder()
    print(f"listening on {TOPIC}, collecting {N_CLOUDS} clouds ...")
    while rclpy.ok() and node.n < N_CLOUDS:
        rclpy.spin_once(node, timeout_sec=2.0)
        if node.n == 0 and not rclpy.ok():
            break
    node.destroy_node()
    rclpy.shutdown()

    if not node.pts:
        print(f"no points received on {TOPIC}. Is FAST-LIO running?")
        return 1

    # Same gravity correction the control node applies. Without it the floor is
    # not a plane of constant z and the histogram has no peak to find.
    R = load_level_rotation()
    pts = np.concatenate(node.pts, axis=0)
    if not np.allclose(R, np.eye(3)):
        pts = pts @ R.T
    z = pts[:, 2]
    print(f"  {len(z)} points from {node.n} clouds")
    print(f"  z range {z.min():+.3f} to {z.max():+.3f} m")

    # The floor is the densest horizontal layer in the lower half of the cloud.
    lo, hi = z.min(), z.max()
    edges = np.arange(lo, hi + BIN_M, BIN_M)
    counts, _ = np.histogram(z, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Select on the lower part of the z RANGE, not the lower half of the point
    # distribution. With a downward-tilted LiDAR the floor dominates the cloud,
    # so a median split can put the floor bin itself on the wrong side.
    lower = centers <= lo + 0.4 * (hi - lo)
    if not lower.any():
        lower = np.ones_like(centers, dtype=bool)
    floor_z = float(centers[lower][np.argmax(counts[lower])])

    # Near-field cross-check: points close to the robot are unambiguously the
    # floor, with no far walls or sloping surfaces mixed in.
    rad = np.hypot(pts[:, 0], pts[:, 1])
    near = pts[rad < 2.5]
    if len(near) > 200:
        nz = near[:, 2]
        ne = np.arange(nz.min(), nz.max() + BIN_M, BIN_M)
        nc, _ = np.histogram(nz, bins=ne)
        ncen = 0.5 * (ne[:-1] + ne[1:])
        nlow = ncen <= nz.min() + 0.4 * (nz.max() - nz.min())
        near_floor = float(ncen[nlow][np.argmax(nc[nlow])])
        print(f"\n  near-field ({len(near)} pts within 2.5 m): "
              f"floor at {near_floor:+.3f} m")
        print(f"  1st percentile of near-field z: {np.percentile(nz, 1):+.3f} m")

    print("\n  full profile of the LOW region (this is where the floor is):")
    lowmask = centers <= lo + 0.9
    peak = counts[lowmask].max() if lowmask.any() else 1
    for i in np.where(lowmask)[0]:
        if counts[i] == 0:
            continue
        bar = "#" * int(50 * counts[i] / peak)
        print(f"    {centers[i]:+6.2f} m  {counts[i]:6d}  {bar}")

    print("\n  z histogram, densest bins overall:")
    order = np.argsort(counts)[::-1][:8]
    for i in sorted(order):
        bar = "#" * int(40 * counts[i] / counts.max())
        tag = "  <-- FLOOR" if abs(centers[i] - floor_z) < 1e-9 else ""
        print(f"    {centers[i]:+6.2f} m  {counts[i]:6d}  {bar}{tag}")

    print(f"\n  FLOOR at z = {floor_z:+.3f} m in the odom frame")
    print(f"  implied LiDAR mount height: {-floor_z:.3f} m")
    print(f"\n  the sensing band 0.07 to 0.50 m above the floor is")
    print(f"  odom z {floor_z + 0.07:+.3f} to {floor_z + 0.50:+.3f}")
    print(f"\n  pass this to the control node:")
    print(f"      --floor-z {floor_z:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
