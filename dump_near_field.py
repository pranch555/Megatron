"""dump_near_field.py - show what the LiDAR actually returns close in.

NO DETECTION LOGIC. NO VERDICT. NO THRESHOLDS.

That is deliberate and it is the whole design. Three versions of
`measure_dead_zone.py` produced confident wrong answers tonight, each from a
different piece of cleverness:

  1. the "seen" test checked a return's HEIGHT but never its RANGE, so it
     counted the floor and said SEEN for every placement
  2. it read the cloud RAW, without sensor_geom.load_level_rotation(), so
     heights were ~13 cm out and the floor came back at +0.046 m instead of
     -0.25 m - CLAUDE.md 11.3's first silent killer, walked straight into
  3. after both were fixed it still could not see an 18 cm box at 0.10 m,
     which the operator is confident IS visible

Every one of those was a test that could be wrong about frames or filters.
So this tool has no test. It prints a histogram of what came back and lets
a human read it.

WHAT IT PRINTS, per cloud topic, side by side, same scene, same seconds:

    a 2-D count of returns, horizontal range from the SENSOR across,
    height above the floor down

plus the transform chain it applied and the values it used, so the chain can
be CHECKED rather than trusted, plus the three numbers that would have caught
all three bugs above: where the floor landed, how many points arrived, and
the closest return of any kind.

WHY BOTH TOPICS. `blind: 0.3` is live in FAST-LIO's unilidar_l2.yaml, so
/cloud_registered may have had everything inside 0.30 m deleted before it was
ever published. /unilidar/cloud comes straight off the driver, which sets
range_min 0.0 (lidar_headless.launch.py). If the box shows in one and not the
other, that IS the answer, and it needs no verdict from me.

USAGE

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python dump_near_field.py

  With the LiDAR node and FAST-LIO already running - `./run_tank.sh` in
  another terminal is the easy way. Put the box where you want it and press
  Enter. The tank does not move; no motor code is imported at all.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "sim"))
from sensor_geom import load_level_rotation                 # noqa: E402

# Sensor height above the floor. floor_plane.LIDAR_HEIGHT_M; TANK_SPEC gives
# 0.245-0.253 m. Only used to turn a sensor-frame z into a height above the
# floor, and it is PRINTED so it can be checked.
LIDAR_HEIGHT_M = 0.249
SENSOR_FWD_M = 0.0575          # sensor ahead of the ROTATION centre


def histogram(pts, label, chain, r_max=1.0, r_bin=0.05,
              z_lo=-0.05, z_hi=0.45, z_bin=0.05, sector_deg=None):
    """Counts of returns by (horizontal range, height). No interpretation."""
    print(f"\n  {'=' * 62}")
    print(f"  {label}")
    for i, c in enumerate(chain, 1):
        print(f"    {i}. {c}")
    if pts is None or not len(pts):
        print("    NO POINTS ARRIVED on this topic.")
        return
    r = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2]
    if sector_deg is not None:
        b = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        b = (b + 180.0) % 360.0 - 180.0
        keep = np.abs(b) <= sector_deg
        r, z = r[keep], z[keep]
        print(f"    (forward wedge +-{sector_deg:.0f} deg: "
              f"{keep.sum()} of {len(pts)} points)")
    print(f"\n    total points {len(pts)},  "
          f"closest return of ANY kind {r.min():.3f} m,  "
          f"floor-ish z p01 {np.percentile(z, 1):+.3f} m")
    nr = int(round(r_max / r_bin))
    nz = int(round((z_hi - z_lo) / z_bin))
    grid = np.zeros((nz, nr), dtype=int)
    for ri, zi in zip((r / r_bin).astype(int), ((z - z_lo) / z_bin).astype(int)):
        if 0 <= ri < nr and 0 <= zi < nz:
            grid[zi, ri] += 1
    print(f"\n    rows = height above floor, cols = horizontal range from "
          f"the SENSOR")
    print("    " + "height ".rjust(9)
          + "".join(f"{(i * r_bin):>6.2f}" for i in range(nr)))
    for zi in range(nz - 1, -1, -1):
        lo = z_lo + zi * z_bin
        row = grid[zi]
        cells = "".join("     ." if c == 0 else f"{c:>6d}" for c in row)
        print(f"    {lo:>+7.2f}m " + cells)
    print(f"\n    (a column of dots = nothing came back at that range at all)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", default="/unilidar/cloud,/cloud_registered")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--sector-deg", type=float, default=None,
                    help="restrict to a forward wedge of this half-width; "
                         "default is every bearing")
    ap.add_argument("--no-level", action="store_true",
                    help="skip the gravity rotation, to SEE what it was worth")
    a = ap.parse_args()

    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2
        from nav_msgs.msg import Odometry
        import sensor_msgs_py.point_cloud2 as pc2
    except Exception as e:                                  # noqa: BLE001
        print(f"  needs ROS 2 and it is not importable: {e}")
        return 1

    topics = [t.strip() for t in a.topics.split(",") if t.strip()]
    R = np.eye(3) if a.no_level else load_level_rotation()

    print("=" * 70)
    print("near field dump - no detection test, no verdict, just counts")
    print("=" * 70)

    rclpy.init()
    node = Node("dump_near_field")
    buf = {t: [] for t in topics}
    pose = {"v": None}

    def mk(t):
        def cb(msg):
            for p in pc2.read_points(msg, field_names=("x", "y", "z"),
                                     skip_nans=True):
                buf[t].append((float(p[0]), float(p[1]), float(p[2])))
        return cb

    for t in topics:
        node.create_subscription(PointCloud2, t, mk(t), 5)

    def cb_odom(msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        pose["v"] = (float(p.x), float(p.y), float(p.z), yaw)

    node.create_subscription(Odometry, a.odom_topic, cb_odom, 20)

    try:
        while True:
            print()
            if input("  place the object, then press Enter (q to quit): "
                     ).strip().lower().startswith("q"):
                break
            for t in topics:
                buf[t] = []
            t_end = time.monotonic() + a.seconds
            while time.monotonic() < t_end:
                rclpy.spin_once(node, timeout_sec=0.02)

            for t in topics:
                raw = np.asarray(buf[t], dtype=np.float64) if buf[t] else None
                chain = []
                if raw is None or not len(raw):
                    histogram(None, t, ["nothing arrived"])
                    continue
                pts = raw @ R.T
                chain.append("levelled with R_sensor_to_level from "
                             "tank_level_calib.json"
                             if not a.no_level else
                             "NOT levelled (--no-level)")
                # /cloud_registered accumulates in the odom frame, so the
                # sensor's own position has to come off before a range from
                # the sensor means anything. /unilidar/cloud is already
                # sensor-relative and must NOT have it subtracted - doing so
                # would silently move every point.
                if "registered" in t or "odom" in t:
                    if pose["v"] is None:
                        chain.append("NO ODOM YET - pose not subtracted, "
                                     "ranges are from the odom origin")
                    else:
                        x, y, z, yaw = pose["v"]
                        sx = x + SENSOR_FWD_M * math.cos(yaw)
                        sy = y + SENSOR_FWD_M * math.sin(yaw)
                        pts = pts - np.array([sx, sy, 0.0])
                        chain.append(f"sensor position subtracted "
                                     f"({sx:+.3f}, {sy:+.3f}), from /Odometry "
                                     f"+ {SENSOR_FWD_M} m forward")
                    zs = pts[:, 2]
                    floor = float(np.percentile(zs, 1))
                    pts = pts - np.array([0.0, 0.0, floor])
                    chain.append(f"floor taken as the 1st percentile of z "
                                 f"({floor:+.3f} m) and removed")
                else:
                    pts = pts + np.array([0.0, 0.0, LIDAR_HEIGHT_M])
                    chain.append(f"sensor-relative already; +{LIDAR_HEIGHT_M} m "
                                 f"added so z is height above the floor")
                histogram(pts, t, chain, sector_deg=a.sector_deg)
    except (KeyboardInterrupt, EOFError):
        print("\n  interrupted")

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
