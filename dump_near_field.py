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

# NOT APPLIED, AND THAT IS THE POINT. sensor_fan.SENSOR_FORWARD_OFFSET_M is
# how far the sensor sits ahead of the ROTATION CENTRE, and the deployment
# path adds it back to a robot pose that already had it removed
# (control_node_v2._odom subtracts tank_lidar_offset.json from /Odometry,
# ray_extractor_v2._sensor_xy adds it again). FAST-LIO publishes the SENSOR
# pose, so odom IS the sensor position and nothing may be added to it.
# The first version of this file added it, and every /cloud_registered range
# it printed on 2026-08-23 came out 5.75 cm SHORT.
SENSOR_FWD_M_NOT_APPLIED = 0.0575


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


def slant_profile(pts, cut=0.30, r_max=0.60, r_bin=0.05):
    """What comes back inside the near field, by SLANT range and bearing.

    THE QUESTION THIS EXISTS FOR. `blind: 0.3` in FAST-LIO's unilidar_l2.yaml
    deletes returns closer than that, and on 2026-08-23 it was measured
    deleting 66-97% of a real 18 cm box at 0.20 m. Lowering it would give the
    box back. It would also give back whatever ELSE returns from in there,
    and the obvious candidate is the tank's own body, which FAST-LIO would
    then try to register against - a rigid self-return is a stationary
    landmark that moves with the sensor, which is the worst possible input to
    a scan matcher.

    So the table alone does not decide it. What decides it is WHERE the
    sub-cut returns are: spread over every bearing and lying near the floor
    is the floor and clutter, and it is safe to let in. A tight cluster at a
    FIXED bearing that does not move when the scene moves is the robot, and
    it is not.

    Bearing is printed in 45 deg sectors for that reason, and heights with
    it. The comparison to make is one dump with the object in front and one
    with the scene empty: the floor moves, the tank does not.
    """
    if pts is None or not len(pts):
        return
    r = np.hypot(pts[:, 0], pts[:, 1])
    dz = pts[:, 2] - LIDAR_HEIGHT_M                # z is height above floor
    sl = np.hypot(r, dz)
    nr = int(round(r_max / r_bin))
    counts = np.zeros(nr, dtype=int)
    for i in (sl / r_bin).astype(int):
        if 0 <= i < nr:
            counts[i] += 1
    print(f"\n    SLANT range from the sensor, all bearings "
          f"(z taken as {LIDAR_HEIGHT_M} m above the floor)")
    print("    " + "slant  ".rjust(9)
          + "".join(f"{(i * r_bin):>6.2f}" for i in range(nr)))
    print("    " + "count  ".rjust(9)
          + "".join("     ." if c == 0 else f"{c:>6d}" for c in counts))
    near = sl < cut
    n = int(near.sum())
    print(f"    inside {cut:.2f} m: {n} points "
          f"({100.0 * n / len(sl):.2f}% of the cloud)")
    if not n:
        return
    b = np.degrees(np.arctan2(pts[near, 1], pts[near, 0]))
    b = (b + 180.0) % 360.0 - 180.0
    print(f"      heights {pts[near, 2].min():+.3f} to "
          f"{pts[near, 2].max():+.3f} m above the floor")
    sect = ["  ".join(
        f"{lo:+4.0f}..{lo + 45:+4.0f}:{int(((b >= lo) & (b < lo + 45)).sum()):>5d}"
        for lo in row) for row in ([-180, -135, -90, -45], [0, 45, 90, 135])]
    for row in sect:
        print("      " + row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", default="/unilidar/cloud,/cloud_registered")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--sector-deg", type=float, default=None,
                    help="restrict to a forward wedge of this half-width; "
                         "default is every bearing")
    ap.add_argument("--blind-cut", type=float, default=0.30,
                    help="the FAST-LIO blind radius to report against; "
                         "unilidar_l2.yaml has blind: 0.3")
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
        # LEVELLED, because the cloud is levelled. Subtracting a raw odom
        # position from a rotated cloud mixes two frames; control_node_v2
        # does `xyz = self.R @ [p.x, p.y, p.z]` for the same reason.
        xyz = R @ np.array([p.x, p.y, p.z])
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        pose["v"] = (float(xyz[0]), float(xyz[1]), float(xyz[2]), yaw)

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
                        sx, sy = pose["v"][0], pose["v"][1]
                        pts = pts - np.array([sx, sy, 0.0])
                        chain.append(f"sensor position subtracted "
                                     f"({sx:+.3f}, {sy:+.3f}) = levelled "
                                     f"/Odometry AS PUBLISHED, no offset "
                                     f"added (see SENSOR_FWD_M_NOT_APPLIED)")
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
                slant_profile(pts, cut=a.blind_cut)
    except (KeyboardInterrupt, EOFError):
        print("\n  interrupted")

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
