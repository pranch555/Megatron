"""dump_near_field.py - show what the LiDAR actually returns close in.

NO DETECTION LOGIC. NO VERDICT. NO THRESHOLDS.

That is deliberate and it is the whole design. Three versions of
`measure_dead_zone.py` produced confident wrong answers on 2026-08-23, each
from a different piece of cleverness:

  1. the "seen" test checked a return's HEIGHT but never its RANGE, so it
     counted the floor and said SEEN for every placement
  2. it read the cloud RAW, without the gravity rotation, so heights were
     ~13 cm out and the floor came back at +0.046 m instead of -0.25 m -
     CLAUDE.md 11.3's first silent killer, walked straight into
  3. after both were fixed it still could not see an 18 cm box at 0.10 m,
     which the operator is confident IS visible

Every one of those was a TEST that could be wrong about frames or filters.
So this tool has no test. It prints a histogram of what came back and lets a
human read it.

WHAT IT PRINTS, per cloud topic, side by side, same scene, same seconds:

    a 2-D count of returns, horizontal range from the SENSOR across,
    height above the MEASURED floor down, in a wedge about the tank's NOSE

plus the transform chain it applied and every value in it, so the chain can
be CHECKED rather than trusted, plus the numbers that would have caught all
three bugs above: where the floor landed, how far it is off level, how many
points and messages arrived, how far the tank moved during the capture, and
the closest return of any kind WITH its height and bearing.

WHY BOTH TOPICS. `blind: 0.3` is live in FAST-LIO's unilidar_l2.yaml
(confirmed at /mnt/ssd/tank_ros_ws/install/fast_lio/share/fast_lio/config/
unilidar_l2.yaml line 19; CLAUDE.md 11.6's /mnt/ssd/fastlio_ws path is
stale), so /cloud_registered may have had everything inside 0.30 m of the
sensor deleted before it was ever published. /unilidar/cloud comes straight
off the driver, which sets range_min 0.0. If the object shows in one and not
the other, that IS the answer, and it needs no verdict from here.

TOPIC ROLES ARE FLAGS, NEVER A SUBSTRING MATCH. The two chains are opposite:
a world-frame cloud must have the sensor pose subtracted and a sensor-frame
cloud must NOT, and doing it the wrong way round silently moves every point.
The first version branched on `"registered" in topic`, which a remap breaks
without a word.

USAGE

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python dump_near_field.py --sector-deg 25

  With the LiDAR node up. FAST-LIO is OPTIONAL and only feeds the
  /cloud_registered column - the sensor-frame chain needs no odometry at all,
  and an earlier tool wrongly exited without it. LiDAR first, then FAST-LIO
  (CLAUDE.md 11.5). The tank does not move; no motor code is imported.

  Take an EMPTY capture as well as a placed one. What is in both is the tank
  and the floor; what appeared is the object. That control is the only thing
  that separates the robot's own body from the scene, and it is what decides
  whether `blind` can safely be lowered.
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
from sensor_geom import (load_level_rotation, load_yaw_offset,      # noqa: E402
                         quat_to_matrix, yaw_from_matrix)
from measure_range_accuracy import level_rotation_from_gravity      # noqa: E402
from floor_plane import FloorPlane, LIDAR_HEIGHT_M                  # noqa: E402

# NOT APPLIED, AND THAT IS THE POINT. sensor_fan.SENSOR_FORWARD_OFFSET_M is
# how far the sensor sits ahead of the ROTATION CENTRE, and the deployment
# path adds it back to a robot pose that already had it removed
# (control_node_v2._odom subtracts tank_lidar_offset.json from /Odometry;
# ray_extractor_v2._sensor_xy adds it again). FAST-LIO publishes the SENSOR
# pose, so odom IS the sensor position and nothing may be added to it. The
# first version of this file added it, and every /cloud_registered range it
# printed on 2026-08-23 came out 5.75 cm SHORT.
SENSOR_FWD_M_NOT_APPLIED = 0.0575

# LIDAR_HEIGHT_M (0.249) is imported ONLY to print beside the measured floor.
# It is never used as the sensor height: a typed constant is exactly what
# CLAUDE.md 12.2 retired, and the floor is measurable from every single scan.


def wrap_deg(d):
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def histogram(r, h, b, label, chain, r_max=1.0, r_bin=0.05,
              z_lo=-0.05, z_hi=0.45, z_bin=0.05, sector_deg=None,
              extra=()):
    """Counts of returns by (horizontal range, height). No interpretation."""
    print(f"\n  {'=' * 62}")
    print(f"  {label}")
    for i, c in enumerate(chain, 1):
        print(f"    {i}. {c}")
    for line in extra:
        print(f"    {line}")
    if r is None or not len(r):
        print("    NO POINTS ARRIVED on this topic.")
        return
    n_all = len(r)
    if sector_deg is not None:
        keep = np.abs(b) <= sector_deg
        print(f"    (NOSE-relative wedge +-{sector_deg:.0f} deg: "
              f"{int(keep.sum())} of {n_all} points)")
        r, h, b = r[keep], h[keep], b[keep]
    if not len(r):
        print("    nothing inside the wedge.")
        return
    i = int(np.argmin(r))
    print(f"\n    total points {n_all},  closest return of ANY kind "
          f"{r[i]:.3f} m  at height {h[i]:+.3f} m, bearing {b[i]:+.1f} deg")
    nr = int(round(r_max / r_bin))
    nz = int(round((z_hi - z_lo) / z_bin))
    grid = np.zeros((nz, nr), dtype=int)
    for ri, zi in zip((r / r_bin).astype(int), ((h - z_lo) / z_bin).astype(int)):
        if 0 <= ri < nr and 0 <= zi < nz:
            grid[zi, ri] += 1
    print(f"\n    rows = height above the MEASURED floor, cols = horizontal "
          f"range from the SENSOR")
    print("    " + "height ".rjust(9)
          + "".join(f"{(i * r_bin):>6.2f}" for i in range(nr)))
    for zi in range(nz - 1, -1, -1):
        lo = z_lo + zi * z_bin
        cells = "".join("     ." if c == 0 else f"{c:>6d}" for c in grid[zi])
        print(f"    {lo:>+7.2f}m " + cells)
    print(f"\n    (a column of dots = nothing came back at that range at all)")


def slant_profile(r, h, b, sensor_h, cut=0.30, r_max=0.60, r_bin=0.05):
    """What comes back inside the near field, by SLANT range and bearing.

    THE QUESTION THIS EXISTS FOR. `blind: 0.3` in FAST-LIO's unilidar_l2.yaml
    deletes returns closer than that, and on 2026-08-23 it was measured
    removing 66-97% of a real 18 cm box at 0.20 m from /cloud_registered
    while /unilidar/cloud kept it. Lowering it gives the box back. It would
    also give back whatever ELSE returns from in there, and the obvious
    candidate is the tank's own body, which FAST-LIO would then try to
    register against - a rigid self-return is a stationary landmark that
    moves with the sensor, which is the worst possible input to a scan
    matcher.

    So the count alone does not decide it. What decides it is WHERE the
    sub-cut returns are, compared between a placed capture and an EMPTY one:
    the floor and the object move, the tank does not. Bearing is printed in
    45 deg NOSE-relative sectors for exactly that comparison.

    `blind` cuts a 3-D SLANT range, so in the (range, height) table its edge
    is a lens that is widest at the sensor's own height and closes above and
    below it - not a straight vertical line. A straight vertical edge is a
    horizontal-range cut somewhere else; uniform thinning at ALL ranges is
    voxel decimation, not a range cut at all.
    """
    if r is None or not len(r):
        return
    sl = np.hypot(r, h - sensor_h)
    nr = int(round(r_max / r_bin))
    counts = np.zeros(nr, dtype=int)
    for i in (sl / r_bin).astype(int):
        if 0 <= i < nr:
            counts[i] += 1
    print(f"\n    SLANT range from the sensor, all bearings "
          f"(sensor measured {sensor_h:.3f} m above the floor)")
    print("    " + "slant  ".rjust(9)
          + "".join(f"{(i * r_bin):>6.2f}" for i in range(nr)))
    print("    " + "count  ".rjust(9)
          + "".join("     ." if c == 0 else f"{c:>6d}" for c in counts))
    near = sl < cut
    n = int(near.sum())
    print(f"    inside {cut:.2f} m slant: {n} points "
          f"({100.0 * n / len(sl):.2f}% of the cloud)")
    if not n:
        return
    print(f"      heights {h[near].min():+.3f} to {h[near].max():+.3f} m "
          f"above the floor")
    bn = b[near]
    for row in ([-180, -135, -90, -45], [0, 45, 90, 135]):
        print("      " + "  ".join(
            f"{lo:+4.0f}..{lo + 45:+4.0f}:"
            f"{int(((bn >= lo) & (bn < lo + 45)).sum()):>5d}" for lo in row))


def prepare(raw, R, world, pose, yaw_off, fit_radius):
    """Levelled, sensor-origin (r, h, b) plus the chain that produced them.

    Returns (r, h, bearing_deg, sensor_height_above_floor, chain, notes).
    Everything is referenced to the SENSOR for range and to the tank's NOSE
    for bearing, on both chains, so the two tables are comparable cell by
    cell. That is the whole point of printing them together.
    """
    chain, notes = [], []
    pts = raw @ R.T
    chain.append("levelled: P = P_raw @ R.T")
    if world:
        if pose is None:
            return None, None, None, None, ["NO ODOM - cannot place the "
                                            "sensor, this chain needs it"], []
        sx, sy, sz, yaw_s = pose
        # All THREE axes: putting the sensor at the origin makes the floor
        # come out at -sensor_height on both chains, so one fit serves both.
        pts = pts - np.array([sx, sy, sz])
        chain.append(f"sensor position subtracted ({sx:+.3f}, {sy:+.3f}, "
                     f"{sz:+.3f}) = LEVELLED /Odometry AS PUBLISHED, no "
                     f"offset added (SENSOR_FWD_M_NOT_APPLIED)")
        yaw_nose = yaw_s + yaw_off
        chain.append(f"bearings rotated into the NOSE frame: levelled yaw "
                     f"{math.degrees(yaw_s):+.2f} + mount offset "
                     f"{math.degrees(yaw_off):+.2f} = "
                     f"{math.degrees(yaw_nose):+.2f} deg")
    else:
        chain.append("sensor-frame cloud: NOTHING subtracted, the sensor is "
                     "the origin by construction")
        # The nose sits at bearing `yaw_off` in the sensor frame, so a
        # sensor-frame bearing becomes nose-relative by subtracting it.
        yaw_nose = yaw_off
        chain.append(f"bearings rotated into the NOSE frame: mount offset "
                     f"{math.degrees(yaw_off):+.2f} deg "
                     f"(tank_yaw_align.json)")

    floor = FloorPlane(fit_radius_m=fit_radius)
    if not floor.update(pts, (0.0, 0.0), sensor_z=0.0):
        notes.append("FLOOR FIT REFUSED - too occluded to fit a plane; "
                     "heights below are RAW sensor-relative z, not heights")
        h = pts[:, 2]
        sensor_h = 0.0
    else:
        h = np.asarray(floor.height_above(pts), dtype=np.float64)
        sensor_h = -float(floor.floor_z_at(0.0, 0.0))
        chain.append(
            f"floor MEASURED by floor_plane.FloorPlane: sensor sits "
            f"{sensor_h:.3f} m above it, plane off level by "
            f"{floor.residual_tilt_deg():.2f} deg, {floor.n_patches} patches "
            f"/ {floor.n_inliers} inliers "
            f"(typed LIDAR_HEIGHT_M {LIDAR_HEIGHT_M} would have said "
            f"{sensor_h - LIDAR_HEIGHT_M:+.3f} m out)")
        if floor.residual_tilt_deg() > 1.5:
            notes.append(f"RESIDUAL FLOOR TILT {floor.residual_tilt_deg():.2f}"
                         f" deg - the level rotation is stale or wrong; "
                         f"CLAUDE.md 12.2 records the mount drifting 3-4 deg")
    r = np.hypot(pts[:, 0], pts[:, 1])
    b = wrap_deg(np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
                 - math.degrees(yaw_nose))
    return r, h, b, sensor_h, chain, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor-topics", default="/unilidar/cloud",
                    help="clouds in the SENSOR frame; pose NEVER subtracted")
    ap.add_argument("--world-topics", default="/cloud_registered",
                    help="clouds in the odom/world frame; pose subtracted")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--imu-topic", default="/unilidar/imu")
    ap.add_argument("--level", choices=("imu", "file", "none"), default="imu",
                    help="imu = measure gravity live (default, because "
                         "tank_level_calib.json is recorded stale by 3-4 deg "
                         "in CLAUDE.md 12.2); file = the stored matrix")
    ap.add_argument("--imu-samples", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--fit-radius", type=float, default=3.0)
    ap.add_argument("--blind-cut", type=float, default=0.30,
                    help="the FAST-LIO blind radius to report against; "
                         "unilidar_l2.yaml has blind: 0.3")
    ap.add_argument("--sector-deg", type=float, default=None,
                    help="restrict to a NOSE-relative wedge of this "
                         "half-width; default is every bearing")
    ap.add_argument("--label", default="",
                    help="what is in front of the tank, for the header")
    a = ap.parse_args()

    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2, Imu
        from nav_msgs.msg import Odometry
        import sensor_msgs_py.point_cloud2 as pc2
    except Exception as e:                                  # noqa: BLE001
        print(f"  needs ROS 2 and it is not importable: {e}")
        return 1

    roles = ([(t.strip(), False) for t in a.sensor_topics.split(",") if t.strip()]
             + [(t.strip(), True) for t in a.world_topics.split(",") if t.strip()])
    yaw_off = load_yaw_offset()

    print("=" * 70)
    print("near field dump - no detection test, no verdict, just counts")
    print("=" * 70)

    rclpy.init()
    node = Node("dump_near_field")
    buf = {t: [] for t, _ in roles}
    meta = {t: {"msgs": 0, "frame": None} for t, _ in roles}
    pose = {"v": None}
    imu = {"a": []}

    def mk(t):
        def cb(msg):
            meta[t]["msgs"] += 1
            meta[t]["frame"] = msg.header.frame_id
            for p in pc2.read_points(msg, field_names=("x", "y", "z"),
                                     skip_nans=True):
                buf[t].append((float(p[0]), float(p[1]), float(p[2])))
        return cb

    for t, _ in roles:
        node.create_subscription(PointCloud2, t, mk(t), 5)

    def cb_odom(msg):
        pose["v"] = msg

    node.create_subscription(Odometry, a.odom_topic, cb_odom, 20)

    def cb_imu(msg):
        v = msg.linear_acceleration
        imu["a"].append((v.x, v.y, v.z))

    node.create_subscription(Imu, a.imu_topic, cb_imu, 200)

    # -- the level rotation, live if we can get it --------------------------
    R_file = load_level_rotation()
    R, R_src = R_file, f"tank_level_calib.json"
    if a.level == "none":
        R, R_src = np.eye(3), "NOT LEVELLED (--level none)"
    elif a.level == "imu":
        print(f"\n  measuring gravity from {a.imu_topic} "
              f"({a.imu_samples} samples), tank must be at rest...")
        t_end = time.monotonic() + 8.0
        while len(imu["a"]) < a.imu_samples and time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.02)
        if len(imu["a"]) >= 50:
            R = level_rotation_from_gravity(np.mean(imu["a"], axis=0))
            R_src = f"LIVE IMU, {len(imu['a'])} samples"
        else:
            print(f"  only {len(imu['a'])} IMU samples arrived; "
                  f"falling back to the stored matrix")

    def tilt_of(M):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(M[2, 2])))))

    print(f"\n  level rotation: {R_src}, tilt {tilt_of(R):.3f} deg")
    print(f"    tank_level_calib.json says {tilt_of(R_file):.3f} deg "
          f"-> {abs(tilt_of(R) - tilt_of(R_file)):.3f} deg apart")
    print(f"  nose offset {math.degrees(yaw_off):+.2f} deg, "
          f"blind cut {a.blind_cut:.2f} m, "
          f"SENSOR_FWD_M {SENSOR_FWD_M_NOT_APPLIED} LOADED BUT NOT APPLIED")

    def levelled_pose(msg):
        if msg is None:
            return None
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        xyz = R @ np.array([p.x, p.y, p.z])
        yaw = yaw_from_matrix(R @ quat_to_matrix(q.x, q.y, q.z, q.w) @ R.T)
        return (float(xyz[0]), float(xyz[1]), float(xyz[2]), yaw)

    try:
        while True:
            print()
            lab = input("  place the object, then press Enter (q to quit): ")
            if lab.strip().lower().startswith("q"):
                break
            lab = lab.strip() or a.label
            for t, _ in roles:
                buf[t] = []
                meta[t]["msgs"] = 0
            p0 = levelled_pose(pose["v"])
            t_end = time.monotonic() + a.seconds
            while time.monotonic() < t_end:
                rclpy.spin_once(node, timeout_sec=0.02)
            p1 = levelled_pose(pose["v"])
            drift = ("no odom" if p0 is None or p1 is None else
                     f"{math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 1000:.0f} mm"
                     f" / {math.degrees(abs(p1[3] - p0[3])):.2f} deg")

            for t, world in roles:
                head = f"{t}    [{'WORLD' if world else 'SENSOR'} frame]"
                if lab:
                    head += f"    {lab}"
                if not buf[t]:
                    histogram(None, None, None, head, ["nothing arrived"])
                    continue
                raw = np.asarray(buf[t], dtype=np.float64)
                r, h, b, sh, chain, notes = prepare(
                    raw, R, world, p1, yaw_off, a.fit_radius)
                extra = [f"header.frame_id '{meta[t]['frame']}', "
                         f"{meta[t]['msgs']} messages, "
                         f"{len(raw) // max(meta[t]['msgs'], 1)} points/msg",
                         f"tank moved {drift} during the capture "
                         f"(cloud_scan_num accumulates uncompensated)"]
                extra += [f"** {n}" for n in notes]
                if r is None:
                    histogram(None, None, None, head, chain, extra=extra)
                    continue
                histogram(r, h, b, head, chain, sector_deg=a.sector_deg,
                          extra=extra)
                slant_profile(r, h, b, sh, cut=a.blind_cut)
    except (KeyboardInterrupt, EOFError):
        print("\n  interrupted")

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
