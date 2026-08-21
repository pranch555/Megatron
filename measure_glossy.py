"""measure_glossy.py - what does a glossy surface actually do to this L2?

Park the tank 0.5 to 1.0 m from the surface, FACING it, with run_tank.sh (or
the LiDAR + FAST-LIO pair) already up in another terminal, then:

    cd /mnt/ssd/simTankJetson101
    source /mnt/ssd/tank_ros_ws/tank_env.sh
    /mnt/ssd/tank_venv/bin/python measure_glossy.py --seconds 30 --label drawer

Repeat with --label cardboard facing the cardboard box as the control run.

WHAT IT MEASURES, AND WHY THESE THREE THINGS

1. BELOW-FLOOR RETURNS. Nothing real returns from under the floor, so every
   such point is proof of specular multipath: with the 32 deg downward mount,
   a beam that mirrors off a vertical glossy face keeps its downward slope,
   bounces to the floor, and the sensor books the total path length along the
   ORIGINAL ray - a ghost at or below floor level behind the surface. The
   rate and bearing of these points is the direct signature of mirror noise,
   and it comes from points the band filter currently throws away unseen.

2. BIN CONTAMINATION. Whether in-band points share a 5 deg bearing with a
   below-floor point in the same scan. If they usually do, a cheap per-scan
   veto ("a bearing that produced an impossible point paints nothing this
   scan") would remove most ghost paint, and I will implement it.

3. WHAT THE FIXED GRID ACTUALLY DOES. Every scan is fed through the real
   OccupancyGridV2 (consecutive-evidence rules included), and at the end the
   confirmed cells are listed by range and bearing. This answers the question
   that matters: parked square in front of the glossy surface, does the map
   still grow phantom walls, and where?
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from floor_plane import FloorPlane
from ray_extractor_v2 import BAND_Z_MAX, BAND_Z_MIN, OccupancyGridV2
from sensor_geom import (load_level_rotation, load_lidar_offset,
                         load_yaw_offset, quat_to_matrix, yaw_from_matrix)

BELOW_FLOOR_M = -0.06        # 2.5 sigma under the fitted plane (RMS 0.023 m)
BEARING_BINS = 72            # 5 deg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--label", default="surface")
    ap.add_argument("--cloud-topic", default="/cloud_registered")
    ap.add_argument("--odom-topic", default="/Odometry")
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2

    R = load_level_rotation()
    if R is None:
        R = np.eye(3)
    off = load_lidar_offset()
    yaw_off = load_yaw_offset()
    fp = FloorPlane()
    grid = OccupancyGridV2()

    stats = {
        "scans": 0, "points": 0, "below": 0, "band": 0,
        "band_contaminated": 0,
        "below_by_bearing": np.zeros(BEARING_BINS),
        "z0": [], "tilt": [], "conf": [],
        "band_by_range": np.zeros(5), "below_by_range": np.zeros(5),
    }
    RANGE_EDGES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.5])
    pose = {"xy": (0.0, 0.0), "yaw": 0.0, "z": 0.0, "have": False}

    class Probe(Node):
        def __init__(self):
            super().__init__("measure_glossy")
            self.create_subscription(Odometry, a.odom_topic, self.odom, 10)
            self.create_subscription(PointCloud2, a.cloud_topic, self.cloud,
                                     qos_profile_sensor_data)

        def odom(self, m):
            # EXACTLY Ros2SourceV2._odom: level the position, take yaw in the
            # levelled frame, then step back from the SENSOR to the CHASSIS
            # centre. The first probe run skipped this, so its self-radius
            # filter sat 6 cm off the chassis and its 0.22 m "wall ring" may
            # be the tank's own hull. Do not compare against that run.
            p = m.pose.pose.position
            q = m.pose.pose.orientation
            xyz = R @ np.array([p.x, p.y, p.z])
            yaw = yaw_from_matrix(R @ quat_to_matrix(q.x, q.y, q.z, q.w) @ R.T)
            px, py = off
            c, s = math.cos(yaw), math.sin(yaw)
            pose["xy"] = (float(xyz[0]) - (px * c - py * s),
                          float(xyz[1]) - (px * s + py * c))
            pose["z"] = float(xyz[2])
        pose["yaw"], pose["have"] = yaw + yaw_off, True

        def cloud(self, msg):
            if not pose["have"]:
                return
            offs = {f.name: f.offset for f in msg.fields}
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            raw = raw.reshape(-1, msg.point_step)
            g = lambda k: raw[:, offs[k]:offs[k] + 4].copy().view(np.float32).ravel()
            pts = np.stack([g("x"), g("y"), g("z")], axis=1).astype(np.float64)
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) < 300:
                return
            lev = pts @ R.T
            fp.update(lev, pose["xy"], sensor_z=pose["z"])
            if not fp.ready:
                return
            z = fp.height_above(lev)
            rel = lev.copy()
            rel[:, 2] = z
            rx, ry = pose["xy"]
            bear = np.degrees(np.arctan2(lev[:, 1] - ry, lev[:, 0] - rx)
                              - pose["yaw"])
            bear = (bear + 180.0) % 360.0 - 180.0
            b = np.floor((bear + 180.0) / 360.0 * BEARING_BINS).astype(int)
            np.clip(b, 0, BEARING_BINS - 1, out=b)

            below = z < BELOW_FLOOR_M
            band = (z >= BAND_Z_MIN) & (z <= BAND_Z_MAX)
            rng = np.hypot(lev[:, 0] - rx, lev[:, 1] - ry)
            ridx = np.clip(np.searchsorted(RANGE_EDGES, rng) - 1, 0, 4)
            np.add.at(stats["band_by_range"], ridx[band], 1)
            np.add.at(stats["below_by_range"], ridx[below], 1)
            stats["z0"].append(fp.floor_z_at(rx, ry))
            stats["tilt"].append(fp.residual_tilt_deg())
            stats["conf"].append(fp.confidence())
            dirty_bins = np.zeros(BEARING_BINS, dtype=bool)
            dirty_bins[b[below]] = True

            stats["scans"] += 1
            stats["points"] += len(pts)
            stats["below"] += int(below.sum())
            stats["band"] += int(band.sum())
            stats["band_contaminated"] += int((band & dirty_bins[b]).sum())
            np.add.at(stats["below_by_bearing"], b[below], 1)

            grid.update(rel, pose["xy"], pose["yaw"])

    rclpy.init()
    node = Probe()
    print(f"[glossy] measuring '{a.label}' for {a.seconds:.0f} s - "
          f"keep the tank still")
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    n = max(stats["scans"], 1)
    print(f"\n==== {a.label}: {stats['scans']} scans, "
          f"{stats['points']} points ====")
    print(f"  below-floor (< {BELOW_FLOOR_M} m): {stats['below']} "
          f"({stats['below'] / n:.1f}/scan) - the multipath signature")
    print(f"  in-band                : {stats['band']} ({stats['band'] / n:.1f}/scan)")
    if stats["band"]:
        frac = stats["band_contaminated"] / stats["band"]
        print(f"  in-band sharing a bearing with a below-floor point: "
              f"{100 * frac:.1f}%")
        print("  -> above ~50% means a per-bearing veto would kill most "
              "ghost paint; tell Claude the number")
    if stats["z0"]:
        z0 = np.array(stats["z0"]); tilt = np.array(stats["tilt"])
        conf = np.array(stats["conf"])
        print(f"\n  floor fit under the robot: mean {z0.mean():+.3f} m, "
              f"span {z0.min():+.3f}..{z0.max():+.3f} "
              f"(wobble {1000 * (z0.max() - z0.min()):.0f} mm)")
        print(f"  residual tilt {tilt.mean():.2f} deg, "
              f"confidence {conf.mean():.2f} "
              f"(min {conf.min():.2f})")
        print("  -> wobble beyond ~40 mm means the mirror is dragging the "
              "fit and the band is sweeping the real floor")
    lab = ["0.0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0", "2.0-3.5"]
    n_ = max(stats["scans"], 1)
    print("\n  in-band and below-floor points by range (per scan):")
    for i, name in enumerate(lab):
        print(f"    {name} m: band {stats['band_by_range'][i] / n_:7.1f}   "
              f"below {stats['below_by_range'][i] / n_:7.1f}")
    bb = stats["below_by_bearing"]
    if bb.sum():
        print("\n  below-floor points by bearing (0 = dead ahead):")
        for i in np.argsort(bb)[::-1][:6]:
            if bb[i] == 0:
                break
            lo = -180 + i * (360 // BEARING_BINS)
            print(f"    {lo:+4d}..{lo + 360 // BEARING_BINS:+4d} deg: "
                  f"{int(bb[i])} pts ({bb[i] / n:.1f}/scan)")

    occ = grid.occupied_mask()
    iy, ix = np.nonzero(occ)
    print(f"\n  cells the FIXED grid confirmed as walls: {len(ix)}")
    if len(ix):
        ox, oy = grid.origin
        cx = ox + (ix + 0.5) * grid.res
        cy = oy + (iy + 0.5) * grid.res
        rx, ry = pose["xy"]
        rng = np.hypot(cx - rx, cy - ry)
        brg = np.degrees(np.arctan2(cy - ry, cx - rx) - pose["yaw"])
        brg = (brg + 180.0) % 360.0 - 180.0
        order = np.argsort(rng)
        print("    nearest confirmed cells (range, bearing):")
        for k in order[:10]:
            print(f"      {rng[k]:5.2f} m at {brg[k]:+6.1f} deg")
        print("    a real surface ahead should appear at its true range; "
              "anything CLOSER than the surface, or behind you, is ghost "
              "paint that survived the new rules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
