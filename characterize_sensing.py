"""characterize_sensing.py - measure what the policy actually sees.

RETRAIN_PLAN.md section 3 is "the largest unmodelled difference", and every row
in it is currently a guess. Sixteen of the policy's twenty-five observation
values are ray data, yet none of its real properties have been measured.

The simulator casts instantaneous analytic rays against known geometry with
perfect 360 degree coverage. The real robot builds a rolling occupancy grid from
an ACCUMULATING point cloud, using a sensor pitched 29.7 degrees down, quantised
to 5 cm cells, with a rear blind sector until the grid has swept it.

Four measurements, all with the tank STATIONARY except part D:

  A. cold-start fill  - how long after startup before rays are trustworthy
  B. coverage + noise - per-sector valid rate, range, and standard deviation
  C. latency          - cloud timestamp to ray availability
  D. blind sector     - slow 360 pivot: does it rotate with the robot, or does
                        grid memory fill it in?

Needs the LiDAR node and FAST-LIO running. Put the tank somewhere with walls or
furniture within a few metres in every direction, ideally the room it will drive
in. Part D needs about 0.6 m clear all round.

    cd /mnt/ssd/Megatron
    source /opt/ros/humble/setup.bash
    /mnt/ssd/tank_venv/bin/python characterize_sensing.py
"""

import json
import math
import sys
import time

import numpy as np

from motor_bridge import MOTOR_TYPE_JGB37_520, HiwonderEMM, load_config, open_smbus
from ray_extractor import BAND_Z_MAX, BAND_Z_MIN, RAY_COUNT, RAY_MAX, OccupancyGrid

OUT = "tank_sensing_spec.json"
PIVOT_CMD = 8          # gentle: FAST-LIO diverges above roughly 2 rad/s


class Source:
    """Pose and cloud, corrected exactly as control_node.py does."""

    def __init__(self, floor_z):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2

        from sensor_geom import (load_level_rotation, load_lidar_offset,
                                 load_yaw_offset, pointcloud2_to_xyz,
                                 quat_to_matrix, yaw_from_matrix)
        self.rclpy = rclpy
        self._q2m, self._yfm, self._pc = (quat_to_matrix, yaw_from_matrix,
                                          pointcloud2_to_xyz)
        self.R = load_level_rotation()
        self.off = load_lidar_offset()
        self.yaw_off = load_yaw_offset()
        self.floor_z = float(floor_z)
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("characterize_sensing")
        self.pose = None
        self.cloud = None
        self.cloud_stamp = None      # message header time
        self.cloud_arrival = None    # monotonic time we got it
        self.node.create_subscription(Odometry, "/Odometry", self._odom, 20)
        self.node.create_subscription(PointCloud2, "/cloud_registered",
                                      self._cb_cloud, 5)

    def _odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        xyz = self.R @ np.array([p.x, p.y, p.z])
        yaw = self._yfm(self.R @ self._q2m(q.x, q.y, q.z, q.w) @ self.R.T)
        px, py = self.off
        c, s = math.cos(yaw), math.sin(yaw)
        self.pose = (float(xyz[0]) - (px * c - py * s),
                     float(xyz[1]) - (px * s + py * c),
                     yaw + self.yaw_off)

    def _cb_cloud(self, msg):
        pts = self._pc(msg)
        if pts is None or not len(pts):
            return
        pts = pts.copy() @ self.R.T
        pts[:, 2] -= self.floor_z
        self.cloud = pts
        st = msg.header.stamp
        self.cloud_stamp = float(st.sec) + float(st.nanosec) * 1e-9
        self.cloud_arrival = time.monotonic()

    def spin(self, seconds):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)


def sector_deg(i):
    return i * (360.0 / RAY_COUNT)


def main():
    floor_z = -0.25
    for i, a in enumerate(sys.argv):
        if a == "--floor-z" and i + 1 < len(sys.argv):
            floor_z = float(sys.argv[i + 1])

    try:
        src = Source(floor_z)
    except Exception as e:                                   # noqa: BLE001
        print(f"could not start: {e}\nAre the LiDAR node and FAST-LIO running?")
        return 1

    src.spin(2.0)
    if src.pose is None or src.cloud is None:
        print("no /Odometry or /cloud_registered. Start the LiDAR node FIRST, "
              "then FAST-LIO.")
        return 1

    spec = {"floor_z": floor_z, "ray_count": RAY_COUNT, "ray_max": RAY_MAX,
            "band": [BAND_Z_MIN, BAND_Z_MAX]}
    grid = OccupancyGrid(z_min=BAND_Z_MIN, z_max=BAND_Z_MAX)

    # -- A: cold-start fill ------------------------------------------------
    print("\n" + "=" * 70)
    print("A: COLD-START FILL - when do the rays become trustworthy?")
    print("=" * 70)
    print("  A fresh grid is built from scratch while the tank sits still.")
    print("  In sim the very first observation is already complete; here it")
    print("  is not, and the policy has no way to know that.")
    input("  press Enter with the tank STATIONARY ")

    t0 = time.monotonic()
    fill = []
    while time.monotonic() - t0 < 10.0:
        src.spin(0.25)
        if src.cloud is None:
            continue
        x, y, yaw = src.pose
        grid.update(src.cloud, (x, y))
        rays = grid.extract_rays((x, y), yaw)
        n_valid = int(np.sum(rays < RAY_MAX - 1e-3))
        fill.append((round(time.monotonic() - t0, 2), n_valid))
        print(f"    t={fill[-1][0]:5.2f}s  {n_valid:2d}/{RAY_COUNT} sectors "
              f"have a return")
    spec["cold_start_fill"] = fill
    steady = fill[-1][1] if fill else 0
    reach = next((t for t, n in fill if n >= steady), None)
    print(f"\n  settles at {steady}/{RAY_COUNT} sectors, first reached at "
          f"{reach}s")
    spec["steady_valid_sectors"] = steady
    spec["fill_time_s"] = reach

    # -- B: coverage and noise ---------------------------------------------
    print("\n" + "=" * 70)
    print("B: COVERAGE AND NOISE - per sector, tank stationary")
    print("=" * 70)
    samples = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20.0:
        src.spin(0.1)
        if src.cloud is None:
            continue
        x, y, yaw = src.pose
        grid.update(src.cloud, (x, y))
        samples.append(grid.extract_rays((x, y), yaw).copy())
    Rm = np.array(samples)
    print(f"  {len(Rm)} ray sets over 20 s\n")
    print("  sector   angle   valid%   mean range   std      min    max")
    cov = []
    for i in range(RAY_COUNT):
        col = Rm[:, i]
        valid = col < RAY_MAX - 1e-3
        pct = 100.0 * valid.mean()
        mean = float(col[valid].mean()) if valid.any() else float("nan")
        std = float(col[valid].std()) if valid.any() else float("nan")
        lo = float(col[valid].min()) if valid.any() else float("nan")
        hi = float(col[valid].max()) if valid.any() else float("nan")
        flag = "  <-- BLIND" if pct < 25 else ""
        print(f"    {i:2d}    {sector_deg(i):5.1f}   {pct:5.0f}%   "
              f"{mean:8.2f}   {std:5.3f}  {lo:5.2f}  {hi:5.2f}{flag}")
        cov.append({"sector": i, "angle_deg": sector_deg(i),
                    "valid_pct": round(pct, 1),
                    "mean_range_m": None if math.isnan(mean) else round(mean, 3),
                    "std_m": None if math.isnan(std) else round(std, 4)})
    spec["coverage"] = cov
    stds = [c["std_m"] for c in cov if c["std_m"] is not None]
    if stds:
        print(f"\n  RAY NOISE: median std {np.median(stds):.4f} m "
              f"(sim uses a Gaussian sigma of 0.05 m)")
        spec["ray_noise_std_m"] = round(float(np.median(stds)), 4)
    blind = [c["sector"] for c in cov if c["valid_pct"] < 25]
    print(f"  BLIND SECTORS: {blind if blind else 'none'}")
    spec["blind_sectors"] = blind

    # -- C: latency ---------------------------------------------------------
    print("\n" + "=" * 70)
    print("C: LATENCY - cloud timestamp to ray availability")
    print("=" * 70)
    lat = []
    t0 = time.monotonic()
    seen = None
    while time.monotonic() - t0 < 8.0:
        src.spin(0.02)
        if src.cloud_stamp is None or src.cloud_stamp == seen:
            continue
        seen = src.cloud_stamp
        # header stamp is wall clock, arrival is monotonic; compare against a
        # single offset measured now, so only the DIFFERENCE matters
        lat.append(time.time() - src.cloud_stamp)
    if lat:
        a = np.array(lat)
        print(f"  {len(a)} clouds: median {a.mean() * 1000:6.1f} ms from sensor "
              f"stamp to arrival")
        print(f"  plus grid update and ray extraction, and rays are held for 5 "
              f"control steps")
        spec["cloud_latency_ms"] = round(float(np.median(a) * 1000), 1)

    # -- D: does the blind sector rotate with the robot? -------------------
    print("\n" + "=" * 70)
    print("D: BLIND SECTOR under rotation - needs 0.6 m clear all round")
    print("=" * 70)
    print("  The tank pivots slowly. If a blind sector is a SENSOR limitation")
    print("  it stays fixed in the robot frame; if grid memory fills it in, it")
    print("  disappears. That decides whether rear-ray dropout must be modelled.")
    a = input("  run it? [y/n]: ").strip().lower()
    if a == "y":
        cfg = load_config()
        bus = open_smbus(int(cfg["i2c_bus"]))
        board = HiwonderEMM(bus, int(cfg["address"]))
        board.set_motor_type(MOTOR_TYPE_JGB37_520)
        board.set_encoder_polarity(int(cfg["encoder_polarity"]))
        ch_l, ch_r = int(cfg["channels"]["left"]), int(cfg["channels"]["right"])
        sg_l, sg_r = int(cfg["signs"]["left"]), int(cfg["signs"]["right"])
        v = [0, 0, 0, 0]
        v[ch_l] = -PIVOT_CMD * sg_l
        v[ch_r] = PIVOT_CMD * sg_r
        rot = []
        try:
            board.set_speed(v)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 12.0:
                src.spin(0.1)
                if src.cloud is None:
                    continue
                x, y, yaw = src.pose
                grid.update(src.cloud, (x, y))
                rot.append(grid.extract_rays((x, y), yaw).copy())
        finally:
            board.stop()
        if rot:
            Rr = np.array(rot)
            print(f"\n  {len(Rr)} ray sets while pivoting")
            print("  sector   valid% stationary   valid% pivoting   change")
            rotcov = []
            for i in range(RAY_COUNT):
                p_stat = cov[i]["valid_pct"]
                p_rot = 100.0 * float((Rr[:, i] < RAY_MAX - 1e-3).mean())
                print(f"    {i:2d}          {p_stat:5.0f}%           "
                      f"{p_rot:5.0f}%        {p_rot - p_stat:+5.0f}")
                rotcov.append({"sector": i, "valid_pct_pivoting": round(p_rot, 1)})
            spec["coverage_pivoting"] = rotcov
            still_blind = [i for i in range(RAY_COUNT)
                           if rotcov[i]["valid_pct_pivoting"] < 25]
            print(f"\n  blind while pivoting: "
                  f"{still_blind if still_blind else 'none'}")
            if blind and not still_blind:
                print("  -> the stationary blind sectors FILL IN once the robot")
                print("     turns. Grid memory is doing real work, and the sim")
                print("     must model accumulation to reproduce it.")
            elif still_blind:
                print("  -> these sectors stay blind even under rotation: a real")
                print("     sensor limitation. Model it as permanent dropout.")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
        f.write("\n")
    print(f"\nWROTE {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
