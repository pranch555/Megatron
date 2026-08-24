"""measure_dead_zone.py - how close can the tank see, and does it depend on
the object's HEIGHT?

THE QUESTION, AND WHY THE OBVIOUS FORM OF IT IS WRONG.

`sensor_fan.SENSOR_DEAD_ZONE_M = 0.36` is used everywhere as though the blind
zone were a circle of that radius. CLAUDE.md 14.8 calls it "the conservative
near-field value from the real blind-zone observations" - a deliberately
pessimistic guess, never a measurement.

It cannot be a circle. The L2 sits about 0.25 m up, tilted 29.719 deg down
(tank_level_calib.json). A beam depressed by d is at height h - r*tan(d), so
it can first strike an object of height z at

        r_blind(z) = (h - z) / tan(d_max)

which for the measured tilt gives:

        object 0.07 m (the sensing band floor)     blind to 0.32 m
        object 0.18 m                              blind to 0.12 m
        object 0.22 m                              blind to 0.05 m

Pranav, from driving it: "its a lot less than .36m its more like .1 or maybe
even less depending on how tall the object in front is. if the object is 18cm
tall then it will be able to detect it even if its right in front of the tank."

So 0.36 is the worst case - the shortest thing in the band - applied to
everything. This script measures the real curve.

WHY IT MATTERS. `ray_extractor_v2._visibility` builds its "cells I looked
through" mask with `t >= SENSOR_DEAD_ZONE_M`, and DECAY is applied only
through that mask, while the PAINT path gates at `SELF_RADIUS = 0.20 m` from
the ROBOT CENTRE. Between those two surfaces a cell can be marked and never
unmarked. Measured on drive_v3_2026-08-23_20-26-18, 82% of sub-0.30 m returns
were in that band, and over five goal legs the nearest reading fell
0.62 -> 0.40 -> 0.35 -> 0.23 m while rotation per metre went 58 -> 682. The
tank was walled in by its own memory. Fixing it means moving one of those two
gates, and this measurement says which way is safe.

IT MUST TAP THE RAW CLOUD. `_visibility` discards every point inside 0.36 m
before it can anchor anything, so the belief is self-confirming: the extracted
RAYS can never show a return closer than the constant says is possible. This
script subscribes to /cloud_registered directly and never touches the grid.

USAGE

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_dead_zone.py

  Needs the LiDAR node and FAST-LIO running, in that order. The tank does NOT
  move and the motors are never opened.

PROCEDURE. You place one object directly in front of the tank at a series of
ranges, and tell the script the range and the object's height. It reports
whether the object is visible in the raw cloud, in the sensing band, and at
what range it first appears. Sweep at least two heights - something tall
(a box, 20 cm+) and something short (a book lying flat, 5 cm) - because the
whole point is whether the answer depends on height.

WHAT EACH OUTCOME MEANS

  visible right up close, at every height   the dead zone is not real and
                                            SENSOR_DEAD_ZONE_M is pure loss
  blind radius falls as height rises,       tilt-plus-band geometry, exactly
  matching (h - z)/tan(d)                   as predicted; the constant should
                                            become a function
  blind radius the same at every height     a true sensor minimum range, and
                                            0.36 would be honest
  bearing dependent                         self-occlusion by the chassis
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "sim"))
import sensor_fan as FAN                                    # noqa: E402
from ray_extractor import BAND_Z_MAX, BAND_Z_MIN            # noqa: E402

OUT = "tank_dead_zone.json"


def collect(node, state, seconds: float):
    """Accumulate raw cloud points for a while. Returns a list of XYZ."""
    import rclpy
    pts = []
    t_end = time.monotonic() + seconds
    state["pts"] = pts
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.02)
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-topic", default="/cloud_registered")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--seconds", type=float, default=2.0,
                    help="cloud accumulated per placement")
    ap.add_argument("--sector-deg", type=float, default=20.0,
                    help="half-width of the forward wedge searched")
    ap.add_argument("--floor-z", type=float, default=None,
                    help="override the floor height; default tracks it")
    a = ap.parse_args()

    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2
        from nav_msgs.msg import Odometry
        import sensor_msgs_py.point_cloud2 as pc2
    except Exception as e:                                  # noqa: BLE001
        print(f"  needs ROS 2 and it is not importable: {e}")
        print("  Start the LiDAR node FIRST, then FAST-LIO (CLAUDE.md 11.5).")
        return 1

    print("=" * 72)
    print("dead zone - how close can it see, and does HEIGHT change it?")
    print("=" * 72)
    print(f"""
  The tank does NOT move. Motors are never opened.

  For each placement: put ONE object directly in front of the tank, centred,
  at the range you are about to type. Nothing else within about 1.5 m.

  Sweep the SAME ranges at two or more object heights. A tall box and a flat
  book is enough. The prediction being tested is that the blind radius falls
  as the object gets taller, as (h - z)/tan(d) - so the tall object should
  stay visible far closer in than the short one.

  Sensing band is {BAND_Z_MIN:.2f} to {BAND_Z_MAX:.2f} m above the floor.
  The code currently assumes a blind circle of {FAN.SENSOR_DEAD_ZONE_M:.2f} m
  at every height.
""")

    rclpy.init()
    node = Node("dead_zone")
    state = {"pts": [], "pose": None}

    def cb_cloud(msg):
        for p in pc2.read_points(msg, field_names=("x", "y", "z"),
                                 skip_nans=True):
            state["pts"].append((float(p[0]), float(p[1]), float(p[2])))

    def cb_odom(msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        state["pose"] = (float(p.x), float(p.y), yaw)

    node.create_subscription(PointCloud2, a.cloud_topic, cb_cloud, 5)
    node.create_subscription(Odometry, a.odom_topic, cb_odom, 20)
    t0 = time.monotonic()
    while state["pose"] is None and time.monotonic() - t0 < 10.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    if state["pose"] is None:
        print(f"  no {a.odom_topic} in 10 s. LiDAR node FIRST, then FAST-LIO,")
        print("  and wait for 'IMU Initial Done' and 'Initialize the map "
              "kdtree'.")
        node.destroy_node()
        rclpy.shutdown()
        return 1

    # the floor, so heights are above the floor rather than above the sensor
    print("  measuring the floor... ", end="", flush=True)
    state["pts"] = []
    ground = collect(node, state, 2.0)
    zs = sorted(p[2] for p in ground)
    floor = a.floor_z if a.floor_z is not None else (
        statistics.median(zs[:max(1, len(zs) // 20)]))
    print(f"floor z = {floor:+.3f} m, {len(ground)} points")

    rows = []
    half = math.radians(a.sector_deg)
    try:
        while True:
            print()
            s = input("  object HEIGHT in cm (blank to finish): ").strip()
            if not s:
                break
            try:
                z_obj = float(s) / 100.0
            except ValueError:
                print("    a number, please")
                continue
            s = input("  range in cm from the FRONT of the tank: ").strip()
            try:
                r_front = float(s) / 100.0
            except ValueError:
                print("    a number, please")
                continue
            # the sensor is 0.09 m ahead of the chassis centre, and the
            # chassis front is half the bare body ahead of that centre
            r_sensor = r_front + (0.5 * 0.2700 - FAN.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M
                                  if hasattr(FAN, "LIDAR_AHEAD_OF_CHASSIS_CENTRE_M")
                                  else 0.5 * 0.2700 - 0.09)
            input("  press Enter when the object is placed and you are clear: ")
            state["pts"] = []
            pts = collect(node, state, a.seconds)
            x0, y0, yaw = state["pose"]
            sx = x0 + FAN.SENSOR_FORWARD_OFFSET_M * math.cos(yaw)
            sy = y0 + FAN.SENSOR_FORWARD_OFFSET_M * math.sin(yaw)

            near = []
            for (px, py, pz) in pts:
                dx, dy = px - sx, py - sy
                rr = math.hypot(dx, dy)
                if rr > 1.2 or rr < 0.02:
                    continue
                b = math.atan2(dy, dx) - yaw
                b = (b + math.pi) % (2 * math.pi) - math.pi
                if abs(b) > half:
                    continue
                near.append((rr, pz - floor))

            in_band = [r for r, h in near if BAND_Z_MIN <= h <= BAND_Z_MAX]
            on_obj = [r for r, h in near if 0.02 <= h <= z_obj + 0.05]
            row = {
                "object_height_m": round(z_obj, 3),
                "range_from_front_m": round(r_front, 3),
                "range_from_sensor_m": round(r_sensor, 3),
                "points_in_wedge": len(near),
                "closest_any_m": round(min((r for r, _ in near), default=9.9), 3),
                "closest_in_band_m": round(min(in_band, default=9.9), 3),
                "points_on_object": len(on_obj),
                "seen": bool(len(on_obj) >= 3),
            }
            rows.append(row)
            code = FAN.SENSOR_DEAD_ZONE_M
            print(f"    {len(near)} pts in the wedge, {len(on_obj)} on the "
                  f"object, closest in band {row['closest_in_band_m']:.3f} m")
            print(f"    -> {'SEEN' if row['seen'] else 'NOT SEEN'} at "
                  f"{r_sensor:.2f} m from the sensor"
                  + ("   (the code says this is impossible: dead zone "
                     f"{code:.2f} m)" if row["seen"] and r_sensor < code else ""))
    except (KeyboardInterrupt, EOFError):
        print("\n  interrupted")

    node.destroy_node()
    rclpy.shutdown()

    if rows:
        print("\n  " + "=" * 68)
        print(f"  {'height':>8}{'range(sensor)':>15}{'seen':>7}"
              f"{'closest in band':>18}")
        print("  " + "-" * 68)
        for r in sorted(rows, key=lambda x: (-x["object_height_m"],
                                             x["range_from_sensor_m"])):
            print(f"  {r['object_height_m']:>7.2f}m{r['range_from_sensor_m']:>14.2f}m"
                  f"{('yes' if r['seen'] else 'no'):>7}"
                  f"{r['closest_in_band_m']:>17.3f}m")
        by_h = {}
        for r in rows:
            if r["seen"]:
                by_h.setdefault(r["object_height_m"], []).append(
                    r["range_from_sensor_m"])
        if len(by_h) >= 2:
            print("\n  BLIND RADIUS BY HEIGHT (closest range still seen):")
            for h in sorted(by_h, reverse=True):
                print(f"    object {h:.2f} m  ->  seen down to "
                      f"{min(by_h[h]):.2f} m")
            hs = sorted(by_h)
            if min(by_h[hs[-1]]) < min(by_h[hs[0]]) - 0.03:
                print("\n    TALLER OBJECTS ARE SEEN CLOSER IN. That is the")
                print("    tilt-plus-band geometry, not a sensor minimum")
                print("    range, and SENSOR_DEAD_ZONE_M should become a")
                print("    function of height rather than one circle.")
            else:
                print("\n    The blind radius does NOT depend on height, so it")
                print("    is a true sensor minimum range and a single "
                      "constant is honest.")
    with open(OUT, "w") as f:
        json.dump({"floor_z": round(floor, 4), "rows": rows,
                   "code_dead_zone_m": FAN.SENSOR_DEAD_ZONE_M,
                   "band": [BAND_Z_MIN, BAND_Z_MAX]}, f, indent=2)
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
