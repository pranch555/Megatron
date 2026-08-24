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

PROCEDURE, and there are THREE sweeps, in this order.

  STEP 0, TWO MINUTES, AND IT MUST COME FIRST. Is FAST-LIO's `blind` cut
  live? CLAUDE.md 11.6 records `blind: 0.3` in unilidar_l2.yaml, which
  discards returns closer than 0.30 m before they are ever published:

      ros2 param get /laser_mapping preprocess.blind

  IT CAN FAKE THE WHOLE ANSWER. A software cut RISES with object height in
  horizontal terms (0.21 m at z=0.07, 0.30 m at z=0.25) where the geometry
  FALLS (0.31 -> 0.05). They cross at z = 0.11 m, so for anything taller a
  live cut BINDS and flattens the height curve - which looks exactly like a
  true sensor minimum range and is not one. If it reads 0.3, run everything
  below on the RAW topic as well:

      --cloud-topic /unilidar/cloud     (raw, before FAST-LIO)
      --cloud-topic /cloud_registered   (the default, after it)

  The difference between those two runs IS the `blind` measurement, free.

  STEP 1, HEIGHT. Sweep at least two heights dead ahead - something tall
  (a box, 20 cm+) and something short (a book lying flat, 5 cm).

  STEP 2, BEARING, AND IT IS THE DECISIVE ONE. Take ONE object at ONE height
  and place it at 0, 90 and 180 degrees. Nothing in this project has ever
  varied bearing, and height alone cannot separate the two candidates:
  deck-edge occlusion and beam tilt agree dead ahead and differ FIVEFOLD
  astern.

WHAT EACH OUTCOME MEANS

  visible right up close at every       the dead zone is not real and
  height and bearing                     SENSOR_DEAD_ZONE_M is pure loss

  falls with height AND rises with      SELF-OCCLUSION by the tank's own
  bearing as 1.0 / 2.1 / 5.0            deck edge. The rear is WORSE than
                                         0.36, not better. Do not lower the
                                         constant as a circle. The physical
                                         fix is a ~30 mm standoff under the
                                         LiDAR, which halves every blind
                                         radius at every bearing at once.

  falls with height, SAME at every      beam tilt plus the z-band. One
  bearing                                height curve suffices, rear is not
                                         special.

  flat in height, sitting at            SUSPECT A LIVE `blind` FIRST. Re-run
  0.21 - 0.30 m                          on /unilidar/cloud before believing
                                         it is the sensor.

  flat in height, well under 0.20 m     a true sensor minimum range, and a
                                         single constant is honest.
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
import numpy as np                                          # noqa: E402
import sensor_fan as FAN                                    # noqa: E402
from ray_extractor import BAND_Z_MAX, BAND_Z_MIN            # noqa: E402
from sensor_geom import load_level_rotation                 # noqa: E402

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

    # LEVEL THE CLOUD. FAST-LIO does not gravity-align its world frame -
    # IMU_Processing.hpp has the alignment commented out - so odom +Z carries
    # the sensor's 29.719 deg mount tilt and a point 0.30 m above the floor
    # reports at 1.25 m (CLAUDE.md 11.3, the first of the silent killers).
    # control_node_v2.py:200 does `pts @ self.R.T` on every scan for exactly
    # this reason. The first version of this script did not, so every height
    # AND every horizontal range it reported was in the tilted frame: the
    # floor came out at -0.007 m on one run and +0.046 m on the next, and at
    # these ranges the tilt moves the apparent horizontal distance by over
    # 10 cm. Measuring a 0.15 m boundary in a frame with 0.12 m of tilt error
    # in it is measuring nothing.
    R = load_level_rotation()
    print(f"  level rotation loaded, applying it to every scan")

    def cb_cloud(msg):
        raw = [(float(p[0]), float(p[1]), float(p[2]))
               for p in pc2.read_points(msg, field_names=("x", "y", "z"),
                                        skip_nans=True)]
        if not raw:
            return
        lev = np.asarray(raw, dtype=np.float64) @ R.T
        state["pts"].extend(map(tuple, lev))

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
    # SANITY: after levelling, the floor must sit about one sensor height
    # BELOW the origin, because /cloud_registered is expressed about the
    # sensor's start pose. A floor near zero means the levelling did not
    # happen - which is exactly what the un-rotated first version produced
    # (-0.007 m on one run, +0.046 m on the next, from the same floor).
    expect_lo, expect_hi = -0.40, -0.12
    if not (expect_lo <= floor <= expect_hi):
        print(f"\n  {'!' * 66}")
        print(f"  THE FLOOR IS AT {floor:+.3f} m AND IT SHOULD BE NEAR "
              f"-0.25 m.")
        print("  The cloud does not look levelled, so every height and every")
        print("  horizontal range below is in a frame tilted by ~30 deg - at")
        print("  these ranges that is over 10 cm of error, which is most of")
        print("  what is being measured. Check tank_level_calib.json and that")
        print("  the tank is on a flat floor, and re-run.")
        print(f"  {'!' * 66}\n")
        if input("  continue anyway? [y/N]: ").strip().lower() != "y":
            node.destroy_node()
            rclpy.shutdown()
            return 1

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
            s = input("  bearing: 0 = ahead, 90 = left flank, 180 = behind "
                      "[0]: ").strip()
            try:
                psi = float(s) if s else 0.0
            except ValueError:
                print("    a number, please")
                continue
            s = input(f"  range in cm from the tank's "
                      f"{'FRONT' if abs(psi) < 45 else 'nearest EDGE'}: ").strip()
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
                db = (b - math.radians(psi) + math.pi) % (2*math.pi) - math.pi
                if abs(db) > half:
                    continue
                near.append((rr, pz - floor))

            in_band = [r for r, h in near if BAND_Z_MIN <= h <= BAND_Z_MAX]
            # ON THE OBJECT means at the object's RANGE as well as its
            # height. The first version of this checked height only, so it
            # counted the floor and the far wall and reported "SEEN" for
            # every placement including ones where the nearest in-band return
            # was half a metre away. A detection test that cannot fail is not
            # a test.
            tol = max(0.06, 0.25 * r_sensor)
            on_obj = [r for r, h in near
                      if abs(r - r_sensor) <= tol and 0.02 <= h <= z_obj + 0.05]
            row = {
                "bearing_deg": round(psi, 1),
                "object_height_m": round(z_obj, 3),
                "range_from_front_m": round(r_front, 3),
                "range_from_sensor_m": round(r_sensor, 3),
                "points_in_wedge": len(near),
                "closest_any_m": round(min((r for r, _ in near), default=9.9), 3),
                "closest_in_band_m": round(min(in_band, default=9.9), 3),
                "points_on_object": len(on_obj),
                "range_tol_m": round(tol, 3),
                "seen": bool(len(on_obj) >= 3),
            }
            rows.append(row)
            code = FAN.SENSOR_DEAD_ZONE_M
            print(f"    {len(near)} pts in the wedge, {len(on_obj)} within "
                  f"+-{tol:.2f} m of {r_sensor:.2f} m AND at the object's "
                  f"height")
            print(f"    closest IN-BAND return anywhere in the wedge: "
                  f"{row['closest_in_band_m']:.3f} m")
            print(f"    -> {'SEEN' if row['seen'] else 'NOT SEEN'} at "
                  f"{r_sensor:.2f} m from the sensor"
                  + ("   (the code calls this impossible: dead zone "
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
        by_h, by_b = {}, {}
        for r in rows:
            if r["seen"]:
                by_h.setdefault(r["object_height_m"], []).append(
                    r["range_from_sensor_m"])
                # KEYED ON (height, bearing). Comparing bearings across
                # DIFFERENT object heights is meaningless - height moves the
                # blind radius by 6x on its own, which would swamp the 5x the
                # bearing test is looking for. An earlier version did exactly
                # that and reported a clean deck-edge dataset as ambiguous.
                by_b.setdefault((r["object_height_m"],
                                 r.get("bearing_deg", 0.0)), []).append(
                    r["range_from_sensor_m"])

        # REFUSE TO CONCLUDE FROM A SWEEP THAT DID NOT SWEEP. Every verdict
        # below reads "the closest range at which it was still seen", which
        # is only meaningful if several ranges were tried and some FAILED.
        # If every placement was at one range, or every placement succeeded,
        # the reported blind radius is just the smallest range anybody typed.
        ranges = sorted({r["range_from_sensor_m"] for r in rows})
        seen_any = [r for r in rows if r["seen"]]
        misses = [r for r in rows if not r["seen"]]
        bad = []
        if len(ranges) < 3:
            bad.append(f"only {len(ranges)} distinct range(s) were tried "
                       f"({', '.join('%.2f' % x for x in ranges)} m)")
        if not misses:
            bad.append("the object was SEEN at every placement, so the "
                       "boundary was never bracketed - go closer until it "
                       "disappears")
        if not seen_any:
            bad.append("the object was seen at NO placement - go further out "
                       "until it appears")
        hs = sorted({r["object_height_m"] for r in rows})
        if len(hs) >= 2 and (hs[-1] - hs[0]) < 0.06:
            bad.append(f"the heights tried ({', '.join('%.2f' % x for x in hs)}"
                       f" m) differ by only {(hs[-1]-hs[0])*100:.0f} cm; the "
                       f"geometry predicts a {(hs[-1]-hs[0])/math.tan(math.radians(29.719))*100:.0f} cm "
                       f"difference in blind radius, which is inside the noise")
        if bad:
            print("\n  " + "!" * 66)
            print("  THIS RUN CANNOT SUPPORT A VERDICT:")
            for b in bad:
                print(f"    - {b}")
            print("\n  Sweep each object at a LADDER of ranges - try 5, 10, 15,")
            print("  20, 25, 30, 40 cm from the tank - until it stops being")
            print("  seen. The number that matters is where it STOPS.")
            print("  Use two heights at least 10 cm apart: a tall box (20 cm+)")
            print("  and something flat (5 cm).")
            print("  " + "!" * 66)
            print("\n  The one number below that IS meaningful regardless is")
            print("  'closest in band' - the nearest return the sensor actually")
            print("  produced inside the sensing band, whatever was placed.")
            best = {}
            for r in rows:
                b = r.get("bearing_deg", 0.0)
                best[b] = min(best.get(b, 9.9),
                              r.get("closest_in_band_m", 9.9))
            for b in sorted(best):
                print(f"    bearing {b:>6.0f} deg  ->  {best[b]:.3f} m")
            if len(best) >= 2:
                f0 = best[min(best, key=lambda x: abs(x))]
                for b in sorted(best):
                    if b != min(best, key=lambda x: abs(x)):
                        print(f"    {b:.0f} deg is {best[b]/max(f0,1e-6):.2f}x "
                              f"the forward value (deck edge predicts "
                              f"{2.12 if abs(b-90)<45 else 5.00:.2f}x)")

        flat_h = None
        if len(by_h) >= 2 and not bad:
            print("\n  BLIND RADIUS BY HEIGHT (closest range still seen):")
            for h in sorted(by_h, reverse=True):
                print(f"    object {h:.2f} m  ->  seen down to "
                      f"{min(by_h[h]):.2f} m")
            hs = sorted(by_h)
            tall, short = min(by_h[hs[-1]]), min(by_h[hs[0]])
            flat_h = abs(tall - short) <= 0.03
            if tall < short - 0.03:
                print("\n    TALLER OBJECTS ARE SEEN CLOSER IN, so the blind")
                print("    zone is a FUNCTION OF HEIGHT, not a circle.")
                print("    SENSOR_DEAD_ZONE_M 0.36 is the worst-case corner.")
            elif flat_h:
                print("\n    The blind radius does NOT depend on height.")
                # THE TRAP. A live FAST-LIO `blind` cut RISES with object
                # height (0.21 m at z=0.07, 0.30 m at z=0.25) where the
                # geometry FALLS (0.31 -> 0.05). They cross at z = 0.11 m,
                # so for anything taller a live cut BINDS and flattens the
                # curve - which looks exactly like a sensor minimum range
                # and is not one. Never report flat as "honest" without
                # saying this.
                lo = min(min(v) for v in by_h.values())
                if 0.18 <= lo <= 0.33:
                    print("    *** BUT IT SITS AT "
                          f"{lo:.2f} m, INSIDE THE 0.21-0.30 m WINDOW A LIVE")
                    print("    FAST-LIO `blind: 0.3` WOULD PRODUCE. A software")
                    print("    cut RISES with height where geometry FALLS, so a")
                    print("    flat curve is exactly what it fakes.")
                    print("    RE-RUN ON THE RAW TOPIC BEFORE CONCLUDING:")
                    print("      --cloud-topic /unilidar/cloud")
                    print("    and check:  ros2 param get /laser_mapping "
                          "preprocess.blind")
                else:
                    print("    and it is outside the window a live `blind`")
                    print("    would produce, so this looks like a true sensor")
                    print("    minimum range.")

        # only heights that were swept at more than one bearing can say
        # anything about bearing
        hb = {}
        for (h, b), v in by_b.items():
            hb.setdefault(h, {})[b] = min(v)
        multi = {h: d for h, d in hb.items() if len(d) >= 2}
        if multi and not bad:
            RIM = {0.0: 0.045, 90.0: 0.0953, 180.0: 0.225}
            print("\n  BLIND RADIUS BY BEARING (this is the DECISIVE one):")
            e_deck = e_tilt = n = 0.0
            for h in sorted(multi, reverse=True):
                d = multi[h]
                fk = min(d, key=lambda x: abs(x))
                fwd = d[fk]
                print(f"\n    object {h:.2f} m, forward reference {fwd:.2f} m")
                print(f"    {'bearing':>9}{'seen to':>10}{'measured':>11}"
                      f"{'deck edge':>12}{'beam tilt':>12}")
                base = RIM[min(RIM, key=lambda k: abs(k - abs(fk)))]
                for b in sorted(d):
                    key = min(RIM, key=lambda k: abs(k - abs(b)))
                    m = d[b] / max(fwd, 1e-6)
                    dk = RIM[key] / base
                    print(f"    {b:>8.0f}d{d[b]:>10.2f}{m:>11.2f}"
                          f"{dk:>12.2f}{1.00:>12.2f}")
                    e_deck += abs(m - dk); e_tilt += abs(m - 1.0); n += 1
            e_deck /= max(n, 1); e_tilt /= max(n, 1)
            print(f"\n    mean error vs deck edge {e_deck:.2f}, "
                  f"vs beam tilt {e_tilt:.2f}")
            if e_deck < e_tilt * 0.6:
                print("\n    -> DECK EDGE. The blocker is the tank's own rim,")
                print("       which sensor_fan.py:118 already suspects. THE REAR")
                print("       IS WORSE THAN 0.36, NOT BETTER, so do not lower")
                print("       the constant as a circle. The physical fix is a")
                print("       ~30 mm standoff under the LiDAR: it halves every")
                print("       blind radius at every bearing at once.")
            elif e_tilt < e_deck * 0.6:
                print("\n    -> BEAM TILT, bearing independent. A single height")
                print("       curve is enough and the rear is not special.")
            else:
                print("\n    -> AMBIGUOUS. Neither profile fits. Sweep more")
                print("       bearings at ONE height, or the deck carries a")
                print("       taller occluder in one azimuth (Jetson, battery,")
                print("       wiring) and the rim is not the clean rectangle")
                print("       both models assume. Look at the tank.")
        elif len(by_h) >= 2 and not bad:
            print("\n  NO BEARING SWEEP WAS RUN, so this cannot yet tell deck-edge")
            print("  occlusion from beam tilt. They agree dead ahead and differ")
            print("  5-fold astern. Re-run with bearings 0, 90 and 180.")

    with open(OUT, "w") as f:
        json.dump({"floor_z": round(floor, 4), "rows": rows,
                   "code_dead_zone_m": FAN.SENSOR_DEAD_ZONE_M,
                   "band": [BAND_Z_MIN, BAND_Z_MAX]}, f, indent=2)
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
