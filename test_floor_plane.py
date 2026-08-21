"""test_floor_plane.py - the floor tracker, including the cluttered-floor case.

The question this suite exists to answer: the tank will be driving in rooms
with a lot of things lying on the floor. Does measuring the floor from the
cloud still work when most of the floor is covered?

    python3 test_floor_plane.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_plane import FloorPlane, MIN_PATCHES    # noqa: E402

FAILED = []
H = 0.249                      # measured LiDAR height above the floor
TILT = math.radians(32.0)      # the mount, which is fixed and stays


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def scan(cover=0.0, tilt_err_deg=0.0, walled_in=False, n=220, seed=0):
    """Simulate the tilted L2 looking at a floor with objects on it.

    `cover` scales how many objects are strewn about. `walled_in` puts a solid
    ring at 0.35 m so no floor is visible at all. Returns SENSOR-frame points.
    """
    rng = np.random.default_rng(seed)
    k = int(cover * 90)
    objs = [(rng.uniform(-3, 3), rng.uniform(-3, 3),
             rng.uniform(0.15, 0.45), rng.uniform(0.20, 0.60)) for _ in range(k)]
    o = np.array([0.0, 0.0, H])
    c0, s0 = math.cos(-TILT), math.sin(-TILT)
    el = np.radians(np.linspace(-45, 45, n))
    az = np.radians(np.linspace(-100, 100, n))
    pts = []
    for e in el:
        for a in az:
            d = np.array([math.cos(e) * math.cos(a),
                          math.cos(e) * math.sin(a), math.sin(e)])
            d = np.array([c0 * d[0] + s0 * d[2], d[1], -s0 * d[0] + c0 * d[2]])
            best = None
            if walled_in:
                # a solid cylinder at 0.35 m: nothing beyond it is visible
                hor = math.hypot(d[0], d[1])
                if hor > 1e-6:
                    t = 0.35 / hor
                    p = o + d * t
                    if 0.0 < p[2] < 1.2:
                        best = (t, p)
            if d[2] < -1e-4:
                t = (0 - o[2]) / d[2]
                p = o + d * t
                if t > 0.05 and abs(p[0]) < 5 and abs(p[1]) < 5:
                    if best is None or t < best[0]:
                        best = (t, p)
                for (ox, oy, r, hh) in objs:
                    t2 = (hh - o[2]) / d[2]
                    p2 = o + d * t2
                    if (t2 > 0.05 and (p2[0] - ox) ** 2 + (p2[1] - oy) ** 2 < r * r
                            and (best is None or t2 < best[0])):
                        best = (t2, p2)
            if best is not None:
                pts.append(best[1] - o)
    p = np.array(pts, dtype=np.float32)
    if tilt_err_deg and len(p):
        th = math.radians(tilt_err_deg)
        c, s = math.cos(th), math.sin(th)
        p = p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32).T
    return p


print("=" * 74)
print("floor_plane.py - measuring the floor instead of asserting it")
print("=" * 74)

print("\n1. A CLEAN FLOOR")
f = FloorPlane()
ok = f.update(scan(0.0), (0.0, 0.0))
check("fits at all", ok and f.ready)
check("gets the height right", abs(f.floor_z_at(0, 0) + H) < 0.01,
      f"{f.floor_z_at(0, 0):+.4f} m, true {-H:+.3f} m")
check("reports the floor as level", f.residual_tilt_deg() < 0.5,
      f"{f.residual_tilt_deg():.2f} deg")

print("\n2. THINGS ALL OVER THE FLOOR")
print("   objects on the floor can only push a return UP, never down, so the")
print("   lowest return in each 0.25 m patch is still the floor.")
worst = 0.0
for cover in (0.2, 0.4, 0.6, 0.8, 0.9, 0.95):
    fc = FloorPlane()
    good = fc.update(scan(cover, seed=int(cover * 100)), (0.0, 0.0))
    err = abs(fc.floor_z_at(0, 0) + H) if good else float("inf")
    worst = max(worst, err)
    check(f"{int(cover * 100):2d}% of the floor covered",
          good and err < 0.02,
          f"floor off by {err * 1000:.1f} mm, "
          f"{fc.n_patches} patches, confidence {fc.confidence() * 100:.0f}%")
check("worst case across all clutter levels stays under 2 cm",
      worst < 0.02, f"{worst * 1000:.1f} mm")

print("\n3. THE BUG THAT ACTUALLY BIT: A STALE TILT CALIBRATION")
print("   4 degrees of residual tilt moves a point 3 m away by 21 cm,")
print("   against a sensing band only 28 cm tall.")
for cover in (0.0, 0.4, 0.8):
    ft = FloorPlane()
    good = ft.update(scan(cover, tilt_err_deg=4.0, seed=7), (0.0, 0.0))
    err = abs(ft.floor_z_at(0, 0) + H) if good else float("inf")
    check(f"absorbs it with {int(cover * 100):2d}% clutter",
          good and err < 0.02 and abs(ft.residual_tilt_deg() - 4.0) < 0.6,
          f"floor off by {err * 1000:.1f} mm, recovered "
          f"{ft.residual_tilt_deg():.2f} deg of tilt")

print("\n4. IT REFUSES RATHER THAN GUESSES")
fw = FloorPlane()
fw.update(scan(0.0), (0.0, 0.0))
before = fw.floor_z_at(0, 0)
good = fw.update(scan(walled_in=True), (0.0, 0.0))
check("boxed in with no floor visible, it declines to refit",
      (not good) or abs(fw.floor_z_at(0, 0) - before) < 0.02,
      "held the previous plane" if not good else "refit but stayed put")
check("and it never fits from nothing", not FloorPlane().update(
      np.zeros((0, 3), dtype=np.float32), (0.0, 0.0)))
check("a handful of points is not enough",
      not FloorPlane().update(
          np.random.default_rng(0).normal(size=(MIN_PATCHES - 4, 3)).astype(np.float32),
          (0.0, 0.0)))

print("\n5. IT STAYS STEADY WHILE DRIVING")
fs = FloorPlane()
vals = []
for i in range(25):
    fs.update(scan(0.5, seed=i), (0.0, 0.0))
    vals.append(fs.floor_z_at(0, 0))
spread = max(vals[5:]) - min(vals[5:])
check("the estimate does not jitter scan to scan",
      spread < 0.01, f"spread {spread * 1000:.2f} mm over 20 scans at 50% clutter")

# 6. THE CEILING AND THE MIRROR, 2026-08-19. A glossy surface forges support
#    BELOW the floor (59% of the cloud, measured); the ceiling is a real
#    plane with real support far ABOVE it, and a naive prefer-the-highest
#    rule locked onto it in the first live test. The sensor-height anchor
#    must reject both, because the mount is rigid and the floor is always
#    LIDAR_HEIGHT_M below the sensor.
print()
print("6. MIRROR GHOSTS BELOW, CEILING ABOVE, ANCHOR ON")
from floor_plane import LIDAR_HEIGHT_M

def plane_patches(z, n, seed, spread=2.8):
    r = np.random.default_rng(seed)
    xy = r.uniform(-spread, spread, (n, 2))
    zz = z + r.normal(0.0, 0.015, n)
    return np.column_stack([xy, zz]).astype(np.float32)

SENSOR_Z = 0.0
FLOOR_Z = SENSOR_Z - LIDAR_HEIGHT_M

f6 = FloorPlane()
for k in range(12):
    pts = np.vstack([
        plane_patches(FLOOR_Z, 90, 10 + k),          # the real floor
        plane_patches(2.55, 240, 50 + k),            # the CEILING, outvoting
        plane_patches(FLOOR_Z - 0.45, 120, 90 + k),  # mirror ghost layer
    ])
    f6.update(pts, (0.0, 0.0), sensor_z=SENSOR_Z)
check("outvoted 4:1 above and below, it still finds the floor",
      f6.ready and abs(f6.floor_z_at(0, 0) - FLOOR_Z) < 0.05,
      f"z0 {f6.floor_z_at(0, 0):+.3f} vs true {FLOOR_Z:+.3f}")

f7 = FloorPlane()
for k in range(8):
    f7.update(plane_patches(FLOOR_Z, 150, 200 + k), (0.0, 0.0),
              sensor_z=SENSOR_Z)
z_before = f7.floor_z_at(0, 0)
for k in range(30):                                   # mirror episode begins
    pts = np.vstack([plane_patches(FLOOR_Z, 40, 300 + k),
                     plane_patches(FLOOR_Z - 0.30, 200, 400 + k)])
    f7.update(pts, (0.0, 0.0), sensor_z=SENSOR_Z)
check("a 5:1 ghost episode cannot drag a held plane",
      abs(f7.floor_z_at(0, 0) - z_before) < 0.02,
      f"moved {1000 * abs(f7.floor_z_at(0, 0) - z_before):.1f} mm in 30 scans")


print("\n" + "=" * 74)
if FAILED:
    print(f"FAILED: {len(FAILED)} check(s)")
    for x in FAILED:
        print(f"  - {x}")
    raise SystemExit(1)
print("ALL CHECKS PASSED")
