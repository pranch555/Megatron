"""Near cells the Mid-360 painted from something that LEFT must be forgotten.

2026-11-09 (CLAUDE.md 48): parked 1.7 m from a wall after goal 2, the AMR had
returns 0.22-0.32 m dead ahead from 46 s to past 178 s, and the planner
refused every goal for three minutes as "no route - it is walled off". The
cause: a bearing could only forget a near cell when it had an IN-BAND return
beyond it, and the Mid-360 looks down, so its highest beam dead ahead leaves
the band at 1.66 m. Nothing standing within 1.66 m, nothing to forget with.
ray_extractor_v2.FLOOR_FADE_FRAC lets a FLOOR return be that evidence.

Every group runs the REAL OccupancyGridV2, WorldMap and planner on a
synthetic Mid-360 scan built from sim/mid360_view's measured top-of-view
slope and the sensor's 59 deg vertical field. FLOOR_FADE_FRAC 0 is the old
behaviour, so each group shows the fault exists and is gone, both directions.
"""
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                     # noqa: E402

import ray_extractor_v2 as RX                          # noqa: E402
from ray_extractor_v2 import OccupancyGridV2          # noqa: E402
from sensor_fan import SENSOR_FORWARD_OFFSET_M as OFF  # noqa: E402
from sim import mid360_view as MV                      # noqa: E402
from world_map import OCCUPIED_AT as WORLD_OCC, WorldMap  # noqa: E402
import world_planner as wp                             # noqa: E402

FIX = RX.FLOOR_FADE_FRAC
H = MV.LIDAR_HEIGHT_M
AZ = np.radians(np.arange(-180.0, 180.0, 1.0))
fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def scan(robot, walls, cyls, rng):
    """One synthetic Mid-360 scan on this AMR, levelled, floor at z = 0.

    Per azimuth 20 beams from the measured top of the view down through the
    sensor's 59 deg, cast at the floor, full-height wall segments and
    vertical cylinders (cx, cy, radius, height); 1 cm of noise per axis."""
    x0, y0, yaw = robot
    sx, sy = x0 + OFF * math.cos(yaw), y0 + OFF * math.sin(yaw)
    pts = []
    for a in AZ:
        dep0 = math.atan(np.interp(abs(math.degrees(a)), MV.BEARINGS_DEG,
                                   MV.TOP_SLOPE))
        ca, sa = math.cos(yaw + a), math.sin(yaw + a)
        for k in range(20):
            dep = dep0 + math.radians(59.0) * (k + rng.random()) / 20.0
            ch, dz = math.cos(dep), -math.sin(dep)
            dx, dy = ch * ca, ch * sa
            best = 10.0
            if dz < 0:
                best = min(best, H / -dz)
            for (ax, ay, bx, by) in walls:
                ex, ey = bx - ax, by - ay
                den = dx * ey - dy * ex
                if abs(den) > 1e-12:
                    t = ((ax - sx) * ey - (ay - sy) * ex) / den
                    u = ((ax - sx) * dy - (ay - sy) * dx) / den
                    if t > 0 and 0 <= u <= 1:
                        best = min(best, t)
            for (cx, cy, r, hgt) in cyls:
                fx, fy = sx - cx, sy - cy
                A = dx * dx + dy * dy
                B = 2 * (fx * dx + fy * dy)
                C = fx * fx + fy * fy - r * r
                disc = B * B - 4 * A * C
                if disc >= 0:
                    t = (-B - math.sqrt(disc)) / (2 * A)
                    if t > 0 and 0 <= H + t * dz <= hgt:
                        best = min(best, t)
            pts.append((sx + best * dx + rng.gauss(0, 0.01),
                        sy + best * dy + rng.gauss(0, 0.01),
                        H + best * dz + rng.gauss(0, 0.01)))
    return np.asarray(pts, np.float32)


def room(x0, x1, y0, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1),
            (x0, y1, x0, y0)]


LEGS = [(OFF + 0.30, 0.05, 0.05, 0.9), (OFF + 0.30, -0.05, 0.05, 0.9)]
AHEAD_X = OFF + np.arange(0.12, 0.40, 0.025)
AHEAD_Y = np.arange(-0.15, 0.16, 0.025)


def peak(g, w):
    """Highest hit count in front of the AMR, live grid and planner's map."""
    gx, gy = np.meshgrid(AHEAD_X, AHEAD_Y)
    ix, iy, ok = g._cells(gx.ravel(), gy.ravel())
    grid = float(g.grid[iy[ok], ix[ok]].max())
    world = max(float(w.hits[w.world_to_cell(a, b)[1], w.world_to_cell(a, b)[0]])
                for a, b in zip(gx.ravel(), gy.ravel()))
    return grid, world


def approach_and_park(g, w, walls, rng):
    """1 m in at 0.25 m/s, so the parking spot's surroundings were OBSERVED
    from outside the 0.36 m dead zone, as they were on the drive."""
    for k in range(40):
        rb = (-1.0 + k * 0.025, 0.0, 0.0)
        g.update(scan(rb, walls, [], rng), rb[:2], 0.0)
        w.integrate_grid(g, rb[:2])


def person_then(frac, wall_ahead, stays=False, seconds=10, seed=0):
    """A person stands 0.30 m ahead for 3 s, then leaves (or stays).
    Returns {seconds after: (grid peak, planner's map peak)}."""
    RX.FLOOR_FADE_FRAC = frac
    rng = random.Random(seed)
    walls = room(-2.5, OFF + wall_ahead, -1.5, 1.5)
    g, w = OccupancyGridV2(), WorldMap()
    approach_and_park(g, w, walls, rng)
    for _ in range(30):
        g.update(scan((0, 0, 0), walls, LEGS, rng), (0, 0), 0.0)
        w.integrate_grid(g, (0, 0))
    out = {}
    for k in range(seconds * 10):
        g.update(scan((0, 0, 0), walls, LEGS if stays else [], rng), (0, 0), 0.0)
        w.integrate_grid(g, (0, 0))
        if (k + 1) % 10 == 0:
            out[(k + 1) // 10] = peak(g, w)
    return out


try:
    print("== 1. a person who stood 0.30 m ahead and LEFT ==")
    old = person_then(0.0, 1.70)
    new = person_then(FIX, 1.70)
    ctl = person_then(0.0, 1.20)
    check("the fault: wall 1.70 m ahead, old rule, still a full obstacle in the "
          "planner's map 10 s later", old[10][1] >= WORLD_OCC,
          f"planner's map {old[10][1]:.2f}, live grid {old[10][0]:.2f}")
    check("the control: wall 1.20 m ahead, old rule, gone within 5 s",
          ctl[5][1] < WORLD_OCC and ctl[5][0] < RX.OCCUPIED_AT,
          f"{ctl[5]}: the fault is the missing in-band anchor, nothing else")
    check("the fix: wall 1.70 m ahead, gone within 5 s, like the control",
          new[5][1] < WORLD_OCC and new[5][0] < RX.OCCUPIED_AT, f"{new[5]}")

    print("\n== 2. a person who STAYS is never forgotten ==")
    stay = person_then(FIX, 1.70, stays=True)
    check("10 s on, still occupied in both maps",
          min(v[0] for v in stay.values()) >= RX.OCCUPIED_AT
          and min(v[1] for v in stay.values()) >= WORLD_OCC, f"{stay[10]}")

    print("\n== 3. real obstacles the beams only sometimes hit are not lost ==")
    for frac in (0.0, FIX):
        RX.FLOOR_FADE_FRAC = frac
        rng = random.Random(1)
        walls = room(-2.5, OFF + 1.70, -1.5, 1.5)
        cyls = [(OFF + 0.60, 0.0, 0.08, 0.10),      # a 10 cm box
                (OFF + 1.20, 0.30, 0.015, 0.75)]    # a 3 cm pole
        g = OccupancyGridV2()
        lows = {"box": 9.9, "pole": 9.9}
        for k in range(150):
            g.update(scan((0, 0, 0), walls, cyls, rng), (0, 0), 0.0)
            if k < 30:
                continue
            for name, (x, y) in (("box", (OFF + 0.52, 0.0)),
                                 ("pole", (OFF + 1.19, 0.30))):
                xs = np.arange(x - 0.06, x + 0.061, 0.02)
                ys = np.arange(y - 0.06, y + 0.061, 0.02)
                gx, gy = np.meshgrid(xs, ys)
                ix, iy, ok = g._cells(gx.ravel(), gy.ravel())
                lows[name] = min(lows[name], float(g.grid[iy[ok], ix[ok]].max()))
        tag = "old rule" if frac == 0.0 else "with the fix"
        check(f"{tag}: a 10 cm box and a 3 cm pole stay occupied on every scan",
              min(lows.values()) >= RX.OCCUPIED_AT, f"lowest {lows}")

    print("\n== 4. the drive's refusal, reproduced: a 0.8 m corridor ==")
    for frac, want in ((0.0, "REFUSED"), (FIX, "ROUTED")):
        RX.FLOOR_FADE_FRAC = frac
        rng = random.Random(2)
        walls = room(-2.5, OFF + 1.70, -0.40, 0.40)
        g, w = OccupancyGridV2(), WorldMap()
        approach_and_park(g, w, walls, rng)
        legs = [(OFF + 0.40, 0.05, 0.05, 0.9), (OFF + 0.40, -0.05, 0.05, 0.9)]
        for _ in range(30):
            g.update(scan((0, 0, 0), walls, legs, rng), (0, 0), 0.0)
            w.integrate_grid(g, (0, 0))
        at = {}
        for k in range(100):
            g.update(scan((0, 0, 0), walls, [], rng), (0, 0), 0.0)
            w.integrate_grid(g, (0, 0))
            if k + 1 in (50, 100):
                at[(k + 1) // 10] = wp.plan_to(w, (0.0, 0.0), (OFF + 1.20, 0.0))
        if want == "REFUSED":
            check("old rule: 10 s after the person left, 'walled off'",
                  not at[10].ok and "walled off" in at[10].reason,
                  at[10].reason or f"routed {at[10].geodesic_m:.2f} m")
        else:
            check("with the fix: routed within 5 s",
                  at[5].ok, at[5].reason or f"{at[5].geodesic_m:.2f} m")

    print("\n== 5. it only lets cells be FORGOTTEN, it never calls space free ==")
    masks = []
    for frac in (0.0, FIX):
        RX.FLOOR_FADE_FRAC = frac
        rng = random.Random(3)
        walls = room(-2.5, OFF + 1.70, -1.5, 1.5)
        g = OccupancyGridV2()
        for _ in range(40):
            g.update(scan((0, 0, 0), walls, LEGS, rng), (0, 0), 0.0)
        masks.append(g.observed.copy())
    check("`observed` is identical with and without it", np.array_equal(*masks),
          f"{int((masks[0] != masks[1]).sum())} cells differ")

    print("\n== 6. the rule itself, on hand-placed returns ==")
    RX.FLOOR_FADE_FRAC = FIX
    g = OccupancyGridV2()

    def along(deg, r, n=12):
        a = math.radians(deg)
        return [(OFF + r * math.cos(a) + 0.01 * k, r * math.sin(a), 0.0)
                for k in range(n)]
    pts = np.asarray(
        [(OFF + 0.60, 0.0, 0.20)]                  # dead ahead: a box at 0.6 m
        + along(0.0, 2.0)                          # and floor beyond it
        + along(30.0, 2.0),                        # 30 deg left: floor only
        np.float32)
    seen, fade = g._visibility(pts, (0.0, 0.0), 0.0)

    def cell(mask, deg, r):
        a = math.radians(deg)
        ix, iy, ok = g._cells(np.array([OFF + r * math.cos(a)]),
                              np.array([r * math.sin(a)]))
        return bool(ok[0]) and bool(mask[iy[0], ix[0]])
    check("a bearing with an in-band return forgets nothing past it",
          cell(fade, 0.0, 0.40) and not cell(fade, 0.0, 1.00),
          "the box at 0.6 m keeps the old rule; the floor at 2 m adds nothing")
    check("a bearing with only floor forgets up to 0.8 of the floor range",
          cell(fade, 30.0, 1.00) and cell(fade, 30.0, 1.50)
          and not cell(fade, 30.0, 1.75), f"floor at 2.0 m, FRAC {FIX}")
    check("and calls none of it free", not cell(seen, 30.0, 1.00)
          and not cell(seen, 30.0, 0.40))
finally:
    RX.FLOOR_FADE_FRAC = FIX

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
