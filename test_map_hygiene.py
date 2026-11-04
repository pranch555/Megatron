"""test_map_hygiene.py - the map must not lie, in either direction.

Regression tests for the 2026-08-19 live findings, where the occupancy
pipeline turned transient noise into permanent walls:

  - one dense scan cleared OCCUPIED_AT on its own (bincount counted points,
    44% of touched cells crossed the threshold in a single sweep)
  - single stray returns never expired in sectors the sensor did not revisit,
    so close-range scatter walled in a STATIONARY robot (nearest "obstacle"
    marched 0.57 m -> 0.15 m in 30 s on a cleared map)
  - the world map cleared 10x slower than it painted, so every transient
    error became permanent geometry and the planner reported no_route

Run with any python3 that has numpy:

    /mnt/ssd/tank_venv/bin/python /mnt/ssd/Megatron/test_map_hygiene.py
"""

import sensor_fan as FAN
import math
import sys

import numpy as np

from ray_extractor import INTEGRATE_MAX_M, OCCUPIED_AT
from ray_extractor_v2 import OccupancyGridV2
from world_map import WorldMap

FAILURES = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"  {tag}  {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def wall_points(x=2.025, y0=-1.0, y1=1.0, z=0.2, step=0.02):
    """A dense wall face: what a real surface looks like to the L2."""
    ys = np.arange(y0, y1, step, dtype=np.float32)
    return np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], axis=1)


def scatter_points(rng, n, r0=0.25, r1=0.75):
    """Random close-range scatter, heavier than the measured 1-2.5 pts/scan."""
    r = rng.uniform(r0, r1, n)
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    z = rng.uniform(0.08, 0.34, n)
    return np.stack([r * np.cos(th), r * np.sin(th), z], axis=1).astype(np.float32)


def ray0(grid):
    d, v = grid.extract_rays_v2((0.0, 0.0), 0.0)
    return float(d[0]), bool(v[0]), d


def occupied_within(grid, radius):
    """Occupied cells within `radius` m of the robot at the origin."""
    occ = grid.occupied_mask()
    iy, ix = np.nonzero(occ)
    if len(ix) == 0:
        return 0
    ox, oy = grid.origin
    cx = ox + (ix + 0.5) * grid.res
    cy = oy + (iy + 0.5) * grid.res
    return int(np.sum(np.hypot(cx, cy) <= radius))


print("== 1. a real wall confirms fast and reads at the right distance ==")
g = OccupancyGridV2()
for k in range(4):
    g.update(wall_points(), (0.0, 0.0), 0.0)
d0, valid0, _ = ray0(g)
# Rays are cast from the sensor, so the wall reads short by its offset.
_expect = 2.0 - FAN.SENSOR_FORWARD_OFFSET_M
check("wall occupied within 4 scans", abs(d0 - _expect) <= 0.06, f"ray0={d0:.2f}, expected {_expect:.2f}")
check("wall ray is valid", valid0)

print("== 2. THE ENTOMBMENT: stationary robot + scatter must stay free ==")
g = OccupancyGridV2()
rng = np.random.default_rng(0)
worst = 3.0
stray_scans = 0
stray_run = 0
worst_run = 0
for k in range(400):
    pts = np.concatenate([wall_points(), scatter_points(rng, 5)])
    g.update(pts, (0.0, 0.0), 0.0)
    dmin = float(ray0(g)[2].min())
    worst = min(worst, dmin)
    # grid-level stray accounting (ray-independent: a thin stray can sit
    # BETWEEN rays and a ray-only check passes by luck)
    occ_s = g.occupied_mask()
    iy_s, ix_s = np.nonzero(occ_s)
    ox_s, oy_s = g.origin
    wx_s = ox_s + (ix_s + 0.5) * g.res
    if len(ix_s) and bool(np.any(~((wx_s >= 1.9) & (wx_s <= 2.15)))):
        stray_scans += 1
        stray_run += 1
        worst_run = max(worst_run, stray_run)
    else:
        stray_run = 0
near = occupied_within(g, 1.0)
check("no occupied cell within 1.0 m over 400 scans", near == 0, f"{near} cells")
# The documented contract (ray_extractor.py): watched strays ESSENTIALLY
# never confirm. A rare 2-scan transient is inside the tuned rules; what
# must never happen is a stray inside the safety stop, a persistent stray,
# or strays becoming common - that is the ratchet this file guards against.
check("nearest ray never entered the 0.25 m safety stop", worst >= 0.25,
      f"worst={worst:.2f}")
check("stray confirmations are rare (under 2% of scans)",
      stray_scans <= 8, f"{stray_scans}/400 scans")
check("no stray survives more than 3 consecutive scans", worst_run <= 3,
      f"longest run {worst_run}")
occ = g.occupied_mask()
iy, ix = np.nonzero(occ)
ox, oy = g.origin
wx = ox + (ix + 0.5) * g.res
onwall = (wx >= 1.9) & (wx <= 2.15)
check("every occupied cell is on the wall", bool(np.all(onwall)),
      f"{int((~onwall).sum())} strays of {len(ix)}")

print("== 3. THE FLASHBANG FRAME: one dense burst must not paint ==")
g = OccupancyGridV2()
for k in range(3):
    g.update(wall_points(), (0.0, 0.0), 0.0)
burst = np.concatenate([
    wall_points(),
    np.tile(np.array([[0.52, 0.02, 0.2]], dtype=np.float32), (40, 1)),
])
g.update(burst, (0.0, 0.0), 0.0)                  # 40 points, one cell
d_after_burst = ray0(g)[0]
for k in range(9):
    g.update(wall_points(), (0.0, 0.0), 0.0)
d_final = ray0(g)[0]
check("burst cell never became a wall", d_after_burst > 1.8 and d_final > 1.8,
      f"after={d_after_burst:.2f} final={d_final:.2f}")

print("== 4. the near field is NOT blinded: a real box at 0.45 m ==")
# 4 scans, not 3: the 0.98 seen-decay shaves each vote (1 -> 1.98 -> 2.94,
# just under OCCUPIED_AT 3.0). 0.33 s at 12 Hz; at 0.31 m/s top speed that is
# 10 cm of travel against a 0.25 m stop distance.
g = OccupancyGridV2()
ys = np.arange(-0.15, 0.15, 0.012, dtype=np.float32)
box = np.stack([np.full_like(ys, 0.47), ys, np.full_like(ys, 0.15)], axis=1)
hits_at = None
for k in range(6):
    g.update(box, (0.0, 0.0), 0.0)
    d, _, _ = ray0(g)
    if d <= 0.55 and hits_at is None:
        hits_at = k + 1
check("box detected within 4 scans (0.33 s)", hits_at is not None
      and hits_at <= 4, f"scan {hits_at}")

print("== 5. a person walks through and the map heals ==")
g = OccupancyGridV2()
w = WorldMap()
th = np.random.default_rng(1)
person = lambda: np.concatenate([
    wall_points(),
    np.stack([1.5 + th.uniform(-0.08, 0.08, 50),
              th.uniform(-0.08, 0.08, 50),
              th.uniform(0.10, 0.30, 50)], axis=1).astype(np.float32)])
for k in range(24):                                # ~2 s standing there
    g.update(person(), (0.0, 0.0), 0.0)
    w.integrate_grid(g, (0.0, 0.0))
d_present = ray0(g)[0]
check("person IS an obstacle while present", d_present <= 1.6,
      f"ray0={d_present:.2f}")
gone_at = None
for k in range(70):                                # person leaves
    g.update(wall_points(), (0.0, 0.0), 0.0)
    w.integrate_grid(g, (0.0, 0.0))
    if gone_at is None and ray0(g)[0] > 1.8:
        gone_at = k + 1
check("rolling grid heals within 55 scans (~4.5 s)", gone_at is not None
      and gone_at <= 55, f"healed at scan {gone_at}")
codes = w.codes()
pix = int((1.5 - w.origin_x) / w.res) if hasattr(w, "origin_x") else None
spec = w.grid_spec()
px = int((1.5 - spec["origin_x"]) / spec["res"])
py = int((0.0 - spec["origin_y"]) / spec["res"])
patch = codes[py - 3:py + 4, px - 3:px + 4]
check("world map forgot the person", not np.any(patch == 2),
      f"{int((patch == 2).sum())} cells still walls")
wx = int((2.025 - spec["origin_x"]) / spec["res"])
wallcol = codes[py - 3:py + 4, wx - 1:wx + 2]
check("world map kept the wall", bool(np.any(wallcol == 2)))

print("== 6. far returns do not paint, but do testify ==")
g = OccupancyGridV2()
ys = np.arange(-0.5, 0.5, 0.02, dtype=np.float32)
far = np.stack([np.full_like(ys, 5.0), ys, np.full_like(ys, 0.2)], axis=1)
for k in range(10):
    g.update(far, (0.0, 0.0), 0.0)
check("nothing occupied from 5 m returns", int(g.occupied_mask().sum()) == 0,
      f"{int(g.occupied_mask().sum())} cells")
d, v = g.extract_rays_v2((0.0, 0.0), 0.0)
check("forward ray reads clear AND valid", d[0] == 3.0 and bool(v[0]),
      f"d={d[0]:.2f} valid={bool(v[0])}")
g2 = OccupancyGridV2()
near_wall = wall_points(x=3.2, y0=-0.8, y1=0.8)
for k in range(4):
    g2.update(near_wall, (0.0, 0.0), 0.0)
check("3.2 m wall (inside the gate) still paints",
      int(g2.occupied_mask().sum()) > 0,
      f"gate={INTEGRATE_MAX_M} m")

print("== 7. the low grid follows the same rules ==")
# low_enabled=True EXPLICITLY: the channel ships OFF since 2026-08-24 because
# it was reading the floor (see ray_extractor_v2.LOW_Z_MIN_M and
# tests/test_low_channel.py). This group tests the accumulate-and-confirm
# RULES, which are unchanged, so it turns the channel on to reach them.
g = OccupancyGridV2(low_enabled=True)
# 0.055 m, not 0.045. LOW_Z_MIN_M is 0.050 and the comparison is strict, so
# the old height sat exactly ON the gate. 0.055 is inside the window the
# channel can actually serve - above the floor's 2 sigma and below the main
# band's 0.070 floor - which is the class this channel exists for.
sock = np.tile(np.array([[0.8, 0.0, 0.055]], dtype=np.float32), (30, 1))
g.update(np.concatenate([wall_points(), sock]), (0.0, 0.0), 0.0)
low1 = float(g.extract_low_rays((0.0, 0.0), 0.0)[0])
for k in range(3):
    g.update(np.concatenate([wall_points(), sock]), (0.0, 0.0), 0.0)
low4 = float(g.extract_low_rays((0.0, 0.0), 0.0)[0])
check("one burst scan does not paint a low obstacle", low1 == 1.5,
      f"low ray0={low1:.2f}")
# Rays start at the sensor, so 0.8 m from the turning point reads short by its offset.
check("a persistent low obstacle confirms by scan 4",
      abs(low4 - (0.8 - FAN.SENSOR_FORWARD_OFFSET_M)) <= 0.06,
      f"low ray0={low4:.2f}")

print("== 8. a thin object grazed every 5th scan still confirms ==")
# The rosette pattern only hits a conveyor leg or chair leg intermittently.
# Measured live 2026-08-19: leg cells hit in 17% of scans never confirmed
# under the hard fade. Watched cells now fade gently, so sparse but renewed
# evidence accumulates; unwatched scatter still expires.
g = OccupancyGridV2()
leg = np.tile(np.array([[1.02, 0.02, 0.2]], dtype=np.float32), (3, 1))
confirmed_at = None
for k in range(60):
    pts = wall_points()                       # wall behind keeps the bin seen
    if k % 5 == 0:
        pts = np.concatenate([pts, leg])      # grazed every 5th scan
    g.update(pts, (0.0, 0.0), 0.0)
    if confirmed_at is None and ray0(g)[0] <= 1.1:
        confirmed_at = k + 1
check("thin object confirms within 40 scans", confirmed_at is not None
      and confirmed_at <= 40, f"scan {confirmed_at}")
gone_at = None
for k in range(80):                           # leg removed, bin still watched
    g.update(wall_points(), (0.0, 0.0), 0.0)
    if gone_at is None and ray0(g)[0] > 1.8:
        gone_at = k + 1
check("and heals after it is removed", gone_at is not None and gone_at <= 60,
      f"scan {gone_at}")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("ALL PASS")
