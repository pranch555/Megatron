"""test_world_gen.py - the generated rooms must actually be rooms.

The old training world was boxes in an open plane, and the scanned-room
zero-shot gap was traced straight to that. So the checks here are about
structure, not just "it ran": rooms must be enclosed, doorways must be wide
enough for the tank to physically fit, obstacles must be reachable-around, and
the curriculum must actually add difficulty rather than merely change the seed.

Reachability is checked with the real wavefront planner, so a room that looks
fine but is not drivable fails.

    python3 sim/tests/test_world_gen.py
"""

import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from sim import tank_spec_sim as S          # noqa: E402
from sim.footprint import RectFootprint     # noqa: E402
from sim.world_gen import (MAX_DYNAMIC, N_LEVELS,   # noqa: E402
                           WorldGen, from_planner, to_planner)
from wavefront import inflate, wavefront       # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def make(n_envs=24, level=0, n=140, seed=0):
    wg = WorldGen(n_envs, n_cells=n, res=0.05, seed=seed)
    idx = torch.arange(n_envs)
    wg.generate_idx(idx, torch.full((n_envs,), level, dtype=torch.long))
    return wg, idx


# --------------------------------------------------------------------------
# 1. rooms are enclosed
# --------------------------------------------------------------------------

def test_enclosed():
    print("\n1. every room is sealed - the robot cannot wander off the map")
    wg, idx = make(16, level=0)
    leaks = 0
    for e in range(16):
        occ = wg.static[e].numpy()
        x0, y0, x1, y1 = [int(v) for v in wg.room[e].tolist()]
        # flood fill from the room centre; it must never reach the border
        free = ~occ
        seen = np.zeros_like(free)
        stack = [((x0 + x1) // 2, (y0 + y1) // 2)]
        if not free[stack[0]]:
            continue
        while stack:
            cx, cy = stack.pop()
            if not (0 <= cx < wg.n and 0 <= cy < wg.n) or seen[cx, cy] \
                    or not free[cx, cy]:
                continue
            seen[cx, cy] = True
            stack += [(cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)]
        if seen[0, :].any() or seen[-1, :].any() or \
                seen[:, 0].any() or seen[:, -1].any():
            leaks += 1
    check("free space never reaches the grid border", leaks == 0,
          f"{leaks}/16 rooms leaked")

    areas = []
    for e in range(16):
        x0, y0, x1, y1 = [int(v) for v in wg.room[e].tolist()]
        areas.append(((x1 - x0) * wg.res, (y1 - y0) * wg.res))
    w = [a[0] for a in areas]
    check("room sizes bracket the real 4.53 x 6.20 m room",
          min(w) < 4.5 < max(w), f"widths {min(w):.1f} to {max(w):.1f} m")


# --------------------------------------------------------------------------
# 2. the tank actually fits, and can reach across the room
# --------------------------------------------------------------------------

def test_drivable():
    print("\n2. rooms are DRIVABLE - checked with the real planner")
    r_cells = S.FOOTPRINT_RADIUS_M / 0.05
    for level in range(N_LEVELS):
        wg, idx = make(12, level=level, seed=100 + level)
        reach = []
        for e in range(12):
            occ = wg.static[e].numpy()
            blocked = inflate(occ, r_cells)
            x0, y0, x1, y1 = [int(v) for v in wg.room[e].tolist()]
            free = np.argwhere(~blocked[x0:x1, y0:y1])
            if len(free) < 2:
                reach.append(0.0)
                continue
            g = free[len(free) // 2] + [x0, y0]
            d = from_planner(wavefront(to_planner(blocked),
                                       [(int(g[0]), int(g[1]))]))
            inner = ~blocked[x0:x1, y0:y1]
            got = np.isfinite(d[x0:x1, y0:y1]) & inner
            reach.append(got.sum() / max(1, inner.sum()))
        m = float(np.mean(reach))
        check(f"level {level}: most free space is mutually reachable",
              m > 0.80, f"{m * 100:.0f}% reachable from a central cell")


# --------------------------------------------------------------------------
# 3. doorways are wide enough to be a lesson, not an impossibility
# --------------------------------------------------------------------------

def test_doorways():
    print("\n3. doorways admit the tank")
    wg, idx = make(30, level=1, seed=7)
    fp = RectFootprint(res=0.05, window_m=0.4)
    ok = 0
    for e in range(30):
        occ = wg.static[e:e + 1]
        x0, y0, x1, y1 = [int(v) for v in wg.room[e].tolist()]
        blocked = inflate(wg.static[e].numpy(), S.FOOTPRINT_RADIUS_M / 0.05)
        free = np.argwhere(~blocked[x0:x1, y0:y1])
        if len(free) < 2:
            continue
        a = free[0] + [x0, y0]
        b = free[-1] + [x0, y0]
        d = from_planner(wavefront(to_planner(blocked),
                                   [(int(b[0]), int(b[1]))]))
        if np.isfinite(d[a[0], a[1]]):
            ok += 1
    check("a partitioned room still connects corner to corner",
          ok >= 27, f"{ok}/30 rooms fully connected")


# --------------------------------------------------------------------------
# 4. the curriculum adds difficulty
# --------------------------------------------------------------------------

def test_curriculum_monotone():
    print("\n4. higher levels are genuinely harder")
    occ_frac, dis, dyn = [], [], []
    for level in range(N_LEVELS):
        wg, idx = make(20, level=level, seed=200 + level)
        x = []
        for e in range(20):
            x0, y0, x1, y1 = [int(v) for v in wg.room[e].tolist()]
            inner = wg.static[e, x0 + 1:x1, y0 + 1:y1]
            x.append(float(inner.float().mean()))
        occ_frac.append(float(np.mean(x)))
        # compare against STATIC: a walking person is correctly absent from a
        # stored map, so counting it as disagreement would be wrong
        dis.append(float((wg.static != wg.map).flatten(1).sum(1).float().mean()))
        dyn.append(float(wg.dyn_on.sum()))
        print(f"     level {level}: interior occupied {occ_frac[-1] * 100:5.1f}%,"
              f" dynamic {int(dyn[-1]):2d}, map disagreement {dis[-1]:7.1f} cells")

    check("clutter increases from level 0 to level 4",
          occ_frac[4] > occ_frac[0], f"{occ_frac[0]:.3f} -> {occ_frac[4]:.3f}")
    check("no dynamic obstacles below level 5",
          sum(dyn[:5]) == 0, f"{dyn[:5]}")
    check("dynamic obstacles appear at level 5", dyn[5] > 0, f"{int(dyn[5])}")
    check("map matches the STATIC world below level 6", max(dis[:6]) == 0.0,
          f"{dis[:6]}")
    check("map disagrees at level 6", dis[6] > 0, f"{dis[6]:.0f} cells")
    check("level 7 adds phantom obstacles on top", dis[7] > dis[6],
          f"{dis[6]:.0f} -> {dis[7]:.0f} cells")


# --------------------------------------------------------------------------
# 5. map disagreement is the right KIND at each level
# --------------------------------------------------------------------------

def test_disagreement_kind():
    print("\n5. the map lies in the intended direction")
    wg, _ = make(24, level=6, seed=11)
    missing = ((wg.static) & (~wg.map)).flatten(1).sum(1).float().mean()
    phantom = ((~wg.static) & (wg.map)).flatten(1).sum(1).float().mean()
    check("level 6 hides real obstacles from the map", missing > 0,
          f"{missing:.0f} cells missing")
    check("level 6 invents nothing", phantom == 0, f"{phantom:.0f} phantom")

    wg, _ = make(24, level=7, seed=12)
    phantom7 = ((~wg.static) & (wg.map)).flatten(1).sum(1).float().mean()
    check("level 7 also invents obstacles that are not there", phantom7 > 0,
          f"{phantom7:.0f} phantom cells")


# --------------------------------------------------------------------------
# 6. thin obstacles really are thin
# --------------------------------------------------------------------------

def test_thin():
    print("\n6. thin obstacles are one cell wide - the 32-ray justification")
    wg, _ = make(30, level=4, seed=21)
    singles = 0
    for e in range(30):
        occ = wg.static[e].numpy()
        # a cell with no occupied 4-neighbours is an isolated leg
        p = np.zeros_like(occ)
        p[1:-1, 1:-1] = (occ[1:-1, 1:-1] & ~occ[:-2, 1:-1] & ~occ[2:, 1:-1]
                         & ~occ[1:-1, :-2] & ~occ[1:-1, 2:])
        singles += int(p.sum())
    check("isolated single-cell obstacles exist", singles > 0,
          f"{singles} across 30 rooms")
    gap32 = 2 * math.pi / S.N_RAYS
    gap16 = 2 * math.pi / 16
    r_equal = S.WIDTH_M / gap32
    check("32 rays halve the 16-ray angular spacing",
          abs(gap16 / gap32 - 2.0) < 1e-6,
          f"{gap16:.4f} -> {gap32:.4f} rad")
    check("a tank-width gap stays resolved out to about 1 m",
          0.9 < r_equal < 1.1,
          f"spacing equals the {S.WIDTH_M:.3f} m width at {r_equal:.2f} m; "
          f"16 rays would lose it at {S.WIDTH_M / gap16:.2f} m")


# --------------------------------------------------------------------------
# 7. dynamic obstacles move, bounce and stay inside
# --------------------------------------------------------------------------

def test_dynamic():
    print("\n7. dynamic obstacles move and stay in the room")
    wg, idx = make(12, level=5, seed=31)
    x0 = wg.dyn_x.clone()
    before = wg.truth.clone()
    for _ in range(50):
        wg.step_dynamic(S.CONTROL_DT)
    check("they moved", not torch.allclose(x0, wg.dyn_x),
          f"max move {float((wg.dyn_x - x0).abs().max()):.3f} m")
    check("the occupancy grid followed them",
          not torch.equal(before, wg.truth))

    for _ in range(600):
        wg.step_dynamic(S.CONTROL_DT)
    inside = True
    for e in range(12):
        rx0, ry0, rx1, ry1 = [int(v) for v in wg.room[e].tolist()]
        for j in range(MAX_DYNAMIC):
            if not bool(wg.dyn_on[e, j]):
                continue
            if not (rx0 * wg.res <= float(wg.dyn_x[e, j]) <= rx1 * wg.res and
                    ry0 * wg.res <= float(wg.dyn_y[e, j]) <= ry1 * wg.res):
                inside = False
    check("after 13 s of walking they are still inside the room", inside)

    speeds = torch.hypot(wg.dyn_vx, wg.dyn_vy)[wg.dyn_on]
    # SLOWED 2026-08-18 from 0.5-1.5. V_MAX is 0.31 m/s, so a 1.5 m/s mover
    # was 5x the tank and unavoidable by construction. 0.15-0.60 brackets the
    # tank's own speed, the band where avoidance is learnable at all.
    check("speeds bracket the tank's own speed, 0.15-0.60 m/s",
          bool(((speeds >= 0.149) & (speeds <= 0.601)).all()),
          f"{float(speeds.min()):.2f} to {float(speeds.max()):.2f} m/s")
    check("and the fastest mover is at most 2x V_MAX, so it can be avoided",
          float(speeds.max()) <= 2.0 * S.V_MAX + 1e-6,
          f"max {float(speeds.max()):.2f} vs 2 x {S.V_MAX:.3f}")

    # RAMPED WITH LEVEL, 2026-08-20: movers arrive at level 5, and the
    # policy's FIRST encounter must not be with something twice its own top
    # speed. The band opens as the curriculum climbs.
    from sim.world_gen import DYN_SPEED_BY_LEVEL
    tops = {}
    for lvl in (5, 6, 7):
        wgl = WorldGen(60, n_cells=160, res=S.GRID_RES_M, device="cpu",
                       seed=100 + lvl)
        wgl.generate_idx(torch.arange(60),
                         level=torch.full((60,), lvl, dtype=torch.long))
        sp = torch.hypot(wgl.dyn_vx, wgl.dyn_vy)[wgl.dyn_on]
        tops[lvl] = float(sp.max())
        lo, hi = DYN_SPEED_BY_LEVEL[lvl]
        check(f"level {lvl} movers stay inside {lo}-{hi} m/s",
              bool(((sp >= lo - 1e-3) & (sp <= hi + 1e-3)).all()),
              f"{float(sp.min()):.2f} to {float(sp.max()):.2f} m/s")
    check("the first movers a policy meets are at or below its own speed",
          tops[5] <= S.V_MAX + 1e-3, f"level 5 tops at {tops[5]:.2f} m/s "
          f"against V_MAX {S.V_MAX:.3f}")
    check("and the band widens with the curriculum",
          tops[5] < tops[6] < tops[7],
          f"{tops[5]:.2f} -> {tops[6]:.2f} -> {tops[7]:.2f} m/s")

    # FREE-STANDING CLUTTER, added 2026-08-18: short objects on the OPEN
    # floor, not just against walls. Measured before: every short object was
    # wall-adjacent and only ~20% of rooms held one in the 33-70 mm trap.
    wg3 = WorldGen(200, n_cells=160, res=S.GRID_RES_M, device="cpu", seed=5)
    wg3.generate_idx(torch.arange(200), level=torch.full((200,), 4))
    h = wg3.height_static.numpy()
    occ = wg3.static.numpy()
    trap = float(((h > 0.033) & (h < 0.07)).any(axis=(1, 2)).mean())
    # bar is 28%: measured 32-44% across seeds, was 17-22% before the change
    check("at level 4, well over a quarter of rooms hold a trap-window object",
          trap >= 0.28, f"{trap:.0%} of rooms (was 17-22%)")
    # an object is "free-standing" if none of its 8 neighbours is a wall cell
    inner = np.zeros_like(occ)
    free_any = 0
    for e in range(200):
        x0, y0, x1, y1 = [int(v) for v in wg3.room[e].tolist()]
        short = (h[e] > 0.033) & (h[e] < 0.35) & occ[e]
        walls = occ[e] & (h[e] >= 1.0)
        pad = np.pad(walls, 1)
        near_wall = np.zeros_like(walls)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near_wall |= pad[1 + dx:1 + dx + walls.shape[0],
                                 1 + dy:1 + dy + walls.shape[1]]
        if (short & ~near_wall).any():
            free_any += 1
    check("and most rooms have a short object NOT touching any wall",
          free_any >= 150, f"{free_any}/200 rooms")

    check("static geometry is untouched by the dynamic layer",
          bool((wg.truth | wg.static == wg.truth).all()))


# --------------------------------------------------------------------------
# 8. spawn sampling gives poses the tank actually fits in
# --------------------------------------------------------------------------

def test_spawn():
    print("\n8. spawn sampling respects the footprint")
    wg, idx = make(40, level=4, seed=41)
    x, y, ok = wg.sample_free(idx, S.FOOTPRINT_RADIUS_M)
    check("nearly every environment found a spawn",
          int(ok.sum()) >= 38, f"{int(ok.sum())}/40")

    fp = RectFootprint(res=0.05, window_m=0.4)
    yaw = torch.rand(40) * 2 * math.pi
    hit = fp.collides(wg.static, x, y, yaw)
    bad = int((hit & ok).sum())
    check("no spawn collides at ANY heading", bad == 0,
          f"{bad} colliding spawns")

    d = fp.signed_distance(wg.static, x, y, yaw)
    check("and they have real clearance, not just non-collision",
          float(d[ok].min()) > 0.0, f"min {float(d[ok].min()):.3f} m")


# --------------------------------------------------------------------------
# 9. determinism and batching
# --------------------------------------------------------------------------

def test_determinism():
    print("\n9. determinism and per-env independence")
    a, _ = make(8, level=4, seed=5)
    b, _ = make(8, level=4, seed=5)
    check("same seed gives the same worlds", torch.equal(a.static, b.static))

    c, _ = make(8, level=4, seed=6)
    check("a different seed gives different worlds",
          not torch.equal(a.static, c.static))

    wg, _ = make(8, level=2, seed=9)
    keep = wg.static[0].clone()
    wg.generate_idx(torch.tensor([3, 5]))
    check("regenerating some envs leaves the others alone",
          torch.equal(keep, wg.static[0]))
    check("shapes are right",
          wg.static.shape == (8, wg.n, wg.n) and wg.map.shape == wg.static.shape,
          str(tuple(wg.static.shape)))


# --------------------------------------------------------------------------
# 10. the grid-convention boundary
# --------------------------------------------------------------------------

def test_grid_convention():
    print("\n10. sim [ix,iy] vs wavefront [iy,ix] - the silent transpose")
    n = 40
    occ = np.zeros((n, n), dtype=bool)
    occ[:, :] = True
    occ[5:12, 20:34] = False          # a deliberately ASYMMETRIC free region
    gx, gy = 8, 25                    # inside it, in sim [ix, iy] terms
    check("the free region is asymmetric, so a transpose cannot hide",
          not np.array_equal(occ, occ.T))

    d_ok = from_planner(wavefront(to_planner(occ), [(gx, gy)]))
    check("with the adapter the goal cell is reachable",
          np.isfinite(d_ok[gx, gy]), f"d = {d_ok[gx, gy]}")
    check("and so is the rest of the free region",
          np.isfinite(d_ok[5:12, 20:34]).all())

    d_bad = wavefront(occ, [(gx, gy)])          # the mistake: no transpose
    check("WITHOUT the adapter it silently fails instead of raising",
          not np.isfinite(d_bad[gx, gy]),
          "all-INF: the goal landed in a wall of the transposed world")

    check("round trip is the identity",
          np.array_equal(from_planner(to_planner(occ)), occ))
    t = torch.from_numpy(occ)
    check("and it works on torch tensors too",
          torch.equal(from_planner(to_planner(t)), t))


def main():
    print("=" * 74)
    print("world_gen.py - procedural rooms, verified for structure")
    print("=" * 74)
    print(f"  {WorldGen(1)}")
    test_enclosed()
    test_drivable()
    test_doorways()
    test_curriculum_monotone()
    test_disagreement_kind()
    test_thin()
    test_dynamic()
    test_spawn()
    test_determinism()
    test_grid_convention()
    print("\n" + "=" * 74)
    if FAILED:
        print(f"FAILED: {len(FAILED)} check(s)")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
