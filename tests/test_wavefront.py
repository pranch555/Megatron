"""Verification for wavefront.py.

Every claim the planner makes is checked against something independent:

  1. the distance field against a from-scratch Dijkstra with a heap, on 200
     random maps, exact to floating point
  2. hand-computable geometry (straight lines, pure diagonals, a corridor
     that forces a detour) against numbers worked out by hand
  3. the local-minimum property: descending always reaches the goal
  4. inflation against a brute-force distance-to-nearest-obstacle scan
  5. the waypoint sampler against arc lengths measured along the route
  6. the torch batched version against the numpy one, element for element
  7. the degenerate cases: goal in a wall, robot in a wall, no route at all,
     goal on top of the robot

Run with plain python, no sim and no ROS:
    /mnt/ssd/simTankJetson/.venv/bin/python tests/test_wavefront.py
"""

from __future__ import annotations

import heapq
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wavefront import (                                    # noqa: E402
    DIAG, GridSpec, NEIGHBOURS, descend, disc_offsets, frontiers, inflate,
    wavefront, waypoints,
)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


# --------------------------------------------------------------------------
# independent reference: textbook Dijkstra with a priority queue
# --------------------------------------------------------------------------

def dijkstra_reference(blocked, goals):
    """Shortest 8-connected path cost from every cell to the nearest goal.

    Deliberately written in a completely different style from the relaxation
    in wavefront.py - a heap and a visited set, one cell at a time - so that
    agreement means the answer is right rather than that one bug was copied
    into two places.
    """
    h, w = blocked.shape
    dist = np.full((h, w), np.inf, dtype=np.float64)
    pq = []
    for ix, iy in goals:
        if 0 <= ix < w and 0 <= iy < h and not blocked[iy, ix]:
            dist[iy, ix] = 0.0
            heapq.heappush(pq, (0.0, iy, ix))
    seen = np.zeros((h, w), dtype=bool)
    while pq:
        d, y, x = heapq.heappop(pq)
        if seen[y, x]:
            continue
        seen[y, x] = True
        for dy, dx, cost in NEIGHBOURS:
            ny, nx = y + dy, x + dx
            if not (0 <= nx < w and 0 <= ny < h) or blocked[ny, nx]:
                continue
            nd = d + cost
            if nd < dist[ny, nx] - 1e-12:
                dist[ny, nx] = nd
                heapq.heappush(pq, (nd, ny, nx))
    return dist


def fields_equal(a, b, tol=1e-4):
    same_inf = np.array_equal(np.isinf(a), np.isinf(b))
    if not same_inf:
        return False, "reachability differs"
    fa = np.where(np.isinf(a), 0.0, a)
    fb = np.where(np.isinf(b), 0.0, b)
    err = float(np.max(np.abs(fa - fb))) if fa.size else 0.0
    return err <= tol, f"max abs err {err:.3e}"


# --------------------------------------------------------------------------
# 1. random maps against Dijkstra
# --------------------------------------------------------------------------

def test_against_dijkstra():
    print("\n1. distance field vs an independent Dijkstra, 200 random maps")
    rng = np.random.default_rng(20260812)
    worst = 0.0
    unreachable_seen = 0
    for trial in range(200):
        h = int(rng.integers(6, 34))
        w = int(rng.integers(6, 34))
        density = float(rng.uniform(0.0, 0.45))
        blocked = rng.random((h, w)) < density
        gx, gy = int(rng.integers(0, w)), int(rng.integers(0, h))
        blocked[gy, gx] = False

        mine = wavefront(blocked, [(gx, gy)])
        ref = dijkstra_reference(blocked, [(gx, gy)])
        ok, detail = fields_equal(mine, ref)
        if not ok:
            check(f"random map {trial} (h={h} w={w} d={density:.2f})",
                  False, detail)
            return
        fa = np.where(np.isinf(mine), 0.0, mine)
        fb = np.where(np.isinf(ref), 0.0, ref)
        worst = max(worst, float(np.max(np.abs(fa - fb))) if fa.size else 0.0)
        unreachable_seen += int(np.isinf(mine).sum() > blocked.sum())

    check("200 random maps match Dijkstra exactly", True,
          f"worst error {worst:.2e} cells")
    check("maps with genuinely unreachable pockets were exercised",
          unreachable_seen > 20, f"{unreachable_seen} of 200 had pockets")

    print("\n   multi-goal seeding")
    blocked = np.zeros((20, 20), dtype=bool)
    goals = [(2, 2), (17, 15)]
    ok, detail = fields_equal(wavefront(blocked, goals),
                              dijkstra_reference(blocked, goals))
    check("two goal seeds match Dijkstra", ok, detail)


# --------------------------------------------------------------------------
# 2. hand-computable geometry
# --------------------------------------------------------------------------

def test_known_geometry():
    print("\n2. geometry worked out by hand")

    empty = np.zeros((11, 11), dtype=bool)
    d = wavefront(empty, [(5, 5)])
    check("straight run of 5 cells costs 5", abs(d[5, 0] - 5.0) < 1e-5,
          f"got {d[5, 0]}")
    check("pure diagonal of 5 costs 5*sqrt(2)",
          abs(d[0, 0] - 5.0 * DIAG) < 1e-5, f"got {d[0, 0]}")
    check("knight-ish (3,5) costs 3*sqrt(2)+2",
          abs(d[2, 0] - (3.0 * DIAG + 2.0)) < 1e-5, f"got {d[2, 0]}")
    check("the goal cell itself is zero", d[5, 5] == 0.0)

    # A wall spanning all but one cell forces a detour through the gap.
    #   21 wide, wall at x=10 for every y except y=0.
    blocked = np.zeros((11, 21), dtype=bool)
    blocked[1:, 10] = True
    d = wavefront(blocked, [(20, 10)])
    check("wall cells are INF", math.isinf(d[5, 10]))
    ref = dijkstra_reference(blocked, [(20, 10)])
    ok, detail = fields_equal(d, ref)
    check("detour around a wall matches Dijkstra", ok, detail)
    # Going around must cost strictly more than the blocked straight line.
    straight = 10.0 + 10.0
    check("the detour costs more than the straight line would",
          d[10, 0] > straight, f"detour {d[10, 0]:.3f} vs straight {straight}")

    print("\n   THE POINT OF ALL THIS: euclidean would have lied")
    # A cell just left of the wall is euclidean-close to the goal but
    # geodesically far. This is the local trap, in one assertion.
    euclid_near = math.hypot(20 - 9, 10 - 5)
    geodesic = float(d[5, 9])
    # Hand-check: (9,5) -> gap at (10,0) is 1 diagonal + 4 straight = 5.414,
    # then (10,0) -> goal (20,10) is 10 diagonals = 14.142. Total 19.556.
    check("the detour is computed exactly right", abs(geodesic - 19.556) < 1e-3,
          f"got {geodesic:.4f}")
    check("a cell euclidean-near the goal is geodesically 1.6x further, which "
          "is exactly the lie the old reward believed",
          geodesic > euclid_near * 1.5,
          f"euclid {euclid_near:.1f}, geodesic {geodesic:.1f}, "
          f"ratio {geodesic / euclid_near:.2f}")

    # And the sign of the gradient is what actually matters to the reward:
    # stepping AWAY from the goal in euclidean terms must still be progress.
    toward_gap = float(d[4, 9])            # one cell nearer the gap, further
    check("stepping away from the goal euclidean-wise still reduces geodesic "
          "distance, so the reward now pays for going around",
          toward_gap < geodesic,
          f"{toward_gap:.3f} vs {geodesic:.3f}")


# --------------------------------------------------------------------------
# 3. descending always arrives
# --------------------------------------------------------------------------

def test_descent_terminates():
    print("\n3. downhill walk always reaches the goal (no local minima)")
    rng = np.random.default_rng(99)
    tested = 0
    for trial in range(120):
        h = int(rng.integers(8, 28))
        w = int(rng.integers(8, 28))
        blocked = rng.random((h, w)) < float(rng.uniform(0.0, 0.40))
        gx, gy = int(rng.integers(0, w)), int(rng.integers(0, h))
        blocked[gy, gx] = False
        d = wavefront(blocked, [(gx, gy)])
        free = np.argwhere(np.isfinite(d))
        if len(free) < 3:
            continue
        for _ in range(3):
            sy, sx = free[rng.integers(0, len(free))]
            path = descend(d, (int(sx), int(sy)))
            if not path or path[-1] != (gx, gy):
                check(f"descent trial {trial} from ({sx},{sy})", False,
                      f"ended at {path[-1] if path else None}, goal ({gx},{gy})")
                return
            # cost must decrease strictly at every step
            vals = [d[iy, ix] for ix, iy in path]
            if any(b >= a for a, b in zip(vals, vals[1:])):
                check(f"descent trial {trial} monotonic", False, "not strict")
                return
            tested += 1
    check("360 descents all reached the goal, strictly downhill", True,
          f"{tested} paths walked")


# --------------------------------------------------------------------------
# 4. inflation
# --------------------------------------------------------------------------

def test_inflation():
    print("\n4. obstacle inflation vs a brute-force nearest-obstacle scan")
    rng = np.random.default_rng(7)
    for radius in (0.0, 1.0, 1.797, 2.5, 3.0):
        blocked = rng.random((24, 24)) < 0.06
        got = inflate(blocked, radius)
        # brute force: a cell is blocked if any obstacle centre is within r
        obs = np.argwhere(blocked)
        want = np.zeros_like(blocked)
        for y in range(blocked.shape[0]):
            for x in range(blocked.shape[1]):
                if len(obs) == 0:
                    break
                dd = (obs[:, 0] - y) ** 2 + (obs[:, 1] - x) ** 2
                want[y, x] = bool(np.any(dd <= radius * radius + 1e-9))
        check(f"inflate radius {radius} matches brute force",
              np.array_equal(got, want),
              f"{int(np.sum(got != want))} cells differ")

    check("inflate(0) is the identity",
          np.array_equal(inflate(np.array([[True, False]]), 0.0),
                         np.array([[True, False]])))
    # the tank: 0.1797 m footprint on a 0.10 m planning grid
    offs = disc_offsets(0.1797 / 0.10)
    check("tank footprint at 10 cm resolution is a 3x3 disc of 9 cells",
          len(offs) == 9, f"got {len(offs)}")


# --------------------------------------------------------------------------
# 5. waypoint sampling
# --------------------------------------------------------------------------

def test_waypoints():
    print("\n5. waypoint sampling")
    spec = GridSpec(res=0.10, origin_x=0.0, origin_y=0.0, width=41, height=41)
    blocked = np.zeros((41, 41), dtype=bool)
    d = wavefront(blocked, [spec.world_to_cell(4.0, 0.0)]) * spec.res

    wps = waypoints(d, spec, (0.0, 0.0), lookaheads=(0.5, 1.2))
    check("two waypoints returned", len(wps) == 2, f"got {len(wps)}")
    d1 = math.hypot(*wps[0])
    d2 = math.hypot(*wps[1])
    check("first waypoint sits 0.5 m along the route", abs(d1 - 0.5) < 0.051,
          f"got {d1:.3f}")
    check("second waypoint sits 1.2 m along the route", abs(d2 - 1.2) < 0.051,
          f"got {d2:.3f}")
    check("both lie on the straight route (y ~ 0)",
          abs(wps[0][1]) < 1e-6 and abs(wps[1][1]) < 1e-6)

    print("\n   clamping near the goal")
    d_near = wavefront(blocked, [spec.world_to_cell(0.3, 0.0)]) * spec.res
    wps = waypoints(d_near, spec, (0.0, 0.0), lookaheads=(0.5, 1.2))
    check("a route shorter than the lookahead clamps both to the goal",
          abs(wps[0][0] - 0.3) < 0.051 and abs(wps[1][0] - 0.3) < 0.051,
          f"got {wps}")

    print("\n   the corner case that motivates two waypoints")
    # An L-shaped corridor whose corner falls BETWEEN the two lookaheads.
    # The robot starts heading +x, the route turns to +y about 0.8 m ahead.
    # That is the whole point: waypoint 1 is still down the straight, while
    # waypoint 2 is already round the corner. A single waypoint cannot carry
    # that, and a follower given only waypoint 1 would drive to the corner
    # before discovering it has to turn.
    # Legs are 3 cells wide so the 8-connected route cannot diagonal across
    # the corridor and smooth the corner away.
    blocked = np.ones((41, 41), dtype=bool)
    blocked[4:7, 0:10] = False              # horizontal leg, y 0.4-0.6 m
    blocked[4:37, 7:10] = False             # vertical leg, x 0.7-0.9 m
    d = wavefront(blocked, [(8, 35)]) * spec.res
    robot = (0.1, 0.5)
    wps = waypoints(d, spec, robot, lookaheads=(0.5, 1.2))
    check("route around an L still yields two waypoints", len(wps) == 2)
    if len(wps) == 2:
        b1 = math.atan2(wps[0][1] - robot[1], wps[0][0] - robot[0])
        check("waypoint 1 is still down the straight, roughly dead ahead",
              abs(b1) < 0.35,
              f"bearing {math.degrees(b1):.0f} deg")

        # The quantity that actually matters: how much the direction of
        # travel changes between the two legs. That is the turn the tank has
        # to make, and it is precisely what waypoint 2 announces early.
        leg1 = math.atan2(wps[0][1] - robot[1], wps[0][0] - robot[0])
        leg2 = math.atan2(wps[1][1] - wps[0][1], wps[1][0] - wps[0][0])
        turn = abs(math.atan2(math.sin(leg2 - leg1), math.cos(leg2 - leg1)))
        check("waypoint 2 announces a turn that waypoint 1 alone cannot show",
              turn > 0.44,
              f"leg 1 heading {math.degrees(leg1):.0f} deg, leg 2 "
              f"{math.degrees(leg2):.0f} deg, turn {math.degrees(turn):.0f} deg")

        # With ONE waypoint the tank would learn nothing about that turn
        # until it arrived at the corner. Prove the corner really does sit
        # between the two lookaheads.
        corner_at = float(d[5, 1]) - float(d[6, 8])
        check("and the corner genuinely sits between the two lookaheads",
              0.5 < corner_at < 1.2,
              f"corner is {corner_at:.2f} m along the route")


# --------------------------------------------------------------------------
# 6. torch batch agrees with numpy
# --------------------------------------------------------------------------

def test_torch_matches():
    print("\n6. batched torch version vs numpy")
    try:
        import torch
    except ImportError:
        print("  skip  torch not importable in this interpreter")
        return
    from wavefront import wavefront_torch

    rng = np.random.default_rng(4242)
    b, h, w = 12, 24, 28
    blocked = rng.random((b, h, w)) < 0.25
    gx = rng.integers(0, w, size=b)
    gy = rng.integers(0, h, size=b)
    for i in range(b):
        blocked[i, gy[i], gx[i]] = False

    got = wavefront_torch(torch.from_numpy(blocked),
                          torch.from_numpy(gx).long(),
                          torch.from_numpy(gy).long()).cpu().numpy()

    worst = 0.0
    for i in range(b):
        ref = wavefront(blocked[i], [(int(gx[i]), int(gy[i]))])
        ok, detail = fields_equal(got[i], ref)
        if not ok:
            check(f"batch element {i}", False, detail)
            return
        fa = np.where(np.isinf(got[i]), 0.0, got[i])
        fb = np.where(np.isinf(ref), 0.0, ref)
        worst = max(worst, float(np.max(np.abs(fa - fb))))
    check("all 12 batch elements match numpy exactly", True,
          f"worst error {worst:.2e} cells")


# --------------------------------------------------------------------------
# 7. degenerate cases
# --------------------------------------------------------------------------

def test_degenerate():
    print("\n7. degenerate cases")
    spec = GridSpec(res=0.10, origin_x=0.0, origin_y=0.0, width=20, height=20)

    walls = np.zeros((20, 20), dtype=bool)
    walls[10, 10] = True
    d = wavefront(walls, [(10, 10)])
    check("goal inside a wall gives an all-INF field", bool(np.all(np.isinf(d))))
    check("and waypoints() returns empty rather than crashing",
          waypoints(d, spec, (0.5, 0.5)) == [])

    sealed = np.zeros((20, 20), dtype=bool)
    sealed[5, 0:10] = True
    sealed[0:5, 9] = True                    # seals a corner pocket
    d = wavefront(sealed, [(15, 15)])
    check("a sealed pocket is INF", math.isinf(d[2, 2]))
    check("waypoints from inside a sealed pocket returns empty",
          waypoints(d, spec, (0.2, 0.2)) == [])

    empty = np.zeros((20, 20), dtype=bool)
    d = wavefront(empty, [(5, 5)])
    check("robot already on the goal yields the goal itself",
          waypoints(d, spec, (0.5, 0.5))[0] == (0.5, 0.5))

    check("out-of-bounds goal gives an all-INF field",
          bool(np.all(np.isinf(wavefront(empty, [(99, 99)])))))
    check("descend from a blocked start returns empty",
          descend(wavefront(sealed, [(15, 15)]), (0, 5)) == [])


# --------------------------------------------------------------------------
# 8. frontiers
# --------------------------------------------------------------------------

def test_frontiers():
    print("\n8. frontier detection for the mapping phase")
    unknown = np.ones((20, 20), dtype=bool)
    unknown[5:15, 5:15] = False               # a swept square
    known_free = ~unknown

    f = frontiers(known_free, unknown)
    check("frontier cells are all known-free", bool(np.all(known_free[f])))
    check("the interior of the swept region is not frontier",
          not f[10, 10])
    check("the rim of the swept region is frontier", bool(f[5, 5] and f[14, 14]))
    expected_rim = 10 * 4 - 4
    check("exactly the rim is flagged", int(f.sum()) == expected_rim,
          f"got {int(f.sum())}, expected {expected_rim}")

    check("nothing unknown means no frontiers",
          int(frontiers(np.ones((8, 8), bool), np.zeros((8, 8), bool)).sum()) == 0)


def main():
    print("=" * 74)
    print("wavefront.py verification")
    print("=" * 74)
    test_against_dijkstra()
    test_known_geometry()
    test_descent_terminates()
    test_inflation()
    test_waypoints()
    test_torch_matches()
    test_degenerate()
    test_frontiers()

    print("\n" + "=" * 74)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
