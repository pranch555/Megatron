"""test_footprint.py - verify the rectangle footprint against brute force.

Nothing here trusts the implementation. The signed distance is checked against
an independent polygon-distance routine, collision against an exhaustive scan
of every cell in the grid rather than the search window, and the headline
capability claim - that a rectangle threads gaps a disc cannot - is measured
rather than asserted.

    python3 sim/tests/test_footprint.py
"""

import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from sim import tank_spec_sim as S          # noqa: E402
from sim.footprint import RectFootprint, box_sdf   # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


# --------------------------------------------------------------------------
# an independent distance-to-rectangle, written differently on purpose
# --------------------------------------------------------------------------

def ref_point_to_rect(px, py, cx, cy, yaw, hl, hw):
    """Distance from a point to a rotated rectangle, via its four edges.

    Deliberately not the analytic box SDF: this walks the polygon edges and
    takes the minimum point-to-segment distance, then flips the sign if the
    point is inside. If both agree, the SDF is right.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - cx, py - cy
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    inside = abs(lx) <= hl and abs(ly) <= hw

    pts = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
    best = float("inf")
    for i in range(4):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % 4]
        ex, ey = bx - ax, by - ay
        t = ((lx - ax) * ex + (ly - ay) * ey) / (ex * ex + ey * ey)
        t = max(0.0, min(1.0, t))
        qx, qy = ax + t * ex, ay + t * ey
        best = min(best, math.hypot(lx - qx, ly - qy))
    return -best if inside else best


def grid_from_cells(n, cells, b=1):
    occ = torch.zeros(b, n, n, dtype=torch.bool)
    for (ix, iy) in cells:
        occ[:, ix, iy] = True
    return occ


# --------------------------------------------------------------------------
# 1. the SDF itself, against the edge-walking reference
# --------------------------------------------------------------------------

def test_sdf():
    print("\n1. box SDF vs an independent polygon-distance routine")
    torch.manual_seed(0)
    hl, hw = 0.5 * S.LENGTH_M, 0.5 * S.WIDTH_M
    worst = 0.0
    n = 4000
    dx = (torch.rand(n) - 0.5) * 2.0
    dy = (torch.rand(n) - 0.5) * 2.0
    got = box_sdf(dx, dy, hl, hw)
    for i in range(0, n, 7):                       # sample, the ref is a loop
        want = ref_point_to_rect(float(dx[i]), float(dy[i]), 0.0, 0.0, 0.0,
                                 hl, hw)
        worst = max(worst, abs(float(got[i]) - want))
    check("signed distance matches the polygon reference everywhere",
          worst < 1e-5, f"worst {worst:.2e} m over {n // 7} samples")

    # corners are where a per-axis test goes wrong
    d = float(box_sdf(torch.tensor([hl + 0.3]), torch.tensor([hw + 0.4]),
                      hl, hw))
    check("corner distance is Euclidean, not per-axis",
          abs(d - 0.5) < 1e-6, f"got {d:.6f}, want 0.5")

    inside = float(box_sdf(torch.tensor([0.0]), torch.tensor([0.0]), hl, hw))
    check("centre is negative and equals the inradius",
          abs(inside + hw) < 1e-6, f"got {inside:.4f}, want {-hw:.4f}")


# --------------------------------------------------------------------------
# 2. rotation: the shape must follow the heading
# --------------------------------------------------------------------------

def test_rotation():
    print("\n2. the rectangle rotates with the robot")
    fp = RectFootprint(res=0.05, window_m=1.0)
    n = 40
    # one obstacle cell 0.20 m to the robot's +X in world terms
    occ = torch.zeros(1, n, n, dtype=torch.bool)
    occ[0, 24, 20] = True                       # centre (1.225, 1.025)
    x = torch.tensor([1.025]); y = torch.tensor([1.025])

    d0 = float(fp.signed_distance(occ, x, y, torch.tensor([0.0])))
    d90 = float(fp.signed_distance(occ, x, y, torch.tensor([math.pi / 2])))
    # nose-on the long half-extent faces it; side-on the short one does
    want0 = 0.20 - 0.5 * S.LENGTH_M
    want90 = 0.20 - 0.5 * S.WIDTH_M
    check("facing the obstacle uses the LONG half-extent",
          abs(d0 - want0) < 0.02, f"got {d0:+.4f}, want {want0:+.4f}")
    check("side-on uses the SHORT half-extent",
          abs(d90 - want90) < 0.02, f"got {d90:+.4f}, want {want90:+.4f}")
    check("so heading changes clearance by (length-width)/2",
          d90 - d0 > 0.05,
          f"{d90 - d0:.4f} m, expected {(S.LENGTH_M - S.WIDTH_M) / 2:.4f}")


# --------------------------------------------------------------------------
# 3. collision against an EXHAUSTIVE scan, not the search window
# --------------------------------------------------------------------------

def test_collision_bruteforce():
    print("\n3. collision vs an exhaustive scan of every cell")
    torch.manual_seed(1)
    n, res = 30, 0.05
    fp = RectFootprint(res=res, window_m=0.5)
    b = 60
    occ = (torch.rand(b, n, n) < 0.04)
    x = 0.3 + torch.rand(b) * (n * res - 0.6)
    y = 0.3 + torch.rand(b) * (n * res - 0.6)
    yaw = (torch.rand(b) - 0.5) * 2 * math.pi

    got = fp.collides(occ, x, y, yaw)

    hl = 0.5 * S.LENGTH_M + fp.margin
    hw = 0.5 * S.WIDTH_M + fp.margin
    mismatch = 0
    for e in range(b):
        want = False
        for ix in range(n):
            for iy in range(n):
                if not bool(occ[e, ix, iy]):
                    continue
                px = (ix + 0.5) * res
                py = (iy + 0.5) * res
                if ref_point_to_rect(px, py, float(x[e]), float(y[e]),
                                     float(yaw[e]), hl, hw) < 0.0:
                    want = True
                    break
            if want:
                break
        if want != bool(got[e]):
            mismatch += 1
    check(f"collision agrees with brute force over {b} random scenes",
          mismatch == 0, f"{mismatch} mismatches")


# --------------------------------------------------------------------------
# 4. clearance vs brute force
# --------------------------------------------------------------------------

def test_clearance_bruteforce():
    print("\n4. clearance vs an exhaustive scan")
    torch.manual_seed(2)
    n, res = 26, 0.05
    fp = RectFootprint(res=res, window_m=0.5)
    b = 30
    occ = (torch.rand(b, n, n) < 0.03)
    x = 0.35 + torch.rand(b) * (n * res - 0.7)
    y = 0.35 + torch.rand(b) * (n * res - 0.7)
    yaw = (torch.rand(b) - 0.5) * 2 * math.pi
    got = fp.signed_distance(occ, x, y, yaw)

    worst = 0.0
    for e in range(b):
        best = fp.window_m
        for ix in range(n):
            for iy in range(n):
                if not bool(occ[e, ix, iy]):
                    continue
                d = ref_point_to_rect((ix + 0.5) * res, (iy + 0.5) * res,
                                      float(x[e]), float(y[e]), float(yaw[e]),
                                      0.5 * S.LENGTH_M, 0.5 * S.WIDTH_M)
                best = min(best, d)
        worst = max(worst, abs(best - float(got[e])))
    check("clearance matches brute force", worst < 1e-4,
          f"worst {worst:.2e} m over {b} scenes")


# --------------------------------------------------------------------------
# 5. the capability claim: gaps a disc cannot take
# --------------------------------------------------------------------------

def test_gap_traversal():
    print("\n5. gap traversal - the reason this module exists")
    print("     NOTE: a corridor snaps to the 5 cm cell lattice, so the ACTUAL")
    print("     free span is what matters, not the width asked for.")
    res = 0.05
    n = 60
    fp = RectFootprint(res=res, window_m=0.6)
    disc_r = 0.5 * math.hypot(S.LENGTH_M, S.WIDTH_M)

    rows = []
    for want_gap in [0.10, 0.16, 0.20, 0.26, 0.30, 0.36, 0.40, 0.46]:
        occ = torch.zeros(1, n, n, dtype=torch.bool)
        for ix in range(n):
            for iy in range(n):
                py = (iy + 0.5) * res
                if abs(py - 1.5) > 0.5 * want_gap:
                    occ[0, ix, iy] = True
        # the true free span at the robot's column, cells being fully free
        free = int((~occ[0, 30, :]).sum())
        actual = free * res

        x = torch.tensor([1.5]); y = torch.tensor([1.5])
        d = float(fp.signed_distance(occ, x, y, torch.tensor([0.0])))
        hit = bool(fp.collides(occ, x, y, torch.tensor([0.0])))
        disc_ok = 0.5 * actual - disc_r > 0
        rows.append((actual, not hit, disc_ok))
        print(f"     asked {want_gap:.2f} -> actual {actual:.2f} m: "
              f"rectangle clearance {d:+.3f} m -> "
              f"{'PASS' if not hit else 'blocked'};  "
              f"disc -> {'PASS' if disc_ok else 'blocked'}")

    rect_min = next((a for a, r, _ in rows if r), None)
    disc_min = next((a for a, _, dd in rows if dd), None)
    check("the rectangle passes corridors the disc refuses",
          rect_min < disc_min,
          f"rectangle from {rect_min:.2f} m, disc only from {disc_min:.2f} m")
    check("narrowest corridor the rectangle takes is one cell above its width",
          S.WIDTH_M <= rect_min <= S.WIDTH_M + res + 1e-9,
          f"{rect_min:.2f} m vs width {S.WIDTH_M:.4f} m (+ one 5 cm cell)")
    check("the disc needs roughly its full diameter",
          abs(disc_min - 2 * disc_r) < res + 1e-9,
          f"{disc_min:.2f} m vs diameter {2 * disc_r:.4f} m")
    check("so the rectangle unlocks about 1.8x narrower gaps",
          disc_min / rect_min > 1.5,
          f"{disc_min / rect_min:.2f}x")


# --------------------------------------------------------------------------
# 6. pivoting really does sweep the full radius
# --------------------------------------------------------------------------

def test_pivot_sweeps_radius():
    print("\n6. pivoting in place sweeps the bounding radius")
    res = 0.05
    n = 40
    fp = RectFootprint(res=res, window_m=0.6)
    # an obstacle just outside the tank's width but inside its bounding circle
    r = 0.5 * math.hypot(S.LENGTH_M, S.WIDTH_M)
    gap = 0.5 * (0.5 * S.WIDTH_M + r)
    occ = torch.zeros(1, n, n, dtype=torch.bool)
    ix = int((1.0 + gap) / res)
    occ[0, ix, 20] = True
    x = torch.tensor([1.0]); y = torch.tensor([(20 + 0.5) * res])

    yaws = torch.linspace(0, 2 * math.pi, 64)
    ds = [float(fp.signed_distance(occ, x, y, yy.view(1))) for yy in yaws]
    check("an obstacle inside the bounding circle is hit at SOME heading",
          min(ds) < 0.0, f"min clearance over a full turn {min(ds):+.4f} m")
    check("and cleared at others - which is why heading matters",
          max(ds) > 0.0, f"max {max(ds):+.4f} m")


# --------------------------------------------------------------------------
# 7. batching independence
# --------------------------------------------------------------------------

def test_batching():
    print("\n7. batching")
    torch.manual_seed(3)
    n, res, b = 24, 0.05, 16
    fp = RectFootprint(res=res, window_m=0.5)
    occ = (torch.rand(b, n, n) < 0.05)
    x = 0.4 + torch.rand(b) * 0.4
    y = 0.4 + torch.rand(b) * 0.4
    yaw = torch.rand(b) * 6.28
    batched = fp.signed_distance(occ, x, y, yaw)
    singles = torch.stack([
        fp.signed_distance(occ[e:e + 1], x[e:e + 1], y[e:e + 1], yaw[e:e + 1])[0]
        for e in range(b)])
    check("batched equals one-at-a-time",
          torch.allclose(batched, singles, atol=1e-6),
          f"max diff {float((batched - singles).abs().max()):.2e}")

    empty = torch.zeros(b, n, n, dtype=torch.bool)
    d = fp.signed_distance(empty, x, y, yaw)
    check("an empty world saturates at the window, never inf",
          bool((d == fp.window_m).all()), f"got {float(d.min()):.3f}")

    corners = fp.corners(x, y, yaw)
    side = (corners[:, 0] - corners[:, 1]).norm(dim=-1)
    check("corner geometry has the right width",
          torch.allclose(side, torch.full_like(side, S.WIDTH_M), atol=1e-5),
          f"got {float(side[0]):.4f}, want {S.WIDTH_M:.4f}")


def main():
    print("=" * 74)
    print("footprint.py - rectangle vs disc, verified against brute force")
    print("=" * 74)
    print(f"  {RectFootprint()}")
    test_sdf()
    test_rotation()
    test_collision_bruteforce()
    test_clearance_bruteforce()
    test_gap_traversal()
    test_pivot_sweeps_radius()
    test_batching()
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
