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
    # nose-on the long half-extent faces it; side-on the short one does.
    # BODY OFFSET: the rectangle is not centred on (x, y). At yaw 0 the box
    # sits `body_offset_x` along +X, so the gap to an obstacle on +X grows
    # by that much; at yaw 90 the offset is along +Y and the obstacle on +X
    # is unaffected in range, so only the half-extent changes.
    off = fp.body_offset_x
    want0 = 0.20 - off - 0.5 * S.LENGTH_M
    want90 = 0.20 - 0.5 * S.WIDTH_M
    check("facing the obstacle uses the LONG half-extent",
          abs(d0 - want0) < 0.02, f"got {d0:+.4f}, want {want0:+.4f}")
    check("side-on uses the SHORT half-extent",
          abs(d90 - want90) < 0.02, f"got {d90:+.4f}, want {want90:+.4f}")
    # With a symmetric box this gap is exactly (length - width)/2. The body
    # offset subtracts from it, because turning side-on also swings the box
    # off the obstacle's bearing. Written as the derivation, not a constant,
    # so it stays checkable if the offset ever changes again.
    want_gap = 0.5 * (S.LENGTH_M - S.WIDTH_M) + off
    check("heading still changes clearance, by (length-width)/2 + offset",
          abs((d90 - d0) - want_gap) < 0.02 and (d90 - d0) > 0.01,
          f"{d90 - d0:.4f} m, want {want_gap:.4f} "
          f"= {(S.LENGTH_M - S.WIDTH_M) / 2:.4f} {off:+.4f}")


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
    # the rectangle is centred body_offset_x along the heading, NOT on (x, y)
    cx = x + fp.body_offset_x * torch.cos(yaw)
    cy = y + fp.body_offset_x * torch.sin(yaw)
    mismatch = 0
    for e in range(b):
        want = False
        for ix in range(n):
            for iy in range(n):
                if not bool(occ[e, ix, iy]):
                    continue
                px = (ix + 0.5) * res
                py = (iy + 0.5) * res
                if ref_point_to_rect(px, py, float(cx[e]), float(cy[e]),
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
    cx = x + fp.body_offset_x * torch.cos(yaw)
    cy = y + fp.body_offset_x * torch.sin(yaw)

    worst = 0.0
    for e in range(b):
        best = fp.window_m
        for ix in range(n):
            for iy in range(n):
                if not bool(occ[e, ix, iy]):
                    continue
                d = ref_point_to_rect((ix + 0.5) * res, (iy + 0.5) * res,
                                      float(cx[e]), float(cy[e]),
                                      float(yaw[e]),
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
    check("narrowest corridor the rectangle takes is within two cells of its width",
          S.WIDTH_M <= rect_min <= S.WIDTH_M + 2 * res + 1e-9,
          f"{rect_min:.2f} m vs width {S.WIDTH_M:.4f} m (+ two 5 cm cells)")
    check("the disc needs roughly its full diameter",
          abs(disc_min - 2 * disc_r) < res + 1e-9,
          f"{disc_min:.2f} m vs diameter {2 * disc_r:.4f} m")
    check("so the rectangle unlocks narrower gaps than the disc, 1.44:1 body since 2026-11-03",
          disc_min / rect_min > 1.1,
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


# --------------------------------------------------------------------------
# 8. THE ROTATION CENTRE (aug20night 2.2, still open)
# --------------------------------------------------------------------------


def test_body_offset():
    print("\n8. body offset: where the chassis sits vs the point it turns about")
    import sim.tank_spec_sim as SS
    fp0 = RectFootprint(res=0.05, body_offset_x=0.0)
    check("the shipped offset is the measured +0.021, not the old symmetric 0",
          abs(SS.BODY_OFFSET_X_M - 0.021) < 1e-9,
          f"BODY_OFFSET_X_M {SS.BODY_OFFSET_X_M:+.4f} m: the rotation centre "
          f"sits 2.1 cm behind the geometric centre (tape 0.0800 to the "
          f"LiDAR, pivot fit 0.101)")
    check("the default RectFootprint picks it up without being told",
          abs(RectFootprint(res=0.05).body_offset_x - SS.BODY_OFFSET_X_M) < 1e-12)
    check("SWEPT_RADIUS_M is DERIVED from it, never typed",
          abs(SS.SWEPT_RADIUS_M - RectFootprint(res=0.05).swept_radius()) < 1e-9,
          f"{SS.SWEPT_RADIUS_M:.4f} m vs FOOTPRINT_RADIUS_M "
          f"{SS.FOOTPRINT_RADIUS_M:.4f} m")
    # THE TIE THAT KEEPS THE LIDAR WHERE IT PHYSICALLY IS. The ray origin is
    # placed from the ROTATION centre; the tape was taken from the CHASSIS
    # centre. Both must be satisfied at once.
    import sensor_fan as _FAN
    ahead = _FAN.SENSOR_FORWARD_OFFSET_M - SS.BODY_OFFSET_X_M
    check("rays originate 0.09 m ahead of the CHASSIS centre, as tape-measured",
          abs(ahead - SS.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M) < 1e-6,
          f"{_FAN.SENSOR_FORWARD_OFFSET_M:.4f} from the rotation centre "
          f"+ {abs(SS.BODY_OFFSET_X_M):.4f} = {ahead:.4f} m")
    nose = 0.5 * SS.LENGTH_M - ahead
    check("which puts the LiDAR inside the chassis, not off the nose",
          0.0 < nose < 0.5 * SS.LENGTH_M,
          f"{nose * 100:.1f} cm behind the front face of a "
          f"{SS.LENGTH_M * 100:.1f} cm chassis")
    r0 = fp0.swept_radius()
    check("centred, every corner sweeps the bounding radius",
          abs(r0 - S.FOOTPRINT_RADIUS_M) < 1e-9,
          f"{r0:.4f} m == FOOTPRINT_RADIUS_M {S.FOOTPRINT_RADIUS_M:.4f}")

    # the value implied by the two LiDAR measurements: tape says 0.0900 m from
    # the GEOMETRIC centre, the 144-sample pivot fit says 0.0575 m from the
    # ROTATION centre, so the rotation centre is 0.0325 m ahead of geometric
    off = -0.0325
    fp1 = RectFootprint(res=0.05, body_offset_x=off)
    r1 = fp1.swept_radius()
    check("offsetting the chassis makes the trailing corner sweep WIDER",
          r1 > r0, f"{r0:.4f} -> {r1:.4f} m ({(r1 / r0 - 1) * 100:+.1f}%, "
                   f"{(r1 - r0) * 1000:.1f} mm further out)")
    check("and that is more than half a grid cell, so it is not rounding",
          (r1 - r0) > 0.5 * 0.05,
          f"{(r1 - r0) * 1000:.1f} mm vs a 25 mm half-cell")

    # it must actually move the collision geometry, not just a reported number
    occ = torch.zeros((1, 40, 40), dtype=torch.bool)
    occ[0, 15, 20] = True                       # a cell BEHIND the origin
    x = torch.tensor([1.0]); y = torch.tensor([1.025]); yaw = torch.zeros(1)
    d0 = float(fp0.clearance(occ, x, y, yaw))
    d1 = float(fp1.clearance(occ, x, y, yaw))
    check("a cell behind the tank is CLOSER once the box shifts back",
          d1 < d0 - 0.02,
          f"clearance {d0:.4f} m centred -> {d1:.4f} m offset "
          f"({(d0 - d1) * 1000:.1f} mm nearer)")
    # and the corners the viewer and the tests draw must agree with it
    c0 = fp0.corners(x, y, yaw)[0]
    c1 = fp1.corners(x, y, yaw)[0]
    # THE BEARING ORIGIN. Clearance is measured to the rectangle; the
    # bearing must be measured from wherever the rays are cast, or the
    # observability gate charges for things the fan never looked at.
    occ2 = torch.zeros((1, 60, 60), dtype=torch.bool)
    # an obstacle 0.25 m out at 60 deg from the chassis centre, tank at yaw 0
    rr, th = 0.25, math.radians(60.0)
    cxw = 1.5 + fp1.body_offset_x
    ox, oy = cxw + rr * math.cos(th), 1.5 + rr * math.sin(th)
    occ2[0, int(ox / 0.05), int(oy / 0.05)] = True
    x2 = torch.tensor([1.5]); y2 = torch.tensor([1.5]); yaw2 = torch.zeros(1)
    _, b_body = fp1.clearance_and_bearing(occ2, x2, y2, yaw2)
    _, b_sens = fp1.clearance_and_bearing(
        occ2, x2, y2, yaw2, bearing_from_x=_FAN.SENSOR_FORWARD_OFFSET_M)
    half_fan = 0.5 * _FAN.FAN_DEG
    check("bearing from the SENSOR differs materially from the body bearing",
          abs(math.degrees(float(b_sens - b_body))) > 10.0,
          f"body {math.degrees(float(b_body)):.1f} deg vs sensor "
          f"{math.degrees(float(b_sens)):.1f} deg, "
          f"{abs(math.degrees(float(b_sens - b_body))):.1f} deg apart at "
          f"{rr:.2f} m")
    check("and it flips the fan observability gate at close range",
          (abs(math.degrees(float(b_body))) <= half_fan)
          != (abs(math.degrees(float(b_sens))) <= half_fan),
          f"+/-{half_fan:.0f} deg fan: body says "
          f"{'inside' if abs(math.degrees(float(b_body))) <= half_fan else 'outside'}"
          f", sensor says "
          f"{'inside' if abs(math.degrees(float(b_sens))) <= half_fan else 'outside'}"
          f" - `approach` must use the sensor one or it charges for what the "
          f"fan never looked at")
    # far away the two agree, which is the sanity half of the same check
    occ3 = torch.zeros((1, 60, 60), dtype=torch.bool)
    ox3, oy3 = cxw + 1.5 * math.cos(th), 1.5 + 1.5 * math.sin(th)
    occ3[0, int(ox3 / 0.05), int(oy3 / 0.05)] = True
    fp_far = RectFootprint(res=0.05, window_m=2.0)
    _, f_body = fp_far.clearance_and_bearing(occ3, x2, y2, yaw2)
    _, f_sens = fp_far.clearance_and_bearing(
        occ3, x2, y2, yaw2, bearing_from_x=_FAN.SENSOR_FORWARD_OFFSET_M)
    check("at 1.5 m the parallax is small, as it should be",
          abs(math.degrees(float(f_sens - f_body))) < 5.0,
          f"{abs(math.degrees(float(f_sens - f_body))):.1f} deg apart")

    check("corners() moves by exactly the offset, so drawings stay honest",
          abs(float(c1[:, 0].mean() - c0[:, 0].mean()) - off) < 1e-6,
          f"mean corner x moved {float(c1[:, 0].mean() - c0[:, 0].mean()):+.4f} m")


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
    test_body_offset()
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
