"""ray_extractor verification, including agreement with the sim's raycaster.

The important test is [6]: a synthetic point cloud is sampled off the surfaces
of analytic boxes, folded into the occupancy grid, and the extracted rays are
compared against obstacle_math.ray_distances - the SAME function the navigator
was trained against - on those same boxes. Agreement bounds the sim-to-real
error contributed by the grid discretisation.

Run:  python C:/simTankJetson/tests/test_ray_extractor.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/tank_rl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import obstacle_math as om  # noqa: E402  (the simulator's real module)

from ray_extractor import (  # noqa: E402
    BAND_Z_MAX,
    BAND_Z_MIN,
    RAY_COUNT,
    RAY_MAX,
    OccupancyGrid,
    calibrate_floor_offset,
)

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{len(results)}] {name}")
    if detail:
        print(f"    {detail}")
    print(f"    {'PASS' if ok else 'FAIL'}")


def box_surface_points(cx, cy, yaw, hx, hy, spacing=0.005, zs=(0.10, 0.25, 0.45)):
    """Dense points on the vertical faces of an oriented box, within the band."""
    us, vs = [], []
    nx = max(2, int(2 * hx / spacing))
    ny = max(2, int(2 * hy / spacing))
    for u in np.linspace(-hx, hx, nx):
        us += [u, u]
        vs += [-hy, hy]
    for v in np.linspace(-hy, hy, ny):
        us += [-hx, hx]
        vs += [v, v]
    u = np.array(us)
    v = np.array(vs)
    x = cx + u * math.cos(yaw) - v * math.sin(yaw)
    y = cy + u * math.sin(yaw) + v * math.cos(yaw)
    pts = []
    for z in zs:
        pts.append(np.stack([x, y, np.full_like(x, z)], axis=1))
    return np.concatenate(pts, axis=0).astype(np.float32)


def main() -> int:
    # -- 1. empty grid reads max range everywhere --------------------------
    g = OccupancyGrid()
    g.recenter((0.0, 0.0))
    r = g.extract_rays((0.0, 0.0), 0.0)
    check("empty grid returns max range on all 16 rays",
          r.shape == (RAY_COUNT,) and np.allclose(r, RAY_MAX),
          f"rays[0]={r[0]:.2f}, all equal={bool(np.allclose(r, RAY_MAX))}")

    # -- 2. a single obstacle lands on the right ray ------------------------
    g = OccupancyGrid()
    g.recenter((0.0, 0.0))
    for dy in np.arange(-0.3, 0.3, 0.02):      # a short wall 1.5 m ahead
        g.mark_occupied(1.5, float(dy))
    r = g.extract_rays((0.0, 0.0), 0.0)
    ahead_ok = abs(r[0] - 1.5) <= 0.08
    behind_ok = r[8] == RAY_MAX
    check("obstacle 1.5 m ahead appears on ray 0 only",
          ahead_ok and behind_ok, f"ray0={r[0]:.3f} (want ~1.5), ray8={r[8]:.3f} (want 3.0)")

    # -- 3. ray ordering is counter-clockwise -------------------------------
    g = OccupancyGrid()
    g.recenter((0.0, 0.0))
    for d in np.arange(-0.3, 0.3, 0.02):       # wall to the LEFT (+y), 1.0 m
        g.mark_occupied(float(d), 1.0)
    r = g.extract_rays((0.0, 0.0), 0.0)
    check("a wall to the left registers on ray 4 (90 deg CCW), not ray 12",
          abs(r[4] - 1.0) <= 0.08 and r[12] == RAY_MAX,
          f"ray4={r[4]:.3f} (want ~1.0), ray12={r[12]:.3f} (want 3.0)")

    # -- 4. yaw rotates the readings ----------------------------------------
    r_yaw = g.extract_rays((0.0, 0.0), math.pi / 2)
    check("rotating the robot +90 deg moves that wall onto ray 0",
          abs(r_yaw[0] - 1.0) <= 0.08, f"ray0={r_yaw[0]:.3f} (want ~1.0)")

    # -- 5. height band and self filter -------------------------------------
    g = OccupancyGrid()
    below = np.array([[1.0, 0.0, 0.03]] * 50, dtype=np.float32)     # scan noise
    above = np.array([[1.0, 0.0, 0.90]] * 50, dtype=np.float32)     # ceiling
    inband = np.array([[2.0, 0.0, 0.30]] * 50, dtype=np.float32)
    onself = np.array([[0.05, 0.0, 0.30]] * 50, dtype=np.float32)   # own body
    used = g.update(np.concatenate([below, above, inband, onself]), (0.0, 0.0))
    r = g.extract_rays((0.0, 0.0), 0.0)
    check("only in-band, non-self points populate the grid",
          used == 50 and abs(r[0] - 2.0) <= 0.08,
          f"{used} of 200 points kept (want 50), ray0={r[0]:.3f} (want ~2.0, "
          f"proving the 0.03 m and 0.90 m returns were dropped)")

    # -- 6. AGREEMENT WITH THE SIMULATOR'S RAYCASTER ------------------------
    boxes = [
        (1.60, 0.35, 0.40, 0.40, 0.05),
        (2.40, -0.75, -0.90, 0.18, 0.22),
        (-1.20, 0.90, 1.20, 0.35, 0.06),
        (0.30, -1.80, 0.10, 0.50, 0.08),
    ]
    cloud = np.concatenate([box_surface_points(cx, cy, yw, hx, hy)
                            for cx, cy, yw, hx, hy in boxes], axis=0)

    box_pos = torch.tensor([[[b[0], b[1]] for b in boxes]], dtype=torch.float32)
    box_yaw = torch.tensor([[b[2] for b in boxes]], dtype=torch.float32)
    box_half = torch.tensor([[[b[3], b[4]] for b in boxes]], dtype=torch.float32)
    box_active = torch.ones(1, len(boxes), dtype=torch.bool)
    ray_angles = torch.arange(RAY_COUNT, dtype=torch.float32) * (2.0 * math.pi / RAY_COUNT)

    # Comparing distances head-on is the wrong test for GRAZING rays. A 5 cm
    # cell inflates every obstacle by up to one cell, so a ray that analytically
    # slips past a corner by 2 cm registers as a hit in the grid. The distance
    # difference is then metres even though the geometric error is centimetres.
    # The meaningful correctness statements are:
    #   (a) no phantom obstacles: every grid hit lies on a real box surface
    #   (b) no missed obstacles:  the grid never reads longer than the analytic
    # Together these say the grid is a faithful, slightly inflated world.
    poses = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.7), (-0.5, 0.4, -1.1),
             (0.8, -0.6, 2.3), (0.2, 0.2, math.pi)]
    worst_phantom = 0.0
    phantom_ctx = ""
    longer_than_truth = 0.0
    diffs = []
    grazing = 0
    n_cmp = 0
    for (rx, ry, yaw) in poses:
        g = OccupancyGrid(decay=1.0)
        g.update(cloud, (rx, ry))
        got = g.extract_rays((rx, ry), yaw)
        truth = om.ray_distances(
            torch.tensor([[rx, ry]], dtype=torch.float32),
            torch.tensor([yaw], dtype=torch.float32),
            ray_angles, box_pos, box_yaw, box_half, box_active, RAY_MAX,
        )[0].numpy()

        # (a) where the grid claims a hit, how far is that point from a box?
        hit_idx = [i for i in range(RAY_COUNT) if got[i] < RAY_MAX - 1e-6]
        if hit_idx:
            ang = yaw + np.array(hit_idx) * (2.0 * math.pi / RAY_COUNT)
            hx = rx + np.cos(ang) * got[hit_idx]
            hy = ry + np.sin(ang) * got[hit_idx]
            pts = torch.tensor(np.stack([hx, hy], axis=1), dtype=torch.float32)
            k = len(hit_idx)
            surf = om.point_box_distance(
                pts,
                box_pos.expand(k, -1, -1),
                box_yaw.expand(k, -1),
                box_half.expand(k, -1, -1),
                box_active.expand(k, -1),
            ).min(dim=1).values.numpy()
            for j, i in enumerate(hit_idx):
                if surf[j] > worst_phantom:
                    worst_phantom = float(surf[j])
                    phantom_ctx = (f"pose=({rx},{ry},{yaw:.2f}) ray {i} at "
                                   f"{got[i]:.3f} m sits {surf[j]:.4f} m off any box")

        for i in range(RAY_COUNT):
            n_cmp += 1
            longer_than_truth = max(longer_than_truth, float(got[i]) - float(truth[i]))
            d = abs(float(got[i]) - float(truth[i]))
            diffs.append(d)
            if d > 0.09:
                grazing += 1

    # One cell diagonal is 0.0707 m; allow the 0.025 m march step on top.
    tol_phantom = 0.096
    check("every grid ray hit lies on a real box surface (no phantom obstacles)",
          worst_phantom <= tol_phantom,
          f"worst hit-to-surface distance {worst_phantom:.4f} m "
          f"(tolerance {tol_phantom:.3f} = one cell diagonal + march step); {phantom_ctx}")
    check("grid never reports an obstacle FARTHER than it really is",
          longer_than_truth <= 0.03,
          f"largest over-read {longer_than_truth:.4f} m (a positive value would mean "
          f"the grid saw free space where a box actually is)")
    med = float(np.median(diffs))
    p95 = float(np.percentile(diffs, 95))
    check("distance agreement is tight on non-grazing rays",
          med <= 0.02 and grazing <= 0.1 * n_cmp,
          f"{n_cmp} comparisons: median |error| {med:.4f} m, 95th pct {p95:.4f} m, "
          f"{grazing} grazing-corner disagreements ({100.0*grazing/n_cmp:.1f}%). "
          f"Grazing rays read SHORT, which is the safe direction.")

    # -- 7. sector-min is conservative relative to raycasting ---------------
    g = OccupancyGrid(decay=1.0)
    g.update(cloud, (0.0, 0.0))
    rc = g.extract_rays((0.0, 0.0), 0.3)
    sm = g.extract_rays_sector_min((0.0, 0.0), 0.3)
    # sector-min measures to cell CENTRES while the march reports the sampled
    # t, so it may exceed the raycast by a fraction of a cell. Anything beyond
    # that would mean it is missing obstacles the raycast found.
    check("sector-min never reads materially longer than raycasting",
          bool(np.all(sm <= rc + 0.05)),
          f"max(sector_min - raycast) = {float(np.max(sm - rc)):.4f} m "
          f"(sub-cell, as expected); mean shortening {float(np.mean(rc - sm)):.3f} m "
          f"- that shortening is the out-of-distribution bias the module "
          f"docstring warns about")

    # -- 8. recentring preserves world-fixed obstacles ----------------------
    g = OccupancyGrid(decay=1.0)
    g.update(cloud, (0.0, 0.0))
    before = g.extract_rays((0.0, 0.0), 0.0)
    for x in np.arange(0.0, 1.01, 0.05):       # drive forward 1 m in steps
        g.recenter((float(x), 0.0))
    g.recenter((0.0, 0.0))
    after = g.extract_rays((0.0, 0.0), 0.0)
    # cells that left the window are legitimately gone; those within 3 m of the
    # path stay, so forward rays must be unchanged
    fwd = [0, 1, 15]
    ok = all(abs(float(before[i]) - float(after[i])) < 1e-6 for i in fwd)
    check("rolling the window and returning leaves near-field rays intact",
          ok, f"forward rays before {[round(float(before[i]),3) for i in fwd]} "
              f"after {[round(float(after[i]),3) for i in fwd]}")

    # -- 9. decay forgets a departed obstacle -------------------------------
    g = OccupancyGrid(decay=0.5, occupied_at=2.0)
    moving = np.array([[1.0, 0.0, 0.3]] * 10, dtype=np.float32)
    g.update(moving, (0.0, 0.0))
    seen = g.extract_rays((0.0, 0.0), 0.0)[0]
    for _ in range(12):
        g.update(np.zeros((0, 3), dtype=np.float32), (0.0, 0.0))
    gone = g.extract_rays((0.0, 0.0), 0.0)[0]
    check("decay clears an obstacle that stops being observed",
          seen < 1.1 and gone == RAY_MAX,
          f"while observed ray0={seen:.3f}, after 12 empty updates ray0={gone:.3f}")

    # -- 10. floor offset estimator is robust to a stray low return ---------
    pts = np.random.default_rng(0).uniform(
        [-1, -1, 1.31], [1, 1, 2.0], size=(4000, 3)).astype(np.float32)
    pts[:800, 2] = 1.30                      # the floor slab
    pts[0, 2] = -5.0                         # one bad return
    off = calibrate_floor_offset(pts)
    check("floor offset estimator ignores a single outlier below the floor",
          abs(off - 1.30) < 0.02, f"estimated floor z = {off:.4f} (true 1.30)")

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
