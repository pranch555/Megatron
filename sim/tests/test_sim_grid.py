"""Verification for sim/sim_grid.py.

The claim this module has to earn is that a simulated ray means the same thing
as a ray on the robot. So the central test drives the DEPLOYED extractor
(`ray_extractor.OccupancyGrid`, numpy, already verified against the analytic
sim) and this batched torch grid over identical scenes and compares them.

  1. ray marching agrees with the deployed extractor, cell for cell
  2. the measured coverage signature is reproduced: 180 deg forward visible,
     the rear arc blind, and the rear filling once the robot pivots
  3. visibility marking: occluded space is never marked observed
  4. the validity flag separates "clear" from "never looked"
  5. accumulation and memory: obstacles persist after they leave view
  6. decay forgets, and OCCUPIED_AT gates
  7. the sensor forward offset is modelled
  8. batching, resets and determinism

Run:
    /mnt/ssd/simTankJetson/.venv/bin/python sim/tests/test_sim_grid.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import sensor_fan as FAN                                    # noqa: E402
from ray_extractor import OccupancyGrid                     # noqa: E402
from sim.sim_grid import (                                  # noqa: E402
    OCCUPIED_AT, RAY_MAX, RESOLUTION, SELF_RADIUS,
    SENSOR_FORWARD_OFFSET_M, SimOccupancyGrid,
)

FAILURES = []
N = 160                      # 8 m at 5 cm, the deployment window size
ORIGIN = -4.0                # so world (0,0) sits at the grid centre


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


def make_grid(n_envs=1, **kw):
    return SimOccupancyGrid(n_envs, N, res=RESOLUTION,
                            origin_x=ORIGIN, origin_y=ORIGIN, **kw)


def truth_from_boxes(boxes, n_envs=1):
    """(B, N, N) ground-truth occupancy from a list of (xmin,xmax,ymin,ymax)."""
    occ = torch.zeros(n_envs, N, N, dtype=torch.bool)
    xs = ORIGIN + (torch.arange(N).float() + 0.5) * RESOLUTION
    ys = ORIGIN + (torch.arange(N).float() + 0.5) * RESOLUTION
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    for (x0, x1, y0, y1) in boxes:
        m = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
        occ |= m.unsqueeze(0)
    return occ


# --------------------------------------------------------------------------
# 1. agreement with the deployed extractor
# --------------------------------------------------------------------------

def test_matches_deployed_extractor():
    print("\n1. ray marching vs the deployed ray_extractor.py, same scenes")
    rng = np.random.default_rng(11)
    worst = 0.0
    total = 0
    mismatched = 0

    for trial in range(24):
        # A random scene of axis-aligned boxes.
        boxes = []
        for _ in range(int(rng.integers(1, 6))):
            cx, cy = rng.uniform(-2.5, 2.5, size=2)
            w, h = rng.uniform(0.2, 0.9, size=2)
            boxes.append((cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2))
        truth = truth_from_boxes(boxes)

        # Deployed grid: force exactly the same occupied cells solid, so the
        # comparison is of the MARCHING, not of the cloud insertion.
        dep = OccupancyGrid(resolution=RESOLUTION, window_m=8.0, decay=1.0)
        dep.recenter((0.0, 0.0))
        occ_idx = torch.nonzero(truth[0])
        for iy, ix in occ_idx.tolist():
            wx = ORIGIN + (ix + 0.5) * RESOLUTION
            wy = ORIGIN + (iy + 0.5) * RESOLUTION
            dep.mark_occupied(wx, wy)

        # Sim grid: bypass the sensor and set the same cells solid.
        sim = make_grid()
        sim.grid[0][truth[0]] = 5.0
        sim.observed[0, :, :] = True

        for _ in range(6):
            rx, ry = rng.uniform(-1.5, 1.5, size=2)
            yaw = float(rng.uniform(-math.pi, math.pi))
            if truth[0, int((ry - ORIGIN) / RESOLUTION),
                     int((rx - ORIGIN) / RESOLUTION)]:
                continue                              # robot inside a box

            want = dep.extract_rays((rx, ry), yaw, ray_count=32,
                                    max_range=RAY_MAX)
            got, _ = sim.rays(torch.tensor([rx]), torch.tensor([ry]),
                              torch.tensor([yaw]), 32, max_range=RAY_MAX)
            got = got[0].numpy()
            err = np.abs(got - want)
            worst = max(worst, float(err.max()))
            total += 32
            mismatched += int((err > 1e-5).sum())

    check("32 rays agree with the deployed extractor exactly",
          mismatched == 0,
          f"{mismatched} of {total} rays differ, worst {worst:.4f} m")
    check("and enough poses were exercised", total >= 3000,
          f"{total} rays compared")


# --------------------------------------------------------------------------
# 2. the measured coverage signature
# --------------------------------------------------------------------------

def test_coverage_signature():
    print("\n2. reproducing the measured coverage: forward visible, rear blind")
    # A room with walls, so rays terminate and the pattern is unambiguous.
    truth = truth_from_boxes([(-3.5, 3.5, -3.5, -3.4), (-3.5, 3.5, 3.4, 3.5),
                              (-3.5, -3.4, -3.5, 3.5), (3.4, 3.5, -3.5, 3.5)])
    g = make_grid()
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0]); yaw = torch.tensor([0.0])

    # 5 scans, not 3: OCCUPIED_AT is 3.0 since the 2026-08-19 map-hygiene
    # sync, and the seen-decay shaves each vote, so 3 consecutive scans
    # reach only 2.94. A wall that has not confirmed reads as a miss, and
    # its ray's validity then depends on the occluded space behind it.
    g.prefill(truth, rx, ry, yaw, scans=5)
    dist, valid = g.rays(rx, ry, yaw, 16)
    v = valid[0].numpy()

    n_valid = int(v.sum())
    _exp = [i for i in range(16)
            if abs(((i * 22.5 + 180.0) % 360.0) - 180.0) > 0.5 * FAN.LIVE_FOV_DEG]
    check("standing still, only the sectors behind the live FOV are blind",
          n_valid == 16 - len(_exp), f"got {n_valid}, expected {16 - len(_exp)}")

    blind = sorted(int(i) for i in np.nonzero(~v)[0])
    check("and the blind arc is the blocked rear, derived from the FOV",
          blind == _exp, f"got {blind}, expected {_exp}")

    # Pivoting must fill the rear, which is what proves grid memory is doing
    # the work rather than the sensor.
    for k in range(16):
        g.update(truth, rx, ry, torch.tensor([k * 2 * math.pi / 16]))
    _, valid2 = g.rays(rx, ry, yaw, 16)
    check("after a pivot scan every sector is valid, exactly as the robot "
          "behaves once it turns",
          int(valid2[0].sum()) == 16, f"got {int(valid2[0].sum())}")

    # And a fresh grid must NOT start complete.
    g2 = make_grid()
    g2.prefill(truth, rx, ry, yaw, scans=1)
    check("a cold-start grid is incomplete, so episodes cannot begin with a "
          "map the robot would not have",
          int(g2.rays(rx, ry, yaw, 16)[1][0].sum()) < 16)

    g3 = make_grid()
    g3.prefill(truth, rx, ry, yaw, pivot=True)
    check("prefill(pivot=True) gives the post-startup-scan state",
          int(g3.rays(rx, ry, yaw, 16)[1][0].sum()) == 16)


# --------------------------------------------------------------------------
# 3. visibility marking and occlusion
# --------------------------------------------------------------------------

def test_occlusion():
    print("\n3. visibility marking respects occlusion")
    # A wall at x = 1.0 spanning y -1..1, robot at the origin facing +x.
    truth = truth_from_boxes([(1.0, 1.1, -1.0, 1.0)])
    g = make_grid()
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0]); yaw = torch.tensor([0.0])
    g.update(truth, rx, ry, yaw)

    def obs_at(x, y):
        ix = int((x - ORIGIN) / RESOLUTION)
        iy = int((y - ORIGIN) / RESOLUTION)
        return bool(g.observed[0, iy, ix])

    check("space in front of the wall is observed", obs_at(0.5, 0.0))
    check("the wall itself is observed", obs_at(1.05, 0.0))
    check("space BEHIND the wall is not observed, so occlusion is real",
          not obs_at(2.0, 0.0))
    check("space behind the robot is not observed, since the FOV is forward",
          not obs_at(-1.0, 0.0))
    check("space beyond max range is not observed", not obs_at(3.5, 0.0))

    # Space reached by looking AROUND the wall's edge must be visible. Pick a
    # target whose line of sight clears y = 1.0 at the wall plane: (1.5, 2.0)
    # crosses at y = 1.376 and is 2.47 m out, so it is genuinely reachable.
    # Note (2.0, 1.5) is NOT: it crosses at y = 0.766, squarely behind the
    # wall, so it must stay unobserved.
    check("space reached around the edge of the wall IS observed",
          obs_at(1.5, 2.0))
    check("but space behind the wall body stays unobserved even though it is "
          "off to the side",
          not obs_at(2.0, 1.5))


# --------------------------------------------------------------------------
# 4. the validity flag
# --------------------------------------------------------------------------

def test_validity_flag():
    print("\n4. validity separates 'clear' from 'never looked'")
    truth = truth_from_boxes([])                 # completely empty world
    g = make_grid()
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0]); yaw = torch.tensor([0.0])
    g.update(truth, rx, ry, yaw)

    dist, valid = g.rays(rx, ry, yaw, 16)
    d = dist[0].numpy(); v = valid[0].numpy()

    check("every ray reads max range in an empty world",
          bool(np.allclose(d, RAY_MAX)), f"got {d.min():.2f}..{d.max():.2f}")
    check("but only the forward ones are VALID, which is the distinction the "
          "robot could not previously make",
          v[0] and not v[8],
          f"forward valid={v[0]}, rear valid={v[8]}")
    check("identical distances, different meanings",
          d[0] == d[8] and v[0] != v[8])

    # A hit is always a valid observation. Four consecutive scans, because
    # a cell confirms only on renewed evidence (OCCUPIED_AT 3.0) - one
    # dense sweep must NOT paint a wall, which is the 2026-08-19 rule.
    truth = truth_from_boxes([(1.0, 1.2, -0.3, 0.3)])
    g2 = make_grid()
    for _ in range(4):
        g2.update(truth, rx, ry, yaw)
    dist2, valid2 = g2.rays(rx, ry, yaw, 16)
    check("a ray that hits something is always valid",
          bool(valid2[0, 0]) and float(dist2[0, 0]) < 1.2,
          f"dist {float(dist2[0, 0]):.3f}, valid {bool(valid2[0, 0])}")


# --------------------------------------------------------------------------
# 5. memory
# --------------------------------------------------------------------------

def test_memory():
    print("\n5. the grid remembers what the sensor can no longer see")
    truth = truth_from_boxes([(1.0, 1.3, -0.2, 0.2)])
    g = make_grid(decay=1.0)
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0])

    facing = torch.tensor([0.0])
    for _ in range(4):                 # 4 to confirm at OCCUPIED_AT 3.0
        g.update(truth, rx, ry, facing)
    d_seen, v_seen = g.rays(rx, ry, facing, 16)
    check("the box is seen while facing it",
          float(d_seen[0, 0]) < 1.2, f"{float(d_seen[0, 0]):.3f} m")

    # Turn 180 degrees. The box is now behind and outside the sensor FOV, but
    # the ray toward it must still report it.
    away = torch.tensor([math.pi])
    g.update(truth, rx, ry, away)
    d_away, v_away = g.rays(rx, ry, away, 16)
    check("after turning away, the ray toward the box STILL reports it, "
          "because the grid remembers",
          float(d_away[0, 8]) < 1.2, f"{float(d_away[0, 8]):.3f} m")
    check("and that remembered reading is marked valid",
          bool(v_away[0, 8]))


# --------------------------------------------------------------------------
# 6. accumulation, decay and the occupancy threshold
# --------------------------------------------------------------------------

def test_accumulation():
    print("\n6. accumulation, decay and OCCUPIED_AT")
    truth = truth_from_boxes([(1.0, 1.3, -0.2, 0.2)])
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0]); yaw = torch.tensor([0.0])

    g = make_grid(decay=1.0)
    g.update(truth, rx, ry, yaw)
    peak1 = float(g.grid[0].max())
    check("one scan accumulates hits", peak1 >= 1.0, f"peak {peak1}")

    for _ in range(9):
        g.update(truth, rx, ry, yaw)
    check("accumulation clamps at HIT_MAX", float(g.grid[0].max()) <= 5.0 + 1e-6)
    check("a well-seen cell passes OCCUPIED_AT",
          bool((g.grid[0] >= OCCUPIED_AT).any()))

    # Decay must forget an obstacle that goes away.
    g2 = make_grid(decay=0.98)
    for _ in range(20):
        g2.update(truth, rx, ry, yaw)
    before = int(g2.occupied_mask()[0].sum())
    empty = truth_from_boxes([])
    for _ in range(400):
        g2.update(empty, rx, ry, yaw)
    after = int(g2.occupied_mask()[0].sum())
    check("decay eventually forgets an obstacle that has gone",
          after < before, f"{before} occupied cells -> {after}")

    # A single stray hit must not become an obstacle.
    g3 = make_grid(decay=1.0)
    g3.grid[0, 80, 80] = 1.0
    check("one stray hit is below OCCUPIED_AT and is not an obstacle",
          not bool(g3.occupied_mask()[0, 80, 80]))


# --------------------------------------------------------------------------
# 7. sensor mounting offset
# --------------------------------------------------------------------------

def test_sensor_offset():
    print("\n7. the sensor sits ahead of the centre of rotation")
    truth = truth_from_boxes([])
    g = make_grid()
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0])
    g.update(truth, rx, ry, torch.tensor([0.0]))

    # Facing +x, the sensor is at x = +0.0575. The observed region should
    # therefore extend slightly further forward than a centre-mounted one.
    row = int((0.0 - ORIGIN) / RESOLUTION)
    xs = [ORIGIN + (i + 0.5) * RESOLUTION for i in range(N)]
    obs = g.observed[0, row].numpy()
    far = max(x for x, o in zip(xs, obs) if o and x > 0)
    check("forward reach includes the mounting offset",
          far > RAY_MAX - 0.1 + SENSOR_FORWARD_OFFSET_M - 0.05,
          f"observed out to {far:.3f} m, sensor offset "
          f"{SENSOR_FORWARD_OFFSET_M} m")
    check("the offset is the measured value", SENSOR_FORWARD_OFFSET_M == 0.101)


# --------------------------------------------------------------------------
# 8. batching
# --------------------------------------------------------------------------

def test_batching():
    print("\n8. batching, resets and determinism")
    b = 16
    truth = truth_from_boxes([(1.0, 1.3, -0.2, 0.2)], n_envs=b)
    g = make_grid(n_envs=b)
    rx = torch.zeros(b); ry = torch.zeros(b); yaw = torch.zeros(b)
    g.update(truth, rx, ry, yaw)

    d, v = g.rays(rx, ry, yaw, 32)
    check("identical environments give identical rays",
          bool(torch.allclose(d, d[0].expand(b, -1), atol=0)))
    check("shapes are right", d.shape == (b, 32) and v.shape == (b, 32),
          f"{tuple(d.shape)}, {tuple(v.shape)}")

    g.reset_idx(torch.arange(0, 8))
    check("reset clears only the selected environments",
          bool(g.grid[:8].sum() == 0) and bool(g.grid[8:].sum() > 0))
    check("and clears their observed mask too",
          bool(~g.observed[:8].any()) and bool(g.observed[8:].any()))

    # Different yaws must give different coverage.
    g2 = make_grid(n_envs=4)
    truth4 = truth_from_boxes([(-3.5, 3.5, -3.5, -3.4), (-3.5, 3.5, 3.4, 3.5),
                               (-3.5, -3.4, -3.5, 3.5), (3.4, 3.5, -3.5, 3.5)],
                              n_envs=4)
    yaws = torch.tensor([0.0, math.pi / 2, math.pi, -math.pi / 2])
    for _ in range(5):          # confirm the walls; see OCCUPIED_AT 3.0
        g2.update(truth4, torch.zeros(4), torch.zeros(4), yaws)
    # Extract at each env's OWN heading, as the task does: rays and the
    # cloud that filled the grid share one origin, the sensor. (Extracting
    # at yaw 0 after filling at yaw pi would put the sensor 0.115 m from
    # where it looked - real parallax, but not what this check is about.)
    _, vv_own = g2.rays(torch.zeros(4), torch.zeros(4), yaws, 16)
    _nv = 16 - sum(abs(((i * 22.5 + 180.0) % 360.0) - 180.0) > 0.5 * FAN.LIVE_FOV_DEG
                   for i in range(16))
    check("every heading reproduces the same robot-frame signature",
          bool((vv_own.sum(dim=1) == _nv).all()),
          f"counts {vv_own.sum(dim=1).tolist()}")
    _, vv = g2.rays(torch.zeros(4), torch.zeros(4), torch.zeros(4), 16)
    blind_sets = [tuple(i for i in range(16) if not bool(vv[e, i]))
                  for e in range(4)]
    check("and in the WORLD frame each heading observed a different arc",
          len(set(blind_sets)) == 4, f"{blind_sets}")
    counts = vv_own.sum(dim=1)
    check("each heading sees a different set of sectors",
          bool((counts == _nv).all()) and not bool(
              torch.equal(vv[0], vv[2])),
          f"valid counts {counts.tolist()}")


def test_view_model_forgets_like_the_robot():
    """CLAUDE.md 49: the sim mirrors what ray_extractor_v2 may FORGET.

    Before this, the view model faded only what it marked seen, beyond the
    dead zone and up to an in-band hit, so a mover's trail near the tank or
    over open floor stayed forever, while the robot clears it."""
    print("\n9. the view model forgets what the robot forgets")
    import ray_extractor_v2 as RX2
    import sim.sim_grid as SG
    check("FLOOR_FADE_FRAC and RAY_MIN_M are the robot's",
          SG.FLOOR_FADE_FRAC == RX2.FLOOR_FADE_FRAC
          and SG.RAY_MIN_M == RX2.RAY_MIN_M,
          f"sim {SG.FLOOR_FADE_FRAC}/{SG.RAY_MIN_M}, robot "
          f"{RX2.FLOOR_FADE_FRAC}/{RX2.RAY_MIN_M}")
    rx = torch.tensor([0.0]); ry = torch.tensor([0.0]); yaw = torch.tensor([0.0])
    near_x = SENSOR_FORWARD_OFFSET_M + 0.25           # 0.25 m ahead of the sensor

    def cell(x, y=0.0):
        return int((x - ORIGIN) // RESOLUTION), int((y - ORIGIN) // RESOLUTION)

    def run(truth, view_model, frac, scans=60, x=near_x):
        old = SG.FLOOR_FADE_FRAC
        SG.FLOOR_FADE_FRAC = frac
        try:
            torch.manual_seed(0)                      # the hit draws, identical per run
            g = make_grid(view_model=view_model, decay=0.98)
            ix, iy = cell(x)
            g.grid[0, iy, ix] = 5.0                   # painted by something
            for _ in range(scans):
                g.update(truth, rx, ry, yaw)
            return float(g.grid[0, iy, ix]), g
        finally:
            SG.FLOOR_FADE_FRAC = old

    empty = truth_from_boxes([])
    v, _ = run(empty, True, RX2.FLOOR_FADE_FRAC)
    v0, _ = run(empty, True, 0.0)
    check("open floor ahead: a departed thing 0.25 m ahead is FORGOTTEN",
          v < OCCUPIED_AT, f"hits {v:.2f} after 60 scans")
    check("and with the floor rule off it is not, which was the old sim",
          v0 >= OCCUPIED_AT, f"hits {v0:.2f}")

    wall = truth_from_boxes([(1.10, 1.20, -1.0, 1.0)])
    vw, _ = run(wall, True, 0.0)
    ve, _ = run(wall, False, 0.0)
    check("a wall 1.0 m ahead anchors the near fade (the robot's 20.3 rule)",
          vw < OCCUPIED_AT, f"hits {vw:.2f}")
    check("which the exact view, the sim's old rule, does not do",
          ve >= OCCUPIED_AT, f"hits {ve:.2f}")

    for x, label in ((near_x, "0.25 m"),
                     (SENSOR_FORWARD_OFFSET_M + 0.60, "0.60 m")):
        ix, iy = cell(x)                              # a box ON the probed cell
        cx = ORIGIN + (ix + 0.5) * RESOLUTION
        cy = ORIGIN + (iy + 0.5) * RESOLUTION
        box = truth_from_boxes([(cx - 0.026, cx + 0.026, cy - 0.026, cy + 0.026)])
        vs, _ = run(box, True, RX2.FLOOR_FADE_FRAC, x=x)
        check(f"a REAL obstacle {label} ahead that stays is never forgotten",
              vs >= OCCUPIED_AT, f"hits {vs:.2f}")

    _, ga = run(wall, True, RX2.FLOOR_FADE_FRAC, scans=30)
    _, gb = run(wall, True, 0.0, scans=30)
    check("forgetting never claims new free space: `observed` is identical",
          torch.equal(ga.observed, gb.observed))


def main():
    print("=" * 74)
    print("sim/sim_grid.py verification")
    print("=" * 74)
    test_matches_deployed_extractor()
    test_coverage_signature()
    test_occlusion()
    test_validity_flag()
    test_memory()
    test_accumulation()
    test_sensor_offset()
    test_batching()
    test_view_model_forgets_like_the_robot()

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
