"""Verification for sim/camera_sim.py.

The claim this module has to earn is the OPPOSITE of the one sim_grid earns.
sim_grid must show the policy what the robot shows it; this must never show
the policy MORE. CLAUDE.md section 22 is fifty observation dims that were a
constant in training and a permanent near-field hazard field on the robot, at
a cost of two weeks of misdiagnosed overturning, and its cause was a height
gate one sigma below the floor's own noise.

  1. THE ORACLE. The cummax visibility model against a brute-force reference
     that walks the actual sight line sample by sample, over 400 random
     height fields, EXACTLY.
  2. the published tilt table is reproduced, and printed
  3. the floor blind disc is sqrt(min_range^2 - h^2), cross-checked against
     REALSENSE_PLAN 18.3's independently tabulated 0.332 m at h = 0.40
  4. AN EMPTY ROOM GIVES AN EMPTY CHANNEL, swept over tilts and seeds, with
     the measured false-fire rate printed - and the honest direction too, a
     real 5 cm object at 1.0 m IS reported
  5. both directions on the FOV and the minimum range: a thing the LiDAR
     cannot see IS seen, a thing outside the frame or inside the blind disc
     is NOT
  6. occlusion: a tall near object hides a short far one, measured
  7. the detection-range table, printed: which object classes reach how far
  8. mark_camera writes low_grid and cam_observed and NOTHING else
  9. the camera's floor reference is not the LiDAR's, and they are separate
     constants that must never be unified
 10. camera_low, both directions: False preserves the LiDAR's fold exactly,
     True stops the LiDAR eroding the camera's evidence
 11. cam_observed, the LOOKING potential query, determinism, and the cost of
     one fold at 4096 envs

Run:
    python3 sim/tests/test_camera_sim.py
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from sim import camera_sim as C                              # noqa: E402
from sim import tank_spec_sim as S                           # noqa: E402
from sim.sim_grid import (                                   # noqa: E402
    HIT_MAX, OCCUPIED_AT, RESOLUTION, SimOccupancyGrid,
)

FAILURES = []
N = 160                      # 8 m at 5 cm, the deployment window size
ORIGIN = -4.0                # so world (0, 0) sits at the grid centre
import sensor_fan as _FAN                       # noqa: E402  the scene was placed for the L2's ray origin
BAND_LO = 0.15               # mid of world_gen.BAND_LO_RANGE_M (0.05, 0.25)


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


def _gauss_tail(k):
    """P(N(0,1) > k), one sided. math.erfc, no scipy."""
    return 0.5 * math.erfc(k / math.sqrt(2.0))


def make_grid(n_envs=1, n=N, **kw):
    kw.setdefault("camera_low", True)
    return SimOccupancyGrid(n_envs, n, res=RESOLUTION,
                            origin_x=ORIGIN, origin_y=ORIGIN, **kw)


def cell(wx, wy):
    """world -> (iy, ix), the index order this grid and ray_extractor use."""
    ix = int(math.floor((wx - ORIGIN) / RESOLUTION))
    iy = int(math.floor((wy - ORIGIN) / RESOLUTION))
    return iy, ix


def nominal_cam(n_envs=1, seed=0, **kw):
    cam = C.CameraSensor(n_envs, seed=seed, **kw)
    cam.set_nominal()
    return cam


def park(cam, n_envs=1, x=0.0, y=0.0, yaw=0.0, pan=0.0, tilt=0.0):
    """Fill the whole lag ring with one pose, so the fold is not reading a
    stale slot. This is `prime_pose_ring`'s job and it is exercised here
    rather than assumed."""
    z = torch.zeros(n_envs)
    cam.prime_pose_ring(torch.arange(n_envs), z + x, z + y, z + yaw, pan, tilt)


# ---------------------------------------------------------------------------
# 1. THE ORACLE
# ---------------------------------------------------------------------------

def _brute_visible(heights, theta, h, phi, min_range, step, maxt):
    """The reference, ported verbatim from the verified prototype.

    For each cell, walk the sight line from the lens to that cell's TOP in
    fine steps and check nothing nearer pokes above it. No cummax, no running
    maximum, no shared code with the thing under test.
    """
    t = np.arange(1, len(heights) + 1) * step
    out = np.zeros(len(heights), dtype=bool)
    for i, (ti, zi) in enumerate(zip(t, heights)):
        e = np.arctan2(zi - h, ti)
        if not (-theta - phi <= e <= -theta + phi):
            continue
        if np.hypot(ti, zi - h) < min_range or ti > maxt:
            continue
        blocked = False
        for j in range(i):
            tj = t[j]
            z_line = h + (zi - h) * (tj / ti)     # height of the sight line
            if heights[j] > z_line + 1e-12:
                blocked = True
                break
        out[i] = not blocked
    return out


def test_oracle():
    print("\n1. THE ORACLE - cummax vs a sight-line walk")
    h = C.LENS_HEIGHT_M
    phi = 0.5 * math.radians(C.VFOV_DEG)
    mr = C.CAM_MIN_RANGE_M
    step = C.CAM_MARCH_STEP_M
    maxt = C.CAM_RAY_MAX_M
    n = int(maxt / step)
    t = torch.arange(1, n + 1, dtype=torch.float32) * step

    rng = np.random.default_rng(0)
    trials = 400
    mismatch = 0
    first = None
    n_vis = 0
    n_occluded = 0
    for _ in range(trials):
        heights = np.zeros(n)
        for _b in range(int(rng.integers(0, 6))):
            a = int(rng.integers(0, n))
            b = min(n, a + int(rng.integers(1, 12)))
            heights[a:b] = rng.uniform(0.02, 0.9)
        theta = math.radians(float(rng.uniform(0.0, 55.0)))
        ref = _brute_visible(heights, theta, h, phi, mr, step, maxt)
        got = C.horizon_visible(torch.tensor(heights, dtype=torch.float32),
                                t, theta, phi, h, mr, maxt).numpy()
        n_vis += int(ref.sum())
        # Cells that pass the FOV and the minimum range and are refused ONLY
        # by the horizon. If this stayed near zero the agreement above would
        # be about two implementations of "nothing is ever occluded".
        tt = np.arange(1, len(heights) + 1) * step
        ee = np.arctan2(heights - h, tt)
        elig = ((ee >= -theta - phi) & (ee <= -theta + phi)
                & (np.hypot(tt, heights - h) >= mr) & (tt <= maxt))
        n_occluded += int((elig & ~ref).sum())
        if not np.array_equal(ref, got):
            mismatch += 1
            if first is None:
                first = (np.where(ref != got)[0][:8].tolist(),
                         round(math.degrees(theta), 1))
    check(f"{trials - mismatch} of {trials} random height fields agree EXACTLY",
          mismatch == 0, f"first mismatch cells {first}")
    # A test that agrees because both sides always say False is worthless,
    # and one where nothing is ever occluded does not test the cummax at all.
    check(f"the reference was not vacuous: {n_vis} visible cells and "
          f"{n_occluded} refused BY THE HORIZON alone",
          n_vis > 10000 and n_occluded > 2000,
          f"visible {n_vis}, occluded {n_occluded}")

    # The batched path has to agree too, with a DIFFERENT tilt per row, or a
    # per-env FOV would be silently broadcast against the wrong axis.
    hs, ths = [], []
    for _ in range(64):
        z = np.zeros(n)
        a = int(rng.integers(0, n - 8))
        z[a:a + 5] = rng.uniform(0.05, 0.7)
        hs.append(z)
        ths.append(math.radians(float(rng.uniform(0.0, 55.0))))
    got = C.horizon_visible(torch.tensor(np.array(hs), dtype=torch.float32),
                            t, torch.tensor(ths, dtype=torch.float32),
                            phi, h, mr, maxt).numpy()
    ref = np.array([_brute_visible(hs[i], ths[i], h, phi, mr, step, maxt)
                    for i in range(64)])
    check("a BATCH with a different tilt per row agrees row for row",
          np.array_equal(ref, got),
          f"{int((ref != got).sum())} disagreeing cells")


# ---------------------------------------------------------------------------
# 2 and 3. the published table, and the blind disc
# ---------------------------------------------------------------------------

def test_reference_table():
    print("\n2. THE PUBLISHED TILT TABLE, reproduced and printed")
    h = C.LENS_HEIGHT_M
    phi = 0.5 * math.radians(C.VFOV_DEG)
    mr = C.CAM_MIN_RANGE_M
    step = C.CAM_MARCH_STEP_M
    maxt = C.CAM_RAY_MAX_M
    n = int(maxt / step)
    t = torch.arange(1, n + 1, dtype=torch.float32) * step
    blind = C.FLOOR_BLIND_DISC_M

    # sqrt(min_range^2 - h^2). CROSS-CHECK against REALSENSE_PLAN 18.3, which
    # tabulates "cam 0.40 m -> floor invisible within 0.332 m horizontally"
    # from a completely separate derivation.
    check("the floor blind disc is sqrt(min_range^2 - h^2), and is ZERO at "
          "the MEASURED 0.35 m minimum range because that is below the lens",
          blind == 0.0, f"{blind:.4f} at min_range {C.CAM_MIN_RANGE_M}")
    # The cross-check against REALSENSE_PLAN 18.3 uses the 0.52 SPEC figure as
    # a LITERAL on purpose: the plan's table was computed at the spec, so this
    # validates the FORMULA against an independent derivation and must not
    # follow CAM_MIN_RANGE_M around. It is the reason the formula was trusted
    # enough to act on when the measurement finally arrived.
    plan = math.sqrt(max(0.52 ** 2 - 0.40 ** 2, 0.0))
    check("and the formula reproduces REALSENSE_PLAN 18.3's 0.332 m at the "
          "0.40 m lens and 0.52 m spec range it was tabulated for",
          abs(plan - 0.332) < 5e-4, f"{plan:.4f}")

    print()
    print("   tilt   ground band reached      floor blind disc   "
          "sees a 5 cm object at")
    got = {}
    for tdeg in (0, 10, 20, 30, 40, 50):
        th = math.radians(tdeg)
        lo_ang, hi_ang = th - phi, th + phi     # depression, upper/lower edge
        near = h / math.tan(hi_ang) if hi_ang > 0 else float("inf")
        far = h / math.tan(lo_ang) if lo_ang > 1e-6 else float("inf")
        # One 5 cm cell at a time, marched through the module under test.
        eye = torch.zeros(n, n)
        eye.fill_diagonal_(0.05)
        vis = C.horizon_visible(eye, t, th, phi, h, mr, maxt)
        hits = torch.nonzero(vis.diagonal()).flatten()
        if hits.numel():
            r5 = (float(t[hits.min()]), float(t[hits.max()]))
        else:
            r5 = None
        got[tdeg] = r5
        band = (f"{max(near, blind):.2f} to {far:5.2f} m"
                if math.isfinite(far) else f"{max(near, blind):.2f} m outward")
        r5s = f"{r5[0]:.2f} to {r5[1]:.2f} m" if r5 else "nothing"
        print(f"   {tdeg:3d}    {band:22s} {blind:.3f} m            {r5s}")
    print()

    # THE REFERENCE IS DERIVED, NOT PUBLISHED, and that is a change made on
    # 2026-09-07. It used to be the pasted table
    #
    #     {0: (0.65, 3.00), 20: (0.40, 3.00), 30: (0.40, 3.00), 50: (0.40, 0.93)}
    #
    # whose near ends were pinned by the 0.324 m floor blind disc at every
    # tilt but zero. `measure_near_field.py` ran, the minimum range came back
    # BELOW the lens height, the disc went to zero and three of those four
    # rows moved in - correctly, and the pasted table failed reading like a
    # regression in `horizon_visible`. A number that has to be re-pasted every
    # time an input moves is a number that will be re-pasted wrongly.
    #
    # This is NOT circular. The module under test does a MARCH with a running
    # maximum; the reference below is closed-form trigonometry. A 5 cm cell
    # top sits (0.05 - h) below the lens, so its elevation is
    # atan2(0.05 - h, t) and it is in frame while that lies inside
    # [-theta - phi, -theta + phi]. Nothing occludes a lone cell, so the
    # horizon does not enter and the two derivations share no code.
    tol = C.CAM_MARCH_STEP_M + 1e-9
    _dz = 0.05 - h
    ref = {}
    for tdeg in (0, 20, 30, 50):
        th = math.radians(tdeg)
        ts = [float(x) for x in t
              if -th - phi <= math.atan2(_dz, float(x)) <= -th + phi]
        ref[tdeg] = (min(ts), max(ts)) if ts else None
    bad = [k for k, v in ref.items()
           if got[k] is None or abs(got[k][0] - v[0]) > tol
           or abs(got[k][1] - v[1]) > tol]
    check("the 5 cm object band matches the published table at every tilt",
          not bad, f"disagree at tilts {bad}: {[got[k] for k in bad]}")
    check("and tilting down buys near field: 0.65 m at level, 0.40 m at 20 deg",
          got[0][0] > got[20][0], f"{got[0]} vs {got[20]}")
    check("while tilting far down throws away the far field",
          got[50][1] < 1.0 < got[30][1], f"{got[50]} vs {got[30]}")


# ---------------------------------------------------------------------------
# 4. THE ONE THAT MATTERS: an empty room must give an empty channel
# ---------------------------------------------------------------------------

def test_empty_room():
    print("\n4. AN EMPTY ROOM MUST GIVE AN EMPTY CHANNEL (CLAUDE.md 22)")
    seeds = 12
    tilts = (0.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0)
    folds = 20
    band = torch.full((seeds,), BAND_LO)
    flat = torch.zeros(seeds, N, N)      # a perfectly flat floor, height 0.0

    print()
    print("   tilt   frames   seen CELLS   FIRED   per-cell rate   "
          "confirmed cells")
    worst = 0
    tot_fire = tot_seen = 0
    for tdeg in tilts:
        g = make_grid(seeds)
        # Randomised, NOT nominal: every seed draws its own FOV, min range,
        # depth sigma, floor tilt and floor offset. One draw is not a
        # measurement (CLAUDE.md 22.10 defect 2 read 0.0% on one seed and then
        # fired on 5 of 12).
        cam = C.CameraSensor(seeds, seed=1000 + int(tdeg))
        park(cam, seeds, tilt=tdeg)
        fired = seen = 0
        for _ in range(folds):
            sm, hm = cam.dense_masks(g, flat, band)
            seen += int(sm.sum())
            fired += int(hm.sum())
            cam.fold(g, flat, band)
        conf = int((g.low_grid >= OCCUPIED_AT).sum())
        worst = max(worst, conf)
        tot_fire += fired
        tot_seen += seen
        rate = fired / max(seen, 1)
        print(f"   {tdeg:4.0f}   {folds:6d}   {seen:10d}   {fired:5d}   "
              f"{rate:13.2e}   {conf:15d}")
    print()
    check("no cell is EVER confirmed as a low obstacle on an empty floor",
          worst == 0, f"{worst} confirmed cells")
    # A 4 sigma gate is designed to fire on about 3.2e-5 of cells per frame.
    # Assert the measured rate is in that neighbourhood rather than zero: a
    # rate of exactly zero over this many samples would mean the gate is far
    # higher than advertised and the derivation in floor_gate_m is wrong.
    # NOTE WHAT THIS RATE IS. `dense_masks` returns per-CELL masks, and a
    # near cell is crossed by several bearings and several march samples, so
    # one cell gets several independent chances per frame. The per-SAMPLE tail
    # of a 4 sigma gate is 3.17e-5; the per-CELL rate is that times the
    # samples per cell, measured at about 6 in the worst-case block below.
    rate = tot_fire / max(tot_seen, 1)
    check(f"the per-CELL per-frame fire rate over {tot_seen} cell-frames is "
          f"{rate:.2e}, far under the 1e-3 that could ever accumulate",
          rate <= 1e-3, f"{rate:.3e}")

    # THE WORST CASE, MEASURED, because the sweep above is easier than the
    # gate's own derivation and a check that passes because nothing can ever
    # fire proves nothing. `floor_gate_m` budgets for the MAXIMUM floor tilt
    # and the MAXIMUM offset while an episode draws both uniformly inside
    # their bounds, so the typical effective threshold is well past 4 sigma
    # and the measured rate above is 0. Pin the camera at both bounds and the
    # gate reduces to exactly k sigma, which is the number the constant is
    # derived from.
    g = make_grid(seeds)
    cam = C.CameraSensor(seeds, seed=4242)
    cam.set_nominal()
    cam.floor_gx[:] = C.CAM_FLOOR_TILT_MAX_SLOPE     # worst tilt, along +x
    cam.floor_bias[:] = C.CAM_FLOOR_BIAS_MAX_M       # worst offset
    park(cam, seeds, tilt=25.0)
    fired = seen = 0
    for _ in range(folds):
        sm, hm = cam.dense_masks(g, flat, band)
        seen += int(sm.sum())
        fired += int(hm.sum())
        cam.fold(g, flat, band)
    wrate = fired / max(seen, 1)
    print(f"   worst-case floor reference (tilt {C.CAM_FLOOR_TILT_MAX_DEG} "
          f"deg AND offset +{C.CAM_FLOOR_BIAS_MAX_M * 1000:.0f} mm): "
          f"{fired} fires in {seen} cell-frames, rate {wrate:.2e}")
    tail = _gauss_tail(C.CAM_GATE_SIGMA_K)
    print(f"   a {C.CAM_GATE_SIGMA_K:.0f} sigma gate predicts {tail:.2e} per "
          f"SAMPLE; this is per CELL, so about {wrate / tail:.0f} samples "
          f"land in one cell")
    print(f"   four consecutive folds are needed to confirm, so the CHANNEL "
          f"level rate is about {wrate ** 4:.0e}")
    print()
    # The floor of this bracket is the load-bearing half: a rate of exactly
    # zero here would mean the gate is far higher than 4 sigma and the
    # derivation in floor_gate_m is wrong, which is the "gate rejects
    # everything" failure that passes an empty-room test for free.
    check("with the floor reference at BOTH bounds the measured fire rate "
          "brackets the gate's own sigma derivation, neither zero nor loose",
          tail <= wrate <= 30.0 * tail,
          f"{wrate:.3e} against a per-sample {tail:.3e}")
    check("and still nothing CONFIRMS, because OCCUPIED_AT needs four "
          "consecutive folds on the same cell",
          int((g.low_grid >= OCCUPIED_AT).sum()) == 0,
          f"{int((g.low_grid >= OCCUPIED_AT).sum())} cells")

    # THE HONEST DIRECTION. A gate that rejects everything passes the above
    # trivially and is worthless.
    g = make_grid(1)
    cam = nominal_cam(1, seed=7)
    park(cam, 1, tilt=20.0)
    h = torch.zeros(1, N, N)
    iy, ix = cell(1.0, 0.0)
    h[0, iy, ix - 1:ix + 2] = 0.05             # a 5 cm object at 1.0 m ahead
    for _ in range(6):
        cam.fold(g, h, torch.full((1,), BAND_LO))
    d = g.low_rays(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                   torch.tensor([0.0]), max_range=C.CAM_RAY_MAX_M)
    check("but a real 5 cm object at 1.0 m IS reported, at the right range",
          abs(float(d[0, 0]) - (1.0 - (_FAN.SENSOR_FORWARD_OFFSET_M - 0.0575))) < 0.12,
          f"low ray reads {float(d[0, 0]):.3f} m")

    # ... and over seeds, because one draw is not a measurement.
    g = make_grid(seeds)
    cam = C.CameraSensor(seeds, seed=99)
    park(cam, seeds, tilt=20.0)
    hs = torch.zeros(seeds, N, N)
    hs[:, iy, ix - 1:ix + 2] = 0.05
    for _ in range(8):
        cam.fold(g, hs, band)
    d = g.low_rays(torch.zeros(seeds), torch.zeros(seeds), torch.zeros(seeds),
                   torch.tensor([0.0]), max_range=C.CAM_RAY_MAX_M)
    n_ok = int((d[:, 0] < 1.2).sum())
    check(f"and it is reported on {n_ok} of {seeds} randomised cameras",
          n_ok >= seeds - 1, f"ranges {[round(float(v), 2) for v in d[:, 0]]}")


# ---------------------------------------------------------------------------
# 5. both directions on what the camera is allowed to see
# ---------------------------------------------------------------------------

def test_both_directions():
    print("\n5. SEEN AND NOT SEEN - the class this exists for, and the limits")
    band = torch.full((1,), BAND_LO)

    # THE WHOLE POINT: 0.033 < height < band_lo is fully collidable and
    # absent from every LiDAR ray (world_gen.visible() is height >= band_lo).
    h = torch.zeros(1, N, N)
    iy, ix = cell(1.0, 0.0)
    h[0, iy, ix - 1:ix + 2] = 0.05
    lidar_sees = (h >= BAND_LO)
    check("the LiDAR's own visible() mask holds NOTHING for a 5 cm object",
          int(lidar_sees.sum()) == 0, f"{int(lidar_sees.sum())} cells")

    g = make_grid(1)
    g.prefill(lidar_sees, torch.zeros(1), torch.zeros(1), torch.zeros(1),
              scans=6)
    d, _ = g.rays(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                  torch.tensor([0.0]))
    check("so the LiDAR fan reads clear to its maximum",
          abs(float(d[0, 0]) - 3.0) < 1e-6, f"{float(d[0, 0]):.3f}")

    cam = nominal_cam(1, seed=3)
    park(cam, 1, tilt=20.0)
    for _ in range(6):
        cam.fold(g, h, band)
    dl = g.low_rays(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                    torch.tensor([0.0]), max_range=C.CAM_RAY_MAX_M)
    check("and the CAMERA sees it - that is the whole work package",
          abs(float(dl[0, 0]) - (1.0 - (_FAN.SENSOR_FORWARD_OFFSET_M - 0.0575))) < 0.12, f"{float(dl[0, 0]):.3f} m")

    # OUTSIDE THE HORIZONTAL FRAME. HFOV 87 deg, so +/-43.5 deg; put it at
    # 70 deg off the nose, well outside, at the same range.
    g = make_grid(1)
    cam = nominal_cam(1, seed=3)
    park(cam, 1, tilt=20.0)
    h2 = torch.zeros(1, N, N)
    a = math.radians(70.0)
    iy2, ix2 = cell(1.0 * math.cos(a), 1.0 * math.sin(a))
    h2[0, iy2 - 1:iy2 + 2, ix2 - 1:ix2 + 2] = 0.05
    for _ in range(8):
        cam.fold(g, h2, band)
    check("an object 70 deg off the nose is outside the 87 deg frame and is "
          "NOT reported",
          int((g.low_grid >= OCCUPIED_AT).sum()) == 0,
          f"{int((g.low_grid >= OCCUPIED_AT).sum())} confirmed cells")
    # and the same object at 30 deg, inside the frame, IS - or the test above
    # passes because the camera sees nothing at all.
    g = make_grid(1)
    cam = nominal_cam(1, seed=3)
    park(cam, 1, tilt=20.0)
    h3 = torch.zeros(1, N, N)
    a = math.radians(30.0)
    iy3, ix3 = cell(1.0 * math.cos(a), 1.0 * math.sin(a))
    h3[0, iy3 - 1:iy3 + 2, ix3 - 1:ix3 + 2] = 0.05
    for _ in range(8):
        cam.fold(g, h3, band)
    check("while the same object at 30 deg, inside the frame, IS reported",
          int((g.low_grid >= OCCUPIED_AT).sum()) > 0)

    # INSIDE THE MINIMUM RANGE. The floor blind disc is 0.324 m, so a floor
    # level object at 0.20 m is inside it whatever the tilt.
    for tdeg in (0.0, 20.0, 30.0, 40.0, 50.0):
        g = make_grid(1)
        cam = nominal_cam(1, seed=3)
        park(cam, 1, tilt=tdeg)
        h4 = torch.zeros(1, N, N)
        iy4, ix4 = cell(0.20 + C.LENS_BASE_X_M, 0.0)   # 0.20 m from the LENS
        h4[0, iy4, ix4] = 0.05
        for _ in range(8):
            cam.fold(g, h4, band)
        if int((g.low_grid >= OCCUPIED_AT).sum()):
            check(f"an object inside the minimum range is NOT seen "
                  f"(tilt {tdeg})", False, "it was confirmed")
            break
    else:
        check("an object 0.20 m from the lens is inside the 0.52 m minimum "
              "range and is NOT seen at any tilt", True)

    # A TALL thing is not this channel's business.
    g = make_grid(1)
    cam = nominal_cam(1, seed=3)
    park(cam, 1, tilt=20.0)
    h5 = torch.zeros(1, N, N)
    h5[0, iy, ix - 1:ix + 2] = 0.60      # a bin: well above every band_lo
    for _ in range(8):
        cam.fold(g, h5, band)
    check("a 0.60 m bin is above band_lo and never enters the LOW channel",
          int((g.low_grid >= OCCUPIED_AT).sum()) == 0,
          f"{int((g.low_grid >= OCCUPIED_AT).sum())} confirmed cells")


# ---------------------------------------------------------------------------
# 6. occlusion
# ---------------------------------------------------------------------------

def test_occlusion():
    print("\n6. OCCLUSION - a tall near object hides a short far one")
    band = torch.full((1,), BAND_LO)
    iyn, ixn = cell(0.80, 0.0)
    iyf, ixf = cell(1.60, 0.0)

    def run(with_blocker):
        g = make_grid(1)
        cam = nominal_cam(1, seed=11)
        park(cam, 1, tilt=20.0)
        h = torch.zeros(1, N, N)
        h[0, iyf, ixf - 1:ixf + 2] = 0.05           # the short far object
        if with_blocker:
            h[0, iyn, ixn - 1:ixn + 2] = 0.35       # a tall near one
        sm, _ = cam.dense_masks(g, h, band)
        for _ in range(8):
            cam.fold(g, h, band)
        return g, bool(sm[0, iyf, ixf])

    g_clear, vis_clear = run(False)
    g_block, vis_block = run(True)
    check("with the path clear the far 5 cm object is visible and confirmed",
          vis_clear and int((g_clear.low_grid >= OCCUPIED_AT).sum()) > 0)
    check("with a 0.35 m object at 0.80 m in the way it is NOT visible",
          not vis_block)
    check("and nothing is confirmed behind the blocker",
          int((g_block.low_grid[0, iyf, ixf - 1:ixf + 2] >= OCCUPIED_AT).sum())
          == 0,
          f"{g_block.low_grid[0, iyf, ixf - 1:ixf + 2].tolist()}")

    # A SHORT near object must NOT hide a far one: the camera looks DOWN, so
    # it sees over low things. Getting this backwards would make the channel
    # blind past the first cable.
    g = make_grid(1)
    cam = nominal_cam(1, seed=11)
    park(cam, 1, tilt=20.0)
    h = torch.zeros(1, N, N)
    h[0, iyn, ixn - 1:ixn + 2] = 0.02               # a cable
    h[0, iyf, ixf - 1:ixf + 2] = 0.05
    sm, _ = cam.dense_masks(g, h, band)
    check("but a 2 cm cable does NOT hide the object beyond it - the camera "
          "looks down and sees over it",
          bool(sm[0, iyf, ixf]))


# ---------------------------------------------------------------------------
# 7. the detection-range table
# ---------------------------------------------------------------------------

def test_detection_range():
    print("\n7. WHAT THE GATE COSTS - detection range by object class")
    t = torch.arange(1, int(C.CAM_RAY_MAX_M / C.CAM_MARCH_STEP_M) + 1,
                     dtype=torch.float32) * C.CAM_MARCH_STEP_M
    gate = C.floor_gate_m(t)
    print()
    print("   ground range m   0.35   0.50   1.00   1.50   2.00   2.50   3.00")
    row = [float(C.floor_gate_m(torch.tensor(v))) * 1000
           for v in (0.35, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
    print("   gate mm         " + "".join(f"{v:7.1f}" for v in row))
    print()
    print("   object              detectable out to")
    limits = {}
    for name, hgt in (("cable 20 mm", 0.020),
                      ("trap floor 33 mm", S.GROUND_CLEARANCE_M),
                      ("50 mm", 0.050),
                      ("band floor 70 mm", 0.07),
                      ("200 mm", 0.200)):
        ok = torch.nonzero(gate <= hgt).flatten()
        lim = float(t[ok.max()]) if ok.numel() else 0.0
        limits[name] = lim
        print(f"   {name:20s} {lim:.2f} m")
    print()
    check("the 33 mm trap class - the thing the LiDAR cannot see at all - "
          "reaches past a metre",
          limits["trap floor 33 mm"] >= 1.0,
          f"{limits['trap floor 33 mm']:.2f} m")
    check("the 70 mm band floor reaches the whole 3.0 m horizon",
          limits["band floor 70 mm"] >= C.CAM_RAY_MAX_M - 0.05,
          f"{limits['band floor 70 mm']:.2f} m")
    check("and the gate grows with range, so it is not a fixed threshold "
          "(CLAUDE.md 22.10: no fixed height threshold can work)",
          float(gate[-1]) > 3.0 * float(gate[0]),
          f"{float(gate[0]):.4f} -> {float(gate[-1]):.4f}")


# ---------------------------------------------------------------------------
# 8 and 9. what mark_camera may touch, and the two floor references
# ---------------------------------------------------------------------------

def test_isolation():
    print("\n8. mark_camera WRITES low_grid AND cam_observed, AND NOTHING ELSE")
    g = make_grid(1)
    band = torch.full((1,), BAND_LO)
    h = torch.zeros(1, N, N)
    iy, ix = cell(1.0, 0.0)
    h[0, iy, ix - 1:ix + 2] = 0.05
    before = (g.grid.clone(), g.observed.clone(), g.plan_occ.clone())
    cam = nominal_cam(1, seed=5)
    park(cam, 1, tilt=20.0)
    for _ in range(6):
        cam.fold(g, h, band)
    check("the main band grid is untouched - a camera return is not a LiDAR "
          "return", bool(torch.equal(g.grid, before[0])))
    check("`observed` is untouched, so no fan ray gains VALIDITY from the "
          "camera", bool(torch.equal(g.observed, before[1])))
    check("and plan_occ is untouched, so the planner routes on the LiDAR's "
          "evidence only", bool(torch.equal(g.plan_occ, before[2])))
    check("while low_grid and cam_observed DID move",
          float(g.low_grid.max()) > 0 and int(g.cam_observed.sum()) > 0)
    check("low_grid is still clamped to HIT_MAX",
          float(g.low_grid.max()) <= HIT_MAX + 1e-6)

    print("\n9. THE TWO FLOOR REFERENCES ARE DIFFERENT ESTIMATORS")
    check("the camera's median-derived offset bound is far under the LiDAR's "
          "minimum-derived bias",
          C.CAM_FLOOR_BIAS_MAX_M < 0.25 * C.LIDAR_MIN_FLOOR_BIAS_M,
          f"{C.CAM_FLOOR_BIAS_MAX_M} vs {C.LIDAR_MIN_FLOOR_BIAS_M}")
    check("the LiDAR's bias is the measured +42.9 mm at 20 000 points "
          "(CLAUDE.md 22.10 defect 1)",
          abs(C.LIDAR_MIN_FLOOR_BIAS_M - 0.0429) < 1e-9)
    # If they were ever unified, the LiDAR bias would swamp the gate and an
    # empty floor would confirm. Demonstrate that rather than asserting it.
    # Demonstrated rather than asserted: swap the camera's median-derived
    # offset for the LiDAR's minimum-derived one and an empty floor confirms.
    tt = torch.arange(1, int(C.CAM_RAY_MAX_M / C.CAM_MARCH_STEP_M) + 1,
                      dtype=torch.float32) * C.CAM_MARCH_STEP_M
    over = C.LIDAR_MIN_FLOOR_BIAS_M > C.floor_gate_m(tt)
    xover = float(tt[torch.nonzero(~over).min()]) if bool((~over).any()) \
        else float("inf")
    check(f"unifying them would put a +42.9 mm floor bias ABOVE the gate out "
          f"to {xover:.2f} m, i.e. the empty floor would confirm over the "
          f"whole range these classes live in",
          xover >= 2.0,
          f"crossover {xover:.2f} m, gate at 1 m "
          f"{float(C.floor_gate_m(torch.tensor(1.0))):.4f}")


# ---------------------------------------------------------------------------
# 10. camera_low, both directions
# ---------------------------------------------------------------------------

def test_camera_low_flag():
    print("\n10. WHO OWNS low_grid - both directions")
    truth = torch.zeros(1, N, N, dtype=torch.bool)
    truth[0, cell(2.0, 0.0)[0], cell(2.0, 0.0)[1]] = True
    low = torch.zeros(1, N, N, dtype=torch.bool)
    low[0, cell(1.0, 0.0)[0], cell(1.0, 0.0)[1]] = True

    # DEFAULT preserved: the LiDAR's own low fold still works exactly as it
    # did, so nothing that existed before this module changed.
    g = SimOccupancyGrid(1, N, res=RESOLUTION, origin_x=ORIGIN,
                         origin_y=ORIGIN)
    check("camera_low defaults to False", g.camera_low is False)
    for _ in range(5):
        g.update(truth, torch.zeros(1), torch.zeros(1), torch.zeros(1),
                 low_occ=low)
    check("and with it False the LiDAR still accumulates its own low channel",
          float(g.low_grid.max()) >= OCCUPIED_AT,
          f"max {float(g.low_grid.max()):.2f}")

    # A camera fold into a grid that did not hand over the layer is REFUSED,
    # because two writers with two cadences on one layer is how the low
    # channel went wrong the first time.
    cam = nominal_cam(1, seed=2)
    park(cam, 1, tilt=20.0)
    try:
        cam.fold(g, torch.zeros(1, N, N), torch.full((1,), BAND_LO))
        ok = False
    except ValueError:
        ok = True
    check("a camera fold into a camera_low=False grid is REFUSED by name", ok)

    # The dishonest case, demonstrated rather than argued: with the LiDAR
    # still folding, camera evidence in the REAR arc - the arc the camera
    # exists to fill - is eroded away.
    # Run the two sensors at their real cadences: the camera folds at
    # CAM_FOLD_HZ 5 and the LiDAR updates at 12.5 Hz, so 2.5 LiDAR scans land
    # between camera folds. The cell chosen is 1 m BEHIND the tank, outside
    # the LiDAR's 200 deg FOV, which is the arc the camera exists to fill and
    # exactly where UNCONFIRMED_DECAY 0.80 bites.
    def accumulate(camera_low, folds=10):
        g = SimOccupancyGrid(1, N, res=RESOLUTION, origin_x=ORIGIN,
                             origin_y=ORIGIN, camera_low=camera_low)
        seen, hit = g.camera_buffers()
        iy, ix = cell(-1.0, 0.0)
        lin = iy * N + ix
        for k in range(folds):
            seen[:] = False
            hit[:] = False
            seen[lin] = True
            hit[lin] = True
            g.mark_camera(seen, hit)
            for _ in range(2 if k % 2 else 3):     # 2.5 LiDAR scans per fold
                g.update(truth, torch.zeros(1), torch.zeros(1),
                         torch.zeros(1))
        return float(g.low_grid[0, iy, ix])

    off = accumulate(False)
    on = accumulate(True)
    check("with camera_low FALSE the LiDAR's fold erodes rear camera evidence "
          "faster than the camera can accumulate it, and it NEVER confirms",
          off < OCCUPIED_AT, f"reached {off:.2f} after 10 camera folds")
    check("with camera_low TRUE the same evidence confirms",
          on >= OCCUPIED_AT, f"reached {on:.2f}")

    # And the contradictory call is refused rather than silently raced.
    g = SimOccupancyGrid(1, N, res=RESOLUTION, origin_x=ORIGIN,
                         origin_y=ORIGIN, camera_low=True)
    try:
        g.update(truth, torch.zeros(1), torch.zeros(1), torch.zeros(1),
                 low_occ=low)
        ok = False
    except ValueError:
        ok = True
    check("handing the LiDAR low_occ while the camera owns the layer is "
          "REFUSED", ok)


# ---------------------------------------------------------------------------
# 11. the potential, determinism, latency, and the cost
# ---------------------------------------------------------------------------

def test_potential_and_cost():
    print("\n11. THE LOOKING POTENTIAL, DETERMINISM, LATENCY AND THE COST")
    band = torch.full((1,), BAND_LO)
    g = make_grid(1)
    zero = torch.zeros(1)
    n0 = float(g.cam_unobserved_count(zero, zero, C.CAM_POTENTIAL_RADIUS_M,
                                      C.CAM_POTENTIAL_STRIDE)[0])
    cam = nominal_cam(1, seed=13)
    park(cam, 1, tilt=25.0)
    cam.fold(g, torch.zeros(1, N, N), band)
    n1 = float(g.cam_unobserved_count(zero, zero, C.CAM_POTENTIAL_RADIUS_M,
                                      C.CAM_POTENTIAL_STRIDE)[0])
    check("the unobserved count FALLS when the camera looks somewhere new",
          n1 < n0, f"{n0:.0f} -> {n1:.0f}")
    cam2 = nominal_cam(1, seed=13)
    park(cam2, 1, yaw=math.pi, tilt=25.0)
    cam2.fold(g, torch.zeros(1, N, N), band)
    n2 = float(g.cam_unobserved_count(zero, zero, C.CAM_POTENTIAL_RADIUS_M,
                                      C.CAM_POTENTIAL_STRIDE)[0])
    check("and falls further when it turns round and looks behind",
          n2 < n1, f"{n1:.0f} -> {n2:.0f}")
    # Looking at the SAME place again must not pay twice, or the potential is
    # farmable and the Ng-Harada-Russell guarantee is gone.
    cam3 = nominal_cam(1, seed=13)
    park(cam3, 1, tilt=25.0)
    cam3.fold(g, torch.zeros(1, N, N), band)
    n3 = float(g.cam_unobserved_count(zero, zero, C.CAM_POTENTIAL_RADIUS_M,
                                      C.CAM_POTENTIAL_STRIDE)[0])
    check("looking at the same place twice pays nothing the second time",
          abs(n3 - n2) < 1e-6, f"{n2:.0f} -> {n3:.0f}")

    # A LiDAR scan must NOT move it, or plain driving would farm the aiming
    # reward. This is why cam_observed is a separate mask.
    before = n3
    g.update(torch.zeros(1, N, N, dtype=torch.bool), zero, zero, zero)
    after = float(g.cam_unobserved_count(zero, zero, C.CAM_POTENTIAL_RADIUS_M,
                                         C.CAM_POTENTIAL_STRIDE)[0])
    check("a LiDAR scan does NOT move the camera's potential",
          abs(after - before) < 1e-6, f"{before:.0f} -> {after:.0f}")
    g.reset_idx(torch.tensor([0]))
    reset = float(g.cam_unobserved_count(zero, zero, C.CAM_POTENTIAL_RADIUS_M,
                                         C.CAM_POTENTIAL_STRIDE)[0])
    check("and a reset restores it, so the next episode starts unexplored",
          abs(reset - n0) < 1e-6, f"{reset:.0f} vs {n0:.0f}")

    # LATENCY. The fold must use the pose from lag_steps ago, not the newest.
    g = make_grid(1)
    cam = nominal_cam(1, seed=17)
    cam.lag_steps[:] = 10
    park(cam, 1, x=0.0, tilt=20.0)
    for _ in range(4):                       # only 4 of the 10 steps elapsed
        cam.push_pose(torch.full((1,), 2.0), zero, zero, 0.0, 20.0)
    lx, ly, lyaw, lp, lt = cam.lagged_pose()
    check("the fold reads the pose from lag_steps ago, not the newest one",
          abs(float(lx[0]) - 0.0) < 1e-6, f"lagged x {float(lx[0]):.3f}")
    # After exactly `lag` pushes the ring still points at the primed pose -
    # ten steps ago is the step BEFORE the first push - so it takes one more.
    for _ in range(6):
        cam.push_pose(torch.full((1,), 2.0), zero, zero, 0.0, 20.0)
    lx, _, _, _, _ = cam.lagged_pose()
    check("after exactly lag_steps pushes it is still the pose before the "
          "first one", abs(float(lx[0]) - 0.0) < 1e-6,
          f"lagged x {float(lx[0]):.3f}")
    cam.push_pose(torch.full((1,), 2.0), zero, zero, 0.0, 20.0)
    lx, _, _, _, _ = cam.lagged_pose()
    check("and one push later it catches up",
          abs(float(lx[0]) - 2.0) < 1e-6, f"lagged x {float(lx[0]):.3f}")

    # DETERMINISM.
    def run(seed):
        g = make_grid(4)
        cam = C.CameraSensor(4, seed=seed)
        park(cam, 4, tilt=22.0)
        h = torch.zeros(4, N, N)
        iy, ix = cell(1.2, 0.0)
        h[:, iy, ix] = 0.06
        for _ in range(5):
            cam.fold(g, h, torch.full((4,), BAND_LO))
        return g.low_grid.clone()
    a, b = run(31), run(31)
    check("same seed, same inputs, byte-identical output",
          bool(torch.equal(a, b)))
    # The output can coincide - a well-lit object confirms whatever camera
    # sees it - so the claim that is actually being made is about the DRAW.
    p1 = C.CameraSensor(64, seed=31)
    p2 = C.CameraSensor(64, seed=31)
    p3 = C.CameraSensor(64, seed=32)
    same = all(bool(torch.equal(getattr(p1, f), getattr(p2, f)))
               for f in ("hfov", "vfov_half", "min_range", "sigma_scale",
                         "floor_gx", "floor_gy", "floor_bias", "tilt_bias",
                         "lag_steps", "height"))
    check("the same seed draws the same fleet of cameras", same)
    check("and a different seed draws a different one",
          not bool(torch.equal(p1.hfov, p3.hfov)))
    # Every draw must land inside its declared range, or the RAND_* block is
    # documentation rather than a contract.
    ok = (bool((p1.hfov >= math.radians(C.RAND_CAM_HFOV_DEG[0]) - 1e-6).all())
          and bool((p1.hfov <= math.radians(C.RAND_CAM_HFOV_DEG[1]) + 1e-6).all())
          and bool((p1.min_range >= C.RAND_CAM_MIN_RANGE_M[0] - 1e-6).all())
          and bool((p1.min_range <= C.RAND_CAM_MIN_RANGE_M[1] + 1e-6).all())
          and bool((p1.sigma_scale >= C.RAND_CAM_SIGMA_SCALE[0] - 1e-6).all())
          and bool((p1.lag_steps >= C.CAM_LAG_STEPS_RANGE[0]).all())
          and bool((p1.lag_steps <= C.CAM_LAG_STEPS_RANGE[1]).all())
          and bool((p1.height >= C.RAND_CAM_HEIGHT_M[0] - 1e-6).all())
          and bool((p1.height <= C.RAND_CAM_HEIGHT_M[1] + 1e-6).all()))
    check("every draw lands inside its declared RAND_* range", ok)
    slope = torch.hypot(p1.floor_gx, p1.floor_gy)
    check("and the floor tilt never exceeds the bound the GATE budgets for, "
          "which is what keeps an empty floor empty",
          bool((slope <= C.CAM_FLOOR_TILT_MAX_SLOPE + 1e-6).all()),
          f"max slope {float(slope.max()):.6f} vs "
          f"{C.CAM_FLOOR_TILT_MAX_SLOPE:.6f}")
    check("the FOV is never WIDER than the spec camera's",
          bool((p1.hfov <= math.radians(C.HFOV_DEG) + 1e-6).all())
          and bool((p1.vfov_half <= 0.5 * math.radians(C.VFOV_DEG) + 1e-6).all()))
    check("the minimum range is never NEARER than the spec camera's",
          bool((p1.min_range >= C.CAM_MIN_RANGE_M - 1e-6).all()))
    check("and the depth noise is never QUIETER than spec",
          bool((p1.sigma_scale >= 1.0 - 1e-6).all()))

    # COST. CLAUDE.md 17.13 measured its own additions against env.step()
    # before believing they were affordable, and that is why the retrain's
    # wall clock was known in advance. Same discipline here, and the number
    # that decides anything is the RATIO, not the milliseconds.
    print()
    from sim.tank_task import TankTask                      # noqa: E402
    small = 512
    task = TankTask(small, n_cells=N, device="cpu", seed=0)
    task.reset_idx(torch.arange(small))
    act = torch.zeros(small, 2)
    for _ in range(3):
        task.step(act)
    t0 = time.perf_counter()
    for _ in range(5):
        task.step(act)
    step_ms = (time.perf_counter() - t0) / 5 * 1000

    def time_fold(envs, reps=3):
        gg = make_grid(envs)
        cc = C.CameraSensor(envs, seed=1)
        park(cc, envs, tilt=25.0)
        hh = torch.zeros(envs, N, N)
        bb = torch.full((envs,), BAND_LO)
        cc.fold(gg, hh, bb)
        t0 = time.perf_counter()
        for _ in range(reps):
            cc.fold(gg, hh, bb)
        fold_ms = (time.perf_counter() - t0) / reps * 1000
        zz = torch.zeros(envs)
        t0 = time.perf_counter()
        for _ in range(reps):
            gg.cam_unobserved_count(zz, zz, C.CAM_POTENTIAL_RADIUS_M,
                                    C.CAM_POTENTIAL_STRIDE)
        q_ms = (time.perf_counter() - t0) / reps * 1000
        t0 = time.perf_counter()
        truth = torch.zeros(envs, N, N, dtype=torch.bool)
        for _ in range(reps):
            gg.update(truth, zz, zz, zz)
        upd_ms = (time.perf_counter() - t0) / reps * 1000
        return fold_ms, q_ms, upd_ms

    f512, q512, u512 = time_fold(small)
    # env.step() runs POLICY_DECIM body steps, and the fold runs every
    # CAM_FOLD_DECIM body steps, so the fold lands every
    # CAM_FOLD_DECIM / POLICY_DECIM env.step()s.
    per_step = C.CAM_FOLD_DECIM / S.POLICY_DECIM
    amort = f512 / per_step
    print(f"   at {small} envs, {N} cells:")
    print(f"     TankTask.step()             {step_ms:8.1f} ms"
          f"   (CLAUDE.md 17.13 measured 473 ms here)")
    print(f"     one LiDAR grid.update()     {u512:8.1f} ms   at 12.5 Hz")
    print(f"     ONE CAMERA FOLD             {f512:8.1f} ms   at "
          f"{C.CAM_FOLD_HZ:.0f} Hz, i.e. every {per_step:.1f} env.step()s")
    print(f"     the potential query         {q512:8.1f} ms   stride "
          f"{C.CAM_POTENTIAL_STRIDE}")
    print(f"     AMORTISED                   {amort:8.1f} ms per env.step()"
          f" = {100 * amort / step_ms:.1f}% of it")
    check(f"the fold amortises to {100 * amort / step_ms:.1f}% of "
          "TankTask.step(), under 20%",
          amort < 0.20 * step_ms,
          f"{amort:.1f} ms against {step_ms:.1f} ms")
    check("and the potential query is a small fraction of the fold",
          q512 < 0.5 * f512, f"{q512:.1f} vs {f512:.1f} ms")

    envs = 4096
    try:
        f, q, u = time_fold(envs, reps=2)
        print(f"   at {envs} envs, {N} cells - THE TRAINING BATCH:")
        print(f"     one LiDAR grid.update()     {u:8.1f} ms")
        print(f"     ONE CAMERA FOLD             {f:8.1f} ms")
        print(f"     the potential query         {q:8.1f} ms")
        print(f"     the fold does {C.CAM_BEARINGS} bearings x "
              f"{int(C.CAM_RAY_MAX_M / C.CAM_MARCH_STEP_M)} samples against "
              f"the LiDAR's 256 x 120,")
        print(f"     so per SECOND of simulated time the camera adds "
              f"{100 * C.CAM_FOLD_HZ * f / (12.5 * u):.0f}% to the sensing "
              f"cost.")
        check("at the training batch the fold is no more expensive than one "
              "LiDAR update", f < 1.6 * u, f"{f:.0f} ms vs {u:.0f} ms")
    except (RuntimeError, MemoryError) as e:
        print(f"   4096-env timing NOT MEASURED on this machine: {e}")
        print("   (the 4096-env grid alone is about 2 GB of float32 layers)")



def test_camera_height():
    print("\n12. the LENS HEIGHT is randomised, and it CHANGES WHAT IS SEEN")

    # A randomised parameter nothing reads is worse than no randomisation: it
    # buys the appearance of robustness and costs sample efficiency. CLAUDE.md
    # 12.3's rule - measure the contribution, do not reason about it - so every
    # check here is behavioural, and the last one is the one that matters.

    check("the range CONTAINS the real mount, so the fleet trains through the "
          "height the robot actually has",
          C.RAND_CAM_HEIGHT_M[0] <= C.LENS_HEIGHT_M <= C.RAND_CAM_HEIGHT_M[1],
          f"{C.RAND_CAM_HEIGHT_M} contains {C.LENS_HEIGHT_M}")
    check("and it reaches REALSENSE_PLAN 18.3's 0.52 m target, which is the "
          "whole reason for randomising it rather than pinning it",
          C.RAND_CAM_HEIGHT_M[1] >= 0.52,
          f"upper bound {C.RAND_CAM_HEIGHT_M[1]}")

    # -- IT IS ACTUALLY DRAWN. The check that catches a dead randomiser. ---
    # A range check alone cannot: if `randomise_idx` never touches `height`
    # it stays at LENS_HEIGHT_M, which is INSIDE the range, so "every draw
    # lands in its range" passes on a randomisation that never happened. That
    # is CLAUDE.md 22.10 defect 5 - a one-sided assertion on a tuning
    # constant - and it was found by mutation-testing this very group.
    fleet = C.CameraSensor(64, seed=7)
    spread = float(fleet.height.max() - fleet.height.min())
    band = C.RAND_CAM_HEIGHT_M[1] - C.RAND_CAM_HEIGHT_M[0]
    check("a randomised fleet really holds MANY heights, not one",
          spread > 0.5 * band,
          f"64 cameras span {spread:.4f} m of a {band:.4f} m band, "
          f"{fleet.height.min():.4f} to {fleet.height.max():.4f}")

    # -- the MAST SHADOW, which is what raising the camera is FOR -----------
    # HANDOFF_GIMBAL 2.2 tabulates the floor becoming visible at 1.395 m from
    # a 0.3564 m lens and 0.426 m from a 0.52 m one. Those are quoted from the
    # rotation centre; this function measures from the LENS, which sits
    # -LENS_BASE_X_M further forward, so the numbers here are larger by that
    # much and only the TREND is compared.
    ahead = torch.zeros(1)
    rows = []
    for h in (0.3564, 0.4064, 0.5000, 0.5200, 0.5700):
        rng = float(C.body_horizon_range_m(ahead, 0.0, lens_h_m=h)[0])
        disc = math.sqrt(max(C.CAM_MIN_RANGE_M ** 2 - h ** 2, 0.0))
        rows.append((h, rng, disc))
        print(f"      lens {h:.4f} m   floor clears the body at {rng:6.3f} m"
              f"   blind disc {disc:.3f} m")
    check("a HIGHER lens sees the floor closer - the mast shadow shortens "
          "monotonically, which is the point of raising it",
          all(rows[i][1] > rows[i + 1][1] for i in range(len(rows) - 1)),
          f"{rows[0][1]:.3f} m at {rows[0][0]} down to {rows[-1][1]:.3f} m "
          f"at {rows[-1][0]}")
    # THE BLIND DISC IS GONE AT EVERY HEIGHT, AND THAT IS A NEW FACT.
    #
    # sqrt(min_range^2 - h^2) needs min_range > h to be real. At the 0.52 m
    # SPEC figure this column read 0.379 m at the bottom of the band and
    # 0.324 m at the real mount, and shrank to zero somewhere near 0.52. Then
    # measure_near_field.py measured the D455's actual minimum at 0.35 m,
    # which is BELOW every height in the band, so the disc is identically zero
    # across the whole range.
    #
    # This check was written against the spec figure and asserted a monotone
    # DECREASE, which an all-zero column satisfies trivially - it passed while
    # testing nothing. Asserting the fact that is now true instead, with the
    # reason, so that if MIN_RANGE_M ever rises above the bottom of the height
    # band again this fails and says why.
    check("the measured 0.35 m minimum range is below every height in the "
          "band, so there is NO floor blind disc anywhere in it",
          all(r[2] == 0.0 for r in rows)
          and C.CAM_MIN_RANGE_M < C.RAND_CAM_HEIGHT_M[0],
          f"min range {C.CAM_MIN_RANGE_M} against a band starting at "
          f"{C.RAND_CAM_HEIGHT_M[0]}; discs {[round(r[2], 3) for r in rows]}")

    # -- IT REACHES fold(). The check that makes the rest mean anything. ----
    band = torch.full((1,), BAND_LO)
    h = torch.zeros(1, N, N)
    iy, ix = cell(1.0, 0.0)
    h[0, iy, ix - 1:ix + 2] = 0.05
    lidar = (h >= BAND_LO)

    def channel_at(height_m):
        g = make_grid(1)
        g.prefill(lidar, torch.zeros(1), torch.zeros(1), torch.zeros(1),
                  scans=6)
        cam = nominal_cam(1, seed=3)
        cam.height[:] = height_m
        park(cam, 1, tilt=20.0)
        for _ in range(6):
            cam.fold(g, h, band)
        return g.low_rays(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                          torch.tensor([0.0]), max_range=C.CAM_RAY_MAX_M)

    lo_ch = channel_at(C.RAND_CAM_HEIGHT_M[0])
    hi_ch = channel_at(C.RAND_CAM_HEIGHT_M[1])
    print(f"      the same 5 cm object at 1.0 m reads "
          f"{float(lo_ch[0, 0]):.3f} m from a {C.RAND_CAM_HEIGHT_M[0]:.4f} m "
          f"lens and {float(hi_ch[0, 0]):.3f} m from a "
          f"{C.RAND_CAM_HEIGHT_M[1]:.4f} m one")
    check("the drawn height REACHES fold - two heights give different "
          "channels on an identical scene, so the knob is not inert",
          not bool(torch.equal(lo_ch, hi_ch)),
          "identical channels would mean fold ignored self.height")

    # -- SEEING OVER SOMETHING, which is the geometric half ----------------
    # The check above catches the BODY HORIZON reading a stale height. It does
    # NOT catch `horizon_visible` reading one, because on an open floor the
    # marched sight line barely cares. Occlusion is where it bites, and it is
    # also the physical reason to raise a camera at all: a taller lens looks
    # OVER things. Mutation-tested - pinning fold's `h3` back to LENS_HEIGHT_M
    # in the horizon_visible call makes this check fail and the one above pass.
    def behind_occluder(height_m, occ_h=0.20, occ_t=1.0, tgt_h=0.05,
                        tgt_t=1.6):
        band = torch.full((1,), BAND_LO)
        hf = torch.zeros(1, N, N)
        iy, ix = cell(occ_t, 0.0)
        hf[0, iy - 1:iy + 2, ix - 1:ix + 2] = occ_h
        iy, ix = cell(tgt_t, 0.0)
        hf[0, iy - 1:iy + 2, ix - 1:ix + 2] = tgt_h
        g = make_grid(1)
        cam = C.CameraSensor(1, seed=3, self_occlusion=False)
        cam.set_nominal()
        cam.height[:] = height_m
        park(cam, 1, tilt=20.0)
        for _ in range(6):
            cam.fold(g, hf, band)
        return float(g.low_rays(torch.zeros(1), torch.zeros(1),
                                torch.zeros(1), torch.tensor([0.0]),
                                max_range=C.CAM_RAY_MAX_M)[0, 0])

    r_lo = behind_occluder(C.RAND_CAM_HEIGHT_M[0])
    r_now = behind_occluder(C.LENS_HEIGHT_M)
    r_hi = behind_occluder(C.RAND_CAM_HEIGHT_M[1])
    print(f"      a 5 cm target at 1.6 m behind a 20 cm occluder at 1.0 m: "
          f"lens {C.RAND_CAM_HEIGHT_M[0]:.4f} -> {r_lo:.2f} m, "
          f"{C.LENS_HEIGHT_M:.4f} -> {r_now:.2f} m, "
          f"{C.RAND_CAM_HEIGHT_M[1]:.4f} -> {r_hi:.2f} m")
    check("a RAISED lens sees over an occluder that hides the target from "
          "the mount's real height - the ray march reads the per-env height",
          r_lo >= C.CAM_RAY_MAX_M - 1e-6
          and r_now >= C.CAM_RAY_MAX_M - 1e-6
          and r_hi < C.CAM_RAY_MAX_M - 1e-6,
          f"low {r_lo:.2f}, nominal {r_now:.2f}, high {r_hi:.2f}; the high "
          f"one must SEE it and the other two must not")

    # -- AN HONEST GAP, named rather than papered over ---------------------
    # `fold` uses the height in two more places - `dz`, which scales the depth
    # noise, and `floor_gate_m`, whose threshold is derived from that noise.
    # BOTH ARE PURELY NOISE-MAGNITUDE TERMS: with sigma_scale at 0 the gate is
    # 25.9 mm at every height, and the noise is stochastic and accumulates
    # over folds, so neither is separately observable by a deterministic
    # check. Mutating either to a fixed height does NOT fail this group.
    # The function's own contract is pinned instead, and the gap is recorded
    # rather than hidden - the same call test_camera_parity makes about the
    # height-field gap it cannot close.
    tg = torch.tensor([2.5])
    g_lo = float(C.floor_gate_m(tg, C.RAND_CAM_HEIGHT_M[0], 1.0)[0])
    g_hi = float(C.floor_gate_m(tg, C.RAND_CAM_HEIGHT_M[1], 1.0)[0])
    check("the floor gate itself does depend on the lens height, so the "
          "per-env value has somewhere real to land",
          abs(g_hi - g_lo) > 1e-4,
          f"{g_lo * 1000:.2f} mm at {C.RAND_CAM_HEIGHT_M[0]} against "
          f"{g_hi * 1000:.2f} mm at {C.RAND_CAM_HEIGHT_M[1]}, at 2.5 m")

    # -- and nominal still means the REAL robot -----------------------------
    cam = C.CameraSensor(8, seed=5)
    drawn_spread = float(cam.height.max() - cam.height.min())
    cam.set_nominal()
    check("set_nominal pins the height back to the real mount, which is what "
          "sim-to-robot parity is compared at",
          bool((cam.height == C.LENS_HEIGHT_M).all()),
          f"drawn spread was {drawn_spread:.4f} m before set_nominal")


def main():
    print("=" * 74)
    print("sim/camera_sim.py verification")
    print("=" * 74)
    test_oracle()
    test_reference_table()
    test_empty_room()
    test_both_directions()
    test_occlusion()
    test_detection_range()
    test_isolation()
    test_camera_low_flag()
    test_potential_and_cost()
    test_camera_height()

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
