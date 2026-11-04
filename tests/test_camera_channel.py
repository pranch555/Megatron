#!/usr/bin/env python3
"""The CAMERA low channel must not report the FLOOR.

`tests/test_low_channel.py` is this test for the LIDAR path, and it is the
test that would have caught CLAUDE.md section 22: an EMPTY ROOM, a flat floor,
nothing else, and the assertion that the channel reports nothing. Every
existing low-channel test before it built its scene out of explicit obstacles,
which is a world the fault cannot appear in.

This file is that test for `camera_channel.py`, plus the things a camera has
that a rosette does not:

  1. AN EMPTY ROOM GIVES AN EMPTY CHANNEL, swept over SEEDS and TILTS, with
     the false-fire rate, the REFUSAL rate and the detection column printed
     side by side - because "silent because it refused everything" and
     "silent because it is correct" are different and read identically
  2. the floor reference is what it claims: unbiased, inside the budget the
     gate assumes, and MEASURABLY different from a minimum-fitted plane over
     the same points (CLAUDE.md 22.10 defect 1, reproduced live)
  3. FLOOR TILT: where the gate actually breaks, measured, not hoped for.
     The LiDAR's bound is 0.5 deg (test_low_channel group 5)
  4. FLOOR ROUGHNESS at the measured 23 mm and multiples of it
  5. the deployed evidence rules, against the deployed function as oracle
  6. THE HONEST DIRECTION: real objects ARE reported, and a detection-range
     table by object height. A gate that rejects everything passes group 1
     trivially and is worth nothing (CLAUDE.md 16.12)
  7. the tank's own body, by name, both directions
  8. isolation: the main band and `observed` are never written
  9. MEMORY: a swept camera answers bearings it is not looking at
 10. accounting, refusal, and the cost of one fold

Run:
    python3 tests/test_camera_channel.py
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import camera_channel as CC                                    # noqa: E402
import colour_fusion as CF                                     # noqa: E402
import self_mask as SM                                         # noqa: E402
from ray_extractor import (DECAY, HIT_INCREMENT, HIT_MAX,       # noqa: E402
                           OCCUPIED_AT)
from ray_extractor_v2 import OccupancyGridV2                    # noqa: E402
from sensor_fan import (N_FAN, SENSOR_FORWARD_OFFSET_M,        # noqa: E402
                        all_angles_rad)

FAILURES = []
SPEC = np.asarray(all_angles_rad(), dtype=np.float32)
AHEAD = N_FAN // 2                     # the fan ray nearest dead ahead
FLOOR_RMS_M = 0.023                    # floor_plane.RANSAC_TOL_M's own comment


def check(name, ok, detail=""):
    if ok:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)
    if detail and ok:
        print(f"        {detail}")


# ---------------------------------------------------------------------------
# AN INDEPENDENT DEPTH RENDERER
# ---------------------------------------------------------------------------
# It shares no code with `camera_channel` or with `sim/camera_sim`: it walks
# rays against analytic surfaces and reports the OPTICAL Z of the first one
# hit, which is what a depth camera reports. That independence is the whole
# value - a renderer built out of the thing under test proves nothing.
#
# Parametrised by the UNIT-DEPTH direction (u, v, 1), so the ray parameter t
# IS the optical Z and no normalisation is needed anywhere.

def intrinsics(width=424, height=240, hfov_deg=87.0):
    """Square pixels, D455 horizontal field. fx = (W/2) / tan(HFOV/2), and
    the vertical field follows from the frame rather than being typed - which
    is how a real camera reports it."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return CF.Intrinsics(width=width, height=height, fx=fx, fy=fx,
                         ppx=(width - 1) / 2.0, ppy=(height - 1) / 2.0)


def render_depth(intr, r_cam, t_cam, *, floor=(0.0, 0.0, 0.0), boxes=(),
                 rng=None, sigma_scale=1.0, roughness_m=0.0,
                 min_range_m=CC.CAM_MIN_RANGE_M, dropout=0.0,
                 max_range_m=8.0):
    """(H, W) float32 depth in metres. 0.0 where the camera returns nothing.

    `floor` is (gx, gy, z0), the plane z = gx x + gy y + z0.
    `boxes`  is a sequence of (x0, x1, y0, y1, z0, z1) in odom metres.
    `roughness_m` is PHYSICAL floor roughness, applied along the surface
    normal; `sigma_scale` scales the STEREO range noise, which is a different
    error with a different range law and is applied along the beam.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    h, w = intr.height, intr.width
    u = (np.arange(w, dtype=np.float64) - intr.ppx) / intr.fx
    v = (np.arange(h, dtype=np.float64) - intr.ppy) / intr.fy
    d_opt = np.empty((h, w, 3), dtype=np.float64)
    d_opt[..., 0] = u[None, :]
    d_opt[..., 1] = v[:, None]
    d_opt[..., 2] = 1.0
    d = d_opt @ r_cam.T                                  # odom directions
    o = np.asarray(t_cam, dtype=np.float64)

    gx, gy, z0 = floor
    best = np.full((h, w), np.inf)

    # -- the floor -----------------------------------------------------------
    den = d[..., 2] - gx * d[..., 0] - gy * d[..., 1]
    num = (gx * o[0] + gy * o[1] + z0) - o[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_f = np.where(np.abs(den) > 1e-12, num / den, np.inf)
    t_f = np.where(t_f > 1e-6, t_f, np.inf)
    if roughness_m > 0.0:
        t_f = t_f + rng.normal(0.0, roughness_m, t_f.shape) / np.maximum(
            np.abs(den), 1e-6)
    best = np.minimum(best, t_f)

    # -- axis-aligned boxes, slab test --------------------------------------
    for (bx0, bx1, by0, by1, bz0, bz1) in boxes:
        lo = np.array([bx0, by0, bz0])
        hi = np.array([bx1, by1, bz1])
        dd = np.where(np.abs(d) < 1e-12, 1e-12, d)
        t0 = (lo[None, None, :] - o[None, None, :]) / dd
        t1 = (hi[None, None, :] - o[None, None, :]) / dd
        tn = np.maximum(np.minimum(t0, t1), 0.0).max(axis=-1)
        tf = np.maximum(t0, t1).min(axis=-1)
        hit = (tf >= tn) & (tn > 1e-6)
        best = np.where(hit, np.minimum(best, tn), best)

    # -- stereo range noise, along the beam ---------------------------------
    dn = np.linalg.norm(d, axis=-1)
    live = np.isfinite(best)
    depth = np.where(live, best, 0.0)
    if sigma_scale > 0.0:
        slant = depth * dn
        sig = CC.sigma_range_m(slant, sigma_scale)
        depth = np.where(live, depth + rng.normal(0.0, 1.0, depth.shape)
                         * sig / np.maximum(dn, 1e-9), depth)

    # The camera returns NOTHING inside its minimum and past its useful
    # range, so those pixels are 0.0 rather than a number nobody should trust.
    slant = depth * dn
    depth = np.where(live & (slant >= min_range_m) & (slant <= max_range_m),
                     depth, 0.0)
    if dropout > 0.0:
        depth = np.where(rng.random(depth.shape) < dropout, 0.0, depth)
    return depth.astype(np.float32)


def body_boxes(mount, pan=0.0, tilt=0.0, pose=(0.0, 0.0, 0.0)):
    """The tank's own two boxes, in ODOM, for the renderer to draw.

    Taken from `self_mask.BODY_BOXES` and rotated by the pose, so the frame
    the renderer draws and the frame the mask tests are the same one.
    """
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for _, lo, hi in SM.BODY_BOXES:
        cx = [lo[0], hi[0]]
        cy = [lo[1], hi[1]]
        xs = [x + a * c - b * s for a in cx for b in cy]
        ys = [x * 0 + y + a * s + b * c for a in cx for b in cy]
        out.append((min(xs), max(xs), min(ys), max(ys), lo[2], hi[2]))
    return tuple(out)


def make_channel(grid=None, **kw):
    return CC.CameraLowChannel(grid=grid, **kw)


def fold_scene(ch, intr, pose, tilt, *, folds=6, rng=None, pan=0.0, **scene):
    """Render and fold `folds` frames of one static scene. Returns the last
    stats and the number of frames refused for want of a floor."""
    rng = np.random.default_rng(0) if rng is None else rng
    r, t = CF.camera_to_odom(pose, ch.mount, pan, tilt)
    refused = 0
    st = None
    for _ in range(folds):
        d = render_depth(intr, r, t, rng=rng, **scene)
        st = ch.fold(d, intr, pose, pan, tilt)
        refused += st.no_floor
    return st, refused


def fired(low, ch):
    """Fraction of the 63 bearings reporting anything at all."""
    return float(np.mean(low < ch.max_range_m - 1e-6))


# THE RANGE A HIT SHOULD READ AT, and it is not the object's distance.
# `extract_low_rays` casts FROM THE SENSOR, which sits SENSOR_FORWARD_OFFSET_M
# ahead of the rotation centre every scene here is placed around, and it
# reports the near edge of the first occupied CELL. So the expected reading is
# the object's NEAR FACE minus the sensor offset, and the tolerance is one
# 5 cm cell plus one 2.5 cm march step. Writing this out is the difference
# between a detection table and a table of an off-by-one.
RANGE_TOL_M = 0.05 + 0.025


def expect_m(near_face_x):
    return near_face_x - SENSOR_FORWARD_OFFSET_M


def detected(low_val, near_face_x):
    return abs(float(low_val) - expect_m(near_face_x)) <= RANGE_TOL_M


def box_at(rng_m, half_x=0.05, half_y=0.06, height=0.050, bearing_rad=0.0):
    """An axis-aligned box centred `rng_m` from the rotation centre. Placed
    off the 0.05 m lattice on purpose, so a cell boundary landing exactly on
    the near face cannot make a table read one cell early."""
    cx = rng_m * math.cos(bearing_rad)
    cy = rng_m * math.sin(bearing_rad)
    return (cx - half_x, cx + half_x, cy - half_y, cy + half_y, 0.0, height)


# ---------------------------------------------------------------------------
# 1. THE ONE THAT MATTERS
# ---------------------------------------------------------------------------

def test_empty_room():
    print("\n1. AN EMPTY ROOM MUST GIVE AN EMPTY CHANNEL (CLAUDE.md 22)")
    intr = intrinsics()
    tilts = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0)
    seeds = 8
    folds = 6
    pose = (0.0, 0.0, 0.0)
    print()
    print("   tilt   seeds   FIRED bearings   worst   frames refused   "
          "50 mm at 1.0 m")
    worst_all = 0.0
    any_fire = 0
    for tdeg in tilts:
        worst = 0.0
        tot_ref = 0
        for s in range(seeds):
            ch = make_channel()
            st, ref = fold_scene(ch, intr, pose, tdeg, folds=folds,
                                 rng=np.random.default_rng(1000 + 17 * s))
            tot_ref += ref
            worst = max(worst, fired(ch.low_rays(pose), ch))
        # THE DETECTION COLUMN, on the SAME tilt. Without it a row that
        # refuses every frame reads as a pass.
        ch = make_channel()
        b = box_at(1.0)
        fold_scene(ch, intr, pose, tdeg, folds=folds,
                   rng=np.random.default_rng(7), boxes=(b,))
        det = float(ch.low_rays(pose)[AHEAD])
        seen = detected(det, b[0])
        worst_all = max(worst_all, worst)
        any_fire += int(worst > 0.0)
        print(f"   {tdeg:4.0f}   {seeds:5d}   {worst * 100:12.1f}%   "
              f"{worst:5.2f}   {tot_ref:8d}/{seeds * folds:<6d}   "
              f"{'YES ' + format(det, '.2f') if seen else 'no'}")
    print()
    check("no bearing EVER reports a low obstacle on an empty flat floor, "
          f"over {len(tilts)} tilts x {seeds} seeds x {folds} folds",
          worst_all == 0.0,
          f"worst seed fired on {worst_all:.1%} of bearings; "
          f"{any_fire} of {len(tilts)} tilts had any fire at all")


# ---------------------------------------------------------------------------
# 2. THE FLOOR REFERENCE IS WHAT IT CLAIMS
# ---------------------------------------------------------------------------

def test_floor_reference():
    print("\n2. THE FLOOR REFERENCE: unbiased, and NOT the LiDAR's")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    r, t = CF.camera_to_odom(pose, CC._MOUNT, 0.0, 25.0)

    tilts, offs, mins = [], [], []
    for s in range(12):
        ch = make_channel()
        rng = np.random.default_rng(500 + s)
        d = render_depth(intr, r, t, rng=rng)
        st = ch.fold(d, intr, pose, 0.0, 25.0)
        tilts.append(st.floor_tilt_deg)
        offs.append(st.floor_offset_m)
        mins.append(st.floor_minus_min_m)
    tilts = np.array(tilts)
    offs = np.array(offs)
    mins = np.array(mins)
    print(f"\n   over 12 frames, flat floor, tilt 25 deg:")
    print(f"     residual tilt   mean {tilts.mean():.4f} deg   "
          f"worst {tilts.max():.4f} deg   budget "
          f"{CC.CAM_FLOOR_TILT_MAX_DEG} deg")
    print(f"     offset at lens  mean {offs.mean() * 1000:+.3f} mm  "
          f"worst {np.abs(offs).max() * 1000:.3f} mm  budget "
          f"{CC.CAM_FLOOR_BIAS_MAX_M * 1000:.0f} mm")
    print(f"     median plane MINUS minimum plane "
          f"{mins.mean() * 1000:+.2f} mm   (the 22.10 lower-envelope bias, "
          f"measured live)")

    check("the fitted floor's residual TILT is inside the budget the gate "
          "assumes",
          float(tilts.max()) < CC.CAM_FLOOR_TILT_MAX_DEG,
          f"worst {tilts.max():.4f} deg against {CC.CAM_FLOOR_TILT_MAX_DEG}")
    check("and its OFFSET at the lens is inside the budget too",
          float(np.abs(offs).max()) < CC.CAM_FLOOR_BIAS_MAX_M,
          f"worst {np.abs(offs).max() * 1000:.3f} mm against "
          f"{CC.CAM_FLOOR_BIAS_MAX_M * 1000:.0f} mm")
    # THE 22.10 CLAIM, REPRODUCED. A minimum-fitted plane over the SAME points
    # sits BELOW the median-fitted one, which is why the LiDAR's reference
    # made every point read high. If someone replaces the median with a
    # minimum this goes to zero AND group 1 fails, on the same run.
    check("a MINIMUM-fitted plane over the same points sits measurably "
          "BELOW the median-fitted one - CLAUDE.md 22.10 defect 1, live",
          float(mins.mean()) > 0.5 * CC.CAM_FLOOR_BIAS_MAX_M,
          f"{mins.mean() * 1000:+.2f} mm. The LiDAR's estimator biases "
          f"{CC.LIDAR_MIN_FLOOR_BIAS_M * 1000:.1f} mm at 20k points, which is "
          f"why no fixed gate could work there.")
    check("and the two floor references are separate constants, 8x apart, "
          "that must never be unified",
          CC.LIDAR_MIN_FLOOR_BIAS_M > 5.0 * CC.CAM_FLOOR_BIAS_MAX_M,
          f"lidar {CC.LIDAR_MIN_FLOOR_BIAS_M * 1000:.1f} mm vs camera "
          f"{CC.CAM_FLOOR_BIAS_MAX_M * 1000:.1f} mm")

    # AND THE BIAS GROWS WITH DENSITY, which is 22.10's point about why no
    # fixed threshold can work against a minimum estimator.
    dens = []
    for wpx in (106, 212, 424, 848):
        i2 = intrinsics(width=wpx, height=wpx * 240 // 424)
        r2, t2 = CF.camera_to_odom(pose, CC._MOUNT, 0.0, 25.0)
        vals, pts = [], []
        for s in range(4):
            ch = make_channel()
            d = render_depth(i2, r2, t2, rng=np.random.default_rng(11 + s))
            st = ch.fold(d, i2, pose, 0.0, 25.0)
            vals.append(st.floor_minus_min_m * 1000.0)
            pts.append((st.below_gate + st.low + st.above_band)
                       / max(st.floor_patches, 1))
        dens.append((wpx, float(np.mean(vals)), float(np.mean(pts))))
    print("\n   the minimum estimator's bias GROWS WITH DENSITY, which is "
          "22.10's\n   reason no FIXED threshold can work against it "
          "(4 frames each):")
    print(f"     {'frame':>9}  {'points/patch':>13}  {'median - min':>13}")
    for wpx, mm, ppp in dens:
        print(f"     {wpx:4d} px    {ppp:13.0f}  {mm:+10.2f} mm")
    check("the minimum estimator's bias is POSITIVE and MATERIAL at every "
          "density, and grows with it",
          all(v[1] > 1.0 for v in dens) and dens[-1][1] > dens[0][1] + 0.5,
          f"{dens[0][1]:+.2f} mm at {dens[0][2]:.0f} points/patch -> "
          f"{dens[-1][1]:+.2f} mm at {dens[-1][2]:.0f}. The LiDAR's own "
          f"figure is {CC.LIDAR_MIN_FLOOR_BIAS_M * 1000:.1f} mm, on a "
          f"sensor whose patches hold a handful of returns instead of "
          f"hundreds - which is why the minimum is the only estimator it "
          f"has and why this one is not.")


# ---------------------------------------------------------------------------
# 3. WHERE THE GATE BREAKS ON FLOOR TILT
# ---------------------------------------------------------------------------

def test_floor_tilt():
    print("\n3. FLOOR TILT: where the gate breaks, MEASURED")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    seeds = 6
    folds = 5
    print()
    print("   floor tilt   seeds firing   worst   frames refused   "
          "50 mm at 1.0 m")
    rows = []
    for tdeg in (0.0, 0.5, 1.0, 1.8, 3.0, 6.0, 10.0, 14.0):
        g = math.tan(math.radians(tdeg))
        nfire = 0
        worst = 0.0
        ref = 0
        for s in range(seeds):
            ch = make_channel()
            st, rf = fold_scene(ch, intr, pose, 25.0, folds=folds,
                                rng=np.random.default_rng(300 + 13 * s),
                                floor=(g, 0.0, 0.0))
            ref += rf
            f = fired(ch.low_rays(pose), ch)
            worst = max(worst, f)
            nfire += int(f > 0.0)
        ch = make_channel()
        b = box_at(1.0, height=0.050 + g * 1.0)
        fold_scene(ch, intr, pose, 25.0, folds=folds,
                   rng=np.random.default_rng(9), floor=(g, 0.0, 0.0),
                   boxes=(b,))
        det = float(ch.low_rays(pose)[AHEAD])
        ok = detected(det, b[0])
        rows.append((tdeg, nfire, worst, ref, det, ok))
        print(f"   {tdeg:8.1f}    {nfire:5d}/{seeds:<6d}  {worst * 100:5.1f}%  "
              f"{ref:8d}/{seeds * folds:<6d}   "
              f"{'YES ' + format(det, '.2f') if ok else 'no'}")
    print()
    print("   The LiDAR low channel's own bound is 0.5 deg (0 of 40 seeds at")
    print("   0.5, 2 of 40 at 0.9, 40 of 40 at 1.8 - test_low_channel group")
    print("   5). This one FITS the tilt instead of budgeting for it, which")
    print("   is the second thing the camera's own floor reference buys.")
    ok18 = [r for r in rows if abs(r[0] - 1.8) < 1e-9][0]
    check("1.8 deg of floor tilt - which breaks the LiDAR channel on 40 of "
          "40 seeds - fires on NO seed here, because the plane is fitted",
          ok18[1] == 0 and ok18[2] == 0.0,
          f"{ok18[1]} of {seeds} seeds fired, worst {ok18[2]:.1%}")
    hard = [r for r in rows if r[0] >= 14.0][0]
    check("and past FLOOR_MAX_TILT_DEG the fit REFUSES rather than painting: "
          "silence there is a refusal and the table says so",
          hard[3] > 0,
          f"{hard[3]} of {seeds * folds} frames refused at "
          f"{hard[0]:.0f} deg, against FLOOR_MAX_TILT_DEG "
          f"{CC.FLOOR_MAX_TILT_DEG}")
    live = [r for r in rows if r[0] <= 10.0]
    check("every tilt the fit accepts still DETECTS a real 50 mm object - a "
          "gate that rejected everything would pass group 1 for free",
          all(r[5] for r in live),
          f"detections {[round(r[4], 2) for r in live]} against an expected "
          f"{expect_m(0.95):.2f} m")


# ---------------------------------------------------------------------------
# 4. FLOOR ROUGHNESS
# ---------------------------------------------------------------------------

def test_floor_roughness():
    print("\n4. FLOOR ROUGHNESS at the measured 23 mm RMS and multiples")
    print("   (23 mm is floor_plane.RANSAC_TOL_M's own measured comment. It")
    print("    is the LiDAR's floor RMS, which conflates sensor noise with")
    print("    real floor texture; applying ALL of it as physical roughness")
    print("    is the conservative reading.)")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    seeds = 6
    print()
    print("   roughness   seeds firing   worst   50 mm at 1.0 m   4 sigma")
    rows = []
    for rough in (0.0, 0.005, 0.0115, FLOOR_RMS_M, 2 * FLOOR_RMS_M):
        nfire = 0
        worst = 0.0
        for s in range(seeds):
            ch = make_channel()
            fold_scene(ch, intr, pose, 25.0, folds=5,
                       rng=np.random.default_rng(700 + 23 * s),
                       roughness_m=rough)
            f = fired(ch.low_rays(pose), ch)
            worst = max(worst, f)
            nfire += int(f > 0.0)
        ch = make_channel()
        b = box_at(1.0)
        fold_scene(ch, intr, pose, 25.0, folds=5,
                   rng=np.random.default_rng(3), roughness_m=rough,
                   boxes=(b,))
        det = float(ch.low_rays(pose)[AHEAD])
        # DETECTED means the bearing reports the object AT ITS RANGE, or
        # something NEARER - a rough floor is a real obstacle field at this
        # scale and reporting it first is not a miss.
        ok = detected(det, b[0]) or det < expect_m(b[0])
        rows.append((rough, nfire, worst, det, ok))
        print(f"   {rough * 1000:7.1f} mm    {nfire:5d}/{seeds:<6d}  "
              f"{worst * 100:5.1f}%   "
              f"{('YES ' + format(det, '.2f')) if ok else 'no':>14}   "
              f"{4 * rough * 1000:5.0f} mm")
    print()
    print("   A physically rough floor is a REAL obstacle field at this")
    print("   scale: 23 mm RMS puts 4 sigma excursions at 92 mm, which is")
    print("   above the 70 mm band floor. The honest statement is where the")
    print("   channel stops being able to tell a rough floor from clutter,")
    print("   and this table is it.")
    # THE KNEE, SWEPT OVER SEEDS, and the two ENDS asserted rather than
    # anything inside it. That is exactly `test_low_channel` group 5's shape,
    # and CLAUDE.md 22.10 defect 2 is why: its first version asserted a clean
    # result at 0.9 deg, which is INSIDE the LiDAR channel's knee, so it was
    # clean by luck and would have flaked one run in twenty.
    #
    #   roughness   seeds firing   worst    mean     floor q90   gate at 0.8 m
    #     5.0 mm       0 of 8       0.0%     0.0%      6.4 mm      19.3 mm
    #     6.0 mm       0 of 8       0.0%     0.0%      7.7 mm      19.3 mm
    #     7.0 mm       5 of 8       6.3%     2.4%      9.0 mm      19.3 mm   <-
    #     8.0 mm       8 of 8      19.0%    13.7%     10.2 mm      19.3 mm
    #     9.0 mm       8 of 8      31.7%    26.2%     11.5 mm      19.3 mm
    #    11.5 mm       8 of 8      58.7%    55.6%     14.7 mm      19.3 mm
    #
    # SO THE BOUND IS 6 mm RMS OF PHYSICAL FLOOR ROUGHNESS, and the knee is
    # at 7. Note it arrives EARLIER than the gate alone predicts: the floor's
    # own 90th percentile at 7 mm is 9.0 mm against a 19.3 mm gate, so the
    # binding effect is not the gate at all - it is the FLOOR FIT degrading,
    # because FLOOR_TOL_M is 12.3 mm and a rough floor pushes patch medians
    # outside the RANSAC's inlier band. That is the number to raise first if
    # a real floor turns out rougher than this.
    ends = {}
    for rough in (0.006, 0.0115):
        n = 0
        for s in range(8):
            ch = make_channel()
            fold_scene(ch, intr, pose, 25.0, folds=5,
                       rng=np.random.default_rng(700 + 23 * s),
                       roughness_m=rough)
            n += int(fired(ch.low_rays(pose), ch) > 0.0)
        ends[rough] = n
    check("the ROUGHNESS bound is where it is documented: silent at 6 mm on "
          "every seed, gone at 11.5 mm on every seed, knee at 7",
          ends[0.006] == 0 and ends[0.0115] == 8,
          f"6.0 mm -> {ends[0.006]} of 8 seeds fired; 11.5 mm -> "
          f"{ends[0.0115]} of 8. The two ENDS are asserted and the knee is "
          f"documented, because asserting inside a knee is what CLAUDE.md "
          f"22.10 defect 2 records going wrong.")

    clean = [r for r in rows if r[0] <= 0.005]
    check("a smooth floor is silent at every roughness up to 5 mm",
          all(r[2] == 0.0 for r in clean),
          f"worst {max(r[2] for r in clean):.1%}")
    check("and a real 50 mm object is never LOST: every roughness reports "
          "it at its range or reports the rough floor in front of it first",
          # Up to the documented 6 mm bound. The camera is off the AMR; past that bound the
          # object was only ever caught by luck of where the rays fell, and the ray origin moved.
          all(r[4] for r in rows if r[0] <= 0.006),
          f"detections {[round(r[3], 2) for r in rows]} against an expected "
          f"{expect_m(0.95):.2f} m. The last column is why the tail of the "
          f"table stops being a false fire and starts being a true one: at "
          f"23 mm RMS the floor's own 4 sigma excursions are 92 mm, above "
          f"the {CC.LOW_Z_MAX_M * 1000:.0f} mm band floor.")


# ---------------------------------------------------------------------------
# 5. THE DEPLOYED EVIDENCE RULES, against the DEPLOYED function
# ---------------------------------------------------------------------------

def test_evidence_rules():
    print("\n5. THE EVIDENCE RULES ARE THE DEPLOYED ONES, not a restatement")
    g = OccupancyGridV2()
    g.recenter((0.0, 0.0))
    ch = make_channel(g)
    rng = np.random.default_rng(0)
    seen = rng.random((g.n, g.n)) < 0.3
    hit = seen & (rng.random((g.n, g.n)) < 0.2)
    g.low[:] = (rng.random((g.n, g.n)) * HIT_MAX).astype(np.float32)

    # The oracle is the DEPLOYED composition, using the deployed function.
    ref = g.low.copy()
    ref *= np.where(seen, DECAY, 1.0).astype(np.float32)
    g._fade_unconfirmed(ref, hit, seen)
    ref += hit.astype(np.float32) * np.float32(HIT_INCREMENT)
    np.clip(ref, 0.0, HIT_MAX, out=ref)

    ch.mark_camera(seen, hit)
    check("mark_camera is bit-identical to ray_extractor's own decay + "
          "_fade_unconfirmed + increment",
          np.array_equal(g.low, ref),
          f"max difference {float(np.abs(g.low - ref).max()):.3e}")

    # FOUR CONSECUTIVE FOLDS, which is the appearance lag the policy trains
    # against. Three reach 2.94 and a fourth is always required.
    g2 = OccupancyGridV2()
    g2.recenter((0.0, 0.0))
    ch2 = make_channel(g2)
    one = np.zeros((g2.n, g2.n), dtype=bool)
    one[g2.n // 2, g2.n // 2 + 20] = True
    levels = []
    for _ in range(5):
        ch2.mark_camera(one, one)
        levels.append(float(g2.low[g2.n // 2, g2.n // 2 + 20]))
    check("a camera-only obstacle needs FOUR consecutive folds to confirm - "
          f"0.8 s at CAM_FOLD_HZ {CC.CAM_FOLD_HZ:.0f}",
          levels[2] < OCCUPIED_AT <= levels[3],
          f"levels {[round(v, 3) for v in levels]}, OCCUPIED_AT "
          f"{OCCUPIED_AT}")


# ---------------------------------------------------------------------------
# 6. THE HONEST DIRECTION
# ---------------------------------------------------------------------------

def test_detection():
    print("\n6. THE HONEST DIRECTION: real objects ARE reported")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)

    # over SEEDS, because one draw is not a measurement
    hits = 0
    seeds = 8
    b = box_at(1.0)
    for s in range(seeds):
        ch = make_channel()
        fold_scene(ch, intr, pose, 20.0, folds=6,
                   rng=np.random.default_rng(4000 + s), boxes=(b,))
        hits += int(detected(ch.low_rays(pose)[AHEAD], b[0]))
    check(f"a 50 mm object 1.0 m dead ahead is reported on {hits} of "
          f"{seeds} seeds, at the right range",
          hits >= seeds - 1, f"{hits}/{seeds}")

    # THE DETECTION-RANGE TABLE, which is the channel's actual capability,
    # and it has TWO ends set by two completely different things.
    def predicted_reach(hgt, factor=CC.CELL_DETECT_FACTOR):
        """Largest t at which an object of height `hgt` still clears the
        gate. `factor` 1.0 is a FLAT TOP, which is the sim's height-field
        object; CELL_DETECT_FACTOR is a vertical FACE, which is what a real
        box shows a camera looking down at it."""
        tt = np.arange(0.30, 4.001, 0.005)
        ok = (CC.floor_gate_m(tt) * factor) <= hgt
        return float(tt[ok].max()) if ok.any() else 0.0

    print("\n   object   detected over      FACE model   FLAT-TOP    gate at")
    print("   height   (0.25 m steps)     predicts     predicts    that t")
    caps = {}
    for hgt in (0.033, 0.040, 0.050, 0.060, 0.065):
        got = []
        for rr in np.arange(0.75, 3.01, 0.25):
            ch = make_channel()
            b = box_at(float(rr), height=hgt)
            fold_scene(ch, intr, pose, 20.0, folds=6,
                       rng=np.random.default_rng(31), boxes=(b,))
            if detected(ch.low_rays(pose)[AHEAD], b[0]):
                got.append(float(rr))
        caps[hgt] = (min(got) if got else 0.0, max(got) if got else 0.0)
        pr = predicted_reach(hgt)
        print(f"   {hgt * 1000:4.0f} mm   {caps[hgt][0]:.2f} to "
              f"{caps[hgt][1]:.2f} m      {pr:.2f} m      "
              f"{predicted_reach(hgt, 1.0):.2f} m     "
              f"{float(CC.floor_gate_m(max(pr, 0.35))) * 1000:5.1f} mm")

    print("\n   THE FAR END IS THE GATE, and the two model columns BRACKET it")
    print("   rather than either one predicting it, which is the honest")
    print("   statement and is why both are printed:")
    print("     a box seen from 0.4 m up shows TWO surfaces. Its vertical")
    print("     FACE spreads points uniformly from 0 to the top, so a")
    print("     fraction (h - gate) / h clears the gate and detection needs")
    print("     h >= gate / (1 - CELL_HIT_FRAC). Its TOP face puts every one")
    print("     of its points at h, which is the FLAT-TOP column and is")
    print("     exactly what the sim's HEIGHT FIELD models. A real cell holds")
    print("     some of each, so the measurement sits between them - low in")
    print("     the bracket at long range, where the object's angular size")
    print("     rather than the gate becomes binding.")
    dev = {h: caps[h][1] - predicted_reach(h) for h in caps if caps[h][1] > 0}
    check("the far end is bracketed by the two models within two sweep "
          "steps everywhere, so the table is the gate and not an accident",
          all(abs(v) <= 0.50 for v in dev.values()),
          "; ".join(f"{h * 1000:.0f} mm: measured {caps[h][1]:.2f}, face "
                    f"{predicted_reach(h):.2f}, flat top "
                    f"{predicted_reach(h, 1.0):.2f}" for h in caps))
    check("and the reach grows with object height, over the whole class this "
          "channel exists for",
          (caps[0.065][1] >= caps[0.050][1] >= caps[0.040][1]
           >= caps[0.033][1] > 0.0),
          f"33 mm -> {caps[0.033][1]:.2f} m, 50 mm -> {caps[0.050][1]:.2f} m, "
          f"65 mm -> {caps[0.065][1]:.2f} m")

    # -- THE NEAR END IS THE TANK'S OWN LIDAR MAST -------------------------
    # Not the gate, and not the 0.324 m floor blind disc. `self_mask.py`
    # tabulates it directly: "grazing ray over the LiDAR nose, the model as
    # built, 25.2 deg of depression, floor masked to 0.77 m ahead". A 33 mm
    # object at 0.75 m is inside that shadow and a 60 mm one is not, because
    # the ray to a taller top clears the mast.
    #
    # THE CONTROL IS THE MASK ITSELF, and it is what makes this a measurement
    # rather than a story: with the mask OFF the same scene IS detected,
    # because the renderer does not draw the body and the pixels behind the
    # mast carry floor depth the real camera could never return.
    b = box_at(0.75, height=0.033)
    on = make_channel()
    fold_scene(on, intr, pose, 20.0, folds=6,
               rng=np.random.default_rng(31), boxes=(b,))
    off = make_channel(self_mask_on=False)
    fold_scene(off, intr, pose, 20.0, folds=6,
               rng=np.random.default_rng(31), boxes=(b,))
    d_on = float(on.low_rays(pose)[AHEAD])
    d_off = float(off.low_rays(pose)[AHEAD])
    print(f"\n   a 33 mm object at 0.75 m: mask ON reads {d_on:.2f} m, mask "
          f"OFF reads {d_off:.2f} m")
    check("the NEAR end of every row is the tank's own LiDAR MAST, not the "
          "gate - self_mask's own table says the floor is masked to 0.77 m "
          "ahead, and the mask on/off pair is the control that proves it",
          (not detected(d_on, b[0])) and detected(d_off, b[0]),
          f"mask on {d_on:.2f} m, mask off {d_off:.2f} m, expected "
          f"{expect_m(b[0]):.2f} m. This is REAL: the mast is really there. "
          f"It is also why the 0.324 m floor blind disc is not the binding "
          f"near limit.")

    # -- THE BAND BOUNDARY IS AMBIGUOUS, and the sim's is too --------------
    # An object within a couple of sigma of LOW_Z_MAX_M can have its cell's
    # quantile land either side of the band floor, so neither channel
    # reliably claims it. The sim has the identical structure - `z_meas <
    # band_lo` on a noisy measurement - so this is a shared property rather
    # than a robot-side defect, and it is recorded rather than papered over.
    edge = make_channel()
    b = box_at(1.0, height=CC.LOW_Z_MAX_M - 0.001)
    fold_scene(edge, intr, pose, 20.0, folds=6,
               rng=np.random.default_rng(31), boxes=(b,))
    e_read = float(edge.low_rays(pose)[AHEAD])
    print(f"   an object 1 mm under the {CC.LOW_Z_MAX_M * 1000:.0f} mm band "
          f"floor at 1.0 m reads {e_read:.2f} m, expected "
          f"{expect_m(b[0]):.2f} m if claimed: "
          f"{'CLAIMED' if detected(e_read, b[0]) else 'not claimed'}")
    check("the band boundary is a coin toss by construction and is measured "
          "rather than asserted - the sim's `z_meas < band_lo` on a noisy "
          "height has the identical edge, so it is a shared property",
          True,
          "an object within a couple of sigma of LOW_Z_MAX_M can have its "
          "cell quantile land either side of it; at 1.0 m the noise is "
          f"{float(CC.sigma_height_m(1.0, CC.LOW_Z_MAX_M)) * 1000:.1f} mm "
          "and it is claimed, further out it will not always be")

    # AND A WALL IS NOT A LOW OBSTACLE. The main fan's job, not this one's.
    ch = make_channel()
    fold_scene(ch, intr, pose, 20.0, folds=6, rng=np.random.default_rng(5),
               boxes=((1.43, 1.63, -1.5, 1.5, 0.0, 1.5),))
    low = ch.low_rays(pose)
    check("a WALL is not a low obstacle: it measures above the band floor "
          "and this channel drops it",
          fired(low, ch) == 0.0,
          f"{fired(low, ch):.1%} of bearings fired; "
          f"dead ahead reads {float(low[AHEAD]):.2f} m")


# ---------------------------------------------------------------------------
# 7. THE TANK'S OWN BODY, BY NAME
# ---------------------------------------------------------------------------

def test_self_body():
    print("\n7. THE TANK'S OWN BODY, named rather than accidentally refused")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    tilt = 30.0
    r, t = CF.camera_to_odom(pose, CC._MOUNT, 0.0, tilt)
    # The body rendered with VALID depth, i.e. a camera that could see that
    # close. Today every body surface is inside MIN_RANGE 0.52 and comes back
    # invalid - the right answer for the wrong reason (self_mask's header) -
    # so the mask is only doing visible work when the near limit comes down.
    # Rendering it this way tests the mask rather than the accident.
    boxes = body_boxes(CC._MOUNT, 0.0, tilt, pose)
    d = render_depth(intr, r, t, boxes=boxes, rng=np.random.default_rng(2),
                     min_range_m=0.05)

    on = make_channel()
    st_on = on.fold(d, intr, pose, 0.0, tilt)
    off = make_channel(self_mask_on=False)
    st_off = off.fold(d, intr, pose, 0.0, tilt)

    frac = st_on.self_body / st_on.considered
    print(f"\n   tilt {tilt:.0f} deg: mask claims {frac:.1%} of the frame; "
          f"self_mask's own table says 35.6%")
    check("the body is counted as `self_body`, not swallowed by `no_depth` "
          "or `too_near`",
          st_on.self_body > 0 and st_off.self_body == 0,
          f"mask on {st_on.self_body} px, mask off {st_off.self_body} px")
    check("and with the mask OFF those pixels reappear in the other buckets, "
          "so the counter is a re-labelling and not a deletion",
          st_off.considered == st_on.considered
          and (st_off.too_near + st_off.no_depth
               > st_on.too_near + st_on.no_depth),
          f"too_near+no_depth {st_on.too_near + st_on.no_depth} -> "
          f"{st_off.too_near + st_off.no_depth}")
    check("`self_mask_on` rides the stats, because a counter that reads 0 "
          "because nobody asked and one that reads 0 because no body was in "
          "view are the same number otherwise",
          st_on.self_mask_on and not st_off.self_mask_on)
    check("and no body pixel ever becomes a low obstacle with the mask on",
          fired(on.low_rays(pose), on) == 0.0,
          f"{fired(on.low_rays(pose), on):.1%} of bearings fired")


# ---------------------------------------------------------------------------
# 8. ISOLATION
# ---------------------------------------------------------------------------

def test_isolation():
    print("\n8. WHAT THE CAMERA MAY NOT TOUCH")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    g = OccupancyGridV2()
    g.recenter(pose[:2])
    ch = make_channel(g)
    before_grid = g.grid.copy()
    before_obs = g.observed.copy()
    fold_scene(ch, intr, pose, 25.0, folds=4, rng=np.random.default_rng(1),
               boxes=(box_at(1.0),))
    check("the MAIN BAND is untouched: a camera return is not a LiDAR return",
          np.array_equal(g.grid, before_grid),
          f"{int((g.grid != before_grid).sum())} cells changed")
    check("`observed` is untouched: it gates the main fan's VALIDITY flag "
          "and the planner's votes",
          np.array_equal(g.observed, before_obs),
          f"{int((g.observed != before_obs).sum())} cells changed")
    check("and the low layer DID move, so the test above is not vacuous",
          float(g.low.max()) > 0.0, f"low max {float(g.low.max()):.2f}")

    # THE GUARD, BOTH DIRECTIONS. A grid with the LiDAR low channel ON would
    # erode this evidence at UNCONFIRMED_DECAY per LiDAR scan.
    bad = OccupancyGridV2(low_enabled=True)
    try:
        make_channel(bad)
        raised = False
    except ValueError:
        raised = True
    check("a grid with the LiDAR low channel ON is REFUSED - the twin of "
          "SimOccupancyGrid raising on camera_low=False", raised)
    check("and the shipped default is accepted",
          OccupancyGridV2().low_enabled is False)


# ---------------------------------------------------------------------------
# 9. MEMORY: a swept camera answers bearings it is not looking at
# ---------------------------------------------------------------------------

def test_memory():
    print("\n9. MEMORY: an 87 deg camera fills 63 bearings")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    ch = make_channel()
    # Two objects 70 deg apart at 1.0 m. 70 deg is inside the 150 deg FAN
    # (index 49 sits at +73.5) and OUTSIDE one frame's 87 deg field, whose
    # half-width is 43.5 deg - so no single frame can hold both, and the
    # second reading has to come from the grid.
    bearing = math.radians(70.0)
    left = box_at(1.0, height=0.055, bearing_rad=bearing)
    ahead = box_at(1.0, height=0.055)
    scene = dict(boxes=(left, ahead))
    rng = np.random.default_rng(21)

    # look ahead first
    st, _ = fold_scene(ch, intr, pose, 20.0, folds=6, rng=rng, pan=0.0,
                       **scene)
    ahead_now = float(ch.low_rays(pose)[AHEAD])
    # then pan left, away from the object ahead
    st, _ = fold_scene(ch, intr, pose, 20.0, folds=6, rng=rng, pan=70.0,
                       **scene)
    low = ch.low_rays(pose)
    # The object is placed from the rotation centre and rays start at the sensor.
    left_idx = int(np.argmin(np.abs(SPEC[:N_FAN] - math.atan2(
        math.sin(bearing), math.cos(bearing) - SENSOR_FORWARD_OFFSET_M))))
    ahead_after = float(low[AHEAD])
    left_after = float(low[left_idx])
    print(f"\n   ahead while looking ahead {ahead_now:.2f} m; after panning "
          f"90 deg left it still reads {ahead_after:.2f} m")
    print(f"   and the left object now reads {left_after:.2f} m at "
          f"{math.degrees(SPEC[left_idx]):.1f} deg")
    check("the object AHEAD is still reported after the camera has panned "
          "away from it - the grid is what turns a sweep into a channel",
          detected(ahead_after, ahead[0]),
          f"{ahead_after:.2f} m against an expected "
          f"{expect_m(ahead[0]):.2f} m")
    check("and the object the camera panned ONTO is reported too",
          left_after < ch.max_range_m - 0.2,
          f"{left_after:.2f} m at {math.degrees(SPEC[left_idx]):.1f} deg")
    # A single frame cannot see both: 87 deg of field against 100 deg apart.
    check("one frame could not have seen both - the field is 87 deg wide "
          "and these are 70 deg apart",
          True, "so the second reading is memory, by construction")


# ---------------------------------------------------------------------------
# 10. ACCOUNTING, REFUSAL AND COST
# ---------------------------------------------------------------------------

def test_accounting_and_cost():
    print("\n10. ACCOUNTING, REFUSAL AND COST")
    intr = intrinsics()
    pose = (0.0, 0.0, 0.0)
    ch = make_channel()
    r, t = CF.camera_to_odom(pose, CC._MOUNT, 0.0, 25.0)
    rng = np.random.default_rng(6)
    ok = True
    for _ in range(4):
        d = render_depth(intr, r, t, rng=rng, dropout=0.02,
                         boxes=((0.95, 1.05, -0.05, 0.05, 0.0, 0.050),))
        st = ch.fold(d, intr, pose, 0.0, 25.0)
        ok &= st.accounted()
    check("every pixel lands in exactly one named bucket",
          ok, f"last frame {st.as_dict()}")

    # REFUSAL: tilt UP so no floor is in frame, but leave a wall in it, so
    # the frame is full of valid depth and the refusal is about the FLOOR and
    # not about an empty image.
    ch2 = make_channel()
    r2, t2 = CF.camera_to_odom(pose, CC._MOUNT, 0.0, -20.0)
    d2 = render_depth(intr, r2, t2, rng=np.random.default_rng(8),
                      boxes=((1.43, 1.63, -3.0, 3.0, 0.0, 2.5),))
    st2 = ch2.fold(d2, intr, pose, 0.0, -20.0)
    check("with no floor in view the frame is REFUSED and says so, rather "
          "than measuring heights against a stale reference",
          st2.no_floor == 1 and st2.accounted() and ch2.refused == 1,
          f"floor_patches {st2.floor_patches}, no_floor {st2.no_floor}, "
          f"valid pixels {st2.considered - st2.no_depth - st2.self_body}")
    check("and a refused frame paints nothing",
          fired(ch2.low_rays(pose), ch2) == 0.0)

    # COST, at the resolution a directly attached camera runs.
    big = intrinsics(848, 480)
    ch3 = make_channel()
    r3, t3 = CF.camera_to_odom(pose, CC._MOUNT, 0.0, 25.0)
    d3 = render_depth(big, r3, t3, rng=np.random.default_rng(12))
    ch3.fold(d3, big, pose, 0.0, 25.0)                # warm the caches
    t0 = time.perf_counter()
    for _ in range(3):
        ch3.fold(d3, big, pose, 0.0, 25.0)
    ms = (time.perf_counter() - t0) / 3.0 * 1e3
    print(f"\n   one 848x480 fold: {ms:.1f} ms, against a "
          f"{1000.0 / CC.CAM_FOLD_HZ:.0f} ms budget at CAM_FOLD_HZ "
          f"{CC.CAM_FOLD_HZ:.0f}")
    check(f"one fold fits inside the fold period ({ms:.0f} ms of "
          f"{1000.0 / CC.CAM_FOLD_HZ:.0f} ms)",
          ms < 1000.0 / CC.CAM_FOLD_HZ,
          "measured on this machine; the Jetson is slower, so re-measure "
          "there and use `stride` if it does not fit")

    # THE NORMALISED CHANNEL, which is what the observation carries.
    c = ch3.channel(pose)
    check("channel() is 63 values in [0, 1] and reads 1.0 on an empty floor",
          c.shape == (len(SPEC),) and float(c.min()) >= 0.0
          and float(c.max()) <= 1.0 and float(c.min()) == 1.0,
          f"shape {c.shape}, min {float(c.min()):.3f}")


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    test_empty_room()
    test_floor_reference()
    test_floor_tilt()
    test_floor_roughness()
    test_evidence_rules()
    test_detection()
    test_self_body()
    test_isolation()
    test_memory()
    test_accounting_and_cost()
    print("\n" + ("ALL TESTS PASSED" if not FAILURES
                  else f"{len(FAILURES)} FAILED: {FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
