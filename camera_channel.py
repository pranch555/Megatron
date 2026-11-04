"""camera_channel.py - the ROBOT's half of the depth-camera LOW channel.

`sim/camera_sim.py` fills 63 observation dimensions the LiDAR cannot fill.
THIS FILE FILLS THE SAME 63 FROM A REAL DEPTH FRAME. If the two halves
disagree, the result is CLAUDE.md section 22 again: fifty observation dims
that were a constant in training and a permanent hazard field on the robot,
and two weeks of misdiagnosed overturning. Every choice below is made so the
two agree, and where they cannot agree it is written down rather than tuned
away.

    depth frame + intrinsics + gimbal angles + pose
        |  deproject                       (the camera's own pixels)
        |  self_mask                       (the tank's own body, BY NAME)
        |  CameraFloor                     (a MEDIAN floor reference)
        |  floor_gate_m(t)                 (range-dependent, mirrored)
        |  mark_camera                     (the deployed evidence rules)
        v
    OccupancyGridV2.low  ->  extract_low_rays(all_angles_rad(), 3.0 m)

-- THE FLOOR REFERENCE IS THE CRUX. READ THIS BEFORE CHANGING ANYTHING -----

CLAUDE.md section 22 turned the LiDAR low channel OFF because it READ THE
FLOOR. The first diagnosis was a height gate one sigma below the floor's own
noise. The REAL reason is deeper and it is 22.10 defect 1:

    `floor_plane.FloorPlane` fits the floor to the PER-PATCH MINIMUM,
    deliberately, because an object standing on the floor can only push a
    return UP and a minimum is the one estimator clutter cannot bias. The
    price is that the plane sits as a LOWER ENVELOPE of the floor's own
    noise, so every point reads HIGH, and the bias GROWS WITH CLOUD DENSITY.

Measured with the real estimator in the loop, flat floor, sigma 23 mm:

    cloud points   mean levelled height   p99.5    above a 50 mm gate
        2 000            +10.4 mm         +69 mm         4.3%
       20 000            +42.9 mm        +102 mm        37.8%    <- typical
       40 000            +48.4 mm        +108 mm        47.1%

and 22.10's conclusion, verbatim: "no fixed height threshold can work at all
... That needs a SECOND, mean-or-median floor reference - not a different
constant."

THE LOWER-ENVELOPE BIAS IS A FACT ABOUT SPARSE SENSORS, NOT ABOUT LOW
CHANNELS. A rosette puts a handful of returns on a 0.25 m patch, far too few
to support a robust median, so the minimum is the only estimator available.
A D455 puts THOUSANDS of pixels on the same patch. So:

    THE DEPTH CAMERA IS THAT SECOND REFERENCE, AND THAT IS WHY THIS CAN WORK
    WHERE THE LIDAR COULD NOT.

`CameraFloor` therefore estimates the floor from the camera's OWN pixels, in
two stages, and each stage answers a different failure:

    per patch, the MEDIAN      handles NOISE. The median of a symmetric
                               distribution is unbiased, with standard error
                               1.253 * sigma / sqrt(N): at sigma 6 mm and
                               N 500 that is 0.34 mm, i.e. nothing. It also
                               tolerates up to 50% of the patch being object.
    across patches, RANSAC     handles CLUTTER. A patch that IS a table top
                               or a box is a whole-patch outlier and is
                               rejected, which is the job the minimum was
                               doing in floor_plane and is now done one level
                               up, where it costs no bias.

DO NOT MEASURE HEIGHT AGAINST `floor_plane`'s PLANE. That plane is the
LiDAR's, it is a lower envelope by design, and using it here reinstates
exactly the failure this module exists to avoid. Instead the disagreement is
MEASURED, every frame, on the camera's own points: `LowStats.floor_minus_min_m`
is the mean over patches of (median - minimum), which is the quantity 22.10
tabulated, and it costs one subtraction because the same sort produces both
statistics. Measured on a flat floor it runs +6 mm at 42 points per patch to
+11 mm at 1495, reproducing 22.10's density trend on a different sensor. A
future session that "simplifies" the median away will watch that number go to
zero and the empty-room test fail on the same run.

A SECOND THING THE FIT BUYS, and it is worth as much as the first. The LiDAR
low channel died at 0.9 deg of residual mount tilt (tests/test_low_channel.py
group 5: 0 of 40 seeds fire at 0.5 deg, 40 of 40 at 1.8 deg) because its
floor reference could not see the tilt. This one FITS A PLANE to the camera's
own view every frame, so a tilted floor - whether the room slopes or the
mount has moved - is measured and removed. The measured bound is in
`tests/test_camera_channel.py` group 3 and it is an order of magnitude
better. That is not a licence to leave the mount loose: past
`FLOOR_MAX_TILT_DEG` the fit REFUSES, and a refused frame is a frame that
paints nothing, which shows up as `no_floor` rather than as a hazard field.

-- WHAT THIS MODULE REFUSES TO DO -----------------------------------------

  it never writes `grid.grid`         the main band is the LiDAR's, and a
                                      camera return is not a LiDAR return
  it never writes `grid.observed`     that gates the main fan's VALIDITY flag
                                      and the planner's votes. A camera look
                                      is not a LiDAR observation.
  it never folds without a floor      no reference, no height, no claim. The
                                      frame is counted `no_floor` and dropped.

The first two mirror `sim_grid.mark_camera`'s own list, for its own reasons.

-- HOW THE WIRING PACKAGE USES THIS (this module does NOT wire itself) -----

    ch = CameraLowChannel(grid=node_grid, mount=mount)     # grid may be None

    per camera frame, at CAM_FOLD_HZ:
        st = ch.fold(frame.depth_m, intr, (x, y, yaw), pan_deg, tilt_deg)

    in the observation, every policy step:
        low63 = ch.channel((x, y, yaw))       # 63 values in [0, 1]

`grid` is the node's own `OccupancyGridV2`, and it MUST have
`low_enabled=False` - which is the shipped default and stays it. That is the
robot's exact twin of `SimOccupancyGrid(camera_low=True)`: with the LiDAR's
low fold off, nothing else writes or decays `grid.low`, so the camera's
evidence cannot be eroded at UNCONFIRMED_DECAY 0.80 per LiDAR scan everywhere
outside the LiDAR's 200 deg FOV - which is the rear arc the camera exists to
fill. `fold()` raises rather than silently sharing the layer.

CADENCE MATTERS AND IS THE CALLER'S JOB. `OCCUPIED_AT` 3.0 with
`HIT_INCREMENT` 1.0 needs FOUR consecutive folds, so at `CAM_FOLD_HZ` 5 Hz a
camera-only obstacle takes 0.8 s to confirm. That appearance lag is what the
policy trains against; folding faster or slower moves it.

NOTHING HERE IS WIRED INTO `control_node_v3.py` OR `camera_client.py`, and
`ray_extractor_v2.LOW_ENABLED_DEFAULT` STAYS False. The LiDAR's low channel
is correctly off and this does not turn it back on; it fills the same 63 dims
from a different sensor with a floor reference the LiDAR cannot build.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# All three are leaf modules that already load on the Jetson. `colour_fusion`
# owns the ONE definition of the frame chain and of the camera's near limit;
# `self_mask` owns the tank's own body; `sensor_fan` owns the ray table. None
# of them is re-derived here - CLAUDE.md 13.2, and 19.4 found four frame
# errors in the tool that was written to hunt frame errors.
import colour_fusion as CF
import floor_plane as FP
import self_mask as SM
from sensor_fan import all_angles_rad

# The evidence rules and the lattice, IMPORTED from the deployed extractor so
# a camera-sourced low reading confirms and expires exactly the way a
# LiDAR-sourced one does. `sim_grid.mark_camera` copies these same constants
# on the other side; `verify_fixlists` 30C pins the pair.
from ray_extractor import (BAND_Z_MIN, DECAY, HIT_INCREMENT, HIT_MAX,
                           OCCUPIED_AT, UNCONFIRMED_DECAY)
from ray_extractor_v2 import RAY_MAX, OccupancyGridV2

# ---------------------------------------------------------------------------
# GEOMETRY - mirrors of numbers that already exist, never second measurements
# ---------------------------------------------------------------------------
_MOUNT = CF.CameraMount()

# Lens height above the floor. `colour_fusion.CameraMount.base_z_m`, itself
# `measure_near_field.CAMERA_HEIGHT_M` 0.4064 m (16 in), measured 2026-09-02.
# `sim/camera_sim.LENS_HEIGHT_M` reads the same field of the same dataclass,
# so if the camera is raised (REALSENSE_PLAN 18.3 wants 0.50 to 0.52 m) BOTH
# sides move together and neither can be moved alone.
LENS_HEIGHT_M = float(_MOUNT.base_z_m)

# The D455's minimum depth. MEASURED on the tank 2026-09-07 by
# `measure_near_field.py`; the table is beside `colour_fusion.MIN_RANGE_M`
# and this follows it because it reads the same object.
CAM_MIN_RANGE_M = float(CF.MIN_RANGE_M)

# The floor blind disc, DERIVED, and at the measured minimum range it is
# ZERO. A floor point at ground range t is hypot(t, h) away along the beam, so
# the floor would be invisible inside sqrt(min_range^2 - h^2) of the lens -
# but 0.35 m sits BELOW the 0.4064 m lens, so there is no such region at all
# and the `max(0, ...)` below is load bearing. It read 0.324 m at the 0.52
# spec figure, where it cross-checked against REALSENSE_PLAN 18.3's
# independently tabulated 0.332 m at a 0.40 m lens.
FLOOR_BLIND_DISC_M = math.sqrt(max(CAM_MIN_RANGE_M ** 2 - LENS_HEIGHT_M ** 2,
                                   0.0))

# The channel's reporting horizon and normalising divisor. NOT the LiDAR low
# channel's 1.5 m: `sim/camera_sim.py` sets out at length why that number is a
# LiDAR ROSETTE fact (ring spacing growing as the square of range) and the
# camera's own bound is stereo disparity noise, which lands near it by
# unrelated physics. 3.0 is taken because it is `RAY_MAX`, so the main fan and
# the camera channel share one scale.
CAM_RAY_MAX_M = float(RAY_MAX)

# The top of this channel's class. A camera hit must be BELOW the main band's
# floor, because above it the LiDAR already reports it and the main fan keeps
# meaning what it always meant. `BAND_Z_MIN` 0.07 is the deployed value; the
# sim randomises its `band_lo` over (0.05, 0.25), which CONTAINS it, so the
# sim's domain randomisation covers the robot rather than excluding it
# (CLAUDE.md 16.3).
# FROZEN AT 0.07 on 2026-11-03: the camera is off the AMR, and the LiDAR band floor moving to 0.05
# is no reason to re-derive a channel that cannot run. If a camera returns, this must follow it.
LOW_Z_MAX_M = 0.07

# How often the CALLER must fold for the confirmation lag to match training.
# Mirror of `sim/camera_sim.CAM_FOLD_HZ`; this module does not schedule
# itself.
CAM_FOLD_HZ = 5.0

# ---------------------------------------------------------------------------
# DEPTH NOISE - the thing that actually bounds this channel
# ---------------------------------------------------------------------------
# sigma_Z = Z^2 * delta / (f * B), and Intel spec the D455 at "RMS error under
# 2% at 4 m". Both statements are the same statement:
#
#     f (848 wide, 87 deg HFOV) = (848/2) / tan(87/2 deg) = 446.8 px
#     B (D455 stereo baseline)  = 0.095 m
#     sigma_Z(4 m) = 0.02 * 4.0 = 0.080 m
#     => delta = 0.080 * (446.8 * 0.095) / 16.0 = 0.212 px, a normal subpixel
#        figure, so the spec line and the stereo formula agree
#     => coefficient = 0.02 * 4.0 / 4.0^2 = 0.005 per metre
#
#     Z = 1.0 m ->  5 mm      Z = 2.0 m -> 20 mm      Z = 3.0 m -> 45 mm
#
# SPEC FIGURES ON A CLEAN TARGET. Real scenes are worse, which is why the sim
# only ever scales them UP (RAND_CAM_SIGMA_SCALE 1.0 to 2.0) and why
# `sigma_scale` below is a constructor argument rather than a constant.
DEPTH_SPEC_RMS_FRAC = 0.02          # Intel: RMS error under 2% ...
DEPTH_SPEC_RANGE_M = 4.0            # ... at 4 m
DEPTH_SIGMA_COEF_PER_M = DEPTH_SPEC_RMS_FRAC / DEPTH_SPEC_RANGE_M   # 0.005

# How many sigma of headroom the gate carries above the three error budgets.
# 4, not 3: one sigma of extra headroom costs about 0.3 m of detection range
# on the smallest class and buys two orders of magnitude of false-fire margin,
# and a channel that paints the floor is the failure this whole file is
# written against.
CAM_GATE_SIGMA_K = 4.0

# Residual TILT and OFFSET the gate budgets for in the FLOOR REFERENCE. On
# this side both are MEASURED per frame by `CameraFloor` and are far inside
# these bounds (test group 2 prints the measured residual), so the gate is
# conservative rather than tight. They are kept at the sim's values anyway,
# because the sim draws its floor reference uniformly inside them and a gate
# that differed would be a different gate.
CAM_FLOOR_TILT_MAX_DEG = 0.5
CAM_FLOOR_TILT_MAX_SLOPE = math.tan(math.radians(CAM_FLOOR_TILT_MAX_DEG))
CAM_FLOOR_BIAS_MAX_M = 0.005

# THE LIDAR'S floor bias, recorded here ONLY so nobody unifies the two. This
# is the per-patch MINIMUM estimator's bias at the typical 20 000 points
# (CLAUDE.md 22.10 defect 1, table in the module docstring). Nothing computes
# with it. It is 8.6x `CAM_FLOOR_BIAS_MAX_M`, and the whole design rests on
# the difference. `sim/camera_sim.LIDAR_MIN_FLOOR_BIAS_M` carries the same
# number for the same reason.
LIDAR_MIN_FLOOR_BIAS_M = 0.0429


def sigma_range_m(rng_m, scale: float = 1.0):
    """Stereo depth RMS at a slant range, metres. Quadratic in range."""
    r = np.asarray(rng_m, dtype=np.float64)
    return DEPTH_SIGMA_COEF_PER_M * scale * r * r


def sigma_height_m(ground_t_m, z_m, lens_h_m: float = LENS_HEIGHT_M,
                   scale: float = 1.0):
    """How much of `sigma_range_m` lands on the HEIGHT.

    A range error runs ALONG THE BEAM, and the beam meets the floor at a
    grazing angle, so only part of it lands on the height. For a point at
    ground range t and height z the beam's depression has
    sin(alpha) = (h - z) / R, so

        sigma_height = sigma_Z * |h - z| / R = COEF * R * |h - z|

    For the FLOOR (z = 0) at 3 m that is 0.005 * 3.027 * 0.4064 = 6.2 mm, not
    the 45 mm the raw range figure suggests. That grazing attenuation is why
    the camera separates a 33 mm object from the floor further out than a
    naive reading of sigma_Z implies, and it is why the floor-reference terms
    below - which do NOT attenuate - dominate the gate past about a metre.
    """
    t = np.asarray(ground_t_m, dtype=np.float64)
    dz = lens_h_m - np.asarray(z_m, dtype=np.float64)
    rng = np.sqrt(t * t + dz * dz)
    return DEPTH_SIGMA_COEF_PER_M * scale * rng * np.abs(dz)


def floor_gate_m(ground_t_m, lens_h_m: float = LENS_HEIGHT_M,
                 sigma_scale: float = 1.0, k=None):
    """Minimum measured height, above the floor reference, that this module
    is willing to call an obstacle at ground range `t`.

    TERM FOR TERM `sim/camera_sim.floor_gate_m`, and
    `tests/test_camera_parity.py` group 1 asserts the two agree to 1e-12 over
    a range sweep. The sum of three budgets, each a bound the calibration
    actually guarantees rather than a fitted constant:

        k * sigma_height(t, z = 0)     stereo disparity noise, grazing
        CAM_FLOOR_TILT_MAX_SLOPE * t   residual tilt of the floor reference
        CAM_FLOOR_BIAS_MAX_M           residual offset of the floor reference

    At the shipped constants (h 0.4064, k 4, tilt 0.5 deg, bias 5 mm):

        t (m)    0.35   0.50   1.00   1.50   2.00   2.50   3.00
        gate mm  12.4   14.6   22.5   30.7   39.0   47.4   55.8
    """
    # `k` defaults to None and is resolved HERE rather than in the signature.
    # A default argument is bound once, at definition, so `k = CAM_GATE_SIGMA_K`
    # in the signature would leave the constant looking live while being
    # frozen - and a mutation test that moved it would silently pass. That is
    # the same shape as CLAUDE.md 22.10 defect 5, one level in.
    k = CAM_GATE_SIGMA_K if k is None else k
    t = np.asarray(ground_t_m, dtype=np.float64)
    return (k * sigma_height_m(t, 0.0, lens_h_m, sigma_scale)
            + CAM_FLOOR_TILT_MAX_SLOPE * t + CAM_FLOOR_BIAS_MAX_M)


# ---------------------------------------------------------------------------
# THE PER-CELL DECISION - and why it is not the sim's per-sample one
# ---------------------------------------------------------------------------
# The sim marches 128 bearings x ~60 samples = about 7 700 samples per frame.
# A real 848x480 frame is 407 000 pixels, 53x as many, and they are not spread
# evenly: a 5 cm cell 0.5 m ahead catches about 500 of them and one at 3 m
# about 8. At the gate's 4 sigma the per-SAMPLE false rate is 3.17e-5, so a
# per-sample rule that is quiet in the sim fires about 13 times a frame on the
# robot. THE ARITHMETIC CANNOT BE COPIED; the PROPERTY has to be.
#
# So a cell fires when its 90th-percentile height clears the gate:
#
#     q = the cell's (1 - CELL_HIT_FRAC) quantile of height above the floor
#     hit  <=>  n >= CELL_MIN_POINTS  AND  gate <= q < LOW_Z_MAX_M
#
# and a fraction test against a fixed threshold IS a quantile test, so both
# halves are two bincounts and no sort:
#
#     q >= gate         <=>  n(h >= gate) >= ceil(CELL_HIT_FRAC * n)
#     q <  LOW_Z_MAX_M  <=>  n(h >= band) <  ceil(CELL_HIT_FRAC * n)
#
# THE SECOND HALF IS NOT OPTIONAL, and leaving it out is a measured defect
# rather than a theoretical one: without it a WALL fires. The sim reads a
# height field, so its wall cell has a top at 1.5 m, is dropped by
# `z_meas < band_lo`, and never reaches the channel. A camera sees the wall's
# BASE, and the strip of it between the gate and the band floor is
# geometrically in this channel's class. Measured on a 1.5 m wall at 1.5 m:
# 2 of 63 bearings fired with the one-sided rule and 0 with this one. It is
# the same test the sim applies - the cell's TOP must be below band_lo - with
# a quantile standing in for the height field's exact top.
#
# WHY 0.10, DERIVED FROM BOTH SIDES:
#
#   the FLOOR side. The 90th percentile of a zero-mean Gaussian is 1.282
#   sigma; the gate stands at 4 sigma plus the two floor-reference budgets.
#   The floor's own statistic therefore sits at least 2.7 sigma below the
#   gate, and firing needs a TENTH of the cell's points to be 4 sigma
#   outliers. Binomially, at p = 3.17e-5: a 3-point cell (needs 1) is
#   9.5e-5 per frame, a 10-point cell 3.2e-4, a 500-point cell (needs 50)
#   is not representable. Four consecutive folds are required to confirm, so
#   the channel-level rate is under 1e-14 everywhere.
#
#   the OBJECT side. The camera looks DOWN at a low object from 0.4 m, so
#   most of its pixels land on the near vertical FACE, spread uniformly in
#   height from 0 to the object's top. The fraction of that face above the
#   gate is (h_top - gate) / h_top, so the detection threshold is
#   h_top >= gate / (1 - CELL_HIT_FRAC) = 1.11 x gate. THIS IS THE ONE PLACE
#   THE ROBOT IS BLINDER THAN THE SIM, and it is honest rather than
#   avoidable: the sim's world is a HEIGHT FIELD, so its object is a column
#   whose top is at h_top and which has no face to see. Measured cost, from
#   the gate table: the 33 mm class reaches 1.44 m instead of 1.66 m; the
#   50 mm class 2.4 m instead of 2.65; the 70 mm class and everything above
#   it still reach the full 3.0 m.
#
# A MAXIMUM WOULD BE UNUSABLE and it is worth saying why, because it is the
# obvious first idea: the maximum of n floor samples grows as
# sigma * sqrt(2 ln n), which is 3.7 sigma at n = 1000 - so a near cell's
# maximum crosses a 4 sigma gate about half the time. A quantile does not
# grow with n at all. That is the whole reason this rule is a fraction.
CELL_MIN_POINTS = 3
CELL_HIT_FRAC = 0.10
# ceil(CELL_HIT_FRAC * n), i.e. how many of a cell's n points must clear a
# threshold for the cell's quantile to clear it. One function so the two ends
# of the two-sided test cannot drift apart.
def _quantile_count(n_tot):
    return np.ceil(CELL_HIT_FRAC * n_tot)

CELL_DETECT_FACTOR = 1.0 / (1.0 - CELL_HIT_FRAC)     # 1.11, for the table


# ---------------------------------------------------------------------------
# THE FLOOR REFERENCE
# ---------------------------------------------------------------------------
# PATCH SIZE and PATCH COUNT are IMPORTED from `floor_plane`, not retyped: the
# two estimators must bin the floor the same way or the per-frame diagnostic
# below is comparing two different things as well as two different statistics.
FLOOR_PATCH_M = float(FP.PATCH_M)                    # 0.25
FLOOR_MIN_PATCHES = int(FP.MIN_PATCHES)              # 12
FLOOR_RANSAC_ITERS = int(FP.RANSAC_ITERS)            # 40
FLOOR_MAX_TILT_DEG = float(FP.MAX_TILT_DEG)          # 12.0

# THE ONE CONSTANT THAT IS NOT floor_plane's. Its RANSAC_TOL_M 0.04 is two
# sigma of the LiDAR's 23 mm floor RMS; the camera's floor scatter is its own
# and it is far smaller. DERIVED at import from this module's own noise model,
# at the WORST in-range value: 2 * sigma_height(3.0 m, z = 0) = 12.3 mm.
FLOOR_TOL_M = float(2.0 * sigma_height_m(CAM_RAY_MAX_M, 0.0))

# A patch needs enough points for its median to BE a median. At 8 the
# median's standard error is 1.253 * sigma / sqrt(8) = 0.44 sigma, which is
# 2.7 mm at the 6.2 mm worst-case floor sigma; below that the statistic is
# one or two order statistics and a couple of object pixels move it.
FLOOR_MIN_PATCH_PTS = 8

# How far the fitted floor may sit from z = 0 at the lens. The deprojection
# places the lens at exactly `base_z_m` above z = 0 by construction, so the
# floor SHOULD come out at zero and this window is the budget for everything
# that makes it not: the mount base is a tape measurement (self_mask's
# MOUNT_TAPE_M, 0.010 m), and the uncorrected tilt zero is bounded at 1 deg
# (sim RAND_CAM_TILT_BIAS_DEG), which displaces the floor by 0.052 m at 3 m.
# 0.10 m covers both with margin. A candidate outside it is a table top, a
# ghost, or a mount that has been knocked - none of which is the floor.
FLOOR_ANCHOR_WINDOW_M = 0.10

# The fit does not need every pixel. A patch median over 500 samples has a
# standard error of 0.34 mm at the worst-case floor sigma, so past a few tens
# of thousands of points nothing is bought and the lexsort is the dominant
# cost of the whole fold.
FLOOR_FIT_MAX_PTS = 60000

# NO EMA, on purpose, and this is a DIFFERENCE from `floor_plane` rather than
# an oversight. It smooths at 0.85 because the LiDAR mount is rigid and its
# fit is over a sparse rosette. Here the fit is over tens of thousands of
# pixels, so its own scatter is sub-millimetre and there is nothing to smooth
# - while the quantity it tracks genuinely MOVES: an uncorrected tilt-zero
# error appears as a floor slope whose direction rotates with PAN, and
# `self_mask.ROLL_UNMODELLED_DEG` 3.76 deg is a second, larger term of the
# same kind. On a sweeping gimbal a heavy EMA would lag exactly the error it
# is meant to remove. Raise it only if a bench measurement says the per-frame
# fit is noisy.
FLOOR_SMOOTH = 0.0


def _fit_plane_lsq(x, y, z):
    """Least-squares z = A x + B y + D. Returns (A, B, D) or None."""
    if x.size < 3:
        return None
    m = np.stack([x, y, np.ones_like(x)], axis=1)
    try:
        sol, *_ = np.linalg.lstsq(m, z, rcond=None)
    except np.linalg.LinAlgError:                        # pragma: no cover
        return None
    if not np.all(np.isfinite(sol)):                     # pragma: no cover
        return None
    return float(sol[0]), float(sol[1]), float(sol[2])


def _plausible(plane, lens_xy) -> bool:
    """The two guards, both of them `floor_plane`'s, for its reasons.

    TILT: a "floor" more slanted than FLOOR_MAX_TILT_DEG is not the floor. It
    has to be this loose rather than 0.5 deg, because the plane is ALSO
    absorbing the mount's own uncorrected tilt zero and roll, which is the
    whole point of fitting it.
    ANCHOR: the mount is rigid, so the floor is a known distance below the
    lens whatever the room is doing. A candidate outside the window has
    outvoted the floor with something that is not the floor.
    """
    a, b, d = plane
    if math.hypot(a, b) > math.tan(math.radians(FLOOR_MAX_TILT_DEG)):
        return False
    at_lens = a * lens_xy[0] + b * lens_xy[1] + d
    return abs(at_lens) <= FLOOR_ANCHOR_WINDOW_M


def _ransac_plane(px, py, pz, lens_xy):
    """A robust plane through per-patch candidates. Returns (A, B, D) or None.

    Deterministic: the generator is seeded inside the call, so the same
    candidates always give the same plane and a test cannot flake on a draw.
    """
    n = px.size
    if n < FLOOR_MIN_PATCHES:
        return None
    best_inl = None
    best_n = 0
    rng = np.random.default_rng(0)
    for _ in range(FLOOR_RANSAC_ITERS):
        i = rng.choice(n, size=3, replace=False)
        pl = _fit_plane_lsq(px[i], py[i], pz[i])
        if pl is None or not _plausible(pl, lens_xy):
            continue
        res = np.abs(pz - (pl[0] * px + pl[1] * py + pl[2]))
        inl = res <= FLOOR_TOL_M
        k = int(inl.sum())
        if k > best_n:
            best_n, best_inl = k, inl
    if best_inl is None or best_n < FLOOR_MIN_PATCHES:
        return None
    pl = _fit_plane_lsq(px[best_inl], py[best_inl], pz[best_inl])
    if pl is None or not _plausible(pl, lens_xy):
        return None
    return pl


class CameraFloor:
    """The camera's OWN floor reference: per-patch MEDIAN, then robust plane.

    Held across frames only so a refusal can be REPORTED against the previous
    answer; `fit()` never blends a new frame into an old one unless
    FLOOR_SMOOTH is raised, and it returns None rather than a stale plane when
    it cannot see enough floor. A frame with no floor reference has no height
    scale and must make no claim - see `CameraLowChannel.fold`.
    """

    def __init__(self, smooth: float = FLOOR_SMOOTH):
        self.smooth = float(smooth)
        self.plane: Optional[Tuple[float, float, float]] = None
        self.n_patches = 0
        self.patch_bias_m = float("nan")
        self.min_plane: Optional[Tuple[float, float, float]] = None

    # -- the two estimators, off ONE sort -----------------------------------

    @staticmethod
    def _patch_stats(x, y, z):
        """(px, py, median z, minimum z, count) per patch, from one lexsort.

        The MINIMUM comes free: it is the first element of each already-sorted
        run. That is what makes the 22.10 diagnostic cost nothing.
        """
        gx = np.floor(x / FLOOR_PATCH_M).astype(np.int64)
        gy = np.floor(y / FLOOR_PATCH_M).astype(np.int64)
        gx -= gx.min()
        gy -= gy.min()
        pid = gx * (gy.max() + 1) + gy
        order = np.lexsort((z, pid))
        pid_s, z_s = pid[order], z[order]
        uniq, start, cnt = np.unique(pid_s, return_index=True,
                                     return_counts=True)
        keep = cnt >= FLOOR_MIN_PATCH_PTS
        if not keep.any():
            e = np.zeros(0)
            return e, e, e, e, e.astype(np.int64)
        start, cnt = start[keep], cnt[keep]
        med = z_s[start + cnt // 2]
        mn = z_s[start]
        # Patch CENTRES from the sorted ids, so the plane is fitted in the
        # same absolute frame the heights are later measured in.
        xs, ys = x[order], y[order]
        cx = np.add.reduceat(xs, start)[:len(start)] / cnt
        cy = np.add.reduceat(ys, start)[:len(start)] / cnt
        return cx, cy, med, mn, cnt

    def fit(self, x, y, z, lens_xy):
        """Fit this frame. Returns the plane (A, B, D), or None if refused."""
        cx, cy, med, mn, cnt = self._patch_stats(x, y, z)
        self.n_patches = int(cx.size)
        if cx.size < FLOOR_MIN_PATCHES:
            return None
        pl = _ransac_plane(cx, cy, med, lens_xy)
        # THE 22.10 DIAGNOSTIC, and it costs one subtraction because the sort
        # already produced both statistics. The PER-PATCH difference is used
        # rather than the difference between two fitted planes: the planes
        # have to be compared somewhere, and evaluating two RANSAC fits at a
        # point outside the region they were fitted over turns a small tilt
        # disagreement into a large offset one. This is the quantity 22.10
        # actually tabulated.
        self.patch_bias_m = float(np.mean(med - mn))
        # The same fit over the MINIMUM candidates, kept so a caller can ask
        # for the plane rather than the scalar. It computes nothing the
        # channel uses.
        self.min_plane = _ransac_plane(cx, cy, mn, lens_xy)
        if pl is None:
            return None
        if self.plane is not None and self.smooth > 0.0:
            s = self.smooth
            pl = tuple(s * o + (1.0 - s) * n
                       for o, n in zip(self.plane, pl))
        self.plane = pl
        return pl

    # -- readers ------------------------------------------------------------

    def height_above(self, x, y, z):
        a, b, d = self.plane
        return z - (a * x + b * y + d)

    def residual_tilt_deg(self) -> float:
        if self.plane is None:
            return float("nan")
        return math.degrees(math.atan(math.hypot(self.plane[0],
                                                 self.plane[1])))

    def offset_at(self, x: float, y: float) -> float:
        if self.plane is None:
            return float("nan")
        a, b, d = self.plane
        return a * x + b * y + d

    def minus_min_at(self, x: float, y: float) -> float:
        """The same comparison at the PLANE level, for a caller that wants it.

        Noisier than `patch_bias_m` - it evaluates two independent RANSAC
        fits at a point that may sit outside the region either was fitted
        over - so `LowStats.floor_minus_min_m` carries the per-patch figure
        and this is here for a diagnostic that wants a specific place.
        """
        if self.plane is None or self.min_plane is None:
            return float("nan")
        a, b, d = self.min_plane
        return self.offset_at(x, y) - (a * x + b * y + d)


# ---------------------------------------------------------------------------
# WHERE EVERY PIXEL WENT
# ---------------------------------------------------------------------------

@dataclass
class LowStats:
    """One fold's accounting. Same shape and same reason as
    `colour_fusion.FuseStats`: "the channel is empty" has half a dozen causes
    and they are only distinguishable by which counter is holding everything.
    CLAUDE.md 26 is the record of a cloud that froze while every counter that
    could have said so was computed and thrown away.
    """

    considered: int = 0
    self_body: int = 0         # the TANK ITSELF, by name and not by accident
    no_depth: int = 0          # invalid or zero depth
    too_near: int = 0          # inside the D455's minimum
    too_far: int = 0           # past the channel's horizon
    outside: int = 0           # outside the rolling grid window
    above_band: int = 0        # the LiDAR's job, not this channel's
    below_gate: int = 0        # FLOOR, rejected by the gate and nothing else
    low: int = 0               # survived: a point in this channel's class

    cells_seen: int = 0
    cells_hit: int = 0
    floor_patches: int = 0
    floor_tilt_deg: float = float("nan")
    floor_offset_m: float = float("nan")
    # THE 22.10 DIAGNOSTIC: how far above a MINIMUM-fitted floor reference
    # this median-fitted one sits, over the camera's own patches, this frame.
    # It should be POSITIVE and should grow with the points per patch. Near
    # zero means somebody has replaced the median with a minimum, and the
    # empty-room test will be failing on the same run.
    floor_minus_min_m: float = float("nan")
    # 1 when the frame was dropped for want of a floor reference. A frame
    # that could not be measured and a frame that measured nothing are
    # different, and they read identically in a log otherwise.
    no_floor: int = 0
    self_mask_on: bool = False

    def as_dict(self) -> Dict[str, float]:
        out = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            out[k] = int(v) if isinstance(v, (bool, int)) else float(v)
        return out

    def accounted(self) -> bool:
        """Every considered pixel landed in exactly one bucket.

        The counters telescope, so this is a real invariant and not a
        tautology: an outcome that double-counted with `no_depth`, or one
        that quietly consumed pixels, breaks it.
        """
        return self.considered == (self.self_body + self.no_depth
                                   + self.too_near + self.too_far
                                   + self.outside + self.above_band
                                   + self.below_gate + self.low)


# ---------------------------------------------------------------------------

class CameraLowChannel:
    """A depth frame in, 63 bearing-indexed low-channel values out, WITH
    MEMORY.

    The memory is the point. A gimbal-mounted camera sees an 87 deg slice at
    a time and the policy reads all 63 bearings every step, so the grid is
    what turns a sweep into a channel. It is the deployed `OccupancyGridV2`,
    with the deployed evidence rules, so a camera-sourced low reading confirms
    and expires exactly the way a LiDAR-sourced one does.
    """

    def __init__(self,
                 grid: Optional[OccupancyGridV2] = None,
                 mount: Optional["CF.CameraMount"] = None,
                 angles=None,
                 sigma_scale: float = 1.0,
                 min_range_m: float = CAM_MIN_RANGE_M,
                 max_range_m: float = CAM_RAY_MAX_M,
                 stride: int = 1,
                 self_mask_on: bool = True,
                 floor_smooth: float = FLOOR_SMOOTH):
        if grid is None:
            grid = OccupancyGridV2()
        if grid.low_enabled:
            raise ValueError(
                "this grid has the LiDAR low channel ON, so the LiDAR would "
                "erode the camera's evidence at UNCONFIRMED_DECAY 0.80 per "
                "scan everywhere outside its 200 deg FOV - which is the rear "
                "arc the camera exists to fill. Build it with "
                "low_enabled=False (the shipped default). This is the exact "
                "twin of SimOccupancyGrid(camera_low=True).")
        self.grid = grid
        self.mount = _MOUNT if mount is None else mount
        self.angles = np.asarray(all_angles_rad() if angles is None
                                 else angles, dtype=np.float32)
        # The gate scales with the DEVICE's depth sigma, not with a guess.
        # The sim randomises this 1.0 to 2.0 and scales the injected noise and
        # the gate TOGETHER, because on the robot the noise model is a
        # per-device calibration and an extractor built for that device uses
        # that device's sigma. 1.0 is the spec figure and stands until a bench
        # sweep (measure_glossy.py, measure_range_accuracy.py) says otherwise.
        self.sigma_scale = float(sigma_scale)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.stride = max(1, int(stride))
        self.self_mask_on = bool(self_mask_on)
        self.floor = CameraFloor(floor_smooth)
        self.folds = 0
        self.refused = 0
        self.last: LowStats = LowStats()
        self._ray_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}

    # -- the frame ----------------------------------------------------------

    def _rays(self, intr: "CF.Intrinsics"):
        """Per-pixel unit-depth optical directions, cached per intrinsics.

        (u - ppx) / fx and (v - ppy) / fy, exactly the inverse of
        `Intrinsics.project`. Cached because they depend on nothing that
        changes between frames.
        """
        key = (intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy)
        got = self._ray_cache.get(key)
        if got is None:
            u = ((np.arange(intr.width, dtype=np.float32) - np.float32(intr.ppx))
                 / np.float32(intr.fx))
            v = ((np.arange(intr.height, dtype=np.float32) - np.float32(intr.ppy))
                 / np.float32(intr.fy))
            got = (u, v)
            if len(self._ray_cache) < 8:
                self._ray_cache[key] = got
        return got

    def fold(self,
             depth_m: np.ndarray,
             intr: "CF.Intrinsics",
             pose_xy_yaw: Tuple[float, float, float],
             pan_left_deg: float = 0.0,
             tilt_down_deg: float = 0.0) -> LowStats:
        """Observe once and fold into `grid.low`. Returns this frame's stats.

        `depth_m`   (H, W) float metres, ALIGNED TO COLOUR, 0 or non-finite
                    for no return - exactly `camera_link.Frame.depth_m`.
        `intr`      the intrinsics THE CAMERA REPORTED for this frame. Never a
                    spec-sheet default: REALSENSE_PLAN 16.5, and they ride the
                    frame header for this reason.
        `pose_xy_yaw`  the CHASSIS ROTATION CENTRE at the SHUTTER time, with
                    the floor at z = 0. THE RAW POSE, not the led one: the
                    lead is a prediction for steering (CLAUDE.md 20.4), and
                    measuring heights against a predicted pose smears every
                    surface by the lead distance. Same rule `camera_client`
                    already follows for the colour fuse.
        `pan_left_deg`, `tilt_down_deg`  as MEASURED, not as commanded
                    (REALSENSE_PLAN 2.1, CLAUDE.md 17.3). A gimbal that is not
                    connected reports None and the caller passes 0.0, which is
                    correct for a bolted camera - and the caller records which
                    it was.
        """
        st = LowStats(self_mask_on=self.self_mask_on)
        d = np.asarray(depth_m)
        if d.ndim != 2:
            raise ValueError(f"depth must be (H, W), got {d.shape}")
        if d.shape != (intr.height, intr.width):
            raise ValueError(f"frame {d.shape} does not match the intrinsics "
                             f"{(intr.height, intr.width)}; a mask or a "
                             "deprojection computed at one resolution cannot "
                             "be applied at another")
        d = d[::self.stride, ::self.stride]
        st.considered = int(d.size)
        self.folds += 1

        g = self.grid
        x0, y0, yaw = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]),
                       float(pose_xy_yaw[2]))
        g.recenter((x0, y0))

        # -- 1. THE TANK ITSELF, FIRST AND BY NAME --------------------------
        # Before the depth tests and subtracted from them, so a pixel looking
        # at the robot's own nose is counted as `self_body` and not as
        # `no_depth`. That is the whole point of the counter: the two have
        # different fixes and the body one is not a fault at all.
        # `colour_fusion.fuse_frame` orders it the same way for the same
        # reason. It is geometric and never reads the depth image, so it says
        # the same thing about a bright room and a lens cap.
        if self.self_mask_on:
            body = SM.self_pixel_mask(intr, self.mount, pan_left_deg,
                                      tilt_down_deg)[::self.stride,
                                                     ::self.stride]
        else:
            body = np.zeros(d.shape, dtype=bool)
        st.self_body = int(body.sum())

        # -- 2. valid depth --------------------------------------------------
        good = np.isfinite(d) & (d > 0.0) & ~body
        st.no_depth = int(d.size - st.self_body - int(good.sum()))
        vi, ui = np.nonzero(good)
        if vi.size == 0:
            self.last = st
            return st

        # -- 3. deproject, and into the odom frame --------------------------
        uu, vv = self._rays(intr)
        uu = uu[::self.stride]
        vv = vv[::self.stride]
        z_o = d[vi, ui].astype(np.float64)
        p_opt = np.empty((vi.size, 3), dtype=np.float64)
        p_opt[:, 0] = uu[ui] * z_o
        p_opt[:, 1] = vv[vi] * z_o
        p_opt[:, 2] = z_o
        r_cam, t_cam = CF.camera_to_odom((x0, y0, yaw), self.mount,
                                         pan_left_deg, tilt_down_deg)
        # `r_cam` maps OPTICAL into odom, so row vectors go through its
        # transpose. Same convention `colour_fusion` uses in the other
        # direction, and there is exactly one definition of the chain.
        p = p_opt @ r_cam.T + t_cam[None, :]

        # -- 4. the range window --------------------------------------------
        # SLANT, not optical Z, because `sim/camera_sim.horizon_visible` gates
        # hypot(t, z - h) and this has to agree with it. NOTE THE PHYSICS: the
        # true stereo limit is on optical Z (disparity is f * B / Z), which is
        # stricter by up to 1 / cos(vfov_half) = 1.14x at the frame edge. The
        # difference only exists for pixels the real camera would not have
        # returned in the first place - it enforces its own minimum by
        # returning nothing - so parity is worth more here than the 6 cm.
        slant = np.sqrt(np.einsum("ij,ij->i", p_opt, p_opt))
        dxl = p[:, 0] - t_cam[0]
        dyl = p[:, 1] - t_cam[1]
        t_ground = np.hypot(dxl, dyl)
        near = slant < self.min_range_m
        far = (~near) & (t_ground > self.max_range_m)
        st.too_near = int(near.sum())
        st.too_far = int(far.sum())
        keep = ~near & ~far
        if not keep.any():
            self.last = st
            return st
        p = p[keep]
        t_ground = t_ground[keep]

        # -- 5. the cells ----------------------------------------------------
        # `origin` is the corner of cell 0, and _ox is an integer, so
        # floor((x - ox) / res) == floor(x / res) - _ox exactly. This is the
        # same lattice `OccupancyGridV2._cells` computes, written from the
        # public `origin` so it cannot be broken by a signature change.
        ox, oy = g.origin
        ix = np.floor((p[:, 0] - ox) / g.res).astype(np.int64)
        iy = np.floor((p[:, 1] - oy) / g.res).astype(np.int64)
        inside = (ix >= 0) & (ix < g.n) & (iy >= 0) & (iy < g.n)
        st.outside = int((~inside).sum())
        if not inside.any():
            self.last = st
            return st
        p = p[inside]
        t_ground = t_ground[inside]
        lin = (iy[inside] * g.n + ix[inside])

        # -- 6. THE FLOOR REFERENCE, from the camera's own pixels ------------
        n = p.shape[0]
        if n > FLOOR_FIT_MAX_PTS:
            s = int(math.ceil(n / FLOOR_FIT_MAX_PTS))
            fx, fy, fz = p[::s, 0], p[::s, 1], p[::s, 2]
        else:
            fx, fy, fz = p[:, 0], p[:, 1], p[:, 2]
        plane = self.floor.fit(fx, fy, fz, (t_cam[0], t_cam[1]))
        st.floor_patches = self.floor.n_patches
        if plane is None:
            # NO REFERENCE, NO CLAIM. Nothing is folded and nothing is marked
            # seen, so no evidence moves in either direction. `floor_plane`
            # HOLDS its last plane instead, and the difference is deliberate:
            # a refusal there blinds the whole sensing band, a refusal here
            # costs one frame of one channel, and a stale reference is exactly
            # how a height gate ends up measured against the wrong zero.
            st.no_floor = 1
            st.below_gate = n            # accounted, and not claimed
            self.refused += 1
            self.last = st
            return st
        st.floor_tilt_deg = self.floor.residual_tilt_deg()
        st.floor_offset_m = self.floor.offset_at(t_cam[0], t_cam[1])
        st.floor_minus_min_m = self.floor.patch_bias_m

        # -- 7. height, and the RANGE-DEPENDENT gate -------------------------
        h = self.floor.height_above(p[:, 0], p[:, 1], p[:, 2])
        above = h >= LOW_Z_MAX_M
        gate = floor_gate_m(t_ground, LENS_HEIGHT_M, self.sigma_scale)
        over_gate = h >= gate
        st.above_band = int(above.sum())
        st.low = int((over_gate & ~above).sum())
        st.below_gate = int(n - st.above_band - st.low)

        # -- 8. per-cell: seen, and the TWO-SIDED quantile rule --------------
        # `over_gate` deliberately INCLUDES the points above the band: the
        # statistic being tested is the cell's own top, and dropping the tall
        # points before taking a quantile would move that top down and let a
        # wall's base masquerade as a low object.
        nn = g.n * g.n
        n_tot = np.bincount(lin, minlength=nn)
        n_gate = np.bincount(lin[over_gate], minlength=nn)
        n_band = np.bincount(lin[above], minlength=nn)
        need = _quantile_count(n_tot)
        seen_flat = n_tot > 0
        hit_flat = ((n_tot >= CELL_MIN_POINTS)
                    & (n_gate >= need) & (n_band < need))
        st.cells_seen = int(seen_flat.sum())
        st.cells_hit = int(hit_flat.sum())
        self.mark_camera(seen_flat.reshape(g.n, g.n),
                         hit_flat.reshape(g.n, g.n))
        self.last = st
        return st

    # -- the evidence rules -------------------------------------------------

    def mark_camera(self, seen: np.ndarray, hit: np.ndarray) -> None:
        """Fold one camera frame into `grid.low`, by the DEPLOYED rules.

        TERM FOR TERM `sim/sim_grid.SimOccupancyGrid.mark_camera`, which is
        itself a copy of `ray_extractor.OccupancyGrid`'s rules in its order
        and with its constants:

            seen cells fade by DECAY - being looked at and missed is
              informative, however established the cell is
            sub-threshold cells neither hit NOR looked at expire at
              UNCONFIRMED_DECAY
            hit cells then gain exactly HIT_INCREMENT - one FRAME, one vote,
              whatever number of pixels landed in the cell

        So a camera-only obstacle needs FOUR consecutive folds to cross
        OCCUPIED_AT, which at CAM_FOLD_HZ 5 Hz is 0.8 s of appearance lag.
        That is the honest number and the policy trains against it.

        `tests/test_camera_channel.py` group 5 asserts this is bit-identical
        to the deployed `OccupancyGrid._fade_unconfirmed` composition, which
        is the cross-implementation oracle rather than a restatement.

        WHAT IT DOES NOT TOUCH, every omission on purpose and the same list
        `mark_camera` gives: `grid.grid` (the main band is the LiDAR's),
        `grid.observed` (it gates the main fan's VALIDITY flag and the
        planner's votes - a camera look is not a LiDAR observation) and
        `grid.plan_occ`, which follows from `observed`.
        """
        g = self.grid
        fac = np.where(seen, np.float32(DECAY), np.float32(1.0))
        fac = np.where(~seen & ~hit & (g.low < g.occupied_at),
                       np.float32(UNCONFIRMED_DECAY), fac).astype(np.float32)
        g.low *= fac
        g.low += hit.astype(np.float32) * np.float32(HIT_INCREMENT)
        np.clip(g.low, 0.0, HIT_MAX, out=g.low)

    # -- the channel --------------------------------------------------------

    def low_rays(self, pose_xy_yaw) -> np.ndarray:
        """(63,) metres to the nearest confirmed low cell per bearing.

        The march is `OccupancyGridV2.extract_low_rays`, which mirrors
        `sim_grid.low_rays` term for term - same origin (the LiDAR sensor
        position, not the lens: these are the POLICY's bearings and the policy
        reads every other channel from there), same angles, same half-cell
        step, same RAY_MIN_M floor. A miss reads `max_range_m`.
        """
        x, y, yaw = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]),
                     float(pose_xy_yaw[2]))
        return self.grid.extract_low_rays((x, y), yaw, self.angles,
                                          max_range=self.max_range_m)

    def channel(self, pose_xy_yaw) -> np.ndarray:
        """(63,) in [0, 1]: `low_rays` normalised by the channel's own
        horizon, which is what the observation carries. 1.0 means "nothing low
        within CAM_RAY_MAX_M", NOT "clear to 3 m in the main band"."""
        return np.clip(self.low_rays(pose_xy_yaw) / self.max_range_m, 0.0, 1.0)

    def as_dict(self) -> Dict[str, float]:
        """What a drive log should record. A log that cannot say which
        contract it ran under is how the low channel survived two weeks
        (CLAUDE.md 17.3, 22.7)."""
        out = self.last.as_dict()
        out.update({"folds": self.folds, "refused": self.refused,
                    "sigma_scale": self.sigma_scale,
                    "gate_at_1m_mm": float(floor_gate_m(1.0, LENS_HEIGHT_M,
                                                        self.sigma_scale)
                                           * 1000.0),
                    "cam_ray_max_m": self.max_range_m})
        return out


__all__ = [
    "CameraLowChannel", "CameraFloor", "LowStats",
    "floor_gate_m", "sigma_range_m", "sigma_height_m",
    "LENS_HEIGHT_M", "CAM_MIN_RANGE_M", "CAM_RAY_MAX_M", "LOW_Z_MAX_M",
    "FLOOR_BLIND_DISC_M", "CAM_FOLD_HZ",
    "CAM_GATE_SIGMA_K", "CAM_FLOOR_TILT_MAX_DEG", "CAM_FLOOR_TILT_MAX_SLOPE",
    "CAM_FLOOR_BIAS_MAX_M", "LIDAR_MIN_FLOOR_BIAS_M",
    "DEPTH_SIGMA_COEF_PER_M", "DEPTH_SPEC_RMS_FRAC", "DEPTH_SPEC_RANGE_M",
    "CELL_MIN_POINTS", "CELL_HIT_FRAC", "CELL_DETECT_FACTOR",
    "FLOOR_PATCH_M", "FLOOR_MIN_PATCHES", "FLOOR_MIN_PATCH_PTS",
    "FLOOR_TOL_M", "FLOOR_MAX_TILT_DEG", "FLOOR_ANCHOR_WINDOW_M",
    "FLOOR_FIT_MAX_PTS", "FLOOR_SMOOTH",
]


def _table() -> int:
    """Print the gate and what it can see. `python3 camera_channel.py`."""
    print(f"camera low channel: lens {LENS_HEIGHT_M:.4f} m up, "
          f"min range {CAM_MIN_RANGE_M:.2f} m (floor blind disc "
          f"{FLOOR_BLIND_DISC_M:.3f} m), horizon {CAM_RAY_MAX_M:.1f} m, "
          f"class below {LOW_Z_MAX_M * 1000:.0f} mm")
    print(f"gate = {CAM_GATE_SIGMA_K:.0f} sigma_h(t) + "
          f"tan({CAM_FLOOR_TILT_MAX_DEG}deg) t + "
          f"{CAM_FLOOR_BIAS_MAX_M * 1000:.0f} mm")
    print(f"\n{'t (m)':>7} {'sigma_h mm':>11} {'gate mm':>9} "
          f"{'face mm':>9}")
    for t in (0.35, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        gm = float(floor_gate_m(t)) * 1000.0
        print(f"{t:>7.2f} {float(sigma_height_m(t, 0.0)) * 1000:>11.2f} "
              f"{gm:>9.1f} {gm * CELL_DETECT_FACTOR:>9.1f}")
    print("\n'face mm' is the smallest object a VERTICAL FACE of which is "
          "still detected,\ni.e. gate / (1 - CELL_HIT_FRAC). A flat top is "
          "detected at the gate itself.")
    print(f"\nfloor reference: per-patch MEDIAN over {FLOOR_PATCH_M:.2f} m "
          f"patches, >= {FLOOR_MIN_PATCH_PTS} points each,\n"
          f"                 RANSAC tol {FLOOR_TOL_M * 1000:.1f} mm, "
          f">= {FLOOR_MIN_PATCHES} patches, tilt <= {FLOOR_MAX_TILT_DEG} deg, "
          f"anchor +-{FLOOR_ANCHOR_WINDOW_M * 1000:.0f} mm")
    print(f"                 the LiDAR's MINIMUM estimator biases "
          f"{LIDAR_MIN_FLOOR_BIAS_M * 1000:.1f} mm at 20k points; this one "
          f"is unbiased")
    return 0


if __name__ == "__main__":
    raise SystemExit(_table())
