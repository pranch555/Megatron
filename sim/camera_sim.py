"""A faithful batched depth-camera sensor model, for the LOW observation channel.

WHAT THIS IS FOR
----------------
`world_gen` gives every cell a HEIGHT, and two different thresholds read it:

    solid    height >  GROUND_CLEARANCE_M (0.0330)   collision and clearance
    visible  height >= band_lo (0.05 to 0.25)        what the LiDAR grid gets

Anything between the two is FULLY COLLIDABLE AND ABSENT FROM EVERY LIDAR RAY.
That is the bag the tank drove into on 2026-08-17, and it is generated on
purpose: `FREE_HEIGHT_BANDS` puts 30% of free-standing clutter in the
0.033-0.070 m trap window. Measured with `WorldGen.hidden_fraction()` on this
tree, 128 envs per level, seed 0:

    level      0      1      2      3      4      5      6      7
    hidden  0.000  0.000  0.033  0.031  0.055  0.056  0.055  0.056

so from level 2 on, about 3 to 6 percent of every room's solid cells are
invisible to the whole 258-dim observation. A depth camera can see them, and
REALSENSE_PLAN 13.0 found the place to put them: the 63 LOW-channel dims (50
fan + 13 rear) are the CONSTANT 1.0 on both sides today, because
`LOW_CHANNEL_ENABLED` and `ray_extractor_v2.LOW_ENABLED_DEFAULT` are both
False. A gimbal-mounted depth camera produces exactly the quantity that
channel already means. No new contract, no new dims, `OBS_DIM` unchanged.

THE ONE RULE THIS MODULE EXISTS TO OBEY
---------------------------------------
CLAUDE.md section 22 is fifty observation dims that were a CONSTANT in
training and a permanent near-field hazard field on the robot, and it cost two
weeks of misdiagnosed overturning. Its cause was a height gate one sigma below
the floor's own noise. So:

    THE SIMULATOR MUST NEVER SHOW THE POLICY MORE THAN THE ROBOT CAN SEE.

Every judgement call below is made toward BLINDNESS, and each one says so in a
comment beginning "ERRED:".

-- THE VISIBILITY MODEL, AND WHY IT IS A CUMMAX ---------------------------

A camera at lens height h, tilted DOWN by theta, vertical half-FOV phi,
looking along one bearing over a per-cell height field, sees a cell at ground
range t with top height z if and only if all four hold:

    e(t) = atan2(z - h, t)                      elevation of the cell top
    e(t) > max(e(t') for every t' < t)          it clears everything nearer
    -theta - phi <= e(t) <= -theta + phi        inside the vertical FOV
    hypot(t, z - h) >= min_range                beyond the minimum depth

The second line is a running maximum over the range axis, so occlusion is
EXACT at the same tensor shape the existing `sim_grid` march already costs.
Verified against a brute-force reference that walks the actual sight line
sample by sample: 400 of 400 random height fields agreed exactly, and
`sim/tests/test_camera_sim.py` group 1 ports that reference and runs it
against this module.

Two consequences of the model that are deliberate and conservative:

  - the horizon accumulates from EVERY nearer cell whether or not that cell's
    top was inside the FOV. A 2 m wall whose top is above the frame still
    occludes everything behind it, which is what a real camera does.
  - a cell whose TOP is out of frame is not marked observed even though its
    lower half is in frame. ERRED: toward not-observed, so the camera never
    claims to have looked at something it only partly saw.

-- WHAT IT REPORTS, AND WHAT IT REFUSES TO REPORT -------------------------

Only the LOW class: a cell is a camera hit when its MEASURED height clears the
floor gate and is still below this episode's `band_lo`. A wall, a bin or a
person measures far above `band_lo` and is dropped, so the channel keeps
meaning "how near is the nearest LOW thing at this bearing" and the main fan
keeps meaning what it always meant.

There is NO ground-truth shortcut anywhere in the hit test. The floor is
height 0.0 and it is rejected by the GATE, not by a `height > 0` check, which
is the only way the empty-room test in group 4 can mean anything.

-- THE FLOOR REFERENCE, AND WHY THE CAMERA BEATS THE LIDAR AT THIS ---------

This is the strongest argument for the whole work package, so it is written
out rather than assumed.

CLAUDE.md 22.10 defect 1: `floor_plane.FloorPlane` fits the floor to the
PER-PATCH MINIMUM, deliberately, because an object standing on the floor can
only push a return UP and a minimum is the one estimator clutter cannot bias.
The price is that the plane sits as a LOWER ENVELOPE of the floor's own noise,
so every point reads HIGH, and the bias GROWS WITH CLOUD DENSITY. Measured
with the real estimator in the loop, flat floor, sigma 23 mm:

    cloud points   mean levelled height   p99.5    above a 50 mm gate
        2 000            +10.4 mm         +69 mm         4.3%
       20 000            +42.9 mm        +102 mm        37.8%    <- typical
       40 000            +48.4 mm        +108 mm        47.1%

and 22.10's conclusion: "no fixed height threshold can work at all ... That
needs a SECOND, mean-or-median floor reference - not a different constant."

THE LOWER-ENVELOPE BIAS IS NOT A FACT ABOUT LOW CHANNELS. IT IS A FACT ABOUT
SPARSE SENSORS. A rosette puts a handful of returns on a 0.25 m patch, too few
to support a robust median, so the minimum is the only estimator available. A
D455 puts THOUSANDS of pixels on the same patch, so it can take a local
MEDIAN, and a median of a symmetric noise distribution is unbiased. The
standard error of a median over N samples of sigma is 1.253 * sigma / sqrt(N):
at sigma 3 mm and N 2000 that is 0.08 mm, i.e. nothing.

So this module models the CAMERA's floor reference as MEDIAN-derived and
records the LiDAR's MINIMUM-derived bias beside it as the thing it is NOT.
`LIDAR_MIN_FLOOR_BIAS_M` and `CAM_FLOOR_BIAS_MAX_M` are separate symbols on
purpose, they differ by about 9x, and `sim/tests/test_camera_sim.py` group 9
plus `verify_fixlists` section 30 pin the separation. THEY ARE NOT THE SAME
CONSTANT AND MUST NEVER BE UNIFIED: they are two different estimators with two
different failure modes, and the design rests on the difference.

-- WHAT BOUNDS THE RANGE: DISPARITY NOISE, NOT RING SPACING ---------------

`S.LOW_RAY_MAX_M` is 1.5 m and this channel does NOT inherit it. That number
is a LiDAR ROSETTE fact with its own derivation (CLAUDE.md 12.5: "the beam
rings land on the floor at a spacing growing with the SQUARE of range, so past
~1.5 m a small object falls between them"). A dense pixel grid does not
undersample that way.

The camera has its own bound, and it lands in a similar place BY A COMPLETELY
UNRELATED PHYSICS. A stereo pair recovers depth from disparity d = f*B/Z, so a
subpixel disparity error delta propagates as

    sigma_Z = Z^2 * delta / (f * B)

which is quadratic in range, exactly like the ring spacing, and for entirely
different reasons. WRITE BOTH DERIVATIONS DOWN, because a future session will
otherwise notice the duplication and unify them.

-- WHY REDEFINING THIS SCALE IS FREE --------------------------------------

Those 63 dims are the constant 1.0 on both sides today, so NO TRAINED
CHECKPOINT HAS EVER LEARNED ANYTHING FROM THEM - including
`checkpoints/2026-08-30_15-40-11/model_4000.pt`, the current best policy at
258 dims and 2 actions. Giving the camera its own normalisation cannot
invalidate it. Do not "fix" `CAM_RAY_MAX_M` back to `S.LOW_RAY_MAX_M`.

-- HOW THE WIRING PACKAGE USES THIS (this module does NOT wire itself) ----

    cam = CameraSensor(num_envs, device=dev, seed=seed)

    on reset(idx):      cam.reset_idx(idx, x, y, yaw, pan_deg, tilt_deg)
    every BODY step:    cam.push_pose(x, y, yaw, pan_deg, tilt_deg)
    every CAM_FOLD_DECIM body steps:
                        cam.fold(grid, to_sensor(world.height), world.band_lo)
    in the observation: grid.low_rays(x, y, yaw, FAN_ANGLES,
                                      max_range=CAM_RAY_MAX_M) / CAM_RAY_MAX_M

`grid` must be built with `SimOccupancyGrid(..., camera_low=True)`, or the
LiDAR's own low fold will erode the camera's evidence at UNCONFIRMED_DECAY
0.80 per scan everywhere outside the LiDAR's 200 deg FOV - which is precisely
the rear arc the camera exists to fill. `fold` refuses by name rather than
degrading quietly.

TWO CONSEQUENCES THE WIRING PACKAGE HAS TO HANDLE, both deliberate:

  1. `tank_task` currently passes `low_occ=to_sensor(world.low_visible())` on
     every `grid.update`. With `camera_low=True` that call RAISES, because
     two writers with two cadences on one layer is how the low channel went
     wrong the first time. Drop the argument when the camera owns the layer;
     the handoff is meant to be explicit rather than silent.
  2. The normalising divisor is `CAM_RAY_MAX_M`, NOT `S.LOW_RAY_MAX_M`, and
     `low_rays` already takes `max_range` as an argument so this is a caller
     choice and not an edit to the grid's default. Do not let the two share
     one divisor: they are different sensors bounded by different physics.

Also expose, for the LATER gimbal-aiming package and not for this one:
`grid.cam_observed` and `grid.cam_unobserved_count(x, y, radius_m, stride)`.
See the LOOKING POTENTIAL block below.

THE HEIGHT FIELD MUST BE TRANSPOSED. `world_gen` indexes [ix, iy]; this grid,
`ray_extractor` and `update()`'s `truth_occ` all index [iy, ix]. Pass
`tank_task.to_sensor(world.height)`. That exact mismatch has already cost this
project one real bug (world_gen's GRID CONVENTION block).

Nothing here is wired into `tank_task`, the observation or the action space.
That is a separate, separately reviewable work package.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The two numbers that already exist in the deployment tree. MIRRORED, not
# retyped: `verify_fixlists` section 30 pins each pair, and the mount comes
# from the same dataclass `colour_fusion.camera_to_odom` uses, so the sim's
# lens cannot sit somewhere the fusion's lens does not.
from colour_fusion import MIN_RANGE_M as _FUSION_MIN_RANGE_M   # noqa: E402
from colour_fusion import CameraMount as _CameraMount          # noqa: E402

# THE TANK'S OWN BODY. `self_mask` is the ONE model of it (two axis-aligned
# boxes in the chassis frame, plus the mount-tape dilation), and it already
# inherits `colour_fusion`'s pan-then-tilt chain rather than re-deriving it.
# IMPORTED, NEVER RETYPED: a fourth copy of the deck and mast dimensions is
# how the two sides of a sensor drift apart, which is the whole subject of
# CLAUDE.md section 22. It is numpy and leaf-only (colour_fusion, floor_plane,
# sensor_fan) so the import costs nothing the sim was not already paying.
import self_mask as _SM                                        # noqa: E402

from . import tank_spec_sim as S                               # noqa: E402
from .sim_grid import RESOLUTION                               # noqa: E402

_MOUNT = _CameraMount()

# ---------------------------------------------------------------------------
# GEOMETRY - every one of these is a mirror of a number that already exists
# ---------------------------------------------------------------------------
# Lens height above the floor. `colour_fusion.CameraMount.base_z_m`, itself
# `measure_near_field.CAMERA_HEIGHT_M` 0.4064 m (16 in), measured 2026-09-02.
#
# REALSENSE_PLAN 18.3 wants this at 0.50 to 0.52 m and gives two independent
# reasons. If the camera is raised, THIS NUMBER MOVES BY ITSELF because it is
# read from the mount, and the blind disc below shrinks with it.
LENS_HEIGHT_M = float(_MOUNT.base_z_m)
# Pan-axis position in the CHASSIS frame (rotation centre), at pan = tilt = 0.
# Negative x because the gimbal sits toward the rear.
LENS_BASE_X_M = float(_MOUNT.base_x_m)
LENS_BASE_Y_M = float(_MOUNT.base_y_m)

# D455 DEPTH field of view. MEASURED 2026-09-07 off the device itself, serial
# 313522303117, firmware 5.17.3.10, over USB 3.2, by reading the depth
# stream's own intrinsics and taking 2*atan(w/2fx):
#
#     848x480    fx 431.717  fy 431.717   HFOV 88.97   VFOV 58.14
#     1280x720   fx 651.649  fy 651.649   HFOV 88.97   VFOV 57.84
#     640x480    fx 390.989  fy 390.989   HFOV 78.60   VFOV 63.09
#
# 848x480 is the resolution the robot runs, so that row is the one used.
#
# WHAT THIS REPLACED, AND WHY IT MATTERED. These were the SPEC figures 87.0
# and 58.5, and the randomisation below only ever narrows, so
# `RAND_CAM_HFOV_DEG` ran (78.3, 87.0) - which EXCLUDES the real camera's
# 88.97 entirely. Every episode trained on a camera narrower than the one
# bolted to the tank. That is CLAUDE.md 17.1's failure exactly, where
# `RAND_STICTION_FRAC` (0.15, 0.70) excluded a measured 0.84 and had to be
# widened to contain reality: "a randomisation that excludes reality trains
# the policy against a machine that does not exist".
#
# NOTE 640x480 IS A DIFFERENT CROP, not a rescale - it is narrower and
# TALLER. So the resolution the robot runs at is itself a training
# assumption, and changing it changes this constant.
#
# The randomisation still only ever NARROWS from here, which is now the
# conservative direction rather than a systematic error: a sim camera with a
# wider field than the robot's is section 22 with the sign flipped.
HFOV_DEG = 88.97
VFOV_DEG = 58.14

# D455 minimum depth: under this the two lenses see views too different to
# match. MEASURED, 2026-09-07 - `measure_near_field.py` was run at last and
# the 0.52 spec figure this inherited was out by 37%. The table and the choice
# of 0.35 over the 0.330 hard floor are beside `colour_fusion.MIN_RANGE_M`.
#
# ONE THING THE MEASUREMENT FOUND THAT THIS MODULE DOES NOT MODEL, recorded
# because it is this module's own rule broken the other way. On the robot the
# camera does not fail RAY BY RAY, it fails the WHOLE FRAME at once: on a flat
# wall every pixel is further from the lens than the centre, so a gate at 0.33
# cannot kill anything while the centre still reads 0.334 - and the measured
# valid fraction went 79% -> 55% -> 3% over three rows, with the frame corners
# still at 0.42 m in the last of them. This module keeps returning those
# corners. That is RICHER in sim than on the robot, the direction the header
# forbids, and it is a change to the visibility path rather than a constant.
CAM_MIN_RANGE_M = float(_FUSION_MIN_RANGE_M)

# The floor blind disc, DERIVED, and at the measured minimum range it is
# ZERO. A floor point at ground range t is hypot(t, h) away along the beam, so
# the floor is invisible inside sqrt(min_range^2 - h^2) of the lens - and with
# min_range 0.35 m BELOW the 0.4064 m lens height there is no such region:
# the floor directly under the lens is already outside the minimum range.
#
#     sqrt(0.35^2 - 0.4064^2)  ->  negative, clamped to 0.000 m
#     sqrt(0.52^2 - 0.4064^2)  =   0.324 m, what this read until 2026-09-07
#
# CROSS-CHECK on the old value, kept because it validated the formula: 
# REALSENSE_PLAN 18.3 tabulates "cam 0.40 m -> floor invisible within 0.332 m
# horizontally", and this formula at h = 0.40 and the spec 0.52 gives
# sqrt(0.2704 - 0.1600) = 0.332 m exactly.
#
# WHAT NOW BOUNDS THE NEAR FLOOR is the bottom edge of the vertical field of
# view, which is a TILT question and no longer a sensor one. `gimbal.py`'s
# header carries the table. This also voids the blind-disc half of
# REALSENSE_PLAN 18.3's case for raising the lens to 0.52 m.
FLOOR_BLIND_DISC_M = math.sqrt(max(CAM_MIN_RANGE_M ** 2 - LENS_HEIGHT_M ** 2,
                                   0.0))

# ---------------------------------------------------------------------------
# DEPTH NOISE - the thing that actually bounds this channel
# ---------------------------------------------------------------------------
# sigma_Z = Z^2 * delta / (f * B), and Intel spec the D455 at "RMS error under
# 2% at 4 m". Both statements are the same statement:
#
#     f (848 wide, 87 deg HFOV) = (848/2) / tan(87/2 deg) = 446.8 px
#     B (D455 stereo baseline)  = 0.095 m
#     sigma_Z(4 m) = 0.02 * 4.0 = 0.080 m
#     => delta = 0.080 * (446.8 * 0.095) / 4.0^2 = 0.212 px, a normal
#        subpixel figure, so the spec line and the stereo formula agree
#     => coefficient = 0.02 * 4.0 / 4.0^2 = 0.005 per metre
#
#     Z = 1.0 m ->  5 mm      Z = 2.0 m -> 20 mm      Z = 3.0 m -> 45 mm
#     Z = 1.5 m -> 11 mm      Z = 2.5 m -> 31 mm      Z = 4.0 m -> 80 mm
#
# ERRED: this is a SPEC figure on a clean target. Real scenes are worse, so
# `RAND_CAM_SIGMA_SCALE` below only ever scales it UP.
DEPTH_SPEC_RMS_FRAC = 0.02          # Intel: RMS error under 2% ...
DEPTH_SPEC_RANGE_M = 4.0            # ... at 4 m
DEPTH_SIGMA_COEF_PER_M = DEPTH_SPEC_RMS_FRAC / DEPTH_SPEC_RANGE_M   # 0.005

# A range error runs ALONG THE BEAM, and the beam meets the floor at a grazing
# angle, so only part of it lands on the height. For a point at ground range t
# and height z the beam's depression has sin(alpha) = (h - z) / R, so
#
#     sigma_height = sigma_Z * |h - z| / R = COEF * R * |h - z|
#
# For the FLOOR (z = 0) at 3 m that is 0.005 * 3.027 * 0.4064 = 6.2 mm, not
# the 45 mm the raw range figure suggests. This grazing attenuation is why the
# camera can separate a 33 mm object from the floor further out than a naive
# reading of sigma_Z implies, and it is also why the floor-reference terms
# below - which do NOT attenuate - dominate the gate past about a metre.


def sigma_range_m(rng_m: torch.Tensor, scale=1.0) -> torch.Tensor:
    """Stereo depth RMS at a slant range, metres. Quadratic in range."""
    return DEPTH_SIGMA_COEF_PER_M * scale * rng_m * rng_m


def sigma_height_m(ground_t_m, z_m, lens_h_m=LENS_HEIGHT_M, scale=1.0):
    """How much of `sigma_range_m` lands on the HEIGHT, after the grazing
    projection |h - z| / R. Broadcasts; `scale` may be a per-env tensor."""
    dz = lens_h_m - z_m
    rng = torch.sqrt(ground_t_m * ground_t_m + dz * dz)
    return DEPTH_SIGMA_COEF_PER_M * scale * rng * torch.abs(dz)


# ---------------------------------------------------------------------------
# THE FLOOR REFERENCE - two estimators, kept apart on purpose
# ---------------------------------------------------------------------------
# THE LIDAR'S, recorded here ONLY so nobody unifies the two. This is the
# per-patch MINIMUM estimator of `floor_plane.FloorPlane`, whose bias grows
# with cloud density: +42.9 mm mean at the typical 20 000 points (CLAUDE.md
# 22.10 defect 1, table in the module docstring). Nothing in this file uses it
# to compute anything; `verify_fixlists` 30 and test group 9 assert only that
# it is a DIFFERENT and much larger number than the camera's.
LIDAR_MIN_FLOOR_BIAS_M = 0.0429     # measured, 20 000 points, sigma 23 mm

# THE CAMERA'S. A local MEDIAN over thousands of pixels is unbiased to within
# 1.253 * sigma / sqrt(N) = 0.08 mm at sigma 3 mm and N 2000, so the estimator
# contributes nothing and the whole error is the plane FIT residual.
# `tank_camera_mount.json` records `residual_m` 0.0035 from
# `measure_camera_tilt.py`'s RANSAC floor fit over 10 frames. Rounded UP to
# 5 mm.
#
# ERRED: rounded up, and the per-episode draw fills the whole +/- band rather
# than clustering near zero, so the sim's floor reference is at least as bad
# as the one measured on the bench.
CAM_FLOOR_BIAS_MAX_M = 0.005

# Residual TILT of the camera's floor reference after calibration, which is an
# error linear in range and therefore the term that dominates at distance.
# Bounded rather than measured: the LiDAR's firm-mount residual measured
# 0.03-0.19 deg (CLAUDE.md 19.5b) and 22.10 defect 2 puts the honest bound for
# a low channel at 0.5 deg, above which the floor genuinely climbs out of any
# fixed gate. `tank_camera_mount.json` also records an UNCORRECTED roll of
# -3.76 deg, 7.5x this bound, and the mount file's own note says to rotate the
# camera until that reads near zero.
#
# THE GATE BELOW BUDGETS FOR EXACTLY THIS BOUND. If the real mount drifts past
# it the channel starts painting the floor, and that is CLAUDE.md section 22
# happening again. The robot-side twin must measure the residual every scan
# (`dump_near_field.py` already prints it) and REFUSE to fill the channel when
# it exceeds this, rather than trusting a calibration file.
CAM_FLOOR_TILT_MAX_DEG = 0.5
CAM_FLOOR_TILT_MAX_SLOPE = math.tan(math.radians(CAM_FLOOR_TILT_MAX_DEG))

# How many sigma of headroom the gate carries above the three error budgets.
#
# Chosen from a MEASURED false-fire rate, not from taste. Per SAMPLE a
# k-sigma gate fires with probability 1 - Phi(k): k = 3 gives 1.35e-3 and
# k = 4 gives 3.17e-5.
#
# MEASURED, `sim/tests/test_camera_sim.py` group 4, empty flat floor:
#
#   8 tilts x 12 randomised cameras, 20 folds each   0 fires in 4 040 320
#                                                    observed cell-frames
#   the same, with the floor reference pinned at
#   BOTH its bounds (0.5 deg of tilt AND +5 mm of
#   offset), which is where the gate reduces to
#   exactly k sigma                                  7.4e-5 per cell-frame
#   confirmed cells, in every one of those runs      0
#
# The typical rate is zero rather than 3.17e-5 because `floor_gate_m` budgets
# for the WORST floor tilt and the WORST offset while an episode draws both
# uniformly inside their bounds, so the effective threshold is 4.0 to 5.2
# sigma with a median of 4.25. The grid's own rule then does the rest:
# `OCCUPIED_AT` 3.0 with `HIT_INCREMENT` 1.0 needs FOUR consecutive folds on
# the SAME cell, so even at the worst-case 7.4e-5 the channel-level rate is
# about 3e-17.
#
# ERRED: 4, not 3. One sigma of extra headroom costs about 0.3 m of detection
# range on the smallest class and buys two orders of magnitude of false-fire
# margin, and a channel that paints the floor is the failure this whole module
# is written against.
CAM_GATE_SIGMA_K = 4.0


def floor_gate_m(ground_t_m, lens_h_m=LENS_HEIGHT_M, sigma_scale=1.0,
                 k=None):
    """Minimum measured height, above the floor reference, that this module is
    willing to call an obstacle at ground range `t`.

    The sum of the three budgets, each of which is a bound the calibration
    actually guarantees rather than a fitted constant:

        k * sigma_height(t, z = 0)     stereo disparity noise, grazing-projected
        CAM_FLOOR_TILT_MAX_SLOPE * t   residual tilt of the floor reference
        CAM_FLOOR_BIAS_MAX_M           residual offset of the floor reference

    Tabulated at the shipped constants (h 0.4064, k 4, tilt 0.5 deg,
    bias 5 mm), and this table IS the capability of the channel:

        t (m)    0.35   0.50   1.00   1.50   2.00   2.50   3.00
        gate mm  12.4   14.6   22.5   30.7   39.0   47.4   55.8

    so, against the classes `world_gen` generates:

        33 mm (the trap window floor)   detectable inside about 1.66 m
        50 mm                           detectable inside about 2.65 m
        70 mm (the LiDAR band floor)    detectable over the whole 3.0 m
        200 mm                          detectable over the whole 3.0 m

    THIS DIFFERS FROM THE NAIVE ESTIMATE, in both directions, and the two
    reasons are worth keeping. Reading sigma_Z off the range alone would put
    the 33 mm class at about 1.5 m and the 70 mm class at about 2.2 m; the
    grazing projection |h - z| / R makes the height error 7x smaller than the
    range error at 3 m and pushes both out, while the floor-reference tilt and
    offset terms - which do not attenuate at all - pull the small classes back
    in. Neither term alone gives the right answer.
    """
    # Read at CALL time, not bound as a default argument. A default is
    # evaluated once at definition, so `camera_sim.CAM_GATE_SIGMA_K = 12`
    # would have changed the documented constant and nothing else - a
    # silently inert knob, which is the shape of half the faults in
    # CLAUDE.md.
    k = CAM_GATE_SIGMA_K if k is None else k
    return (k * sigma_height_m(ground_t_m,
                               torch.zeros_like(torch.as_tensor(ground_t_m)),
                               lens_h_m, sigma_scale)
            + CAM_FLOOR_TILT_MAX_SLOPE * ground_t_m
            + CAM_FLOOR_BIAS_MAX_M)


# ---------------------------------------------------------------------------
# RANGE AND SAMPLING
# ---------------------------------------------------------------------------
# The camera channel's OWN reporting horizon and normalising divisor. IT IS
# NOT `S.LOW_RAY_MAX_M`, and the module docstring says why at length: that
# 1.5 m is LiDAR ring spacing, this is stereo disparity noise, and the two
# happen to land near each other by unrelated physics.
#
# DERIVED. The tallest member of this channel's class is `band_lo` at the top
# of its randomised range, 0.25 m. Calling that an obstacle at 3 sigma of the
# gate's own noise term needs
#
#     3 * COEF * hypot(t, h) * h  <=  0.25   ->  t <= 4.1 m
#
# and the whole class is separable out to there. 3.0 m is taken instead
# because it is `S.RAY_MAX_M`, so the fan channel and the camera channel share
# one scale and are directly comparable to each other and to everything the
# policy already reads. At 3.0 m the tallest low object still clears the gate
# by 4.5x.
#
# ERRED SHORT: 3.0 against a derived 4.1. REALSENSE_PLAN 13.2 puts the D455's
# good range at "0.5 to 4 m" and the shorter number is the one taken.
CAM_RAY_MAX_M = S.RAY_MAX_M

# Half-cell march steps, the same rule and the same step as
# `sim_grid.rays()`, so a camera mark and a LiDAR mark land on the same
# lattice by construction.
CAM_MARCH_STEP_M = 0.5 * RESOLUTION

# Bearings sampled across the horizontal FOV.
#
# DERIVED, the same way `sim_grid.N_SENSOR_RAYS` is: adjacent bearings must
# not leave an unmarked cell between them at maximum range, so the spacing
# must be under RESOLUTION / CAM_RAY_MAX = 0.05 / 3.0 = 0.0167 rad = 0.955
# deg. Over the 87 deg HFOV that needs at least 91 bearings. 128 gives 0.68
# deg and a 0.036 m gap at 3 m, comfortably inside one 0.05 m cell; 96 would
# give 0.0475 m, which is inside a cell only just and leaves nothing for the
# per-env FOV randomisation.
CAM_BEARINGS = 128

# ---------------------------------------------------------------------------
# CADENCE AND LATENCY
# ---------------------------------------------------------------------------
# How often the camera folds evidence into the grid. The deployed
# `CameraColourWorker` fuses at about 5 Hz (CLAUDE.md 27.6h: "a 114k-voxel
# room coloured at 5 Hz") against a 30 fps camera, and the D455 itself runs
# 30 fps. ERRED SLOW: the fusion rate is taken, not the frame rate, so the
# sim's camera delivers evidence no faster than the machine measured on the
# bench.
#
# Consequence, and it is not small: `OCCUPIED_AT` 3.0 needs four consecutive
# folds, so a camera-only obstacle takes 4 / 5 = 0.8 s to confirm, against the
# LiDAR's 4 / 12.5 = 0.32 s. That is a real, honest appearance lag and the
# policy has to be trained against it.
CAM_FOLD_HZ = 5.0
CAM_FOLD_DECIM = int(round(S.CONTROL_HZ / CAM_FOLD_HZ))     # 10 body steps

# Transport delay from shutter to grid, in BODY steps at 50 Hz, drawn per
# episode exactly the way `S.POSE_LAG_STEPS_RANGE` is (CLAUDE.md 17.2: a
# sensor the sim delivers instantly and the robot delivers late is section 22
# again).
#
# NOT MEASURED. Nobody has timed capture-to-grid on this camera. What is known
# bounds it from below: 33 ms of frame period, about 11 ms of transit on the
# network path and 0 on the direct-attach path (CLAUDE.md 27.6e), plus decode
# and a fold that only runs at 5 Hz, so up to 200 ms of queueing on its own.
#
# ERRED LATE: the range is 4 to 20 body steps, 80 to 400 ms, whose upper bound
# is borrowed from the MEASURED pose lag (`S.POSE_LAG_STEPS_RANGE`, 40 to
# 400 ms) rather than derived for this sensor. A bench measurement should
# replace it; until then the sim's camera is at least as late as the robot's
# pose, which is the pessimistic side.
CAM_LAG_STEPS_RANGE = (4, 20)
CAM_LAG_STEPS_NOMINAL = 10                       # 200 ms
CAM_LAG_DEPTH = CAM_LAG_STEPS_RANGE[1] + 1

# ---------------------------------------------------------------------------
# PER-EPISODE DOMAIN RANDOMISATION, in the style of tank_spec_sim's RAND_*
# ---------------------------------------------------------------------------
# CLAUDE.md 16.3: a randomisation that EXCLUDES reality trains against a
# machine that does not exist, so every range below CONTAINS its spec value.
# Where a range is one-sided it is one-sided toward the BLIND end, and each
# says which.
#
# ERRED NARROW: the FOV is never wider than spec, so the sim camera never sees
# a field the robot does not have.
RAND_CAM_HFOV_DEG = (0.90 * HFOV_DEG, HFOV_DEG)        # 78.3 to 87.0
RAND_CAM_VFOV_DEG = (0.90 * VFOV_DEG, VFOV_DEG)        # 52.7 to 58.5
# ERRED FAR: the minimum range is never nearer than the MEASURED 0.35 m.
# `measure_near_field` HAS now been run and came back BETTER than the 0.52
# spec, so this range moved DOWN rather than out, and the 1.25x top lands at
# 0.4375 - which still spans the 0.430 m at which the real frame was last at
# full coverage. The floor is the measurement, per CLAUDE.md 16.3: a
# randomisation that excludes reality trains against a machine that does not
# exist, and the OLD band (0.52, 0.65) excluded the truth entirely.
RAND_CAM_MIN_RANGE_M = (CAM_MIN_RANGE_M, 1.25 * CAM_MIN_RANGE_M)   # 0.35-0.44
# ERRED NOISY: never quieter than the spec figure. Scales BOTH the injected
# noise and the gate together, because on the robot the depth noise model is a
# per-device calibration and an extractor built for that device uses that
# device's sigma. A scale that moved the noise without the gate would be
# modelling a broken extractor rather than a worse camera.
RAND_CAM_SIGMA_SCALE = (1.0, 2.0)
# Residual floor-reference tilt, magnitude and direction. Bounded by
# CAM_FLOOR_TILT_MAX_DEG, which is the same constant the gate budgets for, so
# the pair cannot drift apart.
RAND_CAM_FLOOR_TILT_DEG = (0.0, CAM_FLOOR_TILT_MAX_DEG)
# Residual floor-reference offset, symmetric about zero because a MEDIAN
# estimator is unbiased. This is the line that must never be replaced by the
# LiDAR's lower-envelope bias; see LIDAR_MIN_FLOOR_BIAS_M.
RAND_CAM_FLOOR_BIAS_M = (-CAM_FLOOR_BIAS_MAX_M, CAM_FLOOR_BIAS_MAX_M)
# Mount tilt-zero error left over after calibration. `measure_camera_tilt.py`
# reports sd 0.03 deg over 10 frames on the FIT; the transform it feeds is
# uncalibrated (`tank_camera_mount.json` has `calibrated: false`), so a degree
# either way is the honest bound until REALSENSE_PLAN 2.1's board solve.
# THE LENS HEIGHT, RANDOMISED SO THE CAMERA CAN BE RAISED WITHOUT A RETRAIN.
#
# `LENS_HEIGHT_M` (0.4064) stays exactly what it is: the REAL mount, mirrored
# from colour_fusion.CameraMount.base_z_m, pinned bit-equal to the robot's by
# verify_fixlists 30SC.1/30SC.2/30C.2 and by tests/test_camera_parity. This is
# an ADDITION to it, not a replacement - the per-env draw the fleet trains
# across, with the nominal still equal to the real robot.
#
# WHY IT EXISTS. REALSENSE_PLAN 18.3 wants the lens at about 0.52 m. It gave
# THREE reasons and ONE OF THEM HAS SINCE EVAPORATED, which is worth recording
# rather than quietly dropping: it argued that at 0.52 the floor blind disc
# vanishes, because the disc is sqrt(min_range^2 - h^2) and that is zero once
# h >= min_range. But `measure_near_field.py` then measured the D455's real
# minimum at 0.35 m against the 0.52 m SPEC it had been argued from, and 0.35
# is below every height in this band - so the disc is already identically zero
# at the height the robot has today, and raising the lens buys nothing there.
#
# The two that stand are the ones this band is now justified by:
#   - the tank's own LiDAR mast stops shadowing the near floor. Measured
#     through body_horizon_range_m: the floor clears the body at 1.94 m from a
#     0.3564 m lens and 0.51 m from a 0.5700 m one, and for a robot whose job
#     is getting out of tight spaces that is the whole ball game.
#   - the crossable-obstacle class, which the deck occludes at short range.
#
# A policy trained at ONE height learns that height into every angle it reads,
# so raising the camera afterwards costs a whole training run. Trained across
# a RANGE it does not: the hardware can move anywhere inside the band and the
# policy still holds. That is the same argument the rest of this block makes
# for the field of view and the minimum range, applied to the one dimension
# the operator actually intends to change.
#
# THE BAND. 0.3564 is today's height minus 0.05, so a mount that sags or is
# shimmed down is still inside it; 0.5700 is above REALSENSE_PLAN's 0.52
# target with room to spare. It CONTAINS 0.4064 (today) and 0.52 (the target),
# which is the property that matters - verify_fixlists 30SC.12 checks exactly
# that for every range in this block, because a randomisation that excludes
# reality trains against a machine that does not exist (CLAUDE.md 17.1).
RAND_CAM_HEIGHT_M = (0.3564, 0.5700)

RAND_CAM_TILT_BIAS_DEG = (-1.0, 1.0)

# ---------------------------------------------------------------------------
# THE LOOKING POTENTIAL - exposed here, NOT used here
# ---------------------------------------------------------------------------
# When the policy aims the gimbal, nothing in the current reward set pays for
# LOOKING, so two of four action outputs would be exploration noise with only
# a long indirect credit path (camera -> low channel -> better avoidance ->
# fewer collisions -> more progress). The intended answer is potential-based
# shaping, Phi = -(cells the camera has not yet observed within
# CAM_POTENTIAL_RADIUS_M of the robot), rewarded as the DIFFERENCE in Phi
# across a step.
#
# WHY THAT SHAPE AND NOT ANOTHER. Ng, Harada and Russell (1999) proves
# potential-based shaping leaves the optimal policy unchanged for ANY
# potential, and that guarantee is worth a great deal in this repo
# specifically. CLAUDE.md 16.13 records a reward change that broke the policy
# outright - the free-reverse window, arrivals fell from 145 of 200 iterations
# to 16 - and the same section records an asymmetric progress term rejected as
# a farming exploit, +10/m out and -5/m back netting +5 per closed cycle
# forever. A potential-based term cannot be farmed: the reward around any
# closed loop in state space telescopes to zero. It follows house style rather
# than introducing an idea, too - `progress` is already
# W_PROGRESS * (prev_dist - dist) on the geodesic, which IS potential-based
# shaping with Phi = -distance.
#
# THE MASK MUST BE THE CAMERA'S OWN. `SimOccupancyGrid.cam_observed` moves
# only on a camera fold; the shared `observed` mask moves on every LiDAR scan,
# so using it would let plain driving raise the potential and dilute the exact
# signal that is supposed to teach aiming.
#
# RADIUS: the camera's own max useful range. It cannot observe past that, so a
# potential counting cells beyond it adds a constant offset and no gradient.
CAM_POTENTIAL_RADIUS_M = CAM_RAY_MAX_M
# Lattice stride for the count. 2 samples every second cell on each axis, a
# 0.10 m lattice and a quarter of the work. Phi is then a quarter-resolution
# count of the same set, which is all a potential needs (a function of state),
# and 0.10 m is still finer than anything this camera resolves at 3 m, where
# sigma_Z is 45 mm and the gate is 56 mm.
CAM_POTENTIAL_STRIDE = 2


# ---------------------------------------------------------------------------
# THE TANK'S OWN BODY, AS A NEAR OCCLUDER  (closed 2026-09-06)
# ---------------------------------------------------------------------------
# THE GAP THIS CLOSES, and it was found by a test rather than by reading.
# `tests/test_camera_parity.py` section 7a recorded, and refused to hide
# behind a wider tolerance:
#
#     "The robot's floor is masked to about 0.77 m by the tank's OWN LIDAR
#      MAST (self_mask's own table). Proven with the mask on/off control: a
#      33 mm object at 0.75 m reads 3.00 m with the mask on and 0.60 m with
#      it off. The sim models no body in its camera at all and sees in to the
#      0.324 m blind disc, so THE SIM SHOWS MORE NEAR FLOOR THAN THE ROBOT
#      HAS - the direction camera_sim's own rule forbids."
#
# That is this module's one rule broken in this module's own file, and it is
# CLAUDE.md section 22 in miniature: a channel that is richer in training than
# on the robot. The measured self-mask table is the size of it - 8.42% of the
# frame is tank at 0 deg of tilt, 22.04% at 15, 35.58% at 30 and 51.48% at 45.
#
# -- WHY IT NEEDS NO NEW OCCLUSION PATH ------------------------------------
#
# `horizon_visible` already decides visibility by an ELEVATION HORIZON: it
# keeps a running maximum of e = atan2(z - h, t) along the bearing and a cell
# is visible only if its own elevation clears everything nearer. The tank's
# body is simply the NEAREST thing on every bearing, so it does not need a
# path of its own - IT SEEDS THE INITIAL HORIZON. Everything the body hides is
# then hidden by machinery that is already exact and already oracled against a
# brute-force sight-line walk. No second code route to keep in sync, which is
# the failure mode CLAUDE.md 11.3 and 19.4 keep finding.
#
# -- THE GEOMETRY, AND WHY IT IS A FUNCTION OF BEARING ALONE ---------------
#
# The body is bolted to the CHASSIS and the lens sits on the pan axis (the
# lever arm is zero in `CameraMount` by decision), so what the body hides is a
# function of the CHASSIS-FRAME bearing and of nothing else - not the pose,
# not the yaw, not the tilt, and not the pan except through which bearings get
# sampled. `_body_geometry` therefore takes (pan, tilt) and caches, and
# REFUSES rather than guessing if a lever arm is ever added, because then the
# lens would move with the joints and `fold`'s own lens placement (which reads
# the LENS_BASE_* constants) would be wrong too.
#
# ROLL IS IRRELEVANT HERE, and that is worth stating because `self_mask`
# unions over three roll samples and this does not. A roll is a rotation about
# the OPTICAL axis: it changes which PIXELS the body lands in, which is what a
# pixel mask is for, and it cannot change which WORLD DIRECTIONS a body bolted
# to the chassis blocks. The lens does not move under it either. So roll-zero
# is exact here, not a shortcut.
#
# -- ERRED: OCCLUDE MORE ---------------------------------------------------
#
# Three places, all in the same direction, because over-occluding makes the
# sim HARDER than the robot and under-occluding is the fault being fixed.
#
#  1. THE DILATED BOXES, `SelfBody.lo/.hi` at the shipped `MASK_DILATE_M`
#     0.010 m, not the bare ones. That is what `self_mask.self_body()`
#     actually returns, it is the mount-tape uncertainty, and it moves the
#     grazing ray over the LiDAR nose from 25.20 to 22.07 degrees of
#     depression - i.e. it masks the floor to 0.906 m ahead of the rotation
#     centre rather than 0.768 m. self_mask's own table lists both rows.
#  2. THE SEED IS THE MAXIMUM OVER THE WHOLE BODY INTERVAL on that bearing,
#     including body points FURTHER OUT than the sample being tested. An
#     exclusive horizon would use only what is strictly nearer. The
#     difference only bites for samples INSIDE the body's own footprint,
#     every one of which is inside the 0.324 m floor blind disc anyway, and
#     the direction of the error is toward hiding.
#  3. THE TOP FACE ONLY. Each box contributes (z_top - h) / t_far, the
#     shallowest ray it can graze. A real body is not a box and any lump on
#     it raises that edge; a box that is narrower than the real assembly
#     under-masks, and `self_mask`'s header records that under-masking is
#     caught twice on the robot while over-masking is caught by nothing.
#     Here the asymmetry runs the OTHER way - the sim has no depth test to
#     catch an under-mask - which is the third reason to take the dilated
#     boxes.
#
# Set `CameraSensor(..., self_occlusion=False)` for the on/off control that
# makes the closure measurable. It is not a tuning knob and nothing in the
# training path should turn it off.
SELF_OCCLUSION_DEFAULT = True

_BODY_CACHE: dict = {}


def _body_geometry(pan_deg=0.0, tilt_deg=0.0, device=None, dtype=torch.float32):
    """(lo, hi, lens) for the tank's body, in the CHASSIS frame, cached.

    `lo` and `hi` are (K, 3) DILATED box corners straight off
    `self_mask.SelfBody`, and `lens` is (3,) - `SelfBody.t_ch`, which is
    `colour_fusion.camera_to_odom` evaluated at the identity pose, so the
    pan-then-tilt chain has one definition and this is not a second copy of
    it.

    Cached on (pan, tilt, device, dtype) rounded to a thousandth of a degree,
    the same key `self_mask.self_body` uses. With a zero lever arm the answer
    does not depend on the angles at all, so a bolted camera and a sweeping
    gimbal both hold exactly one entry.
    """
    key = (round(float(pan_deg), 3), round(float(tilt_deg), 3),
           str(device), str(dtype))
    got = _BODY_CACHE.get(key)
    if got is not None:
        return got
    body = _SM.self_body(_MOUNT, float(pan_deg), float(tilt_deg))
    lens = body.t_ch
    # The fold places the lens from LENS_BASE_X_M / LENS_BASE_Y_M /
    # LENS_HEIGHT_M, which are the mount's base and carry no lever arm. If a
    # lever arm is ever added, the lens SWINGS with the joints and those three
    # constants stop being the lens - so the occluder and the march would
    # disagree about where the camera is. Refuse by name rather than produce a
    # confidently misplaced horizon.
    want = (LENS_BASE_X_M, LENS_BASE_Y_M, LENS_HEIGHT_M)
    if max(abs(float(lens[i]) - want[i]) for i in range(3)) > 1e-9:
        raise ValueError(
            "self_mask puts the lens at "
            f"{tuple(round(float(v), 5) for v in lens)} while camera_sim "
            f"marches from {want}. That means CameraMount has grown a lever "
            "arm, so the lens now swings with pan and tilt and BOTH the body "
            "horizon and fold()'s own lens placement have to follow it.")
    out = (torch.as_tensor(body.lo, dtype=dtype, device=device),
           torch.as_tensor(body.hi, dtype=dtype, device=device),
           torch.as_tensor(lens, dtype=dtype, device=device))
    if len(_BODY_CACHE) >= 64:
        _BODY_CACHE.clear()
    _BODY_CACHE[key] = out
    return out


def body_horizon_slope(bearing_rad, pan_deg=0.0, tilt_deg=0.0,
                       device=None, dtype=torch.float32,
                       lens_h_m=None) -> torch.Tensor:
    """Max elevation SLOPE (dz/dt) the tank's own body subtends from the lens.

    `bearing_rad` is measured in the CHASSIS frame - the tank's nose is 0 and
    +Y (left) is +pi/2 - and broadcasts to any shape. The return has the same
    shape and is `-inf` on a bearing the body does not reach, which is the
    identity for the cummax and so leaves `horizon_visible` byte-identical to
    the unoccluded model there.

    Every value is NEGATIVE: the body's top is 0.0916 to 0.1474 m BELOW the
    lens, so it is a depression, and a larger (less negative) slope is a
    SHALLOWER graze and therefore a WORSE occlusion.

    THE MAXIMUM IS ALWAYS AT THE FAR EDGE, which is why this is exact rather
    than a sampling. Along one bearing a box occupies a t-interval; the
    highest body point at any t in it is the box top z1, and (z1 - h) / t with
    (z1 - h) < 0 is strictly increasing in t. So the shallowest graze the box
    can offer is (z1 - h) / t_far, one slab test per box, no march.
    """
    lo, hi, lens = _body_geometry(pan_deg, tilt_deg, device, dtype)
    b = torch.as_tensor(bearing_rad, dtype=dtype,
                        device=lo.device if device is None else device)
    d = torch.stack([torch.cos(b), torch.sin(b)], dim=-1).unsqueeze(-2)
    # A component of exactly zero would give 0 * inf = nan on the slab whose
    # face the lens lies in. A signed-free tiny sends that slab's entries to
    # plus and minus huge instead and reaches the same answer with no nan and
    # no warning - the identical reasoning, and the identical constant, as
    # `self_mask._slab`.
    d = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    t0 = (lo[:, :2] - lens[:2]) / d                   # (..., K, 2)
    t1 = (hi[:, :2] - lens[:2]) / d
    t_near = torch.minimum(t0, t1).amax(-1).clamp_min(0.0)      # (..., K)
    t_far = torch.maximum(t0, t1).amin(-1)
    # A box behind the lens has t_far <= 0; an unmet box has t_far < t_near.
    live = (t_far >= t_near) & (t_far > 0.0)
    # THE HEIGHT IS THE ONLY THING A PER-ENV LENS CHANGES HERE, and that is
    # exact rather than convenient: `t0`/`t1` and therefore `t_far` are built
    # from `lens[:2]` alone, so moving the lens UP or DOWN cannot change which
    # boxes a bearing meets or how far away their far edges are. Only the
    # numerator moves. So a fleet at many heights still shares ONE cached
    # geometry and there is no re-caching per environment.
    #
    # `hi[:, 2]` are absolute floor-referenced box tops, so `hi[:,2] - h` is
    # right for any h. Broadcasting: hi[:,2] is (K,), t_far is (..., K), so a
    # per-env height arrives as (E, 1, 1) and gives (E, 1, K) / (E, A, K).
    #
    # IT MUST BE THE SAME HEIGHT THE MARCH USES. If the body horizon believed
    # the lens were at 0.4064 while `horizon_visible` marched from 0.52, the
    # occluder and the ray would disagree about where the camera is - which is
    # exactly the divergence `_body_geometry`'s lever-arm guard refuses. It is
    # also the whole point of raising the camera: the mast shadow measured
    # 0.768 m at 0.4064 and 0.426 m at 0.52, so a sim that randomised the
    # height but kept the shadow fixed would model the one thing the raise is
    # meant to fix as unchanged.
    h = lens[2] if lens_h_m is None else lens_h_m
    slope = (hi[:, 2] - h) / t_far.clamp_min(1e-9)
    neg_inf = torch.full_like(slope, -float("inf"))
    return torch.where(live, slope, neg_inf).amax(-1)


def body_horizon_range_m(bearing_rad, z_m=0.0, pan_deg=0.0, tilt_deg=0.0,
                         device=None, dtype=torch.float32,
                         lens_h_m=None) -> torch.Tensor:
    """Ground range FROM THE LENS at which a surface at height `z_m` clears
    the body, per chassis-frame bearing. `inf` where the body never reaches.

    The inverse of `body_horizon_slope`: a point at (t, z) is visible when
    (z - h) / t > seed, and with both sides negative that is
    t > (h - z) / (-seed).

    THE ORIGIN MATTERS AND HAS BURNED THIS PROJECT BEFORE (CLAUDE.md 19.6).
    This is from the LENS, which sits `-LENS_BASE_X_M` = 0.096 m BEHIND the
    rotation centre, so `self_mask`'s published "0.77 m ahead" of the rotation
    centre is 0.864 m here. Add `LENS_BASE_X_M` to convert.
    """
    s = body_horizon_slope(bearing_rad, pan_deg, tilt_deg, device, dtype,
                           lens_h_m)
    # READ AT CALL TIME, not bound as a default argument. This module says so
    # itself in floor_gate_m's note: a height captured at import is a silently
    # inert knob the moment the caller has a per-env one.
    h = LENS_HEIGHT_M if lens_h_m is None else lens_h_m
    drop = (h if torch.is_tensor(h) else float(h)) - (
        z_m if torch.is_tensor(z_m) else float(z_m))
    inf = torch.full_like(s, float("inf"))
    return torch.where(s < 0.0, drop / torch.where(s < 0.0, -s,
                                                   torch.ones_like(s)), inf)


# ---------------------------------------------------------------------------
# the visibility core - pure, batched, and the thing group 1 oracles
# ---------------------------------------------------------------------------

def horizon_visible(heights: torch.Tensor,
                    t: torch.Tensor,
                    tilt_rad,
                    vfov_half_rad,
                    lens_h_m=LENS_HEIGHT_M,
                    min_range_m=CAM_MIN_RANGE_M,
                    max_range_m=CAM_RAY_MAX_M,
                    seed_slope=None) -> torch.Tensor:
    """Which samples along a bearing the camera can see. THE CORE CLAIM.

    `heights` is (..., S) cell-top heights at ground ranges `t`, which is (S,)
    and strictly increasing from the point directly below the lens. `tilt_rad`
    is DOWN-positive and `vfov_half_rad` is half the vertical field; both
    broadcast against `heights[..., :1]`, so per-env values are free.

    Returns a bool tensor shaped like `heights`.

    THE FOUR CONDITIONS, and the second is the whole trick:

        e = atan2(z - h, t)                        elevation of the cell top
        e > cummax of e over everything NEARER     it clears the horizon
        -tilt - phi <= e <= -tilt + phi            inside the vertical field
        hypot(t, z - h) >= min_range               past the minimum depth

    The horizon accumulates from every nearer sample whatever its own field
    membership, so a wall taller than the frame still occludes what is behind
    it. Verified exactly - not approximately - against a sight-line walk over
    400 random height fields; see test group 1.

    `seed_slope` is the INITIAL horizon, in the same tangent units as
    everything else here, and it is how the tank's own body enters the model:
    the body is the nearest thing on every bearing, so it starts the running
    maximum instead of `-inf` starting it. See `body_horizon_slope`. It
    broadcasts against `heights[..., :1]`, so a per-env-per-bearing value is
    free, and `None` reproduces the unoccluded model BIT FOR BIT - the branch
    below keeps the original two lines rather than passing `-inf` through the
    new path, so the oracle in test group 1 still measures what it measured.
    """
    # WORKED IN THE TANGENT DOMAIN, NOT IN ANGLES, and it is the identical
    # test rather than an approximation of it. `t` is strictly positive, so
    # e = atan2(z - h, t) always lies in (-pi/2, +pi/2) where tan is strictly
    # increasing; every one of the four conditions is a comparison of e
    # against something, so applying tan to both sides changes nothing. It
    # removes an atan2 over the whole march tensor, which measured 5.4 ms per
    # 7.9 M samples against 0.5 ms for the division, and the oracle in test
    # group 1 still compares against a reference written in angles.
    #
    # The one thing the tangent form needs that the angle form does not: both
    # field-of-view edges must stay inside (-90, +90) deg. tilt + vfov_half
    # reaches 50 + 29.25 = 79.25 deg at the steepest tilt this camera is
    # pointed at, so the assert below is a guard rail rather than a
    # constraint, and it fails loudly instead of silently flipping a sign.
    dz = heights - lens_h_m
    slope = dz / t

    def _lead(v):
        p = torch.as_tensor(v, dtype=slope.dtype, device=slope.device)
        if p.dim() == 0:
            return p
        # A per-env scalar arrives as (B,) and has to line up with the LEADING
        # axis of `heights`, whether that is (B, S) or (B, A, S). Broadcasting
        # from the right instead would silently pair envs with bearings.
        return p.reshape((-1,) + (1,) * (heights.dim() - 1))

    tilt, phi = _lead(tilt_rad), _lead(vfov_half_rad)
    if bool((torch.abs(tilt) + phi >= 0.5 * math.pi - 1e-6).any()):
        raise ValueError("tilt + vfov_half must stay under 90 deg; the "
                         "tangent form of the FOV test is undefined at the "
                         "pole and would silently invert")
    in_fov = (slope >= -torch.tan(tilt + phi)) & (slope <= torch.tan(phi - tilt))

    # The minimum-range test, squared on both sides so the march never takes
    # a square root it does not need.
    mr = _lead(min_range_m)
    far_enough = (t * t + dz * dz) >= mr * mr

    # Exclusive prefix maximum: sample i is compared against every sample
    # strictly nearer than it. The first sample has no horizon, hence -inf.
    #
    # Flattened to 2-D for the scan. Measured on this machine, torch's cummax
    # runs 1.7x faster over (B*A, S) than over (B, A, S) for the identical
    # data - 10.5 ms against 17.6 ms per 7.9 M values - and the range axis is
    # contiguous either way, so it is the same scan.
    if seed_slope is None:
        cm = torch.cummax(slope.reshape(-1, slope.shape[-1]),
                          dim=-1).values.view_as(slope)
        horizon = torch.cat(
            [torch.full_like(slope[..., :1], -float("inf")), cm[..., :-1]],
            dim=-1)
    else:
        # The seeded form is the SAME scan with a different first element:
        # max(seed, cummax of everything nearer) IS the inclusive cummax of
        # [seed, slope_0 .. slope_{S-2}]. Building that vector and scanning it
        # once costs one cat and one cummax, which is exactly what the branch
        # above costs, so the body occluder is free inside this function.
        #
        # It must be a MAX and not just a first element: the floor a few
        # centimetres from the lens has a slope near -16, which would wipe the
        # body out of an ordinary exclusive prefix maximum by the second
        # sample and let the whole near floor back in.
        sd = torch.as_tensor(seed_slope, dtype=slope.dtype,
                             device=slope.device)
        if sd.dim() == 1 and slope.dim() > 1 and sd.numel() == slope.shape[0]:
            # A per-env (B,) seed lines up with the LEADING axis, the same
            # rule and for the same reason as `_lead` above: broadcasting from
            # the right would silently pair envs with bearings.
            sd = sd.reshape((-1,) + (1,) * (slope.dim() - 2))
        sd = sd.expand(slope.shape[:-1]).unsqueeze(-1)
        pre = torch.cat([sd, slope[..., :-1]], dim=-1)
        horizon = torch.cummax(pre.reshape(-1, pre.shape[-1]),
                               dim=-1).values.view_as(slope)

    return (slope > horizon) & in_fov & far_enough & (t <= max_range_m)


class CameraSensor:
    """One batched depth camera. Owns the per-episode draws and the lag ring.

    It never writes anything itself: `fold()` fills two scratch buffers the
    GRID owns and then calls `SimOccupancyGrid.mark_camera`, so the evidence
    rules stay in one place and this class stays out of the accumulation
    business entirely.

    WHAT IT DELIBERATELY DOES NOT TOUCH: `grid.grid` (the main band),
    `grid.observed` (the LiDAR's validity and the planner's vote gate) and
    `grid.plan_occ`. A camera observation is not a LiDAR observation, and
    marking one as the other would let the main fan's validity flag and the
    planner claim knowledge the LiDAR does not have. Pinned by test group 8.
    """

    def __init__(self,
                 num_envs: int,
                 device: torch.device | str = "cpu",
                 seed: int = 0,
                 n_bearings: int = CAM_BEARINGS,
                 max_range_m: float = CAM_RAY_MAX_M,
                 elem_budget: int = 6_000_000,
                 randomise: bool = True,
                 self_occlusion: bool = SELF_OCCLUSION_DEFAULT):
        self.n_envs = int(num_envs)
        self.device = torch.device(device)
        self.n_bearings = int(n_bearings)
        self.max_range_m = float(max_range_m)
        self._elem_budget = int(elem_budget)
        self.randomise = bool(randomise)
        # THE TANK'S OWN BODY OCCLUDES ITS OWN CAMERA. Off ONLY for the on/off
        # control that measures what it is worth; see the SELF OCCLUSION block
        # above. It is geometry, not a per-episode draw, so `set_nominal` does
        # not touch it.
        self.self_occlusion = bool(self_occlusion)

        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))

        step = CAM_MARCH_STEP_M
        n_steps = int(math.ceil(self.max_range_m / step))
        t = torch.arange(1, n_steps + 1, dtype=torch.float32,
                         device=self.device) * step
        self.t = t[t <= self.max_range_m]
        # Bearing offsets as a unit interval so a per-env HFOV is one multiply.
        self.u = torch.linspace(-0.5, 0.5, self.n_bearings,
                                dtype=torch.float32, device=self.device)

        z = lambda v: torch.full((self.n_envs,), float(v),   # noqa: E731
                                 dtype=torch.float32, device=self.device)
        self.hfov = z(math.radians(HFOV_DEG))
        self.vfov_half = z(0.5 * math.radians(VFOV_DEG))
        self.min_range = z(CAM_MIN_RANGE_M)
        self.sigma_scale = z(1.0)
        self.floor_gx = z(0.0)
        self.floor_gy = z(0.0)
        self.floor_bias = z(0.0)
        self.tilt_bias = z(0.0)
        # Per-env LENS HEIGHT. Nominal is the real mount; see RAND_CAM_HEIGHT_M.
        self.height = z(LENS_HEIGHT_M)
        self.lag_steps = torch.full((self.n_envs,), CAM_LAG_STEPS_NOMINAL,
                                    dtype=torch.long, device=self.device)

        # THE LAG RING. Poses are stored, not evidence: a (B, n, n) mask per
        # queued frame would be 105 MB each at 4096 envs on a 160 cell grid,
        # and the dominant effect of lateness on a mapping sensor is that the
        # marks land where the robot USED to be. Yaw is kept as sin/cos so the
        # ring cannot have a wrap bug, which is the same reason
        # `tank_task`'s pose ring does it (CLAUDE.md 17.2).
        #
        # WHAT THIS SIMPLIFICATION DOES NOT MODEL: the WORLD is sampled at
        # present time, so a dynamic obstacle appears where it is now rather
        # than where it was `lag` steps ago. That is optimistic by at most
        # lag * v_obstacle. It is left because `DYN_HEIGHT_M` is 0.50 m, far
        # above every `band_lo`, so a mover is never a member of this
        # channel's class and never reaches the observation through here.
        self._ring = torch.zeros((self.n_envs, CAM_LAG_DEPTH, 6),
                                 dtype=torch.float32, device=self.device)
        self._ring_head = 0
        self._primed = torch.zeros(self.n_envs, dtype=torch.bool,
                                   device=self.device)

        # -- THE NOISE POOL, and why it is a pool -------------------------
        # The depth noise is drawn per march sample, which is 63 M standard
        # normals per fold at 4096 envs. MEASURED on this machine,
        # `torch.randn` runs at 80 ms per 7.9 M values against 21 ms for
        # `torch.rand`: it is single-threaded Box-Muller, and drawing it per
        # fold cost 1546 ms of a 1546 ms fold at 4096 envs against 972 ms with
        # the pool - 37% of the whole function, more than the ray march it
        # decorates.
        #
        # So the normals are drawn ONCE, into a pool twice the size of one
        # env chunk, and each chunk takes a contiguous SLICE at a random
        # offset. A slice is a view, so the per-fold cost is zero.
        #
        # WHAT IS EXACT AND WHAT IS NOT, stated rather than glossed: the
        # marginal distribution of every sample is exactly N(0, 1), and within
        # one chunk every sample gets a distinct value. What is lost is exact
        # independence BETWEEN folds - two folds that happen to draw the same
        # offset reuse the same field. That matters only if it could let a
        # false fire persist across the four consecutive folds `OCCUPIED_AT`
        # needs, and the offset is uniform over `chunk` values, so three
        # consecutive collisions run at 1e-19. Test group 4 measures the
        # confirmed-cell count on an empty floor directly rather than trusting
        # this argument.
        chunk = max(1, self._elem_budget // (self.n_bearings * self.t.numel()))
        self._noise_span = chunk * self.n_bearings * self.t.numel()
        self._noise_pool = torch.empty(2 * self._noise_span,
                                       dtype=torch.float32,
                                       device=self.device).normal_(
                                           generator=self._gen)
        if self.randomise:
            self.randomise_idx(torch.arange(self.n_envs, device=self.device))

    # ------------------------------------------------------------- episode

    def _u(self, idx, lo, hi):
        r = torch.rand(idx.numel(), generator=self._gen, device=self.device)
        return lo + (hi - lo) * r

    def randomise_idx(self, idx: torch.Tensor) -> None:
        """Draw this episode's camera. Every range is in the RAND_* block."""
        if idx.numel() == 0:
            return
        self.hfov[idx] = torch.deg2rad(self._u(idx, *RAND_CAM_HFOV_DEG))
        self.vfov_half[idx] = 0.5 * torch.deg2rad(
            self._u(idx, *RAND_CAM_VFOV_DEG))
        self.min_range[idx] = self._u(idx, *RAND_CAM_MIN_RANGE_M)
        self.sigma_scale[idx] = self._u(idx, *RAND_CAM_SIGMA_SCALE)
        self.floor_bias[idx] = self._u(idx, *RAND_CAM_FLOOR_BIAS_M)
        self.tilt_bias[idx] = torch.deg2rad(
            self._u(idx, *RAND_CAM_TILT_BIAS_DEG))
        # The floor-reference tilt is a GRADIENT: a magnitude bounded by
        # CAM_FLOOR_TILT_MAX_DEG - the same constant floor_gate_m budgets for,
        # so the pair cannot drift - and a uniformly random direction.
        slope = torch.tan(torch.deg2rad(
            self._u(idx, *RAND_CAM_FLOOR_TILT_DEG)))
        phi = 2.0 * math.pi * torch.rand(idx.numel(), generator=self._gen,
                                         device=self.device)
        self.floor_gx[idx] = slope * torch.cos(phi)
        self.floor_gy[idx] = slope * torch.sin(phi)
        lo, hi = CAM_LAG_STEPS_RANGE
        self.lag_steps[idx] = torch.randint(
            lo, hi + 1, (idx.numel(),), generator=self._gen,
            device=self.device, dtype=torch.long)
        # DRAWN LAST, ON PURPOSE. `_u` and `randint` pull from `self._gen` in
        # call order, so inserting a draw anywhere above would shift every
        # value after it for a given seed and silently change every existing
        # seeded fixture. Appending cannot.
        self.height[idx] = self._u(idx, *RAND_CAM_HEIGHT_M)

    def set_nominal(self) -> None:
        """Pin every draw at its nominal, for tests and for the expert gate.

        The nominal is the SPEC camera with a perfectly level, unbiased floor
        reference, which is the one configuration this module never claims the
        robot has. It exists so a geometry test can assert geometry.
        """
        self.hfov[:] = math.radians(HFOV_DEG)
        self.vfov_half[:] = 0.5 * math.radians(VFOV_DEG)
        self.min_range[:] = CAM_MIN_RANGE_M
        self.sigma_scale[:] = 1.0
        self.floor_gx[:] = 0.0
        self.floor_gy[:] = 0.0
        self.floor_bias[:] = 0.0
        self.tilt_bias[:] = 0.0
        self.lag_steps[:] = CAM_LAG_STEPS_NOMINAL
        # Back to the REAL mount. tests/test_camera_parity calls set_nominal()
        # before comparing against camera_channel, which is a single physical
        # camera at one height, so parity depends on this line.
        self.height[:] = LENS_HEIGHT_M

    def reset_idx(self, idx: torch.Tensor,
                  x=None, y=None, yaw=None, pan_deg=0.0, tilt_deg=0.0) -> None:
        """Per-episode reset: redraw the camera and PRIME the lag ring.

        `x`, `y`, `yaw`, `pan_deg` and `tilt_deg` are FULL FLEET or scalar,
        never pre-sliced to `idx`; see prime_pose_ring.

        Priming matters for the same reason `tank_task.prime_pose_ring` does:
        a teleport is not a lag. Without it a freshly reset env spends its
        first `lag_steps` folds painting the new room from the OLD room's
        pose, which reads as a catastrophic localisation failure the robot
        never has.
        """
        if idx.numel() == 0:
            return
        if self.randomise:
            self.randomise_idx(idx)
        if x is not None:
            self.prime_pose_ring(idx, x, y, yaw, pan_deg, tilt_deg)
        else:
            self._primed[idx] = False

    def _take(self, v, idx):
        """Select `idx` out of a FULL-FLEET tensor; scalars pass through."""
        t = torch.as_tensor(v)
        if t.dim() == 0 or t.numel() == 1:
            return v
        if t.numel() != self.n_envs:
            raise ValueError(
                f"pose argument has {t.numel()} entries; it must be full "
                f"fleet ({self.n_envs}) or a scalar, never pre-sliced to idx")
        return t[idx]

    def _pack(self, x, y, yaw, pan_deg, tilt_deg, n):
        def col(v):
            t = torch.as_tensor(v, dtype=torch.float32, device=self.device)
            return t.expand(n) if t.dim() == 0 else t.reshape(n)
        yw = col(yaw)
        return torch.stack([col(x), col(y), torch.sin(yw), torch.cos(yw),
                            torch.deg2rad(col(pan_deg)),
                            torch.deg2rad(col(tilt_deg))], dim=-1)

    def prime_pose_ring(self, idx, x, y, yaw, pan_deg=0.0, tilt_deg=0.0):
        """Fill every ring slot for `idx` with one pose. See reset_idx.

        EVERY POSE ARGUMENT IS FULL FLEET, length `n_envs`, or a scalar. Not
        pre-sliced to `idx`. A pre-sliced tensor would be indexed a second
        time here and silently pick the wrong envs, which is the shape of
        error this repo keeps paying for, so it is refused by name instead.
        """
        if idx.numel() == 0:
            return
        row = self._pack(self._take(x, idx), self._take(y, idx),
                         self._take(yaw, idx), self._take(pan_deg, idx),
                         self._take(tilt_deg, idx), idx.numel())
        self._ring[idx] = row.unsqueeze(1).expand(-1, CAM_LAG_DEPTH, -1)
        self._primed[idx] = True

    def push_pose(self, x, y, yaw, pan_deg=0.0, tilt_deg=0.0) -> None:
        """Record where the camera is pointing THIS body step.

        Call once per body step, at 50 Hz, whatever the fold cadence is: the
        ring is indexed in body steps because that is the unit the lag was
        measured in.
        """
        self._ring_head = (self._ring_head + 1) % CAM_LAG_DEPTH
        row = self._pack(x, y, yaw, pan_deg, tilt_deg, self.n_envs)
        # An env whose ring was never primed gets this pose everywhere, so it
        # can never read a stale slot from another episode.
        fresh = ~self._primed
        self._ring[:, self._ring_head] = row
        if bool(fresh.any()):
            self._ring[fresh] = row[fresh].unsqueeze(1).expand(
                -1, CAM_LAG_DEPTH, -1)
            self._primed[fresh] = True

    def lagged_pose(self):
        """(x, y, yaw, pan_rad, tilt_rad) as of `lag_steps` body steps ago."""
        slot = (self._ring_head - self.lag_steps) % CAM_LAG_DEPTH
        row = self._ring[torch.arange(self.n_envs, device=self.device), slot]
        yaw = torch.atan2(row[:, 2], row[:, 3])
        return row[:, 0], row[:, 1], yaw, row[:, 4], row[:, 5]

    # ---------------------------------------------------------------- fold

    def fold(self,
             grid,
             height_iyix: torch.Tensor,
             band_lo: torch.Tensor,
             env_mask: Optional[torch.Tensor] = None) -> None:
        """Observe the world once and fold it into `grid.low_grid`.

        `height_iyix` is (B, n, n) float, cell-top heights in metres, indexed
        [iy, ix] - the SAME convention as `SimOccupancyGrid.update`'s
        `truth_occ`. `world_gen` indexes [ix, iy], so the caller must pass
        `tank_task.to_sensor(world.height)`. Getting this wrong transposes the
        world silently and looks correct in an empty room; the mismatch is
        named in `world_gen`'s GRID CONVENTION block and it has cost a real
        bug before.

        `band_lo` is (B,), this episode's LiDAR band floor
        (`world.band_lo`): the camera reports only what is BELOW it, which is
        exactly what the LiDAR cannot see.

        Uses the LAGGED pose from the ring, so call `push_pose` every body
        step first.
        """
        b = grid.n_envs
        if b != self.n_envs:
            raise ValueError(f"grid has {b} envs, camera has {self.n_envs}")
        if not getattr(grid, "camera_low", False):
            raise ValueError(
                "SimOccupancyGrid was built with camera_low=False, so its own "
                "low fold will erode this evidence at UNCONFIRMED_DECAY 0.80 "
                "per scan everywhere outside the LiDAR's 200 deg FOV - which "
                "is the rear arc the camera exists to fill. Build the grid "
                "with camera_low=True.")

        n = grid.n
        nn = n * n
        sentinel = b * nn
        seen_flat, hit_flat = grid.camera_buffers()

        env_ids = torch.arange(b, device=self.device)
        if env_mask is not None:
            env_ids = env_ids[env_mask]
            if env_ids.numel() == 0:
                return

        cx, cy, yaw, pan, tilt = self.lagged_pose()
        # Chassis frame -> world. The lever arm from the pan axis to the lens
        # is zero in `CameraMount` by decision ("a wrong lever arm is worse
        # than none"), so the lens sits on the pan axis and pan rotates the
        # view without translating it.
        lx = cx + LENS_BASE_X_M * torch.cos(yaw) - LENS_BASE_Y_M * torch.sin(yaw)
        ly = cy + LENS_BASE_X_M * torch.sin(yaw) + LENS_BASE_Y_M * torch.cos(yaw)
        centre = yaw + pan
        theta = tilt + self.tilt_bias

        # Flat once. A non-contiguous `height_iyix` (an `expand` of one room
        # across the fleet, say) is copied here rather than 63 M times in the
        # loop, so pass a contiguous tensor if the copy matters.
        flat_h = height_iyix.reshape(-1)
        band = band_lo.reshape(b)

        n_s = self.t.numel()
        n_a = self.n_bearings
        env_chunk = max(1, self._elem_budget // (n_a * n_s))
        t = self.t.view(1, 1, -1)
        # Cell units, so the march never divides by the resolution 63 M times.
        t_res = t / grid.res
        inv_res = 1.0 / grid.res

        for e0 in range(0, env_ids.numel(), env_chunk):
            eids = env_ids[e0:e0 + env_chunk]
            # The FAN OFFSET off the optical centre, shared by both frames.
            fan = self.u.view(1, -1) * self.hfov[eids].view(-1, 1)
            ang = centre[eids].view(-1, 1) + fan               # world bearing
            ca = torch.cos(ang).unsqueeze(-1)
            sa = torch.sin(ang).unsqueeze(-1)

            # THE BODY HORIZON, in the CHASSIS frame - `pan + fan`, with yaw
            # subtracted, because the tank's body turns with the tank and what
            # it hides cannot depend on where the tank is pointing. The
            # geometry is built at pan = tilt = 0 on purpose: with the lever
            # arm zero (which `_body_geometry` refuses to proceed without) the
            # lens does not move with the joints, so the pan is carried
            # entirely by the BEARING and one geometry serves the whole fleet.
            #
            # THE PER-ENV LENS HEIGHT, (E, 1, 1), used by all four places
            # below that need to know where the camera is: the body horizon,
            # the ray march, the range the noise is scaled by, and the floor
            # gate. One tensor, so they cannot disagree about it - which is
            # the failure `_body_geometry`'s guard exists to refuse.
            h3 = self.height[eids].view(-1, 1, 1)

            if self.self_occlusion:
                seed = body_horizon_slope(pan[eids].view(-1, 1) + fan,
                                          device=self.device, lens_h_m=h3)
            else:
                seed = None

            bx = ((lx[eids] - grid.origin_x) * inv_res).view(-1, 1, 1)
            by = ((ly[eids] - grid.origin_y) * inv_res).view(-1, 1, 1)
            ix = torch.floor(bx + ca * t_res).long()          # (E, A, S)
            iy = torch.floor(by + sa * t_res).long()
            inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)

            # ONE flat linear index into the (B*n*n) buffers, built once and
            # used for the height gather AND both scatters. The obvious
            # alternative - two-dimensional advanced indexing with an
            # `arange(E).expand_as(flat)` - materialises a second int64 tensor
            # the size of the whole march, half a gigabyte at 4096 envs, to
            # carry information one multiply already has.
            lin = (eids.view(-1, 1, 1) * nn
                   + iy.clamp(0, n - 1) * n + ix.clamp(0, n - 1))
            # Outside the grid there is nothing to occlude with and nothing to
            # see, so the height there is zero and `inside` masks it out.
            z = torch.where(inside, flat_h[lin],
                            torch.zeros_like(ca * t))

            # `h3` is already (E, 1, 1). That shape is REQUIRED, not tidy:
            # horizon_visible does `dz = heights - lens_h_m` against a
            # (E, A, S) height field and does NOT put this argument through
            # `_lead()` the way it does tilt, vfov and min_range - so a bare
            # (E,) would broadcast from the right and silently pair each
            # environment with a RANGE SAMPLE.
            seen = horizon_visible(z, self.t,
                                   theta[eids], self.vfov_half[eids],
                                   h3, self.min_range[eids],
                                   self.max_range_m, seed) & inside

            # -- the measurement, and then the gate --------------------------
            # No ground-truth shortcut: the FLOOR is z = 0 and it is rejected
            # here by the gate alone. That is the only way test group 4 means
            # anything.
            #
            # The noise is drawn PER SAMPLE, so a near cell that many bearings
            # land in gets many independent chances to false-fire rather than
            # one. That is unphysical - a camera measures a patch of floor
            # once - and it is left that way on purpose: it can only ever
            # raise the false-fire rate, and being noisier than the robot is
            # the safe side of section 22. It is also about half the runtime
            # of this function, and `torch.randn` is the reason; see the cost
            # note in test group 11 before trading it away.
            sc = self.sigma_scale[eids].view(-1, 1, 1)
            dz = z - h3
            rng_m = torch.sqrt(t * t + dz * dz)
            sig_h = DEPTH_SIGMA_COEF_PER_M * sc * rng_m * torch.abs(dz)
            off = int(torch.randint(0, self._noise_span + 1, (1,),
                                    generator=self._gen,
                                    device=self.device).item())
            noise = self._noise_pool[off:off + z.numel()].view(z.shape)
            plane = grid.res * (self.floor_gx[eids].view(-1, 1, 1) * ca * t_res
                                + self.floor_gy[eids].view(-1, 1, 1) * sa * t_res)
            z_meas = (z + sig_h * noise + plane
                      + self.floor_bias[eids].view(-1, 1, 1))

            gate = floor_gate_m(t, h3, sc)
            # Classified on the MEASURED height at both ends, the way the
            # robot would have to: above the floor gate, and still below this
            # episode's LiDAR band floor. A wall, a bin or a person measures
            # far above band_lo and is dropped, so this channel keeps meaning
            # "the nearest LOW thing" and the main fan keeps meaning what it
            # always meant.
            hit = seen & (z_meas >= gate) & (z_meas < band[eids].view(-1, 1, 1))

            # Masked-out samples are redirected to the spare last slot rather
            # than filtered out, so the scatter is fixed size and allocates
            # nothing per call - the same trick, for the same reason, as
            # `update()`'s sentinel.
            seen_flat[lin.masked_fill(~seen, sentinel).view(-1)] = True
            hit_flat[lin.masked_fill_(~hit, sentinel).view(-1)] = True

        grid.mark_camera(seen_flat, hit_flat, env_mask=env_mask)

    # ------------------------------------------------------------- helpers

    def dense_masks(self, grid, height_iyix, band_lo
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(seen, hit) as (B, n, n) bool grids, WITHOUT folding anything.

        For tests and for the viewer. It materialises two full masks, so it is
        for small batches only; `fold` never builds these.
        """
        b, n = grid.n_envs, grid.n
        seen_flat, hit_flat = grid.camera_buffers()
        saved_low = grid.low_grid.clone()
        saved_cam = grid.cam_observed.clone()
        self.fold(grid, height_iyix, band_lo)
        grid.low_grid.copy_(saved_low)
        grid.cam_observed.copy_(saved_cam)
        return (seen_flat[:-1].view(b, n, n).clone(),
                hit_flat[:-1].view(b, n, n).clone())


__all__ = [
    "CameraSensor", "horizon_visible", "sigma_range_m", "sigma_height_m",
    "body_horizon_slope", "body_horizon_range_m",
    "SELF_OCCLUSION_DEFAULT",
    "floor_gate_m",
    "LENS_HEIGHT_M", "LENS_BASE_X_M", "LENS_BASE_Y_M",
    "HFOV_DEG", "VFOV_DEG", "CAM_MIN_RANGE_M", "FLOOR_BLIND_DISC_M",
    "CAM_RAY_MAX_M", "CAM_MARCH_STEP_M", "CAM_BEARINGS",
    "CAM_FOLD_HZ", "CAM_FOLD_DECIM",
    "CAM_LAG_STEPS_RANGE", "CAM_LAG_STEPS_NOMINAL", "CAM_LAG_DEPTH",
    "CAM_GATE_SIGMA_K", "CAM_FLOOR_TILT_MAX_DEG", "CAM_FLOOR_TILT_MAX_SLOPE",
    "CAM_FLOOR_BIAS_MAX_M", "LIDAR_MIN_FLOOR_BIAS_M",
    "DEPTH_SIGMA_COEF_PER_M", "DEPTH_SPEC_RMS_FRAC", "DEPTH_SPEC_RANGE_M",
    "CAM_POTENTIAL_RADIUS_M", "CAM_POTENTIAL_STRIDE",
    "RAND_CAM_HFOV_DEG", "RAND_CAM_VFOV_DEG", "RAND_CAM_MIN_RANGE_M",
    "RAND_CAM_SIGMA_SCALE", "RAND_CAM_FLOOR_TILT_DEG",
    "RAND_CAM_FLOOR_BIAS_M", "RAND_CAM_TILT_BIAS_DEG",
]
