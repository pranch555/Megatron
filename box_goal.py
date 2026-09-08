"""box_goal.py - a detection in PIXELS becomes an oriented box in the ROOM,
or a NAMED reason why it cannot.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_goal.py

WHAT THIS IS. It is the missing middle. Two ends of this job were already
built and neither could reach the other:

    box_detector.py     colour image -> boxes in pixels
    >>> THIS FILE <<<   a box in pixels + depth + a pose -> a box in odom
    box_inspect.py      a box in odom -> where to drive, or why not

REALSENSE_PLAN 18.5: *"`box_inspect.py` is already built and waiting for step
2. It needs a detection handed to it and nothing else."* This hands it one.

-- THE MEDIAN, AND WHY NOT THE CENTRE PIXEL -------------------------------

REALSENSE_PLAN 2.3, and it is the sentence this module is built around:

    "the output is a 3-D point in odom plus a covariance, taken from the
     MEDIAN of the depth pixels inside the detection. Not the RGB bounding-box
     centre, which is a DIRECTION and not a position."

Three things are wrong with the centre pixel and only the third is obvious:
a stereo depth image has holes, so the centre pixel is often invalid; a single
pixel carries the sensor's full per-pixel noise with no averaging; and on a
box seen at a corner the centre pixel can land on the far background through a
gap. A MEAN fixes none of them - one hole read as zero, or one background
pixel at 4 m, drags a mean and nothing corrects it. A median over many pixels
is unmoved by either.

And the median is taken over the MIDDLE THIRD of the bbox, not the whole of
it. A detector's box is a tight rectangle around a rotated object, so its
corners contain background by construction; the middle third is the part that
is the object whatever the object's rotation. That is also what makes the
straddle test below mean something, because a gap in the middle third is two
SURFACES rather than the ordinary silhouette every bbox has at its edges.

-- REFUSING A DETECTION THAT SPANS TWO SURFACES ---------------------------

A bbox that covers a box AND the wall behind it produces a median somewhere
between the two, which is a confident measurement of a place where nothing is.
The test is not "is the spread large" - a box genuinely has depth, and a face
seen at 60 degrees genuinely ramps - it is "is there a GAP", because a single
surface however slanted is CONTINUOUS in depth and two surfaces are not.

The gap is compared against the same affine tolerance
`colour_fusion.DEPTH_TOL_BASE_M + DEPTH_TOL_FRAC * range` that the occlusion
test uses, so ONE number governs "these two depths are the same surface"
everywhere in this repository. `colour_fusion.py` says exactly that about
itself and this module does not get a second opinion.

-- THE TRANSFORM IS COLOUR_FUSION'S, NOT A SECOND COPY --------------------

`colour_fusion.camera_to_odom` is the ONE implementation of

    camera optical -> camera body -> TILT -> PAN -> gimbal base
                   -> chassis (rotation centre) -> odom (LEVELLED, floor z=0)

and `verify_fixlists.py` pins its sign conventions. Four of this project's ten
silent killers were frame errors (CLAUDE.md 11.3 defects 1, 3 and 4, and
19.4), and every one of them was a second copy of a transform disagreeing with
the first. There is no transform in this file. There is an UNPROJECTION -
pixels and a depth to a ray in the optical frame - and then that call.

-- THE INTRINSICS ARE A REQUIRED ARGUMENT, NEVER A DEFAULT ----------------

`fix_box` and `unproject` both take `intr` positionally and neither has a
fallback. That is deliberate. REALSENSE_PLAN 10.3 records what a spec-sheet
fallback costs: a D435's 70 degree field of view was used for a D455, which
made f_x 1040 px instead of 640, and EVERY derived number was optimistic by
1.62x - the reliable decode range for a 5 cm code went from a claimed 1.2 m to
a real 0.76 m. Nothing warned, because a plausible focal length produces
plausible geometry. So there is no number here to fall back to.

    >>> THE DEVICE-REPORTED INTRINSICS, MEASURED, AND THE SPEC WAS FINE <<<

REALSENSE_PLAN 16.5's rule is to confirm f_x against what the camera REPORTS
rather than trusting a sheet. That has now been done, and it is worth writing
down precisely because it is a CONFIRMATION - a check that passes is evidence
too. From `capture_study/frames.jsonl`, the 2026-09-05 session, 277 frames all
carrying identical device-reported intrinsics via `get_intrinsics`:

    width 1280   height 800
    fx  643.3673     fy  641.6324
    ppx 646.8617     ppy 406.3028
    model  distortion.inverse_brown_conrady
    coeffs [-0.05340, 0.06209, -0.00100, 0.00077, -0.01993]

    measured / spec  =  643.3673 / 640  =  1.0053, i.e. +0.53%

    decode range, 10 cm code    1.524 m spec  ->  1.532 m measured
    decode range,  5 cm code    0.762 m spec  ->  0.766 m measured

So unlike 10.3's 1.62x correction, this spec figure was very nearly right and
every conclusion resting on it stands. `box_inspect.CodeSpec.f_x_px` 640 is
0.5% pessimistic, which is the safe direction for a decode-range limit.

-- THE DISTORTION IS REAL, AND THIS MODULE CAN CORRECT IT ----------------

Those coefficients are NOT zeros, which contradicts the older claim that the
D455 colour stream is SDK-rectified. Unprojecting with a bare pinhole model
therefore inherits a systematic error, and it is measured rather than
estimated - recomputed here over the full 1280x800 frame from the coefficients
above, reproducing `capture_study/undistort.py`'s own figure:

    pixel displacement   mean 4.63 px   max 9.64 px   48.9% of the frame > 5 px
    at 1 m, fx 643       mean 7.2 mm    max 15.0 mm  of lateral error

That is SMALL against a 0.60 to 0.70 m standoff and a 0.25 m arrival radius,
so a pinhole unprojection is usable and is what happens when `coeffs` is not
supplied. It is not free, so it is not silent: pass `coeffs` from the frame
header and `undistort_normalised` applies librealsense's INVERSE_BROWN_CONRADY
in closed form. `capture_study/undistort.py` needs a 20-step fixed point only
because it resamples a whole IMAGE, which is the inverse problem; going from a
pixel to a ray is the forward direction and is one expression.

-- WHAT THIS DELIBERATELY DOES NOT DECIDE ---------------------------------

It does not decide whether a box is worth going to, where to stand, or whether
a face is reachable. `box_inspect.plan_inspection` owns all of that and it has
62 checks behind it. It does not read a geofence: the fence is a MISSION
policy and `box_mission.py` applies it, so this module can be run on a bench
capture with no tank in it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import box_inspect as BI
import colour_fusion as CF
from box_detector import Detection

# --------------------------------------------------------------------------
# constants, MIRRORED or DERIVED, each saying which
# --------------------------------------------------------------------------

# The range window is colour_fusion's, IMPORTED and not retyped, because the
# question is identical: how far can this camera be trusted about geometry.
# Its own comment records that MIN_RANGE_M 0.52 is the D455 SPEC figure and
# that `measure_near_field.py` is the thing that replaces it with a
# measurement on the tank. That has still not been run (CLAUDE.md 27.9 item
# 3), so this window is a spec sheet at its near end.
MIN_RANGE_M = CF.MIN_RANGE_M
MAX_RANGE_M = CF.MAX_RANGE_M

# Same import discipline for the frame margin: a detection whose bbox reaches
# the frame edge is CUT, and `colour_fusion.EDGE_MARGIN_PX` already carries
# the derivation (8 px of an 848-wide frame is 0.9%, where distortion,
# rolling shutter and depth-to-colour alignment are all least reliable).
EDGE_MARGIN_PX = CF.EDGE_MARGIN_PX


def depth_tol_m(range_m: float) -> float:
    """"Are these two depths the same surface", asked once for the repo.

    Affine in range, exactly as `colour_fusion` derives it: a 4 cm voxel's
    half-diagonal is 0.035 m, the D455 quotes under 2% of range, and pose and
    extrinsic error sit on top. 0.07 m at 1 m, 0.11 m at 3 m.
    """
    return CF.DEPTH_TOL_BASE_M + CF.DEPTH_TOL_FRAC * float(range_m)


# Fraction of the bbox, each way, that the depth median is taken over. A third
# centred on the bbox centre, so 1/9 of its area. On a box rotated 45 degrees
# in the image the inscribed rotated square covers half the bbox, so a third
# is comfortably inside the object for any rotation; larger and the corners
# start contributing background, which is the thing the straddle test then has
# to disentangle.
MEDIAN_FRAC = 1.0 / 3.0

# Valid depth samples needed in the middle third before a median is believed.
# A FLOOR against speckle, not a quality bar. 50 samples is a 7x7 patch, which
# at the camera's MEASURED 643.4 px focal length (see the header) is an object
# about 1.1 cm across at 1 m - far smaller than anything this mission can act
# on, so a real detection clears it by orders of magnitude and a lone hot pixel
# does not. The real quality gates are the straddle test and the fit's own
# `degenerate` flag. Note the number is only used to show the floor is LOW; it
# is not a threshold this module computes from, and the intrinsics that
# actually matter arrive per frame.
MIN_MEDIAN_PX = 50

# Both sides of a candidate gap need this much of the samples before it counts
# as two surfaces. Below it, one speckled pixel group at the wrong range would
# split an honest single surface in two and reject a good detection.
STRADDLE_MIN_SIDE_FRAC = 0.20

# The gap search ignores this fraction at each end of the sorted depths. A
# stereo depth image has a thin tail of wild values in both directions, and a
# single outlier at 6 m makes a 4 m "gap" that is one sample wide. Trimming
# 5% each way leaves the two real modes intact - a genuine second surface is
# not 5% of a detection, it is tens of percent.
STRADDLE_TRIM_FRAC = 0.05

# How far either side of the median a pixel may be and still be counted as
# part of this box. Half of the largest object this module will treat as one
# box, plus the same-surface tolerance. A box seen corner-on spans at most its
# own diagonal in depth, so this admits everything up to a 1 m box and the
# straddle test has already refused anything with a real second surface in it.
MAX_BOX_SPAN_M = 1.00
# Points below this height in the LEVELLED odom frame are the FLOOR, and the
# floor is not part of the box. It can only be dropped after the transform,
# because "which of these pixels is floor" is a question only the odom frame
# can answer - which is the whole reason this filter is here and not in the
# depth patch. 0.02 m is under the 0.023 m floor RMS this robot measures
# (`floor_plane.RANSAC_TOL_M`), so it is deliberately generous: a box's own
# bottom edge is never wanted and a low box's body always survives.
MIN_POINT_Z_M = 0.02

# Points handed to the fit. `fit_oriented_box` caps its angle search at 1500
# internally and uses the full set only for the extents, and extents off a
# STRIDED subsample of a dense pixel grid are the same to within one pixel.
# 4000 keeps the whole call near a millisecond on a full-frame detection.
MAX_CLUSTER_PTS = 4000

# `fit_oriented_box` returns None under 8 points, which is the right floor for
# a LiDAR cluster and far too permissive for a depth patch - 8 pixels is a 3x3
# speckle. Same reasoning as MIN_MEDIAN_PX, and the same conclusion.
MIN_CLUSTER_PTS = 50


# --------------------------------------------------------------------------
# the named refusals
#
# THE VOCABULARY IS box_inspect's. Where a refusal here answers the same
# question one of its seven answers (REALSENSE_PLAN 17.3), it is worded the
# same way and quotes the same constant, so a mission log reads as one voice
# and a grep for "inside the camera's" finds both. The four that are genuinely
# new are the four things box_inspect never sees, because it is handed a box
# and never a picture: an empty patch, a patch too small to have a median, two
# surfaces in one detection, and a cluster that will not fit.
# --------------------------------------------------------------------------

R_OK = ""
R_TOO_SMALL = "detection-too-small"
R_NO_DEPTH = "no-valid-depth"
R_TOO_NEAR = "inside-camera-minimum"
R_TOO_FAR = "past-camera-range"
R_STRADDLE = "straddles-two-surfaces"
R_NO_CLUSTER = "too-few-points"
R_NO_FIT = "fit-refused"

REASONS = (R_TOO_SMALL, R_NO_DEPTH, R_TOO_NEAR, R_TOO_FAR, R_STRADDLE,
           R_NO_CLUSTER, R_NO_FIT)


@dataclass
class BoxFix:
    """One detection, resolved into the room, or refused with a reason.

    `ok` is True iff `box` is not None, and `reason` is "" iff `ok`. Same
    contract as `box_inspect.FaceVerdict`, deliberately: *"`reason` is empty
    iff ok"*, so nothing downstream has to learn a second convention.

    `range_m` and `spread_m` are the two numbers a person needs to read a
    refusal. `cov` is the SAMPLE covariance of the surviving point cluster in
    odom - REALSENSE_PLAN 2.3 asks for a covariance beside the point, and this
    is an honest one about the CLUSTER. It is NOT a propagated sensor-noise
    covariance and it does not include odom drift or the extrinsic error,
    which is currently a tape measurement (REALSENSE_PLAN 2.1). Say which one
    you have.
    """

    ok: bool
    reason: str = R_OK
    detail: str = ""
    box: Optional[BI.OrientedBox] = None
    range_m: float = float("nan")
    spread_m: float = float("nan")
    gap_m: float = 0.0
    n_depth_px: int = 0
    n_points: int = 0
    clipped: bool = False
    camera_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_facing: Tuple[str, ...] = ()
    cov: Optional[np.ndarray] = None
    detection: Optional[Detection] = None
    # The node's own clock, NAMED, because REALSENSE_PLAN 2.5 requires every
    # timestamp field to say which clock it is on and CLAUDE.md 15.4 and 20.23
    # are the same two-clock bug twice.
    t_node: float = 0.0

    @property
    def centre(self) -> Optional[Tuple[float, float, float]]:
        return None if self.box is None else self.box.centre

    def as_dict(self) -> Dict[str, Any]:
        """For the mission log. A refusal carries its reason AND the numbers
        that produced it, because "no-valid-depth" alone does not distinguish
        a glossy floor from a camera that is not running."""
        d: Dict[str, Any] = {
            "ok": self.ok, "reason": self.reason, "detail": self.detail,
            "range_m": _r(self.range_m), "spread_m": _r(self.spread_m),
            "gap_m": _r(self.gap_m), "n_depth_px": self.n_depth_px,
            "n_points": self.n_points, "clipped": self.clipped,
            "t_node": round(float(self.t_node), 3),
            "camera_facing": list(self.camera_facing)}
        if self.box is not None:
            b = self.box
            d["box"] = {"c": [_r(b.cx), _r(b.cy), _r(b.cz)],
                        "lwh": [_r(b.l), _r(b.w), _r(b.h)],
                        "yaw_deg": _r(math.degrees(b.yaw), 1),
                        "observed": list(b.observed),
                        "degenerate": bool(b.degenerate)}
        if self.detection is not None:
            d["det"] = self.detection.as_dict()
        return d


def _r(v, n: int = 3):
    v = float(v)
    return None if not math.isfinite(v) else round(v, n)


def _fail(reason: str, detail: str, **kw) -> BoxFix:
    return BoxFix(ok=False, reason=reason, detail=detail, **kw)


# --------------------------------------------------------------------------
# the depth median, and the straddle test
# --------------------------------------------------------------------------

@dataclass
class DepthSummary:
    """What the middle third of a detection says about range."""

    ok: bool
    reason: str = R_OK
    detail: str = ""
    median_m: float = float("nan")
    spread_m: float = float("nan")          # p84 - p16, one sigma equivalent
    gap_m: float = 0.0                      # the largest same-surface break
    n_valid: int = 0
    n_window: int = 0


def middle_third(det: Detection, h: int, w: int,
                 frac: float = MEDIAN_FRAC) -> Tuple[slice, slice]:
    """(rows, cols) of the centred `frac` x `frac` window, clipped to (h, w).

    Kept separate from the summary so a test can assert the WINDOW rather than
    inferring it from a median, and so a bench tool can draw it.
    """
    cx, cy = det.centre
    hw = 0.5 * frac * det.width
    hh = 0.5 * frac * det.height
    inner = Detection(cx - hw, cy - hh, cx + hw, cy + hh, det.confidence,
                      det.name, det.cls_id)
    return inner.pixel_slice(h, w)


def summarise_depth(det: Detection, depth_m: np.ndarray, *,
                    min_range_m: float = MIN_RANGE_M,
                    max_range_m: float = MAX_RANGE_M) -> DepthSummary:
    """The MEDIAN depth over the middle third, and whether to believe it.

    Returns a refusal rather than a number whenever the patch cannot support
    one. The order of the tests is the order that produces the most useful
    REASON, which is the ordering rule `box_inspect._judge` states and the
    reason CLAUDE.md 17.10b gives: a wrong reason sends the next session to
    change the wrong constant.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"depth must be (H, W), got {d.shape}")
    h, w = d.shape
    rs, cs = middle_third(det, h, w)
    win = d[rs, cs]
    n_window = int(win.size)
    if n_window < MIN_MEDIAN_PX:
        return DepthSummary(False, R_TOO_SMALL,
                            f"the middle third of this detection is "
                            f"{win.shape[1]}x{win.shape[0]} px, under the "
                            f"{MIN_MEDIAN_PX} samples a median needs",
                            n_window=n_window)

    v = win[np.isfinite(win) & (win > 0.0)]
    if v.size < MIN_MEDIAN_PX:
        return DepthSummary(False, R_NO_DEPTH,
                            f"{v.size} of {n_window} px in the middle third "
                            f"carry depth, under {MIN_MEDIAN_PX}. A glossy or "
                            f"dark surface, or the camera is not producing "
                            f"depth at all",
                            n_valid=int(v.size), n_window=n_window)

    med = float(np.median(v))
    lo16, hi84 = np.percentile(v, [16.0, 84.0])
    spread = float(hi84 - lo16)

    # Range window BEFORE the straddle test: a detection at 0.3 m is refused
    # for being inside the camera's minimum, which is actionable, rather than
    # for whatever its garbage depth happens to look like.
    if med < min_range_m:
        return DepthSummary(False, R_TOO_NEAR,
                            f"range {med:.2f} m inside the camera's "
                            f"{min_range_m:.2f} m minimum",
                            median_m=med, spread_m=spread,
                            n_valid=int(v.size), n_window=n_window)
    if med > max_range_m:
        return DepthSummary(False, R_TOO_FAR,
                            f"range {med:.2f} m past the {max_range_m:.2f} m "
                            f"this camera is trusted about geometry to",
                            median_m=med, spread_m=spread,
                            n_valid=int(v.size), n_window=n_window)

    gap, frac_near = _largest_gap(v)
    tol = depth_tol_m(med)
    if gap > tol and STRADDLE_MIN_SIDE_FRAC <= frac_near <= 1.0 - STRADDLE_MIN_SIDE_FRAC:
        return DepthSummary(False, R_STRADDLE,
                            f"the middle third breaks into two surfaces "
                            f"{gap:.2f} m apart, past the {tol:.2f} m that "
                            f"counts as one surface at {med:.2f} m",
                            median_m=med, spread_m=spread, gap_m=gap,
                            n_valid=int(v.size), n_window=n_window)

    return DepthSummary(True, R_OK, "", median_m=med, spread_m=spread,
                        gap_m=gap, n_valid=int(v.size), n_window=n_window)


def _largest_gap(vals: np.ndarray) -> Tuple[float, float]:
    """(largest break in the sorted depths, fraction of samples below it).

    A single surface, however slanted, is CONTINUOUS: consecutive sorted
    samples differ by the sensor's own quantisation, not by centimetres. Two
    surfaces leave one jump the size of the distance between them. So the
    largest consecutive difference IS the two-surface statistic, and it does
    not care how deep the object itself is - which "spread is large" does.

    The ends are trimmed because a stereo depth image has a thin tail of wild
    values and one of them makes a metre-wide gap that is one sample across.
    """
    s = np.sort(np.asarray(vals, dtype=np.float64))
    n = s.size
    k = int(math.floor(n * STRADDLE_TRIM_FRAC))
    core = s[k:n - k] if n - 2 * k >= 2 else s
    if core.size < 2:
        return 0.0, 0.0
    diffs = np.diff(core)
    j = int(np.argmax(diffs))
    # Fraction below the break measured against ALL the samples, including the
    # trimmed tails, so trimming cannot make a lopsided split look balanced.
    below = float(np.count_nonzero(s <= core[j])) / float(n)
    return float(diffs[j]), below


# --------------------------------------------------------------------------
# pixels to a point cluster in odom
# --------------------------------------------------------------------------

def undistort_normalised(x: np.ndarray, y: np.ndarray,
                         coeffs: Sequence[float]
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """librealsense INVERSE_BROWN_CONRADY, forward: distorted pixel -> ray.

    `coeffs` is the five-element list the camera reports, ordered
    `[k1, k2, p1, p2, k3]` as librealsense and OpenCV both order it.

        r2 = x^2 + y^2
        f  = 1 + k1 r2 + k2 r2^2 + k3 r2^3
        ux = x f + 2 p1 x y + p2 (r2 + 2 x^2)
        uy = y f + 2 p2 x y + p1 (r2 + 2 y^2)

    THE DIRECTION IS THE WHOLE POINT and it is easy to get backwards.
    Despite its name, librealsense's INVERSE_BROWN_CONRADY model maps a
    DISTORTED normalised pixel straight to the UNDISTORTED ray, which is
    exactly what an unprojection wants, in closed form with no iteration.
    `capture_study/undistort.py` runs a 20-step fixed point only because it
    rebuilds a whole IMAGE, which is the opposite problem: for each OUTPUT
    pixel it has to find the SOURCE pixel. Its docstring states the same two
    equations, and this implementation was checked against its published
    figures - mean 4.63 px, max 9.64 px, 48.9% of the frame beyond 5 px -
    recomputed over the full 1280x800 frame and matching to three decimals.

    An all-zero `coeffs` returns the input unchanged, which is the property
    the test asserts, so a camera that genuinely reports no distortion costs
    nothing and needs no special case at the call site.
    """
    c = [float(v) for v in coeffs]
    if len(c) < 5:
        raise ValueError(f"expected 5 distortion coefficients [k1 k2 p1 p2 k3],"
                         f" got {len(c)}")
    k1, k2, p1, p2, k3 = c[0], c[1], c[2], c[3], c[4]
    r2 = x * x + y * y
    f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    ux = x * f + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    uy = y * f + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
    return ux, uy


def unproject(depth_m: np.ndarray, intr: CF.Intrinsics,
              rows: slice, cols: slice,
              keep: Optional[np.ndarray] = None,
              coeffs: Optional[Sequence[float]] = None) -> np.ndarray:
    """(N, 3) points in the camera OPTICAL frame for one window of a frame.

    Optical convention, and it is `colour_fusion`'s, stated there and not
    re-derived here: +X right, +Y DOWN, +Z forward along the view. With
    `coeffs` None this is the exact inverse of `Intrinsics.project`, which is
    the property the test asserts rather than re-deriving the arithmetic.

    `coeffs` are the camera's own distortion coefficients, from the frame
    header. Supplying them is STRICTLY BETTER and the header says by how much:
    without them the D455's measured coefficients leave 7.2 mm of mean lateral
    error at 1 m. They are optional rather than required because
    `colour_fusion.Intrinsics` does not carry them - its docstring says
    distortion "is deliberately absent" and that `project()` is the one place
    that would have to change - and inventing a second intrinsics type here
    would be a second copy of the thing this module exists not to duplicate.

    `keep` is an optional boolean mask over the window, applied after the
    validity test, so the caller can select "the pixels near the median"
    without this function needing to know what a median is.
    """
    d = np.asarray(depth_m, dtype=np.float64)[rows, cols]
    if d.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    vv, uu = np.mgrid[rows.start:rows.stop, cols.start:cols.stop]
    good = np.isfinite(d) & (d > 0.0)
    if keep is not None:
        good &= np.asarray(keep, dtype=bool)
    z = d[good]
    if z.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    u = uu[good].astype(np.float64)
    v = vv[good].astype(np.float64)
    xn = (u - intr.ppx) / intr.fx
    yn = (v - intr.ppy) / intr.fy
    if coeffs is not None:
        xn, yn = undistort_normalised(xn, yn, coeffs)
    return np.column_stack([xn * z, yn * z, z])


def _subsample(p: np.ndarray, cap: int = MAX_CLUSTER_PTS) -> np.ndarray:
    """Even stride, never a random draw. The same detection must produce the
    same box twice - a mission that re-fixes every 1.5 s and gets a slightly
    different answer from identical input cannot be debugged."""
    if len(p) <= cap:
        return p
    return p[np.linspace(0, len(p) - 1, cap).astype(np.int64)]


def _camera_facing(box: BI.OrientedBox,
                   cam_xyz: Sequence[float],
                   max_grazing_deg: float = 75.0) -> Tuple[str, ...]:
    """Which lateral faces POINT AT the camera from where it was standing.

    Not the same question as `OrientedBox.observed`, which asks what the
    POINTS support, and both are worth having: this one is the detector prior
    REALSENSE_PLAN 11.5 asks for - *"if a code-like quad is seen on a face,
    that face goes to the front of the tour"* - and it is information the
    point cloud cannot contain, because it depends on where the camera was.

    75 degrees off the normal is the grazing limit. Past it a face is a sliver
    a few pixels wide and its depth is unreliable at exactly the angle stereo
    matching is worst; the number is a judgement, not a measurement, and it is
    only ever used to ORDER faces, never to reject one.
    """
    cam = np.asarray(cam_xyz, dtype=np.float64)
    out: List[str] = []
    lim = math.cos(math.radians(max_grazing_deg))
    for f in BI.faces_of(box):
        if f.is_top:
            continue
        n = np.asarray(f.normal, dtype=np.float64)
        to_cam = cam - np.asarray(f.centre, dtype=np.float64)
        d = float(np.linalg.norm(to_cam))
        if d < 1e-9:
            continue
        if float(n @ to_cam) / d >= lim:
            out.append(f.name)
    return tuple(out)


# --------------------------------------------------------------------------
# the whole thing
# --------------------------------------------------------------------------

def fix_box(det: Detection,
            depth_m: np.ndarray,
            intr: CF.Intrinsics,
            pose_xy_yaw: Tuple[float, float, float],
            mount: CF.CameraMount,
            *,
            pan_left_deg: float = 0.0,
            tilt_down_deg: float = 0.0,
            coeffs: Optional[Sequence[float]] = None,
            t_node: float = 0.0,
            min_range_m: float = MIN_RANGE_M,
            max_range_m: float = MAX_RANGE_M,
            edge_margin_px: float = EDGE_MARGIN_PX) -> BoxFix:
    """One detection -> an `OrientedBox` in LEVELLED odom, or a named refusal.

    `depth_m`        (H, W) metres, ALIGNED TO COLOUR. `camera_link.Frame`
                     produces exactly this and `colour_fusion.Intrinsics`
                     documents why one intrinsics is enough after alignment.
    `pose_xy_yaw`    the CHASSIS ROTATION CENTRE at the SHUTTER, with the
                     floor at z = 0. THE RAW POSE, NOT THE LED ONE - CLAUDE.md
                     27.3: the lead is a prediction for steering, and
                     colouring geometry against a predicted pose smears every
                     surface by the lead distance in the direction of travel.
                     The same argument applies to a box: a box fixed off a
                     predicted pose is displaced along the direction the tank
                     was moving, which is usually straight at the box.
    `pan/tilt`       as MEASURED. `camera_link.Frame` records them as None
                     when no gimbal is connected, which is a different thing
                     from zero; the caller resolves that and passes a number.
                     The 277-frame capture in `capture_study/frames.jsonl` has
                     all three gimbal fields null on every row, so "no gimbal"
                     is the state on record rather than an assumption.
    `coeffs`         the camera's five distortion coefficients from the frame
                     header, `[k1, k2, p1, p2, k3]`. Optional, and the module
                     header measures what omitting them costs: 7.2 mm of mean
                     lateral error at 1 m against a 0.65 m standoff. Pass them
                     when you have them.

    THE ONE THING THIS OVERRIDES ON THE FIT, and it is the thing only a camera
    can know. REALSENSE_PLAN 17.2: a view CUT by the frustum edge leaves a
    straight line of points *"indistinguishable from a real box edge"*, and
    the separating information is the field of view. So a detection touching
    the frame border comes back with NO side marked observed, which makes
    every `box_inspect` verdict from it `provisional` and pushes its standoff
    out by `UNOBSERVED_INFLATE_M`. A detection fully inside the frame keeps
    the fit's own answer, which is sound for that case for the reason 17.2
    gives: a complete flank's far edge IS the far face's plane.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"depth must be (H, W), got {d.shape}")
    h, w = d.shape
    if (intr.height, intr.width) != (h, w):
        raise ValueError(f"frame {d.shape} does not match the intrinsics "
                         f"{(intr.height, intr.width)}; align them on the "
                         f"producer, exactly as colour_fusion.fuse_frame "
                         f"requires")

    summary = summarise_depth(det, d, min_range_m=min_range_m,
                              max_range_m=max_range_m)
    clipped = det.touches_border(h, w, edge_margin_px)
    if not summary.ok:
        return _fail(summary.reason, summary.detail, detection=det,
                     range_m=summary.median_m, spread_m=summary.spread_m,
                     gap_m=summary.gap_m, n_depth_px=summary.n_valid,
                     clipped=clipped, t_node=t_node)

    med = summary.median_m
    # The cluster window is the WHOLE bbox, not the middle third: the middle
    # third exists to give an honest RANGE, and a box's extents need its whole
    # visible surface. Everything outside the depth window about that range is
    # background, and the straddle test has already refused any detection
    # where "background" would be most of it.
    rs, cs = det.pixel_slice(h, w)
    half = 0.5 * MAX_BOX_SPAN_M + depth_tol_m(med)
    patch = d[rs, cs]
    keep = np.abs(patch - med) <= half
    p_cam = unproject(d, intr, rs, cs, keep=keep, coeffs=coeffs)
    p_cam = p_cam[(p_cam[:, 2] >= min_range_m) & (p_cam[:, 2] <= max_range_m)]

    r_cam, t_cam = CF.camera_to_odom(pose_xy_yaw, mount,
                                     pan_left_deg=pan_left_deg,
                                     tilt_down_deg=tilt_down_deg)
    p_odom = (p_cam @ r_cam.T) + t_cam[None, :] if len(p_cam) else p_cam
    if len(p_odom):
        p_odom = p_odom[p_odom[:, 2] >= MIN_POINT_Z_M]

    cam_xyz = (float(t_cam[0]), float(t_cam[1]), float(t_cam[2]))
    if len(p_odom) < MIN_CLUSTER_PTS:
        return _fail(R_NO_CLUSTER,
                     f"{len(p_odom)} points survived the depth window and the "
                     f"z >= {MIN_POINT_Z_M:.2f} m floor cut, under the "
                     f"{MIN_CLUSTER_PTS} a box needs. The detection is on the "
                     f"floor, or the depth in it is speckle",
                     detection=det, range_m=med, spread_m=summary.spread_m,
                     gap_m=summary.gap_m, n_depth_px=summary.n_valid,
                     n_points=int(len(p_odom)), clipped=clipped,
                     camera_xyz=cam_xyz, t_node=t_node)

    fitted = _subsample(p_odom)
    box = BI.fit_oriented_box(fitted)
    if box is None:
        return _fail(R_NO_FIT,
                     f"fit_oriented_box refused {len(fitted)} points",
                     detection=det, range_m=med, spread_m=summary.spread_m,
                     gap_m=summary.gap_m, n_depth_px=summary.n_valid,
                     n_points=int(len(fitted)), clipped=clipped,
                     camera_xyz=cam_xyz, t_node=t_node)

    if clipped:
        box = box.with_observed(())

    return BoxFix(ok=True, reason=R_OK, detail="", box=box,
                  range_m=med, spread_m=summary.spread_m, gap_m=summary.gap_m,
                  n_depth_px=summary.n_valid, n_points=int(len(fitted)),
                  clipped=clipped, camera_xyz=cam_xyz,
                  camera_facing=_camera_facing(box, cam_xyz),
                  cov=np.cov(fitted.T) if len(fitted) > 3 else None,
                  detection=det, t_node=t_node)


def fix_boxes(dets: Sequence[Detection], depth_m: np.ndarray,
              intr: CF.Intrinsics, pose_xy_yaw, mount: CF.CameraMount,
              **kw) -> List[BoxFix]:
    """Every detection in one frame, refusals included.

    The refusals are kept for the same reason `plan_inspection` keeps its
    rejected faces: they are the audit trail, and "three detections, all
    refused for being past the camera's range" is actionable where "no boxes"
    is not.
    """
    return [fix_box(dd, depth_m, intr, pose_xy_yaw, mount, **kw)
            for dd in dets]


def summarise(fix: BoxFix) -> str:
    """One line, in `box_inspect.summarise`'s voice."""
    if not fix.ok or fix.box is None:
        return (f"detection REFUSED: {fix.reason} - {fix.detail}"
                + (f"   (range {fix.range_m:.2f} m)"
                   if math.isfinite(fix.range_m) else ""))
    b = fix.box
    return (f"box at ({b.cx:+.2f}, {b.cy:+.2f}, {b.cz:+.2f}) "
            f"{b.l:.2f} x {b.w:.2f} x {b.h:.2f} m, "
            f"yaw {math.degrees(b.yaw):+.0f} deg, range {fix.range_m:.2f} m, "
            f"{fix.n_points} pts, facing "
            f"{','.join(fix.camera_facing) or 'none'}"
            + ("   CLIPPED by the frame edge, no side trusted"
               if fix.clipped else "")
            + ("   DEGENERATE FIT" if b.degenerate else ""))


__all__ = ["BoxFix", "DepthSummary", "fix_box", "fix_boxes", "middle_third",
           "summarise", "summarise_depth", "unproject", "depth_tol_m",
           "undistort_normalised",
           "MIN_RANGE_M", "MAX_RANGE_M", "EDGE_MARGIN_PX", "MEDIAN_FRAC",
           "MIN_MEDIAN_PX", "MIN_CLUSTER_PTS", "MIN_POINT_Z_M",
           "MAX_BOX_SPAN_M", "MAX_CLUSTER_PTS", "STRADDLE_MIN_SIDE_FRAC",
           "STRADDLE_TRIM_FRAC", "REASONS", "R_OK", "R_TOO_SMALL",
           "R_NO_DEPTH", "R_TOO_NEAR", "R_TOO_FAR", "R_STRADDLE",
           "R_NO_CLUSTER", "R_NO_FIT"]
