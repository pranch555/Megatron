"""point_to_go.py - a pointed arm becomes a place on the floor, or a REFUSAL.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_point_to_go.py

WHAT THIS IS. `gesture_vocab.classify` says POINT_TO_GO and names the arm.
This turns that arm plus the ALIGNED depth into an odom (x, y) on the floor,
checks that the tank can actually get there, and returns a `PointGoal` that is
either a goal or a NAMED reason there is not one. It drives nothing and it
opens nothing.

THE FRAME CHAIN IS NOT REBUILT HERE. `colour_fusion.camera_to_odom` is the one
definition of where the camera is, gimbal angles and all, and it is imported
rather than re-derived. CLAUDE.md 19.4 is four frame errors found in one tool
in one evening, every one of them a second copy of a transform that already
existed. There is exactly one new piece of geometry in this file, a ray intersected
with the floor, and the intersection itself is three lines; everything
around it is refusals.

-- WHY THE SHOULDER-TO-WRIST RAY, AND WHAT THE ELBOW IS FOR -------------

Two candidate rays come out of one arm: shoulder to wrist, and elbow to
wrist. They coincide for a straight arm and diverge as it bends.

The SHOULDER TO WRIST ray is the one used, because it has twice the baseline
and therefore half the angular noise for the same per-joint position error:
the ray error is about `atan(sqrt(2) * joint_error / baseline)`, so doubling
the baseline halves it. `POINT_ERR_DEG` below is that number.

The ELBOW TO WRIST ray is the CROSS-CHECK, and it is not averaged in. When
the two disagree by more than `RAY_DISAGREE_MAX_DEG` the answer is a refusal
carrying both bearings, because that disagreement has exactly two causes and
neither of them is fixed by splitting the difference:

  the arm is bent in a direction the IMAGE cannot see. `gesture_vocab`'s
  elbow gate is measured on the projected skeleton, so an arm bent toward or
  away from the camera projects as straight and passes it. The 3-D check is
  the only thing that catches that.

  the depth at one of the three joints is lying - a wrist landing on the wall
  behind it is the usual way - so one of the three points is metres out of
  place. Averaging a good ray with a nonsense one produces a confident
  nonsense ray, and the tank drives at it.

-- THE GOAL IS VALIDATED, NEVER MOVED -----------------------------------

`world_planner.build_route` NUDGES a goal that lands in an obstacle, up to
`GOAL_NUDGE_M`, which is right for a goal a human typed into a console and
wrong for one derived from a ray. So a nudge here is a REFUSAL: `nudged` comes
back True and this returns `R_INSIDE_OBSTACLE` with how far the nudge would
have been.

That is also the honest reading of "clamp the goal to somewhere the tank can
go". Moving a pointed goal to the nearest legal cell is the silent nudge in
different clothes: it looks like it worked, and the tank drives to a place
nobody pointed at. The only clamp that does not lie is a refusal with a name
on it, and `PointGoal.reason` is one of `REASONS`.

-- THE ANGULAR ERROR BUDGET IS THE NUMBER THAT DECIDES THIS FEATURE ------

A ray from a hand about 1.2 m up, grazing the floor, is brutally sensitive in
ELEVATION and mild in azimuth. With the hand at height h and the pointed spot
at ground range g:

    g = h / tan(alpha)          alpha is the descent angle below horizontal
    dg/dalpha = -(h^2 + g^2)/h  metres of ground error per radian of tilt
    dlateral/dazimuth = g       metres of side error per radian of pan

At h = 1.2 m, one degree of elevation error is 0.079 m at 2 m and 0.254 m at
4 m and 0.952 m at 8 m, while one degree of azimuth is 0.035, 0.070 and
0.140 m. The ratio is `(h^2 + g^2) / (h * g)`, so elevation dominates by
2.3x at 2 m, 3.6x at 4 m and 6.8x at 8 m - it grows with range, and it is
what sets `MAX_POINT_RANGE_M`. `error_budget()` computes the whole table and
`tests/test_point_to_go.py` prints it, because a table nobody reads is a
table that gets quoted from memory.

NOTHING HERE HAS TOUCHED HARDWARE. There is no camera, no pose model and no
person on the machine this was written on. Every error term below is derived
from assumptions that are labelled as assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import box_goal as BG
import colour_fusion as CF
import gesture_detector as GD
import gesture_vocab as GV
import world_planner as WP

# --------------------------------------------------------------------------
# constants that MIRROR a source, with the source named
# --------------------------------------------------------------------------

# `floor_plane.py` fits a plane to the cloud every scan and levels it to
# z = 0 (CLAUDE.md 12.2, and 22.1 states it again: "the floor plane is fitted
# to z = 0 every scan"). So in the levelled odom frame the floor IS z = 0 and
# there is no second constant to keep in step. It is named rather than written
# as a bare 0.0 so that the one place a future non-flat floor would land is
# obvious.
FLOOR_Z_M = 0.0

# tank_api.RuntimeConfig.arrival_radius, mirrored the way box_inspect mirrors
# it and for the same reason: this module runs on the robot beside the planner
# and must load without the sim package. `verify_fixlists` 30H pins the pair.
ARRIVAL_RADIUS_M = 0.25

# --------------------------------------------------------------------------
# ASSUMPTIONS. None of these is a measurement.
# --------------------------------------------------------------------------

# Shoulder to wrist, in metres, DERIVED from the two anthropometric
# assumptions gesture_vocab declares. Used only in the error derivations.
ARM_LENGTH_M = GV.ARM_OVER_SHOULDER * GV.SHOULDER_WIDTH_M

# Elbow to wrist. ASSUMED to be half the arm, which is the same equal-segment
# assumption gesture_vocab's `RAY_AMBIGUITY_DEG` identity rests on, so the two
# derivations are consistent with each other rather than merely both present.
FOREARM_LENGTH_M = 0.5 * ARM_LENGTH_M

# How far a joint's reconstructed 3-D position is from the real joint.
# ASSUMED at 0.03 m and NOT MEASURED. It is two things added: the pose head
# putting the keypoint a few pixels off the joint, and the depth camera's own
# error, which the D455 quotes at under 2% of range (0.06 m at 3 m). 0.03 m is
# optimistic for the far end of the range and pessimistic for the near end.
# EVERY error number below scales linearly with it, so when somebody measures
# it, they move this one line.
JOINT_POS_ERR_M = 0.03

# Height of the pointing hand above the floor. ASSUMED at 1.2 m for an adult
# pointing down and forward. The GATE does not use this - it uses the hand
# height this module MEASURES from the depth - and it appears only in the
# nominal table and in `MAX_POINT_RANGE_M`.
NOMINAL_HAND_HEIGHT_M = 1.2

# How far off a pointed goal may land and still be a useful instruction.
# A JUDGEMENT between two bounds, and it is labelled as one. The lower bound
# is the tank's own arrival circle, 0.25 m, which is the finest a goal can
# meaningfully be specified at. The upper bound is the size of a room. 1.0 m
# is about the free patch a tank whose pivot sweeps 0.416 m needs, plus its
# arrival circle: "go over there" rather than a survey point. Raising it
# lengthens MAX_POINT_RANGE_M, and `error_budget()` prices the trade.
POINT_TOL_M = 1.0

# --------------------------------------------------------------------------
# the error terms, all DERIVED from the assumptions above
# --------------------------------------------------------------------------


def ray_noise_deg(baseline_m: float,
                  joint_err_m: float = JOINT_POS_ERR_M) -> float:
    """Angular error of a ray between two points that are each `joint_err_m`
    out of place, in degrees.

    Two independent endpoint errors add in quadrature, so the effective
    lateral error is `sqrt(2) * joint_err_m` and the angle is its arctangent
    over the baseline. Halving the baseline doubles this, which is the entire
    reason the shoulder-to-wrist ray is the one used.
    """
    b = float(baseline_m)
    if b <= 0.0:
        return 90.0
    return math.degrees(math.atan2(math.sqrt(2.0) * float(joint_err_m), b))


#: Angular noise on the ray this module actually uses. 4.7 degrees at the
#: assumed 0.52 m arm and 0.03 m joint error.
POINT_ERR_DEG = ray_noise_deg(ARM_LENGTH_M)

#: Angular noise on the elbow-to-wrist cross-check ray. Twice the above,
#: because the baseline is half.
CROSS_ERR_DEG = ray_noise_deg(FOREARM_LENGTH_M)

#: How far apart the two rays can be from NOISE ALONE, both errors added in
#: quadrature. 10.4 degrees, which is why the disagreement gate cannot simply
#: be the 2-D elbow gate's 10 degrees: it would refuse honest arms.
RAY_NOISE_DEG = math.hypot(POINT_ERR_DEG, CROSS_ERR_DEG)

#: The disagreement gate. The bend the 2-D elbow gate already admits
#: (`gesture_vocab.RAY_AMBIGUITY_DEG`, exactly half the allowed bend) plus the
#: noise above, in quadrature. Past it, the 3-D geometry disagrees with the
#: silhouette by more than either can explain, and the two causes are in the
#: header. DERIVED end to end: nothing here is typed twice.
RAY_DISAGREE_MAX_DEG = math.hypot(GV.RAY_AMBIGUITY_DEG, RAY_NOISE_DEG)

#: Total pointing error of the ray used: the bend the vocabulary admits, plus
#: this ray's own noise. About 11 degrees, and it is what `MAX_POINT_RANGE_M`
#: is solved from.
TOTAL_POINT_ERR_DEG = math.hypot(GV.RAY_AMBIGUITY_DEG, POINT_ERR_DEG)


def ground_err_per_deg(hand_height_m: float, ground_range_m: float) -> float:
    """Metres of ground error per DEGREE of ray elevation error.

    `dg/dalpha = (h^2 + g^2) / h`, converted to degrees. Derived in the
    header. It grows with the SQUARE of range, which is why a pointed goal is
    a short-range instruction whatever the camera does.
    """
    h = float(hand_height_m)
    if h <= 0.0:
        return float("inf")
    g = float(ground_range_m)
    return (h * h + g * g) / h * math.radians(1.0)


def max_point_range_m(hand_height_m: float = NOMINAL_HAND_HEIGHT_M,
                      err_deg: float = TOTAL_POINT_ERR_DEG,
                      tol_m: float = POINT_TOL_M) -> float:
    """The furthest a pointed goal is worth believing, in ground metres.

    Solve `(h^2 + g^2) / h * err_rad <= tol` for g:

        g = sqrt(h * tol / err_rad - h^2)

    and return 0.0 when the bracket is negative, which means the error is so
    large that even a spot at the person's feet is outside tolerance.

    At the nominal assumptions this is about 2.2 m. THAT IS THE NUMBER THAT
    DECIDES WHETHER THIS FEATURE IS USABLE, it is short, and it is short
    because of the elevation lever arm and not because of the camera. Raising
    `POINT_TOL_M` or measuring `JOINT_POS_ERR_M` to be smaller than assumed
    are the two ways it moves.
    """
    h = float(hand_height_m)
    e = math.radians(float(err_deg))
    if h <= 0.0 or e <= 0.0:
        return 0.0
    inner = h * float(tol_m) / e - h * h
    return math.sqrt(inner) if inner > 0.0 else 0.0


#: The nominal gate, for the banner and for the docs. The REFUSAL uses the
#: MEASURED hand height instead, because this module unprojects the wrist and
#: therefore knows it.
MAX_POINT_RANGE_M = max_point_range_m()

# --------------------------------------------------------------------------
# depth sampling
# --------------------------------------------------------------------------

# Half-width of the square patch a joint's depth is taken from. 2, so 5x5.
# A wrist is about 0.06 m across; at `gesture_vocab.max_person_range_m` of
# about 5 m with fx 446.8 that is 5.4 px, so a 5x5 patch is still ON the hand
# at the far end of the range gate and is large enough that two dead pixels
# do not decide the answer. Bigger would leave the hand; smaller would be one
# bad pixel away from a wrong ray.
JOINT_PATCH_R = 2

#: The patch has (2r+1)^2 = 25 pixels and at least this many must carry
#: depth. 20%, the same fraction `box_goal.MIN_MEDIAN_PX` works out to on its
#: own window, and low on purpose: a hand is small, dark and often moving,
#: which is exactly when a depth camera drops pixels.
JOINT_MIN_VALID = 5

# refusal reasons, named
R_OK = ""
R_NO_POSE = "no-pose"
R_NOT_POINTING = "not-a-pointing-gesture"
R_LOW_CONF = "low-confidence-keypoints"
R_NO_DEPTH = "no-valid-depth-at-a-joint"
R_DEPTH_STRADDLE = "joint-depth-straddles-two-surfaces"
R_JOINT_RANGE = "joint-outside-the-camera-range"
R_RAY_DISAGREE = "the-two-arm-rays-disagree"
R_NOT_DESCENDING = "ray-does-not-descend-to-the-floor"
R_TOO_FAR = "pointed-past-the-usable-range"
R_AT_TANK = "pointed-at-the-tank"
R_GEOFENCE = "outside-the-geofence"
R_NO_MAP = "no-map-to-check-against"
R_INSIDE_OBSTACLE = "pointed-inside-an-obstacle"
R_UNROUTABLE = "no-route-to-the-pointed-spot"

REASONS = (R_NO_POSE, R_NOT_POINTING, R_LOW_CONF, R_NO_DEPTH,
           R_DEPTH_STRADDLE, R_JOINT_RANGE, R_RAY_DISAGREE, R_NOT_DESCENDING,
           R_TOO_FAR, R_AT_TANK, R_GEOFENCE, R_NO_MAP, R_INSIDE_OBSTACLE,
           R_UNROUTABLE)


@dataclass(frozen=True)
class JointDepth:
    """What one joint's depth patch says, and whether to believe it."""

    ok: bool
    name: str = ""
    reason: str = R_OK
    detail: str = ""
    median_m: float = float("nan")
    span_m: float = 0.0
    n_valid: int = 0
    n_window: int = 0


def sample_joint_depth(depth_m: np.ndarray, u: float, v: float, *,
                       name: str = "joint",
                       r: int = JOINT_PATCH_R,
                       min_valid: int = JOINT_MIN_VALID,
                       min_range_m: float = CF.MIN_RANGE_M,
                       max_range_m: float = CF.MAX_RANGE_M) -> JointDepth:
    """The MEDIAN depth in a small patch around a keypoint, or a refusal.

    The median and not the centre pixel: a single pixel on a hand is a hole
    or a spike often enough to matter, and the failure is not a crash but a
    joint placed metres away, which produces a confident ray to nowhere.

    THE SPAN TEST IS THE ONE THAT EARNS ITS PLACE. A 5x5 patch on a compact
    body part cannot legitimately span more depth than
    `box_goal.depth_tol_m(median)`, the same affine "these two depths are one
    surface" tolerance the occlusion test uses. When it does, the patch has
    caught the wall behind the hand, and the answer must be a refusal rather
    than a median sitting somewhere between the two. It is max minus min
    rather than a percentile because on 25 samples a percentile is a
    percentile of almost nothing.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"depth must be (H, W), got {d.shape}")
    h, w = d.shape
    c0 = max(0, int(math.floor(u)) - int(r))
    c1 = min(w, int(math.floor(u)) + int(r) + 1)
    r0 = max(0, int(math.floor(v)) - int(r))
    r1 = min(h, int(math.floor(v)) + int(r) + 1)
    if c1 <= c0 or r1 <= r0:
        return JointDepth(False, name, R_NO_DEPTH,
                          f"{name} at ({u:.0f}, {v:.0f}) is outside the "
                          f"{w}x{h} depth image")
    win = d[r0:r1, c0:c1]
    n_window = int(win.size)
    good = win[np.isfinite(win) & (win > 0.0)]
    if good.size < int(min_valid):
        return JointDepth(False, name, R_NO_DEPTH,
                          f"{good.size} of {n_window} px around {name} carry "
                          f"depth, under {int(min_valid)}. A dark sleeve, a "
                          f"moving hand, or no depth at all",
                          n_valid=int(good.size), n_window=n_window)
    med = float(np.median(good))
    span = float(good.max() - good.min())
    if med < float(min_range_m):
        return JointDepth(False, name, R_JOINT_RANGE,
                          f"{name} at {med:.2f} m is inside the camera's "
                          f"{float(min_range_m):.2f} m minimum",
                          median_m=med, span_m=span, n_valid=int(good.size),
                          n_window=n_window)
    if med > float(max_range_m):
        return JointDepth(False, name, R_JOINT_RANGE,
                          f"{name} at {med:.2f} m is past the "
                          f"{float(max_range_m):.2f} m this camera is trusted "
                          f"about geometry to",
                          median_m=med, span_m=span, n_valid=int(good.size),
                          n_window=n_window)
    tol = BG.depth_tol_m(med)
    if span > tol:
        return JointDepth(False, name, R_DEPTH_STRADDLE,
                          f"the patch around {name} spans {span:.2f} m, past "
                          f"the {tol:.2f} m that counts as one surface at "
                          f"{med:.2f} m. It has caught something behind the "
                          f"joint",
                          median_m=med, span_m=span, n_valid=int(good.size),
                          n_window=n_window)
    return JointDepth(True, name, R_OK, "", median_m=med, span_m=span,
                      n_valid=int(good.size), n_window=n_window)


def unproject_pixel(intr: CF.Intrinsics, u: float, v: float, z: float,
                    coeffs: Optional[Sequence[float]] = None) -> np.ndarray:
    """One pixel plus a depth -> a point in the camera OPTICAL frame.

    Optical convention, `colour_fusion`'s, stated there: +X right, +Y DOWN,
    +Z forward along the view. With `coeffs` None this is the EXACT inverse of
    `colour_fusion.Intrinsics.project`, and that is the property
    `tests/test_point_to_go.py` group 1 asserts rather than re-deriving the
    arithmetic. It is the single-point form of `box_goal.unproject`, which
    takes a window; the test pins the two equal on a shared pixel so this
    cannot become a second, divergent copy.
    """
    xn = (float(u) - intr.ppx) / intr.fx
    yn = (float(v) - intr.ppy) / intr.fy
    if coeffs is not None:
        ax = np.array([xn], dtype=np.float64)
        ay = np.array([yn], dtype=np.float64)
        ux, uy = BG.undistort_normalised(ax, ay, coeffs)
        xn, yn = float(ux[0]), float(uy[0])
    return np.array([xn * float(z), yn * float(z), float(z)],
                    dtype=np.float64)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two 3-D vectors, in degrees. NaN if either is zero."""
    u = np.asarray(a, dtype=np.float64)
    v = np.asarray(b, dtype=np.float64)
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu <= 0.0 or nv <= 0.0:
        return float("nan")
    c = float(np.dot(u, v)) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# --------------------------------------------------------------------------
# the answer
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PointGoal:
    """A place on the floor, or a named reason there is not one.

    `ok` is the only thing a caller may act on. Everything else is evidence,
    and it is present whether the answer was yes or no, because a refusal
    with no numbers behind it is not actionable (CLAUDE.md 20.1b).
    """

    ok: bool = False
    reason: str = R_NO_POSE
    detail: str = ""
    side: str = ""
    xy: Optional[Tuple[float, float]] = None
    hand_xyz: Optional[Tuple[float, float, float]] = None
    ground_range_m: float = float("nan")     # hand to goal, along the floor
    range_limit_m: float = float("nan")      # what it was allowed to be
    descent_deg: float = float("nan")        # below horizontal, + is down
    azimuth_deg: float = float("nan")        # of the ray in odom, CCW from +X
    disagree_deg: float = float("nan")       # the two arm rays
    geodesic_m: float = float("nan")
    nudge_m: float = float("nan")
    joints: Dict[str, JointDepth] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        def _r(v, n=3):
            return None if v is None or not np.isfinite(v) else round(float(v), n)
        return {"ok": self.ok, "reason": self.reason, "detail": self.detail,
                "side": self.side,
                "xy": None if self.xy is None
                else [round(float(self.xy[0]), 3), round(float(self.xy[1]), 3)],
                "hand_xyz": None if self.hand_xyz is None
                else [round(float(v), 3) for v in self.hand_xyz],
                "ground_range_m": _r(self.ground_range_m, 2),
                "range_limit_m": _r(self.range_limit_m, 2),
                "descent_deg": _r(self.descent_deg, 1),
                "azimuth_deg": _r(self.azimuth_deg, 1),
                "disagree_deg": _r(self.disagree_deg, 1),
                "geodesic_m": _r(self.geodesic_m, 2),
                "nudge_m": _r(self.nudge_m, 3),
                "joints": {k: {"ok": v.ok, "reason": v.reason,
                               "median_m": _r(v.median_m, 3),
                               "span_m": _r(v.span_m, 3),
                               "n_valid": v.n_valid}
                           for k, v in self.joints.items()}}


def _no(reason: str, detail: str, **kw) -> PointGoal:
    return PointGoal(ok=False, reason=reason, detail=detail, **kw)


def point_goal(pose: Optional[GD.PoseDetection], side: str,
               depth_m: np.ndarray, intr: CF.Intrinsics,
               pose_xy_yaw: Tuple[float, float, float], *,
               mount: Optional[CF.CameraMount] = None,
               pan_left_deg: float = 0.0,
               tilt_down_deg: float = 0.0,
               world: Any = None,
               geofence: Any = None,
               through_unknown: bool = True,
               coeffs: Optional[Sequence[float]] = None,
               kp_conf_min: float = GD.KP_CONF_MIN,
               tol_m: float = POINT_TOL_M) -> PointGoal:
    """Where the `side` arm is pointing, on the floor, in odom. Pure.

    `pose_xy_yaw` is the CHASSIS ROTATION CENTRE, the same `(x, y, yaw)`
    `control_node_v3` steers on, and it must be the RAW pose rather than the
    led one for the identical reason `colour_fusion` gives: the depth was
    measured where the camera actually was, and the lead is a prediction for
    steering.

    `world` is a `world_map.WorldMap`. It is OPTIONAL in the signature and
    REQUIRED in fact: with no map this returns `R_NO_MAP` rather than a goal,
    because a pointed goal that was never checked against the room is exactly
    the thing that must not be driven at.

    The order of the refusals is cheapest and most informative first, which is
    `box_inspect._judge`'s and `box_goal.summarise_depth`'s rule:

        no pose / wrong side          nothing to measure
        low-confidence keypoints      NAMED
        no depth at a joint           NAMED, with how many pixels carried it
        joint depth straddles         NAMED, with the span and the tolerance
        joint outside camera range    NAMED
        the two arm rays disagree     with BOTH bearings and the gate
        the ray does not descend      it never reaches the floor
        pointed past the usable range with the limit for THIS hand height
        pointed at the tank           it is already there
        outside the geofence
        no map
        inside an obstacle            with how far a nudge would have been
        no route
    """
    if pose is None:
        return _no(R_NO_POSE, "no person in this frame")
    if side not in GD.ARM_KEYPOINTS:
        return _no(R_NOT_POINTING,
                   f"side must be one of {tuple(GD.ARM_KEYPOINTS)}, "
                   f"got {side!r}")
    ksh, kel, kwr = GD.ARM_KEYPOINTS[side]
    miss = pose.missing(ksh, kel, kwr, min_conf=kp_conf_min)
    if miss:
        return _no(R_LOW_CONF,
                   f"{', '.join(miss)} under confidence {kp_conf_min:.2f}; "
                   f"the ray needs all three joints of the {side} arm",
                   side=side)

    mount = mount if mount is not None else CF.CameraMount()

    joints: Dict[str, JointDepth] = {}
    p_cam: Dict[str, np.ndarray] = {}
    for key, k in (("shoulder", ksh), ("elbow", kel), ("wrist", kwr)):
        u, v = pose.point(k)
        jd = sample_joint_depth(depth_m, float(u), float(v),
                                name=f"{side} {key}")
        joints[key] = jd
        if not jd.ok:
            return _no(jd.reason, jd.detail, side=side, joints=joints)
        p_cam[key] = unproject_pixel(intr, float(u), float(v), jd.median_m,
                                     coeffs)

    ray_sw = p_cam["wrist"] - p_cam["shoulder"]
    ray_ew = p_cam["wrist"] - p_cam["elbow"]
    disagree = angle_between_deg(ray_sw, ray_ew)

    R, t = CF.camera_to_odom(pose_xy_yaw, mount, pan_left_deg, tilt_down_deg)
    hand = R @ p_cam["wrist"] + t
    d_sw = R @ ray_sw
    d_ew = R @ ray_ew
    n_sw = float(np.linalg.norm(d_sw))
    if n_sw <= 0.0:
        return _no(R_RAY_DISAGREE,
                   "the shoulder and the wrist unprojected to the same point, "
                   "so the arm has no direction", side=side, joints=joints,
                   disagree_deg=disagree,
                   hand_xyz=(float(hand[0]), float(hand[1]), float(hand[2])))
    d = d_sw / n_sw
    azim = math.degrees(math.atan2(float(d[1]), float(d[0])))
    descent = math.degrees(math.asin(max(-1.0, min(1.0, -float(d[2])))))
    common: Dict[str, Any] = {
        "side": side, "joints": joints, "disagree_deg": disagree,
        "azimuth_deg": azim, "descent_deg": descent,
        "hand_xyz": (float(hand[0]), float(hand[1]), float(hand[2]))}

    # -- the cross-check. Reported, never averaged in. ----------------------
    if not np.isfinite(disagree) or disagree > RAY_DISAGREE_MAX_DEG:
        a_ew = (math.degrees(math.atan2(float(d_ew[1]), float(d_ew[0])))
                if float(np.linalg.norm(d_ew)) > 0.0 else float("nan"))
        return _no(R_RAY_DISAGREE,
                   f"shoulder-to-wrist bears {azim:+.0f} deg and "
                   f"elbow-to-wrist bears {a_ew:+.0f} deg, {disagree:.0f} deg "
                   f"apart, past the {RAY_DISAGREE_MAX_DEG:.0f} deg gate. "
                   f"Either the arm is bent in a direction the image cannot "
                   f"see, or the depth at one of the three joints is wrong. "
                   f"Averaging them would produce a confident wrong ray",
                   **common)

    # -- the floor, which is the only new geometry in this file -------------
    if float(d[2]) >= 0.0:
        return _no(R_NOT_DESCENDING,
                   f"the ray rises at {-descent:.0f} deg above horizontal, so "
                   f"it never meets the floor. Point downward at the spot",
                   **common)
    if float(hand[2]) <= FLOOR_Z_M:
        return _no(R_NOT_DESCENDING,
                   f"the hand unprojected to z = {float(hand[2]):+.2f} m, at "
                   f"or below the floor, so there is nothing to descend to. "
                   f"The camera extrinsics or the depth are wrong", **common)
    s = (FLOOR_Z_M - float(hand[2])) / float(d[2])
    gx = float(hand[0]) + s * float(d[0])
    gy = float(hand[1]) + s * float(d[1])
    ground = math.hypot(gx - float(hand[0]), gy - float(hand[1]))
    limit = max_point_range_m(float(hand[2]), TOTAL_POINT_ERR_DEG,
                              float(tol_m))
    common["ground_range_m"] = ground
    common["range_limit_m"] = limit

    if ground > limit:
        per_deg = ground_err_per_deg(float(hand[2]), ground)
        return _no(R_TOO_FAR,
                   f"the ray meets the floor {ground:.1f} m from the hand, "
                   f"past the {limit:.1f} m limit for a hand "
                   f"{float(hand[2]):.2f} m up. There, one degree of pointing "
                   f"error is {per_deg:.2f} m of goal error and the budget is "
                   f"{TOTAL_POINT_ERR_DEG:.0f} deg. Point closer", **common)

    tank = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]))
    if math.hypot(gx - tank[0], gy - tank[1]) < ARRIVAL_RADIUS_M:
        return _no(R_AT_TANK,
                   f"the pointed spot is inside the tank's own "
                   f"{ARRIVAL_RADIUS_M:.2f} m arrival circle. It is already "
                   f"there", xy=(gx, gy), **common)

    if geofence is not None and getattr(geofence, "type", "none") != "none" \
            and not geofence.contains(gx, gy):
        return _no(R_GEOFENCE,
                   f"({gx:.2f}, {gy:.2f}) is outside the geofence",
                   xy=(gx, gy), **common)

    if world is None:
        return _no(R_NO_MAP,
                   "there is no map to check the pointed spot against, and a "
                   "goal that was never checked must not be driven at",
                   xy=(gx, gy), **common)

    rf, why = WP.build_route(world, (gx, gy), geofence=geofence,
                             through_unknown=through_unknown)
    if rf is None:
        return _no(R_UNROUTABLE, f"the planner refused ({gx:.2f}, {gy:.2f}): "
                                 f"{why}", xy=(gx, gy), **common)
    if rf.nudged:
        moved = math.hypot(rf.goal_cell_xy[0] - gx, rf.goal_cell_xy[1] - gy)
        return _no(R_INSIDE_OBSTACLE,
                   f"({gx:.2f}, {gy:.2f}) is inside an obstacle or its "
                   f"inflation. The planner would have moved it "
                   f"{moved * 100:.0f} mm to ({rf.goal_cell_xy[0]:.2f}, "
                   f"{rf.goal_cell_xy[1]:.2f}); a POINTED goal is not moved, "
                   f"it is refused", xy=(gx, gy), nudge_m=moved, **common)
    plan = WP.route_from(rf, tank)
    if not plan.ok:
        return _no(R_UNROUTABLE,
                   f"no route from ({tank[0]:.2f}, {tank[1]:.2f}) to "
                   f"({gx:.2f}, {gy:.2f}): {plan.reason}",
                   xy=(gx, gy), **common)

    return PointGoal(ok=True, reason=R_OK,
                     detail=f"{ground:.2f} m from the hand at {descent:.0f} "
                            f"deg down, {plan.geodesic_m:.2f} m to drive",
                     xy=(gx, gy), nudge_m=0.0,
                     geodesic_m=float(plan.geodesic_m), **common)


# --------------------------------------------------------------------------
# the budget, computed rather than remembered
# --------------------------------------------------------------------------

def error_budget(hand_height_m: float = NOMINAL_HAND_HEIGHT_M,
                 ranges_m: Sequence[float] = (2.0, 4.0, 8.0),
                 err_deg: Sequence[float] = (1.0, 2.0, 5.0),
                 ) -> List[Dict[str, float]]:
    """How many metres of goal error a given pointing error costs.

    One row per (ground range, angular error). `elev_m` is the along-the-ray
    ground error from an elevation error, `lat_m` the sideways error from the
    same angle in azimuth, and `total_m` the two in quadrature. The two
    columns are what makes the table worth printing: elevation dominates
    everywhere - 2.3x at 2 m growing to 6.8x at 8 m - so a system that improves
    azimuth accuracy has improved almost nothing.
    """
    rows: List[Dict[str, float]] = []
    for g in ranges_m:
        per_deg = ground_err_per_deg(hand_height_m, g)
        for e in err_deg:
            elev = per_deg * float(e)
            lat = float(g) * math.radians(float(e))
            rows.append({"range_m": float(g), "err_deg": float(e),
                         "elev_m": elev, "lat_m": lat,
                         "total_m": math.hypot(elev, lat)})
    return rows


def format_budget(rows: Sequence[Dict[str, float]],
                  hand_height_m: float = NOMINAL_HAND_HEIGHT_M) -> str:
    """The table as text, for a test to print and a bench script to show."""
    out = [f"  pointing error budget, hand {hand_height_m:.2f} m above the "
           f"floor",
           f"  ray error budget {TOTAL_POINT_ERR_DEG:.1f} deg "
           f"(bend {GV.RAY_AMBIGUITY_DEG:.1f} + noise {POINT_ERR_DEG:.1f}), "
           f"tolerance {POINT_TOL_M:.2f} m, limit "
           f"{max_point_range_m(hand_height_m):.2f} m",
           "  range_m  err_deg   elev_m    lat_m  total_m",
           "  -------  -------  -------  -------  -------"]
    for r in rows:
        out.append(f"  {r['range_m']:7.1f}  {r['err_deg']:7.1f}  "
                   f"{r['elev_m']:7.3f}  {r['lat_m']:7.3f}  "
                   f"{r['total_m']:7.3f}")
    return "\n".join(out)


__all__ = ["ARM_LENGTH_M", "ARRIVAL_RADIUS_M", "CROSS_ERR_DEG",
           "FLOOR_Z_M", "FOREARM_LENGTH_M", "JOINT_MIN_VALID",
           "JOINT_PATCH_R", "JOINT_POS_ERR_M", "JointDepth",
           "MAX_POINT_RANGE_M", "NOMINAL_HAND_HEIGHT_M", "POINT_ERR_DEG",
           "POINT_TOL_M", "PointGoal", "RAY_DISAGREE_MAX_DEG",
           "RAY_NOISE_DEG", "REASONS", "R_AT_TANK", "R_DEPTH_STRADDLE",
           "R_GEOFENCE", "R_INSIDE_OBSTACLE", "R_JOINT_RANGE", "R_LOW_CONF",
           "R_NOT_DESCENDING", "R_NOT_POINTING", "R_NO_DEPTH", "R_NO_MAP",
           "R_NO_POSE", "R_OK", "R_RAY_DISAGREE", "R_TOO_FAR", "R_UNROUTABLE",
           "TOTAL_POINT_ERR_DEG", "angle_between_deg", "error_budget",
           "format_budget", "ground_err_per_deg", "max_point_range_m",
           "point_goal", "ray_noise_deg", "sample_joint_depth",
           "unproject_pixel"]
