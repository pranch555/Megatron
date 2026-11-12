"""gesture_vocab.py - keypoints to a command, by a handful of angles.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gesture_vocab.py

WHAT THIS IS. Five commands, each one rule, each rule a comparison between two
distances or an angle at a joint. `classify()` is pure: 17 keypoints in, a
`GestureReading` out. `GestureTracker` is the part with a memory, and it holds
the dwell and the release. Neither opens anything, neither reads a clock: time
arrives as `t` on the same node clock every duration in this repo is a
difference of (CLAUDE.md 15.4 and 20.23, the two-clock bug, twice).

WHY NOT A LEARNED CLASSIFIER. Three reasons, in order.

  1  Every threshold below carries its derivation, so it can be CHECKED
     rather than trusted. CLAUDE.md 13.6b is the whole argument: a bare
     constant can only be trusted, a constant with its derivation beside it
     can be checked, and checking is what caught three defects in one pass.
  2  A refusal names the rule and the measurement that failed it. A learned
     classifier returns a probability, and "0.41" does not tell an operator
     to lift their arm higher.
  3  It needs no second training run, no second dataset, and no second set of
     weights to keep in step with a checkpoint.

THE COMMAND SURFACE STEERS A 1.4 kg TRACKED VEHICLE. That is why STOP is
first in the ladder, why it is the only gesture made with both arms doing the
same thing, why it needs the fewest keypoints, and why it is the only rule
here that requires no angle at all - it is the sign of a subtraction, twice.

-- THE VOCABULARY -------------------------------------------------------

Every measurement is in units of SHOULDER WIDTH, the distance between the two
shoulder keypoints in pixels. That is the one length in the image that scales
exactly like everything else on the person as they walk toward the camera, so
a threshold expressed in it is range independent by construction and no rule
below needs to know how far away anybody is.

Image `y` grows DOWNWARD, so "the wrist is above the shoulder" is
`wrist_y < shoulder_y`. Every sign in this file is written out for that
reason.

    command          left arm                     right arm
    ---------------------------------------------------------------------
    STOP             wrist clearly ABOVE          wrist clearly ABOVE
    SCAN_AND_STORE   straight, OUT, wrist LEVEL   straight, OUT, LEVEL
    FOLLOW           wrist clearly ABOVE          wrist clearly BELOW, not OUT
                     (or the mirror image)
    POINT_TO_GO      straight, OUT, not ABOVE     clearly BELOW, not OUT
                     (or the mirror image)
    LOCK             bent, wrist INBOARD at the   clearly BELOW, not OUT,
                     chest ("this is me")         not INBOARD
                     (or the mirror image)
    NONE             anything else

LOCK is not a driving command. It tells the camera WHO to watch: the vision
node points the gimbal at whoever made it and keeps it there while the AMR
drives (`person_lock`, `gimbal_tracker`). It is the only sign whose wrist
crosses INBOARD of its own shoulder, which is what keeps it apart from the
other four by construction rather than by ladder order.

-- THE DEAD BAND IS THE HYSTERESIS, AND IT IS GEOMETRIC -----------------

A wrist is ABOVE only when it clears the shoulder by `RAISE_FRAC` shoulder
widths, and BELOW only when it drops by the same margin. Between the two it is
LEVEL and is neither. That matters because raising both arms is how you make
STOP, and one arm always gets there first: without the dead band the pose
would pass through "one up, one down" - which is FOLLOW - on the way. With it,
the second arm spends the crossing in the band, the pose reads NONE, and the
FOLLOW dwell is broken before it can fire. The dwell in `GestureTracker` is
the second defence; this one is the first, and it costs nothing.

-- WHAT THIS CANNOT DO, STATED RATHER THAN DISCOVERED --------------------

An arm pointed straight AT the camera, or straight away from it, is
foreshortened to almost nothing in the image and is indistinguishable from a
bent arm held against the body. `POINT_TO_GO` therefore requires the wrist to
be laterally OUTBOARD of the shoulder, which refuses exactly that case. It is
the honest refusal rather than a limitation being hidden: `point_to_go.py`
would build a ray along the optical axis from it, where a degree of angular
error is metres of goal error.

Nothing here has been run against a real person. Every threshold is derived
from stated anthropometry and a stated keypoint jitter, both labelled as
assumptions, and NONE of them is a measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

import gesture_detector as GD

# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

C_NONE = "NONE"
C_STOP = "STOP"
C_FOLLOW = "FOLLOW"
C_SCAN_AND_STORE = "SCAN_AND_STORE"
C_POINT_TO_GO = "POINT_TO_GO"
C_LOCK = "LOCK"

COMMANDS = (C_NONE, C_STOP, C_FOLLOW, C_SCAN_AND_STORE, C_POINT_TO_GO,
            C_LOCK)

# THE LADDER. STOP is first and it is not a style choice: a command surface
# that steers a tracked vehicle needs its abort to be the most reliable thing
# in it, so the abort is tested before anything else can claim the frame.
#
# After STOP the two-armed gestures come before the one-armed ones, because
# they carry more constraints: an ambiguous frame should resolve to the more
# deliberate pose. POINT_TO_GO is last because it is the only command that
# sends the tank to an arbitrary place, so it should be the hardest to fire by
# accident.
#
# The four rules below are also MUTUALLY EXCLUSIVE by construction, and
# `tests/test_gesture_vocab.py` group 5 asserts that on the four canonical
# poses. The order therefore expresses intent and is not load bearing for
# those four - it is load bearing for everything in between them.
#
# LOCK is last and its place does not matter: it is the only rule with a wrist
# INBOARD of its shoulder, and no other rule accepts that, so it cannot share a
# frame with any of them. Group 5 of the test sweeps that claim rather than
# trusting this sentence.
LADDER = (C_STOP, C_SCAN_AND_STORE, C_FOLLOW, C_POINT_TO_GO, C_LOCK)

# refusal reasons, named so a log says WHY rather than "no gesture"
R_OK = ""
R_NO_PERSON = "no-person"
R_LOW_CONF = "low-confidence-keypoints"
R_OFF_FRAME = "keypoints-outside-the-frame"
R_TOO_FAR = "person-too-far"
R_DEGENERATE = "degenerate-skeleton"
R_TILTED = "shoulder-line-is-not-horizontal"
R_NO_RULE = "no-rule-matched"

REASONS = (R_NO_PERSON, R_LOW_CONF, R_OFF_FRAME, R_TOO_FAR, R_DEGENERATE,
           R_TILTED, R_NO_RULE)


# --------------------------------------------------------------------------
# ASSUMED anthropometry. Neither of these is a measurement.
# --------------------------------------------------------------------------

# Adult mean biacromial (shoulder to shoulder) breadth. ASSUMED at 0.40 m,
# which is the middle of the usual 0.36 to 0.44 m adult range. It is used for
# exactly one thing - turning shoulder pixels into a range estimate for the
# range gate and for the log - so a person 10% narrower than this reads 10%
# further away than they are, and the gate moves by the same 10%. No rule's
# ANSWER depends on it, because every rule is a ratio of two lengths measured
# on the same person in the same frame.
SHOULDER_WIDTH_M = 0.40

# Shoulder-to-wrist length as a multiple of shoulder width. ASSUMED at 1.30,
# from an adult arm of about 0.52 m against the 0.40 m above. It is used only
# in the derivations written beside `POINT_LATERAL_FRAC`, never in the code.
ARM_OVER_SHOULDER = 1.30

# Per-keypoint positional jitter of the pose head, frame to frame, on a
# stationary person. ASSUMED at 3 px and NOT MEASURED here - nothing in this
# repository has ever run a pose model. It sets the range gate below, so when
# somebody finally measures it, `MIN_SHOULDER_PX` and `MAX_PERSON_RANGE_M`
# both move with it and nothing else does.
KP_JITTER_PX = 3.0

# How many jitters a threshold must clear to be a decision rather than a coin
# flip. 3 sigma if the jitter above is read as a standard deviation.
JITTER_MARGIN = 3.0


# --------------------------------------------------------------------------
# the thresholds, each derived
# --------------------------------------------------------------------------

# How far a wrist must clear its shoulder, in shoulder widths, to count as
# ABOVE or BELOW. Between the two it is LEVEL - see the header for why that
# band is the first line of defence and not a rounding allowance.
#
# 0.25 shoulder widths is 0.10 m on the assumed 0.40 m shoulder. The lower
# bound on it is jitter: at the range gate below it is exactly
# JITTER_MARGIN x KP_JITTER_PX by construction. The upper bound is the pose
# itself: a raised arm puts the wrist about one shoulder width above the
# shoulder, so 0.25 leaves three quarters of the available travel as margin.
RAISE_FRAC = 0.25

# How far OUTBOARD of its own shoulder a wrist must be, in shoulder widths,
# for the arm to count as extended to the side.
#
# THE DERIVATION IS AN ARM ELEVATION. With the assumed arm length of
# ARM_OVER_SHOULDER shoulder widths, a wrist 0.60 shoulder widths outboard is
# an arm lifted asin(0.60 / 1.30) = 27.5 degrees out of the hanging-at-rest
# direction. That is the number this threshold actually means, and it sits
# between two bounds: at rest the hand hangs 0.12 to 0.25 shoulder widths
# outboard because arms splay slightly, and an arm out at 45 degrees puts it
# at 1.30 x sin(45) = 0.92. 0.60 is roughly the midpoint of 0.25 and 0.92,
# with room at both ends.
POINT_LATERAL_FRAC = 0.60

# How straight the arm must be at the elbow, in degrees, for its direction to
# mean anything. 180 is a straight arm.
#
# THE DERIVATION IS THE RAY AMBIGUITY IT BUYS, and it is exact. Let the upper
# arm be `u = elbow - shoulder` and the forearm `v = wrist - elbow`, with the
# arm bent by `beta = 180 - elbow_angle`. The two candidate pointing rays are
# `u + v` (shoulder to wrist) and `v` (elbow to wrist), and
#
#     tan(phi) = |u| sin(beta) / (|v| + |u| cos(beta))
#
# which for |u| = |v| reduces exactly to `phi = beta / 2`. Upper arm and
# forearm-plus-hand are close to equal in an adult, so a gate at 160 degrees
# caps the disagreement between the two rays at 10 degrees.
#
# 10 degrees is chosen to be comparable to `point_to_go.POINT_ERR_DEG`, the
# noise term, so neither error source dominates the other. It is not free:
# `point_to_go.error_budget()` prices what 10 degrees costs in metres, and
# that table is why `point_to_go.MAX_POINT_RANGE_M` is as short as it is.
POINT_MIN_ELBOW_DEG = 160.0

#: The exact ray disagreement the elbow gate admits, from the identity above.
#: `point_to_go` imports THIS rather than typing 10.0, so the two cannot
#: drift apart.
RAY_AMBIGUITY_DEG = 0.5 * (180.0 - POINT_MIN_ELBOW_DEG)

# -- LOCK: a hand flat on the chest, "this is me" ----------------------------
#
# How far INBOARD of its own shoulder the acting wrist must be, in shoulder
# widths. ASSUMED geometry, like everything above: a hand on the sternum sits
# about 0.5 shoulder widths in from its own shoulder, and one on the opposite
# side of the chest about 0.75. 0.35 accepts both. The bound below is the
# resting hand, which hangs 0.12 to 0.25 OUTBOARD (see POINT_LATERAL_FRAC), so
# the gap from rest to the gate is at least 0.47 shoulder widths against the
# 0.25 that JITTER_MARGIN jitters cost at the range gate. A hand on the near
# side of the chest (about 0.25 in) does NOT count, on purpose: it is too close
# to a hand brushing the body.
LOCK_INBOARD_FRAC = 0.35

# How far BELOW the shoulder line the acting wrist may be, in shoulder widths.
# ASSUMED: shoulder to navel is about 1.0 shoulder width on an adult (0.4 m on
# the assumed 0.40 m shoulder). Past it the hand is on the belly or the belt,
# which is where hands rest, so it is refused. The top of the band is "not
# ABOVE" (RAISE_FRAC), which is what keeps LOCK apart from FOLLOW and STOP.
LOCK_DROP_MAX_FRAC = 1.00

# The acting elbow must be BENT at least this much, in degrees, interior angle.
# A wrist cannot reach inboard of its own shoulder at chest height with a
# straight arm unless the arm points across the body at the camera, which is
# foreshortened and unreadable (the same case POINT_TO_GO refuses). 120 leaves
# a hand on the chest, typically 50 to 100 degrees, well inside the gate.
LOCK_MAX_ELBOW_DEG = 120.0


# --------------------------------------------------------------------------
# the range gate
# --------------------------------------------------------------------------

# Nominal horizontal field of view, used ONLY when a caller does not pass the
# camera's own `fx`. MIRRORS `sim/camera_sim.HFOV_DEG` and the value
# `pi_camera_node.FakeSource` builds its intrinsics from; `verify_fixlists`
# 30H pins the trio.
#
# MEASURED 2026-09-07, no longer a spec figure: 88.97 deg is this D455's own
# depth HFOV at 848x480 (fx 431.717, serial 313522303117). The old 87.0 was
# the spec sheet. Passing the real `fx` from the frame header is still
# strictly better and is what `classify`'s docstring asks for - this is the
# fallback for callers that have no header.
NOMINAL_HFOV_DEG = 88.97

# The smallest shoulder separation, in pixels, at which the RAISE_FRAC
# threshold is still a decision. DERIVED: the margin in pixels is
# RAISE_FRAC x shoulder_px, and it has to clear JITTER_MARGIN jitters, so
#
#     shoulder_px >= JITTER_MARGIN * KP_JITTER_PX / RAISE_FRAC = 36 px
#
# Everything on the right hand side is an assumption declared above, so this
# is 36 px because of those assumptions and for no other reason.
MIN_SHOULDER_PX = JITTER_MARGIN * KP_JITTER_PX / RAISE_FRAC


def nominal_fx(width_px: int, hfov_deg: float = NOMINAL_HFOV_DEG) -> float:
    """Focal length in pixels from a frame width and a field of view.

    The same expression `sim/camera_sim` and `pi_camera_node` both use:
    `fx = (w / 2) / tan(hfov / 2)`. At 848 px and 87 degrees it is 446.8.
    """
    return (float(width_px) / 2.0) / math.tan(math.radians(float(hfov_deg)) / 2.0)


def range_from_shoulders(shoulder_px: float, fx: float) -> float:
    """Rough range to the person, in metres, from their apparent shoulders.

    `Z = fx * SHOULDER_WIDTH_M / shoulder_px`, the pinhole relation, with the
    ASSUMED shoulder width. It is an estimate for the gate and for the log and
    nothing steers on it: `point_to_go` reads the depth camera, which measures
    range instead of assuming a person's build.
    """
    s = float(shoulder_px)
    if s <= 0.0:
        return float("inf")
    return float(fx) * SHOULDER_WIDTH_M / s


def max_person_range_m(fx: float) -> float:
    """The far end of the gate, for this camera. DERIVED from MIN_SHOULDER_PX.

    At 848 px and the nominal 87 degree field of view this is 4.97 m. Past it
    the RAISE_FRAC margin is under three keypoint jitters and the vocabulary
    would be reading noise, so `classify` refuses by name instead.
    """
    return range_from_shoulders(MIN_SHOULDER_PX, fx)


# --------------------------------------------------------------------------
# dwell and release
# --------------------------------------------------------------------------

# The rate the gesture pipeline runs at. MIRRORS `camera_client.DEFAULT_FUSE_HZ`
# (5.0), which is the cadence the camera worker already fuses frames at and
# therefore the cadence a gesture reading arrives at. It is mirrored rather
# than imported because this module must load on a machine with no pyzmq and
# no camera, exactly as `box_inspect` mirrors its four constants; the pair is
# pinned in `verify_fixlists` 30H.
PIPELINE_HZ = 5.0

# A gesture has to survive this many consecutive readings before it fires.
# FOUR, and the reason is that a per-frame classifier driving a vehicle will
# fire on a hand passing through a pose by accident. One frame is obviously
# not enough. Two is not either: the pose head's errors are correlated frame
# to frame, so a person mid-stride can present the same wrong silhouette for
# two readings in a row. Four spans 0.8 s at PIPELINE_HZ, which is longer than
# any transient a walking person produces and short enough that an operator
# does not conclude it is broken. The FRAME COUNT is the derived quantity;
# the seconds follow from the pipeline rate.
#
# READ IT AS FRAME INTERVALS. A gesture first classified at frame k has been
# held for `DWELL_FRAMES` intervals at frame `k + DWELL_FRAMES`, so at the
# nominal rate it fires on the (DWELL_FRAMES + 1)th consecutive reading. The
# comparison is `>=` on the elapsed seconds, not a count of frames, because
# readings do not arrive on a metronome and a host running at 4.2 Hz must
# wait the same 0.8 s rather than the same four calls.
DWELL_FRAMES = 4
GESTURE_DWELL_S = DWELL_FRAMES / PIPELINE_HZ

# STOP gets a shorter dwell, and the asymmetry is deliberate: a false STOP
# costs a stopped tank, a false FOLLOW costs a moving one. It is NOT one
# frame. CLAUDE.md 16.12: "a safety check that false-alarms is worse than no
# check, because people learn to ignore it", so a single bad reading must not
# be able to fire the abort either.
STOP_DWELL_FRAMES = 2
STOP_DWELL_S = STOP_DWELL_FRAMES / PIPELINE_HZ

# After a command fires it is LATCHED, and it cannot fire again until this
# many consecutive readings of something else have gone by. Same count as the
# STOP dwell and for the mirror-image reason: one noisy frame must not count
# as a release, or a classifier flickering on the edge of a threshold
# re-fires the same command over and over.
RELEASE_FRAMES = 2
RELEASE_S = RELEASE_FRAMES / PIPELINE_HZ


def dwell_for(command: str) -> float:
    """How long `command` must be held. One function, so the STOP exception
    exists in exactly one place."""
    return STOP_DWELL_S if command == C_STOP else GESTURE_DWELL_S


# --------------------------------------------------------------------------
# what one frame says
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ArmMeasures:
    """Everything one arm contributes, measured once and reported.

    All of it goes into the reading's evidence whether a rule fired or not,
    because a gesture that would not fire is exactly the case an operator
    needs numbers for. CLAUDE.md 20.1b: a diagnostic that can only ever
    answer, answers wrongly.
    """

    side: str
    raise_frac: float = float("nan")     # + is the wrist ABOVE the shoulder
    lateral_frac: float = float("nan")   # + is OUTBOARD of the shoulder
    elbow_deg: float = float("nan")      # 180 is a straight arm
    up: bool = False
    down: bool = False
    out: bool = False
    straight: bool = False
    have_elbow: bool = False
    inboard: bool = False                # wrist past LOCK_INBOARD_FRAC inward
    bent: bool = False                   # elbow at or under LOCK_MAX_ELBOW_DEG

    @property
    def level(self) -> bool:
        """Neither up nor down: inside the dead band. See the header."""
        return not self.up and not self.down

    @property
    def chest_high(self) -> bool:
        """Not ABOVE the shoulder and no lower than LOCK_DROP_MAX_FRAC under
        it. NaN fails both comparisons, so a degenerate arm is never chest
        high."""
        return bool(not self.up and self.raise_frac >= -LOCK_DROP_MAX_FRAC)

    def as_dict(self) -> Dict[str, Any]:
        return {"side": self.side,
                "raise": round(float(self.raise_frac), 3),
                "lateral": round(float(self.lateral_frac), 3),
                "elbow_deg": (None if not np.isfinite(self.elbow_deg)
                              else round(float(self.elbow_deg), 1)),
                "up": self.up, "down": self.down, "level": self.level,
                "out": self.out, "straight": self.straight,
                "inboard": self.inboard, "bent": self.bent}


@dataclass(frozen=True)
class GestureReading:
    """One frame's verdict, with the evidence that produced it.

    `command` is one of `COMMANDS`. `rule` names the rule that fired, and is
    empty when none did. `reason` is one of `REASONS` when the frame was
    refused before the ladder ran, and empty otherwise: a NONE with an empty
    reason and `R_NO_RULE` mean different things and both are useful.
    """

    command: str = C_NONE
    rule: str = ""
    reason: str = R_NO_PERSON
    detail: str = ""
    side: str = ""                       # the acting arm, for one-armed rules
    shoulder_px: float = float("nan")
    range_m: float = float("nan")
    fx_px: float = float("nan")
    fx_source: str = ""
    arms: Dict[str, ArmMeasures] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.command != C_NONE

    def as_dict(self) -> Dict[str, Any]:
        return {"command": self.command, "rule": self.rule,
                "reason": self.reason, "detail": self.detail,
                "side": self.side,
                "shoulder_px": (None if not np.isfinite(self.shoulder_px)
                                else round(float(self.shoulder_px), 1)),
                "range_m": (None if not np.isfinite(self.range_m)
                            else round(float(self.range_m), 2)),
                "fx_px": (None if not np.isfinite(self.fx_px)
                          else round(float(self.fx_px), 1)),
                "fx_source": self.fx_source,
                "arms": {k: v.as_dict() for k, v in self.arms.items()}}


def _refuse(reason: str, detail: str, **kw) -> GestureReading:
    return GestureReading(command=C_NONE, reason=reason, detail=detail, **kw)


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def angle_at(vertex: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """The angle at `vertex` between the rays to `a` and to `b`, in degrees.

    Returns NaN when either ray has zero length, which is what a pose head
    emits when it puts two joints on the same pixel. A NaN loses every `>=`
    comparison below, so a degenerate arm can never satisfy a rule - that is
    the behaviour, and it is asserted rather than assumed.
    """
    u = np.asarray(a, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    v = np.asarray(b, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu <= 0.0 or nv <= 0.0:
        return float("nan")
    c = float(np.dot(u, v)) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _measure_arm(pose: GD.PoseDetection, side: str, shoulder_px: float,
                 outboard_sign: float, kp_conf_min: float) -> ArmMeasures:
    """One arm's four numbers, in shoulder widths and degrees.

    THE BOUNDARY IS INCLUSIVE, everywhere, and it is stated here once: every
    test below is `>=`, so a measurement landing exactly on a threshold is
    ACCEPTED. A threshold has to fall one way; this is the side that does not
    turn it into an off-by-one nobody can see from the outside.
    """
    ksh, kel, kwr = GD.ARM_KEYPOINTS[side]
    sh = pose.point(ksh)
    wr = pose.point(kwr)
    # Image y grows DOWNWARD, so a wrist ABOVE the shoulder has the SMALLER
    # y and this subtraction is the way round it is for that reason.
    raise_frac = float(sh[1] - wr[1]) / shoulder_px
    lateral_frac = float(wr[0] - sh[0]) * outboard_sign / shoulder_px
    have_elbow = pose.have(kel, min_conf=kp_conf_min)
    elbow_deg = (angle_at(pose.point(kel), sh, wr) if have_elbow
                 else float("nan"))
    straight = bool(np.isfinite(elbow_deg)
                    and elbow_deg >= POINT_MIN_ELBOW_DEG)
    bent = bool(np.isfinite(elbow_deg) and elbow_deg <= LOCK_MAX_ELBOW_DEG)
    return ArmMeasures(side=side, raise_frac=raise_frac,
                       lateral_frac=lateral_frac, elbow_deg=elbow_deg,
                       up=bool(raise_frac >= RAISE_FRAC),
                       down=bool(raise_frac <= -RAISE_FRAC),
                       out=bool(lateral_frac >= POINT_LATERAL_FRAC),
                       straight=straight, have_elbow=have_elbow,
                       inboard=bool(lateral_frac <= -LOCK_INBOARD_FRAC),
                       bent=bent)


# --------------------------------------------------------------------------
# the classifier
# --------------------------------------------------------------------------

def classify(pose: Optional[GD.PoseDetection], *,
             fx: Optional[float] = None,
             frame_width_px: Optional[int] = None,
             kp_conf_min: float = GD.KP_CONF_MIN,
             min_shoulder_px: float = MIN_SHOULDER_PX) -> GestureReading:
    """One skeleton in, one command plus its evidence out. Pure.

    `fx` is the camera's own focal length in pixels, out of the frame header
    (`colour_fusion.Intrinsics.fx`). PASS IT. Without it, and given
    `frame_width_px`, the nominal 87 degree field of view is used and the
    reading says `fx_source` is nominal, so a log can tell the two apart.
    With neither, the range gate is still applied - it is a PIXEL test - and
    only the reported range is unavailable.

    -- THE ORDER OF THE REFUSALS -----------------------------------------

    Cheapest and most informative first, which is `box_inspect._judge`'s rule
    and `box_goal.summarise_depth`'s: the order decides the REASON, and a
    wrong reason sends the next session to change the wrong constant
    (CLAUDE.md 17.10b).

        no person                 nothing was detected
        low-confidence keypoints  NAMED, so an operator can see which joint
        keypoints off frame       NAMED, same
        person too far            with the estimated range and the gate
        degenerate skeleton       the two shoulders landed on one pixel
        shoulder line not level   OUTBOARD is undefined; see the code
        no rule matched           the pose is measurable and is not a gesture

    -- WHAT HAPPENS AT THE BOUNDARY --------------------------------------

    Every threshold is `>=` and a value exactly on it is ACCEPTED. That
    includes the confidence gate (`GD.PoseDetection.have`), the range gate
    (`shoulder_px >= min_shoulder_px`), the raise margin, the lateral margin
    and the elbow angle. `tests/test_gesture_vocab.py` group 4 pins the
    boundary in both directions for each of them.

    -- WHICH KEYPOINTS EACH RULE NEEDS -----------------------------------

    All five rules need both shoulders and both wrists, so those four are the
    base set and a frame missing any of them is refused outright.
    SCAN_AND_STORE additionally needs both elbows, and POINT_TO_GO and LOCK
    need the acting arm's elbow; a rule whose elbow is missing is SKIPPED, and the
    detail says which, rather than the whole frame being refused for a joint
    three of the four rules do not read.
    """
    if pose is None:
        return _refuse(R_NO_PERSON, "no person in this frame")

    ksl, ksr = GD.KP_L_SHOULDER, GD.KP_R_SHOULDER
    kwl, kwr = GD.KP_L_WRIST, GD.KP_R_WRIST
    base = (ksl, ksr, kwl, kwr)

    miss = pose.missing(*base, min_conf=kp_conf_min)
    if miss:
        return _refuse(R_LOW_CONF,
                       f"{', '.join(miss)} under confidence {kp_conf_min:.2f};"
                       f" every rule needs both shoulders and both wrists")

    off = tuple(GD.KEYPOINT_NAMES[k] for k in base
                if not bool(np.asarray(pose.in_frame)[k]))
    if off:
        return _refuse(R_OFF_FRAME,
                       f"{', '.join(off)} fell outside the frame; the person "
                       f"is too close or half out of shot")

    sl, sr = pose.point(ksl), pose.point(ksr)
    shoulder_px = float(np.linalg.norm(sl - sr))
    if shoulder_px <= 0.0:
        return _refuse(R_DEGENERATE,
                       "both shoulder keypoints landed on one pixel, so "
                       "there is no scale to measure anything against",
                       shoulder_px=shoulder_px)

    # OUTBOARD is "along the image x axis, away from the other shoulder", and
    # that only means anything while the shoulder line is nearer horizontal
    # than vertical. Note it does NOT care which way the person is FACING: a
    # body rotated about its own vertical axis shortens the shoulder
    # separation in x and leaves dy near zero, so it still passes. What fails
    # is a person lying down, or a camera rolled about its optical axis -
    # and `colour_fusion.CameraMount` carries a pan and a tilt zero and no
    # roll term at all, so a rolled camera has nowhere to be recorded and
    # nothing downstream would correct for it.
    if abs(float(sl[0] - sr[0])) < abs(float(sl[1] - sr[1])):
        return _refuse(R_TILTED,
                       f"the shoulder line is more than 45 degrees off "
                       f"horizontal (dx {float(sl[0] - sr[0]):+.0f} px, dy "
                       f"{float(sl[1] - sr[1]):+.0f} px), so which side is "
                       f"OUTBOARD is not defined. A person lying down, or a "
                       f"rolled camera", shoulder_px=shoulder_px)

    if fx is not None:
        fx_px, fx_source = float(fx), "camera"
    elif frame_width_px is not None:
        fx_px, fx_source = nominal_fx(int(frame_width_px)), "nominal"
    else:
        fx_px, fx_source = float("nan"), "unknown"
    range_m = (range_from_shoulders(shoulder_px, fx_px)
               if np.isfinite(fx_px) else float("nan"))
    common = {"shoulder_px": shoulder_px, "range_m": range_m,
              "fx_px": fx_px, "fx_source": fx_source}

    if shoulder_px < float(min_shoulder_px):
        far = (f"about {range_m:.1f} m away" if np.isfinite(range_m)
               else "too far")
        return _refuse(R_TOO_FAR,
                       f"shoulders are {shoulder_px:.0f} px apart, under the "
                       f"{float(min_shoulder_px):.0f} px gate ({far}). Below "
                       f"it the raise margin is under "
                       f"{JITTER_MARGIN:.0f} keypoint jitters and every rule "
                       f"would be reading noise", **common)

    # OUTBOARD is away from the other shoulder, per side. Computed from the
    # two shoulder pixels rather than assumed, so a person facing away, or a
    # mirrored frame, measures the same numbers.
    sign_l = math.copysign(1.0, float(sl[0] - sr[0]))
    arms = {"left": _measure_arm(pose, "left", shoulder_px, sign_l,
                                 kp_conf_min),
            "right": _measure_arm(pose, "right", shoulder_px, -sign_l,
                                  kp_conf_min)}
    common["arms"] = arms
    L, Rt = arms["left"], arms["right"]
    skipped: list = []

    for cmd in LADDER:
        if cmd == C_STOP:
            # BOTH wrists clearly above BOTH shoulders. No angle, no length
            # ratio, no elbow: the sign of a subtraction on two independent
            # limbs. It is the easiest rule in this file to satisfy and the
            # easiest to compute, which is the whole point of it being the
            # abort.
            if L.up and Rt.up:
                return GestureReading(
                    command=C_STOP, rule="both wrists above both shoulders",
                    reason=R_OK,
                    detail=f"raise {L.raise_frac:+.2f} / {Rt.raise_frac:+.2f} "
                           f"shoulder widths, gate {RAISE_FRAC:+.2f}",
                    **common)

        elif cmd == C_SCAN_AND_STORE:
            if not (L.have_elbow and Rt.have_elbow):
                skipped.append("SCAN_AND_STORE needs both elbows")
                continue
            # A T pose: both arms straight, both out, both wrists in the dead
            # band. Distinct from STOP by the wrists being LEVEL rather than
            # above, and from POINT_TO_GO by there being two of them.
            if (L.straight and Rt.straight and L.out and Rt.out
                    and L.level and Rt.level):
                return GestureReading(
                    command=C_SCAN_AND_STORE,
                    rule="both arms straight and out, both wrists level",
                    reason=R_OK,
                    detail=f"elbows {L.elbow_deg:.0f} / {Rt.elbow_deg:.0f} deg,"
                           f" lateral {L.lateral_frac:.2f} / "
                           f"{Rt.lateral_frac:.2f} shoulder widths",
                    **common)

        elif cmd == C_FOLLOW:
            for a, b in ((L, Rt), (Rt, L)):
                # One arm up, the other clearly DOWN and not held out. The
                # "clearly down" half is what puts the dead band between this
                # and STOP; without it, raising the second arm would pass
                # through FOLLOW on the way up.
                if a.up and b.down and not b.out:
                    return GestureReading(
                        command=C_FOLLOW, side=a.side,
                        rule=f"{a.side} wrist above the shoulder, "
                             f"{b.side} arm down",
                        reason=R_OK,
                        detail=f"raise {a.raise_frac:+.2f} / "
                               f"{b.raise_frac:+.2f} shoulder widths",
                        **common)

        elif cmd == C_POINT_TO_GO:
            for a, b in ((L, Rt), (Rt, L)):
                if not a.have_elbow:
                    skipped.append(f"POINT_TO_GO needs the {a.side} elbow")
                    continue
                # One arm straight and out and NOT raised, the other down and
                # not out. The "not raised" half keeps it clear of FOLLOW and
                # STOP; the "other arm down" half keeps it clear of the T
                # pose while an operator is raising the second arm.
                if (a.straight and a.out and not a.up
                        and b.down and not b.out):
                    return GestureReading(
                        command=C_POINT_TO_GO, side=a.side,
                        rule=f"{a.side} arm straight and extended outboard, "
                             f"{b.side} arm down",
                        reason=R_OK,
                        detail=f"elbow {a.elbow_deg:.0f} deg (gate "
                               f"{POINT_MIN_ELBOW_DEG:.0f}), lateral "
                               f"{a.lateral_frac:.2f} shoulder widths (gate "
                               f"{POINT_LATERAL_FRAC:.2f}), raise "
                               f"{a.raise_frac:+.2f}",
                        **common)

        elif cmd == C_LOCK:
            for a, b in ((L, Rt), (Rt, L)):
                if not a.have_elbow:
                    skipped.append(f"LOCK needs the {a.side} elbow")
                    continue
                # A hand flat on the chest with the other arm hanging. The
                # INBOARD wrist is what no other rule accepts. The other arm
                # must be DOWN and neither out nor inboard, which refuses
                # folded arms and two hands on the chest: both are things
                # people do while doing nothing at all.
                if (a.inboard and a.chest_high and a.bent
                        and b.down and not b.out and not b.inboard):
                    return GestureReading(
                        command=C_LOCK, side=a.side,
                        rule=f"{a.side} hand on the chest, {b.side} arm down",
                        reason=R_OK,
                        detail=f"lateral {a.lateral_frac:+.2f} shoulder widths "
                               f"(gate {-LOCK_INBOARD_FRAC:+.2f}), raise "
                               f"{a.raise_frac:+.2f}, elbow "
                               f"{a.elbow_deg:.0f} deg (gate "
                               f"{LOCK_MAX_ELBOW_DEG:.0f})",
                        **common)

    note = "; ".join(sorted(set(skipped)))
    return GestureReading(
        command=C_NONE, reason=R_NO_RULE,
        detail=("the pose is measurable and matches no rule"
                + (f" ({note})" if note else "")), **common)


# --------------------------------------------------------------------------
# dwell, latch and release
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GestureEvent:
    """What the tracker says after one reading.

    `fired` is the whole point. A host acts on `fired` and logs everything
    else: `held_s` is how long the current candidate has been held, `latched`
    is the command that has already fired and is waiting for a release, and
    `reading` is the frame's own evidence.
    """

    command: str = C_NONE
    fired: bool = False
    held_s: float = 0.0
    needed_s: float = 0.0
    latched: str = ""
    reading: Optional[GestureReading] = None
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"command": self.command, "fired": self.fired,
                "held_s": round(float(self.held_s), 2),
                "needed_s": round(float(self.needed_s), 2),
                "latched": self.latched, "note": self.note,
                "reading": None if self.reading is None
                else self.reading.as_dict()}


class GestureTracker:
    """Dwell and hysteresis. The only thing in this module with a memory.

    TWO RULES, and both exist because a per-frame classifier wired straight to
    a vehicle fires on a hand passing through a pose by accident:

      DWELL    a command must be classified on every reading for
               `dwell_for(command)` before it fires. STOP's is shorter, and
               `dwell_for` is the one place that exception lives.
      RELEASE  once a command has fired it is LATCHED and cannot fire again
               until `release_s` of continuous something-else. So holding
               FOLLOW for a minute emits one FOLLOW, not three hundred.

    STOP IS NOT BLOCKED BY A LATCH ON ANOTHER COMMAND. A latch is per command,
    not global, so a tracker sitting latched on FOLLOW will still fire STOP
    the moment STOP has been held for its own dwell. That is the property that
    makes STOP honourable from any state, and group 6 of the test asserts it.

    `t` is the caller's clock and this class never reads one. Call `update`
    at whatever rate readings arrive; it is level triggered, so calling it
    twice with the same `t` is harmless and calling it late only makes it
    late.
    """

    def __init__(self, *, dwell_s: float = GESTURE_DWELL_S,
                 stop_dwell_s: float = STOP_DWELL_S,
                 release_s: float = RELEASE_S):
        self.dwell_s = float(dwell_s)
        self.stop_dwell_s = float(stop_dwell_s)
        self.release_s = float(release_s)
        self.reset()

    def reset(self) -> None:
        self._cand: str = C_NONE
        self._t_cand: float = -float("inf")
        self._latched: str = ""
        self._t_unlatch: Optional[float] = None
        self.fires: int = 0

    @property
    def latched(self) -> str:
        return self._latched

    def dwell_for(self, command: str) -> float:
        """Instance form of the module function, so a host that constructed
        the tracker with different dwells gets ITS numbers and not the
        module's."""
        return self.stop_dwell_s if command == C_STOP else self.dwell_s

    def update(self, t: float, reading: GestureReading) -> GestureEvent:
        """One reading in, one event out. Never raises."""
        now = float(t)
        cmd = reading.command
        if cmd != self._cand:
            self._cand, self._t_cand = cmd, now
        held = max(0.0, now - self._t_cand)
        need = self.dwell_for(cmd) if cmd != C_NONE else 0.0

        # -- release: the latch decays on continuous something-else ---------
        note = ""
        if self._latched:
            if cmd != self._latched:
                if self._t_unlatch is None:
                    self._t_unlatch = now
                if now - self._t_unlatch >= self.release_s:
                    note = f"released {self._latched}"
                    self._latched, self._t_unlatch = "", None
            else:
                self._t_unlatch = None

        if cmd != C_NONE and cmd != self._latched and held >= need:
            self._latched, self._t_unlatch = cmd, None
            self.fires += 1
            return GestureEvent(command=cmd, fired=True, held_s=held,
                                needed_s=need, latched=self._latched,
                                reading=reading,
                                note=f"held {held:.2f} s, needed {need:.2f} s")
        if not note and cmd != C_NONE and cmd == self._latched:
            note = f"{cmd} already fired, waiting for a release"
        return GestureEvent(command=cmd, fired=False, held_s=held,
                            needed_s=need, latched=self._latched,
                            reading=reading, note=note)


__all__ = ["ARM_OVER_SHOULDER", "ArmMeasures", "C_FOLLOW", "C_LOCK", "C_NONE",
           "C_POINT_TO_GO", "C_SCAN_AND_STORE", "C_STOP", "COMMANDS",
           "LOCK_DROP_MAX_FRAC", "LOCK_INBOARD_FRAC", "LOCK_MAX_ELBOW_DEG",
           "DWELL_FRAMES", "GESTURE_DWELL_S", "GestureEvent",
           "GestureReading", "GestureTracker", "JITTER_MARGIN",
           "KP_JITTER_PX", "LADDER", "MIN_SHOULDER_PX", "NOMINAL_HFOV_DEG",
           "PIPELINE_HZ", "POINT_LATERAL_FRAC", "POINT_MIN_ELBOW_DEG",
           "RAISE_FRAC", "RAY_AMBIGUITY_DEG", "REASONS", "RELEASE_FRAMES",
           "RELEASE_S", "R_DEGENERATE", "R_LOW_CONF", "R_NO_PERSON",
           "R_NO_RULE", "R_OFF_FRAME", "R_OK", "R_TILTED", "R_TOO_FAR",
           "SHOULDER_WIDTH_M", "STOP_DWELL_FRAMES", "STOP_DWELL_S",
           "angle_at", "classify", "dwell_for", "max_person_range_m",
           "nominal_fx", "range_from_shoulders"]
