"""hand_signs.py - finger signs to a command, by joint angles. Pure.

    cd d455_vision
    .venv/bin/python test_hand_signs.py

WHAT THIS IS. The close-range partner of `gesture_vocab.py`. Arm signs need
the shoulders, elbows and wrists in the picture, which stops being true once
the person is close to the camera; a hand is still in the picture. So this
takes the 21 points MediaPipe finds on a hand and returns a `HandReading`: a
sign, the command it maps to, or a NAMED refusal. It opens nothing and reads
no clock. The hold time and the fire-once rule are NOT here: the merged
command goes through the same `gesture_vocab.GestureTracker` as the arms, so
a finger STOP is held for exactly as long as an arm STOP before it fires.

THE SIGNS. `HAND_COMMANDS` is the one table to change if a sign should mean
something else.

    sign          fingers                                      command
    -------------------------------------------------------------------------
    OPEN_PALM     three or four straight, none curled, RAISED   STOP
                  (fingers pointing up; a hanging hand is not)
    THUMB_UP      three or four curled, none straight, thumb    FOLLOW
                  pointing UP (within 35 deg) and not jammed in
    VICTORY       index and middle straight, ring and little   SCAN_AND_STORE
                  curled
    FIST          a TIGHT fist (every finger <= 95 deg), thumb  none
                  neither up nor down; a loosely closed hand at
                  rest is no sign at all
    POINTING      index straight, the other three curled       none
    THUMB_DOWN    as THUMB_UP, thumb pointing DOWN              none

"Three or four" is MAX_UNCLEAR: one finger may sit in the band between
straight and curled, because a hidden finger's angle is MediaPipe's guess.

FIST, POINTING and THUMB_DOWN are recognised and shown, so the operator can
see the hand is being read, and steer nothing. A fist is what a relaxed or
carrying hand looks like. POINTING is deliberately not POINT_TO_GO:
`point_to_go.py` builds its floor point from the shoulder-to-wrist ray
because a long baseline halves the angular noise, and a fingertip ray has a
baseline of a few centimetres.

OPEN_PALM IGNORES THE THUMB. People make "stop" with the thumb spread and
with it held against the index finger, and four straight fingers is already
something a relaxed hand never does. It is STOP because that is the sign
people already make for stop, and it is the most distinctive pose here.

-- WHY THE FINGER ANGLES ARE MEASURED IN 3D ---------------------------------

MediaPipe returns each hand twice: in image pixels, and as a 3D shape in
metres around the hand's own centre (its "world landmarks"). A finger aimed
at the camera is foreshortened in the image until a straight finger looks
bent, which is the same trap `gesture_vocab` names for an arm pointed at the
camera. An angle measured on the 3D shape does not depend on how the hand is
turned, so the finger states use it. "UP" for the thumb uses the IMAGE,
because up means up in the room, and the image's vertical is the room's
vertical while the camera is level (pass `--rotate 180` for an upside-down
camera and it still is).

-- THE DEAD BANDS ARE THE HYSTERESIS -----------------------------------------

A finger is STRAIGHT when the angle at its middle joint (knuckle, middle
joint, tip) is at least `FINGER_STRAIGHT_DEG`, CURLED at or below
`FINGER_CURLED_DEG`, and UNCLEAR in between. The thumb is OUT or IN by the
same construction on its distance from the index knuckle. A hand with more
than MAX_UNCLEAR unclear fingers is refused and they are named, the same way
`gesture_vocab` gives a wrist inside its band neither UP nor DOWN: a relaxed
half-open hand sits in the band and fires nothing, and a hand on its way
from one sign to another crosses the band instead of passing through a
third sign.

-- WHERE THE NUMBERS COME FROM -----------------------------------------------

The finger and thumb thresholds were first ASSUMED, and the first drill on a
real hand (Pranav's, 2026-11-05) showed three of them wrong: open palm read
right 62%, thumbs-up 4%, fist 10%. They are now set from that drill's
measured angles, each with the measurement beside it. `sign_drill.py`
measures, `replay_drill.py` re-scores a saved drill under the current
numbers. The size gate and the thumb's direction tolerance are still assumed.

Far away the hand is too small to read: `MIN_PALM_PX` below is about 1.5 m
for an adult palm at 1280x800 (estimated from two assumptions, not
measured), and arm signs take over from about 1.2 m out, where the upper
body fits in the picture. The two overlap rather than leave a gap.
"""

from __future__ import annotations

import dataclasses
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gesture_vocab as GV     # noqa: E402  the command names and angle_at, never redefined here

# --------------------------------------------------------------------------
# the hand, as MediaPipe numbers it
# --------------------------------------------------------------------------

N_HAND_POINTS = 21
WRIST = 0
THUMB = (1, 2, 3, 4)                       # base (CMC), knuckle (MCP), IP joint, tip
FINGERS: Dict[str, tuple] = {              # knuckle (MCP), middle joint (PIP), DIP, tip
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "little": (17, 18, 19, 20),
}
FINGER_ORDER = ("index", "middle", "ring", "little")
HAND_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))

STRAIGHT, CURLED, UNCLEAR = "straight", "curled", "unclear"
OUT, IN = "out", "in"
UP, DOWN, SIDEWAYS, TILTED = "up", "down", "sideways", "tilted"

# --------------------------------------------------------------------------
# signs and what they mean
# --------------------------------------------------------------------------

S_NONE = "NONE"
S_OPEN_PALM = "OPEN_PALM"
S_THUMB_UP = "THUMB_UP"
S_VICTORY = "VICTORY"
S_FIST = "FIST"
S_POINTING = "POINTING"
S_THUMB_DOWN = "THUMB_DOWN"
SIGNS = (S_OPEN_PALM, S_THUMB_UP, S_VICTORY, S_FIST, S_POINTING, S_THUMB_DOWN)

HAND_COMMANDS: Dict[str, str] = {
    S_OPEN_PALM: GV.C_STOP,
    S_THUMB_UP: GV.C_FOLLOW,
    S_VICTORY: GV.C_SCAN_AND_STORE,
}

R_OK = ""
R_NO_HAND = "no-hand"
R_TOO_SMALL = "hand-too-small"
R_UNCLEAR = "fingers-unclear"
R_THUMB = "thumb-unclear"
R_NO_SIGN = "no-sign-matched"
R_NOT_RAISED = "open-hand-not-raised"
R_DISAGREE = "arms-and-hands-disagree"

# --------------------------------------------------------------------------
# thresholds. The finger and thumb ones are MEASURED on Pranav's hand by the
# drill of 2026-11-05 21:01 (captures/drill_20261105-210141.json, D455 at
# 1280x800, his hand found in 100% of frames); the rest are still ASSUMED.
# The first, assumed, values are kept beside each so the change can be read.
# --------------------------------------------------------------------------

# Straight fingers MEASURED 150 to 159 deg in an open palm (10th percentile
# 150 for index and middle) and 156 to 166 in a V. The assumed 170 to 180 was
# wrong: MediaPipe's 3D hand never reads a real straight finger as quite
# straight. The first value, 150, sat ON the open palm's index and middle, so
# 38% of open-palm frames were refused as half bent. 145 is 5 deg under the
# lowest 10th percentile.                                    (was 150)
FINGER_STRAIGHT_DEG = 145.0

# Curled fingers MEASURED 40 to 71 deg in a fist and 80 to 104 in a V, as
# assumed, but up to 111 (index), 116 (little) and 134 (ring) in a thumbs-up:
# that fist is turned sideways, the ring finger is hidden behind the index
# and middle, and MediaPipe's 3D shape for a hidden finger is a guess. 120
# takes every finger of the fist and the V, and three of four in the
# thumbs-up; the fourth is what MAX_UNCLEAR is for. 110 refused 96% of
# thumbs-up frames.                                          (was 110)
FINGER_CURLED_DEG = 120.0

# A sign may have ONE finger in the band between the two. Three fingers
# clearly in place is still a deliberate hand, and a hidden finger's guessed
# angle must not veto it (the thumbs-up above). Two unclear is refused.
# OPEN_PALM therefore needs three straight and none curled; the fist family
# (FIST, THUMB_UP, THUMB_DOWN) three curled and none straight.   (was 0)
MAX_UNCLEAR = 1

# FIST must be a TIGHT fist: every finger at or under this, no allowance.
# MEASURED: a real fist's LEAST curled finger 56 to 77 deg (10th to 90th
# percentile, drills 21:01 to 21:15); Pranav's relaxed hand resting at his
# chest in the 21:27 hands-down step 116 to 132. That relaxed hand passed the
# loose fist-family test above (curled <= 120 with one finger spare, which
# THUMB_UP needs for its hidden ring finger) and was labelled FIST on 25 of
# 50 frames while he made no sign at all. FIST commands nothing, so it was
# never unsafe, but a label on a hand at rest reads as a misdetection. 95 is
# halfway between 77 and 116. THUMB_UP keeps the loose test: it also needs
# a thumb deliberately up, and the resting hand's thumb pointed 51 to 103
# deg from up.
FIST_TIGHT_DEG = 95.0

# THUMBS-UP VERSUS FIST IS DECIDED BY THE THUMB'S DIRECTION, not its distance.
#
# Distance (thumb tip to index knuckle, in palm lengths) DRIFTS from drill to
# drill. Thumbs-up lowest values: 0.67, 0.61, 0.42 in the 21:01, 21:08 and
# 21:15 drills; fist highest: 0.57, 0.58, 0.53. They overlap, and each limit
# set from earlier drills was beaten by the next one: 0.68 refused 24% of the
# second drill's thumbs-up, 0.60 read 12% of the third's as FIST, every one
# of those frames with the thumb plainly up (13 to 25 deg).
#
# Direction does not drift. Thumbs-up, most off vertical: 38, 27, 22 deg.
# Fist, least off vertical: 38, 88, 110. So THUMB_UP needs the thumb within
# THUMB_VERTICAL_TOL_DEG of up, with a band to THUMB_SIDE_DEG (below) that is
# refused rather than read as either; the only frames anywhere near the line
# are first-drill fists at 38 to 44 deg, which the band now holds. Distance
# keeps one job: a thumb jammed against the fist is not a thumbs-up however
# it points (a tucked thumb can point up), so it must be at least
# THUMB_OUT_FRAC out. 0.40 sits under every thumbs-up frame in all three
# drills (lowest 0.42).
#                     (THUMB_OUT_FRAC was 0.60, 0.68, 0.60; THUMB_IN_FRAC is gone)
THUMB_OUT_FRAC = 0.40

# OPEN_PALM must be RAISED: the hand, wrist to middle knuckle in the IMAGE,
# within this many degrees of straight up. The second drill read Pranav's
# relaxed hands-down hand as OPEN_PALM on 14% of frames and fired a false
# STOP, once the straight limit was lowered to fit his real open palm. A
# hand held up to say stop points its fingers up; a hand hanging at the side
# points them down. 60 is ASSUMED: about halfway between a palm held up
# (near 0) and a hand held out flat (90); the drill now records the angle so
# the next one measures it. Like the thumb's UP, it needs the camera level
# (or --rotate 180).
PALM_UP_TOL_DEG = 60.0

# A thumb within THUMB_VERTICAL_TOL_DEG of straight up in the image is UP
# (of straight down, DOWN); between that and THUMB_SIDE_DEG it is TILTED and
# refused; past THUMB_SIDE_DEG it is SIDEWAYS, which is what a fist's tucked
# thumb does. MEASURED, see the thumb block above.      (TOL was 40, no band)
THUMB_VERTICAL_TOL_DEG = 35.0
THUMB_SIDE_DEG = 45.0

# The thumb as seen in the IMAGE, knuckle to tip, must be at least this many
# image palm lengths, or it is pointing at the camera and has no direction.
THUMB_MIN_IMAGE_FRAC = 0.4

# MediaPipe publishes no landmark jitter. ASSUMED 2 px per point on a hand
# that is tens of pixels across, and the thumb's direction must not swing by
# more than THUMB_DIR_JITTER_DEG on jitter alone. Two points each off by the
# jitter move a vector of length L by about atan(sqrt(2) * jitter / L), and L
# is at least THUMB_MIN_IMAGE_FRAC palms, so the palm must be at least:
LM_JITTER_PX = 2.0
THUMB_DIR_JITTER_DEG = 10.0
MIN_PALM_PX = (math.sqrt(2.0) * LM_JITTER_PX
               / (THUMB_MIN_IMAGE_FRAC * math.tan(math.radians(THUMB_DIR_JITTER_DEG))))
# = 40.1 px. With an ASSUMED adult palm of 0.095 m and a nominal fx of about
# 650 px at 1280 wide, that is a hand about 1.5 m from the camera.


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Hand:
    """One hand. `image_xy` (21, 2) in the pixels of the frame the detector
    was given; `world_xyz` (21, 3) in metres around the hand's own centre, or
    None, in which case the image points stand in for it, flat; `score` is
    the detector's own confidence."""

    image_xy: np.ndarray
    world_xyz: Optional[np.ndarray] = None
    score: float = float("nan")

    def __post_init__(self):
        if np.asarray(self.image_xy).shape != (N_HAND_POINTS, 2):
            raise ValueError(f"image_xy must be ({N_HAND_POINTS}, 2), got {np.asarray(self.image_xy).shape}")
        if self.world_xyz is not None and np.asarray(self.world_xyz).shape != (N_HAND_POINTS, 3):
            raise ValueError(f"world_xyz must be ({N_HAND_POINTS}, 3), got {np.asarray(self.world_xyz).shape}")

    def shape3d(self) -> np.ndarray:
        if self.world_xyz is not None:
            return np.asarray(self.world_xyz, dtype=np.float64)
        xy = np.asarray(self.image_xy, dtype=np.float64)
        return np.hstack([xy, np.zeros((N_HAND_POINTS, 1))])


@dataclass(frozen=True)
class HandReading:
    """One hand's verdict and the numbers behind it, whether or not a sign was made."""

    sign: str = S_NONE
    command: str = GV.C_NONE
    reason: str = R_NO_HAND
    detail: str = ""
    palm_px: float = float("nan")
    finger_deg: Dict[str, float] = field(default_factory=dict)
    fingers: Dict[str, str] = field(default_factory=dict)
    thumb_out_frac: float = float("nan")
    thumb: str = ""
    thumb_dir_deg: float = float("nan")     # 0 is straight up in the image, 180 straight down
    thumb_dir: str = ""
    hand_dir_deg: float = float("nan")      # wrist to middle knuckle, same convention

    @property
    def ok(self) -> bool:
        return self.sign != S_NONE

    def as_dict(self) -> dict:
        def r(v, n=1):
            return None if not np.isfinite(v) else round(float(v), n)
        return {"sign": self.sign, "command": self.command, "reason": self.reason,
                "detail": self.detail, "palm_px": r(self.palm_px),
                "finger_deg": {k: r(v) for k, v in self.finger_deg.items()},
                "fingers": dict(self.fingers), "thumb_out": r(self.thumb_out_frac, 3),
                "thumb": self.thumb, "thumb_dir_deg": r(self.thumb_dir_deg),
                "thumb_dir": self.thumb_dir, "hand_dir_deg": r(self.hand_dir_deg)}


# --------------------------------------------------------------------------
# the classifier
# --------------------------------------------------------------------------

def _finger_state(deg: float) -> str:
    if not np.isfinite(deg):
        return UNCLEAR
    if deg >= FINGER_STRAIGHT_DEG:
        return STRAIGHT
    if deg <= FINGER_CURLED_DEG:
        return CURLED
    return UNCLEAR


def classify_hand(hand: Optional[Hand]) -> HandReading:
    """21 points in, one sign and its evidence out. Every threshold is
    inclusive (`>=` and `<=`), like `gesture_vocab`'s."""
    if hand is None:
        return HandReading()
    img = np.asarray(hand.image_xy, dtype=np.float64)
    s3 = hand.shape3d()

    palm_px = float(np.linalg.norm(img[FINGERS["middle"][0]] - img[WRIST]))
    if not palm_px >= MIN_PALM_PX:
        return HandReading(reason=R_TOO_SMALL, palm_px=palm_px,
                           detail=f"palm {palm_px:.0f} px, needs {MIN_PALM_PX:.0f}: come closer")

    finger_deg = {}
    for name in FINGER_ORDER:
        mcp, pip, _dip, tip = FINGERS[name]
        finger_deg[name] = GV.angle_at(s3[pip], s3[mcp], s3[tip])

    palm3 = float(np.linalg.norm(s3[FINGERS["middle"][0]] - s3[WRIST]))
    tout = (float(np.linalg.norm(s3[THUMB[3]] - s3[FINGERS["index"][0]])) / palm3
            if palm3 > 0 else float("nan"))

    v = img[THUMB[3]] - img[THUMB[1]]               # knuckle to tip, image pixels, y down
    vlen = float(np.linalg.norm(v))
    tdeg = _from_up(v) if vlen >= THUMB_MIN_IMAGE_FRAC * palm_px else float("nan")
    hdeg = _from_up(img[FINGERS["middle"][0]] - img[WRIST])   # palm_px > 0 here, so defined

    s, reason, detail = decide(finger_deg, tout, tdeg, hdeg)
    return HandReading(sign=s, command=HAND_COMMANDS.get(s, GV.C_NONE), reason=reason,
                       detail=detail, palm_px=palm_px, finger_deg=finger_deg,
                       fingers={n: _finger_state(d) for n, d in finger_deg.items()},
                       thumb_out_frac=tout, thumb=_thumb_state(tout),
                       thumb_dir_deg=tdeg, thumb_dir=_thumb_dir(tdeg), hand_dir_deg=hdeg)


def _from_up(v) -> float:
    """Degrees between an image vector and straight up (image y grows downward)."""
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        return float("nan")
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(v[1]) / n))))


def _thumb_state(tout: float) -> str:
    """OUT when far enough from the fist to be a thumbs-up at all, else IN."""
    if not np.isfinite(tout):
        return UNCLEAR
    return OUT if tout >= THUMB_OUT_FRAC else IN


def _thumb_dir(tdeg: float) -> str:
    if not np.isfinite(tdeg):
        return ""                       # aimed at the camera: no direction at all
    off = min(tdeg, 180.0 - tdeg)       # degrees off the vertical, up or down
    if off <= THUMB_VERTICAL_TOL_DEG:
        return UP if tdeg < 90.0 else DOWN
    return TILTED if off <= THUMB_SIDE_DEG else SIDEWAYS


def decide(finger_deg: Dict[str, float], thumb_out_frac: float, thumb_dir_deg: float,
           hand_dir_deg: Optional[float] = None):
    """(sign, reason, detail) from the measurements alone.

    `classify_hand` measures and this decides, split so that a saved drill,
    which keeps the measurements of every frame, can be re-scored under new
    thresholds by `replay_drill.py` without a camera or a hand. It reads the
    module's thresholds at call time for the same reason.

    `hand_dir_deg` None means NOT MEASURED (a drill saved before it was
    recorded) and skips the raised-palm rule; NaN means measured and
    undefined, which refuses it, as every NaN loses every comparison."""
    fingers = {n: _finger_state(finger_deg.get(n, float("nan"))) for n in FINGER_ORDER}
    thumb, tdir = _thumb_state(thumb_out_frac), _thumb_dir(thumb_dir_deg)
    straight = [n for n in FINGER_ORDER if fingers[n] == STRAIGHT]
    curled = [n for n in FINGER_ORDER if fingers[n] == CURLED]
    unclear = [n for n in FINGER_ORDER if fingers[n] == UNCLEAR]

    if not curled and len(unclear) <= MAX_UNCLEAR:
        if hand_dir_deg is None or hand_dir_deg <= PALM_UP_TOL_DEG:
            return S_OPEN_PALM, R_OK, ""
        return S_NONE, R_NOT_RAISED, (f"fingers point {hand_dir_deg:.0f} deg from up, needs "
                                      f"{PALM_UP_TOL_DEG:.0f}: hold the palm up")
    if not straight and len(unclear) <= MAX_UNCLEAR:
        # The fist family. Direction decides (see THUMB_OUT_FRAC's block);
        # a thumb that is neither up nor down, or is jammed in, is a FIST,
        # which commands nothing.
        if thumb == OUT and tdir == UP:
            return S_THUMB_UP, R_OK, ""
        if thumb == OUT and tdir == DOWN:
            return S_THUMB_DOWN, R_OK, ""
        if thumb == OUT and tdir == TILTED:
            off = min(thumb_dir_deg, 180.0 - thumb_dir_deg)
            return S_NONE, R_THUMB, (f"thumb {off:.0f} deg off vertical, needs "
                                     f"{THUMB_VERTICAL_TOL_DEG:.0f}: point it straighter")
        loosest = max(finger_deg.get(n, float("nan")) for n in FINGER_ORDER)
        if loosest <= FIST_TIGHT_DEG:          # NaN fails, so an unmeasured finger is never tight
            return S_FIST, R_OK, ""
        return S_NONE, R_NO_SIGN, "hand loosely closed"
    st = [fingers[n] for n in FINGER_ORDER]
    if st == [STRAIGHT, STRAIGHT, CURLED, CURLED]:
        return S_VICTORY, R_OK, ""
    if st == [STRAIGHT, CURLED, CURLED, CURLED]:
        return S_POINTING, R_OK, ""
    if unclear:
        return S_NONE, R_UNCLEAR, "half bent: " + ", ".join(
            f"{n} {finger_deg[n]:.0f} deg" for n in unclear)
    return S_NONE, R_NO_SIGN, ", ".join(f"{n} {fingers[n]}" for n in FINGER_ORDER)


# --------------------------------------------------------------------------
# arms and hands into one command
# --------------------------------------------------------------------------

def merge(body: GV.GestureReading, hands: Sequence[HandReading]) -> GV.GestureReading:
    """One command for `GestureTracker`, from the arms and every hand seen.

        STOP from ANY source wins, at once. The abort must not be outvoted.
        Otherwise every source that has a command must AGREE. Two different
        commands is refused as `R_DISAGREE`, naming both, rather than one
        being picked: a tracked vehicle should not choose between FOLLOW
        and SCAN_AND_STORE on a guess.
        A hand sign without a command (FIST, POINTING) is not a vote.

    The returned reading is the body's, with the command and its source
    replaced, so the arm measurements still ride along to the log.
    """
    votes: List[tuple] = []
    if body.command != GV.C_NONE:
        votes.append((body.command, f"arms:{body.rule}" if body.rule else "arms"))
    for h in hands:
        if h.command != GV.C_NONE:
            votes.append((h.command, f"hand:{h.sign}"))
    if not votes:
        return body
    for cmd, src in votes:
        if cmd == GV.C_STOP:
            return dataclasses.replace(body, command=GV.C_STOP, rule=src, reason=GV.R_OK, detail="")
    distinct = sorted({c for c, _ in votes})
    if len(distinct) == 1:
        return dataclasses.replace(body, command=distinct[0], rule=votes[0][1], reason=GV.R_OK, detail="")
    return dataclasses.replace(body, command=GV.C_NONE, rule="", reason=R_DISAGREE,
                               detail="; ".join(f"{s} says {c}" for c, s in votes))


# --------------------------------------------------------------------------
# bridging a dropped frame, so it cannot restart the hold
# --------------------------------------------------------------------------

# `GestureTracker` restarts a command's hold the moment ONE reading differs,
# and it was designed for the robot's 5 Hz. At the laptop's measured 14.1 fps
# a 0.8 s FOLLOW is about 12 readings in a row, and one frame read as "half
# bent" or one frame where MediaPipe lost the hand puts the hold back to zero:
# a sign held perfectly steady fails or fires on luck. That was the "hit or
# miss" reported 2026-11-05.
#
# 0.25 s carries a command across up to 3 missing readings at 14.1 fps
# (3 / 14.1 = 0.213 s). It keeps the robot's own count of REAL readings in
# every hold: a sign must still be seen at least every 0.25 s, so a 0.8 s
# hold contains at least 4 real sightings, which is gesture_vocab's
# DWELL_FRAMES at its 5 Hz, and a 0.4 s STOP at least 2, its STOP_DWELL_FRAMES.
BRIDGE_S = 0.25


class Bridge:
    """Carries the last command across a short run of readings that have none.

    What it will NOT do, and each is pinned by test:
      - make a command out of nothing: a bridge needs a real sighting first
      - outlast BRIDGE_S from the last REAL sighting; bridged frames do not
        extend it
      - delay a different command: any reading that HAS a command, STOP
        included, passes straight through and replaces the bridged one
      - paper over a disagreement: `R_DISAGREE` passes through and ends the
        bridge, because a conflict is information, not a dropout
    `t` is the caller's clock, as for `GestureTracker`.
    """

    def __init__(self, bridge_s: float = BRIDGE_S):
        self.bridge_s = float(bridge_s)
        self._cmd = None
        self._rule = ""
        self._t = -math.inf

    def update(self, t: float, reading: GV.GestureReading) -> GV.GestureReading:
        if reading.command != GV.C_NONE:
            self._cmd, self._rule, self._t = reading.command, reading.rule, float(t)
            return reading
        if reading.reason == R_DISAGREE:
            self._cmd = None
            return reading
        gap = float(t) - self._t
        if self._cmd is not None and gap <= self.bridge_s:
            return dataclasses.replace(reading, command=self._cmd, rule=f"{self._rule} (bridged)",
                                       reason=GV.R_OK, detail=f"carried over a {gap * 1000:.0f} ms gap")
        return reading


__all__ = ["BRIDGE_S", "Bridge", "FINGERS", "FINGER_CURLED_DEG", "FINGER_STRAIGHT_DEG", "HAND_COMMANDS",
           "HAND_EDGES", "Hand", "HandReading", "MIN_PALM_PX", "N_HAND_POINTS",
           "R_DISAGREE", "R_NO_HAND", "R_NO_SIGN", "R_THUMB", "R_TOO_SMALL",
           "R_UNCLEAR", "SIGNS", "S_FIST", "S_NONE", "S_OPEN_PALM", "S_POINTING",
           "S_THUMB_DOWN", "S_THUMB_UP", "S_VICTORY", "THUMB_SIDE_DEG",
           "THUMB_MIN_IMAGE_FRAC", "THUMB_OUT_FRAC", "THUMB_VERTICAL_TOL_DEG",
           "FIST_TIGHT_DEG", "MAX_UNCLEAR", "PALM_UP_TOL_DEG", "R_NOT_RAISED", "classify_hand",
           "decide", "merge"]
