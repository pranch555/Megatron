"""face_enroll.py - enrolling a face the way a phone does: every side, one at a time.

    python tests/test_face_enroll.py
    python vision_node.py --source d455 --enroll "Pranav" --consent-on-file --view

WHAT THIS IS. The decisions behind `vision_node.enroll`, with no camera and no
model in them. A ring of `N_RING` segments is drawn around the face, and each
one turns GREEN when the head has pointed that way and a view was taken:

    1  look straight at the camera     the neutral pose is learned, then
                                       CENTER_SAMPLES straight-on views
    2  roll the head slowly round      each new direction fills ONE segment,
                                       and only once: a direction already
                                       green is never taken again

Pointing the same way twice adds nothing a template does not already hold,
which is what the old fixed-interval enrolment did whenever the head paused.

THE PACE IS DELIBERATE. A segment is taken only after the head has stayed in
it for `HOLD_S`, never sooner than `CAPTURE_GAP_S` after the last one, and
only when the face is as SHARP as the straight-on views were (`SHARP_FRAC`):
a head that is moving blurs, and a blurred template is a permanently worse
gallery.

-- HOW THE HEAD'S DIRECTION IS READ -------------------------------------------

From YuNet's five landmarks (two eyes, nose tip, two mouth corners), with no
extra model. The nose tip stands about 30 mm in front of the eyes, which are
about 63 mm apart, so turning the head by `yaw` moves the nose sideways
against the eye line by

    (nose offset along the eye line) / (eye spacing)  =  (30 / 63) tan(yaw)
                                                      =  YAW_K tan(yaw)

and nodding moves it along the eye-to-mouth line by about PITCH_K tan(pitch)
of that line's length, measured against the person's OWN neutral, because
where a nose sits between eyes and mouth differs from face to face. Both
constants are ASSUMED generic geometry, not a measurement of anybody; they
only have to sort a head into one of twelve directions, and a direction
error of a few degrees moves no segment boundary that matters.

The ring is drawn MIRRORED, as a phone's front camera is, so turning to your
left fills the segment on the left of the screen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# -- the ring -------------------------------------------------------------------

N_RING = 12              # segments round the face, 30 degrees of direction each
CENTER_SAMPLES = 3       # straight-on views: the ones that recognise from afar

# How far the head must turn, in degrees off its own neutral, for a ring view.
# Under RING_MIN it is still "straight on". Past RING_MAX the landmarks are
# guesses (the far eye is half hidden) and SFace's alignment warps a face it
# cannot see. ASSUMED, the usual working range of 5-point alignment.
RING_MIN_DEG = 12.0
RING_MAX_DEG = 40.0

# Straight on, for the neutral and the centre views: within this of neutral.
CENTER_MAX_DEG = 6.0
NEUTRAL_FRAMES = 6       # frames averaged for the neutral pose

# The pace. HOLD_S in one segment before it is taken, CAPTURE_GAP_S between
# any two takes. Twelve segments at the floor of both is about 9 s; a person
# rolling their head slowly takes 20 to 30.
HOLD_S = 0.30
CAPTURE_GAP_S = 0.50

# A view is taken only if its face is at least this fraction as sharp as the
# straight-on views (variance of the Laplacian, at a fixed size).
SHARP_FRAC = 0.5

# Enrolment faces must be close: a small template is a permanently worse one.
MIN_FACE_PX = 80.0

TIMEOUT_S = 120.0
# On a timeout the views are KEPT if this many segments are green and the
# centre is complete; under it nothing is saved and the person tries again.
MIN_RING_TO_SAVE = 9

# Head geometry, ASSUMED (see the header): nose tip 30 mm in front of the
# eyes, eyes 63 mm apart, and 30 mm against a 70 mm eye-to-mouth drop.
YAW_K = 30.0 / 63.0
PITCH_K = 0.40

# Ring index to a word, for the console. Index 0 is the screen's right and
# they run clockwise on screen, 30 degrees apart.
SIDE_NAMES = ("right", "down-right", "down-right", "down", "down-left",
              "down-left", "left", "up-left", "up-left", "up", "up-right",
              "up-right")


# -- reading a face ---------------------------------------------------------------

@dataclass(frozen=True)
class HeadReading:
    """Where one face points, in IMAGE terms (not mirrored).

    `yaw_deg` is + when the nose has moved toward the image's RIGHT, which on
    a person facing the camera is them turning to THEIR left. `v` is where the
    nose sits between the eye line (0) and the mouth line (1).
    """

    yaw_deg: float
    v: float
    ok: bool = True


def head_reading(raw: Any) -> HeadReading:
    """From YuNet's 15 numbers: box, right eye, left eye, nose tip, right
    mouth corner, left mouth corner, score. The eyes are sorted by x, so the
    answer does not depend on whose right YuNet means."""
    r = np.asarray(raw, dtype=np.float64).ravel()
    if r.size < 14 or not np.all(np.isfinite(r[4:14])):
        return HeadReading(0.0, 0.0, ok=False)
    e1, e2 = r[4:6], r[6:8]
    nose = r[8:10]
    mouth = 0.5 * (r[10:12] + r[12:14])
    a, b = (e1, e2) if e1[0] <= e2[0] else (e2, e1)
    eye_vec = b - a
    d = float(np.linalg.norm(eye_vec))
    if d <= 1e-6:
        return HeadReading(0.0, 0.0, ok=False)
    ux = eye_vec / d
    uy = np.array([-ux[1], ux[0]])            # toward the mouth, image down
    mid = 0.5 * (a + b)
    h = float((nose - mid) @ ux) / d
    drop = float((mouth - mid) @ uy)
    if drop <= 1e-6:
        return HeadReading(0.0, 0.0, ok=False)
    v = float((nose - mid) @ uy) / drop
    return HeadReading(math.degrees(math.atan(h / YAW_K)), v)


def sharpness(gray: np.ndarray, size: int = 96) -> float:
    """Variance of the Laplacian of a face crop, resampled to `size` square so
    a near face and a far one are judged alike. Pure numpy."""
    g = np.asarray(gray, dtype=np.float64)
    if g.ndim == 3:
        g = g.mean(axis=2)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    ys = np.linspace(0, g.shape[0] - 1, size).round().astype(int)
    xs = np.linspace(0, g.shape[1] - 1, size).round().astype(int)
    g = g[ys][:, xs]
    lap = (-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


# -- the guide ------------------------------------------------------------------

@dataclass
class Step:
    """What `look` decided about one frame. `take` means compute this face's
    embedding and hand it to `commit`; `slot` is "center" or a ring index."""

    take: bool = False
    slot: Any = None
    note: str = ""


@dataclass
class EnrollGuide:
    """Neutral, then the centre, then the ring. No clock: `t` is passed in."""

    match_cos: float = 0.363
    phase: str = "neutral"                      # neutral, center, ring, done
    filled: List[bool] = field(default_factory=lambda: [False] * N_RING)
    centers: int = 0
    embeddings: List[np.ndarray] = field(default_factory=list)
    slots: List[Any] = field(default_factory=list)
    dot: Optional[Tuple[float, float]] = None   # mirrored (dx, dy), degrees
    note: str = "look straight at the camera"
    _neutral: List[Tuple[float, float]] = field(default_factory=list)
    _yaw0: float = 0.0
    _v0: float = 0.0
    _sharp_ref: List[float] = field(default_factory=list)
    _hold_slot: Any = None
    _hold_t: float = -math.inf
    _last_take: float = -math.inf

    # -- reading -------------------------------------------------------------

    @property
    def done(self) -> bool:
        return self.phase == "done"

    @property
    def ring_count(self) -> int:
        return sum(self.filled)

    def complete_enough(self) -> bool:
        """Worth saving on a timeout: the centre done and most of the ring."""
        return (self.centers >= CENTER_SAMPLES
                and self.ring_count >= MIN_RING_TO_SAVE)

    def direction(self, r: HeadReading) -> Tuple[float, float]:
        """(dx, dy) in degrees off neutral, MIRRORED like a phone's preview:
        dx < 0 is the person turned to THEIR left (the left of the screen),
        dy < 0 is them looking up."""
        dx = -(r.yaw_deg - self._yaw0)
        dy = math.degrees(math.atan((r.v - self._v0) / PITCH_K))
        return dx, dy

    @staticmethod
    def slot_of(dx: float, dy: float) -> int:
        """Ring index, 0 = screen right, counting clockwise on screen (dy is
        down), each N_RING-th of the circle."""
        ang = math.atan2(dy, dx) % (2.0 * math.pi)
        return int(round(ang / (2.0 * math.pi / N_RING))) % N_RING

    # -- deciding ------------------------------------------------------------

    def look(self, t: float, face_px: float, raw: Any, sharp: float,
             n_faces: int = 1) -> Step:
        """One frame's face. Decides whether to take it, and where it goes."""
        if self.done:
            return Step(note="done")
        if n_faces != 1:
            return self._say(Step(note="no face in view" if n_faces == 0 else
                                  f"{n_faces} faces in view, need exactly one"))
        if face_px < MIN_FACE_PX:
            return self._say(Step(note=f"come closer (face {face_px:.0f} px, "
                                       f"need {MIN_FACE_PX:.0f})"))
        r = head_reading(raw)
        if not r.ok:
            return self._say(Step(note="cannot read the face's landmarks"))

        if self.phase == "neutral":
            self._neutral.append((r.yaw_deg, r.v))
            if len(self._neutral) >= NEUTRAL_FRAMES:
                ys, vs = zip(*self._neutral)
                self._yaw0, self._v0 = float(np.median(ys)), float(np.median(vs))
                self.phase = "center"
            return self._say(Step(note="look straight at the camera"))

        dx, dy = self.direction(r)
        self.dot = (dx, dy)
        mag = math.hypot(dx, dy)
        if self.phase == "center":
            if mag > CENTER_MAX_DEG:
                return self._say(Step(note="look straight at the camera"))
            return self._hold(t, "center", ok_sharp=True)

        if mag < RING_MIN_DEG:
            return self._say(Step(note="slowly move your head in a circle"))
        if mag > RING_MAX_DEG:
            return self._say(Step(note="not so far, a little back"))
        slot = self.slot_of(dx, dy)
        if self.filled[slot]:
            return self._say(Step(note="keep moving round to the grey part"))
        ref = float(np.median(self._sharp_ref)) if self._sharp_ref else 0.0
        return self._hold(t, slot, ok_sharp=sharp >= SHARP_FRAC * ref)

    def _hold(self, t: float, slot: Any, ok_sharp: bool) -> Step:
        if slot != self._hold_slot:
            self._hold_slot, self._hold_t = slot, float(t)
        if not ok_sharp:
            return self._say(Step(note="hold still a moment, it is blurred"))
        if t - self._hold_t < HOLD_S or t - self._last_take < CAPTURE_GAP_S:
            return Step(slot=slot, note="hold")
        return Step(take=True, slot=slot, note="taking")

    def commit(self, t: float, step: Step, embedding: np.ndarray,
               sharp: float) -> bool:
        """The face's embedding, for a `look` that said take. False when it
        does not look like the same person as the views already taken, which
        is how nobody else ends up in the gallery."""
        e = np.asarray(embedding, dtype=np.float64).ravel()
        e = e / max(float(np.linalg.norm(e)), 1e-12)
        if self.embeddings and float(np.max(np.vstack(self.embeddings) @ e)) \
                < self.match_cos:
            self.note = "that does not look like the same person, skipped"
            return False
        self.embeddings.append(e)
        self.slots.append(step.slot)
        self._last_take = float(t)
        self._hold_slot = None
        if step.slot == "center":
            self.centers += 1
            self._sharp_ref.append(float(sharp))
            if self.centers >= CENTER_SAMPLES:
                self.phase = "ring"
                self.note = "now slowly move your head in a circle"
        else:
            self.filled[int(step.slot)] = True
            self.note = f"got {SIDE_NAMES[int(step.slot)]}"
            if all(self.filled):
                self.phase = "done"
                self.note = "done"
        return True

    def _say(self, step: Step) -> Step:
        if step.note:
            self.note = step.note
        return step

    def progress(self) -> Dict[str, Any]:
        return {"phase": self.phase,
                "center": f"{self.centers}/{CENTER_SAMPLES}",
                "ring": f"{self.ring_count}/{N_RING}", "note": self.note}


__all__ = ["CAPTURE_GAP_S", "CENTER_MAX_DEG", "CENTER_SAMPLES", "EnrollGuide",
           "HOLD_S", "HeadReading", "MIN_FACE_PX", "MIN_RING_TO_SAVE", "N_RING",
           "NEUTRAL_FRAMES", "PITCH_K", "RING_MAX_DEG", "RING_MIN_DEG",
           "SHARP_FRAC", "SIDE_NAMES", "Step", "TIMEOUT_S", "YAW_K",
           "head_reading", "sharpness"]
