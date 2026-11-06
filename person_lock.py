"""person_lock.py - who the camera is locked on, and where to aim at them.

    cd /mnt/ssd/Megatron          (the Jetson; ~/Megatron on the Pi)
    python3 tests/test_person_lock.py

WHAT THIS IS. The answer to "which of these people is mine", kept across
frames. The vision node locks on when an enrolled person makes the LOCK sign
(a hand flat on the chest, `gesture_vocab.C_LOCK`), and from then on:

    the gimbal points at that person, wherever the AMR drives  (gimbal_tracker)
    only that person's signs count, STOP excepted          (face_id.CommandGate)

Making the LOCK sign again releases it, and so does losing the person for
`LOCK_GIVE_UP_S`.

-- THREE STATES ------------------------------------------------------------

    UNLOCKED   nobody. The gimbal goes home.
    LOCKED     the locked track is in view this frame.
    SEARCHING  it is not. The gimbal holds where they were last seen, then
               sweeps gently around it, and the lock is given up after
               LOCK_GIVE_UP_S.

-- RE-FINDING IS BY FACE, NEVER BY PLACE -----------------------------------

A track that drops for a second (turning round, someone walking between) comes
back as a NEW track with no identity, which is `face_id.PersonTracker`'s rule:
permission never moves from one body to another. The lock follows the new
track only once it is recognised as the same enrolled name. Re-finding
"whoever is now standing where they were" would hand the camera, and with it
the command gate, to whoever stepped into the spot.

The same reasoning runs the other way. While LOCKED, if strangers' faces
outvote the locked track's identity (`IdentityVote.revoked`), the body under
that track is somebody else, so the lock lets go of the track and searches
for the name. A face that is merely turned away does not do that: an identity
that EXPIRED is a person looking elsewhere, and the lock keeps following the
body.

`require_identity=False` (the vision node's --anyone) has no names to go by,
so re-finding falls back to the nearest person to where the locked one was
last seen. That mode is for testing the signs alone and nothing else.

Nothing here reads a clock, opens a camera or moves a servo. Time arrives as
`t` on the vision node's clock, the same one every other duration there is a
difference of.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import face_id as FI
import gesture_detector as GD

S_UNLOCKED = "UNLOCKED"
S_LOCKED = "LOCKED"
S_SEARCHING = "SEARCHING"

STATES = (S_UNLOCKED, S_LOCKED, S_SEARCHING)

# How long the lock survives with the person out of view. ASSUMED, not
# measured: long enough to walk round the AMR or be blocked by somebody for a
# while, which the gimbal can turn to follow, and short enough that a person
# who has walked away does not keep the camera and the command gate for the
# rest of the session. Making the LOCK sign again re-locks in under a second.
LOCK_GIVE_UP_S = 20.0

# Where on the person to aim, as a drop below the shoulder line in shoulder
# widths. DERIVED from what has to stay in frame. The signs need both wrists
# in shot (`gesture_vocab` refuses `keypoints-outside-the-frame`): a raised
# wrist is about 1.2 shoulder widths ABOVE the shoulders, the hips about 1.2
# BELOW. Aiming 0.25 below the shoulders puts the frame's centre between the
# two, a little nearer the hands, because a lost hand costs a sign and a lost
# hip costs nothing. On the D455's colour stream (58 deg vertical at 1280 x
# 720) a raised hand then stays in shot from about 1.2 m out.
AIM_DROP_FRAC = 0.25

# Head keypoints decide nothing here; shoulders are believed from this, which
# is face_id's HEAD_KP_MIN. Aiming only needs to be roughly right.
AIM_KP_MIN = FI.HEAD_KP_MIN

# --anyone mode only: how far from the last aim point, in the locked person's
# own shoulder widths, a new skeleton may be and still be taken as them.
REACQUIRE_ANYONE_FRAC = 1.5


def aim_point(pose: GD.PoseDetection) -> Optional[Tuple[float, float, float]]:
    """(u, v, shoulder_px): where to point the camera at this person, in the
    pixels of the frame the pose came from, and the scale it was measured at.

    From the shoulders when both are believable, else from the box: the top
    third of a person's box is where their chest is. None for a degenerate
    box, which is not a person anyone can aim at.
    """
    xy = np.asarray(pose.xy, dtype=np.float64)
    conf = np.asarray(pose.conf, dtype=np.float64)
    ls, rs = GD.KP_L_SHOULDER, GD.KP_R_SHOULDER
    if conf[ls] >= AIM_KP_MIN and conf[rs] >= AIM_KP_MIN:
        mid = 0.5 * (xy[ls] + xy[rs])
        s = float(np.linalg.norm(xy[ls] - xy[rs]))
        if s > 0.0 and np.all(np.isfinite(mid)):
            return float(mid[0]), float(mid[1] + AIM_DROP_FRAC * s), s
    x0, y0, x1, y1 = (float(v) for v in pose.box)
    if not (x1 > x0 and y1 > y0) or not all(map(math.isfinite, (x0, y0, x1, y1))):
        return None
    w = x1 - x0
    return 0.5 * (x0 + x1), y0 + (y1 - y0) / 3.0, 0.5 * w


@dataclass(frozen=True)
class LockEvent:
    """One transition, for the log and for the gimbal. `kind` is one of
    lock, unlock, searching, reacquired."""

    kind: str
    t: float
    name: str = ""
    track: int = 0
    why: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "track": self.track,
                "why": self.why}


class PersonLock:
    """The lock. `update` once per frame after identities are voted, `lock` and
    `release` when something asks, `drain` for the transitions since the last
    call. Never raises for anything a frame can contain."""

    def __init__(self, *, require_identity: bool = True,
                 give_up_s: float = LOCK_GIVE_UP_S):
        self.require_identity = bool(require_identity)
        self.give_up_s = float(give_up_s)
        self.state = S_UNLOCKED
        self.name = ""
        self.track = 0
        self.t_locked = -math.inf
        self.t_seen = -math.inf
        self.last_aim: Optional[Tuple[float, float, float]] = None
        self.locks = 0
        self.reacquires = 0
        self._events: List[LockEvent] = []

    # ------------------------------------------------------------------ api

    @property
    def active(self) -> bool:
        return self.state != S_UNLOCKED

    def lock(self, t: float, track: int, name: str, why: str) -> Tuple[bool, str]:
        """Lock on one track. (ok, sentence). Refused for a person with no
        name while names are required: the lock is permission to give orders,
        and nobody unrecognised gets that."""
        if self.require_identity and not name:
            return False, "not recognised, so not locked"
        self.state = S_LOCKED
        self.name = str(name)
        self.track = int(track)
        self.t_locked = self.t_seen = float(t)
        self.last_aim = None
        self.locks += 1
        self._emit("lock", t, why)
        who = self.name or f"track {self.track}"
        return True, f"locked on {who}"

    def release(self, t: float, why: str) -> bool:
        """Let go. False if there was nothing to let go of."""
        if self.state == S_UNLOCKED:
            return False
        self._emit("unlock", t, why)
        self.state = S_UNLOCKED
        self.name = ""
        self.track = 0
        self.last_aim = None
        return True

    def drain(self) -> List[LockEvent]:
        out, self._events = self._events, []
        return out

    def describe(self, t: float) -> Dict[str, Any]:
        d: Dict[str, Any] = {"state": self.state, "name": self.name,
                             "track": self.track}
        if self.active:
            d["locked_s"] = round(float(t) - self.t_locked, 1)
            d["unseen_s"] = round(max(0.0, float(t) - self.t_seen), 1)
        return d

    # --------------------------------------------------------------- update

    def update(self, t: float,
               pairs: Sequence[Tuple[FI.PersonTrack, GD.PoseDetection]]
               ) -> Optional[Tuple[FI.PersonTrack, GD.PoseDetection]]:
        """The locked (track, pose) this frame, or None. Moves between LOCKED
        and SEARCHING, re-finds by name, and gives up. Call it AFTER the
        identity votes for this frame, so a re-find sees this frame's faces."""
        if self.state == S_UNLOCKED:
            return None
        now = float(t)
        for k, p in pairs:
            if k.id != self.track:
                continue
            if self._taken_by_someone_else(k, now):
                # Strangers' faces outvoted this track: the body is not ours
                # any more. Drop the TRACK, keep the NAME, and search.
                self.track = -1
                break
            return self._seen(now, k, p)
        found = self._refind(now, pairs)
        if found is not None:
            return found
        if self.state == S_LOCKED:
            self.state = S_SEARCHING
            self._emit("searching", now, "the locked person is out of view")
        if now - self.t_seen > self.give_up_s:
            self.release(now, f"not seen for {self.give_up_s:.0f} s")
        return None

    # -------------------------------------------------------------- helpers

    def _taken_by_someone_else(self, k: FI.PersonTrack, t: float) -> bool:
        if not self.require_identity or not self.name:
            return False
        who = k.identity(t)
        if who and who != self.name:
            return True
        return bool(getattr(k.vote, "revoked", False))

    def _seen(self, t: float, k: FI.PersonTrack, p: GD.PoseDetection
              ) -> Tuple[FI.PersonTrack, GD.PoseDetection]:
        if self.state == S_SEARCHING:
            self.reacquires += 1
            self._emit("reacquired", t, "back in view")
        self.state = S_LOCKED
        self.track = k.id
        self.t_seen = t
        aim = aim_point(p)
        if aim is not None:
            self.last_aim = aim
        return k, p

    def _refind(self, t: float,
                pairs: Sequence[Tuple[FI.PersonTrack, GD.PoseDetection]]
                ) -> Optional[Tuple[FI.PersonTrack, GD.PoseDetection]]:
        if self.require_identity:
            if not self.name:
                return None
            for k, p in pairs:
                if k.identity(t) == self.name and not k.vote.revoked:
                    return self._seen(t, k, p)
            return None
        # --anyone: nearest to where they were, within a few shoulder widths.
        if self.last_aim is None:
            return None
        u0, v0, s0 = self.last_aim
        best, best_d = None, math.inf
        for k, p in pairs:
            a = aim_point(p)
            if a is None:
                continue
            d = math.hypot(a[0] - u0, a[1] - v0)
            if d < best_d:
                best, best_d = (k, p), d
        if best is None or best_d > REACQUIRE_ANYONE_FRAC * max(s0, 1.0):
            return None
        return self._seen(t, best[0], best[1])

    def _emit(self, kind: str, t: float, why: str) -> None:
        self._events.append(LockEvent(kind=kind, t=float(t), name=self.name,
                                      track=self.track, why=why))


__all__ = ["AIM_DROP_FRAC", "LOCK_GIVE_UP_S", "LockEvent", "PersonLock",
           "REACQUIRE_ANYONE_FRAC", "STATES", "S_LOCKED", "S_SEARCHING",
           "S_UNLOCKED", "aim_point"]
