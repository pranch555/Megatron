"""sign_drill.py - a guided accuracy test for the finger signs: prompt, record, score.

    cd d455_vision
    .venv/bin/python live_gestures.py --drill

WHY IT EXISTS. "Hit or miss" is not a number, and a threshold changed
without one is a guess. The drill asks for each sign in turn, ignores the
first SETTLE_S of each hold (moving the hand into place is not a miss), and
scores every frame after it: was a hand found at all, was it read as the
sign that was asked for, and if not, WHY not, in `hand_signs`' own words. It
also keeps the finger angles of the hand actually shown, so the ASSUMED
thresholds at the top of `hand_signs.py` can be replaced by measured ones.

THE STEPS, each READY_S of warning then HOLD_S of holding:

    OPEN_PALM, THUMB_UP, VICTORY   should fire STOP, FOLLOW, SCAN_AND_STORE
    FIST                           recognised, and fires nothing
    NONE, hands down               fires nothing; any sign read here is false

A fire during the warning counts for the step it belongs to, with a negative
time, because a hand already in place before the prompt is not a miss.

IT WAITS FOR YOU, then keeps evidence. The 21:15 drill started the moment
the camera opened and found no hand in the whole open-palm step, then fired
STOP half a second after it ended; nothing saved could say why. So the clock
starts only once a person or a hand has been seen for START_SEEN_S, one
annotated picture is saved at the middle of every hold, and every fire
keeps its source (arms, or which hand sign).
"""

from __future__ import annotations

import collections
import datetime as dt
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

import hand_signs as HS
from hand_signs import GV

STEPS = (
    (HS.S_OPEN_PALM, "open palm: all four fingers straight"),
    (HS.S_THUMB_UP, "thumbs up"),
    (HS.S_VICTORY, "V: index and middle up, the others curled"),
    (HS.S_FIST, "a fist"),
    (HS.S_NONE, "hands down, no sign"),
)
READY_S = 3.0
HOLD_S = 6.0
SETTLE_S = 1.0
START_SEEN_S = 1.0       # seen this long, continuously, before the clock starts

PLAIN = {HS.R_NO_HAND: "no hand found", HS.R_TOO_SMALL: "hand too small",
         HS.R_UNCLEAR: "fingers half bent", HS.R_THUMB: "thumb unclear",
         HS.R_NO_SIGN: "not one of the signs", HS.R_NOT_RAISED: "open hand not raised"}


@dataclass
class StepStats:
    sign: str
    frames: int = 0
    hand_found: int = 0
    read_right: int = 0
    reasons: collections.Counter = field(default_factory=collections.Counter)
    fired: List[tuple] = field(default_factory=list)
    angles: Dict[str, List[float]] = field(default_factory=lambda: {n: [] for n in HS.FINGER_ORDER})
    thumb_out: List[float] = field(default_factory=list)
    thumb_dir: List[float] = field(default_factory=list)
    hand_dir: List[float] = field(default_factory=list)


class Drill:
    def __init__(self, t0: float, steps=STEPS):
        self.t0 = float(t0)
        self.steps = steps
        self.stats = [StepStats(sign) for sign, _ in steps]
        self.stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self._snapped = set()

    def snapshot_due(self, t):
        """The file name for this step's picture, once, at the middle of its hold."""
        i, stage, _, into = self.where(t)
        if stage != "hold" or i in self._snapped or into < HOLD_S / 2:
            return None
        self._snapped.add(i)
        return f"drill_{self.stamp}_{i + 1}_{self.steps[i][0]}.jpg"

    def where(self, t):
        """(step index, 'ready' | 'hold' | 'done', seconds left in that stage, seconds into the hold)."""
        e = float(t) - self.t0
        per = READY_S + HOLD_S
        i = int(e // per)
        if i >= len(self.steps):
            return len(self.steps), "done", 0.0, 0.0
        into = e - i * per
        if into < READY_S:
            return i, "ready", READY_S - into, into - READY_S
        return i, "hold", per - into, into - READY_S

    def done(self, t) -> bool:
        return self.where(t)[1] == "done"

    def prompt(self, t):
        """(big line, small line) for the screen."""
        i, stage, left, _ = self.where(t)
        if stage == "done":
            return "DRILL DONE", "the report is in the terminal"
        sign, how = self.steps[i]
        name = "NO SIGN" if sign == HS.S_NONE else sign
        if stage == "ready":
            return f"NEXT: {name} in {left:.0f}", how
        return f"SHOW: {name}  {left:.0f}", how

    def record(self, t, hreads, ev):
        i, stage, _, into = self.where(t)
        if stage == "done":
            return
        s = self.stats[i]
        if ev is not None and ev.fired:
            src = ev.reading.rule if ev.reading is not None else ""
            s.fired.append((ev.command, round(into, 2), src))
        if stage != "hold" or into < SETTLE_S:
            return
        s.frames += 1
        hreads = list(hreads or [])
        if hreads:
            s.hand_found += 1
        biggest = (max(hreads, key=lambda h: h.palm_px if np.isfinite(h.palm_px) else -1)
                   if hreads else None)
        if s.sign == HS.S_NONE:
            # Hands down: the hand KEPT is the one read as a commanded sign if
            # any, so a false sign can be replayed. The 21:08 drill fired a
            # false STOP here and had kept nothing to show why.
            wrong = [h for h in hreads if h.command != GV.C_NONE]
            if wrong:
                s.reasons[f"read as {wrong[0].sign}"] += 1
                shown = wrong[0]
            else:
                s.read_right += 1
                shown = biggest
        else:
            match = [h for h in hreads if h.sign == s.sign]
            if match:
                s.read_right += 1
                shown = match[0]
            elif biggest is not None:
                shown = biggest
                s.reasons[f"read as {shown.sign}" if shown.sign != HS.S_NONE
                          else PLAIN.get(shown.reason, shown.reason)] += 1
            else:
                shown = None
                s.reasons["no hand found"] += 1
        self._keep(s, shown)

    @staticmethod
    def _keep(s, shown):
        """One entry per SCORED frame in EVERY list, None where there is no
        value, so frame k is the same frame in all of them and replay_drill.py
        can re-score it. The first drill skipped missing values instead, and
        its fist thumb directions came out 44 long for 50 frames."""
        def val(v):
            return float(v) if v is not None and np.isfinite(v) else None
        fd = shown.finger_deg if shown is not None else {}
        for n in HS.FINGER_ORDER:
            s.angles[n].append(val(fd.get(n)))
        s.thumb_out.append(val(shown.thumb_out_frac) if shown is not None else None)
        s.thumb_dir.append(val(shown.thumb_dir_deg) if shown is not None else None)
        s.hand_dir.append(val(shown.hand_dir_deg) if shown is not None else None)

    # -- the report ---------------------------------------------------------

    @staticmethod
    def _spread(v, fmt="{:.0f}"):
        v = [x for x in v if x is not None]
        if not v:
            return "-"
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        return f"{fmt.format(p50)} ({fmt.format(p10)}-{fmt.format(p90)})"

    def report(self) -> str:
        L = [f"FINGER SIGN DRILL {dt.datetime.now():%Y-%m-%d %H:%M}   "
             f"(frames scored after the first {SETTLE_S:.0f} s of each {HOLD_S:.0f} s hold)", ""]
        L.append(f"{'sign':12s} {'frames':>6s} {'hand found':>11s} {'read right':>11s}   "
                 f"{'fired':40s} misses")
        def src(f):
            return f" from {f[2]}" if len(f) > 2 and f[2] else ""
        for s in self.stats:
            want = HS.HAND_COMMANDS.get(s.sign, GV.C_NONE)
            if want != GV.C_NONE:
                hit = [f for f in s.fired if f[0] == want]
                fired = f"{want} at {hit[0][1]:.1f} s{src(hit[0])}" if hit else "NOT FIRED"
            else:
                fired = ("nothing (right)" if not s.fired
                         else "FIRED " + ", ".join(f"{f[0]}{src(f)}" for f in s.fired) + " (wrong)")
            n = max(s.frames, 1)
            misses = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in s.reasons.most_common(3)) or "-"
            found = "-" if s.sign == HS.S_NONE else f"{100 * s.hand_found / n:.0f}%"
            name = "NONE (down)" if s.sign == HS.S_NONE else s.sign
            L.append(f"{name:12s} {s.frames:6d} {found:>11s} {100 * s.read_right / n:10.0f}%   "
                     f"{fired:40s} {misses}")
        L += ["", "finger angles while each sign was shown, deg: median (10th-90th percentile)"]
        L.append(f"{'sign':12s} " + " ".join(f"{n:>15s}" for n in HS.FINGER_ORDER)
                 + f" {'thumb out':>17s} {'thumb from up':>15s} {'hand from up':>15s}")
        for s in self.stats:
            name = "NONE (down)" if s.sign == HS.S_NONE else s.sign
            L.append(f"{name:12s} " + " ".join(f"{self._spread(s.angles[n]):>15s}" for n in HS.FINGER_ORDER)
                     + f" {self._spread(s.thumb_out, '{:.2f}'):>17s} {self._spread(s.thumb_dir):>15s}"
                     + f" {self._spread(s.hand_dir):>15s}")
        L += ["", f"thresholds now: straight >= {HS.FINGER_STRAIGHT_DEG:.0f}, curled <= "
                  f"{HS.FINGER_CURLED_DEG:.0f}, one unclear allowed: {HS.MAX_UNCLEAR}, thumb up within "
                  f"{HS.THUMB_VERTICAL_TOL_DEG:.0f} deg (refused to {HS.THUMB_SIDE_DEG:.0f}) and out >= "
                  f"{HS.THUMB_OUT_FRAC}, fist every finger <= {HS.FIST_TIGHT_DEG:.0f}, open palm raised within "
                  f"{HS.PALM_UP_TOL_DEG:.0f} deg, palm >= {HS.MIN_PALM_PX:.0f} px"]
        return "\n".join(L)

    def as_dict(self) -> dict:
        return {"when": dt.datetime.now().isoformat(timespec="seconds"),
                "thresholds": {"straight_deg": HS.FINGER_STRAIGHT_DEG, "curled_deg": HS.FINGER_CURLED_DEG,
                               "max_unclear": HS.MAX_UNCLEAR, "palm_up_tol_deg": HS.PALM_UP_TOL_DEG,
                               "fist_tight_deg": HS.FIST_TIGHT_DEG,
                               "thumb_out": HS.THUMB_OUT_FRAC, "thumb_side_deg": HS.THUMB_SIDE_DEG,
                               "thumb_vertical_tol_deg": HS.THUMB_VERTICAL_TOL_DEG,
                               "min_palm_px": HS.MIN_PALM_PX, "bridge_s": HS.BRIDGE_S},
                "steps": [{"sign": s.sign, "frames": s.frames, "hand_found": s.hand_found,
                           "read_right": s.read_right, "reasons": dict(s.reasons),
                           "fired": [list(f) for f in s.fired],
                           # 0.01 deg, not 0.1: the first drill's open-palm fingers sat ON the
                           # 150 line, and 0.1 rounding flipped 2 of 42 frames on replay
                           "angles": {k: [_r(x, 2) for x in v] for k, v in s.angles.items()},
                           "thumb_out": [_r(x, 4) for x in s.thumb_out],
                           "thumb_dir": [_r(x, 2) for x in s.thumb_dir],
                           "hand_dir": [_r(x, 2) for x in s.hand_dir]} for s in self.stats]}


def _r(x, n):
    return None if x is None else round(x, n)


def save(drill: Drill, folder: str, hand_back=None):
    """Write the report (.txt) and the raw numbers (.json); returns the .txt path."""
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, f"drill_{drill.stamp}")      # same stamp as its pictures
    with open(stem + ".txt", "w") as f:
        f.write(drill.report() + "\n")
    with open(stem + ".json", "w") as f:
        json.dump(drill.as_dict(), f)
    if hand_back:
        for p in (folder, stem + ".txt", stem + ".json"):
            hand_back(p)
    return stem + ".txt"
