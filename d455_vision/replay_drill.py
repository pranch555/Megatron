"""replay_drill.py - re-score a saved drill under hand_signs.py's rules, current or overridden.

    cd d455_vision
    .venv/bin/python replay_drill.py captures/drill_20261105-210141.json
    .venv/bin/python replay_drill.py captures/drill_20261105-210141.json --as-recorded
    .venv/bin/python replay_drill.py drill.json --straight 145 --curled 120 --thumb-in 0.6 --thumb-out 0.68

WHAT IT DOES. The drill keeps, for every frame it scored, the finger angles,
the thumb's distance and the thumb's direction of the hand that was shown.
`hand_signs.decide` needs nothing else, so a threshold can be tried on real
frames before it is tried on a person.

THE CHECK THAT IT MEASURES THE SAME THING. `--as-recorded` replays with the
thresholds the drill itself ran with, and must reproduce the drill's own
read-right counts frame for frame. It says MATCH or MISMATCH per sign; a
replay that does not match the live result is not evidence of anything.
It can only match while `decide()` keeps the SHAPE it had when the drill
ran, not just its numbers: the 21:01, 21:08 and 21:15 drills ran with a
thumb IN/OUT distance band that the 21:20 change replaced with a direction
rule, so they no longer match as recorded, and the script says so.

READ THE RESULT HONESTLY. Thresholds chosen from a drill and then scored on
that same drill are scored on the data that chose them, so a replay can only
say whether a change fits the frames already seen. The number that counts is
the NEXT drill, on frames the thresholds have never seen.

Drill files from before 2026-11-05 21:30 skipped a thumb direction instead of
storing null, so a step with a missing one cannot be lined up frame for
frame. The direction only matters on frames whose thumb is OUT; the script
counts those and says how many were scored without one.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys

import hand_signs as HS

OVERRIDES = (("straight", "FINGER_STRAIGHT_DEG", float), ("curled", "FINGER_CURLED_DEG", float),
             ("thumb_side", "THUMB_SIDE_DEG", float), ("thumb_out", "THUMB_OUT_FRAC", float),
             ("thumb_tol", "THUMB_VERTICAL_TOL_DEG", float), ("max_unclear", "MAX_UNCLEAR", int),
             ("palm_tol", "PALM_UP_TOL_DEG", float), ("fist_tight", "FIST_TIGHT_DEG", float))
RECORDED_KEYS = {"straight_deg": "FINGER_STRAIGHT_DEG", "curled_deg": "FINGER_CURLED_DEG",
                 "thumb_side_deg": "THUMB_SIDE_DEG", "thumb_out": "THUMB_OUT_FRAC",
                 "thumb_vertical_tol_deg": "THUMB_VERTICAL_TOL_DEG", "max_unclear": "MAX_UNCLEAR",
                 "palm_up_tol_deg": "PALM_UP_TOL_DEG", "fist_tight_deg": "FIST_TIGHT_DEG"}


def _nan(x):
    return float("nan") if x is None else float(x)


def replay(drill: dict):
    """[(step, frames, recorded right, replayed right or None, misses, frames with no thumb direction, note)]

    For the hands-down step, "right" means no commanded sign was read."""
    out = []
    for s in drill["steps"]:
        if not s["frames"]:
            continue
        n = s["frames"]
        ang, tout, tdir = s["angles"], s["thumb_out"], s["thumb_dir"]
        if len(ang[HS.FINGER_ORDER[0]]) != n:
            out.append((s["sign"], n, s["read_right"], None, collections.Counter(), 0,
                        "this file kept no hands for this step"))
            continue
        aligned = len(tdir) == n
        hdir = s.get("hand_dir")
        has_hdir = hdir is not None and len(hdir) == n
        note = "" if has_hdir else "no hand direction in this file: the raised-palm rule was not applied"
        right, misses, blind = 0, collections.Counter(), 0
        for k in range(n):
            deg = {f: _nan(ang[f][k]) for f in HS.FINGER_ORDER}
            to = _nan(tout[k])
            td = _nan(tdir[k]) if aligned else float("nan")
            if not aligned and HS._thumb_state(to) == HS.OUT:
                blind += 1
            sign, reason, _ = HS.decide(deg, to, td, _nan(hdir[k]) if has_hdir else None)
            if s["sign"] == HS.S_NONE:
                ok = HS.HAND_COMMANDS.get(sign, HS.GV.C_NONE) == HS.GV.C_NONE
            else:
                ok = sign == s["sign"]
            if ok:
                right += 1
            else:
                misses[f"read as {sign}" if sign != HS.S_NONE else reason] += 1
        out.append((s["sign"], n, s["read_right"], right, misses, blind, note))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("drill", help="a captures/drill_*.json")
    ap.add_argument("--as-recorded", action="store_true",
                    help="use the thresholds the drill ran with; must reproduce its counts")
    for flag, const, typ in OVERRIDES:
        ap.add_argument("--" + flag.replace("_", "-"), type=typ, default=None, help=f"override {const}")
    a = ap.parse_args(argv)
    d = json.load(open(a.drill))

    if a.as_recorded:
        HS.MAX_UNCLEAR = 0          # drills before MAX_UNCLEAR existed demanded all four fingers
        for k, const in RECORDED_KEYS.items():
            if k in d.get("thresholds", {}):
                setattr(HS, const, type(getattr(HS, const))(d["thresholds"][k]))
    for flag, const, _typ in OVERRIDES:
        v = getattr(a, flag)
        if v is not None:
            setattr(HS, const, v)

    print(f"replaying {a.drill}")
    if a.as_recorded and "thumb_in" in d.get("thresholds", {}):
        print("  NOTE: recorded with the old thumb IN/OUT band, which no longer exists;"
              " a MISMATCH on the thumb signs is expected and says nothing about the tool")
    print(f"  straight >= {HS.FINGER_STRAIGHT_DEG:g}, curled <= {HS.FINGER_CURLED_DEG:g}, "
          f"one-unclear allowance {HS.MAX_UNCLEAR}, thumb up within {HS.THUMB_VERTICAL_TOL_DEG:g} deg "
          f"(refused to {HS.THUMB_SIDE_DEG:g}) and out >= {HS.THUMB_OUT_FRAC:g}, "
          f"open palm raised within {HS.PALM_UP_TOL_DEG:g} deg\n")
    print(f"{'sign':11s} {'frames':>6s} {'drill':>7s} {'replay':>7s}   misses")
    ok, notes = True, set()
    for sign, n, rec, rep, misses, blind, note in replay(d):
        name = "NONE(down)" if sign == HS.S_NONE else sign
        if rep is None:
            print(f"{name:11s} {n:6d} {100 * rec / n:6.0f}% {'-':>7s}   ({note})")
            continue
        notes.add(note)
        tag = ""
        if a.as_recorded:
            tag = "  MATCH" if rep == rec else f"  MISMATCH ({rep} vs {rec})"
            ok &= rep == rec
        m = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in misses.most_common(3)) or "-"
        extra = f"   [{blind} frame(s) scored with no thumb direction]" if blind else ""
        print(f"{name:11s} {n:6d} {100 * rec / n:6.0f}% {100 * rep / n:6.0f}%   {m}{tag}{extra}")
    for note in sorted(x for x in notes if x):
        print(f"\nnote: {note}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
