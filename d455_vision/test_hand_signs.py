"""test_hand_signs.py - every finger sign, every refusal and the merge, on synthetic hands.

    cd d455_vision
    .venv/bin/python test_hand_signs.py

No camera and no MediaPipe: hands are built from joint angles, so each case
says exactly what it is. A finger bends at its middle joint TOWARD the
camera (-z), which is how a real finger curls in front of a lens, and is
the case that makes the 3D shape matter (group 7).
"""

from __future__ import annotations

import math
import sys

import numpy as np

import hand_signs as HS
from hand_signs import GV

FAILS = []


def check(name, cond):
    print(f"    {'ok  ' if cond else 'FAIL'} {name}")
    if not cond:
        FAILS.append(name)


# -- the synthetic hand ----------------------------------------------------

MCP = {"index": (0.3, -1.0), "middle": (0.1, -1.05), "ring": (-0.1, -1.0), "little": (-0.3, -0.9)}
PALM_UNITS = math.hypot(*MCP["middle"])           # wrist to middle knuckle
# flexion at the middle joint, deg; the finger's angle there is 180 minus it.
# "loose" (115 deg) is the resting hand of the 21:27 drill: curled enough for
# the loose fist-family test, not enough to be a FIST.
BEND = {"straight": 0.0, "relaxed": 50.0, "loose": 65.0, "curled": 130.0}
THUMBS = {   # base, knuckle, IP joint, tip
    "out": [(0.25, -0.15), (0.5, -0.4), (0.75, -0.55), (1.0, -0.7)],
    "in": [(0.25, -0.15), (0.4, -0.4), (0.4, -0.65), (0.25, -0.8)],
}


def build(fingers, thumb="out", scale=100.0, rot_deg=0.0, squash_y=1.0, world=True):
    """A hand with the wrist at (640, 400). `fingers` maps each finger to a
    BEND key (missing ones are straight). `rot_deg` turns the whole hand in
    the image plane; `squash_y` flattens only the IMAGE, as tilting the hand
    toward the camera does, and leaves the 3D shape alone."""
    p = np.zeros((21, 3))
    for k, xy in enumerate(THUMBS[thumb], start=1):
        p[k, :2] = xy
    for name, (mcp, pip, dip, tip) in HS.FINGERS.items():
        b = math.radians(BEND[fingers.get(name, "straight")])
        d2 = np.array([0.0, -math.cos(b), -math.sin(b)])
        p[mcp] = (*MCP[name], 0.0)
        p[pip] = p[mcp] + 0.45 * np.array([0.0, -1.0, 0.0])
        p[dip] = p[pip] + 0.27 * d2
        p[tip] = p[dip] + 0.23 * d2
    t = math.radians(rot_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    p[:, :2] = p[:, :2] @ rot.T
    img = p[:, :2].copy()
    img[:, 1] *= squash_y
    img = img * scale + np.array([640.0, 400.0])
    return HS.Hand(image_xy=img, world_xyz=p if world else None, score=0.9)


def thumb_rot(target_deg):
    """The in-plane turn that points the 'out' thumb at `target_deg`
    (image angle, -90 is straight up because y grows downward)."""
    k, t = np.array(THUMBS["out"][1]), np.array(THUMBS["out"][3])
    v = t - k
    return target_deg - math.degrees(math.atan2(v[1], v[0]))


FIST = {n: "curled" for n in HS.FINGER_ORDER}


def main() -> int:
    print("1  open palm is STOP, with the thumb out or in")
    r = HS.classify_hand(build({}, "out"))
    check("four straight, thumb out -> OPEN_PALM -> STOP", r.sign == HS.S_OPEN_PALM and r.command == GV.C_STOP)
    r = HS.classify_hand(build({}, "in"))
    check("four straight, thumb in -> still OPEN_PALM", r.sign == HS.S_OPEN_PALM)
    check("a straight finger measures 180 deg", abs(r.finger_deg["index"] - 180.0) < 1e-6)

    print("2  the thumb signs")
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90)))
    check("fist, thumb out and up -> THUMB_UP -> FOLLOW", r.sign == HS.S_THUMB_UP and r.command == GV.C_FOLLOW)
    check("its direction reads 0 deg from up", abs(r.thumb_dir_deg) < 1e-6)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(90)))
    check("fist, thumb out and down -> THUMB_DOWN, no command",
          r.sign == HS.S_THUMB_DOWN and r.command == GV.C_NONE)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(0)))
    check("fist, thumb out but sideways -> FIST (a fist's thumb points across: 88 to 157 deg measured)",
          r.sign == HS.S_FIST and r.command == GV.C_NONE)
    r = HS.classify_hand(build(FIST, "in"))
    check("fist, thumb tucked -> FIST, no command", r.sign == HS.S_FIST and r.command == GV.C_NONE)
    check(f"that tucked thumb points UP ({r.thumb_dir_deg:.0f} deg) and is still a FIST: "
          f"{r.thumb_out_frac:.2f} palms is under the {HS.THUMB_OUT_FRAC} floor",
          r.thumb_dir == HS.UP and r.thumb == HS.IN and r.sign == HS.S_FIST)

    LOOSE = {n: "loose" for n in HS.FINGER_ORDER}
    r = HS.classify_hand(build(LOOSE, "out", rot_deg=thumb_rot(0)))
    check("a hand loosely closed at rest (fingers 115 deg) is NO sign, not FIST: the 21:27 complaint",
          r.sign == HS.S_NONE and r.reason == HS.R_NO_SIGN and "loosely" in r.detail)
    r = HS.classify_hand(build(LOOSE, "out", rot_deg=thumb_rot(-90)))
    check("the same loose fist with the thumb straight up is still THUMB_UP", r.sign == HS.S_THUMB_UP)
    tight = {n: HS.FIST_TIGHT_DEG for n in HS.FINGER_ORDER}
    check("the tight-fist limit is inclusive",
          HS.decide(tight, 0.2, 100.0, 5.0)[0] == HS.S_FIST
          and HS.decide({**tight, "little": HS.FIST_TIGHT_DEG + 0.01}, 0.2, 100.0, 5.0)[0] == HS.S_NONE)

    print("3  victory and pointing")
    r = HS.classify_hand(build({"ring": "curled", "little": "curled"}, "in"))
    check("index and middle straight -> VICTORY -> SCAN_AND_STORE",
          r.sign == HS.S_VICTORY and r.command == GV.C_SCAN_AND_STORE)
    r = HS.classify_hand(build({"middle": "curled", "ring": "curled", "little": "curled"}, "in"))
    check("index alone -> POINTING, no command", r.sign == HS.S_POINTING and r.command == GV.C_NONE)

    print("4  one unclear finger is allowed, two are refused and named")
    r = HS.classify_hand(build({"ring": "relaxed"}))
    check("half bent measures 130 deg, inside the band",
          abs(r.finger_deg["ring"] - 130.0) < 1e-6 and r.fingers["ring"] == HS.UNCLEAR)
    check("an open palm with one half-bent finger is still OPEN_PALM", r.sign == HS.S_OPEN_PALM)
    r = HS.classify_hand(build({"ring": "relaxed", "little": "relaxed"}))
    check("two half-bent -> fingers-unclear naming both and nothing else",
          r.reason == HS.R_UNCLEAR and "ring" in r.detail and "little" in r.detail and "index" not in r.detail)
    up = thumb_rot(-90)
    r = HS.classify_hand(build({**FIST, "ring": "relaxed"}, "out", rot_deg=up))
    check("thumbs up with the ring finger half bent (the measured case) -> THUMB_UP", r.sign == HS.S_THUMB_UP)
    r = HS.classify_hand(build({**FIST, "ring": "straight"}, "out", rot_deg=up))
    check("thumbs up with a finger STRAIGHT is not THUMB_UP", r.sign != HS.S_THUMB_UP)
    r = HS.classify_hand(build({**FIST, "ring": "relaxed", "little": "relaxed"}, "out", rot_deg=up))
    check("thumbs up with two half bent is refused", r.reason == HS.R_UNCLEAR)
    r = HS.classify_hand(build({"index": "curled", "ring": "relaxed"}))
    check("an open palm with a finger CURLED is not OPEN_PALM", r.sign != HS.S_OPEN_PALM)
    r = HS.classify_hand(build({"index": "curled"}))
    check("clear fingers in no sign's pattern -> no-sign-matched", r.reason == HS.R_NO_SIGN)
    check("no hand -> no-hand", HS.classify_hand(None).reason == HS.R_NO_HAND)

    print("5  the size gate is derived and inclusive")
    check(f"MIN_PALM_PX is 40.1 ({HS.MIN_PALM_PX:.2f})", abs(HS.MIN_PALM_PX - 40.1) < 0.05)
    at = HS.MIN_PALM_PX / PALM_UNITS * (1 + 1e-9)
    check("a palm exactly at the gate is read", HS.classify_hand(build({}, scale=at)).sign == HS.S_OPEN_PALM)
    r = HS.classify_hand(build({}, scale=at * 0.99))
    check("1% under it is refused as hand-too-small, saying come closer",
          r.reason == HS.R_TOO_SMALL and "closer" in r.detail)

    print("6  turning the hand in the picture, and the raised palm")
    r = HS.classify_hand(build({}))
    check(f"an upright open palm points {r.hand_dir_deg:.1f} deg from up and is OPEN_PALM",
          r.hand_dir_deg < 10 and r.sign == HS.S_OPEN_PALM)
    r = HS.classify_hand(build({}, rot_deg=90))
    check("turned 90 deg its four fingers still read straight (the angles do not care)",
          all(v == HS.STRAIGHT for v in r.fingers.values()))
    check("but it is refused as not raised, saying hold the palm up",
          r.reason == HS.R_NOT_RAISED and "palm up" in r.detail)
    r = HS.classify_hand(build({}, rot_deg=180))
    check("a hand hanging down (the false STOP of the 21:08 drill) is refused", r.reason == HS.R_NOT_RAISED)
    straight = {n: 180.0 for n in HS.FINGER_ORDER}
    check("the raised limit is inclusive",
          HS.decide(straight, 0.7, 50.0, HS.PALM_UP_TOL_DEG)[0] == HS.S_OPEN_PALM
          and HS.decide(straight, 0.7, 50.0, HS.PALM_UP_TOL_DEG + 0.01)[1] == HS.R_NOT_RAISED)
    check("no hand direction at all (a drill file from before it was kept) skips the rule",
          HS.decide(straight, 0.7, 50.0, None)[0] == HS.S_OPEN_PALM)
    check("a measured but undefined direction refuses",
          HS.decide(straight, 0.7, 50.0, float("nan"))[1] == HS.R_NOT_RAISED)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90)))
    check("a thumbs-up does not need a raised palm (its fist is sideways)", r.sign == HS.S_THUMB_UP)
    tol, side = HS.THUMB_VERTICAL_TOL_DEG, HS.THUMB_SIDE_DEG
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90 + tol - 1)))
    check(f"thumb {tol - 1:.0f} deg off vertical is still UP", r.sign == HS.S_THUMB_UP)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90 + tol + 1)))
    check(f"{tol + 1:.0f} deg is in the band: refused, saying point it straighter",
          r.reason == HS.R_THUMB and "straighter" in r.detail)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90 + side - 1)))
    check(f"{side - 1:.0f} deg still in the band", r.reason == HS.R_THUMB)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90 + side + 1)))
    check(f"{side + 1:.0f} deg is past it: a FIST, which commands nothing", r.sign == HS.S_FIST)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(90 - tol + 1)))
    check("and the same limit holds pointing down: THUMB_DOWN", r.sign == HS.S_THUMB_DOWN)

    print("7  why the finger angles come from the 3D shape")
    flat = HS.classify_hand(build({n: "relaxed" for n in HS.FINGER_ORDER}, world=False))
    real = HS.classify_hand(build({n: "relaxed" for n in HS.FINGER_ORDER}, world=True))
    check("fingers bent toward the camera look STRAIGHT in the image alone (the trap)",
          flat.sign == HS.S_OPEN_PALM)
    check("the 3D shape sees them half bent and refuses", real.reason == HS.R_UNCLEAR)
    r = HS.classify_hand(build({}, scale=400.0, squash_y=0.2))
    check("an open palm tilted back until the image is a fifth as tall is still OPEN_PALM",
          r.sign == HS.S_OPEN_PALM)
    r = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90), scale=400.0, squash_y=0.2))
    check("a thumb aimed at the camera has no direction and is not UP",
          r.sign != HS.S_THUMB_UP and r.thumb_dir == "")

    print("8  merging arms and hands")
    none = GV.GestureReading()                                     # nobody's arms seen
    follow_arms = GV.GestureReading(command=GV.C_FOLLOW, rule="follow", reason=GV.R_OK)
    hstop = HS.classify_hand(build({}))
    hfollow = HS.classify_hand(build(FIST, "out", rot_deg=thumb_rot(-90)))
    hscan = HS.classify_hand(build({"ring": "curled", "little": "curled"}, "in"))
    hfist = HS.classify_hand(build(FIST, "in"))
    m = HS.merge(follow_arms, [hstop])
    check("arms FOLLOW + hand STOP -> STOP, from the hand", m.command == GV.C_STOP and m.rule == "hand:OPEN_PALM")
    m = HS.merge(none, [hfollow])
    check("no arms + thumbs up -> FOLLOW (the close-range case)", m.command == GV.C_FOLLOW and m.reason == GV.R_OK)
    m = HS.merge(follow_arms, [hfollow])
    check("arms and hand agree -> FOLLOW", m.command == GV.C_FOLLOW)
    m = HS.merge(follow_arms, [hscan])
    check("arms FOLLOW + hand SCAN -> refused, naming both",
          m.command == GV.C_NONE and m.reason == HS.R_DISAGREE and "FOLLOW" in m.detail and "SCAN" in m.detail)
    m = HS.merge(none, [hfollow, hstop])
    check("two hands, one STOP -> STOP", m.command == GV.C_STOP)
    m = HS.merge(follow_arms, [hfist])
    check("a fist is not a vote", m.command == GV.C_FOLLOW)
    m = HS.merge(none, [])
    check("nothing -> the body's own refusal, unchanged", m is none)

    print("9  a finger STOP fires through the arms' own tracker, on the arms' own dwell")
    tr = GV.GestureTracker()
    fired = [(t, tr.update(t, HS.merge(none, [hstop])).fired) for t in np.arange(0.0, 0.61, 0.1)]
    first = next((round(t, 2) for t, f in fired if f), None)
    check(f"held from 0.0 s, fires at {first} s = STOP_DWELL_S {GV.STOP_DWELL_S}",
          first is not None and abs(first - GV.STOP_DWELL_S) < 1e-9)
    check("and only once while held", sum(f for _, f in fired) == 1)

    print("11  a dropped frame no longer restarts the hold")
    fps = 14.1
    ts = [k / fps for k in range(30)]
    dropped = [k % 3 == 2 for k in range(30)]          # every third frame lost
    def first_fire(use_bridge):
        tr, br = GV.GestureTracker(), HS.Bridge()
        for t, drop in zip(ts, dropped):
            r = HS.merge(none, [] if drop else [hstop])
            if use_bridge:
                r = br.update(t, r)
            if tr.update(t, r).fired:
                return t
        return None
    check("without the bridge, STOP with every third frame lost never fires in 2 s",
          first_fire(False) is None)
    t_b = first_fire(True)
    check(f"with it, it fires at the first frame past the dwell ({t_b and round(t_b, 3)} s)",
          t_b is not None and GV.STOP_DWELL_S <= t_b < GV.STOP_DWELL_S + 1 / fps)
    br = HS.Bridge()
    check("nothing is made from nothing", br.update(0.0, none).command == GV.C_NONE)
    br.update(0.0, HS.merge(none, [hfollow]))
    check("a gap inside BRIDGE_S carries the command, marked bridged",
          br.update(0.2, none).rule.endswith("(bridged)"))
    check("bridged frames do not extend it: 0.3 s after the last real sighting it ends",
          br.update(0.3, none).command == GV.C_NONE)
    br = HS.Bridge()
    br.update(0.0, HS.merge(none, [hfollow]))
    check("a different command, STOP, passes straight through",
          br.update(0.07, HS.merge(none, [hstop])).command == GV.C_STOP)
    br = HS.Bridge()
    br.update(0.0, HS.merge(none, [hfollow]))
    dis = HS.merge(follow_arms, [hscan])
    check("a disagreement passes through", br.update(0.07, dis).reason == HS.R_DISAGREE)
    check("and ends the bridge", br.update(0.14, none).command == GV.C_NONE)

    print("12  the close-up around a wrist")
    import hand_detector as HD
    x0, y0, side = HD.wrist_box((500.0, 300.0), elbow=(500.0, 400.0))
    check("forearm pointing up: the box is 1.4 forearms wide",
          abs(side - HD.CROP_FOREARMS * 100.0) < 1e-9)
    check("and centred 0.35 forearms beyond the wrist, along it",
          abs(x0 + side / 2 - 500.0) < 1e-9 and abs(y0 + side / 2 - (300.0 - 35.0)) < 1e-9)
    x0, y0, side = HD.wrist_box((500.0, 300.0), elbow=None, shoulder_px=120.0)
    check("no elbow: 0.9 shoulder widths, centred on the wrist",
          abs(side - 108.0) < 1e-9 and abs(x0 + side / 2 - 500.0) < 1e-9)
    check("nothing to size it by -> None", HD.wrist_box((500.0, 300.0)) is None)
    check("a tiny forearm still gets the minimum box",
          HD.wrist_box((500.0, 300.0), elbow=(500.0, 302.0))[2] == HD.CROP_MIN_SIDE_PX)
    img = np.zeros((800, 1280, 3), np.uint8)
    img[300, 700] = 255
    crop, placed = HD.cut_square(img, (650.0, 250.0, 100.0))
    yx = np.unravel_index(np.argmax(crop[:, :, 0]), crop.shape[:2])
    back = HD.uncrop([[yx[1], yx[0]]], placed)[0]
    check(f"a pixel survives the round trip to within 1 px ({back.round(2)})",
          abs(back[0] - 700) <= 1.0 and abs(back[1] - 300) <= 1.0)
    crop, placed = HD.cut_square(img, (1230.0, -40.0, 100.0))
    check("a box running off the corner is padded, not shifted",
          crop.shape == (HD.CROP_PX, HD.CROP_PX, 3) and placed[:2] == (1230, -40))

    print("13  decide() on the measurements gives what classify_hand gave")
    cases = [build({}), build(FIST, "in"), build(FIST, "out", rot_deg=thumb_rot(-90)),
             build(FIST, "out", rot_deg=thumb_rot(90)), build(FIST, "out", rot_deg=thumb_rot(0)),
             build({"ring": "curled", "little": "curled"}, "in"), build({n: "relaxed" for n in HS.FINGER_ORDER}),
             build({"middle": "curled", "ring": "curled", "little": "curled"}, "in"),
             build(FIST, "out", rot_deg=thumb_rot(-90 + HS.THUMB_VERTICAL_TOL_DEG + 3))]
    cases += [build({}, rot_deg=180), build({}, rot_deg=90)]
    agree = all(HS.decide(r.finger_deg, r.thumb_out_frac, r.thumb_dir_deg, r.hand_dir_deg)[:2]
                == (r.sign, r.reason) for r in (HS.classify_hand(h) for h in cases))
    check(f"all {len(cases)} cases agree, so a replayed drill scores what the live run scored", agree)

    print("10  the table")
    check("every mapped command is one of gesture_vocab's",
          all(c in GV.COMMANDS for c in HS.HAND_COMMANDS.values()))
    check("STOP has a hand sign", GV.C_STOP in HS.HAND_COMMANDS.values())

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
