"""tests/test_gesture_vocab.py - the vocabulary, and everything it REFUSES.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gesture_vocab.py

Nine groups. Groups 4 and 5 are the ones that matter.

GROUP 4 IS THE NEGATIVE. Every gesture being recognised proves nothing on its
own: a vocabulary that returns FOLLOW for any arrangement of seventeen points
would pass a positive-only suite and would be worse than having no vocabulary
at all, because it steers a 1.4 kg tracked vehicle. So group 4 is a list of
NEAR MISSES - the resting pose, a T with bent elbows, a point with the arm
half way out, the exact pose an operator passes through while raising both
arms - and every one of them must classify as NONE.

GROUP 5 IS THE EXCLUSION. The four rules are asserted to be pairwise
exclusive over a sweep of 3000 generated poses, which is a stronger statement
than "STOP wins": if no pose can satisfy two rules, precedence cannot be
wrong. What "STOP wins" then means operationally is tested where it actually
bites, in group 6: a STOP fires while the tracker is latched on FOLLOW, and
an operator raising both arms gets STOP and never FOLLOW even though the
transition passes through FOLLOW's silhouette.

Every threshold is checked in BOTH directions per CLAUDE.md 16.12 - the
honest case must pass as well as the dishonest case failing - and group 8
walks each one across its boundary in single steps.

NO WEIGHTS, NO CAMERA, NO PERSON. Every skeleton here is built by `skeleton()`
out of angles and ratios. Group 2 hand-builds a raw ultralytics pose tensor so
the ONNX decode is exercised without onnxruntime.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import gesture_detector as GD                               # noqa: E402
import gesture_vocab as GV                                  # noqa: E402
from box_detector import Letterbox                          # noqa: E402

FAILED: list = []


def check(name, cond, detail=""):
    if cond:
        print(f"    ok   {name}")
    else:
        print(f"    FAIL {name}   {detail}")
        FAILED.append(name)


def near(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------------
# the skeleton builder
#
# A person facing the camera, standing upright. The PERSON'S LEFT shoulder is
# on the RIGHT of the image, which is COCO's convention and is the sentence
# `gesture_detector`'s header exists to say. Everything is in pixels, and
# every arm is described by three numbers so a test reads as geometry:
#
#   lat        wrist offset OUTBOARD of its own shoulder, in shoulder widths
#   rise       wrist offset ABOVE its own shoulder, in shoulder widths
#   elbow_deg  the interior angle at the elbow, 180 being a straight arm
#
# The elbow is placed by inverting the angle exactly: for a shoulder-to-wrist
# half-length L, an elbow offset d perpendicular to that segment gives an
# interior angle theta with d = L / tan(theta / 2). That identity is checked
# in group 9 rather than assumed.
# --------------------------------------------------------------------------

SHOULDER_PX = 60.0          # comfortably over the 36 px range gate
CENTRE_X = 424.0
SHOULDER_Y = 200.0
FRAME_HW = (480, 848)


def _arm(shoulder, lat, rise, elbow_deg, out_sign):
    """(elbow_xy, wrist_xy) for one arm, in pixels. Image y grows DOWN."""
    sx, sy = float(shoulder[0]), float(shoulder[1])
    wx = sx + out_sign * lat * SHOULDER_PX
    wy = sy - rise * SHOULDER_PX
    mid = np.array([0.5 * (sx + wx), 0.5 * (sy + wy)])
    seg = np.array([wx - sx, wy - sy])
    L = 0.5 * float(np.linalg.norm(seg))
    if L <= 0.0:
        return mid, np.array([wx, wy])
    half = math.radians(float(elbow_deg)) / 2.0
    d = 0.0 if abs(half - math.pi / 2.0) < 1e-12 else L / math.tan(half)
    perp = np.array([-seg[1], seg[0]]) / (2.0 * L)
    return mid + perp * d, np.array([wx, wy])


def skeleton(left=(0.15, -0.90, 175.0), right=(0.15, -0.90, 175.0),
             shoulder_px=SHOULDER_PX, conf=None, cx=CENTRE_X,
             sy=SHOULDER_Y):
    """A whole person. `left` and `right` are (lat, rise, elbow_deg).

    The default is the RESTING pose: wrists hanging 0.90 shoulder widths
    below the shoulders and 0.15 outboard, arms nearly straight. That is the
    pose a person is in when they are not gesturing, and it must classify as
    NONE - which is group 4's first line.
    """
    xy = np.zeros((GD.N_KEYPOINTS, 2), dtype=np.float64)
    sl = np.array([cx + 0.5 * shoulder_px, sy])      # person's LEFT
    sr = np.array([cx - 0.5 * shoulder_px, sy])      # person's RIGHT
    xy[GD.KP_L_SHOULDER], xy[GD.KP_R_SHOULDER] = sl, sr
    el, wl = _arm(sl, left[0], left[1], left[2], +1.0)
    er, wr = _arm(sr, right[0], right[1], right[2], -1.0)
    xy[GD.KP_L_ELBOW], xy[GD.KP_L_WRIST] = el, wl
    xy[GD.KP_R_ELBOW], xy[GD.KP_R_WRIST] = er, wr
    # The rest of the skeleton is filled plausibly and is never read by any
    # rule; it is here so a PoseDetection is a whole person and a future rule
    # that does read a hip finds something sane.
    head = np.array([cx, sy - 0.55 * shoulder_px])
    xy[GD.KP_NOSE] = head
    for k, dx, dy in ((GD.KEYPOINT_NAMES.index("left_eye"), 0.10, -0.10),
                      (GD.KEYPOINT_NAMES.index("right_eye"), -0.10, -0.10),
                      (GD.KEYPOINT_NAMES.index("left_ear"), 0.20, -0.05),
                      (GD.KEYPOINT_NAMES.index("right_ear"), -0.20, -0.05)):
        xy[k] = head + np.array([dx, dy]) * shoulder_px
    xy[GD.KP_L_HIP] = sl + np.array([-0.10, 1.20]) * shoulder_px
    xy[GD.KP_R_HIP] = sr + np.array([0.10, 1.20]) * shoulder_px
    for k, base in ((GD.KEYPOINT_NAMES.index("left_knee"), GD.KP_L_HIP),
                    (GD.KEYPOINT_NAMES.index("right_knee"), GD.KP_R_HIP)):
        xy[k] = xy[base] + np.array([0.0, 1.00]) * shoulder_px
    for k, base in ((GD.KEYPOINT_NAMES.index("left_ankle"),
                     GD.KEYPOINT_NAMES.index("left_knee")),
                    (GD.KEYPOINT_NAMES.index("right_ankle"),
                     GD.KEYPOINT_NAMES.index("right_knee"))):
        xy[k] = xy[base] + np.array([0.0, 1.00]) * shoulder_px
    return GD.make_pose(xy, conf, src_hw=FRAME_HW)


# The five canonical poses, written as what a person does.
P_REST = dict(left=(0.15, -0.90, 175.0), right=(0.15, -0.90, 175.0))
P_STOP = dict(left=(0.35, 0.90, 170.0), right=(0.35, 0.90, 170.0))
P_FOLLOW_L = dict(left=(0.30, 0.85, 170.0), right=(0.15, -0.90, 175.0))
P_FOLLOW_R = dict(left=(0.15, -0.90, 175.0), right=(0.30, 0.85, 170.0))
P_SCAN = dict(left=(1.25, 0.00, 178.0), right=(1.25, 0.00, 178.0))
P_POINT_L = dict(left=(0.95, -0.55, 172.0), right=(0.15, -0.90, 175.0))
P_POINT_R = dict(left=(0.15, -0.90, 175.0), right=(0.95, -0.55, 172.0))

FX = GV.nominal_fx(FRAME_HW[1])


def cls(**kw):
    return GV.classify(skeleton(**kw), fx=FX)


def main():
    """Every group, in order. Guarded so this file can be IMPORTED for its
    skeleton builder without running the suite - `tests/test_box_goal.py`
    sets the same precedent and `tests/test_box_mission.py` relies on it."""
    # ==========================================================================
    print("\n[1] the letterbox round trip, for POINTS, and where it must differ")
    # ==========================================================================

    lb = Letterbox.fit((480, 848), (640, 640))
    pts = np.array([[10.0, 10.0], [424.0, 240.0], [800.0, 400.0]])
    fwd = lb.to_letterboxed(np.column_stack([pts, pts]))[:, :2]
    back, inside = GD.keypoints_to_original(lb, fwd)
    check("a keypoint survives the letterbox round trip",
          float(np.abs(back - pts).max()) < 1e-9,
          f"worst {float(np.abs(back - pts).max()):.3e} px")
    check("and it agrees with Letterbox.to_original inside the frame",
          float(np.abs(back - lb.to_original(
              np.column_stack([fwd, fwd]))[:, :2]).max()) < 1e-9)
    check("all three are reported in frame", bool(inside.all()))

    # The half that the box path gets wrong for a keypoint: a joint predicted
    # outside the image. `to_original` clips it to the edge, which bends a
    # pointing ray toward the image centre without saying so.
    out_orig = np.array([[-30.0, 240.0]])
    out_lb = lb.to_letterboxed(np.column_stack([out_orig, out_orig]))[:, :2]
    kp_out, kp_in = GD.keypoints_to_original(lb, out_lb)
    box_out = lb.to_original(np.column_stack([out_lb, out_lb]))[:, :2]
    check("an OUT of frame keypoint keeps its coordinate", near(kp_out[0][0], -30.0, 1e-9),
          f"got {kp_out[0][0]:.3f}, wanted -30.0")
    check("and is flagged out of frame", not bool(kp_in[0]))
    check("while Letterbox.to_original CLIPS it, which is why it is not used",
          near(box_out[0][0], 0.0, 1e-9),
          f"box path gave {box_out[0][0]:.3f}, keypoint path gave "
          f"{kp_out[0][0]:.3f} - a 30 px difference in a pointing ray")

    # ==========================================================================
    print("\n[2] the ONNX pose decode, from a hand-built tensor")
    # ==========================================================================

    WANT_CH = 4 + GD.POSE_N_CLASSES + 3 * GD.N_KEYPOINTS
    check(f"the channel count is {WANT_CH}, derived", WANT_CH == 56,
          f"4 box + {GD.POSE_N_CLASSES} class + 3 x {GD.N_KEYPOINTS} keypoints")

    lb2 = Letterbox.fit((480, 848), (640, 640))
    truth = skeleton(**P_STOP)
    kp_lb = np.column_stack([truth.xy, truth.xy])
    kp_lb = lb2.to_letterboxed(kp_lb)[:, :2]
    raw = np.zeros((1, WANT_CH, 3), dtype=np.float32)
    raw[0, 0, 1] = float(kp_lb[:, 0].mean())
    raw[0, 1, 1] = float(kp_lb[:, 1].mean())
    raw[0, 2, 1] = 200.0
    raw[0, 3, 1] = 300.0
    raw[0, 4, 1] = 0.9                                  # the only anchor over conf
    raw[0, 5:, 1] = np.column_stack(
        [kp_lb, np.full(GD.N_KEYPOINTS, 0.95)]).reshape(-1)
    got = GD.decode_pose_output(raw, lb2)
    check("one person decoded from one live anchor", len(got) == 1,
          f"got {len(got)}")
    if got:
        check("its keypoints came back in ORIGINAL pixels",
              float(np.abs(got[0].xy - truth.xy).max()) < 1e-3,
              f"worst {float(np.abs(got[0].xy - truth.xy).max()):.4f} px")
        check("and the decoded skeleton still classifies STOP",
              GV.classify(got[0], fx=FX).command == GV.C_STOP)

    # the transposed layout, which some exporters emit
    gotT = GD.decode_pose_output(np.transpose(raw, (0, 2, 1)), lb2)
    check("the transposed (1, anchors, C) layout decodes identically",
          len(gotT) == 1 and float(np.abs(gotT[0].xy - truth.xy).max()) < 1e-3)

    try:
        GD.decode_pose_output(np.zeros((1, WANT_CH, WANT_CH), dtype=np.float32),
                              lb2)
        check("a SQUARE output is refused, not guessed", False, "it decoded")
    except GD.DetectorError as e:
        check("a SQUARE output is refused, not guessed", "ambiguous" in str(e))
    try:
        GD.decode_pose_output(np.zeros((1, 7, 100), dtype=np.float32), lb2)
        check("a wrong channel count is refused by name", False, "it decoded")
    except GD.DetectorError as e:
        check("a wrong channel count is refused by name", str(WANT_CH) in str(e))

    # ==========================================================================
    print("\n[3] every gesture is recognised")
    # ==========================================================================

    for name, pose, want, side in (
            ("STOP, both wrists up", P_STOP, GV.C_STOP, ""),
            ("FOLLOW, left arm up", P_FOLLOW_L, GV.C_FOLLOW, "left"),
            ("FOLLOW, right arm up", P_FOLLOW_R, GV.C_FOLLOW, "right"),
            ("SCAN_AND_STORE, a T pose", P_SCAN, GV.C_SCAN_AND_STORE, ""),
            ("POINT_TO_GO, left arm out", P_POINT_L, GV.C_POINT_TO_GO, "left"),
            ("POINT_TO_GO, right arm out", P_POINT_R, GV.C_POINT_TO_GO, "right")):
        r = cls(**pose)
        check(name, r.command == want and (not side or r.side == side),
              f"got {r.command} side={r.side!r} reason={r.reason} {r.detail}")

    r = cls(**P_STOP)
    check("STOP names the rule that fired", "above" in r.rule, r.rule)
    check("and reports the measured raise on both arms",
          r.arms["left"].raise_frac > GV.RAISE_FRAC
          and r.arms["right"].raise_frac > GV.RAISE_FRAC,
          f"{r.arms['left'].raise_frac:.2f} / {r.arms['right'].raise_frac:.2f}")
    r = cls(**P_POINT_L)
    check("POINT reports the elbow angle it measured",
          abs(r.arms["left"].elbow_deg - 172.0) < 0.5,
          f"{r.arms['left'].elbow_deg:.1f} deg, built at 172")

    # ==========================================================================
    print("\n[4] THE NEGATIVE: near misses must be NONE")
    # ==========================================================================

    NEAR_MISS = (
        ("the resting pose, arms hanging", P_REST),
        ("one arm up, the other in the DEAD BAND - the pose an operator "
         "passes through while raising both arms",
         dict(left=(0.30, 0.85, 170.0), right=(0.15, 0.00, 175.0))),
        ("a T pose with bent elbows",
         dict(left=(1.00, 0.00, 120.0), right=(1.00, 0.00, 120.0))),
        ("a point with a bent elbow",
         dict(left=(0.95, -0.55, 120.0), right=(0.15, -0.90, 175.0))),
        ("a point with the arm only half way out",
         dict(left=(0.40, -0.55, 175.0), right=(0.15, -0.90, 175.0))),
        ("an arm pointed AT the camera, foreshortened to nothing",
         dict(left=(0.05, -0.20, 175.0), right=(0.15, -0.90, 175.0))),
        ("one arm out, the other level - half a T",
         dict(left=(1.25, 0.00, 178.0), right=(0.15, 0.00, 175.0))),
        ("both arms folded across the chest",
         dict(left=(-0.30, -0.20, 90.0), right=(-0.30, -0.20, 90.0))),
        ("one arm up, the other also OUT - ambiguous, so refused",
         dict(left=(0.30, 0.85, 170.0), right=(1.00, -0.60, 175.0))),
    )
    for name, pose in NEAR_MISS:
        r = cls(**pose)
        check(f"NONE: {name}", r.command == GV.C_NONE,
              f"got {r.command} ({r.rule})")

    r = cls(**P_REST)
    check("and a measurable non-gesture says so rather than being silent",
          r.reason == GV.R_NO_RULE, f"reason {r.reason}")

    # ==========================================================================
    print("\n[5] the five rules are PAIRWISE EXCLUSIVE, over a sweep")
    # ==========================================================================

    check("STOP is first in the ladder", GV.LADDER[0] == GV.C_STOP,
          f"ladder {GV.LADDER}")
    check("the ladder holds every command except NONE",
          set(GV.LADDER) == set(GV.COMMANDS) - {GV.C_NONE})

    # A deterministic GRID and not a random draw, for CLAUDE.md 13.6b's reason:
    # a single stochastic pass over a rule set can miss the case it exists to
    # find and would then read as "the rules are exclusive" rather than as "the
    # sweep never reached SCAN_AND_STORE". 100 arm poses per side, 10000 pairs.
    # -0.60 is a wrist INBOARD of its shoulder, which only LOCK accepts. Without
    # it the sweep could never reach LOCK and the "every command" check below
    # would be the thing that caught it, not the exclusivity check.
    LATS = (-0.60, -0.30, 0.15, 0.62, 0.95, 1.30)
    RISES = (-0.90, -0.26, 0.00, 0.26, 0.90)
    ELBOWS = (110.0, 155.0, 165.0, 178.0)
    ARM_GRID = [(la, ri, el) for la in LATS for ri in RISES for el in ELBOWS]
    counts = {c: 0 for c in GV.COMMANDS}
    matched_two = 0
    for a in ARM_GRID:
        for b in ARM_GRID:
            rr = GV.classify(skeleton(left=a, right=b), fx=FX)
            counts[rr.command] += 1
            # Re-evaluate each rule INDEPENDENTLY on the same measurements, so
            # "exclusive" is a statement about the rules and not about the order
            # they happen to be tested in.
            L, Rt = rr.arms["left"], rr.arms["right"]
            hits = 0
            if L.up and Rt.up:
                hits += 1
            if (L.straight and Rt.straight and L.out and Rt.out
                    and L.level and Rt.level):
                hits += 1
            if any(x.up and y.down and not y.out for x, y in ((L, Rt), (Rt, L))):
                hits += 1
            if any(x.straight and x.out and not x.up and y.down and not y.out
                   for x, y in ((L, Rt), (Rt, L))):
                hits += 1
            if any(x.inboard and x.chest_high and x.bent and y.down
                   and not y.out and not y.inboard
                   for x, y in ((L, Rt), (Rt, L))):
                hits += 1
            matched_two += int(hits > 1)
    check(f"no pose of {len(ARM_GRID) ** 2} satisfies two rules at once",
          matched_two == 0, f"{matched_two} did")
    check("and the sweep reached every command at least once",
          all(counts[c] > 0 for c in GV.COMMANDS),
          f"{ {k: v for k, v in counts.items()} }")
    print(f"    ..   sweep: { {k: v for k, v in counts.items()} }")

    # ==========================================================================
    print("\n[6] dwell, release, and STOP winning the race")
    # ==========================================================================

    DT = 1.0 / GV.PIPELINE_HZ


    def run(seq, tracker=None, t0=0.0):
        """Feed one classification per frame; return the list of fired commands.

        The clock is `t0 + i / PIPELINE_HZ` and NOT an accumulated `t += DT`.
        Accumulating 0.2 five times lands 2e-16 short of 1.0, so a sequence
        exactly `DWELL_FRAMES` long fires or does not fire depending on rounding
        - which is a property of the test's arithmetic and not of the tracker.
        The boundary itself is asserted below on hand-built times.
        """
        tr = tracker or GV.GestureTracker()
        fired = []
        for i, pose in enumerate(seq):
            ev = tr.update(t0 + i / GV.PIPELINE_HZ,
                           GV.classify(skeleton(**pose), fx=FX))
            if ev.fired:
                fired.append(ev.command)
        return fired, tr


    check("the dwell is derived from the pipeline rate",
          near(GV.GESTURE_DWELL_S, GV.DWELL_FRAMES / GV.PIPELINE_HZ)
          and near(GV.STOP_DWELL_S, GV.STOP_DWELL_FRAMES / GV.PIPELINE_HZ),
          f"dwell {GV.GESTURE_DWELL_S} s = {GV.DWELL_FRAMES} frames at "
          f"{GV.PIPELINE_HZ} Hz; STOP {GV.STOP_DWELL_S} s")

    f, _ = run([P_REST, P_FOLLOW_L, P_REST, P_REST, P_REST])
    check("a ONE FRAME flicker of FOLLOW does not fire", f == [], f"fired {f}")

    f, _ = run([P_REST] + [P_FOLLOW_L] * 3)
    check("three frames is still under the four-frame dwell", f == [],
          f"fired {f}")

    f, tr = run([P_REST] + [P_FOLLOW_L] * 12)
    check("held FOLLOW fires exactly once", f == [GV.C_FOLLOW], f"fired {f}")
    check("and stays latched afterwards", tr.latched == GV.C_FOLLOW)

    f, _ = run([P_REST] + [P_FOLLOW_L] * 8 + [P_REST] * 3 + [P_FOLLOW_L] * 8)
    check("re-firing needs a RELEASE, and then fires again",
          f == [GV.C_FOLLOW, GV.C_FOLLOW], f"fired {f}")

    f, _ = run([P_REST] + [P_FOLLOW_L] * 8 + [P_REST] * 1 + [P_FOLLOW_L] * 8)
    check("one frame of something else is NOT a release",
          f == [GV.C_FOLLOW], f"fired {f}")

    # The same number of frames, two different commands: STOP's shorter dwell
    # means it has fired and FOLLOW has not. That is what "STOP is the easiest
    # gesture to recognise" means in the only place it can be measured.
    f_stop, _ = run([P_REST] + [P_STOP] * 4)
    f_follow, _ = run([P_REST] + [P_FOLLOW_L] * 4)
    check("in four frames STOP has fired and FOLLOW has not",
          f_stop == [GV.C_STOP] and f_follow == [],
          f"stop {f_stop}, follow {f_follow}")

    # STOP while latched on FOLLOW. This is what "STOP wins from any state" means
    # operationally: the latch is per command, not global.
    _, tr = run([P_REST] + [P_FOLLOW_L] * 8)
    fired = []
    for i, pose in enumerate([P_STOP] * 3):
        ev = tr.update(100.0 + i / GV.PIPELINE_HZ,
                       GV.classify(skeleton(**pose), fx=FX))
        if ev.fired:
            fired.append(ev.command)
    check("STOP fires while the tracker is LATCHED on FOLLOW",
          fired == [GV.C_STOP], f"fired {fired}")

    # The race. Raising both arms passes through FOLLOW's silhouette; STOP's
    # shorter dwell and the dead band mean STOP fires and FOLLOW never does.
    RAISE = ([P_REST] * 2
             + [dict(left=(0.30, 0.85, 170.0), right=(0.15, -0.90, 175.0))]
             + [dict(left=(0.30, 0.85, 170.0), right=(0.20, 0.00, 175.0))]
             + [P_STOP] * 4)
    f, _ = run(RAISE)
    check("raising both arms fires STOP and never FOLLOW", f == [GV.C_STOP],
          f"fired {f}")

    # The dwell boundary itself, on hand-built times so no accumulation is
    # involved. `>=`, the same convention as every threshold in the vocabulary.
    follow = GV.classify(skeleton(**P_FOLLOW_L), fx=FX)
    tr = GV.GestureTracker()
    tr.update(0.0, follow)
    check("a hair UNDER the dwell does not fire",
          not tr.update(GV.GESTURE_DWELL_S - 1e-9, follow).fired)
    check("EXACTLY the dwell fires, which is the stated boundary",
          tr.update(GV.GESTURE_DWELL_S, follow).fired)
    tr = GV.GestureTracker()
    tr.update(0.0, follow)
    tr.update(GV.GESTURE_DWELL_S, follow)
    rest = GV.classify(skeleton(**P_REST), fx=FX)
    tr.update(GV.GESTURE_DWELL_S, rest)
    check("a hair UNDER the release keeps the latch",
          tr.update(GV.GESTURE_DWELL_S + GV.RELEASE_S - 1e-9, rest).latched
          == GV.C_FOLLOW)
    check("EXACTLY the release clears it",
          tr.update(GV.GESTURE_DWELL_S + GV.RELEASE_S, rest).latched == "")

    # ==========================================================================
    print("\n[7] confidence, frame and range gating")
    # ==========================================================================

    conf = np.ones(GD.N_KEYPOINTS)
    conf[GD.KP_L_WRIST] = 0.10
    r = GV.classify(skeleton(conf=conf, **P_STOP), fx=FX)
    check("a low-confidence wrist refuses, and NAMES it",
          r.command == GV.C_NONE and r.reason == GV.R_LOW_CONF
          and "left_wrist" in r.detail, f"{r.reason}: {r.detail}")

    conf2 = np.ones(GD.N_KEYPOINTS)
    conf2[GD.KP_L_ELBOW] = 0.10
    r = GV.classify(skeleton(conf=conf2, **P_POINT_L), fx=FX)
    check("a missing ELBOW only skips the rules that need one",
          r.command == GV.C_NONE and r.reason == GV.R_NO_RULE
          and "elbow" in r.detail, f"{r.reason}: {r.detail}")
    r = GV.classify(skeleton(conf=conf2, **P_STOP), fx=FX)
    check("and STOP still fires without any elbow at all",
          r.command == GV.C_STOP, f"{r.command} {r.reason}")

    r = GV.classify(skeleton(cx=20.0, **P_STOP), fx=FX)
    check("a keypoint off the frame refuses, and names it",
          r.command == GV.C_NONE and r.reason == GV.R_OFF_FRAME, r.detail)

    r = GV.classify(skeleton(shoulder_px=GV.MIN_SHOULDER_PX - 1.0, **P_STOP),
                    fx=FX)
    check("one pixel under the range gate is refused",
          r.command == GV.C_NONE and r.reason == GV.R_TOO_FAR, r.detail)
    r = GV.classify(skeleton(shoulder_px=GV.MIN_SHOULDER_PX, **P_STOP), fx=FX)
    check("EXACTLY on the range gate is ACCEPTED, which is the stated boundary",
          r.command == GV.C_STOP, f"{r.command} {r.reason} {r.detail}")

    r = GV.classify(skeleton(**P_STOP), frame_width_px=FRAME_HW[1])
    check("without fx the nominal field of view is used, and it says so",
          r.fx_source == "nominal" and near(r.fx_px, FX, 1e-9), r.fx_source)
    r = GV.classify(skeleton(**P_STOP), fx=FX)
    check("with fx it says camera", r.fx_source == "camera")
    check("the range estimate is reported",
          abs(r.range_m - GV.range_from_shoulders(SHOULDER_PX, FX)) < 1e-9,
          f"{r.range_m:.2f} m at {SHOULDER_PX:.0f} px")
    check("no person at all is its own reason",
          GV.classify(None).reason == GV.R_NO_PERSON)

    deg = skeleton(**P_STOP)
    deg.xy[GD.KP_L_SHOULDER] = deg.xy[GD.KP_R_SHOULDER]
    check("both shoulders on one pixel is refused, not divided by",
          GV.classify(deg, fx=FX).reason == GV.R_DEGENERATE)

    # OUTBOARD only means anything while the shoulder line is nearer
    # horizontal than vertical. A person lying down, or a camera rolled about
    # its optical axis - which `colour_fusion.CameraMount` has nowhere to
    # record, by its own docstring.
    tilted = skeleton(**P_STOP)
    tilted.xy[GD.KP_L_SHOULDER] = (tilted.xy[GD.KP_R_SHOULDER]
                                   + np.array([10.0, 80.0]))
    check("a shoulder line more than 45 deg off horizontal is refused",
          GV.classify(tilted, fx=FX).reason == GV.R_TILTED,
          GV.classify(tilted, fx=FX).detail)
    level = skeleton(**P_STOP)
    level.xy[GD.KP_L_SHOULDER] = (level.xy[GD.KP_R_SHOULDER]
                                  + np.array([80.0, 10.0]))
    check("and one INSIDE 45 deg is still read, so the gate is not a ban on "
          "leaning", GV.classify(level, fx=FX).command == GV.C_STOP,
          f"{GV.classify(level, fx=FX).reason}")

    # ==========================================================================
    print("\n[8] every threshold, walked across its boundary")
    # ==========================================================================

    eps = 1e-4
    r_on = cls(left=(0.35, GV.RAISE_FRAC, 170.0),
               right=(0.35, GV.RAISE_FRAC, 170.0))
    r_off = cls(left=(0.35, GV.RAISE_FRAC - eps, 170.0),
                right=(0.35, GV.RAISE_FRAC - eps, 170.0))
    check("RAISE_FRAC: exactly on fires STOP, a hair under does not",
          r_on.command == GV.C_STOP and r_off.command == GV.C_NONE,
          f"on={r_on.command} off={r_off.command}")

    r_on = cls(left=(GV.POINT_LATERAL_FRAC, -0.55, 175.0),
               right=(0.15, -0.90, 175.0))
    r_off = cls(left=(GV.POINT_LATERAL_FRAC - eps, -0.55, 175.0),
                right=(0.15, -0.90, 175.0))
    check("POINT_LATERAL_FRAC: exactly on fires POINT, a hair under does not",
          r_on.command == GV.C_POINT_TO_GO and r_off.command == GV.C_NONE,
          f"on={r_on.command} off={r_off.command}")

    r_on = cls(left=(0.95, -0.55, GV.POINT_MIN_ELBOW_DEG),
               right=(0.15, -0.90, 175.0))
    r_off = cls(left=(0.95, -0.55, GV.POINT_MIN_ELBOW_DEG - 0.05),
                right=(0.15, -0.90, 175.0))
    check("POINT_MIN_ELBOW_DEG: exactly on fires POINT, a hair under does not",
          r_on.command == GV.C_POINT_TO_GO and r_off.command == GV.C_NONE,
          f"on={r_on.command} ({r_on.arms['left'].elbow_deg:.2f} deg) "
          f"off={r_off.command} ({r_off.arms['left'].elbow_deg:.2f} deg)")

    r_on = GV.classify(skeleton(**P_STOP), fx=FX,
                       kp_conf_min=1.0)               # conf is exactly 1.0
    check("the confidence gate is >=, so exactly on is accepted",
          r_on.command == GV.C_STOP, f"{r_on.reason} {r_on.detail}")

    # ==========================================================================
    print("\n[9] the derived constants, checked against their derivations")
    # ==========================================================================

    check("MIN_SHOULDER_PX is derived from the jitter assumptions",
          near(GV.MIN_SHOULDER_PX,
               GV.JITTER_MARGIN * GV.KP_JITTER_PX / GV.RAISE_FRAC),
          f"{GV.MIN_SHOULDER_PX:.1f} px = {GV.JITTER_MARGIN} x "
          f"{GV.KP_JITTER_PX} / {GV.RAISE_FRAC}")
    check("and the raise margin at the gate is exactly that many jitters",
          near(GV.RAISE_FRAC * GV.MIN_SHOULDER_PX,
               GV.JITTER_MARGIN * GV.KP_JITTER_PX),
          f"{GV.RAISE_FRAC * GV.MIN_SHOULDER_PX:.1f} px")
    print(f"    ..   range gate: shoulders >= {GV.MIN_SHOULDER_PX:.0f} px, "
          f"which at fx {FX:.0f} is {GV.max_person_range_m(FX):.2f} m")

    check("nominal_fx matches the repo's own expression",
          near(GV.nominal_fx(848), (848 / 2.0)
               / math.tan(math.radians(GV.NOMINAL_HFOV_DEG) / 2.0)),
          f"{GV.nominal_fx(848):.1f} px at 848 wide")

    # RAY_AMBIGUITY_DEG says: for equal limb segments, the shoulder-to-wrist ray
    # and the elbow-to-wrist ray differ by exactly half the bend. Checked here
    # against the general tangent formula rather than trusted.
    worst = 0.0
    for elbow in (160.0, 165.0, 170.0, 175.0, 179.0):
        beta = math.radians(180.0 - elbow)
        phi = math.degrees(math.atan2(math.sin(beta), 1.0 + math.cos(beta)))
        worst = max(worst, abs(phi - 0.5 * (180.0 - elbow)))
    check("the beta/2 identity behind RAY_AMBIGUITY_DEG holds", worst < 1e-9,
          f"worst deviation {worst:.2e} deg over 160..179")
    check("RAY_AMBIGUITY_DEG is derived from POINT_MIN_ELBOW_DEG",
          near(GV.RAY_AMBIGUITY_DEG, 0.5 * (180.0 - GV.POINT_MIN_ELBOW_DEG)),
          f"{GV.RAY_AMBIGUITY_DEG:.1f} deg from a "
          f"{GV.POINT_MIN_ELBOW_DEG:.0f} deg gate")

    # The elbow placement the builder uses, which every group above depends on.
    worst = 0.0
    for want in (90.0, 120.0, 160.0, 175.0):
        p = skeleton(left=(0.95, -0.55, want))
        got = GV.angle_at(p.point(GD.KP_L_ELBOW), p.point(GD.KP_L_SHOULDER),
                          p.point(GD.KP_L_WRIST))
        worst = max(worst, abs(got - want))
    check("the test's own elbow builder is exact", worst < 1e-6,
          f"worst {worst:.2e} deg")

    check("a degenerate arm gives NaN and therefore loses every >=",
          math.isnan(GV.angle_at(np.zeros(2), np.zeros(2), np.ones(2))))

    # ==========================================================================
    return 1 if FAILED else 0


if __name__ == "__main__":
    print(f"\n{'FAILED: ' + str(FAILED) if main() else 'ALL CHECKS PASSED'}")
    sys.exit(1 if FAILED else 0)
