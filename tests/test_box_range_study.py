"""tests/test_box_range_study.py - the offline range study, and its right to
say NO VERDICT.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_range_study.py

Eleven groups. Every one of them runs with NO weights file, NO camera and NO
recording: `box_detector.FakeDetector` stands in for the network and group 9
builds a whole `camera_session` directory on a temp dir, real JPEG bytes and
real zstd depth, so the loader is exercised rather than mocked.

The groups that matter most are 3, 5 and 6.

Group 3 is NO VERDICT IN BOTH DIRECTIONS. CLAUDE.md 20.1b: *"a diagnostic that
can only ever answer, answers wrongly."* A tool that abstains on everything is
as useless as one that never abstains, so every abstention here is paired with
the adequate-data case that must NOT abstain.

Group 5 is the threshold sweep on numbers a person can check on paper: ten
positive frames, ten negative, and a precision and recall at each threshold
that can be counted by hand from the script.

Group 6 is THE TWO NEAR LIMITS. They are two columns because they are two
faults - the detector losing a box that fills the frame, and the D455
returning nothing inside its minimum range - and this group builds a bag where
they genuinely differ and asserts that the tool reports both rather than
collapsing them into one number.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import box_detector as BD                                   # noqa: E402
import box_goal as BG                                       # noqa: E402
import box_inspect as BI                                    # noqa: E402
import box_range_study as RS                                # noqa: E402

FAILED: list = []
SKIPPED: list = []


def check(name, cond, detail=""):
    if cond:
        print(f"    ok   {name}")
    else:
        print(f"    FAIL {name}   {detail}")
        FAILED.append(name)


def skip(name, why):
    """LOUD, never silent. CLAUDE.md 27.6c: a lazy import kept a module
    loadable on a machine that could not exercise it and 70 checks reported
    green about a path they never entered."""
    print(f"    SKIP {name}   {why}")
    SKIPPED.append(f"{name}: {why}")


def near(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def obs(key, *, truth=None, centre=None, det=None, conf=0.0, negative=False,
        border=False, det_reason="", n_valid=0):
    """One measured frame, built directly, so the arithmetic groups do not
    have to render an image to test a rate."""
    o = RS.Obs(key=key)
    o.truth_m, o.centre_m, o.det_m = truth, centre, det
    o.labelled_negative = negative
    o.confs = [conf] if conf > 0 else []
    o.best_conf = conf
    o.best_touches_border = border
    o.det_reason = det_reason
    o.n_depth_valid = n_valid
    return o


# ==========================================================================
print("\n1. the label: a filename says one thing, or it says nothing")
# ==========================================================================

for name, want in (("box_0.65m_001.jpg", 0.65),
                   ("box_65cm_001.jpg", 0.65),
                   ("650mm_001.jpg", 0.65),
                   ("0.65m/img_003.jpg", 0.65),
                   ("clip-1.50m-a.png", 1.50)):
    got = RS.parse_name(name)
    check(f"1.1 {name} -> {want} m",
          got.distance_m is not None and near(got.distance_m, want, 1e-6),
          f"got {got.distance_m}, problem={got.problem!r}")

for name in ("nobox_001.jpg", "empty-007.jpg", "neg.003.png", "NOBOX_9.jpg"):
    got = RS.parse_name(name)
    check(f"1.2 {name} is a NEGATIVE with no distance",
          got.negative and got.distance_m is None, f"{got}")

# The other direction, and it is the one that matters: a parser that will
# believe any number in a filename turns a model version into a data point.
for name, why in (("box_detector_768.onnx", "a model version is not 768 m"),
                  ("000201.jpg", "a frame index is not a distance"),
                  ("frame_0012.png", "nor is a sequence number")):
    got = RS.parse_name(name)
    check(f"1.3 {name} yields NO distance", got.distance_m is None,
          f"{why}; got {got.distance_m}")

amb = RS.parse_name("box_0.65m_and_1.2m.jpg")
check("1.4 two distances in one name is REFUSED, with a reason",
      amb.distance_m is None and "distances" in amb.problem, f"{amb}")

oor = RS.parse_name("thing_45m.jpg")
check("1.5 a distance outside the tape range is REFUSED",
      oor.distance_m is None and "outside" in oor.problem, f"{oor}")

both = RS.parse_name("nobox_0.65m.jpg")
check("1.6 'no box' and a distance together is REFUSED, not merged",
      both.distance_m is None and both.negative and both.problem, f"{both}")

# a truth FILE, and the None-means-negative contract
_td = tempfile.mkdtemp(prefix="brs_truth_")
_tp = os.path.join(_td, "truth.json")
json.dump({"a.jpg": 0.65, "b.jpg": None, "c.jpg": "none"}, open(_tp, "w"))
t = RS.load_truth(_tp)
check("1.7 truth JSON: a number is a distance, null and 'none' are NEGATIVES",
      t["a.jpg"] == 0.65 and t["b.jpg"] is None and t["c.jpg"] is None
      and "d.jpg" not in t,
      "a key present with None is a LABELLED negative and a key absent is "
      "unknown; collapsing those two turns a negative into an unlabelled "
      f"frame. got {t}")
_cp = os.path.join(_td, "truth.csv")
open(_cp, "w").write("name,distance\nx.jpg,1.00\ny.jpg,\n")
t2 = RS.load_truth(_cp)
check("1.8 truth CSV reads the same way, header row skipped",
      t2 == {"x.jpg": 1.0, "y.jpg": None}, f"{t2}")
shutil.rmtree(_td, ignore_errors=True)


# ==========================================================================
print("\n2. the curve, from inputs whose answer can be counted by hand")
# ==========================================================================

# 0.60 m bin: 10 frames, 7 detected at 0.5, 4 of those with depth
# 1.10 m bin: 10 frames, 3 detected, 3 with depth
mixed = []
for i in range(7):
    mixed.append(obs(f"a{i}", truth=0.60, conf=0.9,
                     det=0.60 if i < 4 else None))
for i in range(3):
    mixed.append(obs(f"b{i}", truth=0.60, conf=0.1))
for i in range(3):
    mixed.append(obs(f"c{i}", truth=1.10, conf=0.9, det=1.10))
for i in range(7):
    mixed.append(obs(f"d{i}", truth=1.10, conf=0.0))

bins = RS.make_bins(mixed, 0.25)
by_lo = {round(b.lo, 2): b for b in bins}
check("2.1 frames land in the bin their TAPE distance names",
      set(by_lo) == {0.50, 1.00} and by_lo[0.50].n == 10
      and by_lo[1.00].n == 10, f"{[(b.lo, b.n) for b in bins]}")
check("2.2 detection rate is hits / frames in the bin",
      near(by_lo[0.50].rate(0.5), 0.7) and near(by_lo[1.00].rate(0.5), 0.3),
      f"{by_lo[0.50].rate(0.5)}, {by_lo[1.00].rate(0.5)}")
check("2.3 the JOINT rate needs a detection AND depth inside it",
      near(by_lo[0.50].joint_rate(0.5), 0.4),
      "box_goal.fix_box refuses a detection with no depth, so a frame that is "
      "detected and has no depth produces no goal and must not count as one; "
      f"got {by_lo[0.50].joint_rate(0.5)}")
p10, p50, p90 = by_lo[1.00].conf_stats()
check("2.4 the confidence percentiles INCLUDE the zeros",
      near(p10, 0.0) and near(p50, 0.0),
      "a median taken over detections only says the detector is confident "
      f"right up to where it stops working; got p10 {p10} p50 {p50}")

# THE SURVIVORSHIP GUARD, and it is the one thing about the axis that would
# silently invent a result: a bin built from the DETECTION's own depth
# contains only frames that were detected, so its rate is 1.0 by construction.
only_det = [obs("x", det=0.6, conf=0.9), obs("y", conf=0.0)]
check("2.5 a frame with ONLY the detection's depth is not binned at all",
      RS.make_bins(only_det, 0.25) == [],
      "det depth may never be an axis: that bin reads 100% detected by "
      "construction and looks exactly like a result")
only_centre = [obs("x", centre=0.6, conf=0.9), obs("y", centre=0.6, conf=0.0)]
cb = RS.make_bins(only_centre, 0.25)
check("2.6 the CENTRE probe is detector-independent, so it IS an axis",
      len(cb) == 1 and cb[0].n == 2 and near(cb[0].rate(0.5), 0.5),
      "the undetected frame must still be in the bin, or the rate is 1.0 "
      f"again; got {[(b.lo, b.n) for b in cb]}")
check("2.7 negatives are kept out of the curve entirely",
      RS.make_bins([obs("n", truth=None, centre=0.6, negative=True)], 0.25)
      == [],
      "a frame with no box in it has no distance TO a box")


# ==========================================================================
print("\n3. NO VERDICT on thin data, and NOT on adequate data")
# ==========================================================================

# -- thin: 4 frames per bin, under MIN_BIN_N
thin = [obs(f"t{i}", truth=0.60, conf=0.9, det=0.60) for i in range(4)]
thin += [obs(f"u{i}", truth=1.10, conf=0.9, det=1.10) for i in range(4)]
_v, vd = RS.near_limit(RS.make_bins(thin, 0.25), 0.25, "detector")
check("3.1 a bin under MIN_BIN_N carries NO VERDICT",
      vd.state == RS.NONE and str(RS.MIN_BIN_N) in vd.why, vd.why)

# -- adequate, and the answer is a real limit: works at 0.60, dead at 0.35
ade = [obs(f"g{i}", truth=0.60, conf=0.9, det=0.60) for i in range(RS.GOOD_BIN_N)]
ade += [obs(f"h{i}", truth=0.35, conf=0.0) for i in range(RS.GOOD_BIN_N)]
b_ade = RS.make_bins(ade, 0.25)
val, vd2 = RS.near_limit(b_ade, 0.25, "detector")
check("3.2 adequate data does NOT abstain - it names the limit",
      vd2.state == RS.PASS and val is not None and near(val, 0.50),
      f"state {vd2.state} value {val}: {vd2.why}")

# -- the nearest bin still works, so the limit is not IN this recording
allgood = [obs(f"k{i}", truth=0.60, conf=0.9, det=0.60)
           for i in range(RS.GOOD_BIN_N)]
allgood += [obs(f"l{i}", truth=1.10, conf=0.9, det=1.10)
            for i in range(RS.GOOD_BIN_N)]
_v3, vd3 = RS.near_limit(RS.make_bins(allgood, 0.25), 0.25, "detector")
check("3.3 a curve that never fails says the limit is BELOW it, not that the "
      "nearest bin IS it",
      vd3.state == RS.NONE and "BELOW" in vd3.why and "closer" in vd3.why,
      vd3.why)
_v4, vd4 = RS.far_limit(RS.make_bins(allgood, 0.25), 0.25)
check("3.4 and the same at the far end, BEYOND rather than the last bin",
      vd4.state == RS.NONE and "BEYOND" in vd4.why, vd4.why)

# -- a bin whose interval STRADDLES the bar is neither working nor broken
strad = [obs(f"s{i}", truth=0.60, conf=0.9, det=0.60)
         for i in range(RS.GOOD_BIN_N)]
strad += [obs(f"m{i}", truth=0.35, conf=0.9 if i < 9 else 0.0, det=0.35)
          for i in range(RS.GOOD_BIN_N)]
_v5, vd5 = RS.near_limit(RS.make_bins(strad, 0.25), 0.25, "detector")
check("3.5 a 9/20 bin STRADDLES the bar and gets NO VERDICT, not a limit",
      vd5.state == RS.NONE and "STRADDLES" in vd5.why,
      "9/20 is 45% and the bar is 45.1%; the interval is 26% to 65% and "
      f"contains both answers. got: {vd5.why}")

# -- the interval rule, both directions
check("3.6 binom_bounds at x=0 IS the rule of three",
      near(RS.binom_bounds(0, 14)[1], RS.upper_bound_zero(14), 1e-9),
      f"{RS.binom_bounds(0, 14)[1]} vs {RS.upper_bound_zero(14)}")
lo20, hi20 = RS.binom_bounds(20, 20)
check("3.7 and 20 of 20 bounds the rate from BELOW, over the useful bar",
      near(lo20, 0.05 ** (1 / 20), 1e-6) and lo20 > RS.MIN_USEFUL_RATE,
      f"lo {lo20} against MIN_USEFUL_RATE {RS.MIN_USEFUL_RATE}")

# -- a Verdict may not FAIL or abstain without saying why
try:
    RS.Verdict(RS.NONE, "something")
    check("3.8 a NO VERDICT with no reason is refused", False,
          "it constructed")
except ValueError:
    check("3.8 a NO VERDICT with no reason is refused", True)


# ==========================================================================
print("\n4. truth and depth disagreeing is REPORTED, never averaged away")
# ==========================================================================

dis = [obs(f"p{i}", truth=1.00, det=1.50, conf=0.9) for i in range(12)]
info, v = RS.distance_agreement(dis)
check("4.1 the disagreement is a number, and it is the delta not a mean",
      near(info["median_delta_m"], 0.5, 1e-9), f"{info}")
check("4.2 a delta past colour_fusion's own same-surface tolerance FAILS",
      v.state == RS.FAIL and "0.070" in v.why,
      f"depth_tol_m(1.0) is {BG.depth_tol_m(1.0)}; got {v.state}: {v.why}")
b_dis = RS.make_bins(dis, 0.25)
check("4.3 and the curve still bins on the TAPE, not on the average of two",
      len(b_dis) == 1 and near(b_dis[0].lo, 1.00)
      and all(o.axis_src == "truth" for o in b_dis[0].obs),
      f"{[(b.lo, b.n) for b in b_dis]}")
agree = [obs(f"q{i}", truth=1.00, det=1.02, conf=0.9) for i in range(12)]
_i2, v2 = RS.distance_agreement(agree)
check("4.4 and agreeing instruments PASS, so this is not a test that only "
      "ever fails",
      v2.state == RS.PASS, v2.why)
_i3, v3 = RS.distance_agreement(dis[:3])
check("4.5 too little overlap abstains rather than preferring one",
      v3.state == RS.NONE and "preferred" in v3.why, v3.why)


# ==========================================================================
print("\n5. the threshold sweep, hand-checkable")
# ==========================================================================

# 10 positives: 6 confident at 0.90, 4 weak at 0.30
# 10 negatives: 3 firing at 0.40, 7 silent
lab = [obs(f"P{i}", truth=1.0, conf=0.9, det=1.0) for i in range(6)]
lab += [obs(f"p{i}", truth=1.0, conf=0.3, det=1.0) for i in range(4)]
lab += [obs(f"N{i}", negative=True, conf=0.4) for i in range(3)]
lab += [obs(f"n{i}", negative=True, conf=0.0) for i in range(7)]
rows = {round(r.thr, 2): r for r in RS.sweep(lab)}

r50 = rows[0.50]
check("5.1 at conf 0.50: TP 6, FN 4, FP 0, TN 10",
      (r50.tp, r50.fn, r50.fp, r50.tn) == (6, 4, 0, 10),
      f"{(r50.tp, r50.fn, r50.fp, r50.tn)}")
check("5.2 so precision 1.000 and recall 0.600",
      near(r50.precision, 1.0) and near(r50.recall, 0.6),
      f"{r50.precision}, {r50.recall}")
r25 = rows[0.25]
check("5.3 at conf 0.25: TP 10, FP 3 -> precision 10/13, recall 1.000",
      (r25.tp, r25.fp) == (10, 3) and near(r25.precision, 10 / 13, 1e-12)
      and near(r25.recall, 1.0), f"{r25.as_dict()}")
check("5.4 F1 is the harmonic mean of those two",
      near(r25.f1, 2 * (10 / 13) * 1.0 / ((10 / 13) + 1.0), 1e-12),
      f"{r25.f1}")

rec, vrec = RS.recommend(RS.sweep(lab), 0.90)
check("5.5 the recommendation is the LOWEST threshold clearing the bar",
      rec is not None and near(rec.thr, 0.45),
      "0.40 still admits the 0.40 false frames (precision 6/9 = 0.67); 0.45 "
      f"is the first that does not. got {None if rec is None else rec.thr}")
check("5.6 and it says out loud that it does not write the constant",
      "DEFAULT_CONF" in vrec.why and "NOT" in vrec.why, vrec.why)
check("5.7 DEFAULT_CONF is still ultralytics' 0.25, untouched by this tool",
      BD.DEFAULT_CONF == 0.25, f"{BD.DEFAULT_CONF}")

# both directions: no labels at all must NOT produce a recommendation
_r0, v0 = RS.recommend(RS.sweep([obs("u1"), obs("u2")]), 0.90)
check("5.8 unlabelled frames yield NO VERDICT, not a threshold",
      _r0 is None and v0.state == RS.NONE, v0.why)
# and a detector that fires on everything cannot be rescued by a threshold
allfire = [obs(f"x{i}", truth=1.0, conf=0.99, det=1.0) for i in range(10)]
allfire += [obs(f"y{i}", negative=True, conf=0.99) for i in range(10)]
_r1, v1 = RS.recommend(RS.sweep(allfire), 0.90)
check("5.9 a detector that fires on every negative FAILS rather than "
      "abstaining",
      _r1 is None and v1.state == RS.FAIL and "%" in v1.why, v1.why)


# ==========================================================================
print("\n6. THE TWO NEAR LIMITS are separate, and they can differ")
# ==========================================================================

# The detector finds the box at every distance in this bag. Depth does not
# survive below the D455's minimum, which is exactly what a D455 does.
two = []
for d, has_depth in ((0.40, False), (0.60, True), (0.80, True)):
    for i in range(RS.GOOD_BIN_N):
        two.append(obs(f"{d}_{i}", truth=d, conf=0.9,
                       det=d if has_depth else None,
                       det_reason="" if has_depth else BG.R_NO_DEPTH))
b_two = RS.make_bins(two, 0.20)
nd, vnd = RS.near_limit(b_two, 0.25, "detector")
nz, vnz = RS.near_limit(b_two, 0.25, "depth")
check("6.1 the DETECTOR limit is not in this bag - it works at the closest "
      "distance recorded",
      nd is None and vnd.state == RS.NONE and "BELOW" in vnd.why, vnd.why)
check("6.2 the DEPTH limit IS in this bag, and it is named",
      nz is not None and near(nz, 0.60) and vnz.state == RS.PASS,
      f"{nz}: {vnz.why}")
check("6.3 so the two columns genuinely differ on the same recording",
      nd != nz,
      "the detector losing a box that fills the frame and the D455 returning "
      "nothing inside its minimum range are two faults with two fixes, and a "
      "single 'near limit' number hides which one you have")

# and the depth column says something useful when there is no depth at all
nodepth = [obs(f"z{i}", truth=0.60, conf=0.9,
               det_reason="no depth in this input")
           for i in range(RS.GOOD_BIN_N)]
_n2, vnz2 = RS.near_limit(RS.make_bins(nodepth, 0.25), 0.25, "depth")
check("6.4 an image folder cannot measure the depth limit, and says so",
      vnz2.state == RS.NONE and "no depth" in vnz2.why
      and "camera_session" in vnz2.why, vnz2.why)


# ==========================================================================
print("\n7. THE STANDOFF - the one that decides whether the mission closes")
# ==========================================================================

check("7.1 the standoff window is DERIVED from box_inspect, not typed",
      near(RS.STANDOFF_NEAR_M, BI.InspectSpec().standoff_m)
      and near(RS.STANDOFF_FAR_M,
               BI.InspectSpec().standoff_m + BI.SENSOR_FORWARD_OFFSET_M),
      f"{RS.STANDOFF_NEAR_M} to {RS.STANDOFF_FAR_M}")

good_so = [obs(f"S{i}", truth=RS.STANDOFF_NEAR_M, conf=0.9,
               det=RS.STANDOFF_NEAR_M) for i in range(RS.GOOD_BIN_N)]
i_ok, v_ok = RS.standoff_check(good_so, 0.25)
check("7.2 detection and depth both landing at the standoff PASSES",
      v_ok.state == RS.PASS and i_ok["both"] == RS.GOOD_BIN_N, v_ok.why)

# detected, but no depth: box_goal cannot place the box, so no goal is set
nodep_so = [obs(f"D{i}", truth=RS.STANDOFF_FAR_M, conf=0.9)
            for i in range(RS.GOOD_BIN_N)]
i_bad, v_bad = RS.standoff_check(nodep_so, 0.25)
check("7.3 detected but NO DEPTH at the standoff is a FAIL, not a pass",
      v_bad.state == RS.FAIL and i_bad["detected"] == RS.GOOD_BIN_N
      and i_bad["both"] == 0,
      "the approach cannot close on a detection box_goal will refuse; "
      f"got {v_bad.state}: {v_bad.why}")
check("7.4 and the FAIL says it outranks the rest of the report",
      "outranks" in v_bad.why, v_bad.why)
i_thin, v_thin = RS.standoff_check(good_so[:3], 0.25)
check("7.5 three frames at the standoff is NO VERDICT, not a pass",
      v_thin.state == RS.NONE and "must not skip" in v_thin.why, v_thin.why)


# ==========================================================================
print("\n8. false positives: a rate with its sample size, never a bare 0%")
# ==========================================================================

zero14 = [obs(f"z{i}", negative=True, conf=0.0) for i in range(14)]
i_fp, v_fp = RS.false_positives(zero14, 0.25)
check("8.1 zero of fourteen is NOT a pass at a 1% bar - it is NO VERDICT",
      v_fp.state == RS.NONE and "19.3%" in v_fp.why,
      "0 of 14 bounds the rate at 19.3%, and the derived bar is 1.02%; "
      f"got {v_fp.state}: {v_fp.why}")
check("8.2 the bar itself is DERIVED from the re-fix window",
      near(RS.MAX_FP_RATE,
           1.0 - RS.REFIX_CONFIDENCE ** (1.0 / RS.REFIX_FRAMES)),
      f"{RS.MAX_FP_RATE}")
zero400 = [obs(f"Z{i}", negative=True, conf=0.0) for i in range(400)]
_i, v_fp2 = RS.false_positives(zero400, 0.25)
check("8.3 but zero of four hundred DOES pass, so this is not an abstention "
      "machine",
      v_fp2.state == RS.PASS, v_fp2.why)
noisy = [obs(f"F{i}", negative=True, conf=0.9 if i < 40 else 0.0)
         for i in range(100)]
_i, v_fp3 = RS.false_positives(noisy, 0.25)
check("8.4 a 40% false rate FAILS and says what it costs",
      v_fp3.state == RS.FAIL and ("waste" in v_fp3.why
                                  or "wall" in v_fp3.why), v_fp3.why)
_i4, v_fp4 = RS.false_positives([obs("u1"), obs("u2", conf=0.9)], 0.25)
check("8.5 unlabelled frames give a raw COUNT and refuse to call it a rate",
      v_fp4.state == RS.NONE and "NOT a rate" in v_fp4.why
      and _i4["unlabelled_firing"] == 1, f"{_i4} {v_fp4.why}")


# ==========================================================================
print("\n9. a whole synthetic camera_session on a temp dir, end to end")
# ==========================================================================

def _have(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


if not (_have("cv2") and _have("zstandard")):
    skip("9.x the synthetic session",
         "needs cv2 and zstandard, which write the colour and depth parts. "
         "The loader is therefore UNTESTED on this machine, not passing")
else:
    import cv2                                              # noqa: E402
    import camera_link as CL                                # noqa: E402

    root = tempfile.mkdtemp(prefix="brs_session_")
    os.makedirs(os.path.join(root, "frames"))
    H, W = 120, 160
    plan = [(0.40, False), (0.65, True), (1.10, True)]
    rows_out = []
    n_each = 10
    for gi, (dist, depth_live) in enumerate(plan):
        for k in range(n_each):
            i = gi * n_each + k
            base = f"{i:06d}"
            img = np.full((H, W, 3), 40, np.uint8)
            img[30:90, 50:110] = 200                # something to look at
            cv2.imwrite(os.path.join(root, "frames", base + ".jpg"), img)
            z = np.zeros((H, W), np.uint16)
            if depth_live:
                z[:] = int(round(dist / 0.001))
            blob = CL.encode_depth(z)
            open(os.path.join(root, "frames", base + ".depth.zst"),
                 "wb").write(blob)
            rows_out.append({
                "i": i, "colour": f"frames/{base}.jpg",
                "depth": f"frames/{base}.depth.zst", "depth_scale": 0.001,
                "intrinsics": {"width": W, "height": H, "fx": 80.0,
                               "fy": 80.0, "ppx": W / 2, "ppy": H / 2}})
    with open(os.path.join(root, "frames.jsonl"), "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    json.dump({"session_version": 2, "colour_format": "jpeg",
               "depth_format": "zstd-u16le"},
              open(os.path.join(root, "meta.json"), "w"))

    refs, meta = RS.load_session(root)
    check("9.1 the session loads, colour and depth per frame",
          len(refs) == 3 * n_each
          and all(r.depth_path and r.depth_hw == (H, W) for r in refs),
          f"{len(refs)} refs")

    # A detector that always finds the same big box. The depth is what varies.
    box = BD.Detection(50.0, 30.0, 110.0, 90.0, 0.9, "box", 0)
    det = BD.FakeDetector([[box]])
    truth = {f"{i:06d}.jpg": plan[i // n_each][0]
             for i in range(3 * n_each)}
    res = RS.study(refs, det, truth=truth, bin_m=0.25)
    o_by = {o.key: o for o in res["obs"]}
    check("9.2 depth decodes to metres through the real camera_link codec",
          near(o_by["000010.jpg"].det_m, 0.65, 1e-3)
          and near(o_by["000020.jpg"].det_m, 1.10, 1e-3),
          f"{o_by['000010.jpg'].det_m}, {o_by['000020.jpg'].det_m}")
    check("9.3 an all-zero depth frame is refused by name, not read as 0 m",
          o_by["000000.jpg"].det_m is None
          and o_by["000000.jpg"].det_reason == BG.R_NO_DEPTH,
          f"{o_by['000000.jpg'].det_reason}")
    check("9.4 the CENTRE probe agrees with the detection probe when the box "
          "covers the centre",
          near(o_by["000010.jpg"].centre_m, 0.65, 1e-3),
          f"{o_by['000010.jpg'].centre_m}")
    check("9.5 the study runs end to end and produces JSON that serialises",
          isinstance(json.dumps(RS.to_json(res, {"mode": "test",
                                                 "root": root})), str))
    # and the report renders without an exception, which is the other half of
    # a tool being usable
    import io                                               # noqa: E402
    buf = io.StringIO()
    RS.render(res["obs"], res["bins"], res["rows"], res["thr_used"],
              res["verdicts"],
              {"input": {"mode": "test", "root": root},
               "detector": res["detector"], "landmarks": res["landmarks"]},
              out=buf)
    txt = buf.getvalue()
    check("9.6 the report renders, and names the standoff and DEFAULT_CONF",
          "THE STANDOFF" in txt and "DEFAULT_CONF" in txt
          and "THIS TOOL DOES NOT CHANGE IT" in txt, txt[:200])
    shutil.rmtree(root, ignore_errors=True)


# ==========================================================================
print("\n10. the protocol is derived, and it is short")
# ==========================================================================

lines = RS.protocol_lines()
txt = "\n".join(lines)
for want, why in ((f"{RS.STANDOFF_NEAR_M:5.2f} m", "the standoff"),
                  (f"{RS.MIN_RANGE_M:5.2f} m", "the D455 spec minimum"),
                  (f"{RS.DECODE_MAX_M:5.2f} m", "the 10 cm code decode limit")):
    check(f"10.1 the protocol names {why} as a distance to record",
          want in txt, f"{want!r} not in the protocol")
check("10.2 it asks for NEGATIVES and says what is lost without them",
      "NEGATIVES" in txt and "precision" in txt, "")
check("10.3 it says what to hold constant and what to vary",
      "HOLD CONSTANT" in txt and "VARY" in txt, "")
check("10.4 it says what to write down",
      "WRITE DOWN" in txt and "tape" in txt, "")
check("10.5 it is SHORT enough that somebody runs it: six distances",
      sum(1 for ln in lines if ln.strip().endswith("m") is False
          and " m   " in ln) == 6,
      "a protocol nobody runs is worth nothing; "
      f"{sum(1 for ln in lines if ' m   ' in ln)} distance rows")
big = RS.protocol_lines(box_size_m=0.60)
small = RS.protocol_lines(box_size_m=0.15)
check("10.6 the acquisition distance scales with the box, so it is derived "
      "rather than typed",
      "\n".join(big) != "\n".join(small), "")


# ==========================================================================
print("\n11. the command line refuses what it cannot do, at STARTUP")
# ==========================================================================

check("11.1 --protocol needs neither weights nor a recording",
      RS.main(["--protocol"]) == 0)
check("11.2 both --session and --images is refused",
      RS.main(["--session", "a", "--images", "b"]) == 2)
check("11.3 neither is refused",
      RS.main([]) == 2)
check("11.4 a real backend with no weights path is refused BEFORE any frame",
      RS.main(["--images", ROOT, "--backend", "onnx"]) == 2,
      "box_detector raises DetectorError at construction, naming the file; "
      "CLAUDE.md 27.6c is the record of a lazy import shipping a whole "
      "transport untested")
_missing = os.path.join(tempfile.gettempdir(), "no_such_weights_12345.onnx")
check("11.5 a weights path that does not exist is refused by NAME",
      RS.main(["--images", ROOT, "--backend", "onnx",
               "--detector", _missing]) == 2)


# ==========================================================================
print("\n" + "=" * 70)
if SKIPPED:
    print(f"{len(SKIPPED)} GROUPS SKIPPED - they did not run, they did not pass")
    for s in SKIPPED:
        print(f"  skipped: {s}")
if FAILED:
    print(f"{len(FAILED)} CHECKS FAILED")
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL TESTS PASSED")
