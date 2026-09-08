"""box_range_study.py - how close, how far, and at what confidence does the
box detector actually work. Offline, on a recording, with no robot involved.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python box_range_study.py --protocol
    /mnt/ssd/tank_venv/bin/python box_range_study.py \
        --detector box_detector_out/box_detector_768.onnx \
        --session sessions/box_range_2026-09-08 \
        --json box_range_study.json

WHY THIS EXISTS. REALSENSE_PLAN.md section 14 step 5 is "detection OFFLINE on
recordings, precision and recall on a bag, BEFORE it can ever set a goal", and
Pranav asked the question that step is for: *"do i need to get any data from
the camera like how close the object can be before it stops detecting anything
stuff like that that we didnt measure"*.

The answer is yes, and this is the tool that turns the recording into the
numbers. OFFLINE is the point: the same bag can be re-run at a different
threshold, with a different detector, as many times as anyone likes, and no
run of it can move the tank.

-- WHAT IT MEASURES, AND WHY EACH ONE DECIDES SOMETHING ------------------

1.  THE CURVE. Detection rate and the confidence distribution against
    distance. Not a threshold, a distribution: CLAUDE.md 13.6b's rule is to
    write the distribution next to the number, because a bare rate can only be
    trusted and a distribution can be checked.

2.  THE TWO NEAR LIMITS, and they are TWO because they are two different
    faults with two different fixes:

        the DETECTOR stops finding the box because it fills the frame and is
        cut by the edge          -> more training data, or a wider lens
        the DEPTH stops returning inside the box because the D455 is past its
        minimum range            -> nothing software can do; back the tank off

    `colour_fusion.MIN_RANGE_M` is 0.52 m and its own comment says it is the
    D455 SPEC figure, never measured on this camera. This tool reports whether
    the data agrees with 0.52 and does NOT edit the constant.

3.  THE FAR LIMIT and how the confidence decays toward it.

4.  A THRESHOLD RECOMMENDATION. `box_detector.DEFAULT_CONF` is 0.25, an
    ULTRALYTICS DEFAULT, and box_detector.py says so in its own header: *"the
    number that should replace DEFAULT_CONF is read off PR_curve.png ...
    until then a low threshold means more false boxes"*. This sweeps the
    threshold on THIS bag and reports precision and recall at each. It prints
    a recommendation with its cost in BOTH directions and it does not touch
    the constant. A human decides.

5.  THE STANDOFF CHECK, and it outranks everything else here. The mission
    drives to `box_inspect.InspectSpec().standoff_m` and stops. If detection
    and depth do not BOTH work at that distance, the approach step cannot
    close and the mission is not buildable as specified. That is a finding,
    not a tuning note.

6.  FALSE POSITIVES over frames labelled as holding no box, reported with the
    sample size and, when the count is zero, the one-sided upper bound that
    zero-of-n actually supports. "0%" is not a measurement.

-- IT MUST BE ABLE TO SAY NO VERDICT -------------------------------------

CLAUDE.md 20.1b: *"a diagnostic that can only ever answer, answers wrongly.
Make it able to say NO VERDICT, and make it say WHY."* And 17.10b is the
record of a bench script that read one low row among five and declared a
deadband that did not exist.

So every conclusion in this tool is a `Verdict` with three states, and the
third one is used. A bin under `MIN_BIN_N` prints its numbers and carries no
verdict. A curve whose nearest bin still passes reports the near limit as
BELOW the nearest distance recorded rather than naming that bin. A bag with no
labels gets raw counts and no rate.

-- THE DISTANCE AXIS IS THE PART THAT IS EASY TO GET WRONG ---------------

There are three candidate distances per frame and only two of them may be an
AXIS:

    truth        the operator's tape measure                DETECTOR-INDEPENDENT
    centre       depth median over a fixed window at the
                 centre of the frame                        DETECTOR-INDEPENDENT
    det          depth median over the middle third of the
                 DETECTION, which is what box_goal uses     needs a detection

`det` is reported, and it is the number the mission actually consumes, but it
can NEVER be the axis of a detection-rate curve. A bin built from it contains
only frames that were detected, so its detection rate is 1.0 by construction
and the curve says the detector is perfect at every range. That is a
survivorship artefact and it would look exactly like a result.

The `centre` probe has its own assumption, stated rather than hidden: it is
the distance to the box only when the box COVERS the centre window. At
`CENTRE_FRAC` 0.15 and the camera's measured f_x 643.4 px (capture_study's own
intrinsics), a 0.30 m box subtends

    0.40 m ->  482 px = 38% of a 1280 px frame     window is inside the box
    0.65 m ->  297 px = 23%                        inside
    1.00 m ->  193 px = 15%                        marginal, at the edge
    1.50 m ->  129 px = 10%                        NOT inside; this is a wall

so the centre probe is trustworthy over the near half of the mission's range
and not the far half. The protocol therefore asks for a TAPE distance on every
clip, and the tool reports the truth-versus-depth disagreement rather than
averaging the two together.

-- INPUTS -----------------------------------------------------------------

Either a `camera_session.SessionRecorder` directory:

    meta.json  frames.jsonl  frames/NNNNNN.jpg  frames/NNNNNN.depth.zst

or a plain directory of images, because the operator may not want to drive the
whole tank to take these photos. In image mode there is no depth, so the depth
column is empty and every depth conclusion is NO VERDICT with that as the
reason.

Ground truth comes from the filename or from a `--truth` file. The filename
convention is:

    box_0.65m_003.jpg      0.65 m, a box is present
    box_65cm_003.jpg       the same
    0.65m/img_003.jpg      the same, from the parent directory
    nobox_003.jpg          NO box present; this frame is a NEGATIVE

A `--truth` JSON maps a file's basename to metres, or to null / "none" for a
negative. It wins over the filename, and a disagreement between the two is
REPORTED rather than resolved silently.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import box_detector as BD                                   # noqa: E402
import box_goal as BG                                       # noqa: E402
import box_inspect as BI                                    # noqa: E402
import colour_fusion as CF                                  # noqa: E402


# ==========================================================================
# constants. Every one of them is DERIVED or IMPORTED, and says which.
# ==========================================================================

# IMPORTED, never retyped. `box_goal` already takes these from colour_fusion
# and verify_fixlists 30B.2 pins that with `is` rather than `==`; taking them
# from box_goal keeps this tool on the same single copy, so when
# measure_near_field.py finally runs (CLAUDE.md 27.9 item 3) and the near
# limit moves, this tool moves with it and cannot report against a stale one.
MIN_RANGE_M = BG.MIN_RANGE_M            # 0.52, D455 SPEC, not measured
MAX_RANGE_M = BG.MAX_RANGE_M            # 6.0, where geometry stops being trusted
EDGE_MARGIN_PX = BG.EDGE_MARGIN_PX      # 8 px, a bbox this close to the edge is CUT

# DERIVED from box_inspect, which derives it from the safety layer:
#   standoff_m = stop_distance 0.30 + arrival_radius 0.25 + margin 0.10 = 0.65
# and `_standoff_centre` then places the ROTATION CENTRE a further
# SENSOR_FORWARD_OFFSET_M back, so the sensor-to-face distance the tank
# actually settles at lies in [0.65, 0.7075] depending on heading.
STANDOFF_NEAR_M = BI.InspectSpec().standoff_m
STANDOFF_FAR_M = STANDOFF_NEAR_M + BI.SENSOR_FORWARD_OFFSET_M

# Half a plan cell (world_map cells are 0.10 m at the plan layer, 0.05 m in
# the observation grid), which is the resolution at which "the tank is at the
# standoff" is even a meaningful statement. Widens the standoff window on both
# sides so a tape measurement to the nearest centimetre lands in it.
STANDOFF_TOL_M = 0.05

# DERIVED, not typed: px_across = f_x * size / range, and a decoder wants
# px_per_module px over `modules` modules. box_inspect owns that derivation
# and REALSENSE_PLAN 10.3 owns the 1.62x correction behind the 640 px focal
# length. This is the furthest a fix still has to be good enough to act on.
DECODE_MAX_M = BI.CodeSpec().decode_max_m               # 1.524 m for a 10 cm code

# The centre probe's window, as a fraction of the frame each way. See the
# header for the subtended-width table this comes from: at 0.15 the window
# sits inside a 0.30 m box out to about 1.0 m and does not past it, which is
# the near half of the mission's range and exactly where the detector is
# expected to fail and a detector-independent distance is needed.
CENTRE_FRAC = 0.15

# The smallest number of frames in a bin that may carry a verdict at all.
# RULE OF THREE: with n successes out of n, the one-sided 95% upper bound on
# the failure rate is 1 - 0.05**(1/n).
#     n =  8  ->  31.2%
#     n = 20  ->  13.9%
# 8 is the floor to say anything; 20 is the bar for a CONFIDENT verdict, and
# it is the frames-per-distance the protocol asks for.
MIN_BIN_N = 8
GOOD_BIN_N = 20

# The per-frame rate a distance has to clear for the mission to work there.
# DERIVED, and the derivation is REALSENSE_PLAN 2.4's re-fix cadence: *"Re-issue
# `goto` every 1 to 2 s from the newest detection while the box stays in
# view."* At the 5 Hz the camera worker fuses at, one 1 s re-fix interval is 5
# frames, and for at least one of them to land with 95% confidence:
#
#     1 - (1 - p)**5 >= 0.95   ->   p >= 1 - 0.05**(1/5) = 0.451
#
# So a per-frame rate under 45% means a re-fix interval can pass with nothing
# to re-fix on, and the approach is open-loop for a second at a time.
REFIX_FRAMES = 5
REFIX_CONFIDENCE = 0.95
MIN_USEFUL_RATE = 1.0 - (1.0 - REFIX_CONFIDENCE) ** (1.0 / REFIX_FRAMES)

# And the same arithmetic from the other side, for false positives. A false
# frame only costs anything if the mission ACTS on it, and it acts on what
# survives a re-fix window. For at least one false detection to land in a
# 5-frame window with under a 5% chance:
#
#     1 - (1 - q)**5 <= 0.05   ->   q <= 1 - 0.95**(1/5) = 0.0102
#
# So the bar is about 1% per frame, not 10%, and that is worth knowing BEFORE
# anyone reads "0 of 14 fired" as a pass: 14 frames cannot resolve 1%.
MAX_FP_RATE = 1.0 - REFIX_CONFIDENCE ** (1.0 / REFIX_FRAMES)

# The precision the recommendation aims for. NOT derived - it is a POLICY
# choice about which error is worse, and box_detector.py already states which:
# *"a false box costs a wasted approach, a missed box costs the mission
# entirely"*. So the rule is "the lowest threshold whose precision clears this
# bar", which buys recall as cheaply as the bar allows. It is a flag, and the
# whole sweep is printed beside it so a different call is one glance away.
DEFAULT_MIN_PRECISION = 0.90

# Bin width for the curve. DERIVED from the thing the bins must not split: the
# standoff band is 0.65 to 0.7075 m, 5.75 cm wide, and a bin narrower than the
# band would scatter one operating point across several rows. 0.25 m holds the
# whole band in one bin and still gives four bins between the D455 minimum
# 0.52 and the 10 cm code's 1.524 m decode limit.
DEFAULT_BIN_M = 0.25

# Where the threshold sweep starts. Below DEFAULT_CONF 0.25 on purpose: the
# sweep cannot recommend a threshold it never evaluated, and the interesting
# question is whether 0.25 is too HIGH.
#
# WHY SWEEPING AFTER THE FACT IS EXACT, and it is worth the line: NMS walks
# the candidates in descending score and only ever suppresses a LOWER-scored
# box. Adding candidates below T therefore cannot suppress any box above T, so
# {boxes kept by NMS at conf `SWEEP_MIN`} filtered to score >= T is the SAME
# set as running NMS at conf T. One inference pass covers the whole sweep.
SWEEP_MIN = 0.05
SWEEP_STEP = 0.05
SWEEP_MAX = 0.95

# Distances outside this are refused by the filename parser rather than
# accepted. A "768" in `box_detector_768` is not 768 metres, and a parser that
# will believe any number is how a model filename becomes a data point.
TRUTH_MIN_M = 0.05
TRUTH_MAX_M = 20.0

# Tokens that mark a frame as holding NO box. Whole tokens between separators,
# never a substring: "nobox" must not be found inside "phenobox", and more to
# the point "neg" must not fire on "negative_space_test".
NEGATIVE_TOKENS = ("nobox", "noboxes", "empty", "neg", "negative")


# ==========================================================================
# verdicts, which are allowed to abstain
# ==========================================================================

PASS = "PASS"
FAIL = "FAIL"
NONE = "NO VERDICT"


@dataclass
class Verdict:
    """A conclusion, or an explicit refusal to draw one.

    `state` is PASS, FAIL or NO VERDICT. `why` is never empty for NO VERDICT
    and never empty for FAIL, because a refusal that does not say what was
    missing sends the next session looking in the wrong place - which is the
    entire content of CLAUDE.md 17.10b.
    """

    state: str
    what: str
    why: str = ""
    value: Any = None

    def __post_init__(self) -> None:
        if self.state in (FAIL, NONE) and not self.why:
            raise ValueError(f"a {self.state} must say why: {self.what!r}")

    def line(self) -> str:
        s = f"  [{self.state:^10}] {self.what}"
        return s + (f"\n{'':<15}{self.why}" if self.why else "")

    def as_dict(self) -> Dict[str, Any]:
        return {"state": self.state, "what": self.what, "why": self.why,
                "value": self.value}


def binom_bounds(x: int, n: int, confidence: float = 0.95
                 ) -> Tuple[float, float]:
    """Exact (Clopper-Pearson) bounds on a rate after x events in n trials.

    Each end is a ONE-SIDED `confidence` bound, found by bisecting the exact
    binomial tail - so the pair is a 90% two-sided interval at the default and
    the upper end for x = 0 is exactly `upper_bound_zero(n)`, which is the
    rule of three. No scipy: `math.comb` is exact and n here is tens.

    This exists because the instruction that governs this whole tool is that a
    verdict may not rest on one reading. A rate of 1 in 14 is somewhere
    between 0.4% and 30%, and those two numbers say opposite things about the
    mission. Printing 7% and stopping is how that gets lost.
    """
    n = int(n)
    x = int(x)
    if n <= 0:
        return 0.0, 1.0
    a = 1.0 - confidence

    def cdf_le(p: float, k: int) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
                   for i in range(0, k + 1))

    if x == 0:
        lo = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):                     # 2**-80, far past float64
            m = 0.5 * (lo + hi)
            # P(X >= x | m) = 1 - P(X <= x-1 | m)
            (lo, hi) = (m, hi) if (1.0 - cdf_le(m, x - 1)) < a else (lo, m)
        lo = 0.5 * (lo + hi)
    if x == n:
        hi = 1.0
    else:
        lo2, hi2 = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (lo2 + hi2)
            (lo2, hi2) = (lo2, m) if cdf_le(m, x) < a else (m, hi2)
        hi = 0.5 * (lo2 + hi2)
    return lo, hi


def upper_bound_zero(n: int, confidence: float = 0.95) -> float:
    """The one-sided upper bound on a rate after n trials and ZERO events.

    1 - (1-confidence)**(1/n). This is the reason "0 false positives" is not
    a measurement without its n beside it: 0 of 14 bounds the rate at 19.3%,
    0 of 100 bounds it at 3.0%, and those are very different claims.
    """
    n = int(n)
    if n <= 0:
        return 1.0
    return 1.0 - (1.0 - confidence) ** (1.0 / n)


# ==========================================================================
# ground truth: from a filename, or from a file
# ==========================================================================

# Order matters: mm before m, so "650mm" is not read as "650 m". Each pattern
# requires a separator or a string start before the number, so the "768" in
# "box_detector_768" cannot be picked up as a distance by the bare-metre form.
_UNIT_PATTERNS: Tuple[Tuple[str, float], ...] = (
    (r"(?:^|[_\-. /])(\d+(?:\.\d+)?)\s*mm(?![a-z])", 1e-3),
    (r"(?:^|[_\-. /])(\d+(?:\.\d+)?)\s*cm(?![a-z])", 1e-2),
    (r"(?:^|[_\-. /])(\d+(?:\.\d+)?)\s*m(?![a-z0-9])", 1.0),
)

_NEG_RE = re.compile(
    r"(?:^|[_\-. /])(" + "|".join(NEGATIVE_TOKENS) + r")(?:$|[_\-. /])",
    re.IGNORECASE)


@dataclass
class NameLabel:
    """What a filename claims. `distance_m` None means it did not say."""

    distance_m: Optional[float] = None
    negative: bool = False
    problem: str = ""


def parse_name(name: str) -> NameLabel:
    """Read a distance and a present/absent flag out of one name.

    REFUSES rather than guesses. Two different distances in one name, or a
    distance outside [TRUTH_MIN_M, TRUTH_MAX_M], come back as a `problem` and
    no distance. A parser that will believe any number in a filename is how a
    model version or a frame index becomes a data point, and the failure is
    silent: the curve just gets a row nobody can explain.
    """
    low = str(name).lower()
    neg = bool(_NEG_RE.search(low))
    found: List[float] = []
    for pat, mul in _UNIT_PATTERNS:
        for m in re.finditer(pat, low):
            found.append(float(m.group(1)) * mul)
        if found:
            break                       # first unit that matches wins, mm > cm > m
    if not found:
        return NameLabel(None, neg)
    uniq = sorted({round(v, 6) for v in found})
    if len(uniq) > 1:
        return NameLabel(None, neg,
                         f"{name!r} names {len(uniq)} distances {uniq}; a name "
                         f"has to say one thing")
    d = uniq[0]
    if not (TRUTH_MIN_M <= d <= TRUTH_MAX_M):
        return NameLabel(None, neg,
                         f"{name!r} parses to {d} m, outside the "
                         f"{TRUTH_MIN_M} to {TRUTH_MAX_M} m a tape measurement "
                         f"of a box in a room can be")
    if neg:
        return NameLabel(None, True,
                         f"{name!r} says both {d} m and 'no box'; a negative "
                         f"frame has no distance to a box")
    return NameLabel(d, False)


def load_truth(path: str) -> Dict[str, Optional[float]]:
    """basename -> metres, or None for "there is no box in this frame".

    JSON object, or CSV with two columns. An empty / "none" / "null" / "no"
    value is a NEGATIVE and is kept as None, which is why the return type is
    Optional and why callers must check membership rather than truthiness: a
    key present with None is a labelled negative and a key absent is unknown,
    and collapsing those two is how a negative becomes an unlabelled frame.
    """
    out: Dict[str, Optional[float]] = {}
    txt = open(path).read()
    if txt.lstrip().startswith("{"):
        raw = json.loads(txt)
        items = list(raw.items())
    else:
        items = []
        for ln in txt.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = [p.strip() for p in ln.split(",")]
            if parts[0].lower() in ("name", "file", "filename", "frame"):
                continue                # a header row
            items.append((parts[0], parts[1] if len(parts) > 1 else ""))
    for k, v in items:
        key = os.path.basename(str(k))
        if v is None:
            out[key] = None
            continue
        s = str(v).strip().lower()
        if s in ("", "none", "null", "no", "false", "nobox", "negative"):
            out[key] = None
            continue
        try:
            d = float(s)
        except ValueError:
            raise ValueError(
                f"{path}: {k!r} has value {v!r}, which is neither a distance "
                f"in metres nor one of the no-box markers "
                f"(none/null/no/false/nobox/negative)")
        if not (TRUTH_MIN_M <= d <= TRUTH_MAX_M):
            raise ValueError(
                f"{path}: {k!r} is {d} m, outside {TRUTH_MIN_M} to "
                f"{TRUTH_MAX_M} m")
        out[key] = d
    return out


# ==========================================================================
# the inputs
# ==========================================================================

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class FrameRef:
    """One frame on disk, before anything has been run on it."""

    key: str                                    # basename of the colour file
    colour_path: str
    depth_path: Optional[str] = None
    depth_hw: Optional[Tuple[int, int]] = None
    depth_scale: float = 0.001
    row: Optional[Dict[str, Any]] = None        # the frames.jsonl row, if any


def load_session(root: str) -> Tuple[List[FrameRef], Dict[str, Any]]:
    """A `camera_session` directory. Colour AND depth, so every measurement
    in this tool is available.

    The depth dimensions come from the row's own `intrinsics`, because
    `camera_link.decode_depth` needs a shape and the blob does not carry one.
    Depth is ALIGNED to colour on this camera (pi_camera_node aligns before
    publishing), so a row whose depth does not decode to the colour's shape is
    refused by name rather than reshaped into something plausible.
    """
    fj = os.path.join(root, "frames.jsonl")
    if not os.path.exists(fj):
        raise FileNotFoundError(
            f"{root} is not a camera_session directory: no frames.jsonl. "
            f"Use --images for a plain directory of pictures.")
    meta: Dict[str, Any] = {}
    mp = os.path.join(root, "meta.json")
    if os.path.exists(mp):
        try:
            meta = json.load(open(mp))
        except Exception as e:
            meta = {"meta_json_error": str(e)}
    refs: List[FrameRef] = []
    for ln in open(fj):
        ln = ln.strip()
        if not ln:
            continue
        row = json.loads(ln)
        cp = os.path.join(root, str(row.get("colour", "")))
        if not row.get("colour") or not os.path.exists(cp):
            continue
        dp = os.path.join(root, str(row.get("depth", "")))
        intr = row.get("intrinsics") or {}
        hw = None
        if intr.get("height") and intr.get("width"):
            hw = (int(intr["height"]), int(intr["width"]))
        refs.append(FrameRef(
            key=os.path.basename(cp), colour_path=cp,
            depth_path=dp if row.get("depth") and os.path.exists(dp) else None,
            depth_hw=hw,
            depth_scale=float(row.get("depth_scale", 0.001)),
            row=row))
    return refs, meta


def load_images(root: str) -> Tuple[List[FrameRef], Dict[str, Any]]:
    """A plain directory of pictures, recursed, so `0.65m/img.jpg` works.

    No depth. Every depth conclusion is then NO VERDICT with "this is an image
    directory" as the reason, which is the honest answer and not a zero.
    """
    refs: List[FrameRef] = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXT:
                p = os.path.join(dirpath, fn)
                refs.append(FrameRef(key=fn, colour_path=p))
    refs.sort(key=lambda r: r.colour_path)
    return refs, {"images_root": os.path.abspath(root)}


def read_colour_rgb(path: str) -> np.ndarray:
    """(H, W, 3) uint8 RGB.

    `bgr_to_rgb` and not a slice, because box_detector owns that swap and its
    own comment is the reason: a BGR/RGB mix-up survives every geometric check
    ever written and turns a red box blue, so the conversion lives in exactly
    one place.
    """
    cv2 = BD._cv2()
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read {path} as an image")
    return BD.bgr_to_rgb(bgr)


def read_depth_m(ref: FrameRef, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """(H, W) float32 metres, or None when this frame has no depth."""
    if not ref.depth_path:
        return None
    import camera_link as CL
    h, w = ref.depth_hw or hw
    blob = open(ref.depth_path, "rb").read()
    z16 = CL.decode_depth(blob, int(h), int(w))
    return z16.astype(np.float32) * float(ref.depth_scale)


# ==========================================================================
# one frame's worth of measurement
# ==========================================================================

@dataclass
class Obs:
    """Everything measured about one frame, before any binning."""

    key: str
    # the two DETECTOR-INDEPENDENT distances. Either may be the axis.
    truth_m: Optional[float] = None
    centre_m: Optional[float] = None
    centre_reason: str = ""
    # the distance box_goal would actually use. Reported, never an axis.
    det_m: Optional[float] = None
    det_reason: str = ""
    labelled_negative: bool = False
    # detections, confidence descending, at SWEEP_MIN
    confs: List[float] = field(default_factory=list)
    best_conf: float = 0.0
    best_touches_border: bool = False
    n_depth_valid: int = 0
    n_depth_window: int = 0
    hw: Tuple[int, int] = (0, 0)
    problem: str = ""

    @property
    def axis_m(self) -> Optional[float]:
        return self.truth_m if self.truth_m is not None else self.centre_m

    @property
    def axis_src(self) -> str:
        if self.truth_m is not None:
            return "truth"
        if self.centre_m is not None:
            return "centre"
        return "none"

    @property
    def positive(self) -> Optional[bool]:
        """True = a box is there, False = no box, None = nobody said."""
        if self.labelled_negative:
            return False
        if self.truth_m is not None:
            return True
        return None

    def detected(self, thr: float) -> bool:
        return self.best_conf >= thr

    def as_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "truth_m": _r(self.truth_m),
                "centre_m": _r(self.centre_m), "det_m": _r(self.det_m),
                "centre_reason": self.centre_reason,
                "det_reason": self.det_reason,
                "negative": self.labelled_negative,
                "best_conf": round(float(self.best_conf), 4),
                "n_det": len(self.confs),
                "border": self.best_touches_border,
                "problem": self.problem}


def _r(v, n: int = 3):
    if v is None:
        return None
    v = float(v)
    return None if not math.isfinite(v) else round(v, n)


def centre_window(h: int, w: int, frac: float = CENTRE_FRAC) -> BD.Detection:
    """The fixed centre window, expressed as a Detection so the SAME
    `box_goal.summarise_depth` runs on it as on a real detection.

    One code path for both probes on purpose: if the centre probe used its own
    median it could disagree with the detection probe for reasons that are
    about the two implementations rather than about the camera, and this whole
    tool exists to compare those two numbers.

    `summarise_depth` takes the middle third OF WHAT IT IS GIVEN, so the
    window handed over is widened by 1/MEDIAN_FRAC to leave a probe of exactly
    `frac` of the frame.
    """
    span = frac / BG.MEDIAN_FRAC
    hw = 0.5 * span * w
    hh = 0.5 * span * h
    return BD.Detection(0.5 * w - hw, 0.5 * h - hh,
                        0.5 * w + hw, 0.5 * h + hh, 1.0, "centre", 0)


def measure_frame(ref: FrameRef, det: BD.Detector, *,
                  truth: Dict[str, Optional[float]],
                  centre_frac: float = CENTRE_FRAC) -> Obs:
    """Run the detector and both depth probes on one frame."""
    o = Obs(key=ref.key)

    # -- the label. A --truth entry WINS over the filename, and the two
    # disagreeing is recorded as a problem rather than resolved quietly.
    nl = parse_name(ref.colour_path)
    if nl.problem:
        o.problem = nl.problem
    o.truth_m = nl.distance_m
    o.labelled_negative = nl.negative
    if ref.key in truth:
        t = truth[ref.key]
        if t is None:
            if nl.distance_m is not None:
                o.problem = (f"--truth says no box, the filename says "
                             f"{nl.distance_m} m; --truth wins")
            o.truth_m, o.labelled_negative = None, True
        else:
            if nl.distance_m is not None and abs(nl.distance_m - t) > 1e-6:
                o.problem = (f"--truth says {t} m, the filename says "
                             f"{nl.distance_m} m; --truth wins")
            o.truth_m, o.labelled_negative = float(t), False

    rgb = read_colour_rgb(ref.colour_path)
    h, w = rgb.shape[:2]
    o.hw = (h, w)
    dets = det.detect(rgb)
    dets = sorted(dets, key=lambda d: -float(d.confidence))
    o.confs = [float(d.confidence) for d in dets]
    if dets:
        o.best_conf = float(dets[0].confidence)
        o.best_touches_border = bool(
            dets[0].touches_border(h, w, EDGE_MARGIN_PX))

    depth = read_depth_m(ref, (h, w))
    if depth is None:
        o.centre_reason = "no depth in this input"
        o.det_reason = "no depth in this input"
        return o
    if depth.shape != (h, w):
        o.problem = (f"depth is {depth.shape} and colour is {(h, w)}; this "
                     f"camera aligns depth to colour, so they must match")
        o.centre_reason = o.det_reason = "depth/colour shape mismatch"
        return o

    cs = BG.summarise_depth(centre_window(h, w, centre_frac), depth)
    o.centre_reason = cs.reason if not cs.ok else ""
    o.n_depth_valid, o.n_depth_window = cs.n_valid, cs.n_window
    if cs.ok:
        o.centre_m = float(cs.median_m)

    if dets:
        ds = BG.summarise_depth(dets[0], depth)
        o.det_reason = ds.reason if not ds.ok else ""
        if ds.ok:
            o.det_m = float(ds.median_m)
    else:
        o.det_reason = "no detection to read depth inside"
    return o


# ==========================================================================
# binning and the curve
# ==========================================================================

@dataclass
class Bin:
    lo: float
    hi: float
    obs: List[Obs] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.obs)

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def rate(self, thr: float) -> float:
        return (sum(1 for o in self.obs if o.detected(thr)) / self.n
                if self.n else float("nan"))

    def depth_rate(self) -> float:
        """Fraction with a usable depth INSIDE the detection - the number
        box_goal needs, not the number the frame happens to have somewhere."""
        return (sum(1 for o in self.obs if o.det_m is not None) / self.n
                if self.n else float("nan"))

    def joint_rate(self, thr: float) -> float:
        """Detected AND depth inside it. This is the rate the mission runs on:
        `box_goal.fix_box` refuses a detection with no depth, so a frame that
        is detected and has no depth produces no goal."""
        return (sum(1 for o in self.obs
                    if o.detected(thr) and o.det_m is not None) / self.n
                if self.n else float("nan"))

    def border_rate(self) -> float:
        d = [o for o in self.obs if o.best_conf > 0.0]
        return (sum(1 for o in d if o.best_touches_border) / len(d)
                if d else float("nan"))

    def conf_stats(self) -> Tuple[float, float, float]:
        """(p10, median, p90) of the best confidence per frame, INCLUDING the
        zeros from frames with no detection. Including them is the point: a
        median taken only over detections says the detector is confident right
        up to the range where it stops working at all."""
        if not self.obs:
            return (float("nan"),) * 3
        v = np.array([o.best_conf for o in self.obs], dtype=float)
        return tuple(float(x) for x in np.percentile(v, [10, 50, 90]))


def bin_index(d: float, bin_m: float) -> int:
    """floor(d / bin_m), with the bin EDGE belonging to the bin above it.

    A bare floor gets this wrong, silently, on ordinary tape distances:
    0.60 / 0.20 is 2.9999999999999996 in binary floating point, so a
    measurement taken at exactly a bin edge lands one bin BELOW where it
    belongs and the curve reports the wrong range for it. Rounding to 1e-9
    first is a nanometre - far tighter than any tape and far looser than the
    representation error - so a genuine 0.5999 stays below the edge and a
    0.6000 does not.

    Found by tests/test_box_range_study.py group 6, which built a bag whose
    distances were 0.40 / 0.60 / 0.80 at a 0.20 m bin and got two of them in
    one bin.
    """
    return int(math.floor(round(float(d) / float(bin_m), 9)))


def make_bins(obs: Sequence[Obs], bin_m: float) -> List[Bin]:
    """Uniform bins over whatever range the data covers.

    Only frames with a DETECTOR-INDEPENDENT distance are binned. See the
    header: a bin built from the detection's own depth has a detection rate of
    1.0 by construction.
    """
    have = [o for o in obs if o.axis_m is not None and o.positive is not False]
    if not have:
        return []
    lo = min(o.axis_m for o in have)
    hi = max(o.axis_m for o in have)
    i0 = bin_index(lo, bin_m)
    i1 = bin_index(hi, bin_m)
    bins = [Bin(i * bin_m, (i + 1) * bin_m) for i in range(i0, i1 + 1)]
    for o in have:
        k = min(bin_index(o.axis_m, bin_m) - i0, len(bins) - 1)
        bins[max(0, k)].obs.append(o)
    return [b for b in bins if b.n]


# ==========================================================================
# the threshold sweep. FRAME level, and it says so.
# ==========================================================================

@dataclass
class SweepRow:
    thr: float
    tp: int            # positive frames with at least one detection
    fn: int            # positive frames with none
    fp: int            # negative frames with at least one detection
    tn: int
    fp_dets: int       # detections on negative frames, which is a second rate

    @property
    def recall(self) -> float:
        n = self.tp + self.fn
        return self.tp / n if n else float("nan")

    @property
    def precision(self) -> float:
        n = self.tp + self.fp
        return self.tp / n if n else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if not (math.isfinite(p) and math.isfinite(r)) or (p + r) <= 0:
            return float("nan")
        return 2 * p * r / (p + r)

    def as_dict(self) -> Dict[str, Any]:
        return {"thr": round(self.thr, 3), "tp": self.tp, "fn": self.fn,
                "fp": self.fp, "tn": self.tn, "fp_dets": self.fp_dets,
                "precision": _r(self.precision, 4),
                "recall": _r(self.recall, 4), "f1": _r(self.f1, 4)}


def thresholds() -> List[float]:
    t = list(np.round(np.arange(SWEEP_MIN, SWEEP_MAX + 1e-9, SWEEP_STEP), 2))
    if BD.DEFAULT_CONF not in t:
        t.append(float(BD.DEFAULT_CONF))
    return sorted(float(x) for x in t)


def sweep(obs: Sequence[Obs]) -> List[SweepRow]:
    """Precision and recall against threshold, at FRAME level.

    FRAME level, deliberately, and it is a real limitation rather than a
    shortcut: without a ground-truth BOX per image there is no way to tell an
    extra detection on a positive frame from a second real box, so a
    detection-level precision would be an invention. Frame level needs only a
    per-image label, which is what a protocol a human will actually follow can
    produce, and it is the question the mission asks anyway - does this frame
    yield a goal.
    """
    pos = [o for o in obs if o.positive is True]
    neg = [o for o in obs if o.positive is False]
    rows = []
    for t in thresholds():
        tp = sum(1 for o in pos if o.detected(t))
        fp = sum(1 for o in neg if o.detected(t))
        rows.append(SweepRow(t, tp, len(pos) - tp, fp, len(neg) - fp,
                             sum(sum(1 for c in o.confs if c >= t)
                                 for o in neg)))
    return rows


def recommend(rows: Sequence[SweepRow], min_precision: float
              ) -> Tuple[Optional[SweepRow], Verdict]:
    """The lowest threshold clearing `min_precision`, or an honest refusal."""
    if not rows:
        return None, Verdict(NONE, "confidence threshold",
                             "nothing was labelled, so there is no precision "
                             "or recall to compute")
    n_pos = rows[0].tp + rows[0].fn
    n_neg = rows[0].fp + rows[0].tn
    if n_pos < MIN_BIN_N or n_neg < MIN_BIN_N:
        return None, Verdict(
            NONE, "confidence threshold",
            f"{n_pos} frames labelled as holding a box and {n_neg} as holding "
            f"none, against the {MIN_BIN_N} each this tool will draw a "
            f"conclusion from. Rule of three: {MIN_BIN_N} of {MIN_BIN_N} only "
            f"bounds the error rate at {upper_bound_zero(MIN_BIN_N):.0%}")
    ok = [r for r in rows if math.isfinite(r.precision)
          and r.precision >= min_precision]
    if not ok:
        best = max(rows, key=lambda r: (r.precision
                                        if math.isfinite(r.precision) else -1))
        return None, Verdict(
            FAIL, "confidence threshold",
            f"no threshold in {SWEEP_MIN} to {SWEEP_MAX} reaches "
            f"{min_precision:.0%} frame precision; the best is "
            f"{best.precision:.0%} at {best.thr:.2f}. Either the detector "
            f"fires on this room, or the negative frames are mislabelled")
    r = min(ok, key=lambda x: x.thr)
    return r, Verdict(
        PASS, "confidence threshold",
        f"{r.thr:.2f} is the LOWEST threshold clearing {min_precision:.0%} "
        f"frame precision, chosen low because box_detector.py prices the two "
        f"errors: a false box costs a wasted approach, a missed box costs the "
        f"mission. It is NOT written to box_detector.DEFAULT_CONF by this "
        f"tool", value=r.thr)


# ==========================================================================
# limits
# ==========================================================================

def _rate_state(x: int, n: int, bar: float, above_is_good: bool = True
                ) -> Tuple[str, float, float]:
    """(PASS/FAIL/NO VERDICT, ci_lo, ci_hi) for "is this rate past `bar`".

    The interval decides, never the point estimate. PASS only when the whole
    interval is on the good side, FAIL only when the whole interval is on the
    bad side, and NO VERDICT whenever it straddles the bar - which is the
    case a thin sample always produces and the case this tool exists to
    refuse to guess at.
    """
    lo, hi = binom_bounds(x, n)
    if above_is_good:
        if lo >= bar:
            return PASS, lo, hi
        if hi < bar:
            return FAIL, lo, hi
    else:
        if hi <= bar:
            return PASS, lo, hi
        if lo > bar:
            return FAIL, lo, hi
    return NONE, lo, hi


def _bin_hits(b: "Bin", thr: float, which: str) -> int:
    if which == "detector":
        return sum(1 for o in b.obs if o.detected(thr))
    return sum(1 for o in b.obs if o.det_m is not None)


def near_limit(bins: Sequence["Bin"], thr: float, which: str
               ) -> Tuple[Optional[float], Verdict]:
    """The closest distance at which `which` still works.

    `which` is "detector" (found the box) or "depth" (returned a usable median
    inside the detection). TWO columns, never one, because they are two
    different faults with two different fixes: the detector losing a box that
    fills the frame is a training-data problem, and depth dying inside the
    D455's minimum range is a physical one no software can reach.

    A limit is only named when the deciding bin's interval is entirely ABOVE
    the useful rate AND the bin below it is entirely BELOW. One bin that
    happens to read low is not a limit; CLAUDE.md 17.10b is the record of
    exactly that read being published as one.
    """
    tag = f"near limit ({which})"
    usable = [b for b in bins if b.n >= MIN_BIN_N]
    if not usable:
        return None, Verdict(
            NONE, tag,
            f"no distance bin holds {MIN_BIN_N} frames "
            f"(the fullest holds {max((b.n for b in bins), default=0)}). "
            f"{MIN_BIN_N} is the floor because {MIN_BIN_N} of {MIN_BIN_N} "
            f"only bounds the failure rate at "
            f"{upper_bound_zero(MIN_BIN_N):.0%}")
    if which == "depth" and all(o.det_reason == "no depth in this input"
                                for b in usable for o in b.obs):
        return None, Verdict(
            NONE, tag,
            "this input carries no depth at all, so the camera's near limit "
            "cannot be measured from it. Record a camera_session, not a "
            "picture folder")
    scored = [(b, *_rate_state(_bin_hits(b, thr, which), b.n, MIN_USEFUL_RATE))
              for b in usable]
    good = [t for t in scored if t[1] == PASS]
    if not good:
        best = max(scored, key=lambda t: t[2])
        return None, Verdict(
            FAIL if all(t[1] == FAIL for t in scored) else NONE, tag,
            f"no bin's interval clears the {MIN_USEFUL_RATE:.0%} per-frame "
            f"rate a 1 s re-fix needs (best lower bound {best[2]:.0%} at "
            f"{best[0].lo:.2f} to {best[0].hi:.2f} m), so there is no working "
            f"range to find a near limit of")
    lowest = min(good, key=lambda t: t[0].lo)[0]
    below = [t for t in scored if t[0].hi <= lowest.lo]
    if not below:
        return None, Verdict(
            NONE, tag,
            f"the nearest bin with enough frames ({lowest.lo:.2f} to "
            f"{lowest.hi:.2f} m) still works, so the limit is BELOW it and "
            f"this recording does not contain it. Record closer")
    nearest_below = max(below, key=lambda t: t[0].hi)
    if nearest_below[1] != FAIL:
        return None, Verdict(
            NONE, tag,
            f"works at {lowest.lo:.2f} to {lowest.hi:.2f} m, but the bin below "
            f"it ({nearest_below[0].lo:.2f} to {nearest_below[0].hi:.2f} m, "
            f"n={nearest_below[0].n}) has an interval of "
            f"{nearest_below[2]:.0%} to {nearest_below[3]:.0%} which STRADDLES "
            f"the {MIN_USEFUL_RATE:.0%} bar. That bin is neither working nor "
            f"broken at this sample size, so the limit is somewhere in it and "
            f"is not named. More frames there")
    return lowest.lo, Verdict(
        PASS, tag,
        f"works down to {lowest.lo:.2f} m (n={lowest.n}, rate at least "
        f"{min(t for t in [x[2] for x in good if x[0] is lowest]):.0%}) and "
        f"fails in the bin below ({nearest_below[0].lo:.2f} to "
        f"{nearest_below[0].hi:.2f} m, at most {nearest_below[3]:.0%})",
        value=round(lowest.lo, 3))


def far_limit(bins: Sequence["Bin"], thr: float
              ) -> Tuple[Optional[float], Verdict]:
    """The furthest distance still working, by the same interval rule."""
    usable = [b for b in bins if b.n >= MIN_BIN_N]
    if not usable:
        return None, Verdict(
            NONE, "far limit", f"no distance bin holds {MIN_BIN_N} frames")
    scored = [(b, *_rate_state(_bin_hits(b, thr, "detector"), b.n,
                               MIN_USEFUL_RATE)) for b in usable]
    good = [t for t in scored if t[1] == PASS]
    if not good:
        return None, Verdict(
            FAIL if all(t[1] == FAIL for t in scored) else NONE, "far limit",
            f"no bin's interval clears the {MIN_USEFUL_RATE:.0%} per-frame "
            f"rate a 1 s re-fix needs, at any distance in this recording")
    top = max(good, key=lambda t: t[0].hi)[0]
    above = [t for t in scored if t[0].lo >= top.hi]
    if not above:
        return None, Verdict(
            NONE, "far limit",
            f"the furthest bin with enough frames ({top.lo:.2f} to "
            f"{top.hi:.2f} m) still works, so the limit is BEYOND it and this "
            f"recording does not contain it. Record further away")
    nearest_above = min(above, key=lambda t: t[0].lo)
    if nearest_above[1] != FAIL:
        return None, Verdict(
            NONE, "far limit",
            f"works out to {top.hi:.2f} m, but the bin past it "
            f"({nearest_above[0].lo:.2f} to {nearest_above[0].hi:.2f} m, "
            f"n={nearest_above[0].n}) has an interval of "
            f"{nearest_above[2]:.0%} to {nearest_above[3]:.0%}, which "
            f"STRADDLES the {MIN_USEFUL_RATE:.0%} bar. The limit is inside "
            f"that bin and is not named")
    return top.hi, Verdict(
        PASS, "far limit",
        f"works out to {top.hi:.2f} m (n={top.n}) and fails past it "
        f"({nearest_above[0].lo:.2f} to {nearest_above[0].hi:.2f} m, at most "
        f"{nearest_above[3]:.0%})", value=round(top.hi, 3))


def standoff_check(obs: Sequence[Obs], thr: float) -> Tuple[Dict[str, Any],
                                                            Verdict]:
    """THE DECISIVE ONE. Do detection AND depth both work where the tank stops?

    The window is [standoff, standoff + sensor offset] widened by
    STANDOFF_TOL_M each way, because `box_inspect._standoff_centre` places the
    ROTATION CENTRE at `standoff + SENSOR_FORWARD_OFFSET_M` from the face and
    the sensor sits somewhere in between depending on heading.
    """
    lo = STANDOFF_NEAR_M - STANDOFF_TOL_M
    hi = STANDOFF_FAR_M + STANDOFF_TOL_M
    inw = [o for o in obs if o.positive is not False
           and o.axis_m is not None and lo <= o.axis_m <= hi]
    n = len(inw)
    det = sum(1 for o in inw if o.detected(thr))
    dep = sum(1 for o in inw if o.det_m is not None)
    both = sum(1 for o in inw if o.detected(thr) and o.det_m is not None)
    cut = sum(1 for o in inw if o.best_conf > 0.0 and o.best_touches_border)
    info = {"window_m": [round(lo, 3), round(hi, 3)], "n": n,
            "detected": det, "depth": dep, "both": both, "cut_by_edge": cut,
            "rate_detect": _r(det / n, 4) if n else None,
            "rate_depth": _r(dep / n, 4) if n else None,
            "rate_both": _r(both / n, 4) if n else None}
    if n < MIN_BIN_N:
        return info, Verdict(
            NONE, "THE STANDOFF",
            f"only {n} frames fall in the {lo:.2f} to {hi:.2f} m window the "
            f"tank actually stops in, against the {MIN_BIN_N} needed for a "
            f"verdict. This is the one distance the protocol must not skip: "
            f"if detection and depth do not both work here, the mission's "
            f"approach step cannot close")
    state, cl, ch = _rate_state(both, n, MIN_USEFUL_RATE)
    info["ci"] = [round(cl, 4), round(ch, 4)]
    body = (f"detection AND depth land together on {both}/{n} frames at "
            f"{lo:.2f} to {hi:.2f} m, a rate of {both / n:.0%} with a 90% "
            f"interval of {cl:.0%} to {ch:.0%}, against the "
            f"{MIN_USEFUL_RATE:.0%} a 1 s re-fix needs "
            f"({det}/{n} detected, {dep}/{n} with usable depth inside the "
            f"detection)")
    if state == PASS:
        return info, Verdict(PASS, "THE STANDOFF", body,
                             value=round(both / n, 4))
    if state == FAIL:
        return info, Verdict(
            FAIL, "THE STANDOFF",
            body + ". THE MISSION'S APPROACH STEP CANNOT CLOSE AS SPECIFIED. "
                   "This outranks every other finding here",
            value=round(both / n, 4))
    return info, Verdict(
        NONE, "THE STANDOFF",
        body + f". The interval STRADDLES the bar, so this recording says "
               f"neither. {GOOD_BIN_N} frames at the standoff is what the "
               f"protocol asks for and it is what settles this",
        value=round(both / n, 4))


def false_positives(obs: Sequence[Obs], thr: float
                    ) -> Tuple[Dict[str, Any], Verdict]:
    neg = [o for o in obs if o.positive is False]
    n = len(neg)
    fired = sum(1 for o in neg if o.detected(thr))
    dets = sum(sum(1 for c in o.confs if c >= thr) for o in neg)
    unlabelled = [o for o in obs if o.positive is None]
    info = {"n_negative": n, "frames_firing": fired, "detections": dets,
            "n_unlabelled": len(unlabelled),
            "unlabelled_firing": sum(1 for o in unlabelled
                                     if o.detected(thr))}
    if n == 0:
        return info, Verdict(
            NONE, "false positives",
            f"no frame is labelled as holding NO box, so there is no false "
            f"positive rate to report. {len(unlabelled)} frames are "
            f"unlabelled and {info['unlabelled_firing']} of them fired, which "
            f"is a raw count and NOT a rate - nobody has said whether those "
            f"frames contain a box")
    cl, ch = binom_bounds(fired, n)
    info["ci"] = [round(cl, 4), round(ch, 4)]
    info["bar"] = round(MAX_FP_RATE, 5)
    body = (f"{fired} of {n} negative frames fired at conf {thr:.2f} "
            f"({fired} detection" + ("" if dets == 1 else "s") +
            f" in total), a rate of {fired / n:.1%} with a 90% interval of "
            f"{cl:.1%} to {ch:.1%}")
    bar = (f"The bar is {MAX_FP_RATE:.2%} per frame, DERIVED the same way as "
           f"the useful rate: for a false detection to land inside a "
           f"{REFIX_FRAMES}-frame re-fix window less than 5% of the time, "
           f"q <= 1 - {REFIX_CONFIDENCE}**(1/{REFIX_FRAMES})")
    if n < MIN_BIN_N:
        return info, Verdict(
            NONE, "false positives",
            f"{body}. {n} frames is under the {MIN_BIN_N} this tool will "
            f"conclude from at all. {bar}")
    state, _cl, _ch = _rate_state(fired, n, MAX_FP_RATE, above_is_good=False)
    if state == PASS:
        return info, Verdict(PASS, "false positives",
                             f"{body}, entirely under the bar. {bar}",
                             value=round(fired / n, 4))
    if state == FAIL:
        return info, Verdict(
            FAIL, "false positives",
            f"{body}, entirely OVER the bar. {bar}. Every one of these is an "
            f"approach the tank would waste, or a goal set on a wall",
            value=round(fired / n, 4))
    return info, Verdict(
        NONE, "false positives",
        f"{body}, an interval that STRADDLES the bar, so this sample cannot "
        f"say. {bar}. Resolving a {MAX_FP_RATE:.1%} rate needs hundreds of "
        f"negative frames, which is a slow pan of the room and nothing more",
        value=round(fired / n, 4))


def distance_agreement(obs: Sequence[Obs]) -> Tuple[Dict[str, Any], Verdict]:
    """Truth against the depth median inside the detection. BOTH, never one.

    The prompt for this tool is explicit and so is the repo's history: two
    instruments measuring different things do not disagree, and the difference
    IS the signal (CLAUDE.md 15.9). Here the two are a tape to the FACE of the
    box and a depth median over the middle third of a bbox, so a systematic
    offset is expected - the bbox centre is not the nearest face - and its
    SIZE is the thing worth knowing before anybody trusts either.
    """
    pairs = [(o.truth_m, o.det_m, o.key) for o in obs
             if o.truth_m is not None and o.det_m is not None]
    info: Dict[str, Any] = {"n": len(pairs)}
    if len(pairs) < MIN_BIN_N:
        return info, Verdict(
            NONE, "truth vs depth",
            f"{len(pairs)} frames carry both a tape distance and a depth "
            f"median inside the detection, under {MIN_BIN_N}. Neither number "
            f"is being preferred here; there is simply not enough overlap to "
            f"compare them")
    d = np.array([b - a for a, b, _ in pairs], dtype=float)
    med = float(np.median(d))
    p10, p90 = (float(x) for x in np.percentile(d, [10, 90]))
    worst = max(pairs, key=lambda t: abs(t[1] - t[0]))
    info.update({"median_delta_m": round(med, 4),
                 "p10_delta_m": round(p10, 4), "p90_delta_m": round(p90, 4),
                 "worst": {"key": worst[2], "truth_m": _r(worst[0]),
                           "det_m": _r(worst[1]),
                           "delta_m": _r(worst[1] - worst[0])}})
    tol = BG.depth_tol_m(float(np.median([a for a, _b, _k in pairs])))
    ok = abs(med) <= tol and (p90 - p10) <= 2 * tol
    return info, Verdict(
        PASS if ok else FAIL, "truth vs depth",
        f"depth reads {med:+.3f} m against the tape (p10 {p10:+.3f}, p90 "
        f"{p90:+.3f}), against the {tol:.3f} m colour_fusion calls one "
        f"surface at this range"
        + ("" if ok else
           ". They are NOT interchangeable; the curve's axis says which one "
           "each bin used and the two are printed side by side"),
        value=round(med, 4))


# ==========================================================================
# the report
# ==========================================================================

def _pct(v: float) -> str:
    return "  -  " if not math.isfinite(v) else f"{100.0 * v:5.1f}"


def render(obs: List[Obs], bins: List[Bin], rows: List[SweepRow],
           thr_used: float, verdicts: List[Verdict], extra: Dict[str, Any],
           out=sys.stdout) -> None:
    p = lambda *a: print(*a, file=out)                          # noqa: E731

    src = extra["input"]
    p("")
    p("=" * 78)
    p("BOX RANGE STUDY")
    p("=" * 78)
    p(f"  input          {src['mode']}  {src['root']}")
    p(f"  detector       {extra['detector'].get('detector', '?')}"
      f"   swept from conf {SWEEP_MIN:.2f}")
    p(f"  frames         {len(obs)} read"
      f"   {sum(1 for o in obs if o.positive is True)} labelled box"
      f"   {sum(1 for o in obs if o.positive is False)} labelled no-box"
      f"   {sum(1 for o in obs if o.positive is None)} unlabelled")
    p(f"  depth          "
      f"{sum(1 for o in obs if o.centre_m is not None or o.det_m is not None)}"
      f" frames produced a depth median")
    probs = [o for o in obs if o.problem]
    if probs:
        p(f"  PROBLEMS       {len(probs)} frames, first few:")
        for o in probs[:5]:
            p(f"                 {o.key}: {o.problem}")

    p("")
    p("-- 1. THE CURVE -----------------------------------------------------")
    p(f"   axis: operator TAPE where given, else the CENTRE depth probe "
      f"({CENTRE_FRAC:.0%} window).")
    p(f"   never the detection's own depth: that bin would be 100% detected "
      f"by construction.")
    p(f"   rates at conf {thr_used:.2f}. conf p10/p50/p90 INCLUDE the zeros "
      f"from frames with no box found.")
    p("")
    p("     range m      n  axis         det%  depth%  both%  cut%   "
      "conf p10/p50/p90")
    if not bins:
        p("     (no frame carries a detector-independent distance, so there "
          "is no curve)")
    for b in bins:
        srcs = {}
        for o in b.obs:
            srcs[o.axis_src] = srcs.get(o.axis_src, 0) + 1
        smix = "+".join(f"{k}{v}" for k, v in sorted(srcs.items()))
        c10, c50, c90 = b.conf_stats()
        p(f"   {b.lo:5.2f}-{b.hi:4.2f} {b.n:6d}  {smix:<11} "
          f"{_pct(b.rate(thr_used))} {_pct(b.depth_rate())}  "
          f"{_pct(b.joint_rate(thr_used))} {_pct(b.border_rate())}   "
          f"{c10:.3f}/{c50:.3f}/{c90:.3f}"
          + ("" if b.n >= MIN_BIN_N else f"   (n<{MIN_BIN_N}, no verdict)"))

    p("")
    p("-- 2. THE MISSION'S OWN DISTANCES -----------------------------------")
    for name, d, why in extra["landmarks"]:
        near = [o for o in obs if o.positive is not False
                and o.axis_m is not None and abs(o.axis_m - d) <= 0.5 * DEFAULT_BIN_M]
        if near:
            r = sum(1 for o in near if o.detected(thr_used)) / len(near)
            j = sum(1 for o in near
                    if o.detected(thr_used) and o.det_m is not None) / len(near)
            cell = f"n={len(near):3d}  det {100*r:5.1f}%  both {100*j:5.1f}%"
        else:
            cell = "no frames within half a bin of it"
        p(f"   {name:<26} {d:5.2f} m   {cell}")
        p(f"     {why}")

    p("")
    p("-- 3. THRESHOLD SWEEP (FRAME level, see sweep() for why) ------------")
    n_pos = sum(1 for o in obs if o.positive is True)
    n_neg = sum(1 for o in obs if o.positive is False)
    p(f"   {n_pos} positive frames, {n_neg} negative frames.")
    if rows and (n_pos or n_neg):
        p("")
        p("     conf     TP   FN   FP   TN   precision  recall     F1")
        for r in rows:
            mark = ""
            if abs(r.thr - BD.DEFAULT_CONF) < 1e-9:
                mark += "  <- box_detector.DEFAULT_CONF (an ultralytics default)"
            if abs(r.thr - thr_used) < 1e-9 and thr_used != BD.DEFAULT_CONF:
                mark += "  <- recommended"
            p(f"     {r.thr:4.2f} {r.tp:5d}{r.fn:5d}{r.fp:5d}{r.tn:5d}"
              f"     {_pct(r.precision)}   {_pct(r.recall)}  {_pct(r.f1)}{mark}")
    else:
        p("   nothing labelled, so there is no precision or recall to sweep.")
    p("")
    p("   box_detector.DEFAULT_CONF is "
      f"{BD.DEFAULT_CONF} and THIS TOOL DOES NOT CHANGE IT.")

    p("")
    p("-- 4. VERDICTS ------------------------------------------------------")
    for v in verdicts:
        p(v.line())
    p("")


# ==========================================================================
# the collection protocol
# ==========================================================================

def protocol_lines(box_size_m: float = 0.30, frames_per: int = GOOD_BIN_N,
                   record_hz: float = 5.0) -> List[str]:
    """The recording to go and take, with every distance DERIVED.

    Short on purpose. CLAUDE.md's whole argument for the expert gate is that a
    cheap check that gets run beats an exhaustive one that does not, and a
    protocol nobody runs is worth nothing. Six distances, one box, about ten
    minutes.
    """
    # The far probe. YOLO's finest stride is 8 px, so an object needs several
    # of those cells in the NETWORK's input to be found at all. Take 3 cells,
    # 24 px, as the floor. The frame is letterboxed from the camera's width to
    # TRAIN_IMGSZ, so a network pixel is (train / width) camera pixels:
    #     px_camera = f_x * size / range,  px_net = px_camera * train / width
    # and setting px_net = 24 gives the range where the box becomes 3 cells.
    f_x = BI.CodeSpec().f_x_px
    cam_w = 1280.0                      # D455 RGB, the width the intrinsics report
    lb = BD.TRAIN_IMGSZ / cam_w
    far_px = f_x * box_size_m * lb / 24.0
    # CAPPED at MAX_RANGE_M, and the cap is not cosmetic: past 6 m
    # `box_goal.summarise_depth` refuses the detection outright, so a box
    # found there can never become a goal however well the detector sees it.
    # For a 0.30 m box the pixel limit binds (4.80 m); for a 0.60 m one the
    # range window does (9.60 m -> 6.00 m).
    far_m = min(far_px, MAX_RANGE_M)
    far_why = ("where a box that size stops being enough pixels"
               if far_px <= MAX_RANGE_M else
               f"CAPPED at colour_fusion.MAX_RANGE_M; the pixel limit for a "
               f"{box_size_m:.2f} m box is {far_px:.2f} m, but past "
               f"{MAX_RANGE_M:.1f} m box_goal refuses the depth and a "
               f"detection cannot become a goal")
    secs = frames_per / record_hz

    L = [
        "",
        "=" * 78,
        "BOX RANGE STUDY - THE RECORDING TO GO AND TAKE",
        "=" * 78,
        "",
        "  Six distances, one box, about ten minutes. Every distance below is",
        "  DERIVED from something the mission needs, not from a round-number",
        "  sweep, and the derivation is on the line beside it.",
        "",
        f"  {frames_per} frames per clip, which at {record_hz:.0f} Hz is "
        f"{secs:.0f} seconds of holding still.",
        f"  {frames_per} of {frames_per} bounds the failure rate at "
        f"{upper_bound_zero(frames_per):.0%}, where {MIN_BIN_N} frames only",
        f"  bounds it at {upper_bound_zero(MIN_BIN_N):.0%}. That is where the "
        f"bar of {frames_per} comes from.",
        "",
        "  THE DISTANCES  (tape, from the CAMERA LENS to the NEAREST FACE)",
        "",
    ]
    dists = [
        (0.40, "INSIDE the D455's spec minimum. Answers the question directly: "
               "does depth die before the detector does, or after?"),
        (MIN_RANGE_M, "colour_fusion.MIN_RANGE_M, the D455 SPEC minimum depth. "
                      "SPEC, never measured on this camera (CLAUDE.md 27.9 "
                      "item 3). Both sides of it, per CLAUDE.md 16.12."),
        (STANDOFF_NEAR_M, "THE STANDOFF. box_inspect: stop_distance 0.30 + "
                          "arrival_radius 0.25 + margin 0.10. The tank stops "
                          "here. If this one fails the mission does not work."),
        (1.00, "mid-approach. The re-fix regime: REALSENSE_PLAN 2.4 re-issues "
               "the goal every 1 to 2 s on the way in, and this is where."),
        (DECODE_MAX_M, "box_inspect.CodeSpec().decode_max_m for a 10 cm code, "
                       "f_x * size / (modules * px_per_module). The furthest a "
                       "fix still has to be good enough to act on."),
        (far_m, f"ACQUISITION, {far_why}. A {box_size_m:.2f} m box becomes 3 "
                f"cells of YOLO's finest stride 8 in the letterboxed "
                f"{BD.TRAIN_IMGSZ} px input at f_x * size * "
                f"({BD.TRAIN_IMGSZ}/{cam_w:.0f}) / 24 = {far_px:.2f} m."),
    ]
    for d, why in sorted(dists):
        L.append(f"    {d:5.2f} m   {why}")
    L += [
        "",
        "  AT EACH DISTANCE, three short clips, so the bin holds three views:",
        "",
        "    1  FACE ON        one face square to the camera",
        "    2  45 DEGREES     two faces visible. This is the common case in a",
        "                      room and it is the case box_inspect's yaw fit",
        "                      was 31 to 90 degrees wrong on before 17.1.",
        "    3  OFF CENTRE     the box in a corner of the frame, not the middle.",
        "                      A detector trained on centred crops fails here",
        "                      and nothing else in this protocol would show it.",
        "",
        "  HOLD CONSTANT, or the curve measures the wrong variable:",
        "",
        "    - the same physical box, the same face up, the same code on it",
        "    - the lighting, and the camera's LATCHED exposure and white",
        "      balance (measure_camera_capture.py owns those; an auto-exposure",
        "      that re-converges between clips changes the image, not the range)",
        "    - the camera height and the gimbal tilt",
        "    - the camera itself: one session, do not stop and restart",
        "",
        "  VARY, because these are what the mission will actually meet:",
        "",
        "    - the three orientations above",
        "    - background: at least one distance shot against a cluttered wall",
        "      and one against a plain one",
        "",
        f"  NEGATIVES, and they are not optional: at least {frames_per} "
        f"frames of the",
        "  SAME room with NO box in shot, panning slowly. Without them",
        "  there is no precision, only a recall curve, and this tool will say",
        "  NO VERDICT for the threshold recommendation and mean it.",
        "",
        "  WRITE DOWN, on paper, and put it in the session directory:",
        "",
        "    - the tape distance for every clip, and WHICH POINT it was taken",
        "      from (lens to nearest face is what this tool assumes)",
        "    - the box's outside dimensions, and the code's printed size",
        "    - the floor surface and whether anything is glossy in shot",
        "    - the time, so the lighting can be reconstructed",
        "",
        "  HOW TO RECORD IT",
        "",
        "    Easiest, and it needs no tank:",
        "      point the camera, save pictures, and name them for the tape:",
        "         box_0.65m_001.jpg      or   0.65m/001.jpg",
        "         nobox_001.jpg          for the negatives",
        "      then:  --images <dir>",
        "      NOTE this loses DEPTH, so the near limit for depth cannot be",
        "      measured from it and this tool will say so rather than guess.",
        "",
        "    Complete, and it is the one worth doing:",
        "      run the node with --camera-record <dir>, drive nothing, and",
        "      write the tape distances into a truth file beside it:",
        '         { "000000.jpg": 0.65, "000031.jpg": 1.00,',
        '           "000090.jpg": null }        <- null means NO BOX',
        "      then:  --session <dir> --truth <dir>/truth.json",
        "",
        "=" * 78,
        "",
    ]
    return L


# ==========================================================================
# main
# ==========================================================================

def study(refs: Sequence[FrameRef], det: BD.Detector, *,
          truth: Optional[Dict[str, Optional[float]]] = None,
          bin_m: float = DEFAULT_BIN_M,
          min_precision: float = DEFAULT_MIN_PRECISION,
          centre_frac: float = CENTRE_FRAC,
          progress=None) -> Dict[str, Any]:
    """Run the whole study. Returns everything, prints nothing.

    Separated from `main` so the tests can drive it with a `FakeDetector` and
    a synthetic session and never touch a weights file or a camera.
    """
    truth = dict(truth or {})
    obs: List[Obs] = []
    for i, ref in enumerate(refs):
        try:
            obs.append(measure_frame(ref, det, truth=truth,
                                     centre_frac=centre_frac))
        except Exception as e:
            o = Obs(key=ref.key)
            o.problem = f"{type(e).__name__}: {e}"
            obs.append(o)
        if progress is not None and (i + 1) % 25 == 0:
            progress(i + 1, len(refs))

    rows = sweep(obs)
    rec_row, v_thr = recommend(rows, min_precision)
    thr_used = rec_row.thr if rec_row is not None else float(BD.DEFAULT_CONF)

    bins = make_bins(obs, bin_m)
    near_d, v_near_d = near_limit(bins, thr_used, "detector")
    near_z, v_near_z = near_limit(bins, thr_used, "depth")
    far_v, v_far = far_limit(bins, thr_used)
    so_info, v_so = standoff_check(obs, thr_used)
    fp_info, v_fp = false_positives(obs, thr_used)
    ag_info, v_ag = distance_agreement(obs)

    # THE STANDOFF FIRST. It is the one that decides whether the mission is
    # buildable as specified, and a report that buries it under a threshold
    # table is a report that gets skimmed.
    verdicts = [v_so, v_near_d, v_near_z, v_far, v_thr, v_fp, v_ag]

    # Does the data agree with the SPEC near limit? Reported, never applied.
    v_spec = _spec_check(obs)
    verdicts.append(v_spec)

    landmarks = [
        ("D455 spec minimum depth", MIN_RANGE_M,
         "colour_fusion.MIN_RANGE_M. A SPEC sheet, and its own comment says "
         "measure_near_field.py is what replaces it with a measurement."),
        ("THE STANDOFF (sensor)", STANDOFF_NEAR_M,
         "box_inspect: stop_distance 0.30 + arrival_radius 0.25 + margin 0.10. "
         "The rotation centre lands a further "
         f"{BI.SENSOR_FORWARD_OFFSET_M:.4f} m back, so the sensor-to-face "
         f"distance is {STANDOFF_NEAR_M:.2f} to {STANDOFF_FAR_M:.4f} m."),
        ("10 cm code decode limit", DECODE_MAX_M,
         "box_inspect.CodeSpec().decode_max_m = f_x * size / (modules * "
         "px_per_module), REALSENSE_PLAN 10.3."),
    ]

    return {
        "obs": obs, "bins": bins, "rows": rows, "thr_used": thr_used,
        "verdicts": verdicts, "landmarks": landmarks,
        "near_detector_m": near_d, "near_depth_m": near_z, "far_m": far_v,
        "standoff": so_info, "false_positives": fp_info, "agreement": ag_info,
        "detector": det.describe(),
    }


def _spec_check(obs: Sequence[Obs]) -> Verdict:
    """Does this recording agree with colour_fusion.MIN_RANGE_M 0.52?

    The check is not "did we get depth at 0.52" - `summarise_depth` REFUSES
    anything under MIN_RANGE_M by construction, so asking it that would be
    asking the constant about itself. What the data can say is whether the
    raw depth window CARRIED valid pixels at ranges the constant rejects, and
    that is what `n_depth_valid` counts.
    """
    below = [o for o in obs if o.truth_m is not None
             and o.truth_m < MIN_RANGE_M]
    if len(below) < MIN_BIN_N:
        return Verdict(
            NONE, f"the SPEC near limit {MIN_RANGE_M} m",
            f"{len(below)} frames were taped closer than {MIN_RANGE_M} m, "
            f"under {MIN_BIN_N}. The protocol's 0.40 m clip is exactly this "
            f"row and it has not been recorded. Note the constant cannot be "
            f"confirmed by frames at or beyond it: summarise_depth refuses "
            f"anything under it BY CONSTRUCTION, so only closer frames carry "
            f"information about it")
    live = sum(1 for o in below if o.n_depth_valid >= BG.MIN_MEDIAN_PX)
    if live == 0:
        return Verdict(
            PASS, f"the SPEC near limit {MIN_RANGE_M} m",
            f"0 of {len(below)} frames closer than {MIN_RANGE_M} m carried "
            f"{BG.MIN_MEDIAN_PX} valid depth pixels in the centre window, so "
            f"the spec figure is not optimistic on this camera", value=0)
    return Verdict(
        FAIL, f"the SPEC near limit {MIN_RANGE_M} m",
        f"{live} of {len(below)} frames closer than {MIN_RANGE_M} m DID carry "
        f"valid depth. The spec figure is pessimistic here and "
        f"colour_fusion.MIN_RANGE_M is throwing usable range away. This tool "
        f"does not change it - run measure_near_field.py and move it there, "
        f"where box_goal and box_inspect both follow", value=live)


def to_json(res: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tool": "box_range_study",
        "input": src,
        "detector": res["detector"],
        "constants": {
            "MIN_RANGE_M": MIN_RANGE_M, "MAX_RANGE_M": MAX_RANGE_M,
            "STANDOFF_NEAR_M": STANDOFF_NEAR_M,
            "STANDOFF_FAR_M": round(STANDOFF_FAR_M, 4),
            "DECODE_MAX_M": round(DECODE_MAX_M, 4),
            "MIN_USEFUL_RATE": round(MIN_USEFUL_RATE, 4),
            "MIN_BIN_N": MIN_BIN_N, "GOOD_BIN_N": GOOD_BIN_N,
            "CENTRE_FRAC": CENTRE_FRAC,
            "DEFAULT_CONF_unchanged": BD.DEFAULT_CONF,
        },
        "threshold_used": res["thr_used"],
        "curve": [{"lo": round(b.lo, 3), "hi": round(b.hi, 3), "n": b.n,
                   "detect": _r(b.rate(res["thr_used"]), 4),
                   "depth": _r(b.depth_rate(), 4),
                   "both": _r(b.joint_rate(res["thr_used"]), 4),
                   "border": _r(b.border_rate(), 4),
                   "conf_p10_p50_p90": [round(x, 4) for x in b.conf_stats()]}
                  for b in res["bins"]],
        "sweep": [r.as_dict() for r in res["rows"]],
        "standoff": res["standoff"],
        "false_positives": res["false_positives"],
        "agreement": res["agreement"],
        "near_detector_m": res["near_detector_m"],
        "near_depth_m": res["near_depth_m"],
        "far_m": res["far_m"],
        "verdicts": [v.as_dict() for v in res["verdicts"]],
        "frames": [o.as_dict() for o in res["obs"]],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="detection range, the two near limits, and a threshold, "
                    "measured offline on a recording")
    ap.add_argument("--protocol", action="store_true",
                    help="print the recording to go and take, and exit")
    ap.add_argument("--session", default="",
                    help="a camera_session directory (colour AND depth)")
    ap.add_argument("--images", default="",
                    help="a plain directory of pictures, distances in the "
                         "filenames. No depth, so the depth limits come back "
                         "NO VERDICT")
    ap.add_argument("--truth", default="",
                    help="JSON or CSV of basename to metres; null/none marks "
                         "a frame with NO box")
    ap.add_argument("--detector", default="",
                    help="path to the .onnx weights")
    ap.add_argument("--backend", default="onnx", choices=list(BD.BACKENDS),
                    help="NAMED, never sniffed from the extension "
                         "(box_detector, CLAUDE.md 19.4 defect 3)")
    ap.add_argument("--bin-m", type=float, default=DEFAULT_BIN_M,
                    help=f"curve bin width (default {DEFAULT_BIN_M})")
    ap.add_argument("--centre-frac", type=float, default=CENTRE_FRAC,
                    help="the detector-independent centre depth probe, as a "
                         "fraction of the frame each way")
    ap.add_argument("--min-precision", type=float,
                    default=DEFAULT_MIN_PRECISION,
                    help="the bar the recommended threshold must clear")
    ap.add_argument("--box-size", type=float, default=0.30,
                    help="the box's width in metres, for the protocol's "
                         "acquisition-range derivation only")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many frames (0 = all)")
    ap.add_argument("--json", default="",
                    help="write the numbers here as well as printing them")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.protocol:
        print("\n".join(protocol_lines(box_size_m=args.box_size)))
        return 0

    if bool(args.session) == bool(args.images):
        print("give exactly one of --session (a camera_session directory) or "
              "--images (a folder of pictures). --protocol prints how to make "
              "either one.", file=sys.stderr)
        return 2

    if args.backend != "fake" and not args.detector:
        print(f"--detector is required for backend {args.backend!r}. The "
              f"weights are not in this repository; "
              f"Box_Detector_Train.ipynb cell 26 writes them.",
              file=sys.stderr)
        return 2

    # AT STARTUP, never per frame. box_detector raises DetectorError naming
    # the missing package and its pip line, and CLAUDE.md 27.6c is the record
    # of a whole transport shipping untested because a lazy import kept the
    # module loadable on a machine that could not exercise it.
    try:
        det = BD.make_detector(args.detector, backend=args.backend,
                               **({"conf": SWEEP_MIN}
                                  if args.backend != "fake" else {}))
    except BD.DetectorError as e:
        print(f"\ndetector: {e}\n", file=sys.stderr)
        return 2

    try:
        if args.session:
            refs, meta = load_session(args.session)
            src = {"mode": "camera_session", "root": os.path.abspath(args.session),
                   "meta": {k: meta.get(k) for k in
                            ("session_version", "started_at", "colour_format",
                             "depth_format")}}
        else:
            refs, meta = load_images(args.images)
            src = {"mode": "image directory",
                   "root": os.path.abspath(args.images),
                   "meta": meta}
    except Exception as e:
        print(f"\ninput: {type(e).__name__}: {e}\n", file=sys.stderr)
        return 2

    if args.limit > 0:
        refs = refs[:args.limit]
    if not refs:
        print(f"\nno frames found under {src['root']}\n", file=sys.stderr)
        return 2

    truth = load_truth(args.truth) if args.truth else {}
    src["n_frames"] = len(refs)
    src["truth_entries"] = len(truth)

    def prog(i, n):
        print(f"    ... {i}/{n} frames", file=sys.stderr)

    res = study(refs, det, truth=truth, bin_m=args.bin_m,
                min_precision=args.min_precision,
                centre_frac=args.centre_frac, progress=prog)
    render(res["obs"], res["bins"], res["rows"], res["thr_used"],
           res["verdicts"], {"input": src, "detector": res["detector"],
                             "landmarks": res["landmarks"]})

    if args.json:
        with open(args.json, "w") as f:
            json.dump(to_json(res, src), f, indent=2)
        print(f"  numbers written to {args.json}\n")

    # A FAIL is an exit code, a NO VERDICT is not. NO VERDICT means the
    # recording cannot answer, which is a request for more data and not a
    # broken system, and turning it into a non-zero exit would make every
    # first run of this tool look like a failure.
    return 1 if any(v.state == FAIL for v in res["verdicts"]) else 0


__all__ = [
    "Bin", "FrameRef", "NameLabel", "Obs", "SweepRow", "Verdict",
    "PASS", "FAIL", "NONE",
    "CENTRE_FRAC", "DECODE_MAX_M", "DEFAULT_BIN_M", "DEFAULT_MIN_PRECISION",
    "GOOD_BIN_N", "MAX_RANGE_M", "MIN_BIN_N", "MIN_RANGE_M",
    "MAX_FP_RATE", "MIN_USEFUL_RATE", "REFIX_CONFIDENCE", "REFIX_FRAMES",
    "STANDOFF_FAR_M", "STANDOFF_NEAR_M", "STANDOFF_TOL_M",
    "SWEEP_MAX", "SWEEP_MIN", "SWEEP_STEP",
    "centre_window", "distance_agreement", "false_positives", "far_limit",
    "bin_index", "load_images", "load_session", "load_truth", "main",
    "make_bins",
    "measure_frame", "near_limit", "parse_name", "protocol_lines",
    "binom_bounds", "recommend", "render", "standoff_check", "study",
    "sweep", "thresholds",
    "to_json", "upper_bound_zero",
]


if __name__ == "__main__":
    sys.exit(main())
