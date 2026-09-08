"""gesture_detector.py - person KEYPOINTS, produced exactly the way boxes are.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gesture_vocab.py

WHAT THIS IS. `box_detector.py` takes a colour image and returns boxes in that
image's own pixels. This takes a colour image and returns PEOPLE, as 17 COCO
keypoints each, in that image's own pixels. It does not touch depth, it does
not know where the tank is, and it produces nothing in metres:
`gesture_vocab.py` turns keypoints into a command and `point_to_go.py` turns
keypoints plus depth into a place in the room.

WHAT MODEL. Ultralytics YOLO11-pose, exported to ONNX the same way
`Box_Detector_Train.ipynb` cell 26 exports the box detector:

    from ultralytics import YOLO
    YOLO("yolo11s-pose.pt").export(format="onnx", imgsz=640, opset=12,
                                   dynamic=False, simplify=True)

    >>> THE WEIGHTS ARE NOT IN THIS REPOSITORY. <<<

Nothing here ships a `.onnx` or a `.pt`, and nothing here can create one.
`make_pose_detector()` raises `DetectorError` naming the exact path it could
not find, at CONSTRUCTION and never per frame. That is CLAUDE.md 27.6c's rule:
a lazy import kept a whole transport loadable on a machine that could not
exercise it, and 70 checks then reported green about a path they never
entered.

WHY NOT MEDIAPIPE. It is a dependency swamp on JetPack, and there is already a
proven ONNX path in this tree: `box_detector.OnnxDetector` runs through
onnxruntime, `Letterbox` and `nms` are already written and already tested, and
the export flow is the one the operator has run before. A second runtime would
be a second thing to install, a second thing to keep off pypi's "helpful"
upgrades (CLAUDE.md 15.10), and a second decode nobody has checked.

-- WHAT IS REUSED RATHER THAN REWRITTEN ---------------------------------

`Letterbox`, `nms`, `bgr_to_rgb`, `DetectorError`, `LETTERBOX_GREY` and
`MAX_DETECTIONS` are IMPORTED from `box_detector`. They are not re-derived
here. The letterbox in particular is the thing that silently moves a
detection, and it already has a round-trip test; a second copy of that
arithmetic is a second copy that can drift.

KEYPOINTS ARE NOT CLIPPED, and boxes are. That is the one place this file
deliberately differs from `Letterbox.to_original`, and the reason is
`point_to_go`: a wrist predicted just outside the frame still carries a
DIRECTION, and clipping it to the frame edge bends the pointing ray toward the
image centre without saying so. So `keypoints_to_original` applies the same
affine and does not clip, and marks the keypoint `in_frame=False` instead.
`tests/test_gesture_vocab.py` group 1 asserts BOTH halves: identical to
`Letterbox.to_original` inside the frame, deliberately different outside it.

-- LEFT MEANS THE PERSON'S LEFT -----------------------------------------

COCO's `left_shoulder` is the shoulder on the PERSON's left, which appears on
the RIGHT of the image when they face the camera. Nothing in this file cares
which is which, because every rule downstream is symmetric or is expressed
against a named side, but a caller drawing an overlay does care and this is
the sentence that says so. CLAUDE.md 19.4 is four frame errors in one tool.
"""

from __future__ import annotations

import ast
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from box_detector import (LETTERBOX_GREY, MAX_DETECTIONS, DetectorError,
                          Letterbox, bgr_to_rgb, nms)

# --------------------------------------------------------------------------
# the skeleton
# --------------------------------------------------------------------------

# COCO-17, in the order every ultralytics pose model emits them. The order is
# part of the model's output contract, so it is written once here and every
# index below is DERIVED from it with `.index()` rather than typed as an
# integer that could quietly stop matching the name beside it.
KEYPOINT_NAMES: Tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle")

N_KEYPOINTS = len(KEYPOINT_NAMES)

KP_NOSE = KEYPOINT_NAMES.index("nose")
KP_L_SHOULDER = KEYPOINT_NAMES.index("left_shoulder")
KP_R_SHOULDER = KEYPOINT_NAMES.index("right_shoulder")
KP_L_ELBOW = KEYPOINT_NAMES.index("left_elbow")
KP_R_ELBOW = KEYPOINT_NAMES.index("right_elbow")
KP_L_WRIST = KEYPOINT_NAMES.index("left_wrist")
KP_R_WRIST = KEYPOINT_NAMES.index("right_wrist")
KP_L_HIP = KEYPOINT_NAMES.index("left_hip")
KP_R_HIP = KEYPOINT_NAMES.index("right_hip")

#: (shoulder, elbow, wrist) for each side, by the person's own left and right.
ARM_KEYPOINTS: Dict[str, Tuple[int, int, int]] = {
    "left": (KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST),
    "right": (KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST),
}
SIDES: Tuple[str, ...] = ("left", "right")


# --------------------------------------------------------------------------
# constants, each with where it came from
# --------------------------------------------------------------------------

# Ultralytics ships yolo11-pose at 640 and that is what the export line in the
# header uses. `OnnxPoseDetector` reads the real size out of the graph rather
# than trusting this, and says so when the two disagree: a mismatch means the
# file came from a different export and every keypoint it returns is scaled
# wrong. Same treatment `box_detector.TRAIN_IMGSZ` gets.
POSE_IMGSZ = 640

# A pose model has exactly one class. This is not a choice, it is what the
# COCO-pose head is; `_decode` refuses an output whose channel count does not
# match `4 + 1 + 3 * 17`, which is the only way a two-class pose export could
# reach here.
POSE_N_CLASSES = 1

# PLACEHOLDERS. Ultralytics' own predict defaults (conf 0.25, iou 0.45), NOT
# measured on this model or in this room. A pose model's box confidence is
# "is this a person", which is an easy question, so 0.25 is generous on
# purpose: a missed person costs the whole gesture surface, and a false person
# costs nothing, because `gesture_vocab` refuses anything whose KEYPOINTS are
# not confident and a hallucinated person has no confident keypoints.
DEFAULT_POSE_CONF = 0.25
DEFAULT_POSE_IOU = 0.45

# Per-keypoint confidence under which a keypoint is not a measurement. This is
# the SIGMOID output of the pose head, and 0.5 is the value ultralytics' own
# plotting code uses to decide whether to draw a joint at all. It is a
# PLACEHOLDER in the sense that nothing here measured it; it is not arbitrary
# in the sense that it is the threshold the upstream project chose for
# "believe this joint". `gesture_vocab` is where it bites, and it names every
# keypoint that failed it rather than reporting one number.
KP_CONF_MIN = 0.5


# --------------------------------------------------------------------------
# a person
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PoseDetection:
    """One person: 17 keypoints in the ORIGINAL image's pixels.

    ORIGINAL, not letterboxed and not normalised, for the identical reason
    `box_detector.Detection` gives: every consumer indexes a depth array with
    these and the depth array is the original size.

    `xy` is (17, 2) float. `conf` is (17,) in 0..1, the pose head's own
    per-keypoint score. `in_frame` is (17,) bool and is FALSE for a keypoint
    the model placed outside the image, which is a real thing it does at the
    edges. The coordinates of an out-of-frame keypoint are kept exactly as
    predicted rather than clipped - see the module header for why that
    matters to `point_to_go`.

    `box` is the person's bounding box in the same pixels, and `score` its
    confidence, both straight out of the detection head. They are here for
    drawing, for tracking one person across frames, and for nothing else: no
    rule in `gesture_vocab` reads them.
    """

    xy: np.ndarray
    conf: np.ndarray
    in_frame: np.ndarray
    box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    score: float = 0.0

    def __post_init__(self) -> None:
        for name, a, want in (("xy", self.xy, (N_KEYPOINTS, 2)),
                              ("conf", self.conf, (N_KEYPOINTS,)),
                              ("in_frame", self.in_frame, (N_KEYPOINTS,))):
            if np.asarray(a).shape != want:
                raise DetectorError(
                    f"PoseDetection.{name} must be {want}, got "
                    f"{np.asarray(a).shape}")

    def point(self, k: int) -> np.ndarray:
        """(x, y) of keypoint `k`, as a length-2 float array."""
        return np.asarray(self.xy, dtype=np.float64)[int(k)]

    def confidence(self, k: int) -> float:
        return float(np.asarray(self.conf, dtype=np.float64)[int(k)])

    def have(self, *keys: int, min_conf: float = KP_CONF_MIN) -> bool:
        """Are ALL of these keypoints confident enough to reason about.

        `>=`, so a keypoint sitting exactly on the threshold is ACCEPTED. The
        boundary has to fall one way and this is the side that does not turn
        a threshold into an off-by-one nobody can see; `missing()` reports the
        same test so a refusal can name the joints.
        """
        return not self.missing(*keys, min_conf=min_conf)

    def missing(self, *keys: int,
                min_conf: float = KP_CONF_MIN) -> Tuple[str, ...]:
        """The NAMES of the keypoints among `keys` that are not confident.

        Names rather than indices, because the reason a rule refused is read
        by a person: 'left_wrist, left_elbow' is actionable and '(9, 7)' is
        a puzzle. CLAUDE.md 17.10b: a bench tool that cannot say WHICH thing
        failed sends the next session to change the wrong constant.
        """
        c = np.asarray(self.conf, dtype=np.float64)
        return tuple(KEYPOINT_NAMES[int(k)] for k in keys
                     if c[int(k)] < float(min_conf))

    def as_dict(self) -> Dict[str, Any]:
        return {"box": [round(float(v), 1) for v in self.box],
                "score": round(float(self.score), 4),
                "kp": {KEYPOINT_NAMES[i]:
                       [round(float(self.xy[i][0]), 1),
                        round(float(self.xy[i][1]), 1),
                        round(float(self.conf[i]), 3)]
                       for i in range(N_KEYPOINTS)}}


def make_pose(xy: Sequence[Sequence[float]],
              conf: Optional[Sequence[float]] = None,
              *, src_hw: Optional[Tuple[int, int]] = None,
              score: float = 1.0) -> PoseDetection:
    """Build a `PoseDetection` from 17 (x, y) pairs. For tests and fakes.

    `conf` defaults to fully confident, because a scripted skeleton is a
    statement about geometry and not about the detector. `src_hw` is the frame
    size used to fill `in_frame`; without it every keypoint is called in
    frame, which is what a synthetic scene wants.
    """
    a = np.asarray(xy, dtype=np.float64).reshape(N_KEYPOINTS, 2)
    c = (np.ones(N_KEYPOINTS, dtype=np.float64) if conf is None
         else np.asarray(conf, dtype=np.float64).reshape(N_KEYPOINTS))
    if src_hw is None:
        inf = np.ones(N_KEYPOINTS, dtype=bool)
    else:
        h, w = int(src_hw[0]), int(src_hw[1])
        inf = ((a[:, 0] >= 0.0) & (a[:, 0] <= w - 1.0)
               & (a[:, 1] >= 0.0) & (a[:, 1] <= h - 1.0))
    x0, y0 = float(a[:, 0].min()), float(a[:, 1].min())
    x1, y1 = float(a[:, 0].max()), float(a[:, 1].max())
    return PoseDetection(xy=a, conf=c, in_frame=inf, box=(x0, y0, x1, y1),
                         score=float(score))


# --------------------------------------------------------------------------
# the letterbox, for POINTS
# --------------------------------------------------------------------------

def keypoints_to_original(lb: Letterbox, kxy: np.ndarray,
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """(N, 2) points in the letterboxed square -> the ORIGINAL image.

    Returns `(xy, in_frame)`. The affine is exactly the one
    `Letterbox.to_original` applies to a box:

        x_original = (x_letterboxed - pad_x) / scale

    and it is written out here rather than routed through `to_original`
    because that function CLIPS to the frame and this one must not. A wrist
    predicted 5 px outside the image still points somewhere; clipped, it
    points at the frame edge, and `point_to_go` would build a ray from it and
    send the tank to a place nobody indicated. So the coordinate is kept and
    the keypoint is flagged instead.

    `tests/test_gesture_vocab.py` group 1 pins both halves: inside the frame
    this agrees with `Letterbox.to_original` to 1e-9, and outside it the two
    deliberately differ.
    """
    p = np.asarray(kxy, dtype=np.float64).reshape(-1, 2).copy()
    p[:, 0] = (p[:, 0] - lb.pad_x) / lb.scale
    p[:, 1] = (p[:, 1] - lb.pad_y) / lb.scale
    inside = ((p[:, 0] >= 0.0) & (p[:, 0] <= lb.src_w - 1.0)
              & (p[:, 1] >= 0.0) & (p[:, 1] <= lb.src_h - 1.0))
    return p, inside


# --------------------------------------------------------------------------
# the interface
# --------------------------------------------------------------------------

class PoseDetector(ABC):
    """Colour image in, people out. Nothing else.

    Deliberately as narrow as `box_detector.Detector`, and for the same
    reason: it is what lets `FakePoseDetector` stand in for a 20 MB network in
    a test that runs in milliseconds and still exercises every rule behind it.
    """

    #: So a drive log can say what actually ran. CLAUDE.md 17.3 is the record
    #: of a model surviving four months because no log could name it.
    name: str = "pose_detector"

    @abstractmethod
    def detect(self, rgb: np.ndarray) -> List[PoseDetection]:
        """`rgb` is (H, W, 3) uint8 in RGB order.

        RGB, and the parameter is named for it. `camera_link.decode_colour`
        returns BGR; call `bgr_to_rgb` on it first. Getting that swap wrong
        survives every geometric check ever written and simply makes the model
        worse, which reads as 'the model is not very good' rather than as a
        bug (`box_detector.bgr_to_rgb` is the whole argument).
        """

    def describe(self) -> Dict[str, Any]:
        return {"pose_detector": self.name}

    def close(self) -> None:                        # pragma: no cover
        """Release anything held. Safe to call twice, safe on a fake."""


class FakePoseDetector(PoseDetector):
    """Scripted skeletons, so the whole vocabulary is testable with no weights.

    `script` is either one list of `PoseDetection` returned on every call, or
    a list of lists consumed one per call and then REPEATED from the last
    entry. The repeat is load bearing: the tracker needs a gesture to be held
    for `GESTURE_DWELL_S`, so a script that ran out would turn a dwell test
    into a lost-person test without saying so. Same shape and the same reason
    as `box_detector.FakeDetector`.
    """

    def __init__(self, script: Sequence[Any], name: str = "fake"):
        s = list(script)
        if s and isinstance(s[0], PoseDetection):
            self._frames: List[List[PoseDetection]] = [list(s)]
        else:
            self._frames = [list(f) for f in s] or [[]]
        self.name = name
        self.calls = 0

    def detect(self, rgb: np.ndarray) -> List[PoseDetection]:
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            raise DetectorError(f"expected (H, W, 3) RGB, got {a.shape}")
        i = min(self.calls, len(self._frames) - 1)
        self.calls += 1
        return list(self._frames[i])


# --------------------------------------------------------------------------
# ONNX
# --------------------------------------------------------------------------

class OnnxPoseDetector(PoseDetector):
    """The exported YOLO11-pose, through onnxruntime.

    THE OUTPUT LAYOUT, because getting it wrong decodes plausible garbage.
    Ultralytics exports one tensor of shape `(1, 4 + nc + 3 * K, anchors)`
    with nc = 1 and K = 17, so 56 channels:

        rows 0..3     cx, cy, w, h    in LETTERBOXED INPUT PIXELS, not
                      normalised and not corner form
        row  4        the person score, already through sigmoid
        rows 5..55    x, y, visibility per keypoint, seventeen triples, the
                      x and y ALSO in letterboxed input pixels

    At imgsz 640 the anchor count is 80^2 + 40^2 + 20^2 = 8400. Some
    exporters transpose to `(1, anchors, 56)`, so the channel axis is FOUND
    rather than assumed, and when both axes could be it the ambiguity is
    REFUSED rather than guessed - a silently transposed decode produces
    skeletons that are wrong in a way that still looks like skeletons. That is
    `box_detector.OnnxDetector._decode`'s rule, applied to a wider tensor.

    NMS IS NOT IN THE GRAPH. The export line in the header uses the default
    `nms=False`, so `box_detector.nms` runs here on the person boxes and the
    keypoints ride along on the surviving indices.
    """

    def __init__(self, path: str, *,
                 conf: float = DEFAULT_POSE_CONF,
                 iou: float = DEFAULT_POSE_IOU,
                 kp_conf_min: float = KP_CONF_MIN,
                 providers: Optional[Sequence[str]] = None):
        self.path = str(path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.kp_conf_min = float(kp_conf_min)
        ort = _onnxruntime()
        if not os.path.exists(self.path):
            raise DetectorError(_missing_weights(self.path, "onnx"))
        try:
            self.sess = ort.InferenceSession(
                self.path,
                providers=list(providers) if providers
                else ort.get_available_providers())
        except Exception as e:                      # pragma: no cover
            raise DetectorError(
                f"onnxruntime could not open {self.path}: {e}") from e

        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape)
        if len(shape) != 4:
            raise DetectorError(
                f"{self.path} takes a {len(shape)}-D input {shape}; a YOLO "
                f"export is (1, 3, H, W). This is not a pose export.")
        h = shape[2] if isinstance(shape[2], int) else POSE_IMGSZ
        w = shape[3] if isinstance(shape[3], int) else POSE_IMGSZ
        self.imgsz_hw = (int(h), int(w))
        self.dynamic = not (isinstance(shape[2], int)
                            and isinstance(shape[3], int))
        self.name = f"onnx-pose:{os.path.basename(self.path)}"
        kp = _onnx_kpt_shape(self.sess)
        if kp is not None and kp[0] != N_KEYPOINTS:
            raise DetectorError(
                f"{self.path} says it has {kp[0]} keypoints; every rule in "
                f"gesture_vocab.py is written against the {N_KEYPOINTS}-point "
                f"COCO skeleton. This is a different model.")
        if self.imgsz_hw != (POSE_IMGSZ, POSE_IMGSZ) and not self.dynamic:
            print(f"[pose] {self.path} wants {self.imgsz_hw}, and the export "
                  f"line in gesture_detector.py's header uses {POSE_IMGSZ}. "
                  f"That is allowed and it is not what was validated.")

    def describe(self) -> Dict[str, Any]:
        return {"pose_detector": self.name, "backend": "onnx",
                "path": self.path, "imgsz": list(self.imgsz_hw),
                "conf": self.conf, "iou": self.iou,
                "kp_conf_min": self.kp_conf_min}

    def detect(self, rgb: np.ndarray) -> List[PoseDetection]:
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            raise DetectorError(f"expected (H, W, 3) RGB, got {a.shape}")
        lb = Letterbox.fit(a.shape[:2], self.imgsz_hw)
        padded = lb.apply(a.astype(np.uint8, copy=False))
        x = np.ascontiguousarray(
            padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = self.sess.run(None, {self.input_name: x})[0]
        return decode_pose_output(np.asarray(out), lb, conf=self.conf,
                                  iou=self.iou, path=self.path)


def decode_pose_output(out: np.ndarray, lb: Letterbox, *,
                       conf: float = DEFAULT_POSE_CONF,
                       iou: float = DEFAULT_POSE_IOU,
                       path: str = "<array>") -> List[PoseDetection]:
    """The raw ultralytics pose tensor -> `PoseDetection`s in original pixels.

    A module-level function and not a method, so the decode can be tested
    against a HAND-BUILT tensor with no onnxruntime, no weights and no
    camera. `tests/test_gesture_vocab.py` group 2 does exactly that, in both
    channel orders.
    """
    want = 4 + POSE_N_CLASSES + 3 * N_KEYPOINTS
    a = out[0] if out.ndim == 3 else out
    if a.ndim != 2:
        raise DetectorError(
            f"{path} returned shape {out.shape}; expected (1, {want}, "
            f"anchors) or (1, anchors, {want})")
    rows_match = a.shape[0] == want
    cols_match = a.shape[1] == want
    if rows_match and cols_match:
        raise DetectorError(
            f"{path} returned a square {a.shape} output, so the channel axis "
            f"is ambiguous. Re-export with the ultralytics defaults.")
    if cols_match:
        a = a.T
    elif not rows_match:
        raise DetectorError(
            f"{path} returned {out.shape}, which has no axis of length "
            f"{want} = 4 box + {POSE_N_CLASSES} class + 3 x {N_KEYPOINTS} "
            f"keypoints. Either this is not a pose export, or it has NMS "
            f"baked in, which this decoder does not read.")

    xywh = a[:4].T
    score = a[4]
    kraw = a[5:].T.reshape(-1, N_KEYPOINTS, 3)
    keep = score >= float(conf)
    if not np.any(keep):
        return []
    xywh, score, kraw = xywh[keep], score[keep], kraw[keep]

    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - 0.5 * xywh[:, 2]
    boxes[:, 1] = xywh[:, 1] - 0.5 * xywh[:, 3]
    boxes[:, 2] = xywh[:, 0] + 0.5 * xywh[:, 2]
    boxes[:, 3] = xywh[:, 1] + 0.5 * xywh[:, 3]

    idx = nms(boxes, score, float(iou), MAX_DETECTIONS)
    orig_boxes = lb.to_original(boxes[idx])
    out_list: List[PoseDetection] = []
    for row, b, s in zip(kraw[idx], orig_boxes, score[idx]):
        xy, inside = keypoints_to_original(lb, row[:, :2])
        out_list.append(PoseDetection(
            xy=xy, conf=np.asarray(row[:, 2], dtype=np.float64),
            in_frame=inside,
            box=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            score=float(s)))
    return out_list


def _onnxruntime():
    try:
        import onnxruntime
    except ImportError as e:
        raise DetectorError(
            "backend 'onnx' needs onnxruntime, which is not installed.\n"
            "  Jetson:  /mnt/ssd/tank_venv/bin/pip install onnxruntime-gpu\n"
            "  dev box: pip install onnxruntime\n"
            "On the Jetson prefer the JetPack wheel from "
            "https://pypi.jetson-ai-lab.io/jp6/cu126 - CLAUDE.md 15.10 is "
            "the record of pip 'upgrading' a working CUDA build off that "
            "index into a stack that imports and cannot compute."
        ) from e
    return onnxruntime


def _onnx_kpt_shape(sess) -> Optional[Tuple[int, int]]:
    """`(n_keypoints, dims)` out of the ONNX metadata, if it is there.

    Ultralytics writes `kpt_shape` as the repr of a list, e.g. `[17, 3]`.
    `ast.literal_eval` and not `eval`, for `box_detector._onnx_class_names`'s
    reason: this is a file that arrived from somewhere else and a metadata
    field is not a place to execute one. Returns None when there is nothing
    readable, and the caller does not then pretend to have checked.
    """
    try:
        meta = sess.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("kpt_shape", "")
        if not raw:
            return None
        v = ast.literal_eval(raw)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (int(v[0]), int(v[1]))
    except Exception:                               # pragma: no cover
        pass
    return None


# --------------------------------------------------------------------------
# ultralytics, for a .pt
# --------------------------------------------------------------------------

class UltralyticsPoseDetector(PoseDetector):
    """The `.pt` through the ultralytics package.

    Heavier than the ONNX path (it drags in torch) and it is the REFERENCE
    rather than the deployment target: when the ONNX decode is suspected, run
    the same frame through both and compare. That is the only way to tell an
    export defect from a model that is simply not very good, and this project
    has spent whole sessions on that distinction (CLAUDE.md 16.7).
    """

    def __init__(self, path: str, *,
                 conf: float = DEFAULT_POSE_CONF,
                 iou: float = DEFAULT_POSE_IOU,
                 imgsz: int = POSE_IMGSZ,
                 device: Optional[str] = None):
        self.path = str(path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        yolo = _ultralytics()
        if not os.path.exists(self.path):
            raise DetectorError(_missing_weights(self.path, "ultralytics"))
        try:
            self.model = yolo(self.path)
        except Exception as e:                      # pragma: no cover
            raise DetectorError(
                f"ultralytics could not load {self.path}: {e}") from e
        self.device = device
        self.name = f"ultralytics-pose:{os.path.basename(self.path)}"

    def describe(self) -> Dict[str, Any]:
        return {"pose_detector": self.name, "backend": "ultralytics",
                "path": self.path, "imgsz": self.imgsz, "conf": self.conf,
                "iou": self.iou}

    def detect(self, rgb: np.ndarray) -> List[PoseDetection]:
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            raise DetectorError(f"expected (H, W, 3) RGB, got {a.shape}")
        kw: Dict[str, Any] = {"imgsz": self.imgsz, "conf": self.conf,
                              "iou": self.iou, "verbose": False,
                              "max_det": MAX_DETECTIONS}
        if self.device is not None:
            kw["device"] = self.device
        # Ultralytics does its own letterbox and its own inverse, so both the
        # boxes and the keypoints come back in ORIGINAL pixels already. There
        # is nothing to undo here, and therefore nothing to undo twice.
        res = self.model.predict(a, **kw)[0]
        h, w = a.shape[0], a.shape[1]
        out: List[PoseDetection] = []
        kps = getattr(res, "keypoints", None)
        if kps is None:                             # pragma: no cover
            raise DetectorError(
                f"{self.path} produced no keypoints. This is a detection "
                f"model, not a pose model.")
        for i, b in enumerate(res.boxes):
            xy = np.asarray(kps.xy[i].tolist(), dtype=np.float64)
            cf = (np.asarray(kps.conf[i].tolist(), dtype=np.float64)
                  if getattr(kps, "conf", None) is not None
                  else np.ones(N_KEYPOINTS, dtype=np.float64))
            inside = ((xy[:, 0] >= 0.0) & (xy[:, 0] <= w - 1.0)
                      & (xy[:, 1] >= 0.0) & (xy[:, 1] <= h - 1.0))
            xyxy = [float(v) for v in b.xyxy[0].tolist()]
            out.append(PoseDetection(
                xy=xy, conf=cf, in_frame=inside,
                box=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                score=float(b.conf[0].item())))
        return out


def _ultralytics():
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise DetectorError(
            "backend 'ultralytics' needs the ultralytics package (and "
            "torch), which is not installed.\n"
            "  pip install ultralytics\n"
            "For the robot prefer backend 'onnx': the .pt path pulls in the "
            "whole torch stack, and the export line in gesture_detector.py's "
            "header exists precisely so the Jetson does not have to."
        ) from e
    return YOLO


# --------------------------------------------------------------------------
# selection, by an explicit flag
# --------------------------------------------------------------------------

BACKENDS = ("onnx", "ultralytics", "fake")


def _missing_weights(path: str, backend: str) -> str:
    """One message, naming the file, at STARTUP.

    THE WEIGHTS ARE NOT IN THIS REPOSITORY and nothing here can create them.
    """
    return (f"backend {backend!r} needs a pose weights file and there is "
            f"nothing at:\n    {os.path.abspath(path)}\n"
            f"These weights are NOT in this repository. Produce them with:\n"
            f"    from ultralytics import YOLO\n"
            f"    YOLO('yolo11s-pose.pt').export(format='onnx', "
            f"imgsz={POSE_IMGSZ}, opset=12, dynamic=False, simplify=True)\n"
            f"then copy the .onnx here and pass its path.")


def make_pose_detector(path: str = "", *, backend: str = "",
                       **kw) -> PoseDetector:
    """Build a pose detector. The backend is NAMED, never sniffed.

    `backend` is one of `BACKENDS` and it is required. It is deliberately not
    guessed from the filename, and CLAUDE.md 19.4 defect 3 is why: a chain
    selected by a substring match sent data down the opposite path without a
    word. A `.pt` that is really a TorchScript archive, or a `.onnx` from a
    different exporter with a different output layout, would each be routed by
    a guess and then decode plausible garbage.

    Every failure raises `DetectorError` HERE, at construction:

        the backend name is not one of the three
        the backend's library is not installed     - named, with the pip line
        the weights file does not exist            - named, with its abspath
        the model has the wrong number of keypoints
    """
    b = str(backend).strip().lower()
    if not b:
        raise DetectorError(
            f"make_pose_detector needs an explicit backend, one of "
            f"{BACKENDS}. It is deliberately not guessed from the filename.")
    if b not in BACKENDS:
        raise DetectorError(f"unknown backend {backend!r}; expected one of "
                            f"{BACKENDS}")
    if b == "fake":
        return FakePoseDetector(kw.pop("script", []), **kw)
    if not str(path):
        raise DetectorError(f"backend {b!r} needs a weights path")
    if b == "onnx":
        return OnnxPoseDetector(path, **kw)
    return UltralyticsPoseDetector(path, **kw)


__all__ = ["ARM_KEYPOINTS", "BACKENDS", "DEFAULT_POSE_CONF",
           "DEFAULT_POSE_IOU", "DetectorError", "FakePoseDetector",
           "KEYPOINT_NAMES", "KP_CONF_MIN", "KP_L_ELBOW", "KP_L_HIP",
           "KP_L_SHOULDER", "KP_L_WRIST", "KP_NOSE", "KP_R_ELBOW", "KP_R_HIP",
           "KP_R_SHOULDER", "KP_R_WRIST", "LETTERBOX_GREY", "Letterbox",
           "MAX_DETECTIONS", "N_KEYPOINTS", "OnnxPoseDetector",
           "POSE_IMGSZ", "POSE_N_CLASSES", "PoseDetection", "PoseDetector",
           "SIDES", "UltralyticsPoseDetector", "bgr_to_rgb",
           "decode_pose_output", "keypoints_to_original", "make_pose",
           "make_pose_detector", "nms"]
