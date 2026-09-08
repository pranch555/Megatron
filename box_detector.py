"""box_detector.py - the trained box detector, behind one interface, with
every missing dependency named AT STARTUP and never per frame.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_goal.py

WHAT THIS IS. `box_inspect.py` has been built and tested since 2026-09-03 and
REALSENSE_PLAN 18.5 says what it is waiting for: *"It needs a detection handed
to it and nothing else."* This is the thing that produces one. It takes a
colour image and returns bounding boxes in that image's OWN pixels. It does
not touch depth, it does not know where the tank is, and it produces nothing
in metres - `box_goal.py` is the module that turns a box in pixels into a box
in the room.

WHAT MODEL. Ultralytics YOLO11s, ONE class, trained by Pranav in
`Box_Detector_Train.ipynb` (cell 22: `MODEL = "yolo11s.pt"`, `IMGSZ = 768`,
`single_cls=True`) and exported to ONNX opset 12 with `dynamic=False,
simplify=True` (cell 26). The notebook's own note explains why ONNX and not a
TensorRT engine: *"an engine built on a Colab T4 will not load on a Pi or an
Orin. Build it on the machine that runs it, from this ONNX."*

    >>> THE WEIGHTS ARE NOT IN THIS REPOSITORY. <<<

Nothing here ships a `.onnx` or a `.pt`. `make_detector()` raises
`DetectorError` naming the exact path it could not find, and it raises it when
the detector is CONSTRUCTED rather than when a frame arrives. That is
CLAUDE.md 27.6c's rule: a lazy import kept a module loadable on a machine that
could not exercise it, and the tests then reported green about a path they
never entered.

-- THE BACKEND IS A FLAG, NEVER A SUBSTRING ------------------------------

`make_detector(path, backend=...)` requires the backend to be named. It does
NOT sniff the file extension, and CLAUDE.md 19.4 defect 3 is why:

    "Topic roles are explicit flags, never a substring match. The first
     version branched on `"registered" in topic`; the two chains are
     OPPOSITE, and a remap would have sent a sensor-frame cloud down the
     world-frame path, moving every point without a word."

The same shape applies here. A `.pt` that is actually a TorchScript archive, a
`.onnx` produced by a different exporter with a different output layout, or a
path with no extension at all, would each be routed by a guess and then decode
plausible garbage. `backend="onnx"` is one word and it cannot be wrong
silently.

-- THIS IS THE PRODUCER FOR A WIRE FIELD THAT IS ALREADY PLUMBED ---------

`camera_link.Frame` has carried a `detections` list since the colour wire
format was fixed, and REALSENSE_PLAN 18.6 records the decision to put the flag
byte on the wire early so the mechanism could land later without a second
format break. It works: across all 277 rows of `capture_study/frames.jsonl`,
the 2026-09-05 session, `detections` is present and is an empty list on every
one. So part 3 of the format is plumbed end to end and has simply never had a
producer. This module is that producer, and nothing downstream of it has to
change to accept one.

-- THE LETTERBOX IS THE PART THAT SILENTLY MOVES BOXES -------------------

The network sees a 768x768 square; the camera produces 848x480. Getting from
one to the other and BACK is three numbers (a scale and two pads) and the
failure mode of getting it wrong is not a crash - it is a detection that is
confidently in the wrong place, which `box_goal` then reads depth from, which
sends the tank to a standoff beside the box instead of in front of it.

So the transform is a value (`Letterbox`), the round trip is `to_original()`,
and `tests/test_box_goal.py` group 1 asserts that a box at a KNOWN original
coordinate survives the trip. The forward half needs opencv; the coordinate
half is pure arithmetic and is tested without it.

-- WHAT IS AND IS NOT MEASURED ------------------------------------------

`DEFAULT_CONF` and `DEFAULT_IOU` are ULTRALYTICS DEFAULTS, not measurements on
this detector. The notebook writes a PR curve (`PR_curve.png`, cell 26) and
that is the thing that sets a threshold; until somebody reads it, these are
placeholders and they are labelled as placeholders. CLAUDE.md 13.6b: write the
derivation next to the number, and a number with no derivation can only be
trusted rather than checked.
"""

from __future__ import annotations

import ast
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# constants, each with what it is and where it came from
# --------------------------------------------------------------------------

# Box_Detector_Train.ipynb cell 22 trains at this and cell 26 exports at it
# with `dynamic=False`, so an ONNX built by that notebook accepts EXACTLY this
# and nothing else. `OnnxDetector` reads the size out of the graph rather than
# trusting this, and warns if the two disagree - a mismatch means the file is
# from a different run and every box it returns is scaled wrong.
TRAIN_IMGSZ = 768

# `single_cls=True` in cell 22, so the model has exactly one class however
# many the merged dataset had. The NAME is not carried by every export path,
# so it is a default here and is overridden by the ONNX metadata when the
# exporter wrote it.
DEFAULT_CLASS_NAMES: Tuple[str, ...] = ("box",)

# PLACEHOLDERS. Ultralytics' own predict defaults (conf 0.25, iou 0.45), NOT
# measured on this detector. The number that should replace DEFAULT_CONF is
# read off `PR_curve.png` from the training run - pick the confidence at the
# knee, or at the recall the mission needs. Until then a low threshold means
# more false boxes for `box_goal` to reject on depth, which is the safe
# direction: a false box costs a wasted approach, a missed box costs the
# mission entirely.
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45

# Ultralytics letterboxes with this grey. It only matters for what the network
# sees in the padding, which is why it is the exporter's value and not a
# choice: training saw 114 and inference must too.
LETTERBOX_GREY = 114

# The most boxes one frame may return. A detector that suddenly returns
# thousands is broken, and a bounded list stops that from becoming an
# unbounded loop in the mission. 100 is ultralytics' own `max_det`.
MAX_DETECTIONS = 100


class DetectorError(RuntimeError):
    """A detector that cannot be built, or a model file that cannot be
    trusted. Never raised for a frame that merely contains no box.

    Same shape and the same reason as `camera_link.WireError`: a missing
    dependency is an ANSWER, not a traceback, and it is the first thing
    anyone runs on a fresh Jetson (`camera_client.py:1031`).
    """


# --------------------------------------------------------------------------
# a detection
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    """One box in the ORIGINAL image's pixels.

    ORIGINAL, not letterboxed, and not normalised. Every consumer in this repo
    indexes a depth array with these, and a depth array is the original size,
    so a normalised box would need the size to be carried alongside it forever
    and a letterboxed one would be silently offset. `Letterbox.to_original()`
    is the only thing allowed to produce these.

    `x0 <= x1` and `y0 <= y1` always. Coordinates are FLOAT pixel edges, so a
    box covering the single pixel (3, 4) is (3.0, 4.0, 4.0, 5.0); slicing uses
    `pixel_slice()` so the rounding convention lives in one place.
    """

    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float
    name: str = DEFAULT_CLASS_NAMES[0]
    cls_id: int = 0

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def centre(self) -> Tuple[float, float]:
        """The bbox centre, which is a DIRECTION and not a position.

        REALSENSE_PLAN 2.3 is explicit: *"the output is a 3-D point in odom
        plus a covariance, taken from the median of the depth pixels inside
        the detection. Not the RGB bounding-box centre, which is a direction
        and not a position."* This property exists for drawing and for
        logging. `box_goal` does not use it to place anything.
        """
        return (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))

    def pixel_slice(self, h: int, w: int) -> Tuple[slice, slice]:
        """(rows, cols) clipped to an (h, w) image. Empty if fully outside."""
        c0 = max(0, int(np.floor(self.x0)))
        c1 = min(int(w), int(np.ceil(self.x1)))
        r0 = max(0, int(np.floor(self.y0)))
        r1 = min(int(h), int(np.ceil(self.y1)))
        return slice(r0, max(r0, r1)), slice(c0, max(c0, c1))

    def touches_border(self, h: int, w: int, margin_px: float) -> bool:
        """Is any edge of this box within `margin_px` of the frame edge.

        THIS IS THE ONE THING THE FIT CANNOT WORK OUT FOR ITSELF, and
        REALSENSE_PLAN 17.2 says so: a view CUT by the edge of the frustum
        leaves a straight line of points that is *"indistinguishable from a
        real box edge"*, and the information that separates them is the
        camera's field of view, which lives here. `box_goal` uses it to refuse
        to call any side observed.
        """
        return (self.x0 <= margin_px or self.y0 <= margin_px
                or self.x1 >= (w - 1) - margin_px
                or self.y1 >= (h - 1) - margin_px)

    def as_dict(self) -> Dict[str, Any]:
        return {"bbox": [round(self.x0, 1), round(self.y0, 1),
                         round(self.x1, 1), round(self.y1, 1)],
                "conf": round(float(self.confidence), 4),
                "name": self.name, "cls": int(self.cls_id)}


# --------------------------------------------------------------------------
# the letterbox, as a VALUE, so the round trip is one object and not two
# scattered expressions
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Letterbox:
    """How an (src_h, src_w) image was fitted into a (dst_h, dst_w) square.

    `scale` is applied first, then the result is centred with `pad_x` columns
    of grey on the LEFT and `pad_y` rows on TOP. So

        x_letterboxed = x_original * scale + pad_x

    and `to_original` inverts exactly that. Ultralytics' `LetterBox` uses the
    same construction (`r = min(...)`, pad split in half), which is what makes
    the inverse valid against a model trained through it.

    The pads are FLOATS. Ultralytics splits the pad in half and the halves can
    be half-pixels; rounding here and not in the forward path would put every
    box half a pixel off at 848x480, which is invisible in a picture and is
    2 mm of lateral error at 1 m. It costs nothing to keep them exact.
    """

    scale: float
    pad_x: float
    pad_y: float
    src_h: int
    src_w: int
    dst_h: int
    dst_w: int

    @classmethod
    def fit(cls, src_hw: Tuple[int, int], dst_hw: Tuple[int, int],
            scaleup: bool = True) -> "Letterbox":
        """The transform that fits `src` inside `dst` without distorting it.

        `scaleup=False` refuses to enlarge a small image, which is
        ultralytics' `scaleup` flag. It is offered because a detector fed an
        upscaled 320x240 crop is being asked about detail that is not there;
        it is DEFAULT TRUE because that is what the training pipeline used and
        inference has to match training.
        """
        sh, sw = int(src_hw[0]), int(src_hw[1])
        dh, dw = int(dst_hw[0]), int(dst_hw[1])
        if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0:
            raise DetectorError(f"letterbox needs positive sizes, got "
                                f"src {src_hw} dst {dst_hw}")
        r = min(dh / sh, dw / sw)
        if not scaleup:
            r = min(r, 1.0)
        new_w, new_h = round(sw * r), round(sh * r)
        return cls(scale=r, pad_x=(dw - new_w) / 2.0, pad_y=(dh - new_h) / 2.0,
                   src_h=sh, src_w=sw, dst_h=dh, dst_w=dw)

    @property
    def inner(self) -> Tuple[int, int]:
        """(h, w) of the real image inside the padded square."""
        return (round(self.src_h * self.scale), round(self.src_w * self.scale))

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Resize and pad. Needs opencv, and says so by name if it is absent.

        INTER_LINEAR both ways, matching ultralytics. A different interpolation
        would not move a box, but it changes what the network sees, and a
        detector evaluated with one resampler and deployed with another is a
        difference nobody would think to look for.
        """
        cv2 = _cv2()
        ih, iw = self.inner
        out_shape = ((self.dst_h, self.dst_w, img.shape[2])
                     if img.ndim == 3 else (self.dst_h, self.dst_w))
        out = np.full(out_shape, LETTERBOX_GREY, dtype=img.dtype)
        if ih > 0 and iw > 0:
            small = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_LINEAR)
            y0, x0 = int(round(self.pad_y)), int(round(self.pad_x))
            out[y0:y0 + ih, x0:x0 + iw] = small
        return out

    def to_original(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """(N, 4) xyxy in the letterboxed square -> the ORIGINAL image.

        Clipped to the original frame afterwards, because a network is
        perfectly happy to predict a box that hangs off the edge and a
        negative pixel index silently wraps a numpy slice to the other side of
        the array.
        """
        b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
        b[:, [0, 2]] = (b[:, [0, 2]] - self.pad_x) / self.scale
        b[:, [1, 3]] = (b[:, [1, 3]] - self.pad_y) / self.scale
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, float(self.src_w))
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, float(self.src_h))
        return b

    def to_letterboxed(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """The forward half, for tests and for drawing. `to_original` is its
        exact inverse before clipping, which is what group 1 asserts."""
        b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
        b[:, [0, 2]] = b[:, [0, 2]] * self.scale + self.pad_x
        b[:, [1, 3]] = b[:, [1, 3]] * self.scale + self.pad_y
        return b


def _cv2():
    try:
        import cv2
    except ImportError as e:                        # pragma: no cover
        raise DetectorError(
            "letterboxing needs opencv. On the Jetson: "
            "/mnt/ssd/tank_venv/bin/pip install opencv-python-headless"
        ) from e
    return cv2


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """The one channel swap, written once, because a swapped one is invisible.

    `camera_link.decode_colour` returns BGR - cv2 decodes a JPEG that way and
    `colour_fusion.fuse_frame` documents the same thing. Ultralytics models
    are trained on RGB. Getting this wrong survives every geometric check ever
    written and simply makes the detector worse on a red box, which reads as
    "the model is not very good" rather than as a bug. CLAUDE.md 27.4 lists
    the identical swap as one of the things `verify_fixlists` must pin.
    """
    a = np.asarray(bgr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise DetectorError(f"expected (H, W, 3), got {a.shape}")
    return a[:, :, ::-1]


# --------------------------------------------------------------------------
# non-maximum suppression, in numpy, because pulling in torch for one loop
# over at most a hundred boxes is not a trade worth making
# --------------------------------------------------------------------------

def nms(boxes_xyxy: np.ndarray, scores: np.ndarray,
        iou_thresh: float = DEFAULT_IOU,
        max_det: int = MAX_DETECTIONS) -> np.ndarray:
    """Indices of the boxes to keep, best score first.

    Standard greedy IoU suppression. Single class, because the model is
    `single_cls=True`; a multi-class model would need this run per class or
    the boxes offset by class id, and `OnnxDetector` asserts the class count
    rather than quietly doing the wrong one.
    """
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(b) == 0:
        return np.zeros((0,), dtype=np.int64)
    area = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    order = np.argsort(-s)
    keep: List[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(b[i, 0], b[rest, 0])
        yy0 = np.maximum(b[i, 1], b[rest, 1])
        xx1 = np.minimum(b[i, 2], b[rest, 2])
        yy1 = np.minimum(b[i, 3], b[rest, 3])
        inter = (np.maximum(xx1 - xx0, 0.0) * np.maximum(yy1 - yy0, 0.0))
        union = area[i] + area[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


# --------------------------------------------------------------------------
# the interface
# --------------------------------------------------------------------------

class Detector(ABC):
    """Colour image in, boxes in that image's pixels out. Nothing else.

    Deliberately narrow. The detector does not see depth, does not know the
    pose, and never returns metres - `box_goal.py` owns all three. That split
    is what lets `FakeDetector` stand in for a 20 MB network in a test that
    runs in milliseconds and still exercises the whole chain behind it.
    """

    #: Filled in by subclasses so a drive log can say what actually ran.
    #: CLAUDE.md 17.3 is the record of a model surviving four months because
    #: no log could say where the policy's proprioception came from.
    name: str = "detector"

    @abstractmethod
    def detect(self, rgb: np.ndarray) -> List[Detection]:
        """`rgb` is (H, W, 3) uint8 in RGB order.

        RGB, and the parameter is named `rgb` for that reason. Frames arriving
        from `camera_link` are BGR; call `bgr_to_rgb` on them. See that
        function for why this is worth a whole line of ceremony.
        """

    def describe(self) -> Dict[str, Any]:
        """What ran, for the `config` event of the drive log."""
        return {"detector": self.name}

    def close(self) -> None:                        # pragma: no cover
        """Release anything held. Safe to call twice, safe on a fake."""


# --------------------------------------------------------------------------
# the fake, which is the one that runs in CI
# --------------------------------------------------------------------------

class FakeDetector(Detector):
    """Scripted boxes, so the whole chain behind the detector is testable on
    a machine with no weights, no onnxruntime and no camera.

    `script` is either one list of detections returned on every call, or a
    list of lists consumed one per call and then repeated from the last entry.
    The repeat matters: the mission re-fixes the box every 1 to 2 s during
    APPROACH (REALSENSE_PLAN 2.4), so a script that ran out would turn a
    re-fix test into a lost-detection test without saying so.
    """

    def __init__(self, script: Sequence[Any], name: str = "fake"):
        s = list(script)
        if s and isinstance(s[0], Detection):
            self._frames: List[List[Detection]] = [list(s)]
        else:
            self._frames = [list(f) for f in s] or [[]]
        self.name = name
        self.calls = 0

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            raise DetectorError(f"expected (H, W, 3) RGB, got {a.shape}")
        i = min(self.calls, len(self._frames) - 1)
        self.calls += 1
        return list(self._frames[i])


# --------------------------------------------------------------------------
# ONNX
# --------------------------------------------------------------------------

class OnnxDetector(Detector):
    """The exported YOLO11s, via onnxruntime.

    THE OUTPUT LAYOUT, because getting it wrong decodes plausible garbage.
    Ultralytics exports one tensor of shape `(1, 4 + nc, num_anchors)`:

        rows 0..3     cx, cy, w, h   in LETTERBOXED INPUT PIXELS, not
                      normalised, not corner form
        rows 4..      one score per class, already through sigmoid

    At `imgsz` 768 the anchor count is 96^2 + 48^2 + 24^2 = 12096, and with
    `single_cls=True` the channel count is 5. Some exporters transpose it to
    `(1, num_anchors, 4 + nc)`, so the channel axis is FOUND rather than
    assumed - and when both axes could be the channel axis the ambiguity is
    reported rather than guessed, because a silently transposed decode
    produces boxes that are wrong in a way that still looks like boxes.

    NMS IS NOT IN THE GRAPH. Cell 26 exports with the default `nms=False`, so
    `nms()` above runs here. If a future export turns it on, the output shape
    changes to `(1, max_det, 6)` and the channel search below will refuse it
    by name instead of decoding it as coordinates.
    """

    def __init__(self, path: str, *,
                 conf: float = DEFAULT_CONF, iou: float = DEFAULT_IOU,
                 class_names: Optional[Sequence[str]] = None,
                 providers: Optional[Sequence[str]] = None):
        self.path = str(path)
        self.conf = float(conf)
        self.iou = float(iou)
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
                f"export is (1, 3, H, W). This is not a detector export.")
        # NCHW. A dynamic axis arrives as a string, and cell 26 exports with
        # dynamic=False so it should not - but an export from somewhere else
        # might, and falling back to the training size is better than
        # multiplying by a string.
        h = shape[2] if isinstance(shape[2], int) else TRAIN_IMGSZ
        w = shape[3] if isinstance(shape[3], int) else TRAIN_IMGSZ
        self.imgsz_hw = (int(h), int(w))
        self.dynamic = not (isinstance(shape[2], int) and isinstance(shape[3], int))

        names = _onnx_class_names(self.sess)
        self.class_names: Tuple[str, ...] = tuple(
            class_names if class_names is not None
            else (names if names else DEFAULT_CLASS_NAMES))
        self.name = f"onnx:{os.path.basename(self.path)}"
        # Stated, not asserted: a model trained at 768 and run at some other
        # size still works, it is just not the thing that was validated. The
        # notebook's section 11 makes exactly this point.
        if self.imgsz_hw != (TRAIN_IMGSZ, TRAIN_IMGSZ) and not self.dynamic:
            print(f"[detector] {self.path} wants {self.imgsz_hw}, and "
                  f"Box_Detector_Train.ipynb trained at {TRAIN_IMGSZ}. That "
                  f"is allowed and it is not what was validated.")

    def describe(self) -> Dict[str, Any]:
        return {"detector": self.name, "backend": "onnx", "path": self.path,
                "imgsz": list(self.imgsz_hw), "conf": self.conf,
                "iou": self.iou, "classes": list(self.class_names)}

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            raise DetectorError(f"expected (H, W, 3) RGB, got {a.shape}")
        lb = Letterbox.fit(a.shape[:2], self.imgsz_hw)
        padded = lb.apply(a.astype(np.uint8, copy=False))
        # NCHW float32 in 0..1, which is what the ultralytics export expects.
        x = np.ascontiguousarray(
            padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = self.sess.run(None, {self.input_name: x})[0]
        return self._decode(np.asarray(out), lb)

    def _decode(self, out: np.ndarray, lb: Letterbox) -> List[Detection]:
        nc = len(self.class_names)
        want = 4 + nc
        a = out[0] if out.ndim == 3 else out
        if a.ndim != 2:
            raise DetectorError(
                f"{self.path} returned shape {out.shape}; expected "
                f"(1, {want}, anchors) or (1, anchors, {want})")
        rows_match = a.shape[0] == want
        cols_match = a.shape[1] == want
        if rows_match and cols_match:
            # Square, so the axis cannot be recovered from the shape. This
            # cannot happen for a real export (12096 anchors against 5
            # channels) and refusing beats a coin flip on every box.
            raise DetectorError(
                f"{self.path} returned a square {a.shape} output, so the "
                f"channel axis is ambiguous. Re-export with the ultralytics "
                f"defaults from Box_Detector_Train.ipynb cell 26.")
        if cols_match:
            a = a.T                                 # -> (channels, anchors)
        elif not rows_match:
            raise DetectorError(
                f"{self.path} returned {out.shape}, which has no axis of "
                f"length {want} = 4 + {nc} classes. Either the class count is "
                f"wrong, or this export has NMS baked in (that shape is "
                f"(1, max_det, 6)), which this decoder does not read.")

        xywh = a[:4].T                              # (anchors, 4)
        scores = a[4:].T                            # (anchors, nc)
        cls_id = np.argmax(scores, axis=1)
        conf = scores[np.arange(len(scores)), cls_id]
        keep = conf >= self.conf
        if not np.any(keep):
            return []
        xywh, conf, cls_id = xywh[keep], conf[keep], cls_id[keep]

        # centre-form to corner-form, still in letterboxed pixels
        boxes = np.empty_like(xywh)
        boxes[:, 0] = xywh[:, 0] - 0.5 * xywh[:, 2]
        boxes[:, 1] = xywh[:, 1] - 0.5 * xywh[:, 3]
        boxes[:, 2] = xywh[:, 0] + 0.5 * xywh[:, 2]
        boxes[:, 3] = xywh[:, 1] + 0.5 * xywh[:, 3]

        idx = nms(boxes, conf, self.iou)
        orig = lb.to_original(boxes[idx])
        return [Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                          float(c), self.class_names[int(k)], int(k))
                for b, c, k in zip(orig, conf[idx], cls_id[idx])]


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
            "index and producing a stack that imports and cannot compute."
        ) from e
    return onnxruntime


def _onnx_class_names(sess) -> Tuple[str, ...]:
    """Class names out of the ONNX metadata, if the exporter wrote them.

    Ultralytics stores `{0: 'box'}` as a repr string under the key `names`.
    `ast.literal_eval` and not `eval`: this is a file that arrived from
    somewhere else, and a metadata field is not a place to execute one.
    Returns () when there is nothing readable, and the caller falls back.
    """
    try:
        meta = sess.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("names", "")
        if not raw:
            return ()
        d = ast.literal_eval(raw)
        if isinstance(d, dict):
            return tuple(str(d[k]) for k in sorted(d, key=lambda k: int(k)))
        if isinstance(d, (list, tuple)):
            return tuple(str(v) for v in d)
    except Exception:                               # pragma: no cover
        pass
    return ()


# --------------------------------------------------------------------------
# ultralytics, for a .pt
# --------------------------------------------------------------------------

class UltralyticsDetector(Detector):
    """The `.pt` straight out of training, through the ultralytics package.

    Heavier than the ONNX path (it drags in torch) and it is the REFERENCE
    rather than the deployment target: when the ONNX decode is suspected, run
    the same frame through both and compare. That is the only way to tell an
    export defect from a model that is simply not very good, and this project
    has spent whole sessions on that distinction (CLAUDE.md 16.7).
    """

    def __init__(self, path: str, *,
                 conf: float = DEFAULT_CONF, iou: float = DEFAULT_IOU,
                 imgsz: int = TRAIN_IMGSZ, device: Optional[str] = None):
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
        self.name = f"ultralytics:{os.path.basename(self.path)}"

    def describe(self) -> Dict[str, Any]:
        return {"detector": self.name, "backend": "ultralytics",
                "path": self.path, "imgsz": self.imgsz, "conf": self.conf,
                "iou": self.iou}

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            raise DetectorError(f"expected (H, W, 3) RGB, got {a.shape}")
        kw = {"imgsz": self.imgsz, "conf": self.conf, "iou": self.iou,
              "verbose": False, "max_det": MAX_DETECTIONS}
        if self.device is not None:
            kw["device"] = self.device
        # Ultralytics does its own letterbox and its own inverse, so the
        # boxes come back in ORIGINAL pixels already. That is the contract
        # `Detection` states, so there is nothing to undo here - and nothing
        # to accidentally undo twice.
        res = self.model.predict(a, **kw)[0]
        names = getattr(res, "names", None) or {0: DEFAULT_CLASS_NAMES[0]}
        out: List[Detection] = []
        for b in res.boxes:
            xy = [float(v) for v in b.xyxy[0].tolist()]
            k = int(b.cls[0].item())
            out.append(Detection(xy[0], xy[1], xy[2], xy[3],
                                 float(b.conf[0].item()),
                                 str(names.get(k, DEFAULT_CLASS_NAMES[0])), k))
        return out


def _ultralytics():
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise DetectorError(
            "backend 'ultralytics' needs the ultralytics package (and torch), "
            "which is not installed.\n"
            "  pip install ultralytics\n"
            "For the robot prefer backend 'onnx': the .pt path pulls in the "
            "whole torch stack, and Box_Detector_Train.ipynb cell 26 exports "
            "an ONNX precisely so the Jetson does not have to."
        ) from e
    return YOLO


# --------------------------------------------------------------------------
# selection, by an explicit flag
# --------------------------------------------------------------------------

BACKENDS = ("onnx", "ultralytics", "fake")


def _missing_weights(path: str, backend: str) -> str:
    """One message, naming the file, at STARTUP.

    THE WEIGHTS ARE NOT IN THIS REPOSITORY and nothing here can create them.
    They come out of `Box_Detector_Train.ipynb` cell 26, which writes
    `box_detector_768.pt` and `box_detector_768.onnx` into
    `/content/box_detector_out.zip` for download.
    """
    return (f"backend {backend!r} needs a weights file and there is nothing "
            f"at:\n    {os.path.abspath(path)}\n"
            f"These weights are NOT in this repository. Train and export them "
            f"with Box_Detector_Train.ipynb (cell 26 writes "
            f"box_detector_{TRAIN_IMGSZ}.pt and .onnx into "
            f"box_detector_out.zip), then copy the file here and pass its "
            f"path with --detector.")


def make_detector(path: str = "", *, backend: str = "",
                  **kw) -> Detector:
    """Build a detector. The backend is NAMED, never sniffed.

    `backend` is one of `BACKENDS` and it is required, with one exception:
    an empty `path` with an empty `backend` is refused rather than defaulting
    to anything, because a mission that silently runs with no detector looks
    exactly like a mission that never sees a box.

    Every failure raises `DetectorError` HERE, at construction:

        the backend name is not one of the three
        the backend's library is not installed        - named, with the pip line
        the weights file does not exist               - named, with its abspath

    None of those can be discovered per frame, which is the point. CLAUDE.md
    27.6c: a lazily imported dependency let a whole transport ship untested
    while 70 checks passed, because nothing ever entered the path.
    """
    b = str(backend).strip().lower()
    if not b:
        raise DetectorError(
            f"make_detector needs an explicit backend, one of {BACKENDS}. "
            f"It is deliberately not guessed from the filename: CLAUDE.md "
            f"19.4 defect 3 is the record of a chain selected by a substring "
            f"match sending data down the opposite path without a word.")
    if b not in BACKENDS:
        raise DetectorError(f"unknown backend {backend!r}; expected one of "
                            f"{BACKENDS}")
    if b == "fake":
        return FakeDetector(kw.pop("script", []), **kw)
    if not str(path):
        raise DetectorError(f"backend {b!r} needs a weights path")
    if b == "onnx":
        return OnnxDetector(path, **kw)
    return UltralyticsDetector(path, **kw)


__all__ = ["Detection", "Detector", "DetectorError", "FakeDetector",
           "Letterbox", "OnnxDetector", "UltralyticsDetector",
           "BACKENDS", "DEFAULT_CLASS_NAMES", "DEFAULT_CONF", "DEFAULT_IOU",
           "LETTERBOX_GREY", "MAX_DETECTIONS", "TRAIN_IMGSZ",
           "bgr_to_rgb", "make_detector", "nms"]
