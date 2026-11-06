"""face_id.py - who is this person, and are they allowed to give orders.

    cd ~/Megatron
    python3 tests/test_face_id.py

WHAT THIS IS. The identity half of the vision node. It turns a colour image and
the people `gesture_detector` already found into "this skeleton is Pranav", and
it decides whose hand signal counts:

    ANYONE CAN STOP THE AMR. ONLY AN ENROLLED PERSON CAN SEND IT ANYWHERE.

Nothing here is trained on anybody. Enrolling a person stores a few short lists
of numbers from a network that already exists, and recognising them compares
new numbers with those.

WHY THESE MODELS. YuNet (0.23 MB) finds the face and SFace (37 MB) describes it
as 128 numbers, both from the OpenCV model zoo and both run by OpenCV on the
CPU. That is one dependency this project already has on every machine, with no
compile step for a particular accelerator. A faster Hailo path can replace
`OpenCvFaceEngine` later without anything else here moving, because everything
else only knows the `FaceEngine` interface.

FACES ARE ONLY LOOKED FOR WHERE A PERSON ALREADY IS. `head_crop` cuts the head
out of the frame using the pose keypoints, so an empty room costs nothing, a
small far face still fills the detector's input, and a poster on the wall is not
a person.

-- WHAT IS KEPT, AND WHAT IS NOT ----------------------------------------------

Faces are biometric data, and Illinois's BIPA is a real law with a private right
of action. So:

    A STRANGER'S NUMBERS ARE NEVER KEPT. An embedding exists only inside
    `identify_person`, is compared, and is dropped. It is not logged, not saved
    and not returned.

    AN ENROLLED PERSON'S NUMBERS LIVE IN ONE FILE, `face_data/gallery.npz`,
    which is gitignored, holds no images, and `Gallery.forget` removes from.

Matching still means scanning the face of whoever walks past, even with one
person enrolled. Software cannot make that go away. Get consent, and ask the
company's lawyers before running this where other people work.

-- WHAT THIS IS NOT -----------------------------------------------------------

THIS IS NOT SECURITY. A printed photo of an enrolled person will probably pass.
It keeps a passer-by's stretch from driving the AMR, and that is all it is for.
The estop and the console stay the real authority.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import re
import tempfile
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import gesture_detector as GD
import gesture_vocab as GV

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------

MODEL_DIR = os.path.join(HERE, "models", "vision")
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
POSE_FILE = "yolo11n-pose.onnx"

#: What was measured below. A half-copied 38 MB file fails with an OpenCV parse
#: error that names nothing useful, so the host checks these once at startup.
MODEL_SHA256 = {
    YUNET_FILE:
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    SFACE_FILE:
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    POSE_FILE:
        "27e78fce0d037073b1d4d14df330116a00b267cba7608d0c929ca29e0c605f47",
}

DATA_DIR = os.path.join(HERE, "face_data")
GALLERY_PATH = os.path.join(DATA_DIR, "gallery.npz")

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------

EMBED_DIM = 128

# YuNet's own score. 0.6 is what the measurement below ran at. The zoo's demo
# uses 0.9, which is for a whole frame full of background: here the input is
# already a head crop, so a missed face costs more than a false one, and a false
# face is rejected by the match anyway.
DETECT_SCORE = 0.6
DETECT_NMS = 0.3

# How alike two faces must be, as a cosine, to be called the same person.
# 0.363 is the value OpenCV publishes for SFace, and it survived being measured
# here (table below). Raising it buys nothing: at 32 px, 0.45 takes the same
# person from 95% to 88% and strangers were already at 0.0%.
MATCH_COS = 0.363

# Under this width a face is not evidence either way. MEASURED 2026-11-04 on LFW,
# 1000 same-person and 1000 different-person pairs: enrolled from one full-size
# photo, then the other photo scaled so the face is this wide on a grey 640 x 480
# frame, with noise (sigma 4) and JPEG q85, through YuNet and SFace at MATCH_COS:
#
#     face width, px       100    60    40    32    24    16
#     face found, %        100   100   100   100    99    85
#     same person kept, %   97    96    96    95    91    59
#     stranger passed, %   0.1   0.1   0.0   0.0   0.0   0.0
#
# 32 was the knee: under it the same person starts being lost quickly. THIS IS THE
# BEST CASE. Scaling a good photo down has no motion blur, no bad light and no
# turned heads, and LFW's faces are mostly head-on.
#
# RE-MEASURED 2026-11-06 FOR RANGE, the way the AMR actually looks: LFW test
# pairs (500 same, 500 different), the probe shrunk to N px on a noisy JPEG'd
# frame and cut out as a head crop five face widths across, as `head_crop`
# does. Per single look:
#
#                         16 px   20 px   24 px   32 px   strangers passed
#     the crop as is       53.6    78.8    88.8    93.8      0.0 to 0.4 %
#     crop enlarged        72.0    87.0    92.4    94.8      0.0 to 0.2 %
#     + far templates      83.8    93.4    95.0    97.2      0.2 to 0.4 %
#
# "Crop enlarged" is CROP_UPSCALE_TO, inside OpenCvFaceEngine; "far templates"
# is FAR_TEMPLATE_PX, added at enrolment. With both, a 20 px face is
# recognised as well as a 32 px face was without, so the gate moves to 20: at
# 0.15 m of face that is about 4.8 m on a D455 at 1280 x 720 (fx 643) where it
# was 3.0. 16 px (6 m) still keeps 84% a look, which three-of-five voting
# makes about 97%, so it is the next step down if a real far test says so.
MIN_FACE_PX = 20.0

# Crops whose short side is under this are enlarged before YuNet and SFace see
# them (cubic). YuNet misses 6% of 16 px faces at their own size and none once
# enlarged (table above). Frames at enrolment size are never touched.
CROP_UPSCALE_TO = 240

# At enrolment each straight-on view is ALSO stored as it would look from far
# away: shrunk until the face is this wide, then put through the same crop
# and enlargement as a far probe. A blurred far face matches a blurred
# template better than a sharp one (the third row above). Straight-on only:
# a far face is nearly always seen head-on, and it keeps the gallery at
# 15 + 3 x 2 = 21 templates, under MAX_TEMPLATES.
FAR_TEMPLATE_PX = (24.0, 32.0)
FAR_CROP_FACES = 5.0

# THREE MATCHES OUT OF THE LAST FIVE LOOKS. One look is not enough to hand
# someone control of a vehicle, and requiring all five would lose an enrolled
# person every time they blink or glance away. At the node's face rate that is
# about a second to be recognised.
VOTE_WINDOW = 5
VOTE_NEED = 3

# How long a confirmed identity survives with no face in view AND nothing
# vouching for the body. Raising both arms, turning to point or looking at a
# phone all hide the face. It is NOT carried to a new track: see
# `PersonTracker`.
#
# SINCE 2026-11-06 THIS IS THE FALLBACK, NOT THE RULE. FaceScheduler keeps a
# known person's identity alive on their tracked body (`IdentityVote.keep`) so
# the face model can leave memory; this hold is what is left when it stops
# vouching, which it does exactly when two people CROSS. Five seconds then is
# long enough for a re-check and short enough that a swapped body does not
# keep somebody else's permission.
IDENTITY_HOLD_S = 5.0

# A skeleton this far from any existing track is a new person. Generous, because
# a person walking across a frame at 5 Hz moves a long way between readings, and
# a track that drops loses its identity.
TRACK_IOU_MIN = 0.20

# How long a track survives unseen. One second, matching
# `gesture_mission.FOLLOW_LOST_S`, so "this person left" means one thing.
TRACK_LOST_S = 1.0

# Head keypoints are believed from this confidence, well under the 0.5 the arm
# rules need: this only decides where to look, and a wrong look finds no face.
HEAD_KP_MIN = 0.3

# The crop around the head, as a multiple of the shoulder width. A head is about
# 0.6 shoulder widths across, so 1.0 either side of its centre leaves room for a
# keypoint that is off by half a head.
HEAD_HALF_SHOULDERS = 1.0
MIN_CROP_PX = 16

# Enrolment is face_enroll.py's (guided, every side once); its near-face gate
# is mirrored here under the old name, from the one place it is defined.
from face_enroll import MIN_FACE_PX as ENROLL_MIN_FACE_PX     # noqa: E402
MAX_TEMPLATES = 30

_SAFE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _.'-]{0,39}$")

R_NOT_ENROLLED = "not-enrolled"
R_NO_ENROLLED = "no-enrolled-person-in-view"
R_LOCKED_AWAY = "locked-on-someone-not-in-view"
R_LOCK_UNCONFIRMED = "locked-person-not-recognised-lately"

# --------------------------------------------------------------------------
# when the face model is in memory at all (FaceScheduler, LazyFaceEngine)
# --------------------------------------------------------------------------
#
# MEASURED 2026-11-06 on the RTX laptop: YuNet and SFace together hold about
# 90 MB while loaded and give all but 6 MB back when released, steady over four
# load-and-release cycles. A load takes 125 to 175 ms and the first
# recognition after it 60 to 110 ms. So the models are worth unloading once
# everybody in view is known, and bringing them back costs about a quarter of
# a second.
#
# ONCE A FACE HAS CONFIRMED WHO A PERSON IS, THE IDENTITY RIDES ON THEIR
# TRACKED BODY, not on seeing the face again every five seconds. That is the
# price of the model leaving memory, and these are what bring it back:

# Nobody in view has needed a face look for this long: release the models.
UNLOAD_AFTER_S = 2.0

# Two tracks' boxes overlapping this much are CROSSING, which is the moment a
# box tracker can swap them. Both are looked at again, and neither identity
# is kept alive meanwhile, so a swap costs permission within IDENTITY_HOLD_S.
# Under TRACK_IOU_MIN (0.20), the overlap at which a swap becomes possible.
CROSS_IOU = 0.10

# A known person is looked at again this often, and the look goes on for up
# to REVERIFY_LOOK_S. It only ever REVOKES: a face that says somebody else, or
# strangers' faces outvoting the name. Not seeing a face changes nothing.
REVERIFY_S = 60.0
REVERIFY_LOOK_S = 6.0

# A person whose face matched nobody is looked at again after this long, or
# at once when they have come STRAIGHT closer (their size grew this much),
# because a face too far to recognise is not a stranger, only a small face.
STRANGER_RECHECK_S = 5.0
STRANGER_LOOK_S = 2.0
STRANGER_GROW = 1.5


class FaceModelError(RuntimeError):
    """A model file or the library is missing. Raised at construction, never
    per frame, and it names what to do."""


class GalleryError(RuntimeError):
    """A gallery file or a name is not usable."""


def check_models(model_dir: str = MODEL_DIR,
                 files: Sequence[str] = (YUNET_FILE, SFACE_FILE, POSE_FILE)
                 ) -> List[str]:
    """Every problem with the model files, as sentences. Empty means fine."""
    bad: List[str] = []
    for name in files:
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            bad.append(f"missing: {p}")
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if name in MODEL_SHA256 and h.hexdigest() != MODEL_SHA256[name]:
            bad.append(f"wrong contents, probably a partial copy: {p}")
    return bad


# --------------------------------------------------------------------------
# a face, and what finds one
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Face:
    """One face in the pixels of the image it was found in.

    `box` is (x, y, w, h). `raw` is YuNet's 15 numbers (box, five landmarks,
    score), which is what SFace's alignment wants.
    """

    box: Tuple[float, float, float, float]
    score: float = 1.0
    raw: Optional[np.ndarray] = None

    @property
    def px(self) -> float:
        return float(self.box[2])

    @property
    def centre(self) -> Tuple[float, float]:
        x, y, w, h = self.box
        return (x + 0.5 * w, y + 0.5 * h)


def unit(v: Any) -> np.ndarray:
    """`v` scaled to length one. A zero vector is refused: it matches nothing
    honestly, and dividing by it would match everything with NaN."""
    a = np.asarray(v, dtype=np.float64).ravel()
    if a.size != EMBED_DIM:
        raise GalleryError(f"an embedding has {EMBED_DIM} numbers, got {a.size}")
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n <= 0.0:
        raise GalleryError("an embedding of zero length or NaN is not a face")
    return a / n


class FaceEngine(ABC):
    """Image in, faces out; image and face in, 128 numbers out."""

    name: str = "face_engine"

    @abstractmethod
    def detect(self, bgr: np.ndarray) -> List[Face]:
        """Faces in this image's own pixels, best first."""

    @abstractmethod
    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        """A unit vector describing `face`, which came from this same image."""


class OpenCvFaceEngine(FaceEngine):
    """YuNet and SFace through `cv2`. Refuses at construction, by name."""

    def __init__(self, model_dir: str = MODEL_DIR, *,
                 score: float = DETECT_SCORE, nms: float = DETECT_NMS,
                 upscale_to: int = CROP_UPSCALE_TO):
        self.upscale_to = int(upscale_to)
        try:
            import cv2
        except ImportError as e:
            raise FaceModelError(
                "OpenCV is not installed: "
                "python3 -m pip install opencv-python-headless") from e
        self._cv2 = cv2
        parts = re.findall(r"\d+", cv2.__version__)[:2]
        ver = (int(parts[0]), int(parts[1])) if len(parts) == 2 else (0, 0)
        # The 2023 YuNet file does not load on older OpenCV, and Raspberry Pi
        # OS Bookworm's apt package is 4.6, so this is a likely first failure.
        if ver < (4, 8):
            raise FaceModelError(
                f"OpenCV {cv2.__version__} cannot load {YUNET_FILE}; it needs "
                f"4.8 or newer. python3 -m pip install -U opencv-python-headless")
        paths = [os.path.join(model_dir, f) for f in (YUNET_FILE, SFACE_FILE)]
        for p in paths:
            if not os.path.exists(p):
                raise FaceModelError(
                    f"no model at {p}. Copy models/vision/ from a machine that "
                    f"has it; models are not in git.")
        self._det = cv2.FaceDetectorYN.create(paths[0], "", (320, 320),
                                              float(score), float(nms), 50)
        self._rec = cv2.FaceRecognizerSF.create(paths[1], "")
        self._size: Tuple[int, int] = (320, 320)
        self.name = f"opencv-{cv2.__version__}:yunet+sface"

    def _grow(self, bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """A small image enlarged to CROP_UPSCALE_TO on its short side, and
        the factor. Deterministic in the image's size, so `embed` enlarges the
        same image by the same factor `detect` did."""
        h, w = bgr.shape[:2]
        m = min(h, w)
        if m <= 0 or m >= self.upscale_to:
            return bgr, 1.0
        k = self.upscale_to / float(m)
        return (self._cv2.resize(bgr, None, fx=k, fy=k,
                                 interpolation=self._cv2.INTER_CUBIC), k)

    def detect(self, bgr: np.ndarray) -> List[Face]:
        """Faces in the pixels of the image GIVEN, whatever size it was
        looked at."""
        h, w = bgr.shape[:2]
        if h < 1 or w < 1:
            return []
        img, k = self._grow(bgr)
        ih, iw = img.shape[:2]
        if (iw, ih) != self._size:
            self._det.setInputSize((iw, ih))
            self._size = (iw, ih)
        _, found = self._det.detect(img)
        if found is None:
            return []
        out = []
        for r in found:
            raw = np.array(r, dtype=np.float32)
            raw[:14] /= k
            out.append(Face(box=(float(raw[0]), float(raw[1]), float(raw[2]),
                                 float(raw[3])), score=float(raw[14]), raw=raw))
        out.sort(key=lambda f: -f.score)
        return out

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        img, k = self._grow(bgr)
        raw = np.array(face.raw, dtype=np.float32)
        raw[:14] *= k
        crop = self._rec.alignCrop(img, raw)
        return unit(self._rec.feature(crop))


class FakeFaceEngine(FaceEngine):
    """Scripted faces, so everything above the models runs in milliseconds.

    `script` is a list of frames, each a list of (Face, embedding). It is
    consumed one frame per `detect` and the last entry repeats. The counters
    are what lets a test assert a model was NOT run.
    """

    name = "fake"

    def __init__(self, script: Sequence[Sequence[Tuple[Face, Any]]] = ()):
        self._frames = [list(f) for f in script] or [[]]
        self.detects = 0
        self.embeds = 0
        self._now: List[Tuple[Face, Any]] = []
        self.last_shape: Optional[Tuple[int, ...]] = None

    def detect(self, bgr: np.ndarray) -> List[Face]:
        i = min(self.detects, len(self._frames) - 1)
        self.detects += 1
        self.last_shape = tuple(bgr.shape)
        self._now = self._frames[i]
        return [f for f, _ in self._now]

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        self.embeds += 1
        for f, e in self._now:
            if f is face:
                return unit(e)
        raise AssertionError("embed called with a face detect did not return")


class LazyFaceEngine(FaceEngine):
    """A FaceEngine that is only in memory while it is needed.

    The first `detect` or `embed` loads it from `factory`; `release` drops it
    and collects, which gave back all but 6 MB of its 90 here (the measurement
    above UNLOAD_AFTER_S). The vision node releases it when FaceScheduler says
    nobody in view needs a face look, and the next look loads it again.
    """

    def __init__(self, factory: Callable[[], FaceEngine], *,
                 log: Callable[[Dict[str, Any]], None] = lambda e: None):
        self._factory = factory
        self._engine: Optional[FaceEngine] = None
        self.log = log
        self.loads = 0
        self.releases = 0
        self.load_ms = 0.0
        self.name = "lazy (not loaded)"

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def _get(self) -> FaceEngine:
        if self._engine is None:
            t0 = time.perf_counter()
            self._engine = self._factory()
            self.load_ms = (time.perf_counter() - t0) * 1e3
            self.loads += 1
            self.name = f"lazy {self._engine.name}"
            self.log({"kind": "faces", "state": "loaded",
                      "ms": round(self.load_ms, 1), "loads": self.loads})
        return self._engine

    def detect(self, bgr: np.ndarray) -> List[Face]:
        return self._get().detect(bgr)

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        return self._get().embed(bgr, face)

    def release(self, why: str = "") -> bool:
        """Out of memory. False if it was not loaded."""
        if self._engine is None:
            return False
        self._engine = None
        gc.collect()
        self.releases += 1
        self.log({"kind": "faces", "state": "released", "why": why,
                  "releases": self.releases})
        return True


# --------------------------------------------------------------------------
# the gallery
# --------------------------------------------------------------------------

class Gallery:
    """Enrolled people, each a short list of unit vectors. No images, ever."""

    def __init__(self, match_cos: float = MATCH_COS):
        self.match_cos = float(match_cos)
        self.people: Dict[str, np.ndarray] = {}
        self.enrolled: Dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.people)

    @property
    def names(self) -> List[str]:
        return sorted(self.people)

    def add(self, name: str, embedding: Any, enrolled_on: str = "") -> None:
        if not _SAFE_NAME.match(str(name)):
            raise GalleryError(
                f"{name!r} is not a usable name: start with a letter, then up "
                f"to 39 letters, digits, spaces or . _ ' -")
        v = unit(embedding)[None, :]
        have = self.people.get(name)
        stacked = v if have is None else np.vstack([have, v])
        self.people[name] = stacked[-MAX_TEMPLATES:]
        if enrolled_on:
            self.enrolled[name] = str(enrolled_on)
        else:
            self.enrolled.setdefault(name, "")

    def forget(self, name: str) -> bool:
        """Remove a person. True if they were there. Call `save` afterwards."""
        self.enrolled.pop(name, None)
        return self.people.pop(name, None) is not None

    def best(self, embedding: Any) -> Tuple[str, float]:
        """The closest enrolled person and how close, threshold not applied.

        BEST TEMPLATE rather than the average of a person's templates: a person
        looks different in profile and head-on, and their average looks like
        neither.
        """
        v = unit(embedding)
        name, score = "", -1.0
        for who, t in self.people.items():
            s = float(np.max(t @ v))
            if s > score:
                name, score = who, s
        return name, score

    def match(self, embedding: Any) -> Tuple[str, float]:
        """(name, score). The name is "" when nobody clears `match_cos`.
        Exactly on the threshold counts, the same boundary rule as
        `gesture_vocab`."""
        name, score = self.best(embedding)
        return (name, score) if name and score >= self.match_cos else ("", score)

    def save(self, path: str = GALLERY_PATH) -> str:
        """Write atomically: a half-written gallery cannot exist, and a crash
        leaves the previous one."""
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        names = self.names
        arrays: Dict[str, Any] = {
            "names": np.array(names, dtype=str),
            "enrolled": np.array([self.enrolled.get(n, "") for n in names],
                                 dtype=str)}
        for i, n in enumerate(names):
            arrays[f"emb_{i}"] = self.people[n].astype(np.float32)
        fd, tmp = tempfile.mkstemp(prefix=".gallery_", suffix=".npz", dir=d)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, **arrays)
            if os.name == "posix":
                os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return path

    @classmethod
    def load(cls, path: str = GALLERY_PATH,
             match_cos: float = MATCH_COS) -> "Gallery":
        """Read one back. A missing file is an empty gallery, not an error,
        because nobody has been enrolled yet. A bad file IS an error: quietly
        treating it as empty would look like nobody is recognised."""
        g = cls(match_cos=match_cos)
        if not os.path.exists(path):
            return g
        try:
            with np.load(path, allow_pickle=False) as z:
                names = [str(n) for n in z["names"]]
                dates = [str(d) for d in z["enrolled"]]
                for i, n in enumerate(names):
                    e = np.asarray(z[f"emb_{i}"], dtype=np.float64)
                    if e.ndim != 2 or e.shape[1] != EMBED_DIM or len(e) < 1:
                        raise GalleryError(f"{n}: bad shape {e.shape}")
                    g.people[n] = e / np.linalg.norm(e, axis=1, keepdims=True)
                    g.enrolled[n] = dates[i]
        except GalleryError:
            raise
        except Exception as e:
            raise GalleryError(f"cannot read gallery {path}: {e}") from e
        return g


# --------------------------------------------------------------------------
# recognising one person, over time
# --------------------------------------------------------------------------

class IdentityVote:
    """Three matches in the last five looks, and a hold when no face shows.

    `update(t, name)`: `name` is a person, "" for a face that matched nobody,
    or None when no usable face was seen, which is NOT a vote: looking away says
    nothing about who you are. `t` is the caller's clock and nothing here reads
    one.

    A STRANGER'S FACE TAKES PERMISSION AWAY as fast as a match grants it. If a
    track has jumped to somebody else, or a stranger has stepped into a tracked
    person's place, `VOTE_NEED` unknown faces clear the identity at once.
    """

    def __init__(self, *, window: int = VOTE_WINDOW, need: int = VOTE_NEED,
                 hold_s: float = IDENTITY_HOLD_S):
        self.need = int(need)
        self.hold_s = float(hold_s)
        self._votes: deque = deque(maxlen=int(window))
        self._name = ""
        self._t_confirm = -float("inf")
        # True once `need` STRANGER faces have outvoted everybody, until a name
        # is confirmed again. Different from an identity that merely expired
        # with no face in view: that is a person looking away, this is a face
        # that was seen and was somebody else. `person_lock` reads it.
        self.revoked = False
        # The last time a FACE confirmed the name. `keep` extends the hold
        # without touching this, so FaceScheduler can tell "recognised
        # recently" from "carried on a tracked body since".
        self.t_face = -float("inf")

    def update(self, t: float, name: Optional[str]) -> str:
        if name is not None:
            self._votes.append(str(name))
            counts: Dict[str, int] = {}
            for v in self._votes:
                counts[v] = counts.get(v, 0) + 1
            top = max(counts, key=lambda k: counts[k])
            if counts[top] >= self.need:
                if top:
                    self._name, self._t_confirm = top, float(t)
                    self.revoked = False
                    if str(name) == top:
                        self.t_face = float(t)
                else:
                    self._name, self._t_confirm = "", -float("inf")
                    self.revoked = True
        return self.identity(t)

    def keep(self, t: float) -> None:
        """Hold a confirmed identity without a face: the body it was confirmed
        on has been tracked continuously since. FaceScheduler decides when
        that is true; this only does what it is told."""
        if self._name:
            self._t_confirm = max(self._t_confirm, float(t))

    def identity(self, t: float) -> str:
        if self._name and float(t) - self._t_confirm > self.hold_s:
            self._name = ""
            self._votes.clear()
        return self._name


def head_crop(pose: GD.PoseDetection, frame_hw: Tuple[int, int]
              ) -> Optional[Tuple[int, int, int, int]]:
    """(x0, y0, x1, y1): where to look for this person's face, clipped to the
    frame. None when there is nothing worth looking at.

    From the head keypoints when they are believable, sized by the shoulders so
    it scales with distance. Failing that, the top third of the person's box,
    because a pose model that lost the nose has not necessarily lost the face.
    """
    h, w = int(frame_hw[0]), int(frame_hw[1])
    xy = np.asarray(pose.xy, dtype=np.float64)
    conf = np.asarray(pose.conf, dtype=np.float64)
    head = [i for i in range(5) if conf[i] >= HEAD_KP_MIN]      # nose, eyes, ears
    bx0, by0, bx1, by1 = (float(v) for v in pose.box)
    if head:
        cx, cy = xy[head].mean(axis=0)
        half = 0.0
        if (conf[GD.KP_L_SHOULDER] >= HEAD_KP_MIN
                and conf[GD.KP_R_SHOULDER] >= HEAD_KP_MIN):
            half = HEAD_HALF_SHOULDERS * float(np.linalg.norm(
                xy[GD.KP_L_SHOULDER] - xy[GD.KP_R_SHOULDER]))
        if half <= 0.0:
            half = 0.35 * max(bx1 - bx0, 1.0)
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
    else:
        x0, y0, x1, y1 = bx0, by0, bx1, by0 + (by1 - by0) / 3.0
    ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    ix1, iy1 = min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
    if ix1 - ix0 < MIN_CROP_PX or iy1 - iy0 < MIN_CROP_PX:
        return None
    return ix0, iy0, ix1, iy1


@dataclass(frozen=True)
class FaceSeen:
    """What one look at one person found. There is no embedding in here, on
    purpose: see the header.

    `vote` is what `IdentityVote.update` should receive: a name, "" for a face
    that matched nobody, or None for a face too small to be evidence.
    """

    box: Tuple[float, float, float, float]
    px: float
    score: float = 0.0
    similarity: float = float("nan")
    vote: Optional[str] = None


def identify_person(engine: FaceEngine, gallery: Gallery, bgr: np.ndarray,
                    pose: GD.PoseDetection, *,
                    min_face_px: float = MIN_FACE_PX) -> Optional[FaceSeen]:
    """Look for this person's face and say whose it is. None when there is no
    face to be seen. The embedding does not leave this function."""
    crop_box = head_crop(pose, bgr.shape[:2])
    if crop_box is None:
        return None
    x0, y0, x1, y1 = crop_box
    crop = bgr[y0:y1, x0:x1]
    faces = engine.detect(crop)
    if not faces:
        return None
    # In a crowd the crop can hold a neighbour's head, so take the face nearest
    # this skeleton's own nose rather than the most confident one.
    face = faces[0]
    if float(pose.conf[GD.KP_NOSE]) >= HEAD_KP_MIN and len(faces) > 1:
        nx, ny = float(pose.xy[GD.KP_NOSE][0]) - x0, float(pose.xy[GD.KP_NOSE][1]) - y0
        face = min(faces, key=lambda f: math.hypot(f.centre[0] - nx,
                                                   f.centre[1] - ny))
    fx, fy, fw, fh = face.box
    box = (fx + x0, fy + y0, fw, fh)
    if face.px < float(min_face_px):
        return FaceSeen(box=box, px=face.px, score=face.score)
    name, sim = gallery.match(engine.embed(crop, face))
    return FaceSeen(box=box, px=face.px, score=face.score, similarity=sim,
                    vote=name)


def far_views(engine: FaceEngine, bgr: np.ndarray, face: Face,
              sizes: Sequence[float] = FAR_TEMPLATE_PX) -> List[np.ndarray]:
    """`face` as the AMR would see it from far away, as embeddings: the frame
    shrunk until the face is each of `sizes` px wide, cut out as a head crop
    FAR_CROP_FACES face widths across, and put through `engine` exactly as a
    far probe is (MIN_FACE_PX's table, the third row). A size the engine
    cannot find a face at is skipped, never faked."""
    try:
        import cv2
    except ImportError:
        return []
    out: List[np.ndarray] = []
    for px in sizes:
        s = float(px) / max(float(face.px), 1.0)
        if s >= 1.0:
            continue
        small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cx, cy = face.centre[0] * s, face.centre[1] * s
        half = 0.5 * FAR_CROP_FACES * float(px)
        h, w = small.shape[:2]
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        x1, y1 = min(w, int(cx + half)), min(h, int(cy + half))
        crop = small[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        found = engine.detect(crop)
        if not found:
            continue
        mx, my = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        f = min(found, key=lambda q: math.hypot(q.centre[0] - mx, q.centre[1] - my))
        out.append(engine.embed(crop, f))
    return out


# --------------------------------------------------------------------------
# keeping track of who is who
# --------------------------------------------------------------------------

def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Overlap of two (x0, y0, x1, y1) boxes, 0 to 1."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union > 0.0 else 0.0


class PersonTrack:
    """One person across frames, and the identity vote that belongs to them."""

    def __init__(self, track_id: int, box: Sequence[float], t: float):
        self.id = int(track_id)
        self.box = tuple(float(v) for v in box)
        self.t_seen = float(t)
        self.vote = IdentityVote()
        self.greeted = False
        # FaceScheduler's own bookkeeping: when to look again, and how big
        # the person was when their face last matched nobody.
        self.check_after = -float("inf")
        self.decided_px = float("nan")

    def identity(self, t: float) -> str:
        return self.vote.identity(t)


class PersonTracker:
    """Which skeleton is which, by box overlap between readings.

    A NEW TRACK STARTS WITH NO IDENTITY, and that is the point of having
    tracks: a person who leaves and comes back, or a stranger who walks into the
    frame just as an enrolled person leaves, has to be recognised again.
    Permission never moves from one body to another.
    """

    def __init__(self, *, iou_min: float = TRACK_IOU_MIN,
                 lost_s: float = TRACK_LOST_S):
        self.iou_min = float(iou_min)
        self.lost_s = float(lost_s)
        self.tracks: List[PersonTrack] = []
        self._next = 1

    def update(self, t: float, poses: Sequence[GD.PoseDetection]
               ) -> List[Tuple[PersonTrack, GD.PoseDetection]]:
        """Each pose with its track, in the order given. Greedy on overlap,
        best pairs first, so two people crossing swap as late as possible."""
        now = float(t)
        self.tracks = [k for k in self.tracks if now - k.t_seen <= self.lost_s]
        pairs = sorted(
            ((iou(k.box, p.box), ki, pi)
             for ki, k in enumerate(self.tracks)
             for pi, p in enumerate(poses)), key=lambda r: -r[0])
        used_t, assigned = set(), {}
        for score, ki, pi in pairs:
            if score < self.iou_min:
                break
            if ki in used_t or pi in assigned:
                continue
            used_t.add(ki)
            assigned[pi] = self.tracks[ki]
        out: List[Tuple[PersonTrack, GD.PoseDetection]] = []
        for pi, p in enumerate(poses):
            k = assigned.get(pi)
            if k is None:
                k = PersonTrack(self._next, p.box, now)
                self._next += 1
                self.tracks.append(k)
            k.box, k.t_seen = tuple(float(v) for v in p.box), now
            out.append((k, p))
        return out


class FaceScheduler:
    """Whose face to look at this frame, and whether the model is needed.

    Call `plan` every reading with each track and its size in pixels (the
    shoulder span, or half the box). It returns the tracks to look at and why,
    and it KEEPS ALIVE the identity of every known person it does not look at,
    which is what lets the model leave memory once everybody is known.

        unknown          looked at until the face decides
        known            not looked at, identity kept; looked at again every
                         REVERIFY_S for up to REVERIFY_LOOK_S, identity still
                         kept, so only a contradiction can take it away
        crossing         two boxes overlap: both looked at, NEITHER kept
        stranger         not looked at for STRANGER_RECHECK_S, then for
                         STRANGER_LOOK_S; at once if they came closer

    `wants_model(t)` is False once nobody has needed a look for
    UNLOAD_AFTER_S, which is the vision node's cue to release the models.
    """

    def __init__(self, *, unload_after_s: float = UNLOAD_AFTER_S,
                 cross_iou: float = CROSS_IOU, reverify_s: float = REVERIFY_S,
                 reverify_look_s: float = REVERIFY_LOOK_S,
                 stranger_recheck_s: float = STRANGER_RECHECK_S,
                 stranger_look_s: float = STRANGER_LOOK_S,
                 stranger_grow: float = STRANGER_GROW):
        self.unload_after_s = float(unload_after_s)
        self.cross_iou = float(cross_iou)
        self.reverify_s = float(reverify_s)
        self.reverify_look_s = float(reverify_look_s)
        self.stranger_recheck_s = float(stranger_recheck_s)
        self.stranger_look_s = float(stranger_look_s)
        self.stranger_grow = float(stranger_grow)
        self.t_need = -float("inf")

    def wants_model(self, t: float) -> bool:
        return float(t) - self.t_need < self.unload_after_s

    def plan(self, t: float, people: Sequence[Tuple[PersonTrack, float]]
             ) -> Dict[int, str]:
        now = float(t)
        crossing = self._crossing([k for k, _ in people])
        out: Dict[int, str] = {}
        for k, size in people:
            why = self._why(now, k, float(size), k.id in crossing)
            if why:
                out[k.id] = why
            if why in ("", "re-verify"):
                k.vote.keep(now)
        if out:
            self.t_need = now
        return out

    def _crossing(self, tracks: Sequence[PersonTrack]) -> set:
        hit = set()
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                if iou(tracks[i].box, tracks[j].box) >= self.cross_iou:
                    hit.add(tracks[i].id)
                    hit.add(tracks[j].id)
        return hit

    def _why(self, t: float, k: PersonTrack, size: float,
             crossing: bool) -> str:
        if crossing:
            return "crossing"
        v = k.vote
        if k.identity(t):
            due = max(v.t_face + self.reverify_s, k.check_after)
            if t < due:
                return ""
            if t - due >= self.reverify_look_s:
                k.check_after = t + self.reverify_s       # no face; next round
                return ""
            return "re-verify"
        if v.revoked:
            if math.isnan(k.decided_px):
                k.decided_px = size
                k.check_after = t + self.stranger_recheck_s
            if size >= self.stranger_grow * k.decided_px:
                k.decided_px = size
                k.check_after = t
            if t < k.check_after:
                return ""
            if t - k.check_after >= self.stranger_look_s:
                k.check_after = t + self.stranger_recheck_s
                return ""
            return "stranger re-check"
        k.decided_px = float("nan")
        return "unknown"


# --------------------------------------------------------------------------
# whose signal counts
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GateResult:
    """`reading` is what the gesture tracker should see this frame. `who` is
    the enrolled name behind it, "" for anyone else. `track` is the track id,
    or 0 when nobody was chosen."""

    reading: GV.GestureReading
    who: str = ""
    track: int = 0


def _bigger(entry: Tuple[PersonTrack, GV.GestureReading]) -> float:
    s = float(entry[1].shoulder_px)
    return s if math.isfinite(s) else -1.0


class CommandGate:
    """Anyone can stop the AMR. Only an enrolled person can send it anywhere.

    STOP is checked first and from everybody, enrolled or not. A person who sees
    an AMR about to hit something should be able to stop it, and a false stop
    costs a stopped AMR. The cost of that is real and accepted: a stranger
    stretching with both arms up stops the AMR.

    Every other command comes from the nearest ENROLLED person, and only them.
    So a stranger signalling beside an enrolled person who is doing nothing
    produces nothing. When nobody enrolled is in view the reading says so by
    name, so the log and the preview can say why a clear signal did not count.

    `require_identity=False` drops that rule and takes the nearest person, for
    testing the signs on their own.

    WHILE LOCKED (`locked_track`, from `person_lock.PersonLock`), only the
    locked person's signs count, STOP still excepted. Being locked on is how a
    person says "I am the one giving orders", so a second enrolled person
    beside them is ignored and so is everybody else when the locked person is
    out of view. The locked person's own signs still need their face to have
    been seen inside `IDENTITY_HOLD_S`: the lock follows a BODY, and a body
    whose face nobody has checked lately is not yet known to be them.
    """

    def __init__(self, *, require_identity: bool = True):
        self.require_identity = bool(require_identity)

    def choose(self, people: Sequence[Tuple[PersonTrack, GV.GestureReading]],
               t: float, *, locked_track: int = 0,
               locked_name: str = "") -> GateResult:
        if not people:
            return GateResult(GV.GestureReading())
        stops = [e for e in people if e[1].command == GV.C_STOP]
        if stops:
            k, r = max(stops, key=_bigger)
            return GateResult(r, who=k.identity(t), track=k.id)
        if locked_track:
            return self._locked(people, t, int(locked_track), str(locked_name))
        if not self.require_identity:
            k, r = max(people, key=_bigger)
            return GateResult(r, who=k.identity(t), track=k.id)
        known = [e for e in people if e[0].identity(t)]
        if known:
            k, r = max(known, key=_bigger)
            return GateResult(r, who=k.identity(t), track=k.id)
        asking = [e for e in people if e[1].command != GV.C_NONE]
        if asking:
            k, r = max(asking, key=_bigger)
            return GateResult(
                GV.GestureReading(
                    command=GV.C_NONE, reason=R_NOT_ENROLLED,
                    detail=f"{r.command} from someone not enrolled",
                    shoulder_px=r.shoulder_px, range_m=r.range_m),
                track=k.id)
        k, r = max(people, key=_bigger)
        return GateResult(
            GV.GestureReading(command=GV.C_NONE, reason=R_NO_ENROLLED,
                              detail=f"{len(people)} in view, none enrolled",
                              shoulder_px=r.shoulder_px, range_m=r.range_m),
            track=k.id)

    def _locked(self, people: Sequence[Tuple[PersonTrack, GV.GestureReading]],
                t: float, track: int, name: str) -> GateResult:
        """The locked person's reading, or a NONE that says why not."""
        who = name or f"track {track}"
        mine = [e for e in people if e[0].id == track]
        if not mine:
            asking = [e for e in people if e[1].command != GV.C_NONE]
            note = (f"; {asking[0][1].command} from someone else was ignored"
                    if asking else "")
            return GateResult(GV.GestureReading(
                command=GV.C_NONE, reason=R_LOCKED_AWAY,
                detail=f"locked on {who}, who is not in view{note}"))
        k, r = mine[0]
        if not self.require_identity or k.identity(t):
            return GateResult(r, who=k.identity(t), track=k.id)
        return GateResult(
            GV.GestureReading(
                command=GV.C_NONE, reason=R_LOCK_UNCONFIRMED,
                detail=(f"{r.command} from the locked person, whose face has "
                        f"not been recognised in the last {IDENTITY_HOLD_S:.0f} "
                        f"s. Face the camera" if r.command != GV.C_NONE
                        else f"locked on {who}; face not recognised lately"),
                shoulder_px=r.shoulder_px, range_m=r.range_m),
            track=k.id)


__all__ = ["CROSS_IOU", "CommandGate", "DATA_DIR", "EMBED_DIM", "Face",
           "FaceEngine", "FaceModelError", "FaceScheduler", "FaceSeen",
           "FakeFaceEngine", "GALLERY_PATH", "LazyFaceEngine", "REVERIFY_S",
           "STRANGER_RECHECK_S", "UNLOAD_AFTER_S",
           "Gallery", "GalleryError", "GateResult", "IDENTITY_HOLD_S",
           "IdentityVote", "MATCH_COS", "MIN_FACE_PX", "MODEL_DIR",
           "MODEL_SHA256", "OpenCvFaceEngine", "POSE_FILE", "PersonTrack",
           "PersonTracker", "R_LOCKED_AWAY", "R_LOCK_UNCONFIRMED",
           "R_NOT_ENROLLED", "R_NO_ENROLLED", "SFACE_FILE",
           "VOTE_NEED", "VOTE_WINDOW", "YUNET_FILE", "check_models",
           "head_crop", "identify_person", "iou", "unit"]
