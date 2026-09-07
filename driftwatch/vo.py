"""RGB-D visual odometry for ONE pair of frames.

The camera's own answer to "how far did I move between these two pictures".
Features in frame A get their depth from A's depth image, which makes them
metric 3D points; where those points land in frame B is a PnP problem, and
PnP with RANSAC gives the rigid transform A -> B in the camera's optical
frame. Scale comes from the depth sensor, so there is no monocular scale
ambiguity to resolve and no chaining needed to fix one.

WHY ORB AND NOT OPTICAL FLOW. Both were measured on the 277 frames of
`sessions/cam_2026-09-05_21-25-02`, which is a real drive with pivots in it:

    method  scale  solved     mean ms/pair   err_t p50   err_rot p50 (rot>5 deg)
    ORB      0.5   276/276        49.3          8.0 mm       5.2 deg
    LK       0.5   254/276        19.5          7.0 mm       4.5 deg
    LK       1.0   222/276        49.6          6.4 mm       3.8 deg

LK is two and a half times cheaper and slightly more accurate WHEN IT SOLVES,
and it fails to solve on 8 to 20 percent of pairs. Every one of those failures
is a large rotation: that session's frames are 0.73 s apart and 21 of its
pairs turn more than 20 degrees, which walks features off the edge of the
image faster than a pyramid tracker follows them. A detector that goes silent
exactly when the tank pivots is a detector that is silent for the case it
exists to watch, since a pivot is where FAST-LIO's LiDAR constraint is
weakest. ORB pays 30 ms for an opinion in all 276 cases and that is the
trade taken here. `method="lk"` is kept because at the LIVE 5 Hz cadence the
pairs are 0.2 s apart rather than 0.73 s and the rotation problem largely goes
away; if the cost ever matters, measure LK's solve rate on a live log first.

DISTORTION IS APPLIED HERE AND IS NOT APPLIED IN `colour_fusion`. That is a
real difference and not an oversight in either place. `colour_fusion.Intrinsics`
says "the D455's colour stream is rectified by the SDK and reports zero
coefficients", which is true of the networked path; the DIRECTLY ATTACHED
camera reports the raw colour intrinsics, and the session recorded on
2026-09-05 carries coeffs [-0.0534, 0.0621, -0.00100, 0.00077, -0.0199].
Evaluated at the image corner that is a 0.7% radial error, about 5 px, which
is a fraction of a voxel for colour and is a bias for a pose solve. Undistorting
costs one `cv2.undistortPoints` call on a few hundred points, so it is done.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

# cv2 is imported lazily. HANDOFF_COLOUR.md section 7: "a lazy import keeps a
# module loadable on a machine that cannot exercise it, and then the tests
# report green about a path they never entered". So `available()` exists and
# the test suite SAYS OUT LOUD when it skips, rather than passing quietly.
try:                                            # pragma: no cover
    import cv2                                  # type: ignore
except Exception:                               # pragma: no cover
    cv2 = None                                  # type: ignore


def available() -> bool:
    """True when OpenCV is importable, so a caller can say so out loud."""
    return cv2 is not None


# -- quality gates ----------------------------------------------------------
#
# These decide whether the camera is allowed an OPINION at all. Getting them
# wrong in the tight direction makes the detector silent; getting them wrong
# in the loose direction makes it alarm on a blank wall. Measured over the 276
# pairs of the 2026-09-05 session, split by whether the pair's rotation
# disagreement came out under 3 degrees:
#
#     agreeing pairs    inliers p50 710   inlier ratio p50 0.96
#     disagreeing pairs inliers p50 265   inlier ratio p50 0.73
#
# so the ratio separates them. The gates below are set well BELOW the
# disagreeing group rather than between the two, on purpose: a large-rotation
# pair is exactly when FAST-LIO's LiDAR constraint is weakest, so gating those
# out would blind the detector to its own best case. The gates are here to
# reject a pair with NO INFORMATION IN IT - a blank wall, a smeared frame, a
# lens against an obstacle - not to reject a hard one.
MIN_INLIERS = 40
MIN_INLIER_RATIO = 0.35

# Features all in one blob constrain rotation and leave translation almost
# free, and the solver reports no unhappiness about it. 40 px of RMS spread on
# a 640 x 400 working image is about a tenth of the frame, which is loose;
# every honest pair in the session measured far above it (p1 was 89 px).
MIN_SPREAD_PX = 40.0

# Depth further than this is too noisy to anchor a point (the D455's stereo
# error grows with the square of range), and nearer than this is inside the
# camera's own minimum range. MIN is `colour_fusion.MIN_RANGE_M`'s neighbour
# rather than the same number because that one is a COLOUR gate and this is a
# GEOMETRY gate; both are provisional until `measure_near_field.py` is run.
MIN_DEPTH_M = 0.30
MAX_DEPTH_M = 8.0

# RANSAC reprojection tolerance, in pixels of the WORKING image. Two pixels at
# scale 0.5 is four pixels of the 1280 x 800 original, which is comfortably
# more than the 0.7% distortion residual above and comfortably less than a
# genuine mismatch.
RANSAC_PX = 2.0
RANSAC_ITERS = 200
RANSAC_CONF = 0.999

# The image is worked at half size. Measured on the Orin Nano, per pair, with
# the previous frame's features cached: full size 130 ms, half size 49 ms, and
# the accuracy is the same to within the measurement (err_t p50 7.9 mm against
# 8.0 mm). Half size it is. This is not a quality knob, it is a cost one, and
# the number it bought is in the module docstring.
WORK_SCALE = 0.5

N_FEATURES = 1200
FAST_THRESHOLD = 12
RATIO_TEST = 0.75


@dataclass
class VoResult:
    """The camera's opinion about one pair, or its refusal to have one.

    `ok` False is not an error. It means the two pictures did not contain
    enough shared, well spread, depth-bearing structure to say anything, and
    the honest thing is to contribute nothing to the window rather than to
    contribute a guess. `reason` says which gate refused.
    """

    ok: bool
    reason: str = ""
    # A -> B in the camera OPTICAL frame: p_B = R @ p_A + t.
    R: Optional[np.ndarray] = None
    t: Optional[np.ndarray] = None
    n_points: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    spread_px: float = 0.0
    median_depth_m: float = 0.0
    ms: float = 0.0

    @property
    def distance_m(self) -> float:
        return 0.0 if self.t is None else float(np.linalg.norm(self.t))

    @property
    def rotation_deg(self) -> float:
        if self.R is None:
            return 0.0
        c = (float(np.trace(self.R)) - 1.0) * 0.5
        return float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))


@dataclass
class _Cached:
    """One frame's detected features, kept so each frame is detected once."""

    gray: Any
    depth_m: Any
    keypoints: Any
    descriptors: Any
    t_shutter: float
    shape: Tuple[int, int]


class VisualOdometry:
    """Frame to frame RGB-D odometry with the previous frame cached.

    `submit()` takes one frame and returns the transform from the PREVIOUS
    frame to this one, or a refusal. The first call always refuses because
    there is nothing to compare against.

    NOTHING IS CHAINED. The caller gets per-pair relative motion and the
    detector accumulates DISAGREEMENTS rather than poses, so this class never
    accumulates its own error and never needs a reset. That is deliberate and
    it is the whole reason the detector compares increments: both estimators
    drift, their absolute poses separate forever, and the separation says
    nothing.
    """

    def __init__(self, *, method: str = "orb", work_scale: float = WORK_SCALE,
                 n_features: int = N_FEATURES):
        if cv2 is None:                          # pragma: no cover
            raise RuntimeError(
                "driftwatch.vo needs OpenCV. It is present in the Jetson's "
                "/mnt/ssd/tank_venv; a machine without it cannot run the "
                "detector and must not silently pretend to.")
        self.method = str(method)
        self.work_scale = float(work_scale)
        self._orb = cv2.ORB_create(nfeatures=int(n_features),
                                   fastThreshold=FAST_THRESHOLD)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._prev: Optional[_Cached] = None
        self.pairs = 0
        self.solved = 0
        self.refused: Dict[str, int] = {}

    def reset(self) -> None:
        """Forget the previous frame, so the next call starts a new pair."""
        self._prev = None

    # -- the one entry point ------------------------------------------------

    def submit(self, gray: np.ndarray, depth_m: np.ndarray,
               intrinsics: Dict[str, Any], t_shutter: float
               ) -> Tuple[Optional[float], VoResult]:
        """(t_shutter of the PREVIOUS frame, the pair's result).

        `gray` is uint8 single channel at the intrinsics' resolution and
        `depth_m` is float metres on the SAME pixel grid, which is what
        `rs.align(rs.stream.color)` guarantees and what `colour_fusion`
        already relies on.
        """
        import time
        t0 = time.perf_counter()
        s = self.work_scale
        small = gray if s == 1.0 else cv2.resize(
            gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kp, des = self._orb.detectAndCompute(small, None)
        cur = _Cached(small, depth_m, kp, des, float(t_shutter), gray.shape[:2])
        prev, self._prev = self._prev, cur
        if prev is None:
            return None, VoResult(False, "first_frame")

        self.pairs += 1
        res = self._pair(prev, cur, intrinsics)
        res.ms = (time.perf_counter() - t0) * 1e3
        if res.ok:
            self.solved += 1
        else:
            self.refused[res.reason] = self.refused.get(res.reason, 0) + 1
        return prev.t_shutter, res

    # -- internals ----------------------------------------------------------

    def _kmat(self, intr: Dict[str, Any]) -> np.ndarray:
        s = self.work_scale
        return np.array([[float(intr["fx"]) * s, 0.0, float(intr["ppx"]) * s],
                         [0.0, float(intr["fy"]) * s, float(intr["ppy"]) * s],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @staticmethod
    def _dist(intr: Dict[str, Any]) -> np.ndarray:
        c = intr.get("coeffs") or []
        d = np.zeros(5, dtype=np.float64)
        d[:min(5, len(c))] = np.asarray(c, dtype=np.float64)[:5]
        return d

    def _pair(self, a: _Cached, b: _Cached, intr: Dict[str, Any]) -> VoResult:
        if a.descriptors is None or b.descriptors is None:
            return VoResult(False, "no_features")
        if len(a.keypoints) < 12 or len(b.keypoints) < 12:
            return VoResult(False, "few_features")
        if self.method == "lk":
            pa, pb = self._track_lk(a, b)
        else:
            pa, pb = self._match_orb(a, b)
        if pa is None:
            return VoResult(False, "few_matches")

        K = self._kmat(intr)
        dist = self._dist(intr)

        # Depth is sampled at FULL resolution, because that is the grid the
        # depth image lives on. Scaling the pixel back up rather than scaling
        # the depth image down keeps every depth value the sensor's own.
        uv = pa / max(self.work_scale, 1e-9)
        h, w = a.depth_m.shape
        ui = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
        z = a.depth_m[vi, ui].astype(np.float64)
        keep = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M) & np.isfinite(z)
        if int(keep.sum()) < MIN_INLIERS:
            return VoResult(False, "few_depth", n_points=int(keep.sum()))
        pa, pb, z = pa[keep], pb[keep], z[keep]

        nrm = cv2.undistortPoints(pa.reshape(-1, 1, 2).astype(np.float64),
                                  K, dist).reshape(-1, 2)
        pts3 = np.column_stack([nrm[:, 0] * z, nrm[:, 1] * z, z])

        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            pts3, pb.reshape(-1, 1, 2).astype(np.float64), K, dist,
            flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=RANSAC_PX,
            iterationsCount=RANSAC_ITERS, confidence=RANSAC_CONF)
        if not ok or inl is None:
            return VoResult(False, "pnp_fail", n_points=int(len(pts3)))
        inl = np.asarray(inl).ravel()
        n_in = int(len(inl))
        ratio = n_in / float(len(pts3))
        spread = float(np.sqrt(np.var(pb[inl, 0]) + np.var(pb[inl, 1])))
        spread /= max(self.work_scale, 1e-9)
        med_z = float(np.median(z[inl]))
        base = dict(n_points=int(len(pts3)), n_inliers=n_in,
                    inlier_ratio=ratio, spread_px=spread, median_depth_m=med_z)
        if n_in < MIN_INLIERS:
            return VoResult(False, "few_inliers", **base)
        if ratio < MIN_INLIER_RATIO:
            return VoResult(False, "low_ratio", **base)
        if spread < MIN_SPREAD_PX:
            return VoResult(False, "clustered", **base)
        R, _ = cv2.Rodrigues(rvec)
        return VoResult(True, "", R=R, t=np.asarray(tvec, float).ravel(),
                        **base)

    def _match_orb(self, a: _Cached, b: _Cached):
        knn = self._bf.knnMatch(a.descriptors, b.descriptors, k=2)
        good = [m for m, n in (p for p in knn if len(p) == 2)
                if m.distance < RATIO_TEST * n.distance]
        if len(good) < 12:
            return None, None
        pa = np.float32([a.keypoints[m.queryIdx].pt for m in good])
        pb = np.float32([b.keypoints[m.trainIdx].pt for m in good])
        return pa, pb

    def _track_lk(self, a: _Cached, b: _Cached):
        p0 = np.float32([k.pt for k in a.keypoints]).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a.gray, b.gray, p0, None,
                                             winSize=(21, 21), maxLevel=3)
        ok = (st.ravel() == 1)
        if int(ok.sum()) < 12:
            return None, None
        return p0[ok, 0], p1[ok, 0]
