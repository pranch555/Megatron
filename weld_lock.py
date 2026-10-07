"""weld_lock.py - keep the weld in the middle of the picture by LOOKING at it.

THE JOB (Pranav, 2026-10-05): "the camera needs to stay locked onto the
subject and constantly adjust as the tank drives in a circle around the weld
... if it's not, it should make sure it's in the center the entire time."

The aim in `weld_orbit.look_at` is computed, not seen: it points the camera
where the POSE, the MOUNT and the TAPED weld position say the weld is. Every
one of those is a little wrong, and at this lens a little is a lot. The frame
is 17 x 15 cm at 0.65 m, so:

    taped weld position off by 2 cm      the weld sits 2 cm off centre
    pan or tilt zero off by 1 deg        1.1 cm
    backlash between servo and camera    up to 0.49 deg, 0.6 cm, and its
                                         SIGN flips with every reversal
    FAST-LIO pose drift and jitter       cm, slowly
    the chassis rocking on its tracks    not modelled at all

None of those can be read back. The image can. So this module measures where
the weld actually is, from each frame, and the mission aims at THAT.

-- HOW: UNWARP THE FLOOR, THEN MATCH ---------------------------------------

As the AMR drives round the weld the picture ROTATES (a full turn per lap) and
is seen in perspective (the camera looks 30 to 40 deg down). A template
matched straight in the image would have to cope with both. It does not have
to: the pose and the gimbal angle say how the camera sits over the floor, so
each frame is warped back to a TOP-DOWN view of a small square of floor round
the believed weld position, in the odom frame's own axes. In that view the
floor looks the same from every side of the circle. One floor-plane
homography, `homography()`, does it.

The reference square is taken once, at lock time. Every later frame's square
is matched against it (normalised cross-correlation on a high-passed image,
so the lamp's falloff and the exposure do not matter), and the offset of the
best match is, in metres on the floor, how far the believed weld position is
from where that patch of floor actually is.

WHY THAT CORRECTS THE AIM AND NOT JUST THE ESTIMATE. The unwarp uses the same
pose, mount and gimbal read-back the aim uses. A tilt zero error, say, shifts
where the unwarp thinks each pixel lands on the floor; the match then reports
the weld shifted by exactly that much; aiming at the shifted point through
the same wrong model puts the optical axis back through the real weld. The
model errors cancel because the measurement and the command go through the
same model. That is the reason to correct a floor POINT rather than a pan and
tilt offset: the point is valid from every side of the circle, an angle
offset is not.

AND IT KEEPS THE DISTANCE. The lens is focused by hand and its sharp band at
0.65 m is 6 cm deep (f/8). A taped weld 3 cm off centres the circle 3 cm off,
and half the lap is then outside the band. The measured point re-centres the
circle (`weld_orbit.OrbitMission`), slowly.

-- WHAT IT CANNOT DO -------------------------------------------------------

  - Know WHICH thing is the weld. It locks onto whatever floor is at the
    point it is told (the believed weld, or where the operator clicks) and
    keeps THAT centred. The click is how a human says "this one".
  - Track something with no texture. A clean, evenly lit plate gives a flat
    correlation surface; `lock` refuses with a reason rather than locking
    onto noise.
  - Unwarp anything that is not on the floor plane. The bead stands a few mm
    proud of the plate, so it shifts by height x cot(elevation) along the line
    of sight, ~6 mm for 5 mm of bead at 39 deg. The reference is refreshed
    every REFRESH_DEG of viewing direction so the appearance change is
    followed; the tracked point can wander by about that parallax. A tall
    stem (the T joint) is worse; keep it out of the template by locking on
    the root of the fillet.
  - See through motion blur. A frame shot while the gimbal is moving is
    skipped by the caller (weld_orbit.GimbalLock.quiet).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import colour_fusion as CF
import weld_orbit as W

# The tracker works on the frame shrunk by this factor: 612 x 512 from the
# 2448 x 2048 sensor. At 0.65 m that is 0.28 mm a pixel, finer than the
# patch resolution below, and grey_small() makes it in ~4 ms.
DEFAULT_SCALE = 4

# The template is TMPL_FRAC of the frame's width at the lock distance and is
# resampled to TMPL_PX pixels, so the same correlation cost and the same
# relative precision hold at 0.65 m and at 1.2 m. 0.35 of a 17 cm frame is
# 6 cm of floor at 0.4 mm a pixel.
TMPL_FRAC = 0.35
TMPL_PX = 150
# Search margin each side of the template, same units: 2 cm at 0.65 m. The
# pose already carries the AMR's own motion, so between two frames the
# estimate only has to absorb what the MODEL gets wrong, which moves slowly.
MARGIN_FRAC = 0.12
# After MISSES_TO_WIDEN rejected frames in a row the margin grows by
# WIDE_FACTOR, to re-acquire after a jolt.
MISSES_TO_WIDEN = 2
WIDE_FACTOR = 2.5

# High-pass before matching: subtract a Gaussian of this many METRES of floor.
# The lamp is on the gimbal and lights the frame centre brightest; 3 mm is
# far finer than that falloff and coarser than carpet and bead ripple.
HP_SIGMA_M = 0.003

# Acceptance. A normalised correlation of 1 is a perfect match; real frames
# of the same patch, re-lit from another side, score 0.6 to 0.9 in the sim.
# MIN_MARGIN is the gap to the best match outside SUPPRESS_M of the peak: a
# seam is a line, and a line matches well all along itself, so a high peak
# with no margin is the seam sliding, not a fix.
MIN_SCORE = 0.40
MIN_MARGIN = 0.04
SUPPRESS_M = 0.004
MIN_VALID = 0.85            # of the matched window inside the frame
MIN_TEXTURE = 1.5           # high-passed grey levels rms in the template
# A fix this far from the last one is refused UNLESS the match is strong and
# unambiguous (SURE_SCORE, SURE_MARGIN). The guard only stops a weak match
# from walking the estimate off; it must not refuse the real patch. It did,
# first time round: while the AMR pivoted onto the circle the pose's own
# error moved the patch 4 cm in the odom frame, the guard refused every
# frame after that at scores of 0.87-0.93, and the lock never came back.
MAX_STEP_M = 0.03
SURE_SCORE = 0.60
SURE_MARGIN = 0.10

# The reference is re-taken from the current frame once the viewing direction
# has turned this far from the one it was taken at, and only on a fix at
# least this good. Each refresh can add the match error (a fraction of a
# 0.4 mm pixel) to the tracked point; 72 refreshes a lap is a few mm.
#
# 12 deg and 0.55 were the sim's. THE FIRST REAL LAP (2026-10-05 13:06) lost
# the lock 18 deg in: the score went 0.89, 0.77, 0.52, 0.43, 0.36 while the
# AMR moved, so by the first 12 deg the match was already under 0.55 and the
# reference was never refreshed. Real scenes are not flat textures: the
# plate stands ~1 cm proud of the carpet, the carpet has pile, the beads are
# shiny, so the appearance changes far faster with viewing direction than
# the synthetic weld did. Refresh often, on a weaker fix.
REFRESH_DEG = 5.0
REFRESH_MIN_SCORE = 0.45

# AUTOMATIC RE-ANCHORING IS OFF (None), and it was tried. After N rejected
# frames it re-took the reference at the current estimate instead of waiting
# for the old one. Measured in the sim, 3 laps each (median px off centre, %
# of shots in the sharp band):
#
#     refresh 12 deg, no re-anchor     33 / 39 / 39 px     100 / 100 / 100 %
#     refresh 12 deg, re-anchor at 5   33 / 39 / 200 px    100 / 100 / 67 %
#     refresh  5 deg, re-anchor at 5   44 / 30 /  98 px    100 / 100 / 83 %
#     refresh  5 deg, no re-anchor     44 / 30 /  32 px    100 / 100 / 100 %
#
# It fires exactly when the pose is worst (the pivot onto the circle), so it
# re-took the reference on the WRONG patch, and the circle re-centred on
# that. A lost lock now holds the AMR still; the operator re-locks by
# clicking the weld on the page (a new lock, which the mission follows).
REANCHOR_MISSES = None


# ==========================================================================
# the geometry: one floor-plane homography, both directions
# ==========================================================================

def intrinsics(shape: Sequence[int], scale: int = DEFAULT_SCALE
               ) -> Tuple[float, float, float]:
    """(f, cx, cy) for an image shrunk `scale` times from the full sensor.

    Area-averaging by `scale` maps full-resolution pixel centre c to
    (c + 0.5) / scale - 0.5. `shape` is (h, w) of the SHRUNK image and is
    only used to check the factor is the one claimed.
    """
    h, w = int(shape[0]), int(shape[1])
    if abs(w * scale - W.IMAGE_W_PX) > scale or abs(h * scale - W.IMAGE_H_PX) > scale:
        raise ValueError(f"a {w}x{h} image is not the {W.IMAGE_W_PX}x"
                         f"{W.IMAGE_H_PX} sensor shrunk {scale} times")
    return (W.F_PX / scale, (W.CX_PX + 0.5) / scale - 0.5,
            (W.CY_PX + 0.5) / scale - 0.5)


def homography(pose: Sequence[float], mount: CF.CameraMount, pan_cmd: float,
               tilt_cmd: float, plane_z: float, f: float, cx: float, cy: float
               ) -> np.ndarray:
    """H with pixel ~ H @ (X, Y, 1) for floor points (X, Y, plane_z), odom.

    Through `colour_fusion.camera_to_odom`, the ONE forward model, so the
    zeros and the lever arm are applied exactly as `weld_orbit.project`
    applies them; `tests/test_weld_orbit.py` checks the two agree.
    """
    r, t = CF.camera_to_odom(tuple(pose), mount, pan_cmd, tilt_cmd)
    rt = np.asarray(r, dtype=np.float64).T
    m = np.column_stack([rt[:, 0], rt[:, 1],
                         rt @ (np.array([0.0, 0.0, plane_z]) - np.asarray(t))])
    k = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    return k @ m


def pixel_to_floor(pose: Sequence[float], mount: CF.CameraMount,
                   pan_cmd: float, tilt_cmd: float, u: float, v: float,
                   plane_z: float, f: float, cx: float, cy: float
                   ) -> Optional[Tuple[float, float]]:
    """The floor point under pixel (u, v), or None if the ray misses it."""
    r, t = CF.camera_to_odom(tuple(pose), mount, pan_cmd, tilt_cmd)
    d = np.asarray(r) @ np.array([(u - cx) / f, (v - cy) / f, 1.0])
    if d[2] >= -1e-9:
        return None
    s = (plane_z - float(t[2])) / float(d[2])
    if s <= 0.0:
        return None
    p = np.asarray(t) + s * d
    return float(p[0]), float(p[1])


def floor_to_pixel(h: np.ndarray, xy: Sequence[float]) -> Tuple[float, float]:
    q = h @ np.array([float(xy[0]), float(xy[1]), 1.0])
    if q[2] <= 1e-12:
        return float("nan"), float("nan")
    return float(q[0] / q[2]), float(q[1] / q[2])


# ==========================================================================
# the tracker
# ==========================================================================

@dataclass
class Fix:
    """One measurement of where the locked patch of floor is."""
    t: float                       # the FRAME's time, monotonic s
    xy: Tuple[float, float]        # odom, metres
    score: float                   # normalised correlation at the peak
    margin: float                  # peak minus the best match elsewhere
    lock_id: int                   # changes on every (re)lock
    step_m: float                  # how far this fix moved the estimate
    refreshed: bool = False        # the reference was re-taken from it


class FloorTracker:
    """Locks onto a point of floor and reports where it is in every frame.

    Not thread-safe; the caller owns it from one thread.
    """

    def __init__(self, plane_z: float = 0.0, scale: int = DEFAULT_SCALE,
                 min_score: float = MIN_SCORE, min_margin: float = MIN_MARGIN):
        import cv2
        self.cv2 = cv2
        self.plane_z = float(plane_z)
        self.scale = int(scale)
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)
        self.locked = False
        self.lock_id = 0
        self.xy: Optional[Tuple[float, float]] = None
        self.res_m = 0.0004
        self.tmpl_px = TMPL_PX
        self.margin_px = 0
        self._tmpl: Optional[np.ndarray] = None
        self._tmpl_az: Optional[float] = None
        self.misses = 0
        self.fixes = 0
        self.refreshes = 0
        self.reanchors = 0
        self.last: Dict = {}             # diagnostics of the newest frame

    # -- the pieces --------------------------------------------------------

    def _size(self, slant_m: float) -> None:
        """Fix the template's floor size and resolution from the distance."""
        frame_w = 2.0 * slant_m * math.tan(math.radians(W.HALF_HFOV_DEG))
        tmpl_m = TMPL_FRAC * frame_w
        self.res_m = tmpl_m / TMPL_PX
        self.tmpl_px = TMPL_PX
        m = int(round(MARGIN_FRAC * frame_w / self.res_m))
        self.margin_px = m + (m % 2)          # keeps the zero-shift index whole

    def _rectify(self, img: np.ndarray, h: np.ndarray,
                 centre: Sequence[float], n_px: int
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """An n x n top-down square of floor round `centre`, north up, plus
        the mask of where it fell inside the frame."""
        cv2 = self.cv2
        half = 0.5 * (n_px - 1) * self.res_m
        x0, y0 = float(centre[0]) - half, float(centre[1]) + half
        # patch pixel (j, i) -> floor (x0 + j res, y0 - i res) -> image
        f = np.array([[self.res_m, 0.0, x0], [0.0, -self.res_m, y0],
                      [0.0, 0.0, 1.0]])
        m = h @ f
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        patch = cv2.warpPerspective(img, m, (n_px, n_px), flags=flags,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=0)
        ones = np.full(img.shape[:2], 255, np.uint8)
        valid = cv2.warpPerspective(ones, m, (n_px, n_px),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=0) > 0
        return patch, valid

    def _highpass(self, patch: np.ndarray, valid: np.ndarray) -> np.ndarray:
        cv2 = self.cv2
        p = patch.astype(np.float32)
        if valid.any():
            p[~valid] = float(p[valid].mean())
        sig = max(1.0, HP_SIGMA_M / self.res_m)
        hp = p - cv2.GaussianBlur(p, (0, 0), sig)
        # Edges of the frame would read as a strong step after the fill;
        # zero a border of one sigma inside the invalid region.
        if not valid.all():
            k = int(2 * math.ceil(sig) + 1)
            inner = cv2.erode(valid.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            hp[~inner] = 0.0
        return hp

    def _view_az(self, pose, mount, pan, tilt, xy) -> float:
        _r, t = CF.camera_to_odom(tuple(pose), mount, pan, tilt)
        return math.atan2(float(t[1]) - xy[1], float(t[0]) - xy[0])

    def _slant(self, pose, mount, pan, tilt, xy) -> float:
        _r, t = CF.camera_to_odom(tuple(pose), mount, pan, tilt)
        return float(np.linalg.norm(np.array([xy[0], xy[1], self.plane_z]) - t))

    # -- lock --------------------------------------------------------------

    def lock(self, img: np.ndarray, pose, mount: CF.CameraMount, pan: float,
             tilt: float, xy: Sequence[float]) -> Tuple[bool, str]:
        """Take the reference: the floor round `xy` in this frame."""
        f, cx, cy = intrinsics(img.shape, self.scale)
        h = homography(pose, mount, pan, tilt, self.plane_z, f, cx, cy)
        u, v = floor_to_pixel(h, xy)
        hh, ww = img.shape[:2]
        if not (0 <= u < ww and 0 <= v < hh):
            return False, (f"the lock point is outside the picture (pixel "
                           f"{u * self.scale:.0f}, {v * self.scale:.0f} of "
                           f"{W.IMAGE_W_PX}x{W.IMAGE_H_PX})")
        self._size(self._slant(pose, mount, pan, tilt, xy))
        patch, valid = self._rectify(img, h, xy, self.tmpl_px)
        if valid.mean() < 0.95:
            return False, (f"only {100 * valid.mean():.0f}% of the patch round "
                           f"the lock point is in the picture; centre it first")
        hp = self._highpass(patch, valid)
        tex = float(hp[valid].std())
        if tex < MIN_TEXTURE:
            return False, (f"nothing to track at the lock point (texture "
                           f"{tex:.2f} grey levels rms, need {MIN_TEXTURE}). "
                           f"Is the light on, the lens focused, the exposure "
                           f"right?")
        self._tmpl = hp
        self._tmpl_az = self._view_az(pose, mount, pan, tilt, xy)
        self.xy = (float(xy[0]), float(xy[1]))
        self.locked = True
        self.lock_id += 1
        self.misses = 0
        self.last = {"locked": True, "texture": tex, "lock_id": self.lock_id}
        return True, f"locked, texture {tex:.1f}"

    def lock_at_pixel(self, img: np.ndarray, pose, mount: CF.CameraMount,
                      pan: float, tilt: float, u_full: float, v_full: float
                      ) -> Tuple[bool, str]:
        """Lock onto whatever is under FULL-RESOLUTION pixel (u, v): the
        operator's click."""
        f, cx, cy = intrinsics(img.shape, self.scale)
        xy = pixel_to_floor(pose, mount, pan, tilt,
                            (u_full + 0.5) / self.scale - 0.5,
                            (v_full + 0.5) / self.scale - 0.5,
                            self.plane_z, f, cx, cy)
        if xy is None:
            return False, "that pixel does not look at the floor"
        return self.lock(img, pose, mount, pan, tilt, xy)

    def unlock(self) -> None:
        self.locked = False
        self._tmpl = None

    # -- every frame -------------------------------------------------------

    def update(self, img: np.ndarray, pose, mount: CF.CameraMount, pan: float,
               tilt: float, t: float) -> Optional[Fix]:
        """Match this frame against the reference. A Fix, or None with the
        reason in `self.last`."""
        if not self.locked or self._tmpl is None or self.xy is None:
            self.last = {"locked": False, "reason": "not locked"}
            return None
        cv2 = self.cv2
        f, cx, cy = intrinsics(img.shape, self.scale)
        h = homography(pose, mount, pan, tilt, self.plane_z, f, cx, cy)
        margin = self.margin_px
        if self.misses >= MISSES_TO_WIDEN:
            margin = int(round(margin * WIDE_FACTOR))
            margin += margin % 2
        n = self.tmpl_px + 2 * margin
        patch, valid = self._rectify(img, h, self.xy, n)
        hp = self._highpass(patch, valid)
        res = cv2.matchTemplate(hp, self._tmpl, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _mn, p1, _ml, (mx, my) = cv2.minMaxLoc(res)
        # Second best outside SUPPRESS_M: the seam-slides-along-itself test.
        r_s = max(2, int(round(SUPPRESS_M / self.res_m)))
        sup = res.copy()
        y0, y1 = max(0, my - r_s), min(res.shape[0], my + r_s + 1)
        x0, x1 = max(0, mx - r_s), min(res.shape[1], mx + r_s + 1)
        sup[y0:y1, x0:x1] = -1.0
        p2 = float(sup.max()) if sup.size else -1.0
        # How much of the matched window was really in the picture.
        tp = self.tmpl_px
        vfrac = float(valid[my:my + tp, mx:mx + tp].mean())
        dx, dy = _subpix(res, mx, my)
        shift_j = (mx + dx) - margin
        shift_i = (my + dy) - margin
        new = (self.xy[0] + shift_j * self.res_m,
               self.xy[1] - shift_i * self.res_m)
        step = math.hypot(new[0] - self.xy[0], new[1] - self.xy[1])
        diag = {"locked": True, "score": float(p1), "margin": float(p1 - p2),
                "valid": vfrac, "step_m": step, "search_px": n,
                "lock_id": self.lock_id}
        reason = None
        if p1 < self.min_score:
            reason = f"weak match {p1:.2f}"
        elif p1 - p2 < self.min_margin:
            reason = f"ambiguous match (margin {p1 - p2:.3f})"
        elif vfrac < MIN_VALID:
            reason = f"match runs off the picture ({100 * vfrac:.0f}% in)"
        elif step > MAX_STEP_M and not (p1 >= SURE_SCORE
                                         and p1 - p2 >= SURE_MARGIN):
            reason = f"jump of {100 * step:.1f} cm on a weak match"
        elif mx in (0, res.shape[1] - 1) or my in (0, res.shape[0] - 1):
            reason = "match at the edge of the search"
        if reason is not None:
            self.misses += 1
            diag["reason"] = reason
            if REANCHOR_MISSES and self.misses >= REANCHOR_MISSES:
                tpatch, tvalid = self._rectify(img, h, self.xy, self.tmpl_px)
                if tvalid.mean() >= 0.95:
                    hp_new = self._highpass(tpatch, tvalid)
                    if float(hp_new[tvalid].std()) >= MIN_TEXTURE:
                        self._tmpl = hp_new
                        self._tmpl_az = self._view_az(pose, mount, pan, tilt,
                                                      self.xy)
                        self.reanchors += 1
                        self.misses = 0
                        diag["reanchored"] = True
            self.last = diag
            return None
        self.misses = 0
        self.xy = new
        self.fixes += 1
        refreshed = False
        az = self._view_az(pose, mount, pan, tilt, new)
        if (p1 >= REFRESH_MIN_SCORE and self._tmpl_az is not None
                and abs(W.wrap(az - self._tmpl_az)) > math.radians(REFRESH_DEG)):
            tpatch, tvalid = self._rectify(img, h, new, self.tmpl_px)
            if tvalid.mean() >= 0.95:
                self._tmpl = self._highpass(tpatch, tvalid)
                self._tmpl_az = az
                self.refreshes += 1
                refreshed = True
        diag["refreshed"] = refreshed
        self.last = diag
        return Fix(t=float(t), xy=new, score=float(p1), margin=float(p1 - p2),
                   lock_id=self.lock_id, step_m=step, refreshed=refreshed)


def _subpix(res: np.ndarray, x: int, y: int) -> Tuple[float, float]:
    """Parabola through the peak and its neighbours, each axis alone."""
    dx = dy = 0.0
    if 0 < x < res.shape[1] - 1:
        a, b, c = float(res[y, x - 1]), float(res[y, x]), float(res[y, x + 1])
        den = a - 2.0 * b + c
        if den < 0.0:
            dx = max(-0.5, min(0.5, 0.5 * (a - c) / den))
    if 0 < y < res.shape[0] - 1:
        a, b, c = float(res[y - 1, x]), float(res[y, x]), float(res[y + 1, x])
        den = a - 2.0 * b + c
        if den < 0.0:
            dy = max(-0.5, min(0.5, 0.5 * (a - c) / den))
    return dx, dy


# ==========================================================================
# the MARKER lock: a printed ArUco tag beside the weld
# ==========================================================================

ARUCO_DICT = "DICT_4X4_50"      # the boresight's dictionary (weld_orbit_run)
# A marker that moves this far between two frames is a misread, not motion.
MARKER_MAX_STEP_M = 0.05
# The gimbal keeps the WELD centred, so going round the weld the marker swings
# round the middle of the picture at its distance from the weld, and it must
# stay whole in the picture the whole way. The narrow direction is ACROSS the
# picture: half its width at the weld, 0.722 m x tan(7.64 deg) = 9.7 cm. At a
# stop the weld may sit up to the 1.75 deg shot gate off centre, 2.2 cm, so
# the marker's far edge (white border included) must be inside 9.7 - 2.2.
# 2026-10-06: a 4.5 cm marker on the plate's corner, clicks 8.4 to 13.5 cm
# from it, would have left the picture for a third of the lap.
MARKER_EDGE_SLACK_M = 0.022
# Markers that disagree with the median of all visible markers by more than
# this are left out of the fix (a misread, or one knocked since the lock).
MARKER_AGREE_M = 0.02
# After a second or more with no marker in view the next sighting may move the
# estimate by more than a frame-to-frame step: the AMR drove on its odometry.
MARKER_REACQUIRE_STEP_M = 0.15
# The mission drives on the last weld position through a stretch this long
# with no marker in view (weld_orbit.MissionConfig.vision_coast_deg).
MARKER_COAST_OK_DEG = 60.0

# THE MARKER FRAME (Pranav, 2026-10-06: "place the weld under a sheet that is
# surrounded with the markers"). An A4 sheet with a window cut for the 13 x
# 14.5 cm coupon and 16 SMALL markers round it, laid flat on the floor with
# the coupon in the window. Small and many because the picture is only 9.7 cm
# either side of the weld across: a 2 cm marker (1.75 cm with its border and
# corner) is whole in the picture while r |sin(b - los)| <= 7.5 - 1.75 cm,
# so the side markers (r 8.5-9.3 cm) are in view within about 40 deg of the
# line of sight, near side and far side, and with 16 round the window
# several always are. weld_orbit_run.py --print-marker-frame prints this
# exact layout, and tests/test_weld_lock.py drives a lap on it.
# Markers seen together at the click that make a FRAME rather than a few
# loose tags (see _coverage_warning).
MARKER_FRAME_MIN = 3
FRAME_WINDOW_M = (0.140, 0.155)     # the cut-out: the coupon plus 5 mm a side
FRAME_MARKER_M = 0.020              # black square
FRAME_INSET_M = 0.015               # window edge to a marker's CENTRE
FRAME_FLOOR_Z_M = 0.0               # it lies on the floor, the weld 1 cm up


def marker_frame_layout() -> List[Tuple[int, Tuple[float, float], float]]:
    """[(aruco id, (dx, dy) of its centre from the window's centre, side)]
    in metres, x to the sheet's right and y up it: 5 markers along the top
    and the bottom (corners included), 3 between the corners down each side,
    ids clockwise from the top left."""
    hx = 0.5 * FRAME_WINDOW_M[0] + FRAME_INSET_M
    hy = 0.5 * FRAME_WINDOW_M[1] + FRAME_INSET_M
    pts = [(-hx + i * hx / 2.0, hy) for i in range(5)]              # top
    pts += [(hx, hy - (i + 1) * hy / 2.0) for i in range(3)]        # right
    pts += [(hx - i * hx / 2.0, -hy) for i in range(5)]             # bottom
    pts += [(-hx, -hy + (i + 1) * hy / 2.0) for i in range(3)]      # left
    return [(k, (round(x, 5), round(y, 5)), FRAME_MARKER_M)
            for k, (x, y) in enumerate(pts)]


def marker_centre(c: np.ndarray) -> Tuple[float, float]:
    """The PROJECTIVE centre of a marker: where its diagonals cross. The
    mean of the four corners is not it under perspective, and at this
    camera's 30-40 deg the difference is a millimetre or two."""
    p0, p1, p2, p3 = (np.asarray(c[i], dtype=np.float64) for i in range(4))
    d1, d2 = p2 - p0, p3 - p1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        m = np.asarray(c, dtype=np.float64).mean(axis=0)
        return float(m[0]), float(m[1])
    s = ((p1[0] - p0[0]) * d2[1] - (p1[1] - p0[1]) * d2[0]) / den
    q = p0 + s * d1
    return float(q[0]), float(q[1])


class MarkerTracker:
    """Locks onto printed ArUco markers placed round the weld.

    Pranav, 2026-10-05: "I can include something around it to keep it on
    track that it can lock onto without any problem." A marker is found from
    any side, in any light, and is never confused with anything else (it
    has an id). At lock time the weld (the operator's click) and EVERY
    marker in the picture are placed on the floor through the same pose and
    gimbal angle, and each marker's difference to the weld is kept. Every
    frame after: find the markers, place each the same way, add its
    difference: each one says where the weld is, and the agreeing ones are
    averaged into the fix.

    MORE THAN ONE, because one does not stay in the picture (2026-10-06):
    the gimbal keeps the WELD centred, so going round it a marker swings
    round the middle of the picture at its distance from the weld, and the
    picture is only 9.7 cm either side of the weld across. A long weld
    leaves no room for a marker that close. Markers at the plate's corners
    take turns: whichever are in view carry the lock. A marker that comes
    into view later is registered against the ones locked in the same frame.

    Put the markers ON THE PLATE (the same height as the weld): `plane_z` is
    used for both. A marker on the floor 1 cm below would wobble the weld
    estimate by ~1.5 cm round the lap through parallax.

    Same interface as FloorTracker, so the mission and the runner do not
    care which one is locked.
    """

    def __init__(self, plane_z: float = 0.0, scale: int = DEFAULT_SCALE,
                 marker_z: Optional[float] = None):
        import cv2
        self.cv2 = cv2
        self.plane_z = float(plane_z)
        # The markers' own height. None = the weld's (markers on the plate).
        # A frame on the floor round a 1 cm coupon is 1 cm lower, and placing
        # it on the weld's plane would wobble the weld ~1.5 cm round the lap.
        self.marker_z = self.plane_z if marker_z is None else float(marker_z)
        self.scale = int(scale)
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, prm)
        self.locked = False
        self.lock_id = 0
        self.marker_id: Optional[int] = None      # the one nearest the weld
        self.offsets: Dict[int, Tuple[float, float]] = {}   # weld - marker
        self.sides: Dict[int, float] = {}         # each marker's printed size
        self.offset = (0.0, 0.0)                  # marker_id's, kept for logs
        self.xy: Optional[Tuple[float, float]] = None
        self.marker_px: Optional[Tuple[float, float]] = None
        self.seen_ids: List[int] = []
        self.last_fix_t: Optional[float] = None
        self.misses = 0
        self.fixes = 0
        self.refreshes = 0
        self.reanchors = 0
        self.last: Dict = {}
        self.warn = ""

    def detect(self, img: np.ndarray):
        """[(id, (u, v) projective centre in this image's pixels, corners)]"""
        corners, ids, _rej = self.det.detectMarkers(img)
        if ids is None:
            return []
        return [(int(i), marker_centre(c.reshape(-1, 2)), c.reshape(-1, 2))
                for i, c in zip(ids.ravel(), corners)]

    def _marker_xy(self, img, found, pose, mount, pan, tilt):
        f, cx, cy = intrinsics(img.shape, self.scale)
        return pixel_to_floor(pose, mount, pan, tilt, found[1][0], found[1][1],
                              self.marker_z, f, cx, cy)

    def _side(self, img, found, pose, mount, pan, tilt) -> Optional[float]:
        f, cx, cy = intrinsics(img.shape, self.scale)
        pts = [pixel_to_floor(pose, mount, pan, tilt, float(u), float(v),
                              self.marker_z, f, cx, cy) for u, v in found[2]]
        if any(p is None for p in pts):
            return None
        pts = np.asarray(pts, dtype=np.float64)
        return float(np.mean(np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)))

    def lock(self, img: np.ndarray, pose, mount: CF.CameraMount, pan: float,
             tilt: float, xy: Sequence[float]) -> Tuple[bool, str]:
        found = self.detect(img)
        if not found:
            return False, ("no ArUco marker in the picture (print some with "
                           "weld_orbit_run.py --print-markers and tape them on "
                           "the plate round the weld)")
        offsets: Dict[int, Tuple[float, float]] = {}
        sides: Dict[int, float] = {}
        for m in found:
            mxy = self._marker_xy(img, m, pose, mount, pan, tilt)
            if mxy is None:
                continue
            offsets[m[0]] = (float(xy[0]) - mxy[0], float(xy[1]) - mxy[1])
            sd = self._side(img, m, pose, mount, pan, tilt)
            if sd is not None:
                sides[m[0]] = sd
        if not offsets:
            return False, "the markers are not on the floor plane"
        self.offsets, self.sides = offsets, sides
        self.marker_id = min(offsets, key=lambda k: math.hypot(*offsets[k]))
        self.offset = offsets[self.marker_id]
        self.marker_px = next(m[1] for m in found if m[0] == self.marker_id)
        self.xy = (float(xy[0]), float(xy[1]))
        self.locked = True
        self.lock_id += 1
        self.misses = 0
        self.last_fix_t = None
        self.seen_ids = sorted(offsets)
        self.warn = self._coverage_warning(img, pose, mount, pan, tilt, xy)
        dists = ", ".join(f"{k}: {100 * math.hypot(*offsets[k]):.1f} cm"
                          for k in sorted(offsets))
        self.last = {"locked": True, "marker": self.marker_id,
                     "markers": sorted(offsets), "lock_id": self.lock_id,
                     "offset_m": math.hypot(*self.offset), "warn": self.warn}
        return True, (f"locked on {len(offsets)} marker"
                      f"{'s' if len(offsets) > 1 else ''} ({dists} from the "
                      f"weld)" + (f". {self.warn}" if self.warn else ""))

    def _coverage_warning(self, img, pose, mount, pan, tilt, xy) -> str:
        """'' if, from every side of the circle, some registered marker stays
        whole in the picture, else how big the blind stretch is.

        Going round, the line of sight to the weld turns through 360 deg. A
        marker r from the weld at bearing b is whole in the picture while its
        offset ACROSS the picture, r |sin(b - los)|, plus its own half
        diagonal and white border, fits inside the picture's half width at
        the weld less MARKER_EDGE_SLACK_M. Along the line of sight the
        picture is about 1.5x longer on the floor, so across is what binds.
        """
        f, cx, cy = intrinsics(img.shape, self.scale)
        h = homography(pose, mount, pan, tilt, self.plane_z, f, cx, cy)
        _wu, wv = floor_to_pixel(h, xy)
        w = img.shape[1]
        a = pixel_to_floor(pose, mount, pan, tilt, -0.5, wv, self.plane_z, f, cx, cy)
        b = pixel_to_floor(pose, mount, pan, tilt, w - 0.5, wv, self.plane_z,
                           f, cx, cy)
        if a is None or b is None or not self.offsets:
            return ""
        allowed = 0.5 * math.hypot(b[0] - a[0], b[1] - a[1]) - MARKER_EDGE_SLACK_M
        los = np.radians(np.arange(0.0, 360.0, 1.0))
        seen = np.zeros(los.size, dtype=bool)
        for k, (ox, oy) in self.offsets.items():
            r = math.hypot(ox, oy)
            bearing = math.atan2(-oy, -ox)        # marker as seen from the weld
            side = self.sides.get(k, 0.03)
            extent = side / math.sqrt(2.0) + side / 6.0
            seen |= r * np.abs(np.sin(bearing - los)) + extent <= allowed
        if seen.all():
            return ""
        blind = ~seen
        run = best = 0
        for v in np.concatenate([blind, blind]):   # wraps round
            run = run + 1 if v else 0
            best = max(best, run)
        best = min(best, los.size)
        frac = 100.0 * blind.mean()
        if len(self.offsets) >= MARKER_FRAME_MIN:
            # A FRAME of markers (several in view at once): the ones not in
            # view at the click are registered as they come round, beside
            # ones already locked, so the gaps above close on the way. The
            # simulated lap on weld_lock.marker_frame_layout() starts with 6
            # of 16 and ends with all 16 registered and 12 of 12 stations.
            return (f"{len(self.offsets)} markers locked; the rest are added "
                    f"as they come into view")
        if best <= MARKER_COAST_OK_DEG:
            return (f"note: no marker is in the picture for {frac:.0f}% of the "
                    f"way round, longest stretch {best} deg; the AMR drives "
                    f"through stretches up to {MARKER_COAST_OK_DEG:.0f} deg on "
                    f"its last weld position")
        return (f"TOO FEW MARKERS IN VIEW: for {frac:.0f}% of the way round no "
                f"marker is in the picture, longest stretch {best} deg. Add "
                f"markers so they sit on more sides of the weld (the picture "
                f"keeps {100 * allowed:.1f} cm either side of it).")

    def lock_at_pixel(self, img: np.ndarray, pose, mount: CF.CameraMount,
                      pan: float, tilt: float, u_full: float, v_full: float
                      ) -> Tuple[bool, str]:
        f, cx, cy = intrinsics(img.shape, self.scale)
        xy = pixel_to_floor(pose, mount, pan, tilt,
                            (u_full + 0.5) / self.scale - 0.5,
                            (v_full + 0.5) / self.scale - 0.5,
                            self.plane_z, f, cx, cy)
        if xy is None:
            return False, "that pixel does not look at the floor"
        return self.lock(img, pose, mount, pan, tilt, xy)

    def unlock(self) -> None:
        self.locked = False

    def update(self, img: np.ndarray, pose, mount: CF.CameraMount, pan: float,
               tilt: float, t: float) -> Optional[Fix]:
        if not self.locked or self.xy is None:
            self.last = {"locked": False, "reason": "not locked"}
            return None
        found = self.detect(img)
        votes = []          # (id, weld it implies, marker xy, marker px)
        fresh = []          # (id, marker xy, detection) not yet registered
        for m in found:
            mxy = self._marker_xy(img, m, pose, mount, pan, tilt)
            if mxy is None:
                continue
            if m[0] in self.offsets:
                o = self.offsets[m[0]]
                votes.append((m[0], (mxy[0] + o[0], mxy[1] + o[1]), mxy, m[1]))
            else:
                fresh.append((m[0], mxy, m))
        if not votes:
            self.misses += 1
            self.last = {"locked": True, "marker": self.marker_id,
                         "reason": ("no locked marker in the picture (locked: "
                                    + ", ".join(str(k) for k in sorted(self.offsets))
                                    + ")")}
            return None
        med = (float(np.median([v[1][0] for v in votes])),
               float(np.median([v[1][1] for v in votes])))
        good = [v for v in votes if math.hypot(v[1][0] - med[0],
                                               v[1][1] - med[1]) <= MARKER_AGREE_M]
        if not good:
            good = votes
        new = (float(np.mean([v[1][0] for v in good])),
               float(np.mean([v[1][1] for v in good])))
        step = math.hypot(new[0] - self.xy[0], new[1] - self.xy[1])
        # After a gap with no marker the AMR has driven on its estimate, and
        # the next sighting may correct it by more than a frame-to-frame step.
        gap = (float(t) - self.last_fix_t) if self.last_fix_t is not None else 0.0
        limit = MARKER_MAX_STEP_M if gap < 1.0 else MARKER_REACQUIRE_STEP_M
        if step > limit:
            self.misses += 1
            self.last = {"locked": True, "marker": self.marker_id,
                         "reason": f"markers jumped {100 * step:.1f} cm"}
            return None
        # Register a marker seen for the first time against the ones that
        # agree in this very frame, never against a remembered estimate.
        for k, mxy, m in fresh:
            self.offsets[k] = (new[0] - mxy[0], new[1] - mxy[1])
            sd = self._side(img, m, pose, mount, pan, tilt)
            if sd is not None:
                self.sides[k] = sd
        self.misses = 0
        self.xy = new
        self.last_fix_t = float(t)
        self.fixes += 1
        self.marker_px = good[0][3]
        self.marker_id = good[0][0]
        self.seen_ids = sorted(v[0] for v in good)
        self.last = {"locked": True, "marker": self.marker_id,
                     "markers": self.seen_ids, "score": 1.0, "margin": 1.0,
                     "step_m": step, "lock_id": self.lock_id}
        return Fix(t=float(t), xy=new, score=1.0, margin=1.0,
                   lock_id=self.lock_id, step_m=step)
