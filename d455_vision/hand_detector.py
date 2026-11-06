"""hand_detector.py - MediaPipe's hand landmarker, returning `hand_signs.Hand`s.

The only file here that knows MediaPipe exists. `hand_signs.py` is written
against 21 points and nothing else, so the detector can be swapped (an ONNX
hand model for the robot, say) without touching a rule or a test.

THE MODEL is `models/hand_landmarker.task`, not in git, from Google's model
store, downloaded 2026-11-05:

    curl -L -o models/hand_landmarker.task \\
      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

sha256 fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1.

VIDEO MODE, so MediaPipe tracks a hand from frame to frame instead of
searching the whole picture every time. It demands strictly increasing
timestamps; two frames in the same millisecond get the second one bumped by
1 ms rather than an exception.

HANDEDNESS IS NOT USED. MediaPipe labels left and right on the assumption
that the picture is mirrored like a selfie, and the D455's is not; no rule
needs it, so it is not reported rather than reported backwards.

CLOSE-UPS AROUND THE WRISTS. MediaPipe finds a hand by first shrinking the
whole picture to 192x192 and looking for a palm in that. At 1 m an adult palm
is about 60 px across in the D455's 1280x800 picture, about 9 px once shrunk,
which is too small to find reliably; this is why a hand held perfectly still
at arm's length can come and go. MediaPipe's own Holistic pipeline answers it
the same way this does: where the BODY model has a wrist, cut out a square
around it, enlarge it to CROP_PX, and look for the hand in that instead.
`wrist_box` is the geometry and is pure; `detect_in_boxes` runs it.

FOR THE ROBOT. The repo turned MediaPipe down for the JETSON (`gesture_detector.py`
header: "a dependency swamp on JetPack"). The camera is planned for the
Raspberry Pi (REALSENSE_PLAN 16), where MediaPipe installs from pip; that
has not been tried. On this Mac it pulls in opencv-contrib-python, which
must REPLACE opencv-python, never sit beside it: both install `cv2`.
"""

from __future__ import annotations

import os

import numpy as np

from hand_signs import Hand, N_HAND_POINTS

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "hand_landmarker.task")

# MediaPipe's own defaults (0.5 each). Not tuned: a missed hand costs a close
# sign, a false hand costs nothing because hand_signs refuses unclear fingers.
MIN_DETECTION = 0.5
MIN_PRESENCE = 0.5
MIN_TRACKING = 0.5


# The close-up. ASSUMED proportions, not measured: an adult hand, wrist to
# fingertip, is about 0.7 of the forearm (elbow to wrist), so a square 1.4
# forearms wide whose centre sits 0.35 forearms beyond the wrist, along the
# forearm, holds the whole hand with its fingers spread and a margin for the
# wrist keypoint being a few pixels off. Without a confident elbow, a square
# of 0.9 shoulder widths centred on the wrist does the same job less tightly.
CROP_FOREARMS = 1.4
CROP_AHEAD = 0.35
CROP_SHOULDERS = 0.9
CROP_MIN_SIDE_PX = 48       # below this there is no hand to find anyway
CROP_PX = 256               # every close-up is resized to this square


class HandDetectorError(RuntimeError):
    pass


def wrist_box(wrist, elbow=None, shoulder_px=None):
    """(x0, y0, side) of the square close-up for one wrist, in frame pixels,
    or None when there is nothing to size it by. The box may run off the
    frame; `detect_in_boxes` pads with black rather than shifting it, so the
    hand stays where the geometry put it."""
    w = np.asarray(wrist, dtype=np.float64)
    if elbow is not None:
        fore = w - np.asarray(elbow, dtype=np.float64)
        fl = float(np.linalg.norm(fore))
        if fl >= 1.0:
            c = w + CROP_AHEAD * fore
            side = max(CROP_FOREARMS * fl, CROP_MIN_SIDE_PX)
            return float(c[0] - side / 2), float(c[1] - side / 2), float(side)
    if shoulder_px is not None and np.isfinite(shoulder_px) and shoulder_px > 0:
        side = max(CROP_SHOULDERS * float(shoulder_px), CROP_MIN_SIDE_PX)
        return float(w[0] - side / 2), float(w[1] - side / 2), float(side)
    return None


def cut_square(rgb, box):
    """The box's pixels resized to CROP_PX, black where it runs off the frame."""
    import cv2
    x0, y0, side = box
    h, w = rgb.shape[:2]
    xi, yi, si = int(round(x0)), int(round(y0)), max(1, int(round(side)))
    out = np.zeros((si, si, 3), dtype=rgb.dtype)
    fx0, fy0 = max(0, xi), max(0, yi)
    fx1, fy1 = min(w, xi + si), min(h, yi + si)
    if fx1 > fx0 and fy1 > fy0:
        out[fy0 - yi:fy1 - yi, fx0 - xi:fx1 - xi] = rgb[fy0:fy1, fx0:fx1]
    return cv2.resize(out, (CROP_PX, CROP_PX), interpolation=cv2.INTER_LINEAR), (xi, yi, si)


def uncrop(xy_crop, placed):
    """Close-up pixels back to frame pixels."""
    xi, yi, si = placed
    return np.asarray(xy_crop, dtype=np.float64) * (si / CROP_PX) + np.array([xi, yi], dtype=np.float64)


class HandDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL, num_hands: int = 2):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:
            raise HandDetectorError(
                f"mediapipe is not installed ({e}). In d455_vision: "
                f".venv/bin/pip uninstall -y opencv-python && .venv/bin/pip install mediapipe") from e
        if not os.path.exists(model_path):
            raise HandDetectorError(
                f"no hand model at {model_path}. Download it with the curl line in "
                f"hand_detector.py's header.")
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=MIN_DETECTION,
            min_hand_presence_confidence=MIN_PRESENCE,
            min_tracking_confidence=MIN_TRACKING)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ms = -1
        # A second landmarker for close-ups, in IMAGE mode: each close-up is a
        # different window, so there is no frame-to-frame track to keep.
        self._lm_crop = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=MIN_DETECTION,
            min_hand_presence_confidence=MIN_PRESENCE))

    def _hands_from(self, res, to_frame):
        hands = []
        for i, lms in enumerate(res.hand_landmarks or []):
            if len(lms) != N_HAND_POINTS:
                continue
            xy = to_frame(np.array([[p.x, p.y] for p in lms], dtype=np.float64))
            world = None
            if res.hand_world_landmarks and i < len(res.hand_world_landmarks):
                world = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[i]],
                                 dtype=np.float64)
            score = float("nan")
            if res.handedness and i < len(res.handedness) and res.handedness[i]:
                score = float(res.handedness[i][0].score)
            hands.append(Hand(image_xy=xy, world_xyz=world, score=score))
        return hands

    def detect_in_boxes(self, rgb: np.ndarray, boxes):
        """At most one hand per close-up box, in FRAME pixels."""
        found = []
        for box in boxes:
            crop, placed = cut_square(rgb, box)
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(crop))
            res = self._lm_crop.detect(img)
            found += self._hands_from(res, lambda n: uncrop(n * CROP_PX, placed))
        return found

    def detect(self, rgb: np.ndarray, t_s: float):
        """Every hand in an RGB frame, as `Hand`s in that frame's pixels."""
        ms = int(t_s * 1000.0)
        if ms <= self._last_ms:
            ms = self._last_ms + 1
        self._last_ms = ms
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(img, ms)
        h, w = rgb.shape[:2]
        return self._hands_from(res, lambda n: n * np.array([w, h], dtype=np.float64))

    def close(self):
        for lm in (self._lm, self._lm_crop):
            try:
                lm.close()
            except Exception:
                pass


__all__ = ["CROP_PX", "DEFAULT_MODEL", "HandDetector", "HandDetectorError",
           "cut_square", "uncrop", "wrist_box"]
