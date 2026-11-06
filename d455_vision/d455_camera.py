"""d455_camera.py - open the D455's colour stream on a Mac, as a plain webcam.

Shared by check_camera.py and live_gestures.py so the two cannot disagree
about which camera is the D455. No root and no SDK: macOS lists the D455's
RGB sensor as an ordinary webcam, and AVFoundation through OpenCV reads it.
Depth is the SDK's job and lives in check_camera.py.

THE D455 IS FOUND BY WHAT IT DOES, NOT BY A LIST ORDER. ffmpeg and OpenCV
number the same macOS cameras differently: on this Mac 2026-11-05 ffmpeg
said [1] for the D455 and OpenCV's 1 was the FaceTime camera, and the first
version of the check passed on the wrong camera because of it. So every
camera is asked for 1280x800, the D455 colour sensor's full size, and the
one that actually delivers it is the D455. The FaceTime camera stayed at
1920x1080 and the iPhone gave 1280x720.

A JUST-OPENED AVFOUNDATION CAMERA returns False for a while instead of
blocking, so callers wait for a real first frame with `wait_first_frame`
rather than counting reads; counting reads failed on the first try here.

MACOS ATTACHES TO ONE HALF OF THE CAMERA, AND NOT ALWAYS THE SAME HALF. The
D455 is two cameras on one plug: colour, and the infrared stereo pair that
makes depth. Through the dock at 17:05 macOS listed "... 455  RGB"; after it
moved ports at 17:38 it listed "... 455  Depth", offered 1280x720, 848x480 and
640x480, and the picture was the infrared projector's dot pattern in false
colour. Nothing in software picks the half. So there is a second route,
`SdkColour`: Intel's SDK reads the colour sensor directly whatever macOS
attached to, at the cost of root on macOS.

>>> THAT SECOND ROUTE CRASHES ON THIS MAC (macOS 26, Apple Silicon). <<<
Under sudo, on USB 3 and on USB 2, pyrealsense2-macosx 2.56.5 found the
camera and then died with a segmentation fault on `devs[0]`, the line that
opens it, in both check_camera.py and here (2026-11-05 20:17). It matches
librealsense issue 14302: a D455 on Apple Silicon crashing in the SDK's HID
(IMU) set-up, with or without root, on 2.56.5 and 2.57.3. It is kept for
the robot's Linux side and for a fixed release; on this Mac, colour comes
from the webcam route only, and depth is not available.
"""

from __future__ import annotations

import os
import re
import subprocess
import time

import cv2
import numpy as np

# The AVFoundation backend prints a warning for every empty camera slot it is
# asked about; the probe below asks on purpose, so only errors are shown.
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

D455_RGB_NATIVE = (1280, 800)   # full sensor; no Mac or iPhone camera offers 16:10
MAX_WEBCAM_INDEX = 6
FIRST_FRAME_TIMEOUT_S = 5.0
FFMPEG_CANDIDATES = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "ffmpeg")
SDK_COLOUR_PREFER = ((1280, 800), (1280, 720), (848, 480), (640, 480))   # best first
SDK_MAX_FPS = 30
SDK_MIN_GOOD_FPS = 15
SDK_FRAME_TIMEOUT_MS = 5000
SDK_HINT = "sudo .venv/bin/python live_gestures.py --source sdk"


class CameraError(RuntimeError):
    """Raised with a message that says what to do, not just what failed."""


PERMISSION_HELP = ("macOS refused the camera. System Settings > Privacy & Security > "
                   "Camera: turn on the app you ran this from (Terminal, iTerm or "
                   "VS Code), then quit that app fully and open it again.")


def macos_lists_realsense():
    """The name macOS gives the D455's colour camera, via ffmpeg, or None.
    Says whether macOS sees it at all; NEVER used for the index."""
    for ff in FFMPEG_CANDIDATES:
        try:
            out = subprocess.run(
                [ff, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                capture_output=True, text=True, timeout=10).stderr
        except (OSError, subprocess.TimeoutExpired):
            continue
        video = out.split("audio devices")[0]   # the audio list reuses [n]
        for m in re.finditer(r"\[\d+\] (.+)", video):
            if "RealSense" in m.group(1):
                return m.group(1).strip()
        return None
    return None


def open_at(idx: int, size=D455_RGB_NATIVE):
    """An opened capture asking for `size`, or None if macOS will not open it."""
    cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return None
    if size:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    return cap


def wait_first_frame(cap, timeout_s: float = FIRST_FRAME_TIMEOUT_S):
    """The first real frame, or None after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, f = cap.read()
        if ok:
            return f
        time.sleep(0.02)
    return None


def find_d455_index():
    """Every OpenCV index that delivers 1280x800 when asked. Exactly one is
    expected; the caller decides what zero or several mean."""
    hits = []
    for idx in range(MAX_WEBCAM_INDEX):
        cap = open_at(idx, D455_RGB_NATIVE)
        if cap is None:
            break           # slots are numbered without gaps, so the first empty one is the end
        shape = None
        for _ in range(5):
            ok, f = cap.read()
            if ok:
                shape = (f.shape[1], f.shape[0])
        cap.release()
        if shape == D455_RGB_NATIVE:
            hits.append(idx)
    return hits


def open_d455(index=None, size=D455_RGB_NATIVE):
    """(capture, index, first_frame) for the D455's colour stream, or CameraError.

    `index` skips the search; use it only after looking at a saved picture."""
    if index is None:
        hits = find_d455_index()
        if not hits:
            name = macos_lists_realsense()
            if name and "RGB" not in name:
                raise CameraError(
                    f"macOS has attached to the D455's depth half, not its colour half "
                    f"(it lists \"{name}\"), so there is no colour picture to read. "
                    f"Unplug it and plug it into another port, the dock first: colour "
                    f"worked there on 2026-11-05. Do not reach for --source sdk on this "
                    f"Mac: Intel's SDK crashes opening the camera (librealsense issue 14302).")
            if name is None:
                raise CameraError("macOS lists no RealSense camera. Is the D455 plugged in?")
            raise CameraError(
                f"no camera delivered {size[0]}x{size[1]} although macOS lists "
                f"\"{name}\". {PERMISSION_HELP}")
        if len(hits) > 1:
            raise CameraError(f"several cameras delivered {size[0]}x{size[1]}: {hits}. "
                              f"Pass --index N after checking which is the D455.")
        index = hits[0]
    cap = open_at(index, size)
    if cap is None:
        raise CameraError(PERMISSION_HELP)
    first = wait_first_frame(cap)
    if first is None:
        cap.release()
        raise CameraError(f"camera {index} opened but sent no frame within "
                          f"{FIRST_FRAME_TIMEOUT_S:.0f} s")
    return cap, index, first


# -- the second route: Intel's SDK, which needs root on macOS ---------------

class SdkColour:
    """The D455's colour sensor through pyrealsense2, whatever macOS attached to.

    The mode is READ from the camera, best of `SDK_COLOUR_PREFER` at up to
    `SDK_MAX_FPS`, because a USB 2 link offers far fewer modes than USB 3 and a
    hard-coded one would simply refuse to start. `fx` is the colour lens's own
    focal length in pixels from the camera's factory calibration, which beats
    the nominal field of view the webcam route has to assume.
    """

    def __init__(self):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise CameraError(f"Intel's SDK is not installed in this environment: {e}") from e
        if os.geteuid() != 0:
            raise CameraError(f"on macOS Intel's SDK has to run as root:\n    {SDK_HINT}")
        self._rs = rs
        print("[sdk] looking for the camera", flush=True)
        ctx = rs.context()
        devs = ctx.query_devices()
        if len(devs) == 0:
            raise CameraError("Intel's SDK sees no RealSense camera. Is it plugged in?")
        dev = devs[0]
        self.serial = dev.get_info(rs.camera_info.serial_number)
        try:
            self.usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        except Exception:      # not every firmware reports it
            self.usb = "?"
        offered = {}
        for s in dev.query_sensors():
            for p in s.get_stream_profiles():
                if (p.stream_type() == rs.stream.color and p.format() == rs.format.bgr8
                        and p.fps() <= SDK_MAX_FPS):
                    v = p.as_video_stream_profile()
                    wh = (v.width(), v.height())
                    offered[wh] = max(offered.get(wh, 0), p.fps())
        # The biggest preferred size that still runs at SDK_MIN_GOOD_FPS; failing
        # that, the fastest preferred size. On USB 2 the full-size modes can be
        # single-digit fps, and a sign held 0.4 s needs frames more than pixels.
        sizes = [wh for wh in SDK_COLOUR_PREFER if wh in offered]
        pick = next((wh for wh in sizes if offered[wh] >= SDK_MIN_GOOD_FPS),
                    max(sizes, key=lambda wh: offered[wh], default=None))
        if pick is None:
            raise CameraError(f"the colour sensor offers none of {SDK_COLOUR_PREFER} "
                              f"in BGR at up to {SDK_MAX_FPS} fps; it offers {sorted(offered)}")
        self.size, self.fps = pick, offered[pick]
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, pick[0], pick[1], rs.format.bgr8, self.fps)
        self.pipe = rs.pipeline(ctx)
        print(f"[sdk] starting colour at {pick[0]}x{pick[1]} {self.fps} fps", flush=True)
        try:
            prof = self.pipe.start(cfg)
        except RuntimeError as e:
            raise CameraError(f"Intel's SDK would not start colour at {pick} {self.fps} fps: {e}") from e
        self.fx = float(prof.get_stream(rs.stream.color)
                        .as_video_stream_profile().get_intrinsics().fx)

    def read(self):
        """The next colour frame as a BGR array, or CameraError if they stop."""
        try:
            fs = self.pipe.wait_for_frames(SDK_FRAME_TIMEOUT_MS)
        except RuntimeError as e:
            raise CameraError(f"colour frames stopped arriving: {e}") from e
        c = fs.get_color_frame()
        if not c:
            raise CameraError("a frame set arrived with no colour frame in it")
        return np.asanyarray(c.get_data()).copy()

    def close(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass
