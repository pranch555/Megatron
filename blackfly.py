"""blackfly.py - the weld camera as a frame source with timestamps and fixed exposure.

    from blackfly import Blackfly
    cam = Blackfly(exposure_us=2000, gain_db=12.0).start()
    frames = cam.frames_after(time.monotonic(), n=3, timeout_s=2.0)
    cam.stop()

The FLIR Blackfly S BFS-U3-50S4C through Aravis (WELD_INSPECTION.md 3, 3a).
What the orbit needs from a camera, and nothing else:

  FIXED exposure and gain. Auto exposure in room light chose 15 ms and
  17.9 dB, both at their ceilings (WELD_INSPECTION.md 3a, again 2026-10-02),
  and 15 ms is 2.6-5.4 px of smear while orbiting (tests/test_weld_orbit.py).
  Exposure is a decision the caller makes against the blur budget, so it is
  set once and never left to the camera.

  RAW frames. BayerRG8 by default: 5.0 MB a frame, written in 8.5 ms as a
  PGM on this Jetson against 877 ms for a lossless PNG of the camera's own
  BGR8 (measured 2026-10-02). The sensor's own numbers are also exactly what
  the DGX pass wants (WELD_INSPECTION.md 4: "that folder is the contract
  with the DGX"). `weld_develop.py` turns them into PNGs anywhere.

  A TIME for every frame, on this process's monotonic clock, so it can be
  matched to the pose and the gimbal angle it was taken at.

ASYNC USB mode, always: in Aravis's default SYNC mode this Jetson receives
the 52-byte leader and never the payload (WELD_INSPECTION.md 3a).

Changes nothing that persists: nothing is saved to the camera's user sets,
so a power cycle restores its own defaults.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

# Frames waiting in the camera's stream. At 10 fps and 5 MB each, 8 is 0.8 s
# and 40 MB, enough to ride out a slow disk write without dropping one.
N_BUFFERS = 8
RING = 24                     # frames kept for frames_after(), ~2.4 s at 10 fps
POP_TIMEOUT_US = 500_000
# USB 3 moves the 5 MB frame in about 12 ms at the measured ~400 MB/s, so a
# frame is popped roughly transfer + exposure/2 after the middle of its
# exposure. The capture time recorded is pop time minus that.
USB_BYTES_PER_S = 400e6

GENICAM_TO_CV2 = {             # GenICam names the pixel at (0, 0); OpenCV
    "BayerRG8": "COLOR_BayerBG2BGR",   # names the 2nd row's 2nd/3rd pixels,
    "BayerGR8": "COLOR_BayerGB2BGR",   # so the two are offset by one. Same
    "BayerGB8": "COLOR_BayerGR2BGR",   # map as blackfly_probe.to_bgr.
    "BayerBG8": "COLOR_BayerRG2BGR",
}

# THE CAMERA IS MOUNTED UPSIDE DOWN (2026-10-13): rolled 180 deg about its
# lens on the gimbal. Pranav: "the camera is flipped 180 from before", and
# the live picture agreed, the near side of the marker sheet at the top of
# the frame (WELD_INSPECTION.md 8.27). The ONE switch for the weld camera:
# Blackfly turns its frames here and lens_view.upright() reads it. A roll
# about the lens leaves the pointing alone, so weld_aim.json and
# weld_camera_mount.json stand. Set False if the camera is turned back.
CAMERA_UPSIDE_DOWN = True

# What a 180 deg turn does to each layout. On an EVEN width and height the
# turn brings the pixel at (h-1, w-1) to (0, 0), which in a Bayer mosaic is
# the one diagonally opposite in its 2x2 tile: red and blue swap corners and
# the two greens swap rows. So a turned BayerRG8 frame IS BayerBG8, and is
# labelled so. Nothing is interpolated: the sensor's own numbers, rearranged.
TURNED_180 = {"BayerRG8": "BayerBG8", "BayerBG8": "BayerRG8",
              "BayerGR8": "BayerGB8", "BayerGB8": "BayerGR8",
              "BGR8": "BGR8", "Mono8": "Mono8"}


def turn_180(data: np.ndarray, fmt: str):
    """(data, fmt) turned 180 deg: a new contiguous copy, and its layout."""
    if fmt not in TURNED_180:
        raise ValueError(f"no 180 deg turn for {fmt}")
    if fmt.startswith("Bayer") and (data.shape[0] % 2 or data.shape[1] % 2):
        raise ValueError(f"{fmt} {data.shape[1]} x {data.shape[0]}: an odd-sized "
                         f"mosaic does not turn into {TURNED_180[fmt]}")
    return data[::-1, ::-1].copy(), TURNED_180[fmt]


@dataclass
class Frame:
    data: np.ndarray            # (h, w) for Bayer/Mono, (h, w, 3) for BGR8
    fmt: str
    t_mono: float               # estimated MIDDLE of the exposure, monotonic s
    t_pop: float                # when the buffer was popped, monotonic s
    frame_id: int
    cam_ts_ns: int              # the camera's own timestamp
    exposure_us: float
    gain_db: float
    meta: Dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape


def to_bgr(frame: Frame) -> np.ndarray:
    import cv2
    if frame.fmt == "BGR8":
        return frame.data
    if frame.fmt == "Mono8":
        return cv2.cvtColor(frame.data, cv2.COLOR_GRAY2BGR)
    code = GENICAM_TO_CV2.get(frame.fmt)
    if code is None:
        raise ValueError(f"no converter for {frame.fmt}")
    return cv2.cvtColor(frame.data, getattr(cv2, code))


def grey_small(frame: Frame, scale: int = 4) -> np.ndarray:
    """A small grey image for scoring. A Bayer mosaic area-averaged by an
    even factor mixes each 2x2 cell evenly, so it is a fair luminance."""
    import cv2
    d = frame.data
    if d.ndim == 3:
        d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
    h, w = d.shape
    return cv2.resize(d, (w // scale, h // scale), interpolation=cv2.INTER_AREA)


def sharpness(frame: Frame, centre_px=None, half_px: int = 384) -> Dict[str, float]:
    """Variance of the Laplacian, whole frame at 1/4 and a window at 1/2.

    RELATIVE, like every sharpness number in this repo: only comparable
    between frames of the same scene at the same exposure and gain. The
    window is centred on where the weld is EXPECTED (`centre_px`, from
    weld_orbit.project), because the floor around it is mostly out of the
    sharp band and would dilute the number.
    """
    import cv2
    out = {"whole": float(cv2.Laplacian(grey_small(frame, 4), cv2.CV_32F).var())}
    d = frame.data
    if d.ndim == 3:
        d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
    h, w = d.shape
    if centre_px is None or not np.all(np.isfinite(centre_px)):
        cu, cv_ = w // 2, h // 2
    else:
        cu, cv_ = int(round(centre_px[0])), int(round(centre_px[1]))
    x0, x1 = max(0, cu - half_px), min(w, cu + half_px)
    y0, y1 = max(0, cv_ - half_px), min(h, cv_ + half_px)
    if x1 - x0 >= 32 and y1 - y0 >= 32:
        win = d[y0:y1, x0:x1]
        win = cv2.resize(win, ((x1 - x0) // 2, (y1 - y0) // 2),
                         interpolation=cv2.INTER_AREA)
        out["weld"] = float(cv2.Laplacian(win, cv2.CV_32F).var())
    else:
        out["weld"] = float("nan")
    out["mean"] = float(grey_small(frame, 8).mean())
    return out


def save_raw(frame: Frame, path: str) -> int:
    """Write the frame losslessly as PGM (one channel) or PPM (BGR8 -> RGB).
    Returns bytes written. 8-bit only; that is what the camera is set to."""
    d = frame.data
    if d.dtype != np.uint8:
        raise ValueError("only 8-bit frames are saved raw")
    if d.ndim == 2:
        head = f"P5\n{d.shape[1]} {d.shape[0]}\n255\n".encode()
        body = np.ascontiguousarray(d).tobytes()
    else:
        head = f"P6\n{d.shape[1]} {d.shape[0]}\n255\n".encode()
        body = np.ascontiguousarray(d[:, :, ::-1]).tobytes()   # PPM is RGB
    with open(path, "wb") as f:
        f.write(head)
        f.write(body)
    return len(head) + len(body)


class _Source:
    """The ring and the waiting, shared by the real camera and the fake."""

    def __init__(self) -> None:
        self._ring: Deque[Frame] = deque(maxlen=RING)
        self._cv = threading.Condition()
        self._run = False
        self._thread: Optional[threading.Thread] = None
        self.frames = 0
        self.incomplete = 0
        self.errors: List[str] = []

    def _push(self, fr: Frame) -> None:
        with self._cv:
            self._ring.append(fr)
            self.frames += 1
            self._cv.notify_all()

    def latest(self) -> Optional[Frame]:
        with self._cv:
            return self._ring[-1] if self._ring else None

    def frames_after(self, t_mono: float, n: int = 1,
                     timeout_s: float = 2.0) -> List[Frame]:
        """The first `n` frames whose exposure is at or after `t_mono`.
        Fewer if the timeout runs out; never blocks past it."""
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while True:
                got = [f for f in self._ring if f.t_mono >= t_mono][:n]
                if len(got) >= n:
                    return got
                left = deadline - time.monotonic()
                if left <= 0 or not self._run:
                    return got
                self._cv.wait(min(left, 0.05))

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class Blackfly(_Source):
    def __init__(self, exposure_us: float = 2000.0, gain_db: float = 12.0,
                 fps: float = 10.0, pixel_format: str = "BayerRG8",
                 white_balance: str = "Off") -> None:
        super().__init__()
        import gi
        gi.require_version("Aravis", "0.8")
        from gi.repository import Aravis
        self.Aravis = Aravis
        Aravis.update_device_list()
        if Aravis.get_n_devices() == 0:
            raise RuntimeError(
                "no GenICam camera found. Is it on a USB-A port on the Jetson "
                "itself, was setup_blackfly.sh run, and is nothing else "
                "(lens_view.py, focus_assist.py) holding it?")
        self.cam = Aravis.Camera.new(None)
        self.dev = self.cam.get_device()
        if hasattr(self.dev, "set_usb_mode"):
            self.dev.set_usb_mode(Aravis.UvUsbMode.ASYNC)
        self.fmt = pixel_format
        self.cam.set_pixel_format_from_string(pixel_format)
        self.cam.set_exposure_time_auto(Aravis.Auto.OFF)
        try:
            self.cam.set_gain_auto(Aravis.Auto.OFF)
        except Exception:  # noqa: BLE001
            pass
        self.cam.set_exposure_time(float(exposure_us))
        self.cam.set_gain(float(gain_db))
        try:
            self.cam.set_frame_rate(float(fps))
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"frame rate: {exc}")
        if pixel_format == "BGR8":
            try:
                self.dev.set_string_feature_value("BalanceWhiteAuto",
                                                  white_balance)
            except Exception:  # noqa: BLE001
                pass
        self.exposure_us = float(self.cam.get_exposure_time())
        self.gain_db = float(self.cam.get_gain())
        self.fps = float(fps)
        # Decided once, so every frame of a run matches its meta.json. An
        # odd-sized mosaic is refused HERE rather than killing the stream.
        self.turned = CAMERA_UPSIDE_DOWN
        self.out_fmt = TURNED_180.get(pixel_format, "") if self.turned else pixel_format
        if self.turned:
            _, _, rw, rh = self.cam.get_region()
            turn_180(np.zeros((rh, rw), np.uint8)
                     if pixel_format != "BGR8" else np.zeros((rh, rw, 3), np.uint8),
                     pixel_format)
        self.info = {k: self._feature(k) for k in (
            "DeviceModelName", "DeviceSerialNumber", "DeviceFirmwareVersion",
            "DeviceTemperature")}
        self.info.update(pixel_format=self.out_fmt, sensor_pixel_format=pixel_format,
                         turned_180=self.turned,
                         exposure_us=self.exposure_us, gain_db=self.gain_db,
                         fps=self.fps)

    def _feature(self, name: str) -> str:
        node = self.dev.get_feature(name)
        if node is None:
            return ""
        try:
            return node.get_value_as_string()
        except Exception:  # noqa: BLE001
            return ""

    def start(self) -> "Blackfly":
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="blackfly",
                                        daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        A = self.Aravis
        stream = self.cam.create_stream(None, None)
        payload = self.cam.get_payload()
        for _ in range(N_BUFFERS):
            stream.push_buffer(A.Buffer.new_allocate(payload))
        transfer_s = payload / USB_BYTES_PER_S
        back = transfer_s + 0.5 * self.exposure_us * 1e-6
        self.cam.start_acquisition()
        try:
            while self._run:
                buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
                if buf is None:
                    continue
                t_pop = time.monotonic()
                if buf.get_status() != A.BufferStatus.SUCCESS:
                    self.incomplete += 1
                    stream.push_buffer(buf)
                    continue
                w, h = buf.get_image_width(), buf.get_image_height()
                raw = np.frombuffer(buf.get_data(), dtype=np.uint8)
                data = (raw.reshape(h, w, 3) if self.fmt == "BGR8"
                        else raw.reshape(h, w))
                if self.turned:
                    data, fmt = turn_180(data, self.fmt)
                else:
                    data, fmt = data.copy(), self.fmt
                fr = Frame(data, fmt, t_pop - back, t_pop,
                           int(buf.get_frame_id()), int(buf.get_timestamp()),
                           self.exposure_us, self.gain_db)
                stream.push_buffer(buf)
                self._push(fr)
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"acquisition: {exc}")
        finally:
            try:
                self.cam.stop_acquisition()
            except Exception:  # noqa: BLE001
                pass


class FakeCamera(_Source):
    """Frames with the right shape, format and timing, and no camera.

    `clock` lets the tests run in simulated time: `tick()` makes the frames
    that are due. With the default wall clock, `start()` runs a thread.
    """

    def __init__(self, exposure_us: float = 2000.0, gain_db: float = 12.0,
                 fps: float = 10.0, pixel_format: str = "BayerRG8",
                 shape=(2048, 2448), clock=time.monotonic) -> None:
        super().__init__()
        self.fmt = pixel_format
        self.exposure_us, self.gain_db, self.fps = exposure_us, gain_db, fps
        self.shape = shape
        self.clock = clock
        self._next = None
        self._id = 0
        rng = np.random.default_rng(0)
        base = rng.integers(40, 90, size=shape, dtype=np.uint8)
        self._img = base if pixel_format != "BGR8" else np.stack([base] * 3, -1)
        self.info = {"DeviceModelName": "FakeCamera", "pixel_format": pixel_format,
                     "exposure_us": exposure_us, "gain_db": gain_db, "fps": fps}

    def tick(self) -> None:
        now = self.clock()
        if self._next is None:
            self._next = now
        while now >= self._next:
            self._id += 1
            self._push(Frame(self._img, self.fmt, self._next, self._next,
                             self._id, int(self._next * 1e9),
                             self.exposure_us, self.gain_db))
            self._next += 1.0 / self.fps

    def start(self) -> "FakeCamera":
        self._run = True

        def loop():
            while self._run:
                self.tick()
                time.sleep(0.01)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self
