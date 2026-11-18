"""lens_view.py - a live picture from the weld camera, in a browser, to set the lens by.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python lens_view.py              # http://<jetson>:8092/
    /mnt/ssd/tank_venv/bin/python lens_view.py --open       # also opens a window
                                                            # on the Jetson's screen
    /mnt/ssd/tank_venv/bin/python lens_view.py --gimbal none   # camera only

SET EVERYTHING BEFORE A RUN (2026-10-05). Besides the lens, the page now:
  - POINTS AND HOLDS THE GIMBAL through the Pi's gimbal_server (default the
    Pi on Tailscale), so the camera looks where it will in the orbit: preset
    "weld left" is pan +80, tilt 30 down (the firmware stop). It keeps
    re-sending the angle, because the server parks the camera after 2 s of
    silence.
  - SWITCHES THE GIMBAL LIGHT, which needs the Pi to run the gimbal_server.py
    from 2026-10-05 or later; the page says when the Pi has not confirmed it.
  - SETS EXPOSURE AND GAIN BY HAND, and shows how far a weld would smear at
    that exposure while the AMR drives (weld_orbit's simulated bound).
  - FOCUSES WHERE YOU CLICK: click the whole-frame picture and the 1:1 crop
    and the sharpness number move there. At 30 deg of tilt and 50 cm the weld
    sits low in the frame, not in the middle.
  - PRINTS THE SETTINGS FOR THE RUN, `--exposure-us N --gain-db G`, because
    nothing set here is saved to the camera.

WHY A BROWSER. The OpenCV in tank_venv is built without a GUI ("GUI: NONE"),
so `cv2.imshow` cannot open a window. A page works on the Jetson's own screen
AND on a phone held next to the lens, which is where the person turning the
rings actually is.

WHAT IT SHOWS:
  - the whole frame, scaled down, to see what the camera is pointed at
  - the centre at 1:1 (one screen pixel per sensor pixel), which is the only
    way to judge focus on a 5 MP sensor: a scaled-down frame looks sharp when
    it is not
  - SHARPNESS: the variance of the Laplacian over the centre 30% on a 2x
    downsampled grey image, the same number `focus_assist.py` prints. It is
    RELATIVE: it only means something against itself on the same scene. The
    peak is remembered so the focus ring can be turned past it and back.
  - brightness and the exposure / gain the camera chose, so turning the IRIS
    shows up as a number as well as a picture

THE IRIS MOVES THE SHARPNESS NUMBER TOO. With auto exposure on, closing the
iris makes the camera add gain, gain adds noise, and noise raises a
Laplacian variance. So: set the iris first, then press "Hold exposure" so
exposure and gain stop moving, then turn the focus ring against the number.
That is focus_assist.py's procedure, with buttons.

It changes nothing that persists on the camera. Auto exposure, its upper
limit and auto white balance are set for this run only and are not saved to
a user set, so a power cycle restores the camera's own defaults.
"""

import argparse
import contextlib
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import gi
gi.require_version("Aravis", "0.8")
from gi.repository import Aravis  # noqa: E402

import cv2  # noqa: E402

import blackfly as BF  # noqa: E402  (CAMERA_UPSIDE_DOWN, the one switch)
import liquid_lens as LL  # noqa: E402  (the liquid lens and its autofocus)

PORT = 8092                 # 8080 console, 8090 twins
DEFAULT_GIMBAL = "tcp://100.127.194.60:5557"   # the Pi on Tailscale, as
                                               # weld_orbit_run.DEFAULT_GIMBAL
GIMBAL_HOLD_S = 0.25        # re-send the held angle this often; the Pi's
                            # server parks after 2.0 s of silence and warns
                            # when commands come slower than 0.5 s
LIGHT_RESEND_S = 2.0        # as weld_orbit_run.LIGHT_RESEND_S
# MIRROR of weld_orbit.SIM_SHOT_SPEED_MAX_PXS and SIM_PAUSE_SPEED_MAX_PXS:
# the worst image speed of the weld at a shot in the simulated orbit, moving
# and stopped. Smear is speed x exposure. Track vibration is NOT in either.
SHOT_SPEED_MOVING_PXS = 400.0
SHOT_SPEED_STOPPED_PXS = 30.0
FRAME_RATE_HZ = 8.0
POP_TIMEOUT_US = 250_000    # short, so a pause for autofocus is noticed at once;
                            # a stall is judged on STALL_S, not on one pop
PREVIEW_BUFFERS = 2         # 250 ms of slack at 8 fps for a loop that only copies
                            # the frame now (~10-20 ms); close_stream waits one
                            # frame for each, so each one costs an autofocus ~43 ms
# THE AUTOFOCUS WINDOW (WELD_INSPECTION.md 8.33), measured 2026-10-15 on this
# camera. With the camera's ISP on, which BGR8 needs, a frame takes ~3.2 ms
# plus 19.6 us A ROW whatever the width: 512 x 512 runs at 76 fps, 1024 x 192
# at 145, 1024 x 128 at 177. Turning the ISP OFF lifts a 512 x 512 window to
# 200 fps, but the next stream start after ANY ISP toggle takes 1.08 s instead
# of 0.16 s, both ways: 1.8 s lost to win ~0.2. So the window stays in the
# preview's own BGR8 with the ISP on, and is a wide strip: no format change
# and no ISP toggle, one 160 ms stream start each way.
# INSIDE THE ORANGE BOX (2026-10-15): the first window, a 1024 x 192 strip
# through the click, ran ~300 px outside the box the page shows and covered
# only a thin band of it, so autofocus sharpened something other than what
# Pranav was judging ("it still looks blur even after it focused"). It is now
# centred on the box itself, as wide as it, and drawn green on the picture.
# 288 rows at the measured 19.6 us a row: ~8.8 ms a frame, ~113 fps (derived
# from the row rule above, not yet measured at this size).
AF_W_PX, AF_H_PX = 712, 288    # 712: the box's 720 less a 4-pixel grid step each side,
                                # so the camera's grid can never push it out of the box
AF_EXPOSURE_MAX_US = 5000.0     # under the window's ~8.8 ms frame
AF_LIGHT_LOSS_MAX = 20.0        # never less than 1/20 of the preview's light (+26 dB of
                                # gain). Measured 2026-10-15, the real lens on a box: at 1/8
                                # the peak read 70 to 93 x the noise, so 20 leaves ~30x
AF_BUFFERS = 12                 # 83 ms of slack at 145 fps for a scorer that takes
                                # ~1.5 ms; and close_stream waits one frame for each
STALL_S = 3.0               # no frame this long and the stream is restarted;
                            # as weld_detect_live.STALL_S (auto tops out at 0.1 s)
CENTRE_FRAC = 0.30          # sharpness square, as a fraction of the frame
CROP_PX = 720               # side of the 1:1 centre crop, sensor pixels
FULL_W = 1024               # width of the scaled whole frame
# Auto exposure ceiling for THIS VIEW. The camera's own default stopped at
# 15 ms and 17.9 dB in room light (WELD_INSPECTION.md 3a, and again
# 2026-10-02 on a white wall at mean 55 of 255), which leaves the picture too
# dark to judge once the iris is closed toward f/8. A focusing view does not
# care about motion blur, so it may expose for longer.
AE_UPPER_US = 100_000.0
MANUAL_EXPOSURE_MAX_US = 500_000.0
def upright(img):
    """A BGR8 frame off the camera as an upright copy: turned 180 deg when
    blackfly.CAMERA_UPSIDE_DOWN says the camera is mounted upside down, so the
    click point, the sharpness box, the model and every saved picture see the
    same upright frame as the orbit's capture. Copies either way, so the
    camera's buffer can be handed straight back."""
    return BF.turn_180(img, "BGR8")[0] if BF.CAMERA_UPSIDE_DOWN else img.copy()


def set_feature(dev, kind, name, value):
    """Set a GenICam feature, returning a short note instead of raising.
    Feature names differ between firmware versions, and a viewer should not
    die over a nicety."""
    try:
        if kind == "float":
            dev.set_float_feature_value(name, float(value))
        elif kind == "str":
            dev.set_string_feature_value(name, str(value))
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{name}: {exc.__class__.__name__}"


def retry(fn, *args, tries=6, gap_s=0.05):
    """A camera write, retried. The Blackfly answers a GenICam write with
    "write_memory error (busy)" now and then while it streams (seen
    2026-10-05 on an exposure change); a moment later the same write lands.
    Raises the last error if every try fails."""
    err = None
    for _ in range(tries):
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(gap_s)
    raise err


def window(h, w, cx, cy, side):
    """(y0, y1, x0, x1) of a side x side square centred near (cx, cy),
    pushed back inside the frame."""
    side = int(min(side, h, w))
    x0 = int(min(max(cx - side // 2, 0), w - side))
    y0 = int(min(max(cy - side // 2, 0), h - side))
    return y0, y0 + side, x0, x0 + side


def af_box(focus_frac, w, h, win_w=AF_W_PX, win_h=AF_H_PX):
    """(x, y, win_w, win_h) in the UPRIGHT picture: the autofocus window,
    centred on the orange box _publish draws (the CROP_PX square round the
    click, pushed inside the frame), so it measures what the 1:1 view shows.
    On a 4-pixel x and 2-pixel y grid, which af_region relies on."""
    fx, fy = focus_frac
    y0, y1, x0, x1 = window(h, w, int(fx * w), int(fy * h), CROP_PX)
    win_w = int(min(win_w, x1 - x0)) // 4 * 4
    win_h = int(min(win_h, y1 - y0)) // 2 * 2

    def on_grid(centre, lo, hi, size, step):
        """The grid point nearest the centring one, still inside lo..hi."""
        first, last = -(-lo // step) * step, (hi - size) // step * step
        return int(min(max(round((centre - size / 2) / step) * step, first), last))
    x = on_grid((x0 + x1) / 2, x0, x1, win_w, 4)
    y = on_grid((y0 + y1) / 2, y0, y1, win_h, 2)
    return x, y, win_w, win_h


def af_region(focus_frac, w, h, win_w=AF_W_PX, win_h=AF_H_PX, upside_down=None):
    """af_box in SENSOR pixels, for the camera. upright() turns the sensor's
    frame 180 deg when the camera is upside down, so the box is turned back
    here; with w, h, win_w and win_h on the grid, the sensor offsets are too."""
    x, y, bw, bh = af_box(focus_frac, w, h, win_w, win_h)
    if BF.CAMERA_UPSIDE_DOWN if upside_down is None else upside_down:
        x, y = w - x - bw, h - y - bh
    return x, y, bw, bh


class AfFeed:
    """The autofocus window as liquid_lens.fast_autofocus reads it. Its own
    thread pops every frame, turns it grey and halves it (an area average:
    less noise to subtract), scores it, and hands the buffer straight back,
    so the stream never runs dry: a starved Aravis stream stops for good
    (measured 2026-10-15, 8.33)."""

    def __init__(self, cam, exposure_s, region, gain_db, buffers=AF_BUFFERS):
        self.cam, self.exposure_s, self.region, self.gain_db = cam, exposure_s, region, gain_db
        self.buffers = buffers          # close_stream takes every one back
        self.cv = threading.Condition()
        self._s = []                     # (t_pop, raw score)
        self._g = []                     # (t_pop, grey), the last few
        self.frames = self.incomplete = 0
        self.running = False
        self.thread = None
        self.period_s = 0.005
        self.pop_to_start_s = self.pop_to_mid_s = exposure_s + self.period_s

    def start(self):
        self.stream = self.cam.create_stream(None, None)
        payload = self.cam.get_payload()
        for _ in range(self.buffers):
            self.stream.push_buffer(Aravis.Buffer.new_allocate(payload))
        self.running = True
        self.thread = threading.Thread(target=self._loop, name="af-feed", daemon=True)
        self.thread.start()
        self.cam.start_acquisition()
        got = self.wait(0.0, 3, 2.0)
        if not got:
            self.stop()
            raise RuntimeError("the autofocus window delivered no frames")
        # The frame period, measured, and how long before its pop a frame's
        # exposure started: exposure plus readout and transfer, taken as one
        # frame period. An error in that is a constant delay, which the
        # sweep's lag fit absorbs.
        self.period_s = float(np.median(np.diff([t for t, _s in got])))
        self.pop_to_start_s = self.exposure_s + self.period_s
        self.pop_to_mid_s = self.exposure_s / 2.0 + self.period_s
        return self

    def _loop(self):
        while self.running:
            buf = self.stream.timeout_pop_buffer(50_000)
            if buf is None:
                continue
            t = time.monotonic()
            if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                self.incomplete += 1
                self.stream.push_buffer(buf)
                continue
            w, h = buf.get_image_width(), buf.get_image_height()
            bgr = np.frombuffer(buf.get_data(), np.uint8).reshape(h, w, 3)
            grey = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (w // 2, h // 2),
                              interpolation=cv2.INTER_AREA)
            self.stream.push_buffer(buf)
            s = LL.total_score(grey)
            with self.cv:
                self.frames += 1
                self._s.append((t, s))
                self._g.append((t, grey))
                del self._g[:-8]
                self.cv.notify_all()

    def now(self):
        return time.monotonic()

    def sleep(self, s):
        if s > 0:
            time.sleep(s)

    def samples(self, since):
        with self.cv:
            return [x for x in self._s if x[0] > since]

    def wait(self, since, n, timeout):
        t_end = time.monotonic() + timeout
        with self.cv:
            while True:
                got = [x for x in self._s if x[0] > since]
                if len(got) >= n:
                    return got[:n]
                left = t_end - time.monotonic()
                if left <= 0 or not self.running:
                    return None
                self.cv.wait(left)

    def pair(self, since, timeout):
        if self.wait(since, 2, timeout) is None:
            return None
        with self.cv:
            g = [x for x in self._g if x[0] > since][:2]
        return (g[0][1], g[1][1]) if len(g) == 2 else None

    def describe(self):
        with self.cv:
            mean = float(self._g[-1][1].mean()) if self._g else None
        return {"window": list(self.region), "exposure_ms": round(self.exposure_s * 1e3, 2),
                "gain_db": round(self.gain_db, 1), "fps": round(1.0 / self.period_s, 1),
                "frames": self.frames, "incomplete": self.incomplete,
                "mean": round(mean, 1) if mean is not None else None}

    def stop(self):
        """The pop thread first (so nothing else touches the stream), then
        close_stream(), then the last reference goes and Aravis destroys it."""
        self.running = False
        with self.cv:
            self.cv.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        stream, self.stream = self.stream, None
        if stream is not None:
            close_stream(self.cam, stream, self.buffers)
            del stream                  # destroyed here, with nothing queued


# HOW A STREAM IS TORN DOWN (2026-10-15, 8.33): STARVE IT, STOP, DESTROY.
# Aravis 0.8.20's USB stream thread, read in its source (src/arvuvstream.c):
# on destroy it cancels every USB transfer still queued and then waits for
# each cancel to report back,
#       while (ctx->num_submitted > 0) { lock; g_cond_wait (no timeout); unlock; }
# checking the count OUTSIDE the lock, so a report that lands between the
# check and the wait is lost and it waits forever. Measured on the robot:
#  - destroyed after stop_acquisition, transfers still queued: it hung for
#    good, more than once in 30 cycles, and an autofocus froze the page;
#  - destroyed while the camera still sent: it cancelled transfers with data
#    in flight and the Tegra xHCI controller DIED ("Transfer event TRB DMA ptr
#    not part of current TD", "HC died": every USB device on the Jetson gone
#    until a reset), after 30 clean cycles. NEVER do this.
# Both need transfers queued at destroy. So none are left queued: while the
# camera still runs, take EVERY buffer back and give none back, so the
# stream thread has nothing to submit and each buffer's transfers complete
# normally with its frame. Then stop the camera, then destroy: the cancel
# loop finds nothing queued and never waits, and nothing in flight is
# cancelled. It costs one frame per buffer, hence the small buffer counts.
STARVE_SETTLE_S = 0.02      # the trailer callback hands a buffer over BEFORE
                            # it lowers its count; let that finish first


def close_stream(cam, stream, n_buffers, limit_s=2.0):
    """Starve, then stop (see above). The CALLER then drops its last
    reference, which destroys the stream. True when every buffer came back:
    only then is nothing left queued. A camera that has stopped sending
    cannot hand them back, and that stream is closed as before."""
    held = 0
    t_end = time.monotonic() + limit_s
    while held < n_buffers and time.monotonic() < t_end:
        if stream.timeout_pop_buffer(50_000) is not None:
            held += 1
    time.sleep(STARVE_SETTLE_S)
    try:
        cam.stop_acquisition()
    except Exception:  # noqa: BLE001
        pass
    return held >= n_buffers


def sharpness(grey, cx=None, cy=None):
    h, w = grey.shape
    s = int(min(h, w) * CENTRE_FRAC)
    cx = w // 2 if cx is None else cx
    cy = h // 2 if cy is None else cy
    y0, y1, x0, x1 = window(h, w, cx, cy, s)
    c = grey[y0:y1, x0:x1]
    small = cv2.resize(c, (s // 2, s // 2), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


class Viewer:
    def __init__(self):
        Aravis.update_device_list()
        if Aravis.get_n_devices() == 0:
            sys.exit("no GenICam camera found. Is it plugged into a USB-A port "
                     "on the Jetson, and was setup_blackfly.sh run?")
        self.cam = Aravis.Camera.new(None)
        self.dev = self.cam.get_device()
        # ONE THREAD AT A TIME ON THE CAMERA'S CONTROL CHANNEL. Aravis is not
        # thread safe, and this page reaches the camera from the frame loop,
        # the publisher, HTTP handlers and autofocus. Measured 2026-10-15: the
        # publisher's exposure read and autofocus's GainAuto write, at the
        # same moment, BOTH hung 2 s (a read_memory timeout and a write
        # "busy"), and one of those errors ended a sweep. Every control call
        # takes this lock; frames (the stream channel) do not need it.
        self.cam_lock = threading.RLock()
        self._eg, self._eg_t = (float("nan"), float("nan")), 0.0
        # ASYNC: SYNC mode delivers only the 52-byte leader on this Jetson
        # (blackfly_probe.py, WELD_INSPECTION.md 3a).
        if hasattr(self.dev, "set_usb_mode"):
            self.dev.set_usb_mode(Aravis.UvUsbMode.ASYNC)
        self.cam.set_pixel_format_from_string("BGR8")
        # THE WHOLE SENSOR, SET, not assumed. The camera keeps every setting
        # until it loses power, and a USB reset is not a power cut: on
        # 2026-10-15 it came back still on a 1024 x 192 test window and this
        # page showed a strip, and autofocus then "restored" the strip.
        self.full = (0, 0, int(self.dev.get_integer_feature_value("WidthMax")),
                     int(self.dev.get_integer_feature_value("HeightMax")))
        retry(self.cam.set_region, *self.full)
        try:
            self.dev.set_boolean_feature_value("AcquisitionFrameRateEnable", True)
            self.cam.set_frame_rate(FRAME_RATE_HZ)
        except Exception:  # noqa: BLE001
            pass
        self.notes = [n for n in (
            set_feature(self.dev, "float", "AutoExposureExposureTimeUpperLimit",
                        AE_UPPER_US),
            set_feature(self.dev, "str", "BalanceWhiteAuto", "Continuous"),
        ) if n]
        self.set_auto(True)
        self.focus_frac = (0.5, 0.5)    # where the crop and sharpness sit
        self.lock = threading.Lock()
        self.full_jpg = b""
        self.crop_jpg = b""
        self.stats = {}
        self.peak = 0.0
        self.frames = 0
        self.incomplete = 0
        self.restarts = 0
        self.running = True
        # The focus box of every published frame, for autofocus: it waits
        # for frames that arrived AFTER the lens moved (fresh_crops).
        self.frame_cv = threading.Condition()
        self.pub_seq = 0
        self.focus_grey = None
        # The camera loop hands each frame to the publisher and gets on with
        # popping (see run). Autofocus pauses the loop to open its own window.
        self._latest_cv = threading.Condition()
        self._latest, self._latest_seq = None, 0
        self._pause_req = threading.Event()
        self._paused = threading.Event()

    def set_auto(self, on):
        """Auto exposure and gain on or off. By the GenICam names first, then
        through Aravis's own call. Measured 2026-10-15: Aravis's
        set_gain_auto(OFF) fails on this camera every time ("No available
        entry found in 'GainSelector'"), and retried six times it cost 407 ms
        before the name was tried, where the name alone takes ~5 ms. The
        convenience call was also seen (2026-10-05) to report "No available
        entry found in ExposureAuto" for a value the camera has."""
        with self.cam_lock:
            mode = Aravis.Auto.CONTINUOUS if on else Aravis.Auto.OFF
            name = "Continuous" if on else "Off"
            for feature, call in (("ExposureAuto", self.cam.set_exposure_time_auto),
                                  ("GainAuto", self.cam.set_gain_auto)):
                try:
                    retry(self.dev.set_string_feature_value, feature, name, tries=3)
                except Exception:  # noqa: BLE001
                    try:
                        retry(call, mode, tries=3)
                    except Exception:  # noqa: BLE001
                        if feature == "ExposureAuto":
                            raise
            self.auto = bool(on)

    def set_manual(self, exposure_ms=None, gain_db=None):
        """Auto off, then the values asked for, clamped to the camera's own
        bounds. Returns a note if a value had to be clamped."""
        with self.cam_lock:
            self.set_auto(False)
            note = []
            if exposure_ms is not None:
                us = float(exposure_ms) * 1000.0
                if us > MANUAL_EXPOSURE_MAX_US:
                    note.append(f"exposure held to {MANUAL_EXPOSURE_MAX_US / 1000:.0f} "
                                f"ms (a longer one stalls this page; a run wants a "
                                f"few ms)")
                    us = MANUAL_EXPOSURE_MAX_US
                try:
                    lo, hi = self.cam.get_exposure_time_bounds()
                    if not lo <= us <= hi:
                        note.append(f"exposure held to {lo / 1000:.3f}-{hi / 1000:.0f} ms")
                    us = min(max(us, lo), hi)
                except Exception:  # noqa: BLE001
                    pass
                retry(self.cam.set_exposure_time, us)
            if gain_db is not None:
                g = float(gain_db)
                try:
                    lo, hi = self.cam.get_gain_bounds()
                    if not lo <= g <= hi:
                        note.append(f"gain held to {lo:.0f}-{hi:.1f} dB")
                    g = min(max(g, lo), hi)
                except Exception:  # noqa: BLE001
                    pass
                retry(self.cam.set_gain, g)
            return "; ".join(note)

    def fresh_crops(self, n, skip=1, timeout=3.0):
        """n grey crops of the focus box from frames published AFTER this
        call, the first `skip` thrown away (one may have been exposing while
        the lens moved). None if the camera does not deliver in time."""
        out = []
        t_end = time.time() + timeout
        with self.frame_cv:
            seen = self.pub_seq
            while len(out) < n:
                left = t_end - time.time()
                if left <= 0 or not self.frame_cv.wait_for(
                        lambda: self.pub_seq > seen, timeout=left):
                    return None
                seen = self.pub_seq
                if skip > 0:
                    skip -= 1
                else:
                    out.append(self.focus_grey)
        return out

    def hold_for_sweep(self):
        """Freeze exposure and gain where auto has them, for an autofocus
        sweep, and return what puts them back. A held exposure is left held."""
        if not self.auto:
            return lambda: None
        with self.cam_lock:
            exp_ms = float(self.cam.get_exposure_time()) / 1000.0
            gain = float(self.cam.get_gain())
            self.set_manual(exp_ms, gain)
        return lambda: self.set_auto(True)

    def run(self):
        """Pop, hand over, repeat; and a stream silent for STALL_S is torn
        down and started again.

        WHY THE STREAM STALLED (found 2026-10-15, 8.33). 8.32 saw it stop for
        good under an autofocus and added the restart below. The cause,
        measured: an Aravis USB stream whose consumer is slower than the
        camera runs out of buffers and stops PERMANENTLY, in 0.3 to 1.5 s
        (8 to 11 frames, then nothing, at 6 and 8 buffers). This loop used to
        build two JPEGs per frame before handing the buffer back, so any
        hiccup ran it dry. Now it only copies the frame upright and hands it
        to the publisher thread, which takes the newest and skips the rest.
        The restart stays, for a stall from anything else.

        It also stops while autofocus has the camera (af_feed)."""
        import gc
        threading.Thread(target=self._publish_loop, name="lens-publish", daemon=True).start()
        while self.running:
            if self._pause_req.is_set():
                self._paused.set()
                time.sleep(0.01)
                continue
            self._paused.clear()
            with self.cam_lock:
                stream = self.cam.create_stream(None, None)
                payload = self.cam.get_payload()
                for _ in range(PREVIEW_BUFFERS):
                    stream.push_buffer(Aravis.Buffer.new_allocate(payload))
                self.cam.start_acquisition()
            last = time.monotonic()
            stalled = False
            try:
                while self.running and not self._pause_req.is_set():
                    buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
                    if buf is None:
                        if time.monotonic() - last > STALL_S:
                            self.restarts += 1
                            stalled = True
                            print(f"   camera: no frame for {time.monotonic() - last:.1f} s, "
                                  f"restarting the stream ({self.restarts})", flush=True)
                            break
                        continue
                    if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                        self.incomplete += 1
                        stream.push_buffer(buf)
                        continue
                    w, h = buf.get_image_width(), buf.get_image_height()
                    img = upright(np.frombuffer(buf.get_data(), np.uint8).reshape(h, w, 3))
                    stream.push_buffer(buf)
                    last = time.monotonic()
                    self.frames += 1
                    with self._latest_cv:
                        self._latest, self._latest_seq = img, self._latest_seq + 1
                        self._latest_cv.notify_all()
            finally:
                with self.cam_lock:
                    close_stream(self.cam, stream, PREVIEW_BUFFERS)
                del stream              # see close_stream: nothing queued when destroyed
                gc.collect()
            if self.running and stalled:
                time.sleep(0.5)

    def _exposure_gain(self):
        """(exposure us, gain dB) for the stats: read at most every 0.5 s,
        and only when nothing else holds the camera, else the last values.
        It used to be two control reads EVERY frame, the commonest thing on
        the channel and the one autofocus collided with."""
        if time.monotonic() - self._eg_t >= 0.5 and self.cam_lock.acquire(blocking=False):
            try:
                self._eg = (float(self.cam.get_exposure_time()), float(self.cam.get_gain()))
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._eg_t = time.monotonic()
                self.cam_lock.release()
        return self._eg

    def _publish_loop(self):
        """Publish the newest frame, whenever there is one newer than the
        last published. Frames that arrive while it works are skipped."""
        seen = 0
        while self.running:
            with self._latest_cv:
                self._latest_cv.wait_for(lambda: self._latest_seq != seen or not self.running,
                                         timeout=0.5)
                if self._latest_seq == seen:
                    continue
                img, seen = self._latest, self._latest_seq
            try:
                self._publish(img)
            except Exception as exc:  # noqa: BLE001 - a bad frame must not end the page
                print(f"   publish: {exc}", flush=True)

    @contextlib.contextmanager
    def af_feed(self):
        """The camera, for one autofocus: the preview stops, the AF_W_PX x
        AF_H_PX window opens inside the orange box at ~113 fps (AfFeed), and on the
        way out everything the preview had is put back and it restarts. Same
        pixel format and ISP as the preview, so each switch is one 160 ms
        stream start (see AF_W_PX).

        Exposure: the preview's, capped at AF_EXPOSURE_MAX_US so the strip
        runs at its full rate, with the gain raised to keep the brightness,
        but never below 1/AF_LIGHT_LOSS_MAX of the preview's light (in a very
        dim room the strip then runs slower rather than drowning in noise).

        The exposure is switched, and the frame-rate cap lifted, WHILE THE
        PREVIEW STILL STREAMS: its teardown has to wait for a frame per
        buffer (close_stream), and those then come at ~23 fps instead of 8.
        cam_lock is held from the window's switch to the restore, so nothing
        else reaches the camera mid-sweep; it is taken only once the frame
        loop has stopped, which keeps the two from waiting on each other."""
        cam, dev = self.cam, self.dev
        full = self.full                # what __init__ set, never what it reads now
        was_auto = self.auto
        with self.cam_lock:
            exp_us, gain = float(cam.get_exposure_time()), float(cam.get_gain())
            g_hi = float(cam.get_gain_bounds()[1])

        def restore():
            for fn, args in ((cam.set_region, full),
                             (dev.set_boolean_feature_value,
                              ("AcquisitionFrameRateEnable", True)),
                             (cam.set_frame_rate, (FRAME_RATE_HZ,))):
                try:
                    retry(fn, *args)
                except Exception as exc:  # noqa: BLE001 - say it, keep restoring
                    print(f"   autofocus: could not restore the camera ({exc})", flush=True)
            try:
                if was_auto:
                    self.set_auto(True)
                else:
                    self.set_manual(exp_us / 1000.0, gain)
            except Exception as exc:  # noqa: BLE001
                print(f"   autofocus: could not restore exposure ({exc})", flush=True)

        e_af = min(exp_us, max(AF_EXPOSURE_MAX_US, exp_us / AF_LIGHT_LOSS_MAX))
        g_af = min(gain + 20.0 * math.log10(exp_us / e_af), g_hi)
        with self.cam_lock:
            try:
                self.set_auto(False)
                retry(cam.set_exposure_time, e_af)
                retry(cam.set_gain, g_af)
                try:
                    retry(dev.set_boolean_feature_value, "AcquisitionFrameRateEnable", False)
                except Exception:  # noqa: BLE001 - slower without, not wrong
                    pass
            except Exception:
                restore()
                raise
        self._pause_req.set()
        if not self._paused.wait(3.0):
            with self.cam_lock:
                restore()
            self._pause_req.clear()
            raise RuntimeError("the preview stream did not stop")
        self.cam_lock.acquire()
        feed = None
        try:
            win = af_region(self.focus_frac, full[2], full[3])
            retry(cam.set_region, *win)
            feed = AfFeed(cam, e_af / 1e6, win, g_af).start()
            yield feed
        finally:
            if feed is not None:
                feed.stop()
            restore()
            self.cam_lock.release()
            self._pause_req.clear()

    def _publish(self, img):
        h, w = img.shape[:2]
        fx, fy = self.focus_frac
        cx, cy = int(fx * w), int(fy * h)
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = sharpness(grey, cx, cy)
        fy0, fy1, fx0, fx1 = window(h, w, cx, cy, int(min(h, w) * CENTRE_FRAC))
        with self.frame_cv:
            self.focus_grey = grey[fy0:fy1, fx0:fx1].copy()
            self.pub_seq += 1
            self.frame_cv.notify_all()
        self.peak = max(self.peak, sharp)
        y0, y1, x0, x1 = window(h, w, cx, cy, CROP_PX)
        crop = img[y0:y1, x0:x1]
        k = FULL_W / w
        full = cv2.resize(img, (FULL_W, int(h * k)), interpolation=cv2.INTER_AREA)
        # where the crop is, and the frame centre, drawn on the whole frame
        cv2.rectangle(full, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)),
                      (60, 200, 255), 2)
        # and, green inside it, exactly what autofocus measures
        ax, ay, aw, ah = af_box(self.focus_frac, w, h)
        cv2.rectangle(full, (int(ax * k), int(ay * k)), (int((ax + aw) * k), int((ay + ah) * k)),
                      (80, 220, 80), 1)
        cv2.drawMarker(full, (int(w * k / 2), int(h * k / 2)), (80, 220, 80),
                       cv2.MARKER_CROSS, 28, 1)
        ok1, j1 = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 80])
        ok2, j2 = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        exp_us, gain = self._exposure_gain()
        stats = {
            "sharp": round(sharp, 1), "peak": round(self.peak, 1),
            "mean": round(float(grey.mean()), 1),
            "clip_pct": round(100.0 * float((grey >= 250).mean()), 2),
            "exposure_ms": round(exp_us / 1000.0, 2), "gain_db": round(gain, 1),
            "auto": self.auto, "frames": self.frames,
            "focus_px": [cx, cy],
            "exposure_us": round(exp_us, 1),
            "smear_moving_px": round(SHOT_SPEED_MOVING_PXS * exp_us * 1e-6, 2),
            "smear_stopped_px": round(SHOT_SPEED_STOPPED_PXS * exp_us * 1e-6, 2),
            "incomplete": self.incomplete, "restarts": self.restarts, "size": [w, h],
            "t": round(time.time(), 2),
        }
        with self.lock:
            if ok1:
                self.full_jpg = j1.tobytes()
            if ok2:
                self.crop_jpg = j2.tobytes()
            self.stats = stats


# ==========================================================================
# RECORD THIS AIM: the operator's own setup becomes the pointing calibration
# ==========================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
AIM_PATH = os.path.join(HERE, "weld_aim.json")
MOUNT_FILE = os.path.join(HERE, "weld_camera_mount.json")
SNAP_DIR = "/mnt/ssd/weld_captures"
UNITS_M = {"in": 0.0254, "cm": 0.01, "m": 1.0}
GB_TILT_STOP = 30.0     # the firmware's tilt stop, gimbal_driver FW_TILT_UP_MIN_DEG


def _lens_code(lc):
    """The liquid lens's current focus code, or None (no driver, never set)."""
    if lc is None:
        return None
    try:
        lens = lc.snapshot().get("lens") or {}
    except Exception:  # noqa: BLE001
        return None
    code = lens.get("code")
    return None if code is None else int(code)


def record_aim(v, gh, body, lc=None):
    """Pranav, 2026-10-05: "the AMR will be 15 inches from the weld for now
    and i will set the angle the gimbal is supposed to be at so make sure to
    record that tilt angle."

    The AMR parked with the weld square to its side at a TAPED distance, the
    gimbal aimed by hand from this page, the weld clicked (the focus box) and
    focused. From that one setup:

      - the gimbal's MEASURED pan and tilt, the distance, the weld's pixel,
        exposure, gain and a picture are written to weld_aim.json, verbatim
      - the camera's pan and tilt ZEROS are solved (weld_orbit_run.solve_zeros,
        the boresight's own Newton) so that the weld lands at the clicked
        pixel at those measured angles, and written to weld_camera_mount.json,
        which weld_orbit_run reads. So the orbit commands THIS tilt at THIS
        distance, whatever the camera's real height and bracket angle are:
        at the recorded distance any error in those is absorbed exactly.

    The previous mount file is kept as a dated .bak beside it.
    """
    import colour_fusion as CF
    import weld_orbit as W
    import weld_orbit_run as R
    dist = float(body["dist"])
    unit = str(body.get("unit", "in"))
    frm = str(body.get("from", "side"))
    side = str(body.get("side", "left"))
    plate_m = float(body.get("plate_cm", 14.5)) / 100.0
    if not 0.02 <= plate_m <= 1.5:
        raise ValueError("plate size 2-150 cm")
    weld_z = float(body.get("height_cm", 1.0)) / 100.0
    if not 0.0 <= weld_z <= 0.5:
        raise ValueError("weld height 0-50 cm")
    if unit not in UNITS_M or frm not in ("side", "centre") \
            or side not in ("left", "right"):
        raise ValueError("unit in/cm/m, from side/centre, side left/right")
    dist_m = dist * UNITS_M[unit]
    radius = dist_m + (W.HALF_WIDTH_M if frm == "side" else 0.0)
    if not 0.15 <= radius <= 3.0:
        raise ValueError(f"{radius:.3f} m from the AMR's centre is not a "
                         f"distance to orbit at")
    snap = gh.snapshot() if gh is not None else None
    meas = snap["measured"] if snap else (None, None)
    held = snap["target"] if snap else None
    if meas and meas[0] is not None:
        pan, tilt, src = float(meas[0]), float(meas[1]), "measured read-back"
    elif held:
        pan, tilt, src = float(held[0]), float(held[1]), \
            "the angle held from this page (no read-back from the Pi)"
    else:
        raise RuntimeError("no gimbal angle to record: start gimbal_server.py "
                           "on the Pi and aim from this page (Go and hold)")
    # PAST THE STOP IS STILL A MEASUREMENT. The gimbal can only be COMMANDED
    # to 30 deg down; a released servo droops further under the Blackfly (41.6
    # on 2026-10-02, 43.9 and 32.5 on 2026-10-05). The read-back is honest
    # there, so the zeros solved from it are right; what is NOT possible is
    # an orbit that commands that tilt, and the record says so below with the
    # closest circle this camera angle allows. (Refusing it, as a first
    # version did, threw away a real measurement of where the camera points.)
    stop_cmd = GB_TILT_STOP - W.TILT_MARGIN_DEG
    with v.lock:
        st = dict(v.stats)
        full = v.full_jpg
    w_px, h_px = st.get("size", [W.IMAGE_W_PX, W.IMAGE_H_PX])
    u = v.focus_frac[0] * w_px
    vv = v.focus_frac[1] * h_px
    mount0, note0 = R.load_weld_mount(MOUNT_FILE)
    # The weld sits on the plate's TOP, not the floor: Pranav, 2026-10-05,
    # "it's about 1 cm thick". 1 cm in z moved the solved tilt zero 0.66 deg.
    target = (0.0, radius if side == "left" else -radius, weld_z)
    pose = (0.0, 0.0, 0.0)
    pz, tz, res = R.solve_zeros(pose, target, mount0, pan, tilt, u, vv)
    if not (math.isfinite(pz) and math.isfinite(tz)) or res > 5.0:
        raise RuntimeError(f"could not make the geometry fit this aim "
                           f"(residual {res:.1f} px). Is the weld on the side "
                           f"you said, and inside the picture?")
    mount = CF.CameraMount(**dict(mount0.as_dict(), pan_zero_deg=pz,
                                  tilt_zero_deg=tz))
    _p, _t, _lens, slant = W.look_at(pose, target, mount)

    def cmd_tilt(r):
        return W.look_at(pose, (0.0, r if side == "left" else -r, weld_z),
                         mount)[1]

    # The closest circle the gimbal can hold with THIS camera angle: commanded
    # tilt falls as the circle grows, so bisect for the orbit's own limit.
    r_min = radius
    if tilt > stop_cmd:
        lo, hi = radius, 5.0
        if cmd_tilt(hi) <= stop_cmd:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if cmd_tilt(mid) > stop_cmd else (lo, mid)
            r_min = hi
    run_radius = max(radius, r_min)
    run_focus = W.look_at(pose, (0.0, run_radius if side == "left"
                                 else -run_radius, weld_z), mount)[3]
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(SNAP_DIR, exist_ok=True)
    pic = os.path.join(SNAP_DIR, f"aim_{stamp}.jpg")
    if full:
        with open(pic, "wb") as f:
            f.write(full)
    if os.path.exists(MOUNT_FILE):
        os.replace(MOUNT_FILE, f"{MOUNT_FILE}.bak-{stamp}")
    out = dict(mount.as_dict(), pan_zero_deg=round(pz, 4),
               tilt_zero_deg=round(tz, 4), calibrated=False,
               method="taught: the operator's own aim at a weld at a taped "
                      "distance (lens_view.py Record this aim)",
               measured=stamp, residual_px=round(res, 3),
               target=[round(c, 4) for c in target],
               notes="exact at the recorded distance; the camera height and "
                     "lever are tape, so other distances inherit their error. "
                     "A marker boresight overwrites this.")
    with open(MOUNT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    # weld_orbit_run takes everything else from weld_aim.json (apply_aim):
    # the circle, the side, the direction, the plate, and the tilt at the stop
    # when that is what was recorded. Exposure only if it was set by hand.
    cmd = "--mode track" + ("" if st.get("auto") else
                            f" --exposure-us {round(st.get('exposure_us', 0))}"
                            f" --gain-db {st.get('gain_db', 0):.1f}")
    rec = {"recorded": stamp, "distance": dist, "unit": unit,
           "measured_from": frm, "weld_side": side,
           "radius_m": round(radius, 4), "lens_to_weld_m": round(slant, 4),
           "pan_deg": round(pan, 3), "tilt_deg": round(tilt, 3),
           "angle_source": src, "held_target": held,
           "weld_px": [round(u, 1), round(vv, 1)],
           "pan_zero_deg": round(pz, 4), "tilt_zero_deg": round(tz, 4),
           "residual_px": round(res, 3),
           "exposure_us": st.get("exposure_us"), "gain_db": st.get("gain_db"),
           "auto_exposure": st.get("auto"), "sharpness": st.get("sharp"),
           "picture": pic, "mount_file": MOUNT_FILE,
           "closest_radius_m": round(r_min, 4),
           "zone_side_m": round(plate_m, 4),
           "weld_z_m": round(weld_z, 4),
           # THE LIQUID LENS'S FOCUS at this circle: weld_orbit_run sets it for
           # the lap (start_lens), because closing this page switches the lens
           # off and it falls back to a blurred rest focus. None when the lens
           # driver is not connected or was never focused here.
           "lens_code": _lens_code(lc),
           "lens_volts": (None if _lens_code(lc) is None
                          else round(LL.code_volts(_lens_code(lc)), 2)),
           "exposure_warning": (
               f"Exposure {st.get('exposure_us', 0) / 1000:.1f} ms smears the "
               f"weld up to {SHOT_SPEED_MOVING_PXS * st.get('exposure_us', 0) * 1e-6:.0f} px "
               f"while driving (under 1 px wants about 2 ms): turn the light on "
               f"and set the exposure by hand before a driving run, or use "
               f"stop-and-shoot (--pause-s)."
               + (" Auto exposure was ON." if st.get("auto") else "")
               if SHOT_SPEED_MOVING_PXS * st.get("exposure_us", 0) * 1e-6 > 1.0
               else ""),
           "warning": (f"The gimbal is AT its stop in this recording ({tilt:.1f} "
                       f"deg measured). The orbit will hold it there at THIS "
                       f"circle ({radius:.3f} m) and only this one. If the AMR "
                       f"drifts inside the circle the weld drops low in the "
                       f"picture and the stop cannot follow; shots wait until "
                       f"it is centred again. For margin: a {r_min:.3f} m circle "
                       f"(focus {run_focus:.3f} m), or pitch the camera down "
                       f"about {tilt - stop_cmd:.1f} deg on its bracket and "
                       f"record again."
                       if tilt > stop_cmd else ""),
           "previous_mount": note0, "run_args": cmd}
    with open(AIM_PATH, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    return rec


class GimbalHold:
    """The gimbal and its light, held from ONE thread.

    `gimbal_link.NetworkGimbal` is not internally synchronised, so every call
    on it happens here; the page only sets what it wants under a lock.
    """

    def __init__(self, spec, log=print):
        import gimbal_link as GL
        self.g = GL.open_gimbal(spec, log=log)
        self.spec = spec
        self.ok = bool(getattr(self.g, "handshake_ok", True))
        self.lock = threading.Lock()
        self.target = None             # (pan, tilt) held, or None
        self.light = 0
        self.meas = (None, None)
        self.light_state = "off"
        self._sent_light = None
        self._light_t = 0.0
        self._light_since = None
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def want(self, target=None, light=None, release=False):
        with self.lock:
            if release:
                self.target = None
            elif target is not None:
                self.target = (float(target[0]), float(target[1]))
            if light is not None:
                self.light = max(0, min(255, int(light)))

    def _loop(self):
        while self.running:
            now = time.monotonic()
            with self.lock:
                tgt, lv = self.target, self.light
            try:
                if tgt is not None:
                    self.g.set_target(tgt[0], tgt[1], confirm=False)
                if lv != self._sent_light or (lv > 0 and now - self._light_t
                                              >= LIGHT_RESEND_S):
                    if lv != self._sent_light:
                        self._light_since = now
                    self.g.set_light(lv)
                    self._sent_light, self._light_t = lv, now
                pan, tilt, _t = self.g.read()
                self.meas = (pan, tilt)
                got, mine = self.g.light_state()
                if lv == 0 and not mine:
                    self.light_state = "off"
                elif mine and got == lv:
                    self.light_state = "on" if lv > 0 else "off"
                elif self._light_since is not None and now - self._light_since > 1.5:
                    self.light_state = ("NOT CONFIRMED: the Pi runs an older "
                                        "gimbal_server.py without the light")
                else:
                    self.light_state = "asking"
            except Exception as exc:  # noqa: BLE001
                self.light_state = f"gimbal error: {exc}"
            time.sleep(GIMBAL_HOLD_S)

    def snapshot(self):
        with self.lock:
            tgt, lv = self.target, self.light
        return {"connected": self.ok, "spec": self.spec,
                "target": tgt, "measured": self.meas,
                "light": lv, "light_state": self.light_state}

    def close(self):
        self.running = False
        self._thread.join(timeout=2.0)
        try:
            for _ in range(3):
                self.g.set_light(0)
                time.sleep(0.05)
            self.g.close()
        except Exception:  # noqa: BLE001
            pass


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lens view</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#111; color:#ddd; font:15px/1.4 system-ui,sans-serif; }
 header { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center;
          padding:10px 16px; background:#1b1b1b; position:sticky; top:0; z-index:2; }
 .big { font:600 26px/1 ui-monospace,monospace; color:#fff; }
 .lab { font-size:12px; color:#999; text-transform:uppercase; letter-spacing:.06em; }
 .bar { position:relative; width:220px; height:14px; background:#2a2a2a; border-radius:7px; }
 .fill { position:absolute; left:0; top:0; bottom:0; background:#3fbf6f; border-radius:7px; }
 .peak { position:absolute; top:-3px; bottom:-3px; width:3px; background:#ffcc33; }
 button { font:inherit; padding:6px 11px; border-radius:8px; border:1px solid #444;
          background:#262626; color:#eee; cursor:pointer; }
 button.on { background:#3fbf6f; color:#111; border-color:#3fbf6f; }
 button:disabled, input:disabled { opacity:.4; cursor:default; }
 input[type=number] { width:5.5em; font:inherit; padding:5px 6px; border-radius:6px;
          border:1px solid #444; background:#1d1d1d; color:#eee; }
 input[type=range] { width:140px; }
 .panel { display:flex; flex-wrap:wrap; gap:10px 22px; padding:10px 16px;
          background:#161616; border-bottom:1px solid #262626; }
 .grp { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
 .grp > .lab { width:100%; }
 main { display:flex; flex-wrap:wrap; gap:12px; padding:12px 16px; }
 figure { margin:0; flex:1 1 420px; min-width:0; }
 figcaption { font-size:12px; color:#999; margin-bottom:4px; }
 img { width:100%; height:auto; display:block; background:#000; }
 #full { cursor:crosshair; }
 #crop { image-rendering:pixelated; }
 .warn { color:#ffb347; } .ok { color:#3fbf6f; } .bad { color:#ff6b6b; }
 code { background:#222; padding:2px 6px; border-radius:5px; color:#fff; }
</style></head><body>
<header>
 <div><div class="lab">sharpness at the box</div><div class="big" id="sharp">-</div></div>
 <div><div class="lab">peak <span id="peakv">-</span></div>
      <div class="bar"><div class="fill" id="fill"></div><div class="peak" id="pk"></div></div></div>
 <div><div class="lab">brightness</div><div class="big" id="mean">-</div></div>
 <div><div class="lab">exposure / gain</div><div id="eg">-</div></div>
 <div><div class="lab">smear at a shot</div><div id="smear">-</div></div>
 <button id="reset">Reset peak</button>
 <div id="note" class="warn"></div>
</header>
<div class="panel">
 <div class="grp"><div class="lab">exposure (camera)</div>
  <button id="ae">Auto</button>
  <input id="exp" type="number" step="0.1" min="0.02" value="2.0"> ms
  <input id="gain" type="number" step="0.5" min="0" value="12"> dB
  <button id="setx">Set</button>
 </div>
 <div class="grp" style="width:100%"><div class="lab">liquid lens <span id="lnstate"></span></div>
  <button id="afb" title="after a good focus, refocuses near it; the whole range if the peak is not there">Autofocus</button>
  <button id="aff" title="the whole range, every time">Full sweep</button>
  <button data-ls="-16">-16</button><button data-ls="-4">-4</button>
  <input id="lcode" type="range" min="0" max="1023" step="1" style="width:220px">
  <button data-ls="4">+4</button><button data-ls="16">+16</button>
  <span id="lcodev">-</span>
  <svg id="lcurve" viewBox="0 0 300 40" preserveAspectRatio="none"
       style="width:220px;height:40px;background:#1d1d1d;border-radius:6px"></svg>
  <span id="afmsg"></span>
 </div>
 <div class="grp"><div class="lab">gimbal <span id="gstate"></span></div>
  pan <input id="pan" type="number" step="0.5" value="80">
  tilt <input id="tilt" type="number" step="0.5" value="30">
  <button id="aim">Go and hold</button>
  <button data-n="pan,1">pan +1</button><button data-n="pan,-1">pan -1</button>
  <button data-n="tilt,1">down 1</button><button data-n="tilt,-1">up 1</button>
  <button id="pl">Weld left</button><button id="pr">Weld right</button>
  <button id="pa">Recorded aim</button>
  <button id="rel">Release</button>
 </div>
 <div class="grp"><div class="lab">light <span id="lstate"></span></div>
  <button id="lon">On</button><button id="loff">Off</button>
  <input id="lv" type="range" min="0" max="255" value="255"> <span id="lvv">255</span>
 </div>
 <div class="grp"><div class="lab">record this aim (AMR parked, weld clicked and focused)</div>
  weld <input id="dist" type="number" step="0.5" value="50">
  <select id="unit"><option value="cm">cm</option><option value="in">in</option></select>
  from the AMR's <select id="from"><option value="centre">centre (the circle's radius)</option><option value="side">side</option></select>,
  on its <select id="wside"><option value="left">left</option><option value="right">right</option></select>,
  plate up to <input id="plate" type="number" step="0.5" value="14.5"> cm,
  weld <input id="height" type="number" step="0.1" value="1.0"> cm up
  <button id="rec">Record this aim</button>
 </div>
 <div class="grp"><div class="lab">for the run (nothing here is saved to the camera)</div>
  <code id="args">-</code>
 </div>
 <div class="grp" style="width:100%"><div class="lab">last recording</div>
  <span id="recout">none yet</span>
 </div>
</div>
<main>
 <figure><figcaption>WHOLE FRAME: click to move the focus box (orange). Green
  cross = frame centre.</figcaption><img id="full" alt=""></figure>
 <figure><figcaption>THE FOCUS BOX AT 1:1 (judge focus here)</figcaption>
  <img id="crop" alt=""></figure>
</main>
<script>
const $ = id => document.getElementById(id);
const post = (u, body) => fetch(u, {method: 'POST',
  headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
function chain(img, url) {          // reload each image only once it has loaded
  const next = () => setTimeout(() => { img.src = url + '?t=' + Date.now(); }, 60);
  img.onload = next; img.onerror = () => setTimeout(next, 500); next();
}
chain($('crop'), '/crop.jpg'); chain($('full'), '/full.jpg');
$('full').onclick = ev => {
  const r = $('full').getBoundingClientRect();
  post('/focus', {x: (ev.clientX - r.left) / r.width, y: (ev.clientY - r.top) / r.height});
};
$('ae').onclick = () => post('/ae').then(r => r.json()).then(j => { lastNote = j.note || ''; }).catch(() => {});
$('reset').onclick = () => post('/reset');
let lastNote = '';
const say = r => r.json().then(j => { lastNote = j.note || ''; }).catch(() => {});
$('setx').onclick = () => post('/exposure', {ms: +$('exp').value, db: +$('gain').value}).then(say);
const aim = () => post('/gimbal', {pan: +$('pan').value, tilt: +$('tilt').value});
$('aim').onclick = aim;
document.querySelectorAll('[data-n]').forEach(b => b.onclick = () => {
  const [k, d] = b.dataset.n.split(','); $(k).value = (+$(k).value + +d).toFixed(1); aim();
});
$('pl').onclick = () => { $('pan').value = 80; $('tilt').value = 30; aim(); };
$('pr').onclick = () => { $('pan').value = -80; $('tilt').value = 30; aim(); };
$('rel').onclick = () => post('/gimbal', {release: true});
$('pa').onclick = () => fetch('/aim.json').then(r => r.json()).then(a => {
  const t = a.held_target || [a.pan_deg, Math.min(a.tilt_deg, 30)];
  if (t[0] == null) { lastNote = 'no recorded aim yet'; return; }
  $('pan').value = (+t[0]).toFixed(1); $('tilt').value = (+t[1]).toFixed(1); aim();
});
let lsliding = false;
$('afb').onclick = () => post('/autofocus').then(say);
$('aff').onclick = () => post('/autofocus', {full: true}).then(say);
document.querySelectorAll('[data-ls]').forEach(b => b.onclick = () => post('/lens', {step: +b.dataset.ls}).then(say));
$('lcode').oninput = () => { lsliding = true; };
$('lcode').onchange = () => post('/lens', {code: +$('lcode').value}).then(say).then(() => { lsliding = false; });
function lensUi(L, A) {
  if (L && L.present && L.awake === false) {
    $('lnstate').textContent = '(bus ' + L.bus + ', ' + L.addr + ': ' + L.error + ')';
    $('lnstate').className = 'bad';
    document.querySelectorAll('#afb,#aff,[data-ls],#lcode').forEach(e => e.disabled = true);
    $('afmsg').textContent = A && A.state === 'failed' ? A.msg : '';
    $('afmsg').className = 'bad';
    return;
  }
  if (!L || !L.present) {
    $('lnstate').textContent = L === null ? '(off: started with --lens none)' :
      '(driver NOT found on I2C bus 1 or 7 at 0x77: wire its JST to pin 1 3.3 V, 6 GND, 27 SDA, 28 SCL)';
    $('lnstate').className = L === null ? '' : 'bad';
    document.querySelectorAll('#afb,#aff,[data-ls],#lcode').forEach(e => e.disabled = true);
    return;
  }
  const run = A.state === 'running';
  $('lnstate').textContent = '(bus ' + L.bus + ', ' + L.addr + ', ' + (L.temp_c ?? '-') + ' C'
    + (L.faults && L.faults.length ? '; driver reports: ' + L.faults.join('; ') : '') + ')';
  $('lnstate').className = L.faults && L.faults.length ? 'bad' : 'ok';
  document.querySelectorAll('#afb,#aff,[data-ls],#lcode').forEach(e => e.disabled = run);
  if (!lsliding && L.code != null) $('lcode').value = L.code;
  $('lcodev').textContent = L.code != null ? 'code ' + L.code + ' = ' + L.volts + ' V' : '-';
  const how = A.mode === 'fast'
    ? ' in ' + A.seconds + ' s (' + (A.camera ? A.camera.fps + ' fps, ' : '') + A.frames
      + ' frames moving, ' + A.points + ' settled, lens lag ' + A.lag_ms + ' ms'
      + (A.local ? ', refocus' : A.local_missed ? ', refocus missed: whole range' : '') + ')'
    : ', ' + A.points + ' points in ' + A.seconds + ' s';
  $('afmsg').textContent = run ? 'focusing...' :
    A.state === 'done' ? A.msg + how :
    A.state === 'failed' ? A.msg : '';
  $('afmsg').className = A.state === 'failed' ? 'bad' : A.state === 'done' ? 'ok' : 'warn';
  const c = A.curve || [];
  if (!c.length) { $('lcurve').innerHTML = ''; return; }
  const m = Math.max(...c.map(p => p[1])) || 1;
  const x = v => (v / 1023 * 300).toFixed(1), y = v => (38 - v / m * 35).toFixed(1);
  $('lcurve').innerHTML = '<polyline fill="none" stroke="#3fbf6f" stroke-width="1.5" points="'
    + c.map(p => x(p[0]) + ',' + y(p[1])).join(' ') + '"/>'
    + (A.best != null ? '<line x1="' + x(A.best) + '" x2="' + x(A.best) + '" y1="0" y2="40" stroke="#ffcc33"/>' : '');
}
$('lv').oninput = () => { $('lvv').textContent = $('lv').value; };
$('lv').onchange = () => post('/light', {level: +$('lv').value});
$('lon').onclick = () => post('/light', {level: +$('lv').value || 255});
$('loff').onclick = () => post('/light', {level: 0});
$('rec').onclick = () => post('/record', {dist: +$('dist').value, unit: $('unit').value,
    from: $('from').value, side: $('wside').value, plate_cm: +$('plate').value,
    height_cm: +$('height').value})
  .then(r => r.json()).then(j => {
    if (!j.ok) { $('recout').textContent = 'NOT recorded: ' + j.note; $('recout').className = 'bad'; return; }
    const r = j.record;
    $('recout').className = 'ok';
    $('recout').innerHTML = 'Recorded ' + r.recorded + ': pan ' + r.pan_deg.toFixed(2) + ', tilt '
      + r.tilt_deg.toFixed(2) + ' (' + r.angle_source + ') at ' + r.radius_m.toFixed(3)
      + ' m from the AMR centre; lens to weld ' + r.lens_to_weld_m.toFixed(3) + ' m; camera tilt zero '
      + r.tilt_zero_deg.toFixed(2) + ' deg.<br>Run with: <code>weld_orbit_run.py ' + r.run_args + '</code>'
      + (r.warning ? '<br><span class="bad">' + r.warning + '</span>' : '')
      + (r.exposure_warning ? '<br><span class="warn">' + r.exposure_warning + '</span>' : '');
  }).catch(e => { $('recout').textContent = 'NOT recorded: ' + e; $('recout').className = 'bad'; });
let seeded = false;
async function poll() {
  try {
    const s = await (await fetch('/stats.json')).json();
    $('sharp').textContent = s.sharp.toFixed(1);
    $('peakv').textContent = s.peak.toFixed(1);
    const top = Math.max(s.peak * 1.15, 1);
    $('fill').style.width = Math.min(100, 100 * s.sharp / top) + '%';
    $('pk').style.left = Math.min(100, 100 * s.peak / top) + '%';
    $('mean').textContent = s.mean.toFixed(0) + ' / 255';
    $('eg').textContent = s.exposure_ms.toFixed(2) + ' ms, ' + s.gain_db.toFixed(1) + ' dB';
    $('smear').textContent = s.smear_moving_px.toFixed(1) + ' px driving, '
      + s.smear_stopped_px.toFixed(2) + ' px stopped';
    $('smear').className = s.smear_moving_px > 1.0 ? 'warn' : 'ok';
    $('ae').textContent = s.auto ? 'Auto (on): click to hold' : 'Held: click for auto';
    $('ae').className = s.auto ? '' : 'on';
    if (!seeded && isFinite(s.exposure_ms)) {
      $('exp').value = s.exposure_ms.toFixed(2); $('gain').value = s.gain_db.toFixed(1); seeded = true;
    }
    $('args').textContent = '--exposure-us ' + Math.round(s.exposure_us)
      + ' --gain-db ' + s.gain_db.toFixed(1) + (s.auto ? '   (auto is ON: hold it first)' : '');
    const g = s.gimbal;
    if (g) {
      const m = g.measured || [];
      $('gstate').textContent = !g.connected ? '(NOT connected to ' + g.spec + ')' :
        m[0] == null ? '(NO ANGLE from the Pi: is gimbal_server.py running there?)' :
        '(measured pan ' + m[0].toFixed(1) + ' tilt ' + m[1].toFixed(1)
        + (g.target ? ', HOLDING' : ', released') + ')';
      $('gstate').className = m[0] == null ? 'bad' : '';
      $('lstate').textContent = '(' + g.light_state + ')';
      $('lstate').className = g.light_state.startsWith('NOT') ? 'bad' : '';
    } else { $('gstate').textContent = '(off: started with --gimbal none)'; }
    lensUi(s.lens, s.af || {});
    const n = [];
    if (s.clip_pct > 2) n.push(s.clip_pct + '% clipped: too bright');
    if (s.mean < 40) n.push('dark: open the iris, more light, or more exposure');
    if (s.auto) n.push('hold exposure before judging focus');
    if (lastNote) n.push(lastNote);
    $('note').textContent = n.join('  |  ');
  } catch (e) { $('note').textContent = 'no connection to the Jetson'; }
  setTimeout(poll, 250);
}
poll();
</script></body></html>"""


def make_handler(v, gh=None, lc=None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._send(200, "text/html; charset=utf-8", PAGE.encode())
            with v.lock:
                full, crop, stats = v.full_jpg, v.crop_jpg, dict(v.stats)
            if p == "/full.jpg" and full:
                return self._send(200, "image/jpeg", full)
            if p == "/crop.jpg" and crop:
                return self._send(200, "image/jpeg", crop)
            if p == "/aim.json":
                try:
                    with open(AIM_PATH, "r", encoding="utf-8") as f:
                        return self._send(200, "application/json",
                                          f.read().encode())
                except OSError:
                    return self._send(404, "application/json", b"{}")
            if p == "/stats.json":
                stats["gimbal"] = gh.snapshot() if gh is not None else None
                stats.update(lc.snapshot() if lc is not None else {"lens": None, "af": {}})
                return self._send(200, "application/json",
                                  json.dumps(stats).encode())
            return self._send(404, "text/plain", b"not yet")

        def do_POST(self):
            p = self.path.split("?")[0]
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(min(n, 4096)).decode() or "{}") \
                    if n > 0 else {}
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, "text/plain", b"bad json")
            note = ""
            try:
                if p == "/ae":
                    v.set_auto(not v.auto)
                elif p == "/reset":
                    v.peak = 0.0
                elif p == "/exposure":
                    note = v.set_manual(body.get("ms"), body.get("db"))
                elif p == "/focus":
                    x, y = float(body["x"]), float(body["y"])
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        raise ValueError
                    v.focus_frac = (x, y)
                    v.peak = 0.0        # a new place, a new peak
                elif p == "/gimbal" and gh is not None:
                    if body.get("release"):
                        gh.want(release=True)
                    else:
                        gh.want(target=(float(body["pan"]), float(body["tilt"])))
                elif p == "/light" and gh is not None:
                    gh.want(light=int(body.get("level", 0)))
                elif p in ("/lens", "/autofocus"):
                    if lc is None:
                        return self._send(409, "application/json", json.dumps(
                            {"ok": False, "note": "started with --lens none"}).encode())
                    if p == "/autofocus":
                        ok, msg = lc.start_autofocus(full=bool(body.get("full")))
                        note = "" if ok else msg
                    else:
                        code = int(body["code"]) if "code" in body else None
                        step = int(body["step"]) if "step" in body else None
                        if code is None and step is None:
                            raise ValueError("want code or step")
                        ok = lc.set(code=code, step=step) is not None
                        note = "" if ok else ("autofocus is sweeping" if lc.af.get(
                            "state") == "running" else "the liquid lens driver is not connected")
                    return self._send(200 if ok else 409, "application/json", json.dumps(
                        {"ok": ok, "note": note}).encode())
                elif p == "/record":
                    rec = record_aim(v, gh, body, lc=lc)
                    return self._send(200, "application/json",
                                      json.dumps({"ok": True, "record": rec}).encode())
                else:
                    return self._send(404, "text/plain", b"no")
            except (KeyError, TypeError, ValueError) as exc:
                return self._send(400, "application/json", json.dumps(
                    {"ok": False, "note": f"bad values: {exc}"}).encode())
            except Exception as exc:  # noqa: BLE001
                # The camera refused even after retries. Say so on the page
                # rather than dropping the connection.
                msg = (str(exc) if p == "/record"
                       else f"the camera refused it: {exc}")
                return self._send(500, "application/json",
                                  json.dumps({"ok": False, "note": msg}).encode())
            return self._send(200, "application/json",
                              json.dumps({"ok": True, "note": note}).encode())
    return H


def addresses(port):
    out = []
    try:
        txt = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True,
                             text=True, timeout=2).stdout
        for line in txt.splitlines():
            ip = line.split()[3].split("/")[0]
            if not ip.startswith("127."):
                out.append(f"http://{ip}:{port}/")
    except Exception:  # noqa: BLE001
        out.append(f"http://{socket.gethostname()}:{port}/")
    # LAN first, Tailscale (100.64.0.0/10) last, as twin_server prints them.
    return sorted(out, key=lambda u: u.split("//")[1].startswith("100."))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--open", action="store_true",
                    help="also open a browser window on the Jetson's screen (:0)")
    ap.add_argument("--gimbal", default=DEFAULT_GIMBAL,
                    help="the Pi's gimbal_server, or 'none' for camera only")
    ap.add_argument("--lens", default="1,7",
                    help="I2C buses to look for the liquid lens driver on, in order "
                         "(default 1,7), or 'none'")
    ap.add_argument("--slow-af", action="store_true",
                    help="autofocus with the 2026-10-14 sweep on the preview stream "
                         "(~14 s) instead of the 200 fps window (WELD_INSPECTION.md 8.33)")
    args = ap.parse_args()

    v = Viewer()
    threading.Thread(target=v.run, daemon=True).start()
    gh = None
    if args.gimbal and args.gimbal.lower() != "none":
        try:
            gh = GimbalHold(args.gimbal)
            if not gh.ok:
                print(f"   gimbal: {args.gimbal} did not answer; is "
                      f"gimbal_server.py running on the Pi? The page still works "
                      f"for the camera.")
        except Exception as exc:  # noqa: BLE001
            print(f"   gimbal: could not open {args.gimbal}: {exc}")
            gh = None
    lc = None
    if args.lens.lower() != "none":
        buses = tuple(int(b) for b in args.lens.split(","))

        def moved():
            v.peak = 0.0            # a new focus, a new peak for the meter
        lc = LL.LensControl(finder=lambda: LL.find_lens(buses), grab=v.fresh_crops,
                            hold=v.hold_for_sweep, on_moved=moved,
                            fast=None if args.slow_af else v.af_feed).start_watch()
        print(f"   liquid lens: looking for its driver on I2C bus "
              f"{' and '.join(map(str, buses))} at 0x{LL.LENS_ADDR:02x}")
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(v, gh, lc))
    print("lens view, open any of:")
    for u in addresses(args.port):
        print(f"   {u}")
    for n in v.notes:
        print(f"   (camera setting not applied: {n})")
    if BF.CAMERA_UPSIDE_DOWN:
        print("   picture turned 180 deg: the camera is mounted upside down "
              "(blackfly.CAMERA_UPSIDE_DOWN)")
    if args.open:
        env = dict(os.environ, DISPLAY=":0")
        try:
            subprocess.Popen(["firefox", "--new-window",
                              f"http://localhost:{args.port}/"], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:  # noqa: BLE001
            print(f"   (could not open a window: {exc})")
    print("Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        v.running = False
        if lc is not None:
            lc.close()          # lens output off: it relaxes to its rest focus
        if gh is not None:
            gh.close()          # light off; the Pi parks the camera after 2 s
        srv.server_close()


if __name__ == "__main__":
    main()
