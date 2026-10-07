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
POP_TIMEOUT_US = 2_000_000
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
        # ASYNC: SYNC mode delivers only the 52-byte leader on this Jetson
        # (blackfly_probe.py, WELD_INSPECTION.md 3a).
        if hasattr(self.dev, "set_usb_mode"):
            self.dev.set_usb_mode(Aravis.UvUsbMode.ASYNC)
        self.cam.set_pixel_format_from_string("BGR8")
        try:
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
        self.running = True

    def set_auto(self, on):
        """Auto exposure and gain on or off. Through Aravis's own call first,
        then by the GenICam names, because after one refused write the
        convenience call was seen to report "No available entry found in
        ExposureAuto" for a value the camera has."""
        mode = Aravis.Auto.CONTINUOUS if on else Aravis.Auto.OFF
        name = "Continuous" if on else "Off"
        try:
            retry(self.cam.set_exposure_time_auto, mode)
        except Exception:  # noqa: BLE001
            retry(self.dev.set_string_feature_value, "ExposureAuto", name)
        try:
            retry(self.cam.set_gain_auto, mode)
        except Exception:  # noqa: BLE001
            try:
                retry(self.dev.set_string_feature_value, "GainAuto", name)
            except Exception:  # noqa: BLE001
                pass
        self.auto = bool(on)

    def set_manual(self, exposure_ms=None, gain_db=None):
        """Auto off, then the values asked for, clamped to the camera's own
        bounds. Returns a note if a value had to be clamped."""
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

    def run(self):
        stream = self.cam.create_stream(None, None)
        payload = self.cam.get_payload()
        for _ in range(6):
            stream.push_buffer(Aravis.Buffer.new_allocate(payload))
        self.cam.start_acquisition()
        try:
            while self.running:
                buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
                if buf is None:
                    continue
                if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                    self.incomplete += 1
                    stream.push_buffer(buf)
                    continue
                w, h = buf.get_image_width(), buf.get_image_height()
                img = np.frombuffer(buf.get_data(), np.uint8).reshape(h, w, 3).copy()
                stream.push_buffer(buf)
                self.frames += 1
                self._publish(img)
        finally:
            self.cam.stop_acquisition()

    def _publish(self, img):
        h, w = img.shape[:2]
        fx, fy = self.focus_frac
        cx, cy = int(fx * w), int(fy * h)
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = sharpness(grey, cx, cy)
        self.peak = max(self.peak, sharp)
        y0, y1, x0, x1 = window(h, w, cx, cy, CROP_PX)
        crop = img[y0:y1, x0:x1]
        k = FULL_W / w
        full = cv2.resize(img, (FULL_W, int(h * k)), interpolation=cv2.INTER_AREA)
        # where the crop is, and the frame centre, drawn on the whole frame
        cv2.rectangle(full, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)),
                      (60, 200, 255), 2)
        cv2.drawMarker(full, (int(w * k / 2), int(h * k / 2)), (80, 220, 80),
                       cv2.MARKER_CROSS, 28, 1)
        ok1, j1 = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 80])
        ok2, j2 = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        try:
            exp_us = float(self.cam.get_exposure_time())
            gain = float(self.cam.get_gain())
        except Exception:  # noqa: BLE001
            exp_us, gain = float("nan"), float("nan")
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
            "incomplete": self.incomplete, "size": [w, h],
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


def record_aim(v, gh, body):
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


def make_handler(v, gh=None):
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
                elif p == "/record":
                    rec = record_aim(v, gh, body)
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
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(v, gh))
    print("lens view, open any of:")
    for u in addresses(args.port):
        print(f"   {u}")
    for n in v.notes:
        print(f"   (camera setting not applied: {n})")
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
        if gh is not None:
            gh.close()          # light off; the Pi parks the camera after 2 s
        srv.server_close()


if __name__ == "__main__":
    main()
