"""measure_camera_capture.py - what the D455 can actually do, for the DGX.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_camera_capture.py

No ROS, no motors, no tank. It opens the camera, measures, prints tables and
lets go. Nothing it does can move the robot: it reads image streams and sets
IMAGE options on the colour sensor, and it puts every one of them back.

WHY IT EXISTS. The recording that `camera_session.py` writes is about to feed
a 3D GAUSSIAN SPLATTING reconstruction, which is a far harder customer than
tinting a 4 cm voxel. Splatting fits ONE photometric model to the whole
session, so it takes any brightness change between two views of the same wall
and explains it with geometry it invents - floaters, haze, a wall that is two
walls. The capture settings that are invisible when the picture is only used
to tint a voxel are the whole ball game here:

    AUTO EXPOSURE      the same wall is a different colour in two frames
    AUTO WHITE BALANCE the same wall is a different HUE in two frames
    MOTION BLUR        a rolling shutter on a turning tank
    RESOLUTION         848x480 was chosen for a Wi-Fi link that no longer
                       carries the frames (CLAUDE.md 27.6f)
    JPEG               q85 was chosen to fit 74 Mbps down that same link

IT PRINTS TABLES AND HAS NO VERDICT IN IT. CLAUDE.md 19.3: three instrumented
tests in a row disagreed with the operator about the near field, and the tool
that got the answer on its first clean run had no test, no threshold and no
conclusion - it printed the distribution and a human looked at it. Every
column below is a raw measurement, and the interpretation is in the report
this feeds, not in an `if`.

-- THE PHASES, AND WHICH ONES NEED A HUMAN --------------------------------

    l  latch        pi_camera_node's own --lock-exposure, run against the
                    real room: does the locked pair reproduce the picture
                    auto exposure was producing.
    d  device       name, firmware, USB link speed, and every capture option
                    the sensors actually SUPPORT with its range. No streaming.
    p  profiles     which colour+depth combinations start, and the fps and
                    USB bytes each one really achieves. This is the phase
                    that needs the camera and cannot be looked up.
    e  exposure     how long auto exposure takes to settle, what it settles
                    on, and whether latching those values holds them.
    f  flicker      brightness stability at fixed exposure. Mains lighting
                    beats against the shutter unless the exposure is a whole
                    number of mains half-cycles, and a locked exposure that
                    flickers is worse for splatting than auto exposure.
    b  blur         variance of Laplacian per frame, still and then moving.
                    NEEDS A HUMAN to move the camera when prompted.
    j  jpeg         size, encode time and PSNR against the original, over a
                    quality sweep, on REAL frames of the real room.
    i  emitter      whether the depth projector's dots show up in the COLOUR
                    image. If they do they get baked into the reconstruction.

    --phase dpefbji   is the default (all of them)
    --phase p         just the one you want
    --no-prompt       skips the parts that ask a human to do something

-- IF IT SAYS THE CAMERA IS BUSY ------------------------------------------

librealsense gives ONE process the device. `run_tank.sh --camera local` and
`control_node_v3.py --camera local` both hold it for as long as they run, so
this cannot measure anything while the tank node is up. That case is detected
and named rather than being left as a librealsense backtrace.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 is not installed in this interpreter.\n"
             "  use /mnt/ssd/tank_venv/bin/python")

try:
    import cv2
except ImportError:                                 # pragma: no cover
    cv2 = None

# ONE definition of the exposure unit deduction, shared with the code that
# will act on these numbers. A bench tool that guesses the unit differently
# from the node measures a different camera than the one that ships.
from pi_camera_node import exposure_unit_us

# What the shipped code does today, so every table has the current operating
# point in it rather than only the alternatives. pi_camera_node.WIDTH/HEIGHT
# and camera_client.LocalCamera's defaults are both this.
CUR_W, CUR_H, CUR_FPS = 848, 480, 30

# The colour+depth combinations worth trying, in the order they are worth
# considering for splatting. Depth does not have to match colour: the node
# runs rs.align(color), so depth is resampled into the colour frame anyway,
# and a lower depth resolution costs USB bandwidth rather than geometry.
# Anything the device does not offer is printed as SKIP rather than silently
# dropped, because "not offered" and "not tried" are different answers.
#
# The RAW USB payload each one needs, which is arithmetic on the pixel counts
# (w*h*3 for bgr8, w*h*2 for z16) and not a measurement - the measurement is
# the `raw Mbps` column below, which uses the fps actually achieved:
#
#     colour        depth        colour Mbps  depth  total
#     848x480@30    848x480@30       293       195    488   <- ships today
#     1280x720@30   848x480@30       664       195    859   2.26x the pixels
#     1280x720@30   1280x720@30      664       442   1106
#     1280x800@30   848x480@30       737       195    933   2.52x the pixels
#     1920x1080@30  848x480@30      1493       195   1688
#     1920x1080@15  848x480@15       746        98    844
#
# USB 3 gen 1 is 5 Gbps nominal and rather less in practice, so the totals are
# not obviously out of reach and are not obviously in it either. That is the
# whole reason this phase measures rather than reasons.
COMBOS: Sequence[Tuple[int, int, int, int, int, int]] = (
    # colour w, h, fps,      depth w, h, fps
    (640, 480, 30, 640, 480, 30),
    (848, 480, 30, 848, 480, 30),      # what ships today
    (848, 480, 60, 848, 480, 60),
    (1280, 720, 30, 848, 480, 30),     # more colour pixels, same depth cost
    (1280, 720, 30, 1280, 720, 30),
    (1280, 720, 15, 1280, 720, 15),
    (1280, 800, 30, 848, 480, 30),
    (1920, 1080, 30, 848, 480, 30),
    (1920, 1080, 15, 848, 480, 15),
)

# Exposures to hold the shutter at while measuring flicker. The two that
# matter are the mains half-periods: 1/120 s = 8333 us under 60 Hz lighting
# and 1/100 s = 10000 us under 50 Hz. An exposure that is a whole number of
# half-cycles integrates the same amount of light every frame however the
# frame lands against the mains phase; one that is not, does not.
FLICKER_US: Sequence[int] = (2000, 4000, 6000, 8333, 10000, 16667)


# --------------------------------------------------------------------------
# opening the device, and saying so plainly when it is held elsewhere
# --------------------------------------------------------------------------

def _who_has_it() -> str:
    """Best effort at naming the process holding the camera. Never raises."""
    try:
        out = subprocess.run(
            ["pgrep", "-af", "control_node_v3|run_tank|pi_camera_node|"
                             "realsense-viewer|rs-"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""
    return out


def busy_and_exit(e: Exception) -> None:
    print()
    print("=" * 74)
    print("THE CAMERA IS ALREADY OPEN IN ANOTHER PROCESS.")
    print("=" * 74)
    print("librealsense gives one process exclusive use of the device, so")
    print("nothing here can measure while the tank node is up.")
    who = _who_has_it()
    if who:
        print("\nprocesses that hold it, if any of these are running:")
        for line in who.splitlines():
            print("   " + line)
    print("\nStop that process, run this, then start it again. Nothing here")
    print("writes to the camera's calibration or to any file.")
    print(f"\nlibrealsense said: {e}")
    raise SystemExit(2)


def open_pipeline(cw: int, ch: int, cfps: int, dw: int, dh: int, dfps: int):
    """Start colour+depth. Returns (pipeline, profile) or raises RuntimeError."""
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)
    cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
    prof = pipe.start(cfg)
    return pipe, prof


def colour_sensor(profile):
    for s in profile.get_device().query_sensors():
        for p in s.get_stream_profiles():
            if p.stream_type() == rs.stream.color:
                return s
    return None


def depth_sensor(profile):
    try:
        return profile.get_device().first_depth_sensor()
    except Exception:
        return None


# --------------------------------------------------------------------------
# small helpers, each measuring one thing
# --------------------------------------------------------------------------

def _opt(sensor, option) -> Optional[float]:
    try:
        if sensor is None or not sensor.supports(option):
            return None
        return float(sensor.get_option(option))
    except Exception:
        return None


def _set(sensor, option, value) -> bool:
    try:
        if sensor is None or not sensor.supports(option):
            return False
        sensor.set_option(option, float(value))
        return True
    except Exception:
        return False


def _exp_raw(sensor, option, us: float) -> Optional[float]:
    """Write an exposure given in MICROSECONDS, in the option's own units.

    The colour sensor is a UVC device to the host and its exposure option is
    in units of 100 us with a range of about 1..10000, i.e. up to one second.
    The depth sensor's is in microseconds. Both are called `exposure`, both
    are integers, and taking one for the other is a factor of 100 on the
    shutter - which in this table would read as "every exposure saturates".
    """
    try:
        unit = exposure_unit_us(float(sensor.get_option_range(option).max))
    except Exception:
        unit = 1.0
    raw = max(1.0, round(us / unit))
    if not _set(sensor, option, raw):
        return None
    return raw


def _meta(frame, key) -> Optional[float]:
    """A per-frame value from the frame's own metadata.

    Preferred over polling the sensor option, because the option says what the
    sensor is set to NOW and the metadata says what THIS frame was taken with.
    On a converging auto exposure those are different numbers, and the whole
    point of the exposure phase is the difference.
    """
    try:
        if frame.supports_frame_metadata(key):
            return float(frame.get_frame_metadata(key))
    except Exception:
        pass
    return None


def _mean_luma(bgr: np.ndarray) -> float:
    # Rec.601 luma, the same weighting a person's impression of "brighter"
    # follows. A plain channel mean would call a colour shift a brightness
    # change, and this phase has to keep those two apart.
    b = bgr[..., 0].astype(np.float32)
    g = bgr[..., 1].astype(np.float32)
    r = bgr[..., 2].astype(np.float32)
    return float((0.114 * b + 0.587 * g + 0.299 * r).mean())


def var_laplacian(bgr: np.ndarray) -> float:
    """Variance of the Laplacian - the standard blur number.

    HIGH is sharp. It is a measure of how much high spatial frequency is in
    the image, so it is comparable BETWEEN FRAMES OF THE SAME SCENE and not
    between scenes: a sharp photograph of a blank wall scores lower than a
    blurred one of a bookshelf. That is exactly the comparison an offline
    pass wants (drop the worst frames of this pan), and it is not a threshold
    that can be written down once.

    Full resolution on purpose. Decimating first is 3x cheaper and it ALIASES
    high frequencies back in, which is the signal being measured.
    """
    if cv2 is None:
        g = (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1]
             + 0.299 * bgr[..., 2]).astype(np.float32)
        lap = (-4.0 * g
               + np.roll(g, 1, 0) + np.roll(g, -1, 0)
               + np.roll(g, 1, 1) + np.roll(g, -1, 1))
        return float(lap[1:-1, 1:-1].var())
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def pct(a: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(a, dtype=float), q)) if len(a) else float("nan")


# --------------------------------------------------------------------------
# d - the device
# --------------------------------------------------------------------------

CAPTURE_OPTIONS = (
    "exposure", "gain", "white_balance", "enable_auto_exposure",
    "enable_auto_white_balance", "auto_exposure_priority",
    "auto_exposure_limit", "auto_exposure_limit_toggle",
    "auto_gain_limit", "auto_gain_limit_toggle", "power_line_frequency",
    "backlight_compensation", "brightness", "contrast", "gamma", "hue",
    "saturation", "sharpness", "global_time_enabled", "frames_queue_size",
    "emitter_enabled", "laser_power", "post_processing_sharpening",
    "rgb_tnr_enabled", "hdr_enabled",
)


def phase_device() -> None:
    print("\n" + "=" * 74)
    print("d  DEVICE")
    print("=" * 74)
    ctx = rs.context()
    devs = list(ctx.query_devices())
    if not devs:
        print("no RealSense device found. Check `lsusb | grep 8086`.")
        return
    for dev in devs:
        for info in (rs.camera_info.name, rs.camera_info.serial_number,
                     rs.camera_info.firmware_version,
                     rs.camera_info.recommended_firmware_version,
                     rs.camera_info.usb_type_descriptor,
                     rs.camera_info.product_line):
            try:
                if dev.supports(info):
                    print(f"  {str(info).split('.')[-1]:32s} "
                          f"{dev.get_info(info)}")
            except Exception:
                pass
        # USB 3 or USB 2 decides the whole resolution question before any
        # profile table does: on USB 2 the device offers far fewer modes and
        # librealsense says so by refusing them, which reads as a code fault.
        print()
        for s in dev.query_sensors():
            try:
                nm = s.get_info(rs.camera_info.name)
            except Exception:
                nm = "?"
            print(f"  -- sensor: {nm}")
            for name in CAPTURE_OPTIONS:
                o = getattr(rs.option, name, None)
                if o is None:
                    continue
                try:
                    if not s.supports(o):
                        continue
                    r = s.get_option_range(o)
                    print(f"     {name:28s} now {s.get_option(o):10.1f}   "
                          f"[{r.min:g} .. {r.max:g}] step {r.step:g}  "
                          f"default {r.default:g}")
                except Exception:
                    pass
            print()


# --------------------------------------------------------------------------
# p - profiles, and what they really achieve
# --------------------------------------------------------------------------

def list_profiles() -> None:
    ctx = rs.context()
    devs = list(ctx.query_devices())
    if not devs:
        return
    dev = devs[0]
    for s in dev.query_sensors():
        rows: Dict[Tuple[str, int, int, str], List[int]] = {}
        for p in s.get_stream_profiles():
            try:
                v = p.as_video_stream_profile()
                key = (str(p.stream_type()).split(".")[-1], v.width(),
                       v.height(), str(p.format()).split(".")[-1])
                rows.setdefault(key, []).append(p.fps())
            except Exception:
                continue
        if not rows:
            continue
        try:
            nm = s.get_info(rs.camera_info.name)
        except Exception:
            nm = "?"
        print(f"  -- {nm}")
        for key in sorted(rows):
            st, w, h, fmt = key
            if fmt not in ("z16", "bgr8", "rgb8", "y8", "yuyv"):
                continue
            fps = ",".join(str(f) for f in sorted(set(rows[key]), reverse=True))
            print(f"     {st:8s} {w:5d}x{h:<5d} {fmt:6s} fps {fps}")
        print()


def phase_profiles(seconds: float) -> None:
    print("\n" + "=" * 74)
    print("p  PROFILES - what the device offers, then what it delivers")
    print("=" * 74)
    list_profiles()
    print(f"  measured over {seconds:.0f} s each. `raw Mbps` is the USB payload")
    print("  the two streams actually moved, w*h*3 for colour and w*h*2 for")
    print("  depth, at the fps really achieved.\n")
    hdr = (f"  {'colour':>16s} {'depth':>16s} {'c fps':>7s} {'d fps':>7s} "
           f"{'raw Mbps':>9s} {'drops':>6s}  note")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for cw, ch, cfps, dw, dh, dfps in COMBOS:
        tag_c = f"{cw}x{ch}@{cfps}"
        tag_d = f"{dw}x{dh}@{dfps}"
        pipe = None
        try:
            pipe, prof = open_pipeline(cw, ch, cfps, dw, dh, dfps)
        except RuntimeError as e:
            msg = str(e).lower()
            if "busy" in msg or "device or resource" in msg:
                busy_and_exit(e)
            print(f"  {tag_c:>16s} {tag_d:>16s} {'-':>7s} {'-':>7s} "
                  f"{'-':>9s} {'-':>6s}  SKIP: {str(e)[:28]}")
            if pipe is not None:
                try:
                    pipe.stop()
                except Exception:
                    pass
            continue
        try:
            # Two seconds of warm-up before timing anything: the first frames
            # after a start are not at rate, and counting them reports a
            # combination as failing that is only waking up.
            t_end = time.monotonic() + 2.0
            while time.monotonic() < t_end:
                try:
                    pipe.wait_for_frames(2000)
                except RuntimeError:
                    break
            n_c = n_d = 0
            last_c = last_d = None
            drops = 0
            t0 = time.monotonic()
            t_end = t0 + seconds
            while time.monotonic() < t_end:
                try:
                    fs = pipe.wait_for_frames(2000)
                except RuntimeError:
                    break
                c = fs.get_color_frame()
                d = fs.get_depth_frame()
                if c:
                    n_c += 1
                    fn = c.get_frame_number()
                    if last_c is not None and fn > last_c + 1:
                        drops += fn - last_c - 1
                    last_c = fn
                if d:
                    n_d += 1
                    last_d = d.get_frame_number()
            dt = time.monotonic() - t0
            fc, fd = n_c / dt, n_d / dt
            mbps = (cw * ch * 3 * fc + dw * dh * 2 * fd) * 8 / 1e6
            note = "SHIPS TODAY" if (cw, ch, cfps) == (CUR_W, CUR_H, CUR_FPS) else ""
            if fc < 0.85 * cfps:
                note = (note + " under rate").strip()
            print(f"  {tag_c:>16s} {tag_d:>16s} {fc:7.1f} {fd:7.1f} "
                  f"{mbps:9.1f} {drops:6d}  {note}")
        finally:
            try:
                pipe.stop()
            except Exception:
                pass
            # librealsense needs a moment between a stop and the next start or
            # the next start intermittently reports the device as busy - which
            # would read exactly like the tank node holding it.
            time.sleep(0.4)


# --------------------------------------------------------------------------
# e - auto exposure: how long, what to, and does latching hold
# --------------------------------------------------------------------------

def _sample(pipe, n: int) -> List[Dict[str, Any]]:
    rows = []
    for _ in range(n):
        try:
            fs = pipe.wait_for_frames(2000)
        except RuntimeError:
            break
        c = fs.get_color_frame()
        if not c:
            continue
        img = np.asanyarray(c.get_data())
        rows.append({
            "t": time.monotonic(),
            "luma": _mean_luma(img),
            "exp_us": _meta(c, rs.frame_metadata_value.actual_exposure),
            "gain": _meta(c, rs.frame_metadata_value.gain_level),
            "wb": _meta(c, rs.frame_metadata_value.white_balance),
            "sharp": var_laplacian(img),
        })
    return rows


def phase_exposure(w: int, h: int, fps: int, seconds: float) -> None:
    print("\n" + "=" * 74)
    print("e  AUTO EXPOSURE - convergence, then whether a latch holds")
    print("=" * 74)
    print("  Point the camera at the room you will be reconstructing and do")
    print("  not move it during this phase.\n")
    pipe, prof = open_pipeline(w, h, fps, CUR_W, CUR_H, fps)
    cs = colour_sensor(prof)
    had_prio = None
    try:
        # Auto exposure PRIORITY off: with it on the camera is allowed to drop
        # the frame rate to buy a longer exposure, which is the last thing a
        # moving robot wants and which also makes any fps measurement a
        # measurement of the lighting.
        had_prio = _opt(cs, rs.option.auto_exposure_priority)
        _set(cs, rs.option.auto_exposure_priority, 0)
        _set(cs, rs.option.enable_auto_exposure, 1)
        _set(cs, rs.option.enable_auto_white_balance, 1)
        n = int(seconds * fps)
        rows = _sample(pipe, n)
        if not rows:
            print("  no frames")
            return
        t0 = rows[0]["t"]
        print("  the exposure column is the FRAME's own metadata, in whatever")
        print("  unit the sensor reports it in. Compare it against the option")
        print("  readback printed after the latch before reading it as us.\n")
        print(f"  {'t s':>6s} {'exposure':>12s} {'gain':>6s} {'wb K':>7s} "
              f"{'luma':>7s} {'varLap':>9s}")
        step = max(1, len(rows) // 24)
        for r in rows[::step]:
            print(f"  {r['t'] - t0:6.2f} "
                  f"{(r['exp_us'] if r['exp_us'] is not None else float('nan')):12.0f} "
                  f"{(r['gain'] if r['gain'] is not None else float('nan')):6.0f} "
                  f"{(r['wb'] if r['wb'] is not None else float('nan')):7.0f} "
                  f"{r['luma']:7.2f} {r['sharp']:9.1f}")

        # Time to settle, measured rather than assumed: the first instant
        # after which the exposure never again moves more than 2% from its
        # final value. That is the number a capture script needs, and it is
        # the reason this phase exists rather than a typed `settle_s`.
        exp = [r["exp_us"] for r in rows if r["exp_us"] is not None]
        if len(exp) > 5:
            final = exp[-1]
            k = 0
            for i, e in enumerate(exp):
                if final <= 0 or abs(e - final) / max(final, 1.0) > 0.02:
                    k = i + 1
            settle = (rows[min(k, len(rows) - 1)]["t"] - t0)
            print(f"\n  exposure settles to {final:.0f} us after {settle:.2f} s "
                  f"(never moves >2% from final again)")
        lu = [r["luma"] for r in rows[len(rows) // 2:]]
        print(f"  luma over the SECOND half, auto:   mean {np.mean(lu):7.3f}  "
              f"sd {np.std(lu):6.3f}  range {max(lu) - min(lu):6.3f}")

        # Now latch, the way a capture would: read what auto converged on,
        # turn auto off, write those values back, and check they hold.
        e_now = _opt(cs, rs.option.exposure)
        g_now = _opt(cs, rs.option.gain)
        w_now = _opt(cs, rs.option.white_balance)
        _set(cs, rs.option.enable_auto_exposure, 0)
        _set(cs, rs.option.enable_auto_white_balance, 0)
        if e_now is not None:
            _set(cs, rs.option.exposure, e_now)
        if g_now is not None:
            _set(cs, rs.option.gain, g_now)
        if w_now is not None:
            _set(cs, rs.option.white_balance, w_now)
        try:
            unit = exposure_unit_us(
                float(cs.get_option_range(rs.option.exposure).max))
        except Exception:
            unit = 1.0
        print(f"\n  latched  exposure {e_now} option units "
              f"= {(e_now or 0) * unit:.0f} us at {unit:g} us a step   "
              f"gain {g_now}  wb {w_now}")
        print(f"  readback exposure {_opt(cs, rs.option.exposure)}  "
              f"gain {_opt(cs, rs.option.gain)}  "
              f"wb {_opt(cs, rs.option.white_balance)}   "
              "(a difference here is the option's step, not a failure)")
        # DRAIN FIRST. A colour option takes effect some frames after it is
        # written, so sampling straight away averages across the change and
        # reports a locked camera as unstable.
        for _ in range(10):
            try:
                pipe.wait_for_frames(2000)
            except RuntimeError:
                break
        rows2 = _sample(pipe, int(seconds * fps))
        lu2 = [r["luma"] for r in rows2]
        ex2 = [r["exp_us"] for r in rows2 if r["exp_us"] is not None]
        if lu2:
            print(f"  luma LOCKED:                       mean {np.mean(lu2):7.3f}  "
                  f"sd {np.std(lu2):6.3f}  range {max(lu2) - min(lu2):6.3f}")
        if ex2:
            print(f"  per-frame exposure while locked:   min {min(ex2):.0f}  "
                  f"max {max(ex2):.0f}  (equal means the latch really holds)")
    finally:
        _set(cs, rs.option.enable_auto_exposure, 1)
        _set(cs, rs.option.enable_auto_white_balance, 1)
        if had_prio is not None:
            _set(cs, rs.option.auto_exposure_priority, had_prio)
        try:
            pipe.stop()
        except Exception:
            pass
        time.sleep(0.4)


# --------------------------------------------------------------------------
# f - flicker under mains lighting at a fixed shutter
# --------------------------------------------------------------------------

def phase_flicker(w: int, h: int, fps: int) -> None:
    print("\n" + "=" * 74)
    print("f  FLICKER - brightness stability at a FIXED exposure")
    print("=" * 74)
    print("  Mains lighting is not steady; it pulses at twice the supply")
    print("  frequency. An exposure that is a whole number of half-cycles")
    print("  integrates the same light every frame, one that is not beats")
    print("  against it. `sd luma` is the number: a locked exposure that")
    print("  flickers is worse for splatting than auto exposure is.\n")
    pipe, prof = open_pipeline(w, h, fps, CUR_W, CUR_H, fps)
    cs = colour_sensor(prof)
    plf = _opt(cs, rs.option.power_line_frequency)
    try:
        print(f"  power_line_frequency option reads {plf} "
              "(0 off, 1 = 50 Hz, 2 = 60 Hz, 3 auto)\n")
        _set(cs, rs.option.enable_auto_exposure, 0)
        _set(cs, rs.option.enable_auto_white_balance, 0)
        try:
            emax = float(cs.get_option_range(rs.option.exposure).max)
        except Exception:
            emax = 0.0
        unit = exposure_unit_us(emax)
        print(f"  the exposure option's range tops out at {emax:g}, so one "
              f"step is taken to be {unit:g} us")
        print(f"  (a 100 us step is the UVC convention for a colour sensor; "
              f"the depth sensor's is 1 us)\n")
        print(f"  {'exposure us':>12s} {'option':>7s} {'mains':>10s} "
              f"{'mean luma':>10s} {'sd luma':>9s} {'p2p':>7s} {'varLap':>9s}")
        for us in FLICKER_US:
            raw = _exp_raw(cs, rs.option.exposure, us)
            if raw is None:
                continue
            time.sleep(0.3)
            rows = _sample(pipe, 60)
            if not rows:
                continue
            lu = [r["luma"] for r in rows]
            sh = [r["sharp"] for r in rows]
            n50 = us / 10000.0
            n60 = us / (1e6 / 120.0)
            tag = ""
            if abs(n60 - round(n60)) < 0.02:
                tag = "60Hz x%d" % round(n60)
            if abs(n50 - round(n50)) < 0.02:
                tag = (tag + " 50Hz x%d" % round(n50)).strip()
            print(f"  {us:12d} {raw:7.0f} {tag:>10s} {np.mean(lu):10.3f} "
                  f"{np.std(lu):9.3f} {max(lu) - min(lu):7.3f} "
                  f"{np.mean(sh):9.1f}")
    finally:
        _set(cs, rs.option.enable_auto_exposure, 1)
        _set(cs, rs.option.enable_auto_white_balance, 1)
        try:
            pipe.stop()
        except Exception:
            pass
        time.sleep(0.4)


# --------------------------------------------------------------------------
# b - motion blur
# --------------------------------------------------------------------------

def phase_blur(w: int, h: int, fps: int, prompt: bool) -> None:
    print("\n" + "=" * 74)
    print("b  MOTION BLUR - variance of Laplacian, still then moving")
    print("=" * 74)
    print("  varLap is comparable between frames OF THE SAME SCENE and not")
    print("  between scenes, so the pair of columns below is the measurement")
    print("  and neither column alone is.\n")
    pipe, prof = open_pipeline(w, h, fps, CUR_W, CUR_H, fps)
    cs = colour_sensor(prof)
    try:
        _set(cs, rs.option.auto_exposure_priority, 0)
        _set(cs, rs.option.enable_auto_exposure, 1)
        time.sleep(1.5)
        for label, ceiling in (("auto, no ceiling", None),
                               ("auto, ceiling 8000 us", 8000)):
            if ceiling is not None:
                if not _set(cs, rs.option.auto_exposure_limit_toggle, 1):
                    print(f"  {label}: device does not expose "
                          "auto_exposure_limit_toggle - SKIP")
                    continue
                got = _exp_raw(cs, rs.option.auto_exposure_limit, ceiling)
                print(f"     ceiling {ceiling} us written as option value "
                      f"{got}")
                time.sleep(1.0)
            if prompt:
                input(f"  [{label}] hold the camera STILL and press Enter ")
            still = _sample(pipe, 40)
            if prompt:
                input(f"  [{label}] now PAN it by hand, briskly, and press "
                      "Enter (keep panning for 3 s) ")
            moving = _sample(pipe, 90)
            for tag, rows in (("still", still), ("moving", moving)):
                if not rows:
                    continue
                sh = [r["sharp"] for r in rows]
                ex = [r["exp_us"] for r in rows if r["exp_us"] is not None]
                print(f"  {label:22s} {tag:7s} varLap "
                      f"p10 {pct(sh, 10):8.1f}  median {pct(sh, 50):8.1f}  "
                      f"p90 {pct(sh, 90):8.1f}   exposure "
                      f"{(np.median(ex) if ex else float('nan')):6.0f} us")
            print()
    finally:
        _set(cs, rs.option.auto_exposure_limit_toggle, 0)
        try:
            pipe.stop()
        except Exception:
            pass
        time.sleep(0.4)


# --------------------------------------------------------------------------
# l - the SHIPPING latch, on the real camera
# --------------------------------------------------------------------------

def phase_latch(w: int, h: int, fps: int) -> None:
    """Run `pi_camera_node`'s own lock against the real room and check it.

    This is the phase that tests the code that ships rather than an idea about
    it. The unit tests pin the arithmetic against a fake sensor; only the
    camera can say whether the brightness the latch reproduces is the
    brightness auto exposure was producing.
    """
    print("\n" + "=" * 74)
    print("l  THE LATCH - does the locked pair reproduce auto's picture")
    print("=" * 74)
    from pi_camera_node import CaptureConfig, RealSenseSource
    for tag, ceiling in (("no ceiling", None), ("ceiling 8000 us", 8000.0)):
        print(f"\n  -- {tag}")
        src = None
        try:
            src = RealSenseSource(w, h, fps, capture=CaptureConfig(
                width=w, height=h, fps=fps, lock=True, settle_s=2.0,
                ae_max_us=ceiling, sharpness=True), log=print)
            for line in src.banner():
                print(line)
            lum, shp = [], []
            for _ in range(30):
                got = src.read()
                if got is None:
                    continue
                lum.append(src.frame_meta.get("luma"))
                shp.append(src.frame_meta.get("sharpness"))
            lum = [x for x in lum if x is not None]
            shp = [x for x in shp if x is not None]
            a = src.capture_meta.get("applied", {})
            if lum:
                print(f"     30 frames after the lock: luma mean "
                      f"{np.mean(lum):7.3f}  sd {np.std(lum):6.3f}  "
                      f"p2p {max(lum) - min(lum):6.3f}")
            if shp:
                print(f"     varLap over the same frames: median "
                      f"{np.median(shp):9.1f}  p10 {pct(shp, 10):9.1f}  "
                      f"p90 {pct(shp, 90):9.1f}")
            print(f"     applied: exposure {a.get('exposure_us')} us  "
                  f"gain {a.get('gain')}  wb {a.get('white_balance_k')} K  "
                  f"auto luma {a.get('auto_luma')}  "
                  f"matched {a.get('match_luma')}")
        finally:
            if src is not None:
                src.close()
            time.sleep(0.4)


# --------------------------------------------------------------------------
# j - JPEG quality, on real frames of the real room
# --------------------------------------------------------------------------

def phase_jpeg(w: int, h: int, fps: int) -> None:
    print("\n" + "=" * 74)
    print("j  JPEG - size, encode time and error, on REAL frames")
    print("=" * 74)
    if cv2 is None:
        print("  opencv is not installed for this interpreter - SKIP")
        return
    print("  PSNR is against the sensor's own uncompressed BGR, so it is the")
    print("  error the RECORDING adds and nothing else. Higher is closer.")
    print("  camera_link.JPEG_QUALITY is 85 today, chosen for a 74 Mbps")
    print("  Wi-Fi link the frames no longer cross (CLAUDE.md 27.6f).\n")
    pipe, prof = open_pipeline(w, h, fps, CUR_W, CUR_H, fps)
    try:
        time.sleep(1.5)
        frames = []
        for _ in range(3):
            fs = pipe.wait_for_frames(2000)
            c = fs.get_color_frame()
            if c:
                frames.append(np.asanyarray(c.get_data()).copy())
            time.sleep(0.3)
        if not frames:
            print("  no frames")
            return
        print(f"  {'encoding':>12s} {'kB/frame':>9s} {'encode ms':>10s} "
              f"{'PSNR dB':>8s} {'MB/min at 2 Hz':>15s}")
        trials: List[Tuple[str, List[int]]] = [
            ("jpeg q75", [int(cv2.IMWRITE_JPEG_QUALITY), 75]),
            ("jpeg q85", [int(cv2.IMWRITE_JPEG_QUALITY), 85]),
            ("jpeg q90", [int(cv2.IMWRITE_JPEG_QUALITY), 90]),
            ("jpeg q95", [int(cv2.IMWRITE_JPEG_QUALITY), 95]),
            ("jpeg q98", [int(cv2.IMWRITE_JPEG_QUALITY), 98]),
            ("png z1", [int(cv2.IMWRITE_PNG_COMPRESSION), 1]),
            ("png z3", [int(cv2.IMWRITE_PNG_COMPRESSION), 3]),
        ]
        for name, params in trials:
            ext = ".jpg" if name.startswith("jpeg") else ".png"
            sizes, times, psnrs = [], [], []
            for img in frames:
                t = time.perf_counter()
                ok, buf = cv2.imencode(ext, img, params)
                times.append((time.perf_counter() - t) * 1e3)
                if not ok:
                    continue
                sizes.append(len(buf))
                back = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                mse = float(np.mean((back.astype(np.float32)
                                     - img.astype(np.float32)) ** 2))
                psnrs.append(99.0 if mse <= 0 else
                             10.0 * math.log10(255.0 ** 2 / mse))
            if not sizes:
                continue
            kb = np.mean(sizes) / 1e3
            print(f"  {name:>12s} {kb:9.1f} {np.mean(times):10.1f} "
                  f"{np.mean(psnrs):8.2f} {kb * 2 * 60 / 1e3:15.1f}")
    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        time.sleep(0.4)


# --------------------------------------------------------------------------
# i - does the depth projector show up in the colour image
# --------------------------------------------------------------------------

def phase_emitter(w: int, h: int, fps: int) -> None:
    print("\n" + "=" * 74)
    print("i  EMITTER - do the projector's dots land in the COLOUR image")
    print("=" * 74)
    print("  The D455's projector is infrared and the colour sensor is")
    print("  supposed to have an IR cut filter, but 'supposed to' is not a")
    print("  measurement. If the dots show, they are baked into every")
    print("  reconstruction, so this is worth four seconds.")
    print("  The depth column is what turning it off would COST.\n")
    pipe, prof = open_pipeline(w, h, fps, CUR_W, CUR_H, fps)
    cs = colour_sensor(prof)
    ds = depth_sensor(prof)
    had = _opt(ds, rs.option.emitter_enabled)
    try:
        _set(cs, rs.option.enable_auto_exposure, 0)
        _set(cs, rs.option.enable_auto_white_balance, 0)
        out = {}
        for state in (1, 0):
            if not _set(ds, rs.option.emitter_enabled, state):
                print("  the device does not expose emitter_enabled - SKIP")
                return
            time.sleep(1.0)
            halves = [None, None]
            counts = [0, 0]
            dvalid = []
            for i in range(20):
                fs = pipe.wait_for_frames(2000)
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if not c:
                    continue
                img = np.asanyarray(c.get_data()).astype(np.float32)
                k = 0 if i < 10 else 1
                halves[k] = img if halves[k] is None else halves[k] + img
                counts[k] += 1
                if d:
                    z = np.asanyarray(d.get_data())
                    dvalid.append(float(np.count_nonzero(z)) / z.size)
            a0 = halves[0] / max(counts[0], 1)
            a1 = halves[1] / max(counts[1], 1)
            ctl = float(np.abs(a0 - a1).mean())
            out[state] = (0.5 * (a0 + a1),
                          float(np.mean(dvalid)) if dvalid else float("nan"),
                          ctl)
        on_img, on_valid, on_ctl = out[1]
        off_img, off_valid, off_ctl = out[0]
        diff = float(np.abs(on_img - off_img).mean())
        # THE CONTROL IS THE WHOLE MEASUREMENT. Two 10-frame averages taken
        # back to back with the emitter UNCHANGED differ by pure sensor noise,
        # so that number is the floor the emitter figure has to beat. Without
        # it, any nonzero difference reads as "the projector is in the colour
        # image" and the answer is always yes.
        print(f"  emitter ON vs OFF, 20-frame averages: {diff:.3f} levels")
        print(f"  CONTROL, same emitter state, two 10-frame halves: "
              f"{on_ctl:.3f} (on) and {off_ctl:.3f} (off) levels")
        print(f"  depth valid pixels   emitter ON {on_valid * 100:5.1f}%   "
              f"OFF {off_valid * 100:5.1f}%")
    finally:
        if had is not None:
            _set(ds, rs.option.emitter_enabled, had)
        _set(cs, rs.option.enable_auto_exposure, 1)
        _set(cs, rs.option.enable_auto_white_balance, 1)
        try:
            pipe.stop()
        except Exception:
            pass
        time.sleep(0.4)


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", default="dplefbji",
                    help="any of d p l e f b j i, default all")
    ap.add_argument("--width", type=int, default=CUR_W)
    ap.add_argument("--height", type=int, default=CUR_H)
    ap.add_argument("--fps", type=int, default=CUR_FPS)
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="dwell per profile / per exposure sweep step")
    ap.add_argument("--no-prompt", action="store_true",
                    help="skip the parts that ask a human to move the camera")
    a = ap.parse_args()

    print("=" * 74)
    print("D455 CAPTURE MEASUREMENT - for the splatting recording")
    print("=" * 74)
    print(f"  pyrealsense2 {rs.__version__}   "
          f"opencv {cv2.__version__ if cv2 is not None else 'MISSING'}")
    print(f"  phases '{a.phase}'   stream for e/f/b/j/i: "
          f"{a.width}x{a.height}@{a.fps}")

    try:
        if "d" in a.phase:
            phase_device()
        if "p" in a.phase:
            phase_profiles(a.seconds)
        if "l" in a.phase:
            phase_latch(a.width, a.height, a.fps)
        if "e" in a.phase:
            phase_exposure(a.width, a.height, a.fps, max(a.seconds, 6.0))
        if "f" in a.phase:
            phase_flicker(a.width, a.height, a.fps)
        if "b" in a.phase:
            phase_blur(a.width, a.height, a.fps, not a.no_prompt)
        if "j" in a.phase:
            phase_jpeg(a.width, a.height, a.fps)
        if "i" in a.phase:
            phase_emitter(a.width, a.height, a.fps)
    except RuntimeError as e:
        msg = str(e).lower()
        if ("busy" in msg or "device or resource" in msg
                or "no device connected" in msg or "failed to set power" in msg):
            busy_and_exit(e)
        raise
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130

    print("\n" + "=" * 74)
    print("done. The camera is released.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
