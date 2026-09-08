"""pi_camera_node.py - the Raspberry Pi end: D455 in, four-part frames out.

    ssh pi5-ts
    cd ~/Megatron
    python3 pi_camera_node.py --bind tcp://*:5556

    # and with no camera plugged in, which is how the link gets proved first
    python3 pi_camera_node.py --bind tcp://*:5556 --fake

WHAT IT DOES, AND DELIBERATELY NOTHING ELSE. It reads aligned colour and depth
off the D455, compresses each, and publishes them with the intrinsics and the
clocks. It does not build a cloud, it does not know where the tank is, and it
has no opinion about the room. pi5-jetson-link-plan section 3:

    "send depth and colour images, and reconstruct the cloud on the Jetson.
    The Jetson has a GPU and builds the cloud far faster than the Pi could,
    and the Pi never has to materialise a cloud at all. THIS IS THE SINGLE
    MOST IMPORTANT CHOICE IN THE DESIGN. Sending a cloud is both slower and
    more work."

THE PI CANNOT MOVE THE TANK, and that is a property of the topology rather
than of this file (REALSENSE_PLAN 16.1). Nothing here opens a socket the
Jetson listens to for commands; it publishes and that is all.

-- THE FOUR THINGS THIS FILE HAS TO GET RIGHT ------------------------------

1. ALIGN DEPTH TO COLOUR, HERE. `rs.align(rs.stream.color)` costs the Pi very
   little and means the Jetson receives depth already in the colour camera's
   frame, so one set of intrinsics describes both images and a pixel means the
   same thing in each. Without it the fusion needs a second intrinsic set and
   an extrinsic between them, and every occlusion test carries that error.

2. GLOBAL TIME ON. librealsense maps the camera's hardware timestamps onto the
   host's realtime clock when `global_time_enabled` is set. That is what makes
   `t_capture_ns` mean "the Pi's CLOCK_REALTIME at the shutter" rather than
   "some number the sensor was counting", and the whole clock chain in
   camera_client rests on it. It is asserted at startup and the node REFUSES
   TO START without it, because a silently free-running timestamp produces a
   room that is coloured slightly late everywhere, forever, with nothing to
   connect the symptom to the cause.

3. DEPTH STAYS LOSSLESS. zstd, never JPEG. A lossy depth artifact does not
   blur the picture, it moves geometry.

4. THE ANGLES ARE READ BACK, NOT ASSUMED. If a gimbal is attached its measured
   angles ride the header with their own timestamp. REALSENSE_PLAN 2.1: "a
   commanded angle is not an angle", and CLAUDE.md 17.3 is what it cost when
   the policy's yaw rate was a model of its own command for four months. With
   no gimbal the fields are null, which is a different thing from zero and is
   recorded as one.

-- CAPTURING FOR A RECONSTRUCTION RATHER THAN FOR A COLOUR CLOUD -----------

Tinting a voxel forgives a camera that changes its mind; a 3D Gaussian splat
does not, because it fits ONE photometric model to every frame and explains a
wall that is two brightnesses with geometry it invents. So there are flags for
freezing the camera, all of them OFF by default:

    python3 pi_camera_node.py --bind tcp://*:5556 --lock-exposure --sharpness
    python3 pi_camera_node.py --list-profiles        # what this device offers

`--lock-exposure` lets auto settle, measures the picture it produced, and then
reproduces that brightness with a fixed exposure and gain. It does NOT read
back what auto chose, because this camera cannot say - see `_latch`.

THE DIRECTLY ATTACHED PATH DOES NOT COME THROUGH THIS main(). `--camera local`
constructs `RealSenseSource` from `camera_client.LocalCamera`, which passes its
own 848x480 at 30 and no capture settings, so the seam there is the
environment variable `TANK_CAMERA_CAPTURE`:

    TANK_CAMERA_CAPTURE="width=1280,height=800,lock=1,sharpness=1" ./run_tank.sh --camera local

It takes the same keys as `CaptureConfig`, it refuses an unknown one, and what
it applied rides every frame header so a recording can say what it ran under.

-- WHY --fake EXISTS ------------------------------------------------------

pi5-jetson-link-plan section 8 gates phase 1 on "sustained 30 fps with no
growing latency ... this proves the transport before compression complicates
the picture". A synthetic frame proves the transport, the codec, the
subscriber, the conflation behaviour and the Jetson's whole receive path
without a camera, on any machine, including the dev box. It renders a room
with a box in it, so a fused result is checkable by eye rather than being a
noise field.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import camera_link as CL

DEFAULT_BIND = "tcp://*:5556"

# 848x480 is the operating point to build at. pi5-jetson-link-plan section 8:
# 74 Mbps compressed, which fits the 140 Mbps measured over Wi-Fi TODAY, while
# 720p needs 188 and does not. "Build and debug the entire stack now at
# 848x480 over Wi-Fi, and treat the cable as the upgrade that unlocks 720p.
# Nothing in the software has to change when you switch, only the IP addresses
# and the resolution."
WIDTH, HEIGHT, FPS = 848, 480, 30


# --------------------------------------------------------------------------
# CAPTURE SETTINGS, AND WHY A COLOUR CLOUD AND A RECONSTRUCTION WANT
# DIFFERENT ONES
# --------------------------------------------------------------------------
#
# Tinting a 4 cm voxel is forgiving: a running mean over many looks washes out
# a frame that came in a little bright, and nobody can see a hue shift on a
# voxel. 3D GAUSSIAN SPLATTING is not forgiving, and the reason is structural
# rather than a matter of degree:
#
#   IT FITS ONE PHOTOMETRIC MODEL TO THE WHOLE SESSION. Every image is
#   supposed to be explainable as "this geometry, seen from there". A wall
#   that is two different brightnesses in two frames cannot be explained that
#   way, so the optimiser explains it with GEOMETRY IT INVENTS - a semi
#   transparent blob in front of the wall that is bright from one side and
#   dark from the other. That is what floaters and haze in a splat are.
#
# So the three things this class can do about it, in the order they matter:
#
#   1. LOCK EXPOSURE, GAIN AND WHITE BALANCE for the length of a capture, by
#      letting AUTO SETTLE FIRST and then latching whatever it converged on.
#      Latching an auto-chosen value keeps the "the camera knows this room
#      better than I do" property and gives up only its ability to change its
#      mind halfway through.
#   2. BOUND THE EXPOSURE so a turning tank does not smear. The colour sensor
#      is rolling shutter and blur is not recoverable downstream.
#   3. RECORD WHAT WAS APPLIED, so a session can say what contract it was
#      taken under. CLAUDE.md 17.3 is four months of a policy flying on a
#      fictional velocity because no log said where the number came from.
#
# NONE OF IT IS ON BY DEFAULT. With no flags and no environment override this
# class behaves exactly as it did before: whatever the camera powers up doing.
# A lock is right for a deliberate capture run and wrong for a tank that
# drives from a bright window into a dark corridor, and that is the operator's
# call, not a default.


@dataclass
class CaptureConfig:
    """Everything about HOW a frame is taken, in one place that can be logged.

    `None` means "leave the camera alone", which is a different thing from a
    value and is kept different all the way into the recorded meta.
    """
    width: int = WIDTH
    height: int = HEIGHT
    fps: int = FPS

    # DEPTH RESOLUTION, SEPARATELY, and it is not a refinement - the streams
    # genuinely do not offer the same list. Measured on the real D455:
    #
    #     colour   424x240 .. 1280x720, and 1280x800
    #     depth    256x144 .. 1280x720            NO 1280x800
    #
    # so asking for 1280x800 on both is refused outright with "Couldn't
    # resolve requests", which reads as a broken camera. 1280x800 is worth
    # having - it is the sensor's native frame and 1280x720 is a vertical CROP
    # of it, same fx, 80 more rows, 63.9 deg VFOV against 58.5 - so the pair
    # has to be expressible.
    #
    # None means "the same as colour", which is what every caller wanted
    # before this existed and keeps the old behaviour exactly.
    #
    # Depth is ALIGNED to colour (`rs.align`), so it is resampled to the
    # colour grid whatever it was captured at: a smaller depth stream costs
    # USB bandwidth, not geometry.
    depth_width: Optional[int] = None
    depth_height: Optional[int] = None

    # Let auto exposure and auto white balance settle, then freeze them.
    lock: bool = False
    settle_s: float = 2.0

    # Explicit values. Any of these implies a lock of that one control, and
    # they are applied AFTER the latch, so `lock=1,exposure_us=6000` means
    # "let auto pick the gain and white balance, but I want this shutter".
    exposure_us: Optional[float] = None
    gain: Optional[float] = None
    wb_k: Optional[float] = None

    # THE MOTION BLUR LEVER, in microseconds. Smear across the image is
    #
    #     pixels = yaw_rate * exposure * fx
    #
    # and fx is measured off this camera at 427.0 px at 848x480 and 644.6 at
    # 1280x720 (89.6 degrees of horizontal field either way, so the wider mode
    # is more pixels over the same view and therefore more smear per radian):
    #
    #     yaw rate       33 ms shutter   8 ms shutter      at 1280x720
    #     2.0 rad/s  (W_MAX)   42.5 px        10.3 px
    #     1.0 rad/s            21.3            5.2
    #     0.5 rad/s            10.6            2.6
    #
    # WHAT IT COSTS, measured in the room the tank drives in on 2026-09-05:
    # the latch settles at 29 to 31 ms and MAXIMUM gain to match what auto
    # exposure produces, so an 8 ms ceiling is about one stop short - image
    # mean luma 49 against 101 at 1280x720 - and no gain is left to buy it
    # back. So this is a real trade and not a free win: a short shutter in
    # this light means a dark, noisy capture.
    #
    # A global exposure difference is one number an offline pass can undo and
    # blur is not, so underexposing is the better half of the trade - but
    # DRIVING SLOWER during a capture beats both, because it is the yaw rate
    # in that first line and it is the only term with no cost in the image.
    #
    # NOTE the D455's COLOUR sensor does not offer `auto_exposure_limit` at
    # all (measured; the depth sensor does), so asking for a ceiling here
    # implies a LOCK - see `_apply_capture`.
    ae_max_us: Optional[float] = None

    # 50 or 60. Mains lighting pulses at TWICE the supply frequency, so an
    # exposure that is a whole number of half-cycles integrates the same
    # amount of light however the frame lands against the mains phase, and one
    # that is not beats against it. A LOCKED exposure that flickers is worse
    # for splatting than auto exposure, because auto at least tracks it out.
    # Set this and a latched exposure is snapped DOWN to the nearest multiple
    # of the half period (down, never up, so an exposure ceiling still holds).
    mains_hz: Optional[int] = None

    # Let the camera lengthen the exposure past one frame period by dropping
    # the frame rate. Almost always wrong on a moving robot; left as None
    # (leave the camera alone) unless something here needs it defined.
    ae_priority: Optional[int] = None

    # Variance of the Laplacian per frame, for the offline pass to drop
    # blurred frames with, AND the frame's mean luma beside it - which on this
    # Jetson is the only per-frame photometric number available at all, since
    # the frame's own exposure and gain metadata read as unsupported, and
    # which the sharpness number has to be read against because varLap tracks
    # brightness (see `read`).
    #
    # Off by default because it costs real time at frame rate and is only
    # worth paying where the number is actually carried: measured on the
    # Jetson's CPU, 2.44 ms median at 848x480 and 5.67 ms at 1280x720, which
    # is 7% and 17% of one core at 30 fps. At the 2 Hz RECORD cadence it is
    # 0.5% of a core, which is where it belongs.
    sharpness: bool = False

    def summary(self) -> Dict[str, Any]:
        """What went into the frame header. Values, not intentions."""
        return {k: v for k, v in self.__dict__.items()}


ENV_CAPTURE = "TANK_CAMERA_CAPTURE"


def capture_from_env(base: Optional[CaptureConfig] = None) -> CaptureConfig:
    """`TANK_CAMERA_CAPTURE="width=1280,height=720,lock=1,ae_max_us=8000"`.

    WHY AN ENVIRONMENT VARIABLE AND NOT A FLAG, said plainly because it is
    unusual: the DIRECTLY ATTACHED path does not come through this file's
    `main()` at all. `camera_client.LocalCamera` constructs `RealSenseSource`
    itself with hardcoded 848x480 at 30, and `control_node_v3` has no flag to
    change it. Until one of those grows an argument, this is the only seam a
    capture run has, and a seam that exists is worth more than a tidier one
    that does not.

    IT OVERRIDES THE CONSTRUCTOR ARGUMENTS, deliberately and for the same
    reason a command line flag beats a default: the constructor arguments on
    that path are a default typed into another file. It is printed at startup
    and it rides the frame header, so a recording can always say what it ran
    under rather than leaving a reader to infer it from the pixel count.

    AN UNKNOWN KEY IS AN ERROR. A typo that is silently ignored is this
    project's single most repeated failure - a value the software depends on
    and cannot read (CLAUDE.md 19.2) - and here it would produce a session
    recorded at the wrong settings with nothing anywhere saying so.
    """
    return capture_from_string(os.environ.get(ENV_CAPTURE, ""), base,
                               where=ENV_CAPTURE)


def capture_from_string(raw: str, base: Optional[CaptureConfig] = None,
                        where: str = "--camera-capture") -> CaptureConfig:
    """The same key=value parsing, from a STRING rather than the environment.

    Split out so `control_node_v3 --camera-capture` and `TANK_CAMERA_CAPTURE`
    cannot drift into two grammars that agree on the easy cases. The env
    variant existed first because the direct-attach path had no flag at all;
    it does now, and a flag is the better seam - it appears in `--help`, and
    CLAUDE.md section 1 is explicit that commands here get copy-pasted
    verbatim, which an environment variable set in another shell does not
    survive.

    `where` only names the source in the error messages, so a typo says which
    of the two to go and fix.
    """
    cfg = base if base is not None else CaptureConfig()
    raw = (raw or "").strip()
    if not raw:
        return cfg
    ENV_CAPTURE = where          # so the messages below name the real source
    fields = {f: type(getattr(cfg, f)) for f in cfg.__dict__}
    ints = {"width", "height", "fps", "mains_hz", "ae_priority",
            "depth_width", "depth_height"}
    bools = {"lock", "sharpness"}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"{ENV_CAPTURE}: '{item}' is not key=value")
        k, v = (s.strip() for s in item.split("=", 1))
        if k not in fields:
            raise SystemExit(
                f"{ENV_CAPTURE}: unknown key '{k}'. Known keys: "
                + ", ".join(sorted(fields)))
        try:
            if k in bools:
                val: Any = v.lower() in ("1", "true", "yes", "on")
            elif k in ints:
                val = int(v)
            else:
                val = float(v)
        except ValueError:
            raise SystemExit(f"{ENV_CAPTURE}: '{k}={v}' is not a number")
        setattr(cfg, k, val)
    return cfg


def exposure_unit_us(range_max: float) -> float:
    """How many microseconds ONE STEP of an exposure option is worth.

    THIS IS NOT THE SAME ON EVERY SENSOR AND GUESSING IT IS A FACTOR OF 100.
    The DEPTH sensor takes microseconds and its range runs to about 165000. A
    UVC COLOUR sensor - which is what the D455's RGB camera is to the host -
    takes the UVC unit of 100 us, and its range runs to about 10000, i.e. one
    second. Both options are called "exposure" and both are integers.

    So it is deduced from the option's OWN RANGE rather than typed, and both
    the deduction and the readback are logged, so a wrong guess shows up in
    the banner instead of becoming a room exposed 100x wrong.
    """
    return 100.0 if float(range_max) <= 20000.0 else 1.0


def snap_to_mains(us: float, hz: Optional[int]) -> float:
    """Round an exposure DOWN to a whole number of mains half-cycles.

    Lighting on a mains supply pulses at TWICE the supply frequency. An
    exposure that spans a whole number of half-cycles integrates the same
    amount of light however the frame happens to land against the mains
    phase; one that does not, beats against it, and the beat is a slow
    brightness ripple across the session. A LOCKED exposure that ripples is
    worse for splatting than auto exposure, because auto at least tracks it.

    DOWN and never up, so an exposure ceiling set for motion blur still
    holds. Below one half-cycle it is left alone: there is no beat to null
    there, and a very short exposure in bright light is a real setting.
    """
    if not hz:
        return us
    half_us = 1e6 / (2.0 * float(hz))
    n = math.floor(us / half_us)
    return us if n < 1 else n * half_us


def depth_profiles(fps: Optional[int] = None):
    """Every (width, height) the DEPTH sensor offers, largest area first.

    Exists so a depth resolution can be CHOSEN rather than asserted. The
    colour and depth sensors publish different lists - this D455 offers colour
    at 1280x800 and depth only to 1280x720 - and a request for a depth mode
    that is not on the list is refused with "Couldn't resolve requests", which
    reads as a broken camera.
    """
    try:
        import pyrealsense2 as rs
        dev = list(rs.context().query_devices())[0]
    except Exception:                                # pragma: no cover
        return []
    out = set()
    for sensor in dev.query_sensors():
        for prof in sensor.get_stream_profiles():
            try:
                v = prof.as_video_stream_profile()
            except Exception:
                continue
            if str(prof.stream_type()).split(".")[-1] != "depth":
                continue
            if str(prof.format()).split(".")[-1] != "z16":
                continue
            if fps is not None and int(v.fps()) != int(fps):
                continue
            out.add((int(v.width()), int(v.height())))
    return sorted(out, key=lambda wh: -(wh[0] * wh[1]))


def choose_depth_size(want_w: int, want_h: int, fps: int):
    """The depth mode to actually ask for. Returns (w, h, why) or None.

    DEPTH IS ALLOWED TO FALL BACK AND COLOUR IS NOT, and the asymmetry is the
    point. Depth is ALIGNED to colour (`rs.align`), so it is resampled onto
    the colour grid whatever it was captured at: its capture resolution is a
    bandwidth and detail knob, not a correctness one. The colour stream IS the
    image, so an unavailable colour mode has to fail loudly rather than
    quietly hand back a different picture than the one that was asked for.

    Falling back is still SAID OUT LOUD. A silently substituted setting is how
    a session ends up recorded at something nobody chose, with nothing
    anywhere saying so (CLAUDE.md 19.2).
    """
    have = depth_profiles(fps)
    if not have:
        return None
    if (want_w, want_h) in have:
        return (want_w, want_h, "")
    # The largest offered mode no bigger than the request, so the fallback can
    # only ever reduce bandwidth. If the request is smaller than everything on
    # offer, take the smallest thing there is.
    fits = [wh for wh in have if wh[0] <= want_w and wh[1] <= want_h]
    w, h = (fits[0] if fits else have[-1])
    return (w, h,
            f"depth {want_w}x{want_h} is not offered at {fps} fps; using "
            f"{w}x{h}. Depth is aligned to colour and resampled onto its "
            f"grid, so this costs USB bandwidth rather than geometry.")


def profile_table() -> str:
    """What the attached camera actually offers, as a table.

    A REFUSED PROFILE HAS TO SAY WHAT IS ON OFFER. librealsense answers an
    unsupported combination with "Couldn't resolve requests" and nothing else,
    which reads as a broken camera rather than as a mode this device does not
    have - and the answer is a table only the device holds. It needs no
    pipeline, so it still works when the profile being asked about is exactly
    the one that will not start.
    """
    try:
        import pyrealsense2 as rs
        dev = list(rs.context().query_devices())[0]
    except Exception as e:                           # pragma: no cover
        return f"  (could not ask the device what it supports: {e})"
    out = ["  what this device offers:"]
    for sensor in dev.query_sensors():
        seen: Dict[Tuple[str, int, int, str], set] = {}
        for prof in sensor.get_stream_profiles():
            try:
                v = prof.as_video_stream_profile()
            except Exception:
                continue
            fmt = str(prof.format()).split(".")[-1]
            if fmt not in ("z16", "bgr8", "rgb8"):
                continue
            key = (str(prof.stream_type()).split(".")[-1], v.width(),
                   v.height(), fmt)
            seen.setdefault(key, set()).add(prof.fps())
        for key in sorted(seen):
            st, w, h, fmt = key
            fps = ",".join(str(f) for f in sorted(seen[key], reverse=True))
            out.append(f"    {st:6s} {w:5d}x{h:<4d} {fmt:5s} fps {fps}")
    return "\n".join(out)


def sharpness_var_laplacian(bgr: np.ndarray) -> Optional[float]:
    """Variance of the Laplacian. HIGH is sharp. None if opencv is absent.

    WHAT IT IS FOR: an offline pass dropping the blurred frames of a pan.
    That is a comparison BETWEEN FRAMES OF THE SAME SCENE, which is the only
    comparison this number supports - a sharp photograph of a blank wall
    scores lower than a blurred one of a bookshelf, so there is no absolute
    threshold to write down and anyone who writes one down will be dropping
    the good frames of the plain walls. Use a rolling window over neighbouring
    frames.

    FULL RESOLUTION ON PURPOSE. Decimating first is about 3x cheaper (measured
    on the Jetson: 2.44 ms -> 0.83 ms at 848x480) and it ALIASES high spatial
    frequencies back in, which is exactly the signal being measured.
    """
    try:
        import cv2
    except ImportError:                              # pragma: no cover
        return None
    g = cv2.cvtColor(np.asarray(bgr), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


# --------------------------------------------------------------------------
# the real camera
# --------------------------------------------------------------------------

class RealSenseSource:
    """Aligned colour and depth off a D455, with the clocks set up correctly.

    Capture settings come from a `CaptureConfig`, which is empty by default,
    so with nothing asked for this behaves exactly as it always has. What was
    applied is on `self.capture_meta` and rides every frame header.
    """

    def __init__(self, width: int, height: int, fps: int,
                 capture: Optional[CaptureConfig] = None,
                 log=print):
        try:
            import pyrealsense2 as rs
        except ImportError as e:                    # pragma: no cover
            raise SystemExit(
                "pyrealsense2 is not installed for this interpreter.\n"
                "  The Pi has librealsense 2.56.3 built from source with\n"
                "  FORCE_RSUSB_BACKEND; see pi5-jetson-link-plan section 2."
            ) from e
        self.rs = rs
        self.log = log
        # The constructor arguments are the DEFAULT and the environment is the
        # override; see capture_from_env for why round that way.
        cfg_cap = capture if capture is not None else CaptureConfig(
            width=width, height=height, fps=fps)
        self.capture = capture_from_env(cfg_cap)
        width, height, fps = (self.capture.width, self.capture.height,
                              self.capture.fps)

        dw = self.capture.depth_width or width
        dh = self.capture.depth_height or height
        # AND THEN CHECK IT AGAINST THE DEVICE. "None means the same as
        # colour" is the right default for a caller that says nothing, and it
        # is exactly wrong for a caller that sets a COLOUR size the depth
        # sensor cannot match: `--camera-capture width=1280,height=800` then
        # propagated 1280x800 into a depth stream that stops at 1280x720, and
        # the run died on a pairing nobody typed.
        picked = choose_depth_size(dw, dh, fps)
        if picked is not None:
            dw, dh, why = picked
            if why:
                self.log(f"[camera] {why}")

        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        try:
            self.profile = self.pipe.start(cfg)
        except RuntimeError as e:
            # A REFUSED PROFILE MUST SAY WHAT IS ON OFFER. librealsense says
            # "Couldn't resolve requests" and nothing else, which reads as a
            # broken camera rather than as an unsupported combination, and the
            # answer is a table only the device has.
            raise SystemExit(
                f"the D455 refused colour {width}x{height} + depth "
                f"{dw}x{dh} @ {fps} fps:\n    {e}\n\n"
                + self._profile_table()
                + "\n  Note depth need not match colour: rs.align(color) "
                  "resamples it either way,\n  so a smaller depth stream "
                  "costs USB bandwidth rather than geometry.\n"
                  "  Full tables and the achieved frame rates: "
                  "measure_camera_capture.py --phase dp") from e
        self.align = rs.align(rs.stream.color)

        dev = self.profile.get_device()
        ds = dev.first_depth_sensor()
        self.depth_scale = float(ds.get_depth_scale())

        # See point 2 in the module docstring. This is a refusal, not a
        # warning: everything downstream treats t_capture_ns as the host's
        # realtime clock and there is no way to notice from the far end that
        # it is not.
        ok = False
        for s in dev.query_sensors():
            if s.supports(rs.option.global_time_enabled):
                s.set_option(rs.option.global_time_enabled, 1)
                ok = ok or s.get_option(rs.option.global_time_enabled) > 0
        if not ok:
            self.pipe.stop()
            raise SystemExit(
                "global_time_enabled is not available on this device.\n"
                "t_capture_ns would be a free-running sensor counter and the\n"
                "whole clock chain in camera_client.py rests on it being the\n"
                "host's CLOCK_REALTIME. Refusing to start.")

        # The colour stream's intrinsics, which after alignment describe BOTH
        # images. Read off the device (REALSENSE_PLAN 16.5: confirm f_x
        # against what the camera REPORTS; a spec sheet is not a measurement).
        vs = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        i = vs.get_intrinsics()
        self.intrinsics = {"width": int(i.width), "height": int(i.height),
                           "fx": float(i.fx), "fy": float(i.fy),
                           "ppx": float(i.ppx), "ppy": float(i.ppy),
                           "model": str(i.model),
                           "coeffs": [float(c) for c in i.coeffs]}

        self._colour = self._colour_sensor(dev)
        self.capture_meta: Dict[str, Any] = {"requested": self.capture.summary()}
        self.frame_meta: Dict[str, Any] = {}
        self._apply_capture()

    # -- the device's own tables, for error messages that help --------------

    def _profile_table(self) -> str:
        return profile_table()

    def _colour_sensor(self, dev):
        rs = self.rs
        for s in dev.query_sensors():
            for p in s.get_stream_profiles():
                if p.stream_type() == rs.stream.color:
                    return s
        return None                                  # pragma: no cover

    # -- applying the capture settings --------------------------------------

    def _get(self, option) -> Optional[float]:
        s = self._colour
        try:
            if s is None or not s.supports(option):
                return None
            return float(s.get_option(option))
        except Exception:                            # pragma: no cover
            return None

    def _set(self, option, value) -> bool:
        s = self._colour
        try:
            if s is None or not s.supports(option):
                return False
            s.set_option(option, float(value))
            return True
        except Exception:                            # pragma: no cover
            return False

    def _exposure_unit_us(self, option) -> float:
        """`exposure_unit_us` against this option's own advertised range."""
        s = self._colour
        try:
            r = s.get_option_range(option)
        except Exception:                            # pragma: no cover
            return 1.0
        return exposure_unit_us(float(r.max))

    def _set_exposure_us(self, option, us: float) -> Optional[float]:
        """Write an exposure in MICROSECONDS to an option in its own units."""
        unit = self._exposure_unit_us(option)
        raw = max(1.0, round(us / unit))
        if not self._set(option, raw):
            return None
        back = self._get(option)
        return None if back is None else back * unit

    def _snap_mains(self, us: float) -> float:
        return snap_to_mains(us, self.capture.mains_hz)

    def _apply_capture(self) -> None:
        rs = self.rs
        c = self.capture
        applied: Dict[str, Any] = {}

        # An exposure CEILING only means anything if the camera is not allowed
        # to stretch a frame to fit a longer exposure, so the two go together.
        if c.ae_max_us is not None and c.ae_priority is None:
            c.ae_priority = 0
        if c.ae_priority is not None:
            applied["ae_priority_set"] = self._set(
                rs.option.auto_exposure_priority, c.ae_priority)

        # THE AUTO EXPOSURE CEILING IS NOT AVAILABLE ON THIS CAMERA'S COLOUR
        # SENSOR, which is the whole reason the ceiling is ALSO enforced by
        # the latch below. Measured 2026-09-05, D455 firmware 5.17.3.10:
        #
        #   Stereo Module   auto_exposure_limit  1..200000, toggle present
        #   RGB Camera      NEITHER OPTION EXISTS
        #
        # So on the colour stream a ceiling can only be held by choosing the
        # shutter ourselves, and asking for one therefore implies a lock. It
        # is still written where the option exists, because another device in
        # this family may have it and a ceiling the camera enforces itself is
        # better than one this file enforces once at startup.
        ceiling_by_device = False
        if c.ae_max_us is not None:
            on = self._set(rs.option.auto_exposure_limit_toggle, 1)
            got = self._set_exposure_us(rs.option.auto_exposure_limit,
                                        c.ae_max_us)
            applied["ae_limit_toggle"] = on
            applied["ae_limit_us_readback"] = got
            ceiling_by_device = on and got is not None
            if not ceiling_by_device:
                self.log("  the colour sensor has no auto exposure limit, so "
                         "the blur ceiling is held by LOCKING the shutter "
                         "instead")

        if (c.lock or c.exposure_us is not None or c.gain is not None
                or c.wb_k is not None
                or (c.ae_max_us is not None and not ceiling_by_device)):
            self._latch(applied)

        # Whatever the camera is actually set to now, however it got there.
        # The RECORD is the point: a session that cannot say what it was taken
        # under cannot be compared with another one.
        unit_e = self._exposure_unit_us(rs.option.exposure)
        e = self._get(rs.option.exposure)
        applied["exposure_us"] = None if e is None else e * unit_e
        applied["gain"] = self._get(rs.option.gain)
        applied["white_balance_k"] = self._get(rs.option.white_balance)
        applied["auto_exposure"] = self._get(rs.option.enable_auto_exposure)
        applied["auto_white_balance"] = self._get(
            rs.option.enable_auto_white_balance)
        applied["power_line_frequency"] = self._get(
            rs.option.power_line_frequency)
        applied["exposure_option_unit_us"] = unit_e
        self.capture_meta["applied"] = applied

    # -- the latch, which had to be rebuilt around a measurement ------------
    #
    # THE FIRST VERSION ASKED THE CAMERA WHAT AUTO EXPOSURE HAD CHOSEN AND THE
    # CAMERA DOES NOT KNOW. Measured on the D455, firmware 5.17.3.10, on the
    # Jetson, 2026-09-05:
    #
    #     auto exposure ON, settled     image mean luma 114.2
    #     the option readback then      exposure 167 (16.7 ms), gain 64
    #     those SAME values set by hand image mean luma  32.1
    #
    # A factor of 3.6 in brightness between "what the option says" and "what
    # the picture looks like", so the readback is the last value anyone WROTE,
    # not the value auto is using. The other route - the frame's own
    # `actual_exposure` metadata - reads as unsupported on this kernel, so
    # there is no way to ask at all.
    #
    # Latching the readback would therefore have frozen the camera 3.6x darker
    # than the room, on a session that looks correct in the log and wrong in
    # every frame. That is this project's silent-killer shape exactly.
    #
    # SO THE LATCH MEASURES THE PICTURE INSTEAD. Auto's own choice cannot be
    # read, but the IMAGE auto produced can be: its mean luma is the target,
    # and manual exposure and gain are searched until the same brightness
    # comes back. The camera is not asked anything it does not know.
    #
    # Measured response of this room at 848x480, mean luma against the manual
    # pair, which is what makes the search a bisection rather than a guess:
    #
    #     exposure    gain 16   gain 64   gain 128
    #      4.0 ms       6.4      11.1      43.3
    #      8.3 ms      12.9      19.8      65.4
    #     16.6 ms      22.7      32.5      95.5
    #     25.0 ms      30.7      42.4     119.0
    #     33.0 ms      36.0      48.9     135.0
    #
    # Monotone in both, which it has to be for any of this to work.

    def _luma(self, n: int = 3, drop: int = 4) -> Optional[float]:
        """Mean Rec.601 luma over a few frames, after letting the pipe settle.

        The DROP is not politeness. A colour option written to a UVC device
        takes effect some frames later, and averaging across the change reads
        as a half-applied setting - which during a bisection sends the search
        the wrong way and settles on the wrong exposure.
        """
        vals = []
        for i in range(n + drop):
            try:
                fs = self.pipe.wait_for_frames(2000)
            except RuntimeError:                     # pragma: no cover
                break
            c = fs.get_color_frame()
            if not c or i < drop:
                continue
            a = np.asanyarray(c.get_data()).astype(np.float32)
            vals.append(float((0.114 * a[..., 0] + 0.587 * a[..., 1]
                               + 0.299 * a[..., 2]).mean()))
        return float(np.mean(vals)) if vals else None

    def _exposure_bounds_us(self) -> Tuple[float, float]:
        """The shutter range this run may use, in microseconds.

        THREE THINGS BOUND IT and the tightest wins:
          the option's own range,
          one frame period - past it the camera has to drop frames, and a
            capture that silently halves its rate is worse than a dark one,
          the caller's blur ceiling.
        """
        rs = self.rs
        unit = self._exposure_unit_us(rs.option.exposure)
        lo, hi = unit, 1e6
        try:
            r = self._colour.get_option_range(rs.option.exposure)
            lo, hi = float(r.min) * unit, float(r.max) * unit
        except Exception:                            # pragma: no cover
            pass
        hi = min(hi, 1e6 / max(1.0, float(self.capture.fps)))
        if self.capture.ae_max_us is not None:
            hi = min(hi, float(self.capture.ae_max_us))
        return lo, max(lo, hi)

    def _gain_ladder(self) -> List[float]:
        """Gains to try, LOWEST FIRST, because gain is noise.

        Read off the option's range rather than typed: this device is 0..128
        and another is 16..248, and a typed ladder would be silently outside
        one of them.
        """
        try:
            r = self._colour.get_option_range(self.rs.option.gain)
            lo, hi = float(r.min), float(r.max)
        except Exception:                            # pragma: no cover
            return [64.0]
        return [lo + f * (hi - lo) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]

    def _latch(self, applied: Dict[str, Any]) -> None:
        rs = self.rs
        c = self.capture

        # 1. Let auto look at the room, and measure WHAT IT PRODUCED.
        self._set(rs.option.enable_auto_exposure, 1)
        self._set(rs.option.enable_auto_white_balance, 1)
        t_end = time.monotonic() + max(0.0, c.settle_s)
        n = 0
        while time.monotonic() < t_end:
            try:
                self.pipe.wait_for_frames(2000)
                n += 1
            except RuntimeError:                     # pragma: no cover
                break
        applied["settle_frames"] = n
        target = self._luma(n=5, drop=0)
        applied["auto_luma"] = None if target is None else round(target, 3)

        # 2. Freeze the white balance. There is no search for this one on
        #    purpose: for a reconstruction CONSTANT beats CORRECT, because a
        #    global tint is one number the optimiser never has to explain and
        #    a tint that CHANGES is geometry it invents. The option readback
        #    lies here for the same reason it does for exposure, so what gets
        #    frozen is the option's own value (4600 K on this device) rather
        #    than auto's unknowable choice.
        self._set(rs.option.enable_auto_white_balance, 0)
        if c.wb_k is not None:
            self._set(rs.option.white_balance, c.wb_k)

        self._set(rs.option.enable_auto_exposure, 0)
        e_lo, e_hi = self._exposure_bounds_us()
        applied["exposure_search_us"] = [round(e_lo, 1), round(e_hi, 1)]

        # 3. An explicitly requested shutter skips the search for exposure and
        #    searches the GAIN instead, which is the same problem one axis over.
        if c.exposure_us is not None:
            want = self._snap_mains(min(float(c.exposure_us), e_hi))
            self._set_exposure_us(rs.option.exposure, want)
            best = None
            for g in self._gain_ladder():
                self._set(rs.option.gain, g)
                got = self._luma()
                if got is None:
                    break
                if best is None or (target is not None
                                    and abs(got - target) < abs(best[1] - target)):
                    best = (g, got)
                if target is not None and got >= target:
                    break
            if best is not None:
                self._set(rs.option.gain, best[0])
                applied["match_luma"] = round(best[1], 3)
            return

        if target is None:                           # pragma: no cover
            return

        # 4. The lowest gain that can REACH the target within the shutter
        #    bound, then a bisection on the shutter at that gain. Lowest gain
        #    first because gain is noise and noise is the one thing a longer
        #    exposure buys back.
        self._set_exposure_us(rs.option.exposure, e_hi)
        chosen_g = None
        for g in self._gain_ladder():
            self._set(rs.option.gain, g)
            got = self._luma()
            if got is not None and got >= target:
                chosen_g = g
                break
        if chosen_g is None:
            # THE TARGET IS OUT OF REACH, and it is said out loud rather than
            # left as a dark session. This is the honest outcome of a blur
            # ceiling in a dim room: the shutter cannot grow and the gain has
            # run out, so the capture is underexposed by a known amount and
            # the operator can add light, drive slower, or accept it.
            chosen_g = self._gain_ladder()[-1]
            self._set(rs.option.gain, chosen_g)
            got = self._luma()
            applied["target_unreachable"] = True
            applied["match_luma"] = None if got is None else round(got, 3)
            applied["gain"] = chosen_g
            self.log(f"  WARNING: at the {e_hi:.0f} us shutter ceiling and "
                     f"maximum gain the image reaches luma "
                     f"{-1.0 if got is None else got:.1f} against auto's "
                     f"{target:.1f}. The capture is UNDEREXPOSED: raise "
                     f"--ae-max-us, add light, or accept it.")
            return

        lo, hi = e_lo, e_hi
        best = None
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            self._set_exposure_us(rs.option.exposure, mid)
            got = self._luma()
            if got is None:                          # pragma: no cover
                break
            # THE BEST SHUTTER TRIED, not the midpoint of the interval it left
            # behind. Taking the interval's midpoint after the loop is a
            # different exposure from the one that was measured - every
            # iteration moves one end TO the mid - and it measured +6.8%
            # against the target on the real camera where the tried value was
            # inside 1%. A search that does not return the thing it tested is
            # not a search.
            if best is None or abs(got - target) < abs(best[1] - target):
                best = (mid, got)
            if got > target:
                hi = mid
            else:
                lo = mid
            if abs(got - target) <= 0.02 * target:
                break
        final = self._snap_mains(best[0] if best else 0.5 * (lo + hi))
        applied["exposure_us_readback"] = self._set_exposure_us(
            rs.option.exposure, final)
        got = self._luma()
        applied["match_luma"] = None if got is None else round(got, 3)
        applied["match_error_pct"] = (
            None if got is None else round(100.0 * (got - target) / target, 2))

    def banner(self) -> List[str]:
        """The lines the operator needs to see before a capture, and the same
        lines a recorded session carries. One source, so they cannot drift."""
        a = self.capture_meta.get("applied", {})
        c = self.capture
        auto_e = a.get("auto_exposure")
        auto_w = a.get("auto_white_balance")
        def _f(v, fmt="{:.0f}"):
            return "?" if v is None else fmt.format(v)
        out = [f"  capture {c.width}x{c.height}@{c.fps}   "
               f"exposure {_f(a.get('exposure_us'))} us "
               f"({'AUTO' if auto_e else 'LOCKED'})   "
               f"gain {_f(a.get('gain'))}   "
               f"wb {_f(a.get('white_balance_k'))} K "
               f"({'AUTO' if auto_w else 'LOCKED'})"]
        if c.ae_max_us is not None:
            out.append(f"  auto exposure ceiling {c.ae_max_us:.0f} us, "
                       f"readback {_f(a.get('ae_limit_us_readback'))} us   "
                       f"(exposure option unit "
                       f"{_f(a.get('exposure_option_unit_us'))} us, deduced "
                       f"from its range)")
        if a.get("auto_luma") is not None:
            out.append(
                f"  latched by MATCHING the picture: auto exposure produced "
                f"mean luma {a['auto_luma']:.1f}, the locked pair reproduces "
                f"{_f(a.get('match_luma'), '{:.1f}')}"
                + ("" if a.get("match_error_pct") is None
                   else f" ({a['match_error_pct']:+.1f}%)"))
            out.append("  (the camera cannot report what auto chose - its "
                       "option readback is the last value WRITTEN, measured "
                       "3.6x off on this device)")
        if a.get("target_unreachable"):
            out.append("  UNDEREXPOSED: the shutter ceiling and the maximum "
                       "gain together cannot reach auto's brightness")
        if c.mains_hz:
            out.append(f"  exposure snapped DOWN to a multiple of "
                       f"{1e6 / (2.0 * c.mains_hz):.0f} us, one half cycle "
                       f"of {c.mains_hz} Hz mains")
        if not auto_e and not auto_w:
            out.append("  photometrically FROZEN - right for a capture run, "
                       "wrong for driving from a bright room into a dark one")
        return out

    def read(self, timeout_ms: int = 2000
             ) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        fs = self.pipe.wait_for_frames(timeout_ms)
        fs = self.align.process(fs)
        d = fs.get_depth_frame()
        c = fs.get_color_frame()
        if not d or not c:
            return None
        # get_timestamp() is milliseconds on the host realtime clock, because
        # global time is on. The float is milliseconds with sub-ms precision,
        # so it multiplies to ns rather than being truncated to ms first.
        t_ns = int(round(c.get_timestamp() * 1e6))
        colour = np.asanyarray(c.get_data())
        # PER-FRAME FACTS, on the object rather than in the return value: the
        # tuple's shape is a contract two callers already depend on, and one
        # of them (camera_client.LocalCamera) is not this file's to change.
        meta: Dict[str, Any] = {}
        for name, key in (("exposure_us",
                           self.rs.frame_metadata_value.actual_exposure),
                          ("gain", self.rs.frame_metadata_value.gain_level),
                          ("wb_k",
                           self.rs.frame_metadata_value.white_balance)):
            try:
                if c.supports_frame_metadata(key):
                    meta[name] = float(c.get_frame_metadata(key))
            except Exception:                        # pragma: no cover
                pass
        if self.capture.sharpness:
            v = sharpness_var_laplacian(colour)
            if v is not None:
                meta["sharpness"] = round(v, 2)
            # MEAN LUMA RIDES WITH IT, and on this Jetson it is the ONLY
            # per-frame photometric number available at all: the frame's
            # `actual_exposure` and `gain_level` metadata read as unsupported
            # (measured 2026-09-05), so there is nothing else to say how
            # bright a given frame was. It also makes the sharpness number
            # readable - measured on this camera, same static scene, no
            # motion, exposure swept 4 ms to 16.7 ms:
            #
            #     mean luma    4.2   8.1  11.9  15.6  18.2  26.6
            #     varLap      79.7 149.1 208.7 266.8 302.8 413.8
            #     ratio       19.1  18.4  17.6  17.1  16.7  15.5
            #
            # varLap tracks BRIGHTNESS almost linearly with focus and motion
            # held still, so comparing two frames taken at different
            # exposures says nothing about which is sharper. Under a LOCKED
            # exposure the comparison is fair; under auto exposure divide by
            # this number first.
            b = np.asarray(colour, dtype=np.float32)
            meta["luma"] = round(float((0.114 * b[..., 0] + 0.587 * b[..., 1]
                                        + 0.299 * b[..., 2]).mean()), 2)
        self.frame_meta = meta
        return colour, np.asanyarray(d.get_data()), t_ns

    def close(self) -> None:
        try:
            self.pipe.stop()
        except Exception:
            pass


# --------------------------------------------------------------------------
# the stand-in
# --------------------------------------------------------------------------

class FakeSource:
    """A synthetic room: a back wall, a floor, and a box on it.

    Rendered analytically from a camera at the origin looking down +Z of its
    OWN optical frame, so it is geometrically consistent - the depth really is
    the range to the surface the colour came from - and a fusion run against
    it produces a correct answer rather than a plausible one. That is what
    makes it useful as a transport gate AND as a fixture.

    The box slides sideways with time so a subscriber can see frames actually
    changing, and so the carve and the colour both have something that moves.
    """

    def __init__(self, width: int, height: int, fps: int):
        self.w, self.h, self.fps = width, height, fps
        self.depth_scale = 0.001
        # MEASURED, not "D455-ish": 88.97 deg is this unit's own depth
        # HFOV at 848x480 (fx 431.717, serial 313522303117, measured
        # 2026-09-07). MIRRORED from sim/camera_sim.HFOV_DEG rather
        # than imported, because this file has to run on the Pi with no
        # sim package - the same rule as ray_extractor_v2's
        # LOW_ENABLED_DEFAULT - and verify_fixlists 30 pins the pair
        # equal behaviourally rather than by grepping the literal.
        f = 0.5 * width / math.tan(math.radians(0.5 * 88.97))
        self.intrinsics = {"width": width, "height": height,
                           "fx": f, "fy": f,
                           "ppx": (width - 1) / 2.0,
                           "ppy": (height - 1) / 2.0,
                           "model": "none", "coeffs": [0.0] * 5}
        u, v = np.meshgrid(np.arange(width, dtype=np.float32),
                           np.arange(height, dtype=np.float32))
        self.dx = (u - self.intrinsics["ppx"]) / f
        self.dy = (v - self.intrinsics["ppy"]) / f
        self._holes = (((np.arange(height)[:, None] * 7
                         + np.arange(width)[None, :] * 13) % 997) < 8)
        self._t0 = time.monotonic()
        # The same two surfaces the real source exposes, so `main()` never has
        # to ask which kind of camera it has.
        self.capture = CaptureConfig(width=width, height=height, fps=fps)
        self.capture_meta = {"applied": {"source": "fake"}}
        self.frame_meta: Dict[str, Any] = {}

    def banner(self):
        return ["  synthetic room: no exposure, no white balance, no blur"]

    def read(self, timeout_ms: int = 2000):
        t = time.monotonic() - self._t0
        time.sleep(max(0.0, 1.0 / self.fps))
        wall_z, box_z = 4.0, 1.8
        bx = 0.6 * math.sin(0.4 * t)                 # box centre, optical X
        # ranges along the optical Z axis
        z = np.full((self.h, self.w), wall_z, np.float32)
        col = np.empty((self.h, self.w, 3), np.uint8)
        col[:] = (150, 140, 130)                     # BGR, a grey-blue wall
        # floor: optical Y is DOWN, the camera is 0.4 m up, so the floor is at
        # optical y = +0.4 and a ray reaches it at z = 0.4 / dy for dy > 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = np.where(self.dy > 1e-6, 0.4064 / self.dy, np.inf)
        floor = zf < z
        z = np.where(floor, zf, z)
        col[floor] = (90, 105, 120)                  # BGR, a warm floor
        box = ((np.abs(self.dx * box_z - bx) < 0.28)
               & (self.dy * box_z < 0.30) & (self.dy * box_z > -0.20)
               & (box_z < z))
        z = np.where(box, box_z, z)
        col[box] = (70, 200, 90)                     # BGR, a green box
        z16 = np.clip(z / self.depth_scale, 0, 65535).astype(np.uint16)
        # Real depth has holes, and a stand-in with none of them exercises
        # none of the code that exists for them. This punches a fixed
        # scattered ~0.8% so the `no_depth` counter is non-zero here too.
        z16[self._holes] = 0
        return col, z16, time.time_ns()

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------
# the gimbal, when there is one
# --------------------------------------------------------------------------

class NoGimbal:
    """No gimbal attached. Reports None, not zero.

    "The camera is bolted at zero" and "nobody asked" are different claims and
    the header keeps them apart, so a recorded session can say which one it
    was taken under. CLAUDE.md 17.3 is the cost of a log that could not say
    what contract it ran under.
    """

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[int]]:
        return None, None, None

    def close(self) -> None:
        pass


def _open_gimbal(port: Optional[str]):
    """(gimbal, banner lines). Falls back to NoGimbal, LOUDLY.

    An operator who typed --gimbal asked for one, so a port that is not there
    has to say so in a way they cannot miss. It does NOT kill the run: the
    same choice `--camera local` already makes when the board is unplugged
    (CLAUDE.md 17.10c), and the fallback is honest rather than convenient -
    NoGimbal reports null, so a session taken with a failed gimbal is
    recorded as having had no gimbal, never as having had one at zero.

    CLAUDE.md 26 is the failure this is written against: a cloud that had
    stopped publishing looked byte-identical on the wire to one that was
    working. Silence must not look like working.
    """
    if not port:
        return NoGimbal(), ["  gimbal: none (angles ride the header as null)"]
    try:
        import gimbal_driver                            # noqa: PLC0415
        gim = gimbal_driver.SerialGimbal(port, gimbal_driver.BAUD)
        return gim, gim.banner()
    except Exception as exc:                            # noqa: BLE001
        return NoGimbal(), [
            f"  ** GIMBAL REQUESTED ON {port} AND IT DID NOT OPEN: {exc}",
            "  ** falling back to NO GIMBAL. Angles ride the header as NULL, "
            "so this run is",
            "  ** recorded as having had no gimbal - it is not recorded as a "
            "gimbal at zero.",
        ]


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bind", default=DEFAULT_BIND)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--height", type=int, default=HEIGHT)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--jpeg-quality", type=int, default=CL.JPEG_QUALITY)
    ap.add_argument("--zstd-level", type=int, default=CL.ZSTD_LEVEL)
    ap.add_argument("--publish-hz", type=float, default=0.0,
                    help="throttle below the camera rate; 0 sends every frame")
    # -- capture settings, for a run that feeds a RECONSTRUCTION -----------
    # None of these has a default that changes anything: with none of them
    # given the camera keeps doing whatever it powers up doing, which is what
    # every drive so far has run under.
    ap.add_argument("--lock-exposure", action="store_true",
                    help="let auto exposure and auto white balance settle, "
                         "then FREEZE them for the rest of the run. Splatting "
                         "fits one photometric model to every frame, so a "
                         "camera that changes its mind mid-capture is "
                         "explained away as invented geometry.")
    ap.add_argument("--settle-s", type=float, default=2.0,
                    help="how long auto is given to converge before latching")
    ap.add_argument("--exposure-us", type=float, default=None,
                    help="explicit shutter in microseconds; implies a lock")
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--wb", type=float, default=None,
                    help="white balance in kelvin; implies a lock")
    ap.add_argument("--ae-max-us", type=float, default=None,
                    help="ceiling on what AUTO exposure may choose, in "
                         "microseconds. The motion blur lever: the colour "
                         "sensor is rolling shutter and blur cannot be "
                         "undone downstream.")
    ap.add_argument("--mains", type=int, default=None, choices=(50, 60),
                    help="mains frequency. A locked exposure is snapped DOWN "
                         "to a whole number of half cycles, so lighting "
                         "cannot beat against the shutter.")
    ap.add_argument("--sharpness", action="store_true",
                    help="variance of the Laplacian per frame, in the header, "
                         "for an offline pass to drop blurred frames with. "
                         "Costs 2.4 ms a frame at 848x480 on the Jetson.")
    ap.add_argument("--list-profiles", action="store_true",
                    help="print what the attached camera supports and exit")
    ap.add_argument("--fake", action="store_true",
                    help="synthetic room, no camera needed. Proves the "
                         "transport before the camera complicates it.")
    ap.add_argument("--gimbal", default=None, metavar="PORT",
                    help="serial port of the Waveshare General Driver board, "
                         "e.g. /dev/ttyUSB0. With no gimbal the angle fields "
                         "ride the header as NULL, which is a different claim "
                         "from an angle of zero and is recorded as one. The "
                         "angles are READ BACK from the servos, never the "
                         "commanded value - REALSENSE_PLAN 2.1, 'a commanded "
                         "angle is not an angle'.")
    ap.add_argument("--frames", type=int, default=0,
                    help="stop after N frames (0 runs until interrupted)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    cap = CaptureConfig(
        width=a.width, height=a.height, fps=a.fps,
        lock=bool(a.lock_exposure), settle_s=a.settle_s,
        exposure_us=a.exposure_us, gain=a.gain, wb_k=a.wb,
        ae_max_us=a.ae_max_us, mains_hz=a.mains, sharpness=bool(a.sharpness))
    if a.list_profiles:
        # No pipeline: the whole point is to answer when the profile you
        # wanted is the one that will not start.
        print(profile_table())
        return 0
    src = (FakeSource(a.width, a.height, a.fps) if a.fake
           else RealSenseSource(a.width, a.height, a.fps, capture=cap))
    pub = CL.Publisher(a.bind)
    gim, gim_lines = _open_gimbal(a.gimbal)

    print(f"{'FAKE ' if a.fake else ''}camera {a.width}x{a.height}@{a.fps} "
          f"-> {a.bind}")
    print(f"  depth scale {src.depth_scale:.6f} m/unit   "
          f"fx {src.intrinsics['fx']:.1f} fy {src.intrinsics['fy']:.1f} "
          f"ppx {src.intrinsics['ppx']:.1f} ppy {src.intrinsics['ppy']:.1f}")
    print(f"  jpeg q{a.jpeg_quality}  zstd -{a.zstd_level}")
    for line in gim_lines:
        print(line)
    for line in src.banner():
        print(line)

    stop = {"now": False}

    def _sig(*_):
        stop["now"] = True

    signal.signal(signal.SIGINT, _sig)
    try:
        signal.signal(signal.SIGTERM, _sig)
    except (AttributeError, ValueError):            # pragma: no cover
        pass

    seq = 0
    t_report = time.monotonic()
    bytes_since = 0
    frames_since = 0
    period = (1.0 / a.publish_hz) if a.publish_hz > 0 else 0.0
    t_last = 0.0
    try:
        while not stop["now"] and (a.frames <= 0 or seq < a.frames):
            got = src.read()
            if got is None:
                continue
            colour, depth, t_capture_ns = got
            now = time.monotonic()
            if period and (now - t_last) < period:
                continue
            t_last = now
            pan, tilt, t_gim = gim.read()
            parts = CL.encode_frame(
                seq, colour, depth, src.intrinsics,
                t_capture_ns=t_capture_ns,
                depth_scale=src.depth_scale,
                pan_left_deg=pan, tilt_down_deg=tilt, t_gimbal_ns=t_gim,
                quality=a.jpeg_quality, level=a.zstd_level,
                # THE SETTINGS RIDE EVERY FRAME, not just the session meta.
                # It is about 200 bytes against a 300 kB frame, and it makes
                # each frame self describing: an offline pass that has been
                # handed a subset of a session, or that is stitching two
                # sessions, can still say what each picture was taken with.
                # `sharpness` is per frame and is the point of the exercise.
                meta={"source": "fake" if a.fake else "d455",
                      "capture": src.capture_meta.get("applied", {}),
                      **src.frame_meta})
            pub.send(parts)
            seq += 1
            frames_since += 1
            bytes_since += sum(len(p) for p in parts)
            dt = now - t_report
            if dt >= 2.0 and not a.quiet:
                mbps = bytes_since * 8 / dt / 1e6
                print(f"  {seq:6d} frames   {frames_since / dt:5.1f} fps   "
                      f"{mbps:6.1f} Mbps   "
                      f"{bytes_since / frames_since / 1e3:5.0f} kB/frame")
                t_report, bytes_since, frames_since = now, 0, 0
    finally:
        src.close()
        gim.close()
        pub.close()
    print(f"\n{seq} frames published")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
