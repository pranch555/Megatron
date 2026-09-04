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
import signal
import sys
import time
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
# the real camera
# --------------------------------------------------------------------------

class RealSenseSource:
    """Aligned colour and depth off a D455, with the clocks set up correctly."""

    def __init__(self, width: int, height: int, fps: int):
        try:
            import pyrealsense2 as rs
        except ImportError as e:                    # pragma: no cover
            raise SystemExit(
                "pyrealsense2 is not installed for this interpreter.\n"
                "  The Pi has librealsense 2.56.3 built from source with\n"
                "  FORCE_RSUSB_BACKEND; see pi5-jetson-link-plan section 2."
            ) from e
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.profile = self.pipe.start(cfg)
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
        return (np.asanyarray(c.get_data()),
                np.asanyarray(d.get_data()), t_ns)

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
        f = 0.5 * width / math.tan(math.radians(0.5 * 87.0))   # D455-ish HFOV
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
    ap.add_argument("--fake", action="store_true",
                    help="synthetic room, no camera needed. Proves the "
                         "transport before the camera complicates it.")
    ap.add_argument("--frames", type=int, default=0,
                    help="stop after N frames (0 runs until interrupted)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    src = (FakeSource(a.width, a.height, a.fps) if a.fake
           else RealSenseSource(a.width, a.height, a.fps))
    pub = CL.Publisher(a.bind)
    gim = NoGimbal()

    print(f"{'FAKE ' if a.fake else ''}camera {a.width}x{a.height}@{a.fps} "
          f"-> {a.bind}")
    print(f"  depth scale {src.depth_scale:.6f} m/unit   "
          f"fx {src.intrinsics['fx']:.1f} fy {src.intrinsics['fy']:.1f} "
          f"ppx {src.intrinsics['ppx']:.1f} ppy {src.intrinsics['ppy']:.1f}")
    print(f"  jpeg q{a.jpeg_quality}  zstd -{a.zstd_level}  "
          f"gimbal: none (angles ride the header as null)")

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
                meta={"source": "fake" if a.fake else "d455"})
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
