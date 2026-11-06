"""check_camera.py - is the Intel RealSense D455 reachable from this Mac, and what does it deliver.

    cd d455_vision
    sudo .venv/bin/python check_camera.py --depth     # depth + colour through Intel's SDK
    .venv/bin/python check_camera.py --webcam         # colour only, as a plain macOS webcam

TWO ROUTES TO ONE CAMERA, AND MACOS GUARDS THEM DIFFERENTLY.

  DEPTH, through the SDK (pyrealsense2-macosx 2.56.5). On macOS 12 and later
  the SDK has to run as root. Without root it finds the device and then fails
  to open it with "failed to set power state" (seen on this Mac 2026-11-05).
  That is a macOS USB restriction, not a camera fault, and it does not exist on
  Linux, where a udev rule grants the access instead.

  COLOUR, through AVFoundation and OpenCV. macOS lists the D455's RGB sensor as
  an ordinary webcam ("Intel(R) RealSense(TM) Depth Camera 455  RGB"), so
  colour needs no SDK and no root, only the macOS camera permission for the
  app the command runs in. Hand signs and faces need colour only; depth is for
  how far away the person is, which FOLLOW needs and the gestures do not.

EVERYTHING PRINTED IS MEASURED from frames actually received. The frame rate
is timed frames over wall time after a warm-up, because auto exposure is still
settling in the first frames. The centre distance is the median of the
non-zero depth pixels in a PATCH x PATCH square at the image centre; zero is
the SDK's "no depth here", so it is excluded rather than averaged in.
Snapshots go to captures/, which git ignores.

Not the same job as `measure_camera_capture.py` (exposure and white balance
for splatting, on the Jetson) or `pi_camera_node.py` (the Pi's frame
publisher): this one only answers "does the Mac see it, and how well".
"""

from __future__ import annotations

import argparse
import faulthandler
import os
import sys
import time

faulthandler.enable()   # a crash in Intel's SDK otherwise prints only "segmentation fault"

import cv2
import numpy as np

import d455_camera as CAM
from d455_camera import D455_RGB_NATIVE

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = os.path.join(HERE, "captures")

WARMUP_FRAMES = 15      # not timed: auto exposure settles here
TIMED_FRAMES = 60       # 2 s at 30 fps, 4 s at 15
PATCH = 21              # centre patch side, pixels, for the distance reading
DEPTH_VIS_MAX_M = 5.0   # the depth picture maps 0 to this many metres onto the colour scale
FRAME_TIMEOUT_MS = 5000
MAX_FPS = 30            # the most a person-following loop needs; higher modes cost USB bandwidth


# -- small helpers ---------------------------------------------------------

def _hand_back(path: str) -> None:
    """Under sudo a new file belongs to root; give it to the user who ran sudo."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        try:
            os.chown(path, int(uid), int(gid))
        except OSError:
            pass


def _save(name: str, img: np.ndarray) -> str:
    os.makedirs(CAPTURES, exist_ok=True)
    _hand_back(CAPTURES)
    path = os.path.join(CAPTURES, name)
    cv2.imwrite(path, img)
    _hand_back(path)
    return path


def _centre_depth_m(z: np.ndarray, scale: float):
    h, w = z.shape
    r = PATCH // 2
    patch = z[h // 2 - r:h // 2 + r + 1, w // 2 - r:w // 2 + r + 1]
    nz = patch[patch > 0]
    if nz.size == 0:
        return None, 0.0
    return float(np.median(nz)) * scale, nz.size / patch.size


# -- route 1: depth through the SDK ----------------------------------------

def _pick_profile(profiles, stream, fmt, prefer=(640, 480)):
    """The best mode the camera itself offers for this stream, read from the
    device rather than assumed: USB 2 offers far fewer modes than USB 3, and a
    hard-coded 848x480 at 30 fps would simply fail to start on USB 2."""
    best = None
    for p in profiles:
        if p.stream_type() != stream or p.format() != fmt or p.fps() > MAX_FPS:
            continue
        v = p.as_video_profile()
        w, h, fps = v.width(), v.height(), p.fps()
        score = ((w, h) == prefer, fps, -abs(w * h - prefer[0] * prefer[1]))
        if best is None or score > best[0]:
            best = (score, (w, h, fps))
    return best[1] if best else None


def check_depth() -> bool | None:
    print("\n== DEPTH: Intel RealSense SDK ==")
    try:
        import pyrealsense2 as rs
    except ImportError as e:
        print(f"  FAIL  the SDK is not installed in this environment: {e}")
        return False
    if os.geteuid() != 0:
        print("  SKIP  on macOS the SDK has to run as root. Run:")
        print("        sudo .venv/bin/python check_camera.py --depth")
        return None

    ctx = rs.context()
    devs = ctx.query_devices()
    print(f"  devices found                  {len(devs)}")
    if len(devs) == 0:
        print("  FAIL  no RealSense device. Check the cable and that it shows in")
        print("        System Information > USB.")
        return False
    dev = devs[0]
    info = {}
    for key in ("name", "serial_number", "firmware_version",
                "recommended_firmware_version", "usb_type_descriptor", "product_line"):
        try:
            info[key] = dev.get_info(getattr(rs.camera_info, key))
        except Exception:  # not every field exists on every firmware
            info[key] = "n/a"
        print(f"  {key:30s} {info[key]}")
    if info["usb_type_descriptor"].startswith("2"):
        print(f"  WARN  connected as USB {info['usb_type_descriptor']}, not USB 3. Only low")
        print("        resolution and frame rate modes exist on USB 2. Plug it straight")
        print("        into the Mac with a USB 3 cable, firmly and in one quick push.")

    profiles = [p for s in dev.query_sensors() for p in s.get_stream_profiles()]
    d = _pick_profile(profiles, rs.stream.depth, rs.format.z16)
    c = _pick_profile(profiles, rs.stream.color, rs.format.bgr8)
    print(f"  best depth mode offered        {d}")
    print(f"  best colour mode offered       {c}")

    attempts = []
    if d and c:
        attempts.append(("depth + colour", d, c))
    if d:
        attempts.append(("depth only", d, None))
    if c:
        attempts.append(("colour only", None, c))

    for label, dp, cp in attempts:
        cfg = rs.config()
        cfg.enable_device(info["serial_number"])
        if dp:
            cfg.enable_stream(rs.stream.depth, dp[0], dp[1], rs.format.z16, dp[2])
        if cp:
            cfg.enable_stream(rs.stream.color, cp[0], cp[1], rs.format.bgr8, cp[2])
        pipe = rs.pipeline(ctx)
        try:
            prof = pipe.start(cfg)
        except RuntimeError as e:
            print(f"  FAIL  {label} would not start: {e}")
            continue
        try:
            return _stream_depth(pipe, prof, label)
        finally:
            pipe.stop()
    print("  FAIL  no stream combination would start")
    return False


def _stream_depth(pipe, prof, label) -> bool:
    try:
        for _ in range(WARMUP_FRAMES):
            pipe.wait_for_frames(FRAME_TIMEOUT_MS)
        t0 = time.monotonic()
        for _ in range(TIMED_FRAMES):
            fs = pipe.wait_for_frames(FRAME_TIMEOUT_MS)
        fps = TIMED_FRAMES / (time.monotonic() - t0)
    except RuntimeError as e:
        print(f"  FAIL  {label} started but frames stopped arriving: {e}")
        return False
    print(f"  PASS  {label} streaming, {fps:.1f} frame sets per second (measured)")

    depth, colour = fs.get_depth_frame(), fs.get_color_frame()
    if depth:
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        z = np.asanyarray(depth.get_data())
        centre, covered = _centre_depth_m(z, scale)
        valid = float((z > 0).mean())
        print(f"  depth size                     {z.shape[1]}x{z.shape[0]}, 1 unit = {scale * 1000:.3f} mm")
        print(f"  pixels with a depth reading    {valid * 100:.0f}%")
        if centre is None:
            print("  centre distance                no reading at the centre (too close, or a dark or shiny surface)")
        else:
            print(f"  centre distance                {centre:.3f} m  ({covered * 100:.0f}% of the centre patch had a reading)")
        vis = cv2.applyColorMap(
            cv2.convertScaleAbs(z, alpha=255.0 / (DEPTH_VIS_MAX_M / scale)), cv2.COLORMAP_JET)
        h, w = z.shape
        r = PATCH // 2
        cv2.rectangle(vis, (w // 2 - r, h // 2 - r), (w // 2 + r, h // 2 + r), (255, 255, 255), 1)
        print(f"  saved                          {_save('sdk_depth.png', vis)}")
    if colour:
        img = np.asanyarray(colour.get_data())
        print(f"  colour size                    {img.shape[1]}x{img.shape[0]}")
        print(f"  saved                          {_save('sdk_colour.jpg', img)}")
    return True


# -- route 2: colour as a macOS webcam -------------------------------------

def check_webcam(index_override=None) -> bool:
    print("\n== COLOUR: the D455 as a macOS webcam ==")
    name = CAM.macos_lists_realsense()
    print(f"  macOS camera list              {name or 'no RealSense named (or no ffmpeg to ask)'}")
    if index_override is not None:
        idx = index_override
        print(f"  OpenCV index                   {idx} (given with --index, not checked)")
    else:
        hits = CAM.find_d455_index()
        if len(hits) != 1:
            print(f"  FAIL  expected exactly one camera that delivers {D455_RGB_NATIVE[0]}x{D455_RGB_NATIVE[1]},")
            print(f"        found {hits or 'none'}. If none: check the macOS camera permission")
            print("        below. If several: pass --index N and look at the saved picture.")
            return False
        idx = hits[0]
        print(f"  OpenCV index                   {idx} (the only camera that delivers "
              f"{D455_RGB_NATIVE[0]}x{D455_RGB_NATIVE[1]})")
    # Full size first, then whatever macOS opens it at. Full size is 2 MB a
    # frame uncompressed, which a USB 2 link may not carry at 30 fps.
    for size in (D455_RGB_NATIVE, None):
        label = f"{size[0]}x{size[1]} asked" if size else "default size"
        cap = CAM.open_at(idx, size)
        if cap is None:
            print(f"  FAIL  {CAM.PERMISSION_HELP}")
            return False
        try:
            frame, fps, why = _measure_webcam(cap)
        finally:
            cap.release()
        if frame is None:
            print(f"  FAIL  {label}: {why}")
            continue
        print(f"  PASS  colour streaming ({label}), {frame.shape[1]}x{frame.shape[0]} "
              f"at {fps:.1f} fps (measured)")
        print(f"  saved                          {_save('webcam_colour.jpg', frame)}")
        return True
    return False


def _measure_webcam(cap):
    """(last frame, fps, None) or (None, None, why). A just-opened AVFoundation
    camera returns False for a while before its first frame instead of
    blocking, so the warm-up waits for a real frame rather than counting reads."""
    if CAM.wait_first_frame(cap) is None:
        return None, None, f"no first frame within {CAM.FIRST_FRAME_TIMEOUT_S:.0f} s"
    for _ in range(WARMUP_FRAMES):
        cap.read()
    t0 = time.monotonic()
    frame = None
    for i in range(TIMED_FRAMES):
        ok, f = cap.read()
        if not ok:
            return None, None, f"frames stopped after {i} timed reads"
        frame = f
    return frame, TIMED_FRAMES / (time.monotonic() - t0), None


# -- main --------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--depth", action="store_true", help="only the SDK route (needs sudo on macOS)")
    ap.add_argument("--webcam", action="store_true", help="only the webcam route (no sudo)")
    ap.add_argument("--index", type=int, default=None, help="force the webcam index instead of finding it")
    a = ap.parse_args()
    both = not (a.depth or a.webcam)

    results = {}
    if a.depth or both:
        results["depth (SDK)"] = check_depth()
    if a.webcam or both:
        results["colour (webcam)"] = check_webcam(a.index)

    print("\n== SUMMARY ==")
    word = {True: "PASS", False: "FAIL", None: "SKIP"}
    for k, v in results.items():
        print(f"  {word[v]:5s} {k}")
    return 1 if any(v is False for v in results.values()) else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    # os._exit, not return: after a failed open, the SDK's own cleanup crashed
    # the interpreter on exit (exit 139) on this Mac, which would bury the
    # summary under a crash report that has nothing to do with the result.
    os._exit(code)
