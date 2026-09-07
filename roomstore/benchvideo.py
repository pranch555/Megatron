"""Would an encoded video stream beat one JPEG per frame? MEASURE, do not argue.

    # ffmpeg is not installed on this box; fetch a static one into a throwaway
    # directory so nothing touches the gsplat venv's site-packages
    /home/dgx/splat/venv/bin/pip install --dry-run --target /tmp/ffbin imageio-ffmpeg
    /home/dgx/splat/venv/bin/pip install --target /tmp/ffbin imageio-ffmpeg

    cd /home/dgx/code && PYTHONPATH=/tmp/ffbin \
        /home/dgx/splat/venv/bin/python -m roomstore benchvideo --room room2

The comparison people usually make is bytes at a fixed setting, which proves
nothing: H.264 at crf 28 and JPEG at q95 are not the same picture. This encodes
the SAME rendered frames both ways, decodes both back, and measures PSNR against
the raw render, so the bitrates being compared are at matched quality.

Three things the byte count alone will not tell you, so they are measured or
stated beside it:

  * LATENCY. Per-frame JPEG is intra-only: the first byte of a frame depends on
    nothing before it, so a client that jumps to a new pose sees it on the next
    frame. Inter-frame video is cheap precisely BECAUSE frames depend on their
    predecessors, and a decoder that joins mid-stream shows nothing until the
    next keyframe. `-tune zerolatency` removes B-frames and lookahead, which is
    why it is used here and why its bitrate advantage is smaller than a
    file-encoding benchmark would suggest.
  * MOTION. Interactive look-around is the WORST case for inter-frame coding:
    a drag translates the whole image, so almost nothing is static. This
    renders an actual pan rather than a still, or the measurement flatters
    video by a factor it will not deliver.
  * WHAT IT COSTS TO BUILD. JPEG over HTTP is an `<img>` tag and 40 lines. A
    live stream to a browser is WebRTC or Media Source Extensions, a signalling
    path, a per-client encoder session and a reconnection story.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import numpy as np


def find_ffmpeg() -> Optional[str]:
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                  # noqa: BLE001
        return None


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 10.0 * float(np.log10(255.0 ** 2 / max(mse, 1e-9)))


def render_pan(store_root: str, room_id: str, w: int, h: int, n: int,
               budget_mb: int) -> Tuple[np.ndarray, float]:
    """n frames of a plausible look-around. Returns (frames, median render ms).

    A PAN, not a still. Inter-frame coding wins on static pictures and this is
    a viewer for a person moving a camera, so a static benchmark would measure
    the case that does not happen.
    """
    from . import posemath
    from .renderer import RenderService, default_view
    from .store import RoomStore
    s = RoomStore(store_root)
    room = s.get(room_id)
    cam = room.data.get("camera", {})
    k = posemath.intrinsics(w, h, float(cam.get("fov_y_deg", 58.0)))
    vp = room.data.get("viewpath") or []
    svc = RenderService(s, budget_mb)
    frames, times = [], []
    try:
        svc.preload(room_id)
        for i in range(n):
            # 0.5 degrees of yaw per frame plus a slow crawl along the capture.
            # At 30 fps that is 15 deg/s, an unhurried look around, and it is
            # the motion rate a finger drag actually produces.
            j = int(i * max(1, len(vp)) / max(1, n)) if vp else None
            eye, fwd = default_view(room, j)
            y, p = posemath.forward_to_yaw_pitch(fwd)
            f2 = posemath.yaw_pitch_to_forward(y + i * 0.5, p)
            arr, t = svc.render(room_id, posemath.look_at(eye, f2), k, w, h)
            frames.append(arr)
            times.append(t["render_ms"])
    finally:
        svc.close()
    return np.stack(frames), float(np.median(times))


def jpeg_series(frames: np.ndarray, quality: int) -> Tuple[float, float, float]:
    """(mean bytes per frame, mean encode ms, PSNR against the raw render)."""
    from .renderer import encode_jpeg
    from PIL import Image
    sizes, ms, ps = [], [], []
    for f in frames:
        t0 = time.perf_counter()
        b = encode_jpeg(f, quality)
        ms.append((time.perf_counter() - t0) * 1000.0)
        sizes.append(len(b))
        ps.append(_psnr(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")), f))
    return float(np.mean(sizes)), float(np.mean(ms)), float(np.mean(ps))


def h264_series(ff: str, frames: np.ndarray, fps: int, crf: int, gop: int,
                preset: str = "ultrafast") -> Tuple[float, float, float]:
    """(mean bytes per frame, mean encode ms, PSNR) through libx264.

    `-tune zerolatency` is not a detail. Without it x264 buffers frames for
    lookahead and B-frames, which is exactly the latency an interactive viewer
    cannot spend, and it is where most of a file encoder's bitrate advantage
    comes from. Measuring the file-encoder settings would be measuring a codec
    this service could not use.
    """
    n, h, w, _ = frames.shape
    out = "/tmp/roomstore_bench.h264"
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", preset, "-tune", "zerolatency",
           "-crf", str(crf), "-g", str(gop), "-bf", "0", "-pix_fmt", "yuv420p",
           "-f", "h264", out]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
    enc_ms = (time.perf_counter() - t0) * 1000.0 / n
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-400:])
    total = os.path.getsize(out)

    dec = subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-i", out,
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True)
    raw = np.frombuffer(dec.stdout, np.uint8)
    got = raw.size // (w * h * 3)
    dec_frames = raw[:got * w * h * 3].reshape(got, h, w, 3)
    m = min(got, n)
    ps = float(np.mean([_psnr(dec_frames[i], frames[i]) for i in range(m)]))
    os.remove(out)
    return total / n, enc_ms, ps


def run(store_root: str, room_id: str, w: int, h: int, n: int, fps: int,
        budget_mb: int) -> int:
    ff = find_ffmpeg()
    print(f"ffmpeg: {ff or 'NOT FOUND'}")
    frames, render_ms = render_pan(store_root, room_id, w, h, n, budget_mb)
    print(f"{n} rendered frames of a {n * 0.5:.0f} degree pan at {w}x{h}, "
          f"median rasterise {render_ms:.2f} ms")
    print(f"raw rgb24 would be {frames[0].nbytes / 1024:.0f} kB per frame, "
          f"{frames[0].nbytes * 8 * fps / 1e6:.0f} Mbit/s at {fps} fps - "
          f"which is why something has to compress it")

    print(f"\n{'codec':<22} {'kB/frame':>9} {'Mbit/s @' + str(fps):>11} "
          f"{'encode ms':>10} {'PSNR dB':>8}")
    rows = []
    for q in (60, 70, 80, 90):
        b, ms, ps = jpeg_series(frames, q)
        rows.append((f"JPEG q{q}", b, ms, ps))
    if ff:
        for crf in (18, 23, 28):
            for gop in (fps * 2, 1):
                tag = f"H.264 crf{crf} " + ("gop=all-I" if gop == 1
                                            else f"gop={gop}")
                try:
                    b, ms, ps = h264_series(ff, frames, fps, crf, gop)
                    rows.append((tag, b, ms, ps))
                except RuntimeError as exc:
                    print(f"  {tag}: FAILED {exc}")
    for tag, b, ms, ps in rows:
        print(f"{tag:<22} {b/1024:>9.1f} {b*8*fps/1e6:>11.2f} "
              f"{ms:>10.2f} {ps:>8.1f}")

    if not ff:
        print("\nNO FFMPEG, so the H.264 rows are MISSING, not zero. Install "
              "one as shown in this module's docstring and re-run before "
              "quoting anything about video here.")
        return 1
    print("""
Read it at MATCHED PSNR, not matched settings. The all-I rows are the honest
comparison for an interactive viewer that can jump anywhere at any time; the
gop rows are what a stream gets when the camera moves smoothly and the client
never needs to join late.

What the table cannot show, and it decides the choice as much as the bytes do:
  * a JPEG frame is independent, so a pose change appears on the very next
    frame and a dropped frame costs one frame
  * an inter-coded stream needs a keyframe to start, so joining, seeking or
    recovering from a loss stalls until the next one
  * this service already SHEDS load rather than queueing (renderer.MAX_QUEUE),
    which is a per-frame policy. A stream has no equivalent: it must keep
    producing frames whether or not anyone is looking at them.
""")
    return 0


_ = sys, List                     # keep the import list honest for linters
