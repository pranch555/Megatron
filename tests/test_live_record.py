"""live_record: the camera's whole live view, recorded to a video in real time.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_live_record.py

Pranav, 2026-11-19: record everything the camera sees for the whole run,
from the command, and store it. A fake camera (blackfly._Source) is fed
frames with CHOSEN exposure times, so the real-time rule is checked exactly:
a gap is filled by repeating the last frame, a frame landing on a slot
already written is dropped, a long stall restarts the timeline. No camera,
no AMR. The H.264 path needs ffmpeg and is SKIPPED, saying so, where there is
none; the Motion-JPEG fallback runs everywhere.
"""

from __future__ import annotations

import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np                                            # noqa: E402
import cv2                                                    # noqa: E402

import blackfly as BF                                         # noqa: E402
import live_record as LR                                      # noqa: E402

fails = []
n_checks = [0]
logs = []


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


class FakeCam(BF._Source):
    def __init__(self, fps=10.0):
        super().__init__()
        self._ring = collections.deque(maxlen=10000)
        self._run = True
        self.fps = fps
        self.info = {"fps": fps}
        self._id = 0

    def push(self, t, value, w=128, h=96, fmt="BGR8"):
        self._id += 1
        if fmt == "BGR8":
            data = np.full((h, w, 3), value, np.uint8)
        else:
            data = np.full((h, w), value, np.uint8)
        self._push(BF.Frame(data, fmt, t, t, self._id, int(t * 1e9), 8000.0, 40.0))


def read_frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    cap.release()
    return out


def ffprobe_frames(path):
    fp = shutil.which("ffprobe")
    if not fp:
        return None
    r = subprocess.run([fp, "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames,width,height",
                        "-of", "json", path], capture_output=True, text=True)
    try:
        s = json.loads(r.stdout)["streams"][0]
        return int(s["nb_read_frames"]), int(s["width"]), int(s["height"])
    except Exception:  # noqa: BLE001
        return None


def record(frames, out, **kw):
    """Feed (t offset, value) frames, record, close. Returns the recorder."""
    cam = FakeCam(kw.pop("fps", 10.0))
    t0 = time.monotonic() - 30.0
    size = kw.pop("size", (128, 96))
    fmt = kw.pop("fmt", "BGR8")
    for dt, val in frames:
        cam.push(t0 + dt, val, *size, fmt=fmt)
    rec = LR.LiveRecorder(cam, out, log=logs.append, **kw).start()
    time.sleep(0.3)
    rec.close()
    return rec


def main():
    tmp = tempfile.mkdtemp(prefix="live_record_")
    have_ff = bool(shutil.which("ffmpeg"))

    print("1. the video keeps real time: gaps repeated, late frames dropped "
          "(Motion-JPEG, every machine)")
    frames = [(0.0, 10), (0.1, 40), (0.2, 70), (0.6, 130), (0.7, 160), (0.72, 250)]
    rec = record(frames, os.path.join(tmp, "g1"), ffmpeg=None)
    st = rec.stats()
    check("8 video frames for 0.7 s at 10 fps (0 to 7)", st["frames"] == 8, st["frames"])
    check("5 distinct camera frames in it", st["camera_frames"] == 5, st["camera_frames"])
    check("the 0.3 s gap is 3 repeats", st["dups"] == 3, st["dups"])
    check("the frame 20 ms after another is dropped, not squeezed in",
          st["dropped"] == 1, st["dropped"])
    check("no error", not st["error"], st["error"])
    check("written as live.avi when there is no ffmpeg",
          bool(st["path"]) and st["path"].endswith("live.avi")
          and os.path.exists(st["path"]), st["path"])
    imgs = read_frames(st["path"]) if st["path"] else []
    check("the file reads back 8 frames", len(imgs) == 8, len(imgs))
    if len(imgs) == 8:
        means = [float(im.mean()) for im in imgs]
        want = [10, 40, 70, 70, 70, 70, 130, 160]
        err = max(abs(m - w) for m, w in zip(means, want))
        check("each slot holds the right picture (the repeats are the 0.2 s frame)",
              err < 6.0, f"worst {err:.1f} grey levels")
        check("halved: 128 x 96 -> 64 x 48",
              imgs[0].shape[1] == 64 and imgs[0].shape[0] == 48, imgs[0].shape)
    side = [json.loads(ln) for ln in open(os.path.join(tmp, "g1", "live.jsonl"))]
    check("live.jsonl: one line per camera frame, at its place in the video",
          [s["i"] for s in side] == [0, 1, 2, 6, 7], [s["i"] for s in side])
    check("live.jsonl says the 3 repeats came before frame 6",
          [s["dup_before"] for s in side] == [0, 0, 0, 3, 0])
    check("video frame 0 is the first exposure (t0_mono)",
          abs(st["t0_mono"] - side[0]["t"]) < 1e-3)

    print("2. a Bayer mosaic is debayered, and an odd half size made even")
    rec = record([(0.0, 90), (0.1, 90)], os.path.join(tmp, "g2"), ffmpeg=None,
                 size=(256, 192), fmt="BayerRG8")
    st = rec.stats()
    check("Bayer frames recorded in colour at half size",
          st["size"] == [128, 96] and st["frames"] == 2, (st["size"], st["frames"]))
    rec = record([(0.0, 90)], os.path.join(tmp, "g2b"), ffmpeg=None, size=(250, 190))
    check("250 x 190 -> 124 x 94 (even, as H.264 needs)",
          rec.stats()["size"] == [124, 94], rec.stats()["size"])

    print("3. a stall longer than MAX_FILL_S is not filled; the timeline restarts")
    old = LR.MAX_FILL_S
    LR.MAX_FILL_S = 0.5
    try:
        rec = record([(0.0, 10), (0.1, 20), (2.1, 30), (2.2, 40)],
                     os.path.join(tmp, "g3"), ffmpeg=None)
    finally:
        LR.MAX_FILL_S = old
    st = rec.stats()
    check("4 frames, none repeated across the 2 s stall",
          st["frames"] == 4 and st["dups"] == 0, (st["frames"], st["dups"]))
    check("the stall is reported", len(st["gaps"]) == 1
          and abs(st["gaps"][0]["camera_silent_s"] - 1.9) < 0.15, st["gaps"])

    print("4. it never stops the lap")
    blocker = os.path.join(tmp, "a_file")
    open(blocker, "w").close()
    try:
        rec = record([(0.0, 10)], os.path.join(blocker, "run"), ffmpeg=None)
        st = rec.stats()
        check("an out folder that cannot exist: no exception, the error said",
              bool(st["error"]) and st["frames"] == 0, st["error"])
    except Exception as exc:  # noqa: BLE001
        check("an out folder that cannot exist: no exception", False, repr(exc))
    try:
        rec = record([(0.0, 10), (0.1, 20)], os.path.join(tmp, "g4b"),
                     ffmpeg=os.path.join(tmp, "no_such_ffmpeg"))
        st = rec.stats()
        check("an ffmpeg that will not start: no exception, the error said",
              "ffmpeg would not start" in st["error"], st["error"])
    except Exception as exc:  # noqa: BLE001
        check("an ffmpeg that will not start: no exception", False, repr(exc))
    check("the failure is printed for the operator",
          any("LIVE VIDEO NOT RECORDING" in m for m in logs))

    print("5. close() with no frames, and twice")
    cam = FakeCam()
    rec = LR.LiveRecorder(cam, os.path.join(tmp, "g5"), log=logs.append,
                          ffmpeg=None).start()
    a = rec.close()
    b = rec.close()
    check("no frames: no video, no error", a["frames"] == 0 and a["path"] is None
          and not a["error"], a)
    check("a second close() returns the same and does not hang", a == b)

    print("6. H.264 through ffmpeg")
    if not have_ff:
        print("  SKIP  no ffmpeg on this machine: the H.264 path is UNTESTED here "
              "(run this on the Jetson)")
    else:
        frames = [(i * 0.1, (i * 7) % 250) for i in range(40)]
        rec = record(frames, os.path.join(tmp, "g6"))
        st = rec.stats()
        check("written as live.mp4", bool(st["path"]) and st["path"].endswith("live.mp4")
              and not st["error"], (st["path"], st["error"]))
        pr = ffprobe_frames(st["path"]) if st["path"] else None
        check("ffprobe reads 40 frames at 64 x 48", pr == (40, 64, 48), pr)
        raw = open(st["path"], "rb").read() if st["path"] else b""
        check("remuxed: the index (moov) is before the data (mdat), as "
              "QuickTime wants", 0 <= raw.find(b"moov") < raw.find(b"mdat"),
              (raw.find(b"moov"), raw.find(b"mdat")))
        check("remuxed: no fragments left", raw.find(b"moof") < 0)

        # A run that DIES: the encoder killed mid-run, nothing remuxed. Every
        # fragment written before it still plays.
        cam = FakeCam()
        t0 = time.monotonic() - 30.0
        rec = LR.LiveRecorder(cam, os.path.join(tmp, "g6b"), log=logs.append,
                              remux=False).start()
        for i in range(60):
            cam.push(t0 + i * 0.1, (i * 7) % 250)
        deadline = time.monotonic() + 10.0
        while rec.frames < 60 and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(2.0)                  # let x264 emit what it has
        rec._proc.kill()
        rec._proc.wait()
        pr = ffprobe_frames(os.path.join(tmp, "g6b", "live.mp4"))
        check("an encoder killed after 6 s of video: the file still plays, "
              "at least the first 2 s fragment", pr is not None and pr[0] >= 20, pr)
        rec.close()

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed"
          + (f"; FAILED: {fails}" if fails else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
