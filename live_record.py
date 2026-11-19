"""The camera's whole live view, recorded to a video for every weld run.

Pranav, 2026-11-19: "i want a live view of what the camera sees the entire
time its taking the images of the weld so record that and store it because i
do not want to see it on the UI yet ... record the entire live view of the
camera from the beginning when i pass the command."

LiveRecorder follows the camera's frame ring (blackfly._Source) on its own
thread from the moment weld_orbit_run opens the camera until the run ends:
the approach, the lap, and the stop at the end. Every frame is debayered,
halved (2448 x 2048 -> 1224 x 1024) and written to <run folder>/live.mp4,
H.264 through ffmpeg. Beside it, live.jsonl has one line per camera frame:
its place in the video (`i`, so its time is i / fps), its exposure time on
the run's monotonic clock (`t`, the clock track.jsonl uses) and the camera's
frame id, so a page made later can line the video up with the lap.

THE VIDEO PLAYS IN REAL TIME. A frame's place in the video comes from when it
was exposed, not from how many frames have arrived: a gap in the stream is
filled by repeating the last frame (`dups`), and a frame that would land on a
slot already written is dropped (`dropped`). So 30 s into the video is 30 s
after the camera opened. A stall longer than MAX_FILL_S is not filled; the
timeline restarts after it and `gaps` says so.

IT CANNOT STOP A LAP. A missing ffmpeg, a full disk or an encoder that dies is
printed once and ends the recording; the lap carries on. The encoder is its
own process at nice 10 and this thread asks for nice 10 too, so neither
competes with the AMR's control node for a core on equal terms.

A CUT-OFF RUN STILL PLAYS. The video is written as fragmented MP4, a fragment
every 2 s, so a run that dies keeps everything up to its last fragment. A run
that ends normally is then remuxed (copied, no re-encode) into an ordinary
MP4 with its index at the front, which QuickTime and Safari open.

No ffmpeg on the machine: OpenCV's own Motion-JPEG writer, live.avi, several
times larger. Nothing else changes.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional

import numpy as np

SCALE = 2               # 2448 x 2048 -> 1224 x 1024: the weld is still ~200 px
                        # wide at 50 cm, and the encoder's load is a quarter
CRF = 27                # x264's quality. MEASURED on the first real lap's
PRESET = "ultrafast"    # footage (gain 40 dB, a grainy picture), 2026-11-19:
                        #   veryfast crf 23   155% of a core   144 MB/min
                        #   veryfast crf 30   112%              34
                        #   ultrafast crf 27   35%             141
                        # The grain is what costs: a synthetic bench scene had
                        # read 64% at veryfast 23. The Jetson's cores are worth
                        # more than its disk (FAST-LIO already stutters), so
                        # ultrafast, and the files are big.
FRAGMENT_S = 2.0        # a keyframe and an MP4 fragment this often: the most
                        # a run that dies can lose from the end of its video
MAX_FILL_S = 30.0       # a camera stall longer than this is not filled with
                        # repeats; the video's timeline restarts after it
POLL_S = 0.25           # how long one wait for the next frame lasts
STOP_GRACE_S = 2.0      # after close(): how long to wait for frames exposed
                        # before it to arrive
NICE = 10


def _ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


class LiveRecorder:
    """Records `cam`'s frames into `out_dir`. start(), then close() once; both
    never raise. stats() is what goes into the run's meta.json."""

    def __init__(self, cam, out_dir: str, fps: Optional[float] = None,
                 scale: int = SCALE, crf: int = CRF, log=print,
                 ffmpeg: Optional[str] = "auto", remux: bool = True) -> None:
        self.cam = cam
        self.dir = out_dir
        info = getattr(cam, "info", None) or {}
        self.fps = float(fps or getattr(cam, "fps", None) or info.get("fps")
                         or 10.0)
        self.scale = max(1, int(scale))
        self.crf = int(crf)
        self.log = log
        self.ffmpeg = _ffmpeg() if ffmpeg == "auto" else ffmpeg
        self.remux = bool(remux)
        self.path: Optional[str] = None
        self.encoder = ""
        self.size: Optional[List[int]] = None
        self.frames = 0             # video frames written, repeats included
        self.camera_frames = 0      # distinct camera frames in the video
        self.dups = 0
        self.dropped = 0
        self.gaps: List[Dict] = []
        self.error = ""
        self.prep_ms: List[float] = []
        self.write_ms: List[float] = []
        self.wall_t0: Optional[float] = None
        self.t0: Optional[float] = None       # exposure time of video frame 0
        self._proc: Optional[subprocess.Popen] = None
        self._errlog = None
        self._cv_writer = None
        self._side = None
        self._prev = None
        self._stop_t: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._lock = threading.Lock()

    # -- the thread ------------------------------------------------------------
    def start(self) -> "LiveRecorder":
        try:
            os.makedirs(self.dir, exist_ok=True)
            self._thread = threading.Thread(target=self._loop, name="live-record",
                                            daemon=True)
            self._thread.start()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"could not start: {exc}")
        return self

    def _loop(self) -> None:
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), NICE)
        except Exception:  # noqa: BLE001  (not Linux, or not allowed)
            pass
        last_t = -math.inf
        try:
            while not self.error:
                stop_t = self._stop_t
                if stop_t is not None and (last_t >= stop_t or
                                           time.monotonic() > stop_t + STOP_GRACE_S):
                    break
                got = self.cam.frames_after(last_t + 1e-6, 1, timeout_s=POLL_S)
                if not got:
                    if stop_t is not None:
                        break
                    if not getattr(self.cam, "_run", True):
                        time.sleep(0.05)     # camera stopped: frames_after
                    continue                 # returns at once, do not spin
                fr = got[0]
                last_t = fr.t_mono
                self._take(fr)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"stopped: {exc}")

    def _prepare(self, fr):
        import cv2
        import blackfly as BF
        img = BF.to_bgr(fr)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        ow, oh = (w // self.scale) // 2 * 2, (h // self.scale) // 2 * 2
        if (ow, oh) != (w, h):
            img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)       # the pipe takes its raw bytes

    def _take(self, fr) -> None:
        t_a = time.perf_counter()
        img = self._prepare(fr)
        t_b = time.perf_counter()
        if self.t0 is None:
            self.t0 = fr.t_mono
            self.wall_t0 = time.time() - (time.monotonic() - fr.t_mono)
            self._open(img.shape[1], img.shape[0])
            if self.error:
                return
        idx = int(round((fr.t_mono - self.t0) * self.fps))
        if idx < self.frames:
            self.dropped += 1
            return
        gap = idx - self.frames
        if gap > MAX_FILL_S * self.fps:
            self.gaps.append({"at_video_s": round(self.frames / self.fps, 2),
                              "camera_silent_s": round(gap / self.fps, 2)})
            self.t0 = fr.t_mono - self.frames / self.fps    # restart the timeline
            gap = 0
        n_dup = 0
        while gap > 0 and self._prev is not None and not self.error:
            self._write(self._prev)
            gap -= 1
            n_dup += 1
        self.dups += n_dup
        i = self.frames
        self._write(img)
        if self.error:
            return
        self._prev = img
        self.camera_frames += 1
        self.prep_ms.append((t_b - t_a) * 1e3)
        self.write_ms.append((time.perf_counter() - t_b) * 1e3)
        if self._side is not None:
            self._side.write(json.dumps({"i": i, "t": round(fr.t_mono, 4),
                                         "id": int(fr.frame_id),
                                         "dup_before": n_dup}) + "\n")

    # -- the writer ------------------------------------------------------------
    def _open(self, w: int, h: int) -> None:
        self.size = [w, h]
        try:
            self._side = open(os.path.join(self.dir, "live.jsonl"), "w",
                              encoding="utf-8")
        except OSError as exc:
            self._fail(f"cannot write in {self.dir}: {exc}")
            return
        if self.ffmpeg:
            if not (shutil.which(self.ffmpeg) or os.path.isfile(self.ffmpeg)):
                self._fail(f"ffmpeg would not start: {self.ffmpeg} not found")
                return
            self.path = os.path.join(self.dir, "live.mp4")
            gop = max(1, int(round(FRAGMENT_S * self.fps)))
            cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{self.fps:g}", "-i", "-", "-an",
                   "-c:v", "libx264", "-preset", PRESET, "-crf", str(self.crf),
                   "-pix_fmt", "yuv420p", "-g", str(gop),
                   "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                   # each fragment onto the disk as it is finished, not when
                   # ffmpeg's 32 kB write buffer fills: measured, a killed
                   # encoder had left 28 bytes after 6 s of a plain scene
                   "-flush_packets", "1",
                   self.path]
            nice = shutil.which("nice")
            if nice:
                cmd = [nice, "-n", str(NICE)] + cmd
            try:
                self._errlog = open(os.path.join(self.dir, "live_ffmpeg.log"), "wb")
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                              stdout=subprocess.DEVNULL,
                                              stderr=self._errlog)
                self.encoder = f"ffmpeg libx264 crf {self.crf} {PRESET}"
            except Exception as exc:  # noqa: BLE001
                self._fail(f"ffmpeg would not start: {exc}")
                return
        else:
            import cv2
            self.path = os.path.join(self.dir, "live.avi")
            wr = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"MJPG"),
                                 self.fps, (w, h))
            if not wr.isOpened():
                self._fail("no ffmpeg, and OpenCV's MJPG writer would not open")
                return
            self._cv_writer = wr
            self.encoder = "OpenCV MJPG (no ffmpeg on this machine)"
        self.log(f"live video: recording the camera to {self.path} "
                 f"({w} x {h}, {self.fps:g} fps, {self.encoder})")

    def _write(self, img) -> None:
        try:
            if self._proc is not None:
                self._proc.stdin.write(memoryview(img).cast("B"))
            elif self._cv_writer is not None:
                self._cv_writer.write(img)
            else:
                return
            self.frames += 1
        except Exception as exc:  # noqa: BLE001  (BrokenPipe: ffmpeg died)
            self._fail(f"the encoder stopped taking frames ({exc}); see "
                       f"{os.path.join(self.dir, 'live_ffmpeg.log')}")

    def _fail(self, why: str) -> None:
        if not self.error:
            self.error = why
            self.log(f"  ** LIVE VIDEO NOT RECORDING: {why}. The lap carries on.")

    # -- the end ---------------------------------------------------------------
    def close(self) -> Dict:
        """Write out every frame exposed before now, finish the file, and
        return stats(). Safe to call more than once and from atexit."""
        with self._lock:
            if self._closed:
                return self.stats()
            self._closed = True
        self._stop_t = time.monotonic()
        if self._thread is not None:
            self._thread.join(timeout=STOP_GRACE_S + POLL_S + 3.0)
        try:
            if self._proc is not None:
                try:
                    self._proc.stdin.close()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    rc = self._proc.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    rc = -9
                if rc != 0:
                    self._fail(f"ffmpeg exited {rc}; the video may end early")
                elif self.remux and self.frames:
                    self._faststart()
            if self._cv_writer is not None:
                self._cv_writer.release()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"could not finish the file: {exc}")
        finally:
            for f in (self._side, self._errlog):
                try:
                    if f is not None:
                        f.close()
                except Exception:  # noqa: BLE001
                    pass
        st = self.stats()
        if self.path and self.frames:
            self.log(f"live video: {self.path}, {st['seconds']:.0f} s, "
                     f"{self.camera_frames} camera frames"
                     + (f", {self.dups} repeated to keep real time" if self.dups else "")
                     + (f", {st['mb']:.0f} MB" if st.get("mb") is not None else ""))
        return st

    def _faststart(self) -> None:
        tmp = self.path + ".tmp.mp4"
        try:
            r = subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error",
                                "-y", "-i", self.path, "-c", "copy",
                                "-movflags", "+faststart", tmp],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               timeout=120)
            if r.returncode == 0 and os.path.getsize(tmp) > 0:
                os.replace(tmp, self.path)
                self.encoder += ", remuxed to a plain MP4"
                return
            why = r.stderr.decode(errors="replace").strip()[-200:]
        except Exception as exc:  # noqa: BLE001
            why = str(exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        self.log(f"live video: kept as fragmented MP4 (the remux failed: {why})")

    def stats(self) -> Dict:
        def pct(xs, q):
            if not xs:
                return None
            s = sorted(xs)
            return round(s[min(len(s) - 1, int(q * len(s)))], 2)
        mb = None
        if self.path and os.path.exists(self.path):
            mb = round(os.path.getsize(self.path) / 1e6, 2)
        return {"path": self.path, "encoder": self.encoder, "size": self.size,
                "fps": self.fps, "frames": self.frames,
                "camera_frames": self.camera_frames, "dups": self.dups,
                "dropped": self.dropped, "gaps": self.gaps,
                "seconds": round(self.frames / self.fps, 2) if self.fps else 0.0,
                "t0_mono": None if self.t0 is None else round(self.t0, 4),
                "wall_t0": None if self.wall_t0 is None else round(self.wall_t0, 3),
                "mb": mb, "prep_ms_p50": pct(self.prep_ms, 0.5),
                "prep_ms_p95": pct(self.prep_ms, 0.95),
                "write_ms_p50": pct(self.write_ms, 0.5),
                "write_ms_p95": pct(self.write_ms, 0.95),
                "error": self.error,
                "note": ("frame i of the video is i / fps seconds after t0_mono "
                         "on the run's monotonic clock (track.jsonl's t); "
                         "live.jsonl says which camera frame each one is")}
