"""twin_qr.py - read QR codes off camera frames and tell the twin server.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_twin.py

Three pieces, each usable alone:

    QrDecoder     a BGR image in, the codes in it out
    Debouncer     a code is reported ONCE when it comes into view, and again
                  only after it has been out of view for `gone_s`
    TwinPoster    a background thread that POSTs scans and heartbeats, so a
                  slow or absent server can never stall whoever called it
    QrFrameTap    the three together, fed one frame at a time. This is what
                  `camera_client.CameraColourWorker` and `twin_scan.py` hold.

-- WHICH DETECTOR, MEASURED -------------------------------------------------

`cv2.QRCodeDetectorAruco`, not `cv2.QRCodeDetector`. Measured on this Orin,
2026-09-29, OpenCV 5.0.0, one 25-module code pasted into a noisy 1280x800
frame (the D455 colour size `LocalCamera` asks for), 10-run means:

                          code 60 px      code 110 px     empty frame
    QRCodeDetector        85.7 ms MISSED  152.8 ms        64.7 ms
    QRCodeDetectorAruco  124.5 ms read    122.6 ms        11.6 ms

The Aruco detector reads the smallest code (about 2.4 px per module, near the
2 px floor REALSENSE_PLAN 10.3 uses) that the classic one misses, and costs a
FIFTH as much on the frames that hold no code at all, which is nearly all of
them. At the default 3 Hz that is about 3.5% of one core while nothing is in
view and about 37% while a code is.

-- WHY IT CAN NEVER HURT THE CAMERA OR THE TANK -----------------------------

`QrFrameTap.offer` runs ON THE CAMERA THREAD, so it does the least possible
there: check the clock, and at most `hz` times a second copy one colour
image into a single slot. It never decodes, never touches the network, and
never raises. The decode runs on the tap's own thread and the POST on the
poster's, and each of those catches everything. The worst a bug in this file
can do is stop the twin from filling.

The copy is not optional: `pyrealsense2` hands back a VIEW onto its own frame
pool, and holding a view past the frame's lifetime is how a pool starves.
1280x800x3 is 3 MB, about a millisecond, three times a second.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

DEFAULT_HZ = 3.0
GONE_S = 2.0                 # out of view this long before it can count again
HEARTBEAT_S = 2.0            # twin_server.AMR_OFFLINE_S is three of these
POST_TIMEOUT_S = 2.0
QUEUE_MAX = 256              # scans held while the server is unreachable
RETRY_MAX_S = 5.0            # backoff ceiling while it is


class QrDecoder:
    """A BGR (or grey) image in, every QR payload in it out, deduplicated.

    Raises ImportError at CONSTRUCTION when OpenCV is missing, never per
    frame, the rule `build_camera_worker` already follows.
    """

    def __init__(self):
        import cv2                              # noqa: F401  (named at startup)
        self._cv2 = cv2
        if hasattr(cv2, "QRCodeDetectorAruco"):
            self.det = cv2.QRCodeDetectorAruco()
            self.kind = "aruco"
        else:                                   # pragma: no cover
            self.det = cv2.QRCodeDetector()
            self.kind = "classic"

    def decode(self, img) -> List[str]:
        cv2 = self._cv2
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            ok, texts, _pts, _ = self.det.detectAndDecodeMulti(g)
        except cv2.error:
            return []
        if not ok:
            return []
        out: List[str] = []
        for t in texts:
            t = (t or "").strip()
            # A detected-but-undecodable code comes back as "". It is not a
            # read and must not reach the server as one.
            if t and t not in out:
                out.append(t)
        return out


class Debouncer:
    """One report per code per appearance.

    A code held in front of the camera is decoded on every frame; without this
    the server would see a dozen scans a second of the same box. And a real
    decode FLICKERS (read, missed, read), so "new" means "not seen for
    `gone_s`", not "not seen last frame".
    """

    def __init__(self, gone_s: float = GONE_S):
        self.gone_s = float(gone_s)
        self.last_seen: Dict[str, float] = {}

    def feed(self, codes: List[str], now: float) -> List[str]:
        new = [c for c in codes
               if now - self.last_seen.get(c, float("-inf")) > self.gone_s]
        for c in codes:
            self.last_seen[c] = now
        if len(self.last_seen) > 512:
            cut = now - 10.0 * self.gone_s
            self.last_seen = {c: t for c, t in self.last_seen.items() if t >= cut}
        return new


class TwinPoster:
    """POSTs to twin_server on its own thread. `send_scan` never blocks.

    Scans are held in order while the server is down and delivered when it
    comes back (up to QUEUE_MAX; past that the OLDEST is dropped and counted).
    A scan is a fact about the shelf and losing one silently is exactly the
    kind of quiet failure this project keeps paying for.
    """

    def __init__(self, url: str, source: str = "amr", token: str = "",
                 info: Optional[Callable[[], Dict[str, Any]]] = None,
                 heartbeat_s: float = HEARTBEAT_S,
                 log: Optional[Callable[[str], None]] = None):
        self.url = url.rstrip("/")
        self.source = source
        self.token = token
        self.info = info or (lambda: {})
        self.heartbeat_s = float(heartbeat_s)
        self.log = log or (lambda s: None)
        self.q: "queue.Queue[str]" = queue.Queue(maxsize=QUEUE_MAX)
        self.sent = 0
        self.failed = 0
        self.dropped = 0
        self.rejected = 0
        self.last_result: Dict[str, Any] = {}
        self.server_ok: Optional[bool] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "TwinPoster":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="twin-poster")
            self._thread.start()
        return self

    def close(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def send_scan(self, code: str) -> None:
        try:
            self.q.put_nowait(code)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(code)
            except queue.Full:
                self.dropped += 1

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        if self.token:
            req.add_header("X-Twin-Token", self.token)
        with urllib.request.urlopen(req, timeout=POST_TIMEOUT_S) as r:
            return json.loads(r.read().decode("utf-8") or "{}")

    def _mark(self, ok: bool, err: str = "") -> None:
        # Say it ONCE per transition. A log line per failed POST at 3 Hz is a
        # log nobody reads (the rule camera_client's clock-skew warning keeps).
        if ok and self.server_ok is not True:
            self.log(f"TWIN      : connected to {self.url}")
        elif not ok and self.server_ok is not False:
            self.log(f"TWIN      : cannot reach {self.url} ({err}). Scans are "
                     "held and will be sent when it comes back.")
        self.server_ok = ok

    def _run(self) -> None:
        next_hb = 0.0
        backoff = 0.5
        pending: Optional[str] = None
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_hb:
                next_hb = now + self.heartbeat_s
                try:
                    body = dict(self.info() or {})
                    body.setdefault("source", self.source)
                    self._post("/api/heartbeat", body)
                    self._mark(True)
                except Exception as e:          # noqa: BLE001
                    self._mark(False, f"{type(e).__name__}: {e}")
            if pending is None:
                try:
                    pending = self.q.get(timeout=max(0.05, next_hb - time.monotonic()))
                except queue.Empty:
                    continue
            try:
                res = self._post("/api/scan", {"code": pending, "source": self.source})
                self.last_result = res
                self.sent += 1
                if res.get("result") == "unknown":
                    self.rejected += 1
                self._mark(True)
                pending = None
                backoff = 0.5
            except Exception as e:              # noqa: BLE001
                self.failed += 1
                self._mark(False, f"{type(e).__name__}: {e}")
                self._stop.wait(backoff)
                backoff = min(RETRY_MAX_S, backoff * 2.0)


class QrFrameTap:
    """Feed it frames; it decodes a few a second and posts what it reads.

    `offer()` is the ONLY method the camera thread calls, and it cannot raise
    and cannot block. Everything expensive happens on this object's thread.
    """

    def __init__(self, poster: Optional[TwinPoster], hz: float = DEFAULT_HZ,
                 camera: str = "d455",
                 decoder: Optional[QrDecoder] = None,
                 debouncer: Optional[Debouncer] = None,
                 on_codes: Optional[Callable[[List[str]], None]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 log: Optional[Callable[[str], None]] = None):
        self.poster = poster
        self.period = 1.0 / hz if hz > 0 else 0.0
        self.hz = float(hz)
        self.camera = camera
        self.decoder = decoder or QrDecoder()
        self.debouncer = debouncer or Debouncer()
        self.on_codes = on_codes
        self.clock = clock
        self.log = log or (lambda s: None)
        self.offered = 0
        self.copies = 0         # frames copied off the camera thread
        self.taken = 0
        self.decoded = 0        # frames that held at least one readable code
        self.reads = 0          # codes reported, after debouncing
        self.errors = 0
        self.last_code = ""
        self.decode_ms = 0.0
        self._t_take = float("-inf")
        self._slot = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = clock()
        self._warned = False

    def start(self) -> "QrFrameTap":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="twin-qr")
            self._thread.start()
        if self.poster is not None:
            self.poster.info = self.info
            self.poster.start()
        return self

    def close(self, timeout: float = 1.0) -> None:
        self._stop.set()
        self._ready.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        if self.poster is not None:
            self.poster.close(timeout)

    def offer(self, frame) -> None:
        """Called per frame on the CAMERA thread. Cheap, and never raises."""
        try:
            self.offered += 1
            now = self.clock()
            if now - self._t_take < self.period:
                return
            img = getattr(frame, "colour_bgr", frame)
            if img is None:
                return
            copy = img.copy()
            self.copies += 1
            self._t_take = now
            with self._lock:
                self._slot = copy
            self._ready.set()
        except Exception as e:                  # noqa: BLE001
            self.errors += 1
            if not self._warned:
                self._warned = True
                self.log(f"TWIN      : frame tap error {type(e).__name__}: {e}")

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._ready.wait(0.5):
                continue
            self._ready.clear()
            with self._lock:
                img, self._slot = self._slot, None
            if img is None:
                continue
            try:
                t = time.perf_counter()
                codes = self.decoder.decode(img)
                dt = (time.perf_counter() - t) * 1e3
                self.decode_ms = dt if self.taken == 0 else 0.8 * self.decode_ms + 0.2 * dt
                self.taken += 1
                if codes:
                    self.decoded += 1
                new = self.debouncer.feed(codes, self.clock())
                for c in new:
                    self.reads += 1
                    self.last_code = c
                    self.log(f"TWIN      : read {c}")
                    if self.poster is not None:
                        self.poster.send_scan(c)
                if new and self.on_codes is not None:
                    self.on_codes(new)
            except Exception as e:              # noqa: BLE001
                self.errors += 1
                if not self._warned:
                    self._warned = True
                    self.log(f"TWIN      : decode error {type(e).__name__}: {e}")

    def info(self) -> Dict[str, Any]:
        """The heartbeat body: enough for the page to say WHY nothing is
        filling, which is the difference between "no camera frames", "frames
        but no codes in view" and "codes read and sent"."""
        up = max(1e-6, self.clock() - self._t0)
        return {"source": self.poster.source if self.poster else "amr",
                "camera": self.camera, "scan_hz": self.hz,
                "fps": round(self.offered / up, 1), "frames": self.taken,
                "decodes": self.reads, "last_code": self.last_code,
                "decode_ms": round(self.decode_ms, 1)}
