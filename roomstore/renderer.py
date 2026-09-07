"""SERVER-SIDE rendering: the gaussians stay on the DGX, pixels go to the phone.

This is the half that needs the GPU, and it is the only module in `roomstore`
that imports torch. Run it with the gsplat venv:

    /home/dgx/splat/venv/bin/python -m roomstore serve --root /home/dgx/rooms

THE RASTERISER IS NOT REIMPLEMENTED. `train_colmap.render_view` is imported and
called. A second rasterisation path would drift from the trainer's and every
disagreement would look like a bad reconstruction rather than a bad renderer.

WHY A SINGLE WORKER THREAD OWNS THE GPU

There is one GPU and CUDA work on it is serialised anyway, so running the
rasteriser from several HTTP handler threads buys no throughput and costs three
things: interleaved allocator pressure, a CUDA context per thread on some
paths, and unbounded peak memory when two 1280x800 renders land together. One
worker with a queue makes the peak deterministic and the queue depth an honest
measure of how far behind the service is. HTTP threads submit and wait; the
JPEG encode happens back on the HTTP thread, where Pillow releases the GIL, so
encoding one frame does not block the GPU from starting the next.

RESIDENCY AND THE MEMORY BUDGET

Reloading 528 551 gaussians per frame is measured at about 0.9 s of disk plus
transfer, against a 40 ms render, so residency is the whole ballgame. A room
costs 59 floats per gaussian on the GPU (3 means + 4 quats + 3 scales + 1
opacity + 3 sh0 + 45 shN at degree 3), which is 236 bytes:

    room1  241 974 gaussians    57.1 MB
    room2  528 551 gaussians   124.7 MB

so the parameters are small and the eviction budget is really about leaving
room for the RASTERISER'S transient workspace and for whatever else is sharing
this box. `DEFAULT_BUDGET_MB` is set from that measurement below.
"""
from __future__ import annotations

import io
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from .splatdeps import import_render_view
from .store import Room, RoomStore, StoreError

# Resident-parameter budget in megabytes.
#
# DERIVATION, all three numbers measured on this box rather than assumed.
#   the pool          130.7 GB unified, of which another tenant (an sglang
#                     server) holds about 35 GB, leaving 40.8 GB free
#   a room            57.1 MB (room1, 241 974 gaussians) to 124.7 MB (room2,
#                     528 551), at 236 bytes per gaussian
#   transient         with both rooms resident (181.8 MB) the peak CUDA
#                     allocation after 172 renders at up to 1280x800 was
#                     349.7 MB, so one frame's workspace is about 168 MB
# 6 GB therefore holds roughly fifty room2-sized rooms and leaves more than
# 30 GB of headroom for the other tenant, which matters because this pool is
# SHARED - an eviction policy that fills the GPU is antisocial on a machine
# that is not ours alone. The budget is nowhere near binding today: it exists
# so that a library of a hundred rooms degrades by swapping rather than by
# running the box out of memory.
DEFAULT_BUDGET_MB = 6144

# Queue depth before the service sheds load with 503. Three is deliberate and
# small: a dragging client sends faster than the GPU renders, and a deep queue
# turns that into seconds of latency showing frames from where the camera used
# to be. Shedding is better than lying about the present.
MAX_QUEUE = 3

# How many frame times to keep for the status endpoint. 240 at an interactive
# rate is roughly the last ten seconds, which is what an operator watching the
# service wants to see.
STATS_WINDOW = 240

# Clamp on requested output size. 1920x1200 is above any phone and above the
# 1280x800 the rooms were captured at, so asking for more renders detail the
# fit does not contain while costing quadratically.
MAX_W, MAX_H = 1920, 1200


@dataclass
class Resident:
    room_id: str
    params: Dict[str, Any]
    sh_degree: int
    n_gaussians: int
    bytes_gpu: int
    loaded_at: float
    load_seconds: float
    renders: int = 0


@dataclass
class _Job:
    room_id: str
    viewmat: np.ndarray
    k: np.ndarray
    width: int
    height: int
    sh_degree: int
    session: str = ""
    done: threading.Event = field(default_factory=threading.Event)
    result: Optional[np.ndarray] = None
    error: Optional[BaseException] = None
    cancelled: bool = False
    queued_at: float = field(default_factory=time.perf_counter)
    render_ms: float = 0.0
    wait_ms: float = 0.0


class RenderService:
    """LRU-resident rooms behind a single CUDA worker thread."""

    def __init__(self, store: RoomStore, budget_mb: int = DEFAULT_BUDGET_MB,
                 device: str = "cuda"):
        self.store = store
        self.budget = int(budget_mb) * 1024 * 1024
        self.device = device
        self._resident: "OrderedDict[str, Resident]" = OrderedDict()
        self._lock = threading.Lock()
        self._q: "Deque[_Job]" = deque()
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._frames: Deque[Tuple[float, float, int, int]] = deque(
            maxlen=STATS_WINDOW)
        self._evictions = 0
        self._loads = 0
        self._shed = 0
        self._peak_transient = 0
        self._worker = threading.Thread(target=self._run, name="render",
                                        daemon=True)
        self._worker.start()

    # ------------------------------------------------------------ lifecycle

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._worker.join(timeout=5.0)

    # -------------------------------------------------------------- loading

    def _load(self, room: Room) -> Resident:
        """Read a room's parameters onto the GPU.

        Runs ON THE WORKER THREAD so every CUDA allocation is made by the one
        thread that owns the context.
        """
        import torch
        t0 = time.perf_counter()
        path = room.model_path
        if path.endswith(".pt"):
            # weights_only=True on purpose. These checkpoints are plain tensor
            # dicts, and torch.load without it is an arbitrary-code unpickle of
            # a file the service is told about over HTTP. CLAUDE.md section 2
            # records that rsl_rl checkpoints need weights_only=False; these
            # are not those, and the difference is worth the two lines.
            raw = torch.load(path, map_location="cpu", weights_only=True)
            params = {k: v.to(self.device) for k, v in raw.items()}
        else:
            from . import plyio
            arrs = plyio.load_gaussians(path)
            params = {k: torch.from_numpy(np.ascontiguousarray(v)).to(
                self.device) for k, v in arrs.items()}
        need = {"means", "quats", "scales", "opacities", "sh0", "shN"}
        missing = need - set(params)
        if missing:
            raise StoreError(f"{path}: missing parameters {sorted(missing)}")
        k = int(params["shN"].shape[1])
        from . import plyio as _p
        sh = _p.sh_degree_of(k)
        nbytes = int(sum(v.element_size() * v.nelement()
                         for v in params.values()))
        return Resident(room.id, params, sh, int(params["means"].shape[0]),
                        nbytes, time.time(), time.perf_counter() - t0)

    def _evict_for(self, need: int) -> None:
        """Drop least-recently-used rooms until `need` more bytes will fit."""
        import torch
        with self._lock:
            cur = sum(r.bytes_gpu for r in self._resident.values())
            while self._resident and cur + need > self.budget:
                rid, res = self._resident.popitem(last=False)   # LRU end
                cur -= res.bytes_gpu
                self._evictions += 1
                del res
        torch.cuda.empty_cache()

    def _get_resident(self, room_id: str) -> Resident:
        with self._lock:
            if room_id in self._resident:
                self._resident.move_to_end(room_id)
                return self._resident[room_id]
        room = self.store.get(room_id)
        # Estimate before loading so eviction happens BEFORE the allocation
        # rather than after it, which is the difference between a smooth swap
        # and an out-of-memory on the way in.
        est = int(room.data.get("model", {}).get("bytes_gpu", 0)) or (
            int(room.data.get("model", {}).get("n_gaussians", 0)) * 236)
        self._evict_for(est)
        res = self._load(room)
        with self._lock:
            self._resident[room_id] = res
            self._loads += 1
            self._resident.move_to_end(room_id)
        return res

    def preload(self, room_id: str) -> Resident:
        """Make a room resident without rendering. Used by `serve --preload`
        so the first visitor does not pay the cold load."""
        job = _Job(room_id, np.eye(4), np.eye(3), 0, 0, 0)
        self._submit(job, allow_full=True)
        job.done.wait()
        if job.error:
            raise job.error
        with self._lock:
            return self._resident[room_id]

    # --------------------------------------------------------------- worker

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cv:
                while not self._q and not self._stop.is_set():
                    self._cv.wait(timeout=0.5)
                if self._stop.is_set():
                    return
                job = self._q.popleft()
            if job.cancelled:
                job.error = RuntimeError("superseded by a newer request")
                job.done.set()
                continue
            job.wait_ms = (time.perf_counter() - job.queued_at) * 1000.0
            try:
                res = self._get_resident(job.room_id)
                if job.width and job.height:
                    job.result, job.render_ms = self._render(job, res)
                    res.renders += 1
                    self._frames.append((time.time(), job.render_ms,
                                         job.width, job.height))
            except BaseException as exc:            # noqa: BLE001
                job.error = exc
            finally:
                job.done.set()

    def _render(self, job: _Job, res: Resident) -> Tuple[np.ndarray, float]:
        import torch
        render_view = import_render_view()
        dev = self.device
        vm = torch.as_tensor(job.viewmat, dtype=torch.float32,
                             device=dev)[None]
        k = torch.as_tensor(job.k, dtype=torch.float32, device=dev)[None]
        # Black background, matching the trainer's default (`--bg black`). A
        # different background is not a display preference: the fit learned to
        # composite against black, so anything else shows through wherever
        # opacity is low and the room looks fogged.
        bg = torch.zeros(1, 3, device=dev)
        sh = min(job.sh_degree, res.sh_degree)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            img, _alpha, _info = render_view(res.params, vm, k, job.width,
                                             job.height, sh, bg)
            arr = (img[0].clamp(0, 1) * 255).to(torch.uint8)
            out = arr.cpu().numpy()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        peak = int(torch.cuda.max_memory_allocated())
        self._peak_transient = max(self._peak_transient, peak)
        return out, ms

    # ------------------------------------------------------------- submit

    def _submit(self, job: _Job, allow_full: bool = False) -> None:
        with self._cv:
            if job.session:
                # Latest wins per client. A phone dragging its finger produces
                # requests faster than the GPU renders them, and rendering a
                # pose the user has already left is wasted GPU AND a laggy
                # picture. Anything still QUEUED for this session is dropped;
                # anything already running is left alone, because cancelling a
                # CUDA launch mid-flight is not free and it is nearly done.
                for old in self._q:
                    if old.session == job.session:
                        old.cancelled = True
            if not allow_full and len(self._q) >= MAX_QUEUE:
                self._shed += 1
                raise RuntimeError(
                    f"render queue is full ({len(self._q)} waiting). The GPU "
                    f"is behind; slow down or ask for a smaller frame.")
            self._q.append(job)
            self._cv.notify()

    def render(self, room_id: str, viewmat: np.ndarray, k: np.ndarray,
               width: int, height: int, sh_degree: int = 3,
               session: str = "", timeout: float = 30.0
               ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Block until one frame is rendered. Returns (HxWx3 uint8, timings)."""
        if not (0 < width <= MAX_W and 0 < height <= MAX_H):
            raise ValueError(f"size {width}x{height} outside 1x1..{MAX_W}x{MAX_H}")
        job = _Job(room_id, np.asarray(viewmat), np.asarray(k), int(width),
                   int(height), int(sh_degree), session)
        self._submit(job)
        if not job.done.wait(timeout):
            job.cancelled = True
            raise TimeoutError(f"render did not finish in {timeout} s")
        if job.error:
            raise job.error
        assert job.result is not None
        return job.result, {"render_ms": job.render_ms,
                            "queue_wait_ms": job.wait_ms}

    # -------------------------------------------------------------- status

    def status(self) -> Dict[str, Any]:
        import torch
        with self._lock:
            resident = [{
                "id": r.room_id,
                "n_gaussians": r.n_gaussians,
                "sh_degree": r.sh_degree,
                "mb": round(r.bytes_gpu / 1e6, 1),
                "load_seconds": round(r.load_seconds, 3),
                "renders": r.renders,
                "idle_seconds": round(time.time() - r.loaded_at, 1),
            } for r in reversed(self._resident.values())]
            used = sum(r.bytes_gpu for r in self._resident.values())
        times = [f[1] for f in self._frames]
        free, total = torch.cuda.mem_get_info()
        return {
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "resident": resident,
            "resident_mb": round(used / 1e6, 1),
            "budget_mb": round(self.budget / 1e6, 1),
            "evictions": self._evictions,
            "loads": self._loads,
            "shed_requests": self._shed,
            "queue_depth": len(self._q),
            "frames_measured": len(times),
            "render_ms_median": round(float(np.median(times)), 2) if times else None,
            "render_ms_p95": round(float(np.percentile(times, 95)), 2) if times else None,
            "gpu_free_mb": round(free / 1e6, 1),
            "gpu_total_mb": round(total / 1e6, 1),
            "gpu_peak_allocated_mb": round(self._peak_transient / 1e6, 1),
        }


def encode_jpeg(arr: np.ndarray, quality: int = 80) -> bytes:
    """RGB uint8 to JPEG bytes.

    Called from the HTTP thread rather than the render worker on purpose:
    Pillow's encoder releases the GIL, so encoding one frame overlaps the next
    frame's rasterisation instead of standing in front of it.
    """
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(
        buf, format="JPEG", quality=int(quality), optimize=False,
        # 4:2:0 chroma subsampling. The eye resolves luma far better than
        # chroma, and a rendered room is mostly smooth surfaces, so this is
        # roughly 20 percent fewer bytes for no visible cost. `optimize` is
        # off because its extra Huffman pass costs milliseconds per frame on
        # the serving path and saves a few percent.
        subsampling=2)
    return buf.getvalue()


def image_stats(arr: np.ndarray) -> Dict[str, float]:
    """Enough to tell a real render from a blank one WITHOUT looking.

    A frame that is black, white or a flat fill is the classic silent failure
    of a pose pipeline: the camera is inside a wall, or behind everything, or
    the viewmat was inverted. `std` near zero says uniform; `nonzero` near zero
    says black. Both are checked by `python -m roomstore selftest`.
    """
    a = arr.reshape(-1, arr.shape[-1]).astype(np.float32)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "nonzero_frac": float((a.max(axis=1) > 8).mean()),
        "unique_colours": int(len(np.unique(
            arr.reshape(-1, arr.shape[-1])[::max(1, len(a) // 20000)],
            axis=0))),
    }


def default_view(room: Room, index: Optional[int] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """(eye, forward) to open a room at.

    The MIDDLE of the capture path, not the start and not a bounding-box orbit.
    A gaussian fit is photorealistic near its training cameras and haze outside
    them (splat_viewpath.py), and the middle of a push is the point with the
    most capture on both sides of it. With no path at all, fall back to an
    orbit and let the caller say it is a guess.
    """
    from . import posemath
    vp = room.data.get("viewpath") or []
    if vp:
        i = len(vp) // 2 if index is None else max(0, min(len(vp) - 1, index))
        v = vp[i]
        return np.array(v[:3]), np.array(v[3:6])
    b = room.data.get("bounds") or {}
    lo = np.array(b.get("min", [-1, -1, 0]), dtype=float)
    hi = np.array(b.get("max", [1, 1, 2]), dtype=float)
    centre = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo)) * 0.75 + 0.5
    return posemath.orbit(centre, radius, 45.0, 20.0)


def list_room_ids(store: RoomStore) -> List[str]:
    return [r.id for r in store.list()]


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.lower() in ("1", "true", "yes", "on")
