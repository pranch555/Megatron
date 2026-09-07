"""Run the detector offline over a recorded camera session.

This is how the thresholds were measured and how both directions of the
false-alarm test are run, and it drives THE SAME `DriftWatch` the robot would
run rather than a second implementation of it. HANDOFF_COLOUR.md section 7:
a self-consistent test is blind to a rigid offset in the thing it is
consistent about, so the measurement has to exercise the shipped code.

TWO POSE SOURCES, AND THE DIFFERENCE MATTERS.

  the drive log     `logs/drive_v3_<stamp>.jsonl`, 50 Hz, which is the same
                    stream `PoseBuffer` is fed live. Use this. The pose lead
                    reads the ring 160 ms forward and only a 50 Hz stream can
                    answer that honestly.
  frames.jsonl      the pose the node already resolved at each shutter, about
                    1.4 Hz in the 2026-09-05 session. Interpolating that over
                    0.73 s while the tank pivots at 50 deg/s is not the same
                    measurement, so `pose_lead_s` is forced to 0 and the run
                    says so.

THE TWO CLOCKS ARE NOT THE SAME CLOCK. The drive log stamps `t` from node
start; `frames.jsonl` stamps `t_node_s` from the raw monotonic clock. CLAUDE.md
15.4 and 20.23 are the same bug twice, so the constant between them is
RECOVERED BY FIT rather than assumed, and the fit has a known right answer:
each frame row already carries the pose the node itself interpolated at that
shutter, so the residual after alignment must be near zero. On the 2026-09-05
session it comes out at 0.725 mm, which is the fit saying it found the same
poses rather than a plausible shift.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .detector import DriftWatch, Verdict
from .thresholds import Thresholds


@dataclass
class PoseStream:
    """A time-ordered pose stream with the same interpolation contract as
    `camera_client.PoseBuffer.at`: yaw through sin/cos so a wrap cannot smear
    a frame across the room, and None rather than an extrapolation."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    max_gap_s: float = 0.060
    label: str = ""

    def __post_init__(self):
        self._s = np.sin(self.yaw)
        self._c = np.cos(self.yaw)

    def at(self, t: float) -> Optional[Tuple[float, float, float]]:
        if len(self.t) < 2 or t < self.t[0] or t > self.t[-1]:
            return None
        j = int(np.searchsorted(self.t, t))
        j = max(1, min(j, len(self.t) - 1))
        if (self.t[j] - self.t[j - 1]) > self.max_gap_s:
            return None
        return (float(np.interp(t, self.t, self.x)),
                float(np.interp(t, self.t, self.y)),
                math.atan2(float(np.interp(t, self.t, self._s)),
                           float(np.interp(t, self.t, self._c))))

    def shifted(self, dt: float) -> "PoseStream":
        return PoseStream(self.t + dt, self.x, self.y, self.yaw,
                          self.max_gap_s, self.label)


def load_drive_log_poses(path: str) -> PoseStream:
    """The 50 Hz pose stream out of a drive log."""
    ts, xs, ys, ws = [], [], [], []
    with open(path) as f:
        for line in f:
            if '"type":"step"' not in line:
                continue
            d = json.loads(line)
            ts.append(d["t"]); xs.append(d["x"])
            ys.append(d["y"]); ws.append(d["yaw"])
    return PoseStream(np.asarray(ts, float), np.asarray(xs, float),
                      np.asarray(ys, float), np.asarray(ws, float),
                      label=os.path.basename(path))


def load_session(root: str) -> Tuple[List[Dict], Dict]:
    rows = [json.loads(l) for l in open(os.path.join(root, "frames.jsonl"))]
    meta = json.load(open(os.path.join(root, "meta.json")))
    return rows, meta


def frames_pose_stream(rows: Sequence[Dict]) -> PoseStream:
    """The per-frame poses, for a session with no matching drive log.

    `max_gap_s` is deliberately wide here because the frames themselves are
    the samples. That is a WEAKER stream and the caller is told so.
    """
    ok = [r for r in rows if r.get("pose_xy_yaw")]
    return PoseStream(
        np.asarray([r["t_node_s"] for r in ok], float),
        np.asarray([r["pose_xy_yaw"][0] for r in ok], float),
        np.asarray([r["pose_xy_yaw"][1] for r in ok], float),
        np.asarray([r["pose_xy_yaw"][2] for r in ok], float),
        max_gap_s=6.0, label="frames.jsonl")


def align_clocks(rows: Sequence[Dict], stream: PoseStream
                 ) -> Tuple[float, float]:
    """(offset, median residual m) so that `stream.at(t_node_s - offset)`
    reproduces the pose the node recorded for that frame.

    The residual is the check that the fit found the right constant rather
    than a plausible one. Near zero is the pass; anything else means the log
    and the session are not the same run.
    """
    tn = np.asarray([r["t_node_s"] for r in rows], float)
    px = np.asarray([r["pose_xy_yaw"][0] for r in rows], float)
    py = np.asarray([r["pose_xy_yaw"][1] for r in rows], float)

    def resid(off: float, idx) -> float:
        # Vectorised on purpose: the coarse pass evaluates several hundred
        # offsets and a python loop over every frame makes this the slowest
        # thing in the replay by a wide margin.
        q = tn[idx] - off
        if q[0] < stream.t[0] or q[-1] > stream.t[-1]:
            return float("inf")
        ex = np.interp(q, stream.t, stream.x) - px[idx]
        ey = np.interp(q, stream.t, stream.y) - py[idx]
        return float(np.median(np.hypot(ex, ey)))

    # The coarse pass uses a subset. It only has to land within half a second
    # of the answer; the refinement below uses every frame.
    coarse = np.arange(0, len(rows), max(1, len(rows) // 40))
    every = np.arange(len(rows))
    lo, hi = tn[0] - stream.t[-1], tn[0] - stream.t[0]
    best, bo = float("inf"), lo
    for off in np.arange(lo, hi, 0.25):
        r = resid(float(off), coarse)
        if r < best:
            best, bo = r, float(off)
    best = resid(bo, every)
    for step in (0.05, 0.01, 0.002, 0.0005):
        for off in np.arange(bo - 12 * step, bo + 12.01 * step, step):
            r = resid(float(off), every)
            if r < best:
                best, bo = r, float(off)
    return bo, best


def load_frame(root: str, row: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """(gray uint8, depth metres float32) for one recorded frame."""
    import cv2
    import zstandard
    gray = cv2.imread(os.path.join(root, row["colour"]), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise IOError("cannot read " + row["colour"])
    blob = open(os.path.join(root, row["depth"]), "rb").read()
    raw = zstandard.ZstdDecompressor().decompress(blob)
    intr = row["intrinsics"]
    z16 = np.frombuffer(raw, dtype="<u2").reshape(intr["height"], intr["width"])
    return gray, z16.astype(np.float32) * float(row["depth_scale"])


def mount_from_meta(meta: Dict):
    from colour_fusion import CameraMount
    d = meta.get("mount") or {}
    return CameraMount(**{k: v for k, v in d.items()
                          if k in CameraMount.__dataclass_fields__})


def run(root: str, *, drive_log: Optional[str] = None,
        thresholds: Optional[Thresholds] = None,
        pose_filter: Optional[Callable[[float, Tuple[float, float, float]],
                                       Tuple[float, float, float]]] = None,
        limit: int = 0, method: str = "orb",
        progress: Optional[Callable[[str], None]] = None
        ) -> Dict[str, Any]:
    """Replay one session. Returns the windows, the verdicts and the counters.

    `pose_filter(t, (x, y, yaw)) -> (x, y, yaw)` is how a drift is INJECTED:
    it perturbs what the detector is told the LiDAR said, leaving the real
    camera frames alone, so the failure case is real images against a
    corrupted pose stream rather than a simulation of both.
    """
    from colour_fusion import camera_to_odom
    from .vo import VisualOdometry

    rows, meta = load_session(root)
    if limit:
        rows = rows[:limit]
    mount = mount_from_meta(meta)
    say = progress or (lambda s: None)

    if drive_log:
        stream = load_drive_log_poses(drive_log)
        off, res = align_clocks(rows, stream)
        stream = stream.shifted(off)
        say(f"pose stream {stream.label}: {len(stream.t)} samples, clock "
            f"offset {off:+.4f} s, alignment residual {res*1e3:.3f} mm")
        lead_ok = True
    else:
        stream = frames_pose_stream(rows)
        say("pose stream frames.jsonl (about 1.4 Hz). The pose lead is "
            "FORCED TO 0: leading a 1.4 Hz stream by 160 ms would be "
            "interpolation, not measurement.")
        lead_ok = False

    th = thresholds or Thresholds()
    if not lead_ok:
        th = th.replace(pose_lead_s=0.0)
    # The DETECTOR's pose gate, not the colour path's. `PoseBuffer.at` defaults
    # to 60 ms because a wrongly placed COLOUR is permanent; here the cost of
    # interpolating across a longer gap is a couple of millimetres, and the
    # cost of refusing is a third of the pairs. See `Thresholds.pose_max_gap_s`.
    stream.max_gap_s = th.pose_max_gap_s

    def pose_at(t: float):
        p = stream.at(t)
        if p is None or pose_filter is None:
            return p
        return pose_filter(t, p)

    dw = DriftWatch(lambda p: camera_to_odom(p, mount), thresholds=th,
                    vo=VisualOdometry(method=method))
    windows: List[Dict[str, Any]] = []
    verdicts: List[Verdict] = []
    ms: List[float] = []
    for i, r in enumerate(rows):
        gray, depth = load_frame(root, r)
        import time
        t0 = time.perf_counter()
        v = dw.observe(gray, depth, r["intrinsics"], float(r["t_node_s"]),
                       pose_at)
        ms.append((time.perf_counter() - t0) * 1e3)
        if v is not None:
            verdicts.append(v)
            d = v.window.as_dict()
            d["level"] = v.level
            d["times_normal"] = round(v.times_normal, 3)
            windows.append(d)
        if progress and (i + 1) % 50 == 0:
            say(f"  {i+1}/{len(rows)} frames")
    return {"windows": windows, "verdicts": verdicts, "ms": ms,
            "counters": dw._counters(), "refused": dict(dw.vo.refused),
            "thresholds": th, "n_frames": len(rows), "mount": mount}
