"""camera_session.py - record the INPUTS a better reconstruction would need,
not the output this robot managed.

WHY THIS EXISTS, in Pranav's own words (REALSENSE_PLAN 18.2): *"i want to use
[the DGX] to make an even better 3d reconstruction of the area the tank drives
in so i can offload that and then when the mapping is complete it can process
it and make an even better one than the jetson."*

And the constraint that follows, from the same section:

    "the session log must carry the raw cloud, the RGB frames, the pose, the
    gimbal angles and the intrinsics, all with named clocks. A COLOUR PIPELINE
    THAT ONLY KEEPS THE FUSED RESULT THROWS AWAY EXACTLY THE INPUTS THE DGX
    PASS WOULD WANT. Record the inputs, not just the output."

So this writes the four wire parts VERBATIM - the exact bytes that crossed the
link - beside the pose the Jetson resolved for each one. Nothing is re-encoded
and nothing is thrown away, which means an offline pass can make different and
better choices than the live one did: a different occlusion tolerance, a
bundle adjustment over the whole session, a TSDF, a mesh, splats. None of
those are reachable from a coloured voxel array, and all of them are reachable
from this.

WHAT A SESSION HOLDS

    meta.json        intrinsics, mount, depth scale, clock offsets, versions,
                     and WHICH CLOCK each timestamp is on
    frames.jsonl     one line per frame: sequence, all four clocks, the pose
                     that was used and where it came from, gimbal angles,
                     and the two file names
    frames/*.jpg     colour, byte for byte as it crossed the wire
    frames/*.zst     depth, byte for byte, lossless uint16
    cloud.npz        the LiDAR CloudMap at the end, via CloudMap.save()

The pose is recorded as USED rather than as a stream to re-interpolate,
because "which pose did this frame actually get" is the question an offline
pass has to answer first, and a recorded stream makes it re-derivable but not
answerable.

-- THE SIZE PROBLEM, NAMED RATHER THAN DISCOVERED -------------------------

CLAUDE.md 26.4 item 3: 1.7 GB of untracked drive logs, two of them 778 MB and
566 MB, for about six minutes of actual driving. Frames are much larger than
JSONL. At 848x480 a compressed frame is about 0.29 MB, so:

     5 Hz for  1 minute      87 MB
     5 Hz for 10 minutes    870 MB
    30 Hz for 10 minutes    5.2 GB

`max_bytes` therefore has a real default and the recorder STOPS and says so
rather than filling the disk quietly. A recorder that dies at 100% full takes
the drive log and the cloud save with it, and those are the things that
explain what happened.

RECORD RATE IS SEPARATE FROM FUSE RATE on purpose. Colour wants every frame it
can get; reconstruction wants good coverage and does not improve much from
near-duplicate frames taken 30 ms apart while parked. `--record-hz` below the
fuse rate is the normal setting.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional, Sequence

# 8 GB. Big enough for a long session at a sane record rate, small enough that
# it cannot fill the Jetson's SSD by itself. It is a STOP, not a wrap: an
# offline pass over the first half of a session is useful and one over a
# ring buffer's worth of scattered frames is not.
DEFAULT_MAX_BYTES = 8 * 1024 ** 3

SESSION_VERSION = 1


class SessionRecorder:
    """Writes one session directory. Every method is safe to call from the
    camera thread and none of them is safe to call from the control thread,
    which is the same rule the rest of the camera path keeps.

    It never raises into the caller after `open()` has succeeded. A recorder
    that throws mid-drive would take the colour thread down with it, and a
    session that is missing its last ten frames is worth far more than a
    drive that stopped. Failures are counted and reported by `stats()`.
    """

    def __init__(self, root: str, *,
                 max_bytes: int = DEFAULT_MAX_BYTES,
                 record_hz: float = 5.0,
                 meta: Optional[Dict[str, Any]] = None):
        self.root = root
        self.max_bytes = int(max_bytes)
        self.min_period = (1.0 / record_hz) if record_hz > 0 else 0.0
        self._lock = threading.Lock()
        self._fh = None
        self._t_last = 0.0
        self.frames = 0
        self.bytes = 0
        self.skipped_rate = 0
        self.errors = 0
        self.full = False
        self.open_meta = dict(meta or {})

    # -- lifecycle ----------------------------------------------------------

    def open(self) -> str:
        os.makedirs(os.path.join(self.root, "frames"), exist_ok=True)
        meta = {
            "session_version": SESSION_VERSION,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "started_unix_ns": time.time_ns(),
            # NAME THE CLOCKS. CLAUDE.md 15.4 and 20.23 are both the same bug
            # and neither had this line anywhere.
            "clocks": {
                "t_capture_ns": "Pi CLOCK_REALTIME at the shutter, via "
                                "librealsense global time",
                "t_pi_ns": "Pi CLOCK_REALTIME at publish",
                "t_rx_ns": "Jetson CLOCK_REALTIME at receive",
                "t_node_s": "the control node's own clock, monotonic on the "
                            "robot and the sim clock under sim_server",
            },
            "colour_format": "jpeg",
            "depth_format": "zstd-u16le",
        }
        meta.update(self.open_meta)
        with open(os.path.join(self.root, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        self._fh = open(os.path.join(self.root, "frames.jsonl"), "a")
        return self.root

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None

    # -- the write ----------------------------------------------------------

    def want(self, now: Optional[float] = None) -> bool:
        """Is this frame due, by the record rate? Checked BEFORE decoding
        anything, so a session recorded at 2 Hz costs nothing at 30."""
        if self._fh is None or self.full:
            return False
        if self.min_period <= 0.0:
            return True
        t = time.monotonic() if now is None else now
        return (t - self._t_last) >= self.min_period

    def write(self, parts: Sequence[bytes], record: Dict[str, Any]) -> bool:
        """One frame: the raw colour and depth parts, plus everything the
        offline pass needs to place them. Returns whether it was written."""
        if self._fh is None or self.full:
            return False
        with self._lock:
            if self.bytes >= self.max_bytes:
                if not self.full:
                    self.full = True
                return False
            seq = self.frames
            base = f"{seq:06d}"
            try:
                cp = os.path.join(self.root, "frames", base + ".jpg")
                dp = os.path.join(self.root, "frames", base + ".depth.zst")
                with open(cp, "wb") as f:
                    f.write(parts[1])
                with open(dp, "wb") as f:
                    f.write(parts[2])
                row = dict(record)
                row["i"] = seq
                row["colour"] = "frames/" + base + ".jpg"
                row["depth"] = "frames/" + base + ".depth.zst"
                self._fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                # Flushed every frame on purpose. A session is worth reading
                # after a crash and a buffered tail is the part that explains
                # the crash.
                self._fh.flush()
            except Exception:
                self.errors += 1
                return False
            self.frames += 1
            self.bytes += len(parts[1]) + len(parts[2])
            self._t_last = time.monotonic()
            return True

    def stats(self) -> Dict[str, Any]:
        return {"frames": self.frames, "mb": round(self.bytes / 1e6, 1),
                "errors": self.errors, "full": self.full,
                "root": self.root}
