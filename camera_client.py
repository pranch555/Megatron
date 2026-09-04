"""camera_client.py - take camera frames, find the pose they were taken at,
colour the LiDAR's voxels, record the inputs.

TWO TOPOLOGIES, ONE WORKER. `--camera local` reads a D455 plugged straight
into the Jetson; `--camera tcp://<pi>:5556` reads one on the Pi over ZeroMQ.
`LocalCamera` and `camera_link.Subscriber` expose the same three methods, so
everything below this line is identical either way, and a recorded session
has one schema whichever took it.

DIRECT ATTACH IS THE SIMPLER OF THE TWO and `LocalCamera`'s docstring has the
trade in full: one machine means one clock, so the whole cross-machine chain
below collapses and `clock_offset_ns` is 0 by construction - but the isolation
REALSENSE_PLAN section 0 got from the wiring becomes discipline in code again.

    D455 -> LocalCamera              or   Pi -> camera_link.Subscriber
                                      |
                              PoseBuffer.at(capture time)
                                      |
                              colour_fusion.fuse_frame
                                      |
                              CloudMap.colour()  ->  the browser
                                      |
                              SessionRecorder    ->  the DGX

THIS RUNS ON ITS OWN THREAD AND TOUCHES THE CONTROL THREAD ONCE, to read a
pose out of a lock-free ring. CLAUDE.md 21.4 is the record of what a hundred
milliseconds on the control thread costs, and REALSENSE_PLAN section 0 makes
this rule the first one in the document. The camera being on a different
machine already means a hung USB device or a librealsense wedge cannot stop
the tank; this keeps the same promise for a slow FUSE.

-- THE CLOCK CHAIN, AND WHY IT IS WRITTEN AS SUBTRACTIONS OF LIKE FOR LIKE --

There are three clocks and two machines (REALSENSE_PLAN 16.2), and CLAUDE.md
has this bug twice already with both clocks in one process. So the conversion
from "when the photons landed" to "when that was, on the clock the poses are
stamped with" is done as ONE cross-machine subtraction, named, plus two
same-clock ones:

    age_s   = (t_rx_ns          - (t_capture_ns + clock_offset_ns)) * 1e-9
              ^ Jetson realtime     ^ Pi realtime  ^ the ONE crossing

    t_node  = clock()          - age_s
              ^ the node's own clock, the same one the poses carry

`clock_offset_ns` is Jetson-realtime minus Pi-realtime. chrony over the link
holds it near a millisecond and the budget is about 4 ms (rotation at 5 m at
W_MAX), so it is comfortable AND IT IS ONLY COMFORTABLE IF IT IS MEASURED.
It defaults to zero, it is logged on every frame, and `--clock-offset-ms` is
how a measured value gets in. A zero that was never checked and a zero that
was measured look identical in a colour, which is why the number appears in
the log line rather than only in the arithmetic.

`clock()` is passed in rather than being `time.monotonic()`. CLAUDE.md 15.4 is
the seventh silent killer: `sim_server` stamps its odom with the SIM clock
while the safety layer aged it against the WALL clock, and the difference was
the loop's real-time deficit, which only ever grows. Every new field that ages
a timestamp is a fresh chance to repeat it.

-- WHY A FRAME IS DROPPED RATHER THAN EXTRAPOLATED -------------------------

`PoseBuffer.at()` INTERPOLATES between two poses and refuses to extrapolate
past either end. CLAUDE.md 20.4 is the record of what a fit taken past the end
of its own evidence is worth: a cross-correlation peak sitting at the boundary
of its own sweep is not a measurement, it is the window. A frame whose capture
time is not bracketed by two poses close enough together is DROPPED and
counted, because a wrongly placed colour is permanent - it goes into a running
mean - while a dropped frame costs 200 ms of one wall.
"""

from __future__ import annotations

import argparse
import math
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

import camera_link as CL
from camera_session import SessionRecorder
from colour_fusion import (CameraMount, Intrinsics, MAX_RANGE_M, MIN_RANGE_M,
                           camera_to_odom, fuse_frame, load_mount)

# The age of the POSE either side of a frame's capture time. 60 ms is a little
# over two poses at the measured 39-41 Hz odom rate (CLAUDE.md 23.4), so an
# ordinary dropped odom message still colours and a real estimator gap does
# not. Note this is NOT the clock-offset budget (about 4 ms, REALSENSE_PLAN
# 16.2) - it is how far apart the two poses being interpolated between may be,
# and interpolation over 60 ms of a 2 rad/s turn is 6.9 degrees of arc across
# which a straight line is 0.9 mm from the truth at 1 m.
MAX_POSE_GAP_S = 0.060

# How often a frame is allowed to colour. The camera can push 30 and there is
# nothing to gain from it: `CloudMap.colour()` re-issues every touched voxel to
# every browser, so the wire cost is per COLOURED VOXEL and not per frame, and
# a room does not change 30 times a second. 5 Hz is REALSENSE_PLAN 3.4's
# "colour opportunistically while driving" at a rate the console can draw.
DEFAULT_FUSE_HZ = 5.0

# A ceiling against a map that has grown unreasonably, NOT a tuning knob, and
# the measurement says why it is not one. Timed at 848x480 on the dev box:
#
#     10 000 voxels    9.3 ms        400 000 voxels   51.8 ms
#     50 000          14.2           and the FIXED cost is about 8 ms
#    100 000          20.6
#
# so the cost is roughly 8 ms of depth min/max filtering over the IMAGE, which
# does not depend on the voxel count at all, plus about 0.11 ms per thousand
# voxels. Lowering this constant to "save time" would therefore buy very
# little and would silently stop colouring a large room. The Orin will be
# slower than these numbers; at 5 Hz even three times slower is a few percent
# of one core, on a thread that is not the control thread.
MAX_VOXELS_PER_FUSE = 400_000


LOCAL = "local"


def open_source(endpoint: str, keep_raw: bool = False):
    """The frame source named by `endpoint`: a D455 on this machine, or a
    ZeroMQ subscriber to one on another.

    ONE branch, in one place. `CameraColourWorker.start` and the `--probe`
    bench mode both go through here, because the probe used to hardcode
    `CL.Subscriber` and so could not be pointed at a local camera at all -
    which meant the only way to find out whether `--camera local` streams was
    to arm the tank. That is CLAUDE.md 17.10c exactly: a check that cannot be
    run in the mode you told someone to run it in is not a check.
    """
    if endpoint == LOCAL:
        return LocalCamera(keep_raw=keep_raw)
    return CL.Subscriber(endpoint, keep_raw=keep_raw)


class LocalCamera:
    """A D455 plugged straight into the Jetson, wearing `Subscriber`'s shape.

    Same three methods the network path exposes - `recv`, `close`, and the
    `received`/`malformed` counters - so `CameraColourWorker` does not care
    which one it was handed. That is the whole reason this class exists rather
    than a second branch through the worker.

    -- WHY DIRECT ATTACH IS SIMPLER, AND WHAT IT GIVES UP ------------------

    Pranav moved the camera off the Pi on 2026-09-04: *"it removes a middle
    man"*. For the COLOUR CLOUD it is the better topology and the reason is
    the clock:

        THE ENTIRE CROSS-MACHINE CLOCK CHAIN COLLAPSES. CLAUDE.md 27.6d and
        27.6e are the record of a 15 ms skew between the Pi and the Jetson
        that would have dropped every frame forever. With one machine there
        is one realtime clock, `clock_offset_ns` is 0 BY CONSTRUCTION rather
        than by measurement, and there is nothing left to drift.

        NO JPEG. The network path pays q85 to fit 74 Mbps down the wire
        (pi5-jetson-link-plan section 3). Locally the frames never leave the
        process, so the colour is pristine and the bandwidth ceiling that set
        848x480 is gone - 1280x720 is affordable here and is not there.

    WHAT IT GIVES UP, stated plainly because a document says otherwise:
    REALSENSE_PLAN section 0 and 16.1 argued the Pi made the isolation a
    property of the WIRING - "a crash, a hung USB device, a librealsense
    wedge: none of it can stop the tank" - and that is now discipline again.
    `CameraColourWorker._run` catches everything and this class never touches
    the control thread, so a wedge blocks the camera thread alone. That is a
    promise in code rather than a promise in physics, and it is worth knowing
    which one you are relying on.

    THE PI IS NOT RETIRED. The Hailo-8 is 26 TOPS of detector sitting on the
    machine with a camera port free, which is step 2 of REALSENSE_PLAN 18.5.
    Nothing here forecloses it: the wire format's part 3 is still a detection
    list, and a Pi publishing boxes needs no depth or colour to cross at all.
    """

    def __init__(self, width: int = 848, height: int = 480, fps: int = 30,
                 keep_raw: bool = False):
        # Imported HERE, not at module scope: `camera_client` has to load on
        # the dev box and on a Jetson with no camera attached, and
        # pyrealsense2 is present on neither.
        from pi_camera_node import RealSenseSource
        self.src = RealSenseSource(width, height, fps)
        self.keep_raw = bool(keep_raw)
        self.received = 0
        self.malformed = 0
        self._seq = 0

    def recv(self, timeout_ms: int = 1000) -> Optional[CL.Frame]:
        try:
            got = self.src.read(timeout_ms)
        except Exception:
            # librealsense raises on a timeout as well as on a real fault, and
            # the two are not worth separating here: both mean "no frame this
            # time round", and the worker's `quiet_s` already says when that
            # has been going on too long.
            self.malformed += 1
            return None
        if got is None:
            return None
        colour, depth, t_capture_ns = got
        self.received += 1
        self._seq += 1
        # `t_pi_ns` is this machine's realtime clock, and so is `t_rx_ns`, and
        # so is `t_capture_ns` (librealsense global time). All three are the
        # SAME clock, which is exactly the property the network path had to
        # work for. The field keeps its name so a recorded session has one
        # schema either way; `camera_session` meta says which topology it was.
        now = time.time_ns()
        return CL.Frame(
            seq=self._seq, t_capture_ns=int(t_capture_ns), t_pi_ns=now,
            intrinsics=dict(self.src.intrinsics),
            depth_scale=float(self.src.depth_scale),
            colour_bgr=colour, depth_z16=depth,
            t_rx_ns=now, raw_parts=None,
            meta={"source": "d455-local"})

    def close(self) -> None:
        try:
            self.src.close()
        except Exception:
            pass


class PoseBuffer:
    """A short history of `(t, x, y, yaw)` with interpolation, written for one
    writer and one reader without a lock.

    YAW IS STORED AS sin/cos. Interpolating an angle directly is a wrap bug
    waiting for the tank to cross pi, and it produces a single frame smeared
    across the whole room, which looks like a calibration fault. This is the
    same choice `tank_task`'s pose ring makes for the same reason (CLAUDE.md
    17.2).

    The ring is written by the control thread and read by the camera thread
    WITH NO LOCK, because the whole point of this class is that the control
    thread's involvement in the camera is one array store. `self._w` is
    incremented last, after the slot is filled, so a reader sees a stale count
    rather than a half-written pose.

    THE ONE RACE THAT REMAINS FAILS SAFE, and it is worth writing down rather
    than being discovered. A reader can be part way through building `ts` when
    the writer overwrites the oldest slot. The overwritten slot then holds a
    time NEWER than everything else while sitting at the OLDEST position, so
    `ts` is no longer sorted and `ts[0]` is the largest value in it. Every
    query is then `t < ts[0]` and returns None. A torn read costs one dropped
    frame, which is 200 ms of one wall, and it can never return a pose from
    the wrong moment - which is the failure that would matter, because a
    wrongly placed colour is permanent once it enters a running mean.
    """

    def __init__(self, size: int = 256):
        self._n = int(size)
        self._t = np.zeros(self._n, dtype=np.float64)
        self._x = np.zeros(self._n, dtype=np.float64)
        self._y = np.zeros(self._n, dtype=np.float64)
        self._s = np.zeros(self._n, dtype=np.float64)
        self._c = np.zeros(self._n, dtype=np.float64)
        self._w = 0                     # total writes, monotone

    def push(self, t: float, x: float, y: float, yaw: float) -> None:
        i = self._w % self._n
        self._t[i] = float(t)
        self._x[i] = float(x)
        self._y[i] = float(y)
        self._s[i] = math.sin(float(yaw))
        self._c[i] = math.cos(float(yaw))
        self._w += 1                    # published last, on purpose

    def __len__(self) -> int:
        return min(self._w, self._n)

    def at(self, t: float, max_gap_s: float = MAX_POSE_GAP_S
           ) -> Optional[Tuple[float, float, float]]:
        """(x, y, yaw) at `t`, or None if `t` cannot be bracketed.

        None is returned, never a nearest-neighbour fallback. A pose from
        80 ms away is not "approximately right" at W_MAX, it is 9 degrees of
        heading, which at 3 m is half a metre of wall.
        """
        n = len(self)
        if n < 2:
            return None
        w = self._w
        if w <= self._n:
            ts = self._t[:w]
            off = 0
        else:
            # Oldest first, so the times are sorted for searchsorted.
            k = w % self._n
            ts = np.concatenate((self._t[k:], self._t[:k]))
            off = k
        if t < ts[0] or t > ts[-1]:
            return None
        j = int(np.searchsorted(ts, t))
        if j == 0:
            j = 1
        i0, i1 = j - 1, j
        t0, t1 = float(ts[i0]), float(ts[i1])
        if (t1 - t0) > max_gap_s:
            return None
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        r0 = (i0 + off) % self._n
        r1 = (i1 + off) % self._n
        x = self._x[r0] + (self._x[r1] - self._x[r0]) * a
        y = self._y[r0] + (self._y[r1] - self._y[r0]) * a
        s = self._s[r0] + (self._s[r1] - self._s[r0]) * a
        c = self._c[r0] + (self._c[r1] - self._c[r0]) * a
        if s == 0.0 and c == 0.0:
            return None                 # two exactly opposite yaws
        return float(x), float(y), math.atan2(s, c)


class CameraColourWorker:
    """Subscribes, fuses, colours, records. One daemon thread.

    `cloud` is a `cloud_map.CloudMap`. `poses` is a `PoseBuffer` the control
    node pushes into. `clock` is the node's own clock, for the reason in the
    module docstring.
    """

    def __init__(self, cloud, poses: PoseBuffer, *,
                 endpoint: str = "tcp://10.10.10.1:5556",
                 mount: Optional[CameraMount] = None,
                 clock: Callable[[], float] = time.monotonic,
                 clock_offset_ns: int = 0,
                 fuse_hz: float = DEFAULT_FUSE_HZ,
                 min_range_m: float = MIN_RANGE_M,
                 max_range_m: float = MAX_RANGE_M,
                 recorder: Optional[SessionRecorder] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.cloud = cloud
        self.poses = poses
        self.endpoint = endpoint
        self.mount = mount or CameraMount()
        self.clock = clock
        self.clock_offset_ns = int(clock_offset_ns)
        self.min_period = (1.0 / fuse_hz) if fuse_hz > 0 else 0.0
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.recorder = recorder
        self.log = log or (lambda s: None)

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sub: Optional[CL.Subscriber] = None
        self._lock = threading.Lock()

        # Every one of these names a different reason the room is not
        # colouring, which is the whole point of counting them separately.
        # CLAUDE.md 26: the cloud froze for months while every counter that
        # could have said so was computed and thrown away.
        self.frames = 0
        self.fused = 0
        self.skipped_rate = 0
        self.no_pose = 0
        self.malformed = 0
        self.coloured = 0
        # Frames that arrived "before" they were taken. Nonzero means the two
        # machines disagree about the time, never that the network is fast.
        self.clock_skew = 0
        self._warned_skew = False
        self.last_stats: Dict[str, int] = {}
        self.last_frame_at = 0.0
        self.last_age_s = 0.0
        self.fuse_ms = 0.0
        self._t_last_fuse = 0.0

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        # Raw parts are held only when something is going to write them, and
        # the LOCAL source has none to hold - it never encoded anything. See
        # `_record`, which encodes on demand at the record cadence instead.
        keep = self.recorder is not None
        self._sub = open_source(self.endpoint, keep_raw=keep)
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="camera-colour")
        self._thread.start()
        if self.endpoint == LOCAL:
            self.log("CAMERA    : D455 attached DIRECTLY - one machine, one "
                     "clock, no JPEG. clock_offset is 0 by construction.")
        else:
            self.log(f"CAMERA    : subscribing to {self.endpoint}, "
                     f"clock offset {self.clock_offset_ns / 1e6:+.2f} ms")

    def close(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        if self._sub is not None:
            self._sub.close()
            self._sub = None
        if self.recorder is not None:
            self.recorder.close()

    # -- the thread ---------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._once()
            except Exception as e:                  # pragma: no cover
                # A camera thread that dies leaves a room that simply stops
                # colouring, with nothing anywhere saying why. It must not.
                self.malformed += 1
                self.log(f"camera: {type(e).__name__}: {e}")
                time.sleep(0.2)

    def _once(self) -> None:
        sub = self._sub
        if sub is None:
            return
        frame = sub.recv(timeout_ms=250)
        if frame is None:
            return
        self.frames += 1
        self.last_frame_at = time.monotonic()

        want_record = (self.recorder is not None and self.recorder.want())
        now = time.monotonic()
        due = self.min_period <= 0.0 or (now - self._t_last_fuse) >= self.min_period
        if not due and not want_record:
            self.skipped_rate += 1
            return

        pose, age_s, t_node = self._pose_for(frame)
        self.last_age_s = age_s
        if pose is None:
            # A FRAME THAT CANNOT BE PLACED IS NOT RECORDED EITHER, and that
            # is a decision rather than a consequence of the ordering. The
            # DGX pass reconstructs against the LiDAR cloud, which is itself
            # pose-referenced, so a frame with no pose contributes nothing to
            # it without a full offline SLAM that is not what this recording
            # is for. It also bounds the pathological case: CLAUDE.md 21.3
            # records a drive that was 72% `watchdog_odom`, and an estimator
            # that dies for an hour would otherwise fill the disk with frames
            # nothing can ever use.
            #
            # `no_pose` climbing while `frames` climbs is therefore the exact
            # signature of "the estimator is down, or the two machines
            # disagree about the clock", and the console says so in those
            # words rather than leaving it as a silence.
            self.no_pose += 1
            return

        if due:
            self._t_last_fuse = now
            self._fuse(frame, pose)
        if want_record:
            self._record(frame, pose, age_s, t_node)

    def _pose_for(self, frame: CL.Frame
                  ) -> Tuple[Optional[Tuple[float, float, float]], float, float]:
        """The pose at the shutter, plus the age and the node-clock time.

        Every subtraction here is like for like except the one that crosses
        machines, and that one is the named `clock_offset_ns`. See the module
        docstring for the chain.
        """
        t_rx = frame.t_rx_ns if frame.t_rx_ns is not None else time.time_ns()
        age_s = (t_rx - (frame.t_capture_ns + self.clock_offset_ns)) * 1e-9
        t_node = self.clock() - age_s

        # A NEGATIVE AGE IS A CLOCK OFFSET, NOT A FAST NETWORK, and left
        # uncorrected it drops every single frame in a way that looks like a
        # dead estimator. `t_node` lands in the FUTURE, no pose can bracket
        # it, `at()` returns None, and the console reports "no pose" forever
        # while both machines are working perfectly.
        #
        # Measured on the first real bring-up, 2026-09-04: the probe reported
        # link latencies of -1.2 to -6.6 ms over Wi-Fi, so the Jetson's
        # realtime clock was that far behind the Pi's PLUS the true transit.
        # REALSENSE_PLAN 16.2 derives the budget at about 4 ms.
        #
        # So it is named the first time it happens rather than being left as
        # a silence. Once only: this runs per frame and a warning per frame at
        # 30 Hz is a log nobody reads.
        if age_s < 0.0:
            self.clock_skew += 1
            if not self._warned_skew:
                self._warned_skew = True
                self.log(
                    f"CAMERA    : frames are arriving {-age_s * 1e3:.1f} ms "
                    "BEFORE they were taken, which is a CLOCK OFFSET between "
                    "the Pi and the Jetson.")
                self.log(
                    "            Every frame will be dropped as `no_pose` "
                    "until it is corrected: the shutter time lands in the "
                    "future and no pose can bracket it.")
                self.log(
                    f"            Run chrony over the link, or pass "
                    f"--clock-offset-ms {self.clock_offset_ns / 1e6 + age_s * 1e3:.1f} "
                    "as a stopgap. Budget is about 4 ms "
                    "(REALSENSE_PLAN 16.2).")
        return self.poses.at(t_node), age_s, t_node

    def _fuse(self, frame: CL.Frame, pose: Tuple[float, float, float]) -> None:
        pts = self.cloud.points()
        if pts.shape[0] == 0 or pts.shape[0] > MAX_VOXELS_PER_FUSE:
            return
        try:
            intr = Intrinsics.from_dict(frame.intrinsics)
        except (KeyError, TypeError, ValueError):
            self.malformed += 1
            return
        # A gimbal that is not connected sends None, which is NOT an angle of
        # zero and must not be silently read as one - except that with no
        # gimbal the camera really is bolted at zero, so zero is correct AND
        # the distinction is recorded in the frame rather than erased here.
        pan = 0.0 if frame.pan_left_deg is None else float(frame.pan_left_deg)
        tilt = 0.0 if frame.tilt_down_deg is None else float(frame.tilt_down_deg)
        r_cam, t_cam = camera_to_odom(pose, self.mount, pan, tilt)
        t0 = time.perf_counter()
        p, rgb, st = fuse_frame(pts, frame.depth_m, frame.colour_bgr, intr,
                                r_cam, t_cam,
                                min_range_m=self.min_range_m,
                                max_range_m=self.max_range_m)
        n = self.cloud.colour(p, rgb) if p.shape[0] else 0
        self.fuse_ms = (time.perf_counter() - t0) * 1e3
        with self._lock:
            self.fused += 1
            self.coloured += int(n)
            self.last_stats = st.as_dict()

    def _record(self, frame: CL.Frame, pose, age_s: float,
                t_node: float) -> None:
        rec = self.recorder
        if rec is None:
            return
        parts = frame.raw_parts
        if parts is None:
            # A DIRECTLY ATTACHED camera never encoded anything, because the
            # frames never left the process. Encode here, at the RECORD
            # cadence rather than the frame rate, so the local path pays JPEG
            # and zstd two times a second instead of thirty - and pays it only
            # when someone is actually recording for the DGX.
            #
            # The recording therefore has ONE schema whichever topology took
            # it, which is what lets an offline pass read both without
            # branching. `meta.source` in the frame header says which it was.
            try:
                parts = CL.encode_frame(
                    frame.seq, frame.colour_bgr, frame.depth_z16,
                    frame.intrinsics,
                    t_capture_ns=frame.t_capture_ns,
                    t_pi_ns=frame.t_pi_ns,
                    depth_scale=frame.depth_scale,
                    detections=frame.detections,
                    pan_left_deg=frame.pan_left_deg,
                    tilt_down_deg=frame.tilt_down_deg,
                    t_gimbal_ns=frame.t_gimbal_ns,
                    meta=frame.meta)
            except CL.WireError:
                self.malformed += 1
                return
        rec.write(parts, {
            "seq": frame.seq,
            "t_capture_ns": frame.t_capture_ns,
            "t_pi_ns": frame.t_pi_ns,
            "t_rx_ns": frame.t_rx_ns,
            "t_node_s": round(t_node, 6),
            "clock_offset_ns": self.clock_offset_ns,
            "age_s": round(age_s, 6),
            "pose_xy_yaw": [round(pose[0], 5), round(pose[1], 5),
                            round(pose[2], 6)],
            "pan_left_deg": frame.pan_left_deg,
            "tilt_down_deg": frame.tilt_down_deg,
            "t_gimbal_ns": frame.t_gimbal_ns,
            "depth_scale": frame.depth_scale,
            "intrinsics": frame.intrinsics,
            "detections": frame.detections,
        })

    # -- what the console and the drive log read ----------------------------

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {
                "frames": self.frames, "fused": self.fused,
                "coloured": self.coloured, "no_pose": self.no_pose,
                "malformed": self.malformed,
                "clock_skew": self.clock_skew,
                "skipped_rate": self.skipped_rate,
                "age_ms": round(self.last_age_s * 1e3, 1),
                "fuse_ms": round(self.fuse_ms, 2),
                "quiet_s": round(time.monotonic() - self.last_frame_at, 1)
                if self.last_frame_at else None,
                "offset_ms": round(self.clock_offset_ns / 1e6, 3),
            }
            # `last_stats` is the LAST FRAME and these counters are the
            # RUN, and they share one key. Merging blind overwrote the
            # cumulative `coloured` with whatever the most recent frame
            # managed - which is legitimately 0 on a wall that is already
            # coloured, because `CloudMap.colour()` only counts voxels whose
            # bytes actually changed (CLAUDE.md 27.6h). So a camera that had
            # coloured the whole room reported `coloured 0` in the drive log
            # and in the console snapshot, which reads as "the camera is
            # doing nothing" and is the exact opposite of the truth.
            last = dict(self.last_stats)
            out["last_coloured"] = last.pop("coloured", 0)
            out.update(last)
            if self.recorder is not None:
                out["rec"] = self.recorder.stats()
            return out


# --------------------------------------------------------------------------
# a bench mode, so the link can be proved without the tank
# --------------------------------------------------------------------------

def _probe(args) -> int:
    """Subscribe and print what arrives, fusing against a SAVED cloud.

    This is the gate for phases 1 to 4 of pi5-jetson-link-plan section 8 and
    it needs no robot: point it at the Pi - or say `local` for a D455 on this
    machine - give it a `.cloud.npz` saved from an earlier drive, and it says
    whether frames arrive, whether they decode, and how the fusion falls out.
    The pose is one the operator types rather than one the tank measures, so a
    bad extrinsic shows up as a table rather than as a slightly wrong room
    nobody notices.

    NO ROS, NO FAST-LIO, NO MOTORS. That is the point of it.
    """
    from cloud_map import CloudMap
    sub = open_source(args.endpoint)
    cm = CloudMap.from_file(args.cloud) if args.cloud else None
    pts = cm.points() if cm is not None else np.zeros((0, 3))
    # The extrinsics that are ACTUALLY in force, not the tape defaults. A
    # bench readout that silently used different numbers from the node would
    # be measuring a robot that does not exist, and this table is the one
    # place a bad extrinsic is meant to show up as a column rather than as a
    # slightly wrong room nobody notices.
    mount = load_mount()
    pose = (args.x, args.y, math.radians(args.yaw_deg))
    print(f"subscribed to {args.endpoint}; "
          f"{pts.shape[0]} voxels from {args.cloud or 'no cloud'}")
    print(f"pose ({pose[0]:.2f}, {pose[1]:.2f}) yaw {args.yaw_deg:.1f} deg, "
          f"camera at z {mount.base_z_m:.4f} m\n")
    n = 0
    while n < args.frames:
        f = sub.recv(timeout_ms=2000)
        if f is None:
            print("  ... no frame in 2 s")
            continue
        n += 1
        # SHUTTER AGE, not link latency, and the difference matters. `age` is
        # `t_rx - t_capture`, which is exactly what `_pose_for` subtracts to
        # reach the shutter's node-clock time, so it is the number that
        # decides whether a pose can bracket the frame at all. On the local
        # camera it is the librealsense pipeline latency and nothing else; on
        # the network path it is that plus the wire plus any clock offset,
        # and a NEGATIVE value there is a clock offset rather than a fast
        # network (CLAUDE.md 27.6d).
        age = (f.t_rx_ns - f.t_capture_ns) * 1e-9 if f.t_rx_ns is not None else None
        line = (f"#{f.seq:<6d} {f.shape[1]}x{f.shape[0]} "
                f"depth {float(np.count_nonzero(f.depth_z16)) / f.depth_z16.size * 100:5.1f}% valid  "
                f"age {('%.1f ms' % (age * 1e3)) if age is not None else '?':>9}")
        if pts.shape[0]:
            intr = Intrinsics.from_dict(f.intrinsics)
            pan = f.pan_left_deg or 0.0
            tilt = f.tilt_down_deg or 0.0
            r, t = camera_to_odom(pose, mount, pan, tilt)
            _, _, st = fuse_frame(pts, f.depth_m, f.colour_bgr, intr, r, t)
            line += (f"  coloured {st.coloured:6d}  occl {st.occluded:6d}  "
                     f"edge {st.depth_edge:6d}  nodepth {st.no_depth:6d}  "
                     f"off {st.off_image:6d}")
        print(line)
    sub.close()
    print(f"\n{sub.received} frames, {sub.malformed} malformed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Jetson end of the camera link. --probe needs no tank.")
    ap.add_argument("--endpoint", default="tcp://10.10.10.1:5556",
                    help="'local' for a D455 on this machine, or the "
                         "pi_camera_node endpoint such as tcp://10.10.10.1:5556")
    ap.add_argument("--probe", action="store_true",
                    help="print arriving frames instead of running a worker")
    ap.add_argument("--cloud", default="",
                    help="a .cloud.npz to fuse against in probe mode")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--x", type=float, default=0.0)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    a = ap.parse_args()
    if not a.probe:
        ap.error("only --probe runs standalone; the worker is started by "
                 "control_node_v3 with --camera")
    try:
        return _probe(a)
    except CL.WireError as e:
        # A missing dependency is an ANSWER, not a crash. This is the first
        # thing anyone runs on a fresh Jetson and a traceback buries the one
        # line that says what to install.
        print(f"\n  {e}\n")
        return 2
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
