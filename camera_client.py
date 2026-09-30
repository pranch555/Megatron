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
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

import camera_link as CL
import self_mask as SM
from camera_session import SessionRecorder
from cloud_map import VOXEL_M as _CM_VOXEL_M
from colour_fusion import (CameraMount, Intrinsics, MAX_RANGE_M, MIN_RANGE_M,
                           camera_to_odom, fuse_frame, load_mount)

# How far apart the two poses being interpolated between may be. NOT the
# clock-offset budget (about 4 ms, REALSENSE_PLAN 16.2).
#
# -- 0.060 -> 0.25 ON 2026-09-08, AND THE OLD VALUE'S OWN REASON IS WHY -----
#
# It read 60 ms, justified as "a little over two poses at the measured
# 39-41 Hz odom rate (CLAUDE.md 23.4)". THAT RATE IS WRONG. Measured from the
# node's own `oage` field across three drive logs - the sawtooth of
# `now - t_odom` resetting on each callback - new odom arrives every
# **80.1 / 80.3 / 83.2 ms median**, i.e. 12.0 to 12.5 Hz, one per LiDAR scan.
# The ray array refreshes on the identical cadence, which is the corroboration.
#
# So 60 ms was not "a little over two poses". It was UNDER ONE, and the gate
# could almost never be satisfied. Measured cost, straight out of the `camera`
# events in the two 2026-09-04 drives:
#
#     drive 12-44-02    frames  1051   fused  23   no_pose   964    91.7%
#     drive 13-05-26    frames 13151   fused 482   no_pose 11605    88.2%
#
# Nine frames in ten discarded, on a camera whose whole job is to refill the
# 63 observation dims section 22 turned off. The constant was correct for its
# stated reason and the reason was false, which is CLAUDE.md 22.9's shape: a
# REASON that names a specific artefact goes stale as silently as a name does.
#
# -- WHY THE FIX IS NOT SIMPLY A BIGGER NUMBER -----------------------------
#
# The old comment's safety argument is sound and survives: a wrongly placed
# colour is PERMANENT, because it enters `CloudMap.colour()`'s running mean
# and no later frame undoes it. But the gap is the wrong thing to gate on.
# Straight-line interpolation across a turn cuts the chord, and the error is
# the sagitta - which depends on how far the tank TURNED between the two
# poses, not on how long it took. A 250 ms gap while creeping straight is
# harmless; a 60 ms gap at W_MAX is not.
#
# So there are TWO gates, per CLAUDE.md 20.3's rule that one number serving
# two claims should be two numbers: this one bounds ESTIMATOR ABSENCE, and
# `POSE_LERP_MAX_YAW_RAD` below bounds INTERPOLATION ERROR.
#
# 0.25 s for the absence gate is not a new number - it is what the recorder
# gate below and `driftwatch/thresholds.pose_max_gap_s` both independently
# landed on, and only 0.0 to 0.2% of measured odom intervals exceed it.
MAX_POSE_GAP_S = 0.25

# The interpolation error budget, DERIVED. Lerping the pose across a turn of
# `dyaw` puts a point at range `r` off by `r * (1 - cos(dyaw/2))`. Budget half
# a voxel at the furthest range the camera is trusted to colour, so a colour
# cannot land in the wrong voxel on this account:
#
#     0.5 * CloudMap VOXEL_M / MAX_RANGE_M  ->  0.02 m at 6 m  ->  9.36 deg
#
# What that allows, against W_MAX 2.0 rad/s:
#
#      gap     yaw rate it permits
#      80 ms        2.04 rad/s     normal driving passes, W_MAX included
#     120 ms        1.36 rad/s
#     250 ms        0.65 rad/s     a long gap is only allowed while turning slowly
#
# So it recovers the frames the flat 60 ms was refusing while refusing the
# ones that would actually smear. And it is self-scaling: if the odom rate
# changes again this needs no edit, which is the whole reason it replaced a
# constant sized off a rate that turned out wrong.
#
# ERRED TOWARD REFUSING. `MAX_RANGE_M` is the worst range rather than a
# typical one, so a voxel nearer than 6 m has more margin than this buys.
POSE_LERP_SAGITTA_M = 0.5 * _CM_VOXEL_M
POSE_LERP_MAX_YAW_RAD = 2.0 * math.acos(
    max(-1.0, min(1.0, 1.0 - POSE_LERP_SAGITTA_M / MAX_RANGE_M)))

# THE RECORDER'S OWN GATE, and it is deliberately 4x wider. Two gates rather
# than one number, per CLAUDE.md 20.3: "this cell is free" and "stop
# remembering this cell" were not the same claim either, and neither are
# "place this colour permanently" and "keep this frame for an offline pass".
#
# WHAT THE 60 ms GATE WAS COSTING. Measured on the 2026-09-05 session:
#
#     odom arrival interval   median 60.8 ms   p90 114.8   p99 185.6
#     MAX_POSE_GAP_S       =         60.0 ms
#     `no_pose` discarded 4,196 of 4,687 frames                89.5%
#
# The threshold sat ON THE MEDIAN of the real data. Its justification above -
# "a little over two poses at 39-41 Hz" - is sound for the rate it names and
# that rate is not the one a CAMERA-LOADED run delivers, which is about
# 16 Hz. CLAUDE.md 17.6 for the third time: a threshold set from a BELIEVED
# rate is a bug waiting for a log to be read.
#
# WHY 0.25 s IS SAFE HERE, priced rather than assumed. The interpolation
# error is the sagitta of the chord across the turn, r * (1 - cos(w dt / 2)),
# and at 1 m it is:
#
#      gap     2.0 rad/s (W_MAX)   0.5 rad/s   5 deg/s
#      60 ms         1.80 mm        0.11 mm    0.00 mm
#     250 ms        31.09 mm        1.95 mm    0.06 mm
#
# 31 mm at W_MAX looks disqualifying and is not, because THE SAME ANGULAR
# RATE THAT MAKES THE INTERPOLATION BAD HAS ALREADY MADE THE FRAME USELESS.
# At 33.3 ms exposure and 14.27 px/deg (HANDOFF_ROOMS.md 0.1) a 2 rad/s turn
# is 54 px of motion blur against a 25 px budget, and frames above 5 deg/s
# already measure 18.72 dB against 22.23. At the rates a USABLE capture frame
# is taken the widened gate costs 0.06 mm, which is under the 2 mm FAST-LIO's
# own position jitters by (driftwatch/thresholds.py).
#
# So the gate was rejecting fast-turn frames as a SIDE EFFECT of a threshold
# aimed at estimator health, and blur is the criterion that should reject
# them - sharper, better targeted, and applied where the frames are chosen.
# 0.25 s clears the measured p99 of 185.6 ms with margin and a genuinely dead
# estimator leaves gaps far longer. `driftwatch/thresholds.py` derived the
# same 0.25 s independently for its own pairing, from the same stream.
MAX_RECORD_POSE_GAP_S = 0.25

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


# JPEG quality for a RECORDING taken from a DIRECTLY ATTACHED camera.
#
# `camera_link.JPEG_QUALITY` is 85 because the NETWORK path has to fit 74 Mbps
# down a Wi-Fi link (pi5-jetson-link-plan section 3). A local camera crosses no
# link at all, so that constraint simply does not apply to it, and the frames
# a recording keeps are the input to an offline photorealistic reconstruction
# rather than to a voxel tint. Measured on real frames at 1280x720:
#
#     q85    225.7 kB    PSNR 36.36 dB
#     q95    422.7 kB    PSNR 40.65 dB
#     PNG   1670   kB    lossless, but 145-214 ms to encode
#
# PNG is out: that encode is on the camera thread and would not hold the record
# cadence. 4.3 dB for 197 kB a frame is worth it here, where 2 Hz of recording
# is about 50 MB a minute either way.
#
# THE NETWORK PATH IS NOT RE-ENCODED. Its bytes already exist at q85 and
# re-encoding them would only lose more, so this applies exactly where the
# worker is the thing doing the encoding.
RECORD_JPEG_QUALITY = 95


LOCAL = "local"


def open_source(endpoint: str, keep_raw: bool = False, capture=None):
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
        return LocalCamera(keep_raw=keep_raw, capture=capture)
    # `capture` is a property of the machine holding the CAMERA, so on the
    # network path it belongs to pi_camera_node and there is nothing to pass.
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

    # 1280x800, NOT the 848x480 this used to hardcode. 848x480 was a Wi-Fi
    # decision for the network path (74 Mbps, pi5-jetson-link-plan section 3)
    # and a directly attached camera crosses no link. Measured on the real
    # D455: 1280x800 colour with 848x480 depth runs 30.0/30.0 fps with ZERO
    # drops at 932 Mbps on a USB 3.2 descriptor, and 1280x800 is a SUPERSET of
    # 1280x720 rather than a different framing - fx 643.5 against 644.6, so
    # 720 is a vertical crop and the extra 80 rows are free field of view
    # (63.9 deg VFOV against 58.5). 1920x1080 is not offered by this device.
    # DEPTH IS 848x480 AND COLOUR IS 1280x800, and they differ because the
    # DEVICE offers different lists: depth stops at 1280x720 and has no
    # 1280x800 at all, so asking for one number on both is refused. This pair
    # is the one measured at 30.0/30.0 fps with ZERO drops, 932 Mbps on a USB
    # 3.2 link. Depth is aligned to colour and therefore resampled to the
    # colour grid regardless, so the smaller depth stream costs bandwidth
    # rather than geometry.
    def __init__(self, width: int = 1280, height: int = 800, fps: int = 30,
                 keep_raw: bool = False, capture=None,
                 depth_width: int = 848, depth_height: int = 480):
        # Imported HERE, not at module scope: `camera_client` has to load on
        # the dev box and on a Jetson with no camera attached, and
        # pyrealsense2 is present on neither.
        from pi_camera_node import RealSenseSource, capture_from_env, CaptureConfig
        # The env var still overrides, because `capture_from_env` is what the
        # bench tooling drives and a run started by hand should be able to say
        # so. A passed config wins over the constructor defaults, and the env
        # wins over both - the ordinary precedence, least specific first.
        cfg = capture if capture is not None else CaptureConfig(
            width=width, height=height, fps=fps,
            depth_width=depth_width, depth_height=depth_height)
        cfg = capture_from_env(cfg)
        self.src = RealSenseSource(cfg.width, cfg.height, cfg.fps, capture=cfg)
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
            # WHAT THIS FRAME WAS TAKEN UNDER, carried so the recording can
            # say it. Without this the header is dropped by the recorder and
            # the capture settings and the per-frame sharpness never reach the
            # session at all - and sharpness in particular cannot be recovered
            # later, because recomputing it from the stored JPEG measures the
            # JPEG. Same key set as the network path, so one schema either way.
            meta={"source": "d455-local",
                  "capture": self.src.capture_meta.get("applied", {}),
                  **self.src.frame_meta})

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

    def at(self, t: float, max_gap_s: float = MAX_POSE_GAP_S,
           max_yaw_rad: float = POSE_LERP_MAX_YAW_RAD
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
        r0 = (i0 + off) % self._n
        r1 = (i1 + off) % self._n
        # THE SECOND GATE: how far the tank TURNED between these two poses,
        # not how long it took. Lerping across a turn cuts the chord, and the
        # error that buys is permanent once it reaches CloudMap.colour()'s
        # running mean. Both stored as sin/cos on the unit circle, so their
        # dot product is cos(dyaw) directly and no atan2 is needed.
        # THE RECORDER PASSES INFINITY HERE and that is the whole reason this
        # is a parameter. A frame taken mid-turn is one the COLOUR path must
        # refuse, because the placement error is permanent - but it is still a
        # frame worth keeping on disk, where an offline pass can interpolate
        # properly with the full 6 DOF pose stream. Applying this test to both
        # would have thrown the frame away entirely, which is the opposite of
        # what the two-gate split exists for.
        dot = (self._c[r0] * self._c[r1] + self._s[r0] * self._s[r1])
        if math.acos(max(-1.0, min(1.0, float(dot)))) > max_yaw_rad:
            return None
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        x = self._x[r0] + (self._x[r1] - self._x[r0]) * a
        y = self._y[r0] + (self._y[r1] - self._y[r0]) * a
        s = self._s[r0] + (self._s[r1] - self._s[r0]) * a
        c = self._c[r0] + (self._c[r1] - self._c[r0]) * a
        if s == 0.0 and c == 0.0:
            return None                 # two exactly opposite yaws
        return float(x), float(y), math.atan2(s, c)


class Pose6Buffer:
    """The FULL levelled sensor pose - position and orientation - for the
    RECORDER only. Nothing on the driving path reads it.

    -- WHY A SECOND BUFFER RATHER THAN A WIDER `PoseBuffer` ----------------

    `PoseBuffer` carries (x, y, yaw) because that is what the live colour
    fusion wants, and `control_node_v2._odom` has already thrown the rest
    away by the time it is pushed: it takes FAST-LIO's whole quaternion and
    reduces it with `yaw_from_matrix`. On a flat floor the discarded z, roll
    and pitch are sub-voxel against a 4 cm grid, so for DRIVING that is the
    right trade and it stays exactly as it is.

    AN OFFLINE RECONSTRUCTION CANNOT LIVE WITH IT. A photorealistic fit is
    brutally sensitive to pose error - a couple of degrees of unmodelled
    pitch smears surfaces into floaters, and it reads as the technique
    failing rather than as the poses being wrong. And it is not recoverable
    afterwards: a session recorded without roll, pitch and z has lost them
    permanently, so this has to exist BEFORE a capture rather than after one.

    So this is additive. The validated 3 DOF path keeps its own ring and its
    own reader, and a bug here can cost a recording but cannot move a wheel.

    -- WHAT IS STORED, AND WHY IT IS THE RAWEST THING AVAILABLE ------------

    The LEVELLED SENSOR pose: FAST-LIO's own output with the level rotation
    applied and nothing else composed onto it. NOT the chassis, and NOT the
    camera. CLAUDE.md 27.5's rule is to record the INPUTS rather than the
    output, so the offline pass composes sensor -> chassis -> camera itself,
    in full 6 DOF, and can revise that composition later when the extrinsics
    are finally calibrated. Baking a camera pose in here would freeze today's
    tape measurements into every session ever recorded.

    -- THE ONE THING THAT IS NOT A COPY OF `PoseBuffer` --------------------

    Orientation interpolates as a QUATERNION with the neighbours' signs
    aligned first. q and -q are the same rotation, so two consecutive
    FAST-LIO samples can straddle a sign flip; lerping across one takes the
    short way round the wrong side of the sphere and produces a pose pointing
    somewhere the robot never was. Aligning by the dot product is the whole
    fix. This is `PoseBuffer`'s sin/cos argument one dimension up: the reason
    it does not store a bare angle is the reason this does not store bare
    quaternion components.

    Normalised lerp rather than true slerp, deliberately: the samples are
    25 ms apart at FAST-LIO's measured 40 Hz (CLAUDE.md 23.4), so the arc
    between them is well under a degree and nlerp differs from slerp by less
    than the estimator's own noise.
    """

    def __init__(self, size: int = 256):
        self._n = int(size)
        self._t = np.zeros(self._n, dtype=np.float64)
        self._p = np.zeros((self._n, 3), dtype=np.float64)
        self._q = np.zeros((self._n, 4), dtype=np.float64)   # x, y, z, w
        self._w = 0                     # total writes, monotone

    def push(self, t: float, xyz, quat) -> None:
        i = self._w % self._n
        self._t[i] = float(t)
        self._p[i] = np.asarray(xyz, dtype=np.float64)
        q = np.asarray(quat, dtype=np.float64)
        nq = float(np.linalg.norm(q))
        self._q[i] = q / nq if nq > 0.0 else np.array([0.0, 0.0, 0.0, 1.0])
        self._w += 1                    # published last, same as PoseBuffer

    def __len__(self) -> int:
        return min(self._w, self._n)

    def since(self, cursor: int) -> Tuple[int, List[Tuple[float, ...]]]:
        """Every sample written since `cursor`, oldest first, plus the new
        cursor. For the RECORDER, so a session carries the pose stream at
        POSE RATE rather than one interpolated sample per frame.

        WHY THIS EXISTS. `at()` answers "where was the robot at this
        shutter", which is the question the live path has. An offline
        reconstruction has a different one - "where was the robot at
        `shutter + FAST-LIO's lag`" - and it cannot be answered from a
        recording that kept only the first. HANDOFF_ROOMS.md 2 measures the
        lead correction at +0.69 dB and records it as a LOWER BOUND precisely
        because the measurement had to interpolate across 0.85 s gaps between
        per-frame samples. This is what makes it exact.

        DRAINED FROM THE CAMERA THREAD, never written from the control
        thread. The ring holds 256 samples, which is 6.4 s at the measured
        39-41 Hz odom rate (CLAUDE.md 23.4), so a drain interval anywhere
        under that loses nothing; the recorder drains on every frame it
        writes, at 2 Hz and up. `dropped` in the caller counts the case
        anyway rather than trusting the arithmetic, because a stalled camera
        thread is exactly when this would silently lose samples.

        A cursor from BEFORE the ring wrapped returns only what survives, and
        the count of what it could not return is the caller's to log. Never
        raises and never blocks: it is a snapshot of a lock-free ring, and a
        torn read costs at worst one duplicated or one missing sample, which
        an offline pass sorting by time absorbs.
        """
        w = self._w                     # read once; the writer may advance
        if cursor >= w:
            return w, []
        first = max(cursor, w - self._n)     # what still exists in the ring
        out: List[Tuple[float, ...]] = []
        for k in range(first, w):
            i = k % self._n
            q = self._q[i]
            out.append((float(self._t[i]),
                        float(self._p[i][0]), float(self._p[i][1]),
                        float(self._p[i][2]),
                        float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        return w, out

    def at(self, t: float, max_gap_s: float = MAX_POSE_GAP_S):
        """(x, y, z, qx, qy, qz, qw) at `t`, or None if `t` cannot be
        bracketed. Never a nearest-neighbour fallback, for `PoseBuffer.at`'s
        reason: a recording is worth less than a recording that is wrong."""
        n = len(self)
        if n < 2:
            return None
        w = self._w
        if w <= self._n:
            ts = self._t[:w]
            off = 0
        else:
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
        p = self._p[r0] + (self._p[r1] - self._p[r0]) * a
        q0 = self._q[r0]
        q1 = self._q[r1]
        # ALIGN THE SIGN FIRST. See the class docstring: without this a sign
        # flip between two samples interpolates the long way round.
        if float(q0 @ q1) < 0.0:
            q1 = -q1
        q = q0 + (q1 - q0) * a
        nq = float(np.linalg.norm(q))
        if nq < 1e-9:
            return None                 # two exactly opposite orientations
        q = q / nq
        return (float(p[0]), float(p[1]), float(p[2]),
                float(q[0]), float(q[1]), float(q[2]), float(q[3]))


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
                 capture=None,
                 poses6: Optional["Pose6Buffer"] = None,
                 floor_source: Optional[Callable[[], Optional[Sequence[float]]]] = None,
                 frame_tap: Optional[Callable[[Any], None]] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.cloud = cloud
        # Handed EVERY frame, on this thread, before any rate gate. It is the
        # digital twin's QR reader (twin_qr.QrFrameTap.offer), which copies at
        # most a few frames a second and does its decoding on its own thread.
        # None, the default, leaves this worker byte for byte what it was.
        self.frame_tap = frame_tap
        self.tap_errors = 0
        self.poses = poses
        # Optional and read ONLY by the recorder. None under sim_server and
        # anywhere else that has no 6 DOF estimate, and a session taken there
        # says `pose6: null` per frame rather than carrying a flattened pose
        # that an offline pass would trust. See `Pose6Buffer`.
        # HOW the frames are taken. Only a directly attached camera can act on
        # it; on the network path the camera is on the other machine and the
        # setting belongs to pi_camera_node there.
        self.capture = capture
        self.poses6 = poses6
        # THE DATUM FOR pose6's z, and without it that z cannot be used at
        # all. `pose6_levelled` is on FAST-LIO's own origin, while the cloud,
        # `CameraMount.base_z_m` and the whole live fusion are on a floor that
        # `floor_plane.FloorPlane` REFITS EVERY SCAN (CLAUDE.md 12.2) and that
        # nothing recorded. So a recorded z of 0.31 m meant nothing offline:
        # it is 0.31 above an origin whose height above the floor is unknown
        # and drifting. This returns the current plane (a, b, c) so an offline
        # pass can level the session itself, which is strictly more than a
        # single height would give - it recovers a sloped or ramped floor too.
        # Sampled at RECORD time rather than at the shutter, which is right
        # because the plane is an EMA over scans and moves in seconds, not in
        # the 20 ms a frame is old.
        self.floor_source = floor_source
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
        # Frames the COLOUR gate refused and the RECORDER took. Not a
        # fault: see MAX_RECORD_POSE_GAP_S.
        self.wide_gap = 0
        # How far `poses6` has been drained into the recorder.
        self._pose_cursor = 0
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
        self._sub = open_source(self.endpoint, keep_raw=keep,
                                capture=self.capture)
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
        tap = self.frame_tap
        if tap is not None:
            # `offer` promises never to raise. The try is here anyway, so a
            # bug in the twin can only ever cost the twin and never the
            # colour cloud or the recording.
            try:
                tap(frame)
            except Exception:
                self.tap_errors += 1

        want_record = (self.recorder is not None and self.recorder.want())
        now = time.monotonic()
        due = self.min_period <= 0.0 or (now - self._t_last_fuse) >= self.min_period
        if not due and not want_record:
            self.skipped_rate += 1
            return

        pose, age_s, t_node = self._pose_for(frame)
        self.last_age_s = age_s

        # THE TWO CONSUMERS ARE ASKED SEPARATELY, because they are buying
        # different things at different prices. See `MAX_RECORD_POSE_GAP_S`:
        # a colour placed across a wide gap is permanent, a frame recorded
        # across one is revisable offline against the pose track written
        # beside it - and refusing it throws the frame away for good.
        #
        # When nothing is recording this reduces to the old single gate and
        # the fused path is byte for byte what it was.
        pose_rec = pose
        if want_record and pose_rec is None:
            # No yaw budget on the RECORD path: see `PoseBuffer.at`. A frame
            # taken mid-turn is refused for colour and kept on disk.
            pose_rec = self.poses.at(t_node, MAX_RECORD_POSE_GAP_S,
                                     max_yaw_rad=float("inf"))

        if pose is None and pose_rec is None:
            # A FRAME THAT CANNOT BE PLACED BY EITHER IS NOT RECORDED, and
            # that is a decision rather than a consequence of the ordering.
            # The DGX pass reconstructs against the LiDAR cloud, which is
            # itself pose-referenced, so a frame with no pose contributes
            # nothing to it without a full offline SLAM that is not what this
            # recording is for. It also bounds the pathological case:
            # CLAUDE.md 21.3 records a drive that was 72% `watchdog_odom`,
            # and an estimator that dies for an hour would otherwise fill the
            # disk with frames nothing can ever use.
            #
            # `no_pose` climbing while `frames` climbs is therefore the exact
            # signature of "the estimator is down, or the two machines
            # disagree about the clock", and the console says so in those
            # words rather than leaving it as a silence.
            self.no_pose += 1
            return

        if pose is None:
            # Recorded but not coloured. Counted separately so a session can
            # say which gate it was living on rather than leaving the
            # difference between 4,687 frames and 491 as a silence - which
            # is how the 89.5% went unnoticed for a month.
            self.wide_gap += 1

        if due and pose is not None:
            self._t_last_fuse = now
            self._fuse(frame, pose)
        if want_record and pose_rec is not None:
            self._record(frame, pose_rec, age_s, t_node)
            self._drain_poses()

    def _drain_poses(self) -> None:
        """Move everything the pose ring has gained into `poses.jsonl`.

        Called after a frame is written rather than on a timer, so it runs on
        the camera thread and inherits the recorder's own "never raise into
        the caller" rule. The ring holds 6.4 s at 40 Hz and the record rate is
        2 Hz and up, so the margin is at least 12x - and the shortfall is
        COUNTED rather than assumed, because a camera thread that stalls is
        exactly the case the arithmetic does not cover.
        """
        rec, buf = self.recorder, self.poses6
        if rec is None or buf is None:
            return
        try:
            cursor, rows = buf.since(self._pose_cursor)
            if not rows and cursor == self._pose_cursor:
                return
            # What the ring overwrote before this drain reached it. It is
            # zero in every ordinary run; a nonzero value means the camera
            # thread stalled for over 6 s and the session has a hole.
            dropped = (cursor - self._pose_cursor) - len(rows)
            self._pose_cursor = cursor
            rec.write_poses(rows, dropped=max(0, dropped))
        except Exception as e:                      # pragma: no cover
            self.log(f"camera: pose drain: {type(e).__name__}: {e}")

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
        # THE TANK'S OWN BODY IS IN FRAME, and it must be named rather than
        # discarded by accident. At 30 deg of tilt 35.6% of the pixels are
        # tank (self_mask's measured table), and every body surface sits at
        # 0.18 to 0.46 m, which is INSIDE MIN_RANGE_M 0.52 - so today those
        # pixels are refused as `no_depth` for a reason that has nothing to
        # do with the tank being there. That accident also throws away real
        # floor within 0.33 m, which is the near field the tank needs when it
        # is boxed in. `self_body` is cached per (mount, pan, tilt), so this
        # is cheap to call every frame.
        p, rgb, st = fuse_frame(pts, frame.depth_m, frame.colour_bgr, intr,
                                r_cam, t_cam,
                                min_range_m=self.min_range_m,
                                max_range_m=self.max_range_m,
                                self_body=SM.self_body(self.mount, pan, tilt))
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
                    quality=RECORD_JPEG_QUALITY,
                    meta=frame.meta)
            except CL.WireError:
                self.malformed += 1
                return
        # THE FULL POSE, looked up at the SAME shutter instant as the 3 DOF
        # one beside it, so an offline pass can check the two agree in the
        # plane rather than having to trust that they were sampled together.
        # None when no 6 DOF estimate exists, and written as null rather than
        # silently omitted: a missing key and a key that is absent for a
        # reason read identically to a reader, and only one of them is a fault
        # (CLAUDE.md 17.3 - a log that cannot say what contract it ran under).
        floor = None
        if self.floor_source is not None:
            try:
                got = self.floor_source()
                if got is not None:
                    floor = [round(float(v), 6) for v in got]
            except Exception:
                # A recorder must never take the camera thread down over a
                # datum it can do without: the frame is still worth keeping
                # and the row says `floor_plane: null`.
                floor = None

        p6 = None
        if self.poses6 is not None:
            # The RECORDER's gate, the same one that let this frame through
            # above. Leaving this at the colour gate would record the frame
            # and then write `pose6_levelled: null` into it, which
            # `session_to_colmap.pose_frames` refuses - so the frame would be
            # kept on disk and be unusable, the worst of both.
            got6 = self.poses6.at(t_node, MAX_RECORD_POSE_GAP_S)
            if got6 is not None:
                p6 = [round(v, 6) for v in got6]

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
            # (x, y, z, qx, qy, qz, qw), levelled. IT IS A MIXED PAIR AND THE
            # NAME CANNOT SAY SO, so read this: the POSITION is the SENSOR's
            # (FAST-LIO's own, levelled, nothing composed onto it) and the
            # ORIENTATION is the CHASSIS's. That is not an oversight, it is
            # exactly the pair `_odom` computes and the pair the driving
            # stack has been validated on - `pose_xy_yaw` above is this same
            # orientation's yaw and this same position minus the lidar offset,
            # so the two rows agree in the plane BY CONSTRUCTION rather than
            # by having been sampled at the same moment and hoped about.
            # THE YAW ALIGNMENT IS ALREADY IN THE QUATERNION, so an offline
            # pass must NOT apply `tank_yaw_align.json` again. Read
            # `Ros2SourceV2._odom` for why it has to be: without it this
            # field sat 5.33 deg from `pose_xy_yaw` in the same row.
            # Offline, and the Rz(-yaw_off) IS REQUIRED - measured, not
            # argued. `_odom` rotates the LiDAR lever arm by the UNCORRECTED
            # yaw and only then publishes `yaw + yaw_off`, so the corrected
            # quaternion has to be un-corrected again before the arm is
            # subtracted. Over 300 samples at the robot's own attitude, worst
            # disagreement with the `pose_xy_yaw` in the same row:
            #     xyz - R(quat) @ off                  5.422 mm   WRONG
            #     xyz - Rz(-yaw_off) @ R(quat) @ off   0.089 mm   right
            # The 0.089 mm residual is the arm swinging with roll and pitch,
            # which this 6 DOF form models and `_odom`'s planar one cannot.
            #     chassis_pos = xyz - Rz(-yaw_off) @ R(quat) @ lidar_offset_xyz
            # and yaw_from_matrix(R(quat)) == pose_xy_yaw[2] exactly.
            "pose6_levelled": p6,
            # (a, b, c) of the floor in the SAME frame as pose6, so
            # z_above_floor = pose6_z - (a * pose6_x + b * pose6_y + c).
            # null when no plane has been fitted yet, which is a real state
            # for the first seconds of a run rather than an error.
            "floor_plane": floor,
            # THE FRAME'S OWN METADATA, carried through rather than dropped.
            # It is where the capture side records what it knows about this
            # particular frame and cannot recompute later - the sharpness of
            # the image, whether exposure was locked, which source took it.
            # An offline pass wanting to drop blurred frames needs a number
            # measured when the frame was taken; recomputing it from a JPEG
            # measures the JPEG.
            "meta": frame.meta,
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
                "wide_gap": self.wide_gap,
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
            _, _, st = fuse_frame(pts, f.depth_m, f.colour_bgr, intr,
                                 r, t,
                                 self_body=SM.self_body(mount, pan, tilt))
            # EVERY REFUSAL BUCKET, and they must still sum to
            # `considered`. HANDOFF_ROOMS/27.8 makes this table the
            # diagnosis - "the refusal columns are the diagnosis, all of
            # them at once is an extrinsic error, `no_depth` in quantity is
            # a glossy floor" - and a bucket that is FILLED but not PRINTED
            # breaks that reading twice over: the missing voxels look like
            # they vanished, and the remaining columns stop adding up, so
            # the one table built to explain a silent camera becomes the
            # thing that needs explaining. `self` and `seethru` are here
            # because they are counted; add a column whenever a bucket is.
            line += (f"  coloured {st.coloured:6d}  occl {st.occluded:6d}  "
                     f"edge {st.depth_edge:6d}  nodepth {st.no_depth:6d}  "
                     f"off {st.off_image:6d}  self {st.self_body:6d}"
                     f"  seethru {st.see_through:6d}  "
                     f"behind {st.behind:6d}")
            _sum = (st.coloured + st.occluded + st.depth_edge + st.no_depth
                    + st.off_image + st.self_body + st.see_through
                    + st.behind)
            if _sum != st.considered:
                # Not cosmetic: it means a voxel was dropped by a path with
                # no bucket, which is exactly how a refusal becomes
                # invisible. Say so rather than printing a table that
                # quietly does not balance.
                line += (f"   [!] buckets {_sum} != considered "
                         f"{st.considered}")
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
