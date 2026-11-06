"""gimbal_tracker.py - keep the camera on one person while the AMR drives.

    python3 tests/test_person_lock.py      (groups 5 to 9 are this file)

WHAT THIS IS. The vision node finds the locked person in a frame and calls
`TrackerWorker.see()` with a pixel. This file turns that into a pan and a tilt
and keeps sending them, twenty times a second, on a thread of its own:

    pixel   -> the exact ray through it, not a small-angle guess
            +  where the gimbal was pointing WHEN THE FRAME WAS TAKEN
            +  where the AMR was facing then (its yaw, from the console)
            =  the person's bearing in the ROOM
    every tick:  bearing in the room  -  where the AMR is facing NOW  =  pan

The last line is the point of the file. The AMR turning under the camera is
cancelled from the AMR's own yaw at 20 Hz, without waiting for the next vision
frame at 5 Hz, so a pivot does not swing the person out of shot while the pose
model catches up. With no console the yaw is unknown and this is plain visual
servoing: it still follows, it just lags a turning AMR by a frame or two.

-- THE GIMBAL'S ANGLE AT THE SHUTTER, NOT NOW --------------------------------

A frame is processed about 0.2 s after it was taken and the servo moves up to
280 deg/s, so "where is the gimbal now" can be 50 degrees from where it was
when the person was photographed. The angle used is the one from the history
at the frame's capture time. CLAUDE.md 28.4 is what getting this wrong looks
like: integrating from a lagging read-back made the learned aim a staircase.

-- HOLDING STILL ON PURPOSE ----------------------------------------------------

A person giving signs moves their arms, and the shoulder line under them
moves a few pixels with every gesture. Chasing that makes the camera twitch,
which blurs the very frames the signs are read from, and the servo cannot
place itself better than its 1.96 deg settle band anyway (measured,
tank_gimbal_calib.json). So the estimate is FROZEN once it is within
`SETTLE_IN_DEG` and only moves again past `SETTLE_OUT_DEG`. The AMR's own
rotation is compensated regardless, because it does not pass through the
estimate.

-- WHAT IS MEASURED AND WHAT IS NOT ------------------------------------------

    measured   gimbal command-to-motion lag 0.17 s, pan 280 / tilt 164 deg/s,
               settle band 1.96 deg, feedback 18 Hz (2026-09-07, the calib file)
    ASSUMED    how stale the console's yaw is on arrival, the camera's own
               capture lag, every gain, and every number about people.

Nothing here has moved a real gimbal. See CLAUDE.md section 41.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import gimbal as GB

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_FILE = os.path.join(HERE, GB.CALIB_PATH)

# ---------------------------------------------------------------------------
# rates and lags
# ---------------------------------------------------------------------------

# How often a target is sent. The gimbal server parks the servo after 2.0 s of
# silence and warns at a quarter of that (gimbal_link.DEADMAN_S,
# DEADMAN_WARN_FRAC), so anything above 2 Hz is safe; 20 Hz is a little above
# the board's own 18 Hz feedback, which is as fresh as an angle gets.
TICK_HZ = 20.0

# Command-to-motion lag of the servo. MEASURED 0.1696 s (calib file,
# driver.latency_s) and read from there at startup; this is the fallback.
GIMBAL_LAG_S = 0.17

# How old the console's yaw is when it arrives. ASSUMED 0.10 s: FAST-LIO's
# 28 ms per scan (CLAUDE.md 39.10), plus the console's 10 Hz snapshot cadence
# (0 to 100 ms, so 50 on average), plus the network.
STREAM_LAG_S = 0.10

# How far ahead of NOW the AMR's yaw is predicted when a target is sent: the
# servo acts on a command this late, so the command must be for the heading
# the AMR will have then. The SERVO lag only. The stream's own lag is not in
# it, because `YawFeed` already stamps every sample STREAM_LAG_S earlier than
# it arrived, so the extrapolation already starts from the true moment.
# Adding it here as well counted it twice, and the closed-loop test in
# tests/test_person_lock.py group 9 caught that as a 35 deg overshoot every
# time the AMR stopped turning.
FF_LEAD_S = GIMBAL_LAG_S

# The cap on that prediction, so a yaw rate that is wrong cannot swing the
# camera far. The horizon is FF_LEAD_S plus the newest sample's age (up to
# YAW_FRESH_S), and at W_MAX (2.0 rad/s) over a normal 0.17 + 0.2 s that is
# 42 degrees; the cap sits a little under it, because past that the sample is
# older than the console usually lets one get.
YAW_FF_MAX_DEG = 35.0

# A yaw older than this is not extrapolated, only held. Five missed snapshots.
YAW_FRESH_S = 0.5

# How long before `read()` returned the frame's light was collected. ASSUMED
# 0.05 s: one and a half frame periods at 30 fps for exposure and USB.
CAPTURE_LAG_S = 0.05

# The newest gimbal angle stands in for a frame up to this much newer than it:
# about three feedback periods at 18 Hz.
ANGLE_HOLD_S = 0.15
ANGLE_MAX_GAP_S = 0.30

# ---------------------------------------------------------------------------
# the estimate
# ---------------------------------------------------------------------------

# The dead band, with hysteresis. IN is under the servo's own measured settle
# band (1.96 deg), so a settled estimate asks for nothing the servo could do.
# OUT is where a drift starts to matter: 4 degrees of an 89 degree field of
# view keeps the person well inside the frame. ASSUMED, not tuned on a person.
SETTLE_IN_DEG = 1.5
SETTLE_OUT_DEG = 4.0

# Alpha-beta gains on the bearing, per observation. ASSUMED. Alpha near 1
# trusts each frame; beta learns the person's angular rate over a few frames.
GAIN_ALPHA = 0.7
GAIN_BETA = 0.15

# A walking person (1.4 m/s) crossing at 1.5 m sweeps 53 deg/s. The rate
# estimate is capped just above that so one bad frame cannot spin the camera.
MAX_PERSON_RATE_DPS = 60.0

# The rate is used to predict at most this far past the last sighting. Past it
# a prediction is a guess and the bearing is held.
PREDICT_MAX_S = 0.6

# Slew limits on the COMMAND, below the measured servo rates (280 / 164), so
# the target moves smoothly instead of in steps the servo then executes as
# bursts. 200 deg/s still beats the AMR's fastest turn (115 deg/s at W_MAX).
SLEW_PAN_DPS = 200.0
SLEW_TILT_DPS = 120.0

# ---------------------------------------------------------------------------
# where it looks when nobody is locked, and the two signals it can give
# ---------------------------------------------------------------------------

# Home is straight ahead and a little up. ASSUMED: with the mount's 4.63 deg
# tilt zero this points the lens about 5 deg above level, so a standing
# person's face and chest are in the frame from 1.5 m to 5 m.
HOME_PAN_DEG = 0.0
HOME_TILT_DOWN_DEG = -10.0

# A NOD says "locked on", a SHAKE says "let go". The operator has no screen
# and the AMR has no speaker, so the camera itself answers. Two dips of 8
# degrees, 0.2 s per step, well inside the tilt rate.
SIGNAL_DEG = 8.0
SIGNAL_STEP_S = 0.2
NOD = (+1.0, 0.0, +1.0, 0.0)
SHAKE = (+1.0, -1.0, +1.0, 0.0)

# Searching: hold where the person was for SEARCH_AFTER_S, then sweep gently
# either side of it. 25 deg amplitude over 6 s peaks at 26 deg/s, slow enough
# that the frames taken mid-sweep are sharp enough to find a face in.
SEARCH_AFTER_S = 2.0
SEARCH_AMPL_DEG = 25.0
SEARCH_PERIOD_S = 6.0

M_HOME = "home"
M_TRACK = "track"
M_SEARCH = "search"

F_ODOM = "odom"
F_TANK = "tank"


def measured_gimbal_lag_s(path: str = CALIB_FILE) -> float:
    """The servo's command-to-motion lag from the bench file, or the fallback.
    Never raises: a missing file is the fallback, not an error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = float(json.load(f)["driver"]["latency_s"])
        return v if 0.0 < v < 2.0 else GIMBAL_LAG_S
    except (OSError, ValueError, KeyError, TypeError):
        return GIMBAL_LAG_S


def wrap180(a: float) -> float:
    """An angle in degrees brought into (-180, 180]."""
    a = math.fmod(float(a) + 180.0, 360.0)
    if a <= 0.0:
        a += 360.0
    return a - 180.0


# ---------------------------------------------------------------------------
# the camera's geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lens:
    """Pinhole intrinsics of the frame the pixel came from."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def nominal(cls, width: int, height: int,
                hfov_deg: float = 88.97) -> "Lens":
        """A lens from a frame size and a field of view, square pixels.

        88.97 is the D455's measured depth HFOV (gesture_vocab
        NOMINAL_HFOV_DEG). For a webcam it is only roughly right, and a wrong
        focal length scales the first correction, which the loop then finishes.
        """
        fx = (float(width) / 2.0) / math.tan(math.radians(float(hfov_deg)) / 2.0)
        return cls(fx=fx, fy=fx, cx=float(width) / 2.0, cy=float(height) / 2.0)


def pixel_to_gimbal(u: float, v: float, lens: Lens, pan_deg: float,
                    tilt_down_deg: float, tilt_zero_deg: float = GB.TILT_ZERO_DEG
                    ) -> Tuple[float, float]:
    """The (pan_left_deg, tilt_down_deg) that puts pixel (u, v) on the
    camera's optical axis, given where the gimbal was when the frame was
    taken. Exact for a camera whose optical centre sits on the tilt axis.

    THE RAY, IN THE GIMBAL'S PAN FRAME (x forward, y left, z up), with the
    lens tilted down by t = tilt_down + tilt_zero:

        forward  ( cos t, 0, -sin t)
        right    (     0,-1,      0)
        down     (-sin t, 0, -cos t)

        ray = a * right + b * down + forward,  a = (u - cx) / fx,
                                               b = (v - cy) / fy
            = (cos t - b sin t,  -a,  -sin t - b cos t)

    The pan correction is that ray's azimuth and the new tilt is its
    depression. Small-angle `atan(pixel / f)` is the same thing at t = 0 and
    is 15 percent wrong in pan at 30 degrees of tilt, which is why this is
    written out. `tilt_zero` is the lens pointing below the gimbal's own zero
    (4.63 deg, measured), and it comes off again at the end, so the answer is
    in the gimbal's units.

    The camera's 3.8 deg of roll (CLAUDE.md 28.6) is not modelled: it couples
    a horizontal offset into a small vertical one, which the next frame
    corrects.
    """
    t = math.radians(float(tilt_down_deg) + float(tilt_zero_deg))
    a = (float(u) - lens.cx) / lens.fx
    b = (float(v) - lens.cy) / lens.fy
    rx = math.cos(t) - b * math.sin(t)
    ry = -a
    rz = -math.sin(t) - b * math.cos(t)
    az = math.degrees(math.atan2(ry, rx))
    dep = math.degrees(math.atan2(-rz, math.hypot(rx, ry)))
    return float(pan_deg) + az, dep - float(tilt_zero_deg)


# ---------------------------------------------------------------------------
# histories
# ---------------------------------------------------------------------------

class History:
    """(t, a, b) samples, oldest first, interpolated at a query time.

    Not thread safe: `TrackerWorker` and `YawFeed` hold a lock around every
    use.
    """

    def __init__(self, size: int = 256):
        self._d: Deque[Tuple[float, float, float]] = deque(maxlen=int(size))

    def __len__(self) -> int:
        return len(self._d)

    def push(self, t: float, a: float, b: float) -> None:
        if self._d and float(t) < self._d[-1][0]:
            return                              # a clock that stepped back
        self._d.append((float(t), float(a), float(b)))

    def last(self) -> Optional[Tuple[float, float, float]]:
        return self._d[-1] if self._d else None

    def at(self, t: float, max_gap_s: float, hold_s: float = 0.0
           ) -> Optional[Tuple[float, float]]:
        """Interpolated (a, b) at `t`, or None.

        Inside the samples: linear between the two around `t`, None if they
        are further apart than `max_gap_s`. Past the newest by up to `hold_s`:
        the newest, held. Anything else: None, never a guess.
        """
        d = self._d
        if not d:
            return None
        t = float(t)
        tn, an, bn = d[-1]
        if t >= tn:
            return (an, bn) if t - tn <= hold_s else None
        if t < d[0][0]:
            return None
        lo, hi = 0, len(d) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if d[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        t0, a0, b0 = d[lo]
        t1, a1, b1 = d[hi]
        if t1 - t0 > max_gap_s:
            return None
        w = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return a0 + (a1 - a0) * w, b0 + (b1 - b0) * w


class YawFeed:
    """The AMR's heading, from the console's own state stream, on OUR clock.

    `push` takes the yaw in RADIANS as the console publishes it, wrapped, and
    stores it UNWRAPPED in degrees, so a turn through 180 is a continuous
    number and an interpolation across it cannot go the long way round. The
    stamp is arrival time on this machine minus `stream_lag_s`: an estimate
    of when the AMR actually faced that way.

    `start()` follows the console with `twin_server.stream_console`, the same
    read-only websocket the room twin uses (CLAUDE.md 36): state frames only,
    `readonly=1`, so nothing on it can command the AMR.
    """

    def __init__(self, base: str = "", *, token: str = "",
                 clock: Callable[[], float] = time.monotonic,
                 stream_lag_s: float = STREAM_LAG_S,
                 log: Callable[[Dict[str, Any]], None] = lambda e: None):
        self.base = str(base).rstrip("/")
        self.token = str(token)
        self.clock = clock
        self.stream_lag_s = float(stream_lag_s)
        self.log = log
        self.frames = 0
        self.why = "not started"
        self._hist = History(512)
        self._w = 0.0
        self._unwrapped: Optional[float] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def push(self, t_rx: float, yaw_rad: float, w_rad_s: float = 0.0) -> None:
        y = math.degrees(float(yaw_rad))
        with self._lock:
            if self._unwrapped is None:
                self._unwrapped = y
            else:
                self._unwrapped += wrap180(y - wrap180(self._unwrapped))
            self._hist.push(float(t_rx) - self.stream_lag_s, self._unwrapped, 0.0)
            self._w = math.degrees(float(w_rad_s))
            self.frames += 1

    def fresh(self, t: float) -> bool:
        with self._lock:
            last = self._hist.last()
        return (last is not None
                and float(t) - (last[0] + self.stream_lag_s) <= YAW_FRESH_S)

    def yaw_at(self, t: float) -> Optional[float]:
        """The yaw, in unwrapped degrees, at a past time `t`. Held up to
        YAW_FRESH_S past the newest sample; None outside that."""
        with self._lock:
            got = self._hist.at(t, max_gap_s=YAW_FRESH_S, hold_s=YAW_FRESH_S)
        return None if got is None else got[0]

    def yaw_ahead(self, t: float, lead_s: float) -> Optional[float]:
        """The yaw predicted at `t + lead_s`, from the newest sample and the
        AMR's own yaw rate. Capped at YAW_FF_MAX_DEG, and NOT extrapolated at
        all once the newest sample is stale: a dead stream holds, it does not
        keep turning the camera at the last rate it reported."""
        with self._lock:
            last = self._hist.last()
            w = self._w
        if last is None:
            return None
        ts, y, _ = last
        if float(t) - (ts + self.stream_lag_s) > YAW_FRESH_S:
            return y
        ahead = (float(t) + float(lead_s)) - ts
        d = max(-YAW_FF_MAX_DEG, min(YAW_FF_MAX_DEG, w * ahead))
        return y + d

    # -- the stream --------------------------------------------------------

    def _on_state(self, snap: Dict[str, Any]) -> None:
        pose = snap.get("pose")
        if not isinstance(pose, dict) or "yaw" not in pose:
            return
        vel = snap.get("vel") if isinstance(snap.get("vel"), dict) else {}
        try:
            self.push(self.clock(), float(pose["yaw"]),
                      float(vel.get("w", 0.0) or 0.0))
        except (TypeError, ValueError):
            pass

    def _run(self) -> None:
        import twin_server as TS                     # lazy: stdlib only
        said = ""
        while not self._stop.is_set():
            why = TS.stream_console(self.base, self._on_state, self._stop,
                                    token=self.token)
            self.why = why
            if why != said and why != "stopped":
                self.log({"kind": "yaw_stream", "state": why})
                said = why
            self._stop.wait(1.0)

    def start(self) -> "YawFeed":
        if self.base and self._thread is None:
            self.why = "connecting"
            self._thread = threading.Thread(target=self._run, name="yaw-feed",
                                            daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# the tracker: pure, with time passed in
# ---------------------------------------------------------------------------

class GimbalTracker:
    """Where to point, given what has been seen and where the AMR is facing.

    `observe` takes a sighting, already turned into gimbal angles; `command`
    is called every tick and returns the (pan, tilt) to send. No clock, no
    I/O, no thread. `frame` is F_ODOM when the AMR's yaw was known for the
    sighting and F_TANK when it was not; a change of frame restarts the
    estimate rather than mixing a room bearing with a chassis one.
    """

    def __init__(self, *, pan_limits: Tuple[float, float] = (-180.0, 180.0),
                 tilt_limits: Tuple[float, float] = (-65.0, 30.0),
                 home: Tuple[float, float] = (HOME_PAN_DEG, HOME_TILT_DOWN_DEG)):
        self.pan_limits = (float(pan_limits[0]), float(pan_limits[1]))
        self.tilt_limits = (float(tilt_limits[0]), float(tilt_limits[1]))
        self.home = (float(home[0]), float(home[1]))
        self.mode = M_HOME
        self.settled = False
        self.observations = 0
        self.held = 0
        self._b: Optional[float] = None       # bearing, in `_frame`
        self._rate = 0.0
        self._tilt = self.home[1]
        self._frame = F_TANK
        self._t_obs = -math.inf
        self._t_mode = 0.0
        self._cmd: Optional[Tuple[float, float]] = None
        self._t_cmd: Optional[float] = None
        self._signal: Optional[Tuple[float, Tuple[float, ...], int]] = None

    @classmethod
    def from_gimbal(cls) -> "GimbalTracker":
        lim = GB.limits()
        return cls(pan_limits=(lim.pan_min_deg, lim.pan_max_deg),
                   tilt_limits=(lim.tilt_min_deg, lim.tilt_max_deg))

    # -- inputs ----------------------------------------------------------

    def set_mode(self, mode: str, t: float) -> None:
        if mode != self.mode:
            self.mode = mode
            self._t_mode = float(t)
        if mode == M_HOME:
            self.reset()

    def reset(self) -> None:
        self._b = None
        self._rate = 0.0
        self.settled = False

    def nod(self, t: float) -> None:
        self._signal = (float(t), NOD, 1)

    def shake(self, t: float) -> None:
        self._signal = (float(t), SHAKE, 0)

    def observe(self, t: float, pan_target: float, tilt_target: float,
                yaw_deg: float = 0.0, frame: str = F_TANK) -> None:
        """One sighting. `pan_target`/`tilt_target` are the gimbal angles that
        would have centred the person at time `t`; `yaw_deg` the AMR's heading
        then, used only in F_ODOM."""
        b_obs = float(pan_target) + (float(yaw_deg) if frame == F_ODOM else 0.0)
        tilt_obs = float(tilt_target)
        now = float(t)
        self.observations += 1
        if self._b is None or frame != self._frame:
            self._b, self._rate, self._tilt = b_obs, 0.0, tilt_obs
            self._frame, self._t_obs, self.settled = frame, now, False
            return
        dt = max(1e-3, now - self._t_obs)
        b_pred = self._b + self._rate * min(dt, PREDICT_MAX_S)
        r = wrap180(b_obs - b_pred)
        rt = tilt_obs - self._tilt
        err = max(abs(r), abs(rt))
        if self.settled and err < SETTLE_OUT_DEG:
            # Inside the dead band: hold. See the header. The rate decays so
            # a person who has stopped is not predicted to keep walking.
            self._rate *= 0.5
            self._t_obs = now
            self.held += 1
            return
        self._b = b_pred + GAIN_ALPHA * r
        self._rate = max(-MAX_PERSON_RATE_DPS, min(
            MAX_PERSON_RATE_DPS, self._rate + GAIN_BETA * r / dt))
        self._tilt += GAIN_ALPHA * rt
        self._t_obs = now
        self.settled = err < SETTLE_IN_DEG
        if self.settled:
            self._rate = 0.0

    # -- output ------------------------------------------------------------

    def target(self, t: float, yaw_now_deg: Optional[float]) -> Tuple[float, float]:
        """The unslewed target at `t`, clamped to the limits."""
        now = float(t)
        if self.mode == M_HOME or self._b is None:
            return self._clamp(*self.home)
        if self.mode == M_SEARCH:
            b = self._b
            since = now - self._t_mode
            if since > SEARCH_AFTER_S:
                b += SEARCH_AMPL_DEG * math.sin(
                    2.0 * math.pi * (since - SEARCH_AFTER_S) / SEARCH_PERIOD_S)
        else:
            b = self._b + self._rate * min(max(0.0, now - self._t_obs),
                                           PREDICT_MAX_S)
        if self._frame == F_ODOM:
            if yaw_now_deg is None:
                # The estimate is in the room's frame and the AMR's heading
                # is unknown now: hold whatever was last sent.
                return (self._cmd if self._cmd is not None
                        else self._clamp(*self.home))
            b -= float(yaw_now_deg)
        return self._clamp(wrap180(b), self._tilt)

    def command(self, t: float, yaw_now_deg: Optional[float] = None
                ) -> Tuple[float, float]:
        """What to send at `t`: the target, slew limited from the last
        command, plus the nod or shake if one is playing."""
        now = float(t)
        p_t, q_t = self.target(now, yaw_now_deg)
        if self._cmd is None or self._t_cmd is None:
            p, q = p_t, q_t
        else:
            dt = max(0.0, now - self._t_cmd)
            p = _toward(self._cmd[0], p_t, SLEW_PAN_DPS * dt)
            q = _toward(self._cmd[1], q_t, SLEW_TILT_DPS * dt)
        self._cmd, self._t_cmd = (p, q), now
        dp, dq = self._signal_offset(now)
        return self._clamp(p + dp, q + dq)

    def _signal_offset(self, t: float) -> Tuple[float, float]:
        if self._signal is None:
            return 0.0, 0.0
        t0, steps, axis = self._signal
        i = int(math.floor((t - t0) / SIGNAL_STEP_S))
        if i < 0:
            return 0.0, 0.0
        if i >= len(steps):
            self._signal = None
            return 0.0, 0.0
        off = SIGNAL_DEG * steps[i]
        return (0.0, off) if axis == 1 else (off, 0.0)

    def _clamp(self, p: float, q: float) -> Tuple[float, float]:
        return (min(max(float(p), self.pan_limits[0]), self.pan_limits[1]),
                min(max(float(q), self.tilt_limits[0]), self.tilt_limits[1]))

    def describe(self) -> Dict[str, Any]:
        return {"mode": self.mode, "frame": self._frame,
                "settled": self.settled,
                "bearing": None if self._b is None else round(self._b, 1),
                "rate_dps": round(self._rate, 1),
                "tilt": round(self._tilt, 1),
                "cmd": (None if self._cmd is None
                        else [round(self._cmd[0], 1), round(self._cmd[1], 1)])}


def _toward(a: float, b: float, step: float) -> float:
    d = b - a
    if abs(d) <= step:
        return b
    return a + math.copysign(step, d)


# ---------------------------------------------------------------------------
# the worker: the thread, the driver and the two histories
# ---------------------------------------------------------------------------

class TrackerWorker:
    """Owns the gimbal for the vision node. One thread, `TICK_HZ`.

    The vision thread calls `see`, `locked`, `searching`, `reacquired` and
    `released`; the worker's own thread calls `tick`. A lock is held around
    the histories and the tracker, never around the driver: `read` and
    `set_target(confirm=False)` return at once on both drivers
    (gimbal_driver.SerialGimbal, gimbal_link.NetworkGimbal), and holding a
    lock across I/O is how one slow call becomes everybody's stall.

    `clock` MUST BE THE VISION NODE'S CLOCK: `see(t)` is a frame time on it
    and the gimbal angle history is stamped with it. Two clocks compared is
    CLAUDE.md 15.4 and 20.23.
    """

    def __init__(self, driver: Any, *, tracker: Optional[GimbalTracker] = None,
                 yaw: Optional[YawFeed] = None, lens: Optional[Lens] = None,
                 clock: Callable[[], float] = time.monotonic,
                 tilt_zero_deg: float = GB.TILT_ZERO_DEG,
                 capture_lag_s: float = CAPTURE_LAG_S,
                 lead_s: Optional[float] = None,
                 tick_hz: float = TICK_HZ,
                 log: Callable[[Dict[str, Any]], None] = lambda e: None):
        self.driver = driver
        self.tracker = tracker or GimbalTracker.from_gimbal()
        self.yaw = yaw
        self.lens = lens
        self.clock = clock
        self.tilt_zero_deg = float(tilt_zero_deg)
        self.capture_lag_s = float(capture_lag_s)
        self.lead_s = (float(lead_s) if lead_s is not None
                       else measured_gimbal_lag_s())
        self.period = 1.0 / max(float(tick_hz), 1.0)
        self.log = log
        self.angles = History()
        self.cmds = History()
        self.ticks = 0
        self.sent = 0
        self.send_fail = 0
        self.seen = 0
        self.no_angle = 0
        self.from_cmd = 0
        self.last_read: Tuple[Optional[float], Optional[float]] = (None, None)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- the vision thread's side -----------------------------------------

    def see(self, t: float, u: float, v: float,
            shape: Tuple[int, ...]) -> bool:
        """The locked person is at pixel (u, v) in a frame read at `t`.
        False when there is no gimbal angle to tie the frame to."""
        t_cap = float(t) - self.capture_lag_s
        h, w = int(shape[0]), int(shape[1])
        lens = self.lens or Lens.nominal(w, h)
        with self._lock:
            ang = self.angles.at(t_cap, ANGLE_MAX_GAP_S, ANGLE_HOLD_S)
            if ang is None:
                # No measured angle (a link that has not reported yet): the
                # last COMMAND is a worse estimate and a usable one. Counted.
                ang = self.cmds.at(t_cap, ANGLE_MAX_GAP_S, ANGLE_HOLD_S)
                if ang is None:
                    self.no_angle += 1
                    return False
                self.from_cmd += 1
            pan_t, tilt_t = pixel_to_gimbal(u, v, lens, ang[0], ang[1],
                                            self.tilt_zero_deg)
            yaw = self.yaw.yaw_at(t_cap) if self.yaw is not None else None
            self.tracker.observe(t_cap, pan_t, tilt_t,
                                 yaw if yaw is not None else 0.0,
                                 F_ODOM if yaw is not None else F_TANK)
            self.seen += 1
        return True

    def locked(self, t: float) -> None:
        with self._lock:
            self.tracker.reset()
            self.tracker.set_mode(M_TRACK, t)
            self.tracker.nod(t)

    def searching(self, t: float) -> None:
        with self._lock:
            self.tracker.set_mode(M_SEARCH, t)

    def reacquired(self, t: float) -> None:
        with self._lock:
            self.tracker.set_mode(M_TRACK, t)

    def released(self, t: float) -> None:
        with self._lock:
            self.tracker.set_mode(M_HOME, t)
            self.tracker.shake(t)

    # -- the worker's side --------------------------------------------------

    def tick(self, now: Optional[float] = None) -> Tuple[float, float]:
        t = self.clock() if now is None else float(now)
        try:
            pan, tilt, _ = self.driver.read()
        except Exception:                             # noqa: BLE001
            pan, tilt = None, None
        with self._lock:
            self.last_read = (pan, tilt)
            if pan is not None and tilt is not None:
                self.angles.push(t, pan, tilt)
            yaw_now = (self.yaw.yaw_ahead(t, self.lead_s)
                       if self.yaw is not None else None)
            p, q = self.tracker.command(t, yaw_now)
            self.cmds.push(t, p, q)
            self.ticks += 1
        try:
            ok = bool(self.driver.set_target(p, q, confirm=False))
        except Exception:                             # noqa: BLE001
            ok = False
        if ok:
            self.sent += 1
        else:
            self.send_fail += 1
        return p, q

    def _run(self) -> None:
        # Against ABSOLUTE deadlines, so a wait that overshoots shortens the
        # next one. Measured on Windows 2026-11-06: "wait the rest of the
        # period" ran at 17.3 Hz alone for a 20 Hz target, because every wait
        # rounds up to the OS timer tick. A loop that falls a whole period
        # behind skips ahead rather than bursting to catch up.
        nxt = time.monotonic()
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as e:                    # noqa: BLE001
                self.log({"kind": "gimbal_error",
                          "why": f"{type(e).__name__}: {e}"})
            nxt += self.period
            now = time.monotonic()
            if nxt < now - self.period:
                nxt = now
            self._stop.wait(max(0.0, nxt - now))

    def start(self) -> "TrackerWorker":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run,
                                            name="gimbal-track", daemon=True)
            self._thread.start()
        return self

    def close(self, park: bool = True) -> None:
        """Stop the thread, park the camera, close the driver. Never raises."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if park:
            try:
                self.driver.park(confirm=True)
            except Exception:                         # noqa: BLE001
                pass
        try:
            self.driver.close()
        except Exception:                             # noqa: BLE001
            pass

    def status(self) -> Dict[str, Any]:
        with self._lock:
            d = self.tracker.describe()
            p, q = self.last_read
        d.update({"read": None if p is None else [round(p, 1), round(q, 1)],
                  "ticks": self.ticks, "sent": self.sent,
                  "send_fail": self.send_fail, "seen": self.seen,
                  "no_angle": self.no_angle, "from_cmd": self.from_cmd,
                  "lead_s": round(self.lead_s, 3),
                  "yaw": (None if self.yaw is None else
                          {"frames": self.yaw.frames, "stream": self.yaw.why})})
        return d


def open_gimbal(spec: str, log: Callable[[str], None] = print) -> Any:
    """A driver from `--gimbal`: tcp://host:5557 is the Pi's gimbal_server,
    anything else is a serial port on this machine. The same two forms
    run_tank.sh's --gimbal takes."""
    import gimbal_link as GL
    if GL.is_network(spec):
        return GL.NetworkGimbal(spec, log=log)
    import gimbal_driver as GDR
    return GDR.open_gimbal(spec)


__all__ = ["ANGLE_HOLD_S", "CAPTURE_LAG_S", "F_ODOM", "F_TANK", "FF_LEAD_S",
           "GIMBAL_LAG_S", "GimbalTracker", "History", "HOME_PAN_DEG",
           "HOME_TILT_DOWN_DEG", "Lens", "M_HOME", "M_SEARCH", "M_TRACK",
           "SETTLE_IN_DEG", "SETTLE_OUT_DEG", "STREAM_LAG_S", "TICK_HZ",
           "TrackerWorker", "YawFeed", "measured_gimbal_lag_s", "open_gimbal",
           "pixel_to_gimbal", "wrap180"]
