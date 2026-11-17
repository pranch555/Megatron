"""Safety layer sitting between TankPolicy and the motors.

The trained policy is the primary obstacle avoider. This layer is a backstop
for the failure modes the policy structurally cannot handle: stale sensors, a
human hitting the kill switch, and obstacles the policy drove into anyway
(including ones LiDAR cannot see, like glass).

Order of precedence, highest first:
  1. estop        - latched, cleared only by an explicit clear_estop()
  2. watchdog     - odom or scan data older than the allowed age
  3. blocked      - something inside the stop distance in the forward arc
  4. speed cap    - proportional scaling down to the configured ceiling

BLOCKED IS NOT A FULL STOP, ON PURPOSE
--------------------------------------
Zeroing both wheels when an obstacle is close deadlocks the robot: the
navigator has no reverse gear (v_cmd is 0..0.5 m/s by construction), so a tank
stopped nose-to-wall can never earn its way out. Instead the layer decomposes
the command into a common forward part and a differential turn part, zeroes
only the forward part, and lets the turn through. The robot pivots in place
until the forward arc clears, then resumes. Spinning in place is safe because
the footprint is a circle of ROBOT_RADIUS about the origin.

The speed cap scales both wheels by a common factor rather than clipping each
independently, so the commanded turn radius is preserved. Independent clipping
would silently straighten out turns near the cap, which is exactly when the
robot is moving fastest.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

# Rays within +-45 degrees of straight ahead (16 rays, 22.5 deg apart).
FORWARD_ARC = (0, 1, 2, 14, 15)

STATE_OK = "ok"
STATE_ESTOP = "estop"
STATE_WATCHDOG_ODOM = "watchdog_odom"
STATE_WATCHDOG_SCAN = "watchdog_scan"
STATE_BLOCKED = "blocked"
STATE_CAPPED = "capped"
STATE_NO_GOAL = "no_goal"
STATE_DIVERGED = "diverged"


@dataclass
class SafetyConfig:
    # m. Was 0.25, "ROBOT_RADIUS 0.18 plus a 7 cm margin", which priced the
    # footprint and forgot the coast. The chassis takes 0.132 to 0.205 m to
    # stop after the command goes to zero (net displacement, 3 runs
    # 2026-08-21), so 0.25 left 45 mm at the worst measured stop. 0.30 leaves
    # 95 mm. Still inside SENSOR_DEAD_ZONE_M 0.36, so this fires on remembered
    # map cells either way and the semantics do not change.
    stop_distance: float = 0.30
    forward_arc: tuple = FORWARD_ARC
    # 8.18 = tank_api.WHEEL_CEILING_RADPS, the top of the board's LINEAR
    # command region. Above it motor_bridge clips each wheel independently,
    # which straightens out turns exactly when the tank is moving fastest
    # (CLAUDE.md 11.5) - so a permissive default here is not "no cap", it is
    # a cap that destroys steering.
    #
    # This was 18.0, commented "lower this hard for the first drives", a
    # bring-up note rather than a designed value: 18.0 is more than twice
    # WHEEL_MAX_RADPS_SAT 8.68, so it never fired at all. It was harmless in
    # practice ONLY because control_node_v3 passes RuntimeConfig's 8.18 in
    # and rewrites it every step - the same shadowing that let 16.3's
    # stop_distance raise sit dead for two months (CLAUDE.md 20.7b). Any
    # caller that builds a SafetyLayer WITHOUT passing it - a test, a bench
    # script, a new entry point - got no cap at all.
    #
    # A literal rather than an import from tank_api: safety.py is deliberately
    # dependency-free. The two are pinned equal by verify_fixlists 20.4.
    max_wheel_radps: float = 8.18
    # ODOM AGE. Was 0.15 s, justified as "FAST-LIO2 runs well above 50 Hz".
    # It does not. Measured over the 2026-08-21/22 drive logs, the interval
    # between DISTINCT poses is median 80.1 ms - 12.5 Hz, matching the L2's
    # own cloud rate - with p90 100-168 ms and a maximum of 410 ms.
    #
    # So the old threshold sat below the p90 of the normal publish interval
    # and fired constantly on a perfectly healthy estimator. Measured
    # consequence, `state == "watchdog_odom"` with both wheels zeroed:
    # 660 steps in one drive, 105 in another, and 800 of 4582 - 17.5% - in
    # a third. That is not a watchdog, it is a stutter, and it is the same
    # failure shape as CLAUDE.md 15.8: a threshold set from a BELIEVED rate
    # rather than a measured one.
    #
    # 0.45 s is three median publish intervals and sits above the measured
    # maximum gap of 0.41 s, so a healthy estimator never trips it, while a
    # genuinely dead one is caught in under half a second. The divergence
    # test (below) is what catches a LYING estimator; this one only has to
    # catch a SILENT one, and those two jobs want different numbers.
    odom_max_age: float = 0.45       # s; measured median gap 80 ms, max 410
    scan_max_age: float = 0.50       # s, extractor runs at ~10 Hz
    # False ONLY when no LiDAR is running at all (--no-lidar, wheel_odom.py).
    # With a LiDAR, scans going quiet means the AMR is blind and must stop.
    # Without one there were never going to be any, and this check would hold
    # the wheels at zero forever. The forward-arc stop below goes quiet too,
    # because its rays read clear: in that mode a person is the obstacle stop.
    require_scan: bool = True
    require_goal: bool = True
    # Localisation plausibility. FAST-LIO can diverge outright - after fast
    # pivots the estimator blew up and kept publishing FRESH messages while
    # reporting a stationary tank at 9791 m, moving 600 m per sample. Age checks
    # cannot catch that: the data is recent, just invented. Any pose implying a
    # speed the tank physically cannot reach is rejected and the stop LATCHES,
    # because a diverged estimator does not recover on its own.
    max_plausible_speed: float = 1.2      # m/s; the tank tops out near 0.36
    max_plausible_jump: float = 0.30      # m between consecutive poses
    # HOW MANY CONSECUTIVE over-speed samples before the SPEED test latches.
    #
    # The jump test latches on one sample and always should: a real divergence
    # is enormous. The speed test cannot, because its `dt` is the gap between
    # message ARRIVALS, not between the measurements themselves, and that gap
    # is wildly irregular - measured over two real drives on 2026-08-21 it ran
    # from 21 ms to 410 ms around a median of 80 ms. A normal 2 to 3 cm of
    # motion reported after an unusually short gap divides out at 1.3 to
    # 2.0 m/s and trips a check meant for teleportation.
    #
    # That is not hypothetical. Over those two drives it fired 14 times, every
    # one on a tank moving 2 to 3 cm while averaging 0.085 to 0.124 m/s, and
    # each one latched and needed a human to clear the estop.
    #
    # A genuinely diverged estimator does not produce ONE bad sample, it
    # produces nothing but bad samples, so the discriminator is persistence.
    # Measured on the same two drives the longest run of consecutive
    # over-speed samples was 1, so anything above 1 removes all 14 false
    # trips. 3 is that with margin, and still latches within about a quarter
    # of a second of a real blow-up.
    max_plausible_speed_run: int = 3
    stop_persistence: int = 1        # consecutive blocked samples before acting
    log_transitions: bool = True


@dataclass
class SafetyStatus:
    state: str = STATE_OK
    wl: float = 0.0
    wl_in: float = 0.0
    wr: float = 0.0
    wr_in: float = 0.0
    min_forward_ray: float = 0.0
    reasons: list = field(default_factory=list)

    @property
    def intervened(self) -> bool:
        return self.state != STATE_OK


class SafetyLayer:
    def __init__(self, cfg: SafetyConfig | None = None, clock=time.monotonic):
        self.cfg = cfg or SafetyConfig()
        self._clock = clock
        self._estop = False
        self._last_odom = None
        self._last_scan = None
        self._last_pose = None
        self._diverged = False
        self._diverge_reason = ""
        self._fast_run = 0
        self._have_goal = not self.cfg.require_goal
        self._blocked_count = 0
        self._last_state = STATE_OK

    # -- inputs from the control loop ---------------------------------------

    def feed_odom(self, t: float | None = None) -> None:
        self._last_odom = self._clock() if t is None else t

    def feed_pose(self, x: float, y: float, t: float | None = None) -> bool:
        """Check a pose for physical plausibility. False means diverged.

        Call once per control step with the pose actually being used. Latches,
        so a single implausible sample stops the robot until clear_estop().
        """
        now = self._clock() if t is None else t
        prev = self._last_pose
        self._last_pose = (x, y, now)
        if prev is None:
            return True
        dt = now - prev[2]
        if dt <= 1e-6:
            return True
        jump = math.hypot(x - prev[0], y - prev[1])
        speed = jump / dt

        # A JUMP latches immediately, on one sample. This is the half that
        # catches the real failure: the recorded divergence reported 9791 m
        # and moved about 600 m between samples, so 0.30 m is nowhere near
        # marginal. Over the two 2026-08-21 drives the largest genuine step
        # was 8 cm, so this half has never false-fired.
        if jump > self.cfg.max_plausible_jump:
            self._fast_run = 0
            self._diverged = True
            self._diverge_reason = (
                f"pose jumped {jump:.2f} m between samples; the tank moves "
                f"{self.cfg.max_plausible_jump:.2f} m per sample at most. "
                f"Localisation has diverged - restart FAST-LIO.")
            return False

        # SPEED has to PERSIST. See max_plausible_speed_run: dt is an arrival
        # gap, so one short gap inflates an ordinary step into an impossible
        # velocity. Sustained nonsense is the signal; one sample is not.
        if speed > self.cfg.max_plausible_speed:
            self._fast_run += 1
        else:
            self._fast_run = 0
        if self._fast_run >= self.cfg.max_plausible_speed_run:
            self._diverge_reason = (
                f"pose implied {speed:.1f} m/s for {self._fast_run} "
                f"consecutive samples; the tank cannot exceed "
                f"{self.cfg.max_plausible_speed:.1f} m/s. Localisation has "
                f"diverged - restart FAST-LIO.")
            self._diverged = True
            return False
        return True

    def feed_scan(self, t: float | None = None) -> None:
        self._last_scan = self._clock() if t is None else t

    def set_goal_valid(self, valid: bool) -> None:
        self._have_goal = valid or not self.cfg.require_goal

    def estop(self) -> None:
        """Latch the emergency stop. Survives until clear_estop()."""
        self._estop = True

    def latch_diverged(self, reason: str) -> None:
        """Latch the divergence stop on evidence from outside this layer.

        pose_slip.PoseSlipWatch is the caller: a pose can disagree with the
        wheels at a speed the tank really can do, which feed_pose cannot
        see. Same latch, same clear, so the operator has one thing to read
        and one thing to clear."""
        self._diverged = True
        self._diverge_reason = reason

    @property
    def diverged(self) -> bool:
        """The pose is not to be trusted until clear_diverged()."""
        return self._diverged

    def clear_diverged(self) -> None:
        """Clear a latched divergence. Only after restarting FAST-LIO."""
        self._diverged = False
        self._diverge_reason = ""
        self._fast_run = 0
        self._last_pose = None

    def clear_estop(self) -> None:
        self._estop = False

    @property
    def estopped(self) -> bool:
        return self._estop

    # -- the gate -----------------------------------------------------------

    def filter(self, wl: float, wr: float, rays) -> SafetyStatus:
        """Gate one wheel command. Returns the command actually to be sent."""
        cfg = self.cfg
        now = self._clock()
        st = SafetyStatus(wl_in=wl, wr_in=wr)

        fwd = [float(rays[i]) for i in cfg.forward_arc] if rays is not None else []
        st.min_forward_ray = min(fwd) if fwd else float("inf")

        # 1. latched estop
        if self._estop:
            st.state = STATE_ESTOP
            st.reasons.append("estop latched")
            return self._finish(st, 0.0, 0.0)

        # 2. localisation divergence, latched
        if self._diverged:
            st.state = STATE_DIVERGED
            st.reasons.append(self._diverge_reason)
            return self._finish(st, 0.0, 0.0)

        # 3. watchdogs
        if self._last_odom is None or (now - self._last_odom) > cfg.odom_max_age:
            age = float("inf") if self._last_odom is None else now - self._last_odom
            st.state = STATE_WATCHDOG_ODOM
            st.reasons.append(f"odom age {age:.3f}s > {cfg.odom_max_age}s")
            return self._finish(st, 0.0, 0.0)
        if cfg.require_scan and (self._last_scan is None
                                 or (now - self._last_scan) > cfg.scan_max_age):
            age = float("inf") if self._last_scan is None else now - self._last_scan
            st.state = STATE_WATCHDOG_SCAN
            st.reasons.append(f"scan age {age:.3f}s > {cfg.scan_max_age}s")
            return self._finish(st, 0.0, 0.0)

        # 4. no goal
        if not self._have_goal:
            st.state = STATE_NO_GOAL
            st.reasons.append("no valid goal")
            return self._finish(st, 0.0, 0.0)

        # 5. forward arc blocked: kill forward motion, keep the pivot
        if st.min_forward_ray < cfg.stop_distance:
            self._blocked_count += 1
        else:
            self._blocked_count = 0
        if self._blocked_count >= cfg.stop_persistence:
            common = 0.5 * (wl + wr)
            turn = 0.5 * (wr - wl)
            if common > 0.0:
                wl, wr = -turn, turn      # pure pivot, forward part removed
                st.state = STATE_BLOCKED
                st.reasons.append(
                    f"forward ray {st.min_forward_ray:.2f}m < {cfg.stop_distance}m; "
                    f"forward motion removed, pivot retained"
                )

        # 5. proportional speed cap
        peak = max(abs(wl), abs(wr))
        if peak > cfg.max_wheel_radps and peak > 0.0:
            scale = cfg.max_wheel_radps / peak
            wl, wr = wl * scale, wr * scale
            if st.state == STATE_OK:
                st.state = STATE_CAPPED
            st.reasons.append(f"scaled by {scale:.3f} to the {cfg.max_wheel_radps} rad/s cap")

        return self._finish(st, wl, wr)

    def _finish(self, st: SafetyStatus, wl: float, wr: float) -> SafetyStatus:
        st.wl, st.wr = wl, wr
        if self.cfg.log_transitions and st.state != self._last_state:
            detail = "; ".join(st.reasons) if st.reasons else "clear"
            print(f"[safety] {self._last_state} -> {st.state}: {detail}")
        self._last_state = st.state
        return st
