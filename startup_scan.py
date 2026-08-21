"""startup_scan.py - rotate in place to map the room before driving.

RETRAIN_PLAN B.2, built 2026-08-18. A slow pivot in place before the first
drive command, so the occupancy grid holds a full picture of the room instead
of the forward wedge. Measured on the real robot, a stationary tank fills
9/16 ray sectors; a full pivot fills 70-94%. The grid also needs its cold
start (COLD_START_S 5.54 s), so completion requires BOTH a full rotation AND
a coverage target, whichever comes later, bounded by a timeout.

Throttle sanity at the 0.30 default with max_wheel 8.18 rad/s:

    wheel speed  0.30 x 8.18            = 2.45 rad/s per side
    yaw rate     0.2583 x (2.45 + 2.45) = 1.27 rad/s
    full turn    2 pi / 1.27            = 5.0 s
    two turns    (the default)          = 10 s, ~120 scans at 12 Hz

Two turns, not one, because the point of the pivot is DENSITY: every grid
cell only crosses the occupied threshold after enough hits, and the low
channel in particular needs repeated samples on a 33-70 mm object. The
first turn maps the room; the second hardens it.

1.27 rad/s is under the ~2 rad/s FAST-LIO divergence limit B.2 warns about.
Do not raise the throttle past ~0.45 without watching for divergence.

Pivoting in place is safe by construction: the chassis sweeps only its own
circumradius (0.1797 m), and the safety layer lets pure pivots through even
when the forward arc is blocked (safety.py, "BLOCKED IS NOT A FULL STOP").

Pure python, no ROS, no torch, so the whole state machine is unit-testable:
tests/test_startup_scan.py.
"""

from __future__ import annotations

import math


class PivotScan:
    """State machine for the startup pivot. Feed it yaw, time and coverage.

    Usage in a control loop, once per step while not done:

        scan.update(yaw, time.monotonic(), grid.coverage((x, y), yaw))
        wl, wr = scan.wheels()          # (0, 0) once done

    done  requires rotation >= turns full turns AND coverage >= target,
          or the timeout, whichever comes first. The timeout case sets
          .timed_out so the caller can log that the map may be thin.
    """

    def __init__(self,
                 max_wheel_radps: float,
                 throttle: float = 0.30,
                 turns: float = 2.0,
                 coverage_target: float = 0.70,
                 max_seconds: float = 25.0,
                 ccw: bool = True):
        if not 0.05 <= throttle <= 1.0:
            raise ValueError(f"throttle {throttle} outside [0.05, 1.0]")
        if turns <= 0.0 or max_seconds <= 0.0:
            raise ValueError("turns and max_seconds must be positive")
        self.wheel = float(throttle) * float(max_wheel_radps)
        self.turns = float(turns)
        self.coverage_target = float(coverage_target)
        self.max_seconds = float(max_seconds)
        self.ccw = bool(ccw)

        self.rotation = 0.0          # accumulated |yaw|, radians, unwrapped
        self.coverage = 0.0
        self.done = False
        self.timed_out = False
        self._t0 = None
        self._prev_yaw = None

    # -- commands ------------------------------------------------------------

    def wheels(self) -> tuple:
        """(wl, wr) in rad/s. CCW pivot: left track back, right forward."""
        if self.done:
            return 0.0, 0.0
        s = 1.0 if self.ccw else -1.0
        return -self.wheel * s, self.wheel * s

    # -- progress ------------------------------------------------------------

    def update(self, yaw: float, now: float, coverage: float) -> bool:
        """Advance the state machine. Returns True once the scan is done."""
        if self.done:
            return True
        if self._t0 is None:
            self._t0 = now
            self._prev_yaw = yaw
            return False
        # wrapped yaw delta, so a crossing of +-pi does not read as 2 pi
        d = math.atan2(math.sin(yaw - self._prev_yaw),
                       math.cos(yaw - self._prev_yaw))
        self.rotation += abs(d)
        self._prev_yaw = yaw
        self.coverage = float(coverage)

        if now - self._t0 >= self.max_seconds:
            self.done = True
            self.timed_out = True
        elif (self.rotation >= self.turns * 2.0 * math.pi
              and self.coverage >= self.coverage_target):
            self.done = True
        return self.done

    @property
    def elapsed_hint(self) -> str:
        return (f"rot {math.degrees(self.rotation):5.0f} deg  "
                f"cov {self.coverage:.2f}/{self.coverage_target:.2f}")


__all__ = ["PivotScan"]
