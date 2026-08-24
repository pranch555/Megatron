"""Notice that the tank has stopped getting anywhere, and get it out.

CLAUDE.md 11.8 recorded a 550-step stall in 2026-08-08 and named two
answers: a global waypoint layer, and a stuck-escape. The first was built
(`wavefront.py`) and the second never was. `control_node_v3` computes
`plan.geodesic_m` every step, logs it, and ships it to the console, and
until now NOTHING WATCHED WHETHER IT WAS FALLING - the one signal the
wavefront exists to provide was measured and then ignored.

WHY THE GEODESIC AND NOT SPEED OR POSITION. A wedged tank is rarely still.
Measured on drive_v3_2026-08-24_02-20-43, the 53 s it spent stuck at
(-2.4, +1.9): it rotated 1103 deg, net +479 - more than a full turn - inside
a 74 x 91 cm patch, with `blocked` firing on only 114 of 1450 steps. Every
cheaper detector misses that. It was moving, so a speed test says fine. It
was turning, so a yaw test says fine. It was not in contact, so a bump test
says fine. The only thing that had actually stopped happening was getting
closer to the goal THROUGH THE MAP, and that is exactly what the geodesic
measures. Euclidean distance would not do either: driving around a wall
increases it, which is the CLAUDE.md 16.11 note about why the reward uses
the geodesic in the first place.

THE ESCAPE IS DELIBERATELY TIMID, and here is the constraint that makes it
so: `safety.py` guards the FORWARD arc only, and the sensor is blind over
157.5 deg behind. So a reverse is unguarded by the safety layer AND
unobserved by the sensor. It is bounded to under the swept radius at the
policy's own minimum speed, so the worst case is a nudge at walking pace
rather than a collision, and it refuses to run at all when the rear map has
something close and VALID. Where the rear is merely unknown it goes anyway -
refusing on unknown would mean never escaping, since a rear cell returns to
unknown a few seconds after the tank stops looking at it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

# --- detection -------------------------------------------------------------

STALL_WINDOW_S = 8.0      # s without progress before it is called a stall.
                          # The wedge above ran 53 s; a legitimate slow pass
                          # through a doorway at V_MIN covers 0.15 m in 1.9 s,
                          # so 8 s is over four times the slowest honest
                          # progress and cannot fire on careful driving.
STALL_PROGRESS_M = 0.15   # geodesic fall that counts as progress. Half the
                          # 0.30 m stop distance, and 3 grid cells, so map
                          # jitter cannot manufacture it.
STALL_MIN_CMD = 0.15      # kept for callers; NOT the gate. Gating on the
                          # command is what made the first version miss the
                          # measured wedge - see StallWatch.update. The gate
                          # is `wants_to_move`, which is about the TASK, not
                          # about whether the wheels happen to be turning.


@dataclass
class StallWatch:
    """Rolling "has the geodesic fallen lately" test."""

    window_s: float = STALL_WINDOW_S
    progress_m: float = STALL_PROGRESS_M
    min_cmd: float = STALL_MIN_CMD

    _best: float = float("inf")
    _since: Optional[float] = None
    stalled: bool = False

    def reset(self) -> None:
        self._best = float("inf")
        self._since = None
        self.stalled = False

    def update(self, t: float, geodesic_m: float,
               cmd_v: float = 0.0, cmd_w: float = 0.0,
               wants_to_move: bool = True) -> bool:
        """Feed one AUTO control step. True on the step a stall begins.

        `wants_to_move` is "there is a goal and the tank has not reached it",
        NOT "the wheels are turning". That distinction is the whole test.
        Fed with the command instead, this detector MISSED THE VERY WEDGE IT
        WAS WRITTEN FOR: replayed against drive_v3_2026-08-24_02-20-43 it
        declared zero stalls across 53 s of the tank sitting in a 74 x 91 cm
        patch, because 930 of the 2288 AUTO steps were `no_goal` - the route
        kept vanishing, the command went to zero with it, and every one of
        those steps reset the clock. The longest unbroken run of "finite
        geodesic and actually driving" was 6.7 s, under the 8 s window, so
        the clock never ran out.

        A ROUTE THAT KEEPS DISAPPEARING IS THE STALL, not an excuse for one.
        It is what a map full of phantoms does to the planner, and nothing
        else in the node was watching it.
        """
        if not wants_to_move:
            self._since = None
            self.stalled = False
            return False
        finite = (geodesic_m is not None and geodesic_m == geodesic_m
                  and geodesic_m != float("inf"))
        if self._since is None:
            # Start the clock only once a route has EXISTED for this goal.
            # "It could plan and now it cannot" is a stall; "it never could"
            # is an unreachable goal, which already stops the tank and says
            # so, and which backing up blindly would not help.
            if not finite:
                return False
            self._best, self._since = geodesic_m, t
            return False
        if finite and geodesic_m <= self._best - self.progress_m:
            self._best, self._since = geodesic_m, t
            self.stalled = False
            return False
        if not self.stalled and t - self._since >= self.window_s:
            self.stalled = True
            return True
        return False


# --- escape ----------------------------------------------------------------

ESCAPE_DIST_M = 0.18      # under SWEPT_RADIUS_M 0.208, so if the rear was
                          # lying the tank ends up touching rather than
                          # driving into something.
ESCAPE_MAX_S = 4.0        # hard deadline; a reverse that has not covered the
                          # distance by now is not going to.
ESCAPE_SPEED = 0.10       # m/s, well under V_MAX 0.3096
ESCAPE_TURN_RAD = 1.05    # 60 deg of pivot after backing off, so the replan
                          # is offered a genuinely different heading
ESCAPE_TURN_W = 0.9       # rad/s during that pivot
REAR_CLEAR_M = 0.45       # a VALID rear reading closer than this cancels the
                          # reverse and the escape pivots instead


@dataclass
class Escape:
    """Back off a bounded distance, then pivot. Bounded in both."""

    dist_m: float = ESCAPE_DIST_M
    max_s: float = ESCAPE_MAX_S
    speed: float = ESCAPE_SPEED
    turn_rad: float = ESCAPE_TURN_RAD
    turn_w: float = ESCAPE_TURN_W

    active: bool = False
    phase: str = ""
    _t0: float = 0.0
    _x0: float = 0.0
    _y0: float = 0.0
    _yaw0: float = 0.0
    _sign: float = 1.0

    def begin(self, t: float, pose, rear_m: Optional[Sequence[float]] = None,
              rear_valid: Optional[Sequence[float]] = None,
              turn_sign: float = 1.0) -> None:
        self.active = True
        self._t0 = t
        self._x0, self._y0, self._yaw0 = pose
        self._sign = 1.0 if turn_sign >= 0 else -1.0
        self.phase = "back"
        if rear_m is not None and rear_valid is not None:
            for d, ok in zip(rear_m, rear_valid):
                if ok and d < REAR_CLEAR_M:
                    # something real behind: skip straight to the pivot
                    self.phase = "turn"
                    break

    def step(self, t: float, pose) -> Tuple[float, float, str]:
        """Return (v, w, phase). Sets active False when finished."""
        if not self.active:
            return 0.0, 0.0, ""
        x, y, yaw = pose
        if t - self._t0 > self.max_s:
            self.active = False
            return 0.0, 0.0, "escape_timeout"
        if self.phase == "back":
            moved = ((x - self._x0) ** 2 + (y - self._y0) ** 2) ** 0.5
            if moved >= self.dist_m:
                self.phase = "turn"
                self._yaw0 = yaw
            else:
                return -self.speed, 0.0, "escape_back"
        turned = abs(_wrap(yaw - self._yaw0))
        if turned >= self.turn_rad:
            self.active = False
            return 0.0, 0.0, "escape_done"
        return 0.0, self._sign * self.turn_w, "escape_turn"


def _wrap(a: float) -> float:
    import math
    return math.atan2(math.sin(a), math.cos(a))


__all__ = ["StallWatch", "Escape", "STALL_WINDOW_S", "STALL_PROGRESS_M",
           "STALL_MIN_CMD", "ESCAPE_DIST_M", "ESCAPE_MAX_S", "REAR_CLEAR_M"]
