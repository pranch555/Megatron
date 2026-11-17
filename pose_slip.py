"""Notice when FAST-LIO's pose stops agreeing with the wheels.

THE FAILURE (drive_v3_2026-11-09_23-57-28, the first armed drive on the
Mid-360 and the retrained model). For the first four minutes the pose agreed
with the encoders in every one-second window. Then it degraded, and from
455 s it never agreed again. The clearest stretch is 466.0 to 469.5 s: both
tracks STOPPED, and the pose slid a smooth 1.25 m at about 0.35 m/s in one
direction. Through a pivot in the middle of it the heading followed the
tracks exactly (-58 deg against the wheels' -1.3 rad/s) while the position
kept sliding, so the AMR was on the floor and turning. That is an estimator
coasting on a wrong velocity, not a person carrying the tank.

What it did to the drive is the part that matters. Everything the LiDAR saw
after that was painted where the pose said it was, so real walls landed on
open floor: the goal at (0.20, -4.06) turned into "that spot is inside an
obstacle" at 468.3 s, the same second the pose was sliding, the route was
lost for 54-60% of the last two legs, and the 3-D map grew 110k -> 136k
voxels while the AMR stayed in a 2 x 3 m patch. The operator saw it as
"phantom objects" and "the IMU drifting". It is one fault.

It is not new. Replayed through this class, the L2 drives show the same
shape where the old divergence check also latched (2026-09-02 at 1324 s,
2026-09-03 at 429 s: tracks stopped, pose sliding 2 m at 0.3 m/s).

WHY THE WHEELS. Nothing else on the AMR measures motion independently of
FAST-LIO. safety.feed_pose already catches a pose that TELEPORTS (0.30 m in
one sample) or flies (1.2 m/s for three samples). The 11-09 slide did
neither: 0.35 m/s is a speed the tank can really do, in steps of 3.5 cm.
Only the tracks knew it was not driving.

WHAT IS COMPARED. On every new pose: how far the pose moved over the last
WINDOW_S, against how far the tracks rolled over the same interval, shifted
by LAG_S because the pose is older than the encoder reading. Net pose
displacement cannot exceed the distance the tracks rolled, so the excess is
unexplained motion. Heading is NOT compared: on 11-09 the heading tracked
the wheels at 0.96x throughout, and on the L2 drives a heading test fired
mostly on loop stalls, never on a failure position missed.

WHY ACCUMULATED METRES AND NOT A SINGLE SAMPLE OR A DURATION. CLAUDE.md
15.8: a test that latched on one sample fired 14 times in two drives on a
healthy estimator, and the honest disagreements here are real: FAST-LIO
trails while accelerating and unwinds 5-8 cm after a stop (16.1), and on
every L2 drive it briefly overstated motion (2026-08-24 at 315 s it read
0.49 m/s against the encoders' 0.23, and recovered). What smears the map is
how FAR the pose has gone wrong, so that is what is measured: while the
per-window excess stays over XY_TOL_M, it is integrated over time, and the
watch speaks when the integral reaches ACC_M. Measured over 56 logs, AUTO
only (tests/test_pose_slip.py replays the ones that are in the repo):

    drives that went fine, worst run     0.37 - 0.66 m
    estimator failures, worst run        1.08 - 3.38 m
    2026-11-09 Mid-360                   0.99 m at 347 s, 2.16 m at 465 s

A duration threshold separated them worse: healthy runs reached 2.8 s and
the shortest failure ran 3.4 s.

NOT A DIAGNOSIS. It says the pose and the wheels disagree, not why. Lifting
or pushing the AMR by hand trips it too, and its reason says so. The control
node acts on it only while the policy is driving; under a human it warns.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple

# --- tuning, measured: see the module docstring and tests/test_pose_slip.py --

WINDOW_S = 1.0     # s of pose motion compared at a time
LAG_S = 0.05       # s the pose trails the encoder speed. Measured lead of
                   # the pose-differenced yaw rate over obs 14 on 11-09:
                   # 30-66 ms (analyse_drive.py section 4).
XY_TOL_M = 0.12    # m per WINDOW_S of excess that is still honest: the
                   # 5-8 cm lag unwind after a stop (16.1) plus a few cm of
                   # pivot swing from a centre offset a cm or two off.
ACC_M = 0.80       # m of accumulated unexplained motion before it speaks.
                   # Between the worst healthy run (0.66) and the mildest
                   # failure (0.99, 11-09 at 347 s).
MAX_GAP_S = 0.5    # s between poses or wheel samples before a run resets


@dataclass
class SlipVerdict:
    """What the watch saw on the pose that tripped it."""

    t: float
    accumulated_m: float
    held_s: float
    pose_m: float
    wheels_m: float

    def reason(self) -> str:
        return (f"FAST-LIO's pose has moved {self.accumulated_m:.2f} m more "
                f"than the tracks rolled over the last {self.held_s:.1f} s "
                f"(last second: pose {self.pose_m:.2f} m, tracks "
                f"{self.wheels_m:.2f} m). If the AMR was lifted or pushed by "
                f"hand, that is why; otherwise restart FAST-LIO before "
                f"driving again.")


@dataclass
class PoseSlipWatch:
    """Rolling pose-against-encoders agreement test.

    feed_wheels() once per control step, feed_pose() once per NEW pose.
    Both timestamps must be on the same clock (CLAUDE.md 15.4, 20.23).
    """

    window_s: float = WINDOW_S
    lag_s: float = LAG_S
    xy_tol_m: float = XY_TOL_M
    acc_m: float = ACC_M
    max_gap_s: float = MAX_GAP_S

    # (t, cumulative |distance| rolled, measured)
    _wheels: Deque[Tuple[float, float, bool]] = field(
        default_factory=lambda: deque(maxlen=600))
    # (t, x, y)
    _poses: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=200))
    _run_t0: Optional[float] = None
    _run_acc: float = 0.0
    _run_spoke: bool = False
    last: Optional[SlipVerdict] = None
    excess_m: float = 0.0          # the newest window's excess, for display
    worst_acc_m: float = 0.0       # the largest run so far, for the log

    @property
    def accumulated_m(self) -> float:
        """Unexplained motion in the current run, 0 when there is none."""
        return self._run_acc

    def reset(self) -> None:
        self._wheels.clear()
        self._poses.clear()
        self._end_run()
        self.last = None
        self.excess_m = 0.0

    def _end_run(self) -> None:
        self._run_t0 = None
        self._run_acc = 0.0
        self._run_spoke = False

    # -- inputs ---------------------------------------------------------------

    def feed_wheels(self, t: float, v: float, measured: bool = True) -> None:
        """One control step of encoder forward speed, m/s.

        `measured` False means the speed came from the command model, not
        the encoders, and a window containing it is not judged: comparing
        the pose against the AMR's own intention proves nothing.
        """
        if self._wheels:
            t0, d0, _ = self._wheels[-1]
            dt = t - t0
            if dt <= 0.0:
                return
            if dt > self.max_gap_s:
                self._wheels.clear()
                self._end_run()
                self._wheels.append((t, 0.0, measured))
                return
            self._wheels.append((t, d0 + abs(v) * dt, measured))
        else:
            self._wheels.append((t, 0.0, measured))

    def feed_pose(self, t: float, x: float, y: float) -> Optional[SlipVerdict]:
        """One NEW pose. Returns a verdict once per run, on the pose whose
        accumulated unexplained motion first reaches ACC_M."""
        prev_t = None
        if self._poses:
            prev_t = self._poses[-1][0]
            if t <= prev_t:
                return None
            if t - prev_t > self.max_gap_s:
                self._poses.clear()
                self._end_run()
                prev_t = None
        self._poses.append((t, x, y))

        old = self._pose_at(t - self.window_s)
        if old is None:
            return None
        roll = self._rolled(old[0] - self.lag_s, t - self.lag_s)
        if roll is None:
            self._end_run()
            return None
        moved = math.hypot(x - old[1], y - old[2])
        ex = moved - roll
        self.excess_m = ex
        if ex <= self.xy_tol_m:
            self._end_run()
            return None
        if self._run_t0 is None:
            self._run_t0 = t
        # `ex` is metres per WINDOW_S, a rate; integrating it over the time
        # this pose covers gives metres of unexplained motion.
        step = min(t - prev_t, self.max_gap_s) if prev_t is not None else 0.0
        self._run_acc += ex * step / self.window_s
        self.worst_acc_m = max(self.worst_acc_m, self._run_acc)
        if self._run_spoke or self._run_acc < self.acc_m:
            return None
        self._run_spoke = True
        self.last = SlipVerdict(t=t, accumulated_m=self._run_acc,
                                held_s=t - self._run_t0, pose_m=moved,
                                wheels_m=roll)
        return self.last

    # -- internals ------------------------------------------------------------

    def _pose_at(self, t: float):
        """The newest pose at or before t, if it is close to t."""
        best = None
        for p in self._poses:
            if p[0] <= t:
                best = p
            else:
                break
        if best is None or t - best[0] > self.max_gap_s:
            return None
        return best

    def _rolled(self, a: float, b: float) -> Optional[float]:
        """Distance the tracks rolled between a and b, or None.

        None when the history does not cover the interval, or any sample in
        it came from the command model rather than the encoders.
        """
        ws = self._wheels
        if not ws or ws[0][0] > a or ws[-1][0] < b - self.max_gap_s:
            return None
        lo = hi = None
        for s in ws:
            if s[0] <= a:
                lo = s
            if s[0] <= b:
                hi = s
            if a < s[0] <= b and not s[2]:
                return None
        if lo is None or hi is None:
            return None
        return hi[1] - lo[1]


__all__ = ["PoseSlipWatch", "SlipVerdict", "WINDOW_S", "LAG_S", "XY_TOL_M",
           "ACC_M"]
