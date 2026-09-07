"""The windowed comparison, and the verdict.

WHY INCREMENTS AND NOT POSES. Both estimators drift. Their absolute poses
separate forever and the separation says nothing at all about health; two
perfectly healthy instruments started at different moments would show it. What
is diagnostic is the motion over a short window: if FAST-LIO says the tank
moved 30 cm in the last two seconds and the camera says 5 cm, that is a real
disagreement no amount of accumulated offset can explain away.

WHY DISAGREEMENTS ARE ACCUMULATED AND NOT POSES. Chaining the camera's own
per-pair transforms across a window would accumulate the camera's error, which
is the thing this must not do. Instead each pair contributes a RESIDUAL - what
the camera saw minus what the LiDAR predicted - and the residuals are summed.
That matters because of how the two grow:

    camera noise      zero mean, so the sum grows as sqrt(N)
    a genuine drift   one sided, so the sum grows as N

so the signal to noise IMPROVES with window length, and a window long enough
is the whole reason this can see a drift smaller than one frame's noise.

THREE STATISTICS, AND EACH ANSWERS A DIFFERENT WAY OF BEING WRONG:

    path_gap_m   how much further the LiDAR says it went than the camera saw.
                 Frame independent, needs no orientation at all, and therefore
                 immune to a wrong mount rotation and to a yaw error. This is
                 the headline and it is the operator's own sentence: "the
                 LiDAR says 30 cm and the camera says 5".

    vec_gap_m    the length of the summed residual VECTOR in odom. Catches a
                 disagreement that preserves path length - a sideways slide, a
                 direction error from a yaw drift - which `path_gap_m` cannot
                 see.

    coherence    vec_gap / sum of |residual|. Near 1 means the residuals all
                 point the same way, which is what a drift looks like; near 0
                 means they cancel, which is what noise looks like. This is
                 reported rather than alarmed on, because it is the number
                 that says whether to believe the other two.

WHY TRANSLATION ALARMS AND ROTATION ONLY REPORTS. FAST-LIO's pose stream is
LATE - measured here at about 160 ms and independently at 126 to 174 ms across
three earlier drives (CLAUDE.md 22.9, 23.4) - and `pose_lead_s` cancels the
constant part. What survives is the part that changes, and a lag tau turns a
change in rate into a fixed error: at most W_MAX * tau = 2.0 * 0.16 = 0.32 rad,
which is 18 degrees, versus V_MAX * tau = 0.31 * 0.16 = 5 cm in translation.
No rotation threshold below 18 degrees can be safe against a hard stop out of
a full speed pivot, and 18 degrees is far too coarse to be useful. So rotation
is measured, logged and shown, and it does not raise the alarm. A yaw drift is
not missed by this: as soon as the tank translates, a wrong heading points the
LiDAR's displacement somewhere the camera does not see it, and `vec_gap_m`
picks that up.

THE STATIONARY CASE GETS ITS OWN VERDICT, because it is the one that admits no
benign explanation. If every pair in the window shows the camera essentially
still and the LiDAR claims real distance, there is no lag, no acceleration and
no calibration that produces it. It is also the case that actually happened:
in `logs/drive_v3_2026-09-03_21-24-55.jsonl` the encoders read 0.000 m/s while
the pose claimed 5.6 m/s and then 77 m/s.

NEITHER INSTRUMENT IS GROUND TRUTH. Nothing here concludes that the LiDAR is
wrong. `Verdict.attribution` says what would settle it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import numpy as np

from .thresholds import Thresholds, MEASURED
from .vo import VisualOdometry, VoResult

PoseAt = Callable[[float], Optional[Tuple[float, float, float]]]
CamToOdom = Callable[[Tuple[float, float, float]], Tuple[np.ndarray, np.ndarray]]

# Verdict levels, worst last. `no_opinion` is FIRST on purpose: it is not a
# mild version of ok, it is the absence of a reading, and treating it as ok is
# how a detector goes quietly blind.
NO_OPINION = "no_opinion"
OK = "ok"
WATCH = "watch"
DRIFT = "drift"
STATIONARY_DRIFT = "stationary_drift"
_RANK = {NO_OPINION: 0, OK: 1, WATCH: 2, DRIFT: 3, STATIONARY_DRIFT: 4}


def rank(level: str) -> int:
    return _RANK.get(level, 0)


@dataclass
class _Pair:
    """One frame pair, after its poses have been resolved."""

    t_a: float
    t_b: float
    lidar_step_m: float
    cam_step_m: float
    lidar_rot_deg: float
    cam_rot_deg: float
    rot_gap_deg: float
    residual_odom: np.ndarray          # camera minus LiDAR, in odom metres
    n_inliers: int
    dt: float = 1.0


@dataclass
class _Pending:
    t_a: float
    t_b: float
    vo: VoResult


@dataclass
class Window:
    """What the two instruments said over one window. Pure measurement."""

    t_start: float = 0.0
    t_end: float = 0.0
    span_s: float = 0.0
    n_pairs: int = 0
    n_solved: int = 0
    coverage: float = 0.0
    lidar_path_m: float = 0.0
    cam_path_m: float = 0.0
    path_gap_m: float = 0.0
    vec_gap_m: float = 0.0
    incoherent_m: float = 0.0
    coherence: float = 0.0
    lidar_rot_deg: float = 0.0
    cam_rot_deg: float = 0.0
    rot_gap_deg: float = 0.0
    cam_still: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "t_end": round(self.t_end, 3), "span_s": round(self.span_s, 3),
            "pairs": self.n_pairs, "solved": self.n_solved,
            "coverage": round(self.coverage, 3),
            "lidar_path_m": round(self.lidar_path_m, 4),
            "cam_path_m": round(self.cam_path_m, 4),
            "path_gap_m": round(self.path_gap_m, 4),
            "vec_gap_m": round(self.vec_gap_m, 4),
            "coherence": round(self.coherence, 3),
            "lidar_rot_deg": round(self.lidar_rot_deg, 2),
            "cam_rot_deg": round(self.cam_rot_deg, 2),
            "rot_gap_deg": round(self.rot_gap_deg, 2),
            "cam_still": self.cam_still,
        }


@dataclass
class Verdict:
    """The verdict, with the numbers that produced it and no conclusion about
    WHICH instrument is wrong."""

    level: str = OK
    window: Window = field(default_factory=Window)
    # How many times the normal disagreement this is. The normal level is the
    # p99.9 of an honest session, so a ratio of 1.0 is already the tail.
    times_normal: float = 0.0
    held_s: float = 0.0
    reason: str = ""
    counters: Dict[str, int] = field(default_factory=dict)

    @property
    def alarming(self) -> bool:
        return rank(self.level) >= rank(DRIFT)

    def message(self) -> str:
        w = self.window
        if self.level == NO_OPINION:
            return (f"driftwatch: NO OPINION ({self.reason}); the camera has "
                    f"nothing to say about the last {w.span_s:.1f} s")
        if self.level == OK:
            return (f"driftwatch: ok, gap {w.path_gap_m*100:+.1f} cm over "
                    f"{w.span_s:.1f} s ({self.times_normal:.2f}x normal)")
        head = ("STATIONARY DRIFT" if self.level == STATIONARY_DRIFT
                else "DRIFT" if self.level == DRIFT else "watch")
        return (
            f"driftwatch: {head}. Over the last {w.span_s:.1f} s the LiDAR "
            f"says {w.lidar_path_m*100:.1f} cm and the camera sees "
            f"{w.cam_path_m*100:.1f} cm; gap {w.path_gap_m*100:+.1f} cm, "
            f"sideways {w.vec_gap_m*100:.1f} cm, coherence {w.coherence:.2f}. "
            f"That is {self.times_normal:.1f}x the normal disagreement, held "
            f"{self.held_s:.1f} s.")

    def attribution(self) -> str:
        """What would settle WHICH instrument is wrong. Not a conclusion."""
        w = self.window
        lines = [
            "Neither instrument here is ground truth, so this says they "
            "disagree and not who is wrong. What settles it:",
            "  encoders   a third opinion. They measure the WHEELS, so they "
            "agree with neither on skid, but a runaway pose disagrees with "
            "them by orders of magnitude and a camera fault does not.",
            "  stationary the strongest control. If the tank is commanded "
            "still and one instrument reports motion, that one is wrong.",
            "  the cloud  a drifting pose paints the same wall at several "
            "places, so cloud_map's voxel count climbs far past the ~34 000 "
            "a 6 x 5 m room needs (HANDOFF_COLOUR.md section 2).",
        ]
        if w.cam_still and w.span_s > 0.0:
            lines.insert(1, "  THIS WINDOW the camera saw no motion at all "
                            "while the LiDAR claimed "
                            f"{w.lidar_path_m*100:.1f} cm. A stopped camera "
                            "with good inliers is a hard control.")
        return "\n".join(lines)

    def as_event(self) -> Dict[str, Any]:
        """The drive-log payload. Flat, small, and it names the contract it
        ran under, because a log that cannot say that is how the low channel
        survived two weeks (CLAUDE.md 17.3)."""
        d = {"level": self.level, "times_normal": round(self.times_normal, 2),
             "held_s": round(self.held_s, 2), "reason": self.reason}
        d.update(self.window.as_dict())
        d.update(self.counters)
        return d


class DriftWatch:
    """Cross-check the LiDAR odometry against the camera. One instance.

    `cam_to_odom` maps a chassis `(x, y, yaw)` to the camera optical frame's
    `(R, t)` in odom. Pass `colour_fusion.camera_to_odom` bound to the mount;
    it is the single definition of that transform in this repo and both
    reconstruction paths are already anchored to it, so using anything else
    here would create a second one to go stale.

    THIS DOES NOT BELONG ON THE CONTROL THREAD and does not need to be: the
    camera worker already runs on its own daemon thread and already holds the
    pose ring. Everything below reads that ring and touches nothing else.
    """

    def __init__(self, cam_to_odom: CamToOdom, *,
                 thresholds: Optional[Thresholds] = None,
                 vo: Optional[VisualOdometry] = None):
        self.cam_to_odom = cam_to_odom
        self.th = thresholds or MEASURED
        self.vo = vo if vo is not None else VisualOdometry()

        # THERE IS NO CLOCK ARGUMENT HERE AND THAT IS THE POINT. CLAUDE.md
        # 15.4 and 20.23 are the same bug twice: two clocks that get compared
        # have to be the same clock, and nothing in the type system says which
        # clock a float came from. Every time in this class is a SHUTTER time
        # on the same clock the poses in the ring are stamped with, and the
        # only arithmetic done to it is `+ pose_lead_s`. Taking a second clock
        # would create the chance to mix them.

        self._pending: Deque[_Pending] = deque()
        self._pairs: Deque[_Pair] = deque()
        # Every pair the VO was ASKED about, solved or not, so `coverage` is
        # counted from what the camera actually saw rather than assumed. A
        # window where the camera refused most of its pairs must report NO
        # OPINION, and it can only know that if the refusals are timestamped.
        self._seen: Deque[Tuple[float, bool]] = deque()
        self._over_since: Optional[float] = None
        self._over_level: str = OK
        self._blind_since: Optional[float] = None
        self._t_last: float = 0.0
        self._t_first: Optional[float] = None
        self._t_submitted: float = -1e18
        self.last: Optional[Verdict] = None

        self.frames = 0
        self.skipped = 0
        self.no_pose = 0
        self.dropped_gap = 0
        self.windows = 0
        self.alarms = 0

    # -- the one entry point ------------------------------------------------

    def observe(self, gray: np.ndarray, depth_m: np.ndarray,
                intrinsics: Dict[str, Any], t_shutter: float,
                pose_at: PoseAt) -> Optional[Verdict]:
        """Take one frame and return a verdict, or None if it is too early.

        `pose_at(t)` is the pose ring's interpolator; returning None means
        the ring cannot bracket `t`, which is exactly `PoseBuffer.at`.
        """
        self.frames += 1
        self._t_last = float(t_shutter)
        if self._t_first is None:
            self._t_first = float(t_shutter)

        # PAIRS ARE SPACED, AND THE SPACING IS THE OPERATING POINT.
        # The camera worker fuses at 5 Hz, so pairing every frame would put
        # the pairs 0.2 s apart. Two things say not to. FAST-LIO's position
        # JITTERS about 2 mm per sample, and a path summed over N pairs
        # rectifies that jitter into a positive bias of about 3.7 mm per pair
        # whatever the spacing - measured directly, on a parked tank, where
        # the LiDAR reports 3.4 mm of step per pair and the camera reports
        # 0.4 mm - so three times as many pairs is three times the bias
        # against the same real motion. And the whole threshold below was
        # measured at the 0.73 s cadence the 2026-09-05 session happens to
        # have been recorded at, so holding the live spacing at 0.70 s means
        # the number is measured at the operating point instead of
        # extrapolated to it. It also costs a third as much CPU.
        #
        # The 0.95 tolerance is not slack, it is arithmetic. Shutter times are
        # floats that are not on a grid, so an exact `>= period` test drops
        # every frame that lands a microsecond early and then takes the NEXT
        # one, which halves the pair rate at some spacings and not others -
        # measured, at 0.7 s frames it oscillated between three and five pairs
        # per window and the window count with it.
        if (float(t_shutter) - self._t_submitted) < self.th.pair_period_s * 0.95:
            self.skipped += 1
            # Still resolve. A pending pair is waiting for a pose at
            # `t + pose_lead_s` that arrives while these frames are being
            # dropped, and making it wait for the next SUBMITTED frame would
            # add most of a pair period to every resolution for nothing.
            self._resolve(pose_at, float(t_shutter))
            return self._evaluate()
        self._t_submitted = float(t_shutter)

        t_prev, res = self.vo.submit(gray, depth_m, intrinsics, t_shutter)
        if t_prev is not None:
            self._seen.append((float(t_shutter), bool(res.ok)))
            if res.ok:
                self._pending.append(_Pending(t_prev, float(t_shutter), res))
        self._resolve(pose_at, float(t_shutter))
        return self._evaluate()

    # -- pose resolution ----------------------------------------------------

    def _resolve(self, pose_at: PoseAt, now: float) -> None:
        """Turn pending pairs into resolved ones once their poses exist.

        THE POSE IS READ AT `t + pose_lead_s`, NOT AT `t`. FAST-LIO's estimate
        is late, so the pose published alongside time `t` describes where the
        robot was earlier; reading the ring forward by the measured lag is
        what makes the two instruments describe the same moment. Measured in
        `thresholds.POSE_LEAD_S` with the sweep that produced it.

        That is also why the pairs are held instead of resolved on arrival:
        the pose at `t + 160 ms` does not exist yet when a frame arrives about
        60 ms after its shutter. Waiting costs the detector a fifth of a
        second of latency and costs the control thread nothing, because this
        is not in the control path at all.
        """
        keep: Deque[_Pending] = deque()
        while self._pending:
            p = self._pending.popleft()
            lead = self.th.pose_lead_s
            pa = pose_at(p.t_a + lead)
            pb = pose_at(p.t_b + lead)
            if pa is None or pb is None:
                if (now - p.t_b) > self.th.pending_timeout_s:
                    self.no_pose += 1
                else:
                    keep.append(p)
                continue
            self._pairs.append(self._make_pair(p, pa, pb))
        self._pending = keep
        # Forget pairs that have fallen out of the window.
        while self._pairs and (self._pairs[-1].t_b - self._pairs[0].t_a
                               > self.th.window_s):
            self._pairs.popleft()
        while self._seen and (now - self._seen[0][0]) > self.th.window_s:
            self._seen.popleft()

    def _make_pair(self, p: _Pending, pa, pb) -> _Pair:
        r_a, x_a = self.cam_to_odom(pa)
        r_b, x_b = self.cam_to_odom(pb)
        # The LiDAR's claim about the camera's motion, in A's optical frame:
        # p_B = (R_B^T R_A) p_A + R_B^T (x_A - x_B).
        r_l = r_b.T @ r_a
        t_l = r_b.T @ (x_a - x_b)
        t_c = np.asarray(p.vo.t, dtype=np.float64)
        r_c = np.asarray(p.vo.R, dtype=np.float64)
        # The residual is put into ODOM through B's orientation, so a wrong
        # orientation only mis-aims a small vector instead of scaling a large
        # one. That is why the residual is rotated and the paths are not.
        resid = r_b @ (t_c - t_l)
        return _Pair(
            t_a=p.t_a, t_b=p.t_b,
            lidar_step_m=float(np.linalg.norm(t_l)),
            cam_step_m=float(np.linalg.norm(t_c)),
            lidar_rot_deg=_ang(r_l), cam_rot_deg=_ang(r_c),
            rot_gap_deg=_ang(r_c @ r_l.T),
            residual_odom=resid, n_inliers=p.vo.n_inliers,
            dt=max(p.t_b - p.t_a, 1e-6))

    # -- the window and the verdict -----------------------------------------

    def _window(self) -> Optional[Window]:
        if len(self._pairs) < 2:
            return None
        ps = list(self._pairs)
        span = ps[-1].t_b - ps[0].t_a
        if span < self.th.window_s * self.th.min_span_frac:
            return None
        w = Window(t_start=ps[0].t_a, t_end=ps[-1].t_b, span_s=span,
                   n_solved=len(ps))
        # Every pair the camera was asked about over this span, so a window
        # the camera mostly refused cannot masquerade as a confident one.
        w.n_pairs = max(sum(1 for t, _ in self._seen if t >= ps[0].t_a),
                        len(ps))
        w.coverage = len(ps) / max(w.n_pairs, 1)
        w.lidar_path_m = sum(p.lidar_step_m for p in ps)
        w.cam_path_m = sum(p.cam_step_m for p in ps)
        w.path_gap_m = w.lidar_path_m - w.cam_path_m
        vec = np.zeros(3)
        inc = 0.0
        for p in ps:
            vec += p.residual_odom
            inc += float(np.linalg.norm(p.residual_odom))
        w.vec_gap_m = float(np.linalg.norm(vec))
        w.incoherent_m = inc
        w.coherence = w.vec_gap_m / inc if inc > 1e-9 else 0.0
        w.lidar_rot_deg = sum(p.lidar_rot_deg for p in ps)
        w.cam_rot_deg = sum(p.cam_rot_deg for p in ps)
        w.rot_gap_deg = sum(p.rot_gap_deg for p in ps)
        # STILL IS A SPEED, NOT A DISTANCE. Pairs are 0.7 s apart nominally
        # and up to several seconds when the camera cadence stutters, so a
        # fixed per-pair distance means a different speed in every window. A
        # 2 cm per pair gate measured 12.5 cm of honest LiDAR path inside a
        # window it had called still, because 2 cm over 0.7 s is 2.9 cm/s and
        # that is real driving.
        w.cam_still = all(p.cam_step_m / p.dt < self.th.cam_still_mps
                          for p in ps)
        return w

    def _evaluate(self) -> Optional[Verdict]:
        w = self._window()
        if w is None:
            # THE CAMERA GOING SILENT MUST NOT LOOK LIKE THE CAMERA BEING
            # HAPPY. CLAUDE.md 26 is the record of the console's cloud freezing
            # for months because a caught-up client and a dead one both
            # received nothing. Once frames have been arriving for a window's
            # worth of time with no usable pair to show for it, say so.
            if (self._t_first is None
                    or (self._t_last - self._t_first) < self.th.window_s):
                return None
            if self._blind_since is None:
                self._blind_since = self._t_last
            self._over_since = None
            n_seen = len(self._seen)
            v = Verdict(NO_OPINION, Window(t_end=self._t_last,
                                           span_s=self.th.window_s,
                                           n_pairs=n_seen),
                        reason=(f"no usable pair in the last "
                                f"{self.th.window_s:.1f} s ("
                                f"{len(self._pairs)} resolved of {n_seen} "
                                f"pairs seen; blind "
                                f"{self.blind_s(self._t_last):.1f} s)"),
                        counters=self._counters())
            self.last = v
            return v
        self.windows += 1
        th = self.th
        now = w.t_end

        if w.coverage < th.min_coverage or w.n_solved < th.min_pairs:
            if self._blind_since is None:
                self._blind_since = now
            self._over_since = None
            v = Verdict(NO_OPINION, w, reason=(
                f"coverage {w.coverage:.2f} over {w.n_solved} solved pairs, "
                f"below {th.min_coverage:.2f} / {th.min_pairs}"),
                counters=self._counters())
            self.last = v
            return v
        self._blind_since = None

        # How far past normal, on each channel that is allowed to alarm.
        r_path = abs(w.path_gap_m) / th.path_gap_m
        r_vec = w.vec_gap_m / th.vec_gap_m
        times = max(r_path, r_vec)

        still_drift = (w.cam_still and w.span_s > 0.0
                       and (w.lidar_path_m / w.span_s)
                       > th.stationary_lidar_mps)
        over = still_drift or times >= 1.0

        if not over:
            self._over_since = None
            v = Verdict(OK, w, times_normal=times, counters=self._counters())
            self.last = v
            return v

        if self._over_since is None:
            self._over_since = now
        held = now - self._over_since
        # PERSISTENCE, and it is the point. CLAUDE.md 15.8 records the
        # `diverged` latch firing on 82.7% of a drive because it latched on a
        # single sample; the fix there was to require consecutive samples, and
        # the same applies here. Windows SLIDE, so consecutive windows share
        # pairs and "three in a row" would mean almost nothing. Holding for a
        # full window length guarantees that the first window and the last
        # share NO pairs at all, which is what makes it two independent looks.
        need = th.hold_s if not still_drift else th.hold_still_s
        if held < need:
            v = Verdict(WATCH, w, times_normal=times, held_s=held,
                        reason=f"held {held:.1f} s of {need:.1f} s",
                        counters=self._counters())
            self.last = v
            return v

        level = STATIONARY_DRIFT if still_drift else DRIFT
        self.alarms += 1
        v = Verdict(level, w, times_normal=times, held_s=held,
                    reason=("camera still, LiDAR moving" if still_drift
                            else "path" if r_path >= r_vec else "direction"),
                    counters=self._counters())
        self.last = v
        return v

    def _counters(self) -> Dict[str, int]:
        return {"frames": self.frames, "skipped": self.skipped,
                "vo_pairs": self.vo.pairs,
                "vo_solved": self.vo.solved, "no_pose": self.no_pose,
                "windows": self.windows, "alarms": self.alarms}

    # -- health -------------------------------------------------------------

    def blind_s(self, now: float) -> float:
        """How long the detector has had no opinion. A detector that has been
        silent for a minute is not a quiet one."""
        return 0.0 if self._blind_since is None else now - self._blind_since


def _ang(R: np.ndarray) -> float:
    c = (float(np.trace(R)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))
