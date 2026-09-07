"""driftwatch tests. Run with:

    cd /Users/pranav/Downloads/Megatron
    python3 driftwatch/test_driftwatch.py

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python driftwatch/test_driftwatch.py \
        --session sessions/cam_2026-09-05_21-25-02 \
        --log logs/drive_v3_2026-09-05_21-25-02.jsonl

BOTH DIRECTIONS ARE TESTED, and that is the point rather than a nicety.
CLAUDE.md 16.12: "a safety check that false-alarms is worse than no check,
because people learn to ignore it. Whenever a check has a deadline, test that
it passes on the honest case as well as failing on the dishonest one."

Groups 1 to 8 use a STUB odometry that returns transforms the test chose, so
the detector's logic is exercised deterministically on a machine with no
camera and no OpenCV. Groups 9 and 10 need the recorded session and are
SKIPPED LOUDLY without it - HANDOFF_COLOUR.md section 7 is the record of 70
checks passing green about a socket none of them opened.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from driftwatch.detector import (DriftWatch, DRIFT, NO_OPINION, OK,
                                 STATIONARY_DRIFT, WATCH)
from driftwatch.thresholds import MEASURED, Thresholds
from driftwatch.vo import VoResult

PASS: List[str] = []
FAIL: List[str] = []
SKIP: List[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(f"{name}{(' - ' + detail) if detail else ''}")
    print(("  ok   " if cond else "  FAIL ") + name + (
        f"   {detail}" if detail else ""))


def skip(name: str, why: str) -> None:
    SKIP.append(name)
    print(f"  SKIP {name}   {why}")


# -- the stub ---------------------------------------------------------------

class StubVo:
    """A VisualOdometry that reports what the test tells it to.

    It has to be a stub rather than the real thing for groups 1 to 8: the real
    one needs OpenCV and two photographs, and what those groups test is the
    ACCUMULATION and the VERDICT, which are the parts a photograph cannot pin.
    """

    def __init__(self):
        self.pairs = 0
        self.solved = 0
        self.refused: Dict[str, int] = {}
        self.queue: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
        self._t_prev: Optional[float] = None

    def push(self, t: Optional[np.ndarray], R: Optional[np.ndarray] = None):
        self.queue.append(None if t is None else
                          (np.eye(3) if R is None else R, np.asarray(t, float)))

    def submit(self, gray, depth, intr, t_shutter):
        prev, self._t_prev = self._t_prev, float(t_shutter)
        if prev is None:
            return None, VoResult(False, "first_frame")
        self.pairs += 1
        item = self.queue.pop(0) if self.queue else None
        if item is None:
            self.refused["stub"] = self.refused.get("stub", 0) + 1
            return prev, VoResult(False, "stub")
        self.solved += 1
        R, t = item
        return prev, VoResult(True, "", R=R, t=t, n_points=500, n_inliers=450,
                              inlier_ratio=0.9, spread_px=200.0,
                              median_depth_m=2.0)


def flat_cam_to_odom(p):
    """A stand-in for `colour_fusion.camera_to_odom` with the camera at the
    rotation centre, looking straight forward, so a test can reason in metres
    without also reasoning about a tilt. The real transform is exercised in
    groups 9 and 10 against the real mount."""
    x, y, yaw = p
    c, s = math.cos(yaw), math.sin(yaw)
    r_body = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    # optical (+x right, +y down, +z forward) to body (+x fwd, +y left, +z up)
    r_opt_body = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    return r_body @ r_opt_body.T, np.array([x, y, 0.0])


class Ramp:
    """A pose source. `truth` is where the tank really is; `drift` adds a
    phantom velocity to what the LiDAR claims, in metres per second."""

    def __init__(self, v=0.0, w=0.0, drift=(0.0, 0.0), drift_from=1e9,
                 gap_after=1e9):
        self.v, self.w = v, w
        self.drift = np.asarray(drift, float)
        self.drift_from = drift_from
        self.gap_after = gap_after

    def at(self, t):
        if t < 0.0 or t > self.gap_after:
            return None
        yaw = self.w * t
        if abs(self.w) < 1e-9:
            x, y = self.v * t, 0.0
        else:
            x = self.v / self.w * math.sin(yaw)
            y = self.v / self.w * (1.0 - math.cos(yaw))
        if t > self.drift_from:
            d = self.drift * (t - self.drift_from)
            x += d[0]; y += d[1]
        return (x, y, yaw)


def feed(dw: DriftWatch, vo: StubVo, poses, *, n: int, dt: float,
         t0: float = 0.0):
    """Drive the detector as the camera worker would, one frame at a time."""
    out = []
    for i in range(n):
        v = dw.observe(None, None, {}, t0 + i * dt, poses.at)
        out.append(v)
    return out


def truth_step(poses, ta, tb, lead):
    """What the camera WOULD see between two shutters if it were perfect:
    the true motion, expressed in the optical frame, from the same transform
    the detector uses. The tests build the stub's answers from this so that
    'the camera is honest' means exactly that."""
    pa, pb = poses.at(ta + lead), poses.at(tb + lead)
    ra, xa = flat_cam_to_odom(pa)
    rb, xb = flat_cam_to_odom(pb)
    return rb.T @ ra, rb.T @ (xa - xb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    th = MEASURED.replace(pose_lead_s=0.0)      # groups 1-8 have no lag
    # The frames are fed at the detector's own PAIR cadence, so every frame
    # becomes a pair and the stub's answers line up with them one for one.
    # Feeding faster than this is what the live worker does and the detector
    # drops the extras; group 8c checks that it does.
    dt = MEASURED.pair_period_s

    print("\n1. AN HONEST RUN IS QUIET")
    # The tank drives forward at V_MAX and the camera agrees exactly.
    poses = Ramp(v=0.31)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(60):
        vo.push(*reversed(truth_step(poses, i * dt, (i + 1) * dt, 0.0)))
    vs = [v for v in feed(dw, vo, poses, n=61, dt=dt) if v]
    lv = [v.level for v in vs]
    check("driving straight, camera agreeing, raises nothing",
          all(l == OK for l in lv), f"levels {sorted(set(lv))}")
    check("and it produced windows at all", len(vs) >= 20, f"{len(vs)} windows")
    worst = max((v.times_normal for v in vs), default=0.0)
    check("worst honest window is under the threshold", worst < 1.0,
          f"{worst:.3f}x normal")

    print("\n2. A PARKED TANK WITH A RUNNING-AWAY POSE IS CAUGHT")
    # This is `logs/drive_v3_2026-09-03_21-24-55.jsonl`: encoders 0.000 m/s
    # while the pose claimed 5.6 m/s and then 77 m/s.
    poses = Ramp(v=0.0, drift=(0.5, 0.0), drift_from=1.0)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(80):
        vo.push([0.0, 0.0, 0.0])                # the camera sees nothing move
    vs = [v for v in feed(dw, vo, poses, n=81, dt=dt) if v]
    lv = [v.level for v in vs]
    check("a stationary camera against a moving pose reaches STATIONARY_DRIFT",
          STATIONARY_DRIFT in lv, f"levels {sorted(set(lv))}")
    first = next((v for v in vs if v.level == STATIONARY_DRIFT), None)
    if first is not None:
        lat = first.window.t_end - 1.0
        check("and it does so within two window lengths of onset",
              lat <= 2.0 * th.window_s + dt,
              f"{lat:.2f} s after onset, window {th.window_s} s")
        check("the message names both readings", "LiDAR says" in first.message()
              and "camera sees" in first.message())
        att = first.attribution()
        check("attribution names the stationary control and no culprit",
              "stationary" in att and "Neither instrument" in att
              and "encoders" in att,
              att.splitlines()[0][:60])

    print("\n3. ONE BAD WINDOW DOES NOT ALARM (CLAUDE.md 15.8)")
    # The `diverged` latch fired on 82.7% of a drive because it latched on a
    # single sample. A single-frame outlier must reach WATCH and stop there.
    poses = Ramp(v=0.0)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(40):
        vo.push([0.0, 0.0, 0.0] if i != 10 else [0.0, 0.0, -0.6])
    vs = [v for v in feed(dw, vo, poses, n=41, dt=dt) if v]
    lv = [v.level for v in vs]
    check("a single outlier frame never reaches DRIFT",
          DRIFT not in lv and STATIONARY_DRIFT not in lv,
          f"levels {sorted(set(lv))}")
    check("but it is not silent either - it reaches WATCH", WATCH in lv)

    print("\n4. A HELD DISAGREEMENT WHILE DRIVING IS CAUGHT")
    # The camera sees 40% of the motion the LiDAR claims: a scale runaway
    # rather than a jump, which is what a slowly diverging filter looks like.
    poses = Ramp(v=0.31)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(60):
        R, t = truth_step(poses, i * dt, (i + 1) * dt, 0.0)
        vo.push(t * 0.4, R)
    vs = [v for v in feed(dw, vo, poses, n=61, dt=dt) if v]
    check("a sustained 60% shortfall reaches DRIFT",
          DRIFT in [v.level for v in vs],
          f"levels {sorted(set(v.level for v in vs))}")
    d = next(v for v in vs if v.level == DRIFT)
    check("the verdict says which channel fired", d.reason in ("path", "direction"),
          d.reason)
    check("coherence is high, because a scale error is one sided",
          d.window.coherence > 0.8, f"{d.window.coherence:.2f}")

    print("\n5. NOISE THAT CANCELS IS NOT A DRIFT")
    # Same magnitude of per-pair disagreement as group 4, but alternating in
    # sign. `path_gap` is what separates them from `vec_gap`, and neither may
    # alarm: this is the exact shape of camera noise.
    poses = Ramp(v=0.31)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(60):
        R, t = truth_step(poses, i * dt, (i + 1) * dt, 0.0)
        # perpendicular wobble, alternating, so the path length is untouched
        vo.push(t + np.array([0.02 * (1 if i % 2 else -1), 0.0, 0.0]), R)
    vs = [v for v in feed(dw, vo, poses, n=61, dt=dt) if v]
    lv = [v.level for v in vs]
    check("alternating per-pair error of 2 cm raises nothing",
          all(l == OK for l in lv), f"levels {sorted(set(lv))}")
    coh = np.median([v.window.coherence for v in vs])
    check("and coherence reports it as noise", coh < 0.5, f"{coh:.2f}")

    print("\n6. A CAMERA THAT CANNOT SEE SAYS SO, IT DOES NOT SAY OK")
    poses = Ramp(v=0.0, drift=(0.5, 0.0), drift_from=0.0)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(40):
        vo.push(None)                            # every pair refused
    vs = [v for v in feed(dw, vo, poses, n=41, dt=dt) if v]
    lv = set(v.level for v in vs)
    check("a camera that solves nothing reports NO_OPINION",
          lv == {NO_OPINION}, f"levels {sorted(lv)}")
    check("and it is not silent, which is the CLAUDE.md 26 failure",
          len(vs) > 5, f"{len(vs)} verdicts from 41 frames")
    check("the reason says how long it has been blind",
          "blind" in vs[-1].reason, vs[-1].reason)

    print("\n7. LOW COVERAGE IS NO_OPINION, NOT A CONFIDENT VERDICT")
    poses = Ramp(v=0.0, drift=(0.5, 0.0), drift_from=0.0)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(80):
        vo.push([0.0, 0.0, 0.0] if i % 4 == 0 else None)   # 25% coverage
    vs = [v for v in feed(dw, vo, poses, n=81, dt=dt) if v]
    lv = set(v.level for v in vs)
    check("a quarter of the pairs solving is not enough to alarm",
          DRIFT not in lv and STATIONARY_DRIFT not in lv, f"levels {sorted(lv)}")
    check("and the refusal is reported as NO_OPINION", NO_OPINION in lv)

    print("\n8. THE POSE IS READ AT t + pose_lead_s, NOT AT t")
    seen: List[float] = []
    poses = Ramp(v=0.0)

    def spy(t):
        seen.append(t)
        return poses.at(t)

    lead = 0.16
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=MEASURED.replace(
        pose_lead_s=lead), vo=vo)
    for i in range(10):
        vo.push([0.0, 0.0, 0.0])
    for i in range(11):
        dw.observe(None, None, {}, i * dt, spy)
    check("every pose lookup is led by exactly the measured lag",
          seen and min(abs((t % dt) - (lead % dt)) for t in seen) < 1e-9,
          f"first lookups {[round(t, 3) for t in seen[:4]]}")
    # And a detector with no lead must ask for the raw times, or the lead is
    # not doing anything and the test above is vacuous.
    seen2: List[float] = []
    vo2 = StubVo()
    dw2 = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo2)
    for i in range(10):
        vo2.push([0.0, 0.0, 0.0])
    for i in range(11):
        dw2.observe(None, None, {}, i * dt, lambda t: (seen2.append(t),
                                                       poses.at(t))[1])
    check("with the lead at zero the lookups are the raw shutter times",
          seen2 and all(abs(t - round(t / dt) * dt) < 1e-9 for t in seen2),
          f"first lookups {[round(t, 3) for t in seen2[:4]]}")

    print("\n8b. A POSE LAG ON ITS OWN MUST NOT ALARM")
    # The whole reason for the lead. The tank accelerates from rest to V_MAX,
    # so the lag's error is at its worst, and with the lead applied the two
    # instruments must still agree. Without the lead they must not, or the
    # lead is decoration.
    class Accel:
        def at(self, t):
            if t < 0.0:
                return None
            # rest, then a one second ramp to V_MAX, then cruise. The ramp is
            # where a pose lag hurts most, which is why it is the test case.
            u = min(1.0, max(0.0, t - 2.0))
            x = 0.31 * (0.5 * u * u + max(0.0, t - 3.0))
            return (x, 0.0, 0.0)

    truth = Accel()
    lagged = type("L", (), {"at": lambda s, t: truth.at(t - 0.16)})()
    for name, lead, want_quiet in (("with the lead", 0.16, True),
                                   ("without it", 0.0, False)):
        vo = StubVo()
        dw = DriftWatch(flat_cam_to_odom,
                        thresholds=MEASURED.replace(pose_lead_s=lead), vo=vo)
        for i in range(60):
            pa, pb = truth.at(i * dt), truth.at((i + 1) * dt)
            ra, xa = flat_cam_to_odom(pa)
            rb, xb = flat_cam_to_odom(pb)
            vo.push(rb.T @ (xa - xb), rb.T @ ra)
        vs = [v for v in feed(dw, vo, lagged, n=61, dt=dt) if v]
        worst = max((v.times_normal for v in vs), default=0.0)
        if want_quiet:
            check("a 160 ms pose lag, cancelled by the lead, stays quiet",
                  worst < 1.0, f"worst {worst:.3f}x normal")
        else:
            print(f"       (for contrast, {name}: worst "
                  f"{worst:.3f}x normal over {len(vs)} windows)")

    print("\n8c. FRAMES ARRIVING FASTER THAN THE PAIR PERIOD ARE DROPPED")
    # The worker fuses at 5 Hz; the detector pairs at 0.7 s. Feeding at 5 Hz
    # must produce pairs at 0.7 s and not at 0.2 s, because the threshold was
    # measured at 0.7 s and a bias that scales with the pair count would make
    # it wrong at any other spacing.
    poses = Ramp(v=0.0)
    vo = StubVo()
    dw = DriftWatch(flat_cam_to_odom, thresholds=th, vo=vo)
    for i in range(200):
        vo.push([0.0, 0.0, 0.0])
    fast = 0.2
    for i in range(100):
        dw.observe(None, None, {}, i * fast, poses.at)
    span = 100 * fast
    # The frames land on a 0.2 s grid, so the first one at or after the pair
    # period is at 0.8 s and not at 0.7 s. The property to assert is the one
    # that holds for ANY frame rate: the spacing is at least the period and at
    # most one frame interval more. Asserting `span / period` would be
    # asserting the arithmetic of this particular grid.
    got = span / max(vo.pairs, 1)
    check("pairs come out at the pair period, not at the frame rate",
          MEASURED.pair_period_s * 0.95 <= got
          <= MEASURED.pair_period_s + fast + 1e-6,
          f"{vo.pairs} pairs over {span:.0f} s = {got:.2f} s apart, "
          f"period {MEASURED.pair_period_s} s, frames {fast} s")
    check("and every frame is accounted for as either a pair or a skip",
          dw.skipped + vo.pairs + 1 == 100,
          f"skipped {dw.skipped} + pairs {vo.pairs} + 1 first frame")

    # -- the real session ---------------------------------------------------
    print("\n9. THE REAL SESSION IS QUIET (the honest direction, on real data)")
    if not a.session or not os.path.isdir(a.session):
        skip("real session replay",
             "no --session given, so the REAL camera path is UNTESTED here")
    else:
        from driftwatch.replay import run
        r = run(a.session, drive_log=(a.log or None), thresholds=MEASURED,
                limit=a.limit)
        lv = [w["level"] for w in r["windows"]]
        bad = [w for w in r["windows"] if w["level"] in (DRIFT, STATIONARY_DRIFT)]
        check("no DRIFT verdict anywhere in an honest recorded drive",
              not bad, f"{len(bad)} of {len(lv)} windows alarmed")
        okw = [w for w in r["windows"] if w["level"] != NO_OPINION]
        if okw:
            worst = max(w["times_normal"] for w in okw)
            check("and the worst honest window stays under the threshold",
                  worst < 1.0, f"{worst:.3f}x normal over {len(okw)} windows")
        cov = np.median([w["coverage"] for w in r["windows"]]) if lv else 0.0
        check("the camera had an opinion on most windows", cov >= 0.6,
              f"median coverage {cov:.2f}")
        print(f"       per-frame cost p50 {np.percentile(r['ms'], 50):.1f} ms "
              f"p90 {np.percentile(r['ms'], 90):.1f} ms; refusals "
              f"{r['refused']}")

        print("\n10. AN INJECTED DRIFT IS CAUGHT (the dishonest direction)")
        half = float(np.median([float(x["t_end"]) for x in r["windows"]])) \
            if r["windows"] else 0.0

        # 12 cm/s, and the rate is chosen OUTSIDE the knee rather than at
        # it. Measured on this session, the detector is silent at 2 and 3
        # cm/s, reaches WATCH but never holds at 5, and alarms at 8 and 12.
        # Asserting at 5 would be asserting inside a knee, which is the
        # CLAUDE.md 13.6b flake: it would pass today and fail on the next
        # session reading "the detector is broken", pointing at the wrong
        # thing entirely.
        RATE = 0.12

        def inject(t, p):
            if t < half:
                return p
            return (p[0] + RATE * (t - half), p[1], p[2])

        r2 = run(a.session, drive_log=(a.log or None), thresholds=MEASURED,
                 limit=a.limit, pose_filter=inject)
        after = [w for w in r2["windows"] if float(w["t_end"]) > half + 4.0]
        hit = [w for w in after if w["level"] in (DRIFT, STATIONARY_DRIFT)]
        check(f"a {RATE*100:.0f} cm/s phantom velocity in the pose is caught",
              bool(hit), f"{len(hit)} of {len(after)} windows after onset")
        before = [w for w in r2["windows"] if float(w["t_end"]) < half]
        check("and nothing fires before the injection starts",
              not [w for w in before
                   if w["level"] in (DRIFT, STATIONARY_DRIFT)],
              f"{len(before)} windows before onset")

        print("\n11. THE REAL 2026-09-03 DRIFT, GRAFTED ONTO REAL FRAMES")
        # Worth more than group 10 because the shape is not one I chose. The
        # pose deltas come out of a drive that really ran away: 1233 m of
        # claimed travel in 298 s inside a 7 m room, against 7.9 m on its own
        # encoders. Skipped rather than failed when that log is not present.
        real = os.path.join(os.path.dirname(a.log or ""),
                            "drive_v3_2026-09-03_21-24-55.jsonl")
        if not a.log or not os.path.isfile(real):
            skip("real drift graft", f"{real} not present")
        else:
            sys.path.insert(0, os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))))
            from drift_check import make_graft
            gf, span = make_graft(real, 265.0, half)
            r3 = run(a.session, drive_log=a.log, thresholds=MEASURED,
                     limit=a.limit, pose_filter=gf)
            aft = [w for w in r3["windows"] if float(w["t_end"]) > half]
            bef = [w for w in r3["windows"] if float(w["t_end"]) < half]
            hit3 = [w for w in aft if w["level"] in (DRIFT, STATIONARY_DRIFT)]
            check("a real runaway replayed over real frames is caught",
                  bool(hit3), f"{len(hit3)} of {len(aft)} windows after onset")
            check("and the honest half of the same run stays quiet",
                  not [w for w in bef
                       if w["level"] in (DRIFT, STATIONARY_DRIFT)],
                  f"{len(bef)} windows before onset")
            if hit3:
                worst = max(w["times_normal"] for w in hit3)
                print(f"       worst window {worst:.0f}x the normal "
                      f"disagreement; {span:.0f} s of real drift grafted")

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed, {len(SKIP)} skipped")
    for f in FAIL:
        print("  FAILED: " + f)
    for s in SKIP:
        print("  SKIPPED (that path is UNTESTED): " + s)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
