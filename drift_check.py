#!/usr/bin/env python3
"""drift_check.py - cross-check FAST-LIO's odometry against the D455, offline.

The LiDAR and the camera are bolted to the same chassis. Over a short window
they must agree about how far the tank moved, and where they do not, one of
them is wrong. CLAUDE.md 15.9: "two instruments measuring different things do
not disagree ... the difference IS the skid."

    THE NORMAL DISAGREEMENT, on a session where nothing went wrong. This is
    what produced every number in driftwatch/thresholds.py:

        cd /mnt/ssd/Megatron
        /mnt/ssd/tank_venv/bin/python drift_check.py --measure \
            sessions/cam_2026-09-05_21-25-02 \
            --log logs/drive_v3_2026-09-05_21-25-02.jsonl

    IS THERE DRIFT IN THIS SESSION?

        /mnt/ssd/tank_venv/bin/python drift_check.py \
            sessions/cam_2026-09-05_21-25-02 \
            --log logs/drive_v3_2026-09-05_21-25-02.jsonl

    DOES IT CATCH A DRIFT AT ALL? Two ways, and the second is worth more.
    `--inject` adds a phantom velocity of its own invention; `--graft` takes
    the pose deltas out of a drive that REALLY drifted and replays them over
    this session's real camera frames, so the failure has real dynamics:

        /mnt/ssd/tank_venv/bin/python drift_check.py \
            sessions/cam_2026-09-05_21-25-02 \
            --log logs/drive_v3_2026-09-05_21-25-02.jsonl --inject 0.10

        /mnt/ssd/tank_venv/bin/python drift_check.py \
            sessions/cam_2026-09-05_21-25-02 \
            --log logs/drive_v3_2026-09-05_21-25-02.jsonl \
            --graft logs/drive_v3_2026-09-03_21-24-55.jsonl --graft-from 265

    On the Mac, where the sessions are not, the same commands work against a
    copied session with `python3` instead.

NEITHER INSTRUMENT IS GROUND TRUTH. Nothing here concludes that the LiDAR is
wrong. It reports that the two disagree, by how much, and how many times the
normal disagreement that is; `attribution` on every alarm says what evidence
would settle which one is at fault.

WHY drive_v3_2026-09-03_21-24-55 IS THE REFERENCE FAILURE. That drive claims
1233 m of travel in 298 s inside a room 7 m across, while its own wheel
encoders read 7.9 m. HANDOFF_COLOUR.md section 2 records it as "genuine drift
and was never chased down". It has no camera session - the D455 was attached
two days later - which is exactly why `--graft` exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from driftwatch.detector import (DRIFT, NO_OPINION, OK, STATIONARY_DRIFT,
                                 WATCH)
from driftwatch.replay import load_drive_log_poses, run
from driftwatch.thresholds import MEASURED


def pc(v, ps=(50, 90, 99, 100)):
    return tuple(np.percentile(np.asarray(v, float), ps))


def measure(args) -> int:
    """Print the distribution the thresholds sit on, with the alarms open."""
    th = MEASURED.replace(path_gap_m=1e9, vec_gap_m=1e9,
                          stationary_lidar_mps=1e9)
    r = run(args.session, drive_log=(args.log or None), thresholds=th,
            limit=args.limit, progress=print if args.verbose else None)
    w = [x for x in r["windows"] if x["level"] != NO_OPINION]
    silent = len(r["windows"]) - len(w)
    if not w:
        print("no window in this session could be given an opinion")
        return 1
    pg = np.array([x["path_gap_m"] for x in w])
    vg = np.array([x["vec_gap_m"] for x in w])
    rg = np.array([x["rot_gap_deg"] for x in w])
    lp = np.array([x["lidar_path_m"] for x in w])
    sp = np.array([x["span_s"] for x in w])
    still = np.array([bool(x["cam_still"]) for x in w])
    co = np.array([x["coherence"] for x in w])
    cov = np.array([x["coverage"] for x in w])

    print(f"\nTHE NORMAL DISAGREEMENT, {os.path.basename(args.session)}")
    print(f"  {r['n_frames']} frames, {len(w)} windows with an opinion, "
          f"{silent} without")
    print(f"  window {th.window_s} s, pairs {th.pair_period_s} s apart, "
          f"pose lead {th.pose_lead_s} s")
    print(f"\n  {'':22} {'p50':>8} {'p90':>8} {'p99':>8} {'max':>8}")
    print("  path_gap  |cm|      %8.2f %8.2f %8.2f %8.2f"
          % tuple(x * 100 for x in pc(np.abs(pg))))
    print("  vec_gap    cm       %8.2f %8.2f %8.2f %8.2f"
          % tuple(x * 100 for x in pc(vg)))
    print("  rot_gap    deg      %8.2f %8.2f %8.2f %8.2f" % pc(rg))
    print("  coherence           %8.2f %8.2f %8.2f %8.2f" % pc(co))
    print("  coverage            %8.2f %8.2f %8.2f %8.2f" % pc(cov))
    pos, neg = pg[pg > 0], pg[pg < 0]
    print(f"\n  the LiDAR claims MORE than the camera in {len(pos)} of "
          f"{len(pg)} windows, by at most {pos.max()*100 if len(pos) else 0:.2f} cm")
    print(f"  the camera claims more in {len(neg)}, by at most "
          f"{-neg.min()*100 if len(neg) else 0:.2f} cm")
    if still.sum():
        rate = lp[still] / sp[still]
        print(f"\n  the camera called {int(still.sum())} windows STILL; over "
              f"those the LiDAR's own rate reached {rate.max()*100:.2f} cm/s")
        # MEASURED, not `th`: `th` has the alarm levels opened so this run
        # can see the whole distribution, and printing the opened value would
        # report the measurement's own scaffolding as the shipped threshold.
        print(f"  (the alarm sits at "
              f"{MEASURED.stationary_lidar_mps*100:.0f} cm/s, "
              f"{MEASURED.stationary_lidar_mps/max(rate.max(),1e-9):.1f}x "
              f"that)")
    print(f"\n  SHIPPED THRESHOLDS: path_gap {MEASURED.path_gap_m*100:.0f} cm "
          f"({MEASURED.path_gap_m/max(np.abs(pg).max(),1e-9):.1f}x this "
          f"session's worst), vec_gap {MEASURED.vec_gap_m*100:.0f} cm "
          f"({MEASURED.vec_gap_m/max(vg.max(),1e-9):.1f}x)")
    print(f"  detection floor: {MEASURED.path_gap_m/MEASURED.window_s*100:.1f} "
          f"cm/s of phantom motion, held {MEASURED.hold_s:.0f} s")
    ms = np.array(r["ms"])
    print(f"\n  cost per frame: p50 {np.percentile(ms,50):.1f} ms "
          f"p90 {np.percentile(ms,90):.1f} ms max {ms.max():.1f} ms")
    print(f"  counters {r['counters']}")
    print(f"  camera refusals {r['refused']}")
    return 0


def make_inject(rate: float, t_from: float):
    """A phantom velocity of `rate` m/s in +x, from `t_from` onward."""
    def f(t, p):
        if t < t_from:
            return p
        return (p[0] + rate * (t - t_from), p[1], p[2])
    return f


def make_graft(log_path: str, t_from_log: float, t_from: float):
    """Replay a REAL drift's pose deltas on top of this session's poses.

    A synthetic ramp is a shape somebody chose. This takes the increments a
    real estimator actually produced while running away and adds them, so the
    failure has the real thing's dynamics - its onset, its acceleration and
    its rotation - against real camera frames. It is a chimera and it is said
    to be one; what it is not is a shape invented to be caught.
    """
    ps = load_drive_log_poses(log_path)
    k0 = int(np.searchsorted(ps.t, t_from_log))
    if k0 >= len(ps.t) - 2:
        raise SystemExit(f"--graft-from {t_from_log} is past the end of "
                         f"{os.path.basename(log_path)} ({ps.t[-1]:.1f} s)")
    dt = ps.t[k0:] - ps.t[k0]
    dx = ps.x[k0:] - ps.x[k0]
    dy = ps.y[k0:] - ps.y[k0]
    dyaw = np.unwrap(ps.yaw[k0:]) - ps.yaw[k0]

    def f(t, p):
        if t < t_from:
            return p
        u = t - t_from
        if u > dt[-1]:
            u = dt[-1]
        return (p[0] + float(np.interp(u, dt, dx)),
                p[1] + float(np.interp(u, dt, dy)),
                p[2] + float(np.interp(u, dt, dyaw)))
    return f, float(dt[-1])


def check(args) -> int:
    pf = None
    note = ""
    onset: Optional[float] = None
    if args.inject or args.graft:
        # The onset is placed at the middle of the session so both halves are
        # real: the first half is the honest control for the second.
        import driftwatch.replay as RP
        rows, _ = RP.load_session(args.session)
        if args.limit:
            rows = rows[:args.limit]
        ts = [float(r["t_node_s"]) for r in rows]
        onset = ts[len(ts) // 2]
    if args.graft:
        pf, span = make_graft(args.graft, args.graft_from, onset)
        note = (f"GRAFTED the pose deltas of "
                f"{os.path.basename(args.graft)} from t={args.graft_from:.0f} s "
                f"({span:.0f} s of them) onto this session from its midpoint")
    elif args.inject:
        pf = make_inject(args.inject, onset)
        note = (f"INJECTED a phantom {args.inject*100:.0f} cm/s from this "
                f"session's midpoint")

    th = MEASURED
    if args.window:
        th = th.replace(window_s=args.window, hold_s=args.window,
                        hold_still_s=args.window)
    r = run(args.session, drive_log=(args.log or None), thresholds=th,
            limit=args.limit, pose_filter=pf,
            progress=print if args.verbose else None)
    if note:
        print("\n" + note)

    vs = r["verdicts"]
    counts: Dict[str, int] = {}
    for v in vs:
        counts[v.level] = counts.get(v.level, 0) + 1
    print(f"\n{len(vs)} windows: " + ", ".join(
        f"{k} {counts[k]}" for k in (OK, WATCH, DRIFT, STATIONARY_DRIFT,
                                     NO_OPINION) if k in counts))

    alarms = [v for v in vs if v.alarming]
    if onset is not None:
        before = [v for v in alarms if v.window.t_end < onset]
        after = [v for v in alarms if v.window.t_end >= onset]
        print(f"  alarms before the onset: {len(before)}   after: {len(after)}")
        if after:
            first = after[0]
            print(f"  first alarm {first.window.t_end - onset:.1f} s after "
                  f"the onset")
        if before:
            print("  WARNING: alarms in the honest half. Those are FALSE.")
    if not alarms:
        w = [v for v in vs if v.level != NO_OPINION]
        worst = max((v.times_normal for v in w), default=0.0)
        print(f"\nNo drift. The worst window reached {worst:.2f}x the normal "
              f"disagreement, over {len(w)} windows with an opinion.")
        return 0

    print()
    shown = 0
    last_level = ""
    for v in alarms:
        if v.level != last_level or shown < 3:
            print(v.message())
            shown += 1
            last_level = v.level
    print()
    print(alarms[-1].attribution())
    if args.jsonl:
        with open(args.jsonl, "w") as f:
            for v in vs:
                f.write(json.dumps(v.as_event()) + "\n")
        print(f"\nwrote {len(vs)} verdicts to {args.jsonl}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", default="",
                    help="a camera session directory, e.g. "
                         "sessions/cam_2026-09-05_21-25-02")
    ap.add_argument("--log", default="",
                    help="the matching drive log, for the 50 Hz pose stream. "
                         "Without it the per-frame poses are used and the "
                         "pose lead is forced to zero.")
    ap.add_argument("--measure", action="store_true",
                    help="print the normal disagreement distribution instead "
                         "of checking for drift")
    ap.add_argument("--inject", type=float, default=0.0, metavar="MPS",
                    help="add a phantom velocity in metres per second from "
                         "the session midpoint, to prove the alarm fires")
    ap.add_argument("--graft", default="", metavar="LOG",
                    help="replay a real drifting drive's pose deltas over "
                         "this session's camera frames")
    ap.add_argument("--graft-from", type=float, default=265.0, metavar="S",
                    help="where in that log the drift starts. 265 is the "
                         "onset in drive_v3_2026-09-03_21-24-55.jsonl, where "
                         "the pose went from 0.05 to 5.6 m/s with the "
                         "encoders reading 0.000")
    ap.add_argument("--window", type=float, default=0.0,
                    help="override the window length, in seconds")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N frames")
    ap.add_argument("--jsonl", default="",
                    help="write every verdict as one JSON object per line")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if not a.session:
        ap.print_help()
        return 2
    if not os.path.isdir(a.session):
        print(f"no such session: {a.session}")
        return 2
    try:
        import cv2                                    # noqa: F401
    except Exception as e:
        print(f"drift_check needs OpenCV and this python does not have it "
              f"({e}). On the robot use /mnt/ssd/tank_venv/bin/python.")
        return 2
    return measure(a) if a.measure else check(a)


if __name__ == "__main__":
    sys.exit(main())
