"""test_waypoint_bearing.py - the empty-room golden-scene sweep.

THE TEST THAT WAS MISSING. The octile waypoint dog-leg (worst case 35 deg of
bearing error in a COMPLETELY EMPTY room, chnages.md section 1) survived a
113-check suite, a three-agent audit and two 3.5-hour training runs, because
every existing test set the waypoint BY HAND and verified the encoding.
Nobody ever asserted on what the generator PRODUCES.

This file does exactly that, for BOTH generators:

  1. the deployed numpy `wavefront.waypoints()` with the line-of-sight
     string pull (`blocked=` passed, as world_planner now does)
  2. the simulator's batched `TankTask._descend_waypoints`

Empty room, goal 3 m out, goal bearing swept over the full circle:
**|waypoint-1 bearing - goal bearing| must stay under 3 degrees.**

For the record, the sweep is also run WITHOUT the string pull, where the
error peaks near 35 deg; that number is printed, not asserted, so this file
documents the failure it guards against.

    python3 tests/test_waypoint_bearing.py     (numpy half runs alone;
                                                the sim half needs torch)
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wavefront import GridSpec, inflate, wavefront, waypoints   # noqa: E402

FAILED = []
TOL_DEG = 3.0


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}"
          + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def ang_err_deg(bearing, want):
    d = bearing - want
    return abs(math.degrees(math.atan2(math.sin(d), math.cos(d))))


# --------------------------------------------------------------------------
# 1. the deployed numpy generator
# --------------------------------------------------------------------------

def sweep_numpy(with_blocked: bool):
    """Worst wp1 bearing error over a full-circle sweep, empty 8 m room."""
    n = 81
    spec = GridSpec(res=0.10, origin_x=0.0, origin_y=0.0, width=n, height=n)
    occ = np.zeros((n, n), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    blocked = inflate(occ, 0.18 / spec.res)

    # off a cell centre on purpose, so interpolation is exercised
    rx, ry = 4.03, 3.97
    worst = 0.0
    for deg in range(0, 360, 5):
        b = math.radians(deg)
        gx, gy = rx + 3.0 * math.cos(b), ry + 3.0 * math.sin(b)
        d = wavefront(blocked, [spec.world_to_cell(gx, gy)]) \
            * np.float32(spec.res)
        wps = waypoints(d, spec, (rx, ry), lookaheads=(0.5, 1.2),
                        blocked=blocked if with_blocked else None)
        if len(wps) != 2:
            return 999.0
        for wp in wps:
            got = math.atan2(wp[1] - ry, wp[0] - rx)
            worst = max(worst, ang_err_deg(got, b))
    return worst


def test_numpy():
    print("\n1. wavefront.waypoints(), empty room, full-circle sweep")
    raw = sweep_numpy(with_blocked=False)
    print(f"        without the string pull the worst bearing error is "
          f"{raw:.1f} deg - the documented dog-leg")
    check("the raw octile descent really is the failure this file guards "
          "against", raw > 20.0, f"{raw:.1f} deg")

    fixed = sweep_numpy(with_blocked=True)
    check(f"WITH the string pull every waypoint bearing is within "
          f"{TOL_DEG:.0f} deg of the goal", fixed < TOL_DEG,
          f"worst {fixed:.2f} deg")


# --------------------------------------------------------------------------
# 2. the simulator's batched generator
# --------------------------------------------------------------------------

def test_torch():
    print("\n2. TankTask._descend_waypoints, same scene, batched")
    try:
        import torch
    except ImportError:
        print("        torch not installed - sim half skipped")
        return

    from sim.tank_task import TankTask

    n_dirs = 72
    nc = 140
    t = TankTask(n_dirs, n_cells=nc, res=0.05)
    occ = torch.ones((nc, nc), dtype=torch.bool)
    occ[4:nc - 4, 4:nc - 4] = False
    t.world.static = occ.unsqueeze(0).expand(n_dirs, nc, nc).clone()
    t.world.truth = t.world.static.clone()
    t.world.map = t.world.static.clone()
    t.world.dyn_on[:] = False

    c = 0.5 * nc * 0.05
    t.dyn.x[:], t.dyn.y[:], t.dyn.yaw[:] = c + 0.013, c - 0.017, 0.0
    # This group is pure GEOMETRY: given a pose, where do the waypoints
    # land. The 2026-08-23 pose lag would feed the descent a pose from up
    # to 400 ms ago - realistic on the robot, and exactly what makes this
    # measurement meaningless. Pinned off; the lag has its own group in
    # sim/tests/test_tank_task.py.
    t.set_pose_lag(False)
    t.set_vel_lag(False)
    for d in (t.drift_x, t.drift_y, t.drift_yaw):
        d[:] = 0.0

    bearings = torch.arange(n_dirs, dtype=torch.float32) \
        * (2.0 * math.pi / n_dirs)
    t.goals[:, 0, 0] = t.dyn.x + 3.0 * torch.cos(bearings)
    t.goals[:, 0, 1] = t.dyn.y + 3.0 * torch.sin(bearings)
    t.n_goals[:] = 1
    t.goal_i[:] = 0

    # the accumulated grid is EMPTY - an empty observed map plans an empty
    # room, which is exactly the scene the sweep wants
    t.grid.reset_idx(torch.arange(n_dirs))
    t._replan()

    worst = 0.0
    for k in range(2):
        dx = t.wp[:, k, 0] - t.dyn.x
        dy = t.wp[:, k, 1] - t.dyn.y
        got = torch.atan2(dy, dx)
        for e in range(n_dirs):
            worst = max(worst, ang_err_deg(float(got[e]),
                                           float(bearings[e])))
    check(f"all {n_dirs} bearings x 2 lookaheads stay within {TOL_DEG:.0f} "
          f"deg of the goal bearing", worst < TOL_DEG,
          f"worst {worst:.3f} deg")

    d1 = torch.hypot(t.wp[:, 0, 0] - t.dyn.x, t.wp[:, 0, 1] - t.dyn.y)
    d2 = torch.hypot(t.wp[:, 1, 0] - t.dyn.x, t.wp[:, 1, 1] - t.dyn.y)
    check("waypoint 1 sits at its 0.5 m lookahead",
          float((d1 - 0.5).abs().max()) < 0.02,
          f"max off {float((d1 - 0.5).abs().max()):.4f} m")
    check("waypoint 2 sits at its 1.2 m lookahead",
          float((d2 - 1.2).abs().max()) < 0.02,
          f"max off {float((d2 - 1.2).abs().max()):.4f} m")
    check("none is flagged final at 3 m from the goal",
          not bool(t.wp_final.any()))

    # near-goal degeneration: goal inside the second lookahead
    t.goals[:, 0, 0] = t.dyn.x + 0.8 * torch.cos(bearings)
    t.goals[:, 0, 1] = t.dyn.y + 0.8 * torch.sin(bearings)
    t._replan()
    d1 = torch.hypot(t.wp[:, 0, 0] - t.dyn.x, t.wp[:, 0, 1] - t.dyn.y)
    d2 = torch.hypot(t.wp[:, 1, 0] - t.dyn.x, t.wp[:, 1, 1] - t.dyn.y)
    check("a 0.8 m goal clamps waypoint 2 to the goal and flags final",
          bool(t.wp_final.all()) and float((d2 - 0.8).abs().max()) < 0.05,
          f"d2 max off {float((d2 - 0.8).abs().max()):.4f} m")
    check("while waypoint 1 stays at its 0.5 m lookahead",
          float((d1 - 0.5).abs().max()) < 0.02)


def main():
    print("=" * 74)
    print("waypoint bearing - the generator itself, asserted, both stacks")
    print("=" * 74)
    test_numpy()
    test_torch()
    print("\n" + "=" * 74)
    if FAILED:
        print(f"FAILED: {len(FAILED)} check(s)")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
