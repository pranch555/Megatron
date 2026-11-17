"""Arrival at the END OF THE ROUTE when the planner has had to move the goal.

drive_v3_2026-11-09_23-57-28, leg 2 (CLAUDE.md 48): the goal was set at 18 s
on a spot that was free. As the AMR closed in, the wall beside it filled in,
the 2 s route refresh found the goal blocked and nudged the route's end
(4.85,-0.05) -> -0.15 -> -0.25, and the AMR sat within 0.25 m of that end for
16.4 s of a 27.6 s leg. Arrival was judged against the goal set at goto
alone, which it never came closer to than 0.280 m, so it stalled and was
cancelled. These groups run that through the REAL TankController and the
REAL background refresh, in both directions.
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                     # noqa: E402

import control_node_v3 as CN                           # noqa: E402
from ray_extractor_v2 import OccupancyGridV2          # noqa: E402
from tank_api import RuntimeConfig                     # noqa: E402
from world_map import OCCUPIED_AT, WorldMap            # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


class Src:
    pose = (0.0, 0.0, 0.0)
    t_odom = t_cloud = 0.0

    def poll(self):
        pass

    def take_cloud(self):
        return None

    def shutdown(self):
        pass


class Act:
    def set_wheel_speeds(self, wl, wr):
        pass

    def stop(self):
        return True


class Policy:
    """Only reached when the AMR has NOT arrived: it asks for nothing."""

    def step(self, *a, **k):
        return 0.0, 0.0


class Log:
    def __init__(self):
        self.events = []

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def step(self, **kw):
        pass


def room():
    """A 6 x 6 m room, walls only, as test_plan_cache builds it."""
    xs = np.arange(-3.0, 3.0, 0.02)
    walls = [np.stack([xs, np.full_like(xs, y)], 1) for y in (-3.0, 3.0)]
    walls += [np.stack([np.full_like(xs, x), xs], 1) for x in (-3.0, 3.0)]
    pts = np.concatenate(walls)
    xyz = np.concatenate([pts, np.full((len(pts), 1), 0.2)], 1)
    w, g = WorldMap(), OccupancyGridV2()
    for _ in range(6):
        g.update(xyz.astype(np.float32), (0.0, 0.0), 0.0)
    w.integrate_grid(g, (0.0, 0.0))
    return w


def paint(w, x, y, half):
    """An obstacle that has APPEARED in the planner's map, solid."""
    x0, y0 = w.world_to_cell(x - half, y - half)
    x1, y1 = w.world_to_cell(x + half, y + half)
    w.hits[y0:y1 + 1, x0:x1 + 1] = 2.0 * OCCUPIED_AT
    w.observed[y0:y1 + 1, x0:x1 + 1] = True


GOAL = (2.0, 0.0)
R = RuntimeConfig().arrival_radius


def setup(block):
    now = [0.0]
    log = Log()
    ctl = CN.TankController(Src(), Act(), Policy(), world=room(),
                            clock=lambda: now[0], logger=log)
    ctl.goal = GOAL
    ctl.arbiter.set_mode(CN.MODE_AUTO)
    ctl._replan((0.0, 0.0))                     # first build, goal free
    first = ctl.plan
    if block:
        paint(ctl.world, GOAL[0], GOAL[1], 0.15)  # the wall fills in
    now[0] += CN.FIELD_REBUILD_S                # the 2 s refresh is due
    ctl._replan((0.0, 0.0))
    job = ctl._route_job
    if job is not None:
        job[0].result(5.0)
    ctl._replan((0.0, 0.0))                     # pick up the refreshed route
    return ctl, log, first


def drive(ctl, x, y):
    _, _, phase = ctl._command_wheels(CN.MODE_AUTO, (x, y, 0.0), 0.0, 0.0, 1.0)
    return phase


print("== 1. the refresh moves the route's end when the goal becomes blocked ==")
ctl, log, first = setup(block=True)
end = ctl.plan.goal_xy
moved = math.hypot(end[0] - GOAL[0], end[1] - GOAL[1]) if end else 0.0
check("the first route was not nudged", first.ok and not first.nudged)
check("after the wall fills in, the refreshed route is nudged",
      ctl.plan.ok and ctl.plan.nudged, f"reason '{ctl.plan.reason}'")
check("and its end is further from the goal than the arrival radius, as on "
      "the drive", moved > R, f"end {end}, {moved:.2f} m from the goal, "
      f"radius {R}")

print("\n== 2. reaching that end IS arriving ==")
a = math.atan2(GOAL[1] - end[1], GOAL[0] - end[0])
x, y = end[0] - 0.10 * math.cos(a), end[1] - 0.10 * math.sin(a)
phase = drive(ctl, x, y)
ev = [kw for k, kw in log.events if k == "arrived"]
check("within the radius of the route's end, outside it of the goal: arrived",
      phase == "arrived", f"{math.hypot(x - GOAL[0], y - GOAL[1]):.2f} m from "
      f"the goal, 0.10 m from the end, phase {phase}")
check("logged as at the route's end, with the distance to the goal",
      bool(ev) and ev[-1].get("at") == "route_end"
      and abs(ev[-1]["goal_m"] - math.hypot(x - GOAL[0], y - GOAL[1])) < 1e-3,
      f"{ev[-1] if ev else None}")
check("and the AMR goes IDLE with no goal", ctl.goal is None
      and ctl.arbiter.mode == CN.MODE_IDLE, f"mode {ctl.arbiter.mode}")

print("\n== 3. and only then ==")
ctl, log, _ = setup(block=False)
x, y = GOAL[0] - (R + 0.05), GOAL[1]
phase = drive(ctl, x, y)
check("route NOT moved, outside the radius of the goal: not arrived",
      phase != "arrived" and ctl.goal is not None,
      f"{R + 0.05:.2f} m short, phase {phase}")
ctl, log, _ = setup(block=True)
end = ctl.plan.goal_xy
phase = drive(ctl, end[0] - 0.60, end[1])
check("route moved, but the AMR near neither point: not arrived",
      phase != "arrived" and ctl.goal is not None, f"phase {phase}")

print("\n== 4. the ordinary arrival is unchanged ==")
ctl, log, _ = setup(block=False)
phase = drive(ctl, GOAL[0] - 0.10, GOAL[1])
ev = [kw for k, kw in log.events if k == "arrived"]
check("within the radius of the goal: arrived, logged as at the goal",
      phase == "arrived" and bool(ev) and ev[-1].get("at") == "goal", f"{ev}")

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
