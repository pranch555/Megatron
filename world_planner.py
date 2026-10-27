"""world_planner.py - routes over the WHOLE room map, not the rolling window.

`control_node_v2.plan_waypoints` plans on the 8 m rolling grid. That is fine
when the goal is a few metres ahead and hopeless the moment an operator clicks
somewhere across the room: a goal outside the window gets clipped to the window
edge, so the tank drives at the wall between it and the goal rather than around
through the door. Its own comment says so.

This plans on `world_map.WorldMap` instead, which remembers, so:

  - a click anywhere in a surveyed room produces a real route
  - the route can leave the sensor's current view and come back
  - "unreachable" is an answer the UI can be given, with a reason

CONTROL_API.md: `goto` MUST be able to say no. Silently accepting an impossible
goal and then sitting there is the worst possible behaviour, so every refusal
here carries a reason string meant to be shown to a human.

UNKNOWN SPACE IS OPTIMISTICALLY FREE by default. A robot that refuses to plan
through anything it has not already seen can never enter a room it has not
already entered, which makes exploration impossible and the first drive after
boot impossible too. The rolling grid, the rays and safety.py are what deal
with what is actually there. `plan_through_unknown=False` is available for a
fully surveyed room where the operator wants the stricter behaviour.

The planning grid is 10 cm while the map is 5 cm, matching sim/tank_task.py.
Coarsening is by ANY: a 10 cm cell is blocked if any 5 cm cell inside it is.
That is the conservative direction and it is what the policy trained against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import wavefront as wf
from world_map import OCCUPIED, UNKNOWN, WorldMap

PLAN_RES_M = 0.10
FOOTPRINT_RADIUS_M = 0.1797        # sim/tank_spec_sim.py, from the tape measure
PATH_POINT_SPACING_M = 0.20        # decimation for the wire, not for driving
GOAL_NUDGE_M = 0.40                # how far to look for a clear cell nearby


@dataclass
class Plan:
    ok: bool = False
    reason: str = ""
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    path: List[Tuple[float, float]] = field(default_factory=list)
    geodesic_m: float = float("inf")
    goal_xy: Optional[Tuple[float, float]] = None      # possibly nudged
    nudged: bool = False


@dataclass
class PlanField:
    """The coarsened, inflated, masked grid plus its lattice. Built once per
    planning tick and reused by the router and the frontier picker, because
    the inflation is the expensive part and both want the same answer."""
    blocked: np.ndarray
    unknown: np.ndarray
    free: np.ndarray
    spec: wf.GridSpec


def build_field(world: WorldMap, *, footprint_m: float = FOOTPRINT_RADIUS_M,
                geofence=None, through_unknown: bool = True,
                plan_res: float = PLAN_RES_M) -> PlanField:
    codes = world.codes()
    h, w = codes.shape
    f = max(1, int(round(plan_res / world.res)))
    mh, mw = h // f, w // f
    if mh < 2 or mw < 2:
        raise ValueError("world map is smaller than two planning cells")

    blocks = codes[:mh * f, :mw * f].reshape(mh, f, mw, f)
    occ = (blocks == OCCUPIED).any(axis=(1, 3))
    # Unknown only if the WHOLE coarse cell is unknown. A cell with one
    # observed corner has been looked at, and calling it unknown would grow
    # phantom no-go zones along every sweep boundary.
    unk = (blocks == UNKNOWN).all(axis=(1, 3))

    ox, oy = world.origin
    spec = wf.GridSpec(res=plan_res,
                       origin_x=ox + 0.5 * plan_res,
                       origin_y=oy + 0.5 * plan_res,
                       width=mw, height=mh)

    blocked = wf.inflate(occ, footprint_m / plan_res)
    if not through_unknown:
        blocked |= unk
    if geofence is not None and getattr(geofence, "type", "none") != "none":
        blocked |= ~_fence_mask(geofence, spec)
    return PlanField(blocked=blocked, unknown=unk, free=~(blocked | unk),
                     spec=spec)


def _fence_mask(geofence, spec: wf.GridSpec) -> np.ndarray:
    """True where a cell CENTRE is inside the fence.

    The planner masks cells outside the fence as blocked, so no route ever
    leaves it - CONTROL_API.md. Cell centres rather than corners: a cell whose
    centre is out is one the robot centre must not occupy.
    """
    ix = np.arange(spec.width, dtype=np.float64)
    iy = np.arange(spec.height, dtype=np.float64)
    xs = spec.origin_x + ix * spec.res
    ys = spec.origin_y + iy * spec.res
    gx, gy = np.meshgrid(xs, ys)
    if geofence.type == "circle":
        return ((gx - geofence.cx) ** 2 + (gy - geofence.cy) ** 2) <= geofence.r ** 2
    if geofence.type == "polygon":
        pts = np.asarray(geofence.points, dtype=np.float64)
        inside = np.zeros(gx.shape, dtype=bool)
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            straddles = (yi > gy) != (yj > gy)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = (xj - xi) * (gy - yi) / (yj - yi + 1e-18) + xi
            inside ^= straddles & (gx < xc)
            j = i
        return inside
    return np.ones(gx.shape, dtype=bool)


def _nearest_free(field: PlanField, ix: int, iy: int,
                  radius_m: float) -> Optional[Tuple[int, int]]:
    """The closest cell to (ix, iy) the robot centre could actually occupy.

    A click lands on a pixel, and a human aiming at the middle of a doorway
    will regularly land one cell inside the inflated wall. Nudging by up to
    `radius_m` is the difference between "it just works" and "it says no for
    reasons the operator cannot see". Beyond that it is a real refusal.
    """
    ok = ~field.blocked
    h, w = ok.shape
    r = int(math.ceil(radius_m / field.spec.res))
    best, best_d2 = None, None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < w and 0 <= jy < h) or not ok[jy, jx]:
                continue
            d2 = dx * dx + dy * dy
            if best_d2 is None or d2 < best_d2:
                best, best_d2 = (jx, jy), d2
    return best


@dataclass
class RouteField:
    """A goal-anchored geodesic field, and everything derived from the GOAL
    rather than from where the robot is standing.

    THIS EXISTS TO BE CACHED. `wf.distance_field_m` is 97% of the cost of a
    replan (measured on a real 8 m map: build_field 0.73 ms, plan_to 22.2 ms)
    and it depends only on the inflated grid and the goal - NOT on the robot.
    The descent that has to follow the robot is 0.4-1.4 ms. Splitting them is
    what lets the control loop re-anchor its waypoints every cycle without
    paying for a wavefront every cycle, which is exactly what the simulator
    already does: sim/tank_task rebuilds its plan field every
    S.REPLAN_PERIOD_S (2.0 s) and descends at WAYPOINT_EVERY (10 Hz).

    `key` is what the field is valid FOR. The map can pad and recentre under
    a cached field (world_map.py:215 moves `_ox`), so the grid origin and
    shape are part of it, not just the goal.
    """
    field: PlanField
    dist: np.ndarray
    goal_cell_xy: Tuple[float, float]
    nudged: bool
    key: tuple


def route_key(world: WorldMap, goal_xy, geofence, through_unknown: bool
              ) -> tuple:
    """What a RouteField is valid for. Any change here invalidates the cache."""
    ox, oy = world.origin
    shape = world.codes().shape
    fence = None if geofence is None else (
        getattr(geofence, "type", "none"), repr(geofence))
    return (round(float(goal_xy[0]), 4), round(float(goal_xy[1]), 4),
            round(ox, 6), round(oy, 6), shape, fence, bool(through_unknown))


def same_goal(key_a: Optional[tuple], key_b: Optional[tuple]) -> bool:
    """Whether two route keys are for the same goal, geofence and
    through-unknown flag, whatever the map did in between.

    A field whose MAP part is stale (the world padded or recentred under it)
    is still a correct route to the right place: `route_from` converts
    through the field's own spec, so it indexes its own cells. It is only a
    route to the WRONG place when this returns False. Written beside
    `route_key` so the two cannot drift: indices 0, 1, 5, 6 are the goal x,
    goal y, fence and flag of the tuple built just above.
    """
    if key_a is None or key_b is None:
        return False
    return (key_a[0], key_a[1], key_a[5], key_a[6]) == \
        (key_b[0], key_b[1], key_b[5], key_b[6])


def build_route(world: WorldMap, goal_xy, *,
                footprint_m: float = FOOTPRINT_RADIUS_M, geofence=None,
                through_unknown: bool = True,
                field: Optional[PlanField] = None,
                key: Optional[tuple] = None
                ) -> Tuple[Optional[RouteField], str]:
    """The EXPENSIVE half: inflate the map and flood the geodesic from the
    goal. Returns (None, reason) for every way a goal can be unroutable.

    Given BOTH `field` and `key`, `world` is never read, which is what lets
    the control node run this on another thread while the map keeps
    changing: it builds the field and the key on the control thread (about
    3 ms) and hands only those over (CLAUDE.md 39.6)."""
    if field is None:
        field = build_field(world, footprint_m=footprint_m, geofence=geofence,
                            through_unknown=through_unknown)
    spec = field.spec

    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    if geofence is not None and getattr(geofence, "type", "none") != "none" \
            and not geofence.contains(gx, gy):
        return None, "outside the geofence"

    gix, giy = spec.world_to_cell(gx, gy)
    if not spec.in_bounds(gix, giy):
        return None, "outside the mapped area"

    nudged = False
    if field.blocked[giy, gix]:
        alt = _nearest_free(field, gix, giy, GOAL_NUDGE_M)
        if alt is None:
            return None, "that spot is inside an obstacle"
        gix, giy = alt
        nudged = True
    goal_cell_xy = spec.cell_to_world(gix, giy)

    dist = wf.distance_field_m(field.blocked, spec, [goal_cell_xy])
    if key is None:
        key = route_key(world, goal_xy, geofence, through_unknown)
    return RouteField(field=field, dist=dist, goal_cell_xy=goal_cell_xy,
                      nudged=nudged, key=key), ""


def route_from(rf: RouteField, robot_xy,
               lookaheads: Sequence[float] = (0.5, 1.2)) -> Plan:
    """The CHEAP half: read the geodesic under the robot and re-anchor the
    waypoints to where it is standing NOW. Safe to call every control step."""
    spec = rf.field.spec
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    rix, riy = spec.world_to_cell(rx, ry)
    if not spec.in_bounds(rix, riy):
        return Plan(reason="the robot is outside the mapped area")

    geo = float(rf.dist[riy, rix])
    if not np.isfinite(geo):
        # The robot standing inside its own inflated footprint against a wall
        # is the common cause, and it reads identically to a walled-off goal.
        if rf.field.blocked[riy, rix]:
            return Plan(reason="the robot is boxed in; back it off manually")
        return Plan(reason="no route - it is walled off")

    cells = wf.descend(rf.dist, (rix, riy))
    # THE DRAWN PATH IS STRING PULLED TOO, and it was not until 2026-09-03.
    # `path` has exactly one consumer, the state snapshot the console draws,
    # so a raw octile `path` cannot steer anything - but it is what a human
    # reads to decide whether the planner is sane. Measured in an empty map:
    # the raw polyline sat up to 0.628 m off the straight line with its first
    # 0.5 m bearing up to 35.0 deg out, while the waypoints beside it were
    # within 3.01 deg. Pulled, the deviation is 0.050 m, which is half a plan
    # cell and irreducible at PLAN_RES_M.
    pts = wf.string_pull([spec.cell_to_world(cx, cy) for cx, cy in cells],
                         spec, (rx, ry), rf.field.blocked)
    path = _decimate(pts)
    # blocked enables the line-of-sight string pull: without it the octile
    # descent hands the follower a 45 deg dog-leg even in open space, up to
    # 35 deg off the true goal bearing (chnages.md section 1).
    wps = wf.waypoints(rf.dist, spec, (rx, ry), lookaheads,
                       blocked=rf.field.blocked)
    if len(wps) < 2:
        # A route exists but is under one cell long: the tank is already there.
        wps = [rf.goal_cell_xy, rf.goal_cell_xy]
    return Plan(ok=True, waypoints=[tuple(p) for p in wps], path=path,
                geodesic_m=geo, goal_xy=rf.goal_cell_xy, nudged=rf.nudged)


def plan_to(world: WorldMap, robot_xy, goal_xy, *,
            footprint_m: float = FOOTPRINT_RADIUS_M, geofence=None,
            through_unknown: bool = True, field: Optional[PlanField] = None,
            lookaheads: Sequence[float] = (0.5, 1.2)) -> Plan:
    """Route from the robot to a world-frame goal. Never raises on a bad goal;
    it returns `ok=False` with a reason, which is what the UI shows.

    Kept as the one-shot form, and it is exactly build_route + route_from, so
    every existing caller and test is unaffected. The control node uses the
    two halves separately so it can cache the expensive one.
    """
    rf, reason = build_route(world, goal_xy, footprint_m=footprint_m,
                             geofence=geofence,
                             through_unknown=through_unknown, field=field)
    if rf is None:
        return Plan(reason=reason)
    return route_from(rf, robot_xy, lookaheads)


def _decimate(pts: List[Tuple[float, float]],
              spacing: float = PATH_POINT_SPACING_M) -> List[Tuple[float, float]]:
    """Thin a cell-by-cell route for the wire. Endpoints always survive: a
    route drawn short of its own goal looks like a planner bug."""
    if len(pts) < 3:
        return list(pts)
    out = [pts[0]]
    for p in pts[1:-1]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= spacing:
            out.append(p)
    out.append(pts[-1])
    return out


# ---------------------------------------------------------------------------
# exploration
# ---------------------------------------------------------------------------

def frontier_goal(world: WorldMap, robot_xy, *,
                  footprint_m: float = FOOTPRINT_RADIUS_M, geofence=None,
                  field: Optional[PlanField] = None,
                  min_travel_m: float = 0.4
                  ) -> Tuple[Optional[Tuple[float, float]], Dict[str, Any]]:
    """The nearest worthwhile frontier, by GEODESIC distance, and a status dict.

    Geodesic, not straight line. The nearest frontier as the crow flies is
    routinely on the far side of the wall the robot is standing next to, and
    chasing it makes the tank oscillate along that wall forever.

    Frontiers are always planned through unknown space - refusing to would
    make every frontier unreachable by construction, which is the definition
    of an exploration loop that never explores.
    """
    if field is None:
        field = build_field(world, footprint_m=footprint_m, geofence=geofence,
                            through_unknown=True)
    spec = field.spec
    front = wf.frontiers(field.free, field.unknown)
    n_front = int(front.sum())
    status = {"active": True, "frontiers_left": n_front,
              "pct_complete": float(1.0 - world.unknown_mask().mean())}
    if n_front == 0:
        status["active"] = False
        return None, status

    rix, riy = spec.world_to_cell(float(robot_xy[0]), float(robot_xy[1]))
    if not spec.in_bounds(rix, riy):
        return None, status
    # One wavefront FROM THE ROBOT gives the geodesic distance to every
    # frontier at once; N wavefronts to N frontiers would be absurd.
    dist = wf.distance_field_m(field.blocked, spec, [(float(robot_xy[0]),
                                                     float(robot_xy[1]))])
    d = np.where(front, dist, np.inf)
    d[~np.isfinite(d)] = np.inf
    # Ignore frontiers under the robot's nose: it is standing on the edge of
    # its own unobserved rear arc, and driving 5 cm does not fix that.
    d[d < min_travel_m] = np.inf
    if not np.isfinite(d).any():
        status["active"] = False
        return None, status
    iy, ix = np.unravel_index(int(np.argmin(d)), d.shape)
    status["frontier_distance_m"] = float(d[iy, ix])
    return spec.cell_to_world(int(ix), int(iy)), status


__all__ = ["Plan", "PlanField", "build_field", "plan_to", "frontier_goal",
           "PLAN_RES_M", "FOOTPRINT_RADIUS_M"]
