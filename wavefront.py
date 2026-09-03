"""Wavefront geodesic planner - shared by the simulator and the robot.

This is the piece both halves of the project depend on. It answers one
question: for every cell in the map, how far is it to the goal GOING AROUND
the obstacles, not through them.

That single field does three jobs:

  1. NAVIGATION. Walk downhill from where the robot is and you have the
     shortest route to the goal. Sample a point a fixed distance along that
     route and you have the waypoint the policy chases.
  2. THE REWARD. The drop in this value per control step is the geodesic
     progress reward. Euclidean distance makes driving around a wall look
     like negative progress, which is the mechanism behind the 550-step
     local trap. This does not.
  3. STUCK DETECTION. If the value has not decreased in N seconds, the
     robot is not making progress toward the goal, whatever it is doing.

WHY A WAVEFRONT AND NOT A*
--------------------------
A* finds one path from one start. A wavefront finds the distance from EVERY
cell at once, which is what the reward needs, and it is a sequence of
min-plus relaxations over the whole grid rather than a priority queue. That
form parallelises across thousands of simulation environments on the GPU,
where a per-environment A* does not. On the robot it is one small numpy
array and runs in milliseconds.

THE METRIC
----------
8-connected, orthogonal steps cost 1 cell and diagonal steps cost sqrt(2).
Relaxing to convergence gives exactly the same answer as Dijkstra on that
graph, which is what `tests/test_wavefront.py` checks. The 8-connected
metric overestimates true Euclidean path length by at most about 8 percent
on pure diagonals; that is uniform enough not to distort the reward.

UNITS AND FRAMES
----------------
Everything public is in metres, in the map frame (the home dock frame on the
robot). `GridSpec` converts. Cell (0, 0) is the bottom-left corner of the
map, indexed as `grid[row, col]` = `grid[iy, ix]`.

Unreachable cells, and obstacle cells, hold `INF`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

INF = np.float32(np.inf)
DIAG = math.sqrt(2.0)

# The eight neighbour offsets, as (dy, dx, step cost in cells).
NEIGHBOURS: Tuple[Tuple[int, int, float], ...] = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, DIAG), (-1, 1, DIAG), (1, -1, DIAG), (1, 1, DIAG),
)


# --------------------------------------------------------------------------
# grid geometry
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GridSpec:
    """Maps between world metres and cell indices.

    `origin` is the world coordinate of the CENTRE of cell (0, 0).
    """

    res: float          # metres per cell, e.g. 0.10 for the planning grid
    origin_x: float
    origin_y: float
    width: int          # cells along x
    height: int         # cells along y

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(round((x - self.origin_x) / self.res))
        iy = int(round((y - self.origin_y) / self.res))
        return ix, iy

    def cell_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return (self.origin_x + ix * self.res,
                self.origin_y + iy * self.res)

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.width and 0 <= iy < self.height


# --------------------------------------------------------------------------
# obstacle inflation
# --------------------------------------------------------------------------

def disc_offsets(radius_cells: float) -> List[Tuple[int, int]]:
    """Every (dy, dx) whose centre lies within `radius_cells` of the origin."""
    r = int(math.ceil(radius_cells))
    out = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= radius_cells * radius_cells + 1e-9:
                out.append((dy, dx))
    return out


def inflate(occupied: np.ndarray, radius_cells: float) -> np.ndarray:
    """Grow obstacles by the robot footprint so the path is drivable.

    Exact disc dilation by OR-ing shifted copies. The structuring element is
    tiny at planning resolution (0.18 m footprint on a 0.10 m grid is under
    two cells), so this is far cheaper than a distance transform.

    Planning with an inflated map and driving the CENTRE of the robot down
    the result is what keeps the route clear of walls. The policy still owns
    fine clearance; this only stops the planner routing through a 5 cm gap.
    """
    occ = np.asarray(occupied, dtype=bool)
    if radius_cells <= 0.0:
        return occ.copy()
    h, w = occ.shape
    out = np.zeros_like(occ)
    for dy, dx in disc_offsets(radius_cells):
        # Source window shifted by (dy, dx), clipped at the border.
        ys0, ys1 = max(0, -dy), min(h, h - dy)
        xs0, xs1 = max(0, -dx), min(w, w - dx)
        if ys0 >= ys1 or xs0 >= xs1:
            continue
        out[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx] |= occ[ys0:ys1, xs0:xs1]
    return out


# --------------------------------------------------------------------------
# the wavefront itself
# --------------------------------------------------------------------------

def wavefront(blocked: np.ndarray,
              goals: Sequence[Tuple[int, int]],
              max_iters: Optional[int] = None) -> np.ndarray:
    """Geodesic distance IN CELLS from every free cell to the nearest goal.

    `blocked` is a bool array, True where the robot cannot be (already
    inflated). `goals` is a sequence of (ix, iy). Blocked and unreachable
    cells come back as INF.

    Implemented as min-plus relaxation: repeatedly replace each cell with the
    cheapest of itself and (neighbour + step cost), until nothing changes.
    Every iteration is eight shifted array minima, which is the form that
    ports directly to a batched GPU kernel.
    """
    blocked = np.asarray(blocked, dtype=bool)
    h, w = blocked.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)

    seeded = False
    for ix, iy in goals:
        if 0 <= ix < w and 0 <= iy < h and not blocked[iy, ix]:
            dist[iy, ix] = 0.0
            seeded = True
    if not seeded:
        return dist                      # goal unreachable or inside a wall

    if max_iters is None:
        # A shortest path visits each cell at most once, and one relaxation
        # sweep propagates at least one cell of path. This bound is generous
        # and only ever reached on pathological spirals.
        max_iters = 2 * (h + w) + 16

    big = np.float32(1e18)               # finite stand-in so inf+cost is sane
    for _ in range(max_iters):
        cur = np.where(np.isinf(dist), big, dist)
        best = cur
        for dy, dx, cost in NEIGHBOURS:
            shifted = np.full((h, w), big, dtype=np.float32)
            ys0, ys1 = max(0, -dy), min(h, h - dy)
            xs0, xs1 = max(0, -dx), min(w, w - dx)
            if ys0 >= ys1 or xs0 >= xs1:
                continue
            # value arriving at cell (y+dy, x+dx) from cell (y, x)
            shifted[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx] = (
                cur[ys0:ys1, xs0:xs1] + np.float32(cost))
            best = np.minimum(best, shifted)
        best[blocked] = big
        new = np.where(best >= big * 0.5, np.inf, best).astype(np.float32)
        if np.array_equal(np.isinf(new), np.isinf(dist)) and \
                np.allclose(np.where(np.isinf(new), 0.0, new),
                            np.where(np.isinf(dist), 0.0, dist),
                            rtol=0.0, atol=1e-6):
            dist = new
            break
        dist = new
    return dist


def distance_field_m(blocked: np.ndarray,
                     spec: GridSpec,
                     goals_world: Sequence[Tuple[float, float]]) -> np.ndarray:
    """`wavefront` in metres, taking world-frame goals."""
    cells = [spec.world_to_cell(gx, gy) for gx, gy in goals_world]
    return wavefront(blocked, cells) * np.float32(spec.res)


# --------------------------------------------------------------------------
# reading a route out of the field
# --------------------------------------------------------------------------

def descend(dist: np.ndarray,
            start: Tuple[int, int],
            max_steps: Optional[int] = None) -> List[Tuple[int, int]]:
    """Walk downhill from `start` to the goal. Returns a list of (ix, iy).

    A true distance field has no local minima away from the goal, so this
    always terminates at a goal cell when one is reachable. Returns [] if the
    start is blocked or cut off.
    """
    h, w = dist.shape
    ix, iy = start
    if not (0 <= ix < w and 0 <= iy < h) or not np.isfinite(dist[iy, ix]):
        return []
    if max_steps is None:
        max_steps = 4 * (h + w)

    path = [(ix, iy)]
    for _ in range(max_steps):
        if dist[iy, ix] <= 0.0:
            break
        best = dist[iy, ix]
        nxt = None
        for dy, dx, _cost in NEIGHBOURS:
            jx, jy = ix + dx, iy + dy
            if 0 <= jx < w and 0 <= jy < h and dist[jy, jx] < best:
                best = dist[jy, jx]
                nxt = (jx, jy)
        if nxt is None:
            break                        # already at a minimum
        ix, iy = nxt
        path.append((ix, iy))
    return path


def line_clear(blocked: np.ndarray,
               spec: GridSpec,
               a: Tuple[float, float],
               b: Tuple[float, float]) -> bool:
    """True when the straight world-frame segment a->b crosses no blocked
    cell. Sampled at half-cell steps, so nothing a cell wide can be stepped
    over. The segment's own start cell is not tested - the robot may sit
    fractionally inside an inflated cell without that poisoning every
    shortcut."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy)
    n = max(2, int(math.ceil(d / (0.5 * spec.res))))
    t = np.arange(1, n + 1, dtype=np.float32) / np.float32(n)
    xs = a[0] + t * dx
    ys = a[1] + t * dy
    ix = np.round((xs - spec.origin_x) / spec.res).astype(np.int64)
    iy = np.round((ys - spec.origin_y) / spec.res).astype(np.int64)
    inside = ((ix >= 0) & (ix < spec.width) & (iy >= 0) & (iy < spec.height))
    if not inside.all():
        return False
    return not bool(np.asarray(blocked, dtype=bool)[iy, ix].any())


def string_pull(pts: List[Tuple[float, float]],
                spec: GridSpec,
                robot_xy: Tuple[float, float],
                blocked: Optional[np.ndarray]
                ) -> List[Tuple[float, float]]:
    """Re-anchor a raw octile route at the furthest point the robot can SEE.

    The octile field makes "all diagonal, then all straight" cost exactly the
    same as the straight line, so steepest descent emits a dog-leg even in a
    completely empty room - measured up to 35 deg off the true goal bearing
    (chnages.md section 1, CLAUDE.md 13.1). Re-anchoring collapses it to the
    exact goal bearing in free space and cuts corners exactly as close as the
    inflation allows.

    The route's END is tested first, so an empty room costs exactly one
    line_clear call. The result is robot -> that point -> the rest of the
    route, which keeps the second waypoint announcing the NEXT bend when the
    shortcut point is nearer than its lookahead.

    THIS IS A HELPER RATHER THAN INLINE BECAUSE IT HAD TWO CALLERS AND ONLY
    ONE OF THEM APPLIED IT. 13.1's fix went into both WAYPOINT generators and
    was never applied to `world_planner.Plan.path`, the polyline the console
    draws - so for months the console drew a dog-leg (measured 0.628 m off
    the straight line, first-0.5 m bearing up to 35.0 deg) beside waypoints
    that were straight to within 3.01 deg. The picture and the behaviour
    disagreed, and the picture is what a human reasons from.
    """
    if blocked is None or len(pts) <= 1:
        return pts
    for k in range(len(pts) - 1, 0, -1):
        if line_clear(blocked, spec, robot_xy, pts[k]):
            return [robot_xy, pts[k]] + pts[k + 1:]
    return pts


def waypoints(dist: np.ndarray,
              spec: GridSpec,
              robot_xy: Tuple[float, float],
              lookaheads: Iterable[float] = (0.5, 1.2),
              blocked: Optional[np.ndarray] = None
              ) -> List[Tuple[float, float]]:
    """The waypoints the policy chases, in world metres.

    Walks the route from the robot and samples it at each lookahead
    distance. Two lookaheads is the design (see RETRAIN_PLAN section C): the
    first is where to go, the second is which way the route bends after that,
    which is what lets the tank take a corner in one arc instead of stopping
    to turn.

    `blocked` (the SAME inflated grid the wavefront ran on) enables the
    LINE-OF-SIGHT STRING PULL: the raw descent is octile, so in open space
    it emits a dog-leg ("all diagonal, then all straight" costs the same as
    the straight line) and the waypoint bearing was measured up to 35 deg
    off the goal in a COMPLETELY EMPTY room (chnages.md section 1). With
    blocked supplied, the route is re-anchored at the furthest point whose
    straight line from the robot is clear, which collapses the dog-leg to
    the exact goal bearing in free space and cuts corners exactly as close
    as the inflation allows. Pass it everywhere; the None default only
    preserves old call sites. The simulator's _descend_waypoints applies the
    identical rule, and tests/test_waypoint_bearing.py holds both under
    3 deg of empty-room bearing error.

    If the route is shorter than a lookahead, that waypoint clamps to the
    goal, so the last stretch degenerates gracefully to "drive at the goal".
    Returns [] if there is no route.
    """
    start = spec.world_to_cell(*robot_xy)
    path = descend(dist, start)
    if not path:
        return []

    pts = [spec.cell_to_world(ix, iy) for ix, iy in path]

    pts = string_pull(pts, spec, robot_xy, blocked)

    # Cumulative arc length along the route, in metres.
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]

    out = []
    for want in lookaheads:
        if want >= total:
            out.append(pts[-1])
            continue
        # First point at or past `want`, then interpolate back onto it.
        k = int(np.searchsorted(cum, want, side="left"))
        k = max(1, min(k, len(pts) - 1))
        span = cum[k] - cum[k - 1]
        t = 1.0 if span <= 1e-9 else (want - cum[k - 1]) / span
        ax, ay = pts[k - 1]
        bx, by = pts[k]
        out.append((ax + t * (bx - ax), ay + t * (by - ay)))
    return out


# --------------------------------------------------------------------------
# frontier detection, for the mapping phase
# --------------------------------------------------------------------------

def frontiers(known_free: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """Cells that are known-free and touch unknown space.

    These are the places worth driving to in order to learn something new,
    and they are what the exploration loop plans toward. Exploration is
    finished when none remain reachable.
    """
    free = np.asarray(known_free, dtype=bool)
    unk = np.asarray(unknown, dtype=bool)
    touching = np.zeros_like(unk)
    for dy, dx, _cost in NEIGHBOURS:
        ys0, ys1 = max(0, -dy), min(unk.shape[0], unk.shape[0] - dy)
        xs0, xs1 = max(0, -dx), min(unk.shape[1], unk.shape[1] - dx)
        if ys0 >= ys1 or xs0 >= xs1:
            continue
        touching[ys0:ys1, xs0:xs1] |= unk[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
    return free & touching


# --------------------------------------------------------------------------
# batched version for the simulator
# --------------------------------------------------------------------------

def wavefront_torch(blocked, goal_ix, goal_iy, max_iters: Optional[int] = None,
                    check_every: int = 1):
    """Batched wavefront on the GPU, for computing the reward across envs.

    `blocked` is a bool tensor (B, H, W); `goal_ix` / `goal_iy` are long
    tensors (B,). Returns float32 (B, H, W) of distances in CELLS, with
    `inf` for blocked and unreachable.

    Identical algorithm and identical answers to `wavefront`, which
    `tests/test_wavefront.py` asserts directly. Keeping one algorithm across
    sim and robot is deliberate: it removes a whole class of transfer bug.

    `check_every` tests convergence only every that many sweeps. The result
    is IDENTICAL - a converged field does not change under further sweeps -
    but each test is a GPU synchronisation, and at one per sweep the syncs
    dominate the whole computation when this runs inside a training step.
    The default of 1 preserves the original behaviour exactly.
    """
    import torch                          # optional dependency

    blocked = blocked.bool()
    b, h, w = blocked.shape
    dev = blocked.device
    big = 1e18

    dist = torch.full((b, h, w), big, dtype=torch.float32, device=dev)
    bi = torch.arange(b, device=dev)
    ok = (~blocked[bi, goal_iy, goal_ix])
    dist[bi[ok], goal_iy[ok], goal_ix[ok]] = 0.0

    if max_iters is None:
        max_iters = 2 * (h + w) + 16

    # Each sweep reads the 8 neighbours as VIEWS of one padded copy instead
    # of materialising 8 shifted tensors: identical arithmetic (the
    # neighbour set is symmetric, so reading dist[c + d] equals the original
    # write to dist[c] from dist[c - d]), a third of the kernel launches.
    import torch.nn.functional as F
    for it in range(max_iters):
        p = F.pad(dist, (1, 1, 1, 1), value=big)
        best = dist
        for dy, dx, cost in NEIGHBOURS:
            sh = p[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            best = torch.minimum(best, sh + cost)
        best = best.masked_fill(blocked, big)
        if (it + 1) % check_every == 0 and torch.equal(best, dist):
            break
        dist = best

    return dist.masked_fill(dist >= big * 0.5, float("inf"))


__all__ = [
    "GridSpec", "INF", "NEIGHBOURS",
    "inflate", "disc_offsets",
    "wavefront", "distance_field_m", "wavefront_torch",
    "descend", "waypoints", "frontiers", "line_clear", "string_pull",
]
