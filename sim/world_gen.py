"""world_gen.py - procedural rooms for training, and the map that lies.

The zero-shot gap on the scanned room was traced to a training distribution
with **no enclosing walls and no concave corners**. The old world was boxes
floating in an open plane, so the policy never met a wall it had to follow, a
corner it could get trapped in, or a doorway it had to line up for.

This generates rooms instead, on the same `(B, n, n)` cell lattice that
`sim_grid.py` and `footprint.py` already use.

TWO GRIDS, AND THEY DISAGREE ON PURPOSE
---------------------------------------
    self.truth   what the LiDAR sees and what the robot collides with
    self.map     what the planner routes on

Above level 6 they differ, because the stored map is always wrong in a real
building: boxes move, doors close, chairs get left out. That disagreement is
the entire reason for keeping a reactive policy underneath a planner, so it has
to be in the training distribution rather than discovered on deployment.

CURRICULUM (plan L.6). Each level contains every level below it:

    0  open room, perimeter walls only
    1  + a partition wall with a doorway
    2  + wall-adjacent clutter
    3  + a concave corner / alcove
    4  + thin obstacles, one cell wide (hard to SEE, see thin_mask)
    5  + dynamic obstacles
    6  + map disagreement: real obstacles MISSING from the map
    7  + phantom obstacles present in the map but not in reality

Level 4 matters more than it looks. Chair and table legs are 3-5 cm, which is
one 5 cm cell or none, they sit squarely in the sensing band, and they are the
classic indoor-robot killer. They are the strongest argument for the narrow
fan's 3.00 deg spacing, and for the thin-obstacle sensing dropout
(S.THIN_HIT_PROB): the real rosette only grazes a leg about one scan in
five, so a leg confirms far more slowly than a wall.

Generation is a per-environment loop in numpy, because room layout is branchy
and vectorising it would obscure it for no gain: it runs on reset, not every
step. Dynamic obstacles ARE stepped every frame, and that part is vectorised.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch

from . import tank_spec_sim as S

# ROOM SIZES. Were 3.0 to 7.5, chosen to "bracket the real scanned room
# (4.53 x 6.20 m) and go larger". That bracket was measured against the wrong
# room. The space the tank actually drives, from the pose extent of
# drive_v3_2026-08-24_20-33-56, is a CORRIDOR 2.44 m wide and 5.84 m long,
# and the operator reports the width as about 2.1 m. Nothing in the training
# set was ever narrower than 3.0 m on either side, so every drive has been
# out of distribution on the one dimension that decides how much room there
# is to turn around in.
#
# 1.8 m is the floor because the tank needs to be able to turn: the swept
# circle is 2 x SWEPT_RADIUS_M = 0.416 m across, and a 1.8 m room minus two
# 0.05 m walls leaves 1.70 m, so the tank can pivot anywhere in it with
# 0.64 m to spare on each side. Below about 1.6 m the goal sampler starts
# failing to place goals at SWEPT_RADIUS_M + 0.05 clearance.
ROOM_MIN_M = 1.8
ROOM_MAX_M = 7.5
WALL_CELLS = 1                      # a wall is one 5 cm cell thick

MAX_DYNAMIC = 4
# SLOWED 2026-08-18. Plan L.2 said "people walk at 0.5-1.5 m/s", but the tank's
# V_MAX is 0.31 m/s, so a 1.5 m/s mover was 5x faster than the tank and
# structurally unavoidable: it did not teach avoidance, it taught that
# collisions with red spheres are random. Indoors, near a small robot, people
# and pets slow down, pause and drift. 0.15-0.60 brackets the tank's own
# speed (0.5x to 2x), which is the band where the policy can actually do
# something about them. Also seen in the viewer: at 1.5 m/s the movers
# looked like they were teleporting.
DYN_SPEED_MS = (0.15, 0.60)
# RAMPED WITH LEVEL, 2026-08-20 (chnages.md item 4). Movers arrive at level
# 5, and dropping the full 0.15-0.60 band on the policy the moment they
# appear meant its first encounter could be with something twice its own
# top speed - unavoidable, and each such collision dumps unattributable
# penalty into the advantage estimates. The band now opens as the
# curriculum climbs, so avoidance is learnable before it is hard:
#   level 5   0.15-0.30   at or below the tank's own speed
#   level 6   0.15-0.45
#   level 7   0.15-0.60   up to 2x, the full band
DYN_SPEED_BY_LEVEL = {5: (0.15, 0.30), 6: (0.15, 0.45), 7: (0.15, 0.60)}
DYN_RADIUS_M = 0.18

# OBSTACLE HEIGHTS, added 2026-08-17.
#
# The world used to be a bool lattice: every obstacle infinitely tall and
# therefore always inside the 0.07-0.48 m sensing band, always seen, at every
# range, with probability 1. Nothing in 22,400 audited training frames was
# ever solid-but-unseen. So the policy had no defence at all against the case
# that actually beat it on hardware: a bag it drove into and never saw.
#
# Cells now carry a HEIGHT. Two different thresholds read it:
#   solid    height > GROUND_CLEARANCE_M (0.0330)  -> collision and clearance
#   visible  height >= band_lo                     -> what the LiDAR grid gets
# Anything between the two is a real obstacle the tank cannot see.
WALL_HEIGHT_M = 2.0                 # walls, partitions, alcoves
# Bags, boxes, bins, shoes, books. The BOTTOM of this range is chosen on
# purpose: 0.035 m is just above the 0.0330 m ground clearance, so the range
# spans the nastiest window there is - taller than the tank can drive over,
# shorter than the 0.07 m the sensing band starts at. Solid AND invisible.
# Generating none of these was a hole in the training set: measured over 300
# rooms, ZERO obstacles landed in that window, so the policy met the exact
# shape of the bag failure precisely never.
CLUTTER_HEIGHT_M = (0.035, 0.60)
# FREE-STANDING SMALL CLUTTER, added 2026-08-18. Wall clutter is furniture and
# it hugs the walls; the OPEN floor, where the tank actually drives, held
# nothing short. Measured over 200 rooms per level: only 17-22% contained an
# object in the 33-70 mm trap window, and every short object was wall
# adjacent. Real floors have shoes, bags, boxes, toys, and a charger brick
# in the middle of the room, and that is exactly the bag the tank drove into.
#
# These are 1-3 cell blobs (5-15 cm) with heights drawn from the SAME range
# as clutter, so they straddle the band floor: some visible to the main fan,
# some only to the low channel, some in the trap. Count grows with level.
FREE_CLUTTER_COUNT = {2: (1, 3), 3: (2, 4), 4: (2, 5), 5: (3, 6),
                      6: (3, 6), 7: (3, 6)}
FREE_CLUTTER_CELLS = (1, 3)         # 5 to 15 cm on a side
# HEIGHT MIX for free-standing items, 2026-08-18. Wall clutter draws heights
# uniformly over 0.035-0.60, which is right for furniture. Free-standing
# floor items are shoes, bags, books, toys, boxes: mostly BELOW the tank's
# own height, and the class that matters most is the 33-70 mm trap. Measured
# with the uniform draw the trap was only 5% of short cells and free items
# read as "all taller than the tank" in the viewer. Bands and their weights:
#   trap      0.033-0.070   stops the tank, main fan blind      30%
#   low box   0.070-0.200   in band, well below the tank        30%
#   tank-ish  0.200-0.400   was the tank's own height in 2026-08   25%
#   tall      0.400-0.600   a bin or a stool                    15%
#
# The height these bands were spaced against was 0.3302 m, which was itself
# the chassis LENGTH copied into a height by hand and was never the tank's
# height. The taped height is 0.4318 m as of 2026-09-08, so EVERY band above
# is now below the tank and the "tank-ish" label no longer brackets anything.
# The bands are left alone deliberately: they are a distribution over the
# obstacle classes that exist on a floor, not a function of the tank, and
# moving them would change what the curriculum trains without a measurement
# asking for it.
#
# Note the band LID does not enter any of this. `visible()` is
# `height >= band_lo` with NO upper bound, so what a sim obstacle's height
# decides is only whether it clears the band FLOOR. `BAND_Z_MAX` going
# 0.35 -> 0.48 on 2026-09-08 therefore changes nothing here; it changes what
# the ROBOT keeps out of a real cloud, which is a case the sim does not
# generate at all because every obstacle here is a solid column standing on
# the floor rather than an overhang. See ray_extractor.BAND_Z_MAX.
FREE_HEIGHT_BANDS = ((0.033, 0.070), (0.070, 0.200),
                     (0.200, 0.400), (0.400, 0.600))
FREE_HEIGHT_WEIGHTS = (0.30, 0.30, 0.25, 0.15)
LEG_HEIGHT_M = (0.15, 0.80)         # chair and table legs
DYN_HEIGHT_M = 0.50                 # people and pets, always well in band

# LOW CLUTTER the tank drives OVER, added 2026-08-17. Cables, cords, socks,
# paper, a phone. These are not obstacles: with 0.0330 m of ground clearance
# the tank crosses them. But crossing is not free, and that is the point.
#
# The tank cannot tell any of this apart from bare floor - the sensing band
# starts at 0.07 m and the tallest of these is 0.030 m - so this is NOT a
# "learn to classify" lesson. It is a disturbance-rejection lesson: the world
# will shove you for no visible reason and you must correct rather than
# thrash. See TankTask for the drag, the yaw kick and the stall.
LOW_HEIGHT_M = (0.004, 0.030)       # entirely below GROUND_CLEARANCE_M 0.0330
LOW_COUNT = (3, 12)                 # per room, from level 2 (was 2-9)

# Per-episode sensing band floor. The nominal is 0.07 m, but on hardware the
# band's true position depends on the floor-height setting and the LiDAR tilt
# calibration, and BOTH were wrong on the drive that failed. Drawing it per
# episode trains the policy against the miscalibration it will actually meet
# instead of assuming a perfect sensor.
BAND_LO_RANGE_M = (0.05, 0.25)

N_LEVELS = 8


# --------------------------------------------------------------------------
# GRID CONVENTION - read this before calling the planner
# --------------------------------------------------------------------------
# world_gen and footprint index occupancy as occ[ix, iy]: the FIRST index is x.
#
# wavefront.py indexes blocked[iy, ix]: the first index is y. It is shared with
# the Jetson and its 43-check suite is built on that, so it is not changing.
#
# CORRECTION 2026-08-13: sim_grid.py is on the [iy, ix] side too, not this one.
# It is a deliberate copy of the deployed ray_extractor.py, which indexes
# grid[iy, ix]. An earlier version of this comment listed it here and that
# error cost a real bug: tank_task.py handed the truth grid to the sensor
# untransposed, so the policy's rays saw a transposed world while collision and
# clearance saw the true one. See tank_task.to_sensor().
#
# Both are internally consistent, which is why both suites pass and neither
# noticed. They only disagree where they meet, and a square grid makes the
# mismatch silent: it transposes the world instead of crashing. In an empty
# room it even looks correct, and only fails once the room is off-centre.
#
# So the boundary is crossed HERE, by name, and test_world_gen checks it.

def to_planner(occ):
    """sim [ix, iy] -> wavefront [iy, ix]. Goals stay (ix, iy) either way."""
    if isinstance(occ, torch.Tensor):
        return occ.transpose(-2, -1)
    return np.asarray(occ).T


def from_planner(field):
    """wavefront [iy, ix] -> sim [ix, iy]."""
    if isinstance(field, torch.Tensor):
        return field.transpose(-2, -1)
    return np.asarray(field).T


# --------------------------------------------------------------------------
# primitives, all operating on a single (n, n) bool array in CELL indices
# --------------------------------------------------------------------------

def _rect(occ: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Fill an inclusive cell rectangle, clipped to the grid."""
    n = occ.shape[0]
    x0, x1 = max(0, min(x0, x1)), min(n - 1, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(n - 1, max(y0, y1))
    if x0 > x1 or y0 > y1:
        return
    occ[x0:x1 + 1, y0:y1 + 1] = True


def _perimeter(occ: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    t = WALL_CELLS - 1
    _rect(occ, x0, y0, x1, y0 + t)
    _rect(occ, x0, y1 - t, x1, y1)
    _rect(occ, x0, y0, x0 + t, y1)
    _rect(occ, x1 - t, y0, x1, y1)


def _partition_with_door(occ, x0, y0, x1, y1, rng, door_cells) -> None:
    """A wall across the room with a gap in it.

    The doorway is sized in cells by the caller so the curriculum can start
    generous and tighten. A doorway the tank cannot fit through is not a
    lesson, it is an impossible episode.
    """
    vertical = rng.random() < 0.5
    if vertical:
        cx = int(rng.integers(x0 + 4, max(x0 + 5, x1 - 3)))
        span_lo, span_hi = y0, y1
        door = int(rng.integers(span_lo + 2, max(span_lo + 3, span_hi - door_cells - 1)))
        _rect(occ, cx, span_lo, cx + WALL_CELLS - 1, span_hi)
        occ[cx:cx + WALL_CELLS, door:door + door_cells] = False
    else:
        cy = int(rng.integers(y0 + 4, max(y0 + 5, y1 - 3)))
        span_lo, span_hi = x0, x1
        door = int(rng.integers(span_lo + 2, max(span_lo + 3, span_hi - door_cells - 1)))
        _rect(occ, span_lo, cy, span_hi, cy + WALL_CELLS - 1)
        occ[door:door + door_cells, cy:cy + WALL_CELLS] = False


def _wall_clutter(occ, x0, y0, x1, y1, rng, count) -> None:
    """Boxes pushed up against a wall - furniture, not floating obstacles."""
    for _ in range(count):
        w = int(rng.integers(2, 8))
        h = int(rng.integers(2, 8))
        side = int(rng.integers(0, 4))
        if side == 0:
            px, py = int(rng.integers(x0 + 1, max(x0 + 2, x1 - w))), y0 + 1
        elif side == 1:
            px, py = int(rng.integers(x0 + 1, max(x0 + 2, x1 - w))), y1 - h
        elif side == 2:
            px, py = x0 + 1, int(rng.integers(y0 + 1, max(y0 + 2, y1 - h)))
        else:
            px, py = x1 - w, int(rng.integers(y0 + 1, max(y0 + 2, y1 - h)))
        _rect(occ, px, py, px + w, py + h)


def _alcove(occ, x0, y0, x1, y1, rng) -> None:
    """A concave corner: a recess the robot can drive into and must back out of.

    This is the shape the old training world never contained, and it is where
    a purely reactive policy gets trapped.
    """
    depth = int(rng.integers(5, 11))
    width = int(rng.integers(5, 11))
    corner = int(rng.integers(0, 4))
    if corner == 0:
        cx, cy = x0 + 1, y0 + 1
        _rect(occ, cx, cy + width, cx + depth, cy + width)
        _rect(occ, cx + depth, cy, cx + depth, cy + width)
    elif corner == 1:
        cx, cy = x1 - depth - 1, y0 + 1
        _rect(occ, cx, cy + width, cx + depth, cy + width)
        _rect(occ, cx, cy, cx, cy + width)
    elif corner == 2:
        cx, cy = x0 + 1, y1 - width - 1
        _rect(occ, cx, cy, cx + depth, cy)
        _rect(occ, cx + depth, cy, cx + depth, cy + width)
    else:
        cx, cy = x1 - depth - 1, y1 - width - 1
        _rect(occ, cx, cy, cx + depth, cy)
        _rect(occ, cx, cy, cx, cy + width)


def _free_clutter(occ, x0, y0, x1, y1, rng, count) -> None:
    """Small free-standing objects on the open floor: shoes, bags, boxes.

    1-3 cells on a side, placed at least 2 cells inside the walls so they
    are unmistakably in the room rather than against a wall.
    """
    for _ in range(count):
        w = int(rng.integers(FREE_CLUTTER_CELLS[0], FREE_CLUTTER_CELLS[1] + 1))
        h = int(rng.integers(FREE_CLUTTER_CELLS[0], FREE_CLUTTER_CELLS[1] + 1))
        px = int(rng.integers(x0 + 3, max(x0 + 4, x1 - w - 2)))
        py = int(rng.integers(y0 + 3, max(y0 + 4, y1 - h - 2)))
        _rect(occ, px, py, px + w - 1, py + h - 1)


def _thin(occ, x0, y0, x1, y1, rng, count) -> None:
    """Chair and table legs: one cell, or a one-cell line."""
    for _ in range(count):
        px = int(rng.integers(x0 + 2, max(x0 + 3, x1 - 2)))
        py = int(rng.integers(y0 + 2, max(y0 + 3, y1 - 2)))
        kind = rng.random()
        if kind < 0.55:
            occ[px, py] = True                       # a single leg
        elif kind < 0.8:
            ln = int(rng.integers(3, 9))             # a table edge
            _rect(occ, px, py, px + ln, py)
        else:
            ln = int(rng.integers(3, 9))
            _rect(occ, px, py, px, py + ln)


# --------------------------------------------------------------------------

class WorldGen:
    """Batched procedural rooms with a separately-wrong planner map."""

    def __init__(self,
                 num_envs: int,
                 n_cells: int = 160,
                 res: float = 0.05,
                 device: torch.device | str = "cpu",
                 seed: int = 0):
        self.n_envs = int(num_envs)
        self.n = int(n_cells)
        self.res = float(res)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        shape = (self.n_envs, self.n, self.n)
        self.static = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.truth = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.map = torch.zeros(shape, dtype=torch.bool, device=self.device)
        # metres above the floor of whatever occupies each cell, 0 = free.
        # `height` includes the dynamic discs; `height_static` does not.
        self.height_static = torch.zeros(shape, dtype=torch.float32,
                                         device=self.device)
        # cells belonging to a SMALL object (legs, table edges, free-standing
        # clutter): what the real rosette only grazes. See thin_mask().
        self.thin_static = torch.zeros(shape, dtype=torch.bool,
                                       device=self.device)
        self.height = torch.zeros(shape, dtype=torch.float32,
                                  device=self.device)
        # per-env sensing band floor, see BAND_LO_RANGE_M
        self.band_lo = torch.full((self.n_envs,), S.BAND_Z_MIN,
                                  dtype=torch.float32, device=self.device)
        self.level = torch.zeros(self.n_envs, dtype=torch.long,
                                 device=self.device)

        # room bounds in cells, per env, so spawns land inside the room
        self.room = torch.zeros((self.n_envs, 4), dtype=torch.long,
                                device=self.device)

        # dynamic obstacles: position, velocity, active
        z = lambda: torch.zeros((self.n_envs, MAX_DYNAMIC),
                                dtype=torch.float32, device=self.device)
        self.dyn_x, self.dyn_y = z(), z()
        self.dyn_vx, self.dyn_vy = z(), z()
        self.dyn_on = torch.zeros((self.n_envs, MAX_DYNAMIC), dtype=torch.bool,
                                  device=self.device)
        self.dyn_r = DYN_RADIUS_M

    # ----------------------------------------------------------- generation

    def _one(self, level: int):
        """Generate one room.

        Returns (static_occ, map_occ, room_bounds, height, thin). `height`
        is the metres-above-floor of whatever occupies each cell, 0 where
        free; `thin` marks cells belonging to a SMALL object, which the
        sensing dropout treats as hard to see (see thin_mask()).
        """
        rng = self.rng
        n = self.n
        occ = np.zeros((n, n), dtype=bool)

        # ROOM RECTANGLE, centred with a little jitter. The two sides are
        # drawn as a SHORT side and a LONG side rather than independently
        # from one uniform, because independent draws make a corridor a
        # coincidence: over 1.8 to 7.5 only about 6% of rooms come out
        # narrower than 2.5 m on either side, while the real tank drives a
        # 2.44 m corridor every single time. Drawing the short side first
        # and the long side above it puts a narrow room in EVERY sample and
        # keeps the large open rooms the old range covered.
        short_m = float(rng.uniform(ROOM_MIN_M, min(4.0, ROOM_MAX_M)))
        long_m = float(rng.uniform(max(short_m, 2.5), ROOM_MAX_M))
        # which axis is the long one, so the corridor is not always x
        if rng.random() < 0.5:
            wm, hm = short_m, long_m
        else:
            wm, hm = long_m, short_m
        wc = min(n - 4, int(wm / self.res))
        hc = min(n - 4, int(hm / self.res))
        x0 = int(rng.integers(1, max(2, n - wc - 1)))
        y0 = int(rng.integers(1, max(2, n - hc - 1)))
        x1, y1 = x0 + wc, y0 + hc

        # everything outside the room is solid, so the robot cannot leave it
        outside = np.ones((n, n), dtype=bool)
        outside[x0:x1 + 1, y0:y1 + 1] = False
        occ |= outside
        _perimeter(occ, x0, y0, x1, y1)

        # Height bookkeeping. Each feature is drawn, then the cells it ADDED
        # are given a height from that feature's own distribution. Drawing
        # clutter and legs one object at a time is what makes the height a
        # per-OBJECT property rather than per-cell noise.
        height = np.zeros((n, n), dtype=np.float32)
        height[occ] = WALL_HEIGHT_M
        thin = np.zeros((n, n), dtype=bool)

        def draw(fn, *a):
            before = occ.copy()
            fn(occ, *a)
            return occ & ~before

        if level >= 1:
            # doorway wide enough for the tank plus margin, tightening with level
            door_m = 0.9 if level < 4 else 0.7
            door_cells = max(int(math.ceil(door_m / self.res)),
                             int(math.ceil((S.WIDTH_M + 0.10) / self.res)))
            added = draw(_partition_with_door, x0, y0, x1, y1, rng, door_cells)
            height[added] = WALL_HEIGHT_M
        if level >= 2:
            for _ in range(int(rng.integers(2, 6))):
                added = draw(_wall_clutter, x0, y0, x1, y1, rng, 1)
                height[added] = float(rng.uniform(*CLUTTER_HEIGHT_M))
            # free-standing small objects on the open floor, one at a time so
            # each is a distinct height: some in the band, some only in the
            # low channel, some in the trap
            lo_c, hi_c = FREE_CLUTTER_COUNT[min(level, 7)]
            for _ in range(int(rng.integers(lo_c, hi_c + 1))):
                added = draw(_free_clutter, x0, y0, x1, y1, rng, 1)
                band = FREE_HEIGHT_BANDS[int(rng.choice(
                    len(FREE_HEIGHT_BANDS), p=FREE_HEIGHT_WEIGHTS))]
                height[added] = float(rng.uniform(*band))
                # 1-3 cells on a side: a shoe or a box, grazed not swept
                thin |= added
        if level >= 3:
            added = draw(_alcove, x0, y0, x1, y1, rng)
            height[added] = WALL_HEIGHT_M
        if level >= 4:
            for _ in range(int(rng.integers(3, 9))):
                added = draw(_thin, x0, y0, x1, y1, rng, 1)
                height[added] = float(rng.uniform(*LEG_HEIGHT_M))
                # chair and table legs: THE case this models
                thin |= added
        # a cell a later feature cleared (the doorway) must not keep a height
        height[~occ] = 0.0
        thin &= occ

        # LOW clutter last, and deliberately NOT into `occ`: these are things
        # the tank drives over, so they must never enter the solid set that
        # collision reads. They live only in `height`, which is what the
        # crossing model reads. Drawn on a scratch array for the same
        # before/after trick, then transferred.
        if level >= 2:
            scratch = np.zeros((n, n), dtype=bool)
            for _ in range(int(rng.integers(*LOW_COUNT))):
                before = scratch.copy()
                _thin(scratch, x0, y0, x1, y1, rng, 1)
                added = scratch & ~before & ~occ      # never on top of a wall
                height[added] = float(rng.uniform(*LOW_HEIGHT_M))

        # ---- the planner's map, which is allowed to be wrong --------------
        mp = occ.copy()
        if level >= 6:
            # obstacles that are REALLY there but missing from the map: the
            # policy must notice them itself
            inner = np.zeros((n, n), dtype=bool)
            inner[x0 + 2:x1 - 1, y0 + 2:y1 - 1] = True
            movable = occ & inner
            idx = np.argwhere(movable)
            if len(idx):
                k = max(1, int(0.35 * len(idx)))
                pick = rng.choice(len(idx), size=k, replace=False)
                mp[idx[pick, 0], idx[pick, 1]] = False
        if level >= 7:
            # phantom obstacles: in the map, gone in reality. The policy should
            # not refuse to drive through empty space the planner fears.
            for _ in range(int(rng.integers(1, 4))):
                px = int(rng.integers(x0 + 2, max(x0 + 3, x1 - 4)))
                py = int(rng.integers(y0 + 2, max(y0 + 3, y1 - 4)))
                _rect(mp, px, py, px + int(rng.integers(2, 6)),
                      py + int(rng.integers(2, 6)))

        return occ, mp, (x0, y0, x1, y1), height, thin

    def generate_idx(self, idx: torch.Tensor,
                     level: Optional[torch.Tensor] = None) -> None:
        """Regenerate the given environments at their curriculum level."""
        if idx.numel() == 0:
            return
        if level is not None:
            self.level[idx] = level.to(self.level.dtype)

        for e in idx.tolist():
            lv = int(self.level[e].item())
            occ, mp, room, hgt, thn = self._one(lv)
            self.static[e] = torch.from_numpy(occ).to(self.device)
            self.height_static[e] = torch.from_numpy(hgt).to(self.device)
            self.thin_static[e] = torch.from_numpy(thn).to(self.device)
            self.map[e] = torch.from_numpy(mp).to(self.device)
            # a fresh calibration error for this episode
            self.band_lo[e] = float(self.rng.uniform(*BAND_LO_RANGE_M))
            if not S.LOW_CHANNEL_ENABLED:
                # NOTHING SOLID MAY HIDE UNDER THE BAND WHEN THE LOW CHANNEL
                # IS OFF. `visible()` is `height >= band_lo`, and band_lo is
                # randomised up to 0.25 m, so a 70-200 mm "low box" routinely
                # falls out of the main band. The LOW channel was the
                # designed mitigation for exactly that - low_visible() is
                # "anything present but below the band" and its docstring
                # names the 0.033-0.070 m class that stops the tank dead.
                #
                # Switching the channel off without this leaves those cells
                # SOLID and in NEITHER observation. Measured at level 4, 128
                # envs: 28.9 cells/env in 87.5% of rooms, every one of them
                # previously visible only via the low channel, heights 33% in
                # 33-70 mm, 47% in 70-150, 20% in 150-250 - not one crossable.
                # Expert gate, same seed: bump 12.3 -> 17.8% at level 2 and
                # 21.1 -> 25.0% at level 4, stuck 3.1 -> 9.6% and 7.0 ->
                # 12.5%. After the split below, 18.4 of those 28.9 cells are
                # lifted back into the band and the 10.5 that remain are
                # 100% the real 33-70 mm trap.
                #
                # Charging collision for an obstacle in neither channel is
                # CLAUDE.md 12.3 with the sign flipped: not a term that reads
                # -0.0000, but a penalty with NO observable antecedent at
                # all. It is unlearnable by construction, so it is variance,
                # not curriculum. Lifting the cell to band_lo keeps the
                # obstacle exactly where it is and makes it perceivable;
                # crossable clutter (below GROUND_CLEARANCE_M) is untouched
                # because it is harmless.
                # ONLY THE SIM-ONLY HALF. The split matters and the first
                # version of this got it wrong by lifting both.
                #
                #   0.033-0.070 m   the TRAP. The robot's band floor is
                #                   BAND_Z_MIN 0.070, so this class is
                #                   genuinely invisible to the real main fan.
                #                   It is a real hazard the real robot really
                #                   cannot see, it is 30% of FREE_HEIGHT_BANDS
                #                   on purpose, and what it teaches with the
                #                   low channel off is RECOVERY rather than
                #                   avoidance. LEFT ALONE.
                #   >= 0.070 m      visible on the robot, and invisible here
                #                   only because band_lo is randomised up to
                #                   0.25 m. That is a SIM ARTEFACT, and with
                #                   the low channel off nothing can see it at
                #                   all. LIFTED into the band.
                h = self.height_static[e]
                hide = (h >= S.BAND_Z_MIN) & (h < self.band_lo[e])
                if bool(hide.any()):
                    self.height_static[e] = torch.where(
                        hide, torch.full_like(h, float(self.band_lo[e])), h)
            self.room[e] = torch.tensor(room, dtype=torch.long,
                                        device=self.device)

            # dynamic obstacles only from level 5
            self.dyn_on[e] = False
            if lv >= 5:
                k = int(self.rng.integers(1, MAX_DYNAMIC + 1))
                for j in range(k):
                    pos = self._sample_free_one(occ, room, S.FOOTPRINT_RADIUS_M
                                                + DYN_RADIUS_M)
                    if pos is None:
                        break
                    ang = float(self.rng.uniform(0, 2 * math.pi))
                    spd = float(self.rng.uniform(
                        *DYN_SPEED_BY_LEVEL.get(lv, DYN_SPEED_MS)))
                    self.dyn_x[e, j] = pos[0]
                    self.dyn_y[e, j] = pos[1]
                    self.dyn_vx[e, j] = spd * math.cos(ang)
                    self.dyn_vy[e, j] = spd * math.sin(ang)
                    self.dyn_on[e, j] = True

        self._rasterise(idx)

    # ------------------------------------------------------------- dynamic

    def _rasterise(self, idx: torch.Tensor) -> None:
        """truth = static + the dynamic discs at their current positions.

        Vectorised over every active (env, obstacle) pair. The original
        per-env python loop was fine at reset time but this also runs every
        control step once dynamic obstacles exist, and at 4096 envs a python
        loop there dominates the whole step.
        """
        if idx.numel() == 0:
            return
        self.truth[idx] = self.static[idx]
        self.height[idx] = self.height_static[idx]
        on = self.dyn_on[idx]
        if not bool(on.any()):
            return
        r_cells = int(math.ceil(self.dyn_r / self.res))
        k = 2 * r_cells + 1
        off = torch.arange(-r_cells, r_cells + 1, device=self.device)
        ox = off.view(k, 1).expand(k, k).reshape(-1)
        oy = off.view(1, k).expand(k, k).reshape(-1)
        keep = (ox.float() ** 2 + oy.float() ** 2) <= (r_cells ** 2 + 1e-6)
        ox, oy = ox[keep], oy[keep]                          # (K,)

        rows, js = torch.nonzero(on, as_tuple=True)          # (P,) each
        e = idx[rows]
        cx = torch.floor(self.dyn_x[e, js] / self.res).long()
        cy = torch.floor(self.dyn_y[e, js] / self.res).long()
        px = (cx.unsqueeze(1) + ox.unsqueeze(0)).clamp(0, self.n - 1)  # (P, K)
        py = (cy.unsqueeze(1) + oy.unsqueeze(0)).clamp(0, self.n - 1)
        lin = (e.unsqueeze(1) * self.n + px) * self.n + py
        self.truth.view(-1)[lin.reshape(-1)] = True
        self.height.view(-1)[lin.reshape(-1)] = DYN_HEIGHT_M

    def step_dynamic(self, dt: float = S.CONTROL_DT) -> None:
        """Advance the moving obstacles and re-rasterise every environment.

        They bounce off the room bounds. Nothing clever: the point is that the
        world is not static, not that the pedestrians are intelligent.
        """
        if not bool(self.dyn_on.any()):
            return
        self.dyn_x = self.dyn_x + self.dyn_vx * dt
        self.dyn_y = self.dyn_y + self.dyn_vy * dt

        lo_x = (self.room[:, 0].float() + 2) * self.res
        lo_y = (self.room[:, 1].float() + 2) * self.res
        hi_x = (self.room[:, 2].float() - 2) * self.res
        hi_y = (self.room[:, 3].float() - 2) * self.res
        lo_x, hi_x = lo_x.unsqueeze(1), hi_x.unsqueeze(1)
        lo_y, hi_y = lo_y.unsqueeze(1), hi_y.unsqueeze(1)

        bx = (self.dyn_x < lo_x) | (self.dyn_x > hi_x)
        by = (self.dyn_y < lo_y) | (self.dyn_y > hi_y)
        self.dyn_vx = torch.where(bx, -self.dyn_vx, self.dyn_vx)
        self.dyn_vy = torch.where(by, -self.dyn_vy, self.dyn_vy)
        self.dyn_x = self.dyn_x.clamp(lo_x, hi_x)
        self.dyn_y = self.dyn_y.clamp(lo_y, hi_y)

        moving = torch.nonzero(self.dyn_on.any(dim=1), as_tuple=False).squeeze(-1)
        self._rasterise(moving)

    # -------------------------------------------------------------- spawning

    def _sample_free_one(self, occ: np.ndarray, room, clearance_m: float,
                         tries: int = 200):
        """A world position with at least `clearance_m` of room, or None."""
        x0, y0, x1, y1 = room
        r = int(math.ceil(clearance_m / self.res))
        for _ in range(tries):
            cx = int(self.rng.integers(x0 + r, max(x0 + r + 1, x1 - r)))
            cy = int(self.rng.integers(y0 + r, max(y0 + r + 1, y1 - r)))
            lo_x, hi_x = max(0, cx - r), min(self.n, cx + r + 1)
            lo_y, hi_y = max(0, cy - r), min(self.n, cy + r + 1)
            if not occ[lo_x:hi_x, lo_y:hi_y].any():
                return ((cx + 0.5) * self.res, (cy + 0.5) * self.res)
        return None

    def sample_free(self, idx: torch.Tensor, clearance_m: float
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Free positions for the given envs. Returns (x, y, ok)."""
        xs, ys, oks = [], [], []
        for e in idx.tolist():
            occ = self.static[e].cpu().numpy()
            room = tuple(int(v) for v in self.room[e].tolist())
            pos = self._sample_free_one(occ, room, clearance_m)
            if pos is None:
                xs.append(0.0); ys.append(0.0); oks.append(False)
            else:
                xs.append(pos[0]); ys.append(pos[1]); oks.append(True)
        f = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        return f(xs), f(ys), torch.tensor(oks, dtype=torch.bool,
                                          device=self.device)

    # ------------------------------------------------------------------ info

    def thin_mask(self) -> torch.Tensor:
        """Solid cells belonging to a SMALL object: legs, edges, clutter.

        Recorded by the generator rather than inferred, because inferring
        it is wrong in a way that matters. The obvious test - "few solid
        neighbours" - cannot tell a chair leg from a PARTITION WALL, since
        both are one cell thick, and it silently made a 3 m wall as hard to
        see as a table leg. What governs whether the real rosette keeps
        hitting something is its extent in AZIMUTH: a long wall is grazed
        by many beams however thin it is in depth, a leg by almost none.

        Used ONLY by the sensing dropout in TankTask - see S.THIN_HIT_PROB.
        Collision and clearance never consult it: a leg is fully solid.

        The dropout is sampled PER CELL, so an extended thin object stays
        easy to see even though each of its cells is not: a 9-cell table
        edge is hit somewhere on 92% of scans against 25% for a lone leg.
        The single leg is the case this exists for.
        """
        return self.thin_static & self.truth

    def crossable(self) -> torch.Tensor:
        """Cells holding something the tank drives OVER, not into.

        Anything with a height at all but below the 0.0330 m ground clearance.
        These are absent from `truth`, so they never collide; TankTask reads
        this to apply the crossing drag, the yaw kick and the stall.
        """
        return (self.height > 0.0) & (self.height <= S.GROUND_CLEARANCE_M)

    def low_visible(self) -> torch.Tensor:
        """What the LOW channel sees: anything present but below the band.

        Spans both halves of the sub-band world - the cables and socks the
        tank drives over, and the 0.033 to 0.07 m things that stop it dead and
        which the main band cannot see. The tank cannot tell those two apart
        from range alone, which is exactly the discrimination the policy has
        to learn from how they behave.
        """
        return (self.height > 0.0) & (self.height < self.band_lo.view(-1, 1, 1))

    def visible(self) -> torch.Tensor:
        """What the LiDAR can actually put in its grid.

        A cell is visible when whatever stands on it reaches up into this
        episode's sensing band. `truth` stays the SOLID set that collision and
        clearance read, so a short obstacle is fully collidable while being
        completely absent from every ray - which is the bag.

        Cells with no height at all (scenes installed directly as a bool
        array, which every hand-built test does) fall back to `truth`, so a
        test that never asked about heights still sees what it drew.
        """
        seen = self.height >= self.band_lo.view(-1, 1, 1)
        never_set = ~(self.height > 0.0).flatten(1).any(dim=1)
        if bool(never_set.any()):
            seen = torch.where(never_set.view(-1, 1, 1), self.truth, seen)
        return seen

    def hidden_fraction(self) -> torch.Tensor:
        """Fraction of solid cells this episode's band cannot see. Diagnostic."""
        solid = self.truth.flatten(1).sum(dim=1).clamp(min=1)
        unseen = (self.truth & ~self.visible()).flatten(1).sum(dim=1)
        return unseen.float() / solid.float()

    def map_disagreement(self) -> torch.Tensor:
        """Cells where the map and reality differ, per env. A training signal
        worth logging: it should be zero below level 6 and rise after."""
        return (self.truth != self.map).flatten(1).sum(dim=1)

    def __repr__(self) -> str:
        return (f"WorldGen({self.n_envs} envs, {self.n}x{self.n} cells @ "
                f"{self.res} m = {self.n * self.res:.1f} m, "
                f"{N_LEVELS} levels)")


__all__ = ["WorldGen", "N_LEVELS", "MAX_DYNAMIC"]
