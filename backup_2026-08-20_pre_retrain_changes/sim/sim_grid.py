"""Accumulating occupancy grid with visibility marking, batched in torch.

This is the piece that makes the simulated rays mean the same thing as the
real ones. The old sim cast instantaneous analytic rays against known geometry.
The robot does not do that. It builds a rolling occupancy grid from an
accumulating point cloud and marches rays over the grid, so its rays have
MEMORY: they report obstacles the sensor can no longer see, and they report
nothing at all for space the sensor has never looked at.

WHAT THE MEASUREMENT SETTLED
----------------------------
`characterize_sensing.py` on the real robot, standing still:

    sectors 12, 13, 14, 15, 0, 1, 2, 3, 4   valid      (-90 to +90 deg)
    sectors 5 through 11                    NOTHING    (157.5 deg rear arc)

and the moment it pivots, every sector fills to 70-94%. That is not a sensor
limitation, it is the signature of an accumulating grid fed by a sensor with a
forward field of view. So this module models a **180 degree forward FOV** and
lets the rear fill through memory, which reproduces the measurement instead of
asserting it.

THE VALIDITY FLAG
-----------------
On the robot, a ray that reports RAY_MAX means either "clear out to 3 m" or
"never looked", and the policy cannot tell them apart. Visibility marking fixes
that for free: a cell is `observed` only once a sensor ray has actually reached
it. A ray is valid when it either hit something or its far endpoint sits in
observed space.

MATCHING THE DEPLOYED EXTRACTOR
-------------------------------
Constants, cell indexing, accumulation, decay and the marching rule are copied
from `ray_extractor.py` deliberately. `sim/tests/test_sim_grid.py` asserts the
two agree on identical scenes; if they ever drift the tests fail.

One intentional difference: the deployment uses an 8 m window that rolls with
the robot, while training rooms fit inside a fixed grid. These are equivalent
as long as a room is no larger than the window, which the world generator
enforces.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

# Copied from ray_extractor.py. Changing either without the other breaks the
# guarantee that sim rays and robot rays are the same measurement.
HIT_INCREMENT = 1.0
HIT_MAX = 5.0
OCCUPIED_AT = 2.0
DECAY = 0.98
SELF_RADIUS = 0.20
# RAY_MIN_M splits what SELF_RADIUS used to do alone.
#
# SELF_RADIUS 0.20 m is a CLOUD filter: it throws away returns from the
# tank's own body, and it has to stay at 0.20 because the chassis
# circumradius is 0.1797 m.
#
# It was ALSO the floor of the ray march, and that was wrong. Rays are cast
# from the centre of rotation, and the chassis is only 0.0953 m half-width
# and 0.1524 m half-length, so a 0.20 m march floor made the robot blind to
# anything within 0.105 m of its own flanks and 0.048 m of its own bumper.
# That is 64% of the range the clearance reward charges for: the policy was
# being penalised for a distance it could not measure. A ridge fit of the
# clearance penalty against the whole observation returned R^2 = 0.026, so
# 97.4% of that penalty was unpredictable noise from the policy's seat.
#
# Worse on hardware: an object pressed against the bumper fell entirely
# inside the blind disc and the ray reported a clear 3.0 m, which is how the
# tank nudged a bag and then immediately planned a route back through it.
#
# The accumulated grid already holds obstacles mapped from further away, so
# marching from 0.10 m reads real, previously observed geometry rather than
# the robot's own returns.
RAY_MIN_M = 0.10
# Startup pivot stand-in for the warm-start seed; see prefill().
PIVOT_HEADINGS = 16
PIVOT_PASSES = 2
RAY_MAX = 3.0
RESOLUTION = 0.05

# Sensor model, derived from the measured coverage rather than assumed.
#
# The stationary measurement says sectors 5-11 are blind and the rest valid.
# In robot-frame angles that puts the widest VALID direction at +/-90 deg and
# the narrowest BLIND direction at +/-112.5 deg, so the true half-FOV lies
# somewhere in between. 100 deg is the midpoint, and a 200 deg FOV reproduces
# the measured 9 valid / 7 blind split exactly.
#
# 180 deg does NOT work: it puts sectors 4 and 12 exactly on the boundary, and
# the 0.0575 m sensor offset then parallaxes their endpoints out of observed
# space, giving 7 valid instead of 9.
LOW_RAY_MAX = 1.5     # S.LOW_RAY_MAX_M; see tank_spec_sim for why 1.5 and not 3.0

SENSOR_FOV_RAD = math.radians(200.0)
SENSOR_FORWARD_OFFSET_M = 0.0575  # the L2 sits ahead of the centre of rotation

# Angular sampling must be fine enough that adjacent sensor rays do not leave
# an unmarked cell between them at maximum range:
#     spacing < RESOLUTION / RAY_MAX = 0.05 / 3.0 = 0.0167 rad = 0.955 deg
# 200 deg / 256 rays = 0.78 deg, which leaves a 0.041 m gap at 3 m, inside one
# cell. 128 rays gives 1.575 deg and 0.082 m, which punches holes in the
# observed mask and makes forward rays read as unobserved.
N_SENSOR_RAYS = 256

# A ray counts as observed when the sensor has swept essentially all of it.
# Testing a single endpoint cell is too brittle: the grid is filled from the
# sensor, which sits 0.0575 m ahead of the chassis centre the rays are cast
# from, so at range the two disagree by about one cell of parallax.
OBSERVED_FRACTION = 0.9


class SimOccupancyGrid:
    """Batched accumulating grid. One instance owns all environments."""

    def __init__(self,
                 num_envs: int,
                 n_cells: int,
                 res: float = RESOLUTION,
                 origin_x: float = 0.0,
                 origin_y: float = 0.0,
                 device: torch.device | str = "cpu",
                 decay: float = DECAY,
                 n_sensor_rays: int = N_SENSOR_RAYS,
                 fov: float = SENSOR_FOV_RAD,
                 ray_chunk: int = 32,
                 elem_budget: int = 6_000_000):
        self.n_envs = int(num_envs)
        self.n = int(n_cells)
        self.res = float(res)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.device = torch.device(device)
        self.decay = float(decay)
        self.fov = float(fov)
        self.ray_chunk = int(ray_chunk)
        # Max (env x ray x sample) elements per tile in update(). At int64
        # that is 8 bytes per element per index tensor, and update holds
        # several at once, so 6M keeps the peak near a quarter GiB.
        self._elem_budget = int(elem_budget)

        shape = (self.n_envs, self.n, self.n)
        self.grid = torch.zeros(shape, dtype=torch.float32, device=self.device)
        # `observed` is stored flat with ONE EXTRA sentinel slot at the end.
        # update() scatters masked-out ray samples into that slot instead of
        # using boolean-mask indexing, which allocates a differently-sized
        # tensor on every call - the allocator cannot reuse those blocks, and
        # the resulting fragmentation is what OOM'd a 4096-env run at
        # iteration 66 with only 3.4 GiB actually live. `self.observed` is a
        # view, so every existing user sees the same (B, n, n) bool tensor.
        # Cells the CURRENT scan looked through. Only these are allowed to
        # fade; see the decay note in update(). Same sentinel-slot layout as
        # _obs_flat so the same fixed-size scatter works on both.
        self._seen_flat = torch.zeros(self.n_envs * self.n * self.n + 1,
                                      dtype=torch.bool, device=self.device)
        # Second accumulation layer: things on the floor BELOW the main band.
        # Same lattice, same decay, same threshold, so a low reading means the
        # same kind of thing a main reading does.
        self.low_grid = torch.zeros((self.n_envs, self.n, self.n),
                                    dtype=torch.float32, device=self.device)
        self._obs_flat = torch.zeros(self.n_envs * self.n * self.n + 1,
                                     dtype=torch.bool, device=self.device)

        # Sensor ray angles, relative to the robot's heading.
        half = 0.5 * self.fov
        self.sensor_angles = torch.linspace(
            -half, half, n_sensor_rays, dtype=torch.float32, device=self.device)

        # March samples. Half-cell steps, exactly as the deployed extractor.
        step = self.res * 0.5
        n_steps = int(math.ceil(RAY_MAX / step))
        t = torch.arange(1, n_steps + 1, dtype=torch.float32,
                         device=self.device) * step
        self.t = t[t <= RAY_MAX]

    @property
    def observed(self) -> torch.Tensor:
        """(B, n, n) bool view of the flat buffer, minus the sentinel."""
        return self._obs_flat[:-1].view(self.n_envs, self.n, self.n)

    # ------------------------------------------------------------ indexing

    def world_to_cell(self, x: torch.Tensor, y: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        ix = torch.floor((x - self.origin_x) / self.res).long()
        iy = torch.floor((y - self.origin_y) / self.res).long()
        return ix, iy

    def cell_centre(self, ix: torch.Tensor, iy: torch.Tensor
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.origin_x + (ix.float() + 0.5) * self.res,
                self.origin_y + (iy.float() + 0.5) * self.res)

    # --------------------------------------------------------------- reset

    def reset_idx(self, idx: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        self.grid[idx] = 0.0
        self.low_grid[idx] = 0.0
        self.observed[idx] = False          # writes through the flat view

    # -------------------------------------------------------------- update

    def update(self,
               truth_occ: torch.Tensor,
               robot_x: torch.Tensor,
               robot_y: torch.Tensor,
               yaw: torch.Tensor,
               env_mask: Optional[torch.Tensor] = None,
               low_occ: Optional[torch.Tensor] = None) -> None:
        """Fold one sensor scan into the grid.

        `truth_occ` is the world's ground-truth occupancy, (B, n, n) bool, on
        this same grid. Rays are cast from the sensor position, every cell
        they pass through is marked observed, and the cell they stop on takes
        a hit.

        This is the visibility marking. It is the whole reason the validity
        flags exist and it costs one extra bool tensor.
        """
        # DECAY MOVED TO THE END OF THIS FUNCTION, 2026-08-17.
        #
        # It used to run here, over the WHOLE grid, so every cell faded on
        # every scan whether or not the sensor was pointed anywhere near it.
        # The tank is blind over a 157.5 degree rear arc, so anything it
        # turned away from stopped being refreshed and fell below the
        # occupied threshold after 46 scans - 3.7 s, or 1.1 m of driving.
        # Measured end to end: stare at a barrier, turn away, and at 4.7 s
        # the planner routes straight back through it. That is a tank that
        # can drive past a chair, turn round, and confidently plan a path
        # through the chair.
        #
        # Decay exists to forget things that MOVED. You can only know a thing
        # moved by looking where it was and not finding it. So a cell now
        # fades only when this scan actually looked through it, and a cell
        # outside the field of view keeps whatever it had. Cells that leave
        # the rolling window are cleared by recentring, which bounds how long
        # anything can persist.
        self._seen_flat[:] = False

        # The sensor is ahead of the centre of rotation, which is why a pivot
        # swings the reported position. Model it, since it changes which cells
        # are visible from a given pose.
        sx = robot_x + SENSOR_FORWARD_OFFSET_M * torch.cos(yaw)
        sy = robot_y + SENSOR_FORWARD_OFFSET_M * torch.sin(yaw)

        b = self.n_envs
        nn = self.n * self.n
        flat_truth = truth_occ.reshape(b, nn)
        flat_low = (low_occ.reshape(b, nn) if low_occ is not None else None)
        grid_flat = self.grid.view(-1)
        low_flat = self.low_grid.view(-1)
        sentinel = b * nn                       # the spare slot in _obs_flat

        env_ids = torch.arange(b, device=self.device)
        if env_mask is not None:
            env_ids = env_ids[env_mask]
            if env_ids.numel() == 0:
                return

        n_rays = self.sensor_angles.numel()
        n_s = self.t.numel()
        # Tile over ENVIRONMENTS as well as rays so the working set is
        # bounded by the budget rather than by the fleet size. Without this
        # a 4096-env update allocates ~1.5 GiB of int64 index tensors.
        env_chunk = max(1, self._elem_budget // (self.ray_chunk * n_s))
        s_idx = torch.arange(n_s, device=self.device).view(1, 1, -1)

        for e0 in range(0, env_ids.numel(), env_chunk):
            eids = env_ids[e0:e0 + env_chunk]                      # (E,)
            for lo in range(0, n_rays, self.ray_chunk):
                hi = min(lo + self.ray_chunk, n_rays)
                ang = (yaw[eids].unsqueeze(1)
                       + self.sensor_angles[lo:hi].unsqueeze(0))   # (E, R)
                cos_a = torch.cos(ang).unsqueeze(-1)               # (E, R, 1)
                sin_a = torch.sin(ang).unsqueeze(-1)

                px = sx[eids].view(-1, 1, 1) + cos_a * self.t      # (E, R, S)
                py = sy[eids].view(-1, 1, 1) + sin_a * self.t

                ix, iy = self.world_to_cell(px, py)
                inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
                ix = ix.clamp(0, self.n - 1)
                iy = iy.clamp(0, self.n - 1)
                flat = (iy * self.n + ix)                          # (E, R, S)

                e_idx = eids.view(-1, 1, 1).expand_as(flat)
                solid = flat_truth[e_idx, flat] & inside

                # First solid sample along each ray. Everything up to and
                # including it is seen; everything past it is occluded.
                any_hit = solid.any(dim=-1)
                first = torch.argmax(solid.int(), dim=-1)           # (E, R)
                first = torch.where(any_hit, first,
                                    torch.full_like(first, n_s - 1))
                seen = (s_idx <= first.unsqueeze(-1)) & inside

                # Mark observed, fixed size: samples that are NOT seen are
                # redirected to the sentinel slot instead of being filtered
                # out. Same result, no variable-size allocation, no sync.
                lin = eids.view(-1, 1, 1) * nn + flat
                lin = torch.where(seen, lin, torch.full_like(lin, sentinel))
                self._obs_flat[lin.view(-1)] = True
                self._seen_flat[lin.view(-1)] = True

                # Accumulate a hit on the cell the ray stopped on. Misses
                # add 0.0 rather than being masked out - adding zero is a
                # no-op, so again no variable-size allocation is needed.
                hit_c = torch.gather(flat, -1, first.unsqueeze(-1)).squeeze(-1)
                lin_h = eids.view(-1, 1) * nn + hit_c               # (E, R)
                vals = torch.where(any_hit,
                                   torch.full_like(lin_h, HIT_INCREMENT,
                                                   dtype=torch.float32),
                                   torch.zeros_like(lin_h,
                                                    dtype=torch.float32))
                grid_flat.index_add_(0, lin_h.reshape(-1), vals.reshape(-1))

                # LOW CHANNEL. Same ray, but it stops at whichever comes
                # first, a band obstacle or a low one, and it only reaches
                # LOW_RAY_MAX. A wall in the way therefore hides the cable
                # behind it, which is right; a cable does NOT hide the wall,
                # because the tank sees over it.
                if flat_low is not None:
                    near = (self.t <= LOW_RAY_MAX).view(1, 1, -1)
                    low_here = flat_low[e_idx, flat] & inside & near
                    stopper = solid | low_here
                    any_st = stopper.any(dim=-1)
                    first_l = torch.argmax(stopper.int(), dim=-1)
                    is_low = torch.gather(low_here, -1,
                                          first_l.unsqueeze(-1)).squeeze(-1)
                    got = any_st & is_low
                    cell_l = torch.gather(flat, -1,
                                          first_l.unsqueeze(-1)).squeeze(-1)
                    lin_l = eids.view(-1, 1) * nn + cell_l
                    vlow = torch.where(got,
                                       torch.full_like(lin_l, HIT_INCREMENT,
                                                       dtype=torch.float32),
                                       torch.zeros_like(lin_l,
                                                        dtype=torch.float32))
                    low_flat.index_add_(0, lin_l.reshape(-1), vlow.reshape(-1))

        # Fade only what was looked at. Multiplying by a per-cell factor
        # avoids a boolean masked write, which hides a nonzero() and with it
        # a GPU sync. Hits added above are therefore faded once as well; that
        # is a 2% difference on a fresh return and it keeps this to one pass
        # over the rays instead of two.
        if self.decay < 1.0:
            factor = torch.where(self._seen_flat[:-1], self.decay, 1.0)
            self.grid.view(-1).mul_(factor)
            self.low_grid.view(-1).mul_(factor)
        self.grid.clamp_(0.0, HIT_MAX)
        self.low_grid.clamp_(0.0, HIT_MAX)

    def prefill(self,
                truth_occ: torch.Tensor,
                robot_x: torch.Tensor,
                robot_y: torch.Tensor,
                yaw: torch.Tensor,
                scans: int = 1,
                pivot: bool = False,
                env_mask: Optional[torch.Tensor] = None) -> None:
        """Seed the grid at episode start.

        The real robot takes 5.54 s to reach steady coverage, so episodes must
        NOT begin with a complete map. One scan reproduces the measured cold
        start: a 180 degree forward view and a blind rear. `pivot=True`
        simulates the startup pivot scan and fills everything.

        PIVOT DENSITY, 2026-08-18. The deployed scan is TWO turns at 30%
        throttle (~10 s, ~120 scans at 12 Hz), chosen so every cell gets
        enough hits to cross the occupied threshold and low objects are
        sampled repeatedly. Sixteen headings, two passes, is the sim's
        stand-in for that: same 22.5 deg spacing as the real 12 Hz cadence
        at 1.27 rad/s (~6 deg per scan) gives after decimation, and each
        cell is hit at least twice, matching "the second turn hardens it".
        """
        if pivot:
            for _pass in range(PIVOT_PASSES):
                for k in range(PIVOT_HEADINGS):
                    self.update(truth_occ, robot_x, robot_y,
                                yaw + k * (2.0 * math.pi / PIVOT_HEADINGS),
                                env_mask=env_mask)
        else:
            for _ in range(max(1, scans)):
                self.update(truth_occ, robot_x, robot_y, yaw,
                            env_mask=env_mask)

    # ---------------------------------------------------------- extraction

    def occupied_mask(self) -> torch.Tensor:
        return self.grid >= OCCUPIED_AT

    def rays(self,
             robot_x: torch.Tensor,
             robot_y: torch.Tensor,
             yaw: torch.Tensor,
             n_rays: int,
             max_range: float = RAY_MAX
             ) -> Tuple[torch.Tensor, torch.Tensor]:
        """March the accumulated grid. Returns (distance, valid).

        Index 0 is dead ahead and the index advances counter-clockwise, the
        same convention the deployed extractor uses. Misses read `max_range`.

        `valid` is 1 where the reading is trustworthy: either the ray hit
        something, or its far endpoint lies in space the sensor has actually
        observed. A ray reading max_range with valid=0 means "never looked",
        which is the distinction the robot could not previously make.
        """
        occ = self.occupied_mask()
        b = self.n_envs
        nn = self.n * self.n
        flat_occ = occ.reshape(b, nn)
        flat_obs = self.observed.reshape(b, nn)

        t = self.t[self.t <= max_range]
        offs = torch.arange(n_rays, dtype=torch.float32,
                            device=self.device) * (2.0 * math.pi / n_rays)
        ang = yaw.unsqueeze(1) + offs.unsqueeze(0)                 # (B, R)

        px = robot_x.view(-1, 1, 1) + torch.cos(ang).unsqueeze(-1) * t
        py = robot_y.view(-1, 1, 1) + torch.sin(ang).unsqueeze(-1) * t

        ix, iy = self.world_to_cell(px, py)
        inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        ix = ix.clamp(0, self.n - 1)
        iy = iy.clamp(0, self.n - 1)
        flat = iy * self.n + ix
        e_idx = torch.arange(b, device=self.device).view(-1, 1, 1).expand_as(flat)

        hit = flat_occ[e_idx, flat] & inside
        hit &= (t.view(1, 1, -1) >= RAY_MIN_M)          # see the RAY_MIN_M note

        any_hit = hit.any(dim=-1)
        first = torch.argmax(hit.int(), dim=-1)
        dist = torch.where(any_hit, t[first],
                           torch.full_like(t[first], max_range))

        # Validity: a hit is self-evidently an observation. Otherwise the
        # sensor must have swept essentially the whole ray, which is what
        # separates "genuinely clear to 3 m" from "never looked".
        obs_along = flat_obs[e_idx, flat] & inside
        frac = obs_along.float().mean(dim=-1)
        valid = any_hit | (frac >= OBSERVED_FRACTION)

        return dist.clamp(0.0, max_range), valid

    def low_rays(self, robot_x, robot_y, yaw, n_rays: int,
                 max_range: float = LOW_RAY_MAX) -> torch.Tensor:
        """Distance to the nearest LOW thing per direction, clipped short.

        Same index convention as rays(): 0 dead ahead, advancing CCW. A miss
        reads `max_range`, which after normalising is 1.0 and means "nothing
        low within 1.5 m", NOT "the floor is clear to 3 m". The clip is the
        honest edge of what the sensor can resolve, see tank_spec_sim.
        """
        occ = self.low_grid >= OCCUPIED_AT
        b = self.n_envs
        nn = self.n * self.n
        flat_occ = occ.reshape(b, nn)
        t = self.t[self.t <= max_range]
        offs = torch.arange(n_rays, dtype=torch.float32,
                            device=self.device) * (2.0 * math.pi / n_rays)
        ang = yaw.unsqueeze(1) + offs.unsqueeze(0)
        px = robot_x.view(-1, 1, 1) + torch.cos(ang).unsqueeze(-1) * t
        py = robot_y.view(-1, 1, 1) + torch.sin(ang).unsqueeze(-1) * t
        ix, iy = self.world_to_cell(px, py)
        inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        flat = iy.clamp(0, self.n - 1) * self.n + ix.clamp(0, self.n - 1)
        e_idx = torch.arange(b, device=self.device).view(-1, 1, 1).expand_as(flat)
        hit = flat_occ[e_idx, flat] & inside
        hit &= (t.view(1, 1, -1) >= RAY_MIN_M)
        any_hit = hit.any(dim=-1)
        first = torch.argmax(hit.int(), dim=-1)
        dist = torch.where(any_hit, t[first],
                           torch.full_like(t[first], max_range))
        return dist.clamp(0.0, max_range)

    def coverage(self, robot_x, robot_y, yaw, n_rays: int) -> torch.Tensor:
        """Fraction of rays that are valid. The measured steady value on the
        real robot standing still is 9/16 = 0.5625."""
        _, valid = self.rays(robot_x, robot_y, yaw, n_rays)
        return valid.float().mean(dim=-1)


__all__ = ["SimOccupancyGrid", "OCCUPIED_AT", "HIT_INCREMENT", "HIT_MAX",
           "DECAY", "SELF_RADIUS", "RAY_MIN_M", "RAY_MAX", "LOW_RAY_MAX", "RESOLUTION",
           "SENSOR_FOV_RAD", "SENSOR_FORWARD_OFFSET_M"]
