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
import os
import sys
from typing import Optional, Tuple, Union

import torch

# sensor_fan.py lives at the repo root (shared with the Jetson, exactly like
# wavefront.py) and is the ONE definition of ray directions, the sensor
# offset and the dead zone. See its docstring before touching any of them.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sensor_fan as FAN                    # noqa: E402

from . import mid360_view as MV              # noqa: E402
from . import tank_spec_sim as S            # noqa: E402
from .footprint import box_sdf, to_body_frame   # noqa: E402

# Copied from ray_extractor.py. Changing either without the other breaks the
# guarantee that sim rays and robot rays are the same measurement.
# SYNCED 2026-08-20 to the 2026-08-19 map-hygiene fix on the robot (the
# occupancy ratchet that entombed the tank): one scan is ONE piece of
# evidence per cell, confirmation takes ~4 consecutive scans
# (OCCUPIED_AT 2 -> 3), and sub-threshold evidence nobody is watching
# expires at UNCONFIRMED_DECAY. The sim had drifted from the deployed
# extractor and was confirming obstacles instantly - a policy trained on
# instant confirmation never learns the ~0.3 s appearance lag every real
# obstacle now has.
HIT_INCREMENT = 1.0
HIT_MAX = 5.0
OCCUPIED_AT = 3.0
DECAY = 0.98
UNCONFIRMED_DECAY = 0.80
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
# WHAT THE ROBOT MAY FORGET, mirrored for the view model (2026-11-17,
# CLAUDE.md 48.4 and 49). ray_extractor_v2 fades a near cell when a beam
# demonstrably passed it: from RAY_MIN_M up to an in-band return beyond the
# dead zone (since 2026-08-24, 20.3), or, on a bearing with NO in-band return
# this scan, up to FLOOR_FADE_FRAC of the floor range (since 2026-11-17: the
# Mid-360 looks down, so open floor ahead is all the proof there is). The sim
# only ever faded what it marked SEEN, beyond the dead zone and up to an
# in-band hit, so a mover's trail near the tank or over open floor was never
# forgotten: measured with the scripted driver, 11.8 such cells within 0.6 m
# of the tank at level 5, 8.7 at level 7, 0.0 at level 3 where nothing moves.
# Same value as ray_extractor_v2.FLOOR_FADE_FRAC; test_sim_grid pins the pair.
FLOOR_FADE_FRAC = 0.80
# Startup pivot stand-in for the warm-start seed; see prefill().
# PASSES raised 2 -> 4 with OCCUPIED_AT 3.0: confirmation now takes 4
# consecutive scans (1 + 0.98 + 0.98^2 + 0.98^3 = 3.88 >= 3.0), so a
# two-pass pivot would leave every wall sub-threshold and the boot map
# EMPTY. The real boot pivot is ~120 scans; 64 updates is still far under.
PIVOT_HEADINGS = 16
PIVOT_PASSES = 4
RAY_MAX = 3.0
RESOLUTION = 0.05
# Bounds the cost of one clear_swept call, same value and same job as
# ray_extractor_v2.MAX_SWEEP_SUBSTEPS.
MAX_SWEEP_SUBSTEPS = 16
# The planner-map mirror (see plan_occ in __init__): world_map's vote rules,
# rate-scaled from its ~2 Hz fold cadence to this grid's 12.5 Hz updates.
PLAN_VOTE_UP = 1.0
PLAN_VOTE_DOWN = -0.5
PLAN_VOTE_SCALE = 2.0 / S.CLOUD_HZ
PLAN_HIT_MAX = 8.0
PLAN_OCCUPIED_AT = 2.0
# The near-field dead zone, a disc on the SENSOR (sensor_fan.py). The 32 deg
# down-tilt means no beam lands on the sensing band closer than ~15 cm from
# the sensor, so nothing that close can be FRESHLY seen: no hit, no observed
# marking. Rays still READ remembered cells there - the accumulated map is
# exactly what covers the blind disc - which is why the march floor below
# stays at RAY_MIN_M and does not grow to the dead zone. The zone only
# bites for things never mapped from further out: the 2026-08-17 bag.
DEAD_ZONE_M = FAN.SENSOR_DEAD_ZONE_M
# Where a NEW HIT can start, which is not the dead zone. The robot paints from SELF_RADIUS of the
# turning point (ray_extractor.update) and only refuses to call a cell FREE inside DEAD_ZONE_M
# (CLAUDE.md 20.25); the lowest beam ahead reaches a 5 cm object at (0.259 - 0.05) / tan(61.6 deg)
# = 0.113 m. Calculated. The closest real in-band return ahead in the drives is 0.29 m.
NEAR_HIT_M = 0.12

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

SENSOR_FOV_RAD = math.radians(FAN.LIVE_FOV_DEG)
# (SENSOR_FORWARD_OFFSET_M is imported from sensor_fan above: the L2 sits
# ahead of the centre of rotation, and there is exactly one number for it.)

# Angular sampling must be fine enough that adjacent sensor rays do not leave
# an unmarked cell between them at maximum range:
#     spacing < RESOLUTION / RAY_MAX = 0.05 / 3.0 = 0.0167 rad = 0.955 deg
# 200 deg / 256 rays = 0.78 deg, which leaves a 0.041 m gap at 3 m, inside one
# cell. 128 rays gives 1.575 deg and 0.082 m, which punches holes in the
# observed mask and makes forward rays read as unobserved.
# 290 deg / 320 rays = 0.91 deg, under the 0.955 deg bound above. Was 256 over 200 deg.
N_SENSOR_RAYS = 320

# A ray counts as observed when the sensor has swept essentially all of it.
# Testing a single endpoint cell is too brittle. (Extraction rays are now
# cast from the SENSOR, same as the filling, so the old one-cell parallax
# between the two is gone; 0.9 keeps a margin for cell-boundary jitter.)
OBSERVED_FRACTION = 0.9

SENSOR_FORWARD_OFFSET_M = FAN.SENSOR_FORWARD_OFFSET_M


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
                 view_model: bool = False,
                 ray_chunk: int = 32,
                 elem_budget: int = 6_000_000,
                 camera_low: bool = False):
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
        # Cells the current scan may FORGET, a superset of _seen_flat under
        # the view model. See FLOOR_FADE_FRAC. Same layout.
        self._fade_flat = torch.zeros_like(self._seen_flat)
        # Second accumulation layer: things on the floor BELOW the main band.
        # Same lattice, same decay, same threshold, so a low reading means the
        # same kind of thing a main reading does.
        self.low_grid = torch.zeros((self.n_envs, self.n, self.n),
                                    dtype=torch.float32, device=self.device)
        # -- WHO OWNS THE LOW LAYER (sim/camera_sim.py) ---------------------
        # Default False, and at False every line below this is unreachable and
        # the whole class behaves exactly as it did before the camera existed.
        #
        # At True the LiDAR stops writing AND STOPS DECAYING `low_grid`, and
        # `mark_camera` becomes its only writer. That is not tidiness. With
        # `low_occ=None` - which is what LOW_CHANNEL_ENABLED False means - the
        # fold at the end of update() still runs, and it decays every cell the
        # LiDAR did not sweep and did not hit at UNCONFIRMED_DECAY 0.80 per
        # scan. The camera's whole value is the 157.5 deg rear arc the LiDAR
        # never sweeps, so at 12.5 Hz of LiDAR against 5 Hz of camera the
        # LiDAR would erase the camera's evidence faster than it could ever
        # accumulate. Pinned in BOTH directions by test group 10.
        self.camera_low = bool(camera_low)
        # Cells the CAMERA has observed, cumulative and distinct from
        # `observed`. It must be its own mask: `observed` moves on every LiDAR
        # scan, so a potential built on it would rise from plain driving and
        # dilute the signal that is meant to teach the policy to AIM. See
        # camera_sim's LOOKING POTENTIAL block.
        self.cam_observed = torch.zeros((self.n_envs, self.n, self.n),
                                        dtype=torch.bool, device=self.device)
        # Allocated on first camera fold, same sentinel-slot layout as
        # _obs_flat so the same fixed-size scatter works.
        self._cam_seen_flat = None
        self._cam_hit_flat = None
        self._cam_disc = {}
        self._obs_flat = torch.zeros(self.n_envs * self.n * self.n + 1,
                                     dtype=torch.bool, device=self.device)
        # Cells hit by the CURRENT scan, one vote per cell however many
        # sensor rays or cloud points land in it - the 2026-08-19 rule.
        # Same sentinel-slot layout as _obs_flat.
        self._hit_flat = torch.zeros_like(self._obs_flat)
        self._lowhit_flat = torch.zeros_like(self._obs_flat)
        # THE PLANNER'S OWN MAP (chnages.md item 5). The observation grid
        # above forgets what it stops looking at in seconds - it must, it
        # matches the deployed extractor. Planning on it meant the wavefront
        # was built on "whatever is within ~3 m right now" and routed
        # through walls it had already seen, snapping the waypoint stream
        # whenever one came back into view. This layer mirrors the deployed
        # world_map.integrate_grid() instead: every cell inside the
        # CUMULATIVE observed mask votes each fold - occupied in the
        # observation grid -> +1.0, observed but not occupied -> -0.5 -
        # clipped to [0, 8], occupied at >= 2.0. Unobserved cells are never
        # touched, which is what makes this map REMEMBER the room. The robot
        # folds at ~2 Hz against this grid's 12.5 Hz updates, so the votes
        # are scaled by 2/12.5: a new wall reaches the plan map about 1.3 s
        # after first sight (0.33 s to confirm + 1.0 s of votes), matching
        # the hardware end to end.
        self.plan_occ = torch.zeros(shape, dtype=torch.float32,
                                    device=self.device)

        # -- THE BODY ERASER, ported from ray_extractor_v2 (CLAUDE.md 20.21)
        # The robot clears every cell its own chassis has swept through:
        # `clear_footprint` for the pose it is at, `clear_swept` for the
        # strip between two poses. That claim needs no cloud and no sensor
        # model - the body is physically there, so nothing else is - and it
        # is what stopped the tank caging itself in phantom obstacles.
        #
        # The simulator's grid had neither, so its map behaved differently
        # from the robot's, which means the planner routed differently,
        # which means the policy read a different waypoint stream than the
        # one it will meet on hardware.
        #
        # Window sized to the BODY, not to footprint.py's 0.60 m clearance
        # window: only cells the rectangle can actually cover matter here,
        # which is 13 x 13 rather than 35 x 35, about 7x less work per call.
        #
        # THE BARE BODY, NOT THE ENVELOPE. This read `S.LENGTH_M` (0.3048)
        # until 2026-09-08 while `ray_extractor_v2.clear_footprint` has always
        # used `BARE_BODY_LENGTH_M` (0.2700), and that module says why:
        # LENGTH_M is the COLLISION envelope and includes the LiDAR
        # extension, which is up in the air. A 15 cm object can sit under
        # that overhang, inside the sensing band, so erasing the cell is a
        # claim the body does not support. What is provably standing on the
        # floor is the bare box.
        #
        # Measured over 24 headings on the 5 cm grid: the envelope erased 22
        # cells a call against the bare body's 20, so the SIM WAS CLEARING
        # 10% MORE GROUND THAN THE ROBOT, mean 2 cells and up to 4, and the
        # extra cells are exactly the ones at the nose and tail. The error
        # ran in the direction that matters: the sim's map came up cleaner
        # near the body than the robot's ever will, which is the phantom
        # cage of CLAUDE.md 20.20 being trained away rather than trained
        # against. Found by a documentation sweep that noticed the two
        # docstrings quoting different chassis lengths for the same
        # rectangle - the comments disagreed because the code did.
        #
        # Pinned against the robot's copy in verify_fixlists; clearing is the
        # one operation where being conservative means clearing LESS.
        self._body_half_len = 0.5 * S.BARE_BODY_LENGTH_M
        self._body_half_wid = 0.5 * S.BARE_BODY_WIDTH_M
        self._body_offset_x = S.BODY_OFFSET_X_M
        reach = (math.hypot(self._body_half_len, self._body_half_wid)
                 + abs(self._body_offset_x) + self.res)
        kb = int(math.ceil(reach / self.res))
        kk = 2 * kb + 1
        _b_off = torch.arange(-kb, kb + 1, dtype=torch.long,
                              device=self.device)
        self._sw_off_x = _b_off.view(1, kk, 1).expand(1, kk, kk).reshape(1, -1)
        self._sw_off_y = _b_off.view(1, 1, kk).expand(1, kk, kk).reshape(1, -1)
        # Sub-steps per clear_swept call, from the WORST CASE the dynamics
        # allow rather than from the data. Reading it off the batch would
        # force a device sync every body step at 4096 envs, to answer a
        # question the constants already settle: the fastest point of the
        # body is a corner at SWEPT_RADIUS_M, so one 50 Hz step can move it
        # at most (V_MAX + W_MAX * SWEPT_RADIUS_M) * CONTROL_DT = 0.0145 m,
        # which is under the half-cell 0.025 m that guarantees consecutive
        # rectangles overlap. So this evaluates to 1 at the body rate, and
        # only grows if the step rate or the speed limits ever change.
        _max_travel = ((S.V_MAX + S.W_MAX * S.SWEPT_RADIUS_M) * S.CONTROL_DT)
        self._sweep_substeps = int(min(
            MAX_SWEEP_SUBSTEPS,
            max(1, math.ceil(_max_travel / (0.5 * self.res)))))
        # last pose each env was cleared at, and whether it is meaningful
        # (a freshly reset env must not sweep a line from its old room)
        self._last_swept = torch.zeros((self.n_envs, 3), dtype=torch.float32,
                                       device=self.device)
        self._swept_valid = torch.zeros(self.n_envs, dtype=torch.bool,
                                        device=self.device)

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

        # -- WHAT THE MID-360 CAN SEE (sim/mid360_view.py, MID360_PLAN 8.1) --
        # False is the old exact view: every solid is seen at any range, and
        # every ray marks what it passed through. Direct users of this class
        # and exact-geometry tests want that. TankTask turns this on.
        #
        # True reproduces two things the robot does and the old view did not:
        #   1. a cell is hit only with the measured chance for its range and
        #      bearing, which is zero past the top of the view (1.66 m ahead)
        #   2. a bearing marks space as looked through ONLY when it has an
        #      in-band return this scan, because _visibility throws floor
        #      returns away. So open floor ahead stays UNKNOWN and those rays
        #      read invalid. In drives 3, 4 and 5, 52-75% of ahead rays read
        #      valid against 99.9% in the old sim.
        self.view_model = bool(view_model)
        a = self.sensor_angles
        adeg = torch.rad2deg(a).abs().cpu().numpy()
        import numpy as _np
        bear = _np.asarray(MV.BEARINGS_DEG, dtype=_np.float32)
        tab = _np.asarray(MV.HIT_PROB, dtype=_np.float32)
        hp = _np.stack([_np.interp(adeg, bear, tab[:, j])
                        for j in range(tab.shape[1])], axis=1)
        self._hit_prob = torch.as_tensor(hp, dtype=torch.float32,
                                         device=self.device)   # (R, n ranges)
        self._mv_r0 = float(MV.RANGES_M[0])
        self._mv_dr = float(MV.RANGES_M[1] - MV.RANGES_M[0])
        self._mv_nr = len(MV.RANGES_M)
        self._top_slope = torch.as_tensor(
            _np.interp(adeg, bear, _np.asarray(MV.TOP_SLOPE, dtype=_np.float32)),
            dtype=torch.float32, device=self.device)           # (R,)
        # (B, R) multiplier on range into the table, from the episode's lean.
        self.lean_k = torch.ones((self.n_envs, a.numel()), dtype=torch.float32,
                                 device=self.device)
        # First range along each ray that can be painted: NEAR_HIT_M from the
        # sensor and SELF_RADIUS from the turning point, the robot's own gate.
        off = SENSOR_FORWARD_OFFSET_M
        tt = self.t.view(1, -1)
        d2 = off * off + tt * tt + 2.0 * off * tt * torch.cos(a).view(-1, 1)
        okc = (d2 >= SELF_RADIUS * SELF_RADIUS) & (tt >= NEAR_HIT_M)
        self._near_hit = self.t[torch.argmax(okc.int(), dim=1)]
        # Where each bearing's TOP beam meets the floor, the farthest floor
        # return it can give: LIDAR_HEIGHT_M / tan(depression). A top beam at
        # or above level reaches no floor in range, so the march length
        # stands in. The lean stretches it per episode, see update().
        slope = self._top_slope
        self._floor_reach = torch.where(
            slope > 0.005, MV.LIDAR_HEIGHT_M / slope.clamp(min=0.005),
            torch.full_like(slope, RAY_MAX))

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
        self.plan_occ[idx] = 0.0
        self.observed[idx] = False          # writes through the flat view
        self.cam_observed[idx] = False      # the LOOKING potential resets too
        # A reset env is somewhere else now. Without this the next
        # clear_swept would erase a straight line between two rooms.
        self._swept_valid[idx] = False

    # -------------------------------------------------------------- update

    def set_lean(self, idx: torch.Tensor, nose_deg: torch.Tensor,
                 side_deg: torch.Tensor) -> None:
        """Set these environments' chassis lean for the view model.

        The floor fit follows a lean, so heights do not move; only the top of
        the view does. Going `depression` further down shortens the limit by
        tan(new) / tan(old), which is applied as a stretch on range into the
        table. Where the top beam is at or above level there is no limit to
        shorten, so nothing changes. Clamped, because the ratio has a pole at
        a beam that the lean brings exactly level.
        """
        if idx.numel() == 0:
            return
        a = self.sensor_angles.view(1, -1)
        d = (nose_deg.view(-1, 1) * torch.cos(a)
             + side_deg.view(-1, 1) * torch.sin(a))
        slope = self._top_slope.view(1, -1)
        new = torch.tan(torch.atan(slope) + torch.deg2rad(d))
        k = torch.where(slope > 0.005,
                        (new / slope.clamp(min=0.005)).clamp(0.2, 3.0),
                        torch.ones_like(new))
        self.lean_k[idx] = k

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
        if low_occ is not None and self.camera_low:
            raise ValueError(
                "camera_low=True means the CAMERA owns low_grid, so the LiDAR "
                "must not also be handed low_occ. Two writers on one layer "
                "with two different evidence cadences is how the low channel "
                "went wrong the first time (CLAUDE.md 22).")
        self._seen_flat[:] = False
        self._fade_flat[:] = False
        self._hit_flat[:] = False
        self._lowhit_flat[:] = False

        # The sensor is ahead of the centre of rotation, which is why a pivot
        # swings the reported position. Model it, since it changes which cells
        # are visible from a given pose.
        sx = robot_x + SENSOR_FORWARD_OFFSET_M * torch.cos(yaw)
        sy = robot_y + SENSOR_FORWARD_OFFSET_M * torch.sin(yaw)

        b = self.n_envs
        nn = self.n * self.n
        flat_truth = truth_occ.reshape(b, nn)
        flat_low = (low_occ.reshape(b, nn) if low_occ is not None else None)
        sentinel = b * nn                       # the spare slot in _obs_flat
        # No fresh return can originate inside the dead zone (sensor_fan):
        # samples closer than this to the SENSOR mark nothing and hit
        # nothing. A solid cell in there still occludes what is behind it -
        # the conservative model - it is simply not updated this scan.
        near_ok = (self.t >= DEAD_ZONE_M).view(1, 1, -1)
        # One draw per cell per scan, however many sensor rays land on it,
        # with no per-cell allocation: at 4096 envs a whole-grid torch.rand is
        # 105 M floats every scan. A multiplicative hash of the cell index,
        # shifted by a fresh per-env seed, is uniform enough for this and
        # costs one float per ray.
        seed = (torch.rand(self.n_envs, device=self.device)
                if self.view_model else None)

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
                seen = (s_idx <= first.unsqueeze(-1)) & inside & near_ok
                if self.view_model:
                    t_stop = self.t[first]
                    j = ((t_stop * self.lean_k[eids][:, lo:hi] - self._mv_r0)
                         / self._mv_dr).round().long().clamp(0, self._mv_nr - 1)
                    rows = torch.arange(lo, hi, device=self.device).view(
                        1, -1).expand_as(first)
                    p = self._hit_prob[rows, j]
                    c = torch.gather(flat, -1, first.unsqueeze(-1)).squeeze(-1).float()
                    u = torch.frac(c * 0.6180339887 + torch.remainder(c, 251.0) * 0.0731
                                   + seed[eids].unsqueeze(1))
                    got = u < p
                    # No in-band return on this bearing means nothing was
                    # looked through as far as the map can say.
                    seen = seen & got.unsqueeze(-1)
                    # WHAT MAY BE FORGOTTEN, as ray_extractor_v2 decides it.
                    # With an in-band return beyond the dead zone: from
                    # RAY_MIN_M up to it. With none: up to FLOOR_FADE_FRAC
                    # of where the top beam meets the floor, stretched by
                    # this episode's lean, and never at or past the first
                    # solid cell, which no beam passes in reality.
                    far_ok = (self.t >= RAY_MIN_M).view(1, 1, -1)
                    anchored = got & (t_stop >= DEAD_ZONE_M)
                    fade = ((s_idx <= first.unsqueeze(-1)) & inside & far_ok
                            & anchored.unsqueeze(-1))
                    reach = (FLOOR_FADE_FRAC * self._floor_reach[lo:hi]
                             / self.lean_k[eids][:, lo:hi])          # (E, R)
                    lim = torch.where(any_hit, first,
                                      torch.full_like(first, n_s))
                    floor = ((self.t.view(1, 1, -1) <= reach.unsqueeze(-1))
                             & (s_idx < lim.unsqueeze(-1)) & inside & far_ok
                             & ~got.unsqueeze(-1))
                    fade = fade | floor
                    lin_f = eids.view(-1, 1, 1) * nn + flat
                    lin_f = torch.where(fade, lin_f,
                                        torch.full_like(lin_f, sentinel))
                    self._fade_flat[lin_f.view(-1)] = True

                # Mark observed, fixed size: samples that are NOT seen are
                # redirected to the sentinel slot instead of being filtered
                # out. Same result, no variable-size allocation, no sync.
                lin = eids.view(-1, 1, 1) * nn + flat
                lin = torch.where(seen, lin, torch.full_like(lin, sentinel))
                self._obs_flat[lin.view(-1)] = True
                self._seen_flat[lin.view(-1)] = True

                # Record the hit cell - as a BOOL, one vote per cell per
                # scan however many sensor rays converge on it, which is the
                # 2026-08-19 rule. A stop inside the dead zone is no return.
                if self.view_model:
                    hit_ok = any_hit & got & (t_stop >= self._near_hit[lo:hi])
                else:
                    hit_ok = any_hit & (self.t[first] >= DEAD_ZONE_M)
                hit_c = torch.gather(flat, -1, first.unsqueeze(-1)).squeeze(-1)
                lin_h = eids.view(-1, 1) * nn + hit_c               # (E, R)
                lin_h = torch.where(hit_ok, lin_h,
                                    torch.full_like(lin_h, sentinel))
                self._hit_flat[lin_h.view(-1)] = True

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
                    got = (any_st & is_low
                           & (self.t[first_l] >= DEAD_ZONE_M))
                    cell_l = torch.gather(flat, -1,
                                          first_l.unsqueeze(-1)).squeeze(-1)
                    lin_l = eids.view(-1, 1) * nn + cell_l
                    lin_l = torch.where(got, lin_l,
                                        torch.full_like(lin_l, sentinel))
                    self._lowhit_flat[lin_l.view(-1)] = True

        # THE EVIDENCE RULES, in the deployed extractor's order and with its
        # constants (ray_extractor.py, 2026-08-19):
        #   seen cells fade by DECAY - being watched and missed is
        #     informative, however established the cell is
        #   sub-threshold cells neither hit NOR watched expire at
        #     UNCONFIRMED_DECAY - pending evidence nobody renews dies, which
        #     is what stopped stray returns walling in a parked robot
        #   hit cells then gain exactly HIT_INCREMENT - one scan, one vote
        seen_m = self._seen_flat[:-1]
        hit_m = self._hit_flat[:-1]
        lowhit_m = self._lowhit_flat[:-1]
        # only the envs THIS call updated may have their pending evidence
        # expire - a masked reset-path update must not fade anyone else's
        upd = torch.zeros(b, dtype=torch.bool, device=self.device)
        upd[env_ids] = True
        updflat = upd.view(b, 1, 1).expand(b, self.n, self.n).reshape(-1)

        gflat = self.grid.view(-1)
        # The view model fades the wider mask, as the robot does; the exact
        # view keeps seen == fade, byte for byte the old rule. Unconfirmed
        # expiry still keys on SEEN and compounds, the robot's order.
        fade_m = self._fade_flat[:-1] | seen_m if self.view_model else seen_m
        factor = torch.where(fade_m, self.decay, 1.0)
        factor = torch.where(updflat & ~seen_m & ~hit_m
                             & (gflat < OCCUPIED_AT),
                             factor * UNCONFIRMED_DECAY, factor)
        gflat.mul_(factor)
        gflat.add_(hit_m.float() * HIT_INCREMENT)

        # The LiDAR's low fold. Skipped entirely when the CAMERA owns this
        # layer - see the camera_low note in __init__ - because the erosion,
        # not the writing, is what would destroy the camera's evidence.
        if not self.camera_low:
            lflat = self.low_grid.view(-1)
            lfac = torch.where(seen_m, self.decay, 1.0)
            lfac = torch.where(updflat & ~seen_m & ~lowhit_m
                               & (lflat < OCCUPIED_AT),
                               UNCONFIRMED_DECAY, lfac)
            lflat.mul_(lfac)
            lflat.add_(lowhit_m.float() * HIT_INCREMENT)
            self.low_grid.clamp_(0.0, HIT_MAX)

        self.grid.clamp_(0.0, HIT_MAX)

        # The planner layer - see the plan_occ note in __init__. Votes are
        # gated by the CUMULATIVE observed mask, so what the sensor cannot
        # currently see is neither reinforced nor forgotten.
        obs_m = self._obs_flat[:-1]
        occ_now = gflat >= OCCUPIED_AT
        pflat = self.plan_occ.view(-1)
        pflat.add_(PLAN_VOTE_SCALE
                   * torch.where(updflat & obs_m,
                                 torch.where(occ_now, PLAN_VOTE_UP,
                                             PLAN_VOTE_DOWN),
                                 torch.zeros_like(pflat)))
        pflat.clamp_(0.0, PLAN_HIT_MAX)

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

    # ------------------------------------------------------- body eraser

    def clear_footprint(self, x: torch.Tensor, y: torch.Tensor,
                        yaw: torch.Tensor) -> None:
        """Erase the cells the chassis rectangle is standing on.

        THE ROBOT'S BODY IS POSITIVE EVIDENCE OF FREE SPACE. Everywhere else
        this grid reasons from absence of evidence; this is the one place
        that argument does not apply, because the robot is physically there.

        The RECTANGLE, not the bounding circle: the circle is 0.1906 m and
        the bare chassis is 0.2700 x 0.1905, so a circle covers corners the body
        does not occupy and would erase real obstacles alongside it. Same
        rule, same shape and same three writes as
        ray_extractor_v2.clear_footprint - occupancy and low go to zero, and
        the cell is marked OBSERVED, because it is not unknown, it is empty.

        plan_occ is deliberately NOT written. On the robot the planner's map
        is a separate layer fed by votes from this one, so clearing a cell
        here reaches the plan through the normal fold and at the normal
        rate. Zeroing it directly would make the sim's planner forget faster
        than the robot's does, which is the mismatch this port exists to
        remove.
        """
        b = self.n_envs
        ix = torch.floor((x - self.origin_x) / self.res).long().view(b, 1)
        iy = torch.floor((y - self.origin_y) / self.res).long().view(b, 1)
        cx = ix + self._sw_off_x
        cy = iy + self._sw_off_y
        inside = (cx >= 0) & (cx < self.n) & (cy >= 0) & (cy < self.n)

        px = self.origin_x + (cx.float() + 0.5) * self.res
        py = self.origin_y + (cy.float() + 0.5) * self.res
        dx, dy = to_body_frame(px, py, x.view(b, 1), y.view(b, 1),
                               yaw.view(b, 1))
        dx = dx - self._body_offset_x       # into the RECTANGLE's frame
        under = inside & (box_sdf(dx, dy, self._body_half_len,
                                  self._body_half_wid) < 0.0)
        if not bool(under.any()):
            return

        # Linear index into the flat (B*n*n) buffers. The clamp only ever
        # touches entries that are already out of `inside`, and those are
        # masked out, so no clamped duplicate can race a real write.
        env = torch.arange(b, device=self.device).view(b, 1)
        # [iy, ix], AND THAT IS NOT A DETAIL. Every other path in this file
        # builds `iy * self.n + ix` - see rays(), low_rays() and update() -
        # and the deployed twin does the same: ray_extractor_v2's
        # clear_footprint does `yy, xx = iy[m], ix[m]` then `grid[yy, xx]`.
        # This line was `cx * self.n + cy`, so the SIM's body eraser cleared
        # the MIRROR IMAGE of the footprint about the grid diagonal, which is
        # wrong in both directions at once: the phantom cells under the tank
        # were never cleared, and real cells at the mirrored position were.
        # Found 2026-09-06. It had been wrong since the eraser was written
        # (CLAUDE.md 25.3), so every training run from model_3000 onward
        # trained against a simulator that did not model the fix CLAUDE.md
        # 20.21 built to kill the phantom cage, while the ROBOT did.
        lin = (env * (self.n * self.n)
               + cy.clamp(0, self.n - 1) * self.n
               + cx.clamp(0, self.n - 1))
        sel = lin[under]
        self.grid.view(-1)[sel] = 0.0
        self.low_grid.view(-1)[sel] = 0.0
        self._obs_flat[sel] = True          # empty, not unknown

    def clear_swept(self, x: torch.Tensor, y: torch.Tensor,
                    yaw: torch.Tensor) -> None:
        """Clear the whole strip the chassis swept since the last call.

        `clear_footprint` asserts the strongest evidence the robot has, but
        only about ONE pose. A tank pivoting at W_MAX turns 2.3 deg between
        50 Hz body steps and its rear corner travels 0.83 cm; on the robot,
        where this ran at the 10 Hz scan rate, that sliver was 4.2 cm and it
        was exactly where the phantom ring lived (CLAUDE.md 20.20).

        Called at the BODY rate here, which is the robot's control rate, so
        `_sweep_substeps` is 1 in the current configuration and this reduces
        to one clear_footprint call. The interpolation is kept anyway
        because it is what makes the claim rate-independent: raise W_MAX or
        drop the step rate and the sub-stepping starts doing real work
        without anyone having to notice.
        """
        prev = self._last_swept
        pv = self._swept_valid.float().view(-1, 1)
        # An env with no valid previous pose sweeps from where it is now,
        # which degenerates to clear_footprint - never a line from its
        # previous room.
        px = torch.lerp(x, prev[:, 0], pv.view(-1))
        py = torch.lerp(y, prev[:, 1], pv.view(-1))
        pyaw = torch.where(self._swept_valid, prev[:, 2], yaw)

        dyaw = torch.atan2(torch.sin(yaw - pyaw), torch.cos(yaw - pyaw))
        n = self._sweep_substeps
        for i in range(1, n + 1):
            f = i / n
            self.clear_footprint(px + (x - px) * f,
                                 py + (y - py) * f,
                                 pyaw + dyaw * f)

        self._last_swept[:, 0] = x
        self._last_swept[:, 1] = y
        self._last_swept[:, 2] = yaw
        self._swept_valid[:] = True

    def occupied_mask(self) -> torch.Tensor:
        return self.grid >= OCCUPIED_AT

    def plan_mask(self) -> torch.Tensor:
        """What the PLANNER routes on: remembers everything it has ever
        confirmed until the sensor looks there again and disagrees. See the
        plan_occ note in __init__; the observation grid keeps its own faster
        rules and the two are split on purpose (chnages.md item 5)."""
        return self.plan_occ >= PLAN_OCCUPIED_AT

    def _offsets(self, rays_spec) -> torch.Tensor:
        """Robot-frame ray directions: an int means a legacy full circle
        (index 0 dead ahead, CCW), anything else is a tensor/sequence of
        explicit angles - the deployed fan comes from sensor_fan.py."""
        if isinstance(rays_spec, int):
            return torch.arange(rays_spec, dtype=torch.float32,
                                device=self.device) \
                * (2.0 * math.pi / rays_spec)
        return torch.as_tensor(rays_spec, dtype=torch.float32,
                               device=self.device)

    def rays(self,
             robot_x: torch.Tensor,
             robot_y: torch.Tensor,
             yaw: torch.Tensor,
             rays_spec: Union[int, torch.Tensor],
             max_range: float = RAY_MAX
             ) -> Tuple[torch.Tensor, torch.Tensor]:
        """March the accumulated grid. Returns (distance, valid).

        `rays_spec` is either a full-circle ray count (legacy, index 0 dead
        ahead advancing CCW) or an explicit tensor of robot-frame angles
        (the front fan plus rear sectors from sensor_fan.py). Misses read
        `max_range`.

        Rays are cast FROM THE SENSOR, not the chassis centre - the same
        origin that fills the grid, matching the deployed extractor
        (aug20night.md 2.3: "sim and robot agreed with each other and both
        disagreed with the hardware").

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
        offs = self._offsets(rays_spec)
        ang = yaw.unsqueeze(1) + offs.unsqueeze(0)                 # (B, R)

        sx = robot_x + SENSOR_FORWARD_OFFSET_M * torch.cos(yaw)
        sy = robot_y + SENSOR_FORWARD_OFFSET_M * torch.sin(yaw)
        px = sx.view(-1, 1, 1) + torch.cos(ang).unsqueeze(-1) * t
        py = sy.view(-1, 1, 1) + torch.sin(ang).unsqueeze(-1) * t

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
        # Do not count the sensor's own dead zone against validity. No beam
        # samples that near-field disc, so those cells are neither clear nor
        # unknown for the purpose of deciding whether the ray was swept.
        sampleable = inside & (t.view(1, 1, -1) >= DEAD_ZONE_M)
        obs_along = flat_obs[e_idx, flat] & sampleable
        denom = sampleable.float().sum(dim=-1).clamp(min=1.0)
        frac = obs_along.float().sum(dim=-1) / denom
        valid = any_hit | (frac >= OBSERVED_FRACTION)

        return dist.clamp(0.0, max_range), valid

    def low_rays(self, robot_x, robot_y, yaw,
                 rays_spec: Union[int, torch.Tensor],
                 max_range: float = LOW_RAY_MAX) -> torch.Tensor:
        """Distance to the nearest LOW thing per direction, clipped short.

        Same conventions as rays(): cast FROM THE SENSOR, `rays_spec` an int
        (legacy full circle) or explicit angles. A miss reads `max_range`,
        which after normalising is 1.0 and means "nothing low within 1.5 m",
        NOT "the floor is clear to 3 m". The clip is the honest edge of what
        the sensor can resolve, see tank_spec_sim.
        """
        occ = self.low_grid >= OCCUPIED_AT
        b = self.n_envs
        nn = self.n * self.n
        flat_occ = occ.reshape(b, nn)
        t = self.t[self.t <= max_range]
        offs = self._offsets(rays_spec)
        ang = yaw.unsqueeze(1) + offs.unsqueeze(0)
        sx = robot_x + SENSOR_FORWARD_OFFSET_M * torch.cos(yaw)
        sy = robot_y + SENSOR_FORWARD_OFFSET_M * torch.sin(yaw)
        px = sx.view(-1, 1, 1) + torch.cos(ang).unsqueeze(-1) * t
        py = sy.view(-1, 1, 1) + torch.sin(ang).unsqueeze(-1) * t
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

    # -------------------------------------------------------- the camera

    def camera_buffers(self):
        """Two CLEARED (B*n*n + 1,) bool scratch buffers for one camera fold.

        Same sentinel-slot trick as `_obs_flat`: a scatter whose masked-out
        entries are redirected to the spare last slot is fixed size, so it
        allocates nothing per call. Boolean-mask indexing here is what
        fragmented the allocator and OOM'd a 4096-env run at iteration 66 with
        3.4 GiB live.

        Allocated lazily, so a grid that never sees a camera never pays the
        two extra bool tensors.
        """
        if self._cam_seen_flat is None:
            nn1 = self.n_envs * self.n * self.n + 1
            self._cam_seen_flat = torch.zeros(nn1, dtype=torch.bool,
                                              device=self.device)
            self._cam_hit_flat = torch.zeros(nn1, dtype=torch.bool,
                                             device=self.device)
        else:
            self._cam_seen_flat[:] = False
            self._cam_hit_flat[:] = False
        return self._cam_seen_flat, self._cam_hit_flat

    def mark_camera(self, seen_flat: torch.Tensor, hit_flat: torch.Tensor,
                    env_mask: Optional[torch.Tensor] = None) -> None:
        """Fold ONE camera frame into `low_grid`, by this grid's own rules.

        `seen_flat` and `hit_flat` come from `camera_buffers()` and are filled
        by `sim.camera_sim.CameraSensor.fold`, which is the only caller.

        THE EVIDENCE RULES ARE NOT BYPASSED, and that is deliberate: they are
        copied from the deployed `ray_extractor.py`, in its order and with its
        constants, so a camera-sourced low reading confirms and expires the
        same way a LiDAR-sourced one does.

            seen cells fade by DECAY - being looked at and missed is
              informative, however established the cell is
            sub-threshold cells neither hit NOR looked at expire at
              UNCONFIRMED_DECAY
            hit cells then gain exactly HIT_INCREMENT - one frame, one vote,
              whatever number of bearings and samples landed in the cell

        So a camera-only obstacle needs FOUR consecutive folds to cross
        OCCUPIED_AT, which at `camera_sim.CAM_FOLD_HZ` 5 Hz is 0.8 s of
        appearance lag. That is the honest number and the policy trains
        against it.

        WHAT THIS DOES NOT TOUCH, and every omission is on purpose:

          `grid`       the main band is the LiDAR's, and a camera return is
                       not a LiDAR return
          `observed`   it gates the main fan's VALIDITY flag and the planner's
                       votes. Marking a camera look as an observation would
                       let a ray read "genuinely clear to 3 m" on the strength
                       of a sensor that never measured that band, and would
                       feed the plan layer geometry the LiDAR never saw
          `plan_occ`   follows from the above; it is fed by votes gated on
                       `observed`, exactly as on the robot

        Only `low_grid` and `cam_observed` move. Pinned by test group 8.
        """
        b = self.n_envs
        seen_m = seen_flat[:-1]
        hit_m = hit_flat[:-1]

        upd = torch.zeros(b, dtype=torch.bool, device=self.device)
        if env_mask is None:
            upd[:] = True
        else:
            upd[env_mask] = True
        updflat = upd.view(b, 1, 1).expand(b, self.n, self.n).reshape(-1)

        lflat = self.low_grid.view(-1)
        lfac = torch.where(seen_m, self.decay, 1.0)
        lfac = torch.where(updflat & ~seen_m & ~hit_m
                           & (lflat < OCCUPIED_AT),
                           UNCONFIRMED_DECAY, lfac)
        lflat.mul_(lfac)
        lflat.add_(hit_m.float() * HIT_INCREMENT)
        self.low_grid.clamp_(0.0, HIT_MAX)

        # Cumulative and never cleared except by reset_idx: this is the
        # LOOKING potential's state, and a potential that could fall on its
        # own would pay the policy twice for the same look.
        self.cam_observed.view(-1).logical_or_(seen_m)

    def cam_unobserved_count(self, x: torch.Tensor, y: torch.Tensor,
                             radius_m: float, stride: int = 1
                             ) -> torch.Tensor:
        """Cells within `radius_m` of (x, y) the CAMERA has not yet observed.

        Returned as (B,) float. This is the raw material for the potential
        `Phi = -cam_unobserved_count(...)` that the gimbal-aiming work package
        needs, and NOTHING HERE IS A REWARD - see camera_sim's LOOKING
        POTENTIAL block for why potential-based shaping is the one shape of
        new reward term that is provably safe to add to this repo.

        `radius_m` should be the camera's own max useful range: it cannot
        observe past that, so counting further cells adds a constant offset
        and no gradient. `stride` samples every n-th cell on each axis, which
        costs 1/stride^2 of the work and leaves Phi a function of state, which
        is all a potential has to be.

        COST, measured on this machine at 160 cells and radius 3.0 m: the disc
        holds 11 305 cells at stride 1 and 2 821 at stride 2, so the gather is
        that many int64 lookups per env. See test group 11 for the timing at
        4096 envs.
        """
        key = (round(float(radius_m), 6), int(stride))
        off = self._cam_disc.get(key)
        if off is None:
            k = int(math.floor(radius_m / self.res))
            a = torch.arange(-k, k + 1, int(stride), dtype=torch.long,
                             device=self.device)
            ox = a.view(-1, 1).expand(a.numel(), a.numel()).reshape(-1)
            oy = a.view(1, -1).expand(a.numel(), a.numel()).reshape(-1)
            # A DISC, not the square window: the camera's reach is a range,
            # and the corners of a square sit 1.41x further out than anything
            # it could ever see.
            keep = (ox.float() ** 2 + oy.float() ** 2) <= (radius_m / self.res) ** 2
            off = (ox[keep].view(1, -1), oy[keep].view(1, -1))
            self._cam_disc[key] = off
        ox, oy = off

        b = self.n_envs
        ix = torch.floor((x.reshape(b, 1) - self.origin_x) / self.res).long()
        iy = torch.floor((y.reshape(b, 1) - self.origin_y) / self.res).long()
        cx = ix + ox
        cy = iy + oy
        inside = (cx >= 0) & (cx < self.n) & (cy >= 0) & (cy < self.n)
        # [iy, ix], the same convention as every other index in this file.
        env = torch.arange(b, device=self.device).view(b, 1)
        lin = (env * (self.n * self.n)
               + cy.clamp(0, self.n - 1) * self.n
               + cx.clamp(0, self.n - 1))
        seen = self.cam_observed.view(-1)[lin.reshape(-1)].view(b, -1)
        # Cells off the grid are not "unobserved space to go and look at",
        # they are not space at all, so they never enter the count.
        return (inside & ~seen).float().sum(dim=-1)

    def coverage(self, robot_x, robot_y, yaw, n_rays: int) -> torch.Tensor:
        """Fraction of rays that are valid. The measured steady value on the
        real robot standing still is 9/16 = 0.5625."""
        _, valid = self.rays(robot_x, robot_y, yaw, n_rays)
        return valid.float().mean(dim=-1)


__all__ = ["SimOccupancyGrid", "OCCUPIED_AT", "HIT_INCREMENT", "HIT_MAX",
           "DECAY", "UNCONFIRMED_DECAY", "SELF_RADIUS", "RAY_MIN_M",
           "RAY_MAX", "LOW_RAY_MAX", "RESOLUTION", "DEAD_ZONE_M",
           "SENSOR_FOV_RAD", "SENSOR_FORWARD_OFFSET_M",
           "PLAN_OCCUPIED_AT", "PLAN_HIT_MAX"]
