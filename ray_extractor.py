"""Rolling occupancy grid and 16-ray extractor for the tank navigator.

Turns a FAST-LIO2 point cloud into the 16 ray distances TankPolicy expects.

Pipeline, matching the sim sensing band exactly:
  1. keep cloud points whose height above the floor is in [0.07, 0.48] m
     (0.48 is the tank's own TAPED 0.4318 m height plus 4.8 cm of headroom -
     anything taller than that is an overhang it can drive under, not an
     obstacle. This line said 0.3302 until 2026-09-08, which was neither the
     old height nor the new one: it was the chassis LENGTH, copied into a
     height by hand. See BAND_Z_MAX below for the derivation that replaced it)
  2. drop them into a 5 cm rolling 2D occupancy grid, ~8 m across, that
     recenters on the robot. Flattening the height band into a 2D grid IS the
     column-min the sim performs by taking the min over three height slices,
     so the training invariant (everything collidable is ray-visible) holds.
  3. extract 16 distances, index 0 dead ahead, counter-clockwise, clipped 3 m

WHY RAYCASTING AND NOT SECTOR-MIN
---------------------------------
The deployment sketch called for "nearest occupied cell per sector". That is
NOT what the policy was trained on. In sim the readings come from 16
infinitely thin analytic rays, and adjacent rays diverge by about 0.39 x
distance (1.18 m apart at 3 m), so a thin ray genuinely misses obstacles that
sit between rays. A sector minimum would report those misses as hits and hand
the policy systematically shorter readings than any it saw in training.

extract_rays() therefore marches each ray through the grid, reproducing the
sim semantics. extract_rays_sector_min() implements the conservative variant;
it reads shorter, never longer, so it is strictly safer but out of
distribution. Keep the default unless hardware testing shows the policy
clipping obstacles that fall between rays, and change it only as a deliberate
experiment with the difference logged.

All coordinates are the odom frame produced by FAST-LIO2, in metres, with the
floor at z = 0. See calibrate_floor_offset() if the odom origin is not the
floor.
"""

from __future__ import annotations

import math

import numpy as np

# The one definition of ray directions, the sensor offset and the dead zone,
# shared with the simulator (sensor_fan.py sits beside this file, exactly as
# wavefront.py does).
from sensor_fan import SENSOR_FORWARD_OFFSET_M

# Sim-matched constants. Do not change without retraining.
RAY_COUNT = 16
RAY_MAX = 3.0
BAND_Z_MIN = 0.05     # m above floor, Pranav's choice 2026-11-03, was 0.07; S.BAND_Z_MIN
# THE LID IS THE TANK'S OWN HEIGHT, and it moved on 2026-09-08.
#
# The rule this encodes, in Pranav's words: "i want the tank to be able to go
# under things that are taller than it. if its not taller then i would like
# the tank to avoid it." So the lid is where the tank stops, plus headroom.
#
# It read 0.35 for a year, justified by "the tank is 0.3048 m tall". That
# justification stopped being true when the camera went on: the gimbal, the
# RealSense and the riser that lifts the lens clear of the LiDAR bring the
# tank to a TAPED 17 in = 0.4318 m. A lid at 0.35 therefore threw away
# returns from 0.35 to 0.4318 m - 8.2 cm of things that hit the tank -
# and reported them as open floor.
#
#     tank top, taped 2026-09-08                        0.4318 m
#     headroom an overhang must leave to be passed       0.048 m
#     BAND_Z_MAX                                         0.480 m
#
# The 4.8 cm of headroom is the same design intent the 0.35 had (block an
# overhang that leaves nothing, pass the rest), re-derived on the new height
# rather than carried over: a shelf at 0.50 m still passes with 6.8 cm to
# spare, a coffee table at 0.40 m is now correctly refused.
#
# THIS ONLY EVER MATTERED FOR OVERHANGS, which is why it is not a retrain.
# A solid box standing on the floor returns off its FRONT FACE all the way
# up, so it was always inside 0.07-0.35 and always reported. The lid decides
# one thing only: what happens to something with clear air beneath it - a
# table top, a desk, a counter, a windowsill. The simulator generates no
# overhangs at all (`world_gen` builds solid columns and `visible()` has no
# upper bound), so no policy has ever been trained on this case in either
# direction, and raising the lid moves the ROBOT toward the sim rather than
# away from it. See CLAUDE.md 22 for what the reverse costs.
#
# Pinned against S.HEIGHT_M in verify_fixlists; the two cannot move alone.
BAND_Z_MAX = 0.505    # S.HEIGHT_M 0.4572 + the same 4.8 cm of headroom; was 0.48

# Grid defaults
RESOLUTION = 0.05     # m per cell
WINDOW_M = 8.0        # m across the rolling window
HIT_INCREMENT = 1.0
HIT_MAX = 5.0
OCCUPIED_AT = 3.0     # a cell is solid after ~4 CONSECUTIVE scans of hits
                      # (0.33 s at 12 Hz: the 0.98 seen-decay shaves each vote,
                      # so 3 hits reach 2.94); see UNCONFIRMED_DECAY below
DECAY = 0.98          # per update, forgets stale and moving obstacles
# Unconfirmed evidence expires unless it keeps being re-hit. DECAY above only
# runs on cells the current scan looked through, which is right for CONFIRMED
# obstacles (memory of what the sensor cannot currently see is the point of
# the grid) but wrong for single stray returns: a cell holding one hit in a
# sector the sensor never revisits kept it forever, so random close-range
# scatter (measured 2026-08-19: 1-2.5 points/scan at 0.2-0.75 m) accumulated
# to the threshold over minutes and walled in a STATIONARY robot, marching
# the nearest "obstacle" from 0.57 m to 0.15 m in 30 s on a cleared map.
#
# The rule that separates surfaces from scatter is RENEWED ATTENTION. A
# sub-threshold cell the current scan neither hit NOR looked through loses
# 20%: pending evidence nobody is watching expires. A sub-threshold cell the
# scan looked THROUGH without hitting keeps the parent's gentle 0.98 - being
# watched and missed is already informative, and hard-fading watched cells
# blinded the grid to thin objects the rosette pattern only grazes every 5th
# or 6th scan (measured 2026-08-19: conveyor legs at 1.8-3.2 m, hit in 17%
# of scans, stuck forever at g < 3). Cells hit by the scan gain 1.0 and do
# not fade. A dense surface confirms in 4 scans (0.33 s at 12 Hz); a thin
# object grazed every 5th scan confirms in ~4 hits (~2 s); unwatched strays
# peak at 1.0 and expire, and even watched strays need 4 hits on the same
# 5 cm cell inside ~2 s, which measured scatter (1-2.5 points/scan over
# hundreds of cells) essentially never produces.
UNCONFIRMED_DECAY = 0.80
# Nothing beyond the sensing horizon enters the grid. Rays clip at RAY_MAX
# 3.0 m, so cells further out add nothing the policy or the safety layer can
# use, while the residual-tilt height error grows with the SQUARE of range
# (CLAUDE.md 12.5): the far half of the 8 m window was being painted by the
# least trustworthy points in the cloud. Visibility marking is NOT gated by
# this; a far return still testifies that the path to it is clear.
INTEGRATE_MAX_M = 3.5
SELF_RADIUS = 0.20    # m, ignore returns from the tank's own body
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


class OccupancyGrid:
    """Robot-centred rolling 2D occupancy grid with hit accumulation and decay.

    The grid is pinned to a world-aligned cell lattice, so recentring is an
    integer array shift and cells never smear between updates.
    """

    def __init__(
        self,
        resolution: float = RESOLUTION,
        window_m: float = WINDOW_M,
        z_min: float = BAND_Z_MIN,
        z_max: float = BAND_Z_MAX,
        occupied_at: float = OCCUPIED_AT,
        decay: float = DECAY,
        self_radius: float = SELF_RADIUS,
    ):
        self.res = float(resolution)
        self.n = int(round(window_m / resolution))
        if self.n % 2 == 1:
            self.n += 1
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.occupied_at = float(occupied_at)
        self.decay = float(decay)
        self.self_radius = float(self_radius)

        # grid[iy, ix]; cell (ix, iy) covers world x in
        # [origin_x + ix*res, origin_x + (ix+1)*res)
        self.grid = np.zeros((self.n, self.n), dtype=np.float32)
        self._ox = 0  # lattice index of column 0
        self._oy = 0  # lattice index of row 0
        self._initialised = False

    # -- geometry -----------------------------------------------------------

    @property
    def origin(self) -> tuple[float, float]:
        return self._ox * self.res, self._oy * self.res

    def _lattice(self, xy: tuple[float, float]) -> tuple[int, int]:
        """Lattice index of the window corner that centres the window on xy."""
        return (
            int(math.floor(xy[0] / self.res)) - self.n // 2,
            int(math.floor(xy[1] / self.res)) - self.n // 2,
        )

    def recenter(self, robot_xy) -> None:
        """Shift the window so it is centred on the robot. Vacated cells clear."""
        nx, ny = self._lattice(robot_xy)
        if not self._initialised:
            self._ox, self._oy, self._initialised = nx, ny, True
            self.grid[:] = 0.0
            return
        dx, dy = nx - self._ox, ny - self._oy
        if dx == 0 and dy == 0:
            return
        if abs(dx) >= self.n or abs(dy) >= self.n:
            self.grid[:] = 0.0
        else:
            self.grid = np.roll(self.grid, shift=(-dy, -dx), axis=(0, 1))
            if dx > 0:
                self.grid[:, -dx:] = 0.0
            elif dx < 0:
                self.grid[:, :-dx] = 0.0
            if dy > 0:
                self.grid[-dy:, :] = 0.0
            elif dy < 0:
                self.grid[:-dy, :] = 0.0
        self._ox, self._oy = nx, ny

    # -- update -------------------------------------------------------------

    def update(self, points: np.ndarray, robot_xy, seen=None,
               fade=None) -> int:
        """Fold one cloud into the grid. Returns the number of points used.

        points: (N, 3) float array of odom-frame XYZ, floor at z = 0.
        seen:   optional (n, n) bool of the cells THIS scan looked through.
                Passing None fades the whole grid, which is the old
                behaviour and is wrong for a sensor with a blind arc - see
                OccupancyGridV2.update, which supplies the mask.
        fade:   optional (n, n) bool of the cells ALLOWED TO FADE, which
                defaults to `seen` and is a SUPERSET of it. The two differ
                only in the sensor's near field, and the distinction is the
                fix for the phantom ring measured in
                drive_v3_2026-08-23_20-26-18: `seen` claims a cell was
                observed and is therefore free, and must stay conservative;
                `fade` only declines to remember a cell FOREVER, which is a
                far weaker claim and needs far weaker evidence. A cell that
                can be painted but is in neither mask is immortal, and
                because the robot drives, an immortal occupied cell follows
                it around the map. See OccupancyGridV2._visibility.
        """
        self.recenter(robot_xy)
        if fade is None:
            fade = seen
        if self.decay < 1.0:
            if fade is None:
                self.grid *= self.decay
            else:
                np.multiply(self.grid, np.where(fade, self.decay, 1.0),
                            out=self.grid, casting="unsafe")

        if points is None or len(points) == 0:
            self._fade_unconfirmed(self.grid, None, seen)
            return 0
        p = np.asarray(points, dtype=np.float32)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"points must be (N, 3), got {p.shape}")

        z = p[:, 2]
        keep = (z >= self.z_min) & (z <= self.z_max)
        dx = p[:, 0] - float(robot_xy[0])
        dy = p[:, 1] - float(robot_xy[1])
        rr = dx * dx + dy * dy
        if self.self_radius > 0.0:
            keep &= rr >= (self.self_radius ** 2)
        keep &= rr <= (INTEGRATE_MAX_M ** 2)     # see INTEGRATE_MAX_M above
        p = p[keep]
        if len(p) == 0:
            self._fade_unconfirmed(self.grid, None, seen)
            return 0

        ix = np.floor(p[:, 0] / self.res).astype(np.int64) - self._ox
        iy = np.floor(p[:, 1] / self.res).astype(np.int64) - self._oy
        inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        ix, iy = ix[inside], iy[inside]
        if len(ix) == 0:
            self._fade_unconfirmed(self.grid, None, seen)
            return 0

        flat = np.bincount(iy * self.n + ix, minlength=self.n * self.n)
        # ONE SCAN IS ONE PIECE OF EVIDENCE PER CELL. bincount counts points,
        # and a close surface drops tens of points into a single 5 cm cell,
        # so one sweep used to clear the old threshold (2.0) on its own -
        # measured live 2026-08-19: 44% of touched cells crossed it in a
        # single scan, which is how one noisy frame near a bag or a passing
        # person repainted the map at once. Solid now means "re-hit in
        # consecutive scans", however dense any one scan is.
        hit = flat.reshape(self.n, self.n) > 0
        self._fade_unconfirmed(self.grid, hit, seen)
        self.grid += hit.astype(np.float32) * HIT_INCREMENT
        np.clip(self.grid, 0.0, HIT_MAX, out=self.grid)
        return int(len(ix))

    def _fade_unconfirmed(self, grid: np.ndarray, hit, seen=None) -> None:
        """Expire sub-threshold evidence that nobody renewed OR watched.

        Cells at or above `occupied_at` are established obstacles and keep
        the seen-only decay rule. Below it: a cell the scan hit is renewed; a
        cell the scan looked through is being watched and keeps the parent's
        0.98; a cell in neither set is unwatched pending evidence and
        expires. See UNCONFIRMED_DECAY at the top of the file.
        """
        unconf = grid < self.occupied_at
        if hit is not None:
            unconf &= ~hit
        if seen is not None:
            unconf &= ~seen
        grid[unconf] *= UNCONFIRMED_DECAY

    def occupied_mask(self) -> np.ndarray:
        return self.grid >= self.occupied_at

    def mark_occupied(self, x: float, y: float) -> None:
        """Force a cell solid. Test and bench-injection helper."""
        ix = int(math.floor(x / self.res)) - self._ox
        iy = int(math.floor(y / self.res)) - self._oy
        if 0 <= ix < self.n and 0 <= iy < self.n:
            self.grid[iy, ix] = HIT_MAX

    # -- extraction ---------------------------------------------------------

    def extract_rays(
        self,
        robot_xy,
        yaw: float,
        ray_count: int = RAY_COUNT,
        max_range: float = RAY_MAX,
    ) -> np.ndarray:
        """16 ray distances by marching the grid. Matches sim ray semantics.

        Index 0 is dead ahead, advancing counter-clockwise. Misses read
        max_range. Marching starts outside the robot footprint so the tank's
        own cells cannot self-trigger.

        Rays are cast FROM THE SENSOR, the same origin that fills the grid
        (aug20night.md 2.3): casting from the chassis centre made sim and
        robot agree with each other while both disagreed with the hardware.
        """
        occ = self.occupied_mask()
        step = self.res * 0.5
        n_steps = int(math.ceil(max_range / step)) + 1
        t = np.arange(1, n_steps + 1, dtype=np.float32) * step      # (S,)
        t = t[t <= max_range]

        angles = yaw + np.arange(ray_count, dtype=np.float32) * (2.0 * math.pi / ray_count)
        cx = np.cos(angles)[:, None]                                # (R, 1)
        sy = np.sin(angles)[:, None]

        ox = float(robot_xy[0]) + SENSOR_FORWARD_OFFSET_M * math.cos(yaw)
        oy = float(robot_xy[1]) + SENSOR_FORWARD_OFFSET_M * math.sin(yaw)
        px = ox + cx * t[None, :]                                   # (R, S)
        py = oy + sy * t[None, :]

        ix = np.floor(px / self.res).astype(np.int64) - self._ox
        iy = np.floor(py / self.res).astype(np.int64) - self._oy
        valid = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        np.clip(ix, 0, self.n - 1, out=ix)
        np.clip(iy, 0, self.n - 1, out=iy)

        hit = occ[iy, ix] & valid
        # ignore samples inside our own footprint
        hit &= (t[None, :] >= RAY_MIN_M)

        any_hit = hit.any(axis=1)
        first = np.argmax(hit, axis=1)
        dist = np.where(any_hit, t[first], np.float32(max_range))
        return np.clip(dist, 0.0, max_range).astype(np.float32)

    def extract_rays_sector_min(
        self,
        robot_xy,
        yaw: float,
        ray_count: int = RAY_COUNT,
        max_range: float = RAY_MAX,
    ) -> np.ndarray:
        """Nearest occupied cell per angular sector. Conservative, off by default.

        Reads shorter than extract_rays() wherever an obstacle sits between
        rays, which is safer but is not the distribution the policy trained on.
        See the module docstring before switching to it.
        """
        occ = self.occupied_mask()
        iy, ix = np.nonzero(occ)
        out = np.full(ray_count, max_range, dtype=np.float32)
        if len(ix) == 0:
            return out

        ox = float(robot_xy[0]) + SENSOR_FORWARD_OFFSET_M * math.cos(yaw)
        oy = float(robot_xy[1]) + SENSOR_FORWARD_OFFSET_M * math.sin(yaw)
        cx = (ix + self._ox + 0.5) * self.res - ox
        cy = (iy + self._oy + 0.5) * self.res - oy
        d = np.hypot(cx, cy)
        near = (d <= max_range) & (d >= RAY_MIN_M)
        if not near.any():
            return out
        d = d[near]
        rel = np.arctan2(cy[near], cx[near]) - yaw

        sector_w = 2.0 * math.pi / ray_count
        idx = np.mod(np.round(rel / sector_w).astype(np.int64), ray_count)
        np.minimum.at(out, idx, d.astype(np.float32))
        return out


def calibrate_floor_offset(points: np.ndarray, percentile: float = 2.0) -> float:
    """Estimate the floor height of a cloud so heights can be made relative.

    Returns the z value to SUBTRACT from the cloud. Uses a low percentile
    rather than the minimum so a single stray return below the floor cannot
    drag the whole band down. Run this once at startup on a stationary scan;
    if the LiDAR mount is rigid the offset does not drift.
    """
    p = np.asarray(points, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
        raise ValueError("points must be a non-empty (N, 3) array")
    return float(np.percentile(p[:, 2], percentile))
