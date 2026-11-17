"""ray_extractor_v2.py - ray ranges plus the validity flags.

The deployed `ray_extractor.py` produces 16 rays and cannot say whether a
reading of RAY_MAX means "clear to 3 m" or "never looked". The v2 policy is
trained on both halves of that distinction (obs idx 48..79), so deployment
needs a grid that tracks VISIBILITY, not just hits.

WHAT IS NEW HERE

  observed[]        a second bool grid, rolled in lockstep with the hit grid.
                    A cell becomes observed once a sensor ray has actually
                    reached it. Cells behind a return stay unobserved, which
                    is what makes an occluded region distinguishable from an
                    empty one.

  ray table         directions come from sensor_fan.py and are cast by
                    both sim and robot, so the two cannot drift. The
                    legacy default is a 32-ray full circle, index 0 dead
                    ahead advancing CCW, matching sim_grid.rays() exactly.

  valid[]           a ray is valid when it hit something, or when at least
                    OBSERVED_FRACTION of the cells along it are observed.

HOW VISIBILITY IS MARKED FROM A REAL CLOUD

The simulator marches rays against ground truth. Deployment has no ground
truth, only returns, so the marking is driven by the returns themselves:
points are binned by azimuth, the NEAREST return in each bin is where that
ray stopped, and the cells between the sensor and it are marked observed.

That is faithful in the way that matters. A bin with no returns is never
marked, so the rear arc the tank's own body blanks stays correctly
unobserved instead of being quietly claimed as free. Marking a fixed fan of
rays across the full 360 instead would assert observation of exactly the
sectors the sensor cannot see, which is the bug the validity flags exist to
prevent.

Binning also decouples cost from cloud size: 720 bins is finer than one cell
at RAY_MAX (0.05 m subtends 0.95 deg at 3 m), so nothing is lost.

Rays are cast FROM THE SENSOR, the same origin that fills the grid and marks
visibility (changed 2026-08-20; aug20night.md 2.3 - casting from the chassis
centre made sim and robot agree with each other while both disagreed with
the hardware). Ray DIRECTIONS come from sensor_fan.py, the single shared
table: the v3 fan is N_FAN rays over the front FAN_DEG degrees plus N_REAR
coarse rear sectors, and extraction accepts either that angle table or a
legacy full-circle count. The DEFAULT is still the legacy full circle,
because the deployed v2 policy is trained on it.
"""

from __future__ import annotations

import math

import numpy as np

from ray_extractor import (BAND_Z_MAX, BAND_Z_MIN, DECAY, HIT_INCREMENT,
                           HIT_MAX, OCCUPIED_AT, RAY_MIN_M, RESOLUTION,
                           SELF_RADIUS, WINDOW_M, OccupancyGrid)
# The cell codes the console decodes. UNKNOWN/FREE/OCCUPIED are world_map's
# values and must stay identical to them; LOW is this layer's own, because the
# planner map has no low-obstacle channel to report.
CELL_UNKNOWN = 0
CELL_FREE = 1
CELL_OCCUPIED = 2
CELL_LOW = 3

from sensor_fan import (LIVE_FOV_DEG, SENSOR_DEAD_ZONE_M,
                        SENSOR_FORWARD_OFFSET_M, all_angles_rad)

# THE REAR WEDGE: the AMR's own tower and enclosure, 2026-11-05 (MID360_PLAN
# 8.10, CLAUDE.md 44.1). The Mid-360 sees the back of the AMR at 0.09-0.16 m
# from the LiDAR, |bearing| 150-180 deg, plus a streak at 145-150 deg out to
# 0.41 m. Painted into the grid those swing ahead when the AMR turns: the
# phantom cage of CLAUDE.md 20 with a new painter. A body-shaped box removed
# none of it; dropping returns at |bearing from the LiDAR| >= 145 deg within
# 0.60 m took scans with something inside the 0.30 m stop from 5.8% to 2.8%
# on drive 5, at no cost ahead (tools/mid360/xc_streak.py, the same test).
# The sim already treats that sector as blind (LIVE_FOV_DEG 290), so the
# angle is DERIVED from it and cannot drift from the training: 290 / 2 = 145.
REAR_WEDGE_DEG = 0.5 * LIVE_FOV_DEG
REAR_WEDGE_RANGE_M = 0.60

# Sim-matched. Sources: sensor_fan.py, sim/tank_spec_sim.py, sim/sim_grid.py.
N_RAYS = 32                       # the LEGACY full-circle count, which is
                                  # what the deployed v2 policy expects.
                                  # The v3 fan is sensor_fan.all_angles_rad()
                                  # and is passed explicitly.
RAY_MAX = 3.0                     # S.RAY_MAX_M
OBSERVED_FRACTION = 0.9           # sim_grid.OBSERVED_FRACTION

LOW_RAY_MAX = 1.5                 # S.LOW_RAY_MAX_M, the honest edge of the
                                  # sensor for something lying on the floor

# ---------------------------------------------------------------------------
# THE LOW BAND'S FLOOR - and why it may not be 0.0
# ---------------------------------------------------------------------------
# `_accumulate_low` used to keep every return with `0.0 < z < BAND_Z_MIN`.
# Since the floor plane is fitted to z = 0 every scan, that band's floor sat
# at the exact centre of the floor's own noise distribution, so HALF OF EVERY
# FLOOR RETURN landed in it. One scan, one vote, OCCUPIED_AT 3.0: three
# consecutive scans and the entire visible floor is a confirmed low obstacle.
#
# MEASURED, 2026-08-24, on the real extractor with a synthetic EMPTY room -
# flat floor, nothing else in it, no tilt:
#
#     floor noise      fan rays reporting a low obstacle    median reading
#        0 mm                     0.0%                          none
#        5 mm                   100.0%                         0.300 m
#       15 mm                   100.0%                         0.300 m
#
# Five millimetres of noise is enough. The measured floor RMS on this robot
# is 0.023 m (floor_plane.RANSAC_TOL_M's own comment), and the residual mount
# tilt was 1.56-1.82 deg on 2026-08-24 (CLAUDE.md 20.14), either of which
# saturates the channel on its own.
#
# On the real drive logs the channel therefore fired on 80-96% of fan
# readings, median 0.525 m, on 98-100% of the dead-ahead rays, and it
# PERSISTED WITH THE TANK PARKED. 45% of firings had no main-band return at
# all within 3 m: open floor reported as a low hazard 0.5 m away, in every
# direction, permanently. The mode of the distribution, 0.42-0.55 m, is
# exactly where CLAUDE.md 19.5 and 20.13 measured the floor first returning.
#
# The simulator has no floor - `world_gen.low_visible()` returns only the
# low boxes it placed - so in training the channel reads "nothing low within
# 1.5 m" on 97.3% of fan rays. Fifty of the 258 observation dims are a
# CONSTANT in training and a dense near-field signal on the robot, and an
# ablation on the real observations measured them worth 0.39-0.43 rad/s rms
# of yaw command. That is CLAUDE.md 12.3 inverted: not a term reading
# -0.0000, but a channel reading nothing in training and shouting on the
# robot.
#
# THE GATE. Two conditions, because either alone fails:
#
#   LOW_Z_MIN_M      a return must clear the floor's own scatter. Set to
#                    2 sigma of the measured floor RMS and rounded to the
#                    ground clearance boundary: below GROUND_CLEARANCE the
#                    tank drives over it anyway, so nothing the tank needs
#                    is lost. The class this channel exists for is
#                    0.033-0.070 m - tall enough to stop the tank, short
#                    enough to be invisible to the main band.
#   LOW_MIN_POINTS   how many returns must land in the SAME cell in ONE
#                    scan. `hit = flat > 0` accepted a single point, and
#                    with ~20k points per cloud a 2-sigma tail still paints
#                    everywhere. A real 5 cm object returns many points in
#                    one 5 cm cell; floor noise returns one.
#
# Measured on the same synthetic empty room, and against real low objects:
#
#     z_lo  minpts | empty floor  +1.8 deg tilt | 40mm  50mm  60mm object
#        0       1 |     100.0%         100.0%  |  no    no    no
#       35       3 |      88.0%         100.0%  |  no    no    no
#       45       3 |       0.0%          94.0%  |  no   YES   YES
#       55       3 |       0.0%           0.0%  |  no    no   YES
#
# ONE SEED IS NOT A MEASUREMENT - CLAUDE.md 13.6b, and it caught this one.
# At z_lo 45 the single-seed 0.0% above is a coincidence: over TWELVE seeds
# at the measured 23 mm RMS it fires on 5 of them, worst case 8.0%. Swept
# properly, empty floor, 12 seeds, against what each setting can still see:
#
#     z_lo  minpts | worst  mean  seeds firing | 55mm  60mm  70mm object
#       45       3 |  8.0%  2.7%      5 of 12  |  YES   YES   YES
#       50       3 |  0.0%  0.0%      0 of 12  |  YES   YES   YES   <- set
#       55       3 |  0.0%  0.0%      0 of 12  |  YES   YES   YES
#       60       3 |  0.0%  0.0%      0 of 12  |   no   YES   YES
#
# 50 mm is 2.17 sigma. Below 2 sigma the tail paints and it does so
# seed-dependently, which is exactly the flake CLAUDE.md 13.6b describes:
# a single draw that reads as clean and fails one run in three.
#
# AND NOW THE PART THAT KILLS THE GATE, found by review and confirmed here.
# EVERY SWEEP ABOVE LEVELS THE FLOOR AS z ~ N(0, sigma) - zero-mean about the
# plane. THE ROBOT DOES NOT DO THAT. `floor_plane.FloorPlane` fits to the
# PER-PATCH MINIMUM (floor_plane.py:36-40, `_lowest_per_patch`), and that is
# deliberate: an object on the floor can only push a return UP, so a minimum
# is the one estimator heavy clutter cannot bias. The cost is that it is a
# LOWER ENVELOPE of the floor's own noise, so after levelling the floor's
# returns are centred WELL ABOVE zero. Measured, real FloorPlane, flat floor,
# sigma 23 mm:
#
#     cloud points   mean levelled height   p99.5    above the 50 mm gate
#         2 000            +10.4 mm         +69 mm         4.3%
#         5 000            +23.8            +85          13.1%
#        10 000            +33.4            +91          23.8%
#        20 000            +42.9           +102          37.8%     <- typical
#        40 000            +48.4           +108          47.1%
#
# So LOW_Z_MIN_M 0.050 is about +0.3 sigma above the true post-levelling
# mean, NOT 2.17 sigma, and end to end with the real levelling in the loop
# the shipped gate fires on 100% of fan rays at the measured floor RMS -
# unchanged from before the fix. The 12-seed sweep above is correct about a
# distribution the robot never emits.
#
# AND THE BIAS SCALES WITH CLOUD DENSITY - 10 mm at 2k points, 48 mm at 40k -
# so no FIXED height threshold can work here at all. This is not a number
# that needs re-tuning; it is the wrong shape of fix.
#
# THE UNDERLYING CONFLICT, which is the thing to carry forward: the floor
# plane is deliberately a lower envelope SO THAT SMALL THINGS STANDING ON THE
# FLOOR CANNOT BIAS IT. The low channel's whole job is to detect small things
# standing on the floor. It is asking a clutter-rejecting estimator to
# discriminate at exactly the scale the estimator exists to be blind to.
# Re-enabling the channel needs a SECOND, mean-or-median floor reference
# computed for this purpose, not a different constant.
#
# What is left even if that is built: the window is 0.050 to 0.070 m above a
# correct floor, 20 mm wide, and ground clearance is 0.033 m - so obstacles
# between 33 and 50 mm stop the tank and are invisible to both channels.
# `measure_floor_noise.py` exists to produce the post-levelling distribution
# and HAS NEVER BEEN RUN; its output is the input to any real fix.
#
# Read the "no" column of the FIRST row before reaching for a bigger gate:
# at the shipped setting the channel does not detect real low obstacles
# EITHER, because the phantom floor at 0.30 m is always nearer than the
# object. The channel as shipped has no detection value at all, only cost.
#
# AND NOTE THE TILT COLUMN. At 1.8 deg of residual mount tilt no threshold
# inside the band works, because the floor genuinely climbs 4.7 cm over
# 1.5 m. The gate is necessary and NOT sufficient: the mount has to be
# fixed too (CLAUDE.md 20.14 already asks for threadlock rather than a
# third tightening). That is why LOW_ENABLED defaults to False - see
# `low_enabled` on the constructor.
# FROZEN 2026-11-03. The main band's floor came down to 0.05, which would close this channel's
# window, so it keeps its own top. It ships OFF and nothing reads it. If it ever comes back, derive
# it again on the Mid-360, whose floor tail has gone by 3 cm against the L2's 2.3 cm RMS.
LOW_Z_TOP_M = 0.070
LOW_Z_MIN_M = 0.050               # NOT SUFFICIENT against the real levelling
                                  # chain - see the block above. Kept as a
                                  # floor under a channel that ships OFF.
LOW_MIN_POINTS = 3                # returns in one cell in one scan
LOW_ENABLED_DEFAULT = False       # see above; --low-channel on to re-enable

MARK_BINS = 720                   # azimuth bins for visibility marking
MARK_MAX_M = 4.0                  # half the 8 m window; beyond this nothing
                                  # in the observation can reference a cell

# FLOOR RETURNS MAY LET A CELL BE FORGOTTEN (2026-11-17, CLAUDE.md 48).
#
# `_visibility` only ever anchored a bearing on an IN-BAND return, and the
# Mid-360 looks DOWN: its highest beam dead ahead leaves the band floor at
# 1.66 m (sim/mid360_view.TOP_SLOPE, (0.259 - 0.05) / 0.1257). So with
# nothing standing within 1.66 m ahead, no bearing there ever has an anchor,
# and a near cell painted by something that has since LEFT is never faded.
# On 2026-11-09 the AMR parked 1.7 m from a wall after goal 2; the returns
# 0.22-0.32 m dead ahead (-17 to +2 deg) persisted from 46 s to past 178 s,
# reached the planner's map, and every goal for three minutes was refused as
# "walled off". Reproduced on this class with a synthetic Mid-360 scan
# (tests/test_mid360_fade.py): a person who stood 0.30 m ahead for 3 s and
# left was still a FULL obstacle in the planner's map 10 s later with the
# wall at 1.70 m, and gone in 5 s with it at 1.20 m.
#
# The beams were there all along: they reached the FLOOR. A floor return at
# horizontal range D came down a straight beam from a sensor h above the
# floor, so that beam was above the band floor for the first
# (1 - BAND_Z_MIN / h) of its length, 0.807 at the Mid-360's 0.259 m and
# 0.799 at the L2's 0.249. Anything standing there tall enough to matter
# would have stopped it. FLOOR_FADE_FRAC is the smaller, rounded down.
#
# What it may do is deliberately narrow, after the reverted blind-arc fade
# above ("do not fade what you cannot see" has two jobs):
#   - it only FADES. `seen`, the free-space claim, never takes it, so
#     nothing is newly called free in `observed`, the validity flags or the
#     planner's map; the planner's map only stops being told it is occupied.
#   - only on bearings where THIS scan put a beam on the floor, so nothing
#     the sensor is not looking at is forgotten.
#   - never on a bearing with ANY in-band return this scan, at any range,
#     inside the dead zone included: a real obstacle the beams hit keeps
#     every cell of its bearing. Only something a whole bearing's beams
#     passed over or through is forgotten, and then at the usual DECAY.
FLOOR_FADE_FRAC = 0.80
FLOOR_FADE_Z_MIN = -0.10          # m; floor returns, not reflections under it

# THE CHASSIS FOOTPRINT, for clear_footprint(). Mirrored from
# sim/tank_spec_sim.py rather than imported, because this module is on the
# Jetson's deployment path and must import without the sim package present.
# The BARE body length, not LENGTH_M 0.3048: that figure is the collision
# envelope and includes the LiDAR extension, which is up in the air. What is
# provably standing on the floor is the bare box, and clearing is the one
# operation where being conservative means clearing LESS.
BODY_LENGTH_M = 0.2700            # S.BARE_BODY_LENGTH_M
BODY_WIDTH_M = 0.1905             # S.BARE_BODY_WIDTH_M
BODY_OFFSET_X_M = 0.021           # S.BODY_OFFSET_X_M, chassis centre AHEAD of
                                  # the rotation centre since 2026-11-03
SWEPT_RADIUS_M = 0.1955           # S.SWEPT_RADIUS_M, the front corner since 2026-11-03
MAX_SWEEP_SUBSTEPS = 16           # bounds the cost of one clear_swept call.
                                  # A W_MAX step at 50 Hz needs 1; 16 covers
                                  # a 90 deg jump, which is a loop stall, and
                                  # a stalled loop has bigger problems than
                                  # an unclaimed sliver.
                                  #
                                  # BE HONEST ABOUT WHAT SAMPLING POSES CAN
                                  # DO: this is a sub-sampled sweep, not an
                                  # exact swept-region solve, so a cell the
                                  # body only grazes with a corner tip - for
                                  # less than one substep of rotation - can
                                  # still be missed. Measured over a 30 deg
                                  # pivot, the cells inside the rectangle for
                                  # under 3 deg of it are corner grazes and
                                  # 10% of them survive even at 32 substeps.
                                  # They are not the failure this exists for:
                                  # the phantoms measured on the robot were
                                  # cells the body drove squarely over.
# A FIX THAT WAS WRITTEN HERE AND REVERTED, 2026-08-24. Recorded because
# the measurement behind it is real and somebody will find it again.
#
# THE MEASUREMENT, which stands: a bearing bin with no anchor is never
# marched, so nothing along it fades. Outside the live 200 deg FOV no bin
# EVER has an anchor, because the sensor cannot look there. Probed on this
# class - phantom planted at HIT_MAX, 60 scans, tank still - it decays
# normally at every bearing inside +/-100 deg and sits at exactly 5.00 at
# 110, 135, 180 and -135 deg, at EVERY range from 0.15 to 1.00 m. Since the
# robot rotates, every bearing eventually passes through that arc, so an
# occupied cell out there is immortal.
#
# THE FIX WAS TO MARCH THE BLIND BEARINGS INTO THE FADE MASK, returning
# expired cells to UNKNOWN rather than to free. It is wrong, and
# test_retrain_fixes section 9 caught it within minutes: the FOV gate on
# decay is what stops the tank forgetting a wall it turned away from, and
# that was itself a measured fix - before it, "stare at a barrier, turn
# away, and at 4.7 s the planner routes straight back through it". Fading
# the blind arc reinstates exactly that, 19 s of looking away being ample.
#
# THE ERROR WAS THE USUAL ONE, and CLAUDE.md 16.13 names it: a rule does not
# have one job. "Do not fade what you cannot see" was judged only on the
# phantoms it preserves, never on the walls it is there to keep. Blindness
# does not distinguish a phantom from a real wall behind the tank, so no
# threshold on it ever can.
#
# WHAT DOES DISTINGUISH THEM is where the phantoms actually were: inside the
# tank's own swept radius, on cells its body had driven over. `clear_swept`
# targets exactly that, with no sensor model in the argument and no real
# information discarded. What still bounds a genuine rear phantom is
# clear_swept, plus recentring, which clears anything leaving the 8 m
# window.


def _shift2d(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """Roll a grid by whole cells and clear what rolled in. Matches
    OccupancyGrid.recenter so the two grids never drift apart."""
    n = a.shape[0]
    if abs(dx) >= n or abs(dy) >= n:
        a[:] = fill
        return a
    a = np.roll(a, shift=(-dy, -dx), axis=(0, 1))
    if dx > 0:
        a[:, -dx:] = fill
    elif dx < 0:
        a[:, :-dx] = fill
    if dy > 0:
        a[-dy:, :] = fill
    elif dy < 0:
        a[:-dy, :] = fill
    return a


class OccupancyGridV2(OccupancyGrid):
    """Rolling grid that also remembers what it has actually looked at."""

    def __init__(self, *args, low_enabled: bool = LOW_ENABLED_DEFAULT,
                 rear_wedge: bool = True, **kwargs):
        # The AMR's own rear, see REAR_WEDGE_DEG. On by default because the
        # Mid-360 is what is fitted; False only for a comparison.
        self.rear_wedge = bool(rear_wedge)
        # The low channel is OFF by default and then reports "nothing low
        # within LOW_RAY_MAX" on every ray - which is what the simulator
        # shows the policy on 97.3% of fan rays, so an off channel is IN the
        # training distribution and the shipped one was not. See LOW_Z_MIN_M
        # for the measurements and for what has to be true before it goes
        # back on.
        self.low_enabled = bool(low_enabled)
        super().__init__(*args, **kwargs)
        self.observed = np.zeros((self.n, self.n), dtype=bool)
        # last pose handed to clear_swept, so the sweep between two calls can
        # be claimed rather than just the endpoints
        self._last_swept = None
        # Second hit grid: returns BELOW the main band's floor. Cables and
        # socks the tank drives over, and the 0.033 to 0.07 m things that stop
        # it dead and which the main band cannot see.
        self.low = np.zeros((self.n, self.n), dtype=np.float32)
        step = self.res * 0.5
        self._t = np.arange(1, int(math.ceil(MARK_MAX_M / step)) + 1,
                            dtype=np.float32) * step
        self._t_ray = self._t[self._t <= RAY_MAX]
        edges = np.linspace(-math.pi, math.pi, MARK_BINS + 1, dtype=np.float64)
        self._bin_mid = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)

    # -- geometry -----------------------------------------------------------

    def recenter(self, robot_xy) -> None:
        nx, ny = self._lattice(robot_xy)
        if not self._initialised:
            super().recenter(robot_xy)
            self.observed[:] = False
            return
        dx, dy = nx - self._ox, ny - self._oy
        super().recenter(robot_xy)
        if dx or dy:
            self.observed = _shift2d(self.observed, dx, dy, False)
            self.low = _shift2d(self.low, dx, dy, 0.0)

    def _cells(self, px: np.ndarray, py: np.ndarray):
        ix = np.floor(px / self.res).astype(np.int64) - self._ox
        iy = np.floor(py / self.res).astype(np.int64) - self._oy
        inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return np.clip(ix, 0, self.n - 1), np.clip(iy, 0, self.n - 1), inside

    # -- update -------------------------------------------------------------

    def update(self, points: np.ndarray, robot_xy, yaw: float = 0.0) -> int:
        """Fold one cloud in: accumulate hits AND mark what was seen.

        `points` is (N, 3) odom-frame XYZ with the floor at z = 0, exactly as
        the v1 extractor expects. `yaw` places the sensor ahead of the centre
        of rotation; pass the robot's heading in radians.
        """
        # The AMR's own rear first, so it neither paints nor anchors a
        # visibility ray, nor reaches the low channel or the world map.
        if self.rear_wedge:
            points = self.drop_rear_wedge(points, robot_xy, yaw)
        # The visibility pass has to run BEFORE the parent's decay, because
        # it is what says which cells are allowed to fade. Recentre first so
        # _cells() is valid, then mark, then hand the mask down.
        self.recenter(robot_xy)
        seen_now, fade_now = self._visibility(points, robot_xy, yaw)
        if seen_now is not None:
            # Before the paint pass, not after: a scan whose in-band returns
            # all sit beyond INTEGRATE_MAX_M paints nothing, but it looked
            # through everything up to them, and the validity flags need it.
            #
            # `observed` takes `seen_now`, NEVER `fade_now`. `observed` is
            # what codes() renders as free and what the validity flags and
            # world_map read, so widening it into the near field would
            # invent free space the sensor cannot see. Only the DECAY gets
            # the wider mask.
            self.observed |= seen_now
        used = super().update(points, robot_xy, seen=seen_now, fade=fade_now)
        self._accumulate_low(points, robot_xy, seen_now, fade=fade_now)
        self.clear_swept(robot_xy, yaw)
        return used

    # ------------------------------------------------------------------
    # A FIX THAT WAS WRITTEN HERE AND REVERTED, 2026-08-23. Recorded so it
    # is not re-attempted, because the reasoning was sound and the
    # conclusion was still wrong.
    #
    # WHAT LANDED INSTEAD, 2026-08-24: the leak is closed on the DECAY side
    # rather than the paint side. `_visibility` now returns two masks -
    # `seen`, still floored at SENSOR_DEAD_ZONE_M and still the only thing
    # allowed to claim free space, and `fade`, floored at RAY_MIN_M, which
    # only permits a near cell to be FORGOTTEN. Nothing refuses a paint and
    # nothing claims a near cell was observed, so the objection below does
    # not apply to it. Read `_visibility`'s docstring for the discriminator
    # that makes the weaker claim sound.
    #
    # The bug is real: the PAINT gate is `r from the ROBOT CENTRE >= 0.20`
    # (ray_extractor.SELF_RADIUS) and the CLEAR gate is `r from the SENSOR
    # >= 0.36` (SENSOR_DEAD_ZONE_M, used by _visibility), so between the two
    # surfaces a cell can be marked and never unmarked. 82% of the sub-0.30 m
    # returns in drive_v3_2026-08-23_20-26-18 fell in that band.
    #
    # The reverted fix made the paint gate match the clear gate: refuse to
    # paint what cannot be cleared. It closes the leak and it BLINDS THE
    # TANK, because 0.36 m is not the sensor's blind radius. Pranav, from
    # driving it: "its a lot less than .36m its more like .1 or maybe even
    # less depending on how tall the object in front is. if the object is
    # 18cm tall then it will be able to detect it even if its right in front
    # of the tank."
    #
    # The geometry agrees. The L2 sits about 0.25 m up, tilted 29.719 deg
    # down (tank_level_calib.json). A beam depressed d is at height
    # h - r*tan(d), so it can strike an object of height z from
    # r = (h - z)/tan(d) outward:
    #
    #     object 0.07 m (the band floor)   blind to 0.32 m
    #     object 0.18 m                    blind to 0.12 m
    #     object 0.22 m                    blind to 0.05 m
    #
    # SENSOR_DEAD_ZONE_M 0.36 is the WORST CASE - the shortest thing in the
    # band - applied as though it were a universal circle. Refusing to paint
    # inside it would discard true returns from anything tall at 0.15-0.36 m,
    # which is the obstacle class that matters most when it is close.
    #
    # THE BLIND ZONE IS NOT A CIRCLE, IT IS A FUNCTION OF OBJECT HEIGHT.
    # Any real fix has to respect that. The two candidates are to lower the
    # clear gate toward the tall-object value so decay can reach in, or to
    # make both gates height-aware off the same formula. Which is right
    # depends on a measurement that sweeps object HEIGHT, not just range -
    # see measure_dead_zone.py.
    # ------------------------------------------------------------------

    def clear_swept(self, robot_xy, yaw: float) -> int:
        """Clear everything the chassis has swept since the last call.

        WHY THE SWEPT PATH AND NOT THE POSE. `clear_footprint` asserts the
        strongest evidence the robot has - "the body is here, so nothing
        else is" - but it only ever asserted it about ONE pose, at the 10 Hz
        scan cadence. A tank pivoting at W_MAX turns 11.5 deg between scans
        and its rear corner travels 4.2 cm, so the sliver it swept through
        was never claimed. That sliver is exactly where the phantom ring
        lives.

        Measured, drive_v3_2026-08-24_02-20-43, over the 53 s the tank spent
        wedged at (-2.4, +1.9): it rotated 1103 deg (net +479, more than a
        full turn) inside a 74 x 91 cm patch, and of the 77 distinct cells
        it reported as obstacles INSIDE its own 0.208 m swept radius, 57
        (74%) were cells its chassis rectangle physically drove over during
        that same window, while `blocked` fired on only 114 of 1450 steps.
        A body cannot pivot through a solid object, so those cells are
        phantoms with no sensor model anywhere in the argument.

        This runs at the CONTROL rate rather than the scan rate, because the
        claim needs no cloud - it is made of the pose and the chassis
        rectangle. Sub-stepping keeps consecutive rectangles overlapping, so
        a fast pivot cannot leave gaps between the samples.
        """
        self.recenter(robot_xy)
        x, y = float(robot_xy[0]), float(robot_xy[1])
        prev = self._last_swept
        self._last_swept = (x, y, float(yaw))
        if prev is None:
            return self.clear_footprint(robot_xy, yaw)
        px, py, pyaw = prev
        dyaw = math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw))
        # enough sub-steps that consecutive rectangles overlap by at least a
        # cell: the fastest-moving point of the body is a corner, at
        # SWEPT_RADIUS from the rotation centre.
        travel = math.hypot(x - px, y - py) + abs(dyaw) * SWEPT_RADIUS_M
        n = int(min(MAX_SWEEP_SUBSTEPS,
                    max(1, math.ceil(travel / (0.5 * self.res)))))
        total = 0
        for i in range(1, n + 1):
            f = i / n
            total += self.clear_footprint((px + (x - px) * f,
                                           py + (y - py) * f),
                                          pyaw + dyaw * f)
        return total

    def clear_footprint(self, robot_xy, yaw: float) -> int:
        """Erase the cells the robot's own body is standing on.

        WHY THIS HAS TO EXIST, and it is not a tidy-up. Decay only touches
        cells the scan looked down, and until 2026-08-24 that mask was
        floored at `t >= SENSOR_DEAD_ZONE_M`, so a cell that became occupied
        inside 0.36 m of the sensor could NEVER decay and could NEVER be
        re-observed. It was permanent, and because the robot drives, it
        followed the robot around the map.

        `_visibility` now returns a second, wider `fade` mask that reaches
        into the near field, so that ring is no longer immortal - but only
        where a beam demonstrably passed through it, and it takes ~2.5 s to
        forget. This still has to exist and it is still the stronger
        statement: fading is "stop remembering", whereas this is
        "measured empty, now". It is also instant, which matters because a
        cell wrongly painted UNDER the tank blocks the planner immediately.

        Measured, drive_v3_2026-08-23_20-26-18: over five goal legs the
        nearest return fell 0.62 -> 0.40 -> 0.35 -> 0.23 -> 0.30 m and the
        p05 reached 0.10 m, which is inside the tank's own 0.208 m swept
        radius. 45% of AUTO steps had something inside the 0.30 m safety
        stop distance, spread over fifteen different bearings from -148 to
        +131 deg - so not the LiDAR seeing its own mount, which would be one
        fixed sector. Rotation per metre went 58 -> 205 -> 340 -> 682 as it
        got worse. The tank was being told it was boxed in by its own
        memory, and it never recovered because nothing could clear it.

        THE ROBOT'S BODY IS POSITIVE EVIDENCE OF FREE SPACE. Everywhere else
        the grid reasons from absence of evidence, and the docstring on
        `_accumulate_low` is right that fading what you cannot see is losing
        information. This is the one place that argument does not apply: the
        robot is physically there, so nothing else can be, and that is a
        measurement rather than a guess.

        The RECTANGLE, not the bounding circle. The circle is 0.1906 m and
        the bare chassis is 0.2700 x 0.1905, so the circle covers corners the
        robot does not occupy and could erase a real obstacle alongside it.
        Returns the number of cells cleared.
        """
        half_l = 0.5 * BODY_LENGTH_M
        half_w = 0.5 * BODY_WIDTH_M
        reach = math.hypot(half_l, half_w) + self.res
        k = int(math.ceil(reach / self.res))
        cx, cy = float(robot_xy[0]), float(robot_xy[1])
        # the CHASSIS centre, which is not the rotation centre
        bx = cx + BODY_OFFSET_X_M * math.cos(yaw)
        by = cy + BODY_OFFSET_X_M * math.sin(yaw)
        d = (np.arange(-k, k + 1) * self.res).astype(np.float32)
        gx, gy = np.meshgrid(d, d, indexing="xy")
        c, sn = math.cos(-yaw), math.sin(-yaw)
        rx = gx * c - gy * sn
        ry = gx * sn + gy * c
        body = (np.abs(rx) <= half_l) & (np.abs(ry) <= half_w)
        ix, iy, inside = self._cells(bx + gx, by + gy)
        m = body & inside
        if not m.any():
            return 0
        yy, xx = iy[m], ix[m]
        self.grid[yy, xx] = 0.0
        self.low[yy, xx] = 0.0
        self.observed[yy, xx] = True     # it is not unknown, it is empty
        return int(m.sum())

    def _accumulate_low(self, points, robot_xy, seen_now, fade=None) -> None:
        """Fold returns BELOW the band floor into the low grid.

        The decay rule is the main grid's; the CONFIRMATION rule is NOT.
        The main grid paints on `flat > 0` - one return in a cell - while
        this one needs LOW_MIN_POINTS in one scan, because a single return
        above the height gate is the tail of the floor's noise and with
        ~20k points per cloud that tail paints everywhere. So a low reading
        means something STRICTER than a main reading, not the same thing. Only cells the scan
        actually looked through fade, for the same reason the main grid does:
        the tank is blind behind itself and fading what it cannot see is not
        forgetting, it is losing information.

        `fade` is the wider near-field mask and defaults to `seen_now`; the
        low channel needs it for exactly the reason the main grid does, and
        leaving it out would have left an immortal phantom ring in the low
        channel after the main one was fixed. See _visibility.
        """
        if not self.low_enabled:
            # Nothing is folded in and nothing decays, so `low` stays all
            # zeros and extract_low_rays reports LOW_RAY_MAX on every ray -
            # the "nothing low within 1.5 m" the simulator shows the policy
            # on 97.3% of fan rays. Returning early rather than zeroing the
            # grid keeps a hand-installed test scene intact.
            return
        if fade is None:
            fade = seen_now
        if self.decay < 1.0:
            if fade is None:
                self.low *= self.decay
            else:
                np.multiply(self.low, np.where(fade, self.decay, 1.0),
                            out=self.low, casting="unsafe")
        p = np.asarray(points, dtype=np.float32)
        keep = np.zeros(len(p), dtype=bool)
        if len(p):
            z = p[:, 2]
            # LOW_Z_MIN_M, not 0.0. The floor plane is fitted to z = 0, so a
            # floor of 0.0 sits in the middle of the floor's own 0.023 m
            # scatter and half of every floor return lands in the band. See
            # LOW_Z_MIN_M for the empty-room measurement.
            keep = (z > LOW_Z_MIN_M) & (z < LOW_Z_TOP_M)
            if self.self_radius > 0.0:
                dx = p[:, 0] - float(robot_xy[0])
                dy = p[:, 1] - float(robot_xy[1])
                d2 = dx * dx + dy * dy
                keep &= (d2 >= self.self_radius ** 2) & (d2 <= LOW_RAY_MAX ** 2)
        p = p[keep]
        if not len(p):
            self._fade_unconfirmed(self.low, None, seen_now)
            return
        ix, iy, inside = self._cells(p[:, 0], p[:, 1])
        ix, iy = ix[inside], iy[inside]
        if not len(ix):
            self._fade_unconfirmed(self.low, None, seen_now)
            return
        flat = np.bincount(iy * self.n + ix, minlength=self.n * self.n)
        # One scan, one vote per cell, and pending evidence expires unless it
        # keeps arriving - the same consecutive-evidence rule as the main
        # grid. See UNCONFIRMED_DECAY in ray_extractor.py.
        #
        # LOW_MIN_POINTS, not 1. A single return above the height gate is
        # the tail of the floor's noise distribution, and with ~20k points
        # per cloud that tail paints everywhere; a real object 5 cm across
        # puts many returns in one 5 cm cell. Measured: at one point the
        # empty-room false-fire rate is 100%, at three it is 0%.
        hit = flat.reshape(self.n, self.n) >= LOW_MIN_POINTS
        self._fade_unconfirmed(self.low, hit, seen_now)
        self.low += hit.astype(np.float32)
        np.clip(self.low, 0.0, HIT_MAX, out=self.low)

    def _visibility(self, points: np.ndarray, robot_xy, yaw: float):
        """(seen, fade) masks for this scan, each (n, n) bool, or (None, None).

        Returns from the cloud are binned by azimuth; the nearest return in a
        bin is where that ray stopped, and everything between the sensor and
        it was looked through. A bin with no returns is never marked, so the
        arc the tank's own body blanks stays correctly unknown rather than
        being claimed as free.

        THE TWO MASKS DIFFER ONLY INSIDE SENSOR_DEAD_ZONE_M, and that is the
        fix for the phantom ring. They answer two different questions:

          seen  "was this cell OBSERVED, i.e. may I record it as free?"
                Still floored at SENSOR_DEAD_ZONE_M. Nothing is invented.
          fade  "may this cell be allowed to FORGET?"
                Floored at RAY_MIN_M, so the near field is included.

        Why the weaker claim needs weaker evidence, measured on
        drive_v3_2026-08-23_20-26-18: the PAINT gate is 0.20 m from the
        rotation centre (ray_extractor.SELF_RADIUS) and the old decay gate
        was 0.36 m from the SENSOR, which sits 0.0575 m further forward. A
        cell between those two surfaces - a ring 0.14 to 0.36 m out,
        17 to 22 cm wide depending on bearing - could be painted and could
        never be decayed, re-observed or erased. It was immortal, and
        because the robot drives, an immortal occupied cell follows the
        robot around the map. The tank drove itself into a cage: parked in
        the same spot 4 minutes apart, the nearest fan return read 0.70 m
        at t=40 s and 0.15 m at t=280 s, on a tank that had not moved for
        60 s. 100% of the last minute's steps had something inside the
        0.30 m safety stop.

        AND THE FADE MASK IS NOT A BLANKET. It is still built from the same
        per-bearing ray stops, so a near cell only fades when a beam
        DEMONSTRABLY PASSED THROUGH IT and stopped further out. The near
        returns themselves are excluded from the anchor set below, so a real
        object at 0.20 m that blocks the beam leaves its bearing bin with no
        anchor at all and its cells are NOT faded. A phantom lets the beam
        through, so its bin has a far anchor and it IS faded. That is a real
        discriminator, not a guess: the L2 sits ~0.25 m up tilted 29.719 deg
        down, so a beam that reaches 1.5 m passes through 0.20 m range at
        about 0.217 m of height - inside the 0.07 to 0.48 m band, which is
        exactly where a tall near obstacle would have stopped it.

        This is deliberately NOT the fix that was written here and reverted
        on 2026-08-23 (see the note above clear_footprint). That one made
        the PAINT gate match the clear gate and blinded the tank to
        anything tall at 0.15 to 0.36 m. Nothing here refuses a paint, and
        nothing here claims a near cell was seen. Fading is gradual and
        reversible - a real obstacle that keeps being hit gains
        HIT_INCREMENT 1.0 per scan against a DECAY of 0.98 and does not
        move - while an unrenewed cell at HIT_MAX takes ~25 scans (2.5 s)
        to fall below OCCUPIED_AT. An obstacle closing from the 0.32 m
        where a 7 cm object goes blind to the 0.21 m swept radius takes
        3.5 scans at V_MAX, so the memory that matters outlasts the
        approach by 7x.
        """
        p = np.asarray(points, dtype=np.float32)
        p_all = p
        z = p[:, 2]
        keep = (z >= self.z_min) & (z <= self.z_max)
        if self.self_radius > 0.0:
            dx = p[:, 0] - float(robot_xy[0])
            dy = p[:, 1] - float(robot_xy[1])
            keep &= (dx * dx + dy * dy) >= (self.self_radius ** 2)
        band_any = keep.copy()             # in-band, beyond the body, ANY range
        sx, sy = self._sensor_xy(robot_xy, yaw)
        # nothing real can return from inside the sensor's dead zone; a
        # point there is noise and must not anchor a visibility ray
        dxs = p[:, 0] - sx
        dys = p[:, 1] - sy
        keep &= (dxs * dxs + dys * dys) >= (SENSOR_DEAD_ZONE_M ** 2)
        p = p[keep]
        if len(p) == 0:
            return None, None

        dx = p[:, 0] - sx
        dy = p[:, 1] - sy
        rng = np.hypot(dx, dy)
        az = np.arctan2(dy, dx)

        b = np.floor((az + math.pi) / (2.0 * math.pi) * MARK_BINS).astype(np.int64)
        np.clip(b, 0, MARK_BINS - 1, out=b)
        # Nearest return per bin is where that ray stopped.
        nearest = np.full(MARK_BINS, np.inf, dtype=np.float32)
        np.minimum.at(nearest, b, rng.astype(np.float32))
        live = np.isfinite(nearest)
        if not live.any():
            return None, None

        ang = self._bin_mid[live]
        stop = np.minimum(nearest[live], MARK_MAX_M)
        t = self._t                                            # (S,)
        px = sx + np.cos(ang)[:, None] * t[None, :]
        py = sy + np.sin(ang)[:, None] * t[None, :]
        ix, iy, inside = self._cells(px, py)
        # Up to and including the return; everything past it is occluded,
        # and nothing inside the sensor's dead disc was truly sampled - the
        # tilted beams pass over that region (sensor_fan.SENSOR_DEAD_ZONE_M),
        # so claiming visibility there invents observations.
        reached = inside & (t[None, :] <= stop[:, None] + 0.5 * self.res)
        seen = reached & (t[None, :] >= SENSOR_DEAD_ZONE_M)
        # RAY_MIN_M, not 0: the ray march already starts there, and cells
        # closer than that to the sensor are the robot's own body, which
        # clear_footprint erases outright from positive evidence.
        fade = reached & (t[None, :] >= RAY_MIN_M)
        out = np.zeros((self.n, self.n), dtype=bool)
        out[iy[seen], ix[seen]] = True
        out_fade = np.zeros((self.n, self.n), dtype=bool)
        out_fade[iy[fade], ix[fade]] = True
        self._fade_from_floor(p_all, band_any, robot_xy, sx, sy, out_fade)
        return out, out_fade

    def _bins(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        az = np.arctan2(dy, dx)
        b = np.floor((az + math.pi) / (2.0 * math.pi) * MARK_BINS).astype(np.int64)
        return np.clip(b, 0, MARK_BINS - 1)

    def _fade_from_floor(self, p: np.ndarray, band_any: np.ndarray, robot_xy,
                         sx: float, sy: float, out_fade: np.ndarray) -> None:
        """Add to `out_fade`, in place, the cells floor returns prove a beam
        passed over. See FLOOR_FADE_FRAC for what it may and may not do."""
        z = p[:, 2]
        fl = (z < self.z_min) & (z >= FLOOR_FADE_Z_MIN)
        if self.self_radius > 0.0:
            dx = p[:, 0] - float(robot_xy[0])
            dy = p[:, 1] - float(robot_xy[1])
            fl &= (dx * dx + dy * dy) >= (self.self_radius ** 2)
        if not fl.any():
            return
        blocked = np.zeros(MARK_BINS, dtype=bool)
        if band_any.any():
            blocked[self._bins(p[band_any, 0] - sx, p[band_any, 1] - sy)] = True
        fx, fy = p[fl, 0] - sx, p[fl, 1] - sy
        proof = np.zeros(MARK_BINS, dtype=np.float32)
        np.maximum.at(proof, self._bins(fx, fy),
                      (FLOOR_FADE_FRAC * np.hypot(fx, fy)).astype(np.float32))
        use = ~blocked & (proof > RAY_MIN_M)
        if not use.any():
            return
        ang = self._bin_mid[use]
        stop = np.minimum(proof[use], MARK_MAX_M)
        t = self._t
        px = sx + np.cos(ang)[:, None] * t[None, :]
        py = sy + np.sin(ang)[:, None] * t[None, :]
        ix, iy, inside = self._cells(px, py)
        f = inside & (t[None, :] <= stop[:, None]) & (t[None, :] >= RAY_MIN_M)
        out_fade[iy[f], ix[f]] = True

    # -- extraction ---------------------------------------------------------

    # -- what the console draws ---------------------------------------------

    def codes(self) -> np.ndarray:
        """(n, n) uint8 of UNKNOWN / FREE / OCCUPIED / LOW, for the wire.

        Deliberately the SAME code space world_map.codes() uses, plus LOW,
        so the console can decode both layers with one decoder. This is the
        OBSERVATION map: it decays in seconds and it is what the policy's
        rays actually read. The planner's map is world_map.WorldMap and it
        remembers - CLAUDE.md 13.5. Drawing only one of them hides the lag
        between them, which is exactly the thing worth watching on a drive.
        """
        out = np.zeros((self.n, self.n), dtype=np.uint8)
        out[self.observed] = CELL_FREE
        # LOW under OCCUPIED: a cell with both is a solid obstacle first.
        out[self.low >= OCCUPIED_AT] = CELL_LOW
        out[self.occupied_mask()] = CELL_OCCUPIED
        return out

    def grid_spec(self) -> dict:
        """The lattice, in the same shape world_map.grid_spec() returns.

        `origin_x` is the CENTRE of cell 0, because that is what the frontend
        and wavefront.GridSpec both mean by origin. Mixing that up with the
        corner is a half-cell drift, and on a rolling window it would slide
        the whole overlay half a cell every time the map recentres.
        """
        ox, oy = self.origin
        return {"res": self.res,
                "origin_x": ox + 0.5 * self.res,
                "origin_y": oy + 0.5 * self.res,
                "width": self.n, "height": self.n}

    @staticmethod
    def _offsets(rays_spec) -> np.ndarray:
        """Robot-frame ray directions: an int means a legacy full circle
        (index 0 dead ahead, CCW); anything else is a sequence of explicit
        angles - the deployed table is sensor_fan.all_angles_rad()."""
        if isinstance(rays_spec, (int, np.integer)):
            return (np.arange(rays_spec, dtype=np.float32)
                    * (2.0 * math.pi / rays_spec))
        return np.asarray(rays_spec, dtype=np.float32)

    def _sensor_xy(self, robot_xy, yaw: float):
        return (float(robot_xy[0]) + SENSOR_FORWARD_OFFSET_M * math.cos(yaw),
                float(robot_xy[1]) + SENSOR_FORWARD_OFFSET_M * math.sin(yaw))

    def drop_rear_wedge(self, points: np.ndarray, robot_xy, yaw: float) -> np.ndarray:
        """`points` without the returns the AMR's own rear makes: bearing from
        the LiDAR, relative to the nose, at or past REAR_WEDGE_DEG either side,
        and nearer than REAR_WEDGE_RANGE_M in the horizontal. The same test as
        tools/mid360/xc_streak.py's `wedge`, written in the odom frame."""
        p = np.asarray(points)
        if p.size == 0:
            return p
        sx, sy = self._sensor_xy(robot_xy, yaw)
        dx = p[:, 0] - sx
        dy = p[:, 1] - sy
        c, s = math.cos(yaw), math.sin(yaw)
        fwd = dx * c + dy * s                 # along the nose, from the LiDAR
        left = -dx * s + dy * c
        bearing = np.degrees(np.abs(np.arctan2(left, fwd)))
        drop = (bearing >= REAR_WEDGE_DEG) & ((dx * dx + dy * dy) < REAR_WEDGE_RANGE_M ** 2)
        return p[~drop] if drop.any() else p

    def extract_rays_v2(self, robot_xy, yaw: float, rays_spec=None,
                        max_range: float = RAY_MAX):
        """March the grid. Returns (dist (R,), valid (R,) bool).

        `rays_spec`: an int gives a full circle (index 0 dead ahead, CCW);
        a sequence gives explicit robot-frame angles - the RETRAINED policy
        uses sensor_fan.all_angles_rad(), the front fan plus the rear
        sectors. The default stays the legacy 32-ray full circle so the
        CURRENTLY DEPLOYED v2 stack keeps its contract; the new runtime
        passes the fan table explicitly. Rays are cast FROM THE SENSOR, the
        same origin that fills the grid. Misses read `max_range`. Mirrors
        sim_grid.rays() term for term.
        """
        occ = self.occupied_mask()
        t = self._t_ray if max_range == RAY_MAX else \
            self._t[self._t <= max_range]
        offs = self._offsets(N_RAYS if rays_spec is None else rays_spec)
        ang = (float(yaw) + offs).astype(np.float32)

        sx, sy = self._sensor_xy(robot_xy, yaw)
        px = sx + np.cos(ang)[:, None] * t[None, :]
        py = sy + np.sin(ang)[:, None] * t[None, :]
        ix, iy, inside = self._cells(px, py)

        hit = occ[iy, ix] & inside & (t[None, :] >= RAY_MIN_M)
        any_hit = hit.any(axis=-1)
        first = np.argmax(hit, axis=-1)
        dist = np.where(any_hit, t[first], max_range).astype(np.float32)

        # Do not count the sensor dead zone against validity. Cells inside
        # that near-field disc cannot receive fresh returns, so they are not
        # part of the swept segment for "clear to max range" versus "never
        # looked".
        sampleable = inside & (t[None, :] >= SENSOR_DEAD_ZONE_M)
        obs_along = self.observed[iy, ix] & sampleable
        denom = np.maximum(sampleable.sum(axis=-1), 1)
        frac = obs_along.sum(axis=-1) / denom
        valid = any_hit | (frac >= OBSERVED_FRACTION)
        return np.clip(dist, 0.0, max_range), valid

    def extract_low_rays(self, robot_xy, yaw: float, rays_spec=None,
                         max_range: float = LOW_RAY_MAX):
        """Distance to the nearest LOW thing per direction. Mirrors
        sim_grid.low_rays(): same origin and angle conventions as
        extract_rays_v2. A miss reads `max_range`, which means "nothing
        low within 1.5 m", NOT "clear to 3 m"."""
        occ = self.low >= self.occupied_at
        t = self._t[self._t <= max_range]
        offs = self._offsets(N_RAYS if rays_spec is None else rays_spec)
        ang = (float(yaw) + offs).astype(np.float32)
        sx, sy = self._sensor_xy(robot_xy, yaw)
        px = sx + np.cos(ang)[:, None] * t[None, :]
        py = sy + np.sin(ang)[:, None] * t[None, :]
        ix, iy, inside = self._cells(px, py)
        hit = occ[iy, ix] & inside & (t[None, :] >= RAY_MIN_M)
        any_hit = hit.any(axis=-1)
        first = np.argmax(hit, axis=-1)
        dist = np.where(any_hit, t[first], max_range).astype(np.float32)
        return np.clip(dist, 0.0, max_range)

    def coverage(self, robot_xy, yaw: float, n_rays: int = N_RAYS) -> float:
        """Fraction of FULL-CIRCLE rays that are valid - the sweep-coverage
        diagnostic. The measured steady value on the real robot standing
        still is 9/16 = 0.5625."""
        return float(self.extract_rays_v2(robot_xy, yaw, n_rays)[1].mean())


__all__ = ["OccupancyGridV2", "N_RAYS", "RAY_MAX", "OBSERVED_FRACTION",
           "CELL_UNKNOWN", "CELL_FREE", "CELL_OCCUPIED", "CELL_LOW",
           "SENSOR_FORWARD_OFFSET_M", "BAND_Z_MIN", "BAND_Z_MAX", "LOW_RAY_MAX",
           "LOW_Z_MIN_M", "LOW_MIN_POINTS", "LOW_ENABLED_DEFAULT",
           "RESOLUTION", "WINDOW_M", "OCCUPIED_AT", "SELF_RADIUS", "RAY_MIN_M",
           "HIT_INCREMENT", "HIT_MAX", "DECAY"]
