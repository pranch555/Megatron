"""camera_planner.py - camera evidence into the PLANNER's map, under the
LiDAR's own evidence rules.

THE PROBLEM, in the operator's words: "I don't want to use the intel cam just
to look back but also get out of close spaces where if I use the lidar the
tank will think its stuck but in actuality the tank has enough space to drive
through."

`camera_channel.py` already gives the POLICY an all-round camera view: 63
bearing-indexed values on the `sensor_fan` bearings. It is not enough on its
own, and the reason is structural rather than a tuning miss:

    world_planner / wavefront route on `world_map`'s plan layer, and that
    layer is fed by LiDAR votes ALONE (`world_map.integrate_grid`). When the
    LiDAR's map says a gap is blocked, the wavefront refuses to route through
    it, `control_node_v3` reports `no_goal` or `blocked`, and the tank is
    stuck by its MAP rather than by geometry. The policy cannot rescue that,
    because it only ever steers along waypoints the planner produced.

CLAUDE.md 13.4 sets the boundary and PERMITS exactly this: "the camera never
writes `world_map` WITHOUT the same evidence rules the LiDAR obeys. The
camera is allowed to make the tank see MORE; it is not allowed to make the
tank believe something the simulator did not train it to believe."

TWO CAPABILITIES, SEPARATELY SWITCHABLE, BECAUSE THEY CARRY DIFFERENT RISK

  1. FREE SPACE (`free_space=True`)
     A camera ray demonstrably PASSED THROUGH a cell's band volume - the same
     z window [BAND_Z_MIN, BAND_Z_MAX] the LiDAR's occupancy means - and
     TERMINATED BEYOND IT. That is a positive observation that the band
     volume is empty, and it is the direct answer to a phantom gap.

  2. CROSSABILITY (`crossable=True`)
     The camera measures HEIGHT and the LiDAR band cannot. Everything in the
     cell is confidently below `GROUND_CLEARANCE_M`, so the tank drives OVER
     it (`sim/world_gen.crossable()` models exactly that class in training).
     Bare floor is the h = 0 member of the same class.

  Both produce the SAME vote - "this cell is drivable" - through the SAME
  fold `world_map.integrate_grid` uses, at the same weights. They differ only
  in the evidence that licenses it.

-- THE EVIDENCE MUST BE POSITIVE, NEVER ABSENCE. THIS IS THE WHOLE FILE -----

CLAUDE.md 20.21 records a fix that was written, tested and REVERTED inside the
hour for precisely this mistake. Fading cells the sensor cannot currently see
reinstates "stare at a barrier, turn away, and at 4.7 s the planner routes
straight back through it", because BLINDNESS CANNOT DISTINGUISH A PHANTOM
FROM A REAL WALL BEHIND THE TANK. No threshold on blindness ever will.

So every clear vote in this module is anchored to something the camera
MEASURED:

    capability 1   N rays crossed this cell's band volume and stopped further
                   on. A cell nothing was cast through gets no vote.
    capability 2   N depth points landed IN this cell and every one of them
                   is below clearance by more than the measurement can be
                   wrong. A cell with no points in it gets no vote.

A cell that is merely not currently visible is UNTOUCHED, forever.
`tests/test_camera_planner.py` group 3 is that test and it must stay.

-- WHAT THIS MODULE IS NOT ALLOWED TO DO ----------------------------------

  it never votes a cell UP           the camera may only OPEN space it has
                                     positively observed. Adding occupancy
                                     from a camera would let a bad extrinsic
                                     invent walls, and the LiDAR owns
                                     geometry (CLAUDE.md 27.4).
  it never widens the inflation      `world_planner.FOOTPRINT_RADIUS_M` is a
                                     ROUTING HEURISTIC chosen deliberately
                                     narrower than `SWEPT_RADIUS_M`
                                     (CLAUDE.md 14.9). Opening a gap is not
                                     licence to change how wide the tank
                                     thinks it is.
  it never touches `safety.py`       THE EMERGENCY STOP IS UNCHANGED AND
                                     STILL GUARDS THE FORWARD ARC ON THE
                                     LIDAR RAYS. A planner that opens a gap
                                     does not get to overrule it: if the
                                     LiDAR sees something inside
                                     `stop_distance` in the forward arc, the
                                     forward command is still stripped. The
                                     camera can change where the tank is
                                     ROUTED, never whether it is stopped.
  it never touches `cloud_map`       the cloud layer stays out of the sensing
                                     path (CLAUDE.md 13.4).
  it never touches the ROLLING grid  `ray_extractor_v2.OccupancyGridV2` is
                                     what the POLICY reads.
                                     `camera_channel.mark_camera` refuses
                                     `grid.observed` for that reason and this
                                     module writes no part of it at all.

  It DOES write `world_map.observed`, and that is a different object with a
  different consumer: the planner and the console, never the policy. Marking
  a cell observed is what licenses the FREE code, and it is the same claim
  the LiDAR makes from the same kind of evidence.

-- THE SELF MASK IS NOT OPTIONAL -------------------------------------------

The tank's own deck sits at 0.249 m, dead inside the LiDAR band, and it is in
frame whenever the gimbal looks back. Unmasked, those pixels are BAND
MATERIAL in the cells under and around the robot, which vetoes every clear
vote there and pins exactly the near-field ring CLAUDE.md section 20 spent a
session removing. `self_mask.self_pixel_mask` is applied FIRST and by name,
the same order `colour_fusion.fuse_frame` and `camera_channel.fold` use.

-- HOW `control_node_v3.py` SHOULD CALL THIS (it is NOT wired in) ----------

    cp = camera_planner.CameraPlanner(world=self.world, mount=mount)

    # on each camera frame, at PLAN_FOLD_HZ, the SAME frame and the SAME pose
    # pairing `camera_client` already resolves for the colour fuse:
    st = cp.observe(frame.depth_m, intr, raw_pose_xy_yaw, pan_deg, tilt_deg)

    # nothing else. The planner reads `self.world` exactly as it always did.

`raw_pose_xy_yaw` is the RAW pose at the shutter, NOT the led one. The lead is
a prediction for steering (CLAUDE.md 20.4); measuring geometry against a
predicted pose smears every surface by the lead distance in the direction of
travel. `camera_client` and `camera_channel` already follow the same rule.

Log `st.as_dict()` as a `camplan` event. A log that cannot say which evidence
contract it ran under is how the low channel survived two weeks
(CLAUDE.md 17.3, 22.7).

-- WHAT IT CANNOT DO, MEASURED RATHER THAN HOPED ---------------------------

  A cell the LiDAR is ACTIVELY RE-CONFIRMING cannot be opened. The LiDAR
  votes +HIT_INCREMENT 1.0 per scan and this votes -CLEAR_DECAY 0.50 per
  frame, so a cell the LiDAR keeps painting stays painted. That is the
  correct boundary and not a limitation to tune away: a LiDAR return the
  LiDAR keeps getting is the LiDAR reporting real geometry, and the camera is
  not allowed to overrule it. What this DOES open is the class section 20
  proved phantom - cells painted while the tank was somewhere else, never
  re-observed, and therefore immortal.

  Capability 2 is CLEARANCE-BUDGET LIMITED, not sensor limited. The gate at
  the camera's own near limit is 12.2 mm of a 33 mm ground clearance, so
  about a third of the budget is spent before any object height is measured
  at all. `crossable_range_m()` prints the resulting table.

  AND THE TANK OCCLUDES ITS OWN NEAR FIELD. Measured through `self_mask` in
  `tests/test_camera_planner.py` group 4, at tilt 30 deg: the nearest floor
  the camera can see is 1.00 m along its own CENTRELINE and 0.43 m on the
  flanks, because the LiDAR mast reaches 0.3048 m and the lens is only
  0.102 m above it. The consequence for capability 2 is total for the class
  the operator cares most about: a 20 mm object is resolvable out to 0.39 m
  and is occluded inside 0.49 m, so THERE IS NO RANGE AT WHICH IT CAN BE
  DECLARED CROSSABLE AT THE SHIPPED MOUNT. 12 mm can, on the flank, out to
  0.91 m; bare floor can, to 1.64 m. That is REALSENSE_PLAN 18.3's mount
  argument arriving from the front rather than from the rear view, and no
  amount of software moves it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# Leaf modules that already load on the Jetson beside `colour_fusion` and
# `self_mask`. NOTHING from the sim package and no torch: this runs on the
# deployment path, and `verify_fixlists` 30P pins that.
import camera_channel as CC
import colour_fusion as CF
import self_mask as SM
import world_map as WM
from ray_extractor import BAND_Z_MAX, BAND_Z_MIN

# ---------------------------------------------------------------------------
# MIRRORS - numbers that already exist somewhere, never second measurements
# ---------------------------------------------------------------------------
# The tank drives OVER anything below this. MIRROR of
# `sim/tank_spec_sim.GROUND_CLEARANCE_M` (0.0330 m, 1.3 in), which is what
# `sim/world_gen.crossable()` reads, so the class this module opens is the
# class the policy was trained to drive over. It cannot be a shared import:
# `tank_spec_sim` is the sim package and this file has to load on a Jetson
# that has no sim and no torch. `verify_fixlists` 30P.1 pins the pair equal,
# the same way 21.9 pins LOW_CHANNEL_ENABLED and 30C pins the gate.
GROUND_CLEARANCE_M = 0.0330

# How often the CALLER folds. Mirror of `camera_channel.CAM_FOLD_HZ`, so the
# camera's two consumers share one cadence and the latency arithmetic below
# is the arithmetic the channel already assumes. This module does not
# schedule itself.
PLAN_FOLD_HZ = float(CC.CAM_FOLD_HZ)

# How many INDEPENDENT rays must cross a cell's band volume before the cell is
# claimed clear, and how many depth points must land in a cell before its
# height is claimed. DERIVED from `camera_channel.CELL_MIN_POINTS`, which
# already answers the same question for the low channel: one pixel is a
# speckle, three is a measurement. One constant, so the two camera consumers
# cannot drift into two different ideas of "enough evidence".
CLEAR_MIN_RAYS = int(CC.CELL_MIN_POINTS)
CROSS_MIN_POINTS = int(CC.CELL_MIN_POINTS)

# THE END-OF-RAY MARGIN, and it is the constant that decides whether a REAL
# WALL survives this module. A ray is only allowed to testify about cells it
# passed through BEFORE
#
#     margin = half the cell's DIAGONAL + k * sigma_range(slant)
#
# `cloud_map` has the same term for its carve (`carve_margin_m =
# 0.5 * sqrt(3) * res + CARVE_MARGIN_SIGMA * RANGE_NOISE_M`); that lattice is
# a 3-D voxel so it takes the space diagonal and this one is a 2-D cell
# column so it takes the square diagonal.
#
# TWO DIFFERENCES FROM cloud_map's VERSION, both deliberate:
#   - k is CAM_GATE_SIGMA_K (4), not CARVE_MARGIN_SIGMA (2). The LiDAR's range
#     noise is FLAT at 14.5 mm; stereo noise is QUADRATIC and reaches 45 mm at
#     3 m, so a fixed 2 sigma that is right at 1 m is wrong at 3.
#   - the failure it protects against is louder. cloud_map carving one voxel
#     too far leaves a hole in a picture; this clearing one cell too far
#     erases a wall the planner then routes into.
# It is DERIVED from `camera_channel`'s own sigma model rather than typed, so
# a device recalibration moves it.
#
# IT IS ONE OF TWO DEFENCES AND MUTATION TESTING SAYS SO. A wall is also held
# by the BAND VETO, because the pixels that land on it are band material in
# its own cells. Deleting either alone leaves the wall standing in
# `verify_fixlists` 30P.6; only deleting BOTH opens it. That is the intended
# redundancy - the margin covers a surface whose cells collect too few
# classified pixels to be vetoed, and the veto covers an endpoint that noise
# has thrown long - so do not read one passing check as evidence that the
# other term is doing nothing.
CLEAR_MARGIN_SIGMA_K = float(CC.CAM_GATE_SIGMA_K)

# THE HAZARD VETO'S RANGE, and it is derived so that BARE FLOOR CANNOT TRIP
# IT. Capability 1's claim is only ever "the LiDAR's BAND volume is empty",
# and a ray at band height sails straight over a 50 mm box, so on its own it
# would open a cell holding the 33 to 70 mm class CLAUDE.md 22.6 records as
# stopping the tank while being invisible to BOTH existing channels. The
# camera can see that class, so it must not open such a cell.
#
# The veto is therefore "a point in this cell is NOT confidently below the
# clearance", h + floor_gate_m(t) > GROUND_CLEARANCE_M. That test cannot be
# applied at every range: `floor_gate_m` bounds the height error, so a FLOOR
# point can itself read as high as the gate, and it trips its own veto exactly
# when 2 * gate(t) > GROUND_CLEARANCE_M. So the veto is applied only inside
# the range where a floor point provably cannot trip it, which is
# `crossable_range_m(GROUND_CLEARANCE_M / 2)` - the existing solver, at half
# the clearance, and 0.63 m at the shipped constants.
#
# Past that the camera has NO OPINION about the sub-band class and capability
# 1 falls back to the band claim alone, which is precisely what the LiDAR's
# occupancy already means. That limit is real, it is asserted rather than
# hidden (`tests/test_camera_planner.py` group 4), and it shrinks the moment
# the floor reference's budget is tightened.
# Assigned after `crossable_range_m` is defined, since it is that function.
HAZARD_RANGE_M = 0.0

# Sampling step along a ray, as a fraction of the map cell. Half a cell is
# what `ray_extractor_v2.extract_low_rays` and `sim_grid.low_rays` already
# use. It can still skip a cell a ray only clips at a corner, and that is
# conservative in the SAFE direction: a skipped cell is a cell that is not
# cleared.
MARCH_STEP_FRAC = 0.5

# Rays per chunk. The march is (rays x steps) and the step count is bounded
# by max_range / step, so this bounds peak memory rather than being a tuning
# value: 4096 x 121 x 4 bytes is 2.0 MB per working array.
MARCH_CHUNK_RAYS = 4096

# THE MARCH HORIZON, and it is NOT the reporting horizon. A ray that
# terminates on a wall at 4 m still proves the cells at 2 m are empty, so
# discarding a far endpoint before the march throws away evidence about the
# NEAR field - which is the field this module exists to open. Endpoints are
# therefore kept out to `colour_fusion.MAX_RANGE_M` (6.0 m, "past this the
# camera is guessing about geometry"), DERIVED rather than typed, while the
# walk itself is still clipped to `max_range_m` so nothing outside the
# reporting horizon is ever cleared. Points between the two are counted
# `beyond`: marched, never classified, never voted on.
MARCH_HORIZON_M = float(CF.MAX_RANGE_M)

# Pixel subsample. 8 keeps a 848x480 frame at 106x60 = 6360 rays, which is
# what makes the march affordable at PLAN_FOLD_HZ on one Jetson core; the
# cost is measured in `tests/test_camera_planner.py` group 7. Free space is a
# CELL claim needing CLEAR_MIN_RAYS rays, and at 8 a 5 cm cell 2 m out still
# catches several, so the stride costs coverage at range rather than
# correctness. Tests run finer to exercise the far field.
DEFAULT_STRIDE = 8


# ---------------------------------------------------------------------------
# THE LATENCIES, DERIVED FROM THE VOTE WEIGHTS
# ---------------------------------------------------------------------------

def scans_to_open(hits: float = WM.HIT_MAX) -> int:
    """Folds needed to take a cell at `hits` below `world_map.OCCUPIED_AT`.

    The plan map's own arithmetic and nothing else: each fold this module
    licenses subtracts `world_map.CLEAR_DECAY` from the cell's score, and
    `codes()` calls a cell OCCUPIED at `hits >= OCCUPIED_AT`. So the count is
    the smallest n with hits - n * CLEAR_DECAY < OCCUPIED_AT.

    At the shipped weights (HIT_MAX 8.0, CLEAR_DECAY 0.50, OCCUPIED_AT 2.0) a
    SATURATED phantom takes 13 folds, which is 2.6 s at PLAN_FOLD_HZ 5.0.
    CLAUDE.md 13.5 states the same figure for the other direction: "a new wall
    reaches the plan map about 1.3 s after first sight".
    """
    h = float(hits)
    if h < WM.OCCUPIED_AT:
        return 0
    n = math.floor((h - WM.OCCUPIED_AT) / WM.CLEAR_DECAY + 1e-9) + 1
    return int(n)


def seconds_to_open(hits: float = WM.HIT_MAX,
                    fold_hz: float = PLAN_FOLD_HZ) -> float:
    """`scans_to_open` in wall time at the caller's fold cadence."""
    return scans_to_open(hits) / float(fold_hz)


def clear_margin_m(slant_m, res: float = WM.DEFAULT_RES,
                   sigma_scale: float = 1.0) -> np.ndarray:
    """How far short of its own endpoint a ray stops testifying. See
    CLEAR_MARGIN_SIGMA_K above for the derivation of each term.

    At res 0.05 and the spec sigma:

        slant m    0.5    1.0    2.0    3.0
        margin m  0.040  0.055  0.115  0.215
    """
    s = np.asarray(slant_m, dtype=np.float64)
    return (0.5 * math.sqrt(2.0) * float(res)
            + CLEAR_MARGIN_SIGMA_K * CC.sigma_range_m(s, sigma_scale))


def crossable_range_m(top_m: float, sigma_scale: float = 1.0,
                      lens_h_m: float = CC.LENS_HEIGHT_M) -> float:
    """The furthest GROUND RANGE at which an object of true top height
    `top_m` can be declared crossable, or 0.0 if it never can.

    THE PREDICATE, and it is `camera_channel.floor_gate_m` used in the other
    direction rather than a second threshold:

        top_measured + floor_gate_m(t)  <=  GROUND_CLEARANCE_M

    `floor_gate_m` is the module's whole height-error budget at range t - k
    sigma of grazing stereo noise, plus the floor reference's residual tilt
    over t, plus its residual offset. Requiring the top PLUS that budget to
    clear the bar is what "confidently below clearance, not merely below it"
    means, and it is the same budget the channel uses to decide a thing is
    confidently ABOVE the floor.

    The gate GROWS with range and the clearance does not, so every class has a
    finite reach and thin classes have none at all. At the shipped constants:

        true top mm     0     10     20     21     25     33    200
        reach m       1.64   1.03   0.39   0.32   none   none   none

    and the camera's own floor blind disc is 0.324 m, so the 20 mm class is
    resolvable in a 0.324 to 0.39 m annulus, the 21 mm class is resolvable
    nowhere at all (its 0.32 m reach is inside the blind disc) and nothing
    taller ever is. THAT
    IS A BUDGET LIMIT, NOT A SENSOR LIMIT: the gate at the near limit is
    12.2 mm of a 33 mm clearance. The levers are `CAM_FLOOR_TILT_MAX_DEG` and
    `CAM_FLOOR_BIAS_MAX_M`, which are the SIM's randomisation bounds and are
    measured per frame far inside them on the robot (`camera_channel` says so
    in its own comment). Tightening them is a decision with a retrain
    attached, so it is written down here and not taken.
    """
    head = GROUND_CLEARANCE_M - float(top_m)
    if head <= 0.0:
        return 0.0
    # floor_gate_m is monotone increasing in t, so bisect rather than invert
    # the sqrt. 60 halvings on [0, 100] is exact to 1e-16 m.
    lo, hi = 0.0, 100.0
    if float(CC.floor_gate_m(lo, lens_h_m, sigma_scale)) > head:
        return 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(CC.floor_gate_m(mid, lens_h_m, sigma_scale)) <= head:
            lo = mid
        else:
            hi = mid
    return lo


HAZARD_RANGE_M = crossable_range_m(0.5 * GROUND_CLEARANCE_M)


# ---------------------------------------------------------------------------
# WHERE EVERY PIXEL WENT
# ---------------------------------------------------------------------------

@dataclass
class PlanVote:
    """One `observe()` call's accounting.

    Same shape and same reason as `camera_channel.LowStats` and
    `colour_fusion.FuseStats`: "the planner map did not change" has half a
    dozen causes and they are only distinguishable by which counter is
    holding everything. CLAUDE.md 26 is the record of a cloud that froze while
    every counter that could have said so was computed and thrown away.
    """

    considered: int = 0
    self_body: int = 0         # the TANK ITSELF, by name and not by accident
    no_depth: int = 0          # invalid or zero depth
    too_near: int = 0          # inside the D455's minimum
    too_far: int = 0           # past MARCH_HORIZON_M, no use to anything
    beyond: int = 0            # past max_range_m: MARCHED, never classified
    outside: int = 0           # outside the local window
    unclassified: int = 0      # survived, but the frame had no floor
    sub_band: int = 0          # below BAND_Z_MIN: this module's own class
    band: int = 0              # in the LiDAR's band: VETOES a clear vote
    above_band: int = 0        # over BAND_Z_MAX: drive-under, not a veto

    rays_cast: int = 0         # rays that crossed the band before stopping
    cells_free: int = 0        # capability 1: passed through and stopped on
    cells_cross: int = 0       # capability 2: all material under clearance
    cells_band_veto: int = 0   # band material seen: never cleared
    cells_hazard_veto: int = 0  # sub-band material NOT confidently drivable
    cells_voted: int = 0       # the union actually folded into the map
    cells_opened: int = 0      # of those, cells this fold took OCCUPIED->not

    floor_patches: int = 0
    floor_tilt_deg: float = float("nan")
    floor_offset_m: float = float("nan")
    no_floor: int = 0          # 1 when the frame was dropped for want of one
    self_mask_on: bool = False
    free_space_on: bool = False
    crossable_on: bool = False

    def as_dict(self) -> Dict[str, float]:
        out = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            out[k] = int(v) if isinstance(v, (bool, int)) else float(v)
        return out

    def accounted(self) -> bool:
        """Every considered pixel landed in exactly one bucket.

        The counters telescope, so this is a real invariant and not a
        tautology: an outcome that double-counted with `no_depth`, or one that
        quietly consumed pixels, breaks it.
        """
        return self.considered == (self.self_body + self.no_depth
                                   + self.too_near + self.too_far
                                   + self.beyond + self.outside
                                   + self.unclassified + self.sub_band
                                   + self.band + self.above_band)


# ---------------------------------------------------------------------------

class CameraPlanner:
    """Depth frames in, drivability votes into a `world_map.WorldMap`.

    Build one and hand it the node's own `WorldMap`. It owns no map of its
    own and no policy-facing state, so a caller that never calls `observe()`
    is byte-identical to a caller that does not have this module at all.
    """

    def __init__(self,
                 world: Optional[WM.WorldMap] = None,
                 mount: Optional["CF.CameraMount"] = None,
                 *,
                 free_space: bool = True,
                 crossable: bool = True,
                 sigma_scale: float = 1.0,
                 stride: int = DEFAULT_STRIDE,
                 self_mask_on: bool = True,
                 min_range_m: float = CC.CAM_MIN_RANGE_M,
                 max_range_m: float = CC.CAM_RAY_MAX_M,
                 floor_smooth: float = CC.FLOOR_SMOOTH):
        self.world = WM.WorldMap() if world is None else world
        self.mount = CF.CameraMount() if mount is None else mount
        self.free_space = bool(free_space)
        self.crossable = bool(crossable)
        # The gate scales with the DEVICE's depth sigma, exactly as
        # `camera_channel` does, and 1.0 is the spec figure. The sim
        # randomises the pair 1.0 to 2.0 and scales the injected noise and the
        # gate TOGETHER.
        self.sigma_scale = float(sigma_scale)
        self.stride = max(1, int(stride))
        self.self_mask_on = bool(self_mask_on)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.floor = CC.CameraFloor(floor_smooth)
        self.folds = 0
        self.refused = 0
        self.last: PlanVote = PlanVote()
        self._ray_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}

    # -- the frame ----------------------------------------------------------

    def _rays(self, intr: "CF.Intrinsics"):
        """Per-pixel unit-depth optical directions, cached per intrinsics.
        The same construction `camera_channel._rays` uses, and the exact
        inverse of `Intrinsics.project`."""
        key = (intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy)
        got = self._ray_cache.get(key)
        if got is None:
            u = ((np.arange(intr.width, dtype=np.float64) - float(intr.ppx))
                 / float(intr.fx))
            v = ((np.arange(intr.height, dtype=np.float64) - float(intr.ppy))
                 / float(intr.fy))
            got = (u, v)
            if len(self._ray_cache) < 8:
                self._ray_cache[key] = got
        return got

    def observe(self,
                depth_m: np.ndarray,
                intr: "CF.Intrinsics",
                pose_xy_yaw: Tuple[float, float, float],
                pan_left_deg: float = 0.0,
                tilt_down_deg: float = 0.0) -> PlanVote:
        """Fold one depth frame's DRIVABILITY evidence into the plan map.

        `depth_m`   (H, W) float metres, ALIGNED TO COLOUR, 0 or non-finite
                    for no return - exactly `camera_link.Frame.depth_m`.
        `intr`      the intrinsics THE CAMERA REPORTED for this frame, never a
                    spec-sheet default (REALSENSE_PLAN 16.5).
        `pose_xy_yaw`  the CHASSIS ROTATION CENTRE at the SHUTTER, floor at
                    z = 0, and the RAW pose rather than the led one - see the
                    module docstring.
        `pan_left_deg`, `tilt_down_deg`  as MEASURED, not as commanded.

        Returns this frame's `PlanVote`. Never raises on an empty or useless
        frame: it votes nothing and says so in the counters.
        """
        st = PlanVote(self_mask_on=self.self_mask_on,
                      free_space_on=self.free_space,
                      crossable_on=self.crossable)
        d = np.asarray(depth_m)
        if d.ndim != 2:
            raise ValueError(f"depth must be (H, W), got {d.shape}")
        if d.shape != (intr.height, intr.width):
            raise ValueError(f"frame {d.shape} does not match the intrinsics "
                             f"{(intr.height, intr.width)}; a mask or a "
                             "deprojection computed at one resolution cannot "
                             "be applied at another")
        d = d[::self.stride, ::self.stride]
        st.considered = int(d.size)
        self.folds += 1

        # -- 1. THE TANK ITSELF, FIRST AND BY NAME --------------------------
        # Before the depth tests and subtracted from them, so a pixel looking
        # at the robot's own nose is `self_body` and not `no_depth`: the two
        # have different fixes and the body one is not a fault at all. It is
        # geometric and never reads the depth image, so it says the same thing
        # about a bright room and a lens cap.
        if self.self_mask_on:
            body = SM.self_pixel_mask(intr, self.mount, pan_left_deg,
                                      tilt_down_deg)[::self.stride,
                                                     ::self.stride]
        else:
            body = np.zeros(d.shape, dtype=bool)
        st.self_body = int(body.sum())

        # -- 2. valid depth --------------------------------------------------
        good = np.isfinite(d) & (d > 0.0) & ~body
        st.no_depth = int(d.size - st.self_body - int(good.sum()))
        vi, ui = np.nonzero(good)
        if vi.size == 0:
            self.last = st
            return st

        # -- 3. deproject, into the odom frame ------------------------------
        uu, vv = self._rays(intr)
        uu = uu[::self.stride]
        vv = vv[::self.stride]
        z_o = d[vi, ui].astype(np.float64)
        p_opt = np.empty((vi.size, 3), dtype=np.float64)
        p_opt[:, 0] = uu[ui] * z_o
        p_opt[:, 1] = vv[vi] * z_o
        p_opt[:, 2] = z_o
        r_cam, t_cam = CF.camera_to_odom(
            (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]),
             float(pose_xy_yaw[2])), self.mount, pan_left_deg, tilt_down_deg)
        # `r_cam` maps OPTICAL into odom, so row vectors go through its
        # transpose. There is exactly one definition of this chain and it is
        # `colour_fusion`'s (CLAUDE.md 19.4 found four frame errors in the
        # tool written to hunt frame errors).
        p = p_opt @ r_cam.T + t_cam[None, :]

        # -- 4. the range window --------------------------------------------
        # SLANT for the near limit, because that is what the camera itself
        # enforces; GROUND range for the far limit, because that is the
        # lattice this module writes. Same split `camera_channel` uses.
        slant = np.sqrt(np.einsum("ij,ij->i", p_opt, p_opt))
        t_ground = np.hypot(p[:, 0] - t_cam[0], p[:, 1] - t_cam[1])
        near = slant < self.min_range_m
        far = (~near) & (t_ground > MARCH_HORIZON_M)
        keep = ~near & ~far
        # `beyond` is the band between the reporting horizon and the march
        # horizon: the endpoint is too far to be trusted as GEOMETRY but its
        # ray still crossed the near field, and that crossing is the evidence.
        beyond = keep & (t_ground > self.max_range_m)
        st.too_near = int(near.sum())
        st.too_far = int(far.sum())
        st.beyond = int(beyond.sum())
        if not keep.any():
            self.last = st
            return st
        p = p[keep]
        slant = slant[keep]
        t_ground = t_ground[keep]
        cls = ~beyond[keep]              # what may be CLASSIFIED and voted on

        # -- 5. the local window on the WORLD lattice -----------------------
        # Cell arithmetic is done in a window around the lens rather than over
        # the whole map, because the map grows to 80 m and this is a 3 m
        # sensor. The window is CUT FROM the world lattice, not a second
        # lattice: `origin` is the corner of cell (0, 0) and the world's own
        # index is floor(x / res) - round(origin_x / res), so a shared integer
        # lattice is what both sides index into and there is no half-cell to
        # get wrong (CONTROL_API.md, and `world_map.grid_spec`'s own note).
        win = self._window(t_cam)
        if win is None:
            self.last = st
            return st
        lo_gx, lo_gy, nlx, nly = win

        pc = p[cls]
        tc = t_ground[cls]
        gix = np.floor(pc[:, 0] / self.world.res).astype(np.int64) - lo_gx
        giy = np.floor(pc[:, 1] / self.world.res).astype(np.int64) - lo_gy
        inside = (gix >= 0) & (gix < nlx) & (giy >= 0) & (giy < nly)
        st.outside = int((~inside).sum())
        nl = nlx * nly
        if not inside.any():
            self.last = st
            return st
        pc = pc[inside]
        tc = tc[inside]
        lin = (giy[inside] * nlx + gix[inside])

        # -- 6. THE FLOOR REFERENCE, from the camera's own pixels -----------
        # Fitted on the IN-RANGE points only, which is the same set
        # `camera_channel.fold` fits on, so the two camera consumers share one
        # floor reference rather than two that disagree by a millimetre.
        n = pc.shape[0]
        if n > CC.FLOOR_FIT_MAX_PTS:
            s = int(math.ceil(n / CC.FLOOR_FIT_MAX_PTS))
            fx, fy, fz = pc[::s, 0], pc[::s, 1], pc[::s, 2]
        else:
            fx, fy, fz = pc[:, 0], pc[:, 1], pc[:, 2]
        plane = self.floor.fit(fx, fy, fz, (t_cam[0], t_cam[1]))
        st.floor_patches = int(self.floor.n_patches)
        if plane is None:
            # NO REFERENCE, NO CLAIM, AND IT MATTERS MORE HERE THAN IN THE
            # CHANNEL. Height is what separates a band obstacle from a
            # crossable one AND what says where the band volume is along a
            # ray, so without a floor this module cannot even say which cells
            # a ray was entitled to clear. Nothing is voted.
            st.no_floor = 1
            st.unclassified = n
            self.refused += 1
            self.last = st
            return st
        st.floor_tilt_deg = float(self.floor.residual_tilt_deg())
        st.floor_offset_m = float(self.floor.offset_at(t_cam[0], t_cam[1]))

        # -- 7. heights, and the three classes ------------------------------
        h = self.floor.height_above(pc[:, 0], pc[:, 1], pc[:, 2])
        in_band = (h >= BAND_Z_MIN) & (h <= BAND_Z_MAX)
        over_band = h > BAND_Z_MAX
        st.band = int(in_band.sum())
        st.above_band = int(over_band.sum())
        st.sub_band = int(n - st.band - st.above_band)

        # THE BAND VETO. One pixel is enough, and that asymmetry is the point:
        # three pixels are required to CLAIM a cell clear and one is enough to
        # REFUSE, because the two errors are not comparable. A cell wrongly
        # left occupied costs a detour; a cell wrongly cleared is a planner
        # routing into something the LiDAR can see.
        #
        # `over_band` is NOT a veto. A table top at 0.75 m has an empty band
        # underneath it and the tank drives under furniture by design
        # (CLAUDE.md 13.2). The ray geometry already handles it: a downward
        # ray stopped ON the table top never reaches the band below, so it
        # testifies nothing about those cells either way.
        band_veto = np.bincount(lin[in_band], minlength=nl) > 0
        st.cells_band_veto = int(band_veto.sum())

        # THE HAZARD VETO. One gate, used for both halves of the height
        # question: `over_clear` is "this point is NOT confidently below the
        # ground clearance", which refuses a crossability claim outright and,
        # inside HAZARD_RANGE_M where a floor point cannot raise it, refuses a
        # free-space claim as well. See HAZARD_RANGE_M for why the range limit
        # is there and what it costs.
        gate = CC.floor_gate_m(tc, CC.LENS_HEIGHT_M, self.sigma_scale)
        over_clear = (h + gate) > GROUND_CLEARANCE_M
        haz_veto = np.bincount(lin[over_clear & (tc <= HAZARD_RANGE_M)],
                               minlength=nl) > 0
        st.cells_hazard_veto = int(haz_veto.sum())
        veto = band_veto | haz_veto

        # -- 8. capability 2: CROSSABILITY ----------------------------------
        # A cell is crossable when EVERY point in it is below clearance by
        # more than the measurement can be wrong. Expressed as a count so it
        # needs no `np.maximum.at`, which is a scalar loop in disguise:
        #
        #     crossable  <=>  n >= CROSS_MIN_POINTS  AND  n(h + gate > C) == 0
        #
        # THE STATISTIC IS THE MAXIMUM, AND camera_channel's IS A QUANTILE, ON
        # PURPOSE. Its own comment retires the maximum for the obstacle gate
        # because the max of n floor samples grows as sigma * sqrt(2 ln n) and
        # so crosses a 4 sigma gate about half the time at n = 1000. THAT SAME
        # PROPERTY IS WHY THE MAXIMUM IS THE RIGHT STATISTIC HERE: the two
        # tests want opposite conservatism. Over-reading the cell's top makes
        # this module REFUSE to call something crossable, which is the safe
        # direction; a quantile would under-read the top and call a tall thing
        # crossable, which is not.
        cross = np.zeros(nl, dtype=bool)
        if self.crossable:
            n_tot = np.bincount(lin, minlength=nl)
            n_over = np.bincount(lin[over_clear], minlength=nl)
            cross = (n_tot >= CROSS_MIN_POINTS) & (n_over == 0)
            # A band point has h >= 0.07 and the gate is positive, so it is
            # necessarily counted in `n_over`: the band veto is implied here
            # rather than applied twice. `tests/test_camera_planner.py` group
            # 4 asserts the implication rather than trusting it.
            st.cells_cross = int(cross.sum())

        # -- 9. capability 1: RAYS THAT PASSED THROUGH AND STOPPED BEYOND ---
        free = np.zeros(nl, dtype=bool)
        if self.free_space:
            counts, n_rays = self._march_free(t_cam, p, slant, t_ground,
                                              lo_gx, lo_gy, nlx, nly)
            st.rays_cast = int(n_rays)
            free = (counts >= CLEAR_MIN_RAYS) & ~veto
            st.cells_free = int(free.sum())

        # -- 10. the vote ----------------------------------------------------
        obs = free | cross
        st.cells_voted = int(obs.sum())
        if st.cells_voted:
            st.cells_opened = self._vote(obs.reshape(nly, nlx), lo_gx, lo_gy)
        self.last = st
        return st

    # -- the local window ---------------------------------------------------

    def _window(self, t_cam) -> Optional[Tuple[int, int, int, int]]:
        """Grow the map to cover the sensor's reach and return the window's
        lower-left GLOBAL lattice index plus its size in cells.

        `ensure_contains` is called on the four corners exactly as
        `world_map.integrate_grid` calls it on the rolling window's corners,
        so a camera looking off the edge of the map grows it the same way a
        LiDAR scan does.
        """
        w = self.world
        r = self.max_range_m + w.res
        lx, ly = float(t_cam[0]), float(t_cam[1])
        try:
            w.ensure_contains(lx, ly)
            for cx in (lx - r, lx + r):
                for cy in (ly - r, ly + r):
                    w.ensure_contains(cx, cy, margin_m=0.0)
        except MemoryError:
            # A diverged estimator. `world_map` raises rather than allocating
            # until the Jetson dies, and the control node already latches an
            # estop on it from `integrate_grid`. This module is not a safety
            # authority, so it declines the frame and lets that path own the
            # decision.
            return None

        res = w.res
        lo_gx = int(math.floor((lx - r) / res))
        lo_gy = int(math.floor((ly - r) / res))
        hi_gx = int(math.floor((lx + r) / res))
        hi_gy = int(math.floor((ly + r) / res))

        # Clip to what the map actually holds, so a refused growth cannot
        # index out of bounds.
        wox = int(round(w.origin[0] / res))
        woy = int(round(w.origin[1] / res))
        h, wd = w.hits.shape
        lo_gx = max(lo_gx, wox)
        lo_gy = max(lo_gy, woy)
        hi_gx = min(hi_gx, wox + wd - 1)
        hi_gy = min(hi_gy, woy + h - 1)
        if hi_gx < lo_gx or hi_gy < lo_gy:
            return None
        return lo_gx, lo_gy, hi_gx - lo_gx + 1, hi_gy - lo_gy + 1

    # -- capability 1 -------------------------------------------------------

    def _march_free(self, t_cam, p, slant, t_ground,
                    lo_gx: int, lo_gy: int, nlx: int, nly: int):
        """Count DISTINCT rays that crossed each cell's band volume and
        terminated beyond it. Returns (counts over the window, rays used).

        THE GEOMETRY. A ray from the lens L to its endpoint P is only evidence
        about the LiDAR's band, so it is walked over the sub-segment where its
        own height lies in [BAND_Z_MIN, BAND_Z_MAX], and only up to
        `clear_margin_m` short of P.

        THE LENS MOVED INSIDE THE BAND ON 2026-09-08, and this paragraph used
        to say the opposite. The lid was 0.35 m, below the lens at 0.4064, so
        a LEVEL ray never entered the band and every scrap of band evidence
        had to be bought with gimbal tilt. The tank was then taped at 0.4318 m
        and the lid follows the tank's height, so at 0.48 m the lens now sits
        4.2 cm BELOW it. A level ray is inside the band for its whole length.

        That is not a quirk, it is the right answer: the lens is below the top
        of the tank, so whatever it sees looking level is by definition
        something the tank would hit. Measured through this function on the
        group 2 scene, distinct band-crossing rays per fold:

            tilt        0 deg     6 deg    20 deg
            lid 0.35    10 635    11 550    13 982
            lid 0.48    19 471    20 941    18 816

        Note the trend INVERTED. Under the old lid more tilt bought more band;
        now level buys the most and tilting spends rays on the floor. Nothing
        schedules the tilt off this - `gimbal.SCAN_TILT_DOWN_DEG` is derived
        from the LOW-class horizon at BAND_Z_MIN and is untouched - but a
        LEARNED aim will find it, and it is why a scripted sweep tuned under
        the old lid would now be aiming at the wrong thing.

        A ray depressed by theta still covers ground range

            (h - BAND_Z_MAX) / tan(theta)  to  (h - BAND_Z_MIN) / tan(theta)

        wherever the lens is ABOVE the lid; with the lens below it the near
        end is simply the lens itself and the far end is where the ray falls
        past BAND_Z_MIN. Either way the reach is a function of GIMBAL TILT.
        That is a real property of a camera mounted above the band, it is
        measured in `tests/test_camera_planner.py` group 2, and it is why the
        module reports `rays_cast` rather than assuming every pixel helps.

        THE BAND WINDOW IS TAKEN AGAINST LEVELLED z, NOT AGAINST THE FITTED
        FLOOR PLANE, and that is deliberate rather than an oversight. The pose
        contract already promises the floor at z = 0, and the fitted plane's
        residual offset is bounded by `CAM_FLOOR_BIAS_MAX_M` 5 mm against a
        280 mm band, so carrying the plane into the interval arithmetic would
        move each end by under 2% and cost a per-ray plane evaluation. The
        HEIGHT tests in `observe` do use the fitted plane, because there the
        same 5 mm is a sixth of the whole ground clearance.
        """
        res = self.world.res
        step = MARCH_STEP_FRAC * res
        lz = float(t_cam[2])
        nl = nlx * nly
        counts = np.zeros(nl, dtype=np.int64)
        n_used = 0

        d = p - np.asarray(t_cam, dtype=np.float64)[None, :]
        length = np.maximum(slant, 1e-9)
        dz = d[:, 2]

        # Where the ray is inside the band, as a fraction of its own length.
        with np.errstate(divide="ignore", invalid="ignore"):
            s_hi = (BAND_Z_MAX - lz) / dz
            s_lo = (BAND_Z_MIN - lz) / dz
        s_enter = np.minimum(s_hi, s_lo)
        s_exit = np.maximum(s_hi, s_lo)
        flat = np.abs(dz) < 1e-9
        if flat.any():
            # A ray at constant height is either wholly in the band or wholly
            # out of it. Written out rather than left to the divide, so a
            # camera lowered into the band (REALSENSE_PLAN 18.3 wants 0.50 m,
            # which is still above it) does not silently produce inf.
            inband = (BAND_Z_MIN <= lz <= BAND_Z_MAX)
            s_enter = np.where(flat, 0.0 if inband else np.inf, s_enter)
            s_exit = np.where(flat, 1.0 if inband else -np.inf, s_exit)

        marg = clear_margin_m(slant, res, self.sigma_scale)
        s_stop = 1.0 - marg / length
        # The horizon, in the same parameter: ground range grows linearly in s
        # because the ray is straight, so s * t_end is the ground range at s.
        with np.errstate(divide="ignore", invalid="ignore"):
            s_horizon = np.where(t_ground > 1e-9,
                                 self.max_range_m / np.maximum(t_ground, 1e-9),
                                 np.inf)

        s0 = np.maximum(s_enter, 0.0)
        s1 = np.minimum(np.minimum(s_exit, s_stop), np.minimum(s_horizon, 1.0))
        live = np.isfinite(s0) & np.isfinite(s1) & (s1 > s0)
        if not live.any():
            return counts, 0

        idx = np.nonzero(live)[0]
        n_used = int(idx.size)
        # Steps are bounded by the horizon, not by the data: the walked
        # segment is at most `max_range_m` of ground range, so this cannot
        # grow with a bad endpoint.
        n_max = int(math.ceil(self.max_range_m / step)) + 1

        for c0 in range(0, idx.size, MARCH_CHUNK_RAYS):
            sel = idx[c0:c0 + MARCH_CHUNK_RAYS]
            a = s0[sel][:, None]
            b = s1[sel][:, None]
            ln = length[sel][:, None]
            # Sample CENTRES of half-cell steps along the ray.
            j = np.arange(n_max, dtype=np.float64)[None, :]
            s = a + (j + 0.5) * (step / ln)
            ok = s < b
            if not ok.any():
                continue
            ox = t_cam[0] + s * d[sel, 0][:, None]
            oy = t_cam[1] + s * d[sel, 1][:, None]
            cx = np.floor(ox / res).astype(np.int64) - lo_gx
            cy = np.floor(oy / res).astype(np.int64) - lo_gy
            ok &= (cx >= 0) & (cx < nlx) & (cy >= 0) & (cy < nly)
            flat_lin = cy * nlx + cx
            # ONE RAY, ONE VOTE PER CELL. Consecutive samples in the same cell
            # are the same ray still inside it, and a straight line cannot
            # leave a cell and come back, so dropping consecutive repeats
            # turns a sample count into a DISTINCT-RAY count exactly. That
            # matters: without it a near cell is crossed by 20 samples of one
            # ray and would pass a three-ray test on its own.
            first = np.ones(flat_lin.shape, dtype=bool)
            first[:, 1:] = flat_lin[:, 1:] != flat_lin[:, :-1]
            sel_lin = flat_lin[ok & first]
            if sel_lin.size:
                counts += np.bincount(sel_lin, minlength=nl)
        return counts, n_used

    # -- the vote -----------------------------------------------------------

    def _vote(self, obs: np.ndarray, lo_gx: int, lo_gy: int) -> int:
        """Fold a drivability mask into the plan map, TERM FOR TERM
        `world_map.integrate_grid`, with the occupied branch structurally
        absent because the camera never votes a cell up.

        `integrate_grid` does, for cells the rolling grid observed:

            observed |= o
            hits += HIT_INCREMENT   where  o &  occupied
            hits -= CLEAR_DECAY     where  o & ~occupied
            clip(hits, 0, HIT_MAX)

        Here `occupied` is identically False, so only the clear branch exists
        and the weight is `world_map.CLEAR_DECAY`, IMPORTED. Returns how many
        cells this fold took from OCCUPIED to not.

        ONE FRAME, ONE VOTE, and the alternative was considered and rejected.
        The LiDAR folds at about 10 Hz and this at PLAN_FOLD_HZ 5, so scaling
        by the cadence ratio would give the camera the same authority per
        SECOND. It is not done: `camera_channel.mark_camera` already sets the
        precedent ("one FRAME, one vote, whatever number of pixels landed in
        the cell"), and a slower sensor clearing more slowly is the honest and
        conservative reading of "the same evidence rules".
        """
        w = self.world
        res = w.res
        wox = int(round(w.origin[0] / res))
        woy = int(round(w.origin[1] / res))
        y0 = lo_gy - woy
        x0 = lo_gx - wox
        nly, nlx = obs.shape
        dst = (slice(y0, y0 + nly), slice(x0, x0 + nlx))

        was = w.hits[dst] >= WM.OCCUPIED_AT
        w.observed[dst] |= obs
        np.subtract(w.hits[dst], np.float32(WM.CLEAR_DECAY),
                    out=w.hits[dst], where=obs)
        np.clip(w.hits, 0.0, WM.HIT_MAX, out=w.hits)
        w.rev += 1
        now = w.hits[dst] >= WM.OCCUPIED_AT
        return int((was & ~now).sum())

    # -- reporting ----------------------------------------------------------

    def as_dict(self) -> Dict[str, float]:
        """What a drive log should record as a `camplan` event."""
        out = self.last.as_dict()
        out.update({
            "folds": self.folds,
            "refused": self.refused,
            "sigma_scale": self.sigma_scale,
            "stride": self.stride,
            "ground_clearance_mm": GROUND_CLEARANCE_M * 1000.0,
            "scans_to_open": scans_to_open(),
            "cross_reach_floor_m": crossable_range_m(0.0, self.sigma_scale),
            "cross_reach_20mm_m": crossable_range_m(0.020, self.sigma_scale),
        })
        return out


__all__ = [
    "CameraPlanner", "PlanVote",
    "GROUND_CLEARANCE_M", "PLAN_FOLD_HZ",
    "CLEAR_MIN_RAYS", "CROSS_MIN_POINTS", "CLEAR_MARGIN_SIGMA_K",
    "HAZARD_RANGE_M", "MARCH_HORIZON_M",
    "MARCH_STEP_FRAC", "MARCH_CHUNK_RAYS", "DEFAULT_STRIDE",
    "scans_to_open", "seconds_to_open", "clear_margin_m",
    "crossable_range_m",
]


def _table() -> int:
    """`python3 camera_planner.py` prints the numbers this module rests on."""
    print(__doc__.strip().splitlines()[0])
    print(f"\nthe vote, from world_map: HIT_MAX {WM.HIT_MAX}, "
          f"OCCUPIED_AT {WM.OCCUPIED_AT}, CLEAR_DECAY {WM.CLEAR_DECAY}")
    print(f"  a SATURATED phantom opens in {scans_to_open()} folds "
          f"= {seconds_to_open():.2f} s at {PLAN_FOLD_HZ:.1f} Hz")
    print(f"  a just-confirmed cell ({WM.OCCUPIED_AT}) opens in "
          f"{scans_to_open(WM.OCCUPIED_AT)} folds")
    print("\nend-of-ray margin (a REAL wall survives because of this)")
    print("  slant m   " + "".join(f"{v:8.2f}" for v in (0.5, 1.0, 2.0, 3.0)))
    print("  margin m  " + "".join(
        f"{float(clear_margin_m(v)):8.3f}" for v in (0.5, 1.0, 2.0, 3.0)))
    print(f"\ncrossability, clearance {GROUND_CLEARANCE_M * 1000:.0f} mm, "
          f"floor blind disc {CC.FLOOR_BLIND_DISC_M:.3f} m")
    print("  top mm    " + "".join(
        f"{v:8.0f}" for v in (0, 10, 20, 21, 25, 33, 200)))
    print("  reach m   " + "".join(
        f"{crossable_range_m(v / 1000.0):8.2f}"
        for v in (0, 10, 20, 21, 25, 33, 200)))
    print(f"\nthe HAZARD veto runs inside {HAZARD_RANGE_M:.2f} m "
          f"= crossable_range_m(clearance / 2), the range at which a FLOOR "
          f"point could raise it")
    return 0


if __name__ == "__main__":
    raise SystemExit(_table())
