"""self_mask.py - which pixels and which points are the TANK ITSELF.

WHAT THIS IS FOR. The camera is 0.4064 m up and tilts down, so a large part
of every tilted frame is the robot. Measured from this module's own model at
the D455's colour intrinsics (`python3 self_mask.py`):

    tilt   0 deg     8.4% of the frame is tank, 19% of its rows
    tilt  15 deg    22.0%                        42%
    tilt  30 deg    35.6%                        63%
    tilt  45 deg    51.5%                        86%

Pranav asked for the camera to "tell the tank and other objects close to it
from each other". This is the half of that which needs no learning: the robot
knows exactly where its own body is, because the body is BOLTED TO THE
CAMERA. The self mask is a function of the mount and the two joint angles and
of nothing else - not the pose, not the map, not the scene - so it is
geometry, not perception, and it cannot be wrong about the room.

-- WHY IT IS NEEDED, GIVEN THAT NOTHING IS VISIBLY BROKEN TODAY -----------

It is not needed to stop the tank's paint reaching the map today, and that is
worth saying plainly, because the reason is an ACCIDENT and accidents move.

Every modelled body slant from the lens is 0.137 m (the near top corner of
the LiDAR box) to 0.462 m (a rear-bottom corner of the deck), measured off
this model rather than asserted. `colour_fusion.MIN_RANGE_M` is 0.52 m, so
today the whole body sits inside the range the D455 is not trusted at, comes
back invalid, and is refused as `no_depth`. The right answer for the wrong
reason.

The same accidental filter throws away REAL floor. At a camera height of
0.4064 m the D455's 0.52 m minimum is a blind disc 0.33 m in radius on the
ground (REALSENSE_PLAN 18.3), which is exactly the near field the tank needs
when it is boxed in and exactly what `stall_watch` reverses into.

So the mask does two things:

    it names the body CORRECTLY, as geometry, so an operator reading
    `self_body 4102  no_depth 3` knows the camera is looking at the tank and
    not that the depth stream has failed. Those two want completely
    different responses and today they are the same counter.

    it is what makes lowering the near cutoff SAFE, because the body stops
    being refused by an accident of range and starts being refused by name.

-- THE ASYMMETRY THAT SETS EVERY MODELLING CHOICE BELOW -------------------

UNDER-MASKING IS CAUGHT TWICE. OVER-MASKING IS CAUGHT BY NOTHING.

If the model is smaller than the real robot, a ray that hits the unmodelled
part still measures the body's own depth, which is nearer than any voxel
behind it, so `colour_fusion`'s occlusion test refuses it - and where the
depth is invalid the `no_depth` refusal catches it instead. Both are already
in the fuse and both are conservative.

If the model is BIGGER than the real robot, the mask silently deletes real
surface that the camera can genuinely see, and nothing downstream notices,
because a refused voxel simply keeps the height ramp. The strip immediately
over the nose is worth the most and is the easiest to lose: raising the
modelled body top from 0.19 m to 0.249 m moves the grazing ray from 47.5 to
38.4 degrees of depression, which costs the floor from 0.28 m to 0.42 m
ahead of the rotation centre.

So every uncertain dimension here is modelled TIGHT, and the only
deliberately conservative term is the dilation, which has a derivation and a
condition for going away.

-- THE ONE PLACE THIS MODEL IS LOOSE, NAMED SO IT CAN BE FIXED ------------

`BODY_TOP_M`. The height of the tank's own deck is in no constant in this
repo. What the repo has is the LiDAR SENSOR's height, 0.249 m, measured. The
sensor sits ON the body, so the deck is at or below that, and 0.249 is the
tightest number that is still provably an upper bound. TAPE THE DECK HEIGHT
AND THIS SHRINKS. It is the loosest number in this file and it costs near
floor, per the paragraph above.

-- WHAT THE MASK CANNOT KNOW ----------------------------------------------

There is no CAD in this repo, so the model is two boxes fitted to the numbers
that ARE here. It does not know about cables, the LiDAR's own harness,
brackets, antennas, tape, a payload strapped to the deck, or anything else
bolted on after the collision envelope was measured. Every one of those is
INSIDE the argument above rather than outside it: an unmodelled lump is an
under-mask, and an under-mask is caught by the depth test.

It also cannot know that the camera has been knocked. The mask is a rigid
function of `tank_camera_mount.json`, so a mount that has moved produces a
mask that is confidently in the wrong place - the same failure mode as every
other extrinsic on this robot (CLAUDE.md 12.2, 19.5b, 20.14), and the same
answer: measure it, do not assume it.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

# THE FRAME CHAIN IS NOT RE-DERIVED HERE. `colour_fusion.camera_to_odom` is
# the ONE definition of the pan -> tilt -> chassis order and of the
# body-to-optical permutation, and its sign conventions are already pinned by
# verify_fixlists section 29. A second transform in a second file is how a
# frame error survives a test suite (CLAUDE.md 11.3 defects 1, 3 and 4 were
# all frame errors, and 19.4 found four more in the tool written to hunt
# them). This module INVERTS that one.
#
# The import runs one way only. `colour_fusion` takes a prepared body as a
# parameter and never imports this file back, so the graph has no cycle and
# `colour_fusion` stays a leaf that loads on a machine with no camera.
import colour_fusion as CF

# The LiDAR sensor's measured height above the floor. IMPORTED, not typed:
# `floor_plane` is a leaf module (math, typing, numpy) that `cloud_map`
# already imports on this same path, so there is no new coupling and no new
# copy of a measured constant.
from floor_plane import LIDAR_HEIGHT_M

# Where the LiDAR sits along the tank's own axis, measured FROM THE ROTATION
# CENTRE by a 144-sample circle fit (CLAUDE.md 14.9). `sensor_fan` is the one
# definition of the sensor geometry (CLAUDE.md 13.2) and is a leaf module.
from sensor_fan import SENSOR_FORWARD_OFFSET_M

# ---------------------------------------------------------------------------
# THE CHASSIS BOX. MIRRORED, and pinned by verify_fixlists section 30.
# ---------------------------------------------------------------------------
#
# These four live in `sim/tank_spec_sim.py` and are already mirrored once, in
# `ray_extractor_v2.py`, for the reason given there: the sim package is not on
# the Jetson. This is the second mirror rather than an import FROM
# `ray_extractor_v2`, and the reason is the boundary the camera path keeps:
# `verify_fixlists` 29 asserts that `colour_fusion` imports nothing that
# steers, naming `ray_extractor` first. Reaching those constants through this
# module would drag the whole observation pipeline onto the camera thread and
# satisfy that check by indirection, which is worse than a mirror that is
# pinned equal on every run.
#
# THE TWO 0.3048s ARE DIFFERENT MEASUREMENTS THAT HAPPEN TO AGREE. One is a
# length and one is a height, both 12 inches, and conflating them would be
# invisible until the day one of them moves.
BODY_LENGTH_M = 0.2700          # S.BARE_BODY_LENGTH_M, the bare deck
BODY_WIDTH_M = 0.1905           # S.BARE_BODY_WIDTH_M
BODY_OFFSET_X_M = 0.021         # S.BODY_OFFSET_X_M, box centre ahead of (x, y)
ENVELOPE_LENGTH_M = 0.2921      # S.LENGTH_M, bare body PLUS the LiDAR nose
TOTAL_HEIGHT_M = 0.4572         # S.HEIGHT_M, floor to the top of the TANK
LIDAR_TOP_M = 0.3048            # floor to the top of the LiDAR, which is what
                                # the "lidar" box below actually models

# 30S.1's own warning came true on 2026-09-08: it said the two 0.3048s were a
# LENGTH and a HEIGHT agreeing by coincidence and that conflating them would
# be invisible "until the day one of them moves". The HEIGHT moved, to a
# taped 17 in, when the gimbal and the RealSense went on. ENVELOPE_LENGTH_M
# is unchanged.
#
# THE MASK DOES NOT YET MODEL THE CAMERA STACK, AND THIS IS THE HOLE.
# Everything between LIDAR_TOP_M and TOTAL_HEIGHT_M - the riser, the gimbal
# bracket and the RealSense housing - is 12.7 cm of the robot with no box
# around it. Where the camera can see any of that, those returns are folded
# into the room as obstacles that travel with the tank, which is exactly the
# phantom-cage shape of CLAUDE.md 20.20 arriving through the camera instead
# of the LiDAR.
#
# It is NOT padded blind, per the header's rule that every uncertain
# dimension is modelled tight: a box guessed too wide deletes real floor
# right where the near view is worth the most. Closing it needs one tape
# measurement of the stack's width and depth. Until then the hole is named
# here rather than covered, and `mask_stats` reports the gap.

# THE DECK. An upper bound, not a measurement. See the header: the LiDAR is
# bolted to the deck, so the deck is at or below the sensor's own origin.
BODY_TOP_M = LIDAR_HEIGHT_M     # 0.249. TAPE THIS AND THE MASK GETS TIGHTER.

# Derived box edges, chassis frame, +X forward, +Y left, +Z up, floor z = 0.
_X_BODY_FRONT = BODY_OFFSET_X_M + 0.5 * BODY_LENGTH_M        # +0.1025
_X_BODY_REAR = BODY_OFFSET_X_M - 0.5 * BODY_LENGTH_M         # -0.1675
_X_ENVELOPE_FRONT = BODY_OFFSET_X_M + 0.5 * ENVELOPE_LENGTH_M    # +0.1199
_Y_HALF = 0.5 * BODY_WIDTH_M                                 # 0.09525

# THE LIDAR ASSEMBLY, modelled as a box about the sensor origin.
#
# The collision envelope is 0.0348 m longer than the bare deck and
# `ray_extractor_v2` records what the difference is: "the LiDAR extension,
# which is up in the air". Its front face therefore IS the front of the
# assembly, and the assembly is modelled as reaching the same distance behind
# and to each side of the sensor origin as it reaches in front of it:
#
#     MAST_HALF_M = _X_ENVELOPE_FRONT - SENSOR_FORWARD_OFFSET_M = 0.0624 m
#
# so a 0.125 m box around a spinning sensor. Two things about it are
# provable from the constants: it reaches no further forward than the
# collision envelope, and it is narrower than the deck it is bolted to
# (0.0624 < 0.09525). Whether it is wider or narrower than the real assembly
# is NOT known here, because there is no CAD in this repo - and where it is
# narrower the depth test catches the difference, per the asymmetry note in
# the header. That is the whole reason the unknown was allowed to stay
# unknown rather than being padded.
MAST_HALF_M = _X_ENVELOPE_FRONT - SENSOR_FORWARD_OFFSET_M

# (name, lo, hi) in the chassis frame. Two axis-aligned boxes, which is what
# lets the ray test below be exact rather than a hull approximation.
BODY_BOXES: Tuple[Tuple[str, Tuple[float, float, float],
                        Tuple[float, float, float]], ...] = (
    ("chassis",
     (_X_BODY_REAR, -_Y_HALF, 0.0),
     (_X_BODY_FRONT, _Y_HALF, BODY_TOP_M)),
    ("lidar",
     (SENSOR_FORWARD_OFFSET_M - MAST_HALF_M, -MAST_HALF_M, BODY_TOP_M),
     (_X_ENVELOPE_FRONT, MAST_HALF_M, LIDAR_TOP_M)),
)

# ---------------------------------------------------------------------------
# THE TWO UNCALIBRATED ERRORS, AND WHAT WOULD DELETE EACH
# ---------------------------------------------------------------------------
#
# NEITHER OF THESE IS A SAFETY FUDGE. Each is the size of one KNOWN, MEASURED,
# UNCORRECTED error, and each is keyed to a missing term in
# `colour_fusion.CameraMount` rather than to anybody's nerves.
#
# -- 1. THE ROLL, APPLIED AS A ROTATION RATHER THAN AS A MARGIN -------------
#
# `measure_camera_tilt.py` measured the mount's ROLL at -3.76 deg (left side
# down, sd 0.03 over 10 frames) and `tank_camera_mount.json` records it in
# its notes, because `CameraMount` HAS NOWHERE TO PUT IT: it carries a pan
# zero and a tilt zero and no third angle, and `load_mount`'s docstring says
# so. So the model is rolled against the hardware by that much, in a
# direction the dataclass cannot express.
#
# THE MODEL IS THEREFORE EVALUATED AT THREE ROLLS - minus, zero, plus - AND
# THE ANSWERS UNIONED. A roll IS a rotation, so applying it as one costs
# nothing and over-masks nowhere. Covering it with a uniform metric margin
# instead would need 0.030 m (3.76 deg acting on a 0.46 m lever), and on a
# mast top that sits only 0.1016 m below the lens that margin is enormous in
# the only units that matter:
#
#     grazing ray over the LiDAR nose    depression   floor masked to
#     the model as built                   25.2 deg     0.77 m ahead
#     + 0.010 m metric margin              22.1 deg     0.90 m
#     + 0.030 m metric margin (the roll)   16.2 deg     1.51 m
#
# i.e. a margin big enough to cover the roll would refuse the near floor out
# to a metre and a half in front of the tank, to cover an error that moves
# the silhouette by a couple of centimetres SIDEWAYS.
#
# Three samples, not a continuum. Between them a point can escape the union
# only by grazing a corner within about 1.88 deg of roll, which is an
# UNDER-mask, and the header's asymmetry says an under-mask is caught twice
# by the depth test. That is why sampling is allowed to be coarse here and
# would not be if the error ran the other way.
#
# WHAT DELETES THIS: give `CameraMount` a roll and solve for it
# (REALSENSE_PLAN 2.1 wants a board at five or six pan/tilt pairs anyway),
# then set ROLL_UNMODELLED_DEG to the calibration RESIDUAL. Setting
# `calibrated: true` does NOT delete it and must not be read as doing so -
# the dataclass still cannot express roll, so a "calibrated" mount is rolled
# by exactly as much as an uncalibrated one.
ROLL_UNMODELLED_DEG = 3.76      # tank_camera_mount.json notes, measured
_ROLL_RAD = math.radians(ROLL_UNMODELLED_DEG)
_ROLL_SAMPLES = (-_ROLL_RAD, 0.0, _ROLL_RAD)

# -- 2. THE POSITION, WHICH IS A TAPE MEASUREMENT --------------------------
#
# The mount base is 16 in up and 8.5 in back from the front face
# (`measure_near_field.CAMERA_FROM_FACE_M`), read off a tape. A tape read to
# the nearest quarter inch is 0.00635 m and the base has two such axes, so
# 0.010 m covers both. It also absorbs the servo zero offsets' own scatter
# (tilt zero sd 0.03 deg, which is 0.2 mm at the mast and is not the term
# that matters).
#
# This is the ONLY metric dilation, it grows both boxes on every axis, and it
# costs 3.1 deg of grazing angle over the nose - the second row of the table
# above. It goes away when the base is SOLVED FOR rather than taped, which is
# the same calibration that deletes the roll term.
MOUNT_TAPE_M = 0.010
MASK_DILATE_M = MOUNT_TAPE_M

# How many prepared bodies to keep. A gimbal sweeping in 5 degree steps over
# 180 degrees is 37 poses, so 64 holds a whole sweep and a bolted camera uses
# exactly one entry forever.
_CACHE_MAX = 64
_CACHE: Dict[Tuple, "SelfBody"] = {}


def camera_pose_in_chassis(mount: "CF.CameraMount",
                           pan_left_deg: float = 0.0,
                           tilt_down_deg: float = 0.0
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """(R, t): the camera OPTICAL frame's pose in the CHASSIS frame.

    `R @ v_optical + t == v_chassis`, so `t` is the lens position measured
    from the rotation centre and `R @ [0, 0, 1]` is where it looks.

    THIS IS `colour_fusion.camera_to_odom` EVALUATED AT THE IDENTITY POSE,
    and that is not a trick: with `(x, y, yaw) = (0, 0, 0)` the odom frame IS
    the chassis frame, because `camera_to_odom` builds `r_chassis = _rot_z(0)`
    and adds `(0, 0, 0)`. Every sign, the pan-carries-tilt order and the
    body-to-optical permutation therefore come from that one function rather
    than from a second copy here.

    The body is BOLTED TO THE CAMERA, so this is the only transform the self
    mask needs: where the tank is and which way it faces cannot change what
    fraction of the frame is tank.
    """
    return CF.camera_to_odom((0.0, 0.0, 0.0), mount, pan_left_deg,
                             tilt_down_deg)


def _boxes_array() -> Tuple[np.ndarray, np.ndarray]:
    lo = np.array([b[1] for b in BODY_BOXES], dtype=np.float64)
    hi = np.array([b[2] for b in BODY_BOXES], dtype=np.float64)
    return lo, hi


def _corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(K * 8, 3) corners of K axis-aligned boxes."""
    out = []
    for k in range(lo.shape[0]):
        for i in range(8):
            out.append([hi[k, j] if (i >> j) & 1 else lo[k, j]
                        for j in range(3)])
    return np.array(out, dtype=np.float64)


def _roll_frames(r_ch_opt: np.ndarray) -> Tuple[np.ndarray, ...]:
    """The optical-to-chassis rotation at each sampled roll.

    A roll is a rotation in the CAMERA's own frame, so it multiplies on the
    RIGHT: if the hardware is rolled by `a` against the model, a true optical
    vector `v` satisfies `v_chassis = R @ Rz(a) @ v`. `CF._rot_z` is reused
    rather than copied - it is a rotation about the third axis and the third
    optical axis IS the optical axis. `session_to_colmap` reuses the same
    three helpers for the same reason: one definition of a rotation.
    """
    return tuple(r_ch_opt @ CF._rot_z(a) for a in _ROLL_SAMPLES)


def _slab(o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray,
          t_max: Optional[float]) -> np.ndarray:
    """Does the ray `o + t d`, `t` in [0, t_max], meet the box [lo, hi]?

    The textbook slab test. `d` is (..., 3) and is NOT normalised, so with
    `t_max = 1.0` this is a SEGMENT test from the lens to the point, and with
    `t_max = None` it is an infinite ray.

    A component of `d` that is exactly zero would give `0 * inf = nan` on the
    slab whose face the origin lies in. It is replaced by a signed tiny
    instead, which sends that slab's entries to plus or minus huge and
    reaches the same answer with no nan and no warning - the same reasoning
    `colour_fusion` gives for masking its own `inf - inf`.
    """
    dd = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0 = (lo - o) / dd
    t1 = (hi - o) / dd
    t_near = np.maximum(np.minimum(t0, t1), 0.0).max(axis=-1)
    t_far = np.maximum(t0, t1).min(axis=-1)
    hit = t_far >= t_near
    if t_max is not None:
        hit &= np.minimum(t0, t1).max(axis=-1) <= t_max
    return hit


class SelfBody:
    """The tank's own volume, prepared for one mount and one joint pose.

    Build it once and reuse it: nothing in it depends on where the tank is,
    so a bolted camera needs exactly one of these for the life of a drive.

    THE TWO QUESTIONS IT ANSWERS ARE DIFFERENT AND ARE NOT INTERCHANGEABLE.

        blocks(p)     is the tank's own body ON THE LINE OF SIGHT to p, or is
                      p inside it? This is the one the fuse wants: a voxel
                      behind the robot's own nose must not be given the
                      nose's colour.
        contains(p)   is p itself inside the body volume? This is the one an
                      offline pass wants when it is deleting the tank from a
                      recorded point cloud.

    A point two metres away, straight through the mast, is `blocks` and is
    not `contains`. Reading one for the other is the kind of mistake that
    looks right in every screenshot.

    Every predicate is the UNION over `_ROLL_SAMPLES`, so all three answer
    the same question about the same uncertain mount.
    """

    def __init__(self, mount: "CF.CameraMount",
                 pan_left_deg: float = 0.0,
                 tilt_down_deg: float = 0.0,
                 margin_m: Optional[float] = None):
        self.mount = mount
        # Off only for the test that proves the early reject changes nothing.
        self._cone_prefilter = True
        self.pan_left_deg = float(pan_left_deg)
        self.tilt_down_deg = float(tilt_down_deg)
        self.margin_m = (MASK_DILATE_M if margin_m is None
                         else float(margin_m))
        r, t = camera_pose_in_chassis(mount, pan_left_deg, tilt_down_deg)
        self.r_ch_opt = r                      # optical -> chassis, roll 0
        self.rolls = _roll_frames(r)           # optical -> chassis, per roll
        self.t_ch = t                          # lens, in the chassis frame
        lo, hi = _boxes_array()
        self.lo = lo - self.margin_m
        self.hi = hi + self.margin_m
        self._mask_cache: Dict[Tuple, np.ndarray] = {}
        # THE CONE THE BODY SUBTENDS FROM THE LENS, for an exact early
        # reject. A segment from the lens to p can only meet the body if some
        # point of the body lies along that direction, so a p whose direction
        # is outside the cone of directions to body points cannot possibly be
        # blocked. One dot product rejects it, against six slab tests.
        #
        # EXACT, not a heuristic: it is a superset of the slab answer, and
        # `test_self_mask` asserts the two agree point for point on a scene
        # with the filter forced off.
        v = np.concatenate([(_corners(self.lo, self.hi) - self.t_ch[None, :])
                            @ r for r in self.rolls])
        n = np.linalg.norm(v, axis=1)
        v = v[n > 1e-9] / n[n > 1e-9][:, None]
        axis = v.mean(axis=0)
        na = float(np.linalg.norm(axis))
        self._cone_axis = axis / na if na > 1e-9 else np.array([0.0, 0.0, 1.0])
        self._cone_cos = float((v @ self._cone_axis).min())
        # A lens INSIDE the dilated body would mask the entire frame, which
        # is a true statement about a nonsense mount and worth being able to
        # say out loud rather than rendering as a black image.
        self.lens_inside = bool(np.all((self.t_ch >= self.lo)
                                       & (self.t_ch <= self.hi), axis=1).any())

    # -- the two tests -----------------------------------------------------

    def blocks(self, points_optical: np.ndarray) -> np.ndarray:
        """(N,) bool: the body is on the line of sight, or is the point.

        `points_optical` is (N, 3) in the CAMERA OPTICAL frame, which is what
        `colour_fusion.fuse_frame` already has in hand as `p_cam`.
        """
        p = np.asarray(points_optical, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("points must be (N, 3) in the optical frame")
        if p.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        hit = np.zeros(p.shape[0], dtype=bool)
        # The cone reject. Skipped when the lens is inside the body, where
        # the cone is the whole sphere and the test is a no-op anyway.
        if self._cone_prefilter and not self.lens_inside:
            n = np.linalg.norm(p, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                near = np.where(n > 1e-12, (p @ self._cone_axis) / n, -1.0)
            maybe = near >= self._cone_cos - 1e-12
            if not maybe.any():
                return hit
            sub = p[maybe]
        else:
            maybe, sub = None, p
        out = np.zeros(sub.shape[0], dtype=bool)
        for r in self.rolls:
            d = sub @ r.T                               # t = 1 at the point
            for k in range(self.lo.shape[0]):
                out |= _slab(self.t_ch, d, self.lo[k], self.hi[k], 1.0)
        if maybe is None:
            return out
        hit[maybe] = out
        return hit

    def contains(self, points_optical: np.ndarray) -> np.ndarray:
        """(N,) bool: the point is INSIDE the body volume."""
        p = np.asarray(points_optical, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("points must be (N, 3) in the optical frame")
        if p.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        inside = np.zeros(p.shape[0], dtype=bool)
        for r in self.rolls:
            q = p @ r.T + self.t_ch[None, :]            # optical -> chassis
            for k in range(self.lo.shape[0]):
                inside |= np.all((q >= self.lo[k]) & (q <= self.hi[k]), axis=1)
        return inside

    def corners_optical(self) -> np.ndarray:
        """(K * 8, 3) corners of the DILATED boxes, in the optical frame.

        At roll zero. The rolled copies are the same corners turned about the
        optical axis, so a caller wanting an extent gets it from these.
        """
        return (_corners(self.lo, self.hi) - self.t_ch[None, :]) @ self.r_ch_opt

    # -- the image ---------------------------------------------------------

    def pixel_mask(self, intr: "CF.Intrinsics",
                   shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """(H, W) bool: True where the frame is looking at the tank.

        One exact ray-box test per pixel rather than a projected hull. The
        body straddles the plane z = 0 in the optical frame at large tilt
        angles - part of the deck is behind the lens - and a convex hull of
        projected corners is silently wrong there, because a point behind the
        camera projects to a plausible position in front of it. The ray test
        has no such case: `t < 0` is simply not a hit.

        THIS DOES NOT LOOK AT THE DEPTH IMAGE, and that is the property worth
        protecting. A mask that consulted the depth would be a segmentation,
        with everything a segmentation can get wrong; this one is the mount
        geometry and nothing else, so it says the same thing about a frame of
        a bright room and a frame of the inside of a lens cap.

        `shape` is a GUARD, not a resize. A mask computed at one resolution
        and applied at another is misaligned by a factor with no error
        anywhere, so the caller states the shape it is about to index with
        and a mismatch raises. `colour_fusion.fuse_frame` refuses the same
        mismatch between its frame and its intrinsics for the same reason.
        """
        want = (int(intr.height), int(intr.width))
        if shape is not None and tuple(int(s) for s in shape) != want:
            raise ValueError(f"mask shape {tuple(shape)} does not match the "
                             f"intrinsics {want}; a mask computed at one "
                             "resolution cannot be applied at another")
        key = (intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy)
        got = self._mask_cache.get(key)
        if got is not None:
            return got
        h, w = want
        f32 = np.float32
        u = (np.arange(w, dtype=f32) - f32(intr.ppx)) / f32(intr.fx)
        v = (np.arange(h, dtype=f32) - f32(intr.ppy)) / f32(intr.fy)
        d_opt = np.empty((h, w, 3), dtype=f32)
        d_opt[..., 0] = u[None, :]
        d_opt[..., 1] = v[:, None]
        d_opt[..., 2] = 1.0
        # float32 for the grid: a 1280x800 frame is 12 MB a copy in float32
        # and 25 MB in float64, and the slab test needs several. Metre-scale
        # geometry in float32 resolves to about 60 nm, nine orders inside the
        # 0.02 m tolerances this feeds.
        o = self.t_ch.astype(f32)
        mask = np.zeros((h, w), dtype=bool)
        for r in self.rolls:
            d_ch = d_opt @ r.T.astype(f32)
            for k in range(self.lo.shape[0]):
                mask |= _slab(o, d_ch, self.lo[k].astype(f32),
                              self.hi[k].astype(f32), None)
        if len(self._mask_cache) < 8:
            self._mask_cache[key] = mask
        return mask

    def fraction(self, intr: "CF.Intrinsics") -> float:
        """Share of the frame that is tank. For the bench table and the log."""
        return float(self.pixel_mask(intr).mean())

    def as_dict(self) -> Dict[str, float]:
        """What a drive log or a session should record about the mask.

        A log that cannot say which contract it ran under is how the low
        channel survived two weeks (CLAUDE.md 17.3, 22.7).
        """
        return {"pan_left_deg": self.pan_left_deg,
                "tilt_down_deg": self.tilt_down_deg,
                "margin_m": round(self.margin_m, 5),
                "body_top_m": BODY_TOP_M,
                "roll_unmodelled_deg": ROLL_UNMODELLED_DEG}


def self_body(mount: "CF.CameraMount",
              pan_left_deg: float = 0.0,
              tilt_down_deg: float = 0.0,
              margin_m: Optional[float] = None) -> SelfBody:
    """A cached `SelfBody`. Cheap to call every frame.

    The angles are rounded into the key at a thousandth of a degree, which is
    far finer than any servo this gimbal will carry and coarse enough that a
    float arriving from a servo report cannot make the cache miss forever.
    """
    key = (mount, round(float(pan_left_deg), 3), round(float(tilt_down_deg), 3),
           None if margin_m is None else round(float(margin_m), 6))
    got = _CACHE.get(key)
    if got is None:
        got = SelfBody(mount, pan_left_deg, tilt_down_deg, margin_m)
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = got
    return got


# -- the three functions the rest of the tree calls -------------------------

def body_points_in_camera(mount: "CF.CameraMount",
                          pan_left_deg: float = 0.0,
                          tilt_down_deg: float = 0.0) -> np.ndarray:
    """(16, 3) corners of the dilated body model, in the OPTICAL frame.

    The corners rather than a filled volume, because that is what a caller
    wants for an extent, a projection or a debug overlay, and because the two
    predicates below answer containment exactly rather than by sampling.
    """
    return self_body(mount, pan_left_deg, tilt_down_deg).corners_optical()


def self_pixel_mask(intr: "CF.Intrinsics",
                    mount: "CF.CameraMount",
                    pan_left_deg: float = 0.0,
                    tilt_down_deg: float = 0.0,
                    shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """(H, W) bool: which pixels of this frame are the tank itself."""
    return self_body(mount, pan_left_deg, tilt_down_deg).pixel_mask(intr, shape)


def is_self(points_camera: np.ndarray,
            mount: "CF.CameraMount",
            pan_left_deg: float = 0.0,
            tilt_down_deg: float = 0.0) -> np.ndarray:
    """(N,) bool: which points, in the OPTICAL frame, are inside the tank.

    Point in oriented box, exactly. Use `SelfBody.blocks` instead when the
    question is "may the camera speak for this point", because the body being
    IN THE WAY refuses a voxel just as firmly as the body BEING the voxel.
    """
    return self_body(mount, pan_left_deg,
                     tilt_down_deg).contains(points_camera)


# ---------------------------------------------------------------------------
# THE NEAR FIELD, AND WHAT WOULD LET IT COME DOWN
# ---------------------------------------------------------------------------
#
# BOTH CONDITIONS ARE NOW MET AND `colour_fusion.MIN_RANGE_M` HAS MOVED,
# 0.52 -> 0.35, on 2026-09-07. This module met the first when it was written;
# `measure_near_field.py` met the second when it was finally run. The two
# reasons are kept below because the SHAPE of the argument is what a future
# session needs, not the conclusion.
#
#   the reason this module removes    the body was being refused by an
#                                     accident of range, so lowering the
#                                     cutoff would have started feeding the
#                                     tank's own paint into the occlusion
#                                     test. It is now refused by name.
#
#   the reason it does NOT remove     0.52 m is the D455 SPEC figure, and a
#                                     spec sheet is not a measurement. Below
#                                     the real minimum the stereo does not
#                                     merely stop, it returns WRONG depth,
#                                     and wrong depth passing an occlusion
#                                     test is a wrongly coloured room rather
#                                     than an uncoloured one.
#
# WHAT SETTLED IT: `measure_near_field.py`, run 2026-09-07, rear bumper into
# a flat wall at two tilts. The table is beside `colour_fusion.MIN_RANGE_M`.
# Nothing is ever returned below 0.330 m (n = 10, sd 0.0014, both tilts).
#
# THE CRITERION THIS BLOCK ASKED FOR, AND WHY THE ANSWER DEPARTS FROM IT.
# It asked for "the shortest range at which that fraction is still near one
# AND the centre reading still agrees with the tape", which reads 0.43 m: the
# valid fraction is at its scene baseline of 79% there and has halved to 55%
# by 0.334 m. 0.35 was taken instead, deliberately:
#
#   the criterion exists to catch WRONG DEPTH - this block says so above, and
#   wrong depth passing an occlusion test is a wrongly coloured room. What the
#   measurement shows degrading near the limit is COVERAGE, not ACCURACY: the
#   centre reading at 0.334 m carries the same constant 0.049 m residual as
#   the reading at 1.553 m, so the surviving depth is exactly as good. Wrong
#   depth appears only once the frame COLLAPSES below about 20% valid, where
#   two readings came back long by ~9 cm, and that is under 0.30 m.
#
#   the cost of the stricter number is not near-field REACH - at every tilt
#   the firmware allows, the frame's bottom edge is further out than either
#   blind disc, so 0.35 and 0.43 reach identically. It is the LOW CLASS: at
#   0.43 a 5 cm obstacle at the bottom of the frame is refused and at 0.35 it
#   is seen, and the low class is the entire reason the camera is in the
#   driving loop (it refills the 63 dims section 22 turned off).
#
# TO REVERSE THIS, set 0.43 in colour_fusion and let the mirrors follow. The
# argument above is the thing to disagree with, not the number.
NEAR_FIELD_GATE = ("measured 2026-09-07: nothing returned below 0.330 m, "
                   "frame half alive at 0.334 m, full at 0.430 m. "
                   "colour_fusion.MIN_RANGE_M is 0.35")


def _table() -> int:
    """Print the masked fraction against tilt. `python3 self_mask.py`.

    The intrinsics are the D455's COLOUR stream at 1280x800, which is what a
    directly attached camera runs (camera_client.LocalCamera) and what the
    depth is aligned to. fx is the 643.5 that comment records as measured
    from the device; fy follows from the 63.9 degree vertical field of view
    it reports at that resolution, and the two agree to 0.3%, which is the
    check that the pair is not a typo.
    """
    intr = CF.Intrinsics(width=1280, height=800, fx=643.5, fy=643.5,
                         ppx=639.5, ppy=399.5)
    mount = CF.CameraMount()
    print(f"self mask, D455 colour {intr.width}x{intr.height}, "
          f"lens {mount.base_z_m:.4f} m up and {-mount.base_x_m:.4f} m "
          f"behind the rotation centre")
    print(f"body model: deck {BODY_LENGTH_M:.4f} x {BODY_WIDTH_M:.4f} x "
          f"{BODY_TOP_M:.4f} m, lidar box {2 * MAST_HALF_M:.4f} m wide to "
          f"{LIDAR_TOP_M:.4f} m")
    print(f"UNMODELLED: {TOTAL_HEIGHT_M - LIDAR_TOP_M:.4f} m of camera stack "
          f"between {LIDAR_TOP_M:.4f} and {TOTAL_HEIGHT_M:.4f} m has no box")
    print(f"\n{'tilt':>6}  {'margin':>8}  {'pixels':>8}  {'rows':>8}")
    for tilt in (0.0, 15.0, 30.0, 45.0):
        b = self_body(mount, 0.0, tilt)
        m = b.pixel_mask(intr)
        rows = float((m.any(axis=1)).mean())
        print(f"{tilt:>5.0f}d  {b.margin_m:>7.4f}m  {m.mean() * 100:>7.2f}%  "
              f"{rows * 100:>7.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(_table())
