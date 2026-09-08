"""colour_fusion.py - turn one RGB-D frame into colours for voxels that
already exist, and refuse to do anything else.

WHAT THIS IS FOR. `cloud_map.CloudMap` is the room the LiDAR built: geometry,
carved by contradiction, with a `colour()` call that has been waiting for a
camera since it was written. This is the thing that fills it. It takes a
depth frame, a colour frame, the camera's intrinsics and where the camera
was, and returns `(points, rgb)` in exactly the form `CloudMap.colour()`
takes.

THE BOUNDARY, AND IT IS THE SAME ONE THE REST OF THE STACK KEEPS.

    the LiDAR owns the GEOMETRY      metric, carved, 10 Hz, already trusted
    the camera owns the COLOUR ONLY  it may tint a voxel and may not create,
                                     move or delete one

`CloudMap.colour()` enforces the second half by discarding any sample that
lands where it has no voxel, so a camera that is wrong about where it is
looking produces a wrongly coloured room and never an invented one. Nothing
here weakens that: this module only ever chooses WHICH existing voxels a
frame is allowed to speak for.

NOTHING HERE STEERS ANYTHING and nothing here runs on the control thread.
REALSENSE_PLAN.md section 0 and CLAUDE.md 21.4 are the same lesson from two
directions, and the camera is on a different machine now (REALSENSE_PLAN
16.1) so physics enforces it rather than discipline.

-- THE FRAME CHAIN, WHICH IS WHERE THIS WILL SILENTLY BREAK ----------------

Four of this project's ten silent killers were frame errors (CLAUDE.md 11.3
defects 1, 3 and 4, and 19.4). REALSENSE_PLAN 2.1 writes the chain out:

    camera optical -> camera body -> TILT -> PAN -> gimbal base
                   -> chassis (rotation centre) -> odom (LEVELLED, floor z=0)

and this file implements it in that order, once, in `camera_to_odom()`.

THE THREE CONVENTIONS, NAMED RATHER THAN ASSUMED:

  robot / odom      +X forward, +Y left, +Z up. Floor at z = 0 because
                    floor_plane.py fits it every scan. `(x, y, yaw)` is the
                    CHASSIS ROTATION CENTRE, which is what control_node_v3
                    carries and what cloud_map._sensor_origin adds the LiDAR
                    offset to. FAST-LIO publishes the SENSOR pose and the
                    node has already subtracted the offset by the time a pose
                    reaches here. 19.4 defect 1 added it instead, in a tool
                    written to hunt exactly this bug.

  camera optical    +X right, +Y down, +Z forward. This is the OpenCV and
                    librealsense convention and the intrinsics are only valid
                    in it. The permutation between the two is `_R_OPT_BODY`
                    and it is written once.

  the two joints    `pan_left_deg` and `tilt_down_deg`. THE SIGN IS IN THE
                    NAME on purpose. `box_inspect.GimbalSpec` documents tilt
                    with "looking DOWN is negative" while
                    `measure_near_field.py` prompts for "tilt below
                    horizontal" as a positive number, so the repo already
                    holds both conventions and a bare `tilt_deg` here would
                    be a coin flip. A caller cannot pass `tilt_down_deg` and
                    mean up.

> CLAUDE.md 14.1: a unit-circle assertion does not test a FRAME. The tests
> for this module assert DIRECTIONS - that panning left moves the field of
> view to the tank's left, that tilting down moves the centre ray's ground
> intersection nearer - and never merely that a matrix is orthonormal.

-- WHY THE OCCLUSION TEST IS NOT OPTIONAL ---------------------------------

REALSENSE_PLAN 3.2 step 3, and it is the single biggest source of ugly
artifacts in every system of this shape. The LiDAR sits at 0.255 m and the
camera rides above it, so the two viewpoints genuinely differ: a voxel on the
wall BEHIND a box projects into the same pixel as the box's front face, and
without the test the wall is painted with the box's colour. That does not
look like a small error, it looks like the room is made of stripes.

The test is: compare the voxel's range in the camera frame against what the
DEPTH camera measured at that pixel. Four outcomes and only one of them
colours:

    depth agrees with the voxel        COLOUR IT. The camera is looking at
                                       this surface.
    depth is NEARER than the voxel     occluded. Something is in the way.
    depth is FURTHER than the voxel    the camera sees THROUGH where the
                                       LiDAR says there is surface. Colouring
                                       would paint the far wall onto a near
                                       voxel, which is the same artifact from
                                       the other side. Refuse.
    depth is INVALID (0)               the test cannot be run, so it is not
                                       passed. Refuse.

The last two are the conservative direction and they are why a thin object
the stereo missed stays on the height ramp rather than wearing the colour of
whatever is behind it.

AND THERE IS A FIFTH OUTCOME, WHICH IS NOT A DEPTH OUTCOME AT ALL.

    the TANK'S OWN BODY is on this    refuse, and count it as `self_body`.
    line of sight (`self_mask.py`)

The camera is 0.4064 m up and tilts down, so a third of a 30 degree frame is
robot (`python3 self_mask.py` prints the table). That is geometry - the body
is bolted to the camera - and it is deliberately NOT folded into `no_depth`
or `occluded`, because an operator debugging a room that will not colour has
to be able to tell "the camera is looking at the tank" from "the depth
stream has failed", and those want completely different responses.

The body USED to be refused by accident: every modelled body slant is 0.137
to 0.462 m and `MIN_RANGE_M` was 0.52 m, so it came back invalid. That
accident is gone. `MIN_RANGE_M` is now the MEASURED 0.35 m (2026-09-07), so
body surfaces from 0.35 to 0.462 m return valid depth and the mask is the ONLY
thing refusing them. It is not optional any more: `fuse` still accepts
`self_body=None`, `stats.self_mask_on` still records which it was, and the
live path in `camera_client` passes a mask at both call sites. A caller that
passes None now feeds the tank's own paint into the occlusion test.

AND THE DEPTH IS MIN-FILTERED FIRST. A single pixel is a hole or a spike often
enough to matter, and near a silhouette the pixel a voxel projects into can
belong to the foreground while the voxel belongs to the background. Taking
the MINIMUM over a small patch makes the occlusion test conservative in the
same direction as everything else here: if anything in the neighbourhood is
nearer, treat the voxel as hidden. `cloud_map._min_filter` does the same job
for the carve, on an (azimuth, elevation) image where one axis WRAPS; a
pinhole image wraps on neither axis, so this is a separate function rather
than a shared one that would have to carry a flag.

AND VOXELS AT A DEPTH EDGE ARE REFUSED OUTRIGHT. `EDGE_JUMP_SCALE` compares
the patch's max against its min: where they disagree by more than the
tolerance the patch straddles a silhouette, the colour pixel cannot be
attributed to either side, and one pixel of misalignment paints a box's
colour onto the floor beside it. This costs a one-voxel rim around every
object and buys the whole class of fringe artifact.

-- WHAT THIS MODULE DOES NOT DO -------------------------------------------

  it does not decode JPEG or zstd            camera_link.py
  it does not talk to a camera or a socket   pi_camera_node.py, camera_client.py
  it does not know the extrinsics are right  calibrate them (REALSENSE 2.1),
                                             and see `CameraMount` for what
                                             the defaults actually are
"""

from __future__ import annotations

import json
import os
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# -- how far the camera is trusted -----------------------------------------

# The D455's minimum depth, the range under which the two lenses see views too
# different to match. MEASURED ON THE TANK, 2026-09-07, by backing the REAR
# bumper into a flat wall at two tilts (`measure_near_field.py`, run at last).
# The 0.52 m every file carried was the SPEC figure and it is out by 37%:
#
#   near-1% depth, every row where the wall was inside the limit, BOTH runs
#     0.328 0.332 0.330 0.332 0.330 0.329 0.329 0.329 0.329 0.332
#     n = 10, mean 0.3300, sd 0.0014.  Nothing is EVER returned below 0.33,
#     however close the wall is pushed, at either tilt.
#   last frame still half alive   centre 0.334 at 55% valid  (tilt 0)
#                                 centre 0.354 at 48% valid  (tilt 25)
#   full frame                    centre 0.430 at 79% valid
#
# 0.35 rather than the 0.330 floor because 0.330 is the nearest value the
# camera will ever REPORT while 0.35 is where the frame stops being usable,
# and this constant gates whether the camera saw anything at all. ERRED FAR,
# the direction the rest of this file errs.
#
# ON THE ROBOT IT IS NOT A PER-RAY GATE, AND `camera_sim` MODELS IT AS ONE.
# On a flat wall every pixel is FURTHER from the lens than the centre is, so a
# gate at 0.33 cannot kill anything while the centre still reads 0.334 - yet
# the measured valid fraction went 79% -> 55% -> 3% across those three rows,
# and at the 3% row the frame corners were still at about 0.42 m. The real
# camera fails the WHOLE FRAME at once. The sim will keep returning frame
# edges the robot does not have, which is CLAUDE.md 22's direction of error.
# Recorded here rather than modelled, because modelling it is a change to the
# visibility path and this is a constant.
MIN_RANGE_M = 0.35

# Stereo error grows with the square of range while the LiDAR's does not, so
# past this the camera is guessing about geometry it is being asked to colour
# through the occlusion test. 6 m is where the D455's quoted 2% error and a
# 4 cm voxel stop being compatible: 2% of 6 m is 0.12 m, three voxels.
MAX_RANGE_M = 6.0

# -- the occlusion tolerance, derived ---------------------------------------
#
# A voxel and the depth pixel it projects into never agree exactly, and the
# budget is three things that add:
#
#   the voxel is a BOX, not a point       half-diagonal of a 4 cm voxel is
#                                         sqrt(3)/2 * 0.04 = 0.035 m
#   the depth camera's own error          D455 quotes under 2% of range
#   pose and extrinsic error              whatever calibration left behind
#
# So the tolerance is affine in range rather than constant. At 1 m it is
# 0.07 m and at 3 m it is 0.11 m. Too tight and a correctly seen wall is
# refused; too loose and a box stops occluding the wall a hand's width behind
# it. If a calibration is poor the BASE term is the one to raise, and raising
# it is honest about what it is buying.
DEPTH_TOL_BASE_M = 0.05
DEPTH_TOL_FRAC = 0.02

# A patch that straddles a silhouette cannot attribute its colour pixel to
# either side. Compared against the same affine tolerance the occlusion test
# uses, so one number governs "these two depths are the same surface"
# everywhere in this file.
EDGE_JUMP_SCALE = 1.0

# 3x3. One pixel each way is enough to swallow a dead pixel and a
# single-pixel silhouette error, and every extra ring erodes a real surface's
# usable area by a ring as well, because the edge test widens with it.
OCCLUSION_PATCH_R = 1

# Lens distortion is worst at the corners, the rolling shutter and the
# depth-to-colour alignment are both least reliable there, and a voxel that
# projects into the outermost few pixels is one small pose error away from
# projecting outside the image entirely. 8 px of an 848-wide frame is 0.9%.
EDGE_MARGIN_PX = 8

# The permutation between the robot's axes and the camera's, written once.
#
#   body +X forward -> optical +Z    forward
#   body +Y left    -> optical -X    so +X is RIGHT
#   body +Z up      -> optical -Y    so +Y is DOWN
#
# `_R_OPT_BODY @ v_body == v_optical`. Its transpose takes optical to body,
# and `camera_to_odom` uses the transpose because it is building the camera's
# pose IN the world rather than transforming a vector into the camera.
_R_OPT_BODY = np.array([[0.0, -1.0, 0.0],
                        [0.0, 0.0, -1.0],
                        [1.0, 0.0, 0.0]], dtype=np.float64)


@dataclass(frozen=True)
class Intrinsics:
    """A pinhole camera, in the COLOUR stream's own pixels.

    Depth is aligned to colour on the Pi (`rs.align(rs.stream.color)`, see
    pi5-jetson-link-plan section 6), so after alignment BOTH images share
    these intrinsics and a pixel means the same thing in both. That alignment
    is what makes this one dataclass enough instead of two plus an extrinsic
    between them.

    These come off the camera on every frame (`camera_link` puts them in the
    header) rather than being configured anywhere, so there is no startup
    ordering dependency and no second copy to go stale. A spec sheet is not a
    measurement here either: REALSENSE_PLAN 16.5 says confirm f_x against what
    the camera REPORTS, and this is that value arriving.

    Distortion is deliberately absent. The D455's colour stream is rectified
    by the SDK and reports zero coefficients; if a future camera reports real
    ones this is where they land, and `project()` is the one place that would
    have to change.
    """

    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float

    @classmethod
    def from_dict(cls, d: Dict) -> "Intrinsics":
        return cls(width=int(d["width"]), height=int(d["height"]),
                   fx=float(d["fx"]), fy=float(d["fy"]),
                   ppx=float(d["ppx"]), ppy=float(d["ppy"]))

    def as_dict(self) -> Dict:
        return {"width": self.width, "height": self.height,
                "fx": self.fx, "fy": self.fy,
                "ppx": self.ppx, "ppy": self.ppy}

    def project(self, p_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(u, v) pixel coordinates of (N, 3) points in the OPTICAL frame.

        The caller has already removed points with z <= 0; dividing by a
        negative z would fold everything behind the camera onto the image as
        a plausible-looking mirror of the room in front of it, which is the
        kind of wrong that renders beautifully.
        """
        z = p_cam[:, 2]
        return (self.fx * p_cam[:, 0] / z + self.ppx,
                self.fy * p_cam[:, 1] / z + self.ppy)


@dataclass(frozen=True)
class CameraMount:
    """Where the camera is bolted, relative to the CHASSIS ROTATION CENTRE.

    EVERY DEFAULT HERE IS A TAPE MEASUREMENT OR A PLACEHOLDER, AND NEITHER IS
    A CALIBRATION. REALSENSE_PLAN 2.1 is explicit about what is required:

        "Calibrate the extrinsics against the LiDAR, not against a tape. Put a
        board where both sensors see it and solve for the transform. Then
        repeat at five or six pan/tilt pairs to recover the joint axes and the
        servo zero offsets. ONE POSE GIVES A TRANSFORM THAT IS RIGHT AT THAT
        POSE AND WRONG EVERYWHERE ELSE, and it will look correct in the one
        photo you check."

    Until that is done the room will colour slightly wrong, in a way that is
    hard to see in a screenshot and obvious as a smear where two walls meet.
    That is a known and stated limitation, not a surprise waiting to happen.

    `base_z_m` 0.4064 is the measured camera height (16 in) recorded in
    `measure_near_field.py`, and REALSENSE_PLAN 18.3 is worth reading beside
    it: two independent physics arrive at 0.50 m as the height that makes the
    rear view work and 0.52 m as the height with no floor blind disc at all.
    If the camera is raised, THIS NUMBER MOVES and nothing else here does.

    `base_x_m` is negative because the gimbal sits toward the REAR: the camera
    is 0.0889 m forward of the rear face of a 0.3048 m envelope, so it is
    0.3048/2 - 0.0889 = 0.0635 m BEHIND the middle of the box, and the
    rotation centre is itself 0.0325 m ahead of that middle
    (`S.BODY_OFFSET_X_M`, CLAUDE.md 14.9). Both numbers come from
    measurements already in the repo rather than from a new guess.
    """

    # Pan axis position in the chassis frame, at pan = tilt = 0.
    base_x_m: float = -0.0960          # 0.0635 behind the box middle + 0.0325
    base_y_m: float = 0.0
    base_z_m: float = 0.4064           # measure_near_field.CAMERA_HEIGHT_M

    # Lever arm from the pan axis to the lens, in the camera BODY frame
    # (+X forward, +Y left, +Z up) after both joints have been applied. This
    # is what makes the lens swing rather than spin in place, and it is the
    # "few cm that matters for COLOUR FUSION" box_inspect.GimbalSpec names and
    # leaves at zero. Left at zero here too, because a wrong lever arm is
    # worse than none: it moves the whole cloud with pan angle.
    lever_x_m: float = 0.0
    lever_y_m: float = 0.0
    lever_z_m: float = 0.0

    # Servo zero offsets, in the same sign convention as the commanded angles.
    # A gimbal's zero WILL drift (REALSENSE_PLAN 2.2: "a gimbal is a mount
    # with a motor in it"), and these are where the startup landmark check
    # writes its answer.
    pan_zero_deg: float = 0.0
    tilt_zero_deg: float = 0.0

    # A fixed camera - no gimbal connected yet - is this with both angles
    # pinned at zero. `calibrated` says which of the two situations a drive
    # log was taken in, because a log that cannot say what contract it ran
    # under is how the low channel survived two weeks (CLAUDE.md 17.3, 22.7).
    calibrated: bool = False

    @classmethod
    def from_dict(cls, d: Dict) -> "CameraMount":
        return cls(**{k: d[k] for k in d if k in cls.__dataclass_fields__})

    def as_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


MOUNT_PATH = "tank_camera_mount.json"


def load_mount(path: str = MOUNT_PATH) -> CameraMount:
    """The camera extrinsics, from the calibration file if there is one.

    Same shape as `sensor_geom.load_level_rotation` and its two neighbours,
    and for the same reason CLAUDE.md 11.6 gives: every calibration on this
    robot writes a JSON that the control node loads automatically, so there
    is nothing to copy by hand and nothing to forget to copy. Returns the
    TAPE defaults, and says so, when the file is absent - which is the state
    the whole colour pipeline is in until a calibration is actually solved
    (REALSENSE_PLAN 2.1).

    `calibrated` is read from the FILE rather than being set true by the act
    of loading one, because a hand-written file of tape numbers is still tape
    numbers and the launch banner keys its warning off this flag.

    UNKNOWN KEYS ARE REFUSED. A misspelled `base_z` silently ignored leaves
    the room colouring at the wrong height with a calibration file sitting
    there saying it was fixed, which is CLAUDE.md 18.1 exactly: a stale name
    is still a valid name.

    NOT MODELLED: ROLL. `CameraMount` carries a pan (yaw) and a tilt (pitch)
    zero and no third angle, so a camera bolted a couple of degrees off level
    about its own optical axis has nowhere to record it and the fit will push
    that error into the two angles it does have. At 3 m, 2 degrees of roll is
    3.5 cm at the frame edges, which is about one voxel. Add the term when a
    calibration residual shows it, not before.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            cal = json.load(f)
    except FileNotFoundError:
        print(f"[camera] no {path}, using TAPE extrinsics. The room will "
              f"colour slightly wrong - REALSENSE_PLAN 2.1.")
        return CameraMount()
    known = set(CameraMount.__dataclass_fields__)
    unknown = sorted(set(cal) - known - {"method", "measured", "notes",
                                         "residual_m", "frames"})
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}. Known keys are "
                         f"{sorted(known)}")
    m = CameraMount.from_dict(cal)
    print(f"[camera] extrinsics from {path}: "
          f"base ({m.base_x_m:+.4f}, {m.base_y_m:+.4f}, {m.base_z_m:.4f}) m, "
          f"pan zero {m.pan_zero_deg:+.2f} deg, tilt zero "
          f"{m.tilt_zero_deg:+.2f} deg, "
          f"{'CALIBRATED' if m.calibrated else 'NOT calibrated'}")
    return m


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def camera_to_odom(pose_xy_yaw: Tuple[float, float, float],
                   mount: CameraMount,
                   pan_left_deg: float = 0.0,
                   tilt_down_deg: float = 0.0
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """(R, t): the camera OPTICAL frame's pose in the levelled odom frame.

    `R @ v_optical + t == v_odom`, so the camera's centre is `t` and the
    direction it looks is `R @ [0, 0, 1]`.

    `pose_xy_yaw` is the CHASSIS ROTATION CENTRE, the same `(x, y, yaw)`
    control_node_v3 steers on, with the floor at z = 0.

    THE SIGNS ARE IN THE PARAMETER NAMES. `pan_left_deg` is CCW seen from
    above, the same sense as `yaw`, so a positive pan turns the camera toward
    the tank's left. `tilt_down_deg` is positive DOWNWARD, so a positive tilt
    lowers the view. `box_inspect.GimbalSpec` writes tilt the other way round
    and `measure_near_field.py` writes it this way; naming the direction is
    what stops a caller having to know which file it read last.

    The order is the mechanical order and it cannot be swapped: PAN carries
    TILT, so panning rotates the tilt axis with it, and applying tilt second
    in the world would tilt about a fixed axis instead of the one that moved.
    """
    x = float(pose_xy_yaw[0])
    y = float(pose_xy_yaw[1])
    yaw = float(pose_xy_yaw[2])
    pan = math.radians(pan_left_deg + mount.pan_zero_deg)
    # Down-positive becomes a rotation about the body's +Y axis by the
    # right-hand rule: +Y is LEFT, and a right-handed rotation about left
    # pitches the nose DOWN. So the sign is +tilt with no negation, and this
    # sentence is why there is no negation to be suspicious of.
    tilt = math.radians(tilt_down_deg + mount.tilt_zero_deg)

    r_chassis = _rot_z(yaw)
    r_body = r_chassis @ _rot_z(pan) @ _rot_y(tilt)
    lever = np.array([mount.lever_x_m, mount.lever_y_m, mount.lever_z_m])
    base = np.array([mount.base_x_m, mount.base_y_m, mount.base_z_m])
    t = np.array([x, y, 0.0]) + r_chassis @ base + r_body @ lever
    # BODY to OPTICAL is a fixed permutation, and `R` here maps OPTICAL
    # vectors into odom, so it is the transpose.
    return r_body @ _R_OPT_BODY.T, t


def _shift_min(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Running minimum over 2r+1 samples along one axis, edges CLAMPED."""
    m = a
    for d in range(1, r + 1):
        lo = np.full_like(m, np.inf)
        hi = np.full_like(m, np.inf)
        if axis == 0:
            lo[d:, :] = m[:-d, :]
            hi[:-d, :] = m[d:, :]
        else:
            lo[:, d:] = m[:, :-d]
            hi[:, :-d] = m[:, d:]
        m = np.minimum(np.minimum(m, lo), hi)
    return m


def _shift_max(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Running maximum over 2r+1 samples along one axis, edges CLAMPED."""
    m = a
    for d in range(1, r + 1):
        lo = np.full_like(m, -np.inf)
        hi = np.full_like(m, -np.inf)
        if axis == 0:
            lo[d:, :] = m[:-d, :]
            hi[:-d, :] = m[d:, :]
        else:
            lo[:, d:] = m[:, :-d]
            hi[:, :-d] = m[:, d:]
        m = np.maximum(np.maximum(m, lo), hi)
    return m


def min_max_filter(a: np.ndarray, r: int) -> Tuple[np.ndarray, np.ndarray]:
    """Separable (2r+1)-square min and max over a pinhole depth image.

    Both axes CLAMP. `cloud_map._min_filter` does the same job for the carve
    on an (azimuth, elevation) image where azimuth WRAPS, because that one is
    a full sphere and this one is a rectangle with edges. Sharing it would
    mean a wrap flag on a small function, and a wrapped pinhole image would
    let the left edge of the frame occlude the right.

    Separable because a box minimum is the minimum over rows of the minimum
    over columns: 4r shifted comparisons instead of (2r+1)^2.

    Invalid depth arrives as +inf in `a`, so it never wins a minimum and
    always wins a maximum. That is the correct asymmetry: an invalid pixel
    must not make a voxel look occluded, and it MUST make the patch look like
    a depth edge, because a patch with a hole in it cannot be attributed.
    """
    if r <= 0:
        return a, a
    lo = _shift_min(_shift_min(a, r, 0), r, 1)
    hi = _shift_max(_shift_max(a, r, 0), r, 1)
    return lo, hi


@dataclass
class FuseStats:
    """Where every voxel went.

    Printed by the bench tools and logged by the client, because "the room is
    not colouring" has half a dozen causes and they are only distinguishable
    by which of these counters is holding everything. A single "coloured N"
    would name none of them, and CLAUDE.md 26 is the record of a cloud that
    froze while every counter that could have said so was computed and thrown
    away.
    """

    considered: int = 0
    behind: int = 0            # z <= 0, or outside the range window
    off_image: int = 0         # projected outside the frame or its margin
    self_body: int = 0         # the TANK ITSELF is on this line of sight
    no_depth: int = 0          # depth invalid at that pixel, test impossible
    occluded: int = 0          # something nearer along the same ray
    see_through: int = 0       # depth further than the voxel: LiDAR-only surface
    depth_edge: int = 0        # the patch straddles a silhouette
    coloured: int = 0
    # WAS THE SELF MASK EVEN ON. A `self_body` of 0 means "no body in view"
    # when the mask is running and "nobody asked" when it is not, and those
    # read identically in a log - CLAUDE.md 26, where a cloud froze for
    # months and silence looked exactly like working. `as_dict` coerces it to
    # 0/1 on purpose so it survives the int-typed wire into the drive log,
    # which is the same lesson as `vsrc` (CLAUDE.md 17.3).
    self_mask_on: bool = False

    def as_dict(self) -> Dict[str, int]:
        return {k: int(getattr(self, k)) for k in self.__dataclass_fields__}

    def accounted(self) -> bool:
        """Every considered voxel landed in exactly one bucket.

        The counters telescope, so this is a real invariant and not a
        tautology: a fifth outcome that double-counted with `occluded` would
        break it, and so would one that quietly consumed voxels.
        """
        return self.considered == (self.behind + self.off_image
                                   + self.self_body + self.no_depth
                                   + self.occluded + self.see_through
                                   + self.depth_edge + self.coloured)


def _empty():
    """Fresh empty arrays, not a shared pair.

    A module-level constant would be handed to every caller that fuses an
    empty frame, and one caller mutating it in place would corrupt the next.
    Nothing in this repo does, today, which is exactly how that kind of bug
    gets introduced by the next edit.
    """
    return (np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.uint8))


def fuse_frame(points: np.ndarray,
               depth_m: np.ndarray,
               colour_bgr: np.ndarray,
               intr: Intrinsics,
               r_cam: np.ndarray,
               t_cam: np.ndarray,
               *,
               min_range_m: float = MIN_RANGE_M,
               max_range_m: float = MAX_RANGE_M,
               patch_r: int = OCCLUSION_PATCH_R,
               edge_margin_px: int = EDGE_MARGIN_PX,
               self_body=None,
               ) -> Tuple[np.ndarray, np.ndarray, FuseStats]:
    """One frame against one set of voxel centres.

    `points`      (N, 3) float, voxel centres in LEVELLED odom - exactly what
                  `CloudMap.points()` returns.
    `depth_m`     (H, W) float metres, ALIGNED TO COLOUR, 0 or non-finite for
                  no return.
    `colour_bgr`  (H, W, 3) uint8. BGR because that is what cv2 decodes a
                  JPEG into, and converting a whole frame to flip two channels
                  would be the most expensive line in the function; the two
                  are swapped on the handful of samples that survive instead.
    `r_cam`, `t_cam`  from `camera_to_odom`.

    `self_body`   a `self_mask.SelfBody`, or None to run without one. It is
                  PASSED IN rather than imported so this file stays a leaf:
                  `self_mask` has to import THIS module for the frame chain,
                  because there must be exactly one definition of it, so this
                  module cannot import it back. Anything with a
                  `blocks(points_optical) -> bool` will do.

                  With None the arithmetic is unchanged, bit for bit, and
                  `stats.self_mask_on` says which it was - a counter that
                  reads 0 because nobody asked and one that reads 0 because
                  no body was in view are the same number otherwise.

    Returns `(points_kept, rgb_uint8, stats)`, ready to hand straight to
    `CloudMap.colour()`.
    """
    st = FuseStats(self_mask_on=self_body is not None)
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
        return _empty()[0], _empty()[1], st
    d = np.asarray(depth_m, dtype=np.float32)
    c = np.asarray(colour_bgr)
    if d.ndim != 2 or c.ndim != 3 or c.shape[2] != 3:
        raise ValueError("depth must be (H, W) and colour (H, W, 3)")
    if d.shape != c.shape[:2]:
        raise ValueError(f"depth {d.shape} and colour {c.shape[:2]} must be "
                         "the same size; align them on the producer")
    if d.shape != (intr.height, intr.width):
        raise ValueError(f"frame {d.shape} does not match the intrinsics "
                         f"{(intr.height, intr.width)}")
    st.considered = int(p.shape[0])

    # -- into the camera, and out of the range window ------------------------
    # (p - t) @ R is R^T (p - t) row-wise, which is the odom-to-optical
    # direction. `r_cam` maps optical INTO odom, so its transpose is wanted
    # and a right-multiply by the un-transposed matrix is that transpose.
    p_cam = (p - t_cam[None, :]) @ r_cam
    z = p_cam[:, 2]
    live = (z > max(min_range_m, 1e-6)) & (z < max_range_m)
    st.behind = int((~live).sum())
    if not live.any():
        return _empty()[0], _empty()[1], st
    idx = np.flatnonzero(live)
    p_cam, z = p_cam[live], z[live]

    # -- onto the image ------------------------------------------------------
    u, v = intr.project(p_cam)
    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    m = int(edge_margin_px)
    on = ((ui >= m) & (ui < intr.width - m)
          & (vi >= m) & (vi < intr.height - m))
    st.off_image = int((~on).sum())
    if not on.any():
        return _empty()[0], _empty()[1], st
    idx, z, ui, vi = idx[on], z[on], ui[on], vi[on]
    p_cam = p_cam[on]

    # -- the FIFTH outcome: is that the tank itself --------------------------
    # Evaluated BEFORE the depth tests and subtracted from them, so a voxel
    # hidden by the robot's own nose is counted as `self_body` and not as
    # `occluded` or `no_depth`. That is the whole point of the counter: those
    # three have three different fixes, and the body one is not a fault at
    # all. It rides the same `keep` boolean and the same single pass; a
    # second pass over the frame would be a second place for the frame chain
    # to disagree with itself.
    #
    # It is geometric and does not read the depth image, so it says the same
    # thing about a bright room and a lens cap. `self_mask.py` argues why an
    # under-mask is safe here and an over-mask is not.
    if self_body is None:
        selfhit = np.zeros(idx.size, dtype=bool)
    else:
        selfhit = np.asarray(self_body.blocks(p_cam), dtype=bool)
        if selfhit.shape != (idx.size,):
            raise ValueError("self_body.blocks must return one bool per point")
    st.self_body = int(selfhit.sum())
    tested = ~selfhit

    # -- the occlusion test --------------------------------------------------
    # Invalid depth becomes +inf BEFORE the filters, so it loses every minimum
    # and wins every maximum. See `min_max_filter`.
    dd = np.where(np.isfinite(d) & (d > 0.0), d, np.inf).astype(np.float32)
    lo, hi = min_max_filter(dd, patch_r)
    near = lo[vi, ui]
    far = hi[vi, ui]

    tol = DEPTH_TOL_BASE_M + DEPTH_TOL_FRAC * z

    # A patch that is entirely invalid cannot be tested at all. It is counted
    # separately from an occlusion because "the camera returned no depth here"
    # and "something is in the way" are different faults with different fixes,
    # and a glossy floor or a dark surface produces the first in quantity.
    # `finite` is kept separate from `blind` because the masked subtraction
    # below must skip every non-finite `near`, INCLUDING the ones that are
    # not `blind` only because the self mask already claimed them. Folding
    # the two together brings back the `inf - inf` RuntimeWarning that the
    # comment beneath exists to prevent, on exactly the frames where the
    # camera is looking at the tank.
    finite = np.isfinite(near)
    blind = tested & ~finite
    st.no_depth = int(blind.sum())

    # Straddling a silhouette. `far` is +inf wherever any pixel of the patch
    # was invalid, so a hole counts as an edge, which is the conservative read.
    # The subtraction is masked rather than done everywhere: where the patch is
    # ENTIRELY invalid both ends are +inf and `inf - inf` is a NaN, which
    # compares False and reaches the right answer through `~blind` anyway. It
    # would also emit a RuntimeWarning on every frame, and a stream of warnings
    # that are known to be harmless is how the one that is not gets missed.
    gap = np.zeros_like(near)
    np.subtract(far, near, out=gap, where=finite)
    edge = tested & ~blind & (gap > EDGE_JUMP_SCALE * tol)
    st.depth_edge = int(edge.sum())

    ok = tested & ~blind & ~edge
    occluded = ok & (near < z - tol)
    through = ok & (near > z + tol)
    st.occluded = int(occluded.sum())
    st.see_through = int(through.sum())
    keep = ok & ~occluded & ~through
    if not keep.any():
        return _empty()[0], _empty()[1], st

    idx, ui, vi = idx[keep], ui[keep], vi[keep]
    rgb = c[vi, ui][:, ::-1].astype(np.uint8)       # BGR -> RGB, on survivors
    st.coloured = int(idx.size)
    return p[idx], rgb, st
