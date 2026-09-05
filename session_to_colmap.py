#!/usr/bin/env python3
"""session_to_colmap.py - a recorded camera session becomes a COLMAP model,
so a 3D Gaussian Splatting trainer can read it.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python session_to_colmap.py sessions/cam_2026-09-05_12-00-00 \\
        --out splat/room --cloud maps/room.cloud.npz

WHAT THIS IS FOR. `camera_session.py` writes the INPUTS a better
reconstruction would want rather than the output this robot managed
(CLAUDE.md 27.5). This is the first thing that reads them back. It does one
job: turn each recorded frame into a POSED image in the format every
splatting trainer already understands, and hand over a sparse point
initialisation taken from the LiDAR rather than from a structure-from-motion
pass that would have to rediscover geometry the robot already measured.

Nothing here runs on the robot, nothing here steers anything, and nothing
here is on any hot path. It is an offline tool over a directory of files.

-- THE POSE IS THE WHOLE JOB ----------------------------------------------

A splat fit is brutally sensitive to pose error. Two degrees of unmodelled
pitch smears surfaces into floaters and reads as the technique failing rather
than as the poses being wrong, which is exactly why `Pose6Buffer` exists and
why a session carries `pose6_levelled` at all.

`pose6_levelled` IS A MIXED PAIR and this is the single thing to understand
before touching this file. `camera_client._record` says it in full and
`control_node_v2._odom` is where it is built:

    the POSITION      is the levelled SENSOR's - FAST-LIO's own output with
                      the level rotation applied and nothing composed onto it
    the ORIENTATION   is the CHASSIS's - R M R.T, so the mount tilt is
                      removed from both sides

They are not two samples of the same thing hoped to have been taken
together; they are the same sample read two ways, so the plane components
agree with `pose_xy_yaw` BY CONSTRUCTION. This tool checks that agreement
anyway and prints the residual, because a check that costs nothing and can
only ever confirm what is already believed is the cheapest instrument there
is (CLAUDE.md 20.1).

-- THE YAW ALIGNMENT IS ALREADY IN THE QUATERNION, AND NOT IN THE LEVER ARM -

As of 2026-09-05 `control_node_v2._odom` stores `matrix_to_quat(Rz(yaw_off) @
Rc)`, so `pose6`'s orientation already carries the -5.33 deg LiDAR mount yaw
(CLAUDE.md 11.3 defect 4) and `yaw_from_matrix(R(quat)) == pose_xy_yaw[2]`
exactly. APPLYING IT AGAIN HERE WOULD ROTATE EVERY CAMERA POSE BY 5.33 DEG.
`meta.json`'s `yaw_align_applied_to_pose6` says which contract a session ran
under, and this file reads it rather than assuming, because sessions
recorded before that change exist and are still worth converting.

THE LEVER ARM IS A SEPARATE QUESTION AND THE ANSWER IS THE OTHER ONE.
`_odom`'s DRIVING path was deliberately left untouched by that fix, so it
still rotates the LiDAR offset by the UNCORRECTED yaw and only then publishes
`yaw + yaw_off`. So the reported rotation has to be recovered before the
offset is subtracted:

    r_report    = Rz(-yaw_offset) @ R(quat)     what FAST-LIO reported
    chassis_R   = R(quat)                       already corrected
    chassis_pos = pose6_xyz - r_report @ [fwd, left, 0]

MEASURED, driving the real `Ros2SourceV2._odom` over 300 samples at the
robot's own attitude (roll and pitch inside +-2.9 deg), worst disagreement
with the `pose_xy_yaw` in the same row:

    xyz - R(quat) @ off                      5.422 mm    what a reader
                                                         following `_record`'s
                                                         comment would do
    xyz - Rz(-yaw_off) @ R(quat) @ off       0.089 mm    this file
    xyz - Rz(yaw(R(quat)) - yaw_off) @ off   0.000 mm    `_odom` exactly

The remaining 0.089 mm is the arm swinging with roll and pitch, which the
6 DOF form models and `_odom`'s planar one does not. That is this file being
more correct rather than less, so the cross-check below compares the PLANAR
reconstruction against `pose_xy_yaw` - like for like, exact at any attitude -
while the pose that is actually written keeps the swing.

-- IT MUST REDUCE TO `colour_fusion.camera_to_odom`, EXACTLY ---------------

`camera_to_odom` is the composition the LIVE fusion has been validated on. It
takes `(x, y, yaw)` and assumes the chassis sits at z = 0 with no roll and no
pitch. This file's `camera_pose_6dof` is that same function with `Rz(yaw)`
replaced by a full rotation and `[x, y, 0]` by a full position - and it calls
`colour_fusion`'s own `_rot_z`, `_rot_y` and `_R_OPT_BODY` rather than
re-deriving them, so THERE IS STILL ONE DEFINITION of the mount chain and a
future edit to the gimbal order cannot leave this behind.

`tests/test_session_to_colmap.py` group 2 asserts the reduction to 1e-12 at
several poses. That assertion is the best protection this file has against a
frame error, and four of this project's ten silent killers were frame errors
(CLAUDE.md 11.3 defects 1, 3 and 4, and 19.4).

-- THE COLMAP CONVENTION, WHICH IS THE OTHER PLACE THIS BREAKS -------------

COLMAP's `images.txt` stores the WORLD-TO-CAMERA transform: the quaternion
and translation that take a point in world coordinates INTO the camera. Its
camera frame is +X right, +Y down, +Z forward, which is the same optical
convention librealsense uses, so no axis permutation is needed at this step -
only an INVERSION.

    R_cw = R_wc.T                 R_wc maps optical vectors into the world
    t_cw = -R_cw @ centre         `centre` is the camera position in the world

Writing `R_wc` here instead is the single most likely bug in the file and it
produces a model that looks structurally plausible: right number of images,
normalised quaternions, points in front of nothing. `tests/` group 3
REPROJECTS known 3D points through the written model and requires them within
a fraction of a pixel of where the synthetic camera actually put them, and
group 4 asserts that the un-inverted form FAILS that test. A test that only
checks the quaternion is normalised catches neither.

> CLAUDE.md 14.1: a unit-circle assertion does not test a FRAME.

-- WHAT THIS CANNOT DO, AND IT IS THE SESSION'S GAP RATHER THAN THIS FILE'S -

  Z STILL DEFAULTS TO THE FLOOR. Every row now carries `floor_plane`, the
  (a, b, c) of the fitted floor in the SAME frame as `pose6`, so
  `--z-mode pose6` can finally place a recorded z: the height above the floor
  is `z - (a*x + b*y + c)`, evaluated under the CHASSIS. `--z-mode floor` is
  still the default because the tank drives on a flat floor and pinning z = 0
  is exactly what the live fusion assumes and exactly the frame
  `maps/*.cloud.npz` is in. Use `pose6` for a ramp or a doorsill. A row whose
  plane is null - a real state in the first seconds of a run, before
  `FloorPlane` has fitted anything - is REFUSED in that mode rather than
  given a guessed datum, because one frame at the wrong height is a ghost
  surface a fit cannot argue with.

  THE EXTRINSICS ARE STILL TAPE. REALSENSE_PLAN 2.1, and the mount file says
  so itself: `calibrated: false`. Every pose out of here inherits that, and
  no amount of care in this file improves it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import camera_link as CL
import colour_fusion as CF
from colour_fusion import CameraMount, Intrinsics
from sensor_geom import (load_lidar_offset, load_yaw_offset, matrix_to_quat,
                         quat_to_matrix, yaw_from_matrix)

# COLMAP's text model lives in `sparse/0` beside an `images` directory, and
# every splatting trainer in circulation looks for exactly that pair. It is a
# layout convention rather than a format requirement, which is why it is a
# constant here and not an option.
SPARSE_SUBDIR = os.path.join("sparse", "0")
IMAGES_SUBDIR = "images"

# How far the plane components of `pose6_levelled` may disagree with
# `pose_xy_yaw` before this tool complains. They are computed from one sample
# in `control_node_v2._odom` and differ only by float rounding and by the
# 6 decimal places `_record` writes, so the honest expectation is about
# 1e-6 m and 1e-6 rad. 1 mm and 0.06 degrees is three orders of magnitude of
# headroom: it cannot fire on rounding and it cannot miss a frame error,
# which is the only thing it is for.
POSE_AGREE_M = 1e-3
POSE_AGREE_RAD = 1e-3

# A voxel the camera never coloured has no colour to write. Mid grey is the
# neutral start for a splat's spherical-harmonic DC term - it optimises away
# within a few hundred iterations - and it is deliberately NOT black, because
# black initialisation biases the early fit toward removing the primitive
# rather than toward correcting it.
UNCOLOURED_RGB = (128, 128, 128)

# Deprojection subsample. A 848x480 frame is 407k pixels and a hundred frames
# of them is 40M points, which no trainer wants as an initialisation and no
# text file wants to hold. Stride 8 keeps one pixel in 64, about 6.4k per
# frame, and `--max-points` caps the total after that.
DEPTH_STRIDE = 8
DEFAULT_MAX_POINTS = 200_000


# --------------------------------------------------------------------------
# reading a session
# --------------------------------------------------------------------------

class SessionError(RuntimeError):
    """A session that cannot be converted, said out loud.

    Every raise site names the file and what was expected. A converter that
    dies on a KeyError somewhere in a dict makes the operator go and read
    this source to find out which key, and the whole point of a session
    directory is that it can be read by somebody who has never seen it.
    """


def load_session(root: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """`(meta, rows)` from a session directory written by `SessionRecorder`.

    Rows are returned in file order, which is capture order, because
    `SessionRecorder.write` numbers them itself and appends. Nothing here
    sorts them: a session whose rows are out of order is a recorder fault
    worth seeing rather than smoothing over.
    """
    mpath = os.path.join(root, "meta.json")
    fpath = os.path.join(root, "frames.jsonl")
    if not os.path.isfile(mpath) or not os.path.isfile(fpath):
        raise SessionError(
            f"{root} is not a camera session: expected meta.json and "
            f"frames.jsonl beside a frames/ directory. `camera_session.py` "
            f"writes one; `run_tank.sh --camera-record sessions` runs it.")
    with open(mpath, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(fpath, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    rows: List[Dict[str, Any]] = []
    for n, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            # A TRUNCATED LAST LINE IS THE NORMAL SHAPE OF A CRASH, not
            # corruption. `SessionRecorder.write` flushes every frame, so a
            # partial line can only be the process dying mid-write, and
            # everything before it is good. Anywhere else it means something
            # else wrote to the file and the session cannot be trusted.
            if n == len(lines):
                print(f"[session] frames.jsonl line {n} is truncated (the "
                      f"recorder was killed mid-write). Using the "
                      f"{len(rows)} complete rows before it.")
                break
            raise SessionError(f"frames.jsonl line {n}: {e}") from None
    return meta, rows


class Geometry:
    """The robot geometry a session was RECORDED with, and where each number
    came from.

    `meta.json` carries `lidar_offset_m`, `yaw_align_rad` and
    `yaw_align_applied_to_pose6` as of 2026-09-05. Before that it carried
    none of them and an offline pass had to use whatever
    `tank_lidar_offset.json` and `tank_yaw_align.json` said on the day it was
    run, which is a different number from the one the robot ran under the
    moment either file is re-measured. Both paths are supported and the
    source of every value is printed, because a converted session that cannot
    say which geometry it used is CLAUDE.md 17.3 again.

    `yaw_applied` is the one that changes arithmetic rather than just a
    constant. False means the quaternion is FAST-LIO's uncorrected
    orientation and the alignment has to be applied here; True means it is
    already in there and applying it again rotates the whole room 5.33 deg.
    Absent means False, because that is what every session written before
    the flag existed actually is - defaulting the other way would silently
    un-rotate the older sessions this flag was added to distinguish.
    """

    def __init__(self, off, yaw_off, yaw_applied, sources):
        self.off = (float(off[0]), float(off[1]))
        self.yaw_off = float(yaw_off)
        self.yaw_applied = bool(yaw_applied)
        self.sources = dict(sources)

    def describe(self) -> str:
        return (f"lidar offset ({self.off[0]:+.4f}, {self.off[1]:+.4f}) m "
                f"[{self.sources['off']}], yaw align "
                f"{math.degrees(self.yaw_off):+.2f} deg "
                f"[{self.sources['yaw']}], already in the quaternion: "
                f"{self.yaw_applied} [{self.sources['applied']}]")


def geometry_from_meta(meta: Dict[str, Any],
                       lidar_offset=None,
                       yaw_offset_rad=None) -> Geometry:
    """The session's own geometry, with the repo's files as the fallback."""
    src = {}
    if lidar_offset is not None:
        off, src["off"] = tuple(lidar_offset), "--lidar-offset"
    elif isinstance(meta.get("lidar_offset_m"), (list, tuple)):
        off, src["off"] = tuple(meta["lidar_offset_m"]), "meta.json"
    else:
        off, src["off"] = load_lidar_offset(), "tank_lidar_offset.json (NOT "
        src["off"] += "the capture's - this session predates recording it)"
    if yaw_offset_rad is not None:
        yaw, src["yaw"] = float(yaw_offset_rad), "--yaw-offset-deg"
    elif meta.get("yaw_align_rad") is not None:
        yaw, src["yaw"] = float(meta["yaw_align_rad"]), "meta.json"
    else:
        yaw, src["yaw"] = load_yaw_offset(), "tank_yaw_align.json (NOT the "
        src["yaw"] += "capture's - this session predates recording it)"
    if "yaw_align_applied_to_pose6" in meta:
        applied = bool(meta["yaw_align_applied_to_pose6"])
        src["applied"] = "meta.json"
    else:
        # See the class docstring: absent means an old session, and an old
        # session stored the UNCORRECTED matrix.
        applied = False
        src["applied"] = "absent, so assumed pre-2026-09-05 (uncorrected)"
    return Geometry(off, yaw, applied, src)


def mount_from_meta(meta: Dict[str, Any],
                    override: Optional[str] = None) -> Tuple[CameraMount, str]:
    """The extrinsics this session was RECORDED under, and where they came from.

    The recorded ones win over anything on disk today. `control_node_v3` loads
    the mount once and hands the same object to the worker and to the recorder
    meta on purpose, so `meta["mount"]` is what the live fusion actually used,
    and a `tank_camera_mount.json` that has been re-measured since would
    silently re-place every frame of an old session. That is CLAUDE.md 18.1's
    stale-name failure with the sign flipped: here the CURRENT file is the
    stale one.
    """
    if override:
        with open(override, "r", encoding="utf-8") as f:
            return CameraMount.from_dict(json.load(f)), override
    m = meta.get("mount")
    if isinstance(m, dict) and m:
        return CameraMount.from_dict(m), "meta.json"
    print("[mount] this session's meta.json carries no `mount`. Falling back "
          "to tank_camera_mount.json, which may have been re-measured since "
          "the capture - pass --mount to pin it.")
    return CF.load_mount(), CF.MOUNT_PATH


# --------------------------------------------------------------------------
# the pose chain
# --------------------------------------------------------------------------

def report_rotation(pose6: Sequence[float], geo: Geometry) -> np.ndarray:
    """The rotation FAST-LIO REPORTED, whatever the recorded convention.

    Everything downstream is built from this one value, so there is exactly
    one place that knows which contract a session ran under and no second
    branch anywhere to forget.
    """
    r_quat = quat_to_matrix(float(pose6[3]), float(pose6[4]),
                            float(pose6[5]), float(pose6[6]))
    if geo.yaw_applied:
        return CF._rot_z(-geo.yaw_off) @ r_quat
    return r_quat


def chassis_from_pose6(pose6: Sequence[float], geo: Geometry
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """`(R_chassis, p_chassis)` from one `pose6_levelled` row.

    `pose6` is `(x, y, z, qx, qy, qz, qw)`: position of the levelled SENSOR,
    orientation of the CHASSIS. `geo.off` is `(forward, left)` in metres,
    with no z component because `measure_lidar_offset.py` fits a circle in
    the plane and cannot see one.

        chassis_R   = Rz(yaw_off) @ r_report      the heading the tank steers
        chassis_pos = xyz - r_report @ off        the arm as _odom rotates it

    THE HEADING AND THE ARM USE DIFFERENT ROTATIONS, and that reads like an
    inconsistency until you read `control_node_v2._odom`. The yaw alignment
    is a correction to where the LiDAR POINTS, not to where it SITS:
    `measure_yaw_align.py` measures course-over-ground minus reported yaw,
    while `measure_lidar_offset.py` measures a lever arm in the reported
    frame. `_odom` subtracts the offset with the uncorrected yaw and only
    then publishes `yaw + yaw_off`, and the module docstring has the 5.4 mm
    that doing it the other way costs.

    With roll and pitch zero, `r_report @ [px, py, 0]` is exactly
    `(px*c - py*s, px*s + py*c, 0)`, so this returns `_odom`'s own answer;
    above the plane it additionally swings the arm when the tank is nose-up
    on a sill, which `_odom`'s planar form does not model.
    """
    p6 = np.asarray(pose6, dtype=np.float64).ravel()
    if p6.size != 7:
        raise SessionError(f"pose6_levelled must be 7 numbers "
                           f"(x, y, z, qx, qy, qz, qw), got {p6.size}")
    r_report = report_rotation(p6, geo)
    off = np.array([geo.off[0], geo.off[1], 0.0])
    p_chassis = p6[:3] - r_report @ off
    r_chassis = CF._rot_z(geo.yaw_off) @ r_report
    return r_chassis, p_chassis


def chassis_xy_yaw_from_pose6(pose6: Sequence[float], geo: Geometry
                              ) -> Tuple[float, float, float]:
    """`control_node_v2._odom`'s PLANAR answer, rebuilt from the recorded row.

    This exists only for the cross-check, and it exists SEPARATELY from
    `chassis_from_pose6` on purpose. The 6 DOF form swings the lever arm with
    roll and pitch and `_odom` does not, so comparing that against
    `pose_xy_yaw` would charge this file for being more correct than the
    thing it is being compared to - and the residual would grow with the
    tank's attitude, which is exactly when a real frame error would be
    hiding in it. Rebuilding the planar form makes the comparison exact at
    any attitude, so any residual at all is a genuine disagreement about the
    offset, the alignment, or the convention.
    """
    p6 = np.asarray(pose6, dtype=np.float64).ravel()
    yaw = yaw_from_matrix(report_rotation(p6, geo))
    px, py = geo.off
    c, s = math.cos(yaw), math.sin(yaw)
    return (float(p6[0]) - (px * c - py * s),
            float(p6[1]) - (px * s + py * c),
            yaw + geo.yaw_off)


def camera_pose_6dof(r_chassis: np.ndarray,
                     p_chassis: np.ndarray,
                     mount: CameraMount,
                     pan_left_deg: float = 0.0,
                     tilt_down_deg: float = 0.0
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """`(R, t)`: the camera OPTICAL frame's pose in the levelled odom frame,
    from a FULL chassis rotation instead of a yaw.

    `R @ v_optical + t == v_odom`, so `t` is the camera centre and the
    direction it looks is `R @ [0, 0, 1]` - the same contract
    `colour_fusion.camera_to_odom` returns, and deliberately the same words,
    because these two functions must stay interchangeable.

    IT IS `camera_to_odom` WITH TWO SUBSTITUTIONS AND NOTHING ELSE:

        Rz(yaw)      ->  r_chassis
        [x, y, 0]    ->  p_chassis

    Everything between - the pan-then-tilt order, the sign of the tilt, the
    lever arm, the body-to-optical permutation - is `colour_fusion`'s own,
    reached through its own symbols, so a change there reaches here without
    anybody remembering to make it. The order is mechanical and cannot be
    swapped: PAN carries TILT.
    """
    pan = math.radians(float(pan_left_deg) + mount.pan_zero_deg)
    tilt = math.radians(float(tilt_down_deg) + mount.tilt_zero_deg)
    r_body = r_chassis @ CF._rot_z(pan) @ CF._rot_y(tilt)
    lever = np.array([mount.lever_x_m, mount.lever_y_m, mount.lever_z_m])
    base = np.array([mount.base_x_m, mount.base_y_m, mount.base_z_m])
    t = np.asarray(p_chassis, dtype=np.float64) + r_chassis @ base \
        + r_body @ lever
    return r_body @ CF._R_OPT_BODY.T, t


def world_to_camera(r_wc: np.ndarray, t_wc: np.ndarray
                    ) -> Tuple[Tuple[float, float, float, float], np.ndarray]:
    """COLMAP's `(QW, QX, QY, QZ), (TX, TY, TZ)` from a camera-to-world pose.

    `images.txt` holds the transform that takes a WORLD point INTO the
    camera, which is the inverse of what `camera_pose_6dof` returns:

        p_cam = R_cw @ p_world + t_cw
        R_cw  = R_wc.T
        t_cw  = -R_cw @ t_wc

    No axis permutation happens here. COLMAP's camera frame is +X right,
    +Y down, +Z forward, which is already the optical frame `camera_to_odom`
    hands back; the permutation between the robot's axes and the camera's is
    inside `_R_OPT_BODY` and has been applied once, upstream.

    `matrix_to_quat` rather than the three-line form, because the three-line
    form divides by `w` and the tank passes through 180 degrees on any turn -
    see its docstring. A NaN quaternion in `images.txt` is a trainer that
    dies a thousand lines later.
    """
    r_cw = np.asarray(r_wc, dtype=np.float64).T
    t_cw = -r_cw @ np.asarray(t_wc, dtype=np.float64)
    qx, qy, qz, qw = matrix_to_quat(r_cw)
    return (qw, qx, qy, qz), t_cw


# --------------------------------------------------------------------------
# frames -> posed images
# --------------------------------------------------------------------------

class PosedFrame:
    """One converted row: everything `images.txt` needs and the pixels' path."""

    __slots__ = ("index", "name", "colour_path", "depth_path", "intr",
                 "depth_scale", "r_wc", "t_wc", "row")

    def __init__(self, index, name, colour_path, depth_path, intr,
                 depth_scale, r_wc, t_wc, row):
        self.index = index
        self.name = name
        self.colour_path = colour_path
        self.depth_path = depth_path
        self.intr = intr
        self.depth_scale = depth_scale
        self.r_wc = r_wc
        self.t_wc = t_wc
        self.row = row


class Refusals:
    """Why each dropped frame was dropped.

    One counter per CAUSE rather than one total, for `colour_fusion.FuseStats`'
    reason: "the room is not colouring" and "the session will not convert"
    both have half a dozen causes that are only distinguishable by which
    counter is holding everything, and a bare "converted 12 of 400" names
    none of them.
    """

    def __init__(self):
        self.no_pose6 = 0
        self.bad_pose6 = 0
        self.no_intrinsics = 0
        self.missing_file = 0
        self.pose_disagree = 0
        self.no_floor = 0

    def total(self) -> int:
        return (self.no_pose6 + self.bad_pose6 + self.no_intrinsics
                + self.missing_file + self.pose_disagree + self.no_floor)

    def as_dict(self) -> Dict[str, int]:
        return {"no_pose6": self.no_pose6, "bad_pose6": self.bad_pose6,
                "no_intrinsics": self.no_intrinsics,
                "missing_file": self.missing_file,
                "pose_disagree": self.pose_disagree,
                "no_floor": self.no_floor}


def _angle_diff(a: float, b: float) -> float:
    """Smallest signed difference between two angles, in radians."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _floor_at(plane, x: float, y: float) -> float:
    """The fitted floor's height under `(x, y)`.

    `floor_plane` is `(a, b, c)` in the SAME frame as `pose6`, so
    `z_floor = a*x + b*y + c`. `camera_client._record`'s comment evaluates it
    under the SENSOR; this evaluates it under the CHASSIS, which is the point
    whose height above the floor the mount is measured from. On a level floor
    a and b are zero and the two are identical; on a slope they differ by the
    5.8 cm lever arm times the gradient, which is well under a millimetre at
    any gradient a tracked tank can climb, and using the right point costs
    nothing.
    """
    return float(plane[0]) * x + float(plane[1]) * y + float(plane[2])


def pose_frames(root: str,
                rows: Sequence[Dict[str, Any]],
                mount: CameraMount,
                geo: Geometry,
                *,
                z_mode: str = "floor",
                floor_z: Optional[float] = None,
                allow_3dof: bool = False,
                strict_agree: bool = True,
                ) -> Tuple[List[PosedFrame], Refusals, Dict[str, float]]:
    """Every row that can be placed, as a `PosedFrame`, plus why the rest could not.

    A ROW WITHOUT `pose6_levelled` IS REFUSED, LOUDLY, and never quietly
    demoted to the 3 DOF pose beside it. The two are not interchangeable for
    this purpose: `pose_xy_yaw` has had roll, pitch and z thrown away by
    `yaw_from_matrix`, which is the right trade for driving and is fatal to a
    photorealistic fit. Converting a session on the 3 DOF pose would produce
    a model that trains, looks blurry, and gives no hint that the poses were
    the problem. `--allow-3dof` exists for sessions captured before
    `Pose6Buffer` did, and it says what it is doing every time.
    """
    if z_mode not in ("floor", "pose6"):
        raise ValueError("z_mode must be 'floor' or 'pose6'")
    ref = Refusals()
    out: List[PosedFrame] = []

    worst_xy = 0.0
    worst_yaw = 0.0
    used_planes = 0
    for r in rows:
        p6 = r.get("pose6_levelled")
        if p6 is None:
            if not allow_3dof:
                ref.no_pose6 += 1
                continue
            xy_yaw = r.get("pose_xy_yaw")
            if not xy_yaw:
                ref.no_pose6 += 1
                continue
            # The explicit fallback, and it is written as an explicit
            # construction of a flat 6 DOF pose rather than as a second code
            # path, so exactly one composition exists below this line. The
            # quaternion is built to satisfy whatever convention this session
            # recorded under, so `report_rotation` undoes it correctly.
            yaw = float(xy_yaw[2]) - geo.yaw_off
            c, s = math.cos(yaw), math.sin(yaw)
            px, py = geo.off
            stored = yaw + geo.yaw_off if geo.yaw_applied else yaw
            p6 = [float(xy_yaw[0]) + (px * c - py * s),
                  float(xy_yaw[1]) + (px * s + py * c), 0.0,
                  0.0, 0.0, math.sin(stored * 0.5), math.cos(stored * 0.5)]
        try:
            r_chassis, p_chassis = chassis_from_pose6(p6, geo)
        except SessionError:
            ref.bad_pose6 += 1
            continue

        # THE CROSS-CHECK `_record`'s own comment invites, and the guard on
        # the invariant the 2026-09-05 fix established: the two rows come
        # from ONE odom sample, so they agree exactly, and any residual means
        # the offset, the alignment or the convention in use here is not the
        # one the robot ran under. It is compared against the PLANAR
        # reconstruction so it stays exact at any attitude - see
        # `chassis_xy_yaw_from_pose6`.
        xy_yaw = r.get("pose_xy_yaw")
        if xy_yaw is not None and len(xy_yaw) == 3:
            cx, cy, cyaw = chassis_xy_yaw_from_pose6(p6, geo)
            d_xy = math.hypot(cx - float(xy_yaw[0]), cy - float(xy_yaw[1]))
            d_yaw = abs(_angle_diff(cyaw, float(xy_yaw[2])))
            worst_xy = max(worst_xy, d_xy)
            worst_yaw = max(worst_yaw, d_yaw)
            if strict_agree and (d_xy > POSE_AGREE_M or d_yaw > POSE_AGREE_RAD):
                ref.pose_disagree += 1
                continue

        if z_mode == "floor":
            p_chassis = np.array([p_chassis[0], p_chassis[1], 0.0])
        else:
            plane = r.get("floor_plane")
            if floor_z is not None:
                zc = p_chassis[2] - float(floor_z)
            elif plane is not None and len(plane) == 3:
                zc = p_chassis[2] - _floor_at(plane, p_chassis[0],
                                              p_chassis[1])
                used_planes += 1
            else:
                # NO GUESSED DATUM. `pose6`'s z is on FAST-LIO's own origin,
                # so without a plane its height above the floor is not
                # merely uncertain, it is unknown. One frame placed at the
                # wrong height is a ghost surface a fit cannot argue with.
                ref.no_floor += 1
                continue
            p_chassis = np.array([p_chassis[0], p_chassis[1], zc])

        idict = r.get("intrinsics")
        if not isinstance(idict, dict) or "fx" not in idict:
            ref.no_intrinsics += 1
            continue
        intr = Intrinsics.from_dict(idict)

        cpath = os.path.join(root, r.get("colour", ""))
        dpath = os.path.join(root, r.get("depth", ""))
        if not os.path.isfile(cpath):
            ref.missing_file += 1
            continue

        # A NULL GIMBAL ANGLE IS ZERO AND MEANS "no gimbal was connected",
        # which is a different thing from an angle of zero and is recorded as
        # one (camera_link.Frame). Reading it as zero is what the live fusion
        # does, so this matches; it is written down because the two readings
        # only coincide while the camera is bolted down.
        pan = r.get("pan_left_deg") or 0.0
        tilt = r.get("tilt_down_deg") or 0.0
        r_wc, t_wc = camera_pose_6dof(r_chassis, p_chassis, mount, pan, tilt)
        out.append(PosedFrame(
            index=int(r.get("i", len(out))),
            name=os.path.basename(r.get("colour", f"{len(out):06d}.jpg")),
            colour_path=cpath,
            depth_path=dpath if os.path.isfile(dpath) else None,
            intr=intr,
            depth_scale=float(r.get("depth_scale", CL.DEFAULT_DEPTH_SCALE)),
            r_wc=r_wc, t_wc=t_wc, row=r))
    agree = {"worst_xy_m": worst_xy, "worst_yaw_rad": worst_yaw,
             "floor_planes_used": used_planes}
    return out, ref, agree


# --------------------------------------------------------------------------
# the sparse point initialisation
# --------------------------------------------------------------------------

def points_from_cloud(path: str, max_points: int, rng: np.random.Generator
                      ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """`(xyz, rgb, info)` from a saved `cloud_map.CloudMap`.

    THIS IS THE PREFERRED INITIALISATION and the reason is not convenience.
    A splat fit initialised from structure-from-motion inherits SfM's
    mistakes: it has no points on a blank wall, it invents them on a
    reflection, and it has no metric scale. The LiDAR cloud has none of those
    problems - it is metric, it is carved by contradiction so a moved object
    is not left behind, and it is in the SAME FRAME as the poses above,
    floor at z = 0, because that is the frame `control_node_v3` submits into.

    Voxels the camera never coloured are written mid grey and counted, rather
    than dropped. Dropping them would remove the initialisation from exactly
    the surfaces the camera could not see, which are the ones a fit most
    needs help with.
    """
    from cloud_map import CloudMap
    cm = CloudMap.from_file(path)
    xyz = cm.points()
    rgb, conf = cm.colours()
    rgb = np.asarray(rgb, dtype=np.uint8).copy()
    uncoloured = int((np.asarray(conf) == 0).sum())
    rgb[np.asarray(conf) == 0] = np.array(UNCOLOURED_RGB, dtype=np.uint8)
    info = {"voxels": int(xyz.shape[0]), "uncoloured": uncoloured,
            "dropped_cap": 0}
    if xyz.shape[0] > max_points:
        # Uniform without replacement, so the thinning does not preferentially
        # keep one part of the room. A stride would follow the voxel key
        # order, which is a Morton-ish spatial order, and would thin one
        # corner far harder than another.
        keep = rng.choice(xyz.shape[0], size=max_points, replace=False)
        keep.sort()
        info["dropped_cap"] = int(xyz.shape[0] - max_points)
        xyz, rgb = xyz[keep], rgb[keep]
    return xyz, rgb, info


def points_from_depth(frames: Sequence[PosedFrame], max_points: int,
                      rng: np.random.Generator, stride: int = DEPTH_STRIDE
                      ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """`(xyz, rgb, info)` by deprojecting a subsample of the depth frames.

    The fallback for a session with no cloud beside it. It is strictly worse
    than the LiDAR: stereo depth is noisy at range, it holes on glossy and
    dark surfaces, and nothing carves it, so a person who walked through the
    room is initialised into it several times over. It is still far better
    than nothing, because a splat needs primitives somewhere near the
    surfaces before it can move them.

    The range window is `colour_fusion`'s, which is the same window the live
    fusion trusts the camera over: under `MIN_RANGE_M` the two lenses see
    views too different to match, and past `MAX_RANGE_M` the 2% stereo error
    is three voxels wide.
    """
    xs: List[np.ndarray] = []
    cs: List[np.ndarray] = []
    used = 0
    for fr in frames:
        if fr.depth_path is None:
            continue
        with open(fr.depth_path, "rb") as f:
            z16 = CL.decode_depth(f.read(), fr.intr.height, fr.intr.width)
        with open(fr.colour_path, "rb") as f:
            bgr = CL.decode_colour(f.read())
        d = z16[::stride, ::stride].astype(np.float64) * fr.depth_scale
        col = bgr[::stride, ::stride]
        vs, us = np.nonzero((d > CF.MIN_RANGE_M) & (d < CF.MAX_RANGE_M))
        if vs.size == 0:
            continue
        z = d[vs, us]
        u = us.astype(np.float64) * stride
        v = vs.astype(np.float64) * stride
        p_opt = np.stack([(u - fr.intr.ppx) / fr.intr.fx * z,
                          (v - fr.intr.ppy) / fr.intr.fy * z, z], axis=1)
        xs.append(p_opt @ fr.r_wc.T + fr.t_wc[None, :])
        cs.append(col[vs, us][:, ::-1].astype(np.uint8))    # BGR -> RGB
        used += 1
    if not xs:
        return (np.zeros((0, 3)), np.zeros((0, 3), np.uint8),
                {"frames_used": 0, "raw": 0, "dropped_cap": 0})
    xyz = np.concatenate(xs, axis=0)
    rgb = np.concatenate(cs, axis=0)
    info = {"frames_used": used, "raw": int(xyz.shape[0]), "dropped_cap": 0}
    if xyz.shape[0] > max_points:
        keep = rng.choice(xyz.shape[0], size=max_points, replace=False)
        keep.sort()
        info["dropped_cap"] = int(xyz.shape[0] - max_points)
        xyz, rgb = xyz[keep], rgb[keep]
    return xyz, rgb, info


# --------------------------------------------------------------------------
# writing the model
# --------------------------------------------------------------------------

def _camera_key(intr: Intrinsics) -> Tuple:
    """Intrinsics identity, rounded so float noise cannot split one camera.

    The D455 reports the same intrinsics on every frame, so in practice this
    collapses a whole session to one camera. It is a dictionary key rather
    than an assumption because a session that changed resolution mid-run is a
    thing a future capture script could do, and the failure mode of assuming
    otherwise is every image after the change being reprojected through the
    wrong focal length.
    """
    return (intr.width, intr.height, round(intr.fx, 6), round(intr.fy, 6),
            round(intr.ppx, 6), round(intr.ppy, 6))


def write_cameras(path: str, frames: Sequence[PosedFrame]) -> Dict[Tuple, int]:
    """`cameras.txt`, PINHOLE, one entry per distinct set of intrinsics.

    PINHOLE and not OPENCV: the D455's colour stream is rectified by the SDK
    and reports zero distortion coefficients, which is the same reason
    `colour_fusion.Intrinsics` carries no distortion. Declaring OPENCV with
    four zeros would be equivalent and would invite somebody to fill them in
    from a spec sheet.
    """
    ids: Dict[Tuple, int] = {}
    for fr in frames:
        k = _camera_key(fr.intr)
        if k not in ids:
            ids[k] = len(ids) + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(ids)}\n")
        for k, cid in sorted(ids.items(), key=lambda kv: kv[1]):
            w, h, fx, fy, cx, cy = k
            f.write(f"{cid} PINHOLE {w} {h} "
                    f"{fx:.10g} {fy:.10g} {cx:.10g} {cy:.10g}\n")
    return ids


def write_images(path: str, frames: Sequence[PosedFrame],
                 cam_ids: Dict[Tuple, int]) -> None:
    """`images.txt`, WORLD-TO-CAMERA, two lines per image.

    THE SECOND LINE IS EMPTY AND MUST STILL BE THERE. COLMAP's own reader and
    every derived reader in circulation consume exactly two lines per image
    and will silently pair image N's header with image N+1's header if one is
    missing, which shifts every pose by one frame. That reads as a
    calibration error rather than as a parse error, so it is worth a comment
    the width of this one.

    There are no 2D observations to write. This model has no feature tracks
    because it was never triangulated: the poses come from the robot and the
    points come from the LiDAR, which is the whole advantage.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(frames)}, "
                f"mean observations per image: 0\n")
        for i, fr in enumerate(frames, 1):
            (qw, qx, qy, qz), t = world_to_camera(fr.r_wc, fr.t_wc)
            cid = cam_ids[_camera_key(fr.intr)]
            f.write(f"{i} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} "
                    f"{t[0]:.10g} {t[1]:.10g} {t[2]:.10g} {cid} {fr.name}\n")
            f.write("\n")


def write_points3d(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """`points3D.txt`. ERROR is 0 and the track is empty.

    Both are honest rather than lazy. ERROR is a triangulation reprojection
    residual and nothing here was triangulated, so any nonzero value would be
    invented; an empty track says the same about observations. Readers in the
    splatting world take the first eight fields and ignore the rest, and
    COLMAP itself accepts a point with no track.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, "
                "TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {xyz.shape[0]}, mean track length: 0\n")
        for i in range(xyz.shape[0]):
            x, y, z = xyz[i]
            r, g, b = rgb[i]
            f.write(f"{i + 1} {x:.6f} {y:.6f} {z:.6f} "
                    f"{int(r)} {int(g)} {int(b)} 0\n")


def stage_images(frames: Sequence[PosedFrame], images_dir: str,
                 how: str = "copy") -> int:
    """Put the JPEGs where a trainer will look for them.

    `link` is a hard link, not a symlink: a splat run is often handed to
    another machine as a directory and a symlink into a session tree that did
    not come with it is a broken path at the far end. A hard link cannot
    dangle inside one filesystem and falls back to a copy across two.
    """
    if how == "none":
        return 0
    os.makedirs(images_dir, exist_ok=True)
    n = 0
    for fr in frames:
        dst = os.path.join(images_dir, fr.name)
        if os.path.exists(dst):
            os.remove(dst)
        if how == "link":
            try:
                os.link(fr.colour_path, dst)
                n += 1
                continue
            except OSError:
                pass
        shutil.copyfile(fr.colour_path, dst)
        n += 1
    return n


def convert(root: str, out: str, *,
            cloud: Optional[str] = None,
            mount_path: Optional[str] = None,
            lidar_offset: Optional[Tuple[float, float]] = None,
            yaw_offset_rad: Optional[float] = None,
            z_mode: str = "floor",
            floor_z: Optional[float] = None,
            allow_3dof: bool = False,
            strict_agree: bool = True,
            images: str = "copy",
            max_points: int = DEFAULT_MAX_POINTS,
            seed: int = 0,
            quiet: bool = False) -> Dict[str, Any]:
    """The whole conversion. Returns a report dict; prints the same thing."""
    def say(*a):
        if not quiet:
            print(*a)

    meta, rows = load_session(root)
    mount, mount_src = mount_from_meta(meta, mount_path)
    geo = geometry_from_meta(meta, lidar_offset, yaw_offset_rad)

    frames, ref, agree = pose_frames(
        root, rows, mount, geo, z_mode=z_mode, floor_z=floor_z,
        allow_3dof=allow_3dof, strict_agree=strict_agree)

    say(f"[session] {root}")
    say(f"[session] {len(rows)} rows, {len(frames)} placed, "
        f"{ref.total()} refused {ref.as_dict()}")
    if ref.no_pose6:
        say(f"[session] {ref.no_pose6} rows carry `pose6_levelled: null`. "
            f"Those were recorded without a 6 DOF estimate and CANNOT be "
            f"placed for a splat: `pose_xy_yaw` has already thrown away "
            f"roll, pitch and z. Pass --allow-3dof to convert them flat, "
            f"knowing the fit will blur.")
    cal = ("CALIBRATED" if mount.calibrated else
           "NOT calibrated - tape measurements, REALSENSE_PLAN 2.1. Every "
           "pose below inherits that.")
    say(f"[mount]   from {mount_src}, {cal}")
    say(f"[chain]   {geo.describe()}")
    say(f"[check]   pose6 vs pose_xy_yaw: worst "
        f"{agree['worst_xy_m'] * 1e3:.4f} mm, "
        f"{math.degrees(agree['worst_yaw_rad']):.5f} deg "
        f"(they come from ONE odom sample, so they agree exactly; anything "
        f"here means the offset, the alignment or the convention above is "
        f"not the one this session ran under)")
    if z_mode == "floor":
        say("[z]       mode floor: chassis pinned at z = 0, the frame the "
            "cloud and the live fusion are in")
    else:
        say(f"[z]       mode pose6: "
            f"{agree['floor_planes_used']} frame(s) levelled by their own "
            f"recorded floor plane"
            + (f", datum pinned at {floor_z:.4f} m by --floor-z"
               if floor_z is not None else "")
            + (f", {ref.no_floor} refused for having none"
               if ref.no_floor else ""))

    if not frames:
        raise SessionError(
            f"nothing to convert: 0 of {len(rows)} rows could be placed. "
            f"{ref.as_dict()}")

    sparse = os.path.join(out, SPARSE_SUBDIR)
    os.makedirs(sparse, exist_ok=True)
    cam_ids = write_cameras(os.path.join(sparse, "cameras.txt"), frames)
    write_images(os.path.join(sparse, "images.txt"), frames, cam_ids)

    rng = np.random.default_rng(seed)
    if cloud:
        xyz, rgb, pinfo = points_from_cloud(cloud, max_points, rng)
        psrc = f"lidar cloud {cloud}"
    else:
        xyz, rgb, pinfo = points_from_depth(frames, max_points, rng)
        psrc = "deprojected depth (no --cloud given; the LiDAR is better)"
    write_points3d(os.path.join(sparse, "points3D.txt"), xyz, rgb)
    staged = stage_images(frames, os.path.join(out, IMAGES_SUBDIR), images)

    centres = np.array([f.t_wc for f in frames])
    say(f"[model]   {len(frames)} images, {len(cam_ids)} camera(s), "
        f"{xyz.shape[0]} points from {psrc} {pinfo}")
    say(f"[model]   camera height {centres[:, 2].mean():.3f} m mean, "
        f"track {np.ptp(centres[:, 0]):.2f} x {np.ptp(centres[:, 1]):.2f} m")
    say(f"[out]     {sparse}, {staged} image(s) staged ({images})")

    return {"root": root, "out": out, "rows": len(rows),
            "images": len(frames), "cameras": len(cam_ids),
            "points": int(xyz.shape[0]), "point_source": psrc,
            "point_info": pinfo, "refused": ref.as_dict(),
            "agree": agree, "mount_source": mount_src,
            "lidar_offset": [geo.off[0], geo.off[1]],
            "yaw_offset_rad": geo.yaw_off,
            "yaw_applied_to_pose6": geo.yaw_applied,
            "geometry_source": geo.sources,
            "z_mode": z_mode, "staged": staged}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Convert a camera session into a COLMAP text model for "
                    "3D Gaussian Splatting.")
    p.add_argument("session", help="a directory written by camera_session.py")
    p.add_argument("--out", required=True,
                   help="destination; sparse/0/ and images/ go under it")
    p.add_argument("--cloud", default=None,
                   help="a cloud_map .npz to initialise points3D from. "
                        "Strongly preferred over deprojected depth: it is "
                        "metric, carved, and already in the pose frame.")
    p.add_argument("--mount", default=None,
                   help="override the extrinsics; by default the ones the "
                        "session RECORDED are used, not today's file")
    p.add_argument("--lidar-offset", nargs=2, type=float, default=None,
                   metavar=("FWD", "LEFT"),
                   help="override tank_lidar_offset.json, in metres")
    p.add_argument("--yaw-offset-deg", type=float, default=None,
                   help="override tank_yaw_align.json, in degrees")
    p.add_argument("--z-mode", choices=("floor", "pose6"), default="floor",
                   help="floor: chassis at z=0, the frame the cloud and the "
                        "live fusion are in. pose6: keep the recorded z, "
                        "levelled by each row's own recorded floor plane.")
    p.add_argument("--floor-z", type=float, default=None,
                   help="pin the z datum for --z-mode pose6 instead of "
                        "using each row's recorded floor plane. For a "
                        "session taken before floor_plane was recorded.")
    p.add_argument("--allow-3dof", action="store_true",
                   help="convert rows with no pose6_levelled by assuming "
                        "flat and level. The fit WILL blur; say so in "
                        "whatever you write about the result.")
    p.add_argument("--no-agree-check", action="store_true",
                   help="keep frames whose pose6 disagrees with pose_xy_yaw "
                        "in the plane. They should agree by construction.")
    p.add_argument("--images", choices=("copy", "link", "none"),
                   default="copy")
    p.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS)
    p.add_argument("--seed", type=int, default=0,
                   help="thinning seed, so a rerun gives the same model")
    a = p.parse_args(argv)

    try:
        convert(a.session, a.out, cloud=a.cloud, mount_path=a.mount,
                lidar_offset=(tuple(a.lidar_offset) if a.lidar_offset
                              else None),
                yaw_offset_rad=(math.radians(a.yaw_offset_deg)
                                if a.yaw_offset_deg is not None else None),
                z_mode=a.z_mode, floor_z=a.floor_z,
                allow_3dof=a.allow_3dof,
                strict_agree=not a.no_agree_check,
                images=a.images, max_points=a.max_points, seed=a.seed)
    except SessionError as e:
        print(f"session_to_colmap: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
