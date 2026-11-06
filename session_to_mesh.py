"""session_to_mesh.py - a recorded camera session in, a textured mesh out.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python session_to_mesh.py sessions/cam_2026-09-05_11-02-13

    # the knobs that matter, in the order they matter
    /mnt/ssd/tank_venv/bin/python session_to_mesh.py <session> \\
        --voxel 0.02 --max-range 4.0 --out room

On the DGX, where the frames end up and where there is room to run 1 cm:

    ssh dgx@100.84.99.64
    /home/dgx/tank_venv/bin/python session_to_mesh.py <session> --voxel 0.01

WHAT THIS IS. `camera_session.py` records the INPUTS to the live colour
fusion - the JPEG, the lossless depth, the pose that was used and every clock
named - precisely so an offline pass can make better choices than the robot
could in 20 ms. This is one of those passes: it fuses the depth frames into a
truncated signed distance volume and extracts a coloured surface. The output
is real geometry, in metres, in the robot's own frame: it can be measured, and
in principle the robot could plan on it.

The other pass being tried in parallel is Gaussian splatting, which will
almost certainly look better and is not a surface. This is the one that gives
numbers.

-- WHAT THIS FILE OWNS, AND WHAT IT DOES NOT -----------------------------

    the session on disk         here
    the 6 DOF pose composition  here, and it is the part to get right
    the TSDF and the mesh       tsdf_volume.py
    decoding the wire           camera_link.py, unchanged
    the extrinsics and the      colour_fusion.py, unchanged: `CameraMount`,
      optical frame convention  `Intrinsics`, `_R_OPT_BODY`

-- THE POSE, WHICH IS THE WHOLE JOB --------------------------------------

`frames.jsonl` carries two poses per frame and only one of them is usable
here:

    "pose_xy_yaw"      3 DOF, the chassis, what the POLICY steers on. Fine
                       for driving and fine for the live colour fusion, and
                       NOT fine here: it asserts the robot is level and on
                       the floor. A couple of degrees of unmodelled pitch
                       moves a surface 3 m away by 10 cm, which is five
                       voxels at 2 cm, and it does not average out - it
                       smears every wall by the spread of the tank's pitch
                       over the drive.

    "pose6_levelled"   (x, y, z, qx, qy, qz, qw). Use this. It is A MIXED
                       PAIR and `camera_client.CameraColourWorker._record`
                       says so in as many words: the POSITION is the levelled
                       SENSOR's (FAST-LIO's own, nothing composed onto it)
                       and the ORIENTATION is the CHASSIS's. Both halves are
                       what `control_node_v2._odom` computed, so they agree
                       in the plane by construction rather than by having
                       been sampled together and hoped about.

AND THE YAW ALIGNMENT IS ALREADY IN THAT QUATERNION. `Ros2SourceV2._odom`
stores `matrix_to_quat(Rz(yaw_off) @ R_lio)`, so applying
`tank_yaw_align.json` here would rotate the whole reconstruction by the
-5.33 deg LiDAR mount yaw (CLAUDE.md 11.3 defect 4) and leave a room that is
internally consistent, square, and pointing the wrong way. It is not applied
anywhere in this file, and the invariant that proves it stays true is checked
on every frame:

    yaw_from_matrix(R(pose6 quat)) == pose_xy_yaw[2]        to 1e-12

Both fields are already being parsed, so the check is free, and it catches
the entire class of frame error at the one place it can still be caught. A
session recorded BEFORE that fix has the two 5.33 deg apart and this reports
it by name rather than producing a rotated room.

So the composition this file implements is, in order:

    chassis position = pose6 position - R(quat) @ (lidar forward, left, 0)
    camera body      = R(quat) @ Rz(pan) @ Ry(tilt)
    camera centre    = chassis position + R(quat) @ mount base
                                        + camera body @ mount lever
    camera optical   = camera body @ R_OPT_BODY^T

and the identity that keeps it honest is that IT MUST REDUCE EXACTLY TO
`colour_fusion.camera_to_odom` when roll, pitch and z are zero. That is what
group 1 of `tests/test_session_to_mesh.py` asserts, over a grid of yaw, pan
and tilt, to 1e-12. Four of this project's ten silent killers were frame
errors (CLAUDE.md 11.3 defects 1, 3 and 4, and 19.4), every one of them
produced entirely plausible output, and a reduction identity against code that
is already deployed and already tested is the cheapest protection there is.

AND THE LEVER ARM IS A SEPARATE QUESTION FROM THE ORIENTATION. "The
alignment is already in the quaternion, do not apply it again" is true of the
orientation and false of the arm: `_odom` swings the LiDAR offset by the
UNCORRECTED yaw, so it has to be un-corrected here before it is subtracted or
every camera position is 5.4 mm out. `chassis_from_pose6` carries the
measurement and the arithmetic.

> **It was found by comparing against an independent implementation, and it
> could not have been found any other way here.** The synthetic room in
> `tests/test_session_to_mesh.py` both RENDERS and RECONSTRUCTS through this
> chain, so a constant error in the camera position cancels exactly and the
> walls still land at 0.54 mm. A self-consistent test is blind to a rigid
> offset in the thing it is consistent about. That is why group 11 pins the
> chassis position against `control_node_v2.Ros2SourceV2._odom` itself,
> driven with a stub, rather than against another copy of this file's idea of
> the answer.

A SESSION WITH NO 6 DOF POSE IS REFUSED, LOUDLY. `pose6_levelled` is written
as null on a robot with no 6 DOF estimate, and quietly falling back to the
3 DOF pose would produce a mesh that looks fine and is smeared by exactly the
error this file exists to avoid. `--allow-3dof` exists for a session recorded
before the field did, and it prints a banner and puts the degradation in the
report, because CLAUDE.md 17.3 is the record of what a run that cannot say
which contract it used costs.

-- THE FLOOR IS THE DATUM, AND pose6's z IS NOT ON IT ---------------------

`pose6_levelled`'s z is on FAST-LIO's own origin, whose height above the
floor is unknown and drifts. Everything else in this stack - the cloud,
`CameraMount.base_z_m`, the sensing band - is on the floor that
`floor_plane.py` REFITS EVERY SCAN (CLAUDE.md 12.2). So every row now carries
that scan's plane as `floor_plane` = (a, b, c), and `--z-mode plane` (the
default) uses it:

    the fitted floor is  z = a*x + b*y + c
    the levelling is the RIGID transform that takes that plane to z = 0

RIGID, not the shear the live path uses. `control_node_v2` levels the CLOUD
with `pts[:, 2] -= a*x + b*y + c`, which is right for a point cloud that is
about to be voxelised and wrong for a mesh: a shear leaves two perpendicular
walls no longer perpendicular, and this file exists to produce measurable
geometry. The two agree to first order in the tilt - the residual is 0.03 to
0.2 deg with the mount tight and 1.8 deg with it loose (CLAUDE.md 19.5b,
20.14), so the difference against the cloud is under a centimetre across a
4 m room either way.

APPLYING IT PER FRAME IS THE POINT. The plane is refitted continuously, so
using each frame's own plane is what makes frames taken minutes apart agree
about where the floor is, and it absorbs FAST-LIO's z drift for free. A row
with `floor_plane: null` - a real state for the first seconds of a run, or a
source with the floor pinned - falls back to the raw z and is counted, so the
report says how much of the mesh is on a datum it could not check.

-- COLOUR: VERTEX COLOURS NOW, TEXTURE LATER, AND THE NUMBERS -------------

Every vertex carries the running mean of the pixels that saw its voxel, which
is free - the integrator is already visiting the pixel to compute the SDF -
and it is exactly what `CloudMap.colour()` does for the live cloud, so the
mesh and the cloud agree about the room's colour by construction.

Its resolution is the VOXEL, and that is the honest limit: at 2 cm the mesh
carries about one colour sample per 2 cm of wall, while the camera at 2 m
resolves 4.7 mm per pixel. So roughly 95% of the colour information in the
session is being averaged away, and text on a whiteboard, a book spine or a
plug socket will read as a smudge no matter how good the geometry is.

The fix is a UV texture atlas: keep the geometry at 2 cm and paint it from the
source JPEGs at their own resolution. It is a real piece of work - chart the
mesh into patches, pack an atlas, choose per-texel which frame to sample from
(the one facing the surface most squarely and closest), and blend the seams -
and it is the difference between "a measured room" and "the actual place". It
is NOT built here, deliberately: the geometry has to be trustworthy first,
because a texture mapped onto a wall that is 5 cm out is a wall that is 5 cm
out with a photograph on it. Half measures that would help before then, in
order of effort: run the mesh at 1 cm and accept 4x the vertices, which the
measurements below say costs accuracy rather than buying it under real noise;
or keep the mesh at 2 cm and subdivide only where the colour variance within
a voxel is high.

-- WHY THE MOUNT IS READ FROM THE SESSION AND NOT FROM THE REPO ----------

`meta.json` carries the `CameraMount` that was live when the frames were
taken. Loading `tank_camera_mount.json` here instead would silently apply
TODAY's extrinsics to LAST WEEK's frames, which is CLAUDE.md 18.1 - a stale
name is still a valid name. `--mount` overrides it on purpose, for the case
that matters: re-running an old session once the extrinsics have finally been
calibrated (REALSENSE_PLAN 2.1), which is the whole reason the raw frames are
kept.

The same argument covers `lidar_offset_m` and `yaw_align_rad`, which
`meta.json` also records: a session is read against the numbers it was TAKEN
with. `tank_lidar_offset.json` is only consulted for older sessions that
predate those keys, and when it is, it says so.

AND THE EXTRINSICS ARE STILL TAPE MEASUREMENTS. Until a board is solved for,
every surface in the output carries the mount's error. It is a rigid error -
the same for every frame - so the room will be internally consistent and
slightly wrong, which is the hard kind to see. The report prints whether the
mount said `calibrated`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

import camera_link as CL
import colour_fusion as CF
from colour_fusion import CameraMount, Intrinsics
from sensor_geom import quat_to_matrix, yaw_from_matrix
from tsdf_volume import IntegrateStats, Mesh, TSDFVolume, bilateral_depth

# The camera is trusted over the same window the live fusion trusts it over,
# so a mesh and the coloured cloud disagree about geometry only where they
# disagree about the room. `colour_fusion.MIN_RANGE_M` is the D455's spec
# minimum and is still waiting on `measure_near_field.py` to replace it with a
# measurement taken on the tank; when that table exists this moves with it,
# and it moves in ONE place because it is imported rather than retyped.
MIN_RANGE_M = CF.MIN_RANGE_M

# The live fusion trusts depth to 6 m because at that range the D455's 2%
# error is three 4 cm voxels and it is only being asked to CHOOSE A COLOUR.
# Geometry is a harder question than colour: at 6 m that same 2% is 12 cm,
# which at a 2 cm voxel is six voxels of thickness on a wall, and a surface
# integrated from many such frames comes out as a slab rather than a plane.
# 4 m is where 2% is 8 cm, four voxels, which the truncation band can still
# average into one surface. Raise it if a room is bigger than the camera can
# stand and accept the thicker walls, or drive closer.
MAX_RANGE_M = 4.0

DEFAULT_VOXEL_M = 0.02


class SessionError(Exception):
    """A session that cannot be reconstructed, said out loud."""


# --------------------------------------------------------------------------
# the pose, in full 6 DOF
# --------------------------------------------------------------------------

def chassis_from_pose6(pose6, lidar_offset=(0.0, 0.0),
                       yaw_align_rad: float = 0.0
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """(R_chassis, p_chassis) from one `pose6_levelled` row.

    `pose6` is (x, y, z, qx, qy, qz, qw): the levelled SENSOR position and the
    CHASSIS orientation. `lidar_offset` is (forward, left) from
    `sensor_geom.load_lidar_offset`, which is 2 DOF - the calibration measures
    a pivot circle in the plane and has nothing to say about height - so the
    third component is zero and that is a statement about the calibration
    rather than about the robot.

    The subtraction is in the CHASSIS frame, so it has to be rotated by the
    full orientation and not by yaw alone: with the tank pitched 5 degrees
    nose-down on a threshold, a 5.75 cm forward offset moves the chassis
    origin 5 mm in z, and using yaw only would leave that in the pose as a
    height error on everything the camera sees from there.

    -- AND THE ARM IS UN-ALIGNED FIRST, WHICH IS NOT OBVIOUS ---------------

    `yaw_align_rad` is the LiDAR mount yaw (-5.33 deg, CLAUDE.md 11.3 defect
    4) when the recording already folded it into the quaternion - which it
    does, and `meta.yaw_align_applied_to_pose6` says so.

    "The quaternion already carries the alignment, so do not apply it again"
    is true of the ORIENTATION and false of the LEVER ARM, and the difference
    is 5.4 mm on every frame. `control_node_v2._odom` rotates the LiDAR
    offset by the UNCORRECTED yaw and publishes the corrected one:

        yaw  = yaw_from_matrix(Rc)                    UNcorrected
        pose = xyz - Rz(yaw) @ off,  yaw + yaw_off    corrected

    so the corrected quaternion has to be UN-corrected again before the arm
    is subtracted, or the arm is swung 5.33 deg away from where the deployed
    stack swung it. Measured against `_odom` over the same poses:

        xyz - R(quat) @ off                        5.422 mm    wrong
        xyz - Rz(-yaw_off) @ R(quat) @ off         0.089 mm    this
        xyz - Rz(yaw(R(quat)) - yaw_off) @ off     0.000 mm    _odom's own

    The remaining 0.089 mm is the arm swinging with ROLL AND PITCH, which
    this 6 DOF form models and `_odom`'s planar form structurally cannot, so
    it is the part worth keeping rather than an error to chase. With roll and
    pitch at zero the three forms agree exactly.

    This is not a defensible physical choice - rotating a chassis-frame arm
    by an uncorrected heading is simply what the deployed code does - but it
    is the arithmetic that produced the `pose_xy_yaw` in the row, the cloud
    the mesh is overlaid on, and every drive this stack has been validated
    on. Matching it is what makes the mesh land on the cloud.

    Pass 0.0 when the alignment is NOT in the quaternion (an older session,
    `yaw_align_applied_to_pose6` false): there is then nothing to un-rotate,
    and `Session.calibrations()` reports which case a session is.
    """
    p6 = np.asarray(pose6, dtype=np.float64).reshape(7)
    r = quat_to_matrix(float(p6[3]), float(p6[4]), float(p6[5]), float(p6[6]))
    off = np.array([float(lidar_offset[0]), float(lidar_offset[1]), 0.0])
    return r, p6[:3] - (CF._rot_z(-float(yaw_align_rad)) @ r) @ off


def camera_pose_6dof(pose6, mount: CameraMount,
                     pan_left_deg: float = 0.0,
                     tilt_down_deg: float = 0.0,
                     lidar_offset=(0.0, 0.0),
                     yaw_align_rad: float = 0.0
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """(R, t): the camera OPTICAL frame's pose in the levelled odom frame.

    `R @ v_optical + t == v_odom`, the same contract
    `colour_fusion.camera_to_odom` returns and the same one
    `tsdf_volume.TSDFVolume.integrate` takes, so there is one meaning of "the
    camera pose" across the live path and this one.

    THIS IS THE 6 DOF VERSION OF `colour_fusion.camera_to_odom` AND IT MUST
    REDUCE TO IT. With roll = pitch = 0 and z = 0 the two agree to floating
    point, and `tests/test_session_to_mesh.py` group 1 pins that over a grid
    of yaw, pan and tilt. The 3 DOF version is deployed, driven and tested;
    disagreeing with it means this is wrong, not that it is better.

    The joint order is the mechanical order, copied deliberately from the
    3 DOF version's docstring rather than re-derived: PAN CARRIES TILT, so
    panning rotates the tilt axis with it, and applying tilt second in the
    world would tilt about an axis that has not moved.

    `pan_left_deg` is CCW from above, `tilt_down_deg` is positive downward.
    The sign is in the name because `box_inspect.GimbalSpec` writes tilt the
    other way round and this repo therefore holds both conventions.

    `yaw_align_rad` reaches only the LiDAR arm and never the orientation -
    see `chassis_from_pose6`, which is where the 5.4 mm lives.
    """
    r_ch, p_ch = chassis_from_pose6(pose6, lidar_offset, yaw_align_rad)
    pan = math.radians(float(pan_left_deg) + mount.pan_zero_deg)
    tilt = math.radians(float(tilt_down_deg) + mount.tilt_zero_deg)
    # Reused from colour_fusion so the two files cannot drift on what a
    # positive pan does. They are private there by name only; importing them
    # is what keeps ONE definition, which is section 13.2's rule.
    r_body = r_ch @ CF._rot_z(pan) @ CF._rot_y(tilt)
    base = np.array([mount.base_x_m, mount.base_y_m, mount.base_z_m])
    lever = np.array([mount.lever_x_m, mount.lever_y_m, mount.lever_z_m])
    t = p_ch + r_ch @ base + r_body @ lever
    return r_body @ CF._R_OPT_BODY.T, t


def level_to_floor(r_cam: np.ndarray, t_cam: np.ndarray, abc
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Put a camera pose onto the fitted floor, so that floor is z = 0.

    `abc` is one row's `floor_plane`: the floor is the set of points with
    `z = a*x + b*y + c`, in the same frame `pose6_levelled` is in.

    The transform is the RIGID one that takes that plane to z = 0 - a
    rotation of the plane's normal onto +Z, then a drop by the plane's
    perpendicular offset. See the module docstring for why it is rigid and
    not the shear the live cloud path uses.

    The rotation is built from the axis-angle that carries the normal to +Z,
    written out with Rodrigues rather than by composing a pitch and a roll,
    because "which of pitch and roll first" is a choice and a wrong choice
    here is a fraction of a degree of unexplained twist in every room. With
    the normal already at +Z - a perfectly level fit, which is what the
    synthetic sessions have - the axis is degenerate and the answer is the
    identity, so that case is taken first rather than divided by zero.
    """
    a, b, c = (float(v) for v in abc)
    n = np.array([-a, -b, 1.0])
    ln = float(np.linalg.norm(n))
    n = n / ln
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    sv = float(np.linalg.norm(v))
    if sv < 1e-12:
        r_f = np.eye(3)
    else:
        k = v / sv
        cth = float(np.dot(n, z))
        kx = np.array([[0.0, -k[2], k[1]],
                       [k[2], 0.0, -k[0]],
                       [-k[1], k[0], 0.0]])
        r_f = np.eye(3) + sv * kx + (1.0 - cth) * (kx @ kx)
    drop = np.array([0.0, 0.0, c / ln])
    return r_f @ r_cam, r_f @ np.asarray(t_cam, dtype=np.float64) - drop


# --------------------------------------------------------------------------
# the session on disk
# --------------------------------------------------------------------------

@dataclass
class SessionFrame:
    """One row of frames.jsonl, decoded on demand."""

    index: int
    row: Dict[str, Any]
    root: str

    @property
    def pose6(self) -> Optional[List[float]]:
        p = self.row.get("pose6_levelled")
        return None if p is None else [float(v) for v in p]

    @property
    def floor_plane(self) -> Optional[Tuple[float, float, float]]:
        """(a, b, c) of the floor at this frame, or None if none was fitted.

        Null is a REAL STATE - the first seconds of a run before the plane
        has converged, or a source running with the floor pinned - and not an
        error, so it is returned as None and counted rather than raised on.
        """
        f = self.row.get("floor_plane")
        if f is None:
            return None
        return (float(f[0]), float(f[1]), float(f[2]))

    def yaw_disagreement(self) -> Optional[float]:
        """`pose6`'s yaw minus `pose_xy_yaw`'s, radians in (-pi, pi], or None.

        THE INVARIANT. `control_node_v2._odom` stores the CHASSIS orientation
        in the quaternion, yaw alignment already folded in, and the same yaw
        in `pose_xy_yaw[2]`, so these agree to floating point BY
        CONSTRUCTION. A nonzero answer means one of exactly two things and
        both are worth stopping for: the session predates that fix and the
        two are 5.33 deg apart (`yaw_align_rad`, CLAUDE.md 11.3 defect 4), or
        something in the recording path has broken. Either way a
        reconstruction built on it comes out square, consistent, and rotated.
        """
        p6 = self.pose6
        xyy = self.row.get("pose_xy_yaw")
        if p6 is None or xyy is None:
            return None
        r = quat_to_matrix(p6[3], p6[4], p6[5], p6[6])
        d = yaw_from_matrix(r) - float(xyy[2])
        return (d + math.pi) % (2.0 * math.pi) - math.pi

    @property
    def intrinsics(self) -> Intrinsics:
        return Intrinsics.from_dict(self.row["intrinsics"])

    @property
    def angles(self) -> Tuple[float, float, bool]:
        """(pan_left_deg, tilt_down_deg, measured).

        `null` means NO GIMBAL WAS CONNECTED, which is a different thing from
        an angle of zero and is recorded as one (camera_link.Frame). A fixed
        camera is correctly reconstructed by treating it as zero; the third
        element says which of the two situations the session was in, so the
        report can name it instead of the reader having to assume.
        """
        p = self.row.get("pan_left_deg")
        t = self.row.get("tilt_down_deg")
        return (0.0 if p is None else float(p),
                0.0 if t is None else float(t),
                p is not None or t is not None)

    def images(self) -> Tuple[np.ndarray, np.ndarray]:
        """(depth_m float32, colour_bgr uint8), decoded from the raw parts.

        Decoded with `camera_link`'s own functions rather than with a second
        copy of cv2 and zstd calls, so a change to the wire format reaches
        this file for free. The depth is uint16 raw units on disk and the
        scale is a header field, exactly as `camera_link.encode_depth`
        insists: multiplying here is the only place the two meet.
        """
        intr = self.intrinsics
        with open(os.path.join(self.root, self.row["colour"]), "rb") as f:
            colour = CL.decode_colour(f.read())
        with open(os.path.join(self.root, self.row["depth"]), "rb") as f:
            z16 = CL.decode_depth(f.read(), intr.height, intr.width)
        depth = z16.astype(np.float32) * float(self.row["depth_scale"])
        return depth, colour


class Session:
    """A session directory: meta.json, frames.jsonl and the frame files."""

    def __init__(self, root: str):
        self.root = root
        mp = os.path.join(root, "meta.json")
        fp = os.path.join(root, "frames.jsonl")
        if not os.path.isfile(mp) or not os.path.isfile(fp):
            raise SessionError(
                f"{root} is not a camera session: it needs meta.json and "
                f"frames.jsonl beside a frames/ directory. "
                f"`camera_session.SessionRecorder` writes all three.")
        with open(mp, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.rows: List[Dict[str, Any]] = []
        with open(fp, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    self.rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # A session is flushed every frame and a crash can leave
                    # half a last line. Losing it is right; losing the whole
                    # session because of it is not.
                    print(f"[session] frames.jsonl line {ln + 1} is truncated,"
                          f" ignoring it and everything after")
                    break

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def mount(self) -> CameraMount:
        m = self.meta.get("mount")
        if not m:
            raise SessionError(
                "meta.json has no 'mount'. It is written by "
                "control_node_v3 from the live `colour_fusion.load_mount()`, "
                "so a session without one was recorded by something else and "
                "there is no honest default: pass --mount <file>.")
        return CameraMount.from_dict(m)

    def calibrations(self) -> Dict[str, Any]:
        """The calibrations the session was TAKEN with, from meta.json.

        `lidar_offset_m` and `yaw_align_rad` are recorded there precisely so a
        session is readable against its own numbers rather than against
        whatever the JSON files in the repo happen to say later. Older
        sessions predate the keys; those fall back to the live files and SAY
        SO, because a silent fallback to today's calibration is CLAUDE.md 18.1
        with the numbers instead of the name.
        """
        out: Dict[str, Any] = {"source": "meta.json"}
        if "lidar_offset_m" in self.meta:
            off = self.meta["lidar_offset_m"]
            out["lidar_offset"] = (float(off[0]), float(off[1]))
        else:
            from sensor_geom import load_lidar_offset
            print("[session] meta.json predates 'lidar_offset_m'; falling "
                  "back to the L2's tank_lidar_offset.json, which may not be "
                  "the number this session was recorded with")
            # The L2's, by name: every session from before that key was the
            # L2's, and the default set is the Mid-360's now (CLAUDE.md 44.1).
            out["lidar_offset"] = load_lidar_offset(sensor="l2")
            out["source"] = "tank_lidar_offset.json"
        out["yaw_align_rad"] = float(self.meta.get("yaw_align_rad", 0.0))
        # Default TRUE for an older session, because the alignment being in
        # the quaternion is the only behaviour that has ever shipped in a
        # recording; `yaw_disagreement` is what actually detects the
        # pre-fix case, from the data rather than from a key that might not
        # be there.
        out["yaw_in_quat"] = bool(
            self.meta.get("yaw_align_applied_to_pose6", True))
        return out

    def frames(self, every: int = 1, limit: int = 0) -> Iterator[SessionFrame]:
        for i, row in enumerate(self.rows):
            if every > 1 and (i % every):
                continue
            yield SessionFrame(i, row, self.root)
            if limit and (i // max(every, 1)) + 1 >= limit:
                return


# --------------------------------------------------------------------------
# the reconstruction
# --------------------------------------------------------------------------

@dataclass
class BuildReport:
    """Everything a reader needs to judge the mesh without opening it."""

    frames_total: int = 0
    frames_used: int = 0
    no_pose6: int = 0
    decode_errors: int = 0
    degraded_3dof: int = 0
    no_floor_plane: int = 0
    z_mode: str = "plane"
    yaw_mismatch_frames: int = 0
    yaw_mismatch_deg: float = 0.0
    gimbal_measured: int = 0
    calibrated_mount: bool = False
    voxel_m: float = 0.0
    blocks: int = 0
    voxels: int = 0
    volume_mb: float = 0.0
    peak_mb: float = 0.0
    integrate_s: float = 0.0
    extract_s: float = 0.0
    verts: int = 0
    tris: int = 0
    integ: IntegrateStats = None

    def as_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__
             if k != "integ"}
        d["integrate"] = self.integ.as_dict() if self.integ else {}
        return d

    def text(self) -> str:
        i = self.integ.as_dict() if self.integ else {}
        return "\n".join([
            f"  frames        {self.frames_used} used of {self.frames_total}"
            + (f", {self.no_pose6} with no 6 DOF pose" if self.no_pose6
               else "")
            + (f", {self.decode_errors} undecodable"
               if self.decode_errors else ""),
            f"  mount         {'CALIBRATED' if self.calibrated_mount else 'TAPE MEASUREMENTS - REALSENSE_PLAN 2.1'}",
            f"  gimbal        {'measured angles on ' + str(self.gimbal_measured) + ' frames' if self.gimbal_measured else 'no gimbal, angles treated as zero'}",
            f"  datum         z-mode {self.z_mode}"
            + (f", {self.no_floor_plane} frames had no floor plane"
               if self.no_floor_plane else
               (", every frame carried one" if self.z_mode == "plane"
                else "")),
            f"  yaw invariant "
            + ("holds on every frame" if not self.yaw_mismatch_frames else
               f"!! BROKEN on {self.yaw_mismatch_frames} frames, worst "
               f"{self.yaw_mismatch_deg:+.2f} deg"),
            f"  voxel         {self.voxel_m * 100:.1f} cm",
            f"  volume        {self.blocks} blocks, {self.voxels / 1e6:.2f} M "
            f"voxels, {self.volume_mb:.1f} MB",
            f"  depth used    {i.get('pixels_used', 0) / 1e6:.2f} M pixels of "
            f"{i.get('pixels', 0) / 1e6:.2f} M in range",
            f"  mesh          {self.verts} vertices, {self.tris} triangles",
            f"  time          integrate {self.integrate_s:.1f} s, extract "
            f"{self.extract_s:.1f} s",
            f"  peak rss      {self.peak_mb:.0f} MB",
        ])


def _peak_rss_mb() -> float:
    """Peak resident set, MB. 0.0 where the platform will not say.

    `resource.getrusage` reports `ru_maxrss` in KILOBYTES on Linux and in
    BYTES on macOS. Getting that backwards is a factor of 1024 in a number
    this file exists to report honestly, so the platform is checked rather
    than assumed.
    """
    try:
        import resource
    except ImportError:                                  # pragma: no cover
        return 0.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if sys.platform == "darwin" else rss / 1e3


def build_mesh(session: Session, *,
               voxel_m: float = DEFAULT_VOXEL_M,
               min_range_m: float = MIN_RANGE_M,
               max_range_m: float = MAX_RANGE_M,
               every: int = 1,
               limit: int = 0,
               bilateral: bool = True,
               min_weight: float = 1.0,
               mount: Optional[CameraMount] = None,
               lidar_offset: Tuple[float, float] = (0.0, 0.0),
               allow_3dof: bool = False,
               trunc_vox: float = 4.0,
               z_mode: str = "plane",
               progress: bool = True) -> Tuple[Mesh, BuildReport]:
    """Every posed frame in `session` into one mesh.

    `lidar_offset` defaults to the session's own recorded calibration when it
    is left at (0, 0) and the session has one.

    `z_mode` is "plane" - level each frame onto its own fitted floor - or
    "raw", which takes `pose6`'s z as it stands on FAST-LIO's origin. "raw" is
    the right answer only when nothing in the session has a floor plane and
    the origin happens to be the datum wanted; it is never the right answer
    for overlaying on the LiDAR cloud.
    """
    rep = BuildReport(frames_total=len(session), voxel_m=float(voxel_m),
                      z_mode=str(z_mode))
    if z_mode not in ("plane", "raw"):
        raise SessionError(f"z_mode must be 'plane' or 'raw', not {z_mode!r}")
    mnt = mount if mount is not None else session.mount
    # ONE read, because two would let the fallback warning print twice and,
    # worse, let the offset and the yaw alignment come from different places.
    cal = session.calibrations()
    if lidar_offset == (0.0, 0.0):
        lidar_offset = cal["lidar_offset"]
    # The alignment reaches the LEVER ARM only, and only when the recording
    # folded it into the quaternion. An older session has it in
    # `pose_xy_yaw` instead, so there is nothing to un-rotate and this is 0.
    yaw_align = cal["yaw_align_rad"] if cal["yaw_in_quat"] else 0.0
    worst_yaw = 0.0
    rep.calibrated_mount = bool(mnt.calibrated)
    vol = TSDFVolume(voxel_m, trunc_vox=trunc_vox)
    total = IntegrateStats()
    t0 = time.time()
    for fr in session.frames(every=every, limit=limit):
        p6 = fr.pose6
        if p6 is None:
            rep.no_pose6 += 1
            if not allow_3dof:
                continue
            xyy = fr.row.get("pose_xy_yaw")
            if xyy is None:
                continue
            # The 3 DOF fallback, and it is a DIFFERENT composition rather
            # than a padded one: `camera_to_odom` takes the CHASSIS pose and
            # the row's `pose_xy_yaw` already is the chassis, so no lidar
            # offset is subtracted here. Padding pose6 with zeros instead
            # would subtract the offset a second time and move every frame
            # 5.75 cm backwards.
            r_cam, t_cam = CF.camera_to_odom(
                (float(xyy[0]), float(xyy[1]), float(xyy[2])), mnt,
                *fr.angles[:2])
            rep.degraded_3dof += 1
        else:
            # THE INVARIANT, CHECKED ON EVERY FRAME. Both fields are already
            # parsed, so it costs nothing, and it is the only place a 5.33 deg
            # rotation of the entire room can still be caught before it is
            # baked into a mesh. 1e-6 rad is 0.00006 deg, far under any
            # rounding in the recorded row, which is written to 6 decimals.
            dy = fr.yaw_disagreement()
            if dy is not None and abs(dy) > 1e-6:
                rep.yaw_mismatch_frames += 1
                if abs(dy) > abs(worst_yaw):
                    worst_yaw = dy
            r_cam, t_cam = camera_pose_6dof(p6, mnt, *fr.angles[:2],
                                            lidar_offset=lidar_offset,
                                            yaw_align_rad=yaw_align)
            if z_mode == "plane":
                abc = fr.floor_plane
                if abc is None:
                    rep.no_floor_plane += 1
                else:
                    r_cam, t_cam = level_to_floor(r_cam, t_cam, abc)
        if fr.angles[2]:
            rep.gimbal_measured += 1
        try:
            depth, colour = fr.images()
        except (OSError, CL.WireError, KeyError) as e:
            rep.decode_errors += 1
            if rep.decode_errors <= 3:
                print(f"[session] frame {fr.index} will not decode: {e}")
            continue
        if bilateral:
            depth = bilateral_depth(depth)
        st = vol.integrate(depth, colour, fr.intrinsics, r_cam, t_cam,
                           min_range_m=min_range_m, max_range_m=max_range_m)
        total.add(st)
        rep.frames_used += 1
        if progress and (rep.frames_used % 25 == 0):
            print(f"  ... {rep.frames_used} frames, {len(vol)} blocks, "
                  f"{vol.memory_bytes() / 1e6:.0f} MB")
    rep.integrate_s = time.time() - t0
    rep.yaw_mismatch_deg = math.degrees(worst_yaw)
    if rep.yaw_mismatch_frames:
        ya = math.degrees(cal["yaw_align_rad"])
        print(f"\n!! THE YAW INVARIANT IS BROKEN on "
              f"{rep.yaw_mismatch_frames} frames: pose6's quaternion and "
              f"pose_xy_yaw disagree by up to {rep.yaw_mismatch_deg:+.3f} "
              f"deg.")
        if ya and abs(abs(rep.yaw_mismatch_deg) - abs(ya)) < 0.05:
            print(f"   That is meta.json's yaw_align_rad ({ya:+.3f} deg), so "
                  f"this session was recorded BEFORE the alignment was "
                  f"folded into the quaternion.")
            print("   The reconstruction below is rotated by that much. It is "
                  "not fixed here on purpose:")
            print("   guessing which of the two fields is the right one is "
                  "how a room ends up rotated silently.")
        else:
            print("   That is NOT meta.json's yaw_align_rad, so something in "
                  "the recording path is wrong rather than merely old.")

    if rep.frames_used == 0:
        raise SessionError(
            f"no frame in {session.root} could be placed: "
            f"{rep.no_pose6} of {rep.frames_total} carry a null "
            f"'pose6_levelled' and {rep.decode_errors} would not decode. "
            f"A session recorded without a 6 DOF estimate can be forced "
            f"through with --allow-3dof, which is a DEGRADED reconstruction "
            f"and says so in the report.")

    t1 = time.time()
    mesh = vol.extract_mesh(min_weight=min_weight)
    rep.extract_s = time.time() - t1
    rep.blocks = len(vol)
    rep.voxels = vol.voxels
    rep.volume_mb = vol.memory_bytes() / 1e6
    rep.verts = len(mesh)
    rep.tris = int(mesh.tris.shape[0])
    rep.integ = total
    rep.peak_mb = _peak_rss_mb()
    return mesh, rep


# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="a directory written by camera_session.py")
    ap.add_argument("--out", default=None,
                    help="output basename; default <session>/mesh")
    ap.add_argument("--voxel", type=float, default=DEFAULT_VOXEL_M,
                    help="voxel size in metres. 0.04 matches the LiDAR "
                         "cloud, 0.02 is the default, 0.01 wants a big "
                         "machine (default: %(default)s)")
    ap.add_argument("--min-range", type=float, default=MIN_RANGE_M,
                    help="metres (default: %(default)s)")
    ap.add_argument("--max-range", type=float, default=MAX_RANGE_M,
                    help="metres. Depth error is 2%% of range, so this is a "
                         "geometry decision (default: %(default)s)")
    ap.add_argument("--every", type=int, default=1,
                    help="use every Nth frame (default: %(default)s)")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N used frames, 0 for all")
    ap.add_argument("--min-weight", type=float, default=1.0,
                    help="observations a lattice point needs before it may "
                         "carry surface. Raise to 2-3 to drop single-frame "
                         "speckle (default: %(default)s)")
    ap.add_argument("--trunc-vox", type=float, default=4.0,
                    help="truncation band in voxels (default: %(default)s)")
    ap.add_argument("--no-bilateral", action="store_true",
                    help="skip the edge-preserving depth filter")
    ap.add_argument("--mount", default=None,
                    help="a tank_camera_mount.json to use INSTEAD of the one "
                         "recorded in the session. This is how an old "
                         "session is re-fused once the extrinsics are "
                         "finally calibrated")
    ap.add_argument("--lidar-offset", nargs=2, type=float,
                    metavar=("FORWARD", "LEFT"), default=None,
                    help="LiDAR offset from the rotation centre, metres. "
                         "Default is the session's own recorded "
                         "meta.lidar_offset_m")
    ap.add_argument("--z-mode", choices=("plane", "raw"), default="plane",
                    help="'plane' levels each frame onto its own recorded "
                         "floor_plane, which is the datum the LiDAR cloud "
                         "uses. 'raw' leaves pose6's z on FAST-LIO's origin "
                         "(default: %(default)s)")
    ap.add_argument("--allow-3dof", action="store_true",
                    help="reconstruct from pose_xy_yaw where no 6 DOF pose "
                         "was recorded. DEGRADED - see the module docstring")
    ap.add_argument("--no-glb", action="store_true", help="skip the .glb")
    ap.add_argument("--no-ply", action="store_true", help="skip the .ply")
    a = ap.parse_args(argv)

    try:
        s = Session(a.session)
    except SessionError as e:
        print(f"ERROR: {e}")
        return 2

    mount = None
    if a.mount:
        mount = CF.load_mount(a.mount)
    # (0, 0) is the "ask the session" sentinel, and `Session.calibrations`
    # falls back to the live JSON with a warning only for sessions that
    # predate `meta.lidar_offset_m`. Passing --lidar-offset overrides both.
    off = ((float(a.lidar_offset[0]), float(a.lidar_offset[1]))
           if a.lidar_offset is not None else (0.0, 0.0))

    print("=" * 74)
    print(f"SESSION TO MESH   {a.session}")
    print("=" * 74)
    print(f"  {len(s)} frames recorded, "
          f"started {s.meta.get('started_at', '?')}")
    if a.allow_3dof:
        print("  !! --allow-3dof: frames with no 6 DOF pose will be placed "
              "as if the tank were")
        print("     perfectly level and on the floor. Every surface they "
              "contribute carries the")
        print("     tank's real roll, pitch and z as error.")

    try:
        mesh, rep = build_mesh(
            s, voxel_m=a.voxel, min_range_m=a.min_range,
            max_range_m=a.max_range, every=max(1, a.every), limit=a.limit,
            bilateral=not a.no_bilateral, min_weight=a.min_weight,
            mount=mount, lidar_offset=off, allow_3dof=a.allow_3dof,
            trunc_vox=a.trunc_vox, z_mode=a.z_mode)
    except SessionError as e:
        print(f"ERROR: {e}")
        return 2

    lo, hi = mesh.bounds()
    print("\n" + rep.text())
    if len(mesh):
        print(f"  extent        {hi[0] - lo[0]:.2f} x {hi[1] - lo[1]:.2f} x "
              f"{hi[2] - lo[2]:.2f} m, floor at z = {lo[2]:+.3f}")
    if rep.degraded_3dof:
        print(f"  !! {rep.degraded_3dof} frames were placed from the 3 DOF "
              f"pose. This mesh is DEGRADED.")

    base = a.out or os.path.join(a.session, "mesh")
    os.makedirs(os.path.dirname(os.path.abspath(base)) or ".", exist_ok=True)
    written = []
    if not a.no_ply:
        written.append(mesh.write_ply(base + ".ply"))
    if not a.no_glb:
        written.append(mesh.write_glb(base + ".glb"))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(rep.as_dict(), f, indent=2)
    written.append(base + ".json")
    print("\n  wrote " + "\n        ".join(
        f"{p}  ({os.path.getsize(p) / 1e6:.1f} MB)" for p in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
