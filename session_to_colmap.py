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

# A voxel the camera never coloured has no colour to write. Mid grey, and
# the alternative - dropping it - is MEASURED to be worse rather than argued
# to be. Four arms on one 40-view synthetic room, identical seed, held-out
# PSNR, run on the DGX trainer 2026-09-05:
#
#   iters   true colour 30k   GREY 30k   random 30k   true colour, 6k pts
#     250        25.30          16.79      22.98            -
#    1000        31.78          29.20      29.76          27.81
#    3000        34.72          34.36      34.23          33.60
#
# Two things fall out. A WRONG INITIAL COLOUR IS A WARM START, NOT A
# CONSTRAINT: grey costs 8.5 dB at 250 steps and 0.36 dB at 3000, about 500
# to 750 iterations of delay, and RANDOM colour lands in the same place -
# which is the control that matters, because it says the optimiser is not
# exploiting the grey value, it is simply learning the colour. And DROPPING
# uncoloured points is strictly worse: the last column simulates "keep only
# what has colour" by initialising from 6k points instead of 30k, roughly
# what a first real capture would retain, and it is behind grey at every
# checkpoint from 1000 on. MISSING GEOMETRY COSTS MORE THAN WRONG COLOUR.
#
# Seeding the colour by projecting a voxel into the nearest recorded frame
# was considered and rejected on the same evidence: it can buy at most the
# 0.36 dB between the grey and true columns, and it introduces a way to be
# confidently wrong - a voxel projected into a frame that does not actually
# see it takes the colour of whatever is in front of it, and that error is
# systematic and correlated across neighbouring voxels where grey is merely
# uninformative.
#
# NOT MEASURED, and it used to be asserted here: that black would be worse
# than grey because it biases the early fit toward pruning. The random-colour
# arm makes that unlikely - the initial value barely matters by 1000 steps -
# so it is withdrawn rather than left standing as a reason nobody checked.
# Grey stays because it is the honest midpoint, not because black was tested.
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


# FAST-LIO's own INTERNAL lag - how stale its published pose is - and the
# reason a reconstruction must not use the pose the live path used.
#
# A pose stamped T describes where the robot was at T - lag. The live colour
# path wants exactly that, because it colours geometry registered at the same
# stale pose and the two errors cancel (CLAUDE.md 27.3). A reconstruction has
# the opposite requirement: the images must agree with EACH OTHER, and the
# error does not cancel because it scales with the speed at that instant. So
# the pose belonging to a frame shuttered at `t` is the one published at
# `t + lag`, and that is a lookup FORWARD, which is why it needs the pose
# track rather than the sample the recorder resolved.
#
# 0.25 s is the value HANDOFF_ROOMS.md 2 measured at, +0.69 dB on a real
# reconstruction (`capture_study/results_table.txt`, cs_base 20.33 ->
# cs_lead25 21.02). It agrees with `control_node_v3.POSE_LEAD_S` = 0.24,
# which is the same quantity read off the driving stack, and `verify_fixlists`
# pins the two together rather than letting them drift.
#
# THE OTHER MEASUREMENTS OF THIS QUANTITY DISAGREE, and the spread is honest
# rather than hidden: 126 ms (CLAUDE.md 23.4, six segments), 160 ms
# (driftwatch, interior minimum), 204 ms (capture_study pose refinement),
# 254 ms (CLAUDE.md 21.3). Getting it wrong costs some of the gain and cannot
# invert it - the correction is monotone in the lag over this range - so this
# is a knob with a measured setting, not a constant that has to be exact.
# Re-derive it with `capture_study/eval_lead.py`, which sweeps -0.10 to 0.40.
DEFAULT_POSE_LEAD_S = 0.25


class PoseTrack:
    """The 6 DOF pose stream from `poses.jsonl`, interpolable at any instant.

    WHY THIS RATHER THAN THE PER-FRAME SAMPLE. `frames.jsonl` carries the pose
    the recorder RESOLVED for each frame, at the shutter. That is the right
    record of what the live path did and it is the wrong input for a
    reconstruction, which needs the pose at `shutter + lag` - an instant the
    per-frame samples only bracket by accident. HANDOFF_ROOMS.md 2 records the
    +0.69 dB as a LOWER BOUND for exactly this reason: the measurement had to
    interpolate across 0.85 s gaps between frames. At the 40 Hz this reads,
    the gaps are 25 ms.

    Interpolation follows `camera_client.Pose6Buffer.at` deliberately, so the
    offline pass and the live path cannot disagree about what a pose BETWEEN
    two samples is: position lerps, orientation lerps as a quaternion with the
    neighbours' SIGNS ALIGNED FIRST, and a gap wider than the limit refuses
    rather than returning a nearest neighbour. q and -q are the same rotation,
    so two consecutive FAST-LIO samples can straddle a sign flip and lerping
    across one takes the short way round the wrong side of the sphere.
    """

    def __init__(self, t: np.ndarray, p: np.ndarray, q: np.ndarray):
        self.t = np.asarray(t, dtype=np.float64)
        self.p = np.asarray(p, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float64)
        if self.t.size and np.any(np.diff(self.t) < 0.0):
            order = np.argsort(self.t, kind="stable")
            self.t, self.p, self.q = self.t[order], self.p[order], self.q[order]

    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def span(self) -> Tuple[float, float]:
        if not len(self):
            return (0.0, 0.0)
        return (float(self.t[0]), float(self.t[-1]))

    def at(self, t: float, max_gap_s: float) -> Optional[List[float]]:
        """(x, y, z, qx, qy, qz, qw) at `t`, or None."""
        n = len(self)
        if n < 2 or t < self.t[0] or t > self.t[-1]:
            return None
        j = int(np.searchsorted(self.t, t))
        if j == 0:
            j = 1
        i0, i1 = j - 1, j
        t0, t1 = float(self.t[i0]), float(self.t[i1])
        if (t1 - t0) > max_gap_s:
            return None
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        pos = self.p[i0] + (self.p[i1] - self.p[i0]) * a
        q0, q1 = self.q[i0], self.q[i1]
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        q = q0 + (q1 - q0) * a
        nq = float(np.linalg.norm(q))
        if nq <= 0.0:
            return None
        q = q / nq
        return [float(pos[0]), float(pos[1]), float(pos[2]),
                float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def load_pose_track(root: str) -> Optional[PoseTrack]:
    """`poses.jsonl` if the session has one, else None.

    None is a session recorded before `SESSION_VERSION` 2 and is not an
    error - it is why `pose_frames` falls back to the per-frame sample and
    says so, rather than refusing a session that converted fine yesterday.
    """
    path = os.path.join(root, "poses.jsonl")
    if not os.path.isfile(path):
        return None
    ts: List[float] = []
    ps: List[List[float]] = []
    qs: List[List[float]] = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for n, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            # Same rule as frames.jsonl: a truncated LAST line is a crash and
            # everything before it is good; anywhere else the file cannot be
            # trusted. `write_poses` buffers rather than flushing per row, so
            # a partial tail here is the ordinary shape of a hard kill.
            if n == len(lines):
                print(f"[session] poses.jsonl line {n} is truncated. Using "
                      f"the {len(ts)} complete rows before it.")
                break
            raise SessionError(f"poses.jsonl line {n}: {e}") from None
        try:
            ts.append(float(row["t"]))
            ps.append([float(v) for v in row["p"]])
            qs.append([float(v) for v in row["q"]])
        except (KeyError, TypeError, ValueError) as e:
            raise SessionError(f"poses.jsonl line {n}: {e}") from None
    if len(ts) < 2:
        return None
    return PoseTrack(np.array(ts), np.array(ps), np.array(qs))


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
        # sensor="l2": a session from before the meta keys was recorded on the
        # L2, so its files are the L2's, whichever sensor is fitted now
        # (sensor_geom.SENSOR_CALIB_FILES, CLAUDE.md 44.1).
        off, src["off"] = load_lidar_offset(sensor="l2"), "tank_lidar_offset.json (NOT "
        src["off"] += "the capture's - this session predates recording it)"
    if yaw_offset_rad is not None:
        yaw, src["yaw"] = float(yaw_offset_rad), "--yaw-offset-deg"
    elif meta.get("yaw_align_rad") is not None:
        yaw, src["yaw"] = float(meta["yaw_align_rad"]), "meta.json"
    else:
        yaw, src["yaw"] = load_yaw_offset(sensor="l2"), "tank_yaw_align.json (NOT the "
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


def _roll_optical(deg: float) -> np.ndarray:
    """A rotation about the camera's OWN optical +Z (forward) axis.

    THE SIGN IS DEFINED BY THE INSTRUMENT, not by a name, because the
    instrument already exists and prints one number. `measure_camera_tilt.py`
    fits the floor plane in the optical frame and reports
    `roll = asin(-n[0])`, which works out to exactly this rotation angle:
    a camera rolled by +phi about optical +Z sees the world-up vector
    (0, -1, 0) as (-sin phi, -cos phi, 0), so its `-n[0]` IS phi. Pass that
    line's value in, sign included, and nothing has to be translated.

    Geometrically, +phi raises the LEFT side of the image, so the -3.76 deg
    that tool measured on this robot is the left side DOWN, which is what its
    own note says.
    """
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_pose_6dof(r_chassis: np.ndarray,
                     p_chassis: np.ndarray,
                     mount: CameraMount,
                     pan_left_deg: float = 0.0,
                     tilt_down_deg: float = 0.0,
                     roll_deg: float = 0.0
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

    `roll_deg` IS THE ONE TERM THIS FILE HAS AND THE LIVE FUSION DOES NOT.
    `CameraMount` carries a pan and a tilt zero and no third angle, and
    `load_mount`'s docstring says to add one when a calibration residual shows
    it. One has: `measure_camera_tilt.py` measured -3.76 deg, sd 0.03, on
    2026-09-05, and `tank_camera_mount.json`'s own note records it as
    uncorrected. It matters far more here than it does for the occupancy map,
    because a roll is a rotation about the VIEW axis: it does not partly
    cancel between views the way a constant translation can, so every frame's
    pixels sit rotated against the geometry and the only way a splat fit can
    absorb that is by smearing. At 3 m it is 6.6 cm at the frame edges,
    against a 4 cm voxel - the edge of every frame disagreeing with the
    initialisation by more than its own spacing.

    IT DEFAULTS TO ZERO, so the reduction to `camera_to_odom` is untouched
    and the default output is bit-identical to a build without this term. It
    is applied LAST, on the optical frame, because that is where the error
    physically is: the camera is rotated on its own mount about its own lens
    axis, after pan and tilt have aimed it.

    Correcting it here while the LIVE fusion does not means a `--cloud`
    whose voxel colours were assigned through the uncorrected chain is now
    being viewed through a corrected one, so `self_check_colour` will read
    slightly WORSE, by about the roll's own pixel error. That is the
    measurement showing you a real disagreement rather than a regression.
    """
    pan = math.radians(float(pan_left_deg) + mount.pan_zero_deg)
    tilt = math.radians(float(tilt_down_deg) + mount.tilt_zero_deg)
    r_body = r_chassis @ CF._rot_z(pan) @ CF._rot_y(tilt)
    lever = np.array([mount.lever_x_m, mount.lever_y_m, mount.lever_z_m])
    base = np.array([mount.base_x_m, mount.base_y_m, mount.base_z_m])
    t = np.asarray(p_chassis, dtype=np.float64) + r_chassis @ base \
        + r_body @ lever
    r_opt = r_body @ CF._R_OPT_BODY.T
    if roll_deg:
        r_opt = r_opt @ _roll_optical(roll_deg)
    return r_opt, t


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
                 "depth_scale", "r_wc", "t_wc", "row", "undist")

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
        # Set by `convert` when the session's own coefficients say the stream
        # is not a pinhole. EVERY reader of these pixels goes through
        # `read_colour`/`read_depth`, so `intr` and the pixels can never
        # disagree about which camera they describe - which they would the
        # moment one consumer read the file directly.
        self.undist = None

    def read_colour(self) -> np.ndarray:
        """The colour image as BGR, undistorted if this frame is."""
        with open(self.colour_path, "rb") as f:
            bgr = CL.decode_colour(f.read())
        return bgr if self.undist is None else self.undist.apply(bgr)

    def read_depth(self) -> Optional[np.ndarray]:
        """The uint16 depth image, undistorted if this frame is, or None.

        NEAREST, not bilinear. Interpolating depth across a silhouette
        invents a surface at the average of the near and far side, which is a
        floater in the reconstruction - the same reason `colour_fusion`
        refuses a voxel at a depth EDGE rather than sampling across it. It
        also keeps invalid zeros exactly zero instead of smearing them into
        plausible short ranges.
        """
        if self.depth_path is None:
            return None
        with open(self.depth_path, "rb") as f:
            z16 = CL.decode_depth(f.read(), self.intr.height, self.intr.width)
        return z16 if self.undist is None else self.undist.apply_depth(z16)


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
                roll_deg: float = 0.0,
                track: Optional[PoseTrack] = None,
                pose_lead_s: float = 0.0,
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
    led = 0                     # rows placed from the track at shutter + lead
    lead_gap = 0.0              # how far a track lookup may interpolate
    if track is not None and pose_lead_s != 0.0:
        # The recorder's own gate, because this reads the recorder's own
        # stream. Importing it keeps one definition rather than two numbers
        # that agree today.
        from camera_client import MAX_RECORD_POSE_GAP_S as lead_gap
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

        # THE LEAD, AND IT IS APPLIED HERE - AFTER the cross-check above and
        # before the composition below. See DEFAULT_POSE_LEAD_S: the pose
        # belonging to a frame shuttered at `t` is the one published at
        # `t + lag`, so this is a LOOKUP, not an extrapolation, and it needs
        # the track rather than the sample the recorder resolved.
        #
        # THE ORDER IS LOAD BEARING. `pose_xy_yaw` and `pose6_levelled` come
        # from ONE odom sample at the SHUTTER and agree to 1e-6 by
        # construction, which is what the check above tests. A led pose is a
        # DIFFERENT instant and legitimately disagrees with `pose_xy_yaw` by
        # the motion over the lead - up to V_MAX * 0.25 = 7.7 cm and
        # W_MAX * 0.25 = 0.5 rad. Leading first would fire `pose_disagree` on
        # every frame and refuse the whole session, and it would look exactly
        # like a recorder that had lost its calibration.
        #
        # A row the track cannot serve KEEPS ITS OWN SAMPLE rather than being
        # refused: the fallback is the uncorrected pose, which is what every
        # conversion before this used, so the worst case per frame is the old
        # behaviour and never a lost frame. `pose_lead_used` says how many
        # actually got the correction rather than leaving it to be assumed.
        if track is not None and pose_lead_s != 0.0:
            t_node = r.get("t_node_s")
            if t_node is not None:
                got = track.at(float(t_node) + pose_lead_s, lead_gap)
                if got is not None:
                    try:
                        r_chassis, p_chassis = chassis_from_pose6(got, geo)
                        led += 1
                    except SessionError:
                        # Keep the shutter pose. A track sample that will not
                        # compose is a bad sample, not a bad frame.
                        pass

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
        r_wc, t_wc = camera_pose_6dof(r_chassis, p_chassis, mount, pan, tilt,
                                      roll_deg)
        out.append(PosedFrame(
            index=int(r.get("i", len(out))),
            name=os.path.basename(r.get("colour", f"{len(out):06d}.jpg")),
            colour_path=cpath,
            depth_path=dpath if os.path.isfile(dpath) else None,
            intr=intr,
            depth_scale=float(r.get("depth_scale", CL.DEFAULT_DEPTH_SCALE)),
            r_wc=r_wc, t_wc=t_wc, row=r))
    agree = {"worst_xy_m": worst_xy, "worst_yaw_rad": worst_yaw,
             "floor_planes_used": used_planes, "pose_lead_used": led,
             "pose_lead_s": pose_lead_s if track is not None else 0.0}
    return out, ref, agree


# --------------------------------------------------------------------------
# the sparse point initialisation
# --------------------------------------------------------------------------

def points_from_cloud(path: str, max_points: int, rng: np.random.Generator
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                 Dict[str, int]]:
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
    needs help with. The third return is which points carry a REAL colour;
    only those can be used by `self_check_colour`, since a grey placeholder
    would score as a frame error.
    """
    from cloud_map import CloudMap
    cm = CloudMap.from_file(path)
    xyz = cm.points()
    rgb, conf = cm.colours()
    rgb = np.asarray(rgb, dtype=np.uint8).copy()
    real = np.asarray(conf) > 0
    uncoloured = int((~real).sum())
    rgb[~real] = np.array(UNCOLOURED_RGB, dtype=np.uint8)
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
        xyz, rgb, real = xyz[keep], rgb[keep], real[keep]
    return xyz, rgb, real, info


def points_from_depth(frames: Sequence[PosedFrame], max_points: int,
                      rng: np.random.Generator, stride: int = DEPTH_STRIDE
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                 Dict[str, int]]:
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
        z16 = fr.read_depth()
        bgr = fr.read_colour()
        if z16 is None:
            continue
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
                np.zeros(0, bool),
                {"frames_used": 0, "raw": 0, "dropped_cap": 0})
    xyz = np.concatenate(xs, axis=0)
    rgb = np.concatenate(cs, axis=0)
    info = {"frames_used": used, "raw": int(xyz.shape[0]), "dropped_cap": 0}
    if xyz.shape[0] > max_points:
        keep = rng.choice(xyz.shape[0], size=max_points, replace=False)
        keep.sort()
        info["dropped_cap"] = int(xyz.shape[0] - max_points)
        xyz, rgb = xyz[keep], rgb[keep]
    # Every deprojected point was sampled from a real pixel, so all of them
    # carry a real colour.
    return xyz, rgb, np.ones(xyz.shape[0], bool), info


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

    ALWAYS PINHOLE, and that is now a statement about the TRAINER rather than
    about the camera. Every splatting trainer in circulation projects with a
    pinhole and IGNORES distortion coefficients, warning loudly when it sees
    them, so declaring OPENCV would move nothing - the PIXELS have to move.
    `convert` therefore undistorts the images when the session's own
    intrinsics report real coefficients, and hands this the undistorted
    camera; see `distortion_of` and `Undistorter`.

    This docstring used to assert that the D455's colour stream "is rectified
    by the SDK and reports zero distortion coefficients". That may be true of
    a given stream and it is not something this file should believe: the
    session records what the camera reported, and `distortion_of` reads it.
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


# --------------------------------------------------------------------------
# the self-check the trainer's own author asked for
# --------------------------------------------------------------------------

# The bar, from the DGX trainer's author: a correct synthetic scene scores
# 0.018 mean absolute error on this test and "anything above ~0.15 means the
# poses and points are not in the same frame". A real capture sits between
# the two - JPEG loss, the running mean a voxel's colour is, and the camera
# seeing a surface from a different angle than the point was coloured from
# all cost something - so this WARNS at 0.15 rather than refusing, and prints
# the number either way.
SELF_CHECK_WARN = 0.15
SELF_CHECK_IMAGES = 8


def self_check_colour(frames: Sequence[PosedFrame],
                      xyz: np.ndarray,
                      rgb: np.ndarray,
                      real: np.ndarray,
                      n_images: int = SELF_CHECK_IMAGES,
                      ) -> Dict[str, Any]:
    """Project the points into a few images and compare the colours.

    WHY THIS IS THE RIGHT CHECK AND NOT ANOTHER GEOMETRY ASSERTION: it is the
    only thing in this file that tests the POSES AND THE POINTS TOGETHER.
    Every other check here is internally consistent by construction - a
    converter that put the whole room a metre to the left would pass all of
    them, because it would reproject perfectly into its own wrong poses. This
    one cannot: the pixel colours come from the camera and the point colours
    came from somewhere else, so they only agree if both are in the same
    frame at the same scale.

    That is the failure the trainer's author names as the most common way to
    produce a dataset that trains to grey fog, and it costs two seconds here
    against half an hour of GPU.

    Nearest point per pixel, which is a z-buffer: without it a point on the
    wall behind a box is compared against the box's pixel and the score is
    dominated by occlusion rather than by frame error.

    WHAT IT CANNOT SEE, because it is a projection: an error that does not
    move anything in the image. Measured on a deliberately weak scene - four
    cameras all facing ONE textured wall - sliding the cloud 0.4 m along that
    common view axis scores 0.103 and a 15 percent scale scores 0.072, both
    under the bar, while the same 0.4 m SIDEWAYS scores 0.317 and the
    5.33 deg yaw alignment applied twice scores 0.218. A real room is several
    surfaces at several depths, where a depth error does move pixels, so this
    is the worst case rather than the expected one. Do not read a passing
    score on a single flat wall as proof of scale.
    """
    out: Dict[str, Any] = {"images": 0, "samples": 0, "mae": None}
    if xyz.shape[0] == 0 or not len(frames):
        out["skipped"] = "no points"
        return out
    keep = np.asarray(real, bool)
    if not keep.any():
        # Grey placeholders would score as a frame error, so a cloud with no
        # camera colour in it cannot be checked this way. Saying so is the
        # honest answer; scoring it would be a false alarm, and CLAUDE.md
        # 16.12 is the record of what a false-alarming check does to an
        # operator.
        out["skipped"] = "no point carries a camera colour"
        return out
    p = xyz[keep]
    c = rgb[keep].astype(np.float64)

    step = max(1, len(frames) // max(1, n_images))
    errs: List[float] = []
    n_used = 0
    n_samp = 0
    for fr in frames[::step][:n_images]:
        img = fr.read_colour()[:, :, ::-1].astype(np.float64)
        if img.shape[:2] != (fr.intr.height, fr.intr.width):
            continue
        r_cw = fr.r_wc.T
        p_cam = (p - fr.t_wc[None, :]) @ fr.r_wc
        live = p_cam[:, 2] > 1e-6
        if not live.any():
            continue
        pc, cc = p_cam[live], c[live]
        u = np.round(fr.intr.fx * pc[:, 0] / pc[:, 2] + fr.intr.ppx)
        v = np.round(fr.intr.fy * pc[:, 1] / pc[:, 2] + fr.intr.ppy)
        on = ((u >= 0) & (u < fr.intr.width) & (v >= 0) & (v < fr.intr.height))
        if not on.any():
            continue
        u, v, z, cc = (u[on].astype(np.int64), v[on].astype(np.int64),
                       pc[on, 2], cc[on])
        # Z-BUFFER: sort by (pixel, depth) and keep the first of each pixel.
        pix = v * fr.intr.width + u
        order = np.lexsort((z, pix))
        pix, z, cc = pix[order], z[order], cc[order]
        first = np.ones(pix.size, bool)
        first[1:] = pix[1:] != pix[:-1]
        pix, cc = pix[first], cc[first]
        got = img.reshape(-1, 3)[pix]
        errs.append(float(np.abs(got - cc).mean() / 255.0))
        n_used += 1
        n_samp += int(pix.size)
    if not errs:
        out["skipped"] = "no point projected into any sampled image"
        return out
    out.update({"images": n_used, "samples": n_samp,
                "mae": float(np.mean(errs)),
                "worst_image_mae": float(np.max(errs))})
    return out


# The range window a point-to-camera distance has to sit in to be physically
# possible. Both ends are DERIVED rather than chosen: nothing can be nearer
# than the D455's own minimum depth, because `colour_fusion` refuses to
# colour inside it and no depth deprojection produces one either; and nothing
# can be further than the LiDAR's own maximum range, because every voxel in
# the cloud was measured by it. A value outside either is not a marginal
# reading, it is arithmetic that has gone wrong.
SANITY_MIN_M = CF.MIN_RANGE_M
# A COPY of `cloud_map.MAX_RANGE_M`, not an import: that module is loaded
# lazily here so a conversion with no --cloud never pays for it. A copy that
# nothing compares is a copy that goes stale, so the test pins the two equal.
SANITY_MAX_M = 12.0

# The bounding box of a believable indoor capture, longest side. This replaces
# a "points too close to a camera" test that was unsound for a MOVING camera
# (see scale_report). A gross scale error - a cloud in centimetres against
# poses in metres, or the reverse - moves this by 100x and cannot hide in it,
# while an honest room or warehouse sits comfortably inside. Deliberately very
# wide: this catches the catastrophe, and `self_check_colour` is the test that
# catches a 15 percent error.
SANITY_ROOM_MIN_M = 0.5
SANITY_ROOM_MAX_M = 60.0


def check_scale(frames: Sequence[PosedFrame], xyz: np.ndarray
                ) -> Dict[str, Any]:
    """Is the cloud a physically possible distance from the cameras?

    THIS DOES NOT GO THROUGH A PROJECTION, and that is the whole reason it
    exists beside `self_check_colour`. A projection cannot see an error that
    does not move pixels: on a capture where every view faces one wall,
    sliding the cloud along that common axis or scaling it about the origin
    barely moves a pixel and scores clean. This is a metric test on the same
    two things - it asks how far the points are from the cameras and whether
    that is a distance the sensors could have produced.

    It is deliberately a WIDE bracket rather than a tight one. It catches the
    gross failure - a cloud in centimetres against poses in metres puts every
    point 100x too far out, and a room 40 m across is not a room - and it
    says nothing about a 15 percent error, which is what `self_check_colour`
    is for. Two cheap checks with different blind spots beat one that claims
    to cover both.

    The bounding box goes in the report because the trainer's author asked
    for it: the initial gaussian scale is derived from a k-NN distance, so a
    4 cm voxel spacing is fine for a 6 x 5 m room and would be thin for a
    much larger one at the same voxel budget, and he can only say which from
    the numbers.
    """
    out: Dict[str, Any] = {"points": int(xyz.shape[0])}
    if xyz.shape[0] == 0 or not len(frames):
        out["skipped"] = "no points or no cameras"
        return out
    c = np.array([f.t_wc for f in frames])
    # Nearest camera centre per point. Chunked so a 200k x 200 pair matrix is
    # never built: this is a diagnostic and must not be the reason a
    # conversion needs a gigabyte.
    near = np.empty(xyz.shape[0], dtype=np.float64)
    step = 20000
    for i in range(0, xyz.shape[0], step):
        blk = xyz[i:i + step]
        d = np.linalg.norm(blk[:, None, :] - c[None, :, :], axis=2)
        near[i:i + step] = d.min(axis=1)
    lo = np.percentile(near, 1)
    hi = np.percentile(near, 99)
    bb_min = xyz.min(axis=0)
    bb_max = xyz.max(axis=0)
    out.update({
        "near_p1_m": float(lo), "near_median_m": float(np.median(near)),
        "near_p99_m": float(hi), "near_max_m": float(near.max()),
        "room_m": [float(v) for v in (bb_max - bb_min)],
        "track_m": [float(v) for v in (c.max(axis=0) - c.min(axis=0))],
        "impossible_far": int((near > SANITY_MAX_M).sum()),
    })
    # THERE IS NO "IMPOSSIBLE NEAR" TEST, AND THE ONE THAT WAS HERE WAS WRONG.
    #
    # It counted points nearer than MIN_RANGE_M to the NEAREST camera and
    # called that proof the points and poses were in different frames. On the
    # first real session it fired on 41393 of 200000 points and said exactly
    # that, about a conversion that was correct.
    #
    # The min-range bound binds on the camera that OBSERVED a point, not on
    # every camera that ever existed. `points_from_depth` already filters each
    # frame's depth to (MIN_RANGE_M, MAX_RANGE_M), so a point is within range
    # of its observer BY CONSTRUCTION - and then the tank drives on. Push it
    # two metres and a wall seen at 0.6 m from an early pose is 0.3 m from a
    # later one, which is not an error, it is what moving means. The better
    # the coverage, the more the old test fired.
    #
    # It is not salvageable by checking against the observing camera either,
    # since that is the tautology above. The FAR half survives and is kept: a
    # point further than SANITY_MAX_M from EVERY camera is one no camera could
    # have seen at any range, whoever observed it.
    #
    # What the near half was reaching for - a gross scale error - is caught by
    # the bounding box instead, which is scale-sensitive and has no such
    # ambiguity. A cloud in centimetres against poses in metres does not make
    # a 100x too-small room look like a room.
    span = float(np.max(bb_max - bb_min))
    out["room_span_m"] = span
    out["ok"] = (out["impossible_far"] == 0
                 and SANITY_ROOM_MIN_M <= span <= SANITY_ROOM_MAX_M)
    return out


# --------------------------------------------------------------------------
# the binary model, byte for byte per the trainer's own spec
# --------------------------------------------------------------------------

# COLMAP model ids. Only the undistorted models are emitted, because the
# trainer IGNORES distortion coefficients and warns loudly when it sees them.
# Emitting OPENCV with real coefficients and hoping is the thing that quietly
# supervises the wrong pixels - so where a session reports real coefficients
# the IMAGES are rewritten instead (see `Undistorter`) and what is declared
# here is the undistorted camera, which is a true pinhole by construction.
MODEL_PINHOLE = 1


def _write_bin(path: str, chunks: List[bytes]) -> None:
    with open(path, "wb") as f:
        for c in chunks:
            f.write(c)


def write_model_bin(sparse: str, frames: Sequence[PosedFrame],
                    cam_ids: Dict[Tuple, int],
                    xyz: np.ndarray, rgb: np.ndarray) -> None:
    """`cameras.bin`, `images.bin`, `points3D.bin`. Little-endian throughout.

    ONE FORM IS EMITTED, NOT BOTH, on the trainer author's instruction: a
    directory holding both a .txt and a .bin is a directory where nobody can
    say which one was read, and they can disagree.

    The layout is the trainer's own spec and the test round-trips every field
    through an INDEPENDENT reader rather than through these functions, so a
    struct string that is wrong in both directions cannot pass.
    """
    import struct

    cams = [struct.pack("<Q", len(cam_ids))]
    for k, cid in sorted(cam_ids.items(), key=lambda kv: kv[1]):
        w, h, fx, fy, cx, cy = k
        cams.append(struct.pack("<iiQQ", cid, MODEL_PINHOLE, w, h))
        cams.append(struct.pack("<4d", fx, fy, cx, cy))
    _write_bin(os.path.join(sparse, "cameras.bin"), cams)

    imgs = [struct.pack("<Q", len(frames))]
    for i, fr in enumerate(frames, 1):
        (qw, qx, qy, qz), t = world_to_camera(fr.r_wc, fr.t_wc)
        imgs.append(struct.pack("<i", i))
        imgs.append(struct.pack("<7d", qw, qx, qy, qz, t[0], t[1], t[2]))
        imgs.append(struct.pack("<i", cam_ids[_camera_key(fr.intr)]))
        # NUL-TERMINATED, and the name is joined to <scene>/images/ verbatim.
        imgs.append(fr.name.encode("utf-8") + b"\x00")
        imgs.append(struct.pack("<Q", 0))       # no 2D observations
    _write_bin(os.path.join(sparse, "images.bin"), imgs)

    pts = [struct.pack("<Q", xyz.shape[0])]
    for i in range(xyz.shape[0]):
        pts.append(struct.pack("<Q", i + 1))
        pts.append(struct.pack("<3d", *[float(v) for v in xyz[i]]))
        pts.append(struct.pack("<3B", *[int(v) for v in rgb[i]]))
        pts.append(struct.pack("<d", 0.0))      # error, written and unused
        pts.append(struct.pack("<Q", 0))        # empty track
    _write_bin(os.path.join(sparse, "points3D.bin"), pts)


def check_images_match(frames: Sequence[PosedFrame]) -> Dict[str, Any]:
    """Do the declared intrinsics match the pixels that will be supervised?

    The trainer RESIZES an image whose size disagrees with `cameras.bin`
    rather than refusing, and then every intrinsic is wrong for the pixels
    being trained on - a silent, plausible-looking blur. The sizes come off
    the camera on every frame and `camera_link.encode_frame` already refuses
    a mismatch, so this should never fire; it costs one JPEG header per
    frame and it is the difference between believing that and knowing it.
    """
    bad = []
    for fr in frames:
        with open(fr.colour_path, "rb") as f:
            img = CL.decode_colour(f.read())
        if img.shape[:2] != (fr.intr.height, fr.intr.width):
            bad.append(f"{fr.name}: file {img.shape[1]}x{img.shape[0]}, "
                       f"intrinsics {fr.intr.width}x{fr.intr.height}")
    return {"checked": len(frames), "mismatched": bad}


# --------------------------------------------------------------------------
# lens distortion
# --------------------------------------------------------------------------

# Below this every coefficient is treated as zero and the stream is a true
# pinhole. It is a FLOAT COMPARISON GUARD, not a tolerance on the physics:
# librealsense reports exact 0.0 for a rectified stream, and the D455's real
# coefficients are of order 1e-2 to 1e-1, so anything in between is a number
# nobody meant. Nothing is undistorted on the strength of a 1e-9.
DISTORTION_EPS = 1e-9


def distortion_of(meta: Dict[str, Any],
                  rows: Sequence[Dict[str, Any]]) -> Tuple[str, List[float]]:
    """`(model, coeffs)` as the CAMERA reported them, or `("none", [])`.

    -- WHY THIS IS READ AND NOT ASSERTED ----------------------------------

    Two files in this tree stated OPPOSITE facts about this camera, and both
    read as settled:

        session_to_colmap.write_cameras   "the D455's colour stream is
                                           rectified by the SDK and reports
                                           zero distortion coefficients"
        capture_study/undistort.py        "the D455 colour stream is
                                           inverse_brown_conrady with real
                                           coefficients", 4.63 px mean,
                                           9.64 px max, +0.35 dB to correct

    Only one can be true, and which it is DEPENDS ON THE STREAM AND THE SDK
    VERSION rather than on the model of camera - alignment, the profile, and
    `rs2_deproject` all move it. So neither belief belongs in the code.

    `pi_camera_node` reads `model` and `coeffs` off the device and
    `camera_link` puts the whole intrinsics dict on EVERY frame, so the
    session already carries the answer and this reads it. CLAUDE.md 12.2:
    "any constant the sensing chain depends on that is typed by a human WILL
    drift or be wrong - measure it from the data if you possibly can."

    -- WHY EVERY ROW IS CHECKED, NOT JUST THE FIRST -----------------------

    The intrinsics ride every frame precisely so a stream that changes
    profile mid-session is visible. Undistorting a whole session with the
    first frame's coefficients would be the CLAUDE.md 15.11 failure again - a
    record of one moment read as the source of truth - so a session that
    disagrees with itself is refused rather than averaged.
    """
    model, coeffs = "none", []
    seen: Optional[Tuple] = None
    for r in rows:
        idict = r.get("intrinsics")
        if not isinstance(idict, dict):
            continue
        c = idict.get("coeffs") or []
        m = str(idict.get("model", "none"))
        key = (m, tuple(round(float(v), 12) for v in c))
        if seen is None:
            seen, model, coeffs = key, m, [float(v) for v in c]
        elif key != seen:
            raise SessionError(
                f"the intrinsics change mid-session: {seen} then {key}. "
                f"Every frame carries its own, so this is real and not a "
                f"rounding artefact. Split the session at the change.")
    if seen is None:
        # No per-frame intrinsics at all. Fall back to meta, which is where a
        # hand-written or synthetic session puts them.
        idict = meta.get("intrinsics")
        if isinstance(idict, dict):
            model = str(idict.get("model", "none"))
            coeffs = [float(v) for v in (idict.get("coeffs") or [])]
    return model, coeffs


def has_distortion(coeffs: Sequence[float]) -> bool:
    """Is any coefficient big enough to matter? See DISTORTION_EPS."""
    return any(abs(float(c)) > DISTORTION_EPS for c in coeffs)


def undistort_map(w: int, h: int, fx: float, fy: float, cx: float, cy: float,
                  coeffs: Sequence[float], fscale: float
                  ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Source pixel for every output pixel, plus the output focals.

    librealsense's INVERSE_BROWN_CONRADY maps a DISTORTED normalised pixel
    (x, y) to the UNDISTORTED ray (ux, uy):

        ux = x*f + 2 p1 x y + p2 (r2 + 2 x^2)
        f  = 1 + k1 r2 + k2 r2^2 + k3 r2^3

    so building an undistorted IMAGE needs the INVERSE of that: for each
    output pixel, find the source. Fixed-point iteration, which converges in
    a handful of steps at these magnitudes, and the residual is RETURNED so
    the caller asserts it rather than trusting it.

    Ported from `capture_study/undistort.py`, which is where it was measured,
    with `cv2.remap` in place of a CUDA `grid_sample` - this runs on the
    Jetson and cv2 is already a dependency of `camera_link`.
    """
    c = [float(v) for v in list(coeffs) + [0.0] * 5][:5]
    fxo, fyo = fx * fscale, fy * fscale
    u, v = np.meshgrid(np.arange(w, dtype=np.float64),
                       np.arange(h, dtype=np.float64))
    ux, uy = (u - cx) / fxo, (v - cy) / fyo
    x, y = ux.copy(), uy.copy()
    for _ in range(20):
        r2 = x * x + y * y
        f = 1 + c[0] * r2 + c[1] * r2 ** 2 + c[4] * r2 ** 3
        dx = 2 * c[2] * x * y + c[3] * (r2 + 2 * x * x)
        dy = 2 * c[3] * x * y + c[2] * (r2 + 2 * y * y)
        x, y = (ux - dx) / f, (uy - dy) / f
    r2 = x * x + y * y
    f = 1 + c[0] * r2 + c[1] * r2 ** 2 + c[4] * r2 ** 3
    res = np.hypot(x * f + 2 * c[2] * x * y + c[3] * (r2 + 2 * x * x) - ux,
                   y * f + 2 * c[3] * x * y + c[2] * (r2 + 2 * y * y) - uy)
    return (x * fx + cx, y * fy + cy, float(res.max()), fxo, fyo)


def solve_focal_scale(w: int, h: int, fx: float, fy: float,
                      cx: float, cy: float, coeffs: Sequence[float]
                      ) -> Optional[float]:
    """The smallest focal scale for which EVERY output pixel has a real
    source, by bisection, or None if no scale in [1.0, 1.35] does.

    IT GROWS, WHICH CROPS THE FIELD SLIGHTLY. For these coefficients f < 1,
    so |ux| < |x| and an output pixel needs a source FURTHER out than itself.
    `capture_study/undistort.py` records shrinking it as the first version's
    bug: it is the wrong direction and asserts out. Solved rather than
    guessed, because the right value depends on the coefficients.
    """
    lo, hi, ok = 1.0, 1.35, None
    for _ in range(40):
        mid = (lo + hi) / 2.0
        su, sv, _res, _fxo, _fyo = undistort_map(w, h, fx, fy, cx, cy,
                                                 coeffs, mid)
        if ((su >= 0) & (su <= w - 1) & (sv >= 0) & (sv <= h - 1)).all():
            hi, ok = mid, mid
        else:
            lo = mid
    return ok


class Undistorter:
    """Rewrites frames as a true pinhole camera, and says what it cost.

    WHY THE IMAGES AND NOT AN `OPENCV` CAMERA MODEL. Declaring OPENCV with
    the real coefficients is one line and buys NOTHING: every splatting
    trainer in circulation projects with a pinhole and IGNORES the
    coefficients, warning loudly as it does. The pixels have to move.
    """

    def __init__(self, intr: Intrinsics, coeffs: Sequence[float]):
        self.src = intr
        self.coeffs = [float(v) for v in coeffs]
        w, h = intr.width, intr.height
        self.fscale = solve_focal_scale(w, h, intr.fx, intr.fy,
                                        intr.ppx, intr.ppy, self.coeffs)
        if self.fscale is None:
            raise SessionError(
                f"no focal scale in [1.0, 1.35] sources every output pixel "
                f"for coeffs {self.coeffs}. That is a lens far outside what "
                f"this was measured on; undistort offline and convert the "
                f"result, or pass --no-undistort and accept the error.")
        su, sv, self.residual, fxo, fyo = undistort_map(
            w, h, intr.fx, intr.fy, intr.ppx, intr.ppy, self.coeffs,
            self.fscale)
        self.map_x = su.astype(np.float32)
        self.map_y = sv.astype(np.float32)
        # The undistorted camera: same principal point and size, longer
        # focal. This is what `cameras.txt` must carry, and getting it wrong
        # is a silent scale error in every reprojection.
        self.intr = Intrinsics(width=w, height=h, fx=fxo, fy=fyo,
                               ppx=intr.ppx, ppy=intr.ppy)

    def displacement_px(self) -> Tuple[float, float]:
        """(mean, max) pixels the PINHOLE ASSUMPTION is wrong by.

        THIS IS MEASURED AT NO CROP, and that is the whole subtlety. There
        are two different displacements here and they differ by 2x:

            fscale 1.000   mean 4.68 px  max 9.64  49.8% beyond 5 px
            fscale 1.017   mean 2.32 px  max 9.88   3.6% beyond 5 px

        The first is THE DEFECT - how far a real pixel sits from where a
        pinhole says it should. The second is how far pixels move in the
        remap this ships, which is smaller because the focal crop pulls
        everything radially outward and partly cancels the barrel pull.

        The defect is the number worth reporting: it is what the trainer
        would have been supervised on, it is what `capture_study` measured
        (4.63 px mean, 9.64 max, 49% of the frame beyond 5 px on the real
        2026-09-05 session, worth +0.35 dB to correct), and this
        implementation reproduces it to 1%. Reporting the remap displacement
        instead would print 2.32 against a documented 4.63 and read as a
        broken port.

        CLAUDE.md 25.6: two numbers are not comparable because they share a
        name - check that they share a DEFINITION. This one differed by a
        focal rescale, and only the max agreed.
        """
        su, sv, _res, _fxo, _fyo = undistort_map(
            self.src.width, self.src.height, self.src.fx, self.src.fy,
            self.src.ppx, self.src.ppy, self.coeffs, 1.0)
        u, v = np.meshgrid(np.arange(self.src.width, dtype=np.float64),
                           np.arange(self.src.height, dtype=np.float64))
        d = np.hypot(su - u, sv - v)
        return float(d.mean()), float(d.max())

    def remap_shift_px(self) -> Tuple[float, float]:
        """(mean, max) pixels this remap actually MOVES a pixel, crop
        included. Smaller than `displacement_px` by the focal rescale; kept
        separate rather than conflated, because they answer different
        questions and the pair is what makes either readable."""
        u, v = np.meshgrid(np.arange(self.src.width, dtype=np.float64),
                           np.arange(self.src.height, dtype=np.float64))
        d = np.hypot(self.map_x - u, self.map_y - v)
        return float(d.mean()), float(d.max())

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        cv2 = CL._cv2()
        return cv2.remap(bgr, self.map_x, self.map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def apply_depth(self, z16: np.ndarray) -> np.ndarray:
        """NEAREST, and see `PosedFrame.read_depth` for why. Zeros stay
        zeros; nothing is invented across a silhouette."""
        cv2 = CL._cv2()
        return cv2.remap(z16, self.map_x, self.map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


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
        if fr.undist is not None:
            # RE-ENCODED AT 98, not at the wire's 85. The source is already
            # lossy and a second pass at the same quality compounds it; 98 is
            # visually lossless against an input that is not, and it is what
            # `capture_study/undistort.py` measured the +0.35 dB with.
            # `link` and `copy` both fall through to here: a hard link to the
            # DISTORTED original would silently undo the whole correction.
            with open(dst, "wb") as f:
                f.write(CL.encode_colour(fr.read_colour(), quality=98))
            n += 1
            continue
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
            fmt: str = "bin",
            roll_deg: Optional[float] = None,
            self_check: bool = True,
            undistort: bool = True,
            max_points: int = DEFAULT_MAX_POINTS,
            pose_lead_s: float = DEFAULT_POSE_LEAD_S,
            seed: int = 0,
            quiet: bool = False) -> Dict[str, Any]:
    """The whole conversion. Returns a report dict; prints the same thing."""
    def say(*a):
        if not quiet:
            print(*a)

    meta, rows = load_session(root)
    mount, mount_src = mount_from_meta(meta, mount_path)
    geo = geometry_from_meta(meta, lidar_offset, yaw_offset_rad)
    # THE ROLL TERM `CameraMount` DOES NOT HAVE. Read from the recorded mount
    # dict if a future build ever puts one there - `CameraMount.from_dict`
    # filters to its own fields and would drop it silently - and overridden
    # by the flag. Zero unless one of those says otherwise, so the default
    # output is bit-identical to a build without this term.
    roll_src = "not corrected"
    if roll_deg is not None:
        roll, roll_src = float(roll_deg), "--camera-roll-deg"
    elif isinstance(meta.get("mount"), dict) \
            and meta["mount"].get("roll_deg") is not None:
        roll, roll_src = float(meta["mount"]["roll_deg"]), "meta.json mount"
    else:
        roll = 0.0

    track = load_pose_track(root)
    frames, ref, agree = pose_frames(
        root, rows, mount, geo, z_mode=z_mode, floor_z=floor_z,
        allow_3dof=allow_3dof, strict_agree=strict_agree, roll_deg=roll,
        track=track, pose_lead_s=pose_lead_s)

    say(f"[session] {root}")
    say(f"[session] {len(rows)} rows, {len(frames)} placed, "
        f"{ref.total()} refused {ref.as_dict()}")

    # WHICH POSE EVERY FRAME BELOW WAS PLACED ON, said out loud. CLAUDE.md
    # 17.3's `vsrc` lesson: the low channel survived four months because no
    # log could say which observation contract it ran under, and a session
    # converted with the lead and one converted without are otherwise
    # indistinguishable from the outside.
    led = int(agree.get("pose_lead_used", 0))
    if track is None:
        say(f"[pose]    NO `poses.jsonl` - this session predates it "
            f"(SESSION_VERSION < 2). Frames are placed on the SHUTTER pose, "
            f"which is FAST-LIO's own output about {DEFAULT_POSE_LEAD_S*1e3:.0f} ms "
            f"stale. HANDOFF_ROOMS.md 2 measures that as costing 0.69 dB.")
    elif pose_lead_s == 0.0:
        say(f"[pose]    {len(track)} track samples, LEAD DISABLED "
            f"(--pose-lead 0). Frames are placed on the shutter pose.")
    else:
        say(f"[pose]    {led} of {len(frames)} frames placed at "
            f"shutter + {pose_lead_s * 1e3:.0f} ms, from {len(track)} track "
            f"samples spanning {track.span[1] - track.span[0]:.1f} s")
        if led < len(frames):
            say(f"[pose]    the other {len(frames) - led} kept their shutter "
                f"pose: the track could not bracket them. That is the OLD "
                f"behaviour for those frames, not a lost frame.")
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
    if roll:
        say(f"[mount]   camera roll {roll:+.2f} deg corrected [{roll_src}] - "
            f"a term the LIVE fusion does not have, so a --cloud coloured by "
            f"it was coloured through the UNcorrected chain")
    else:
        say("[mount]   camera roll NOT corrected. measure_camera_tilt.py "
            "measured -3.76 deg on this robot and CameraMount has no roll "
            "term; a roll does not cancel between views, so it smears a "
            "splat fit. Pass --camera-roll-deg.")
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

    # BEFORE ANY PIXELS ARE READ IN ANGER. A frame whose file disagrees with
    # its declared intrinsics fails deprojection with a wire error that names
    # neither the frame nor the reason, so the specific complaint has to come
    # first. It is also the cheap check, and failing fast on it costs nothing.
    sz = check_images_match(frames)
    if sz["mismatched"]:
        raise SessionError(
            f"{len(sz['mismatched'])} frame(s) are not the size their own "
            f"intrinsics declare, e.g. {sz['mismatched'][0]}. The trainer "
            f"would RESIZE them and supervise the wrong pixels.")

    rng = np.random.default_rng(seed)
    if cloud:
        xyz, rgb, real, pinfo = points_from_cloud(cloud, max_points, rng)
        psrc = f"lidar cloud {cloud}"
    else:
        xyz, rgb, real, pinfo = points_from_depth(frames, max_points, rng)
        psrc = "deprojected depth (no --cloud given; the LiDAR is better)"

    # -- LENS DISTORTION, decided from the session's own coefficients -------
    #
    # Not from a belief about this model of camera. `distortion_of` explains
    # why at length: two files in this tree asserted opposite facts about
    # exactly this, and the session already carries the answer.
    model_name, coeffs = distortion_of(meta, rows)
    und = None
    if not frames:
        pass
    elif not has_distortion(coeffs):
        say(f"[lens]    model {model_name!r}, coefficients "
            f"{'all zero' if coeffs else 'absent'} - the stream IS a "
            f"pinhole, nothing to undistort.")
    elif not undistort:
        say(f"[lens]    model {model_name!r} with REAL coefficients "
            f"{[round(c, 5) for c in coeffs]}, and --no-undistort was "
            f"passed. The trainer projects with a pinhole and IGNORES "
            f"these, so that error goes into the fit uncorrected.")
    else:
        und = Undistorter(frames[0].intr, coeffs)
        mean_px, max_px = und.displacement_px()
        for fr in frames:
            fr.undist = und
            fr.intr = und.intr
        say(f"[lens]    model {model_name!r} with REAL coefficients "
            f"{[round(c, 5) for c in coeffs]}")
        rmean, rmax = und.remap_shift_px()
        say(f"[lens]    UNDISTORTING: the pinhole assumption is wrong by "
            f"{mean_px:.2f} px mean, {max_px:.2f} px max - that is the "
            f"error being removed")
        say(f"[lens]    the remap moves pixels {rmean:.2f} px mean, "
            f"{rmax:.2f} px max (smaller: the focal crop x{und.fscale:.5f} "
            f"cancels part of the barrel pull), inverse residual "
            f"{und.residual * und.src.fx:.2e} px")
        say(f"[lens]    the trainer ignores distortion coefficients, so "
            f"declaring OPENCV would buy nothing - the pixels have to move. "
            f"HANDOFF_ROOMS.md 2 measures this at +0.35 dB.")

    # ONE FORM, NOT BOTH. A directory holding a .txt and a .bin is one where
    # nobody can say which was read and they are free to disagree, so the
    # other form is removed if a previous run left it here.
    cam_ids = {}
    for fr in frames:
        k = _camera_key(fr.intr)
        if k not in cam_ids:
            cam_ids[k] = len(cam_ids) + 1
    other = "bin" if fmt == "txt" else "txt"
    for stem in ("cameras", "images", "points3D"):
        stale = os.path.join(sparse, f"{stem}.{other}")
        if os.path.isfile(stale):
            os.remove(stale)
    if fmt == "bin":
        write_model_bin(sparse, frames, cam_ids, xyz, rgb)
    else:
        write_cameras(os.path.join(sparse, "cameras.txt"), frames)
        write_images(os.path.join(sparse, "images.txt"), frames, cam_ids)
        write_points3d(os.path.join(sparse, "points3D.txt"), xyz, rgb)
    staged = stage_images(frames, os.path.join(out, IMAGES_SUBDIR), images)

    # THE TRAINER RAISES ON A MISSING IMAGE rather than skipping it, which is
    # the right choice and means an unresolvable name is a run that dies at
    # startup instead of a view that quietly vanishes. Confirm every name
    # resolves the way the trainer will resolve it - joined to <out>/images/
    # verbatim, subdirectories included.
    missing = [fr.name for fr in frames
               if not os.path.isfile(os.path.join(out, IMAGES_SUBDIR,
                                                  fr.name))]
    if missing and images != "none":
        raise SessionError(
            f"{len(missing)} image name(s) in the model do not resolve under "
            f"{os.path.join(out, IMAGES_SUBDIR)}, e.g. {missing[:3]}. The "
            f"trainer joins the name verbatim and raises on a miss.")
    if images == "none":
        say(f"[out]     --images none: {len(frames)} name(s) written but no "
            f"pixels staged. The trainer RAISES on a missing image, so put "
            f"them under {os.path.join(out, IMAGES_SUBDIR)} before training.")

    scale = check_scale(frames, xyz)
    if scale.get("points"):
        say(f"[scale]   {scale['points']} points, room "
            f"{scale['room_m'][0]:.2f} x {scale['room_m'][1]:.2f} x "
            f"{scale['room_m'][2]:.2f} m, camera track "
            f"{scale['track_m'][0]:.2f} x {scale['track_m'][1]:.2f} m, "
            f"point-to-nearest-camera p1 {scale['near_p1_m']:.2f} / median "
            f"{scale['near_median_m']:.2f} / p99 {scale['near_p99_m']:.2f} m")
        if not scale["ok"]:
            say(f"[scale]   IMPLAUSIBLE GEOMETRY: {scale['impossible_far']} "
                f"point(s) further than {SANITY_MAX_M:.0f} m from EVERY "
                f"camera, and the room's longest side is "
                f"{scale.get('room_span_m', 0.0):.1f} m against a plausible "
                f"{SANITY_ROOM_MIN_M:.1f} to {SANITY_ROOM_MAX_M:.0f} m. "
                f"Neither sensor can produce that, so the points and the "
                f"poses are probably not at the same scale.")

    sc = self_check_colour(frames, xyz, rgb, real) if self_check else \
        {"mae": None, "skipped": "--no-self-check"}
    if sc.get("mae") is None:
        say(f"[colour]  self-check skipped: {sc.get('skipped')}")
    else:
        verdict = ("OK" if sc["mae"] <= SELF_CHECK_WARN else
                   "SUSPECT - the points and the poses look like they are in "
                   "different frames or at different scales, which is the "
                   "commonest way to train to grey fog")
        say(f"[colour]  points reprojected into {sc['images']} image(s), "
            f"{sc['samples']} samples: mean abs error {sc['mae']:.3f}, "
            f"worst image {sc['worst_image_mae']:.3f} "
            f"(bar {SELF_CHECK_WARN:.2f}) {verdict}")

    if pinfo.get("uncoloured"):
        say(f"[points]  {pinfo['uncoloured']} of {xyz.shape[0]} voxels carry "
            f"no camera colour and are written mid grey. That is measured to "
            f"cost about 500-750 of 3000 training iterations and to beat "
            f"dropping them, which loses geometry - see UNCOLOURED_RGB.")

    centres = np.array([f.t_wc for f in frames])
    say(f"[model]   {len(frames)} images, {len(cam_ids)} camera(s), "
        f"{xyz.shape[0]} points from {psrc} {pinfo}")
    say(f"[model]   camera height {centres[:, 2].mean():.3f} m mean, "
        f"track {np.ptp(centres[:, 0]):.2f} x {np.ptp(centres[:, 1]):.2f} m")
    say(f"[out]     {sparse}, {staged} image(s) staged ({images})")

    return {"root": root, "out": out, "rows": len(rows),
            # WHICH CAMERA MODEL THE IMAGES BELOW ARE OF, machine readable.
            # A converted directory is otherwise silent about whether its
            # pixels were rewritten, and that is not recoverable by looking
            # at them.
            "lens": {"model": model_name, "coeffs": coeffs,
                     "undistorted": und is not None,
                     "focal_scale": (und.fscale if und else 1.0),
                     # The DEFECT, at no crop - the figure comparable with
                     # capture_study's 4.63/9.64. `remap_shift_px` is the
                     # other one and is deliberately not conflated with it.
                     "displacement_px": (list(und.displacement_px())
                                         if und else [0.0, 0.0]),
                     "remap_shift_px": (list(und.remap_shift_px())
                                        if und else [0.0, 0.0])},
            "images": len(frames), "cameras": len(cam_ids),
            "points": int(xyz.shape[0]), "point_source": psrc,
            "point_info": pinfo, "refused": ref.as_dict(),
            "agree": agree, "mount_source": mount_src,
            "lidar_offset": [geo.off[0], geo.off[1]],
            "yaw_offset_rad": geo.yaw_off,
            "yaw_applied_to_pose6": geo.yaw_applied,
            "geometry_source": geo.sources,
            "z_mode": z_mode, "staged": staged, "format": fmt,
            "roll_deg": roll, "roll_source": roll_src,
            "self_check": sc, "size_check": sz, "scale_check": scale}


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
    p.add_argument("--format", choices=("bin", "txt"), default="bin",
                   dest="fmt",
                   help="COLMAP model encoding, bin by default: the trainer "
                        "prefers it and 200k points of points3D.txt is about "
                        "20 MB of ASCII to parse per run. txt is the only "
                        "form a human can read. One is written, never both, "
                        "and a previous run's other form is removed.")
    p.add_argument("--camera-roll-deg", type=float, default=None,
                   help="rotation about the camera's own optical axis, the "
                        "term CameraMount has no field for. Pass exactly the "
                        "number measure_camera_tilt.py prints on its `roll` "
                        "line, sign included. Uncorrected by default.")
    p.add_argument("--no-self-check", action="store_true",
                   help="skip reprojecting the points into the images to "
                        "compare colours. It is the only check that tests "
                        "the poses and the points TOGETHER; skip it only if "
                        "the images are not staged.")
    p.add_argument("--no-undistort", action="store_true",
                   help="do not rewrite the images as a true pinhole even if "
                        "the session's own intrinsics report real distortion "
                        "coefficients. The trainer ignores coefficients, so "
                        "this leaves a systematic geometric error in the fit "
                        "(measured 4.63 px mean on the D455, worth 0.35 dB).")
    p.add_argument("--pose-lead", type=float, default=DEFAULT_POSE_LEAD_S,
                   metavar="SECONDS",
                   help="look each frame's pose up at shutter + this, from "
                        "poses.jsonl, to undo FAST-LIO's internal lag. "
                        "Measured at +0.69 dB (HANDOFF_ROOMS.md 2). 0 "
                        "disables it and restores the shutter pose exactly. "
                        "Ignored for sessions with no pose track.")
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
                images=a.images, fmt=a.fmt, roll_deg=a.camera_roll_deg,
                self_check=not a.no_self_check,
                undistort=not a.no_undistort,
                max_points=a.max_points, pose_lead_s=a.pose_lead,
                seed=a.seed)
    except SessionError as e:
        print(f"session_to_colmap: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
