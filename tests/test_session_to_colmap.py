#!/usr/bin/env python3
"""A recorded session becomes a COLMAP model: the pose chain, and the one
convention that will silently invert.

WHAT THIS FILE IS DEFENDING, in one sentence: every image in the written
model must project a known 3D point onto the pixel the camera that took it
actually put it on. Everything else here is a way that can be broken quietly.

THE TEST THAT MATTERS IS GROUP 4. It builds a synthetic room with known 3D
points, renders them through cameras whose poses are chosen by hand, writes
the whole thing out through the REAL `camera_session.SessionRecorder` and the
REAL `camera_link` wire codec, converts it, and then reprojects those same 3D
points through the COLMAP model that came out. They have to land within a
fraction of a pixel of where the synthetic camera put them.

That is the test that catches an inverted transform, and group 5 proves it
catches one by feeding it the un-inverted form and requiring a failure. A
test that only checks the quaternion is normalised catches neither, which is
CLAUDE.md 14.1: a unit-circle assertion does not test a FRAME.

AND NOTHING IS TESTED AT IDENTITY. Every pose in this file has nonzero roll,
nonzero pitch, nonzero z and at least one yaw past 180 degrees, because a
frame error at the origin with everything square is invisible: half the
plausible wrong answers agree with the right one there.

THE REFERENCE FOR THE MOUNT CHAIN IS `colour_fusion.camera_to_odom`, which
is the composition the live fusion has been validated on. Group 1 requires
the 6 DOF version to reduce to it EXACTLY - not approximately - whenever roll
and pitch are zero and the chassis sits on the floor. Group 2 does the same
for the sensor-to-chassis step against `control_node_v2._odom`'s two lines,
written out longhand here so the two implementations are genuinely
independent.
"""
from __future__ import annotations

import json
import copy
import math
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import camera_link as CL
import session_to_colmap as S2C
from camera_session import SessionRecorder
from cloud_map import CloudMap
from colour_fusion import CameraMount, Intrinsics, camera_to_odom
from sensor_geom import matrix_to_quat, quat_to_matrix, yaw_from_matrix

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


# --------------------------------------------------------------------------
# independent references, written longhand so they are not the code under test
# --------------------------------------------------------------------------

def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


# The optical basis expressed in the robot's BODY axes, derived here from
# first principles rather than imported: optical +X is RIGHT which is body
# -Y, optical +Y is DOWN which is body -Z, optical +Z is FORWARD which is
# body +X. The columns of a change-of-basis matrix are the new axes written
# in the old ones, so those three vectors are the columns. If this disagrees
# with `colour_fusion._R_OPT_BODY.T` then one of the two derivations is
# wrong, which is the whole reason it is written twice.
_BODY_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, -1.0, 0.0]], dtype=np.float64)


def ref_camera_pose(r_chassis, p_chassis, mount, pan_left_deg, tilt_down_deg):
    """Independent camera-to-world pose: PAN carries TILT, then optical."""
    pan = math.radians(pan_left_deg + mount.pan_zero_deg)
    tilt = math.radians(tilt_down_deg + mount.tilt_zero_deg)
    r_body = r_chassis @ _rz(pan) @ _ry(tilt)
    base = np.array([mount.base_x_m, mount.base_y_m, mount.base_z_m])
    lever = np.array([mount.lever_x_m, mount.lever_y_m, mount.lever_z_m])
    t = np.asarray(p_chassis, float) + r_chassis @ base + r_body @ lever
    return r_body @ _BODY_FROM_OPTICAL, t


def ref_chassis_from_pose6(pose6, off, yaw_off, applied=True):
    """`control_node_v2._odom`'s two lines, longhand and in the plane only.

    `applied` says whether the stored quaternion already carries the yaw
    alignment, which is what `meta.json`'s `yaw_align_applied_to_pose6` flag
    records. `_odom` rotates the lever arm by the REPORTED yaw and publishes
    `yaw + yaw_off`, so the reported rotation has to be recovered first.
    """
    x, y, z = pose6[0], pose6[1], pose6[2]
    yaw = yaw_from_matrix(quat_to_matrix(*pose6[3:7]))
    if applied:
        yaw -= yaw_off
    px, py = off
    c, s = math.cos(yaw), math.sin(yaw)
    return (x - (px * c - py * s), y - (px * s + py * c), yaw + yaw_off)


def pose6_for(chassis_R, chassis_p, off, yaw_off, applied=True, z_bias=0.0):
    """Build the `pose6_levelled` row a robot at this chassis pose would have
    written. This is the inverse of what the converter does, so the two
    cannot both be wrong in the same direction by accident.

    `applied` selects the recorded convention: True is the current one, where
    the stored quaternion is the CHASSIS orientation with the yaw alignment
    already in it; False is every session written before 2026-09-05, where it
    was FAST-LIO's uncorrected orientation. Both are converted and both are
    exercised, because a flag that only one branch is tested against is a
    flag that will be wrong in the branch nobody ran.

    `z_bias` is the height of the floor plane under this pose, so the
    recorded z sits on FAST-LIO's arbitrary origin the way a real one does.
    """
    r_report = _rz(-yaw_off) @ chassis_R
    p = np.asarray(chassis_p, float) + r_report @ np.array([off[0], off[1],
                                                            0.0])
    p = p + np.array([0.0, 0.0, z_bias])
    qx, qy, qz, qw = matrix_to_quat(chassis_R if applied else r_report)
    return [p[0], p[1], p[2], qx, qy, qz, qw]


def ref_pose_xy_yaw(pose6, off, yaw_off, applied=True):
    """What `_odom` would have published beside that row."""
    return ref_chassis_from_pose6(pose6, off, yaw_off, applied)


# The poses every group uses. Nonzero roll, nonzero pitch, nonzero z, and
# yaw values on both sides of pi including one past 180 degrees, because a
# quaternion built naively from a rotation matrix divides by w and w goes to
# zero exactly there (sensor_geom.matrix_to_quat's docstring).
POSES = [
    # (x, y, z, yaw, pitch, roll, pan_left_deg, tilt_down_deg)
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.7, -0.9, 0.06, 0.7, 0.05, -0.03, 0.0, 0.0),
    (-2.2, 3.1, -0.04, 3.4907, -0.04, 0.06, 0.0, 0.0),      # 200 deg
    (0.5, 0.5, 0.11, math.pi, 0.02, 0.02, 0.0, 0.0),        # exactly 180
    (3.0, 1.0, 0.0, -2.8, 0.07, -0.05, 17.0, 9.0),
]


def chassis_of(p):
    x, y, z, yaw, pitch, roll = p[:6]
    return _rz(yaw) @ _ry(pitch) @ _rx(roll), np.array([x, y, z])


MOUNT = CameraMount(base_x_m=-0.096, base_y_m=0.011, base_z_m=0.4064,
                    lever_x_m=0.02, lever_y_m=-0.005, lever_z_m=0.013,
                    pan_zero_deg=1.5, tilt_zero_deg=4.63)
OFF = (0.0575, -0.0091)
YAW_OFF = -0.093026                     # tank_yaw_align.json, radians
# The two recorded conventions. `applied=True` is what every session written
# after 2026-09-05 carries; `applied=False` is what the ones before it do.
GEO = S2C.Geometry(OFF, YAW_OFF, True, {"off": "t", "yaw": "t",
                                        "applied": "t"})
GEO_OLD = S2C.Geometry(OFF, YAW_OFF, False, {"off": "t", "yaw": "t",
                                             "applied": "t"})


# --------------------------------------------------------------------------
# 1. the mount chain reduces to colour_fusion.camera_to_odom, EXACTLY
# --------------------------------------------------------------------------

def test_reduction():
    print("\n1. the 6 DOF chain reduces to camera_to_odom")
    worst_r = 0.0
    worst_t = 0.0
    for x, y, yaw in [(0.0, 0.0, 0.0), (1.3, -2.0, 0.9),
                      (-0.4, 0.7, 3.4907), (2.0, 2.0, math.pi),
                      (0.0, 0.0, -2.8)]:
        for pan, tilt in [(0.0, 0.0), (17.0, 9.0), (-30.0, -12.0)]:
            r_ref, t_ref = camera_to_odom((x, y, yaw), MOUNT, pan, tilt)
            r_got, t_got = S2C.camera_pose_6dof(
                _rz(yaw), np.array([x, y, 0.0]), MOUNT, pan, tilt)
            worst_r = max(worst_r, float(np.abs(r_got - r_ref).max()))
            worst_t = max(worst_t, float(np.abs(t_got - t_ref).max()))
    check("roll=pitch=0, z=0: identical to camera_to_odom",
          worst_r < 1e-12 and worst_t < 1e-12,
          f"worst |dR| {worst_r:.2e}, worst |dt| {worst_t:.2e} over 15 "
          f"pose/gimbal combinations. This is the protection against a frame "
          f"error: camera_to_odom is the composition the live fusion runs.")

    # And the independent longhand version agrees at FULL 6 DOF, which
    # camera_to_odom cannot be asked about because it only takes a yaw.
    worst_r = worst_t = 0.0
    for p in POSES:
        cR, cp = chassis_of(p)
        r_ref, t_ref = ref_camera_pose(cR, cp, MOUNT, p[6], p[7])
        r_got, t_got = S2C.camera_pose_6dof(cR, cp, MOUNT, p[6], p[7])
        worst_r = max(worst_r, float(np.abs(r_got - r_ref).max()))
        worst_t = max(worst_t, float(np.abs(t_got - t_ref).max()))
    check("full 6 DOF: matches an independent longhand composition",
          worst_r < 1e-12 and worst_t < 1e-12,
          f"worst |dR| {worst_r:.2e}, worst |dt| {worst_t:.2e} at "
          f"{len(POSES)} poses with roll, pitch, z and yaw past 180 deg")

    # DIRECTIONS, not matrices. CLAUDE.md 14.1.
    r, t = S2C.camera_pose_6dof(_rz(0.0), np.zeros(3), MOUNT, 0.0, 0.0)
    fwd = r @ np.array([0.0, 0.0, 1.0])
    r_l, _ = S2C.camera_pose_6dof(_rz(0.0), np.zeros(3), MOUNT, 30.0, 0.0)
    fwd_l = r_l @ np.array([0.0, 0.0, 1.0])
    r_d, _ = S2C.camera_pose_6dof(_rz(0.0), np.zeros(3), MOUNT, 0.0, 30.0)
    fwd_d = r_d @ np.array([0.0, 0.0, 1.0])
    check("panning LEFT swings the view to the tank's left (+y)",
          fwd_l[1] > fwd[1] + 0.4, f"{fwd[1]:+.3f} -> {fwd_l[1]:+.3f}")
    check("tilting DOWN lowers the view (-z)",
          fwd_d[2] < fwd[2] - 0.4, f"{fwd[2]:+.3f} -> {fwd_d[2]:+.3f}")
    check("the optical basis derived here matches colour_fusion's",
          np.abs(_BODY_FROM_OPTICAL
                 - S2C.CF._R_OPT_BODY.T).max() < 1e-15)


# --------------------------------------------------------------------------
# 2. sensor -> chassis reduces to control_node_v2._odom
# --------------------------------------------------------------------------

def test_chassis():
    print("\n2. pose6_levelled -> chassis, against _odom's own arithmetic")
    worst = 0.0
    for x, y, yaw in [(0.0, 0.0, 0.0), (1.3, -2.0, 0.9),
                      (-0.4, 0.7, 3.4907), (2.0, 2.0, math.pi)]:
        for geo, applied in ((GEO, True), (GEO_OLD, False)):
            stored = _rz(yaw) if applied else _rz(yaw - YAW_OFF)
            qx, qy, qz, qw = matrix_to_quat(stored)
            p6 = [x, y, 0.0, qx, qy, qz, qw]
            rc, pc = S2C.chassis_from_pose6(p6, geo)
            rx, ry, ryaw = ref_chassis_from_pose6(p6, OFF, YAW_OFF, applied)
            worst = max(worst, abs(pc[0] - rx), abs(pc[1] - ry),
                        abs(math.atan2(math.sin(yaw_from_matrix(rc) - ryaw),
                                       math.cos(yaw_from_matrix(rc) - ryaw))))
    check("level chassis: identical to _odom's plane arithmetic, under BOTH "
          "recorded conventions", worst < 1e-12, f"worst {worst:.2e} m/rad")

    # THE ROUND TRIP THROUGH THE FIXTURE. `pose6_for` builds the row a robot
    # at a known chassis pose would have written; the converter must recover
    # that chassis pose from it, at full 6 DOF.
    worst_p = worst_r = 0.0
    for p in POSES:
        cR, cp = chassis_of(p)
        for geo, applied in ((GEO, True), (GEO_OLD, False)):
            p6 = pose6_for(cR, cp, OFF, YAW_OFF, applied)
            rc, pc = S2C.chassis_from_pose6(p6, geo)
            worst_p = max(worst_p, float(np.abs(pc - cp).max()))
            worst_r = max(worst_r, float(np.abs(rc - cR).max()))
    check("6 DOF: recovers the chassis pose the row was built from",
          worst_p < 1e-12 and worst_r < 1e-12,
          f"worst |dp| {worst_p:.2e} m, |dR| {worst_r:.2e}")

    # -- THE INVARIANT THE 2026-09-05 FIX ESTABLISHED, FROM THIS SIDE -------
    #
    # `control_node_v2._odom` now stores Rz(yaw_off) @ Rc, so the chassis yaw
    # read back out of `pose6_levelled` IS `pose_xy_yaw[2]`. This file must
    # therefore NOT apply the alignment again. Pinning it here as well as at
    # the source is the point: a change at either end that reintroduces the
    # 5.33 deg rotation has to get past two suites, and this is the one that
    # would catch a converter that started compensating for a source that had
    # stopped needing it.
    worst = 0.0
    for p in POSES:
        cR, cp = chassis_of(p)
        p6 = pose6_for(cR, cp, OFF, YAW_OFF, applied=True)
        got = yaw_from_matrix(S2C.chassis_from_pose6(p6, GEO)[0])
        want = ref_pose_xy_yaw(p6, OFF, YAW_OFF, True)[2]
        worst = max(worst, abs(math.atan2(math.sin(got - want),
                                          math.cos(got - want))))
    check("the chassis yaw derived from pose6 EQUALS the row's "
          "pose_xy_yaw[2] - the alignment is applied once, not twice",
          worst < 1e-12,
          f"worst {math.degrees(worst):.2e} deg. Applying Rz(yaw_off) here "
          f"as well would read {math.degrees(abs(YAW_OFF)):.2f} deg and "
          f"rotate every camera pose in the model by it.")

    # And the flag must actually SWITCH something, or the check above would
    # pass with the whole branch deleted.
    p6 = pose6_for(*chassis_of(POSES[1]), OFF, YAW_OFF, applied=True)
    a = yaw_from_matrix(S2C.chassis_from_pose6(p6, GEO)[0])
    b = yaw_from_matrix(S2C.chassis_from_pose6(p6, GEO_OLD)[0])
    check("yaw_align_applied_to_pose6 changes the answer by exactly the "
          "alignment, so an old session is still converted correctly",
          abs(abs(math.atan2(math.sin(b - a), math.cos(b - a)))
              - abs(YAW_OFF)) < 1e-12,
          f"{math.degrees(a):+.3f} deg with the flag, {math.degrees(b):+.3f} "
          f"without")

    # -- THE LEVER ARM, which the source fix deliberately did NOT move ------
    #
    # `_odom` still rotates the LiDAR offset by the UNCORRECTED yaw, so a
    # reader following `_record`'s "chassis_pos = xyz - R(quat) @ off"
    # literally is now 5.4 mm out on this robot. That is the finding this
    # group exists to keep fixed.
    naive = worst_corr = 0.0
    for p in POSES:
        cR, cp = chassis_of(p)
        p6 = pose6_for(cR, cp, OFF, YAW_OFF, applied=True)
        r_q = quat_to_matrix(*p6[3:7])
        n = np.asarray(p6[:3]) - r_q @ np.array([OFF[0], OFF[1], 0.0])
        _, pc = S2C.chassis_from_pose6(p6, GEO)
        naive = max(naive, float(np.abs(n[:2] - cp[:2]).max()))
        worst_corr = max(worst_corr, float(np.abs(pc[:2] - cp[:2]).max()))
    check("the lever arm is rotated by the REPORTED rotation, not the "
          "corrected one", worst_corr < 1e-12 and naive > 3e-3,
          f"this file {worst_corr * 1e3:.4f} mm; using R(quat) directly, as "
          f"camera_client._record's comment says, {naive * 1e3:.3f} mm - the "
          f"{math.degrees(abs(YAW_OFF)):.2f} deg alignment on a "
          f"{math.hypot(*OFF) * 1e3:.1f} mm arm")


# --------------------------------------------------------------------------
# 3. the COLMAP inversion, round trip
# --------------------------------------------------------------------------

def test_round_trip():
    print("\n3. world-to-camera round trip")
    worst_r = worst_t = 0.0
    for p in POSES:
        cR, cp = chassis_of(p)
        r_wc, t_wc = S2C.camera_pose_6dof(cR, cp, MOUNT, p[6], p[7])
        (qw, qx, qy, qz), t_cw = S2C.world_to_camera(r_wc, t_wc)
        # Invert what was written and it must be the pose we started from.
        r_cw = quat_to_matrix(qx, qy, qz, qw)
        back_r = r_cw.T
        back_t = -r_cw.T @ t_cw
        worst_r = max(worst_r, float(np.abs(back_r - r_wc).max()))
        worst_t = max(worst_t, float(np.abs(back_t - t_wc).max()))
    check("inverting the written pose returns the camera-to-world pose",
          worst_r < 1e-12 and worst_t < 1e-12,
          f"worst |dR| {worst_r:.2e}, |dt| {worst_t:.2e}")

    # And it is genuinely the INVERSE rather than the same thing relabelled.
    cR, cp = chassis_of(POSES[2])
    r_wc, t_wc = S2C.camera_pose_6dof(cR, cp, MOUNT, 0.0, 0.0)
    (qw, qx, qy, qz), t_cw = S2C.world_to_camera(r_wc, t_wc)
    r_cw = quat_to_matrix(qx, qy, qz, qw)
    check("the written rotation is world-to-camera, not its transpose",
          float(np.abs(r_cw - r_wc).max()) > 0.5,
          f"they differ by {float(np.abs(r_cw - r_wc).max()):.3f}; at "
          f"identity they would not, which is why this uses a 200 deg pose")
    check("the camera centre is recovered as -R.T @ t",
          float(np.abs(-r_cw.T @ t_cw - t_wc).max()) < 1e-12)

    # A quaternion at exactly 180 degrees is where the naive form divides by
    # zero. Nothing may come out non-finite.
    finite = True
    for p in POSES:
        cR, cp = chassis_of(p)
        q, t = S2C.world_to_camera(*S2C.camera_pose_6dof(cR, cp, MOUNT,
                                                         p[6], p[7]))
        finite = finite and all(math.isfinite(v) for v in q) \
            and bool(np.isfinite(t).all()) \
            and abs(math.sqrt(sum(v * v for v in q)) - 1.0) < 1e-12
    check("every quaternion is finite and unit, including at 180 deg",
          finite, "sensor_geom.matrix_to_quat uses Shepperd's method, which "
                  "never divides by a component under 0.5")


# --------------------------------------------------------------------------
# a synthetic session, written through the REAL recorder and wire codec
# --------------------------------------------------------------------------

W, H = 64, 48
INTR = Intrinsics(width=W, height=H, fx=50.0, fy=50.0, ppx=31.5, ppy=23.5)
DEPTH_SCALE = 0.001


def build_session(root, poses=POSES, with_pose6=True, off=OFF,
                  yaw_off=YAW_OFF, mount=MOUNT, applied=True, plane=(0, 0, 0),
                  with_plane=True, with_geo_meta=True):
    """Write a session whose ground-truth camera poses are known exactly.

    Returns `(truth, meta)` where `truth[i]` is `(r_wc, t_wc, world_points,
    gt_pixels)`. The 3D points are chosen in the OPTICAL frame first and then
    pushed out into the world, which guarantees every one of them is in front
    of the camera and inside the frame - a reprojection test on points that
    fall outside the image proves nothing.
    """
    meta = {"mount": mount.as_dict(), "node": "test_session_to_colmap"}
    if with_geo_meta:
        # The geometry the capture ran under, recorded rather than left to
        # whatever tank_lidar_offset.json says on conversion day.
        meta.update({"lidar_offset_m": list(off),
                     "yaw_align_rad": yaw_off,
                     "yaw_align_applied_to_pose6": applied})
    rec = SessionRecorder(root, record_hz=0.0, meta=meta)
    rec.open()
    truth = []
    rng = np.random.default_rng(7)
    for i, p in enumerate(poses):
        cR, cp = chassis_of(p)
        r_wc, t_wc = ref_camera_pose(cR, cp, mount, p[6], p[7])

        # Points spread across the frame at a spread of ranges.
        n = 24
        z = rng.uniform(1.0, 3.0, n)
        u = rng.uniform(10.0, W - 10.0, n)
        v = rng.uniform(8.0, H - 8.0, n)
        p_opt = np.stack([(u - INTR.ppx) / INTR.fx * z,
                          (v - INTR.ppy) / INTR.fy * z, z], axis=1)
        world = p_opt @ r_wc.T + t_wc[None, :]

        # A depth image with those points written into it, and a colour image
        # that is not uniform so a channel swap would show.
        depth = np.zeros((H, W), dtype=np.uint16)
        # FULL-RANGE RANDOM BLOCKS, and the range is the point. The
        # self-check compares a point's own colour against the pixel it
        # projects into, so the score it can reach when the poses are wrong
        # is bounded by the image's own colour VARIANCE. A flat fill scores
        # 0 however wrong the model is; a two-tone checker in one channel
        # tops out near 0.10, under the trainer's 0.15 bar, so the test would
        # have been unable to fail. Independent blocks over the whole cube
        # give an expected 255/3 = 85 error, or 0.33, when a point lands on
        # the wrong pixel. 16 px blocks so JPEG q85 has nothing to ring
        # across.
        #
        # THE BLOCKS ARE OFFSET BY 4 PX ON PURPOSE. The depth grid this
        # fixture writes sits on multiples of DEPTH_STRIDE (8), so unshifted
        # 16 px blocks would put half the sample points exactly on a block
        # BOUNDARY, where JPEG ringing is largest and a correct converter
        # still scores 0.106 against the trainer's 0.15 bar. Shifting the
        # pattern by 4 puts every boundary at 12, 28, 44 and every sample
        # point at least 4 px inside a flat block, so what the test measures
        # is the conversion rather than the codec.
        big = np.repeat(np.repeat(
            rng.integers(0, 256, ((H + 32) // 16, (W + 32) // 16, 3),
                         dtype=np.uint8), 16, axis=0), 16, axis=1)
        colour = np.ascontiguousarray(big[4:4 + H, 4:4 + W])
        for k in range(n):
            ui, vi = int(round(u[k])), int(round(v[k]))
            depth[vi, ui] = int(round(z[k] / DEPTH_SCALE))

        # A SECOND set, on the stride grid `points_from_depth` samples, so
        # the deprojection has something to find. The reprojection points
        # above sit at arbitrary sub-pixel positions on purpose and would be
        # missed by any subsampling; putting the two jobs on one point set
        # would mean weakening one of them.
        gu, gv = np.meshgrid(np.arange(S2C.DEPTH_STRIDE, W - S2C.DEPTH_STRIDE,
                                       S2C.DEPTH_STRIDE),
                             np.arange(S2C.DEPTH_STRIDE, H - S2C.DEPTH_STRIDE,
                                       S2C.DEPTH_STRIDE))
        gu, gv = gu.ravel().astype(np.float64), gv.ravel().astype(np.float64)
        gz = np.round(rng.uniform(1.0, 3.0, gu.size) / DEPTH_SCALE) \
            * DEPTH_SCALE
        g_opt = np.stack([(gu - INTR.ppx) / INTR.fx * gz,
                          (gv - INTR.ppy) / INTR.fy * gz, gz], axis=1)
        grid_world = g_opt @ r_wc.T + t_wc[None, :]
        depth[gv.astype(int), gu.astype(int)] = np.round(
            gz / DEPTH_SCALE).astype(np.uint16)
        # The colour each of those points MUST come out carrying, in RGB,
        # taken before the JPEG so the test is against the truth rather than
        # against the codec.
        grid_rgb = colour[gv.astype(int), gu.astype(int)][:, ::-1].copy()
        parts = CL.encode_frame(i, colour, depth, INTR.as_dict(),
                                t_capture_ns=1_000_000_000 + i * 200_000_000,
                                t_pi_ns=1_000_000_000 + i * 200_000_000,
                                depth_scale=DEPTH_SCALE)
        # The floor sits under this pose at `bias`, so the recorded z is on
        # an arbitrary origin the way a real FAST-LIO z is.
        bias = plane[0] * cp[0] + plane[1] * cp[1] + plane[2]
        p6 = (pose6_for(cR, cp, off, yaw_off, applied, z_bias=bias)
              if with_pose6 else None)
        xy_yaw = (ref_pose_xy_yaw(p6, off, yaw_off, applied) if p6 is not None
                  else (float(cp[0]), float(cp[1]),
                        float(yaw_from_matrix(cR))))
        row = {
            "seq": i,
            "t_capture_ns": 1_000_000_000 + i * 200_000_000,
            "t_pi_ns": 1_000_000_000 + i * 200_000_000,
            "t_rx_ns": 1_000_000_000 + i * 200_000_000,
            "t_node_s": round(100.0 + i * 0.2, 6),
            "clock_offset_ns": 0,
            "age_s": 0.004,
            "pose_xy_yaw": [round(float(xy_yaw[0]), 5),
                            round(float(xy_yaw[1]), 5),
                            round(float(xy_yaw[2]), 6)],
            "pose6_levelled": ([round(float(x), 6) for x in p6]
                               if p6 is not None else None),
            "floor_plane": ([float(v) for v in plane] if with_plane
                            else None),
            "pan_left_deg": p[6] if p[6] else None,
            "tilt_down_deg": p[7] if p[7] else None,
            "t_gimbal_ns": None,
            "depth_scale": DEPTH_SCALE,
            "intrinsics": INTR.as_dict(),
            "detections": [],
        }
        assert rec.write(parts, row)
        truth.append((r_wc, t_wc, world, np.stack([u, v], axis=1),
                      grid_world, grid_rgb))
    rec.close()
    return truth


def read_model(out):
    """Parse the written model back. Deliberately a strict reader: it asserts
    exactly two lines per image, because a reader that tolerates one would
    not notice the pose-shifted-by-one failure `write_images` warns about."""
    sparse = os.path.join(out, S2C.SPARSE_SUBDIR)
    cams = {}
    for line in open(os.path.join(sparse, "cameras.txt")):
        if line.startswith("#") or not line.strip():
            continue
        e = line.split()
        cams[int(e[0])] = (e[1], int(e[2]), int(e[3]),
                           [float(v) for v in e[4:]])
    images = []
    raw = open(os.path.join(sparse, "images.txt")).read().splitlines()
    body = [ln for ln in raw if not ln.startswith("#")]
    assert len(body) % 2 == 0, "images.txt must hold two lines per image"
    for j in range(0, len(body), 2):
        e = body[j].split()
        assert body[j + 1].strip() == "", "the POINTS2D line must be present"
        images.append({"id": int(e[0]),
                       "q": [float(v) for v in e[1:5]],      # QW QX QY QZ
                       "t": np.array([float(v) for v in e[5:8]]),
                       "cam": int(e[8]), "name": e[9]})
    pts = []
    for line in open(os.path.join(sparse, "points3D.txt")):
        if line.startswith("#") or not line.strip():
            continue
        e = line.split()
        pts.append(([float(v) for v in e[1:4]], [int(v) for v in e[4:7]]))
    return cams, images, pts


def project_through(img, cams, world):
    """Pixels for `world` points using ONLY what the model file says."""
    qw, qx, qy, qz = img["q"]
    r_cw = quat_to_matrix(qx, qy, qz, qw)
    p_cam = world @ r_cw.T + img["t"][None, :]
    _, _, _, params = cams[img["cam"]][0], 0, 0, cams[img["cam"]][3]
    fx, fy, cx, cy = params
    return np.stack([fx * p_cam[:, 0] / p_cam[:, 2] + cx,
                     fy * p_cam[:, 1] / p_cam[:, 2] + cy], axis=1), p_cam



# --------------------------------------------------------------------------
# a SHARED-SCENE fixture, which the self-check needs and the others do not
# --------------------------------------------------------------------------

WW, WH = 96, 72
WINTR = Intrinsics(width=WW, height=WH, fx=120.0, fy=120.0, ppx=47.5,
                   ppy=35.5)
WALL_X = 3.0                    # a textured wall the whole session looks at


def _wall_texture(rng):
    """A colour per 0.4 m block of the wall, in WORLD coordinates.

    The self-check compares a point's colour against the pixel it projects
    into IN A DIFFERENT VIEW, so the fixture has to be a scene rather than a
    pile of per-frame points: a point that only ever existed in one camera's
    frustum lands on an unrelated pixel in every other camera and scores as a
    frame error when nothing is wrong. That is what the first version of this
    group did, and it read 0.126 on a perfectly correct model.

    0.4 m blocks are about 19 px at 2.5 m through this lens, so JPEG q85 has
    a flat field to work on and the codec is not what is being measured.
    """
    return rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)


def _wall_rgb(tex, y, z):
    iy = np.clip(((y + 3.0) / 0.4).astype(int), 0, tex.shape[1] - 1)
    iz = np.clip(((z + 1.0) / 0.4).astype(int), 0, tex.shape[0] - 1)
    return tex[iz, iy]


def build_wall_session(root, poses=None):
    """A session whose cameras all look at one textured wall.

    Returns the ground-truth camera poses. Every pixel of every frame is a
    real ray cast at the wall, so the depth is dense, the points deproject
    onto one surface, and every camera agrees about the colour of any point
    on it - which is exactly the property the self-check exists to measure.
    """
    poses = poses or [
        # (x, y, z, yaw, pitch, roll, pan, tilt)
        (0.30, -0.35, 0.00, 0.12, 0.02, -0.01, 0.0, 0.0),
        (0.55, 0.30, 0.04, -0.15, -0.03, 0.02, 0.0, 0.0),
        (0.20, 0.05, -0.02, 0.02, 0.04, 0.03, 6.0, -3.0),
        (0.70, -0.10, 0.03, -0.05, 0.01, -0.04, -8.0, 2.0),
    ]
    rng = np.random.default_rng(19)
    tex = _wall_texture(rng)
    rec = SessionRecorder(root, record_hz=0.0,
                          meta={"mount": MOUNT.as_dict(),
                                "lidar_offset_m": list(OFF),
                                "yaw_align_rad": YAW_OFF,
                                "yaw_align_applied_to_pose6": True})
    rec.open()
    truth = []
    uu, vv = np.meshgrid(np.arange(WW, dtype=np.float64),
                         np.arange(WH, dtype=np.float64))
    for i, p in enumerate(poses):
        cR, cp = chassis_of(p)
        r_wc, t_wc = ref_camera_pose(cR, cp, MOUNT, p[6], p[7])
        # One ray per pixel, intersected with the plane x = WALL_X.
        d_opt = np.stack([(uu - WINTR.ppx) / WINTR.fx,
                          (vv - WINTR.ppy) / WINTR.fy,
                          np.ones_like(uu)], axis=-1)
        d_world = d_opt @ r_wc.T
        with np.errstate(divide="ignore", invalid="ignore"):
            sc = (WALL_X - t_wc[0]) / d_world[:, :, 0]
        assert np.isfinite(sc).all() and (sc > 0).all(), \
            "every ray must reach the wall in front of the camera"
        hit = t_wc[None, None, :] + d_world * sc[:, :, None]
        colour = _wall_rgb(tex, hit[:, :, 1].ravel(),
                           hit[:, :, 2].ravel()).reshape(WH, WW, 3)
        colour = np.ascontiguousarray(colour[:, :, ::-1])       # RGB -> BGR
        depth = np.round(sc / DEPTH_SCALE).astype(np.uint16)
        parts = CL.encode_frame(i, colour, depth, WINTR.as_dict(),
                                depth_scale=DEPTH_SCALE)
        p6 = pose6_for(cR, cp, OFF, YAW_OFF, True, z_bias=0.0)
        xy = ref_pose_xy_yaw(p6, OFF, YAW_OFF, True)
        assert rec.write(parts, {
            "seq": i, "t_capture_ns": i, "t_pi_ns": i, "t_rx_ns": i,
            "t_node_s": float(i), "clock_offset_ns": 0, "age_s": 0.004,
            "pose_xy_yaw": [round(v, 5) for v in xy],
            "pose6_levelled": [round(float(v), 6) for v in p6],
            "floor_plane": [0.0, 0.0, 0.0],
            "pan_left_deg": p[6] or None, "tilt_down_deg": p[7] or None,
            "t_gimbal_ns": None, "depth_scale": DEPTH_SCALE,
            "intrinsics": WINTR.as_dict(), "detections": []})
        truth.append((r_wc, t_wc))
    rec.close()
    return truth


# --------------------------------------------------------------------------
# 4. THE ONE THAT MATTERS: reproject through the written model
# --------------------------------------------------------------------------

def test_reprojection():
    print("\n4. reprojection through the written COLMAP model")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        out = os.path.join(root, "model")
        truth = build_session(sess)
        rep = S2C.convert(sess, out, z_mode="pose6", fmt="txt",
                          quiet=True)
        check("every frame was placed",
              rep["images"] == len(POSES)
              and set(rep["refused"].values()) == {0},
              f"{rep['images']} images, refused {rep['refused']}")
        check("pose6 and pose_xy_yaw agree in the plane",
              rep["agree"]["worst_xy_m"] < 1e-4
              and rep["agree"]["worst_yaw_rad"] < 1e-4,
              f"{rep['agree']['worst_xy_m'] * 1e3:.4f} mm, "
              f"{math.degrees(rep['agree']['worst_yaw_rad']):.5f} deg - the "
              f"residual is the 6 decimal places the recorder writes")

        cams, images, pts = read_model(out)
        check("one PINHOLE camera with the frame's own intrinsics",
              len(cams) == 1 and cams[1][0] == "PINHOLE"
              and cams[1][1] == W and cams[1][2] == H
              and abs(cams[1][3][0] - INTR.fx) < 1e-9
              and abs(cams[1][3][2] - INTR.ppx) < 1e-9,
              f"{cams}")

        worst = 0.0
        in_front = True
        for img, (r_wc, t_wc, world, gt, _g, _c) in zip(images, truth):
            got, p_cam = project_through(img, cams, world)
            worst = max(worst, float(np.abs(got - gt).max()))
            in_front = in_front and bool((p_cam[:, 2] > 0).all())
        check("known 3D points land on the pixels the camera put them on",
              worst < 0.01,
              f"worst reprojection error {worst:.2e} px over "
              f"{len(images) * 24} points at {len(images)} poses with roll, "
              f"pitch, z and yaw past 180 deg. THIS is the check that an "
              f"inverted transform fails.")
        check("every point is in front of every camera (z > 0)", in_front,
              "a transposed rotation folds the room behind the lens, which "
              "renders as a plausible mirror of the room in front of it")

        # The images a trainer will actually open.
        names = sorted(os.listdir(os.path.join(out, S2C.IMAGES_SUBDIR)))
        check("the JPEGs are staged under images/ with the recorded names",
              names == sorted(i["name"] for i in images)
              and len(names) == len(POSES), f"{names}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 5. the mutation: the un-inverted form must FAIL group 4
# --------------------------------------------------------------------------

def test_inversion_is_load_bearing():
    print("\n5. the inversion is load bearing")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        out = os.path.join(root, "model")
        truth = build_session(sess)
        S2C.convert(sess, out, z_mode="pose6", images="none", fmt="txt",
                    quiet=True)
        cams, images, _ = read_model(out)

        # Read the model back as if the stored pose were camera-to-world,
        # which is the mistake this file exists to make impossible.
        worst = 0.0
        for img, (r_wc, t_wc, world, gt, _g, _c) in zip(images, truth):
            qw, qx, qy, qz = img["q"]
            r = quat_to_matrix(qx, qy, qz, qw)
            p_cam = (world - img["t"][None, :]) @ r
            with np.errstate(divide="ignore", invalid="ignore"):
                got = np.stack([cams[1][3][0] * p_cam[:, 0] / p_cam[:, 2]
                                + cams[1][3][2],
                                cams[1][3][1] * p_cam[:, 1] / p_cam[:, 2]
                                + cams[1][3][3]], axis=1)
            d = np.abs(got - gt)
            worst = max(worst, float(np.nanmax(d)))
        check("reading the pose as camera-to-world reprojects WRONG",
              worst > 5.0,
              f"worst {worst:.1f} px against a 0.01 px bar. Without this the "
              f"group above could be passing on a symmetry rather than on a "
              f"correct convention (CLAUDE.md 22.10 defect 5).")

        # And a wrong lever arm has to show too, or the mount chain is not
        # actually being exercised by the reprojection.
        out2 = os.path.join(root, "model2")
        bad = CameraMount(**{**MOUNT.as_dict(), "base_z_m": MOUNT.base_z_m
                             + 0.05})
        mp = os.path.join(root, "bad_mount.json")
        json.dump(bad.as_dict(), open(mp, "w"))
        S2C.convert(sess, out2, z_mode="pose6", images="none",
                    mount_path=mp, fmt="txt", quiet=True)
        cams2, images2, _ = read_model(out2)
        worst = 0.0
        for img, (r_wc, t_wc, world, gt, _g, _c) in zip(images2, truth):
            got, _ = project_through(img, cams2, world)
            worst = max(worst, float(np.abs(got - gt).max()))
        check("a 5 cm error in the mount height reprojects WRONG",
              worst > 0.5,
              f"worst {worst:.2f} px, so the extrinsics really are on the "
              f"path the reprojection tests")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 6. refusals
# --------------------------------------------------------------------------

def test_refusals():
    print("\n6. what is refused, and how loudly")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        build_session(sess, with_pose6=False)
        raised = ""
        try:
            S2C.convert(sess, os.path.join(root, "m"), quiet=True)
        except S2C.SessionError as e:
            raised = str(e)
        check("a session with no pose6 REFUSES rather than falling back",
              "0 of" in raised and "no_pose6" in raised, raised[:110])

        rep = S2C.convert(sess, os.path.join(root, "m3"), allow_3dof=True,
                          images="none", quiet=True)
        check("--allow-3dof is the only way to convert them",
              rep["images"] == len(POSES), f"{rep['images']} images")

        # A wrong LiDAR offset breaks the by-construction agreement, which is
        # the only signal a session HAS that the geometry files it is being
        # converted with are not the ones it ran under. meta.json does not
        # record them.
        sess2 = os.path.join(root, "s2")
        build_session(sess2)
        rep = S2C.convert(sess2, os.path.join(root, "m2"),
                          lidar_offset=(0.30, 0.0),
                          z_mode="pose6", images="none",
                          strict_agree=False, quiet=True)
        check("a wrong LiDAR offset shows up in the agreement residual",
              rep["agree"]["worst_xy_m"] > 0.2,
              f"{rep['agree']['worst_xy_m']:.3f} m against a "
              f"{S2C.POSE_AGREE_M * 1e3:.1f} mm bar")

        raised = ""
        try:
            S2C.convert(sess2, os.path.join(root, "m4"),
                        lidar_offset=(0.30, 0.0), images="none", quiet=True)
        except S2C.SessionError as e:
            raised = str(e)
        check("and by default that refuses every frame",
              "pose_disagree" in raised and "0 of" in raised, raised[:110])

        raised = ""
        try:
            S2C.load_session(os.path.join(root, "not_a_session"))
        except S2C.SessionError as e:
            raised = str(e)
        check("a directory that is not a session says so by name",
              "meta.json" in raised and "frames.jsonl" in raised, raised[:90])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 7. the point initialisation
# --------------------------------------------------------------------------

def test_points():
    print("\n7. points3D, from the LiDAR and from depth")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        truth = build_session(sess)

        # A real CloudMap, promoted the way the tests upstream promote one.
        cm = CloudMap(res=0.04, carve=False)
        wall = np.stack(np.meshgrid(
            np.linspace(-1.0, 1.0, 40), np.linspace(0.1, 1.2, 30)),
            axis=-1).reshape(-1, 2)
        pts = np.stack([np.full(wall.shape[0], 2.0), wall[:, 0], wall[:, 1]],
                       axis=1).astype(np.float32)
        for _ in range(6):
            cm.add(pts)
        n_before = cm.count
        cm.colour(cm.points()[:200], np.tile(np.array([[10, 200, 30]],
                                                      np.uint8), (200, 1)))
        cpath = os.path.join(root, "room.cloud.npz")
        cm.save(cpath)

        out = os.path.join(root, "model")
        rep = S2C.convert(sess, out, cloud=cpath, z_mode="pose6",
                          images="none", fmt="txt", quiet=True)
        cams, images, pts3 = read_model(out)
        check("points3D comes from the LiDAR cloud when one is given",
              rep["points"] == n_before and len(pts3) == n_before
              and "lidar" in rep["point_source"],
              f"{rep['points']} points, cloud had {n_before} voxels")
        xyz = np.array([p[0] for p in pts3])
        check("and they are in the SAME frame as the poses",
              abs(xyz[:, 0].max() - 2.0) < 0.05 and xyz[:, 2].min() > 0.0,
              f"x {xyz[:, 0].min():.2f}..{xyz[:, 0].max():.2f}, "
              f"z {xyz[:, 2].min():.2f}..{xyz[:, 2].max():.2f} against a "
              f"wall built at x=2, z=0.1..1.2")
        rgb = np.array([p[1] for p in pts3])
        greys = int((rgb == np.array(S2C.UNCOLOURED_RGB)).all(axis=1).sum())
        # THE POLICY IS MEASURED, not chosen: on the DGX trainer, grey
        # initialisation costs about 500-750 of 3000 iterations and lands
        # 0.36 dB back at 3000, while DROPPING the uncoloured points loses
        # geometry and finishes 0.76 dB behind grey. Missing geometry costs
        # more than wrong colour, so they are kept and counted.
        check("uncoloured voxels are written mid grey, not dropped",
              greys > 0 and greys + 200 >= n_before
              and rep["point_info"]["uncoloured"] == greys
              and len(pts3) == n_before,
              f"{greys} grey of {n_before}, 200 coloured, and all "
              f"{len(pts3)} written - dropping the grey ones would leave "
              f"{n_before - greys} and score worse")

        # And the depth fallback.
        out2 = os.path.join(root, "model_depth")
        rep2 = S2C.convert(sess, out2, z_mode="pose6", images="none",
                           fmt="txt", quiet=True, max_points=50_000)
        _, _, pts3b = read_model(out2)
        check("with no cloud it deprojects depth instead, and says so",
              len(pts3b) > 0 and "depth" in rep2["point_source"],
              f"{len(pts3b)} points from {rep2['point_info']}")

        # PER-POINT COLOUR ATTRIBUTION, which subsumes the channel order.
        # cv2 decodes a JPEG to BGR and COLMAP wants RGB, and a swap survives
        # every geometric check ever written: the model loads, the poses are
        # right, and the room comes out with the walls the wrong colour,
        # which reads as a white balance problem. This asserts that each
        # deprojected point carries the colour of the pixel it came from,
        # matched by POSITION rather than by index so a reordering cannot
        # hide in it.
        rgbd = np.array([p[1] for p in pts3b], dtype=np.int64)
        gxyz = np.concatenate([t[4] for t in truth], axis=0)
        grgb = np.concatenate([t[5] for t in truth], axis=0).astype(np.int64)
        near = np.linalg.norm(np.array([p[0] for p in pts3b])[:, None, :]
                              - gxyz[None, :, :], axis=2).argmin(axis=1)
        dmax = int(np.abs(rgbd - grgb[near]).max())
        swapped = int(np.abs(rgbd[:, ::-1] - grgb[near]).max())
        check("each point carries the colour of the pixel it came from, in "
              "RGB", dmax < 30 and swapped > 60,
              f"worst channel error {dmax} over {len(pts3b)} points against "
              f"JPEG q85 on 16 px blocks; reading them as BGR instead would "
              f"be off by {swapped}")

        # THE DEPROJECTION IS THE FRAME CHAIN RUN BACKWARDS, so a point
        # deprojected from a frame must land on the world point it was
        # rendered from. This catches an error the reprojection test cannot:
        # a consistent-but-wrong pose would reproject perfectly and place the
        # room somewhere else.
        world_all = np.concatenate([t[4] for t in truth], axis=0)
        got = np.array([p[0] for p in pts3b])
        d = np.linalg.norm(got[:, None, :] - world_all[None, :, :], axis=2)
        worst = float(d.min(axis=1).max())
        check("deprojected depth lands on the world points it was rendered "
              "from", worst < 0.002,
              f"worst {worst * 1e3:.3f} mm over {got.shape[0]} points. This "
              f"catches an error the reprojection cannot: a consistent but "
              f"WRONG pose reprojects perfectly and puts the room somewhere "
              f"else.")

        check("--max-points caps the file",
              S2C.convert(sess, os.path.join(root, "m5"), cloud=cpath,
                          z_mode="pose6", images="none",
                          max_points=100, quiet=True)["points"] == 100)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 8. z modes and the mount provenance
# --------------------------------------------------------------------------

def test_z_and_mount():
    print("\n8. the z datum, the floor plane, and where the geometry came from")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        build_session(sess)
        meta, rows = S2C.load_session(sess)
        mount, src = S2C.mount_from_meta(meta)
        check("the extrinsics come from the SESSION, not from today's file",
              src == "meta.json" and abs(mount.base_z_m - MOUNT.base_z_m) < 1e-9
              and abs(mount.tilt_zero_deg - MOUNT.tilt_zero_deg) < 1e-9,
              "a tank_camera_mount.json re-measured after a capture would "
              "silently re-place every frame of it")

        geo = S2C.geometry_from_meta(meta)
        check("and so does the robot geometry, including WHICH CONVENTION "
              "pose6 was written under",
              geo.sources == {"off": "meta.json", "yaw": "meta.json",
                              "applied": "meta.json"}
              and abs(geo.off[0] - OFF[0]) < 1e-12
              and abs(geo.yaw_off - YAW_OFF) < 1e-12
              and geo.yaw_applied is True, geo.describe())

        # An older session records none of it. The flag must default to the
        # convention those sessions actually used, or every one of them comes
        # out rotated by the alignment.
        sess_old = os.path.join(root, "old")
        build_session(sess_old, applied=False, with_geo_meta=False)
        meta_o, rows_o = S2C.load_session(sess_old)
        geo_o = S2C.geometry_from_meta(meta_o)
        check("a session predating the meta keys falls back to the files and "
              "says so, and assumes the OLD convention",
              geo_o.yaw_applied is False
              and "meta.json" not in geo_o.sources["applied"],
              geo_o.describe())
        f_old, ref_o, ag_o = S2C.pose_frames(sess_old, rows_o, mount, geo_o,
                                             z_mode="floor")
        check("and it still converts, exactly: the plane cross-check is clean",
              len(f_old) == len(POSES) and ag_o["worst_xy_m"] < 1e-4
              and ag_o["worst_yaw_rad"] < 1e-4,
              f"{len(f_old)} frames, {ag_o['worst_xy_m'] * 1e3:.4f} mm, "
              f"{math.degrees(ag_o['worst_yaw_rad']):.5f} deg")

        f_floor, _, _ = S2C.pose_frames(sess, rows, mount, geo,
                                        z_mode="floor")
        f_p6, _, ag_p = S2C.pose_frames(sess, rows, mount, geo,
                                        z_mode="pose6")
        zf = np.array([f.t_wc[2] for f in f_floor])
        zp = np.array([f.t_wc[2] for f in f_p6])
        check("--z-mode floor pins the chassis on the floor",
              float(np.ptp(zf)) < 0.02,
              f"camera z spread {np.ptp(zf) * 1e3:.1f} mm; the only variation "
              f"left is the mount swinging with roll and pitch")
        check("--z-mode pose6 recovers the recorded height, levelled by each "
              "row's own floor plane",
              float(np.ptp(zp)) > 0.1
              and ag_p["floor_planes_used"] == len(POSES),
              f"spread {np.ptp(zp) * 1e3:.0f} mm against the "
              f"{(max(p[2] for p in POSES) - min(p[2] for p in POSES)) * 1e3:.0f}"
              f" mm the fixture put in, {ag_p['floor_planes_used']} planes used")

        # THE PLANE HAS TO BE USED, not just present. A SLOPED floor with the
        # same chassis heights above it must give the same camera heights: if
        # the plane were ignored, the slope would land straight in z.
        sess_s = os.path.join(root, "sloped")
        build_session(sess_s, plane=(0.05, -0.03, 0.7))
        meta_s, rows_s = S2C.load_session(sess_s)
        f_s, _, ag_s = S2C.pose_frames(sess_s, rows_s, mount,
                                       S2C.geometry_from_meta(meta_s),
                                       z_mode="pose6")
        zs = np.array([f.t_wc[2] for f in f_s])
        # 2e-6 m, not zero: the recorder writes pose6 to 6 decimal places
        # and the sloped fixture's z is 0.82 m larger, so it rounds
        # differently. That is the session format, not the arithmetic.
        check("a SLOPED floor plane is subtracted, not ignored",
              float(np.abs(zs - zp).max()) < 2e-6,
              f"same camera heights to {np.abs(zs - zp).max():.1e} m on a "
              f"floor tilted 0.05/-0.03 and offset 0.7 m; ignoring the plane "
              f"would put up to "
              f"{max(abs(0.05 * p[0] - 0.03 * p[1] + 0.7) for p in POSES):.2f}"
              f" m of it into z")

        # NO GUESSED DATUM. A row with no plane cannot be placed in pose6
        # mode, and one frame at the wrong height is a ghost surface.
        sess_n = os.path.join(root, "noplane")
        build_session(sess_n, with_plane=False)
        meta_n, rows_n = S2C.load_session(sess_n)
        geo_n = S2C.geometry_from_meta(meta_n)
        f_n, ref_n, _ = S2C.pose_frames(sess_n, rows_n, mount, geo_n,
                                        z_mode="pose6")
        check("a row with floor_plane null is REFUSED in pose6 mode, not "
              "given a guessed datum",
              len(f_n) == 0 and ref_n.no_floor == len(POSES),
              f"{ref_n.as_dict()}")
        f_n2, _, _ = S2C.pose_frames(sess_n, rows_n, mount, geo_n,
                                     z_mode="pose6", floor_z=0.0)
        f_n3, _, _ = S2C.pose_frames(sess_n, rows_n, mount, geo_n,
                                     z_mode="floor")
        check("--floor-z is the way to place one anyway, and floor mode "
              "never needed a plane",
              len(f_n2) == len(POSES) and len(f_n3) == len(POSES))
    finally:
        shutil.rmtree(root, ignore_errors=True)



# --------------------------------------------------------------------------
# 9. the colour self-check: the only test of poses AND points together
# --------------------------------------------------------------------------

def test_self_check():
    print("\n9. the colour self-check")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "wall")
        build_wall_session(sess)
        out = os.path.join(root, "model")
        rep = S2C.convert(sess, out, z_mode="pose6", quiet=True)
        sc = rep["self_check"]
        check("a correct model scores well under the trainer's bar",
              sc["mae"] is not None and sc["mae"] < 0.05
              and sc["samples"] > 200,
              f"mean abs error {sc['mae']:.4f} over {sc['samples']} samples "
              f"in {sc['images']} images, worst image "
              f"{sc['worst_image_mae']:.4f}, bar {S2C.SELF_CHECK_WARN}. The "
              f"trainer's author measures 0.018 on his own synthetic scene "
              f"and what is left here is JPEG q85.")

        meta, rows = S2C.load_session(sess)
        posed, _, _ = S2C.pose_frames(sess, rows, MOUNT,
                                      S2C.geometry_from_meta(meta),
                                      z_mode="pose6")
        rng = np.random.default_rng(1)
        xyz, rgb, real, _ = S2C.points_from_depth(posed, 200_000, rng)
        good = S2C.self_check_colour(posed, xyz, rgb, real)

        # THE MUTATIONS, and they are the whole point of the check. Every
        # other test in this file still passes on a moved cloud - the model
        # is internally consistent, it simply describes a room that is
        # somewhere else - and the trainer's author names that as the
        # commonest way to produce a dataset that trains to grey fog.
        lat = S2C.self_check_colour(posed, xyz + np.array([0.0, 0.4, 0.0]),
                                    rgb, real)
        vert = S2C.self_check_colour(posed, xyz + np.array([0.0, 0.0, 0.4]),
                                     rgb, real)
        check("moving the points 0.4 m sideways or vertically FAILS it",
              good["mae"] < S2C.SELF_CHECK_WARN
              and lat["mae"] > S2C.SELF_CHECK_WARN
              and vert["mae"] > S2C.SELF_CHECK_WARN,
              f"correct {good['mae']:.4f}, lateral {lat['mae']:.4f}, "
              f"vertical {vert['mae']:.4f}, bar {S2C.SELF_CHECK_WARN}")

        # A ROTATED cloud, which is the frame error this whole file is
        # written against and the one a reprojection test cannot see.
        cs, sn = math.cos(0.093026), math.sin(0.093026)
        rot = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])
        turned = S2C.self_check_colour(posed, xyz @ rot.T, rgb, real)
        check("and so does rotating the cloud by the yaw alignment - the "
              "exact error a double-applied Rz(yaw_off) would make",
              turned["mae"] > S2C.SELF_CHECK_WARN, f"{turned['mae']:.4f}")

        # -- THE BLIND SPOT, ASSERTED RATHER THAN DISCOVERED LATER ---------
        #
        # This check is a projection, so it cannot see an error that does not
        # move anything in the image. In THIS fixture every camera looks at
        # ONE plane along roughly one axis, so sliding the cloud along that
        # axis, or scaling it a little about the origin, barely moves a
        # pixel. Measured: 0.4 m along the view axis scores 0.103 and a 15
        # percent scale 0.072, both under the bar, while 0.4 m sideways
        # scores 0.317. A real room is several surfaces at several depths and
        # orientations, where a depth error DOES move pixels - so this is the
        # weakest geometry the check can be given, and it is pinned here so
        # nobody reads a passing score on a flat wall as proof of scale.
        depth_shift = S2C.self_check_colour(
            posed, xyz + np.array([0.4, 0.0, 0.0]), rgb, real)
        small_scale = S2C.self_check_colour(posed, xyz * 1.15, rgb, real)
        big_scale = S2C.self_check_colour(posed, xyz * 1.5, rgb, real)
        check("a shift ALONG the view axis of a single-plane scene is this "
              "check's known blind spot, and a large scale error is not",
              depth_shift["mae"] < S2C.SELF_CHECK_WARN
              and small_scale["mae"] < S2C.SELF_CHECK_WARN
              and big_scale["mae"] > S2C.SELF_CHECK_WARN,
              f"0.4 m along the axis {depth_shift['mae']:.4f}, scale 1.15 "
              f"{small_scale['mae']:.4f}, scale 1.50 "
              f"{big_scale['mae']:.4f}; sideways is {lat['mae']:.4f}")

        # It must REFUSE rather than false-alarm on a cloud with no camera
        # colour in it: grey placeholders would score as a frame error, and a
        # check that cries wolf gets ignored (CLAUDE.md 16.12).
        grey = S2C.self_check_colour(
            posed, xyz, np.tile(np.array([[128, 128, 128]], np.uint8),
                                (xyz.shape[0], 1)),
            np.zeros(xyz.shape[0], bool))
        check("an uncoloured cloud is SKIPPED with a reason, not scored",
              grey["mae"] is None and "camera colour" in grey["skipped"],
              grey.get("skipped"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 10. the binary model, read back by an independent parser
# --------------------------------------------------------------------------

def read_model_bin(out):
    """Parse the .bin model with struct, from the spec and not from the
    writer. Sharing the format strings with `write_model_bin` would let one
    that is wrong in both directions round-trip perfectly."""
    import struct
    sparse = os.path.join(out, S2C.SPARSE_SUBDIR)
    b = open(os.path.join(sparse, "cameras.bin"), "rb").read()
    n, = struct.unpack_from("<Q", b, 0)
    at = 8
    cams = {}
    for _ in range(n):
        cid, model, w, h = struct.unpack_from("<iiQQ", b, at)
        at += 24
        params = struct.unpack_from("<4d", b, at)
        at += 32
        cams[cid] = (model, w, h, list(params))
    assert at == len(b), "cameras.bin has trailing bytes"

    b = open(os.path.join(sparse, "images.bin"), "rb").read()
    n, = struct.unpack_from("<Q", b, 0)
    at = 8
    images = []
    for _ in range(n):
        iid, = struct.unpack_from("<i", b, at)
        at += 4
        q = struct.unpack_from("<4d", b, at)
        at += 32
        t = struct.unpack_from("<3d", b, at)
        at += 24
        cid, = struct.unpack_from("<i", b, at)
        at += 4
        end = b.index(b"\x00", at)
        name = b[at:end].decode()
        at = end + 1
        npt, = struct.unpack_from("<Q", b, at)
        at += 8 + npt * 24
        images.append({"id": iid, "q": list(q), "t": np.array(t),
                       "cam": cid, "name": name, "n2d": npt})
    assert at == len(b), "images.bin has trailing bytes"

    b = open(os.path.join(sparse, "points3D.bin"), "rb").read()
    n, = struct.unpack_from("<Q", b, 0)
    at = 8
    pts = []
    for _ in range(n):
        at += 8
        xyz = struct.unpack_from("<3d", b, at)
        at += 24
        rgb = struct.unpack_from("<3B", b, at)
        at += 3
        at += 8
        tl, = struct.unpack_from("<Q", b, at)
        at += 8 + tl * 8
        pts.append((list(xyz), list(rgb)))
    assert at == len(b), "points3D.bin has trailing bytes"
    return cams, images, pts


def test_binary():
    print("\n10. the binary model")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        truth = build_session(sess)
        ot = os.path.join(root, "txt")
        ob = os.path.join(root, "bin")
        S2C.convert(sess, ot, z_mode="pose6", fmt="txt", quiet=True)
        S2C.convert(sess, ob, z_mode="pose6", fmt="bin", quiet=True)

        ct, it_, pt = read_model(ot)
        cb, ib, pb = read_model_bin(ob)
        check("the binary model carries the same cameras as the text one",
              len(cb) == len(ct) and cb[1][0] == S2C.MODEL_PINHOLE
              and cb[1][1] == W and cb[1][2] == H
              and max(abs(a - b) for a, b in zip(cb[1][3], ct[1][3])) < 1e-12,
              f"PINHOLE {cb[1][1]}x{cb[1][2]} {cb[1][3]}")
        dq = max(max(abs(a - b) for a, b in zip(x["q"], y["q"]))
                 for x, y in zip(ib, it_))
        dt = max(float(np.abs(x["t"] - y["t"]).max())
                 for x, y in zip(ib, it_))
        check("and the same poses, to the text form's own precision",
              len(ib) == len(it_) and dq < 1e-11 and dt < 1e-9
              and [x["name"] for x in ib] == [y["name"] for y in it_]
              and all(x["n2d"] == 0 for x in ib),
              f"worst |dq| {dq:.1e}, |dt| {dt:.1e}, names match, "
              f"no 2D observations")
        check("and the same points",
              len(pb) == len(pt)
              and max(abs(a - b) for x, y in zip(pb, pt)
                      for a, b in zip(x[0], y[0])) < 1e-6
              and all(x[1] == y[1] for x, y in zip(pb, pt)),
              f"{len(pb)} points")

        # THE ONE THAT MATTERS, again: reproject through the BINARY file.
        # Agreeing with the text model proves the struct packing round-trips;
        # it does not prove either is right.
        worst = 0.0
        for img, (r_wc, t_wc, world, gt, _g, _c) in zip(ib, truth):
            got, _ = project_through(img, {1: (None, W, H, cb[1][3])}, world)
            worst = max(worst, float(np.abs(got - gt).max()))
        check("known 3D points reproject through the BINARY model too",
              worst < 0.01, f"worst {worst:.2e} px")

        # THE DEFAULT IS BIN, on the trainer author's instruction: his
        # reader prefers it and 200k points of ASCII is about 20 MB to parse
        # per run. txt stays available because it is the only form a human
        # can eyeball.
        od = os.path.join(root, "default")
        S2C.convert(sess, od, z_mode="pose6", images="none", quiet=True)
        check("the default encoding is binary",
              set(os.listdir(os.path.join(od, S2C.SPARSE_SUBDIR)))
              == {"cameras.bin", "images.bin", "points3D.bin"})

        # ONE FORM, NOT BOTH.
        names = set(os.listdir(os.path.join(ob, S2C.SPARSE_SUBDIR)))
        check("only one encoding is written, never both",
              names == {"cameras.bin", "images.bin", "points3D.bin"},
              f"{sorted(names)}")
        S2C.convert(sess, ob, z_mode="pose6", fmt="txt", quiet=True)
        names = set(os.listdir(os.path.join(ob, S2C.SPARSE_SUBDIR)))
        check("and re-running in the other form REMOVES the stale one, so a "
              "reader can never pick the wrong file",
              names == {"cameras.txt", "images.txt", "points3D.txt"},
              f"{sorted(names)}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 11. what the trainer will actually open
# --------------------------------------------------------------------------

def test_trainer_contract():
    print("\n11. the trainer's own preconditions")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        build_session(sess)
        out = os.path.join(root, "model")
        rep = S2C.convert(sess, out, z_mode="pose6", fmt="txt",
                          quiet=True)
        _, images, _ = read_model(out)
        # The trainer joins the name to <scene>/images/ VERBATIM and RAISES
        # on a miss, so an unresolvable name is a run that dies at startup.
        check("every image name in the model resolves under images/",
              all(os.path.isfile(os.path.join(out, S2C.IMAGES_SUBDIR,
                                              i["name"])) for i in images),
              f"{len(images)} names")
        check("and the size check ran over every frame",
              rep["size_check"]["checked"] == len(POSES)
              and not rep["size_check"]["mismatched"])

        # A frame whose file does not match its declared intrinsics would be
        # RESIZED by the trainer and supervised through the wrong focal
        # length. Refuse instead.
        sess2 = os.path.join(root, "s2")
        build_session(sess2)
        rows = open(os.path.join(sess2, "frames.jsonl")).read().splitlines()
        r0 = json.loads(rows[0])
        r0["intrinsics"] = dict(r0["intrinsics"], width=W * 2, height=H)
        rows[0] = json.dumps(r0)
        open(os.path.join(sess2, "frames.jsonl"), "w").write(
            "\n".join(rows) + "\n")
        raised = ""
        try:
            S2C.convert(sess2, os.path.join(root, "m2"), z_mode="pose6",
                        quiet=True)
        except S2C.SessionError as e:
            raised = str(e)
        check("a frame that is not the size its intrinsics declare is "
              "REFUSED, not silently resized",
              "RESIZE" in raised and "128x48" in raised, raised[:130])
    finally:
        shutil.rmtree(root, ignore_errors=True)



# --------------------------------------------------------------------------
# 12. the roll term, which the live fusion does not have
# --------------------------------------------------------------------------

def test_roll():
    print("\n12. the camera roll term")
    cR, cp = chassis_of(POSES[1])
    r0, t0 = S2C.camera_pose_6dof(cR, cp, MOUNT, 0.0, 0.0)
    r1, t1 = S2C.camera_pose_6dof(cR, cp, MOUNT, 0.0, 0.0, roll_deg=-3.76)
    check("roll 0 is bit-identical, so the reduction to camera_to_odom and "
          "every default output are untouched",
          float(np.abs(S2C.camera_pose_6dof(cR, cp, MOUNT, 0.0, 0.0,
                                            roll_deg=0.0)[0] - r0).max()) == 0.0)
    check("a roll does NOT move the camera or change where it looks",
          float(np.abs(t1 - t0).max()) < 1e-15
          and float(np.abs(r1 @ np.array([0.0, 0.0, 1.0])
                           - r0 @ np.array([0.0, 0.0, 1.0])).max()) < 1e-15,
          "it is a rotation about the view axis, which is exactly why it "
          "cannot cancel between views the way a translation partly can")

    # THE DIRECTION, not the matrix. `measure_camera_tilt.py` fits the floor
    # normal in the optical frame and reports asin(-n[0]); a camera rolled by
    # +phi must make that read +phi, or the number it prints cannot be passed
    # in as-is.
    worst = 0.0
    for phi in (-3.76, +2.5, +11.0):
        n_opt = S2C._roll_optical(phi).T @ np.array([0.0, -1.0, 0.0])
        worst = max(worst, abs(math.degrees(math.asin(-n_opt[0])) - phi))
    check("the sign matches the instrument: a roll of phi makes "
          "measure_camera_tilt.py read phi", worst < 1e-9,
          f"worst {worst:.2e} deg over -3.76, +2.5, +11.0. The tool prints "
          f"one number and it goes in unchanged.")
    up = S2C._roll_optical(5.0).T @ np.array([0.0, -1.0, 0.0])
    check("and a POSITIVE roll raises the LEFT side of the image",
          up[0] < 0.0,
          f"world-up lands at optical x {up[0]:+.4f}, i.e. toward -x which "
          f"is the left of the frame; so the -3.76 deg measured on this "
          f"robot is the left side DOWN, as its note says")

    # It reaches the written model, and it is worth what the DGX says it is.
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "wall")
        build_wall_session(sess)
        a = S2C.convert(sess, os.path.join(root, "a"), z_mode="pose6",
                        fmt="txt", quiet=True)
        b = S2C.convert(sess, os.path.join(root, "b"), z_mode="pose6",
                        fmt="txt", roll_deg=-3.76, quiet=True)
        _, ia, _ = read_model(os.path.join(root, "a"))
        _, ib, _ = read_model(os.path.join(root, "b"))
        dq = max(max(abs(x - y) for x, y in zip(p["q"], q["q"]))
                 for p, q in zip(ia, ib))
        dt = max(float(np.abs(p["t"] - q["t"]).max())
                 for p, q in zip(ia, ib))
        check("--camera-roll-deg changes the written poses and the report "
              "says so", dq > 1e-3 and a["roll_deg"] == 0.0
              and b["roll_deg"] == -3.76
              and b["roll_source"] == "--camera-roll-deg",
              f"worst |dq| {dq:.4f}, |dt| {dt:.2f} m. `t` in images.txt is "
              f"the world-to-camera translation -R_cw @ C, so it MUST move "
              f"when the rotation does; the camera CENTRE is unchanged and "
              f"the check above asserts that directly.")
        # A future CameraMount with a roll field is picked up without a flag,
        # because from_dict would silently DROP an unknown key.
        meta = json.load(open(os.path.join(sess, "meta.json")))
        meta["mount"] = dict(meta["mount"], roll_deg=-3.76)
        json.dump(meta, open(os.path.join(sess, "meta.json"), "w"))
        c = S2C.convert(sess, os.path.join(root, "c"), z_mode="pose6",
                        fmt="txt", quiet=True)
        check("a roll recorded in the session's own mount is used without a "
              "flag", c["roll_deg"] == -3.76
              and c["roll_source"] == "meta.json mount")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# 13. the metric sanity check, which does NOT go through a projection
# --------------------------------------------------------------------------

def test_scale_check():
    print("\n13. the metric sanity check")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "wall")
        build_wall_session(sess)
        rep = S2C.convert(sess, os.path.join(root, "m"), z_mode="pose6",
                          quiet=True)
        sk = rep["scale_check"]
        check("a correct model reports a room and a sane range distribution",
              sk["ok"] and sk["impossible_far"] == 0
              and 1.0 < sk["near_median_m"] < 4.0,
              f"room {np.round(sk['room_m'], 2)} m, track "
              f"{np.round(sk['track_m'], 2)} m, nearest-camera p1 "
              f"{sk['near_p1_m']:.2f} median {sk['near_median_m']:.2f} p99 "
              f"{sk['near_p99_m']:.2f} m")

        meta, rows = S2C.load_session(sess)
        posed, _, _ = S2C.pose_frames(sess, rows, MOUNT,
                                      S2C.geometry_from_meta(meta),
                                      z_mode="pose6")
        xyz, _, _, _ = S2C.points_from_depth(posed, 200_000,
                                             np.random.default_rng(1))
        # THE FAILURE IT EXISTS FOR, and it is the one self_check_colour
        # cannot see on a single-plane capture: points in centimetres against
        # poses in metres. Every point ends up 100x too far out.
        cm = S2C.check_scale(posed, xyz * 100.0)
        check("a cloud in centimetres against poses in metres is caught",
              not cm["ok"] and cm["impossible_far"] == xyz.shape[0],
              f"all {cm['impossible_far']} points beyond "
              f"{S2C.SANITY_MAX_M:.0f} m, median "
              f"{cm['near_median_m']:.0f} m")
        colour_blind = S2C.self_check_colour(
            posed, xyz * 100.0, *(lambda a: (a[1], a[2]))(
                S2C.points_from_depth(posed, 200_000,
                                      np.random.default_rng(1))))
        check("and it is a DIFFERENT blind spot from the colour check, which "
              "is the point of having both",
              colour_blind["mae"] is not None,
              f"the colour check scores {colour_blind['mae']:.3f} on the same "
              f"100x cloud - it sees it too here, but on the single-wall "
              f"geometry a scale error along the view axis scored 0.072 and "
              f"passed, and this one does not go through a projection at all")

        # Both ends of the window, and the bounds are derived rather than
        # chosen: nothing can be nearer than the camera's own minimum depth
        # or further than the LiDAR's own maximum range.
        # PINNED AGAINST THE SOURCES, not merely commented as coming from
        # them. cloud_map is imported lazily by the converter on purpose, so
        # the constant is a copy; a copy that nothing compares is a copy that
        # goes stale (CLAUDE.md 18.1).
        import cloud_map as CM
        check("the window is pinned to the two sensors' own limits",
              S2C.SANITY_MIN_M == S2C.CF.MIN_RANGE_M
              and S2C.SANITY_MAX_M == CM.MAX_RANGE_M,
              f"{S2C.SANITY_MIN_M} m from colour_fusion.MIN_RANGE_M, "
              f"{S2C.SANITY_MAX_M} m from cloud_map.MAX_RANGE_M")
        tiny = S2C.check_scale(posed, xyz * 0.001)
        check("and a cloud collapsed onto the cameras is caught too, by the "
              "ROOM SPAN rather than by proximity to a camera",
              not tiny["ok"] and tiny["room_span_m"] < S2C.SANITY_ROOM_MIN_M,
              f"span {tiny['room_span_m']:.4f} m against a floor of "
              f"{S2C.SANITY_ROOM_MIN_M} m")

        # THE FALSE ALARM THIS REPLACED, pinned so it cannot come back.
        #
        # The old test counted points nearer than MIN_RANGE_M to the NEAREST
        # camera and concluded "the points and the poses are not in the same
        # frame". On the first real session - 277 frames, a 2 m hand push, a
        # conversion that was correct - it fired on 41393 of 200000 points and
        # said exactly that.
        #
        # The bound binds on the camera that OBSERVED a point, and the tank
        # then drives on: a wall seen at 0.6 m from one pose is 0.3 m from a
        # pose two metres later. That is what moving means, and the better the
        # coverage the more the old test fired.
        moved = []
        for i in range(12):
            f0 = posed[0]
            g = copy.deepcopy(f0)
            g.t_wc = np.array([0.2 * i, 0.0, 0.0])
            moved.append(g)
        # Points strung along the same line the cameras travel, so many of
        # them are inside MIN_RANGE_M of SOME camera while being a normal
        # 1.0 m from the one that saw them.
        # The lateral offset is DERIVED from SANITY_MIN_M, not typed. It was
        # the literal 0.35, chosen when MIN_RANGE_M was 0.52 - and on
        # 2026-09-07 measure_near_field.py moved MIN_RANGE_M to exactly 0.35,
        # so `near_some` fell to 0, the fixture stopped exercising the case
        # and this check failed reading like a regression in check_scale. It
        # was a constant caught up with a literal.
        #
        # The offset has to be INSIDE SANITY_MIN_M for the case to exist at
        # all, while each point stays an ordinary distance from the pose that
        # saw it - which is the real geometry: you drive past a wall you
        # photographed from further back.
        _lat = 0.6 * S2C.SANITY_MIN_M
        walk = np.stack([np.linspace(0.0, 2.2, 400),
                         np.full(400, _lat), np.zeros(400)], axis=1)
        rep = S2C.check_scale(moved, walk)
        near_some = sum(
            1 for p in walk
            if min(float(np.linalg.norm(p - f.t_wc)) for f in moved)
            < S2C.SANITY_MIN_M)
        check("a MOVING camera does not trip the scale check just by driving "
              "past its own points - the bug this replaced",
              rep["ok"] and near_some > 0,
              f"{near_some} of {len(walk)} points sit within "
              f"{S2C.SANITY_MIN_M} m of some camera, and the report is OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_pose_lead():
    """The pose belonging to a frame is the one at `shutter + FAST-LIO lag`.

    HANDOFF_ROOMS.md 2 item 1, +0.69 dB. The live colour path deliberately
    uses the RAW pose and is right to (CLAUDE.md 27.3): it colours geometry
    registered at the same stale pose, so the two errors cancel. A
    reconstruction has the opposite requirement - the images must agree with
    EACH OTHER - and there the error does not cancel, because it scales with
    the speed at that instant.
    """
    print("\n15. THE POSE LEAD")
    V, LEAD, HZ = 0.30, 0.25, 40.0
    root = tempfile.mkdtemp(prefix="lead-")
    try:
        with open(os.path.join(root, "poses.jsonl"), "w") as f:
            for k in range(200):
                t = k / HZ
                f.write(json.dumps({"t": round(t, 6),
                                    "p": [V * t, 0.0, 0.0],
                                    "q": [0.0, 0.0, 0.0, 1.0]}) + "\n")
        tr = S2C.load_pose_track(root)
        check("a session with `poses.jsonl` loads a track",
              tr is not None and len(tr) == 200, f"{len(tr)} samples")

        a = tr.at(2.0, 0.25)
        b = tr.at(2.0 + LEAD, 0.25)
        moved = b[0] - a[0]
        check("and the pose at shutter + lead is displaced by exactly "
              "v * lead - the correction is a LOOKUP, not an extrapolation",
              abs(moved - V * LEAD) < 1e-9,
              f"{moved:.6f} m against v*lead = {V * LEAD:.6f}")

        check("past either end of the track it returns None rather than "
              "extrapolating, which is CLAUDE.md 20.4's boundary rule",
              tr.at(tr.span[1] + 0.01, 0.25) is None
              and tr.at(tr.span[0] - 0.01, 0.25) is None)

        # a hole wider than the gate
        with open(os.path.join(root, "poses.jsonl"), "w") as f:
            for t in (0.0, 0.025, 0.050, 0.700, 0.725):
                f.write(json.dumps({"t": t, "p": [V * t, 0.0, 0.0],
                                    "q": [0.0, 0.0, 0.0, 1.0]}) + "\n")
        tr2 = S2C.load_pose_track(root)
        check("a hole wider than the gate refuses rather than interpolating "
              "across it", tr2.at(0.375, 0.25) is None)
        check("and a good stretch of the same track still resolves",
              tr2.at(0.030, 0.25) is not None)

        # THE SIGN FLIP. q and -q are the same rotation; lerping across one
        # takes the short way round the WRONG side of the sphere.
        qa = np.array([0.0, 0.0, math.sin(0.05), math.cos(0.05)])
        tr3 = S2C.PoseTrack(np.array([0.0, 0.025]), np.zeros((2, 3)),
                          np.stack([qa, -qa]))
        got = tr3.at(0.0125, 0.25)
        ang = 2 * math.degrees(math.acos(
            min(1.0, abs(float(np.dot(got[3:], qa))))))
        check("two neighbours straddling a quaternion sign flip interpolate "
              "to the SAME rotation, not to the long way round",
              ang < 1e-9, f"{ang:.2e} deg off; unaligned would be ~5.7")

        check("a session with no `poses.jsonl` loads no track, which is not "
              "an error - it is every session recorded before "
              "SESSION_VERSION 2",
              S2C.load_pose_track(tempfile.mkdtemp(prefix="notrack-")) is None)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    # -- through the REAL converter -----------------------------------------
    # The lead must be applied AFTER the pose_xy_yaw agreement check, or it
    # fires on every frame: a led pose is a DIFFERENT instant and legitimately
    # disagrees with the shutter pose by the motion over the lead.
    root = tempfile.mkdtemp(prefix="leadconv-")
    try:
        sess = os.path.join(root, "s")
        build_session(sess)
        rows = [json.loads(x) for x in
                open(os.path.join(sess, "frames.jsonl"))]
        # a track that simply repeats each frame's own pose at 40 Hz, so the
        # lead resolves and the placement is unchanged - which isolates the
        # PLUMBING from the correction
        with open(os.path.join(sess, "poses.jsonl"), "w") as f:
            for r in rows:
                t0 = float(r["t_node_s"])
                for k in range(-20, 21):
                    f.write(json.dumps(
                        {"t": round(t0 + k * 0.025, 6),
                         "p": list(r["pose6_levelled"][:3]),
                         "q": list(r["pose6_levelled"][3:])}) + "\n")
        rep = S2C.convert(sess, os.path.join(root, "out"), images="none",
                        self_check=False, quiet=True)
        check("a conversion with a track and a lead does not trip the "
              "pose_xy_yaw agreement check - the lead is applied AFTER it",
              rep["refused"].get("pose_disagree", 0) == 0
              and rep["images"] == len(rows),
              f"placed {rep['images']} of {len(rows)}, refused "
              f"{rep['refused']}")
        check("and it reports how many frames actually got the correction "
              "rather than leaving it to be assumed (CLAUDE.md 17.3)",
              rep["agree"].get("pose_lead_used", 0) == len(rows),
              f"led {rep['agree'].get('pose_lead_used')} of {len(rows)}")

        rep0 = S2C.convert(sess, os.path.join(root, "out0"), images="none",
                         self_check=False, quiet=True, pose_lead_s=0.0)
        check("--pose-lead 0 disables it entirely, so the old behaviour is "
              "one flag away", rep0["agree"].get("pose_lead_used", 0) == 0)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_distortion():
    """Lens distortion, decided from the SESSION'S OWN coefficients.

    Two files in this tree asserted opposite facts about whether the D455
    colour stream is rectified. `distortion_of` reads what the camera
    reported instead, which is on every frame.
    """
    print("\n16. LENS DISTORTION")
    C = [-0.0554, 0.0653, 0.00042, -0.00095, -0.0206]   # D455 magnitudes
    I = Intrinsics(width=848, height=480, fx=424.0, fy=424.0,
                   ppx=423.5, ppy=239.5)

    check("all-zero coefficients are NOT distortion, so a genuinely "
          "rectified stream is left alone", not S2C.has_distortion([0.0] * 5))
    check("and real ones are", S2C.has_distortion(C))
    check("a stray 1e-12 is not, because librealsense reports exact 0.0 for "
          "a rectified stream and the real values are 1e-2",
          not S2C.has_distortion([1e-12] * 5))

    u = S2C.Undistorter(I, C)
    check("the focal scale is SOLVED and GROWS, cropping the field - "
          "shrinking it is the wrong direction and was the first version's "
          "bug", u.fscale > 1.0, f"fscale {u.fscale:.5f}")

    inside = ((u.map_x >= 0) & (u.map_x <= I.width - 1) &
              (u.map_y >= 0) & (u.map_y <= I.height - 1))
    check("every output pixel has a real source inside the sensor, which is "
          "what the scale is solved for", bool(inside.all()),
          f"{100 * inside.mean():.4f}%")

    sx, sy, _r, _a, _b = S2C.undistort_map(I.width, I.height, I.fx, I.fy,
                                         I.ppx, I.ppy, C, 1.0)
    bad = float(((sx < 0) | (sx > I.width - 1) |
                 (sy < 0) | (sy > I.height - 1)).mean())
    check("and at no crop at all some pixels have NO source, so the solve is "
          "doing work rather than confirming 1.0", bad > 0.0,
          f"{100 * bad:.3f}% unsourced at fscale 1.000")

    # THE INDEPENDENT CHECK, from the stored maps only - not from the
    # iteration that built them. INVERSE_BROWN_CONRADY takes a DISTORTED
    # normalised pixel to the UNDISTORTED ray, so every output pixel must
    # source a pixel whose ray is that output pixel's ray.
    def to_ray(x, y, c):
        r2 = x * x + y * y
        f = 1 + c[0] * r2 + c[1] * r2 ** 2 + c[4] * r2 ** 3
        return (x * f + 2 * c[2] * x * y + c[3] * (r2 + 2 * x * x),
                y * f + 2 * c[3] * x * y + c[2] * (r2 + 2 * y * y))

    vv, uu = np.meshgrid(np.arange(I.height, dtype=np.float64),
                         np.arange(I.width, dtype=np.float64), indexing="ij")
    gx, gy = to_ray((u.map_x - I.ppx) / I.fx, (u.map_y - I.ppy) / I.fy, C)
    err = float(np.hypot(gx - (uu - u.intr.ppx) / u.intr.fx,
                         gy - (vv - u.intr.ppy) / u.intr.fy).max() * u.intr.fx)
    # 1e-3 px, not 1e-6: the maps are stored float32 for cv2.remap and one
    # ULP at a pixel value of 848 is 6.1e-5 px. Asserting tighter than the
    # storage would be a test that fails on arithmetic, not on a defect.
    check("every output pixel sources the ray it should, checked against the "
          "distortion model from the STORED MAPS rather than from the "
          "iteration that built them", err < 1e-3, f"worst {err:.2e} px")

    # THE PORT, AGAINST THE MEASUREMENT IT CAME FROM. These are the REAL
    # device-reported intrinsics and coefficients from the 2026-09-05 session
    # (capture_study/frames.jsonl, 277 frames, 1280x800), and
    # capture_study/undistort.py measured the pinhole error on them at mean
    # 4.63 px, max 9.64 px, 49% of the frame beyond 5 px - the figure the
    # +0.35 dB was earned against. Reproducing it is what says this port is
    # the same computation and not merely a plausible one.
    _RI = Intrinsics(width=1280, height=800, fx=643.3673095703125,
                     fy=641.6324462890625, ppx=646.8616943359375,
                     ppy=406.3028259277344)
    _RC = [-0.053404632955789566, 0.06208789348602295,
           -0.0009977505542337894, 0.0007692160434089601,
           -0.019927959889173508]
    _ru = S2C.Undistorter(_RI, _RC)
    _rmean, _rmax = _ru.displacement_px()
    check("on the REAL session's own intrinsics it reproduces "
          "capture_study's measured pinhole error, which is what says this "
          "is the same computation and not just a plausible one",
          abs(_rmean - 4.63) < 0.15 and abs(_rmax - 9.64) < 0.35,
          f"mine mean {_rmean:.2f} max {_rmax:.2f} px, "
          f"capture_study 4.63 / 9.64")

    # AND THE TWO DISPLACEMENTS ARE NOT THE SAME NUMBER. CLAUDE.md 25.6: two
    # figures are not comparable because they share a name. The defect is
    # measured at no crop; the remap moves pixels less, because the focal
    # crop pulls outward and cancels part of the barrel pull. Reporting the
    # second against a documented 4.63 would read as a broken port.
    _smean, _smax = _ru.remap_shift_px()
    check("and the DEFECT and the REMAP SHIFT are reported separately, "
          "because the focal crop makes them differ by about 2x",
          _smean < 0.65 * _rmean,
          f"defect {_rmean:.2f} px mean, remap shift {_smean:.2f} px")

    mean_px, max_px = u.displacement_px()
    check("the displacement it removes is REPORTED, because that is the "
          "error being corrected", mean_px > 0.5 and max_px > 3.0,
          f"mean {mean_px:.2f} px, max {max_px:.2f} px")
    check("the undistorted camera keeps its size and principal point and "
          "only the focal moves",
          (u.intr.width, u.intr.height) == (I.width, I.height)
          and u.intr.ppx == I.ppx and u.intr.fx > I.fx,
          f"fx {I.fx:.2f} -> {u.intr.fx:.2f}")

    z = S2C.Undistorter(I, [0.0] * 5)
    check("a zero-coefficient camera is an EXACT identity, so a pinhole "
          "stream is never silently resampled",
          z.displacement_px()[1] < 1e-9, f"{z.displacement_px()[1]:.2e} px")

    rng = np.random.default_rng(3)
    z16 = rng.integers(0, 4000, (I.height, I.width)).astype(np.uint16)
    zo = u.apply_depth(z16)
    check("depth remaps NEAREST, so nothing is invented across a silhouette "
          "and invalid zeros stay zero",
          zo.dtype == np.uint16
          and set(np.unique(zo)).issubset(set(np.unique(z16))))

    # a session that changes intrinsics mid-way is refused, not averaged
    rows = [{"intrinsics": {"model": "d", "coeffs": C}},
            {"intrinsics": {"model": "d", "coeffs": C}}]
    m, c = S2C.distortion_of({}, rows)
    check("the coefficients are read off the SESSION rather than asserted "
          "about the camera model", c == C and m == "d")
    rows[1]["intrinsics"]["coeffs"] = [0.0] * 5
    try:
        S2C.distortion_of({}, rows)
        refused = ""
    except S2C.SessionError as e:
        refused = str(e)
    check("and a session whose intrinsics CHANGE mid-way is refused rather "
          "than converted on the first frame's values - the intrinsics ride "
          "every frame precisely so this is visible",
          "change mid-session" in refused, refused[:70] or "NOT refused")


def main():
    print("=" * 74)
    print("SESSION -> COLMAP: the pose chain and the world-to-camera "
          "convention")
    print("=" * 74)
    test_reduction()
    test_chassis()
    test_round_trip()
    test_reprojection()
    test_inversion_is_load_bearing()
    test_refusals()
    test_points()
    test_z_and_mount()
    test_self_check()
    test_binary()
    test_trainer_contract()
    test_roll()
    test_scale_check()
    test_pose_lead()
    test_distortion()
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed"
          if bad else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
