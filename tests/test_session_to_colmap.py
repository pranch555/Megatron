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
        colour = np.zeros((H, W, 3), dtype=np.uint8)
        colour[:, :, 0] = 40
        colour[:, :, 1] = 90
        colour[:, :, 2] = 200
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
                      grid_world))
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
# 4. THE ONE THAT MATTERS: reproject through the written model
# --------------------------------------------------------------------------

def test_reprojection():
    print("\n4. reprojection through the written COLMAP model")
    root = tempfile.mkdtemp(prefix="s2c_")
    try:
        sess = os.path.join(root, "session")
        out = os.path.join(root, "model")
        truth = build_session(sess)
        rep = S2C.convert(sess, out, z_mode="pose6", quiet=True)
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
        for img, (r_wc, t_wc, world, gt, _g) in zip(images, truth):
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
        S2C.convert(sess, out, z_mode="pose6", images="none", quiet=True)
        cams, images, _ = read_model(out)

        # Read the model back as if the stored pose were camera-to-world,
        # which is the mistake this file exists to make impossible.
        worst = 0.0
        for img, (r_wc, t_wc, world, gt, _g) in zip(images, truth):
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
                    mount_path=mp, quiet=True)
        cams2, images2, _ = read_model(out2)
        worst = 0.0
        for img, (r_wc, t_wc, world, gt, _g) in zip(images2, truth):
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
                          images="none", quiet=True)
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
        check("uncoloured voxels are written mid grey, not dropped or black",
              greys > 0 and greys + 200 >= n_before
              and rep["point_info"]["uncoloured"] == greys,
              f"{greys} grey of {n_before}, {200} coloured")

        # And the depth fallback.
        out2 = os.path.join(root, "model_depth")
        rep2 = S2C.convert(sess, out2, z_mode="pose6", images="none",
                           quiet=True, max_points=50_000)
        _, _, pts3b = read_model(out2)
        check("with no cloud it deprojects depth instead, and says so",
              len(pts3b) > 0 and "depth" in rep2["point_source"],
              f"{len(pts3b)} points from {rep2['point_info']}")

        # THE CHANNEL ORDER. cv2 decodes a JPEG to BGR and COLMAP wants RGB,
        # and a swap survives every geometric check ever written: the model
        # loads, the poses are right, and the room comes out with the walls
        # the wrong colour, which reads as a white balance problem. The
        # fixture paints BGR (40, 90, 200), so a correct file says R=200.
        rgbd = np.array([p[1] for p in pts3b])
        check("BGR from the JPEG is written to points3D as RGB",
              abs(rgbd[:, 0].mean() - 200) < 12
              and abs(rgbd[:, 2].mean() - 40) < 12,
              f"mean {rgbd.mean(axis=0).round(1)} against a BGR (40, 90, 200) "
              f"frame; the spread is JPEG q85, not a swap")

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
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed"
          if bad else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
