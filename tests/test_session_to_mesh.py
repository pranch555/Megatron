#!/usr/bin/env python3
"""The textured mesh: the 6 DOF frame chain, the isosurface, and a room whose
true dimensions are known.

WHAT THIS FILE IS DEFENDING. A reconstruction that looks like a room is not
evidence that it IS the room. Every silent killer in CLAUDE.md produced
entirely plausible output, four of them were frame errors, and a mesh is the
most plausible-looking output this project has ever produced: a wall 8 cm out
of place, a room rotated 5.33 deg, or a floor tilted 2 deg all render
beautifully. So nothing here asserts that a mesh exists or that a matrix is
orthonormal. Every group measures a DISTANCE against a number that was known
before the pipeline ran.

THE CIRCULARITY, AND HOW IT IS BROKEN. The synthetic room is rendered from a
camera pose, and if that pose came from the code under test then a frame error
would cancel exactly: the images would be taken from the wrong place and put
back in the same wrong place, and the walls would land perfectly. So the
renderer uses `_ref_camera_pose`, an INDEPENDENT composition written as an
explicit chain of 4x4 homogeneous transforms, and the reconstruction uses
`session_to_mesh.camera_pose_6dof`. The ground truth is the room's own
coordinates, which neither of them can move.

There are three separate guards on the frame chain, on purpose:

    group 1  the 6 DOF composition REDUCES EXACTLY to the deployed 3 DOF
             `colour_fusion.camera_to_odom` when roll, pitch and z are zero
    group 1  it agrees with the independent 4x4 reference at nonzero roll,
             pitch, z and yaw past 180 degrees
    group 6  the walls of a known room land where the room is

The first compares against code that is already driving the robot. The second
compares against a different formulation. The third compares against physics.
An error would have to survive all three.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import camera_link as CL
import colour_fusion as CF
import tsdf_volume as TV
from camera_session import SessionRecorder
from colour_fusion import CameraMount, Intrinsics
from sensor_geom import quat_to_matrix, yaw_from_matrix
from session_to_mesh import (Session, SessionError, build_mesh,
                             camera_pose_6dof, chassis_from_pose6,
                             level_to_floor)

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


# --------------------------------------------------------------------------
# the independent reference: the same chain, written a different way
# --------------------------------------------------------------------------

def _H(r, t):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = t
    return m


def _quat_matrix_ref(x, y, z, w):
    """R from a quaternion by the vector form, NOT by the expanded one.

    `sensor_geom.quat_to_matrix` writes out all nine entries. This is
    `(w^2 - v.v) I + 2 v v^T + 2 w [v]_x`, which is the same rotation reached
    by different arithmetic, so the two agreeing is worth something. A copy of
    the same nine lines would not be.
    """
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    v = np.array([x, y, z])
    vx = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return ((w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * vx)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# Where the OPTICAL axes point, expressed in the camera BODY frame, as
# columns. Optical +X is right, which is body -Y; optical +Y is down, which is
# body -Z; optical +Z is forward, which is body +X. Derived here from that
# sentence rather than copied from `colour_fusion._R_OPT_BODY`, so the two
# agreeing is a check on the convention and not a check on a transcription.
_R_BODY_OPT_REF = np.array([[0.0, 0.0, 1.0],
                            [-1.0, 0.0, 0.0],
                            [0.0, -1.0, 0.0]])


def _ref_camera_pose(pose6, mount, pan_deg, tilt_deg, lidar_off,
                     yaw_align=0.0):
    """(R, t) of the camera optical frame, as a chain of 4x4 transforms.

    `yaw_align` un-rotates the LEVER ARM the way `control_node_v2._odom`
    swings it, so a synthetic session recorded with a nonzero alignment is
    self-consistent. It is NOT the independence that matters here: group 11
    pins the arm against `_odom` itself, which is a stronger reference than
    a second copy of the same expression.
    """
    p = np.asarray(pose6, dtype=np.float64)
    r_ch = _quat_matrix_ref(p[3], p[4], p[5], p[6])
    p_ch = p[:3] - (_rz(-yaw_align) @ r_ch) @ np.array(
        [lidar_off[0], lidar_off[1], 0.0])
    m = (_H(r_ch, p_ch)
         @ _H(_rz(math.radians(pan_deg + mount.pan_zero_deg)),
              np.array([mount.base_x_m, mount.base_y_m, mount.base_z_m]))
         @ _H(_ry(math.radians(tilt_deg + mount.tilt_zero_deg)), np.zeros(3))
         @ _H(np.eye(3), np.array([mount.lever_x_m, mount.lever_y_m,
                                   mount.lever_z_m]))
         @ _H(_R_BODY_OPT_REF, np.zeros(3)))
    return m[:3, :3], m[:3, 3]


def _quat(yaw, pitch=0.0, roll=0.0):
    """(x, y, z, w) for an intrinsic Z-Y-X rotation, degrees in radians."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


# --------------------------------------------------------------------------
# the synthetic room
# --------------------------------------------------------------------------

ROOM = (0.0, 4.0, 0.0, 3.0, 0.0, 2.4)      # x0 x1 y0 y1 z0 z1, metres
PILLAR = (2.2, 2.6, 1.0, 1.4, 0.0, 1.0)    # a box standing on the floor
# One colour per surface, so a vertex's colour says which surface it came
# from and the colour test is a placement test rather than a vibe.
FACE_RGB = np.array([[200, 40, 40],        # x = 0
                     [40, 200, 40],        # x = 4
                     [40, 40, 200],        # y = 0
                     [220, 200, 40],       # y = 3
                     [120, 120, 120],      # floor
                     [240, 240, 240],      # ceiling
                     [200, 40, 200]],      # the pillar
                    dtype=np.uint8)
WALLS = [("x=0", 0, ROOM[0]), ("x=4", 0, ROOM[1]),
         ("y=0", 1, ROOM[2]), ("y=3", 1, ROOM[3]),
         ("floor", 2, ROOM[4]), ("ceiling", 2, ROOM[5])]


def _render(intr, r_cam, t_cam, noise=0.0, rng=None, world=None):
    """Depth and colour of the room as seen from (r_cam, t_cam).

    An exact ray cast against the room's six planes and the pillar, so the
    depth image is ground truth to floating point before any noise is added.
    `world` optionally maps the room into a different frame - used by the
    floor-datum tests, where the recorded poses live in a frame whose floor is
    NOT z = 0.
    """
    w, h = intr.width, intr.height
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    d = np.stack([(uu - intr.ppx) / intr.fx, (vv - intr.ppy) / intr.fy,
                  np.ones_like(uu, dtype=np.float64)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    if world is None:
        r_w, t_w = np.eye(3), np.zeros(3)
    else:
        r_w, t_w = world
    # The ray in ROOM coordinates: the camera pose is in the recorded frame,
    # and `world` is the recorded frame expressed in room coordinates.
    dw = d @ (r_w @ r_cam).T
    o = r_w @ t_cam + t_w

    lo = np.array([ROOM[0], ROOM[2], ROOM[4]])
    hi = np.array([ROOM[1], ROOM[3], ROOM[5]])
    inv = 1.0 / np.where(np.abs(dw) < 1e-12, 1e-12, dw)
    far = np.maximum((lo - o) * inv, (hi - o) * inv)
    t_exit = far.min(axis=1)
    axis = far.argmin(axis=1)
    fid = axis * 2 + (dw[np.arange(len(axis)), axis] > 0).astype(int)

    plo = np.array([PILLAR[0], PILLAR[2], PILLAR[4]])
    phi = np.array([PILLAR[1], PILLAR[3], PILLAR[5]])
    q1, q2 = (plo - o) * inv, (phi - o) * inv
    t_in = np.minimum(q1, q2).max(axis=1)
    t_out = np.maximum(q1, q2).min(axis=1)
    hit_box = (t_in < t_out) & (t_in > 1e-6) & (t_in < t_exit)

    t_hit = np.where(hit_box, t_in, t_exit)
    cid = np.where(hit_box, 6, fid)
    depth = t_hit * d[:, 2]           # along the optical axis, not the ray
    if noise > 0.0:
        depth = depth + rng.normal(0.0, noise * depth)
    bgr = FACE_RGB[cid][:, ::-1]
    return (depth.reshape(h, w).astype(np.float32),
            bgr.reshape(h, w, 3).astype(np.uint8))


def _poses(z=0.0, roll=0.0, pitch=0.0, extra_yaw=0.0):
    """A drive around the room: four headings from five spots, plus tilts."""
    out = []
    for (x, y) in ((1.0, 1.0), (3.0, 1.0), (3.0, 2.0), (1.0, 2.0), (2.0, 1.5)):
        for yaw in (0.0, 90.0, 180.0, 270.0):
            q = _quat(math.radians(yaw + extra_yaw), pitch, roll)
            out.append(((x, y, z) + q, 0.0, 0.0))
    for yaw in (45.0, 135.0, 225.0, 315.0):
        q = _quat(math.radians(yaw + extra_yaw), pitch, roll)
        out.append(((2.0, 1.5, z) + q, 0.0, -25.0))     # up, to see the ceiling
        out.append(((2.0, 1.5, z) + q, 0.0, 30.0))      # down, to see the floor
    return out


LIDAR_OFF = (0.0575, 0.0)          # tank_lidar_offset.json's measured value


def _write_session(root, poses, *, size=(424, 240), noise=0.0, seed=1,
                   floor_plane=(0.0, 0.0, 0.0), world=None, pose6=True,
                   yaw_align_rad=0.0, yaw_bug=False, mount=None):
    """A synthetic session, written through the REAL `SessionRecorder`.

    Through the real recorder and the real `camera_link.encode_frame` on
    purpose: a test that writes its own JSON proves the reconstruction can
    read the test's idea of a session. This one proves it can read what the
    robot actually writes, JPEG loss and all.

    `yaw_bug` reproduces a PRE-FIX session, where `pose_xy_yaw` carried the
    yaw alignment and the quaternion did not, so the two sat 5.33 deg apart.
    """
    w, h = size
    f = 215.0 * (w / 424.0)            # a D455-like 78 deg horizontal FOV
    intr = Intrinsics(w, h, f, f, w / 2 - 0.5, h / 2 - 0.5)
    mount = mount or CameraMount()
    rng = np.random.default_rng(seed)
    rec = SessionRecorder(root, record_hz=0.0, meta={
        "mount": mount.as_dict(),
        "lidar_offset_m": list(LIDAR_OFF),
        "yaw_align_rad": yaw_align_rad,
        "yaw_align_applied_to_pose6": True,
        "synthetic": True})
    rec.open()
    for i, (p6, pan, tilt) in enumerate(poses):
        r_cam, t_cam = _ref_camera_pose(p6, mount, pan, tilt, LIDAR_OFF,
                                        0.0 if yaw_bug else yaw_align_rad)
        depth, colour = _render(intr, r_cam, t_cam, noise, rng, world)
        # uint16 at the D455's own 1 mm depth unit, so the quantisation in the
        # test is the quantisation on the wire.
        z16 = np.clip(np.round(depth / 0.001), 0, 65535).astype(np.uint16)
        parts = CL.encode_frame(i, colour, z16, intr.as_dict(),
                                depth_scale=0.001, pan_left_deg=pan,
                                tilt_down_deg=tilt)
        yaw = yaw_from_matrix(quat_to_matrix(*p6[3:]))
        row = {"seq": i, "t_node_s": 0.1 * i,
               "pose6_levelled": list(p6) if pose6 else None,
               "pose_xy_yaw": [p6[0], p6[1],
                               yaw - (yaw_align_rad if yaw_bug else 0.0)],
               "floor_plane": (list(floor_plane) if floor_plane is not None
                               else None),
               "pan_left_deg": pan, "tilt_down_deg": tilt,
               "depth_scale": 0.001, "intrinsics": intr.as_dict()}
        rec.write(parts, row)
    rec.close()
    return intr, mount


def _wall_errors(mesh, room=ROOM):
    """Per-wall (count, rms, max) of the signed distance to the true plane.

    THE SELECTION IS THE HALF THAT MATTERS. A naive "within 10 cm of the
    plane" also catches the FLOOR where it meets the wall, and those vertices
    are legitimately up to 10 cm from the wall's plane - so that version
    reports the width of its own selection window and calls it accuracy. It
    read 2 cm RMS on a reconstruction whose real error is 0.4 mm. Two extra
    conditions fix it: the vertex normal has to lie along the wall's own axis,
    and the vertex has to be 0.3 m clear of every other surface.
    """
    v = mesh.verts.astype(np.float64)
    n = mesh.compute_normals().astype(np.float64)
    lo = np.array([room[0], room[2], room[4]])
    hi = np.array([room[1], room[3], room[5]])
    out = {}
    for name, ax, val in WALLS:
        m = (np.abs(v[:, ax] - val) < 0.10) & (np.abs(n[:, ax]) > 0.9)
        for other in range(3):
            if other != ax:
                m &= ((v[:, other] > lo[other] + 0.3)
                      & (v[:, other] < hi[other] - 0.3))
        if ax != 2:
            m &= ~((v[:, 0] > PILLAR[0] - 0.3) & (v[:, 0] < PILLAR[1] + 0.3)
                   & (v[:, 1] > PILLAR[2] - 0.3) & (v[:, 1] < PILLAR[3] + 0.3))
        if int(m.sum()) < 50:
            out[name] = (int(m.sum()), float("nan"), float("nan"))
            continue
        e = v[m, ax] - val
        out[name] = (int(m.sum()), float(np.sqrt((e ** 2).mean())),
                     float(np.abs(e).max()))
    return out


# --------------------------------------------------------------------------
# group 1: the frame chain
# --------------------------------------------------------------------------

def test_frame_chain():
    print("\n[1] the 6 DOF frame chain")
    mount = CameraMount()
    worst_r = worst_t = 0.0
    for yaw in (-170.0, -35.0, 0.0, 47.0, 179.0, 200.0, 359.0):
        for pan in (-30.0, 0.0, 25.0):
            for tilt in (-20.0, 0.0, 35.0):
                x, y = 1.3, -0.7
                q = _quat(math.radians(yaw))
                r_ch = quat_to_matrix(*q)
                # pose6 carries the SENSOR position, so the chassis pose the
                # 3 DOF function takes is this minus the offset - which means
                # building the sensor position by ADDING it here.
                p_sensor = np.array([x, y, 0.0]) + r_ch @ np.array(
                    [LIDAR_OFF[0], LIDAR_OFF[1], 0.0])
                p6 = tuple(p_sensor) + q
                r6, t6 = camera_pose_6dof(p6, mount, pan, tilt, LIDAR_OFF)
                r3, t3 = CF.camera_to_odom((x, y, math.radians(yaw)), mount,
                                           pan, tilt)
                worst_r = max(worst_r, float(np.abs(r6 - r3).max()))
                worst_t = max(worst_t, float(np.abs(t6 - t3).max()))
    check("it REDUCES to the deployed colour_fusion.camera_to_odom when roll, "
          "pitch and z are zero, over 63 yaw/pan/tilt combinations",
          worst_r < 1e-12 and worst_t < 1e-12,
          f"worst rotation element {worst_r:.2e}, worst translation "
          f"{worst_t:.2e} m")

    worst_r = worst_t = 0.0
    for yaw, pitch, roll, z in ((200.0, 3.0, -5.0, 0.05),
                                (-95.0, -7.0, 4.0, -0.02),
                                (359.0, 0.0, 0.0, 0.31),
                                (181.0, 12.0, 9.0, 0.0)):
        q = _quat(math.radians(yaw), math.radians(pitch), math.radians(roll))
        p6 = (0.4, -1.1, z) + q
        for pan, tilt in ((0.0, 0.0), (22.0, -14.0)):
            ra, ta = camera_pose_6dof(p6, mount, pan, tilt, LIDAR_OFF)
            rb, tb = _ref_camera_pose(p6, mount, pan, tilt, LIDAR_OFF)
            worst_r = max(worst_r, float(np.abs(ra - rb).max()))
            worst_t = max(worst_t, float(np.abs(ta - tb).max()))
    check("it agrees with an INDEPENDENT 4x4 chain at nonzero roll, pitch and "
          "z, and past 180 deg of yaw",
          worst_r < 1e-12 and worst_t < 1e-12,
          f"worst rotation element {worst_r:.2e}, worst translation "
          f"{worst_t:.2e} m")

    # A DIRECTION, not a norm. CLAUDE.md 14.1: a unit-circle assertion does
    # not test a frame. Nose down means the sensor, which is ahead of the
    # rotation centre, is BELOW it, so removing the offset must RAISE the
    # chassis.
    q = _quat(0.0, math.radians(10.0), 0.0)
    _, p_flat = chassis_from_pose6((1.0, 0.0, 0.0) + _quat(0.0), LIDAR_OFF)
    _, p_down = chassis_from_pose6((1.0, 0.0, 0.0) + q, LIDAR_OFF)
    lift = LIDAR_OFF[0] * math.sin(math.radians(10.0))
    check("a 10 deg nose-down pitch puts the chassis ABOVE the sensor by the "
          "offset times sin(pitch), which yaw alone cannot express",
          abs(p_down[2] - lift) < 1e-9 and abs(p_flat[2]) < 1e-12,
          f"chassis z {p_down[2] * 1e3:+.2f} mm, expected {lift * 1e3:+.2f} mm")

    # q and -q are the same rotation, and a session can contain either.
    q = _quat(math.radians(140.0), math.radians(5.0), math.radians(-3.0))
    a = camera_pose_6dof((1.0, 2.0, 0.1) + q, mount, 10.0, 5.0, LIDAR_OFF)
    nq = tuple(-v for v in q)
    b = camera_pose_6dof((1.0, 2.0, 0.1) + nq, mount, 10.0, 5.0, LIDAR_OFF)
    check("a negated quaternion gives the identical pose, so a sign flip in "
          "the recorded stream cannot move the room",
          np.abs(a[0] - b[0]).max() < 1e-12 and np.abs(a[1] - b[1]).max() < 1e-12)

    # The camera looks along +Z optical. With no pan and no tilt that is the
    # tank's nose; the tape says the camera is 0.4064 m up and behind the
    # rotation centre.
    r, t = camera_pose_6dof((0.0, 0.0, 0.0) + _quat(0.0), mount, 0.0, 0.0,
                            (0.0, 0.0))
    fwd = r @ np.array([0.0, 0.0, 1.0])
    up = r @ np.array([0.0, -1.0, 0.0])
    check("at rest the camera looks along the tank's +X, its image up is the "
          "tank's +Z, and it sits at the mount height",
          fwd[0] > 0.999 and up[2] > 0.999
          and abs(t[2] - mount.base_z_m) < 1e-12
          and abs(t[0] - mount.base_x_m) < 1e-12,
          f"forward {np.round(fwd, 6)}, centre {np.round(t, 4)}")

    # Panning left must move the view to the tank's LEFT, which is +Y.
    r_l, _ = camera_pose_6dof((0.0, 0.0, 0.0) + _quat(0.0), mount, 30.0, 0.0,
                              (0.0, 0.0))
    r_d, _ = camera_pose_6dof((0.0, 0.0, 0.0) + _quat(0.0), mount, 0.0, 30.0,
                              (0.0, 0.0))
    check("pan_left_deg swings the view to +Y and tilt_down_deg swings it to "
          "-Z, as the parameter names promise",
          (r_l @ np.array([0.0, 0.0, 1.0]))[1] > 0.4
          and (r_d @ np.array([0.0, 0.0, 1.0]))[2] < -0.4)


# --------------------------------------------------------------------------
# group 2: the isosurface, against an analytic sphere
# --------------------------------------------------------------------------

def test_isosurface():
    print("\n[2] surface nets against a sphere whose radius is known")
    rad = 0.5
    for vox in (0.04, 0.02):
        vol = TV.from_sdf(lambda p: np.linalg.norm(p, axis=1) - rad,
                          (-0.7, -0.7, -0.7), (0.7, 0.7, 0.7), vox)
        mesh = vol.extract_mesh()
        r = np.linalg.norm(mesh.verts.astype(np.float64), axis=1)
        err = np.abs(r - rad)
        check(f"at {vox * 100:.0f} cm every vertex is on the sphere to well "
              f"under a tenth of a voxel",
              len(mesh) > 1000 and err.max() < 0.1 * vox,
              f"{len(mesh)} vertices, rms {err.std() * 1e3:.3f} mm, max "
              f"{err.max() * 1e3:.3f} mm, a voxel is {vox * 1e3:.0f} mm")
        n = mesh.compute_normals().astype(np.float64)
        dot = (n * mesh.verts).sum(axis=1) / np.maximum(r, 1e-9)
        check(f"at {vox * 100:.0f} cm every normal points OUT of the sphere, "
              f"which is the winding the glTF and the shading depend on",
              float(dot.min()) > 0.9,
              f"worst outward dot {float(dot.min()):.4f}, "
              f"{100.0 * float((dot > 0).mean()):.1f}% positive")

    # Manifold: every edge of the triangle soup is shared by exactly two
    # faces. Surface nets guarantees it by construction - one quad per
    # sign-changing lattice edge - so a violation means the face builder is
    # dropping or duplicating quads, which is the failure that shows up as a
    # hole and gets blamed on the depth camera.
    vol = TV.from_sdf(lambda p: np.linalg.norm(p, axis=1) - rad,
                      (-0.7, -0.7, -0.7), (0.7, 0.7, 0.7), 0.04)
    mesh = vol.extract_mesh()
    e = np.concatenate([mesh.tris[:, [0, 1]], mesh.tris[:, [1, 2]],
                        mesh.tris[:, [2, 0]]])
    e = np.sort(e, axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    check("the closed surface is manifold: every edge is used by exactly two "
          "triangles",
          bool((cnt == 2).all()),
          f"{len(cnt)} edges, {int((cnt != 2).sum())} not shared twice")

    # The sign convention is a real trap: an SDF written the other way round
    # produces a mesh with every normal inverted and no other symptom.
    vol = TV.from_sdf(lambda p: rad - np.linalg.norm(p, axis=1),
                      (-0.7, -0.7, -0.7), (0.7, 0.7, 0.7), 0.04)
    m2 = vol.extract_mesh()
    r2 = np.linalg.norm(m2.verts.astype(np.float64), axis=1)
    d2 = (m2.compute_normals().astype(np.float64) * m2.verts).sum(axis=1) \
        / np.maximum(r2, 1e-9)
    check("flipping the SDF's sign flips every normal and nothing else, which "
          "is what makes the integrator's convention load-bearing",
          float(d2.max()) < -0.9)


# --------------------------------------------------------------------------
# group 3: the depth filter
# --------------------------------------------------------------------------

def test_depth_filter():
    print("\n[3] the masked bilateral depth filter")
    rng = np.random.default_rng(7)
    h, w = 120, 160
    flat = np.full((h, w), 2.0, dtype=np.float32)
    noisy = flat + rng.normal(0.0, 0.01, (h, w)).astype(np.float32)
    out = TV.bilateral_depth(noisy)
    before = float(np.sqrt(((noisy - 2.0) ** 2).mean()))
    after = float(np.sqrt(((out - 2.0) ** 2).mean()))
    check("it takes the noise off a flat wall",
          after < before * 0.5,
          f"rms {before * 1e3:.2f} mm -> {after * 1e3:.2f} mm")

    step = np.full((h, w), 2.0, dtype=np.float32)
    step[:, w // 2:] = 2.6
    out = TV.bilateral_depth(step)
    left = out[:, w // 2 - 6:w // 2 - 1]
    right = out[:, w // 2 + 1:w // 2 + 6]
    check("a 60 cm step survives it, because a neighbour that far away is a "
          "different surface and the range term weights it out",
          float(np.abs(left - 2.0).max()) < 1e-3
          and float(np.abs(right - 2.6).max()) < 1e-3,
          f"worst leak {max(float(np.abs(left - 2.0).max()), float(np.abs(right - 2.6).max())) * 1e3:.4f} mm")

    holed = np.full((h, w), 2.0, dtype=np.float32)
    holed[40:60, 40:60] = 0.0             # the D455's own no-return value
    out = TV.bilateral_depth(holed)
    check("a hole stays a hole and does not drag its neighbours toward zero, "
          "which is what cv2.bilateralFilter would do",
          float(out[45:55, 45:55].max()) == 0.0
          and float(np.abs(out[40:60, 36:39] - 2.0).max()) < 1e-4,
          f"hole max {float(out[45:55, 45:55].max()):.3f}, neighbour worst "
          f"{float(np.abs(out[40:60, 36:39] - 2.0).max()) * 1e3:.4f} mm")

    lone = np.zeros((h, w), dtype=np.float32)
    lone[10, 10] = 1.5
    out = TV.bilateral_depth(lone)
    check("a pixel with no valid neighbours keeps its own value rather than "
          "being divided by an empty weight",
          abs(float(out[10, 10]) - 1.5) < 1e-6 and float(out.sum()) == 1.5)


# --------------------------------------------------------------------------
# group 4: the session reader and its refusals
# --------------------------------------------------------------------------

def test_session_refusals():
    print("\n[4] what a session is allowed to be missing")
    root = tempfile.mkdtemp(prefix="mesh_refuse_")
    try:
        s3 = os.path.join(root, "no6")
        _write_session(s3, _poses()[:4], pose6=False)
        s = Session(s3)
        check("a session with no 6 DOF pose is REFUSED rather than quietly "
              "reconstructed from the 3 DOF one",
              _raises_session(lambda: build_mesh(s, voxel_m=0.04,
                                                 progress=False)),
              "and the message names --allow-3dof")
        mesh, rep = build_mesh(s, voxel_m=0.04, allow_3dof=True,
                               max_range_m=6.0, progress=False)
        check("--allow-3dof reconstructs it and the report SAYS it is "
              "degraded, so a mesh can never quietly claim 6 DOF provenance",
              len(mesh) > 1000 and rep.degraded_3dof == 4
              and rep.no_pose6 == 4)

        s2 = os.path.join(root, "nofloor")
        _write_session(s2, _poses()[:4], floor_plane=None)
        mesh, rep = build_mesh(Session(s2), voxel_m=0.04, max_range_m=6.0,
                               lidar_offset=LIDAR_OFF, progress=False)
        check("a null floor_plane is a real state, not a crash: the frame is "
              "used on the raw datum and counted",
              rep.frames_used == 4 and rep.no_floor_plane == 4)

        check("a directory that is not a session is refused by name",
              _raises_session(lambda: Session(root)))

        # A truncated last line is what a crash mid-write leaves behind.
        s4 = os.path.join(root, "trunc")
        _write_session(s4, _poses()[:4])
        with open(os.path.join(s4, "frames.jsonl"), "a") as f:
            f.write('{"seq": 4, "pose6_leve')
        check("a half-written last line costs that frame and not the session",
              len(Session(s4)) == 4)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _raises_session(fn):
    try:
        fn()
    except SessionError:
        return True
    return False


# --------------------------------------------------------------------------
# group 5: the yaw invariant
# --------------------------------------------------------------------------

def test_yaw_invariant():
    print("\n[5] the yaw invariant between the two recorded poses")
    root = tempfile.mkdtemp(prefix="mesh_yaw_")
    try:
        good = os.path.join(root, "good")
        _write_session(good, _poses()[:6], yaw_align_rad=-0.09302)
        s = Session(good)
        worst = max(abs(f.yaw_disagreement()) for f in s.frames())
        check("on a current session pose6's quaternion and pose_xy_yaw agree "
              "to floating point, which is what says the yaw alignment is "
              "already folded in and must not be applied again",
              worst < 1e-9, f"worst {math.degrees(worst):.2e} deg")
        _, rep = build_mesh(s, voxel_m=0.04, max_range_m=6.0, progress=False)
        check("and the build reports the invariant holding, so a clean "
              "session says so out loud rather than saying nothing",
              rep.yaw_mismatch_frames == 0)

        # 16.12's rule: test the honest case AND the dishonest one.
        bad = os.path.join(root, "prefix")
        _write_session(bad, _poses()[:6], yaw_align_rad=-0.09302, yaw_bug=True)
        _, rep = build_mesh(Session(bad), voxel_m=0.04, max_range_m=6.0,
                            progress=False)
        check("a PRE-FIX session, where the alignment sat in pose_xy_yaw and "
              "not in the quaternion, is caught on every frame and the "
              "disagreement is reported as the 5.33 deg it is",
              rep.yaw_mismatch_frames == 6
              and abs(abs(rep.yaw_mismatch_deg) - 5.33) < 0.01,
              f"{rep.yaw_mismatch_frames} frames, "
              f"{rep.yaw_mismatch_deg:+.3f} deg")

        cal = Session(good).calibrations()
        check("the calibrations come from the session's own meta.json rather "
              "than from today's JSON files",
              cal["source"] == "meta.json"
              and abs(cal["lidar_offset"][0] - LIDAR_OFF[0]) < 1e-12
              and cal["yaw_in_quat"] is True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# group 6: a room whose dimensions are known
# --------------------------------------------------------------------------

def _report_walls(tag, mesh, limit_mm, room=ROOM):
    errs = _wall_errors(mesh, room)
    rms = [v[1] for v in errs.values() if v[1] == v[1]]
    mx = [v[2] for v in errs.values() if v[2] == v[2]]
    detail = "  ".join(f"{k} {v[1] * 1e3:.1f}/{v[2] * 1e3:.1f}"
                       for k, v in errs.items() if v[1] == v[1])
    check(f"{tag}: every wall of the 4.00 x 3.00 x 2.40 m room is found, and "
          f"none of them is more than {limit_mm:.0f} mm out",
          len(rms) == 6 and max(mx) * 1e3 < limit_mm,
          f"rms/max per wall, mm: {detail}")
    return errs


def test_room_noiseless():
    print("\n[6] a known room, exact depth")
    root = tempfile.mkdtemp(prefix="mesh_room_")
    try:
        _write_session(root, _poses())
        s = Session(root)
        for vox in (0.04, 0.02):
            t0 = time.time()
            mesh, rep = build_mesh(s, voxel_m=vox, max_range_m=6.0,
                                   progress=False)
            lo, hi = mesh.bounds()
            dim = hi - lo
            _report_walls(f"{vox * 100:.0f} cm voxels", mesh, 25.0)
            check(f"{vox * 100:.0f} cm voxels: the mesh's own extent is the "
                  f"room's, to a centimetre - a check that needs no plane fit "
                  f"and no vertex selection at all",
                  abs(dim[0] - 4.0) < 0.02 and abs(dim[1] - 3.0) < 0.02
                  and abs(dim[2] - 2.4) < 0.02,
                  f"{dim[0]:.3f} x {dim[1]:.3f} x {dim[2]:.3f} m, floor at "
                  f"z = {lo[2]:+.4f}, {rep.verts} vertices in "
                  f"{time.time() - t0:.1f} s")

        # The pillar is the self-occlusion case: a free-standing box with the
        # room's own walls behind it. If the integrator handled occlusion
        # wrongly it would be smeared into the floor or into the wall behind.
        #
        # MEASURED ON THE FACES, NOT ON THE BOUNDING BOX, and the difference
        # is instructive. Its bounding extent comes out 0.467 m against a true
        # 0.400: 222 vertices bulge up to 3.4 cm past the x = 2.2 face and
        # EVERY ONE of them sits in y = 1.32 to 1.38, hard against the convex
        # vertical edge at y = 1.4. That is a real and known TSDF artifact -
        # the projective SDF over-estimates the distance to a surface seen at
        # a grazing angle by 1/cos, and surface nets rounds a convex edge by
        # up to half a voxel on top of it - and it is confined to about 1.5
        # voxels around an edge. Reporting the bounding box would charge the
        # flat faces for it, which is the same mistake `_wall_errors` exists
        # to avoid.
        mesh, _ = build_mesh(s, voxel_m=0.02, max_range_m=6.0, progress=False)
        v = mesh.verts.astype(np.float64)
        n = mesh.compute_normals().astype(np.float64)
        worst = worst_rms = 0.0
        counts, rmss = [], []
        for ax, val, olo, ohi in ((0, 2.2, 1.06, 1.34), (0, 2.6, 1.06, 1.34),
                                  (1, 1.0, 2.26, 2.54), (1, 1.4, 2.26, 2.54)):
            other = 1 - ax
            m = ((np.abs(v[:, ax] - val) < 0.06) & (np.abs(n[:, ax]) > 0.9)
                 & (v[:, other] > olo) & (v[:, other] < ohi)
                 & (v[:, 2] > 0.15) & (v[:, 2] < 0.85))
            counts.append(int(m.sum()))
            if m.sum():
                e = v[m, ax] - val
                rmss.append(float(np.sqrt((e ** 2).mean())))
                worst = max(worst, float(np.abs(e).max()))
                worst_rms = max(worst_rms, rmss[-1])
        # The bars: every face has to be FOUND, its rms has to be a quarter of
        # a voxel, and no single vertex on it may be a whole voxel out. The
        # y = 1.0 face gets only 29 vertices because the drive rarely looks
        # at it squarely, which is a property of the poses and not of the
        # reconstruction - so the count bar is "found at all" rather than a
        # number that would quietly encode how this particular loop drives.
        check("all four faces of the free-standing 0.40 x 0.40 x 1.00 m "
              "pillar land on the box, so a surface with room behind it is "
              "not smeared into the wall",
              len(rmss) == 4 and min(counts) > 20 and worst_rms < 0.005
              and worst < 0.02,
              f"face vertex counts {counts}, rms per face "
              f"{[round(r * 1e3, 1) for r in rmss]} mm, worst single vertex "
              f"{worst * 1e3:.1f} mm")
        near = v[(v[:, 0] > 1.9) & (v[:, 0] < 2.9) & (v[:, 1] > 0.7)
                 & (v[:, 1] < 1.7) & (v[:, 2] > 0.1) & (v[:, 2] < 0.9)]
        ex = np.array([near[:, 0].max() - near[:, 0].min(),
                       near[:, 1].max() - near[:, 1].min()])
        check("and its bounding extent is within four voxels of 0.40 m, which "
              "is the convex-edge rounding above and not a placement error",
              len(near) > 500 and float(np.abs(ex - 0.4).max()) < 0.08,
              f"{ex[0]:.3f} x {ex[1]:.3f} m against 0.400, i.e. "
              f"{float(np.abs(ex - 0.4).max()) / 0.02:.1f} voxels of rounding")

        # Colour is a PLACEMENT test: each surface has its own colour, so a
        # wall wearing the wrong one means the projection put the pixel in the
        # wrong place, which no geometric check would catch.
        c = mesh.colours.astype(np.int32)
        n = mesh.compute_normals().astype(np.float64)
        sel = (np.abs(v[:, 0] - 4.0) < 0.03) & (np.abs(n[:, 0]) > 0.9) \
            & (v[:, 1] > 0.5) & (v[:, 1] < 2.5) & (v[:, 2] > 0.3) \
            & (v[:, 2] < 1.5)
        d = np.abs(c[sel] - FACE_RGB[1].astype(np.int32)).max(axis=1)
        check("the x = 4 wall wears the x = 4 wall's colour, on more than 99% "
              "of its vertices, through a real JPEG",
              int(sel.sum()) > 500 and float((d < 40).mean()) > 0.99,
              f"{int(sel.sum())} vertices, "
              f"{100.0 * float((d < 40).mean()):.1f}% within 40 levels of the "
              f"true colour (JPEG q85 is most of that)")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_room_noisy():
    print("\n[7] the same room with D455-like depth noise")
    root = tempfile.mkdtemp(prefix="mesh_noisy_")
    try:
        # 0.5% of range, which is inside the D455's quoted "under 2% at 4 m"
        # and about what it manages on a textured wall in good light.
        _write_session(root, _poses(), noise=0.005, seed=11)
        s = Session(root)
        mesh, rep = build_mesh(s, voxel_m=0.02, max_range_m=6.0,
                               progress=False)
        errs = _report_walls("2 cm voxels, 0.5% depth noise", mesh, 25.0)
        rms_on = float(np.mean([v[1] for v in errs.values()]))

        mesh2, _ = build_mesh(s, voxel_m=0.02, max_range_m=6.0,
                              bilateral=False, progress=False)
        e2 = _wall_errors(mesh2)
        rms_off = float(np.mean([v[1] for v in e2.values()]))
        check("the bilateral filter measurably improves the walls rather than "
              "being decoration",
              rms_on < rms_off,
              f"mean wall rms {rms_off * 1e3:.2f} mm without it, "
              f"{rms_on * 1e3:.2f} mm with it, "
              f"{100.0 * (1.0 - rms_on / rms_off):.0f}% better")
        check("and it produces a SMALLER mesh, because the speckle it removes "
              "was surface the extractor had to wrap",
              len(mesh) < len(mesh2),
              f"{len(mesh)} vertices against {len(mesh2)}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_room_odd_poses():
    print("\n[8] the same room from poses the 3 DOF path cannot express")
    root = tempfile.mkdtemp(prefix="mesh_odd_")
    try:
        # 5 deg of roll, 3 deg of pitch, 4 cm of z and every heading offset
        # past 180 degrees: the tank on a threshold, which is the case
        # `pose_xy_yaw` throws away.
        _write_session(root, _poses(z=0.04, roll=math.radians(5.0),
                                    pitch=math.radians(3.0), extra_yaw=190.0))
        s = Session(root)
        mesh, _ = build_mesh(s, voxel_m=0.02, max_range_m=6.0, progress=False)
        _report_walls("roll 5 deg, pitch 3 deg, z +0.04, yaw +190", mesh, 25.0)

        # And the control that gives that number meaning: the SAME frames
        # placed by the 3 DOF pose, which is what this file exists to avoid.
        rows = os.path.join(root, "frames.jsonl")
        with open(rows) as f:
            lines = [json.loads(x) for x in f if x.strip()]
        flat = os.path.join(root, "flat")
        os.makedirs(os.path.join(flat, "frames"), exist_ok=True)
        shutil.copy(os.path.join(root, "meta.json"),
                    os.path.join(flat, "meta.json"))
        for fn in os.listdir(os.path.join(root, "frames")):
            os.symlink(os.path.join(root, "frames", fn),
                       os.path.join(flat, "frames", fn))
        with open(os.path.join(flat, "frames.jsonl"), "w") as f:
            for r in lines:
                r = dict(r)
                r["pose6_levelled"] = None
                f.write(json.dumps(r) + "\n")
        m3, _ = build_mesh(Session(flat), voxel_m=0.02, max_range_m=6.0,
                           allow_3dof=True, progress=False)
        e6 = _wall_errors(mesh)
        e3 = _wall_errors(m3)
        r6 = float(np.mean([v[1] for v in e6.values() if v[1] == v[1]]))
        r3 = float(np.mean([v[1] for v in e3.values() if v[1] == v[1]]))
        check("the 6 DOF pose is not merely tidier: placing the SAME frames "
              "from pose_xy_yaw smears the walls by an order of magnitude, "
              "which is the whole reason this file refuses to do it",
              r3 > 8.0 * r6,
              f"mean wall rms {r6 * 1e3:.2f} mm from pose6, {r3 * 1e3:.2f} mm "
              f"from pose_xy_yaw")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# group 9: the floor datum
# --------------------------------------------------------------------------

def test_floor_datum():
    print("\n[9] the floor plane as the datum for pose6's z")
    # The unit properties first, because they are what the end-to-end test
    # would only tell you about indirectly.
    for abc in ((0.0, 0.0, 0.0), (0.0, 0.0, 0.37), (0.03, -0.02, -0.21)):
        r, t = level_to_floor(np.eye(3), np.array([1.5, -0.9, 0.6]), abc)
        a, b, c = abc
        pts = np.array([[2.0, 1.0, a * 2.0 + b * 1.0 + c],
                        [-1.0, 3.0, a * -1.0 + b * 3.0 + c]])
        got = pts @ r.T + (t - r @ np.array([1.5, -0.9, 0.6]))
        check(f"the levelling for floor {abc} is rigid and puts that floor at "
              f"z = 0",
              float(np.abs(got[:, 2]).max()) < 1e-9
              and float(np.abs(r @ r.T - np.eye(3)).max()) < 1e-12
              and abs(float(np.linalg.det(r)) - 1.0) < 1e-12,
              f"floor points land at z = {got[:, 2].max():+.2e}")
    r, t = level_to_floor(np.eye(3), np.array([0.0, 0.0, 1.0]),
                          (0.0, 0.0, 0.37))
    check("with a level floor the levelling is exactly a drop in z, so it "
          "reduces to what the live cloud path does",
          float(np.abs(r - np.eye(3)).max()) < 1e-15
          and abs(t[2] - 0.63) < 1e-12 and abs(t[0]) < 1e-15)

    root = tempfile.mkdtemp(prefix="mesh_floor_")
    try:
        # A session recorded on an origin 0.37 m BELOW the floor: every pose
        # and the whole room are shifted up in the recorded frame, and the
        # floor_plane row says so.
        shift = 0.37
        world = (np.eye(3), np.array([0.0, 0.0, -shift]))
        _write_session(root, _poses(z=shift), floor_plane=(0.0, 0.0, shift),
                       world=world)
        s = Session(root)
        mesh, rep = build_mesh(s, voxel_m=0.02, max_range_m=6.0,
                               progress=False)
        _report_walls("origin 0.37 m off the floor, --z-mode plane", mesh,
                      25.0)
        check("and no frame was missing its datum",
              rep.no_floor_plane == 0 and rep.z_mode == "plane")

        raw, _ = build_mesh(s, voxel_m=0.04, max_range_m=6.0, z_mode="raw",
                            progress=False)
        lo, _ = raw.bounds()
        check("--z-mode raw leaves the room 0.37 m up, which is the control "
              "that says the levelling was doing the work",
              abs(lo[2] - shift) < 0.02,
              f"floor at z = {lo[2]:+.3f} raw against "
              f"{mesh.bounds()[0][2]:+.3f} levelled")

        # And a TILTED floor: the recorded frame is rotated 2 degrees, which
        # is the loose-mount residual CLAUDE.md 20.14 measured.
        tilt = math.radians(2.0)
        r_w = np.array([[math.cos(tilt), 0.0, math.sin(tilt)],
                        [0.0, 1.0, 0.0],
                        [-math.sin(tilt), 0.0, math.cos(tilt)]])
        # world maps recorded -> room, so the recorded frame is the room
        # rotated by r_w^T; the floor's normal in recorded coordinates is
        # r_w^T @ z_hat, giving the plane below.
        n = r_w.T @ np.array([0.0, 0.0, 1.0])
        abc = (-n[0] / n[2], -n[1] / n[2], 0.0)
        tilted = os.path.join(root, "tilted")
        poses = [((tuple(r_w.T @ np.array([p[0], p[1], p[2]])) + p[3:]), a, b)
                 for p, a, b in _poses()]
        # Rotating the position is not enough - the ORIENTATION has to be in
        # the recorded frame too, so this rebuilds each quaternion from the
        # rotated rotation matrix rather than shifting only the translation.
        fixed = []
        for (p6, a, b) in poses:
            from sensor_geom import matrix_to_quat
            rc = r_w.T @ quat_to_matrix(*p6[3:])
            fixed.append((tuple(p6[:3]) + matrix_to_quat(rc), a, b))
        _write_session(tilted, fixed, floor_plane=abc, world=(r_w, np.zeros(3)))
        mesh, _ = build_mesh(Session(tilted), voxel_m=0.02, max_range_m=6.0,
                             progress=False)
        v = mesh.verts.astype(np.float64)
        nrm = mesh.compute_normals().astype(np.float64)
        fl = (np.abs(v[:, 2]) < 0.06) & (np.abs(nrm[:, 2]) > 0.9) \
            & (v[:, 0] > 0.4) & (v[:, 0] < 3.6) & (v[:, 1] > 0.4) \
            & (v[:, 1] < 2.6)
        check("a 2 deg tilt in the recorded frame is removed by the floor "
              "plane, leaving a floor that is flat and at z = 0 rather than "
              "one that climbs 14 cm across the room",
              int(fl.sum()) > 500
              and float(np.abs(v[fl, 2]).max()) < 0.02,
              f"{int(fl.sum())} floor vertices, worst |z| "
              f"{float(np.abs(v[fl, 2]).max()) * 1e3:.1f} mm, spread over "
              f"{v[fl, 0].max() - v[fl, 0].min():.2f} m of x")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# group 11: the lever arm, pinned against the deployed _odom
# --------------------------------------------------------------------------

class _Stub:
    pass


def _odom_msg(px, py, pz, q):
    """The two fields of a ROS Odometry message `_odom` actually reads."""
    m, m.pose, m.twist = _Stub(), _Stub(), _Stub()
    m.pose.pose, m.twist.twist = _Stub(), _Stub()
    m.pose.pose.position, m.pose.pose.orientation = _Stub(), _Stub()
    m.pose.pose.position.x = px
    m.pose.pose.position.y = py
    m.pose.pose.position.z = pz
    (m.pose.pose.orientation.x, m.pose.pose.orientation.y,
     m.pose.pose.orientation.z, m.pose.pose.orientation.w) = q
    m.twist.twist.linear, m.twist.twist.angular = _Stub(), _Stub()
    m.twist.twist.linear.x = m.twist.twist.linear.y = 0.0
    m.twist.twist.angular.z = 0.0
    return m


def _drive_odom(yaw_off, q):
    """Run the REAL `Ros2SourceV2._odom` on one sample and return it.

    A stub instead of a ROS node, the same way `tests/test_colour_fusion.py`
    group 16 does it: the method only touches `self.R`, `self.off`,
    `self.yaw_off` and `self.floor`, so nothing here needs rclpy and the code
    under test is the deployed code rather than a description of it.

    `self.R` is a real 29.7 deg mount tilt, not the identity, so the
    `R M R.T` composition is exercised instead of collapsing.
    """
    st = _Stub()
    tilt = math.radians(29.7)
    st.R = np.array([[math.cos(tilt), 0.0, math.sin(tilt)],
                     [0.0, 1.0, 0.0],
                     [-math.sin(tilt), 0.0, math.cos(tilt)]])
    st.off = LIDAR_OFF
    st.yaw_off = yaw_off
    st.floor = None
    import control_node_v2 as CN2
    CN2.Ros2SourceV2._odom(st, _odom_msg(0.7, -1.3, 0.41, q))
    return st


def _q_for_chassis(st_R, r_chassis):
    """The quaternion FAST-LIO would have to publish for `_odom` to compute
    this chassis orientation, i.e. the inverse of its `R M R.T`."""
    from sensor_geom import matrix_to_quat
    return matrix_to_quat(st_R.T @ r_chassis @ st_R)


def test_lever_arm():
    print("\n[11] the LiDAR lever arm, against control_node_v2._odom itself")
    tilt = math.radians(29.7)
    st_R = np.array([[math.cos(tilt), 0.0, math.sin(tilt)],
                     [0.0, 1.0, 0.0],
                     [-math.sin(tilt), 0.0, math.cos(tilt)]])
    offs = (0.0, math.radians(-5.33), math.radians(30.0))

    # -- flat: the three forms must agree EXACTLY ---------------------------
    worst = worst_naive = 0.0
    for yaw_off in offs:
        for yaw in (-2.9, -0.4, 0.0, 1.2, 3.0):
            q = _q_for_chassis(st_R, _rz(yaw))
            st = _drive_odom(yaw_off, q)
            _, p = chassis_from_pose6(st.pose6, LIDAR_OFF, yaw_off)
            worst = max(worst, float(np.abs(p[:2] - np.array(st.pose[:2])).max()))
            _, pn = chassis_from_pose6(st.pose6, LIDAR_OFF, 0.0)
            worst_naive = max(worst_naive,
                              float(np.abs(pn[:2] - np.array(st.pose[:2])).max()))
    check("on a level tank the chassis position is EXACTLY the one the "
          "deployed _odom publishes, at three yaw alignments",
          worst < 1e-12,
          f"worst disagreement {worst * 1e3:.2e} mm over 15 poses")

    # 16.12's rule, and the reason this check exists at all: assert that the
    # WRONG form fails, or the fix can silently revert and every test still
    # passes. The synthetic room cannot see this - it renders and
    # reconstructs through the same chain, so a rigid offset cancels.
    check("and NOT un-rotating the arm - what 'the quaternion already carries "
          "the alignment' reads like - is wrong by millimetres, so the fix "
          "cannot quietly revert",
          worst_naive > 3e-3,
          f"the naive form is {worst_naive * 1e3:.3f} mm out at the widest "
          f"alignment swept (30 deg) and 5.35 mm at the tank's real -5.33, "
          f"against {worst * 1e3:.2e} mm")

    # -- with roll and pitch: the 6 DOF form is BETTER than _odom -----------
    rng = np.random.default_rng(5)
    worst6 = 0.0
    differs = 0
    for yaw_off in offs:
        for _ in range(20):
            yaw = rng.uniform(-math.pi, math.pi)
            pitch = math.radians(rng.uniform(-5.0, 5.0))
            roll = math.radians(rng.uniform(-5.0, 5.0))
            r_ch = quat_to_matrix(*_quat(yaw, pitch, roll))
            st = _drive_odom(yaw_off, _q_for_chassis(st_R, r_ch))
            _, p = chassis_from_pose6(st.pose6, LIDAR_OFF, yaw_off)
            d = float(np.abs(p[:2] - np.array(st.pose[:2])).max())
            worst6 = max(worst6, d)
            differs += d > 1e-9
    # THE BAR IS DERIVED, not picked. `_odom` swings the whole 0.0575 m arm in
    # the plane; the 6 DOF form swings its HORIZONTAL PROJECTION, which is
    # shorter by (1 - cos(roll) * cos(pitch)). At 5 degrees of each that is
    # 0.76%, so 0.44 mm, and anything under it is this effect while anything
    # over it is a second error hiding behind it.
    bound = LIDAR_OFF[0] * (1.0 - math.cos(math.radians(5.0)) ** 2)
    check("with the tank rolled and pitched 5 deg the two agree to under half "
          "a millimetre, and the residual is the arm swinging out of the "
          "plane - which this form models and _odom's planar one cannot",
          worst6 < bound and differs == 60,
          f"worst {worst6 * 1e3:.3f} mm against the {bound * 1e3:.3f} mm the "
          f"arm's horizontal foreshortening allows, and all {differs} of 60 "
          f"differ from the planar form rather than being a copy of it")

    # -- and the whole camera pose inherits it ------------------------------
    mount = CameraMount()
    q = _q_for_chassis(st_R, _rz(0.8))
    st = _drive_odom(math.radians(-5.33), q)
    _, t_ok = camera_pose_6dof(st.pose6, mount, 0.0, 0.0, LIDAR_OFF,
                               yaw_align_rad=math.radians(-5.33))
    _, t_bad = camera_pose_6dof(st.pose6, mount, 0.0, 0.0, LIDAR_OFF)
    shift = float(np.linalg.norm(t_ok - t_bad))
    check("the camera centre moves by the same millimetres, so this is a "
          "reconstruction error and not an internal bookkeeping detail",
          3e-3 < shift < 8e-3,
          f"the camera sits {shift * 1e3:.2f} mm away from where the naive "
          f"form puts it, on every frame of every session")


# --------------------------------------------------------------------------
# group 10: the files
# --------------------------------------------------------------------------

def test_files():
    print("\n[10] the two files a browser and a mesh tool read")
    vol = TV.from_sdf(lambda p: np.linalg.norm(p, axis=1) - 0.4,
                      (-0.6, -0.6, -0.6), (0.6, 0.6, 0.6), 0.05,
                      colour_fn=lambda p: np.clip(
                          (p + 0.6) * 200.0, 0, 255).astype(np.uint8))
    mesh = vol.extract_mesh()
    root = tempfile.mkdtemp(prefix="mesh_files_")
    try:
        ply = mesh.write_ply(os.path.join(root, "m.ply"))
        raw = open(ply, "rb").read()
        head = raw[:raw.index(b"end_header\n") + 11]
        body = len(raw) - len(head)
        want = len(mesh) * (6 * 4 + 3) + mesh.tris.shape[0] * (1 + 12)
        check("the PLY's binary body is exactly the size its header promises",
              b"binary_little_endian" in head and body == want,
              f"{body} bytes, header implies {want}")

        glb = mesh.write_glb(os.path.join(root, "m.glb"))
        raw = open(glb, "rb").read()
        magic, ver, total = struct.unpack("<III", raw[:12])
        jlen, jtag = struct.unpack("<II", raw[12:20])
        js = json.loads(raw[20:20 + jlen])
        blen, btag = struct.unpack("<II", raw[20 + jlen:28 + jlen])
        check("the GLB has a valid header, both chunks, and a length that "
              "matches the file",
              magic == 0x46546C67 and ver == 2 and total == len(raw)
              and jtag == 0x4E4F534A and btag == 0x004E4942
              and 28 + jlen + blen == len(raw),
              f"{len(raw)} bytes, json {jlen}, bin {blen}")
        acc = js["accessors"]
        check("its accessors describe the mesh that was written, and every "
              "buffer view is 4-byte aligned as glTF requires",
              acc[0]["count"] == mesh.tris.size
              and acc[1]["count"] == len(mesh) and acc[3]["count"] == len(mesh)
              and all(v["byteOffset"] % 4 == 0 for v in js["bufferViews"]),
              f"{acc[0]['count']} indices, {acc[1]['count']} vertices")

        # The node matrix is what makes a Z-up room stand up in a Y-up viewer,
        # and getting it wrong lays the room on its side in every browser
        # while every number in the file stays correct.
        m = np.array(js["nodes"][0]["matrix"]).reshape(4, 4).T
        up = m[:3, :3] @ np.array([0.0, 0.0, 1.0])
        check("the node matrix stands the room up for a Y-up viewer, is a "
              "proper rotation, and leaves the VERTICES in the robot's frame",
              abs(up[1] - 1.0) < 1e-12
              and abs(float(np.linalg.det(m[:3, :3])) - 1.0) < 1e-12,
              f"robot +Z maps to {np.round(up, 3)} in the viewer")

        lo = np.array(acc[1]["min"])
        hi = np.array(acc[1]["max"])
        check("POSITION carries the min and max glTF requires, and they are "
              "the mesh's own bounds in metres",
              np.abs(lo - mesh.verts.min(axis=0)).max() < 1e-6
              and np.abs(hi - mesh.verts.max(axis=0)).max() < 1e-6)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------
# an optional bench, because the numbers in the report have to come from
# somewhere and a claim about memory is worth as much as it was measured
# --------------------------------------------------------------------------

def bench():
    print("\n" + "=" * 74)
    print("BENCH - the same room at three voxel sizes, 848x480, 28 frames")
    print("=" * 74)
    root = tempfile.mkdtemp(prefix="mesh_bench_")
    try:
        t0 = time.time()
        _write_session(root, _poses(), size=(848, 480), noise=0.005, seed=3)
        print(f"  rendered the session in {time.time() - t0:.1f} s")
        s = Session(root)
        # peak RSS is the PROCESS's, so it only ever climbs across the rows
        # and it includes the decoded frames and numpy's own arenas. `volMB`
        # is the volume itself and is the number that scales.
        print(f"\n  {'voxel':>6} {'blocks':>8} {'Mvoxel':>8} {'volMB':>7} "
              f"{'integ_s':>8} {'extract_s':>10} {'verts':>9} {'wallRMS':>8} "
              f"{'peakMB':>7}")
        for vox in (0.04, 0.02, 0.01):
            mesh, rep = build_mesh(s, voxel_m=vox, max_range_m=6.0,
                                   progress=False)
            e = _wall_errors(mesh)
            rms = np.mean([v[1] for v in e.values() if v[1] == v[1]]) * 1e3
            print(f"  {vox:>6.2f} {rep.blocks:>8d} {rep.voxels / 1e6:>8.2f} "
                  f"{rep.volume_mb:>7.1f} {rep.integrate_s:>8.1f} "
                  f"{rep.extract_s:>10.1f} {rep.verts:>9d} {rms:>7.2f}mm "
                  f"{rep.peak_mb:>7.0f}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    print("=" * 74)
    print("SESSION TO MESH - the frame chain, the isosurface, and a known room")
    print("=" * 74)
    test_frame_chain()
    test_isosurface()
    test_depth_filter()
    test_session_refusals()
    test_yaw_invariant()
    test_room_noiseless()
    test_room_noisy()
    test_room_odd_poses()
    test_floor_datum()
    test_lever_arm()
    test_files()
    if "--bench" in sys.argv:
        bench()
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed"
          if bad else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
