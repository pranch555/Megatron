#!/usr/bin/env python3
"""The colour point cloud: the frame chain, the occlusion test, and the wire.

WHAT THIS FILE IS DEFENDING, and it is one sentence: the camera may TINT a
voxel the LiDAR built and it may not create, move, delete or mis-attribute
one. Every group below is a way that promise can be broken quietly.

THE ASSERTIONS ARE ABOUT DIRECTIONS AND OUTCOMES, NOT ABOUT MATRICES.
CLAUDE.md 14.1 is the rule and it was written after obs 6/7 shipped a
WORLD-frame angle into a robot-frame observation for weeks: the test that
pinned it asserted `sin^2 + cos^2 = 1`, which is true in either frame, so it
tested neither. A rotation matrix being orthonormal says nothing about which
way the camera is looking. So group 1 asks where the camera POINTS when the
tank turns, when the gimbal pans, and when it tilts, and group 3 asks whether
a wall behind a box gets the box's colour.

GROUP 3 IS THE ONE THAT MATTERS MOST. REALSENSE_PLAN 3.2 calls the occlusion
test "not optional" and names it "the single biggest source of ugly artifacts
in every system of this shape". The LiDAR sits at 0.255 m and the camera rides
above it, so the two viewpoints genuinely differ and a wall two metres behind
a box projects into the same pixels as the box. Without the test the room
comes out striped, and striped in a way that looks like a calibration problem
rather than like a missing test.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import camera_link as CL
import colour_fusion as CF
from camera_client import MAX_POSE_GAP_S, Pose6Buffer, PoseBuffer
from camera_session import SessionRecorder
from cloud_map import CloudMap
from colour_fusion import (CameraMount, Intrinsics, camera_to_odom, fuse_frame,
                           min_max_filter)

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def _raises(fn, kind=Exception, what=""):
    try:
        fn()
    except kind as e:
        return what.lower() in str(e).lower() if what else True
    return False


# --------------------------------------------------------------------------

INTR = Intrinsics(width=160, height=120, fx=80.0, fy=80.0, ppx=79.5, ppy=59.5)
FLAT = CameraMount(base_x_m=0.0, base_y_m=0.0, base_z_m=0.0)


def _render(r_cam, t_cam, intr, surfaces):
    """A depth and colour image of `surfaces`, cast through the real rays.

    Each surface is a plane x = X in ODOM with an optional (y, z) window and a
    BGR colour. Casting the true rays rather than hand-filling pixels is what
    makes the fixture able to catch a projection error: if `project()` and this
    disagree, the colours land on the wrong voxels and group 3 fails.
    """
    u, v = np.meshgrid(np.arange(intr.width, dtype=np.float64),
                       np.arange(intr.height, dtype=np.float64))
    d_opt = np.stack([(u - intr.ppx) / intr.fx,
                      (v - intr.ppy) / intr.fy,
                      np.ones_like(u)], -1)
    d_odom = d_opt @ r_cam.T
    depth = np.zeros((intr.height, intr.width), np.float32)
    colour = np.zeros((intr.height, intr.width, 3), np.uint8)
    best = np.full((intr.height, intr.width), np.inf)
    for x_plane, hw, hh, bgr in surfaces:
        dx = d_odom[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(np.abs(dx) > 1e-9, (x_plane - t_cam[0]) / dx, np.inf)
        yy = t_cam[1] + s * d_odom[..., 1]
        zz = t_cam[2] + s * d_odom[..., 2]
        hit = (s > 0) & np.isfinite(s) & (s < best)
        if hw is not None:
            hit &= (np.abs(yy - t_cam[1]) <= hw) & (np.abs(zz - t_cam[2]) <= hh)
        best = np.where(hit, s, best)
        # depth is the OPTICAL z, and the optical z of a point at parameter s
        # along a ray whose optical z component is 1 is exactly s.
        depth[hit] = s[hit].astype(np.float32)
        colour[hit] = bgr
    return depth, colour


def _grid(x_plane, half, n=41, about=(0.0, 0.0)):
    gy, gz = np.meshgrid(np.linspace(-half, half, n) + about[0],
                         np.linspace(-half, half, n) + about[1])
    return np.stack([np.full(gy.size, x_plane), gy.ravel(), gz.ravel()], -1)


# -- 1 -------------------------------------------------------------------

def test_frames():
    print("\n1. the frame chain: WHICH WAY does the camera point")
    m = FLAT
    R, t = camera_to_odom((0.0, 0.0, 0.0), m)
    look = R @ np.array([0.0, 0.0, 1.0])
    check("level, yaw 0, the camera looks along +X (forward)",
          np.allclose(look, [1, 0, 0], atol=1e-9), f"look = {np.round(look, 6)}")
    right = R @ np.array([1.0, 0.0, 0.0])
    down = R @ np.array([0.0, 1.0, 0.0])
    check("optical +X is the robot's RIGHT (-Y), not its left",
          np.allclose(right, [0, -1, 0], atol=1e-9), f"+X -> {np.round(right, 6)}")
    check("optical +Y is DOWN (-Z), which is what makes the image not "
          "upside down", np.allclose(down, [0, 0, -1], atol=1e-9))

    R2, _ = camera_to_odom((0.0, 0.0, 0.0), m, pan_left_deg=90.0)
    l2 = R2 @ np.array([0.0, 0.0, 1.0])
    check("pan_left_deg +90 turns the view to the tank's LEFT (+Y)",
          np.allclose(l2, [0, 1, 0], atol=1e-9), f"look = {np.round(l2, 6)}")

    R3, _ = camera_to_odom((0.0, 0.0, 0.0), m, tilt_down_deg=30.0)
    l3 = R3 @ np.array([0.0, 0.0, 1.0])
    check("tilt_down_deg +30 lowers the view (-Z), it does not raise it",
          l3[2] < -0.49 and l3[0] > 0.86, f"look = {np.round(l3, 6)}")

    R4, _ = camera_to_odom((0.0, 0.0, math.pi / 2), m)
    l4 = R4 @ np.array([0.0, 0.0, 1.0])
    check("the tank's yaw carries the camera: yaw 90 looks along +Y",
          np.allclose(l4, [0, 1, 0], atol=1e-9))

    # PAN CARRIES TILT. Applying them the other way round gives a different
    # answer, and this is the assertion that says which order is implemented.
    Rm, _ = camera_to_odom((0, 0, 0), m, pan_left_deg=90.0, tilt_down_deg=45.0)
    lm = Rm @ np.array([0.0, 0.0, 1.0])
    check("pan then tilt: pan 90 + tilt 45 looks left AND down, with no "
          "forward component left",
          abs(lm[0]) < 1e-9 and lm[1] > 0.7 and lm[2] < -0.7,
          f"look = {np.round(lm, 6)}")

    # The mount offsets have to move the camera, in the chassis frame.
    mm = CameraMount(base_x_m=-0.096, base_z_m=0.4064)
    _, t0 = camera_to_odom((0.0, 0.0, 0.0), mm)
    _, t9 = camera_to_odom((0.0, 0.0, math.pi / 2), mm)
    check("the mount offset rotates WITH the tank, it is not a world offset",
          np.allclose(t0, [-0.096, 0, 0.4064], atol=1e-9)
          and np.allclose(t9, [0, -0.096, 0.4064], atol=1e-9),
          f"yaw 0 {np.round(t0, 4)}, yaw 90 {np.round(t9, 4)}")


# -- 2 -------------------------------------------------------------------

def test_projection():
    print("\n2. projection, the range window and the image edge")
    R, t = camera_to_odom((0.0, 0.0, 0.0), FLAT)
    # A point dead ahead lands on the principal point.
    u, v = INTR.project(np.array([[0.0, 0.0, 2.0]]))
    check("a point on the optical axis projects to the principal point",
          abs(u[0] - INTR.ppx) < 1e-9 and abs(v[0] - INTR.ppy) < 1e-9)
    u, v = INTR.project(np.array([[0.5, 0.25, 2.0]]))
    check("+X in the image is right and +Y is down, at the right scale",
          abs(u[0] - (INTR.ppx + 20.0)) < 1e-9
          and abs(v[0] - (INTR.ppy + 10.0)) < 1e-9)

    depth = np.full((120, 160), 3.0, np.float32)
    colour = np.zeros((120, 160, 3), np.uint8)
    colour[:] = (10, 20, 30)

    # Behind the camera. This is the one that renders beautifully when it is
    # wrong: a negative z folds the room behind onto the image as a mirror.
    behind = np.array([[-3.0, 0.0, 0.0]])
    p, rgb, st = fuse_frame(behind, depth, colour, INTR, R, t)
    check("a voxel BEHIND the camera is refused, not mirrored onto the image",
          p.shape[0] == 0 and st.behind == 1)

    near = np.array([[0.2, 0.0, 0.0]])
    _, _, st = fuse_frame(near, depth, colour, INTR, R, t)
    check(f"a voxel inside the {CF.MIN_RANGE_M} m minimum range is refused",
          st.behind == 1)
    far = np.array([[CF.MAX_RANGE_M + 1.0, 0.0, 0.0]])
    _, _, st = fuse_frame(far, depth, colour, INTR, R, t)
    check(f"a voxel past the {CF.MAX_RANGE_M} m colour range is refused", st.behind == 1)

    # The edge margin, asserted as a DIFFERENCE so it cannot pass by accident.
    # A voxel just inside the frame but within the margin must be refused and
    # the same voxel with margin 0 must be accepted.
    x = 3.0
    y_edge = -(INTR.width / 2 - 3) / INTR.fx * x     # 3 px from the right edge
    edge_v = np.array([[x, y_edge, 0.0]])
    _, _, st_m = fuse_frame(edge_v, depth, colour, INTR, R, t)
    _, _, st_0 = fuse_frame(edge_v, depth, colour, INTR, R, t, edge_margin_px=0)
    check("a voxel 3 px from the frame edge is refused by the margin and "
          "accepted without it",
          st_m.off_image == 1 and st_0.coloured == 1,
          f"margin {CF.EDGE_MARGIN_PX} px: off_image={st_m.off_image}, "
          f"margin 0: coloured={st_0.coloured}")


# -- 3 -------------------------------------------------------------------

def test_occlusion():
    print("\n3. THE OCCLUSION TEST: a wall behind a box must not wear its "
          "colour")
    R, t = camera_to_odom((0.0, 0.0, 0.0), FLAT)
    WALL_X, BOX_X, BHW = 3.0, 1.5, 0.25
    WALL_BGR, BOX_BGR = (0, 0, 255), (0, 255, 0)          # red, green
    depth, colour = _render(R, t, INTR,
                            [(WALL_X, None, None, WALL_BGR),
                             (BOX_X, BHW, BHW, BOX_BGR)])
    wall = _grid(WALL_X, 1.0, 41)
    box = _grid(BOX_X, BHW - 0.02, 9)
    pts = np.vstack([wall, box])
    kept, rgb, st = fuse_frame(pts, depth, colour, INTR, R, t, min_range_m=0.1)

    # The box's shadow on the wall, by similar triangles from the camera.
    shadow_half = BHW * WALL_X / BOX_X
    in_shadow = ((np.abs(wall[:, 1]) <= shadow_half)
                 & (np.abs(wall[:, 2]) <= shadow_half))
    kept_keys = {tuple(np.round(k, 6)) for k in kept}
    wall_kept = np.array([tuple(np.round(w, 6)) in kept_keys for w in wall])
    check(f"not one of the {int(in_shadow.sum())} wall voxels in the box's "
          "shadow is coloured",
          int((in_shadow & wall_kept).sum()) == 0,
          f"{int(st.occluded)} refused as occluded, "
          f"{int(st.depth_edge)} at the silhouette")
    check("and the wall OUTSIDE the shadow still colours, so the test is not "
          "simply refusing everything",
          int((~in_shadow & wall_kept).sum()) == int((~in_shadow).sum()),
          f"{int((~in_shadow & wall_kept).sum())} of {int((~in_shadow).sum())}")

    # No green anywhere on the wall, and no red anywhere on the box.
    is_green = (rgb[:, 1] > 200) & (rgb[:, 0] < 60)
    is_red = (rgb[:, 0] > 200) & (rgb[:, 1] < 60)
    on_wall = np.abs(kept[:, 0] - WALL_X) < 0.01
    on_box = np.abs(kept[:, 0] - BOX_X) < 0.01
    check("no wall voxel wears the BOX's colour",
          int((on_wall & is_green).sum()) == 0)
    check("no box voxel wears the WALL's colour",
          int((on_box & is_red).sum()) == 0)
    check("the box itself is coloured, so the box is not simply invisible",
          int((on_box & is_green).sum()) > 0,
          f"{int((on_box & is_green).sum())} box voxels green")


# -- 4 -------------------------------------------------------------------

def test_refusals():
    print("\n4. the three ways a voxel is refused, each counted separately")
    R, t = camera_to_odom((0.0, 0.0, 0.0), FLAT)
    colour = np.zeros((120, 160, 3), np.uint8)
    colour[:] = (5, 5, 5)

    # SEE THROUGH: the camera reports something further than the voxel, so the
    # LiDAR has surface the stereo missed. Colouring would paint the far wall
    # onto the near voxel.
    depth = np.full((120, 160), 4.0, np.float32)
    v = np.array([[2.0, 0.0, 0.0]])
    _, _, st = fuse_frame(v, depth, colour, INTR, R, t)
    check("depth FURTHER than the voxel is refused (see_through), because a "
          "thin object the stereo missed must not wear the far wall's colour",
          st.see_through == 1 and st.coloured == 0)

    # NO DEPTH: an invalid patch cannot be tested, so it is not passed.
    depth = np.zeros((120, 160), np.float32)
    _, _, st = fuse_frame(v, depth, colour, INTR, R, t)
    check("depth INVALID is refused (no_depth), counted apart from an "
          "occlusion because a glossy floor and a box in the way need "
          "different fixes",
          st.no_depth == 1 and st.occluded == 0)

    # A NaN must behave exactly as a zero does, not leak through a comparison.
    depth = np.full((120, 160), np.nan, np.float32)
    _, _, st = fuse_frame(v, depth, colour, INTR, R, t)
    check("a NaN depth is refused the same way a zero is",
          st.no_depth == 1 and st.coloured == 0)

    # DEPTH EDGE: half the patch far, half near.
    depth = np.full((120, 160), 2.0, np.float32)
    depth[:, 80:] = 4.0
    _, _, st = fuse_frame(v, depth, colour, INTR, R, t)
    check("a patch straddling a silhouette is refused (depth_edge)",
          st.depth_edge == 1)

    # And the same voxel one patch-width away from the jump is accepted, so
    # the edge test is not simply rejecting the whole image.
    v2 = np.array([[2.0, 0.30, 0.0]])
    _, _, st2 = fuse_frame(v2, depth, colour, INTR, R, t)
    check("and a voxel clear of the jump colours normally",
          st2.coloured == 1, f"depth_edge={st2.depth_edge}")

    # An exactly-agreeing depth colours. The tolerance is affine in range, so
    # this also pins that a 3 cm disagreement at 2 m is inside it.
    depth = np.full((120, 160), 2.03, np.float32)
    _, _, st = fuse_frame(v, depth, colour, INTR, R, t)
    check("a 3 cm disagreement at 2 m is INSIDE the tolerance and colours",
          st.coloured == 1,
          f"tol at 2 m = {CF.DEPTH_TOL_BASE_M + CF.DEPTH_TOL_FRAC * 2:.3f} m")


# -- 5 -------------------------------------------------------------------

def test_min_max_filter():
    print("\n5. the min/max filter, and the asymmetry that invalid depth needs")
    a = np.full((5, 5), 3.0, np.float32)
    a[2, 2] = 1.0
    lo, hi = min_max_filter(a, 1)
    check("a near spike spreads over the 3x3 minimum, so it occludes its "
          "neighbours too", np.allclose(lo[1:4, 1:4], 1.0) and lo[0, 0] == 3.0)
    check("and the maximum is untouched by it", hi[2, 2] == 3.0)

    b = np.full((5, 5), 3.0, np.float32)
    b[2, 2] = np.inf                      # an invalid pixel
    lo, hi = min_max_filter(b, 1)
    check("an INVALID pixel never wins the minimum, so it cannot make a "
          "neighbour look occluded", np.allclose(lo, 3.0))
    check("and it always wins the maximum, so its neighbourhood reads as a "
          "depth EDGE and is refused", np.isinf(hi[1:4, 1:4]).all())

    # Edges clamp rather than wrap. A wrapped pinhole image would let the left
    # edge of the frame occlude the right, which is cloud_map._min_filter's
    # behaviour and correct THERE because azimuth really is a circle.
    c = np.full((4, 4), 5.0, np.float32)
    c[0, 0] = 1.0
    lo, _ = min_max_filter(c, 1)
    check("both axes CLAMP: a corner spike does not reach the opposite corner",
          lo[3, 3] == 5.0 and lo[0, 1] == 1.0)


# -- 6 -------------------------------------------------------------------

def test_colour_channels():
    print("\n6. BGR in, RGB out - the swap that would look almost right")
    R, t = camera_to_odom((0.0, 0.0, 0.0), FLAT)
    depth = np.full((120, 160), 2.0, np.float32)
    colour = np.zeros((120, 160, 3), np.uint8)
    colour[:] = (10, 20, 200)                       # BGR: a strong RED
    v = np.array([[2.0, 0.0, 0.0]])
    _, rgb, st = fuse_frame(v, depth, colour, INTR, R, t)
    check("a BGR-red frame produces RGB red, not blue",
          st.coloured == 1 and tuple(int(q) for q in rgb[0]) == (200, 20, 10),
          f"got {tuple(int(q) for q in rgb[0])}, want (200, 20, 10)")

    # The two frames must be the same size, and the intrinsics must agree with
    # them. Both are silent disasters otherwise: the depth would be sampled at
    # the wrong pixel for every voxel in the frame.
    check("a depth and colour of different sizes is refused",
          _raises(lambda: fuse_frame(v, depth[:, :80], colour, INTR, R, t),
                  ValueError, "same size"))
    check("a frame that does not match its intrinsics is refused",
          _raises(lambda: fuse_frame(v, depth[:60], colour[:60], INTR, R, t),
                  ValueError, "intrinsics"))


# -- 7 -------------------------------------------------------------------

def test_pose_buffer():
    print("\n7. the pose buffer INTERPOLATES and refuses to extrapolate")
    pb = PoseBuffer(size=8)
    check("an empty buffer answers None rather than a default pose",
          pb.at(0.0) is None)
    for i in range(4):
        pb.push(i * 0.02, i * 0.1, 0.0, 0.0)
    got = pb.at(0.03)
    check("a time between two poses interpolates linearly",
          got is not None and abs(got[0] - 0.15) < 1e-9, f"{got}")
    check("a time BEFORE the first pose is refused, not clamped",
          pb.at(-1.0) is None)
    check("a time AFTER the last pose is refused, not extrapolated",
          pb.at(10.0) is None,
          "CLAUDE.md 20.4: a fit past the end of its own evidence is the "
          "window, not a measurement")

    # The wrap. This is the one that produces a single frame smeared across
    # the whole room and reads as a calibration fault.
    pb2 = PoseBuffer(size=8)
    pb2.push(0.0, 0.0, 0.0, math.pi - 0.05)
    pb2.push(0.02, 0.0, 0.0, -math.pi + 0.05)
    mid = pb2.at(0.01)
    check("yaw interpolates the SHORT way across the pi wrap",
          mid is not None and abs(abs(mid[2]) - math.pi) < 1e-9,
          f"got {mid[2]:+.6f} rad, not the 0.0 an angle-space lerp gives")

    pb3 = PoseBuffer(size=8)
    pb3.push(0.0, 0.0, 0.0, 0.0)
    pb3.push(MAX_POSE_GAP_S + 0.01, 1.0, 0.0, 0.0)
    check(f"two poses more than {MAX_POSE_GAP_S * 1e3:.0f} ms apart do not "
          "bracket anything", pb3.at(0.03) is None)

    # The ring has to keep answering after it wraps, and it has to answer with
    # the NEW poses rather than with stale ones at the same index.
    pb4 = PoseBuffer(size=4)
    for i in range(10):
        pb4.push(i * 0.02, i * 1.0, 0.0, 0.0)
    got = pb4.at(0.17)
    check("the ring still interpolates correctly after wrapping",
          got is not None and abs(got[0] - 8.5) < 1e-9, f"{got}")
    check("and it has forgotten what fell off the back",
          pb4.at(0.02) is None)


# -- 8 -------------------------------------------------------------------

def test_wire():
    print("\n8. the wire: depth LOSSLESS, and a bad frame refused not guessed")
    rng = np.random.default_rng(4)
    h, w = 60, 80
    col = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    dep = (rng.random((h, w)) * 3000 + 300).astype(np.uint16)
    intr = dict(width=w, height=h, fx=40.0, fy=40.0, ppx=39.5, ppy=29.5)
    parts = CL.encode_frame(11, col, dep, intr, detections=[{"cls": 0}],
                            pan_left_deg=5.0, tilt_down_deg=12.0)
    check("a frame is four parts", len(parts) == 4)
    f = CL.decode_frame(parts, t_rx_ns=123)
    check("DEPTH SURVIVES BIT FOR BIT - a lossy depth moves geometry, it does "
          "not blur a picture", np.array_equal(f.depth_z16, dep))
    # The tolerance is float32's, not a round number: `depth_m` is float32 by
    # design (a float64 depth image is 8 MB a frame for no gain), so the
    # product carries a relative error of 2^-24. At the 3.3 m top of this
    # fixture that is 2.0e-7 m, and asserting 1e-9 would fail on an
    # implementation that is exactly right. 13.6b: write the derivation next
    # to the number.
    want = dep.astype(np.float64) * f.depth_scale
    tol = np.spacing(np.float32(want.max())) * 4
    check("the scale rides the header, so metres are recovered without a "
          "second copy of a device property",
          float(np.abs(f.depth_m.astype(np.float64) - want).max()) <= tol,
          f"worst error {float(np.abs(f.depth_m.astype(np.float64) - want).max()):.2e} m "
          f"against a float32 bound of {tol:.2e}")
    check("the gimbal angles and the detections survive",
          f.pan_left_deg == 5.0 and f.tilt_down_deg == 12.0
          and f.detections == [{"cls": 0}])
    check("raw_parts is NOT kept unless asked, so a header-only consumer does "
          "not pin every frame's bytes in memory", f.raw_parts is None)
    check("and it IS kept when asked, byte for byte, which is what the DGX "
          "recording writes",
          CL.decode_frame(parts, keep_raw=True).raw_parts[1] == parts[1])

    check("a truncated frame is refused",
          _raises(lambda: CL.decode_frame(parts[:1]), CL.WireError, "4 parts"))
    check("a frame from an unknown wire version is refused, not read the "
          "wrong way round",
          _raises(lambda: CL.decode_frame([b'{"v":99}'] + parts[1:]),
                  CL.WireError, "version"))
    check("a colour part that is not a JPEG is refused",
          _raises(lambda: CL.decode_frame([parts[0], b"nope", parts[2],
                                           parts[3]]), CL.WireError))
    check("encoding a colour and depth of different sizes is refused AT THE "
          "PRODUCER, where the fix is",
          _raises(lambda: CL.encode_frame(0, col, dep[:, :40], intr),
                  CL.WireError, "align"))
    check("intrinsics that disagree with the frame are refused",
          _raises(lambda: CL.encode_frame(0, col, dep,
                                          dict(intr, width=w + 1)),
                  CL.WireError, "intrinsics"))
    # A malformed detection list must not cost the frame its colour: geometry
    # and colour are the job, boxes are a passenger.
    f2 = CL.decode_frame([parts[0], parts[1], parts[2], b"{not json"])
    check("a malformed detection list does not cost the frame its colour",
          f2.detections == [] and np.array_equal(f2.depth_z16, dep))


# -- 9 -------------------------------------------------------------------

def test_end_to_end():
    print("\n9. end to end: a synthetic room, through the wire, into CloudMap")
    import pi_camera_node as P
    W, H = 320, 240
    src = P.FakeSource(W, H, 30)
    pose = (1.0, 0.5, math.radians(30.0))
    mount = CameraMount()
    R, T = camera_to_odom(pose, mount)
    intr = Intrinsics.from_dict(src.intrinsics)

    colour, depth16, t_ns = src.read()
    parts = CL.encode_frame(0, colour, depth16, src.intrinsics,
                            depth_scale=src.depth_scale)
    f = CL.decode_frame(parts, t_rx_ns=t_ns)
    depth = f.depth_m

    # The LiDAR cloud, built by unprojecting the same surfaces into odom. The
    # real LiDAR sees them from a different height, which is exactly what the
    # occlusion test exists for; here they agree, so this group is about the
    # PLUMBING being right rather than about occlusion, which group 3 owns.
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    good = depth > 0
    z = depth[good]
    x = (u[good] - intr.ppx) / intr.fx * z
    y = (v[good] - intr.ppy) / intr.fy * z
    pts_odom = np.stack([x, y, z], -1) @ R.T + T

    cm = CloudMap(res=0.04, carve=False)
    for _ in range(6):
        cm.add(pts_odom.astype(np.float32))
    check("the cloud has voxels to colour", cm.count > 5000, f"{cm.count}")

    pts = cm.points()
    kept, rgb, st = fuse_frame(pts, depth, f.colour_bgr, intr, R, T,
                               min_range_m=0.1)
    n = cm.colour(kept, rgb)
    check("every fused sample lands on a voxel the map already had",
          n == kept.shape[0] and n > 0, f"{n} of {kept.shape[0]}")

    # The fake room has exactly three surfaces, so a correct fusion produces
    # three clusters and nothing between them. JPEG at q85 is the only spread.
    WANT = {"wall": (130, 140, 150), "floor": (120, 105, 90),
            "box": (90, 200, 70)}                    # RGB
    got, conf = cm.colours()
    seen = conf > 0
    err = [min(float(np.linalg.norm(c.astype(float) - np.array(w)))
               for w in WANT.values()) for c in got[seen]]
    check("every coloured voxel is one of the room's three real colours",
          max(err) < 40.0,
          f"worst distance {max(err):.1f} of 255, over {int(seen.sum())} voxels")

    # And the box's colour is only where the box is.
    def nearest(c):
        return min(WANT, key=lambda k: float(np.linalg.norm(
            c.astype(float) - np.array(WANT[k]))))
    live = cm.points()[seen]
    d_cam = ((live - T[None, :]) @ R)[:, 2]
    is_box = np.array([nearest(c) == "box" for c in got[seen]])
    check("voxels wearing the BOX colour are all at the box's range",
          bool(is_box.any())
          and float(d_cam[is_box].min()) > 1.7
          and float(d_cam[is_box].max()) < 1.9,
          f"{int(is_box.sum())} voxels, "
          f"{float(d_cam[is_box].min()):.2f} to {float(d_cam[is_box].max()):.2f} m, "
          "box at 1.80")

    # The wire is bounded, so a big colour sweep arrives over several frames
    # rather than all at once. That is REISSUE_PER_SCAN doing its job, and it
    # is worth pinning because it looks like a bug from the console.
    from cloud_map import REISSUE_PER_SCAN
    before = int((cm.colours()[1] > 0).sum())
    cm.colour(kept, rgb)
    after = int((cm.colours()[1] > 0).sum())
    check(f"the reissue is bounded at {REISSUE_PER_SCAN} a call, so a whole "
          "room colours over a few frames instead of one huge one",
          0 < after - before <= REISSUE_PER_SCAN,
          f"{before} -> {after} voxels on the wire")


# -- 10 ------------------------------------------------------------------

def test_recorder():
    print("\n10. the DGX recording keeps the INPUTS, not the fused output")
    root = tempfile.mkdtemp(prefix="camsession-")
    try:
        rec = SessionRecorder(os.path.join(root, "s1"), record_hz=0.0,
                              meta={"note": "test"})
        rec.open()
        parts = [b'{"v":1}', b"COLOURBYTES", b"DEPTHBYTES", b"[]"]
        ok = rec.write(parts, {"seq": 0, "pose_xy_yaw": [1.0, 2.0, 0.5]})
        check("a frame is written", ok and rec.frames == 1)
        cp = os.path.join(rec.root, "frames", "000000.jpg")
        dp = os.path.join(rec.root, "frames", "000000.depth.zst")
        check("the colour and depth are stored BYTE FOR BYTE, not re-encoded",
              open(cp, "rb").read() == parts[1]
              and open(dp, "rb").read() == parts[2],
              "re-encoding a JPEG to store it adds a second generation of "
              "loss to the one input the DGX cannot recover")
        import json
        row = json.loads(open(os.path.join(rec.root, "frames.jsonl")).readline())
        check("the row names the pose that was USED and both file names",
              row["pose_xy_yaw"] == [1.0, 2.0, 0.5]
              and row["colour"].endswith("000000.jpg"))
        meta = json.load(open(os.path.join(rec.root, "meta.json")))
        check("meta.json NAMES EVERY CLOCK, because three of them are in play "
              "and two are on different machines",
              set(meta["clocks"]) >= {"t_capture_ns", "t_pi_ns", "t_rx_ns",
                                      "t_node_s"})

        # The size stop. A recorder that fills the disk takes the drive log
        # and the cloud save with it, and those are what explain the drive.
        rec2 = SessionRecorder(os.path.join(root, "s2"), record_hz=0.0,
                               max_bytes=10)
        rec2.open()
        rec2.write(parts, {"seq": 0})
        wrote = rec2.write(parts, {"seq": 1})
        check("it STOPS at the byte budget and says so, rather than filling "
              "the disk quietly",
              wrote is False and rec2.full and rec2.frames == 1)

        # The rate gate is checked before anything is decoded, so a session
        # recorded at 2 Hz costs nothing at 30.
        rec3 = SessionRecorder(os.path.join(root, "s3"), record_hz=1.0)
        rec3.open()
        rec3.write(parts, {"seq": 0})
        check("the record rate is separate from the fuse rate",
              rec3.want() is False)
        rec.close()
        rec2.close()
        rec3.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


# -- 11 ------------------------------------------------------------------

def test_boundary():
    print("\n11. THE BOUNDARY: colour may tint a voxel and may not make one")
    cm = CloudMap(res=0.04, carve=False)
    pts = np.array([[1.0, 0.0, 0.5]] * 8, np.float32)
    for _ in range(6):
        cm.add(pts)
    before = cm.count
    n = cm.colour(np.array([[9.0, 9.0, 9.0]]), np.array([[255, 0, 0]]))
    check("a colour sample landing where there is no voxel is DISCARDED",
          n == 0 and cm.count == before,
          "a camera that is wrong about where it is pointing must produce a "
          "wrongly coloured room, never an invented one")

    # And nothing in this path can reach the policy. The whole camera stack is
    # importable without the sim, and cloud_map's own tests already pin that
    # nothing steers on it; this pins that the fuser has no route in either.
    import colour_fusion as cfmod
    src = open(cfmod.__file__, encoding="utf-8").read()
    for forbidden in ("ray_extractor", "tank_runtime", "world_map",
                      "safety", "control_node"):
        check(f"colour_fusion does not import {forbidden}",
              f"import {forbidden}" not in src
              and f"from {forbidden}" not in src)


# -- 12 ------------------------------------------------------------------

def test_zmq_loopback():
    """A REAL socket, because the codec being right proves nothing about it.

    `zmq.TCP_NODELAY` shipped in both `Publisher` and `Subscriber` and killed
    the first bring-up attempt on the Jetson - `AttributeError: module 'zmq'
    has no attribute 'TCP_NODELAY'`, raised the moment a socket was opened.
    Every check in this file passed, because none of them opened one.
    pi5-jetson-link-plan section 5 names TCP_NODELAY as a tuning step, which
    is right about the goal and wrong about the mechanism: libzmq sets it
    itself on every TCP connection, so there is no option to set.

    SKIPPED where pyzmq is absent rather than failing, because this file has
    to keep running on a machine with no link. That is also exactly how the
    bug survived, so the skip SAYS SO rather than passing quietly.
    """
    print("\n12. a real ZeroMQ round trip, not just the codec")
    try:
        import zmq  # noqa: F401
    except ImportError:
        print("  SKIP  pyzmq is not installed here, so the SOCKETS are "
              "untested.\n        This is the gap that let zmq.TCP_NODELAY "
              "reach hardware.")
        return

    import pi_camera_node as P
    W, H = 64, 48
    src = P.FakeSource(W, H, 30)
    port = 5590
    pub = CL.Publisher(f"tcp://127.0.0.1:{port}")
    sub = CL.Subscriber(f"tcp://127.0.0.1:{port}", keep_raw=True)
    check("a Publisher and a Subscriber open without raising",
          pub is not None and sub is not None,
          "the whole first bring-up attempt died on this line")
    try:
        colour, depth, t_ns = src.read()
        got = None
        # PUB/SUB drops anything sent before the subscriber has connected, so
        # a single send is a coin flip. Retrying is the correct shape for the
        # test AND for any real producer: this is a broadcast, not a queue.
        for _ in range(40):
            pub.send(CL.encode_frame(7, colour, depth, src.intrinsics,
                                     t_capture_ns=t_ns,
                                     depth_scale=src.depth_scale))
            got = sub.recv(timeout_ms=100)
            if got is not None:
                break
        check("a frame published on a real socket is received on one",
              got is not None)
        if got is not None:
            check("and it survives the wire intact: sequence, shape, and "
                  "depth BIT FOR BIT",
                  got.seq == 7 and got.shape == (H, W)
                  and np.array_equal(got.depth_z16, depth))
            check("the receiver stamps its OWN clock on arrival, so the link "
                  "latency is measurable at all",
                  got.t_rx_ns is not None and got.link_latency_s() is not None)
            check("raw_parts survive the socket, which is what the DGX "
                  "recording writes",
                  got.raw_parts is not None and len(got.raw_parts) == 4)
            check("no frame was malformed", sub.malformed == 0,
                  f"received {sub.received}, malformed {sub.malformed}")
    finally:
        pub.close()
        sub.close()



# -- 13 ------------------------------------------------------------------

def test_clock_skew():
    """A negative frame age is a CLOCK OFFSET and it must say so.

    Measured on the first real bring-up, 2026-09-04: the probe reported link
    latencies of -1.2 to -6.6 ms over Wi-Fi. A frame cannot arrive before it
    was taken, so that is the two machines' realtime clocks disagreeing, and
    REALSENSE_PLAN 16.2 puts the budget at about 4 ms.

    Uncorrected it is not a small error, it is TOTAL and SILENT: `t_node`
    lands in the future, no pose can bracket a future time, `at()` returns
    None, and every frame is dropped as `no_pose` while both machines work
    perfectly. This group pins that the worker NAMES it instead.
    """
    print("\n13. a frame that arrives before it was taken names the clock")
    from cloud_map import CloudMap
    from camera_client import CameraColourWorker

    lines = []
    w = CameraColourWorker(CloudMap(res=0.04), PoseBuffer(),
                           clock=lambda: 100.0, log=lines.append)
    # Poses covering "now" on the node clock, so the ONLY thing that can make
    # the lookup fail is the skew. Without that the test would pass for the
    # wrong reason.
    # Poses spanning 99.5 up to EXACTLY the clock reading, which is what the
    # control thread really produces: a pose is never in the future. Both
    # halves of this group depend on that. Too short and the honest frame is
    # refused for want of fixture; too long and the skewed frame is ACCEPTED,
    # because a future pose would bracket a future shutter time. The first two
    # attempts at this fixture made one of those mistakes each.
    for i in range(21):
        w.poses.push(99.5 + i * 0.025, 0.0, 0.0, 0.0)      # 99.5 .. 100.0

    good = CL.Frame(seq=0, t_capture_ns=1_000_000_000, t_pi_ns=1_000_000_000,
                    intrinsics={}, depth_scale=0.001,
                    colour_bgr=np.zeros((2, 2, 3), np.uint8),
                    depth_z16=np.zeros((2, 2), np.uint16),
                    t_rx_ns=1_000_000_000 + 4_000_000)      # +4 ms, honest
    pose, age, t_node = w._pose_for(good)
    check("a frame that took 4 ms to arrive is placed normally",
          pose is not None and abs(age - 0.004) < 1e-9 and w.clock_skew == 0,
          f"age {age * 1e3:+.1f} ms, pose {pose}")

    bad = CL.Frame(seq=1, t_capture_ns=1_000_000_000, t_pi_ns=1_000_000_000,
                   intrinsics={}, depth_scale=0.001,
                   colour_bgr=np.zeros((2, 2, 3), np.uint8),
                   depth_z16=np.zeros((2, 2), np.uint16),
                   t_rx_ns=1_000_000_000 - 3_500_000)       # -3.5 ms, measured
    pose, age, t_node = w._pose_for(bad)
    check("a frame that arrives BEFORE it was taken is counted as clock skew",
          w.clock_skew == 1 and age < 0)
    check("and the lookup fails, which is why it has to be named: the shutter "
          "time lands in the future",
          pose is None and t_node > 100.0,
          f"t_node {t_node:.4f} against a clock reading 100.0")
    joined = " ".join(lines)
    check("the warning names the CAUSE, not the symptom",
          "CLOCK OFFSET" in joined and "chrony" in joined,
          lines[0].strip() if lines else "nothing logged")
    check("and it suggests the flag with a number in it",
          "--clock-offset-ms" in joined and "-3.5" in joined)

    n_lines = len(lines)
    for _ in range(5):
        w._pose_for(bad)
    check("it warns ONCE, not per frame - a warning at 30 Hz is a log nobody "
          "reads", len(lines) == n_lines and w.clock_skew == 6)
    check("but the COUNTER keeps climbing, so the console can still show it",
          w.stats()["clock_skew"] == 6)


# -- 14 ------------------------------------------------------------------

def test_local_camera_path():
    """A directly attached camera records the SAME thing a networked one does.

    The D455 moved off the Pi onto the Jetson on 2026-09-04. That path never
    encodes anything - the frames stay in the process - so `raw_parts` is None
    and the DGX recorder has nothing to write. It encodes on demand instead,
    at the RECORD cadence rather than the frame rate.

    THE THING THAT MUST NOT DRIFT is the recording's schema. An offline pass
    should not have to know which topology took a session, so this pins that a
    frame with no raw parts produces a file byte-identical to one that arrived
    with them.
    """
    print("\n14. a directly attached camera records the same session")
    from camera_client import LOCAL, CameraColourWorker
    import pi_camera_node as P
    import json

    check("the local endpoint is a plain sentinel, not a URL to be parsed",
          LOCAL == "local")

    src = P.FakeSource(64, 48, 30)
    colour, depth, t_ns = src.read()

    # The two frames differ ONLY in whether the bytes came with them.
    #
    # `t_pi_ns` is passed EXPLICITLY, and omitting it is what made the drift
    # check below fail on every machine it was ever run on. `encode_frame`
    # defaults that field to `time_ns()` at encode, so a `net` frame built
    # without it carries the wall clock of its own construction while `loc`
    # carries the capture stamp - measured 18.7 us apart on the Jetson. The
    # check is named "the row schema does not drift" and compares VALUES, so
    # a legitimately different clock reading fails it as though the local
    # recording path were writing a different field set. Pinning both to the
    # same instant leaves TOPOLOGY as the only difference, which is what the
    # check exists to test, and a local frame writing null where the network
    # one writes a number still fails it.
    net = CL.decode_frame(
        CL.encode_frame(3, colour, depth, src.intrinsics, t_capture_ns=t_ns,
                        t_pi_ns=t_ns,
                        depth_scale=src.depth_scale, meta={"source": "d455"}),
        t_rx_ns=t_ns, keep_raw=True)
    loc = CL.Frame(seq=3, t_capture_ns=t_ns, t_pi_ns=t_ns,
                   intrinsics=dict(src.intrinsics),
                   depth_scale=src.depth_scale,
                   colour_bgr=net.colour_bgr,      # post-JPEG, so identical
                   depth_z16=depth, t_rx_ns=t_ns, raw_parts=None,
                   meta={"source": "d455"})
    check("a local frame carries no raw parts, because nothing encoded it",
          loc.raw_parts is None and net.raw_parts is not None)

    root = tempfile.mkdtemp(prefix="camlocal-")
    try:
        rows, files = [], []
        for tag, frame in (("net", net), ("loc", loc)):
            rec = SessionRecorder(os.path.join(root, tag), record_hz=0.0)
            rec.open()
            w = CameraColourWorker(CloudMap(res=0.04), PoseBuffer(),
                                   recorder=rec)
            w._record(frame, (1.0, 2.0, 0.5), 0.004, 100.0)
            rec.close()
            rows.append(json.loads(
                open(os.path.join(rec.root, "frames.jsonl")).readline()))
            files.append(open(os.path.join(rec.root, "frames",
                                           "000000.depth.zst"), "rb").read())
        check("BOTH topologies write a frame, so a local session is not "
              "silently empty",
              all(r.get("colour") for r in rows), f"{rows[0].get('colour')}")
        check("the DEPTH is byte-identical, because zstd is lossless and the "
              "encode is the same call", files[0] == files[1])
        drift = {k for k in set(rows[0]) | set(rows[1])
                 if rows[0].get(k) != rows[1].get(k)}
        check("and the row schema does not drift between them, so an offline "
              "pass never has to know which one took the session",
              not drift, f"fields that differ: {sorted(drift)}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# -- 15 ------------------------------------------------------------------

def test_no_reset_churn():
    """Colouring a SETTLED region must not force the console to redownload.

    Reported 2026-09-04: "the point cloud is going back and forth by filling
    the room and then resetting it". Reproduced and measured on a 114k-voxel
    room coloured at 5 Hz: an epoch bump every 3.8 s, each costing 2.4 s of
    full resend, so the console spent 63% of its life visibly rescanning a
    room that had not changed.

    THE CHAIN, because no single step of it looks wrong on its own:

        the wire has an ADD stream and a DEAD list and NO MODIFY, so a new
        colour on a published voxel travels as retire-then-append
          -> every re-colour adds a dead slot
        `a` was `min(sample_count, 255)`, and the renderer blends by a/255,
        so a voxel needed 255 looks before it showed its true colour
          -> 255 retire-and-appends PER VOXEL
        dead slots reach DEAD_COMPACT_FRAC of the array
          -> compaction, which renumbers slots and BUMPS THE EPOCH
        an epoch bump invalidates every client's cursor
          -> the whole room is resent, and the operator watches it refill

    Two things fixed it and both are needed: `_conf_byte` saturates at
    COLOUR_FULL_N looks so the byte stops changing, and `colour()` only marks
    a slot dirty when the bytes it would send actually differ from the bytes
    already sent.
    """
    print("\n15. a settled room must stop churning the wire")
    from cloud_map import COLOUR_FULL_N, DEAD_COMPACT_FRAC

    rng = np.random.default_rng(0)
    cm = CloudMap(res=0.04, carve=False)
    pts = (rng.random((30000, 3)).astype(np.float32)
           * np.array([4.0, 3.0, 2.0], np.float32))
    for _ in range(6):
        cm.add(pts)
    live = cm.points()
    check("a room to colour", cm.count > 8000, f"{cm.count} voxels")

    # A real frame puts MANY pixels in one 4 cm voxel, which is what lets the
    # confidence byte saturate in a frame or two rather than in 255 of them.
    sel = np.repeat(live[:4000], 12, axis=0)
    col = np.tile(np.array([120, 130, 140], np.uint8), (len(sel), 1))

    epoch0, appended = cm.epoch, []
    for _ in range(60):                       # 12 s at 5 Hz on one view
        before = cm.slots
        cm.colour(sel, col)
        appended.append(cm.slots - before)
    check("colouring the SAME region for 12 s never bumps the epoch, so no "
          "client is ever told to start over",
          cm.epoch == epoch0,
          f"{cm.epoch - epoch0} bumps; each would resend all {cm.count} voxels")

    settled = next((i for i, v in enumerate(appended) if v == 0), None)
    check("and the churn STOPS rather than merely slowing",
          settled is not None and all(v == 0 for v in appended[settled:]),
          f"quiet from frame {settled} onward"
          if settled is not None else "never went quiet")
    check("the region really is fully coloured, so this is not quiet because "
          "nothing was applied",
          int(cm.colours()[1].max()) == 255)

    # BOTH SIDES. A gate that never fires would pass everything above and
    # would also mean a colour CHANGE never reaches the browser - which is
    # the failure this whole path exists to avoid.
    n_before = cm.slots
    cm.colour(sel, np.tile(np.array([250, 10, 10], np.uint8), (len(sel), 1)))
    check("but a voxel that genuinely CHANGES colour is still reissued",
          cm.slots > n_before, f"{cm.slots - n_before} slots appended")
    # It MOVES toward the new colour, it does not jump to it, and that is the
    # running mean behaving exactly as REALSENSE_PLAN 3.2 asks: "one bad
    # glance cannot overwrite a well-seen voxel". This voxel already carries
    # 720 samples, so 12 more of a different colour are weighted 12/732 and
    # shift the published byte by about two. Asserting `> 200` here would have
    # been asserting that the mean does NOT work.
    rgb_now, _ = cm.colours()
    reddest = int(rgb_now[:, 0].max())
    check("and the changed colour reaches the wire - moved toward the new "
          "one, not jumped to it, because the mean protects a well-seen voxel",
          120 < reddest < 200,
          f"reddest published channel {reddest}, from 120 toward 250")

    check(f"COLOUR_FULL_N is a handful of looks, not hundreds "
          f"({COLOUR_FULL_N})", 1 < COLOUR_FULL_N <= 32,
          "255 was the bug; 1 would trust a single glance completely")
    check("and DEAD_COMPACT_FRAC still leaves compaction rare rather than "
          "tidy", DEAD_COMPACT_FRAC >= 0.25)



# --------------------------------------------------------------------------
# 16. the FULL pose, which only the recorder reads
#
# The live colour fusion is happy with (x, y, yaw): on a flat floor the
# discarded z, roll and pitch are sub-voxel against a 4 cm grid. An offline
# photorealistic reconstruction is not - a couple of degrees of unmodelled
# pitch smears surfaces into floaters, and it reads as the technique failing
# rather than as the poses being wrong.
#
# THE PROPERTY THAT MAKES THIS URGENT RATHER THAN NICE: it is not recoverable
# afterwards. A session recorded without roll, pitch and z has lost them for
# good, so this has to be right BEFORE a capture, and there is no drive log
# that can tell you it was wrong.
# --------------------------------------------------------------------------

def test_pose6():
    print("\n16. the full 6 DOF pose, for the offline reconstruction")
    from sensor_geom import matrix_to_quat, quat_to_matrix

    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(2000):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_matrix(*q)
        worst = max(worst, float(np.abs(
            quat_to_matrix(*matrix_to_quat(R)) - R).max()))
    check("matrix_to_quat inverts quat_to_matrix over random rotations",
          worst < 1e-12, f"worst |R - roundtrip(R)| {worst:.2e}")

    # THE BRANCH, and it is the case the tank reaches on every U-turn. The
    # naive form divides by w, which is 0 at 180 degrees; a NaN here would
    # propagate into every recorded frame and be found in a training run.
    bad = []
    for name, q in (("180 about Z, a U-turn", (0, 0, 1, 0)),
                    ("180 about X", (1, 0, 0, 0)),
                    ("180 about Y", (0, 1, 0, 0))):
        R = quat_to_matrix(*q)
        got = matrix_to_quat(R)
        if (not all(np.isfinite(got))
                or np.abs(quat_to_matrix(*got) - R).max() > 1e-12):
            bad.append(name)
    check("and it survives all three 180 degree rotations, where the naive "
          "w-division produces NaN", not bad, f"failed: {bad}")

    # -- the buffer ---------------------------------------------------------
    b = Pose6Buffer(size=8)
    check("an empty buffer brackets nothing rather than guessing",
          b.at(0.5) is None)
    b.push(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    check("and one sample is still not a bracket", b.at(0.0) is None)

    b = Pose6Buffer(size=64)
    for i in range(10):
        t = i * 0.025                       # FAST-LIO's measured 40 Hz
        yaw = i * 0.10
        b.push(t, (i * 0.1, 2.0, 0.35 + 0.01 * i),
               (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)))
    got = b.at(0.0125)                      # exactly between samples 0 and 1
    check("position interpolates linearly, INCLUDING z - the component the "
          "3 DOF path throws away", got is not None
          and abs(got[0] - 0.05) < 1e-9 and abs(got[2] - 0.355) < 1e-9,
          f"z {got[2]:.4f}, want 0.3550")
    yaw_mid = math.atan2(2 * got[6] * got[5], 1 - 2 * got[5] ** 2)
    check("and orientation interpolates to the midpoint rotation",
          abs(yaw_mid - 0.05) < 1e-6, f"{yaw_mid:.6f} rad, want 0.050000")

    check("it refuses to extrapolate past its own evidence, both ends",
          b.at(-0.01) is None and b.at(1.0) is None)

    g = Pose6Buffer(size=8)
    g.push(0.0, (0, 0, 0), (0, 0, 0, 1))
    g.push(MAX_POSE_GAP_S * 3, (1, 0, 0), (0, 0, 0, 1))
    check("and refuses across a gap wider than MAX_POSE_GAP_S rather than "
          "interpolating over a dropout",
          g.at(MAX_POSE_GAP_S * 1.5) is None)

    # -- THE ONE THAT IS NOT A COPY OF PoseBuffer ---------------------------
    #
    # q and -q are the SAME rotation, and FAST-LIO is free to emit either.
    # Lerping across a sign flip without aligning first goes the long way
    # round the sphere: the midpoint of two nearly identical rotations comes
    # out as something ~180 degrees away, which places one frame's colour on
    # the opposite wall. This is PoseBuffer's sin/cos argument one dimension
    # up, and it is the reason this class exists rather than four more arrays.
    a_ang, b_ang = 0.20, 0.30
    qa = np.array([0.0, 0.0, math.sin(a_ang / 2), math.cos(a_ang / 2)])
    qb = np.array([0.0, 0.0, math.sin(b_ang / 2), math.cos(b_ang / 2)])
    f = Pose6Buffer(size=8)
    f.push(0.0, (0, 0, 0), qa)
    f.push(0.02, (0, 0, 0), -qb)            # same rotation, opposite sign
    got = f.at(0.01)
    yaw = math.atan2(2 * got[6] * got[5], 1 - 2 * got[5] ** 2)
    check("a SIGN-FLIPPED neighbour still interpolates the short way - the "
          "bug here puts one frame's colour on the opposite wall",
          abs(abs(yaw) - 0.25) < 1e-6, f"{yaw:+.6f} rad, want +0.250000")

    # -- THE INVARIANT THE _record COMMENT CLAIMS ---------------------------
    #
    # `pose6_levelled` and `pose_xy_yaw` are built from ONE odom sample, so
    # they must agree in the plane exactly rather than approximately. They
    # did not: `_odom` publishes `yaw + yaw_off` (the -5.33 deg LiDAR mount
    # yaw, CLAUDE.md 11.3 defect 4) and the first version of pose6 stored the
    # UNCORRECTED matrix, leaving the two 5.33 deg apart. An offline pass
    # following the comment literally would have built a room rotated 5.33
    # deg from every drive log, which looks like a bad calibration rather
    # than like a bug. This asserts the claim instead of trusting it.
    import control_node_v2 as CN2
    from sensor_geom import quat_to_matrix, yaw_from_matrix

    class _Stub:
        pass

    def _msg(px, py, pz, q):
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

    worst = 0.0
    rng2 = np.random.default_rng(11)
    for yaw_off in (0.0, math.radians(-5.33), math.radians(30.0)):
        st = _Stub()
        # A non-identity level rotation, so the R M R.T composition is
        # actually exercised rather than collapsing to the identity.
        tilt = math.radians(29.7)
        st.R = np.array([[math.cos(tilt), 0.0, math.sin(tilt)],
                         [0.0, 1.0, 0.0],
                         [-math.sin(tilt), 0.0, math.cos(tilt)]])
        st.off = (0.0575, 0.0)
        st.yaw_off = yaw_off
        st.floor = None
        for _ in range(40):
            q = rng2.normal(size=4)
            q /= np.linalg.norm(q)
            CN2.Ros2SourceV2._odom(st, _msg(*rng2.normal(size=3), q))
            got = yaw_from_matrix(quat_to_matrix(*st.pose6[3:]))
            d = abs(math.atan2(math.sin(got - st.pose[2]),
                               math.cos(got - st.pose[2])))
            worst = max(worst, d)
    check("pose6's orientation and pose_xy_yaw's yaw agree EXACTLY, so the "
          "yaw alignment is applied once and only once",
          worst < 1e-12, f"worst disagreement {math.degrees(worst):.2e} deg "
                         f"across 3 yaw offsets x 40 random orientations")

    # -- the recorded row ---------------------------------------------------
    from camera_client import CameraColourWorker
    import pi_camera_node as P
    import json

    src = P.FakeSource(64, 48, 30)
    colour, depth, t_ns = src.read()
    frame = CL.Frame(seq=0, t_capture_ns=t_ns, t_pi_ns=t_ns,
                     intrinsics=dict(src.intrinsics),
                     depth_scale=src.depth_scale, colour_bgr=colour,
                     depth_z16=depth, t_rx_ns=t_ns, raw_parts=None, meta={})
    root = tempfile.mkdtemp(prefix="pose6-")
    try:
        rows = {}
        for tag, p6 in (("with", f), ("without", None)):
            rec = SessionRecorder(os.path.join(root, tag), record_hz=0.0)
            rec.open()
            w = CameraColourWorker(CloudMap(res=0.04), PoseBuffer(), poses6=p6,
                                   recorder=rec)
            w._record(frame, (1.0, 2.0, 0.5), 0.004, 0.01)
            rec.close()
            rows[tag] = json.loads(
                open(os.path.join(rec.root, "frames.jsonl")).readline())

        # A floor plane that IS available must reach the row, and a
        # floor_source that RAISES must cost the frame nothing: a recorder
        # taking the camera thread down over a datum it can do without is a
        # worse failure than the missing datum itself.
        fl = SessionRecorder(os.path.join(root, "floor"), record_hz=0.0)
        fl.open()
        CameraColourWorker(CloudMap(res=0.04), PoseBuffer(), recorder=fl,
                           floor_source=lambda: (0.01, -0.02, -0.2490)
                           )._record(frame, (1.0, 2.0, 0.5), 0.004, 0.01)
        CameraColourWorker(
            CloudMap(res=0.04), PoseBuffer(), recorder=fl,
            floor_source=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )._record(frame, (1.0, 2.0, 0.5), 0.004, 0.01)
        fl.close()
        flrows = [json.loads(x) for x in
                  open(os.path.join(fl.root, "frames.jsonl"))]
        check("a recorded frame carries the full pose when one is available",
              isinstance(rows["with"].get("pose6_levelled"), list)
              and len(rows["with"]["pose6_levelled"]) == 7,
              str(rows["with"].get("pose6_levelled")))
        # NULL, not absent. A missing key and a key absent for a reason read
        # identically to an offline pass, and only one of them is a fault.
        check("and writes it as NULL rather than omitting the key when there "
              "is no 6 DOF estimate, so a session can say which it was",
              "pose6_levelled" in rows["without"]
              and rows["without"]["pose6_levelled"] is None)
        check("the FLOOR PLANE rides every row, which is what makes pose6's z "
              "mean anything at all - it is on FAST-LIO's origin while the "
              "cloud is on a plane refitted every scan",
              "floor_plane" in rows["with"]
              and rows["with"]["floor_plane"] is None)
        check("a fitted plane reaches the row, so z_above_floor = pose6_z - "
              "(a*x + b*y + c) is computable offline",
              flrows[0]["floor_plane"] == [0.01, -0.02, -0.249],
              str(flrows[0]["floor_plane"]))
        check("and a floor_source that RAISES costs the frame nothing: the "
              "row is still written, with a null datum",
              len(flrows) == 2 and flrows[1]["floor_plane"] is None
              and bool(flrows[1]["colour"]))
        check("the two rows differ ONLY in that field, so nothing else on the "
              "recording path depends on having a 6 DOF pose",
              {k for k in set(rows["with"]) | set(rows["without"])
               if rows["with"].get(k) != rows["without"].get(k)}
              == {"pose6_levelled"})
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_pose_gate_split():
    """The COLOUR gate and the RECORD gate, and why they are two numbers.

    HANDOFF_ROOMS.md 2 item 3: `no_pose` discarded 4,196 of 4,687 frames -
    89.5% - because `MAX_POSE_GAP_S` sat ON THE MEDIAN of the real odom
    arrival interval. The fix is a second, wider gate for the recorder, not
    a wider single gate: a wrongly placed COLOUR is permanent because it
    enters a running mean, and a recorded frame is revisable offline against
    the pose track written beside it.
    """
    import json
    from camera_client import (CameraColourWorker, MAX_RECORD_POSE_GAP_S,
                               POSE_LERP_MAX_YAW_RAD,
                               POSE_LERP_SAGITTA_M)
    import pi_camera_node as P

    print("\n16. THE TWO POSE GATES")
    # THE TWO GATES STOPPED DIFFERING BY THRESHOLD ON 2026-09-08. Both time
    # caps are now 0.25 s, because ABSENCE is absence on either path. What
    # separates them is that the COLOUR path additionally bounds the
    # interpolation ERROR - how far the tank turned between the two poses -
    # while the recorder does not, since an offline pass can interpolate
    # properly from the full 6 DOF stream.
    #
    # The old gate was a flat 60 ms, sized as "a little over two poses at
    # 39-41 Hz". Odom actually arrives every 80 ms, so it sat UNDER one pose
    # interval and discarded 91.7% and 88.2% of frames on the two 2026-09-04
    # camera drives. These checks pin the PROPERTY the 60 ms was protecting
    # rather than the number, so the property survives the number moving.
    check("both gates clear the p99 of the MEASURED odom arrival interval, "
          "which the old 60 ms colour gate did not",
          MAX_RECORD_POSE_GAP_S > 0.1856 and MAX_POSE_GAP_S > 0.1856,
          f"colour {MAX_POSE_GAP_S * 1e3:.0f} ms, "
          f"record {MAX_RECORD_POSE_GAP_S * 1e3:.0f} ms, against a measured "
          f"median of 80.1 ms and p99 of 185.6")

    check("and the colour path is still the STRICTER of the two, now on "
          "interpolation error rather than on time",
          POSE_LERP_MAX_YAW_RAD > 0.0
          and POSE_LERP_SAGITTA_M > 0.0
          and math.degrees(POSE_LERP_MAX_YAW_RAD) < 20.0,
          f"{math.degrees(POSE_LERP_MAX_YAW_RAD):.2f} deg of yaw swept, from "
          f"a {POSE_LERP_SAGITTA_M * 1e3:.0f} mm budget at "
          f"{CF.MAX_RANGE_M} m - half a voxel, so a colour cannot land in the "
          f"wrong one on this account")

    # A LONG GAP WHILE TURNING HARD is the case the colour gate exists for.
    # The recorder must still keep that frame, or the split does nothing.
    GAP = 0.200
    pb, p6 = PoseBuffer(), Pose6Buffer()
    for k, t in enumerate((0.0, GAP, 2.0 * GAP)):
        pb.push(t, 0.0, 0.0, 2.0 * t)                 # turning at W_MAX
        p6.push(t, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    t_mid = GAP / 2.0

    check("a frame taken mid-TURN across a long gap is REFUSED by the colour "
          "gate", pb.at(t_mid) is None)
    check("and ACCEPTED by the record gate - the same instant, two answers",
          pb.at(t_mid, MAX_RECORD_POSE_GAP_S,
                max_yaw_rad=float("inf")) is not None)

    # AND THE CASE THAT WAS COSTING 90% OF FRAMES: the same long gap while
    # driving straight is now coloured, where the flat 60 ms refused it.
    _straight = PoseBuffer()
    for t in (0.0, GAP, 2.0 * GAP):
        _straight.push(t, t * 0.3, 0.0, 0.0)
    check("the SAME long gap while driving straight is coloured, which is the "
          "90% of frames the flat gate was throwing away",
          _straight.at(t_mid) is not None
          and _straight.at(t_mid, 0.060) is None)

    src = P.FakeSource(64, 48, 30)
    colour, depth, t_ns = src.read()
    frame = CL.Frame(seq=0, t_capture_ns=t_ns, t_pi_ns=t_ns,
                     intrinsics=dict(src.intrinsics),
                     depth_scale=src.depth_scale, colour_bgr=colour,
                     depth_z16=depth, t_rx_ns=t_ns, raw_parts=None, meta={})
    root = tempfile.mkdtemp(prefix="gates-")
    try:
        rec = SessionRecorder(os.path.join(root, "s"), record_hz=0.0)
        rec.open()
        w = CameraColourWorker(CloudMap(res=0.04), pb, poses6=p6,
                               recorder=rec, clock=lambda: t_mid)
        w._sub = type("S", (), {"recv": staticmethod(
            lambda timeout_ms=0: frame)})()
        w._once()
        rec.close()

        rows = [json.loads(x) for x in
                open(os.path.join(rec.root, "frames.jsonl"))]
        check("so the frame IS recorded rather than dropped, which is the "
              "89.5% back", len(rows) == 1, f"{len(rows)} row(s)")
        check("and it is not counted as `no_pose`, because it was not lost",
              w.no_pose == 0, f"no_pose {w.no_pose}")
        check("it is counted as `wide_gap` instead, so a session can say "
              "which gate it lived on rather than leaving the difference a "
              "silence", w.wide_gap == 1, f"wide_gap {w.wide_gap}")
        check("it was NOT coloured - the permanent claim is still refused",
              w.coloured == 0, f"coloured {w.coloured}")
        check("and it carries a 6 DOF pose, or it would be kept on disk and "
              "be unusable: `pose_frames` refuses a null one",
              rows and isinstance(rows[0].get("pose6_levelled"), list))

        # WITH NOTHING RECORDING the wide gate must not exist at all, or
        # this has quietly loosened the live colour path.
        w2 = CameraColourWorker(CloudMap(res=0.04), pb, poses6=p6,
                                clock=lambda: t_mid)
        w2._sub = type("S", (), {"recv": staticmethod(
            lambda timeout_ms=0: frame)})()
        w2._once()
        check("with NO recorder the frame is dropped exactly as before, so "
              "the live colour path is untouched",
              w2.no_pose == 1 and w2.coloured == 0 and w2.wide_gap == 0,
              f"no_pose {w2.no_pose} coloured {w2.coloured} "
              f"wide_gap {w2.wide_gap}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_pose_track():
    """`poses.jsonl`: the 6 DOF stream at POSE RATE, not one sample a frame.

    The pose belonging to a frame is the one at `shutter + FAST-LIO's lag`,
    and that sample is not the one the live path resolved. Without the
    stream it can only be interpolated across whole frame intervals -
    HANDOFF_ROOMS.md 2 records the +0.69 dB as a LOWER BOUND for exactly
    that reason.
    """
    import json
    from camera_client import CameraColourWorker
    import pi_camera_node as P

    print("\n17. THE POSE TRACK")

    b = Pose6Buffer(size=8)
    for i in range(5):
        b.push(i * 0.025, (float(i), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    cur, rows = b.since(0)
    check("`since` drains every sample written, oldest first",
          len(rows) == 5 and rows[0][0] == 0.0 and rows[-1][1] == 4.0,
          f"{len(rows)} rows")
    check("and a second drain with no new writes returns nothing rather "
          "than repeating them", b.since(cur) == (cur, []))

    for i in range(5, 20):
        b.push(i * 0.025, (float(i), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    cur2, rows2 = b.since(cur)
    lost = (cur2 - cur) - len(rows2)
    check("a cursor from before the ring wrapped returns what SURVIVES and "
          "the shortfall is countable, not silent",
          len(rows2) == 8 and lost == 7, f"returned {len(rows2)}, lost {lost}")
    check("and what it returns is still in time order, so an offline pass "
          "can binary search it",
          all(rows2[i][0] < rows2[i + 1][0] for i in range(len(rows2) - 1)))

    # end to end, through the real worker and the real recorder
    src = P.FakeSource(64, 48, 30)
    colour, depth, t_ns = src.read()
    frame = CL.Frame(seq=0, t_capture_ns=t_ns, t_pi_ns=t_ns,
                     intrinsics=dict(src.intrinsics),
                     depth_scale=src.depth_scale, colour_bgr=colour,
                     depth_z16=depth, t_rx_ns=t_ns, raw_parts=None, meta={})
    pb, p6 = PoseBuffer(), Pose6Buffer()
    for k in range(40):                       # 1 s at 40 Hz
        t = k * 0.025
        pb.push(t, t, 0.0, 0.0)
        p6.push(t, (t, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    root = tempfile.mkdtemp(prefix="track-")
    try:
        rec = SessionRecorder(root, record_hz=0.0)
        rec.open()
        w = CameraColourWorker(CloudMap(res=0.04), pb, poses6=p6,
                               recorder=rec, clock=lambda: 0.5)
        w._sub = type("S", (), {"recv": staticmethod(
            lambda timeout_ms=0: frame)})()
        w._once()
        rec.close()

        path = os.path.join(root, "poses.jsonl")
        check("a recorded session carries `poses.jsonl`", os.path.isfile(path))
        prows = [json.loads(x) for x in open(path)]
        check("holding the WHOLE stream at pose rate, not one sample for the "
              "one frame that was written", len(prows) == 40,
              f"{len(prows)} pose rows for 1 frame")
        check("each row is (t, p, q) with a 3-vector and a 4-quaternion",
              all(len(r["p"]) == 3 and len(r["q"]) == 4 for r in prows))
        check("and the recorder reports what it wrote, so a hole is a number "
              "rather than a surprise offline",
              rec.stats()["pose_rows"] == 40
              and rec.stats()["pose_dropped"] == 0, str(rec.stats()))

        import camera_session as CS
        check("the session version is bumped, so a reader can tell a session "
              "with a track from one without rather than guessing",
              CS.SESSION_VERSION >= 2, f"version {CS.SESSION_VERSION}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    print("=" * 74)
    print("COLOUR POINT CLOUD - frames, occlusion, the wire, the recording")
    print("=" * 74)
    test_frames()
    test_projection()
    test_occlusion()
    test_refusals()
    test_min_max_filter()
    test_colour_channels()
    test_pose_buffer()
    test_wire()
    test_end_to_end()
    test_recorder()
    test_boundary()
    test_zmq_loopback()
    test_clock_skew()
    test_local_camera_path()
    test_no_reset_churn()
    test_pose6()
    test_pose_gate_split()
    test_pose_track()
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed"
          if bad else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
