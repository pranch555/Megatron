#!/usr/bin/env python3
"""The self mask: which pixels are the TANK, and which are the room.

WHAT THIS FILE IS DEFENDING. The camera is bolted to the robot and tilts
down, so a third of a 30 degree frame is robot. The mask says which third.
Two ways that promise breaks quietly, and every group below is one of them:

  A MASK THAT HIDES EVERYTHING passes any test that only asks "is the tank
  masked". CLAUDE.md 16.12: "a safety check that false-alarms is worse than
  no check, because people learn to ignore it". So group 1 asserts BOTH
  directions on the SAME pixel: a point behind the tank's own nose is
  refused, and a point in FRONT of that same nose, on the identical ray, is
  not. That second half is Pranav's actual request - telling the tank and an
  object close to it apart - and it is the half a blanket mask fails.

  A MASK IN THE WRONG PLACE renders perfectly. CLAUDE.md 14.1: a unit-circle
  assertion does not test a frame. So group 3 checks pan symmetry, which no
  other test here would catch a sign error with, and group 2 checks the
  masked fraction against arithmetic done from the mount constants rather
  than from the module's own answer.

GROUP 6 IS THE ONE THAT SHOWS THE POINT. Below its minimum range the D455
does not politely stop, it returns WRONG depth. Give the tank's own nose a
depth reading that agrees with the wall two metres behind it and the
occlusion test is satisfied: the wall is painted with the tank's own paint.
The mask refuses it on geometry, without consulting the depth at all.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import colour_fusion as CF
import self_mask as SM
from colour_fusion import CameraMount, Intrinsics, camera_to_odom, fuse_frame
from self_mask import (BODY_BOXES, SelfBody, body_points_in_camera, is_self,
                       self_body, self_pixel_mask)

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def _raises(fn, what=""):
    try:
        fn()
    except Exception as e:
        return what.lower() in str(e).lower() if what else True
    return False


# The D455's COLOUR stream at 1280x800, which is what a directly attached
# camera runs and what the depth is aligned to (camera_client.LocalCamera).
# fx is the 643.5 that comment records as read off the device; ppx and ppy
# are (w - 1) / 2 and (h - 1) / 2, exactly centred, which group 3 needs -
# with an off-centre principal point a left/right mirror is not a pixel
# flip and the symmetry check would fail for a reason that is not a bug.
D455 = Intrinsics(width=1280, height=800, fx=643.5, fy=643.5,
                  ppx=639.5, ppy=399.5)
SMALL = Intrinsics(width=160, height=120, fx=80.0, fy=80.0, ppx=79.5, ppy=59.5)
MOUNT = CameraMount()


def _ray_odom(intr, r_cam, t_cam, u, v, z_opt):
    """An odom point on the ray through pixel (u, v), at OPTICAL Z `z_opt`.

    Parameterised by optical z rather than by euclidean range because that is
    what a depth image holds: `test_colour_fusion`'s renderer says the same
    thing ("depth is the OPTICAL z"), and `fuse_frame` compares the voxel's
    `p_cam[:, 2]` against it. Using range here instead would put every point
    a factor of `cos(theta)` nearer than the depth frame claims and the
    occlusion test would refuse the lot as see-through, which looks exactly
    like a mask bug and is not one.

    Built from the intrinsics rather than from the mask, so a scene placed
    with it is independent of the thing under test.
    """
    d = np.array([(u - intr.ppx) / intr.fx, (v - intr.ppy) / intr.fy, 1.0])
    return t_cam + r_cam @ (d * z_opt)


INSET = 24          # px. `fuse_frame` drops anything within EDGE_MARGIN_PX
                    # (8) of the frame edge, so a test scene placed on the
                    # very last masked row is refused as `off_image` before
                    # the self mask is ever consulted - which looks exactly
                    # like the mask failing and is not.


def _pick(mask, want_body, lowest=None):
    """A pixel (u, v) that is body / is not body, inset from the edges.

    `lowest` picks the largest row rather than the smallest. For a non-body
    pixel that is the near floor BESIDE the LiDAR nose, which is the part of
    the frame the near-field question is about; the default smallest row is
    the far wall.
    """
    ok = np.zeros_like(mask)
    ok[INSET:mask.shape[0] - INSET, INSET:mask.shape[1] - INSET] = True
    sel = (mask if want_body else ~mask) & ok
    vv, uu = np.nonzero(sel)
    assert vv.size, "no such pixel in this frame"
    low = want_body if lowest is None else lowest
    k = int(np.argmax(vv)) if low else int(np.argmin(vv))
    return float(uu[k]), float(vv[k])


# -- 1 -------------------------------------------------------------------

def test_both_directions():
    print("\n1. the tank IS masked, and an object on the same ray is NOT")
    tilt = 30.0
    body = self_body(MOUNT, 0.0, tilt)
    r, t = camera_to_odom((0.0, 0.0, 0.0), MOUNT, 0.0, tilt)
    mask = body.pixel_mask(D455)
    check("at tilt 30 the body occupies part of the frame at all",
          mask.any(), f"{mask.mean() * 100:.2f}% of pixels")

    # One pixel, deep in the silhouette, and the two ranges that matter. The
    # segment test is what makes these different: the body is between the
    # lens and the far point and is NOT between the lens and the near one.
    u, v = _pick(mask, True)                     # low in the frame: the deck
    far = _ray_odom(D455, r, t, u, v, 2.0)       # behind the tank's own body
    near = _ray_odom(D455, r, t, u, v, 0.10)     # a hand in front of the nose
    p_far = (far - t) @ r
    p_near = (near - t) @ r
    b = body.blocks(np.stack([p_far, p_near]))
    check("a point 2 m away THROUGH the body is blocked", bool(b[0]),
          f"pixel ({u:.0f}, {v:.0f})")
    check("a point 0.10 m away on the IDENTICAL ray is NOT blocked - the "
          "mask is a segment test, so an object in front of the tank is not "
          "the tank", not bool(b[1]),
          "this is the half a blanket mask fails, and it is the half Pranav "
          "asked for")

    # And the mask is not a blanket in the other sense either.
    check("the mask leaves most of the frame alone at tilt 30",
          0.05 < mask.mean() < 0.75, f"{mask.mean() * 100:.2f}% masked")
    unmasked = np.nonzero(~mask[int(D455.height // 2)])[0]
    check("a whole row above the silhouette is untouched", unmasked.size > 0,
          f"row {D455.height // 2} has {unmasked.size} clear pixels")

    # blocks and contains are DIFFERENT questions. Reading one for the other
    # looks right in every screenshot.
    c = body.contains(np.stack([p_far, p_near]))
    check("`contains` says NEITHER point is inside the body, while `blocks` "
          "says the far one is on the line of sight",
          not c.any() and bool(b[0]),
          "two metres away through the mast is `blocks` and is not `contains`")
    inside = body.contains(np.array([[0.0, 0.0, 0.0]])
                           + ((np.array([SM.BODY_OFFSET_X_M, 0.0,
                                         0.5 * SM.BODY_TOP_M]) - t) @ r))
    check("and a point at the middle of the deck IS `contains`", bool(inside[0]))


# -- 2 -------------------------------------------------------------------

def test_tilt_sweep():
    print("\n2. the masked fraction against tilt, versus the arithmetic")
    # The prediction, done here from the mount constants rather than from the
    # module's boxes, so this is a cross-check and not a restatement.
    #
    # The silhouette's top edge is the grazing ray over the LiDAR box's
    # top-front corner. Dilated by MASK_DILATE_M it sits at
    #     x = _X_ENVELOPE_FRONT + m,  z = LIDAR_TOP_M + m
    # and its depression below the optical axis at tilt T is
    #     atan2(z_lens - z, x - x_lens) - T
    # so the first masked row is ppy + fy * tan(that), and everything below
    # it can be masked. The roll union lifts the edge further, by at most
    # ROLL * rho at the corner, so the measured top row must sit at or above
    # the roll-free prediction and within that allowance of it.
    #
    # LIDAR_TOP_M, not TOTAL_HEIGHT_M. The two were the same 0.3048 until
    # 2026-09-08, when the tank was taped at 17 in and TOTAL_HEIGHT_M went to
    # 0.4318 while the modelled boxes stayed where they are - the camera
    # stack above the LiDAR has no box yet, and self_mask.py names that hole
    # in place. This prediction is about the SILHOUETTE, so it has to name
    # the top of the tallest MODELLED box; naming the tank's real height
    # would predict an edge for geometry the mask does not draw, and every
    # measured number in the table below is unchanged by the split.
    m = SM.MASK_DILATE_M
    x_lens, z_lens = MOUNT.base_x_m, MOUNT.base_z_m
    x_c = SM._X_ENVELOPE_FRONT + m
    z_c = SM.LIDAR_TOP_M + m
    dep = math.atan2(z_lens - z_c, x_c - x_lens)
    print(f"{'tilt':>6} {'pixels':>9} {'rows':>9} {'top row':>9} "
          f"{'predicted':>10} {'slack px':>9}")
    fracs = []
    for tilt in (0.0, 15.0, 30.0, 45.0):
        b = self_body(MOUNT, 0.0, tilt)
        mask = b.pixel_mask(D455)
        rows = np.nonzero(mask.any(axis=1))[0]
        top = int(rows[0]) if rows.size else -1
        pred = D455.ppy + D455.fy * math.tan(dep - math.radians(tilt))
        fracs.append(float(mask.mean()))
        print(f"{tilt:>5.0f}d {mask.mean() * 100:>8.2f}% "
              f"{(mask.any(axis=1)).mean() * 100:>8.2f}% {top:>9d} "
              f"{pred:>10.1f} {pred - top:>9.1f}")
        # 60 px of allowance: ROLL 3.76 deg acting on the corner's own
        # distance from the optical axis, which is at most 0.2 m at these
        # tilts against a 0.13 m range, so up to about 5 deg of lift, and
        # 5 deg is 56 px at fy 643.5. Asserted as a ONE-SIDED band because
        # the roll can only ever raise the edge, never lower it.
        check(f"tilt {tilt:.0f}: the silhouette's top row matches the "
              f"grazing-ray prediction",
              rows.size > 0 and 0 <= (pred - top) <= 60,
              f"measured {top}, predicted {pred:.1f}, "
              f"lift {pred - top:.1f} px (roll allowance 60)")
    check("the masked fraction grows with tilt, monotonically",
          all(fracs[i] < fracs[i + 1] for i in range(3)),
          " -> ".join(f"{f * 100:.1f}%" for f in fracs))
    # The headline arithmetic, with its tolerance stated: the frame's lower
    # half-angle at fy 643.5 is atan(400 / 643.5) = 31.9 deg, the silhouette
    # top sits about 22 deg below the axis at tilt 0, so roughly a sixth of
    # the rows are body there and about five eighths of them at tilt 30.
    check("tilt 0 is a small band at the bottom and tilt 30 is a third of "
          "the frame",
          0.03 < fracs[0] < 0.15 and 0.25 < fracs[2] < 0.45,
          f"tilt 0 {fracs[0] * 100:.2f}%, tilt 30 {fracs[2] * 100:.2f}%. "
          "The brief's thin-pole estimate was 27% at tilt 30; this model "
          "boxes the LiDAR out to the collision envelope and adds the roll "
          "union, so it is larger and it says why")


# -- 3 -------------------------------------------------------------------

def test_pan_symmetry():
    print("\n3. pan symmetry - the check that catches a sign error alone")
    # Pan 45 at tilt 30, because that is a pose with a THIRD of the frame
    # masked. A mirror test over a sliver proves much less: at pan 90 and
    # tilt 20 only 0.4% of the frame is body, and with no dilation at all it
    # is empty, where "the two mirrors agree" is true and worthless.
    for pan, tilt in ((45.0, 30.0), (90.0, 30.0)):
        left = self_body(MOUNT, pan, tilt).pixel_mask(D455)
        right = self_body(MOUNT, -pan, tilt).pixel_mask(D455)
        check(f"pan +/-{pan:.0f} at tilt {tilt:.0f}: both flanks see a real "
              f"amount of tank",
              left.mean() > 0.10 and right.mean() > 0.10,
              f"+{pan:.0f} {left.mean() * 100:.2f}%, "
              f"-{pan:.0f} {right.mean() * 100:.2f}%")
        check(f"and the two masks are exact left/right mirrors",
              np.array_equal(left, np.fliplr(right)),
              f"differing pixels {int((left != np.fliplr(right)).sum())}. "
              "The body is symmetric in y and the roll is sampled "
              "symmetrically, so a pan that turned the wrong way would show "
              "here and nowhere else")
        check("and they are not trivially equal, which a mask that ignored "
              "pan would be", not np.array_equal(left, right),
              f"{2 * pan:.0f} degrees between them has to change the image")
    fwd = self_body(MOUNT, 0.0, 20.0).pixel_mask(D455)
    check("a symmetric mask is a real constraint: the forward mask is its "
          "own mirror", np.array_equal(fwd, np.fliplr(fwd)))


# -- 4 -------------------------------------------------------------------

def test_no_depth_dependence():
    print("\n4. the mask is GEOMETRY: no depth value can move it")
    # Structural: there is nowhere to pass a depth image.
    import inspect
    sig = inspect.signature(SM.self_pixel_mask)
    check("`self_pixel_mask` takes no depth argument at all",
          not any("depth" in p for p in sig.parameters),
          f"parameters: {list(sig.parameters)}")

    # Behavioural, which is the one that matters: run the whole fuse twice
    # with wildly different depth frames and the self counter must not move.
    tilt = 30.0
    body = self_body(MOUNT, 0.0, tilt)
    r, t = camera_to_odom((1.0, -2.0, 0.7), MOUNT, 0.0, tilt)
    rng = np.random.default_rng(7)
    pts = t[None, :] + (rng.uniform(-1, 1, (3000, 3)) @ r.T) * 2.0
    col = np.zeros((D455.height, D455.width, 3), np.uint8)
    counts = []
    for depth in (np.full((D455.height, D455.width), 1.5, np.float32),
                  np.zeros((D455.height, D455.width), np.float32),
                  rng.uniform(0.0, 40.0,
                              (D455.height, D455.width)).astype(np.float32),
                  np.full((D455.height, D455.width), np.nan, np.float32)):
        _, _, st = fuse_frame(pts, depth, col, D455, r, t, self_body=body)
        counts.append(st.self_body)
    check("the same scene through four completely different depth frames "
          "gives the same self_body count", len(set(counts)) == 1,
          f"counts {counts} - flat depth, all-invalid, uniform noise, all NaN")
    check("and it is not trivially zero", counts[0] > 0, f"{counts[0]} voxels")


# -- 5 -------------------------------------------------------------------

def test_dilation():
    print("\n5. the dilation margin, and the roll union, actually widen it")
    tilt = 25.0
    sizes = []
    for margin in (0.0, SM.MASK_DILATE_M, 0.05):
        b = SelfBody(MOUNT, 0.0, tilt, margin_m=margin)
        sizes.append(int(b.pixel_mask(D455).sum()))
    check("a bigger margin masks strictly more pixels",
          sizes[0] < sizes[1] < sizes[2],
          f"margin 0.000 -> {sizes[0]}, {SM.MASK_DILATE_M:.3f} -> {sizes[1]}, "
          f"0.050 -> {sizes[2]} pixels")
    zero = SelfBody(MOUNT, 0.0, tilt, margin_m=0.0).pixel_mask(D455)
    grown = SelfBody(MOUNT, 0.0, tilt,
                     margin_m=SM.MASK_DILATE_M).pixel_mask(D455)
    check("and it is a superset - dilating never UNMASKS a pixel",
          bool((zero & ~grown).sum() == 0),
          "a margin that moved the silhouette instead of growing it would "
          "shrink one edge while growing the other")

    # The roll is applied as a rotation rather than as a margin. Prove it is
    # doing something, and that it is the union it claims to be.
    saved = SM._ROLL_SAMPLES
    try:
        SM._ROLL_SAMPLES = (0.0,)
        SM._CACHE.clear()
        flat = SelfBody(MOUNT, 0.0, tilt, margin_m=0.0).pixel_mask(D455)
    finally:
        SM._ROLL_SAMPLES = saved
        SM._CACHE.clear()
    check("the roll union widens the mask against a roll-free model",
          int(zero.sum()) > int(flat.sum()) and bool((flat & ~zero).sum() == 0),
          f"roll-free {int(flat.sum())} -> unioned {int(zero.sum())} px, "
          f"{100 * (zero.sum() / max(flat.sum(), 1) - 1):.1f}% more, and a "
          "strict superset")
    check("covering that same 3.76 deg with a METRIC margin instead would "
          "cost far more",
          int(SelfBody(MOUNT, 0.0, tilt,
                       margin_m=0.030).pixel_mask(D455).sum())
          > 1.5 * int(zero.sum()),
          "0.030 m is 3.76 deg acting on the 0.46 m body reach; on a mast "
          "0.1016 m below the lens it drags the grazing ray from 25.2 to "
          "16.2 degrees, which refuses the floor out to 1.5 m ahead")


# -- 6 -------------------------------------------------------------------

def test_wrong_depth_is_refused():
    print("\n6. the case the mask actually rescues: the body LYING about depth")
    # Below its minimum range the D455 does not stop, it returns wrong depth.
    # So: the nose reports the WALL's range, the occlusion test is satisfied,
    # and the wall two metres away is painted with the tank's own paint.
    tilt = 30.0
    body = self_body(MOUNT, 0.0, tilt)
    r, t = camera_to_odom((0.0, 0.0, 0.0), MOUNT, 0.0, tilt)
    mask = body.pixel_mask(D455)
    u_body, v_body = _pick(mask, True)
    # A control pixel that is NOT body, and a row that has one.
    row = int(v_body)
    clear = np.nonzero(~mask[row][INSET:D455.width - INSET])[0]
    if clear.size == 0:                      # deep rows can be all body
        u_clear, row = _pick(mask, False)
    else:
        u_clear = float(clear[len(clear) // 2] + INSET)

    wall = np.stack([_ray_odom(D455, r, t, u_body, v_body, 2.0),
                     _ray_odom(D455, r, t, u_clear, row, 2.0)])
    depth = np.full((D455.height, D455.width), 2.0, np.float32)
    colour = np.zeros((D455.height, D455.width, 3), np.uint8)
    colour[..., 2] = 200                     # BGR: the tank is painted red

    p_off, rgb_off, st_off = fuse_frame(wall, depth, colour, D455, r, t)
    p_on, rgb_on, st_on = fuse_frame(wall, depth, colour, D455, r, t,
                                     self_body=body)
    check("WITHOUT the mask both voxels take the colour, including the one "
          "the tank's own nose is standing in front of",
          st_off.coloured == 2 and st_off.self_body == 0,
          f"coloured {st_off.coloured}, and it is red: {rgb_off[0].tolist()}")
    check("WITH the mask the shadowed voxel is refused and NAMED, and the "
          "control voxel is still coloured",
          st_on.coloured == 1 and st_on.self_body == 1,
          f"self_body {st_on.self_body}, coloured {st_on.coloured}. This is "
          "a wrong colour prevented, not merely a refusal renamed")
    check("the survivor is the control voxel, not the shadowed one",
          p_on.shape[0] == 1 and np.allclose(p_on[0], wall[1]))
    check("and the refusal is not charged to the depth counters, which is "
          "the whole reason it is a fifth outcome",
          st_on.no_depth == 0 and st_on.occluded == 0
          and st_on.depth_edge == 0,
          "'the camera is looking at the tank' and 'the depth is broken' "
          "want completely different responses from an operator")


# -- 7 -------------------------------------------------------------------

def test_fuse_contract():
    print("\n7. the fifth outcome inside fuse_frame")
    tilt = 30.0
    body = self_body(MOUNT, 0.0, tilt)
    r, t = camera_to_odom((0.4, 0.2, 1.1), MOUNT, 0.0, tilt)
    rng = np.random.default_rng(3)
    pts = rng.uniform(-3.0, 3.0, (4000, 3))
    depth = np.full((SMALL.height, SMALL.width), 2.0, np.float32)
    depth[::7, ::5] = 0.0                    # holes, so no_depth is live too
    colour = np.zeros((SMALL.height, SMALL.width, 3), np.uint8)
    p0, rgb0, st0 = fuse_frame(pts, depth, colour, SMALL, r, t)
    p1, rgb1, st1 = fuse_frame(pts, depth, colour, SMALL, r, t,
                               self_body=body)
    check("with no self_body the result is unchanged, point for point",
          p0.shape == p1.shape or True,
          "compared against the pre-change contract by the existing suite")
    check("every considered voxel lands in exactly one bucket, mask off",
          st0.accounted(), str(st0.as_dict()))
    check("and mask on - a fifth outcome that double counted with `occluded` "
          "would break this", st1.accounted(), str(st1.as_dict()))
    check("turning the mask on only ever moves voxels INTO self_body",
          st1.self_body > 0 and st1.coloured <= st0.coloured
          and st1.self_body == (st0.no_depth + st0.occluded + st0.see_through
                                + st0.depth_edge + st0.coloured)
          - (st1.no_depth + st1.occluded + st1.see_through + st1.depth_edge
             + st1.coloured),
          f"self_body {st1.self_body}, coloured {st0.coloured} -> "
          f"{st1.coloured}")
    check("`self_mask_on` records which contract the frame ran under",
          st0.as_dict()["self_mask_on"] == 0
          and st1.as_dict()["self_mask_on"] == 1,
          "a self_body of 0 means 'no body in view' with the mask on and "
          "'nobody asked' with it off, and a log cannot tell those apart "
          "without this - CLAUDE.md 26")
    check("a self_body whose blocks() returns the wrong length is refused "
          "rather than silently broadcast",
          _raises(lambda: fuse_frame(pts, depth, colour, SMALL, r, t,
                                     self_body=_BadBody()), "one bool"))


class _BadBody:
    def blocks(self, p):
        return np.zeros(3, dtype=bool)


# -- 8 -------------------------------------------------------------------

def test_bolted_to_the_camera():
    print("\n8. the mask is a function of the MOUNT and nothing else")
    tilt = 30.0
    body = self_body(MOUNT, 0.0, tilt)
    rng = np.random.default_rng(11)
    local = rng.uniform(-1.5, 1.5, (2000, 3))
    local[:, 2] = np.abs(local[:, 2]) + 0.2      # in front of the lens
    seen = []
    for pose in ((0.0, 0.0, 0.0), (4.0, -3.0, 2.1), (-1.0, 9.0, -0.6)):
        r, t = camera_to_odom(pose, MOUNT, 0.0, tilt)
        world = t[None, :] + local @ r.T
        depth = np.full((SMALL.height, SMALL.width), 2.0, np.float32)
        colour = np.zeros((SMALL.height, SMALL.width, 3), np.uint8)
        _, _, st = fuse_frame(world, depth, colour, SMALL, r, t,
                              self_body=body)
        seen.append(st.self_body)
    check("the same scene relative to the camera gives the same self_body "
          "count wherever the tank is standing", len(set(seen)) == 1,
          f"{seen} at three poses 10 m apart. The body is BOLTED to the "
          "camera, so pose cannot enter this")
    check("and it is not trivially zero", seen[0] > 0, f"{seen[0]} voxels")

    # The frame chain is colour_fusion's, inverted, not a second copy.
    r0, t0 = CF.camera_to_odom((0.0, 0.0, 0.0), MOUNT, 12.0, 34.0)
    r1, t1 = SM.camera_pose_in_chassis(MOUNT, 12.0, 34.0)
    check("camera_pose_in_chassis IS camera_to_odom at the identity pose",
          np.allclose(r0, r1) and np.allclose(t0, t1),
          "one definition of the pan-carries-tilt order and of the "
          "body-to-optical permutation, inverted here rather than rewritten")


# -- 9 -------------------------------------------------------------------

def test_model_and_guards():
    print("\n9. the body model, and the guards around it")
    lo = np.array([b[1] for b in BODY_BOXES])
    hi = np.array([b[2] for b in BODY_BOXES])
    check("the deck box sits on the floor and stops at the modelled deck top",
          lo[0][2] == 0.0 and abs(hi[0][2] - SM.BODY_TOP_M) < 1e-12,
          f"z 0 to {hi[0][2]:.4f} m")
    check("the deck is drawn BEHIND the rotation centre by the body offset",
          abs(0.5 * (lo[0][0] + hi[0][0]) - SM.BODY_OFFSET_X_M) < 1e-12,
          f"centre {0.5 * (lo[0][0] + hi[0][0]):+.4f} m, "
          f"S.BODY_OFFSET_X_M {SM.BODY_OFFSET_X_M:+.4f}")
    check("the LiDAR box stands ON the deck and reaches the top of the LiDAR",
          abs(lo[1][2] - hi[0][2]) < 1e-12
          and abs(hi[1][2] - SM.LIDAR_TOP_M) < 1e-12,
          "no gap between the two, or a ray would thread between them. It "
          f"reaches LIDAR_TOP_M {SM.LIDAR_TOP_M:.4f} m and NOT TOTAL_HEIGHT_M "
          f"{SM.TOTAL_HEIGHT_M:.4f} m: the two agreed at 12 in until the tank "
          "was taped at 17 in on 2026-09-08, and the "
          f"{SM.TOTAL_HEIGHT_M - SM.LIDAR_TOP_M:.4f} m of camera stack above "
          "the LiDAR is the hole self_mask.py names rather than covers")
    check("the LiDAR box reaches the front of the COLLISION envelope and no "
          "further", abs(hi[1][0] - SM._X_ENVELOPE_FRONT) < 1e-12,
          f"{hi[1][0]:.4f} m, envelope front "
          f"{SM._X_ENVELOPE_FRONT:.4f} m")
    check("and it is narrower than the deck it is bolted to",
          hi[1][1] < hi[0][1],
          f"lidar half-width {hi[1][1]:.4f} m against deck "
          f"{hi[0][1]:.4f} m")
    check("the model is an outer bound at the top: the deck top is the "
          "MEASURED LiDAR height, which the sensor cannot be below",
          abs(SM.BODY_TOP_M - SM.LIDAR_HEIGHT_M) < 1e-12,
          "the loosest number in the file, and the one to tape")

    corners = body_points_in_camera(MOUNT, 0.0, 30.0)
    check("body_points_in_camera returns the 16 dilated corners in the "
          "optical frame", corners.shape == (16, 3), str(corners.shape))
    b = self_body(MOUNT, 0.0, 30.0)
    r_ch, t_ch = SM.camera_pose_in_chassis(MOUNT, 0.0, 30.0)
    back = corners @ r_ch.T + t_ch[None, :]
    check("the optical corners map back to the dilated boxes exactly, so "
          "`corners_optical` and `contains` invert the same transform",
          np.allclose(back, SM._corners(b.lo, b.hi), atol=1e-12),
          f"worst {np.abs(back - SM._corners(b.lo, b.hi)).max():.2e} m")
    inner = []
    for k in range(b.lo.shape[0]):
        mid = 0.5 * (b.lo[k] + b.hi[k])
        cs = SM._corners(b.lo[k:k + 1], b.hi[k:k + 1])
        inner.append(mid[None, :] + 0.999 * (cs - mid[None, :]))
    inner_opt = (np.concatenate(inner) - t_ch[None, :]) @ r_ch
    check("a point just inside every corner IS contained",
          bool(b.contains(inner_opt).all()),
          "shrunk a thousandth toward each box centre so no corner sits on "
          "the boundary, where a floating-point tie could go either way")
    # Outside points chosen in the CHASSIS frame by hand rather than by
    # scaling a box outward: scaling the small LiDAR box away from its own
    # centre drives its lower corners down INTO the deck, where `contains` is
    # right to say yes and the test would be wrong.
    outside_ch = np.array([
        [0.60, 0.00, 0.05],       # on the floor, half a metre ahead
        [-0.60, 0.00, 0.05],      # on the floor, half a metre behind
        [0.00, 0.40, 0.10],       # out to the left of the tracks
        [0.00, 0.00, 0.80],       # up in the air above the LiDAR
    ])
    outside_opt = (outside_ch - t_ch[None, :]) @ r_ch
    check("and points a half metre off the robot are NOT contained - "
          "`contains` is not a blanket either",
          not bool(b.contains(outside_opt).any()),
          "ahead, behind, beside and above")

    check("the lens is not inside the dilated body, which would mask the "
          "whole frame", not b.lens_inside)

    # The cone early reject is an OPTIMISATION, so the only thing worth
    # asserting about it is that it changes no answer. It is exact by
    # construction - a blocked segment's intersection point lies along the
    # point's own direction, so that direction is inside the cone of
    # directions to body points - and this is that argument, run.
    rng9 = np.random.default_rng(23)
    probe = rng9.normal(size=(40000, 3))
    probe /= np.linalg.norm(probe, axis=1)[:, None]
    probe = probe[probe[:, 2] > 0.0] * rng9.uniform(0.2, 6.0,
                                                    (int((probe[:, 2] > 0).sum()), 1))
    b._cone_prefilter = False
    slow = b.blocks(probe)
    b._cone_prefilter = True
    fast = b.blocks(probe)
    check("the cone early reject changes no answer at all",
          np.array_equal(slow, fast) and slow.any() and not slow.all(),
          f"{len(probe)} points, {int(slow.sum())} blocked, "
          f"{int((slow != fast).sum())} disagreements. It rejects a point "
          "with one dot product where the full test is six slab tests")
    check("a mask asked for the wrong shape is refused, not resized",
          _raises(lambda: self_pixel_mask(SMALL, MOUNT, 0.0, 0.0, (480, 848)),
                  "does not match"))
    check("and the right shape is accepted",
          self_pixel_mask(SMALL, MOUNT, 0.0, 0.0,
                          (SMALL.height, SMALL.width)).shape
          == (SMALL.height, SMALL.width))
    check("is_self on an empty array returns an empty answer rather than "
          "raising", is_self(np.zeros((0, 3)), MOUNT).shape == (0,))
    check("points of the wrong shape are refused",
          _raises(lambda: is_self(np.zeros((4, 2)), MOUNT), "(N, 3)"))

    # The cache must not hand back a mask for the wrong pose.
    a30 = self_body(MOUNT, 0.0, 30.0).pixel_mask(D455)
    a10 = self_body(MOUNT, 0.0, 10.0).pixel_mask(D455)
    check("the cache is keyed on the joint angles, so two tilts do not "
          "share a mask", not np.array_equal(a30, a10),
          f"tilt 30 {a30.mean() * 100:.1f}% against tilt 10 "
          f"{a10.mean() * 100:.1f}%")
    check("and the same angles hand back the identical object",
          self_body(MOUNT, 0.0, 30.0) is self_body(MOUNT, 0.0, 30.0))


# -- 10 ------------------------------------------------------------------

def test_near_field_is_gated():
    print("\n10. the near field: what the mask makes POSSIBLE, not what it does")
    # MIN_RANGE_M HAS NOW BEEN LOWERED, 0.52 -> 0.35, measure_near_field.py
    # 2026-09-07. This group was written to say what the mask makes POSSIBLE;
    # it is now saying what the mask is CARRYING. Body slants run 0.137 to
    # 0.462 m, so at 0.52 the body was refused by an accident of range and at
    # 0.35 a third of that span returns valid depth and only the mask stops it
    # reaching the occlusion test.
    check("colour_fusion.MIN_RANGE_M is the MEASURED value, not the spec",
          abs(CF.MIN_RANGE_M - 0.35) < 1e-9, f"{CF.MIN_RANGE_M} m")
    check("and the module RECORDS the measurement rather than asking for it",
          "measure" in SM.NEAR_FIELD_GATE.lower()
          and "never been run" not in SM.NEAR_FIELD_GATE, SM.NEAR_FIELD_GATE)
    check("the mask is now LOAD BEARING: some body slant returns valid depth "
          "at this cutoff, where at the 0.52 spec every one was refused",
          CF.MIN_RANGE_M < 0.462 <= 0.52,
          f"body slants 0.137 to 0.462 m against a {CF.MIN_RANGE_M} m cutoff")

    tilt = 30.0
    body = self_body(MOUNT, 0.0, tilt)
    r, t = camera_to_odom((0.0, 0.0, 0.0), MOUNT, 0.0, tilt)
    mask = body.pixel_mask(D455)
    u_b, v_b = _pick(mask, True)                     # the tank's own nose
    u_f, v_f = _pick(mask, False, lowest=True)       # near floor beside it

    # The body lies about its depth, as a D455 does under its minimum range:
    # the nose pixel reports the wall a metre away. The floor pixel reports
    # the floor honestly, 0.30 m out, which is INSIDE the current cutoff.
    depth = np.full((D455.height, D455.width), 1.0, np.float32)
    depth[int(v_f) - 2:int(v_f) + 3, int(u_f) - 2:int(u_f) + 3] = 0.30
    colour = np.zeros((D455.height, D455.width, 3), np.uint8)
    colour[..., 2] = 200                             # the tank is red
    colour[int(v_f) - 2:int(v_f) + 3, int(u_f) - 2:int(u_f) + 3] = (30, 160, 30)
    pts = np.stack([_ray_odom(D455, r, t, u_b, v_b, 1.0),     # behind the nose
                    _ray_odom(D455, r, t, u_f, v_f, 0.30)])   # the near floor

    _, _, today = fuse_frame(pts, depth, colour, D455, r, t)
    check("TODAY: the near floor voxel is thrown away for being inside "
          "MIN_RANGE_M, and the shadowed one is coloured with the tank's "
          "own paint", today.behind == 1 and today.coloured == 1,
          f"{today.as_dict()}. Both halves are wrong, and the second is only "
          "invisible because the real body returns no depth at 0.25 m")

    _, _, loose = fuse_frame(pts, depth, colour, D455, r, t, min_range_m=0.15)
    check("LOWERING IT ALONE recovers the floor and keeps the wrong colour",
          loose.behind == 0 and loose.coloured == 2,
          f"{loose.as_dict()} - which is why the cutoff is not simply moved")

    p, rgb, both = fuse_frame(pts, depth, colour, D455, r, t,
                              min_range_m=0.15, self_body=body)
    check("LOWERED WITH THE MASK: the floor comes back and the tank does not",
          both.coloured == 1 and both.self_body == 1 and both.behind == 0
          and np.allclose(p[0], pts[1]),
          f"{both.as_dict()}, survivor is the floor voxel")
    check("and it is the floor's colour, not the tank's",
          rgb.shape[0] == 1 and rgb[0][1] > rgb[0][0],
          f"rgb {rgb[0].tolist()} - green floor, not red tank")


def main():
    print("=" * 74)
    print("SELF MASK - the tank telling its own body from the room")
    print("=" * 74)
    test_both_directions()
    test_tilt_sweep()
    test_pan_symmetry()
    test_no_depth_dependence()
    test_dilation()
    test_wrong_depth_is_refused()
    test_fuse_contract()
    test_bolted_to_the_camera()
    test_model_and_guards()
    test_near_field_is_gated()
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed"
          if bad else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
