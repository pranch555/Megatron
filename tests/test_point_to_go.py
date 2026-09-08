"""tests/test_point_to_go.py - a pointed ray becomes a place, or a REFUSAL.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_point_to_go.py

Eight groups. Group 3 is the one that matters and group 5 is the one to read.

GROUP 3 IS THE KNOWN ANSWER. A synthetic person is placed in odom with a
straight arm aimed at a floor point whose coordinates the test chose. The
three joints are projected into an 848x480 image through
`colour_fusion.camera_to_odom` inverted, a depth image is painted with their
true ranges, and `point_goal` must recover the floor point it was aimed at.
Nothing about the answer is asserted from the inside: the scene is built
forward and read back through the real module.

GROUP 5 PRINTS THE ERROR BUDGET, and that table is what decides whether this
feature is usable at all. Elevation error dominates azimuth everywhere, by
2.3x at 2 m growing to 6.8x at 8 m, and the derived usable range is short
because of it.

Every refusal is asserted BY NAME, and each in both directions per
CLAUDE.md 16.12: the honest case must pass as well as the dishonest one
failing. A ray into a wall, a ray outside the geofence, a ray with no map to
check against, a bent arm, a ray that rises, a joint with no depth, a joint
whose patch caught the wall behind it, and a ray that lands too far away all
have their own name and their own check.

NOTHING HERE HAS TOUCHED HARDWARE. There is no camera, no pose model and no
person; the skeleton builder is shared with `tests/test_gesture_vocab.py` so
the two suites cannot drift apart about what a pose is.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import box_goal as BG                                       # noqa: E402
import colour_fusion as CF                                  # noqa: E402
import gesture_detector as GD                               # noqa: E402
import gesture_vocab as GV                                  # noqa: E402
import point_to_go as PG                                    # noqa: E402
from tank_api import Geofence                               # noqa: E402
from world_map import WorldMap                              # noqa: E402

FAILED: list = []


def check(name, cond, detail=""):
    if cond:
        print(f"    ok   {name}")
    else:
        print(f"    FAIL {name}   {detail}")
        FAILED.append(name)


def near(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------------
# the scene
# --------------------------------------------------------------------------

W, H = 848, 480
FX = GV.nominal_fx(W)
INTR = CF.Intrinsics(width=W, height=H, fx=FX, fy=FX,
                     ppx=(W - 1) / 2.0, ppy=(H - 1) / 2.0)
MOUNT = CF.CameraMount()
TANK = (0.0, 0.0, 0.0)                 # at the origin, facing +X
PAN_DEG, TILT_DEG = 0.0, 0.0

#: Where the hand is and where it points. Chosen, then recovered.
HAND = np.array([2.50, 0.00, 1.15])
TARGET = np.array([3.50, 0.70])         # on the floor, z = 0


def to_optical(p_odom, pose=TANK, pan=PAN_DEG, tilt=TILT_DEG, mount=MOUNT):
    R, t = CF.camera_to_odom(pose, mount, pan, tilt)
    return R.T @ (np.asarray(p_odom, dtype=np.float64) - t)


def to_pixel(p_odom, **kw):
    """(u, v, z_optical) of an odom point. The forward half of the scene."""
    pc = to_optical(p_odom, **kw)
    u, v = INTR.project(pc.reshape(1, 3))
    return float(u[0]), float(v[0]), float(pc[2])


def arm_points(hand=HAND, target=TARGET, arm_m=PG.ARM_LENGTH_M, bend_deg=0.0):
    """(shoulder, elbow, wrist) in odom for an arm aimed at `target`.

    `bend_deg` bends the arm IN THE VERTICAL PLANE containing the ray, by
    moving the elbow off the shoulder-to-wrist line. At 0 the three points
    are colinear, which is what a straight arm is.
    """
    d = np.array([target[0] - hand[0], target[1] - hand[1],
                  PG.FLOOR_Z_M - hand[2]], dtype=np.float64)
    d = d / float(np.linalg.norm(d))
    shoulder = np.asarray(hand, dtype=np.float64) - d * arm_m
    mid = 0.5 * (shoulder + np.asarray(hand, dtype=np.float64))
    if abs(bend_deg) < 1e-12:
        return shoulder, mid, np.asarray(hand, dtype=np.float64)
    # A perpendicular in the vertical plane of the ray.
    up = np.array([0.0, 0.0, 1.0])
    perp = up - d * float(np.dot(up, d))
    perp = perp / float(np.linalg.norm(perp))
    L = 0.5 * arm_m
    off = L / math.tan(math.radians(180.0 - bend_deg) / 2.0)
    return shoulder, mid + perp * off, np.asarray(hand, dtype=np.float64)


def paint(depth, u, v, z, r=3):
    """Write a constant depth patch around a pixel. Constant, so the span
    test sees one surface, which is what a real compact joint looks like."""
    c0, c1 = max(0, int(round(u)) - r), min(W, int(round(u)) + r + 1)
    r0, r1 = max(0, int(round(v)) - r), min(H, int(round(v)) + r + 1)
    depth[r0:r1, c0:c1] = z


def scene(bend_deg=0.0, hand=HAND, target=TARGET, side="left",
          conf=None, pose=TANK, pan=PAN_DEG, tilt=TILT_DEG):
    """(PoseDetection, depth) for an arm aimed at `target`. The whole forward
    half of the chain, built once and shared by every group below."""
    sh, el, wr = arm_points(hand, target, bend_deg=bend_deg)
    xy = np.zeros((GD.N_KEYPOINTS, 2), dtype=np.float64)
    depth = np.zeros((H, W), dtype=np.float64)
    ksh, kel, kwr = GD.ARM_KEYPOINTS[side]
    for k, p in ((ksh, sh), (kel, el), (kwr, wr)):
        u, v, z = to_pixel(p, pose=pose, pan=pan, tilt=tilt)
        xy[k] = (u, v)
        paint(depth, u, v, z)
    # The other arm hangs; nothing here reads it, but a whole person is what
    # the vocabulary would be handed.
    other = "right" if side == "left" else "left"
    for k in GD.ARM_KEYPOINTS[other]:
        xy[k] = xy[ksh] + np.array([0.0, 40.0])
    return GD.make_pose(xy, conf, src_hw=(H, W)), depth


def open_room(half=8.0, res=0.05):
    """An observed, empty WorldMap. Built against WorldMap's real state
    exactly as tests/test_box_inspect.py and tests/test_box_mission.py build
    one, rather than against a guessed private field."""
    m = WorldMap(res=res, extent_m=4.0 * half)
    m.ensure_contains(-half, -half)
    m.ensure_contains(half, half)
    m.observed[:] = True
    m.hits[:] = 0.0
    return m


def add_block(world, x0, x1, y0, y1):
    """A solid rectangle of OCCUPIED cells, at HIT_MAX."""
    for x in np.arange(x0, x1, world.res * 0.5):
        for y in np.arange(y0, y1, world.res * 0.5):
            ix, iy = world.world_to_cell(float(x), float(y))
            if world.in_bounds(ix, iy):
                world.hits[iy, ix] = 8.0                     # HIT_MAX
    return world


ROOM = open_room()

# ==========================================================================
print("\n[1] the unprojection is the exact inverse of the projection")
# ==========================================================================

worst = 0.0
for u, v, z in ((100.0, 50.0, 1.0), (423.5, 239.5, 2.5), (800.0, 470.0, 4.0)):
    p = PG.unproject_pixel(INTR, u, v, z)
    uu, vv = INTR.project(p.reshape(1, 3))
    worst = max(worst, abs(float(uu[0]) - u), abs(float(vv[0]) - v))
check("unproject_pixel round trips through Intrinsics.project", worst < 1e-9,
      f"worst {worst:.3e} px")

# And it is the same arithmetic box_goal.unproject does on a window, so this
# cannot become a second divergent copy.
d = np.zeros((H, W))
d[50, 100] = 1.7
win = BG.unproject(d, INTR, slice(50, 51), slice(100, 101))
check("and it agrees with box_goal.unproject on the same pixel",
      win.shape == (1, 3)
      and float(np.abs(win[0] - PG.unproject_pixel(INTR, 100.0, 50.0,
                                                   1.7)).max()) < 1e-12,
      f"{win} vs {PG.unproject_pixel(INTR, 100.0, 50.0, 1.7)}")

check("an all-zero distortion list changes nothing",
      float(np.abs(PG.unproject_pixel(INTR, 300.0, 200.0, 2.0,
                                      [0.0] * 5)
                   - PG.unproject_pixel(INTR, 300.0, 200.0, 2.0)).max())
      < 1e-12)

# ==========================================================================
print("\n[2] the scene builder is self-consistent before anything is asked "
      "of it")
# ==========================================================================

sh, el, wr = arm_points()
ray = wr - sh
t_floor = (PG.FLOOR_Z_M - wr[2]) / ray[2] * 1.0
hit = wr[:2] + (wr[:2] - sh[:2]) * ((PG.FLOOR_Z_M - wr[2]) / (wr[2] - sh[2]))
check("the built arm points at the target by construction",
      float(np.abs(hit - TARGET).max()) < 1e-9,
      f"{hit} vs {TARGET}")
check("the elbow is on the line for a straight arm",
      abs(PG.angle_between_deg(wr - sh, wr - el)) < 1e-4,
      f"{PG.angle_between_deg(wr - sh, wr - el):.3e} deg")
p, dep = scene()
for name, k in (("shoulder", GD.KP_L_SHOULDER), ("elbow", GD.KP_L_ELBOW),
                ("wrist", GD.KP_L_WRIST)):
    u, v = p.point(k)
    check(f"the {name} projects inside the frame",
          0 <= u < W and 0 <= v < H, f"({u:.1f}, {v:.1f})")

# ==========================================================================
print("\n[3] THE KNOWN ANSWER: a pointed ray lands where it was aimed")
# ==========================================================================

g = PG.point_goal(p, "left", dep, INTR, TANK, mount=MOUNT, world=ROOM)
check("the pointed goal is accepted", g.ok, f"{g.reason}: {g.detail}")
if g.ok:
    err = math.hypot(g.xy[0] - TARGET[0], g.xy[1] - TARGET[1])
    # THE TOLERANCE IS STATED AND IT IS NOT ZERO. The scene paints depth at
    # ROUNDED pixels, so each joint is recovered up to half a pixel from
    # where it was placed; over the 0.52 m baseline that is about 0.1 deg of
    # ray error, which the budget below turns into a few centimetres on the
    # floor. 0.15 m is comfortably over that and comfortably under the
    # 1.00 m the feature is specified to.
    check("and it lands within 0.15 m of the aimed point", err < 0.15,
          f"{err * 100:.1f} mm from ({TARGET[0]}, {TARGET[1]}), "
          f"got ({g.xy[0]:.3f}, {g.xy[1]:.3f})")
    print(f"    ..   recovered ({g.xy[0]:.3f}, {g.xy[1]:.3f}), aimed "
          f"({TARGET[0]:.3f}, {TARGET[1]:.3f}), error {err * 100:.1f} mm")
    check("the hand height was recovered too",
          abs(g.hand_xyz[2] - HAND[2]) < 0.05,
          f"{g.hand_xyz[2]:.3f} m vs {HAND[2]:.3f}")
    check("the ground range is reported from the HAND",
          abs(g.ground_range_m
              - float(np.linalg.norm(TARGET - HAND[:2]))) < 0.15,
          f"{g.ground_range_m:.3f} m")
    check("the two arm rays agree for a straight arm",
          g.disagree_deg < 1.0, f"{g.disagree_deg:.2f} deg")
    check("a geodesic came back, so the route was really checked",
          np.isfinite(g.geodesic_m) and g.geodesic_m > 0.0,
          f"{g.geodesic_m:.2f} m")
    check("nothing was nudged", near(g.nudge_m, 0.0))

# The same scene, with the tank somewhere else and turned. It is FURTHER
# away, not nearer: at 1.3 m the shoulder of a 1.5 m tall person sits 40 deg
# above the optical axis and a 28.2 deg half-height frame simply cannot hold
# it. That is a real property of a camera 0.41 m off the floor and it is why
# `gesture_vocab` refuses an off-frame keypoint rather than reasoning about
# one.
POSE2 = (-1.0, -0.8, math.radians(20.0))
p2, dep2 = scene(pose=POSE2)
g2 = PG.point_goal(p2, "left", dep2, INTR, POSE2, mount=MOUNT, world=ROOM)
check("and it lands in the same place from a different tank pose",
      g2.ok and math.hypot(g2.xy[0] - TARGET[0],
                           g2.xy[1] - TARGET[1]) < 0.15,
      f"{g2.reason} {g2.xy}")

# and with the gimbal panned and tilted, which is the term most likely to be
# wrong and the one nothing else here would catch
# Tilted UP, which is what a NEGATIVE `tilt_down_deg` means and is worth
# exercising for that reason alone. It also has to be: the shoulder already
# sits 21.7 deg above the optical axis at this range against a 28.2 deg
# half-frame, and panning 25 deg costs the rest of that margin, so a
# downward tilt puts the shoulder at v = -62 px. The frame geometry is the
# constraint here, not the transform being tested.
p3, dep3 = scene(pan=25.0, tilt=-5.0)
g3 = PG.point_goal(p3, "left", dep3, INTR, TANK, mount=MOUNT,
                   pan_left_deg=25.0, tilt_down_deg=-5.0, world=ROOM)
check("and with the gimbal panned 25 deg left and tilted 5 deg UP",
      g3.ok and math.hypot(g3.xy[0] - TARGET[0],
                           g3.xy[1] - TARGET[1]) < 0.15,
      f"{g3.reason} {g3.xy}")

# ==========================================================================
print("\n[4] the ELBOW CROSS-CHECK, reported rather than averaged")
# ==========================================================================

check("the disagreement gate is looser than the vocabulary's own bend "
      "allowance, or honest arms would be refused",
      PG.RAY_DISAGREE_MAX_DEG > GV.RAY_AMBIGUITY_DEG,
      f"gate {PG.RAY_DISAGREE_MAX_DEG:.1f} deg vs bend allowance "
      f"{GV.RAY_AMBIGUITY_DEG:.1f} deg plus noise {PG.RAY_NOISE_DEG:.1f}")

pb, depb = scene(bend_deg=50.0)
gb = PG.point_goal(pb, "left", depb, INTR, TANK, mount=MOUNT, world=ROOM)
check("a bent arm is REFUSED by name", gb.reason == PG.R_RAY_DISAGREE,
      f"{gb.reason}: {gb.detail}")
check("and the refusal reports BOTH bearings and the measured disagreement",
      "bears" in gb.detail and np.isfinite(gb.disagree_deg)
      and gb.disagree_deg > PG.RAY_DISAGREE_MAX_DEG,
      f"{gb.disagree_deg:.1f} deg: {gb.detail}")
check("and it explicitly refuses to average them",
      "Averaging" in gb.detail, gb.detail)

# the honest direction: a bend the gate allows still produces a goal
pb2, depb2 = scene(bend_deg=8.0)
gb2 = PG.point_goal(pb2, "left", depb2, INTR, TANK, mount=MOUNT, world=ROOM)
check("a slightly bent arm inside the gate still produces a goal",
      gb2.ok, f"{gb2.reason} ({gb2.disagree_deg:.1f} deg)")

# ==========================================================================
print("\n[5] THE ANGULAR ERROR BUDGET")
# ==========================================================================

rows = PG.error_budget()
print(PG.format_budget(rows))
for r in rows:
    lever = PG.ground_err_per_deg(PG.NOMINAL_HAND_HEIGHT_M, r["range_m"])
    check(f"elevation dominates azimuth at {r['range_m']:.0f} m, "
          f"{r['err_deg']:.0f} deg",
          r["elev_m"] > 2.0 * r["lat_m"],
          f"elev {r['elev_m']:.3f} m vs lateral {r['lat_m']:.3f} m "
          f"({r['elev_m'] / max(r['lat_m'], 1e-9):.1f}x)")
    break                                   # one is enough to name the shape
ratios = [r["elev_m"] / r["lat_m"] for r in rows]
print(f"    ..   elevation / azimuth ratio spans {min(ratios):.1f}x to "
      f"{max(ratios):.1f}x over the table")
check("every row has elevation dominating", min(ratios) > 2.0,
      f"worst {min(ratios):.2f}x")

check("the usable range solves its own equation",
      near(PG.ground_err_per_deg(PG.NOMINAL_HAND_HEIGHT_M,
                                 PG.MAX_POINT_RANGE_M)
           * PG.TOTAL_POINT_ERR_DEG, PG.POINT_TOL_M, 1e-9),
      f"at {PG.MAX_POINT_RANGE_M:.2f} m, "
      f"{PG.TOTAL_POINT_ERR_DEG:.1f} deg costs "
      f"{PG.ground_err_per_deg(PG.NOMINAL_HAND_HEIGHT_M, PG.MAX_POINT_RANGE_M) * PG.TOTAL_POINT_ERR_DEG:.3f} m "
      f"against a {PG.POINT_TOL_M:.2f} m tolerance")
check("a higher hand reaches further, which is the physics",
      PG.max_point_range_m(1.6) > PG.max_point_range_m(1.0),
      f"{PG.max_point_range_m(1.0):.2f} m at 1.0 m up, "
      f"{PG.max_point_range_m(1.6):.2f} m at 1.6 m")
check("an impossible error budget gives zero range, not a NaN",
      PG.max_point_range_m(1.2, err_deg=90.0, tol_m=0.01) == 0.0)
check("the ray noise halves when the baseline doubles",
      near(PG.ray_noise_deg(2.0 * PG.FOREARM_LENGTH_M), PG.POINT_ERR_DEG,
           1e-9)
      and PG.CROSS_ERR_DEG > 1.9 * PG.POINT_ERR_DEG,
      f"{PG.POINT_ERR_DEG:.2f} deg over {PG.ARM_LENGTH_M:.2f} m, "
      f"{PG.CROSS_ERR_DEG:.2f} deg over {PG.FOREARM_LENGTH_M:.2f} m")
print(f"    ..   MAX_POINT_RANGE_M {PG.MAX_POINT_RANGE_M:.2f} m at the "
      f"nominal {PG.NOMINAL_HAND_HEIGHT_M:.2f} m hand height, "
      f"{PG.POINT_TOL_M:.2f} m tolerance, {PG.TOTAL_POINT_ERR_DEG:.1f} deg "
      f"of ray error")

# ==========================================================================
print("\n[6] a ray into a wall is REFUSED, never nudged")
# ==========================================================================

WALLED = add_block(open_room(), 3.2, 3.9, 0.4, 1.1)
gw = PG.point_goal(p, "left", dep, INTR, TANK, mount=MOUNT, world=WALLED)
check("a goal inside an obstacle is refused by name",
      gw.reason == PG.R_INSIDE_OBSTACLE, f"{gw.reason}: {gw.detail}")
check("and the refusal says how far the planner WOULD have nudged it",
      np.isfinite(gw.nudge_m) and gw.nudge_m > 0.0,
      f"{gw.nudge_m * 100:.0f} mm: {gw.detail}")
check("and it says a pointed goal is not moved",
      "not moved" in gw.detail, gw.detail)
check("the refused goal still reports where the ray actually landed",
      gw.xy is not None
      and math.hypot(gw.xy[0] - TARGET[0], gw.xy[1] - TARGET[1]) < 0.15,
      f"{gw.xy}")

# walled off rather than walled in: a ring around the goal, so the cell is
# free and there is no route to it
RING = open_room()
for x0, x1, y0, y1 in ((3.0, 4.1, 0.2, 0.35), (3.0, 4.1, 1.15, 1.30),
                       (3.0, 3.15, 0.2, 1.30), (3.95, 4.10, 0.2, 1.30)):
    add_block(RING, x0, x1, y0, y1)
gr = PG.point_goal(p, "left", dep, INTR, TANK, mount=MOUNT, world=RING)
check("a goal with no route to it is refused by name",
      gr.reason == PG.R_UNROUTABLE, f"{gr.reason}: {gr.detail}")

check("no map at all is its own refusal",
      PG.point_goal(p, "left", dep, INTR, TANK, mount=MOUNT,
                    world=None).reason == PG.R_NO_MAP)

fence = Geofence(type="circle", cx=0.0, cy=0.0, r=2.0)
gf = PG.point_goal(p, "left", dep, INTR, TANK, mount=MOUNT, world=ROOM,
                   geofence=fence)
check("outside the geofence is its own refusal", gf.reason == PG.R_GEOFENCE,
      gf.detail)
wide = Geofence(type="circle", cx=0.0, cy=0.0, r=10.0)
check("and inside it the same ray is accepted",
      PG.point_goal(p, "left", dep, INTR, TANK, mount=MOUNT, world=ROOM,
                    geofence=wide).ok)

# ==========================================================================
print("\n[7] the depth refusals, each named")
# ==========================================================================

empty = np.zeros((H, W), dtype=np.float64)
gd = PG.point_goal(p, "left", empty, INTR, TANK, mount=MOUNT, world=ROOM)
check("no depth at a joint refuses and NAMES the joint",
      gd.reason == PG.R_NO_DEPTH and "shoulder" in gd.detail, gd.detail)

# a patch that has caught the wall behind the hand
straddle = dep.copy()
uw, vw = p.point(GD.KP_L_WRIST)
straddle[int(round(vw)) - 1:int(round(vw)) + 2,
         int(round(uw)) - 1:int(round(uw)) + 2] = 5.0
gs = PG.point_goal(p, "left", straddle, INTR, TANK, mount=MOUNT, world=ROOM)
check("a joint patch spanning two surfaces refuses by name",
      gs.reason == PG.R_DEPTH_STRADDLE, f"{gs.reason}: {gs.detail}")
check("and quotes the span against box_goal's own tolerance",
      "spans" in gs.detail and "one surface" in gs.detail, gs.detail)

# A joint inside the camera minimum, built by rewriting the WRIST patch to a
# range the camera cannot measure rather than by moving the person - at
# 0.3 m a whole person is nowhere near the frame, so moving them would test
# the frame bounds instead of the range gate.
near_dep = dep.copy()
paint(near_dep, uw0 := float(p.point(GD.KP_L_WRIST)[0]),
      vw0 := float(p.point(GD.KP_L_WRIST)[1]),
      0.5 * CF.MIN_RANGE_M)
gn = PG.point_goal(p, "left", near_dep, INTR, TANK, mount=MOUNT,
                   world=ROOM)
check("a joint inside the camera's minimum range refuses by name",
      gn.reason == PG.R_JOINT_RANGE, f"{gn.reason}: {gn.detail}")

conf = np.ones(GD.N_KEYPOINTS)
conf[GD.KP_L_ELBOW] = 0.1
pc, dc = scene(conf=conf)
gc = PG.point_goal(pc, "left", dc, INTR, TANK, mount=MOUNT, world=ROOM)
check("a low-confidence elbow refuses and names it",
      gc.reason == PG.R_LOW_CONF and "left_elbow" in gc.detail, gc.detail)

check("no pose at all is its own reason",
      PG.point_goal(None, "left", dep, INTR, TANK, world=ROOM).reason
      == PG.R_NO_POSE)
check("an unknown side is refused rather than guessed",
      PG.point_goal(p, "middle", dep, INTR, TANK, world=ROOM).reason
      == PG.R_NOT_POINTING)

# ==========================================================================
print("\n[8] the geometry refusals: rising rays and rays that reach too far")
# ==========================================================================

# An arm aimed UPWARD never meets the floor. Built by aiming at a target
# BEHIND the hand's own vertical, so the ray leaves going up.
up_sh = HAND + np.array([-1.0, -0.5, -0.6])
xy = np.zeros((GD.N_KEYPOINTS, 2), dtype=np.float64)
dep_up = np.zeros((H, W), dtype=np.float64)
for k, pt in ((GD.KP_L_SHOULDER, up_sh),
              (GD.KP_L_ELBOW, 0.5 * (up_sh + HAND)),
              (GD.KP_L_WRIST, HAND)):
    u, v, z = to_pixel(pt)
    xy[k] = (u, v)
    paint(dep_up, u, v, z)
for k in GD.ARM_KEYPOINTS["right"]:
    xy[k] = xy[GD.KP_L_SHOULDER] + np.array([0.0, 40.0])
p_up = GD.make_pose(xy, src_hw=(H, W))
gu = PG.point_goal(p_up, "left", dep_up, INTR, TANK, mount=MOUNT, world=ROOM)
check("a ray that rises is refused by name",
      gu.reason == PG.R_NOT_DESCENDING, f"{gu.reason}: {gu.detail}")
check("and it reports how far above horizontal it went",
      gu.descent_deg < 0.0, f"{gu.descent_deg:.1f} deg")

# A ray that meets the floor past the usable range for its own hand height.
far_target = np.array([2.50 + 6.0, 0.0])
p_far, dep_far = scene(target=far_target)
gfar = PG.point_goal(p_far, "left", dep_far, INTR, TANK, mount=MOUNT,
                     world=ROOM)
check("a ray landing past the usable range is refused by name",
      gfar.reason == PG.R_TOO_FAR, f"{gfar.reason}: {gfar.detail}")
check("and the refusal quotes the limit for THIS hand height and what a "
      "degree costs there",
      "limit" in gfar.detail and "degree" in gfar.detail, gfar.detail)
check("the limit used is the one for the MEASURED hand height",
      abs(gfar.range_limit_m - PG.max_point_range_m(gfar.hand_xyz[2])) < 0.02,
      f"{gfar.range_limit_m:.2f} m for a hand "
      f"{gfar.hand_xyz[2]:.2f} m up")

# the honest direction: just inside the limit is accepted
lim = PG.max_point_range_m(float(HAND[2]))
in_target = np.array([HAND[0] + 0.70 * lim, 0.35 * lim])
p_in, dep_in = scene(target=in_target)
gin = PG.point_goal(p_in, "left", dep_in, INTR, TANK, mount=MOUNT,
                    world=ROOM)
check("and a ray inside the limit is accepted", gin.ok,
      f"{gin.reason}: {gin.detail}")

# Pointing at the tank's own arrival circle. The hand is at 1.9 m rather
# than 2.5 so the spot is inside the usable range as well as inside the
# arrival circle - otherwise R_TOO_FAR fires first, which would be the right
# answer to a different question.
p_at, dep_at = scene(target=np.array([0.15, 0.00]),
                     hand=np.array([1.90, 0.0, 1.15]))
gat = PG.point_goal(p_at, "left", dep_at, INTR, TANK, mount=MOUNT,
                    world=ROOM)
check("pointing at the tank itself is refused by name",
      gat.reason == PG.R_AT_TANK, f"{gat.reason}: {gat.detail}")

check("every reason this module can return is in REASONS",
      all(r in PG.REASONS for r in
          (gw.reason, gr.reason, gf.reason, gd.reason, gs.reason, gn.reason,
           gc.reason, gu.reason, gfar.reason, gat.reason, gb.reason)))

# ==========================================================================
print(f"\n{'FAILED: ' + str(FAILED) if FAILED else 'ALL CHECKS PASSED'}")
sys.exit(1 if FAILED else 0)
