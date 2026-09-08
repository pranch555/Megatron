"""tests/test_box_goal.py - a detection in pixels becomes a box in the room.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_goal.py

Twelve groups. The ones that matter most are 1, 4, 6 and 12.

Group 1 is the LETTERBOX ROUND TRIP. A box at a known original coordinate has
to survive the trip through the network's square and back. The failure mode is
not a crash, it is a detection that is confidently in the wrong place, which
`box_goal` then reads depth from, which sends the tank to a standoff beside
the box instead of in front of it.

Group 4 is the STRADDLE test, and it is asserted in BOTH directions per
CLAUDE.md 16.12: a slanted single surface with the same total spread must be
ACCEPTED, and only a real second surface refused. A test that only ever fails
is not a test, and a straddle test that rejects deep boxes would quietly refuse
every box seen at an angle.

Group 6 renders a SYNTHETIC ROOM - floor, wall, box of known pose - through
the real intrinsics and the real `camera_to_odom`, and asserts the recovered
box. That is the only group here that exercises the whole geometry chain at
once, and it is the one that would catch a sign error the unit groups each
individually pass.

Group 12 reads the REAL 277-frame capture in `capture_study/frames.jsonl` and
does two things with it: it confirms `box_inspect.CodeSpec.f_x_px` 640 against
the focal length the camera actually reports, which is REALSENSE_PLAN 16.5's
rule executed rather than quoted; and it asserts the distortion model against
`capture_study/undistort.py`'s own published figures. A confirmation is
evidence too, and 10.3's 1.62x error is the record of what an unconfirmed
focal length costs.

The scene helpers at the top are imported by `tests/test_box_mission.py`, so
the end-to-end mission test drives the same rendered room rather than a
hand-built OrientedBox.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import box_detector as BD                                   # noqa: E402
import box_goal as BG                                       # noqa: E402
import box_inspect as BI                                    # noqa: E402
import colour_fusion as CF                                  # noqa: E402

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
# a synthetic room, rendered through the REAL intrinsics and the REAL
# camera_to_odom, so nothing about the frame chain is stubbed out
# --------------------------------------------------------------------------

# A small camera, so a full render is 76800 rays and the suite stays fast.
# 90 degrees horizontal at 320 px wide gives f_x = (320/2)/tan(45) = 160, the
# same construction REALSENSE_PLAN 10.3 uses to correct the D455's focal
# length from a D435's 1040 px to 640 px at 1280 wide. Same camera, fewer
# pixels.
SCENE_INTR = CF.Intrinsics(width=320, height=240, fx=160.0, fy=160.0,
                           ppx=160.0, ppy=120.0)

LBL_NONE, LBL_FLOOR, LBL_BOX, LBL_WALL = -1, 0, 1, 2


def _box_entry(o, d, box):
    """Slab test. `d` is parametrised so the PARAMETER IS THE OPTICAL Z,
    which is what a pinhole depth image stores - not the ray length. Getting
    that wrong makes every off-centre pixel read long by 1/cos(angle), which
    at the frame edge of a 90 degree camera is 41%."""
    cx, cy, cz, l, w, h, yaw = box
    ca, sa = math.cos(-yaw), math.sin(-yaw)
    ox_, oy_ = o[0] - cx, o[1] - cy
    ox = ox_ * ca - oy_ * sa
    oy = ox_ * sa + oy_ * ca
    oz = o[2] - cz
    dx = d[:, 0] * ca - d[:, 1] * sa
    dy = d[:, 0] * sa + d[:, 1] * ca
    dz = d[:, 2]
    lo = np.full(len(d), -np.inf)
    hi = np.full(len(d), np.inf)
    for oo, dd, half in ((ox, dx, 0.5 * l), (oy, dy, 0.5 * w),
                         (oz, dz, 0.5 * h)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-half - oo) / dd
            t2 = (half - oo) / dd
        flat = np.abs(dd) < 1e-12
        a = np.where(flat, np.where(np.abs(oo) <= half, -np.inf, np.inf),
                     np.minimum(t1, t2))
        b = np.where(flat, np.where(np.abs(oo) <= half, np.inf, -np.inf),
                     np.maximum(t1, t2))
        lo = np.maximum(lo, a)
        hi = np.minimum(hi, b)
    hit = (hi >= np.maximum(lo, 0.0)) & (hi > 0.0)
    s = np.where(lo > 0.0, lo, hi)
    return hit, s


def render_scene(pose_xy_yaw, mount, *, boxes=(), wall_x=None, floor=True,
                 intr=SCENE_INTR, pan_left_deg=0.0, tilt_down_deg=0.0,
                 noise_m=0.0, seed=0):
    """(depth_m, colour_bgr, label) for a room seen from one pose.

    Uses `colour_fusion.camera_to_odom` itself, so the scene and the module
    under test share ONE frame chain. If that chain were wrong, this renderer
    would be wrong in the same direction and group 6 would still pass - which
    is exactly why group 6 also asserts the box's ODOM pose against the pose
    it was PLACED at, in world coordinates that never went through the camera.
    """
    r_cam, t_cam = CF.camera_to_odom(pose_xy_yaw, mount,
                                     pan_left_deg=pan_left_deg,
                                     tilt_down_deg=tilt_down_deg)
    h, w = intr.height, intr.width
    vv, uu = np.mgrid[0:h, 0:w]
    xn = (uu - intr.ppx) / intr.fx
    yn = (vv - intr.ppy) / intr.fy
    d_opt = np.stack([xn, yn, np.ones_like(xn)], -1).reshape(-1, 3)
    d = d_opt @ r_cam.T
    o = np.asarray(t_cam, dtype=np.float64)

    depth = np.full(d.shape[0], np.inf)
    label = np.full(d.shape[0], LBL_NONE, dtype=np.int32)

    def accept(hit, s, lab):
        take = hit & np.isfinite(s) & (s > 0.0) & (s < depth)
        depth[take] = s[take]
        label[take] = lab

    if floor:
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -o[2] / d[:, 2]
        accept(np.isfinite(s), s, LBL_FLOOR)
    if wall_x is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (wall_x - o[0]) / d[:, 0]
        accept(np.isfinite(s), s, LBL_WALL)
    for b in boxes:
        hit, s = _box_entry(o, d, b)
        accept(hit, s, LBL_BOX)

    depth = depth.reshape(h, w)
    label = label.reshape(h, w)
    depth[~np.isfinite(depth)] = 0.0                # 0 = no return, as the D455
    if noise_m > 0.0:
        rng = np.random.default_rng(seed)
        m = depth > 0.0
        depth[m] += rng.normal(0.0, noise_m, int(m.sum()))

    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[label == LBL_FLOOR] = (90, 90, 90)
    bgr[label == LBL_WALL] = (160, 120, 60)         # BGR: a blue-ish wall
    bgr[label == LBL_BOX] = (40, 60, 190)           # BGR: a red box
    return depth, bgr, label


def bbox_of(label, lab=LBL_BOX, pad=0.0):
    """The tight detection a perfect detector would produce for one label."""
    ys, xs = np.nonzero(label == lab)
    if len(xs) == 0:
        return None
    return BD.Detection(float(xs.min()) - pad, float(ys.min()) - pad,
                        float(xs.max()) + 1.0 + pad,
                        float(ys.max()) + 1.0 + pad, 0.9, "box", 0)


# The scene both this suite and the mission suite drive. Tank at the origin
# facing +x, a 0.40 x 0.30 x 0.25 m box two metres ahead, a wall behind it.
SCENE_BOX = (2.00, 0.00, 0.125, 0.40, 0.30, 0.25, 0.0)
SCENE_WALL_X = 3.20
SCENE_POSE = (0.0, 0.0, 0.0)
SCENE_TILT_DEG = 8.0            # a little down, so the top of the box is seen


def scene_frame(pose=SCENE_POSE, tilt_down_deg=SCENE_TILT_DEG, **kw):
    mount = CF.CameraMount()
    depth, bgr, label = render_scene(pose, mount, boxes=(SCENE_BOX,),
                                     wall_x=SCENE_WALL_X,
                                     tilt_down_deg=tilt_down_deg, **kw)
    return depth, bgr, label, mount


# --------------------------------------------------------------------------

def group1_letterbox():
    print("\n[1] the letterbox round trip - a box comes back where it started")
    # 848x480 is the D455 mode pi5-jetson-link-plan section 3 measured at
    # 74 Mbps; 768 is Box_Detector_Train.ipynb cell 22's IMGSZ.
    lb = BD.Letterbox.fit((480, 848), (768, 768))
    check("scale is the limiting ratio",
          near(lb.scale, 768.0 / 848.0, 1e-12), f"{lb.scale}")
    check("the wide axis is not padded", near(lb.pad_x, 0.0, 1e-9),
          f"{lb.pad_x}")
    check("the short axis is padded on both sides",
          near(lb.pad_y, (768 - round(480 * 768 / 848)) / 2.0, 1e-9),
          f"{lb.pad_y}")

    orig = np.array([[10.0, 20.0, 110.0, 220.0],
                     [0.0, 0.0, 848.0, 480.0],
                     [400.0, 240.0, 401.0, 241.0]])
    back = lb.to_original(lb.to_letterboxed(orig))
    check("every corner survives the round trip to 1e-9",
          float(np.abs(back - orig).max()) < 1e-9,
          f"worst {float(np.abs(back - orig).max()):.3e}")

    # and it is not the identity - a transform that does nothing would pass
    # the line above and be useless
    mid = lb.to_letterboxed(orig)
    check("the transform actually moves things",
          float(np.abs(mid - orig).max()) > 1.0,
          f"moved {float(np.abs(mid - orig).max()):.1f} px")

    # a portrait source, where BOTH pads are non-zero in the other axis
    lb2 = BD.Letterbox.fit((480, 240), (768, 768))
    o2 = np.array([[5.0, 7.0, 200.0, 400.0]])
    check("portrait source round trips too",
          float(np.abs(lb2.to_original(lb2.to_letterboxed(o2)) - o2).max())
          < 1e-9)

    # boxes outside the frame are clipped, never wrapped. A negative pixel
    # index silently indexes from the other side of a numpy array.
    out = lb.to_original(np.array([[-50.0, -50.0, 900.0, 900.0]]))
    check("out-of-frame boxes clip to the frame, never negative",
          out[0, 0] >= 0.0 and out[0, 1] >= 0.0
          and out[0, 2] <= 848.0 and out[0, 3] <= 480.0, f"{out[0]}")

    # the forward half, with a real image, if opencv is here
    try:
        img = np.zeros((480, 848, 3), dtype=np.uint8)
        img[200:260, 400:460] = 255
        padded = lb.apply(img)
        check("apply produces the padded square",
              padded.shape == (768, 768, 3), f"{padded.shape}")
        check("the padding is the exporter's grey",
              int(padded[0, 0, 0]) == BD.LETTERBOX_GREY,
              f"{int(padded[0, 0, 0])}")
        ys, xs = np.nonzero(padded[:, :, 0] == 255)
        want = lb.to_letterboxed(np.array([[400.0, 200.0, 460.0, 260.0]]))[0]
        check("the white patch lands where to_letterboxed says",
              abs(xs.min() - want[0]) <= 2 and abs(ys.min() - want[1]) <= 2,
              f"drawn at ({xs.min()}, {ys.min()}) want "
              f"({want[0]:.1f}, {want[1]:.1f})")
    except BD.DetectorError as e:
        print(f"    ..   opencv absent, forward half not exercised: {e}")


def group2_unproject():
    print("\n[2] unproject is project's exact inverse")
    intr = SCENE_INTR
    depth = np.zeros((intr.height, intr.width), dtype=np.float64)
    pts = [(40, 30, 1.2), (160, 120, 2.0), (300, 200, 3.5)]
    for u, v, z in pts:
        depth[v, u] = z
    p = BG.unproject(depth, intr, slice(0, intr.height), slice(0, intr.width))
    check("one point per non-zero pixel", len(p) == len(pts), f"{len(p)}")
    u_back, v_back = intr.project(p)
    order = np.argsort(p[:, 2])
    for k, (u, v, z) in enumerate(sorted(pts, key=lambda t: t[2])):
        i = order[k]
        check(f"pixel ({u},{v}) at {z} m re-projects to itself",
              near(u_back[i], u, 1e-9) and near(v_back[i], v, 1e-9)
              and near(p[i, 2], z, 1e-12),
              f"({u_back[i]:.6f}, {v_back[i]:.6f})")

    # zero and non-finite depth are HOLES, never points at the origin
    d2 = np.zeros((4, 4)); d2[1, 1] = np.nan; d2[2, 2] = -1.0; d2[3, 3] = 2.0
    q = BG.unproject(d2, CF.Intrinsics(4, 4, 2.0, 2.0, 2.0, 2.0),
                     slice(0, 4), slice(0, 4))
    check("zero, negative and NaN depth produce no points", len(q) == 1,
          f"{len(q)}")


def group3_median():
    print("\n[3] the MEDIAN over the middle third, not the centre pixel")
    intr = CF.Intrinsics(100, 100, 100.0, 100.0, 50.0, 50.0)
    det = BD.Detection(20.0, 20.0, 80.0, 80.0, 0.9)
    rs, cs = BG.middle_third(det, 100, 100)
    check("the window is a third of the bbox each way",
          (cs.stop - cs.start) == 20 and (rs.stop - rs.start) == 20,
          f"{cs.stop - cs.start} x {rs.stop - rs.start}")
    check("and it is centred on the bbox",
          cs.start == 40 and rs.start == 40, f"({cs.start}, {rs.start})")

    d = np.full((100, 100), 2.00)
    # the CENTRE PIXEL is a hole and a handful of pixels are wild, which is
    # what a real stereo depth image looks like
    d[50, 50] = 0.0
    d[41, 41] = 5.90
    d[42, 42] = 0.60
    s = BG.summarise_depth(det, d)
    check("a hole at the centre pixel does not stop the fix", s.ok, s.detail)
    check("the median is the surface, not the outliers",
          near(s.median_m, 2.00, 1e-9), f"{s.median_m}")
    mean = float(d[rs, cs][d[rs, cs] > 0].mean())
    check("and it beats the MEAN, which the outliers move",
          abs(mean - 2.00) > abs(s.median_m - 2.00),
          f"mean {mean:.4f} vs median {s.median_m:.4f}")

    tiny = BD.Detection(10.0, 10.0, 16.0, 16.0, 0.9)
    st = BG.summarise_depth(tiny, d)
    check("a detection too small for a median is refused BY NAME",
          (not st.ok) and st.reason == BG.R_TOO_SMALL, st.reason)

    empty = np.zeros((100, 100))
    se = BG.summarise_depth(det, empty)
    check("an all-holes patch is refused BY NAME",
          (not se.ok) and se.reason == BG.R_NO_DEPTH, se.reason)


def group4_straddle():
    print("\n[4] two surfaces are refused, and one deep surface is NOT")
    intr_det = BD.Detection(20.0, 20.0, 80.0, 80.0, 0.9)
    rng = np.random.default_rng(3)

    # (a) HONEST: a single face at 60 degrees, ramping across the whole
    # window. Same total spread as the straddle below, and it must PASS -
    # this is the direction a naive "spread is large" test gets wrong.
    ramp = np.zeros((100, 100))
    ramp[40:60, 40:60] = (1.20 + np.linspace(0.0, 0.90, 20)[None, :]
                          + rng.normal(0, 0.004, (20, 20)))
    a = BG.summarise_depth(intr_det, ramp)
    check("a single slanted face spanning 0.90 m is ACCEPTED",
          a.ok, f"{a.reason} {a.detail}")
    check("and its measured spread is genuinely large",
          a.spread_m > 0.50, f"spread {a.spread_m:.3f} m")

    # (b) DISHONEST: half the window on a box at 1.2 m, half on the wall at
    # 3.0 m. Same window, same sample count, one big GAP.
    two = np.zeros((100, 100))
    two[40:60, 40:50] = 1.20 + rng.normal(0, 0.004, (20, 10))
    two[40:60, 50:60] = 3.00 + rng.normal(0, 0.004, (20, 10))
    b = BG.summarise_depth(intr_det, two)
    check("a bbox straddling two surfaces is REFUSED",
          (not b.ok) and b.reason == BG.R_STRADDLE, f"{b.reason} {b.detail}")
    check("and the refusal names the gap it measured",
          b.gap_m > 1.5 and f"{b.gap_m:.2f}" in b.detail,
          f"gap {b.gap_m:.2f} not in {b.detail!r}")

    # (c) a lone speckle does not count as a second surface: one side of the
    # split has to carry STRADDLE_MIN_SIDE_FRAC of the samples
    spec = np.full((100, 100), 2.00)
    spec[40:60, 40:60] = 2.00 + rng.normal(0, 0.004, (20, 20))
    spec[41, 41:44] = 4.50
    c = BG.summarise_depth(intr_det, spec)
    check("three speckle pixels 2.5 m out do not make it two surfaces",
          c.ok, f"{c.reason} {c.detail}")

    # (d) the boundary is the affine tolerance, checked on BOTH sides at one
    # range, which is what makes it a threshold rather than a coincidence
    tol = BG.depth_tol_m(2.0)
    for jump, want_ok in ((0.5 * tol, True), (3.0 * tol, False)):
        g = np.zeros((100, 100))
        g[40:60, 40:50] = 2.00
        g[40:60, 50:60] = 2.00 + jump
        r = BG.summarise_depth(intr_det, g)
        check(f"a {jump:.3f} m step at 2 m "
              f"({'is one surface' if want_ok else 'is two'})",
              r.ok == want_ok, f"{r.reason} gap {r.gap_m:.3f} tol {tol:.3f}")


def group5_range_window():
    print("\n[5] the range window, in both directions")
    det = BD.Detection(20.0, 20.0, 80.0, 80.0, 0.9)
    for rng_m, want, why in (
            (BG.MIN_RANGE_M - 0.10, False, BG.R_TOO_NEAR),
            (BG.MIN_RANGE_M + 0.10, True, BG.R_OK),
            (BG.MAX_RANGE_M - 0.10, True, BG.R_OK),
            (BG.MAX_RANGE_M + 0.50, False, BG.R_TOO_FAR)):
        d = np.full((100, 100), rng_m)
        s = BG.summarise_depth(det, d)
        check(f"{rng_m:.2f} m -> {'accepted' if want else why}",
              s.ok == want and s.reason == why, f"{s.reason} {s.detail}")

    check("the near limit is colour_fusion's, not a second copy",
          BG.MIN_RANGE_M is CF.MIN_RANGE_M
          and near(BG.MIN_RANGE_M, CF.MIN_RANGE_M, 0.0))
    check("and it agrees with box_inspect's CodeSpec minimum",
          near(BG.MIN_RANGE_M, BI.CodeSpec().min_range_m, 1e-9),
          f"{BG.MIN_RANGE_M} vs {BI.CodeSpec().min_range_m}")


def group6_scene():
    print("\n[6] SYNTHETIC ROOM -> the box comes back where it was placed")
    depth, bgr, label, mount = scene_frame()
    det = bbox_of(label)
    check("the box is visible in the render", det is not None)
    check("and the detection is not clipped by the frame edge",
          not det.touches_border(240, 320, BG.EDGE_MARGIN_PX),
          f"{det.as_dict()['bbox']}")

    fix = BG.fix_box(det, depth, SCENE_INTR, SCENE_POSE, mount,
                     tilt_down_deg=SCENE_TILT_DEG)
    check("the fix is accepted", fix.ok, f"{fix.reason} {fix.detail}")
    if not fix.ok:
        return
    b = fix.box
    cx, cy, cz, l, w, h, yaw = SCENE_BOX
    print(f"         placed  ({cx:+.3f}, {cy:+.3f}, {cz:+.3f})  "
          f"{l:.3f} x {w:.3f} x {h:.3f}")
    print(f"         fitted  ({b.cx:+.3f}, {b.cy:+.3f}, {b.cz:+.3f})  "
          f"{b.l:.3f} x {b.w:.3f} x {b.h:.3f}   range {fix.range_m:.3f} m")

    # The centre in X is a LOWER BOUND by construction: only the near face and
    # the top are visible, so the fit cannot see the back of the box and the
    # centre lands short. box_inspect's whole partial-view story is about
    # exactly this, so the assertion is on the NEAR FACE, which IS measured,
    # and the bias is asserted to be in the direction 17.2 says it must be.
    near_face_true = cx - 0.5 * l
    near_face_fit = b.cx - 0.5 * b.l
    check("the NEAR face is recovered to 3 cm",
          abs(near_face_fit - near_face_true) < 0.03,
          f"{near_face_fit:+.3f} vs {near_face_true:+.3f}")
    check("lateral centre to 3 cm", abs(b.cy - cy) < 0.03, f"{b.cy:+.3f}")
    check("height to 3 cm", abs(b.cz - cz) < 0.03, f"{b.cz:+.3f}")
    check("the visible width is recovered to 3 cm",
          abs(b.w - w) < 0.03, f"{b.w:.3f} vs {w:.3f}")
    check("and the depth extent is a LOWER BOUND, never an overestimate",
          b.l <= l + 0.03, f"fitted l {b.l:.3f} against a true {l:.3f}")

    # yaw, mod the box's own 180 degree symmetry
    dyaw = abs(BI._wrap(b.yaw - yaw)) % math.pi
    dyaw = min(dyaw, math.pi - dyaw)
    check("yaw to 5 degrees", dyaw < math.radians(5.0),
          f"{math.degrees(dyaw):.2f} deg")

    check("the range is the box's near face, not its centre or the wall",
          abs(fix.range_m - (cx - 0.5 * l)) < 0.12,
          f"{fix.range_m:.3f} m, near face at {cx - 0.5 * l:.3f}")
    check("the camera is where camera_to_odom puts it",
          near(fix.camera_xyz[2], mount.base_z_m, 1e-9),
          f"{fix.camera_xyz}")
    check("the -x face is the one facing the camera",
          "-x" in fix.camera_facing and "+x" not in fix.camera_facing,
          f"{fix.camera_facing}")
    check("a covariance is reported beside the point (REALSENSE 2.3)",
          fix.cov is not None and fix.cov.shape == (3, 3),
          f"{None if fix.cov is None else fix.cov.shape}")

    # THE FLOOR MUST NOT BE IN THE CLUSTER. The bbox's lower corners contain
    # floor in front of the box, well inside the depth window, and only the
    # odom frame can tell it apart - which is why MIN_POINT_Z_M is applied
    # after the transform and not before it.
    check("no fitted point is below the floor cut",
          b.bottom_z >= BG.MIN_POINT_Z_M - 0.03,
          f"box bottom at {b.bottom_z:+.3f}")


def group7_scene_from_an_angle():
    print("\n[7] the same room from a different pose, with depth noise")
    # 1.45 cm is S.RAY_NOISE_STD_M, the LiDAR figure CLAUDE.md 22.6 quotes;
    # the D455's own error at 2 m is 2% = 4 cm, so this is the optimistic end
    # and the point of the group is that a MOVED CAMERA still agrees.
    pose = (0.35, -0.55, math.radians(28.0))
    mount = CF.CameraMount()
    depth, bgr, label = render_scene(pose, mount, boxes=(SCENE_BOX,),
                                     wall_x=SCENE_WALL_X, tilt_down_deg=6.0,
                                     noise_m=0.0145, seed=7)
    det = bbox_of(label)
    check("the box is still in frame from the new pose", det is not None)
    if det is None:
        return
    fix = BG.fix_box(det, depth, SCENE_INTR, pose, mount, tilt_down_deg=6.0)
    check("the fix is accepted with noise on the depth", fix.ok,
          f"{fix.reason} {fix.detail}")
    if not fix.ok:
        return
    b = fix.box
    d = math.hypot(b.cx - SCENE_BOX[0], b.cy - SCENE_BOX[1])
    print(f"         fitted centre ({b.cx:+.3f}, {b.cy:+.3f}), "
          f"{d * 100:.1f} cm from the placed centre")
    # Two faces are visible from here, so the fit has depth and the centre is
    # far better than the single-face case in group 6.
    check("the centre is within 12 cm of where the box was placed",
          d < 0.12, f"{d * 100:.1f} cm")
    check("the two camera-facing sides are the two that point at it",
          set(fix.camera_facing) <= {"-x", "-y", "+y"}
          and "-x" in fix.camera_facing, f"{fix.camera_facing}")


def group8_clipped():
    print("\n[8] a detection cut by the frame edge trusts NO side")
    depth, bgr, label, mount = scene_frame()
    det = bbox_of(label)
    inside = BG.fix_box(det, depth, SCENE_INTR, SCENE_POSE, mount,
                        tilt_down_deg=SCENE_TILT_DEG)
    check("a detection inside the frame keeps the fit's own answer",
          inside.ok and not inside.clipped and len(inside.box.observed) > 0,
          f"clipped={inside.clipped} observed={inside.box.observed}")

    # THE SAME BOX, genuinely half out of frame. Panned 42 degrees so the
    # box's own projection runs off the left edge - a real clip, not a bbox
    # widened by hand, because a widened bbox pulls the wall into the middle
    # third and gets refused for straddling instead (which the first version
    # of this group did, and it was the test that was wrong).
    mount2 = CF.CameraMount()
    d2, _, l2 = render_scene(SCENE_POSE, mount2, boxes=(SCENE_BOX,),
                             wall_x=SCENE_WALL_X,
                             tilt_down_deg=SCENE_TILT_DEG,
                             pan_left_deg=-42.0)
    cut = bbox_of(l2)
    check("the panned view really does clip the box",
          cut is not None
          and cut.touches_border(240, 320, BG.EDGE_MARGIN_PX),
          "" if cut is None else f"{cut.as_dict()['bbox']}")
    if cut is None:
        return
    out = BG.fix_box(cut, d2, SCENE_INTR, SCENE_POSE, mount2,
                     tilt_down_deg=SCENE_TILT_DEG, pan_left_deg=-42.0)
    check("a clipped detection is accepted and flagged clipped",
          out.ok and out.clipped, f"{out.reason} {out.detail}")
    if not out.ok or out.box is None:
        return
    check("and NO side is called observed", out.box.observed == (),
          f"{out.box.observed}")

    # and that has to reach box_inspect as PROVISIONAL with a pushed-out
    # standoff, or the flag is decoration
    world = _open_room()
    v_in, _ = BI.plan_inspection(inside.box, world, (0.0, 0.0))
    v_out, _ = BI.plan_inspection(out.box, world, (0.0, 0.0))
    ok_in = [v for v in v_in if v.ok and v.face.name == "-x"]
    ok_out = [v for v in v_out if v.ok and v.face.name == "-x"]
    check("the clipped box's -x verdict is provisional",
          bool(ok_out) and ok_out[0].provisional,
          f"{[v.provisional for v in ok_out]}")
    check("the unclipped box's -x verdict is NOT provisional",
          bool(ok_in) and not ok_in[0].provisional,
          f"{[v.provisional for v in ok_in]}")
    if ok_in and ok_out:
        # compare each standoff against its OWN fitted face centre, since the
        # two fits put the face in slightly different places. The FULL 2-D
        # distance, not the x component: the two fits differ by a degree or
        # two of yaw, so the outward normal is not exactly (-1, 0) in both and
        # an x-only comparison carries that cosine as a 0.1 mm error.
        def _standoff_range(v):
            return math.hypot(v.standoff_xy[0] - v.face.centre[0],
                              v.standoff_xy[1] - v.face.centre[1])
        d_in = _standoff_range(ok_in[0])
        d_out = _standoff_range(ok_out[0])
        check("and it stands further back by exactly UNOBSERVED_INFLATE_M",
              near(d_out - d_in, BI.UNOBSERVED_INFLATE_M, 1e-6),
              f"{d_out - d_in:.4f} vs {BI.UNOBSERVED_INFLATE_M}")


def group9_refusals():
    print("\n[9] every refusal is NAMED, and the names are the vocabulary")
    depth, bgr, label, mount = scene_frame()
    det = bbox_of(label)

    # a detection on the FLOOR: real depth, real points, and every one of
    # them below the floor cut. This is the case MIN_POINT_Z_M exists for and
    # it is only decidable after the transform to odom.
    ys, xs = np.nonzero(label == LBL_FLOOR)
    close = ys > 200
    floor_det = BD.Detection(float(xs[close].min()), float(ys[close].min()),
                             float(xs[close].max()), float(ys[close].max()),
                             0.9)
    ff = BG.fix_box(floor_det, depth, SCENE_INTR, SCENE_POSE, mount,
                    tilt_down_deg=SCENE_TILT_DEG)
    check("a detection that is all floor is refused BY NAME",
          (not ff.ok) and ff.reason in (BG.R_NO_CLUSTER, BG.R_STRADDLE),
          f"{ff.reason} {ff.detail}")

    check("every reason in REASONS is distinct and non-empty",
          len(set(BG.REASONS)) == len(BG.REASONS)
          and all(BG.REASONS) and BG.R_OK == "")
    check("reason is empty iff ok, the box_inspect contract",
          (det is not None)
          and (BG.fix_box(det, depth, SCENE_INTR, SCENE_POSE, mount,
                          tilt_down_deg=SCENE_TILT_DEG).reason == BG.R_OK))

    # a frame whose size disagrees with the intrinsics is a caller bug and
    # must raise, not silently index the wrong pixels
    try:
        BG.fix_box(det, np.zeros((10, 10)), SCENE_INTR, SCENE_POSE, mount)
        check("a depth frame that does not match the intrinsics raises", False)
    except ValueError:
        check("a depth frame that does not match the intrinsics raises", True)


def group10_detector():
    print("\n[10] the detector: named failures, and no filename sniffing")
    try:
        BD.make_detector("weights.onnx")
        check("a detector with no backend named is refused", False)
    except BD.DetectorError as e:
        check("a detector with no backend named is refused",
              "backend" in str(e).lower(), str(e)[:60])
    try:
        BD.make_detector("weights.onnx", backend="tensorrt")
        check("an unknown backend is refused by name", False)
    except BD.DetectorError as e:
        check("an unknown backend is refused by name", "tensorrt" in str(e))

    # THE MISSING WEIGHTS MESSAGE. These weights are not in this repository
    # and the failure must say so, at CONSTRUCTION, naming the path.
    missing = os.path.join(ROOT, "no_such_box_detector_768.onnx")
    try:
        BD.make_detector(missing, backend="onnx")
        check("missing weights fail loudly at startup", False,
              "it constructed a detector with no weights")
    except BD.DetectorError as e:
        s = str(e)
        ok = ("no_such_box_detector_768.onnx" in s
              or "onnxruntime" in s)
        check("missing weights or a missing backend fail at CONSTRUCTION",
              ok, s[:120])
        if "onnxruntime" in s:
            print("    ..   onnxruntime absent here, so the library check "
                  "fires before the file check. Both are startup failures.")

    # the fake, which is what CI runs
    fake = BD.make_detector(backend="fake",
                            script=[BD.Detection(1, 2, 3, 4, 0.7)])
    got = fake.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    check("the fake returns its script", len(got) == 1 and got[0].x1 == 3.0)
    check("and it repeats the last frame rather than running dry",
          len(fake.detect(np.zeros((8, 8, 3), dtype=np.uint8))) == 1)
    try:
        fake.detect(np.zeros((8, 8), dtype=np.uint8))
        check("a non-(H,W,3) image is refused", False)
    except BD.DetectorError:
        check("a non-(H,W,3) image is refused", True)

    # NMS, both directions
    boxes = np.array([[0., 0., 10., 10.], [1., 1., 11., 11.],
                      [50., 50., 60., 60.]])
    keep = BD.nms(boxes, np.array([0.9, 0.8, 0.7]), 0.45)
    check("NMS drops the overlapping duplicate and keeps the far box",
          list(keep) == [0, 2], f"{list(keep)}")
    keep2 = BD.nms(boxes, np.array([0.9, 0.8, 0.7]), 0.99)
    check("and a permissive IoU keeps all three", len(keep2) == 3,
          f"{len(keep2)}")

    # the channel swap, which survives every geometric check ever written
    bgr = np.zeros((2, 2, 3), dtype=np.uint8)
    bgr[..., 2] = 200                       # RED in BGR
    rgb = BD.bgr_to_rgb(bgr)
    check("bgr_to_rgb moves red from channel 2 to channel 0",
          int(rgb[0, 0, 0]) == 200 and int(rgb[0, 0, 2]) == 0,
          f"{rgb[0, 0]}")

    # the ONNX decoder's shape contract, without onnxruntime: a square output
    # has an ambiguous channel axis and must be REFUSED rather than guessed
    class _Stub(BD.OnnxDetector):
        def __init__(self):                             # no super().__init__
            self.path = "stub.onnx"
            self.conf, self.iou = 0.25, 0.45
            self.class_names = ("box",)
    stub = _Stub()
    lb = BD.Letterbox.fit((240, 320), (768, 768))
    out = np.zeros((1, 5, 7), dtype=np.float32)
    out[0, 0, 0], out[0, 1, 0] = 384.0, 384.0           # cx, cy
    out[0, 2, 0], out[0, 3, 0] = 64.0, 32.0             # w, h
    out[0, 4, 0] = 0.9
    dets = stub._decode(out, lb)
    check("the (1, 4+nc, anchors) layout decodes to one box", len(dets) == 1,
          f"{len(dets)}")
    if dets:
        # 384 is the centre of the 768 square, so the box is the centre of the
        # original frame whatever the letterbox did
        cxp, cyp = dets[0].centre
        check("and it maps back to the ORIGINAL frame centre",
              abs(cxp - 160.0) < 0.5 and abs(cyp - 120.0) < 0.5,
              f"({cxp:.2f}, {cyp:.2f})")
    trans = np.ascontiguousarray(out.transpose(0, 2, 1))
    check("the transposed (1, anchors, 4+nc) layout decodes the same",
          len(stub._decode(trans, lb)) == 1)
    try:
        stub._decode(np.zeros((1, 5, 5), dtype=np.float32), lb)
        check("a square output is refused, not guessed", False)
    except BD.DetectorError as e:
        check("a square output is refused, not guessed", "ambiguous" in str(e))
    try:
        stub._decode(np.zeros((1, 6, 100), dtype=np.float32), lb)
        check("an output with no 4+nc axis is refused by name", False)
    except BD.DetectorError as e:
        check("an output with no 4+nc axis is refused by name",
              "4 + 1" in str(e) or "NMS" in str(e), str(e)[:80])


def group11_mirrors():
    print("\n[11] nothing here keeps a second copy of a shared number")
    check("MIN_RANGE_M is colour_fusion's object, not a copy",
          BG.MIN_RANGE_M is CF.MIN_RANGE_M)
    check("MAX_RANGE_M is colour_fusion's object, not a copy",
          BG.MAX_RANGE_M is CF.MAX_RANGE_M)
    check("EDGE_MARGIN_PX is colour_fusion's object, not a copy",
          BG.EDGE_MARGIN_PX is CF.EDGE_MARGIN_PX)
    check("the same-surface tolerance is colour_fusion's, at every range",
          all(near(BG.depth_tol_m(r),
                   CF.DEPTH_TOL_BASE_M + CF.DEPTH_TOL_FRAC * r, 1e-12)
              for r in (0.5, 1.0, 3.0, 6.0)))
    check("box_goal has NO transform of its own - camera_to_odom is the one",
          "def camera_to_odom" not in open(
              os.path.join(ROOT, "box_goal.py"), encoding="utf-8").read())
    check("the training image size matches the notebook's IMGSZ",
          BD.TRAIN_IMGSZ == 768, f"{BD.TRAIN_IMGSZ}")
    check("the detector's floor cut is above nothing measured as floor",
          BG.MIN_POINT_Z_M < 0.07,
          f"{BG.MIN_POINT_Z_M} must sit under BAND_Z_MIN 0.07")


def group12_distortion():
    print("\n[12] the MEASURED intrinsics, and the distortion they carry")
    path = os.path.join(ROOT, "capture_study", "frames.jsonl")
    if not os.path.exists(path):
        print(f"    ..   {path} absent, skipping. This group reads the real "
              f"277-frame capture and asserts nothing without it.")
        return
    import json
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    intrs = {json.dumps(r["intrinsics"], sort_keys=True) for r in rows}
    check("every frame in the capture reports the SAME intrinsics",
          len(intrs) == 1, f"{len(intrs)} distinct")
    k = rows[0]["intrinsics"]
    print(f"         {len(rows)} frames, {k['width']}x{k['height']}, "
          f"fx {k['fx']:.4f} fy {k['fy']:.4f}, model {k['model']}")

    # REALSENSE_PLAN 16.5's rule executed: confirm f_x against what the camera
    # REPORTS. This is the confirmation, and a confirmation is evidence too.
    spec_fx = BI.CodeSpec().f_x_px
    ratio = k["fx"] / spec_fx
    print(f"         measured / spec = {k['fx']:.4f} / {spec_fx} = "
          f"{ratio:.4f}  ({(ratio - 1) * 100:+.2f}%)")
    check("the spec f_x is within 2% of what the camera reports",
          abs(ratio - 1.0) < 0.02, f"{ratio:.5f}")
    check("and it is PESSIMISTIC, which is the safe direction for a "
          "decode-range limit", spec_fx <= k["fx"], f"{spec_fx} vs {k['fx']}")
    need = BI.CodeSpec().modules * BI.CodeSpec().px_per_module
    print(f"         10 cm code decode range: spec "
          f"{spec_fx * 0.10 / need:.4f} m -> measured "
          f"{k['fx'] * 0.10 / need:.4f} m")

    # THE DISTORTION IS REAL. An older claim in this tree says the D455 colour
    # stream is SDK-rectified and reports zeros; the capture says otherwise.
    c = k["coeffs"]
    check("the reported distortion coefficients are NOT zeros",
          any(abs(v) > 1e-6 for v in c), f"{c}")

    # and the forward model reproduces capture_study/undistort.py's own
    # published figures, which is what makes this implementation checkable
    W, H = k["width"], k["height"]
    u, v = np.meshgrid(np.arange(W, dtype=np.float64),
                       np.arange(H, dtype=np.float64))
    x = (u - k["ppx"]) / k["fx"]
    y = (v - k["ppy"]) / k["fy"]
    ux, uy = BG.undistort_normalised(x, y, c)
    dpx = np.hypot((ux - x) * k["fx"], (uy - y) * k["fy"])
    print(f"         pixel displacement: mean {dpx.mean():.3f} px, "
          f"max {dpx.max():.3f} px, {(dpx > 5).mean() * 100:.1f}% beyond 5 px")
    print(f"         at 1 m that is mean {dpx.mean() / k['fx'] * 1000:.2f} mm, "
          f"max {dpx.max() / k['fx'] * 1000:.2f} mm")
    check("it reproduces undistort.py's measured mean of 4.63 px",
          abs(dpx.mean() - 4.63) < 0.01, f"{dpx.mean():.4f}")
    check("and its max of 9.64 px", abs(dpx.max() - 9.64) < 0.01,
          f"{dpx.max():.4f}")
    check("and its '49% of the frame beyond 5 px'",
          abs((dpx > 5).mean() - 0.489) < 0.005,
          f"{(dpx > 5).mean() * 100:.1f}%")
    check("the error is small against a 0.65 m standoff, but not zero",
          0.002 < dpx.mean() / k["fx"] < 0.02,
          f"{dpx.mean() / k['fx'] * 1000:.2f} mm at 1 m")

    # ZERO coefficients must be the identity, so a camera that genuinely
    # reports none needs no special case at the call site
    zx, zy = BG.undistort_normalised(x[:4, :4], y[:4, :4], [0.0] * 5)
    check("all-zero coefficients are the exact identity",
          float(np.abs(zx - x[:4, :4]).max()) == 0.0
          and float(np.abs(zy - y[:4, :4]).max()) == 0.0)
    try:
        BG.undistort_normalised(x[:2, :2], y[:2, :2], [0.0, 0.0])
        check("a short coefficient list is refused", False)
    except ValueError:
        check("a short coefficient list is refused", True)

    # and unproject with coeffs=None is EXACTLY the pinhole path, so passing
    # them is opt-in and cannot change an existing caller
    intr = CF.Intrinsics(width=W, height=H, fx=k["fx"], fy=k["fy"],
                         ppx=k["ppx"], ppy=k["ppy"])
    d = np.zeros((H, W)); d[400, 300] = 2.0; d[100, 1100] = 2.0
    p_plain = BG.unproject(d, intr, slice(0, H), slice(0, W))
    p_corr = BG.unproject(d, intr, slice(0, H), slice(0, W), coeffs=c)
    check("unproject with no coeffs is the untouched pinhole path",
          np.allclose(p_plain, BG.unproject(d, intr, slice(0, H), slice(0, W),
                                            coeffs=[0.0] * 5), atol=0.0))
    shift = float(np.linalg.norm(p_corr - p_plain, axis=1).max())
    check("and with them it MOVES the point, by the measured order",
          0.005 < shift < 0.05, f"{shift * 1000:.2f} mm at 2 m")
    print(f"         a corner pixel at 2 m moves {shift * 1000:.2f} mm "
          f"when the distortion is corrected")


def _open_room(half=6.0, res=0.05):
    """An observed, empty WorldMap, built the way tests/test_box_inspect.py
    builds one - against WorldMap's real state rather than a guessed field."""
    from world_map import WorldMap
    m = WorldMap(res=res, extent_m=4.0 * half)
    m.ensure_contains(-half, -half)
    m.ensure_contains(half, half)
    m.observed[:] = True
    m.hits[:] = 0.0
    return m


def main():
    print("=" * 70)
    print("box_goal - a detection in pixels becomes a box in the room")
    print("=" * 70)
    for g in (group1_letterbox, group2_unproject, group3_median,
              group4_straddle, group5_range_window, group6_scene,
              group7_scene_from_an_angle, group8_clipped, group9_refusals,
              group10_detector, group11_mirrors,
              group12_distortion):
        g()
    print("\n" + "=" * 70)
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for n in FAILED:
            print("   -", n)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
