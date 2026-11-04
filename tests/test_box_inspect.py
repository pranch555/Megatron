"""tests/test_box_inspect.py - the face predicate and the tour.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_inspect.py

Ten groups. The ones that matter most are 4 and 9.

Group 4 pins every REJECTION REASON, not just that a face was rejected.
CLAUDE.md 17.10b is the precedent and it was expensive: a bench script
reported a uniform 55% shortfall as "THE DEADBAND IS REAL", which is the
wrong fault with the wrong fix behind it, and `tests/test_steering_response`
now pins all five verdicts. A face rejected for the wrong reason sends the
next session to move the wrong constant.

Group 9 pins the PARTIAL-VIEW BIAS - that a box seen from one side reports
its unobserved extents as lower bounds and says so. That bias is real, it is
in the direction that drives the tank too close, and a fit that hid it would
look perfect in every other test here.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import box_inspect as BI                                    # noqa: E402
import world_planner as wp                                  # noqa: E402
from tank_api import Geofence                               # noqa: E402
from world_map import FREE, OCCUPIED, WorldMap              # noqa: E402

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
# scene helpers
# --------------------------------------------------------------------------

def box_surface(cx, cy, cz, l, w, h, yaw, sides="all", step=0.01, seed=0,
                top=True, clip_x=None):
    """Points on the SURFACE of a box, in levelled odom.

    `sides` selects which lateral faces get sampled. `top` and `clip_x` are
    what make a view genuinely PARTIAL, and both were added after measuring
    that the obvious construction is not partial at all:

      - the TOP is a full l x w rectangle, so sampling it pins the entire XY
        footprint on its own and every side comes back observed
      - a COMPLETE flank spans the whole length, so its far edge IS the far
        face's plane and pins it too

    So the only construction where an extent is really unknown is one where
    the surface is CUT - `clip_x` keeps points with local x below a value,
    which is what a camera with a limited frustum actually returns.
    The bottom is never sampled.
    """
    rng = np.random.default_rng(seed)
    want = ("+x", "-x", "+y", "-y") if sides == "all" else tuple(sides)
    a = np.arange(-0.5, 0.5 + 1e-9, step)
    out = []
    for nm in want:
        if nm in ("+x", "-x"):
            s = 0.5 * l * (1 if nm == "+x" else -1)
            u, v = np.meshgrid(a * w, a * h)
            loc = np.column_stack([np.full(u.size, s), u.ravel(), v.ravel()])
        else:
            s = 0.5 * w * (1 if nm == "+y" else -1)
            u, v = np.meshgrid(a * l, a * h)
            loc = np.column_stack([u.ravel(), np.full(u.size, s), v.ravel()])
        out.append(loc)
    if top:
        u, v = np.meshgrid(a * l, a * w)
        out.append(np.column_stack([u.ravel(), v.ravel(),
                                    np.full(u.size, 0.5 * h)]))
    loc = np.vstack(out)
    if clip_x is not None:
        loc = loc[loc[:, 0] < clip_x]
    ca, sa = math.cos(yaw), math.sin(yaw)
    x = loc[:, 0] * ca - loc[:, 1] * sa + cx
    y = loc[:, 0] * sa + loc[:, 1] * ca + cy
    z = loc[:, 2] + cz
    p = np.column_stack([x, y, z])
    return p + rng.normal(0.0, 0.002, p.shape)              # 2 mm of noise


def open_room(half=4.0, res=0.05):
    """A WorldMap that is observed-and-FREE everywhere, with no walls, so a
    test that fails does so for the reason it is testing.

    Written against WorldMap's real state (`hits` + `observed`) rather than
    against a guessed private field: codes() is FREE where observed and hits
    are under OCCUPIED_AT, so this is what "the whole room is clear" means.
    """
    m = WorldMap(res=res, extent_m=4.0 * half)
    m.ensure_contains(-half, -half)
    m.ensure_contains(half, half)
    m.observed[:] = True
    m.hits[:] = 0.0
    return m


def put_wall(m, x0, y0, x1, y1):
    """A solid line of OCCUPIED cells. hits >= OCCUPIED_AT is what makes a
    cell occupied (world_map.occupied_mask), so set it above the threshold."""
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / (0.5 * m.res)))
    for t in np.linspace(0.0, 1.0, n):
        ix, iy = m.world_to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
        if m.in_bounds(ix, iy):
            m.hits[iy, ix] = 8.0                            # HIT_MAX


# --------------------------------------------------------------------------

def group1_fit():
    print("\n[1] the yaw-only fit recovers a known box")
    for yaw_deg in (0.0, 17.0, 45.0, -33.0, 80.0):
        yaw = math.radians(yaw_deg)
        p = box_surface(1.2, -0.4, 0.30, 0.40, 0.25, 0.30, yaw)
        b = BI.fit_oriented_box(p)
        check(f"yaw {yaw_deg:+5.1f}: centre", b is not None
              and near(b.cx, 1.2, 0.01) and near(b.cy, -0.4, 0.01)
              and near(b.cz, 0.30, 0.01),
              "" if b is None else f"({b.cx:.3f},{b.cy:.3f},{b.cz:.3f})")
        check(f"yaw {yaw_deg:+5.1f}: extents", b is not None
              and near(b.l, 0.40, 0.02) and near(b.w, 0.25, 0.02)
              and near(b.h, 0.30, 0.02),
              "" if b is None else f"{b.l:.3f} {b.w:.3f} {b.h:.3f}")
        # the box has 180 deg symmetry in its long axis, so compare mod pi
        d = abs(BI._wrap(b.yaw - yaw)) % math.pi if b else 9.0
        d = min(d, math.pi - d)
        check(f"yaw {yaw_deg:+5.1f}: angle", d < math.radians(2.0),
              f"off by {math.degrees(d):.2f} deg")

    check("under 8 points is not a box",
          BI.fit_oriented_box(np.zeros((5, 3))) is None)
    check("a non-(N,3) array is refused",
          BI.fit_oriented_box(np.zeros((20, 2))) is None)


def group2_faces():
    print("\n[2] five faces, never six, and the bottom does not exist")
    b = BI.OrientedBox(0.0, 0.0, 0.5, 0.4, 0.3, 0.2, 0.0, observed=("+x",))
    f = BI.faces_of(b)
    check("exactly five faces", len(f) == 5, f"{len(f)}")
    check("no bottom face is constructed",
          all(v.name != "bottom" for v in f)
          and all(v.normal[2] >= 0.0 for v in f))
    names = {v.name for v in f}
    check("named +x -x +y -y top", names == {"+x", "-x", "+y", "-y", "top"},
          str(names))
    fx = next(v for v in f if v.name == "+x")
    check("+x centre is half a length out", near(fx.centre[0], 0.2, 1e-9))
    check("+x normal points out", near(fx.normal[0], 1.0, 1e-9))
    top = next(v for v in f if v.name == "top")
    check("top sits at the box top", near(top.centre[2], 0.6, 1e-9))
    check("observed flag is carried through",
          fx.observed and not next(v for v in f if v.name == "-x").observed)

    # a face too small for the code cannot hold it
    small = BI.OrientedBox(0, 0, 0.1, 0.4, 0.06, 0.2, 0.0)
    tiny = next(v for v in BI.faces_of(small) if v.name == "+x")
    check("a 0.06 m wide face does not fit a 0.10 m code",
          not tiny.fits_code(BI.CodeSpec()))


def group3_geometry():
    print("\n[3] standoff and view geometry")
    sp = BI.InspectSpec()
    check("standoff is stop + arrival + margin",
          near(sp.standoff_m, 0.30 + 0.25 + 0.10, 1e-9), f"{sp.standoff_m}")

    # the ROTATION CENTRE goes further out than the sensor standoff, so the
    # sensor is never nearer than the standoff whatever heading it arrives at
    p = BI._standoff_centre((1.0, 0.0), (1.0, 0.0), sp.standoff_m)
    check("centre is pushed out by the sensor offset",
          near(p[0], 1.0 + sp.standoff_m + BI.SENSOR_FORWARD_OFFSET_M, 1e-9),
          f"{p[0]:.4f}")
    check("worst-case sensor range still clears stop_distance",
          (p[0] - 1.0) - BI.SENSOR_FORWARD_OFFSET_M >= BI.STOP_DISTANCE_M,
          f"{(p[0]-1.0)-BI.SENSOR_FORWARD_OFFSET_M:.3f}")

    # tilt and slant, against the table in REALSENSE_PLAN.md 11.1
    g = BI.GimbalSpec(camera_h_m=0.35)
    sp2 = BI.InspectSpec(gimbal=g)
    f = BI.Face("+x", (0.0, 0.0, 0.90), (1.0, 0.0, 0.0), 0.3, 0.3, True)
    tilt, slant = BI._view_geometry(f, (0.6, 0.0), sp2)
    check("a 0.90 m target at 0.6 m needs +42.5 deg", near(tilt, 42.5, 0.2),
          f"{tilt:.2f}")
    check("slant is the hypotenuse, not the floor range",
          near(slant, math.hypot(0.6, 0.55), 1e-6), f"{slant:.4f}")
    check("slant exceeds the floor range, so height eats decode margin",
          slant > 0.6)

    c = BI.CodeSpec()
    check("a 10 cm code decodes to 1.52 m", near(c.decode_max_m, 1.5238, 1e-3),
          f"{c.decode_max_m:.4f}")
    check("a 5 cm code decodes to only 0.76 m",
          near(BI.CodeSpec(size_m=0.05).decode_max_m, 0.7619, 1e-3))


def group4_reasons():
    print("\n[4] EVERY rejection reason, pinned by name")
    world = open_room()
    tank = (0.0, 0.0)

    # -- the top of a tall floor box cannot be looked down on
    tall = BI.OrientedBox(1.5, 0.0, 0.30, 0.4, 0.4, 0.60, 0.0,
                          observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(tall, world, tank)
    top = next(x for x in v if x.face.name == "top")
    check("tall box: top rejected", not top.ok)
    check("tall box: reason names the camera height",
          "above the camera" in top.reason, top.reason)

    # -- and a SHORT floor box's top IS readable, which is the honest half
    short = BI.OrientedBox(1.5, 0.0, 0.10, 0.4, 0.4, 0.20, 0.0,
                           observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(short, world, tank)
    top = next(x for x in v if x.face.name == "top")
    check("short box: top IS inspectable", top.ok, top.reason)
    check("short box: it is looked DOWN on", top.tilt_deg < 0.0,
          f"{top.tilt_deg}")

    # -- a box on a table: top out of reach, sides fine
    onTable = BI.OrientedBox(1.5, 0.0, 0.90, 0.3, 0.3, 0.25, 0.0,
                             observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(onTable, world, tank)
    top = next(x for x in v if x.face.name == "top")
    check("table box: top rejected", not top.ok, top.reason)
    check("table box: at least one side is inspectable",
          any(x.ok for x in v), BI.summarise(onTable, v))

    # -- too high for the tilt range
    high = BI.OrientedBox(1.5, 0.0, 2.20, 0.3, 0.3, 0.25, 0.0,
                          observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(high, world, tank)
    check("a 2.2 m box is out of tilt range",
          all(not x.ok for x in v)
          and any("tilt" in x.reason for x in v),
          "; ".join(x.reason for x in v))

    # -- a face too small to hold the code
    thin = BI.OrientedBox(1.5, 0.0, 0.20, 0.40, 0.05, 0.30, 0.0,
                          observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(thin, world, tank)
    fx = next(x for x in v if x.face.name == "+x")
    check("a 0.05 m wide face rejects the 0.10 m code",
          not fx.ok and "does not fit" in fx.reason, fx.reason)

    # -- the geofence, tested in BOTH directions (CLAUDE.md 16.12: a check
    #    that only ever fails is not a check). The -x standoff of this box
    #    sits at x = +1.14, so a fence at r = 1.2 must ALLOW it and refuse the
    #    far ones; a fence at r = 0.8 must refuse every one.
    box = BI.OrientedBox(2.0, 0.0, 0.20, 0.3, 0.3, 0.3, 0.0,
                         observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(box, world, tank,
                              geofence=Geofence(type="circle", cx=0.0, cy=0.0,
                                                r=1.2))
    nearf = next(x for x in v if x.face.name == "-x")
    farf = next(x for x in v if x.face.name == "+x")
    check("a standoff INSIDE the fence is allowed", nearf.ok, nearf.reason)
    check("the far standoff outside it is refused",
          not farf.ok and "geofence" in farf.reason, farf.reason)

    v, _ = BI.plan_inspection(box, world, tank,
                              geofence=Geofence(type="circle", cx=0.0, cy=0.0,
                                                r=0.8))
    check("a tight fence refuses every standoff",
          all(not x.ok for x in v)
          and any("geofence" in x.reason for x in v),
          "; ".join(x.reason for x in v))

    # -- a wall right behind the far face makes its standoff unreachable
    w2 = open_room()
    # On the standoff point, which the Mid-360's ray origin moved out from 2.4 to 2.6. NOTE a wall
    # BETWEEN the face and the standoff is not refused, as the box mission has no line-of-sight test.
    put_wall(w2, 2.6, -1.5, 2.6, 1.5)
    far = BI.OrientedBox(1.6, 0.0, 0.20, 0.3, 0.3, 0.3, 0.0,
                         observed=("+x", "-x", "+y", "-y"))
    v, _ = BI.plan_inspection(far, w2, tank)
    fx = next(x for x in v if x.face.name == "+x")
    check("a face against a wall is rejected", not fx.ok, fx.reason)
    check("and the reason is the standoff, not the tilt",
          "obstacle" in fx.reason or "route" in fx.reason
          or "mapped" in fx.reason, fx.reason)
    check("the near face is still fine",
          next(x for x in v if x.face.name == "-x").ok)


def group5_occlusion():
    print("\n[5] occlusion is 3-D, and a box does not occlude itself")
    world = open_room()
    box = BI.OrientedBox(1.5, 0.0, 0.20, 0.3, 0.3, 0.3, 0.0,
                         observed=("+x", "-x", "+y", "-y"))

    own = box_surface(1.5, 0.0, 0.20, 0.3, 0.3, 0.3, 0.0)
    v, _ = BI.plan_inspection(box, world, (0.0, 0.0), cloud_points=own)
    check("the box's own points do not occlude its faces",
          sum(1 for x in v if x.ok) >= 4,
          BI.summarise(box, v))

    # a screen between the tank side and the box
    screen = []
    for y in np.arange(-0.6, 0.6, 0.02):
        for z in np.arange(0.02, 0.9, 0.02):
            screen.append((1.0, y, z))
    both = np.vstack([own, np.array(screen)])
    v, _ = BI.plan_inspection(box, world, (0.0, 0.0), cloud_points=both)
    near_face = next(x for x in v if x.face.name == "-x")
    check("a screen in front of the near face occludes it",
          not near_face.ok and "in the way" in near_face.reason,
          near_face.reason)
    check("the far face is unaffected by that screen",
          next(x for x in v if x.face.name == "+x").ok)

    idx = BI.CloudIndex(None)
    check("an empty cloud never occludes",
          not idx.blocked_between((0, 0, 0), (2, 0, 0)))


def group6_tour():
    print("\n[6] the tour is ordered by DRIVE distance, nearest first")
    world = open_room()
    box = BI.OrientedBox(2.0, 0.0, 0.20, 0.4, 0.4, 0.30, 0.0,
                         observed=("+x", "-x", "+y", "-y"))
    v, note = BI.plan_inspection(box, world, (0.0, 0.0))
    tour = BI.inspectable(v)
    check("the field was built", note == "", note)
    check("at least three faces are inspectable", len(tour) >= 3, str(len(tour)))
    d = [x.geodesic_m for x in tour]
    check("distances are non-decreasing", all(d[i] <= d[i + 1] + 1e-9
                                              for i in range(len(d) - 1)),
          str([round(x, 2) for x in d]))
    check("the NEAR face is first", tour[0].face.name == "-x",
          tour[0].face.name)
    check("rejected faces sort after every accepted one",
          all(x.ok for x in v[:len(tour)])
          and all(not x.ok for x in v[len(tour):]))

    # approach from the other side and the order must invert
    v2, _ = BI.plan_inspection(box, world, (4.0, 0.0))
    t2 = BI.inspectable(v2)
    check("approaching from +x puts the +x face first",
          t2[0].face.name == "+x", t2[0].face.name)

    # every verdict serialises for the mission log
    row = tour[0].as_dict()
    check("as_dict carries face, reason, standoff and geodesic",
          set(row) >= {"face", "ok", "reason", "standoff", "geodesic_m",
                       "provisional", "observed"}, str(sorted(row)))
    check("summarise renders without raising",
          isinstance(BI.summarise(box, v), str) and "box at" in
          BI.summarise(box, v))


def group7_one_field():
    print("\n[7] ONE geodesic flood answers all five faces")
    world = open_room()
    box = BI.OrientedBox(2.0, 0.0, 0.20, 0.4, 0.4, 0.3, 0.0,
                         observed=("+x", "-x", "+y", "-y"))
    calls = {"n": 0}
    real = wp.build_route

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    wp.build_route = counted
    try:
        BI.plan_inspection(box, world, (0.0, 0.0))
    finally:
        wp.build_route = real
    check("build_route is called exactly once for five faces",
          calls["n"] == 1, f"{calls['n']} calls")

    # and the geodesic it reports agrees with an independent plan_to
    v, _ = BI.plan_inspection(box, world, (0.0, 0.0))
    t = BI.inspectable(v)[0]
    p = wp.plan_to(world, (0.0, 0.0), t.standoff_xy)
    check("geodesic matches an independent plan_to",
          p.ok and abs(p.geodesic_m - t.geodesic_m) < 0.25,
          f"{t.geodesic_m:.3f} vs {p.geodesic_m:.3f}")


def group8_no_map():
    print("\n[8] it degrades rather than raising when there is no field")
    world = WorldMap(res=0.05)               # nothing observed: all unknown
    world.ensure_contains(-1.0, -1.0)
    world.ensure_contains(1.0, 1.0)
    assert not world.observed.any()
    box = BI.OrientedBox(0.8, 0.0, 0.2, 0.3, 0.3, 0.3, 0.0,
                         observed=("+x", "-x", "+y", "-y"))
    try:
        v, note = BI.plan_inspection(box, world, (0.0, 0.0))
        check("an unmapped world returns verdicts instead of raising",
              len(v) == 5)
    except Exception as e:                                  # noqa: BLE001
        check("an unmapped world returns verdicts instead of raising",
              False, repr(e))


def group9_partial_view():
    """The partial-view bias, and the LIMIT of what points alone can know.

    The first version of this group asserted that seeing two sides means two
    sides are reported observed. That was wrong, and measuring it is what
    fixed the fit:

      - the TOP is a full l x w rectangle, so seeing it pins the whole
        footprint by itself and every side IS then pinned
      - a COMPLETE flank spans the whole length, so its far edge IS the far
        face's plane

    So what makes an extent unknown is a CUT surface, not a missing face.
    """
    print("\n[9] THE PARTIAL-VIEW BIAS, and what points alone cannot know")
    truth = dict(cx=1.5, cy=0.0, cz=0.25, l=0.50, w=0.30, h=0.50, yaw=0.0)

    full = BI.fit_oriented_box(box_surface(sides="all", **truth))
    check("all four sides seen -> all four observed",
          set(full.observed) == {"+x", "-x", "+y", "-y"}, str(full.observed))
    check("a complete box is not degenerate", not full.degenerate)

    # a COMPLETE flank pins the far end, and reporting that is CORRECT
    flank = BI.fit_oriented_box(
        box_surface(sides=("-x", "+y"), top=False, **truth))
    check("two complete flanks recover the extents",
          near(flank.l, 0.50, 0.03) and near(flank.w, 0.30, 0.03),
          f"{flank.l:.3f} x {flank.w:.3f}")
    check("and the yaw, which MIN-AREA got 31 deg wrong",
          min(abs(BI._wrap(flank.yaw)), abs(abs(BI._wrap(flank.yaw))
                                            - math.pi / 2)) < math.radians(3),
          f"{math.degrees(flank.yaw):.1f} deg")

    # ONE face gives no depth at all. That is degenerate, not merely partial.
    one = BI.fit_oriented_box(box_surface(sides=("-x",), top=False, **truth))
    check("a single face collapses to a plane", min(one.l, one.w) < 0.05,
          f"{one.l:.3f} x {one.w:.3f}")
    check("and it is flagged DEGENERATE", one.degenerate)

    # the real partial case: the surface is CUT by the frustum
    cut = BI.fit_oriented_box(
        box_surface(sides=("-x", "+y"), top=False, clip_x=0.0, **truth))
    check("a clipped view UNDER-sizes the box",
          cut.l < truth["l"] - 0.05,
          f"l {cut.l:.3f} against a true {truth['l']}")

    # ...and the fit CANNOT tell that cut from a real edge, which is the
    # honest limit. The caller supplies the truth it does know.
    check("the fit does not detect the clip by itself",
          "+x" in cut.observed,
          "if this ever fails the fit got BETTER; re-read the docstring")

    marked = cut.with_observed(("-x", "+y"))
    check("with_observed lets the caller correct it",
          set(marked.observed) == {"-x", "+y"}, str(marked.observed))

    world = open_room()
    v, _ = BI.plan_inspection(marked, world, (0.0, 0.0))
    seen = next(x for x in v if x.face.name == "-x")
    unseen = next(x for x in v if x.face.name == "+x")
    check("an observed face's verdict is not provisional",
          seen.ok and not seen.provisional, seen.reason)
    check("an UNOBSERVED face's verdict IS provisional",
          unseen.ok and unseen.provisional, unseen.reason)

    # measure along the FACE NORMAL, not along world x. A clipped box fits
    # nearly square, so which axis the fit calls "+x" is arbitrary and can
    # land 90 deg round - the first version of this check measured the wrong
    # axis and read both distances as identical.
    def face_gap(v):
        fx, fy, _ = v.face.centre
        return math.hypot(v.standoff_xy[0] - fx, v.standoff_xy[1] - fy)

    base = BI.InspectSpec().standoff_m + BI.SENSOR_FORWARD_OFFSET_M
    check("an observed face stands off by exactly the nominal",
          near(face_gap(seen), base, 1e-6), f"{face_gap(seen):.4f}")
    check("the provisional standoff is pushed further out, by the declared "
          "amount",
          near(face_gap(unseen) - face_gap(seen), BI.UNOBSERVED_INFLATE_M,
               1e-6),
          f"{face_gap(seen):.3f} vs {face_gap(unseen):.3f}")

    # a degenerate box makes EVERY verdict provisional, not just one face
    vd, _ = BI.plan_inspection(one, world, (0.0, 0.0))
    check("every verdict from a degenerate box is provisional",
          all(x.provisional for x in vd if x.ok),
          BI.summarise(one, vd))
    check("summarise says the fit is degenerate",
          "DEGENERATE" in BI.summarise(one, vd))


def group10_mirrors():
    print("\n[10] the mirrored constants still match their sources")
    from tank_api import RuntimeConfig
    import sensor_fan as FAN
    rc = RuntimeConfig()
    check("STOP_DISTANCE_M matches RuntimeConfig",
          near(BI.STOP_DISTANCE_M, rc.stop_distance), f"{rc.stop_distance}")
    check("ARRIVAL_RADIUS_M matches RuntimeConfig",
          near(BI.ARRIVAL_RADIUS_M, rc.arrival_radius), f"{rc.arrival_radius}")
    check("SENSOR_FORWARD_OFFSET_M matches sensor_fan",
          near(BI.SENSOR_FORWARD_OFFSET_M, FAN.SENSOR_FORWARD_OFFSET_M))

    import cloud_map
    check("CLOUD_VOXEL_M matches cloud_map", near(BI.CLOUD_VOXEL_M,
                                                  cloud_map.VOXEL_M))
    try:
        sys.path.insert(0, os.path.join(ROOT, "sim"))
        import tank_spec_sim as S
        check("SWEPT_RADIUS_M matches tank_spec_sim",
              near(BI.SWEPT_RADIUS_M, S.SWEPT_RADIUS_M, 1e-4),
              f"{S.SWEPT_RADIUS_M}")
    except Exception as e:                                  # noqa: BLE001
        check("SWEPT_RADIUS_M matches tank_spec_sim", False, repr(e))

    # the standoff must actually clear the safety veto, or the tank arrives
    # already inside it and pivots forever (CLAUDE.md 22.12)
    sp = BI.InspectSpec()
    check("the standoff clears stop_distance with margin",
          sp.standoff_m >= BI.STOP_DISTANCE_M + 0.2,
          f"{sp.standoff_m}")
    check("and it is inside the 10 cm code's decode range",
          sp.standoff_m < BI.CodeSpec().decode_max_m,
          f"{sp.standoff_m} vs {BI.CodeSpec().decode_max_m:.3f}")


def main():
    print("=" * 70)
    print("box_inspect - faces, reachability, and the tour")
    print("=" * 70)
    for g in (group1_fit, group2_faces, group3_geometry, group4_reasons,
              group5_occlusion, group6_tour, group7_one_field, group8_no_map,
              group9_partial_view, group10_mirrors):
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
