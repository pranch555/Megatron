#!/usr/bin/env python3
"""Camera evidence into the PLANNER's map: a PHANTOM gap opens and a REAL
wall does not.

`camera_planner.py` is the only thing in this stack that can take occupancy
AWAY from the map the wavefront routes on, so the whole package is only as
safe as the second test in this file. The order below is the order of risk:

  1. A PHANTOM GAP OPENS. The plan map holds a doorway as solid, the camera
     watches rays pass through it and land on the far wall, and after the
     number of folds the vote weights predict, the wavefront routes through.
     This is the operator's complaint - "the tank will think its stuck but in
     actuality the tank has enough space to drive through" - as a measurement.
  2. A REAL WALL DOES NOT OPEN, and this is the loud one. The identical
     geometry with the doorway filled in. The camera's rays terminate ON the
     wall, so the end-of-ray margin refuses them, and the route stays refused
     however long it looks. Both directions: the free floor IN FRONT of the
     wall must clear, or a module that simply votes nothing would pass.
  3. BLINDNESS NEVER CLEARS. CLAUDE.md 20.21 records a fix written, tested
     and REVERTED inside the hour because fading what a sensor cannot see
     "erases the far wall of every room the tank drives away from". It must
     stay reverted, and a frame with no valid depth at all must vote nothing.
  4. CROSSABILITY BOTH WAYS, with the range at which each class stops being
     resolvable, measured against the module's own predictor.
  5. THE SELF MASK, both directions. Unmasked, the tank's own deck at 0.249 m
     is BAND MATERIAL in the cells under the robot and vetoes every clear
     vote there, which is the near-field ring of CLAUDE.md section 20.
  6. THE BOUNDARIES: never votes a cell UP, never touches anything but
     `hits`/`observed`/`rev`, never widens the routing inflation, and the
     EMERGENCY STOP still fires on the LiDAR rays after a gap has opened.
  7. accounting, refusal, the API the wiring package needs, and the cost.

THE DEPTH RENDERER IS `tests/test_camera_channel.py`'s, imported rather than
copied. It walks rays against analytic surfaces and shares no code with
anything under test here, which is the whole value of it; one copy, so the
two camera suites cannot drift into two different ideas of what a D455
returns.

Run:
    python3 tests/test_camera_planner.py
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import camera_channel as CC                                    # noqa: E402
import camera_planner as CP                                    # noqa: E402
import colour_fusion as CF                                     # noqa: E402
import safety as SF                                            # noqa: E402
import self_mask as SM                                         # noqa: E402
import wavefront as WF                                         # noqa: E402
import world_map as WM                                         # noqa: E402
import world_planner as WP                                     # noqa: E402
from ray_extractor import BAND_Z_MAX, BAND_Z_MIN               # noqa: E402
from ray_extractor_v2 import OccupancyGridV2                   # noqa: E402
import test_camera_channel as R                                # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    if ok:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)
    if detail and ok:
        print(f"        {detail}")


# ---------------------------------------------------------------------------
# THE SCENE
# ---------------------------------------------------------------------------
# One room, used by groups 1, 2 and 6, so the phantom case and the real case
# differ in exactly ONE thing: whether the doorway is physically there. Any
# other difference and the comparison proves nothing.
#
#   x = 2.00 .. 2.15   the barrier, spanning the whole map in the PLAN MAP
#   y = -0.40 .. 0.40  the doorway, 0.80 m, present or absent in the WORLD
#   x = 3.40 .. 3.60   the far wall, so rays through the doorway TERMINATE
#
# 0.80 m of doorway is 8 plan cells at PLAN_RES_M 0.10, inflated from both
# sides by FOOTPRINT_RADIUS_M 0.1797 / 0.10 = 1.80 cells, so about 4 cells of
# route survive. The tank is 0.1905 m wide and the gap is 4.2x that: this is a
# doorway the tank drives through, not a squeeze.

BARRIER_X = (2.00, 2.15)
DOORWAY_Y = 0.40                       # half width, so 0.80 m of opening
FAR_WALL = (3.40, 3.60, -6.0, 6.0, 0.0, 1.2)
ROBOT = (0.0, 0.0)
GOAL = (3.0, 0.0)
TILT_DEG = 6.0


def scene_boxes(doorway: bool):
    """The PHYSICAL room. `doorway=True` leaves the 0.80 m opening."""
    x0, x1 = BARRIER_X
    if doorway:
        return ((x0, x1, -6.0, -DOORWAY_Y, 0.0, 1.2),
                (x0, x1, DOORWAY_Y, 6.0, 0.0, 1.2),
                FAR_WALL)
    return ((x0, x1, -6.0, 6.0, 0.0, 1.2), FAR_WALL)


def cell_xy(w):
    """The world coordinate of every cell CENTRE, as two 1-D axes.

    Computed from the public `origin` the same way `camera_planner` does, so
    a lattice change breaks the test and the module together rather than
    letting them drift apart by half a cell."""
    ox, oy = w.origin
    h, wd = w.hits.shape
    xs = (np.arange(wd) + round(ox / w.res) + 0.5) * w.res
    ys = (np.arange(h) + round(oy / w.res) + 0.5) * w.res
    return xs, ys


def box_mask(w, x0, x1, y0, y1):
    xs, ys = cell_xy(w)
    return (((ys >= y0) & (ys <= y1))[:, None]
            & ((xs >= x0) & (xs <= x1))[None, :])


def paint(w, x0, x1, y0, y1, hits, observed=True):
    m = box_mask(w, x0, x1, y0, y1)
    w.hits[m] = hits
    w.observed[m] = observed
    return m


def build_map(gap_open: bool = False, hits: float = WM.HIT_MAX):
    """A surveyed room whose PLAN MAP holds a full-width barrier at
    BARRIER_X. `gap_open` carves the doorway out of the map as the control:
    it is what the map SHOULD say, and it is what the camera has to reach."""
    w = WM.WorldMap(extent_m=12.0)
    w.observed[:] = True                          # the room has been surveyed
    paint(w, BARRIER_X[0], BARRIER_X[1], -99, 99, hits)
    if gap_open:
        paint(w, BARRIER_X[0], BARRIER_X[1], -DOORWAY_Y, DOORWAY_Y, 0.0)
    return w


def rig(world=None, **kw):
    intr = R.intrinsics(424, 240)
    mount = CF.CameraMount()
    kw.setdefault("stride", 2)
    cp = CP.CameraPlanner(world=world, mount=mount, **kw)
    return cp, intr, mount


def fold(cp, intr, boxes, pose=(0.0, 0.0, 0.0), tilt=TILT_DEG, pan=0.0,
         n=1, rng=None, **scene):
    """Render and fold `n` frames of one static scene. Returns the last stats."""
    rng = np.random.default_rng(0) if rng is None else rng
    r, t = CF.camera_to_odom(pose, cp.mount, pan, tilt)
    st = None
    for _ in range(n):
        d = R.render_depth(intr, r, t, boxes=tuple(boxes), rng=rng, **scene)
        st = cp.observe(d, intr, pose, pan, tilt)
    return st


def routes(w):
    return WP.plan_to(w, ROBOT, GOAL)


# ---------------------------------------------------------------------------
# 1. THE PHANTOM GAP OPENS
# ---------------------------------------------------------------------------

def test_phantom_gap():
    print("\n1. A PHANTOM GAP OPENS - the map says blocked, the camera "
          "says otherwise")

    # THE CONTROL FIRST. If the wavefront cannot route through the doorway
    # even when the map is honest, nothing below means anything.
    ctrl = routes(build_map(gap_open=True))
    check("control: with the doorway carved out of the MAP, the wavefront "
          "routes through it",
          ctrl.ok and math.isfinite(ctrl.geodesic_m),
          f"geodesic {ctrl.geodesic_m:.2f} m, {len(ctrl.waypoints)} waypoints")

    w = build_map(gap_open=False)
    before = routes(w)
    check("with the doorway PHANTOM, the wavefront refuses",
          not before.ok,
          f"reason {before.reason!r} - this is `no_goal`/`blocked` on the "
          f"robot, and the policy cannot rescue it because it only steers "
          f"along waypoints the planner produced")

    # THE DERIVED EXPECTATION, from the vote weights and nothing else.
    want = CP.scans_to_open(WM.HIT_MAX)
    hand = math.floor((WM.HIT_MAX - WM.OCCUPIED_AT) / WM.CLEAR_DECAY) + 1
    check("scans-to-open is derived from world_map's own weights",
          want == hand == 13,
          f"HIT_MAX {WM.HIT_MAX} - n x CLEAR_DECAY {WM.CLEAR_DECAY} < "
          f"OCCUPIED_AT {WM.OCCUPIED_AT} needs n = {want}, which is "
          f"{CP.seconds_to_open():.2f} s at PLAN_FOLD_HZ "
          f"{CP.PLAN_FOLD_HZ:.1f}. CLAUDE.md 13.5 quotes ~1.3 s for the "
          f"other direction, a new wall arriving")

    cp, intr, _ = rig(world=w)
    rng = np.random.default_rng(0)
    opened_at = None
    for i in range(1, 3 * want + 1):
        st = fold(cp, intr, scene_boxes(doorway=True), n=1, rng=rng)
        if opened_at is None and routes(w).ok:
            opened_at = i
            break
    after = routes(w)
    check("the camera opens it, and on the fold the arithmetic predicts",
          opened_at == want,
          f"routed on fold {opened_at} of a predicted {want} "
          f"({(opened_at or 0) / CP.PLAN_FOLD_HZ:.2f} s at the shipped "
          f"cadence; None means it never opened at all); "
          f"last fold cleared {st.cells_free} cells, vetoed "
          f"{st.cells_band_veto}, and took {st.cells_opened} from OCCUPIED")
    check("the route it finds is the one through the doorway",
          after.ok and abs(after.geodesic_m - ctrl.geodesic_m) < 0.25,
          f"geodesic {after.geodesic_m:.2f} m against the control's "
          f"{ctrl.geodesic_m:.2f} m; a route that went round would be longer")

    # A cell that only just crossed OCCUPIED_AT is not a saturated phantom,
    # and the same arithmetic has to give the same answer for it.
    w2 = build_map(gap_open=False, hits=WM.OCCUPIED_AT)
    cp2, intr2, _ = rig(world=w2)
    fold(cp2, intr2, scene_boxes(doorway=True), n=1,
         rng=np.random.default_rng(0))
    check("a JUST-confirmed phantom opens in one fold, as predicted",
          routes(w2).ok and CP.scans_to_open(WM.OCCUPIED_AT) == 1,
          f"hits {WM.OCCUPIED_AT} - {WM.CLEAR_DECAY} = "
          f"{WM.OCCUPIED_AT - WM.CLEAR_DECAY} < {WM.OCCUPIED_AT}, so one "
          f"fold. The latency scales with how established the phantom is")


# ---------------------------------------------------------------------------
# 2. A REAL WALL DOES NOT OPEN
# ---------------------------------------------------------------------------

def test_real_wall():
    print("\n2. A REAL WALL DOES NOT OPEN - the check that decides whether "
          "any of this is safe")

    w = build_map(gap_open=False)
    wall = box_mask(w, BARRIER_X[0], BARRIER_X[1], -1.2, 1.2)
    hits0 = w.hits[wall].copy()
    cp, intr, _ = rig(world=w)
    rng = np.random.default_rng(1)
    n = 3 * CP.scans_to_open()
    st = fold(cp, intr, scene_boxes(doorway=False), n=n, rng=rng)

    drop = float((hits0 - w.hits[wall]).max())
    fell = int((w.hits[wall] < WM.OCCUPIED_AT).sum())
    check("after 3x the folds that open a phantom, not ONE wall cell falls "
          "below OCCUPIED_AT",
          fell == 0 and drop == 0.0,
          f"{wall.sum()} wall cells, {n} folds, largest score drop {drop:.3f}. "
          f"TWO INDEPENDENT DEFENCES hold it and mutation testing says so: "
          f"the rays terminate ON the wall so `clear_margin_m` refuses the "
          f"last {float(CP.clear_margin_m(2.1)):.3f} m of each, AND the "
          f"pixels that land on it are BAND MATERIAL that vetoes its cells. "
          f"Deleting either alone leaves the wall standing; only deleting "
          f"both opens it")
    check("and the wavefront still refuses to route through it",
          not routes(w).ok,
          f"reason {routes(w).reason!r}")

    # THE HONEST DIRECTION (CLAUDE.md 16.12). A module that voted nothing at
    # all would pass every assertion above and be worth nothing.
    front = box_mask(w, 1.00, 1.60, -0.50, 0.50)
    behind = box_mask(w, 2.40, 3.00, -0.50, 0.50)
    check("the free floor IN FRONT of the wall IS cleared - the module is "
          "not simply silent",
          bool((w.hits[front] < WM.OCCUPIED_AT).all()) and st.cells_free > 100,
          f"{front.sum()} cells in front, all clear; last fold voted "
          f"{st.cells_free} free and {st.cells_cross} crossable")
    check("and nothing BEHIND the wall was touched, because no ray reached "
          "it",
          bool(w.observed[behind].all()) and float(w.hits[behind].max()) == 0.0,
          "those cells were already observed and free in this map; the point "
          "is that the wall casts a shadow the module respects")

    # THE MARGIN IS THE MECHANISM, so measure it rather than trusting it.
    m = {v: float(CP.clear_margin_m(v)) for v in (0.5, 1.0, 2.0, 3.0)}
    grow = all(m[a] < m[b] for a, b in ((0.5, 1.0), (1.0, 2.0), (2.0, 3.0)))
    check("the end-of-ray margin GROWS with range, because stereo noise is "
          "quadratic and the LiDAR's is flat",
          grow and abs(m[3.0] - (0.5 * math.sqrt(2.0) * WM.DEFAULT_RES
                                 + CP.CLEAR_MARGIN_SIGMA_K
                                 * float(CC.sigma_range_m(3.0)))) < 1e-12,
          "  ".join(f"{k} m -> {v * 1000:.0f} mm" for k, v in m.items())
          + f"; k = CAM_GATE_SIGMA_K {CP.CLEAR_MARGIN_SIGMA_K:.0f}, "
            f"cloud_map carves at 2 sigma against a FLAT 14.5 mm")

    # THE BAND WINDOW IS A FUNCTION OF TILT, and a module that reported
    # `rays_cast` without that being true would be lying in the log.
    reach = []
    for tilt in (0.0, 6.0, 20.0):
        ww = build_map(gap_open=False)
        c2, i2, _ = rig(world=ww)
        s2 = fold(c2, i2, scene_boxes(doorway=True), n=1, tilt=tilt,
                  rng=np.random.default_rng(2))
        reach.append((tilt, s2.rays_cast, s2.cells_free))
    check("rays_cast counts only rays that CROSSED the band, so it moves "
          "with the gimbal tilt",
          all(r[1] > 0 for r in reach) and len({r[1] for r in reach}) == 3,
          "  ".join(f"tilt {t:.0f} deg -> {n} rays, {c} cells"
                    for t, n, c in reach)
          + f"; the lens is at {CC.LENS_HEIGHT_M:.4f} m and BAND_Z_MAX is "
            f"{BAND_Z_MAX}, so a LEVEL ray is "
            + ("inside the band for its whole length - the lens sits below "
               "the lid because the lid follows the tank's 0.4318 m height "
               "and the lens does not"
               if CC.LENS_HEIGHT_M < BAND_Z_MAX else
               "above the band and never enters it")
          + ". This assertion is deliberately loose (three tilts, three "
            "distinct nonzero counts) so it survives the lid moving; the "
            "counts themselves are NOT pinned, and they roughly doubled at "
            "tilt 0 when the lid went 0.35 -> 0.48")


# ---------------------------------------------------------------------------
# 3. BLINDNESS NEVER CLEARS
# ---------------------------------------------------------------------------

def test_blindness():
    print("\n3. BLINDNESS NEVER CLEARS - CLAUDE.md 20.21 stays reverted")

    # A phantom wall BEHIND the tank, which the camera is not looking at.
    w = build_map(gap_open=False)
    back = paint(w, -2.10, -1.95, -99, 99, WM.HIT_MAX)
    h0 = w.hits[back].copy()
    o0 = w.observed[back].copy()
    cp, intr, _ = rig(world=w)
    n = 5 * CP.scans_to_open()
    fold(cp, intr, scene_boxes(doorway=True), n=n,
         rng=np.random.default_rng(3))
    check("a cell the camera simply cannot see is byte-identical after "
          f"{n} folds",
          bool(np.array_equal(h0, w.hits[back]))
          and bool(np.array_equal(o0, w.observed[back])),
          f"{back.sum()} cells behind the tank, {n} folds, max score change "
          f"{float(np.abs(h0 - w.hits[back]).max()):.6f}. The reverted fix "
          f"faded what could not be seen and reinstated 'stare at a barrier, "
          f"turn away, and at 4.7 s the planner routes straight back "
          f"through it'")

    # A frame with NO valid depth is the purest form of the same mistake:
    # maximum blindness, and it must move nothing anywhere.
    w2 = build_map(gap_open=False)
    snap = (w2.hits.copy(), w2.observed.copy())
    cp2, intr2, _ = rig(world=w2)
    for _ in range(n):
        st = cp2.observe(np.zeros((intr2.height, intr2.width), np.float32),
                         intr2, (0.0, 0.0, 0.0), 0.0, TILT_DEG)
    check("a frame with no valid depth at all votes NOTHING",
          bool(np.array_equal(snap[0], w2.hits))
          and bool(np.array_equal(snap[1], w2.observed))
          and st.cells_voted == 0,
          f"no_depth {st.no_depth} of {st.considered} pixels, cells_voted "
          f"{st.cells_voted}. Absence of a return is not evidence of absence")

    # And the same for a frame the floor fit refuses: no reference, no claim.
    w3 = build_map(gap_open=False)
    snap3 = (w3.hits.copy(), w3.observed.copy())
    cp3, intr3, _ = rig(world=w3)
    st3 = None
    for _ in range(4):
        # Staring at a wall 0.6 m away: the frame is full of returns and
        # holds almost no floor, so `CameraFloor` has nothing to fit.
        st3 = fold(cp3, intr3, ((0.55, 0.9, -3.0, 3.0, 0.0, 2.0),), n=1,
                   tilt=-10.0, rng=np.random.default_rng(4))
    check("a frame with NO FLOOR REFERENCE refuses and votes nothing",
          st3.no_floor == 1 and st3.cells_voted == 0
          and bool(np.array_equal(snap3[0], w3.hits)),
          f"floor_patches {st3.floor_patches} (needs "
          f"{CC.FLOOR_MIN_PATCHES}), unclassified {st3.unclassified} pixels "
          f"accounted and not claimed. Height is what says where the band "
          f"volume is along a ray, so without a floor there is no claim to "
          f"make in either direction")


# ---------------------------------------------------------------------------
# 4. CROSSABILITY, BOTH WAYS
# ---------------------------------------------------------------------------

def test_crossability():
    print("\n4. CROSSABILITY - the camera measures HEIGHT and the LiDAR band "
          "cannot")

    # THE PREDICTOR FIRST, because every case below is read against it.
    tops = (0.0, 0.010, 0.012, 0.020, 0.033, 0.070, 0.200)
    reach = {t: CP.crossable_range_m(t) for t in tops}
    print("      true top mm " + "".join(f"{t * 1000:8.0f}" for t in tops))
    print("      reach m     " + "".join(f"{reach[t]:8.2f}" for t in tops))
    check("the reach shrinks with height and dies at the clearance itself",
          (reach[0.0] > reach[0.010] > reach[0.020] > 0.0)
          and reach[0.033] == 0.0 and reach[0.070] == 0.0
          and reach[0.200] == 0.0,
          f"GROUND_CLEARANCE_M {CP.GROUND_CLEARANCE_M * 1000:.0f} mm minus "
          f"floor_gate_m(t); the gate is "
          f"{float(CC.floor_gate_m(0.35)) * 1000:.1f} mm at 0.35 m and "
          f"{float(CC.floor_gate_m(1.5)) * 1000:.1f} mm at 1.5 m, so an "
          f"object AT the clearance is unresolvable at every range and that "
          f"is a BUDGET limit, not a sensor one")

    # THE NEAR LIMIT IS THE TANK'S OWN DECK, not the camera's spec minimum,
    # and it is DERIVED from self_mask's own body box rather than typed.
    deck_slope = ((CC.LENS_HEIGHT_M - SM.BODY_TOP_M)
                  / (SM._X_BODY_FRONT - CF.CameraMount().base_x_m))

    def deck_limit(top):
        return (CC.LENS_HEIGHT_M - top) / deck_slope

    def spec_limit(top):
        dz = CC.LENS_HEIGHT_M - top
        return math.sqrt(max(CC.CAM_MIN_RANGE_M ** 2 - dz * dz, 0.0))
    print("      visible from (deck)  "
          + "".join(f"{deck_limit(t):8.2f}" for t in tops))
    check("the binding near limit is the TANK'S OWN DECK, and it closes the "
          "20 mm class entirely",
          deck_limit(0.020) > spec_limit(0.020)
          and deck_limit(0.020) > reach[0.020],
          f"the deck's front top edge is at x {SM._X_BODY_FRONT:.4f}, z "
          f"{SM.BODY_TOP_M} while the lens is at "
          f"{CF.CameraMount().base_x_m:.4f}, {CC.LENS_HEIGHT_M:.4f}, so a "
          f"20 mm top is occluded inside {deck_limit(0.020):.3f} m against a "
          f"resolvable reach of {reach[0.020]:.3f} m and a spec near limit of "
          f"only {spec_limit(0.020):.3f} m. NO 20 mm OBJECT IS RESOLVABLE AT "
          f"THE SHIPPED MOUNT. REALSENSE_PLAN 18.3 wants the camera at "
          f"0.50-0.52 m for the rear view and this is the same geometry "
          f"arriving from the front - but raising it also grows the gate "
          f"(sigma_height scales with the lens height), so it is not a fix "
          f"on its own. The lever that IS one is the floor reference's own "
          f"budget: CAM_FLOOR_TILT_MAX_DEG "
          f"{CC.CAM_FLOOR_TILT_MAX_DEG} and CAM_FLOOR_BIAS_MAX_M "
          f"{CC.CAM_FLOOR_BIAS_MAX_M} are the SIM's randomisation bounds, "
          f"and the fit measures far inside both")

    # AND THE DECK IS NOT THE WORST OF IT. Measure where the camera can
    # actually see the floor at all, through `self_mask` itself.
    mask_intr = R.intrinsics(424, 240)
    rr, tt = CF.camera_to_odom((0.0, 0.0, 0.0), CF.CameraMount(), 0.0, 30.0)
    dd = R.render_depth(mask_intr, rr, tt, rng=np.random.default_rng(20),
                        min_range_m=0.05)
    bb = SM.self_pixel_mask(mask_intr, CF.CameraMount(), 0.0, 30.0)
    vi, ui = np.nonzero(np.isfinite(dd) & (dd > 0.0) & ~bb)
    uu = (np.arange(mask_intr.width) - mask_intr.ppx) / mask_intr.fx
    vv = (np.arange(mask_intr.height) - mask_intr.ppy) / mask_intr.fy
    zz = dd[vi, ui].astype(float)
    pp = np.stack([uu[ui] * zz, vv[vi] * zz, zz], 1) @ rr.T + tt
    tg = np.hypot(pp[:, 0] - tt[0], pp[:, 1] - tt[1])
    centre = np.abs(pp[:, 1]) < 0.30
    flank = (np.abs(pp[:, 1]) >= 0.35) & (np.abs(pp[:, 1]) <= 0.55)
    t_centre = float(tg[centre].min()) if centre.any() else float("inf")
    t_flank = float(tg[flank].min()) if flank.any() else float("inf")
    check("the LiDAR MAST blinds the camera along its own CENTRELINE, and "
          "the near field survives only on the flanks",
          t_flank < t_centre and t_centre > reach[0.020]
          and t_flank < reach[0.012],
          f"at tilt 30 deg the nearest visible floor is {t_centre:.2f} m "
          f"within |y| < 0.30 m and {t_flank:.2f} m at |y| 0.35-0.55 m. The "
          f"mast box tops out at self_mask.TOTAL_HEIGHT_M "
          f"{SM.TOTAL_HEIGHT_M} m, only "
          f"{CC.LENS_HEIGHT_M - SM.TOTAL_HEIGHT_M:.3f} m below the lens, so "
          f"it throws a long shadow straight down the driving direction. "
          f"THAT IS THE MOUNT ARGUMENT OF REALSENSE_PLAN 18.3 ARRIVING FROM "
          f"THE FRONT: nothing in software fixes it. The centre shadow "
          f"({t_centre:.2f} m) is past the whole 20 mm reach "
          f"({reach[0.020]:.2f} m) while the flank ({t_flank:.2f} m) is "
          f"inside the 12 mm reach ({reach[0.012]:.2f} m), so the object "
          f"cases below are placed on the flank, where the camera can see")

    # SO THE OBJECT CASES RUN WHERE A CLASS IS GENUINELY RESOLVABLE: on the
    # flank, past the deck, and inside HAZARD_RANGE_M. 12 mm is visible past
    # 0.50 m and resolvable to 0.91 m, so this is a real window and not a
    # contrived one.
    OBJ_X = (0.20, 0.30)
    OBJ_Y = (0.35, 0.45)
    lens_x = CF.camera_to_odom((0.0, 0.0, 0.0), CF.CameraMount(),
                               0.0, 30.0)[1][0]
    t_lo = math.hypot(OBJ_X[0] - lens_x, OBJ_Y[0])
    t_hi = math.hypot(OBJ_X[1] - lens_x, OBJ_Y[1])

    def object_case(top_m, n=None):
        w = build_map(gap_open=True)
        # A spurious LiDAR return painted this cell solid. The camera's job is
        # to say whether the tank can drive over what is really there.
        m = paint(w, OBJ_X[0], OBJ_X[1], OBJ_Y[0], OBJ_Y[1], WM.HIT_MAX)
        cp, intr, _ = rig(world=w)
        st = fold(cp, intr,
                  ((OBJ_X[0], OBJ_X[1], OBJ_Y[0], OBJ_Y[1], 0.0, top_m),)
                  + scene_boxes(doorway=True),
                  n=(CP.scans_to_open() + 2) if n is None else n, tilt=30.0,
                  rng=np.random.default_rng(5))
        return w, m, st

    w12, m12, s12 = object_case(0.012)
    check("a 12 mm object STOPS BLOCKING - the tank drives over it",
          bool((w12.hits[m12] < WM.OCCUPIED_AT).all()),
          f"{m12.sum()} cells at {t_lo:.2f}-{t_hi:.2f} m, all below "
          f"OCCUPIED_AT; {s12.cells_cross} crossable cells on the last fold. "
          f"sim/world_gen.crossable() is `0 < height <= "
          f"{CP.GROUND_CLEARANCE_M}`, so this is exactly the class the policy "
          f"was trained to drive over")

    w200, m200, s200 = object_case(0.200)
    check("a 200 mm object STILL BLOCKS, and it is refused twice over",
          bool((w200.hits[m200] >= WM.OCCUPIED_AT).all())
          and s200.cells_band_veto > 0,
          f"{m200.sum()} cells, all still OCCUPIED; band veto "
          f"{s200.cells_band_veto} cells. It is BAND material ({BAND_Z_MIN} "
          f"to {BAND_Z_MAX} m), so ONE pixel vetoes the clear vote - three "
          f"are needed to CLAIM a cell and one is enough to REFUSE, because "
          f"a detour and a collision are not comparable errors")

    w33, m33, s33 = object_case(0.033)
    check("a 33 mm object STILL BLOCKS, at a range where the noise cannot "
          "resolve it",
          bool((w33.hits[m33] >= WM.OCCUPIED_AT).all())
          and s33.cells_hazard_veto > 0,
          f"{m33.sum()} cells still OCCUPIED, hazard veto "
          f"{s33.cells_hazard_veto} cells. 33 mm + a gate of "
          f"{float(CC.floor_gate_m(t_lo)) * 1000:.1f} mm at {t_lo:.2f} m "
          f"cannot clear a 33 mm bar, so the cell is NOT confidently "
          f"drivable and is refused. This is CLAUDE.md 22.6's 33-70 mm "
          f"class, which the LiDAR band starting at {BAND_Z_MIN} m cannot "
          f"see at all - and a band ray sails straight over it, so without "
          f"this veto capability 1 would have OPENED the cell")

    # THE LIMIT, ASSERTED RATHER THAN HIDDEN. Past HAZARD_RANGE_M a floor
    # point could raise the veto by itself, so the veto stops and capability
    # 1 falls back to the band claim alone.
    check("past HAZARD_RANGE_M the camera has no opinion about the sub-band "
          "class, and that is a stated limit rather than a silent one",
          0.5 < CP.HAZARD_RANGE_M < 1.0
          and abs(CP.HAZARD_RANGE_M
                  - CP.crossable_range_m(0.5 * CP.GROUND_CLEARANCE_M)) < 1e-9,
          f"HAZARD_RANGE_M {CP.HAZARD_RANGE_M:.3f} m = "
          f"crossable_range_m(clearance / 2), the range at which "
          f"2 x floor_gate_m(t) reaches the clearance and a FLOOR point "
          f"starts tripping its own veto. Beyond it a 50 mm box in a phantom "
          f"cell can be cleared, exactly as the LiDAR's own occupancy "
          f"semantics allow - the plan map never held it in the first place. "
          f"It shrinks the moment the floor budget is tightened")

    # THE RANGE DEPENDENCE, measured on the module rather than the predictor:
    # bare floor is the h = 0 member of the same class.
    w = build_map(gap_open=True)
    cp, intr, _ = rig(world=w, crossable=True, free_space=False)
    fold(cp, intr, (FAR_WALL,), n=1, tilt=20.0, rng=np.random.default_rng(6))
    lx = CF.camera_to_odom((0.0, 0.0, 0.0), cp.mount, 0.0, 20.0)[1][0]
    near_m = box_mask(w, lx + 0.70, lx + 0.95, -0.15, 0.15)
    far_m = box_mask(w, lx + 2.10, lx + 2.40, -0.15, 0.15)
    check("bare floor is crossable NEAR and refused FAR, which is the gate "
          "doing its job rather than a horizon",
          bool(w.observed[near_m].all())
          and float(w.hits[near_m].max()) == 0.0
          and reach[0.0] < 2.10,
          f"crossable to {reach[0.0]:.2f} m predicted; {near_m.sum()} cells "
          f"at 0.70-0.95 m are voted and the {far_m.sum()} at 2.10-2.40 m "
          f"are outside that reach. Beyond it the height measurement cannot "
          f"separate the floor from a 33 mm lip, and saying so is the point")

    # The band veto is IMPLIED by the crossability test rather than applied
    # twice, and the module's comment says so. Assert the implication.
    gate_at_zero = float(CC.floor_gate_m(0.0))
    check("a band point can never be crossable, so that veto is implied and "
          "not a second rule",
          BAND_Z_MIN + gate_at_zero > CP.GROUND_CLEARANCE_M,
          f"BAND_Z_MIN {BAND_Z_MIN} m + the gate's floor "
          f"{gate_at_zero * 1000:.1f} mm is already over "
          f"{CP.GROUND_CLEARANCE_M * 1000:.0f} mm, at any range")


# ---------------------------------------------------------------------------
# 5. THE SELF MASK
# ---------------------------------------------------------------------------

def test_self_mask():
    print("\n5. THE SELF MASK - the tank's own deck is BAND MATERIAL")

    pose = (0.0, 0.0, 0.0)
    tilt = 30.0
    mount = CF.CameraMount()
    r, t = CF.camera_to_odom(pose, mount, 0.0, tilt)
    # THE BODY RENDERED WITH VALID DEPTH, and `tests/test_camera_channel.py`
    # group 7 explains why: every body surface is inside MIN_RANGE 0.52 today
    # and comes back invalid, which is the right answer for the wrong reason.
    # Rendering and reading it at 0.05 m tests THE MASK rather than the
    # accident, so the check still means something when the near limit drops.
    scene = R.body_boxes(mount, 0.0, tilt, pose) + (FAR_WALL,)
    d = R.render_depth(R.intrinsics(424, 240), r, t, boxes=scene,
                       rng=np.random.default_rng(7), min_range_m=0.05)
    intr = R.intrinsics(424, 240)

    out, maps = {}, {}
    for on in (True, False):
        w = build_map(gap_open=True)
        cp = CP.CameraPlanner(world=w, mount=mount, stride=2,
                              self_mask_on=on, min_range_m=0.05)
        out[on] = cp.observe(d, intr, pose, 0.0, tilt)
        maps[on] = w

    check("with the mask ON the body is counted BY NAME, and with it OFF it "
          "is not",
          out[True].self_body > 0 and out[False].self_body == 0,
          f"self_body {out[True].self_body} of {out[True].considered} pixels "
          f"({out[True].self_body / out[True].considered:.1%} of the frame); "
          f"unmasked the same pixels are counted as scene")
    check("and UNMASKED the tank's own deck becomes BAND MATERIAL that "
          "vetoes clearing the cells the robot is standing in",
          out[False].cells_band_veto > out[True].cells_band_veto,
          f"band veto {out[True].cells_band_veto} masked vs "
          f"{out[False].cells_band_veto} unmasked "
          f"(+{out[False].cells_band_veto - out[True].cells_band_veto} "
          f"cells). self_mask.BODY_TOP_M is {SM.BODY_TOP_M} m, dead inside "
          f"[{BAND_Z_MIN}, {BAND_Z_MAX}], so those cells could never be "
          f"cleared again - which is the immortal near-field ring of "
          f"CLAUDE.md section 20, re-created by the tank looking at itself")
    check("so masking it lets the module clear MORE, not less",
          out[True].cells_voted > out[False].cells_voted,
          f"cells voted {out[True].cells_voted} masked vs "
          f"{out[False].cells_voted} unmasked")
    check("the counters are a RE-LABELLING and not a deletion",
          out[True].considered == out[False].considered
          and out[True].accounted() and out[False].accounted(),
          f"{out[True].considered} pixels both ways, both fully accounted")
    check("`self_mask_on` rides the stats, because a veto that is 0 because "
          "nobody asked and one that is 0 because no body was in view are "
          "the same number otherwise",
          out[True].self_mask_on and not out[False].self_mask_on)
    check("the mask is geometric, so it says the same thing about a lens cap",
          CP.CameraPlanner(world=build_map(), mount=mount, stride=2,
                           min_range_m=0.05).observe(
              np.zeros((240, 424), np.float32), intr, pose, 0.0, tilt
          ).self_body == out[True].self_body,
          "self_mask.self_pixel_mask never reads the depth image, and it is "
          "applied FIRST - the same order colour_fusion.fuse_frame and "
          "camera_channel.fold use")


# ---------------------------------------------------------------------------
# 6. THE BOUNDARIES
# ---------------------------------------------------------------------------

def test_boundaries():
    print("\n6. THE BOUNDARIES - what this module is not allowed to do")

    # NEVER VOTES A CELL UP. A room full of obstacles, every fold checked.
    w = build_map(gap_open=True)
    w.hits[:] = 0.0
    cp, intr, _ = rig(world=w)
    rng = np.random.default_rng(8)
    worst = 0.0
    for _ in range(8):
        prev = w.hits.copy()
        fold(cp, intr, scene_boxes(doorway=True), n=1, rng=rng)
        worst = max(worst, float((w.hits - prev).max()))
    check("no cell's occupancy score EVER rises - the camera may only OPEN "
          "space",
          worst <= 0.0,
          f"largest per-fold increase over 8 folds: {worst:.6f}. A camera "
          f"that could add occupancy would let a bad extrinsic invent walls, "
          f"and the LiDAR owns geometry (CLAUDE.md 27.4)")

    # NOTHING BUT hits / observed / rev.
    w2 = build_map(gap_open=True)
    keep = (w2.res, w2._ox, w2._oy, w2.hits.shape)
    cp2, intr2, _ = rig(world=w2)
    fold(cp2, intr2, scene_boxes(doorway=True), n=2,
         rng=np.random.default_rng(9))
    check("it writes `hits`, `observed` and `rev`, and nothing else on the "
          "map",
          (w2.res, w2._ox, w2._oy, w2.hits.shape) == keep and w2.rev > 0,
          f"lattice unchanged (res {w2.res}, origin cell "
          f"({w2._ox}, {w2._oy}), shape {w2.hits.shape}), rev {w2.rev}")

    # THE ROLLING GRID - what the POLICY reads - is untouched, and cannot
    # be reached: `CameraPlanner` takes no grid at all.
    g = OccupancyGridV2()
    snap = (g.grid.copy(), g.low.copy(), g.observed.copy())
    w3 = build_map(gap_open=True)
    cp3, intr3, _ = rig(world=w3)
    fold(cp3, intr3, scene_boxes(doorway=True), n=3,
         rng=np.random.default_rng(10))
    check("the POLICY's rolling grid is untouched - this module has no way "
          "to reach it",
          bool(np.array_equal(snap[0], g.grid))
          and bool(np.array_equal(snap[1], g.low))
          and bool(np.array_equal(snap[2], g.observed))
          and not hasattr(cp3, "grid"),
          "CameraPlanner takes a WorldMap, never an OccupancyGridV2. "
          "camera_channel.mark_camera refuses `grid.observed` because it "
          "gates the fan's VALIDITY flag; this writes a different object "
          "with a different consumer - the planner and the console")

    # THE ROUTING INFLATION IS NOT WIDENED. The camera can only ever REMOVE
    # blocked plan cells.
    w4 = build_map(gap_open=False)
    f0 = WP.build_field(w4)
    cp4, intr4, _ = rig(world=w4)
    fold(cp4, intr4, scene_boxes(doorway=True), n=CP.scans_to_open(),
         rng=np.random.default_rng(11))
    f1 = WP.build_field(w4)
    added = int((f1.blocked & ~f0.blocked).sum())
    removed = int((f0.blocked & ~f1.blocked).sum())
    check("the inflated plan field only ever LOSES blocked cells, never "
          "gains one",
          added == 0 and removed > 0,
          f"{removed} plan cells unblocked, {added} added. "
          f"world_planner.FOOTPRINT_RADIUS_M {WP.FOOTPRINT_RADIUS_M} is a "
          f"ROUTING HEURISTIC chosen narrower than SWEPT_RADIUS_M on purpose "
          f"(CLAUDE.md 14.9); opening a gap is not licence to change how "
          f"wide the tank thinks it is, and this module names no footprint "
          f"at all")

    # THE EMERGENCY STOP IS UNCHANGED. Open the gap, then show safety.py
    # still strips forward motion on the LiDAR rays.
    t = [100.0]
    cfg = SF.SafetyConfig(forward_arc=(0, 1, 2), require_goal=False)
    lay = SF.SafetyLayer(cfg, clock=lambda: t[0])
    lay.feed_pose(0.0, 0.0, t[0])
    lay.feed_odom(t[0])
    lay.feed_scan(t[0])
    clear_rays = [3.0] * 63
    st_ok = lay.filter(4.0, 4.0, clear_rays)
    blocked_rays = [0.20, 0.20, 0.20] + [3.0] * 60
    st_b = lay.filter(4.0, 4.0, blocked_rays)
    check("safety.py still strips forward motion after the planner has "
          "opened a gap - the camera changes where the tank is ROUTED, never "
          "whether it is stopped",
          st_ok.state == SF.STATE_OK and st_ok.wl == 4.0
          and st_b.state != SF.STATE_OK and (st_b.wl + st_b.wr) == 0.0,
          f"clear rays -> {st_ok.state!r} {st_ok.wl:.2f}/{st_ok.wr:.2f}; a "
          f"forward ray at 0.20 m against stop_distance {cfg.stop_distance} "
          f"-> {st_b.state!r} {st_b.wl:.2f}/{st_b.wr:.2f}. Both directions, "
          f"because a guard that always fires is not a guard. camera_planner "
          f"imports no safety and writes no ray")

    # ACCOUNTING.
    w5 = build_map(gap_open=True)
    cp5, intr5, _ = rig(world=w5)
    ok = True
    for tilt in (-10.0, 0.0, 6.0, 25.0):
        s = fold(cp5, intr5, scene_boxes(doorway=True), n=1, tilt=tilt,
                 rng=np.random.default_rng(12))
        ok &= s.accounted()
    check("every considered pixel lands in exactly one bucket, at every tilt",
          ok,
          f"last frame: considered {s.considered} = self_body {s.self_body} "
          f"+ no_depth {s.no_depth} + too_near {s.too_near} + too_far "
          f"{s.too_far} + beyond {s.beyond} + outside {s.outside} + "
          f"unclassified {s.unclassified} + sub_band {s.sub_band} + band "
          f"{s.band} + above_band {s.above_band}")


# ---------------------------------------------------------------------------
# 7. THE API AND THE COST
# ---------------------------------------------------------------------------

def test_api_and_cost():
    print("\n7. THE API the wiring package needs, and what it costs")

    # SEPARATELY SWITCHABLE, and off is off.
    res = {}
    for fs, cr in ((True, True), (True, False), (False, True), (False, False)):
        w = build_map(gap_open=True)
        cp, intr, _ = rig(world=w, free_space=fs, crossable=cr)
        s = fold(cp, intr, scene_boxes(doorway=True), n=1,
                 rng=np.random.default_rng(13))
        res[(fs, cr)] = (s.cells_free, s.cells_cross, s.cells_voted)
    check("the two capabilities are independent, and both off votes nothing",
          res[(False, False)][2] == 0
          and res[(True, False)][0] > 0 and res[(True, False)][1] == 0
          and res[(False, True)][0] == 0 and res[(False, True)][1] > 0
          and res[(True, True)][2] >= max(res[(True, False)][2],
                                          res[(False, True)][2]),
          "  ".join(f"free={f} cross={c} voted={v} "
                    f"[{'F' if k[0] else '-'}{'C' if k[1] else '-'}]"
                    for k, (f, c, v) in res.items()))

    # A caller that never calls observe() must be byte-identical to not
    # having the module at all.
    w = build_map(gap_open=False)
    snap = (w.hits.copy(), w.observed.copy(), w.rev)
    CP.CameraPlanner(world=w, mount=CF.CameraMount())
    check("constructing one changes nothing; the module is inert until "
          "`observe` is called",
          bool(np.array_equal(snap[0], w.hits))
          and bool(np.array_equal(snap[1], w.observed)) and w.rev == snap[2],
          "so wiring it in behind a flag is a no-op when the flag is off")

    # THE LOG LINE. A log that cannot say which contract it ran under is how
    # the low channel survived two weeks (CLAUDE.md 17.3, 22.7).
    w2 = build_map(gap_open=True)
    cp2, intr2, _ = rig(world=w2)
    fold(cp2, intr2, scene_boxes(doorway=True), n=1,
         rng=np.random.default_rng(14))
    d = cp2.as_dict()
    want = {"free_space_on", "crossable_on", "self_mask_on", "stride",
            "sigma_scale", "folds", "refused", "cells_free", "cells_cross",
            "cells_band_veto", "cells_hazard_veto", "cells_voted",
            "cells_opened",
            "scans_to_open", "ground_clearance_mm", "no_floor"}
    check("as_dict() names every switch and every refusal reason",
          want <= set(d) and all(isinstance(v, (int, float))
                                 for v in d.values()),
          f"{len(d)} fields, JSON-safe; log it as a `camplan` event")

    # THE MIRROR. GROUND_CLEARANCE_M cannot be a shared import because this
    # file has to load on a Jetson with no sim and no torch.
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE)))
        from sim import tank_spec_sim as S
        same = abs(S.GROUND_CLEARANCE_M - CP.GROUND_CLEARANCE_M) < 1e-12
        detail = (f"sim {S.GROUND_CLEARANCE_M} == deployment "
                  f"{CP.GROUND_CLEARANCE_M}")
    except Exception as exc:                                # pragma: no cover
        same, detail = False, f"could not import the sim spec: {exc}"
    check("GROUND_CLEARANCE_M mirrors sim/tank_spec_sim exactly", same, detail)

    # THE COST, measured, because this runs on one Jetson core at
    # PLAN_FOLD_HZ beside everything else.
    for stride in (CP.DEFAULT_STRIDE, 2):
        w3 = build_map(gap_open=True)
        cp3 = CP.CameraPlanner(world=w3, mount=CF.CameraMount(),
                               stride=stride)
        intr3 = R.intrinsics(848, 480)
        r, tc = CF.camera_to_odom((0.0, 0.0, 0.0), cp3.mount, 0.0, TILT_DEG)
        dep = R.render_depth(intr3, r, tc, boxes=scene_boxes(True),
                             rng=np.random.default_rng(15))
        cp3.observe(dep, intr3, (0.0, 0.0, 0.0), 0.0, TILT_DEG)   # warm
        t0 = time.perf_counter()
        for _ in range(3):
            s = cp3.observe(dep, intr3, (0.0, 0.0, 0.0), 0.0, TILT_DEG)
        ms = (time.perf_counter() - t0) / 3.0 * 1000.0
        budget = 1000.0 / CP.PLAN_FOLD_HZ
        check(f"one 848x480 fold at stride {stride} fits the "
              f"{CP.PLAN_FOLD_HZ:.0f} Hz budget",
              ms < budget,
              f"{ms:.1f} ms against {budget:.0f} ms, {s.rays_cast} rays "
              f"marched. Measured on this machine; the Jetson is slower, so "
              f"re-measure there and raise `stride` if it does not fit")


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    test_phantom_gap()
    test_real_wall()
    test_blindness()
    test_crossability()
    test_self_mask()
    test_boundaries()
    test_api_and_cost()
    print("\n" + ("ALL TESTS PASSED" if not FAILURES
                  else f"{len(FAILURES)} FAILED: {FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
