"""tests/test_box_mission.py - the mission loop, and the loop CLOSING.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_mission.py

Nine groups. Group 1 is the one that matters.

GROUP 1 IS THE END TO END. It renders a synthetic room containing a box of
KNOWN pose, runs a `FakeDetector` over it, turns the detection into an
`OrientedBox` with `box_goal`, plans faces with `box_inspect`, drives the
mission, and asserts that the `goto` which comes out the far end lands at the
standoff distance from the correct face of the box that was placed. Every
module in the chain is the real one; only the camera and the tank are
synthetic. That is the test that proves the loop closes, and nothing else here
does.

The rest pin the four rules `box_mission`'s header states, each in BOTH
directions per CLAUDE.md 16.12 - the honest case must pass as well as the
dishonest case failing:

    the goal is the STANDOFF          it is never the box centre
    re-fix every 1 to 2 s             and NOT more often than that
    the operator SUSPENDS             and resume is an explicit call
    a box is visited once             and a re-fix of it is not a new box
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

import box_detector as BD                                   # noqa: E402
import box_goal as BG                                       # noqa: E402
import box_inspect as BI                                    # noqa: E402
import box_mission as BM                                    # noqa: E402
import colour_fusion as CF                                  # noqa: E402
from tank_api import (MODE_AUTO, MODE_ESTOP, MODE_IDLE, MODE_MANUAL,  # noqa: E402
                      CommandQueue, Geofence)
from world_map import WorldMap                              # noqa: E402

# The synthetic room, the renderer and the scene constants live in the box_goal
# suite. Sharing them is deliberate: the end-to-end test must drive the SAME
# rendered scene the geometry suite verifies, or a defect in the renderer could
# make one of the two pass on its own terms.
from test_box_goal import (SCENE_BOX, SCENE_INTR, SCENE_POSE,  # noqa: E402
                           SCENE_TILT_DEG, bbox_of, scene_frame)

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
# helpers
# --------------------------------------------------------------------------

def open_room(half=6.0, res=0.05):
    """An observed, empty WorldMap. Built against WorldMap's real state
    (`hits` + `observed`) exactly as tests/test_box_inspect.py builds one,
    rather than against a guessed private field."""
    m = WorldMap(res=res, extent_m=4.0 * half)
    m.ensure_contains(-half, -half)
    m.ensure_contains(half, half)
    m.observed[:] = True
    m.hits[:] = 0.0
    return m


def scene_fix(pose=SCENE_POSE, tilt=SCENE_TILT_DEG):
    """THE WHOLE FRONT HALF OF THE CHAIN, run for real.

    render -> FakeDetector -> box_goal.fix_box. The FakeDetector is scripted
    with the bbox a perfect detector would produce for the rendered box, which
    is what lets this run with no weights (they are not in this repository).
    """
    depth, bgr, label, mount = scene_frame(pose=pose, tilt_down_deg=tilt)
    truth = bbox_of(label)
    det = BD.make_detector(backend="fake", script=[truth])
    got = det.detect(BD.bgr_to_rgb(bgr))
    assert len(got) == 1
    fix = BG.fix_box(got[0], depth, SCENE_INTR, pose, mount,
                     tilt_down_deg=tilt, t_node=0.0)
    return fix, det


def make_fix(box, ok=True, reason=BG.R_OK):
    """A BoxFix carrying a hand-built box, for the mission-only groups."""
    return BG.BoxFix(ok=ok, reason=reason, box=box, range_m=1.5,
                     n_points=500)


def obs(t, **kw):
    d = dict(mode=MODE_AUTO, world=open_room(), tank_xy=(0.0, 0.0))
    d.update(kw)
    return BM.Observation(t=t, **d)


def run(m, o, n=8):
    """Step until something other than I_NONE comes out, or n steps.

    The machine makes at most one transition per call on purpose, so a host
    calling it at 2 Hz sees SEARCH -> CANDIDATE -> PLAN_FACES -> a goto over a
    couple of seconds. A test that only stepped once would look like a mission
    that never started.
    """
    last = BM.Intent()
    for _ in range(n):
        last = m.step(o)
        if last.kind != BM.I_NONE:
            return last
    return last


# --------------------------------------------------------------------------

def group1_end_to_end():
    print("\n[1] END TO END: a rendered room -> a goto at the standoff")
    fix, det = scene_fix()
    check("the detector produced a detection", det.calls == 1)
    check("box_goal accepted it", fix.ok, f"{fix.reason} {fix.detail}")
    if not fix.ok:
        return
    b = fix.box
    print(f"         placed box  ({SCENE_BOX[0]:+.3f}, {SCENE_BOX[1]:+.3f})  "
          f"{SCENE_BOX[3]:.3f} x {SCENE_BOX[4]:.3f} m")
    print(f"         fitted box  ({b.cx:+.3f}, {b.cy:+.3f})  "
          f"{b.l:.3f} x {b.w:.3f} m")

    m = BM.BoxMission()
    q = CommandQueue()
    ad = BM.MissionAdapter(m, q)
    o = obs(0.0, fix=fix)
    intent = BM.Intent()
    for _ in range(8):
        intent = ad.step(o)
        if intent.kind == BM.I_GOTO:
            break
    check("a goto came out the far end", intent.kind == BM.I_GOTO,
          f"{intent.kind} state={m.state} note={intent.note}")
    if intent.kind != BM.I_GOTO:
        return
    check("and the adapter pushed exactly one command", ad.sent == 1
          and len(q) == 1, f"sent {ad.sent} queued {len(q)}")
    cmd = q.drain()[0][0]
    check("the command is the console's own goto shape",
          cmd["cmd"] == "goto" and near(cmd["x"], intent.x, 1e-9)
          and near(cmd["y"], intent.y, 1e-9), f"{cmd}")

    # ONE geodesic flood serves all five faces (REALSENSE_PLAN 11.4 test 3)
    check("one plan_inspection call, not one per face", m.plan_calls == 1,
          f"{m.plan_calls}")

    # -- THE MEASUREMENT THIS SUITE EXISTS FOR ---------------------------
    # The tank is at the origin, so the face of the PLACED box that it should
    # be sent to is -x, whose true centre is at (cx - l/2, cy).
    cx, cy, _, l, w, h, _ = SCENE_BOX
    face_true = (cx - 0.5 * l, cy)
    check("the tour picked the face pointing at the tank",
          intent.face == "-x", f"{intent.face}")
    got_range = math.hypot(intent.x - face_true[0], intent.y - face_true[1])
    verdict = [v for v in m._tour if v.face.name == "-x"][0]
    want = (BI.InspectSpec().standoff_m + BI.SENSOR_FORWARD_OFFSET_M
            + (BI.UNOBSERVED_INFLATE_M if verdict.provisional else 0.0))
    err = got_range - want
    print(f"         goto        ({intent.x:+.4f}, {intent.y:+.4f})")
    print(f"         true -x face at ({face_true[0]:+.4f}, "
          f"{face_true[1]:+.4f})")
    print(f"         STANDOFF from the TRUE face   {got_range:.4f} m")
    print(f"         contract says                 {want:.4f} m"
          f"   ({'provisional' if verdict.provisional else 'observed'})")
    print(f"         ERROR                         {err * 1000:+.1f} mm")
    # 5 cm is one plan cell. The error is the fit's own centre error on the
    # face that WAS observed, and group 6 of the box_goal suite measures that
    # face to 3 cm independently.
    check("the goto stands off the TRUE face within 5 cm of the contract",
          abs(err) < 0.05, f"{err * 1000:+.1f} mm")
    check("and it is on the OUTWARD side of the face, not inside the box",
          intent.x < face_true[0], f"goto x {intent.x:+.3f}")
    check("the goal is NOT the box centre",
          math.hypot(intent.x - cx, intent.y - cy) > 0.5,
          f"{math.hypot(intent.x - cx, intent.y - cy):.3f} m from the centre")

    # and the standoff clears the safety veto, which is the whole point of
    # standing off at all (CLAUDE.md 22.12)
    sensor_range = got_range - BI.SENSOR_FORWARD_OFFSET_M
    check("the SENSOR is outside stop_distance even at the worst heading",
          sensor_range >= BI.STOP_DISTANCE_M,
          f"{sensor_range:.3f} m against {BI.STOP_DISTANCE_M}")

    # drive the rest of the mission: arrive, align, read, log
    o2 = obs(1.0, fix=fix, arrived=True)
    i2 = m.step(o2)
    check("arriving moves it to ALIGN", i2.kind == BM.I_ALIGN
          and m.state == BM.S_ALIGN, f"{i2.kind} {m.state}")
    i3 = m.step(obs(1.2, fix=fix))
    check("with no gimbal, ALIGN passes straight to READ",
          i3.kind == BM.I_READ and m.state == BM.S_READ, f"{i3.kind} {m.state}")
    i4 = m.step(obs(1.4, fix=fix, decoded="BOX-0007"))
    check("a decode logs and returns to SEARCH",
          i4.kind == BM.I_LOG and m.state == BM.S_SEARCH, f"{i4.kind} {m.state}")
    check("the record carries the payload and the face",
          m.log and m.log[-1]["payload"] == "BOX-0007"
          and m.log[-1]["face"] == "-x", f"{m.log[-1] if m.log else None}")
    check("and the box is now visited", m.is_visited(b.centre))


def group2_standoff_never_the_box():
    print("\n[2] rule 1: the goal is the STANDOFF, verbatim from the verdict")
    box = BI.OrientedBox(2.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                         observed=("-x", "+y"), n_points=800)
    m = BM.BoxMission()
    i = run(m, obs(0.0, fix=make_fix(box)))
    check("a goto is emitted", i.kind == BM.I_GOTO, f"{i.kind}")
    v = [x for x in m._tour if x.face.name == i.face][0]
    check("the emitted x, y ARE the verdict's standoff_xy, unmodified",
          near(i.x, v.standoff_xy[0], 0.0) and near(i.y, v.standoff_xy[1], 0.0),
          f"{(i.x, i.y)} vs {v.standoff_xy}")
    check("which is not the box centre",
          math.hypot(i.x - box.cx, i.y - box.cy) > 0.5)


def group3_operator_suspends():
    print("\n[3] rule 3: MANUAL and ESTOP suspend, and do not fight back")
    box = BI.OrientedBox(2.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                         observed=("-x", "+y"), n_points=800)
    fix = make_fix(box)

    for mode, estop, label in ((MODE_MANUAL, False, "MANUAL"),
                               (MODE_AUTO, True, "ESTOP")):
        m = BM.BoxMission()
        q = CommandQueue()
        ad = BM.MissionAdapter(m, q)
        i = run(m, obs(0.0, fix=fix))
        check(f"{label}: it was driving before the operator stepped in",
              i.kind == BM.I_GOTO and m.state == BM.S_APPROACH,
              f"{i.kind} {m.state}")
        for t in (1.0, 2.0, 90.0):          # 90 s is past every timeout
            j = ad.step(obs(t, fix=fix, mode=mode, estopped=estop))
            check(f"{label}: nothing is emitted at t={t}",
                  j.kind == BM.I_NONE, f"{j.kind} {j.note}")
        check(f"{label}: NOT EVEN A CANCEL reached the queue",
              ad.sent == 0 and len(q) == 0, f"sent {ad.sent}")
        check(f"{label}: the state is SUSPENDED", m.suspended, m.state)

        # the operator lets go, and it STAYS suspended
        k = ad.step(obs(95.0, fix=fix, mode=MODE_IDLE))
        check(f"{label}: still suspended after the mode clears",
              k.kind == BM.I_NONE and m.suspended, f"{k.kind} {m.state}")
        m.resume()
        check(f"{label}: resume() puts it back where it was",
              m.state == BM.S_APPROACH, m.state)
        l2 = ad.step(obs(96.0, fix=fix))
        check(f"{label}: and it re-issues the goto rather than waiting",
              l2.kind == BM.I_GOTO and ad.sent == 1, f"{l2.kind} {ad.sent}")

    # resume() on a mission that is not suspended does nothing
    m2 = BM.BoxMission()
    m2.resume()
    check("resume() on a running mission is a no-op",
          m2.state == BM.S_SEARCH, m2.state)

    # IDLE and EXPLORE are NOT an operator taking over - suspending on IDLE
    # would mean a mission could never start
    check("IDLE is not an operator mode", MODE_IDLE not in BM.OPERATOR_MODES)
    check("MANUAL and ESTOP are", set(BM.OPERATOR_MODES) ==
          {MODE_MANUAL, MODE_ESTOP})


def group4_refix():
    print("\n[4] rule 2: re-fix every 1 to 2 s, and not more often")
    box = BI.OrientedBox(2.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                         observed=("-x", "+y"), n_points=800)
    m = BM.BoxMission()
    i = run(m, obs(0.0, fix=make_fix(box)))
    check("driving", i.kind == BM.I_GOTO)
    first = (i.x, i.y)
    calls0 = m.plan_calls

    # the box moves 12 cm - within VISITED_TOL_M, so it is the SAME box seen
    # better, which is exactly what a re-fix is
    moved = BI.OrientedBox(2.12, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                           observed=("-x", "+y"), n_points=900)

    j = m.step(obs(0.5, fix=make_fix(moved)))
    check("under the re-fix period, nothing is re-issued",
          j.kind == BM.I_NONE and m.plan_calls == calls0,
          f"{j.kind} plan_calls {m.plan_calls}")

    k = m.step(obs(0.1 + BM.REFIX_PERIOD_S, fix=make_fix(moved)))
    check("past it, a new goto goes out", k.kind == BM.I_GOTO, f"{k.kind}")
    check("on the SAME face", k.face == i.face, f"{k.face} vs {i.face}")
    check("and the standoff moved with the box",
          near(k.x - first[0], 0.12, 0.01), f"{k.x - first[0]:+.4f}")

    # a re-fix that barely moves the goal is NOT re-issued: under one plan
    # cell the route cannot change and the rebuild is wasted
    tiny = BI.OrientedBox(2.12 + 0.5 * BM.REFIX_MIN_MOVE_M, 0.0, 0.15,
                          0.4, 0.3, 0.3, 0.0, observed=("-x", "+y"),
                          n_points=900)
    n = m.step(obs(0.2 + 2 * BM.REFIX_PERIOD_S, fix=make_fix(tiny)))
    check("a sub-cell re-fix does not re-issue the goto",
          n.kind == BM.I_NONE and "under one plan cell" in n.note, n.note)

    # a DIFFERENT box appearing mid-approach must not silently redirect it
    other = BI.OrientedBox(-2.0, 1.5, 0.15, 0.4, 0.3, 0.3, 0.0,
                           observed=("+x",), n_points=800)
    p = m.step(obs(0.3 + 4 * BM.REFIX_PERIOD_S, fix=make_fix(other)))
    check("a DIFFERENT box does not hijack the approach",
          p.kind == BM.I_NONE, f"{p.kind} {p.note}")


def group5_visited():
    print("\n[5] rule 4: a box is visited once, keyed on POSE not identity")
    box = BI.OrientedBox(2.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                         observed=("-x", "+y"), n_points=800)
    m = BM.BoxMission()
    run(m, obs(0.0, fix=make_fix(box)))
    m.step(obs(1.0, fix=make_fix(box), arrived=True))
    m.step(obs(1.2, fix=make_fix(box)))
    m.step(obs(1.4, fix=make_fix(box), decoded="ABC"))
    check("the box was read and logged", m.state == BM.S_SEARCH
          and len(m.visited) == 1, f"{m.state} {len(m.visited)}")

    # a NEW object for the SAME box - which is what every re-fix produces
    again = BI.OrientedBox(2.03, -0.02, 0.16, 0.41, 0.29, 0.30, 0.02,
                           observed=("-x",), n_points=700)
    check("a fresh fit of the same box is recognised as visited",
          m.is_visited(again.centre))
    i = m.step(obs(2.0, fix=make_fix(again)))
    check("and it is not approached again",
          i.kind == BM.I_NONE and m.state == BM.S_SEARCH,
          f"{i.kind} {m.state}")
    check("the reason says so", i.reason == "already-visited", i.reason)

    # a genuinely different box, further away than the tolerance, IS taken
    other = BI.OrientedBox(2.0, 1.2, 0.15, 0.4, 0.3, 0.3, 0.0,
                           observed=("-y",), n_points=800)
    check("a box beyond the tolerance is NOT visited",
          not m.is_visited(other.centre))
    j = run(m, obs(3.0, fix=make_fix(other)))
    check("and it does get approached", j.kind == BM.I_GOTO, f"{j.kind}")

    # the tolerance sits between the two bounds its derivation names
    check("VISITED_TOL_M is above the fit's own centre error",
          BM.VISITED_TOL_M > 0.5 * BI.UNOBSERVED_INFLATE_M,
          f"{BM.VISITED_TOL_M}")
    check("and below the spacing of two boxes on a shelf",
          BM.VISITED_TOL_M < 0.30, f"{BM.VISITED_TOL_M}")


def group6_no_reachable_face():
    print("\n[6] no reachable face: log the NAMED reason and move on")
    # Every face too small for the code. box_inspect's first test, and its
    # reason is the one that must reach the log.
    tiny = BI.OrientedBox(2.0, 0.0, 0.03, 0.06, 0.05, 0.06, 0.0,
                          observed=("-x", "+y"), n_points=400)
    m = BM.BoxMission()
    i = run(m, obs(0.0, fix=make_fix(tiny)))
    check("it does not emit a goto", i.kind != BM.I_GOTO, f"{i.kind}")
    check("it emits a LOG intent", i.kind == BM.I_LOG, f"{i.kind} {i.note}")
    check("marked UNREAD, not read", i.reason == "unread"
          and i.record and not i.record["read"], f"{i.reason}")
    faces = i.record["faces"]
    check("all five faces are in the record, none dropped", len(faces) == 5,
          f"{len(faces)}")
    check("every one carries a NAMED reason, not a boolean",
          all(f["reason"] for f in faces),
          f"{[f['reason'] for f in faces]}")
    check("and the reason is box_inspect's own wording",
          any("code does not fit" in f["reason"] for f in faces),
          f"{[f['reason'] for f in faces][:2]}")
    print(f"         {faces[0]['face']}: {faces[0]['reason']}")

    check("it returned to SEARCH rather than retrying",
          m.state == BM.S_SEARCH, m.state)
    check("and the box is marked visited so it cannot loop forever",
          m.is_visited(tiny.centre))
    j = m.step(obs(1.0, fix=make_fix(tiny)))
    check("a second sighting is refused as already visited",
          j.kind == BM.I_NONE and j.reason == "already-visited",
          f"{j.kind} {j.reason}")

    # Unreachable for a DIFFERENT reason: walled in. The reason must change,
    # which is the whole point of naming reasons at all.
    #
    # The ring has to be WIDER than the standoff or it does not enclose it:
    # the standoff sits standoff_m + SENSOR_FORWARD_OFFSET_M from the face and
    # half a box further from the centre, about 0.91 m here, so a 0.7 m ring
    # leaves it outside and perfectly reachable. That was the first version of
    # this check and it failed by passing the box to a mission that could
    # legitimately drive to it.
    world = open_room()
    ring_r = 1.2
    for t in np.linspace(0.0, 2.0 * math.pi, 800):
        ix, iy = world.world_to_cell(4.0 + ring_r * math.cos(t),
                                     0.0 + ring_r * math.sin(t))
        if world.in_bounds(ix, iy):
            world.hits[iy, ix] = 8.0                # HIT_MAX
    boxed_in = BI.OrientedBox(4.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                              observed=("-x", "+y"), n_points=800)
    m2 = BM.BoxMission()
    i2 = run(m2, BM.Observation(t=0.0, mode=MODE_AUTO, world=world,
                                tank_xy=(0.0, 0.0), fix=make_fix(boxed_in)))
    check("a walled-in box is also refused", i2.kind == BM.I_LOG,
          f"{i2.kind} {i2.note}")
    if i2.record:
        rs = [f["reason"] for f in i2.record["faces"]]
        check("with a DIFFERENT named reason than the small box",
              any("route" in r or "obstacle" in r or "mapped" in r
                  for r in rs), f"{rs}")
        print(f"         {i2.record['faces'][0]['face']}: "
              f"{i2.record['faces'][0]['reason']}")


def group7_geofence():
    print("\n[7] the Geofence is respected, in both directions")
    inside = BI.OrientedBox(1.5, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                            observed=("-x", "+y"), n_points=800)
    fence = Geofence(type="circle", cx=0.0, cy=0.0, r=3.0)
    m = BM.BoxMission()
    i = run(m, obs(0.0, fix=make_fix(inside), geofence=fence))
    check("a box inside the fence is approached", i.kind == BM.I_GOTO,
          f"{i.kind} {i.note}")
    check("and its standoff is inside the fence too",
          fence.contains(i.x, i.y), f"({i.x:.2f}, {i.y:.2f})")

    outside = BI.OrientedBox(5.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                             observed=("-x", "+y"), n_points=800)
    m2 = BM.BoxMission()
    j = run(m2, obs(0.0, fix=make_fix(outside), geofence=fence))
    check("a box outside the fence is refused BY NAME",
          j.kind == BM.I_LOG and j.reason == "outside-geofence",
          f"{j.kind} {j.reason}")
    check("and marked visited, so it cannot loop every frame",
          m2.is_visited(outside.centre))

    # a fence of type "none" contains everything, which is the default state
    m3 = BM.BoxMission()
    k = run(m3, obs(0.0, fix=make_fix(outside), geofence=Geofence()))
    check("with no fence set, the same box IS approached",
          k.kind == BM.I_GOTO, f"{k.kind} {k.note}")


def group8_giving_up():
    print("\n[8] every state has a give-up path, and it names the reason")
    box = BI.OrientedBox(2.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                         observed=("-x", "+y", "+x", "-y"), n_points=900)
    fix = make_fix(box)

    # (a) a stall on the way to a face gives up on THAT FACE, not the box
    m = BM.BoxMission()
    i = run(m, obs(0.0, fix=fix))
    first_face = i.face
    j = m.step(obs(1.0, fix=fix, stalled=True))
    check("a stall moves to the next face rather than abandoning the box",
          j.kind == BM.I_GOTO and j.face != first_face,
          f"{j.kind} {j.face} was {first_face}")
    check("and the reason names stall_watch",
          "stall" in j.note, j.note)

    # (b) the approach timeout
    m2 = BM.BoxMission()
    a = run(m2, obs(0.0, fix=fix))
    b = m2.step(obs(BM.APPROACH_TIMEOUT_S + 1.0, fix=fix))
    check("an approach that never arrives times out to the next face",
          b.kind == BM.I_GOTO and "timed out" in b.note, f"{b.kind} {b.note}")

    # (c) the read timeout
    m3 = BM.BoxMission()
    run(m3, obs(0.0, fix=fix))
    m3.step(obs(1.0, fix=fix, arrived=True))
    m3.step(obs(1.1, fix=fix))
    check("it is reading", m3.state == BM.S_READ, m3.state)
    c = m3.step(obs(1.1 + BM.READ_TIMEOUT_S + 0.1, fix=fix))
    check("a face that will not decode moves to the next one",
          c.kind == BM.I_GOTO and "no code read" in c.note, f"{c.note}")

    # (d) an align that never completes, when a gimbal IS present
    m4 = BM.BoxMission()
    run(m4, obs(0.0, fix=fix))
    m4.step(obs(1.0, fix=fix, arrived=True))
    d1 = m4.step(obs(1.1, fix=fix, aligned=False))
    check("with a gimbal that has not aligned, it keeps aligning",
          d1.kind == BM.I_ALIGN, f"{d1.kind}")
    d2 = m4.step(obs(1.1 + BM.ALIGN_TIMEOUT_S + 0.1, fix=fix, aligned=False))
    check("and gives up on that face when it cannot",
          d2.kind == BM.I_GOTO and "align" in d2.note, f"{d2.note}")

    # (e) the node refusing the goal
    m5 = BM.BoxMission()
    run(m5, obs(0.0, fix=fix))
    e = m5.step(obs(1.0, fix=fix, goal_failed=True,
                    goal_reason="no route to the goal"))
    check("a refused goto moves on, carrying the node's own reason",
          e.kind == BM.I_GOTO and "no route" in e.note, f"{e.note}")

    # (f) running out of faces ends as UNREAD, not as a loop
    m6 = BM.BoxMission()
    run(m6, obs(0.0, fix=fix))
    t = 1.0
    for _ in range(12):
        r = m6.step(obs(t, fix=fix, stalled=True))
        t += 1.0
        if r.kind == BM.I_LOG:
            break
    check("exhausting every face logs UNREAD and returns to SEARCH",
          r.kind == BM.I_LOG and r.reason == "unread"
          and m6.state == BM.S_SEARCH, f"{r.kind} {r.reason} {m6.state}")

    # (g) no map: it waits, then gives up rather than sitting there
    m7 = BM.BoxMission()
    g1 = run(m7, BM.Observation(t=0.0, mode=MODE_AUTO, world=None,
                                fix=fix))
    check("with no map it waits", g1.kind == BM.I_NONE
          and m7.state == BM.S_CANDIDATE, f"{g1.kind} {m7.state}")
    g2 = m7.step(BM.Observation(t=BM.CANDIDATE_TIMEOUT_S + 0.1,
                                mode=MODE_AUTO, world=None, fix=fix))
    check("and then gives up by name rather than waiting forever",
          g2.kind == BM.I_LOG and g2.reason == "no-map", f"{g2.kind}")


def group9_adapter():
    print("\n[9] the adapter is the only thing that builds a command")
    check("a goto becomes the console's goto",
          BM.to_command(BM.Intent(BM.I_GOTO, x=1.0, y=2.0))
          == {"cmd": "goto", "x": 1.0, "y": 2.0})
    check("a cancel becomes the console's cancel",
          BM.to_command(BM.Intent(BM.I_CANCEL)) == {"cmd": "cancel"})
    for k in (BM.I_NONE, BM.I_ALIGN, BM.I_READ, BM.I_LOG):
        check(f"{k} is NOT a command", BM.to_command(BM.Intent(k)) is None)
    check("a goto with no coordinates is not a command",
          BM.to_command(BM.Intent(BM.I_GOTO)) is None)

    # the mission never sets a mode, changes config or touches the geofence
    src = open(os.path.join(ROOT, "box_mission.py"), encoding="utf-8").read()
    for forbidden in ('"cmd": "set_mode"', '"cmd": "set_config"',
                      '"cmd": "estop"', '"cmd": "drive"',
                      '"cmd": "set_geofence"'):
        check(f"the mission never emits {forbidden}", forbidden not in src)

    # and it holds no I/O of its own
    for forbidden in ("import socket", "import threading", "open(",
                      "requests", "time.sleep"):
        check(f"box_mission contains no {forbidden!r}", forbidden not in src)


def main():
    print("=" * 70)
    print("box_mission - SEARCH to LOG, and the loop closing end to end")
    print("=" * 70)
    for g in (group1_end_to_end, group2_standoff_never_the_box,
              group3_operator_suspends, group4_refix, group5_visited,
              group6_no_reachable_face, group7_geofence, group8_giving_up,
              group9_adapter):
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
