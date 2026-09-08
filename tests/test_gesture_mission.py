"""tests/test_gesture_mission.py - the three behaviours, and what stops them.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gesture_mission.py

Nine groups. Group 1 is the end to end and groups 3 and 4 are the safety
ones.

GROUP 1 IS THE WHOLE CHAIN. A synthetic person is built by the shared
skeleton builder, classified by the REAL `gesture_vocab`, held through the
REAL `GestureTracker` until it fires, fed to the REAL `GestureMission`, and
the `{"cmd": "goto", ...}` that comes out the far end lands on a real
`tank_api.CommandQueue` at the standoff distance from the person that was
placed. Every module in the chain is the real one; only the camera and the
tank are synthetic.

GROUP 3 IS RULE 2: the tank never closes inside the standoff, checked in both
directions - a person far away produces a goal exactly `FOLLOW_STANDOFF_M`
short of them, and a person inside it produces a `cancel` and never a goal.

GROUP 4 IS RULE 1 AND RULE 3: STOP is honoured from every state in `STATES`,
and a lost person stops the tank rather than driving at where they were.

Each rule is checked in BOTH directions per CLAUDE.md 16.12, because a
machine that refuses everything passes a refusal-only suite.
"""

from __future__ import annotations

import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import box_inspect as BI                                    # noqa: E402
import box_mission as BM                                    # noqa: E402
import gesture_mission as GM                                # noqa: E402
import gesture_vocab as GV                                  # noqa: E402
import gimbal as GB                                         # noqa: E402
import point_to_go as PG                                    # noqa: E402
from tank_api import (MODE_AUTO, MODE_ESTOP, MODE_IDLE,      # noqa: E402
                      MODE_MANUAL, CommandQueue, Geofence)

# The skeletons and the classifier wrapper live in the vocabulary suite.
# Sharing them is deliberate: this suite must drive the SAME poses that suite
# verifies, or a defect in the builder could make one of the two pass on its
# own terms. `tests/test_box_mission.py` shares `test_box_goal`'s scene for
# the identical reason.
from test_gesture_vocab import (FX, P_FOLLOW_L, P_POINT_L,   # noqa: E402
                                P_REST, P_SCAN, P_STOP, skeleton)

FAILED: list = []


def check(name, cond, detail=""):
    if cond:
        print(f"    ok   {name}")
    else:
        print(f"    FAIL {name}   {detail}")
        FAILED.append(name)


def near(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


DT = 1.0 / GV.PIPELINE_HZ
PERSON = (3.0, 1.0)
TANK = (0.0, 0.0)


def obs(t, **kw):
    d = dict(mode=MODE_AUTO, tank_xy=TANK, person_xy=PERSON)
    d.update(kw)
    return GM.Observation(t=t, **d)


def hold(mission, tracker, pose, frames, t0=0.0, **kw):
    """Feed `frames` readings of one pose. Returns the intents, in order.

    The clock is `t0 + i / PIPELINE_HZ` and not an accumulated sum, for the
    reason `tests/test_gesture_vocab.py` gives: accumulating 0.2 five times
    lands 2e-16 short of 1.0 and puts a dwell on the wrong side of its own
    `>=`.
    """
    out = []
    for i in range(frames):
        t = t0 + i / GV.PIPELINE_HZ
        ev = tracker.update(t, GV.classify(skeleton(**pose), fx=FX))
        out.append(mission.step(obs(t, event=ev, **kw)))
    return out


def last_t(frames, t0=0.0):
    """The clock `hold` used on its final frame. Written out rather than
    guessed, because several checks below sit exactly on a timeout boundary
    and the boundary is measured from an event inside the hold."""
    return t0 + (frames - 1) / GV.PIPELINE_HZ


def fired_event(pose, frames=8, t0=0.0):
    """The GestureEvent from the frame on which `pose` actually FIRED.

    Not the last event of the run: after firing, the command latches and
    every later event has `fired` False. Taking the last one is the obvious
    mistake and it silently turns every check below into a no-op.
    """
    tr = GV.GestureTracker()
    for i in range(frames):
        ev = tr.update(t0 + i / GV.PIPELINE_HZ,
                       GV.classify(skeleton(**pose), fx=FX))
        if ev.fired:
            return ev
    raise AssertionError(f"{pose} never fired in {frames} frames")


def fresh():
    return GM.GestureMission(), GV.GestureTracker()


# ==========================================================================
print("\n[1] END TO END: a held gesture becomes a goto at the standoff")
# ==========================================================================

m, tr = fresh()
q = CommandQueue()
ad = GM.GestureAdapter(m, q)

# eight readings of FOLLOW: the four-interval dwell fires on the fifth
sent = []
for i in range(8):
    t = i / GV.PIPELINE_HZ
    ev = tr.update(t, GV.classify(skeleton(**P_FOLLOW_L), fx=FX))
    sent.append(ad.step(obs(t, event=ev)))

cmds = [c for c, _ in q.drain()]
gotos = [c for c in cmds if c.get("cmd") == "goto"]
check("exactly one goto reached the queue", len(gotos) == 1,
      f"{cmds}")
check("the mission is FOLLOWING", m.state == GM.S_FOLLOWING, m.state)
if gotos:
    gx, gy = gotos[0]["x"], gotos[0]["y"]
    d_person = math.hypot(gx - PERSON[0], gy - PERSON[1])
    d_tank = math.hypot(gx - TANK[0], gy - TANK[1])
    sep = math.hypot(PERSON[0] - TANK[0], PERSON[1] - TANK[1])
    check("the goal is exactly the standoff short of the person",
          near(d_person, GM.FOLLOW_STANDOFF_M, 1e-9),
          f"{d_person:.4f} m, wanted {GM.FOLLOW_STANDOFF_M:.4f}")
    check("and it is on the person-to-tank line",
          near(d_person + d_tank, sep, 1e-9),
          f"{d_person:.3f} + {d_tank:.3f} vs {sep:.3f}")
    check("the goal is NEVER the person's own position",
          d_person > 0.0 and not (near(gx, PERSON[0]) and near(gy, PERSON[1])))
    print(f"    ..   person {PERSON}, tank {TANK}, goal "
          f"({gx:.3f}, {gy:.3f}), standoff {d_person:.3f} m")
check("the command dict is exactly what control_node_v3._handle takes",
      gotos and set(gotos[0]) == {"cmd", "x", "y"}, f"{gotos}")

# ==========================================================================
print("\n[2] the re-fix cadence, and the one-cell floor")
# ==========================================================================

m, tr = fresh()
hold(m, tr, P_FOLLOW_L, 8)
check("one goto so far", m.gotos == 1, f"{m.gotos}")

# The person has not moved, so the standoff has not moved: under one plan
# cell, so nothing is re-issued however long it runs.
for i in range(30):
    m.step(obs(2.0 + i * DT))
check("a person who has not moved never triggers a re-fix", m.gotos == 1,
      f"{m.gotos} gotos")

# Move them a long way and one re-fix comes out, once the period has passed.
moved = (PERSON[0] + 1.5, PERSON[1])
m.step(obs(10.0, person_xy=moved))
check("and a re-fix arrives when the person has actually moved",
      m.gotos == 2, f"{m.gotos}")
check("the re-fix period is box_mission's, imported not retyped",
      near(GM.REFIX_PERIOD_S, BM.REFIX_PERIOD_S)
      and near(GM.REFIX_MIN_MOVE_M, BM.REFIX_MIN_MOVE_M),
      f"{GM.REFIX_PERIOD_S} s, {GM.REFIX_MIN_MOVE_M} m")

m2, tr2 = fresh()
hold(m2, tr2, P_FOLLOW_L, 8)
before = m2.gotos
m2.step(obs(0.9, person_xy=(PERSON[0] + 1.5, PERSON[1])))
check("and NOT before the period has passed", m2.gotos == before,
      f"{m2.gotos} vs {before}")

# ==========================================================================
print("\n[3] RULE 2: the tank never closes inside the standoff")
# ==========================================================================

m = GM.GestureMission()
far, sep = m.standoff_goal((3.0, 0.0), (0.0, 0.0))
check("a distant person gives a goal short of them by the standoff",
      far is not None
      and near(math.hypot(far[0] - 3.0, far[1]), GM.FOLLOW_STANDOFF_M, 1e-9),
      f"{far}")
onb, _ = m.standoff_goal((GM.FOLLOW_STANDOFF_M, 0.0), (0.0, 0.0))
check("EXACTLY at the standoff is accepted, and the goal is the tank itself",
      onb is not None and near(onb[0], 0.0, 1e-9) and near(onb[1], 0.0, 1e-9),
      f"{onb}")
inb, sep = m.standoff_goal((GM.FOLLOW_STANDOFF_M - 1e-6, 0.0), (0.0, 0.0))
check("a hair inside the standoff gives NO goal at all", inb is None,
      f"{inb} at {sep:.6f} m")

# and the same thing through the whole machine
m, tr = fresh()
hold(m, tr, P_FOLLOW_L, 8, person_xy=(0.40, 0.0))
check("FOLLOW on a person already inside the standoff issues no goto",
      m.gotos == 0, f"{m.gotos}")
check("and the mission is still FOLLOWING, not stuck", m.state ==
      GM.S_FOLLOWING, m.state)

# a person who walks IN toward a following tank: the live goal is cancelled
m, tr = fresh()
hold(m, tr, P_FOLLOW_L, 8)
check("a goal is live", m.goal is not None)
i2 = m.step(obs(5.0, person_xy=(0.30, 0.0)))
check("and it is CANCELLED when they come inside the standoff",
      i2.kind == GM.I_CANCEL and m.goal is None, f"{i2.as_dict()}")
check("the cancel says why, with both distances",
      "standoff" in i2.note and "0.30" in i2.note, i2.note)

# EVERY goal this machine has ever emitted, over a sweep of separations
closest = float("inf")
issued = 0
m3 = GM.GestureMission()
SEPS = np.arange(0.05, 4.0, 0.01)
for sep in SEPS:
    g, _ = m3.standoff_goal((float(sep), 0.0), (0.0, 0.0))
    if g is not None:
        issued += 1
        closest = min(closest, math.hypot(g[0] - float(sep), g[1]))
check(f"over {len(SEPS)} separations, no goal is EVER closer to the person "
      f"than the standoff",
      near(closest, GM.FOLLOW_STANDOFF_M, 1e-9),
      f"closest {closest:.6f} m vs {GM.FOLLOW_STANDOFF_M}")
check("and the sweep did issue goals rather than refusing them all",
      issued > 0.5 * len(SEPS), f"{issued} of {len(SEPS)}")

# ==========================================================================
print("\n[4] RULE 1 and RULE 3: STOP from anywhere, and a lost person stops")
# ==========================================================================

stop_ev = fired_event(P_STOP)
check("the STOP event fires at all", stop_ev.fired and
      stop_ev.command == GV.C_STOP, f"{stop_ev.as_dict()}")


def in_state(state):
    """A mission parked in `state`, built by driving it there."""
    mm, tt = fresh()
    if state == GM.S_IDLE:
        return mm
    if state == GM.S_ARMED:
        mm.step(obs(0.0))
        return mm
    if state == GM.S_FOLLOWING:
        hold(mm, tt, P_FOLLOW_L, 8)
        return mm
    if state == GM.S_SCANNING:
        hold(mm, tt, P_SCAN, 8)
        return mm
    if state == GM.S_GOTO_POINT:
        good = PG.PointGoal(ok=True, xy=(2.0, 1.0), ground_range_m=1.5)
        hold(mm, tt, P_POINT_L, 8, point=good)
        return mm
    if state == GM.S_SUSPENDED:
        mm.step(obs(0.0, mode=MODE_MANUAL))
        return mm
    raise AssertionError(state)


for state in GM.STATES:
    mm = in_state(state)
    check(f"the machine can be driven into {state}", mm.state == state,
          mm.state)
    if state == GM.S_SUSPENDED:
        # The operator outranks STOP too: while they hold MANUAL nothing is
        # emitted at all, which is rule 5 and is asserted in group 7.
        continue
    got = mm.step(obs(50.0, event=stop_ev))
    check(f"STOP is honoured from {state}",
          got.kind == GM.I_CANCEL and mm.goal is None
          and mm.state == GM.S_ARMED,
          f"{got.as_dict()} -> {mm.state}")

# rule 3: lost person
m, tr = fresh()
hold(m, tr, P_FOLLOW_L, 8)
check("following with a goal", m.state == GM.S_FOLLOWING and m.goal is not None)
i = m.step(obs(2.0, person_xy=None))
check("one missing frame does NOT stop it", i.kind == GM.I_NONE,
      f"{i.as_dict()}")
i = m.step(obs(last_t(8) + GM.FOLLOW_LOST_S + 1e-6, person_xy=None))
check("past FOLLOW_LOST_S the tank is STOPPED, not dead reckoned",
      i.kind == GM.I_CANCEL and m.goal is None and m.state == GM.S_ARMED,
      f"{i.as_dict()} -> {m.state}")
check("and the cancel says how far a walking person would have gone",
      "covers" in i.note and "Stopping" in i.note, i.note)
check("FOLLOW_LOST_S is derived from the pipeline rate",
      near(GM.FOLLOW_LOST_S, GM.FOLLOW_LOST_FRAMES / GV.PIPELINE_HZ),
      f"{GM.FOLLOW_LOST_S} s = {GM.FOLLOW_LOST_FRAMES} frames at "
      f"{GV.PIPELINE_HZ} Hz, {GM.FOLLOW_LOST_S * GM.WALK_SPEED_MS:.1f} m of "
      f"walking")

# and the honest direction: a person seen at the boundary keeps it following
m, tr = fresh()
hold(m, tr, P_FOLLOW_L, 8)
i = m.step(obs(last_t(8) + GM.FOLLOW_LOST_S, person_xy=None))
check("EXACTLY at the boundary it is still following, which is the stated "
      "convention", i.kind == GM.I_NONE and m.state == GM.S_FOLLOWING,
      f"{i.as_dict()} -> {m.state}")

# a stall while following stops it too
m, tr = fresh()
hold(m, tr, P_FOLLOW_L, 8)
i = m.step(obs(3.0, stalled=True))
check("a stall_watch stall stops a follow", i.kind == GM.I_CANCEL
      and m.state == GM.S_ARMED, f"{i.as_dict()}")

# ==========================================================================
print("\n[5] SCAN_AND_STORE emits the EXISTING save_map command")
# ==========================================================================

m, tr = fresh()
ints = hold(m, tr, P_SCAN, 8)
check("entering SCANNING stops the tank first",
      any(i.kind == GM.I_CANCEL for i in ints), [i.kind for i in ints])
check("the mission is SCANNING", m.state == GM.S_SCANNING, m.state)
sweeps = [i for i in ints if i.kind == GM.I_SWEEP]
check("and it asks for the SCAN sweep regime by name",
      sweeps and all(i.regime == int(GB.SweepRegime.SCAN) for i in sweeps),
      f"{[i.as_dict() for i in sweeps[:2]]}")

# The hold is measured from the frame SCAN_AND_STORE fired on, which is the
# fifth of the eight in `hold`, not from zero.
T_SCAN = (GV.DWELL_FRAMES) / GV.PIPELINE_HZ
i = m.step(obs(T_SCAN + GM.SCAN_HOLD_S - 1e-6))
check("nothing is saved before the hold has elapsed", i.kind == GM.I_SWEEP,
      f"{i.as_dict()}")
i = m.step(obs(T_SCAN + GM.SCAN_HOLD_S))
check("EXACTLY at the hold it saves, which is the stated boundary",
      i.kind == GM.I_SAVE_MAP, f"{i.as_dict()}")
check("and it returns to ARMED", m.state == GM.S_ARMED, m.state)

cmd = GM.to_command(i)
check("the save command is exactly what control_node_v3._cmd_save_map takes",
      cmd == {"cmd": "save_map", "name": GM.DEFAULT_MAP_NAME}, f"{cmd}")
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
check("and the default name passes control_node_v3._SAFE_NAME",
      bool(SAFE.match(GM.DEFAULT_MAP_NAME)), GM.DEFAULT_MAP_NAME)

m2 = GM.GestureMission(map_name="lab.west-1")
check("a caller can name the room, and that name is safe too",
      bool(SAFE.match(m2.map_name)), m2.map_name)

check("SCAN_HOLD_S is derived from the gimbal's own sweep period",
      near(GM.SCAN_HOLD_S,
           GM.SCAN_SWEEPS * GB.sweep_period_s(GB.SweepRegime.SCAN)),
      f"{GM.SCAN_HOLD_S:.2f} s = {GM.SCAN_SWEEPS} x "
      f"{GB.sweep_period_s(GB.SweepRegime.SCAN):.2f} s (PLACEHOLDER gimbal "
      f"limits - no gimbal has been connected)")
check("and it covers every bearing more than once",
      GM.SCAN_HOLD_S > GB.coverage_time_s(GB.SweepRegime.SCAN),
      f"{GM.SCAN_HOLD_S:.2f} s vs "
      f"{GB.coverage_time_s(GB.SweepRegime.SCAN):.2f} s to cover")

check("no gesture ever emits load_map - the operator chooses the room",
      "load_map" not in {GM.to_command(GM.Intent(k, name="x")) and
                         (GM.to_command(GM.Intent(k, name="x")) or {}).get("cmd")
                         for k in GM.INTENTS})

# ==========================================================================
print("\n[6] RULE 4: a pointed goal is driven ONCE")
# ==========================================================================

good = PG.PointGoal(ok=True, xy=(2.0, 1.0), ground_range_m=1.5)
m, tr = fresh()
hold(m, tr, P_POINT_L, 8, point=good)
check("POINT_TO_GO issues one goto", m.gotos == 1, f"{m.gotos}")
check("to exactly the pointed spot",
      m.goal is not None and near(m.goal[0], 2.0) and near(m.goal[1], 1.0),
      f"{m.goal}")
for i in range(40):
    m.step(obs(3.0 + i * DT, point=good))
check("and it is NEVER re-issued, however long it drives", m.gotos == 1,
      f"{m.gotos} gotos after 40 more steps")
i = m.step(obs(20.0, arrived=True))
check("arrival returns it to ARMED", m.state == GM.S_ARMED, m.state)

# a REFUSED point produces nothing at all
bad = PG.PointGoal(ok=False, reason=PG.R_INSIDE_OBSTACLE,
                   detail="that spot is inside an obstacle")
m, tr = fresh()
ints = hold(m, tr, P_POINT_L, 8, point=bad)
check("a REFUSED point goal issues no goto", m.gotos == 0, f"{m.gotos}")
check("and the refusal reason is carried into the mission log",
      any(PG.R_INSIDE_OBSTACLE in e["note"] for e in m.log), m.log)
check("and the machine stays ARMED rather than driving anywhere",
      m.state == GM.S_ARMED, m.state)

m, tr = fresh()
hold(m, tr, P_POINT_L, 8, point=None)
check("POINT_TO_GO with no PointGoal at all issues no goto and says so",
      m.gotos == 0 and any("no PointGoal" in e["note"] for e in m.log),
      f"{m.gotos} {m.log}")

# the timeout
m, tr = fresh()
hold(m, tr, P_POINT_L, 8, point=good)
i = m.step(obs(last_t(8) + GM.GOTO_TIMEOUT_S + 1.0, point=good))
check("a pointed goal that never arrives is given up on, with a cancel",
      i.kind == GM.I_CANCEL and m.state == GM.S_ARMED, f"{i.as_dict()}")

# ==========================================================================
print("\n[7] RULE 5: the operator outranks the mission")
# ==========================================================================

for mode, esd in ((MODE_MANUAL, False), (MODE_IDLE, True)):
    m, tr = fresh()
    hold(m, tr, P_FOLLOW_L, 8)
    i = m.step(obs(5.0, mode=mode, estopped=esd))
    check(f"{'ESTOP' if esd else mode} SUSPENDS and emits NOTHING",
          i.kind == GM.I_NONE and m.state == GM.S_SUSPENDED,
          f"{i.as_dict()} -> {m.state}")
    # not even a cancel: setting IDLE under an operator holding MANUAL is
    # fighting them, which is box_mission rule 3 and is the same here.
    i = m.step(obs(6.0, mode=mode, estopped=esd, event=stop_ev))
    check("and not even a fired STOP gets out while suspended",
          i.kind == GM.I_NONE, f"{i.as_dict()}")
    i = m.step(obs(7.0))
    check("the mission stays suspended after the operator lets go",
          i.kind == GM.I_NONE and m.suspended, f"{i.as_dict()}")
    m.resume()
    check("resume() is explicit, and drops to ARMED rather than resuming "
          "the behaviour", m.state == GM.S_ARMED and m.goal is None, m.state)

check("OPERATOR_MODES is box_mission's set, not a second copy",
      GM.OPERATOR_MODES is BM.OPERATOR_MODES,
      f"{GM.OPERATOR_MODES}")

# ==========================================================================
print("\n[8] the adapter, and nothing but the three known commands")
# ==========================================================================

q = CommandQueue()
m = GM.GestureMission()
ad = GM.GestureAdapter(m, q)
kinds = {GM.I_NONE: None, GM.I_SWEEP: None,
         GM.I_GOTO: {"cmd": "goto", "x": 1.0, "y": 2.0},
         GM.I_CANCEL: {"cmd": "cancel"},
         GM.I_SAVE_MAP: {"cmd": "save_map", "name": "room"}}
for kind, want in kinds.items():
    got = GM.to_command(GM.Intent(kind, x=1.0, y=2.0, name="room",
                                  regime=int(GB.SweepRegime.SCAN)))
    check(f"to_command({kind}) is {want}", got == want, f"got {got}")
check("a goto with no coordinates never becomes a command",
      GM.to_command(GM.Intent(GM.I_GOTO)) is None)

m, tr = fresh()
ad = GM.GestureAdapter(m, q)
q.drain()
for i in range(8):
    t = i / GV.PIPELINE_HZ
    ev = tr.update(t, GV.classify(skeleton(**P_FOLLOW_L), fx=FX))
    ad.step(obs(t, event=ev))
check("the adapter pushed exactly what the mission emitted",
      ad.sent == len([c for c, _ in q.drain()]), f"{ad.sent}")

# ==========================================================================
print("\n[9] the constants, checked against what they are derived from")
# ==========================================================================

check("FOLLOW_STANDOFF_M is the three box_inspect terms, not a typed number",
      near(GM.FOLLOW_STANDOFF_M, BI.STOP_DISTANCE_M + BI.ARRIVAL_RADIUS_M
           + BI.STANDOFF_MARGIN_M),
      f"{GM.FOLLOW_STANDOFF_M} = {BI.STOP_DISTANCE_M} + "
      f"{BI.ARRIVAL_RADIUS_M} + {BI.STANDOFF_MARGIN_M}")
check("and it clears the stop distance by more than the arrival radius",
      GM.FOLLOW_STANDOFF_M - BI.STOP_DISTANCE_M > BI.ARRIVAL_RADIUS_M,
      f"{GM.FOLLOW_STANDOFF_M - BI.STOP_DISTANCE_M:.2f} m of room to stop in")
check("GOTO_TIMEOUT_S is box_mission's approach timeout",
      near(GM.GOTO_TIMEOUT_S, BM.APPROACH_TIMEOUT_S))
check("every state is reachable and every state is in STATES",
      set(GM.STATES) == {GM.S_IDLE, GM.S_ARMED, GM.S_FOLLOWING,
                         GM.S_SCANNING, GM.S_GOTO_POINT, GM.S_SUSPENDED})
check("no intent kind is missing from INTENTS",
      set(GM.INTENTS) == {GM.I_NONE, GM.I_GOTO, GM.I_CANCEL, GM.I_SWEEP,
                          GM.I_SAVE_MAP})

# the mission is PURE: no clock, no socket, no file
import inspect                                              # noqa: E402
src = inspect.getsource(GM)
for bad in ("time.time", "time.monotonic", "open(", "socket", "threading",
            "requests"):
    check(f"gesture_mission contains no {bad}", bad not in src)
check("and it imports nothing that needs torch or the sim package",
      "import torch" not in src and "from sim" not in src
      and "import sim" not in src)

# ==========================================================================
print(f"\n{'FAILED: ' + str(FAILED) if FAILED else 'ALL CHECKS PASSED'}")
sys.exit(1 if FAILED else 0)
