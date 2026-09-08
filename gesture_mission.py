"""gesture_mission.py - FOLLOW, SCAN_AND_STORE and POINT_TO_GO, as a PURE
state machine that has never heard of a tank.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gesture_mission.py

WHAT THIS IS. Three behaviours the operator asked for, expressed the only way
they can be expressed without touching the policy: as GOAL SOURCES. Each one
emits `{"cmd": "goto", "x": X, "y": Y}` onto `tank_api.CommandQueue`, which is
the identical path the browser console and `box_mission.py` use. The trained
policy already drives to goals.

    >>> NOTHING HERE NEEDS A RETRAIN, AND THAT IS THE POINT. <<<

The observation is unchanged, the action space is unchanged, and no file under
`sim/` is touched. If a future change to this file starts to want a new
observation dimension or a different action, that is the moment to stop: the
whole reason this shape was chosen is that CLAUDE.md section 22 is what
happens when the simulator and the robot disagree about what the policy is
being shown, and a new input is a new way for them to disagree.

WHY PURE, and it is `box_mission.py`'s argument unchanged. The cheap reason is
that every branch below is reachable from a dictionary of numbers, so the test
drives a whole follow-and-scan session with no camera, no map server and no
robot. The expensive reason is CLAUDE.md 21.4, the tenth silent killer:

    "a planner on the control thread is not a slow planner, it is a POLICY
     THAT IS NOT RUNNING"

A state machine that returns an INTENT cannot be accidentally hosted on the
50 Hz control thread, because the host has to decide where to call it.

-- THE STATES -----------------------------------------------------------

    IDLE        no person tracked. Nothing is emitted.
    ARMED       a person is tracked, no behaviour running. Gestures land here
                and here is where every behaviour returns to.
    FOLLOWING   re-issue a goto at a standoff from the person, at
                `box_mission.REFIX_PERIOD_S`.
    SCANNING    the tank is stopped and the gimbal runs `SweepRegime.SCAN`;
                at the end, emit `save_map`.
    GOTO_POINT  one goal from `point_to_go`, driven ONCE.
    SUSPENDED   the operator holds MANUAL or ESTOP.

-- THE FIVE RULES THIS EXISTS TO ENFORCE --------------------------------

1  STOP IS HONOURED IMMEDIATELY, FROM ANY STATE. It is checked before the
   state handler runs, it emits `cancel`, and it lands in ARMED rather than
   IDLE so the next gesture still works. A stop that also disarms the gesture
   surface would need a second way to re-arm, and an operator with a moving
   tank does not have one.

2  THE TANK NEVER CLOSES INSIDE THE STANDOFF. The follow goal is the person's
   position pulled back along the person-to-tank line by `FOLLOW_STANDOFF_M`,
   and when the tank is ALREADY inside it the machine emits `cancel` instead
   of a goal. REALSENSE_PLAN 2.4 and CLAUDE.md 22.12 are why: inside
   `stop_distance` the safety layer strips the forward command and keeps the
   pivot, and A PIVOT CANNOT CHANGE THE DISTANCE TO THE THING IN FRONT OF IT.
   Measured there: 14% of steps driving, at +0.022 m/s.

3  A LOST PERSON STOPS THE TANK. Not a guess, not a dead reckon, not the last
   known position. After `FOLLOW_LOST_S` the machine emits `cancel` and drops
   to ARMED. See that constant for the distance a person covers in it.

4  A POINTED GOAL IS DRIVEN ONCE. `point_to_go` intersected a ray with the
   floor from one camera pose; re-issuing it from somewhere else would chase
   a ray that was cast from a place the tank has left. A NEW POINT_TO_GO
   gesture is a new instruction and is accepted; the same one is not repeated.

5  THE OPERATOR OUTRANKS THE MISSION. MANUAL or ESTOP SUSPENDS, and while
   suspended NOTHING is emitted - not even a `cancel`, because `cancel` sets
   IDLE and setting IDLE under an operator holding MANUAL is fighting them.
   Resume is an explicit call. `box_mission` rule 3, unchanged.

-- WHAT IS NOT HERE, ON PURPOSE ----------------------------------------

THE MAP PERSISTENCE ALREADY EXISTS AND IS NOT REBUILT. `control_node_v3`
already handles `{"cmd": "save_map", "name": N}` and `{"cmd": "load_map",
"name": N}`; `world_map.WorldMap.save/load` already write and read a `.npz`
with the geofence riding along and an atomic replace so a half-written map
cannot exist; `MAP_DIR` and `_list_maps()` already exist. SCAN_AND_STORE
therefore emits the EXISTING command and nothing else. `load_map` is not
emitted by any gesture at all: loading a map while driving is refused by the
node ("stop driving first"), and choosing WHICH room to load is an operator
decision that a hand signal cannot express.

THE DWELL AND THE HYSTERESIS ARE NOT HERE EITHER. `gesture_vocab.
GestureTracker` owns them, and this machine consumes only events with
`fired` set. Two places deciding when a gesture has been held is two places
for them to disagree.

THE GIMBAL IS NOT DRIVEN HERE. SCANNING emits an intent naming
`gimbal.SweepRegime.SCAN` and the host points whatever it has. A fixed camera
satisfies it by doing nothing, which is the state the robot is in today.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import box_inspect as BI
import box_mission as BM
import gesture_vocab as GV
import gimbal as GB
import point_to_go as PG
from tank_api import (MODE_ESTOP, MODE_IDLE, MODE_MANUAL, CommandQueue,
                      Geofence)

# --------------------------------------------------------------------------
# states and intents
# --------------------------------------------------------------------------

S_IDLE = "IDLE"
S_ARMED = "ARMED"
S_FOLLOWING = "FOLLOWING"
S_SCANNING = "SCANNING"
S_GOTO_POINT = "GOTO_POINT"
S_SUSPENDED = "SUSPENDED"

STATES = (S_IDLE, S_ARMED, S_FOLLOWING, S_SCANNING, S_GOTO_POINT,
          S_SUSPENDED)

I_NONE = "none"
I_GOTO = "goto"
I_CANCEL = "cancel"
I_SWEEP = "sweep"
I_SAVE_MAP = "save_map"

INTENTS = (I_NONE, I_GOTO, I_CANCEL, I_SWEEP, I_SAVE_MAP)

#: Modes in which the OPERATOR owns the wheels. Named rather than inferred
#: from "not AUTO", because IDLE and EXPLORE are not an operator taking over
#: and a mission that suspended on IDLE could never start. Mirrors
#: `box_mission.OPERATOR_MODES` exactly, and `verify_fixlists` 30H pins the
#: pair equal so the two machines cannot come to disagree about who is in
#: charge.
OPERATOR_MODES = BM.OPERATOR_MODES


# --------------------------------------------------------------------------
# constants, each derived from something that already exists
# --------------------------------------------------------------------------

# How far behind the person the tank parks. DERIVED, exactly as
# REALSENSE_PLAN 2.4 derives the box standoff and from the same three terms:
#
#     stop_distance    0.30 m, from the SENSOR. Inside it the safety layer
#                      strips forward motion and keeps the pivot.
#     arrival_radius   0.25 m. The tank declares arrival here, so a standoff
#                      shorter than this plus the stop distance means it
#                      arrives already inside the veto.
#     margin           0.10 m, half a plan cell of slack.
#
# 0.65 m. Imported from `box_inspect` rather than retyped: those three
# constants are already mirrored there, with their sources named, and a
# fourth copy is a fourth thing to drift.
FOLLOW_STANDOFF_M = (BI.STOP_DISTANCE_M + BI.ARRIVAL_RADIUS_M
                     + BI.STANDOFF_MARGIN_M)

# How long the person may be missing before the tank stops. FIVE readings at
# `gesture_vocab.PIPELINE_HZ`, so 1.0 s.
#
# The floor is dropouts: a pose model loses a person for a frame or two when
# they turn, and stopping on every one of those would make the behaviour
# useless. Three readings is the shortest that survives that, and five leaves
# margin.
#
# The ceiling is what the goal is WORTH by then. A person walks about 1.4 m/s,
# so in 1.0 s they cover 1.4 m, which is more than two standoffs: the last
# known position is not where they are, it is where they were, and driving at
# it is a guess. So the tank stops. That is rule 3.
FOLLOW_LOST_FRAMES = 5
FOLLOW_LOST_S = FOLLOW_LOST_FRAMES / GV.PIPELINE_HZ

#: Assumed walking speed, for the sentence above and for the log. 1.4 m/s is
#: the usual adult average. ASSUMED, not measured, and nothing branches on it.
WALK_SPEED_MS = 1.4

# How many full SCAN sweeps a SCAN_AND_STORE runs before saving.
#
# TWO. One covers every bearing by construction - that is what
# `gimbal.coverage_time_s(SCAN)` means - and the second is for the bearings
# whose frame was dropped, arrived mid-slew, or landed on a surface the depth
# camera had nothing to say about. It is a judgement, and it costs
# `gimbal.sweep_period_s(SCAN)` seconds to change.
SCAN_SWEEPS = 2

#: How long SCANNING holds. DERIVED from the gimbal's own table, never typed:
#: the sweep period is a function of the pan rate limit, so a servo half as
#: fast as the spec sheet doubles this and nothing here has to be edited.
#: At the PLACEHOLDER limits `gimbal.py` currently carries, one SCAN cycle is
#: 4.44 s and this is 8.89 s. THOSE LIMITS ARE NOT MEASURED - no gimbal has
#: been connected - so this number will move when one is.
SCAN_HOLD_S = SCAN_SWEEPS * GB.sweep_period_s(GB.SweepRegime.SCAN)

#: Re-fix cadence and the smallest move worth re-issuing for. IMPORTED from
#: `box_mission`, which derived them: 1.5 s is REALSENSE_PLAN 2.4's "every 1
#: to 2 s", and 0.05 m is one `world_map` cell, under which the route cannot
#: change and re-issuing costs the node a geodesic rebuild for nothing.
REFIX_PERIOD_S = BM.REFIX_PERIOD_S
REFIX_MIN_MOVE_M = BM.REFIX_MIN_MOVE_M

#: How long one pointed goal is given before the machine gives up on it.
#: IMPORTED from `box_mission.APPROACH_TIMEOUT_S`, which is about twice the
#: longest AUTO leg ever recorded on this robot (CLAUDE.md 21.3). A leg that
#: hits it is stuck in a way `stall_watch` did not catch, rather than slow.
GOTO_TIMEOUT_S = BM.APPROACH_TIMEOUT_S

#: The saved map's name. Must match `control_node_v3._SAFE_NAME`
#: (`^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$`), and it is a CONSTRUCTOR argument so
#: an operator can keep more than one room. Saving twice to the same name
#: overwrites, which is `world_map.save`'s atomic replace and is the caller's
#: decision: a hand signal cannot express a filename.
DEFAULT_MAP_NAME = "room"


# --------------------------------------------------------------------------
# what the host tells the mission
# --------------------------------------------------------------------------

@dataclass
class Observation:
    """Everything the machine is allowed to know, at one instant.

    `t` is THE NODE'S OWN CLOCK, the same one the poses are stamped with and
    the same one `SafetyLayer` and `_odom_age` were both given after
    CLAUDE.md 15.4 and 20.23 recorded the two-clock bug twice. Every duration
    in this file is a difference of two of these and of nothing else.

    `event` is a `gesture_vocab.GestureEvent` from the tracker. The machine
    reads `fired` and `command`; it never re-decides whether a gesture has
    been held long enough.

    `person_xy` is the tracked person's position in ODOM, which the host
    computes - the same unprojection `point_to_go` does, or a torso-centre
    depth median. None means "not seen this frame", which is a normal thing
    that happens for a frame or two and is what `FOLLOW_LOST_S` exists for.

    `point` is a `point_to_go.PointGoal`. The machine never builds one: that
    needs depth, intrinsics and the frame chain, none of which belong in a
    pure state machine.
    """

    t: float
    mode: str = MODE_IDLE
    estopped: bool = False
    tank_xy: Tuple[float, float] = (0.0, 0.0)

    event: Optional[GV.GestureEvent] = None
    person_xy: Optional[Tuple[float, float]] = None
    point: Optional[PG.PointGoal] = None
    geofence: Optional[Geofence] = None

    # From the control node and from stall_watch.py, reused unchanged.
    arrived: bool = False
    goal_failed: bool = False
    goal_reason: str = ""
    stalled: bool = False


@dataclass(frozen=True)
class Intent:
    """What the mission would like to happen. Not a command, and not I/O.

    `to_command` is the only thing that turns one of these into a dict for
    `CommandQueue`, and only `I_GOTO`, `I_CANCEL` and `I_SAVE_MAP` become
    commands at all. `I_SWEEP` is for the host's gimbal.
    """

    kind: str = I_NONE
    x: Optional[float] = None
    y: Optional[float] = None
    regime: Optional[int] = None
    name: str = ""
    reason: str = ""
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"intent": self.kind}
        if self.x is not None:
            d["x"], d["y"] = round(float(self.x), 3), round(float(self.y), 3)
        if self.regime is not None:
            d["regime"] = GB.SweepRegime(int(self.regime)).name
        for k in ("name", "reason", "note"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        return d


# --------------------------------------------------------------------------
# the machine
# --------------------------------------------------------------------------

class GestureMission:
    """One behaviour at a time, and STOP outranks all of them.

    Call `step(obs)` at whatever rate the host runs it. It is level
    triggered, so calling it twice with the same observation is harmless and
    calling it late only makes it late. It never blocks and it never raises
    for anything a robot can legitimately do.
    """

    def __init__(self, *,
                 standoff_m: float = FOLLOW_STANDOFF_M,
                 lost_s: float = FOLLOW_LOST_S,
                 refix_period_s: float = REFIX_PERIOD_S,
                 refix_min_move_m: float = REFIX_MIN_MOVE_M,
                 scan_hold_s: float = SCAN_HOLD_S,
                 goto_timeout_s: float = GOTO_TIMEOUT_S,
                 map_name: str = DEFAULT_MAP_NAME):
        self.standoff_m = float(standoff_m)
        self.lost_s = float(lost_s)
        self.refix_period_s = float(refix_period_s)
        self.refix_min_move_m = float(refix_min_move_m)
        self.scan_hold_s = float(scan_hold_s)
        self.goto_timeout_s = float(goto_timeout_s)
        self.map_name = str(map_name)

        self.state: str = S_IDLE
        self.log: List[Dict[str, Any]] = []
        self.gotos = 0
        self.stops = 0
        self.saves = 0

        self._resume_to: str = S_IDLE
        self._goal: Optional[Tuple[float, float]] = None
        self._t_state = 0.0
        self._t_goto = -float("inf")
        self._t_person = -float("inf")
        self._note = ""

    # ---------------------------------------------------------------- api

    @property
    def suspended(self) -> bool:
        return self.state == S_SUSPENDED

    @property
    def goal(self) -> Optional[Tuple[float, float]]:
        """The goal currently being driven to. Never the person's position."""
        return self._goal

    def resume(self) -> None:
        """Explicitly un-suspend. Nothing else may do this.

        The behaviour is deliberately NOT resumed: it drops to ARMED. An
        ESTOP clears the node's goal (`control_node_v3` cancel and the estop
        path both do), so a FOLLOW that resumed believing its goto was still
        live would wait for an arrival nothing is driving toward - and the
        person has moved anyway. The operator gestures again.
        """
        if self.state != S_SUSPENDED:
            return
        self.state = S_ARMED if self._resume_to != S_IDLE else S_IDLE
        self._goal = None
        self._t_goto = -float("inf")
        self._note = "resumed to ARMED; gesture again to restart a behaviour"

    def describe(self) -> Dict[str, Any]:
        return {"state": self.state, "note": self._note,
                "goal": (None if self._goal is None
                         else [round(self._goal[0], 3),
                               round(self._goal[1], 3)]),
                "gotos": self.gotos, "stops": self.stops,
                "saves": self.saves}

    # --------------------------------------------------------------- step

    def step(self, obs: Observation) -> Intent:
        """One observation in, one intent out. Never blocks, never raises."""
        # -- rule 5: the operator outranks everything, checked FIRST --------
        if obs.estopped or obs.mode in OPERATOR_MODES:
            if self.state != S_SUSPENDED:
                self._resume_to = (S_IDLE if self.state == S_IDLE
                                   else S_ARMED)
                self.state = S_SUSPENDED
                self._goal = None
                self._note = ("estopped" if obs.estopped
                              else f"operator took {obs.mode}")
            return Intent(I_NONE, note=f"suspended: {self._note}")
        if self.state == S_SUSPENDED:
            return Intent(I_NONE, note="suspended, waiting for resume()")

        if obs.person_xy is not None:
            self._t_person = obs.t

        # -- rule 1: STOP, from any state, before any state handler runs ----
        fired = (obs.event.command if obs.event is not None and obs.event.fired
                 else "")
        if fired == GV.C_STOP:
            return self._stop(obs, "STOP gesture")

        if fired and fired != GV.C_STOP:
            got = self._on_gesture(obs, fired)
            if got is not None:
                return got

        h = {S_IDLE: self._idle, S_ARMED: self._armed,
             S_FOLLOWING: self._following, S_SCANNING: self._scanning,
             S_GOTO_POINT: self._goto_point}[self.state]
        return h(obs)

    def _to(self, state: str, t: float) -> None:
        self.state = state
        self._t_state = float(t)

    # ------------------------------------------------------- the gestures

    def _on_gesture(self, obs: Observation, cmd: str) -> Optional[Intent]:
        """A fired gesture other than STOP. None means 'not handled here'."""
        if cmd == GV.C_FOLLOW:
            if obs.person_xy is None:
                return self._record(obs, I_NONE, GV.C_FOLLOW,
                                    "FOLLOW fired but the person has no odom "
                                    "position this frame")
            self._to(S_FOLLOWING, obs.t)
            self._t_goto = -float("inf")
            self._note = "following"
            return self._follow_goto(obs, "FOLLOW gesture")

        if cmd == GV.C_SCAN_AND_STORE:
            self._to(S_SCANNING, obs.t)
            self._goal = None
            self._note = (f"scanning for {self.scan_hold_s:.1f} s, then "
                          f"saving {self.map_name!r}")
            # The tank must be STILL for a sweep: a gimbal sweep taken while
            # driving smears every bearing across the distance covered, and
            # the map it stores is the thing a later session loads.
            self.stops += 1
            return self._record(obs, I_CANCEL, GV.C_SCAN_AND_STORE,
                                f"stopping to scan, {self.scan_hold_s:.1f} s")

        if cmd == GV.C_POINT_TO_GO:
            p = obs.point
            if p is None:
                return self._record(obs, I_NONE, GV.C_POINT_TO_GO,
                                    "POINT_TO_GO fired but no PointGoal was "
                                    "supplied this frame")
            if not p.ok or p.xy is None:
                return self._record(obs, I_NONE, GV.C_POINT_TO_GO,
                                    f"POINT_TO_GO refused: {p.reason} "
                                    f"({p.detail})")
            self._to(S_GOTO_POINT, obs.t)
            self._goal = (float(p.xy[0]), float(p.xy[1]))
            self._t_goto = obs.t
            self.gotos += 1
            self._note = "driving to the pointed spot"
            return self._record(obs, I_GOTO, GV.C_POINT_TO_GO,
                                f"pointed spot {p.ground_range_m:.2f} m from "
                                f"the hand", x=self._goal[0], y=self._goal[1])
        return None

    def _stop(self, obs: Observation, why: str) -> Intent:
        """Rule 1. Emitted from any state, and it lands in ARMED."""
        self._goal = None
        self._t_goto = -float("inf")
        self.stops += 1
        # ARMED, never IDLE. A stop that also disarmed the gesture surface
        # would need a second way to re-arm, and an operator with a moving
        # tank does not have one. If there is genuinely no person, `_armed`
        # drops to IDLE on the next step through the same lost timer
        # everything else uses, so there is one rule and not two.
        self._to(S_ARMED, obs.t)
        self._note = why
        return self._record(obs, I_CANCEL, GV.C_STOP, why)

    # ------------------------------------------------------------- states

    def _idle(self, obs: Observation) -> Intent:
        if obs.person_xy is not None:
            self._to(S_ARMED, obs.t)
            self._note = "person acquired"
            return Intent(I_NONE, note="person acquired, armed")
        return Intent(I_NONE, note="idle, no person")

    def _armed(self, obs: Observation) -> Intent:
        if obs.t - self._t_person > self.lost_s:
            self._to(S_IDLE, obs.t)
            self._note = "person lost"
            return Intent(I_NONE, note="person lost, idle")
        return Intent(I_NONE, note="armed, waiting for a gesture")

    def _following(self, obs: Observation) -> Intent:
        """Rules 2 and 3: never inside the standoff, and stop when lost."""
        if obs.t - self._t_person > self.lost_s:
            # RULE 3. Not a dead reckon and not the last known position: at
            # WALK_SPEED_MS the person has moved further than the standoff by
            # now, so the goal is not stale, it is wrong.
            self._to(S_ARMED, obs.t)
            self._goal = None
            self.stops += 1
            self._note = "person lost while following"
            return self._record(
                obs, I_CANCEL, GV.C_FOLLOW,
                f"person not seen for {self.lost_s:.1f} s, in which a walking "
                f"person covers {self.lost_s * WALK_SPEED_MS:.1f} m. Stopping "
                f"rather than driving at where they were")
        if obs.goal_failed:
            self._to(S_ARMED, obs.t)
            self._goal = None
            return self._record(obs, I_NONE, GV.C_FOLLOW,
                                obs.goal_reason
                                or "the node refused or lost the goal")
        if obs.stalled:
            self._to(S_ARMED, obs.t)
            self._goal = None
            self.stops += 1
            return self._record(obs, I_CANCEL, GV.C_FOLLOW,
                                "stall_watch declared a stall while following")
        if obs.person_xy is None:
            return Intent(I_NONE, note="following, person not seen this frame")
        if obs.t - self._t_goto < self.refix_period_s:
            return Intent(I_NONE, note="following")
        return self._follow_goto(obs, "re-fix")

    def _scanning(self, obs: Observation) -> Intent:
        """Hold the SCAN sweep, then emit the EXISTING save_map command."""
        if obs.t - self._t_state >= self.scan_hold_s:
            self._to(S_ARMED, obs.t)
            self.saves += 1
            self._note = f"saved {self.map_name!r}"
            return self._record(
                obs, I_SAVE_MAP, GV.C_SCAN_AND_STORE,
                f"{SCAN_SWEEPS} SCAN sweeps done, saving the map",
                name=self.map_name)
        return Intent(I_SWEEP, regime=int(GB.SweepRegime.SCAN),
                      note=f"scanning, "
                           f"{self.scan_hold_s - (obs.t - self._t_state):.1f} "
                           f"s left")

    def _goto_point(self, obs: Observation) -> Intent:
        """RULE 4: one goal, driven once, never re-issued."""
        if obs.arrived:
            self._to(S_ARMED, obs.t)
            self._goal = None
            self._note = "arrived at the pointed spot"
            return self._record(obs, I_NONE, GV.C_POINT_TO_GO, "arrived")
        if obs.goal_failed:
            self._to(S_ARMED, obs.t)
            self._goal = None
            return self._record(obs, I_NONE, GV.C_POINT_TO_GO,
                                obs.goal_reason
                                or "the node refused or lost the goal")
        if obs.stalled:
            self._to(S_ARMED, obs.t)
            self._goal = None
            self.stops += 1
            return self._record(obs, I_CANCEL, GV.C_POINT_TO_GO,
                                "stall_watch declared a stall on the way to "
                                "the pointed spot")
        if obs.t - self._t_state >= self.goto_timeout_s:
            self._to(S_ARMED, obs.t)
            self._goal = None
            self.stops += 1
            return self._record(obs, I_CANCEL, GV.C_POINT_TO_GO,
                                f"gave up after {self.goto_timeout_s:.0f} s")
        # Deliberately no re-issue. See rule 4.
        return Intent(I_NONE, note="driving to the pointed spot")

    # ------------------------------------------------------------ helpers

    def standoff_goal(self, person_xy: Tuple[float, float],
                      tank_xy: Tuple[float, float]
                      ) -> Tuple[Optional[Tuple[float, float]], float]:
        """(goal, separation): the person's position pulled back toward the
        tank by `standoff_m`, and how far apart the two are.

        Returns `(None, separation)` when the tank is already inside the
        standoff, which is RULE 2: there is no goal that would move it
        further away, and issuing the person's position would drive it closer.
        A separation of exactly the standoff gives a goal at the tank's own
        position, which is the boundary and is accepted; anything nearer is
        refused.
        """
        px, py = float(person_xy[0]), float(person_xy[1])
        tx, ty = float(tank_xy[0]), float(tank_xy[1])
        sep = math.hypot(tx - px, ty - py)
        if sep < self.standoff_m:
            return None, sep
        if sep <= 0.0:                               # pragma: no cover
            return None, sep
        ux, uy = (tx - px) / sep, (ty - py) / sep
        return (px + ux * self.standoff_m, py + uy * self.standoff_m), sep

    def _follow_goto(self, obs: Observation, why: str) -> Intent:
        assert obs.person_xy is not None
        goal, sep = self.standoff_goal(obs.person_xy, obs.tank_xy)
        if goal is None:
            # RULE 2. Close enough is close enough, and the safety layer would
            # strip the forward command anyway; emitting a goal here would
            # leave the tank pivoting against a person it cannot get away
            # from. Emit CANCEL ONCE, when a goal is actually live.
            if self._goal is None:
                return Intent(I_NONE,
                              note=hold_note(sep, self.standoff_m))
            self._goal = None
            self._t_goto = obs.t
            self.stops += 1
            return self._record(
                obs, I_CANCEL, GV.C_FOLLOW,
                f"person is {sep:.2f} m away, inside the "
                f"{self.standoff_m:.2f} m standoff. Holding")
        if obs.geofence is not None \
                and getattr(obs.geofence, "type", "none") != "none" \
                and not obs.geofence.contains(goal[0], goal[1]):
            return self._record(obs, I_NONE, GV.C_FOLLOW,
                                f"the standoff ({goal[0]:.2f}, {goal[1]:.2f}) "
                                f"is outside the geofence")
        moved = (float("inf") if self._goal is None
                 else math.hypot(goal[0] - self._goal[0],
                                 goal[1] - self._goal[1]))
        if moved < self.refix_min_move_m:
            # Under one plan cell the route cannot change, so re-issuing buys
            # nothing and costs the node a geodesic rebuild. `box_mission`
            # makes the identical trade for the same reason.
            self._t_goto = obs.t
            return Intent(I_NONE, note=f"re-fix moved the standoff "
                                       f"{moved * 100:.0f} mm, under one "
                                       f"plan cell")
        self._goal = (float(goal[0]), float(goal[1]))
        self._t_goto = obs.t
        self.gotos += 1
        return self._record(obs, I_GOTO, GV.C_FOLLOW,
                            f"{why}: person {sep:.2f} m away, standoff "
                            f"{self.standoff_m:.2f} m",
                            x=self._goal[0], y=self._goal[1])

    def _record(self, obs: Observation, kind: str, command: str, note: str,
                **kw) -> Intent:
        """Append the audit line and return the intent in one place.

        The log is the thing a session is read back from, and every entry
        names the state it was emitted in, the gesture behind it and the node
        clock it happened on. CLAUDE.md 17.3 is the record of a model
        surviving four months because no log could say what produced it.
        """
        self.log.append({"t": round(float(obs.t), 3), "state": self.state,
                         "intent": kind, "command": command, "note": note,
                         "goal": (None if self._goal is None
                                  else [round(self._goal[0], 3),
                                        round(self._goal[1], 3)])})
        return Intent(kind, note=note, reason=command, **kw)


def hold_note(sep: float, standoff: float) -> str:
    """The one sentence a holding FOLLOW prints, written once."""
    return (f"holding: person {sep:.2f} m away, inside the "
            f"{standoff:.2f} m standoff")


# --------------------------------------------------------------------------
# the adapter: intents to commands, and the only place a dict is built
# --------------------------------------------------------------------------

def to_command(intent: Intent) -> Optional[Dict[str, Any]]:
    """An intent as a `tank_api.CommandQueue` command, or None.

    The surface is `control_node_v3._handle`, and every command emitted here
    ALREADY EXISTS there:

        {"cmd": "goto", "x": X, "y": Y}   `_cmd_goto`: plans, sets the goal,
                                          switches to AUTO
        {"cmd": "cancel"}                 clears the goal, returns to IDLE
        {"cmd": "save_map", "name": N}    `_cmd_save_map`: writes
                                          maps/<N>.npz through
                                          `world_map.WorldMap.save`, geofence
                                          and all

    Nothing else is emitted. In particular the mission never sets a mode,
    changes the config, moves the geofence or loads a map: the operator owns
    all four.
    """
    if intent.kind == I_GOTO and intent.x is not None:
        return {"cmd": "goto", "x": float(intent.x), "y": float(intent.y)}
    if intent.kind == I_CANCEL:
        return {"cmd": "cancel"}
    if intent.kind == I_SAVE_MAP:
        return {"cmd": "save_map", "name": intent.name or DEFAULT_MAP_NAME}
    return None


class GestureAdapter:
    """The one-line host hook: `adapter.step(obs)` and the queue does the rest.

    Deliberately trivial, and it holds the ONLY reference to anything with I/O
    in it. A host can run the whole thing with

        self.gestures = GestureAdapter(GestureMission(), self.cmdq)
        ...
        intent = self.gestures.step(obs)      # OFF the control thread

    and nothing above this line ever learns that a CommandQueue exists.

    NOT hosted anywhere yet, on purpose: `control_node_v3.py` is owned by
    another work package. Every piece it would need is a value or a pure call.
    """

    def __init__(self, mission: GestureMission, queue: CommandQueue,
                 reply=None):
        self.mission = mission
        self.queue = queue
        self.reply = reply
        self.sent = 0

    def step(self, obs: Observation) -> Intent:
        intent = self.mission.step(obs)
        cmd = to_command(intent)
        if cmd is not None:
            self.queue.push(cmd, self.reply)
            self.sent += 1
        return intent


__all__ = ["DEFAULT_MAP_NAME", "FOLLOW_LOST_FRAMES", "FOLLOW_LOST_S",
           "FOLLOW_STANDOFF_M", "GOTO_TIMEOUT_S", "GestureAdapter",
           "GestureMission", "INTENTS", "I_CANCEL", "I_GOTO", "I_NONE",
           "I_SAVE_MAP", "I_SWEEP", "Intent", "OPERATOR_MODES",
           "Observation", "REFIX_MIN_MOVE_M", "REFIX_PERIOD_S",
           "SCAN_HOLD_S", "SCAN_SWEEPS", "STATES", "S_ARMED", "S_FOLLOWING",
           "S_GOTO_POINT", "S_IDLE", "S_SCANNING", "S_SUSPENDED",
           "WALK_SPEED_MS", "hold_note", "to_command"]
