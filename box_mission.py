"""box_mission.py - SEARCH, CANDIDATE, PLAN_FACES, APPROACH, ALIGN, READ, LOG,
as a PURE state machine that has never heard of a tank.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_mission.py

WHAT THIS IS. REALSENSE_PLAN 2.6 and 11.6 specify a mission loop. This is that
loop and nothing else: observations in, INTENTS out. It opens no socket, reads
no file, holds no thread, and calls nothing that blocks. `MissionAdapter` is
the thin thing that turns an intent into `{"cmd": "goto", ...}` and pushes it
onto `tank_api.CommandQueue`, which is the identical path the browser console
uses.

WHY PURE. Two reasons and the second is the one that matters.

The cheap reason is testability: every branch below is reachable from a
dictionary of numbers, so `tests/test_box_mission.py` drives an entire
inspection from SEARCH to LOG with no camera, no map server and no robot.

The expensive reason is CLAUDE.md 21.4, which is the tenth silent killer:

    "a planner on the control thread is not a slow planner, it is a POLICY
     THAT IS NOT RUNNING"

`_replan` blocked AUTO for 67% of every autonomous second and nothing in the
stack could see it until per-stage timing was added. `plan_inspection` floods
a geodesic field and costs about 22.5 ms (CLAUDE.md 22.12). A state machine
that returns an intent cannot be accidentally hosted on the 50 Hz control
thread, because the host has to decide where to call it - and
REALSENSE_PLAN 0 says that decision is "not the control thread".

-- THE FOUR RULES THIS EXISTS TO ENFORCE ---------------------------------

1  THE GOAL IS THE STANDOFF, NEVER THE BOX. `FaceVerdict.standoff_xy` is
   emitted verbatim. REALSENSE_PLAN 2.4 and CLAUDE.md 22.12 measured what
   happens otherwise: the box is an obstacle, so the wavefront refuses; and if
   it does not refuse, the safety layer strips the forward command at
   `stop_distance` and keeps the pivot, and A PIVOT CANNOT CHANGE THE DISTANCE
   TO THE THING IN FRONT OF IT. Measured: inside 0.35 m the tank drove on 14%
   of steps at +0.022 m/s while commanding 1.28 rad/s of yaw.

2  RE-FIX WHILE APPROACHING. FAST-LIO drifts, and a box fitted from 3 m is
   fitted from a worse view than the same box at 1 m. REALSENSE_PLAN 2.4:
   re-issue every 1 to 2 s from the newest detection, which converts an
   open-loop dead reckon into a closed loop and costs nothing.

3  THE OPERATOR OUTRANKS THE MISSION. MANUAL or ESTOP SUSPENDS. It emits
   NOTHING while suspended - not even a `cancel`, because `cancel` sets IDLE
   and setting IDLE under an operator holding MANUAL is fighting them.
   REALSENSE_PLAN 2.4: *"the mission SUSPENDS. It does not queue commands to
   replay later."* Resume is an explicit call.

4  A BOX IS VISITED ONCE. Keyed on the box's POSE with a tolerance, never on
   identity, because every re-fix produces a new object for the same box.
   REALSENSE_PLAN 2.6: *"the visited set must be keyed by odom position as
   well as payload, or an unreadable box becomes an infinite loop."*

-- WHAT IS NOT HERE, ON PURPOSE ------------------------------------------

`stall_watch.py` is REUSED UNCHANGED and is not reimplemented. It already
fired correctly on hardware and its escape worked (CLAUDE.md 23.3), and it
watches the GEODESIC rather than speed, position or contact - the only signal
that catches a wedge that is still moving. The mission reads its verdict as
`Observation.stalled` and gives up on that face; it does not try to be a
second stall detector.

The gimbal is not driven here either. ALIGN emits an intent and the host aims
whatever it has. A fixed camera satisfies ALIGN trivially, which is the state
the robot is in today.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import box_inspect as BI
from box_goal import BoxFix
from tank_api import (MODE_ESTOP, MODE_IDLE, MODE_MANUAL, CommandQueue,
                      Geofence)

# --------------------------------------------------------------------------
# states and intents
# --------------------------------------------------------------------------

S_SEARCH = "SEARCH"
S_CANDIDATE = "CANDIDATE"
S_PLAN_FACES = "PLAN_FACES"
S_APPROACH = "APPROACH"
S_ALIGN = "ALIGN"
S_READ = "READ"
S_LOG = "LOG"
S_EXHAUSTED = "EXHAUSTED"
S_SUSPENDED = "SUSPENDED"

STATES = (S_SEARCH, S_CANDIDATE, S_PLAN_FACES, S_APPROACH, S_ALIGN, S_READ,
          S_LOG, S_EXHAUSTED, S_SUSPENDED)

I_NONE = "none"
I_GOTO = "goto"
I_CANCEL = "cancel"
I_ALIGN = "align"
I_READ = "read"
I_LOG = "log"

INTENTS = (I_NONE, I_GOTO, I_CANCEL, I_ALIGN, I_READ, I_LOG)

# Modes in which the OPERATOR owns the wheels. `tank_api.ModeArbiter` is the
# authority on which those are; these two are named rather than inferred from
# "not AUTO", because IDLE and EXPLORE are not an operator taking over and a
# mission that suspended on IDLE could never start.
OPERATOR_MODES = (MODE_MANUAL, MODE_ESTOP)


# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------

# REALSENSE_PLAN 2.4: "Re-issue `goto` every 1 to 2 s from the newest
# detection while the box stays in view." The midpoint of the range the plan
# gives, and it is a cadence rather than a measurement.
REFIX_PERIOD_S = 1.5

# A re-fix that moves the standoff less than one plan cell cannot change the
# route, so re-issuing it buys nothing and costs a geodesic rebuild.
# `world_map` cells are 0.05 m, and `world_planner` plans on that grid.
REFIX_MIN_MOVE_M = 0.05

# PLACEHOLDERS, all four, and they are labelled because none has been measured
# on a real inspection - nothing has ever driven to a box.
#
#   APPROACH: the longest measured AUTO leg on this robot is about 35 s
#   (CLAUDE.md 21.3, four legs of 11 to 34 s) and the best drives run 83 to
#   176 deg/m. 60 s is roughly twice the worst leg ever recorded, so a leg
#   that hits it is stuck in a way `stall_watch` did not catch rather than
#   merely slow.
#   ALIGN and READ come from REALSENSE_PLAN 2.5's "decode on every frame until
#   N consecutive agreeing reads or a timeout" with nothing behind the number.
#   CANDIDATE: two seconds is about two re-fix periods; a fix older than that
#   was taken from a pose the tank has since left.
APPROACH_TIMEOUT_S = 60.0
ALIGN_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 10.0
CANDIDATE_TIMEOUT_S = 2.0

# Two box centres closer than this are the same box.
#
# THE TRADE, BOTH WAYS, because only one of them is usually stated. Too SMALL
# and a re-fix of the same box from a new viewpoint reads as a new box, which
# is the infinite loop REALSENSE_PLAN 2.6 warns about. Too LARGE and two boxes
# side by side merge, so the second is never inspected and nothing says so.
#
# The floor is the fit's own centre error on a partial view, which
# `box_inspect.UNOBSERVED_INFLATE_M` prices at 0.15 m of unknown extent, so
# half of that, 0.075 m, plus odom drift over one leg. The ceiling is how
# close two boxes are put next to each other, which on a shelf is 0.3 m or
# more. 0.25 m sits between them with room at both ends. It is a JUDGEMENT
# between two measured bounds, not a measurement.
VISITED_TOL_M = 0.25


# --------------------------------------------------------------------------
# what the host tells the mission
# --------------------------------------------------------------------------

@dataclass
class Observation:
    """Everything the machine is allowed to know, at one instant.

    `t` is THE NODE'S OWN CLOCK - the same one the poses are stamped with, and
    the same one `SafetyLayer` and `_odom_age` were both given after CLAUDE.md
    15.4 and 20.23 recorded the two-clock bug twice. Every duration in this
    file is a difference of two of these and of nothing else.
    """

    t: float
    mode: str = MODE_IDLE
    estopped: bool = False
    tank_xy: Tuple[float, float] = (0.0, 0.0)

    # The newest box fix, or None when the detector saw nothing this frame.
    fix: Optional[BoxFix] = None

    # The maps. `world` is the 2-D plan grid the wavefront floods; `cloud` is
    # cloud_map's points, which is the layer that knows about heights and is
    # therefore the only one that can answer "is the box shoved against a
    # wall" (REALSENSE_PLAN 11.2 and 11.4 test 5).
    world: Any = None
    cloud_points: Optional[np.ndarray] = None
    geofence: Optional[Geofence] = None

    # From the control node.
    arrived: bool = False
    goal_failed: bool = False           # the node refused or lost the goal
    goal_reason: str = ""

    # From stall_watch.py, reused unchanged (CLAUDE.md 23.3).
    stalled: bool = False

    # From the gimbal and the decoder. `aligned` None means "no gimbal, so
    # nothing to aim", which ALIGN treats as already aligned - a fixed camera
    # is the state the robot is in today and it should not stall the mission.
    aligned: Optional[bool] = None
    decoded: Optional[str] = None


@dataclass(frozen=True)
class Intent:
    """What the mission would like to happen. Not a command, and not I/O.

    `MissionAdapter.to_command` is the only thing that turns one of these into
    a dict for `CommandQueue`, and only `I_GOTO` and `I_CANCEL` become
    commands at all. The rest are for the host's gimbal, decoder and logger.
    """

    kind: str = I_NONE
    x: Optional[float] = None
    y: Optional[float] = None
    face: str = ""
    reason: str = ""
    note: str = ""
    record: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"intent": self.kind}
        if self.x is not None:
            d["x"], d["y"] = round(float(self.x), 3), round(float(self.y), 3)
        for k in ("face", "reason", "note"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        if self.record is not None:
            d["record"] = self.record
        return d


# --------------------------------------------------------------------------
# the machine
# --------------------------------------------------------------------------

class BoxMission:
    """One box at a time, one face at a time, and every refusal named.

    Call `step(obs)` at whatever rate the host runs it - it is level
    triggered, so calling it twice with the same observation is harmless and
    calling it late only makes it late. It never blocks and it never raises
    for anything a robot can legitimately do.
    """

    def __init__(self, *,
                 spec: Optional[BI.InspectSpec] = None,
                 refix_period_s: float = REFIX_PERIOD_S,
                 visited_tol_m: float = VISITED_TOL_M,
                 approach_timeout_s: float = APPROACH_TIMEOUT_S,
                 align_timeout_s: float = ALIGN_TIMEOUT_S,
                 read_timeout_s: float = READ_TIMEOUT_S,
                 candidate_timeout_s: float = CANDIDATE_TIMEOUT_S,
                 through_unknown: bool = True):
        self.spec = spec or BI.InspectSpec()
        self.refix_period_s = float(refix_period_s)
        self.visited_tol_m = float(visited_tol_m)
        self.approach_timeout_s = float(approach_timeout_s)
        self.align_timeout_s = float(align_timeout_s)
        self.read_timeout_s = float(read_timeout_s)
        self.candidate_timeout_s = float(candidate_timeout_s)
        self.through_unknown = bool(through_unknown)

        self.state: str = S_SEARCH
        self.log: List[Dict[str, Any]] = []
        self.visited: List[Tuple[float, float, float]] = []
        self.payloads: List[str] = []
        self.plan_calls = 0

        self._resume_to: str = S_SEARCH
        self._box: Optional[BI.OrientedBox] = None
        self._fix: Optional[BoxFix] = None
        self._tour: List[BI.FaceVerdict] = []
        self._rejected: List[BI.FaceVerdict] = []
        self._leg = 0
        self._goal: Optional[Tuple[float, float]] = None
        self._t_state = 0.0
        self._t_goto = -float("inf")
        self._t_candidate = 0.0
        self._note = ""

    # ---------------------------------------------------------------- api

    @property
    def suspended(self) -> bool:
        return self.state == S_SUSPENDED

    @property
    def goal(self) -> Optional[Tuple[float, float]]:
        """The standoff currently being driven to, if any. Never the box."""
        return self._goal

    @property
    def face(self) -> str:
        v = self._current
        return "" if v is None else v.face.name

    @property
    def _current(self) -> Optional[BI.FaceVerdict]:
        if 0 <= self._leg < len(self._tour):
            return self._tour[self._leg]
        return None

    def resume(self) -> None:
        """Explicitly un-suspend. Nothing else may do this.

        The goal is deliberately forgotten and `_t_goto` reset, so APPROACH
        re-issues on its next step. An ESTOP clears the node's goal
        (`control_node_v3` `cancel` and the estop path both do), so a mission
        that resumed believing its goto was still live would sit waiting for
        an arrival that nothing is driving toward.
        """
        if self.state != S_SUSPENDED:
            return
        self.state = self._resume_to
        self._goal = None
        self._t_goto = -float("inf")
        self._note = "resumed"

    def describe(self) -> Dict[str, Any]:
        return {"state": self.state, "face": self.face, "leg": self._leg,
                "faces": len(self._tour), "visited": len(self.visited),
                "goal": (None if self._goal is None
                         else [round(self._goal[0], 3),
                               round(self._goal[1], 3)]),
                "note": self._note}

    def is_visited(self, centre: Sequence[float]) -> bool:
        """Pose keyed, with a tolerance. See VISITED_TOL_M for both failure
        directions."""
        c = np.asarray(centre, dtype=np.float64)
        for v in self.visited:
            if float(np.linalg.norm(c - np.asarray(v))) <= self.visited_tol_m:
                return True
        return False

    def mark_visited(self, centre: Sequence[float],
                     payload: str = "") -> None:
        self.visited.append((float(centre[0]), float(centre[1]),
                             float(centre[2])))
        if payload:
            self.payloads.append(payload)

    # --------------------------------------------------------------- step

    def step(self, obs: Observation) -> Intent:
        """One observation in, one intent out. Never blocks, never raises."""
        # -- the operator outranks everything, checked FIRST ---------------
        if obs.estopped or obs.mode in OPERATOR_MODES:
            if self.state != S_SUSPENDED:
                self._resume_to = (S_SEARCH if self.state in
                                   (S_LOG, S_EXHAUSTED) else self.state)
                self.state = S_SUSPENDED
                self._note = ("estopped" if obs.estopped
                              else f"operator took {obs.mode}")
            # Nothing is emitted. Emitting `cancel` here would set IDLE under
            # an operator who is holding MANUAL, which is fighting them.
            return Intent(I_NONE, note=f"suspended: {self._note}")
        if self.state == S_SUSPENDED:
            # The operator let go, and resuming is still an explicit call.
            return Intent(I_NONE, note="suspended, waiting for resume()")

        h = {S_SEARCH: self._search, S_CANDIDATE: self._candidate,
             S_PLAN_FACES: self._plan_faces, S_APPROACH: self._approach,
             S_ALIGN: self._align, S_READ: self._read,
             S_LOG: self._log_state, S_EXHAUSTED: self._exhausted}[self.state]
        return h(obs)

    def _to(self, state: str, t: float) -> None:
        self.state = state
        self._t_state = float(t)

    # ------------------------------------------------------------- states

    def _search(self, obs: Observation) -> Intent:
        """Wait for a box worth going to."""
        f = obs.fix
        if f is None or not f.ok or f.box is None:
            return Intent(I_NONE, note="searching")
        c = f.box.centre
        if self.is_visited(c):
            return Intent(I_NONE, note="box already visited",
                          reason="already-visited")
        if obs.geofence is not None and getattr(obs.geofence, "type",
                                                "none") != "none" \
                and not obs.geofence.contains(c[0], c[1]):
            # Marked visited on purpose. A box outside the fence will never
            # become reachable, and re-evaluating it every frame is exactly
            # the infinite loop REALSENSE_PLAN 2.6 warns about.
            self.mark_visited(c)
            rec = self._record(f, "box is outside the geofence", [])
            return Intent(I_LOG, reason="outside-geofence", record=rec,
                          note="box is outside the geofence")
        self._fix, self._box = f, f.box
        self._t_candidate = obs.t
        self._to(S_CANDIDATE, obs.t)
        return Intent(I_NONE, note="candidate box")

    def _candidate(self, obs: Observation) -> Intent:
        """A box, and the maps needed to plan against it."""
        if obs.world is None:
            if obs.t - self._t_candidate >= self.candidate_timeout_s:
                self._abandon(obs, "no map to plan against")
                return Intent(I_LOG, reason="no-map",
                              record=self.log[-1], note="no map")
            return Intent(I_NONE, note="waiting for a map")
        self._to(S_PLAN_FACES, obs.t)
        return Intent(I_NONE, note="planning faces")

    def _plan_faces(self, obs: Observation) -> Intent:
        """The tour, or a named reason there is not one.

        ONE geodesic flood answers reachability and ordering for all five
        faces at once - `plan_inspection` anchors it at the TANK so
        `rf.dist[cell]` is the drive distance and an infinite entry is the
        unreachable test. `plan_calls` is counted so a test can assert the
        mission is not rebuilding it per face.
        """
        assert self._box is not None
        self.plan_calls += 1
        verdicts, note = BI.plan_inspection(
            self._box, obs.world, obs.tank_xy, spec=self.spec,
            cloud_points=obs.cloud_points, geofence=obs.geofence,
            through_unknown=self.through_unknown)
        self._tour = BI.inspectable(verdicts)
        self._rejected = [v for v in verdicts if not v.ok]
        self._leg = 0
        if not self._tour:
            self._to(S_EXHAUSTED, obs.t)
            return Intent(I_NONE, note=note or "no face is inspectable")
        self._to(S_APPROACH, obs.t)
        self._t_goto = -float("inf")
        return self._issue_goto(obs, "first face")

    def _approach(self, obs: Observation) -> Intent:
        """Drive to the STANDOFF, and keep re-fixing while doing it."""
        v = self._current
        if v is None:                                # nothing left to try
            self._to(S_EXHAUSTED, obs.t)
            return Intent(I_NONE, note="tour exhausted")

        if obs.arrived:
            self._to(S_ALIGN, obs.t)
            return Intent(I_ALIGN, face=v.face.name, note="arrived, aligning")
        if obs.stalled:
            return self._next_face(obs, "stall_watch declared a stall on the "
                                        "way to this face")
        if obs.goal_failed:
            return self._next_face(obs, obs.goal_reason
                                   or "the node refused or lost the goal")
        if obs.t - self._t_state >= self.approach_timeout_s:
            return self._next_face(obs, f"approach timed out after "
                                        f"{self.approach_timeout_s:.0f} s")

        # -- rule 2: re-fix, because the box gets better as the tank closes
        if (obs.fix is not None and obs.fix.ok and obs.fix.box is not None
                and obs.t - self._t_goto >= self.refix_period_s
                and self._same_box(obs.fix.box)):
            return self._refix(obs)
        return Intent(I_NONE, face=v.face.name, note="approaching")

    def _align(self, obs: Observation) -> Intent:
        v = self._current
        if v is None:
            self._to(S_EXHAUSTED, obs.t)
            return Intent(I_NONE, note="tour exhausted")
        # None means there is no gimbal to aim, which is the robot's state
        # today. A fixed camera is aligned by construction and must not stall
        # the mission waiting for a servo that does not exist.
        if obs.aligned is None or obs.aligned:
            self._to(S_READ, obs.t)
            return Intent(I_READ, face=v.face.name, note="reading")
        if obs.t - self._t_state >= self.align_timeout_s:
            return self._next_face(obs, f"could not align on this face in "
                                        f"{self.align_timeout_s:.0f} s")
        return Intent(I_ALIGN, face=v.face.name, note="aligning")

    def _read(self, obs: Observation) -> Intent:
        v = self._current
        if v is None:
            self._to(S_EXHAUSTED, obs.t)
            return Intent(I_NONE, note="tour exhausted")
        if obs.decoded:
            self._to(S_LOG, obs.t)
            return self._log_state(obs)
        if obs.t - self._t_state >= self.read_timeout_s:
            return self._next_face(obs, f"no code read on this face in "
                                        f"{self.read_timeout_s:.0f} s")
        return Intent(I_READ, face=v.face.name, note="reading")

    def _log_state(self, obs: Observation) -> Intent:
        """A successful read. Record it, mark the box, back to SEARCH."""
        v = self._current
        payload = obs.decoded or ""
        rec = self._record(self._fix, "", self._rejected, payload=payload,
                           face=("" if v is None else v.face.name))
        if self._box is not None:
            self.mark_visited(self._box.centre, payload)
        self._reset_box()
        self._to(S_SEARCH, obs.t)
        return Intent(I_LOG, reason="", record=rec, note="read and logged")

    def _exhausted(self, obs: Observation) -> Intent:
        """Every face tried or refused. Log the REASONS and move on.

        REALSENSE_PLAN 11.6: *"The per-face rejection reasons are the most
        valuable thing this machine produces."* A bare UNREAD is not
        actionable and this is why nothing is dropped from the verdict list.
        """
        self._abandon(obs, "no face could be read")
        return Intent(I_LOG, reason="unread", record=self.log[-1],
                      note="seen, UNREAD")

    # ------------------------------------------------------------- helpers

    def _issue_goto(self, obs: Observation, why: str) -> Intent:
        v = self._current
        if v is None or v.standoff_xy is None:       # pragma: no cover
            return self._next_face(obs, "verdict carried no standoff")
        # RULE 1, and it is one line: the goal IS the standoff.
        self._goal = (float(v.standoff_xy[0]), float(v.standoff_xy[1]))
        self._t_goto = obs.t
        return Intent(I_GOTO, x=self._goal[0], y=self._goal[1],
                      face=v.face.name, note=why)

    def _refix(self, obs: Observation) -> Intent:
        """Re-plan against the newest fix and re-issue if the goal moved.

        The SAME face is kept if it is still inspectable, so a re-fix improves
        the standoff without restarting the tour. If the newest fix says the
        face is no longer reachable, that is a real answer and the tour moves
        on with the reason it was given.
        """
        assert obs.fix is not None and obs.fix.box is not None
        want = self.face
        self.plan_calls += 1
        verdicts, _ = BI.plan_inspection(
            obs.fix.box, obs.world, obs.tank_xy, spec=self.spec,
            cloud_points=obs.cloud_points, geofence=obs.geofence,
            through_unknown=self.through_unknown)
        ok = BI.inspectable(verdicts)
        same = [v for v in ok if v.face.name == want]
        if not same:
            why = next((v.reason for v in verdicts
                        if v.face.name == want and not v.ok),
                       "the re-fix dropped this face")
            self._fix, self._box = obs.fix, obs.fix.box
            self._tour = ok
            self._rejected = [v for v in verdicts if not v.ok]
            self._leg = 0
            if not self._tour:
                self._to(S_EXHAUSTED, obs.t)
                return Intent(I_NONE, reason=why, note="re-fix left no face")
            self._t_goto = -float("inf")
            return self._issue_goto(obs, f"re-fix dropped {want}: {why}")

        # Keep the tour order, swap in the improved verdicts.
        self._fix, self._box = obs.fix, obs.fix.box
        self._tour = ok
        self._rejected = [v for v in verdicts if not v.ok]
        self._leg = ok.index(same[0])
        new = same[0].standoff_xy
        moved = (float("inf") if self._goal is None
                 else math.hypot(new[0] - self._goal[0],
                                 new[1] - self._goal[1]))
        if moved < REFIX_MIN_MOVE_M:
            # Under one plan cell the route cannot change, so re-issuing buys
            # nothing and costs a geodesic rebuild on the node.
            self._t_goto = obs.t
            return Intent(I_NONE, face=want,
                          note=f"re-fix moved the standoff {moved * 100:.0f} "
                               f"mm, under one plan cell")
        return self._issue_goto(obs, f"re-fix moved the standoff "
                                     f"{moved * 100:.0f} mm")

    def _same_box(self, box: BI.OrientedBox) -> bool:
        """Is this fix the box we are already approaching.

        Same tolerance as the visited set and for the same reason: two
        readings of one box differ by the fit's own centre error, and two
        different boxes do not. A DIFFERENT box appearing mid-approach is not
        a re-fix and must not silently redirect the tank.
        """
        if self._box is None:
            return False
        a = np.asarray(box.centre, dtype=np.float64)
        b = np.asarray(self._box.centre, dtype=np.float64)
        return float(np.linalg.norm(a - b)) <= self.visited_tol_m

    def _next_face(self, obs: Observation, why: str) -> Intent:
        """Give up on this face, keep its reason, try the next."""
        v = self._current
        if v is not None:
            v.reason = why                           # the audit trail
            self._rejected.append(v)
        self._leg += 1
        if self._leg >= len(self._tour):
            self._to(S_EXHAUSTED, obs.t)
            return Intent(I_NONE, reason=why, note="no faces left")
        self._to(S_APPROACH, obs.t)
        self._t_goto = -float("inf")
        return self._issue_goto(obs, f"previous face gave up: {why}")

    def _abandon(self, obs: Observation, why: str) -> None:
        rec = self._record(self._fix, why, self._rejected)
        if self._box is not None:
            # Marked visited even though it was never read. REALSENSE_PLAN
            # 2.6: an unreadable box that is not marked becomes an infinite
            # loop. The record says UNREAD, so nothing is being hidden.
            self.mark_visited(self._box.centre)
        self._reset_box()
        self._to(S_SEARCH, obs.t)

    def _reset_box(self) -> None:
        self._box, self._fix = None, None
        self._tour, self._rejected = [], []
        self._leg, self._goal = 0, None
        self._t_goto = -float("inf")

    def _record(self, fix: Optional[BoxFix], why: str,
                rejected: Sequence[BI.FaceVerdict], *,
                payload: str = "", face: str = "") -> Dict[str, Any]:
        """The audit record, appended to `self.log` and returned.

        REALSENSE_PLAN 2.5 requires a record that can be reviewed later,
        because *"a wrong read that cannot be reviewed is worse than a missing
        one"*, and 11.6 requires the per-face reasons. Both are here, and the
        timestamp field is NAMED for its clock.
        """
        rec: Dict[str, Any] = {
            "read": bool(payload), "payload": payload, "face": face,
            "reason": why,
            "faces": [v.as_dict() for v in rejected],
            "box": None if fix is None else fix.as_dict(),
        }
        self.log.append(rec)
        return rec


# --------------------------------------------------------------------------
# the adapter: intents to commands, and the only place a dict is built
# --------------------------------------------------------------------------

def to_command(intent: Intent) -> Optional[Dict[str, Any]]:
    """An intent as a `tank_api.CommandQueue` command, or None.

    The surface is `control_node_v3._handle`: `{"cmd": "goto", "x": X,
    "y": Y}` reaches `_cmd_goto`, which plans, sets the goal and switches to
    AUTO, and `{"cmd": "cancel"}` clears the goal and returns to IDLE. Nothing
    else is emitted, and in particular the mission never sets a mode, changes
    the config or touches the geofence - the operator owns all three.
    """
    if intent.kind == I_GOTO and intent.x is not None:
        return {"cmd": "goto", "x": float(intent.x), "y": float(intent.y)}
    if intent.kind == I_CANCEL:
        return {"cmd": "cancel"}
    return None


class MissionAdapter:
    """The one-line host hook: `adapter.step(obs)` and the queue does the rest.

    Deliberately trivial, and it holds the ONLY reference to anything with I/O
    in it. `control_node_v3` can host the whole mission with

        self.box_mission = MissionAdapter(BoxMission(), self.cmdq)
        ...
        intent = self.box_mission.step(obs)      # OFF the control thread

    and nothing above this line ever learns that a CommandQueue exists.

    NOT hosted anywhere yet, on purpose: `control_node_v3.py` is owned by
    another work package. Every piece it would need is a value or a pure call.
    """

    def __init__(self, mission: BoxMission, queue: CommandQueue,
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


__all__ = ["BoxMission", "Intent", "MissionAdapter", "Observation",
           "to_command",
           "STATES", "INTENTS", "OPERATOR_MODES",
           "S_SEARCH", "S_CANDIDATE", "S_PLAN_FACES", "S_APPROACH", "S_ALIGN",
           "S_READ", "S_LOG", "S_EXHAUSTED", "S_SUSPENDED",
           "I_NONE", "I_GOTO", "I_CANCEL", "I_ALIGN", "I_READ", "I_LOG",
           "REFIX_PERIOD_S", "REFIX_MIN_MOVE_M", "VISITED_TOL_M",
           "APPROACH_TIMEOUT_S", "ALIGN_TIMEOUT_S", "READ_TIMEOUT_S",
           "CANDIDATE_TIMEOUT_S"]
