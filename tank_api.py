"""tank_api.py - the boundary between the 50 Hz control loop and any frontend.

This is CONTROL_API.md rules 1 and 2, made concrete:

    rule 1  the control loop owns no interface. It reads a CommandQueue and
            writes a Snapshot. It never prints, never parses argv mid-run and
            has never heard of a socket.
    rule 2  nothing operational lives in argv. Every value an operator might
            want to change while the tank is moving lives in RuntimeConfig,
            which has a setter and a lock.

Nothing in this file imports numpy, torch, ROS or smbus. It is pure stdlib so
it can be unit tested anywhere, and so the web server can depend on it without
dragging the robot in.

THE SPEED CONTROL IS TIME DILATION, NOT A CAP.

The obvious way to build a max-speed slider is to clamp wheel speed. That is
the exact mistake CLAUDE.md section 11.4 records: the safety layer scales
AFTER the policy has decided, so with the policy railed the steering
differential collapsed to 1% of output and the tank could not turn.

So `RuntimeConfig.speed_scale` does not clamp anything. It sets

    k = 1 / speed_scale

and the loop runs k times slower while dividing every commanded velocity by k.
Per-step displacement is then identical to what the policy trained on:

    (v_policy / k) x (k / 50) = v_policy / 50

The policy never saturates, the differential is untouched, and distances stay
in real metres. Half speed means half speed, exactly, with no behaviour change.

`max_wheel_radps` still exists and still clamps, but it is a SAFETY ceiling
(and it is applied by safety.py, which scales both wheels together). It is not
the speed control. Keep it at or below 8.18: above that the bridge clips each
wheel independently and destroys the differential.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# the deployed policy
# ---------------------------------------------------------------------------

# THE ONE PLACE THE DEPLOYED CHECKPOINT IS NAMED. Import it; do not retype it.
#
# This constant exists because the same mistake has now been made three
# times, and every time it was silent. CLAUDE.md 15.3 item 4 had run_tank.sh
# pointing at a retired TREE; 18.1 had control_node_v3 and sim_server still
# defaulting to the superseded model_1300 after run_tank.sh had been bumped;
# 20.26 had thirteen bench scripts naming a retired tree in their usage
# blocks. Nothing raised in any of them, because a stale name is still a
# VALID name: every checkpoint since 2026-08-21 is 258-dim, so a stale
# default loads strict=True, prints the usual banner, and drives a worse
# policy with no error to notice.
#
# 2026-11-05: THE MID-360 MODEL, checkpoints/2026-11-05_21-37-48/model_1999.pt,
# ON INSTRUCTION ("the latest model that was trained, wired into everything").
#
# NOT the August model_1999 (checkpoints/2026-08-18_23-05-45 and
# 2026-08-23_04-00-45). Same file name, different run: name this one by its
# run folder. It trained on commit 4099f84, clean tree, the sim matched to
# the Mid-360 (CLAUDE.md 41) and to the motor chain with the push
# (CLAUDE.md 43). It is two runs end to end: the RTX laptop from scratch to
# iteration 937 (checkpoints/2026-11-04_23-35-09/model_900.pt, sha256
# 339f7dcb...), then Colab's A100 resumed model_900 at start level 3 for
# 1100 more, to 1999. sha256 476008e9.... The contract is model_4000's:
#
#   infos["tank"] = {"gimbal": "off", "obs_dim": 258, "n_act": 2,
#                    "max_level": 4, "room_min_m": 1.8, "room_max_m": 7.5}
#
# so the node loads it with no other change. It needs cmd_lead ON, the
# default: it trained on that chain, and model_4000 did not.
#
# From the Colab event file: mean_level 3.97 from iteration 1000 to the end,
# reward flat at 37 to 56, the same early flattening as every run before it.
#
# GRADED FROZEN 2026-11-05 on the Mac, play_v2_deadband.py, 64 episodes,
# 32 envs on cpu, deterministic mean action, curriculum frozen, randomised,
# seed 7, on this tree (the sim is byte-identical to 4099f84):
#
#   level 3                      model_900   model_1999    bar
#   success                         89.1%       95.3%
#   stuck (wedged, terminal)         7.8%        4.7%
#   timeout                          3.1%        0.0%
#   episodes touching anything      15.6%        7.8%      under 10%
#   goals : contacts               12.22:1     37.83:1     D3 >= 3.0
#   goals per episode                3.44        3.55
#   min clearance p50               0.117       0.147 m
#   yaw sign changes / m             1.38        1.15      the dither meter
#   approach decelerates            77.0%       53.8%
#
#   level 4, its ceiling         model_900   model_1999    bar
#   success                         78.1%       85.9%
#   stuck / timeout              6.2 / 15.6%  3.1 / 10.9%
#   episodes touching anything      23.4%       15.6%
#   goals : contacts                4.83:1      6.94:1     D4 >= 2.5
#   goals per episode                3.17        3.69
#   yaw sign changes / m             2.89        2.19
#
# Better on everything but the slowing on approach. At level 4 one episode
# in six still touches something, so keep it in sight. NOT comparable to the
# model_4000 and model_3400 table below: that was graded on the L2 sim, and
# this sim sees far less (CLAUDE.md 41: an obstacle ahead first appears at
# about 0.8 m, not 2.9).
#
# NOT DRIVEN. The robot has no chain that runs a policy on the Mid-360 yet
# (run_tank.sh --lidar none refuses goals), so this constant is what the
# node WILL load, not something that has moved the AMR.
#
# 2026-10-15: BACK TO model_4000, ON INSTRUCTION, BECAUSE THE CAMERA IS GONE.
#
# Pranav removed the Intel D455 from the AMR on 2026-10-15 and asked that the
# deployed policy be the best one that never used it. model_3400's contract
# needs the camera: it trained with the camera low channel live (CLAUDE.md
# 28.3) and with two outputs that aim a gimbal. On a camera-less AMR those
# inputs read "clear" on every step and the aim outputs go nowhere, which is
# section 22's shape - a policy shown a different world from the one it
# trained in. model_4000 trained with that channel OFF on both sides and has
# no gimbal, which is the AMR as it now is. control_node_v3 reads the 258
# inputs and configures the stack in gimbal mode `off` by itself.
#
# Between the two camera-less checkpoints (both 258 inputs, 2 actions),
# measured 2026-10-15 on every drive log of each whose control loop ran at
# 43.5 to 50 Hz (a stalled loop measures the stall, not the policy):
#
#                          model_3000              model_4000
#   drives, distance       8, 207 m                3, 66 m
#   goals reached          40 of 70 (57%)          13 of 22 (59%)
#   rotation per metre     123 deg/m               117 deg/m
#   overshoot, median      18-56 deg on 6 drives,  5, 12, 21 deg
#                          1 deg on a 7th
#
# A tie on goals and rotation, lower overshoot on model_4000, and it trained
# in the section 25 rooms (1.8 to 7.5 m) where model_3000 never saw a room
# narrower than 3.0 m against a real 2.44 m corridor. Small samples on
# different days and layouts: read it as "at least as good", not as a
# measured win. model_4000's two bad drives (1 of 4 and 0 of 5 goals) ran
# with the loop stalled at 31 and 21 Hz, the second with the camera live.
#
# Everything below about model_3400 is kept as the record of why it was
# deployed from 2026-09-09 to 2026-10-15. Its sim grading beat model_4000
# with the camera and gimbal live; it is not the contract of this AMR now.
#
# checkpoints/2026-09-09_04-44-42/model_3400.pt is the FIRST policy that AIMS
# THE CAMERA, and that is the whole reason it supersedes model_4000. It is a
# different CONTRACT, not merely newer weights, and that is the thing to hold
# on to when reading anything above:
#
#   model_4000      258 inputs, 2 actions      v, w
#   model_3400      263 inputs, 4 actions      v, w, pan, tilt
#
# The extra five inputs are gimbal.obs_block - sin/cos of pan, normalised
# tilt, and both ACHIEVED rates - and the two extra actions are a RATE
# command on the camera, integrated one policy period at a time by
# gimbal.action_to_target. HANDOFF_GIMBAL section 1 is the design.
#
# Trained FROM SCRATCH in the learned-aiming mode rather than resumed off a
# scripted phase A: mean_level 0.82 and noise_std 0.378 over iterations
# 0-99 are a fresh run, not a warm start off a policy already at the cap.
# HANDOFF_GIMBAL section 5 offered the resume as the cheaper path; this run
# did not need it.
#
# THE RUN RECORDS ITS OWN CONTRACT, so nothing downstream has to infer it:
#
#   infos["tank"] = {"gimbal": "learned", "obs_dim": 263, "n_act": 4,
#                    "max_level": 4, "room_min_m": 1.8, "room_max_m": 7.5}
#
# control_node_v3.checkpoint_gimbal_mode reads that and configures the whole
# stack from it, so bumping this constant is the only edit a gimbal
# checkpoint needs. A 263-dim file with NO recorded mode would be assumed
# LEARNED and said out loud; this one does not reach that branch.
#
# It also trained against MEASURED gimbal limits rather than the placeholders
# HANDOFF_GIMBAL section 3 records as unmeasured: the event file carries
# gimbal_limits_measured 1 and pan rate 279.55 deg/s, which is
# tank_gimbal_calib.json of 2026-09-07. control_node_v3 calls
# gimbal.load_calibration() at startup, so the robot uses the same numbers.
#
# Measured from the two runs' own event files, model_3400 over iterations
# 3300-3405 against model_4000 over 3900-4016, both AT their level-4 cap and
# both on the section 25 rooms:
#
#                      model_4000    model_3400
#   mean_level             3.95          3.96      both at the cap
#   success_rate          82.1%         87.2%
#   bump_rate             17.5%         14.7%
#   goals_reached          3.39          3.50
#   Reward / progress     0.143         0.149
#   Reward / look           n/a         0.024      the aiming term
#
# Better on every comparable metric while carrying two more action
# dimensions. Do NOT compare mean_reward across the two: 46.3 against 71.3
# is mostly W_LOOK, a term the older contract does not have.
#
# Flat from about iteration 2000 - success, bump and progress all move
# inside iteration noise after it - so 2500 through 3400 are equivalent and
# 3400 is simply the newest. The run stopped at 3405 without writing a final
# checkpoint, the same shape as 15.1 and model_4000's own 4016, and it does
# not matter on a curve that has been flat for 1400 iterations.
#
# GRADED FROZEN 2026-09-09, level 3, 64 episodes, 32 envs, deterministic
# mean action, curriculum frozen - against model_4000 run identically on the
# same tool the same day, which is the only way these numbers mean anything
# (25.6: two figures are not comparable because they share a name):
#
#                            model_4000   model_3400    bar
#   success                      87.5%       93.8%
#   stuck (wedged, terminal)     12.5%        4.7%
#   episodes touching anything   14.1%        7.8%      under 10%
#   goals : contacts            15.14:1     26.22:1     D3 >= 3.0
#   goals per episode             3.31        3.69
#   min clearance p50            0.156       0.194 m
#   yaw sign changes / m          1.59        1.90      the dither meter
#
# It is the first checkpoint to clear the CONTACT bar at level 3 since
# model_1999 (CLAUDE.md 18), and it clears it while model_4000 does not.
#
# The one number that went the wrong way is the dither meter, 1.59 -> 1.90
# flips per metre. Not diagnosed: it is a body-yaw measure and the new terms
# are about the camera, so the obvious story (the policy yaws the chassis to
# help the camera look) is a STORY. Six hypotheses on this project have
# already been killed by a measurement after a story fitted perfectly. If it
# matters, measure it before repricing anything.
#
# Grade with play_v2_deadband.py, not play_v2.py, or the dither number is
# not comparable to anything (25.6). Its --gimbal defaults to `off`, not
# `auto`, so a 263-dim checkpoint needs `--gimbal learned` spelled out; it
# fails loudly by size if you forget.
#
# NOT DRIVEN. Nothing in this bump has touched hardware.
#
# Relative on purpose: the tree moves between the Jetson, the Mac and Colab,
# and an absolute path is the 20.26 failure with a different prefix. Callers
# resolve it against the repo root with deployed_ckpt_path().
DEPLOYED_CKPT = "checkpoints/2026-11-05_21-37-48/model_1999.pt"


def deployed_ckpt_path(repo_root: str = "") -> str:
    """`DEPLOYED_CKPT` resolved against the repo root, absolute.

    Bare `DEPLOYED_CKPT` only resolves when the process happens to have been
    started from the repo root, and `run_tank.sh` is the only launcher that
    guarantees that. Anything invoked from elsewhere - a systemd unit, a
    bench script, a Colab cell - would get a path that does not exist, and
    the failure lands as "checkpoint not found" rather than "you launched
    from the wrong directory".
    """
    root = repo_root or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, DEPLOYED_CKPT)


# WHERE A CHECKPOINT RECORDS WHAT IT IS, and there is one spelling of it.
#
# rsl_rl's `OnPolicyRunner.save(path, infos=None)` stores whatever it is
# handed under the top-level key "infos" and never looks at it again, so it
# is the slot a run can use to write down its own contract.
# `train_v2.install_run_metadata` fills it and `control_node_v3
# .checkpoint_gimbal_mode` reads it, on two machines that never run the same
# file - the writer needs rsl_rl and the reader needs a Jetson, so neither
# can import the other. This constant is in `tank_api` because it is the one
# module both of them already import and it pulls in nothing heavier than
# the standard library.
#
# WHY IT IS NAMESPACED. "infos" is rsl_rl's generic slot, not ours: a future
# caller passing its own infos through would otherwise collide with these
# keys, and the collision would look like a checkpoint that trained under a
# contract it did not. One key, one dict, nothing else touched.
#
# The contract this exists for is the gimbal: an `off` checkpoint is 258 dims
# wide and a gimbal one is 263, so the WIDTH already separates those two - but
# `scripted` and `learned` are BOTH 263, they differ only in WHO AIMS, and no
# weight in the file can tell them apart. Without this the node has to guess.
CKPT_META_KEY = "tank"


# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------

MODE_IDLE = "IDLE"
MODE_MANUAL = "MANUAL"
MODE_AUTO = "AUTO"
MODE_EXPLORE = "EXPLORE"
MODE_ESTOP = "ESTOP"

MODES = (MODE_IDLE, MODE_MANUAL, MODE_AUTO, MODE_EXPLORE, MODE_ESTOP)

# Teleop fails by the network going away while the last command was "full
# speed ahead". No drive command for this long and the wheels go to zero.
MANUAL_HEARTBEAT_S = 0.30


# ---------------------------------------------------------------------------
# geofence
# ---------------------------------------------------------------------------

@dataclass
class Geofence:
    """Containment. A circle is what testing uses, a polygon is what real
    rooms are, and both are supported from the start because adding polygons
    later means touching the planner, the explorer and the UI at once."""

    type: str = "none"                       # "none" | "circle" | "polygon"
    cx: float = 0.0
    cy: float = 0.0
    r: float = 4.0
    points: List[Tuple[float, float]] = field(default_factory=list)

    def contains(self, x: float, y: float) -> bool:
        if self.type == "circle":
            return math.hypot(x - self.cx, y - self.cy) <= self.r
        if self.type == "polygon":
            return _point_in_polygon(x, y, self.points)
        return True

    def to_json(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"type": self.type}
        if self.type == "circle":
            d.update(cx=self.cx, cy=self.cy, r=self.r)
        elif self.type == "polygon":
            d["points"] = [[float(p[0]), float(p[1])] for p in self.points]
        return d

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Geofence":
        t = str(d.get("type", "none"))
        if t == "circle":
            r = float(d.get("r", 4.0))
            if r <= 0.0:
                raise ValueError("circle geofence needs r > 0")
            return Geofence(type="circle", cx=float(d.get("cx", 0.0)),
                            cy=float(d.get("cy", 0.0)), r=r)
        if t == "polygon":
            pts = [(float(p[0]), float(p[1])) for p in d.get("points", [])]
            if len(pts) < 3:
                raise ValueError("a polygon geofence needs at least 3 points")
            return Geofence(type="polygon", points=pts)
        if t == "none":
            return Geofence(type="none")
        raise ValueError(f"unknown geofence type {t!r}")


def _point_in_polygon(x: float, y: float, pts) -> bool:
    """Ray casting. Points exactly on an edge may fall either way, which is
    fine for a containment fence several metres across."""
    n = len(pts)
    if n < 3:
        return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y):
            xc = (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi
            if x < xc:
                inside = not inside
        j = i
    return inside


# ---------------------------------------------------------------------------
# runtime config
# ---------------------------------------------------------------------------

# Below this the loop period gets long enough that the policy's own EMA and the
# actuator time constants stop matching what it trained on. 0.2 is 6.2 cm/s,
# which is slower than anyone actually wants.
MIN_SPEED_SCALE = 0.20
MAX_SPEED_SCALE = 1.00

# The top of the board's LINEAR command region. Above it motor_bridge clips
# each wheel independently, which straightens out turns exactly when the tank
# is moving fastest - CLAUDE.md section 11.5.
WHEEL_CEILING_RADPS = 8.18


@dataclass
class RuntimeConfig:
    """Everything an operator can change while the tank is running.

    Read it through `snapshot()`; change it through `update()`. Both take the
    lock, so the 50 Hz loop never sees a half-applied change.
    """

    speed_scale: float = 1.0            # 1.0 = trained speed, see module docs
    max_wheel_radps: float = 8.18       # SAFETY ceiling, not the speed control
    arrival_radius: float = 0.25        # 0.15 is unreachable, CLAUDE.md 11.1
    # 0.30, DERIVED, and this is the value that actually reaches the robot.
    # CLAUDE.md 16.3 raised SafetyConfig.stop_distance 0.25 -> 0.30 and it
    # NEVER TOOK EFFECT: control_node_v3 builds SafetyConfig with
    # `stop_distance=c["stop_distance"]` from here and re-writes it from this
    # snapshot every step, so the SafetyConfig default is dead code and this
    # 0.25 won. Every drive log since reads 0.25. That is CLAUDE.md 18.1
    # again - version-bumping one caller is not version-bumping the project.
    #
    # THE ARITHMETIC, on the CORRECTED coast (16.1 cut STOPPING_DISTANCE_M
    # 0.164 -> 0.0939, so 16.3's own justification - "worst measured coast is
    # 0.205 m" - was measuring FAST-LIO's lag, not the chassis):
    #
    #   rays are cast from the SENSOR, and the collision envelope's front
    #   face sits 0.5 * LENGTH_M - LIDAR_AHEAD_OF_CHASSIS_CENTRE_M
    #   = 0.1524 - 0.0900 = 0.0624 m ahead of it, so a forward ray reading R
    #   means R - 0.062 m of air in front of the bumper
    #
    #   worst-case coast, STOPPING_DISTANCE_M x RAND_TAU_SCALE[1]   0.1315 m
    #   reaction over a 120 ms stale ray at V_MAX                   0.0372 m
    #   needed in front of the bumper                               0.1686 m
    #   => minimum honest ray threshold                             0.2310 m
    #
    #   0.25 leaves 19 mm of margin. 0.30 leaves 69 mm.
    #
    # AND IT REFUSES NOTHING. The forward arc is +/-45 deg, so a gap's frames
    # leave the arc before the tank is close enough to trip on them: 0.42 m
    # for a 0.6 m gap, 0.64 m for a doorway. Nothing down to 0.6 m wide can
    # trip a 0.30 m forward stop.
    #
    # It also matches what the sensor can SEE. A 7 cm object is invisible
    # inside 0.32 m (the beam geometry in ray_extractor_v2._visibility), so
    # 0.30 fires essentially the moment a short obstacle becomes visible;
    # going lower spends visibility the tank does not have.
    #
    # The response is mild - safety.py case 5 removes the forward component
    # and KEEPS the pivot - so erring high costs a slower approach, while
    # erring low costs a contact. Hence 0.30 rather than 0.25.
    stop_distance: float = 0.30
    plan_through_unknown: bool = True   # else the tank can never enter new space
    geofence: Geofence = field(default_factory=Geofence)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._rev = 0

    # -- access -------------------------------------------------------------

    def _as_dict(self) -> Dict[str, Any]:
        return {"speed_scale": self.speed_scale,
                "max_wheel_radps": self.max_wheel_radps,
                "arrival_radius": self.arrival_radius,
                "stop_distance": self.stop_distance,
                "plan_through_unknown": self.plan_through_unknown,
                "geofence": self.geofence.to_json(),
                "rev": self._rev}

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._as_dict()

    @property
    def rev(self) -> int:
        with self._lock:
            return self._rev

    def update(self, **kw) -> Dict[str, Any]:
        """Apply validated changes. Raises ValueError on an out-of-range value
        rather than silently clamping, because a UI that asked for something
        impossible needs to be told, not humoured.

        All-or-nothing: the values are validated into locals first, so a bad
        key cannot leave half a change applied.
        """
        staged: Dict[str, Any] = {}
        for key, val in kw.items():
            if val is None:
                continue
            if key == "speed_scale":
                v = float(val)
                if not (MIN_SPEED_SCALE <= v <= MAX_SPEED_SCALE):
                    raise ValueError(
                        f"speed_scale must be {MIN_SPEED_SCALE}..{MAX_SPEED_SCALE}")
                staged[key] = v
            elif key == "max_wheel_radps":
                v = float(val)
                if not (0.5 <= v <= WHEEL_CEILING_RADPS):
                    raise ValueError(
                        f"max_wheel_radps must be 0.5..{WHEEL_CEILING_RADPS}")
                staged[key] = v
            elif key == "arrival_radius":
                v = float(val)
                if not (0.10 <= v <= 1.0):
                    raise ValueError("arrival_radius must be 0.10..1.0")
                staged[key] = v
            elif key == "stop_distance":
                v = float(val)
                if not (0.05 <= v <= 1.0):
                    raise ValueError("stop_distance must be 0.05..1.0")
                staged[key] = v
            elif key == "plan_through_unknown":
                staged[key] = bool(val)
            elif key == "geofence":
                staged[key] = (val if isinstance(val, Geofence)
                               else Geofence.from_json(val))
            else:
                raise ValueError(f"unknown config key {key!r}")

        with self._lock:
            for key, val in staged.items():
                setattr(self, key, val)
            self._rev += 1
            return self._as_dict()

    # -- the speed control --------------------------------------------------

    @property
    def time_scale(self) -> float:
        """k. The loop runs k times slower and divides velocities by k."""
        with self._lock:
            return 1.0 / max(self.speed_scale, 1e-6)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

@dataclass
class Ack:
    ok: bool
    cmd: str = ""
    id: Optional[Any] = None
    reason: str = ""
    data: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"type": "ack", "ok": self.ok, "cmd": self.cmd}
        if self.id is not None:
            d["id"] = self.id
        if self.reason:
            d["reason"] = self.reason
        if self.data:
            d.update(self.data)
        return d


class CommandQueue:
    """Many producers (web clients), one consumer (the control loop).

    Bounded, and it drops the OLDEST on overflow. A backlog of stale drive
    commands is worse than useless: replaying them after a network stall drives
    the tank on intent that is seconds out of date.
    """

    def __init__(self, maxlen: int = 256):
        self._q: Deque[Tuple[Dict[str, Any], Optional[Callable]]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.dropped = 0

    def push(self, cmd: Dict[str, Any], reply: Optional[Callable] = None) -> None:
        with self._lock:
            if len(self._q) == self._q.maxlen:
                self.dropped += 1
            self._q.append((cmd, reply))

    def drain(self) -> List[Tuple[Dict[str, Any], Optional[Callable]]]:
        with self._lock:
            out = list(self._q)
            self._q.clear()
        return out

    def __len__(self) -> int:
        with self._lock:
            return len(self._q)


# ---------------------------------------------------------------------------
# the mode arbiter
# ---------------------------------------------------------------------------

class ModeArbiter:
    """Who owns the wheels at this instant.

    Priority is ESTOP > MANUAL > AUTO / EXPLORE > IDLE, and it is enforced by
    the transitions themselves rather than by a score: ESTOP latches and
    refuses every other transition, and `drive()` is accepted only in MANUAL.

    safety.py sits BELOW this. It is not a mode. Every wheel command from every
    source, manual ones included, still passes through it.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._mode = MODE_IDLE
        self._estop = False
        self._manual = (0.0, 0.0)
        self._manual_t = -1e9

    # -- state --------------------------------------------------------------

    @property
    def mode(self) -> str:
        with self._lock:
            return MODE_ESTOP if self._estop else self._mode

    @property
    def estopped(self) -> bool:
        with self._lock:
            return self._estop

    # -- transitions --------------------------------------------------------

    def set_mode(self, mode: str) -> Ack:
        if mode not in MODES:
            return Ack(False, "set_mode", reason=f"unknown mode {mode!r}")
        if mode == MODE_ESTOP:
            return self.estop(True)
        with self._lock:
            if self._estop:
                # Refuse rather than silently queue it. An operator who thinks
                # they left ESTOP but did not is the dangerous case.
                return Ack(False, "set_mode",
                           reason="estop latched; clear it first")
            self._mode = mode
            if mode == MODE_MANUAL:
                # Entering MANUAL must not inherit a stale drive command from
                # minutes ago. Start stopped and wait for a fresh heartbeat.
                self._manual = (0.0, 0.0)
                self._manual_t = -1e9
            return Ack(True, "set_mode", data={"mode": mode})

    def estop(self, on: bool) -> Ack:
        with self._lock:
            if on:
                self._estop = True
                self._manual = (0.0, 0.0)
                self._manual_t = -1e9
                return Ack(True, "estop", data={"mode": MODE_ESTOP})
            self._estop = False
            # Never resume driving on its own. Clearing an estop returns to
            # IDLE and the operator asks for motion again, deliberately.
            self._mode = MODE_IDLE
            return Ack(True, "estop", data={"mode": MODE_IDLE})

    def drive(self, v: float, w: float) -> Ack:
        """A manual drive command. Doubles as the MANUAL heartbeat."""
        with self._lock:
            if self._estop:
                return Ack(False, "drive", reason="estop latched")
            if self._mode != MODE_MANUAL:
                return Ack(False, "drive",
                           reason=f"not in MANUAL (mode {self._mode})")
            self._manual = (float(v), float(w))
            self._manual_t = self._clock()
            return Ack(True, "drive")

    # -- what the loop asks --------------------------------------------------

    def manual_command(self) -> Tuple[float, float, bool]:
        """(v, w, fresh). `fresh` is False once the heartbeat has lapsed, and
        the loop must then command zero. It stays in MANUAL: the operator has
        not given the wheels back, the link just went quiet."""
        with self._lock:
            if self._clock() - self._manual_t > MANUAL_HEARTBEAT_S:
                return 0.0, 0.0, False
            return self._manual[0], self._manual[1], True

    def wheels_are_driven(self) -> bool:
        with self._lock:
            return (not self._estop) and self._mode in (
                MODE_MANUAL, MODE_AUTO, MODE_EXPLORE)


# ---------------------------------------------------------------------------
# the state snapshot
# ---------------------------------------------------------------------------

class SnapshotBuffer:
    """Double buffered, lock protected. The loop writes; any number of web
    threads read. Readers never block the loop for longer than a dict swap."""

    def __init__(self):
        self._lock = threading.Lock()
        self._snap: Dict[str, Any] = {"type": "state", "t": 0.0,
                                      "mode": MODE_IDLE, "boot": True}

    def publish(self, snap: Dict[str, Any]) -> None:
        with self._lock:
            self._snap = snap

    def read(self) -> Dict[str, Any]:
        with self._lock:
            return self._snap


def build_snapshot(*, t: float, mode: str, pose, vel, wheels, goal, path,
                   waypoints, rays, ray_valid, ray_low, cfg: Dict[str, Any],
                   safety_state: str, safety_reasons, explore=None,
                   battery_mv=None, map_rev: int = 0, phase: str = "",
                   note: str = "", vsrc: str = "") -> Dict[str, Any]:
    """One serialisable frame, matching CONTROL_API.md.

    Rounded on the way out. A 32-float ray array at full double precision is
    about 700 bytes of ".8999999761581421"; three decimals is a tenth of that
    and a millimetre is already finer than the 5 cm grid.
    """
    def r3(seq):
        return [round(float(x), 3) for x in seq]

    return {
        "type": "state",
        "t": round(float(t), 3),
        "mode": mode,
        "phase": phase,
        "pose": {"x": round(float(pose[0]), 3), "y": round(float(pose[1]), 3),
                 "yaw": round(float(pose[2]), 4)},
        # `vsrc` is WHERE v and w came from this step, "encoder" or "model".
        # It rides with them deliberately: a velocity reading whose source
        # you cannot see is how an open-loop estimate of the tank's own
        # command passed for a measurement for four months (CLAUDE.md 17.3).
        "vel": {"v": round(float(vel[0]), 3), "w": round(float(vel[1]), 3),
                "src": vsrc},
        "wheels": {"left": round(float(wheels[0]), 2),
                   "right": round(float(wheels[1]), 2)},
        "goal": goal,
        "path": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in path],
        "waypoints": [[round(float(p[0]), 3), round(float(p[1]), 3)]
                      for p in waypoints],
        "rays": r3(rays),
        "ray_valid": [int(bool(x)) for x in ray_valid],
        "ray_low": r3(ray_low),
        "config": cfg,
        "safety": {"state": safety_state, "reasons": list(safety_reasons)},
        "explore": explore or {"active": False, "frontiers_left": 0,
                               "pct_complete": 0.0},
        "battery_mv": battery_mv,
        "map_rev": int(map_rev),
        "note": note,
    }


__all__ = ["MODE_IDLE", "MODE_MANUAL", "MODE_AUTO", "MODE_EXPLORE", "MODE_ESTOP",
           "MODES", "MANUAL_HEARTBEAT_S", "Geofence", "RuntimeConfig", "Ack",
           "CommandQueue", "ModeArbiter", "SnapshotBuffer", "build_snapshot",
           "MIN_SPEED_SCALE", "MAX_SPEED_SCALE", "WHEEL_CEILING_RADPS"]
