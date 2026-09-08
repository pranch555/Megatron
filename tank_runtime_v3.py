"""tank_runtime_v3.py - deployment runtime for the RETRAINED (v3) policy.

`tank_runtime_v2.py` is left exactly as it is: it carries the contract of the
checkpoints that actually drove the tank, and nothing about a retrain should
be able to break a stack that works. This file is the v3 twin.

WHAT CHANGED, and why each change exists (all from chnages.md /
aug20night.md, applied to the simulator on 2026-08-20):

  OBSERVATION 144 -> 258 dims, and every offset is DERIVED from
  `sensor_fan.py` rather than typed. Three reward terms once read the wrong
  compass directions because indices were hand-written twice; deriving them
  is the structural fix.

  THE RAY FAN is the front 150 degrees at 50 rays (3.00 deg spacing, a 5 cm
  chair leg resolvable from 0.96 m instead of 0.25 m) plus 13 coarse rear
  sectors carrying range, validity AND the low channel, so reversing for
  extraction is not blind.

  A GOAL BLOCK (idx 10..12): distance and bearing to the current goal. The
  old policy had no concept of the goal at all, so when the waypoint stream
  was wrong it was structurally unable to notice.

  12.5 Hz DECISIONS. The policy is asked once per sensor refresh, and the
  command it returns is held for the four 50 Hz body steps in between while
  the EMA keeps filtering per body step. That is what the simulator does
  (S.POLICY_DECIM), and it is also what the LiDAR can actually feed: at
  50 Hz three of every four decisions saw a byte-identical scan.

  Call `step()` at the CLOUD cadence and `tick()` at 50 Hz - or just call
  `step()` at 50 Hz and it will hold internally, whichever fits the node.

Everything else - the units and signs contract, the EMA, the wheel
arithmetic, the reverse asymmetry - is unchanged from v2 and is still
authoritative.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sim"))
sys.path.insert(0, HERE)
# ONE SPEC MODULE OBJECT, NOT TWO. `sim/tank_task.py` imports the spec as
# the package submodule `sim.tank_spec_sim`, while every deployment entry
# point here puts `sim/` on sys.path and imports it BARE. Python treats those
# as two distinct modules with two sets of module state, and this file and
# `tank_task` are the pair whose OBSERVATION AND ACTION WIDTHS must agree -
# so they have to read the same object. That was harmless while every
# constant was an immutable literal; `GIMBAL_ENABLED` is not, and a runtime
# building a 258-dim vector for a task emitting 263 is CLAUDE.md section 22
# with the two halves in one process.
#
# The package import is tried first and the bare name is then pointed at the
# SAME object, so a later `import tank_spec_sim` anywhere joins it rather
# than making a third. `sim/__init__.py` is empty, so this costs the Jetson
# nothing. The fallback is for a tree where `sim/` is on the path but is not
# importable as a package.
try:
    from sim import tank_spec_sim as S                      # noqa: E402
except ImportError:                                         # pragma: no cover
    import tank_spec_sim as S                               # noqa: E402
_bare = sys.modules.setdefault("tank_spec_sim", S)
if _bare is not S and (_bare.GIMBAL_ENABLED, _bare.GIMBAL_POLICY_AIMS) != \
        (S.GIMBAL_ENABLED, S.GIMBAL_POLICY_AIMS):
    # Two copies already existed AND they disagree about the contract. There
    # is nothing to reconcile at this point - one of them has been configured
    # and the other has not - so say which, loudly, rather than building an
    # observation of the wrong width.
    raise RuntimeError(
        "two tank_spec_sim module objects are loaded and their gimbal flags "
        f"disagree: bare={_bare.gimbal_mode()!r} vs "
        f"package={S.gimbal_mode()!r}. Call "
        "sim.tank_spec_sim.configure_gimbal() before importing either.")
import sensor_fan as FAN                                    # noqa: E402
from tank_runtime_v2 import cmd_to_wheels                   # noqa: E402
# THE SAME `gimbal` MODULE THE SIMULATOR'S PORT READS. sim/gimbal_sim.py is a
# batched torch mirror of these functions for 4096 environments, and
# sim/tests/test_tank_task.py group 15 pins the two numerically. On the
# Jetson there is one environment, so the scalar original is used directly
# and there is nothing to mirror.
import gimbal as GIM                                        # noqa: E402
from gimbal import GimbalState, GIMBAL_OBS_N                # noqa: E402

N_FAN = FAN.N_FAN
N_REAR = FAN.N_REAR
N_ALL = FAN.N_ALL

# Layout, derived exactly as sim/tank_task.py derives it.
O_RAY = 19
O_VALID = O_RAY + N_FAN
O_PREV = O_VALID + N_FAN
O_LOW = O_PREV + N_FAN
O_REAR = O_LOW + N_FAN
O_REAR_VALID = O_REAR + N_REAR
O_REAR_LOW = O_REAR_VALID + N_REAR

# THE GIMBAL TAIL BLOCK, appended after the rear low channel and never
# inserted into the head - `O_RAY = 19` is typed here AND in
# sim/tank_task.py, so moving it breaks both implementations at once while
# appending leaves dims 0..257 meaning exactly what they meant to
# `checkpoints/2026-08-30_15-40-11/model_4000.pt`. Both flags come from the
# same `tank_spec_sim` the simulator reads, so the two sides cannot disagree
# about the width.
O_GIMBAL = O_REAR_LOW + N_REAR
N_GIMBAL_OBS = GIMBAL_OBS_N if S.GIMBAL_ENABLED else 0
OBS_DIM = O_GIMBAL + N_GIMBAL_OBS            # 258 off, 263 on

# See sim/tank_task.py's ACTION LAYOUT block. Derived here from the same two
# flags rather than typed, because a runtime that builds a 2-wide actor for a
# 4-action checkpoint would fail `strict=True` - loudly, which is right - and
# one that built 4 for a 2-action checkpoint would too.
N_DRIVE_ACT = 2
N_GIMBAL_ACT = 2 if S.GIMBAL_ENABLED else 0
N_ACT = N_DRIVE_ACT + N_GIMBAL_ACT

RAY_ANGLES = np.asarray(FAN.all_angles_rad(), dtype=np.float32)
LOOKAHEADS_M = (0.5, 1.2)                    # sim/tank_task.py LOOKAHEADS_M


def build_actor() -> nn.Sequential:
    """OBS_DIM-128-128-64-N_ACT, ELU. Matches the actor v3 checkpoints hold.

    Both widths are DERIVED from `tank_spec_sim`'s gimbal flags, so a
    checkpoint trained with the gimbal on cannot be loaded by a runtime
    configured with it off: `load_actor`'s `strict=True` rejects the shape
    mismatch on both the first layer and the last. That is the loud failure
    CLAUDE.md 18.1 asks for - there, two stale default strings loaded a
    superseded 258-dim checkpoint with no error at all, because "a stale name
    is still a valid name".
    """
    return nn.Sequential(
        nn.Linear(OBS_DIM, 128), nn.ELU(),
        nn.Linear(128, 128), nn.ELU(),
        nn.Linear(128, 64), nn.ELU(),
        nn.Linear(64, N_ACT),
    )


def load_actor(ckpt_path: str, device: str = "cpu") -> nn.Sequential:
    """Load an rsl_rl checkpoint, keeping only the actor.

    `weights_only=False` is required for rsl_rl checkpoints - a long-standing
    quirk recorded in CLAUDE.md section 2. `strict=True` on purpose: loading
    a 144-dim v2 checkpoint here must fail loudly, not silently half-load.
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck)
    actor_sd = {k[len("actor."):]: v for k, v in sd.items()
                if k.startswith("actor.")}
    if not actor_sd:
        raise ValueError(f"{ckpt_path} holds no actor.* weights")
    net = build_actor()
    net.load_state_dict(actor_sd, strict=True)
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class TankPolicyV3:
    """Stateful runtime for the v3 policy: decides at 12.5 Hz, drives at 50.

    Units and signs, which are the contract:
      pose      (x, y, yaw) in the odom frame, metres, yaw radians CCW+
      waypoints world-frame (x, y), from wavefront.waypoints(blocked=...)
      goal      world-frame (x, y) of the CURRENT goal
      v         body forward velocity, m/s
      w         yaw rate, rad/s, CCW positive
      rays      (N_ALL,) metres in RAY_ANGLES order: N_FAN fan rays
                spanning the front FAN_DEG (index 0 rightmost, advancing
                CCW), then N_REAR rear sectors tiling the arc behind it
      valid     (N_ALL,) bool or 0/1, same order
      low       (N_ALL,) metres below the band, clipped 1.5 m, same order
    """

    def __init__(self, ckpt_path: str, device: str = "cpu"):
        self.device = device
        self.net = load_actor(ckpt_path, device)
        self.reset()

    def reset(self) -> None:
        self._held_s = 0.0
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        # N_ACT wide. The OBSERVATION still carries only the DRIVE columns
        # at 17:19; see build_obs for why the gimbal's prev-action is
        # deliberately absent.
        self.prev_action = np.zeros(N_ACT, dtype=np.float32)
        # WHERE THE GIMBAL ACTUALLY IS, reported by the driver through
        # push_gimbal(). Never a model of the last command: CLAUDE.md 17.3
        # is four months lost to obs 13/14 being "a 0.986x echo of its own
        # command, by construction", and a gimbal that reports its commanded
        # rate while jammed against a stop is the identical lie. It boots
        # centred and level with zero rates, which is where a driver parks it.
        self.gimbal = GimbalState(0.0, 0.0, 0.0, 0.0)
        self._gimbal_target = (0.0, 0.0)
        self._gimbal_t0 = None
        # Sim boots both frames at 1.0, i.e. normalised RAY_MAX, with nothing
        # yet observed. Matching that matters: the real grid needs 5.54 s to
        # fill, so the first seconds of a drive genuinely are this state.
        self.rays_n = np.ones(N_ALL, dtype=np.float32)
        self.prev_rays_n = np.ones(N_ALL, dtype=np.float32)
        self.valid = np.zeros(N_ALL, dtype=np.float32)
        # 1.0 means "nothing low within 1.5 m", which is the right boot state
        self.low_n = np.ones(N_ALL, dtype=np.float32)
        self.n_scans = 0
        # Latched `tight` for gimbal.regime_for. False at boot, which matches
        # the sim's reset and is honest: nothing has been seen yet, so nothing
        # is close. `valid` starting at zero means it cannot latch True off an
        # empty map however near the boot rays read.
        self._tight = False
        self._held = 0

    # -- sensing ------------------------------------------------------------

    def push_scan(self, rays_m: Sequence[float], valid: Sequence[bool],
                  low_m: Optional[Sequence[float]] = None) -> None:
        """Fold one ray refresh in, at the cloud cadence. Not every step.

        Arrays are N_ALL long, in RAY_ANGLES order. `low_m` is the
        low-obstacle channel in metres, normalised by 1.5 m rather than 3.0;
        omitting it holds the previous frame, which is the right behaviour
        for a scan that produced no usable floor returns.
        """
        r = np.asarray(rays_m, dtype=np.float32)
        if r.shape != (N_ALL,):
            raise ValueError(f"rays must be ({N_ALL},), got {r.shape}")
        self.prev_rays_n = self.rays_n
        self.rays_n = np.clip(r / S.RAY_MAX_M, 0.0, 1.0).astype(np.float32)
        self.valid = np.asarray(valid, dtype=np.float32).reshape(N_ALL)
        if low_m is not None:
            lo = np.asarray(low_m, dtype=np.float32).reshape(N_ALL)
            self.low_n = np.clip(lo / S.LOW_RAY_MAX_M, 0.0,
                                 1.0).astype(np.float32)
        self.n_scans += 1
        # The regime's second condition, latched here rather than per step.
        # The sim re-applies the latch every body step while its rays change
        # only at a refresh, and the latch is IDEMPOTENT under a fixed count -
        # True stays True while n > OFF, False stays False while n < ON - so
        # updating once per refresh gives the identical sequence. Doing it
        # where the rays actually change is the cheaper of two equal answers.
        self._tight = GIM.tight_for(
            GIM.close_ray_count(self.rays_n, self.valid), self._tight)

    def push_gimbal(self, pan_deg: float, tilt_deg: float,
                    pan_rate_dps: float = 0.0,
                    tilt_rate_dps: float = 0.0) -> None:
        """Record the gimbal's MEASURED position and ACHIEVED rates.

        Call it whenever the driver reports feedback. The angles go straight
        into the observation tail block, so this is the one input on the
        gimbal path the policy actually reads - and it must be a measurement.
        A caller with no rate feedback should pass zeros rather than the
        commanded rate: zero is honestly "unknown/parked" and reads as a
        jammed axis, which is the conservative direction, while the command
        is a confident wrong answer.
        """
        self.gimbal = GimbalState(float(pan_deg), float(tilt_deg),
                                  float(pan_rate_dps), float(tilt_rate_dps))

    def tight(self) -> bool:
        """The latched clutter condition `gimbal.regime_for` takes.

        Exposed so the control node does not count the rays a SECOND time:
        one definition, computed where the observation is built, read by
        whoever needs it. A node with its own copy of the count is two places
        for the threshold to drift, which is the whole reason `sensor_fan`
        owns the ray angles.
        """
        return bool(self._tight)

    def gimbal_target(self) -> Tuple[float, float]:
        """(pan_deg, tilt_deg) the gimbal should be driven to, from the last
        decision. In the scripted phase this is `gimbal.sweep_angles`; in the
        learned phase it is `gimbal.action_to_target` on actions 2 and 3.
        Either way it is the SAME function the simulator called."""
        return self._gimbal_target

    def _update_gimbal_target(self, a: np.ndarray, t_s: Optional[float],
                              stalled: bool) -> None:
        """One decision's worth of gimbal command. Mirrors
        `sim/tank_task._gimbal_step`'s target half exactly."""
        if not S.GIMBAL_ENABLED:
            return
        if S.GIMBAL_POLICY_AIMS:
            self._gimbal_target = GIM.action_to_target(
                self.gimbal, float(a[N_DRIVE_ACT]), float(a[N_DRIVE_ACT + 1]))
            return
        # SCRIPTED. The sweep is a pure function of elapsed time, so the
        # clock is measured from the FIRST decision rather than taken from
        # `time.monotonic()` directly: an absolute epoch would put every boot
        # at a different, unreproducible phase, and CLAUDE.md 15.4 and 20.23
        # are two separate bugs from comparing timestamps that came off
        # different clocks. A caller passing no `t_s` gets the decision
        # count, which is the same 12.5 Hz grid the simulator counts on.
        if t_s is None:
            t_s = self._held_s
        if self._gimbal_t0 is None:
            self._gimbal_t0 = float(t_s)
        self._gimbal_target = GIM.sweep_angles(
            float(t_s) - self._gimbal_t0,
            GIM.regime_for(bool(stalled), self._tight))

    # -- observation --------------------------------------------------------

    def build_obs(self, pose, waypoints, goal, v: float, w: float,
                  is_final: bool = False,
                  require_heading: bool = True) -> np.ndarray:
        """Assemble the OBS_DIM vector. Layout derived; see sim/tank_task.py."""
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        o = np.zeros(OBS_DIM, dtype=np.float32)

        if len(waypoints) < 2:
            raise ValueError("need two waypoints; the planner returned "
                             f"{len(waypoints)}")
        for k in range(2):
            dx = float(waypoints[k][0]) - x
            dy = float(waypoints[k][1]) - y
            bear = math.atan2(dy, dx) - yaw
            base = 0 if k == 0 else 3
            o[base] = min(math.hypot(dx, dy) / S.RAY_MAX_M, 1.0)
            o[base + 1] = math.sin(bear)
            o[base + 2] = math.cos(bear)

        # the goal block: the sanity reference the v2 policy never had
        gdx = float(goal[0]) - x
        gdy = float(goal[1]) - y
        gbear = math.atan2(gdy, gdx) - yaw
        o[10] = min(math.hypot(gdx, gdy) / S.RAY_MAX_M, 1.0)
        o[11] = math.sin(gbear)
        o[12] = math.cos(gbear)

        # ARRIVAL FACING, idx 6-8. The error STILL TO TURN so that the goal
        # sits at S.ARRIVAL_FACE_OFFSET_RAD in the robot frame - the same
        # quantity sim/tank_task._heading_error() computes, derived from the
        # goal bearing just above rather than passed in.
        #
        # This used to take an ABSOLUTE world yaw as `req_heading`. That was
        # the defect: the policy has no absolute-yaw input, so it could not
        # read it, and it was worth +/-5 on a +10 arrival. Taking a bool
        # instead of an angle also removes the frame the caller could get
        # wrong - there is no longer an angle to hand over.
        if require_heading:
            herr = gbear - S.ARRIVAL_FACE_OFFSET_RAD
            if gdx * gdx + gdy * gdy < 1e-12:      # standing on the goal
                herr = 0.0
            o[6] = math.sin(herr)
            o[7] = math.cos(herr)
            o[8] = 1.0
        o[9] = 1.0 if is_final else 0.0

        o[13] = v / S.V_MAX
        o[14] = w / S.W_MAX
        o[15] = self.cmd_v / S.V_MAX
        o[16] = self.cmd_w / S.W_MAX
        # THE DRIVE COLUMNS ONLY. Explicit slice, not a bare
        # `self.prev_action`: with the gimbal on that array is N_ACT wide
        # and numpy would raise here while torch raises on the sim side -
        # but an earlier version of each SILENTLY TRUNCATED, and a contract
        # that breaks differently in two implementations is the worst of
        # both. Naming the slice makes both sides say the same thing.
        #
        # THE GIMBAL'S PREV-ACTION IS NOT IN THE VECTOR, which is why the
        # tail is exactly GIMBAL_OBS_N wide. It is a RATE COMMAND, and the
        # tail already carries the ACHIEVED pan and tilt rates: where they
        # agree the command is redundant, and where they differ - saturated
        # against a stop, or rate-limited - the achieved rate is the honest
        # one. CLAUDE.md 17.3 is the cost of preferring the command.
        o[17:19] = self.prev_action[:N_DRIVE_ACT]

        o[O_RAY:O_VALID] = self.rays_n[:N_FAN]
        o[O_VALID:O_PREV] = self.valid[:N_FAN]
        o[O_PREV:O_LOW] = self.prev_rays_n[:N_FAN]
        o[O_LOW:O_REAR] = self.low_n[:N_FAN]
        o[O_REAR:O_REAR_VALID] = self.rays_n[N_FAN:]
        o[O_REAR_VALID:O_REAR_LOW] = self.valid[N_FAN:]
        o[O_REAR_LOW:O_GIMBAL] = self.low_n[N_FAN:]
        if S.GIMBAL_ENABLED:
            # gimbal.obs_block, the SAME function sim/gimbal_sim.py ports.
            o[O_GIMBAL:OBS_DIM] = GIM.obs_block(self.gimbal)
        return o

    # -- step ---------------------------------------------------------------

    def act(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(obs, dtype=np.float32)) \
                .to(self.device)
            a = self.net(t.unsqueeze(0)).squeeze(0).cpu().numpy()
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def decide(self, pose, waypoints, goal, v: float, w: float,
               is_final: bool = False,
               require_heading: bool = True,
               dt: Optional[float] = None,
               stalled: bool = False,
               gimbal_t: Optional[float] = None) -> Tuple[float, float]:
        """A POLICY decision (12.5 Hz): run the network, then one EMA tick.
        Returns the filtered (v_cmd, w_cmd); read `gimbal_target()` for the
        gimbal half.

        `stalled` is `stall_watch`'s own verdict and it feeds
        `gimbal.regime_for` - the SAME mapping the simulator calls, on the
        same condition, which is the whole reason that function exists. A
        robot that switched to the SCAN sweep on a stall while the simulator
        never did would be CLAUDE.md section 22 with a new sensor attached.
        It is ignored when the policy aims."""
        obs = self.build_obs(pose, waypoints, goal, v, w, is_final,
                             require_heading)
        a = self.act(obs)
        # a[0], a[1] are the DRIVE columns and mean exactly what they always
        # did; a[2], a[3] steer the gimbal, or are ignored in the scripted
        # phase. v is asymmetric on purpose: reverse exists for extraction,
        # not travel.
        self._v_target = float(a[0] * S.V_MAX if a[0] >= 0
                               else a[0] * abs(S.V_MIN))
        self._w_target = float(a[1] * S.W_MAX)
        self._update_gimbal_target(a, gimbal_t, stalled)
        self.prev_action = a
        self._held = 0
        self._held_s = 0.0
        return self.tick(dt)

    def tick(self, dt: Optional[float] = None) -> Tuple[float, float]:
        """One BODY step under the current decision: advance the EMA.

        The simulator filters per body step while the action is held, so the
        deployed loop must too - the EMA is observation state, and a
        mismatch here is a sim-to-real gap in the one filter the policy can
        see itself through.

        `dt` MAKES THAT TRUE WHEN THE LOOP IS LATE, and it was not before
        2026-08-23. CMD_EMA 0.8 applied once per CALL is a 90 ms filter
        only if the calls really are 20 ms apart. Measured on the real
        loop they are not: median 20 ms, but p95 41-122 ms and max 233-363
        ms across the 2026-08-21/22 drives, which turns the filter the
        policy sees itself through into a 180-1600 ms one without anything
        saying so. Passing the real dt rescales the coefficient to the
        elapsed time - `alpha_dt = 1 - (1 - alpha)^(dt/CONTROL_DT)` - so
        the command follows the same TRAJECTORY IN TIME whatever the loop
        does. At exactly CONTROL_DT it reduces to the old arithmetic
        identically, so nothing changes on a loop that is keeping up.
        """
        v_t = getattr(self, "_v_target", 0.0)
        w_t = getattr(self, "_w_target", 0.0)
        keep = S.CMD_EMA
        if dt is not None and dt > 0.0:
            # clamp: a 2 s stall must not snap the command straight to
            # target, it must be visible as a stall and handled upstream
            n = min(max(dt / S.CONTROL_DT, 0.0), 8.0)
            keep = S.CMD_EMA ** n
        self.cmd_v = keep * self.cmd_v + (1.0 - keep) * v_t
        self.cmd_w = keep * self.cmd_w + (1.0 - keep) * w_t
        self._held += 1
        self._held_s += float(dt) if dt else S.CONTROL_DT
        return self.cmd_v, self.cmd_w

    def step(self, pose, waypoints, goal, v: float, w: float,
             is_final: bool = False,
             require_heading: bool = True,
             dt: Optional[float] = None,
             stalled: bool = False,
             gimbal_t: Optional[float] = None) -> Tuple[float, float]:
        """Call every body step and let the runtime decimate itself.

        WITHOUT `dt` this decimates by CALL COUNT, which is what it did
        before 2026-08-23 and what training assumes: one decision per
        S.POLICY_DECIM calls, i.e. per 80 ms, provided the calls are 20 ms
        apart. Measured on the robot they are not, and the consequence is
        not subtle: 4 late calls hold one decision for 160-450 ms instead
        of 80, and in the worst logs 19.5% of decisions were held past
        160 ms. At the yaw rates the policy actually commands, a decision
        held 450 ms is over 30 deg of rotation on one unchanged action,
        with no feedback in between - the board holds its last command
        forever, so nothing stops during a stall.

        WITH `dt` it decimates by TIME: a new decision once S.POLICY_DT of
        wall clock has passed. A late loop then gets FEWER, correctly
        spaced decisions rather than the same count stretched, and the EMA
        (see tick) advances by elapsed time rather than by call. That is
        the behaviour the training contract actually describes.
        """
        if not hasattr(self, "_v_target"):
            return self.decide(pose, waypoints, goal, v, w, is_final,
                               require_heading, dt, stalled, gimbal_t)
        due = (self._held_s >= S.POLICY_DT - 1e-9 if dt is not None
               else self._held >= S.POLICY_DECIM)
        if due:
            return self.decide(pose, waypoints, goal, v, w, is_final,
                               require_heading, dt, stalled, gimbal_t)
        return self.tick(dt)

    def set_command(self, v: float, w: float) -> None:
        """Force the filtered command state to what was ACTUALLY APPLIED.

        obs 15/16 are `cmd_v / V_MAX` and `cmd_w / W_MAX`, and in the
        simulator they are the dynamics' own filtered command - there is
        nothing between the policy and the wheels that can alter it. On the
        robot there are two such things, and both were invisible here:

          the node returns (0, 0) without calling step() at all whenever
          there is no route, no goal, or the mode is IDLE or MANUAL. The
          EMA then FREEZES mid-turn. Measured on
          drive_v3_2026-08-23_20-26-18: 744 steps of no_goal and 395 in one
          leg alone, up to 8 s at a time, after which the policy resumed
          from a command it had issued 8 s and one full spin earlier -
          cmd_w 0.8 x 1.5 rad/s of pure history before the network's new
          action got its 20% say.

          SafetyLayer.filter strips the forward component when the forward
          arc is blocked and keeps the pivot (safety.py case 5), and zeroes
          both wheels on any watchdog. The policy was told it was driving
          at 0.31 m/s through all of it.

        Either way obs 15/16 described something that was not happening, in
        exactly the regime where the tank misbehaves. This is CLAUDE.md
        12.3 - acting on a quantity it cannot measure - one level in: the
        quantity was measurable, it was just not measured.

        NOT called for ordinary SATURATION. cmd_to_wheels scales both
        wheels when the pair exceeds WHEEL_MAX_RADPS, and the simulator
        does the identical thing in TankDynamics.cmd_to_wheels while
        keeping cmd_v/cmd_w PRE-saturation. Syncing there would introduce
        the sim-to-real gap this exists to close, so the caller gates on
        the safety state and leaves the normal path byte-identical.
        """
        self.cmd_v = float(v)
        self.cmd_w = float(w)

    def step_wheels(self, *args, **kwargs) -> Tuple[float, float]:
        """`step()` then the wheel arithmetic. Returns (left, right) rad/s."""
        return cmd_to_wheels(*self.step(*args, **kwargs))


__all__ = ["TankPolicyV3", "build_actor", "load_actor", "cmd_to_wheels",
           "OBS_DIM", "N_FAN", "N_REAR", "N_ALL", "RAY_ANGLES",
           "LOOKAHEADS_M", "O_RAY", "O_VALID", "O_PREV", "O_LOW",
           "O_REAR", "O_REAR_VALID", "O_REAR_LOW"]
