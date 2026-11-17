"""control_node_v3.py - the control loop, rebuilt to CONTROL_API.md.

Same policy, same sensing, same safety layer as `control_node_v2.py`. What is
different is the SHAPE: v2 is a script that takes a goal in argv, drives to it
and exits. v3 is a service that runs until told to stop, takes every operational
value from a live `RuntimeConfig`, obeys a mode arbiter, remembers the whole
room in a `WorldMap`, and publishes a state snapshot a frontend can read.

    commands  --->  [ CommandQueue ]  --->  this loop  ---> wheels
    frontend  <---  [ SnapshotBuffer ] <---     |
                    [ world map RLE  ] <--------+

v2 is left untouched, exactly as v1 was left untouched when v2 was written, so
the configuration that last drove is always still one command away.

WHAT V3 FIXES FROM HANDOFF 0.3, because they could not be left in a node that
an operator drives interactively:

  defect 1  time dilation was inverted, and defaulted to 1.52 when it should
            be 1.0. Here k comes from the speed slider, defaults to 1.0, and
            is applied in v1's direction: policy sees v*k, wheels get cmd/k,
            the period is k/50. See tank_api.py for why the slider is
            dilation rather than a cap.
  defect 5  no --vel-from-wheels. `--vel-from-wheels` is now the DEFAULT when
            an encoder-capable bridge is present: pose differentiation on a
            stationary tank showed 35% of V_MAX in pure noise.
  defect 6  no config header in the log. The header now includes the full
            RuntimeConfig, and every live config change is logged as an event,
            so a drive is reconstructible even though the settings moved
            during it.

THE LOOP OWNS NO INTERFACE. It does not print. `TankController.run()` is
callable from a test with a fake source and a fake actuator, which is how
`sim_server.py` drives the entire frontend with no ROS, no I2C and no robot.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Optional,
                    Tuple)

import numpy as np

import world_planner as wp
import sensor_fan as FAN
from cloud_map import (CloudMap, MAX_CUTS as CLOUD_MAX_CUTS,
                       MAX_PLANES as CLOUD_MAX_PLANES,
                       VOXEL_M as CLOUD_VOXEL_M,
                       STATES as CLOUD_STATES, STATE_LIVE as CLOUD_LIVE,
                       LAYER_LIVE as CLOUD_LAYER, LAYER_BUILT as CLOUD_LAYER_BUILT,
                       SOURCE_BUILT as CLOUD_BUILT,
                       PROMOTE_RATIO as CLOUD_PROMOTE_RATIO,
                       PROMOTE_LATENCY_S as CLOUD_PROMOTE_LATENCY_S)
from stall_watch import Escape, StallWatch
from pose_slip import PoseSlipWatch
# `camera_client` and everything under it import cleanly with NO camera, no
# ZeroMQ and no OpenCV present - both are imported lazily at the point of use -
# so this costs nothing on a machine with none of them. The two real
# dependencies are checked in `build_camera_worker` AT STARTUP rather than
# being discovered per frame: a missing cv2 would otherwise surface as
# `malformed` climbing at 30 Hz with nothing anywhere saying why, which is
# exactly the shape of failure CLAUDE.md 26 spent months not noticing.
from camera_client import (CameraColourWorker, PoseBuffer, Pose6Buffer,
                           DEFAULT_FUSE_HZ as CAMERA_FUSE_HZ,
                           RECORD_JPEG_QUALITY,
                           LOCAL as CAMERA_LOCAL)
from camera_link import JPEG_QUALITY as CL_JPEG_QUALITY
from colour_fusion import load_mount
# THE SHARED GIMBAL CONTRACT. Kinematics, limits and the two sweep regimes,
# and nothing that opens a port: `gimbal.py` is numpy and the standard library
# only, for the same reason `ray_extractor_v2` is (CLAUDE.md 22.6, "it has to
# load on the Jetson without the sim package"). The DRIVER, which does open a
# serial port, is imported lazily in `build_gimbal_worker` and the ordering
# there is load bearing - see the comment on that line.
import gimbal as GB
from sensor_geom import load_lidar_offset, load_yaw_offset
from ray_extractor_v2 import (BAND_Z_MAX, BAND_Z_MIN, N_RAYS, RAY_MAX,
                              OccupancyGridV2, LOW_ENABLED_DEFAULT)
from cmd_lead import CommandLead
from safety import STATE_OK, SafetyConfig, SafetyLayer
from startup_scan import PivotScan
from step_logger import StepLogger
from tank_api import (CKPT_META_KEY, MODE_AUTO, MODE_ESTOP, MODE_EXPLORE,
                      MODE_IDLE, MODE_MANUAL, Ack, CommandQueue, Geofence,
                      ModeArbiter, RuntimeConfig, SnapshotBuffer,
                      build_snapshot, deployed_ckpt_path)
from world_map import WorldMap, read_cloud, rle_encode

import sys                                                        # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim"))
# ONE SPEC MODULE OBJECT, NOT TWO - the same reasoning `tank_runtime_v3`
# writes out at length, and this file is the other half of that pair. The
# package import is tried FIRST and the bare name is then pointed at the same
# object, so `import tank_spec_sim` anywhere later joins it rather than making
# a second. It used to be the bare import alone, which was harmless only
# while every constant in there was an immutable literal: `GIMBAL_ENABLED` is
# not, and `configure_gimbal` below would have set the flag on one object
# while the runtime derived its widths from the other.
try:
    from sim import tank_spec_sim as S                            # noqa: E402
except ImportError:                                               # pragma: no cover
    import tank_spec_sim as S                                     # noqa: E402
sys.modules.setdefault("tank_spec_sim", S)

# THE POLICY RUNTIME IS IMPORTED LATE, AND THE LATENESS IS THE POINT.
#
# `tank_runtime_v3` DERIVES OBS_DIM and N_ACT from `tank_spec_sim`'s two
# gimbal flags AT IMPORT, because they are the observation and action
# contract. So importing it up here would freeze this node at 258 dims and 2
# actions before anything has looked at the checkpoint, and a 263-dim policy
# - one trained with `train_v2.py --gimbal learned` - could never be loaded
# on the tank at all. `sim/tank_spec_sim.configure_gimbal` has to run FIRST,
# and it can only run first if this import happens after it.
#
# `main()` does exactly that: read the contract out of the checkpoint file,
# configure, then `bind_runtime()`. `train_v2.py` has carried the identical
# ordering, with the identical comment, since the gimbal landed.
#
# Everything else that uses this module keeps working unchanged, because
# `bind_runtime()` is idempotent and is called from three places: `main()`
# after it has chosen a mode, `TankController.__init__` (which covers
# `sim_server.py` and every test that builds a controller), and the module
# `__getattr__` below (which covers `control_node_v3.TankPolicyV3` read as an
# attribute). Whoever gets there first binds the mode the process is in, and
# a process that never configures anything binds `off`, which is what it
# imported before this change.
_RUNTIME_NAMES = ("LOOKAHEADS_M", "N_ALL", "TankPolicyV3", "cmd_to_wheels")

if TYPE_CHECKING:            # for type checkers only; never imported at run time
    from tank_runtime_v3 import TankPolicyV3


def bind_runtime() -> None:
    """Import `tank_runtime_v3` and publish the four names this file uses.

    Idempotent, and deliberately silent about the mode: by the time this runs
    the flags are whatever the process set them to, and re-binding cannot
    change a width that was already derived. Call `configure_gimbal` BEFORE
    the first call, never after it - `sim/tank_spec_sim.configure_gimbal`
    refuses outright once `sim.tank_task` is imported, but nothing in the
    language can refuse on behalf of an already-imported runtime, so the
    ordering here is a discipline the tests pin rather than one python
    enforces.
    """
    global LOOKAHEADS_M, N_ALL, TankPolicyV3, cmd_to_wheels
    if "TankPolicyV3" in globals():
        return
    from tank_runtime_v3 import (LOOKAHEADS_M as _lk,             # noqa: PLC0415
                                 N_ALL as _na, TankPolicyV3 as _tp,
                                 cmd_to_wheels as _cw)
    LOOKAHEADS_M, N_ALL, TankPolicyV3, cmd_to_wheels = _lk, _na, _tp, _cw


def __getattr__(name: str):
    """Bind the runtime on first ATTRIBUTE access (PEP 562).

    `control_node_v3.TankPolicyV3` has been readable from outside since the
    node was written, and `verify_fixlists` asserts it is the very same class
    object `tank_runtime_v3` exports. This keeps that true without importing
    the runtime at module load. It does NOT cover references from inside this
    file - a bare `N_ALL` in a function body is a global lookup and never
    reaches here - which is why `bind_runtime()` is called explicitly on the
    paths that use them.
    """
    if name in _RUNTIME_NAMES:
        bind_runtime()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# The deployed policy, named in ONE place. Do not retype the path here: this
# default was the CLAUDE.md 18.1 silent killer, still loading model_1300
# after run_tank.sh had been bumped, and every 258-dim checkpoint loads
# cleanly whether or not it is the right one. See tank_api.DEPLOYED_CKPT.
# How old the policy's aim may be before the gimbal falls back to sweeping.
# Three policy periods (S.POLICY_DT 0.08), so a couple of missed decisions
# ride through and a policy that has genuinely stopped - IDLE, MANUAL, no
# route, a watchdog - hands the camera back to the scripted sweep within a
# quarter second rather than freezing it wherever it last looked.
AIM_STALE_S = 3.0 * 0.08

DEFAULT_CKPT = deployed_ckpt_path()

# ---------------------------------------------------------------------------
# WHICH OBSERVATION CONTRACT A CHECKPOINT WANTS - inferred, never asked for
# ---------------------------------------------------------------------------
#
# The gimbal splits the policy into two contracts: 258 observation dims and 2
# actions with it off, 263 and 4 with it on. Both load `strict=True` against
# their own runtime and neither loads against the other - loudly, which is
# right - but the RUNTIME'S width is fixed at import from `tank_spec_sim`'s
# flags, so the node has to know which contract it is in BEFORE it imports
# anything (see `bind_runtime`).
#
# THIS IS INFERRED FROM THE CHECKPOINT AND NOT PUT ON A FLAG, deliberately. A
# flag an operator has to set correctly is CLAUDE.md 18.1 wearing a new
# costume: `--gimbal-contract learned` typed against a 258-dim file, or
# forgotten in front of a 263-dim one, is a stale default that is still a
# valid one. The file already knows how wide it is; asking a human to repeat
# it is asking them to be the one place it can go wrong.
#
# THE TWO WIDTHS ARE DERIVED, from the same two modules `tank_runtime_v3`
# and `sim/tank_task.py` derive theirs from, because the runtime is the one
# import this cannot make yet. `OBS_HEAD_DIMS` is the third copy of the head
# width in this tree - `O_RAY = 19` is typed in both of the others - so
# `verify_fixlists` section 32 asserts all three agree rather than trusting
# them to. That is the same treatment `run_tank.sh`'s literal CKPT gets: one
# copy is allowed where a human reads it, and then it is compared.
OBS_HEAD_DIMS = 19
OBS_DIM_OFF = OBS_HEAD_DIMS + 4 * FAN.N_FAN + 3 * FAN.N_REAR      # 258
OBS_DIM_GIMBAL = OBS_DIM_OFF + GB.GIMBAL_OBS_N                    # 263

# The override, for the one case inference genuinely cannot settle. `auto` is
# the default and is what every launcher uses; see `--gimbal-contract`.
GIMBAL_CONTRACT_AUTO = "auto"
GIMBAL_CONTRACTS = (GIMBAL_CONTRACT_AUTO,) + tuple(S.GIMBAL_MODES)


def read_checkpoint_contract(path: str):
    """(obs_dim, meta) straight out of a checkpoint file, or (None, {}).

    `obs_dim` is the number of inputs the saved actor's first layer takes,
    which is the same thing `verify_fixlists` and `test_runtime_v3` read and
    the one property of a checkpoint that cannot be faked by a stale name.
    `meta` is whatever `train_v2.install_run_metadata` wrote under
    `tank_api.CKPT_META_KEY`; the four checkpoints in this tree predate it
    and give {}.

    Never raises. A file that will not load is not this function's failure to
    report - `main()` loads the policy properly a few lines later and prints
    the real error - and dying here would take the console down with it, when
    MANUAL driving and the map are exactly what an operator needs in order to
    find out why.

    It costs one extra torch.load of a ~1 MB file at startup, once.
    """
    import torch                                                  # noqa: PLC0415
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"]
        obs = int(tuple(sd["actor.0.weight"].shape)[1])
    except Exception:                                             # noqa: BLE001
        return None, {}
    meta = ck.get("infos") or {}
    meta = meta.get(CKPT_META_KEY, {}) if isinstance(meta, dict) else {}
    return obs, (meta if isinstance(meta, dict) else {})


def checkpoint_gimbal_mode(path: str,
                           override: str = GIMBAL_CONTRACT_AUTO):
    """(mode, why) - the gimbal mode this checkpoint has to be loaded under.

    `mode` is one of `tank_spec_sim.GIMBAL_MODES` and is what to hand
    `configure_gimbal`. `why` is one sentence for the banner and the drive
    log, because a contract that cannot say where it came from is the fault
    this whole function exists to avoid (CLAUDE.md 17.3, 22.7).

    The rules, in order:

      an explicit --gimbal-contract   obeyed, and SAID so
      no checkpoint / unreadable      off, and the console comes up MANUAL
      OBS_DIM_OFF inputs (258)        off. The width settles it outright.
      OBS_DIM_GIMBAL inputs (263)     a gimbal mode, and then:
          the run recorded one        that one. It is the only source that
                                      can tell scripted from learned.
          it did not                  LEARNED, and said out loud.
      anything else                   off, and the runtime will refuse the
                                      file by size a moment later, which is
                                      the loud failure and the right one.

    WHY 263 DEFAULTS TO LEARNED. The two 263 modes are identical in shape and
    differ only in who aims the camera, so no weight in the file can separate
    them and the default decides which way a wrong guess fails. Guessing
    `scripted` on a learned policy DISCARDS its two aim outputs and sweeps
    instead: the tank drives, the camera moves plausibly, and nothing
    anywhere says the policy's aim is being thrown away. Guessing `learned`
    on a scripted policy aims with two columns that were never trained, which
    points the camera badly and steers nothing at all - `set_aim` reaches the
    gimbal thread and no other part of the loop. Both are wrong; only the
    second is VISIBLE, and a visible fault is the one to prefer when the
    evidence cannot settle it (CLAUDE.md 19.3). Learned is also what the
    training is being done in, so it is the likelier of the two. Checkpoints
    written from 2026-09-08 onward carry the answer and never reach this
    branch.
    """
    if override != GIMBAL_CONTRACT_AUTO:
        if override not in S.GIMBAL_MODES:
            raise ValueError(f"--gimbal-contract must be one of "
                             f"{GIMBAL_CONTRACTS}, got {override!r}")
        return override, f"--gimbal-contract {override}, overriding the file"
    if not path or not os.path.isfile(path):
        return "off", "no checkpoint to read; MANUAL driving is 2-action"
    obs, meta = read_checkpoint_contract(path)
    if obs is None:
        return "off", "the checkpoint would not open; it is reported below"
    if obs == OBS_DIM_OFF:
        return "off", f"{obs} inputs, the pre-gimbal contract"
    if obs == OBS_DIM_GIMBAL:
        recorded = meta.get("gimbal")
        if recorded in S.GIMBAL_MODES and recorded != "off":
            return recorded, (f"{obs} inputs, and the run RECORDED "
                              f"{recorded!r} in the checkpoint")
        return "learned", (f"{obs} inputs but the run recorded no mode, so "
                           f"LEARNED is assumed - pass --gimbal-contract "
                           f"scripted if that is wrong")
    return "off", (f"{obs} inputs, which is neither {OBS_DIM_OFF} nor "
                   f"{OBS_DIM_GIMBAL}; the runtime will refuse it by size")

# THE POSE THE POLICY STEERS ON IS LATE, AND THAT IS THE OVERSHOOT.
#
# FAST-LIO's pose arrives about a quarter of a second after the instant it
# describes. Reproduce the measurement with
#
#     python3 analyse_drive.py logs/drive_v3_2026-08-23_20-26-18.jsonl
#
# section 4, which cross-correlates the pose-differenced yaw rate against
# obs 14 (the encoder-windowed rate, only ~75 ms old) per AUTO segment:
#
#     segment  46-54 s    lead 160 ms   corr 0.925   usable
#     segment  58-72 s    lead  64 ms   corr 0.980   usable
#     segment  86-106 s   lead 332 ms   corr 0.941   usable
#     segment 144-175 s   lead 403 ms   corr 0.764   AT BOUNDARY, rejected
#     segment 191-223 s   lead 417 ms   corr 0.731   AT BOUNDARY, rejected
#
#     + half the 150 ms encoder window  ->  POSE AGE 139 to 407 ms
#     mean of the three usable segments ->  0.26 s, which is this constant
#
# The two rejected segments are the ones where the tank was spinning, and
# their peak sits at the EDGE of the sweep: a near-constant-rate spin
# correlates at every lag, so that peak is an artefact of the window and
# not a lag. That is the 13.6b rule - write the criterion next to the
# number - and it is why this is 0.26 and not the 0.42 an unfiltered
# median over all five segments would have given.
#
# Independent agreement: CLAUDE.md 17.2 measures the FAST-LIO estimator lag
# at ~218 ms from the coast test, a completely different experiment.
#
# WHY IT MATTERS HERE AND NOT ELSEWHERE. Every other angle in the
# observation is relative to the nose, so a late pose does not move it. The
# waypoint and goal bearings are the exception: they are computed FROM the
# pose, so a pose `tau` old under-reads a turn by `w * tau`. At W_MAX 2.0
# that is 30 deg of rotation the policy cannot see, and it compounds -
# the faster it turns the more it under-reads. Measured overshoot past the
# waypoint bearing on a CLEAN map in that drive: median 17 deg, p90 94,
# which is the right order for 0.26 s at the yaw rates actually commanded.
# (The same table's CAGED row reads a median of 152 deg, and that is a
# different fault entirely - see ray_extractor_v2._visibility. Do not read
# the caged number as evidence for this constant.)
#
# WHAT THE TRAINING DISTRIBUTION ACTUALLY IS, and this paragraph has now
# been wrong once, so read the dates.
#
#   model_1999   trained 2026-08-23 04:00, against a sim whose
#                believed_pose() was the TRUE pose plus 0.63 deg of drift per
#                episode - noisy, NEVER LATE.
#   POSE_LAG     added to the sim 2026-08-23 18:54 (S.POSE_LAG_STEPS_RANGE,
#                40 to 400 ms).
#   POSE_LEAD_S  added here 2026-08-24 01:21.
#   model_3000   trained 2026-08-24 10:37, WITH the lag.
#   model_4000   trained 2026-08-30 15:40, WITH the lag. Section 25 changed
#                the rooms, the safety veto and the map, and left
#                S.POSE_LAG_STEPS_RANGE alone, so everything below still
#                holds for it unchanged.
#   model_3400   trained 2026-09-09 04:44, WITH the lag. The gimbal work
#                added five observation dims and two actions and did not
#                touch S.POSE_LAG_STEPS_RANGE, which is still (2, 20) body
#                steps = 40 to 400 ms, so everything below holds for it
#                unchanged as well. A camera the policy aims does not
#                change how late its POSE is.
#   2026-11-05_21-37-48/model_1999   the Mid-360 model, DEPLOYED
#                2026-11-05. Not the August model_1999 above: a new run,
#                commit 4099f84, laptop to iteration 900 then Colab to 1999.
#                Its sim reads sensor and pose at 10 Hz with
#                S.POSE_LAG_STEPS_RANGE (1, 7) body steps, so it trained WITH
#                a lag of 20 to 140 ms, and POSE_LEAD_S below is 0.0 for this
#                sensor (MID360_PLAN 8.2 item 7). It needs `cmd_lead` ON, the
#                default: it trained on that chain (CLAUDE.md 43).
#
# So the original justification for this constant - "the sim has no lag, so
# leading moves the robot toward the training distribution" - was true for
# model_1999 and EXPIRED the moment model_3000 was trained. DEFAULT_CKPT was
# model_4000 again from 2026-10-15 (the camera was removed, so model_3400's
# camera and gimbal contract no longer fits the AMR); it trained with the
# same lag. Since 2026-11-05 it is 2026-11-05_21-37-48/model_1999, the
# Mid-360 model, which trained with the shorter lag in its entry above. Measured on drive_v3_2026-08-24_01-45-18 with the lead live,
# the pose reaching the policy is 13-15 ms old against a trained band of 40
# to 400: the robot is now OVER-LED relative to training, not under-led.
#
# KEEP THE LEAD ON ANYWAY, and this is measured rather than argued. A sim
# sweep with the lag pinned is monotone in the same direction for BOTH
# checkpoints - model_3000 scores 10.3 deg median overshoot and 1.80
# flips/m at zero lag against 17.8 and 2.12 at 400 ms - so less lag is
# strictly better and `--pose-lead 0` would move the wrong way. The lag is a
# difficulty the sim adds, not a phase the policy learned to rely on.
#
# This is CLAUDE.md 18.1 one level in: a default that names a specific
# artefact goes stale silently, and so does a REASON that names one.
# `verify_fixlists` 22.9 now ties this constant to S.POSE_LAG_STEPS_RANGE so
# that moving either one has to re-derive the pair.
# THE LEAD IS TWO TERMS, AND ONLY ONE OF THEM IS A CONSTANT. The pose the
# node holds is late by (FAST-LIO's own internal estimator lag) + (how long
# ago that message ARRIVED). The second half varies enormously with the
# loop's health and is measurable live, at every step:
#
#   2026-08-23_23-35-45   total pose age 273-330 ms   84% watchdog_odom
#   2026-08-24_01-45-18   total pose age 160-174 ms   states 97% ok
#   2026-08-24_02-20-43   arrival age median 18 ms, p90 134, max 198
#
# A flat 0.26 under-leads the first and over-leads the second. Since
# 2026-08-24 the arrival age is logged (`oage`), so it no longer has to be
# averaged over: the node measures it and adds it to the constant half.
# That is also the answer to "what if we get a bad read that takes 300 ms" -
# a 300 ms arrival age produces a 300 ms larger lead by construction,
# without anyone choosing a number for it.
# 0.0 FOR THE MID-360, 2026-11-03 (MID360_PLAN 8.2 item 7). Its pose arrives 31 ms after its stamp
# with no trailing against the gyro, so with the 0-100 ms hold the policy reads 31-131 ms, in the
# middle of the 20-240 ms the sim now trains. The old 0.24 would read it 109-209 ms in the future.
# Everything above and the next lines are about the L2.
POSE_LEAD_S = 0.0               # was 0.24: FAST-LIO's INTERNAL lag alone. 0.26 measured
                                # total minus the 18 ms median arrival age on
                                # the drive it was fitted to. 0 disables the
                                # whole correction; --pose-lead overrides.
# Caps, so a bad yaw rate cannot invent a pose. 0.52 rad is W_MAX x 0.26 s,
# i.e. the most the tank can physically rotate inside the lead window, and
# 0.09 m is V_MAX x 0.26 x 1.1. A prediction that wants more than the
# vehicle can do is not a prediction, it is a bad velocity estimate.
# Hard ceiling on the TOTAL lead, flag plus measured arrival age. A lead
# longer than one policy decision (80 ms) is already predicting past the
# next correction; 0.5 s is over six of them and is a backstop against a
# typo or a badly stalled loop, not a usable setting.
POSE_LEAD_CEILING_S = 0.5

# Caps are priced against the CEILING, not against the nominal, because the
# lead is now dynamic and a stale odom message legitimately makes it larger.
POSE_LEAD_MAX_RAD = S.W_MAX * POSE_LEAD_CEILING_S
POSE_LEAD_MAX_M = S.V_MAX * POSE_LEAD_CEILING_S * 1.1


def clamp_pose_lead(seconds: float) -> float:
    """The only place --pose-lead is bounded. Module level so it is testable
    without standing up a whole controller."""
    return float(min(max(float(seconds), 0.0), POSE_LEAD_CEILING_S))

# THE SAFETY FORWARD ARC, AND WHY IT IS NO LONGER TYPED.
#
# safety.FORWARD_ARC is (0, 1, 2, 14, 15), the SIXTEEN-ray version: handed 32
# rays those indices point almost backwards. V2_FORWARD_ARC below is the
# 32-ray correction, kept because control_node_v2.py and sim_server.py still
# run the 32-ray full circle.
#
# Both are index literals, and an index literal is only correct for the exact
# layout it was typed against. Under the 63-entry fan (50 front + 13 rear)
# V2_FORWARD_ARC would watch -73.5..-61.5 deg and +10.5..+19.5 deg and MISS
# DEAD AHEAD ENTIRELY - the emergency stop would be staring at the right flank
# while the tank drove into a wall. So the v3 arc is DERIVED from the ray
# angles at call time, which is CLAUDE.md 13.2's rule ("derive sector groups
# from ANGLES, never index literals") applied to the last line of defence.
V2_FORWARD_ARC = (0, 1, 2, 3, 4, 28, 29, 30, 31)   # legacy 32-ray full circle

FORWARD_ARC_HALF_DEG = 45.0        # +/-45 deg, the same span both literals meant

# The phases in which the WHEELS CARRY THE POLICY'S OWN COMMAND. Everything
# else - idle, manual, the startup scan, an escape, an arrival, a missing
# route, a stall - drives the tank from somewhere other than the policy, so
# the policy's idea of its own command (obs 15/16) has to be resynced or it
# keeps filtering from a command that was never applied. `_command_wheels`
# returns `mode.lower()` on the policy path, which is exactly these two.
POLICY_PHASES = ("auto", "explore")

WAYPOINT_EVERY = 5          # re-anchor the waypoints at 10 Hz, as sim does
# How long a cached geodesic field may be reused before the wavefront is run
# again. NOT a new number: it is the simulator's own plan-field cadence, so
# the robot's plan is exactly as fresh as the one the policy trained against.
# See TankController._replan for what it costs when this is 0.
FIELD_REBUILD_S = S.REPLAN_PERIOD_S
PUBLISH_HZ = 10.0
# CONSOLE MAP REDRAW RATE. Display only - the policy never reads the console,
# and nothing here reaches the sim or the training contract.
#
# Raised 2.0 -> 5.0 on 2026-08-22: at 2 Hz the map layers lagged half a second
# behind the ray fan (which rides PUBLISH_HZ at 10 Hz), so a hand held in
# front of the tank appeared to be seen late when the robot already knew. The
# robot-side latency is 4 scans, 0.32-0.40 s (OCCUPIED_AT 3.0 with
# HIT_INCREMENT 1.0 and DECAY 0.98: three consecutive hits reach only 2.94, so
# a fourth is always required), and at 2 Hz the display was the slower half.
#
# The cost is bandwidth: each frame re-encodes and ships BOTH map layers, the
# 320^2 planner map and the 160^2 rolling observation grid, run-length encoded.
# That is what the throttle was for. Do not raise it much further without
# measuring the wire cost on a real link.
#
# DO NOT "SPEED UP" THE MAP ITSELF to chase responsiveness. OCCUPIED_AT and
# DECAY are shared with the sim (CLAUDE.md 13.2); a policy trained on instant
# confirmation never learns the appearance lag every real obstacle has.
MAP_CACHE_HZ = 5.0
# CLOUD TELEMETRY RATE. The cloud layer had NO telemetry of any kind:
# CloudMap.stats() reports voxels, dropped, scans, scans_dropped and full, and
# none of it was ever logged or shipped. That is why "the console map stops
# updating" could not be read off any drive log - the one counter that says
# the cap is full (`dropped` climbing while `voxels` sits at max_voxels) was
# computed every scan and thrown away. Same lesson as `vsrc` (CLAUDE.md 17.3)
# and `tms` (20.24): a fault nothing records survives for months.
#
# 1 Hz as an EVENT, not a per-step field. These logs already reach 778 MB for
# a single session, so nine more numbers at 50 Hz is not free.
CLOUD_LOG_HZ = 1.0
HERE = os.path.dirname(os.path.abspath(__file__))
MAP_DIR = os.path.join(HERE, "maps")

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


# ---------------------------------------------------------------------------
# the controller
# ---------------------------------------------------------------------------

def _build_route_job(goal, field, fence, through, key):
    """The worker thread's whole job: the expensive half of a route, on a
    field and key built on the control thread. Never reads the live map.
    Returns (RouteField or None, reason, milliseconds)."""
    t0 = time.perf_counter()
    rf, reason = wp.build_route(None, goal, field=field, geofence=fence,
                                through_unknown=through, key=key)
    return rf, reason, (time.perf_counter() - t0) * 1e3


class TankController:
    """The 50 Hz loop. Source-agnostic and actuator-agnostic on purpose.

    `source`   .poll(), .pose -> (x, y, yaw) | None, .t_odom, .t_cloud,
               .take_cloud() -> (N, 3) | None, .shutdown()
    `actuator` .set_wheel_speeds(wl, wr), .stop(); optionally .battery_mv()
               and .wheel_speeds() -> (wl, wr) measured, which is what makes
               velocity-from-wheels possible.
    """

    def __init__(self, source, actuator, policy: Optional["TankPolicyV3"], *,
                 config: Optional[RuntimeConfig] = None,
                 world: Optional[WorldMap] = None,
                 logger: Optional[StepLogger] = None,
                 vel_from_wheels: bool = True,
                 pose_lead_s: float = POSE_LEAD_S,
                 cmd_lead: Optional[CommandLead] = None,
                 scan_on_start: bool = False,
                 scan_kw: Optional[Dict[str, Any]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 low_channel: bool = LOW_ENABLED_DEFAULT,
                 cloud_map: Optional[CloudMap] = None,
                 camera: Optional[Any] = None,
                 gimbal: Optional[Any] = None,
                 log: Optional[Callable[[str], None]] = None,
                 blocking_loop: bool = False):
        # The four names from `tank_runtime_v3` this class uses - N_ALL,
        # LOOKAHEADS_M, cmd_to_wheels and the policy type - are bound here
        # rather than at module import, so that `main()` gets to choose the
        # gimbal contract first. Any other caller (sim_server, the tests)
        # binds whatever mode its process is already in, which for a process
        # that never configured one is `off` - byte-identical to what this
        # module imported before the contract could vary. Idempotent, and it
        # is a dict lookup after the first call.
        bind_runtime()
        self.src = source
        # NO LIDAR RUNNING (wheel_odom.py): hand driving only. The policy is
        # dropped HERE rather than trusted to the caller, so this is a
        # property of the class and not of one launcher: with no map, no rays
        # and a dead-reckoned pose, nothing but a person may move the wheels.
        # Goals, AUTO and EXPLORE then take the same "no policy" path a
        # missing checkpoint takes. The pose is not late, so it gets no lead.
        self.no_lidar = bool(getattr(source, "no_lidar", False))
        if self.no_lidar:
            policy = None
            pose_lead_s = 0.0
            scan_on_start = False
        # Fixed for the life of the source: see odom_origin().
        self._odom_origin = odom_origin(source)
        self.act = actuator
        self.policy = policy
        self.cfg = config or RuntimeConfig()
        self.world = world or WorldMap()
        self.logger = logger
        self.log = log or (lambda msg: None)
        # Always from the wheels with no LiDAR: differencing a pose that is
        # itself integrated from these speeds would hold both at zero forever.
        self.vel_from_wheels = (bool(vel_from_wheels) or self.no_lidar) and hasattr(
            actuator, "wheel_speeds")
        # Seconds to predict the pose forward before the policy and the
        # planner read it. See POSE_LEAD_S. Clamped to something physical:
        # a lead longer than a policy decision would be predicting past the
        # next correction.
        self.pose_lead_s = clamp_pose_lead(pose_lead_s)
        self.cmd_lead = cmd_lead
        self._lead_t = clock()

        self.commands = CommandQueue()
        self.snapshots = SnapshotBuffer()
        self.arbiter = ModeArbiter()
        # THE LOW CHANNEL IS OFF BY DEFAULT, 2026-08-24. It was reading the
        # FLOOR: the band's floor was 0.0 against a measured 0.023 m floor
        # RMS, so half of every floor return was folded in and three scans
        # confirmed it. Measured on the real drive logs it fired on 80-96%
        # of fan readings, median 0.525 m, on 98-100% of the dead-ahead rays,
        # and it persisted with the tank PARKED. The simulator has no floor
        # and shows the policy "nothing low within 1.5 m" on 97.3% of fan
        # rays, so 50 of the 258 observation dims were a constant in
        # training and a permanent all-around near-field hazard on the
        # robot. Closed loop on an open floor, goal 2 m straight ahead,
        # everything else identical: model_3000 rotated 15 deg with the
        # channel silent and 169 deg with the measured floor profile.
        # See ray_extractor_v2.LOW_Z_MIN_M.
        self.low_channel = bool(low_channel)
        # the cached geodesic field, and when it was built. See _replan.
        self._route = None
        self._route_t = -1e9
        # THE 2026-10-15 LOOP FIX, and the one switch that takes it out.
        # False: the route REFRESH runs on a worker thread and the cloud
        # stats read never waits (CLAUDE.md 39.6). True: both run on this
        # thread, blocking, exactly as before - for the baseline drive and
        # any later A/B. Logged in the drive log's config event.
        self.blocking_loop = bool(blocking_loop)
        # A goal the last build said is unroutable: (key, reason, when). The
        # retry goes to the worker instead of blocking every 5th step.
        self._route_fail = None
        # The one route build in flight: (future, key, submitted_at).
        self._route_job = None
        self._route_pool = None
        self.grid = OccupancyGridV2(z_min=BAND_Z_MIN, z_max=BAND_Z_MAX,
                                    low_enabled=self.low_channel)
        # THE LIDAR'S OWN MAP, FOR A HUMAN, AND FOR NOTHING ELSE. The grid
        # above keeps the 0.07-0.48 m band and throws the rest of every scan
        # away, which is right for the policy and useless for a person: a
        # room is legible from its floor, its ceiling, the tops of its
        # tables and the whole of the person standing in it. CloudMap keeps
        # all of that, in 3-D, and NOTHING STEERS ON IT - it is read by the
        # web server and by no other caller in this file. `None` disables it
        # outright (--no-cloud), which is the switch to reach for if the
        # `cloudm` stage in the `tms` table ever costs more than it is worth.
        self.cloud = cloud_map
        # The camera colour worker, or None. It runs on ITS OWN THREAD and
        # this loop's whole involvement is pushing a pose into a ring below -
        # about a microsecond. Everything else about the camera happens on the
        # other side of a socket, on another machine (REALSENSE_PLAN 16.1).
        self.camera = camera
        # THE GIMBAL, and this loop's ENTIRE involvement with it is one
        # attribute store per step (`set_stalled`) and one attribute read
        # (`snapshot`). It runs on its own daemon thread for the reason
        # REALSENSE_PLAN section 0 gives and CLAUDE.md 21.4 measured: a serial
        # write plus a read-back on this thread is the planner block with a
        # different device on the end of it. It POINTS THE CAMERA and has no
        # path to the policy, the planner or the wheels.
        self.gimbal = gimbal
        c = self.cfg.snapshot()
        # THE SAFETY LAYER MUST AGE TIMESTAMPS ON THE SAME CLOCK THAT MADE
        # THEM. On the robot both are wall time and the default is right. In
        # the simulator the source stamps odom with the SIM clock, so ageing
        # it against wall time measures the loop's real-time deficit rather
        # than the sensor's silence: any host that cannot hold 50 Hz latches
        # watchdog_odom permanently, because that gap only ever grows. It
        # looks exactly like a dead sensor and it is not one.
        self.safety = SafetyLayer(SafetyConfig(
            stop_distance=c["stop_distance"], forward_arc=forward_arc(),
            max_wheel_radps=c["max_wheel_radps"],
            require_scan=not self.no_lidar), clock=clock)
        # ...and so must the pose lead, for exactly the same reason: it ages
        # t_odom to decide how far to predict forward. Against the wall clock
        # in the simulator that difference is the loop's real-time deficit,
        # which only grows, so the lead would pin at its ceiling and predict
        # half a second ahead on a source that is not late at all. Same bug
        # as 15.4, one field further on.
        self._clock = clock

        self.goal: Optional[Tuple[float, float]] = None
        self.plan = wp.Plan()
        self.explore_status: Dict[str, Any] = {"active": False,
                                               "frontiers_left": 0,
                                               "pct_complete": 0.0}
        self._scan: Optional[PivotScan] = None
        self._scan_on_start = bool(scan_on_start)
        self._scan_kw = dict(scan_kw or {})
        self._note = ""
        self._stop = threading.Event()
        self.step = 0
        # NOTHING WATCHED THE GEODESIC UNTIL NOW. It has been computed,
        # logged and shipped to the console every step since the wavefront
        # landed, and the one question it exists to answer - is this tank
        # getting anywhere - was never asked. See stall_watch.
        self.stall = StallWatch()
        self.escape = Escape()
        # THE WHEELS AS A REFEREE FOR FAST-LIO. On 2026-11-09 the pose slid
        # 1.25 m with both tracks stopped and painted the room's walls onto
        # open floor; nothing on the AMR noticed. See pose_slip and
        # _watch_slip.
        self.slip = PoseSlipWatch()
        self._last_rear = None
        self._stall_goal = None
        self._lead_used = 0.0
        self._stage = {}
        # THE GIMBAL FEEDBACK PATH, counted so a drive log can say whether
        # the policy ever saw where its own camera was pointing. A count of
        # zero pushes on a learned-aiming drive is the whole fault, and
        # without a counter it looks exactly like a working one.
        self._gobs_pushed = 0
        self._gobs_missing = 0
        self._gobs_warned = False
        self.t0 = time.monotonic()

        # Map cache, so the server thread never touches a mutating array.
        self._map_lock = threading.Lock()
        # TWO MAP LAYERS, because there are genuinely two maps (CLAUDE.md
        # 13.5). "plan" is world_map.WorldMap, which remembers the room and is
        # what the wavefront routes on. "obs" is the rolling OccupancyGridV2,
        # which forgets in seconds and is what the policy's rays actually read.
        # The console draws both: the lag between them is real, about 1.3 s for
        # a new wall, and a viewer showing only the planner's map makes the
        # policy look like it is ignoring something it genuinely cannot see yet.
        # THE OFFLINE-BUILT CLOUD, if the operator has imported one. It is a
        # SECOND layer, not a replacement: the map the robot is building right
        # now and a better one built elsewhere are different claims about the
        # room, and a console that could only show one of them could not be
        # used to compare them. It never folds a scan and nothing steers on
        # it, exactly like the live cloud.
        self.cloud_built: Optional[CloudMap] = None
        self._map_cache: Dict[str, Tuple[int, Dict[str, Any], bytes]] = {}
        self._map_cached_rev = -1
        self._obs_rev = 0
        self._obs_cached_rev = -1

        os.makedirs(MAP_DIR, exist_ok=True)

    # -- what the web server reads ------------------------------------------

    def map_source(self, cursors: Optional[Dict[str, int]] = None
                   ) -> List[Tuple[int, Dict[str, Any], bytes]]:
        """Every map layer that has something new, newest revision each.

        A LIST, not the single tuple this used to return. webserver.py accepts
        either and keys its "already sent" bookkeeping on header["layer"], so
        an older caller passing a bare tuple still works.

        `cursors` is THIS CLIENT'S {layer: last_cursor_sent}, which
        webserver.py passes because this method declares a parameter for it.
        The two grid layers ignore it and ship whole; the CLOUD layer is a
        delta and megabytes, so it ships only what this client is missing.
        Everything after the first frame is a few hundred voxels.

        The cloud's cursor is handed STRAIGHT THROUGH, never coerced. It used
        to be `int(...)`, which was true while the cloud was append-only and
        is a truncation now that it also has to carry how many RETIREMENTS
        this client has been told about (cloud_map.parse_cursor). A cursor
        that loses its dead half does not fail, it silently re-sends every
        deletion on every frame.
        """
        with self._map_lock:
            out = list(self._map_cache.values())
        for cm in (self.cloud, self.cloud_built):
            if cm is None:
                continue
            # Keyed on the layer the map declares - "cloud" or "cloud_built" -
            # so the two carry independent cursors. One shared key would make
            # each layer's arrival suppress the other's, which is the same
            # trap CLAUDE.md 15.7 records for the two grid layers.
            cur = 0 if not cursors else cursors.get(cm.layer, 0)
            d = cm.delta(cur)
            if d is not None:
                out.append(d)
        return out

    def _refresh_map_cache(self) -> None:
        if self.world.rev != self._map_cached_rev:
            spec = self.world.grid_spec()
            header = dict(spec, rev=self.world.rev, encoding="rle8",
                          layer="plan",
                          coverage=round(self.world.coverage(), 4))
            entry = (self.world.rev, header, self.world.encode_rle())
            with self._map_lock:
                self._map_cache["plan"] = entry
            self._map_cached_rev = self.world.rev

        # The observation grid rolls with the robot, so its ORIGIN moves even
        # when no cell changes. Revision is a scan counter rather than a
        # content hash for that reason: a pure recentre still has to be sent
        # or the overlay lags behind the tank.
        if self._obs_rev != self._obs_cached_rev:
            cells = self.grid.codes()
            header = dict(self.grid.grid_spec(), rev=self._obs_rev,
                          encoding="rle8", layer="obs",
                          coverage=round(float(self.grid.observed.mean()), 4))
            entry = (self._obs_rev, header, rle_encode(cells))
            with self._map_lock:
                self._map_cache["obs"] = entry
            self._obs_cached_rev = self._obs_rev

    # -- lifecycle ----------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def run(self, max_seconds: Optional[float] = None) -> str:
        """Drive until stopped. Returns the reason it ended."""
        self.t0 = time.monotonic()
        reason = "stopped"
        next_t = time.monotonic()
        next_pub = 0.0
        next_map = 0.0
        next_cloudlog = 0.0
        prev_xy: Optional[Tuple[float, float]] = None
        prev_t: Optional[float] = None
        prev_yaw = 0.0
        last_odom_t = None
        _prev_loop_t = None
        v = w = 0.0
        rays = np.full(N_ALL, RAY_MAX, dtype=np.float32)
        valid = np.zeros(N_ALL, dtype=np.float32)
        low = np.full(N_ALL, S.LOW_RAY_MAX_M, dtype=np.float32)

        if self._scan_on_start:
            self._begin_scan()

        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if max_seconds is not None and now - self.t0 > max_seconds:
                    reason = "max_seconds"
                    break

                k = self.cfg.time_scale
                dt = k / S.CONTROL_HZ
                # REAL elapsed time since the last iteration, which is not
                # dt whenever the loop is late - measured p95 41-122 ms
                # against a nominal 20. The policy needs it so its EMA and
                # its decision cadence run on wall time instead of on call
                # count; see TankPolicyV3.step. First iteration has no
                # previous stamp, so it uses the nominal.
                real_dt = dt if _prev_loop_t is None else min(
                    max(now - _prev_loop_t, 1e-4), 0.5)
                _prev_loop_t = now
                self._real_dt = real_dt

                _mark = time.monotonic
                _t = _mark()
                self._apply_commands()
                self.src.poll()
                self._stage["poll"] = _mark() - _t
                if self.src.pose is None:
                    # No localisation yet. Publish anyway so the UI can say so
                    # rather than showing a frozen page and no explanation.
                    self._publish_boot("waiting for odometry")
                    time.sleep(0.05)
                    continue

                x, y, yaw = self.src.pose
                self.safety.feed_odom(self.src.t_odom)
                new_odom = (self.src.t_odom is not None
                            and self.src.t_odom != last_odom_t)
                # Skipped with no LiDAR: there is no estimator to diverge, and
                # one garbled encoder read must not latch an ESTOP that blames
                # FAST-LIO.
                if (new_odom and not self.no_lidar
                        and not self.safety.feed_pose(x, y, self.src.t_odom)):
                    # A diverged estimator does not recover on its own, and it
                    # publishes fresh, plausible, invented poses while diverged.
                    self.arbiter.estop(True)
                    self._note = "localisation diverged - FAST-LIO estop"
                    self.log(self._note)
                    if self.logger:
                        self.logger.event("diverged", x=x, y=y)

                if self.camera is not None and new_odom:
                    # THE RAW POSE, NOT THE LED ONE, and for exactly the
                    # reason `self.cloud.submit` gets the raw pose below: the
                    # camera colours GEOMETRY THAT WAS REGISTERED AT THIS
                    # POSE. The lead is a prediction for steering (20.4), and
                    # colouring against a predicted pose would smear every
                    # surface by the lead distance in the direction of travel.
                    # Stamped with `t_odom`, which is on self._clock - the
                    # same clock camera_client converts the shutter time onto.
                    self.camera.poses.push(self.src.t_odom, x, y, yaw)
                    # The SAME instant, into the recorder's own buffer. Only
                    # the offline reconstruction reads this; if the source
                    # has no 6 DOF pose the buffer simply stays empty and
                    # every recorded frame says `pose6_levelled: null`.
                    p6 = getattr(self.src, "pose6", None)
                    if p6 is not None and self.camera.poses6 is not None:
                        self.camera.poses6.push(self.src.t_odom, p6[:3], p6[3:])

                cloud = self.src.take_cloud()
                self._stage["grid"] = self._stage["rays"] = 0.0
                self._stage["world"] = self._stage["cloudm"] = 0.0
                # A POSE THAT IS NOT TRUSTED PAINTS NOTHING. While the
                # divergence latch is set (a jump, a runaway speed, or the
                # wheels disagreeing, see _watch_slip) every scan would be
                # drawn where the lying pose says it was: on 2026-11-09 that
                # put real walls onto open floor and made a goal "inside an
                # obstacle". The wheels are at zero while latched, so the
                # rays below are read from the frozen grid and nothing is
                # driven on them; the scan watchdog stays fed so the only
                # stop on the console is the one that explains itself.
                paint = not self.safety.diverged
                if cloud is not None:
                    # DISPLAY ONLY, and it is a HANDOFF, not the work: this
                    # copies the scan and wakes a daemon thread. Folding it
                    # in costs 2-3 ms, which is a seventh of a control period
                    # spent on something no policy reads, and this loop has
                    # already been ruined once by a display-irrelevant 100 ms
                    # on the control thread (CLAUDE.md 21.4). Measured here at
                    # 0.024 ms median, 0.12 ms worst. Nothing downstream reads
                    # self.cloud.
                    if self.cloud is not None and paint:
                        _t = _mark()
                        # `yaw` places the sensor ahead of the centre of
                        # rotation, and without it the cloud layer will not
                        # carve at all - a viewpoint it cannot locate cannot
                        # say what it looked through, so it refuses rather
                        # than guessing. Still a copy and a thread wake: the
                        # `cloudm` stage below is that and nothing else.
                        self.cloud.submit(cloud, (x, y), yaw)
                        self._stage["cloudm"] = _mark() - _t
                    _t = _mark()
                    if paint:
                        self.grid.update(cloud, (x, y), yaw)
                        self._obs_rev += 1
                    self._stage["grid"] = _mark() - _t
                    _t = _mark()
                    rays, vb = self.grid.extract_rays_v2((x, y), yaw,
                                                         RAY_SPEC)
                    valid = vb.astype(np.float32)
                    low = self.grid.extract_low_rays((x, y), yaw, RAY_SPEC)
                    self._stage["rays"] = _mark() - _t
                    if self.policy is not None:
                        self.policy.push_scan(rays, valid, low)
                    self.safety.feed_scan(self.src.t_cloud)
                    _t = _mark()
                    try:
                        if paint:
                            self.world.integrate_grid(self.grid, (x, y))
                    except MemoryError as exc:
                        self.arbiter.estop(True)
                        self._note = str(exc)
                        self.log(self._note)
                    self._stage["world"] = _mark() - _t

                # velocity
                if self.vel_from_wheels:
                    v, w = self._vel_from_wheels()
                elif new_odom:
                    if prev_xy is not None and self.src.t_odom > prev_t:
                        h = self.src.t_odom - prev_t
                        v = _body_forward((x - prev_xy[0]) / h,
                                          (y - prev_xy[1]) / h, yaw)
                        dyaw = math.atan2(math.sin(yaw - prev_yaw),
                                          math.cos(yaw - prev_yaw))
                        w = dyaw / h
                if new_odom:
                    prev_xy, prev_t, prev_yaw = (x, y), self.src.t_odom, yaw
                    last_odom_t = self.src.t_odom
                # With no LiDAR those same wheel speeds ARE the pose.
                if self.no_lidar:
                    self.src.advance(v, w)
                else:
                    self._watch_slip(new_odom, x, y, v)

                # THE POSE THE STEERING LOOP SEES, advanced by its own
                # measured lateness. Computed AFTER the velocity, because it
                # needs w, and BEFORE the planner, because the planner is
                # part of the steering loop. The raw pose has already been
                # used for the grid and the divergence check above and is
                # not touched here. See _lead_pose.
                # THE BODY IS POSITIVE EVIDENCE, AND IT IS FREE TO ASSERT.
                # clear_swept needs no cloud, so it runs at the control rate
                # rather than the 10 Hz scan rate, and it claims the whole
                # path the chassis swept since the last call instead of one
                # rectangle at one pose. Measured on
                # drive_v3_2026-08-24_02-20-43: while wedged the tank
                # rotated 1103 deg inside a 74 x 91 cm patch, and 74% of the
                # cells it called obstacles inside its own swept radius were
                # cells its own body had driven over. See
                # OccupancyGridV2.clear_swept.
                _t = _mark()
                if paint:
                    self.grid.clear_swept((x, y), yaw)
                self._stage["sweep"] = _mark() - _t
                # the rear sectors, for the escape's reverse guard. safety.py
                # watches the FORWARD arc only and the sensor is blind behind,
                # so this is the only thing looking that way at all.
                self._last_rear = (rays[FAN.N_FAN:], valid[FAN.N_FAN:])

                lx, ly, lyaw = self._lead_pose((x, y, yaw), v, w)

                # planning
                self._stage["plan"] = 0.0
                if self.step % WAYPOINT_EVERY == 0:
                    _t = _mark()
                    self._replan((lx, ly))
                    self._stage["plan"] = _mark() - _t

                # WHERE THE CAMERA IS, INTO THE OBSERVATION. The other
                # half of set_aim: the aim goes out on the gimbal block
                # below, and this is the measurement coming back. It sits
                # HERE, immediately before the decision, so the policy reads
                # the newest board report rather than one 20 ms control step
                # behind it - the simulator models a feedback lag of its own
                # (`gimbal_obs_lag`) and adding an avoidable one on top
                # would be lag this policy never trained against.
                #
                # Guarded on a real measurement, never defaulted: with no
                # gimbal, no policy, or a board that has not reported, the
                # runtime keeps its boot state and the five tail dims read
                # "centred and still", which is what a tank with no gimbal
                # honestly has. See GimbalWorker.measured_state.
                self._feed_gimbal_obs()

                mode = self.arbiter.mode
                _t = _mark()
                wl, wr, phase = self._command_wheels(mode, (lx, ly, lyaw),
                                                     v, w, k)
                st = self.safety.filter(wl, wr, rays)
                self._stage["policy"] = _mark() - _t
                _t = _mark()
                written = self._apply_lead(st, phase)
                self.act.set_wheel_speeds(*written)
                self._stage["act"] = _mark() - _t
                # obs 15/16 MUST describe the command that was applied, not
                # the one the policy asked for. Ordinary cmd_to_wheels
                # saturation is deliberately NOT synced: the simulator
                # saturates identically while keeping cmd_v/cmd_w
                # pre-saturation, so syncing there would OPEN the gap this
                # closes. See TankPolicyV3.set_command.
                #
                # THE PHASE TEST, added 2026-08-27. `st.state != STATE_OK`
                # alone missed the commonest case by far. Every zero-command
                # early return in _command_wheels - idle, manual,
                # manual_stale, arrived, explore_hop, no_route, stalled -
                # sends (0, 0) through a safety layer that reports OK,
                # because a stopped tank with a fresh estimator and a valid
                # goal is not a safety event. So the sync never ran and the
                # EMA held whatever the policy last asked for, mid-turn,
                # across the whole gap. Measured on
                # drive_v3_2026-08-24_20-33-56: every one of the 7 goal legs
                # is preceded by a MANUAL stretch, and one no_goal run in
                # the 2026-08-23 logs lasted 8 s - after which the policy
                # resumed filtering from a command it issued a full spin
                # earlier.
                # THE GIMBAL'S REGIME, AND IT IS ONE ATTRIBUTE STORE.
                # `stall_watch` already owns the detection (CLAUDE.md 20.22,
                # and 23.3 where it fired on hardware and the escape worked)
                # and `gimbal.regime_for` is the ONE mapping from wedged to
                # SCAN, so nothing here decides anything - a second detector
                # would be a second thing to keep in agreement with the
                # first. `escape.active` is included because the escape IS
                # the wedged case still being worked: the reverse and the
                # 60 deg pivot are exactly when a boxed-in tank wants
                # coverage completeness over dwell.
                #
                # Reading `stall.stalled` costs nothing and the store is a
                # bool. The gimbal thread turns it into a trajectory.
                if self.gimbal is not None:
                    self.gimbal.set_stalled(self.stall.stalled
                                            or self.escape.active)
                    # `policy` is Optional and a dry run really does have
                    # none, so this is guarded the way `_command_wheels` and
                    # `_publish` already guard it. False is the honest
                    # default: with no policy there is no observation, so
                    # nothing is known to be close and CRUISE is correct.
                    self.gimbal.set_tight(self.policy is not None
                                          and self.policy.tight())
                    # AND WHERE THE POLICY WANTS TO LOOK, when it is the
                    # thing aiming. Under scripted aiming this is never
                    # called and the worker sweeps exactly as before.
                    if (S.GIMBAL_POLICY_AIMS and self.policy is not None
                            and phase in POLICY_PHASES):
                        gp, gt = self.policy.gimbal_target()
                        self.gimbal.set_aim(gp, gt)

                stale_cmd = (st.state != STATE_OK
                             or phase not in POLICY_PHASES)
                if self.policy is not None and stale_cmd:
                    half = 0.5 * S.TRACK_WIDTH_EFF_M
                    av = 0.5 * (st.wl + st.wr) * S.WHEEL_RADIUS_M
                    aw = 0.5 * (st.wr - st.wl) * S.WHEEL_RADIUS_M / half
                    self.policy.set_command(av * k, aw * k)

                _t = _mark()
                if self.logger:
                    self.logger.step(step=self.step, phase=phase, mode=mode,
                                     x=x, y=y, yaw=yaw, v=v, w=w,
                                     rays=rays.tolist(), valid=valid.tolist(),
                                     low=low.tolist(),
                                     wps=[list(p) for p in self.plan.waypoints],
                                     geo=self.plan.geodesic_m,
                                     wl=st.wl, wr=st.wr, state=st.state,
                                     # what reached the board: wl and wr plus the push
                                     wout=[round(written[0], 3), round(written[1], 3)],
                                     enc=getattr(self.act, "enc", None),
                                     # WHICH source produced obs 13/14 this
                                     # step. A drive log that cannot say
                                     # where its proprioception came from
                                     # cannot be used to judge it - which is
                                     # how the model survived four months.
                                     vsrc=getattr(self.act, "vel_source_live",
                                                  None),
                                     # The pose the policy actually steered
                                     # on, and how far ahead of the measured
                                     # one it was. Without these a log
                                     # cannot say whether the correction was
                                     # live, which is the mistake 17.3
                                     # records about vsrc.
                                     # the lead ACTUALLY used, which is the
                                     # constant plus this step's measured
                                     # arrival age - not the flag
                                     plead=round(getattr(self, "_lead_used",
                                                         self.pose_lead_s), 3),
                                     yawp=round(lyaw, 5),
                                     # metres FAST-LIO has moved beyond what
                                     # the tracks rolled in the current
                                     # disagreement, 0 when there is none.
                                     # pose_slip.ACC_M is where it acts.
                                     slip=round(self.slip.accumulated_m, 3),
                                     # ODOM ARRIVAL AGE, so POSE_LEAD_S can
                                     # be FITTED instead of guessed. The
                                     # total pose age is this plus
                                     # FAST-LIO's own internal lag, and only
                                     # the second half is a constant.
                                     # Measured total varies by drive - 273
                                     # to 330 ms on 2026-08-23_23-35-45 with
                                     # a sick loop, 160 to 174 ms on
                                     # 2026-08-24_01-45-18 with a healthy
                                     # one - so a flat 0.26 under-leads on
                                     # one and over-leads on the other. The
                                     # split between arrival age and
                                     # estimator lag has never been
                                     # separated because this was not
                                     # logged. One drive with it will do it,
                                     # and then the lead can track the
                                     # loop's health instead of averaging
                                     # over it. Not made adaptive here on
                                     # purpose: instrument first, then tune,
                                     # or the constant is another guess.
                                     oage=(None if self.src.t_odom is None
                                           else round(now - self.src.t_odom, 4)),
                                     i2c=self._i2c_health(),
                                     # WHERE THE CAMERA WAS POINTING, and
                                     # what it was TOLD to point at. See
                                     # GimbalWorker._build_snapshot for why
                                     # both, why it rides per step and what
                                     # it costs. None with no gimbal, which
                                     # is a different claim from an angle of
                                     # zero and is recorded as one.
                                     gim=self._gimbal_health(),
                                     # PER-STAGE MILLISECONDS. CLAUDE.md 17.7
                                     # measured stalls recurring at ~6 Hz,
                                     # lasting ~115 ms and eating 36-45% of
                                     # wall time, and could not say WHERE
                                     # because nothing was timed. 16.11 item
                                     # 2 blames replans; 17.7 measured replan
                                     # steps as FASTER than average, so that
                                     # is already disproved and this is what
                                     # settles it. One dict of rounded ms per
                                     # step, about 3 us to collect.
                                     tms=self._stage_ms())

                now = time.monotonic()
                _t2 = _mark()
                if now >= next_pub:
                    next_pub = now + 1.0 / PUBLISH_HZ
                    self._publish((x, y, yaw), (v, w), (st.wl, st.wr),
                                  rays, valid, low, st, phase)
                if now >= next_map:
                    next_map = now + 1.0 / MAP_CACHE_HZ
                    self._refresh_map_cache()
                if self.cloud is not None and now >= next_cloudlog:
                    next_cloudlog = now + 1.0 / CLOUD_LOG_HZ
                    if self.logger:
                        self.logger.event("cloud", **self._cloud_health())
                        # An EVENT at 1 Hz, not a per-step field. These logs
                        # already reach 778 MB for one session (CLAUDE.md
                        # 26.4) and a dozen more numbers at 50 Hz is not free.
                        if self.camera is not None:
                            self.logger.event("camera",
                                              **self._camera_health())
                self._stage["log"] = _t2 - _t
                self._stage["pub"] = _mark() - _t2
                # the whole iteration, so the stages can be read as shares
                self._stage["loop"] = real_dt

                self.step += 1
                next_t += dt
                sleep = next_t - time.monotonic()
                if sleep < -0.5:
                    # Fell badly behind (a big replan, or the Jetson thermally
                    # throttled). Re-base rather than sprint to catch up, which
                    # would run the policy far faster than it trained.
                    next_t = time.monotonic()
                else:
                    time.sleep(max(0.0, sleep))
        except KeyboardInterrupt:
            reason = "interrupted"
        finally:
            try:
                ok = self.act.stop()
                if ok is False:
                    # The board took the command and the wheels kept turning.
                    # Nothing else runs after this, so the only remaining
                    # remedy is physical. Say so where a human will see it.
                    msg = ("STOP NOT CONFIRMED - the wheels were still turning "
                           "after repeated stop commands. CUT POWER TO THE "
                           "MOTORS NOW. (CLAUDE.md 16.4: this board drops I2C "
                           "writes, and it holds its last speed command with "
                           "no timeout.)")
                    self.log(msg)
                    print("\n" + "!" * 70 + f"\n{msg}\n" + "!" * 70,
                          flush=True)
                    if self.logger:
                        self.logger.event("stop_unconfirmed")
            except Exception:                          # noqa: BLE001
                self.log("actuator refused to stop cleanly")
            if self.logger:
                self.logger.event("stopped", reason=reason, steps=self.step)
            if self._route_pool is not None:
                self._route_pool.shutdown(wait=False, cancel_futures=True)
        return reason

    def _i2c_health(self):
        """Write-verification counters, or None if not driving a real board.

        set_speed is one 4-byte block [right, left, 0, 0]; a write that loses
        contact after byte 0 commands the RIGHT track and leaves the LEFT
        holding zero. Logged so a drive can be read for how often the harness
        actually glitched, rather than inferring it from the tank's motion.
        """
        br = getattr(getattr(self, "act", None), "bridge", None)
        if br is None:
            return None
        return {"retry": br.write_retries, "trunc": br.write_truncated,
                "fail": br.write_failures, "err": br.write_errors}

    def _camera_health(self):
        """Camera worker counters, or None when there is no camera.

        Every field names a DIFFERENT reason the room is not colouring, which
        is the whole point of them being separate. CLAUDE.md 26 is the record
        of a cloud that froze for months while every counter that could have
        said so was computed and thrown away:

            frames 0                 nothing arriving. Pi, link or endpoint.
            frames rising, fused 0   arriving and not being used: look at
                                     no_pose (the estimator, or the clock
                                     offset) or malformed (the wire).
            fused rising, coloured 0 the fusion is refusing everything, and
                                     `occluded` / `no_depth` / `off_image` /
                                     `depth_edge` say which refusal it is.
                                     All of them at once is an extrinsic.
            quiet_s climbing         the stream stopped and nothing said so.
        """
        c = getattr(self, "camera", None)
        return None if c is None else c.stats()

    def _gimbal_health(self):
        """The gimbal's per-step block, or None when there is no gimbal.

        ONE ATTRIBUTE READ of a dict the gimbal thread already finished. It
        must stay that way: anything here that touched the serial port would
        put a 0.2 s write timeout on the 50 Hz loop, which is CLAUDE.md 21.4
        with a different device on the end of it.
        """
        g = getattr(self, "gimbal", None)
        return None if g is None else g.snapshot()

    def _cloud_health(self):
        """CloudMap counters, or None when the cloud layer is off.

        `full` is the one that matters and it is a CLIFF, not a slope: at
        `voxels == max_voxels` the map stops publishing new geometry
        permanently - measured, 30 scans of a brand new obstacle directly
        ahead published zero voxels - because CloudMap is append-only and
        evicts nothing. Everything the robot sees after that point is
        invisible to the console with no error anywhere.

        `scans_dropped` separates that from the other way the display can
        stall: the worker's mailbox holds one scan, so a worker that cannot
        keep up silently discards. It should stay at zero - which is exactly
        why it is worth logging, since a nonzero value means something
        changed.

        `full` is no longer permanent, because the cloud carves now: a map at
        the cap gives slots back as the room is re-looked-at. It still means
        something upstream is wrong, so it is still reported.

        `fold` is the worker's own cost for the last scan, in milliseconds. It
        is the number that says whether carving is affordable on this host,
        and it is logged rather than argued about: a fold that creeps past the
        100 ms scan interval shows up here as `sdrop` climbing, and the two
        together name the cause. `state` is LIVE or LOCKED, because a frozen
        map that looks stalled and a stalled map that looks frozen are the
        same picture (CLAUDE.md 17.3: a run that cannot say what contract it
        ran under cannot be read).
        """
        c = getattr(self, "cloud", None)
        if c is None:
            return None
        # NEVER WAIT FOR THE WORKER: this runs on the control thread at
        # 10 Hz and the worker holds the lock for most of a 74-152 ms fold.
        # See CloudMap.stats and CLAUDE.md 39.1.
        st = c.stats(block=getattr(self, "blocking_loop", False))
        return {"vox": st["voxels"], "drop": st["dropped"],
                "scans": st["scans"], "sdrop": st["scans_dropped"],
                "cuts": st["cuts"], "full": bool(st["full"]),
                "carved": st["carved"], "slots": st["slots"],
                "dead": st["dead"], "state": st["state"],
                # THE RESET COUNTER. A compaction renumbers slots and bumps
                # the epoch, which invalidates every browser's cursor and
                # resends the whole room - seconds of visible refilling. It
                # used to be inferable only from a `dead` sawtooth, so "the
                # console keeps rescanning the room" had no number anywhere
                # in the log. This is that number, and it is the first thing
                # to read when a drift is suspected: a healthy room carves
                # nothing, retires nothing, and never bumps.
                "epoch": st["epoch"],
                "fold": st["fold_ms"], "col": st["coloured"],
                "cap": c.max_voxels,
                "built": (None if getattr(self, "cloud_built", None) is None
                          else self.cloud_built.count)}

    # -- velocity -----------------------------------------------------------

    def _lead_pose(self, pose, v: float, w: float):
        """The pose the policy and the planner should steer on: the measured
        one, advanced by POSE_LEAD_S of its own known lateness.

        Returns (x, y, yaw). With `pose_lead_s` 0 it returns `pose`
        unchanged, byte for byte, so this is a switchable correction and not
        a silent behaviour edit.

        WHAT MAY AND MAY NOT USE IT:

          policy, planner, arrival check   YES - they read a heading error,
                                           and a late heading error is the
                                           overshoot (see POSE_LEAD_S)
          grid.update / extract_rays       NO  - the cloud was registered at
                                           the pose FAST-LIO reported, and
                                           the simulator likewise casts its
                                           rays from the true pose at scan
                                           time and delivers them late
                                           (S.LATENCY_MS_RANGE). Leading the
                                           ray origin would desynchronise
                                           the map from the sensor that
                                           filled it.
          safety.feed_pose                 NO  - the divergence check exists
                                           to catch a lying estimator, and
                                           it has to see the raw stream. A
                                           predicted pose would launder
                                           exactly the jumps it looks for.

        The yaw uses the ENCODER rate, which is the honest half of the
        proprioception: measured against the pose over the same drive it
        came out at gain 0.95 and corr 0.968. Position advances along the
        MIDPOINT heading, which is the second-order-correct arc rather than
        the straight line - at 0.52 rad of turn a straight-line step is 4%
        long and points 15 deg wrong.
        """
        lead = self.pose_lead_s
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        if lead <= 0.0:
            return x, y, yaw
        # plus however long ago this particular message actually arrived
        lead = clamp_pose_lead(lead + self._odom_age())
        self._lead_used = lead
        dyaw = max(-POSE_LEAD_MAX_RAD, min(POSE_LEAD_MAX_RAD, w * lead))
        ds = max(-POSE_LEAD_MAX_M, min(POSE_LEAD_MAX_M, v * lead))
        mid = yaw + 0.5 * dyaw
        return (x + ds * math.cos(mid), y + ds * math.sin(mid), yaw + dyaw)

    def _stage_ms(self):
        """This step's per-stage timings, in whole tenths of a millisecond.

        Rounded rather than raw because the log is already the largest
        artefact a drive produces, and a tenth of a millisecond is two
        orders below the 40 ms that matters here.
        """
        return {k: round(v * 1000.0, 1) for k, v in self._stage.items()}

    def _odom_age(self) -> float:
        """How long ago the pose we are holding actually arrived.

        This is the HALF OF THE LAG THAT IS NOT A CONSTANT, and it is free
        to measure. Clamped at the ceiling so a stalled source cannot ask
        for an unbounded prediction; negative (a source stamping ahead of
        the clock, as sim_server's did before 15.4) reads as zero.

        ON self._clock AND NOT time.monotonic: the source stamps t_odom on
        ITS clock, and in the simulator that is the tank's own, not wall
        time. Ageing across the two measures the loop's real-time deficit -
        which only ever grows - so this would saturate at the ceiling and
        predict half a second ahead against a source with no lag at all.
        That is CLAUDE.md 15.4's silent killer, one field further on.
        """
        t = getattr(self.src, "t_odom", None)
        if t is None:
            return 0.0
        return float(min(max(self._clock() - float(t), 0.0),
                         POSE_LEAD_CEILING_S))

    def _vel_from_wheels(self) -> Tuple[float, float]:
        """Encoders, not pose differentiation. HANDOFF 0.3 defect 5: on a
        STATIONARY tank, differentiating FAST-LIO's 12 Hz pose produced up to
        0.109 m/s and 0.266 rad/s of pure noise straight into obs idx 10/11."""
        wl, wr = self.act.wheel_speeds()
        v = 0.5 * (wl + wr) * S.WHEEL_RADIUS_M
        w = S.YAW_GAIN * (wr - wl)
        return float(v), float(w)

    def _watch_slip(self, new_odom: bool, x: float, y: float,
                    v: float) -> Optional[str]:
        """Hold FAST-LIO's pose against the encoders. See pose_slip.

        Returns "stop", "warn" or None. WHO IS DRIVING decides the response.
        While the policy drives (AUTO, EXPLORE) a slipping pose is steering
        the tank and painting the map, so it latches the same stop a
        divergence does, the loop stops painting, and clearing the estop
        clears it. Under a human (MANUAL, IDLE, ESTOP) the commonest cause
        is the human: lifting or pushing the AMR moves the pose and not the
        tracks. There it warns once and logs.

        Only judged on ENCODER speed: compared against the command model,
        or against a speed differentiated from this same pose, it would be
        the pose checking itself.
        """
        measured = (self.vel_from_wheels and getattr(
            self.act, "vel_source_live", None) == "encoder")
        self.slip.feed_wheels(self._clock(), v, measured)
        if not new_odom or self.src.t_odom is None:
            return None
        vd = self.slip.feed_pose(float(self.src.t_odom), x, y)
        if vd is None:
            return None
        mode = self.arbiter.mode
        reason = vd.reason()
        if mode in (MODE_AUTO, MODE_EXPLORE):
            action = "stop"
            self.safety.latch_diverged(reason)
            self.arbiter.estop(True)
            self._note = "pose disagrees with the wheels - stopped"
        else:
            action = "warn"
            self._note = "pose disagrees with the wheels - map may be off"
        self.log(f"{self._note}: {reason}")
        if self.logger:
            self.logger.event("pose_slip", action=action, mode=mode,
                              acc_m=round(vd.accumulated_m, 3),
                              held_s=round(vd.held_s, 2),
                              pose_m=round(vd.pose_m, 3),
                              wheels_m=round(vd.wheels_m, 3),
                              x=round(x, 3), y=round(y, 3))
        return action

    # -- planning -----------------------------------------------------------

    def _replan(self, robot_xy) -> None:
        """Re-anchor the waypoints to where the tank is standing NOW.

        THE GEODESIC FIELD IS CACHED, and that is the whole point. Measured on
        drive_v3_2026-08-24_19-33-51, 80 s of real driving:

            plan stage            median 103.5 ms, p95 140, max 148
            every other stage     under 1.4 ms
            659 replans, 69.9 s spent inside the planner
            POLICY DECISIONS      6.6 Hz against a trained 12.5 Hz
            board holding ONE command   74% of driving time, in gaps > 80 ms

        The loop ran four fast iterations then stalled 103-148 ms, so the
        board latched its last command through the stall while the tank kept
        turning - about 13 deg of rotation nobody asked for, then a correction
        computed from sensor data sampled BEFORE the stall. That is the
        overturning loop, and none of it is the policy.

        97% of that cost is `wf.distance_field_m` flooding the geodesic from
        the GOAL, which does not depend on where the robot is. Measured on a
        real 8 m map: build_route 22.5 ms, route_from 0.14 ms - 158x. So the
        field is rebuilt on a timer and the descent runs every call.

        THIS MAKES THE ROBOT MORE LIKE TRAINING, NOT LESS. sim/tank_task
        rebuilds its plan field every S.REPLAN_PERIOD_S (2.0 s) and descends
        at WAYPOINT_EVERY (10 Hz). The robot was rebuilding it at 6 Hz and
        paying for it on the control thread. FIELD_REBUILD_S is that same
        constant, imported rather than retyped.

        The cache is invalidated by `wp.route_key`: the goal, the geofence,
        the through-unknown flag, and the map's ORIGIN AND SHAPE - the world
        map pads and recentres as the tank explores (world_map.py:215 moves
        `_ox`), which would otherwise leave a cached field indexing the wrong
        cells. EXPLORE rebuilds every call regardless, because its goal is
        chosen from the frontier each time.
        """
        c = self.cfg.snapshot()
        mode = self.arbiter.mode
        if mode not in (MODE_AUTO, MODE_EXPLORE) or self.goal is None:
            if mode != MODE_EXPLORE:
                return

        if mode == MODE_EXPLORE:
            try:
                field = wp.build_field(
                    self.world, geofence=self.cfg.geofence,
                    through_unknown=c["plan_through_unknown"])
            except ValueError:
                return
            goal, status = wp.frontier_goal(self.world, robot_xy,
                                            geofence=self.cfg.geofence)
            self.explore_status = status
            if goal is None:
                self.goal = None
                self.plan = wp.Plan(reason="exploration complete")
                self.arbiter.set_mode(MODE_IDLE)
                self._note = "explored everything reachable"
                return
            self.goal = goal
        if self.goal is None:
            return

        key = wp.route_key(self.world, self.goal, self.cfg.geofence,
                           c["plan_through_unknown"])
        now = self._clock()
        if not self.blocking_loop and mode != MODE_EXPLORE:
            self._replan_background(robot_xy, key, c, now)
            return
        # THE PRE-2026-10-15 PATH, kept byte for byte: --blocking-loop, and
        # EXPLORE, whose goal moves to a new frontier on every call so there
        # is no field to keep using while another is built.
        stale = (self._route is None or self._route.key != key
                 or (now - self._route_t) >= FIELD_REBUILD_S)
        if stale:
            try:
                rf, reason = wp.build_route(
                    self.world, self.goal, geofence=self.cfg.geofence,
                    through_unknown=c["plan_through_unknown"])
            except ValueError:
                return
            if rf is None:
                self._route = None
                self.plan = wp.Plan(reason=reason)
                return
            self._route, self._route_t = rf, now
        self.plan = wp.route_from(self._route, robot_xy, LOOKAHEADS_M)

    def _replan_background(self, robot_xy, key, c, now) -> None:
        """_replan with the field REFRESH on a worker thread.

        THE REFRESH WAS THE LAST STALL ON THE CONTROL THREAD. Measured
        2026-10-15 on maps/room.npz (16 x 20 m), alone on this Jetson with
        nothing else running: build_route 196 ms, 163 ms of it the min-plus
        wavefront over a 200 x 160 plan grid, and it grows faster than the
        map does. Every FIELD_REBUILD_S that was 196 ms of wheels latched on
        one command; on drive_v3_2026-10-13_18-24-02 the rebuild ran p95
        184 ms, max 249 (CLAUDE.md 38.1, 39.3).

        So, for a goal this node already has an answer for, the refresh is
        handed to `_route_pool` and the descent keeps running on the field it
        has - which is what happens for the 2 s between refreshes anyway.
        The new field is used from the first replan after it lands, stamped
        with the time its map was copied, so FIELD_REBUILD_S still measures
        how old the MAP under the route is.

        A goal with NO answer yet (a new one that did not come through
        `goto`, or a changed geofence or through-unknown flag) is built here,
        inline, exactly as before: there is no field to keep using, and the
        caller needs the answer now. `goto` seeds the cache itself, so a goal
        set from the console costs one build, not the two it used to.

        A goal the last build called UNROUTABLE (off the map, inside an
        obstacle, outside the fence) stays unroutable until a retry says
        otherwise, and the retry goes to the worker as soon as it is free.
        Those refusals happen before the wavefront, so the old inline retry
        every 5th step was cheap while it kept failing - and cost a full
        build on the control thread the moment the goal became reachable
        again. That build is the one the worker now takes.
        """
        fence = self.cfg.geofence
        through = c["plan_through_unknown"]
        self._collect_route(key)
        rf, fail = self._route, self._route_fail
        usable = rf is not None and wp.same_goal(rf.key, key)
        failed = fail is not None and wp.same_goal(fail[0], key)
        if not usable and not failed:
            try:
                rf, reason = wp.build_route(self.world, self.goal,
                                            geofence=fence,
                                            through_unknown=through)
            except ValueError:
                return
            self._set_route(rf, reason, key, now)
        elif (failed or rf.key != key
              or (now - self._route_t) >= FIELD_REBUILD_S):
            # unroutable, or the map moved under the field, or it is due
            self._request_route(key, fence, through, now)
        if self._route is not None and wp.same_goal(self._route.key, key):
            self.plan = wp.route_from(self._route, robot_xy, LOOKAHEADS_M)
        elif self._route_fail is not None:
            self.plan = wp.Plan(reason=self._route_fail[1])

    def _set_route(self, rf, reason: str, key, t: float) -> None:
        """Install a build's answer. A failure clears the field, exactly as
        the inline path does, so the tank stops rather than following a
        route to a goal it has just been told it cannot reach."""
        if rf is not None:
            self._route, self._route_t, self._route_fail = rf, t, None
        else:
            self._route, self._route_fail = None, (key, reason, t)

    def _request_route(self, key, fence, through, now) -> None:
        """Hand one route build to the worker. A no-op while one is in
        flight. The FIELD is built here (about 3 ms) because it reads the
        live map; the worker gets that copy and the key and never touches
        `self.world`, which this thread keeps changing."""
        if self._route_job is not None:
            return
        try:
            field = wp.build_field(self.world, geofence=fence,
                                   through_unknown=through)
        except ValueError:
            return
        if self._route_pool is None:
            self._route_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="route")
        fut = self._route_pool.submit(_build_route_job, self.goal, field,
                                      fence, through, key)
        self._route_job = (fut, key, now)

    def _collect_route(self, key) -> None:
        """Install a finished background build, if there is one and it is
        still for the goal being driven to."""
        job = self._route_job
        if job is None or not job[0].done():
            return
        self._route_job = None
        fut, jkey, t_sub = job
        try:
            rf, reason, ms = fut.result()
        except Exception as exc:                       # noqa: BLE001
            # The inline path returns on ValueError and keeps its field; a
            # worker that raised gets the same treatment, and is retried at
            # the next refresh.
            self.log(f"route build failed on the worker: {exc!r}")
            return
        if not wp.same_goal(jkey, key):
            return                  # built for a goal that has since changed
        self._set_route(rf, reason, jkey, t_sub)
        if self.logger:
            # ONE EVENT PER BACKGROUND BUILD, about one every 2 s. The build
            # no longer shows in `tms`, so this is where its cost and how
            # late it landed are recorded.
            self.logger.event("route", ms=round(ms, 1),
                              lag_ms=round((self._clock() - t_sub) * 1e3, 1),
                              ok=rf is not None, reason=reason)

    # -- who drives the wheels ----------------------------------------------

    def _feed_gimbal_obs(self) -> None:
        """The gimbal's MEASURED pose into the policy observation.

        The input half of the learned-aiming loop. `GimbalWorker.set_aim`
        carries the policy's aim OUT to the servo; this carries the servo's
        answer BACK into the five tail dims of the 263-dim observation, via
        `tank_runtime_v3.push_gimbal`.

        NOTHING CALLED push_gimbal BEFORE THIS. The runtime has exposed it
        since the gimbal landed and the node never used it, so the policy
        read `GimbalState(0, 0, 0, 0)` for an entire drive while the
        simulator trained it against a live one - CLAUDE.md section 22 with
        the sign flipped, and the exact hole `set_aim`'s own docstring
        describes on the output side. See `GimbalWorker.measured_state` for
        what it costs: the camera cannot leave a 22.4 deg cone.

        SILENT WHEN THERE IS NOTHING TO SAY, LOUD WHEN IT MATTERS. No
        gimbal, no policy or a 258-dim contract are all ordinary and are
        just counted. A board that is not reporting while the POLICY is the
        thing aiming is none of those: the aim is being computed from a
        fiction, so it says so once and then stops, because a message per
        step at 50 Hz is a message nobody reads (CLAUDE.md 16.12).
        """
        if self.policy is None or not S.GIMBAL_ENABLED:
            return
        st = self.gimbal.measured_state() if self.gimbal is not None else None
        if st is None:
            self._gobs_missing += 1
            if S.GIMBAL_POLICY_AIMS and not self._gobs_warned:
                self._gobs_warned = True
                cone = GB.MAX_PAN_RATE_DPS * GB.POLICY_DT_S
                self.log(
                    "GIMBAL    : the policy is aiming the camera but the "
                    "board is not reporting a position, so its aim "
                    "integrates from a frozen centre and the camera cannot "
                    f"leave a +/-{cone:.1f} deg cone")
                if self.logger:
                    self.logger.event("gimbal_obs_blind",
                                      cone_deg=round(cone, 1),
                                      step=self.step)
            return
        self.policy.push_gimbal(st.pan_deg, st.tilt_deg,
                                st.pan_rate_dps, st.tilt_rate_dps)
        self._gobs_pushed += 1

    def _apply_lead(self, st, phase) -> Tuple[float, float]:
        """The wheel speeds to write: the safety layer's, plus the command lead when it is on.

        ONLY THE POLICY'S COMMAND GOES THROUGH THE LEAD. A safety stop writes exactly what the layer
        said, so nothing here can add motion to a stop it ordered. Hand driving and the escape are not
        smoothed, so they would hit it as a full step. In all of those the filter is reset, so it cannot
        kick when the policy resumes. See cmd_lead.py.
        """
        if self.cmd_lead is None:
            return st.wl, st.wr
        now = self._clock()
        dt, self._lead_t = now - self._lead_t, now
        # The operator's speed limit binds the push as well. The safety layer has already applied it to
        # the command, so a fixed 8.18 here would let every change of command through past it.
        self.cmd_lead.max_radps = self.safety.cfg.max_wheel_radps
        if st.state != STATE_OK or phase not in POLICY_PHASES:
            self.cmd_lead.reset(st.wl, st.wr)
            return st.wl, st.wr
        return self.cmd_lead.step(st.wl, st.wr, dt)

    def _command_wheels(self, mode, pose, v, w, k) -> Tuple[float, float, str]:
        c = self.cfg.snapshot()
        # The safety layer's own limits track the live config. It is not a
        # mode and it applies to MANUAL too.
        self.safety.cfg.max_wheel_radps = c["max_wheel_radps"]
        self.safety.cfg.stop_distance = c["stop_distance"]

        if mode == MODE_ESTOP:
            self.safety.set_goal_valid(True)   # not a goal problem; stay quiet
            return 0.0, 0.0, mode.lower()

        # THE SCAN OUTRANKS IDLE, and that ordering is load bearing. The node
        # boots in IDLE, so with the scan below the IDLE check the startup
        # pivot never ran and the console's "Spin and scan" button did nothing
        # at all - it set a state machine that was never ticked. A pivot is
        # safe by construction (the chassis sweeps only its own circumradius)
        # and ESTOP still outranks it.
        if self._scan is not None and not self._scan.done:
            x, y, yaw = pose
            cov = self.grid.coverage((x, y), yaw)
            if self._scan.update(yaw, time.monotonic(), cov):
                self._note = ("startup scan timed out, map may be thin"
                              if self._scan.timed_out else "startup scan done")
                self.log(self._note)
                if self.logger:
                    self.logger.event("scan_done",
                                      timed_out=self._scan.timed_out,
                                      rotation_deg=math.degrees(self._scan.rotation),
                                      coverage=self._scan.coverage)
            self.safety.set_goal_valid(True)   # the scan IS the task for now
            swl, swr = self._scan.wheels()
            return swl, swr, "scan"

        if mode == MODE_IDLE:
            self.safety.set_goal_valid(True)
            return 0.0, 0.0, "idle"

        if mode == MODE_MANUAL:
            mv, mw, fresh = self.arbiter.manual_command()
            self.safety.set_goal_valid(True)
            if not fresh:
                return 0.0, 0.0, "manual_stale"
            # Manual is scaled by the same slider, but NOT time dilated: there
            # is no trained per-step displacement to preserve, and an operator
            # expects the stick to mean what it says right now.
            s = c["speed_scale"]
            wl, wr = cmd_to_wheels(mv * s, mw * s,
                                   wheel_max=c["max_wheel_radps"])
            return wl, wr, "manual"

        # AUTO / EXPLORE
        x, y, yaw = pose
        if self.goal is not None:
            to_goal = math.hypot(self.goal[0] - x, self.goal[1] - y)
            # THE ROUTE'S OWN END, once the planner has had to MOVE it. goto
            # already stores a goal nudged at the click as self.goal, but the
            # 2 s refresh rebuilds the route for self.goal against a map that
            # has grown since, and when that goal has become blocked the
            # planner nudges it again, up to wp.GOAL_NUDGE_M, without telling
            # self.goal. Measured on drive_v3_2026-11-09_23-57-28 leg 2: the
            # route's end walked (4.85,-0.05) -> -0.15 -> -0.25 as the wall
            # beside the goal filled in, the AMR sat within 0.25 m of it for
            # 16.4 s of the 27.6 s leg, never came closer than 0.280 m to
            # self.goal, stalled, and was cancelled. Reaching the end of the
            # only route there is IS arriving: it is as close as the map
            # allows, which is the same promise a nudge at the click makes.
            end = self.plan.goal_xy if (self.plan.ok and self.plan.nudged) \
                else None
            at_end = (end is not None and math.hypot(end[0] - x, end[1] - y)
                      < c["arrival_radius"])
            if to_goal < c["arrival_radius"] or at_end:
                if mode == MODE_AUTO:
                    where = "goal" if to_goal < c["arrival_radius"] else "route_end"
                    self.goal = None
                    self.plan = wp.Plan(ok=True, reason="arrived")
                    self.arbiter.set_mode(MODE_IDLE)
                    self._note = ("arrived" if where == "goal" else
                                  f"arrived as close as the map allows, "
                                  f"{to_goal:.2f} m from the goal")
                    self.log(self._note)
                    if self.logger:
                        self.logger.event("arrived", x=x, y=y, at=where,
                                          goal_m=round(to_goal, 3))
                    return 0.0, 0.0, "arrived"
                self.goal = None            # EXPLORE picks the next frontier
                return 0.0, 0.0, "explore_hop"

        if self.policy is None or not self.plan.ok or len(self.plan.waypoints) < 2:
            # No route is a STOP, never "drive at it anyway". It is ALSO fed
            # to the stall watcher, because a route that keeps vanishing is
            # how a map full of phantoms wedges the tank - 930 of 2288 AUTO
            # steps on drive_v3_2026-08-24_02-20-43 - and an earlier version
            # of this that skipped these steps missed that wedge entirely.
            self.safety.set_goal_valid(False)
            if self.goal is not None and self._stall_tick(
                    (x, y, yaw), float("inf")):
                return 0.0, 0.0, "stalled"
            return 0.0, 0.0, "no_route"

        self.safety.set_goal_valid(True)

        # AN ESCAPE IN PROGRESS OUTRANKS THE POLICY, because the policy is
        # what got here. It is bounded in distance and in time by
        # construction (stall_watch.Escape), so it cannot become a mode the
        # tank gets stuck in - which would be the same bug one level up.
        if self.escape.active:
            ev, ew, ephase = self.escape.step(time.monotonic(), (x, y, yaw))
            if not self.escape.active:
                self.stall.reset()
                self._note = f"escape finished ({ephase})"
                self.log(self._note)
                if self.logger:
                    self.logger.event("escape_end", phase=ephase, x=x, y=y)
            if ephase:
                # real units, not dilated: this is a scripted manoeuvre and
                # there is no trained per-step displacement to preserve
                ewl, ewr = cmd_to_wheels(ev, ew,
                                         wheel_max=c["max_wheel_radps"])
                return ewl, ewr, ephase

        # The v3 policy reads the goal directly (obs 10-12) and derives the
        # arrival-facing error from it (obs 6-8), so the goal is part of the
        # contract now, not just something the planner consumed. `self.goal`
        # is never None here: _replan() leaves plan.ok False without one and
        # the no_route branch above has already returned.
        goal = self.goal if self.goal is not None else self.plan.waypoints[-1]
        cv, cw = self.policy.step((x, y, yaw), self.plan.waypoints, goal,
                                  v * k, w * k,
                                  is_final=(self.plan.geodesic_m < LOOKAHEADS_M[1]),
                                  dt=getattr(self, "_real_dt", None))

        # IS IT GETTING ANYWHERE? Fed with the command, not the measurement,
        # so a tank pinned against something by its own throttle still
        # counts as trying. The wedge this exists for was rotating at
        # 1103 deg over 53 s, so every speed- or motion-based test would
        # have called it healthy.
        # A NEW GOAL IS A NEW BASELINE. The watcher remembers the best
        # geodesic it has seen, and a goal further away than the last one
        # can never beat it - so without this a goal change would be
        # reported as a stall exactly `window_s` later, every time.
        if self._stall_tick((x, y, yaw), self.plan.geodesic_m,
                            turn_sign=1.0 if cw >= 0 else -1.0):
            return 0.0, 0.0, "stalled"

        wl, wr = cmd_to_wheels(cv / k, cw / k, wheel_max=c["max_wheel_radps"])
        return wl, wr, mode.lower()

    def _stall_tick(self, pose, geodesic_m: float,
                    turn_sign: float = 1.0) -> bool:
        """Feed the stall watcher and start an escape if it fires."""
        x, y, yaw = pose
        goal = self.goal
        # A NEW GOAL IS A NEW BASELINE. The watcher remembers the best
        # geodesic it has seen, and a goal further away than the last one
        # could never beat it - so without this a goal change would be
        # reported as a stall exactly `window_s` later, every time.
        if goal != self._stall_goal:
            self._stall_goal = goal
            self.stall.reset()
        if not self.stall.update(time.monotonic(), geodesic_m,
                                 wants_to_move=goal is not None):
            return False
        rear = self._last_rear
        self.escape.begin(time.monotonic(), (x, y, yaw),
                          rear_m=None if rear is None else rear[0],
                          rear_valid=None if rear is None else rear[1],
                          turn_sign=turn_sign)
        self._note = "stalled - escaping"
        self.log(f"stalled: no route or no geodesic progress for "
                 f"{self.stall.window_s} s")
        if self.logger:
            self.logger.event("stall", x=round(x, 3), y=round(y, 3),
                              geodesic_m=(round(geodesic_m, 2)
                                          if math.isfinite(geodesic_m)
                                          else None),
                              phase=self.escape.phase)
        return True

    # -- publishing ---------------------------------------------------------

    def _publish(self, pose, vel, wheels, rays, valid, low, st, phase) -> None:
        goal_json = None
        if self.goal is not None:
            goal_json = {"x": round(self.goal[0], 3), "y": round(self.goal[1], 3),
                         "reachable": bool(self.plan.ok),
                         "geodesic_m": (round(self.plan.geodesic_m, 2)
                                        if math.isfinite(self.plan.geodesic_m)
                                        else None),
                         "reason": self.plan.reason}
        snap = build_snapshot(
            t=time.monotonic() - self.t0, mode=self.arbiter.mode, pose=pose,
            vel=vel, wheels=wheels, goal=goal_json, path=self.plan.path,
            waypoints=self.plan.waypoints, rays=rays, ray_valid=valid,
            ray_low=low, cfg=self.cfg.snapshot(), safety_state=st.state,
            safety_reasons=st.reasons, explore=self.explore_status,
            battery_mv=self._battery(), map_rev=self.world.rev, phase=phase,
            note=self._note,
            vsrc=str(getattr(self.act, "vel_source_live", "") or ""))
        snap["step"] = self.step
        snap["scan"] = (None if self._scan is None else
                        {"done": self._scan.done,
                         "rotation_deg": round(math.degrees(self._scan.rotation), 1),
                         "coverage": round(self._scan.coverage, 3),
                         "target": self._scan.coverage_target})
        # CLOUD LIVENESS, on the STATE channel rather than the map channel,
        # and the distinction is the whole point. `CloudMap.delta` returns
        # None when a client has seen everything, so a cloud that has stopped
        # growing sends NO map frames at all - and on the wire that is
        # byte-identical to a dead link, a crashed worker, or a LiDAR that has
        # stopped publishing. The console could not tell those apart, which is
        # why "it stopped updating" was unreadable.
        #
        # The state snapshot ships at STATE_HZ unconditionally, so `scans`
        # ticking here is positive proof the robot is still folding scans even
        # while `vox` stands still. The two together name the fault:
        #
        #   scans ticking, vox growing     healthy
        #   scans ticking, vox static      nothing NEW in view, or `full`
        #   scans static                   the worker or the LiDAR stopped
        snap["cloud"] = self._cloud_health()
        snap["camera"] = self._camera_health()
        # WHERE THE CAMERA IS LOOKING, for the console. A viewer that draws a
        # coloured room with no idea which way the lens was pointing cannot
        # tell a sweep from a stuck servo, and those look identical on a
        # screen (CLAUDE.md 13.7 item 4, the viewer that drew every ray
        # pointing somewhere the robot never looked and looked entirely
        # normal doing it).
        snap["gimbal"] = self._gimbal_health()
        # WHERE THIS FRAME STARTED, so a viewer can put `pose` into a real
        # room (twin_server.room_pose). Constant, and about 60 bytes.
        snap["odom_origin"] = self._odom_origin
        # For a viewer that never saw the caps, such as the doors page.
        snap["lidar"] = not self.no_lidar
        self.snapshots.publish(snap)

    def _publish_boot(self, note: str) -> None:
        self.snapshots.publish({"type": "state", "t": time.monotonic() - self.t0,
                                "mode": self.arbiter.mode, "boot": True,
                                "note": note, "config": self.cfg.snapshot(),
                                "map_rev": self.world.rev})

    def _battery(self) -> Optional[int]:
        fn = getattr(self.act, "battery_mv", None)
        if fn is None:
            return None
        try:
            return int(fn())
        except Exception:                              # noqa: BLE001
            return None

    # -- commands -----------------------------------------------------------

    def _begin_scan(self) -> None:
        c = self.cfg.snapshot()
        self._scan = PivotScan(c["max_wheel_radps"], **self._scan_kw)

    def _apply_commands(self) -> None:
        for cmd, reply in self.commands.drain():
            try:
                ack = self._handle(cmd)
            except Exception as exc:                   # noqa: BLE001
                # A malformed command from a browser must never take the loop
                # down. Answer it and keep driving.
                ack = Ack(False, str(cmd.get("cmd", "?")),
                          reason=f"{type(exc).__name__}: {exc}")
            ack.id = cmd.get("id", ack.id)
            if self.logger and cmd.get("cmd") not in ("drive", "ping"):
                self.logger.event("command", cmd=cmd, ok=ack.ok,
                                  reason=ack.reason)
            if reply is not None:
                try:
                    reply(ack.to_json())
                except Exception:                      # noqa: BLE001
                    pass

    def _handle(self, cmd: Dict[str, Any]) -> Ack:
        name = str(cmd.get("cmd", ""))

        if name == "ping":
            return Ack(True, name, data={"t": time.time()})

        if name == "estop":
            on = bool(cmd.get("on", True))
            if not on:
                self.safety.clear_estop()
                self.safety.clear_diverged()
                # A run the watch has already spoken about would otherwise
                # stay silent for its whole length, so a slip still going
                # when the operator clears it could be driven on. Starting
                # over means it has to build up ACC_M again, from scratch.
                self.slip.reset()
            else:
                self.safety.estop()
            self._note = "ESTOP" if on else "estop cleared"
            return self.arbiter.estop(on)

        if name == "set_mode":
            mode = str(cmd.get("mode", ""))
            if mode in (MODE_AUTO, MODE_EXPLORE) and self.policy is None:
                return Ack(False, name, reason=self._why_manual_only())
            if mode == MODE_AUTO and self.goal is None:
                return Ack(False, name, reason="set a goal first")
            if mode == MODE_EXPLORE:
                self.explore_status = {"active": True, "frontiers_left": 0,
                                       "pct_complete": 0.0}
                self.goal = None
            if mode == MODE_IDLE:
                self.explore_status["active"] = False
            return self.arbiter.set_mode(mode)

        if name == "drive":
            return self.arbiter.drive(float(cmd.get("v", 0.0)),
                                      float(cmd.get("w", 0.0)))

        if name == "goto":
            return self._cmd_goto(cmd)

        if name == "cancel":
            self.goal = None
            self.plan = wp.Plan(reason="cancelled")
            self.explore_status["active"] = False
            self.arbiter.set_mode(MODE_IDLE)
            self._note = "cancelled"
            return Ack(True, name, data={"mode": MODE_IDLE})

        if name == "set_config":
            keys = ("speed_scale", "max_wheel_radps", "arrival_radius",
                    "stop_distance", "plan_through_unknown")
            got = self.cfg.update(**{k: cmd[k] for k in keys if k in cmd})
            if self.logger:
                self.logger.event("config_change", **got)
            return Ack(True, name, data={"config": got})

        if name == "set_geofence":
            fence = Geofence.from_json(cmd.get("geofence", cmd))
            got = self.cfg.update(geofence=fence)
            if self.logger:
                self.logger.event("config_change", **got)
            return Ack(True, name, data={"config": got})

        if name == "explore":
            action = str(cmd.get("action", "start"))
            if action == "start":
                return self._handle({"cmd": "set_mode", "mode": MODE_EXPLORE})
            self.explore_status["active"] = False
            return self.arbiter.set_mode(MODE_IDLE)

        if name == "scan":
            # A pivot with nothing to look through would only spin the AMR.
            if self.no_lidar:
                return Ack(False, name, reason="no LiDAR running, so there is "
                                               "nothing to scan with")
            self._begin_scan()
            self._note = "rescanning"
            return Ack(True, name)

        if name == "save_map":
            return self._cmd_save_map(cmd)
        if name == "load_map":
            return self._cmd_load_map(cmd)
        if name == "list_maps":
            return Ack(True, name, data={"maps": _list_maps()})
        if name == "clear_map":
            self.world = WorldMap(res=self.world.res)
            self.goal = None
            self.plan = wp.Plan(reason="map cleared")
            self.arbiter.set_mode(MODE_IDLE)
            self._map_cached_rev = -1
            self._note = "map cleared"
            return Ack(True, name)
        if name == "clear_cloud":
            if self.cloud is None:
                return Ack(False, name, reason="the cloud layer is off")
            # Bumps the epoch, so every connected console is told to throw
            # its copy away rather than splicing the new room onto the old.
            self.cloud.clear()
            self._note = "point cloud cleared"
            return Ack(True, name)
        if name in ("cut_cloud", "undo_cut", "clear_cuts"):
            return self._cmd_cloud_cut(name, cmd)
        if name in ("cloud_state", "save_cloud", "load_cloud",
                    "unload_cloud"):
            return self._cmd_cloud_state(name, cmd)
        if name == "import_cloud":
            return self._cmd_import_cloud(cmd)

        return Ack(False, name or "?", reason=f"unknown command {name!r}")

    def _why_manual_only(self) -> str:
        if self.no_lidar:
            return ("no LiDAR running, so no map and no obstacle stop; "
                    "MANUAL only")
        return "no policy loaded; MANUAL only"

    def _cmd_goto(self, cmd: Dict[str, Any]) -> Ack:
        if self.policy is None:
            return Ack(False, "goto", reason=self._why_manual_only())
        if self.arbiter.estopped:
            return Ack(False, "goto", reason="estop latched")
        if self.src.pose is None:
            return Ack(False, "goto", reason="no localisation yet")
        gx, gy = float(cmd["x"]), float(cmd["y"])
        c = self.cfg.snapshot()
        rf = None
        if self.blocking_loop:
            plan = wp.plan_to(self.world, self.src.pose[:2], (gx, gy),
                              geofence=self.cfg.geofence,
                              through_unknown=c["plan_through_unknown"],
                              lookaheads=LOOKAHEADS_M)
        else:
            # plan_to IS build_route + route_from; split here only to keep
            # the field, so the next replan does not build it a second time.
            rf, reason = wp.build_route(
                self.world, (gx, gy), geofence=self.cfg.geofence,
                through_unknown=c["plan_through_unknown"])
            plan = (wp.Plan(reason=reason) if rf is None else
                    wp.route_from(rf, self.src.pose[:2], LOOKAHEADS_M))
        if not plan.ok:
            # This is the refusal CONTROL_API.md insists on. The UI shows the
            # reason; nothing moves.
            return Ack(False, "goto", reason=plan.reason,
                       data={"x": gx, "y": gy})
        self.goal = plan.goal_xy
        self.plan = plan
        if rf is not None:
            # SEED THE ROUTE CACHE with the field just built. Before, the
            # first replan after a goto found no field for `self.goal` and
            # built the same one again on the control thread (two ~200 ms
            # builds per goal on a 16 x 20 m map). Keyed on `self.goal`,
            # the snapped and possibly nudged goal the replan will look it
            # up by, and `nudged=False` because a rebuild for that goal is
            # never nudged - so every plan after this one is what the old
            # second build would have produced.
            self._route = dataclasses.replace(
                rf, nudged=False,
                key=wp.route_key(self.world, self.goal, self.cfg.geofence,
                                 c["plan_through_unknown"]))
            self._route_t, self._route_fail = self._clock(), None
        self.explore_status["active"] = False
        ack = self.arbiter.set_mode(MODE_AUTO)
        if not ack.ok:
            return ack
        self._note = ""
        return Ack(True, "goto", data={"x": self.goal[0], "y": self.goal[1],
                                       "nudged": plan.nudged,
                                       "geodesic_m": round(plan.geodesic_m, 2),
                                       "mode": MODE_AUTO})

    def _cmd_save_map(self, cmd: Dict[str, Any]) -> Ack:
        name = str(cmd.get("name", "room"))
        if not _SAFE_NAME.match(name):
            return Ack(False, "save_map", reason="name must be letters, digits, . _ -")
        path = os.path.join(MAP_DIR, name + ".npz")
        self.world.save(path, geofence=self.cfg.geofence.to_json(),
                        meta={"saved": time.time(), "steps": self.step,
                              "coverage": self.world.coverage()})
        self._note = f"saved map {name}"
        return Ack(True, "save_map", data={"name": name, "path": path,
                                           "maps": _list_maps()})

    def _cmd_load_map(self, cmd: Dict[str, Any]) -> Ack:
        name = str(cmd.get("name", ""))
        if not _SAFE_NAME.match(name):
            return Ack(False, "load_map", reason="name must be letters, digits, . _ -")
        path = os.path.join(MAP_DIR, name + ".npz")
        if not os.path.isfile(path):
            return Ack(False, "load_map", reason=f"no saved map {name!r}")
        if self.arbiter.mode in (MODE_AUTO, MODE_EXPLORE):
            # Swapping the map out from under a live route would leave the
            # policy chasing waypoints computed against a map that is gone.
            return Ack(False, "load_map", reason="stop driving first")
        world, fence, meta = WorldMap.load(path)
        self.world = world
        self._map_cached_rev = -1
        self.goal = None
        self.plan = wp.Plan(reason="map loaded")
        if fence and fence.get("type", "none") != "none":
            self.cfg.update(geofence=Geofence.from_json(fence))
        self._note = f"loaded map {name}"
        return Ack(True, "load_map",
                   data={"name": name, "coverage": round(world.coverage(), 3),
                         "meta": meta, "config": self.cfg.snapshot()})

    def _cmd_cloud_state(self, name: str, cmd: Dict[str, Any]) -> Ack:
        """LIVE / LOCKED, and the saved artifact.

        LOCKED freezes the cloud completely - no folding, no carving, no
        colouring - which is what a page being LOOKED AT wants and what a
        saved map is. It touches nothing the tank drives on, for the same
        reason cropping does not: this layer is display only.

        `load_cloud` is refused while driving. Not because it could steer
        anything - it cannot - but because the operator loading a room while
        the tank is moving through a different one is asking for a picture
        that disagrees with the robot, and the console draws the robot on top
        of it.
        """
        try:
            if name == "unload_cloud":
                had = self.cloud_built is not None
                self.cloud_built = None
                self._note = "built cloud unloaded"
                return Ack(True, name, data={"was_loaded": had})
            if name == "cloud_state":
                if self.cloud is None:
                    return Ack(False, name,
                               reason="the cloud layer is off (--no-cloud)")
                st = self.cloud.set_state(str(cmd.get("state", CLOUD_LIVE)))
                self._note = f"point cloud {st}"
                return Ack(True, name, data={"state": st,
                                             "cloud": self._cloud_health()})
            fname = str(cmd.get("name", "cloud"))
            if not _SAFE_NAME.match(fname):
                return Ack(False, name,
                           reason="name must be letters, digits, . _ -")
            path = os.path.join(MAP_DIR, fname + ".cloud.npz")
            if name == "save_cloud":
                if self.cloud is None:
                    return Ack(False, name,
                               reason="the cloud layer is off (--no-cloud)")
                self.cloud.save(path, meta={"step": self.step})
                self._note = f"saved cloud {fname}"
                return Ack(True, name, data={"name": fname, "path": path,
                                             "cloud": self._cloud_health()})
            if not os.path.isfile(path):
                return Ack(False, name, reason=f"no saved cloud {fname!r}")
            # INTO THE BUILT LAYER, never over the live one. The imported map
            # is a second opinion about the room and the point of having it on
            # the console is to see it BESIDE what the robot currently
            # believes; loading it over the top would destroy the comparison
            # and there would be nothing to say it had happened.
            built = CloudMap.from_file(path, source=CLOUD_BUILT)
            self.cloud_built = built
            out = {"voxels": built.count, "state": built.state,
                   "source": built.source, "layer": built.layer,
                   "built_at": built.built_at}
            self._note = (f"loaded built cloud {fname} "
                          f"({out['voxels']} voxels, LOCKED)")
            return Ack(True, name, data=dict(out, name=fname, path=path))
        except (ValueError, OSError) as exc:
            return Ack(False, name, reason=str(exc))

    def _cmd_cloud_cut(self, name: str, cmd: Dict[str, Any]) -> Ack:
        """Crop the LOOK-AT map. See cloud_map.py's note beside MAX_CUTS.

        This touches nothing the tank drives on. The cloud layer is display
        only - `world_map.WorldMap` is what the wavefront routes on and the
        geofence is what bounds where it may go - so a cut can make the
        console show less, and can never make the robot see less. Anyone
        reaching for this to keep the tank out of a doorway wants
        `set_geofence`.
        """
        if self.cloud is None:
            return Ack(False, name, reason="the cloud layer is off (--no-cloud)")
        try:
            if name == "cut_cloud":
                preview = bool(cmd.get("preview", False))
                out = self.cloud.cut(cmd.get("planes"), preview=preview)
            elif name == "undo_cut":
                out = self.cloud.undo_cut()
            else:
                out = self.cloud.clear_cuts()
        except ValueError as exc:
            return Ack(False, name, reason=str(exc))
        # A drive log has to be able to say the picture was cropped. Half the
        # faults in this project's history were found by reading a log months
        # later, and "the cloud looks wrong past the doorway" is unreadable
        # without knowing an operator cut it.
        if self.logger and not out.get("preview"):
            self.logger.event("cloud_cut", action=name,
                              removed=int(out.get("removed", 0)),
                              lifted=int(out.get("lifted", 0)),
                              cuts=len(out.get("cuts", [])),
                              box=out.get("box"))
        if not out.get("preview"):
            self._note = f"cloud {name}: {len(out.get('cuts', []))} cut(s) active"
        return Ack(True, name, data=out)

    def _cmd_import_cloud(self, cmd: Dict[str, Any]) -> Ack:
        """Fold a surveyed room in. This is the 'I already have the whole room
        as a point cloud' path: import the walls, then flood fill the interior
        from a point known to be inside it, and the map is drivable."""
        path = str(cmd.get("path", ""))
        if not path or not os.path.isfile(path):
            return Ack(False, "import_cloud", reason=f"no such file: {path!r}")
        if self.arbiter.mode in (MODE_AUTO, MODE_EXPLORE):
            return Ack(False, "import_cloud", reason="stop driving first")
        pts = read_cloud(path)
        z_min = float(cmd.get("z_min", BAND_Z_MIN))
        z_max = float(cmd.get("z_max", BAND_Z_MAX))
        n_occ = self.world.import_cloud(pts, z_min, z_max)
        if n_occ == 0:
            # Almost always the levelling: a raw FAST-LIO cloud is not floor
            # levelled, so the whole room sits outside the band. Say that
            # rather than reporting a successful import of nothing.
            zs = pts[:, 2]
            return Ack(False, "import_cloud",
                       reason=(f"no points in the {z_min}-{z_max} m band. The "
                               f"cloud spans z {zs.min():.2f} to {zs.max():.2f} m "
                               "- is it floor-levelled?"))
        seed = cmd.get("seed")
        if seed is None and self.src.pose is not None:
            seed = [self.src.pose[0], self.src.pose[1]]
        n_free = 0
        if seed is not None:
            n_free = self.world.seed_free(float(seed[0]), float(seed[1]))
        self._map_cached_rev = -1
        self._note = f"imported {os.path.basename(path)}"
        return Ack(True, "import_cloud",
                   data={"points": int(len(pts)), "occupied_cells": n_occ,
                         "free_cells": n_free,
                         "seeded": seed is not None,
                         "warning": ("" if n_free else
                                     "nothing was flood filled: no seed point "
                                     "inside the room, so everything is still "
                                     "UNKNOWN")})


def _list_maps() -> List[Dict[str, Any]]:
    out = []
    if not os.path.isdir(MAP_DIR):
        return out
    for fn in sorted(os.listdir(MAP_DIR)):
        if fn.endswith(".npz"):
            p = os.path.join(MAP_DIR, fn)
            out.append({"name": fn[:-4],
                        "bytes": os.path.getsize(p),
                        "mtime": os.path.getmtime(p)})
    return out


def _body_forward(vx: float, vy: float, yaw: float) -> float:
    return vx * math.cos(yaw) + vy * math.sin(yaw)


# THE RAY SPEC THIS NODE CASTS - one definition, read by both the extractor
# calls and the caps the viewer draws from.
#
# The node runs the v3 policy, whose contract is the SENSOR FAN: N_FAN rays
# across the front FAN_DEG, then N_REAR coarse sectors tiling the arc behind
# it. `sensor_fan` is the one definition, shared with the sim, the extractor
# and the runtime, so extraction, the observation, the safety arc and the
# viewer all follow from this one line. Never let them drift apart: a viewer
# drawing angles the node did not cast is a plausible lie, and this console
# exists to diagnose exactly the failures such a lie would hide.
RAY_SPEC = tuple(FAN.all_angles_rad())


def ray_angles() -> List[float]:
    """Robot-frame directions of the rays this node casts, radians CCW+."""
    if isinstance(RAY_SPEC, int):
        return [i * 2.0 * math.pi / RAY_SPEC for i in range(RAY_SPEC)]
    return [float(a) for a in RAY_SPEC]


def forward_arc(half_deg: float = FORWARD_ARC_HALF_DEG) -> Tuple[int, ...]:
    """Indices of the rays within +/-half_deg of dead ahead, DERIVED.

    Derived from `ray_angles()` rather than typed, so it cannot go stale the
    next time the ray layout moves - which is exactly how safety.FORWARD_ARC
    and V2_FORWARD_ARC both went stale. Returns 30 of the 63 fan entries at
    the current geometry, spanning -43.5..+43.5 deg and INCLUDING dead ahead.
    """
    idx = tuple(i for i, a in enumerate(ray_angles())
                if abs(math.degrees(math.atan2(math.sin(a), math.cos(a))))
                <= half_deg)
    if not idx:
        raise ValueError(f"no rays within +/-{half_deg} deg of dead ahead")
    return idx


def robot_caps() -> Dict[str, Any]:
    """The constants the console needs, taken from the measured spec.

    Sent to the browser in `hello`. The alternative - typing 0.3302 into a
    JavaScript file - creates a second copy of a measured value that nothing
    checks, which is precisely the class of bug CLAUDE.md section 12.2 says to
    stop creating.
    """
    from tank_api import MAX_SPEED_SCALE, MIN_SPEED_SCALE, MODES
    return {
        "v_max": S.V_MAX, "v_min": S.V_MIN, "w_max": S.W_MAX,
        "control_hz": S.CONTROL_HZ,
        "n_rays": len(ray_angles()), "ray_max_m": RAY_MAX,
        # THE RAY DIRECTIONS THE NODE ACTUALLY CASTS, in degrees, robot
        # frame, CCW+. The viewer draws these instead of assuming an even
        # full circle: with the retrained fan (a narrow front fan plus
        # rear sectors) that assumption would draw every ray pointing somewhere
        # the robot never looked, and it would look entirely normal. Same
        # rule as the rest of this dict - never type a measured table twice.
        "ray_angles_deg": [round(math.degrees(a), 4) for a in ray_angles()],
        "low_ray_max_m": S.LOW_RAY_MAX_M,
        # THE FAN'S OWN SHAPE. The viewer needs these to draw the fan as what
        # it is: `n_fan` fine rays across the front, then `n_rear` COARSE
        # sectors, each covering a whole wedge rather than a direction. Drawn
        # identically they read as one 63-ray sensor, which overstates the
        # rear resolution by a factor of five. Same rule as ray_angles_deg -
        # ship the real table, never let the frontend assume one.
        "n_fan": FAN.N_FAN, "n_rear": FAN.N_REAR,
        # The rear sectors tile whatever the fan does not cover, evenly.
        "fan_deg": FAN.FAN_DEG,
        "rear_sector_deg": round((360.0 - FAN.FAN_DEG) / FAN.N_REAR, 4),
        # Rays are cast from the SENSOR, which sits ahead of the point the
        # tank rotates about, so drawing them from the pose puts the whole fan
        # 9 cm behind where it was measured (CLAUDE.md 14.9).
        "sensor_forward_offset_m": FAN.SENSOR_FORWARD_OFFSET_M,
        # Nothing can be freshly seen inside this disc. Rays still READ
        # remembered cells there, which is what the accumulated map is for.
        "sensor_dead_zone_m": FAN.SENSOR_DEAD_ZONE_M,
        "forward_arc_idx": list(forward_arc()),
        "band_z": [BAND_Z_MIN, BAND_Z_MAX],
        "chassis": {"length_m": S.LENGTH_M, "width_m": S.WIDTH_M,
                    "height_m": S.HEIGHT_M,
                    "footprint_radius_m": S.FOOTPRINT_RADIUS_M},
        "wheel_max_radps": S.WHEEL_MAX_RADPS,
        "speed_scale": {"min": MIN_SPEED_SCALE, "max": MAX_SPEED_SCALE},
        "modes": list(MODES),
    }


# ---------------------------------------------------------------------------
# the gimbal, which POINTS THE CAMERA and steers nothing
# ---------------------------------------------------------------------------
#
# SAFETY, STATED ONCE AND STRUCTURALLY. THE GIMBAL CANNOT STEER THE TANK. It
# is a sensor pointing device: it moves where the camera looks and it has no
# path to the policy, to the planner, or to the wheels. REALSENSE_PLAN section
# 0 and CLAUDE.md 13.4 both draw that line, and here is where it is drawn in
# code. Everything below writes exactly two things:
#
#     GimbalAngleRing   read ONLY by the camera colour path, which colours
#                       voxels the LiDAR already put there and can never
#                       create, move or delete one
#     a snapshot dict   read ONLY by the drive log and the console
#
# and it reads exactly one thing back from the control thread: a bool saying
# whether the tank is wedged. `verify_fixlists` 29 already pins that
# `colour_fusion` imports nothing that steers; the same spirit binds this.
#
# -- AND IT MUST NOT RUN ON THE CONTROL THREAD ------------------------------
#
# REALSENSE_PLAN section 0: "None of this runs on the 50 Hz control thread."
# This project has measured that fault twice and both times it was the worst
# driving defect in its history. CLAUDE.md 21.4: the planner at a median
# 99.7 ms per call blocked AUTO for 67% of every autonomous second, 476
# replans, and took the loop from 50 Hz to 6.8 Hz with the motor board latched
# on its last command and no deadman to lift it. 22.12 moved it off and 23.1
# measured the recovery: replan 115.6 ms -> 1.3 ms, loop 30.1 Hz -> 51.2 Hz,
# board latched 75.7% -> 12.2% of driving time.
#
# A SERIAL WRITE PLUS A READ-BACK IS EXACTLY THAT SHAPE.
# `gimbal_driver.WRITE_TIMEOUT_S` alone is 0.2 s, ten control periods, and
# `set_target(confirm=True)` polls for whole seconds by design. So the gimbal
# gets its own daemon thread, the same shape `CameraColourWorker` already
# uses, and the control thread's entire involvement is:
#
#     GimbalWorker.set_stalled(bool)   one attribute store
#     GimbalWorker.snapshot()          one attribute read, of a finished dict
#
# Neither takes a lock the gimbal thread can be holding, and neither touches
# the port. `tests/test_gimbal_node.py` group 1 measures the loop period with
# a port that blocks forever and asserts it is unchanged.

# The floor on the gimbal tick: one control period, which is the finest
# cadence anything on this robot acts at. Same number and same reason as
# `gimbal_driver.POLL_S`.
GIMBAL_TICK_MIN_S = 0.02

# Commands per feedback period. TWO, so every commanded step is REPORTED at
# least once before the next one goes out. Commanding faster than the board
# reports buys nothing anybody can observe, and commanding at exactly the
# report rate aliases. The period itself is the DRIVER's
# `feedback_period_s`, which is 1 / `feedback_hz` from tank_gimbal_calib.json
# once REALSENSE_PLAN 2.2 phase A has measured it and
# `gimbal_driver.DEFAULT_FEEDBACK_PERIOD_S` (a deliberately pessimistic
# placeholder) until then - so this tracks the measurement instead of being a
# second guess beside it. At the placeholder 0.1 s the tick is 20 Hz, which
# at about 50 bytes a command is 8.6% of a 115200 baud link.
GIMBAL_TICKS_PER_FEEDBACK = 2.0

# How far apart two MEASURED angles may sit and still be interpolated between.
# TWO feedback periods, derived from the same number as the tick above.
# Between two samples one period apart the servo is holding a constant
# commanded rate, so a straight line between them is right to the servo's own
# tracking error. A gap wider than two periods means at least one report was
# missed, and the span may then contain a direction reversal that the
# interpolation cannot see and would smear a whole waypoint across. A frame
# that lands in such a gap is DROPPED, because a colour is permanent.
GIMBAL_ANGLE_GAP_PERIODS = 2.0

# Samples of measured angle kept for the camera thread to match against. At
# the placeholder 10 Hz feedback that is 25.6 s of history against a camera
# that fuses at 5 Hz, so the margin is enormous; it is sized like
# `camera_client.PoseBuffer` (256) rather than trimmed, because the cost is
# 6 kB and the failure mode of being too small is a dropped frame nobody can
# explain.
GIMBAL_RING = 256

# Added to the park move's own confirm deadline to size the shutdown join.
# `SerialGimbal.close()` calls `stop()`, whose deadline defaults to 1.5 s,
# plus STOP_WRITES x STOP_GAP_S = 0.1 s of repeated stop lines. 2.0 s covers
# both with room. The thread is a DAEMON, so a wedged port cannot hold the
# process open past this join whatever happens.
GIMBAL_CLOSE_MARGIN_S = 2.0

# Used only when a driver cannot say how long its own park would take.
GIMBAL_CLOSE_FALLBACK_S = 6.0

# How long to wait for the FIRST measured angle before seeding the sweep from
# the parked pose instead. DERIVED from the driver's own staleness window,
# which is `FEEDBACK_STALE_PERIODS` (3) feedback periods: a board that has not
# reported inside its own staleness window is not about to.
GIMBAL_SEED_PERIODS = 3.0

# After an unexpected exception in a tick, wait this long before the next one.
# The same 0.2 s `CameraColourWorker._run` uses, and for the same reason: a
# thread that dies leaves a camera pointing wherever it stopped with nothing
# anywhere saying why, and a thread that spins on a raising port floods the
# log instead.
GIMBAL_ERROR_BACKOFF_S = 0.2


class GimbalAngleRing:
    """A short history of MEASURED (t, pan, tilt), one writer, one reader.

    Written by the gimbal thread, read by the camera thread, WITH NO LOCK.
    Copied from `camera_client.PoseBuffer` deliberately and down to the
    details, because it is the same problem: publish the write counter LAST so
    a reader sees a stale count rather than a half-written sample, and return
    None rather than a nearest neighbour when a query cannot be bracketed.

    THE FAILURE THAT MATTERS IS NOT A DROPPED FRAME. A colour enters a RUNNING
    MEAN in `CloudMap.colour` and cannot be taken out again, so a frame
    coloured with an angle from the wrong moment is a permanent wrong colour,
    while a dropped frame costs one fuse period of one wall. Every choice here
    is made in that direction.

    ANGLES INTERPOLATE LINEARLY, AND THAT IS THE ONE PLACE THIS DIFFERS FROM
    PoseBuffer, WHICH STORES sin/cos. Pan CLAMPS rather than wrapping - see
    `gimbal.clamp` and `GimbalLimits.pan_min_deg`, which reads the product's
    own "360 degree" claim conservatively as a HARD STOP - so +179 and -179
    are 358 degrees apart and there is no boundary to smear across. IF THE
    BENCH EVER SHOWS CONTINUOUS ROTATION, `gimbal.clamp` becomes a wrap and
    this must become sin/cos on the same day.

    THE CLOCK IS CLOCK_REALTIME, IN SECONDS, and both ends of the match are on
    it: `gimbal_driver` stamps `t_gimbal_ns` with `time.time_ns()` when the
    line was parsed, and `camera_link`'s `t_capture_ns` is realtime too.
    CLAUDE.md 15.4 and 20.23 are the same two-clocks bug twice, and neither is
    reachable here because there is only one clock in the subtraction. Note
    what the stamp is NOT: the board sends no time of its own, so the true
    measurement is older than this by the serial transit plus the board's own
    sampling delay, which nobody has measured (`measure_gimbal.py` phase A
    bounds it). That is a bias on every sample equally, not a scatter.

    THE ONE RACE THAT REMAINS FAILS SAFE, exactly as PoseBuffer's does. A
    reader can be part way through building `ts` when the writer overwrites
    the oldest slot; `ts` is then no longer sorted, every query falls outside
    it, and `at()` returns None. A torn read costs one frame and can never
    return an angle from the wrong moment.
    """

    def __init__(self, size: int = GIMBAL_RING):
        self._n = int(size)
        self._t = np.zeros(self._n, dtype=np.float64)
        self._p = np.zeros(self._n, dtype=np.float64)
        self._q = np.zeros(self._n, dtype=np.float64)
        self._w = 0                     # total writes, monotone

    def push(self, t_s: float, pan_deg: float, tilt_deg: float) -> None:
        i = self._w % self._n
        self._t[i] = float(t_s)
        self._p[i] = float(pan_deg)
        self._q[i] = float(tilt_deg)
        self._w += 1                    # published last, on purpose

    def __len__(self) -> int:
        return min(self._w, self._n)

    def last(self) -> Optional[Tuple[float, float, float]]:
        """The newest (t_s, pan, tilt), or None. For a banner or a test.

        Not on the colouring path: a frame is matched by `at()`, which
        brackets. This is the "where is it right now" question, which is a
        different one and must not be allowed to answer the first.
        """
        if self._w == 0:
            return None
        i = (self._w - 1) % self._n
        return float(self._t[i]), float(self._p[i]), float(self._q[i])

    def at(self, t_s: float, max_gap_s: float) -> Optional[Tuple[float, float]]:
        """(pan_left_deg, tilt_down_deg) at `t_s`, or None.

        None when `t_s` is outside the reported window, and None when the two
        samples bracketing it are further apart than `max_gap_s`. Never an
        extrapolation and never a nearest neighbour: CLAUDE.md 20.4's rule
        that a fit past the end of its own evidence is the window rather than
        a measurement, applied to an angle instead of to a lag.
        """
        n = len(self)
        if n < 2:
            return None
        w = self._w
        if w <= self._n:
            ts = self._t[:w]
            off = 0
        else:
            k = w % self._n
            ts = np.concatenate((self._t[k:], self._t[:k]))
            off = k
        if t_s < ts[0] or t_s > ts[-1]:
            return None
        j = int(np.searchsorted(ts, t_s))
        if j == 0:
            j = 1
        i0, i1 = j - 1, j
        t0, t1 = float(ts[i0]), float(ts[i1])
        if (t1 - t0) > max_gap_s:
            return None
        a = 0.0 if t1 <= t0 else (t_s - t0) / (t1 - t0)
        r0 = (i0 + off) % self._n
        r1 = (i1 + off) % self._n
        return (float(self._p[r0] + (self._p[r1] - self._p[r0]) * a),
                float(self._q[r0] + (self._q[r1] - self._q[r0]) * a))


class GimbalWorker:
    """Runs `gimbal.sweep_angles` against a real pan-tilt, on its OWN thread.

    See the section header above for why the thread is not optional and for
    the safety boundary. This class is the whole of the node's gimbal: it
    commands, it reads back, it publishes the measured angles for the camera
    path to match against, and it parks on the way out.

    -- THE TRAJECTORY -----------------------------------------------------

    `gimbal.sweep_angles(t_s, regime)` is the ONE definition of where the
    camera points and both the simulator and this import it, which is the
    whole of REALSENSE_PLAN 18.4: "a policy trained against one gimbal
    behaviour and deployed against another is section 22 with a new sensor
    attached". Nothing here invents a trajectory; it samples that one.

    `gimbal.step_towards` sits between the sweep and the servo, and it earns
    its place at exactly two moments. The first tick starts wherever the
    gimbal was left, which may be a long way from the sweep's phase, and a
    REGIME SWITCH steps the target because CRUISE and SCAN are different
    trajectories (`gimbal.sweep_angles`, "SWITCHING REGIME"). Both would be a
    teleport without the rate limit, and a teleport is a command the servo
    cannot execute - which is a sim/robot divergence with extra steps.

    -- THE REGIME IS THE STALL SIGNAL THAT ALREADY EXISTS -----------------

    `gimbal.regime_for(stalled)` is the one mapping and `stall_watch.py` owns
    the detection (CLAUDE.md 20.22, and 23.3 where it fired on hardware and
    the escape worked). This class holds a bool and nothing else; it does not
    contain a second detector, because two things deciding the same question
    is two things to keep in agreement.

    -- WHY set_target(confirm=False) IS RIGHT HERE ------------------------

    `set_target(confirm=True)` polls the read-back until the servo ARRIVES,
    which is correct for a discrete move and wrong for a trajectory: the
    target has moved again before the last one is reached, so every command
    would be judged a failure and the sweep would advance at the confirm
    deadline instead of at the tick.

    THE "DID IT LAND" CHECK IS NOT ABANDONED, IT IS MOVED, and the argument
    is the motor board's own. CLAUDE.md 16.4: "the control node rewrites its
    command every 20 ms, so a lost write self-heals before anyone notices.
    Single-shot bench scripts are fully exposed." This IS the rewriting
    caller - a dropped line costs one tick of lag and the next tick corrects
    it. What replaces the confirm is the same discriminator run continuously:
    the read-back is differenced against the commanded angle every tick and
    published as `track`, so a board that has stopped obeying shows up as a
    tracking error that does not close, and `park()` on the way out is a
    discrete move and DOES confirm.

    -- WHAT IS PUBLISHED --------------------------------------------------

    `angles` is the measured ring the camera thread matches frames against.
    `snapshot()` is a finished dict the worker REPLACES wholesale each tick;
    the control thread only ever reads the reference, so there is nothing to
    lock and nothing to tear.
    """

    def __init__(self, driver, *, angles: Optional[GimbalAngleRing] = None,
                 clock: Callable[[], float] = time.monotonic,
                 tick_s: Optional[float] = None,
                 sweep_when_idle: bool = True,
                 log: Optional[Callable[[str], None]] = None):
        self.driver = driver
        self.angles = angles if angles is not None else GimbalAngleRing()
        self._clock = clock
        self.log = log or (lambda s: None)

        # DERIVED FROM THE BOARD'S OWN REPORT RATE, never typed. See
        # GIMBAL_TICKS_PER_FEEDBACK and GIMBAL_ANGLE_GAP_PERIODS.
        period = float(getattr(driver, "feedback_period_s", 0.0) or 0.1)
        self.feedback_period_s = period
        self.tick_s = (float(tick_s) if tick_s
                       else max(GIMBAL_TICK_MIN_S,
                                period / GIMBAL_TICKS_PER_FEEDBACK))
        self.max_gap_s = GIMBAL_ANGLE_GAP_PERIODS * period
        self._seed_s = GIMBAL_SEED_PERIODS * period

        # DOES THE CAMERA MOVE WHEN THE POLICY IS NOT AIMING IT? True is the
        # old behaviour and stays the default: a sweep is the right idle
        # trajectory for a robot that has to build a map. False HOLDS the
        # last commanded angle instead, which is what you want when the
        # question is "is the policy aiming, and where" - a metronome and a
        # policy aiming badly look identical, and one of them is running
        # even when the policy is not being consulted at all.
        self.sweep_when_idle = bool(sweep_when_idle)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Written by the CONTROL thread, read by the gimbal thread. One bool,
        # one store, nothing to lock: the worst case is the regime changing
        # one tick late, which is 50 ms at the placeholder feedback rate.
        self._stalled = False
        self._tight = False
        self._aim = None
        self._aim_t = 0.0
        # The commanded pose, as a gimbal.GimbalState. None until the first
        # measurement seeds it - see `_tick`.
        self._state = None
        self._t0 = 0.0
        self._last_t_ns: Optional[int] = None
        self._pan: Optional[float] = None
        self._tilt: Optional[float] = None
        # ACHIEVED rates, differenced between consecutive board reports.
        # Zero until two measurements exist, which reads as "parked or
        # jammed" - the conservative direction `push_gimbal` asks for.
        self._rate_p = 0.0
        self._rate_t = 0.0

        self.ticks = 0            # sweep steps commanded
        self.reads = 0            # fresh measurements pushed into the ring
        self.no_read = 0          # ticks with nothing fresh to push
        self.errors = 0           # exceptions caught in a tick
        self.regime = int(GB.SweepRegime.CRUISE)
        self.aimed_ticks = 0
        self.held_ticks = 0       # ticks holding because the sweep is off
        self.seeded_from = ""     # "read" or "park", for the log
        self.parked: Optional[bool] = None
        self._snap: Dict[str, Any] = self._build_snapshot()

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._t0 = self._clock()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="gimbal-sweep")
        self._thread.start()

    def close(self, timeout: Optional[float] = None) -> None:
        """Stop the sweep, PARK, and close the port. Never raises.

        The park and the port close happen on the WORKER thread, in its own
        `finally`, so nothing here touches a port another thread may be inside
        (`gimbal_driver` is explicit that it runs no reader thread of its own
        and is therefore not internally synchronised).

        The join is bounded by the park's own confirm deadline plus
        GIMBAL_CLOSE_MARGIN_S, and the thread is a daemon, so a wedged USB
        device delays a shutdown and cannot prevent one.
        """
        self._stop.set()
        th = self._thread
        if th is None:
            return
        th.join(self._close_timeout() if timeout is None else float(timeout))
        self._thread = None

    def _close_timeout(self) -> float:
        try:
            park = float(self.driver.confirm_deadline_s(
                float(getattr(self.driver, "park_pan_deg", 0.0)),
                float(getattr(self.driver, "park_tilt_down_deg", 0.0))))
        except Exception:                            # noqa: BLE001
            park = GIMBAL_CLOSE_FALLBACK_S
        return park + GIMBAL_CLOSE_MARGIN_S

    # -- what the control thread touches, and it is only these two ----------

    def set_stalled(self, stalled: bool) -> None:
        """The regime input. ONE ATTRIBUTE STORE, called from the 50 Hz loop.

        `gimbal.regime_for` turns it into CRUISE or SCAN on the gimbal thread.
        Nothing is computed here and no lock is taken, because this runs on
        the thread that must never wait for a serial port.
        """
        self._stalled = bool(stalled)

    def set_tight(self, tight: bool) -> None:
        """The regime's SECOND input, same shape and same reason.

        Comes from the policy's own latched flag, computed off the very
        observation it read, so this worker never counts rays itself and
        never has to know what the fan looks like.
        """
        self._tight = bool(tight)

    def set_aim(self, pan_deg: float, tilt_deg: float,
                t_s: Optional[float] = None) -> None:
        """WHERE THE POLICY WANTS TO LOOK. The learned-aiming path.

        Same shape as the two above - a plain store from the 50 Hz thread,
        no lock, nowhere near the port.

        THIS METHOD DID NOT EXIST UNTIL 2026-09-08 AND ITS ABSENCE WAS A
        SILENT HOLE. The runtime has computed and exposed an aim since the
        gimbal landed, and NOTHING IN THE REPO READ IT - `_tick` computed
        `sweep_angles` unconditionally. So a model trained to aim would have
        aimed in simulation and been ignored by the robot, with every suite
        green: the sim would train an eye and the tank would run a
        metronome. That is CLAUDE.md section 22's shape once more, and it
        would have cost a full training run to discover.

        THE TIMESTAMP IS NOT DECORATION. An aim goes stale the moment the
        policy stops deciding - no route, IDLE, MANUAL, a watchdog - and a
        stale aim would FREEZE the camera pointing wherever it last looked,
        which is worse than sweeping. `_tick` falls back to the scripted
        sweep when the aim ages past `AIM_STALE_S`, so the failure mode is
        "the camera keeps looking around" rather than "the camera stares".
        """
        self._aim = (float(pan_deg), float(tilt_deg))
        self._aim_t = float(t_s if t_s is not None else self._clock())

    def snapshot(self) -> Dict[str, Any]:
        """The last published block. ONE ATTRIBUTE READ, no lock, no port.

        The worker replaces `self._snap` with a NEW dict each tick and never
        mutates one in place, so a reader either sees the previous complete
        block or the next complete block and never a half-built one.
        """
        return self._snap

    # -- the thread ---------------------------------------------------------

    def _run(self) -> None:
        t_prev = self._clock()
        next_t = t_prev
        try:
            while not self._stop.is_set():
                now = self._clock()
                dt = max(now - t_prev, 0.0)
                t_prev = now
                try:
                    self._tick(now, dt)
                except Exception as e:               # noqa: BLE001
                    # A gimbal thread that dies leaves the camera pointing
                    # wherever it stopped with nothing saying why, which is
                    # CLAUDE.md 26's failure exactly. Count it, say it once
                    # per occurrence, back off, carry on.
                    self.errors += 1
                    self.log(f"gimbal: {type(e).__name__}: {e}")
                    self._stop.wait(GIMBAL_ERROR_BACKOFF_S)
                next_t += self.tick_s
                sleep = next_t - self._clock()
                if sleep < -1.0:
                    next_t = self._clock()      # fell far behind; re-base
                self._stop.wait(max(0.0, sleep))
        finally:
            self._shutdown()

    def _tick(self, now: float, dt: float) -> None:
        d = self.driver

        # 1. READ FIRST. The measurement is what the camera matches a frame
        #    against, and it must be taken whether or not the command below
        #    lands. `read()` returns Nones for "no fresh measurement", which
        #    is a different claim from an angle of zero (camera_link.py:221)
        #    and is kept as one all the way to the recorded session.
        pan, tilt, t_ns = d.read()
        if pan is None:
            self.no_read += 1
        else:
            prev_p, prev_t, prev_ns = self._pan, self._tilt, self._last_t_ns
            self._pan, self._tilt = float(pan), float(tilt)
            if t_ns is not None and t_ns != self._last_t_ns:
                # Only a NEW stamp is a new measurement. Between board
                # reports `read()` returns the same numbers, and pushing
                # those would fill the ring with duplicates that look like
                # a stationary gimbal.
                self._last_t_ns = int(t_ns)
                self.reads += 1
                self.angles.push(int(t_ns) * 1e-9, self._pan, self._tilt)
                self._update_rates(prev_p, prev_t, prev_ns, int(t_ns))

        # 2. SEED FROM THE MEASUREMENT, not from zero. The servo is where it
        #    is, and commanding a sweep from an assumed pose slews it across
        #    the room on the first tick. When the board never reports - a
        #    module type that will not stick, or no servos on ids 1 and 2 -
        #    fall back to the PARKED pose after the driver's own staleness
        #    window, because park is the pose the last run left it at and is
        #    therefore the best available guess rather than an invention.
        if self._state is None:
            if pan is not None:
                self._state = GB.GimbalState(self._pan, self._tilt, 0.0, 0.0)
                self.seeded_from = "read"
            elif (now - self._t0) >= self._seed_s:
                self._state = GB.GimbalState(
                    float(getattr(d, "park_pan_deg", 0.0)),
                    float(getattr(d, "park_tilt_down_deg", 0.0)), 0.0, 0.0)
                self.seeded_from = "park"
                self.log("GIMBAL    : the board is not reporting a position, "
                         "so the sweep is running open loop from the parked "
                         "pose. Frames will not be coloured.")
            else:
                self._publish(int(GB.regime_for(bool(self._stalled),
                                                bool(self._tight))))
                return

        # 3. THE SWEEP. One monotone phase clock across a regime change, so
        #    switching moves the TARGET and `step_towards` rate limits the
        #    approach rather than the phase jumping as well.
        reg = GB.regime_for(bool(self._stalled), bool(self._tight))
        self.regime = int(reg)
        # THE POLICY'S AIM WINS WHEN IT IS FRESH. With scripted aiming, or a
        # policy that has stopped deciding, `_aim` is None or stale and this
        # is byte-identical to what it always did. The phase clock keeps
        # running either way, so falling back mid-drive resumes the sweep at
        # the phase it would have been at rather than restarting it.
        aim = self._aim
        aimed = (aim is not None
                 and (now - self._aim_t) <= AIM_STALE_S)
        if aimed:
            tgt_pan, tgt_tilt = aim
        elif self.sweep_when_idle:
            tgt_pan, tgt_tilt = GB.sweep_angles(now - self._t0, reg)
        else:
            # HOLD, and keep COMMANDING the hold. Not the same as sending
            # nothing: the server's deadman parks the servo after 2.0 s of
            # silence, so "stop moving" has to be an actively repeated
            # target or the camera snaps to park and that reads as a fault.
            # `self._state` is seeded from the MEASURED position on the
            # first tick, so this holds where the camera physically is
            # rather than anywhere it was assumed to be.
            tgt_pan = self._state.pan_deg
            tgt_tilt = self._state.tilt_deg
            self.held_ticks += 1
        self.aimed_ticks += int(aimed)
        self._state = GB.step_towards(self._state, tgt_pan, tgt_tilt, dt)
        d.set_target(self._state.pan_deg, self._state.tilt_deg, confirm=False)
        self.ticks += 1
        self._publish(int(reg))

    def _update_rates(self, prev_pan: Optional[float],
                      prev_tilt: Optional[float],
                      prev_ns: Optional[int], t_ns: int) -> None:
        """ACHIEVED rates, differenced between two consecutive MEASUREMENTS.

        Never the commanded rate. CLAUDE.md 17.3 is four months lost to
        obs 13/14 being "a 0.986x echo of its own command, by construction",
        and a gimbal reporting its commanded rate while jammed against a stop
        is the identical lie - the policy reads dims 3 and 4 precisely so it
        can notice that it is stuck, and a modelled rate can never say so.

        THE NOISE IS SMALL ENOUGH TO DIFFERENCE, and that is measured rather
        than assumed. `tank_gimbal_calib.json` records read_noise_deg 0.0879
        at feedback_hz 17.97, so differencing two independent samples over
        one 55.7 ms period carries sqrt(2) x 0.0879 / 0.0557 = 2.2 deg/s of
        noise against a 279.55 deg/s ceiling - 0.8% of full scale, on a
        channel `obs_block` clips to [-1, 1] anyway.

        A GAP LONGER THAN THE RING'S OWN TOLERANCE YIELDS ZERO. Over a long
        silence the difference is an average across the gap, not the rate
        now, and inventing a rate for a board that stopped reporting is the
        confident wrong answer `push_gimbal` explicitly warns against. Zero
        reads as parked or jammed, which is the honest and conservative
        claim.
        """
        if prev_pan is None or prev_tilt is None or prev_ns is None:
            self._rate_p = 0.0
            self._rate_t = 0.0
            return
        dt = (int(t_ns) - int(prev_ns)) * 1e-9
        if dt <= 0.0 or dt > self.max_gap_s:
            self._rate_p = 0.0
            self._rate_t = 0.0
            return
        self._rate_p = (float(self._pan) - float(prev_pan)) / dt
        self._rate_t = (float(self._tilt) - float(prev_tilt)) / dt

    def measured_state(self) -> Optional[GB.GimbalState]:
        """WHERE THE CAMERA ACTUALLY IS, for the policy observation. Or None.

        None means the board has never reported a position, and it is a
        DIFFERENT CLAIM from an angle of zero - the same distinction
        `_build_snapshot` keeps between `pan: None` and `pan: 0.0`. The
        caller must not substitute a zero, because zero pan and zero tilt is
        a perfectly reachable pose and the policy cannot tell an invented one
        from a real one.

        WHY THIS EXISTS AT ALL. `tank_runtime_v3.push_gimbal` feeds the five
        tail dims of the 263-dim observation, and until this method landed
        NOTHING IN THE NODE CALLED IT: the runtime's gimbal state stayed at
        the boot `GimbalState(0, 0, 0, 0)` for the whole drive while the
        simulator fed the policy a live one. That is the mirror image of
        CLAUDE.md section 22, where the low channel was a constant in
        training and live on the robot, and it is the same hole
        `GimbalWorker.set_aim` was written to close on the OUTPUT side - the
        aim reached the gimbal and the gimbal's position never came back.

        AND UNDER LEARNED AIMING IT IS NOT COSMETIC, because
        `gimbal.action_to_target` INTEGRATES: `target = angle_now + a * rate
        * POLICY_DT_S`. With `angle_now` frozen at zero the integration
        cannot accumulate, so every decision commands at most one policy
        period of travel from CENTRE and the camera is confined to that
        cone. Measured against the bench limits in tank_gimbal_calib.json:

            state tracked, 60 decisions at a = +1   pan +180.0 deg
            state frozen,  60 decisions at a = +1   pan  +22.4 deg

        22.4 of 360 degrees, 12.4% of the range, with every suite green and
        the camera moving plausibly the whole time.
        """
        if self._pan is None or self._tilt is None:
            return None
        return GB.GimbalState(float(self._pan), float(self._tilt),
                              float(self._rate_p), float(self._rate_t))

    def _shutdown(self) -> None:
        """PARK, then close the port. Runs in the thread's `finally`."""
        try:
            self.parked = bool(self.driver.park())
        except Exception:                            # noqa: BLE001
            # `SerialGimbal.park` already swallows everything, so this only
            # catches a different driver. A shutdown path that raises is
            # worse than one that fails (CLAUDE.md 16.12).
            self.parked = False
        try:
            self.driver.close()
        except Exception:                            # noqa: BLE001
            pass
        self._publish(self.regime)

    # -- reporting ----------------------------------------------------------

    def _publish(self, regime: int) -> None:
        self._snap = self._build_snapshot(regime)

    def _build_snapshot(self, regime: Optional[int] = None) -> Dict[str, Any]:
        """The per-step block, shaped like `TankController._i2c_health`.

        MEASURED AND COMMANDED ARE BOTH HERE AND THEY ARE NAMED APART. That
        is the whole of CLAUDE.md 17.3: `obs[13]` and `obs[14]` on the robot
        were a first-order lag applied to the last COMMANDED wheel speeds, so
        the policy's sense of its own rotation was a 0.986x echo of its own
        command and could not disagree with it about a slipping track, a
        stalled one or a dropped write. A log that carries only one of these
        two numbers cannot tell a gimbal that is obeying from one that is
        jammed, and `track` is the difference that says which.

        `pan`/`tilt` are None when there is no measurement, never 0.0.

        THE COST, because a per-step field at 50 Hz is not free and these logs
        already reach 778 MB for one session (CLAUDE.md 26.4): eleven rounded
        numbers is about 130 bytes a step, 23 MB an hour. It rides per step
        rather than as a 1 Hz event because an ANGLE IS A SIGNAL - at the
        CRUISE transit rate of SWEEP_FAST_FRAC x MAX_PAN_RATE_DPS = 126 deg/s
        the camera crosses 2.5 degrees between control steps - and a
        recording that cannot say where the camera was pointing cannot be
        read afterwards. The counters ride along because they are the same
        four `i2c` carries and they cost four more integers.
        """
        c = {}
        try:
            c = dict(self.driver.counters())
        except Exception:                            # noqa: BLE001
            c = {}
        cmd = self._state
        track = None
        if cmd is not None and self._pan is not None:
            track = round(max(abs(self._pan - cmd.pan_deg),
                              abs(self._tilt - cmd.tilt_deg)), 2)
        out = {
            # MEASURED, or None. Never zero for "no measurement".
            "pan": None if self._pan is None else round(self._pan, 2),
            "tilt": None if self._tilt is None else round(self._tilt, 2),
            # COMMANDED, so the two can be compared in the log.
            "cpan": None if cmd is None else round(cmd.pan_deg, 2),
            "ctilt": None if cmd is None else round(cmd.tilt_deg, 2),
            "track": track,
            "reg": self.regime if regime is None else int(regime),
            # IS THE POLICY AIMING, OR IS THIS THE METRONOME? Counted since
            # `set_aim` landed and exposed nowhere until 2026-09-09, which
            # made the one question a learned-aiming drive exists to answer
            # unanswerable from its own log: a policy aiming badly, a policy
            # not being consulted at all, and a scripted sweep all move the
            # camera plausibly and look identical on every field above.
            #
            # `_tick` falls back to the sweep whenever the aim is missing or
            # older than AIM_STALE_S, so this rising is the ONLY evidence the
            # aim is both arriving and fresh. One integer at 50 Hz, the same
            # cost as the four counters beside it.
            "aimed": int(self.aimed_ticks),
            # The driver's own write-verification counters, the same shape and
            # the same names `i2c` uses where they mean the same thing.
            "retry": c.get("retries", 0), "fail": c.get("failures", 0),
            "err": c.get("errors", 0), "rerr": c.get("read_failures", 0),
            "stale": c.get("stale", 0),
            "ok": bool(c.get("pos_ok", False)),
        }
        # WHEN THE GIMBAL IS ON ANOTHER MACHINE, THE WIRE IS PART OF THE
        # MEASUREMENT AND THE LOG HAS TO SAY SO. `gimbal_link.NetworkGimbal`
        # puts a small `link` block in its counters carrying the round trip
        # and the angle's age; `SerialGimbal` has no such key, so the serial
        # path's log is byte-identical to what it was. It is five short
        # fields because this rides per step at 50 Hz and these logs already
        # reach 778 MB for one session (CLAUDE.md 26.4) - the cumulative
        # counters live in the banner and the server's own periodic line,
        # where they cost nothing per step.
        link = c.get("link")
        if link:
            out["link"] = link
        return out

    def banner(self) -> List[str]:
        """Startup lines. Says what has NOT been measured, loudly.

        `gimbal.LIMITS_MEASURED` is the flag, and it is read from the FILE
        rather than set true by the act of loading one: a hand-written file of
        guesses is still guesses. CLAUDE.md 27.3 records `--clock-offset-ms`
        defaulting to zero for exactly this reason - a value that was checked
        and a value that was assumed read identically otherwise.
        """
        out = [
            f"GIMBAL    : sweeping {self.driver.port_name} at "
            f"{1.0 / self.tick_s:.0f} Hz, cruise "
            f"{GB.sweep_period_s(GB.SweepRegime.CRUISE):.1f} s per cycle "
            f"({GB.coverage_time_s(GB.SweepRegime.CRUISE):.1f} s to cover "
            f"every bearing)",
            f"            SCAN on a stall: "
            f"{GB.sweep_period_s(GB.SweepRegime.SCAN):.1f} s per cycle, "
            f"{GB.coverage_time_s(GB.SweepRegime.SCAN):.1f} s to cover. "
            f"It POINTS THE CAMERA and steers nothing.",
        ]
        if not self.sweep_when_idle:
            out = [
                "GIMBAL    : --no-sweep. The camera HOLDS its angle whenever "
                "the policy is not aiming it, so nothing moves it but the "
                "policy.",
                "            This is the mode to watch a learned aim in: a "
                "scripted sweep and a policy aiming badly look identical, "
                "and the sweep runs even when",
                "            the policy is never consulted. Watch `aimed` in "
                "the drive log - if it is not rising, the camera is holding "
                "and the policy is not aiming.",
            ]
        if not GB.LIMITS_MEASURED:
            out.append(
                "            LIMITS AND RATES ARE PLACEHOLDERS, not "
                "measurements - no gimbal has been on a bench. The sweep is "
                "the right shape and the")
            out.append(
                "            wrong speed until REALSENSE_PLAN 2.2 step 1 has "
                f"been walked. Source: {GB.limits_source()}")
        try:
            out.extend(f"          {line.strip()}"
                       for line in self.driver.banner())
        except Exception:                            # noqa: BLE001
            pass
        return out


def build_gimbal_worker(a, log):
    """The gimbal worker, or None with a reason printed. Never raises.

    Same contract as `build_camera_worker`, and for the same reason
    (REALSENSE_PLAN section 0): a tank that refuses to drive because a servo
    board did not enumerate has the dependency exactly backwards. Every
    failure returns None after saying so LOUDLY - an operator who typed
    --gimbal asked for one, so a port that is not there is something they must
    see. That is `pi_camera_node._open_gimbal`'s rule and CLAUDE.md 26's
    lesson that silence must not look like working.
    """
    if not a.gimbal:
        return None
    # THE CONTRACT'S LIMITS FIRST, THEN THE DRIVER, AND THE ORDER IS LOAD
    # BEARING. `gimbal_driver` binds its own PAN_MIN_DEG, MAX_PAN_RATE_DPS and
    # the rest FROM gimbal.py AT IMPORT (`_contract_value`), so a calibration
    # loaded afterwards moves the SWEEP and leaves the DRIVER's copies on the
    # placeholders - two sets of limits in one process, which is the drift
    # this project keeps paying for. Loading first and importing second means
    # there is only ever one set. This is why the import is here and not at
    # the top of the file, and nothing else in this node's import graph
    # reaches gimbal_driver first.
    GB.load_calibration()
    try:
        import gimbal_driver as GD                            # noqa: PLC0415
    except Exception as e:                                    # noqa: BLE001
        log(f"GIMBAL    : gimbal_driver will not import ({e}). Gimbal OFF.")
        return None
    # IMPORTED HERE FOR THE SAME ORDERING REASON, not merely alongside.
    # `gimbal_link` imports `gimbal_driver`, so an import at the top of this
    # file would reach it BEFORE `GB.load_calibration()` above and leave the
    # driver's copies of the limits on the placeholders while the sweep used
    # the measured ones. Neither module opens a port at import - pyzmq and
    # pyserial are both lazy - so this costs nothing on a machine with
    # neither.
    try:
        import gimbal_link as GL                              # noqa: PLC0415
    except Exception as e:                                    # noqa: BLE001
        log(f"GIMBAL    : gimbal_link will not import ({e}). Gimbal OFF.")
        return None
    # A NETWORK ENDPOINT OR A LOCAL PORT, AND NOTHING BELOW THIS BRANCH KNOWS
    # WHICH. The board is wired to the Pi's GPIO UART and this machine has no
    # serial link to it, so `--gimbal tcp://pi5-ts:5557` reaches it through
    # `gimbal_server.py` instead. `NetworkGimbal` wears `SerialGimbal`'s
    # surface exactly - `tests/test_gimbal_link.py` group 7 introspects both
    # and compares rather than trusting a written list - so `GimbalWorker`
    # needs no change and the SERIAL PATH BELOW IS UNTOUCHED.
    if GL.is_network(a.gimbal):
        try:
            drv = GL.NetworkGimbal(
                a.gimbal, log=log,
                # THE ONE CROSS-MACHINE TERM, and it is the SAME value the
                # camera applies in the same direction (local = pi + offset).
                # A second offset for the gimbal would be a second chance to
                # get the sign wrong, and CLAUDE.md 27.6d is what one wrong
                # cross-machine subtraction cost: every frame dropped while
                # both machines worked perfectly.
                clock_offset_ns=int(round(a.clock_offset_ms * 1e6)))
        except Exception as e:                                # noqa: BLE001
            log(f"GIMBAL    : REQUESTED ON {a.gimbal} AND THE LINK WOULD NOT "
                f"OPEN: {type(e).__name__}: {e}")
            log("            Running with NO GIMBAL. The camera's angles ride "
                "as NULL, so this drive is recorded as having had")
            log("            no gimbal - it is NOT recorded as a gimbal at "
                "zero. Nothing else is affected; the tank drives.")
            return None
    else:
        try:
            drv = GD.SerialGimbal(a.gimbal, GD.BAUD)
        except Exception as e:                                # noqa: BLE001
            log(f"GIMBAL    : REQUESTED ON {a.gimbal} AND IT DID NOT OPEN: "
                f"{type(e).__name__}: {e}")
            log("            Running with NO GIMBAL. The camera's angles ride "
                "as NULL, so this drive is recorded as having had")
            log("            no gimbal - it is NOT recorded as a gimbal at "
                "zero. Nothing else is affected; the tank drives.")
            return None
    # `getattr` because sim_server and the tests build args objects of their
    # own, and a builder that REQUIRES a flag every caller must remember is
    # the 18.1 shape: one caller forgets, nothing raises, and the camera
    # sweeps in a run that asked it not to.
    w = GimbalWorker(drv, log=log,
                     sweep_when_idle=not getattr(a, "no_sweep", False))
    try:
        w.start()
    except Exception as e:                                    # noqa: BLE001
        log(f"GIMBAL    : the sweep thread would not start ({e}). Gimbal OFF.")
        try:
            drv.close()
        except Exception:                                     # noqa: BLE001
            pass
        return None
    return w


class GimbalCameraWorker(CameraColourWorker):
    """The colour worker, with the gimbal angle MATCHED TO THE SHUTTER.

    `CameraColourWorker` reads `frame.pan_left_deg` and `frame.tilt_down_deg`
    and hands them to `colour_fusion.camera_to_odom`, to `camera_channel` and
    to `self_mask`. On the NETWORK path the Pi fills them in as it encodes. On
    `--camera local` nothing did, because the gimbal is on THIS machine and
    the frame never passed it - so the local path read 0.0, which is correct
    for a camera bolted at zero and a permanent, silent, wrong colour for one
    that is sweeping.

    THE ANGLE ATTACHED TO A FRAME IS THE ONE READ NEAREST ITS CAPTURE TIME,
    NEVER THE LAST ONE COMMANDED. REALSENSE_PLAN 2.1 puts it in one line, "a
    commanded angle is not an angle", and CLAUDE.md 17.3 is the four months
    this project spent with the policy's own yaw rate being a 0.986x echo of
    its own command. It is not a small difference here either: at the CRUISE
    transit rate of SWEEP_FAST_FRAC x MAX_PAN_RATE_DPS = 126 deg/s the servo
    is whole degrees behind a target that is being rewritten 20 times a
    second, and one degree at 3 m is 5 cm of wall.

    THE MATCH IS ONE SUBTRACTION AND IT IS LIKE FOR LIKE. Both stamps are
    CLOCK_REALTIME: `t_capture_ns` from `camera_link`, `t_gimbal_ns` from
    `gimbal_driver`. The one crossing, on the topology where the camera is on
    the Pi and the gimbal is not, is `clock_offset_ns` - the SAME named
    constant `_pose_for` uses, applied the same way, so there is exactly one
    cross-machine term in the whole node and it has a name. On `--camera
    local` it is 0 BY CONSTRUCTION (CLAUDE.md 27.6f), which is the topology
    this was written for.

    OUTSIDE THE REPORTED WINDOW THE FRAME IS DROPPED, NOT EXTRAPOLATED.
    CLAUDE.md 20.4's boundary rule, and it binds harder here than it does for
    a lag fit: a colour goes into a RUNNING MEAN in `CloudMap.colour` and
    cannot be taken back out, so a frame carrying an angle from the wrong
    moment is worth less than nothing. It is not RECORDED either, and that is
    deliberate rather than a consequence of the ordering: `camera_session`
    would write `pan_left_deg: null`, and camera_link.py:221 says null means
    NO GIMBAL - so keeping it would put a claim in the session that an offline
    pass has no way to check and every way to believe.

    A FRAME THAT ALREADY CARRIES A MEASUREMENT IS LEFT ALONE. A non-null
    `t_gimbal_ns` means the CAPTURE side stamped it, and the capture side sits
    closer to the shutter than this does.

    WHAT `t_gimbal_ns` MEANS AFTER A STAMP, because it changes: it becomes the
    SHUTTER instant, since the angle was interpolated onto it. That is the
    honest stamp for an interpolated value and it is the one an offline pass
    wants; the raw read times stay in the ring and are not written anywhere.
    """

    def __init__(self, *args, angles: Optional[GimbalAngleRing] = None,
                 gimbal_gap_s: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.angles = angles
        self.gimbal_gap_s = float(gimbal_gap_s)
        # Three counters, three different reasons, exactly as the camera's own
        # block separates `no_pose` from `malformed` from `wide_gap`. A single
        # "gimbal frames" number could not tell a sweeping gimbal from a
        # missing one (CLAUDE.md 26).
        self.gimbal_stamped = 0       # matched to the shutter here
        self.gimbal_prestamped = 0    # already carried an angle, left alone
        self.gimbal_no_angle = 0      # unbracketed: DROPPED, not extrapolated

    def _stamp(self, frame) -> bool:
        """Fill in the frame's angles from the ring. False means DROP IT."""
        if self.angles is None:
            return True
        if frame.t_gimbal_ns is not None:
            self.gimbal_prestamped += 1
            return True
        t_s = (int(frame.t_capture_ns) + self.clock_offset_ns) * 1e-9
        got = self.angles.at(t_s, self.gimbal_gap_s)
        if got is None:
            self.gimbal_no_angle += 1
            return False
        frame.pan_left_deg, frame.tilt_down_deg = got
        frame.t_gimbal_ns = int(t_s * 1e9)
        self.gimbal_stamped += 1
        return True

    def _fuse(self, frame, pose) -> None:
        if not self._stamp(frame):
            return
        super()._fuse(frame, pose)

    def _record(self, frame, pose, age_s: float, t_node: float) -> None:
        if not self._stamp(frame):
            return
        super()._record(frame, pose, age_s, t_node)

    def stats(self) -> Dict[str, Any]:
        d = super().stats()
        d["gimbal_stamped"] = self.gimbal_stamped
        d["gimbal_prestamped"] = self.gimbal_prestamped
        d["gimbal_no_angle"] = self.gimbal_no_angle
        return d


# -- the camera, which is optional and lives on another machine -------------

def build_camera_worker(a, cloud_map, log, src=None, gimbal=None):
    """The colour worker, or None with a reason printed. Never raises.

    THE NODE MUST STILL DRIVE WITH NO CAMERA. Every failure here - no
    endpoint, no pyzmq, no OpenCV, no cloud layer to colour - returns None
    after saying so, because a tank that refuses to move because a camera on
    another machine is unreachable has the dependency exactly backwards
    (REALSENSE_PLAN section 0).
    """
    if not a.camera:
        return None
    if cloud_map is None:
        log("CAMERA    : --camera given with --no-cloud. There would be no "
            "voxels to colour, so the camera is OFF.")
        return None
    # WHICH dependencies depends on the topology, and naming the wrong one
    # sends someone to install a package they do not need while the real gap
    # stays open. A local camera needs librealsense and never opens a socket;
    # a networked one needs ZeroMQ and never touches a camera. Both need cv2,
    # the local one only when recording for the DGX - but a recorder can be
    # switched on mid-drive from the console, so it is checked up front either
    # way rather than failing at the first frame someone wanted kept.
    need = ([("pyrealsense2", "see pi5-jetson-link-plan section 2 - it is "
              "built from source, not pip-installable on the Jetson")]
            if a.camera == CAMERA_LOCAL
            else [("zmq", "pip install pyzmq")])
    need.append(("cv2", "pip install opencv-python-headless"))
    for mod, why in need:
        try:
            __import__(mod)
        except ImportError:
            log(f"CAMERA    : {mod} is not installed, so frames could be "
                f"received and never decoded. Camera OFF.")
            log(f"            {why}")
            return None
    # ONE load, used by BOTH the worker and the recorder meta. Loading it
    # twice would let a session record one set of extrinsics while the live
    # fusion used another if the file changed between the two calls, and the
    # recording exists so the DGX can redo the fusion offline.
    mount = load_mount()
    # HOW the frames are taken, for a directly attached camera. Parsed HERE so
    # a bad key fails at startup with the offending name, rather than inside
    # the camera thread where it would be one log line among thousands.
    capture = None
    if a.camera == CAMERA_LOCAL and a.camera_capture:
        import pi_camera_node as _P
        try:
            capture = _P.capture_from_string(a.camera_capture)
        except Exception as e:
            log(f"CAMERA    : bad --camera-capture: {e}. Camera OFF.")
            return None
    rec = None
    if a.camera_record:
        from camera_session import SessionRecorder
        root = os.path.join(a.camera_record,
                            time.strftime("cam_%Y-%m-%d_%H-%M-%S"))
        rec = SessionRecorder(root, record_hz=a.camera_record_hz,
                              meta={"node": "control_node_v3",
                                    "checkpoint": a.checkpoint,
                                    "cloud_voxel_m": a.cloud_voxel,
                                    "endpoint": a.camera,
                                    "clock_offset_ms": a.clock_offset_ms,
                                    "mount": mount.as_dict(),
                                    # THE CALIBRATIONS THE SESSION CANNOT BE
                                    # READ WITHOUT. `mount` alone is not
                                    # enough: turning `pose6_levelled` into a
                                    # chassis pose needs the lidar offset, and
                                    # the yaw alignment is already folded into
                                    # that quaternion so an offline pass has to
                                    # know NOT to apply it again. Recording
                                    # them here means a session is readable
                                    # against the numbers it was TAKEN with
                                    # rather than against whatever the JSON
                                    # files happen to say later - CLAUDE.md
                                    # 27.5's "record the inputs" rule, which
                                    # had a gap in it exactly here.
                                    "lidar_offset_m": list(load_lidar_offset()),
                                    "yaw_align_rad": load_yaw_offset(),
                                    "yaw_align_applied_to_pose6": True,
                                    # WHICH QUALITY THE COLOUR WAS KEPT AT,
                                    # because it differs by topology and an
                                    # offline pass should not have to guess
                                    # from the file sizes. A local camera is
                                    # re-encoded here at q95 (no link to fit),
                                    # while a networked one arrives already at
                                    # the wire's q85 and is stored unchanged.
                                    "colour_jpeg_quality":
                                        (RECORD_JPEG_QUALITY
                                         if a.camera == CAMERA_LOCAL
                                         else CL_JPEG_QUALITY),
                                    # WHETHER A GIMBAL WAS ATTACHED AT ALL,
                                    # because without it a null angle in a
                                    # frame row is ambiguous. camera_link.py
                                    # :221 fixes null to mean NO GIMBAL, and
                                    # that reading is only safe if the
                                    # session can also say whether there was
                                    # one. With a gimbal every recorded frame
                                    # carries a matched angle by construction
                                    # (an unmatched frame is not recorded at
                                    # all), so `gimbal: true` plus a null
                                    # angle would be a contradiction an
                                    # offline pass can act on rather than a
                                    # silence it has to guess about.
                                    "gimbal": gimbal is not None,
                                    "gimbal_sweep_deg": (
                                        None if gimbal is None else
                                        [GB.PAN_MIN_DEG, GB.PAN_MAX_DEG]),
                                    "gimbal_limits_measured": (
                                        None if gimbal is None
                                        else bool(GB.LIMITS_MEASURED))})
        try:
            rec.open()
        except OSError as e:
            log(f"CAMERA    : cannot record to {root}: {e}. Colour is still "
                "on; the DGX recording is not.")
            rec = None
    # The worker's clock is left at its default `time.monotonic`, which is
    # DELIBERATE and not an omission: it has to be the clock the poses are
    # stamped with, `TankController` in this function is built with its own
    # default, and that default is monotonic too. A sim_server run passes a
    # different clock to the controller and does not run a camera. CLAUDE.md
    # 15.4 is what happens when those two drift apart.
    # THE DATUM FOR pose6's z. `src.floor` is refitted every scan, so this
    # reads it at record time rather than capturing a value now - a plane
    # sampled at startup would be wrong within seconds and would look right.
    # `getattr` because a source without a tracked floor (--floor-z pinned,
    # or sim_server) is a legitimate configuration, not a fault: the row then
    # says `floor_plane: null` and an offline pass knows to use --z-mode floor.
    def floor_source():
        fp = getattr(src, "floor", None)
        if fp is None or not fp.ready:
            return None
        return (fp.a, fp.b, fp.c)

    # WITH A GIMBAL, the frames have to be stamped with the angle measured at
    # their own shutter before anything reads them - see GimbalCameraWorker.
    # WITHOUT one, this is byte for byte the worker it has always been, and
    # `frame.pan_left_deg` stays None, which is the honest value for a camera
    # nobody is pointing.
    kls = CameraColourWorker if gimbal is None else GimbalCameraWorker
    extra = ({} if gimbal is None
             else {"angles": gimbal.angles, "gimbal_gap_s": gimbal.max_gap_s})
    # THE DIGITAL TWIN'S QR READER rides the frames this worker already has,
    # because only one process can open the D455. It copies a few frames a
    # second on this thread and decodes on its own, so it costs the colour
    # path about a millisecond per copy and can never block it.
    twin_tap = build_twin_tap(a, log)
    if twin_tap is not None:
        extra["frame_tap"] = twin_tap.offer
    w = kls(cloud_map, PoseBuffer(),
            endpoint=a.camera, capture=capture,
            mount=mount,
            clock_offset_ns=int(a.clock_offset_ms * 1e6),
            fuse_hz=a.camera_fuse_hz,
            # Built ALWAYS, filled only when the source has a
            # 6 DOF estimate. An empty buffer records null,
            # which is the honest answer under sim_server.
            recorder=rec, poses6=Pose6Buffer(),
            floor_source=floor_source, log=log, **extra)
    try:
        w.start()
    except Exception as e:
        log(f"CAMERA    : could not subscribe to {a.camera}: "
            f"{type(e).__name__}: {e}. Camera OFF.")
        if twin_tap is not None:
            twin_tap.close()
        return None
    w.twin_tap = twin_tap
    if twin_tap is not None:
        twin_tap.start()
    return w


def twin_page_port(a) -> int:
    """The port the doors and the warehouse twin are served on, for the
    console's view switch (web/theme/theme.js builds the address on the
    browser's own hostname). Taken from --twin when it is given, since that is
    the server the QR reads already go to, else twin_server.DEFAULT_PORT;
    tests/test_twin.py pins that the two defaults agree."""
    from urllib.parse import urlparse
    try:
        port = urlparse(getattr(a, "twin", "") or "").port
    except ValueError:
        port = None
    return int(port or 8090)


def odom_origin(source) -> Optional[Dict[str, float]]:
    """The chassis pose this node publishes for the instant FAST-LIO started,
    in the published frame, or None for a source that is not FAST-LIO.

    FAST-LIO starts its world frame on the SENSOR: position 0, orientation
    identity. `Ros2SourceV2._odom` turns that into the CHASSIS by subtracting
    the LiDAR offset and adding the mount yaw, so at that instant it
    publishes (-px, -py, yaw_off), not (0, 0, 0). Here (0.0575 m, -5.33 deg)
    that is 5.8 cm and 5.3 deg away from zero. A viewer that anchors the
    published pose to where the AMR physically started (the room twin's dock)
    needs exactly this pose, or every metre driven lands 9 cm sideways.

    Read off the same `off` and `yaw_off` the source applies, never retyped,
    so the two cannot drift. A source without them (sim_server's) gets None:
    its frame is a synthetic room, and anchoring it to a real one would draw
    a simulated AMR driving through real furniture."""
    off = getattr(source, "off", None)
    yaw_off = getattr(source, "yaw_off", None)
    if off is None or yaw_off is None:
        return None
    try:
        px, py = float(off[0]), float(off[1])
        return {"x": round(-px, 4), "y": round(-py, 4), "yaw": round(float(yaw_off), 6)}
    except (TypeError, ValueError, IndexError):
        return None


def build_twin_tap(a, log):
    """The QR reader that fills the digital twin, or None. Never raises.

    `--twin` is the twin server's URL (twin_server.py). Each code the camera
    reads is POSTed there on a background thread and fills the one rack slot
    that code belongs to. A twin that is down, or OpenCV that is missing,
    turns the twin off and says so; the tank drives exactly as without it.
    """
    url = getattr(a, "twin", "")
    if not url:
        return None
    try:
        import twin_qr
        return twin_qr.QrFrameTap(
            twin_qr.TwinPoster(url, source="amr", token=a.twin_token, log=log),
            hz=a.twin_hz, camera=("d455" if a.camera == CAMERA_LOCAL else "network"),
            log=log)
    except ImportError as e:
        log(f"TWIN      : --twin needs OpenCV ({e}). The twin is OFF.")
    except Exception as e:                      # noqa: BLE001
        log(f"TWIN      : could not start the QR reader: {type(e).__name__}: {e}. OFF.")
    return None


def cloud_caps(cloud: Optional[CloudMap]) -> Dict[str, Any]:
    """What the console needs to know about the point-cloud layer.

    Same rule as the rest of `hello`: the browser is told the voxel size, the
    height clamps and the cap rather than assuming them, because a frontend
    that assumes a resolution draws a room the right shape and the wrong size
    and looks entirely normal doing it (CLAUDE.md 13.7 item 4).

    `enabled: false` is a real answer and the console must render it as one:
    an empty 3-D view with no explanation is indistinguishable from a LiDAR
    that has stopped publishing.
    """
    if cloud is None:
        return {"enabled": False}
    return {"enabled": True, "voxel_m": cloud.res,
            "z_min_m": cloud.z_min, "z_max_m": cloud.z_max,
            "max_range_m": cloud.max_range_m,
            "min_hits": cloud.min_hits, "max_voxels": cloud.max_voxels,
            # The console draws a cut budget and must not type its own limit:
            # same rule as every other constant on that page.
            "max_cuts": CLOUD_MAX_CUTS, "max_cut_planes": CLOUD_MAX_PLANES,
            # PROBATION AND FREEZING, so the page can say WHY a thing it can
            # see out of the window is not on the screen yet. Without these
            # the honest answer - "it has been there for a third of a second
            # and needs half" - is indistinguishable from a broken sensor.
            "promote_hits": cloud.min_hits,
            "promote_ratio": cloud.promote_ratio,
            "promote_latency_s": CLOUD_PROMOTE_LATENCY_S,
            "carve": bool(cloud.carve_enabled),
            "state": cloud.state, "states": list(CLOUD_STATES),
            # The two SOURCES the console offers as pickable layers: the map
            # the robot is building now, and one built offline and imported.
            # A different axis from `state`, which only says whether a map is
            # still folding scans - a LOCKED live map is still the live layer.
            "layer": CLOUD_LAYER, "layer_built": CLOUD_LAYER_BUILT}


# ---------------------------------------------------------------------------
# hardware wiring
# ---------------------------------------------------------------------------

def _rise_tau(target_abs: float) -> float:
    """Scalar mirror of sim/tank_dynamics._lerp_table over RISE_TAU_KNOTS."""
    ks = S.RISE_TAU_KNOTS
    if target_abs <= ks[0][0]:
        return ks[0][1]
    for (x0, y0), (x1, y1) in zip(ks, ks[1:]):
        if target_abs <= x1:
            f = (target_abs - x0) / (x1 - x0)
            return y0 + f * (y1 - y0)
    return ks[-1][1]


class BridgeActuator:
    """MotorBridge plus the v/w source that makes vel-from-wheels possible.

    THE POLICY'S v AND w COME FROM A MODEL OF THE COMMAND, NOT FROM THE
    ENCODER READ. Decided 2026-08-19 from drive_v3_2026-08-19_15-21-43:
    differentiating the board's cumulative counts once per 13-20 ms control
    tick produced garbage - the median reported w was 0.18x the true yaw rate
    (from the FAST-LIO pose), v was 0.07x, the readings sat at zero through
    sustained rotation and burst to ~2x truth when the board's registers
    batched, and any I2C hiccup silently substituted the raw command. The
    policy could not feel itself turn, so every heading change overshot by
    100-200 deg and converged only after 20 s of swinging (the same failure
    as HANDOFF's zero-twist killer, arriving through a different door).

    The model instead runs the COMMANDED wheel speeds through the identical
    asymmetric first-order lag the policy was trained against
    (sim/tank_dynamics._lag: rise tau interpolated on the target speed,
    fall tau FALL_TAU_S, drive vs coast asymmetry). This is sound because
    the board's own loop tracks commands to 1% (CLAUDE.md 11.2), and
    training randomised the yaw gain 0.8-1.25, so floor-slip error between
    model and truth is inside the training distribution by construction.
    The encoder read is kept as TELEMETRY (self.enc, logged every step) so
    drive logs can validate the model against the pose and the encoder path
    can be rehabilitated on a bench later.

    ================================================================
    2026-08-23: THE DRIVE LOGS WERE READ, AND THE MODEL IS THE FAULT.
    ================================================================
    The paragraph above invited exactly that check, and it fails.
    Measured across the 2026-08-21/22 logs, on driving steps commanding
    more than 1.0 rad/s:

        commanded   what this MODEL says   what the chassis DID
          1.46            1.32                   0.25
          1.52            1.41                   0.51
          1.63            1.46                   0.52
          1.41            1.36                   1.05

    and by cross-correlation the model LEADS the chassis by 263-386 ms.
    So the policy is told it is turning at 1.3-1.5 rad/s while the tank
    turns at a quarter to two thirds of that, and told it a third of a
    second early. Overshoot at command reversals measures 25-50 deg
    median, 85-165 deg at p90, 214 deg worst; the goal bearing swings to
    a median PEAK of 145-180 deg between zero crossings; the tank turns
    131-494 deg per metre of path.

    The defence above does not hold up. RAND_YAW_GAIN (0.8, 1.25) covers
    a wrong GAIN. It does not cover an observation that cannot disagree
    with the command - and note `YAW_GAIN * TRACK_WIDTH_EFF_M /
    WHEEL_RADIUS_M = 0.986`, so this estimate is a 0.986x echo of the
    command by construction, carrying no information about the tank at
    all. In the simulator obs 13/14 are the TRUE body velocities, so the
    policy trained with perfect proprioception and deploys with none.

    THE ENCODERS ARE FINE, THEY WERE JUST READ TOO OFTEN. Per tick they
    are garbage for the reason the 2026-08-19 note gives, and the same
    logs show why: during a boot pivot that delivered 96% of its
    commanded rotation, 17.3% of ticks read BOTH tracks stopped, because
    the board batches its registers. Differenced over 150 ms instead of
    20 ms, the same data tracks the chassis at slope 0.79-1.01 with
    r >= 0.94 and 110-214 ms of lag. See
    MotorBridge.read_wheel_speeds_windowed.

    So `vel_source` selects:
      "encoder"  windowed encoders, falling back to the model whenever the
                 window is not yet full or the read fails  <- the default
      "model"    the 2026-08-19 behaviour, kept for A/B on the bench

    The fallback is not optional politeness. A confident ZERO fed to this
    observation is CLAUDE.md 11.3 defect 2, which railed both wheels
    because the policy believed the tank never moved. `vel_source_live`
    records which source actually produced the last value, and it is
    logged every step.
    """

    def __init__(self, bridge, vel_source: str = "encoder"):
        self.bridge = bridge
        self.vel_source = str(vel_source)
        self.vel_source_live = "model"     # what the LAST call actually used
        self.enc_fallbacks = 0
        self._last = (0.0, 0.0)
        self._est = [0.0, 0.0]
        self._est_t = None
        self.enc = None                    # last raw encoder read

    def set_wheel_speeds(self, wl: float, wr: float) -> None:
        self._last = (wl, wr)
        self.bridge.set_wheel_speeds(wl, wr)

    def _advance(self, now: float) -> None:
        if self._est_t is None:
            self._est_t = now
            return
        dt = now - self._est_t
        self._est_t = now
        if dt <= 0.0:
            return
        dt = min(dt, 0.25)             # a loop stall must not teleport the model
        for i, tgt in enumerate(self._last):
            cur = self._est[i]
            driving = abs(tgt) > abs(cur) or (tgt * cur) < 0.0
            tau = _rise_tau(abs(tgt)) if driving else S.FALL_TAU_S
            alpha = 1.0 - math.exp(-dt / max(tau, 1e-4))
            self._est[i] = cur + alpha * (tgt - cur)

    def wheel_speeds(self) -> Tuple[float, float]:
        self._advance(time.monotonic())
        model = (float(self._est[0]), float(self._est[1]))

        fn = getattr(self.bridge, "read_wheel_speeds_windowed", None)
        if self.vel_source != "encoder" or fn is None:
            # keep the raw per-tick read as telemetry in model mode
            raw = getattr(self.bridge, "read_wheel_speeds", None)
            if raw is not None:
                try:
                    self.enc = raw()
                except Exception:          # noqa: BLE001
                    self.enc = None
            self.vel_source_live = "model"
            return model

        try:
            jl, jr = fn()
        except Exception:                  # noqa: BLE001
            self.enc = None
            self.enc_fallbacks += 1
            self.vel_source_live = "model"
            return model
        self.enc = (jl, jr)
        if not getattr(self.bridge, "speed_window_ok", False):
            # The window is not full yet - at startup, or after a reset.
            # Reporting the encoders here would report a confident zero.
            self.enc_fallbacks += 1
            self.vel_source_live = "model"
            return model
        self.vel_source_live = "encoder"
        return float(jl), float(jr)

    def stop(self) -> None:
        """Stop, and say so loudly if the board did not obey.

        The bridge writes repeatedly and confirms from the encoders; a False
        return means software has done everything it can and the wheels were
        still turning. See motor_bridge.MotorBridge.stop and CLAUDE.md 16.4.
        """
        self._last = (0.0, 0.0)
        ok = self.bridge.stop()
        self.stop_confirmed = ok
        return ok

    def battery_mv(self) -> int:
        return int(self.bridge.board.read_battery_v() * 1000.0)


class NullActuator:
    """--dry-run. Records the commands, drives nothing."""

    def __init__(self):
        self.last = (0.0, 0.0)

    def set_wheel_speeds(self, wl: float, wr: float) -> None:
        self.last = (float(wl), float(wr))

    def wheel_speeds(self) -> Tuple[float, float]:
        return self.last

    def stop(self) -> None:
        self.last = (0.0, 0.0)


class ReadOnlyActuator(BridgeActuator):
    """--dry-run WITH the board attached: reads the encoders, never drives.

    WHY THIS EXISTS. The dry run used to be NullActuator, which does not
    open I2C at all, so `enc`, `vsrc` and `i2c` came out null in every
    dry-run log. That made the one bench check worth doing - "is the
    encoder velocity path actually working" - impossible to do without
    arming the motors, which is precisely backwards: the dry run exists so
    the sensing chain can be validated BEFORE anything can move.

    READING IS NOT DRIVING. The encoder registers are read-only; nothing
    about polling them can turn a wheel. So this subclasses BridgeActuator
    for the whole read path, including the windowed differencing and the
    fallback, and overrides only the WRITE.

    IT STOPS THE BOARD ONCE, AT STARTUP, and that is a deliberate
    difference from NullActuator. The board's speed controller holds its
    last command forever - no timeout, no deadman (CLAUDE.md 16.12) - so a
    previous run that ended badly can leave it latched and driving. A dry
    run that writes nothing at all would let that continue while reporting
    "motors disabled". One repeat-and-confirm stop at startup closes that,
    and it is the only write this class ever makes.
    """

    def __init__(self, bridge, vel_source: str = "encoder"):
        super().__init__(bridge, vel_source=vel_source)
        self.refused = 0
        self.stopped_at_start = bool(bridge.stop())

    def set_wheel_speeds(self, wl: float, wr: float) -> None:
        """Record what WOULD have been sent. Send nothing."""
        self._last = (float(wl), float(wr))
        self.refused += 1

    def stop(self) -> bool:
        return True


def main() -> int:
    import argparse

    from control_node_v2 import Ros2SourceV2
    from webserver import TankServer
    from wheel_odom import WheelOdomSource

    ap = argparse.ArgumentParser(
        description="v3 control node: the v2 policy behind a live web console")
    # Startup-only flags. Per CONTROL_API.md rule 2, anything an operator might
    # change WHILE DRIVING is not here - it is in RuntimeConfig, over the wire.
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--config", default="tank_hw_config.json")
    ap.add_argument("--cloud-topic", default="/cloud_registered")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--floor-z", type=float, default=None,
                    help="pin the floor height; default is to TRACK it from "
                         "the cloud, which also absorbs mount-tilt drift")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default="",
                    help="shared secret for the console; empty means open")
    ap.add_argument("--map", default="", help="load this saved map at startup")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="initial speed scale 0.2..1.0; the console changes it live")
    ap.add_argument("--max-wheel", type=float, default=8.18)
    ap.add_argument("--no-board", action="store_true",
                    help="dry run WITHOUT opening I2C at all. The default "
                         "dry run now reads the encoders (never writes), so "
                         "the velocity path can be checked before the motors "
                         "are armed; this turns that off for desk work.")
    ap.add_argument("--vel-source", default="encoder",
                    choices=("encoder", "model"),
                    help="where obs 13/14 come from. 'encoder' differences "
                         "the board counts over 150 ms and is what the "
                         "2026-08-21 logs show tracks the chassis (slope "
                         "0.79-1.01, r>=0.94). 'model' is the 2026-08-19 "
                         "open-loop estimate of the COMMAND, which those "
                         "same logs show reading 1.3-1.5 rad/s while the "
                         "tank turned at 0.25-1.05. Keep 'model' only to "
                         "reproduce an old drive.")
    # THE STARTUP PIVOT IS OFF BY DEFAULT, 2026-08-20 (Pranav's call).
    # It rotated the tank twice in place at 30% throttle for ~10 s before
    # the first drive. What it bought was map DENSITY: standing still the
    # L2 covers 9 of 16 sectors, a full pivot reaches 70-94%. What it cost
    # was 10 s of spinning at the start of every mission.
    #
    # Dropping it means the first drive begins with a sparse forward map
    # and a blind rear. That case IS trained for - S.COLD_START_FRAC of
    # episodes start from exactly this state (5 forward scans, the
    # measured 9/16 coverage) - so the policy has seen it. The accumulated
    # map then fills as the tank drives. --scan restores the old
    # behaviour, and the console's "Spin and scan" button still works.
    ap.add_argument("--scan", action="store_true",
                    help="run the startup pivot scan before driving "
                         "(off by default since 2026-08-20)")
    ap.add_argument("--no-scan", action="store_true",
                    help=argparse.SUPPRESS)      # accepted, now the default
    ap.add_argument("--pose-velocity", action="store_true",
                    help="differentiate the pose instead of using the wheels. "
                         "HANDOFF 0.3 defect 5 says do not.")
    ap.add_argument("--no-cmd-lead", action="store_true",
                    help="turn off the brief extra push when a wheel command changes. The sim trains with it "
                         "on, so this is for comparisons only. See cmd_lead.py.")
    ap.add_argument("--pose-lead", type=float, default=POSE_LEAD_S,
                    help="seconds to predict the pose forward before the "
                         "policy and the planner read it, to cancel the "
                         "measured FAST-LIO lag. 0 reproduces the "
                         "pre-2026-08-24 behaviour exactly, which is the "
                         "clean A/B if you want one drive to test one change. "
                         "See POSE_LEAD_S: the pose is 139-407 ms old, which "
                         "at W_MAX is 30 deg of rotation the policy cannot "
                         "see, against a measured clean-map overshoot past "
                         "the waypoint bearing of 17 deg median.")
    # EVERY LITERAL PERCENT IN AN argparse HELP STRING MUST BE DOUBLED.
    # argparse runs `help % params` in `_expand_help`, so a bare "96% of"
    # reads as the format spec %o and `--help` dies with
    # "TypeError: %o format: an integer is required, not dict". It did,
    # from 2026-08-24 until 2026-09-04, and it took the WHOLE help output
    # with it - so every flag in this file was undiscoverable, not just this
    # one. Nothing catches it: the node runs perfectly, and only --help
    # crashes, which is the one path no test and no drive ever takes.
    ap.add_argument("--low-channel", action="store_true",
                    help="re-enable the LOW-obstacle channel (obs indices "
                         "O_LOW..O_REAR, 50 of the 258 dims). OFF by default "
                         "since 2026-08-24: it was reading the FLOOR. The "
                         "band's floor was 0.0 against a measured 0.023 m "
                         "floor RMS, so it fired on 80-96%% of fan readings "
                         "and on 98-100%% of the dead-ahead rays, and it kept "
                         "firing with the tank PARKED, while the simulator "
                         "shows the policy an empty channel on 97.3%% of "
                         "rays. It is now gated at LOW_Z_MIN_M with a "
                         "per-cell point count, which is clean on a LEVEL "
                         "floor and still 94%% false at the 1.8 deg of "
                         "residual mount tilt measured on 2026-08-24. FIX "
                         "THE MOUNT FIRST, confirm the residual with "
                         "dump_near_field.py, and only then turn this on.")
    ap.add_argument("--lidar-model", choices=("mid360", "l2"), default="mid360",
                    help="which sensor's mount calibration to load "
                         "(sensor_geom.SENSOR_CALIB_FILES). The Mid-360 is "
                         "fitted, so it is the default, and its files are "
                         "required: missing or mis-tagged ones stop the node "
                         "rather than loading the L2's (CLAUDE.md 44.1). "
                         "run_tank.sh passes it.")
    ap.add_argument("--no-lidar", action="store_true",
                    help="run with no LiDAR and no FAST-LIO, for hand driving "
                         "from the console. The pose is dead reckoned from "
                         "the wheels (wheel_odom.py). No map, no obstacle "
                         "stop, and goals are refused: a person is the only "
                         "thing that can move the wheels.")
    ap.add_argument("--no-cloud", action="store_true",
                    help="do not build the 3-D LiDAR point cloud the console "
                         "can switch to. It is DISPLAY ONLY - nothing steers "
                         "on it - and it is the one thing in this loop that "
                         "exists purely to be looked at, so it is the first "
                         "thing to turn off if the `cloudm` stage in the "
                         "`tms` table ever costs more than it is worth.")
    ap.add_argument("--blocking-loop", action="store_true",
                    help="run the route refresh and the cloud-map stats read "
                         "ON the control thread, blocking, exactly as before "
                         "2026-10-15. For the baseline drive and A/B runs "
                         "only: they stalled the 50 Hz loop for up to 250 ms "
                         "(CLAUDE.md 39).")
    ap.add_argument("--cloud-voxel", type=float, default=CLOUD_VOXEL_M,
                    help=f"point-cloud voxel size in metres (default "
                         f"{CLOUD_VOXEL_M}). Halving it QUADRUPLES the voxel "
                         "count for the same room, so it costs memory and "
                         "wire, not just detail.")
    ap.add_argument("--camera", default="",
                    help="'local' for a D455 plugged into this machine, or a "
                         "ZeroMQ endpoint of pi_camera_node.py such as "
                         "tcp://10.10.10.1:5556. Off by default. LOCAL is the "
                         "simpler of the two: one machine means one clock, so "
                         "--clock-offset-ms stops mattering, and there is no "
                         "JPEG so the colour is pristine. The camera COLOURS "
                         "the LiDAR cloud and can never create, move or "
                         "delete a voxel; nothing steers on any of it.")
    ap.add_argument("--camera-record", default="",
                    help="directory to record the RAW camera frames into, for "
                         "the offline DGX reconstruction. Records the INPUTS "
                         "(REALSENSE_PLAN 18.2), so it needs real disk: about "
                         "0.29 MB a frame at 848x480, 87 MB a minute at 5 Hz.")
    ap.add_argument("--camera-record-hz", type=float, default=2.0,
                    help="how often to keep a frame for the DGX (default 2). "
                         "Separate from --camera-fuse-hz on purpose: colour "
                         "wants every frame, reconstruction wants coverage "
                         "and gains little from near-duplicates.")
    ap.add_argument("--camera-capture", default="",
                    help="how a DIRECTLY ATTACHED camera takes its frames, as "
                         "key=value pairs: "
                         "width=1280,height=800,lock=1,sharpness=1. "
                         "lock freezes exposure and white balance after auto "
                         "settles, which a reconstruction needs because "
                         "auto-exposure drift is explained away as floaters. "
                         "An unknown key is refused rather than ignored. "
                         "Ignored on the network path, where the camera is on "
                         "the other machine.")
    ap.add_argument("--camera-fuse-hz", type=float, default=CAMERA_FUSE_HZ,
                    help=f"how often a frame may colour (default "
                         f"{CAMERA_FUSE_HZ}). The wire cost is per COLOURED "
                         "VOXEL, not per frame, and a room does not change 30 "
                         "times a second.")
    ap.add_argument("--twin", default="", metavar="URL",
                    help="the digital twin server, e.g. http://localhost:8090 "
                         "(twin_server.py). Needs --camera. Every QR code the "
                         "camera reads is sent there and fills the rack slot "
                         "that code belongs to. Reads the frames the camera "
                         "already has, on its own thread; steers nothing.")
    ap.add_argument("--twin-hz", type=float, default=3.0,
                    help="QR decodes per second for --twin (default 3). One "
                         "decode is about 12 ms with no code in view and about "
                         "125 ms with one, measured on this Orin.")
    ap.add_argument("--twin-token", default="",
                    help="the twin server's --token, if it was started with one")
    ap.add_argument("--gimbal", default="", metavar="PORT_OR_ENDPOINT",
                    help="the Waveshare pan-tilt board, as a LOCAL SERIAL "
                         "PORT (/dev/ttyUSB0) or as a NETWORK ENDPOINT "
                         "(tcp://pi5-ts:5557) served by gimbal_server.py on "
                         "the machine the board is actually wired to. Empty "
                         "(the default) means no gimbal and changes nothing. "
                         "With one, the camera SWEEPS gimbal.sweep_angles on "
                         "its own thread - never on the control thread - and "
                         "every frame is coloured with the angle READ BACK "
                         "nearest its own shutter, never the angle last "
                         "commanded. It points the camera and steers "
                         "nothing.")
    ap.add_argument("--gimbal-contract", default=GIMBAL_CONTRACT_AUTO,
                    choices=list(GIMBAL_CONTRACTS),
                    help="the OBSERVATION CONTRACT, which is a different "
                         "thing from --gimbal above: --gimbal says where the "
                         "BOARD is, this says how wide the POLICY is. "
                         "'auto', the default and what every launcher uses, "
                         "reads it out of the checkpoint - 258 inputs is "
                         "'off' and 263 is a gimbal contract, and a run "
                         "trained since 2026-09-08 records which of the two "
                         "263 modes it was. Name one only to correct a "
                         "checkpoint that predates that recording: the two "
                         "263 modes are the same shape and differ only in "
                         "whether the POLICY aims the camera or a scripted "
                         "sweep does, so an unrecorded 263 file is assumed "
                         "'learned'.")
    ap.add_argument("--no-sweep", action="store_true",
                    help="do NOT run the scripted sweep when the policy is "
                         "not aiming the camera: HOLD the last angle "
                         "instead. Only the policy moves it. Use this to "
                         "watch a learned aim - a metronome and a policy "
                         "aiming badly look identical, and the sweep runs "
                         "even when the policy is never consulted. With a "
                         "SCRIPTED-gimbal checkpoint this parks the camera "
                         "for the whole drive, which is a fair thing to want "
                         "and a surprising thing to get by accident.")
    ap.add_argument("--clock-offset-ms", type=float, default=0.0,
                    help="Jetson realtime minus Pi realtime, MEASURED. The "
                         "budget is about 4 ms (rotation at 5 m at W_MAX, "
                         "REALSENSE_PLAN 16.2) and chrony over the link "
                         "reaches ~1 ms. A zero that was never checked and a "
                         "zero that was measured colour identically, which is "
                         "why this value is printed and logged.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log-dir", default="logs")
    a = ap.parse_args()
    # Before ANYTHING loads a mount calibration: Ros2SourceV2 and the config
    # event below both do, and the loaders read whichever sensor is selected.
    import sensor_geom as _SG
    _SG.use_sensor(a.lidar_model)

    def log(msg: str) -> None:
        print(f"  {msg}", flush=True)

    print("\ncontrol_node_v3 - live console\n")

    # THE CONTRACT COMES FIRST, BEFORE ANY POLICY CODE IS IMPORTED.
    #
    # `tank_runtime_v3` derives OBS_DIM and N_ACT from the gimbal flags at
    # import, so this is the last moment at which a 263-dim checkpoint can
    # still be made loadable. Read the file, set the flags, then bind - the
    # identical ordering `train_v2.py` uses, and the reason both of them keep
    # their policy imports out of the module header.
    #
    # `configure_gimbal` refuses if `sim.tank_task` is already imported. It
    # is not, in this process: the node imports the deployment runtime, never
    # the simulator's task. If that ever changes, this raises rather than
    # driving on a contract it only thinks it configured.
    gimbal_contract, contract_why = checkpoint_gimbal_mode(
        a.checkpoint, a.gimbal_contract)
    S.configure_gimbal(gimbal_contract)
    bind_runtime()

    cfg = RuntimeConfig(speed_scale=a.speed, max_wheel_radps=a.max_wheel)

    # A checkpoint that will not load must NOT stop the console from coming
    # up: MANUAL driving and the map are exactly what an operator needs in
    # order to work out why. It is reported loudly instead.
    policy, policy_kind = None, "none"
    if a.no_lidar:
        # No clouds will ever arrive, so a cloud layer would only sit on the
        # console reading as a stalled LiDAR. --no-cloud says the true thing.
        a.no_cloud = True
        log("NO LIDAR  : hand driving only, pose dead reckoned from the wheels.")
        log("            NOTHING STOPS THE AMR FOR OBSTACLES. Goals and "
            "autonomy are refused.")
    elif not os.path.isfile(a.checkpoint):
        log(f"NO POLICY : {a.checkpoint} not found - MANUAL driving only")
    else:
        try:
            policy = TankPolicyV3(a.checkpoint)
            policy_kind = "policy"
            log(f"policy    : {a.checkpoint}")
        except Exception as exc:                               # noqa: BLE001
            detail = str(exc)
            if "size mismatch" in detail and "112" in detail:
                detail = ("it is a 112-dim observation model and this runtime "
                          "is 144-dim (CLAUDE.md 12.5) - it needs the retrain "
                          "output")
            log(f"NO POLICY : {a.checkpoint} would not load: {detail}")
            log(f"            this runtime was built for the "
                f"{gimbal_contract!r} contract ({contract_why})")
            log("            MANUAL driving only")

    # WHICH OBSERVATION AND ACTION CONTRACT THIS PROCESS IS IN. Printed even
    # when no policy loaded, because a size mismatch above is read against
    # this line and against nothing else.
    import tank_runtime_v3 as _RT3                                # noqa: PLC0415
    log(f"CONTRACT  : gimbal {gimbal_contract} - {_RT3.OBS_DIM}-dim "
        f"observation, {_RT3.N_ACT} actions"
        + (". The POLICY aims the camera." if S.GIMBAL_POLICY_AIMS else
           (". A scripted sweep aims the camera; the policy does not."
            if S.GIMBAL_ENABLED else
            ". No gimbal dims and no aim outputs.")))
    log(f"            {contract_why}")

    world = WorldMap()
    if a.map:
        path = os.path.join(MAP_DIR, a.map + ".npz")
        world, fence, meta = WorldMap.load(path)
        if fence.get("type", "none") != "none":
            cfg.update(geofence=Geofence.from_json(fence))
        log(f"map       : {a.map} ({world.coverage():.0%} observed)")

    src = (WheelOdomSource() if a.no_lidar
           else Ros2SourceV2(a.cloud_topic, a.odom_topic, a.floor_z))

    actuator = NullActuator()
    if not a.dry_run or not a.no_board:
        from motor_bridge import (DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM,
                                  MotorBridge, battery_state, load_config,
                                  open_smbus)
        try:
            hw = load_config(a.config)
            bus = open_smbus(int(hw.get("i2c_bus", DEFAULT_BUS)))
            board = HiwonderEMM(bus, int(hw.get("address", DEFAULT_ADDRESS)))
            bridge = MotorBridge(board, hw)
        except Exception as e:                              # noqa: BLE001
            if not a.dry_run:
                raise
            # A dry run must not die because the board is unplugged - it is
            # also how the map and the planner get exercised at a desk.
            log(f"DRY RUN   : no motor board ({e.__class__.__name__}), so "
                f"enc/vsrc/i2c will be null")
            bridge = None
        if bridge is not None and not a.dry_run:
            # Register 0x14 is VOLATILE: it resets to 0 ("no motor") on every
            # power cycle, and with type 0 the board silently refuses to drive.
            bridge.configure_board()
            actuator = BridgeActuator(bridge, vel_source=a.vel_source)
            _bst, _bmsg = battery_state(board.read_battery_v())
            log(f"motors    : battery {_bmsg}")
            if _bst != "ok":
                log(f"            *** BATTERY {_bst.upper()} *** {_bmsg}")
        elif bridge is not None:
            # DRY RUN WITH THE BOARD ATTACHED. Reads the encoders, refuses
            # every write. configure_board() is deliberately NOT called: if
            # the board is in its power-on type-0 state it then cannot drive
            # at all, whatever anything sends it.
            #
            # EVERY BOARD CALL HERE IS INSIDE THE TRY, and that is the whole
            # point of a dry run. The first version left the battery read
            # outside it and a board that did not answer - motor power off on
            # the bench, or the intermittent IIC harness of CLAUDE.md 16.4 -
            # took the entire node down with OSError 121, killing the LiDAR
            # and FAST-LIO with it through run_tank.sh's trap. A dry run that
            # cannot survive an absent motor board is not a dry run.
            try:
                actuator = ReadOnlyActuator(bridge, vel_source=a.vel_source)
                volts = board.read_battery_v()
                log(f"DRY RUN   : motors REFUSED, encoders READ. "
                    f"battery {volts:.2f} V")
                log("            Reading is not driving, so vsrc/enc/i2c are "
                    "live and the")
                log("            velocity path can be checked before "
                    "anything can move.")
                if not actuator.stopped_at_start:
                    log("            *** the board did not confirm a stop. "
                        "CUT POWER. ***")
            except Exception as e:                          # noqa: BLE001
                actuator = NullActuator()
                log(f"DRY RUN   : the motor board did not answer "
                    f"({e.__class__.__name__}"
                    + (f" {e.errno}" if getattr(e, "errno", None) else "")
                    + "), so enc/vsrc/i2c")
                log("            will be null. Everything else runs normally. "
                    "Check motor power and the four IIC")
                log("            wires if you wanted the velocity path in "
                    "this run.")
        # SAY WHERE obs 13/14 COME FROM, out loud, at startup. Until
        # 2026-08-23 the answer was "an open-loop model of the command" and
        # nothing anywhere said so, which is most of why it survived four
        # months. A setting this consequential should not need a grep
        # through a 25 MB drive log to read back.
        if a.vel_source == "encoder":
            log("velocity  : ENCODERS, differenced over "
                f"{MotorBridge.SPEED_WINDOW_S*1000:.0f} ms "
                "(falls back to the command model if the read fails)")
        else:
            log("velocity  : COMMAND MODEL - the 2026-08-19 open-loop "
                "estimate.")
            log("            It cannot disagree with the command. Measured "
                "reading 1.3-1.5")
            log("            rad/s while the chassis turned at 0.25-1.05. "
                "See CLAUDE.md 17.3.")
    elif a.no_board:
        log("DRY RUN   : --no-board, nothing opened. enc/vsrc/i2c stay null")

    logger = StepLogger(a.log_dir,
                        name=time.strftime("drive_v3_%Y-%m-%d_%H-%M-%S.jsonl"))
    cloud_map = None if a.no_cloud else CloudMap(res=a.cloud_voxel)
    # THE GIMBAL FIRST, because the camera worker matches frames against its
    # angle ring and has to be handed it at construction. It also loads
    # tank_gimbal_calib.json before gimbal_driver is imported, which is the
    # ordering `build_gimbal_worker` explains.
    gimbal = build_gimbal_worker(a, log)
    camera = build_camera_worker(a, cloud_map, log, src, gimbal=gimbal)
    if a.twin and camera is None:
        log("TWIN      : --twin given but the camera is OFF, so nothing can read "
            "a QR code. Add --camera local.")
    ctl = TankController(src, actuator, policy, config=cfg, world=world,
                         low_channel=a.low_channel, cloud_map=cloud_map,
                         camera=camera, gimbal=gimbal,
                         logger=logger, vel_from_wheels=not a.pose_velocity,
                         pose_lead_s=a.pose_lead,
                         cmd_lead=None if a.no_cmd_lead else CommandLead(),
                         scan_on_start=a.scan, log=log,
                         blocking_loop=a.blocking_loop)
    if ctl.blocking_loop:
        log("LOOP      : BLOCKING (--blocking-loop) - the route refresh and "
            "the cloud stats run on the control thread, as before")
        log("            2026-10-15. Baseline and A/B only (CLAUDE.md 39).")
    else:
        log("LOOP      : route refresh on a worker thread, cloud stats never "
            "wait. --blocking-loop restores the old loop.")
    if ctl.no_lidar:
        pass                # nothing steers on this pose, so there is no lead
    elif ctl.pose_lead_s > 0.0:
        log(f"POSE LEAD : {ctl.pose_lead_s:.3f} s - the policy and the "
            f"planner steer on a pose predicted forward by the measured")
        log("            FAST-LIO lag. The grid, the rays and the divergence "
            "check still use the raw pose. --pose-lead 0 disables.")
    else:
        log("POSE LEAD : OFF - the policy steers on a pose 139-407 ms old. "
            "See CLAUDE.md 17.2 / POSE_LEAD_S.")
    if ctl.low_channel:
        log("LOW CHAN  : ON - gated at LOW_Z_MIN_M with a per-cell point "
            "count. It is clean on a LEVEL floor and still")
        log("            94% false at the 1.8 deg residual mount tilt "
            "measured 2026-08-24. Confirm the residual first.")
    else:
        log("LOW CHAN  : OFF - obs O_LOW..O_REAR read 'nothing low within "
            "1.5 m', which is what the sim shows on 97.3%")
        log("            of rays. It was reading the FLOOR: 80-96% of fan "
            "readings, and it fired with the tank PARKED.")
    if ctl.cloud is not None:
        log(f"CLOUD MAP : ON at {ctl.cloud.res * 100:.0f} cm voxels - the "
            "console's third layer, DISPLAY ONLY. Nothing steers on it.")
    else:
        log("CLOUD MAP : OFF (--no-cloud). The console's Cloud view will be "
            "empty and will say so.")
    if ctl.camera is not None:
        log(f"CAMERA    : {a.camera} - the cloud's COLOUR. Geometry stays the "
            "LiDAR's; a colour landing where there is")
        log("            no voxel is discarded, so a bad extrinsic gives a "
            "wrongly coloured room and never an invented one.")
        log(f"            clock offset {a.clock_offset_ms:+.3f} ms "
            f"{'(MEASURED?)' if a.clock_offset_ms == 0.0 else ''} "
            f"against a ~4 ms budget; fuse {a.camera_fuse_hz:.1f} Hz")
        if not ctl.camera.mount.calibrated:
            log("            EXTRINSICS ARE TAPE MEASUREMENTS, NOT A "
                "CALIBRATION. The room will colour slightly wrong until a")
            log("            board is solved for at five or six pan/tilt "
                "pairs (REALSENSE_PLAN 2.1).")
        if ctl.camera.recorder is not None:
            log(f"            recording raw frames to "
                f"{ctl.camera.recorder.root} at {a.camera_record_hz:.1f} Hz "
                "for the DGX")
    elif a.camera:
        log("CAMERA    : REQUESTED AND NOT RUNNING - see the error above. "
            "The cloud will stay on the height ramp.")
    else:
        log("CAMERA    : OFF. The console's Cloud view stays on the height "
            "ramp; --camera tcp://<pi>:5556 turns colour on.")
    if ctl.gimbal is not None:
        for _line in ctl.gimbal.banner():
            log(_line)
        if ctl.camera is None:
            log("            NO CAMERA IS RUNNING, so the sweep moves a lens "
                "nothing is reading. Harmless, and probably not what")
            log("            you meant: add --camera local.")
        elif a.camera != CAMERA_LOCAL:
            log("            The camera is on ANOTHER MACHINE. Frames that "
                "already carry an angle keep it; the rest are matched")
            log("            across --clock-offset-ms, which is the one "
                "cross-machine term and is applied identically to both.")
        # ONE definition of "is this an endpoint", the same one
        # `build_gimbal_worker` branched on. Imported here rather than at the
        # top for the ordering reason given there; by this line the module is
        # already loaded, so it is a dict lookup.
        import gimbal_link as _GL                                # noqa: PLC0415
        if _GL.is_network(a.gimbal):
            # THE ANGLES NOW CROSS A WIRE, so the drive log has to be read
            # with that in mind: `gim.link` carries the round trip and the
            # angle's age, and a null angle can mean the BOARD went quiet or
            # the LINK did. `gimbal_link` keeps those two apart on purpose.
            log("            The GIMBAL is on another machine too, served by "
                "gimbal_server.py. Its angles cross the same wire, so")
            log("            `gim.link` in the drive log carries the round "
                "trip and the angle's age. The server PARKS the servo after")
            log("            a couple of seconds of silence, because the "
                "board holds its last target forever with no timeout.")
    elif a.gimbal:
        log("GIMBAL    : REQUESTED AND NOT RUNNING - see the error above. "
            "The camera stays wherever it was parked.")
    else:
        log("GIMBAL    : OFF. The camera looks wherever it is bolted, and "
            "the frame's angles ride as NULL rather than as zero.")
        if S.GIMBAL_POLICY_AIMS:
            # Not a comment on the contract - a statement about this
            # machine. The policy still emits its two aim columns and the
            # runtime still integrates them into a target; with no board
            # under it, `set_aim` is never called and the target goes
            # nowhere. The gimbal tail of the observation then reports a
            # camera that never moves, which is a real drive and a
            # perfectly readable one, so long as the log says so - and it
            # does, in `gimbal_contract` beside `gimbal_live`.
            log("            This checkpoint AIMS it, so its two aim "
                "outputs have nowhere to go and the gimbal dims will")
            log("            report a camera that never moves. Pass "
                "--gimbal PORT_OR_ENDPOINT to give them a board.")
    logger.event("config", node="v3", checkpoint=a.checkpoint,
                 # WHERE THIS DRIVE'S POSE CAME FROM. A wheel-only path and a
                 # FAST-LIO path are the same fields in the same log, and only
                 # one of them can be trusted past a few metres.
                 lidar=("none" if ctl.no_lidar else "fastlio"),
                 lidar_model=(None if ctl.no_lidar else a.lidar_model),
                 # WHICH OBSERVATION AND ACTION CONTRACT THIS DRIVE RAN
                 # UNDER, and where that was decided. Two checkpoints of the
                 # same width can be trained under different modes, and a
                 # drive taken under the wrong one looks exactly like a drive
                 # taken under the right one - which is the shape of every
                 # fault in CLAUDE.md 17.3 and 22.7, where a channel behaved
                 # one way in training and another on the tank and no log
                 # could say so.
                 gimbal_contract=gimbal_contract,
                 gimbal_contract_why=contract_why,
                 obs_dim=int(_RT3.OBS_DIM), n_act=int(_RT3.N_ACT),
                 cloud_voxel_m=(ctl.cloud.res if ctl.cloud else None),
                 dry_run=bool(a.dry_run), floor_z=("tracked" if a.floor_z is None
                                                   else float(a.floor_z)),
                 vel_from_wheels=ctl.vel_from_wheels,
                 vel_source=a.vel_source, pose_lead_s=ctl.pose_lead_s,
                 cmd_lead=not a.no_cmd_lead,
                 # WHICH LOOP this drive ran: the 2026-10-15 fix, or the old
                 # blocking one for a baseline. Two drives that differ only
                 # in this are otherwise the same log (CLAUDE.md 39.6).
                 blocking_loop=ctl.blocking_loop,
                 # WHICH observation contract this drive ran under. A log
                 # that cannot say whether 50 of its 258 input dims were
                 # live cannot be used to judge the driving - the same
                 # lesson `vsrc` records in CLAUDE.md 17.3, and the reason
                 # the floor-in-the-low-channel fault survived unnoticed.
                 low_channel=ctl.low_channel,
                 # Which CAMERA contract this drive ran under, for the same
                 # reason: a coloured room and an uncoloured one are the same
                 # log otherwise, and the extrinsic that produced the colour
                 # is not recoverable from the cloud afterwards.
                 camera=(a.camera or None),
                 camera_live=bool(ctl.camera is not None),
                 # Which twin server this drive's QR reads went to, and
                 # whether the reader actually started (it needs --camera).
                 twin=a.twin or None,
                 twin_live=bool(getattr(ctl.camera, "twin_tap", None)),
                 camera_mount=(ctl.camera.mount.as_dict()
                               if ctl.camera is not None else None),
                 clock_offset_ms=a.clock_offset_ms,
                 camera_record=(ctl.camera.recorder.root
                                if ctl.camera is not None
                                and ctl.camera.recorder is not None else None),
                 # WHICH GIMBAL CONTRACT THIS DRIVE RAN UNDER. A sweeping
                 # camera and a bolted one produce the same log otherwise,
                 # and the sweep is not recoverable from the cloud
                 # afterwards - the same reason `vsrc`, `low_channel` and
                 # `camera_live` are all here (CLAUDE.md 17.3, 22.7).
                 # `gimbal_measured` is the one that matters most: the limits
                 # and rates are PLACEHOLDERS until REALSENSE_PLAN 2.2 has
                 # been walked, so a drive taken under them covered the right
                 # bearings at the wrong speed.
                 gimbal=(a.gimbal or None),
                 gimbal_live=bool(ctl.gimbal is not None),
                 gimbal_limits=GB.limits_source(),
                 gimbal_measured=bool(GB.LIMITS_MEASURED),
                 gimbal_cruise_s=round(GB.sweep_period_s(
                     GB.SweepRegime.CRUISE), 3),
                 gimbal_scan_s=round(GB.sweep_period_s(
                     GB.SweepRegime.SCAN), 3),
                 scan_on_start=a.scan, **cfg.snapshot())

    server = TankServer(ctl.snapshots, ctl.commands, map_source=ctl.map_source,
                        host=a.host, port=a.port, token=a.token,
                        caps=dict(robot_caps(), policy=policy_kind,
                                  lidar=not ctl.no_lidar,
                                  cloud=cloud_caps(ctl.cloud),
                                  twin_port=twin_page_port(a)), log=log)
    server.start()
    # EVERY address, not one. The console binds 0.0.0.0 and has always been
    # reachable on all of them; it used to advertise only the address the
    # kernel would SOURCE internet traffic from, which on a machine running
    # Tailscale is the TUNNEL. So the banner named the slow path and said
    # nothing about the LAN the laptop was sitting on, and the LAN address
    # looked broken when there was never anything wrong with it.
    _urls = server.urls()
    print("\n  OPEN THIS ON YOUR LAPTOP OR PHONE:")
    for _u, _label in _urls:
        print(f"      {_u:<34}  ({_label})")
    if len(_urls) > 1:
        print("  All of them work. The LAN one is direct; Tailscale goes "
              "through the tunnel,\n  so it is slower and it needs tailscaled "
              "up on both ends.")
    print()
    # NOT A STATUS. This is a one-shot banner printed before the loop even
    # starts, so it used to announce "waiting for odometry" over the top of a
    # run whose odometry was already live and whose launcher had just said so
    # three lines earlier. Phrased as the instruction it actually is.
    if not ctl.no_lidar:
        print("  if nothing happens: the L2 node must be started BEFORE "
              "FAST-LIO,\n  or FAST-LIO stalls at 'Node init finished' and "
              "never recovers.\n")

    # THE SIGTERM HOLE, CLOSED 2026-11-05 (CLAUDE.md 40, 44.1). With no handler,
    # SIGTERM killed the node without act.stop(), and the board holds its last
    # speed with no timeout (16.12): only Ctrl-C reached the clean stop. A
    # dropped ssh session sends SIGHUP, which did the same. Both now take the
    # Ctrl-C path: stop() ends the loop at its next step, 20 ms at 50 Hz, and
    # ctl.run()'s finally writes the stop. The flag is set BEFORE anything is
    # printed, because after a hangup stdout is a dead terminal and a print can
    # raise; the stop must not depend on it.
    import signal as _signal

    def _stop_on_signal(signum, _frame):
        ctl.stop()
        try:
            print(f"\n  {_signal.Signals(signum).name}: stopping the AMR", flush=True)
        except OSError:
            pass

    for _sig in (_signal.SIGTERM, _signal.SIGHUP):
        _signal.signal(_sig, _stop_on_signal)

    try:
        reason = ctl.run()
    finally:
        server.stop()
        logger.close()
        if ctl.camera is not None:
            ctl.camera.close()
            if getattr(ctl.camera, "twin_tap", None) is not None:
                ctl.camera.twin_tap.close()
        # PARK ON THE WAY OUT, and after the camera has stopped reading the
        # ring. `GimbalWorker.close` parks and closes the port on the worker
        # thread, bounded by the park's own confirm deadline plus a margin,
        # and it never raises: a shutdown path that throws is worse than one
        # that fails (CLAUDE.md 16.12). The thread is a daemon, so a wedged
        # USB device delays this and cannot prevent it.
        if ctl.gimbal is not None:
            ctl.gimbal.close()
        if ctl.cloud is not None:
            ctl.cloud.close()
        src.shutdown()
    print(f"\n  stopped: {reason} after {ctl.step} steps")
    return 0


if __name__ == "__main__":
    # THE EXIT CRASH (MID360_PLAN 8.10): after a normal stop the interpreter
    # aborted with "_enter_buffered_busy" and dumped core, because a daemon
    # thread still held stdout's lock while Python tore stdout down. By here
    # the motors are stopped and every log is closed, so leave without that
    # teardown. Only when run as a program: tests that import main() keep a
    # normal return.
    _rc = main()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    os._exit(_rc or 0)
