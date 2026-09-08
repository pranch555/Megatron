"""sim/gimbal_sim.py - gimbal.py's arithmetic, batched in torch. NOTHING ELSE.

WHY THIS FILE EXISTS AND WHY IT IS DANGEROUS
--------------------------------------------
`gimbal.py` is the ONE definition of the pan-tilt: scalar, numpy, and imported
by the Jetson. It cannot be used directly inside `sim/tank_task.py`, because
that steps 4096 environments 50 times a second and a python loop over
`gimbal.step_towards` would be four thousand function calls per body step.

So the arithmetic is ported to torch here. That port is EXACTLY the failure
mode CLAUDE.md section 22 is about: two implementations of one quantity, one
in training and one on the robot, drifting apart while both look correct.
Fifty of 258 observation dims were a constant in training and a permanent
hazard field on the robot, and it cost two weeks.

TWO STRUCTURAL DEFENCES, and neither is a comment asking people to be careful.

  1. NOT ONE CONSTANT IS COPIED. Every limit, rate, tilt angle and sweep
     waypoint table is read from the `gimbal` module AT CALL TIME - see
     `_L()` below. `gimbal.load_calibration()` rebinds those module globals
     when a bench file lands, and this file follows the rebinding without
     being touched. The only thing that CAN differ between the two files is
     therefore the arithmetic itself.

  2. THE ARITHMETIC IS PINNED NUMERICALLY. `sim/tests/test_tank_task.py`
     group 15 drives random states, targets, actions and times through both
     implementations and asserts they agree - in float64 to 1e-9, which
     tests the FORMULAE, and again in the float32 the simulator actually
     carries, which tests what training will really see. A parity check is
     the only thing that stops a port drifting; a shared docstring is not.

WHAT IS DELIBERATELY NOT HERE. No servo, no serial, no policy, no reward, no
task state. This module is stateless: every function takes tensors and returns
tensors. `tank_task` owns the per-env angles, and `gimbal.py` owns the
meaning of every number in them.

SIGNS, so nobody has to go and look them up: pan is LEFT-POSITIVE (CCW from
above, the same sense as the robot's yaw), tilt is DOWN-POSITIVE. Both match
`colour_fusion.camera_to_odom`. `gimbal.py`'s module docstring is the
authority and it names the one place in the repo that holds the opposite tilt
convention.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gimbal as G                                          # noqa: E402
from gimbal import (GIMBAL_OBS_N, SweepRegime, regime_for,   # noqa: E402,F401
                    ALERT_CLOSE_NORM, ALERT_ON_RAYS, ALERT_OFF_RAYS)


def close_ray_count(rays_norm: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
    """`gimbal.close_ray_count`, batched. (B, N_ALL) -> (B,) long.

    Same comparison, same validity gate, same constant. Pinned against the
    scalar version by verify_fixlists, for the reason the whole of this module
    exists: a batched reimplementation that drifts from its scalar original is
    section 22 with a new sensor attached.
    """
    return ((rays_norm < ALERT_CLOSE_NORM) & (valid > 0.5)).sum(dim=1)


def tight_for(n_close: torch.Tensor, was_tight: torch.Tensor) -> torch.Tensor:
    """`gimbal.tight_for`, batched. Both args (B,), returns (B,) bool.

    The latch is per env and lives in the CALLER's state, not here, so 4096
    environments cannot share one bool - which is the failure the scalar
    version's docstring names.
    """
    return torch.where(was_tight,
                       n_close > ALERT_OFF_RAYS,
                       n_close >= ALERT_ON_RAYS)

# The number of ACTION columns the gimbal takes when the policy aims it.
#
# DERIVED, not typed twice: it is the number of action arguments
# `gimbal.action_to_target(state, a_pan, a_tilt)` accepts beyond the state,
# and `verify_fixlists_OBSWIRE` re-derives it from that signature with
# `inspect` rather than trusting this line. Two axes, two servos, two
# commands - and CLAUDE.md 17.8 is the matching argument for the drive half:
# "A two-motor tank has exactly two controls... there is no third to add."
N_GIMBAL_ACT = 2

# Cache of (times, pans) as torch tensors, keyed on the IDENTITY of the numpy
# arrays `gimbal._TABLE` currently holds plus the device and dtype. A bench
# calibration rebuilds those arrays, so the identity changing is exactly the
# signal that the cache is stale. Keying on the VALUES would be slower and
# keying on nothing would silently serve a pre-calibration sweep forever.
_TABLE_CACHE: dict = {}


def _L():
    """Every limit, read from `gimbal` AT CALL TIME.

    Not cached, not copied, not defaulted. `gimbal._apply_limits` rebinds
    these module globals when `load_calibration` finds a bench file, so
    reading them here is what makes a calibration reach the simulator without
    this file being edited. The lookups are a handful of python attribute
    reads per CALL, not per element, so they cost nothing against a march
    over thousands of environments.
    """
    return (G.PAN_MIN_DEG, G.PAN_MAX_DEG, G.TILT_MIN_DEG, G.TILT_MAX_DEG,
            G.MAX_PAN_RATE_DPS, G.MAX_TILT_RATE_DPS)


def _table(regime: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    times_np, pans_np, _cov = G._TABLE[int(regime)]
    key = (int(regime), id(times_np), str(device), str(dtype))
    got = _TABLE_CACHE.get(key)
    if got is None:
        got = (torch.as_tensor(times_np, dtype=dtype, device=device),
               torch.as_tensor(pans_np, dtype=dtype, device=device))
        _TABLE_CACHE[key] = got
    return got


def clamp(pan_deg: torch.Tensor, tilt_deg: torch.Tensor
          ) -> Tuple[torch.Tensor, torch.Tensor]:
    """`gimbal.clamp`, elementwise. Pan CLAMPS rather than wrapping, which is
    `gimbal.GimbalLimits.pan_min_deg`'s decision and its reasoning: commanding
    through a hard stop that exists is destructive, refusing to cross one that
    does not merely costs coverage, and which of the two this gimbal has is
    not yet known."""
    pmin, pmax, tmin, tmax, _pr, _tr = _L()
    return (pan_deg.clamp(pmin, pmax), tilt_deg.clamp(tmin, tmax))


def _sweep_one(t_s: torch.Tensor, regime: int) -> Tuple[torch.Tensor,
                                                        torch.Tensor]:
    """One regime's trajectory, evaluated for the whole batch."""
    times, pans = _table(regime, t_s.device, t_s.dtype)
    period = times[-1]
    u = torch.remainder(t_s, period)
    # `side="right"` in numpy is `right=True` here, and the clamp to
    # [1, len-1] is gimbal.sweep_angles' own, kept identical so a time
    # landing exactly on a waypoint picks the same segment on both sides.
    i = torch.searchsorted(times, u.contiguous(), right=True)
    i = i.clamp(1, times.numel() - 1)
    t0, t1 = times[i - 1], times[i]
    p0, p1 = pans[i - 1], pans[i]
    dt = t1 - t0
    f = torch.where(dt <= 0, torch.zeros_like(dt), (u - t0) / dt.clamp(min=1e-30))
    pan = p0 + f * (p1 - p0)

    pmin, pmax, _tmin, _tmax, _pr, _tr = _L()
    if int(regime) == int(SweepRegime.SCAN):
        tilt = torch.full_like(pan, G.SCAN_TILT_DOWN_DEG)
    else:
        span = max(pmax, -pmin)
        frac = (torch.zeros_like(pan) if span <= 0.0
                else (pan.abs() / span).clamp(max=1.0))
        tilt = G.SWEEP_TILT_FRONT_DEG + frac * (G.SWEEP_TILT_REAR_DEG
                                                - G.SWEEP_TILT_FRONT_DEG)
    return clamp(pan, tilt)


def sweep_angles(t_s: torch.Tensor,
                 regime: Optional[torch.Tensor] = None
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """`gimbal.sweep_angles`, batched. `regime` is a (B,) long tensor of
    `SweepRegime` values, or None for all-CRUISE.

    BOTH REGIMES ARE EVALUATED AND THEN SELECTED, rather than branching per
    env. The tables hold 17 and 4 waypoints, so evaluating the unused one
    costs two gathers over the batch; branching would cost a boolean-mask
    index, which is the allocator pattern that fragmented memory and OOM'd a
    4096-env run (`sim_grid.camera_buffers`' own note). It also keeps the
    result independent of how the batch happens to be split, which a masked
    write does not guarantee for free.
    """
    pan_c, tilt_c = _sweep_one(t_s, int(SweepRegime.CRUISE))
    if regime is None:
        return pan_c, tilt_c
    scan = (regime == int(SweepRegime.SCAN))
    pan_s, tilt_s = _sweep_one(t_s, int(SweepRegime.SCAN))
    return (torch.where(scan, pan_s, pan_c), torch.where(scan, tilt_s, tilt_c))


def step_towards(pan_deg: torch.Tensor, tilt_deg: torch.Tensor,
                 target_pan_deg: torch.Tensor, target_tilt_deg: torch.Tensor,
                 dt_s: float) -> Tuple[torch.Tensor, torch.Tensor,
                                       torch.Tensor, torch.Tensor]:
    """`gimbal.step_towards`, batched. Returns (pan, tilt, pan_rate, tilt_rate).

    THE RETURNED RATES ARE ACHIEVED, NOT COMMANDED, and that is the whole
    point of returning them at all. CLAUDE.md 17.3: on the robot `obs[13]`
    and `obs[14]` were a first-order lag on the last COMMANDED wheel speeds,
    so the policy's sense of its own rotation was "a 0.986x echo of its own
    command, by construction" - it could not disagree with itself about a
    slipping track, and it trained against exact truth and deployed against
    the echo. A gimbal reporting its commanded rate while jammed against a
    stop hands the policy the identical lie, so both implementations divide
    the motion that ACTUALLY happened by dt.

    `dt_s <= 0` returns the same angles with zero rates: no time passed, so
    nothing moved and there is no rate to divide out. Same as the scalar.
    """
    p_now, t_now = clamp(pan_deg, tilt_deg)
    if dt_s <= 0.0:
        return p_now, t_now, torch.zeros_like(p_now), torch.zeros_like(t_now)

    _pmin, _pmax, _tmin, _tmax, pan_rate, tilt_rate = _L()
    p_tgt, t_tgt = clamp(target_pan_deg, target_tilt_deg)
    dp_max = pan_rate * dt_s
    dt_max = tilt_rate * dt_s
    dp = (p_tgt - p_now).clamp(-dp_max, dp_max)
    dtil = (t_tgt - t_now).clamp(-dt_max, dt_max)
    p_new, t_new = clamp(p_now + dp, t_now + dtil)
    return p_new, t_new, (p_new - p_now) / dt_s, (t_new - t_now) / dt_s


def action_to_target(pan_deg: torch.Tensor, tilt_deg: torch.Tensor,
                     a_pan: torch.Tensor, a_tilt: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """`gimbal.action_to_target`, batched.

    A RATE COMMAND, NOT A POSITION COMMAND, integrated over exactly one
    policy period: `target = angle_now + a * MAX_RATE * POLICY_DT_S`. At
    a = 0 the target is where the gimbal already is, so a zero action means
    HOLD and not "return to centre". `gimbal.action_to_target`'s docstring
    carries the full argument; this is the same two lines in torch.

    POLICY_DT_S is read from `gimbal`, which mirrors `S.POLICY_DT` and is
    pinned equal to it by verify_fixlists 30. Reading it from `gimbal` rather
    than from `S` here is deliberate: this function must produce the same
    target as the Jetson's, and the Jetson's uses `gimbal`'s copy.
    """
    _pmin, _pmax, _tmin, _tmax, pan_rate, tilt_rate = _L()
    pan = pan_deg + a_pan * (pan_rate * G.POLICY_DT_S)
    tilt = tilt_deg + a_tilt * (tilt_rate * G.POLICY_DT_S)
    return clamp(pan, tilt)


def obs_block(pan_deg: torch.Tensor, tilt_deg: torch.Tensor,
              pan_rate_dps: torch.Tensor, tilt_rate_dps: torch.Tensor
              ) -> torch.Tensor:
    """`gimbal.obs_block`, batched. (B, GIMBAL_OBS_N), every entry in [-1, 1].

    Layout is gimbal.py's and GIMBAL_OBS_N is `len()` of ITS function, so
    adding an entry there widens this automatically and the parity test
    fails until this follows:

        0  sin(pan)          left-positive, wraps cleanly
        1  cos(pan)          +1 dead ahead, -1 dead astern
        2  tilt, normalised  -1 fully up, +1 fully down
        3  pan rate / ceiling
        4  tilt rate / ceiling

    PAN IS SIN AND COS, NEVER A RAW ANGLE, because pan wraps: +179 and -179
    are two degrees apart and a normalised angle reports them 1.99 apart
    across a boundary the hardware does not have. CLAUDE.md 14.1 is this repo
    shipping exactly that - obs 6/7 carried a world-frame yaw into a
    robot-frame vector, and the test that passed asserted sin^2 + cos^2 = 1,
    which is true in either frame.
    """
    _pmin, _pmax, tmin, tmax, pan_rate, tilt_rate = _L()
    pan = torch.deg2rad(pan_deg)
    mid = 0.5 * (tmin + tmax)
    half = 0.5 * (tmax - tmin)
    out = torch.stack([
        torch.sin(pan),
        torch.cos(pan),
        ((tilt_deg - mid) / half).clamp(-1.0, 1.0),
        (pan_rate_dps / pan_rate).clamp(-1.0, 1.0),
        (tilt_rate_dps / tilt_rate).clamp(-1.0, 1.0),
    ], dim=-1)
    if out.shape[-1] != GIMBAL_OBS_N:
        # Not defensive noise: this fires the moment somebody adds an entry
        # to gimbal.obs_block and does not add it here, which is the precise
        # way a two-implementation contract goes wrong.
        raise AssertionError(
            f"gimbal.obs_block has {GIMBAL_OBS_N} entries and this port "
            f"builds {out.shape[-1]}. Port the new entry.")
    return out


__all__ = ["clamp", "sweep_angles", "step_towards", "action_to_target",
           "obs_block", "regime_for", "SweepRegime", "GIMBAL_OBS_N",
           "close_ray_count", "tight_for",
           "N_GIMBAL_ACT"]
