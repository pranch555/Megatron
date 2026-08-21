"""tank_runtime_v2.py - the deployed side of the 144-dim v2 policy.

ONE network, not two. The Task A driver is gone: the Hiwonder board closes its
own wheel-speed loop to 1%, which is the job that network did. So the chain is

    [two waypoints] + [32 rays] + [32 validity] + [32 previous rays]
        + [32 LOW-obstacle ranges]
        -> policy -> (v_cmd, w_cmd) -> arithmetic -> wheel rad/s

Constants are IMPORTED from sim/tank_spec_sim.py rather than copied. That file
imports only `math`, so it costs nothing here, and it removes the class of bug
where a deployed constant silently drifts from the one the policy trained on.

STATE AND ORDERING - this is the part that is easy to get subtly wrong.

`sim/tank_task.py.step()` returns the observation at the END of the step, so
the vector the policy consumes carries:

    idx 12,13   cmd_v / cmd_w AFTER the previous step's EMA update
    idx 14,15   the PREVIOUS step's raw action
    idx 16..47  the most recent ray refresh
    idx 80..111 the refresh before that
    idx 112..143 the low-obstacle channel, normalised by 1.5 m not 3.0

so `step()` here builds the observation from current state FIRST, runs the
network, and only then folds the new action into the EMA and into
`prev_action`. Doing the EMA before the forward pass would feed the policy a
command it has not chosen yet, which no amount of testing on a bench would
make obvious.

Rays are pushed separately by `push_scan()` at the real cloud cadence (~12 Hz)
rather than every control step. That is what makes idx 80..111 a genuine
previous-refresh frame: stacked per 50 Hz step the two frames are nearly
identical and carry no motion signal at all.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim"))
import tank_spec_sim as S                                   # noqa: E402

OBS_DIM = 144                      # 112 + 32 low-obstacle ranges
N_RAYS = S.N_RAYS
LOOKAHEADS_M = (0.5, 1.2)          # sim/tank_task.py LOOKAHEADS_M


def build_actor() -> nn.Sequential:
    """144-128-128-64-2, ELU. Matches the rsl_rl actor the checkpoints hold."""
    return nn.Sequential(
        nn.Linear(OBS_DIM, 128), nn.ELU(),
        nn.Linear(128, 128), nn.ELU(),
        nn.Linear(128, 64), nn.ELU(),
        nn.Linear(64, 2),
    )


def load_actor(ckpt_path: str, device: str = "cpu") -> nn.Sequential:
    """Load an rsl_rl checkpoint, keeping only the actor.

    `weights_only=False` is required for rsl_rl checkpoints - a long-standing
    quirk recorded in CLAUDE.md section 2.
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck)
    actor_sd = {k[len("actor."):]: v for k, v in sd.items()
                if k.startswith("actor.")}
    if not actor_sd:
        raise ValueError(f"{ckpt_path} holds no actor.* weights")
    net = build_actor()
    net.load_state_dict(actor_sd, strict=True)      # strict: shape drift is fatal
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def cmd_to_wheels(v: float, w: float,
                  track_width: float = S.TRACK_WIDTH_EFF_M,
                  wheel_radius: float = S.WHEEL_RADIUS_M,
                  wheel_max: float = S.WHEEL_MAX_RADPS) -> Tuple[float, float]:
    """(v, w) -> (left, right) wheel rad/s, saturation included.

    Saturation scales BOTH wheels by one factor. Clipping each wheel
    independently silently straightens out turns exactly when the robot is
    moving fastest, which is what killed steering on hardware - see CLAUDE.md
    section 11.5.
    """
    half = 0.5 * track_width
    wl = (v - w * half) / wheel_radius
    wr = (v + w * half) / wheel_radius
    peak = max(abs(wl), abs(wr))
    if peak > wheel_max:
        s = wheel_max / max(peak, 1e-9)
        wl, wr = wl * s, wr * s
    return wl, wr


class TankPolicyV2:
    """Stateful 50 Hz runtime for the v2 policy.

    Units and signs, which are the contract:
      pose      (x, y, yaw) in the odom frame, metres, yaw radians CCW+
      waypoints world-frame (x, y), from wavefront.waypoints()
      v         body forward velocity, m/s
      w         yaw rate, rad/s, CCW positive
      rays      (32,) metres, index 0 dead ahead, advancing CCW
      valid     (32,) bool or 0/1
      low       (32,) metres, nearest thing below the band, clipped 1.5 m
    """

    def __init__(self, ckpt_path: str, device: str = "cpu"):
        self.device = device
        self.net = load_actor(ckpt_path, device)
        self.reset()

    def reset(self) -> None:
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        # Sim boots both frames at 1.0, i.e. normalised RAY_MAX, with nothing
        # yet observed. Matching that matters: the real grid needs 5.54 s to
        # fill, so the first seconds of a drive genuinely are this state.
        self.rays_n = np.ones(N_RAYS, dtype=np.float32)
        self.prev_rays_n = np.ones(N_RAYS, dtype=np.float32)
        self.valid = np.zeros(N_RAYS, dtype=np.float32)
        # 1.0 means "nothing low within 1.5 m", which is the right boot state
        self.low_n = np.ones(N_RAYS, dtype=np.float32)
        self.n_scans = 0

    # -- sensing ------------------------------------------------------------

    def push_scan(self, rays_m: Sequence[float], valid: Sequence[bool],
                  low_m: Optional[Sequence[float]] = None) -> None:
        """Fold one ray refresh in, at the cloud cadence. Not every step.

        `low_m` is the low-obstacle channel in metres, normalised by 1.5 m
        rather than 3.0. Omitting it holds the previous frame, which is the
        right behaviour for a scan that produced no usable floor returns.
        """
        r = np.asarray(rays_m, dtype=np.float32)
        if r.shape != (N_RAYS,):
            raise ValueError(f"rays must be ({N_RAYS},), got {r.shape}")
        self.prev_rays_n = self.rays_n
        self.rays_n = np.clip(r / S.RAY_MAX_M, 0.0, 1.0).astype(np.float32)
        self.valid = np.asarray(valid, dtype=np.float32).reshape(N_RAYS)
        if low_m is not None:
            lo = np.asarray(low_m, dtype=np.float32).reshape(N_RAYS)
            self.low_n = np.clip(lo / S.LOW_RAY_MAX_M, 0.0, 1.0).astype(np.float32)
        self.n_scans += 1

    # -- observation --------------------------------------------------------

    def build_obs(self, pose, waypoints, v: float, w: float,
                  is_final: bool = False,
                  req_heading: Optional[float] = None) -> np.ndarray:
        """Assemble the 144-dim vector. Layout frozen; see sim/tank_task.py."""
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

        if req_heading is not None:
            o[6] = math.sin(req_heading)
            o[7] = math.cos(req_heading)
            o[8] = 1.0
        o[9] = 1.0 if is_final else 0.0

        o[10] = v / S.V_MAX
        o[11] = w / S.W_MAX
        o[12] = self.cmd_v / S.V_MAX
        o[13] = self.cmd_w / S.W_MAX
        o[14:16] = self.prev_action

        o[16:48] = self.rays_n
        o[48:80] = self.valid
        o[80:112] = self.prev_rays_n
        o[112:144] = self.low_n
        return o

    # -- step ---------------------------------------------------------------

    def act(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(self.device)
            a = self.net(t.unsqueeze(0)).squeeze(0).cpu().numpy()
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def step(self, pose, waypoints, v: float, w: float,
             is_final: bool = False,
             req_heading: Optional[float] = None) -> Tuple[float, float]:
        """One control step. Returns the EMA-filtered (v_cmd, w_cmd)."""
        obs = self.build_obs(pose, waypoints, v, w, is_final, req_heading)
        a = self.act(obs)

        # v is asymmetric on purpose: reverse exists for extraction, not travel
        v_target = a[0] * S.V_MAX if a[0] >= 0 else a[0] * abs(S.V_MIN)
        w_target = a[1] * S.W_MAX

        self.cmd_v = S.CMD_EMA * self.cmd_v + (1.0 - S.CMD_EMA) * float(v_target)
        self.cmd_w = S.CMD_EMA * self.cmd_w + (1.0 - S.CMD_EMA) * float(w_target)
        self.prev_action = a
        return self.cmd_v, self.cmd_w

    def step_wheels(self, *args, **kwargs) -> Tuple[float, float]:
        """`step()` then the wheel arithmetic. Returns (left, right) rad/s."""
        return cmd_to_wheels(*self.step(*args, **kwargs))


__all__ = ["TankPolicyV2", "build_actor", "load_actor", "cmd_to_wheels",
           "OBS_DIM", "N_RAYS", "LOOKAHEADS_M"]
