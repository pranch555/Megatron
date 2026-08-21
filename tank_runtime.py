"""Self-contained hierarchical policy runtime for the Jetson Orin Nano.

This file is the deployment twin of the Isaac Lab training stack. It has NO
Isaac Sim, Isaac Lab, rsl_rl or warp dependency: only torch. It loads the two
rsl_rl checkpoints directly and reproduces the sim control path bit for bit.

    goal (dist, bearing)  ->  NAVIGATOR (25-dim)  ->  v_cmd, w_cmd
                          ->  EMA filter (alpha 0.8)
                          ->  FROZEN DRIVER (28-dim)  ->  wheel targets rad/s

===========================================================================
UNITS AND SIGNS CONTRACT - THIS DOCSTRING IS AUTHORITATIVE
===========================================================================

TankPolicy.step() inputs, all in the robot body frame unless stated:

  dist     float, metres, straight-line distance from the robot origin to the
           goal in the XY plane. Always >= 0.

  bearing  float, radians, direction to the goal in the ROBOT frame.
           bearing = atan2(goal_y - robot_y, goal_x - robot_x) - yaw
           0 = dead ahead, +ve = goal is to the LEFT (counter-clockwise).
           Does NOT need wrapping to [-pi, pi]: only sin and cos are used,
           so any co-terminal value gives identical results.

  v        float, m/s, body-frame FORWARD linear velocity. +ve = driving
           forward. This is root_lin_vel_b[0] in sim, and the x component of
           the FAST-LIO2 body-frame velocity on hardware.

  w        float, rad/s, yaw rate. +ve = turning LEFT (counter-clockwise,
           right-hand rule about +Z up). This is root_ang_vel_b[2] in sim.

  jl, jr   float, rad/s, MEAN measured angular velocity of the two LEFT and
           the two RIGHT wheel joints respectively. +ve = the wheel rotates
           in the direction that drives the robot forward. On hardware these
           come from differentiating the Hiwonder encoder totals; see
           MotorBridge.read_wheel_speeds().

  rays     sequence of 16 floats, metres. rays[0] points dead ahead, indices
           advance COUNTER-CLOCKWISE in 22.5 degree steps (rays[4] = left,
           rays[8] = behind, rays[12] = right). Each value is the distance to
           the nearest obstacle in that sector, clipped to 3.0 m. A sector
           with nothing in it reads 3.0.

           IMPORTANT: in training the rays refresh at 10 Hz and are HELD for
           5 control steps. Feed the latest occupancy-grid extractor output
           every step and let it naturally repeat while the extractor is
           between updates. Do NOT interpolate or re-sample per step, and do
           NOT add noise: training noise (sigma 0.05 m) modelled the real
           sensor, which now supplies its own.

           The rays must be the COLUMN MINIMUM over the 0.07-0.50 m height
           band above the floor, matching the sim band. Everything that can
           be collided with must be ray-visible; that invariant is what the
           policy was trained against.

Returns:

  (wl, wr)  tuple of floats, rad/s, commanded angular velocity for the LEFT
            and RIGHT wheel pair. Range is +-18.0 rad/s (MAX_WHEEL_SPEED).
            +ve drives that side forward. Feed straight into
            MotorBridge.set_wheel_speeds(wl, wr).

Call step() at 50 Hz. The internal EMA and the 5-step driver history are both
tuned for that rate; running at another rate silently changes the dynamics
the driver was trained on.

State: step() mutates internal state (EMA command, action history, driver
history). Call reset() whenever the control loop is (re)started, the robot is
picked up, or the estop is released, so stale history does not leak in.

===========================================================================

Checkpoints (keepers, do not substitute without re-verifying):
  driver : C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt
  nav    : C:/IsaacLab/logs/tank_room/2026-08-07_17-19-43/model_3798.pt

Verified in tests/test_runtime.py against the sim's own obstacle_math.py in
closed loop.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Contract constants. These MUST match tank_obstacle_env.py BLOCK 2 exactly.
# Changing any of them invalidates the trained checkpoints.
# ---------------------------------------------------------------------------
CONTROL_HZ = 50.0          # control rate the whole stack assumes
CONTROL_DT = 1.0 / CONTROL_HZ

V_MAX = 0.5                # m/s, forward only, no reverse
W_MAX = 0.6                # rad/s
EMA_ALPHA = 0.8            # cmd = alpha * cmd_prev + (1 - alpha) * target
MAX_WHEEL_SPEED = 18.0     # rad/s, driver output scale

RAY_COUNT = 16
RAY_MAX = 3.0              # m, ray clip range
RAY_HOLD_STEPS = 5         # rays refresh at 50 / 5 = 10 Hz (caller managed)

ARRIVAL_RADIUS = 0.15      # m, goal counts as reached
ROBOT_RADIUS = 0.18        # m, footprint circle - CONFIRM against real tank

NAV_OBS_DIM = 25
DRIVER_OBS_DIM = 28
HIST_LEN = 5


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_actor(ckpt_path: str, in_dim: int, device: str = "cpu") -> nn.Sequential:
    """Rebuild an rsl_rl actor MLP (in_dim-128-128-64-2, ELU) from a checkpoint.

    Mirrors FrozenDriver in C:/tank_rl/obstacle_math.py: load with
    weights_only=False, keep only "actor."-prefixed keys with the prefix
    stripped, and load strict=True so any layout mismatch fails loudly at
    startup rather than silently mis-driving the robot.
    """
    net = nn.Sequential(
        nn.Linear(in_dim, 128), nn.ELU(),
        nn.Linear(128, 128), nn.ELU(),
        nn.Linear(128, 64), nn.ELU(),
        nn.Linear(64, 2),
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ckpt:
        raise KeyError(
            f"{ckpt_path} has no 'model_state_dict' key (found {list(ckpt.keys())}). "
            "That is not an rsl_rl checkpoint."
        )
    sd = ckpt["model_state_dict"]
    actor_sd = {k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise KeyError(f"{ckpt_path} contains no 'actor.*' keys.")
    got_in = actor_sd["0.weight"].shape[1]
    if got_in != in_dim:
        raise ValueError(
            f"{ckpt_path} actor expects a {got_in}-dim observation but this code "
            f"is built for {in_dim}. Wrong checkpoint for this slot."
        )
    net.load_state_dict(actor_sd, strict=True)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


# ---------------------------------------------------------------------------
# 28-dim driver observation buffer (single robot)
# ---------------------------------------------------------------------------

class DriverObsBuffer:
    """Builds the frozen driver's 28-dim observation, bit for bit.

    Layout, matching obstacle_math.DriverObsBuffer exactly:
      [ cmd_v, cmd_w, v, w, jl/18, jr/18, prev_action(2),
        history 5 x (action(2), v, w) flattened OLDEST FIRST ]

    build() must be called BEFORE push() each control step.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.hist = torch.zeros(1, HIST_LEN, 4, device=device)
        self.prev_action = torch.zeros(1, 2, device=device)

    def reset(self) -> None:
        self.hist.zero_()
        self.prev_action.zero_()

    def build(self, cmd_v, cmd_w, v, w, jl, jr, max_wheel_speed: float) -> torch.Tensor:
        return torch.cat(
            [
                cmd_v.unsqueeze(1),
                cmd_w.unsqueeze(1),
                v.unsqueeze(1),
                w.unsqueeze(1),
                (jl / max_wheel_speed).unsqueeze(1),
                (jr / max_wheel_speed).unsqueeze(1),
                self.prev_action,
                self.hist.reshape(1, -1),
            ],
            dim=1,
        )

    def push(self, action: torch.Tensor, v: torch.Tensor, w: torch.Tensor) -> None:
        self.hist = torch.roll(self.hist, shifts=-1, dims=1)
        self.hist[:, -1, 0:2] = action
        self.hist[:, -1, 2] = v
        self.hist[:, -1, 3] = w
        self.prev_action = action.clone()


# ---------------------------------------------------------------------------
# The deployed policy
# ---------------------------------------------------------------------------

class TankPolicy:
    """Navigator + frozen driver, matching the sim control path exactly.

    Ordering note (this is the part that is easy to get wrong):
    in Isaac Lab the observation handed to the navigator at step N+1 already
    contains the EMA command and the navigator action produced at step N.
    So within one step() call the sequence is

        1. build the 25-dim nav obs from the CURRENT measurement plus the
           cmd / prev_action left over from the previous call
        2. run the navigator, clamp to [-1, 1]
        3. update the EMA command and prev_action with this step's action
        4. build the 28-dim driver obs from the JUST-UPDATED command and the
           SAME v, w, jl, jr measurement
        5. run the driver, clamp to [-1, 1], push to history, scale by 18

    Step 4 reusing the same measurement is deliberate: in sim both the nav obs
    and the driver obs are read at the same instant, before the physics step.
    """

    def __init__(self, driver_ckpt: str, nav_ckpt: str, device: str = "cpu"):
        self.device = device
        self.driver = load_actor(driver_ckpt, DRIVER_OBS_DIM, device)
        self.nav = load_actor(nav_ckpt, NAV_OBS_DIM, device)
        self.dbuf = DriverObsBuffer(device)
        self.cmd = torch.zeros(1, 2, device=device)
        self.prev_nav_action = torch.zeros(1, 2, device=device)
        self.last: dict = {}
        self.n_steps = 0

    def reset(self) -> None:
        """Clear all recurrent state. Call on start, estop release, or pickup."""
        self.dbuf.reset()
        self.cmd.zero_()
        self.prev_nav_action.zero_()
        self.last = {}
        self.n_steps = 0

    @torch.no_grad()
    def step(
        self,
        dist: float,
        bearing: float,
        v: float,
        w: float,
        jl: float,
        jr: float,
        rays: Sequence[float],
    ) -> tuple[float, float]:
        """One 50 Hz control step. See the module docstring for the contract."""
        dev = self.device

        r = torch.as_tensor(rays, dtype=torch.float32, device=dev).reshape(1, RAY_COUNT)
        r = r.clamp(0.0, RAY_MAX)

        # 1. navigator observation
        head = torch.tensor(
            [[float(dist), math.sin(bearing), math.cos(bearing), float(v), float(w)]],
            dtype=torch.float32, device=dev,
        )
        nav_obs = torch.cat([head, self.cmd, self.prev_nav_action, r / RAY_MAX], dim=1)

        # 2. navigator
        a = self.nav(nav_obs).clamp(-1.0, 1.0)

        # 3. EMA command update, then remember this action for the next obs
        target_v = (a[:, 0] + 1.0) * 0.5 * V_MAX     # [0, V_MAX], no reverse
        target_w = a[:, 1] * W_MAX
        target = torch.stack((target_v, target_w), dim=1)
        self.cmd = EMA_ALPHA * self.cmd + (1.0 - EMA_ALPHA) * target
        self.prev_nav_action = a.clone()

        # 4. driver observation from the same measurement
        vt = torch.tensor([float(v)], dtype=torch.float32, device=dev)
        wt = torch.tensor([float(w)], dtype=torch.float32, device=dev)
        jlt = torch.tensor([float(jl)], dtype=torch.float32, device=dev)
        jrt = torch.tensor([float(jr)], dtype=torch.float32, device=dev)
        dobs = self.dbuf.build(
            self.cmd[:, 0], self.cmd[:, 1], vt, wt, jlt, jrt, MAX_WHEEL_SPEED
        )

        # 5. driver
        wheel = self.driver(dobs).clamp(-1.0, 1.0)
        self.dbuf.push(wheel, vt, wt)
        out = wheel * MAX_WHEEL_SPEED

        wl = float(out[0, 0])
        wr = float(out[0, 1])
        self.n_steps += 1
        self.last = {
            "nav_obs": nav_obs[0].tolist(),
            "nav_action": a[0].tolist(),
            "cmd_v": float(self.cmd[0, 0]),
            "cmd_w": float(self.cmd[0, 1]),
            "driver_obs": dobs[0].tolist(),
            "wheel_norm": wheel[0].tolist(),
            "wl": wl,
            "wr": wr,
        }
        return wl, wr

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def goal_polar(robot_x: float, robot_y: float, yaw: float,
                   goal_x: float, goal_y: float) -> tuple[float, float]:
        """Convert an odom-frame goal into the (dist, bearing) step() expects.

        yaw is the robot heading in the same odom frame, radians, CCW positive.
        """
        dx = goal_x - robot_x
        dy = goal_y - robot_y
        return math.hypot(dx, dy), math.atan2(dy, dx) - yaw

    @staticmethod
    def arrived(dist: float) -> bool:
        return dist < ARRIVAL_RADIUS
