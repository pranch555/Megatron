"""sim_server.py - the whole console, driven by a fake tank, on any laptop.

    python sim_server.py

then open the URL it prints. No ROS, no I2C, no Jetson, no robot. It runs the
REAL `TankController`, the REAL policy checkpoint, the REAL occupancy grid,
planner, safety layer and web server, against a synthetic room and a kinematic
tank standing in for the hardware.

WHY THIS EXISTS. Every deployment defect in HANDOFF section 0 was found by
running the pipeline and measuring it, not by reading it. A console that can
only be exercised by carrying a tank into a room and starting three ROS nodes
gets exercised once. This one gets exercised every time anything changes.

WHAT IS REAL HERE AND WHAT IS NOT, because that distinction is the whole value:

  REAL   TankController, the mode arbiter, RuntimeConfig, the command set,
         world_map, world_planner, ray_extractor_v2, safety.py, the web server
         and every byte of the frontend
  FAKE   the room (procedurally drawn, not a scan), the LiDAR (a 2D ray cast
         extruded to the height of whatever it hit), and the chassis
         (first-order wheel lag into the measured yaw gain)

So this proves the SOFTWARE works end to end. It proves nothing about how the
policy behaves on a real floor, and it is not an evaluation harness - play_v2.py
and sim/room_eval.py are. Do not read a good drive here as a good drive there.

The LiDAR model does carry two real properties that matter to the UI, because
without them the validity flags and the map look better than they ever are:
the 157.5 deg REAR BLIND ARC of the 32 deg downward L2 mount, and range noise.

It also returns the FULL HEIGHT of what it hits, plus the floor between here
and there, because the console's cloud layer is a 3-D view and a room drawn as
three horizontal slices at 10, 22 and 34 cm cannot exercise it. None of those
extra points can reach the policy, for one of two reasons: the floor returns
sit below BAND_Z_MIN and are dropped by the `z_min <= z <= z_max` filter that
`OccupancyGridV2.update` and `_visibility` both apply, and the wall stripes
that DO fall inside the band share their XY with a band slice that is painted
unconditionally, so they paint a cell that was already painted. Corrected
2026-09-08: this used to read "every one of those extra points falls outside
the band", which was never quite true - stripes at 0.14 and 0.26 m were inside
the 0.35 lid as well, and 0.38 joined them when the lid went to 0.48. The
CONCLUSION was always right and is what tests/test_cloud_map.py measures bit
for bit rather than asserting in prose. See SimSource._structure.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Optional, Tuple

import numpy as np

from cloud_map import CloudMap, VOXEL_M as CLOUD_VOXEL_M
import control_node_v3 as _CN
from control_node_v3 import (MAP_DIR, TankController, checkpoint_gimbal_mode,
                             cloud_caps, forward_arc, robot_caps)
from ray_extractor_v2 import BAND_Z_MAX, BAND_Z_MIN
from tank_api import RuntimeConfig, deployed_ckpt_path
# `tank_runtime_v3` is NOT imported here, and that is load-bearing. It derives
# OBS_DIM and N_ACT from the gimbal flags AT IMPORT, so importing it in this
# header would freeze the console at 258 dims before anything had looked at
# the checkpoint - and a 263-dim gimbal policy would then fail to load and
# drop silently to StubPilot. control_node_v3 solved this with a deferred
# bind (its `bind_runtime`/PEP 562 `__getattr__`); this file uses the same
# one rather than growing a second copy of the mechanism.
from webserver import TankServer
from world_map import WorldMap

import sys                                                        # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim"))
import tank_spec_sim as S                                         # noqa: E402

# TANK_SPEC: the L2 is mounted 32 deg down, and the accepted price is a
# 157.5 deg blind arc behind. 360 - 157.5 = 202.5 deg of usable fan.
FOV_DEG = 202.5
SENSOR_FORWARD_M = 0.0575          # sim_grid.SENSOR_FORWARD_OFFSET_M
LIDAR_HZ = 12.0                    # what FAST-LIO republishes at
ODOM_HZ = 12.0                     # FAST-LIO's real pose rate, not the loop's
RANGE_SIGMA_M = 0.01
SCAN_BEAMS = 540
BAND_HEIGHTS = (0.10, 0.22, 0.34)  # the three slices the sim band uses

# The cloud layer's half of the fake LiDAR. None of this reaches the policy:
# what it puts outside the 0.07-0.48 m band is dropped by the filter
# OccupancyGridV2 and _visibility both apply, and what it puts inside the band
# lands on cells a band slice has already painted. See SimSource._structure.
STRIPE_STEP_M = 0.12               # vertical spacing up a hit surface
FLOOR_RANGES_M = (0.5, 0.8, 1.2, 1.7, 2.3, 3.0)
FLOOR_NOISE_M = 0.008              # NOT the measured 0.023; see _structure


# ---------------------------------------------------------------------------
# a stand-in pilot, for when no compatible checkpoint exists yet
# ---------------------------------------------------------------------------

class StubPilot:
    """NOT THE POLICY. Pure pursuit with a clearance brake, nothing learned.

    THIS IS THE FALLBACK, NOT THE DEFAULT. It was written when the only
    checkpoints in the tree were 112-dim and none of them loaded against the
    258-dim runtime; `--checkpoint` now defaults to the deployed policy
    (tank_api.DEPLOYED_CKPT) and the real thing loads. This stays for the
    case where that file is missing - a fresh clone without LFS, say - so a
    console session is still testable. It drives the same interface:
    `push_scan` / `step`, waypoints in, (v_cmd, w_cmd) out, same EMA.

    It exists to exercise the CONSOLE - click a goal, watch a route, watch the
    tank follow it. It is announced to the browser as `policy: "stub"` and the
    console shows a warning banner, because a stand-in that is mistaken for
    the policy is worse than no stand-in at all.
    """

    KIND = "stub"

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.rays = np.full(_CN.N_ALL, 3.0, dtype=np.float32)

    def push_scan(self, rays_m, valid, low_m=None) -> None:
        self.rays = np.asarray(rays_m, dtype=np.float32)

    def step(self, pose, waypoints, goal, v, w, is_final=False,
             require_heading=True):
        x, y, yaw = pose
        wx, wy = waypoints[0]
        bear = math.atan2(wy - y, wx - x) - yaw
        bear = math.atan2(math.sin(bear), math.cos(bear))

        w_t = float(np.clip(2.2 * bear, -S.W_MAX, S.W_MAX))
        # Slow for the turn, then brake on the forward arc. Crude on purpose:
        # the learned policy is what is supposed to be good at this.
        v_t = S.V_MAX * float(np.clip(1.0 - abs(bear) / 0.9, 0.0, 1.0))
        front = float(self.rays[list(forward_arc())].min())
        if front < 0.9:
            v_t *= float(np.clip((front - 0.30) / 0.60, 0.0, 1.0))
        if is_final:
            v_t = min(v_t, 0.6 * S.V_MAX)

        self.cmd_v = S.CMD_EMA * self.cmd_v + (1.0 - S.CMD_EMA) * v_t
        self.cmd_w = S.CMD_EMA * self.cmd_w + (1.0 - S.CMD_EMA) * w_t
        return self.cmd_v, self.cmd_w


def load_pilot(path: str, allow_stub: bool = True,
               contract: str = _CN.GIMBAL_CONTRACT_AUTO):
    """(pilot, kind, message). Never raises: a missing or mismatched
    checkpoint must not stop the console from coming up.

    THE CONTRACT IS READ OFF THE FILE FIRST, exactly as `control_node_v3`
    does it, and only then is the runtime allowed to import. Until
    2026-09-09 this function called `TankPolicyV3` against a runtime already
    frozen at 258 dims by a module-level import, so the first 263-dim gimbal
    policy loaded here failed on a size mismatch and fell back to StubPilot -
    with a banner, but with an error message that blamed "a v2 (112/144-dim)
    checkpoint" and sent the reader looking two contracts in the wrong
    direction. The console would have been driving pure pursuit while the
    operator believed they were watching the policy.

    `allow_stub` is unchanged and still exists for the fresh-clone-without-
    LFS case that StubPilot was written for.
    """
    if not os.path.isfile(path):
        if not allow_stub:
            return None, "none", f"{path} not found - MANUAL driving only"
        return StubPilot(), "stub", f"{path} not found - using the STUB pilot"
    mode, why = checkpoint_gimbal_mode(path, contract)
    # THE BENCH GIMBAL, NOT THE PLACEHOLDERS, and for the same reason
    # control_node_v3 does it: `gimbal.action_to_target` scales an aim action
    # BY the rate ceiling and `gimbal.obs_block` normalises the achieved
    # rates by it, so a console running placeholders exercises a policy
    # against a servo 1.55x off the one it trained on. Harmless when the
    # contract is `off` - nothing reads those globals - and free either way.
    import gimbal as _GBC                                      # noqa: PLC0415
    _GBC.load_calibration()
    try:
        # BEFORE the bind, never after: configure_gimbal cannot retroactively
        # change a width the runtime has already derived.
        S.configure_gimbal(mode)
    except (RuntimeError, ValueError) as exc:
        # Something in this process imported the task or the runtime first,
        # or the contract name is not one. Either way the width is already
        # decided and pretending otherwise would be the silent failure.
        return ((StubPilot(), "stub", f"could not configure {mode!r}: {exc}")
                if allow_stub else (None, "none", f"could not configure "
                                    f"{mode!r}: {exc}"))
    _CN.bind_runtime()
    try:
        return (_CN.TankPolicyV3(path), "policy",
                f"policy: {path} [gimbal {mode}: {why}]")
    except Exception as exc:                                   # noqa: BLE001
        msg = str(exc)
        if "size mismatch" in msg or "Missing key" in msg:
            msg = (f"{os.path.basename(path)} does not match the "
                   f"{mode!r} observation contract this console built "
                   f"({_CN.OBS_DIM_OFF} dims off, {_CN.OBS_DIM_GIMBAL} with "
                   f"the gimbal). The contract was inferred as: {why}. A v2 "
                   f"(112/144-dim) checkpoint cannot drive this node at all.")
        if not allow_stub:
            return None, "none", f"could not load {path}: {msg}"
        return StubPilot(), "stub", f"could not load {path}: {msg}"


# ---------------------------------------------------------------------------
# a room
# ---------------------------------------------------------------------------

class SimRoom:
    """A 2D occupancy bitmap with world coordinates, plus a HEIGHT per cell.

    Everything in it still spans the sensing band, which is the assumption the
    ray extractor is built on and the reason the policy path is unaffected by
    the height. The height exists for the CLOUD layer: a room drawn as three
    horizontal slices at 10, 22 and 34 cm is a fine occupancy grid and a
    useless point cloud, and a console feature that can only be exercised by
    carrying a tank into a room gets exercised once (this file's own header).
    """

    # The occupancy grid does not know about height, so a cell that is solid
    # and never had one assigned is a full-height wall rather than a 0 m
    # nothing - a default of zero would silently make the whole room invisible
    # to the cloud while leaving every other layer looking correct.
    DEFAULT_HEIGHT_M = 2.0

    def __init__(self, width_m: float, height_m: float, res: float = 0.05,
                 origin=(-1.0, -1.0)):
        self.res = res
        self.ox, self.oy = origin
        self.w = int(round(width_m / res))
        self.h = int(round(height_m / res))
        self.occ = np.zeros((self.h, self.w), dtype=bool)
        self.top = np.zeros((self.h, self.w), dtype=np.float32)

    def rect(self, x0, y0, x1, y1, height: float = DEFAULT_HEIGHT_M) -> None:
        i0, j0 = self._cell(x0, y0)
        i1, j1 = self._cell(x1, y1)
        i0, i1 = sorted((max(0, i0), min(self.w, i1)))
        j0, j1 = sorted((max(0, j0), min(self.h, j1)))
        self.occ[j0:j1, i0:i1] = True
        self.top[j0:j1, i0:i1] = float(height)

    def height_at(self, x, y):
        """Height of whatever stands at (x, y), 0.0 where nothing does.

        Vectorised: x and y may be arrays. Outside the bitmap reads as a
        full-height wall, matching `solid_at`.
        """
        i = np.round((np.asarray(x) - self.ox) / self.res).astype(np.int32)
        j = np.round((np.asarray(y) - self.oy) / self.res).astype(np.int32)
        outside = (i < 0) | (i >= self.w) | (j < 0) | (j >= self.h)
        np.clip(i, 0, self.w - 1, out=i)
        np.clip(j, 0, self.h - 1, out=j)
        return np.where(outside, self.DEFAULT_HEIGHT_M, self.top[j, i])

    def clear_rect(self, x0, y0, x1, y1) -> None:
        i0, j0 = self._cell(x0, y0)
        i1, j1 = self._cell(x1, y1)
        i0, i1 = sorted((max(0, i0), min(self.w, i1)))
        j0, j1 = sorted((max(0, j0), min(self.h, j1)))
        self.occ[j0:j1, i0:i1] = False
        self.top[j0:j1, i0:i1] = 0.0

    def _cell(self, x, y) -> Tuple[int, int]:
        return (int(round((x - self.ox) / self.res)),
                int(round((y - self.oy) / self.res)))

    def solid_at(self, x: float, y: float) -> bool:
        i, j = self._cell(x, y)
        if not (0 <= i < self.w and 0 <= j < self.h):
            return True                     # outside the room is solid
        return bool(self.occ[j, i])

    def blocked_disc(self, x: float, y: float, r: float) -> bool:
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            if self.solid_at(x + r * math.cos(a), y + r * math.sin(a)):
                return True
        return self.solid_at(x, y)

    def raycast(self, ox: float, oy: float, angles: np.ndarray,
                max_range: float, step: float = 0.02) -> np.ndarray:
        """Distance to the first solid cell along each angle, max_range if
        none. Marching, not DDA: 2 cm steps over 6 m is 300 samples and this
        runs 540 beams at 12 Hz on one core without noticing."""
        ts = np.arange(step, max_range + step, step, dtype=np.float32)
        cx = ox + np.cos(angles)[:, None] * ts[None, :]
        cy = oy + np.sin(angles)[:, None] * ts[None, :]
        i = np.round((cx - self.ox) / self.res).astype(np.int32)
        j = np.round((cy - self.oy) / self.res).astype(np.int32)
        outside = (i < 0) | (i >= self.w) | (j < 0) | (j >= self.h)
        np.clip(i, 0, self.w - 1, out=i)
        np.clip(j, 0, self.h - 1, out=j)
        hit = self.occ[j, i] | outside
        first = np.argmax(hit, axis=1)
        any_hit = hit.any(axis=1)
        d = np.where(any_hit, ts[np.clip(first, 0, len(ts) - 1)], max_range)
        return d.astype(np.float32)


def default_room() -> Tuple[SimRoom, Tuple[float, float, float]]:
    """A 6.0 x 5.0 m room with a partition, a doorway and clutter.

    Deliberately not the scanned room. CLAUDE.md section 6 keeps that one as a
    held-out benchmark, and a demo world that quietly became a training or
    tuning world is exactly how a held-out benchmark stops being one.
    """
    room = SimRoom(8.0, 7.0, origin=(-1.0, -1.0))
    t = 0.10                                    # wall thickness
    room.rect(-t, -t, 6.0 + t, 0.0)             # south
    room.rect(-t, 5.0, 6.0 + t, 5.0 + t)        # north
    room.rect(-t, 0.0, 0.0, 5.0)                # west
    room.rect(6.0, 0.0, 6.0 + t, 5.0)           # east

    room.rect(3.2, 0.0, 3.2 + t, 5.0)           # partition
    room.clear_rect(3.2, 1.9, 3.2 + t, 2.8)     # 0.9 m doorway

    # Heights are for the CLOUD layer only - every one of these spans the
    # 0.07-0.48 m band, so the occupancy grid, the rays and the policy see
    # exactly what they saw before this argument existed.
    room.rect(0.8, 3.4, 1.7, 4.3, height=0.75)  # a desk
    room.rect(1.9, 0.6, 2.3, 1.1, height=0.45)  # a box
    room.rect(4.4, 3.6, 5.5, 4.1, height=1.70)  # a shelf
    room.rect(4.6, 0.7, 5.0, 1.1, height=0.90)  # a bin
    return room, (1.0, 1.0, 0.0)


# ---------------------------------------------------------------------------
# the fake robot
# ---------------------------------------------------------------------------

class SimTank:
    """First-order wheel lag into the measured skid-steer yaw gain.

    The lag constants are the real measured ones (TANK_SPEC via
    tank_spec_sim), because a UI built against instant-response wheels looks
    fine and then feels wrong on the robot.
    """

    def __init__(self, room: SimRoom, pose: Tuple[float, float, float],
                 rng: np.random.Generator):
        self.room = room
        self.x, self.y, self.yaw = pose
        self.wl = self.wr = 0.0
        self.cmd = (0.0, 0.0)
        self.rng = rng
        self.collisions = 0
        # The sim's OWN clock, advanced only by integration. Pose and time
        # must come from one clock: stamping the pose with the wall clock
        # while moving it with an integration step means the two disagree by
        # whatever the loop's jitter was, and a 15 ms sleep against a 30 ms
        # step reads as double speed - which trips safety.py's divergence
        # latch on a tank that is behaving perfectly.
        #
        # It STARTS at time.monotonic() because safety.py compares the stamps
        # it is given against its own monotonic clock for the staleness
        # watchdogs. A clock starting at zero would read as hours stale.
        self.t = time.monotonic()

    def integrate(self, dt: float) -> None:
        cl, cr = self.cmd
        for name, cmd in (("wl", cl), ("wr", cr)):
            cur = getattr(self, name)
            tau = S.RISE_TAU_KNOTS[-1][1] if abs(cmd) > abs(cur) else S.FALL_TAU_S
            alpha = 1.0 - math.exp(-dt / max(tau, 1e-3))
            setattr(self, name, cur + alpha * (cmd - cur))

        v = 0.5 * (self.wl + self.wr) * S.WHEEL_RADIUS_M
        w = S.YAW_GAIN * (self.wr - self.wl)
        nx = self.x + v * math.cos(self.yaw) * dt
        ny = self.y + v * math.sin(self.yaw) * dt
        if self.room.blocked_disc(nx, ny, S.FOOTPRINT_RADIUS_M):
            self.collisions += 1            # a wall is a wall: do not pass
            self.wl = self.wr = 0.0
        else:
            self.x, self.y = nx, ny
        self.yaw = math.atan2(math.sin(self.yaw + w * dt),
                              math.cos(self.yaw + w * dt))
        self.t += dt


class SimSource:
    """Stands in for Ros2SourceV2: pose plus a band-height point cloud."""

    def __init__(self, tank: SimTank, rng: np.random.Generator,
                 fov_deg: float = FOV_DEG):
        self.tank = tank
        self.rng = rng
        self.fov = math.radians(fov_deg)
        self._cloud: Optional[np.ndarray] = None
        self.t_odom: Optional[float] = None
        self.t_cloud: Optional[float] = None
        self._next_scan = 0.0
        self._next_odom = 0.0
        self._pose: Optional[Tuple[float, float, float]] = None

    @property
    def pose(self):
        return self._pose

    def poll(self) -> None:
        # Everything is timed by the tank's own clock, and the pose is
        # published at FAST-LIO's real 12 Hz rather than at the loop rate.
        # Publishing every control step would divide one frame of motion by
        # the loop period and overstate speed - the same trap control_node_v2
        # documents for the real thing.
        now = self.tank.t
        if self._pose is None or now >= self._next_odom:
            self._next_odom = now + 1.0 / ODOM_HZ
            self._pose = (self.tank.x, self.tank.y, self.tank.yaw)
            self.t_odom = now
        if self._pose is None or now < self._next_scan:
            return
        self._next_scan = now + 1.0 / LIDAR_HZ

        # Beams span the FOV, centred on forward. Nothing is emitted into the
        # rear blind arc, so the grid's `observed` channel correctly refuses to
        # claim it - which is what the policy's validity flags are for.
        rel = np.linspace(-0.5 * self.fov, 0.5 * self.fov, SCAN_BEAMS,
                          dtype=np.float32)
        px, py, pyaw = self._pose
        ang = rel + pyaw
        sx = px + SENSOR_FORWARD_M * math.cos(pyaw)
        sy = py + SENSOR_FORWARD_M * math.sin(pyaw)
        d = self.tank.room.raycast(sx, sy, ang, max_range=6.0)
        d = d + self.rng.normal(0.0, RANGE_SIGMA_M, size=d.shape).astype(np.float32)
        hit = d < 5.99

        ax, ay = np.cos(ang[hit]) * d[hit], np.sin(ang[hit]) * d[hit]
        hx, hy = sx + ax, sy + ay
        pts = []
        for z in BAND_HEIGHTS:
            block = np.empty((ax.size, 3), dtype=np.float64)
            block[:, 0] = hx
            block[:, 1] = hy
            block[:, 2] = z
            pts.append(block)

        # THE THREE BAND SLICES ABOVE ARE UNCHANGED AND STAY FIRST, and
        # they are emitted for EVERY hit regardless of that surface's
        # height. What follows is strictly additional and cannot change the
        # policy path, by two separate mechanisms:
        #
        #   floor returns    z ~ 0, below BAND_Z_MIN, so the
        #                    `z_min <= z <= z_max` filter in
        #                    `OccupancyGridV2.update` and `_visibility`
        #                    drops them outright
        #   wall stripes     share their XY with a band slice above, so the
        #                    ones that land INSIDE the band paint a cell
        #                    that is already painted
        #
        # The second mechanism is the one this comment used to omit: it said
        # the extra points were "strictly OUTSIDE the band", which was never
        # true - stripes at 0.14 and 0.26 m sat inside the old 0.35 lid too,
        # and 0.38 joined them when the lid went to 0.48 on 2026-09-08. The
        # bit-identical result is asserted by tests/test_cloud_map.py rather
        # than argued here. It exists for the cloud layer, which is the only
        # thing in the stack that keeps a full-height return.
        pts.extend(self._structure(hx, hy, ang[hit], d[hit], sx, sy))
        self._cloud = np.concatenate(pts, axis=0) if pts else None
        self.t_cloud = now

    def _structure(self, hx, hy, ang, d, sx, sy):
        """The rest of the room: wall stripes above and below the band, and
        the floor between the sensor and each hit. Display only."""
        out = []
        # A vertical stripe up each hit surface to its own height. Real
        # returns come from a rosette of rings, not an even ladder, but the
        # thing a person reads off a cloud is SHAPE and the ladder gets the
        # shape right at a tenth of the arithmetic.
        tops = self.tank.room.height_at(hx, hy)
        zs = np.arange(0.02, 2.61, STRIPE_STEP_M, dtype=np.float64)
        for z in zs:
            m = tops > z
            if not m.any():
                continue
            blk = np.empty((int(m.sum()), 3), dtype=np.float64)
            blk[:, 0] = hx[m]
            blk[:, 1] = hy[m]
            blk[:, 2] = z + self.rng.normal(0.0, RANGE_SIGMA_M, blk.shape[0])
            out.append(blk)

        # Floor returns along each beam. The L2 is mounted 32 deg down, so
        # most of what it sees near the tank IS the floor - which is the
        # whole of CLAUDE.md 22 - and a cloud without it reads as walls
        # hanging in a void.
        for t in FLOOR_RANGES_M:
            m = d > (t + 0.10)
            if not m.any():
                continue
            k = int(m.sum())
            blk = np.empty((k, 3), dtype=np.float64)
            blk[:, 0] = sx + np.cos(ang[m]) * t
            blk[:, 1] = sy + np.sin(ang[m]) * t
            # NOT the measured 0.023 m floor RMS, deliberately. On the robot
            # the floor plane is fitted to a per-patch MINIMUM, which biases
            # the levelled heights UP by tens of millimetres (CLAUDE.md 22.10
            # defect 1); this sim has no FloorPlane in the loop, so a
            # faithful sigma here would sit on the wrong side of
            # LOW_Z_MIN_M and manufacture a low-channel fault the real gate
            # is not tuned against. Reproducing CLAUDE.md 22.1 honestly needs
            # the estimator, not a bigger number here.
            blk[:, 2] = self.rng.normal(0.0, FLOOR_NOISE_M, k)
            out.append(blk)
        return out

    def take_cloud(self):
        c, self._cloud = self._cloud, None
        return c

    def shutdown(self) -> None:
        pass


class SimActuator:
    """Takes wheel commands and advances the tank. One integration per control
    step, timed by the wall clock, so the loop's own period (and therefore the
    speed slider's time dilation) is honoured exactly as on the robot."""

    def __init__(self, tank: SimTank):
        self.tank = tank
        self._last_t = time.monotonic()

    def set_wheel_speeds(self, wl: float, wr: float) -> None:
        now = time.monotonic()
        dt = min(0.1, max(0.0, now - self._last_t))
        self._last_t = now
        self.tank.cmd = (float(wl), float(wr))
        self.tank.integrate(dt)

    def wheel_speeds(self) -> Tuple[float, float]:
        return self.tank.wl, self.tank.wr

    def stop(self) -> None:
        self.tank.cmd = (0.0, 0.0)
        self.tank.wl = self.tank.wr = 0.0

    def battery_mv(self) -> int:
        return 11800


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="the tank console, on a fake tank")
    # The same constant control_node_v3.py defaults to, imported rather than
    # retyped: every 258-dim checkpoint loads without complaint, so a stale
    # default here would quietly grade the wrong policy (CLAUDE.md 18.1).
    ap.add_argument("--checkpoint", default=deployed_ckpt_path())
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default="")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--low-channel", action="store_true",
                    help="enable the LOW-obstacle channel. OFF by default, "
                         "matching the node: on the robot it was reading the "
                         "FLOOR. See ray_extractor_v2.LOW_Z_MIN_M.")
    ap.add_argument("--no-cloud", action="store_true",
                    help="do not build the 3-D LiDAR point cloud layer")
    ap.add_argument("--cloud-voxel", type=float, default=CLOUD_VOXEL_M,
                    help=f"point-cloud voxel size in metres (default "
                         f"{CLOUD_VOXEL_M})")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-scan", action="store_true",
                    help="skip the startup pivot scan (starts with a blank map)")
    ap.add_argument("--prefilled", action="store_true",
                    help="start with the whole room already mapped, as if a "
                         "survey had been imported. Use this to try clicking "
                         "goals across the room straight away.")
    # Same flag, same spelling and same default as control_node_v3's, because
    # the console exists to exercise what the tank runs. `auto` reads the
    # contract off the checkpoint; the override is for a run trained before
    # checkpoints recorded their own mode, where 263 inputs cannot say
    # whether the sweep or the policy was aiming.
    # THE REAL GIMBAL, ON A SIMULATED TANK. This is the only way to watch a
    # learned-aiming policy actually aim without the whole robot up: the node
    # needs ROS to start (Ros2SourceV2 is built unconditionally), so testing
    # the aim on hardware otherwise means LiDAR, FAST-LIO and a live map
    # before the camera has moved once. Here the tank is fake, the policy and
    # the gimbal are real, and nothing can drive into anything.
    #
    # Same flag and same spelling as control_node_v3's, and it goes through
    # the SAME build_gimbal_worker - a local serial port or a tcp:// endpoint
    # served by gimbal_server.py. A second builder here would be a second
    # place for the limits-before-driver import order to go wrong.
    ap.add_argument("--gimbal", default="", metavar="PORT_OR_ENDPOINT",
                    help="the pan-tilt board, as a LOCAL SERIAL PORT "
                         "(/dev/ttyUSB0) or a NETWORK ENDPOINT "
                         "(tcp://10.10.10.1:5557) served by gimbal_server.py. "
                         "Empty (the default) means no gimbal and changes "
                         "nothing. With one, a learned-aiming policy aims the "
                         "REAL camera while driving a SIMULATED room.")
    ap.add_argument("--no-sweep", action="store_true",
                    help="do NOT run the scripted sweep when the policy is "
                         "not aiming: HOLD the angle instead. Same flag and "
                         "meaning as the node's.")
    ap.add_argument("--clock-offset-ms", type=float, default=0.0,
                    help="this machine's realtime minus the gimbal server "
                         "host's, MEASURED. Only used with a tcp:// gimbal; "
                         "same meaning and same direction as the node's.")
    ap.add_argument("--gimbal-contract", default=_CN.GIMBAL_CONTRACT_AUTO,
                    choices=list(_CN.GIMBAL_CONTRACTS),
                    help="how wide the POLICY is. auto reads it off the "
                         "checkpoint: 258 inputs is 'off', 263 is a gimbal "
                         "contract, and a run trained since 2026-09-08 "
                         "records which of the two it was.")
    ap.add_argument("--no-stub", action="store_true",
                    help="refuse the stand-in pilot; MANUAL only if the "
                         "checkpoint will not load")
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    room, start = default_room()
    tank = SimTank(room, start, rng)
    src = SimSource(tank, rng)
    act = SimActuator(tank)

    policy, kind, message = load_pilot(a.checkpoint,
                                       allow_stub=not a.no_stub,
                                       contract=a.gimbal_contract)
    print(f"  pilot     : {message}")

    world = WorldMap()
    if a.prefilled:
        # Exactly what `import_cloud` + `seed_free` do on the robot, but from
        # the sim room's own geometry: mark the walls, then flood fill the
        # interior from the tank. Same code path, so if the map looks right
        # here the imported-survey path is right too.
        ys, xs = np.nonzero(room.occ)
        # CELL CENTRES, not corners. A point sitting exactly on a cell
        # boundary rounds either way, which rasterises a solid wall with
        # one-cell pinholes in it - see world_map.seed_free.
        wx = room.ox + (xs + 0.5) * room.res
        wy = room.oy + (ys + 0.5) * room.res
        cloud = np.stack([wx, wy, np.full(wx.shape, 0.2)], axis=1)
        world.import_cloud(cloud, BAND_Z_MIN, BAND_Z_MAX)
        world.seed_free(start[0], start[1])
        print(f"  map       : prefilled, {world.coverage():.0%} observed")

    cfg = RuntimeConfig(speed_scale=a.speed)
    cloud_map = None if a.no_cloud else CloudMap(res=a.cloud_voxel)
    # THE REAL GIMBAL, BUILT THE NODE'S WAY. build_gimbal_worker reads only
    # `gimbal` and `clock_offset_ms` off its args object, so a shim is enough
    # and this file does not grow a second copy of the load-calibration-then-
    # import-driver ordering that block exists to enforce.
    gimbal_worker = _CN.build_gimbal_worker(a, log=lambda m: print(f"  {m}",
                                                                  flush=True))
    if a.gimbal and gimbal_worker is not None:
        for line in gimbal_worker.banner():
            print(f"  {line}", flush=True)

    ctl = TankController(src, act, policy, config=cfg, world=world,
                         gimbal=gimbal_worker,
                         vel_from_wheels=True, cloud_map=cloud_map,
                         # Same switch as the node, so the console sim can
                         # reproduce the ON case. Without it the ON path was
                         # unreachable here and every console run silently
                         # got an empty low channel while the node had a
                         # flag for it. See ray_extractor_v2.LOW_Z_MIN_M.
                         low_channel=a.low_channel,
                         # THE POSE LEAD MUST MATCH THE POSE'S ACTUAL AGE,
                         # and here it is known exactly rather than measured.
                         # SimSource publishes the CURRENT pose at ODOM_HZ,
                         # so its only staleness is sampling: 0 to one period,
                         # mean half of it. control_node_v3.POSE_LEAD_S 0.26
                         # is FAST-LIO's measured lag on the real robot and
                         # would over-predict by ~0.22 s against a source
                         # that is not late, which would make this simulator
                         # disagree with the robot in the one place it is
                         # meant to stand in for it.
                         pose_lead_s=0.5 / ODOM_HZ,
                         scan_on_start=not (a.no_scan or a.prefilled),
                         # SimSource stamps odom with the tank's own clock, so
                         # the safety layer has to age it on that clock too.
                         clock=lambda: tank.t,
                         log=lambda m: print(f"  {m}", flush=True))

    server = TankServer(ctl.snapshots, ctl.commands, map_source=ctl.map_source,
                        host=a.host, port=a.port, token=a.token,
                        caps=dict(robot_caps(), simulated=True, policy=kind,
                                  cloud=cloud_caps(ctl.cloud)),
                        log=lambda m: None)
    server.start()
    os.makedirs(MAP_DIR, exist_ok=True)
    print("\n  SIMULATED TANK - nothing here touches hardware")
    print(f"  room      : 6.0 x 5.0 m, partition with a 0.9 m doorway")
    print("\n  OPEN THIS:")
    for _u, _label in server.urls():
        print(f"      {_u:<34}  ({_label})")
    print()

    try:
        reason = ctl.run(max_seconds=a.max_seconds)
    finally:
        server.stop()
        if ctl.cloud is not None:
            ctl.cloud.close()
    print(f"\n  stopped: {reason} after {ctl.step} steps, "
          f"{tank.collisions} contacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
