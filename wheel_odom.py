#!/usr/bin/env python3
"""wheel_odom.py - where the AMR is when no LiDAR is running.

Why this exists (2026-11-02). The control loop cannot run without a pose, the
pose came only from FAST-LIO, and FAST-LIO needs a LiDAR. So a LiDAR that was
off, unplugged or not connecting (the Mid-360's driver handshake, MID360_PLAN
section 0) meant no console and no driving at all, including the hand driving
that collects training data. With --no-lidar this stands in for Ros2SourceV2.

WHAT IT CLAIMS, AND WHAT IT DOES NOT. The pose is dead reckoned: encoder speeds
integrated from (0, 0, 0). That is enough to show an operator which way the AMR
went and to give the drive log a rough path. It drifts without bound and
nothing ever corrects it (a pivot alone was measured 0.77-0.87x of the wheel
model on carpet, CLAUDE.md 22.5), so NOTHING MAY STEER ON IT.
TankController enforces that: it reads `no_lidar` here and drops the policy, so
goals and autonomy are refused and only a person's commands reach the wheels.

There is also no map and no obstacle stop in this mode, because both come from
the LiDAR. The console says so on every page load.
"""

from __future__ import annotations

import math
import time


class WheelOdomSource:
    """Dead reckoning from the wheels, in the shape TankController reads.

    Nothing is read from a device here. The loop already reads the encoders
    once a step (`_vel_from_wheels`), and a second read on the I2C bus would
    only cost control time, so the loop hands those speeds to `advance`.
    """

    # Read by TankController. This one attribute turns on everything the mode
    # means: no policy, no scan watchdog, no pivot scan, no pose lead.
    no_lidar = True

    # A loop stall must not teleport the pose. Same bound and same reasoning
    # as BridgeActuator._advance.
    MAX_STEP_S = 0.25

    def __init__(self, clock=time.monotonic):
        # The controller's clock, the same one the safety layer ages t_odom
        # against. Two clocks that get compared have to be the same clock
        # (CLAUDE.md 15.4, 20.23).
        self._clock = clock
        self.pose = (0.0, 0.0, 0.0)
        self.pose6 = None
        self.twist = (0.0, 0.0, 0.0)
        self.sensor_z = None
        self.t_odom = clock()
        self.t_cloud = None
        self._t_last = None

    def poll(self) -> None:
        # There is no message to wait for: this pose is as fresh as the loop.
        # If the loop stops, the commands stop with it.
        self.t_odom = self._clock()

    def advance(self, v: float, w: float) -> None:
        """Integrate one step of body speed, m/s forward and rad/s CCW."""
        now = self._clock()
        last, self._t_last = self._t_last, now
        if last is None:
            return
        dt = min(max(now - last, 0.0), self.MAX_STEP_S)
        x, y, yaw = self.pose
        # The midpoint heading, so a constant-rate arc does not spiral.
        mid = yaw + 0.5 * w * dt
        self.pose = (x + v * dt * math.cos(mid),
                     y + v * dt * math.sin(mid),
                     math.atan2(math.sin(yaw + w * dt), math.cos(yaw + w * dt)))
        self.twist = (float(v), 0.0, float(w))

    def take_cloud(self):
        return None

    def shutdown(self) -> None:
        pass
