"""weld_orbit.py - drive a circle round a weld with the camera locked on it.

THE JOB (Pranav, 2026-10-02): at each weld zone, a 2 ft x 2 ft square, the
AMR drives all the way round and the Blackfly on the gimbal stays locked on
the weld the whole time, capturing as it goes. The inspection model is
Pranav's; this file only has to deliver sharp pictures from every side.

PURE. numpy, the standard library, `colour_fusion` (numpy only, for the ONE
forward kinematics of the camera) and `gimbal` (numpy only, for the limits).
No sockets, no camera, no clock. `weld_orbit_run.py` does the I/O and
`tests/test_weld_orbit.py` runs this file closed loop against the real
`sim.tank_dynamics` plant.

-- WHY A CIRCLE, NOT THE SQUARE'S EDGES ----------------------------------

The lens decides it, not taste. The Fujinon was 25 mm on a 2.74 um sensor,
9124 px of focal length, and at f/8 it is sharp over only 14 to 20 cm of
depth at 1.0 to 1.2 m (WELD_INSPECTION.md 3b). (Since 2026-10-14 it is the
16 mm f/5 liquid lens, 5839 px, sharp 0.668-0.780 m when focused at 0.722 m:
LENS_F_MM below. The tables in this docstring are the Fujinon's.) A path along the square's
edges changes the camera-to-weld distance by the corner-to-edge ratio,
sqrt(2) = 1.41, so 1.2 m on an edge becomes 1.7 m at a corner: 50 cm out of a
20 cm sharp band. On a circle centred on the weld the distance is CONSTANT,
so focus, scale (mm per pixel) and lighting stay the same in every picture.

AND THE CIRCLE MAKES THE LOCK NEARLY FREE, which matters more than it
sounds. Driving a circle at radius R the chassis yaws at v/R, and the bearing
from the chassis to the centre turns at exactly the same v/R. So in the
CHASSIS frame the weld does not move: the pan angle the gimbal needs is a
constant (about +85 deg with the weld on the left). The gimbal has a measured
0.17 s command-to-motion lag (tank_gimbal_calib.json) and only ever has to
correct the small wobbles of the path, never chase the whole orbit. The
tracking still runs every tick, predicting ahead by that lag, but its job is
trimming, not slewing.

-- THE FOCUS DISTANCE SETS THE RADIUS --------------------------------------

The camera is at `CameraMount.base_z_m` (0.4064 m, the D455's height; the
Blackfly's must be re-measured) and the gimbal stops at 30 deg down
(gimbal.TILT_MAX_DEG, measured three ways). So a floor weld cannot be closer
than 0.4064 / tan 30 = 0.70 m horizontally. `OrbitGeometry.solve` finds the
chassis radius that puts the LENS at the focus distance from the weld:

    focus  tilt   chassis R   clear floor   AMR to zone corner   sharp (f/8)
    0.82   29.7     0.71         1.83            0.18             9 cm
    1.00   24.0     0.91         2.23            0.38            14 cm
    1.20   19.8     1.13         2.67            0.60            20 cm

(weld on the floor, tape mount, computed 2026-10-02.) Lock the focus ring
first; the orbit follows it.

-- 50 CM AND THE IMAGE LOCK (2026-10-05) -----------------------------------

Pranav set the distance at 50 cm and asked for the camera to stay locked on
the weld "the entire time". `OrbitGeometry.at_radius` takes the circle and
gives the focus (0.651 m at 0.5 m); it needs ~38.6 deg of tilt, so the camera
must be pitched 10-12 deg down on its bracket and the boresight re-run. With
`MissionConfig(vision=True)` the aim and the circle's centre follow the weld
`weld_lock.FloorTracker` MEASURES in each frame (`WeldEstimate`), the AMR
holds still whenever it is lost, and a picture is only owed while the weld
is measured within `vision_aim_tol_deg` of the middle. WELD_INSPECTION.md 8.

-- WHAT THIS DOES NOT KNOW -------------------------------------------------

  - WHERE THE WELD IS. The caller passes it in the odom frame. Taught zones
    and the zone tag (WELD_INSPECTION.md section 4) are how it will be
    known; until then `weld_orbit_run.py --weld-ahead` takes it from where
    the AMR is parked.
  - THE NEW CAMERA'S ZEROS. `tank_camera_mount.json` is the D455's: its
    tilt_zero 4.63 deg does not describe the Blackfly. A telephoto with a
    6.4 deg half-height cannot absorb an unmeasured zero, so the pointing
    file is `weld_camera_mount.json`, and its zeros must be measured
    (`weld_orbit_run.py --mode boresight`) before the picture is centred.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import colour_fusion as CF
import gimbal as GB
from sim import tank_spec_sim as S

# ==========================================================================
# the lens and sensor: Blackfly S BFS-U3-50S4C + Edmund #33-646 liquid lens
# ==========================================================================

# Edmund #33-646, 16 mm, FIXED f/5, a Varioptic A-25H0 liquid lens inside,
# on the camera since 2026-10-14 (WELD_INSPECTION.md 8.31). It replaced the
# Fujinon HF25SA-1 (25 mm, 3b), and this constant stayed at 25 until
# 2026-11-18, so every pixel-to-angle step was 1.56x off for a month.
LENS_F_MM = 16.0
PIXEL_UM = 2.74             # Sony IMX547, WELD_INSPECTION.md 3
IMAGE_W_PX = 2448
IMAGE_H_PX = 2048
# 16 / 0.00274 = 5839 px. From the SPEC SHEET, not a calibration: the
# checkerboard (WELD_INSPECTION.md 6 item 3) replaces it. A C-mount lens is
# usually within 1-2% of its label, which moves a pixel offset by the same
# 1-2% and nothing else.
F_PX = LENS_F_MM / (PIXEL_UM * 1e-3)
CX_PX = 0.5 * (IMAGE_W_PX - 1)
CY_PX = 0.5 * (IMAGE_H_PX - 1)
HALF_HFOV_DEG = math.degrees(math.atan(0.5 * IMAGE_W_PX / F_PX))   # 11.84
HALF_VFOV_DEG = math.degrees(math.atan(0.5 * IMAGE_H_PX / F_PX))   # 9.95
#   8.31's table: 23.7 x 19.9 deg. At the 0.722 m lap the picture is
#   30.3 x 25.3 cm against the Fujinon's 19.3 x 16.1, round a 13 x 14.5 cm
#   plate: 8.6 cm of slack each side across, not 3.

DEFAULT_F_NUMBER = 5.0      # the liquid lens is a FIXED f/5 (8.31). It was
                            # 8.0, where the Fujinon's iris was set (3b).
COC_PX = 2.0                # "full sharpness" circle of confusion, 3b

# ==========================================================================
# the robot, MIRRORED from sim.tank_spec_sim so the two cannot disagree
# ==========================================================================

HALF_WIDTH_M = 0.5 * S.WIDTH_M                       # 0.09525
BODY_X_MIN_M = S.BODY_OFFSET_X_M - 0.5 * S.LENGTH_M  # -0.1849, the rear face
BODY_X_MAX_M = S.BODY_OFFSET_X_M + 0.5 * S.LENGTH_M  # +0.1199, the front face
SWEPT_RADIUS_M = S.SWEPT_RADIUS_M                    # 0.2080

# One board count of wheel speed, in the node's own (v, w) units. The node
# turns (v, w) into wheel rad/s with the VIRTUAL radius and the effective
# track width (tank_runtime_v2.cmd_to_wheels) and the bridge rounds to whole
# counts of 1/COUNTS_PER_RADPS rad/s. So one count on ONE wheel moves:
COUNT_RADPS = 1.0 / S.COUNTS_PER_RADPS                         # 0.2046
YAW_PER_COUNT = COUNT_RADPS * S.WHEEL_RADIUS_M / S.TRACK_WIDTH_EFF_M
#   = 0.0536 rad/s = 3.07 deg/s of yaw per count of wheel DIFFERENCE
V_PER_COUNT = 0.5 * COUNT_RADPS * S.WHEEL_RADIUS_M   # 4.5 mm/s per count, one wheel

# The zone (Pranav: "a 2ft by 2ft square"). Its orientation in the odom frame
# is not known, so the clearance test uses the circle round it: half the
# diagonal, 0.431 m. Conservative by up to 0.126 m along an edge.
ZONE_SIDE_M = 0.6096
ZONE_MARGIN_M = 0.10        # chassis to the zone's circumcircle, at least.
                            # Flat plates are INVISIBLE to the LiDAR (band
                            # 0.07-0.35 m, WELD_INSPECTION.md 5), so nothing
                            # but this geometry keeps the tracks off them.

# Commanded tilt is kept this far inside the 30 deg firmware stop, so a
# radius error or the path wobble cannot pin the gimbal on the stop.
TILT_MARGIN_DEG = 1.5

# The expected age of the pose in a /api/state snapshot when it is read: how
# late FAST-LIO's pose is at the node, plus half the node's 10 Hz publish
# period (0.05 s). Was 0.24 + 0.05, the L2's FAST-LIO lag (main CLAUDE.md
# 20.4). On the Mid-360, measured on the 2026-11-09 drive: 105-141 ms (main
# CLAUDE.md 48.1), and main's control_node_v3.POSE_LEAD_S is now 0. Not
# imported because the node module drags in the planner and the cloud map.
# weld_base.py reports its own (`pose_age_s`), which wins when present.
POSE_AGE_S = 0.12 + 0.05

# tank_gimbal_calib.json latency_s, the pan axis (tilt is 0.12 s). The gimbal
# target is computed for the pose this far in the future, so it arrives
# where the chassis will be.
GIMBAL_LAG_S = 0.17


# What the weld's image does at the instant of a shot, in the SIMULATION
# (weld_orbit_sim: the training plant with quantisation and randomisation,
# the gimbal's measured lag, backlash and noise). Measured 2026-10-02 over
# eight orbits: p95 142-241 px/s, worst 187-359; stopped at stations, worst
# 22. These are the BOUNDS tests/test_weld_orbit.py asserts, and the plan
# printout uses them, so the printed smear table cannot drift from the test.
# Smear = speed x exposure. TRACK VIBRATION IS NOT IN THE SIM: the first
# real lap has to measure it (WELD_INSPECTION.md 7).
SIM_SHOT_SPEED_P95_PXS = 250.0
SIM_SHOT_SPEED_MAX_PXS = 400.0
SIM_PAUSE_SPEED_MAX_PXS = 30.0

# What the control node's safety states MEAN to someone standing beside the
# AMR. On 2026-10-05 three orbits in a row stopped with "no progress ...
# safety watchdog_odom" while everything looked switched on: the LiDAR's
# network link (enP8p1s0) had dropped at 14:45:38 and stayed down, so FAST-LIO
# had nothing to work on, the pose froze, and the node zeroed the wheels. The
# processes were all still running, which is why it looked like nothing.
SAFETY_WHY = {
    "watchdog_odom": ("the AMR's position has stopped updating. FAST-LIO is "
                      "getting no LiDAR data: check the LiDAR's network cable "
                      "at both ends and that the LiDAR is powered and "
                      "spinning, then restart run_tank.sh"),
    "watchdog_scan": ("the LiDAR scans have stopped arriving: check the "
                      "LiDAR's network cable and power, then restart "
                      "run_tank.sh"),
    "diverged": ("FAST-LIO's position jumped and the node latched an ESTOP: "
                 "restart run_tank.sh"),
    "estop": "the node is in ESTOP: clear it on the AMR map page",
}


def safety_why(state: Optional[str]) -> str:
    """A plain-language reason for a safety state that stops the wheels, or
    '' for one that does not."""
    return SAFETY_WHY.get(str(state or ""), "")


def wrap_deg(a: float) -> float:
    """An angle in degrees into (-180, 180]."""
    return (float(a) + 180.0) % 360.0 - 180.0


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# ==========================================================================
# optics
# ==========================================================================

def dof_band(focus_m: float, f_number: float = DEFAULT_F_NUMBER,
             coc_px: float = COC_PX) -> Tuple[float, float]:
    """(near, far) metres that are sharp, thin lens, the form 3b uses.

    H = f^2 / (N c), near = s H / (H + s), far = s H / (H - s). Beyond the
    hyperfocal distance the far limit is infinite.
    """
    f = LENS_F_MM
    c = coc_px * PIXEL_UM * 1e-3
    h = f * f / (f_number * c)
    s = focus_m * 1000.0
    near = s * h / (h + s)
    far = float("inf") if s >= h else s * h / (h - s)
    return near / 1000.0, far / 1000.0


def mm_per_px(distance_m: float) -> float:
    return distance_m * 1000.0 / F_PX


def blur_px(rate_dps: float, exposure_s: float) -> float:
    """Image smear, pixels, of a rotation at `rate_dps` during one exposure.

    At 5839 px of focal length (the 16 mm liquid lens) one degree a second
    is 102 px a second: 1 deg/s for 15 ms (the auto exposure this camera
    chose in room light) is 1.5 px. The Fujinon's 9124 px made it 2.4.
    """
    return math.radians(abs(rate_dps)) * F_PX * exposure_s


# ==========================================================================
# the kinematics: the ONE forward model is colour_fusion.camera_to_odom
# ==========================================================================

def camera_axis(pose: Sequence[float], mount: CF.CameraMount,
                pan_cmd_deg: float, tilt_cmd_deg: float
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R, t, axis): optical frame in odom, lens centre, unit look vector."""
    r, t = CF.camera_to_odom(tuple(pose), mount, pan_cmd_deg, tilt_cmd_deg)
    return r, t, r @ np.array([0.0, 0.0, 1.0])


def look_at(pose: Sequence[float], target: Sequence[float],
            mount: CF.CameraMount, iters: int = 20, tol_deg: float = 1e-7
            ) -> Tuple[float, float, np.ndarray, float]:
    """(pan_cmd, tilt_cmd, lens_xyz, slant_m): the COMMANDED angles that put
    the optical axis through `target`.

    Commanded, not true: `camera_to_odom` adds `pan_zero_deg` and
    `tilt_zero_deg`, so they are subtracted here and the result can be sent
    to the gimbal as it is.

    A FIXED POINT, because the lens is not on the joint axes. With a lever
    arm the lens moves when the joints move, so "point at the target from
    where the lens is" changes where the lens is. Iterating "angles of the
    vector from the lens to the target" converges when the lever is small
    against the range (contraction about lever / range, under 0.1 here) and
    at the fixed point the axis passes through the target exactly. With a
    zero lever it converges in one step.
    """
    p = np.asarray(target, dtype=np.float64)
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = math.cos(yaw), math.sin(yaw)

    def chassis_angles(d_world):
        dx = c * d_world[0] + s * d_world[1]
        dy = -s * d_world[0] + c * d_world[1]
        return (math.degrees(math.atan2(dy, dx)),
                math.degrees(math.atan2(-d_world[2], math.hypot(dx, dy))))

    base = np.array([x + c * mount.base_x_m - s * mount.base_y_m,
                     y + s * mount.base_x_m + c * mount.base_y_m,
                     mount.base_z_m])
    pan_t, tilt_t = chassis_angles(p - base)        # true angles
    t = base
    for _ in range(max(1, iters)):
        _r, t = CF.camera_to_odom((x, y, yaw), mount,
                                  pan_t - mount.pan_zero_deg,
                                  tilt_t - mount.tilt_zero_deg)
        np_, nt = chassis_angles(p - t)
        done = abs(wrap(math.radians(np_ - pan_t))) < math.radians(tol_deg) \
            and abs(nt - tilt_t) < tol_deg
        pan_t, tilt_t = np_, nt
        if done:
            break
    _r, t = CF.camera_to_odom((x, y, yaw), mount, pan_t - mount.pan_zero_deg,
                              tilt_t - mount.tilt_zero_deg)
    return (pan_t - mount.pan_zero_deg, tilt_t - mount.tilt_zero_deg, t,
            float(np.linalg.norm(p - t)))


def project(pose: Sequence[float], target: Sequence[float],
            mount: CF.CameraMount, pan_cmd_deg: float, tilt_cmd_deg: float
            ) -> Tuple[float, float, float]:
    """(u, v, depth): where `target` lands in the image, pixels, spec lens.

    Optical frame +X right, +Y down, +Z forward (colour_fusion._R_OPT_BODY).
    depth <= 0 means behind the camera and (u, v) are then meaningless.
    """
    r, t, _ = camera_axis(pose, mount, pan_cmd_deg, tilt_cmd_deg)
    q = r.T @ (np.asarray(target, dtype=np.float64) - t)
    if q[2] <= 1e-9:
        return float("nan"), float("nan"), float(q[2])
    return (CX_PX + F_PX * q[0] / q[2], CY_PX + F_PX * q[1] / q[2],
            float(q[2]))


def aim_error_deg(pose: Sequence[float], target: Sequence[float],
                  mount: CF.CameraMount, pan_cmd_deg: float,
                  tilt_cmd_deg: float) -> float:
    """Angle between the optical axis and the line from the lens to target."""
    _r, t, a = camera_axis(pose, mount, pan_cmd_deg, tilt_cmd_deg)
    d = np.asarray(target, dtype=np.float64) - t
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ d) / n))))


def predict(pose: Sequence[float], v: float, w: float, dt: float
            ) -> Tuple[float, float, float]:
    """The pose `dt` seconds on at constant (v, w), as an exact arc."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    if abs(w) < 1e-6:
        return (x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw)
    y1 = yaw + w * dt
    r = v / w
    return (x + r * (math.sin(y1) - math.sin(yaw)),
            y - r * (math.cos(y1) - math.cos(yaw)), wrap(y1))


def chassis_gap_m(pose: Sequence[float], centre: Sequence[float],
                  zone_side_m: float = ZONE_SIDE_M) -> float:
    """Shortest distance from the chassis RECTANGLE to the zone's
    circumcircle. Negative means a track is over the zone."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    dx, dy = float(centre[0]) - x, float(centre[1]) - y
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by = c * dx + s * dy, -s * dx + c * dy       # centre in body frame
    qx = min(max(bx, BODY_X_MIN_M), BODY_X_MAX_M)
    qy = min(max(by, -HALF_WIDTH_M), HALF_WIDTH_M)
    return math.hypot(bx - qx, by - qy) - zone_side_m * math.sqrt(0.5)


# ==========================================================================
# the orbit
# ==========================================================================

class OrbitError(ValueError):
    """An orbit that cannot be driven, with the reason in words."""


@dataclass(frozen=True)
class OrbitGeometry:
    cx: float
    cy: float
    wz: float                 # weld height above the floor, m
    radius_m: float           # chassis rotation centre to the weld, m
    direction: int            # +1 CCW (weld on the LEFT), -1 CW (on the right)
    focus_m: float
    pan_nom_deg: float        # commanded, on the circle, tangent
    tilt_nom_deg: float
    gap_m: float              # chassis to the zone circumcircle, nominal
    gap_worst_m: float        # ... with 15 deg of heading error
    near_m: float
    far_m: float
    f_number: float

    @property
    def weld(self) -> Tuple[float, float, float]:
        return (self.cx, self.cy, self.wz)

    @property
    def circumference_m(self) -> float:
        return 2.0 * math.pi * self.radius_m

    def tangent_pose(self, theta: float) -> Tuple[float, float, float]:
        """The on-circle, on-heading chassis pose at azimuth `theta`."""
        return (self.cx + self.radius_m * math.cos(theta),
                self.cy + self.radius_m * math.sin(theta),
                wrap(theta + self.direction * 0.5 * math.pi))

    def dist_tol_m(self, frac: float = 0.8) -> float:
        """How far the lens may stray from the focus distance and stay sharp,
        with a margin: `frac` of the nearer side of the sharp band."""
        return frac * min(self.focus_m - self.near_m, self.far_m - self.focus_m)

    def as_dict(self) -> Dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["circumference_m"] = self.circumference_m
        return d

    @classmethod
    def solve(cls, centre: Sequence[float], weld_z: float, focus_m: float,
              mount: CF.CameraMount, direction: int = +1,
              f_number: float = DEFAULT_F_NUMBER,
              zone_side_m: float = ZONE_SIDE_M,
              zone_margin_m: float = ZONE_MARGIN_M,
              tilt_limit_deg: Optional[float] = None) -> "OrbitGeometry":
        """The circle that keeps the lens `focus_m` from the weld, or a
        refusal saying which limit it breaks.

        Bisection on the chassis radius: the slant from lens to weld grows
        monotonically with it (the lens sits within a lever arm of the pan
        axis, and that axis is a fixed point on the chassis).
        """
        if direction not in (+1, -1):
            raise OrbitError("direction must be +1 (CCW) or -1 (CW)")
        cx, cy = float(centre[0]), float(centre[1])
        weld = (cx, cy, float(weld_z))

        def at(r):
            pose = (cx + r, cy, direction * 0.5 * math.pi)
            pan, tilt, _t, slant = look_at(pose, weld, mount)
            return pan, tilt, slant, pose

        lo, hi = 0.25, 6.0
        if at(lo)[2] > focus_m:
            raise OrbitError(
                f"focus {focus_m:.2f} m is closer than the lens can get to a "
                f"weld at z {weld_z:.2f} m from this mount")
        if at(hi)[2] < focus_m:
            raise OrbitError(f"focus {focus_m:.2f} m is beyond {hi} m of radius")
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if at(mid)[2] < focus_m:
                lo = mid
            else:
                hi = mid
        return cls._checked(cx, cy, float(weld_z), 0.5 * (lo + hi), direction,
                            float(focus_m), mount, f_number, zone_side_m,
                            zone_margin_m, tilt_limit_deg)

    @classmethod
    def at_radius(cls, centre: Sequence[float], weld_z: float,
                  radius_m: float, mount: CF.CameraMount, direction: int = +1,
                  f_number: float = DEFAULT_F_NUMBER,
                  zone_side_m: float = ZONE_SIDE_M,
                  zone_margin_m: float = ZONE_MARGIN_M,
                  tilt_limit_deg: Optional[float] = None) -> "OrbitGeometry":
        """The circle at a CHOSEN chassis radius, and the focus it needs.

        Pranav, 2026-10-05: "the tank should be 50 cm from the weld". The
        focus ring is then set to `focus_m` of the result, which is the lens
        to weld distance on this circle, and it stays the same all the way
        round. Same refusals as `solve`.
        """
        if direction not in (+1, -1):
            raise OrbitError("direction must be +1 (CCW) or -1 (CW)")
        if radius_m <= 0.0:
            raise OrbitError(f"radius {radius_m:.2f} m must be positive")
        cx, cy = float(centre[0]), float(centre[1])
        pose = (cx + radius_m, cy, direction * 0.5 * math.pi)
        _p, _t, _l, slant = look_at(pose, (cx, cy, float(weld_z)), mount)
        return cls._checked(cx, cy, float(weld_z), float(radius_m), direction,
                            slant, mount, f_number, zone_side_m, zone_margin_m,
                            tilt_limit_deg)

    @classmethod
    def _checked(cls, cx: float, cy: float, wz: float, r: float,
                 direction: int, focus_m: float, mount: CF.CameraMount,
                 f_number: float, zone_side_m: float, zone_margin_m: float,
                 tilt_limit_deg: Optional[float] = None) -> "OrbitGeometry":
        """`tilt_limit_deg` replaces the stop-minus-margin limit. It exists
        for ONE case: an operator's recorded aim (lens_view.py "Record this
        aim") showing the camera on the weld with the gimbal AT its stop.
        The servo sags past what it is commanded under the Blackfly (30
        commanded read 30.77 on 2026-10-05), and that sag is in the recorded
        zeros, so the tilt here may exceed the stop by it. Nothing else should
        pass it."""
        weld = (cx, cy, wz)
        pose = (cx + r, cy, direction * 0.5 * math.pi)
        pan, tilt, _l, slant = look_at(pose, weld, mount)
        limit = (GB.TILT_MAX_DEG - TILT_MARGIN_DEG if tilt_limit_deg is None
                 else float(tilt_limit_deg))
        if tilt > limit:
            raise OrbitError(
                f"the weld needs {tilt:.1f} deg of tilt down (commanded) at "
                f"{focus_m:.2f} m, chassis radius {r:.2f} m, and the gimbal "
                f"stops at {GB.TILT_MAX_DEG:.0f} (keeping {TILT_MARGIN_DEG} deg "
                f"of margin; tilt zero {mount.tilt_zero_deg:+.1f}). Stand "
                f"further off, or pitch the camera down on its bracket by "
                f"{tilt - (GB.TILT_MAX_DEG - TILT_MARGIN_DEG):.1f} deg or more "
                f"and re-run --mode boresight.")
        if not (GB.PAN_MIN_DEG <= pan <= GB.PAN_MAX_DEG):
            raise OrbitError(f"pan {pan:.1f} deg is outside the gimbal's range")

        gap = chassis_gap_m(pose, (cx, cy), zone_side_m)
        worst = min(chassis_gap_m((pose[0], pose[1], pose[2] + math.radians(e)),
                                  (cx, cy), zone_side_m)
                    for e in np.linspace(-15.0, 15.0, 31))
        if worst < zone_margin_m:
            raise OrbitError(
                f"at radius {r:.2f} m the chassis comes within {worst:.2f} m of "
                f"the circle round a {zone_side_m:.2f} m zone's corners (need "
                f"{zone_margin_m:.2f}). Stand further off, or pass the real "
                f"size of the plates with --zone-side if they do not fill a "
                f"{zone_side_m:.2f} m square.")
        near, far = dof_band(focus_m, f_number)
        return cls(cx, cy, wz, r, direction, float(focus_m), pan,
                   tilt, gap, worst, near, far, float(f_number))


@dataclass
class OrbitGains:
    """Circle following, a vector field plus heading feedback.

    Desired heading = tangent + direction * atan(k_r * radial error), then
    w = feedforward v/R + k_psi * heading error. Linearised on the circle the
    radial error obeys

        e'' + k_psi e' + v (k_psi k_r + v / R^2) e = 0

    so at v 0.11 m/s, k_psi 1.2, k_r 3.0: natural frequency 0.64 rad/s and
    damping 0.94, a ~1.6 s settle with no overshoot to speak of. The heading
    loop's crossover (~1.2 rad/s) leaves ~20 deg of phase for the 0.3 s pose
    lag, before the pose prediction takes most of that lag back.
    """
    k_r: float = 3.0          # 1/m, through atan, so it saturates at 90 deg
    k_psi: float = 1.2        # 1/s
    w_max: float = 0.5        # rad/s, the orbit never needs more than ~0.15
    pivot_deg: float = 50.0   # turn in place above this heading error
    w_pivot: float = 0.4      # rad/s while pivoting


def orbit_speed_for_counts(geo: OrbitGeometry, diff_counts: int) -> float:
    """The forward speed at which the orbit's yaw rate is a WHOLE number of
    board counts of wheel difference.

    The board takes integer counts, and one count of difference is 3.07 deg/s
    of yaw (YAW_PER_COUNT). An orbit asking for 1.4 counts gets 1 or 2,
    alternately, and the camera's world rate jumps by 3 deg/s each time the
    controller switches, which at this lens is 0.48 px of smear per ms of
    exposure. Choosing v so that v/R lands on a whole count makes the open
    loop exact and leaves the feedback to trim the surface's own yaw gain.
    """
    return int(diff_counts) * YAW_PER_COUNT * geo.radius_m


class OrbitController:
    def __init__(self, geo: OrbitGeometry, gains: Optional[OrbitGains] = None):
        self.geo = geo
        self.g = gains or OrbitGains()
        # The circle's centre. Starts where the weld was SAID to be; the image
        # lock moves it to where the weld IS (OrbitMission, WeldEstimate).
        self.centre = (geo.cx, geo.cy)

    def errors(self, pose: Sequence[float]) -> Tuple[float, float, float]:
        """(radial error m, heading error to the FIELD rad, azimuth rad)."""
        geo, s = self.geo, self.geo.direction
        dx = float(pose[0]) - self.centre[0]
        dy = float(pose[1]) - self.centre[1]
        r = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        e_r = r - geo.radius_m
        psi_d = theta + s * 0.5 * math.pi + s * math.atan(self.g.k_r * e_r)
        return e_r, wrap(psi_d - float(pose[2])), theta

    def command(self, pose: Sequence[float], v_target: float
                ) -> Tuple[float, float, float, float]:
        """(v, w, radial error, heading error)."""
        e_r, e_psi, _th = self.errors(pose)
        g = self.g
        if abs(e_psi) > math.radians(g.pivot_deg):
            return (0.0, max(-g.w_pivot, min(g.w_pivot, 1.5 * e_psi)),
                    e_r, e_psi)
        v = v_target * math.cos(e_psi) ** 2
        w = self.geo.direction * v / self.geo.radius_m + g.k_psi * e_psi
        return v, max(-g.w_max, min(g.w_max, w)), e_r, e_psi


# ==========================================================================
# the stations: where round the circle a picture is owed
# ==========================================================================

class Stations:
    """Capture points every `spacing_deg` of azimuth, counted from where the
    orbit started, in the direction of travel.

    Progress is the UNWRAPPED, direction-signed azimuth travelled, so a CW
    orbit counts up exactly like a CCW one and crossing +-180 is not an
    event. Station k is owed at progress k * spacing, and it is CURRENT for
    `tol_deg` either side (half a spacing when not given, so the windows
    touch); a station whose window passes uncaptured is MISSED and can be
    taken when its window comes round again.
    """

    def __init__(self, spacing_deg: float, direction: int, theta0: float,
                 tol_deg: Optional[float] = None):
        self.spacing = float(spacing_deg)
        self.n = max(1, int(round(360.0 / self.spacing)))
        self.spacing = 360.0 / self.n
        half = 0.5 * self.spacing
        self.tol = half if tol_deg is None else min(float(tol_deg), half)
        self.s = int(direction)
        self._last = float(theta0)
        self.progress = 0.0
        self.done: Dict[int, float] = {}       # station -> progress taken at
        self.missed: List[int] = []
        self._seen: set = set()

    def update(self, theta: float) -> float:
        self.progress += self.s * math.degrees(wrap(theta - self._last))
        self._last = theta
        # Every window that has CLOSED (progress past its mark + tol) whose
        # station was never taken is missed. The last closed index is the
        # largest i with i * spacing + tol < progress.
        closed = int(math.ceil((self.progress - self.tol) / self.spacing)) - 1
        for k in range(self.n):
            if k not in self.done and k not in self.missed and k <= closed:
                self.missed.append(k)
        return self.progress

    def current(self) -> Optional[int]:
        """Unwrapped index of the window the robot is in now, or None
        between windows (only possible when tol is under half a spacing)."""
        i = int(math.floor((self.progress + self.tol) / self.spacing))
        return i if self.progress <= i * self.spacing + self.tol else None

    def lap_end(self) -> float:
        """Progress at which one lap is over: back at the start plus station
        0's window, so a station 0 not taken while the orbit settled is taken
        on the way past the start."""
        return 360.0 + self.tol

    def owed(self) -> Optional[int]:
        """The station whose window this is, if it still wants a picture."""
        idx = self.current()
        if idx is None or idx < 0:
            return None
        k = idx % self.n
        if k in self.done:
            return None
        if idx >= self.n and k not in self.missed:
            return None                # second lap: only the missed ones
        return k

    def take(self, k: int) -> None:
        self.done[k] = self.progress
        if k in self.missed:
            self.missed.remove(k)

    def complete(self) -> bool:
        return len(self.done) == self.n

    def laps(self) -> float:
        return self.progress / 360.0


# ==========================================================================
# the lock: when to move the gimbal, and when to keep it still
# ==========================================================================

# The servo runs at SPD 0 / ACC 0, board default speed, so every new target is
# executed as a burst at up to 280 deg/s and a stop (CLAUDE.md 28.4 measured
# the staircase this makes). A burst that lands inside an exposure smears the
# whole frame by the size of the step: 0.3 deg is 48 px at this lens. So the
# lock does NOT chase every hundredth of a degree. It re-aims only when the
# wanted target has moved GIMBAL_DEADBAND_DEG from the one it last sent, and
# while a burst is being shot it holds still unless the aim is about to be
# lost (GIMBAL_HARD_DEG). On a circle the wanted pan barely moves, so this
# costs almost no aim. Measured in tests/test_weld_orbit.py with the sim.
GIMBAL_DEADBAND_DEG = 0.5
GIMBAL_HARD_DEG = 2.5
# After a target change the servo may still be moving for its command lag
# plus its settle (tank_gimbal_calib.json latency_s 0.17, settle_s 0.10), so
# no frame is asked for inside that window.
GIMBAL_QUIET_S = 0.17 + 0.10 + 0.05
# The wanted angle is low-passed before the deadband sees it. On the circle
# it is meant to be CONSTANT, so what moves it tick to tick is noise: the
# reported yaw rate stepping in whole board counts (3.07 deg/s, carried ~0.5 s
# ahead by the pose age and the gimbal lag) and the pose's own jitter (2 mm
# at 0.5 m is 0.23 deg of bearing). A real change, the path drifting off the
# circle, takes seconds, so a quarter second costs no aim.
#
# MEASURED, 4 randomised laps per row, worst seed (tests/test_weld_orbit.py
# plant; weld image speed at the shot, px/s):
#
#                          chassis R 1.125 m          chassis R 0.5 m
#                       p95  worst  re-aims/lap    p95  worst  re-aims/lap
#   nothing smoothed    230   407      143         300   422      276
#   this, 0.25 s        231   367       47         222   377       56
#   (v, w) smoothed     371   437      107         358   533      215
#
# Smoothing (v, w) instead was tried and REJECTED: the same prediction feeds
# the circle controller, which then wobbles, and the smear got worse.
GIMBAL_WANT_TAU_S = 0.25


class GimbalLock:
    def __init__(self, want_tau_s: Optional[float] = None) -> None:
        self.sent: Optional[Tuple[float, float]] = None
        self.changed_t = -1e9
        self.hold = False
        self.changes = 0
        # Read at construction, not at definition, so a test can switch it.
        self.want_tau = float(GIMBAL_WANT_TAU_S if want_tau_s is None
                              else want_tau_s)
        self._want: Optional[Tuple[float, float]] = None
        self._want_t: Optional[float] = None

    def _smooth(self, t: float, want: Tuple[float, float]) -> Tuple[float, float]:
        w = (float(want[0]), float(want[1]))
        if self._want is None or self.want_tau <= 0.0:
            self._want = w
        else:
            a = 1.0 - math.exp(-max(0.0, t - self._want_t) / self.want_tau)
            self._want = (self._want[0] + a * wrap_deg(w[0] - self._want[0]),
                          self._want[1] + a * (w[1] - self._want[1]))
        self._want_t = t
        return self._want

    def update(self, t: float, want: Tuple[float, float]) -> Tuple[float, float]:
        # Past the stop is not sent: the board clamps it anyway, and a target
        # it can never reach is retried and counted as a fault by the driver.
        # A recorded aim AT the stop (tilt_limit_deg) lands here every tick.
        want = (float(want[0]), min(float(want[1]), GB.TILT_MAX_DEG))
        want = self._smooth(t, want)
        if self.sent is None:
            self.sent, self.changed_t = (float(want[0]), float(want[1])), t
            self.changes += 1
            return self.sent
        d = max(abs(want[0] - self.sent[0]), abs(want[1] - self.sent[1]))
        if d > (GIMBAL_HARD_DEG if self.hold else GIMBAL_DEADBAND_DEG):
            self.sent, self.changed_t = (float(want[0]), float(want[1])), t
            self.changes += 1
        return self.sent


    def quiet(self, t: float) -> bool:
        return t - self.changed_t >= GIMBAL_QUIET_S


# ==========================================================================
# the rates the pose is carried forward with
# ==========================================================================

# The pose is ~0.29 s old when read and is carried forward to NOW (and on by
# the gimbal's 0.17 s lag) at some (v, w). The node's reported w is the
# ENCODERS', and on the first real lap (2026-10-05 14:38) it spiked to -0.52
# rad/s on a -0.25 command as the AMR started, then swung to +0.07, inside
# half a second: carried 0.3 s that is an 8 deg heading jump, which threw the
# aim 10 deg and rotated the image lock's unwarp until it lost the weld. The
# sim never showed it because the sim's w is the truth.
#
# So the measured rates are TRUSTED ONLY NEAR THE COMMAND: each is clamped to
# a band round a first-order-lagged model of what this mission sent (the board
# tracks a command to 1%, CLAUDE.md 11.2; the chassis takes ~0.2 s to
# follow). The band is wide enough for any real floor (the sim's yaw gain
# spans 0.8-1.25 of the model, so a true w never leaves it and the sim is
# unchanged) and narrow enough to clip a spike: the -0.52 on a -0.25 command
# becomes ~-0.33, an 8 deg heading jump becomes ~1.4.
#
# Two versions were measured in the sim and REJECTED (tests/test_weld_orbit,
# 53 checks): predicting from the command alone (51 pass: shot smear p95 279
# against 250, one lap 1.71 deg off) and the command scaled by a learned yaw
# gain (50 pass). Both throw away a measurement that is good most of the time.
CMD_MODEL_TAU_S = 0.2
RATE_BAND_FRAC = 0.30
RATE_BAND_MIN_W = 0.08       # rad/s
RATE_BAND_MIN_V = 0.03       # m/s
# Track mode does not know the operator's command, so it smooths the
# reported rates instead.
TRACK_VEL_TAU_S = 0.3


class CommandModel:
    """The rates to carry the pose forward with: the MEASURED ones, clamped
    to a band round a lagged model of the command sent."""

    def __init__(self, tau_s: float = CMD_MODEL_TAU_S):
        self.tau = float(tau_s)
        self.v = self.w = 0.0          # what predict() uses
        self.m_v = self.m_w = 0.0      # the lagged command
        self.clipped = 0               # ticks a measured rate was clipped
        self._cmd = (0.0, 0.0)
        self._t: Optional[float] = None

    def advance(self, t: float, v_meas: Optional[float] = None,
                w_meas: Optional[float] = None) -> Tuple[float, float]:
        if self._t is not None:
            a = 1.0 - math.exp(-max(0.0, t - self._t) / self.tau)
            self.m_v += a * (self._cmd[0] - self.m_v)
            self.m_w += a * (self._cmd[1] - self.m_w)
        self._t = t

        def clamp(meas, model, frac, floor_):
            if meas is None or not math.isfinite(meas):
                return model
            band = max(floor_, frac * abs(model))
            out = min(max(meas, model - band), model + band)
            if out != meas:
                self.clipped += 1
            return out
        self.v = clamp(v_meas, self.m_v, RATE_BAND_FRAC, RATE_BAND_MIN_V)
        self.w = clamp(w_meas, self.m_w, RATE_BAND_FRAC, RATE_BAND_MIN_W)
        return self.v, self.w

    def command(self, drive: Optional[Tuple[float, float]]) -> None:
        self._cmd = ((0.0, 0.0) if drive is None
                     else (float(drive[0]), float(drive[1])))


class RateSmoother:
    """Exponential smoothing of reported (v, w), for track mode."""

    def __init__(self, tau_s: float = TRACK_VEL_TAU_S):
        self.tau = float(tau_s)
        self.v = self.w = 0.0
        self._t: Optional[float] = None

    def update(self, t: float, v: float, w: float) -> Tuple[float, float]:
        if self._t is None:
            self.v, self.w = float(v), float(w)
        else:
            a = 1.0 - math.exp(-max(0.0, t - self._t) / self.tau)
            self.v += a * (float(v) - self.v)
            self.w += a * (float(w) - self.w)
        self._t = t
        return self.v, self.w


# ==========================================================================
# the image lock: where the weld IS, from the camera (weld_lock.py)
# ==========================================================================

# The weld is LOST, and the AMR stops where it is with the gimbal holding on
# the last estimate, when the tracker has REJECTED this many frames in a row,
# or when no fix at all has come for VISION_FRESH_S. Rejections, not age, are
# the primary test: frames shot while the gimbal is re-aiming are skipped
# rather than tried (GimbalLock.quiet), and at a 0.5 m circle the gimbal
# re-aims several times a second, so a fix can be 0.6 s old on a lock that
# is perfectly healthy. Measured in the sim: an age test of 0.6 s stopped the
# AMR 61 times in one 85 s lap with nothing wrong.
VISION_MAX_MISSES = 3
VISION_FRESH_S = 2.0
# Lost this long and the run aborts, naming the tracker's last reason.
VISION_ABORT_S = 8.0
# Fixes on the current lock before the AMR may move at all.
VISION_MIN_FIXES = 3
# The image may move the weld this far from where it was SAID to be, and no
# further. The circle's centre follows it, and every metre it moves comes out
# of the clearance to the zone (OrbitGeometry.gap_worst_m), so it is bounded.
VISION_MAX_SHIFT_M = 0.10
# The circle's centre follows the fixes with this time constant. Slow on
# purpose: the radial controller must not chase frame-to-frame noise, and the
# estimate's own wander (the mount's error rotating round the circle, a
# centimetre or two) is a lap-long motion.
CENTRE_TAU_S = 2.0
# The aim takes each fix with this weight. Fixes are good to a pixel or two
# (tests/test_weld_orbit.py); the rest smooths a single bad one.
AIM_ALPHA = 0.7
# A lock request not answered by a fix in this long is asked again.
LOCK_RETRY_S = 2.0
# A lock is asked for once the SAID weld is this close to the frame centre:
# well inside the 6.4 deg half-height, so the patch round it is in the
# picture (FloorTracker.lock refuses otherwise), and loose enough that a
# start where the tilt stop keeps the aim 2-3 deg off can still lock.
LOCK_AIM_DEG = 4.0

# OrbitMission._at_stop: how far inside the circle a start must be before the
# tilt stop alone may excuse the aim (1 cm: at the recorded circle the aim is
# exactly at the stop, so anything inside needs more), and how close to the
# stop the MEASURED tilt must sit to count as on it (it read 29.98 at the
# 2026-11-19 abort, and sags PAST the stop under the Blackfly: 30.77 at 30
# commanded on 2026-10-05, OrbitGeometry.solve's note).
AT_STOP_INSIDE_M = 0.01
AT_STOP_TILT_DEG = 0.5
# OrbitMission._low_at_stop: a station is still shot with the weld this far
# below where the tilt stop leaves the camera. The picture's half-height is
# 9.95 deg (HALF_VFOV_DEG), so 4 deg keeps the weld in its middle 40% below
# the centre, never cut off.
AT_STOP_SHOT_MAX_DEG = 4.0


class WeldEstimate:
    """The weld's floor position as the camera measures it, two ways.

    `aim`: fast, for the gimbal. `centre`: slow, for the circle. Both start at
    where the weld was SAID to be and both follow a NEW lock (a different
    `lock_id`, e.g. the operator clicked another point) from its first fix.
    A fix further than `max_shift_m` from the said position is refused and
    counted, never followed: the tape and the image disagreeing by that much
    means one of them is wrong, and a human has to say which.
    """

    def __init__(self, xy0: Sequence[float],
                 max_shift_m: float = VISION_MAX_SHIFT_M):
        self.xy0 = (float(xy0[0]), float(xy0[1]))
        # What the max_shift bound is measured from: the said position until
        # the operator presses Start, then the weld as clicked (OrbitMission).
        self.ref = self.xy0
        self.max_shift = float(max_shift_m)
        self.aim = self.xy0
        self.centre = self.xy0
        self.lock_id: Optional[int] = None
        self.n = 0                    # fixes on the current lock
        self.total = 0
        self.last_t: Optional[float] = None   # newest fix USED
        self._seen: Optional[Tuple] = None    # newest fix SEEN, for dedupe
        self.far_run = 0              # consecutive refused-as-too-far fixes
        self.far_total = 0

    def update(self, fix) -> bool:
        """Take a fix (anything with .t, .xy, .lock_id). True if used."""
        if fix is None:
            return False
        key = (fix.lock_id, fix.t)
        if key == self._seen:
            return False                     # the same fix handed over twice
        self._seen = key
        new_lock = fix.lock_id != self.lock_id
        xy = (float(fix.xy[0]), float(fix.xy[1]))
        if math.hypot(xy[0] - self.ref[0], xy[1] - self.ref[1]) > self.max_shift:
            self.far_run += 1
            self.far_total += 1
            return False
        self.far_run = 0
        if new_lock:
            self.lock_id = fix.lock_id
            self.n = 0
            self.aim = xy
            if self.total == 0:
                self.centre = xy             # the first lock: AMR is parked
            dt = 0.0
        else:
            dt = max(0.0, fix.t - (self.last_t if self.last_t is not None
                                   else fix.t))
            self.aim = (AIM_ALPHA * xy[0] + (1 - AIM_ALPHA) * self.aim[0],
                        AIM_ALPHA * xy[1] + (1 - AIM_ALPHA) * self.aim[1])
        a = 1.0 - math.exp(-dt / CENTRE_TAU_S)
        self.centre = (self.centre[0] + a * (xy[0] - self.centre[0]),
                       self.centre[1] + a * (xy[1] - self.centre[1]))
        self.n += 1
        self.total += 1
        self.last_t = fix.t
        return True

    def fresh(self, t: float, fresh_s: float = VISION_FRESH_S,
              misses: int = 0, max_misses: int = VISION_MAX_MISSES) -> bool:
        return (self.n > 0 and self.last_t is not None
                and t - self.last_t <= fresh_s and misses < max_misses)

    def shift_m(self) -> float:
        return math.hypot(self.centre[0] - self.xy0[0],
                          self.centre[1] - self.xy0[1])


# ==========================================================================
# the mission: acquire, enter the circle, orbit and capture, stop
# ==========================================================================

ACQUIRE, ENTER, ORBIT, PAUSE, DONE, ABORT = (
    "acquire", "enter", "orbit", "pause", "done", "abort")
FOCUS = "focus"             # MissionConfig.focus: on the circle, stopped,
                            # waiting for the runner's autofocus

PENDING_TIMEOUT_S = 2.0     # a capture request unanswered this long is dropped
PAUSE_SETTLE_S = 0.3        # stopped at a station this long before shooting:
                            # ~1.2 coast time constants (FALL_TAU_S 0.26)
PAUSE_TIMEOUT_S = 5.0       # beyond pause_s, give up on this station's stop
PAUSE_BLIND_S = 1.5         # coasting with no fix: wait this long for one,
                            # then shoot on the last weld position
# No picture for this long after the orbit starts. The chassis is still
# changing from the entry speed to the orbit's, and the gimbal holds still
# through a burst, so the weld drifts across the frame inside it: measured in
# the sim at 0.5 m, every one of the worst shots of three laps was station 0
# or 1, 150-275 px off centre against a lap median of 30-50. Station 0's
# window passes untaken and is picked up at the end of the lap.
ORBIT_SETTLE_S = 1.5
# A station is shot within this of its mark. Pranav, 2026-10-13: "every 45
# degrees i need an image". The window used to be half a spacing either side
# and the AMR stops the moment a window opens, so at 45 deg every stop was
# shot about 18 deg EARLY and stations 0 and 1 came 5 deg apart
# (WELD_INSPECTION.md 8.28). 5 deg is just over the coast from deciding to
# stop to the shot, measured 3.4-4.9 deg on that lap at 0.15 m/s, so the shot
# lands within a degree or two of the mark. At 10 deg spacing it IS the old
# half-spacing window, so a 10 deg run behaves exactly as before.
STATION_TOL_DEG = 5.0
# Stop-and-shoot (pause_s > 0): nothing is shot while moving, so the slow
# orbit speed (chosen for a sharp picture IN MOTION) buys nothing between
# stops. Pranav, 2026-10-06, after the first locked lap: "it drives super slow
# around the weld... stop capture images and then drive and stop again".
# 0.12 m/s is 1.9x the moving-shot speed and under weld_base's 0.15 m/s cap;
# it coasts FALL_TAU_S 0.26 s x 0.12 = 3 cm after the stop, 3 deg of azimuth
# at 0.6 m, well inside a 30 deg station window.
TRANSIT_SPEED_MS = 0.12


@dataclass
class MissionConfig:
    v_orbit: float = 0.0          # 0 -> orbit_speed_for_counts(geo, 2)
    v_enter: float = 0.07
    station_deg: float = 10.0
    station_tol_deg: float = STATION_TOL_DEG
    # One lap, then DONE with any missed station reported. Pranav,
    # 2026-10-13, choosing "finish at 360" after a lap that missed station 5
    # drove on to 567 deg for it and ended on the far side of the weld. The
    # lap ends at Stations.lap_end() (360 + tol) so a station 0 skipped while
    # the orbit settled is still taken on the way past the start. 2.0 brings
    # back a second lap that takes only the missed stations.
    max_laps: float = 1.0
    aim_tol_deg: float = 1.5      # measured gimbal vs the lock, to capture
    settle_s: float = 0.5         # aim inside tolerance this long to start
    acquire_timeout_s: float = 8.0
    enter_tol_m: float = 0.04
    enter_heading_deg: float = 6.0
    enter_hold_s: float = 1.0
    enter_timeout_s: float = 40.0
    start_max_m: float = 0.6      # refuse if the AMR starts further off
    abort_radial_m: float = 0.20
    stale_s: float = 1.0          # pose or gimbal older than this aborts
    stall_s: float = 5.0          # no azimuth progress this long aborts
    pause_s: float = 0.0          # >0: stop at each station for this long
    close_lap: bool = True        # finish the circle back to the start
    v_transit: float = 0.0        # with pause_s: speed between stops;
                                  # 0 -> TRANSIT_SPEED_MS
    pose_age_s: float = POSE_AGE_S
    gimbal_lag_s: float = GIMBAL_LAG_S
    # The image lock (weld_lock.py). On: the gimbal aims at the weld the
    # camera MEASURES, the circle is centred on it, the AMR stops whenever it
    # is lost, and a picture is only taken while a fresh fix says the weld is
    # within aim_tol_deg of the middle of the frame.
    vision: bool = False
    vision_fresh_s: float = VISION_FRESH_S
    vision_max_misses: int = VISION_MAX_MISSES
    vision_abort_s: float = VISION_ABORT_S
    vision_min_fixes: int = VISION_MIN_FIXES
    vision_max_shift_m: float = VISION_MAX_SHIFT_M
    # With the image lock the aim at a shot is MEASURED, so the gate can be
    # tight: 0.75 deg is 8 mm at 0.65 m, 120 px of a 1024 px half-height.
    vision_aim_tol_deg: float = 0.75
    # DRIVE ON through a stretch with no fix, on the last weld position, for
    # up to this many degrees round the circle (and vision_coast_s), instead
    # of stopping. For the MARKER lock (weld_lock.MarkerTracker): its markers
    # take turns in the picture and a gap between them is expected, and a
    # marker is re-found from scratch when it comes back. 0 = stop at once,
    # which the floor lock needs (its reference goes stale while it is lost).
    # No picture is taken without a fresh fix either way.
    vision_coast_deg: float = 0.0
    vision_coast_s: float = 15.0
    # At a STOP the picture only has to hold the whole plate, not be centred
    # to a centimetre: the frame at the 0.722 m focus was 19.3 x 16.1 cm with
    # the Fujinon (30.3 x 25.3 with the 16 mm liquid lens), the plate
    # 13 x 14.5 cm, so 2.4 cm of slack each side across the width (now 8.6).
    # 1.75 deg at 0.722 m is 2.2 cm. On 2026-10-06 12:21 two stops in a row
    # settled 1.53 deg off (quiet, lock solid) and timed out with no picture
    # under the 0.75 deg gate. Shooting in motion keeps 0.75.
    pause_aim_tol_deg: float = 1.75
    # AUTOFOCUS (Pranav, 2026-11-19: "make it auto focus everytime to make
    # sure its not blurred"). On: once the AMR has settled onto the circle
    # it stops in FOCUS and asks the runner for an autofocus (Out.
    # focus_request) before the first picture, because every stop on the
    # circle is then at the lap's own distance; and a stop whose burst the
    # runner reports BLURRED is refocused once and shot again. The same code
    # recorded with the aim gave a sharp lap at 13:15 and blurred ones at
    # 13:41 and 13:52 that day, so a stored code is not trusted.
    focus: bool = False
    focus_timeout_s: float = 45.0   # no answer by then: carry on, say so
    # A blurred stop refocused once and shot again. Off: Pranav asked for ONE
    # sweep at the weld and nothing else for now.
    refocus_on_blur: bool = False


@dataclass
class Obs:
    """What the runner hands the mission each tick."""
    t: float                                  # monotonic, seconds
    pose: Optional[Tuple[float, float, float]] = None   # RAW, as published
    pose_rx_t: Optional[float] = None         # when that pose was received
    v: float = 0.0
    w: float = 0.0
    gimbal: Optional[Tuple[float, float]] = None        # MEASURED, commanded frame
    gimbal_rx_t: Optional[float] = None
    mode: str = "MANUAL"
    safety: str = "ok"
    vision: Optional[object] = None           # newest weld_lock.Fix, or None
    vision_note: str = ""                     # the tracker's last reason
    vision_misses: int = 0                    # frames rejected in a row
    vision_lock_id: Optional[int] = None      # the tracker's CURRENT lock
    go: bool = True                           # the operator has said start
    focus_done: Optional[int] = None          # id of the newest FINISHED focus
                                              # (Out.focus_request), done or failed


@dataclass
class Out:
    phase: str
    drive: Optional[Tuple[float, float]] = None
    gimbal: Optional[Tuple[float, float]] = None
    capture: Optional[Dict] = None
    lock_request: Optional[Tuple[float, float]] = None   # lock the image here
    focus_request: Optional[int] = None       # autofocus now; the id comes
                                              # back in Obs.focus_done
    events: List[Tuple[str, Dict]] = field(default_factory=list)
    tele: Dict = field(default_factory=dict)


class OrbitMission:
    """The whole capture at one weld as a state machine. No I/O, no clock.

    ACQUIRE  the AMR is still; the gimbal slews onto the weld and must settle
    ENTER    drive onto the circle; refused if the start is far off it
    ORBIT    follow the circle, keep the lock, owe a picture every station
    PAUSE    (only with pause_s) stopped at a station, shooting
    DONE     every station taken, or the laps ran out with some missed
    ABORT    something a human must look at, named in `reason`

    The lock runs in EVERY phase, including DONE and ABORT: the gimbal keeps
    pointing at the weld while the AMR stops.
    """

    def __init__(self, geo: OrbitGeometry, mount: CF.CameraMount,
                 cfg: Optional[MissionConfig] = None,
                 gains: Optional[OrbitGains] = None):
        self.geo = geo
        self.mount = mount
        self.cfg = cfg or MissionConfig()
        self.ctl = OrbitController(geo, gains)
        self.v_orbit = (self.cfg.v_orbit if self.cfg.v_orbit > 0
                        else orbit_speed_for_counts(geo, 2))
        # Between stops nothing is shot, so drive faster (TRANSIT_SPEED_MS).
        self.v_drive = (self.v_orbit if self.cfg.pause_s <= 0.0 else
                        (self.cfg.v_transit if self.cfg.v_transit > 0
                         else TRANSIT_SPEED_MS))
        self.phase = ACQUIRE
        self.reason = ""
        self.stations: Optional[Stations] = None
        self._t0: Optional[float] = None
        self._phase_t = 0.0
        self._ok_since: Optional[float] = None
        self._last_progress = (0.0, 0.0)       # (t, progress)
        self._pending: Optional[int] = None
        self._pending_t = 0.0
        self._paused_idx: Optional[int] = None   # the window paused in
        self._paused_k = -1
        self._pause_shot = False
        self.max_abs_er = 0.0
        self.lock = GimbalLock()
        self.est = WeldEstimate((geo.cx, geo.cy), self.cfg.vision_max_shift_m)
        self._lock_req_t: Optional[float] = None
        self._lost_since: Optional[float] = None
        self._lost_prog = 0.0
        self._hold_since: Optional[float] = None
        self.holds = 0                 # times the AMR stopped for a lost lock
        self.hold_s = 0.0
        self.rates = CommandModel()
        # ACQUIRE's clock: restarted while the run waits for the operator and
        # whenever the lock changes (a click), so a re-lock taken after a
        # minute of looking at the page gets its own acquire_timeout_s.
        self._acq_t: Optional[float] = None
        self._acq_lock_id: Optional[int] = None
        self._orbit_t0 = 0.0
        # Autofocus (MissionConfig.focus): the ids handed out, the one being
        # waited for and since when, and the station already refocused once.
        self._focus_n = 0
        self._focus_wait: Optional[int] = None
        self._focus_t = 0.0
        self._refocus_k: Optional[int] = None    # station refocused for
        self._want_refocus = False
        self.focus_requests = 0
        self.focus_timeouts = 0

    # -- helpers ------------------------------------------------------------

    def _ask_focus(self, t: float, out: Out) -> None:
        self._focus_n += 1
        self._focus_wait = self._focus_n
        self._focus_t = t
        self.focus_requests += 1
        out.focus_request = self._focus_n

    def _focus_answered(self, obs: Obs, t: float, out: Out) -> bool:
        """True once the focus asked for has finished (or timed out)."""
        if self._focus_wait is None:
            return True
        if obs.focus_done is not None and obs.focus_done >= self._focus_wait:
            self._focus_wait = None
            return True
        if t - self._focus_t > self.cfg.focus_timeout_s:
            self.focus_timeouts += 1
            out.events.append(("focus_timeout", {
                "t": round(t, 3), "after_s": round(t - self._focus_t, 1)}))
            self._focus_wait = None
            return True
        return False

    def _start_orbit(self, t: float, out: Out, theta: float) -> None:
        self.stations = Stations(self.cfg.station_deg, self.geo.direction,
                                 theta, self.cfg.station_tol_deg)
        self._orbit_t0 = t
        self._last_progress = (t, 0.0)
        self._set(ORBIT, t, out, theta_deg=round(math.degrees(theta), 2),
                  v_orbit=round(self.v_orbit, 4))

    def _set(self, phase: str, t: float, out: Out, **info) -> None:
        out.events.append((phase, dict(info, t=round(t, 3))))
        self.phase = phase
        self._phase_t = t
        self._ok_since = None

    def _abort(self, t: float, out: Out, reason: str) -> None:
        self.reason = reason
        self._set(ABORT, t, out, reason=reason)

    def _at_stop(self, obs: Obs, g_age: Optional[float], e_r: float,
                 pan: float, tilt: float) -> bool:
        """The only thing between the camera and the weld is the tilt stop,
        and the AMR is inside the circle, where moving out cures it: the
        gimbal's MEASURED pan on the weld (within aim_tol_deg), its measured
        tilt AT the stop, the weld asking for more tilt than the stop gives,
        and the AMR more than AT_STOP_INSIDE_M inside the circle. Outside the
        circle more tilt is never needed, so nothing there passes."""
        if obs.gimbal is None or g_age is None or g_age > self.cfg.stale_s:
            return False
        return (e_r < -AT_STOP_INSIDE_M
                and tilt > GB.TILT_MAX_DEG
                and float(obs.gimbal[1]) >= GB.TILT_MAX_DEG - AT_STOP_TILT_DEG
                and abs(wrap_deg(float(obs.gimbal[0]) - pan))
                <= self.cfg.aim_tol_deg)

    def _low_at_stop(self, obs: Obs, g_age: Optional[float], pan: float,
                     tilt: float) -> bool:
        """At a station stop: the camera on the weld left to right and as far
        down as it goes, the weld wanting at most AT_STOP_SHOT_MAX_DEG more.
        The weld is then in the picture, low; shooting it beats skipping the
        station, which is what the stop otherwise does after its timeout."""
        if obs.gimbal is None or g_age is None or g_age > self.cfg.stale_s:
            return False
        return (GB.TILT_MAX_DEG < tilt <= GB.TILT_MAX_DEG + AT_STOP_SHOT_MAX_DEG
                and float(obs.gimbal[1]) >= GB.TILT_MAX_DEG - AT_STOP_TILT_DEG
                and abs(wrap_deg(float(obs.gimbal[0]) - pan))
                <= self.cfg.pause_aim_tol_deg)

    def capture_result(self, station: int, ok: bool, blurry: bool = False) -> None:
        """The runner reports whether the station's frames were usable, and
        whether a refused burst was refused for BLUR (then, with focus on,
        this stop is refocused once and shot again)."""
        if self.stations is None:
            return
        if ok:
            self.stations.take(station)
        elif (blurry and self.cfg.focus and self.cfg.refocus_on_blur
              and self.phase == PAUSE
              and station == self._paused_k and self._refocus_k != station):
            self._refocus_k = station
            self._want_refocus = True
        if self._pending == station:
            self._pending = None

    def pose_now(self, obs: Obs) -> Optional[Tuple[float, float, float]]:
        """The raw pose carried forward to NOW by its expected age."""
        if obs.pose is None or obs.pose_rx_t is None:
            return None
        dt = self.cfg.pose_age_s + max(0.0, obs.t - obs.pose_rx_t)
        return predict(obs.pose, self.rates.v, self.rates.w, dt)

    # -- the tick -----------------------------------------------------------

    def step(self, obs: Obs) -> Out:
        """One tick. The rates used to carry the pose forward follow the
        command this mission SENT (CommandModel), not the reported ones."""
        self.rates.advance(obs.t, obs.v, obs.w)
        out = self._step(obs)
        self.rates.command(out.drive)
        return out

    def _step(self, obs: Obs) -> Out:
        cfg, geo = self.cfg, self.geo
        t = obs.t
        if self._t0 is None:
            self._t0 = t
            self._phase_t = t
        out = Out(self.phase)

        now = self.pose_now(obs)
        if now is None:
            if self.phase not in (DONE, ABORT):
                self._abort(t, out, "no pose from the node")
            out.phase, out.drive = self.phase, (0.0, 0.0)
            return out

        # WHERE THE WELD IS. Said (geo.weld) until the image lock has a fix,
        # then MEASURED: the gimbal aims at the measured point and the circle
        # is centred on it (slowly, WeldEstimate.centre).
        vis = cfg.vision
        target = geo.weld
        if vis:
            self.est.update(obs.vision)
            if self.est.n > 0:
                target = (self.est.aim[0], self.est.aim[1], geo.wz)
                self.ctl.centre = self.est.centre
        # A fix from a lock the tracker has since REPLACED (the operator
        # clicked elsewhere) is not this lock's fix, however fresh it is.
        same_lock = (obs.vision_lock_id is None
                     or obs.vision_lock_id == self.est.lock_id)
        vis_ok = (not vis) or (self.est.fresh(t, cfg.vision_fresh_s,
                                              obs.vision_misses,
                                              cfg.vision_max_misses)
                               and self.est.n >= cfg.vision_min_fixes
                               and same_lock)

        # THE LOCK, every phase. Aimed for where the chassis will be when the
        # gimbal has finished moving.
        ahead = predict(now, self.rates.v, self.rates.w, cfg.gimbal_lag_s)
        pan, tilt, _lens, slant_ahead = look_at(ahead, target, self.mount)
        # Hold the gimbal still (re-aim only past GIMBAL_HARD_DEG) during a
        # burst, and BETWEEN STOPS: nothing is shot in transit, and every small
        # re-aim makes the image lock skip frames (it tracks only once the
        # gimbal has been quiet for GIMBAL_QUIET_S). On 2026-10-06 12:21 the
        # floor lock got 2 fixes across a 30 deg transit and lost the weld at
        # the next stop. The full deadband returns at each stop.
        self.lock.hold = (self._pending is not None
                          or (cfg.pause_s > 0.0 and self.phase == ORBIT))
        out.gimbal = self.lock.update(t, (pan, tilt))

        e_r, e_psi, theta = self.ctl.errors(now)
        _p, _t, _l, slant = look_at(now, target, self.mount)
        aim = None
        g_age = None
        if obs.gimbal is not None and obs.gimbal_rx_t is not None:
            g_age = obs.t - obs.gimbal_rx_t
            aim = aim_error_deg(now, target, self.mount, *obs.gimbal)
        out.tele = {"x": now[0], "y": now[1], "yaw": now[2], "e_r": e_r,
                    "e_psi_deg": math.degrees(e_psi),
                    "theta_deg": math.degrees(theta), "slant": slant,
                    "pan_cmd": pan, "tilt_cmd": tilt, "aim_deg": aim,
                    "gimbal_age": g_age,
                    "gim_meas": None if obs.gimbal is None else
                    [round(float(obs.gimbal[0]), 3), round(float(obs.gimbal[1]), 3)],
                    "gim_sent": None if self.lock.sent is None else
                    [round(self.lock.sent[0], 3), round(self.lock.sent[1], 3)]}
        if vis:
            out.tele.update(vis_ok=vis_ok, vis_n=self.est.n,
                            weld_x=target[0], weld_y=target[1],
                            shift_cm=100.0 * self.est.shift_m(),
                            vis_note=obs.vision_note)

        if self.phase in (DONE, ABORT):
            out.phase, out.drive = self.phase, (0.0, 0.0)
            return out

        # -- the guards that stop everything --------------------------------
        if obs.mode != "MANUAL":
            self._abort(t, out, f"the node left MANUAL (mode {obs.mode}); an "
                                f"operator or the estop took the wheels")
        elif obs.pose_rx_t is not None and t - obs.pose_rx_t > cfg.stale_s:
            self._abort(t, out, f"pose {t - obs.pose_rx_t:.1f} s old")
        elif self.phase != ACQUIRE and (g_age is None or g_age > cfg.stale_s):
            self._abort(t, out, "the gimbal stopped reporting its angle")
        elif vis and self.est.far_run >= 10:
            self._abort(t, out,
                        f"the camera puts the weld more than "
                        f"{100 * cfg.vision_max_shift_m:.0f} cm from where it "
                        f"was given (once started: from the weld as clicked); "
                        f"the given position, the lock or the odometry is wrong")
        if self.phase == ABORT:
            out.phase, out.drive = self.phase, (0.0, 0.0)
            return out

        # Two gates. To ACQUIRE and to drive, the weld only has to be well
        # inside the frame (aim_tol_deg, 1.5). To SHOOT with the image lock it
        # has to be MEASURED near the middle (vision_aim_tol_deg, 0.75). Using
        # the tight one for both stalled a start a few cm inside the circle,
        # where the weld needs more tilt than the 30 deg stop gives and the
        # aim cannot get under 1.3 deg until the AMR has moved.
        aim_ok = (aim is not None and g_age is not None
                  and g_age <= cfg.stale_s and aim <= cfg.aim_tol_deg)
        shot_ok = aim_ok and (not vis or aim <= cfg.vision_aim_tol_deg)

        # With the image lock, a lock is asked for once the gimbal has settled
        # on the SAID position, and asked again while no fix comes back. The
        # runner may also lock elsewhere (the operator's click); the estimate
        # follows whichever lock is newest. Asked in ANY phase until the first
        # fix (2026-11-19, the plate lock): an approach that stops inside the
        # circle at the tilt stop drives onto it unlocked (`_at_stop`), and
        # the weld only comes into the picture on the way. The runner ignores
        # a request while a lock exists, so this never replaces one.
        # Only once the said weld is near the middle of the picture: asked
        # while the tilt stop still held it off the bottom, the floor lock
        # took a weak reference and the lap aborted (tests/test_weld_lock.py
        # seeds 1 and 2, 2026-11-19).
        if (vis and self.est.n == 0 and aim is not None
                and aim <= LOCK_AIM_DEG
                and self.lock.quiet(t)
                and (self._lock_req_t is None
                     or t - self._lock_req_t > LOCK_RETRY_S)):
            out.lock_request = (float(target[0]), float(target[1]))
            self._lock_req_t = t

        # -- ACQUIRE --------------------------------------------------------
        if self.phase == ACQUIRE:
            out.drive = (0.0, 0.0)
            if abs(e_r) > cfg.start_max_m:
                start = geo.tangent_pose(theta)
                self._abort(t, out,
                            f"the AMR is {abs(e_r):.2f} m off the circle; drive "
                            f"it within {cfg.start_max_m:.2f} m first, e.g. to "
                            f"({start[0]:.2f}, {start[1]:.2f})")
            # With the image lock, being LOCKED is the proof the weld is in the
            # picture, and that is all driving needs: a start a few cm inside
            # a 0.5 m circle wants more tilt than the 30 deg stop gives, so the
            # aim cannot close until the AMR has moved out onto the circle.
            # Waiting for it there aborted a lap that was already locked.
            #
            # WITHOUT the image lock the same trap is `_at_stop` (2026-11-19
            # 12:55, --approach --no-vision): the recorded aim sat AT the
            # stop, the approach arrived 0.23 m from the lap's start but
            # 0.15 m INSIDE the circle, the weld wanted 46 deg of tilt against
            # the 30 the gimbal has, and the lap aborted after 8 s with the
            # camera right left to right. So: pan settled on the weld, tilt
            # sitting at the stop, the weld asking for more, and the AMR
            # inside the circle -> drive onto the circle, which is what cures
            # it. Pictures are still taken only on aim_ok, at every station.
            elif ((vis_ok and self.lock.quiet(t)) or
                  (self.est.n == 0 and self._at_stop(obs, g_age, e_r, pan, tilt))
                  if vis
                  else (aim_ok or self._at_stop(obs, g_age, e_r, pan, tilt))) \
                    and obs.go:
                self._ok_since = self._ok_since if self._ok_since else t
                if t - self._ok_since >= cfg.settle_s:
                    self._set(ENTER, t, out,
                              aim_deg=None if aim is None else round(aim, 3),
                              **({} if vis or aim_ok else
                                 {"start": f"{-100 * e_r:.0f} cm inside the "
                                           f"circle with the tilt at its stop; "
                                           f"driving out onto it"}),
                              **({"weld": [round(target[0], 4),
                                           round(target[1], 4)],
                                  "shift_cm": round(100 * self.est.shift_m(), 2)}
                                 if vis else {}))
                    # START IS THE OPERATOR SAYING WHERE THE WELD IS (it needs
                    # their click), so from here the shift bound measures
                    # drift during the lap from THAT, not from the taped
                    # position. 2026-10-06 16:32: the AMR was moved by hand
                    # to centre the plate, the click sat 14.6 cm from the
                    # taped spot, wheel drift added ~6-10 cm over the lap,
                    # and the 25 cm bound aborted it at its last station.
                    if vis and self.est.n > 0:
                        self.est.ref = self.est.centre
            else:
                self._ok_since = None
                waiting_go = ((vis_ok and self.lock.quiet(t)) if vis
                              else (aim_ok or self._at_stop(obs, g_age, e_r,
                                                            pan, tilt))) \
                    and not obs.go
                out.tele["waiting_go"] = waiting_go
                # The acquire clock runs only once Start is given. Before it,
                # the operator is still placing the AMR and choosing the weld,
                # and there may be nothing to lock yet: on 2026-10-06 the
                # automatic lock found a blank patch ("texture 1.25, need
                # 1.5"), so `waiting_go` never came true and this clock
                # aborted the run 8 s after launch, before anyone had clicked.
                if (self._acq_t is None or not obs.go
                        or self.est.lock_id != self._acq_lock_id):
                    self._acq_t = t
                    self._acq_lock_id = self.est.lock_id
                if obs.go and t - self._acq_t > cfg.acquire_timeout_s:
                    if not aim_ok and not (vis and self.est.n > 0):
                        why = (f"the gimbal did not settle on the weld in "
                               f"{cfg.acquire_timeout_s:.0f} s (aim error "
                               f"{'unknown' if aim is None else f'{aim:.1f} deg'})")
                    else:
                        why = (f"the camera could not lock onto the weld in "
                               f"{cfg.acquire_timeout_s:.0f} s: "
                               f"{obs.vision_note or 'no fix came back'}")
                    self._abort(t, out, why)
            out.phase = self.phase
            return out

        # -- LOST: the image lock has no fresh fix. Stop and wait, or (marker
        # lock, vision_coast_deg) drive on the last weld position for a while.
        # NOT while driving onto the circle before the first fix: ACQUIRE let
        # that start go unlocked (`_at_stop`) precisely because the weld is
        # out of the picture until the AMR has moved out, so stopping for
        # "lost" there would stop it where it can never see the weld.
        if vis and not vis_ok and not (self.phase == ENTER and self.est.n == 0):
            if self._lost_since is None:
                self._lost_since = t
                self._lost_prog = (self.stations.progress
                                   if self.stations is not None else 0.0)
                self.holds += 1
                out.events.append(("vision_lost", {
                    "t": round(t, 3), "note": obs.vision_note,
                    "phase": self.phase}))
            coast = (cfg.vision_coast_deg > 0.0 and self._hold_since is None
                     and self.phase in (ORBIT, PAUSE)
                     and self.stations is not None and self.est.n > 0
                     and (self.stations.progress - self._lost_prog
                          < cfg.vision_coast_deg)
                     and t - self._lost_since < cfg.vision_coast_s)
            if coast:
                out.tele["coast"] = True
            else:
                if self._hold_since is None:
                    self._hold_since = t
                    if cfg.vision_coast_deg > 0.0 and self.phase in (ORBIT, PAUSE):
                        out.events.append(("coast_end", {
                            "t": round(t, 3), "after_deg": round(
                                (self.stations.progress if self.stations is not None
                                 else 0.0) - self._lost_prog, 1)}))
                lost = t - self._hold_since
                if lost > cfg.vision_abort_s:
                    self._abort(t, out, f"lost the weld in the picture for "
                                        f"{t - self._lost_since:.0f} s "
                                        f"({obs.vision_note or 'no fix'})")
                out.drive = (0.0, 0.0)
                self._ok_since = None
                if self.stations is not None:
                    self._last_progress = (t, self.stations.progress)
                out.tele["hold"] = True
                out.phase = self.phase
                return out
        elif self._lost_since is not None:
            self.hold_s += t - (self._hold_since if self._hold_since is not None
                                else t)
            out.events.append(("vision_back", {
                "t": round(t, 3), "after_s": round(t - self._lost_since, 2)}))
            self._lost_since = None
            self._hold_since = None

        # -- ENTER ----------------------------------------------------------
        if self.phase == ENTER:
            v, w, _er, _ep = self.ctl.command(now, cfg.v_enter)
            out.drive = (v, w)
            settled = (abs(e_r) <= cfg.enter_tol_m
                       and abs(math.degrees(e_psi)) <= cfg.enter_heading_deg)
            if settled:
                self._ok_since = self._ok_since if self._ok_since else t
                if t - self._ok_since >= cfg.enter_hold_s:
                    if cfg.focus:
                        # On the circle: every stop from here is at this
                        # distance, so focus HERE, stopped, before any picture.
                        out.drive = (0.0, 0.0)
                        self._set(FOCUS, t, out,
                                  theta_deg=round(math.degrees(theta), 2))
                        self._ask_focus(t, out)
                    else:
                        self._start_orbit(t, out, theta)
            else:
                self._ok_since = None
                if t - self._phase_t > cfg.enter_timeout_s:
                    self._abort(t, out, f"did not settle onto the circle in "
                                        f"{cfg.enter_timeout_s:.0f} s (radial "
                                        f"error {e_r:+.3f} m)")
            out.phase = self.phase
            return out

        # -- FOCUS: stopped on the circle until the runner's autofocus answers
        if self.phase == FOCUS:
            out.drive = (0.0, 0.0)
            if self._focus_answered(obs, t, out):
                self._start_orbit(t, out, theta)
            out.phase = self.phase
            return out

        # -- ORBIT / PAUSE --------------------------------------------------
        st = self.stations
        prog = st.update(theta)
        self.max_abs_er = max(self.max_abs_er, abs(e_r))
        out.tele.update(progress_deg=prog, taken=len(st.done),
                        missed=len(st.missed))
        if abs(e_r) > cfg.abort_radial_m:
            self._abort(t, out, f"radial error {e_r:+.2f} m: off the circle")
            out.phase, out.drive = self.phase, (0.0, 0.0)
            return out
        # Every station taken is not the end of the lap: the last one is a
        # station spacing short of the start (315 deg at 45), and stopping
        # there left the AMR "almost there" (Pranav, 2026-10-06: "it didnt
        # make a full circle"). With close_lap it drives on, shooting
        # nothing, until it is back where the orbit began.
        # And a missed station does not send it round again unless max_laps
        # asks: the last lap ends at its lap_end, back at the start plus
        # station 0's window (WELD_INSPECTION.md 8.28).
        # A STOP ALREADY UNDER WAY IS FINISHED FIRST (2026-11-19 13:41): the
        # closing stop for station 0 began at 355 deg, the AMR coasted past
        # the lap's end at 365 while stopping, and the lap ended 1.1 s into
        # the stop with station 0 never shot.
        finishing_stop = self.phase == PAUSE and (
            (not self._pause_shot
             and t - self._phase_t <= cfg.pause_s + PAUSE_TIMEOUT_S)
            or self._want_refocus or self._focus_wait is not None)
        if st.complete() and cfg.close_lap and st.laps() < 1.0:
            out.tele["closing"] = True
        elif not finishing_stop and (
                st.complete() or st.progress >= (360.0 * (cfg.max_laps - 1.0)
                                                 + st.lap_end())):
            self._set(DONE, t, out, taken=len(st.done), missed=sorted(
                set(range(st.n)) - set(st.done)), laps=round(st.laps(), 3))
            out.phase, out.drive = self.phase, (0.0, 0.0)
            return out
        if prog > self._last_progress[1] + 1.0:
            self._last_progress = (t, prog)
        elif self.phase == ORBIT and t - self._last_progress[0] > cfg.stall_s:
            why = safety_why(obs.safety)
            self._abort(t, out, f"no progress round the circle for "
                                f"{cfg.stall_s:.0f} s: " + (
                                    why or f"blocked? safety {obs.safety}"))
            out.phase, out.drive = self.phase, (0.0, 0.0)
            return out

        owed = st.owed()
        in_band = abs(slant - geo.focus_m) <= geo.dist_tol_m()
        out.tele.update(owed=owed, in_band=in_band,
                        quiet=self.lock.quiet(t))

        # A request the runner never answered must not block every later
        # station: after PENDING_TIMEOUT_S it is forgotten and, if the window
        # is still open, asked for again.
        if self._pending is not None and t - self._pending_t > PENDING_TIMEOUT_S:
            out.events.append(("capture_timeout", {"station": self._pending,
                                                   "t": round(t, 3)}))
            self._pending = None

        if self.phase == PAUSE:
            out.drive = (0.0, 0.0)
            self._last_progress = (t, prog)    # standing still on purpose
            stopped = abs(obs.v) < 0.01 and abs(obs.w) < 0.02
            k = self._paused_k
            # A BLURRED burst at this stop (capture_result): refocus here, once,
            # then shoot the stop again with its own settle and timeout.
            if self._want_refocus and self._focus_wait is None:
                self._want_refocus = False
                out.events.append(("refocus", {"station": k, "t": round(t, 3)}))
                self._ask_focus(t, out)
            if self._focus_wait is not None:
                if not self._focus_answered(obs, t, out):
                    out.phase = self.phase
                    return out
                self._pause_shot = False
                self._phase_t = t
            # With the image lock, shoot only on a fix from a frame taken
            # AFTER the AMR came to rest: a fix from the drive in carries the
            # motion (and any pose/frame timing error) into the aim, and at a
            # stop there is time to wait for an honest one.
            rest_fix = (not vis or (self.est.last_t is not None
                                    and self.est.last_t
                                    >= self._phase_t + PAUSE_SETTLE_S))
            stop_ok = (aim is not None and g_age is not None
                       and g_age <= cfg.stale_s
                       and (aim <= cfg.pause_aim_tol_deg
                            or self._low_at_stop(obs, g_age, pan, tilt)))
            # COASTING (marker lock, no marker in view from this stop; the
            # LOST block has already checked the coast budget): shoot on the
            # last weld position rather than leave this side unseen, and say
            # so on the picture's record. Four markers at a plate's corners
            # leave about a third of 30 deg stops with none in view, because
            # opposite corners are in view from the SAME directions.
            blind_ok = (vis and not vis_ok and cfg.vision_coast_deg > 0.0
                        and t - self._phase_t >= PAUSE_SETTLE_S + PAUSE_BLIND_S)
            if (not self._pause_shot and self._pending is None and stopped
                    and stop_ok and (rest_fix or blind_ok) and self.lock.quiet(t)
                    and t - self._phase_t >= PAUSE_SETTLE_S):
                self._pause_shot = True
                self._pending, self._pending_t = k, t
                out.capture = self._capture_info(k, prog, slant, aim)
                if not rest_fix:
                    out.capture["coasted"] = True
            if self._pause_shot and self._pending is None \
                    and t - self._phase_t >= cfg.pause_s:
                self._set(ORBIT, t, out)
            elif t - self._phase_t > cfg.pause_s + PAUSE_TIMEOUT_S:
                self._pending = None
                self._set(ORBIT, t, out, note="pause timed out", station=k)
            out.phase = self.phase
            return out

        v, w, _er, _ep = self.ctl.command(now, self.v_drive)
        out.drive = (v, w)
        if owed is not None and self._pending is None:
            if cfg.pause_s > 0.0:
                # Not in the first ORBIT_SETTLE_S either: at the transit speed
                # the first stop comes while the AMR is still settling onto
                # the circle from the entry (sim, 2026-10-06: stations 0 and
                # 1 shot 1 cm inside the focus band). Their windows are taken
                # at the end of the lap, exactly as when shooting on the move.
                if (st.current() != self._paused_idx
                        and t - self._orbit_t0 >= ORBIT_SETTLE_S):
                    # Once per window: a failed shot is retaken on the next
                    # lap rather than by stopping here again forever.
                    self._paused_idx = st.current()
                    self._paused_k = owed
                    self._pause_shot = False
                    self._set(PAUSE, t, out, station=owed)
                    out.drive = (0.0, 0.0)
            elif (shot_ok and in_band and self.lock.quiet(t)
                  and (not vis or vis_ok)
                  and t - self._orbit_t0 >= ORBIT_SETTLE_S):
                self._pending, self._pending_t = owed, t
                out.capture = self._capture_info(owed, prog, slant, aim)
        out.phase = self.phase
        return out

    def _capture_info(self, k: int, prog: float, slant: float, aim: float
                      ) -> Dict:
        st = self.stations
        d = {"station": int(k), "n_stations": st.n,
             "azimuth_deg": round(k * st.spacing, 3),
             "progress_deg": round(prog, 3), "slant_m": round(slant, 4),
             "aim_deg": round(float(aim), 3)}
        if self.cfg.vision:
            d.update(vision=True, weld_xy=[round(self.est.aim[0], 4),
                                           round(self.est.aim[1], 4)],
                     vision_fixes=self.est.n,
                     fix_t=None if self.est.last_t is None
                     else round(self.est.last_t, 3))
        if self.phase == PAUSE:
            d["stopped_t"] = round(self._phase_t, 3)
        return d


# ==========================================================================
# lock only: the operator drives, the camera keeps the weld and shoots
# ==========================================================================

class TrackSession:
    """The lock and the stations WITHOUT driving.

    The safest first run on hardware: the AMR stays under the operator's
    hands (MANUAL from the console, or parked), the gimbal locks onto the
    weld and a picture is owed every `station_deg` of azimuth round it,
    exactly as in an orbit. Nothing here can move a wheel.

    A frame is only requested when the aim is inside tolerance; with
    `require_band` it must also be inside the lens's sharp band, which an
    operator driving by hand will often not be, so the default records the
    frame and FLAGS it instead of refusing it.
    """

    def __init__(self, weld: Sequence[float], mount: CF.CameraMount,
                 focus_m: float, station_deg: float = 10.0,
                 f_number: float = DEFAULT_F_NUMBER,
                 aim_tol_deg: float = 1.5, require_band: bool = False,
                 pose_age_s: float = POSE_AGE_S,
                 gimbal_lag_s: float = GIMBAL_LAG_S, vision: bool = False,
                 vision_fresh_s: float = VISION_FRESH_S,
                 vision_max_shift_m: float = VISION_MAX_SHIFT_M):
        self.weld = tuple(float(v) for v in weld)
        self.vision = bool(vision)
        self.vision_fresh_s = float(vision_fresh_s)
        self.est = WeldEstimate(self.weld[:2], vision_max_shift_m)
        self._lock_req_t: Optional[float] = None
        self.phase = "track"
        self.reason = ""
        self.rates = RateSmoother()
        self.mount = mount
        self.focus_m = float(focus_m)
        near, far = dof_band(focus_m, f_number)
        self.tol_m = 0.8 * min(focus_m - near, far - focus_m)
        self.station_deg = float(station_deg)
        self.aim_tol = float(aim_tol_deg)
        self.require_band = bool(require_band)
        self.pose_age_s = float(pose_age_s)
        self.gimbal_lag_s = float(gimbal_lag_s)
        self.stations: Optional[Stations] = None
        self._pending: Optional[int] = None
        self._pending_t = 0.0
        self.lock = GimbalLock()

    def capture_result(self, station: int, ok: bool, blurry: bool = False) -> None:
        if self.stations is not None and ok:
            self.stations.take(station)
        if self._pending == station:
            self._pending = None

    def step(self, obs: Obs) -> Out:
        out = Out("track")
        if obs.pose is None or obs.pose_rx_t is None:
            return out
        sv, sw = self.rates.update(obs.t, obs.v, obs.w)
        dt = self.pose_age_s + max(0.0, obs.t - obs.pose_rx_t)
        now = predict(obs.pose, sv, sw, dt)
        weld = self.weld
        if self.vision:
            self.est.update(obs.vision)
            if self.est.n > 0:
                weld = (self.est.aim[0], self.est.aim[1], self.weld[2])
        vis_ok = (not self.vision) or (
            self.est.fresh(obs.t, self.vision_fresh_s, obs.vision_misses)
            and (obs.vision_lock_id is None
                 or obs.vision_lock_id == self.est.lock_id))
        ahead = predict(now, sv, sw, self.gimbal_lag_s)
        pan, tilt, _l, _s = look_at(ahead, weld, self.mount)
        self.lock.hold = self._pending is not None
        out.gimbal = self.lock.update(obs.t, (pan, tilt))
        theta = math.atan2(now[1] - weld[1], now[0] - weld[0])
        if self.stations is None:
            # Count stations in whichever direction the operator goes first:
            # +1 here, and a negative progress simply waits for the window.
            self.stations = Stations(self.station_deg, +1, theta)
        st = self.stations
        st.update(theta)
        _p, _t, _l, slant = look_at(now, weld, self.mount)
        aim = (aim_error_deg(now, weld, self.mount, *obs.gimbal)
               if obs.gimbal is not None else None)
        in_band = abs(slant - self.focus_m) <= self.tol_m
        out.tele = {"x": now[0], "y": now[1], "yaw": now[2],
                    "theta_deg": math.degrees(theta), "slant": slant,
                    "pan_cmd": pan, "tilt_cmd": tilt, "aim_deg": aim,
                    "in_band": in_band, "taken": len(st.done)}
        if self.vision:
            out.tele.update(vis_ok=vis_ok, vis_n=self.est.n,
                            weld_x=weld[0], weld_y=weld[1],
                            shift_cm=100.0 * self.est.shift_m(),
                            vis_note=obs.vision_note, hold=not vis_ok)
            # Lock once the weld is well inside the frame; the tight gate is
            # for shots only (see OrbitMission.step).
            if (self.est.n == 0 and aim is not None
                    and aim <= LOCK_AIM_DEG
                    and self.lock.quiet(obs.t)
                    and (self._lock_req_t is None
                         or obs.t - self._lock_req_t > LOCK_RETRY_S)):
                out.lock_request = (float(weld[0]), float(weld[1]))
                self._lock_req_t = obs.t
        if self._pending is not None and obs.t - self._pending_t > PENDING_TIMEOUT_S:
            self._pending = None
        # Stations by ABSOLUTE azimuth bin, so either direction works and a
        # second pass fills gaps: bin k is centred on k * spacing from start.
        idx = int(math.floor(st.progress / st.spacing + 0.5)) % st.n
        if (idx not in st.done and self._pending is None and aim is not None
                and aim <= self.aim_tol and self.lock.quiet(obs.t) and vis_ok
                and (in_band or not self.require_band)):
            self._pending, self._pending_t = idx, obs.t
            out.capture = {"station": idx, "n_stations": st.n,
                           "azimuth_deg": round(idx * st.spacing, 3),
                           "slant_m": round(slant, 4),
                           "aim_deg": round(float(aim), 3),
                           "in_band": bool(in_band)}
            if self.vision:
                out.capture.update(vision=True,
                                   weld_xy=[round(weld[0], 4), round(weld[1], 4)],
                                   vision_fixes=self.est.n)
        return out
