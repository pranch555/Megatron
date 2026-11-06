"""Pure-numpy sensor geometry and calibration loaders.

These are the pieces the measurement and characterisation scripts share with
the control node: quaternion maths, the three mount calibrations written by
measure_tilt.py / measure_lidar_offset.py / measure_yaw_align.py, and the
PointCloud2 unpacker.

This module exists so those scripts do not have to import control_node, which
pulls in tank_runtime and therefore torch. Measuring a room needs numpy and
rclpy; it does not need a neural network. Nothing here imports torch, rclpy or
Isaac - only numpy and the standard library.

control_node.py imports these same names from here, so there is exactly one
implementation and the deployed stack and the calibration tools cannot drift.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    """Yaw about +Z from a quaternion, matching the sim's extraction."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def body_forward_velocity(vx: float, vy: float, yaw: float) -> float:
    """Project an odom-frame linear velocity onto the robot's forward axis."""
    return vx * math.cos(yaw) + vy * math.sin(yaw)


def quat_to_matrix(x: float, y: float, z: float, w: float):
    """Rotation matrix from a quaternion, same convention as yaw_from_quat."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_matrix(R) -> float:
    """Yaw about +Z from a rotation matrix."""
    return math.atan2(R[1, 0], R[0, 0])


def matrix_to_quat(R):
    """Quaternion (x, y, z, w) from a rotation matrix - `quat_to_matrix`'s
    inverse, in the same convention.

    WHY THIS EXISTS. `yaw_from_matrix` is the lossy read that every part of
    the DRIVING stack wants: the policy reasons in the plane and z, roll and
    pitch are sub-voxel on a flat floor. An offline RECONSTRUCTION wants the
    opposite - it needs the whole orientation, because a couple of degrees of
    unmodelled pitch is enough to smear a photorealistic fit into floaters,
    and it cannot be recovered from a session that only stored yaw.

    THE BRANCH IS NOT OPTIONAL, and it is why this is not three lines. The
    naive form divides by `w`, which goes to zero at a 180 degree rotation
    and turns a perfectly ordinary pose into a NaN that then propagates into
    every frame downstream. Shepperd's method picks whichever of the four
    components is largest - guaranteed at least 0.5 - so the divisor can
    never approach zero. The tank passes through 180 degrees on any turn, so
    this is a case the robot reaches routinely rather than a corner.
    """
    R = np.asarray(R, dtype=np.float64)
    t = float(R[0, 0] + R[1, 1] + R[2, 2])
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


# ONE SET OF MOUNT CALIBRATIONS PER SENSOR, 2026-11-05 (CLAUDE.md 44.1).
#
# The three files without a suffix are the Unitree L2's, measured in August.
# The L2 is gone; the Livox Mid-360 is fitted UPSIDE DOWN, 14.8 deg nose down,
# and every one of the L2's numbers is wrong for it (29.7 deg tilt, 5.75 cm
# offset, -5.33 deg yaw). Before this, the loaders read the L2's files by a
# fixed name and fell back to "level, centred, square" when one was missing,
# with a print and nothing else, so a Mid-360 run would have loaded the L2's
# files without a word, or, with them deleted, an identity level rotation on
# a sensor that is upside down: the floor ABOVE the AMR. MID360_PLAN 8.6 asked
# for "a guard so the L2's calibration files cannot load silently".
#
# So: the Mid-360 is the DEFAULT, because it is what is fitted, and its set is
# STRICT. A missing file, a file not tagged "sensor": "mid360", or a level
# rotation that sends the nose backwards raises CalibrationError at startup.
# The L2's set keeps its old lenient behaviour and is reached only by asking
# for it: use_sensor("l2"), which run_tank.sh --lidar l2 does.
SENSOR_CALIB_FILES = {
    "mid360": ("tank_level_calib_mid360.json", "tank_lidar_offset_mid360.json",
               "tank_yaw_align_mid360.json"),
    "l2": ("tank_level_calib.json", "tank_lidar_offset.json",
           "tank_yaw_align.json"),
}
STRICT_SENSORS = ("mid360",)
ACTIVE_SENSOR = "mid360"
LEVEL_CALIB_PATH, LIDAR_OFFSET_PATH, YAW_ALIGN_PATH = SENSOR_CALIB_FILES["mid360"]


class CalibrationError(RuntimeError):
    """A mount calibration that must not be guessed is missing or is not this sensor's."""


def use_sensor(name: str) -> str:
    """Select which sensor's three calibration files the loaders read. Call it
    before anything loads them; the control node does it from --lidar-model."""
    global ACTIVE_SENSOR, LEVEL_CALIB_PATH, LIDAR_OFFSET_PATH, YAW_ALIGN_PATH
    if name not in SENSOR_CALIB_FILES:
        raise ValueError(f"unknown LiDAR {name!r}; one of {sorted(SENSOR_CALIB_FILES)}")
    ACTIVE_SENSOR = name
    LEVEL_CALIB_PATH, LIDAR_OFFSET_PATH, YAW_ALIGN_PATH = SENSOR_CALIB_FILES[name]
    return name


def _resolve(path, default_path):
    """Relative names resolve against the CURRENT directory first, as they always
    have (run_tank.sh cds to the repo), then against this file's folder, so a
    tool started from elsewhere still finds the repo's files."""
    p = default_path if path is None else path
    if os.path.isabs(p) or os.path.exists(p):
        return p
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), p)
    return here if os.path.exists(here) else p


def _which(sensor, slot: int):
    """(sensor name, default path) for a loader call. `sensor` None means the
    selected one, with use_sensor's paths; a name means that sensor's own file,
    whatever is selected, for a caller that knows which sensor recorded its data
    (session_to_colmap's sessions from before the meta keys are all the L2's)."""
    if sensor is None:
        return ACTIVE_SENSOR, (LEVEL_CALIB_PATH, LIDAR_OFFSET_PATH, YAW_ALIGN_PATH)[slot]
    if sensor not in SENSOR_CALIB_FILES:
        raise ValueError(f"unknown LiDAR {sensor!r}; one of {sorted(SENSOR_CALIB_FILES)}")
    return sensor, SENSOR_CALIB_FILES[sensor][slot]


def _strict_open(path: str, what: str, sensor: str = None):
    """The Mid-360's rule: the file must exist and must say it is this sensor's."""
    sensor = sensor or ACTIVE_SENSOR
    try:
        with open(path, "r", encoding="utf-8") as f:
            cal = json.load(f)
    except FileNotFoundError:
        raise CalibrationError(
            f"{path} is missing and the {sensor} {what} will not be "
            f"guessed. It is in git; if it was deleted, `git checkout -- {path}`."
        ) from None
    tag = cal.get("sensor")
    if tag != sensor:
        raise CalibrationError(
            f"{path} is tagged sensor={tag!r}, not {sensor!r}. Refusing "
            "to load another sensor's mount calibration (CLAUDE.md 44.1).")
    return cal


def level_rotation_from_up(up) -> np.ndarray:
    """The level rotation from the measured UP direction in the sensor frame,
    KEEPING THE SENSOR'S +x AS FORWARD: rows are [ex, ey, up], ex the sensor's
    +x with its vertical part removed. This is what the Mid-360 cross-check
    validated on drive 5 (tools/mid360/xc_pipeline.py).

    NOT the shortest arc that rotates up onto +z, which measure_tilt.py used
    until 2026-11-05. For the L2's 30 deg tilt the two agree to 0.4 deg. For a
    sensor mounted UPSIDE DOWN the shortest arc is a 165 deg turn about the
    sensor's side axis, and it carries +x to (-0.97, -0.04, -0.26): the
    AMR's nose pointing backwards, with nothing to raise.
    """
    u = np.asarray(up, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ex = np.array([1.0, 0.0, 0.0]) - u[0] * u
    n = np.linalg.norm(ex)
    if n < 1e-6:
        raise ValueError("the sensor's +x points straight up or down; no heading to keep")
    ex = ex / n
    ey = np.cross(u, ex)
    return np.stack([ex, ey, u])


def load_yaw_offset(path: str = None, sensor: str = None) -> float:
    """Radians to ADD to the reported yaw to get the chassis heading.

    Gravity fixes pitch and roll but says nothing about yaw. If the L2 is
    mounted rotated about its vertical axis, the reported heading is rotated
    with it, so the robot drives at a constant angle to where it believes it
    points and the whole 16-ray fan is rotated off the chassis centreline.

    Measured by measure_yaw_align.py as course-over-ground minus reported yaw
    on a straight open-loop run. Returns 0.0 if absent, for the L2 only; the
    Mid-360's file must exist (see SENSOR_CALIB_FILES).
    """
    name, default = _which(sensor, 2)
    path = _resolve(path, default)
    if name in STRICT_SENSORS:
        cal = _strict_open(path, "nose yaw", name)
    else:
        try:
            with open(path, "r", encoding="utf-8") as f:
                cal = json.load(f)
        except FileNotFoundError:
            print(f"[yaw] no {path}, assuming the LiDAR is square to the tank.")
            return 0.0
    # NAME THE FIX RATHER THAN RAISING A BARE KeyError. Older versions of
    # measure_yaw_align.py wrote only `course_minus_yaw_deg_linefit`, so a
    # file written by one of those loads here and dies with a one-word
    # exception that says nothing about which file or what to do.
    if "yaw_offset_rad" in cal:
        off = float(cal["yaw_offset_rad"])
    elif "course_minus_yaw_deg_linefit" in cal:
        off = math.radians(float(cal["course_minus_yaw_deg_linefit"]))
        print(f"[yaw] {path} predates the yaw_offset_rad key; reading "
              "course_minus_yaw_deg_linefit instead. Re-run "
              "measure_yaw_align.py to rewrite it.")
    else:
        raise KeyError(
            f"{path} has no 'yaw_offset_rad'. Keys present: "
            f"{sorted(cal)}. Re-run measure_yaw_align.py, or delete the file "
            "to assume the LiDAR is square to the tank.")
    print(f"[yaw] LiDAR yaw mounting offset: {math.degrees(off):+.2f} deg")
    return off


def load_lidar_offset(path: str = None, sensor: str = None):
    """(forward, left) offset of the LiDAR from the tank's centre of rotation.

    FAST-LIO reports the SENSOR's pose. With the sensor mounted ahead of the
    centre, a pivot in place sweeps the reported position around a circle of
    that radius: a 180 degree turn moves it by twice the offset, which on this
    robot is 11.6 cm against a 15-25 cm arrival radius. Uncorrected, the robot's
    own turning shifts its apparent position by nearly the size of the target.

    Written by measure_lidar_offset.py. Returns (0, 0) if absent, for the L2
    only. For the Mid-360 it is the IMU's offset, not the LiDAR's, because
    /Odometry reports the IMU (MID360_PLAN 8.2), and the file must exist.
    """
    name, default = _which(sensor, 1)
    path = _resolve(path, default)
    if name in STRICT_SENSORS:
        cal = _strict_open(path, "pose offset", name)
    else:
        try:
            with open(path, "r", encoding="utf-8") as f:
                cal = json.load(f)
        except FileNotFoundError:
            print(f"[lidar] no {path}, assuming the LiDAR is at the centre of "
                  f"rotation. Run measure_lidar_offset.py if it is not.")
            return (0.0, 0.0)
    fx = float(cal["offset_forward_m"])
    ly = float(cal["offset_left_m"])
    print(f"[lidar] mount offset: {fx:+.4f} m forward, {ly:+.4f} m left")
    return (fx, ly)


def load_level_rotation(path: str = None, sensor: str = None):
    """Gravity-alignment rotation, written by measure_tilt.py.

    FAST-LIO2 does not gravity-align its world frame: IMU_Processing.hpp line
    195 has the alignment rotation commented out, so the odom frame is simply
    the IMU's orientation at startup. With the LiDAR mounted tilted, odom +Z is
    tilted by the same angle, heights are measured along a slanted axis, and
    the 0.07-0.50 m sensing band in ray_extractor.py becomes a wedge instead of
    a slab. This rotation puts pose, velocity and cloud back onto level axes.

    Returns identity (and says so) if there is no calibration file, which is
    correct for a level mount: the L2 only. The Mid-360 is upside down, so an
    identity here would put the floor above the AMR; its file must exist.
    """
    name, default = _which(sensor, 0)
    path = _resolve(path, default)
    if name in STRICT_SENSORS:
        cal = _strict_open(path, "level rotation", name)
    else:
        try:
            with open(path, "r", encoding="utf-8") as f:
                cal = json.load(f)
        except FileNotFoundError:
            print(f"[level] no {path}, assuming the LiDAR is mounted level. "
                  f"If it is tilted, run measure_tilt.py first.")
            return np.eye(3)

    R = np.asarray(cal["R_sensor_to_level"], dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"{path}: R_sensor_to_level must be 3x3, got {R.shape}")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
        raise ValueError(f"{path}: R_sensor_to_level is not orthonormal")
    if abs(float(np.linalg.det(R)) - 1.0) > 1e-6:
        raise ValueError(f"{path}: R_sensor_to_level is not a proper rotation")
    # THE NOSE MUST STAY THE NOSE. Every frame downstream takes the levelled
    # sensor +x as the AMR's forward axis (control_node_v2 composes R M R.T),
    # so a rotation that sends it backwards drives on a mirrored world with no
    # other symptom. The shortest-arc rotation did exactly that for an upside
    # down mount (level_rotation_from_up). L2 0.869, Mid-360 drive 5 0.967.
    fwd = float((R @ np.array([1.0, 0.0, 0.0]))[0])
    if fwd < 0.5:
        raise CalibrationError(
            f"{path}: R_sensor_to_level sends the sensor's +x to {fwd:+.3f} of level "
            "forward, so the AMR's nose would point backwards. Re-measure with "
            "measure_tilt.py, which keeps +x forward since 2026-11-05.")
    print(f"[level] tilt correction loaded: {cal.get('tilt_deg', '?')} deg "
          f"(pitch {cal.get('pitch_deg', '?')}, roll {cal.get('roll_deg', '?')})")
    return R


def pointcloud2_to_xyz(msg):
    """Extract an (N, 3) float32 XYZ array from a PointCloud2, dropping NaNs."""
    offs = {f.name: f.offset for f in msg.fields}
    for k in ("x", "y", "z"):
        if k not in offs:
            raise ValueError(f"PointCloud2 has no '{k}' field")
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    raw = raw.reshape(-1, msg.point_step)
    out = np.empty((raw.shape[0], 3), dtype=np.float32)
    for i, k in enumerate(("x", "y", "z")):
        o = offs[k]
        out[:, i] = raw[:, o:o + 4].copy().view(np.float32).ravel()
    return out[np.isfinite(out).all(axis=1)]
