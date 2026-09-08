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


LEVEL_CALIB_PATH = "tank_level_calib.json"
LIDAR_OFFSET_PATH = "tank_lidar_offset.json"
YAW_ALIGN_PATH = "tank_yaw_align.json"


def load_yaw_offset(path: str = YAW_ALIGN_PATH) -> float:
    """Radians to ADD to the reported yaw to get the chassis heading.

    Gravity fixes pitch and roll but says nothing about yaw. If the L2 is
    mounted rotated about its vertical axis, the reported heading is rotated
    with it, so the robot drives at a constant angle to where it believes it
    points and the whole 16-ray fan is rotated off the chassis centreline.

    Measured by measure_yaw_align.py as course-over-ground minus reported yaw
    on a straight open-loop run. Returns 0.0 if absent.
    """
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


def load_lidar_offset(path: str = LIDAR_OFFSET_PATH):
    """(forward, left) offset of the LiDAR from the tank's centre of rotation.

    FAST-LIO reports the SENSOR's pose. With the sensor mounted ahead of the
    centre, a pivot in place sweeps the reported position around a circle of
    that radius: a 180 degree turn moves it by twice the offset, which on this
    robot is 11.6 cm against a 15-25 cm arrival radius. Uncorrected, the robot's
    own turning shifts its apparent position by nearly the size of the target.

    Written by measure_lidar_offset.py. Returns (0, 0) if absent.
    """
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


def load_level_rotation(path: str = LEVEL_CALIB_PATH):
    """Gravity-alignment rotation, written by measure_tilt.py.

    FAST-LIO2 does not gravity-align its world frame: IMU_Processing.hpp line
    195 has the alignment rotation commented out, so the odom frame is simply
    the IMU's orientation at startup. With the LiDAR mounted tilted, odom +Z is
    tilted by the same angle, heights are measured along a slanted axis, and
    the 0.07-0.50 m sensing band in ray_extractor.py becomes a wedge instead of
    a slab. This rotation puts pose, velocity and cloud back onto level axes.

    Returns identity (and says so) if there is no calibration file, which is
    correct for a level mount.
    """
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
