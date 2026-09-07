"""Camera pose and intrinsics, in ONE definition.

numpy only. No torch, so the pose maths is testable on any machine, which is
the point: everything here is exact arithmetic that a GPU cannot help with and
a GPU-only test would never get run.

THE CONVENTION IS COLMAP'S, and it is not a choice this file gets to make.
`colmap_io.py`'s own docstring fixes it:

    X_cam = R @ X_world + t,  the camera looks down its own +Z,
    +X is right in the image, +Y is DOWN

`gsplat.rasterization` takes exactly that 4x4 world-to-camera matrix, so the
store, the trainer and `flythrough.py` all speak one language. `look_at` below
is `flythrough.py`'s construction line for line, moved here so there is one
copy rather than two that can drift apart. `tests/test_roomstore.py` group 3
asserts it reproduces a real training view's viewmat from that view's own eye
and forward, using `colmap_io` as the independent reference.

WHY WORLD UP IS +Z AND NOT A PARAMETER OF THE SCENE. The world frame these
models are trained in is the robot's levelled odom frame: `floor_plane.py`
refits the floor to z = 0 every scan, so +Z is gravity-up by construction, not
by convention. A room whose ceiling comes out sideways is a capture fault, not
a viewer setting.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

WORLD_UP = np.array([0.0, 0.0, 1.0])

# Below this the forward direction is parallel to world up and the right vector
# is undefined. 1e-6 on a unit cross product is about 0.00006 degrees from
# vertical, far tighter than any pose a client can send by dragging, so this
# only ever catches the exactly-degenerate case.
_DEGENERATE = 1e-6


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < _DEGENERATE:
        raise ValueError("zero-length direction vector")
    return v / n


def look_at(eye: Sequence[float], forward: Sequence[float],
            up: Sequence[float] = WORLD_UP) -> np.ndarray:
    """World-to-camera 4x4 for a camera at `eye` looking along `forward`.

    Straight-up look is handled rather than raising: a client dragging a
    look-around control WILL pass through vertical, and a 500 on that reads as
    a broken server. The roll is arbitrary exactly at the pole, which is what
    every look-at control in existence does.
    """
    e = np.asarray(eye, dtype=np.float64).reshape(3)
    f = _unit(np.asarray(forward, dtype=np.float64).reshape(3))
    u_w = np.asarray(up, dtype=np.float64).reshape(3)

    r = np.cross(f, u_w)
    n = float(np.linalg.norm(r))
    if n < _DEGENERATE:
        # Looking straight up or straight down. Any right vector perpendicular
        # to f will do; pick one deterministically so two identical requests
        # render identical images.
        alt = np.array([1.0, 0.0, 0.0]) if abs(f[0]) < 0.9 else \
            np.array([0.0, 1.0, 0.0])
        r = np.cross(f, alt)
        n = float(np.linalg.norm(r))
    r = r / n
    u = np.cross(f, r)          # optical +Y is DOWN, so this is not world up

    r_wc = np.stack([r, u, f], axis=1)      # columns are camera axes in world
    r_cw = r_wc.T
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = r_cw
    m[:3, 3] = -r_cw @ e
    return m


def eye_forward_from_viewmat(vm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of `look_at` up to roll: the camera centre and its +Z in world."""
    vm = np.asarray(vm, dtype=np.float64)
    r_cw = vm[:3, :3]
    t = vm[:3, 3]
    r_wc = r_cw.T
    eye = -r_wc @ t
    forward = r_wc @ np.array([0.0, 0.0, 1.0])
    return eye, forward


def intrinsics(width: int, height: int, fov_y_deg: float) -> np.ndarray:
    """3x3 K for a centred pinhole with square pixels.

    fy = (H / 2) / tan(fovy / 2) is the definition of vertical field of view.
    fx = fy keeps pixels square, so the horizontal field follows from the
    aspect ratio: a phone asking for 800x500 sees the same vertical slice of
    the room as a laptop asking for 1280x800, and a WIDER horizontal one,
    which is what a viewer expects when it resizes.

    cx, cy are W/2, H/2 rather than (W-1)/2, (H-1)/2 on purpose. colmap_io's
    docstring records that COLMAP writes the former and every downstream
    renderer follows suit; matching the trainer matters more than a half-pixel
    argument about where the centre of a pixel is.
    """
    if not (0.0 < fov_y_deg < 180.0):
        raise ValueError(f"fov_y_deg {fov_y_deg} is outside (0, 180)")
    fy = (height / 2.0) / math.tan(math.radians(fov_y_deg) / 2.0)
    return np.array([[fy, 0.0, width / 2.0],
                     [0.0, fy, height / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def fov_y_deg_from_k(k: np.ndarray, height: int) -> float:
    """The vertical field of view a training camera actually had."""
    fy = float(np.asarray(k)[1, 1])
    return math.degrees(2.0 * math.atan((height / 2.0) / fy))


def yaw_pitch_to_forward(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """A forward vector from the two angles a drag control naturally produces.

    yaw is measured CCW from +X about world +Z, matching every other heading in
    this repo (CLAUDE.md section 3: bearing is CCW+, 0 is ahead). pitch is
    positive UP, because a person dragging upward expects to look up.
    """
    y = math.radians(yaw_deg)
    p = math.radians(max(-89.9, min(89.9, pitch_deg)))
    cp = math.cos(p)
    return np.array([cp * math.cos(y), cp * math.sin(y), math.sin(p)])


def forward_to_yaw_pitch(forward: Sequence[float]) -> Tuple[float, float]:
    f = _unit(np.asarray(forward, dtype=np.float64).reshape(3))
    return (math.degrees(math.atan2(f[1], f[0])),
            math.degrees(math.asin(max(-1.0, min(1.0, f[2])))))


def orbit(centre: Sequence[float], radius: float,
          azim_deg: float, elev_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """(eye, forward) for a camera on a sphere around `centre`, looking in.

    Provided for framing a room from outside, which is what a viewer wants for
    a thumbnail or an overview. It is deliberately NOT the default view: a
    gaussian fit is only defined near its training cameras, so the capture
    viewpath is where the room looks like a room and an orbit is where it looks
    like coloured haze (SPLAT_VIEWER / splat_viewpath.py).
    """
    c = np.asarray(centre, dtype=np.float64).reshape(3)
    a, e = math.radians(azim_deg), math.radians(elev_deg)
    off = np.array([math.cos(e) * math.cos(a),
                    math.cos(e) * math.sin(a),
                    math.sin(e)]) * float(radius)
    eye = c + off
    return eye, _unit(c - eye)


def smooth_path(points: np.ndarray, window: int) -> np.ndarray:
    """Moving average along axis 0, edge-padded so the ends are not pulled in.

    Same construction as `splat_viewpath.smooth` and `flythrough.smooth`, kept
    here so the store can derive a path from a COLMAP model without importing
    either. The three agree by test (group 4).
    """
    k = max(1, min(int(window), len(points)))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = np.pad(points, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(xp[:, i], ker, "valid")
                     for i in range(points.shape[1])], axis=1)


def resample_path(points: np.ndarray, n: int) -> np.ndarray:
    """Linear resample to exactly n samples along the polyline index."""
    if len(points) <= 1 or n <= 1:
        return points[:1].copy() if len(points) else points
    idx = np.linspace(0, len(points) - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(points) - 1)
    t = (idx - lo)[:, None]
    return points[lo] * (1 - t) + points[hi] * t
