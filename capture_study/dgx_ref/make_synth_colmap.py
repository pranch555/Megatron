"""Generate a small synthetic COLMAP dataset: the inside of a textured room.

This exists so the 3DGS training environment can be verified end to end with no
download and no real capture. The scene is deliberately ROOM-shaped, because
that is the case this project cares about: a camera inside a box, looking at
walls, floor and ceiling.

Images are produced by analytic ray casting against the box interior, so the
multi-view geometry is exactly consistent -- there is no reconstruction error
for the trainer to hide behind. The sparse point cloud is sampled on the wall
surfaces with the same procedural colours, which is what a real COLMAP SfM pass
would hand over (only noisier and sparser).

Output layout is the standard COLMAP layout the trainer expects:

    <out>/images/*.png
    <out>/sparse/0/{cameras.bin, images.bin, points3D.bin}

Usage:
    python make_synth_colmap.py --out data/room_synth --n-views 40 \
        --width 640 --height 480
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image as PILImage

import colmap_io as ci

# Room half-extents in metres: a 6.0 x 5.0 x 2.6 m room centred on the origin
# with the floor at z = 0.
ROOM = dict(xmin=-3.0, xmax=3.0, ymin=-2.5, ymax=2.5, zmin=0.0, zmax=2.6)


def wall_colour(face: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Procedural colour for a point on face `face` at surface coords (u, v).

    Deliberately high frequency in places and flat in others: a splat trainer
    that only ever sees smooth gradients cannot be told apart from one that has
    blurred everything.
    """
    base = np.array([
        [0.85, 0.30, 0.25],   # -x  red wall
        [0.25, 0.55, 0.85],   # +x  blue wall
        [0.30, 0.75, 0.35],   # -y  green wall
        [0.90, 0.75, 0.20],   # +y  yellow wall
        [0.45, 0.40, 0.38],   # -z  dark floor
        [0.92, 0.92, 0.90],   # +z  white ceiling
    ], np.float32)[face]

    checker = ((np.floor(u * 3.0) + np.floor(v * 3.0)) % 2.0)          # 0.5 m tiles
    fine = 0.5 + 0.5 * np.sin(u * 11.0) * np.sin(v * 9.0)               # fine detail
    blob = np.exp(-(((u - 1.2) ** 2 + (v - 0.8) ** 2) / 0.25))          # a "poster"

    c = base[None, :] * (0.62 + 0.38 * checker)[:, None]
    c = c * (0.80 + 0.20 * fine)[:, None]
    c = c + blob[:, None] * np.array([0.35, -0.15, 0.45], np.float32)[None, :]
    return np.clip(c, 0.0, 1.0)


def _face_uv(face: int, p: np.ndarray):
    """Surface coordinates on a face, in metres, for points p (N,3)."""
    if face in (0, 1):   # x walls -> (y, z)
        return p[:, 1], p[:, 2]
    if face in (2, 3):   # y walls -> (x, z)
        return p[:, 0], p[:, 2]
    return p[:, 0], p[:, 1]  # z walls -> (x, y)


def raycast(origins: np.ndarray, dirs: np.ndarray):
    """Cast rays from inside the box. Returns (hit_point, face_index)."""
    lo = np.array([ROOM["xmin"], ROOM["ymin"], ROOM["zmin"]], np.float64)
    hi = np.array([ROOM["xmax"], ROOM["ymax"], ROOM["zmax"]], np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_lo = (lo[None, :] - origins) / dirs
        t_hi = (hi[None, :] - origins) / dirs
    # From inside, the exit is the smallest POSITIVE t across all six planes.
    t = np.where(dirs > 0, t_hi, t_lo)
    t = np.where(np.abs(dirs) < 1e-12, np.inf, t)
    axis = np.argmin(t, axis=1)
    tmin = t[np.arange(len(t)), axis]
    face = axis * 2 + (dirs[np.arange(len(dirs)), axis] > 0).astype(np.int64)
    return origins + tmin[:, None] * dirs, face


def render(cam_R: np.ndarray, cam_t: np.ndarray, K: np.ndarray, W: int, H: int):
    """Render one view. cam_R/cam_t are WORLD-TO-CAMERA."""
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    px = np.stack([xs.ravel(), ys.ravel(), np.ones(W * H)], 1).astype(np.float64)
    rays_cam = px @ np.linalg.inv(K).T                 # camera-frame directions
    rays_cam /= np.linalg.norm(rays_cam, axis=1, keepdims=True)
    Rwc = cam_R.T                                      # camera -> world rotation
    dirs = rays_cam @ Rwc.T
    origin = -Rwc @ cam_t                              # camera centre in world
    origins = np.broadcast_to(origin[None, :], dirs.shape).copy()

    p, face = raycast(origins, dirs)
    img = np.zeros((W * H, 3), np.float32)
    for f in range(6):
        m = face == f
        if not m.any():
            continue
        u, v = _face_uv(f, p[m])
        img[m] = wall_colour(f, u, v)

    # A little distance shading so views are not trivially identical.
    d = np.linalg.norm(p - origins, axis=1)
    img *= (1.0 / (1.0 + 0.06 * d))[:, None] * 1.25
    return np.clip(img, 0, 1).reshape(H, W, 3)


def sample_points(n: int, rng: np.random.Generator):
    """Sample coloured points on the wall surfaces (the 'SfM' point cloud)."""
    faces = rng.integers(0, 6, n)
    p = np.zeros((n, 3))
    p[:, 0] = rng.uniform(ROOM["xmin"], ROOM["xmax"], n)
    p[:, 1] = rng.uniform(ROOM["ymin"], ROOM["ymax"], n)
    p[:, 2] = rng.uniform(ROOM["zmin"], ROOM["zmax"], n)
    for f, ax, val in ((0, 0, ROOM["xmin"]), (1, 0, ROOM["xmax"]),
                       (2, 1, ROOM["ymin"]), (3, 1, ROOM["ymax"]),
                       (4, 2, ROOM["zmin"]), (5, 2, ROOM["zmax"])):
        p[faces == f, ax] = val
    rgb = np.zeros((n, 3), np.float32)
    for f in range(6):
        m = faces == f
        if m.any():
            u, v = _face_uv(f, p[m])
            rgb[m] = wall_colour(f, u, v)
    return p, (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-views", type=int, default=40)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--n-points", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-px", type=float, default=0.0,
                    help="jitter added to point positions, in metres")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "sparse", "0"), exist_ok=True)

    fx = fy = 0.85 * a.width
    K = np.array([[fx, 0, a.width / 2.0], [0, fy, a.height / 2.0], [0, 0, 1]])
    cam = ci.Camera(1, "PINHOLE", a.width, a.height,
                    np.array([fx, fy, a.width / 2.0, a.height / 2.0]))

    # A loop of camera centres inside the room, each looking at a wandering
    # target so the views are not all radial from one point.
    images = {}
    for i in range(a.n_views):
        th = 2 * np.pi * i / a.n_views
        c = np.array([1.7 * np.cos(th), 1.4 * np.sin(th),
                      1.35 + 0.25 * np.sin(3 * th)])
        target = np.array([0.9 * np.cos(th + 2.2), 0.9 * np.sin(th + 2.2),
                           1.2 + 0.4 * np.cos(2 * th)])
        fwd = target - c
        fwd /= np.linalg.norm(fwd)
        up_world = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up_world)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        # Rows of the world->camera rotation are the camera axes in world space.
        R = np.stack([right, down, fwd], 0)
        t = -R @ c

        img = render(R, t, K, a.width, a.height)
        name = f"view_{i:04d}.png"
        PILImage.fromarray((img * 255).astype(np.uint8)).save(
            os.path.join(a.out, "images", name))
        images[i + 1] = ci.Image(i + 1, ci.rotmat2qvec(R), t, 1, name,
                                 np.zeros((0, 2)), np.zeros((0,), np.int64))

    xyz, rgb = sample_points(a.n_points, rng)
    if a.noise_px > 0:
        xyz = xyz + rng.normal(0.0, a.noise_px, xyz.shape)
    pts = ci.Points3D(xyz, rgb, np.full(len(xyz), 0.5),
                      np.arange(1, len(xyz) + 1, dtype=np.int64))

    sp = os.path.join(a.out, "sparse", "0")
    ci.write_cameras_bin(os.path.join(sp, "cameras.bin"), {1: cam})
    ci.write_images_bin(os.path.join(sp, "images.bin"), images)
    ci.write_points3D_bin(os.path.join(sp, "points3D.bin"), pts)
    print(f"wrote {a.n_views} views ({a.width}x{a.height}) and "
          f"{len(xyz)} points to {a.out}")


if __name__ == "__main__":
    main()
