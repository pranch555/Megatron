"""Minimal, dependency-free COLMAP sparse-model reader and writer.

Reads and writes both the binary (.bin) and text (.txt) forms of a COLMAP
sparse reconstruction: cameras, images, points3D.

Only numpy is required. This exists so the trainer has no pycolmap dependency
(pycolmap pulls a large build chain and is not needed to read three files).

Conventions, which the dataset converter must match EXACTLY:

  * ``qvec`` is (qw, qx, qy, qz) and ``tvec`` is (tx, ty, tz) of the
    WORLD-TO-CAMERA transform:  X_cam = R(qvec) @ X_world + tvec
  * the camera looks down its own +Z, +X is right in the image, +Y is down
  * pixel (0, 0) is the CENTRE of the top-left pixel, so the principal point
    of a perfectly centred camera is ((W - 1) / 2, (H - 1) / 2) in COLMAP's
    own convention -- but COLMAP itself normally writes W / 2, H / 2 and every
    downstream renderer follows suit. Emit whatever COLMAP emits; do not
    "fix" it.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

# COLMAP camera model id -> (name, num_params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
CAMERA_MODEL_IDS = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        """3x3 intrinsics. Distortion, if any, is IGNORED (see undistort note)."""
        p = self.params
        if self.model == "SIMPLE_PINHOLE":
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        elif self.model == "PINHOLE":
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        elif self.model in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
                            "RADIAL_FISHEYE"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        elif self.model in ("OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV",
                            "THIN_PRISM_FISHEYE"):
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        elif self.model == "FOV":
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        else:
            raise ValueError(f"unhandled camera model {self.model}")
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)

    @property
    def is_pinhole(self) -> bool:
        return self.model in ("SIMPLE_PINHOLE", "PINHOLE")


@dataclass
class Image:
    id: int
    qvec: np.ndarray   # (4,) qw qx qy qz, world -> camera
    tvec: np.ndarray   # (3,)  world -> camera
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray

    def R(self) -> np.ndarray:
        return qvec2rotmat(self.qvec)

    def world_to_camera(self) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.R()
        m[:3, 3] = self.tvec
        return m


@dataclass
class Points3D:
    xyz: np.ndarray    # (N, 3) float64
    rgb: np.ndarray    # (N, 3) uint8
    error: np.ndarray  # (N,)
    ids: np.ndarray    # (N,) int64


def qvec2rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
    ]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    qvec = vecs[[3, 0, 1, 2], np.argmax(vals)]
    if qvec[0] < 0:
        qvec = -qvec
    return qvec


# ----------------------------------------------------------------- binary read

def _read(fid, num_bytes, fmt):
    return struct.unpack("<" + fmt, fid.read(num_bytes))


def read_cameras_bin(path) -> Dict[int, Camera]:
    cams = {}
    with open(path, "rb") as f:
        n = _read(f, 8, "Q")[0]
        for _ in range(n):
            cid, model_id, w, h = _read(f, 24, "iiQQ")
            name, npar = CAMERA_MODELS[model_id]
            params = np.array(_read(f, 8 * npar, "d" * npar), np.float64)
            cams[cid] = Camera(cid, name, int(w), int(h), params)
    return cams


def read_images_bin(path) -> Dict[int, Image]:
    imgs = {}
    with open(path, "rb") as f:
        n = _read(f, 8, "Q")[0]
        for _ in range(n):
            d = _read(f, 64, "idddddddi")
            image_id = d[0]
            qvec = np.array(d[1:5], np.float64)
            tvec = np.array(d[5:8], np.float64)
            cam_id = d[8]
            chars = []
            c = f.read(1)
            while c != b"\x00":
                chars.append(c.decode("utf-8", "replace"))
                c = f.read(1)
            name = "".join(chars)
            npt = _read(f, 8, "Q")[0]
            raw = _read(f, 24 * npt, "ddq" * npt)
            xys = np.array(raw, np.float64).reshape(-1, 3)[:, :2] if npt else np.zeros((0, 2))
            pids = np.array(raw, np.float64).reshape(-1, 3)[:, 2].astype(np.int64) if npt else np.zeros((0,), np.int64)
            imgs[image_id] = Image(image_id, qvec, tvec, cam_id, name, xys, pids)
    return imgs


def read_points3D_bin(path) -> Points3D:
    xyz, rgb, err, ids = [], [], [], []
    with open(path, "rb") as f:
        n = _read(f, 8, "Q")[0]
        for _ in range(n):
            d = _read(f, 43, "QdddBBBd")
            ids.append(d[0])
            xyz.append(d[1:4])
            rgb.append(d[4:7])
            err.append(d[7])
            tl = _read(f, 8, "Q")[0]
            f.read(8 * tl)
    return Points3D(
        np.array(xyz, np.float64).reshape(-1, 3),
        np.array(rgb, np.uint8).reshape(-1, 3),
        np.array(err, np.float64),
        np.array(ids, np.int64),
    )


# ------------------------------------------------------------------- text read

def read_cameras_txt(path) -> Dict[int, Camera]:
    cams = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        t = line.split()
        cams[int(t[0])] = Camera(int(t[0]), t[1], int(t[2]), int(t[3]),
                                 np.array([float(v) for v in t[4:]], np.float64))
    return cams


def read_images_txt(path) -> Dict[int, Image]:
    imgs = {}
    lines = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    for i in range(0, len(lines), 2):
        t = lines[i].split()
        image_id = int(t[0])
        qvec = np.array([float(v) for v in t[1:5]], np.float64)
        tvec = np.array([float(v) for v in t[5:8]], np.float64)
        cam_id = int(t[8])
        name = " ".join(t[9:])
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        if pts:
            arr = np.array(pts, np.float64).reshape(-1, 3)
            xys, pids = arr[:, :2], arr[:, 2].astype(np.int64)
        else:
            xys, pids = np.zeros((0, 2)), np.zeros((0,), np.int64)
        imgs[image_id] = Image(image_id, qvec, tvec, cam_id, name, xys, pids)
    return imgs


def read_points3D_txt(path) -> Points3D:
    xyz, rgb, err, ids = [], [], [], []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        t = line.split()
        ids.append(int(t[0]))
        xyz.append([float(v) for v in t[1:4]])
        rgb.append([int(v) for v in t[4:7]])
        err.append(float(t[7]))
    return Points3D(np.array(xyz, np.float64).reshape(-1, 3),
                    np.array(rgb, np.uint8).reshape(-1, 3),
                    np.array(err, np.float64),
                    np.array(ids, np.int64))


def read_model(sparse_dir: str):
    """Read cameras/images/points3D, preferring .bin, falling back to .txt."""
    b = [os.path.join(sparse_dir, f) for f in
         ("cameras.bin", "images.bin", "points3D.bin")]
    t = [os.path.join(sparse_dir, f) for f in
         ("cameras.txt", "images.txt", "points3D.txt")]
    if all(os.path.exists(p) for p in b):
        return read_cameras_bin(b[0]), read_images_bin(b[1]), read_points3D_bin(b[2])
    if all(os.path.exists(p) for p in t):
        return read_cameras_txt(t[0]), read_images_txt(t[1]), read_points3D_txt(t[2])
    raise FileNotFoundError(
        f"no complete COLMAP model in {sparse_dir}: expected cameras/images/points3D "
        f"in .bin or .txt form. Found: {sorted(os.listdir(sparse_dir))}")


# ---------------------------------------------------------------------- writer

def write_cameras_bin(path, cams: Dict[int, Camera]):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for c in cams.values():
            f.write(struct.pack("<iiQQ", c.id, CAMERA_MODEL_IDS[c.model],
                                c.width, c.height))
            f.write(struct.pack("<" + "d" * len(c.params), *c.params))


def write_images_bin(path, imgs: Dict[int, Image]):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs.values():
            f.write(struct.pack("<i", im.id))
            f.write(struct.pack("<4d", *im.qvec))
            f.write(struct.pack("<3d", *im.tvec))
            f.write(struct.pack("<i", im.camera_id))
            f.write(im.name.encode("utf-8") + b"\x00")
            n = len(im.xys)
            f.write(struct.pack("<Q", n))
            for k in range(n):
                f.write(struct.pack("<ddq", im.xys[k, 0], im.xys[k, 1],
                                    int(im.point3D_ids[k])))


def write_points3D_bin(path, pts: Points3D):
    with open(path, "wb") as f:
        n = len(pts.xyz)
        f.write(struct.pack("<Q", n))
        for i in range(n):
            f.write(struct.pack("<Q", int(pts.ids[i])))
            f.write(struct.pack("<3d", *pts.xyz[i]))
            f.write(struct.pack("<3B", *[int(v) for v in pts.rgb[i]]))
            f.write(struct.pack("<d", float(pts.error[i])))
            f.write(struct.pack("<Q", 0))  # empty track
