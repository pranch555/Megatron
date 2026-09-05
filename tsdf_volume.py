"""tsdf_volume.py - a sparse truncated-signed-distance volume, an isosurface
extractor, and the two mesh files a browser and a measuring tape both want.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python -c "import tsdf_volume; print('ok')"

This is the geometry half of `session_to_mesh.py` and it is deliberately a
separate file: nothing in here knows what a session is, what a robot is or
where a camera is bolted. It takes posed depth and colour and returns a mesh.
That boundary is what lets the mesh be tested against an ANALYTIC surface -
group 5 of `tests/test_session_to_mesh.py` runs a sphere through it and
measures the radius - rather than only against a reconstruction that could be
wrong in the same way twice.

-- WHY THIS EXISTS AT ALL, WHEN Open3D HAS ONE ---------------------------

`open3d.pipelines.integration.ScalableTSDFVolume` and the newer
`t.geometry.VoxelBlockGrid` do exactly this job and are the obvious tool.
Measured, 2026-09-05, rather than assumed:

    Mac, python 3.10 arm64   pip install open3d   WOULD INSTALL 0.19.0,
                             pulling 15 packages including Flask, dash and
                             plotly into the environment every other agent
                             in this repo is using
    DGX, python 3.12 aarch64 pip install open3d   "Could not find a version
                             that satisfies the requirement open3d (from
                             versions: none)"

There is no aarch64 Linux wheel, so the machine that is supposed to do the
heavy offline reconstruction is the one machine that cannot have it. The
Jetson is aarch64 too. Building it from source is a multi-hour CMake job with
a CUDA dependency, on a box whose torch install is already delicate enough to
have its own section in CLAUDE.md (15.10). So a dependency that is available
on the laptop and not on either robot machine is not a dependency, it is a
fork in the pipeline, and this repo has paid for that shape before: CLAUDE.md
15.3 item 4 is a launcher pointing at a second tree whose constants had
drifted.

The cost of writing it here is about 400 lines and it is bounded, because the
algorithm is textbook and it is verified against analytic ground truth.

-- WHAT IS ACTUALLY IMPLEMENTED, AND WHERE IT DIFFERS FROM THE TEXTBOOK ---

SPARSE BLOCKS, not a dense grid. A dense array over a 6 x 5 x 3 m room at
1 cm is 90 million voxels, which is 990 MB of tsdf + weight + colour before
anything is extracted, and almost all of it is empty air. Blocks of 8^3
voxels are allocated only where a depth return lands, which is a shell about
two blocks thick around the surfaces, so the cost goes with SURFACE AREA
rather than with volume and the saving grows as the voxel shrinks. Measured
on the 4 x 3 x 2.4 m synthetic room, against the dense array over the same
bounding box:

     4 cm      5.7 MB sparse against       5 MB dense    115%
     2 cm     23.2 MB                     40 MB           59%
     1 cm     92.5 MB                    317 MB           29%

At 4 cm it is WORSE than dense, because a block is then 32 cm and the room is
only 12 blocks across - which is the honest reading of the trade rather than
a reason to change it, since 5.7 MB is nothing either way. Scaled by surface
area to a real 6 x 5 m room, 1 cm is about 200 MB sparse against 990 MB
dense. This is the same structure Open3D's VoxelBlockGrid uses, for the same
reason.

SURFACE NETS, not marching cubes. This is the one substitution worth arguing
about, so the argument is here rather than in a commit message:

  - Marching cubes needs a 256-entry triangle table. Transcribing one by hand
    is 1400 integers and a single typo makes a hole in one specific corner
    configuration, which appears in a reconstruction as a small tear that
    looks exactly like sensor noise and would be blamed on the depth camera.
    That is precisely the class of fault CLAUDE.md keeps a list of.
  - Surface nets needs no table at all: one vertex per sign-changing cell at
    the mean of its edge crossings, and one quad per sign-changing edge
    joining the four cells around it. It is fully vectorisable and the output
    is manifold by construction, because every interior edge produces exactly
    one quad.
  - On a plane - which is most of a room - the mean of the edge crossings
    lands ON the plane, so planar accuracy, the thing this pipeline is
    measured by, is not what is traded away. What is traded is sharpness at
    a convex edge, where surface nets rounds a corner by up to half a voxel.

  If a future session wants marching cubes, `extract_mesh` is the only
  function that has to change and the tests measure the output rather than
  the method.

THE CELL LATTICE IS THE VOXEL CENTRES, and the voxel centre convention is
`(index + 0.5) * voxel`, floor-indexed - identical to `cloud_map.py` (see
`CloudMap.points`). So a mesh built at 4 cm sits on the same lattice as the
LiDAR cloud and the two can be overlaid without a half-voxel slip, which is
the error `cloud_map` calls out as drawing "the whole room 2 cm south-west
looking entirely correct".
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# 8^3 = 512 voxels per block. The trade is allocation granularity against
# per-block overhead: at 2 cm a block is 16 cm, so a wall costs one block of
# thickness and the wasted volume is the part of the block the truncation band
# does not reach. Smaller blocks waste less and cost more python-level
# bookkeeping per frame; 8 is what Open3D's VoxelBlockGrid uses and the
# measured allocation is 29% of the dense equivalent at 1 cm on a small room
# and better than that on a large one (see the module docstring's table), so
# there is nothing here worth tuning.
BLOCK = 8
BLOCK_VOX = BLOCK ** 3

# Truncation, in voxels. The band has to be wide enough that a surface seen
# from two sides at slightly different poses still has overlapping bands to
# average, and narrow enough that two surfaces 2 * trunc apart - the two faces
# of a thin object - do not cancel each other out. 4 voxels is the usual
# choice and at 2 cm it is 8 cm, which is thinner than any wall and thicker
# than the pose error this robot has (CLAUDE.md 27.6e: about 1 ms of clock
# residual, 6 mm at 3 m turning at W_MAX).
TRUNC_VOX = 4.0

# The running mean stops moving once a voxel has been seen this many times.
# It is a LOW-PASS, not a counter: without a cap the 200th observation of a
# wall moves the estimate by 0.5%, which means a genuinely moved surface can
# never be corrected. 64 frames at a 2 Hz record rate is half a minute of
# looking, and after it the voxel still tracks change at 1/64 per frame.
MAX_WEIGHT = 64.0

# Extraction densifies the volume one slab of Z at a time, and this is the
# budget for the three dense arrays that slab needs (tsdf f32, weight f32,
# colour u8x3 = 11 bytes per lattice point). 128 MB keeps a 10 x 10 m room at
# 1 cm inside a laptop's comfort while still giving slabs tens of layers
# thick, so the per-slab python overhead is amortised over millions of cells.
SLAB_BUDGET_BYTES = 128 * 1024 ** 2

# Bytes of state per voxel: tsdf f32, weight f32, colour 3 x u8.
BYTES_PER_VOXEL = 4 + 4 + 3


@dataclass
class IntegrateStats:
    """Where one frame's pixels and voxels went.

    Same reasoning as `colour_fusion.FuseStats`: "the mesh has a hole in it"
    has half a dozen causes and only these counters distinguish them. A
    reconstruction that reports one number cannot say whether the depth was
    rejected, the blocks were never allocated, or the voxels projected off the
    image.
    """

    pixels: int = 0
    pixels_used: int = 0
    blocks_new: int = 0
    blocks_visited: int = 0
    voxels_updated: int = 0
    voxels_coloured: int = 0

    def add(self, other: "IntegrateStats") -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def as_dict(self) -> Dict[str, int]:
        return {k: int(getattr(self, k)) for k in self.__dataclass_fields__}


@dataclass
class Mesh:
    """Vertices in the LEVELLED ODOM frame, metres, floor at z = 0.

    The vertex coordinates are the robot's own frame and NOT a viewer's. The
    Y-up rotation a browser needs is applied in the glTF node matrix by
    `write_glb`, so the numbers in the file stay directly comparable with the
    LiDAR cloud, the wall positions and a tape measure. Baking the rotation
    into the vertices would make every measurement in every later session
    depend on remembering that it had been baked.
    """

    verts: np.ndarray                      # (V, 3) float32
    tris: np.ndarray                       # (T, 3) int32
    colours: np.ndarray                    # (V, 3) uint8 RGB
    normals: Optional[np.ndarray] = None   # (V, 3) float32, computed on demand

    def __len__(self) -> int:
        return int(self.verts.shape[0])

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        if len(self) == 0:
            z = np.zeros(3, dtype=np.float64)
            return z, z
        return self.verts.min(axis=0), self.verts.max(axis=0)

    def compute_normals(self) -> np.ndarray:
        """Area-weighted vertex normals.

        Area weighting rather than plain averaging because the triangles that
        surface nets produces vary a lot in size - a quad split across a
        curved region gives one big and one small triangle - and an unweighted
        mean lets the small one shout as loudly as the large one, which shows
        up as shading noise on what should be a flat wall.
        """
        if self.normals is not None:
            return self.normals
        v = self.verts.astype(np.float64)
        n = np.zeros_like(v)
        if self.tris.size:
            a, b, c = v[self.tris[:, 0]], v[self.tris[:, 1]], v[self.tris[:, 2]]
            # The cross product's LENGTH is twice the triangle area, so not
            # normalising it here is what makes this area-weighted.
            fn = np.cross(b - a, c - a)
            for i in range(3):
                np.add.at(n, self.tris[:, i], fn)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        self.normals = (n / ln).astype(np.float32)
        return self.normals

    # -- files ------------------------------------------------------------

    def write_ply(self, path: str) -> str:
        """Binary little-endian PLY with vertex colours and normals.

        Binary rather than ASCII: a million-vertex room is 30 MB binary and
        about 120 MB as text, and text costs a float-parse per number at both
        ends. Every mesh tool reads this variant.
        """
        nrm = self.compute_normals()
        v = self.verts.astype("<f4")
        n = nrm.astype("<f4")
        c = self.colours.astype(np.uint8)
        head = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment written by tsdf_volume.py, levelled odom frame, "
            "metres, floor at z=0\n"
            f"element vertex {len(self)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            f"element face {int(self.tris.shape[0])}\n"
            "property list uchar uint vertex_indices\n"
            "end_header\n"
        ).encode("ascii")
        vert = np.empty(len(self), dtype=[("x", "<f4"), ("y", "<f4"),
                                          ("z", "<f4"), ("nx", "<f4"),
                                          ("ny", "<f4"), ("nz", "<f4"),
                                          ("r", "u1"), ("g", "u1"),
                                          ("b", "u1")])
        vert["x"], vert["y"], vert["z"] = v[:, 0], v[:, 1], v[:, 2]
        vert["nx"], vert["ny"], vert["nz"] = n[:, 0], n[:, 1], n[:, 2]
        vert["r"], vert["g"], vert["b"] = c[:, 0], c[:, 1], c[:, 2]
        face = np.empty(int(self.tris.shape[0]),
                        dtype=[("n", "u1"), ("i", "<u4", 3)])
        face["n"] = 3
        face["i"] = self.tris.astype("<u4")
        with open(path, "wb") as f:
            f.write(head)
            f.write(vert.tobytes())
            f.write(face.tobytes())
        return path

    def write_glb(self, path: str) -> str:
        """glTF 2.0 binary, which is what the console will need.

        THE Y-UP ROTATION LIVES IN THE NODE MATRIX. glTF's world is Y-up and
        the robot's is Z-up, so a room written straight out lies on its side
        in every viewer. Rotating the VERTICES would fix the picture and break
        every measurement taken from the file afterwards, so the rotation goes
        in the node transform where a reader can see it and a measuring tool
        can ignore it.

        Colours ride as VEC4 unsigned bytes, normalized. VEC3 would be 3 bytes
        per vertex and glTF requires each accessor element to be 4-byte
        aligned, so VEC3/ubyte needs an explicit stride and is rejected by
        several loaders. The alpha channel is the cheapest way to be correct.
        """
        v = np.ascontiguousarray(self.verts, dtype="<f4")
        n = np.ascontiguousarray(self.compute_normals(), dtype="<f4")
        idx = np.ascontiguousarray(self.tris, dtype="<u4")
        rgba = np.empty((len(self), 4), dtype=np.uint8)
        rgba[:, :3] = self.colours
        rgba[:, 3] = 255

        blobs = [idx.tobytes(), v.tobytes(), n.tobytes(), rgba.tobytes()]
        views, off = [], 0
        for i, b in enumerate(blobs):
            views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b),
                          "target": 34963 if i == 0 else 34962})
            off += len(b)
            pad = (-off) % 4
            off += pad
            blobs[i] = b + b"\x00" * pad
        bin_chunk = b"".join(blobs)

        lo = v.min(axis=0).tolist() if len(self) else [0.0, 0.0, 0.0]
        hi = v.max(axis=0).tolist() if len(self) else [0.0, 0.0, 0.0]
        gltf = {
            "asset": {"version": "2.0", "generator": "tsdf_volume.py"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            # Column-major, and it maps robot (x, y, z) to glTF (x, z, -y):
            # a -90 degree rotation about X, so the robot's +Z (up) becomes
            # the viewer's +Y (up) and the handedness is preserved.
            "nodes": [{"mesh": 0,
                       "matrix": [1.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, -1.0, 0.0,
                                  0.0, 1.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 1.0]}],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 1, "NORMAL": 2, "COLOR_0": 3},
                "indices": 0, "mode": 4, "material": 0}]}],
            # doubleSided because a room is viewed from the INSIDE and a
            # single-sided material makes the far wall vanish as soon as the
            # camera is inside the box, which reads as a hole in the mesh.
            "materials": [{"doubleSided": True, "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0, "roughnessFactor": 1.0}}],
            "buffers": [{"byteLength": len(bin_chunk)}],
            "bufferViews": views,
            "accessors": [
                {"bufferView": 0, "componentType": 5125, "count": idx.size,
                 "type": "SCALAR"},
                {"bufferView": 1, "componentType": 5126, "count": len(self),
                 "type": "VEC3", "min": lo, "max": hi},
                {"bufferView": 2, "componentType": 5126, "count": len(self),
                 "type": "VEC3"},
                {"bufferView": 3, "componentType": 5121, "count": len(self),
                 "type": "VEC4", "normalized": True},
            ],
        }
        js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        js += b" " * ((-len(js)) % 4)          # JSON pads with SPACES, 0x20
        total = 12 + 8 + len(js) + 8 + len(bin_chunk)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<II", len(js), 0x4E4F534A))
            f.write(js)
            f.write(struct.pack("<II", len(bin_chunk), 0x004E4942))
            f.write(bin_chunk)
        return path


class TSDFVolume:
    """Sparse-block TSDF with per-voxel colour.

    `voxel_m` is the whole quality knob and everything else scales off it.
    """

    def __init__(self, voxel_m: float = 0.02, *,
                 trunc_vox: float = TRUNC_VOX,
                 max_weight: float = MAX_WEIGHT):
        if voxel_m <= 0.0:
            raise ValueError("voxel_m must be positive")
        self.voxel = float(voxel_m)
        self.trunc = float(trunc_vox) * self.voxel
        self.max_weight = float(max_weight)
        self.block_m = self.voxel * BLOCK

        self._slot: Dict[Tuple[int, int, int], int] = {}
        self._n = 0
        self._cap = 0
        self._bcoord = np.zeros((0, 3), dtype=np.int64)
        self._tsdf = np.zeros((0, BLOCK_VOX), dtype=np.float32)
        self._w = np.zeros((0, BLOCK_VOX), dtype=np.float32)
        self._rgb = np.zeros((0, BLOCK_VOX, 3), dtype=np.uint8)

        # Voxel centres inside a block, in voxel units. The reshape order
        # (lx, ly, lz) is fixed HERE and relied on by `_densify`; getting it
        # wrong transposes every block and produces a room that looks like
        # noise, so it is written once and never repeated.
        gx, gy, gz = np.meshgrid(np.arange(BLOCK), np.arange(BLOCK),
                                 np.arange(BLOCK), indexing="ij")
        self._local = (np.stack([gx, gy, gz], axis=-1)
                       .reshape(-1, 3).astype(np.float32) + 0.5)

    # -- storage ----------------------------------------------------------

    def __len__(self) -> int:
        return self._n

    @property
    def voxels(self) -> int:
        return self._n * BLOCK_VOX

    def memory_bytes(self) -> int:
        return self.voxels * BYTES_PER_VOXEL

    def _reserve(self, want: int) -> None:
        if want <= self._cap:
            return
        cap = max(64, self._cap * 2, want)
        def grow(a, shape, fill=None):
            b = np.empty((cap,) + shape, dtype=a.dtype)
            if fill is not None:
                b[:] = fill
            b[:self._n] = a[:self._n]
            return b
        self._bcoord = grow(self._bcoord, (3,), 0)
        # New tsdf starts at +1 (fully outside) with weight 0, so a block that
        # is allocated and never observed contributes no surface rather than a
        # surface at its boundary.
        self._tsdf = grow(self._tsdf, (BLOCK_VOX,), 1.0)
        self._w = grow(self._w, (BLOCK_VOX,), 0.0)
        self._rgb = grow(self._rgb, (BLOCK_VOX, 3), 0)
        self._cap = cap

    def _allocate(self, bcoords: np.ndarray) -> int:
        """Make sure every block coordinate in `bcoords` (M, 3) has a slot."""
        if bcoords.size == 0:
            return 0
        seen = []
        for b in bcoords:
            k = (int(b[0]), int(b[1]), int(b[2]))
            if k not in self._slot:
                self._slot[k] = self._n + len(seen)
                seen.append(k)
        if not seen:
            return 0
        self._reserve(self._n + len(seen))
        self._bcoord[self._n:self._n + len(seen)] = np.asarray(seen,
                                                               dtype=np.int64)
        self._tsdf[self._n:self._n + len(seen)] = 1.0
        self._w[self._n:self._n + len(seen)] = 0.0
        self._rgb[self._n:self._n + len(seen)] = 0
        self._n += len(seen)
        return len(seen)

    # -- integration -------------------------------------------------------

    def integrate(self, depth_m: np.ndarray, colour_bgr: np.ndarray,
                  intr, r_cam: np.ndarray, t_cam: np.ndarray, *,
                  min_range_m: float, max_range_m: float,
                  chunk_blocks: int = 4096) -> IntegrateStats:
        """One posed RGB-D frame into the volume.

        `intr` is a `colour_fusion.Intrinsics` - anything with fx, fy, ppx,
        ppy, width, height will do, and it is duck-typed on purpose so this
        module does not import the camera stack.

        `r_cam`, `t_cam` are the camera OPTICAL frame's pose in the world:
        `r_cam @ v_optical + t_cam == v_world`. That is exactly what
        `colour_fusion.camera_to_odom` returns, so the offline path and the
        live path cannot disagree about what a pose means.
        """
        st = IntegrateStats()
        d = np.asarray(depth_m, dtype=np.float32)
        c = np.asarray(colour_bgr)
        if d.ndim != 2 or c.ndim != 3 or c.shape[2] != 3:
            raise ValueError("depth must be (H, W) and colour (H, W, 3)")
        if d.shape != c.shape[:2]:
            raise ValueError(f"depth {d.shape} and colour {c.shape[:2]} "
                             "must be the same size")
        if d.shape != (int(intr.height), int(intr.width)):
            raise ValueError(f"frame {d.shape} does not match the intrinsics "
                             f"{(int(intr.height), int(intr.width))}")
        h, w = d.shape
        r = np.asarray(r_cam, dtype=np.float64)
        t = np.asarray(t_cam, dtype=np.float64).reshape(3)

        valid = np.isfinite(d) & (d > min_range_m) & (d < max_range_m)
        st.pixels = int(valid.sum())
        if st.pixels == 0:
            return st

        # -- allocate the band around every return --------------------------
        vv, uu = np.nonzero(valid)
        z = d[vv, uu].astype(np.float64)
        pc = np.stack([(uu - intr.ppx) / intr.fx * z,
                       (vv - intr.ppy) / intr.fy * z, z], axis=1)
        pw = pc @ r.T + t
        # A block is allocated for the surface AND for the ends of the
        # truncation band along the viewing ray, so the band is complete even
        # where it crosses into the next block. Without the two ends a wall
        # lying near a block face gets a one-sided band and marching the
        # isosurface across it finds no sign change.
        ray = pw - t
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-9)
        pts = np.concatenate([pw, pw + self.trunc * ray,
                              pw - self.trunc * ray], axis=0)
        b = np.floor(pts / self.block_m).astype(np.int64)
        # Pack to one int64 so `np.unique` runs on a 1-D array; the room is
        # far smaller than the +/- 2^20 blocks this leaves room for.
        key = ((b[:, 0] + (1 << 20)) << 42) | ((b[:, 1] + (1 << 20)) << 21) \
            | (b[:, 2] + (1 << 20))
        _, first = np.unique(key, return_index=True)
        st.blocks_new = self._allocate(b[first])

        # -- which blocks can this frame possibly touch ---------------------
        if self._n == 0:
            return st
        centres = (self._bcoord[:self._n].astype(np.float64) + 0.5) \
            * self.block_m
        pcam = (centres - t) @ r          # world -> optical is R transpose
        zc = pcam[:, 2]
        # A block's own half-diagonal plus the truncation band: the largest
        # distance from its centre to anything it holds an opinion about.
        rad = 0.5 * math.sqrt(3.0) * self.block_m + self.trunc
        near = np.maximum(zc, 0.1)        # clamp so the margin cannot blow up
        mu = intr.fx * rad / near
        mv = intr.fy * rad / near
        ub = intr.fx * pcam[:, 0] / np.where(zc > 1e-6, zc, 1e-6) + intr.ppx
        vb = intr.fy * pcam[:, 1] / np.where(zc > 1e-6, zc, 1e-6) + intr.ppy
        sel = ((zc > min_range_m - rad) & (zc < max_range_m + rad)
               & (ub > -mu) & (ub < w + mu) & (vb > -mv) & (vb < h + mv))
        slots = np.flatnonzero(sel)
        st.blocks_visited = int(slots.size)
        if slots.size == 0:
            return st

        used = np.zeros(d.shape, dtype=bool)
        for s0 in range(0, slots.size, chunk_blocks):
            sl = slots[s0:s0 + chunk_blocks]
            st_c = self._integrate_blocks(sl, d, c, intr, r, t,
                                          min_range_m, max_range_m, used)
            st.voxels_updated += st_c[0]
            st.voxels_coloured += st_c[1]
        st.pixels_used = int(used.sum())
        return st

    def _integrate_blocks(self, sl, d, c, intr, r, t, min_r, max_r, used):
        vs = self.voxel
        base = (self._bcoord[sl] * BLOCK).astype(np.float32)      # (m, 3)
        p = (base[:, None, :] + self._local[None, :, :]) * vs     # (m, 512, 3)
        p = p.reshape(-1, 3).astype(np.float64)
        pcam = (p - t) @ r
        z = pcam[:, 2]
        ok = z > 1e-6
        if not ok.any():
            return 0, 0
        zs = np.where(ok, z, 1.0)
        u = intr.fx * pcam[:, 0] / zs + intr.ppx
        v = intr.fy * pcam[:, 1] / zs + intr.ppy
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        ok &= (ui >= 0) & (ui < intr.width) & (vi >= 0) & (vi < intr.height)
        if not ok.any():
            return 0, 0
        ui = np.where(ok, ui, 0)
        vi = np.where(ok, vi, 0)
        dd = d[vi, ui]
        ok &= np.isfinite(dd) & (dd > min_r) & (dd < max_r)
        # THE PROJECTIVE SDF: the difference along the optical axis between
        # what the camera measured at this pixel and how far away this voxel
        # is. It over-estimates the true distance to the surface when the
        # surface is oblique, by 1/cos(angle), which is the standard and
        # accepted approximation - it biases the isosurface toward the camera
        # on a steeply angled wall by less than the truncation and washes out
        # once the same wall is seen from a second direction.
        sdf = dd - z
        ok &= sdf > -self.trunc
        if not ok.any():
            return 0, 0
        idx = np.flatnonzero(ok)
        sdf = np.clip(sdf[idx] / self.trunc, -1.0, 1.0).astype(np.float32)

        # Flat index into the (slot, voxel) storage.
        slot = np.repeat(sl, BLOCK_VOX)[idx]
        lv = np.tile(np.arange(BLOCK_VOX), sl.size)[idx]

        w_old = self._w[slot, lv]
        w_new = w_old + 1.0
        self._tsdf[slot, lv] = (self._tsdf[slot, lv] * w_old + sdf) / w_new
        self._w[slot, lv] = np.minimum(w_new, self.max_weight)

        # Colour only inside the band. Outside it the voxel is nowhere near
        # the surface and the pixel it projects into belongs to whatever is
        # actually there, so taking its colour would drag the wall's paint
        # through the air in front of it.
        band = np.abs(sdf) < 1.0
        cu, cv = ui[idx][band], vi[idx][band]
        if cu.size:
            used[cv, cu] = True
            px = c[cv, cu][:, ::-1].astype(np.float32)     # BGR -> RGB
            s2, l2 = slot[band], lv[band]
            old = self._rgb[s2, l2].astype(np.float32)
            a = (1.0 / w_new[band])[:, None]
            # Rounded back into uint8 every frame. The rounding error is at
            # most half a level and it does not accumulate, because the mean
            # is stored rather than the sum; once the increment falls below
            # half a level the colour has converged and stops moving, which is
            # the same behaviour `cloud_map._conf_byte` relies on.
            self._rgb[s2, l2] = np.clip(old + (px - old) * a + 0.5,
                                        0, 255).astype(np.uint8)
        return int(idx.size), int(band.sum())

    # -- extraction --------------------------------------------------------

    def _bounds_vox(self) -> Tuple[np.ndarray, np.ndarray]:
        b = self._bcoord[:self._n]
        return b.min(axis=0) * BLOCK, (b.max(axis=0) + 1) * BLOCK

    def _densify(self, v0, nx, ny, k0, kn):
        """One slab of the lattice, dense. Unobserved points read weight 0."""
        T = np.ones((nx, ny, kn), dtype=np.float32)
        W = np.zeros((nx, ny, kn), dtype=np.float32)
        C = np.zeros((nx, ny, kn, 3), dtype=np.uint8)
        zlo = v0[2] + k0
        zhi = zlo + kn
        b = self._bcoord[:self._n]
        hit = np.flatnonzero((b[:, 2] * BLOCK < zhi)
                             & ((b[:, 2] + 1) * BLOCK > zlo))
        for s in hit:
            bx, by, bz = (int(x) for x in b[s])
            x0 = bx * BLOCK - v0[0]
            y0 = by * BLOCK - v0[1]
            z0 = bz * BLOCK - zlo
            # Clip against the slab in Z only; X and Y always fit, because the
            # lattice is the union of whole blocks by construction.
            a0 = max(0, -z0)
            a1 = min(BLOCK, kn - z0)
            if a1 <= a0:
                continue
            t3 = self._tsdf[s].reshape(BLOCK, BLOCK, BLOCK)
            w3 = self._w[s].reshape(BLOCK, BLOCK, BLOCK)
            c3 = self._rgb[s].reshape(BLOCK, BLOCK, BLOCK, 3)
            T[x0:x0 + BLOCK, y0:y0 + BLOCK, z0 + a0:z0 + a1] = t3[:, :, a0:a1]
            W[x0:x0 + BLOCK, y0:y0 + BLOCK, z0 + a0:z0 + a1] = w3[:, :, a0:a1]
            C[x0:x0 + BLOCK, y0:y0 + BLOCK, z0 + a0:z0 + a1] = c3[:, :, a0:a1]
        return T, W, C

    def extract_mesh(self, min_weight: float = 1.0) -> Mesh:
        """Surface nets over the whole volume. See the module docstring.

        `min_weight` is the evidence bar a lattice point has to clear before
        it is allowed to contribute a surface. 1.0 means one look, which is
        right for a synthetic scene and generous for a real one: raising it to
        2 or 3 removes the speckle a single noisy frame leaves in mid-air, at
        the cost of eroding whatever was only ever seen once.
        """
        if self._n == 0:
            return Mesh(np.zeros((0, 3), np.float32),
                        np.zeros((0, 3), np.int32),
                        np.zeros((0, 3), np.uint8))
        v0, v1 = self._bounds_vox()
        nx, ny, nz = (v1 - v0).astype(int)
        if min(nx, ny, nz) < 2:
            return Mesh(np.zeros((0, 3), np.float32),
                        np.zeros((0, 3), np.int32),
                        np.zeros((0, 3), np.uint8))

        per_layer = nx * ny * BYTES_PER_VOXEL
        slab = max(2, min(nz, int(SLAB_BUDGET_BYTES // max(per_layer, 1))))

        keys: List[np.ndarray] = []
        codes: List[np.ndarray] = []
        pos: List[np.ndarray] = []
        col: List[np.ndarray] = []
        k0 = 0
        while k0 < nz - 1:
            kn = min(slab, nz - k0)
            if kn < 2:
                break
            T, W, C = self._densify(v0, nx, ny, k0, kn)
            k, code, p, cc = _surface_nets_cells(T, W, C, min_weight)
            if k.size:
                # Cell index is GLOBAL in the lattice, so cells found in
                # different slabs can still find each other when the faces are
                # built. A slab-local index would silently join two rooms.
                gi = k[:, 0]
                gj = k[:, 1]
                gk = k[:, 2] + k0
                keys.append((gi * ny + gj) * nz + gk)
                codes.append(code)
                pos.append(np.stack([gi + p[:, 0], gj + p[:, 1],
                                     gk + p[:, 2]], axis=1))
                col.append(cc)
            # Slabs advance by kn - 1 corner layers, so the last corner layer
            # of one slab is the first of the next and every cell is visited
            # exactly once.
            k0 += kn - 1

        if not keys:
            return Mesh(np.zeros((0, 3), np.float32),
                        np.zeros((0, 3), np.int32),
                        np.zeros((0, 3), np.uint8))
        key = np.concatenate(keys)
        code = np.concatenate(codes)
        p = np.concatenate(pos)
        cc = np.concatenate(col)
        order = np.argsort(key, kind="stable")
        key, code, p, cc = key[order], code[order], p[order], cc[order]

        verts = ((p + v0.astype(np.float64) + 0.5) * self.voxel).astype(
            np.float32)
        tris = _surface_nets_faces(key, code, nx, ny, nz)
        return Mesh(verts, tris, cc)


# --------------------------------------------------------------------------
# surface nets, in two halves: the vertices, then the faces
# --------------------------------------------------------------------------

# Cell corner offsets, and the bit each one owns. Corner b has offset
# (b & 1, (b >> 1) & 1, (b >> 2) & 1), so bit 0 is the cell's minimum corner,
# bit 1 is one step in +X, bit 2 in +Y and bit 4 in +Z. Every edge lookup
# below is written in terms of these bits rather than in terms of a table.
_CORNER = np.array([[b & 1, (b >> 1) & 1, (b >> 2) & 1] for b in range(8)],
                   dtype=np.float32)

# The 12 edges as (bit_a, bit_b). Two corners are joined by an edge exactly
# when their bit patterns differ in one bit, which is what this expression
# says, so there is no transcribed table to get wrong.
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8)
          if bin(a ^ b).count("1") == 1]


def _surface_nets_cells(T, W, C, min_weight):
    """One vertex per sign-changing cell of a dense slab.

    Returns (cell_ijk, corner_sign_code, vertex_offset_in_cell, rgb).

    A cell needs ALL EIGHT corners observed. Allowing partly observed cells
    would let the surface wander into unobserved space along whichever edges
    happened to have data, which produces exactly the confident-looking
    invented geometry this whole stack refuses elsewhere: `CloudMap.colour()`
    discards samples with no voxel, `colour_fusion` refuses a voxel whose
    depth pixel is invalid, and this is the same rule at the mesh.
    """
    ok = W >= min_weight
    neg = T < 0.0
    cv = np.ones(np.array(T.shape) - 1, dtype=bool)
    code = np.zeros(np.array(T.shape) - 1, dtype=np.uint8)
    tc = []
    ccor = []
    for b in range(8):
        dx, dy, dz = (b & 1, (b >> 1) & 1, (b >> 2) & 1)
        sl = (slice(dx, dx + T.shape[0] - 1),
              slice(dy, dy + T.shape[1] - 1),
              slice(dz, dz + T.shape[2] - 1))
        cv &= ok[sl]
        code |= (neg[sl].astype(np.uint8) << b)
        tc.append(T[sl])
        ccor.append(C[sl])
    active = cv & (code != 0) & (code != 255)
    ii, jj, kk = np.nonzero(active)
    if ii.size == 0:
        return (np.zeros((0, 3), np.int64), np.zeros(0, np.uint8),
                np.zeros((0, 3), np.float64), np.zeros((0, 3), np.uint8))
    tv = np.stack([t[active] for t in tc], axis=1).astype(np.float64)
    cvx = np.stack([c[active] for c in ccor], axis=1).astype(np.float64)

    acc = np.zeros((ii.size, 3))
    accc = np.zeros((ii.size, 3))
    cnt = np.zeros(ii.size)
    for a, b in _EDGES:
        ta, tb = tv[:, a], tv[:, b]
        cross = (ta < 0.0) != (tb < 0.0)
        if not cross.any():
            continue
        den = ta - tb
        # A zero denominator means both corners are exactly zero, which puts
        # the crossing at the midpoint; anything else here would be a divide
        # by zero producing an infinite vertex position.
        f = np.where(np.abs(den) > 1e-12, ta / np.where(den == 0, 1.0, den),
                     0.5)
        f = np.clip(f, 0.0, 1.0)[cross]
        pa = _CORNER[a].astype(np.float64)
        pb = _CORNER[b].astype(np.float64)
        acc[cross] += pa + (pb - pa) * f[:, None]
        accc[cross] += cvx[cross, a] + (cvx[cross, b] - cvx[cross, a]) \
            * f[:, None]
        cnt[cross] += 1.0
    cnt = np.maximum(cnt, 1.0)[:, None]
    return (np.stack([ii, jj, kk], axis=1).astype(np.int64),
            code[active], acc / cnt,
            np.clip(accc / cnt + 0.5, 0, 255).astype(np.uint8))


def _surface_nets_faces(key, code, nx, ny, nz):
    """One quad per sign-changing lattice edge, as two triangles.

    THE WINDING IS DERIVED, NOT GUESSED. `tsdf` is positive in the free space
    between the camera and the surface and negative behind it, so the outward
    normal points along increasing tsdf. For the edge running in +X out of a
    cell's minimum corner, the four cells around it are stepped through in the
    order (-Y,-Z), (+Y,-Z), (+Y,+Z), (-Y,+Z): that traversal is
    counter-clockwise seen from +X, because (y_hat) cross (y_hat + z_hat) is
    +x_hat, so it gives a +X normal. When the sign runs the other way the loop
    is reversed. The same construction gives the other two axes by cycling
    x -> y -> z, which is why there are three near-identical blocks below
    rather than a table.
    """
    if key.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    i = key // (ny * nz)
    rem = key % (ny * nz)
    j = rem // nz
    k = rem % nz

    def vid(ci, cj, ck, ok):
        """Vertex id of the cell at (ci, cj, ck), and whether it exists."""
        kq = (ci * ny + cj) * nz + ck
        pos = np.searchsorted(key, kq)
        pos = np.clip(pos, 0, key.size - 1)
        good = ok & (key[pos] == kq)
        return pos, good

    quads = []
    b0 = (code >> 0) & 1
    for axis in range(3):
        # bit of the corner one step along this axis: +X is bit 1, +Y bit 2,
        # +Z bit 4.
        b1 = (code >> (1 << axis)) & 1
        cross = b0 != b1
        if not cross.any():
            continue
        ci, cj, ck = i[cross], j[cross], k[cross]
        flip = (b0[cross] == 0)      # min corner positive -> normal is -axis
        if axis == 0:
            ok = (cj >= 1) & (ck >= 1)
            offs = [(0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0)]
        elif axis == 1:
            ok = (ci >= 1) & (ck >= 1)
            offs = [(-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1)]
        else:
            ok = (ci >= 1) & (cj >= 1)
            offs = [(-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0)]
        ids = []
        good = ok
        for dx, dy, dz in offs:
            p, g = vid(ci + dx, cj + dy, ck + dz, ok)
            ids.append(p)
            good &= g
        if not good.any():
            continue
        q = np.stack([x[good] for x in ids], axis=1)
        fl = flip[good]
        q = np.where(fl[:, None], q[:, ::-1], q)
        quads.append(q)
    if not quads:
        return np.zeros((0, 3), dtype=np.int32)
    q = np.concatenate(quads, axis=0)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=0)
    return tris.astype(np.int32)


# --------------------------------------------------------------------------
# depth conditioning
# --------------------------------------------------------------------------

def bilateral_depth(depth_m: np.ndarray, *, radius: int = 2,
                    sigma_space_px: float = 2.0,
                    sigma_range_m: float = 0.03) -> np.ndarray:
    """Edge-preserving smoothing of a depth image, holes handled honestly.

    WHY NOT `cv2.bilateralFilter`. It has no concept of an invalid pixel, and
    a D455 depth image is full of them - zeros at glossy floors, dark
    surfaces, and the shadow beside every object. Handing it zeros makes every
    pixel within the kernel of a hole get dragged toward zero, which pulls a
    wall a few centimetres toward the camera exactly along the silhouettes
    where the reconstruction is already weakest. That is a plausible-looking
    wrong answer, which is the failure mode this repo keeps a list of.

    So this is a masked bilateral: invalid pixels contribute nothing, a pixel
    with no valid neighbours stays invalid, and the range term does the job it
    is there for - a neighbour half a metre further away is a different
    surface and is weighted out, so an edge stays an edge.

    `sigma_range_m` 0.03 is set against the D455's own noise rather than
    picked: at 2 m the quoted error is under 2%, so a 3 cm range sigma keeps
    samples from the same surface and rejects the far side of any step bigger
    than the noise. `radius` 2 is a 5x5 window, which is 25 shifted array
    operations, measured at 60 ms on an 848x480 frame against about 160 ms to
    integrate one - so it is a quarter of the cost of a frame and it is worth
    it: on the synthetic room with 0.5% depth noise it takes the mean wall
    error from 3.8 mm to 1.9 mm and the mesh from 163k vertices to 130k,
    because the speckle it removes was surface the extractor had to wrap.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.0)
    if radius <= 0:
        return np.where(valid, d, 0.0).astype(np.float32)
    dv = np.where(valid, d, 0.0).astype(np.float32)
    num = np.zeros_like(dv)
    den = np.zeros_like(dv)
    inv_s2 = 1.0 / (2.0 * sigma_space_px ** 2)
    inv_r2 = 1.0 / (2.0 * sigma_range_m ** 2)
    h, w = d.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ys0, ys1 = max(0, dy), min(h, h + dy)
            yd0, yd1 = max(0, -dy), min(h, h - dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            xd0, xd1 = max(0, -dx), min(w, w - dx)
            nb = dv[ys0:ys1, xs0:xs1]
            nv = valid[ys0:ys1, xs0:xs1]
            ctr = dv[yd0:yd1, xd0:xd1]
            cvd = valid[yd0:yd1, xd0:xd1]
            ws = math.exp(-(dx * dx + dy * dy) * inv_s2)
            diff = nb - ctr
            wgt = ws * np.exp(-(diff * diff) * inv_r2) * (nv & cvd)
            num[yd0:yd1, xd0:xd1] += wgt * nb
            den[yd0:yd1, xd0:xd1] += wgt
    out = np.zeros_like(dv)
    np.divide(num, den, out=out, where=den > 0.0)
    return np.where(valid & (den > 0.0), out, 0.0).astype(np.float32)


def from_sdf(sdf_fn, lo, hi, voxel_m: float, *, trunc_vox: float = TRUNC_VOX,
             colour_fn=None) -> TSDFVolume:
    """A volume filled from an ANALYTIC signed distance function.

    This exists for one reason: it is how the extractor gets tested against a
    surface whose true position is known to machine precision rather than
    against a reconstruction, which could be wrong in the same way twice.
    `tests/test_session_to_mesh.py` group 2 runs a sphere through it and
    measures the radius of every vertex.

    THE SIGN CONVENTION IS THE INTEGRATOR'S, not the usual one for an SDF:
    POSITIVE IS OUTSIDE the surface, on the free-space side, because that is
    what `integrate` produces (`sdf = measured_depth - voxel_depth`, positive
    in the air between the camera and the wall). A function written with the
    opposite sign will produce a mesh with every normal inverted and no other
    symptom, which is why this sentence is here.

    `colour_fn` takes the same (N, 3) points and returns (N, 3) uint8 RGB.
    """
    v = TSDFVolume(voxel_m, trunc_vox=trunc_vox)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    b0 = np.floor(lo / v.block_m).astype(np.int64)
    b1 = np.floor(hi / v.block_m).astype(np.int64) + 1
    coords = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(b0, b1)],
                                  indexing="ij"), axis=-1).reshape(-1, 3)
    v._allocate(coords)
    base = (v._bcoord[:v._n] * BLOCK).astype(np.float64)
    p = ((base[:, None, :] + v._local[None, :, :]) * v.voxel).reshape(-1, 3)
    s = np.asarray(sdf_fn(p), dtype=np.float64)
    v._tsdf[:v._n] = np.clip(s / v.trunc, -1.0, 1.0).reshape(
        v._n, BLOCK_VOX).astype(np.float32)
    v._w[:v._n] = 1.0
    if colour_fn is not None:
        v._rgb[:v._n] = np.asarray(colour_fn(p), dtype=np.uint8).reshape(
            v._n, BLOCK_VOX, 3)
    return v
