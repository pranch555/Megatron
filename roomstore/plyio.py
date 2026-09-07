"""Read a 3DGS .ply: the header, the capture viewpath, and the gaussians.

Stdlib plus numpy. No torch, so this runs on the Mac and on the Jetson as well
as on the DGX, and the store can be inspected anywhere.

WHY A SECOND READER EXISTS AT ALL. `train_colmap.save_ply` is the writer and
there was no reader, because the trainer never needed one - it always had the
checkpoint in hand. The store does need one: a .ply is the interchange format
that survives a torch version bump, and `torch.load` on a checkpoint is an
UNPICKLE. The store loads the checkpoint with `weights_only=True` where it can
and falls back to this, and `roomstore/tests/test_roomstore.py` group 6 asserts
the two paths produce identical arrays on a real room, because two loaders that
disagree is the same bug generator as two rasterisers that disagree.

THE PROPERTY ORDER IS THE CONTRACT, and it is not guessed. `save_ply` writes

    x y z  nx ny nz  f_dc_0..2  f_rest_0..K  opacity  scale_0..2  rot_0..3

with `shN` transposed to channel-major before flattening, so `f_rest` is laid
out as [3 channels][K-1 coefficients] and has to be un-transposed on the way
back in. Reading it in the written order rather than by name would work today
and break silently the first time anyone reorders the writer, so every field is
located BY NAME from the header.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

# The header marker `splat_viewpath.py` writes. Keep this string in step with
# that file: it is the only thing tying the two together, and a viewer that
# looks for the wrong word silently gets no path and frames the bounding box
# from outside, where a splat has nothing to say.
VIEWPATH_MARKER = "viewpath"

# How many bytes of a .ply to read while hunting for `end_header`. A 3DGS
# header is about 1.2 kB of property lines; 60 viewpath comments at roughly 60
# characters each add 3.6 kB. 64 kB is a factor of ten over the largest header
# this repo can produce and still a single read.
HEADER_SCAN_BYTES = 64 * 1024

_PLY_TYPES = {
    "float": np.dtype("<f4"), "float32": np.dtype("<f4"),
    "double": np.dtype("<f8"), "float64": np.dtype("<f8"),
    "uchar": np.dtype("u1"), "uint8": np.dtype("u1"),
    "char": np.dtype("i1"), "int8": np.dtype("i1"),
    "ushort": np.dtype("<u2"), "uint16": np.dtype("<u2"),
    "short": np.dtype("<i2"), "int16": np.dtype("<i2"),
    "uint": np.dtype("<u4"), "uint32": np.dtype("<u4"),
    "int": np.dtype("<i4"), "int32": np.dtype("<i4"),
}


class PlyHeader:
    """What the header says, with the byte offset the body starts at."""

    def __init__(self, count: int, props: List[Tuple[str, str]],
                 offset: int, comments: List[str], fmt: str):
        self.count = count
        self.props = props          # ordered [(type, name), ...]
        self.offset = offset        # first byte of the binary body
        self.comments = comments
        self.fmt = fmt

    @property
    def names(self) -> List[str]:
        return [n for _t, n in self.props]

    def dtype(self) -> np.dtype:
        return np.dtype([(n, _PLY_TYPES[t]) for t, n in self.props])

    @property
    def itemsize(self) -> int:
        return self.dtype().itemsize


def read_header(path: str) -> PlyHeader:
    with open(path, "rb") as f:
        raw = f.read(HEADER_SCAN_BYTES)
    cut = raw.find(b"end_header")
    if cut < 0:
        raise ValueError(
            f"{path}: no end_header in the first {HEADER_SCAN_BYTES} bytes. "
            f"Either this is not a PLY or its header is far larger than "
            f"anything this repo writes.")
    eol = raw.find(b"\n", cut) + 1
    text = raw[:cut].decode("ascii", "replace")

    fmt = ""
    count = -1
    props: List[Tuple[str, str]] = []
    comments: List[str] = []
    in_vertex = False
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "comment":
            comments.append(" ".join(t[1:]))
        elif t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            # Only the `vertex` element carries gaussians. Any other element
            # (a face list, say) would follow it in the body and would have to
            # be skipped; this repo never writes one, so refuse rather than
            # silently mis-stride.
            in_vertex = (t[1] == "vertex")
            if in_vertex:
                count = int(t[2])
            elif count >= 0:
                raise ValueError(
                    f"{path}: element '{t[1]}' follows vertex. This reader "
                    f"only handles a vertex-only PLY, which is all "
                    f"train_colmap.save_ply writes.")
        elif t[0] == "property" and in_vertex:
            if t[1] == "list":
                raise ValueError(f"{path}: list property '{t[-1]}' in vertex")
            props.append((t[1], t[2]))
    if count < 0:
        raise ValueError(f"{path}: header declares no vertex element")
    if fmt != "binary_little_endian":
        raise ValueError(
            f"{path}: format is '{fmt}'. Only binary_little_endian is "
            f"supported, which is what save_ply writes.")
    return PlyHeader(count, props, eol, comments, fmt)


def read_viewpath(path: str) -> List[List[float]]:
    """The capture viewpoints written by `splat_viewpath.py`, or [].

    Each entry is [ex, ey, ez, fx, fy, fz]: an eye position and a unit forward
    direction in the world frame. An empty list means the file carries no path,
    which is normal for a .ply trained before `splat_viewpath.py` existed - the
    store then derives the path from the COLMAP model instead and records that
    it did.
    """
    out: List[List[float]] = []
    for c in read_header(path).comments:
        t = c.split()
        if len(t) == 7 and t[0] == VIEWPATH_MARKER:
            try:
                v = [float(x) for x in t[1:]]
            except ValueError:
                continue
            out.append(v)
    return out


def load_gaussians(path: str) -> Dict[str, np.ndarray]:
    """The raw, UNACTIVATED parameters, in the checkpoint's own layout.

    Returns the same six keys a `ckpt_*.pt` holds, with the same meanings, so
    the renderer has one code path after loading:
      means      [N,3]   world metres
      quats      [N,4]   wxyz, unnormalised as stored
      scales     [N,3]   LOG scale; the renderer exponentiates
      opacities  [N]     LOGIT opacity; the renderer sigmoids
      sh0        [N,1,3] the DC spherical-harmonic band
      shN        [N,K,3] the higher bands, K = (deg+1)^2 - 1
    """
    h = read_header(path)
    arr = np.fromfile(path, dtype=h.dtype(), count=h.count, offset=h.offset)
    if arr.shape[0] != h.count:
        raise ValueError(f"{path}: header says {h.count} vertices, read "
                         f"{arr.shape[0]}. The file is truncated.")

    def cols(prefix: str, n: int) -> np.ndarray:
        return np.stack([arr[f"{prefix}{i}"] for i in range(n)], axis=1)

    names = set(h.names)
    n_rest = sum(1 for n in names if n.startswith("f_rest_"))
    if n_rest % 3:
        raise ValueError(f"{path}: {n_rest} f_rest columns is not a multiple "
                         f"of 3, so it cannot be channel-major SH")
    k = n_rest // 3

    means = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    sh0 = cols("f_dc_", 3).astype(np.float32)[:, None, :]
    # save_ply did  shN.transpose(0, 2, 1).reshape(n, -1), i.e. [N, 3, K] then
    # flatten. Undo exactly that, in that order.
    shN = (cols("f_rest_", n_rest).astype(np.float32)
           .reshape(-1, 3, k).transpose(0, 2, 1)) if k else \
        np.zeros((h.count, 0, 3), np.float32)
    return {
        "means": means,
        "quats": cols("rot_", 4).astype(np.float32),
        "scales": cols("scale_", 3).astype(np.float32),
        "opacities": arr["opacity"].astype(np.float32),
        "sh0": sh0,
        "shN": np.ascontiguousarray(shN),
    }


def sh_degree_of(shN_k: int) -> int:
    """K higher-band coefficients came from which SH degree.

    K = (deg + 1)^2 - 1, so deg = sqrt(K + 1) - 1. Refuse a K that is not a
    perfect square minus one rather than rounding, because a wrong degree makes
    the rasteriser read past the end of a band and the render comes out
    plausible and wrong.
    """
    root = int(round((shN_k + 1) ** 0.5))
    if root * root != shN_k + 1:
        raise ValueError(f"{shN_k} SH coefficients is not (deg+1)^2 - 1")
    return root - 1


def peek_count(path: str) -> int:
    return read_header(path).count


def bounds_from_means(means: np.ndarray, trim: float = 0.5
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """A robust bounding box of the scene, as [min], [max].

    TRIMMED, not the raw extremes. A 3DGS fit routinely leaves a handful of
    huge, near-transparent gaussians far outside the room (the optimiser parks
    background there), and the raw min/max is then metres wrong and a viewer
    framing on it starts outside the room looking at nothing. 0.5% off each end
    of each axis discards those while a real wall, which is tens of thousands
    of gaussians, cannot be trimmed away.
    """
    lo = np.percentile(means, trim, axis=0)
    hi = np.percentile(means, 100.0 - trim, axis=0)
    return lo.astype(float), hi.astype(float)


def find_ply(run_dir: str) -> Optional[str]:
    p = os.path.join(run_dir, "point_cloud.ply")
    return p if os.path.exists(p) else None


_CKPT_RE = re.compile(r"^ckpt_(\d+)\.pt$")


def find_ckpt(run_dir: str) -> Optional[str]:
    """The highest-iteration checkpoint in a training run directory."""
    best, best_it = None, -1
    for f in os.listdir(run_dir) if os.path.isdir(run_dir) else []:
        m = _CKPT_RE.match(f)
        if m and int(m.group(1)) > best_it:
            best, best_it = os.path.join(run_dir, f), int(m.group(1))
    return best
