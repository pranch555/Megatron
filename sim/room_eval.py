"""room_eval.py - the HELD-OUT scanned room, as an occupancy grid.

RETRAIN_PLAN section P.4:

    Point-to-point in the held-out scanned room. Sample 100 random reachable
    start/goal pairs and measure success rate, path length ratio and time.
    THIS IS THE NUMBER THAT ANSWERS "can it go to any point in the room",
    and nothing in the old validation set measured it.

The room is a Polycam scan of the real room the tank drives in, 4.53 x 6.20 m.
It is a HELD-OUT benchmark: the policy is trained only on procedural rooms
from `world_gen.py` and has never seen this geometry. CLAUDE.md section 6:
"Keep the scanned room as a held-out benchmark. Do not train on it."

WHAT THIS MODULE DOES

`room_band.npz` stores the scan as sensing-band TRIANGLES, not as a grid,
because the old warp-based pipeline ray-cast against the mesh directly. The
analytic sim marches an occupancy grid instead, so the mesh has to be
projected onto the same 5 cm lattice `world_gen` produces:

  1. keep triangles whose z span overlaps the sensing band 0.07-0.48 m
     (BAND_Z_MAX is 0.48, not the 0.50 the npz was built with. The lid is the
     tank's own height plus headroom, so it moved when the tank did:

         tank top, taped 2026-09-08                        0.4318 m
         headroom an overhang must leave to be passed       0.048 m
         BAND_Z_MAX                                         0.480 m

     It read 0.35 from 2026-08-12 to 2026-09-08, argued from a 0.3048 m tank.
     That argument was correct until the gimbal, the RealSense and the riser
     that lifts the lens clear of the LiDAR took the tank to 17 in. See
     RETRAIN_PLAN D.2 and ray_extractor.BAND_Z_MAX for the derivation)
  2. sample each triangle densely enough that no 5 cm cell is missed
  3. mark those cells occupied, in the sim's occ[ix, iy] convention
  4. seal everything outside the scan footprint, so the planner cannot leak
     out through a gap in the scan

Then `sample_pairs()` draws start/goal pairs that the real wavefront planner
confirms are mutually reachable for the INFLATED footprint, so every pair is
a fair test rather than an impossible one.
"""

from __future__ import annotations

import math
import os
import sys
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import tank_spec_sim as S          # noqa: E402
from sim.world_gen import from_planner, to_planner   # noqa: E402
from wavefront import inflate, wavefront    # noqa: E402

ROOM_NPZ = "C:/tank_rl/room_band.npz"
# Barycentric samples per triangle edge. The worst triangle in the scan has a
# 0.44 m edge, so 20 subdivisions put samples 0.022 m apart - under half a
# 5 cm cell, which is what guarantees no cell is stepped over.
TRI_SUBDIV = 20


def _barycentric(k: int) -> np.ndarray:
    """(P, 3) barycentric weights on a k-subdivided triangle."""
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    m = (i + j) <= k
    a = i[m] / k
    b = j[m] / k
    return np.stack([a, b, 1.0 - a - b], axis=1).astype(np.float32)


def load_room(res: float = S.GRID_RES_M,
              n_cells: int = 160,
              npz_path: str = ROOM_NPZ,
              band=(S.BAND_Z_MIN, S.BAND_Z_MAX)):
    """Rasterise the scan onto the sim lattice.

    Returns (occ, offset, info):
      occ    (n_cells, n_cells) bool, sim occ[ix, iy] convention
      offset (dx, dy) added to SCAN coordinates to get sim world metres
      info   dict of provenance numbers, for the report header
    """
    d = np.load(npz_path, allow_pickle=True)
    verts = d["vertices"].astype(np.float64)
    faces = d["faces"].astype(np.int64)
    tri = verts[faces]                                   # (F, 3, 3)

    # 1. keep only triangles that intersect the sensing band
    zmin, zmax = tri[:, :, 2].min(axis=1), tri[:, :, 2].max(axis=1)
    keep = (zmax >= band[0]) & (zmin <= band[1])
    tri = tri[keep]

    # 2. centre the scan in the grid
    lo = verts[:, :2].min(axis=0)
    hi = verts[:, :2].max(axis=0)
    extent = n_cells * res
    offset = (0.5 * extent - 0.5 * (lo + hi))
    if (hi - lo).max() > extent:
        raise ValueError(f"scan is {hi - lo} m but the grid is only "
                         f"{extent:.1f} m; raise n_cells")

    # 3. dense barycentric sampling -> cells
    bc = _barycentric(TRI_SUBDIV)                        # (P, 3)
    pts = np.einsum("pk,fkd->fpd", bc, tri[:, :, :2])    # (F, P, 2)
    pts = pts.reshape(-1, 2) + offset
    ix = np.floor(pts[:, 0] / res).astype(np.int64)
    iy = np.floor(pts[:, 1] / res).astype(np.int64)
    good = (ix >= 0) & (ix < n_cells) & (iy >= 0) & (iy < n_cells)

    occ = np.zeros((n_cells, n_cells), dtype=bool)
    occ[ix[good], iy[good]] = True

    # 4. seal everything outside the scan footprint. The scan has gaps (a
    #    doorway, a window, places the phone could not see) and without this
    #    the planner would happily route out through one of them.
    x0 = int(math.floor((lo[0] + offset[0]) / res))
    y0 = int(math.floor((lo[1] + offset[1]) / res))
    x1 = int(math.ceil((hi[0] + offset[0]) / res))
    y1 = int(math.ceil((hi[1] + offset[1]) / res))
    outside = np.ones_like(occ)
    outside[x0:x1 + 1, y0:y1 + 1] = False
    occ |= outside

    info = {
        "faces_total": int(len(faces)),
        "faces_in_band": int(keep.sum()),
        "band": band,
        "scan_extent_m": tuple((hi - lo).round(3)),
        "offset": tuple(np.round(offset, 4)),
        "room_cells": (x0, y0, x1, y1),
        "occupied_cells": int(occ.sum()),
        "free_cells": int((~occ).sum()),
        "free_area_m2": float((~occ).sum() * res * res),
    }
    return occ, offset, info


def free_mask(occ: np.ndarray, res: float = S.GRID_RES_M,
              clearance: float = S.FOOTPRINT_RADIUS_M) -> np.ndarray:
    """Cells where the robot CENTRE can legally sit, footprint inflated."""
    r_cells = clearance / res
    return ~from_planner(inflate(to_planner(occ), r_cells))


def sample_pairs(occ: np.ndarray,
                 n_pairs: int = 100,
                 res: float = S.GRID_RES_M,
                 min_dist_m: float = 1.5,
                 seed: int = 0,
                 clearance: float = S.FOOTPRINT_RADIUS_M + 0.05
                 ) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Start/goal pairs the REAL planner confirms are mutually reachable.

    Every pair is verified with the same wavefront the policy's planner uses,
    on the inflated map, so a failure in the evaluation is the policy's and
    never an impossible request.
    """
    rng = np.random.default_rng(seed)
    ok = free_mask(occ, res, clearance)
    cells = np.argwhere(ok)
    if len(cells) < 2:
        raise ValueError("no free cells with the requested clearance")

    blocked = to_planner(~ok)          # already inflated; plan on it directly
    pairs = []
    tries = 0
    while len(pairs) < n_pairs and tries < 60 * n_pairs:
        tries += 1
        gi = cells[rng.integers(len(cells))]
        si = cells[rng.integers(len(cells))]
        d = math.hypot(*(si - gi)) * res
        if d < min_dist_m:
            continue
        field = from_planner(wavefront(blocked, [(int(gi[0]), int(gi[1]))]))
        if not np.isfinite(field[si[0], si[1]]):
            continue                   # not mutually reachable, discard
        geo = float(field[si[0], si[1]]) * res
        pairs.append((((si[0] + 0.5) * res, (si[1] + 0.5) * res),
                      ((gi[0] + 0.5) * res, (gi[1] + 0.5) * res)))
        # keep the geodesic length alongside, it is the honest denominator
        pairs[-1] = pairs[-1] + (geo,)
    if len(pairs) < n_pairs:
        raise RuntimeError(f"only found {len(pairs)}/{n_pairs} reachable "
                           f"pairs in {tries} tries")
    return pairs


def summary(npz_path: str = ROOM_NPZ) -> str:
    occ, off, info = load_room(npz_path=npz_path)
    ok = free_mask(occ)
    return (
        f"held-out scanned room: {info['scan_extent_m'][0]:.2f} x "
        f"{info['scan_extent_m'][1]:.2f} m\n"
        f"  {info['faces_in_band']} of {info['faces_total']} triangles in the "
        f"{info['band'][0]}-{info['band'][1]} m band\n"
        f"  {info['free_area_m2']:.1f} m2 free, "
        f"{ok.sum() * S.GRID_RES_M ** 2:.1f} m2 drivable after footprint "
        f"inflation")


__all__ = ["load_room", "free_mask", "sample_pairs", "summary", "ROOM_NPZ"]


if __name__ == "__main__":
    print(summary())
