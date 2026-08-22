"""world_map.py - the persistent, whole-room map, in the dock frame.

`ray_extractor_v2.OccupancyGridV2` is an 8 m rolling window. That is exactly
right for the policy, which only ever reasons 3 m ahead, and exactly wrong for
a frontend: a window forgets the room the moment the tank leaves it, so there
is nothing to draw a god's eye view of and nothing to click on.

This is the other half. One fixed-lattice grid in the dock frame that only ever
accumulates, growable so a room is never silently clipped, and serialisable so
a room surveyed once can be reloaded and driven in forever.

    rolling grid   what the POLICY sees      8 m, forgets, 5 cm
    world map      what the OPERATOR sees    whole room, remembers, 5 cm

TWO CHANNELS, NOT ONE. Every cell is unknown, free or occupied, and the UI must
draw all three differently. "Never looked" rendered as "clear" is how an
operator ends up clicking a goal into a wall they have not seen yet.

CELL CODES

    0  UNKNOWN    never observed
    1  FREE       observed, no returns
    2  OCCUPIED   observed, enough returns to believe it

THE LATTICE IS SHARED, NOT REDERIVED. Cell (0, 0) starts at world (origin_x,
origin_y) and every cell is [ox + ix*res, ox + (ix+1)*res). `grid_spec()` hands
that lattice to `wavefront.GridSpec` and to the frontend, so the planner, the
renderer and the click handler all agree. CONTROL_API.md is explicit about why:
two implementations of the same arithmetic drift by half a cell and nobody
finds it for a week.

IMPORTED CLOUDS. `import_cloud()` folds a surveyed room in - a FAST-LIO `.pcd`,
a `.ply` export, a saved `.npy`. Returns inside the sensing band become
OCCUPIED. Nothing becomes FREE, because a bare cloud carries no sensor origins
and so cannot testify that anything was looked at and found empty. `seed_free()`
is what supplies that: a flood fill from a point known to be inside the room,
bounded by the occupied cells, which is precisely the claim the walls in the
cloud license.
"""

from __future__ import annotations

import math
import os
import re
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np

UNKNOWN = 0
FREE = 1
OCCUPIED = 2

DEFAULT_RES = 0.05          # m, matches the rolling grid so folding is exact
DEFAULT_EXTENT_M = 16.0     # starting square; it grows as needed
GROW_BLOCK_M = 4.0          # grow in whole blocks, not cell by cell
GROW_MARGIN_M = 1.0         # start growing this far before the edge
MAX_EXTENT_M = 80.0         # 1600 x 1600 cells; a runaway-pose backstop

# Hit score. The rolling grid uses the same shape: accumulate on a return,
# decay slowly, believe it above a threshold. A single stray return should not
# paint a permanent wall into a map the operator plans routes on.
HIT_INCREMENT = 1.0
HIT_MAX = 8.0
OCCUPIED_AT = 2.0
# Per fold, only where the cell was observed empty. Was 0.10, which made
# painting 10x stronger than clearing: a saturated cell (8.0) needed 60
# consecutive observed-empty folds, ~5 s of unbroken clean view at the ~12 Hz
# fold rate, to stop being a wall - and cells the tank could no longer see
# never cleared at all. That one-way ratchet is what turned every transient
# error (a passing person, one noisy frame near a close object) into
# permanent geometry. 0.50 clears a departed obstacle in ~1 s of observation
# while still needing 12+ consecutive see-throughs to erase a saturated wall,
# so one bad frame still cannot delete real geometry.
CLEAR_DECAY = 0.50

FILE_VERSION = 2


def _dilate4(a: np.ndarray) -> np.ndarray:
    """One step of 4-connected dilation. Used both to seal pinholes and to
    walk the flood fill outward, so the two can never disagree."""
    out = a.copy()
    out[1:, :] |= a[:-1, :]
    out[:-1, :] |= a[1:, :]
    out[:, 1:] |= a[:, :-1]
    out[:, :-1] |= a[:, 1:]
    return out


def rle_encode(cells: np.ndarray) -> bytes:
    """Run-length encode a (h, w) uint8 cell array for the wire.

    A room map is overwhelmingly long runs of one value, so this beats sending
    160 kB of raw cells by one to two orders of magnitude, needs no compression
    library at either end, and decodes in ten lines of JS.

    MODULE LEVEL, not a WorldMap method, because the OBSERVATION grid
    (ray_extractor_v2.OccupancyGridV2) now travels over the same channel in the
    same format: the console draws both maps, and the entire point of showing
    them together is that they legitimately disagree. One encoder, so the two
    layers cannot drift into two formats.

    Layout, little-endian, row-major from cell (0, 0):
        repeat: uint8 value, uint16 count      count is never 0
    """
    flat = np.asarray(cells, dtype=np.uint8).ravel()
    if flat.size == 0:
        return b""
    # Boundaries where the value changes.
    idx = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate(([0], idx))
    lengths = np.diff(np.concatenate((starts, [flat.size])))
    values = flat[starts]

    # uint16 counts: split any run longer than 65535.
    out = bytearray()
    for val, run in zip(values.tolist(), lengths.tolist()):
        while run > 0:
            chunk = min(run, 65535)
            out += struct.pack("<BH", val, chunk)
            run -= chunk
    return bytes(out)


class WorldMap:
    """A growable dock-frame occupancy map that remembers everything."""

    def __init__(self, res: float = DEFAULT_RES,
                 extent_m: float = DEFAULT_EXTENT_M,
                 origin_xy: Tuple[float, float] = (0.0, 0.0)):
        self.res = float(res)
        n = int(round(extent_m / self.res))
        n += n % 2
        # Lattice indices of cell (0, 0). Kept as ints so growth stays exact:
        # floats accumulate error and the lattice would creep.
        self._ox = int(math.floor(origin_xy[0] / self.res)) - n // 2
        self._oy = int(math.floor(origin_xy[1] / self.res)) - n // 2
        self.hits = np.zeros((n, n), dtype=np.float32)
        self.observed = np.zeros((n, n), dtype=bool)
        self.rev = 0

    # -- geometry -----------------------------------------------------------

    @property
    def n(self) -> Tuple[int, int]:
        """(height, width) in cells."""
        return self.hits.shape

    @property
    def origin(self) -> Tuple[float, float]:
        """World coordinate of the lower-left corner of cell (0, 0)."""
        return self._ox * self.res, self._oy * self.res

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor(x / self.res)) - self._ox,
                int(math.floor(y / self.res)) - self._oy)

    def cell_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        """Centre of the cell, which is what a click should resolve to."""
        return ((ix + self._ox + 0.5) * self.res,
                (iy + self._oy + 0.5) * self.res)

    def in_bounds(self, ix: int, iy: int) -> bool:
        h, w = self.hits.shape
        return 0 <= ix < w and 0 <= iy < h

    def grid_spec(self) -> Dict[str, Any]:
        """The lattice, for wavefront.GridSpec and for the frontend.

        `origin_x` is the CENTRE of cell 0, because that is what GridSpec means
        by origin. Mixing that up with the corner is the half-cell drift this
        method exists to prevent.
        """
        h, w = self.hits.shape
        ox, oy = self.origin
        return {"res": self.res,
                "origin_x": ox + 0.5 * self.res,
                "origin_y": oy + 0.5 * self.res,
                "width": w, "height": h}

    # -- growth -------------------------------------------------------------

    def ensure_contains(self, x: float, y: float,
                        margin_m: float = GROW_MARGIN_M) -> bool:
        """Grow so (x, y) sits at least `margin_m` inside. True if it grew."""
        h, w = self.hits.shape
        ix, iy = self.world_to_cell(x, y)
        m = int(math.ceil(margin_m / self.res))
        blk = max(1, int(round(GROW_BLOCK_M / self.res)))

        def need(lo_short: int) -> int:
            return int(math.ceil(lo_short / blk)) * blk if lo_short > 0 else 0

        pad_l = need(m - ix)
        pad_r = need(ix + m - (w - 1))
        pad_b = need(m - iy)
        pad_t = need(iy + m - (h - 1))
        if not (pad_l or pad_r or pad_b or pad_t):
            return False

        new_w, new_h = w + pad_l + pad_r, h + pad_b + pad_t
        if max(new_w, new_h) * self.res > MAX_EXTENT_M:
            # A diverged estimator reports poses hundreds of metres away
            # (HANDOFF: 9791 m). Refuse rather than allocate until the Jetson
            # runs out of memory. safety.py latches on the same event.
            raise MemoryError(
                f"world map would exceed {MAX_EXTENT_M} m; pose ({x:.1f}, "
                f"{y:.1f}) is implausible - check for FAST-LIO divergence")

        self.hits = np.pad(self.hits, ((pad_b, pad_t), (pad_l, pad_r)))
        self.observed = np.pad(self.observed, ((pad_b, pad_t), (pad_l, pad_r)),
                               constant_values=False)
        self._ox -= pad_l
        self._oy -= pad_b
        self.rev += 1
        return True

    # -- folding the rolling grid in ----------------------------------------

    def integrate_grid(self, grid, robot_xy=None) -> None:
        """Fold one rolling OccupancyGridV2 into the world map.

        Only cells the rolling grid has actually OBSERVED are touched, so the
        unobserved rear arc never overwrites something the tank mapped earlier
        from a better vantage point.
        """
        obs = np.asarray(grid.observed, dtype=bool)
        if not obs.any():
            return
        occ = np.asarray(grid.occupied_mask(), dtype=bool)
        gox, goy = grid.origin

        if robot_xy is not None:
            self.ensure_contains(float(robot_xy[0]), float(robot_xy[1]))
        # The window corners, so a grid that has slid off the map grows it.
        span = grid.n * grid.res
        for cx in (gox, gox + span):
            for cy in (goy, goy + span):
                self.ensure_contains(cx, cy, margin_m=0.0)

        # Index arithmetic instead of a per-cell loop: an 8 m window is 25.6k
        # cells and this runs at 2 Hz on a Jetson core.
        dx = int(round(gox / self.res)) - self._ox
        dy = int(round(goy / self.res)) - self._oy
        h, w = self.hits.shape
        gn = grid.n

        sx0, sy0 = max(0, -dx), max(0, -dy)
        sx1, sy1 = min(gn, w - dx), min(gn, h - dy)
        if sx1 <= sx0 or sy1 <= sy0:
            return
        dst = (slice(dy + sy0, dy + sy1), slice(dx + sx0, dx + sx1))
        src = (slice(sy0, sy1), slice(sx0, sx1))

        o = obs[src]
        c = occ[src]
        self.observed[dst] |= o
        np.add(self.hits[dst], np.where(c, HIT_INCREMENT, 0.0),
               out=self.hits[dst], where=o)
        # Observed and empty: decay towards free, so a chair that moved stops
        # being a wall. Slowly, because one bad frame must not erase geometry.
        np.subtract(self.hits[dst], CLEAR_DECAY, out=self.hits[dst],
                    where=o & ~c)
        np.clip(self.hits, 0.0, HIT_MAX, out=self.hits)
        self.rev += 1

    # -- reading ------------------------------------------------------------

    def occupied_mask(self) -> np.ndarray:
        return self.hits >= OCCUPIED_AT

    def unknown_mask(self) -> np.ndarray:
        return ~self.observed

    def codes(self) -> np.ndarray:
        """(h, w) uint8 of UNKNOWN / FREE / OCCUPIED. What the UI draws."""
        out = np.zeros(self.hits.shape, dtype=np.uint8)
        out[self.observed] = FREE
        out[self.occupied_mask()] = OCCUPIED
        return out

    def coverage(self) -> float:
        """Fraction of the allocated map that has been observed. A crude but
        honest 'how much of the room do I have' number for the UI."""
        return float(self.observed.mean())

    def is_free(self, x: float, y: float, radius_m: float = 0.0) -> bool:
        """Is a disc at (x, y) clear of OCCUPIED cells? Unknown counts as
        free here; `goto` decides separately whether it will plan through
        unknown, and that is a policy question, not a geometry one."""
        ix, iy = self.world_to_cell(x, y)
        if not self.in_bounds(ix, iy):
            return False
        r = int(math.ceil(radius_m / self.res))
        h, w = self.hits.shape
        x0, x1 = max(0, ix - r), min(w, ix + r + 1)
        y0, y1 = max(0, iy - r), min(h, iy + r + 1)
        return not bool(self.occupied_mask()[y0:y1, x0:x1].any())

    # -- seeding free space from a bare cloud -------------------------------

    def seed_free(self, x: float, y: float, max_cells: int = 4_000_000,
                  seal_cells: int = 1) -> int:
        """Flood fill FREE outward from (x, y), stopped by occupied cells.

        This is what turns an imported point cloud into a usable map. The cloud
        gives walls; the fill gives the interior those walls enclose, which is
        the only free-space claim a cloud without sensor origins can justify.

        Returns the number of cells newly marked observed. Zero means the seed
        was inside a wall or outside the map, and the caller should say so
        rather than leave the operator with an empty room.

        PINHOLES. A survey cloud does not lay its points out on the map's
        lattice, so a solid wall regularly rasterises with a one-cell hole in
        it - a point that lands a floating-point hair on the far side of a cell
        boundary leaves the cell beside it empty. A strict 4-connected fill
        walks straight through such a hole, escapes the building, and reports
        the entire map as free space. That is a silent, total failure: the
        operator sees a confident map that is wrong everywhere.

        So the fill runs against the occupancy DILATED by `seal_cells`, which
        closes any gap that thin, and the result is then dilated back by the
        same amount so the free region still reaches the wall face. Walls
        thicker than one cell are unaffected; genuine doorways, which are
        eighteen cells wide, are unaffected.
        """
        ix, iy = self.world_to_cell(x, y)
        if not self.in_bounds(ix, iy):
            return 0
        occ = self.occupied_mask()
        if occ[iy, ix]:
            return 0

        barrier = occ
        for _ in range(max(0, seal_cells)):
            barrier = _dilate4(barrier)
        if barrier[iy, ix]:
            # The seed sits within `seal_cells` of a wall. Fall back to the
            # strict barrier rather than refuse: a tank parked against a wall
            # is normal, and refusing to map from there would be baffling.
            barrier = occ

        h, w = self.hits.shape
        seen = np.zeros((h, w), dtype=bool)
        seen[iy, ix] = True
        # BFS on whole frontiers: numpy shifts beat a Python deque by a wide
        # margin at 640 x 640 and the code stays short.
        frontier = seen.copy()
        n_iter = 0
        limit = max_cells // max(1, w)
        while frontier.any() and n_iter < limit:
            nxt = _dilate4(frontier)
            nxt &= ~barrier
            nxt &= ~seen
            seen |= nxt
            frontier = nxt
            n_iter += 1

        for _ in range(max(0, seal_cells)):
            seen = _dilate4(seen)
        seen &= ~occ                  # never claim a wall cell as free
        newly = int((seen & ~self.observed).sum())
        self.observed |= seen
        self.rev += 1
        return newly

    # -- point clouds -------------------------------------------------------

    def import_cloud(self, points: np.ndarray, z_min: float, z_max: float,
                     min_points_per_cell: int = 1) -> int:
        """Fold an (N, 3) dock-frame cloud in. Returns cells marked occupied.

        `z_min` / `z_max` are heights above the FLOOR. A cloud saved by
        FAST-LIO is in the raw odom frame, so level it and drop the floor to
        z = 0 first - `sensor_geom.load_level_rotation` and `floor_plane.py`
        are what do that on the robot.
        """
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] < 3:
            raise ValueError(f"points must be (N, 3), got {p.shape}")
        band = p[(p[:, 2] >= z_min) & (p[:, 2] <= z_max)]
        if band.size == 0:
            return 0

        for fn in (np.min, np.max):
            self.ensure_contains(float(fn(band[:, 0])), float(fn(band[:, 1])),
                                 margin_m=0.5)

        h, w = self.hits.shape
        ix = np.floor(band[:, 0] / self.res).astype(np.int64) - self._ox
        iy = np.floor(band[:, 1] / self.res).astype(np.int64) - self._oy
        keep = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy = ix[keep], iy[keep]
        if ix.size == 0:
            return 0

        counts = np.bincount(iy * w + ix, minlength=h * w).reshape(h, w)
        hit = counts >= min_points_per_cell
        self.hits[hit] = HIT_MAX          # a survey is authoritative
        self.observed[hit] = True
        self.rev += 1
        return int(hit.sum())

    # -- persistence --------------------------------------------------------

    def save(self, path: str, geofence: Optional[Dict[str, Any]] = None,
             meta: Optional[Dict[str, Any]] = None) -> str:
        """Write a .npz. The geofence rides along, per CONTROL_API.md, so a
        reloaded room reloads its containment with it."""
        import json
        tmp = path + ".tmp"
        np.savez_compressed(
            tmp,
            version=np.array(FILE_VERSION),
            res=np.array(self.res),
            ox=np.array(self._ox), oy=np.array(self._oy),
            hits=self.hits.astype(np.float32),
            observed=self.observed,
            geofence=np.array(json.dumps(geofence or {"type": "none"})),
            meta=np.array(json.dumps(meta or {})))
        # np.savez appends .npz to a name without one; find what it wrote.
        written = tmp if os.path.exists(tmp) else tmp + ".npz"
        os.replace(written, path)          # atomic: no half-written map
        return path

    @staticmethod
    def load(path: str) -> Tuple["WorldMap", Dict[str, Any], Dict[str, Any]]:
        """(map, geofence_json, meta)."""
        import json
        with np.load(path, allow_pickle=False) as z:
            ver = int(z["version"])
            if ver > FILE_VERSION:
                raise ValueError(
                    f"{path} is format v{ver}; this build reads up to "
                    f"v{FILE_VERSION}")
            m = WorldMap(res=float(z["res"]), extent_m=1.0)
            m.hits = z["hits"].astype(np.float32)
            m.observed = z["observed"].astype(bool)
            m._ox = int(z["ox"])
            m._oy = int(z["oy"])
            gf = json.loads(str(z["geofence"])) if "geofence" in z else {"type": "none"}
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
        return m, gf, meta

    # -- transport ----------------------------------------------------------

    def encode_rle(self) -> bytes:
        """Run-length encode `codes()` for the wire. Format: `rle_encode`."""
        return rle_encode(self.codes())

    @staticmethod
    def decode_rle(blob: bytes, width: int, height: int) -> np.ndarray:
        """Inverse of `encode_rle`. Used by the tests, and it is the reference
        the JS decoder is checked against."""
        vals, runs = [], []
        for off in range(0, len(blob), 3):
            v, c = struct.unpack_from("<BH", blob, off)
            vals.append(v)
            runs.append(c)
        flat = np.repeat(np.array(vals, dtype=np.uint8),
                         np.array(runs, dtype=np.int64))
        if flat.size != width * height:
            raise ValueError(f"decoded {flat.size} cells, expected "
                             f"{width * height}")
        return flat.reshape(height, width)


# ---------------------------------------------------------------------------
# point cloud readers - stdlib plus numpy, no open3d on the Jetson
# ---------------------------------------------------------------------------

def read_cloud(path: str) -> np.ndarray:
    """Read an (N, 3) float64 cloud from .pcd, .ply, .npy, .npz or .xyz.

    FAST-LIO writes .pcd, Polycam exports .ply, and a numpy array is what a
    preprocessing script leaves behind, so all three are here. Anything else
    should be converted once, offline, rather than parsed on the robot.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return _as_xyz(np.load(path))
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for key in ("points", "xyz", "cloud", "verts", "vertices"):
                if key in z:
                    return _as_xyz(z[key])
            return _as_xyz(z[list(z.keys())[0]])
    if ext == ".pcd":
        return _read_pcd(path)
    if ext == ".ply":
        return _read_ply(path)
    if ext in (".xyz", ".txt", ".csv"):
        return _as_xyz(np.loadtxt(path, delimiter="," if ext == ".csv" else None))
    raise ValueError(f"unsupported cloud format {ext!r} ({path})")


def _as_xyz(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError(f"expected (N, >=3) points, got {a.shape}")
    return np.ascontiguousarray(a[:, :3])


_PCD_DTYPE = {("F", 4): "<f4", ("F", 8): "<f8",
              ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4",
              ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def _read_pcd(path: str) -> np.ndarray:
    """PCD 0.7, ascii or binary. binary_compressed is refused explicitly
    rather than silently producing garbage."""
    with open(path, "rb") as fh:
        header, fields, sizes, types, counts = {}, [], [], [], []
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"{path}: PCD header never ended")
            line = raw.decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            key, _, rest = line.partition(" ")
            key = key.upper()
            header[key] = rest
            if key == "FIELDS":
                fields = rest.split()
            elif key == "SIZE":
                sizes = [int(v) for v in rest.split()]
            elif key == "TYPE":
                types = rest.split()
            elif key == "COUNT":
                counts = [int(v) for v in rest.split()]
            elif key == "DATA":
                data_fmt = rest.strip().lower()
                break

        n = int(header.get("POINTS", header.get("WIDTH", "0")).split()[0])
        if not counts:
            counts = [1] * len(fields)
        if any(c != 1 for c in counts):
            raise ValueError(f"{path}: PCD COUNT > 1 is not supported")

        if data_fmt == "ascii":
            arr = np.loadtxt(fh, dtype=np.float64, ndmin=2)
            cols = {f: i for i, f in enumerate(fields)}
            return np.ascontiguousarray(
                arr[:, [cols["x"], cols["y"], cols["z"]]])
        if data_fmt != "binary":
            raise ValueError(
                f"{path}: PCD DATA {data_fmt!r} is not supported. Re-save as "
                "'binary' or 'ascii' (pcl_convert_pcd_ascii_binary)")

        dt = np.dtype([(f, _PCD_DTYPE[(t.upper(), s)])
                       for f, s, t in zip(fields, sizes, types)])
        buf = fh.read(n * dt.itemsize)
        rec = np.frombuffer(buf, dtype=dt, count=n)
        return np.ascontiguousarray(
            np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64))


_PLY_DTYPE = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
              "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
              "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
              "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}


def _read_ply(path: str) -> np.ndarray:
    """PLY ascii or binary_little_endian, vertex element only. Faces are read
    past and ignored: this is a cloud importer, not a mesh loader."""
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt = None
        elements = []          # (name, count, [(prop, type)])
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"{path}: PLY header never ended")
            line = raw.decode("ascii", "replace").strip()
            if line == "end_header":
                break
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                elements.append((tok[1], int(tok[2]), []))
            elif tok[0] == "property" and elements:
                # "property float x"                    -> name tok[2]
                # "property list uchar int vertex_index" -> name tok[4]
                if tok[1] == "list":
                    elements[-1][2].append(("__list__", (tok[2], tok[3]),
                                            tok[4]))
                else:
                    elements[-1][2].append((tok[2], tok[1], None))

        if fmt == "ascii":
            for name, count, props in elements:
                if name != "vertex":
                    for _ in range(count):
                        fh.readline()
                    continue
                cols = {p[0]: i for i, p in enumerate(props)}
                rows = np.array(
                    [[float(v) for v in fh.readline().split()]
                     for _ in range(count)], dtype=np.float64)
                return np.ascontiguousarray(
                    rows[:, [cols["x"], cols["y"], cols["z"]]])
            raise ValueError(f"{path}: PLY has no vertex element")

        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: PLY format {fmt!r} is not supported")

        for name, count, props in elements:
            if any(p[0] == "__list__" for p in props):
                if name == "vertex":
                    raise ValueError(f"{path}: list properties on vertices")
                break                      # faces: nothing after them is wanted
            dt = np.dtype([(p[0], "<" + _PLY_DTYPE[p[1]]) for p in props])
            buf = fh.read(count * dt.itemsize)
            if name != "vertex":
                continue
            rec = np.frombuffer(buf, dtype=dt, count=count)
            return np.ascontiguousarray(
                np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64))
        raise ValueError(f"{path}: PLY has no vertex element")


__all__ = ["WorldMap", "read_cloud", "UNKNOWN", "FREE", "OCCUPIED",
           "DEFAULT_RES", "OCCUPIED_AT", "HIT_MAX"]
