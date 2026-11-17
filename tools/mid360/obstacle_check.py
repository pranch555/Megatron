#!/usr/bin/env python3
"""obstacle_check.py - what the Mid-360 really sees of a board, a pole, a box and a person.

WHY THIS EXISTS (HANDOFF_MID360.md section 5 item 1, MID360_PLAN.md section 2 items 3-5).
The simulator's view of this sensor, sim/mid360_view.py, is a MODEL: it was made by placing
VIRTUAL objects in the beam directions of one parked capture
(tools/mid360/xc_make_view_table.py). No real board, pole or box has refereed it, and
mid360_capture.py's `report` has no reader for one. This is that reader, plus a replay of a
person walking past through the robot's own grid, because CLAUDE.md 48.4 (the floor fade)
was reproduced only with a synthetic scan.

Everything runs on the Jetson, from the repo:

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py plan
    /mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py report /mnt/ssd/mid360_captures/obstacles_2026-11-18/mid360_*_pole_r1.00_b+0_w0.04.npz
    /mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py walkpast /mnt/ssd/mid360_captures/obstacles_2026-11-18/mid360_*_walk.npz
    /mnt/ssd/tank_venv/bin/python tools/mid360/obstacle_check.py summary /mnt/ssd/mid360_captures/obstacles_2026-11-18

`plan` prints the placement list and every command with the session folder filled in (the
examples above use the folder it makes on 2026-11-18). The captures themselves come from
`mid360_capture.py record`, which keeps every packet verbatim; this tool only reads them,
through mid360_capture.decode, so there is one decoder.

THE FILE NAME SAYS WHAT IS IN THE CAPTURE. `record --tag` appends the tag to the file name,
and `plan` writes tags this tool parses back:

    board_r1.00_b+0_w0.60_h0.60     board, near face 1.00 m from the LiDAR, bearing 0,
                                    0.60 m wide, 0.60 m tall
    pole_r1.00_b+30_w0.04           pole 4 cm wide, near face 1.00 m, 30 deg LEFT
    box_r0.25_b-90_w0.15_h0.15_d0.15  box, near face 0.25 m, 90 deg RIGHT
    empty                           nothing placed: the room, for comparison
    walk                            a person walks past, for `walkpast`

`--object/--range/--bearing/--width/--height/--depth` on `report` override the tag.

FRAMES, and why each choice matches the table it is compared against.

  SENSOR  the packets' own x, y, z.
  LEVEL   the sensor frame turned so gravity points straight down, KEEPING THE SENSOR'S +x AS
          FORWARD: sensor_geom.level_rotation_from_up, the construction the robot and
          xc_make_view_table.py both use. "Up" is the mean accelerometer reading of the
          capture's own IMU packets (at rest an accelerometer reads the reaction to gravity,
          which points up). With no IMU packets, tank_level_calib_mid360.json, and it says so.
  FLOOR   the level frame turned by the small angle between gravity and the floor plane that
          mid360_capture.fit_floor finds in the capture, so z is HEIGHT ABOVE THE FLOOR and
          the LiDAR sits at (0, 0, h). The table measured its h the same way, from the floor
          in its own capture (0.259 m).
  NOSE    bearing = level azimuth - NOSE_DEG, with NOSE_DEG from tank_yaw_align_mid360.json
          (-2.0 deg), which is xc_make_view_table.py's NOSE_DEG. Positive bearing is LEFT.
  RANGE   HORIZONTAL distance from the point under the LiDAR's optical centre, because
          xc_make_view_table.py puts its virtual cell at horizontal range r (it tests the beam
          height h + r tan(e)). The tape is held level, LiDAR centre to the object's NEAR face.

WHAT "HIT" MEANS, exactly as the table means it. A scan is a 100 ms frame of the points' own
sensor timestamps, floor(t / 0.1 s) (the table's frames; the Mid-360 runs 10 Hz). A 5 cm wide
vertical cell of an object is HIT in a scan when at least one return lies on it at a height
inside the sensing band, ray_extractor.BAND_Z_MIN 0.05 to BAND_Z_MAX 0.505 m above the floor
(the table's Z_MIN and Z_MAX). Returns on the AMR itself, within 0.30 m and more than 140 deg
off the nose, are dropped first, the table's own mask.

THREE NUMBERS PER OBJECT, so a disagreement can be placed:
  measured   the object's own returns, per scan.
  reach      how often a beam's DIRECTION crosses the object's cell in band, direction only,
             the table's own method. From the empty-room capture when there is one, else from
             this capture. Beams that return nothing carry no direction, so a dark object
             lowers the reach read from its own capture; the empty-room capture does not have
             that problem, which is why it is the first step of the plan.
  table      sim/mid360_view.HIT_PROB at the object's bearing and range (bilinear), times
             THIN_RATIO for a pole thinner than 5 cm.
  measured against reach is how much of what the beams crossed came back (the surface);
  reach against table is the scan pattern and lean of this session against the table's.

IT REFUSES rather than guessing (status NOT_JUDGED, NOT_FOUND or NOT_SEEN, no hit number):
  - under MIN_SCANS scans, or no floor plane, or no IMU and no calibration file
  - fewer than MIN_PRESENT_POINTS returns above the floor in MIN_PRESENT_SCANS scans where
    the object should be. If beams do cross that spot in band (reach >= REACH_MIN) that is
    NOT_FOUND: either nothing is there or it does not reflect. If they do not, NOT_SEEN: no
    beam goes there, which is itself the near-field and horizon finding, but the capture
    cannot prove the object was there.
  - the empty-room capture already has returns where the object stands, or the returns near
    the placed spot are mostly something else (CLEAN_FRAC).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mid360_capture as M                              # noqa: E402
import ray_extractor as RX1                             # noqa: E402
import ray_extractor_v2 as RX                           # noqa: E402
import sensor_geom as SG                                # noqa: E402
from floor_plane import FloorPlane                      # noqa: E402
from sensor_fan import SENSOR_DEAD_ZONE_M, SENSOR_FORWARD_OFFSET_M  # noqa: E402
from sim import mid360_view as MV                       # noqa: E402
from sim import tank_spec_sim as S                      # noqa: E402
from world_map import OCCUPIED_AT as WORLD_OCC, WorldMap  # noqa: E402

# ---------------------------------------------------------------- constants

SCAN_NS = 100_000_000            # one scan, 100 ms: the table's frame and S.CLOUD_HZ 10
CELL_M = 0.05                    # the table's cell width and the grid's RESOLUTION
BAND_LO = RX1.BAND_Z_MIN         # 0.05 m, the robot's band floor (xc_make_view_table Z_MIN)
BAND_HI = RX1.BAND_Z_MAX         # 0.505 m, the robot's band lid (xc_make_view_table Z_MAX)
# Returns this high above the fitted floor are the object, not the floor: the parked floor
# residual on this sensor is 4.9 mm std (HANDOFF_MID360 5.3, "floor residual 4.9 mm"), so
# 0.03 m is about 6 sigma. Used only to say an object is THERE, never as the band.
PRESENT_Z_M = 0.03
# 100 scans, 10 s. The 95% Wilson interval on a hit chance of 0.5 from 100 scans is
# +-0.10, the same as AGREE_TOL; with fewer scans the interval alone is wider than anything
# the comparison can decide. The plan records 20 s (200 scans, +-0.07).
MIN_SCANS = 100
MIN_PRESENT_POINTS = 20          # fewer returns than this is too little to say it is there
MIN_PRESENT_SCANS = 5            # and they must come from at least this many scans
REACH_MIN = 0.05                 # beams cross the spot in band in fewer than 1 scan in 20
AGREE_TOL = 0.10                 # agreement: |measured - table| within max(this, the CI)
# Of the returns above the floor near the placed spot, at least this share must lie on the
# object, or the spot is cluttered and the found position cannot be trusted.
CLEAN_FRAC = 0.80
RANGE_MIN_POINTS = 100           # returns on the board face before a range is printed
FACE_TOL_M = 0.05                # a board return is "on the face" within this of the fit
SELF_R3_M, SELF_BEARING_DEG = 0.30, 140.0   # xc_make_view_table.py's own self-hit mask

# THE AMR'S OWN FOOTPRINT, never counted as an object. Tape (MID360_PLAN 8.9): chassis 11.5 x
# 8 in (S.LENGTH_M 0.2921, S.WIDTH_M 0.2032), LiDAR 0.080 m ahead of the chassis centre
# (S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M). So, from the LiDAR, the front face is
# 0.2921 / 2 - 0.080 = 0.066 m ahead and each side 0.2032 / 2 = 0.102 m out.
AMR_FRONT_M = 0.5 * S.LENGTH_M - S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M
AMR_REAR_M = -0.5 * S.LENGTH_M - S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M
AMR_HALF_W = 0.5 * S.WIDTH_M
AMR_MARGIN_M = 0.01

# The sim may only paint a NEW hit from NEAR_HIT_M of the LiDAR and from SELF_RADIUS of the
# turning point. MIRROR of sim/sim_grid.NEAR_HIT_M, not imported because sim_grid needs
# torch and the Jetson's tank_venv runs this; tests/test_obstacle_check.py pins it equal.
SIM_NEAR_HIT_M = 0.12

CAPTURE_DIR = M.CAPTURE_DIR      # /mnt/ssd/mid360_captures
JETSON_PY = "/mnt/ssd/tank_venv/bin/python"
REPO = "/mnt/ssd/Megatron"
ME = "tools/mid360/obstacle_check.py"

OBJECTS = ("board", "pole", "box")
TAG_RE = re.compile(
    r"_(?P<obj>board|pole|box|empty|walk)"
    r"(?:_r(?P<r>\d+(?:\.\d+)?))?(?:_b(?P<b>[+-]?\d+(?:\.\d+)?))?"
    r"(?:_w(?P<w>\d+(?:\.\d+)?))?(?:_h(?P<h>\d+(?:\.\d+)?))?(?:_d(?P<d>\d+(?:\.\d+)?))?"
    r"(?:\.npz)?$")
DEFAULT_SIZE = {"board": {"width": 0.60, "height": 0.60, "depth": 0.02},
                "pole": {"width": 0.04, "height": 1.00, "depth": 0.04},
                "box": {"width": 0.15, "height": 0.15, "depth": 0.15}}


class Refuse(Exception):
    """A capture this tool will not put a number on, with the reason in plain words."""


# ---------------------------------------------------------------- small helpers

def wrap_deg(a):
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def wilson(p, n, z=1.96):
    """95% Wilson interval for a fraction p seen over n independent scans."""
    if n <= 0:
        return 0.0, 1.0
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / den
    return max(0.0, c - hw), min(1.0, c + hw)


def table_hit(bearing_deg, range_m):
    """sim/mid360_view.HIT_PROB at (|bearing|, horizontal range), bilinear, and whether the
    range had to be clamped to the table's 0.1 to 3.5 m. Left and right are one row, as the
    table averaged them."""
    b = float(abs(wrap_deg(bearing_deg)))
    r = float(range_m)
    rs = np.asarray(MV.RANGES_M, dtype=np.float64)
    clamped = r < rs[0] or r > rs[-1]
    tab = np.asarray(MV.HIT_PROB, dtype=np.float64)
    col = np.array([np.interp(b, MV.BEARINGS_DEG, tab[:, j]) for j in range(tab.shape[1])])
    return float(np.interp(r, rs, col)), bool(clamped)


def thin_ratio(width_m):
    """How much less often a pole of this width is hit than the table's 5 cm cell.
    THIN_RATIO is the table's 3 cm figure; 5 cm is the cell itself (1.0); linear between,
    clamped outside. The table measured only those two widths."""
    w = float(width_m)
    if w <= 0.03:
        return float(MV.THIN_RATIO)
    if w >= 0.05:
        return 1.0
    return float(MV.THIN_RATIO + (1.0 - MV.THIN_RATIO) * (w - 0.03) / 0.02)


def parse_tag(path):
    """{object, range, bearing, width, height, depth} from the file name, or None."""
    m = TAG_RE.search(os.path.basename(path))
    if not m:
        return None
    g = m.groupdict()
    out = {"object": g["obj"]}
    for k, key in (("r", "range"), ("b", "bearing"), ("w", "width"), ("h", "height"),
                   ("d", "depth")):
        if g[k] is not None:
            out[key] = float(g[k])
    return out


def make_tag(obj, r=None, b=None, w=None, h=None, d=None):
    """The inverse of parse_tag, for `plan`."""
    if obj in ("empty", "walk"):
        return obj
    t = f"{obj}_r{r:.2f}_b{int(round(b)):+d}_w{w:.2f}"
    if obj in ("board", "box"):
        t += f"_h{h:.2f}"
    if obj == "box":
        t += f"_d{d:.2f}"
    return t


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ---------------------------------------------------------------- loading a capture

_NOSE = []


def nose_deg():
    """tank_yaw_align_mid360.json's nose, in degrees, read once (the loader prints a line)."""
    if not _NOSE:
        _NOSE.append(float(np.degrees(SG.load_yaw_offset(sensor="mid360"))))
    return _NOSE[0]


class Capture:
    """One capture in the FLOOR frame turned to the NOSE (see the module docstring).

    x, y   horizontal, metres from the LiDAR, x along the nose, y to the left
    z      height above the fitted floor; the LiDAR is at height h
    frame  the 100 ms scan each point belongs to; partial scans at the ends are dropped
    """

    def __init__(self, path, keep_level=False):
        self.path = path
        self.name = os.path.basename(path)
        cap = np.load(path)
        self.meta = (json.loads(bytes(cap["meta_json"]).decode())
                     if "meta_json" in cap.files else {})
        dec = M.decode(cap)
        P, I = dec["pts"], dec["imu"]
        if P is None:
            raise Refuse("no point packets in this capture")
        xyz = M.xyz_of(P)
        r3 = np.linalg.norm(xyz, axis=1)
        ok = r3 > 1e-6
        xyz, r3, t_ns = xyz[ok], r3[ok], P["t_ns"][ok].astype(np.int64)
        if not len(xyz):
            raise Refuse("every point in this capture is a no-return")

        if I is not None and len(I["rec"]) >= 50:
            rec = I["rec"]
            up = np.stack([rec["ax"], rec["ay"], rec["az"]], 1).astype(np.float64).mean(0)
            R = SG.level_rotation_from_up(up)
            self.level_src = f"the capture's own IMU ({len(rec)} samples)"
        else:
            try:
                R = SG.load_level_rotation(sensor="mid360")
            except Exception as exc:                        # noqa: BLE001
                raise Refuse(f"no IMU packets and no level calibration: {exc}") from None
            self.level_src = "tank_level_calib_mid360.json (no IMU packets in the capture)"
        pl = xyz @ R.T

        # The floor: mid360_capture's own plane fit, on at most 300k points, which is
        # plenty for a plane and keeps its 300 RANSAC rounds quick on the Jetson.
        rng = np.random.default_rng(0)
        sub = pl if len(pl) <= 300_000 else pl[rng.choice(len(pl), 300_000, replace=False)]
        fl = M.fit_floor(sub, rng)
        if fl is None:
            raise Refuse("no floor plane found: too little floor in view")
        n, self.h = fl["normal"], float(fl["height_m"])
        self.floor_tilt_deg = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
        Rf = M.level_rotation(n)
        p = pl @ Rf.T
        p[:, 2] += self.h                                  # n . p + h is height above floor

        self.nose_deg = nose_deg()
        a = math.radians(-self.nose_deg)                   # turn the nose onto +x
        ca, sa = math.cos(a), math.sin(a)
        x = ca * p[:, 0] - sa * p[:, 1]
        y = sa * p[:, 0] + ca * p[:, 1]
        bearing = np.degrees(np.arctan2(y, x))
        keep = ~((r3 < SELF_R3_M) & (np.abs(bearing) > SELF_BEARING_DEG))

        t0 = int(t_ns.min())
        frame = (t_ns - t0) // SCAN_NS
        counts = np.bincount(frame)
        med = float(np.median(counts[counts > 0]))
        good = counts >= 0.5 * med
        keep &= good[frame]
        self.n_scans = int(good.sum())
        self.duration_s = self.n_scans * SCAN_NS / 1e9
        self.pts_per_scan = med
        # float32 from here: a 40 s capture is about 8 million points and the Jetson shares
        # its memory with everything else; float32 is 0.5 um at 10 m, far under the 1 mm the
        # packets carry
        f4 = np.float32
        self.x, self.y, self.z = x[keep].astype(f4), y[keep].astype(f4), p[keep, 2].astype(f4)
        self.r2 = np.hypot(self.x, self.y)
        self.bearing = bearing[keep].astype(f4)
        self.frame = frame[keep]
        if keep_level:
            # the LEVEL frame turned to the nose, sensor at the origin: what the robot hands
            # its own floor fit (control_node_v2._cb rotates by R, then fits the floor)
            pn = pl[keep]
            self.level = np.stack([ca * pn[:, 0] - sa * pn[:, 1],
                                   sa * pn[:, 0] + ca * pn[:, 1], pn[:, 2]], 1).astype(f4)

    def scan_fraction(self, mask):
        if self.n_scans == 0:
            return 0.0
        return len(np.unique(self.frame[mask])) / self.n_scans

    def n_scans_with(self, mask):
        return int(len(np.unique(self.frame[mask])))

    def obj(self, B):
        """(u, v): along the bearing and to its left, from the LiDAR."""
        b = math.radians(B)
        return (self.x * math.cos(b) + self.y * math.sin(b),
                -self.x * math.sin(b) + self.y * math.cos(b))

    def on_amr(self):
        m = AMR_MARGIN_M
        return ((self.x >= AMR_REAR_M - m) & (self.x <= AMR_FRONT_M + m)
                & (np.abs(self.y) <= AMR_HALF_W + m))

    def band(self, top=BAND_HI):
        return (self.z >= BAND_LO) & (self.z <= min(top, BAND_HI))


# ---------------------------------------------------------------- the object's geometry

def find_object(c, obj, R, B, W, H, D):
    """Where the object really is, from the returns above the floor near the placed spot.
    Returns a region dict and the presence evidence. The tape position is used when nothing
    is found, so `reach` can still be measured where it should have been."""
    u, v = c.obj(B)
    amr = c.on_amr()
    if obj == "board":
        win = (u > R - 0.25) & (u < R + 0.25) & (np.abs(v) < 0.5 * W + 0.15)
        ztop = H + 0.10
    elif obj == "pole":
        win = (u > R - 0.20) & (u < R + W + 0.20) & (np.abs(v) < 0.20)
        ztop = 2.0
    else:
        win = (u > R - 0.10) & (u < R + D + 0.15) & (np.abs(v) < 0.5 * W + 0.15)
        ztop = H + 0.10
    pres = win & ~amr & (c.z >= PRESENT_Z_M) & (c.z <= ztop)
    n_pts, n_sc = int(pres.sum()), c.n_scans_with(pres)
    found = n_pts >= MIN_PRESENT_POINTS and n_sc >= MIN_PRESENT_SCANS
    reg = {"object": obj, "B": B, "W": W, "H": H, "D": D, "found": found}
    if obj == "board":
        a, b = R, 0.0
        vc = 0.0
        if found:
            uu, vv = u[pres], v[pres]
            lo, hi = np.percentile(vv, [2, 98])
            vc = float(np.clip(0.5 * (lo + hi), -0.15, 0.15))
            a, b = _fit_face(uu, vv)
        ncols = max(1, int((W - 0.02) // CELL_M))
        reg.update(a=float(a), b=float(b), vc=vc, v0=vc - 0.5 * ncols * CELL_M, ncols=ncols)
    else:
        uf, vc = R, 0.0
        if found:
            vc = float(np.median(v[pres]))
            uf = float(np.percentile(u[pres], 5))
        reg.update(uf=uf, vc=vc)
    on_obj = region_mask(c, reg, band_only=False) & pres if found else pres[:0]
    clean = float(on_obj.sum() / max(n_pts, 1)) if found else None
    return reg, {"points": n_pts, "scans": n_sc, "clean_frac": clean}


def _fit_face(u, v):
    """u = a + b v through the board's returns, twice, dropping outliers the second time.
    a is the face's distance along the bearing line, which is what the tape measured."""
    if np.ptp(v) < 0.10 or len(u) < 10:
        return float(np.median(u)), 0.0
    keep = np.ones(len(u), bool)
    a, b = float(np.median(u)), 0.0
    for _ in range(3):
        A = np.stack([np.ones(keep.sum()), v[keep]], 1)
        (a, b), *_ = np.linalg.lstsq(A, u[keep], rcond=None)
        res = u - (a + b * v)
        mad = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        keep = np.abs(res) <= max(3.0 * mad, 0.01)
    return float(a), float(b)


def region_mask(c, reg, band_only=True):
    """Returns ON the object (in the band, unless band_only is False: then any height above
    the floor's noise, for presence and clutter)."""
    u, v = c.obj(reg["B"])
    amr = c.on_amr()
    zlo = BAND_LO if band_only else PRESENT_Z_M
    obj = reg["object"]
    if obj == "board":
        top = reg["H"]
        z_ok = (c.z >= zlo) & (c.z <= (min(top, BAND_HI) if band_only else top + 0.10))
        if band_only:       # the whole 5 cm columns, which is what is scored
            v_ok = (v >= reg["v0"]) & (v < reg["v0"] + reg["ncols"] * CELL_M)
        else:               # the whole board, edges included, for presence and clutter
            v_ok = np.abs(v - reg["vc"]) <= 0.5 * reg["W"] + 0.02
        on = (np.abs(u - (reg["a"] + reg["b"] * v)) < FACE_TOL_M) & v_ok
    elif obj == "pole":
        z_ok = (c.z >= zlo) & (c.z <= (BAND_HI if band_only else 2.0))
        on = (np.abs(v - reg["vc"]) <= 0.5 * reg["W"] + 0.02) \
            & (u >= reg["uf"] - 0.03) & (u <= reg["uf"] + reg["W"] + 0.03)
    else:
        top = reg["H"] + 0.03
        z_ok = (c.z >= zlo) & (c.z <= (min(top, BAND_HI) if band_only else reg["H"] + 0.10))
        on = (np.abs(v - reg["vc"]) <= 0.5 * reg["W"] + 0.03) \
            & (u >= reg["uf"] - 0.03) & (u <= reg["uf"] + reg["D"] + 0.03)
    return on & z_ok & ~amr


def board_columns(c, reg, mask):
    """Per 5 cm column, the share of scans with a return in `mask` (board returns only)."""
    u, v = c.obj(reg["B"])
    col = np.floor((v[mask] - reg["v0"]) / CELL_M).astype(np.int64)
    ok = (col >= 0) & (col < reg["ncols"])
    key = np.unique(c.frame[mask][ok] * reg["ncols"] + col[ok])
    return np.bincount(key % reg["ncols"], minlength=reg["ncols"]) / max(c.n_scans, 1)


def reach(c, reg):
    """How often a beam's DIRECTION crosses the object's cell inside the band, per scan:
    the table's own method (direction only), applied to this capture's beams. Returns a
    fraction, or a per-column array for the board."""
    B = reg["B"]
    u, v = c.obj(B)
    phi = np.arctan2(v, u)
    tan_e = (c.z - c.h) / np.maximum(c.r2, 1e-6)
    obj = reg["object"]
    if obj == "board":
        a, b = reg["a"], reg["b"]
        den = np.cos(phi) - b * np.sin(phi)
        sel = den > 0.2
        t = np.where(sel, a / np.where(sel, den, 1.0), -1.0)
        vh = t * np.sin(phi)
        zh = c.h + t * tan_e
        col = np.floor((vh - reg["v0"]) / CELL_M).astype(np.int64)
        m = sel & (t > 0) & (col >= 0) & (col < reg["ncols"]) \
            & (zh >= BAND_LO) & (zh <= min(reg["H"], BAND_HI))
        key = np.unique(c.frame[m] * reg["ncols"] + col[m])
        return np.bincount(key % reg["ncols"], minlength=reg["ncols"]) / max(c.n_scans, 1)
    if obj == "pole":
        uc, vc = reg["uf"] + 0.5 * reg["W"], reg["vc"]
        rc, bc = math.hypot(uc, vc), math.atan2(vc, uc)
        half = math.atan2(0.5 * reg["W"], rc)
        d = np.abs((phi - bc + math.pi) % (2 * math.pi) - math.pi)
        zh = c.h + rc * tan_e
        m = (d < half) & (zh >= BAND_LO) & (zh <= BAND_HI)
        return c.scan_fraction(m)
    # box: the beam as a ray from (0, 0, h), slab test against the box volume in band
    lo = np.array([reg["uf"], reg["vc"] - 0.5 * reg["W"], BAND_LO])
    hi = np.array([reg["uf"] + reg["D"], reg["vc"] + 0.5 * reg["W"], min(reg["H"], BAND_HI)])
    if hi[2] <= lo[2]:
        return 0.0
    pre = np.abs(phi) < math.radians(80)
    dirs = np.stack([np.cos(phi[pre]), np.sin(phi[pre]), tan_e[pre]], 1)
    hit = slab_hits(dirs, np.array([0.0, 0.0, c.h]), lo, hi)
    m = np.zeros(len(c.x), bool)
    m[np.flatnonzero(pre)[hit]] = True
    return c.scan_fraction(m)


def slab_hits(dirs, org, lo, hi):
    """Which rays org + t * dirs (t > 0) pass through the box [lo, hi]. The standard slab
    test; a ray parallel to a pair of faces passes only if it starts between them."""
    tmin = np.full(len(dirs), -np.inf)
    tmax = np.full(len(dirs), np.inf)
    for k in range(3):
        dk = dirs[:, k]
        nz = dk != 0.0
        safe = np.where(nz, dk, 1.0)
        t1 = (lo[k] - org[k]) / safe
        t2 = (hi[k] - org[k]) / safe
        inside = lo[k] <= org[k] <= hi[k]
        a = np.where(nz, np.minimum(t1, t2), -np.inf if inside else np.inf)
        b = np.where(nz, np.maximum(t1, t2), np.inf if inside else -np.inf)
        tmin = np.maximum(tmin, a)
        tmax = np.minimum(tmax, b)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0.0)


# ---------------------------------------------------------------- report

def resolve_args(path, a):
    """The object description: the file's tag, overridden by explicit flags."""
    t = parse_tag(path) or {}
    obj = a.object or t.get("object")
    if obj in ("empty", "walk"):
        raise Refuse(f"this is the '{obj}' capture: "
                     + ("report uses it as the empty-room baseline for the others"
                        if obj == "empty" else "read it with `walkpast`"))
    if obj not in OBJECTS:
        raise Refuse("cannot tell what this capture holds: no board/pole/box tag in the file "
                     "name and no --object")
    rng_m = a.range if a.range is not None else t.get("range")
    brg = a.bearing if a.bearing is not None else t.get("bearing")
    if rng_m is None or brg is None:
        raise Refuse("the range and bearing are not in the file name; pass --range and --bearing")
    d = DEFAULT_SIZE[obj]
    W = a.width if a.width is not None else t.get("width", d["width"])
    H = a.height if a.height is not None else t.get("height", d["height"])
    D = a.depth if a.depth is not None else t.get("depth", d["depth"])
    return obj, float(rng_m), float(brg), float(W), float(H), float(D)


def find_empty(path, choice):
    """The empty-room baseline: an explicit path, `none`, or `auto` (the newest *_empty.npz
    in the same folder)."""
    if choice == "none":
        return None
    if choice != "auto":
        return choice
    folder = os.path.dirname(os.path.abspath(path))
    cands = [p for p in glob.glob(os.path.join(folder, "*_empty.npz"))
             if os.path.abspath(p) != os.path.abspath(path)]
    return max(cands, key=os.path.getmtime) if cands else None


def analyse(c, obj, R, B, W, H, D, base=None):
    """The whole measurement for one capture, as a dict. `base` is the empty-room Capture."""
    out = {"capture": c.name, "object": obj, "tape_range_m": R, "bearing_deg": B,
           "width_m": W, "height_m": H, "depth_m": D, "scans": c.n_scans,
           "seconds": c.duration_s, "returns_per_scan": c.pts_per_scan,
           "lidar_height_m": c.h, "table_lidar_height_m": MV.LIDAR_HEIGHT_M,
           "floor_vs_gravity_deg": c.floor_tilt_deg, "levelled_by": c.level_src,
           "nose_deg": c.nose_deg, "notes": []}
    notes = out["notes"]
    if obj != "pole" and H < BAND_HI:
        notes.append(f"the {obj} is {H:.2f} m tall, under the band lid {BAND_HI:.3f} m: the "
                     "table is for a cell filling the whole band, so it can only overstate here")
    if c.n_scans < MIN_SCANS:
        out.update(status="NOT_JUDGED",
                   reason=f"only {c.n_scans} scans ({c.duration_s:.1f} s); at least "
                          f"{MIN_SCANS} are needed for a hit chance to mean anything")
        return out
    reg, pres = find_object(c, obj, R, B, W, H, D)
    out["presence"] = pres
    out["region"] = {k: v for k, v in reg.items() if k not in ("object",)}

    # where it was found, against the tape
    if reg["found"]:
        if obj == "board":
            fu, fv = reg["a"] + reg["b"] * reg["vc"], reg["vc"]
        else:
            fu, fv = reg["uf"], reg["vc"]
        out["found_at"] = {"along_m": fu, "left_m": fv,
                           "bearing_deg": B + math.degrees(math.atan2(fv, max(fu, 1e-6)))}
        if abs(fv) > 0.10 or abs(fu - R) > 0.10:
            notes.append(f"found {fu - R:+.2f} m along and {fv:+.2f} m to the left of where the "
                         "tape put it; measured where it really is")

    # the empty room, if there is one
    rch_src = "this capture"
    if base is not None:
        b_on = region_mask(base, reg, band_only=True)
        b_pres = region_mask(base, reg, band_only=False)
        out["empty_room"] = {"capture": base.name, "band_scan_frac": base.scan_fraction(b_on),
                             "points": int(b_pres.sum()), "lidar_height_m": base.h}
        if abs(base.h - c.h) > 0.01:
            notes.append(f"the LiDAR sat {c.h:.3f} m up here and {base.h:.3f} m in the empty-room "
                         "capture: the AMR was moved or leant differently between them")
        if out["empty_room"]["band_scan_frac"] >= REACH_MIN \
                or out["empty_room"]["points"] >= MIN_PRESENT_POINTS:
            out.update(status="NOT_JUDGED",
                       reason="the empty-room capture already has returns where the object "
                              f"stands ({out['empty_room']['points']} points, in band in "
                              f"{100 * out['empty_room']['band_scan_frac']:.0f}% of scans): "
                              "something else is there, so nothing here is the object's alone")
            return out
        rch_src = "the empty-room capture"
    else:
        notes.append("no empty-room capture to check the spot against; `reach` is read from "
                     "this capture, where a dark object lowers it")

    own_reach = reach(c, reg)
    base_reach = reach(base, reg) if base is not None else None
    rch = base_reach if base is not None else own_reach

    # the table
    if obj == "board":
        mids = reg["v0"] + (np.arange(reg["ncols"]) + 0.5) * CELL_M
        us = reg["a"] + reg["b"] * mids
        cols = []
        for vm, um in zip(mids, us):
            tb, cl = table_hit(B + math.degrees(math.atan2(vm, um)), math.hypot(um, vm))
            cols.append({"bearing_deg": B + math.degrees(math.atan2(vm, um)),
                         "range_m": math.hypot(um, vm), "table": tb, "clamped": cl})
        table = float(np.mean([cc["table"] for cc in cols]))
        clamped = any(cc["clamped"] for cc in cols)
        rch_mean = float(np.mean(rch))
    else:
        if obj == "pole":
            uc, vc = reg["uf"] + 0.5 * W, reg["vc"]
        else:
            uc, vc = reg["uf"], reg["vc"]
        tb_b, tb_r = B + math.degrees(math.atan2(vc, uc)), math.hypot(uc, vc)
        table5, clamped = table_hit(tb_b, tb_r)
        out["table_at"] = {"bearing_deg": tb_b, "range_m": tb_r}
        out["table_5cm"] = table5
        table = table5 * thin_ratio(W) if obj == "pole" else table5
        rch_mean = float(rch)
        if obj == "pole":
            out["thin_ratio_used"] = thin_ratio(W)
            out["sim_trains"] = table5 * float(S.THIN_HIT_PROB)
    if clamped:
        notes.append("outside the table's 0.1 to 3.5 m; the edge value is used")
    out["table"] = table
    out["reach"] = rch_mean
    out["reach_from"] = rch_src
    out["reach_this_capture"] = float(np.mean(own_reach))

    if obj == "box":
        # what the sim would do at this spot: no new hit inside NEAR_HIT_M of the LiDAR or
        # SELF_RADIUS of the turning point (the robot's paint gate too)
        ut, vt = reg["uf"], reg["vc"]
        x_t = ut * math.cos(math.radians(B)) - vt * math.sin(math.radians(B))
        y_t = ut * math.sin(math.radians(B)) + vt * math.cos(math.radians(B))
        from_turn = math.hypot(x_t + SENSOR_FORWARD_OFFSET_M, y_t)
        can = math.hypot(ut, vt) >= SIM_NEAR_HIT_M and from_turn >= RX1.SELF_RADIUS
        out["sim_can_paint_here"] = bool(can)
        out["near_face_from_turning_point_m"] = from_turn
        out["sim_chance"] = table if can else 0.0

    if not reg["found"]:
        if rch_mean >= REACH_MIN:
            out.update(status="NOT_FOUND",
                       reason=f"beams cross this spot in band in {100 * rch_mean:.0f}% of scans "
                              f"({rch_src}) but only {pres['points']} returns in "
                              f"{pres['scans']} scans came back from it: either nothing stands "
                              "there or it does not reflect. No hit chance is given.")
        else:
            ref = out["sim_chance"] if obj == "box" else table
            out.update(status="NOT_SEEN",
                       reason=f"no beam crosses this spot inside the band ({rch_src}: "
                              f"{100 * rch_mean:.1f}% of scans) and nothing returned from it. "
                              f"The sim's chance here is {ref:.2f}. This only says what the "
                              "sensor does if the object really stood there; the capture "
                              "cannot prove it did.")
            out["verdict"] = "CONSISTENT" if ref < AGREE_TOL else "THE SIM SEES IT, THE ROBOT DID NOT"
        return out
    if pres["clean_frac"] is not None and pres["clean_frac"] < CLEAN_FRAC:
        out.update(status="NOT_JUDGED",
                   reason=f"only {100 * pres['clean_frac']:.0f}% of the returns near the placed "
                          "spot lie on the object; something else stands close to it. Clear "
                          "0.5 m around it and capture again.")
        return out

    # measured
    on = region_mask(c, reg, band_only=True)
    if obj == "board":
        per_col = board_columns(c, reg, on)
        meas = float(per_col.mean())
        for cc, mv_, rv, ov in zip(cols, per_col, np.atleast_1d(rch), own_reach):
            cc.update(measured=float(mv_), reach=float(rv), reach_this_capture=float(ov))
        out["columns"] = cols
    else:
        meas = c.scan_fraction(on)
    lo, hi = wilson(meas, c.n_scans)
    out["measured"] = meas
    out["measured_ci95"] = [lo, hi]
    out["came_back"] = (meas / rch_mean) if rch_mean >= REACH_MIN else None
    if out["came_back"] is not None and out["came_back"] > 1.1:
        notes.append("more scans hit the object than had a beam crossing that spot in "
                     f"{rch_src}: the lean or the scan pattern changed between the two, so read "
                     "`reach` with care")
    out["status"] = "JUDGED"

    if obj == "box":
        u, v = c.obj(B)
        sx = c.x[on]
        sy = c.y[on]
        paint = (np.hypot(sx + SENSOR_FORWARD_OFFSET_M, sy) >= RX1.SELF_RADIUS)
        bear = np.abs(np.degrees(np.arctan2(sy, sx)))
        paint &= ~((bear >= RX.REAR_WEDGE_DEG) & (np.hypot(sx, sy) < RX.REAR_WEDGE_RANGE_M))
        on_paint = np.zeros(len(c.x), bool)
        on_paint[np.flatnonzero(on)[paint]] = True
        robot = c.scan_fraction(on_paint)
        out["robot_paints"] = robot
        out["robot_paints_ci95"] = list(wilson(robot, c.n_scans))
        uo, vo, zo = u[on], v[on], c.z[on]
        front = uo < reg["uf"] + 0.03
        top = (~front) & (zo > H - 0.03)
        out["faces"] = {"front": float(front.mean()), "top": float(top.mean()),
                        "sides": float(1.0 - front.mean() - top.mean())}
        out["nearest_from_lidar_m"] = float(np.percentile(c.r2[on], 2))
        out["nearest_from_turning_point_m"] = float(
            np.percentile(np.hypot(sx + SENSOR_FORWARD_OFFSET_M, sy), 2))
        out["band_heights_m"] = [float(zo.min()), float(zo.max())]
        # 5 cm cells of the footprint with a return, per scan
        cu = np.floor((uo - reg["uf"]) / CELL_M).astype(np.int64)
        cv = np.floor((vo - (reg["vc"] - 0.5 * W)) / CELL_M).astype(np.int64)
        nu, nv = max(1, int(round(D / CELL_M))), max(1, int(round(W / CELL_M)))
        okc = (cu >= 0) & (cu < nu) & (cv >= 0) & (cv < nv)
        key = np.unique((c.frame[on][okc] * nu + cu[okc]) * nv + cv[okc])
        _, per_scan = np.unique(key // (nu * nv), return_counts=True)
        cells = np.concatenate([per_scan, np.zeros(max(c.n_scans - len(per_scan), 0))])
        out["footprint_cells"] = nu * nv
        out["footprint_cells_seen_per_scan_median"] = float(np.median(cells))
        ref, val = out["sim_chance"], robot
    else:
        ref, val = table, meas
    rlo, rhi = wilson(val, c.n_scans)
    tol = max(AGREE_TOL, 0.5 * (rhi - rlo))
    out["verdict"] = "AGREES" if abs(val - ref) <= tol else "DISAGREES"
    out["verdict_rule"] = f"|{val:.2f} - {ref:.2f}| against {tol:.2f}"

    if obj == "board":
        pres_on = region_mask(c, reg, band_only=False)
        u, v = c.obj(B)
        if pres_on.sum() >= RANGE_MIN_POINTS:
            res = u[pres_on] - (reg["a"] + reg["b"] * v[pres_on])
            out["range"] = {"measured_m": reg["a"], "tape_m": R, "error_m": reg["a"] - R,
                            "ratio": reg["a"] / R, "points": int(pres_on.sum()),
                            "spread_mm": float(1e3 * res.std()),
                            "board_angle_deg": math.degrees(math.atan(reg["b"]))}
        else:
            out["range"] = {"measured_m": None, "points": int(pres_on.sum()),
                            "reason": f"under {RANGE_MIN_POINTS} returns on the face"}
    return out


def print_report(r):
    print(f"\n=== {r['capture']}")
    print(f"  object   {r['object']}, {r['width_m']:.2f} m wide"
          + (f", {r['height_m']:.2f} m tall" if r['object'] != 'pole' else "")
          + (f", {r['depth_m']:.2f} m deep" if r['object'] == 'box' else "")
          + f"; tape {r['tape_range_m']:.2f} m to its near face, bearing {r['bearing_deg']:+.0f} deg"
          " (+ is left)")
    if "scans" in r:
        print(f"  capture  {r['seconds']:.1f} s, {r['scans']} scans of 100 ms, "
              f"{r.get('returns_per_scan', 0):.0f} returns a scan, levelled by {r['levelled_by']}")
        print(f"  floor    LiDAR {r['lidar_height_m']:.3f} m above it (the table assumed "
              f"{r['table_lidar_height_m']:.3f}), floor {r['floor_vs_gravity_deg']:.2f} deg off gravity")
    for n in r.get("notes", []):
        print(f"  note     {n}")
    if "found_at" in r:
        f = r["found_at"]
        p = r["presence"]
        print(f"  found    {f['along_m']:.3f} m along the bearing, {f['left_m']:+.3f} m left of it "
              f"({f['bearing_deg']:+.1f} deg): {p['points']} returns above the floor in "
              f"{p['scans']} scans, {100 * (p['clean_frac'] or 0):.0f}% of those near it")
    if "empty_room" in r:
        e = r["empty_room"]
        print(f"  empty    {e['capture']}: {e['points']} returns on that spot with nothing "
              f"placed, in band in {100 * e['band_scan_frac']:.0f}% of scans")
    if r.get("status") != "JUDGED":
        print(f"  {r.get('status')}: {r.get('reason')}")
        if r.get("verdict"):
            print(f"  verdict  {r['verdict']}")
        return
    print("\n  chance of an in-band hit in one 100 ms scan:")
    lo, hi = r["measured_ci95"]
    obj = r["object"]
    what = {"board": "board, mean of its 5 cm columns", "pole": "pole",
            "box": "box, any return in band"}[obj]
    print(f"    measured on the {what:34s} {r['measured']:.2f}  (95% interval {lo:.2f}-{hi:.2f})")
    cb = r["came_back"]
    print(f"    beams that cross it, {r['reach_from']:22s} {r['reach']:.2f}"
          + (f"  (so {100 * cb:.0f}% of them came back)" if cb is not None else ""))
    if obj == "board":
        print(f"    sim table, same columns                     {r['table']:.2f}")
    elif obj == "pole":
        t = r["table_at"]
        print(f"    sim table, 5 cm cell at {t['range_m']:.2f} m {t['bearing_deg']:+.0f} deg     "
              f"{r['table_5cm']:.2f}")
        print(f"    x THIN_RATIO for {r['width_m'] * 100:.0f} cm ({r['thin_ratio_used']:.2f})              "
              f"{r['table']:.2f}   <- the model being refereed")
        print(f"    what the sim trains (x THIN_HIT_PROB {S.THIN_HIT_PROB:.2f})     {r['sim_trains']:.2f}")
    else:
        t = r["table_at"]
        lo2, hi2 = r["robot_paints_ci95"]
        print(f"    the robot would paint it (0.20 m body filter, rear wedge)  {r['robot_paints']:.2f}"
              f"  ({lo2:.2f}-{hi2:.2f})")
        print(f"    sim table, tall 5 cm cell at {t['range_m']:.2f} m {t['bearing_deg']:+.0f} deg  "
              f"{r['table']:.2f}")
        print(f"    the sim at this spot: "
              + (f"may paint it, chance {r['sim_chance']:.2f}" if r["sim_can_paint_here"] else
                 f"may NOT paint it (inside NEAR_HIT_M {SIM_NEAR_HIT_M} m of the LiDAR or "
                 f"SELF_RADIUS {RX1.SELF_RADIUS} m of the turning point)"))
        fc = r["faces"]
        print(f"    returns on: front {100 * fc['front']:.0f}%, top {100 * fc['top']:.0f}%, "
              f"sides {100 * fc['sides']:.0f}%; band heights {r['band_heights_m'][0]:.2f}-"
              f"{r['band_heights_m'][1]:.2f} m")
        print(f"    nearest return {r['nearest_from_lidar_m']:.3f} m from the LiDAR, "
              f"{r['nearest_from_turning_point_m']:.3f} m from the turning point; "
              f"{r['footprint_cells_seen_per_scan_median']:.0f} of its {r['footprint_cells']} "
              "5 cm footprint cells seen in a typical scan")
        print(f"    (the sim calls nothing free inside SENSOR_DEAD_ZONE_M {SENSOR_DEAD_ZONE_M} m)")
    print(f"  verdict  {r['verdict']} ({r['verdict_rule']}, tolerance is the larger of "
          f"{AGREE_TOL} and half the 95% interval)")
    if obj == "board":
        print("\n    column  bearing  range   measured  reach   table")
        for i, cc in enumerate(r["columns"]):
            print(f"    {i:4d}   {cc['bearing_deg']:+6.1f}  {cc['range_m']:5.2f} m   "
                  f"{cc['measured']:5.2f}   {cc['reach']:5.2f}   {cc['table']:5.2f}")
        rg = r.get("range", {})
        if rg.get("measured_m") is not None:
            print(f"\n  range    face at {rg['measured_m']:.3f} m along the bearing, tape "
                  f"{rg['tape_m']:.3f}: {1e3 * rg['error_m']:+.0f} mm, ratio {rg['ratio']:.4f}; "
                  f"{rg['points']} returns, spread {rg['spread_mm']:.1f} mm, board "
                  f"{rg['board_angle_deg']:+.1f} deg off square")
            print("           a constant offset is where the tape started; the SCALE needs "
                  "several boards: run `summary`")
        else:
            print(f"\n  range    not measured: {rg.get('reason')}")


def report(a):
    rc = 0
    for path in a.paths:
        try:
            obj, R, B, W, H, D = resolve_args(path, a)
        except Refuse as exc:
            print(f"\n=== {os.path.basename(path)}\n  skipped: {exc}")
            continue
        base_path = find_empty(path, a.empty)
        out = {"capture": os.path.basename(path), "object": obj, "tape_range_m": R,
               "bearing_deg": B, "width_m": W, "height_m": H, "depth_m": D}
        try:
            c = Capture(path)
            base = None
            if base_path:
                try:
                    base = Capture(base_path)
                except (Refuse, SystemExit) as exc:
                    print(f"  (empty-room capture {base_path} unusable: {exc})")
            out = analyse(c, obj, R, B, W, H, D, base=base)
        except (Refuse, SystemExit) as exc:      # mid360_capture.decode exits on a bad packet
            out.update(status="NOT_JUDGED", reason=str(exc))
            rc = 1
        print_report(out)
        js = os.path.splitext(path)[0] + "_obstacle.json"
        with open(js, "w") as f:
            json.dump(_clean(out), f, indent=1)
        print(f"  wrote {js}")
    return rc


# ---------------------------------------------------------------- walkpast

def walkpast(a):
    """Replay a person walking past through the robot's own grid, twice."""
    rc = 0
    for path in a.paths:
        try:
            out = analyse_walk(path, bg_s=a.background_s, after_min_s=a.after_min_s,
                               floor_mode=a.floor, claim_s=a.claim_s)
        except (Refuse, SystemExit) as exc:
            out = {"capture": os.path.basename(path), "status": "NOT_JUDGED", "reason": str(exc)}
            rc = 1
        print_walk(out)
        js = os.path.splitext(path)[0] + "_walkpast.json"
        with open(js, "w") as f:
            json.dump(_clean(out), f, indent=1)
        print(f"  wrote {js}")
    return rc


REGION_M = 3.0          # person cells: within this of the LiDAR (RAY_MAX_M 3.0, what rays read)
REGION_BEARING = 120.0  # and in front of this bearing either side (the rear is blind)
MIN_PERSON_CELLS = 3    # a scan has the person in it when this many new cells are hit


def analyse_walk(path, bg_s=8.0, after_min_s=10.0, floor_mode="robot", claim_s=5.0):
    """The person's cells and how long the robot's grid and planner's map keep them.

    Replayed exactly as control_node_v3 folds a scan, parked at the origin facing +x:
    points in the odom frame (turning point at the origin, the LiDAR SENSOR_FORWARD_OFFSET_M
    ahead), floor at z = 0 from a per-scan FloorPlane fit as the node does (or one plane for
    the whole capture with --floor capture), then OccupancyGridV2.update and
    WorldMap.integrate_grid every scan. Run with ray_extractor_v2.FLOOR_FADE_FRAC as shipped
    and again at 0, the rule before CLAUDE.md 48.4."""
    c = Capture(path, keep_level=True)
    if c.n_scans < MIN_SCANS:
        raise Refuse(f"only {c.n_scans} scans ({c.duration_s:.1f} s)")
    off = SENSOR_FORWARD_OFFSET_M
    order = np.argsort(c.frame, kind="stable")
    fr_sorted = c.frame[order]
    frames = np.unique(fr_sorted)
    starts = np.searchsorted(fr_sorted, frames)
    ends = np.append(starts[1:], len(fr_sorted))
    t_of = (frames - frames[0]) * SCAN_NS / 1e9

    g0 = RX.OccupancyGridV2()
    g0.recenter((0.0, 0.0))
    fp = FloorPlane()
    scans, raw = [], []
    for k, (s0, s1) in enumerate(zip(starts, ends)):
        idx = order[s0:s1]
        q = c.level[idx].astype(np.float32).copy()
        q[:, 0] += off
        if floor_mode == "robot":
            fp.update(q, (0.0, 0.0))
            if not fp.ready:
                scans.append(None)
                raw.append(np.empty(0, np.int64))
                continue
            q[:, 2] = fp.height_above(q)
        else:
            q[:, 2] = c.z[idx]
        scans.append(q)
        p = g0.drop_rear_wedge(q, (0.0, 0.0), 0.0)
        rr = p[:, 0] ** 2 + p[:, 1] ** 2
        keep = (p[:, 2] >= g0.z_min) & (p[:, 2] <= g0.z_max) \
            & (rr >= RX1.SELF_RADIUS ** 2) & (rr <= RX1.INTEGRATE_MAX_M ** 2)
        sx = p[:, 0] - off
        keep &= (np.hypot(sx, p[:, 1]) <= REGION_M) \
            & (np.abs(np.degrees(np.arctan2(p[:, 1], sx))) <= REGION_BEARING)
        ix, iy, ins = g0._cells(p[keep, 0], p[keep, 1])
        raw.append(np.unique(iy[ins] * g0.n + ix[ins]))

    nscan = len(scans)
    bg = t_of < bg_s
    if bg.sum() < 20:
        raise Refuse(f"under 2 s before --background-s {bg_s}")
    background = np.unique(np.concatenate([raw[k] for k in np.flatnonzero(bg)] or [np.empty(0, np.int64)]))
    new = [np.setdiff1d(raw[k], background, assume_unique=True) for k in range(nscan)]
    active = np.array([len(n) >= MIN_PERSON_CELLS for n in new]) & ~bg
    if not active.any():
        raise Refuse("nobody was seen: after the first "
                     f"{bg_s:.0f} s no scan hit {MIN_PERSON_CELLS} new cells within "
                     f"{REGION_M} m in front")
    k_arr, k_left = int(np.flatnonzero(active)[0]), int(np.flatnonzero(active)[-1])
    t_arr, t_left = float(t_of[k_arr]), float(t_of[k_left])
    t_end = float(t_of[-1])
    if t_end - t_left < after_min_s:
        raise Refuse(f"the person was last seen at {t_left:.1f} s and the capture ends at "
                     f"{t_end:.1f} s: {t_end - t_left:.1f} s after they left, at least "
                     f"{after_min_s:.0f} s are needed")
    # A cell hit again more than 1 s after the person was last seen is the room flickering
    # (a thin thing grazed now and then) or the person still in view: it cannot be timed.
    late_from = t_left + 1.0
    late = set(np.unique(np.concatenate([new[k] for k in range(nscan) if t_of[k] > late_from]
                                        or [np.empty(0, np.int64)])).tolist())
    # hits per cell during the walk, and when each was last hit
    last_hit = {}
    count = {}
    for k in range(k_arr, k_left + 1):
        for cell in new[k].tolist():
            last_hit[cell] = float(t_of[k])
            count[cell] = count.get(cell, 0) + 1
    person = np.array(sorted(cell for cell, n in count.items() if n >= 2 and cell not in late),
                      dtype=np.int64)
    if not len(person):
        raise Refuse("the person's cells were each hit only once, or were hit again after they "
                     "left: nothing to time")
    iy_p, ix_p = person // g0.n, person % g0.n
    wx = (ix_p + g0._ox + 0.5) * g0.res
    wy = (iy_p + g0._oy + 0.5) * g0.res
    t_last = np.array([last_hit[int(cc)] for cc in person])

    modes = {}
    shipped = RX.FLOOR_FADE_FRAC
    try:
        for name, frac in (("shipped", shipped), ("old", 0.0)):
            RX.FLOOR_FADE_FRAC = frac
            g, w = RX.OccupancyGridV2(), WorldMap()
            G = np.zeros((nscan, len(person)), np.float32)
            Wh = np.zeros((nscan, len(person)), np.float32)
            for k, q in enumerate(scans):
                if q is not None:
                    g.update(q, (0.0, 0.0), 0.0)
                    w.integrate_grid(g, (0.0, 0.0))
                G[k] = g.grid[iy_p, ix_p]
                cx = np.floor(wx / w.res).astype(np.int64) - w._ox
                cy = np.floor(wy / w.res).astype(np.int64) - w._oy
                Wh[k] = w.hits[cy, cx]
            modes[name] = {"frac": frac,
                           "grid": _persist(G, t_of, t_last, t_left, RX1.OCCUPIED_AT),
                           "planner": _persist(Wh, t_of, t_last, t_left, WORLD_OCC)}
    finally:
        RX.FLOOR_FADE_FRAC = shipped
    out = {"capture": c.name, "status": "JUDGED", "seconds": c.duration_s, "scans": c.n_scans,
           "floor": floor_mode, "levelled_by": c.level_src, "lidar_height_m": c.h,
           "background_s": bg_s, "background_cells": int(len(background)),
           "arrived_s": t_arr, "left_s": t_left, "end_s": t_end,
           "person_cells": int(len(person)), "late_cells_excluded": int(len(late)),
           "modes": modes, "claim_s": claim_s}
    sh = modes["shipped"]
    if sh["grid"]["occupied_cells"] == 0:
        out.update(status="NOT_JUDGED",
                   reason="none of the person's cells ever reached the occupied mark in the live "
                          "grid: walk slower, or stop for 2 s at each spot")
        return out
    ok = all(m["all_clear_s"] is not None and m["all_clear_s"] <= claim_s + 0.5
             for m in (sh["grid"], sh["planner"]) if m["occupied_cells"])
    out["verdict"] = "AGREES" if ok else "DISAGREES"
    return out


def _persist(V, t_of, t_last, t_left, occ):
    """Per cell: did it reach `occ` while the person was there, how long after its last hit
    it fell below, and when the last one fell below after the person left."""
    reached = (V >= occ).any(axis=0)
    per, censored = [], 0
    clear_at = []
    for j in np.flatnonzero(reached):
        after = np.flatnonzero((t_of > t_last[j]) & (V[:, j] < occ))
        if len(after):
            per.append(float(t_of[after[0]] - t_last[j]))
            clear_at.append(float(t_of[after[0]]))
        else:
            censored += 1
    n = int(reached.sum())
    res = {"occupied_cells": n, "never_cleared": censored,
           "persist_s": (dict(zip(("p50", "p90", "max"),
                                  [float(np.percentile(per, q)) for q in (50, 90, 100)]))
                         if per else None)}
    if n and censored == 0:
        res["all_clear_s"] = max(0.0, max(clear_at) - t_left)
    else:
        res["all_clear_s"] = None
        res["still_occupied_after_s"] = float(t_of[-1] - t_left) if censored else None
    return res


def print_walk(r):
    print(f"\n=== walkpast {r['capture']}")
    if r.get("status") == "NOT_JUDGED" and "modes" not in r:
        print(f"  NOT_JUDGED: {r['reason']}")
        return
    print(f"  capture  {r['seconds']:.1f} s, {r['scans']} scans; floor {r['floor']}; levelled by "
          f"{r['levelled_by']}")
    print(f"  the room the first {r['background_s']:.0f} s: {r['background_cells']} cells, left out")
    print(f"  the person: in view {r['arrived_s']:.1f} s to {r['left_s']:.1f} s, "
          f"{r['person_cells']} cells within {REGION_M} m in front hit twice or more; "
          f"{r['end_s'] - r['left_s']:.1f} s of capture after they left")
    if r["late_cells_excluded"]:
        print(f"  left out {r['late_cells_excluded']} cells hit again after they left "
              "(the room flickering, or the person still in view)")
    print("\n                               live grid (what the rays read)           planner's map")
    print("                               occupied  cleared after last hit   all clear     all clear")
    for name, lab in (("shipped", f"FLOOR_FADE_FRAC {r['modes']['shipped']['frac']:.2f}"),
                      ("old", "FLOOR_FADE_FRAC 0 (old)")):
        m = r["modes"][name]
        gg, pp = m["grid"], m["planner"]

        def clear(x):
            if x["occupied_cells"] == 0:
                return "  never occ."
            if x["all_clear_s"] is not None:
                return f"{x['all_clear_s']:6.1f} s    "
            return f">{x['still_occupied_after_s']:5.1f} s ({x['never_cleared']} left)"
        ps = gg["persist_s"]
        pstr = (f"p50 {ps['p50']:.1f} p90 {ps['p90']:.1f} max {ps['max']:.1f} s"
                if ps else "none cleared")
        print(f"  {lab:28s} {gg['occupied_cells']:6d}    {pstr:26s} {clear(gg):14s} {clear(pp)}")
    if r.get("status") != "JUDGED":
        print(f"  NOT_JUDGED: {r['reason']}")
        return
    print(f"\n  CLAUDE.md 48.4 claims the cells are gone in about {r['claim_s']:.0f} s with the "
          f"floor fade: {r['verdict']}")


# ---------------------------------------------------------------- summary

def summary(a):
    files = sorted(glob.glob(os.path.join(a.folder, "*_obstacle.json")))
    if not files:
        print(f"no *_obstacle.json in {a.folder}: run `report` first")
        return 1
    rows = []
    for f in files:
        with open(f) as fh:
            rows.append(json.load(fh))
    print(f"\n{len(rows)} reports in {a.folder}\n")
    print("  object  range  bearing  status      measured  reach   table   verdict")
    for r in sorted(rows, key=lambda r: (r.get("object", ""), r.get("bearing_deg") or 0,
                                         r.get("tape_range_m") or 0)):
        meas = r.get("robot_paints") if r.get("object") == "box" else r.get("measured")
        tab = r.get("sim_chance") if r.get("object") == "box" else r.get("table")
        f = (lambda x: "   -  " if x is None else f"{x:6.2f}")
        print(f"  {r.get('object', '?'):6s} {r.get('tape_range_m') or 0:5.2f}  "
              f"{r.get('bearing_deg') or 0:+5.0f}    {r.get('status', '?'):10s}  {f(meas)}   "
              f"{f(r.get('reach'))}  {f(tab)}   {r.get('verdict') or ''}")
    boards = [(r["range"]["tape_m"], r["range"]["measured_m"]) for r in rows
              if r.get("object") == "board" and (r.get("range") or {}).get("measured_m") is not None]
    print("\n  RANGE SCALE (boards): measured = scale x tape + offset")
    if len(boards) < 3 or (max(b[0] for b in boards) - min(b[0] for b in boards)) < 1.0:
        print(f"    {len(boards)} boards with a range: at least 3 spanning 1 m are needed to "
              "separate a scale from an offset (CLAUDE.md 16.2: an intercept read off a short "
              "lever arm is not a measurement)")
        out = {"boards": boards}
    else:
        t = np.array([b[0] for b in boards])
        m = np.array([b[1] for b in boards])
        A = np.stack([t, np.ones_like(t)], 1)
        (s, o), *_ = np.linalg.lstsq(A, m, rcond=None)
        res = m - (s * t + o)
        print(f"    scale {s:.4f}, offset {1e3 * o:+.0f} mm, residuals "
              + ", ".join(f"{1e3 * x:+.0f}" for x in res) + " mm")
        lo, hi = S.RAND_RANGE_SCALE
        print(f"    the sim trains a range scale of {lo} to {hi} (S.RAND_RANGE_SCALE): "
              + ("INSIDE" if lo <= s <= hi else "OUTSIDE"))
        print("    the offset is where the tape started (the LiDAR's optical centre is inside "
              "its housing), not a sensor error")
        out = {"boards": boards, "scale": float(s), "offset_m": float(o),
               "inside_sim_range": bool(lo <= s <= hi)}
    js = os.path.join(a.folder, "obstacle_summary.json")
    with open(js, "w") as f:
        json.dump(_clean({"reports": rows, "range_scale": out}), f, indent=1)
    print(f"\n  wrote {js}")
    return 0


# ---------------------------------------------------------------- plan

def placements(board_w, board_h, pole_w, box_w, box_h, box_d):
    """(step, object, range, bearing, seconds, why) in the order to take them."""
    bw, bh = board_w, board_h
    P = [("empty", None, None, 20, "the room with nothing placed: background, and where the "
          "beams go (`reach`)")]
    ahead = (0.50, 1.00, 1.50, 2.00)
    horizon = ", ".join(f"{table_hit(0, r)[0]:.2f}" for r in ahead)
    for r in ahead:
        P.append(("board", r, 0, 20, f"forward horizon (table {horizon}) and range"))
    for r in (2.00, 3.00):
        P.append(("board", r, 90, 20, "range scale where the beams reach (dead ahead they "
                  "end on the floor by 2.2 m)"))
    for r, b in ((0.50, 0), (1.00, 0), (1.50, 0), (2.00, 0), (1.00, 30), (1.00, 60)):
        P.append(("pole", r, b, 20, "a real thin pole against THIN_RATIO and THIN_HIT_PROB"))
    for r, b in ((0.15, 0), (0.25, 0), (0.35, 0), (0.50, 0), (0.15, 90), (0.25, 90),
                 (0.15, -90)):
        P.append(("box", r, b, 20, "near field: seen at all, and from where"))
    P.append(("walk", None, None, 40, "a person who leaves: how long the map keeps them"))
    out = []
    for obj, r, b, sec, why in P:
        size = {"board": dict(w=bw, h=bh), "pole": dict(w=pole_w),
                "box": dict(w=box_w, h=box_h, d=box_d)}.get(obj, {})
        out.append({"object": obj, "range": r, "bearing": b, "seconds": sec, "why": why,
                    "tag": make_tag(obj, r, b, size.get("w"), size.get("h"), size.get("d")),
                    **size})
    return out


def _gap_to_body(r, b):
    """How far the object's near face is from the AMR's own body, along the tape line."""
    if b == 0:
        return r - AMR_FRONT_M
    if abs(b) == 90:
        return r - AMR_HALF_W
    return None


def plan(a):
    sess = a.session or f"obstacles_{datetime.date.today().isoformat()}"
    folder = f"{CAPTURE_DIR}/{sess}"
    steps = placements(a.board_width, a.board_height, a.pole_width,
                       a.box_width, a.box_height, a.box_depth)
    rec = sum(s["seconds"] for s in steps)
    print(f"""
OBSTACLE CHECK PLAN, parked, LiDAR on. {len(steps)} captures, {rec / 60:.0f} minutes of recording,
about 30 minutes with the moving. Every file goes to {folder}

BEFORE YOU START
  1. Park the AMR on the wood floor with about 1.5 m clear in front and to each side. Do not
     touch or bump it again until the last capture: every capture is measured in the AMR's own
     frame, and the first one (nothing placed) is compared with all the others.
  2. Stop anything that uses the LiDAR. The capture reads the raw packets and binds the same
     ports: Ctrl-C run_tank.sh if it runs; if the drive recorder runs,
     /mnt/ssd/tank_tmp/mid360_drive.sh stop
  3. The objects. Sizes assumed below: board {a.board_width:.2f} m wide x {a.board_height:.2f} m tall,
     pole {a.pole_width * 100:.0f} cm wide, box {a.box_width:.2f} x {a.box_depth:.2f} x {a.box_height:.2f} m (wide x deep x tall).
     If yours differ, measure them and print this plan again with your sizes, for example
       {JETSON_PY} {ME} plan --board-width 0.55 --board-height 0.62 --pole-width 0.048
     because the sizes ride in each file name.
       board: flat, rigid, matte, light coloured (foam board, plywood, a big cardboard sheet),
              standing upright, at least 0.51 m tall so it fills the sensing band (0.05 to 0.505 m)
       pole:  3 to 5 cm wide, upright, at least 0.6 m tall (a 1.25 or 1.5 inch PVC pipe is
              4.2 or 4.8 cm; a broom handle is about 2.5 cm, too thin)
       box:   10 to 20 cm a side, closed, matte
  4. Range is by TAPE, held LEVEL, from the centre of the LiDAR's round housing (or the floor
     point straight under it) to the object's NEAR face. Bearing 0 is straight ahead along the
     AMR's centre line, + is the AMR's LEFT. To place an object off the centre line, measure
     "forward" along the centre line, then "left" square to it. Turn every object square to
     the line from the LiDAR, and keep 0.5 m clear around and behind it (the report refuses a
     cluttered spot). Skip a step the room has no space for, and say so.
  5. During every capture stand directly BEHIND the AMR, at least 1 m back, and keep still:
     that is the one direction the LiDAR cannot see.

THE STEPS. For each: place it, step behind the AMR, run the command, wait for "saved".
""")
    print("   #  object  near face  bearing  forward  left    gap to AMR  secs  checks")
    for i, s in enumerate(steps, 1):
        if s["range"] is None:
            print(f"  {i:2d}  {s['object']:6s}  {'-':9s}  {'-':7s}  {'-':7s}  {'-':6s}  {'-':10s}  "
                  f"{s['seconds']:4d}  {s['why']}")
            continue
        b = math.radians(s["bearing"])
        g = _gap_to_body(s["range"], s["bearing"])
        print(f"  {i:2d}  {s['object']:6s}  {s['range']:5.2f} m   {s['bearing']:+4d} deg  "
              f"{s['range'] * math.cos(b):5.2f} m  {s['range'] * math.sin(b):+5.2f} m  "
              f"{'' if g is None else f'{g:5.3f} m':10s}  {s['seconds']:4d}  {s['why']}")
    print(f"""
  "gap to AMR" is the same distance measured from the AMR's body instead (its front is
  {AMR_FRONT_M:.3f} m ahead of the LiDAR and each side {AMR_HALF_W:.3f} m out, from the taped chassis).
  Board at 2.00 m dead ahead: the table says no beam reaches band height there, so expect
  NOT_SEEN; that confirms the horizon. Ranges for the scale come from the other boards.

THE COMMANDS, in order. Each writes one file in {folder}, named by
the time and the tag, for example mid360_2026-11-18_10-31-07_board_r0.50_b+0_w0.60_h0.60.npz;
the tag in the name is how `report` knows what the capture holds.

  cd {REPO}""")
    for i, s in enumerate(steps, 1):
        note = s["object"] if s["range"] is None else \
            f"{s['object']} {s['range']:.2f} m bearing {s['bearing']:+d}"
        print(f"  # {i}. {note}" + ("" if s["object"] != "walk" else
              ": start it, stay behind the AMR for 10 s, walk round to about 1 m in front, "
              "stop for 2 s at three spots across (left, centre, right, about 0.6 m apart), then "
              "walk away to the side past 4 m or out of the room and stay out of view until saved"))
        print(f"  {JETSON_PY} mid360_capture.py record --seconds {s['seconds']} "
              f"--out-dir {folder} --tag {s['tag']} --note \"{note}\"")
    print(f"""
AFTERWARDS, read them (a retaken step leaves two files; delete the bad one first)

  cd {REPO}
  {JETSON_PY} {ME} report {folder}/mid360_*_board_*.npz {folder}/mid360_*_pole_*.npz {folder}/mid360_*_box_*.npz
  {JETSON_PY} {ME} walkpast {folder}/mid360_*_walk.npz
  {JETSON_PY} {ME} summary {folder}
""")
    return 0


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="print the placement list and the record commands")
    p.add_argument("--session", default="", help="folder under /mnt/ssd/mid360_captures "
                   "(default obstacles_<today>)")
    p.add_argument("--board-width", type=float, default=DEFAULT_SIZE["board"]["width"])
    p.add_argument("--board-height", type=float, default=DEFAULT_SIZE["board"]["height"])
    p.add_argument("--pole-width", type=float, default=DEFAULT_SIZE["pole"]["width"])
    p.add_argument("--box-width", type=float, default=DEFAULT_SIZE["box"]["width"])
    p.add_argument("--box-height", type=float, default=DEFAULT_SIZE["box"]["height"])
    p.add_argument("--box-depth", type=float, default=DEFAULT_SIZE["box"]["depth"])
    r = sub.add_parser("report", help="measure a board, pole or box capture against the table")
    r.add_argument("paths", nargs="+")
    r.add_argument("--object", choices=OBJECTS)
    r.add_argument("--range", type=float, help="tape, LiDAR centre to the near face, m")
    r.add_argument("--bearing", type=float, help="deg from the nose, + is left")
    r.add_argument("--width", type=float)
    r.add_argument("--height", type=float)
    r.add_argument("--depth", type=float)
    r.add_argument("--empty", default="auto", help="empty-room capture: a path, auto "
                   "(newest *_empty.npz beside the capture) or none")
    w = sub.add_parser("walkpast", help="replay a person walking past through the robot's grid")
    w.add_argument("paths", nargs="+")
    w.add_argument("--background-s", type=float, default=8.0,
                   help="the first seconds, with nobody in view, are the room")
    w.add_argument("--after-min-s", type=float, default=10.0,
                   help="capture needed after the person left")
    w.add_argument("--floor", choices=("robot", "capture"), default="robot",
                   help="robot: a FloorPlane fit every scan, as the node does; capture: one plane")
    w.add_argument("--claim-s", type=float, default=5.0,
                   help="CLAUDE.md 48.4's 'gone in 5 s'")
    s = sub.add_parser("summary", help="all reports in a folder, and the range scale")
    s.add_argument("folder")
    a = ap.parse_args(argv)
    return {"plan": plan, "report": report, "walkpast": walkpast, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
