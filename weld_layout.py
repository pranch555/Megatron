"""weld_layout.py - the demo weld bay, expanded from a small JSON file into
every workpiece, every weld, and the QR catalogue that maps a code to a weld.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python weld_layout.py            # summary
    /mnt/ssd/tank_venv/bin/python weld_layout.py --codes    # every code

WHAT THIS IS. The weld twin (`twin_server.py`, `web/weld/`) is the warehouse
twin's sibling: a DRAWN fabrication bay with three zones, and workpieces lying
on the floor whose welds the AMR drives to and inspects. Each weld carries one
QR tag on the floor beside it. Reading that tag records an inspection of THAT
weld. This module is the one place that turns `web/weld/demo_weld.json` into
geometry, so the server that grades a scan and the browser that draws the
marker can never disagree about where weld `P2-3` is. The browser draws what
`/api/weld/layout` hands it and recomputes none of it.

ONE CODE, ONE WELD. Every weld gets exactly one catalogue code. A read of a
weld nobody has inspected yet records a PASS or a DEFECT; a read of one that
was already inspected is a RE-INSPECTION. A code that is not in the catalogue
is shown as unknown, never dropped (twin_server, CLAUDE.md 26.1).

THE GRADE IS DEMO DATA. The AMR only reads the QR tag; nothing on the robot
judges a weld yet. So every weld has a fixed demo condition here, drawn with a
fixed seed (`inspection.defect_rate`), and a scan that carries no grade of its
own is graded from it. A scanner that DOES judge welds posts `grade` and
`defect` with the code and those win (twin_server.WeldState.scan). The page
says which one it was.

COORDINATES. Exactly the warehouse's (twin_layout.py): metres on the floor,
`x` right, `z` towards the viewer, `y` up, walls OUTSIDE [0, w] x [0, d]. A
station is given by its MINIMUM corner, the axis its length runs along, and
the side the AMR inspects it from (`face`). Welds are numbered 1.. along
increasing axis coordinate.

A weld's box (`x, y, z, sx, sy, sz`) follows twin_layout.Slot: (x, z) is the
centre, `y` is the BOTTOM, and the sizes are in WORLD axes, so the page's
outline, pulse and scan beam treat a weld exactly as they treat a slot.

THE ROUND. Stations are listed in the order an inspection round visits them,
and welds in order along each station. That order is the catalogue order, the
order the demo button inspects in, and the order the opening state was
inspected in ("the previous shift got through zone 1").

NOTHING HERE TOUCHES THE ROBOT. Fictional, like the warehouse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LAYOUT = os.path.join(HERE, "web", "weld", "demo_weld.json")

FACES = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+z": (0.0, 1.0), "-z": (0.0, -1.0)}
WALLS = ("north", "south", "west", "east")
TYPES = ("pipe", "beam", "plate")

# Where the AMR stands to inspect a weld: this far out from the station's
# FACE, the same standoff the warehouse uses (twin_layout.SCAN_STANDOFF_M).
SCAN_STANDOFF_M = 0.85
# A scan point must sit at least this far from every footprint and from the
# walls. The page's route planner inflates obstacles by 0.45 m
# (twin_logic.buildGrid), so a point closer than that would be a goal the
# pretend AMR cannot reach; 0.05 m more absorbs its 0.25 m cells.
SCAN_CLEAR_M = 0.50

# Workpiece dimensions, metres. Drawn by the page from these numbers, never
# retyped there.
PIPE_OD_M = 0.36                # a 14 in spool
PIPE_STAND_H_M = 0.30           # V-stand height under the pipe
PIPE_ACROSS_M = 0.70            # stand width, which is the footprint
PIPE_SEG_M = 0.20               # weld box along the pipe
BEAM_FLANGE_M = 0.30            # H-beam flange width
BEAM_DEPTH_M = 0.30             # H-beam depth, standing on a flange
BEAM_DUNNAGE_H_M = 0.08         # timber blocks under it
BEAM_ACROSS_M = 0.56            # dunnage length, which is the footprint
BEAM_SEG_M = 0.16
PLATE_T_M = 0.03
PLATE_SEG_GAP_M = 0.10          # between neighbouring seam segments
PLATE_SEG_ACROSS_M = 0.14

KIND = {
    "pipe":  {"name": "Girth weld", "joint": "Butt, full penetration",
              "process": "GTAW", "wps": "WPS-101", "noun": "Pipe spool", "part": "joint"},
    "beam":  {"name": "Stiffener fillet", "joint": "Fillet, 6 mm both sides",
              "process": "GMAW", "wps": "WPS-205", "noun": "Beam", "part": "stiffener"},
    "plate": {"name": "Butt seam", "joint": "Butt, single-V",
              "process": "SAW", "wps": "WPS-310", "noun": "Plate panel", "part": "segment"},
}


class LayoutError(ValueError):
    """The JSON describes something that cannot be built. Named, never
    guessed around (twin_layout.LayoutError)."""


@dataclass
class Weld:
    id: str
    station: str
    type: str
    zone: str
    n: int
    x: float
    y: float
    z: float
    sx: float
    sy: float
    sz: float
    scan_x: float
    scan_z: float
    face: str
    code: str = ""
    name: str = ""
    process: str = ""
    joint: str = ""
    wps: str = ""
    welder: str = ""
    # The demo condition: what an inspection with no grade of its own finds.
    truth: str = "pass"
    defect: str = ""

    def label(self) -> str:
        k = KIND[self.type]
        return f"Zone {self.zone} · {k['noun']} {self.station} · {k['part']} {self.n}"


@dataclass
class Station:
    id: str
    type: str
    axis: str
    face: str
    x: float
    z: float
    length: float
    across: float
    count: int
    zone: str = ""
    x0: float = 0.0
    x1: float = 0.0
    z0: float = 0.0
    z1: float = 0.0
    # positions ALONG the axis, from the station's start, metres
    welds_at: List[float] = field(default_factory=list)
    stands_at: List[float] = field(default_factory=list)
    welds: List[Weld] = field(default_factory=list)


@dataclass
class WeldLayout:
    raw: Dict[str, Any]
    stations: List[Station]
    welds: Dict[str, Weld]
    by_code: Dict[str, Weld]
    prefill: List[str]
    obstacles: List[Tuple[float, float, float, float]]
    digest: str

    @property
    def order(self) -> List[str]:
        """Weld ids in round order. Stable, so codes never move between runs."""
        return [w.id for s in self.stations for w in s.welds]

    def to_json(self) -> Dict[str, Any]:
        """What `/api/weld/layout` serves. Everything the browser draws.

        `obstacles` is every footprint on the floor as [x0, z0, x1, z1], for
        the page's route planner (twin_logic.buildGrid). The demo condition
        (`truth`) is deliberately NOT sent: a viewer would see which welds are
        going to fail before the AMR got there."""
        out = {k: v for k, v in self.raw.items()
               if k not in ("stations", "catalogue", "prefill", "inspection")}
        out["kind"] = "weld"
        out["digest"] = self.digest
        out["racks"] = []
        out["obstacles"] = [list(o) for o in self.obstacles]
        out["inspection"] = {"method": (self.raw.get("inspection") or {}).get("method", "Visual (VT)")}
        out["dims"] = {
            "pipe": {"od": PIPE_OD_M, "stand_h": PIPE_STAND_H_M, "across": PIPE_ACROSS_M},
            "beam": {"flange": BEAM_FLANGE_M, "depth": BEAM_DEPTH_M,
                     "dunnage_h": BEAM_DUNNAGE_H_M, "across": BEAM_ACROSS_M},
            "plate": {"t": PLATE_T_M},
        }
        out["stations"] = [{
            "id": s.id, "type": s.type, "axis": s.axis, "face": s.face, "zone": s.zone,
            "x": s.x, "z": s.z, "length": s.length, "across": s.across,
            "x0": s.x0, "x1": s.x1, "z0": s.z0, "z1": s.z1,
            "welds_at": s.welds_at, "stands_at": s.stands_at,
            "welds": [w.id for w in s.welds],
        } for s in self.stations]
        out["welds"] = [{
            "id": w.id, "station": w.station, "type": w.type, "zone": w.zone, "n": w.n,
            "x": w.x, "y": w.y, "z": w.z, "sx": w.sx, "sy": w.sy, "sz": w.sz,
            "scan": [w.scan_x, w.scan_z], "face": w.face,
            "code": w.code, "name": w.name, "process": w.process, "joint": w.joint,
            "wps": w.wps, "welder": w.welder, "label": w.label(),
        } for w in (self.welds[i] for i in self.order)]
        return out


def _num(d: Dict[str, Any], key: str, default: Any = None) -> float:
    v = d.get(key, default)
    if v is None:
        raise LayoutError(f"missing '{key}' in {d}")
    return float(v)


def _expand_station(spec: Dict[str, Any]) -> Station:
    sid = str(spec.get("id", "")).strip()
    if not sid or "-" in sid:
        # The dash is the weld-id separator: "P-1" would make "P-1-2" ambiguous.
        raise LayoutError(f"station id must be non-empty with no '-': {spec}")
    kind = spec.get("type")
    if kind not in TYPES:
        raise LayoutError(f"station {sid}: type must be one of {TYPES}, got {kind!r}")
    axis, face = spec.get("axis"), spec.get("face")
    if axis not in ("x", "z"):
        raise LayoutError(f"station {sid}: axis must be 'x' or 'z', got {axis!r}")
    if face not in FACES:
        raise LayoutError(f"station {sid}: face must be one of {list(FACES)}")
    if face[1] == axis:
        raise LayoutError(f"station {sid}: face {face} runs ALONG the {axis} axis; "
                          "the AMR inspects a workpiece from its long side")
    length = _num(spec, "length")
    count_key = {"pipe": "joints", "beam": "stiffeners", "plate": "segments"}[kind]
    count = int(_num(spec, count_key))
    across = {"pipe": PIPE_ACROSS_M, "beam": BEAM_ACROSS_M}.get(kind) or _num(spec, "width")
    if length <= 0 or across <= 0 or count < 1:
        raise LayoutError(f"station {sid}: sizes and {count_key} must be positive")
    s = Station(id=sid, type=kind, axis=axis, face=face, x=_num(spec, "x"), z=_num(spec, "z"),
                length=length, across=across, count=count)
    if axis == "x":
        s.x0, s.x1, s.z0, s.z1 = s.x, s.x + length, s.z, s.z + across
    else:
        s.x0, s.x1, s.z0, s.z1 = s.x, s.x + across, s.z, s.z + length

    if kind == "plate":
        seg = length / count
        s.welds_at = [round((k + 0.5) * seg, 4) for k in range(count)]
    else:
        # Joints / stiffeners evenly spaced, none at the very ends.
        s.welds_at = [round(length * (k + 1) / (count + 1), 4) for k in range(count)]
    if kind == "pipe":
        # A stand near each end and one midway between neighbouring joints.
        mids = [(a + b) / 2 for a, b in zip(s.welds_at, s.welds_at[1:])]
        s.stands_at = [round(v, 4) for v in [0.35] + mids + [length - 0.35]]
    elif kind == "beam":
        s.stands_at = [round(v, 4) for v in (0.5, length / 2, length - 0.5)]

    nx, nz = FACES[face]
    half = across / 2 + SCAN_STANDOFF_M
    for k, along in enumerate(s.welds_at, start=1):
        if axis == "x":
            cx, cz = s.x0 + along, (s.z0 + s.z1) / 2
        else:
            cx, cz = (s.x0 + s.x1) / 2, s.z0 + along
        if kind == "pipe":
            a_, c_, y, h = PIPE_SEG_M, PIPE_OD_M + 0.08, PIPE_STAND_H_M - 0.04, PIPE_OD_M + 0.08
        elif kind == "beam":
            a_, c_, y, h = BEAM_SEG_M, BEAM_FLANGE_M + 0.06, BEAM_DUNNAGE_H_M, BEAM_DEPTH_M + 0.02
        else:
            a_, c_, y, h = length / count - PLATE_SEG_GAP_M, PLATE_SEG_ACROSS_M, 0.0, 0.06
        sx, sz = (a_, c_) if axis == "x" else (c_, a_)
        s.welds.append(Weld(
            id=f"{sid}-{k}", station=sid, type=kind, zone="", n=k,
            x=round(cx, 4), y=round(y, 4), z=round(cz, 4),
            sx=round(sx, 4), sy=round(h, 4), sz=round(sz, 4),
            scan_x=round(cx + nx * half, 4), scan_z=round(cz + nz * half, 4), face=face))
    return s


def _decor_box(d: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """The floor footprint of one decor item, for overlap checks and routes."""
    t = d.get("type")
    if t == "cylinders":
        n = int(d.get("n", 3))
        x, z = _num(d, "x"), _num(d, "z")
        half_w = 0.17 * n + 0.05
        return (x - half_w, z - 0.3, x + half_w, z + 0.3)
    if t == "bench":
        x, z = _num(d, "x"), _num(d, "z")
        a, c = (0.95, 0.42) if d.get("axis", "x") == "x" else (0.42, 0.95)
        return (x - a, z - c, x + a, z + c)
    if t == "screen":
        return (_num(d, "x0"), _num(d, "z0"), _num(d, "x1"), _num(d, "z1"))
    raise LayoutError(f"unknown decor type: {d}")


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _zone_of(zones: List[Dict[str, Any]], x: float, z: float) -> str:
    hits = [str(zn["id"]) for zn in zones
            if zn["x0"] <= x < zn["x1"] and zn["z0"] <= z < zn["z1"]]
    return hits[0] if len(hits) == 1 else ""


def _gap(box, x: float, z: float) -> float:
    """Distance from a point to an axis-aligned box, 0 inside it."""
    dx = max(box[0] - x, 0.0, x - box[2])
    dz = max(box[1] - z, 0.0, z - box[3])
    return (dx * dx + dz * dz) ** 0.5


def load(path: str = DEFAULT_LAYOUT) -> WeldLayout:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    raw = json.loads(text)
    floor = raw.get("floor") or {}
    w, d = _num(floor, "w"), _num(floor, "d")
    zones = raw.get("zones") or []
    for zn in zones:
        for k in ("x0", "z0", "x1", "z1"):
            zn[k] = _num(zn, k)
    for door in raw.get("doors", []) or []:
        if door.get("wall") not in WALLS:
            raise LayoutError(f"door on unknown wall: {door}")

    stations: List[Station] = []
    for spec in raw.get("stations", []):
        s = _expand_station(spec)
        if s.x0 < 0 or s.z0 < 0 or s.x1 > w or s.z1 > d:
            raise LayoutError(f"station {s.id} [{s.x0:.2f}..{s.x1:.2f}] x "
                              f"[{s.z0:.2f}..{s.z1:.2f}] leaves the {w} x {d} m floor")
        s.zone = _zone_of(zones, (s.x0 + s.x1) / 2, (s.z0 + s.z1) / 2)
        if not s.zone:
            raise LayoutError(f"station {s.id}: its centre is not in exactly one zone")
        for other in stations:
            if other.id == s.id:
                raise LayoutError(f"station id {s.id} is used twice")
            if _overlap((other.x0, other.z0, other.x1, other.z1), (s.x0, s.z0, s.x1, s.z1)):
                raise LayoutError(f"stations {other.id} and {s.id} overlap")
        for wd in s.welds:
            wd.zone = s.zone
        stations.append(s)
    if not stations:
        raise LayoutError("a weld bay with no workpieces has nothing to inspect")

    obstacles = [(s.x0, s.z0, s.x1, s.z1) for s in stations]
    for item in raw.get("decor", []) or []:
        box = _decor_box(item)
        for s in stations:
            if _overlap(box, (s.x0, s.z0, s.x1, s.z1)):
                raise LayoutError(f"decor {item} overlaps station {s.id}")
        obstacles.append(tuple(round(v, 4) for v in box))

    ordered = [wd for s in stations for wd in s.welds]
    for wd in ordered:
        if not (SCAN_CLEAR_M <= wd.scan_x <= w - SCAN_CLEAR_M
                and SCAN_CLEAR_M <= wd.scan_z <= d - SCAN_CLEAR_M):
            raise LayoutError(f"weld {wd.id}: the AMR would have to stand at "
                              f"({wd.scan_x:.2f}, {wd.scan_z:.2f}), too close to a wall. "
                              "Is the station facing a wall?")
        for box in obstacles:
            if _gap(box, wd.scan_x, wd.scan_z) < SCAN_CLEAR_M:
                raise LayoutError(f"weld {wd.id}: its scan point ({wd.scan_x:.2f}, "
                                  f"{wd.scan_z:.2f}) is within {SCAN_CLEAR_M} m of "
                                  f"the footprint {box}")

    # The catalogue: one code per weld in round order, and the paperwork.
    cat = raw.get("catalogue", {}) or {}
    prefix, start = str(cat.get("prefix", "WLD-")), int(cat.get("start", 30001))
    welders = list(cat.get("welders") or ["W-01"])
    rng = random.Random(int(cat.get("seed", 9)))
    station_welder = {s.id: welders[rng.randrange(len(welders))] for s in stations}
    for i, wd in enumerate(ordered):
        k = KIND[wd.type]
        wd.code = f"{prefix}{start + i}"
        wd.name = f"{k['name']} {wd.n}"
        wd.process, wd.joint, wd.wps = k["process"], k["joint"], k["wps"]
        wd.welder = station_welder[wd.station]

    # The demo condition, fixed by its seed so a reset always tells the same
    # story. Drawn per weld in round order.
    insp = raw.get("inspection", {}) or {}
    rate = float(insp.get("defect_rate", 0.15))
    if not 0.0 <= rate <= 1.0:
        raise LayoutError(f"inspection.defect_rate must be in [0, 1], got {rate}")
    defects = insp.get("defects") or {}
    rng = random.Random(int(insp.get("seed", 4)))
    for wd in ordered:
        bad = rng.random() < rate
        pool = list(defects.get(wd.type) or ["Defect"])
        pick = pool[rng.randrange(len(pool))]
        wd.truth, wd.defect = ("fail", pick) if bad else ("pass", "")

    by_code: Dict[str, Weld] = {}
    for wd in ordered:
        if wd.code in by_code:
            raise LayoutError(f"code {wd.code} maps to both {by_code[wd.code].id} and {wd.id}")
        by_code[wd.code] = wd

    # PREFILL: what the previous shift already inspected, the first fraction
    # of the round, so the opening shot shows progress and some defects.
    pf = raw.get("prefill", {}) or {}
    frac = float(pf.get("fraction", 0.0))
    if not 0.0 <= frac <= 1.0:
        raise LayoutError(f"prefill.fraction must be in [0, 1], got {frac}")
    prefill = [wd.id for wd in ordered[:int(round(frac * len(ordered)))]]

    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return WeldLayout(raw=raw, stations=stations, welds={wd.id: wd for wd in ordered},
                      by_code=by_code, prefill=prefill, obstacles=obstacles, digest=digest)


def main() -> int:
    ap = argparse.ArgumentParser(description="expand and check the weld twin layout")
    ap.add_argument("--layout", default=DEFAULT_LAYOUT)
    ap.add_argument("--codes", action="store_true",
                    help="print every code, the weld it is, and its demo condition")
    a = ap.parse_args()
    lay = load(a.layout)
    n = len(lay.welds)
    bad = [wd for wd in lay.welds.values() if wd.truth == "fail"]
    pre = set(lay.prefill)
    print(f"{lay.raw.get('name', 'layout')}: {len(lay.stations)} workpieces, {n} welds, "
          f"{len(pre)} inspected at the start, {len(bad)} with a demo defect "
          f"({sum(1 for wd in bad if wd.id in pre)} of them already found), digest {lay.digest}")
    for zn in lay.raw.get("zones", []):
        z = [wd for wd in lay.welds.values() if wd.zone == str(zn["id"])]
        print(f"  zone {zn['id']} {zn.get('title', ''):12s} {len(z):3d} welds")
    if a.codes:
        for wid in lay.order:
            wd = lay.welds[wid]
            print(f"  {wd.code:10s} {wd.id:6s} {'done' if wid in pre else '    '} "
                  f"{wd.truth:4s} {wd.defect:22s} {wd.name}, {wd.label()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
