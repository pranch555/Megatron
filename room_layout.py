"""room_layout.py - the demo lab room, expanded from a small JSON file into its
furniture, its four taped weld-inspection zones, the test coupons lying in
them, and the QR catalogue that maps a code to one coupon's weld.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python room_layout.py            # summary
    /mnt/ssd/tank_venv/bin/python room_layout.py --codes    # every code

WHAT THIS IS. The room twin (`twin_server.py`, `web/room/`) is a DRAWN copy of
a real 5.2 x 5.2 m lab room, defined by `web/room/demo_room.json`. Its live
job is WELD INSPECTION: the middle of the floor is divided into four zones
marked out with tape, each holding three test pieces (coupons), and the AMR
drives to each coupon's scan point, reads the QR tag beside it, and that weld
is recorded as PASS or DEFECT. This module is the one place that turns the
JSON into checked geometry, so the server that grades a read and the browser
that draws the coupon can never disagree about where `Z2-3` is. The browser
draws what `/api/room/layout` hands it and recomputes none of it.

THE SAME CONTRACT AS THE WELD BAY. The room speaks exactly weld_layout's
language: every weld is a `weld_layout.Weld` (subclassed only for its label),
the catalogue, the seeded demo condition and the prefill are built by the same
rules, and `to_json()` serves the weld bay's per-weld fields. That is what lets
twin_server grade a room read with the weld bay's WeldState and lets the page
reuse web/weld/weld_logic.js, rather than each growing a third copy that
would drift.

ONE CODE, ONE WELD. Every coupon's weld gets exactly one catalogue code
(WLD-31001.. in round order, clear of the weld bay's WLD-30001..30048; the
server refuses to start if two catalogues share a code). THE GRADE IS DEMO
DATA, as in the weld bay: each weld has a fixed seeded condition, and a scan
that carries no grade of its own is graded from it.

COORDINATES. Exactly the warehouse's (twin_layout.py): metres on the floor,
`x` right, `z` towards the viewer, `y` up, walls OUTSIDE [0, w] x [0, d]:

    north  z = 0      south  z = d      west  x = 0      east  x = w

A furniture `box` is an [x0, z0, x1, z1] footprint on that floor and a zone is
the same rectangle written as x0, z0, x1, z1. A weld's `at` is the centre of
its coupon; its box (`x, y, z, sx, sy, sz`) follows twin_layout.Slot: (x, z)
is the centre, `y` is the BOTTOM, and the sizes are in WORLD axes. Every
coupon here lies with its weld running along x. A door or wall item runs
`from` .. `to` along its wall: along x on the north and south walls, along z
on the west and east walls.

THE ROUND. Welds are listed in the order an inspection round visits them.
That order is the catalogue order, the order the demo button inspects in, and
the order the opening state was inspected in ("the previous shift got through
zone 1").

ZONES AND FURNITURE ARE BOTH OBSTACLES. A chair is not something the real AMR
could drive through, and a taped zone holds the coupons it is there to
inspect, so the AMR drives AROUND both: the page's route planner gets every
furniture box and every zone rectangle, and a scan point must stand clear of
all of them.

NOTHING HERE TOUCHES THE ROBOT. It is not the robot's map and nothing steers
on it; it is a drawing of a room for a manager to read.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import weld_layout

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LAYOUT = os.path.join(HERE, "web", "room", "demo_room.json")

WALLS = ("north", "south", "west", "east")
FACES = weld_layout.FACES

# A scan point (and the dock) must sit at least this far from every wall,
# every furniture box and every zone. The page's route planner
# (twin_logic.buildGrid) inflates each obstacle by `ui.inflate` on a grid of
# `ui.cell` cells; a point's own cell is free WHATEVER the grid alignment only
# when its gap is at least inflate + cell. This is the floor of that rule,
# not the rule itself: the room is small (0.5 m between the zones), so the
# grid check that matters lives in tests/js_room.mjs, which builds the page's
# own grid from the page's own `ui` numbers.
SCAN_CLEAR_M = 0.25
# Gaps are typed to the centimetre in the JSON, so a gap written as exactly
# SCAN_CLEAR_M must count as clear; this absorbs the subtraction's rounding.
EPS_M = 1e-9

# What each coupon kind is, for the card and the label. N in a name is the
# weld's number within its zone.
KIND = {
    "butt":   {"name": "Butt weld", "joint": "Butt, single-V",
               "process": "GTAW", "wps": "WPS-110"},
    "fillet": {"name": "Fillet weld", "joint": "T-joint fillet, 6 mm",
               "process": "GMAW", "wps": "WPS-210"},
    "lap":    {"name": "Lap weld", "joint": "Lap fillet, 5 mm",
               "process": "GMAW", "wps": "WPS-220"},
    "pipe":   {"name": "Pipe weld", "joint": "Butt, full penetration",
               "process": "GTAW", "wps": "WPS-101"},
}
TYPES = tuple(KIND)

# The weld's box, for an axis-x coupon: (sx, sz, y bottom, sy). It is what the
# page outlines, pulses and aims the scan beam at, so it hugs the bead rather
# than the whole coupon. A pipe's weld is a girth ring: thin along the pipe,
# wider than its 0.114 m OD across it, and lifted by the V-blocks under it.
WELD_BOX = {
    "butt":   (0.30, 0.06, 0.000, 0.030),
    "fillet": (0.30, 0.08, 0.000, 0.120),
    "lap":    (0.30, 0.06, 0.000, 0.040),
    "pipe":   (0.06, 0.14, 0.035, 0.140),
}
# The whole coupon's footprint (along x, along z), centred on `at`. Only for
# the checks below; the page draws the coupon from DIMS.
FOOTPRINT = {
    "butt":   (0.30, 0.20),
    "fillet": (0.30, 0.16),
    "lap":    (0.30, 0.21),
    "pipe":   (0.32, 0.16),
}
# Coupon dimensions, metres. Drawn by the page from these numbers, never
# retyped there.
DIMS = {
    "butt":   {"l": 0.30, "w": 0.095, "t": 0.012, "gap": 0.004},
    "fillet": {"l": 0.30, "base_w": 0.16, "web_h": 0.10, "t": 0.012},
    "lap":    {"l": 0.30, "w": 0.14, "overlap": 0.07, "t": 0.012},
    "pipe":   {"od": 0.114, "l": 0.32, "block_h": 0.05},
}


class LayoutError(ValueError):
    """The JSON describes something that cannot be built. Named, never
    guessed around (twin_layout.LayoutError): a coupon lying half outside its
    taped zone would draw fine and put a weld where nobody looks for it."""


Box = Tuple[float, float, float, float]


@dataclass
class Furniture:
    id: str
    type: str
    x0: float
    z0: float
    x1: float
    z1: float

    @property
    def box(self) -> Box:
        return (self.x0, self.z0, self.x1, self.z1)


@dataclass
class Coupon(weld_layout.Weld):
    """One coupon's weld. A weld_layout.Weld in every field the server and
    the page read, so WeldState grades it unchanged; only the label differs,
    because a room weld is named by its zone rather than by a workpiece."""
    zone_title: str = ""
    at_x: float = 0.0
    at_z: float = 0.0

    def label(self) -> str:
        return f"Zone {self.zone} · {self.zone_title} · coupon {self.n}"


@dataclass
class RoomLayout:
    raw: Dict[str, Any]
    furniture: List[Furniture]
    zones: List[Dict[str, Any]]
    # Insertion order IS the round order (dicts keep it), and `order` reads it.
    welds: Dict[str, Coupon]
    by_code: Dict[str, Coupon]
    prefill: List[str]
    obstacles: List[Box]
    digest: str

    @property
    def order(self) -> List[str]:
        """Weld ids in round order. Stable, so codes never move between runs."""
        return list(self.welds)

    def to_json(self) -> Dict[str, Any]:
        """What `/api/room/layout` serves. Everything the browser draws.

        `zones`, `furniture` and `wall_items` go out VERBATIM: the page draws
        tape, desks, monitors and whiteboards from them and this module does
        not need to understand a monitor to check a room. `obstacles` is every
        furniture box and then every zone rectangle as [x0, z0, x1, z1], for
        the page's route planner; `racks` and `stations` are empty so a planner
        or a drawing written for the other twins adds nothing of its own.

        The demo condition (`truth`, `defect`) is deliberately NOT sent: a
        viewer would see which welds are going to fail before the AMR got
        there. Only the inspection METHOD goes out, as in the weld bay."""
        out = {k: v for k, v in self.raw.items()
               if k not in ("catalogue", "prefill", "inspection", "welds")}
        out["kind"] = "room"
        out["digest"] = self.digest
        out["racks"] = []
        out["stations"] = []
        out["zones"] = self.raw.get("zones") or []
        out["furniture"] = self.raw.get("furniture") or []
        out["wall_items"] = self.raw.get("wall_items") or []
        out["obstacles"] = [list(b) for b in self.obstacles]
        out["inspection"] = {"method": (self.raw.get("inspection") or {}).get(
            "method", "Visual (VT)")}
        out["dims"] = DIMS
        out["welds"] = [{
            "id": w.id, "station": w.station, "type": w.type, "zone": w.zone, "n": w.n,
            "x": w.x, "y": w.y, "z": w.z, "sx": w.sx, "sy": w.sy, "sz": w.sz,
            "scan": [w.scan_x, w.scan_z], "face": w.face,
            "code": w.code, "name": w.name, "process": w.process, "joint": w.joint,
            "wps": w.wps, "welder": w.welder, "label": w.label(),
            "at": [w.at_x, w.at_z],
        } for w in (self.welds[i] for i in self.order)]
        # A copy, so a caller that edits the served dict cannot reach back
        # into `raw` (or DIMS) and change what the next caller is served.
        return copy.deepcopy(out)


def _num(d: Dict[str, Any], key: str, default: Any = None) -> float:
    v = d.get(key, default)
    if v is None:
        raise LayoutError(f"missing '{key}' in {d}")
    try:
        return float(v)
    except (TypeError, ValueError):
        raise LayoutError(f"'{key}' must be a number in {d}") from None


def _numbers(d: Dict[str, Any], key: str, n: int) -> List[float]:
    v = d.get(key)
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise LayoutError(f"'{key}' must be a list of {n} numbers in {d}")
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        raise LayoutError(f"'{key}' must be a list of {n} numbers in {d}") from None


def _rect(x0: float, z0: float, x1: float, z1: float, what: str,
          w: float, depth: float) -> Box:
    """A footprint checked to be a real rectangle ON the floor. Touching the
    wall is fine (a desk stands against it); crossing it is not, because the
    planner would treat the part outside as floor."""
    if not (x0 < x1 and z0 < z1):
        raise LayoutError(f"{what}: {[x0, z0, x1, z1]} is not [x0, z0, x1, z1] "
                          "with x0 < x1 and z0 < z1")
    if x0 < 0 or z0 < 0 or x1 > w or z1 > depth:
        raise LayoutError(f"{what}: [{x0:.2f}..{x1:.2f}] x [{z0:.2f}..{z1:.2f}] "
                          f"leaves the {w} x {depth} m floor")
    return (x0, z0, x1, z1)


def _overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    """Strictly overlapping. Two boxes that only share an edge do not: a
    cabinet may stand flush against a desk."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(inner: Sequence[float], outer: Sequence[float]) -> bool:
    return (inner[0] >= outer[0] - EPS_M and inner[1] >= outer[1] - EPS_M
            and inner[2] <= outer[2] + EPS_M and inner[3] <= outer[3] + EPS_M)


def _gap(box: Sequence[float], x: float, z: float) -> float:
    """Distance from a point to an axis-aligned box, 0 inside it."""
    dx = max(box[0] - x, 0.0, x - box[2])
    dz = max(box[1] - z, 0.0, z - box[3])
    return (dx * dx + dz * dz) ** 0.5


def _on_wall(item: Dict[str, Any], what: str, w: float, depth: float) -> None:
    """A door or wall item names a real wall and lies within its length.
    The north and south walls run along x (length w), the west and east walls
    along z (length d)."""
    wall = item.get("wall")
    if wall not in WALLS:
        raise LayoutError(f"{what} on unknown wall {wall!r}: {item}")
    a, b = _num(item, "from"), _num(item, "to")
    length = w if wall in ("north", "south") else depth
    if not (0.0 <= a < b <= length):
        raise LayoutError(f"{what} on the {wall} wall runs {a:.2f}..{b:.2f}, which is "
                          f"not inside that wall's 0..{length} m")


def _clear(x: float, z: float, what: str, w: float, depth: float,
           blocks: List[Tuple[str, Box]]) -> None:
    """A point the AMR has to stand on: on the floor and at least
    SCAN_CLEAR_M from every wall and every named box (furniture and zones)."""
    wall = min(x, w - x, z, depth - z)
    if wall < SCAN_CLEAR_M - EPS_M:
        raise LayoutError(f"{what} ({x:.2f}, {z:.2f}) is {max(wall, 0.0):.2f} m from a "
                          f"wall, under {SCAN_CLEAR_M} m (or off the floor)")
    for name, box in blocks:
        g = _gap(box, x, z)
        if g < SCAN_CLEAR_M - EPS_M:
            raise LayoutError(f"{what} ({x:.2f}, {z:.2f}) is {g:.2f} m from "
                              f"{name} {list(box)}, under {SCAN_CLEAR_M} m")


def _weld_number(wid: str) -> int:
    """N in "Z2-3": the weld's number within its zone, which names it."""
    head, _, tail = wid.rpartition("-")
    if not head or not tail.isdigit() or int(tail) < 1:
        raise LayoutError(f"weld id {wid!r} must end in '-<number>', e.g. 'Z2-3'")
    return int(tail)


def load(path: Optional[str] = None) -> RoomLayout:
    """Expand and check a room layout. `path` defaults to DEFAULT_LAYOUT,
    read at CALL time, so a caller (a test) can point the module at another
    file without every loader in the stack needing a path argument."""
    path = path or DEFAULT_LAYOUT
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    raw = json.loads(text)
    floor = raw.get("floor") or {}
    w, depth = _num(floor, "w"), _num(floor, "d")
    if w <= 0 or depth <= 0:
        raise LayoutError(f"floor must have a positive size, got {w} x {depth}")

    for door in raw.get("doors", []) or []:
        _on_wall(door, "door", w, depth)
    for item in raw.get("wall_items", []) or []:
        _on_wall(item, f"wall item {item.get('type', '?')}", w, depth)

    furniture: List[Furniture] = []
    for spec in raw.get("furniture", []) or []:
        fid = str(spec.get("id", "")).strip()
        if not fid:
            raise LayoutError(f"furniture needs an id: {spec}")
        box = _rect(*_numbers(spec, "box", 4), f"furniture {fid}", w, depth)
        fu = Furniture(id=fid, type=str(spec.get("type", "")), x0=box[0], z0=box[1],
                       x1=box[2], z1=box[3])
        for other in furniture:
            if other.id == fid:
                raise LayoutError(f"furniture id {fid} is used twice")
            if _overlap(other.box, fu.box):
                raise LayoutError(f"furniture {other.id} {list(other.box)} and "
                                  f"{fid} {list(fu.box)} overlap")
        furniture.append(fu)

    # ZONES: taped rectangles on the open floor. Each must be ON the floor and
    # clear of every desk and every other zone, or a coupon could be drawn
    # lying under a chair or in two zones at once.
    zones: List[Dict[str, Any]] = raw.get("zones") or []
    zone_box: Dict[str, Box] = {}
    for zn in zones:
        zid = str(zn.get("id", "")).strip()
        if not zid:
            raise LayoutError(f"zone needs an id: {zn}")
        if zid in zone_box:
            raise LayoutError(f"zone id {zid} is used twice")
        box = _rect(_num(zn, "x0"), _num(zn, "z0"), _num(zn, "x1"), _num(zn, "z1"),
                    f"zone {zid}", w, depth)
        for fu in furniture:
            if _overlap(fu.box, box):
                raise LayoutError(f"zone {zid} {list(box)} overlaps furniture "
                                  f"{fu.id} {list(fu.box)}")
        for oid, obox in zone_box.items():
            if _overlap(obox, box):
                raise LayoutError(f"zones {oid} {list(obox)} and {zid} {list(box)} overlap")
        zone_box[zid] = box
    if not zone_box:
        raise LayoutError("a room with no zones has nowhere to put a coupon")
    titles = {str(zn["id"]).strip(): str(zn.get("title", "")) for zn in zones}

    blocks = ([(f"furniture {fu.id}", fu.box) for fu in furniture]
              + [(f"zone {zid}", b) for zid, b in zone_box.items()])
    welds: Dict[str, Coupon] = {}
    feet: Dict[str, Box] = {}
    for spec in raw.get("welds", []) or []:
        wid = str(spec.get("id", "")).strip()
        if not wid:
            raise LayoutError(f"weld needs an id: {spec}")
        if wid in welds:
            raise LayoutError(f"weld id {wid} is used twice")
        n = _weld_number(wid)
        zid = str(spec.get("zone", "")).strip()
        if zid not in zone_box:
            raise LayoutError(f"weld {wid} is in unknown zone {zid!r} "
                              f"(zones are {sorted(zone_box)})")
        kind = spec.get("type")
        if kind not in KIND:
            raise LayoutError(f"weld {wid}: type must be one of {TYPES}, got {kind!r}")
        face = spec.get("face")
        if face not in FACES:
            raise LayoutError(f"weld {wid}: face must be one of {list(FACES)}, got {face!r}")
        ax, az = _numbers(spec, "at", 2)
        fx, fz = FOOTPRINT[kind]
        foot = (ax - fx / 2, az - fz / 2, ax + fx / 2, az + fz / 2)
        if not _inside(foot, zone_box[zid]):
            raise LayoutError(f"weld {wid}: its {kind} coupon "
                              f"{[round(v, 3) for v in foot]} is not inside zone {zid} "
                              f"{list(zone_box[zid])}")
        for oid, obox in feet.items():
            if _overlap(obox, foot):
                raise LayoutError(f"the coupons of welds {oid} and {wid} overlap")
        sx_, sz_ = _numbers(spec, "scan", 2)
        # `face` is the side the AMR inspects from, and the page turns the
        # tag and the AMR by it, so the scan point has to be on THAT side.
        nx, nz = FACES[face]
        if (sx_ - ax) * nx + (sz_ - az) * nz <= 0:
            raise LayoutError(f"weld {wid}: its scan point ({sx_:.2f}, {sz_:.2f}) is not "
                              f"on its {face} side")
        _clear(sx_, sz_, f"weld {wid}: its scan point", w, depth, blocks)
        bx, bz, by, bh = WELD_BOX[kind]
        welds[wid] = Coupon(
            id=wid, station=wid, type=kind, zone=zid, n=n,
            x=round(ax, 4), y=by, z=round(az, 4), sx=bx, sy=bh, sz=bz,
            scan_x=sx_, scan_z=sz_, face=face, zone_title=titles[zid],
            at_x=ax, at_z=az)
        feet[wid] = foot
    if not welds:
        raise LayoutError("a room with no welds has nothing to inspect")

    dock = raw.get("dock")
    if dock is not None:
        # The pretend AMR starts and ends every trip here, so it has to be a
        # place it can stand, by the same rule as a scan point.
        _clear(_num(dock, "x"), _num(dock, "z"), "the dock", w, depth, blocks)

    ordered = list(welds.values())
    # The catalogue: one code per weld in round order, and the paperwork.
    # The same rules as weld_layout, so a room weld reads like a bay weld.
    cat = raw.get("catalogue", {}) or {}
    prefix, start = str(cat.get("prefix", "WLD-")), int(cat.get("start", 31001))
    welders = list(cat.get("welders") or ["W-01"])
    rng = random.Random(int(cat.get("seed", 9)))
    by_code: Dict[str, Coupon] = {}
    for i, wd in enumerate(ordered):
        k = KIND[wd.type]
        wd.code = f"{prefix}{start + i}"
        wd.name = f"{k['name']} {wd.n}"
        wd.process, wd.joint, wd.wps = k["process"], k["joint"], k["wps"]
        # Per weld, not per workpiece as in the bay: each coupon is its own
        # piece of practice work, welded by whoever made it.
        wd.welder = welders[rng.randrange(len(welders))]
        if wd.code in by_code:
            raise LayoutError(f"code {wd.code} maps to both {by_code[wd.code].id} and {wd.id}")
        by_code[wd.code] = wd

    # The demo condition, fixed by its seed so a reset always tells the same
    # story. Drawn per weld in round order, exactly as weld_layout draws it.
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

    # PREFILL: what the previous shift already inspected, the first fraction
    # of the round, so the opening shot shows progress and maybe a defect.
    pf = raw.get("prefill", {}) or {}
    frac = float(pf.get("fraction", 0.0))
    if not 0.0 <= frac <= 1.0:
        raise LayoutError(f"prefill.fraction must be in [0, 1], got {frac}")
    prefill = [wd.id for wd in ordered[:int(round(frac * len(ordered)))]]

    # The digest names THIS file. A saved state from a different room would
    # grade the wrong welds, so the server resets rather than load one.
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return RoomLayout(raw=raw, furniture=furniture, zones=zones, welds=welds,
                      by_code=by_code, prefill=prefill,
                      obstacles=[fu.box for fu in furniture] + list(zone_box.values()),
                      digest=digest)


def main() -> int:
    ap = argparse.ArgumentParser(description="expand and check the room twin layout")
    ap.add_argument("--layout", default=DEFAULT_LAYOUT)
    ap.add_argument("--codes", action="store_true",
                    help="print every code, the weld it is, and its demo condition")
    a = ap.parse_args()
    lay = load(a.layout)
    n = len(lay.welds)
    bad = [wd for wd in lay.welds.values() if wd.truth == "fail"]
    pre = set(lay.prefill)
    print(f"{lay.raw.get('name', 'layout')}: {lay.raw['floor']['w']} x "
          f"{lay.raw['floor']['d']} m, {len(lay.furniture)} pieces of furniture, "
          f"{len(lay.zones)} zones, {n} welds, {len(pre)} inspected at the start, "
          f"{len(bad)} with a demo defect ({sum(1 for wd in bad if wd.id in pre)} of "
          f"them already found), digest {lay.digest}")
    for zn in lay.zones:
        z = [wd for wd in lay.welds.values() if wd.zone == str(zn["id"])]
        print(f"  zone {zn['id']} {zn.get('title', ''):14s} {len(z):3d} welds")
    if a.codes:
        for wid in lay.order:
            wd = lay.welds[wid]
            print(f"  {wd.code:10s} {wd.id:5s} {'done' if wid in pre else '    '} "
                  f"{wd.truth:4s} {wd.defect:22s} {wd.name}, {wd.label()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
