"""twin_layout.py - the demo warehouse, expanded from a small JSON file into
every rack, every slot and the QR catalogue that maps a code to a slot.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python twin_layout.py            # summary
    /mnt/ssd/tank_venv/bin/python twin_layout.py --codes    # every code

WHAT THIS IS. The digital twin (`twin_server.py`, `web/twin/`) is a DRAWN
warehouse, not a captured one: walls, zones and racks come from
`web/twin/demo_warehouse.json`, and the only thing the robot contributes is
"I read QR code X". This module is the one place that turns the JSON into
geometry, so the server that validates a scan and the browser that draws the
box can never disagree about where slot `B2-03-2` is. The browser does NOT
recompute any of it; it draws what `/api/layout` hands it.

ONE CODE, ONE SLOT. Every slot on every rack gets exactly one catalogue code.
Scanning it either FILLS an empty slot (the box slides in) or VERIFIES a slot
that was already stocked (its tag turns green). A code that is not in the
catalogue is REJECTED and shown as rejected, never silently dropped, because
"the robot read something and nothing happened" is indistinguishable from
"the robot read nothing".

COORDINATES. Metres, on the floor plane: `x` to the right, `z` towards the
viewer, `y` up. They map straight onto three.js, which is why they are named
x and z rather than x and y. Walls are OUTSIDE the floor rectangle
[0, w] x [0, d]:

    north  z = 0      south  z = d      west  x = 0      east  x = w

A rack is given by its MINIMUM corner, the axis its bays run along, and the
side it is loaded from (`face`). Bays are numbered 1.. along increasing axis
coordinate and levels 1.. from the floor up.

NOTHING HERE TOUCHES THE ROBOT. It is not the robot's map, it is not in any
frame the robot knows, and nothing steers on it. The demo warehouse is
deliberately fictional (Pranav, 2026-09-29: "for now it does not have to
depict a real thing").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LAYOUT = os.path.join(HERE, "web", "twin", "demo_warehouse.json")

# Height of the bottom beam: level 1's shelf top sits this far off the floor.
BASE_H_M = 0.12
# Box size relative to the slot. A box that fills its slot exactly z-fights
# the shelf and the uprights; these leave a visible gap on every side, which
# is also what a real rack looks like.
BOX_ALONG_GAP_M = 0.22        # bay width minus this
BOX_ACROSS_GAP_M = 0.20       # rack depth minus this
BOX_HEIGHT_FRAC = 0.62        # of the level height
# Where the AMR stands to read a slot: this far out from the rack FACE, in
# the aisle. The demo aisles are 2.05 m, so 0.85 m leaves 1.2 m behind it.
SCAN_STANDOFF_M = 0.85

FACES = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+z": (0.0, 1.0), "-z": (0.0, -1.0)}
WALLS = ("north", "south", "west", "east")


class LayoutError(ValueError):
    """The JSON describes something that cannot be built. Named, never
    guessed around: a rack that overlaps a wall would draw fine and route
    the AMR through it."""


@dataclass
class Slot:
    id: str
    rack: str
    bay: int
    level: int
    # Centre of the box's BOTTOM face, so a box of any height stands on the
    # shelf without the caller knowing the shelf height.
    x: float
    y: float
    z: float
    # Box size in WORLD axes (sx along x, sz along z), already rotated for
    # the rack's axis, so the renderer never has to know which way it runs.
    sx: float
    sy: float
    sz: float
    scan_x: float
    scan_z: float
    face: str
    code: str = ""
    name: str = ""
    category: str = ""

    def label(self) -> str:
        return f"Rack {self.rack} · Bay {self.bay} · Level {self.level}"


@dataclass
class Rack:
    id: str
    x: float
    z: float
    axis: str
    face: str
    bays: int
    levels: int
    bay_w: float
    depth: float
    level_h: float
    x0: float = 0.0
    x1: float = 0.0
    z0: float = 0.0
    z1: float = 0.0
    height: float = 0.0
    slots: List[Slot] = field(default_factory=list)


@dataclass
class Layout:
    raw: Dict[str, Any]
    racks: List[Rack]
    slots: Dict[str, Slot]
    by_code: Dict[str, Slot]
    prefill: List[str]
    digest: str

    @property
    def order(self) -> List[str]:
        """Slot ids in catalogue order (rack order in the file, then bay,
        then level). Stable, so codes never move between runs."""
        return [s.id for r in self.racks for s in r.slots]

    def to_json(self) -> Dict[str, Any]:
        """What `/api/layout` serves. Everything the browser draws."""
        out = {k: v for k, v in self.raw.items()
               if k not in ("racks", "catalogue", "prefill")}
        out["digest"] = self.digest
        out["racks"] = [{
            "id": r.id, "axis": r.axis, "face": r.face, "bays": r.bays,
            "levels": r.levels, "bay_w": r.bay_w, "depth": r.depth,
            "level_h": r.level_h, "base_h": BASE_H_M, "height": r.height,
            "x0": r.x0, "x1": r.x1, "z0": r.z0, "z1": r.z1,
        } for r in self.racks]
        out["slots"] = [{
            "id": s.id, "rack": s.rack, "bay": s.bay, "level": s.level,
            "x": s.x, "y": s.y, "z": s.z, "sx": s.sx, "sy": s.sy, "sz": s.sz,
            "scan": [s.scan_x, s.scan_z], "face": s.face,
            "code": s.code, "name": s.name, "category": s.category,
            "label": s.label(),
        } for s in (self.slots[i] for i in self.order)]
        return out


def _num(d: Dict[str, Any], key: str, default: Any = None) -> float:
    v = d.get(key, default)
    if v is None:
        raise LayoutError(f"missing '{key}' in {d}")
    return float(v)


def _expand_rack(spec: Dict[str, Any], defaults: Dict[str, Any]) -> Rack:
    d = dict(defaults)
    d.update(spec)
    rid = str(d.get("id", "")).strip()
    if not rid or "-" in rid:
        # The dash is the slot-id separator. "A-1" as a rack would make
        # "A-1-03-2" ambiguous to anyone reading one back.
        raise LayoutError(f"rack id must be non-empty with no '-': {spec}")
    axis = d.get("axis")
    face = d.get("face")
    if axis not in ("x", "z"):
        raise LayoutError(f"rack {rid}: axis must be 'x' or 'z', got {axis!r}")
    if face not in FACES:
        raise LayoutError(f"rack {rid}: face must be one of {list(FACES)}")
    if face[1] == axis:
        raise LayoutError(f"rack {rid}: face {face} runs ALONG the {axis} "
                          "axis; a rack is loaded from its long side")
    r = Rack(id=rid, x=_num(d, "x"), z=_num(d, "z"), axis=axis, face=face,
             bays=int(_num(d, "bays")), levels=int(_num(d, "levels")),
             bay_w=_num(d, "bay_w"), depth=_num(d, "depth"),
             level_h=_num(d, "level_h"))
    if r.bays < 1 or r.levels < 1 or min(r.bay_w, r.depth, r.level_h) <= 0:
        raise LayoutError(f"rack {rid}: sizes must be positive")
    length = r.bays * r.bay_w
    if axis == "x":
        r.x0, r.x1, r.z0, r.z1 = r.x, r.x + length, r.z, r.z + r.depth
    else:
        r.x0, r.x1, r.z0, r.z1 = r.x, r.x + r.depth, r.z, r.z + length
    r.height = BASE_H_M + r.levels * r.level_h

    nx, nz = FACES[face]
    along_box = r.bay_w - BOX_ALONG_GAP_M
    across_box = r.depth - BOX_ACROSS_GAP_M
    h_box = r.level_h * BOX_HEIGHT_FRAC
    for bay in range(1, r.bays + 1):
        along = (bay - 0.5) * r.bay_w
        for level in range(1, r.levels + 1):
            y = BASE_H_M + (level - 1) * r.level_h
            if axis == "x":
                cx, cz = r.x0 + along, (r.z0 + r.z1) / 2
                sx, sz = along_box, across_box
            else:
                cx, cz = (r.x0 + r.x1) / 2, r.z0 + along
                sx, sz = across_box, along_box
            # The standoff is measured from the FACE, not the centre, so a
            # deeper rack does not push the AMR into it.
            half = r.depth / 2 + SCAN_STANDOFF_M
            r.slots.append(Slot(
                id=f"{rid}-{bay:02d}-{level}", rack=rid, bay=bay, level=level,
                x=round(cx, 4), y=round(y, 4), z=round(cz, 4),
                sx=round(sx, 4), sy=round(h_box, 4), sz=round(sz, 4),
                scan_x=round(cx + nx * half, 4), scan_z=round(cz + nz * half, 4),
                face=face))
    return r


def _overlaps(a: Rack, b: Rack) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.z0 < b.z1 and b.z0 < a.z1


def _check_bounds(r: Rack, w: float, d: float) -> None:
    if r.x0 < 0 or r.z0 < 0 or r.x1 > w or r.z1 > d:
        raise LayoutError(f"rack {r.id} [{r.x0:.2f}..{r.x1:.2f}] x "
                          f"[{r.z0:.2f}..{r.z1:.2f}] leaves the {w} x {d} m "
                          "floor")
    for s in r.slots:
        if not (0 <= s.scan_x <= w and 0 <= s.scan_z <= d):
            raise LayoutError(f"slot {s.id}: the AMR would have to stand at "
                              f"({s.scan_x:.2f}, {s.scan_z:.2f}), off the "
                              "floor. Is the rack facing a wall?")


def _catalogue(raw: Dict[str, Any], slots: List[Slot]) -> None:
    """Give every slot its code, name and category, in slot order.

    An explicit `catalogue.items` list of {code, name, slot} wins for the
    slots it names; every other slot gets `prefix + (start + index)` and a
    product name drawn from `catalogue.names` with a FIXED seed, so the same
    file always prints the same labels.
    """
    cat = raw.get("catalogue", {}) or {}
    prefix = str(cat.get("prefix", "SKU-"))
    start = int(cat.get("start", 10001))
    names = list(cat.get("names") or [["Item", "General"]])
    rng = random.Random(int(cat.get("seed", 7)))
    explicit = {str(e["slot"]): e for e in cat.get("items", []) or []}
    for i, s in enumerate(slots):
        n = names[rng.randrange(len(names))]
        name, category = (n[0], n[1]) if isinstance(n, (list, tuple)) else (str(n), "")
        e = explicit.get(s.id)
        s.code = str(e["code"]) if e else f"{prefix}{start + i}"
        s.name = str(e.get("name", name)) if e else name
        s.category = str(e.get("category", category)) if e else category


def load(path: str = DEFAULT_LAYOUT) -> Layout:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    raw = json.loads(text)
    floor = raw.get("floor") or {}
    w, d = _num(floor, "w"), _num(floor, "d")
    defaults = raw.get("rack_defaults", {}) or {}

    racks: List[Rack] = []
    for spec in raw.get("racks", []):
        r = _expand_rack(spec, defaults)
        _check_bounds(r, w, d)
        for other in racks:
            if other.id == r.id:
                raise LayoutError(f"rack id {r.id} is used twice")
            if _overlaps(other, r):
                raise LayoutError(f"racks {other.id} and {r.id} overlap")
        racks.append(r)
    if not racks:
        raise LayoutError("a warehouse with no racks has nothing to fill")

    ordered = [s for r in racks for s in r.slots]
    _catalogue(raw, ordered)
    slots = {s.id: s for s in ordered}
    by_code: Dict[str, Slot] = {}
    for s in ordered:
        if s.code in by_code:
            raise LayoutError(f"code {s.code} maps to both "
                              f"{by_code[s.code].id} and {s.id}")
        by_code[s.code] = s

    for zone in raw.get("zones", []) or []:
        for k in ("x0", "z0", "x1", "z1"):
            _num(zone, k)
    for door in raw.get("doors", []) or []:
        if door.get("wall") not in WALLS:
            raise LayoutError(f"door on unknown wall: {door}")

    # PREFILL: the stock already on the shelves when the demo starts, so the
    # opening shot is a warehouse and not a room of empty frames. Chosen with
    # a fixed seed, so a reset always restores the same picture.
    pf = raw.get("prefill", {}) or {}
    frac = float(pf.get("fraction", 0.0))
    if not 0.0 <= frac <= 1.0:
        raise LayoutError(f"prefill.fraction must be in [0, 1], got {frac}")
    rng = random.Random(int(pf.get("seed", 11)))
    ids = [s.id for s in ordered]
    prefill = sorted(rng.sample(ids, int(round(frac * len(ids)))),
                     key=ids.index)

    # The digest names THIS geometry. A saved state from a different layout
    # would put boxes on slots that no longer exist, so the server resets
    # rather than loading one (see twin_server.TwinState.load).
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return Layout(raw=raw, racks=racks, slots=slots, by_code=by_code,
                  prefill=prefill, digest=digest)


def main() -> int:
    ap = argparse.ArgumentParser(description="expand and check the twin layout")
    ap.add_argument("--layout", default=DEFAULT_LAYOUT)
    ap.add_argument("--codes", action="store_true",
                    help="print every code and the slot it fills")
    a = ap.parse_args()
    lay = load(a.layout)
    n = len(lay.slots)
    print(f"{lay.raw.get('name', 'layout')}: {len(lay.racks)} racks, {n} slots, "
          f"{len(lay.prefill)} prefilled ({100.0 * len(lay.prefill) / n:.0f}%), "
          f"digest {lay.digest}")
    if a.codes:
        pre = set(lay.prefill)
        for sid in lay.order:
            s = lay.slots[sid]
            print(f"  {s.code:12s} {s.id:10s} {'stock' if sid in pre else 'empty':5s} "
                  f"{s.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
