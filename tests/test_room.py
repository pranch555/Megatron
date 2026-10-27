"""The room twin: four taped zones of weld coupons, inspected under EXACTLY the
weld bay's contract. Layout, what a read means, the shared server, the labels,
the fake scanner, and the page's logic.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_room.py

WHAT IS PINNED, in the order a read travels:

    1  the layout: 4 zones of 3 coupons, one code each and none shared with
       the weld bay, every scan point clear of walls, furniture AND zones,
       the weld bay's per-weld fields served with no demo condition, and
       every malformed room REFUSED by name
    2  what a read MEANS: the weld bay's rules (pass, defect, re-inspection,
       a sent grade winning, unknown kept), persisted, reset to exactly the
       previous shift's work, with every event saying twin "room"
    3  the server over real HTTP: ONE /api/scan routed by catalogue across
       THREE twins (a WLD-310xx code to the room only, a WLD-300xx code to the
       weld bay only), ONE AMR in all three, separate event streams, the
       token, traversal, labels, and the fake scanner through the real POST
    4  the page's logic under node: the room page reuses web/weld/weld_logic.js,
       and the pretend AMR must be able to DRIVE the room on the page's grid

Every expected number is computed from web/room/demo_room.json itself, or
from the spec tables below, never from the module under test, so moving a
desk in the file cannot make this suite lie.

NO REAL CAMERA AND NO BROWSER. The 3D page is not drawn here.
"""

from __future__ import annotations

import http.client as httpclient
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import room_layout as RL          # noqa: E402
import twin_layout as TL          # noqa: E402
import twin_server as TS          # noqa: E402
import weld_layout as WL          # noqa: E402

# The weld bay's contract, which the room must speak word for word.
ITEM_KEYS = {"state", "defect", "t", "first", "source", "graded_by", "n"}
EVENT_KEYS = {"rev", "twin", "result", "reinspect", "code", "source", "t",
              "weld", "name", "label", "zone", "station", "type", "grade",
              "defect", "graded_by", "item"}
BASE_EVENT_KEYS = {"rev", "twin", "result", "reinspect", "code", "source", "t"}
SNAP_KEYS = {"rev", "digest", "items", "feed", "counts", "amr", "stats"}

# The spec the room was asked for, written out here independently of
# room_layout so the module is checked against it rather than against itself.
SPEC_KIND = {   # name, joint, process, wps
    "butt":   ("Butt weld", "Butt, single-V", "GTAW", "WPS-110"),
    "fillet": ("Fillet weld", "T-joint fillet, 6 mm", "GMAW", "WPS-210"),
    "lap":    ("Lap weld", "Lap fillet, 5 mm", "GMAW", "WPS-220"),
    "pipe":   ("Pipe weld", "Butt, full penetration", "GTAW", "WPS-101"),
}
SPEC_BOX = {    # sx, sz, y (bottom), sy
    "butt": (0.30, 0.06, 0.000, 0.030), "fillet": (0.30, 0.08, 0.000, 0.120),
    "lap": (0.30, 0.06, 0.000, 0.040), "pipe": (0.06, 0.14, 0.035, 0.140),
}
SPEC_FOOT = {"butt": (0.30, 0.20), "fillet": (0.30, 0.16), "lap": (0.30, 0.21),
             "pipe": (0.32, 0.16)}
SPEC_DIMS = {"butt": {"l": 0.30, "w": 0.095, "t": 0.012, "gap": 0.004},
             "fillet": {"l": 0.30, "base_w": 0.16, "web_h": 0.10, "t": 0.012},
             "lap": {"l": 0.30, "w": 0.14, "overlap": 0.07, "t": 0.012},
             "pipe": {"od": 0.114, "l": 0.32, "block_h": 0.05}}
SCAN_CLEAR = 0.25


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def http(method, url, body=None, headers=None, timeout=5.0, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def jget(url):
    code, body = http("GET", url)
    return json.loads(body) if code == 200 else {}


def raw_get(port, path):
    """One GET that does NOT follow redirects, so a 301 can be seen."""
    c = httpclient.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        c.request("GET", path)
        r = c.getresponse()
        r.read()
        return r.status, r.getheader("Location")
    finally:
        c.close()


def sse_events(url, n, timeout=8.0):
    """Read the first n events off a Server-Sent Events stream."""
    out, cur = [], {}
    with urllib.request.urlopen(url, timeout=timeout) as r:
        while len(out) < n:
            line = r.readline().decode().rstrip("\n")
            if line.startswith("event: "):
                cur["event"] = line[7:]
            elif line.startswith("data: "):
                cur["data"] = json.loads(line[6:])
            elif line == "" and cur:
                out.append(cur)
                cur = {}
    return out


def listen(url, n, into, key):
    def run():
        try:
            into[key] = sse_events(url, n)
        except Exception as e:                  # noqa: BLE001
            into[key] = [{"event": "error", "data": {"error": str(e)}}]
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def box_gap(box, x, z):
    """Distance from a point to an axis-aligned [x0, z0, x1, z1] box, written
    out here rather than borrowed, so the clearance is checked independently
    of the code that promises it."""
    dx = max(box[0] - x, 0.0, x - box[2])
    dz = max(box[1] - z, 0.0, z - box[3])
    return (dx * dx + dz * dz) ** 0.5


def main() -> int:                                            # noqa: C901
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    tmp = tempfile.mkdtemp(prefix="room_test_")
    raw = json.loads(open(RL.DEFAULT_LAYOUT, encoding="utf-8").read())
    rl = RL.load()
    lay = TL.load()
    wl = WL.load()
    servers = []
    procs = []

    def serve(*args, **kw):
        # No console unless a test names one: the default is the machine's own
        # :8080, and a live AMR there puts its real pose on the room's stream
        # (CLAUDE.md 36), which is not what these checks are about.
        kw.setdefault("console", "")
        s = TS.TwinServer(*args, **kw).start()
        servers.append(s)
        return s

    try:
        # -- 1. the layout ----------------------------------------------------
        fw, fd = raw["floor"]["w"], raw["floor"]["d"]
        zrect = {z["id"]: (z["x0"], z["z0"], z["x1"], z["z1"]) for z in raw["zones"]}
        per_zone = {}
        for w in rl.welds.values():
            per_zone[w.zone] = per_zone.get(w.zone, 0) + 1
        check("the demo room expands to 4 zones of 3 welds, 12 welds in the file's order",
              len(rl.zones) == 4 and len(rl.welds) == 12 == len(raw["welds"])
              and rl.order == [w["id"] for w in raw["welds"]]
              and per_zone == {z["id"]: 3 for z in raw["zones"]},
              f"{len(rl.zones)} zones, {per_zone}")
        codes = [rl.welds[i].code for i in rl.order]
        cat = raw["catalogue"]
        want = [f"{cat['prefix']}{cat['start'] + i}" for i in range(len(raw["welds"]))]
        check("ONE CODE, ONE WELD: prefix + (start + i) in ROUND order, unique, mapping back",
              codes == want and codes[0] == "WLD-31001" and codes[-1] == "WLD-31012"
              and len(set(codes)) == 12 and all(rl.by_code[w.code] is w for w in rl.welds.values()),
              f"{codes[0]} .. {codes[-1]}")
        shared = sorted(set(rl.by_code) & (set(wl.by_code) | set(lay.by_code)))
        check("the room's codes share NOTHING with the weld bay's WLD-30001..30048 or the "
              "warehouse, so the server's clash check passes",
              not shared and TS.catalogue_clash(lay, wl, rl) == [], str(shared))
        again = RL.load()
        check("codes, demo conditions, welders and the prefill are the SAME on every load",
              [again.welds[i].code for i in again.order] == codes
              and [(again.welds[i].truth, again.welds[i].defect, again.welds[i].welder)
                   for i in again.order]
              == [(rl.welds[i].truth, rl.welds[i].defect, rl.welds[i].welder) for i in rl.order]
              and again.prefill == rl.prefill and again.digest == rl.digest)
        n_pre = int(round(raw["prefill"]["fraction"] * len(raw["welds"])))
        check("the prefill is the START of the round, round(fraction * N) of it",
              rl.prefill == rl.order[:n_pre] and n_pre == 3, str(rl.prefill))
        titles = {z["id"]: z["title"] for z in raw["zones"]}
        wrong = []
        for spec in raw["welds"]:
            w = rl.welds[spec["id"]]
            n = int(spec["id"].rsplit("-", 1)[1])
            name, joint, proc, wps = SPEC_KIND[spec["type"]]
            if not (w.name == f"{name} {n}" and w.joint == joint and w.process == proc
                    and w.wps == wps and w.station == spec["id"] and w.n == n
                    and w.zone == spec["zone"] and w.type == spec["type"]
                    and w.label() == f"Zone {spec['zone']} · {titles[spec['zone']]} · coupon {n}"
                    and w.welder in cat["welders"]):
                wrong.append(spec["id"])
        check("each weld is named by its kind and its number IN ITS ZONE, its station is its "
              "own id, its label names the zone",
              not wrong, f"wrong: {wrong}" if wrong else
              f"e.g. {rl.welds[rl.order[0]].name}, {rl.welds[rl.order[0]].label()}")
        wrong = []
        for spec in raw["welds"]:
            w = rl.welds[spec["id"]]
            sx, sz, y, sy = SPEC_BOX[spec["type"]]
            got = (w.x, w.z, w.sx, w.sz, w.y, w.sy)
            if any(abs(a - b) > 1e-9 for a, b in zip(got, (*spec["at"], sx, sz, y, sy))):
                wrong.append(f"{spec['id']} {got}")
        check("each weld's box is centred on its coupon, BOTTOM y, the spec's size per kind",
              not wrong, "; ".join(wrong))
        outside = []
        for spec in raw["welds"]:
            fx, fz = SPEC_FOOT[spec["type"]]
            (ax, az), zb = spec["at"], zrect[spec["zone"]]
            if not (ax - fx / 2 >= zb[0] - 1e-9 and ax + fx / 2 <= zb[2] + 1e-9
                    and az - fz / 2 >= zb[1] - 1e-9 and az + fz / 2 <= zb[3] + 1e-9):
                outside.append(spec["id"])
        check("every coupon lies wholly inside its own taped zone", not outside, str(outside))
        blocks = [f["box"] for f in raw["furniture"]] + list(zrect.values())
        walls = min(min(w.scan_x, fw - w.scan_x, w.scan_z, fd - w.scan_z) for w in rl.welds.values())
        furn = min(box_gap(f["box"], w.scan_x, w.scan_z)
                   for w in rl.welds.values() for f in raw["furniture"])
        zone = min(box_gap(b, w.scan_x, w.scan_z) for w in rl.welds.values() for b in zrect.values())
        check(f"every scan point is >= {SCAN_CLEAR} m from every wall, furniture box AND zone "
              "(zones are obstacles: the AMR never drives over the coupons)",
              RL.SCAN_CLEAR_M == SCAN_CLEAR and min(walls, furn, zone) >= SCAN_CLEAR - 1e-9,
              f"closest wall {walls:.3f} m, furniture {furn:.3f} m, zone {zone:.3f} m")
        dx, dz = raw["dock"]["x"], raw["dock"]["z"]
        check("the dock is somewhere the AMR can stand, by the same rule",
              min(dx, fw - dx, dz, fd - dz) >= SCAN_CLEAR
              and all(box_gap(b, dx, dz) >= SCAN_CLEAR for b in blocks))
        pend = [i for i in rl.order if i not in rl.prefill]
        pools = raw["inspection"]["defects"]
        check("the demo condition is a pass or a named defect from the weld's own kind, and the "
              "pending welds hold at least one of each",
              all((w.truth, w.defect) == ("pass", "") or (w.truth == "fail" and w.defect in pools[w.type])
                  for w in rl.welds.values())
              and {rl.welds[i].truth for i in pend} == {"pass", "fail"},
              ", ".join(f"{i} {rl.welds[i].defect}" for i in rl.order if rl.welds[i].truth == "fail"))

        lj = rl.to_json()
        kept = {k for k in raw if k not in ("catalogue", "prefill", "inspection", "welds")}
        check("the layout JSON says what it is: kind room, its digest, no racks or stations, the "
              "inspection METHOD only, and no catalogue or prefill",
              lj["kind"] == "room" and lj["digest"] == rl.digest and lj["racks"] == []
              and lj["stations"] == [] and "catalogue" not in lj and "prefill" not in lj
              and lj["inspection"] == {"method": raw["inspection"]["method"]}
              and all(lj[k] == raw[k] for k in kept if k != "kind"), sorted(lj))
        check("zones, furniture and wall_items are served VERBATIM, and dims are the spec's",
              lj["zones"] == raw["zones"] and lj["furniture"] == raw["furniture"]
              and lj["wall_items"] == raw["wall_items"] and lj["dims"] == SPEC_DIMS)
        check("obstacles are EVERY furniture box and then EVERY zone rectangle",
              lj["obstacles"] == [f["box"] for f in raw["furniture"]] + [list(b) for b in zrect.values()]
              and len(lj["obstacles"]) == len(raw["furniture"]) + 4, f"{len(lj['obstacles'])} obstacles")
        bay_fields = set(wl.to_json()["welds"][0])
        wrong = [w["id"] for w, spec in zip(lj["welds"], raw["welds"])
                 if set(w) != bay_fields | {"at"} or w["id"] != spec["id"] or w["at"] != spec["at"]
                 or w["scan"] != spec["scan"] or w["face"] != spec["face"]
                 or w["code"] != rl.welds[spec["id"]].code]
        check("welds are served in round order with EXACTLY the weld bay's per-weld fields, "
              "plus `at`",
              len(lj["welds"]) == 12 and not wrong,
              f"differ: {wrong}" if wrong else f"{sorted(lj['welds'][0])}")
        dumped = json.dumps(lj)
        vocab = sorted({d for pool in pools.values() for d in pool})
        leaked = [d for d in vocab if d in dumped]
        check("the layout the page gets carries NO demo condition: no 'truth', no defect names",
              "truth" not in dumped and "defect_rate" not in dumped and not leaked,
              f"leaked {leaked}" if leaked else f"checked {len(vocab)} defect names")
        lj["furniture"][0]["id"] = "tampered"
        lj["dims"]["butt"]["l"] = 9.0
        check("editing a served layout cannot reach back into the loaded one",
              rl.to_json()["furniture"][0]["id"] == raw["furniture"][0]["id"]
              and rl.to_json()["dims"]["butt"]["l"] == 0.30)

        def bad(mutate):
            r = json.loads(open(RL.DEFAULT_LAYOUT, encoding="utf-8").read())
            mutate(r)
            p = os.path.join(tmp, "bad.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(r, f)
            try:
                RL.load(p)
            except RL.LayoutError as e:
                return str(e)
            return None

        def fur(r, fid):
            return next(f for f in r["furniture"] if f["id"] == fid)

        def zn(r, zid):
            return next(z for z in r["zones"] if z["id"] == zid)

        def wd(r, wid):
            return next(w for w in r["welds"] if w["id"] == wid)

        e_foff = bad(lambda r: fur(r, "cabinet-B").update(box=[4.22, -0.10, 5.10, 0.50]))
        e_fovl = bad(lambda r: fur(r, "chair-A1").update(box=[0.60, 0.87, 1.16, 1.43]))
        e_fdup = bad(lambda r: r["furniture"].append(dict(r["furniture"][0])))
        e_zoff = bad(lambda r: zn(r, "2").update(x1=5.40))
        # zone 2 stretched north onto the robot table (and the conveyor in
        # front of it; the robot table is listed first, so it is the one named)
        e_zfur = bad(lambda r: zn(r, "2").update(z0=0.50))
        e_zz = bad(lambda r: zn(r, "4").update(x1=3.40))
        check("a furniture box off the floor, two overlapping, a duplicate id, a zone off the "
              "floor, over furniture, or over another zone are each REFUSED for its own reason",
              e_foff and "leaves the" in e_foff and e_fovl and "overlap" in e_fovl
              and e_fdup and "used twice" in e_fdup
              and e_zoff and "zone 2" in e_zoff and "leaves the" in e_zoff
              and e_zfur and "zone 2" in e_zfur and "robot-cell" in e_zfur
              and e_zz and "zones 3" in e_zz and "overlap" in e_zz,
              f"{e_foff} | {e_fovl} | {e_fdup} | {e_zoff} | {e_zfur} | {e_zz}")
        # zone 1 starts at x 1.30 and a butt coupon is 0.30 m long, so a
        # coupon centred at 1.40 pokes 0.05 m out of its west edge
        e_out = bad(lambda r: wd(r, "Z1-1").update(at=[1.40, 2.25]))
        e_unk = bad(lambda r: wd(r, "Z2-1").update(zone="9"))
        e_dup = bad(lambda r: r["welds"].append(dict(r["welds"][0])))
        e_type = bad(lambda r: wd(r, "Z3-1").update(type="spot"))
        e_side = bad(lambda r: wd(r, "Z2-1").update(face="+z"))
        check("a coupon outside its zone, a weld in an unknown zone, a duplicate weld id, an "
              "unknown coupon kind, and a scan point on the wrong side are each REFUSED",
              e_out and "not inside zone 1" in e_out and e_unk and "unknown zone" in e_unk
              and e_dup and "used twice" in e_dup and e_type and "type must be" in e_type
              and e_side and "side" in e_side,
              f"{e_out} | {e_unk} | {e_dup} | {e_type} | {e_side}")
        robot = fur(raw, "robot-cell")["box"]
        e_sfur = bad(lambda r: wd(r, "Z2-1").update(scan=[3.30, (robot[1] + robot[3]) / 2]))
        # zone 2's scan aisle runs between the conveyor and the zone, so the
        # conveyor is the furniture a scan point there comes close to
        belt = fur(raw, "conveyor")["box"]
        e_snear = bad(lambda r: wd(r, "Z2-1").update(scan=[3.50, belt[3] + SCAN_CLEAR - 0.05]))
        e_szone = bad(lambda r: wd(r, "Z1-1").update(scan=[1.73, zrect["1"][3] + 0.15]))
        e_wall = bad(lambda r: wd(r, "Z2-3").update(scan=[4.20, 0.10]))
        desk = fur(raw, "table-W")["box"]
        e_dock = bad(lambda r: r["dock"].update(x=(desk[0] + desk[2]) / 2, z=(desk[1] + desk[3]) / 2))
        e_door = bad(lambda r: r["doors"][0].update(wall="up"))
        e_item = bad(lambda r: r["wall_items"][0].update(to=fd + 0.8))
        check("also REFUSED: a scan point inside furniture, just under the clearance from it, "
              "inside a ZONE's clearance, by a wall; a dock inside a table; a door on an unknown "
              "wall; a wall item past its wall's end",
              e_sfur and "robot-cell" in e_sfur and e_snear and "conveyor" in e_snear
              and e_szone and "zone 1" in e_szone and e_wall and "wall" in e_wall
              and e_dock and "dock" in e_dock and "table-W" in e_dock
              and e_door and "unknown wall" in e_door
              and e_item and "not inside that wall" in e_item,
              f"{e_sfur} | {e_snear} | {e_szone} | {e_wall} | {e_dock} | {e_door} | {e_item}")
        cli = subprocess.run([sys.executable, os.path.join(ROOT, "room_layout.py"), "--codes"],
                             capture_output=True, text=True, timeout=60, cwd=ROOT)
        check("python3 room_layout.py --codes prints every code",
              cli.returncode == 0 and all(c in cli.stdout for c in codes), cli.stderr[-300:])

        # -- 2. what an inspection means (the weld bay's rules, twin "room") ---
        path = os.path.join(tmp, "r.json")
        st = TS.WeldState(rl, path, twin="room")
        t_open = time.time()
        pre = [st.items.get(i) for i in rl.prefill]
        check("the opening state is the previous shift's work: the prefill, graded from the "
              "demo condition, once each",
              set(st.items) == set(rl.prefill) and all(
                  v is not None and set(v) == ITEM_KEYS and v["state"] == rl.welds[i].truth
                  and v["defect"] == rl.welds[i].defect and v["graded_by"] == "demo"
                  and v["source"] == "previous shift" and v["n"] == 1 and v["t"] == v["first"]
                  for i, v in zip(rl.prefill, pre)), str(pre[0]))
        ages = [t_open - v["t"] for v in pre]
        check("those inspections are 1 to 6 hours old and LATER along the round",
              all(3599 <= a <= 6 * 3600 + 1 for a in ages)
              and all(b["t"] > a["t"] for a, b in zip(pre, pre[1:])),
              f"{ages[0] / 3600:.2f} h ago .. {ages[-1] / 3600:.2f} h ago")
        check("the opening ages are FIXED by prefill.seed, not drawn fresh",
              TS.prefill_ages(rl) == TS.prefill_ages(RL.load()))

        good = next(i for i in pend if rl.welds[i].truth == "pass")
        flaw = next(i for i in pend if rl.welds[i].truth == "fail")
        r0 = st.rev
        e_pass = st.scan(rl.welds[good].code)
        e_fail = st.scan(rl.welds[flaw].code)
        time.sleep(0.01)
        e_again = st.scan(rl.welds[good].code)
        check("a pending weld whose condition is sound PASSES; one with a flaw FAILS with that "
              "flaw named",
              e_pass["result"] == "pass" and e_pass["defect"] == "" and not e_pass["reinspect"]
              and e_fail["result"] == "fail" and e_fail["defect"] == rl.welds[flaw].defect
              and e_fail["graded_by"] == "demo" and st.items[flaw]["state"] == "fail",
              f"{good} pass, {flaw} {rl.welds[flaw].defect}")
        check("reading it again is a RE-INSPECTION: n == 2, the first time kept, t moved on",
              e_again["reinspect"] and st.items[good]["n"] == 2
              and st.items[good]["first"] == e_pass["t"] and st.items[good]["t"] == e_again["t"]
              and e_again["t"] > e_pass["t"])
        check("every event carries the weld bay's keys, says twin \"room\", and carries the "
              "stored item VERBATIM",
              set(e_fail) == EVENT_KEYS and e_fail["twin"] == "room" and e_fail["weld"] == flaw
              and e_fail["station"] == flaw and e_fail["zone"] == rl.welds[flaw].zone
              and e_fail["label"] == rl.welds[flaw].label() and e_fail["grade"] == "fail"
              and e_again["item"] == st.items[good] and set(e_again["item"]) == ITEM_KEYS,
              str(sorted(set(e_fail) ^ EVENT_KEYS)))
        check("the weld bay's own state class still says twin \"weld\"",
              TS.WeldState(wl, None).scan(wl.welds[wl.order[-1]].code)["twin"] == "weld")

        other = next(i for i in pend if i not in (good, flaw) and rl.welds[i].truth == "pass")
        third = next(i for i in pend if i not in (good, flaw, other))
        e_amr = st.scan(rl.welds[other].code, grade="fail", defect="Burn-through")
        e_bare = st.scan(rl.welds[third].code, grade="fail")
        e_ok = st.scan(rl.welds[flaw].code, grade="pass", defect="ignored")
        check("a grade sent WITH the read wins over the demo condition (graded_by amr)",
              e_amr["result"] == "fail" and e_amr["defect"] == "Burn-through"
              and e_amr["graded_by"] == "amr" and e_bare["defect"] == "Defect"
              and e_ok["result"] == "pass" and e_ok["defect"] == "" and e_ok["reinspect"])
        rev_before, items_before = st.rev, json.dumps(st.items, sort_keys=True)
        try:
            st.scan(rl.welds[pend[-1]].code, grade="maybe")
            refused = False
        except ValueError:
            refused = True
        check("a grade that is neither pass nor fail is REFUSED and changes nothing",
              refused and st.rev == rev_before
              and json.dumps(st.items, sort_keys=True) == items_before)
        n_items = len(st.items)
        e_unk = st.scan("NOT-A-WELD")
        check("an unknown code changes no weld, and still reaches the feed",
              e_unk["result"] == "unknown" and set(e_unk) == BASE_EVENT_KEYS
              and e_unk["twin"] == "room" and len(st.items) == n_items
              and st.feed[0]["code"] == "NOT-A-WELD")
        evs = (e_pass, e_fail, e_again, e_amr, e_bare, e_ok, e_unk)
        check("every read advances rev by exactly one",
              [e["rev"] for e in evs] == list(range(r0 + 1, r0 + 1 + len(evs))))
        check("counts: pass and fail per result, re-inspections counted BESIDE them",
              st.counts == {"pass": 3, "fail": 3, "unknown": 1, "reinspect": 2}, str(st.counts))
        snap = st.snapshot()
        check("the snapshot has the weld bay's shape and its stats agree with the items",
              set(snap) == SNAP_KEYS and snap["digest"] == rl.digest
              and snap["stats"] == {"welds": 12, "inspected": len(st.items),
                                    "passed": sum(v["state"] == "pass" for v in st.items.values()),
                                    "failed": sum(v["state"] == "fail" for v in st.items.values())}
              and snap["feed"][0]["code"] == "NOT-A-WELD", str(snap["stats"]))

        st2 = TS.WeldState(rl, path, twin="room")
        check("the inspections survive a restart",
              st2.items == st.items and st2.rev == st.rev and list(st2.feed) == list(st.feed)
              and st2.counts == st.counts)
        saved = json.load(open(path))
        saved["digest"] = "somethingelse"
        json.dump(saved, open(path, "w"))
        st3 = TS.WeldState(rl, path, twin="room")
        check("a state saved against a DIFFERENT room is not loaded (it resets)",
              set(st3.items) == set(rl.prefill) and all(v["n"] == 1 for v in st3.items.values()))
        r1 = st2.rev
        snap_r = st2.reset()
        check("reset restores exactly the previous shift's work, and bumps rev",
              set(st2.items) == set(rl.prefill) and st2.rev == r1 + 1 and not st2.feed
              and snap_r["rev"] == st2.rev
              and all(v["graded_by"] == "demo" and v["n"] == 1 for v in st2.items.values())
              and st2.counts == {"pass": 0, "fail": 0, "unknown": 0, "reinspect": 0})

        mem = TS.WeldState(rl, None, twin="room")
        rng = random.Random(0)
        walked = [mem.simulate(rng) for _ in range(3)]
        check("simulate walks the round: the next PENDING weld, in order, as 'sim'",
              [e["weld"] for e in walked] == pend[:3]
              and all(e["source"] == "sim" and e["twin"] == "room" for e in walked),
              str([e["weld"] for e in walked]))
        for i in rl.order:
            if i not in mem.items:
                mem.scan(rl.welds[i].code)
        e_last = mem.simulate(rng)
        check("with nothing pending, simulate re-inspects a weld instead of stopping",
              e_last["reinspect"] and e_last["weld"] in rl.welds and len(mem.items) == 12)
        for k in range(TS.FEED_LEN + 5):
            mem.scan(f"JUNK-{k}")
        check(f"the feed keeps the newest {TS.FEED_LEN}, newest first",
              len(mem.feed) == TS.FEED_LEN and mem.feed[0]["code"] == f"JUNK-{TS.FEED_LEN + 4}")

        # -- 3. the server over real HTTP --------------------------------------
        check("the room state file is kept BESIDE the warehouse's, and memory stays memory",
              TS.derive_room_state(os.path.join(tmp, "srv.json")) == os.path.join(tmp, "room_srv.json")
              and TS.derive_room_state(None) is None)
        port = free_port()
        srv = serve(lay, os.path.join(tmp, "srv.json"), host="127.0.0.1", port=port)
        base = f"http://127.0.0.1:{port}"
        check("the server saves the room to room_<state name> (it existed before any scan)",
              os.path.exists(os.path.join(tmp, "room_srv.json")))
        code, body = http("GET", base + "/api/room/layout")
        check("GET /api/room/layout serves exactly room_layout's JSON, with no demo condition",
              code == 200 and json.loads(body) == RL.load().to_json() and b"truth" not in body
              and not [d for d in vocab if d.encode() in body])
        c301, loc = raw_get(port, "/room?night=1")
        check("GET /room redirects to /room/ and keeps the query",
              c301 == 301 and loc == "/room/?night=1", f"{c301} {loc}")
        if os.path.isfile(os.path.join(ROOT, "web", "room", "index.html")):
            code, body = http("GET", base + "/room/")
            check("GET /room/ serves the room page", code == 200 and b"<" in body)
        else:
            print("    SKIPPED GET /room/: web/room/index.html does not exist yet")
        code, body = http("GET", base + "/room/demo_room.json")
        check("the room's own folder is served as static files",
              code == 200 and b'"welds"' in body and b"WLD-" in body)
        bad_paths = ["/room/../../twin_server.py", "/room/%2e%2e/%2e%2e/twin_server.py",
                     "/room/..%2f..%2ftwin_server.py", "/room/../../room_layout.py"]
        got = [http("GET", base + p)[0] for p in bad_paths]
        check("path traversal out of web/ is refused through /room/ too",
              all(c == 404 for c in got), str(got))
        links = jget(base + "/api/links")
        check("/api/links names all three twins and keeps what it had",
              links.get("twins") == ["warehouse", "weld", "room"] and "console_port" in links
              and "twin_port" in links and "console" in links, str(links.get("twins")))

        streams = {}
        t_room = listen(base + "/api/room/events", 3, streams, "room")
        t_weld = listen(base + "/api/weld/events", 2, streams, "weld")
        t_wh = listen(base + "/api/events", 2, streams, "wh")
        time.sleep(0.5)
        nxt = [i for i in rl.order if i not in srv.room_state.items]
        revs = (srv.state.rev, srv.weld_state.rev)
        c_a, b_a = http("POST", base + "/api/scan", {"code": rl.welds[nxt[0]].code, "source": "amr"})
        r_a = json.loads(b_a)
        revs_after_room = (srv.state.rev, srv.weld_state.rev)
        room_rev = srv.room_state.rev
        wcode = wl.welds[next(i for i in wl.order if i not in srv.weld_state.items)].code
        c_w, b_w = http("POST", base + "/api/scan", {"code": wcode, "source": "amr"})
        scode = lay.slots[next(s for s in lay.order if s not in srv.state.items)].code
        c_s, b_s = http("POST", base + "/api/scan", {"code": scode, "source": "amr"})
        room_rev_after = srv.room_state.rev
        c_b, b_b = http("POST", base + "/api/scan", {"code": rl.welds[nxt[1]].code})
        for t in (t_room, t_weld, t_wh):
            t.join(8.0)
        re_, we_, he_ = streams.get("room", []), streams.get("weld", []), streams.get("wh", [])
        check("POST /api/scan with a ROOM code (WLD-310xx) lands in the room ONLY, graded from "
              "the demo condition, and the other two twins do not move",
              c_a == 200 and r_a["ok"] and r_a["twin"] == "room" and r_a["weld"] == nxt[0]
              and r_a["result"] == rl.welds[nxt[0]].truth and nxt[0] in srv.room_state.items
              and revs_after_room == revs
              and all(e.get("code") != rl.welds[nxt[0]].code
                      for e in list(srv.state.feed) + list(srv.weld_state.feed)),
              f"reply {r_a.get('result')} {r_a.get('weld')}")
        check("the reply is the scan EVENT plus ok, server_now included",
              set(r_a) == EVENT_KEYS | {"ok", "server_now"} and set(r_a["item"]) == ITEM_KEYS,
              str(sorted(set(r_a) ^ (EVENT_KEYS | {"ok", "server_now"}))))
        check("a WELD BAY code (WLD-300xx) lands in the weld bay ONLY, a SKU in the warehouse "
              "ONLY, exactly as before",
              c_w == 200 and json.loads(b_w)["twin"] == "weld" and c_s == 200
              and json.loads(b_s)["twin"] == "warehouse" and json.loads(b_s)["result"] == "filled"
              and room_rev_after == room_rev
              and all(e.get("code") not in (wcode, scode) for e in srv.room_state.feed))
        check("the room stream: a snapshot, then ONLY the room's own reads, each the same message "
              "the POST replied with",
              [e["event"] for e in re_] == ["snapshot", "scan", "scan"]
              and set(re_[0]["data"]) == SNAP_KEYS | {"server_now"}
              and [e["data"].get("code") for e in re_[1:]]
              == [rl.welds[nxt[0]].code, rl.welds[nxt[1]].code]
              and re_[1]["data"] == {k: v for k, v in r_a.items() if k != "ok"}
              and re_[2]["data"]["rev"] > re_[1]["data"]["rev"] > re_[0]["data"]["rev"],
              str([(e["event"], e["data"].get("code")) for e in re_]))
        check("...and the weld and warehouse streams carry their own read, not the room's",
              [e["event"] for e in we_] == ["snapshot", "scan"] and we_[1]["data"]["code"] == wcode
              and [e["event"] for e in he_] == ["snapshot", "scan"] and he_[1]["data"]["code"] == scode,
              str([(e["event"], e["data"].get("code")) for e in we_ + he_]))

        unk = tuple(s.counts["unknown"] for s in (srv.state, srv.weld_state, srv.room_state))
        code, body = http("POST", base + "/api/scan", {"code": "GARBAGE-R", "source": "amr"})
        r_g = json.loads(body)
        check("a code in NO catalogue is unknown in ALL THREE feeds, and the reply says so",
              code == 200 and r_g == {"ok": False, "result": "unknown", "code": "GARBAGE-R",
                                      "twins": ["warehouse", "weld", "room"]}
              and all(s.feed[0]["code"] == "GARBAGE-R"
                      for s in (srv.state, srv.weld_state, srv.room_state))
              and tuple(s.counts["unknown"] for s in (srv.state, srv.weld_state, srv.room_state))
              == tuple(u + 1 for u in unk), str(r_g))
        revs = (srv.state.rev, srv.weld_state.rev)
        code, body = http("POST", base + "/api/scan", {"code": scode, "twin": "room"})
        r_o = json.loads(body)
        c_r, b_r = http("POST", base + "/api/room/scan", {"code": wcode})
        check("\"twin\": \"room\" overrides the catalogue, and /api/room/scan is always the room: "
              "a SKU or a weld bay code there is an unknown ROOM weld",
              code == 200 and r_o["result"] == "unknown" and r_o["twin"] == "room" and not r_o["ok"]
              and json.loads(b_r)["result"] == "unknown" and json.loads(b_r)["twin"] == "room"
              and (srv.state.rev, srv.weld_state.rev) == revs
              and srv.room_state.feed[0]["code"] == wcode)
        sound = next(i for i in rl.order if i not in srv.room_state.items
                     and rl.welds[i].truth == "pass")
        flawed = next(i for i in rl.order if i not in srv.room_state.items
                      and rl.welds[i].truth == "fail")
        c_g1, b_g1 = http("POST", base + "/api/room/scan",
                          {"code": rl.welds[sound].code, "grade": "fail", "defect": "Undercut"})
        c_g2, b_g2 = http("POST", base + "/api/scan", {"code": rl.welds[flawed].code, "grade": "pass"})
        g1, g2 = json.loads(b_g1), json.loads(b_g2)
        check("a grade POSTed with a room read is the AMR's, on /api/room/scan AND routed "
              "through /api/scan",
              (c_g1, c_g2) == (200, 200) and g1["result"] == "fail" and g1["defect"] == "Undercut"
              and g1["graded_by"] == "amr" and g2["twin"] == "room" and g2["result"] == "pass"
              and g2["graded_by"] == "amr" and srv.room_state.items[flawed]["state"] == "pass",
              f"{g1.get('result')} {g1.get('graded_by')} | {g2.get('result')} {g2.get('graded_by')}")
        r_before = (srv.state.rev, srv.weld_state.rev, srv.room_state.rev)
        c_tw, _ = http("POST", base + "/api/scan", {"code": codes[0], "twin": "lab"})
        c_nc, _ = http("POST", base + "/api/room/scan", {"nocode": 1})
        c_js, _ = http("POST", base + "/api/room/scan", raw=b"notjs")
        c_gr, _ = http("POST", base + "/api/room/scan", {"code": codes[0], "grade": "maybe"})
        c_g3, _ = http("POST", base + "/api/scan", {"code": codes[0], "grade": 1})
        check("an unknown twin, no code, a body that is not JSON, or a bad grade is a 400, and "
              "changes no twin",
              (c_tw, c_nc, c_js, c_gr, c_g3) == (400,) * 5
              and (srv.state.rev, srv.weld_state.rev, srv.room_state.rev) == r_before,
              str((c_tw, c_nc, c_js, c_gr, c_g3)))

        amr_streams = {}
        ta = listen(base + "/api/room/events", 2, amr_streams, "room")
        tb = listen(base + "/api/weld/events", 2, amr_streams, "weld")
        tc = listen(base + "/api/events", 2, amr_streams, "wh")
        time.sleep(0.5)
        http("POST", base + "/api/heartbeat", {"source": "amr", "camera": "d455", "fps": 30})
        for t in (ta, tb, tc):
            t.join(8.0)
        rs_, ws_, hs_ = (jget(base + "/api/room/state"), jget(base + "/api/weld/state"),
                         jget(base + "/api/state"))
        check("ONE AMR, THREE TWINS: a heartbeat marks it online in ALL THREE states",
              rs_["amr"]["online"] and ws_["amr"]["online"] and hs_["amr"]["online"]
              and rs_["amr"] == ws_["amr"] == hs_["amr"] and rs_["amr"]["camera"] == "d455"
              and set(rs_) == SNAP_KEYS | {"viewers", "server_now"}, str(rs_.get("amr")))
        check("...and its `amr` event goes out on ALL THREE event streams",
              all([e["event"] for e in amr_streams.get(k, [])] == ["snapshot", "amr"]
                  for k in ("room", "weld", "wh")),
              str({k: [e["event"] for e in v] for k, v in amr_streams.items()}))
        with srv.amr.lock:
            srv.amr.amr["t"] -= TS.AMR_OFFLINE_S + 1.0
        off = srv.amr.tick()
        check("when heartbeats stop, the AMR goes offline in all three at once",
              off is not None and not off["online"]
              and not any(jget(base + p)["amr"]["online"]
                          for p in ("/api/state", "/api/weld/state", "/api/room/state")))

        code, body = http("POST", base + "/api/room/reset", {})
        snap = jget(base + "/api/room/state")
        pre_fail = sum(rl.welds[i].truth == "fail" for i in rl.prefill)
        check("POST /api/room/reset puts back the previous shift's work and nothing else",
              code == 200 and json.loads(body)["ok"] and json.loads(body)["rev"] == snap["rev"]
              and set(snap["items"]) == set(rl.prefill)
              and snap["stats"] == {"welds": 12, "inspected": 3, "passed": 3 - pre_fail,
                                    "failed": pre_fail}
              and not snap["feed"]
              and snap["counts"] == {"pass": 0, "fail": 0, "unknown": 0, "reinspect": 0},
              str(snap.get("stats")))
        s1 = json.loads(http("POST", base + "/api/room/simulate", {})[1])
        s2 = json.loads(http("POST", base + "/api/room/simulate", {})[1])
        check("POST /api/room/simulate inspects the first two PENDING welds, in round order",
              [s1.get("weld"), s2.get("weld")] == pend[:2] and s1["ok"] and s1["source"] == "sim"
              and s1["twin"] == "room" and "server_now" in s1 and s2["rev"] == s1["rev"] + 1,
              f"{s1.get('weld')}, {s2.get('weld')}")

        try:
            import cv2  # noqa: F401
            have_cv2 = True
        except ImportError:
            have_cv2 = False
            print("    SKIPPED /labels and the label CLI: no OpenCV in this interpreter")
        if have_cv2:
            first = rl.welds[rl.order[0]]
            code, body = http("GET", base + "/labels?twin=room")
            check("/labels?twin=room prints one tag per coupon weld, with its name, id and label",
                  code == 200 and body.count(b'class="label"') == 12
                  and all(c.encode() in body for c in codes)
                  and f"{first.name} · {first.id}".encode() in body and first.label().encode() in body
                  and b"WLD-300" not in body)
            code, body = http("GET", base + "/labels?twin=room&pending=1&limit=4")
            check("/labels?twin=room&pending=1&limit=4 prints the first four welds the opening "
                  "state had NOT inspected",
                  code == 200 and body.count(b'class="label"') == 4
                  and all(rl.welds[i].code.encode() in body for i in pend[:4])
                  and not any(rl.welds[i].code.encode() in body for i in rl.prefill))
            code_w, body_w = http("GET", base + "/labels?twin=weld&limit=2")
            code_h, body_h = http("GET", base + "/labels?empty=1&limit=2")
            check("/labels?twin=weld is still the weld bay's, and no twin is still the warehouse's",
                  code_w == 200 and body_w.count(b'class="label"') == 2 and b"WLD-310" not in body_w
                  and code_h == 200 and body_h.count(b'class="label"') == 2 and b"WLD-" not in body_h)
            out = os.path.join(tmp, "room_labels.html")
            r = subprocess.run([sys.executable, os.path.join(ROOT, "twin_qr_sheet.py"),
                                "--twin", "room", "--pending", "--out", out],
                               capture_output=True, text=True, timeout=60, cwd=ROOT)
            sheet = open(out, encoding="utf-8").read() if os.path.exists(out) else ""
            check("twin_qr_sheet.py --twin room --pending writes the pending welds' tags",
                  r.returncode == 0 and sheet.count('class="label"') == len(pend)
                  and all(rl.welds[i].code in sheet for i in pend), r.stderr[-300:])

        tport = free_port()
        serve(lay, None, host="127.0.0.1", port=tport, token="s3cret")
        tb_ = f"http://127.0.0.1:{tport}"
        hdr = {"X-Twin-Token": "s3cret"}
        posts = ("/api/room/scan", "/api/room/simulate", "/api/room/reset", "/api/scan")
        anon = [http("POST", tb_ + p, {"code": codes[0]})[0] for p in posts]
        auth = [http("POST", tb_ + p, {"code": codes[0]}, hdr)[0] for p in posts]
        view = [http("GET", tb_ + p)[0] for p in ("/api/room/state", "/api/room/layout")]
        check("with --token, every room POST without it is 401 and viewing still needs none",
              anon == [401] * 4 and auth == [200] * 4 and view == [200, 200], f"{anon} {auth} {view}")

        def clash_with(prefix, start):
            r = json.loads(open(RL.DEFAULT_LAYOUT, encoding="utf-8").read())
            r["catalogue"].update(prefix=prefix, start=start)
            p = os.path.join(tmp, f"clash_{prefix}.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(r, f)
            try:
                TS.TwinServer(lay, None, host="127.0.0.1", port=free_port(), room=RL.load(p))
            except TS.CatalogueClash as e:
                return str(e)
            return None
        cw, cs = clash_with("WLD-", 30001), clash_with("SKU-", 10001)
        check("a room code that is also a weld bay or warehouse code stops the server at start",
              cw and "WLD-30001" in cw and "room" in cw and "weld" in cw
              and cs and "SKU-10001" in cs and "warehouse" in cs, f"{cw} | {cs}")

        fport = free_port()
        fsrv = serve(lay, None, host="127.0.0.1", port=fport)
        fsrv.room_state.reset()
        fake = subprocess.Popen([sys.executable, os.path.join(ROOT, "twin_scan.py"),
                                 "--server", f"http://127.0.0.1:{fport}", "--source", "fake",
                                 "--twin", "room", "--every", "0.3"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT)
        procs.append(fake)
        deadline = time.time() + 15.0
        while time.time() < deadline and len(fsrv.room_state.items) < len(rl.prefill) + 3:
            time.sleep(0.1)
        fake.terminate()
        fake.wait(5.0)
        got_fake = [e["weld"] for e in reversed(fsrv.room_state.feed) if "weld" in e][:3]
        check("twin_scan.py --source fake --twin room walks the pending welds in round order "
              "through the real POST /api/scan",
              got_fake == pend[:3] and all(e["source"] == "amr" for e in fsrv.room_state.feed)
              and not fsrv.weld_state.feed and not fsrv.state.feed, str(got_fake))

        # -- 4. the page's logic under node --------------------------------------
        # The room page reuses the weld bay's logic module. Its own one is gone,
        # and a page that still imported it would load blank.
        importers = []
        for dirpath, _, files in os.walk(os.path.join(ROOT, "web")):
            for fn in files:
                if fn.endswith((".js", ".mjs", ".html")):
                    fp = os.path.join(dirpath, fn)
                    if "room_logic" in open(fp, encoding="utf-8", errors="replace").read():
                        importers.append(os.path.relpath(fp, ROOT))
        check("web/room/room_logic.js is gone and nothing under web/ still refers to it",
              not os.path.exists(os.path.join(ROOT, "web", "room", "room_logic.js")) and not importers,
              f"still referring: {importers}" if importers else "")
        node = shutil.which("node")
        harness = os.path.join(HERE, "js_room.mjs")
        logic = os.path.join(ROOT, "web", "weld", "weld_logic.js")
        if node is None or not os.path.isfile(harness) or not os.path.isfile(logic):
            why = ("no node on this machine" if node is None else
                   "tests/js_room.mjs or web/weld/weld_logic.js does not exist")
            print(f"\nSKIPPED group 4: {why}, so the room page logic is UNTESTED here")
        else:
            lp = os.path.join(tmp, "room_layout.json")
            with open(lp, "w", encoding="utf-8") as f:
                json.dump(RL.load().to_json(), f)
            r = subprocess.run([node, harness, lp, logic,
                                os.path.join(ROOT, "web", "twin", "twin_logic.js")],
                               capture_output=True, text=True, timeout=180)
            try:
                js = json.loads(r.stdout.strip().splitlines()[-1])
                rows = js["checks"]
            except (ValueError, IndexError, KeyError, TypeError):
                rows = None
            if not rows:
                check("the room page logic ran under node and reported its checks", False,
                      (r.stdout[-800:] + r.stderr[-800:]).strip())
            else:
                for row in rows:
                    check(f"page logic: {row.get('name', '?')}", row.get("ok") is True,
                          str(row.get("detail", "")))
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        for s in servers:
            s.stop()
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    print("NOTE: NO REAL CAMERA AND NO BROWSER. The room's 3D page is not drawn here.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
