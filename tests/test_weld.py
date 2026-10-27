"""The weld inspection twin: layout, what an inspection means, the shared
server, and the page's logic.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_weld.py

WHAT IS PINNED, in the order a read travels:

    1  the layout: 16 workpieces, 48 welds, one code each, every scan point
       reachable, and every malformed bay REFUSED by name
    2  what a read MEANS: pass, defect, re-inspection, a grade the scanner
       sends winning over the demo condition, unknown codes kept - and that
       it persists, and resets to exactly the previous shift's work
    3  the server over real HTTP: ONE /api/scan routed by catalogue, ONE AMR
       shown in both twins, separate event streams, the token, traversal
    4  the page's pure logic under node, when the page's harness exists

NO REAL CAMERA AND NO BROWSER. The 3D page is not drawn here.
"""

from __future__ import annotations

import http.client as httpclient
import json
import os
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

import twin_layout as TL          # noqa: E402
import twin_server as TS          # noqa: E402
import weld_layout as WL          # noqa: E402

ITEM_KEYS = {"state", "defect", "t", "first", "source", "graded_by", "n"}
EVENT_KEYS = {"rev", "twin", "result", "reinspect", "code", "source", "t",
              "weld", "name", "label", "zone", "station", "type", "grade",
              "defect", "graded_by", "item"}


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

    tmp = tempfile.mkdtemp(prefix="weld_test_")
    wl = WL.load()
    lay = TL.load()
    servers = []

    def serve(*args, **kw):
        kw.setdefault("console", "")      # never the machine's own :8080 (CLAUDE.md 36)
        s = TS.TwinServer(*args, **kw).start()
        servers.append(s)
        return s

    try:
        # -- 1. the layout ----------------------------------------------------
        zones = {}
        for w in wl.welds.values():
            zones[w.zone] = zones.get(w.zone, 0) + 1
        check("the demo bay expands to 16 workpieces, 48 welds, zones of 12, 18 and 18",
              len(wl.stations) == 16 and len(wl.welds) == 48
              and zones == {"1": 12, "2": 18, "3": 18}, f"{len(wl.stations)} stations, {zones}")
        codes = [wl.welds[i].code for i in wl.order]
        check("ONE CODE, ONE WELD: every code is unique and maps back to its weld",
              len(set(codes)) == 48 and all(wl.by_code[w.code] is w for w in wl.welds.values()))
        again = WL.load()
        check("codes, demo conditions and the prefill are the SAME on every load (fixed seeds)",
              [again.welds[i].code for i in again.order] == codes
              and [(again.welds[i].truth, again.welds[i].defect) for i in again.order]
              == [(wl.welds[i].truth, wl.welds[i].defect) for i in wl.order]
              and again.prefill == wl.prefill and again.digest == wl.digest)
        check("the prefill is the START of the round (the previous shift got that far)",
              wl.prefill == wl.order[:len(wl.prefill)] and len(wl.prefill) == 12, str(wl.prefill))
        fw, fd = wl.raw["floor"]["w"], wl.raw["floor"]["d"]
        on_floor = all(0 <= w.scan_x <= fw and 0 <= w.scan_z <= fd for w in wl.welds.values())
        worst = min(box_gap(b, w.scan_x, w.scan_z) for w in wl.welds.values() for b in wl.obstacles)
        check(f"every scan point is on the floor and >= {WL.SCAN_CLEAR_M} m from every obstacle",
              on_floor and worst >= WL.SCAN_CLEAR_M - 1e-9, f"closest {worst:.3f} m")

        def bad(mutate):
            raw = json.loads(open(WL.DEFAULT_LAYOUT).read())
            mutate(raw)
            p = os.path.join(tmp, "bad.json")
            with open(p, "w") as f:
                json.dump(raw, f)
            try:
                WL.load(p)
            except WL.LayoutError as e:
                return str(e)
            return None
        e1 = bad(lambda r: r["stations"][0].update(x=25.0))
        e2 = bad(lambda r: r["stations"][1].update(z=2.8))
        e3 = bad(lambda r: r["stations"][0].update(face="+x"))
        e4 = bad(lambda r: r["stations"].append(dict(r["stations"][0])))
        check("a station off the floor, overlapping, inspected along its axis, or twice is "
              "REFUSED, each for its own reason",
              e1 and "leaves the" in e1 and e2 and "overlap" in e2
              and e3 and "ALONG" in e3 and e4 and "twice" in e4,
              f"{e1} | {e2} | {e3} | {e4}")
        lj = json.dumps(wl.to_json())
        vocab = sorted({d for pool in wl.raw["inspection"]["defects"].values() for d in pool})
        leaked = [d for d in vocab if d in lj]
        check("the layout the page gets carries NO demo condition: no 'truth', no defect names",
              "truth" not in lj and not leaked and len(json.loads(lj)["welds"]) == 48,
              f"leaked {leaked}" if leaked else f"checked {len(vocab)} defect names")

        # -- 2. what an inspection means --------------------------------------
        path = os.path.join(tmp, "w.json")
        st = TS.WeldState(wl, path)
        t_open = time.time()
        pre = [st.items.get(i) for i in wl.prefill]
        check("the opening state is the previous shift's work: the prefill, graded from the "
              "demo condition, once each",
              set(st.items) == set(wl.prefill) and all(
                  set(v) == ITEM_KEYS and v["state"] == wl.welds[i].truth
                  and v["defect"] == wl.welds[i].defect and v["graded_by"] == "demo"
                  and v["source"] == "previous shift" and v["n"] == 1 and v["t"] == v["first"]
                  for i, v in zip(wl.prefill, pre)))
        ages = [t_open - v["t"] for v in pre]
        check("those inspections are 1 to 6 hours old and later ALONG the round",
              all(3599 <= a <= 6 * 3600 + 1 for a in ages)
              and all(b["t"] > a["t"] for a, b in zip(pre, pre[1:])),
              f"{ages[0] / 3600:.2f} h ago .. {ages[-1] / 3600:.2f} h ago")
        check("the opening ages are FIXED by the seed, not drawn fresh",
              TS.prefill_ages(wl) == TS.prefill_ages(WL.load()))

        pend = [i for i in wl.order if i not in wl.prefill]
        good = next(i for i in pend if wl.welds[i].truth == "pass")
        flaw = next(i for i in pend if wl.welds[i].truth == "fail")
        r0 = st.rev
        e_pass = st.scan(wl.welds[good].code)
        e_fail = st.scan(wl.welds[flaw].code)
        time.sleep(0.01)
        e_again = st.scan(wl.welds[good].code)
        check("a pending weld whose condition is sound PASSES; one with a flaw FAILS with "
              "that flaw named",
              e_pass["result"] == "pass" and e_pass["defect"] == "" and not e_pass["reinspect"]
              and e_fail["result"] == "fail" and e_fail["defect"] == wl.welds[flaw].defect
              and e_fail["graded_by"] == "demo" and st.items[flaw]["state"] == "fail",
              f"{good} pass, {flaw} {wl.welds[flaw].defect}")
        check("reading it again is a RE-INSPECTION: counted twice, the first time kept",
              e_again["reinspect"] and st.items[good]["n"] == 2
              and st.items[good]["first"] == e_pass["t"] and st.items[good]["t"] == e_again["t"]
              and e_again["t"] > e_pass["t"])
        check("every event carries the contract's keys and the stored item VERBATIM",
              set(e_fail) == EVENT_KEYS and e_fail["twin"] == "weld"
              and e_fail["weld"] == flaw and e_fail["grade"] == "fail"
              and e_again["item"] == st.items[good] and set(e_again["item"]) == ITEM_KEYS,
              str(sorted(set(e_fail) ^ EVENT_KEYS)))

        other = next(i for i in pend if i not in (good, flaw) and wl.welds[i].truth == "pass")
        third = next(i for i in pend if i not in (good, flaw, other))
        e_amr = st.scan(wl.welds[other].code, grade="fail", defect="Undercut")
        e_bare = st.scan(wl.welds[third].code, grade="fail")
        e_ok = st.scan(wl.welds[flaw].code, grade="pass", defect="ignored")
        check("a grade sent WITH the read wins over the demo condition (graded_by amr)",
              e_amr["result"] == "fail" and e_amr["defect"] == "Undercut"
              and e_amr["graded_by"] == "amr" and e_bare["defect"] == "Defect"
              and e_ok["result"] == "pass" and e_ok["defect"] == "" and e_ok["reinspect"])
        rev_before, items_before = st.rev, json.dumps(st.items, sort_keys=True)
        try:
            st.scan(wl.welds[pend[-1]].code, grade="maybe")
            refused = False
        except ValueError:
            refused = True
        check("a grade that is neither pass nor fail is REFUSED and changes nothing",
              refused and st.rev == rev_before
              and json.dumps(st.items, sort_keys=True) == items_before)
        n_items = len(st.items)
        e_unk = st.scan("NOT-A-WELD")
        check("an unknown code changes no weld, and still reaches the feed",
              e_unk["result"] == "unknown" and "weld" not in e_unk and not e_unk["reinspect"]
              and len(st.items) == n_items and st.feed[0]["code"] == "NOT-A-WELD")
        evs = (e_pass, e_fail, e_again, e_amr, e_bare, e_ok, e_unk)
        check("every read advances rev by exactly one",
              [e["rev"] for e in evs] == list(range(r0 + 1, r0 + 1 + len(evs))))
        check("counts: pass and fail per result, re-inspections counted BESIDE them",
              st.counts == {"pass": 3, "fail": 3, "unknown": 1, "reinspect": 2}, str(st.counts))
        snap = st.snapshot()
        check("the snapshot has the contract's shape and its stats agree with the items",
              set(snap) == {"rev", "digest", "items", "feed", "counts", "amr", "stats"}
              and snap["stats"] == {"welds": 48, "inspected": len(st.items),
                                    "passed": sum(v["state"] == "pass" for v in st.items.values()),
                                    "failed": sum(v["state"] == "fail" for v in st.items.values())}
              and snap["feed"][0]["code"] == "NOT-A-WELD", str(snap["stats"]))

        st2 = TS.WeldState(wl, path)
        check("the inspections survive a restart",
              st2.items == st.items and st2.rev == st.rev and list(st2.feed) == list(st.feed)
              and st2.counts == st.counts)
        raw = json.load(open(path))
        raw["digest"] = "somethingelse"
        json.dump(raw, open(path, "w"))
        st3 = TS.WeldState(wl, path)
        check("a state saved against a DIFFERENT bay is not loaded (it resets)",
              set(st3.items) == set(wl.prefill) and all(v["n"] == 1 for v in st3.items.values()))
        r1 = st2.rev
        st2.reset()
        check("reset restores exactly the previous shift's work, and bumps rev",
              set(st2.items) == set(wl.prefill) and st2.rev == r1 + 1 and not st2.feed
              and all(v["graded_by"] == "demo" and v["n"] == 1 for v in st2.items.values())
              and st2.counts == {"pass": 0, "fail": 0, "unknown": 0, "reinspect": 0})

        import random
        mem = TS.WeldState(wl, None)
        rng = random.Random(0)
        walked = [mem.simulate(rng)["weld"] for _ in range(3)]
        check("simulate walks the round: the next PENDING weld, in order",
              walked == pend[:3] and mem.feed[0]["source"] == "sim", str(walked))
        for i in wl.order:
            if i not in mem.items:
                mem.scan(wl.welds[i].code)
        e_last = mem.simulate(rng)
        check("with nothing pending, simulate re-inspects a weld instead of stopping",
              e_last["reinspect"] and e_last["weld"] in wl.welds and len(mem.items) == 48)
        for k in range(TS.FEED_LEN + 5):
            mem.scan(f"JUNK-{k}")
        check(f"the feed keeps the newest {TS.FEED_LEN}, newest first",
              len(mem.feed) == TS.FEED_LEN and mem.feed[0]["code"] == f"JUNK-{TS.FEED_LEN + 4}")

        # -- 3. the server over real HTTP --------------------------------------
        check("the weld state file is kept BESIDE the warehouse's, and memory stays memory",
              TS.derive_weld_state(os.path.join(tmp, "srv.json")) == os.path.join(tmp, "weld_srv.json")
              and TS.derive_weld_state(None) is None)
        port = free_port()
        srv = serve(lay, os.path.join(tmp, "srv.json"), host="127.0.0.1", port=port)
        base = f"http://127.0.0.1:{port}"
        check("the server saves the weld bay to weld_<state name> (it existed before any scan)",
              os.path.exists(os.path.join(tmp, "weld_srv.json")))
        code, body = http("GET", base + "/api/weld/layout")
        check("GET /api/weld/layout serves the bay, with no demo condition in it",
              code == 200 and len(json.loads(body)["welds"]) == 48 and b"truth" not in body
              and not [d for d in vocab if d.encode() in body])
        c301, loc = raw_get(port, "/weld?night=1")
        check("GET /weld redirects to /weld/ and keeps the query", c301 == 301 and loc == "/weld/?night=1",
              f"{c301} {loc}")
        if os.path.isfile(os.path.join(ROOT, "web", "weld", "index.html")):
            code, body = http("GET", base + "/weld/")
            check("GET /weld/ serves the weld page", code == 200 and b"<" in body)
        else:
            print("    SKIPPED GET /weld/: web/weld/index.html does not exist yet")
        bad_paths = ["/../twin_server.py", "/%2e%2e/twin_server.py",
                     "/weld/../../twin_server.py", "/weld/%2e%2e/%2e%2e/twin_server.py",
                     "/weld/..%2f..%2ftwin_server.py"]
        got = [http("GET", base + p)[0] for p in bad_paths]
        check("path traversal out of web/ is still refused, through /weld/ too",
              all(c == 404 for c in got), str(got))
        links = jget(base + "/api/links")
        check("/api/links names every twin and keeps what it had",
              links.get("twins") == ["warehouse", "weld", "room"] and "console_port" in links
              and "twin_port" in links and "console" in links)

        streams = {}
        tw_ = listen(base + "/api/weld/events", 2, streams, "weld")
        tw_w = listen(base + "/api/events", 2, streams, "wh")
        time.sleep(0.5)
        target = next(i for i in wl.order if i not in srv.weld_state.items)
        wh_rev = srv.state.rev
        code, body = http("POST", base + "/api/scan", {"code": wl.welds[target].code, "source": "amr"})
        reply = json.loads(body)
        sku = next(s for s in lay.order if s not in srv.state.items)
        weld_rev = srv.weld_state.rev
        c2, b2 = http("POST", base + "/api/scan", {"code": lay.slots[sku].code, "source": "amr"})
        reply2 = json.loads(b2)
        tw_.join(8.0)
        tw_w.join(8.0)
        we, he = streams.get("weld", []), streams.get("wh", [])
        check("the weld event stream sends a snapshot, then the inspection, as it happens",
              [e["event"] for e in we] == ["snapshot", "scan"] and we[1]["data"]["weld"] == target
              and we[1]["data"]["rev"] > we[0]["data"]["rev"]
              and all("server_now" in e["data"] for e in we),
              str([(e["event"], e["data"].get("rev")) for e in we]))
        check("POST /api/scan with a WELD code lands in the weld bay and NOT the warehouse",
              code == 200 and reply["ok"] and reply["twin"] == "weld" and reply["weld"] == target
              and target in srv.weld_state.items and srv.state.rev == wh_rev + 1
              and all(e.get("code") != wl.welds[target].code for e in srv.state.feed),
              f"reply {reply.get('result')} {reply.get('weld')}")
        check("POST /api/scan with a SKU lands in the warehouse, exactly as before, and NOT the "
              "weld bay",
              c2 == 200 and reply2["ok"] and reply2["twin"] == "warehouse" and reply2["slot"] == sku
              and reply2["result"] == "filled" and srv.weld_state.rev == weld_rev
              and all(e.get("code") != lay.slots[sku].code for e in srv.weld_state.feed))
        check("each twin's stream carries only its own scans",
              [e["event"] for e in he] == ["snapshot", "scan"] and he[1]["data"]["slot"] == sku,
              str([(e["event"], e["data"].get("code")) for e in he]))
        wu, du = srv.state.counts["unknown"], srv.weld_state.counts["unknown"]
        code, body = http("POST", base + "/api/scan", {"code": "GARBAGE-1", "source": "amr"})
        r3 = json.loads(body)
        check("a code in NEITHER catalogue is unknown in BOTH feeds, and the reply says so",
              code == 200 and r3 == {"ok": False, "result": "unknown", "code": "GARBAGE-1",
                                     "twins": ["warehouse", "weld", "room"]}
              and srv.state.feed[0]["code"] == "GARBAGE-1" and srv.weld_state.feed[0]["code"] == "GARBAGE-1"
              and srv.state.counts["unknown"] == wu + 1 and srv.weld_state.counts["unknown"] == du + 1,
              str(r3))
        n_wh = len(srv.state.feed)
        code, body = http("POST", base + "/api/scan",
                          {"code": wl.welds[target].code, "twin": "warehouse"})
        check("\"twin\" in the body overrides the catalogue (a weld code sent to the warehouse "
              "is unknown THERE)",
              code == 200 and json.loads(body)["result"] == "unknown"
              and json.loads(body)["twin"] == "warehouse" and len(srv.state.feed) == n_wh + 1)
        r_before = (srv.state.rev, srv.weld_state.rev)
        c_tw, _ = http("POST", base + "/api/scan", {"code": wl.welds[target].code, "twin": "garage"})
        c_gr, _ = http("POST", base + "/api/scan", {"code": wl.welds[target].code, "grade": "maybe"})
        c_wg, _ = http("POST", base + "/api/weld/scan", {"code": wl.welds[target].code, "grade": 1})
        check("an unknown twin or a bad grade is a 400, and changes neither twin",
              (c_tw, c_gr, c_wg) == (400, 400, 400)
              and (srv.state.rev, srv.weld_state.rev) == r_before, str((c_tw, c_gr, c_wg)))
        nxt = next(i for i in wl.order if i not in srv.weld_state.items)
        code, body = http("POST", base + "/api/weld/scan",
                          {"code": wl.welds[nxt].code, "grade": "fail", "defect": "Porosity"})
        r4 = json.loads(body)
        code_u, body_u = http("POST", base + "/api/weld/scan", {"code": lay.slots[sku].code})
        check("POST /api/weld/scan is always the weld bay: a sent grade is recorded as the AMR's, "
              "and even a SKU is an unknown WELD",
              code == 200 and r4["ok"] and r4["graded_by"] == "amr" and r4["defect"] == "Porosity"
              and json.loads(body_u)["result"] == "unknown"
              and srv.weld_state.feed[0]["code"] == lay.slots[sku].code)

        amr_streams = {}
        ta = listen(base + "/api/weld/events", 2, amr_streams, "weld")
        tb = listen(base + "/api/events", 2, amr_streams, "wh")
        time.sleep(0.5)
        http("POST", base + "/api/heartbeat", {"source": "amr", "camera": "d455", "fps": 30})
        ta.join(8.0)
        tb.join(8.0)
        ws_, hs_ = jget(base + "/api/weld/state"), jget(base + "/api/state")
        check("ONE AMR, TWO TWINS: a heartbeat marks it online in BOTH states",
              ws_["amr"]["online"] and hs_["amr"]["online"] and ws_["amr"] == hs_["amr"]
              and ws_["amr"]["camera"] == "d455" and "viewers" in ws_, str(ws_.get("amr")))
        check("...and its `amr` event goes out on BOTH event streams",
              [e["event"] for e in amr_streams.get("weld", [])] == ["snapshot", "amr"]
              and [e["event"] for e in amr_streams.get("wh", [])] == ["snapshot", "amr"])
        with srv.amr.lock:
            srv.amr.amr["t"] -= TS.AMR_OFFLINE_S + 1.0
        off = srv.amr.tick()
        check("when heartbeats stop, the AMR goes offline in both at once",
              off is not None and not off["online"]
              and not jget(base + "/api/state")["amr"]["online"]
              and not jget(base + "/api/weld/state")["amr"]["online"])

        http("POST", base + "/api/weld/reset", {})
        snap = jget(base + "/api/weld/state")
        check("POST /api/weld/reset puts back the previous shift's work and nothing else",
              set(snap["items"]) == set(wl.prefill) and snap["stats"]["inspected"] == 12
              and not snap["feed"])
        s1 = json.loads(http("POST", base + "/api/weld/simulate", {})[1])
        s2 = json.loads(http("POST", base + "/api/weld/simulate", {})[1])
        check("POST /api/weld/simulate inspects the first two PENDING welds, in order",
              [s1.get("weld"), s2.get("weld")] == pend[:2] and s1["ok"] and s1["source"] == "sim",
              f"{s1.get('weld')}, {s2.get('weld')}")
        try:
            import cv2  # noqa: F401
            code, body = http("GET", base + "/labels?twin=weld&pending=1&limit=5")
            want = [wl.welds[i].code.encode() for i in pend[:5]]
            check("/labels?twin=weld&pending=1 prints the first pending welds' tags",
                  code == 200 and body.count(b'class="label"') == 5 and all(w in body for w in want)
                  and wl.welds[wl.prefill[0]].code.encode() not in body)
            code, body = http("GET", base + "/labels?twin=weld&station=B2")
            check("/labels?twin=weld&station=B2 prints exactly that workpiece's welds",
                  code == 200 and body.count(b'class="label"') == 3 and b"B2-1" in body)
        except ImportError:
            print("    SKIPPED /labels: no OpenCV in this interpreter")

        tport = free_port()
        tsrv = serve(lay, None, host="127.0.0.1", port=tport, token="s3cret")
        tb_ = f"http://127.0.0.1:{tport}"
        hdr = {"X-Twin-Token": "s3cret"}
        anon = [http("POST", tb_ + p, {"code": codes[0]})[0]
                for p in ("/api/weld/scan", "/api/weld/simulate", "/api/weld/reset", "/api/scan")]
        auth = [http("POST", tb_ + p, {"code": codes[0]}, hdr)[0]
                for p in ("/api/weld/scan", "/api/weld/simulate", "/api/weld/reset", "/api/scan")]
        view = http("GET", tb_ + "/api/weld/state")[0]
        check("with --token, every weld POST without it is 401 and viewing still needs none",
              anon == [401] * 4 and auth == [200] * 4 and view == 200, f"{anon} {auth} {view}")

        raw = json.loads(open(WL.DEFAULT_LAYOUT).read())
        raw["catalogue"].update(prefix="SKU-", start=10001)
        cp = os.path.join(tmp, "clash.json")
        with open(cp, "w") as f:
            json.dump(raw, f)
        try:
            TS.TwinServer(lay, None, host="127.0.0.1", port=free_port(), weld=WL.load(cp))
            clash = None
        except TS.CatalogueClash as e:
            clash = str(e)
        check("a code in BOTH catalogues stops the server at start (routing could not choose)",
              clash is not None and "SKU-10001" in clash, clash or "it started")

        # -- 4. the page's pure logic under node --------------------------------
        node = shutil.which("node")
        harness = os.path.join(HERE, "js_weld.mjs")
        logic = os.path.join(ROOT, "web", "weld", "weld_logic.js")
        if node is None or not os.path.isfile(harness) or not os.path.isfile(logic):
            why = ("no node on this machine" if node is None else
                   "tests/js_weld.mjs or web/weld/weld_logic.js does not exist yet")
            print(f"\nSKIPPED group 4: {why}, so the weld page logic is UNTESTED here")
        else:
            lp = os.path.join(tmp, "weld_layout.json")
            with open(lp, "w") as f:
                json.dump(WL.load().to_json(), f)
            r = subprocess.run([node, harness, lp, logic,
                                os.path.join(ROOT, "web", "twin", "twin_logic.js")],
                               capture_output=True, text=True, timeout=120)
            try:
                js = json.loads(r.stdout.strip().splitlines()[-1])
                rows = js["checks"]
            except (ValueError, IndexError, KeyError, TypeError):
                rows = None
            if not rows:
                check("the weld page logic ran under node and reported its checks", False,
                      (r.stdout[-800:] + r.stderr[-800:]).strip())
            else:
                for row in rows:
                    check(f"page logic: {row.get('name', '?')}", row.get("ok") is True,
                          str(row.get("detail", "")))
    finally:
        for s in servers:
            s.stop()
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    print("NOTE: NO REAL CAMERA AND NO BROWSER. The weld bay's 3D page is not drawn here.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
