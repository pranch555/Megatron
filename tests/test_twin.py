"""The warehouse digital twin: layout, server, QR reading, and the node hook.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_twin.py

WHAT IS PINNED, in the order a scan travels:

    1  the layout: 240 slots, one code each, geometry that cannot overlap
    2  what a scan MEANS: fill, verify, re-scan, reject - and that it persists
    3  the server over real HTTP: the event stream, the token, traversal
    4  the QR decoder on a real OpenCV encode, and the debouncer
    5  the frame tap: cheap, rate-limited, and unable to raise
    6  the poster holds scans while the server is down and delivers them later
    7  camera_client.CameraColourWorker hands frames to the tap, and a tap
       that throws cannot hurt the colour path
    8  control_node_v3: --twin builds the reader; no --twin builds nothing
    9  end to end: a frame with a code in it fills that code's slot
   10  the page's pure logic under node (routes, event order, clocks)

NO REAL CAMERA AND NO BROWSER. Frames are synthetic; the page's 3D drawing is
not tested here (it was checked by rendering it in headless Chromium).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import twin_layout as TL          # noqa: E402
import twin_server as TS          # noqa: E402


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


def sse_events(url, n, timeout=5.0):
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


def qr_frame(text, px=160, size=(800, 1280)):
    import cv2
    import numpy as np
    img = np.full(size + (3,), 118, np.uint8)
    rng = np.random.default_rng(1)
    img = np.clip(img + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
    m = cv2.QRCodeEncoder.create().encode(text)
    big = cv2.resize(m, (px, px), interpolation=cv2.INTER_NEAREST)
    img[300:300 + px, 500:500 + px] = big[..., None]
    return img


def main() -> int:                                            # noqa: C901
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    tmp = tempfile.mkdtemp(prefix="twin_test_")
    lay = TL.load()

    # -- 1. the layout ------------------------------------------------------
    n = len(lay.slots)
    check("the demo warehouse expands to 12 racks and 240 slots",
          len(lay.racks) == 12 and n == 240, f"{len(lay.racks)} racks, {n} slots")
    codes = [s.code for s in lay.slots.values()]
    check("ONE CODE, ONE SLOT: every code is unique and maps back to its slot",
          len(set(codes)) == n and all(lay.by_code[s.code] is s for s in lay.slots.values()))
    ids = list(lay.slots)
    check("slot ids read rack-bay-level and are unique",
          len(set(ids)) == n and lay.slots["B2-03-2"].bay == 3 and lay.slots["B2-03-2"].level == 2)
    fw, fd = lay.raw["floor"]["w"], lay.raw["floor"]["d"]
    inside = all(0 <= s.scan_x <= fw and 0 <= s.scan_z <= fd for s in lay.slots.values())
    clear = all(not (r.x0 < s.scan_x < r.x1 and r.z0 < s.scan_z < r.z1)
                for s in lay.slots.values() for r in lay.racks)
    check("every scan point is on the floor and outside every rack", inside and clear)
    j = lay.to_json()
    check("/api/layout carries every slot with its code, box size and label",
          len(j["slots"]) == n and all(k in j["slots"][0] for k in ("code", "sx", "sy", "sz", "scan", "label")))
    pre = TL.load()
    check("the prefill and the codes are the SAME on every load (fixed seeds)",
          pre.prefill == lay.prefill and [s.code for s in pre.slots.values()] == codes)

    def bad(mutate):
        raw = json.loads(open(TL.DEFAULT_LAYOUT).read())
        mutate(raw)
        p = os.path.join(tmp, "bad.json")
        with open(p, "w") as f:
            json.dump(raw, f)
        try:
            TL.load(p)
        except TL.LayoutError as e:
            return str(e)
        return None
    e1 = bad(lambda r: r["racks"][0].update(x=25.0))
    e2 = bad(lambda r: r["racks"][1].update(z=0.5))
    e3 = bad(lambda r: r["racks"][0].update(face="+x"))
    e4 = bad(lambda r: r["racks"].append(dict(r["racks"][0])))
    check("a rack off the floor, overlapping, loaded along its axis, or twice is REFUSED",
          all((e1, e2, e3, e4)), f"{e1} | {e2} | {e3} | {e4}")

    # -- 2. what a scan means -----------------------------------------------
    st = TS.TwinState(lay, os.path.join(tmp, "s.json"))
    empty = next(s for s in lay.order if s not in lay.prefill)
    stock = lay.prefill[0]
    r0 = st.rev
    e_fill = st.scan(lay.slots[empty].code)
    e_ver = st.scan(lay.slots[stock].code)
    e_re = st.scan(lay.slots[empty].code)
    e_unk = st.scan("NOT-A-CODE")
    check("an EMPTY slot's code FILLS it, a STOCKED slot's VERIFIES it, a repeat RESCANS",
          (e_fill["result"], e_ver["result"], e_re["result"]) == ("filled", "verified", "rescanned")
          and st.items[empty]["state"] == "verified" and st.items[stock]["state"] == "verified")
    check("an unknown code is REJECTED, changes no slot, and still reaches the feed",
          e_unk["result"] == "unknown" and "slot" not in e_unk and st.feed[0]["code"] == "NOT-A-CODE")
    check("every scan advances rev by exactly one",
          [e["rev"] for e in (e_fill, e_ver, e_re, e_unk)] == [r0 + 1, r0 + 2, r0 + 3, r0 + 4])
    check("a rescan keeps the FIRST time it was verified",
          st.items[empty]["first"] == e_fill["t"] and st.items[empty]["t"] == e_re["t"])
    st2 = TS.TwinState(lay, os.path.join(tmp, "s.json"))
    check("the shelves survive a restart", st2.items == st.items and st2.rev == st.rev)
    raw = json.load(open(os.path.join(tmp, "s.json")))
    raw["digest"] = "somethingelse"
    json.dump(raw, open(os.path.join(tmp, "s.json"), "w"))
    st3 = TS.TwinState(lay, os.path.join(tmp, "s.json"))
    check("a state saved against a DIFFERENT layout is not loaded (it resets)",
          set(st3.items) == set(lay.prefill) and all(v["state"] == "stock" for v in st3.items.values()))

    # -- 3. the server over real HTTP -----------------------------------------
    port = free_port()
    srv = TS.TwinServer(lay, os.path.join(tmp, "srv.json"), host="127.0.0.1", port=port).start()
    base = f"http://127.0.0.1:{port}"
    # The twin page moved under /twin/ when the doors page took / (2026-09-30).
    code, body = http("GET", base + "/twin/")
    check("GET /twin/ serves the twin page, on the shared theme",
          code == 200 and b"twin.js" in body and b"../theme/theme.css" in body and b"page-twin" in body)
    code, body = http("GET", base + "/twin")
    check("GET /twin (no slash) lands on the twin page too", code == 200 and b"twin.js" in body)
    code, _ = http("GET", base + "/twin/vendor/three/three.module.js")
    check("three.js is served LOCALLY, no CDN", code == 200)
    code, body = http("GET", base + "/theme/theme.css")
    check("the shared theme is served beside the twin", code == 200 and b"data-mode=\"night\"" in body)
    c1, _ = http("GET", base + "/../twin_server.py")
    c2, _ = http("GET", base + "/%2e%2e/twin_server.py")
    check("path traversal out of web/twin is refused", c1 == 404 and c2 == 404)

    got = {}

    def listen():
        got["ev"] = sse_events(base + "/api/events", 2, timeout=8.0)
    t = threading.Thread(target=listen, daemon=True)
    t.start()
    time.sleep(0.5)
    target = next(s for s in lay.order if s not in srv.state.items)
    code, body = http("POST", base + "/api/scan", {"code": lay.slots[target].code, "source": "amr"})
    t.join(8.0)
    evs = got.get("ev", [])
    check("the event stream sends a snapshot, then the scan, as it happens",
          [e["event"] for e in evs] == ["snapshot", "scan"] and evs[1]["data"]["slot"] == target
          and evs[1]["data"]["rev"] > evs[0]["data"]["rev"],
          f"{[(e['event'], e['data'].get('rev')) for e in evs]}")
    check("every message carries the SERVER's clock (server_now)",
          all("server_now" in e["data"] for e in evs))
    code, _ = http("POST", base + "/api/scan", {"nocode": 1})
    c2, _ = http("POST", base + "/api/scan", raw=b"notjs")
    check("a scan with no code, or a body that is not JSON, is a 400", code == 400 and c2 == 400)
    code, body = http("POST", base + "/api/simulate", {})
    check("/api/simulate performs a real scan through the same path",
          code == 200 and json.loads(body)["result"] in ("filled", "verified", "rescanned"))
    http("POST", base + "/api/heartbeat", {"source": "amr", "camera": "d455", "fps": 30})
    code, body = http("GET", base + "/api/state")
    snap = json.loads(body)
    check("a heartbeat marks the AMR online, and the state says who is watching",
          snap["amr"]["online"] and snap["amr"]["camera"] == "d455" and "viewers" in snap)
    code, body = http("POST", base + "/api/reset", {})
    code, body = http("GET", base + "/api/state")
    snap = json.loads(body)
    check("reset puts back exactly the opening stock",
          set(snap["items"]) == set(lay.prefill) and snap["stats"]["verified"] == 0)
    try:
        import cv2  # noqa: F401
        code, body = http("GET", base + "/labels?empty=1&limit=5")
        check("/labels prints the requested QR labels", code == 200 and body.count(b'class="label"') == 5)
    except ImportError:
        print("    SKIPPED /labels: no OpenCV in this interpreter")
    srv.stop()

    tport = free_port()
    tsrv = TS.TwinServer(lay, None, host="127.0.0.1", port=tport, token="s3cret").start()
    tb = f"http://127.0.0.1:{tport}"
    a, _ = http("POST", tb + "/api/simulate", {})
    b, _ = http("POST", tb + "/api/simulate", {}, {"X-Twin-Token": "s3cret"})
    c, _ = http("GET", tb + "/api/state")
    check("with --token, a POST without it is 401 and viewing still needs none",
          a == 401 and b == 200 and c == 200)
    tsrv.stop()

    # -- 4. the decoder and the debouncer -------------------------------------
    try:
        import twin_qr as TQ
        dec = TQ.QrDecoder()
    except ImportError:
        print("\nSKIPPED groups 4-9: OpenCV is not installed in this interpreter.")
        dec = None
    if dec is not None:
        import numpy as np
        code = lay.slots[target].code
        check("a code printed into a 1280x800 frame is read back exactly",
              dec.decode(qr_frame(code)) == [code], f"{dec.kind} detector")
        check("a frame with no code in it reads nothing",
              dec.decode(np.full((800, 1280, 3), 120, np.uint8)) == [])
        db = TQ.Debouncer(gone_s=2.0)
        seq = [db.feed(["A"], 0.0), db.feed(["A"], 0.3), db.feed([], 0.6), db.feed(["A"], 1.0),
               db.feed([], 1.5), db.feed(["A"], 4.0), db.feed(["A", "B"], 4.3)]
        check("DEBOUNCE: one report per appearance, a flicker is not a new one",
              seq == [["A"], [], [], [], [], ["A"], ["B"]], str(seq))

        # -- 5. the tap: cheap, rate limited, cannot raise --------------------
        now = [0.0]
        posted = []

        class FakePoster:
            source = "amr"
            info = None

            def send_scan(self, c):
                posted.append(c)

            def start(self):
                pass

            def close(self, timeout=1.0):
                pass

        tap = TQ.QrFrameTap(FakePoster(), hz=3.0, decoder=dec, clock=lambda: now[0])
        frame = qr_frame(code)
        for i in range(30):
            now[0] = i / 30.0
            tap.offer(frame)
        check("at 3 Hz, 30 frames in one second are copied only about 3 times",
              tap.offered == 30 and 2 <= tap.copies <= 4, f"{tap.copies} copies of 30 frames")
        before = tap.errors
        tap.offer(None)
        tap.offer("not an image")
        tap.offer(types.SimpleNamespace(colour_bgr=None))
        check("offer() swallows garbage and never raises into the camera thread",
              tap.errors >= before)
        tap2 = TQ.QrFrameTap(FakePoster(), hz=10.0, decoder=dec).start()
        for _ in range(8):
            tap2.offer(types.SimpleNamespace(colour_bgr=frame))
            time.sleep(0.15)
        tap2.close()
        check("the tap decodes on its OWN thread and reports the code once",
              posted.count(code) == 1 and tap2.reads == 1, f"posted {posted}")

        # -- 6. the poster holds scans while the server is down ---------------
        pport = free_port()
        poster = TQ.TwinPoster(f"http://127.0.0.1:{pport}", heartbeat_s=0.3).start()
        c_hold = lay.slots[lay.order[5]].code
        poster.send_scan(c_hold)
        time.sleep(0.8)
        down_ok = poster.server_ok is False and poster.sent == 0
        psrv = TS.TwinServer(lay, None, host="127.0.0.1", port=pport).start()
        deadline = time.time() + 8.0
        while time.time() < deadline and poster.sent == 0:
            time.sleep(0.1)
        delivered = lay.order[5] in psrv.state.items and psrv.state.items[lay.order[5]]["state"] == "verified"
        poster.close()
        psrv.stop()
        check("a scan made while the server is DOWN is held and delivered when it is up",
              down_ok and delivered, f"sent {poster.sent}, failed {poster.failed}")

        # -- 7. camera_client hands frames to the tap --------------------------
        import camera_client as CC
        seen = []

        class Sub:
            def __init__(self, f):
                self.f = f

            def recv(self, timeout_ms=0):
                return self.f

        fr = types.SimpleNamespace(colour_bgr=frame, t_capture_ns=time.time_ns(),
                                   t_rx_ns=time.time_ns())
        w = CC.CameraColourWorker(None, CC.PoseBuffer(), frame_tap=seen.append)
        w._sub = Sub(fr)
        w._once()
        check("CameraColourWorker hands EVERY frame to the tap before any gate",
              seen == [fr] and w.frames == 1)

        def boom(f):
            raise RuntimeError("twin bug")
        w2 = CC.CameraColourWorker(None, CC.PoseBuffer(), frame_tap=boom)
        w2._sub = Sub(fr)
        w2._once()
        check("a tap that THROWS costs the twin only: counted, and the frame is still processed",
              w2.tap_errors == 1 and w2.frames == 1 and w2.no_pose == 1)
        w3 = CC.CameraColourWorker(None, CC.PoseBuffer())
        check("with no tap the worker is exactly what it was (frame_tap None)",
              w3.frame_tap is None and w3.tap_errors == 0)

        # -- 8. the node's --twin wiring ---------------------------------------
        import control_node_v3 as CN
        ns = types.SimpleNamespace(twin="", twin_hz=3.0, twin_token="", camera=CN.CAMERA_LOCAL)
        none = CN.build_twin_tap(ns, lambda s: None)
        ns.twin = "http://127.0.0.1:1"
        built = CN.build_twin_tap(ns, lambda s: None)
        check("control_node_v3: no --twin builds nothing, --twin builds the reader",
              none is None and isinstance(built, TQ.QrFrameTap) and built.hz == 3.0
              and built.poster.url == "http://127.0.0.1:1")
        helptext = subprocess.run([sys.executable, os.path.join(ROOT, "control_node_v3.py"), "--help"],
                                  capture_output=True, text=True, cwd=ROOT, timeout=120)
        check("control_node_v3 --help renders and lists --twin",
              helptext.returncode == 0 and "--twin URL" in helptext.stdout)

        # -- 9. end to end -----------------------------------------------------
        eport = free_port()
        esrv = TS.TwinServer(lay, None, host="127.0.0.1", port=eport).start()
        want = next(s for s in lay.order if s not in esrv.state.items)
        etap = TQ.QrFrameTap(TQ.TwinPoster(f"http://127.0.0.1:{eport}"), hz=5.0, decoder=dec).start()
        ef = qr_frame(lay.slots[want].code)
        deadline = time.time() + 8.0
        while time.time() < deadline and want not in esrv.state.items:
            etap.offer(types.SimpleNamespace(colour_bgr=ef))
            time.sleep(0.1)
        etap.close()
        esrv.stop()
        check("END TO END: a frame showing a code fills THAT code's slot on the server",
              esrv.state.items.get(want, {}).get("state") == "verified",
              f"{lay.slots[want].code} -> {want}")

    # -- 10. the page's pure logic under node ---------------------------------
    node = shutil.which("node")
    if node is None:
        print("\nSKIPPED group 10: no node on this machine, so the page logic is UNTESTED here")
    else:
        lp = os.path.join(tmp, "layout.json")
        with open(lp, "w") as f:
            json.dump(lay.to_json(), f)
        r = subprocess.run([node, os.path.join(HERE, "js_twin.mjs"), lp,
                            os.path.join(ROOT, "web", "twin", "twin_logic.js")],
                           capture_output=True, text=True, timeout=120)
        try:
            js = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            js = {}
            print(r.stdout, r.stderr)
        ro = js.get("routes", {})
        check("the AMR has a route from its dock to all 240 scan points, none through a rack",
              ro.get("slots") == 240 and ro.get("blockedSegs") == 0 and ro.get("straightFallbacks") == 0
              and js.get("throughRack") == 0, str(ro))
        o = js.get("order", {})
        check("a scan at or below the snapshot's rev is dropped; above it, applied ONCE",
              o.get("stale") and o.get("fresh") and o.get("again") and o.get("filled") == 1
              and o.get("feed") == 1, str(o))
        df = js.get("diff", {})
        check("a later snapshot reports exactly what was added, removed and changed",
              df == {"added": ["B1-01-1"], "removed": ["A1-01-2"], "changed": ["A1-01-1"]}, str(df))
        check("'how long ago' is measured on the SERVER's clock, not the browser's",
              js.get("clock", {}).get("ago") == "just now", str(js.get("clock")))
        sr = js.get("search", {})
        check("search finds a code, a slot id and a rack; nonsense finds nothing",
              sr.get("code") == [sr.get("expect")] and sr.get("slot") == [sr.get("expect")]
              and sr.get("rack") == 20 and sr.get("none") == 0, str(sr))
        check("time words read naturally",
              js.get("fmt") == ["just now", "30 s ago", "2 min ago", "2 h ago", "never"], str(js.get("fmt")))

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    print("NOTE: NO REAL CAMERA AND NO BROWSER. QR frames are synthetic, and the "
          "3D page\n      was checked by rendering it in headless Chromium, not here.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
