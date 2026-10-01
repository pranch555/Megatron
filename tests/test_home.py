"""test_home.py - the DOORS: the welcome page twin_server.py serves at /, and
what it relays so the page can show the AMR without a cross-origin request.

    python3 tests/test_home.py

    1  the page and its files are served, at / and at /home/
    2  /api/links carries the fan geometry, DERIVED from sensor_fan (never a
       copy of it: CLAUDE.md 13.7 item 4)
    3  probe_console against a fake console: live with its rays, locked,
       offline, and a malformed snapshot that must give no fan rather than a
       wrong one
    4  a running server relays the console's live rays through /api/links
    5  every twin API the page asks for answers
    6  the page's pure logic under node, against the real layouts

What this cannot test: the drawing itself and theme.js's menu, which need a
browser. Those were checked in headless Chromium over DevTools (CLAUDE.md 33).
"""
from __future__ import annotations

import json
import math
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import room_layout as RL          # noqa: E402
import sensor_fan as F            # noqa: E402
import twin_layout as TL          # noqa: E402
import twin_server as TS          # noqa: E402
import weld_layout as WL          # noqa: E402


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def get(url, timeout=5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


class FakeConsole:
    """A stand-in for the robot console's /api/state: `reply` decides what it
    answers, (status, body)."""

    def __init__(self):
        self.reply = (200, {})
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                code, body = fake.reply
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def snapshot(n):
    rays = [round(0.4 + 0.037 * i, 4) for i in range(n)]
    return {"type": "state", "mode": "AUTO", "phase": "auto", "battery_mv": 11800,
            "safety": {"state": "ok", "reasons": []}, "vel": {"v": 0.1234, "w": -0.5},
            "rays": rays, "ray_valid": [1 if i % 7 else 0 for i in range(n)]}


def main() -> int:                                            # noqa: C901
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    tmp = tempfile.mkdtemp(prefix="home_test_")
    fake = FakeConsole()
    servers = []
    n = F.N_ALL
    try:
        # -- 1. the page ---------------------------------------------------------
        port = free_port()
        srv = TS.TwinServer(TL.load(), os.path.join(tmp, "s.json"), host="127.0.0.1", port=port,
                            console=fake.url).start()
        servers.append(srv)
        base = f"http://127.0.0.1:{port}"
        c1, t1, b1 = get(base + "/")
        c2, _, b2 = get(base + "/home/")
        check("GET / serves the doors, both doors in it", c1 == 200 and "text/html" in t1
              and b'data-door="map"' in b1 and b'data-door="twin"' in b1 and b"Pick a door" in b1, f"{c1} {t1}")
        check("GET /home/ serves the same page", c2 == 200 and b2 == b1, str(c2))
        got = {f: get(base + "/home/" + f) for f in ("home.js", "home_logic.js", "home.css")}
        check("the page's script, logic and styles are served with their types",
              all(v[0] == 200 for v in got.values()) and "javascript" in got["home.js"][1]
              and "javascript" in got["home_logic.js"][1] and "text/css" in got["home.css"][1],
              str({k: (v[0], v[1]) for k, v in got.items()}))
        check("the page asks for its files by ABSOLUTE path, since it is served at / and at /home/",
              b'href="/theme/theme.css"' in b1 and b'src="/theme/theme.js"' in b1 and b'src="/home/home.js"' in b1)

        # -- 2. the fan geometry ---------------------------------------------------
        fan = json.loads(get(base + "/api/links")[2])["fan"]
        want = [math.degrees(a) for a in F.all_angles_rad()]
        check("/api/links carries every ray direction, from sensor_fan, in its order",
              len(fan["angles_deg"]) == n == len(want)
              and max(abs(a - b) for a, b in zip(fan["angles_deg"], want)) < 1e-3,
              f"{len(fan['angles_deg'])} angles")
        check("and how to read them: fan rays first, then rear SECTORS of their real width",
              fan["n_fan"] == F.N_FAN and fan["n_rear"] == F.N_REAR
              and abs(fan["rear_sector_deg"] - F.REAR_SPAN_DEG / F.N_REAR) < 1e-3
              and fan["sensor_forward_offset_m"] == F.SENSOR_FORWARD_OFFSET_M
              and fan["dead_zone_m"] == F.SENSOR_DEAD_ZONE_M, json.dumps({k: v for k, v in fan.items() if k != "angles_deg"}))
        dead_ahead = min(range(F.N_FAN), key=lambda i: abs(fan["angles_deg"][i]))
        check("dead ahead is ray 24, not ray 0 (CLAUDE.md 15.5)", dead_ahead == 24, str(dead_ahead))

        # -- 3. the probe ----------------------------------------------------------
        fake.reply = (200, snapshot(n))
        p = TS.probe_console(fake.url)
        r = p.get("radar") or {}
        check("a live console: up, its mode and battery, and its rays to the millimetre",
              p["up"] and p["mode"] == "AUTO" and p["battery_v"] == 11.8
              and len(r.get("rays", [])) == n and r["rays"][3] == round(0.4 + 0.111, 3)
              and r["valid"][7] == 0 and r["valid"][8] == 1 and r["v"] == 0.123 and r["w"] == -0.5,
              json.dumps({k: v for k, v in p.items() if k != "radar"}))
        fake.reply = (403, {"ok": False})
        p = TS.probe_console(fake.url)
        check("a console that wants a token is UP and LOCKED, and shows no fan",
              p["up"] and p.get("locked") and "radar" not in p, json.dumps(p))
        bad = snapshot(n)
        bad["rays"][5] = "far"
        fake.reply = (200, bad)
        p = TS.probe_console(fake.url)
        check("a malformed snapshot is still a console that is up, with NO fan rather than a wrong one",
              p["up"] and p.get("radar") is None, json.dumps({k: v for k, v in p.items() if k != "radar"}))
        nothing = TS.probe_console(f"http://127.0.0.1:{free_port()}")
        check("nothing listening is OFFLINE", nothing["up"] is False and nothing["checked"], json.dumps(nothing))

        # -- 4. the relay ----------------------------------------------------------
        fake.reply = (200, snapshot(n))
        deadline = time.time() + 4 * TS.CONSOLE_POLL_S + 2.0
        links = {}
        while time.time() < deadline:
            links = json.loads(get(base + "/api/links")[2])
            if (links.get("console") or {}).get("radar"):
                break
            time.sleep(0.2)
        rr = (links.get("console") or {}).get("radar") or {}
        check("a running server relays the console's live rays through /api/links",
              len(rr.get("rays", [])) == n and links["console"]["mode"] == "AUTO", json.dumps(links.get("console", {}))[:200])
        check("the probe polls often enough for a fan to read as motion (about 1 Hz)",
              0.5 <= TS.CONSOLE_POLL_S <= 1.5, str(TS.CONSOLE_POLL_S))

        # -- 5. what the page asks the twins for --------------------------------------
        codes = {u: get(base + u)[0] for u in ("/api/layout", "/api/state", "/api/weld/layout",
                                               "/api/weld/state", "/api/room/layout", "/api/room/state")}
        check("every twin answers at the prefix the page uses", all(c == 200 for c in codes.values()), str(codes))

        # -- 6. the page's pure logic under node ----------------------------------------
        node = shutil.which("node")
        harness = os.path.join(HERE, "js_home.mjs")
        logic = os.path.join(ROOT, "web", "home", "home_logic.js")
        if node is None:
            print("\nSKIPPED group 6: no node on this machine, so the doors page logic is UNTESTED here")
        else:
            inputs = os.path.join(tmp, "inputs.json")
            with open(inputs, "w") as f:
                json.dump({"layouts": {"warehouse": TL.load().to_json(), "weld": WL.load().to_json(),
                                       "room": RL.load().to_json()}, "fan": fan}, f)
            r = subprocess.run([node, harness, logic, inputs], capture_output=True, text=True, timeout=120)
            try:
                rows = json.loads(r.stdout.strip().splitlines()[-1])["checks"]
            except (ValueError, IndexError, KeyError, TypeError):
                rows = None
            if not rows:
                check("the doors page logic ran under node and reported its checks", False,
                      (r.stdout[-800:] + r.stderr[-800:]).strip())
            else:
                for row in rows:
                    check(f"page logic: {row.get('name', '?')}", row.get("ok") is True, str(row.get("detail", "")))
    finally:
        for s in servers:
            s.stop()
        fake.stop()
        shutil.rmtree(tmp, ignore_errors=True)

    ok = sum(results)
    print(f"\n{ok}/{len(results)} checks passed")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
