"""twin_server.py - the digital twin's server. Python standard library only.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python twin_server.py            # port 8090

then open the printed URL on any laptop or phone on the same network.

WHAT THIS IS. A read-mostly view of a DRAWN warehouse (`twin_layout.py`,
`web/twin/demo_warehouse.json`) whose racks fill in live as the AMR reads QR
codes. Each catalogue code belongs to exactly one slot. A scan arrives as one
small POST, the server decides what it means, saves it, and pushes it to
every open browser within a frame.

    GET  /                  the DOORS: the welcome page (web/home/)
    GET  /twin/             the warehouse twin (web/twin/)
    GET  /home/ /twin/ /theme/<file>
                            static files, path-traversal checked; nothing else
                            under web/ is served from here
    GET  /api/links         where the AMR map is, and whether it is up
    GET  /api/layout        racks, slots, zones, walls: everything to draw
    GET  /api/state         one snapshot as JSON, for curl
    GET  /api/events        SERVER-SENT EVENTS: a snapshot, then every change
    POST /api/scan          {"code": "SKU-10042", "source": "amr"}
    POST /api/heartbeat     {"source": "amr", "camera": "d455", ...}
    POST /api/simulate      scan one random catalogue code (the demo button)
    POST /api/reset         back to the opening stock

WHY SERVER-SENT EVENTS AND NOT THE CONSOLE'S WEBSOCKET. Everything here flows
one way, server to browser; the only inputs are POSTs from the scanner and
the demo buttons. EventSource reconnects by itself and needs no framing code,
so this file carries none of webserver.py's RFC 6455 codec.

NOTHING HERE CAN DRIVE THE TANK. It is a different process on a different
port from the operator console, with no route to `tank_api.CommandQueue`.
A manager's browser pointed at this can fill a picture of a shelf and nothing
else. That separation is the reason it is its own server.

TWO CLOCKS. Every message carries `server_now`, and the page measures "how
long ago" against the SERVER's clock, never its own: a manager's laptop is
not synchronised with the Jetson, and CLAUDE.md 15.4 is what comparing two
unsynchronised clocks does.

SILENCE MUST NOT LOOK LIKE WORKING (CLAUDE.md 26.1). The page shows two
separate liveness facts: is the page connected to this server (a `ping`
every PING_S), and is anything actually scanning (a heartbeat from the AMR
younger than AMR_OFFLINE_S). "Connected, AMR offline" and "connected, AMR
scanning, nothing in view" are different states and are drawn differently.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import twin_layout

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")
# Only these folders of web/ are served from here. The AMR console's own files
# live in web/ too and are served by the robot (webserver.py); opened from
# this port it would reach for a websocket that is not here.
STATIC_ROOTS = ("home", "twin", "theme")
DEFAULT_CONSOLE = "http://127.0.0.1:8080"
CONSOLE_POLL_S = 2.0
DEFAULT_STATE = os.path.join(HERE, "twin_data", "state.json")
DEFAULT_PORT = 8090

PING_S = 5.0                # keepalive on the event stream
AMR_OFFLINE_S = 6.0         # three missed 2 s heartbeats
AMR_EVENT_MIN_S = 2.0       # heartbeats are re-broadcast at most this often
FEED_LEN = 40               # recent scans kept for a page that loads late
CLIENT_QUEUE = 512          # events a slow browser may fall behind by
MAX_BODY = 64 * 1024        # nothing legitimate POSTs more than a few bytes
MAX_CODE_LEN = 128

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".woff2": "font/woff2",
}

# Slot states. EMPTY is the absence of an entry, so a snapshot only ever
# lists what is on a shelf.
STOCK = "stock"             # on the shelf, not yet read by the AMR
VERIFIED = "verified"       # the AMR read its code

# What a scan did. One word each, so the page and the tests agree on them.
FILLED = "filled"           # the slot was empty; a box appears
CONFIRMED = "verified"      # the slot held stock; its tag turns green
RESCANNED = "rescanned"     # already verified; its time is refreshed
UNKNOWN = "unknown"         # not in the catalogue; shown, never dropped


class TwinState:
    """Everything that changes, under one lock, saved on every change.

    `rev` increases by one per change. A browser that receives a snapshot at
    rev N ignores any queued event at or below N, so subscribing before the
    snapshot is taken (which the handler does, to lose nothing) cannot apply
    an event twice.
    """

    def __init__(self, layout: twin_layout.Layout, path: Optional[str]):
        self.layout = layout
        self.path = path
        self.lock = threading.Lock()
        self.rev = 0
        self.items: Dict[str, Dict[str, Any]] = {}
        self.feed: Deque[Dict[str, Any]] = deque(maxlen=FEED_LEN)
        self.counts = {FILLED: 0, CONFIRMED: 0, RESCANNED: 0, UNKNOWN: 0}
        self.amr: Dict[str, Any] = {"online": False, "t": 0.0}
        self._amr_sent = 0.0
        if not self._load():
            self._reset_locked()
            self._save()

    # -- persistence --------------------------------------------------------

    def _load(self) -> bool:
        if not self.path or not os.path.exists(self.path):
            return False
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        # A state saved against a DIFFERENT layout would put boxes on slots
        # that no longer exist, or on the wrong ones. Start fresh instead.
        if d.get("digest") != self.layout.digest:
            return False
        items = {k: v for k, v in (d.get("items") or {}).items()
                 if k in self.layout.slots}
        self.items = items
        self.rev = int(d.get("rev", 0))
        self.feed.extend(d.get("feed") or [])
        self.counts.update(d.get("counts") or {})
        return True

    def _save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"digest": self.layout.digest, "rev": self.rev,
                       "items": self.items, "feed": list(self.feed),
                       "counts": self.counts}, f)
        os.replace(tmp, self.path)

    # -- changes -------------------------------------------------------------

    def _reset_locked(self) -> None:
        now = time.time()
        self.items = {sid: {"state": STOCK, "t": now, "source": "stock"}
                      for sid in self.layout.prefill}
        self.feed.clear()
        self.counts = {FILLED: 0, CONFIRMED: 0, RESCANNED: 0, UNKNOWN: 0}
        self.rev += 1

    def reset(self) -> Dict[str, Any]:
        with self.lock:
            self._reset_locked()
            self._save()
            return self._snapshot_locked()

    def scan(self, code: str, source: str = "amr",
             t: Optional[float] = None) -> Dict[str, Any]:
        """Apply one read and return the event to broadcast."""
        code = str(code).strip()[:MAX_CODE_LEN]
        now = time.time() if t is None else float(t)
        with self.lock:
            slot = self.layout.by_code.get(code)
            if slot is None:
                result = UNKNOWN
            else:
                prev = self.items.get(slot.id)
                if prev is None:
                    result = FILLED
                elif prev.get("state") == STOCK:
                    result = CONFIRMED
                else:
                    result = RESCANNED
                first = (prev or {}).get("first", now) if result == RESCANNED else now
                self.items[slot.id] = {"state": VERIFIED, "t": now,
                                       "first": first, "source": source}
            self.counts[result] = self.counts.get(result, 0) + 1
            self.rev += 1
            ev = {"rev": self.rev, "result": result, "code": code,
                  "source": source, "t": now}
            if slot is not None:
                ev.update(slot=slot.id, name=slot.name, label=slot.label(),
                          category=slot.category)
            self.feed.appendleft(ev)
            self._save()
            return ev

    def simulate(self, rng: random.Random) -> Dict[str, Any]:
        """Scan a random catalogue code, preferring EMPTY slots so the demo
        button usually makes a box appear rather than a tag change colour."""
        with self.lock:
            empty = [s for s in self.layout.order if s not in self.items]
            stock = [s for s, v in self.items.items() if v.get("state") == STOCK]
        pool = empty if (empty and (rng.random() < 0.75 or not stock)) else stock
        if not pool:
            pool = list(self.layout.order)
        sid = rng.choice(pool)
        return self.scan(self.layout.slots[sid].code, source="sim")

    def heartbeat(self, info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Record an AMR heartbeat. Returns an event only when it is worth
        broadcasting: the AMR just came online, or AMR_EVENT_MIN_S passed."""
        now = time.time()
        with self.lock:
            was = self.amr.get("online", False)
            keep = {k: info[k] for k in ("source", "camera", "fps", "frames",
                                         "decodes", "last_code", "scan_hz",
                                         "decode_ms")
                    if k in info}
            self.amr = dict(keep, online=True, t=now)
            if was and now - self._amr_sent < AMR_EVENT_MIN_S:
                return None
            self._amr_sent = now
            return dict(self.amr)

    def tick(self) -> Optional[Dict[str, Any]]:
        """Called once a second. Emits one `amr` event when heartbeats stop."""
        now = time.time()
        with self.lock:
            if self.amr.get("online") and now - self.amr.get("t", 0) > AMR_OFFLINE_S:
                self.amr = dict(self.amr, online=False)
                return dict(self.amr)
        return None

    def _snapshot_locked(self) -> Dict[str, Any]:
        n = len(self.layout.slots)
        filled = len(self.items)
        verified = sum(1 for v in self.items.values() if v.get("state") == VERIFIED)
        return {"rev": self.rev, "digest": self.layout.digest,
                "items": self.items, "feed": list(self.feed),
                "counts": dict(self.counts), "amr": dict(self.amr),
                "stats": {"slots": n, "filled": filled, "verified": verified}}

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self._snapshot_locked()))


class Hub:
    """Fan-out to every open event stream. A browser that stops reading gets
    its queue filled and is then DROPPED, rather than holding up everyone
    else or growing without bound."""

    def __init__(self):
        self.lock = threading.Lock()
        self.clients: List["queue.Queue[Tuple[str, Dict[str, Any]]]"] = []

    def subscribe(self) -> "queue.Queue":
        q: "queue.Queue" = queue.Queue(maxsize=CLIENT_QUEUE)
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q: "queue.Queue") -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def publish(self, kind: str, data: Dict[str, Any]) -> None:
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait((kind, data))
            except queue.Full:
                self.unsubscribe(q)
                try:
                    q.put_nowait(("_drop", {}))
                except queue.Full:
                    pass

    def __len__(self) -> int:
        with self.lock:
            return len(self.clients)


class TwinServer:
    def __init__(self, layout: twin_layout.Layout, state_path: Optional[str],
                 host: str = "0.0.0.0", port: int = DEFAULT_PORT,
                 token: str = "", web_dir: str = WEB_DIR, seed: int = 0,
                 console: str = DEFAULT_CONSOLE):
        self.layout = layout
        self.layout_json = json.dumps(layout.to_json()).encode("utf-8")
        self.state = TwinState(layout, state_path)
        self.hub = Hub()
        self.host, self.port = host, int(port)
        self.token = token
        self.web_dir = os.path.realpath(web_dir)
        self.rng = random.Random(seed)
        self.stopping = threading.Event()
        self.console = console.rstrip("/") if console else ""
        self.console_status: Dict[str, Any] = {"up": False, "checked": False}
        self.httpd: Optional[ThreadingHTTPServer] = None
        self._threads: List[threading.Thread] = []

    # -- the actions, shared by HTTP and by tests ---------------------------

    def do_scan(self, code: str, source: str = "amr") -> Dict[str, Any]:
        ev = self.state.scan(code, source)
        self.hub.publish("scan", self._stamp(ev))
        return ev

    def do_simulate(self) -> Dict[str, Any]:
        ev = self.state.simulate(self.rng)
        self.hub.publish("scan", self._stamp(ev))
        return ev

    def do_reset(self) -> Dict[str, Any]:
        snap = self.state.reset()
        self.hub.publish("snapshot", self._stamp(snap))
        return snap

    def do_heartbeat(self, info: Dict[str, Any]) -> None:
        ev = self.state.heartbeat(info)
        if ev is not None:
            self.hub.publish("amr", self._stamp(ev))

    @staticmethod
    def _stamp(d: Dict[str, Any]) -> Dict[str, Any]:
        return dict(d, server_now=time.time())

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> "TwinServer":
        server = self

        class Handler(_Handler):
            twin = server

        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        for target, name in ((self.httpd.serve_forever, "twin-http"),
                             (self._ticker, "twin-tick"),
                             (self._watch_console, "twin-console")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def _ticker(self) -> None:
        while not self.stopping.wait(1.0):
            ev = self.state.tick()
            if ev is not None:
                self.hub.publish("amr", self._stamp(ev))

    def _watch_console(self) -> None:
        """Ask the robot console how the AMR is, for the doors page.

        Server side, so the browser needs no cross-origin permission, and on
        its own thread, so a robot that is off costs a timed-out request every
        CONSOLE_POLL_S and nothing else. A console started with --token answers
        401: that is still a console that is UP, and the page says so."""
        while not self.stopping.is_set():
            self.console_status = probe_console(self.console)
            self.stopping.wait(CONSOLE_POLL_S)

    def links(self) -> Dict[str, Any]:
        """What /api/links serves."""
        port = None
        try:
            port = urlparse(self.console).port if self.console else None
        except ValueError:
            port = None
        return {"console_port": port or 8080, "twin_port": self.port,
                "console": dict(self.console_status)}

    def stop(self) -> None:
        self.stopping.set()
        self.hub.publish("_drop", {})
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()

    def urls(self) -> List[Tuple[str, str]]:
        # webserver.TankServer's enumeration needs only `host` and `port`, and
        # it is the tested one (tests/test_web_console.test_addresses), so it
        # is borrowed rather than copied. A second copy would drift.
        import webserver
        probe = webserver.TankServer.__new__(webserver.TankServer)
        probe.host, probe.port = self.host, self.port
        return probe.urls()


def probe_console(base: str, timeout: float = 1.0) -> Dict[str, Any]:
    """One look at the AMR console's /api/state, summarised for the doors.

    Returns {"up": False} when nothing answers. The numbers are the robot's
    own; nothing is estimated here."""
    import urllib.error
    import urllib.request
    out: Dict[str, Any] = {"up": False, "checked": True, "t": time.time()}
    if not base:
        return out
    try:
        with urllib.request.urlopen(base + "/api/state", timeout=timeout) as r:
            snap = json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        out.update(up=e.code in (401, 403), locked=e.code in (401, 403))
        return out
    except Exception:                           # noqa: BLE001
        return out
    safety = snap.get("safety") or {}
    mv = snap.get("battery_mv")
    out.update(up=True, mode=str(snap.get("mode") or ""), phase=str(snap.get("phase") or ""),
               safety=str(safety.get("state") or "") if isinstance(safety, dict) else "",
               battery_v=round(mv / 1000.0, 2) if isinstance(mv, (int, float)) and mv > 0 else None)
    return out


class _Handler(BaseHTTPRequestHandler):
    twin: TwinServer
    server_version = "TwinServer/1"
    # A client that promises a body and never sends it would otherwise hold
    # its thread forever. Also bounds a WRITE to a browser that has stopped
    # reading the event stream; that stream is dropped, as Hub intends.
    timeout = 15

    def log_message(self, fmt, *args):         # the console stays readable
        pass

    # -- GET -----------------------------------------------------------------

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        if path == "/api/layout":
            return self._bytes(200, self.twin.layout_json, "application/json")
        if path == "/api/links":
            return self._json(200, TwinServer._stamp(self.twin.links()))
        if path == "/api/state":
            snap = self.twin.state.snapshot()
            snap["viewers"] = len(self.twin.hub)
            return self._json(200, TwinServer._stamp(snap))
        if path == "/api/events":
            return self._events()
        if path == "/labels":
            return self._labels(parse_qs(u.query))
        if path in ("", "/", "/index.html"):
            return self._static("home/index.html")
        if path == "/twin":
            # Relative asset paths in the twin page need the trailing slash.
            self.send_response(301)
            self.send_header("Location", "/twin/" + (("?" + u.query) if u.query else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if path.endswith("/"):
            path += "index.html"
        rel = unquote(path.lstrip("/"))
        if rel.split("/", 1)[0] not in STATIC_ROOTS:
            return self._json(404, {"ok": False, "error": "not found"})
        return self._static(rel)

    def _labels(self, query: Dict[str, list]):
        """Printable QR labels, made on request. OpenCV is imported HERE and
        only here, so the server itself stays standard-library only and still
        runs on a machine without it; that machine just cannot print."""
        try:
            import twin_qr_sheet
        except ImportError as e:
            return self._json(501, {"ok": False, "error": f"labels need OpenCV: {e}"})
        q = {k: (v[0] if v else "") for k, v in query.items()}
        try:
            limit = int(q.get("limit") or 0)
        except ValueError:
            limit = 0
        slots = twin_qr_sheet.pick(self.twin.layout, rack=q.get("rack", ""),
                                   empty=q.get("empty", "") not in ("", "0"),
                                   limit=limit)
        body = twin_qr_sheet.render_html(self.twin.layout, slots)
        return self._bytes(200, body.encode("utf-8"), CONTENT_TYPES[".html"])

    def _static(self, rel: str):
        root = self.twin.web_dir
        full = os.path.realpath(os.path.join(root, rel))
        if not (full == root or full.startswith(root + os.sep)) or not os.path.isfile(full):
            return self._json(404, {"ok": False, "error": "not found"})
        ext = os.path.splitext(full)[1].lower()
        with open(full, "rb") as f:
            body = f.read()
        return self._bytes(200, body, CONTENT_TYPES.get(ext, "application/octet-stream"))

    def _events(self):
        hub, state = self.twin.hub, self.twin.state
        # SUBSCRIBE FIRST, then snapshot. Anything that lands in between is
        # queued AND in the snapshot; the page drops it by `rev`.
        q = hub.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self._sse("snapshot", TwinServer._stamp(state.snapshot()))
            while not self.twin.stopping.is_set():
                try:
                    kind, data = q.get(timeout=PING_S)
                except queue.Empty:
                    kind, data = "ping", {"server_now": time.time()}
                if kind == "_drop":
                    break
                self._sse(kind, data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            hub.unsubscribe(q)

    def _sse(self, kind: str, data: Dict[str, Any]) -> None:
        payload = f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(payload)
        self.wfile.flush()

    # -- POST ----------------------------------------------------------------

    def do_POST(self):
        u = urlparse(self.path)
        if not self._authorised(parse_qs(u.query)):
            return self._json(401, {"ok": False, "error": "bad or missing token"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self._json(413, {"ok": False, "error": "body too large"})
        raw = self.rfile.read(n) if n > 0 else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except (ValueError, UnicodeDecodeError) as e:
            return self._json(400, {"ok": False, "error": f"bad JSON: {e}"})

        tw = self.twin
        if u.path == "/api/scan":
            code = body.get("code")
            if not isinstance(code, str) or not code.strip():
                return self._json(400, {"ok": False, "error": "need a non-empty 'code'"})
            ev = tw.do_scan(code, str(body.get("source", "amr"))[:32])
            return self._json(200, {"ok": ev["result"] != UNKNOWN, **ev})
        if u.path == "/api/heartbeat":
            tw.do_heartbeat(body)
            return self._json(200, {"ok": True})
        if u.path == "/api/simulate":
            return self._json(200, {"ok": True, **tw.do_simulate()})
        if u.path == "/api/reset":
            snap = tw.do_reset()
            return self._json(200, {"ok": True, "rev": snap["rev"]})
        return self._json(404, {"ok": False, "error": "unknown endpoint"})

    def _authorised(self, query: Dict[str, list]) -> bool:
        tok = self.twin.token
        if not tok:
            return True
        got = self.headers.get("X-Twin-Token") or (query.get("token") or [""])[0]
        return got == tok

    # -- replies -------------------------------------------------------------

    def _json(self, code: int, obj: Any):
        return self._bytes(code, json.dumps(obj).encode("utf-8"), "application/json")

    def _bytes(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="serve the warehouse digital twin and fill it from QR scans")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--layout", default=twin_layout.DEFAULT_LAYOUT,
                    help="the warehouse JSON (default web/twin/demo_warehouse.json)")
    ap.add_argument("--state", default=DEFAULT_STATE,
                    help="where the shelf contents are saved between runs "
                         "(default twin_data/state.json)")
    ap.add_argument("--reset", action="store_true",
                    help="start from the opening stock, discarding saved scans")
    ap.add_argument("--console", default=DEFAULT_CONSOLE,
                    help="the AMR console (control_node_v3 or sim_server), as "
                         "this machine reaches it. The doors page shows whether "
                         "it is up; the browser opens it on its own hostname "
                         "at this URL's port. Default http://127.0.0.1:8080")
    ap.add_argument("--token", default="",
                    help="if set, every POST must carry it as the X-Twin-Token "
                         "header or ?token=. Viewing never needs it.")
    a = ap.parse_args()

    layout = twin_layout.load(a.layout)
    tw = TwinServer(layout, a.state, host=a.host, port=a.port, token=a.token,
                    console=a.console)
    if a.reset:
        tw.state.reset()
    tw.start()
    snap = tw.state.snapshot()["stats"]
    print(f"\n  MEGATRON DOORS and DIGITAL TWIN   {layout.raw.get('name', '')}: {len(layout.racks)} racks, "
          f"{snap['slots']} slots, {snap['filled']} on shelves, "
          f"{snap['verified']} verified by the AMR")
    for url, label in tw.urls():
        print(f"    {url:32s} {label}")
    print(f"\n  scans come in on POST /api/scan. From the robot:"
          f"\n    ./run_tank.sh --camera local --twin http://localhost:{tw.port}"
          f"\n  or with no robot at all:"
          f"\n    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake\n")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        tw.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
