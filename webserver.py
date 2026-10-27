"""webserver.py - the frontend transport. Python standard library only.

The Jetson venv is numpy, torch and smbus2 (see requirements.txt). There is no
Flask, no FastAPI, no `websockets`, and adding them to a robot that currently
has a reproducible five-package environment is a bad trade for what is, at
bottom, one socket upgrade and a frame codec. So this file implements RFC 6455
server-side directly, on top of `http.server`.

    GET  /                 the console (web/index.html)
    GET  /<file>           anything else under web/, path-traversal checked
    GET  /ws               the WebSocket upgrade. Two optional flags:
                           ?maps=0      state frames only, no map or cloud.
                                        For a viewer that wants the pose and
                                        not the megabytes (twin_server's room
                                        twin), so it costs the robot one
                                        snapshot serialisation per tick and
                                        none of the cloud's per-client deltas.
                           ?readonly=1  every command on this connection is
                                        refused with an ack, so a viewer that
                                        must not drive the AMR CANNOT, whatever
                                        its own code does.
    GET  /api/state        one snapshot as JSON, for curl and for debugging
    POST /api/cmd          one command as JSON, for curl and for debugging.
                           Fire-and-forget (202 "queued") unless ?wait=1,
                           which holds the request until the control loop
                           ACKS it and returns that ack (200), or 504 after
                           CMD_WAIT_S. The room twin's "drive there" uses it,
                           because a goal the robot refuses has to say why.

WHAT GOES DOWN THE SOCKET

    text frames    state snapshots at 10 Hz, and acks, as JSON
    binary frames  the world map, run-length encoded, only when its revision
                   changes and at most at 2 Hz

CONTROL_API.md rule: the map is big and slow, the state is small and fast, so
they travel separately. `map_rev` rides in every state frame, so a UI always
knows whether the map it is drawing is stale.

THE 50 Hz LOOP MUST NEVER BLOCK ON A SOCKET. Nothing here runs on it. The
server owns its own threads, reads a `SnapshotBuffer` that the loop publishes
into, and pushes commands onto a `CommandQueue` the loop drains when it likes.
A client that stops reading gets its own socket buffer filled and then dropped;
the tank does not care.

KNOWN, DELIBERATE LIMITATION: the GRID layers are sent WHOLE, not as deltas. A
16 x 16 m room at 5 cm run-length encodes to a few kB, which at 2 Hz is nothing
on a LAN. Deltas are the right answer for a 40 m warehouse and are not built
for those two. Saying so here rather than discovering it at 40 m.

The CLOUD layer is the exception and it had to be: a voxelised LiDAR cloud is
megabytes, not kilobytes, and re-sending it twice a second would saturate the
link within seconds of the room filling in. So it is streamed as a delta:
`map_source` may declare a parameter, and it is then handed this connection's
{layer: last_cursor_sent} dict and returns only what that client is missing.

THE CURSOR IS OPAQUE HERE, AND DELIBERATELY SO. This server stores whatever
the layer returned as the first element of its tuple, compares it for equality
to decide whether anything moved, and hands it straight back. It does not know
and must not know what is inside it. That matters now the cloud can DELETE:
its cursor carries an epoch and a count for the append stream AND a position
in the retirement list, because those two advance independently - a frame that
retires ten voxels and adds none has the same append count as the frame before
it, and a server that unpacked the cursor and deduplicated on the count alone
would never deliver a single deletion. See cloud_map.parse_cursor.

NO AUTHENTICATION BY DEFAULT. This is a robot on a lab LAN. `--token` adds a
shared secret checked on both the WebSocket upgrade and the REST endpoints,
which is worth turning on the moment the Jetson is on a network with anyone
else. It is not TLS and does not pretend to be.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import inspect
import json
import mimetypes
import os
import socket
import struct
import subprocess
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONT = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA

MAX_CLIENT_FRAME = 1 << 20        # 1 MB. Nothing a UI sends is near this.
STATE_HZ = 10.0
MAP_HZ = 2.0
PING_EVERY_S = 15.0
# POST /api/cmd?wait=1: how long to hold the request for the loop's ack. The
# loop drains commands every 20 ms step; a goto plans a route first, which
# measured 22-27 ms on the robot's maps (CLAUDE.md 22.12). Three seconds is
# a loop that has stopped, not a slow one.
CMD_WAIT_S = 3.0

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

MAP_MAGIC = b"TMAP"


# ---------------------------------------------------------------------------
# RFC 6455 frame codec
# ---------------------------------------------------------------------------

def encode_frame(payload: bytes, opcode: int = OP_TEXT, fin: bool = True) -> bytes:
    """Server to client, so never masked (RFC 6455 section 5.1)."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        head = struct.pack("!BB", b0, n)
    elif n < (1 << 16):
        head = struct.pack("!BBH", b0, 126, n)
    else:
        head = struct.pack("!BBQ", b0, 127, n)
    return head + payload


def _recv_exactly(rfile, n: int) -> bytes:
    """`rfile.read(n)` on a socket file can return short. Loop until it does
    not, and treat a genuine short read as the peer having gone."""
    chunks, got = [], 0
    while got < n:
        b = rfile.read(n - got)
        if not b:
            raise ConnectionError("peer closed mid-frame")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def read_frame(rfile):
    """One frame. Returns (fin, opcode, payload). Raises on a protocol error.

    Client frames MUST be masked; an unmasked one is a protocol violation and
    is rejected rather than tolerated, because tolerating it is how a proxy
    injecting frames goes unnoticed.
    """
    b0, b1 = struct.unpack("!BB", _recv_exactly(rfile, 2))
    fin = bool(b0 & 0x80)
    if b0 & 0x70:
        raise ValueError("RSV bits set but no extension was negotiated")
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", _recv_exactly(rfile, 2))[0]
    elif n == 127:
        n = struct.unpack("!Q", _recv_exactly(rfile, 8))[0]
    if not masked:
        raise ValueError("client frame was not masked")
    if n > MAX_CLIENT_FRAME:
        raise ValueError(f"client frame of {n} bytes exceeds the {MAX_CLIENT_FRAME} cap")
    if opcode in (OP_CLOSE, OP_PING, OP_PONG):
        # Control frames: never fragmented, payload never over 125 bytes.
        if not fin or n > 125:
            raise ValueError("malformed control frame")
    key = _recv_exactly(rfile, 4)
    data = bytearray(_recv_exactly(rfile, n))
    for i in range(n):
        data[i] ^= key[i & 3]
    return fin, opcode, bytes(data)


def accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


# ---------------------------------------------------------------------------
# one connection
# ---------------------------------------------------------------------------

class WSConnection:
    """A live socket. Writes are serialised; reads happen on one thread."""

    def __init__(self, sock: socket.socket, rfile, wfile):
        self.sock = sock
        self.rfile = rfile
        self.wfile = wfile
        self._wlock = threading.Lock()
        self.open = True

    def send(self, payload: bytes, opcode: int = OP_TEXT) -> bool:
        if not self.open:
            return False
        try:
            with self._wlock:
                self.wfile.write(encode_frame(payload, opcode))
                self.wfile.flush()
            return True
        except (OSError, ValueError):
            self.open = False
            return False

    def send_json(self, obj: Any) -> bool:
        return self.send(json.dumps(obj, separators=(",", ":")).encode("utf-8"),
                         OP_TEXT)

    def send_binary(self, blob: bytes) -> bool:
        return self.send(blob, OP_BINARY)

    def ping(self) -> bool:
        return self.send(b"", OP_PING)

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self.open:
            self.send(struct.pack("!H", code) + reason.encode("utf-8"), OP_CLOSE)
        self.open = False
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# the server
# ---------------------------------------------------------------------------

def _accepts_one_arg(fn: Optional[Callable]) -> bool:
    """Does `fn` take a positional argument we may hand the cursor dict to?

    Bound methods, plain functions and callables with __call__ all answer
    correctly; anything introspection cannot read answers False, which is the
    safe direction - the source is then called the old way and simply never
    sees a cursor.
    """
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    for p in params:
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            return True
        if p.kind is p.VAR_POSITIONAL:
            return True
    return False


class TankServer:
    """Serves the console and bridges it to the control loop.

    `snapshots`  a tank_api.SnapshotBuffer the loop publishes into
    `commands`   a tank_api.CommandQueue the loop drains
    `map_source` callable returning (rev, header_dict, payload) or None, or a
                 LIST of those - one per layer. Called at most at MAP_HZ and
                 only from server threads, so it must take whatever lock it
                 needs itself.

                 If it declares a parameter, it is handed this connection's
                 {layer: last_cursor_sent} dict. That is what makes a DELTA
                 layer possible: the point cloud is far too big to re-send
                 whole at MAP_HZ, so each client is sent only what it does not
                 have. A source that takes no argument is unchanged and gets
                 nothing, which is every caller that predates the cloud layer.

                 The cursor is whatever the layer put first in its tuple and
                 it is OPAQUE: stored, compared for equality, handed back.
                 The cloud's is a pair - where its append stream and its
                 retirement list have each reached - and nothing here may
                 assume it is a number.
    """

    def __init__(self, snapshots, commands, map_source: Optional[Callable] = None,
                 host: str = "0.0.0.0", port: int = 8080,
                 token: str = "", web_dir: str = WEB_DIR,
                 caps: Optional[Dict[str, Any]] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.snapshots = snapshots
        self.commands = commands
        self.map_source = map_source
        # Decided ONCE, here, by asking the callable what it accepts. The
        # alternative - call it with an argument and catch TypeError - would
        # swallow a TypeError raised INSIDE the source and silently fall back
        # to the cursor-less path forever, which is a delta layer that never
        # advances and no error anywhere.
        self._map_wants_cursor = _accepts_one_arg(map_source)
        # Robot constants the UI needs to draw and label correctly: chassis
        # size, V_MAX, ray count. They ride in `hello` rather than living in
        # the JavaScript, because a constant typed by a human into a second
        # place is the exact failure CLAUDE.md section 12.2 generalises.
        self.caps = dict(caps or {})
        self.host = host
        self.port = port
        self.token = token
        self.web_dir = os.path.abspath(web_dir)
        self.log = log or (lambda msg: None)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._clients: set = set()
        self._clients_lock = threading.Lock()

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> "TankServer":
        server = self

        class Handler(_TankHandler):
            tank = server

        # A robot loses its network and gets it back. Without SO_REUSEADDR the
        # restart fails on TIME_WAIT and the operator is left staring at a
        # bind error while the tank sits there.
        class Http(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True
            # Each WS connection holds its thread for the whole session, so
            # threads must not be joined at shutdown.

        self._httpd = Http((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        kwargs={"poll_interval": 0.2},
                                        name="tank-web", daemon=True)
        self._thread.start()
        for u, label in self.urls():
            self.log(f"web console on {u:<34} ({label})")
        return self

    # Tailscale hands out addresses from the CGNAT block 100.64.0.0/10
    # (RFC 6598). That is how `_addr_label` can name one without asking
    # Tailscale anything, which matters because the console has to be able to
    # describe a machine whose tailscaled is not running.
    _CGNAT = (100, 64, 127)                     # first octet 100, second 64-127

    @staticmethod
    def _addr_label(ip: str) -> str:
        try:
            a, b = (int(x) for x in ip.split(".")[:2])
        except ValueError:
            return "other"
        if a == 100 and TankServer._CGNAT[1] <= b <= TankServer._CGNAT[2]:
            return "Tailscale"
        if a == 10 or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31):
            return "LAN"
        if a == 169 and b == 254:
            return "link-local"
        return "other"

    def _route_addr(self) -> Optional[str]:
        """The address the kernel would SOURCE internet traffic from.

        No packet is sent: connect() on a UDP socket only picks the route.

        THIS IS WHERE THE CONSOLE USED TO STOP, and on a machine running
        Tailscale it is the wrong answer. Tailscale can own the route to the
        wider internet, so this returns the 100.x address and the banner
        advertised the tunnel while saying nothing about the LAN the laptop
        was sitting on. The server was listening on both the whole time - it
        binds 0.0.0.0 - so this was never a reachability bug, only a bug in
        what it TOLD you. It is still useful as one entry among several.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return None
        finally:
            s.close()

    def addresses(self) -> List[Tuple[str, str]]:
        """[(ip, label)] every address this console can be reached on.

        LAN first, Tailscale last, because the LAN path is direct and the
        tunnel is the fallback - and because an operator reading a banner
        takes the first line.

        A bound host that is not a wildcard is returned alone: the server
        really is listening on that one address and offering others would be
        a lie.
        """
        if self.host not in ("0.0.0.0", "", "::"):
            return [(self.host, self._addr_label(self.host))]

        found: List[str] = []
        # `ip -4 -o addr` is the only reliable enumeration on Linux without a
        # third-party package, and this robot is Linux. Everything after it is
        # a fallback for the dev box and the sim, where one address is enough.
        try:
            out = subprocess.run(["ip", "-4", "-o", "addr", "show"],
                                 capture_output=True, text=True, timeout=2.0)
            for line in out.stdout.splitlines():
                parts = line.split()
                if len(parts) > 3 and parts[2] == "inet":
                    found.append(parts[3].split("/")[0])
        except (OSError, subprocess.SubprocessError):
            pass
        if not found:
            try:
                for info in socket.getaddrinfo(socket.gethostname(), None,
                                               socket.AF_INET):
                    found.append(info[4][0])
            except OSError:
                pass
        r = self._route_addr()
        if r:
            found.append(r)

        seen, out2 = set(), []
        for ip in found:
            if ip.startswith("127.") or ip in seen:
                continue
            seen.add(ip)
            out2.append((ip, self._addr_label(ip)))
        if not out2:
            return [(socket.gethostname(), "hostname")]
        order = {"LAN": 0, "other": 1, "link-local": 2, "Tailscale": 3}
        out2.sort(key=lambda t: (order.get(t[1], 1), t[0]))
        return out2

    def urls(self) -> List[Tuple[str, str]]:
        """[(url, label)] for every address, in the same order."""
        return [(f"http://{ip}:{self.port}/", label)
                for ip, label in self.addresses()]


    @property
    def url(self) -> str:
        """The single best URL, for a caller that wants one string.

        The FIRST of , which is LAN before Tailscale. Prefer 
        anywhere an operator will read it: one address is what sent someone
        looking for a firewall that was never there.
        """
        return self.urls()[0][0]

    def stop(self) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        for c in clients:
            try:
                c.close(1001, "server shutting down")
            except OSError:
                pass
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    @property
    def n_clients(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    # -- client bookkeeping --------------------------------------------------

    def _add(self, conn: WSConnection) -> None:
        with self._clients_lock:
            self._clients.add(conn)

    def _drop(self, conn: WSConnection) -> None:
        with self._clients_lock:
            self._clients.discard(conn)

    # -- auth ---------------------------------------------------------------

    def authorised(self, query: Dict[str, list], headers) -> bool:
        if not self.token:
            return True
        given = ""
        if "token" in query and query["token"]:
            given = query["token"][0]
        elif headers.get("X-Tank-Token"):
            given = headers.get("X-Tank-Token")
        # Constant time: a token compared with == leaks its prefix to anyone
        # patient enough to time the answers.
        return hmac.compare_digest(given, self.token)


class _TankHandler(BaseHTTPRequestHandler):
    """One HTTP connection. ThreadingHTTPServer gives each one a thread, so
    a WebSocket session can simply hold on to this one for its lifetime."""

    tank: TankServer                     # set by the subclass in start()
    protocol_version = "HTTP/1.1"
    server_version = "tank/3"

    # BaseHTTPRequestHandler logs every request to stderr, which would bury
    # the control node's own output under 10 Hz of noise.
    def log_message(self, fmt, *args):
        self.tank.log("http " + (fmt % args))

    # -- routing ------------------------------------------------------------

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        path = unquote(u.path)

        if path == "/ws":
            if not self.tank.authorised(q, self.headers):
                return self._json(403, {"ok": False, "reason": "bad token"})
            return self._websocket(
                maps=(q.get("maps") or ["1"])[0] != "0",
                readonly=(q.get("readonly") or ["0"])[0] == "1")

        if path == "/api/state":
            if not self.tank.authorised(q, self.headers):
                return self._json(403, {"ok": False, "reason": "bad token"})
            return self._json(200, self.tank.snapshots.read())

        if path in ("/", "/index.html"):
            return self._static("index.html")
        return self._static(path.lstrip("/"))

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path != "/api/cmd":
            return self._json(404, {"ok": False, "reason": "no such endpoint"})
        if not self.tank.authorised(q, self.headers):
            return self._json(403, {"ok": False, "reason": "bad token"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > MAX_CLIENT_FRAME:
                return self._json(413, {"ok": False, "reason": "body too large"})
            cmd = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return self._json(400, {"ok": False, "reason": f"bad JSON: {exc}"})

        if not isinstance(cmd, dict) or "cmd" not in cmd:
            return self._json(400, {"ok": False, "reason": "expected {\"cmd\": ...}"})
        if (q.get("wait") or ["0"])[0] == "1":
            # The loop answers through the reply closure, exactly as it does on
            # the WebSocket, and this thread waits for it. The loop drains its
            # queue every step (50 Hz), so an ack normally lands in tens of ms;
            # CMD_WAIT_S only bounds a loop that is not running.
            answered = threading.Event()
            box: Dict[str, Any] = {}

            def reply(ack):
                box["ack"] = ack
                answered.set()
                return True
            self.tank.commands.push(cmd, reply)
            if not answered.wait(CMD_WAIT_S):
                return self._json(504, {"ok": False, "cmd": cmd.get("cmd"),
                                        "reason": "the control loop did not answer"})
            return self._json(200, box["ack"])
        # REST is fire-and-forget: the loop's ack has nowhere to go, so say
        # "queued", not "ok", and never imply the command has been acted on.
        self.tank.commands.push(cmd, None)
        return self._json(202, {"ok": True, "queued": True, "cmd": cmd.get("cmd")})

    # -- static files -------------------------------------------------------

    def _static(self, rel: str):
        root = self.tank.web_dir
        full = os.path.abspath(os.path.join(root, rel))
        # Path traversal: compare with the separator appended, or "/webother"
        # passes a plain startswith against "/web".
        if not (full == root or full.startswith(root + os.sep)) or \
                not os.path.isfile(full):
            return self._json(404, {"ok": False, "reason": f"no {rel}"})
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in (
                "application/javascript", "application/json",
                "application/manifest+json"):
            ctype += "; charset=utf-8"
        try:
            with open(full, "rb") as fh:
                body = fh.read()
        except OSError as exc:
            return self._json(500, {"ok": False, "reason": str(exc)})
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # The console changes whenever this repo does, and a stale cached
        # app.js against a new snapshot schema is a confusing bug to chase.
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any):
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- the upgrade --------------------------------------------------------

    def _websocket(self, maps: bool = True, readonly: bool = False):
        key = self.headers.get("Sec-WebSocket-Key")
        upgrade = (self.headers.get("Upgrade") or "").lower()
        if not key or upgrade != "websocket":
            return self._json(400, {"ok": False, "reason": "not a websocket upgrade"})

        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key(key))
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True     # this connection is ours now

        conn = WSConnection(self.connection, self.rfile, self.wfile)
        tank = self.tank
        tank._add(conn)
        kind = ("" if maps and not readonly else
                " (" + ", ".join(x for x in (("" if maps else "state only"),
                                             ("read-only" if readonly else ""))
                                 if x) + ")")
        tank.log(f"client connected from {self.client_address[0]}{kind} "
                 f"({tank.n_clients} now)")

        reader = threading.Thread(target=self._read_loop, args=(conn, readonly),
                                  name="tank-ws-rx", daemon=True)
        reader.start()
        try:
            self._write_loop(conn, maps)
        finally:
            conn.open = False
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            tank._drop(conn)
            tank.log(f"client gone ({tank.n_clients} left)")

    # -- reading commands ---------------------------------------------------

    def _read_loop(self, conn: WSConnection, readonly: bool = False):
        tank = self.tank
        buf = bytearray()
        buf_op = None
        try:
            while conn.open:
                fin, opcode, data = read_frame(self.rfile)
                if opcode == OP_CLOSE:
                    conn.open = False
                    break
                if opcode == OP_PING:
                    conn.send(data, OP_PONG)
                    continue
                if opcode == OP_PONG:
                    continue
                if opcode == OP_CONT:
                    if buf_op is None:
                        raise ValueError("continuation with nothing to continue")
                    buf += data
                else:
                    buf_op = opcode
                    buf = bytearray(data)
                if not fin:
                    if len(buf) > MAX_CLIENT_FRAME:
                        raise ValueError("fragmented message exceeds the cap")
                    continue
                payload, op, buf, buf_op = bytes(buf), buf_op, bytearray(), None
                if op != OP_TEXT:
                    continue
                try:
                    cmd = json.loads(payload.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    conn.send_json({"type": "ack", "ok": False,
                                    "reason": f"bad JSON: {exc}"})
                    continue
                if not isinstance(cmd, dict) or "cmd" not in cmd:
                    conn.send_json({"type": "ack", "ok": False,
                                    "reason": "expected {\"cmd\": ...}"})
                    continue
                if readonly:
                    # Refused HERE, before the queue, so nothing a read-only
                    # viewer sends can reach the arbiter.
                    conn.send_json({"type": "ack", "ok": False, "cmd": cmd.get("cmd"),
                                    "id": cmd.get("id"),
                                    "reason": "read-only connection"})
                    continue
                # The reply closure is what makes acks work: the loop hands its
                # answer back here, on this socket, without knowing what a
                # socket is.
                tank.commands.push(cmd, conn.send_json)
        except (ConnectionError, OSError, ValueError, struct.error) as exc:
            if conn.open:
                tank.log(f"ws read ended: {exc}")
        finally:
            conn.open = False
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    # -- pushing state ------------------------------------------------------

    def _write_loop(self, conn: WSConnection, maps: bool = True):
        tank = self.tank
        state_dt = 1.0 / STATE_HZ
        map_dt = 1.0 / MAP_HZ
        next_state = next_map = time.monotonic()
        next_ping = time.monotonic() + PING_EVERY_S
        # Keyed by header["layer"], because there is more than one map now:
        # the planner's remembering WorldMap, the policy's fast-forgetting
        # observation grid, and the cloud. One shared counter would make each
        # layer's arrival suppress the other's, and the revisions are
        # unrelated numbers.
        #
        # `Any`, not `int`. The value is the layer's own cursor and this loop
        # never looks inside it: the two grids return an int revision and the
        # cloud returns a pair, because its appends and its RETIREMENTS
        # advance independently and a client can be behind on either. Typing
        # it as an int is how a dead-list cursor gets quietly truncated.
        sent_map_rev: Dict[str, Any] = {}

        # Hello first: the UI needs to know the schema and the limits before it
        # can draw anything, and it must not have to guess them.
        conn.send_json({"type": "hello", "protocol": 3,
                        "state_hz": STATE_HZ, "map_hz": MAP_HZ,
                        "server_time": time.time(), "caps": tank.caps})
        try:
            while conn.open:
                now = time.monotonic()
                if now >= next_state:
                    next_state = max(now, next_state + state_dt)
                    if not conn.send_json(tank.snapshots.read()):
                        break
                if maps and tank.map_source is not None and now >= next_map:
                    next_map = max(now, next_map + map_dt)
                    got = (tank.map_source(sent_map_rev)
                           if tank._map_wants_cursor else tank.map_source())
                    # A bare (rev, header, blob) is still accepted: older
                    # callers and test_web_console pass exactly that.
                    if got is not None and not isinstance(got, list):
                        got = [got]
                    dead = False
                    for rev, header, blob in (got or []):
                        key = str(header.get("layer", "plan"))
                        if sent_map_rev.get(key) == rev:
                            continue
                        if not conn.send_binary(_pack_map(header, blob)):
                            dead = True
                            break
                        sent_map_rev[key] = rev
                    if dead:
                        break
                if now >= next_ping:
                    next_ping = now + PING_EVERY_S
                    if not conn.ping():
                        break
                # Without maps (a state-only client, or no map_source at all)
                # `next_map` never advances, and counting it here would make
                # this a busy loop.
                sending_maps = maps and tank.map_source is not None
                due = min(next_state, next_map) if sending_maps else next_state
                time.sleep(min(0.02, max(0.0, due - time.monotonic())))
        except (OSError, ValueError) as exc:
            tank.log(f"ws write ended: {exc}")
        except Exception:
            tank.log("ws write crashed:\n" + traceback.format_exc())


def _pack_map(header: Dict[str, Any], blob: bytes) -> bytes:
    """b'TMAP' + uint32 header length + UTF-8 JSON header + RLE payload.

    A length-prefixed header rather than a second message, so the UI can never
    pair a header with the wrong payload after a reconnect.
    """
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return MAP_MAGIC + struct.pack("<I", len(h)) + h + blob


__all__ = ["TankServer", "WSConnection", "encode_frame", "read_frame",
           "accept_key", "OP_TEXT", "OP_BINARY", "OP_CLOSE", "OP_PING",
           "OP_PONG", "OP_CONT", "STATE_HZ", "MAP_HZ", "WEB_DIR"]
