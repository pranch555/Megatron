"""The HTTP service. It lists rooms and it renders frames. Nothing else.

    /home/dgx/splat/venv/bin/python -m roomstore serve \
        --root /home/dgx/rooms --port 8777 --preload room2

WHAT IT EXPOSES, stated plainly because this may end up reachable over
Tailscale:

  * It binds 127.0.0.1 by DEFAULT. Reaching it from a phone therefore needs
    either an SSH tunnel or an explicit `--host`, and `--host` prints a banner
    saying what has just been opened. Nothing here binds a wildcard quietly.
  * Every route is READ ONLY. Renaming and deleting are CLI only, on purpose:
    an unauthenticated HTTP DELETE that destroys a 400 MB reconstruction is a
    bad trade for saving one ssh command.
  * `--token` compares a shared secret with `hmac.compare_digest`. THIS IS NOT
    AUTHENTICATION. It is one bearer string, with no users, no expiry, no
    rotation and no rate limiting, and over plain HTTP it crosses the wire in
    clear. It exists to stop a stray process on the same host from driving the
    GPU, and its real security is that the SERVICE IS ON A TAILSCALE ADDRESS -
    the tailnet is doing the access control, not this file. If this ever needs
    to face the open internet, put a real reverse proxy with TLS and real
    authentication in front of it and do not extend this.
  * It reads files under `--root` and nothing else. Room ids are matched
    against `store.ROOM_ID_RE` before they touch the filesystem, so no path
    component from a URL can contain a slash or a dot.
  * There is no CORS header, so a page on another origin cannot read these
    responses from a browser. The bundled viewer is served by this same service
    and is therefore same-origin.

WHY THE STANDARD LIBRARY. `http.server.ThreadingHTTPServer` is not a
production web server and this does not need one: the work is a GPU render at
a few tens of milliseconds behind a handful of clients, and the alternative is
a dependency that wants to bring its own async stack onto a box whose torch
build must not be disturbed (CLAUDE.md 15.10). One thread per connection is
fine when the bottleneck is a serialised GPU.
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import os
import socket
import subprocess
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import posemath, store
from .renderer import (MAX_H, MAX_W, RenderService, default_view, encode_jpeg,
                       image_stats)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Default JPEG quality. 80 is the knee, and it was measured on a real room2
# frame at 1280x800 rather than chosen (`roomstore bench --quality-sweep`):
#
#     q50   36.3 kB   41.2 dB against the raw render
#     q70   49.2 kB   43.2 dB
#     q80   62.8 kB   44.6 dB      <- here
#     q90   97.5 kB   46.5 dB
#     q95  149.5 kB   47.9 dB
#
# Above 80 the curve turns: q95 costs 2.4 times the bytes of q80 for 3.3 dB,
# on an image whose own reconstruction PSNR is 20.3 dB. The compression is not
# what limits the picture. Clients may still override it with `q=`, and the
# bundled viewer drops to 55 when the round trip goes over 400 ms.
DEFAULT_QUALITY = 80

# Loopback addresses. Binding to anything else is the decision the banner
# shouts about.
_LOOPBACK = ("127.0.0.1", "::1", "localhost")


class _Handler(BaseHTTPRequestHandler):
    server_version = "roomstore/1"
    protocol_version = "HTTP/1.1"       # keep-alive: a dragging client reuses
    #                                     one connection instead of paying a
    #                                     TCP handshake per frame, which over
    #                                     Tailscale is a whole round trip.

    # TCP_NODELAY. MEASURED, not cargo-culted: without it a bare /healthz round
    # trip over Tailscale from a laptop measured 53.7 ms median against an ICMP
    # ping of 24.0 ms, which is one whole extra round trip that is not
    # propagation. The cause is the classic Nagle plus delayed-ACK stall - the
    # headers go out as one small segment, Nagle then holds the body until the
    # peer acknowledges, and the peer's delayed ACK waits for a second segment
    # that Nagle is holding. Setting this took the same measurement to the
    # numbers in the report. It costs one extra small packet per response,
    # which is nothing next to an 83 kB frame.
    disable_nagle_algorithm = True

    # ------------------------------------------------------------- plumbing

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.server.verbose:                     # type: ignore[attr-defined]
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str,
              cache: str = "no-store", extra: Optional[Dict[str, str]] = None
              ) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # A client that drags and then lets go abandons frames in flight.
            # That is normal, not an error, and logging a traceback for each
            # one buries the real faults.
            pass

    def _json(self, code: int, obj: Any, cache: str = "no-store") -> None:
        self._send(code, json.dumps(obj, indent=1).encode("utf-8"),
                   "application/json; charset=utf-8", cache)

    def _err(self, code: int, msg: str) -> None:
        self._json(code, {"error": msg})

    def _authorised(self) -> bool:
        tok = self.server.token                     # type: ignore[attr-defined]
        if not tok:
            return True
        got = self.headers.get("Authorization", "")
        if got.startswith("Bearer "):
            got = got[7:]
        else:
            got = parse_qs(urlparse(self.path).query).get("token", [""])[0]
        return hmac.compare_digest(got, tok)

    # --------------------------------------------------------------- routes

    def do_GET(self) -> None:                       # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        path = u.path
        try:
            if path == "/healthz":
                return self._send(200, b"ok\n", "text/plain")
            if not self._authorised():
                return self._err(401, "bad or missing token")
            if path in ("/", "/index.html"):
                return self._static("index.html", "text/html; charset=utf-8")
            if path.startswith("/static/"):
                return self._static(os.path.basename(path))
            if path == "/api/rooms":
                return self._rooms()
            if path == "/api/status":
                return self._status()
            if path.startswith("/api/rooms/"):
                return self._room(path[len("/api/rooms/"):])
            if path == "/api/render":
                return self._render(q)
            return self._err(404, f"no route {path}")
        except Exception as exc:                    # noqa: BLE001
            if self.server.verbose:                 # type: ignore[attr-defined]
                traceback.print_exc()
            return self._err(500, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------- handlers

    def _static(self, name: str, ctype: str = "") -> None:
        # basename() above already removed any path separator, and this refuses
        # anything else surprising rather than trusting that.
        if not name or "/" in name or name.startswith("."):
            return self._err(404, "no such file")
        p = os.path.join(STATIC_DIR, name)
        if not os.path.isfile(p):
            return self._err(404, f"no such file {name}")
        with open(p, "rb") as f:
            body = f.read()
        ctype = ctype or (mimetypes.guess_type(p)[0] or
                          "application/octet-stream")
        self._send(200, body, ctype, cache="no-cache")

    def _rooms(self) -> None:
        s: store.RoomStore = self.server.store      # type: ignore[attr-defined]
        t0 = time.perf_counter()
        rooms = [r.summary() for r in s.list()]
        self._json(200, {"rooms": rooms,
                         "scan_ms": round((time.perf_counter() - t0) * 1000, 3)})

    def _room(self, rest: str) -> None:
        s: store.RoomStore = self.server.store      # type: ignore[attr-defined]
        parts = [p for p in rest.split("/") if p]
        if not parts:
            return self._err(404, "no room id")
        rid = parts[0]
        if not store.ROOM_ID_RE.match(rid):
            return self._err(400, f"invalid room id {rid!r}")
        try:
            room = s.get(rid)
        except store.StoreError as exc:
            return self._err(404, str(exc))
        if len(parts) == 1:
            return self._json(200, room.data)
        if parts[1] in ("thumb.jpg", "thumb"):
            p = room.path("thumb")
            if not p or not os.path.exists(p):
                return self._err(404, "no thumbnail; run "
                                      f"`roomstore thumb {rid}` on the DGX")
            with open(p, "rb") as f:
                body = f.read()
            # A thumbnail only changes when someone re-renders it, so let a
            # phone keep it. Five minutes is short enough that a re-render
            # shows up on the next visit.
            return self._send(200, body, "image/jpeg", cache="max-age=300")
        return self._err(404, f"no route for {rest}")

    def _status(self) -> None:
        svc: Optional[RenderService] = self.server.svc  # type: ignore
        s: store.RoomStore = self.server.store          # type: ignore
        out: Dict[str, Any] = {
            "root": s.root,
            "rooms": len(s.list()),
            "incomplete": s.incomplete(),
            "uptime_s": round(time.time() - self.server.started, 1),  # type: ignore
            "bind": f"{self.server.server_address[0]}:"
                    f"{self.server.server_address[1]}",
            "token_required": bool(self.server.token),   # type: ignore
            "renderer": None,
        }
        if svc is not None:
            out["renderer"] = svc.status()
        else:
            out["renderer_error"] = self.server.svc_error  # type: ignore
        self._json(200, out)

    # ---------------------------------------------------------- the render

    def _render(self, q: Dict[str, list]) -> None:
        svc: Optional[RenderService] = self.server.svc   # type: ignore
        s: store.RoomStore = self.server.store           # type: ignore
        # VALIDATE BEFORE REPORTING THE GPU. A malformed request is malformed
        # whether or not a renderer happens to be up, and a service that
        # answers 503 to a traversal attempt has told the caller nothing about
        # what it actually rejected.
        rid = _one(q, "room", "")
        if not store.ROOM_ID_RE.match(rid or ""):
            return self._err(400, "room= is required and must be a room id")
        if svc is None:
            return self._err(503, "no renderer: "
                                  f"{self.server.svc_error}")  # type: ignore
        try:
            room = s.get(rid)
        except store.StoreError as exc:
            return self._err(404, str(exc))

        cam = room.data.get("camera", {})
        w = _int(q, "w", int(cam.get("width", 1280)))
        h = _int(q, "h", int(cam.get("height", 800)))
        if not (0 < w <= MAX_W and 0 < h <= MAX_H):
            return self._err(400, f"size {w}x{h} outside 1x1..{MAX_W}x{MAX_H}")
        fov = _float(q, "fov", float(cam.get("fov_y_deg", 58.0)))
        quality = max(1, min(95, _int(q, "q", self.server.quality)))  # type: ignore
        session = _one(q, "s", "")
        sh = _int(q, "sh", 3)

        try:
            eye, fwd = _pose_from_query(q, room)
        except (ValueError, IndexError) as exc:
            return self._err(400, f"bad pose: {exc}")

        vm = posemath.look_at(eye, fwd)
        k = posemath.intrinsics(w, h, fov)
        t0 = time.perf_counter()
        try:
            arr, timing = svc.render(rid, vm, k, w, h, sh, session)
        except RuntimeError as exc:
            # Load shedding. 503 with Retry-After is the honest answer: the GPU
            # is behind and the client should ask for less, not queue deeper.
            return self._send(503, json.dumps({"error": str(exc)}).encode(),
                              "application/json", extra={"Retry-After": "1"})
        except TimeoutError as exc:
            return self._err(504, str(exc))
        t_gpu = time.perf_counter()
        body = encode_jpeg(arr, quality)
        t_enc = time.perf_counter()
        self._send(200, body, "image/jpeg", cache="no-store", extra={
            # Timings ride the response so a client can display them and a
            # measurement script needs no second endpoint. Server-Timing is a
            # standard header that browser devtools already understand.
            "Server-Timing":
                f"wait;dur={timing['queue_wait_ms']:.1f}, "
                f"render;dur={timing['render_ms']:.1f}, "
                f"encode;dur={(t_enc - t_gpu) * 1000:.1f}, "
                f"total;dur={(t_enc - t0) * 1000:.1f}",
            "X-Render-Bytes": str(len(body)),
        })


def _one(q: Dict[str, list], key: str, default: str) -> str:
    v = q.get(key)
    return v[0] if v else default


def _int(q: Dict[str, list], key: str, default: int) -> int:
    try:
        return int(float(_one(q, key, str(default))))
    except ValueError:
        return default


def _float(q: Dict[str, list], key: str, default: float) -> float:
    try:
        return float(_one(q, key, str(default)))
    except ValueError:
        return default


def _vec(s: str) -> np.ndarray:
    t = [float(x) for x in s.replace(" ", ",").split(",") if x]
    if len(t) != 3:
        raise ValueError(f"{s!r} is not three comma-separated numbers")
    return np.array(t)


def _pose_from_query(q: Dict[str, list], room: store.Room
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Four ways to say where the camera is, in priority order.

    They are all the same two vectors underneath. The redundancy is for the
    CLIENT'S convenience: a drag control naturally has yaw and pitch, a
    fly-through has an explicit forward, and a link someone pastes wants to
    name a stored viewpoint by index.

      view=<i>                    the i-th stored capture viewpoint
      eye=x,y,z & fwd=fx,fy,fz    explicit
      eye=x,y,z & target=x,y,z    look at a point
      eye=x,y,z & yaw=&pitch=     degrees, yaw CCW from +X, pitch positive up

    With none of them, the room's own default view: the middle of the capture
    path, where the fit has the most support.
    """
    vp = room.data.get("viewpath") or []
    if "view" in q:
        i = int(float(_one(q, "view", "0")))
        if not vp:
            raise ValueError("this room has no stored viewpath")
        v = vp[max(0, min(len(vp) - 1, i))]
        return np.array(v[:3]), np.array(v[3:6])
    if "eye" in q:
        eye = _vec(_one(q, "eye", ""))
        if "fwd" in q:
            return eye, _vec(_one(q, "fwd", ""))
        if "target" in q:
            tgt = _vec(_one(q, "target", ""))
            d = tgt - eye
            if float(np.linalg.norm(d)) < 1e-9:
                raise ValueError("target equals eye")
            return eye, d
        if "yaw" in q or "pitch" in q:
            return eye, posemath.yaw_pitch_to_forward(
                _float(q, "yaw", 0.0), _float(q, "pitch", 0.0))
        raise ValueError("eye= needs one of fwd=, target= or yaw=/pitch=")
    return default_view(room)


def local_addresses() -> Dict[str, str]:
    """Every address this host answers on, labelled.

    CLAUDE.md 27.6g: a service that binds a wildcard knows what it is LISTENING
    on and does not know what an operator can REACH, and picking one address by
    routing to 8.8.8.8 picks the Tailscale tunnel on a machine running
    Tailscale. Print them all and let the operator choose. Tailscale hands out
    RFC 6598 CGNAT space, 100.64.0.0/10, so the range identifies it without
    asking tailscaled anything.
    """
    out: Dict[str, str] = {}
    try:
        raw = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True,
                             text=True, timeout=5).stdout
        for line in raw.splitlines():
            t = line.split()
            if len(t) < 4 or t[2] != "inet":
                continue
            ip = t[3].split("/")[0]
            if ip.startswith("127."):
                continue
            o = [int(x) for x in ip.split(".")]
            if o[0] == 100 and 64 <= o[1] <= 127:
                out[ip] = "tailscale"
            elif o[0] == 10 or (o[0] == 192 and o[1] == 168) or \
                    (o[0] == 172 and 16 <= o[1] <= 31):
                out[ip] = "LAN"
            else:
                out[ip] = "public"
    except (OSError, subprocess.SubprocessError):
        try:
            out[socket.gethostbyname(socket.gethostname())] = "resolved"
        except OSError:
            pass
    # LAN first: an operator reads the first line, and the direct path is both
    # faster and the one they usually want.
    return dict(sorted(out.items(),
                       key=lambda kv: {"LAN": 0, "public": 1, "resolved": 2,
                                       "tailscale": 3}.get(kv[1], 9)))


def make_server(root: str, host: str = "127.0.0.1", port: int = 8777,
                budget_mb: int = 6144, token: str = "",
                quality: int = DEFAULT_QUALITY, verbose: bool = False,
                no_gpu: bool = False) -> ThreadingHTTPServer:
    """Build the listening server without running it.

    Split out from `serve` so the tests can drive the real HTTP contract - the
    real handler, over a real socket - rather than a stand-in. A test that
    calls handler methods directly proves nothing about the routing, the status
    codes or the headers, which is most of what an HTTP contract IS.
    """
    s = store.RoomStore(root)
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.daemon_threads = True
    httpd.store = s                                  # type: ignore[attr-defined]
    httpd.token = token                              # type: ignore[attr-defined]
    httpd.quality = quality                          # type: ignore[attr-defined]
    httpd.verbose = verbose                          # type: ignore[attr-defined]
    httpd.started = time.time()                      # type: ignore[attr-defined]
    httpd.svc = None                                 # type: ignore[attr-defined]
    httpd.svc_error = "disabled by --no-gpu"         # type: ignore[attr-defined]

    if not no_gpu:
        try:
            httpd.svc = RenderService(s, budget_mb)  # type: ignore[attr-defined]
            httpd.svc_error = ""                     # type: ignore[attr-defined]
        except Exception as exc:                     # noqa: BLE001
            # Serve the listing anyway. A service that refuses to start because
            # the GPU is busy is less useful than one that says so on
            # /api/status, and the failure is visible either way.
            httpd.svc_error = f"{type(exc).__name__}: {exc}"  # type: ignore
    return httpd


def serve(root: str, host: str = "127.0.0.1", port: int = 8777,
          budget_mb: int = 6144, preload: Optional[list] = None,
          token: str = "", quality: int = DEFAULT_QUALITY,
          verbose: bool = False, no_gpu: bool = False) -> None:
    httpd = make_server(root, host, port, budget_mb, token, quality, verbose,
                        no_gpu)
    s: store.RoomStore = httpd.store                 # type: ignore[attr-defined]

    print(f"roomstore serving {len(s.list())} rooms from {s.root}")
    print(f"listening on http://{host}:{port}")
    wildcard = host in ("0.0.0.0", "::", "")
    if host not in _LOOPBACK:
        print("")
        print("  " + "!" * 68)
        if wildcard:
            print("  !! BOUND TO EVERY INTERFACE. Anything that can route to")
            print("  !! any address below can reach this service.")
        else:
            print(f"  !! BOUND TO {host}, NOT LOOPBACK. Anything that can")
            print(f"  !! route to {host} can reach this service.")
        print("  !! Every route is read only and there is no real")
        print("  !! authentication in it; the access control is whatever")
        print("  !! network you just exposed it on. On a tailnet that is the")
        print("  !! tailnet. On a LAN it is the LAN. Read the docstring at the")
        print("  !! top of roomstore/server.py before leaving this running.")
        print("  " + "!" * 68)
        print("")
        # ONLY enumerate when the bind is a wildcard. CLAUDE.md 27.6g is about
        # a banner printing one address when several worked; the opposite
        # mistake is just as bad and easier to make, because `local_addresses`
        # answers "what does this host answer on" and not "what did I bind".
        # Listing the LAN addresses of a socket bound to one Tailscale address
        # would advertise four URLs that refuse the connection.
        if wildcard:
            for ip, label in local_addresses().items():
                print(f"    http://{ip}:{port}    ({label})")
        else:
            label = local_addresses().get(host, "this address only")
            print(f"    http://{host}:{port}    ({label}; nothing else on "
                  f"this host is listening)")
    else:
        print("  loopback only. From another machine:")
        print(f"    ssh -N -L {port}:127.0.0.1:{port} dgx@<this host>")
        print(f"  or restart with --host 0.0.0.0 and read the warning.")
    if token:
        print("  token required (query ?token=... or Authorization: Bearer)")
    if httpd.svc_error:                              # type: ignore[attr-defined]
        print(f"  RENDERER UNAVAILABLE: {httpd.svc_error}")  # type: ignore

    for rid in (preload or []):
        try:
            t0 = time.perf_counter()
            res = httpd.svc.preload(rid)             # type: ignore[union-attr]
            print(f"  preloaded {rid}: {res.n_gaussians} gaussians, "
                  f"{res.bytes_gpu / 1e6:.1f} MB, "
                  f"{(time.perf_counter() - t0):.2f} s")
        except Exception as exc:                     # noqa: BLE001
            print(f"  preload {rid} FAILED: {exc}")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        if httpd.svc:                                # type: ignore[attr-defined]
            httpd.svc.close()                        # type: ignore[union-attr]
        httpd.server_close()


_ = threading      # imported for the type of daemon_threads; keep the linter quiet
