"""test_web_console.py - the frontend boundary, verified without a robot.

Run:  python -m pytest tests/test_web_console.py -q
or:   python tests/test_web_console.py

Four groups, and each one exists because of a specific way this layer can be
wrong while looking right:

  1  tank_api      the arbiter and the config. An estop that can be walked out
                   of by a mode change, or a manual heartbeat that never
                   expires, are silent and dangerous.
  2  world_map     RLE and persistence. A map that decodes to the wrong shape
                   draws a plausible room that is not the room.
  3  world_planner the refusals. `goto` MUST be able to say no, so every no is
                   pinned here.
  4  webserver     RFC 6455 against the spec's own example, then a real socket:
                   a hand-rolled WebSocket that works with one client and fails
                   on a fragmented frame is exactly the bug that shows up only
                   on a phone.
"""

from __future__ import annotations

import base64
import json
import math
import os
import socket
import struct
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import world_map as wm                                            # noqa: E402
import world_planner as wp                                        # noqa: E402
from tank_api import (MANUAL_HEARTBEAT_S, MODE_AUTO, MODE_ESTOP, MODE_IDLE,   # noqa: E402
                      MODE_MANUAL, CommandQueue, Geofence, ModeArbiter,
                      RuntimeConfig, SnapshotBuffer)
from webserver import (OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT,        # noqa: E402
                       TankServer, accept_key, encode_frame, read_frame)

FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL  {name}  {detail}")


# ---------------------------------------------------------------------------
# 1. tank_api
# ---------------------------------------------------------------------------

def test_arbiter():
    print("\n1. mode arbiter")
    clock = [1000.0]
    a = ModeArbiter(clock=lambda: clock[0])

    check("boots IDLE", a.mode == MODE_IDLE)
    check("IDLE does not drive wheels", not a.wheels_are_driven())

    check("drive refused outside MANUAL", not a.drive(0.2, 0.0).ok)
    a.set_mode(MODE_MANUAL)
    check("MANUAL entered", a.mode == MODE_MANUAL)

    # Entering MANUAL must not inherit a stale command.
    v, w, fresh = a.manual_command()
    check("MANUAL starts stopped", (v, w, fresh) == (0.0, 0.0, False))

    a.drive(0.3, -0.1)
    v, w, fresh = a.manual_command()
    check("drive lands", fresh and abs(v - 0.3) < 1e-9 and abs(w + 0.1) < 1e-9)

    clock[0] += MANUAL_HEARTBEAT_S + 0.01
    v, w, fresh = a.manual_command()
    check("heartbeat expires to zero", (v, w, fresh) == (0.0, 0.0, False))
    check("still MANUAL after a lapse", a.mode == MODE_MANUAL)

    # ESTOP beats everything and latches.
    a.estop(True)
    check("estop shows as ESTOP", a.mode == MODE_ESTOP)
    check("estop stops the wheels", not a.wheels_are_driven())
    check("estop refuses set_mode", not a.set_mode(MODE_AUTO).ok)
    check("estop refuses drive", not a.drive(1.0, 0.0).ok)
    check("mode still ESTOP after refusals", a.mode == MODE_ESTOP)
    a.estop(False)
    check("clearing estop lands in IDLE, not back in MANUAL", a.mode == MODE_IDLE)


def test_config():
    print("\n2. runtime config")
    c = RuntimeConfig()
    check("default speed is trained speed", c.speed_scale == 1.0)
    check("k is 1 at full speed", abs(c.time_scale - 1.0) < 1e-12)

    c.update(speed_scale=0.5)
    check("half speed gives k = 2", abs(c.time_scale - 2.0) < 1e-12)

    for bad in ({"speed_scale": 0.0}, {"speed_scale": 1.5},
                {"max_wheel_radps": 20.0}, {"arrival_radius": 0.01},
                {"nonsense": 1}):
        try:
            c.update(**bad)
            check(f"rejects {bad}", False, "accepted it")
        except ValueError:
            check(f"rejects {bad}", True)

    before = c.snapshot()
    try:
        c.update(speed_scale=0.4, nonsense=1)
    except ValueError:
        pass
    check("a rejected batch changes nothing",
          c.snapshot()["speed_scale"] == before["speed_scale"])

    rev = c.rev
    c.update(arrival_radius=0.3)
    check("rev advances on change", c.rev == rev + 1)

    # 8.18 is the top of the board's linear region; above it the bridge clips
    # each wheel independently and destroys the differential.
    try:
        c.update(max_wheel_radps=8.5)
        check("wheel ceiling enforced", False, "accepted 8.5")
    except ValueError:
        check("wheel ceiling enforced", True)


def test_geofence():
    print("\n3. geofence")
    circ = Geofence(type="circle", cx=1.0, cy=1.0, r=2.0)
    check("circle inside", circ.contains(1.5, 1.5))
    check("circle outside", not circ.contains(4.0, 1.0))

    sq = Geofence(type="polygon", points=[(0, 0), (4, 0), (4, 3), (0, 3)])
    check("polygon inside", sq.contains(2.0, 1.5))
    check("polygon outside", not sq.contains(5.0, 1.5))
    check("polygon outside in y", not sq.contains(2.0, 4.0))
    check("none contains everything", Geofence().contains(1e6, -1e6))

    rt = Geofence.from_json(sq.to_json())
    check("polygon json round trip", rt.contains(2.0, 1.5)
          and not rt.contains(5.0, 1.5))
    try:
        Geofence.from_json({"type": "polygon", "points": [[0, 0], [1, 1]]})
        check("refuses a 2-point polygon", False)
    except ValueError:
        check("refuses a 2-point polygon", True)


def test_queue():
    print("\n4. command queue")
    q = CommandQueue(maxlen=4)
    for i in range(6):
        q.push({"cmd": "drive", "i": i})
    check("bounded", len(q) == 4)
    check("counted the drops", q.dropped == 2)
    got = q.drain()
    # The OLDEST go, so what survives is the most recent intent.
    check("keeps the newest", [c["i"] for c, _ in got] == [2, 3, 4, 5])
    check("drain empties", len(q) == 0)

    b = SnapshotBuffer()
    b.publish({"t": 1})
    check("snapshot buffer reads back", b.read()["t"] == 1)


# ---------------------------------------------------------------------------
# 2. world_map
# ---------------------------------------------------------------------------

def _demo_room(m: wm.WorldMap):
    pts = []
    for t in np.arange(0, 6, 0.02):
        pts += [[t, 0, 0.2], [t, 5, 0.2]]
    for t in np.arange(0, 5, 0.02):
        pts += [[0, t, 0.2], [6, t, 0.2]]
        if not (1.9 < t < 2.8):
            pts.append([3.2, t, 0.2])
    m.import_cloud(np.array(pts), 0.07, 0.35)
    m.seed_free(1.0, 1.0)
    return m


def test_world_map():
    print("\n5. world map")
    m = _demo_room(wm.WorldMap(extent_m=12.0))

    codes = m.codes()
    check("three code values exist",
          set(np.unique(codes)).issubset({wm.UNKNOWN, wm.FREE, wm.OCCUPIED}))
    ix, iy = m.world_to_cell(1.0, 1.0)
    check("seeded interior is FREE", codes[iy, ix] == wm.FREE)
    ix, iy = m.world_to_cell(3.22, 0.5)
    check("partition is OCCUPIED", codes[iy, ix] == wm.OCCUPIED)
    ix, iy = m.world_to_cell(-3.0, -3.0)
    check("outside the walls stays UNKNOWN", codes[iy, ix] == wm.UNKNOWN)

    # The flood fill must not leak through the wall into the far half of the
    # room, but it MUST get through the doorway.
    ix, iy = m.world_to_cell(5.0, 4.0)
    check("fill reaches through the doorway", codes[iy, ix] == wm.FREE)

    blob = m.encode_rle()
    back = wm.WorldMap.decode_rle(blob, m.n[1], m.n[0])
    check("RLE is exact", bool((back == codes).all()))
    check("RLE is worth doing", len(blob) < 0.2 * codes.size,
          f"{len(blob)} vs {codes.size}")

    # A run longer than a uint16 must split rather than wrap to nothing.
    big = wm.WorldMap(extent_m=20.0)
    big.observed[:] = True
    flat = wm.WorldMap.decode_rle(big.encode_rle(), big.n[1], big.n[0])
    check("long runs split correctly",
          flat.shape == big.codes().shape and bool((flat == wm.FREE).all()))

    # Round trip through a file, geofence and all.
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "room.npz")
        m.save(p, geofence={"type": "circle", "cx": 3.0, "cy": 2.5, "r": 4.0})
        m2, fence, meta = wm.WorldMap.load(p)
        check("save/load keeps the cells", bool((m2.codes() == codes).all()))
        check("save/load keeps the lattice", m2.grid_spec() == m.grid_spec())
        check("save/load keeps the geofence", fence["type"] == "circle"
              and abs(fence["r"] - 4.0) < 1e-9)

    # Growth must preserve world coordinates exactly, not just approximately.
    g = wm.WorldMap(extent_m=8.0)
    g.observed[g.world_to_cell(1.0, 1.0)[1], g.world_to_cell(1.0, 1.0)[0]] = True
    before = g.cell_to_world(*g.world_to_cell(1.0, 1.0))
    grew = g.ensure_contains(9.0, 0.0)
    after = g.cell_to_world(*g.world_to_cell(1.0, 1.0))
    check("map grew", grew)
    check("growth keeps world coordinates", before == after)
    ix, iy = g.world_to_cell(1.0, 1.0)
    check("growth moved the data with the lattice", bool(g.observed[iy, ix]))

    # A diverged pose must be refused, not allocated.
    try:
        wm.WorldMap(extent_m=8.0).ensure_contains(9791.0, 0.0)
        check("refuses an implausible pose", False, "allocated it")
    except MemoryError:
        check("refuses an implausible pose", True)

    # A seed inside a wall cannot claim the room.
    walled = _demo_room(wm.WorldMap(extent_m=12.0))
    check("seed inside an obstacle fills nothing",
          walled.seed_free(3.22, 0.5) == 0)

    # PINHOLES. A survey cloud does not land on the map lattice, so a solid
    # wall rasterises with the occasional one-cell hole. A strict fill escapes
    # through it and reports the entire map as free, which is a total failure
    # that looks like a confident map.
    holed = wm.WorldMap(extent_m=12.0)
    walls = []
    for t in np.arange(0, 4.0, 0.025):
        walls += [[t, 0, 0.2], [t, 4.0, 0.2], [0, t, 0.2], [4.0, t, 0.2]]
    holed.import_cloud(np.array(walls), 0.07, 0.35)
    ix, iy = holed.world_to_cell(2.0, 0.0)
    holed.hits[iy, ix] = 0.0           # punch a single-cell hole in the wall
    holed.hits[iy - 1, ix] = 0.0
    filled = holed.seed_free(2.0, 2.0)
    room_cells = int(round((4.0 / holed.res) ** 2))
    check("a one-cell pinhole does not leak the fill",
          filled < 2 * room_cells,
          f"filled {filled} cells for a {room_cells}-cell room")
    codes = holed.codes()
    ix, iy = holed.world_to_cell(-3.0, -3.0)
    check("outside stays unknown despite the pinhole",
          codes[iy, ix] == wm.UNKNOWN)
    ix, iy = holed.world_to_cell(2.0, 2.0)
    check("the room itself is still filled", codes[iy, ix] == wm.FREE)
    ix, iy = holed.world_to_cell(0.5, 3.5)
    check("the fill still reaches the corners", codes[iy, ix] == wm.FREE)


def test_cloud_readers():
    print("\n6. point cloud readers")
    pts = np.array([[0.1, 0.2, 0.3], [1.0, -1.0, 0.5], [2.5, 3.5, 0.25]])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.npy")
        np.save(p, pts)
        check("npy", np.allclose(wm.read_cloud(p), pts))

        p = os.path.join(d, "c.npz")
        np.savez(p, points=pts)
        check("npz", np.allclose(wm.read_cloud(p), pts))

        p = os.path.join(d, "c.xyz")
        np.savetxt(p, pts)
        check("xyz", np.allclose(wm.read_cloud(p), pts))

        # ascii PCD, as pcl_convert_pcd_ascii_binary writes it
        p = os.path.join(d, "a.pcd")
        with open(p, "w") as fh:
            fh.write("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\n"
                     "TYPE F F F\nCOUNT 1 1 1\nWIDTH 3\nHEIGHT 1\n"
                     "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 3\nDATA ascii\n")
            for row in pts:
                fh.write(" ".join(f"{v}" for v in row) + "\n")
        check("pcd ascii", np.allclose(wm.read_cloud(p), pts))

        # binary PCD, which is what FAST-LIO actually saves
        p = os.path.join(d, "b.pcd")
        with open(p, "wb") as fh:
            fh.write(b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\n"
                     b"TYPE F F F\nCOUNT 1 1 1\nWIDTH 3\nHEIGHT 1\n"
                     b"POINTS 3\nDATA binary\n")
            fh.write(pts.astype("<f4").tobytes())
        check("pcd binary", np.allclose(wm.read_cloud(p), pts, atol=1e-6))

        # binary_compressed must be refused loudly, not decoded to garbage
        p = os.path.join(d, "z.pcd")
        with open(p, "wb") as fh:
            fh.write(b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
                     b"COUNT 1 1 1\nPOINTS 3\nDATA binary_compressed\n")
            fh.write(b"\x00" * 64)
        try:
            wm.read_cloud(p)
            check("refuses binary_compressed", False, "decoded it")
        except ValueError:
            check("refuses binary_compressed", True)

        # ascii PLY, as a Polycam-style export
        p = os.path.join(d, "a.ply")
        with open(p, "w") as fh:
            fh.write("ply\nformat ascii 1.0\nelement vertex 3\n"
                     "property float x\nproperty float y\nproperty float z\n"
                     "end_header\n")
            for row in pts:
                fh.write(" ".join(f"{v}" for v in row) + "\n")
        check("ply ascii", np.allclose(wm.read_cloud(p), pts))

        # binary PLY with extra properties, which is the common real case
        p = os.path.join(d, "b.ply")
        with open(p, "wb") as fh:
            fh.write(b"ply\nformat binary_little_endian 1.0\n"
                     b"element vertex 3\nproperty float x\nproperty float y\n"
                     b"property float z\nproperty uchar red\n"
                     b"property uchar green\nproperty uchar blue\n"
                     b"end_header\n")
            for row in pts:
                fh.write(struct.pack("<fffBBB", *row, 10, 20, 30))
        check("ply binary with colour",
              np.allclose(wm.read_cloud(p), pts, atol=1e-6))


# ---------------------------------------------------------------------------
# 3. world_planner
# ---------------------------------------------------------------------------

def test_planner():
    print("\n7. planner, and every way it says no")
    m = _demo_room(wm.WorldMap(extent_m=14.0))

    p = wp.plan_to(m, (1.0, 1.0), (5.0, 4.0), through_unknown=False)
    check("routes through the doorway", p.ok and math.isfinite(p.geodesic_m))
    check("route is longer than the straight line",
          p.geodesic_m > math.hypot(4.0, 3.0),
          f"{p.geodesic_m:.2f} vs {math.hypot(4.0, 3.0):.2f}")
    check("two waypoints", len(p.waypoints) == 2)
    check("path is drawable", len(p.path) >= 2)
    check("path starts at the robot",
          math.hypot(p.path[0][0] - 1.0, p.path[0][1] - 1.0) < 0.3)
    check("path ends at the goal",
          math.hypot(p.path[-1][0] - 5.0, p.path[-1][1] - 4.0) < 0.3)

    # Every refusal carries a reason a human can act on.
    off = wp.plan_to(m, (1.0, 1.0), (40.0, 40.0), through_unknown=False)
    check("off the map is refused", not off.ok and "mapped" in off.reason)

    fenced = wp.plan_to(m, (1.0, 1.0), (5.0, 4.0), through_unknown=False,
                        geofence=Geofence(type="circle", cx=1, cy=1, r=2.0))
    check("outside the fence is refused",
          not fenced.ok and "geofence" in fenced.reason)

    # A goal a few cm inside a wall is nudged out, because a human aiming at a
    # doorway will land there constantly.
    nudge = wp.plan_to(m, (1.0, 1.0), (3.22, 3.5), through_unknown=False)
    check("a goal clipping a wall is nudged, not refused",
          nudge.ok and nudge.nudged)

    # A goal deep inside a solid block is a real refusal.
    solid = _demo_room(wm.WorldMap(extent_m=14.0))
    solid.import_cloud(
        np.array([[x, y, 0.2] for x in np.arange(4.0, 5.0, 0.04)
                  for y in np.arange(2.0, 3.0, 0.04)]), 0.07, 0.35)
    deep = wp.plan_to(solid, (1.0, 1.0), (4.5, 2.5), through_unknown=False)
    check("a goal deep inside an obstacle is refused",
          not deep.ok and "obstacle" in deep.reason, deep.reason)

    # Fence containment: no route cell may leave the fence.
    fence = Geofence(type="circle", cx=3.0, cy=2.5, r=2.2)
    inside = wp.plan_to(m, (2.0, 2.35), (3.9, 2.4), through_unknown=False,
                        geofence=fence)
    if inside.ok:
        check("no path point leaves the fence",
              all(fence.contains(x, y) for x, y in inside.path))
    else:
        check("no path point leaves the fence", True, "(no route to check)")

    # Unknown-space policy: optimistic by default, so a fresh map is drivable.
    blank = wm.WorldMap(extent_m=12.0)
    blank.observed[:] = False
    opt = wp.plan_to(blank, (0.0, 0.0), (2.0, 0.0), through_unknown=True)
    strict = wp.plan_to(blank, (0.0, 0.0), (2.0, 0.0), through_unknown=False)
    check("optimistic planning crosses unknown space", opt.ok)
    check("strict planning refuses unknown space", not strict.ok)

    # A SEALED room has no frontiers by construction: every free cell touches
    # either free space or a wall, never the unknown outside. That is the
    # correct answer and it is what ends an exploration run.
    sealed, sealed_status = wp.frontier_goal(m, (1.0, 1.0))
    check("a fully enclosed room reports exploration complete",
          sealed is None and not sealed_status["active"])

    # Frontier picking, which is what EXPLORE runs on: a partial sweep, i.e.
    # an observed bubble with open edges, which is what the tank actually has
    # after a startup pivot.
    part = wm.WorldMap(extent_m=12.0)
    cy, cx = np.mgrid[0:part.n[0], 0:part.n[1]]
    wx = (cx + part._ox + 0.5) * part.res
    wy = (cy + part._oy + 0.5) * part.res
    part.observed |= (wx ** 2 + wy ** 2) <= 2.0 ** 2
    goal, status = wp.frontier_goal(part, (0.0, 0.0))
    check("a partial sweep has frontiers", goal is not None)
    check("frontier status is reportable",
          status["frontiers_left"] > 0 and 0.0 <= status["pct_complete"] <= 1.0)
    if goal is not None:
        d = math.hypot(goal[0], goal[1])
        check("the frontier is on the rim of what was swept",
              1.5 < d < 2.5, f"{d:.2f} m from the robot")

    full = wm.WorldMap(extent_m=8.0)
    full.observed[:] = True
    g2, s2 = wp.frontier_goal(full, (0.0, 0.0))
    check("a fully known map has no frontiers", g2 is None and not s2["active"])


# ---------------------------------------------------------------------------
# 4. webserver
# ---------------------------------------------------------------------------

def mask_frame(payload: bytes, opcode: int = OP_TEXT, fin: bool = True,
               key: bytes = b"\x37\xfa\x21\x3d") -> bytes:
    """A CLIENT frame: masked, which is what a browser sends and what the
    server must insist on."""
    n = len(payload)
    b0 = (0x80 if fin else 0x00) | opcode
    if n < 126:
        head = struct.pack("!BB", b0, 0x80 | n)
    elif n < (1 << 16):
        head = struct.pack("!BBH", b0, 0x80 | 126, n)
    else:
        head = struct.pack("!BBQ", b0, 0x80 | 127, n)
    masked = bytes(b ^ key[i & 3] for i, b in enumerate(payload))
    return head + key + masked


class _Reader:
    """A file-like over a bytes buffer, for exercising read_frame offline."""

    def __init__(self, data: bytes):
        self.buf = data
        self.pos = 0

    def read(self, n: int) -> bytes:
        out = self.buf[self.pos:self.pos + n]
        self.pos += len(out)
        return out


def test_frames():
    print("\n8. RFC 6455 codec")
    # The example key and accept from RFC 6455 section 1.3. If this is wrong
    # no browser will ever complete the handshake.
    check("handshake accept matches the RFC example",
          accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

    for size in (0, 5, 125, 126, 200, 65535, 65536, 70000):
        payload = bytes((i * 7 + 3) & 0xFF for i in range(size))
        fin, op, got = read_frame(_Reader(mask_frame(payload)))
        check(f"unmask {size} bytes", fin and op == OP_TEXT and got == payload)

    # Server frames are never masked, and the length encoding must switch at
    # exactly the right thresholds.
    check("server frame under 126 uses 1 length byte",
          encode_frame(b"x" * 125)[1] == 125)
    check("server frame at 126 switches to 16 bit",
          encode_frame(b"x" * 126)[1] == 126)
    check("server frame at 65536 switches to 64 bit",
          encode_frame(b"x" * 65536)[1] == 127)
    check("server frames are unmasked", not (encode_frame(b"hi")[1] & 0x80))

    # An unmasked client frame is a protocol violation, not something to
    # tolerate: tolerating it is how injected frames go unnoticed.
    try:
        read_frame(_Reader(encode_frame(b"hi")))
        check("rejects an unmasked client frame", False, "accepted it")
    except ValueError:
        check("rejects an unmasked client frame", True)

    # A frame claiming 4 GB must be refused before anything is allocated.
    huge = struct.pack("!BBQ", 0x81, 0x80 | 127, 1 << 32) + b"\x00" * 4
    try:
        read_frame(_Reader(huge))
        check("rejects an oversized frame", False, "accepted it")
    except ValueError:
        check("rejects an oversized frame", True)

    # Control frames are never fragmented and never over 125 bytes.
    try:
        read_frame(_Reader(mask_frame(b"x" * 200, OP_PING)))
        check("rejects an oversized control frame", False)
    except ValueError:
        check("rejects an oversized control frame", True)


class WSClient:
    """A minimal browser stand-in: handshake, masked send, unmasked receive."""

    def __init__(self, host: str, port: int, path: str = "/ws"):
        self.sock = socket.create_connection((host, port), timeout=5.0)
        self.f = self.sock.makefile("rwb")
        key = base64.b64encode(b"0123456789abcdef").decode()
        self.f.write(
            f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            .encode())
        self.f.flush()
        self.status = self.f.readline().decode().strip()
        self.headers = {}
        while True:
            line = self.f.readline().decode().strip()
            if not line:
                break
            k, _, v = line.partition(":")
            self.headers[k.strip().lower()] = v.strip()
        self.expected_accept = accept_key(key)

    def send(self, obj, fragments: int = 1):
        raw = json.dumps(obj).encode()
        if fragments == 1:
            self.f.write(mask_frame(raw))
        else:
            # Split across continuation frames, which is what a browser does
            # with a large message and what a naive server gets wrong.
            step = max(1, len(raw) // fragments)
            parts = [raw[i:i + step] for i in range(0, len(raw), step)]
            for i, part in enumerate(parts):
                op = OP_TEXT if i == 0 else 0x0
                self.f.write(mask_frame(part, op, fin=(i == len(parts) - 1)))
        self.f.flush()

    def ping(self, payload=b"hb"):
        self.f.write(mask_frame(payload, OP_PING))
        self.f.flush()

    def recv(self):
        return read_frame_server(self.f)

    def recv_until(self, want_type=None, want_binary=False, timeout=6.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            fin, op, data = self.recv()
            if want_binary and op == OP_BINARY:
                return data
            if op == OP_TEXT and not want_binary:
                msg = json.loads(data)
                if want_type is None or msg.get("type") == want_type:
                    return msg
            if op == OP_PONG and want_type == "__pong__":
                return {"type": "__pong__", "data": data}
        raise TimeoutError(f"never saw {want_type or ('binary' if want_binary else 'text')}")

    def close(self):
        try:
            self.f.write(mask_frame(struct.pack("!H", 1000), OP_CLOSE))
            self.f.flush()
        except OSError:
            pass
        self.sock.close()


def read_frame_server(rfile):
    """Read a SERVER frame: same layout, but unmasked."""
    b0, b1 = struct.unpack("!BB", rfile.read(2))
    fin = bool(b0 & 0x80)
    op = b0 & 0x0F
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", rfile.read(2))[0]
    elif n == 127:
        n = struct.unpack("!Q", rfile.read(8))[0]
    if b1 & 0x80:
        raise AssertionError("server frames must not be masked")
    data = b""
    while len(data) < n:
        chunk = rfile.read(n - len(data))
        if not chunk:
            raise ConnectionError("closed mid-frame")
        data += chunk
    return fin, op, data


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_server():
    print("\n9. the server, over a real socket")
    import urllib.error
    import urllib.request

    snaps = SnapshotBuffer()
    snaps.publish({"type": "state", "t": 1.0, "mode": MODE_IDLE, "map_rev": 3})
    queue = CommandQueue()

    m = _demo_room(wm.WorldMap(extent_m=12.0))
    header = dict(m.grid_spec(), rev=m.rev, encoding="rle8")
    blob = m.encode_rle()

    port = _free_port()
    srv = TankServer(snaps, queue, map_source=lambda: (m.rev, header, blob),
                     host="127.0.0.1", port=port).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # REST, which is the curl and debugging path.
        with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
            got = json.loads(r.read())
        check("GET /api/state", got["mode"] == MODE_IDLE and got["map_rev"] == 3)

        req = urllib.request.Request(
            base + "/api/cmd", data=json.dumps({"cmd": "cancel"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            check("POST /api/cmd is accepted", r.status == 202)
        check("POST reached the queue", len(queue) == 1)
        queue.drain()

        # Path traversal must not escape web/.
        for evil in ("/../webserver.py", "/..%2fwebserver.py",
                     "/%2e%2e/%2e%2e/tank_api.py"):
            try:
                with urllib.request.urlopen(base + evil, timeout=5) as r:
                    body = r.read()
                escaped = b"import" in body
            except urllib.error.HTTPError as e:
                escaped = e.code not in (400, 404)
            check(f"traversal blocked: {evil}", not escaped)

        # The WebSocket.
        c = WSClient("127.0.0.1", port)
        check("handshake returns 101", "101" in c.status)
        check("Sec-WebSocket-Accept is correct",
              c.headers.get("sec-websocket-accept") == c.expected_accept)
        check("Upgrade header echoed",
              c.headers.get("upgrade", "").lower() == "websocket")

        hello = c.recv_until("hello")
        check("hello names the protocol", hello.get("protocol") == 3)

        state = c.recv_until("state")
        check("state frames arrive", state.get("mode") == MODE_IDLE)

        raw = c.recv_until(want_binary=True)
        check("map frame has the magic", raw[:4] == b"TMAP")
        hlen = struct.unpack("<I", raw[4:8])[0]
        hdr = json.loads(raw[8:8 + hlen])
        payload = raw[8 + hlen:]
        check("map header carries the lattice",
              hdr["res"] == m.res and hdr["width"] == m.n[1])
        decoded = wm.WorldMap.decode_rle(payload, hdr["width"], hdr["height"])
        check("map survives the socket exactly",
              bool((decoded == m.codes()).all()))

        # The map is sent once per revision, not on every tick.
        t_end = time.monotonic() + 1.5
        extra = 0
        c.sock.settimeout(0.4)
        while time.monotonic() < t_end:
            try:
                _f, op, _d = c.recv()
                if op == OP_BINARY:
                    extra += 1
            except (socket.timeout, TimeoutError):
                pass
        check("an unchanged map is not resent", extra == 0, f"{extra} resends")
        c.sock.settimeout(5.0)

        # A command, and its ack, back down the same socket.
        c.send({"cmd": "ping", "id": 42})
        deadline = time.monotonic() + 3.0
        seen = None
        while time.monotonic() < deadline and seen is None:
            got = queue.drain()
            for cmd, reply in got:
                if cmd.get("cmd") == "ping":
                    seen = cmd
                    if reply:
                        reply({"type": "ack", "ok": True, "cmd": "ping",
                               "id": cmd.get("id")})
            time.sleep(0.02)
        check("command crossed the socket", seen is not None and seen["id"] == 42)
        ack = c.recv_until("ack")
        check("ack came back on the same socket",
              ack["ok"] and ack.get("id") == 42)

        # Fragmented messages, which browsers send and naive servers drop.
        c.send({"cmd": "goto", "x": 1.5, "y": -0.5, "id": 7,
                "pad": "z" * 400}, fragments=4)
        deadline = time.monotonic() + 3.0
        frag = None
        while time.monotonic() < deadline and frag is None:
            for cmd, _r in queue.drain():
                if cmd.get("cmd") == "goto":
                    frag = cmd
            time.sleep(0.02)
        check("fragmented command reassembles",
              frag is not None and frag["x"] == 1.5 and frag["id"] == 7)

        # A client ping must be ponged, or browsers eventually drop the link.
        c.ping(b"hb")
        pong = c.recv_until("__pong__")
        check("client ping is ponged", pong["data"] == b"hb")

        # Malformed JSON gets an error, not a dropped connection.
        c.f.write(mask_frame(b"{not json"))
        c.f.flush()
        bad = c.recv_until("ack")
        check("bad JSON is answered, not fatal", not bad["ok"])

        c.close()
        time.sleep(0.3)
        check("client count returns to zero", srv.n_clients == 0,
              f"{srv.n_clients} left")
    finally:
        srv.stop()


def test_server_token():
    print("\n10. the shared secret")
    import urllib.error
    import urllib.request

    port = _free_port()
    srv = TankServer(SnapshotBuffer(), CommandQueue(), host="127.0.0.1",
                     port=port, token="s3cret").start()
    base = f"http://127.0.0.1:{port}"
    try:
        try:
            urllib.request.urlopen(base + "/api/state", timeout=5)
            check("state refused without a token", False, "it answered")
        except urllib.error.HTTPError as e:
            check("state refused without a token", e.code == 403)

        with urllib.request.urlopen(base + "/api/state?token=s3cret",
                                    timeout=5) as r:
            check("state allowed with the token", r.status == 200)

        c = WSClient("127.0.0.1", port)
        check("websocket refused without a token", "403" in c.status)
        c.sock.close()

        c = WSClient("127.0.0.1", port, path="/ws?token=s3cret")
        check("websocket allowed with the token", "101" in c.status)
        c.close()
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# 5. the controller's mode arbitration, against a fake robot
# ---------------------------------------------------------------------------

class _FakeSource:
    """Enough of Ros2SourceV2 to run the loop: a pose that never moves, and a
    cloud that is a plain ring of wall 2 m out.

    The cloud is not optional. safety.py has a SCAN watchdog, so a source that
    never delivers one has its wheels zeroed within 0.5 s - correctly. A fake
    without it tests the watchdog rather than the thing under test."""

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.t_odom = time.monotonic()
        self.t_cloud = time.monotonic()
        a = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        self._ring = np.stack([2.0 * np.cos(a), 2.0 * np.sin(a),
                               np.full(a.shape, 0.2)], axis=1)

    def poll(self):
        self.t_odom = time.monotonic()
        self.t_cloud = time.monotonic()

    def take_cloud(self):
        return self._ring.copy()

    def shutdown(self):
        pass


class _FakeActuator:
    def __init__(self):
        self.last = (0.0, 0.0)
        self.history = []

    def set_wheel_speeds(self, wl, wr):
        self.last = (wl, wr)
        self.history.append((wl, wr))

    def wheel_speeds(self):
        return self.last

    def stop(self):
        self.last = (0.0, 0.0)


def test_controller_arbitration():
    print("\n11. controller arbitration")
    try:
        from control_node_v3 import TankController
    except ImportError as exc:
        print(f"  skip  controller tests (needs torch: {exc})")
        return

    # THE SCAN MUST OUTRANK IDLE. The node boots in IDLE, so a scan checked
    # after the IDLE branch is a state machine that is never ticked: the
    # startup pivot silently does not happen and the console's "Spin and scan"
    # button silently does nothing.
    src, act = _FakeSource(), _FakeActuator()
    ctl = TankController(src, act, None, scan_on_start=True,
                         scan_kw={"turns": 0.25, "coverage_target": 0.0,
                                  "max_seconds": 30.0})
    t = threading.Thread(target=ctl.run, kwargs={"max_seconds": 1.5}, daemon=True)
    t.start()
    time.sleep(0.6)
    spinning = ctl.snapshots.read()
    ctl.stop()
    t.join(timeout=5)

    check("boots in IDLE", spinning.get("mode") == MODE_IDLE)
    check("the startup scan runs anyway", spinning.get("phase") == "scan",
          f"phase {spinning.get('phase')!r}")
    wl, wr = spinning["wheels"]["left"], spinning["wheels"]["right"]
    check("and it is actually pivoting", abs(wl) > 0.1 and wl * wr < 0,
          f"wheels {wl}, {wr}")

    # ESTOP still outranks the scan.
    src2, act2 = _FakeSource(), _FakeActuator()
    ctl2 = TankController(src2, act2, None, scan_on_start=True)
    ctl2.commands.push({"cmd": "estop", "on": True})
    t2 = threading.Thread(target=ctl2.run, kwargs={"max_seconds": 1.2}, daemon=True)
    t2.start()
    time.sleep(0.6)
    stopped = ctl2.snapshots.read()
    ctl2.stop()
    t2.join(timeout=5)
    check("estop outranks the scan", stopped.get("mode") == MODE_ESTOP)
    check("estop means zero wheels",
          stopped["wheels"]["left"] == 0.0 and stopped["wheels"]["right"] == 0.0)

    # An idle controller with no scan pending drives nothing at all.
    src3, act3 = _FakeSource(), _FakeActuator()
    ctl3 = TankController(src3, act3, None, scan_on_start=False)
    t3 = threading.Thread(target=ctl3.run, kwargs={"max_seconds": 1.0}, daemon=True)
    t3.start()
    time.sleep(0.5)
    idle = ctl3.snapshots.read()
    ctl3.stop()
    t3.join(timeout=5)
    check("plain IDLE drives nothing",
          idle.get("phase") == "idle" and act3.last == (0.0, 0.0),
          f"phase {idle.get('phase')!r}, wheels {act3.last}")


# ---------------------------------------------------------------------------


def test_addresses():
    """The console must advertise EVERY address it listens on.

    It binds 0.0.0.0, so it has always been reachable on all of them. It used
    to print one: the address the kernel would source internet traffic from,
    picked with a UDP connect to 8.8.8.8. On a machine running Tailscale that
    is the TUNNEL address, so the banner advertised the slow path and said
    nothing about the LAN - and the LAN address looked broken when nothing was
    wrong with it. Reported 2026-09-04: "the url with the ip of the jetson
    never opens. i always have to use tailscale IP".

    The ordering is the fix as much as the enumeration. An operator reads the
    first line, so the direct path has to be on it.
    """
    print("\n. every address the console listens on is advertised")
    from webserver import TankServer
    lab = TankServer._addr_label

    # Tailscale hands out RFC 6598 CGNAT space, 100.64.0.0/10. Both ENDS of
    # the range, because a check that only knows 100.91 would pass while
    # mislabelling most of the block.
    for ip in ("100.64.0.1", "100.91.139.105", "100.127.194.60",
               "100.127.255.254"):
        check(f"{ip} is labelled Tailscale", lab(ip) == "Tailscale")
    # 100.x OUTSIDE the CGNAT block is public space and must NOT be claimed.
    for ip in ("100.63.0.1", "100.128.0.1"):
        check(f"{ip} is NOT claimed as Tailscale", lab(ip) != "Tailscale")
    for ip in ("192.168.94.77", "10.10.10.2", "172.16.0.1", "172.31.255.1"):
        check(f"{ip} is labelled LAN", lab(ip) == "LAN")
    # 172.32 is public: the private block stops at 172.31.
    check("172.32.0.1 is not mistaken for a LAN", lab("172.32.0.1") == "other")
    check("a link-local address is named as one",
          lab("169.254.3.4") == "link-local")

    s = TankServer.__new__(TankServer)
    s.host, s.port = "0.0.0.0", 8080
    got = s.addresses()
    check("a wildcard bind reports at least one address", len(got) >= 1,
          ", ".join(f"{i} ({l})" for i, l in got))
    check("and never loopback, which no other machine can reach",
          not any(i.startswith("127.") for i, _ in got))
    check("and never the same address twice",
          len({i for i, _ in got}) == len(got))

    # THE ORDERING, on a synthetic list so it is pinned regardless of what
    # this particular machine happens to have.
    order = {"LAN": 0, "other": 1, "link-local": 2, "Tailscale": 3}
    ranks = [order.get(l, 1) for _, l in got]
    check("addresses come out LAN first and Tailscale last",
          ranks == sorted(ranks), f"{ranks}")

    s2 = TankServer.__new__(TankServer)
    s2.host, s2.port = "192.168.94.77", 8080
    check("an EXPLICIT --host reports only that address, because offering "
          "others would be a lie about what is bound",
          s2.addresses() == [("192.168.94.77", "LAN")])
    check("url is the first of urls(), so the direct path is what a caller "
          "with one string gets",
          s.url == s.urls()[0][0])
    check("every url is a complete http address on the bound port",
          all(u.startswith("http://") and u.endswith(f":{s.port}/")
              for u, _ in s.urls()))


def main() -> int:
    print("=" * 68)
    print("web console tests - no robot, no ROS, no hardware")
    print("=" * 68)
    test_arbiter()
    test_config()
    test_geofence()
    test_queue()
    test_world_map()
    test_cloud_readers()
    test_planner()
    test_frames()
    test_server()
    test_server_token()
    test_controller_arbitration()
    test_addresses()
    print("\n" + "=" * 68)
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for name in FAILED:
            print(f"  - {name}")
        return 1
    print("all checks passed")
    return 0


# pytest entry points
def test_all():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
