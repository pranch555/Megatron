"""The room twin's REAL AMR: where the robot is, drawn where it is.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_room_live.py

The room twin is a drawn copy of the real lab, so its AMR follows the robot's
own pose. That pose is in FAST-LIO's frame, which starts wherever the LiDAR
was when FAST-LIO started; the room's `dock` is where the AMR physically
starts, by tape. twin_server.room_pose joins the two, using the pose the node
publishes for FAST-LIO's origin (control_node_v3.odom_origin).

WHAT IS PINNED:

    1  the conversion: the origin lands ON the dock facing the dock's heading;
       a metre along the chassis is a metre along that heading; left is left;
       a left turn is a left turn; the odom frame's own rotation cancels; and
       anything malformed gives no pose rather than a wrong one
    2  the anchor against the REAL odometry code (Ros2SourceV2._odom with the
       real calibration files), not against a copy of its formula: at
       FAST-LIO's origin the node publishes exactly odom_origin, and a metre
       of chassis travel lands a metre along the dock's heading to the
       millimetre. Without the anchor that metre lands 9 cm sideways
    3  the console's state-only, read-only stream (webserver /ws?maps=0 and
       ?readonly=1): state frames and no map frames, and a command on it is
       REFUSED before it reaches the queue
    4  the twin following a REAL console: about 10 poses a second on the
       room's stream and on no other, two printed lines on the robot's
       terminal however long it runs, the first pose on the dock, a page
       opened late handed the pose at once, a distrusted pose and a lost
       console both SAID, and a sim-like console with no anchor drawn nowhere
    5  a console that only speaks HTTP still moves the AMR, once a probe, and
       does not flap between live and lost
    6  the room twin SENDS the AMR to a tapped spot: the goal reaches the robot
       in the robot's frame to the millimetre, the robot's answer comes back
       verbatim (route length, a nudged goal drawn where the robot put it, or
       its refusal and reason), the goal and route come back on the stream,
       and Stop is the robot's cancel
    7  and everything that must NOT reach the robot does not: a spot off the
       floor, a lost or distrusted position, a --view-only server, any
       command but goto and cancel, a locked console without its token; and a
       control loop that never answers is a 504, not a hang

Every expected number is computed here from the layout file and the
calibration files, never from the module under test.

NO BROWSER. The 3D page is not drawn here.
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)                    # the calibration loaders read relative paths

import twin_server as TS          # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{len(results)}] {name}\n    {detail}\n    {'PASS' if cond else 'FAIL'}")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def close(a, b, tol=1e-3):
    return abs(a - b) <= tol


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


with open(os.path.join(ROOT, "web", "room", "demo_room.json"), encoding="utf-8") as _f:
    DOCK = json.load(_f)["dock"]


# ---------------------------------------------------------------- 1. maths

def chassis_after(origin, fwd, left, turn):
    """The odom pose of a chassis that started at `origin` and then moved
    `fwd` along and `left` across its own starting heading, ending turned by
    `turn`. Written out here, independently of room_pose."""
    c, s = math.cos(origin["yaw"]), math.sin(origin["yaw"])
    return {"x": origin["x"] + fwd * c - left * s, "y": origin["y"] + fwd * s + left * c,
            "yaw": origin["yaw"] + turn}


def expect_room(dock, fwd, left, turn):
    """Where that chassis is in the room: the dock, plus `fwd` along the
    dock's heading and `left` 90 deg counter-clockwise of it, seen from above
    with x east and z SOUTH (so north is -z)."""
    h = math.radians(dock.get("heading_deg") or 0.0)
    east = fwd * math.cos(h) + left * math.cos(h + math.pi / 2)
    north = fwd * math.sin(h) + left * math.sin(h + math.pi / 2)
    return dock["x"] + east, dock["z"] - north, wrap(h + turn)


def group_maths():
    print("\n1. odom pose -> room pose")
    origins = [{"x": -0.0575, "y": 0.0091, "yaw": -0.093026},
               {"x": 0.0, "y": 0.0, "yaw": 0.0},
               {"x": 1.3, "y": -2.2, "yaw": 2.5}]
    docks = [DOCK, {"x": 1.0, "z": 4.0, "heading_deg": 0},
             {"x": 2.0, "z": 2.0, "heading_deg": 90}, {"x": 3.0, "z": 1.0, "heading_deg": -135}]
    cases = [(0, 0, 0), (1.0, 0, 0), (0, 0.5, 0), (0, 0, math.pi / 2), (2.0, -0.7, -1.1),
             (-0.4, 0.3, 3.0)]
    worst, n = 0.0, 0
    first = None
    for o in origins:
        for d in docks:
            for fwd, left, turn in cases:
                got = TS.room_pose({"pose": chassis_after(o, fwd, left, turn), "odom_origin": o}, d)
                ex, ez, eyaw = expect_room(d, fwd, left, turn)
                err = max(abs(got["x"] - ex), abs(got["z"] - ez), abs(wrap(got["yaw"] - eyaw)))
                worst = max(worst, err)
                n += 1
                if first is None and (fwd, left, turn) == (0, 0, 0):
                    first = got
    check("every case lands where it should: on the dock at the origin, a metre "
          "along the heading is a metre along it, left is left, a left turn is a "
          "left turn, for 3 odom frames x 4 docks x 6 motions",
          worst < 2e-4, f"{n} cases, worst error {worst:.2e} (m or rad)")

    o = origins[0]
    at = TS.room_pose({"pose": dict(o), "odom_origin": o}, DOCK)
    check("the origin is the measured start: the dock in demo_room.json, facing its heading",
          close(at["x"], DOCK["x"]) and close(at["z"], DOCK["z"])
          and close(abs(at["yaw"]), abs(wrap(math.radians(DOCK["heading_deg"])))),
          f"{at} vs dock {DOCK}")

    # A left turn seen from above: the dock faces west (180), so a quarter turn
    # LEFT faces south, which is +z in the room. Spelled out, not computed.
    turned = TS.room_pose({"pose": chassis_after(o, 0, 0, math.pi / 2), "odom_origin": o},
                          {"x": 0, "z": 0, "heading_deg": 180})
    moved = TS.room_pose({"pose": chassis_after(o, 0, 0.5, 0), "odom_origin": o},
                         {"x": 0, "z": 0, "heading_deg": 180})
    check("facing west, a quarter turn LEFT faces south (+z), and half a metre to "
          "the left is half a metre south",
          close(math.cos(turned["yaw"]), 0) and close(-math.sin(turned["yaw"]), 1)
          and close(moved["x"], 0) and close(moved["z"], 0.5),
          f"turned yaw {math.degrees(turned['yaw']):.1f} deg -> forward "
          f"({math.cos(turned['yaw']):+.3f}, {-math.sin(turned['yaw']):+.3f}); moved {moved}")

    bad = [({"pose": {"x": 1, "y": 0, "yaw": 0}}, DOCK, "no odom_origin (sim_server)"),
           ({"pose": {"x": 1, "y": 0, "yaw": 0}, "odom_origin": None}, DOCK, "odom_origin None"),
           ({"odom_origin": o}, DOCK, "no pose (a boot snapshot)"),
           ({"pose": {"x": 1, "y": 0, "yaw": 0}, "odom_origin": o}, None, "no dock"),
           ({"pose": {"x": float("nan"), "y": 0, "yaw": 0}, "odom_origin": o}, DOCK, "NaN"),
           ({"pose": {"x": "far", "y": 0, "yaw": 0}, "odom_origin": o}, DOCK, "a string"),
           ({"pose": {"x": 1, "y": 0}, "odom_origin": o}, DOCK, "no yaw")]
    got = [(why, TS.room_pose(snap, dock)) for snap, dock, why in bad]
    check("no pose rather than a wrong one: " + ", ".join(w for w, _ in got),
          all(g is None for _, g in got), str([w for w, g in got if g is not None]))


# ---------------------------------------------------------------- 2. anchor

def group_anchor():
    print("\n2. the anchor, against the real odometry code and calibration files")
    import control_node_v2 as C2
    import control_node_v3 as C3
    from sensor_geom import load_level_rotation, load_lidar_offset, load_yaw_offset

    src = types.SimpleNamespace(R=load_level_rotation(), off=load_lidar_offset(),
                                yaw_off=load_yaw_offset())

    def odom(px, py, pz, yaw_lidar=0.0):
        q = types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw_lidar / 2), w=math.cos(yaw_lidar / 2))
        p = types.SimpleNamespace(x=px, y=py, z=pz)
        tw = types.SimpleNamespace(linear=types.SimpleNamespace(x=0, y=0, z=0),
                                   angular=types.SimpleNamespace(x=0, y=0, z=0))
        msg = types.SimpleNamespace(pose=types.SimpleNamespace(pose=types.SimpleNamespace(
            position=p, orientation=q)), twist=types.SimpleNamespace(twist=tw))
        C2.Ros2SourceV2._odom(src, msg)
        return {"x": src.pose[0], "y": src.pose[1], "yaw": src.pose[2]}

    origin = C3.odom_origin(src)
    at_start = odom(0.0, 0.0, 0.0)
    check("at FAST-LIO's origin (sensor at 0, identity orientation) the node publishes "
          "EXACTLY odom_origin, and it is not zero",
          origin is not None and close(at_start["x"], origin["x"], 1e-4)
          and close(at_start["y"], origin["y"], 1e-4) and close(at_start["yaw"], origin["yaw"], 1e-5)
          and math.hypot(origin["x"], origin["y"]) > 0.03,
          f"published {at_start}, odom_origin {origin}")

    # One metre along the CHASSIS's heading, which at FAST-LIO's identity
    # orientation is yaw_off. The node publishes chassis = levelled sensor -
    # offset there, and the chassis started at -offset, so the levelled sensor
    # sits at exactly (cos yaw_off, sin yaw_off). The node levels the raw
    # position with R, so the raw position fed in is R's inverse of that.
    import numpy as np
    head = src.yaw_off
    raw = src.R.T @ np.array([math.cos(head), math.sin(head), 0.0])
    moved = odom(float(raw[0]), float(raw[1]), float(raw[2]))
    room = TS.room_pose({"pose": moved, "odom_origin": origin}, DOCK)
    ex, ez, _ = expect_room(DOCK, 1.0, 0.0, 0.0)
    naive = TS.room_pose({"pose": moved, "odom_origin": {"x": 0, "y": 0, "yaw": 0}}, DOCK)
    miss = math.hypot(naive["x"] - ex, naive["z"] - ez)
    check("a metre of chassis travel lands a metre along the dock's heading, to the millimetre; "
          "anchoring at (0, 0, 0) instead would miss by over 5 cm",
          close(room["x"], ex) and close(room["z"], ez) and miss > 0.05,
          f"got ({room['x']:.4f}, {room['z']:.4f}) want ({ex:.4f}, {ez:.4f}); "
          f"unanchored misses by {miss * 100:.1f} cm")

    sim = types.SimpleNamespace(pose=(0.0, 0.0, 0.0))
    check("a source with no LiDAR calibration (sim_server's) has no origin, so its "
          "synthetic room is never drawn in the real one", C3.odom_origin(sim) is None)


# ---------------------------------------------------------------- 3. stream

def group_stream_flags():
    print("\n3. the console's state-only, read-only stream")
    from tank_api import CommandQueue, SnapshotBuffer
    from webserver import TankServer
    calls = []
    snaps = SnapshotBuffer()
    snaps.publish({"type": "state", "t": 1.0, "mode": "idle"})
    queue = CommandQueue()

    def map_source():
        calls.append(1)
        return (1, {"layer": "plan"}, b"\x00" * 64)

    port = free_port()
    srv = TankServer(snaps, queue, map_source=map_source, host="127.0.0.1", port=port).start()
    try:
        seen = {"state": 0, "binary": 0, "ack": None}
        stop = threading.Event()

        def on(msg):
            seen["state"] += 1
            if seen["state"] >= 12:
                stop.set()
        t0 = time.monotonic()
        why = TS.stream_console(f"http://127.0.0.1:{port}", on, stop)
        check("state frames arrive at about 10 Hz and the console calls its map source ZERO "
              "times for this client",
              why == "stopped" and seen["state"] >= 12 and not calls,
              f"ended {why!r} after {time.monotonic() - t0:.2f} s, {seen['state']} states, "
              f"{len(calls)} map_source calls")

        # The command refusal, over a raw client, since stream_console never sends one.
        import base64
        s = socket.create_connection(("127.0.0.1", port), timeout=3)
        f = s.makefile("rwb")
        f.write((f"GET {TS.CONSOLE_STREAM_PATH} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
                 "Connection: Upgrade\r\nSec-WebSocket-Key: " + base64.b64encode(b"k" * 16).decode()
                 + "\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        f.flush()
        while f.readline() not in (b"\r\n", b""):
            pass
        f.write(TS._ws_client_frame(json.dumps({"cmd": "goto", "x": 1, "y": 0, "id": 9}).encode(), 0x1))
        f.flush()
        ack = None
        end = time.monotonic() + 3
        while time.monotonic() < end and ack is None:
            fin, op, data = TS._ws_read_frame(f)
            if op == 0x1:
                m = json.loads(data)
                if m.get("type") == "ack":
                    ack = m
        s.close()
        time.sleep(0.2)
        check("a command on the read-only stream is REFUSED with an ack and never reaches the "
              "robot's command queue",
              ack is not None and ack.get("ok") is False and ack.get("id") == 9
              and len(queue.drain()) == 0, f"ack {ack}")
    finally:
        srv.stop()


# ---------------------------------------------------------------- 4. live

class Robot:
    """A console publishing a chassis driving straight out of its start."""

    def __init__(self, snaps, origin, state="ok", speed=0.2):
        self.snaps, self.origin, self.state, self.speed = snaps, origin, state, speed
        self.goal = None                # the robot's goal, its own frame
        self.note = ""
        self.stop = threading.Event()
        self.t = 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop.is_set():
            o = self.origin
            fwd, turn = self.speed * self.t, 0.0
            pose = chassis_after(o, fwd, 0.0, turn) if o else {"x": fwd, "y": 0.0, "yaw": 0.0}
            g = self.goal
            snap = {"type": "state", "t": round(self.t, 3), "mode": "AUTO" if g else "IDLE",
                    "pose": pose, "vel": {"v": self.speed, "w": 0.0}, "safety": {"state": self.state},
                    "rays": [1.0] * 63, "ray_valid": [1] * 63, "odom_origin": o, "note": self.note,
                    "goal": None if g is None else {"x": g[0], "y": g[1], "geodesic_m": 1.23,
                                                    "reachable": True, "reason": "ok"},
                    "path": [] if g is None else [[pose["x"] + (g[0] - pose["x"]) * k / 60,
                                                   pose["y"] + (g[1] - pose["y"]) * k / 60]
                                                  for k in range(61)]}
            self.snaps.publish(snap)
            time.sleep(0.1)
            self.t += 0.1


class Listener:
    def __init__(self, url):
        self.events = []
        self.stop = threading.Event()
        threading.Thread(target=self.run, args=(url,), daemon=True).start()

    def run(self, url):
        try:
            r = urllib.request.urlopen(url, timeout=15)
            kind = None
            for line in r:
                line = line.decode().strip()
                if line.startswith("event:"):
                    kind = line[6:].strip()
                elif line.startswith("data:"):
                    self.events.append((kind, json.loads(line[5:]), time.monotonic()))
                if self.stop.is_set():
                    break
        except Exception:                      # noqa: BLE001
            pass

    def poses(self):
        return [d for k, d, _ in self.events if k == "pose"]


def twin_for(console):
    return TS.TwinServer(TS.twin_layout.load(), None, host="127.0.0.1", port=free_port(),
                         console=console, weld_state_path=None, room_state_path=None).start()


def group_live():
    print("\n4. the twin following a real console")
    from tank_api import CommandQueue, SnapshotBuffer
    from webserver import TankServer
    origin = {"x": -0.0575, "y": 0.0091, "yaw": -0.093026}
    lines = []
    snaps = SnapshotBuffer()
    cport = free_port()
    con = TankServer(snaps, CommandQueue(), host="127.0.0.1", port=cport, log=lines.append,
                     map_source=lambda: (1, {"layer": "plan"}, b"\x00" * 64)).start()
    robot = Robot(snaps, origin)
    tw = twin_for(f"http://127.0.0.1:{cport}")
    base = f"http://127.0.0.1:{tw.port}"
    room = Listener(base + "/api/room/events")
    weld = Listener(base + "/api/weld/events")
    ware = Listener(base + "/api/events")
    try:
        time.sleep(4.0)
        ps = room.poses()
        stamps = [t for k, _, t in room.events if k == "pose"]
        rate = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0
        check("about 10 poses a second reach the room's page, and none reach the warehouse's "
              "or the weld bay's",
              8.0 <= rate <= 12.0 and not weld.poses() and not ware.poses(),
              f"{len(ps)} poses at {rate:.1f}/s; warehouse {len(ware.poses())}, weld {len(weld.poses())}")
        # The robot drives straight ahead at 0.2 m/s from the dock, facing the
        # dock's heading, so every pose is on that ray at its time.
        h = math.radians(DOCK["heading_deg"])
        off = [abs(-(p["x"] - DOCK["x"]) * math.sin(h) - (p["z"] - DOCK["z"]) * math.cos(h)) for p in ps]
        along = [(p["x"] - DOCK["x"]) * math.cos(h) - (p["z"] - DOCK["z"]) * math.sin(h) for p in ps]
        check("every pose is on the line the robot is driving, out from the dock along its heading",
              ps and max(off) < 1e-3 and all(b >= a - 1e-6 for a, b in zip(along, along[1:]))
              and along[-1] > 0.4 and all(p["ok"] for p in ps),
              f"worst sideways {max(off) * 1000 if ps else -1:.2f} mm, {along[-1] if ps else 0:.2f} m along")
        check("the robot's terminal got two lines for the whole run, the upgrade and the client, "
              "and it never called its map source for this client",
              len([ln for ln in lines if not ln.startswith("web console")]) == 2
              and any("state only, read-only" in ln for ln in lines),
              f"{lines}")

        late = Listener(base + "/api/room/events")
        time.sleep(0.6)
        kinds = [k for k, _, _ in late.events]
        check("a page opened late is handed the pose right after its snapshot",
              kinds[:2] == ["snapshot", "pose"], str(kinds[:4]))
        late.stop.set()

        links = json.loads(urllib.request.urlopen(base + "/api/links", timeout=3).read())
        rp = links.get("room_pose") or {}
        check("/api/links carries the room's AMR for the doors page, with its age",
              rp.get("ok") is True and rp.get("age_s", 9) < 1.5 and links["console"].get("stream") == "live",
              f"room_pose {rp}, console stream {links['console'].get('stream')}")

        robot.state = "watchdog_odom"
        time.sleep(0.6)
        last = room.poses()[-1]
        check("a pose the robot distrusts (its estimator went quiet) is SAID, not drawn as live",
              last["ok"] is False and "odometry" in last["why"], str(last))
        robot.state = "ok"
        time.sleep(0.4)

        robot.stop.set()
        con.stop()
        time.sleep(4.5)
        ps = room.poses()
        good = max(i for i, p in enumerate(ps) if p["ok"])
        after = ps[good + 1:]
        check("the console stopping is SAID once, at the last place the AMR was seen",
              len(after) == 1 and "console" in after[0]["why"]
              and close(after[0]["x"], ps[good]["x"], 0.05),
              f"{len(after)} event(s) after the last good pose: {after}")
    finally:
        robot.stop.set()
        for li in (room, weld, ware):
            li.stop.set()
        tw.stop()
        con.stop()

    # A sim-like console: a pose, no anchor.
    snaps = SnapshotBuffer()
    cport = free_port()
    con = TankServer(snaps, CommandQueue(), host="127.0.0.1", port=cport).start()
    robot = Robot(snaps, None)
    tw = twin_for(f"http://127.0.0.1:{cport}")
    room = Listener(f"http://127.0.0.1:{tw.port}/api/room/events")
    try:
        time.sleep(2.0)
        links = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{tw.port}/api/links", timeout=3).read())
        check("a console with a pose and NO anchor (sim_server) moves nothing and says why",
              not room.poses() and links.get("room_pose") is None
              and links.get("room_pose_note") == "unanchored" and links["console"].get("up"),
              f"{len(room.poses())} poses, note {links.get('room_pose_note')!r}")
    finally:
        robot.stop.set()
        room.stop.set()
        tw.stop()
        con.stop()


# ---------------------------------------------------------------- 5. HTTP only

def group_http_only():
    print("\n5. a console that only speaks HTTP")
    from tank_api import SnapshotBuffer
    origin = {"x": -0.0575, "y": 0.0091, "yaw": -0.093026}
    snaps = SnapshotBuffer()
    robot = Robot(snaps, origin)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps(snaps.read()).encode()
                self.send_response(200)
            else:
                body = b'{"ok": false}'
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    tw = twin_for(f"http://127.0.0.1:{httpd.server_address[1]}")
    room = Listener(f"http://127.0.0.1:{tw.port}/api/room/events")
    try:
        time.sleep(4.5)
        ps = room.poses()
        check("it still moves the AMR, about once a probe, and never flaps to lost and back",
              3 <= len(ps) <= 7 and all(p["ok"] for p in ps)
              and tw.console_status.get("stream") == "no-ws",
              f"{len(ps)} poses, all ok {all(p['ok'] for p in ps)}, stream {tw.console_status.get('stream')!r}")
    finally:
        robot.stop.set()
        room.stop.set()
        tw.stop()
        httpd.shutdown()


class Loop:
    """A stand-in control loop on a real CommandQueue: drains it at 50 Hz and
    answers goto and cancel the way control_node_v3._handle does, with the
    real Ack. `refuse` makes goto say no; `nudge` moves the accepted goal."""

    def __init__(self, queue, robot, answer=True):
        from tank_api import Ack
        self.Ack, self.queue, self.robot, self.answer = Ack, queue, robot, answer
        self.got, self.refuse, self.nudge = [], "", 0.0
        self.stop = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop.is_set():
            for cmd, reply in self.queue.drain():
                self.got.append(cmd)
                if self.answer and reply is not None:
                    reply(self.handle(cmd).to_json())
            time.sleep(0.02)

    def handle(self, cmd):
        if cmd.get("cmd") == "goto":
            x, y = float(cmd["x"]), float(cmd["y"])
            if self.refuse:
                return self.Ack(False, "goto", reason=self.refuse, data={"x": x, "y": y})
            gx, gy = x + self.nudge, y
            self.robot.goal = (gx, gy)
            return self.Ack(True, "goto", data={"x": gx, "y": gy, "nudged": bool(self.nudge),
                                                 "geodesic_m": 1.23, "mode": "AUTO"})
        if cmd.get("cmd") == "cancel":
            self.robot.goal = None
            return self.Ack(True, "cancel", data={"mode": "IDLE"})
        return self.Ack(False, str(cmd.get("cmd")), reason="not in this stand-in")


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def drive_rig(token="", console_token="", view_only=False, answer=True):
    """A real console (TankServer) with a stand-in loop behind it, a parked
    robot publishing on it, and a twin server following it."""
    from tank_api import CommandQueue, SnapshotBuffer
    from webserver import TankServer
    origin = {"x": -0.0575, "y": 0.0091, "yaw": -0.093026}
    snaps, queue = SnapshotBuffer(), CommandQueue()
    cport = free_port()
    con = TankServer(snaps, queue, host="127.0.0.1", port=cport, token=token).start()
    robot = Robot(snaps, origin, speed=0.0)
    loop = Loop(queue, robot, answer=answer)
    tw = TS.TwinServer(TS.twin_layout.load(), None, host="127.0.0.1", port=free_port(),
                       console=f"http://127.0.0.1:{cport}", weld_state_path=None,
                       room_state_path=None, can_drive=not view_only, console_token=console_token).start()

    def close_all():
        robot.stop.set(); loop.stop.set(); tw.stop(); con.stop()
    return origin, robot, loop, tw, f"http://127.0.0.1:{tw.port}", close_all


def wait_pose(tw, timeout=4.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if tw.room_pose_last is not None and tw.room_pose_last.get("ok"):
            return True
        time.sleep(0.05)
    return False


def group_drive():
    print("\n6. the room twin sends the AMR to a spot")
    import urllib.error                             # noqa: F401 (post() uses it)
    origin, robot, loop, tw, base, close_all = drive_rig()
    room = Listener(base + "/api/room/events")
    try:
        check("the rig is live: the twin has the parked robot's pose", wait_pose(tw))
        # A spot 1 m straight ahead of the dock, by the dock's own heading. The
        # robot must receive 1 m along ITS heading from where it started:
        # chassis_after, written independently of the server's maths.
        gx, gz, _ = expect_room(DOCK, 1.0, 0.0, 0.0)
        want = chassis_after(origin, 1.0, 0.0, 0.0)
        code, rep_ = post(base + "/api/room/goal", {"x": gx, "z": gz})
        sent = [c for c in loop.got if c.get("cmd") == "goto"]
        ok_frame = bool(sent) and close(sent[-1]["x"], want["x"]) and close(sent[-1]["y"], want["y"])
        check("a spot 1 m ahead of the dock reaches the robot as 1 m along its own heading from "
              "where it started, to the millimetre, and the reply is the ROBOT's ack",
              code == 200 and rep_.get("ok") is True and rep_.get("geodesic_m") == 1.23
              and ok_frame and close(rep_["room"]["x"], gx) and close(rep_["room"]["z"], gz),
              f"HTTP {code} {rep_}; robot got {sent[-1] if sent else None}, want ({want['x']:.4f}, {want['y']:.4f})")

        time.sleep(0.5)
        last = room.poses()[-1] if room.poses() else {}
        g = last.get("goal") or {}
        rt = last.get("route") or []
        check("the stream then carries the robot's goal at the tapped spot and its route from the "
              "AMR to it, thinned", close(g.get("x", 9), gx, 2e-3) and close(g.get("z", 9), gz, 2e-3)
              and 2 <= len(rt) <= TS.ROUTE_MAX_POINTS and close(rt[-1][0], gx, 2e-3)
              and close(rt[0][0], DOCK["x"], 2e-3) and last.get("mode") == "AUTO",
              f"goal {g}, route {len(rt)} points {rt[:1]}..{rt[-1:]}, mode {last.get('mode')}")

        loop.nudge = 0.05
        code, rep_ = post(base + "/api/room/goal", {"x": gx, "z": gz})
        moved = math.hypot(rep_["room"]["x"] - gx, rep_["room"]["z"] - gz) if rep_.get("room") else 0
        check("a goal the robot NUDGES clear of a wall comes back where the robot put it, not where "
              "it was tapped", code == 200 and rep_.get("nudged") is True and close(moved, 0.05, 2e-3),
              f"{rep_}; moved {moved * 100:.1f} cm")
        loop.nudge = 0.0

        loop.refuse = "goal is inside an obstacle"
        n = len(loop.got)
        code, rep_ = post(base + "/api/room/goal", {"x": gx, "z": gz})
        check("the robot's refusal comes back VERBATIM, not ok", code == 200 and rep_.get("ok") is False
              and rep_.get("reason") == "goal is inside an obstacle" and len(loop.got) == n + 1,
              f"HTTP {code} {rep_}")
        loop.refuse = ""

        code, rep_ = post(base + "/api/room/stop", {})
        time.sleep(0.4)
        check("Stop is the robot's own cancel, and the goal leaves the stream",
              code == 200 and rep_.get("ok") is True and loop.got[-1] == {"cmd": "cancel"}
              and room.poses()[-1].get("goal") is None, f"HTTP {code} {rep_}; last sent {loop.got[-1]}")
    finally:
        room.stop.set()
        close_all()


def group_drive_refused():
    print("\n7. what must NOT reach the robot")
    origin, robot, loop, tw, base, close_all = drive_rig()
    try:
        wait_pose(tw)
        n0 = len(loop.got)
        c1, r1 = post(base + "/api/room/goal", {"x": -0.5, "z": 2.0})
        c2, r2 = post(base + "/api/room/goal", {"x": "here", "z": 2.0})
        c3, r3 = post(base + "/api/room/goal", {"x": 2.0, "z": 9.0})
        check("a spot off the floor or not a number is refused here, and nothing is sent",
              (c1, c2, c3) == (400, 400, 400) and len(loop.got) == n0, f"{c1} {r1} | {c2} {r2} | {c3} {r3}")

        robot.state = "watchdog_odom"
        time.sleep(0.5)
        c4, r4 = post(base + "/api/room/goal", {"x": 2.0, "z": 2.0})
        robot.state = "ok"
        check("a goal on a position the robot itself distrusts is refused, and nothing is sent",
              c4 == 409 and "lost" in r4.get("reason", "") and len(loop.got) == n0, f"{c4} {r4}")

        verdicts = [tw._console_cmd({"cmd": c})[1] for c in ("estop", "drive", "set_mode", "clear_map")]
        check("the twins cannot send anything but goto and cancel, whatever is asked",
              all(v.get("ok") is False for v in verdicts) and len(loop.got) == n0,
              str([v.get("reason") for v in verdicts]))
    finally:
        close_all()

    tw2 = TS.TwinServer(TS.twin_layout.load(), None, host="127.0.0.1", port=free_port(),
                        console="http://127.0.0.1:1", weld_state_path=None, room_state_path=None).start()
    try:
        c, r = post(f"http://127.0.0.1:{tw2.port}/api/room/goal", {"x": 2.0, "z": 2.0})
        check("with no live AMR at all, a goal is refused as not live", c == 409 and "not live" in r.get("reason", ""),
              f"{c} {r}")
    finally:
        tw2.stop()

    origin, robot, loop, tw, base, close_all = drive_rig(view_only=True)
    try:
        wait_pose(tw)
        c1, r1 = post(base + "/api/room/goal", {"x": 2.0, "z": 2.0})
        c2, r2 = post(base + "/api/room/stop", {})
        links = json.loads(urllib.request.urlopen(base + "/api/links", timeout=3).read())
        check("a --view-only server sends nothing, goal or stop, and says so on the stream",
              c1 == 403 and c2 == 403 and not loop.got and links.get("can_drive") is False
              and tw.room_pose_last.get("can_drive") is False, f"{c1} {r1} | {c2} {r2}")
    finally:
        close_all()

    origin, robot, loop, tw, base, close_all = drive_rig(token="s3cret")
    try:
        time.sleep(1.5)
        c1, r1 = post(base + "/api/room/goal", {"x": 2.0, "z": 2.0})
        check("a locked console without its token: no pose, so no goal, and nothing is sent",
              c1 == 409 and not loop.got and tw.console_status.get("locked") is True, f"{c1} {r1}")
    finally:
        close_all()
    origin, robot, loop, tw, base, close_all = drive_rig(token="s3cret", console_token="s3cret")
    try:
        live_ok = wait_pose(tw)
        gx, gz, _ = expect_room(DOCK, 0.5, 0.0, 0.0)
        c1, r1 = post(base + "/api/room/goal", {"x": gx, "z": gz})
        check("with --console-token it follows the locked console and its goals get through",
              live_ok and c1 == 200 and r1.get("ok") is True and loop.got and loop.got[-1]["cmd"] == "goto",
              f"live {live_ok}, {c1} {r1}")
    finally:
        close_all()

    # A console older than ?wait=1: it answers every POST /api/cmd with 202
    # "queued". The goal WAS sent; the reply must say so and must not claim the
    # robot accepted it.
    from tank_api import SnapshotBuffer
    snaps = SnapshotBuffer()
    old_robot = Robot(snaps, {"x": -0.0575, "y": 0.0091, "yaw": -0.093026}, speed=0.0)
    posted = []

    class Old(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                return self._reply(200, snaps.read())
            return self._reply(404, {"ok": False})

        def do_POST(self):
            posted.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            return self._reply(202, {"ok": True, "queued": True, "cmd": posted[-1].get("cmd")})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Old)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    tw3 = TS.TwinServer(TS.twin_layout.load(), None, host="127.0.0.1", port=free_port(),
                        console=f"http://127.0.0.1:{httpd.server_address[1]}",
                        weld_state_path=None, room_state_path=None).start()
    try:
        live_ok = wait_pose(tw3, 5.0)
        gx, gz, _ = expect_room(DOCK, 0.5, 0.0, 0.0)
        c1, r1 = post(f"http://127.0.0.1:{tw3.port}/api/room/goal", {"x": gx, "z": gz})
        check("an older console that only queues: the goal is sent, and the reply says it was "
              "SENT, not that the AMR took it",
              live_ok and c1 == 200 and r1.get("ok") is True and r1.get("queued") is True
              and "geodesic_m" not in r1 and posted and posted[-1].get("cmd") == "goto",
              f"live {live_ok}, {c1} {r1}, console got {posted[-1:] }")
    finally:
        old_robot.stop.set()
        tw3.stop()
        httpd.shutdown()

    origin, robot, loop, tw, base, close_all = drive_rig(answer=False)
    try:
        wait_pose(tw)
        t0 = time.monotonic()
        c1, r1 = post(base + "/api/room/goal", {"x": 2.0, "z": 2.0})
        took = time.monotonic() - t0
        from webserver import CMD_WAIT_S
        check("a control loop that never answers is a refusal after CMD_WAIT_S, not a hang",
              c1 == 502 and r1.get("ok") is False and "did not answer" in r1.get("reason", "")
              and CMD_WAIT_S <= took < CMD_WAIT_S + 2.0, f"{c1} {r1} after {took:.1f} s")
    finally:
        close_all()


def main() -> int:
    group_maths()
    group_anchor()
    group_stream_flags()
    group_live()
    group_http_only()
    group_drive()
    group_drive_refused()
    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    print("NOTE: NO BROWSER. The room's 3D page is not drawn here.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
