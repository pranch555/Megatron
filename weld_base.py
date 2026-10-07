"""weld_base.py - drive the AMR for weld tests with the LiDAR OFF: wheel odometry and the MANUAL API.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python weld_base.py              # motors ARMED
    /mnt/ssd/tank_venv/bin/python weld_base.py --dry-run    # reads, never drives

    then, in another terminal, the weld run exactly as with the real node:
    /mnt/ssd/tank_venv/bin/python weld_orbit_run.py --mode orbit ...

Pranav, 2026-10-05: "i want a start option where the tank can start without
the lidar being powered."

WHAT IT IS. A stand-in for control_node_v3, for weld runs only, on the
console's port 8080 so `weld_orbit_run.py` needs no flag. It serves the two
endpoints that program uses:

    GET  /api/state    pose (x, y, yaw), vel (v, w), mode, safety, battery
    POST /api/cmd      {"cmd": "set_mode", "mode": "MANUAL" | "IDLE"}
                       {"cmd": "drive", "v": m/s, "w": rad/s}
                       {"cmd": "estop"}, {"cmd": "clear_estop"}

and drives the board through motor_bridge.MotorBridge, the driver the node
uses, with tank_runtime_v2.cmd_to_wheels, the node's own (v, w) to wheels.

THE POSE IS DEAD RECKONING FROM THE WHEEL ENCODERS, with the node's own
arithmetic integrated: control_node_v3._vel_from_wheels takes
v = (wl + wr) / 2 * S.WHEEL_RADIUS_M and w = S.YAW_GAIN * (wr - wl), and here
the same two lines are applied to the change in each track's angle every
control tick. It starts at (0, 0, 0) where the AMR stands, which is all
`--weld-right D` needs.

WHAT IT IS NOT, and every line of this matters on the floor:

  - NO OBSTACLE STOP. The node's safety layer stops forward motion 0.30 m
    from anything the LiDAR sees. There is no LiDAR here. Nothing stops the
    AMR but: the STOP button on http://<jetson>:8080/, Ctrl-C in this
    terminal, the 0.30 s deadman (no fresh drive command and the wheels go
    to zero, as the node's MANUAL does), and the speed caps below.
  - NO MAP, NO PLANNER, NO POLICY. It goes only where it is told, in MANUAL.
  - THE POSE DRIFTS. Track slip and the yaw gain (the boot pivot delivered
    0.92-0.98 of the model, CLAUDE.md 17.7) make heading error grow with
    every turn: a few percent of a 360 deg lap is 7-18 deg. The weld orbit's
    image lock re-centres on the weld the camera SEES, which is what makes a
    lap usable on this pose; `weld_orbit_run` widens its allowed weld shift
    for it automatically (it reads `odometry` in the state).
  - It must not run alongside the control node: both want the motor board
    and port 8080. It refuses to start if the port is taken.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import tank_spec_sim as S                     # noqa: E402
from tank_runtime_v2 import cmd_to_wheels               # noqa: E402

PORT = 8080                  # the console's, so weld_orbit_run needs no flag
CTRL_HZ = 50.0               # the node's loop rate
MANUAL_HEARTBEAT_S = 0.30    # MIRROR of tank_api.MANUAL_HEARTBEAT_S
# Speed caps for weld work. The orbit asks 0.064 m/s and ~0.11 rad/s at a
# 0.6 m circle, entering at 0.07 and pivoting at 0.4; these leave room for
# that and nothing near the node's V_MAX 0.31 / W_MAX 2.0, because nothing
# here sees an obstacle.
V_CAP = 0.15
W_CAP = 0.8
VEL_WINDOW_S = 0.15          # as MotorBridge.SPEED_WINDOW_S
LOG_HZ = 10.0
BATTERY_S = 2.0
INT32_SPAN = 1 << 32


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Odometry:
    """Pose from cumulative encoder counts, the node's v/w integrated."""

    def __init__(self, bridge):
        self.b = bridge
        self.x = self.y = self.yaw = 0.0
        self.s = 0.0                 # distance along the path, m
        self.psi = 0.0               # unwrapped yaw, rad
        self.v = self.w = 0.0
        self._prev: Optional[list] = None
        self._hist: Deque[Tuple[float, float, float]] = deque()
        self.reads = 0

    def _side_delta(self, counts, keys) -> float:
        b = self.b
        tot = 0.0
        for k in keys:
            ch = b.channels[k]
            d = counts[ch] - self._prev[ch]
            if d > (1 << 31):
                d -= INT32_SPAN
            elif d < -(1 << 31):
                d += INT32_SPAN
            tot += d * b.enc_signs[k]
        return tot / len(keys) / b.counts_per_rev * 2.0 * math.pi

    def update(self, t: float) -> None:
        counts = list(self.b.board.read_encoders())
        self.reads += 1
        if self._prev is None:
            self._prev = counts
            self._hist.append((t, self.s, self.psi))
            return
        dl = self._side_delta(counts, self.b.left_keys)
        dr = self._side_delta(counts, self.b.right_keys)
        self._prev = counts
        ds = 0.5 * (dl + dr) * S.WHEEL_RADIUS_M
        dpsi = S.YAW_GAIN * (dr - dl)
        mid = self.yaw + 0.5 * dpsi
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.yaw = wrap(self.yaw + dpsi)
        self.s += ds
        self.psi += dpsi
        self._hist.append((t, self.s, self.psi))
        while len(self._hist) > 2 and t - self._hist[1][0] >= VEL_WINDOW_S:
            self._hist.popleft()
        t0, s0, p0 = self._hist[0]
        if t - t0 > 1e-3:
            self.v = (self.s - s0) / (t - t0)
            self.w = (self.psi - p0) / (t - t0)


class Base:
    def __init__(self, bridge, dry_run: bool, max_wheel: float, log_path: str,
                 clock=time.monotonic):
        self.clock = clock
        self.bridge = bridge
        self.dry = dry_run
        self.max_wheel = float(max_wheel)
        self.odo = Odometry(bridge)
        self.lock = threading.Lock()
        self.mode = "IDLE"
        self.estop = False
        self.estop_reason = ""
        self.cmd = (0.0, 0.0)
        self.cmd_t = -1e9
        self.applied = (0.0, 0.0)
        self.battery_v: Optional[float] = None
        self.errors = 0
        self.last_error = ""
        self.ticks = 0
        self.running = True
        self._log = open(log_path, "a", encoding="utf-8")
        self.log_path = log_path

    # -- what the HTTP side calls ------------------------------------------

    def command(self, d: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        c = d.get("cmd")
        with self.lock:
            if c == "estop":
                self.estop, self.estop_reason = True, str(d.get("why", "operator"))
                self.mode = "ESTOP"
                self.cmd = (0.0, 0.0)
                return 200, {"ok": True}
            if c == "clear_estop":
                self.estop, self.mode = False, "IDLE"
                return 200, {"ok": True}
            if self.estop:
                return 409, {"ok": False, "error": "ESTOP is latched; clear it first"}
            if c == "set_mode":
                m = str(d.get("mode", "")).upper()
                if m not in ("MANUAL", "IDLE"):
                    return 400, {"ok": False, "error": "this base has MANUAL and IDLE only"}
                self.mode = m
                self.cmd = (0.0, 0.0)
                return 200, {"ok": True}
            if c == "drive":
                if self.mode != "MANUAL":
                    return 409, {"ok": False, "error": f"mode is {self.mode}, not MANUAL"}
                try:
                    v, w = float(d.get("v", 0.0)), float(d.get("w", 0.0))
                except (TypeError, ValueError):
                    return 400, {"ok": False, "error": "v and w must be numbers"}
                if not (math.isfinite(v) and math.isfinite(w)):
                    return 400, {"ok": False, "error": "v and w must be finite"}
                self.cmd = (max(-V_CAP, min(V_CAP, v)), max(-W_CAP, min(W_CAP, w)))
                self.cmd_t = self.clock()
                return 200, {"ok": True}
        return 400, {"ok": False, "error": f"unknown cmd {c!r}"}

    def state(self) -> Dict[str, Any]:
        o = self.odo
        with self.lock:
            mode, est, applied = self.mode, self.estop, self.applied
        return {"t": round(self.clock(), 4), "mode": mode,
                "pose": {"x": o.x, "y": o.y, "yaw": o.yaw},
                "vel": {"v": o.v, "w": o.w},
                "safety": {"state": "estop" if est else "ok"},
                "odometry": "wheels",
                # Computed this tick from the encoders, so its age is the
                # read itself; weld_orbit_run uses this instead of FAST-LIO's
                # 0.29 s when it is present.
                "pose_age_s": 0.02,
                "applied": {"v": applied[0], "w": applied[1]},
                "battery_v": self.battery_v, "dry_run": self.dry,
                "errors": self.errors, "last_error": self.last_error,
                "estop_reason": self.estop_reason if est else ""}

    # -- the control loop ----------------------------------------------------

    _next_log = -1e9
    _next_batt = -1e9

    def tick(self, t: float) -> None:
        """One control step: odometry, the deadman, the wheels, the log."""
        try:
            self.odo.update(t)
        except Exception as exc:                       # noqa: BLE001
            self.errors += 1
            self.last_error = f"encoders: {exc}"
        with self.lock:
            fresh = (self.mode == "MANUAL" and not self.estop
                     and t - self.cmd_t <= MANUAL_HEARTBEAT_S)
            v, w = self.cmd if fresh else (0.0, 0.0)
            self.applied = (v, w)
        if not self.dry:
            wl, wr = cmd_to_wheels(v, w, wheel_max=self.max_wheel)
            try:
                self.bridge.set_wheel_speeds(wl, wr)
            except Exception as exc:                   # noqa: BLE001
                self.errors += 1
                self.last_error = f"motors: {exc}"
        if t >= self._next_batt:
            self._next_batt = t + BATTERY_S
            try:
                self.battery_v = round(self.bridge.board.read_battery_v(), 2)
            except Exception:                          # noqa: BLE001
                pass
        if t >= self._next_log:
            self._next_log = t + 1.0 / LOG_HZ
            self._log.write(json.dumps(self.state(), default=float) + "\n")
        self.ticks += 1

    def run(self) -> None:
        period = 1.0 / CTRL_HZ
        nxt = time.monotonic()
        while self.running:
            self.tick(time.monotonic())
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
            if nxt < time.monotonic() - 1.0:
                nxt = time.monotonic()

    def shutdown(self, ctl: Optional[threading.Thread] = None) -> bool:
        """Stop the loop FIRST, then the motors: a last tick that wrote a
        fresh drive command after the stop would leave the board latched on
        it (it has no deadman of its own, CLAUDE.md 16.12)."""
        self.running = False
        if ctl is not None:
            ctl.join(timeout=2.0)
        ok = True
        if not self.dry:
            try:
                ok = bool(self.bridge.stop(confirm=True))
            except Exception:                          # noqa: BLE001
                ok = False
        self._log.close()
        return ok


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weld base</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#111; color:#ddd; font:16px/1.4 system-ui,sans-serif; padding:16px; }
 .big { font:600 24px/1.2 ui-monospace,monospace; color:#fff; }
 .lab { font-size:12px; color:#999; text-transform:uppercase; letter-spacing:.06em; }
 .row { display:flex; flex-wrap:wrap; gap:14px 28px; margin:12px 0; }
 #stop { width:100%; max-width:520px; font:700 34px/1 system-ui; padding:28px; border:0;
         border-radius:14px; background:#d93636; color:#fff; cursor:pointer; }
 #clear { font:inherit; padding:8px 14px; border-radius:8px; border:1px solid #444;
          background:#262626; color:#eee; cursor:pointer; }
 .warn { color:#ffb347; max-width:70ch; }
</style></head><body>
<button id="stop">STOP</button>
<div class="row">
 <div><div class="lab">mode</div><div class="big" id="mode">-</div></div>
 <div><div class="lab">pose (wheel odometry)</div><div class="big" id="pose">-</div></div>
 <div><div class="lab">speed</div><div class="big" id="vel">-</div></div>
 <div><div class="lab">battery</div><div class="big" id="bat">-</div></div>
</div>
<button id="clear">Clear the stop</button>
<p class="warn">NO LIDAR: nothing stops the AMR for an obstacle. This button, Ctrl-C in
the weld_base terminal, or 0.3 s without a drive command stops it.</p>
<p id="err" class="warn"></p>
<script>
const $ = id => document.getElementById(id);
const post = b => fetch('/api/cmd', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(b)});
$('stop').onclick = () => post({cmd:'estop', why:'STOP button'});
$('clear').onclick = () => post({cmd:'clear_estop'});
async function poll() {
  try {
    const s = await (await fetch('/api/state')).json();
    $('mode').textContent = s.mode + (s.dry_run ? ' (dry run)' : '');
    $('pose').textContent = s.pose.x.toFixed(3) + ', ' + s.pose.y.toFixed(3) + ' m, '
      + (s.pose.yaw * 180 / Math.PI).toFixed(1) + ' deg';
    $('vel').textContent = s.vel.v.toFixed(3) + ' m/s, ' + (s.vel.w * 180 / Math.PI).toFixed(1) + ' deg/s';
    $('bat').textContent = s.battery_v == null ? '-' : s.battery_v.toFixed(2) + ' V';
    $('err').textContent = s.errors ? (s.errors + ' errors, last: ' + s.last_error) : '';
  } catch (e) { $('mode').textContent = 'NO CONNECTION'; }
  setTimeout(poll, 250);
}
poll();
</script></body></html>"""


def make_handler(base: Base):
    page = PAGE.encode()

    class H(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *_a):
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                return self._send(200, "text/html; charset=utf-8", page)
            if p == "/api/state":
                return self._send(200, "application/json",
                                  json.dumps(base.state(), default=float).encode())
            self._send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.path.split("?")[0] != "/api/cmd":
                return self._send(404, "text/plain", b"not found")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                d = json.loads(self.rfile.read(min(n, 4096)).decode() or "{}")
                if not isinstance(d, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, "application/json", b'{"ok":false,"error":"bad json"}')
            code, out = base.command(d)
            self._send(code, "application/json", json.dumps(out).encode())
    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--config", default=os.path.join(HERE, "tank_hw_config.json"))
    ap.add_argument("--max-wheel", type=float, default=8.18,
                    help="as control_node_v3: keep at or below 8.18 (CLAUDE.md 11.5)")
    ap.add_argument("--dry-run", action="store_true",
                    help="read the encoders and serve the pose; never drive")
    a = ap.parse_args(argv)

    import motor_bridge as MB
    try:
        bridge = MB.connect(a.config)          # configures the board, stops it
    except Exception as exc:                   # noqa: BLE001
        print(f"MOTOR BOARD: could not open it ({exc.__class__.__name__}: {exc}). "
              f"Is the board powered and on I2C bus 7?")
        return 2
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs("/mnt/ssd/weld_captures", exist_ok=True)
    base = Base(bridge, a.dry_run, a.max_wheel,
                f"/mnt/ssd/weld_captures/base_{stamp}.jsonl")
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(base))
    except OSError as exc:
        print(f"PORT {a.port}: {exc}. Is the control node (or another "
              f"weld_base) running? Only one may hold the motor board.")
        base.shutdown()
        return 2
    srv.daemon_threads = True
    ctl = threading.Thread(target=base.run, daemon=True)
    ctl.start()

    # shutdown() waits for serve_forever() to return, and a signal handler
    # runs in the MAIN thread, which is the one inside serve_forever(). Called
    # here directly it waited on itself forever: on 2026-10-06 Ctrl-C hung
    # weld_base with the final confirmed motor stop never written (the
    # control thread's deadman still held the wheels at zero). So it is
    # asked for from a thread of its own.
    def _sig(_s, _f):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    for s_ in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s_, _sig)

    print("WELD BASE: wheel odometry, NO LiDAR, "
          + ("DRY RUN (never drives)" if a.dry_run else "MOTORS ARMED"))
    print(f"  pose starts at (0, 0, 0) where the AMR stands now; "
          f"speed caps {V_CAP} m/s, {W_CAP} rad/s; deadman {MANUAL_HEARTBEAT_S} s")
    print("  NOTHING STOPS IT FOR AN OBSTACLE. The STOP button is on:")
    try:
        import subprocess
        txt = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True,
                             text=True, timeout=2).stdout
        ips = [ln.split()[3].split("/")[0] for ln in txt.splitlines()]
        ips = [i for i in ips if not i.startswith("127.")]
        ips.sort(key=lambda i: i.startswith("100."))
    except Exception:                          # noqa: BLE001
        ips = ["localhost"]
    for ip in ips:
        print(f"    http://{ip}:{a.port}/")
    print(f"  log: {base.log_path}.  Ctrl-C stops the AMR and exits.")
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        ok = base.shutdown(ctl)
        if not ok:
            print("\n  ** THE STOP WAS NOT CONFIRMED by the encoders. "
                  "CUT THE MOTOR POWER. **\n")
        else:
            print("stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
