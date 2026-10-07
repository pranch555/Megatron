"""weld_base: the AMR driven for weld tests with the LiDAR off.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_weld_base.py

Against a SIMULATED motor board whose encoder counts follow the commanded
wheel speeds, on a simulated clock, so every timing check is exact. What is
pinned: the odometry is the control node's own v/w integrated (a commanded
lap closes on itself, a commanded turn lands where the node's 0.986x echo of
the command says), the 0.30 s deadman, the speed caps, MANUAL only, a latched
ESTOP, the HTTP surface weld_orbit_run uses, and that the final stop is
written AFTER the control loop has stopped.

NOT TESTED HERE: a real board (it was unpowered on 2026-10-05 and weld_base
refused to start, naming it), real track slip, and the real drift of a lap.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import weld_base as WB                                        # noqa: E402
from sim import tank_spec_sim as S                            # noqa: E402

fails = []
n_checks = [0]


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeBoard:
    def __init__(self, bridge):
        self.br = bridge
        self.counts = [0, 0, 0, 0]

    def read_encoders(self):
        return list(self.counts)

    def read_battery_v(self):
        return 12.3


class FakeBridge:
    """The MotorBridge surface weld_base touches. Wheels obey at once."""

    def __init__(self):
        self.channels = {"right": 0, "left": 1}
        self.enc_signs = {"right": 1, "left": 1}
        self.counts_per_rev = 1980.0
        self.left_keys = ("left",)
        self.right_keys = ("right",)
        self.board = FakeBoard(self)
        self.wl = self.wr = 0.0
        self.writes = []
        self.stopped_after_loop = None
        self.loop_alive = None

    def set_wheel_speeds(self, wl, wr):
        self.wl, self.wr = wl, wr
        self.writes.append((wl, wr))
        return [0, 0, 0, 0]

    def advance(self, dt):
        # A real encoder ACCUMULATES: the fraction of a count left over this
        # tick is there next tick. Rounding each tick on its own threw away a
        # quarter of a slow lap's turn in the first version of this fake.
        k = self.counts_per_rev / (2.0 * math.pi)
        self._acc = getattr(self, "_acc", [0.0, 0.0])
        self._acc[0] += self.wl * dt * k
        self._acc[1] += self.wr * dt * k
        self.board.counts[self.channels["left"]] = int(math.floor(self._acc[0]))
        self.board.counts[self.channels["right"]] = int(math.floor(self._acc[1]))

    def stop(self, confirm=True):
        self.stopped_after_loop = not (self.loop_alive() if self.loop_alive else False)
        self.wl = self.wr = 0.0
        return True


def rig():
    clk = Clock()
    br = FakeBridge()
    log = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False).name
    base = WB.Base(br, dry_run=False, max_wheel=8.18, log_path=log, clock=clk)
    return clk, br, base


def run_for(clk, br, base, seconds, drive=None, every=0.05):
    """Step the base at 50 Hz for `seconds`, re-sending `drive` (v, w) every
    `every` seconds as weld_orbit_run does."""
    dt = 1.0 / WB.CTRL_HZ
    next_cmd = clk.t
    for _ in range(int(round(seconds / dt))):
        if drive is not None and clk.t >= next_cmd:
            base.command({"cmd": "drive", "v": drive[0], "w": drive[1]})
            next_cmd = clk.t + every
        base.tick(clk.t)
        br.advance(dt)
        clk.t += dt


# ==========================================================================
print("\n== 1. modes: MANUAL only, and drive only in MANUAL ==")
clk, br, base = rig()
code, out = base.command({"cmd": "drive", "v": 0.05, "w": 0.0})
check("a drive in IDLE is refused", code == 409, out.get("error"))
code, out = base.command({"cmd": "set_mode", "mode": "AUTO"})
check("AUTO does not exist here (no policy, no planner)", code == 400, out.get("error"))
code, _ = base.command({"cmd": "set_mode", "mode": "MANUAL"})
check("MANUAL is accepted", code == 200 and base.mode == "MANUAL")
code, _ = base.command({"cmd": "drive", "v": float("nan"), "w": 0.0})
check("a NaN speed is refused", code == 400)

# ==========================================================================
print("\n== 2. the odometry is the node's v/w, integrated ==")
clk, br, base = rig()
base.command({"cmd": "set_mode", "mode": "MANUAL"})
w_cmd = 0.6
t_turn = 2.0 * math.pi / (w_cmd * S.YAW_GAIN * S.TRACK_WIDTH_EFF_M / S.WHEEL_RADIUS_M)
run_for(clk, br, base, t_turn, drive=(0.0, w_cmd))
o = base.odo
echo = S.YAW_GAIN * S.TRACK_WIDTH_EFF_M / S.WHEEL_RADIUS_M
check(f"a pivot reads back as the node's {echo:.3f}x echo of the command: one "
      f"full turn after 2 pi / ({echo:.3f} w) seconds", abs(math.degrees(o.psi) - 360.0) < 2.0
      and math.hypot(o.x, o.y) < 0.005,
      f"turned {math.degrees(o.psi):.1f} deg, moved {100 * math.hypot(o.x, o.y):.2f} cm")
clk, br, base = rig()
base.command({"cmd": "set_mode", "mode": "MANUAL"})
v, R = 0.064, 0.595
w = -v / R / echo                       # commanded so the ODOMETRY yaws at v/R
lap = 2.0 * math.pi * R / v
run_for(clk, br, base, lap, drive=(v, w))
o = base.odo
check("a clockwise lap at the recorded 0.595 m closes on itself: back where "
      "it started, facing the same way", math.hypot(o.x, o.y) < 0.02
      and abs(math.degrees(o.psi) + 360.0) < 3.0,
      f"{100 * math.hypot(o.x, o.y):.1f} cm from the start, turned "
      f"{math.degrees(o.psi):.1f} deg, path {o.s:.3f} m vs {2 * math.pi * R:.3f}")
check("... and the speed it reports is the speed commanded", abs(o.v - v) < 0.004,
      f"v {o.v:.4f} m/s")

# ==========================================================================
print("\n== 3. the deadman and the caps ==")
clk, br, base = rig()
base.command({"cmd": "set_mode", "mode": "MANUAL"})
run_for(clk, br, base, 0.5, drive=(0.5, -3.0))
check(f"speeds are capped at {WB.V_CAP} m/s and {WB.W_CAP} rad/s (nothing here "
      f"sees an obstacle)", base.applied == (WB.V_CAP, -WB.W_CAP), f"{base.applied}")
run_for(clk, br, base, WB.MANUAL_HEARTBEAT_S - 0.06)
check("still driving just inside the 0.30 s heartbeat", base.applied != (0.0, 0.0))
run_for(clk, br, base, 0.1)
check("stopped once 0.30 s pass without a drive command (the program that "
      "drives it died, or the link did)", base.applied == (0.0, 0.0)
      and br.writes[-1] == (0.0, 0.0), f"last write {br.writes[-1]}")

# ==========================================================================
print("\n== 4. ESTOP is latched until cleared ==")
clk, br, base = rig()
base.command({"cmd": "set_mode", "mode": "MANUAL"})
run_for(clk, br, base, 0.2, drive=(0.1, 0.0))
base.command({"cmd": "estop", "why": "test"})
run_for(clk, br, base, 0.1, drive=(0.1, 0.0))
check("ESTOP zeroes the wheels on the next tick and refuses drive commands",
      base.applied == (0.0, 0.0) and br.writes[-1] == (0.0, 0.0))
check("... reports mode ESTOP, which makes weld_orbit_run abort (it needs "
      "MANUAL)", base.state()["mode"] == "ESTOP")
code, _ = base.command({"cmd": "set_mode", "mode": "MANUAL"})
check("MANUAL cannot be re-entered while it is latched", code == 409)
base.command({"cmd": "clear_estop"})
check("clearing it returns to IDLE, not to driving", base.mode == "IDLE")

# ==========================================================================
print("\n== 5. the final stop comes AFTER the loop has stopped ==")
clk, br, base = rig()
t = threading.Thread(target=base.run, daemon=True)
br.loop_alive = t.is_alive
t.start()
ok = base.shutdown(t)
check("shutdown joins the control loop, then writes the confirmed stop",
      ok and br.stopped_after_loop is True)

# ==========================================================================
print("\n== 6. the HTTP surface weld_orbit_run uses ==")
clk, br, base = rig()
srv = WB.ThreadingHTTPServer(("127.0.0.1", 0), WB.make_handler(base))
port = srv.server_address[1]
th = threading.Thread(target=srv.serve_forever, daemon=True)
th.start()


def post(body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/cmd", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
    st = json.loads(r.read().decode())
check("GET /api/state carries pose, vel, mode and safety in the node's shape",
      all(k in st for k in ("pose", "vel", "mode", "safety", "t"))
      and set(st["pose"]) == {"x", "y", "yaw"} and set(st["vel"]) == {"v", "w"})
check("... and says it is wheel odometry, with its own pose age, so "
      "weld_orbit_run adapts", st.get("odometry") == "wheels"
      and st.get("pose_age_s", 1.0) < 0.1)
check("POST set_mode MANUAL, then drive: 200 and 200",
      post({"cmd": "set_mode", "mode": "MANUAL"}) == 200
      and post({"cmd": "drive", "v": 0.05, "w": 0.0}) == 200)
check("bad JSON is refused with 400", post(None, raw=b"{nope") == 400)
with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
    page = r.read().decode()
check("the page at / has the STOP button", 'id="stop"' in page)
srv.shutdown()
srv.server_close()

print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed")
if fails:
    print("FAILED:")
    for f_ in fails:
        print(f"  {f_}")
sys.exit(1 if fails else 0)
