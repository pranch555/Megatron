#!/usr/bin/env python3
"""What the app's home screen is told, and that it is true.

WHY THIS EXISTS (2026-11-04). The home screen's whole job is to answer "is it on?",
so a wrong answer is worse than none: it sends someone to debug a part that is fine,
or to drive with one that is not. Three lies were found while writing amr_status.py,
each on the first real run, and each is pinned below: a simulated battery reported
as the robot's, an unchecked gimbal reported as absent, and a kernel file that took
the whole prober down.

IT IS TESTED IN BOTH DIRECTIONS (CLAUDE.md 16.12): a part that is up must read up,
or people learn to ignore the screen, and one that is down must not.
"""
from __future__ import annotations

import builtins
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import amr_status as A                                         # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail and not ok:
        print(f"         {detail}")


def live(**snap) -> Dict[str, Any]:
    """A console that answered just now."""
    base = {"mode": "IDLE", "safety": {"state": "ok", "reasons": []}, "lidar": False,
            "vel": {"v": 0.0, "w": 0.0, "src": "encoder"}, "battery_mv": 12300}
    base.update(snap)
    return {"stream": "live", "snap": base, "age_s": 0.1, "mv": 12300, "mv_age_s": 0.1}


DOWN = {"stream": "down", "snap": None, "age_s": None, "mv": None, "mv_age_s": None}
NODE = {"node": ["/mnt/ssd/tank_venv/bin/python", "control_node_v3.py", "--no-lidar"]}
NODE_DRY = {"node": ["python3", "control_node_v3.py", "--no-lidar", "--dry-run"]}
SIM = {"sim": ["python3", "sim_server.py"]}
BOARD_OK = {"state": "ok", "mv": 12291, "left": 4069, "right": 3896}


def state_of(row):
    return row["state"]


# -- what is running ---------------------------------------------------------

def test_classify():
    print("\n1. which process is which")
    check("a python script counts by its script",
          A.classify(["/mnt/ssd/tank_venv/bin/python", "control_node_v3.py", "--drive"]) == "node")
    check("through a path, and past python's own flags",
          A.classify(["python3", "-u", "/mnt/ssd/Megatron/twin_server.py"]) == "twin")
    check("a native program counts by its name",
          A.classify(["/mnt/ssd/tank_ros_ws/install/fast_lio/lib/fast_lio/fastlio_mapping",
                      "--ros-args"]) == "fastlio")
    # CLAUDE.md 34: run_tank.sh's own `pgrep -f` matches any shell that mentions the name.
    check("a shell that merely mentions the name does not count",
          A.classify(["bash", "-c", "grep control_node_v3.py x; fastlio_mapping"]) is None)
    check("an editor open on the file does not count",
          A.classify(["vim", "control_node_v3.py"]) is None)
    check("python running something else does not count",
          A.classify(["python3", "other.py", "control_node_v3.py"]) is None)
    check("nothing is nothing", A.classify([]) is None)
    check("a Mac's framework python counts too",
          A.classify(["/Library/Frameworks/Python.framework/Resources/Python", "sim_server.py"]) == "sim")


def _fake_proc(root, procs):
    os.makedirs(os.path.join(root, "self"), exist_ok=True)
    for pid, (argv, fds) in procs.items():
        d = os.path.join(root, str(pid), "fd")
        os.makedirs(d)
        with open(os.path.join(root, str(pid), "cmdline"), "wb") as fh:
            fh.write(b"\0".join(a.encode() for a in argv) + b"\0")
        for i, target in enumerate(fds):
            os.symlink(target, os.path.join(d, str(i)))


def test_files():
    print("\n2. reading /proc and /sys")
    with tempfile.TemporaryDirectory() as t:
        _fake_proc(t, {100: (["python3", "control_node_v3.py"], []),
                       200: (["bash", "-c", "control_node_v3.py"], [])})
        got = A.read_procs(t)
        check("finds the node and not the shell", set(got) == {"node"}, str(got))
    check("no /proc says None, not 'nothing is running'",
          A.read_procs("/definitely/not/here") is None)

    with tempfile.TemporaryDirectory() as t:
        os.makedirs(os.path.join(t, "eth0", "statistics"))
        with open(os.path.join(t, "eth0", "carrier"), "w") as fh:
            fh.write("1\n")
        with open(os.path.join(t, "eth0", "statistics", "rx_bytes"), "w") as fh:
            fh.write("12345\n")
        check("a cable reads True", A.read_link("eth0", t) is True)
        with open(os.path.join(t, "eth0", "carrier"), "w") as fh:
            fh.write("0\n")
        check("no cable reads False", A.read_link("eth0", t) is False)
        check("no such port reads None, not False", A.read_link("nope", t) is None)
        check("the byte counter reads", A.read_rx_bytes("eth0", t) == 12345)

    with tempfile.TemporaryDirectory() as t:
        os.makedirs(os.path.join(t, "2-1"))
        with open(os.path.join(t, "2-1", "idVendor"), "w") as fh:
            fh.write("8086\n")
        with open(os.path.join(t, "2-1", "idProduct"), "w") as fh:
            fh.write("0b5c\n")
        check("a D455 on USB is seen", A.read_usb_camera(t) is True)
        with open(os.path.join(t, "2-1", "idProduct"), "w") as fh:
            fh.write("1234\n")
        check("another Intel device is not a camera", A.read_usb_camera(t) is False)
    check("no USB tree says None", A.read_usb_camera("/definitely/not/here") is None)

    with tempfile.TemporaryDirectory() as t:
        for n in ("ttyUSB0", "ttyAMA0", "tty1"):
            open(os.path.join(t, n), "w").close()
        check("the Jetson's own UART is not a plugged-in adapter",
              A.read_serial_ports(t) == [os.path.join(t, "ttyUSB0")])

    # Found on the Jetson: a thermal zone answers a read with EAGAIN, which reaches a
    # text-mode file as a TypeError inside the decoder and killed the whole probe.
    with tempfile.TemporaryDirectory() as t:
        for z, value in (("thermal_zone0", "48000\n"), ("thermal_zone1", "BAD")):
            os.makedirs(os.path.join(t, z))
            with open(os.path.join(t, z, "temp"), "w") as fh:
                fh.write(value)
        real_open = builtins.open

        def touchy(path, *a, **k):
            if "thermal_zone1" in str(path):
                raise TypeError("can't concat NoneType to bytes")
            return real_open(path, *a, **k)

        builtins.open = touchy
        try:
            m = A.read_machine(thermal_dir=t)
        finally:
            builtins.open = real_open
        check("a kernel file that answers None costs that reading, not the probe",
              m["temp_c"] == 48.0, str(m))


# -- the I2C rule ------------------------------------------------------------

class FakeBus:
    """A motor board that fails the test if anything writes to it."""

    def __init__(self, fail=None):
        self.fail, self.closed, self.reads, self.wrote = fail, False, [], []

    def read_i2c_block_data(self, address, reg, length):
        if self.fail:
            raise self.fail
        self.reads.append(reg)
        if reg == 0x00:
            return [0x03, 0x30]                  # 12291 mV, little endian
        out = []
        for v in (3896, 4069, 0, 0):
            out += list(int(v).to_bytes(4, "little", signed=True))
        return out[:length]

    def write_i2c_block_data(self, address, reg, data):
        self.wrote.append(reg)

    def close(self):
        self.closed = True


def test_i2c_rule():
    print("\n3. the motor board: read only, and never while anything else has the bus")
    cfg = os.path.join(HERE, "tank_hw_config.json")
    bus = FakeBus()
    with tempfile.TemporaryDirectory() as t:
        _fake_proc(t, {100: (["python3", "bench.py"], [])})
        got = A.read_board(cfg, t, lambda n: bus)
    check("reads the battery and the encoders",
          got.get("state") == "ok" and got.get("mv") == 12291, str(got))
    # tank_hw_config.json: right = ch0, left = ch1 (CLAUDE.md 11.2).
    check("left and right come from the channel map",
          got.get("right") == 3896 and got.get("left") == 4069, str(got))
    check("NOTHING was written to the board", bus.wrote == [], str(bus.wrote))
    check("only the battery and encoder registers were read",
          set(bus.reads) == {0x00, 0x3C}, str(bus.reads))
    check("the bus is closed again", bus.closed)

    untouched = FakeBus()
    with tempfile.TemporaryDirectory() as t:
        _fake_proc(t, {100: (["python3", "tools/mid360/delay_test.py"], ["/dev/i2c-7"])})
        got = A.read_board(cfg, t, lambda n: untouched)
    check("another program holding the bus means it is left alone",
          got == {"state": "busy", "by": ["delay_test.py"]}, str(got))
    check("the bus was not even opened", untouched.reads == [] and not untouched.closed)

    with tempfile.TemporaryDirectory() as t:
        _fake_proc(t, {100: (["python3", "other.py"], ["/dev/i2c-1"])})
        got = A.read_board(cfg, t, lambda n: FakeBus())
    check("a different bus being in use does not count", got.get("state") == "ok", str(got))

    with tempfile.TemporaryDirectory() as t:
        _fake_proc(t, {})
        got = A.read_board(cfg, t, lambda n: FakeBus(OSError(121, "Remote I/O error")))
        check("a board that does not answer is absent", got.get("state") == "absent", str(got))
        none = FakeBus(OSError(121, "x"))
        A.read_board(cfg, t, lambda n: none)
        check("and the bus is still closed", none.closed)

        def no_driver(n):
            raise RuntimeError("smbus2 is required\n  sudo apt install\n  more advice")

        got = A.read_board(cfg, t, no_driver)
        check("no I2C on this computer is unavailable, not absent",
              got.get("state") == "unavailable", str(got))
        check("and the install advice does not reach a phone",
              "apt" not in got.get("why", ""), str(got))


# -- the rows ----------------------------------------------------------------

def test_lidar():
    print("\n4. the LiDAR")
    on = {"lidar_link": True, "lidar_rx_bps": 2_995_798.0, "procs": {}}
    r = A.lidar_row(on, DOWN)
    check("streaming with nothing else running is ON (the case the console cannot see)",
          r["state"] == A.ON and "3.0 MB/s" in r["detail"], str(r))
    check("no cable is off", state_of(A.lidar_row({"lidar_link": False}, DOWN)) == A.OFF)
    check("no such port is unknown, never off",
          state_of(A.lidar_row({"lidar_link": None}, DOWN)) == A.UNKNOWN)
    check("nothing checked yet is unknown", state_of(A.lidar_row({}, DOWN)) == A.UNKNOWN)
    quiet = {"lidar_link": True, "lidar_rx_bps": 20_000.0, "lidar_ping": True}
    check("answers but sends no points wants a look", state_of(A.lidar_row(quiet, DOWN)) == A.WARN)
    dead = {"lidar_link": True, "lidar_rx_bps": 0.0, "lidar_ping": False}
    check("a cable and no answer is a fault", state_of(A.lidar_row(dead, DOWN)) == A.FAULT)
    edge = dict(on, lidar_rx_bps=float(A.LIDAR_STREAM_MIN_BPS))
    check("the streaming line is inclusive", state_of(A.lidar_row(edge, DOWN)) == A.ON)

    run = dict(on, procs=NODE)
    r = A.lidar_row(run, live(lidar=False))
    # THE reason this is not read from the console: it says lidar false here.
    check("a run with --no-lidar leaves the sensor ON and says it is unused",
          r["state"] == A.ON and "not using it" in r["detail"], str(r))
    r = A.lidar_row(run, live(lidar=True, safety={"state": "watchdog_scan", "reasons": []}))
    check("a run that wants it and gets no scans is a fault", r["state"] == A.FAULT, str(r))


def test_encoders():
    print("\n5. the encoders")
    run = {"procs": NODE, "board": {"state": "busy", "by": ["AMR software"]}}
    r = A.encoders_row(run, live(vel={"v": 0, "w": 0, "src": "encoder"}))
    check("the node reading them, parked", r["state"] == A.ON and "not moving" in r["detail"], str(r))
    r = A.encoders_row(run, live(vel={"v": 0.21, "w": 0, "src": "encoder"}))
    check("the node reading them, moving", r["state"] == A.ON and "+0.21" in r["detail"], str(r))
    r = A.encoders_row(run, live(vel={"v": 0.2, "w": 0, "src": "model"}))
    check("the node guessing from its own command is NOT online (CLAUDE.md 17.3)",
          r["state"] == A.WARN, str(r))
    r = A.encoders_row({"procs": {}, "board": BOARD_OK}, DOWN)
    check("no software: nonzero totals prove the wires",
          r["state"] == A.ON and "counted" in r["detail"], str(r))
    r = A.encoders_row({"procs": {}, "board": dict(BOARD_OK, left=0)}, DOWN)
    check("a total of zero proves nothing, and says so",
          r["state"] == A.ON and "not proven" in r["detail"], str(r))
    r = A.encoders_row({"board": {"state": "absent", "why": "x"}}, DOWN)
    check("no board means no encoders", r["state"] == A.OFF, str(r))
    r = A.encoders_row({"board": {"state": "busy", "by": ["delay_test.py"]}}, DOWN)
    check("a busy bus is unknown, and names who has it",
          r["state"] == A.UNKNOWN and "delay_test.py" in r["detail"], str(r))
    check("not checked yet is unknown", state_of(A.encoders_row({}, DOWN)) == A.UNKNOWN)


def test_simulator_is_not_hardware():
    print("\n6. a simulated AMR is never reported as the robot's hardware")
    con = live(battery_mv=11800, vel={"v": 0.2, "w": 0, "src": "encoder"})
    con["mv"] = 11800
    for label, procs in (("sim_server seen", SIM), ("no /proc at all", None),
                         ("nothing seen", {})):
        f = {"procs": procs, "board": {"state": "unavailable", "why": "no bus"}}
        rows = {r["id"]: r for r in A.build_rows(f, con)}
        # The bug: this read "Battery 11.80 V" on a Mac running sim_server.py.
        check(f"{label}: the battery is not the simulator's",
              rows["battery"]["state"] == A.UNKNOWN, str(rows["battery"]))
        check(f"{label}: nor the encoders", rows["encoders"]["state"] == A.UNKNOWN,
              str(rows["encoders"]))
        check(f"{label}: nor the board", rows["board"]["state"] == A.UNKNOWN, str(rows["board"]))
    r = A.node_row({"procs": SIM}, con)
    check("and the simulator says what it is", r["state"] == A.WARN and "SIMULATOR" in r["detail"], str(r))
    # The other direction: the real node's report must be used.
    r = A.battery_row({"procs": NODE}, con)
    check("the real node's battery IS used", r["state"] == A.ON and "11.80" in r["detail"], str(r))


def test_silence():
    print("\n7. silence from the console is not working")
    just = dict(live(), age_s=A.CONSOLE_STALE_S)
    late = dict(live(), age_s=A.CONSOLE_STALE_S + 0.01)
    check("on the line it is live", A.console_live(just))
    check("past the line it is not", not A.console_live(late))
    r = A.node_row({"procs": NODE}, dict(late, age_s=30.0))
    check("a node that stopped publishing is a FAULT, not a stale green",
          r["state"] == A.FAULT and "stopped publishing" in r["detail"], str(r))
    r = A.node_row({"procs": NODE}, DOWN)
    check("a node with no console yet is starting up", r["state"] == A.WARN, str(r))
    r = A.node_row({"procs": {}}, DOWN)
    check("no node at all is plainly off, and says how to start it",
          r["state"] == A.OFF and "run_tank.sh" in r["detail"], str(r))
    r = A.node_row({"procs": NODE}, {"stream": "locked", "snap": None})
    check("a locked console says so", r["state"] == A.WARN and "token" in r["detail"], str(r))
    r = A.safety_row({"procs": NODE}, DOWN)
    check("safety is not claimed with no console", r["state"] == A.OFF, str(r))


def test_board_and_battery():
    print("\n8. the motor board and the battery")
    armed = {"procs": NODE, "board": {"state": "busy", "by": ["AMR software"]}}
    r = A.board_row(armed, live())
    check("armed says ARMED", r["state"] == A.ON and "ARMED" in r["detail"], str(r))
    r = A.board_row(dict(armed, procs=NODE_DRY), live())
    check("a dry run says disabled", r["state"] == A.ON and "disabled" in r["detail"], str(r))

    blip = dict(live(), mv_age_s=A.BATTERY_HOLD_S)
    check("one lost reading is not a dead board (the harness glitches, 16.4)",
          state_of(A.board_row(armed, blip)) == A.ON)
    gone = dict(live(), mv_age_s=A.BATTERY_HOLD_S + 0.01)
    check("readings gone for longer is a fault while the node is using it",
          state_of(A.board_row(armed, gone)) == A.FAULT)

    r = A.board_row({"procs": {}, "board": BOARD_OK}, DOWN)
    check("no software, board answers", r["state"] == A.ON, str(r))
    r = A.board_row({"procs": {}, "board": {"state": "absent", "why": "x"}}, DOWN)
    check("no software, no board is off, not a fault", r["state"] == A.OFF, str(r))
    r = A.board_row({"procs": {}, "board": {"state": "busy", "by": ["delay_test.py"]}}, DOWN)
    check("a bench script using it means it is there", r["state"] == A.ON, str(r))

    # Against motor_bridge's own thresholds, derived from 3S (10.50 low, 9.90 critical).
    # 9.89 and not 9.90: 3 * 3.30 is 9.899999999999999 in floats, so exactly 9.90 reads
    # low. Under a millivolt of difference, recorded in CLAUDE.md 42 and left alone.
    for mv, want in ((12291, A.ON), (10500, A.ON), (10400, A.WARN), (9890, A.FAULT), (13500, A.WARN)):
        r = A.battery_row({"procs": {}, "board": dict(BOARD_OK, mv=mv)}, DOWN)
        check(f"{mv / 1000:.2f} V reads {want}", r["state"] == want, str(r))
    r = A.battery_row({"procs": {}, "board": {"state": "absent", "why": "x"}}, DOWN)
    check("no reading is unknown, never a flat battery", r["state"] == A.UNKNOWN, str(r))


def test_gimbal_camera():
    print("\n9. the gimbal and the camera")
    g = {"ok": True, "pan": 12.4, "tilt": 3.1}
    r = A.gimbal_row({"procs": NODE}, live(gimbal=g))
    check("the node's gimbal reporting a position", r["state"] == A.ON and "12" in r["detail"], str(r))
    r = A.gimbal_row({"procs": NODE}, live(gimbal={"ok": False, "pan": None}))
    check("the node's gimbal with no position is a fault", r["state"] == A.FAULT, str(r))
    r = A.gimbal_row({"gimbal_net": True, "serial": []}, DOWN)
    check("its server on the Pi answering", r["state"] == A.ON and "Pi" in r["detail"], str(r))
    r = A.gimbal_row({"gimbal_net": False, "serial": []}, DOWN)
    check("today's AMR: not connected", r["state"] == A.OFF, str(r))
    r = A.gimbal_row({"gimbal_net": False, "serial": ["/dev/ttyUSB0"]}, DOWN)
    check("an unknown adapter is not called the gimbal", r["state"] == A.UNKNOWN, str(r))
    # Found reading this back: {} read "Not connected" before anything had been checked.
    r = A.gimbal_row({}, DOWN)
    check("not checked yet is unknown, not absent", r["state"] == A.UNKNOWN, str(r))

    r = A.camera_row({"procs": NODE}, live(camera={"frames": 40, "quiet_s": 0.1}))
    check("frames arriving", r["state"] == A.ON, str(r))
    r = A.camera_row({"procs": NODE}, live(camera={"frames": 40, "quiet_s": 9.0}))
    check("frames stopped is a fault", r["state"] == A.FAULT, str(r))
    check("on USB", state_of(A.camera_row({"usb_camera": True}, DOWN)) == A.ON)
    check("not on USB", state_of(A.camera_row({"usb_camera": False}, DOWN)) == A.OFF)
    check("USB unreadable", state_of(A.camera_row({"usb_camera": None}, DOWN)) == A.UNKNOWN)


def test_stale_probe():
    print("\n10. a stuck prober cannot leave old answers on screen")
    p = A.Prober()
    check("nothing yet means no facts", p.read() == {})
    p.facts = {"lidar_link": True, "lidar_rx_bps": 3e6}
    p.t_done = time.monotonic()
    check("fresh facts are served", p.read() == p.facts)
    p.t_done = time.monotonic() - A.PROBE_STALE_S - 1
    check("old facts are not", p.read() == {})
    rows = {r["id"]: r for r in A.build_rows({}, DOWN)}
    bad = [k for k in ("lidar", "encoders", "board", "battery", "gimbal", "camera")
           if rows[k]["state"] != A.UNKNOWN]
    check("with no facts every hardware row is unknown", not bad, str(bad))
    states = {r["state"] for r in A.build_rows({}, DOWN)}
    check("every state sent is one the app knows",
          states <= {A.ON, A.OFF, A.WARN, A.FAULT, A.UNKNOWN}, str(states))


def test_battery_plugged_in():
    print("\n10b. a battery plugged in while the app looks shows within seconds")
    # Pranav, 2026-11-09: "When i have the encoder connected to the battery it does not
    # update on the app." The board used to be read with the 10 s checks, so a pack
    # connected with the app open could stay "Offline" for up to 10 s. Now BOARD_S.
    check("the board is read more often than the slow checks", A.BOARD_S < A.RARE_S,
          f"BOARD_S {A.BOARD_S}, RARE_S {A.RARE_S}")
    plugged = {"at": None, "reads": 0}
    real_board, real_procs = A.read_board, A.read_procs

    def board(*a, **k):
        plugged["reads"] += 1
        if plugged["at"] is None:
            return {"state": "absent", "why": "[Errno 121] Remote I/O error"}
        return {"state": "ok", "mv": 12260, "left": 0, "right": 1}

    A.read_board, A.read_procs = board, (lambda *a, **k: {})
    demand = A.Demand(window_s=2.0)
    p = A.Prober(iface="definitely-none", demand=demand, twin_url="http://127.0.0.1:1",
                 console_url="http://127.0.0.1:1", gimbal_host="127.0.0.1", gimbal_port=1)
    try:
        p.start()
        demand.touch()
        p.wait_fresh(1.0)

        def battery_state():
            demand.touch()                   # the app asking once a second
            rows = {r["id"]: r for r in A.build_rows(p.read(), DOWN)}
            return rows["battery"]["state"], rows["board"]["state"]

        check("before the first look, the camera says not checked, never 'cannot read'",
              A.camera_row({}, DOWN)["detail"] == "Not checked yet."
              and A.camera_row({"usb_camera": None}, DOWN)["detail"].startswith("Cannot"),
              A.camera_row({}, DOWN)["detail"])
        check("unplugged first: the board reads off",
              _wait(lambda: battery_state()[1] == A.OFF, 3.0), str(battery_state()))
        time.sleep(0.3)
        plugged["at"] = time.monotonic()
        seen = _wait(lambda: battery_state() == (A.ON, A.ON), A.BOARD_S + 1.5)
        took = time.monotonic() - plugged["at"]
        check(f"plugged in: battery and board green within {A.BOARD_S + 1.5:.1f} s",
              seen, f"after {took:.1f} s: {battery_state()}")
    finally:
        p.stop()
        A.read_board, A.read_procs = real_board, real_procs


class FakeProber:
    def __init__(self, facts):
        self.facts = facts

    def read(self):
        return self.facts

    def wait_fresh(self, seconds):
        pass


class FakeConsole:
    def read(self):
        return DOWN

    def wait_settled(self, seconds):
        pass


def _fetch(url, method="GET"):
    req = urllib.request.Request(url, method=method, data=b"{}" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_http():
    print("\n11. over real HTTP")
    facts = {"lidar_link": True, "lidar_rx_bps": 3e6, "procs": {}, "twin_up": True,
             "console_port_open": False, "board": BOARD_OK, "gimbal_net": False, "serial": []}
    srv = A.make_server(host="127.0.0.1", port=0, prober=FakeProber(facts), console=FakeConsole())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        code, headers, body = _fetch(f"http://127.0.0.1:{port}/api/status")
        s = json.loads(body)
        check("answers", code == 200)
        check("the shape the app decodes",
              {"v", "t", "host", "rows", "links", "simulated"} <= set(s), str(sorted(s)))
        check("every row has its five fields",
              all(set(r) == {"id", "name", "group", "state", "detail"} for r in s["rows"]))
        ids = [r["id"] for r in s["rows"]]
        check("the parts asked about are all there",
              {"lidar", "encoders", "gimbal"} <= set(ids), str(ids))
        check("ids are unique", len(ids) == len(set(ids)))
        check("the links say what can be opened",
              s["links"]["twin"]["up"] is True and s["links"]["map"]["up"] is False, str(s["links"]))
        check("it is never cached", headers.get("Cache-Control") == "no-store")
        check("only /api/run takes a POST",
              _fetch(f"http://127.0.0.1:{port}/api/status", "POST")[0] == 405)
        check("with no control given, /api/run refuses",
              _post(port, {"action": "start"})[0] == 403)
        check("and a server with no control says so", s["run"]["control"] is False)
        check("nothing else is served", _fetch(f"http://127.0.0.1:{port}/api/cmd")[0] == 404)
    finally:
        srv.shutdown()
        srv.server_close()


def test_real_console():
    print("\n12. following a real console's read-only stream")
    from tank_api import CommandQueue, SnapshotBuffer
    from webserver import TankServer
    snaps = SnapshotBuffer()
    snaps.publish({"type": "state", "t": 1.0, "mode": "AUTO", "battery_mv": 12100,
                   "safety": {"state": "ok", "reasons": []},
                   "vel": {"v": 0.1, "w": 0.0, "src": "encoder"}})
    queue = CommandQueue()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    con = TankServer(snaps, queue, host="127.0.0.1", port=port).start()
    demand = A.Demand(window_s=60.0)
    demand.touch()
    watch = A.ConsoleWatch(f"http://127.0.0.1:{port}", demand=demand).start()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and watch.read()["stream"] != "live":
            time.sleep(0.05)
        got = watch.read()
        check("the stream goes live", got["stream"] == "live", str(got["stream"]))
        _wait(lambda: (watch.read()["snap"] or {}).get("mode") == "AUTO", 2.0)
        got = watch.read()
        check("the snapshot arrives", (got["snap"] or {}).get("mode") == "AUTO")
        check("the battery is held from it", got["mv"] == 12100)
        check("it counts as live", A.console_live(got))
        check("this connection sent the robot no command", queue.drain() == [])
    finally:
        con.stop()
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and watch.read()["stream"] == "live":
        time.sleep(0.1)
    got = watch.read()
    check("a console that stops is noticed", got["stream"] != "live", str(got["stream"]))
    check("and no longer counts as live", not A.console_live(got))
    watch.stop()


# -- start and stop ----------------------------------------------------------

def _post(port, body, ctype="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/run", data=data, method="POST")
    if ctype:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class FakeRun:
    """A stand-in for run_tank.sh and the node, recording what it receives. A real
    process, because what matters here is signals, and those cannot be faked."""

    SCRIPT = """#!/usr/bin/env python3
import json, os, signal, sys, time
out = os.environ["FAKE_OUT"]
def note(event):
    with open(out, "a") as fh:
        fh.write(event + "\\n")
note("argv " + json.dumps(sys.argv[1:]))
note("sigint-ignored " + str(signal.getsignal(signal.SIGINT) == signal.SIG_IGN))
note("nice " + str(os.nice(0)))
mode = os.environ.get("FAKE_MODE", "run")
if mode == "fail":
    print("\\x1b[31mFAILED: the motor board did not answer\\x1b[0m", flush=True)
    sys.exit(1)
if mode == "stubborn":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, lambda *a: note("SIGTERM"))
try:
    while True:
        time.sleep(0.05)
except KeyboardInterrupt:
    note("SIGINT")
"""

    def __init__(self, root, mode="run", users=()):
        self.root, self.users = root, list(users)
        self.script = os.path.join(root, "run_tank.sh")
        self.out = os.path.join(root, "out.txt")
        with open(self.script, "w") as fh:
            fh.write(self.SCRIPT)
        os.chmod(self.script, 0o755)
        os.environ["FAKE_OUT"], os.environ["FAKE_MODE"] = self.out, mode
        self.node_pid = None
        self.ctl = A.RunControl(script=self.script, log_dir=os.path.join(root, "logs"),
                                scan=self.scan, bus_users=lambda: self.users)

    def scan(self):
        proc = self.ctl.proc
        if self.node_pid:
            return {"node": (self.node_pid, ["python3", "control_node_v3.py"])}
        if proc is not None and proc.poll() is None:
            return {"node": (proc.pid, ["python3", "control_node_v3.py"])}
        return {}

    def events(self):
        try:
            with open(self.out) as fh:
                return fh.read().splitlines()
        except OSError:
            return []

    def wait_for(self, text, seconds=5.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if any(text in e for e in self.events()):
                return True
            time.sleep(0.02)
        return False


def _wait(fn, seconds=6.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(0.02)
    return False


def test_run_control():
    print("\n13. start and stop")
    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t)
        ok, why = f.ctl.start(drive=False)
        check("start runs it", ok and f.wait_for("argv"), why)
        check("with no flags, so the motors stay disabled", "argv []" in f.events(), str(f.events()))
        ok, why = f.ctl.start(drive=False)
        check("a second start is refused", not ok, why)
        ok, why = f.ctl.stop()
        check("stop acts", ok, why)
        check("stop is Ctrl-C", f.wait_for("SIGINT"), str(f.events()))
        check("and it is the ONLY signal sent (CLAUDE.md 40.3)", not any("SIGTERM" in e for e in f.events()),
              str(f.events()))
        check("it finishes, not left stopping", _wait(lambda: f.ctl.op is None), str(f.ctl.op))
        ok, why = f.ctl.stop()
        check("stopping nothing says so", not ok and "Nothing" in why, why)

    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t)
        ok, why = f.ctl.start(drive=True)
        check("armed is exactly one added flag", ok and f.wait_for('argv ["--drive"]'), str(f.events()))
        check("a stoppable child, whatever launched this", "sigint-ignored False" in f.events(), str(f.events()))
        check("at normal priority, not this service's", f"nice {os.nice(0)}" in f.events(), str(f.events()))
        f.ctl.stop()
        f.wait_for("SIGINT")

    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t, mode="fail")
        ok, why = f.ctl.start(drive=True)
        check("a launcher that refuses is started", ok, why)
        check("and is noticed", _wait(lambda: f.ctl.op is None), str(f.ctl.op))
        got = f.ctl.read({"procs": {}}, DOWN)
        check("its own FAILED line reaches the app, without colour codes",
              got["message"] == "FAILED: the motor board did not answer", str(got))
        check("and the state is not running", got["state"] == "stopped", str(got))

    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t, mode="stubborn")
        f.ctl.STOP_WAIT_S = 0.5
        f.ctl.start(drive=False)
        f.wait_for("sigint-ignored")
        time.sleep(0.1)
        ok, _ = f.ctl.stop()
        check("a node that ignores Ctrl-C", ok)
        check("is waited for, then reported", _wait(lambda: f.ctl.op is None), str(f.ctl.op))
        got = f.ctl.read({"procs": {"node": ["python3", "control_node_v3.py"]}}, DOWN)
        check("and the app is told to cut motor power", "Cut motor power" in (got["message"] or ""), str(got))
        check("with nothing stronger sent", not any("SIGTERM" in e for e in f.events()), str(f.events()))
        proc = f.ctl.proc
        if proc is not None:
            proc.kill()
            proc.wait()

    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t, users=["delay_test.py"])
        ok, why = f.ctl.start(drive=True)
        check("a bench script on the board's bus blocks a start", not ok and "delay_test.py" in why, why)
        check("and nothing was launched", f.events() == [], str(f.events()))

    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t)
        f.node_pid = 1
        ok, why = f.ctl.start(drive=False)
        check("something already running blocks a start", not ok and "already" in why, why)
        f.node_pid = None

    ctl = A.RunControl(script="/definitely/not/here/run_tank.sh", scan=lambda: {}, bus_users=lambda: [])
    ok, why = ctl.start(drive=False)
    check("no script says so", not ok and "no run_tank.sh" in why, why)
    ctl = A.RunControl(scan=lambda: None, bus_users=lambda: [])
    ok, why = ctl.start(drive=False)
    check("not being able to see what runs refuses, and does not guess", not ok, why)

    read = A.RunControl(scan=lambda: {}, bus_users=lambda: []).read
    check("stopped", read({"procs": {}}, DOWN)["state"] == "stopped")
    got = read({"procs": NODE}, live())
    check("running and armed", got["state"] == "running" and got["armed"] is True, str(got))
    got = read({"procs": NODE_DRY}, live())
    check("running with the motors disabled", got["state"] == "running" and got["armed"] is False, str(got))
    got = read({"procs": SIM}, live())
    check("the simulator is running but never armed", got["state"] == "running" and got["armed"] is None, str(got))
    got = read({"procs": None}, DOWN)
    check("processes unreadable: unknown, and no buttons", got["state"] == "unknown" and not got["control"], str(got))
    got = A.RunControl(enabled=False, scan=lambda: {}, bus_users=lambda: []).read({"procs": {}}, DOWN)
    check("--no-control means no buttons", got["control"] is False, str(got))


def test_run_http():
    print("\n14. start and stop over real HTTP")
    with tempfile.TemporaryDirectory() as t:
        f = FakeRun(t)
        srv = A.make_server(host="127.0.0.1", port=0, prober=FakeProber({"procs": {}}),
                            console=FakeConsole(), run=f.ctl)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            start = {"action": "start"}
            check("a plain-text POST is refused, so a web page cannot send it",
                  _post(port, start, ctype="text/plain")[0] == 415)
            check("no content type is refused too", _post(port, start, ctype=None)[0] == 415)
            check("broken JSON is refused", _post(port, b"{not json")[0] == 400)
            check("a body that is not an object is refused", _post(port, [1, 2])[0] == 400)
            check("an unknown action is refused", _post(port, {"action": "reboot"})[0] == 400)
            check("a body too large is refused", _post(port, b" " * 5000)[0] == 400)
            check("after all of those, nothing has run", f.events() == [], str(f.events()))
            # Anything but a literal true must not arm, and nothing else reaches the command line.
            code, body = _post(port, {"action": "start", "drive": "true",
                                      "args": ["--restart", "; echo injected"]})
            check("the right request starts it", code == 202, str(body))
            check("a string 'true' does not arm, and extra fields go nowhere",
                  f.wait_for("argv []"), str(f.events()))
            code, body = _post(port, start)
            check("starting twice is a conflict, with a reason", code == 409 and body["reason"], str(body))
            code, _ = _post(port, {"action": "stop"})
            check("stop over HTTP", code == 202 and f.wait_for("SIGINT"), str(f.events()))
            _wait(lambda: f.ctl.op is None)
            code, body = _post(port, {"action": "start", "drive": True})
            check("only a literal true arms", code == 202 and f.wait_for('argv ["--drive"]'), str(f.events()))
            _post(port, {"action": "stop"})
            f.wait_for("SIGINT")
        finally:
            srv.shutdown()
            srv.server_close()
    unit = _read("tools", "amr-status.service")
    check("the service cannot SIGTERM the AMR software on a restart",
          re.search(r"^KillMode=process$", unit, re.M) is not None)
    # All of these pass down to the control node, which this process starts.
    capped = re.findall(r"^(Nice|CPUQuota|CPUWeight|MemoryMax|MemoryHigh|IOWeight|CPUSchedulingPolicy)=", unit, re.M)
    check("the service caps nothing the control loop would inherit", not capped, str(capped))


# -- what it costs -----------------------------------------------------------

def test_light():
    print("\n15. it costs nothing when nobody is looking")
    # -S, as the service runs it, so that nothing here is credited to site's own imports.
    code = ("import sys, amr_status; "
            "print(','.join(m for m in ('http.server', 'http.client', 'urllib.request', 'email', 'ssl', "
            "'shutil', 'twin_server', 'motor_bridge', 'hashlib', 'subprocess', 'argparse', 'smbus2', 'typing') "
            "if m in sys.modules))")
    import subprocess
    out = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, cwd=HERE)
    check("nothing heavy is loaded at import, under -S as the service runs it",
          out.returncode == 0 and out.stdout.strip() == "", out.stdout.strip() or out.stderr[-200:])
    unit = _read("tools", "amr-status.service")
    check("the service runs from the compiled cache, with -S",
          '-S -c "import sys, amr_status' in unit and "py_compile" in unit)

    # The whole point: a Prober nobody asks does not look at anything.
    calls = {"procs": 0}
    real = A.read_procs

    def counting(*a, **k):
        calls["procs"] += 1
        return {}

    A.read_procs = counting
    demand = A.Demand(window_s=0.4)
    p = A.Prober(iface="definitely-none", demand=demand, twin_url="http://127.0.0.1:1",
                 console_url="http://127.0.0.1:1", gimbal_host="127.0.0.1", gimbal_port=1)
    try:
        p.start()
        time.sleep(0.5)
        check("asleep, no check runs at all", calls["procs"] == 0, str(calls))
        check("and it has told nobody anything", p.read() == {})
        check("the first request says it was asleep", demand.touch() is True)
        check("the next does not", demand.touch() is False)
        p.wait_fresh(1.0)
        check("a request wakes it", _wait(lambda: calls["procs"] > 0, 2.0), str(calls))
        check("and it has facts straight away", "procs" in p.read(), str(p.read()))
        if sys.platform == "linux":
            check("its thread runs at low priority",
                  os.getpriority(os.PRIO_PROCESS, p.native_id) == A.WORKER_NICE)
            check("and the process does not", os.nice(0) != A.WORKER_NICE)
        time.sleep(0.8)                # past the window
        seen = calls["procs"]
        time.sleep(1.2)
        check("once nobody is asking it stops again", calls["procs"] == seen, f"{seen} then {calls['procs']}")
    finally:
        p.stop()
        A.read_procs = real

    from tank_api import CommandQueue, SnapshotBuffer
    from webserver import TankServer
    snaps = SnapshotBuffer()
    snaps.publish({"type": "state", "t": 1.0, "mode": "IDLE"})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    con = TankServer(snaps, CommandQueue(), host="127.0.0.1", port=port).start()
    demand = A.Demand(window_s=0.5)
    watch = A.ConsoleWatch(f"http://127.0.0.1:{port}", demand=demand).start()
    try:
        time.sleep(0.4)
        check("asleep, the robot has no extra client to serve", con.n_clients == 0, str(con.n_clients))
        demand.touch()
        check("a request connects", _wait(lambda: watch.stream == "live", 3.0), str(watch.stream))
        check("as one client", _wait(lambda: con.n_clients == 1, 2.0), str(con.n_clients))
        check("and the state can be read", watch.read()["snap"]["mode"] == "IDLE")
        check("the hello that opens the stream is not taken for the state",
              (watch.read()["snap"] or {}).get("type") == "state")
        check("nobody asking closes it again", _wait(lambda: con.n_clients == 0, 4.0), str(con.n_clients))
        check("and says so", _wait(lambda: watch.stream == "idle", 2.0), str(watch.stream))
        check("and keeps nothing to mistake for now", watch.read()["snap"] is None)
    finally:
        watch.stop()
        con.stop()


def test_frames():
    print("\n15b. reading the console's frames in batches")
    def frame(payload, op=0x1, fin=True):
        n = len(payload)
        head = bytes((0x80 * fin | op,))
        if n < 126:
            head += bytes((n,))
        elif n < 65536:
            head += bytes((126,)) + n.to_bytes(2, "big")
        else:
            head += bytes((127,)) + n.to_bytes(8, "big")
        return head + payload
    f = A._next_frame
    check("nothing yet", f(bytearray()) is None and f(bytearray(b"\x81")) is None)
    check("a short frame", f(bytearray(frame(b"abc")))[:3] == (True, 0x1, b"abc"))
    check("a 16-bit length", f(bytearray(frame(b"x" * 300)))[2] == b"x" * 300)
    check("a 64-bit length", f(bytearray(frame(b"y" * 70000)))[2] == b"y" * 70000)
    part = bytearray(frame(b"x" * 300))[:50]
    check("half a frame waits for the rest", f(part) is None)
    two = bytearray(frame(b"one") + frame(b"two"))
    used = f(two)[3]
    del two[:used]
    check("the next frame follows the first", f(two)[2] == b"two")
    try:
        f(bytearray(frame(b"")[:1] + bytes((127,)) + (A.MAX_FRAME_BYTES + 1).to_bytes(8, "big")))
        check("an absurd size is refused", False)
    except ValueError:
        check("an absurd size is refused", True)


def test_listener():
    print("\n16. the listener, against what a network actually sends it")
    srv = A.make_server(host="127.0.0.1", port=0, prober=FakeProber({"procs": {}}), console=FakeConsole(),
                        run=None)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def raw(data, close_write=False):
        with socket.create_connection(("127.0.0.1", port), timeout=4) as c:
            c.sendall(data)
            if close_write:
                c.shutdown(socket.SHUT_WR)
            out = b""
            try:
                while True:
                    chunk = c.recv(4096)
                    if not chunk:
                        break
                    out += chunk
            except (socket.timeout, ConnectionResetError):
                pass                    # dropping a request with unread bytes shows up as a reset
            return out

    def ok_after():
        return _fetch(f"http://127.0.0.1:{port}/api/status")[0] == 200

    try:
        check("a connection that sends nothing and closes costs nothing",
              raw(b"", close_write=True) == b"" and ok_after())
        check("garbage is answered, and it keeps working",
              b" 400 " in raw(b"not http at all\r\n\r\n") and ok_after())
        check("headers that never end are dropped",
              raw(b"GET /api/status HTTP/1.1\r\nX: " + b"a" * 20000) == b"" and ok_after())
        started = time.monotonic()
        half = raw(b"GET /api/status HTTP/1.1\r\n")
        check("half a request is dropped, not waited on for ever",
              half == b"" and time.monotonic() - started < A.TinyServer.READ_S + 1.5 and ok_after())
        check("other methods are refused", b" 405 " in raw(b"DELETE /api/status HTTP/1.1\r\n\r\n"))
        check("a query string is ignored", b" 200 " in raw(b"GET /api/status?x=1 HTTP/1.1\r\n\r\n"))
        check("it says each answer is the last on the connection",
              _fetch(f"http://127.0.0.1:{port}/api/status")[1].get("Connection") == "close")
    finally:
        srv.shutdown()
        srv.server_close()
    t.join(2.0)
    check("it shuts down when told", not t.is_alive())


# -- what must agree with something else --------------------------------------

def _read(*parts):
    with open(os.path.join(HERE, *parts), "r", encoding="utf-8") as fh:
        return fh.read()


def _css_tokens(css):
    """(day, night) token dicts from theme.css's two root blocks."""
    def block(selector):
        m = re.search(re.escape(selector) + r"\s*\{(.*?)\n\}", css, re.S)
        return dict(re.findall(r"(--[\w-]+):\s*(#[0-9a-fA-F]{6})", m.group(1))) if m else {}
    day = block(":root")
    night = dict(day)
    night.update(block(':root[data-mode="night"]'))
    return day, night


def test_agreements():
    print("\n17. what is typed twice must agree")
    day, night = _css_tokens(_read("web", "theme", "theme.css"))
    swift = _read("ios", "Megatron", "Theme.swift")
    pairs = re.findall(r'pair\("(#[0-9a-f]{6})", "(#[0-9a-f]{6})"\)\s*//\s*(--[\w-]+)', swift)
    check("Theme.swift names its tokens", len(pairs) >= 10, str(len(pairs)))
    wrong = [(tok, d, n, day.get(tok), night.get(tok)) for d, n, tok in pairs
             if day.get(tok) != d or night.get(tok) != n]
    check("every colour in the app matches theme.css, day and night", not wrong, str(wrong))

    status = _read("ios", "Megatron", "Status.swift")
    ids = {fn({}, DOWN)["id"] for fn in A.ROWS}
    placeholder = set(re.findall(r'\("([a-z]+)", "[^"]+"\)', status)) | set(
        re.findall(r'StatusRow\(id: "([a-z]+)"', status))
    check("the app's placeholder rows are rows the Jetson sends",
          placeholder and placeholder <= ids, str(placeholder - ids))
    cases = set(re.search(r"case (on, off, warn, fault, unknown)", status).group(1).split(", "))
    check("the app knows every state", {A.ON, A.OFF, A.WARN, A.FAULT, A.UNKNOWN} == cases, str(cases))

    import safety
    check("the safety states match safety.py",
          (A.STATE_ESTOP, A.STATE_SCAN, A.STATE_ODOM, A.STATE_DIVERGED)
          == (safety.STATE_ESTOP, safety.STATE_WATCHDOG_SCAN,
              safety.STATE_WATCHDOG_ODOM, safety.STATE_DIVERGED))
    import gimbal_link
    check("the gimbal's port matches gimbal_link", A.GIMBAL_PORT == gimbal_link.DEFAULT_STATE_PORT)
    client = _read("ios", "Megatron", "JetsonClient.swift")
    check("the app asks the port this serves",
          f"statusPort = {A.PORT}" in client)
    check("the service runs this file",
          "amr_status.py" in _read("tools", "amr-status.service"))

    theme = _read("web", "theme", "theme.js")
    paths = dict(re.findall(r"id: '(\w+)', path: '(/\w+/)'", theme))
    swift_paths = {"warehouse": "/twin/", "weld": "/weld/", "room": "/room/"}
    check("the app's twin paths match theme.js", paths == swift_paths, str(paths))
    check('Status.swift builds them that way', 'rawValue == "warehouse" ? "twin"' in status)

    # A text check on purpose (CLAUDE.md 14.10 normally says run the code): this is
    # one CSS declaration whose absence blanked every twin on every phone, and running
    # it needs a browser the suite does not have. Seen working in one, 2026-11-04.
    css = _read("web", "twin", "twin.css")
    phone = css[css.index("@media (max-width: 820px)"):]
    rule = re.search(r"\.feed\s*\{([^}]*)\}", phone)
    check("on a phone the feed is pinned to the bottom, so the scene has room",
          rule and "bottom:" in rule.group(1), rule.group(1) if rule else "no rule")

    dashes = []
    pattern = "[" + chr(0x2013) + chr(0x2014) + "]"     # named, or this file would fail
    for parts in (("amr_status.py",), ("tools", "amr-status.service"),
                  ("ios", "Info.plist"), ("tests", "test_amr_status.py")):
        if re.search(pattern, _read(*parts)):
            dashes.append("/".join(parts))
    root = os.path.join(HERE, "ios")
    for d, _, files in os.walk(root):
        for n in files:
            if n.endswith(".swift") and re.search(
                    pattern, open(os.path.join(d, n), encoding="utf-8").read()):
                dashes.append(n)
    check("no em or en dashes (CLAUDE.md 1)", not dashes, str(dashes))


def main():
    test_classify()
    test_files()
    test_i2c_rule()
    test_lidar()
    test_encoders()
    test_simulator_is_not_hardware()
    test_silence()
    test_board_and_battery()
    test_gimbal_camera()
    test_stale_probe()
    test_battery_plugged_in()
    test_http()
    test_real_console()
    test_run_control()
    test_run_http()
    test_light()
    test_frames()
    test_listener()
    test_agreements()
    failed = results.count(False)
    print(f"\n{len(results) - failed} of {len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
