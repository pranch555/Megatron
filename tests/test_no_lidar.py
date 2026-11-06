#!/usr/bin/env python3
"""The AMR runs and drives by hand with NO LiDAR, and only by hand.

WHY THIS EXISTS (2026-11-02). Four separate things tied the whole stack to the
LiDAR: run_tank.sh quit with no link, the control loop waited forever for a
pose, the odom watchdog zeroed the wheels with no FAST-LIO, and the scan
watchdog zeroed them with no scans. So hand driving, which collects the
training data, needed a sensor it does not use. --no-lidar removes all four.

IT IS TESTED IN BOTH DIRECTIONS, because each half can pass alone (CLAUDE.md
16.12). The wheels must obey a person with no LiDAR, and nothing else may move
them: with no map and a dead-reckoned pose, autonomy has nothing true to steer
on. And a node WITH a LiDAR chain must still stop dead when its scans go quiet.
"""
from __future__ import annotations

import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sim"))

from safety import SafetyConfig, SafetyLayer                  # noqa: E402
from wheel_odom import WheelOdomSource                        # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- arithmetic

def test_source_arithmetic():
    print("\n1. the dead reckoning against closed forms")
    c = Clock()

    def run(v, w, seconds, dt=0.02):
        s = WheelOdomSource(clock=c)
        s.advance(0.0, 0.0)              # the first call only starts the clock
        for _ in range(int(round(seconds / dt))):
            c.t += dt
            s.poll()
            s.advance(v, w)
        return s

    s = run(0.2, 0.0, 2.0)
    check("straight: 0.2 m/s for 2 s is 0.4 m along +x",
          abs(s.pose[0] - 0.4) < 1e-9 and abs(s.pose[1]) < 1e-9,
          f"pose {s.pose}")
    s = run(0.0, 1.0, 1.0)
    check("a CCW pivot turns yaw POSITIVE and goes nowhere",
          abs(s.pose[2] - 1.0) < 1e-9 and math.hypot(*s.pose[:2]) < 1e-9,
          f"pose {s.pose}")
    s = run(0.0, -1.0, 1.0)
    check("a CW pivot turns yaw NEGATIVE", abs(s.pose[2] + 1.0) < 1e-9,
          f"pose {s.pose}")
    # An arc of radius v/w. Midpoint integration is exact on a constant arc
    # only as dt goes to 0, so the bar is the arc's own step error.
    v, w, t = 0.2, 0.5, 2.0
    s = run(v, w, t)
    want = ((v / w) * math.sin(w * t), (v / w) * (1 - math.cos(w * t)))
    err = math.hypot(s.pose[0] - want[0], s.pose[1] - want[1])
    check("an arc lands where the circle says, within 0.1 mm", err < 1e-4,
          f"error {err * 1000:.4f} mm")
    s = run(0.0, 2.0, 10.0)
    check("yaw stays wrapped to +-pi after many turns",
          -math.pi <= s.pose[2] <= math.pi, f"yaw {s.pose[2]:.3f}")

    s = WheelOdomSource(clock=c)
    s.advance(0.0, 0.0)
    c.t += 30.0
    s.advance(0.3, 0.0)
    check("a 30 s loop stall moves the pose at most MAX_STEP_S worth",
          abs(s.pose[0] - 0.3 * s.MAX_STEP_S) < 1e-9, f"x {s.pose[0]:.4f} m")

    s = WheelOdomSource(clock=c)
    t0 = s.t_odom
    c.t += 5.0
    s.poll()
    check("poll keeps the pose fresh on the clock it was given",
          s.t_odom == t0 + 5.0)
    check("there is never a cloud", s.take_cloud() is None and s.t_cloud is None)


# ---------------------------------------------------------------- safety

def test_safety_switch():
    print("\n2. the scan watchdog, on BOTH sides of the switch")
    rays = [3.0] * 63
    c = Clock()

    def layer(**kw):
        s = SafetyLayer(SafetyConfig(forward_arc=(24,), **kw), clock=c)
        s.set_goal_valid(True)
        s.feed_odom(c.t)
        return s

    st = layer().filter(1.0, 1.0, rays)
    check("the default still holds the wheels with no scan",
          st.state == "watchdog_scan" and st.wl == 0.0 and st.wr == 0.0,
          f"state {st.state}")
    st = layer(require_scan=False).filter(1.0, 1.0, rays)
    check("require_scan=False lets the command through",
          st.state == "ok" and st.wl == 1.0 and st.wr == 1.0,
          f"state {st.state}")

    s = layer(require_scan=False)
    c.t += 5.0
    st = s.filter(1.0, 1.0, rays)
    check("the ODOM watchdog is NOT lifted by it",
          st.state == "watchdog_odom" and st.wl == 0.0, f"state {st.state}")
    s = layer(require_scan=False)
    s.estop()
    st = s.filter(1.0, 1.0, rays)
    check("ESTOP is NOT lifted by it", st.state == "estop" and st.wl == 0.0,
          f"state {st.state}")
    st = layer(require_scan=False).filter(99.0, 99.0, rays)
    check("the wheel speed cap is NOT lifted by it",
          abs(st.wl) <= SafetyConfig().max_wheel_radps + 1e-9, f"wl {st.wl}")


# ---------------------------------------------------------------- the loop

class Act:
    """Wheels that do exactly what they are told, instantly."""

    def __init__(self):
        self.cmd = (0.0, 0.0)
        self.written = []

    def set_wheel_speeds(self, wl, wr):
        self.cmd = (wl, wr)
        self.written.append((wl, wr))

    def wheel_speeds(self):
        return self.cmd

    def stop(self):
        self.cmd = (0.0, 0.0)
        return True


class Log:
    def __init__(self):
        self.steps = []
        self.events = []

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def step(self, **kw):
        self.steps.append(kw)

    def close(self):
        pass


class Plain:
    """A source with a live pose and NO scans, not marked no_lidar: what a
    LiDAR chain looks like the moment its scans stop."""

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.t_odom = time.monotonic()
        self.t_cloud = None

    def poll(self):
        self.t_odom = time.monotonic()

    def take_cloud(self):
        return None

    def shutdown(self):
        pass


class Loop:
    """The real TankController.run on its own thread, real time."""

    def __init__(self, source, policy=None, **kw):
        import control_node_v3 as CN
        self.act, self.logger = Act(), Log()
        self.ctl = CN.TankController(source, self.act, policy,
                                     logger=self.logger, **kw)
        self.thread = threading.Thread(target=self.ctl.run, daemon=True)
        self.thread.start()

    def send(self, **cmd):
        """Send one command the way the console does, return the ack dict."""
        done, box = threading.Event(), {}

        def reply(ack):
            box["ack"] = ack
            done.set()

        self.ctl.commands.push(cmd, reply)
        if not done.wait(3.0):
            return {"ok": False, "reason": "no reply within 3 s"}
        return box["ack"]

    def hold(self, v, w, seconds):
        """Hold the stick: resend the drive command like the console does,
        well inside MANUAL_HEARTBEAT_S."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.ctl.commands.push({"cmd": "drive", "v": v, "w": w}, None)
            time.sleep(0.05)

    def close(self):
        self.ctl._stop.set()
        self.thread.join(5.0)


def test_manual_drive():
    print("\n3. the real control loop drives by hand with no LiDAR")
    lp = Loop(WheelOdomSource())
    try:
        ack = lp.send(cmd="set_mode", mode="MANUAL")
        check("MANUAL is accepted", ack.get("ok"), str(ack))

        lp.hold(0.2, 0.0, 1.0)
        recent = lp.logger.steps[-20:]
        check("the stick reaches the wheels and they turn forward",
              all(s["wl"] > 0.5 and s["wr"] > 0.5 for s in recent),
              f"last wl {recent[-1]['wl']:.2f} wr {recent[-1]['wr']:.2f}")
        check("nothing in the safety layer holds it",
              all(s["state"] == "ok" and s["phase"] == "manual" for s in recent),
              f"{recent[-1]['state']} / {recent[-1]['phase']}")
        x, y, yaw = lp.ctl.src.pose
        # 0.2 m/s x speed_scale for about a second. The bound is wide because
        # the thread's start and stop are not exact, and tight enough to fail
        # on a pose that stands still or runs at the wrong scale.
        want = 0.2 * lp.ctl.cfg.snapshot()["speed_scale"]
        check("the pose moved forward about as far as was commanded",
              0.6 * want < x < 1.3 * want and abs(y) < 0.01,
              f"x {x:.3f} m against about {want:.3f} m")

        yaw0 = lp.ctl.src.pose[2]
        lp.hold(0.0, 1.0, 0.5)
        recent = lp.logger.steps[-10:]
        check("a left pivot runs the right track forward, the left back",
              all(s["wr"] > 0.0 > s["wl"] for s in recent),
              f"wl {recent[-1]['wl']:.2f} wr {recent[-1]['wr']:.2f}")
        check("and the pose turns left", lp.ctl.src.pose[2] > yaw0 + 0.1,
              f"yaw {yaw0:.2f} -> {lp.ctl.src.pose[2]:.2f}")

        lp.hold(-0.1, 0.0, 0.4)
        recent = lp.logger.steps[-10:]
        check("reverse works", all(s["wl"] < 0.0 and s["wr"] < 0.0 for s in recent),
              f"wl {recent[-1]['wl']:.2f}")

        time.sleep(0.6)     # over MANUAL_HEARTBEAT_S 0.30 with nothing sent
        s = lp.logger.steps[-1]
        check("LET GO OF THE STICK AND THE WHEELS STOP",
              s["wl"] == 0.0 and s["wr"] == 0.0 and s["phase"] == "manual_stale",
              f"phase {s['phase']}")

        lp.hold(0.2, 0.0, 0.3)
        ack = lp.send(cmd="estop", on=True)
        lp.hold(0.2, 0.0, 0.2)
        s = lp.logger.steps[-1]
        check("ESTOP beats the stick", ack.get("ok") and s["wl"] == 0.0 and s["wr"] == 0.0,
              f"state {s['state']}")
        lp.send(cmd="estop", on=False)
    finally:
        lp.close()
    check("the loop stopped the wheels on the way out", lp.act.cmd == (0.0, 0.0))


def test_only_by_hand():
    print("\n4. nothing but a person can move the wheels")
    # An object() where a policy goes: if it were ever kept, the first
    # autonomous step would raise rather than quietly drive.
    lp = Loop(WheelOdomSource(), policy=object(), scan_on_start=True)
    try:
        check("a policy handed to it is dropped", lp.ctl.policy is None)
        time.sleep(0.3)
        check("a startup scan asked for does not run",
              lp.ctl._scan is None and all(w == (0.0, 0.0) for w in lp.act.written),
              f"{len(lp.act.written)} writes")
        for cmd in ({"cmd": "goto", "x": 1.0, "y": 0.0},
                    {"cmd": "set_mode", "mode": "AUTO"},
                    {"cmd": "set_mode", "mode": "EXPLORE"},
                    {"cmd": "explore", "action": "start"},
                    {"cmd": "scan"}):
            ack = lp.send(**cmd)
            check(f"{cmd} is refused and says why",
                  not ack.get("ok") and "LiDAR" in (ack.get("reason") or ""),
                  ack.get("reason"))
        time.sleep(0.2)
        check("and after all that, not one wheel has moved",
              all(w == (0.0, 0.0) for w in lp.act.written)
              and lp.ctl.arbiter.mode not in ("AUTO", "EXPLORE"),
              f"mode {lp.ctl.arbiter.mode}")
        check("no pose lead on a pose that is not late", lp.ctl.pose_lead_s == 0.0)
        check("the room twin is given no anchor, so it draws nothing",
              lp.ctl._odom_origin is None)
    finally:
        lp.close()


def test_lidar_runs_unchanged():
    print("\n5. WITH a LiDAR chain, quiet scans still stop the AMR")
    lp = Loop(Plain())
    try:
        check("it is not in no-LiDAR mode", lp.ctl.no_lidar is False)
        lp.send(cmd="set_mode", mode="MANUAL")
        lp.hold(0.2, 0.0, 0.5)
        recent = lp.logger.steps[-10:]
        check("the stick is held at zero by the scan watchdog",
              all(s["state"] == "watchdog_scan" and s["wl"] == 0.0 and s["wr"] == 0.0
                  for s in recent), f"state {recent[-1]['state']}")
        ack = lp.send(cmd="goto", x=1.0, y=0.0)
        check("the no-policy refusal still reads as it did",
              ack.get("reason") == "no policy loaded; MANUAL only", ack.get("reason"))
        ack = lp.send(cmd="scan")
        check("and a scan is not refused for lack of a LiDAR", ack.get("ok"), str(ack))
    finally:
        lp.close()


# ---------------------------------------------------------------- end to end

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(port, path, body=None, timeout=4.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_real_node():
    print("\n6. the real node, as a process, over its real console")
    try:
        import torch                                          # noqa: F401
    except ImportError:
        # Said out loud (CLAUDE.md 27.6c): a quiet skip reads as a pass.
        print("  [SKIP] no torch here, so the node cannot start and this group "
              "was NOT RUN")
        return

    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        # NO ROS AT ALL. If --no-lidar still reaches for rclpy, this fails.
        for k in ("PYTHONPATH", "AMENT_PREFIX_PATH", "ROS_DISTRO",
                  "LD_LIBRARY_PATH"):
            env.pop(k, None)
        out = open(os.path.join(tmp, "out.txt"), "w")
        p = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "control_node_v3.py"),
             "--no-lidar", "--dry-run", "--no-board",
             "--port", str(port), "--host", "127.0.0.1", "--log-dir", tmp],
            cwd=HERE, env=env, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            state = None
            t0 = time.monotonic()
            while time.monotonic() - t0 < 90:
                if p.poll() is not None:
                    break
                try:
                    code, state = http(port, "/api/state")
                    if code == 200 and state.get("pose"):
                        break
                except OSError:
                    pass
                time.sleep(0.3)
            check("it comes up with no LiDAR, no FAST-LIO and no ROS",
                  p.poll() is None and state and state.get("pose") is not None,
                  f"up after {time.monotonic() - t0:.1f} s, exit {p.poll()}")
            if p.poll() is not None:
                out.close()
                print(open(os.path.join(tmp, "out.txt")).read()[-1500:])
                return
            check("it is not stuck on 'waiting for odometry'",
                  not state.get("boot"), f"mode {state.get('mode')}")
            import twin_server as TS
            check("the state says no LiDAR, and the doors page is told",
                  state.get("lidar") is False
                  and TS.console_summary(state)["lidar"] is False,
                  f"lidar {state.get('lidar')}")
            check("the room twin gets no anchor, so it cannot draw or send goals",
                  state.get("odom_origin") is None)

            code, ack = http(port, "/api/cmd?wait=1",
                             {"cmd": "goto", "x": 1.0, "y": 0.0})
            check("a goal over the console is refused with the reason",
                  ack.get("ok") is False and "LiDAR" in (ack.get("reason") or ""),
                  f"{code} {ack.get('reason')}")

            code, ack = http(port, "/api/cmd?wait=1",
                             {"cmd": "set_mode", "mode": "MANUAL"})
            check("MANUAL over the console is accepted", ack.get("ok"), str(ack))
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                http(port, "/api/cmd", {"cmd": "drive", "v": 0.2, "w": 0.0})
                time.sleep(0.08)
            code, state = http(port, "/api/state")
            pose = state["pose"]
            x = pose["x"] if isinstance(pose, dict) else pose[0]
            check("driving by the console moves the AMR on the console",
                  x > 0.05, f"x {x:.3f} m, phase {state.get('phase')}")
        finally:
            os.killpg(p.pid, signal.SIGINT)
            try:
                rc = p.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                rc = "killed"
            out.close()
        check("Ctrl-C stops it cleanly", rc == 0, f"exit {rc}")

        logs = [f for f in os.listdir(tmp) if f.startswith("drive_v3")]
        cfg = None
        if logs:
            with open(os.path.join(tmp, logs[0])) as f:
                for line in f:
                    rec = json.loads(line)
                    if "lidar" in rec:
                        cfg = rec
                        break
        check("the drive log says this drive had no LiDAR",
              cfg is not None and cfg.get("lidar") == "none",
              f"lidar {cfg.get('lidar') if cfg else None}")
        with open(os.path.join(tmp, "out.txt")) as f:
            text = f.read()
        check("the operator is told nothing stops it for obstacles",
              "NOTHING STOPS THE AMR" in text)


def test_signals_stop():
    """SIGTERM and SIGHUP take the Ctrl-C path (CLAUDE.md 40, 44.1). Before
    2026-11-05 they killed the node without act.stop(), and the board holds its
    last speed with no timeout. The drive log's `stopped` event is written by
    ctl.run()'s finally right AFTER act.stop(), so its presence is the proof the
    stop ran, and exit 0 is the proof the interpreter did not abort on the way
    out (the _enter_buffered_busy core dump of MID360_PLAN 8.10)."""
    print("\n6b. SIGTERM and SIGHUP stop the AMR like Ctrl-C")
    try:
        import torch                                          # noqa: F401
    except ImportError:
        print("  [SKIP] no torch here, so the node cannot start and this group "
              "was NOT RUN")
        return
    for sig in (signal.SIGTERM, signal.SIGHUP):
        port = free_port()
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            for k in ("PYTHONPATH", "AMENT_PREFIX_PATH", "ROS_DISTRO",
                      "LD_LIBRARY_PATH"):
                env.pop(k, None)
            out = open(os.path.join(tmp, "out.txt"), "w")
            p = subprocess.Popen(
                [sys.executable, os.path.join(HERE, "control_node_v3.py"),
                 "--no-lidar", "--dry-run", "--no-board",
                 "--port", str(port), "--host", "127.0.0.1", "--log-dir", tmp],
                cwd=HERE, env=env, stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True)
            rc = "never up"
            try:
                t0 = time.monotonic()
                while time.monotonic() - t0 < 90 and p.poll() is None:
                    try:
                        code, state = http(port, "/api/state")
                        if code == 200 and state.get("pose"):
                            break
                    except OSError:
                        pass
                    time.sleep(0.3)
                if p.poll() is None:
                    http(port, "/api/cmd?wait=1", {"cmd": "set_mode", "mode": "MANUAL"})
                    for _ in range(6):
                        http(port, "/api/cmd", {"cmd": "drive", "v": 0.2, "w": 0.0})
                        time.sleep(0.08)
                    # Signal the NODE only, as a stray kill or a hung-up
                    # terminal would; its process group is its own here.
                    p.send_signal(sig)
                    try:
                        rc = p.wait(15)
                    except subprocess.TimeoutExpired:
                        rc = "did not stop in 15 s"
            finally:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(5)
                out.close()
            name = signal.Signals(sig).name
            stopped = None
            for fn in os.listdir(tmp):
                if fn.startswith("drive_v3"):
                    with open(os.path.join(tmp, fn)) as f:
                        for line in f:
                            rec = json.loads(line)
                            if rec.get("type") == "event" and rec.get("kind") == "stopped":
                                stopped = rec
            text = open(os.path.join(tmp, "out.txt")).read()
            check(f"{name} ends the node with exit 0, no abort on the way out",
                  rc == 0, f"exit {rc}")
            check(f"{name} reached the stop: the log's 'stopped' event is there",
                  stopped is not None, text[-400:] if stopped is None else str(stopped)[:120])
            check(f"{name} is said on the console",
                  f"{name}: stopping the AMR" in text)


def test_launcher():
    print("\n7. run_tank.sh")
    sh = os.path.join(HERE, "run_tank.sh")
    check("it parses", subprocess.run(["bash", "-n", sh]).returncode == 0)
    r = subprocess.run(["bash", sh, "--lidar", "bogus"], capture_output=True,
                       text=True, cwd=HERE)
    check("a mistyped --lidar is refused before anything starts",
          r.returncode == 2 and "takes none, l2 or mid360" in r.stdout, r.stdout.strip())
    # 2026-11-05: mid360 is a real choice now (CLAUDE.md 44.1). --help exits
    # before anything starts, so this proves the parser takes it, nothing more.
    r = subprocess.run(["bash", sh, "--lidar", "mid360", "--help"],
                       capture_output=True, text=True, cwd=HERE)
    check("--lidar mid360 is accepted, and --help names it",
          r.returncode == 0 and "--lidar mid360" in r.stdout, r.stdout.strip()[-200:])


def main():
    test_source_arithmetic()
    test_safety_switch()
    test_manual_drive()
    test_only_by_hand()
    test_lidar_runs_unchanged()
    test_real_node()
    test_signals_stop()
    test_launcher()
    failed = results.count(False)
    print(f"\n{len(results) - failed} of {len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
