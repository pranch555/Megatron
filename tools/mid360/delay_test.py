#!/usr/bin/env python3
"""Where does the motor delay come from? One direction per run, run by hand.

Every earlier figure went through the 150 ms encoder window, and compared the wheel log against the
gyro across two clocks that may be 40-80 ms apart (MID360_PLAN 8.2 item 9). Here one process writes
the command, polls the raw encoder counts as fast as the bus allows and reads the IMU off the wire,
all stamped with time.monotonic, so the answer needs no alignment:

    command written -> first encoder count -> first chassis motion -> 63% of the speed

Each run does one direction and goes round the four ways of sending the command (VARIANTS), through the
same smoothing the policy's command gets and the real cmd_lead.CommandLead, on both the start and the stop.
Then it stops and saves. Move the AMR back, run the next one. Runs combine at the end, so repeat any of them
for a bigger sample. Runs from before 2026-11-04 afternoon are labelled `plain` (a raw step) and `kick` (a
raw step, flat 1.6x for the first 60 ms).

    delay_test.py forward | reverse | left | right      the AMR MOVES, under 30 s
    delay_test.py flip                                  the same, turning left then right in turn: every
                                                        move after the first starts by reversing the slack
    delay_test.py --check                               nothing moves: is everything ready?
    delay_test.py --report-all                          combine every saved run
    delay_test.py forward --fake                        no hardware, checks the sums

The board holds its last speed with no timeout, so this stops the motors on Ctrl-C, on a dropped ssh
connection, on SIGTERM and on any error. It refuses to run beside the motor server or the Livox driver.
"""
import argparse
import errno
import glob
import math
import os
import signal
import socket
import sys
import threading
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from cmd_lead import CommandLead  # noqa: E402

SAVE_DIR = "/mnt/ssd/mid360_captures"

#          left and right wheel rad/s, as hand driving commands them; hold s; what one move covers
# The pivots hold long enough to settle, or the 63% below would be 63% of a speed never reached.
MOVES = {"forward": ((7.04, 7.04), .60, "about 18 cm"),
         "reverse": ((-2.81, -2.81), .80, "about 10 cm"),
         "left": ((-3.82, 3.82), 1.20, "about 150 deg on the spot"),
         "right": ((3.82, -3.82), 1.20, "about 150 deg on the spot"),
         "flip": ((-3.82, 3.82), 1.20, "about 150 deg on the spot, left then right in turn")}
OLD_HOLD = {"forward": .60, "reverse": .80, "left": .90, "right": .90}   # runs saved before `hold` was saved
DEFAULT_MOVES = {"forward": 4, "reverse": 4, "left": 8, "right": 8, "flip": 9}      # the straights are short of room
PARK_S, COUNTDOWN_S, REST_S = 3.0, 3, 1.2
EMA_DT = .02              # S.CONTROL_DT, the step S.CMD_EMA is defined over
#            name          smoothing  push up, push down   (table in cmd_lead.py)
VARIANTS = (("now",        .8,        None),               # what the robot did until 2026-11-04, so it comes first
            ("lead",       .8,        (2.0, 1.0)),
            ("light",      .5,        None),
            ("light_lead", .5,        (1.2, .6)))              # chosen 2026-11-04, MID360_PLAN 8.14
ORDER = ["plain", "kick"] + [v[0] for v in VARIANTS]
MIN_VOLTS = 11.5


class Stop(Exception):
    """A signal asked us to stop. Raised so the `finally` that stops the motors always runs."""


def _on_signal(signum, _frame):
    raise Stop(signal.Signals(signum).name)


class Fake:
    """A pretend AMR with a KNOWN delay, so the analysis can be checked against the truth."""
    DEAD, TAU = 0.085, 0.150

    def __init__(self):
        self.cmds = [(time.monotonic() - 9, 0., 0.)]; self.wl = self.wr = 0.
        self.count = np.zeros(2); self.last = time.monotonic(); self.stopped = False

    def _adv(self):
        now = time.monotonic(); dt = now - self.last; self.last = now
        c = [x for x in self.cmds if x[0] <= now - self.DEAD][-1]
        self.wl += (c[1] - self.wl) * (1 - math.exp(-dt / self.TAU))
        self.wr += (c[2] - self.wr) * (1 - math.exp(-dt / self.TAU))
        self.count += np.array([self.wl, self.wr]) * dt * 1980 / (2 * math.pi)

    def write(self, wl, wr):
        self.cmds.append((time.monotonic(), float(wl), float(wr))); time.sleep(0.0012)

    def read(self):
        self._adv(); time.sleep(0.0008)
        return self.count.copy()

    def stop(self):
        self.write(0., 0.); self.stopped = True
        return True

    def imu(self):
        self._adv(); moving = abs(self.wl) + abs(self.wr) > .05
        return (0., 0., 0.2583 * (self.wr - self.wl), 0., 0., 1. + (.2 if moving else 0.))


class Cmd:
    """One variant: the policy's target, through the smoothing, then the push. As the runtime applies it."""

    def __init__(self, keep, gains):
        self.keep, self.l, self.r = keep, 0., 0.
        self.lead = CommandLead(gain_up=gains[0], gain_down=gains[1]) if gains else None

    def step(self, tl, tr, dt):
        k = self.keep ** (max(dt, 0.) / EMA_DT)
        self.l, self.r = k * self.l + (1 - k) * tl, k * self.r + (1 - k) * tr
        return self.lead.step(self.l, self.r, dt) if self.lead else (self.l, self.r)


def port_busy(port):
    s = socket.socket(); s.settimeout(.2)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def open_imu():
    """The IMU's UDP port, or exit saying why. The Livox driver binds the same port."""
    import mid360_capture as M
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        u.bind((M.HOST_IP, M.IMU_PORT))
    except OSError as e:
        if e.errno == errno.EADDRNOTAVAIL:
            sys.exit("STOP: the LiDAR's network link is down. Is the LiDAR on, with its Ethernet cable plugged in?")
        sys.exit(f"STOP: cannot open the LiDAR's IMU port ({e}). Is the Livox driver running? Stop it first.")
    u.settimeout(2.0)
    try:
        u.recv(2048)
    except socket.timeout:
        sys.exit("STOP: no IMU data for 2 s. Is the LiDAR on, with its Ethernet cable plugged in?")
    return u, M


def open_board():
    from smbus2 import SMBus
    from motor_bridge import HiwonderEMM, load_config
    cfg = load_config(os.path.join(ROOT, "tank_hw_config.json"))
    bus = SMBus(int(cfg.get("bus") or 7))
    board = HiwonderEMM(bus, int(cfg.get("address") or 0x34))
    try:
        volts = board.read_battery_v()
    except OSError as e:
        sys.exit(f"STOP: the motor board does not answer ({e}). Is it powered?")
    if volts < MIN_VOLTS:
        sys.exit(f"STOP: battery {volts:.2f} V, under {MIN_VOLTS} V. Charge it first.")
    return board, cfg, volts


def check():
    if port_busy(8080):
        sys.exit("STOP: the motor server is running on :8080. Stop it first: /mnt/ssd/tank_tmp/amr_stop.sh")
    _, _, volts = open_board()
    print(f"battery {volts:.2f} V, motor board answers")
    u, _ = open_imu(); u.close()
    print(f"READY: battery {volts:.2f} V, motor board answers, LiDAR IMU streaming, motor server off. Nothing moved.")


def run(a):
    (wl, wr), hold, covers = MOVES[a.move]
    fake = Fake() if a.fake else None
    if fake is None:
        if port_busy(8080):
            sys.exit("STOP: the motor server is running on :8080. Stop it first: /mnt/ssd/tank_tmp/amr_stop.sh")
        from motor_bridge import MotorBridge
        board, cfg, volts = open_board()
        u, M = open_imu()
        bridge = MotorBridge(board, cfg)
        bridge.configure_board()
        ch = [bridge.channels[n] for n in (bridge.left_keys[0], bridge.right_keys[0])]
        sg = np.array([bridge.enc_signs[n] for n in (bridge.left_keys[0], bridge.right_keys[0])])
        read = lambda: np.array(board.read_encoders(), dtype=np.int64)[ch] * sg
        write, stop_motors = bridge.set_wheel_speeds, bridge.stop
    else:
        volts, read, write, stop_motors = float("nan"), fake.read, fake.write, fake.stop
    imu, enc, ev = [], [], []
    done = threading.Event()

    def imu_thread():
        while not done.is_set():
            if fake is not None:
                imu.append((time.monotonic(), *fake.imu())); time.sleep(.005)
                continue
            try:
                b = u.recv(2048)
            except socket.timeout:
                continue
            t = time.monotonic()
            r = np.frombuffer(b, M.IMU_REC, count=1, offset=M.HDR.itemsize)[0]
            imu.append((t, r["gx"], r["gy"], r["gz"], r["ax"], r["ay"], r["az"]))

    def spin(until, target=None, cmd=None):
        last = time.monotonic()
        while time.monotonic() < until:
            if target is not None:          # as the node does: a lost write self-heals in 20 ms
                now = time.monotonic()
                write(*cmd.step(*target, now - last))
                last = now
            nxt = min(time.monotonic() + .02, until)
            while time.monotonic() < nxt:
                enc.append((time.monotonic(), *read()))

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)
    n_moves = a.moves or DEFAULT_MOVES[a.move]
    seq = [VARIANTS[i % len(VARIANTS)] for i in range(n_moves)]
    if a.move == "flip":      # the first move only sets which way the slack lies, so it is labelled apart
        seq = [("warm", *VARIANTS[0][1:])] + seq[:-1]
    variants = [v[0] for v in seq]
    print(f"\n{a.move.upper()}: {n_moves} moves, each {covers}" + (f", battery {volts:.2f} V" if volts == volts else ""))
    print(f"THE AMR WILL MOVE. Ctrl-C stops it. Starting in {COUNTDOWN_S} s, keep your hands off.")
    th = threading.Thread(target=imu_thread, daemon=True)
    ok, why = None, None
    try:
        for k in range(COUNTDOWN_S, 0, -1):
            print(f"  {k}"); time.sleep(1)
        th.start()
        spin(time.monotonic() + PARK_S)
        for i, var in enumerate(variants):
            cmd = Cmd(*seq[i][1:])
            way = -1. if a.move == "flip" and i % 2 else 1.
            t0 = time.monotonic()
            write(*cmd.step(way * wl, way * wr, EMA_DT)); t1 = time.monotonic()
            ev.append((t0, t1, 1, i))
            spin(t0 + hold, (way * wl, way * wr), cmd)
            t0 = time.monotonic()
            write(*cmd.step(0., 0., EMA_DT)); t1 = time.monotonic()
            ev.append((t0, t1, 0, i))
            spin(t0 + REST_S, (0., 0.), cmd)
            print(f"  move {i + 1} of {n_moves} done ({var})")
    except Stop as e:
        why = str(e)
    except OSError as e:
        why = f"a bus error: {e}"
    finally:
        ok = stop_motors()
        done.set()
        if th.is_alive():
            th.join(1.0)
    if ok is False:
        print("\n*** THE STOP WAS NOT CONFIRMED. CUT THE MOTOR POWER NOW. ***")
    else:
        print("motors stopped and confirmed")
    if why:
        print(f"stopped early: {why}. Nothing saved from this run." if not ev else f"stopped early: {why}.")
    if not ev:
        return 1
    out = a.out or os.path.join(SAVE_DIR if os.path.isdir(SAVE_DIR) else ".", f"delay_{a.move}_{time.strftime('%Y-%m-%d_%H-%M-%S')}.npz")
    np.savez(out, imu=np.array(imu), enc=np.array(enc, dtype=np.float64), ev=np.array(ev), move=a.move,
             variants=np.array(variants), volts=volts, complete=why is None, hold=hold)
    print(f"saved {out}")
    report([out])
    print("\nMove the AMR back before the next run." if a.move in ("forward", "reverse") else "")
    return 0 if why is None else 1


def analyse(path, rows, stats):
    """Wheels from raw counts over a centred 30 ms span, so no window lag; chassis from the gyro."""
    d = np.load(path); imu, enc, ev = d["imu"], d["enc"], d["ev"]; move = str(d["move"]); variants = d["variants"]
    (wl, wr), _, _ = MOVES[move]; pivot = move in ("left", "right", "flip")
    hold = float(d["hold"]) if "hold" in d.files else OLD_HOLD[move]
    ti = imu[:, 0]; base = ti < ti[0] + PARK_S - .5
    bias = imu[base, 1:4].mean(0); up = imu[base, 4:7].mean(0); up /= np.linalg.norm(up)
    sgn = np.sign(wr - wl) if pivot else np.sign(wl + wr)
    gz = np.convolve((imu[:, 1:4] - bias) @ up, np.ones(3) / 3, mode="same") * sgn
    gthr = max(5 * gz[base].std(), .12)
    te = enc[:, 0]; rad = 2 * math.pi / 1980
    w = np.array([-1., 1.]) if pivot else np.array([1., 1.])
    y = (enc[:, 1:3] @ w) * rad / 2 * sgn
    steady = abs(wr - wl) / 2 if pivot else abs(wl + wr) / 2
    stats.setdefault("write", []).extend(((ev[:, 1] - ev[:, 0]) * 1e3).tolist())
    stats.setdefault("poll", []).extend((np.diff(te) * 1e3).tolist())
    tg = np.arange(-.05, 1.3, .005)
    for t0, _t1, is_start, i in ev:
        var = str(variants[int(i)])
        way = -1. if move == "flip" and int(i) % 2 else 1.
        speed = way * (np.interp(t0 + tg + .015, te, y) - np.interp(t0 + tg - .015, te, y)) / .03
        g = way * np.interp(t0 + tg, ti, gz)
        y0 = np.interp(t0, te, y); after = te > t0; moved = np.abs(y[after] - y0) >= rad * .99
        first_count = (te[after][np.argmax(moved)] - t0) * 1e3 if moved.any() else float("nan")
        rows.setdefault((move, var, "start" if is_start else "stop"), []).append(
            dict(s=speed, g=g, fc=first_count, thr=gthr, hold=hold, steady=steady, pivot=pivot, tg=tg))


def _cross(tg, x, level, rising=True):
    k = tg >= 0; c = x[k] > level if rising else x[k] < level
    return float(tg[k][np.argmax(c)]) * 1e3 if c.any() else float("nan")


def report(paths):
    rows, stats = {}, {}
    for p in paths:
        analyse(p, rows, stats)
    print(f"\n{len(paths)} run(s). I2C write {np.median(stats['write']):.1f} ms, encoder polled every {np.median(stats['poll']):.1f} ms")
    fmt = lambda v: f"{v:.0f}" if v == v else "-"
    order = lambda k: (k[0], ORDER.index(k[1]) if k[1] in ORDER else 99)
    print("\nSTARTS, ms from the command              n | shaft first turns | wheels 63% | chassis first | chassis 63% | chassis peak")
    for k in sorted((k for k in rows if k[2] == "start"), key=order):
        a = rows[k]; tg = a[0]["tg"]; S = np.mean([x["s"] for x in a], axis=0); G = np.mean([x["g"] for x in a], axis=0)
        hold = a[0]["hold"]; end = (tg > hold - .15) & (tg < hold); sw = S[end].mean()
        cf, c63, pk = float("nan"), float("nan"), float("nan")
        if a[0]["pivot"]:
            gs = G[end].mean(); cf = float(np.nanmedian([_cross(tg, x["g"], x["thr"]) for x in a]))
            c63 = _cross(tg, G / gs, .63); pk = G[(tg > 0) & (tg < hold)].max() / gs
        print(f"  {k[0]:8s} {k[1]:10s} start {len(a):8d} | {fmt(float(np.nanmedian([x['fc'] for x in a]))):>17s} | {fmt(_cross(tg, S / sw, .63)):>10s} | {fmt(cf):>13s} | {fmt(c63):>11s} | {'-' if pk != pk else f'{pk:.2f}':>12s}")
    print("\nSTOPS, ms from the command               n | wheels at 37% | chassis at 37% | wheels roll on | chassis turns on")
    for k in sorted((k for k in rows if k[2] == "stop"), key=order):
        a = rows[k]; tg = a[0]["tg"]; S = np.mean([x["s"] for x in a], axis=0); G = np.mean([x["g"] for x in a], axis=0)
        pre = (tg > -.05) & (tg < 0); s0 = S[pre].mean(); go = (tg >= 0) & (tg < 1.1)   # the next move starts at REST_S
        # 2.743 cm per real radian: `rad` above is 1980 counts a real turn. The 0.044 m in tank_hw_config.json
        # goes with its own virtual 3177 counts a turn, and read 1.6x long here until 2026-11-04.
        roll = np.trapezoid(np.clip(S[go], 0, None), tg[go]) * .02743 * 100
        c37, ang = float("nan"), float("nan")
        if a[0]["pivot"]:
            c37 = _cross(tg, G / G[pre].mean(), .37, False); ang = math.degrees(np.trapezoid(np.clip(G[go], 0, None), tg[go]))
        print(f"  {k[0]:8s} {k[1]:10s} stop  {len(a):8d} | {fmt(_cross(tg, S / s0, .37, False)):>13s} | {fmt(c37):>14s} | {roll:11.1f} cm | {'-' if ang != ang else f'{ang:.1f} deg':>16s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="One direction per run; see the top of this file.")
    ap.add_argument("move", nargs="?", choices=sorted(MOVES))
    ap.add_argument("--moves", type=int, help="how many moves this run: 4 straight, 8 on the spot, unless given")
    ap.add_argument("--check", action="store_true", help="nothing moves: is everything ready?")
    ap.add_argument("--report-all", action="store_true", help="combine every saved run")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.report:
        report(a.report)
    elif a.report_all:
        fs = sorted(glob.glob(os.path.join(SAVE_DIR, "delay_*.npz")))
        report(fs) if fs else sys.exit("no saved runs yet")
    elif a.move:
        sys.exit(run(a))
    else:
        ap.print_help()
