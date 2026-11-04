#!/usr/bin/env python3
"""Where does the motor delay come from? Times the whole chain on ONE clock.

Every earlier figure went through the 150 ms encoder window, and compared the wheel log against the
gyro across two clocks that may be 40-80 ms apart (MID360_PLAN 8.2 item 9). Here one process writes
the command, polls the raw encoder counts as fast as the bus allows and reads the gyro off the wire,
all stamped with time.monotonic, so the answer needs no alignment:

    command written -> first encoder count -> first gyro motion -> 63% of the speed

It also tries a short kick: a stronger command for the first 60 ms, to see whether software can buy
back any of the delay. The AMR moves: short pivots and short straights, about 2 minutes, needing
about 0.5 m clear. It refuses to run beside the motor server, and it stops the motors on any exit.

    /mnt/ssd/tank_venv/bin/python tools/mid360/delay_test.py            the real test
    python3 tools/mid360/delay_test.py --fake                           no hardware, checks the sums
    python3 tools/mid360/delay_test.py --report <file.npz>              read a saved run again
"""
import argparse
import math
import os
import socket
import sys
import threading
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

HOLD = {"pivot_left": .9, "pivot_right": .9, "forward": .55, "reverse": 1.35}
SPEED = {"pivot_left": (-3.82, 3.82), "pivot_right": (3.82, -3.82), "forward": (7.04, 7.04), "reverse": (-2.81, -2.81)}
REST_S, KICK_S, KICK_GAIN, MAX_RADPS = 1.1, 0.06, 1.6, 8.18


class Fake:
    """A pretend AMR with a KNOWN delay, so the analysis can be checked against the truth."""
    DEAD, TAU = 0.085, 0.150

    def __init__(self):
        self.t0 = time.monotonic(); self.cmds = [(self.t0 - 9, 0., 0.)]
        self.wl = self.wr = 0.; self.count = np.zeros(2); self.last = self.t0; self.batch = 0.

    def _adv(self):
        now = time.monotonic(); dt = now - self.last; self.last = now
        c = [x for x in self.cmds if x[0] <= now - self.DEAD][-1]
        fall = 1.0 if (abs(c[1]) > abs(self.wl) or abs(c[2]) > abs(self.wr)) else 1.0
        self.wl += (c[1] - self.wl) * (1 - math.exp(-dt / self.TAU * fall))
        self.wr += (c[2] - self.wr) * (1 - math.exp(-dt / self.TAU * fall))
        self.count += np.array([self.wl, self.wr]) * dt * 1980 / (2 * math.pi)

    def set_wheel_speeds(self, wl, wr):
        self.cmds.append((time.monotonic(), float(wl), float(wr))); time.sleep(0.0012)

    def read(self):
        self._adv(); time.sleep(0.0008)
        return self.count.copy()

    def stop(self):
        self.set_wheel_speeds(0, 0); return True

    def gyro(self):
        self._adv(); return 0.2583 * (self.wr - self.wl)


def run(args):
    fake = Fake() if args.fake else None
    if fake is None:
        s = socket.socket()
        s.settimeout(.2)
        busy = s.connect_ex(("127.0.0.1", 8080)) == 0
        s.close()
        if busy:
            sys.exit("The motor server is running on :8080. Stop it first: two writers on one board is unsafe.")
        from smbus2 import SMBus
        from motor_bridge import HiwonderEMM, MotorBridge, load_config
        cfg = load_config(os.path.join(ROOT, "tank_hw_config.json"))
        bus = SMBus(int(cfg.get("bus", 7)))
        bridge = MotorBridge(HiwonderEMM(bus, int(cfg.get("address", 0x34))), cfg)
        bridge.configure_board()
        ch = [bridge.channels[n] for n in (bridge.left_keys[0], bridge.right_keys[0])]
        sg = [bridge.enc_signs[n] for n in (bridge.left_keys[0], bridge.right_keys[0])]
        batt = bridge.board.read_battery_v()
        print(f"battery {batt:.2f} V")
        if batt < 11.5:
            sys.exit("Battery under 11.5 V: charge it first.")
        read = lambda: np.array(bridge.board.read_encoders(), dtype=np.int64)[ch] * np.array(sg)
        write = bridge.set_wheel_speeds
        stop = bridge.stop
    else:
        read, write, stop = fake.read, fake.set_wheel_speeds, fake.stop
    imu, enc, ev = [], [], []
    done = threading.Event()

    def gyro_thread():
        if fake is not None:
            while not done.is_set():
                imu.append((time.monotonic(), 0., 0., fake.gyro(), 0., 0., 1.)); time.sleep(.005)
            return
        import mid360_capture as M
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        u.bind((M.HOST_IP, M.IMU_PORT)); u.settimeout(.2)
        while not done.is_set():
            try:
                b = u.recv(2048)
            except socket.timeout:
                continue
            t = time.monotonic()
            r = np.frombuffer(b, M.IMU_REC, count=1, offset=M.HDR.itemsize)[0]
            imu.append((t, r["gx"], r["gy"], r["gz"], r["ax"], r["ay"], r["az"]))
    th = threading.Thread(target=gyro_thread, daemon=True); th.start()

    def spin(until, target=None):
        while time.monotonic() < until:
            enc.append((time.monotonic(), *read()))
            if target is not None:
                write(*target)              # the node rewrites every 20 ms; a lost write self-heals
                until_w = time.monotonic() + .02
                while time.monotonic() < min(until_w, until):
                    enc.append((time.monotonic(), *read()))
    plan = []
    for cyc in range(args.cycles):
        for variant in ("plain", "kick"):
            for kind in ("pivot_left", "pivot_right", "forward", "reverse"):
                plan.append((kind, variant))
    print(f"{len(plan)} moves, about {len(plan) * (0.95 + REST_S) + 4:.0f} s")
    try:
        print("parked 3 s for the gyro bias: do not touch it"); spin(time.monotonic() + 3.0)
        for i, (kind, variant) in enumerate(plan):
            wl, wr = SPEED[kind]
            if variant == "kick":
                g = min(KICK_GAIN, MAX_RADPS / max(abs(wl), abs(wr)))
                t0 = time.monotonic(); write(wl * g, wr * g); t1 = time.monotonic()
                ev.append((t0, t1, i, 1))
                spin(t0 + KICK_S)
            else:
                t0 = time.monotonic(); write(wl, wr); t1 = time.monotonic()
                ev.append((t0, t1, i, 1))
            spin(t0 + HOLD[kind], (wl, wr))
            t0 = time.monotonic(); write(0., 0.); t1 = time.monotonic()
            ev.append((t0, t1, i, 0))
            spin(t0 + REST_S, (0., 0.))
            print(f"  {i + 1}/{len(plan)} {kind} {variant}")
    finally:
        ok = stop()
        done.set(); th.join(1.0)
        print(f"motors stopped, confirmed: {ok}")
    out = args.out or os.path.join("/mnt/ssd/tank_tmp" if os.path.isdir("/mnt/ssd/tank_tmp") else ".", time.strftime("delay_%Y-%m-%d_%H-%M-%S.npz"))
    np.savez(out, imu=np.array(imu), enc=np.array(enc, dtype=np.float64), ev=np.array(ev),
             kinds=np.array([p[0] for p in plan]), variants=np.array([p[1] for p in plan]))
    print("saved", out)
    return out


def report(path):
    d = np.load(path); imu, enc, ev = d["imu"], d["enc"], d["ev"]; kinds, variants = d["kinds"], d["variants"]
    ti = imu[:, 0]; base = ti < ti[0] + 2.5
    bias = imu[base, 1:4].mean(0); u = imu[base, 4:7].mean(0); u /= np.linalg.norm(u)
    gz = (imu[:, 1:4] - bias) @ u; noise = gz[base].std()
    te = enc[:, 0]; c = enc[:, 1:3]; rad = 2 * math.pi / 1980
    dte = np.diff(te) * 1e3
    print(f"\nencoder polls every {np.median(dte):.2f} ms (p99 {np.percentile(dte, 99):.1f}); gyro noise {noise:.3f} rad/s")
    stp = np.diff(c, axis=0); upd = te[1:][np.abs(stp).sum(1) > 0]
    print(f"I2C write takes {np.median(ev[:, 1] - ev[:, 0]) * 1e3:.2f} ms (p99 {np.percentile(ev[:, 1] - ev[:, 0], 99) * 1e3:.2f})")
    rows = {}
    for t0, t1, i, up in ev:
        kind, var = str(kinds[int(i)]), str(variants[int(i)]); s = np.array(SPEED[kind])
        pivot = kind.startswith("pivot")
        m = (te >= t0 - .05) & (te <= t0 + .8)
        y = c[m] @ (np.array([-1., 1.]) if pivot else np.array([1., 1.])) * rad / 2
        tt = te[m] - t0; y = y - y[0]
        sgn = np.sign((s[1] - s[0]) if pivot else (s[0] + s[1]))
        # first encoder count that moves the right way, or for a stop the last change at full rate
        tg = np.arange(0, .8, .005)
        yi = np.interp(tg, tt, y * sgn); rate = np.gradient(np.convolve(yi, np.ones(8) / 8, mode="same"), tg)
        steady = abs(s[1] - s[0]) / 2 if pivot else abs(s[0] + s[1]) / 2
        g = np.interp(t0 + tg, ti, np.convolve(gz, np.ones(3) / 3, mode="same")) * (sgn if pivot else 0)
        thr = max(5 * noise, .12)
        if up:
            e0 = float(tg[np.argmax(yi > 2 * rad)]) if (yi > 2 * rad).any() else float("nan")
            e63 = float(tg[np.argmax(rate > .63 * steady)]) if (rate > .63 * steady).any() else float("nan")
            g0 = float(tg[np.argmax(g > thr)]) if pivot and (g > thr).any() else float("nan")
            gs = .2583 * 2 * steady
            g63 = float(tg[np.argmax(g > .63 * gs)]) if pivot and (g > .63 * gs).any() else float("nan")
            rows.setdefault((kind, var, "start"), []).append((e0, g0, e63, g63))
        else:
            e1 = float(tg[np.argmax(rate < .63 * steady)]) if (rate < .63 * steady).any() else float("nan")
            e2 = float(tg[np.argmax(rate < .37 * steady)]) if (rate < .37 * steady).any() else float("nan")
            rows.setdefault((kind, var, "stop"), []).append((e1, float("nan"), e2, float("nan")))
    print("\nmilliseconds from the command, median of the moves       n | first wheel count | first gyro | 63% at wheels | 63% at gyro")
    for k in sorted(rows):
        a = np.array(rows[k]) * 1e3
        q = [np.nanmedian(a[:, j]) if np.isfinite(a[:, j]).any() else float("nan") for j in range(4)]
        print(f"  {k[0]:12s} {k[1]:6s} {k[2]:6s} {len(a):20d} | {q[0]:13.0f} | {q[1]:10.0f} | {q[2]:13.0f} | {q[3]:11.0f}")
    print("  (for a stop, the columns are the wheels falling through 63% and 37% of the speed)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--report"); ap.add_argument("--out")
    ap.add_argument("--cycles", type=int, default=4)
    a = ap.parse_args()
    report(a.report if a.report else run(a))
