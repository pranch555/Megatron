#!/usr/bin/env python3
"""tools/mid360/delay_test.py moves the AMR and is run by hand, so its stops are what matter. The board
holds its last speed with no timeout. Every check runs the real script against its fake AMR."""
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL = os.path.join(ROOT, "tools", "mid360", "delay_test.py")
FAILED = []
N = 0


def check(name, ok, detail=""):
    global N
    N += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def runit(*args, sig=None, after=0.0):
    p = subprocess.Popen([sys.executable, TOOL, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
    if sig is not None:
        time.sleep(after)
        p.send_signal(sig)
    out, _ = p.communicate(timeout=120)
    return p.returncode, out


with tempfile.TemporaryDirectory() as tmp:
    for mv in ("forward", "reverse", "left", "right"):
        f = os.path.join(tmp, f"{mv}.npz")
        rc, out = runit(mv, "--fake", "--moves", "2", "--out", f)
        check(f"{mv}: runs, stops the motors, saves and reports", rc == 0 and "motors stopped and confirmed" in out and os.path.exists(f) and f"{mv:8s} now" in out, out[-300:])
    rc, out = runit("left", "--fake", "--moves", "2", "--out", os.path.join(tmp, "l2.npz"))
    def row(kind, var, what):
        for x in out.splitlines():
            w = x.split()
            if w[:3] == [kind, var, what]:
                return [c.strip() for c in x.split("|")]
        return []
    pl, ld, ps, ls = row("left", "now", "start"), row("left", "lead", "start"), row("left", "now", "stop"), row("left", "lead", "stop")
    # the fake's 85 ms dead and 150 ms tau, behind the 90 ms smoothing: two first-order lags reach 63% at 255
    check("the sums recover the fake AMR's known delay: chassis 63% at 85 + 255 = 340 ms",
          len(pl) > 4 and 75 <= float(pl[3]) <= 150 and 315 <= float(pl[4]) <= 370, str(pl))
    check("and they can see the push shorten a start, or the comparison means nothing",
          len(ld) > 4 and float(ld[4]) < float(pl[4]) - 20, f"{ld} against {pl}")
    check("and shorten a stop too", len(ls) > 2 and len(ps) > 2 and float(ls[2]) < float(ps[2]), f"{ls} against {ps}")
    for sig, name in ((signal.SIGINT, "Ctrl-C"), (signal.SIGTERM, "SIGTERM"), (signal.SIGHUP, "a dropped ssh connection")):
        rc, out = runit("forward", "--fake", "--out", os.path.join(tmp, "s.npz"), sig=sig, after=5.0)
        check(f"{name} in mid move stops the motors", "motors stopped and confirmed" in out and "stopped early" in out, out[-300:])
    rc, out = runit("forward", "--fake", "--out", os.path.join(tmp, "c.npz"), sig=signal.SIGINT, after=1.0)
    check("a stop during the countdown saves nothing and moved nothing", "Nothing saved" in out and not os.path.exists(os.path.join(tmp, "c.npz")), out[-300:])
    rc, out = runit("--report", os.path.join(tmp, "forward.npz"), os.path.join(tmp, "left.npz"))
    check("runs combine into one report", rc == 0 and "2 run(s)" in out and "forward" in out and "left" in out, out[-300:])
    f = os.path.join(tmp, "flip.npz")
    rc, out = runit("flip", "--fake", "--moves", "3", "--out", f)
    d_ = np.load(f)
    check("flip: a warm-up move labelled apart, then the variants in order", list(d_["variants"]) == ["warm", "now", "lead"], str(d_["variants"]))
    ways = [np.sign(np.interp(t + .9, d_["enc"][:, 0], d_["enc"][:, 2]) - np.interp(t + .3, d_["enc"][:, 0], d_["enc"][:, 2]))
            for t, _, st, _ in d_["ev"] if st]
    check("flip: the AMR really turns one way and then the other", ways == [1., -1., 1.], str(ways))
    # 63% is a ratio, so it cannot see a wrong sign. First motion and the turn after a stop are not ratios, and can.
    fp, fs = row("flip", "now", "start"), row("flip", "now", "stop")
    check("flip: the sums recover the fake's delay on a move the other way, so its sign is handled",
          len(fp) > 4 and fp[3] != "-" and 75 <= float(fp[3]) <= 150 and 315 <= float(fp[4]) <= 370, str(fp))
    check("flip: and the turn after that stop is counted the right way round", len(fs) > 4 and float(fs[4].split()[0]) > 20, str(fs))

srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    srv.bind(("127.0.0.1", 8080)); srv.listen(1); bound = True
except OSError:
    bound = True    # something already holds :8080, which the refusal must catch all the same
rc, out = runit("forward")
check("it refuses to run beside the motor server, with the way out", rc != 0 and "motor server is running" in out, out[-200:])
srv.close()

sys.path.insert(0, ROOT)
from cmd_lead import CommandLead                           # noqa: E402
L = CommandLead(gain_up=.8, gain_down=.4)
o = [L.step(4.0, 4.0, .02)[0] for _ in range(100)]
check("a step gets a push: the first output is above the command", abs(o[0] - 4.0 * 1.8) < 1e-9, f"{o[0]:.2f}")
check("and the speed it settles at is EXACTLY the command", abs(o[-1] - 4.0) < 1e-6, f"{o[-1]:.6f}")
L = CommandLead(gain_up=.8, gain_down=.4); L.reset(4.0, 4.0)
o = [L.step(0.0, 0.0, .02)[0] for _ in range(100)]
check("a stop gets a short push the other way", abs(o[0] + 4.0 * .4) < 1e-9, f"{o[0]:.2f}")
check("and comes back to exactly zero", abs(o[-1]) < 1e-6, f"{o[-1]:.6f}")
L = CommandLead(); L.reset(4.0, 2.0)
check("a steady command is never changed", L.step(4.0, 2.0, .02) == (4.0, 2.0))
L = CommandLead()
a_, b_ = L.step(8.0, 4.0, .02)
check("over the limit both wheels scale by one factor, so a turn keeps its radius",
      abs(a_) <= L.max_radps + 1e-9 and abs(a_ / b_ - 2.0) < 1e-9, f"{a_:.2f} {b_:.2f}")
sys.path.insert(0, os.path.join(ROOT, "tools", "mid360"))
import delay_test as DT                                    # noqa: E402


def through(name, seconds=1.0, up=(4.0, 4.0)):
    keep, gains = next(v[1:] for v in DT.VARIANTS if v[0] == name)
    c_ = DT.Cmd(keep, gains)
    a_ = [c_.step(*up, DT.EMA_DT)[0] for _ in range(int(seconds / DT.EMA_DT))]
    b_ = [c_.step(0., 0., DT.EMA_DT)[0] for _ in range(int(seconds / DT.EMA_DT))]
    return np.array(a_) / 4.0, np.array(b_) / 4.0


# the kick that was measured to work is a flat 1.6x, so nothing here should go past it
for nm, peak, floor_ in (("now", 1.001, -.001), ("lead", 1.4, -.1), ("light", 1.001, -.001), ("light_lead", 1.6, -.25)):
    a_, b_ = through(nm)
    check(f"{nm}: the push stays where cmd_lead.py says, peak under {peak}x and at most {-floor_}x backwards on a stop",
          a_.max() < peak and b_.min() > floor_, f"peak {a_.max():.2f} floor {b_.min():.2f}")
    check(f"{nm}: and it settles on the command, and on exactly nothing", abs(a_[-1] - 1) < 1e-3 and abs(b_[-1]) < 1e-3, f"{a_[-1]:.4f} {b_[-1]:.4f}")
sys.path.insert(0, os.path.join(ROOT, "sim"))
import tank_spec_sim as S                                  # noqa: E402
chosen = next(v for v in DT.VARIANTS if v[0] == "light_lead")
check("the chosen setting is the runtime's smoothing, or this measures a chain the robot does not have",
      chosen[1] == S.CMD_EMA and abs(DT.EMA_DT - S.CONTROL_DT) < 1e-9, f"{chosen[1]} {DT.EMA_DT}")
check("and its push is the robot's and the sim's", chosen[2] == (CommandLead().gain_up, CommandLead().gain_down)
      == (S.CMD_LEAD_GAIN_UP, S.CMD_LEAD_GAIN_DOWN), str(chosen[2]))
import control_node_v3 as CN                               # noqa: E402
from safety import STATE_OK                                # noqa: E402


class St:
    def __init__(self, wl, wr, state):
        self.wl, self.wr, self.state = wl, wr, state


class Ctl:
    _apply_lead = CN.TankController._apply_lead
    _clock = staticmethod(lambda: 0.0)
    _lead_t = 0.0

    def __init__(self, lead, cap=8.18):
        self.cmd_lead = lead
        self.safety = type("Sf", (), {"cfg": type("Cf", (), {"max_wheel_radps": cap})})


check("with the lead off the node writes exactly what the safety layer said",
      Ctl(None)._apply_lead(St(4.0, 4.0, STATE_OK), "auto") == (4.0, 4.0))
c_ = Ctl(CommandLead())
check("with it on, the policy's command gets the push", c_._apply_lead(St(4.0, 4.0, STATE_OK), "auto")[0] > 4.0)
c2_ = Ctl(CommandLead(), cap=4.0)
got_ = c2_._apply_lead(St(3.9, 1.95, STATE_OK), "auto")
check("THE OPERATOR'S SPEED LIMIT BINDS THE PUSH TOO, and a turn keeps its radius",
      max(abs(got_[0]), abs(got_[1])) <= 4.0 + 1e-9 and abs(got_[0] / got_[1] - 2.0) < 1e-9, str(got_))
check("A SAFETY STOP BYPASSES IT: exactly zero reaches the board, with no opposing push",
      c_._apply_lead(St(0.0, 0.0, "blocked"), "auto") == (0.0, 0.0))
c_.cmd_lead.reset(4.0, 4.0)
c_._apply_lead(St(0.0, 0.0, "watchdog_odom"), "auto")
check("and it forgets, so nothing kicks when driving resumes", c_.cmd_lead.lag_l == 0.0 and c_.cmd_lead.lag_r == 0.0)
for ph in ("manual", "stalled", "idle"):
    check(f"{ph}: not the policy, so exactly what was asked reaches the board",
          Ctl(CommandLead())._apply_lead(St(4.0, -4.0, STATE_OK), ph) == (4.0, -4.0))

print(f"\n{N - len(FAILED)} of {N} passed")
if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
