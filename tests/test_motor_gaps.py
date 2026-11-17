#!/usr/bin/env python3
"""tools/mid360/motor_gaps.py moves the AMR and is run by hand, so its stops matter as much as its sums. The board
holds its last speed with no timeout. Every check here runs the real script against its fake AMR, which has a KNOWN
track slack, a KNOWN dead-zone breakaway and a KNOWN rest-dependent start delay, and each claim is checked both
ways: the script must find the gap when the fake has it and must not find it when the fake does not.

Most runs use the fake's simulated clock (--fast), so the 2.5 minute first-move run takes seconds. The signals are
raised inside the process, which works everywhere. Windows has no SIGHUP and cannot send a POSIX signal to another
process, so the SIGHUP check and the from-outside signal checks are skipped there, and the skip is printed.

    python tests/test_motor_gaps.py
"""
import contextlib
import io
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL = os.path.join(ROOT, "tools", "mid360", "motor_gaps.py")
sys.path.insert(0, os.path.join(ROOT, "tools", "mid360"))
import motor_gaps as MG                                    # noqa: E402
S = MG.S
FAILED, SKIPPED = [], []
N = 0
POSIX = hasattr(signal, "SIGHUP")


def check(name, ok, detail=""):
    global N
    N += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def skip(name, why):
    SKIPPED.append(name)
    print(f"SKIP  {name}: {why}")


def go(argv, fake=None):
    """The real run(), in this process, its printing captured. Returns (out, text, exception)."""
    a, _ = MG.parse_args(argv)
    buf, out, err = io.StringIO(), None, None
    with contextlib.redirect_stdout(buf):
        try:
            out = MG.run(a, fake=fake)
        except Exception as e:                             # noqa: BLE001  some checks want the exception
            err = e
    return out, buf.getvalue(), err


def stopped_clean(f):
    """The fake was stopped and the LAST thing written was exactly zero."""
    return f.stopped and bool(f.writes) and f.writes[-1][1:] == (0.0, 0.0)


def torch_here():
    try:
        import torch                                       # noqa: F401
        return True
    except Exception:                                      # noqa: BLE001
        return False


TORCH = torch_here()
T0 = 1000.0           # where the fast fake's clock starts; moves begin after the 3 s countdown and the 3 s park
tmp = tempfile.mkdtemp(prefix="motor_gaps_")
base = lambda name: os.path.join(tmp, name)

print("\n-- units and names")
check("one virtual radian is 3177 / 1980 real ones", abs(MG.REAL_PER_VIRT - 3177 / 1980) < 1e-12)
m_virt, m_real = 2 * math.pi * S.WHEEL_RADIUS_M / 3177, 2 * math.pi * MG.REAL_RADIUS_M / 1980
check("and both wheels give the same metres per encoder count, to 0.1 pct", abs(m_virt / m_real - 1) < 1e-3, f"{m_virt} {m_real}")
src = open(TOOL, encoding="utf-8").read()
for name in ("TRACK_SLACK_RAD", "RAND_TRACK_SLACK", "DEAD_ZONE_PIVOT", "DEAD_ZONE_COUNTS", "RAND_DEAD_ZONE_SCALE",
             "CMD_DEAD_STEPS_NOMINAL", "CMD_DEAD_STEPS_RANGE"):
    check(f"the constant it names, {name}, exists in sim/tank_spec_sim.py", hasattr(S, name) and name in src)
bad = [c for c in (chr(0x2014), chr(0x2013)) if c in src or c in open(__file__, encoding="utf-8").read()]
check("no em or en dashes in the tool or this test", not bad, repr(bad))
check("the rest order mixes short and long, so rest time is not time in the run",
      MG.rest_order([0.5, 2, 5, 15, 30]) == [5, 0.5, 30, 2, 15], str(MG.rest_order([0.5, 2, 5, 15, 30])))
p = subprocess.run([sys.executable, TOOL, "--help"], capture_output=True, text=True, cwd=ROOT)
check("--help renders (a bare percent sign in a help string kills it, CLAUDE.md 27.6b)",
      p.returncode == 0 and "reversal-straight" in p.stdout, p.stderr[-300:])
if TORCH:
    import torch                                           # noqa: E402
    sys.path.insert(0, ROOT)
    from sim.tank_dynamics import TankDynamics             # noqa: E402
    d = TankDynamics(1)
    d.set_nominal()
    worst = 0.
    for scale, pick in ((1.0, 0), (1.25, 1), (0.8, 2)):
        d.dead_zone_scale[:] = scale
        for n in range(1, 7):
            w = n / S.COUNTS_PER_RADPS
            gl, _ = d._dead_zone(torch.tensor([-w]), torch.tensor([w]))
            worst = max(worst, abs(float(gl[0]) / -w - MG.sim_dead_zone(n)[pick]))
    check("the sim value it prints for a pivot is what tank_dynamics._dead_zone delivers, range ends included", worst < 1e-5, f"{worst}")
else:
    skip("the printed sim dead zone against tank_dynamics._dead_zone", "no torch here")

print("\n-- reversal-straight")
f = MG.GapFake(slack_real=0.56)
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("rs_056")], f)
res = out["result"] if out else {}
check("runs, stops the motors, saves the raw samples and the results", err is None and out["rc"] == 0 and stopped_clean(f)
      and "motors stopped and confirmed" in txt and os.path.exists(base("rs_056") + ".npz") and os.path.exists(base("rs_056") + ".json"),
      repr(err) + txt[-300:])
j = json.load(open(base("rs_056") + ".json")) if os.path.exists(base("rs_056") + ".json") else {}
check("the JSON carries the verdict and the numbers", j.get("result", {}).get("verdict") and j["result"].get("slack_straight") is not None)
check("it recovers the fake's 0.56 real rad of straight slack to within 0.06", abs(res.get("slack_straight", 9) - 0.56) <= .06,
      f"{res.get('slack_straight')}")
check("and calls it inside the sim's randomised range: change nothing", res.get("inside") is True and "Change nothing" in res.get("verdict", ""),
      res.get("verdict") or res.get("refused"))
rows = res.get("rows", [])
check("forward-to-reverse and reverse-to-forward, three of each, and six same-way starts",
      sum(r["way"] == "F->R" for r in rows) == 3 and sum(r["way"] == "R->F" for r in rows) == 3 and sum(r["kind"] == "same" for r in rows) == 6)
signs = []
for r in rows:
    w_ = next(w for w in f.writes if w[0] >= r["t0"] - 1e-9)
    signs.append((w_[1] > 0) == (r["dir"] > 0))
check("each move really goes the way it is labelled", signs and all(signs), str(signs))
ax = [ln for ln in txt.splitlines() if "line of travel" in ln]
ang = float(ax[0].split("line of travel")[1].split("deg")[0]) if ax else 99
check("the line of travel it finds from the data is the fake's nose, 2.1 deg off the sensor's +x", abs(ang - 2.1) < 2, ax[:1])
rev_dip = [r["dip_travel"] for r in rows if r["kind"] == "reversal"]
check("the encoders alone (the wheel dip) also put the reversal slack within 0.08 of 0.56",
      rev_dip and all(abs(x - 0.56) <= .08 for x in rev_dip), str(rev_dip))
check("and see no dip on a same-way start, where nothing lands", all(r["dip_travel"] != r["dip_travel"] for r in rows if r["kind"] == "same"))
if TORCH:
    sim = res.get("sim", {})
    sr = sorted(x["travel"] for x in sim.get("reversal", []))
    ss = sorted(x["travel"] for x in sim.get("same", []))
    gap = sr[len(sr) // 2] - ss[len(ss) // 2] if sr and ss else 9
    check("the sim side runs the real TankDynamics and its slack shows as TRACK_SLACK_RAD in real rad",
          abs(gap - S.TRACK_SLACK_RAD * MG.REAL_PER_VIRT) < .15, f"{gap:.3f} against {S.TRACK_SLACK_RAD * MG.REAL_PER_VIRT:.3f}")
else:
    check("without torch it says the sim was not run, rather than printing nothing", "THE SIM was not run here" in txt)
for slack, want in ((0.25, "below"), (0.90, "above")):
    f = MG.GapFake(slack_real=slack, seed=3)
    out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base(f"rs_{slack}")], f)
    res = out["result"] if out else {}
    expect = S.TRACK_SLACK_RAD * slack / MG.TURN_SLACK
    check(f"a fake with {slack} real rad of slack ({want} the turn's): it says OUTSIDE and gives TRACK_SLACK_RAD near {expect:.3f}",
          res.get("inside") is False and "OUTSIDE" in res.get("verdict", "") and "TRACK_SLACK_RAD" in res.get("verdict", "")
          and abs(res.get("proposed_track_slack_rad", 9) - expect) <= .06 and stopped_clean(f),
          f"{res.get('proposed_track_slack_rad')} {res.get('verdict') or res.get('refused')}")
f = MG.GapFake(accel_gain=0.0)
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("rs_blind")], f)
res = out["result"] if out else {}
check("an accelerometer that does not see the chassis gets NO VERDICT, not a number", res.get("verdict") is None
      and res.get("refused") and "NO VERDICT" in txt and stopped_clean(f), res.get("verdict") or res.get("refused"))
f = MG.GapFake(vibration_g=0.8, seed=5)
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("rs_vib")], f)
res = out["result"] if out else {}
check("0.8 g of vibration growing with the motors (the drives saw 2.6-2.8 g peaks): the 60 ms rule still gives the slack to 0.06",
      abs((res.get("slack_straight") or 9) - 0.56) <= .06, f"{res.get('slack_straight')} {res.get('refused')}")
f = MG.GapFake(pitch_gain=0.04, seed=5)
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("rs_pitch")], f)
res = out["result"] if out else {}
check("a body that pitches 0.04 rad per m/s^2: the gyro's tilt correction keeps the accelerometer's speed within 10 pct of the "
      "encoders' (without it, 1.4x) and the slack to 0.06", abs((res.get("accel_over_encoder") or 9) - 1) <= .1
      and abs((res.get("slack_straight") or 9) - 0.56) <= .06, f"{res.get('accel_over_encoder')} {res.get('slack_straight')}")
f = MG.GapFake(vibration_g=0.5, abrupt_vibration=True, seed=5)
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("rs_abrupt")], f)
res = out["result"] if out else {}
dips = sorted(r["dip_travel"] for r in res.get("rows", []) if r["kind"] == "reversal" and r["dip_travel"] == r["dip_travel"])
check("vibration that switches on at once defeats the accelerometer: NO VERDICT, not a wrong number",
      res.get("verdict") is None and res.get("refused") and stopped_clean(f), res.get("verdict"))
check("and the encoders' wheel dip, which no vibration touches, still puts the slack within 0.08 of 0.56",
      len(dips) >= 3 and abs(dips[len(dips) // 2] - 0.56) <= .08, str(dips))
f = MG.GapFake()
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--moves", "4", "--out", base("rs_thin")], f)
res = out["result"] if out else {}
check("four moves hold one reversal: too thin, NO VERDICT, and it says how many it needs",
      res.get("verdict") is None and "3 are needed" in (res.get("refused") or "") and stopped_clean(f), res.get("refused"))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    both = MG.report([base("rs_056") + ".npz", base("rs_0.9") + ".npz"])
check("saved runs combine: two runs give 24 starts in one report", len(both["reversal-straight"]["rows"]) == 24 and "2 run(s)" in buf.getvalue())

print("\n-- long-hold")
f = MG.GapFake(stuck={1: .03}, breakaway={1: 8.0})
out, txt, err = go(["long-hold", "--counts", "1", "--fake", "--fast", "--out", base("lh1")], f)
c = (out["result"] or {}).get("by_counts", {}).get(1, {}) if out else {}
check("1 count, a fake that breaks free after 8 s: it says BREAKS FREE, at 8.0-8.8 s", "BREAKS FREE" in (c.get("verdict") or "")
      and 8.0 <= (c.get("breakaway_s") or 0) <= 8.8 and stopped_clean(f) and out["rc"] == 0, c.get("verdict") or c.get("refused"))
check("and the wheels deliver the fake's 0.03 over 1-2 s, to within 0.02", abs(c.get("wheel_1_2", 9) - 0.03) <= .02, f"{c.get('wheel_1_2')}")
rows = (out["result"] or {}).get("rows", []) if out else []
check("both directions were held", sorted(r["dir"] for r in rows) == [-1, 1])
hold_w = [w for r in rows for w in f.writes if r["t0"] - 1e-9 <= w[0] <= r["t0"] + r["hold"] - .05]
n_cprs = 1 / S.COUNTS_PER_RADPS
check("the hold is a RAW command, exactly 1 count a wheel every write, not through the smoothing or the push",
      hold_w and all(abs(abs(w[1]) - n_cprs) < 1e-12 and abs(abs(w[2]) - n_cprs) < 1e-12 and w[1] * w[2] < 0 for w in hold_w), len(hold_w))
f = MG.GapFake(stuck={2: .145}, breakaway={})
out, txt, err = go(["long-hold", "--counts", "2", "--fake", "--fast", "--out", base("lh2")], f)
c = (out["result"] or {}).get("by_counts", {}).get(2, {}) if out else {}
check("2 counts, a fake that never breaks free: it says STAYS STUCK, and 0.145 is inside the sim's range",
      "STAYS STUCK" in (c.get("verdict") or "") and abs(c.get("wheel_1_2", 9) - .145) <= .02 and c.get("inside") is True and stopped_clean(f),
      c.get("verdict") or c.get("refused"))
f = MG.GapFake(stuck={}, breakaway={})
out, txt, err = go(["long-hold", "--counts", "3", "--fake", "--fast", "--out", base("lh3")], f)
c = (out["result"] or {}).get("by_counts", {}).get(3, {}) if out else {}
check("3 counts, a fake with no dead zone: it says TURNS FROM THE START", "TURNS FROM THE START" in (c.get("verdict") or "")
      and c.get("chassis_1_2", 0) >= .9 and stopped_clean(f), c.get("verdict") or c.get("refused"))
f = MG.GapFake(stuck={1: .30}, breakaway={})
out, txt, err = go(["long-hold", "--counts", "1", "--fake", "--fast", "--out", base("lh1b")], f)
c = (out["result"] or {}).get("by_counts", {}).get(1, {}) if out else {}
check("1 count delivering 0.30, outside the sim's 0.03-0.06: it says set DEAD_ZONE_PIVOT[0] to 0.30, to within 0.02",
      c.get("inside") is False and "set DEAD_ZONE_PIVOT[0] = " in (c.get("verdict") or "")
      and abs(c.get("proposed_dead_zone_pivot", 9) - .30) <= .02 and stopped_clean(f), c.get("verdict") or c.get("refused"))
f = MG.GapFake()
out, txt, err = go(["long-hold", "--counts", "1", "--hold", "3", "--fake", "--fast", "--out", base("lh_short")], f)
c = (out["result"] or {}).get("by_counts", {}).get(1, {}) if out else {}
check("a 3 s hold is too short to say anything about a long one: NO VERDICT", c.get("verdict") is None
      and "too short" in (c.get("refused") or "") and stopped_clean(f), c.get("refused"))

print("\n-- first-move")
f = MG.GapFake(rest_extra=0.18, rest_tau=5.0)
t_start = time.time()
out, txt, err = go(["first-move", "--fake", "--fast", "--out", base("fm")], f)
res = out["result"] if out else {}
print(f"      (the 2.5 minute default run took {time.time() - t_start:.1f} s on the simulated clock)")
med = res.get("medians", {})
lo_, hi_ = (min(med), max(med)) if med else (0, 0)
truth = (f.extra(hi_) - f.extra(lo_)) * 1e3
check(f"a fake whose start waits 0.18 x (1 - exp(-rest / 5 s)) longer: DEPENDS ON REST, by {truth:.0f} ms to within 40",
      res.get("depends") is True and abs(res.get("effect_first_ms", 9e9) - truth) <= 40 and stopped_clean(f) and out["rc"] == 0,
      f"{res.get('effect_first_ms')} {res.get('verdict') or res.get('refused')}")
check("in rest order (rank correlation over 0.9), and converted to 20 ms steps",
      res.get("spearman", 0) > .9 and res.get("extra_steps") == int(round(res.get("effect_first_ms", 0) / 20)))
check("and the motor shaft is late too, so it places the delay before the gearbox, where the fake has it",
      "before the gearbox" in (res.get("verdict") or ""), res.get("verdict"))
ac = [r for r in res.get("rows", []) if r["kind"] == "after_configure"]
check("the first move after configure is reported on its own, with the time since configure",
      len(ac) == 1 and ac[0]["rest_actual_s"] >= 6.0, str([r.get("rest_actual_s") for r in ac]))
f = MG.GapFake(rest_extra=0.0)
out, txt, err = go(["first-move", "--fake", "--fast", "--rest", "1,3,10,30", "--out", base("fm_flat")], f)
res = out["result"] if out else {}
check("a fake with no rest effect: DOES NOT DEPEND ON REST", res.get("depends") is False and abs(res.get("effect_first_ms", 9e9)) < 40
      and stopped_clean(f), f"{res.get('effect_first_ms')} {res.get('verdict') or res.get('refused')}")
f = MG.GapFake()
out, txt, err = go(["first-move", "--fake", "--fast", "--rest", "2,30", "--out", base("fm_thin")], f)
res = out["result"] if out else {}
check("two rest times are too few: NO VERDICT, and it says 3 are needed", res.get("verdict") is None
      and "3 are needed" in (res.get("refused") or "") and stopped_clean(f), res.get("refused"))
f = MG.GapFake()
out, txt, err = go(["first-move", "--fake", "--fast", "--rest", "2,5,10", "--quiet-rest", "--out", base("fm_quiet")], f)
gaps = [(f.writes[k], f.writes[k + 1][0] - f.writes[k][0]) for k in range(len(f.writes) - 1) if f.writes[k + 1][0] - f.writes[k][0] > .5]
check("--quiet-rest: six silent rests, and the last write before every silence is exactly zero",
      len(gaps) == 6 and all(w[1:] == (0.0, 0.0) for w, _ in gaps) and stopped_clean(f), str([(w[1:], round(g, 2)) for w, g in gaps]))

print("\n-- every way out stops the motors")
before = {s: signal.getsignal(s) for s in MG.SIGNALS}
sigs = ["SIGINT", "SIGTERM", "SIGHUP"]
for sg in sigs:
    if not hasattr(signal, sg):
        skip(f"{sg} in mid move stops the motors", "this platform has no SIGHUP (Windows); it runs on the Jetson and under WSL")
        continue
    f = MG.GapFake(fail=(sg, T0 + 8.3))
    out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base(f"stop_{sg}")], f)
    d_ = MG.load(base(f"stop_{sg}") + ".npz") if os.path.exists(base(f"stop_{sg}") + ".npz") else {}
    check(f"{sg} in mid move stops the motors, says so, and keeps what it had", err is None and stopped_clean(f) and out["rc"] == 1
          and "stopped early" in txt and "motors stopped and confirmed" in txt and d_ and d_["complete"] is False, txt[-300:])
check("the signal handlers are put back afterwards", all(signal.getsignal(s) == h for s, h in before.items()))
f = MG.GapFake(fail=("SIGINT", T0 + 1.5))
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("stop_countdown")], f)
check("Ctrl-C in the countdown: nothing moved, nothing saved", stopped_clean(f) and all(w[1:] == (0.0, 0.0) for w in f.writes)
      and "Nothing saved" in txt and not os.path.exists(base("stop_countdown") + ".npz"), txt[-200:])
f = MG.GapFake(fail=("SIGINT", T0 + 6 + 1 + 1 + .35 + 5))
out, txt, err = go(["first-move", "--fake", "--fast", "--rest", "20,25,30", "--out", base("stop_rest")], f)
check("Ctrl-C in the middle of a 25 s rest stops it there", stopped_clean(f) and "resting 25 s" in txt and "stopped early" in txt
      and out["rc"] == 1 and f.now() < T0 + 40, f"{f.now() - T0:.1f} s {txt[-200:]}")
f = MG.GapFake(fail=("oserror", T0 + 7.0))
out, txt, err = go(["long-hold", "--counts", "2", "--fake", "--fast", "--out", base("stop_bus")], f)
check("a bus error in mid move stops the motors and says it was the bus", err is None and stopped_clean(f) and "a bus error" in txt
      and out["rc"] == 1, txt[-200:])
f = MG.GapFake(fail=("runtime", T0 + 9.0))
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("stop_bug")], f)
check("any other error stops the motors first, and is then raised, not swallowed", isinstance(err, RuntimeError) and stopped_clean(f)
      and "motors stopped and confirmed" in txt and all(signal.getsignal(s) == h for s, h in before.items()), repr(err))
f = MG.GapFake(stop_ok=False)
out, txt, err = go(["long-hold", "--counts", "1", "--hold", "6", "--fake", "--fast", "--out", base("stop_unconfirmed")], f)
check("a stop the board does not confirm prints CUT THE MOTOR POWER", "CUT THE MOTOR POWER" in txt and out["stop_ok"] is False)
f = MG.GapFake(fail=("SIGINT", T0 + 7.5), signal_in_stop=signal.SIGINT)
out, txt, err = go(["reversal-straight", "--fake", "--fast", "--out", base("stop_twice")], f)
check("a second Ctrl-C while stopping cannot interrupt the stop", err is None and stopped_clean(f) and "while stopping" in txt
      and "motors stopped and confirmed" in txt, repr(err) + txt[-200:])

srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    srv.bind(("127.0.0.1", 8080))
    srv.listen(1)
except OSError:
    pass                         # something already holds :8080, which the refusal must catch all the same
p = subprocess.run([sys.executable, TOOL, "reversal-straight"], capture_output=True, text=True, cwd=ROOT, timeout=60)
check("it refuses to move beside the motor server, with the way out", p.returncode != 0 and "motor server is running" in p.stdout + p.stderr,
      (p.stdout + p.stderr)[-200:])
srv.close()

if POSIX:
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        q = subprocess.Popen([sys.executable, TOOL, "reversal-straight", "--fake", "--moves", "4", "--out", base(f"ext_{sg.name}")],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        time.sleep(7.5)
        q.send_signal(sg)
        o, _ = q.communicate(timeout=120)
        check(f"{sg.name} from outside, in mid move, real time: the motors stop", "motors stopped and confirmed" in o and "stopped early" in o
              and q.returncode == 1, o[-300:])
else:
    skip("SIGINT, SIGTERM and SIGHUP sent from another process", "Windows cannot send a POSIX signal to a process; the in-process ones above ran")

print(f"\n{N - len(FAILED)} of {N} passed" + (f", {len(SKIPPED)} skipped" if SKIPPED else ""))
if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("ALL PASS")
