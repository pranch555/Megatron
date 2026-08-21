"""Tests for startup_scan.PivotScan. Plain python, no torch, no ROS.

    python C:/Users/user/Downloads/simTankJetson_2026-08-18/simTankJetson/tests/test_startup_scan.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from startup_scan import PivotScan

MAX_WHEEL = 8.18
YAW_GAIN = 0.2583          # sim/tank_spec_sim.py, measured R^2 0.99993
DT = 1.0 / 33.0            # the deployed loop rate

PASS = 0


def ok(cond: bool, label: str, detail: str = "") -> None:
    global PASS
    if not cond:
        print(f"  FAIL  {label}  {detail}")
        raise SystemExit(1)
    PASS += 1
    print(f"  ok    {label}" + (f"   {detail}" if detail else ""))


def simulate(scan: PivotScan, coverage_fn, seconds: float = 30.0,
             start_yaw: float = 0.0):
    """Drive the scan with the yaw rate its own wheel command produces."""
    yaw, t = start_yaw, 0.0
    steps = 0
    while t < seconds and not scan.done:
        scan.update(yaw, t, coverage_fn(t))
        wl, wr = scan.wheels()
        w = YAW_GAIN * (wr - wl)
        yaw = math.atan2(math.sin(yaw + w * DT), math.cos(yaw + w * DT))
        t += DT
        steps += 1
    return t, steps


print("\n1. WHEEL COMMANDS")
s = PivotScan(MAX_WHEEL, throttle=0.30)
wl, wr = s.wheels()
ok(abs(abs(wl) - 0.30 * MAX_WHEEL) < 1e-9 and abs(abs(wr) - 0.30 * MAX_WHEEL) < 1e-9,
   "both wheels at exactly 30% of max", f"|wl|=|wr|={abs(wl):.3f} rad/s")
ok(wl < 0.0 < wr, "CCW pivot: left track back, right forward",
   f"wl={wl:+.2f} wr={wr:+.2f}")
w = YAW_GAIN * (wr - wl)
ok(w < 2.0, "yaw rate under the FAST-LIO ~2 rad/s divergence limit",
   f"{w:.2f} rad/s")
s2 = PivotScan(MAX_WHEEL, throttle=0.30, ccw=False)
wl2, wr2 = s2.wheels()
ok(wl2 > 0.0 > wr2, "ccw=False reverses the pivot direction")

print("\n1b. THE DEFAULT IS TWO TURNS IN ABOUT TEN SECONDS")
s = PivotScan(MAX_WHEEL)
t, _ = simulate(s, lambda t: 1.0)
ok(abs(s.rotation - 2.0 * 2.0 * math.pi) < 0.25,
   "default completes two full turns", f"{math.degrees(s.rotation):.0f} deg")
ok(9.0 <= t <= 11.5, "and it takes about 10 s at 30% throttle", f"{t:.1f} s")
ok(s.max_seconds > t + 5.0, "default timeout leaves margin over the nominal",
   f"timeout {s.max_seconds:g} s")

print("\n2. COMPLETION NEEDS ROTATION AND COVERAGE TOGETHER")
s = PivotScan(MAX_WHEEL, throttle=0.30, turns=1.0, coverage_target=0.70)
t, _ = simulate(s, lambda t: 0.90)          # coverage instantly high
ok(s.done and not s.timed_out, "completes when both conditions are met")
ok(s.rotation >= 2.0 * math.pi - 0.05, "but never before one full turn",
   f"rotation {math.degrees(s.rotation):.0f} deg in {t:.1f} s")

s = PivotScan(MAX_WHEEL, throttle=0.30, turns=1.0, coverage_target=0.70,
              max_seconds=20.0)
t, _ = simulate(s, lambda t: 0.90 if t >= 8.0 else 0.40)
ok(s.done and not s.timed_out and t >= 8.0,
   "keeps turning past 360 until coverage arrives", f"finished at {t:.1f} s")

print("\n3. TIMEOUT")
s = PivotScan(MAX_WHEEL, throttle=0.30, coverage_target=0.95, max_seconds=6.0)
t, _ = simulate(s, lambda t: 0.30)          # coverage never arrives
ok(s.done and s.timed_out, "gives up at max_seconds and flags it",
   f"stopped at {t:.1f} s")
ok(s.wheels() == (0.0, 0.0), "wheels read zero once done")

print("\n4. YAW WRAP AT +-PI")
s = PivotScan(MAX_WHEEL, throttle=0.30, turns=1.0, coverage_target=0.0)
simulate(s, lambda t: 1.0, start_yaw=3.0)   # crosses pi almost immediately
ok(abs(s.rotation - 2.0 * math.pi) < 0.25,
   "rotation accumulates cleanly through the wrap",
   f"{math.degrees(s.rotation):.0f} deg accumulated")

print("\n5. BAD INPUTS REFUSED")
for kw in ({"throttle": 0.0}, {"throttle": 1.5}, {"turns": 0.0},
           {"max_seconds": 0.0}):
    try:
        PivotScan(MAX_WHEEL, **kw)
        ok(False, f"accepted bad {kw}")
    except ValueError:
        ok(True, f"rejects {kw}")

print(f"\nALL {PASS} CHECKS PASSED")
