"""motor_symmetry_test.py - do the two tracks do what they are told?

Answers one question and nothing else: given the SAME command, do the left and
right tracks turn at the SAME speed, in BOTH directions?

Why this test exists. Reading the 2026-08-21 drive log backwards, the tank
could not hold a heading: it arced, over-corrected, and swung through +/-150
degrees while advancing 1.8 m in 34 seconds. The encoders in that log say the
right track reached only about a third of its commanded speed IN REVERSE while
the left reached 93%, which makes a pivot one way 95% effective and the other
way 46%. A control loop cannot settle against a gain that changes with the
direction of the turn.

But a drive log is inference. This measures it directly, with the policy, the
planner and the floor all removed from the picture.

  TRACKS IN THE AIR. Nothing here steers; both tracks are commanded together,
  so on the floor the tank would drive off. Prop it up.

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python motor_symmetry_test.py

  --floor        skip the tracks-in-the-air warning (you accept it will move)
  --max N        highest wheel speed to test, rad/s (default 6.0)
  --hold N       seconds to hold each command (default 2.0)

Reads nothing but the encoders. Writes nothing to disk. Stops the motors on
every exit path including Ctrl-C.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from motor_bridge import (DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM,
                          MotorBridge, load_config, open_smbus)
from motor_bridge import battery_state

SETTLE_S = 0.6          # let the board's speed loop reach the setpoint
SAMPLES = 8             # encoder reads averaged per command


def measure(br: MotorBridge, wl: float, wr: float, hold: float):
    """Command (wl, wr), wait for the loop to settle, return mean (l, r)."""
    br.set_wheel_speeds(wl, wr)
    time.sleep(SETTLE_S)
    br.read_wheel_speeds()                      # prime the differencer
    ls, rs = [], []
    dt = max(0.05, (hold - SETTLE_S) / SAMPLES)
    for _ in range(SAMPLES):
        time.sleep(dt)
        l, r = br.read_wheel_speeds()
        ls.append(l)
        rs.append(r)
    ls.sort()
    rs.sort()
    return ls[len(ls) // 2], rs[len(rs) // 2]    # median, ignores one bad read


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--max", type=float, default=6.0)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--bus", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config()
    bus_no = a.bus if a.bus is not None else int(cfg.get("i2c_bus", DEFAULT_BUS))
    addr = int(cfg.get("address", DEFAULT_ADDRESS))

    print(__doc__.split("\n\n")[0])
    print(f"\n  i2c bus {bus_no}, address 0x{addr:02x}")
    if not a.floor:
        print("\n  TRACKS IN THE AIR. Both tracks are commanded together, so on")
        print("  the floor the tank drives off. Pass --floor if that is what")
        print("  you want.")
        try:
            if input("\n  Tracks off the ground? [y/N] ").strip().lower() != "y":
                print("  aborted")
                return 1
        except (EOFError, KeyboardInterrupt):
            print("\n  aborted")
            return 1

    bus = open_smbus(bus_no)
    board = HiwonderEMM(bus, addr)
    br = MotorBridge(board, cfg)
    # Register 0x14 is VOLATILE and resets to "no motor" on every power cycle,
    # and with type 0 the board silently refuses to drive (CLAUDE.md 11.2).
    br.configure_board()

    mv = None
    try:
        mv = board.read_battery_mv()
    except Exception:                                          # noqa: BLE001
        pass
    if mv:
        _st, _msg = battery_state(mv / 1000.0)
        print(f"  battery {_msg}"
              + ("" if _st == "ok" else f"   <-- {_st.upper()}"))

    speeds = [s for s in (2.0, 4.0, 6.0, 8.0) if s <= a.max + 1e-9]
    rows = []
    try:
        for sp in speeds:
            for sign, label in ((+1.0, "forward"), (-1.0, "reverse")):
                cmd = sign * sp
                l, r = measure(br, cmd, cmd, a.hold)
                br.set_wheel_speeds(0.0, 0.0)
                time.sleep(0.4)
                rows.append((label, cmd, l, r))
                lr = l / cmd if abs(cmd) > 1e-6 else float("nan")
                rr = r / cmd if abs(cmd) > 1e-6 else float("nan")
                print(f"    {label:7s} {cmd:+5.1f} rad/s ->  "
                      f"left {l:+6.2f} ({lr:4.2f})   "
                      f"right {r:+6.2f} ({rr:4.2f})   "
                      f"mismatch {abs(l) - abs(r):+6.2f} rad/s")
    finally:
        br.stop()
        board.stop()

    # ---------------------------------------------------------------- verdict
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)

    def worst(label):
        got = [(abs(l) / abs(c), abs(r) / abs(c)) for lb, c, l, r in rows
               if lb == label and abs(c) > 1e-6]
        if not got:
            return None
        return (min(g[0] for g in got), min(g[1] for g in got))

    bad = False
    for label in ("forward", "reverse"):
        w = worst(label)
        if w is None:
            continue
        print(f"  {label}: worst tracking  left {w[0]:.2f}  right {w[1]:.2f}"
              "   (1.00 = does what it is told)")
        if min(w) < 0.75:
            bad = True

    mism = [(lb, c, abs(l) - abs(r)) for lb, c, l, r in rows]
    worst_m = max(mism, key=lambda t: abs(t[2])) if mism else None
    if worst_m:
        lb, c, m = worst_m
        rel = abs(m) / max(abs(c), 1e-6)
        print(f"  largest left/right mismatch: {m:+.2f} rad/s at {c:+.1f} "
              f"{lb} ({rel * 100:.0f}% of the command)")
        if rel > 0.10:
            bad = True

    print()
    if bad:
        print("  THE TRACKS DO NOT MATCH. Fix this before touching the policy:")
        print("  no controller can hold a heading when the same command means")
        print("  two different speeds. Check, in this order:")
        print("    1. does the weak side spin visibly slower? -> motor or its")
        print("       driver channel, likely one direction of the H-bridge")
        print("    2. does it spin correctly but READ low? -> encoder, which")
        print("       also breaks the board's own closed loop")
        print("    3. track tension, debris, a binding sprocket - but that")
        print("       normally costs you both directions, not one")
    else:
        print("  The tracks match within 10% and both follow their command.")
        print("  The drivetrain is not what is stopping it driving straight;")
        print("  the next suspect is the policy and how it was trained.")
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n  interrupted - motors stopped")
        sys.exit(1)
