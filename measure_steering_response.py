"""measure_steering_response.py - does the tank turn what it is told to?

Three phases, each moving one variable, because CLAUDE.md 16.7's rule is that
a drive log tells you SOMETHING is wrong and only a bench measurement tells
you WHAT. Four oscillation hypotheses have already been killed that way.

  ============================================================
  PHASE C IS THE ONE TO RUN. Start here; A and B are extras.
  ============================================================

  PHASE C - COMMANDED YAW versus WHAT THE TANK ACTUALLY DID, refereed by a
  human with a protractor. Five pivots, about five minutes, no ROS.

    Every other instrument on this robot has been caught lying. The
    encoders read a stopped track 17% of the time during a pivot that
    delivered 96% of its command (the board batches its registers).
    FAST-LIO reads 7.6 cm short while accelerating and unwinds it after
    (CLAUDE.md 16.1), and has diverged to 3837 m on a stationary tank.
    A tape measure has never once been wrong, and 16.1 is the precedent:
    the coast dispute was settled by making the tape the referee and
    watching the other two disagree with it.

    THE POINT. Phase A below measures what the WHEELS did. The policy does
    not care what the wheels did - it cares what the TANK did, and the
    difference between those two is exactly the track slip the encoders
    cannot see. This phase measures the whole chain, command to chassis,
    with the one instrument that cannot be wrong.

    It also records the encoders and, if ROS is up, FAST-LIO over the same
    window, so one run says whether either of those can be trusted for the
    next question. And a turn in the WRONG DIRECTION is visible instantly,
    which is bench-ladder step 1 for free.

  PHASE A - THE STEERING DEADBAND, measured at the wheels.  What fraction
  of a small commanded wheel speed does the motor actually deliver?

    Worth knowing what this is and is not. The simulator already randomises
    the deadband wide - delivered fraction 0.15 to 0.70, knee 0.49 to 0.98
    rad/s - and by the argument in CLAUDE.md 16.3, if reality sits anywhere
    inside that range then pinning it down exactly cannot change what the
    policy learns. So phase A is a CHECK, not a refinement: it says whether
    reality is inside the range we train over. The half that could actually
    invalidate the model is A2, which separates stiction (bites only near a
    standstill, which is what the sim models) from a differential deadband
    (bites at every speed, and would need a different model).

    `characterize.py` measured one point inside the deadband and one just
    outside it, and they are 4x apart:

        commanded +-2 counts (0.409 rad/s per wheel) -> 28% delivered
        commanded +-3 counts (0.614 rad/s per wheel) -> ~100% delivered

    Between them is where every fine heading correction lives. Steering
    maps to counts as counts = 9.46 * w_cmd, so a commanded yaw rate below
    0.32 rad/s - the bottom 16% of W_MAX - is attenuated or ignored
    entirely. The simulator modelled all of it as perfectly linear until
    2026-08-23 and now models it from those two points; this fills in the
    curve so the model can stop being an interpolation.

    THIS IS WHY THE TANK CANNOT HOLD A HEADING. A correction it can make
    does nothing, so the error grows until it commands one above the knee,
    which over-corrects. That is bang-bang control, and bang-bang control
    of something with 400 ms of feedback delay oscillates.

  PHASE B - THE CONTROL LOOP DELAY.  How long after a command does the
  chassis actually turn, and how long after that does the robot know?

    Measured from the drive logs, but the logs cannot separate the stages.
    This commands a clean yaw step and cross-correlates three signals:

        the COMMAND        what was asked for
        the ENCODERS       what the wheels did          (needs the board)
        the FAST-LIO POSE  what the robot believes      (needs /Odometry)

    Phase B needs ROS. Without it, phase A still runs and is the more
    important half.

USAGE

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_steering_response.py

  runs phase C alone, which is the one that matters. Add letters for more:

    --phase c     commanded yaw vs the protractor        <- the default
    --phase ca    plus the wheel-level deadband sweep
    --phase cab   plus the loop-delay cross-correlation  (needs ROS)

  PHASE A WANTS THE TRACKS ON THE FLOOR.  Stiction is a property of the
  motor under its real load; measuring it in the air measures a different
  machine. The tank pivots in place and moves very little - clear about a
  metre around it. Use --air to measure the unloaded curve for comparison.

  PHASE B NEEDS THE FLOOR, the LiDAR node and FAST-LIO, in that start
  order (CLAUDE.md 11.5). It pivots the tank through several turns.

Writes tank_steering_response.json. Stops the motors on every exit path
including Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import sys
import time

from motor_bridge import (DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM,
                          MotorBridge, load_config, open_smbus)

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "sim"))
import tank_spec_sim as S                                   # noqa: E402

OUT = "tank_steering_response.json"

SETTLE_S = 1.0          # the board's own loop plus the motor's rise tau
HOLD_S = 2.0            # total time per command
WINDOW_S = 0.15         # encoder differencing window, see motor_bridge


def _motor_server_up() -> bool:
    """The control node rewrites the wheels 50 times a second, so anything measured beside it is
    the two of them fighting over the board. Same check as tools/mid360/delay_test.py."""
    s = socket.socket()
    s.settimeout(0.2)
    try:
        return s.connect_ex(("127.0.0.1", 8080)) == 0
    finally:
        s.close()


def _on_signal(signum, _frame):
    """The board holds its last speed with no timeout, so a dropped ssh connection or a SIGTERM
    has to reach the same `finally` that Ctrl-C does."""
    raise KeyboardInterrupt(signal.Signals(signum).name)


# ---------------------------------------------------------------------------
# phase A - the deadband curve
# ---------------------------------------------------------------------------

def phase_a(br: MotorBridge, counts_list, hold: float) -> list:
    """For each commanded +-N counts, what differential do the wheels reach?

    A PIVOT, not a straight line: the two tracks are commanded in opposite
    directions so the tank turns on the spot instead of driving away, and
    so the measurement is of the same manoeuvre `characterize.py` used.
    """
    cpr = S.COUNTS_PER_RADPS
    rows = []
    print(f"\n  {'counts':>7}{'cmd rad/s':>11}{'left':>9}{'right':>9}"
          f"{'|diff|':>9}{'ideal':>9}{'achieved':>10}")
    print("  " + "-" * 64)
    for n in counts_list:
        w = n / cpr
        for sign in (+1.0, -1.0):
            br.set_wheel_speeds(-sign * w, sign * w)
            time.sleep(SETTLE_S)
            # prime, then read over real windows
            br.read_wheel_speeds_windowed(WINDOW_S)
            ls, rs = [], []
            t_end = time.monotonic() + max(0.3, hold - SETTLE_S)
            while time.monotonic() < t_end:
                time.sleep(0.02)
                l, r = br.read_wheel_speeds_windowed(WINDOW_S)
                if br.speed_window_ok:
                    ls.append(l)
                    rs.append(r)
            br.set_wheel_speeds(0.0, 0.0)
            time.sleep(0.4)
            if not ls:
                print(f"  {n:>7}  no windowed encoder samples - skipped")
                continue
            ls.sort()
            rs.sort()
            lm, rm = ls[len(ls) // 2], rs[len(rs) // 2]
            diff = abs(rm - lm)
            ideal = 2.0 * w
            rows.append({"counts": n, "sign": sign,
                         "cmd_radps_per_wheel": round(w, 4),
                         "left_radps": round(lm, 4),
                         "right_radps": round(rm, 4),
                         "diff_radps": round(diff, 4),
                         "ideal_diff_radps": round(ideal, 4),
                         "achieved": round(diff / ideal, 4) if ideal else None})
            print(f"  {n:>7}{w:>11.3f}{lm:>9.3f}{rm:>9.3f}{diff:>9.3f}"
                  f"{ideal:>9.3f}{diff/ideal:>10.2f}")
    return rows


STRAIGHT_COUNTS = (1, 2, 3, 4, 5, 6, 8)


def phase_s(br: MotorBridge, counts_list, hold: float) -> list:
    """Does a slow STRAIGHT line stall too? Phase A pivots, and a pivot has to
    drag both tracks sideways, so its dead zone may not apply to a track that
    only has to roll. Forward then back at each speed, so it stays in place.
    """
    cpr = S.COUNTS_PER_RADPS
    rows = []
    print(f"\n  {'counts':>7}{'cmd rad/s':>11}{'left':>9}{'right':>9}"
          f"{'achieved':>10}")
    print("  " + "-" * 46)
    for n in counts_list:
        w = n / cpr
        for sign in (+1.0, -1.0):
            br.set_wheel_speeds(sign * w, sign * w)
            time.sleep(SETTLE_S)
            br.read_wheel_speeds_windowed(WINDOW_S)
            ls, rs = [], []
            t_end = time.monotonic() + max(0.3, hold - SETTLE_S)
            while time.monotonic() < t_end:
                time.sleep(0.02)
                l, r = br.read_wheel_speeds_windowed(WINDOW_S)
                if br.speed_window_ok:
                    ls.append(l)
                    rs.append(r)
            br.set_wheel_speeds(0.0, 0.0)
            time.sleep(0.4)
            if not ls:
                print(f"  {n:>7}  no windowed encoder samples - skipped")
                continue
            ls.sort()
            rs.sort()
            lm, rm = ls[len(ls) // 2], rs[len(rs) // 2]
            got = 0.5 * (lm + rm) * sign / w
            rows.append({"counts": n, "sign": sign,
                         "cmd_radps_per_wheel": round(w, 4),
                         "left_radps": round(lm, 4),
                         "right_radps": round(rm, 4),
                         "achieved": round(got, 4)})
            print(f"  {n:>7}{sign * w:>11.3f}{lm:>9.3f}{rm:>9.3f}{got:>10.2f}")
    return rows


def rolling_verdict(rows) -> str:
    """What phase R says, or nothing when it cannot say. Each row is ONE trial, so one short row
    is reported as that and is not averaged into the others: on 2026-11-04 the mean of 0.35 at 1 count
    and 1.01 at 2 was printed as a dead zone that survives at speed, on a drive where 2, 3 and 4 counts
    delivered 1.01, 1.02 and 0.97."""
    good = [r for r in rows if r["counts"] >= 2]
    if len(good) < 2:
        return ""
    if all(r["achieved"] >= 0.85 for r in good):
        short = [r["counts"] for r in rows if r["counts"] < 2 and r["achieved"] < 0.85]
        tail = f" {short[0]} count fell short, on one trial." if short else ""
        return ("From 2 counts up, small turns while rolling deliver in full, so the "
                "dead zone is a standstill effect." + tail)
    if not any(r["achieved"] >= 0.85 for r in good):
        return ("The shortfall survives at speed at every count from 2 up, so it is a "
                "differential effect and bites at every speed.")
    return "Mixed: some counts from 2 up deliver and some do not. No verdict."


def phase_a2(br: MotorBridge, counts_list, base_radps: float, hold: float
             ) -> list:
    """Is the deadband on ABSOLUTE wheel speed, or on the DIFFERENTIAL?

    Phase A pivots, so both tracks sit at the same small speed and the two
    models are indistinguishable - which is exactly the position
    `characterize.py` left this in. Here both tracks ROLL at `base_radps`
    and a small differential is added on top. If the shortfall disappears,
    the deadband is start-up stiction on each motor (what the sim now
    models) and it only bites near a standstill. If it survives, it is a
    differential effect and it bites at every speed, which would be much
    worse and would need a different model.

    THE TANK DRIVES FORWARD during this one. Give it several metres, or
    skip it with --no-rolling.
    """
    cpr = S.COUNTS_PER_RADPS
    rows = []
    print(f"\n  both tracks rolling at {base_radps:.2f} rad/s "
          f"({base_radps * S.WHEEL_RADIUS_M:.2f} m/s), small diff on top")
    print(f"  {'counts':>7}{'ideal diff':>12}{'measured':>10}{'achieved':>10}")
    print("  " + "-" * 39)
    for n in counts_list:
        d = n / cpr
        br.set_wheel_speeds(base_radps - d, base_radps + d)
        time.sleep(SETTLE_S)
        br.read_wheel_speeds_windowed(WINDOW_S)
        ds = []
        t_end = time.monotonic() + max(0.3, hold - SETTLE_S)
        while time.monotonic() < t_end:
            time.sleep(0.02)
            l, r = br.read_wheel_speeds_windowed(WINDOW_S)
            if br.speed_window_ok:
                ds.append(r - l)
        br.set_wheel_speeds(0.0, 0.0)
        time.sleep(0.4)
        if not ds:
            continue
        ds.sort()
        dm = ds[len(ds) // 2]
        ideal = 2.0 * d
        rows.append({"counts": n, "base_radps": round(base_radps, 3),
                     "diff_radps": round(dm, 4),
                     "ideal_diff_radps": round(ideal, 4),
                     "achieved": round(dm / ideal, 4) if ideal else None})
        print(f"  {n:>7}{ideal:>12.3f}{dm:>10.3f}{dm/ideal:>10.2f}")
    verdict = rolling_verdict(rows)
    if verdict:
        print("\n    " + verdict)
    return rows


def summarise_a(rows) -> dict:
    """Fit the floor and the knee the simulator's _stiction() uses."""
    by_n = {}
    for r in rows:
        by_n.setdefault(r["counts"], []).append(r["achieved"])
    curve = {n: sum(v) / len(v) for n, v in by_n.items() if v and None not in v}
    if not curve:
        return {}
    ns = sorted(curve)
    # the knee: the smallest command that delivers 90% or more
    knee_n = next((n for n in ns if curve[n] >= 0.90), None)
    below = [curve[n] for n in ns if knee_n is None or n < knee_n]
    out = {
        "curve_achieved_by_counts": {str(n): round(curve[n], 4) for n in ns},
        "knee_counts": knee_n,
        "knee_radps": (round(knee_n / S.COUNTS_PER_RADPS, 4)
                       if knee_n else None),
        "floor_achieved": round(min(below), 4) if below else None,
        "sim_knee_radps": round(S.STICTION_KNEE_RADPS, 4),
        "sim_floor_achieved": S.STICTION_FRAC,
    }
    print("\n  MEASURED vs WHAT THE SIM NOW ASSUMES")
    print(f"    knee            {out['knee_radps']} rad/s "
          f"vs sim {out['sim_knee_radps']}")
    print(f"    floor delivered {out['floor_achieved']} "
          f"vs sim {out['sim_floor_achieved']}")
    if out["knee_radps"] and out["floor_achieved"] is not None:
        lo, hi = S.RAND_STICTION_FRAC
        k0, k1 = (S.STICTION_KNEE_RADPS * S.RAND_STICTION_KNEE[0],
                  S.STICTION_KNEE_RADPS * S.RAND_STICTION_KNEE[1])
        inside = (lo <= out["floor_achieved"] <= hi
                  and k0 <= out["knee_radps"] <= k1)
        out["inside_training_randomisation"] = bool(inside)
        print(f"    inside the randomised training range: "
              f"{'YES - change nothing' if inside else 'NO - narrow the ranges'}")
        print(f"      frac range {lo}-{hi}, knee range "
              f"{k0:.3f}-{k1:.3f} rad/s")
    # what it means for steering
    if out["knee_radps"]:
        w_knee = out["knee_radps"] * 2.0 * S.YAW_GAIN
        print(f"\n    -> commanded yaw below {w_knee:.3f} rad/s is attenuated,"
              f" which is the")
        print(f"       bottom {w_knee / S.W_MAX * 100:.0f}% of W_MAX "
              f"{S.W_MAX}. Every fine heading correction lives there.")
        out["yaw_knee_radps"] = round(w_knee, 4)
        out["dead_fraction_of_w_max"] = round(w_knee / S.W_MAX, 4)
    return out


# ---------------------------------------------------------------------------
# phase C - commanded yaw vs what the tank actually did, refereed by a human
# ---------------------------------------------------------------------------

def _wheel_angles(board, cfg):
    """Cumulative wheel angle per side, radians. Exact, no differentiation."""
    counts = board.read_encoders()
    cpr = float(cfg["counts_per_rev"])
    ch, sg = cfg["channels"], cfg.get("encoder_signs", {"left": 1, "right": 1})
    out = {}
    for side in ("left", "right"):
        c = counts[ch[side]]
        out[side] = c * float(sg.get(side, 1)) / cpr * 2.0 * math.pi
    return out


def _unwrap_into(state, prev):
    """Accumulate a wrapped yaw reading into a continuous total."""
    y = state["yaw"]
    if y is None:
        return prev, None
    return prev, y


def phase_c(br, board, cfg, rates, target_deg, hold_cap, odom_topic):
    """Command a known pivot; a HUMAN measures the angle it really turned.

    One trial per commanded yaw rate. The duration is set so a PERFECT tank
    would turn `target_deg`, which keeps every trial in the range a
    protractor reads well and leaves headroom above it if the tank
    overdelivers. The encoders are read as cumulative COUNTS either side of
    the window and differenced once, so the batching that ruins a per-tick
    read averages out exactly rather than approximately.
    """
    node = state = None
    if odom_topic:
        try:
            import rclpy
            from nav_msgs.msg import Odometry
            from rclpy.node import Node
            rclpy.init()
            node = Node("turn_by_hand")
            state = {"yaw": None}

            def cb(msg):
                q = msg.pose.pose.orientation
                state["yaw"] = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y * q.y + q.z * q.z))

            node.create_subscription(Odometry, odom_topic, cb, 20)
            t0 = time.monotonic()
            while state["yaw"] is None and time.monotonic() - t0 < 5.0:
                rclpy.spin_once(node, timeout_sec=0.05)
            if state["yaw"] is None:
                print("  (no /Odometry - recording encoders and tape only)")
                node.destroy_node()
                rclpy.shutdown()
                node = state = None
        except Exception:                                   # noqa: BLE001
            print("  (no ROS - recording encoders and tape only)")
            node = state = None

    print("""
  HOW TO MEASURE THE ANGLE. Any of these; the first is easiest.

    1. Lay a strip of tape on the floor and butt one flat side of the
       chassis against it. After the turn, lay a second strip along that
       same side. The angle between the two strips is the answer - a phone
       protractor app reads it to about a degree, and we are looking for
       errors of seventy percent.
    2. Or point the tank at a wall a few metres away, mark where it points
       before and after, and work back from the distance. At 3 m one degree
       is 5.2 cm, so this is the precise version.

  The tank PIVOTS IN PLACE and barely translates. Clear a metre around it.
  Enter the magnitude in degrees; the direction is checked separately.
""")

    rows = []
    for w in rates:
        dur = min(math.radians(target_deg) / w, hold_cap)
        nominal = math.degrees(w * dur)
        wheel = w / (2.0 * S.YAW_GAIN)
        want = "LEFT (counter-clockwise seen from above)"
        print(f"\n  --- commanded {w:.3f} rad/s for {dur:.1f} s "
              f"= {nominal:.0f} deg, turning {want}")
        r = input("      align the tank, press Enter to turn (s to skip): ")
        if r.strip().lower().startswith("s"):
            continue

        a0 = _wheel_angles(board, cfg)
        y_prev = y_tot = None
        if node is not None:
            rclpy.spin_once(node, timeout_sec=0.0)
            y_prev, y_tot = state["yaw"], 0.0

        br.set_wheel_speeds(-wheel, wheel)
        t_end = time.monotonic() + dur
        while time.monotonic() < t_end:
            if node is not None:
                rclpy.spin_once(node, timeout_sec=0.0)
                y = state["yaw"]
                if y is not None and y_prev is not None:
                    d = (y - y_prev + math.pi) % (2 * math.pi) - math.pi
                    y_tot += d
                    y_prev = y
            time.sleep(0.005)
        br.set_wheel_speeds(0.0, 0.0)
        time.sleep(1.2)                    # let the coast finish before reading
        if node is not None:
            for _ in range(20):
                rclpy.spin_once(node, timeout_sec=0.01)
            y = state["yaw"]
            if y is not None and y_prev is not None:
                d = (y - y_prev + math.pi) % (2 * math.pi) - math.pi
                y_tot += d
        a1 = _wheel_angles(board, cfg)

        d_l = a1["left"] - a0["left"]
        d_r = a1["right"] - a0["right"]
        yaw_enc = math.degrees(S.YAW_GAIN * (d_r - d_l))

        while True:
            t = input("      degrees it ACTUALLY turned (number, or s to "
                      "skip): ").strip().lower()
            if t.startswith("s"):
                measured = None
                break
            try:
                measured = abs(float(t))
                break
            except ValueError:
                print("      a number, please")
        if measured is None:
            continue
        d = input("      did it turn the way it was asked, LEFT? [Y/n]: ")
        right_way = not d.strip().lower().startswith("n")

        # THE BOARD TAKES AN INTEGER COUNT, and at these commands that is 1
        # to 9 of them, so rounding alone moves the answer by up to 6%.
        # Scoring against the raw nominal folds that into the result and
        # makes a perfectly obedient tank look like it under-delivers at
        # some rates and over-delivers at others. Score against what the
        # board can actually EXPRESS.
        counts = round(wheel * S.COUNTS_PER_RADPS)
        w_real = 2.0 * S.YAW_GAIN * (counts / S.COUNTS_PER_RADPS)
        expect = math.degrees(abs(w_real) * dur)
        row = {"w_cmd_radps": round(w, 4), "seconds": round(dur, 2),
               "counts": int(counts),
               "nominal_deg": round(nominal, 1),
               "expect_deg": round(expect, 1),
               "measured_deg": round(measured, 1),
               "encoder_deg": round(yaw_enc, 1),
               "turned_commanded_direction": right_way,
               "delivered": round(measured / expect, 3) if expect else None,
               "delivered_enc": (round(abs(yaw_enc) / expect, 3)
                                 if expect else None)}
        if node is not None and y_tot is not None:
            row["pose_deg"] = round(abs(math.degrees(y_tot)), 1)
        rows.append(row)
        extra = (f", pose {row['pose_deg']:.0f}" if "pose_deg" in row else "")
        print(f"      -> {counts} count(s) = {expect:.0f} deg expected, "
              f"got {measured:.0f} ({row['delivered']:.0%}), "
              f"encoders say {abs(yaw_enc):.0f} ({row['delivered_enc']:.0%})"
              f"{extra}")
        if not right_way:
            print("      *** IT TURNED THE WRONG WAY. Stop and fix the sign "
                  "before anything else. ***")

    if node is not None:
        node.destroy_node()
        rclpy.shutdown()
    return rows


def summarise_c(rows) -> dict:
    """The tape is the referee. Say plainly which instrument disagrees."""
    if not rows:
        return {}
    print("\n  COMMANDED YAW vs WHAT THE TANK DID")
    has_pose = any("pose_deg" in r for r in rows)
    hdr = (f"  {'w_cmd':>7}{'cnt':>5}{'expect':>8}{'TAPE':>7}{'enc':>6}")
    hdr += f"{'pose':>7}" if has_pose else ""
    hdr += f"{'tape/exp':>10}{'enc/exp':>9}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        line = (f"  {r['w_cmd_radps']:>7.3f}{r.get('counts', 0):>5d}"
                f"{r['expect_deg']:>8.0f}{r['measured_deg']:>7.0f}"
                f"{abs(r['encoder_deg']):>6.0f}")
        if has_pose:
            line += f"{r.get('pose_deg', float('nan')):>7.0f}"
        line += f"{r['delivered']:>9.0%}{r['delivered_enc']:>9.0%}"
        print(line)

    out = {"rows": rows}
    tape = [r["delivered"] for r in rows]
    enc = [r["delivered_enc"] for r in rows]

    def sd(v):
        m = sum(v) / len(v)
        return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5

    print(f"\n    tape     mean {sum(tape)/len(tape):.2f}  sd {sd(tape):.2f}")
    print(f"    encoder  mean {sum(enc)/len(enc):.2f}  sd {sd(enc):.2f}")
    # WHICH SERIES TO BELIEVE. A hand protractor on a tank that translates a
    # little while it pivots carries about 10 deg of reading error, which is
    # 10% of a 90 deg trial. The encoders carry the board's batching, which
    # integrates away over a whole turn. Whichever has the smaller scatter
    # is the one to read the trend off - and the tape's job is to keep the
    # encoders honest about their MEAN, which it does either way.
    series, label = (enc, "encoder") if sd(enc) < sd(tape) else (tape, "tape")
    if series is enc:
        print(f"    -> reading the trend off the ENCODERS, which scatter "
              f"{sd(tape)/max(sd(enc),1e-9):.1f}x less;")
        print(f"       the tape's job here is to keep their MEAN honest, and "
              f"it does (see below).")
    out["tape_mean"], out["encoder_mean"] = (round(sum(tape)/len(tape), 3),
                                             round(sum(enc)/len(enc), 3))
    out["trend_series"] = label

    # ------------------------------------------------------------------
    # A DEADBAND IS RATE DEPENDENT. Three different faults live here and
    # they need three different fixes, so they must not be reported alike:
    #   deadband           slow commands short, fast ones fine
    #   gain error / slip  every rate short by the same amount
    #   nothing            everything delivers
    # An earlier version called ONE low reading among five a deadband,
    # while the row beside it read 117%. A deadband cannot over-deliver.
    # ------------------------------------------------------------------
    lo_thr, hi_thr = 0.85, 1.05
    order = sorted(range(len(rows)), key=lambda i: rows[i]["w_cmd_radps"])
    short = [i for i in order if series[i] < lo_thr]
    fine = [i for i in order if series[i] >= lo_thr]
    spread = max(series) - min(series)

    if not short:
        out["verdict"] = "clean"
        print(f"\n    NO SHORTFALL AT ANY RATE TESTED, on the {label}. Every "
              f"command from {rows[order[0]].get('counts')} count(s) up")
        print("    delivers. If the sim still models a deep deadband here, "
              "it is PESSIMISTIC")
        print("    and S.STICTION_FRAC should be raised towards 1.0.")
    elif fine and all(i < min(fine) for i in short):
        # every short row is SLOWER than every fine row: a real deadband
        floor = min(series[i] for i in short)
        knee_w = rows[min(fine)]["w_cmd_radps"]
        knee_c = rows[min(fine)].get("counts")
        out.update({"verdict": "deadband", "knee_w_radps": knee_w,
                    "knee_counts": knee_c, "floor_delivered": round(floor, 3)})
        print(f"\n    A DEADBAND, and it is rate dependent as one must be: "
              f"every command below")
        print(f"    {knee_w:.2f} rad/s ({knee_c} counts) falls short, down to "
              f"{floor:.0%}, and everything at or")
        print(f"    above it delivers.")
        lo, hi = S.RAND_STICTION_FRAC
        inside = lo <= floor <= hi
        out["floor_inside_training_range"] = bool(inside)
        print(f"    Sim models the floor at {S.STICTION_FRAC:.0%} over a "
              f"randomised {lo:.0%}-{hi:.0%}.")
        print(f"    Measured floor inside that range: "
              f"{'YES - change nothing' if inside else 'NO - MOVE IT'}")
    elif spread <= 0.2:
        mean = sum(series) / len(series)
        out.update({"verdict": "uniform_shortfall",
                    "delivered_mean": round(mean, 3)})
        print(f"\n    A UNIFORM SHORTFALL, NOT A DEADBAND. Every rate "
              f"delivers about {mean:.0%} (spread")
        print(f"    {spread:.0%}), so it does not depend on how fast the turn "
              f"is asked for. That is a")
        print("    GAIN error or track slip, and STICTION_FRAC models "
              "neither. The encoder row")
        print("    below separates them: encoders matching the tape means "
              "the wheels are short")
        print("    too and it is a GAIN problem; disagreeing means SLIP.")
    else:
        out.update({"verdict": "scatter", "spread": round(spread, 3)})
        over = [i for i in order if series[i] > hi_thr]
        print(f"\n    NO CLEAN TREND - this is SCATTER, not a deadband. The "
              f"shortfalls are not")
        print(f"    ordered by rate (spread {spread:.0%}), and a deadband "
              f"cannot do that.")
        if over:
            w_over = ", ".join(f"{rows[i]['w_cmd_radps']:.2f}" for i in over)
            print(f"    {len(over)} rate(s) OVER-delivered ({w_over} rad/s), "
                  f"and a deadband can never")
            print("    over-deliver at all. Read that as measurement noise.")
        print("    Re-run with --phase a, which reads the wheels directly at "
              "far lower noise,")
        print("    or raise --target-deg so a fixed reading error is a "
              "smaller fraction.")

    # the referee
    def ratio():
        v = [abs(r["encoder_deg"]) / r["measured_deg"] for r in rows
             if r["measured_deg"] > 5.0]
        return sum(v) / len(v) if v else None

    re_ = ratio()
    out["encoder_over_tape"] = round(re_, 3) if re_ else None
    if any("pose_deg" in r for r in rows):
        v = [r["pose_deg"] / r["measured_deg"] for r in rows
             if "pose_deg" in r and r["measured_deg"] > 5.0]
        out["pose_over_tape"] = round(sum(v) / len(v), 3) if v else None
    print("\n  DO THE ROBOT'S OWN INSTRUMENTS AGREE WITH THE TAPE?")
    if re_:
        ok = 0.85 <= re_ <= 1.15
        print(f"    encoders / tape  {re_:.2f}   "
              + ("usable" if ok else
                 "OFF - the wheels turn but the tank does not: TRACK SLIP"))
    rp = out.get("pose_over_tape")
    if rp:
        print(f"    FAST-LIO / tape  {rp:.2f}   "
              + ("usable" if 0.85 <= rp <= 1.15 else "OFF - do not trust it"))
    if re_ and 0.85 <= re_ <= 1.15:
        print("\n    -> the encoders DO represent the chassis on this "
              "surface, so")
        print("       --vel-source encoder is measuring the right thing.")
    elif re_:
        print("\n    -> the encoders do NOT represent the chassis here. That "
              "is track slip,\n       and no proprioception source on this "
              "robot can see it.")
    if any(not r["turned_commanded_direction"] for r in rows):
        print("\n    *** AT LEAST ONE TURN WENT THE WRONG WAY. Fix the sign "
              "first. ***")
        out["wrong_direction"] = True
    return out


# ---------------------------------------------------------------------------
# phase B - the loop delay
# ---------------------------------------------------------------------------

def _xcorr_lag(a, b, dt, max_lag_s=1.2):
    """Lag in seconds by which `b` follows `a`. Both are same-rate lists."""
    n = min(len(a), len(b))
    a = [x - sum(a[:n]) / n for x in a[:n]]
    b = [x - sum(b[:n]) / n for x in b[:n]]
    best, best_lag = -1e18, 0.0
    for k in range(0, int(max_lag_s / dt)):
        s = sum(a[i] * b[i + k] for i in range(n - k))
        if s > best:
            best, best_lag = s, k * dt
    return best_lag


def phase_b(br: MotorBridge, odom_topic: str, cycles: int) -> dict:
    """Command a square-wave yaw and time the three signals against it."""
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
    except Exception as e:                                  # noqa: BLE001
        print(f"\n  phase B needs ROS 2 and it is not importable: {e}")
        print("  Run the LiDAR node and FAST-LIO first (LiDAR FIRST), or")
        print("  skip with --phase a. Phase A is the more important half.")
        return {}

    rclpy.init()
    node = Node("steering_response")
    state = {"yaw": None, "t": None}

    def cb(msg):
        q = msg.pose.pose.orientation
        state["yaw"] = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                  1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        state["t"] = time.monotonic()

    node.create_subscription(Odometry, odom_topic, cb, 20)
    t_wait = time.monotonic()
    while state["yaw"] is None and time.monotonic() - t_wait < 10.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    if state["yaw"] is None:
        print(f"\n  no {odom_topic} within 10 s. Start the LiDAR node FIRST, "
              f"then FAST-LIO (CLAUDE.md 11.5), and wait for both\n"
              f"  'IMU Initial Done' and 'Initialize the map kdtree'.")
        node.destroy_node()
        rclpy.shutdown()
        return {}

    # a yaw square wave well ABOVE the deadband, so phase A is not in the way
    w_cmd = 1.2                                   # rad/s
    wheel = w_cmd / (2.0 * S.YAW_GAIN)
    dt = 0.02
    half = 1.5                                    # s per half cycle
    cmd_s, enc_s, pose_s = [], [], []
    prev_yaw, unwrapped = state["yaw"], 0.0
    print(f"\n  pivoting +-{w_cmd} rad/s, {cycles} cycles, "
          f"{2*half*cycles:.0f} s")
    br.read_wheel_speeds_windowed(WINDOW_S)
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < 2 * half * cycles:
            el = time.monotonic() - t0
            sign = 1.0 if int(el / half) % 2 == 0 else -1.0
            br.set_wheel_speeds(-sign * wheel, sign * wheel)
            rclpy.spin_once(node, timeout_sec=0.0)
            jl, jr = br.read_wheel_speeds_windowed(WINDOW_S)
            y = state["yaw"]
            d = y - prev_yaw
            d = (d + math.pi) % (2 * math.pi) - math.pi
            unwrapped += d
            prev_yaw = y
            cmd_s.append(sign * w_cmd)
            enc_s.append(S.YAW_GAIN * (jr - jl))
            pose_s.append(unwrapped)
            time.sleep(dt)
    finally:
        br.set_wheel_speeds(0.0, 0.0)

    # differentiate the pose with a symmetric window, so the estimator adds
    # no phase lag of its own - CLAUDE.md 15.8's rule about clocks
    half_w = int(0.15 / dt)
    wpose = [0.0] * len(pose_s)
    for i in range(half_w, len(pose_s) - half_w):
        wpose[i] = (pose_s[i + half_w] - pose_s[i - half_w]) / (2 * half_w * dt)

    lag_enc = _xcorr_lag(cmd_s, enc_s, dt)
    lag_pose = _xcorr_lag(cmd_s, wpose, dt)
    lag_e2p = _xcorr_lag(enc_s, wpose, dt)
    node.destroy_node()
    rclpy.shutdown()

    out = {"w_cmd_radps": w_cmd, "cycles": cycles,
           "lag_cmd_to_encoder_ms": round(lag_enc * 1000, 1),
           "lag_cmd_to_pose_ms": round(lag_pose * 1000, 1),
           "lag_encoder_to_pose_ms": round(lag_e2p * 1000, 1)}
    print("\n  MEASURED DELAYS")
    print(f"    command -> wheels turning      {out['lag_cmd_to_encoder_ms']:7.1f} ms")
    print(f"    wheels  -> pose reports it     {out['lag_encoder_to_pose_ms']:7.1f} ms")
    print(f"    command -> pose reports it     {out['lag_cmd_to_pose_ms']:7.1f} ms")
    over = math.degrees(w_cmd * lag_pose)
    print(f"\n    -> at {w_cmd} rad/s the robot is {over:.0f} deg behind what it")
    print(f"       has already done. That is the overshoot, and no reward")
    print(f"       change fixes it: it is the loop, not the policy.")
    print(f"       Sim models a pose lag of "
          f"{S.POSE_LAG_STEPS_RANGE[0]*S.CONTROL_DT*1000:.0f}-"
          f"{S.POSE_LAG_STEPS_RANGE[1]*S.CONTROL_DT*1000:.0f} ms "
          f"(S.POSE_LAG_STEPS_RANGE).")
    out["pose_lag_deg_at_cmd"] = round(over, 1)
    lo = S.POSE_LAG_STEPS_RANGE[0] * S.CONTROL_DT
    hi = S.POSE_LAG_STEPS_RANGE[1] * S.CONTROL_DT
    out["inside_sim_pose_lag_range"] = bool(lo <= lag_pose <= hi)
    return out


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="c",
                    help="letters, any combination: c = commanded yaw vs a "
                         "protractor (the one to run), a = the wheel-level "
                         "deadband sweep, r = small turns while rolling (the "
                         "AMR drives forward), s = slow straight lines, b = "
                         "the loop-delay cross-correlation (needs ROS). "
                         "Default c.")
    ap.add_argument("--rates", default="0.10,0.20,0.32,0.50,1.00",
                    help="commanded yaw rates for phase C, rad/s. The "
                         "defaults straddle the modelled deadband knee at "
                         "0.317 rad/s.")
    ap.add_argument("--target-deg", type=float, default=90.0,
                    help="how far a PERFECT tank would turn each trial")
    ap.add_argument("--hold-cap", type=float, default=25.0,
                    help="seconds, so a very slow rate cannot run forever")
    ap.add_argument("--counts", default="1,2,3,4,5,6,8",
                    help="commanded +-N board counts per wheel for phase A")
    ap.add_argument("--hold", type=float, default=HOLD_S)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--no-rolling", action="store_true",
                    help="skip phase A2, which drives the tank forward")
    ap.add_argument("--base", type=float, default=3.5,
                    help="rad/s both tracks roll at in phase A2 (3.5 rad/s "
                         "is about 0.15 m/s, well clear of the knee)")
    ap.add_argument("--air", action="store_true",
                    help="tracks in the air: measures the UNLOADED curve, "
                         "which is a different machine from the one that "
                         "drives. For comparison only.")
    ap.add_argument("--bus", type=int, default=DEFAULT_BUS)
    ap.add_argument("--address", type=lambda s: int(s, 0),
                    default=DEFAULT_ADDRESS)
    ap.add_argument("--out", default=OUT,
                    help="where the results go. The default is the tracked "
                         "record of the 2026-08-23 bench run.")
    a = ap.parse_args()

    counts = [int(c) for c in a.counts.split(",") if c.strip()]
    rates = [float(r) for r in a.rates.split(",") if r.strip()]
    bad = set(a.phase) - set("abcrs")
    if bad:
        ap.error(f"unknown phase letter(s) {sorted(bad)}; use a, b, c, r, s")

    if _motor_server_up():
        sys.exit("STOP: the motor server is running on :8080. Stop it first: "
                 "/mnt/ssd/tank_tmp/amr_stop.sh")
    print("=" * 70)
    print("steering response - does the tank turn what it is told to?")
    print("=" * 70)
    if a.air:
        print("\n  --air: measuring the UNLOADED curve. Stiction under load is")
        print("  the number that matters; this one is for comparison.")
    else:
        print("\n  TRACKS ON THE FLOOR. The tank pivots in place; clear about")
        print("  a metre around it. Ctrl-C stops the motors.")
    input("\n  press Enter when ready, or Ctrl-C to abort: ")

    cfg = load_config()
    out = {"battery_mv": None, "air": bool(a.air)}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)
    with open_smbus(a.bus) as bus:
        board = HiwonderEMM(bus, a.address)
        br = MotorBridge(board, cfg)
        try:
            br.configure_board()
            try:
                out["battery_mv"] = board.read_battery_mv()
                print(f"\n  battery {out['battery_mv'] / 1000.0:.2f} V")
            except Exception:                               # noqa: BLE001
                pass
            if "c" in a.phase:
                print("\nPHASE C - commanded yaw vs a protractor")
                rows = phase_c(br, board, cfg, rates, a.target_deg,
                               a.hold_cap,
                               a.odom_topic if "c" in a.phase else None)
                out["phase_c"] = rows
                out["phase_c_summary"] = summarise_c(rows)
            if "a" in a.phase:
                print("\nPHASE A - the steering deadband, pivoting")
                rows = phase_a(br, counts, a.hold)
                out["phase_a"] = rows
                out["phase_a_summary"] = summarise_a(rows)
                if not a.no_rolling and not a.air:
                    print("\nPHASE A2 - is it stiction, or a differential "
                          "deadband?")
                    print("  THE TANK DRIVES FORWARD. Several metres of "
                          "clear floor, or Ctrl-C.")
                    input("  press Enter when ready: ")
                    out["phase_a2"] = phase_a2(br, [c for c in counts
                                                    if c <= 6],
                                               a.base, a.hold)
            if "r" in a.phase:
                print("\nPHASE R - small turns while rolling. THE AMR DRIVES "
                      "FORWARD.")
                out["phase_r"] = phase_a2(br, counts, a.base, a.hold)
            if "s" in a.phase:
                print("\nPHASE S - slow straight lines, forward then back")
                out["phase_s"] = phase_s(br, STRAIGHT_COUNTS, HOLD_S)
            if "b" in a.phase:
                print("\nPHASE B - the control loop delay")
                out["phase_b"] = phase_b(br, a.odom_topic, a.cycles)
        except KeyboardInterrupt:
            print("\n  interrupted")
        finally:
            if not br.stop():
                print("\n  *** STOP NOT CONFIRMED - CUT POWER ***")

    with open(a.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
