"""measure_steering_response.py - the two numbers the driving depends on.

Answers exactly two questions, each with one variable moving, because
CLAUDE.md 16.7's rule is that a drive log tells you SOMETHING is wrong and
only a bench measurement tells you WHAT. Four oscillation hypotheses have
already been killed that way.

  PHASE A - THE STEERING DEADBAND.  What fraction of a small commanded
  wheel speed does the motor actually deliver?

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
    .venv/bin/python measure_steering_response.py            # both phases
    .venv/bin/python measure_steering_response.py --phase a  # deadband only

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
    if rows:
        small = [r["achieved"] for r in rows if r["counts"] <= 2]
        if small:
            m = sum(small) / len(small)
            print(f"\n    small differentials WHILE ROLLING deliver "
                  f"{m:.2f} of command")
            if m > 0.85:
                print("    -> the deadband is START-UP STICTION on each motor.")
                print("       It bites on pivots and near a standstill only,")
                print("       which is what the sim models. Nothing to change.")
            else:
                print("    -> the deadband survives AT SPEED, so it is a")
                print("       DIFFERENTIAL effect, not start-up stiction.")
                print("       The sim models the wrong thing: _stiction() keys")
                print("       on |wheel speed| and would let this through.")
                print("       This is the more serious result of the two.")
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
    ap.add_argument("--phase", default="ab", choices=("a", "b", "ab"))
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
    a = ap.parse_args()

    counts = [int(c) for c in a.counts.split(",") if c.strip()]

    print("=" * 70)
    print("steering response - the deadband, and the loop delay")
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
            if "b" in a.phase:
                print("\nPHASE B - the control loop delay")
                out["phase_b"] = phase_b(br, a.odom_topic, a.cycles)
        except KeyboardInterrupt:
            print("\n  interrupted")
        finally:
            if not br.stop():
                print("\n  *** STOP NOT CONFIRMED - CUT POWER ***")

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
