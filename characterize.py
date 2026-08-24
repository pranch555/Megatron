"""characterize.py - measure every dynamic property the simulator needs.

Written to close the sim-to-real gaps found during the first hardware drives.
Isaac Lab's wheels are velocity-controlled joints that respond almost
instantly; JGB37 gearboxes do not, and the tank steers by skidding tracks
rather than rolling four independent wheels. Those two differences are what a
retrain has to model, and this measures both.

Produces tank_spec.json plus a printed report.

PHASE A runs with the TRACKS IN THE AIR and needs nothing but the motor board.
PHASE B runs ON THE FLOOR and needs FAST-LIO running for yaw and position.

    cd /mnt/ssd/Megatron
    source /opt/ros/humble/setup.bash
    /mnt/ssd/tank_venv/bin/python characterize.py            # both phases
    /mnt/ssd/tank_venv/bin/python characterize.py --air-only # phase A alone
"""

import json
import math
import sys
import time

import numpy as np

from motor_bridge import (
    MOTOR_TYPE_JGB37_520,
    HiwonderEMM,
    load_config,
    open_smbus,
)

SAMPLE_HZ = 50.0
OUT = "tank_spec.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def ask(prompt, valid=None):
    while True:
        a = input(f"  {prompt}{'' if not valid else ' [' + '/'.join(valid) + ']'}: ").strip().lower()
        if valid is None or a in valid:
            return a
        print(f"    answer one of {valid}")


def ask_float(prompt, default=None):
    while True:
        d = "" if default is None else f" (default {default:g})"
        a = input(f"  {prompt}{d}: ").strip()
        if not a and default is not None:
            return float(default)
        try:
            return float(a)
        except ValueError:
            print("    not a number")


class Recorder:
    """Samples wheel speed from the encoders at a fixed rate."""

    def __init__(self, board, cfg):
        self.board = board
        self.ch = {k: int(cfg["channels"][k]) for k in ("left", "right")}
        self.es = {k: int(cfg["encoder_signs"][k]) for k in ("left", "right")}
        self.cpr = float(cfg["counts_per_rev"])

    def run(self, cmd_fn, duration):
        """Call cmd_fn() then sample for `duration` s. Returns (t, wl, wr)."""
        prev = self.board.read_encoders()
        t0 = time.monotonic()
        tprev = t0
        cmd_fn()
        ts, wls, wrs = [], [], []
        n = int(duration * SAMPLE_HZ)
        for i in range(n):
            target = t0 + (i + 1) / SAMPLE_HZ
            dt_sleep = target - time.monotonic()
            if dt_sleep > 0:
                time.sleep(dt_sleep)
            cur = self.board.read_encoders()
            now = time.monotonic()
            dt = now - tprev
            if dt <= 0:
                continue
            rad = {}
            for k in ("left", "right"):
                c = self.ch[k]
                rad[k] = ((cur[c] - prev[c]) * self.es[k] / self.cpr
                          * 2.0 * math.pi / dt)
            ts.append(now - t0)
            wls.append(rad["left"])
            wrs.append(rad["right"])
            prev, tprev = cur, now
        return np.array(ts), np.array(wls), np.array(wrs)


def fit_tau(t, y, final, rising=True):
    """Time constant from a first-order step: time to reach 63.2% of the step."""
    if abs(final) < 1e-6:
        return float("nan")
    target = 0.632 * final if rising else 0.368 * final
    idx = np.where(y >= target)[0] if rising else np.where(y <= target)[0]
    if len(idx) == 0:
        return float("nan")
    return float(t[idx[0]])


# ---------------------------------------------------------------------------
# phase A: tracks in the air
# ---------------------------------------------------------------------------

def phase_a(board, cfg, rec, spec):
    print("\n" + "=" * 70)
    print("PHASE A: actuator dynamics, TRACKS IN THE AIR")
    print("=" * 70)
    print("  These are the numbers Isaac Lab is currently missing. The sim")
    print("  wheels reach a commanded velocity almost instantly; the real")
    print("  gearboxes take time, and that lag is what makes the policy")
    print("  overshoot on hardware.")
    input("  press Enter with the tank on a stand ")

    ch_l, ch_r = int(cfg["channels"]["left"]), int(cfg["channels"]["right"])
    sg_l, sg_r = int(cfg["signs"]["left"]), int(cfg["signs"]["right"])

    def both(c):
        v = [0, 0, 0, 0]
        v[ch_l] = int(c * sg_l)
        v[ch_r] = int(c * sg_r)
        return lambda: board.set_speed(v)

    # -- A1 deadband -------------------------------------------------------
    print("\n  A1: deadband - the smallest command that actually turns a wheel")
    dead = None
    for c in range(1, 16):
        t, wl, wr = rec.run(both(c), 1.2)
        s = 0.5 * (np.median(wl[-15:]) + np.median(wr[-15:]))
        print(f"     command {c:2d} -> {s:5.2f} rad/s")
        if dead is None and s > 0.15:
            dead = c
            break
    board.stop()
    time.sleep(0.4)
    spec["deadband_counts"] = dead
    print(f"     -> deadband {dead} board units")

    # -- A2 rise time ------------------------------------------------------
    print("\n  A2: rise time - how long to reach a commanded speed")
    rises = {}
    for c in (10, 25, 40):
        board.stop()
        time.sleep(1.0)
        t, wl, wr = rec.run(both(c), 2.5)
        s = 0.5 * (wl + wr)
        final = float(np.median(s[-20:]))
        tau = fit_tau(t, s, final, rising=True)
        rises[c] = {"final_radps": round(final, 3), "tau_s": round(tau, 4)}
        print(f"     command {c:2d} -> {final:5.2f} rad/s, tau {tau:.3f} s "
              f"(63% point), settles ~{3 * tau:.2f} s")
    board.stop()
    time.sleep(0.8)
    spec["rise"] = rises

    # -- A3 fall time ------------------------------------------------------
    print("\n  A3: fall time - how long to stop when commanded to zero")
    board.set_speed([0, 0, 0, 0])
    rec.run(both(40), 2.0)          # spin up first
    t, wl, wr = rec.run(lambda: board.set_speed([0, 0, 0, 0]), 2.0)
    s = 0.5 * (wl + wr)
    start = float(np.median(s[:5]))
    tau_f = fit_tau(t, s, start, rising=False)
    board.stop()
    spec["fall"] = {"from_radps": round(start, 3), "tau_s": round(tau_f, 4)}
    print(f"     from {start:.2f} rad/s, tau {tau_f:.3f} s")

    tau_mean = np.nanmean([v["tau_s"] for v in rises.values()])
    print(f"\n  ACTUATOR TIME CONSTANT: {tau_mean:.3f} s rising, "
          f"{tau_f:.3f} s falling")
    print(f"  At a 20 ms control step that is {tau_mean / 0.02:.0f} steps of lag.")
    spec["tau_rise_mean_s"] = round(float(tau_mean), 4)


# ---------------------------------------------------------------------------
# phase B: on the floor, needs FAST-LIO
# ---------------------------------------------------------------------------

class Pose:
    """Minimal FAST-LIO pose reader, gravity-corrected."""

    def __init__(self):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_geom import load_level_rotation, quat_to_matrix, yaw_from_matrix
        self.rclpy = rclpy
        self._q2m, self._yfm = quat_to_matrix, yaw_from_matrix
        self.R = load_level_rotation()
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("characterize_pose")
        self.p = None
        self.node.create_subscription(Odometry, "/Odometry", self._cb, 10)

    def _cb(self, msg):
        q = msg.pose.pose.orientation
        pos = msg.pose.pose.position
        xyz = self.R @ np.array([pos.x, pos.y, pos.z])
        yaw = self._yfm(self.R @ self._q2m(q.x, q.y, q.z, q.w) @ self.R.T)
        self.p = (float(xyz[0]), float(xyz[1]), yaw)

    def record(self, seconds):
        """Spin ROS for `seconds`, collecting every pose that arrives."""
        got = []
        t0 = time.monotonic()
        last = None
        while time.monotonic() - t0 < seconds:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            if self.p is not None and self.p is not last:
                got.append((time.monotonic(), self.p[0], self.p[1], self.p[2]))
                last = self.p
        return np.array(got, dtype=float) if got else np.zeros((0, 4))

    def get(self, timeout=2.0):
        t0 = time.monotonic()
        while self.p is None and time.monotonic() - t0 < timeout:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        self.rclpy.spin_once(self.node, timeout_sec=0.02)
        return self.p

    def settle(self, s=0.6):
        t0 = time.monotonic()
        while time.monotonic() - t0 < s:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)


def _vec(ch_l, ch_r, cl, cr):
    v = [0, 0, 0, 0]
    v[ch_l] = int(cl)
    v[ch_r] = int(cr)
    return v


def phase_b(board, cfg, rec, spec):
    print("\n" + "=" * 70)
    print("PHASE B: driving dynamics, ON THE FLOOR")
    print("=" * 70)
    try:
        pose = Pose()
    except Exception as e:                                   # noqa: BLE001
        print(f"  could not start the pose reader ({e}).")
        print("  Is FAST-LIO running? Skipping phase B.")
        return
    if pose.get() is None:
        print("  no /Odometry. Is FAST-LIO running? Skipping phase B.")
        return

    ch_l, ch_r = int(cfg["channels"]["left"]), int(cfg["channels"]["right"])
    sg_l, sg_r = int(cfg["signs"]["left"]), int(cfg["signs"]["right"])
    es_l, es_r = int(cfg["encoder_signs"]["left"]), int(cfg["encoder_signs"]["right"])
    cpr = float(cfg["counts_per_rev"])

    # -- B1 turn response, the skid-steer curve ----------------------------
    print("\n  B1: yaw response - the skid-steer curve Isaac Lab does not model")
    print("      Each differential is held for 2 s and the real yaw measured.")
    print("      NEEDS about 1 m clear all round; the tank pivots in place.")
    input("  press Enter when clear ")
    turns = []
    # Capped at 20: a differential of 40 spins this tank at ~3.9 rad/s, and
    # ~19 deg of rotation inside one 12 Hz scan diverges FAST-LIO outright.
    # The policy never exceeds W_MAX 0.6 rad/s, so this range still brackets
    # everything it will actually do.
    # LOW DIFFERENTIALS ADDED 2026-08-21. Three runs of the old (4, 8, 12, 16,
    # 20) sweep all showed the yaw gain sagging at the bottom: 0.199 at diff 4
    # against 0.273 for everything from 8 up, i.e. 27% less turn than a linear
    # model predicts. That is the regime the policy lives in when it is holding
    # a heading or making a small correction near a goal, so it matters, but
    # one point is not a curve. 2, 3, 5 and 6 fill in the knee.
    for diff in (2, 3, 4, 5, 6, 8, 12, 16, 20):
        board.stop()
        pose.settle(1.0)
        # Command first, let it reach a steady turn rate, THEN measure. The yaw
        # series is unwrapped, so rotations beyond 180 deg are handled; the
        # earlier endpoint-only version wrapped and reported negative rates.
        board.set_speed(_vec(ch_l, ch_r, -diff * sg_l, diff * sg_r))
        pose.record(0.7)                       # spin-up, discarded
        e0 = board.read_encoders()
        te0 = time.monotonic()
        S = pose.record(2.0)
        e1 = board.read_encoders()
        dt_enc = time.monotonic() - te0
        board.stop()
        pose.settle(1.0)

        if len(S) < 8:
            print(f"     diff {diff:2d} -> only {len(S)} poses, skipped")
            continue
        t = S[:, 0] - S[0, 0]
        yaw = np.unwrap(S[:, 3])
        # least-squares slope = steady yaw rate, robust to per-sample noise
        A = np.column_stack([t, np.ones_like(t)])
        wmeas = float(np.linalg.lstsq(A, yaw, rcond=None)[0][0])
        resid = float(np.std(yaw - A @ np.linalg.lstsq(A, yaw, rcond=None)[0]))

        jl = (e1[ch_l] - e0[ch_l]) * es_l / cpr * 2 * math.pi / dt_enc
        jr = (e1[ch_r] - e0[ch_r]) * es_r / cpr * 2 * math.pi / dt_enc
        jdiff = float(jr - jl)
        eff_L = (0.044 * jdiff / wmeas) if abs(wmeas) > 1e-3 else float("nan")
        turns.append({"cmd_diff": diff, "wheel_diff_radps": round(jdiff, 3),
                      "yaw_rate_radps": round(wmeas, 4),
                      "eff_track_width_m": round(eff_L, 4),
                      "rotation_deg": round(math.degrees(yaw[-1] - yaw[0]), 1),
                      "fit_resid_rad": round(resid, 4)})
        print(f"     diff {diff:2d} -> wheels {jdiff:5.2f} rad/s, "
              f"yaw {wmeas:+.3f} rad/s ({math.degrees(yaw[-1] - yaw[0]):+.0f} deg "
              f"turned), effective track width {eff_L:.3f} m")
    board.stop()
    spec["turn_response"] = turns
    ok = [t for t in turns if abs(t["yaw_rate_radps"]) > 1e-3]
    if ok:
        Ls = [0.044 * t["wheel_diff_radps"] / t["yaw_rate_radps"] for t in ok]
        spec["effective_track_width_m"] = round(float(np.median(Ls)), 4)
        print(f"\n     EFFECTIVE TRACK WIDTH: "
              f"{spec['effective_track_width_m']:.3f} m (median)")

        # THE YAW GAIN, stated directly and compared with what the sim trains
        # on. This is the number the policy's whole sense of its own rotation
        # rests on: control_node_v3 does not measure w, it MODELS it as
        # YAW_GAIN x (wr - wl), so if the real surface gain differs the policy
        # cannot tell. Suspected 2026-08-22 from three carpet drive logs, where
        # the tank turned only 0.33-0.58 of what the policy believed.
        #
        # This is measured from the ENCODERS against the POSE, so a dropped or
        # truncated I2C write changes what is measured, not whether it is
        # valid. Rows where the tank did not turn at all drop out above.
        gains = [t["yaw_rate_radps"] / t["wheel_diff_radps"] for t in ok
                 if abs(t["wheel_diff_radps"]) > 1e-3]
        if gains:
            g = float(np.median(gains))
            spec["yaw_gain_measured"] = round(g, 4)
            print(f"\n     YAW GAIN HERE: {g:.4f}   "
                  f"(spread {min(gains):.4f} to {max(gains):.4f}, n={len(gains)})")
            try:
                from sim import tank_spec_sim as _S
                ratio = g / _S.YAW_GAIN
                lo, hi = _S.RAND_YAW_GAIN
                spec["yaw_gain_sim"] = _S.YAW_GAIN
                spec["yaw_gain_ratio"] = round(ratio, 3)
                print(f"     the sim trains on {_S.YAW_GAIN:.4f} "
                      f"x U({lo}, {hi}) = {_S.YAW_GAIN*lo:.4f} to {_S.YAW_GAIN*hi:.4f}")
                print(f"     measured / sim = {ratio:.2f}")
                if lo <= ratio <= hi:
                    print("     -> INSIDE the training range. The sim is right about"
                          " this surface; change nothing.")
                else:
                    print(f"     -> OUTSIDE the training range ({lo} to {hi}).")
                    print("        The policy would train believing it turns"
                          f" {1.0/ratio:.1f}x more than it does here,")
                    print("        and control_node_v3 MODELS w rather than measuring"
                          " it, so it cannot notice.")
                    print("        WIDEN RAND_YAW_GAIN in sim/tank_spec_sim.py TO COVER"
                          f" {ratio:.2f} BEFORE TRAINING.")
            except Exception:                                  # noqa: BLE001
                print("     (could not import sim.tank_spec_sim to compare)")

    # -- B2 stopping distance ----------------------------------------------
    print("\n  NOTE: pivoting stresses FAST-LIO. If later results look wrong,")
    print("  restart it before trusting them.")

    print("\n  B2: stopping distance from full speed")
    print("      NEEDS about 2 m clear ahead.")
    input("  press Enter when clear ")
    board.stop()
    pose.settle(1.0)
    board.set_speed(_vec(ch_l, ch_r, 40 * sg_l, 40 * sg_r))
    pose.record(1.8)                              # up to speed
    board.set_speed([0, 0, 0, 0])
    t_stop = time.monotonic()
    S = pose.record(2.0)
    board.stop()

    if len(S) < 8:
        print("     too few poses to measure the stop")
        return
    keep = S[:, 0] >= t_stop
    P = S[keep]
    if len(P) < 6:
        print("     no poses after the stop command")
        return

    # NET DISPLACEMENT, never summed path length.
    #
    # This used to do `np.hypot(np.diff(x), np.diff(y)).sum()`, and that
    # measures FAST-LIO's jitter as motion. Measured 2026-08-21 on a --dry-run
    # log where the motors were never commanded at all: the summed path came
    # to 7.843 m over 236 s while the tank actually moved 12 mm. That is
    # 0.033 m/s of pure noise, so a 2 s stop window collected about 66 mm of
    # invented coast - a third of the 0.218 m it reported.
    #
    # Net displacement is immune to it: the jitter cancels instead of
    # accumulating. Same reason the drive logs' "distance travelled" is
    # meaningless and the position RANGE is not.
    x0, y0 = float(P[0, 1]), float(P[0, 2])
    # Settled position = mean of the last 0.5 s, which averages the jitter down
    # rather than trusting one final sample.
    tail = P[P[:, 0] >= P[-1, 0] - 0.5]
    xf, yf = float(np.mean(tail[:, 1])), float(np.mean(tail[:, 2]))
    dist = float(math.hypot(xf - x0, yf - y0))

    # Settling time: the first pose after which the tank never again leaves a
    # 2 cm ball around where it finished. A distance-fraction criterion cannot
    # work here, because noise keeps the cumulative total growing forever and
    # pushes the answer to the end of the window every time.
    BALL = 0.02
    settle_t = 0.0
    for i in range(len(P)):
        rest = P[i:]
        if np.all(np.hypot(rest[:, 1] - xf, rest[:, 2] - yf) <= BALL):
            settle_t = float(P[i, 0] - t_stop)
            break
    else:
        settle_t = float("nan")

    noise = 0.033 * float(P[-1, 0] - P[0, 0])       # measured jitter accrual
    spec["stopping_distance_m"] = round(dist, 4)
    spec["stopping_time_s"] = round(settle_t, 3)
    spec["stopping_method"] = "net displacement, settle = 2 cm ball"
    print(f"     coasted {dist:.3f} m after the command went to zero")
    print( "     *** THIS IS A POSE NUMBER AND IT OVERSTATES THE COAST. ***")
    print( "     CLAUDE.md 16.1: FAST-LIO lags while the tank accelerates and")
    print( "     unwinds that lag after it stops, so it reads short during the")
    print( "     drive and long during the coast (measured -7.6 cm / +5.8 cm).")
    print( "     The 0.164 m this once produced became FALL_TAU_S 0.4556 and was")
    print( "     wrong by 1.7x. Do NOT feed this figure into the sim - use")
    print( "     measure_coast_3way.py, which settles it against a tape.")
    if math.isnan(settle_t):
        print(f"     never settled inside {BALL * 100:.0f} cm during the window"
              f" - re-run, or FAST-LIO is drifting")
    else:
        print(f"     settled (inside {BALL * 100:.0f} cm) after {settle_t:.2f} s")
    print(f"     [net displacement, not summed path: summing would have added"
          f" ~{noise:.3f} m of pose jitter]")


# ---------------------------------------------------------------------------

def main():
    air_only = "--air-only" in sys.argv
    floor_only = "--floor-only" in sys.argv
    cfg = load_config()
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(int(cfg["encoder_polarity"]))
    time.sleep(0.2)

    spec = {
        "battery_mv_at_test": board.read_battery_mv(),
        "from_config": {k: cfg[k] for k in
                        ("counts_per_rev", "counts_per_radps",
                         "max_speed_counts", "max_wheel_radps",
                         "wheel_radius_m", "channels", "signs")},
    }
    rec = Recorder(board, cfg)
    try:
        if not floor_only:
            phase_a(board, cfg, rec, spec)
        if not air_only:
            phase_b(board, cfg, rec, spec)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()
        print("\nmotors stopped.")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"\nWROTE {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
