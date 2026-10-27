"""measure_coast_3way.py - does the tank really skid when it stops?

Three instruments watch ONE stop, and a tape measure is the referee.

    ENCODERS   how far the wheels rolled              (cannot be fooled by the LiDAR)
    FAST-LIO   how far the pose says the chassis went (the number behind FALL_TAU_S 0.4556)
    TAPE       how far the chassis actually went      (the only one that cannot lie)

Why this exists. The sim's stopping distance was raised from 0.079 m (encoders)
to 0.164 m (FAST-LIO pose) on the theory that the tank skids 2.1x as it stops.
On carpet that needs a track-to-floor friction of about 0.02 - ice - and the
2026-08-21 drive logs show the "coast" includes 10 cm of SIDEWAYS motion and
6 deg of yaw creep AFTER the encoders read zero. That is an estimator
transient at the jerk, not a chassis moving. A loosely mounted LiDAR makes it
worse. The tape decides.

The test, per run:
    1. Put a tape mark on the floor at the REAR EDGE of the chassis.
    2. The script drives forward at full speed, cuts the command, and records
       encoders + pose through the 2.5 s coast.
    3. You measure mark -> rear edge with the tape and type it in.

THE RUNS DRIVE DIFFERENT DISTANCES ON PURPOSE (1.2, 2.0, 2.8 s). On 2026-08-22
the one valid run read tape 60.0 cm against encoders 56.3 cm. That 3.7 cm is
EITHER a 6.6% encoder scale error (rolling radius a little bigger than the
0.02743 m assumed) OR 3.7 cm of skid, and one run cannot tell them apart: a
scale error grows with the distance driven, a skid does not. Across runs of
different lengths the two separate by a straight-line fit,

    tape_total = scale x encoder_distance_before_cut + chassis_coast

and the intercept is the chassis coast with the scale question removed.

THE BOARD DROPS AND TRUNCATES I2C BLOCK WRITES. Seen 2026-08-22, bus to
itself: a zero-speed write ignored outright (tank drove at full speed through
the whole coast window), a drive write where only the FIRST byte landed (one
track ran, the tank pivoted ~170 deg). Every speed write here is therefore
repeated three times a few ms apart - a later complete write overrides a lost
or partial one - and obeyed-ness is verified from the encoders. A run where
the board still did not obey is reported INVALID and not scored.

FAST-LIO DIVERGES. The same session saw it report 2,221 m of travel on a
60 cm run. A pose with a jump over 0.5 m between messages or more than 50 m
from the start is marked DIVERGED and left out of that run's verdict; the
tape-vs-encoder comparison does not need it. Restart FAST-LIO if you see it.

Needs the motor board and NOTHING ELSE on the I2C bus - the control node
rewrites the same register at 50 Hz and the two fight. FAST-LIO is optional
(--no-pose) but the point is all three, so run with the LiDAR up, started by
hand (CLAUDE.md 11.5, LiDAR FIRST):

    cd /mnt/ssd/Megatron
    source /mnt/ssd/tank_ros_ws/tank_env.sh
    /mnt/ssd/tank_venv/bin/python measure_coast_3way.py

About 1.5 m of clear floor ahead for the longest run.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from motor_bridge import (MOTOR_TYPE_JGB37_520, REG_SPEED, HiwonderEMM,
                          load_config, open_smbus)
from motor_bridge import battery_state

SAMPLE_HZ = 100.0
SPIN_UPS_S = (1.2, 2.0, 2.8)     # cycled over runs; see the module docstring
COAST_S = 2.5                    # the coast is over in ~1 s; the rest shows settling
SETTLE_S = 0.5                   # the "settled" pose is the mean over this final window
WHEEL_STOPPED_RADPS = 0.3
WRITE_REPEATS = 3                # a dropped or truncated block is overridden by the next
WRITE_GAP_S = 0.004
POSE_JUMP_M = 0.5                # one message to the next: beyond this FAST-LIO has diverged
POSE_RANGE_M = 50.0
OUT = "tank_coast_3way.json"

_integrate = getattr(np, "trapezoid", np.trapz)     # numpy 2 rename


# ---------------------------------------------------------------------------
# FAST-LIO pose, polled without blocking the encoder loop
# ---------------------------------------------------------------------------

class PoseReader:
    """Gravity-corrected /Odometry reader. poll() never blocks."""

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
        self.node = Node("coast_3way_pose")
        self.latest = None
        self.n = 0
        self.node.create_subscription(Odometry, "/Odometry", self._cb, 10)

    def _cb(self, msg):
        q = msg.pose.pose.orientation
        pos = msg.pose.pose.position
        xyz = self.R @ np.array([pos.x, pos.y, pos.z])
        yaw = self._yfm(self.R @ self._q2m(q.x, q.y, q.z, q.w) @ self.R.T)
        self.latest = (time.monotonic(), float(xyz[0]), float(xyz[1]), yaw)
        self.n += 1

    def poll(self):
        """Drain pending messages; return the newest pose if one arrived."""
        before = self.n
        self.rclpy.spin_once(self.node, timeout_sec=0.0)
        return self.latest if self.n != before else None

    def wait(self, timeout=3.0):
        t0 = time.monotonic()
        while self.latest is None and time.monotonic() - t0 < timeout:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        return self.latest

    def collect(self, seconds):
        got = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            p = self.latest
            if p is not None and (not got or p[0] != got[-1][0]):
                got.append(p)
        return got


# ---------------------------------------------------------------------------
# the board
# ---------------------------------------------------------------------------

def bus_holders(bus_number):
    """Other processes with /dev/i2c-N open: (pid, command) pairs.

    Two writers on register 0x33 fight silently: a control node parked in
    IDLE rewrites zero at 50 Hz and the tank never starts; one that is armed
    rewrites its own command and the cut is never obeyed.
    """
    target = f"/dev/i2c-{bus_number}"
    me = os.getpid()
    out = []
    if not os.path.isdir("/proc"):          # not Linux: nothing to check
        return out
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"{fd_dir}/{fd}") == target:
                    try:
                        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
                    except OSError:
                        cmd = "?"
                    out.append((int(pid), cmd[:80]))
                    break
            except OSError:
                continue
    return out


def write_speed(board, vec):
    """set_speed, repeated. The board has been seen to drop a block write
    outright and to apply only its first byte; a later complete write
    overrides either. Three writes 4 ms apart cost 8 ms of timing
    uncertainty on the cut against a 195 ms decay."""
    for i in range(WRITE_REPEATS):
        board.set_speed(vec)
        if i < WRITE_REPEATS - 1:
            time.sleep(WRITE_GAP_S)


def read_speed_register(board):
    """Best effort readback of register 0x33 for diagnosis; None if the
    board does not support reading it."""
    try:
        raw = board._read(REG_SPEED, 4)
        return [b - 256 if b > 127 else b for b in raw]
    except Exception:                                          # noqa: BLE001
        return None


def metres_per_count(cfg):
    return 2.0 * math.pi * float(cfg["wheel_radius_m"]) / float(cfg["counts_per_rev"])


def enc_metres(e0, e1, ch, es, mpc):
    """Mean of the two tracks, in metres, signed forward-positive."""
    dl = (e1[ch["left"]] - e0[ch["left"]]) * es["left"]
    dr = (e1[ch["right"]] - e0[ch["right"]]) * es["right"]
    return 0.5 * (dl + dr) * mpc


def sample_window(board, pose, ch, es, cpr, seconds, t_ref):
    """Sample encoders at SAMPLE_HZ and poll the pose, for `seconds`.

    Returns (enc_rows, pose_rows):
      enc_rows  [t, mean wheel rad/s, left rad/s, right rad/s]
      pose_rows [t, x, y, yaw]   one per /Odometry message
    t is seconds since t_ref.
    """
    prev = board.read_encoders()
    tprev = time.monotonic()
    enc_rows, pose_rows = [], []
    t0 = time.monotonic()
    n = int(seconds * SAMPLE_HZ)
    for i in range(n):
        target = t0 + (i + 1) / SAMPLE_HZ
        while True:
            if pose is not None:
                p = pose.poll()
                if p is not None:
                    pose_rows.append((p[0] - t_ref, p[1], p[2], p[3]))
            dt_sleep = target - time.monotonic()
            if dt_sleep <= 0:
                break
            time.sleep(min(dt_sleep, 0.002))
        cur = board.read_encoders()
        now = time.monotonic()
        dt = now - tprev
        if dt <= 0:
            continue
        rad = [((cur[ch[k]] - prev[ch[k]]) * es[k] / cpr) * 2.0 * math.pi / dt
               for k in ("left", "right")]
        enc_rows.append((0.5 * (now + tprev) - t_ref, 0.5 * (rad[0] + rad[1]),
                         rad[0], rad[1]))
        prev, tprev = cur, now
    return enc_rows, pose_rows


def _mean_recent(rows, col=1, n=10):
    return float(np.mean([r[col] for r in rows[-n:]])) if rows else 0.0


def run_once(board, cfg, pose, cmd, spin_up_s):
    ch = {k: int(cfg["channels"][k]) for k in ("left", "right")}
    es = {k: int(cfg["encoder_signs"][k]) for k in ("left", "right")}
    sg = {k: int(cfg["signs"][k]) for k in ("left", "right")}
    cpr = float(cfg["counts_per_rev"])
    cmd_vec = [0, 0, 0, 0]
    cmd_vec[ch["left"]] = cmd * sg["left"]
    cmd_vec[ch["right"]] = cmd * sg["right"]
    notes = []

    # settle: a second of stationary pose, averaged, is the start position
    pose_start = None
    if pose is not None:
        rows = pose.collect(1.0)
        if len(rows) >= 3:
            pose_start = (float(np.mean([r[1] for r in rows])),
                          float(np.mean([r[2] for r in rows])),
                          float(rows[-1][3]))
    e_start = board.read_encoders()
    t_ref = time.monotonic()
    bad = lambda reason: {"invalid": reason, "notes": notes, "t_cut": float("nan"),
                          "enc": [], "pose": [], "e_start": list(e_start),
                          "e_cut": list(e_start), "e_end": list(e_start),
                          "pose_start": pose_start, "spin_up_s": spin_up_s}

    # DRIVE, and check BOTH tracks actually started. One track alone means a
    # truncated block write: only the first byte (channel 0) landed.
    write_speed(board, cmd_vec)
    enc_a, pose_a = sample_window(board, pose, ch, es, cpr, 0.5, t_ref)
    l, r = _mean_recent(enc_a, 2), _mean_recent(enc_a, 3)
    if abs(l) < 1.0 or abs(r) < 1.0:
        if abs(l) >= 1.0 or abs(r) >= 1.0:
            notes.append(f"only one track started (L {l:.1f} R {r:.1f} rad/s): truncated write")
        board.set_motor_type(MOTOR_TYPE_JGB37_520)      # volatile, CLAUDE.md 11.2
        write_speed(board, cmd_vec)
        more, morep = sample_window(board, pose, ch, es, cpr, 0.5, t_ref)
        enc_a += more; pose_a += morep
        l, r = _mean_recent(more, 2), _mean_recent(more, 3)
        if abs(l) < 1.0 or abs(r) < 1.0:
            board.stop(); board.stop()
            return bad(f"the board did not run both tracks after two drive writes "
                       f"(L {l:.1f} R {r:.1f} rad/s, motor type reads {board.get_motor_type()})")
    more, morep = sample_window(board, pose, ch, es, cpr, max(0.0, spin_up_s - 0.5), t_ref)
    enc_a += more; pose_a += morep
    v0 = float(np.median([r[1] for r in enc_a[-5:]]))
    v0l = float(np.median([r[2] for r in enc_a[-5:]]))
    v0r = float(np.median([r[3] for r in enc_a[-5:]]))

    # CUT. A few ms of bus silence first, then the repeated zero write, then
    # check the wheels are actually decaying.
    time.sleep(0.005)
    write_speed(board, [0, 0, 0, 0])
    t_cut = time.monotonic() - t_ref
    e_cut = board.read_encoders()
    reg = read_speed_register(board)
    if reg is not None and any(reg):
        notes.append(f"speed register read back {reg} right after the zero write")
    enc_b, pose_b = sample_window(board, pose, ch, es, cpr, 0.6, t_ref)
    # PER TRACK. A truncated zero write stops channel 0 and leaves the other
    # track running; the mean then sits at exactly half of v0 and a mean
    # test lets a pivoting tank through as a 49 cm "coast" (caught on the
    # simulated board, 2026-08-22).
    l_now, r_now = _mean_recent(enc_b, 2, 5), _mean_recent(enc_b, 3, 5)
    if abs(l_now) > 0.5 * abs(v0l) or abs(r_now) > 0.5 * abs(v0r):
        board.stop(); board.stop()                  # speed 0 AND pwm 0, twice
        more, morep = sample_window(board, pose, ch, es, cpr, 0.6, t_ref)
        board.stop()
        which = ("both tracks" if abs(l_now) > 0.5 * abs(v0l) and abs(r_now) > 0.5 * abs(v0r)
                 else "the LEFT track (channel 0 obeyed, the rest of the block did not)"
                 if abs(l_now) > 0.5 * abs(v0l) else "the RIGHT track")
        return bad(f"the board did not obey the zero-speed write on {which}: "
                   f"L {l_now:.2f} R {r_now:.2f} rad/s 0.6 s after the cut "
                   f"(were L {v0l:.2f} R {v0r:.2f})")
    more, morep = sample_window(board, pose, ch, es, cpr, COAST_S - 0.6, t_ref)
    enc_b += more; pose_b += morep
    board.stop()
    e_end = board.read_encoders()

    return {
        "invalid": None, "notes": notes, "spin_up_s": spin_up_s,
        "t_cut": t_cut,
        "e_start": list(e_start), "e_cut": list(e_cut), "e_end": list(e_end),
        "enc": enc_a + enc_b,
        "pose": pose_a + pose_b,
        "pose_start": pose_start,
    }


# ---------------------------------------------------------------------------
# analysis - pure, so it is testable without hardware
# ---------------------------------------------------------------------------

def analyze(raw, cfg):
    ch = {k: int(cfg["channels"][k]) for k in ("left", "right")}
    es = {k: int(cfg["encoder_signs"][k]) for k in ("left", "right")}
    mpc = metres_per_count(cfg)
    t_cut = raw["t_cut"]
    out = {"spin_up_s": float(raw.get("spin_up_s", float("nan")))}

    # --- encoders: exact, from the raw counters --------------------------
    out["enc_before_cut_m"] = enc_metres(raw["e_start"], raw["e_cut"], ch, es, mpc)
    out["enc_coast_m"] = enc_metres(raw["e_cut"], raw["e_end"], ch, es, mpc)
    out["enc_total_m"] = out["enc_before_cut_m"] + out["enc_coast_m"]

    enc = np.array(raw["enc"], dtype=float) if raw["enc"] else np.zeros((0, 4))
    out["v0_radps"] = float("nan")
    out["t_wheels_stopped"] = float("nan")
    if len(enc):
        pre = enc[enc[:, 0] < t_cut]
        if len(pre) >= 5:
            out["v0_radps"] = float(np.median(pre[-5:, 1]))
        post = enc[enc[:, 0] >= t_cut]
        slowest = np.maximum(np.abs(post[:, 2]), np.abs(post[:, 3])) if len(post) else post
        stopped = post[slowest < WHEEL_STOPPED_RADPS] if len(post) else post
        if len(stopped):
            out["t_wheels_stopped"] = float(stopped[0, 0])
    out["v0_ms"] = out["v0_radps"] * float(cfg["wheel_radius_m"])

    # --- pose: net displacement, settled = mean of the final window ---------
    P = np.array(raw["pose"], dtype=float) if raw["pose"] else np.zeros((0, 4))
    for k in ("pose_before_cut_m", "pose_coast_m", "pose_total_m",
              "pose_creep_after_wheels_stopped_m", "pose_sideways_m",
              "yaw_swing_after_cut_deg", "pose_msgs"):
        out[k] = float("nan")
    out["pose_diverged"] = False
    if len(P) >= 8 and raw.get("pose_start") is not None:
        out["pose_msgs"] = float(len(P))
        x0, y0, yaw0 = raw["pose_start"]
        jumps = np.hypot(np.diff(P[:, 1]), np.diff(P[:, 2]))
        span = np.hypot(P[:, 1] - x0, P[:, 2] - y0)
        if (len(jumps) and jumps.max() > POSE_JUMP_M) or span.max() > POSE_RANGE_M:
            out["pose_diverged"] = True
            out["pose_max_jump_m"] = float(jumps.max()) if len(jumps) else 0.0
            out["pose_max_span_m"] = float(span.max())
            return out
        post = P[P[:, 0] >= t_cut]
        pre = P[P[:, 0] < t_cut]
        if len(post) >= 4 and len(pre) >= 1:
            # the pose at the instant of the cut, interpolated between the
            # bracketing messages. The last message BEFORE the cut is up to
            # 83 ms stale at 12 Hz, which at 0.33 m/s overstates the coast by
            # up to 2.7 cm - a third of the encoder coast. Measured on
            # synthetic data: 6 mm mean bias before this, under 1 mm after.
            ta, tb = float(pre[-1, 0]), float(post[0, 0])
            f = 0.0 if tb <= ta else min(1.0, max(0.0, (t_cut - ta) / (tb - ta)))
            xc = float(pre[-1, 1]) + f * (float(post[0, 1]) - float(pre[-1, 1]))
            yc = float(pre[-1, 2]) + f * (float(post[0, 2]) - float(pre[-1, 2]))
            tail = post[post[:, 0] >= post[-1, 0] - SETTLE_S]
            xf, yf = float(np.mean(tail[:, 1])), float(np.mean(tail[:, 2]))
            out["pose_before_cut_m"] = math.hypot(xc - x0, yc - y0)
            out["pose_coast_m"] = math.hypot(xf - xc, yf - yc)
            out["pose_total_m"] = math.hypot(xf - x0, yf - y0)
            # sideways: the coast vector resolved across the heading at the cut
            hd = float(pre[-1, 3])
            out["pose_sideways_m"] = abs(-(xf - xc) * math.sin(hd) + (yf - yc) * math.cos(hd))
            yaws = np.unwrap(post[:, 3])
            out["yaw_swing_after_cut_deg"] = math.degrees(float(yaws.max() - yaws.min()))
            ts = out["t_wheels_stopped"]
            if ts == ts:
                after = post[post[:, 0] >= ts]
                if len(after) >= 2:
                    out["pose_creep_after_wheels_stopped_m"] = math.hypot(
                        xf - float(after[0, 1]), yf - float(after[0, 2]))
    return out


def fit_scale_and_coast(runs):
    """tape_total = scale x enc_before_cut + coast, least squares over runs.

    Needs at least two runs with different drive lengths. Returns
    (scale, coast_m, rms_residual_m) or None. A scale error grows with the
    distance driven and a skid does not, so the intercept is the chassis
    coast with the encoder scale question removed.
    """
    pts = [(r["enc_before_cut_m"], r["tape_total_m"]) for r in runs
           if r["tape_total_m"] == r["tape_total_m"]]
    if len(pts) < 2:
        return None
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    if x.max() - x.min() < 0.15:           # not enough spread to separate them
        return None
    A = np.column_stack([x, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ sol
    return float(sol[0]), float(sol[1]), float(np.sqrt(np.mean(resid ** 2)))


def verdict(tape_m, enc_m, pose_m):
    """Which instrument does the tape agree with? Compare the COAST, never the
    total: 50 cm of pre-cut travel dilutes a 10 cm disagreement below any
    sensible tolerance. Tolerance 2 cm (tape + mark placement) or 25%."""
    if tape_m != tape_m:
        return "no tape reading"
    def close(a, b):
        return abs(a - b) <= max(0.02, 0.25 * max(abs(a), abs(b)))
    e_ok = enc_m == enc_m and close(tape_m, enc_m)
    p_ok = pose_m == pose_m and close(tape_m, pose_m)
    if e_ok and not p_ok:
        return "tape agrees with ENCODERS: no skid, the pose overstated the coast"
    if p_ok and not e_ok:
        return "tape agrees with POSE: the skid is real"
    if e_ok and p_ok:
        return "tape agrees with both (they agree with each other this run)"
    return "tape agrees with NEITHER - re-check the mark and the reading"


# ---------------------------------------------------------------------------

def _c(x):
    return f"{100 * x:8.1f}c" if x == x else f"{'-':>9s}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cmd", type=int, default=40, help="speed register, 40 = top of linear region")
    ap.add_argument("--no-pose", action="store_true", help="encoders + tape only, no FAST-LIO")
    args = ap.parse_args()

    cfg = load_config()
    holders = bus_holders(int(cfg["i2c_bus"]))
    if holders:
        print(f"REFUSING TO RUN: /dev/i2c-{cfg['i2c_bus']} is already open by")
        for pid, cmd in holders:
            print(f"    pid {pid}: {cmd}")
        print("  That process writes the same speed register this test does, and")
        print("  the two fight. Stop run_tank.sh / control_node_v3.py, keep the")
        print("  LiDAR and FAST-LIO up by hand (CLAUDE.md 11.5), and re-run.")
        return 1
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(int(cfg["encoder_polarity"]))
    time.sleep(0.2)
    mv = board.read_battery_mv()
    _st, _msg = battery_state(mv / 1000.0)
    print(f"battery {_msg}"
          + ("" if _st == "ok" else f"   <-- {_st.upper()}, charge it"))
    print(f"encoders: {metres_per_count(cfg) * 1000:.4f} mm per count")
    reg = read_speed_register(board)
    print(f"speed register readback: {'supported, reads ' + str(reg) if reg is not None else 'not supported'}")

    pose = None
    if not args.no_pose:
        try:
            pose = PoseReader()
            if pose.wait() is None:
                print("no /Odometry within 3 s. Is FAST-LIO running? (use --no-pose to skip it)")
                return 1
            print("FAST-LIO pose: live")
        except Exception as e:                                  # noqa: BLE001
            print(f"could not start the pose reader ({e}). Use --no-pose, or source the ROS env.")
            return 1

    print(f"\n{args.runs} runs at drive lengths {SPIN_UPS_S} s, cut, coast {COAST_S} s.")
    print("About 1.5 m of clear floor ahead. Same surface as the drives (carpet).")
    print("Tape is ALWAYS mark -> REAR EDGE of the chassis, in cm.")

    runs = []
    try:
        for r in range(args.runs):
            spin = SPIN_UPS_S[r % len(SPIN_UPS_S)]
            print(f"\n--- run {r + 1}/{args.runs}   (drive {spin} s, about {100 * 0.34 * spin:.0f} cm)")
            print("  put a TAPE MARK on the floor at the REAR EDGE of the chassis,")
            print("  and do not touch the tank after this.")
            input("  press Enter to drive ")
            raw = run_once(board, cfg, pose, args.cmd, spin)
            for n in raw.get("notes", []):
                print(f"  note: {n}")
            if raw.get("invalid"):
                print(f"  RUN INVALID: {raw['invalid']}")
                print("  Not counted. The board is dropping I2C writes with the bus to itself;")
                print("  charge the battery and try again.")
                continue
            a = analyze(raw, cfg)
            if a["t_wheels_stopped"] != a["t_wheels_stopped"]:
                print(f"  RUN INVALID: the wheels never dropped below {WHEEL_STOPPED_RADPS} rad/s "
                      "after the cut. Not counted.")
                continue
            if a["enc_coast_m"] > 0.25:
                print(f"  RUN INVALID: encoder coast {100 * a['enc_coast_m']:.0f} cm is not a coast, "
                      "a track kept running. Not counted.")
                continue
            print(f"  from {a['v0_radps']:.2f} rad/s = {a['v0_ms']:.3f} m/s"
                  f"   wheels stopped {a['t_wheels_stopped'] - raw['t_cut']:.2f} s after the cut")
            if a["pose_diverged"]:
                print(f"  POSE DIVERGED: max jump {a['pose_max_jump_m']:.1f} m between messages, "
                      f"max span {a['pose_max_span_m']:.0f} m. FAST-LIO needs a restart.")
                print("  Tape vs encoders is still valid for this run.")
            while True:
                s = input("  TAPE: mark -> REAR EDGE now, in cm: ").strip().lower().replace("cm", "")
                try:
                    tape_total = float(s) / 100.0
                    break
                except ValueError:
                    print("    not a number")
            a["tape_total_m"] = tape_total
            a["tape_coast_m"] = tape_total - a["enc_before_cut_m"]
            a["verdict"] = verdict(a["tape_coast_m"], a["enc_coast_m"], a["pose_coast_m"])
            a["notes"] = raw.get("notes", [])
            runs.append(a)

            print(f"\n  {'':22s}{'TAPE':>9s}{'ENCODERS':>10s}{'POSE':>9s}")
            print(f"  {'before the cut':22s}{'-':>9s}{_c(a['enc_before_cut_m']):>10s}{_c(a['pose_before_cut_m'])}")
            print(f"  {'total distance':22s}{_c(a['tape_total_m'])}{_c(a['enc_total_m']):>10s}{_c(a['pose_total_m'])}")
            print(f"  {'coast after the cut':22s}{_c(a['tape_coast_m'])}{_c(a['enc_coast_m']):>10s}{_c(a['pose_coast_m'])}")
            print(f"  (tape coast assumes the encoder scale is exact; the fit below does not)")
            if a["pose_coast_m"] == a["pose_coast_m"]:
                print(f"  pose: {100 * a['pose_sideways_m']:.1f} cm of the coast was SIDEWAYS, "
                      f"yaw swung {a['yaw_swing_after_cut_deg']:.1f} deg after the cut, "
                      f"crept {100 * a['pose_creep_after_wheels_stopped_m']:.1f} cm "
                      f"after the wheels had stopped")
            print(f"  -> {a['verdict']}")
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop(); board.stop()

    if not runs:
        print("\nno valid runs")
        return 1

    def mean(k):
        v = [x[k] for x in runs if isinstance(x.get(k), float) and x[k] == x[k]]
        return float(np.mean(v)) if v else float("nan")

    print("\n" + "=" * 68)
    print(f"RESULT over {len(runs)} valid runs")
    print("=" * 68)
    print(f"  {'':22s}{'TAPE':>9s}{'ENCODERS':>10s}{'POSE':>9s}")
    print(f"  {'total distance':22s}{_c(mean('tape_total_m'))}{_c(mean('enc_total_m')):>10s}{_c(mean('pose_total_m'))}")
    print(f"  {'coast after the cut':22s}{_c(mean('tape_coast_m'))}{_c(mean('enc_coast_m')):>10s}{_c(mean('pose_coast_m'))}")
    n_div = sum(1 for x in runs if x.get("pose_diverged"))
    if n_div:
        print(f"  pose diverged in {n_div} of {len(runs)} runs and is excluded there")
    print()
    fit = fit_scale_and_coast(runs)
    summary = {"battery_mv": mv, "cmd": args.cmd, "runs": runs,
               "mean": {k: mean(k) for k in runs[0] if isinstance(runs[0][k], float)}}
    if fit is not None:
        scale, coast, rms = fit
        summary["fit"] = {"encoder_scale": scale, "chassis_coast_m": coast, "rms_m": rms}
        print(f"  FIT over the different drive lengths:")
        print(f"     encoder scale  {scale:.3f}   (tape metres per encoder metre; 1.000 = the"
              f" {cfg['wheel_radius_m']} m virtual radius is exact)")
        print(f"     CHASSIS COAST  {100 * coast:.1f} cm   (rms residual {100 * rms:.1f} cm)")
        print(f"     encoder coast  {100 * mean('enc_coast_m') * scale:.1f} cm   at that scale")
        print(f"     the sim stops in 16.4 cm (FALL_TAU_S 0.4556, from the pose); wheels 7.9 cm")
        v = verdict(coast, mean("enc_coast_m") * scale, 0.164)
        v = v.replace("the pose overstated the coast", "the 0.164 m was the pose, not the chassis")
    else:
        v = verdict(mean("tape_coast_m"), mean("enc_coast_m"), mean("pose_coast_m"))
        print("  (fewer than two valid runs at different lengths: no scale/coast fit;")
        print("   the verdict below assumes the encoder scale is exact)")
    summary["verdict"] = v
    print(f"\n  {v}")
    if "ENCODERS" in v:
        print("  -> set FALL_TAU_S = FALL_TAU_S_WHEELS and STOPPING_DISTANCE_M to the chassis")
        print("     coast above in sim/tank_spec_sim.py, re-run the gates, then train.")
    elif "POSE" in v:
        print("  -> the sim's 0.4556 s coast stands. Leave tank_spec_sim.py alone.")
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
