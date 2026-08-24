"""measure_fall_tau.py - how the tank slows down, ON THE FLOOR.

`characterize.py` A3 measured the fall time constant with the TRACKS IN THE AIR
and got 0.261 s. That number only has to slow the rotor and the gearbox. On the
floor the whole 2.8 kg robot coasts, and reproducing the measured 0.164 m
stopping distance in simulation needed 0.4556 s. The two disagree by 1.7x, and
the floor value is the one the sim must use.

This measures it directly, and answers a second question the plan currently
assumes rather than knows:

    IS THE DECAY EXPONENTIAL AT ALL?

  - viscous drag  -> v = v0 * exp(-t/tau)      speed decays, never quite zero
  - Coulomb friction -> v = v0 - a*t           constant deceleration, stops dead

A first-order lag is the exponential model. If the real decay is closer to
linear, the simulator should use a constant deceleration instead, and a fitted
"tau" would be a number with no physical meaning. Both models are fitted and
compared by R^2, so the data decides.

Encoders only - no LiDAR and no FAST-LIO needed.

ON THE FLOOR, about 2 m clear ahead. Three runs, roughly 20 s.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_fall_tau.py
"""

import json
import math
import sys
import time

import numpy as np

from motor_bridge import MOTOR_TYPE_JGB37_520, HiwonderEMM, load_config, open_smbus

DRIVE_CMD = 40          # top of the linear region
SPIN_UP_S = 1.6         # long enough to reach steady speed
COAST_S = 2.5           # watch the whole decay
SAMPLE_HZ = 100.0       # 10 ms; tau is 0.26-0.46 s so this resolves it well
RUNS = 3
OUT = "tank_fall_tau.json"


def sample_decay(board, ch, es, cpr, cmd_vec):
    """Drive up to speed, cut the command, and record the wheel-speed decay."""
    board.set_speed(cmd_vec)
    time.sleep(SPIN_UP_S)

    prev = board.read_encoders()
    tprev = time.monotonic()
    board.set_speed([0, 0, 0, 0])           # the instant the coast begins
    t0 = tprev

    ts, vs = [], []
    n = int(COAST_S * SAMPLE_HZ)
    for i in range(n):
        target = t0 + (i + 1) / SAMPLE_HZ
        dt_sleep = target - time.monotonic()
        if dt_sleep > 0:
            time.sleep(dt_sleep)
        cur = board.read_encoders()
        now = time.monotonic()
        dt = now - tprev
        if dt <= 0:
            continue
        rad = [((cur[ch[k]] - prev[ch[k]]) * es[k] / cpr) * 2.0 * math.pi / dt
               for k in ("left", "right")]
        ts.append(0.5 * (now + tprev) - t0)   # mid-interval: this is an average
        vs.append(0.5 * (rad[0] + rad[1]))
        prev, tprev = cur, now
    board.stop()
    return np.array(ts), np.array(vs)


def fit_models(t, v, v0):
    """Fit exponential and linear decay. Returns a dict of both plus R^2."""
    # Fit over 15%-90% of v0: above 90% is the command latency, below 15% is
    # encoder quantisation noise where a log fit blows up.
    m = (v > 0.15 * v0) & (v < 0.90 * v0)
    out = {"n_fit": int(m.sum())}
    if m.sum() < 6:
        return out

    tf, vf = t[m], v[m]

    # exponential: ln(v) = ln(v0) - t/tau
    A = np.column_stack([tf, np.ones_like(tf)])
    sol, *_ = np.linalg.lstsq(A, np.log(vf), rcond=None)
    tau = -1.0 / sol[0] if sol[0] < 0 else float("nan")
    pred_exp = math.exp(sol[1]) * np.exp(-tf / tau) if tau == tau else vf * 0
    ss_exp = 1.0 - np.sum((vf - pred_exp) ** 2) / np.sum((vf - vf.mean()) ** 2)

    # linear: v = v0 - a t
    sol_l, *_ = np.linalg.lstsq(A, vf, rcond=None)
    accel = -sol_l[0]
    pred_lin = A @ sol_l
    ss_lin = 1.0 - np.sum((vf - pred_lin) ** 2) / np.sum((vf - vf.mean()) ** 2)

    # the 36.8% crossing, model-free
    below = np.where(v <= 0.368 * v0)[0]
    t368 = float(t[below[0]]) if len(below) else float("nan")

    out.update({
        "tau_exp_s": round(float(tau), 4),
        "r2_exp": round(float(ss_exp), 5),
        "decel_lin_radps2": round(float(accel), 3),
        "r2_lin": round(float(ss_lin), 5),
        "t_368_s": round(t368, 4),
    })
    return out


def main():
    cfg = load_config()
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(int(cfg["encoder_polarity"]))
    time.sleep(0.2)

    ch = {k: int(cfg["channels"][k]) for k in ("left", "right")}
    es = {k: int(cfg["encoder_signs"][k]) for k in ("left", "right")}
    sg = {k: int(cfg["signs"][k]) for k in ("left", "right")}
    cpr = float(cfg["counts_per_rev"])
    radius = float(cfg["wheel_radius_m"])

    cmd_vec = [0, 0, 0, 0]
    cmd_vec[ch["left"]] = DRIVE_CMD * sg["left"]
    cmd_vec[ch["right"]] = DRIVE_CMD * sg["right"]

    mv = board.read_battery_mv()
    print(f"battery {mv} mV = {mv / 1000.0:.2f} V")
    print(f"\nON THE FLOOR, about 2 m clear ahead. {RUNS} runs.")
    print("Each: accelerate 1.6 s, cut the command, record the coast.")
    input("press Enter to start ")

    runs = []
    try:
        for r in range(RUNS):
            print(f"\n  run {r + 1}/{RUNS} ...")
            t, v = sample_decay(board, ch, es, cpr, cmd_vec)
            if len(v) < 20:
                print("    too few samples, skipping")
                continue
            v0 = float(np.median(v[:3]))
            fit = fit_models(t, v, v0)
            # distance the wheels travelled during the coast
            _integrate = getattr(np, "trapezoid", np.trapz)   # numpy 2 rename
            dist = float(_integrate(np.clip(v, 0, None), t) * radius)
            fit["v0_radps"] = round(v0, 3)
            fit["v0_ms"] = round(v0 * radius, 4)
            fit["coast_distance_m"] = round(dist, 4)
            runs.append(fit)
            print(f"    from {v0:.2f} rad/s ({v0 * radius:.3f} m/s)")
            if "tau_exp_s" in fit:
                print(f"    exponential: tau {fit['tau_exp_s']:.3f} s   "
                      f"R^2 {fit['r2_exp']:.4f}")
                print(f"    linear     : {fit['decel_lin_radps2']:.2f} rad/s^2  "
                      f"R^2 {fit['r2_lin']:.4f}")
                print(f"    36.8% crossing at {fit['t_368_s']:.3f} s")
            print(f"    coast distance {dist:.3f} m "
                  f"(measured before: 0.164 m)")
            if r < RUNS - 1:
                input("    reposition if needed, press Enter for the next run ")
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()

    if not runs:
        print("\nno usable runs")
        return 1

    good = [r for r in runs if "tau_exp_s" in r]
    print("\n" + "=" * 68)
    print("RESULT")
    print("=" * 68)
    if good:
        taus = [r["tau_exp_s"] for r in good]
        r2e = float(np.mean([r["r2_exp"] for r in good]))
        r2l = float(np.mean([r["r2_lin"] for r in good]))
        dec = [r["decel_lin_radps2"] for r in good]
        dists = [r["coast_distance_m"] for r in good]
        print(f"  FALL TAU ON THE FLOOR: {np.mean(taus):.3f} s "
              f"(spread {max(taus) - min(taus):.3f})")
        print(f"    tracks in the air was 0.261 s; the sim needed 0.4556 s")
        print(f"  coast distance {np.mean(dists):.3f} m "
              f"(Phase B measured 0.164 m)")
        print()
        print(f"  WHICH MODEL FITS?   exponential R^2 {r2e:.4f}   "
              f"linear R^2 {r2l:.4f}")
        if r2e > r2l + 0.02:
            print("    -> EXPONENTIAL. Viscous drag dominates; a first-order")
            print("       lag is the right sim model and tau is meaningful.")
            model = "exponential"
        elif r2l > r2e + 0.02:
            print("    -> LINEAR. Coulomb friction dominates: the tank decays")
            print("       at a CONSTANT deceleration and stops dead. A")
            print("       first-order lag is the wrong model, and any 'tau' is")
            print(f"       a curve-fit artifact. Use {np.mean(dec):.2f} rad/s^2.")
            model = "linear"
        else:
            print("    -> INDISTINGUISHABLE over this range. Either model")
            print("       reproduces the behaviour; keep the first-order lag")
            print("       since the rest of the sim already uses one.")
            model = "ambiguous"
    else:
        model = "unknown"

    out = {"runs": runs, "battery_mv": mv, "drive_cmd": DRIVE_CMD,
           "sample_hz": SAMPLE_HZ, "best_model": model}
    if good:
        out["fall_tau_floor_s"] = round(float(np.mean(taus)), 4)
        out["decel_linear_radps2"] = round(float(np.mean(dec)), 3)
        out["coast_distance_m"] = round(float(np.mean(dists)), 4)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"\nWROTE {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
