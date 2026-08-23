"""measure_encoder_scale.py - how many real metres is an encoder metre?

Push the tank a measured distance BY HAND and read the encoders. No motors,
no coast, no dynamics, no LiDAR. Two minutes.

WHY THIS IS THE MISSING PIECE. measure_coast_3way.py measured, over six runs
on carpet, that the tape reads about 3 cm further than the encoders account
for. That is EITHER a few per cent of encoder scale error OR about 3 cm of
real skid at every stop, and driving cannot separate them: a scale error
grows with the distance driven, a skid does not, and over 40-100 cm runs with
+-1 cm of tape noise the two models are 2.6 cm apart. Two sessions of the same
test fitted 8.4 cm and 11.4 cm of chassis coast from the same setup, because
the fit extrapolates from 35-90 cm back to zero and a 4.6% slope wobble swings
the intercept 3 cm.

Pushing removes the ambiguity: there is no braking, so there is nothing to
skid. Whatever gap remains between tape and encoders over a 1 m push IS the
scale. Then

    chassis coast = scale x encoder coast + skid

has one unknown left, and the coast test's numbers finish it.

The encoder distance constant under test is 2*pi*wheel_radius_m/counts_per_rev
from tank_hw_config.json, currently 0.0870 mm per count - the (0.044, 3177)
"virtual" pairing, which is numerically identical to the physical (0.02743 m
rolling radius, 1980 counts/rev). A scale of 1.048 would mean the true rolling
radius is 0.02875 m rather than 0.02743, i.e. 1.3 mm more - well inside what
belt thickness, tread and track tension can account for, so this is a real
candidate and not a stretch.

IF THE TANK WILL NOT PUSH - THE BOARD IS HOLDING THE MOTORS. A closed-loop
speed controller commanded to zero does not coast, it actively resists being
turned, so `board.stop()` leaves the tracks locked. This script therefore
sets the motor type register to 0 ("no motor") for the duration, which is how
the board is told to stop driving at all (CLAUDE.md 11.2 records that a board
in type 0 silently refuses to drive - here that is the feature). It restores
type 3 on the way out, and the register is volatile anyway, so a power cycle
also clears it.

The encoder counter is hardware and keeps counting with the motors released,
but that is checked rather than assumed: the script asks for a short shove
first and refuses to continue if no counts arrive.

If it STILL will not turn after the release, the gearbox is not backdrivable
and hand-pushing cannot measure this. Do not lift the tank and roll the
tracks by hand instead: that measures the belt's own perimeter travel, which
is not the same as what the track does against carpet, and the difference is
exactly the quantity in question. Use the multi-stop test in COAST_HANDOFF.md
section 7, which needs no pushing at all.

HOW TO PUSH. Along a wall or a straightedge so it tracks straight. Slowly and
steadily - a shove can make the tracks slip on the carpet, which is the one
thing that would corrupt this. Do not lift it. Push from the CHASSIS, not the
tracks. The reverse leg checks itself: pushing back the same distance must
return the encoders to zero.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_encoder_scale.py
    /mnt/ssd/tank_venv/bin/python measure_encoder_scale.py --distance 150 --reps 4
"""

import argparse
import json
import math
import sys
import time

import numpy as np

from motor_bridge import (MOTOR_TYPE_JGB37_520, MOTOR_TYPE_NONE, HiwonderEMM,
                          load_config, open_smbus)

OUT = "tank_encoder_scale.json"
RETURN_TOL_CM = 2.0        # forward+back should cancel to within this


def metres_per_count(cfg):
    return 2.0 * math.pi * float(cfg["wheel_radius_m"]) / float(cfg["counts_per_rev"])


def enc_metres(e0, e1, ch, es, mpc):
    dl = (e1[ch["left"]] - e0[ch["left"]]) * es["left"]
    dr = (e1[ch["right"]] - e0[ch["right"]]) * es["right"]
    return 0.5 * (dl + dr) * mpc


def track_metres(e0, e1, ch, es, mpc):
    """Each track separately - they must agree, or the push was crooked."""
    return ((e1[ch["left"]] - e0[ch["left"]]) * es["left"] * mpc,
            (e1[ch["right"]] - e0[ch["right"]]) * es["right"] * mpc)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--distance", type=float, default=100.0,
                    help="cm to push each leg (default 100; longer is more precise)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-return", action="store_true",
                    help="skip the push-back leg (loses the slip self-check)")
    args = ap.parse_args()
    D = args.distance / 100.0

    cfg = load_config()
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    board.stop()                          # motors must be silent throughout
    board.set_encoder_polarity(int(cfg["encoder_polarity"]))
    time.sleep(0.2)
    ch = {k: int(cfg["channels"][k]) for k in ("left", "right")}
    es = {k: int(cfg["encoder_signs"][k]) for k in ("left", "right")}
    mpc = metres_per_count(cfg)

    # RELEASE THE MOTORS. Type 0 tells the board there is no motor attached, so
    # it stops driving and stops holding. Without this the closed-loop
    # controller resists every push and the tracks slide instead of rolling.
    board.set_motor_type(MOTOR_TYPE_NONE)
    time.sleep(0.2)
    print(f"battery {board.read_battery_mv() / 1000.0:.2f} V   (motors RELEASED: type "
          f"{board.get_motor_type()} = no motor, restored on exit)")
    print(f"encoder constant under test: {mpc * 1000:.4f} mm per count")
    print(f"  = 2*pi*{cfg['wheel_radius_m']}/{cfg['counts_per_rev']}, same as 2*pi*0.02743/1980")
    # Prove the counter still runs with the motors released, before anyone
    # measures a careful 1 m push against an encoder that is not counting.
    print("\nCHECK: the tracks should now turn freely.")
    e0 = board.read_encoders()
    input("  give the tank a short shove (10-20 cm) and press Enter ")
    e1 = board.read_encoders()
    moved = enc_metres(e0, e1, ch, es, mpc)
    tl, tr = track_metres(e0, e1, ch, es, mpc)
    print(f"  encoders moved {100 * moved:+.1f} cm  (L {100 * tl:+.1f}, R {100 * tr:+.1f})")
    if abs(moved) < 0.03:
        board.set_motor_type(MOTOR_TYPE_JGB37_520)
        print("\n  THE WHEELS ARE NOT TURNING, or the encoders are not counting.")
        print("  If the tracks physically would not move: the gearbox is not")
        print("  backdrivable and this test cannot work. Do NOT lift the tank and")
        print("  roll the tracks by hand - that measures belt travel, not ground")
        print("  contact. Use the multi-stop test instead (COAST_HANDOFF.md 7).")
        print("  If the tracks DID move but the counts did not: the encoder counter")
        print("  needs the motor type set, so this approach cannot work either.")
        return 1
    print("  good, the counter is live with the motors released.")

    print(f"\n{args.reps} reps. Each: push forward {args.distance:.0f} cm, then back {args.distance:.0f} cm.")
    print("Along a wall or straightedge. SLOWLY - a shove slips the tracks and ruins it.")

    reps = []
    try:
        for r in range(args.reps):
            print(f"\n--- rep {r + 1}/{args.reps}")
            input(f"  line the tank up, mark the floor at the REAR EDGE, then press Enter ")
            e0 = board.read_encoders()
            input(f"  now push it forward exactly {args.distance:.0f} cm, then press Enter ")
            e1 = board.read_encoders()
            fwd = enc_metres(e0, e1, ch, es, mpc)
            tl, tr = track_metres(e0, e1, ch, es, mpc)
            scale_f = D / fwd if abs(fwd) > 1e-6 else float("nan")
            print(f"     encoders read {100 * fwd:6.2f} cm   (L {100 * tl:.2f}, R {100 * tr:.2f})"
                  f"   -> scale {scale_f:.4f}")
            if abs(tl - tr) > 0.02:
                print(f"     WARNING: the tracks disagree by {100 * abs(tl - tr):.1f} cm - the push"
                      " was crooked or one track slipped. Consider redoing this rep.")
            rep = {"forward_enc_m": fwd, "scale_forward": scale_f,
                   "left_m": tl, "right_m": tr}

            if not args.no_return:
                input(f"  now push it BACK {args.distance:.0f} cm to the mark, then press Enter ")
                e2 = board.read_encoders()
                back = enc_metres(e1, e2, ch, es, mpc)
                net = enc_metres(e0, e2, ch, es, mpc)
                rep["back_enc_m"] = back
                rep["net_enc_m"] = net
                rep["scale_back"] = D / abs(back) if abs(back) > 1e-6 else float("nan")
                print(f"     back {100 * abs(back):6.2f} cm -> scale {rep['scale_back']:.4f}"
                      f"   net after the round trip {100 * net:+.2f} cm")
                if abs(net) > RETURN_TOL_CM / 100.0:
                    print(f"     WARNING: the round trip did not close to {RETURN_TOL_CM:.0f} cm."
                          " A track slipped while pushing; this rep is unreliable.")
                    rep["suspect"] = True
            reps.append(rep)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.set_motor_type(MOTOR_TYPE_JGB37_520)   # restore before anything drives
        board.stop()
        print(f"\n  motors restored: type {board.get_motor_type()}")

    good = [r for r in reps if not r.get("suspect")]
    if not good:
        print("\nno usable reps")
        return 1

    scales = [r["scale_forward"] for r in good if r["scale_forward"] == r["scale_forward"]]
    scales += [r["scale_back"] for r in good
               if r.get("scale_back") == r.get("scale_back") and "scale_back" in r]
    s = float(np.mean(scales))
    sd = float(np.std(scales))
    print("\n" + "=" * 68)
    print(f"ENCODER SCALE over {len(scales)} legs: {s:.4f} +/- {sd:.4f}")
    print("=" * 68)
    print(f"  one encoder metre is {s:.4f} real metres")
    print(f"  implied rolling radius {float(cfg['wheel_radius_m']) * s:.5f} m virtual"
          f"  =  {0.02743 * s:.5f} m physical   (recorded: 0.02743)")

    # finish the coast question with the 2026-08-22 numbers
    ENC_COAST_M = 0.0805        # six runs, measure_coast_3way, spread 7.9-8.3 cm
    TAPE_COAST_M = 0.111        # tape total minus encoder pre-cut distance, both sessions
    chassis = s * ENC_COAST_M
    skid = TAPE_COAST_M - chassis
    print(f"\n  APPLIED TO THE COAST (encoder coast {100 * ENC_COAST_M:.1f} cm, tape {100 * TAPE_COAST_M:.1f} cm):")
    print(f"     wheels rolled          {100 * chassis:5.1f} cm of real ground")
    print(f"     tape says the chassis  {100 * TAPE_COAST_M:5.1f} cm")
    print(f"     SKID                   {100 * skid:+5.1f} cm")
    if abs(skid) < 0.015:
        print("     -> no meaningful skid. CHASSIS COAST = "
              f"{100 * chassis:.1f} cm")
    else:
        print(f"     -> real skid of {100 * skid:.1f} cm. CHASSIS COAST = "
              f"{100 * TAPE_COAST_M:.1f} cm")
    coast = chassis if abs(skid) < 0.015 else TAPE_COAST_M
    print(f"\n  the sim currently stops in 16.4 cm (FALL_TAU_S 0.4556).")
    print(f"  FALL_TAU_S should be {0.4556 * coast / 0.164:.4f}  "
          f"(0.4556 x {100 * coast:.1f}/16.4)")

    json.dump({"scale": s, "scale_sd": sd, "legs": len(scales),
               "distance_cm": args.distance, "reps": reps,
               "chassis_coast_m": coast,
               "implied_fall_tau_s": 0.4556 * coast / 0.164},
              open(OUT, "w"), indent=2)
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
