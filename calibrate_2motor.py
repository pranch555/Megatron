"""calibrate_2motor.py - full calibration for the 2-motor tracked chassis.

Replaces motor_calibrate.py on this robot. That script assumes four driven
wheels and probes with open-loop PWM, neither of which is true here:

  - this chassis has ONE motor per side, on board channels 0 and 1
  - the board's open-loop PWM path (0x1F) does not turn these motors at all,
    while the closed-loop speed path (0x33) works fine
  - the motor type register is volatile and resets to 0 on power cycle, which
    silently disables driving, so it is written at the top of every run

Produces tank_hw_config.json. Nothing is written until every step succeeds.

TRACKS IN THE AIR on a stand for steps 2, 4 and 5.

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python calibrate_2motor.py
"""

import math
import sys
import time

from motor_bridge import (
    DEFAULT_ADDRESS,
    DEFAULT_BUS,
    MOTOR_TYPE_JGB37_520,
    HiwonderEMM,
    open_smbus,
    save_config,
)
from motor_bridge import battery_state
from motor_id import wait_quiet

# Pass --counts-per-rev N to skip the hand measurement in step 3.
KNOWN_CPR = None
for _i, _a in enumerate(sys.argv):
    if _a == "--counts-per-rev" and _i + 1 < len(sys.argv):
        KNOWN_CPR = float(sys.argv[_i + 1])

SPIN_SPEED = 30
SPIN_S = 1.5
SPINUP_S = 1.0          # let the closed loop reach the commanded speed
                        # before the encoder window opens (see spin())
SETTLE_S = 0.6
MOVED_COUNTS = 50
# Dense at the bottom: on this chassis the linear region ends near 45,
# so a ladder weighted to the top produces almost no fittable points.
SPEED_LADDER = (5, 10, 15, 20, 25, 30, 35, 40, 45, 55, 70, 85, 100)
LINEAR_TOL = 1.05       # a point is saturated if command/speed exceeds
                        # the best ratio by more than this factor
POLICY_PEAK_RADPS = 12.4      # what the navigator asks for at full speed
SIDES = ("left", "right")


class Abort(Exception):
    pass


def banner(n, title):
    print(f"\n{'=' * 68}\nSTEP {n}: {title}\n{'=' * 68}")


def ask(prompt, valid):
    while True:
        a = input(f"  {prompt} [{'/'.join(valid)}]: ").strip().lower()
        if a in valid:
            return a
        print(f"please answer one of {valid}")


def ask_float(prompt, default):
    while True:
        a = input(f"  {prompt} (default {default:g}): ").strip()
        if not a:
            return float(default)
        try:
            return float(a)
        except ValueError:
            print("    that is not a number")


def spin(board, cmd, hold=SPIN_S, spinup=0.0):
    """Closed-loop command, hands off. Returns (deltas, elapsed seconds).

    `spinup` seconds are run BEFORE the encoder window opens. These motors
    take roughly 0.6 s to reach a commanded speed, and counting through that
    ramp drags the measured average well below the steady value: a 1.2 s
    window read 22% low against a 3.0 s floor measurement of the same command.
    Any measurement used to fit the speed scale must skip the transient.
    """
    wait_quiet(board)
    if spinup > 0.0:
        board.set_speed(cmd)
        time.sleep(spinup)
        before = board.read_encoders()
        t0 = time.monotonic()
    else:
        before = board.read_encoders()
        t0 = time.monotonic()
        board.set_speed(cmd)
    time.sleep(hold)
    e1 = board.read_encoders()
    dt = time.monotonic() - t0
    board.set_speed([0, 0, 0, 0])
    time.sleep(SETTLE_S)
    return [a - b for a, b in zip(e1, before)], dt


# ---------------------------------------------------------------------------


def step1_board(board):
    banner(1, "board, battery and motor type")
    mv = board.read_battery_mv()
    v = mv / 1000.0
    print(f"  battery {mv} mV = {v:.2f} V")

    # The fix that made everything work: this register is volatile.
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(0)
    time.sleep(0.2)
    got = board.get_motor_type()
    if got != MOTOR_TYPE_JGB37_520:
        raise Abort(f"board would not accept motor type "
                    f"{MOTOR_TYPE_JGB37_520}, it reports {got}")
    print(f"  motor type {got} (JGB37-520) set, encoder polarity 0")

    _st, _msg = battery_state(v)
    if _st != "ok":
        print(f"  WARNING: {_msg} Steps 1 to 4 are fine")
        print(f"  at this voltage but STEP 5 measures top speed, which scales")
        print(f"  with voltage. Swap to the charged pack before step 5 or the")
        print(f"  speed scale written to the config will be wrong.")
        if ask("  continue anyway", ["y", "n"]) == "n":
            raise Abort("stopped so you can swap the battery")
    return v


def step2_map(board):
    banner(2, "which channel drives which track, and which way")
    print("  Each channel is spun on its own with the closed-loop path.")
    print("  TRACKS IN THE AIR, HANDS OFF.")
    input("  press Enter when the tank is on a stand ")

    channels, signs, enc_signs = {}, {}, {}
    for ch in (0, 1):
        print(f"\n  spinning channel {ch} ...")
        d, _ = spin(board, [SPIN_SPEED if i == ch else 0 for i in range(4)])
        print(f"    encoder deltas: {d}")
        if abs(d[ch]) < MOVED_COUNTS:
            raise Abort(
                f"channel {ch} did not turn. Its encoder moved {d[ch]} counts. "
                f"Check the motor plug, then swap the two motor connectors and "
                f"re-run: if the fault follows the plug the motor is bad, if it "
                f"stays on channel {ch} the board driver is bad."
            )
        side = ask("which track ran", ["left", "right"])
        if side in channels:
            raise Abort(f"you assigned {side} twice; re-run and watch closely")
        fb = ask("did it drive the tank forward or backward", ["f", "b"])
        channels[side] = ch
        signs[side] = 1 if fb == "f" else -1
        enc_signs[side] = (1 if d[ch] > 0 else -1) * signs[side]
        print(f"    -> {side}: channel {ch}, command sign {signs[side]:+d}, "
              f"encoder sign {enc_signs[side]:+d}")

    if len(channels) != 2:
        raise Abort(f"only mapped {sorted(channels)}; both sides are required")
    return channels, signs, enc_signs


def step3_counts_per_rev(board, channels, enc_signs, known=None):
    banner(3, "encoder counts per wheel revolution")
    if known is not None:
        print(f"  using the supplied value {known:.1f} counts per revolution.")
        print("  This comes from verify_geometry.py part 2, which measures real")
        print("  travel with a tape and is far more reliable than counting turns")
        print("  by eye. Skipping the hand measurement.")
        return float(known)
    print("  This is measured by hand, so battery voltage does not matter.")
    print("  It is the number that converts encoder counts into rad/s, so an")
    print("  error here scales every speed the robot reports and commands.")

    per_side = {}
    for side in SIDES:
        ch = channels[side]
        print(f"\n  {side.upper()} wheel (channel {ch}):")
        print(f"    Put a piece of tape on the {side} driven wheel as a mark.")
        input("    press Enter with the mark at a reference point ")
        turns = ask_float("    how many full FORWARD turns will you make", 5)
        before = board.read_encoders()[ch]
        input("    turn the wheel that many times now, then press Enter ")
        after = board.read_encoders()[ch]
        delta = (after - before) * enc_signs[side]

        if abs(delta) < 50:
            raise Abort(
                f"the {side} encoder barely changed ({delta} counts) while you "
                f"turned the wheel. Either the wheel did not turn or that "
                f"encoder stopped working."
            )
        if delta < 0:
            print(f"    counts went DOWN ({delta}) while turning forward, so "
                  f"the encoder sign from step 2 disagrees. Using this one.")
            delta = -delta
        cpr = delta / turns
        print(f"    {delta} counts over {turns:g} turns -> "
              f"{cpr:.1f} counts per revolution")
        per_side[side] = cpr

    lo, hi = min(per_side.values()), max(per_side.values())
    spread = (hi - lo) / hi
    print(f"\n  left {per_side['left']:.1f}, right {per_side['right']:.1f}, "
          f"spread {spread * 100:.1f}%")
    if spread > 0.10:
        raise Abort(
            "the two sides disagree by more than 10% on counts per rev. They "
            "are the same motor model, so one of the two hand counts is wrong. "
            "Re-run this step and count turns carefully."
        )
    cpr = 0.5 * (per_side["left"] + per_side["right"])
    print(f"  using the mean: {cpr:.1f} counts per revolution")
    return cpr


def step4_speed_scale(board, channels, signs, enc_signs, cpr):
    banner(4, "speed scale and top speed")
    mv = board.read_battery_mv()
    _st, _msg = battery_state(mv / 1000.0)
    print(f"  battery {_msg}")
    if _st != "ok":
        print(f"  WARNING: {_st.upper()} - top speed scales with voltage.")
        if ask("  continue anyway", ["y", "n"]) == "n":
            raise Abort("stopped so you can swap the battery")

    print("  Both tracks are commanded together at a ladder of speeds.")
    print("  TRACKS IN THE AIR, HANDS OFF.")
    input("  press Enter to start ")

    samples = []
    for cmd in SPEED_LADDER:
        vec = [0, 0, 0, 0]
        for side in SIDES:
            vec[channels[side]] = cmd * signs[side]
        d, dt = spin(board, vec, hold=2.0, spinup=SPINUP_S)

        radps = {}
        for side in SIDES:
            ch = channels[side]
            revs = (d[ch] * enc_signs[side]) / cpr
            radps[side] = revs * 2.0 * math.pi / dt
        mean = 0.5 * (radps["left"] + radps["right"])
        spread = abs(radps["left"] - radps["right"])
        samples.append((cmd, mean, spread))
        print(f"    command {cmd:4d} -> {mean:6.2f} rad/s   "
              f"(left {radps['left']:6.2f}, right {radps['right']:6.2f}, "
              f"spread {spread:4.2f})")

    board.stop()

    usable = [(c, r) for c, r, _ in samples if r > 0.2]
    if len(usable) < 3:
        raise Abort(
            "the wheels barely turned under closed-loop speed commands, so the "
            "speed scale cannot be fitted. Re-check step 1 (motor type) and "
            "the battery."
        )

    # Saturated points MUST be excluded before fitting. In the linear region
    # the ratio command/speed is constant; once the motor tops out the command
    # keeps rising while the speed does not, which inflates the ratio and drags
    # a through-origin fit upwards. Fitting over everything is how a 15.3 slope
    # becomes a 24.2 slope, over-commanding every low speed by 59 percent.
    ratios = [(c / r, c, r) for c, r in usable]
    base = min(t[0] for t in ratios)
    linear = [(c, r) for ratio, c, r in ratios if ratio <= base * LINEAR_TOL]
    dropped = [c for ratio, c, r in ratios if ratio > base * LINEAR_TOL]

    if dropped:
        print(f"\n  saturated, EXCLUDED from the fit: commands {dropped}")
    if len(linear) < 2:
        raise Abort(
            "fewer than two points landed in the linear region, so the speed "
            "scale cannot be fitted. Charge the battery and re-run."
        )

    num = sum(c * r for c, r in linear)
    den = sum(r * r for _, r in linear)
    counts_per_radps = num / den
    max_wheel_radps = max(r for _, r in usable)
    knee = max(c for c, _ in linear)

    print(f"  fitted over commands {[c for c, _ in linear]}")
    print(f"\n  speed scale : {counts_per_radps:.3f} board units per rad/s")
    print(f"  linear up to: command {knee} "
          f"({knee / counts_per_radps:.2f} rad/s)")
    print(f"  top speed   : {max_wheel_radps:.2f} rad/s (NO LOAD, in the air, "
          f"reached only in the saturated region)")

    worst_spread = max(s for _, _, s in samples)
    if worst_spread > 0.15 * max_wheel_radps:
        print(f"  WARNING: the two sides differ by up to {worst_spread:.2f} "
              f"rad/s. The tank will pull to one side.")

    if max_wheel_radps < POLICY_PEAK_RADPS:
        print(f"  WARNING: the policy asks for up to {POLICY_PEAK_RADPS} rad/s "
              f"but this tank reaches only {max_wheel_radps:.2f} rad/s with no "
              f"load. It will saturate on fast turns.")
    elif max_wheel_radps < 1.2 * POLICY_PEAK_RADPS:
        print(f"  CAUTION: {max_wheel_radps:.2f} rad/s clears the "
              f"{POLICY_PEAK_RADPS} rad/s the policy needs, but only just, and "
              f"this was measured with no load. On the floor it will be lower.")
    else:
        print(f"  headroom is fine: policy peaks near {POLICY_PEAK_RADPS} "
              f"rad/s, tank reaches {max_wheel_radps:.2f} rad/s unloaded.")
    return counts_per_radps, max_wheel_radps, knee, samples


def step5_verify(board, channels, signs, cpr, counts_per_radps):
    banner(5, "differential check")
    print("  Straight-ahead, then a spin in place. This is the only test that")
    print("  proves the two command signs are right relative to each other.")
    print("  TRACKS IN THE AIR, HANDS OFF.")
    input("  press Enter to start ")

    vec = [0, 0, 0, 0]
    for side in SIDES:
        vec[channels[side]] = 40 * signs[side]
    print("\n  both tracks FORWARD ...")
    spin(board, vec, hold=2.0)
    a = ask("  did BOTH tracks run forward together", ["y", "n"])
    if a == "n":
        raise Abort(
            "the two sides do not agree on forward, so the command signs are "
            "wrong. Re-run step 2 and answer the forward/backward question "
            "carefully for each side."
        )

    vec = [0, 0, 0, 0]
    vec[channels["left"]] = 40 * signs["left"]
    vec[channels["right"]] = -40 * signs["right"]
    print("\n  left FORWARD, right BACKWARD (spin right in place) ...")
    spin(board, vec, hold=2.0)
    a = ask("  did the tracks run in OPPOSITE directions", ["y", "n"])
    if a == "n":
        raise Abort("the differential command did not produce opposite motion; "
                    "the channel map or signs are wrong")
    print("\n  differential drive confirmed.")


def main():
    bus = open_smbus(DEFAULT_BUS)
    board = HiwonderEMM(bus, DEFAULT_ADDRESS)
    try:
        step1_board(board)
        channels, signs, enc_signs = step2_map(board)
        cpr = step3_counts_per_rev(board, channels, enc_signs, KNOWN_CPR)
        cprs, max_radps, knee, samples = step4_speed_scale(
            board, channels, signs, enc_signs, cpr)
        step5_verify(board, channels, signs, cpr, cprs)

        cfg = {
            "i2c_bus": DEFAULT_BUS,
            "address": DEFAULT_ADDRESS,
            "motor_type": MOTOR_TYPE_JGB37_520,
            "encoder_polarity": 0,
            "channels": channels,
            "signs": signs,
            "encoder_signs": enc_signs,
            "counts_per_rev": round(cpr, 2),
            "counts_per_radps": round(cprs, 4),
            # Cap commands at the linear knee so requested rad/s is actually
            # delivered. Above it the board still moves but tracking is a lie.
            "max_speed_counts": int(knee),
            "max_wheel_radps": round(max_radps, 3),
            # The VIRTUAL wheel the policy was trained on. counts_per_rev is
            # scaled to match it, so encoder counts convert to the same
            # rad/s the simulator would have reported for this body motion.
            "wheel_radius_m": 0.044,
            "speed_ema": 0.0,
        }
        save_config(cfg)
        print(f"\n{'=' * 68}\nWROTE tank_hw_config.json\n{'=' * 68}")
        for k in sorted(cfg):
            print(f"  {k}: {cfg[k]}")
        print("\n  speed ladder for the record:")
        for c, r, s in samples:
            print(f"    {c:4d} -> {r:6.2f} rad/s (side spread {s:4.2f})")

    except Abort as e:
        print(f"\nSTOPPED: {e}")
        print("nothing was written.")
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted, nothing was written.")
        return 1
    finally:
        board.stop()
        print("\nmotors stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
