"""verify_geometry.py - settle counts_per_rev and the effective wheel radius.

The hand measurement in calibrate_2motor.py step 3 gave 7945 counts per wheel
revolution, which implies the motor runs 4.6x below its nameplate 150 RPM. The
label says 45:1, and a standard 11 PPR quadrature encoder on a 45:1 gearbox
gives 11 x 4 x 45 = 1980 counts per revolution, exactly 4x less. That version
matches the nameplate. The likely cause of the error is marking a large road
wheel instead of the small drive sprocket the motor actually turns.

PART 1 settles it without any counting: the wheel is driven until the encoder
has accumulated exactly one revolution's worth of counts under the OLD value,
then you simply say how many turns the mark actually made.

PART 2 measures the effective wheel radius by driving a measured distance on
the floor, which is the only number that matters for converting wheel speed
into body speed. wheel_radius_m has never been verified against the real robot.

Writes nothing. Run PART 1 with the tracks in the air, PART 2 on open floor.

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python verify_geometry.py
"""

import math
import sys
import time

from motor_bridge import (
    DEFAULT_ADDRESS,
    DEFAULT_BUS,
    MOTOR_TYPE_JGB37_520,
    HiwonderEMM,
    load_config,
    open_smbus,
)

OLD_CPR = 7945.3          # what step 3 measured
ALT_CPR = 11 * 4 * 45     # 1980, what an 11 PPR encoder on 45:1 gives
PART1_SPEED = 8           # gentle, so the mark is easy to follow
PART2_SPEED = 30
PART2_S = 3.0


def ask_float(prompt, default=None):
    while True:
        d = "" if default is None else f" (default {default:g})"
        a = input(f"  {prompt}{d}: ").strip()
        if not a and default is not None:
            return float(default)
        try:
            return float(a)
        except ValueError:
            print("    that is not a number")


def main():
    bus = open_smbus(DEFAULT_BUS)
    board = HiwonderEMM(bus, DEFAULT_ADDRESS)
    cfg = load_config()
    left_ch = int(cfg["channels"]["left"])
    right_ch = int(cfg["channels"]["right"])
    lsign = int(cfg["signs"]["left"])
    rsign = int(cfg["signs"]["right"])

    try:
        board.set_motor_type(MOTOR_TYPE_JGB37_520)
        board.set_encoder_polarity(int(cfg["encoder_polarity"]))
        time.sleep(0.2)
        mv = board.read_battery_mv()
        print(f"battery {mv} mV, motor type {board.get_motor_type()}")

        # -- PART 1 ---------------------------------------------------------
        print("\n" + "=" * 68)
        print("PART 1: how many counts is ONE wheel revolution")
        print("=" * 68)
        print("  TRACKS IN THE AIR.")
        print("  Put a tape mark on the wheel THE MOTOR DIRECTLY TURNS (the")
        print("  drive sprocket, the one on the same axle as the motor), not a")
        print("  free-spinning road wheel.")
        print(f"  The left wheel will now turn until the encoder counts")
        print(f"  {OLD_CPR:.0f}, which the old calibration calls one revolution.")
        input("  press Enter with the mark at the top ")

        start = board.read_encoders()[left_ch]
        board.set_speed([PART1_SPEED * lsign if i == left_ch else 0
                         for i in range(4)])
        t0 = time.monotonic()
        while True:
            d = abs(board.read_encoders()[left_ch] - start)
            if d >= OLD_CPR:
                break
            if time.monotonic() - t0 > 90:
                board.stop()
                print("  timed out waiting for counts. Is the wheel turning?")
                return 1
            time.sleep(0.01)
        board.set_speed([0, 0, 0, 0])
        time.sleep(0.5)
        moved = abs(board.read_encoders()[left_ch] - start)
        elapsed = time.monotonic() - t0
        print(f"\n  stopped after {moved} counts in {elapsed:.1f} s")

        turns = ask_float("  how many FULL turns did the mark actually make", 1)
        if turns <= 0:
            print("  need a positive number of turns")
            return 1
        cpr = moved / turns
        print(f"\n  -> {moved} counts / {turns:g} turns = {cpr:.0f} counts "
              f"per revolution")
        for name, val in (("old calibration", OLD_CPR),
                          ("11 PPR x4 x 45:1", float(ALT_CPR))):
            err = abs(cpr - val) / val * 100
            mark = "  <-- MATCH" if err < 12 else ""
            print(f"     {name:20s} {val:8.0f}   off by {err:5.1f}%{mark}")

        rpm_at_top = 2.86 * (OLD_CPR / cpr) * 60 / (2 * math.pi)
        print(f"\n  with this value your measured top speed becomes "
              f"{2.86 * (OLD_CPR / cpr):.2f} rad/s = {rpm_at_top:.0f} RPM")
        print(f"  (nameplate is 150 RPM at 12 V, measured on a 10.5 V pack)")

        # -- PART 2 ---------------------------------------------------------
        print("\n" + "=" * 68)
        print("PART 2: effective wheel radius, on the floor")
        print("=" * 68)
        print("  This converts wheel rotation into body travel, which is the")
        print("  number the policy actually depends on. wheel_radius_m is")
        print(f"  currently {cfg['wheel_radius_m']} and has never been checked.")
        print("\n  Put the tank ON THE FLOOR with at least 2 m clear ahead.")
        print("  Mark where the front of the tank starts.")
        a = input("  ready? [y/n]: ").strip().lower()
        if a != "y":
            print("  skipped part 2.")
            return 0

        e0 = board.read_encoders()
        cmd = [0, 0, 0, 0]
        cmd[left_ch] = PART2_SPEED * lsign
        cmd[right_ch] = PART2_SPEED * rsign
        board.set_speed(cmd)
        time.sleep(PART2_S)
        board.set_speed([0, 0, 0, 0])
        time.sleep(0.8)
        e1 = board.read_encoders()

        dl = abs(e1[left_ch] - e0[left_ch])
        dr = abs(e1[right_ch] - e0[right_ch])
        revs = 0.5 * (dl + dr) / cpr
        print(f"\n  encoder: left {dl}, right {dr} counts "
              f"-> {revs:.2f} wheel revolutions")

        dist = ask_float("  measure how far the tank moved, in METRES")
        if dist <= 0:
            print("  need a positive distance")
            return 1
        radius = dist / (revs * 2.0 * math.pi)
        print(f"\n  -> effective wheel radius {radius:.4f} m "
              f"(config has {cfg['wheel_radius_m']})")
        print(f"  -> {dist / PART2_S:.3f} m/s at command {PART2_SPEED}")

        top_radps = 2.86 * (OLD_CPR / cpr) * 12.6 / 10.49
        print(f"\n  extrapolating to a full 12.6 V pack:")
        print(f"     top wheel speed {top_radps:.2f} rad/s")
        print(f"     top body speed  {top_radps * radius:.3f} m/s")
        need = 0.5 / radius
        print(f"     policy wants 0.500 m/s, which needs {need:.1f} rad/s "
              f"-> {'MEETS IT' if top_radps >= need else 'SHORT'}")

    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()
        print("\nmotors stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
