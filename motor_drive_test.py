"""motor_drive_test.py - is the board driving the motor outputs at all?

Every earlier result was contaminated by hand-turning the tracks. This test
needs no human observation and no motion at all. It watches the BATTERY
VOLTAGE while commanding the motors.

A driven motor pulls current, and current sags a battery. A stalled motor sags
it harder than a spinning one. So:

  - voltage sags when commanded  -> the board IS driving the outputs, and any
    lack of motion is mechanical (jam, seized gearbox, tight track)
  - voltage does not move at all -> no current is flowing. The motors are not
    connected to the outputs, or the board is not switching them.

It tries BOTH actuation paths, open-loop PWM (register 0x1F) and closed-loop
speed (register 0x33), because they are different code paths on the board.

HANDS COMPLETELY OFF. Tracks in the air. Writes nothing to disk.

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python motor_drive_test.py
"""

import sys
import time

from motor_bridge import DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM, open_smbus

SAMPLES = 6             # battery reads taken while the command is applied
HOLD_S = 1.5            # how long each command is held
SAG_MV = 40             # mV drop that counts as real current draw
MOVED_COUNTS = 20


def battery_stats(board, n=SAMPLES, span=HOLD_S):
    """Sample the battery n times over span seconds. Returns (min, mean)."""
    vals = []
    for i in range(n):
        vals.append(board.read_battery_mv())
        if i < n - 1:
            time.sleep(span / (n - 1))
    return min(vals), sum(vals) / len(vals)


def trial(board, label, apply_fn, idle_mv):
    """Apply a command, watch battery and encoders, then stop."""
    e0 = board.read_encoders()
    apply_fn()
    lo, mean = battery_stats(board)
    board.stop()
    time.sleep(0.4)
    e1 = board.read_encoders()
    d = [a - b for a, b in zip(e1, e0)]

    sag = idle_mv - lo
    moved = max(abs(x) for x in d)
    verdict = "CURRENT DRAWN" if sag >= SAG_MV else "no current"
    print(f"  {label:28s} min {lo:5d} mV  sag {sag:+5.0f} mV  "
          f"enc {d}  -> {verdict}")
    return sag >= SAG_MV, moved >= MOVED_COUNTS


def main():
    bus = open_smbus(DEFAULT_BUS)
    board = HiwonderEMM(bus, DEFAULT_ADDRESS)

    try:
        print(f"motor type {board.get_motor_type()}, "
              f"polarity {board.get_encoder_polarity()}")
        print("\nHANDS OFF THE TRACKS. Tracks in the air.")
        input("press Enter to start ")

        print("\nmeasuring idle battery (no command) ...")
        idle_lo, idle_mean = battery_stats(board, n=8, span=2.0)
        print(f"  idle: min {idle_lo} mV, mean {idle_mean:.0f} mV")
        print(f"  a sag of {SAG_MV} mV or more below idle counts as real "
              f"current draw\n")

        any_current = False
        any_motion = False

        print("OPEN LOOP PWM (register 0x1F):")
        for ch in (0, 1):
            for pwm in (60, 127):
                c, m = trial(board, f"ch{ch} pwm {pwm}",
                             lambda ch=ch, pwm=pwm: board.set_pwm(
                                 [pwm if i == ch else 0 for i in range(4)]),
                             idle_lo)
                any_current |= c
                any_motion |= m
        c, m = trial(board, "ch0+ch1 pwm 127",
                     lambda: board.set_pwm([127, 127, 0, 0]), idle_lo)
        any_current |= c
        any_motion |= m

        print("\nCLOSED LOOP SPEED (register 0x33):")
        for ch in (0, 1):
            for spd in (30, 100):
                c, m = trial(board, f"ch{ch} speed {spd}",
                             lambda ch=ch, spd=spd: board.set_speed(
                                 [spd if i == ch else 0 for i in range(4)]),
                             idle_lo)
                any_current |= c
                any_motion |= m
        c, m = trial(board, "ch0+ch1 speed 100",
                     lambda: board.set_speed([100, 100, 0, 0]), idle_lo)
        any_current |= c
        any_motion |= m

        print("\n" + "=" * 68)
        print("VERDICT")
        print("=" * 68)
        if any_motion:
            print("  Wheels turned under power. The board drives fine and the")
            print("  earlier results were purely hand contamination.")
        elif any_current:
            print("  Current IS flowing but nothing turned. The board is")
            print("  switching the outputs correctly, so the fault is")
            print("  MECHANICAL or the motors are stalled: seized gearbox,")
            print("  over-tight track, or a jammed drivetrain.")
        else:
            print("  NO current on any channel, on either register path.")
            print("  The board is not delivering power to the motor outputs.")
            print("  Check, in this order:")
            print("    1. are the motor leads actually landed on the board's")
            print("       motor output terminals (not just the encoder plug)")
            print("    2. is there a power switch or enable jumper on the board")
            print("       that is still off")
            print("    3. does the board have a SEPARATE motor power input from")
            print("       the logic input, with only the logic side connected")

    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()
        print("\nmotors stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
