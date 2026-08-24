"""motor_probe.py - encoder-based channel discovery for the Hiwonder 0x34 board.

Diagnostic for the case where step 3 of motor_calibrate.py shows no visible
motion. It answers, from encoder data instead of by eye:

  - does each channel actually drive a motor at all
  - what open-loop PWM is needed to break stiction on this chassis
  - which channels are coupled by a track (so which two are LEFT, which RIGHT)
  - which channels have a working encoder

Nothing is written to disk. This only pulses motors and reads counters.

Run with the TRACKS IN THE AIR, tank on a stand:

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python motor_probe.py
"""

import sys
import time

from motor_bridge import DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM, open_smbus

# Ramp until something clearly moves. 127 is the int8 limit; 100 is a sane cap.
PWM_LADDER = (30, 45, 60, 80, 100)
BURST_S = 1.0           # how long each pulse runs
SETTLE_S = 0.5          # let the drivetrain stop before reading counts
MOVED_COUNTS = 20       # encoder delta that counts as real motion, not noise


def probe(board, channel, pwm):
    """Pulse one channel open loop. Returns encoder deltas for all 4 channels."""
    before = board.read_encoders()
    duty = [0, 0, 0, 0]
    duty[channel] = pwm
    board.set_pwm(duty)
    time.sleep(BURST_S)
    board.set_pwm([0, 0, 0, 0])
    time.sleep(SETTLE_S)
    after = board.read_encoders()
    return [a - b for a, b in zip(after, before)]


def probe_pair(board, channels, pwm):
    """Pulse several channels together. Returns encoder deltas for all 4."""
    before = board.read_encoders()
    duty = [0, 0, 0, 0]
    for ch in channels:
        duty[ch] = pwm
    board.set_pwm(duty)
    time.sleep(BURST_S)
    board.set_pwm([0, 0, 0, 0])
    time.sleep(SETTLE_S)
    after = board.read_encoders()
    return [a - b for a, b in zip(after, before)]


def fmt(deltas):
    return "  ".join(f"ch{i}:{d:+7d}" for i, d in enumerate(deltas))


def main():
    bus = open_smbus(DEFAULT_BUS)
    board = HiwonderEMM(bus, DEFAULT_ADDRESS)

    try:
        mv = board.read_battery_mv()
        print(f"battery {mv} mV = {mv / 1000.0:.2f} V")
        print(f"motor type {board.get_motor_type()}, "
              f"encoder polarity {board.get_encoder_polarity()}")

        print("\nTRACKS IN THE AIR. Nothing here writes a config file.")
        input("press Enter to start ")

        # -- part 1: encoders alive at all? ---------------------------------
        print("\n" + "=" * 68)
        print("PART 1: hand test - do the encoders count without any power")
        print("=" * 68)
        print("Turn each wheel by hand a few turns over the next 8 seconds.")
        e0 = board.read_encoders()
        for s in range(8, 0, -1):
            print(f"  turning window: {s} ", end="\r", flush=True)
            time.sleep(1.0)
        e1 = board.read_encoders()
        hand = [a - b for a, b in zip(e1, e0)]
        print("\n  deltas: " + fmt(hand))
        dead = [i for i, d in enumerate(hand) if abs(d) < MOVED_COUNTS]
        if dead:
            print(f"  channels with NO count change: {dead}")
            print("  If you turned those wheels, that encoder is not wired or")
            print("  not read. The closed-loop speed control needs all four.")
        else:
            print("  all four encoders counted. Encoders are wired and read.")

        # -- part 2: per channel PWM ramp -----------------------------------
        print("\n" + "=" * 68)
        print("PART 2: per-channel PWM ramp")
        print("=" * 68)
        print("Each channel is driven alone, ramping duty until its encoder")
        print("moves. Cross-channel deltas reveal which wheels share a track.")

        found = {}
        for ch in range(4):
            print(f"\n  channel {ch}:")
            for pwm in PWM_LADDER:
                d = probe(board, ch, pwm)
                print(f"    pwm {pwm:4d} -> {fmt(d)}")
                if abs(d[ch]) >= MOVED_COUNTS:
                    found[ch] = (pwm, d)
                    print(f"    channel {ch} broke loose at pwm {pwm}")
                    break
            else:
                print(f"    channel {ch} NEVER MOVED, even at pwm "
                      f"{PWM_LADDER[-1]}")

        # -- part 3: both-sides test ----------------------------------------
        print("\n" + "=" * 68)
        print("PART 3: all four channels together")
        print("=" * 68)
        print("This is how the tank actually drives, so it is the fairest test")
        print("of whether the drivetrain moves at a gentle duty.")
        for pwm in PWM_LADDER:
            d = probe_pair(board, (0, 1, 2, 3), pwm)
            print(f"    pwm {pwm:4d} -> {fmt(d)}")
            if max(abs(x) for x in d) >= MOVED_COUNTS:
                print(f"    drivetrain moved at pwm {pwm}")
                break

        # -- summary ---------------------------------------------------------
        print("\n" + "=" * 68)
        print("SUMMARY")
        print("=" * 68)
        for ch in range(4):
            if ch in found:
                pwm, d = found[ch]
                others = [i for i in range(4)
                          if i != ch and abs(d[i]) >= MOVED_COUNTS]
                note = f", dragged {others} through the track" if others else ""
                print(f"  channel {ch}: moves at pwm {pwm}{note}")
            else:
                print(f"  channel {ch}: NO MOTION at any duty tested")
        mv2 = board.read_battery_mv()
        print(f"\n  battery now {mv2} mV = {mv2 / 1000.0:.2f} V "
              f"(started {mv} mV)")

    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()
        print("motors stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
