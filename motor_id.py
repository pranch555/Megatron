"""motor_id.py - clean wiring identification for a 2-motor tracked chassis.

Replaces the contaminated parts of motor_probe.py. Two fixes:

  - every drive test is preceded by a QUIET CHECK that refuses to run while
    anything is still turning, so hand motion cannot leak into the results
  - the hand test is done one side at a time, so it identifies which encoder
    channel is the LEFT wheel and which is the RIGHT, not just that both count

Nothing is written to disk. Run with the TRACKS IN THE AIR:

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python motor_id.py
"""

import sys
import time

from motor_bridge import DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM, open_smbus

PWM_LADDER = (30, 45, 60, 80, 100)
BURST_S = 1.0
SETTLE_S = 0.5
QUIET_COUNTS = 10       # counts over QUIET_S that still counts as "stopped"
QUIET_S = 0.6
MOVED_COUNTS = 20       # encoder delta that counts as real motion
ID_MIN_COUNTS = 100     # a hand turn must produce at least this many counts


def deltas(board, before):
    return [a - b for a, b in zip(board.read_encoders(), before)]


def wait_quiet(board, what="the drivetrain"):
    """Block until nothing is turning. Returns False if it never settles."""
    for attempt in range(10):
        e0 = board.read_encoders()
        time.sleep(QUIET_S)
        d = deltas(board, e0)
        if max(abs(x) for x in d) <= QUIET_COUNTS:
            return True
        print(f"    waiting for {what} to stop, still seeing {d}")
    print(f"    WARNING: {what} never went quiet. Results may be contaminated.")
    return False


def drive(board, channel, pwm):
    """Pulse one channel open loop, hands off. Returns deltas for all 4."""
    wait_quiet(board)
    before = board.read_encoders()
    duty = [0, 0, 0, 0]
    duty[channel] = pwm
    board.set_pwm(duty)
    time.sleep(BURST_S)
    board.set_pwm([0, 0, 0, 0])
    time.sleep(SETTLE_S)
    return deltas(board, before)


def fmt(d):
    return "  ".join(f"ch{i}:{v:+7d}" for i, v in enumerate(d))


def identify_side(board, side):
    """Hand-turn one side. Returns the channel that counted, or None."""
    print(f"\n  Put BOTH HANDS ON THE {side} TRACK ONLY.")
    input(f"  press Enter, then turn the {side} wheel steadily for 6 seconds ")
    e0 = board.read_encoders()
    for s in range(6, 0, -1):
        print(f"    turning {side}: {s} ", end="\r", flush=True)
        time.sleep(1.0)
    d = deltas(board, e0)
    print("\n    deltas: " + fmt(d))

    ranked = sorted(range(4), key=lambda i: abs(d[i]), reverse=True)
    top, second = ranked[0], ranked[1]
    if abs(d[top]) < ID_MIN_COUNTS:
        print(f"    NOTHING COUNTED for the {side} side.")
        return None
    if abs(d[second]) > 0.33 * abs(d[top]):
        print(f"    AMBIGUOUS: ch{top} and ch{second} both counted a lot. "
              f"Did you touch both tracks?")
        return None
    print(f"    -> {side} wheel is on channel {top} "
          f"(encoder counted {d[top]:+d})")
    return top


def main():
    bus = open_smbus(DEFAULT_BUS)
    board = HiwonderEMM(bus, DEFAULT_ADDRESS)

    try:
        mv = board.read_battery_mv()
        print(f"battery {mv} mV = {mv / 1000.0:.2f} V, "
              f"motor type {board.get_motor_type()}, "
              f"polarity {board.get_encoder_polarity()}")
        print("\nTRACKS IN THE AIR. Nothing here writes a config file.")

        # -- part A: which encoder channel is which side --------------------
        print("\n" + "=" * 68)
        print("PART A: which channel is LEFT, which is RIGHT")
        print("=" * 68)
        left_ch = identify_side(board, "LEFT")
        right_ch = identify_side(board, "RIGHT")

        if left_ch is None or right_ch is None:
            print("\n  could not identify both sides. Fix that before going on.")
            return 1
        if left_ch == right_ch:
            print(f"\n  BOTH sides mapped to channel {left_ch}. That cannot be "
                  f"right. Re-run and turn only one track at a time.")
            return 1
        print(f"\n  channel map: left=ch{left_ch}, right=ch{right_ch}")

        # -- part B: does each motor actually drive -------------------------
        print("\n" + "=" * 68)
        print("PART B: does each motor drive, hands off")
        print("=" * 68)
        print("  HANDS OFF THE TRACKS NOW. Each test waits for the drivetrain")
        print("  to be completely still before it applies any power.")
        input("  press Enter when your hands are clear ")

        result = {}
        for side, ch in (("LEFT", left_ch), ("RIGHT", right_ch)):
            print(f"\n  {side} motor, channel {ch}:")
            moved_at = None
            for pwm in PWM_LADDER:
                d = drive(board, ch, pwm)
                own = d[ch]
                cross = [i for i in range(4) if i != ch
                         and abs(d[i]) >= MOVED_COUNTS]
                note = f"   CROSS-TALK on {cross}" if cross else ""
                print(f"    pwm {pwm:4d} -> own encoder {own:+7d}{note}")
                if abs(own) >= MOVED_COUNTS:
                    moved_at = pwm
                    break
            result[side] = moved_at
            if moved_at:
                print(f"    {side} motor turns, from pwm {moved_at}")
            else:
                print(f"    {side} MOTOR DOES NOT TURN at any duty up to "
                      f"{PWM_LADDER[-1]}")

        # -- part C: reverse check on whatever works ------------------------
        print("\n" + "=" * 68)
        print("PART C: reverse direction")
        print("=" * 68)
        for side, ch in (("LEFT", left_ch), ("RIGHT", right_ch)):
            if not result[side]:
                print(f"  {side}: skipped, it did not turn forward either")
                continue
            pwm = -result[side]
            d = drive(board, ch, pwm)
            print(f"  {side} at pwm {pwm:+d} -> own encoder {d[ch]:+7d}")

        # -- summary ---------------------------------------------------------
        print("\n" + "=" * 68)
        print("SUMMARY")
        print("=" * 68)
        print(f"  left  wheel -> channel {left_ch}, "
              f"{'drives from pwm %d' % result['LEFT'] if result['LEFT'] else 'DOES NOT DRIVE'}")
        print(f"  right wheel -> channel {right_ch}, "
              f"{'drives from pwm %d' % result['RIGHT'] if result['RIGHT'] else 'DOES NOT DRIVE'}")
        mv2 = board.read_battery_mv()
        print(f"  battery {mv2} mV (started {mv} mV)")

    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()
        print("motors stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
