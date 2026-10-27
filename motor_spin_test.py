"""motor_spin_test.py - replacement for calibration steps 2 to 4, 2-motor tank.

Fixes the two bugs that made motor_calibrate.py unusable on this hardware:

  1. It SETS the motor type first. That register is volatile and resets to 0
     ("no motor") on every power cycle, which silently disables driving.
  2. It drives with set_speed (closed loop, register 0x33) instead of set_pwm
     (open loop, 0x1F). On this board the open-loop path does not turn the
     motors at any duty, while closed loop works fine.

It produces the channel map, command signs and encoder signs for a 2-motor
differential chassis, ready to paste into tank_hw_config.json.

TRACKS IN THE AIR. Writes nothing to disk.

    cd /mnt/ssd/Megatron && /mnt/ssd/tank_venv/bin/python motor_spin_test.py
"""

import sys
import time

from motor_bridge import (
    DEFAULT_ADDRESS,
    DEFAULT_BUS,
    MOTOR_TYPE_JGB37_520,
    HiwonderEMM,
    open_smbus,
)
from motor_bridge import battery_state
from motor_id import fmt, wait_quiet

SPIN_SPEED = 30         # board units, gentle but well above stiction
SPIN_S = 1.5
SETTLE_S = 0.6
MOVED_COUNTS = 50


def ask(prompt, valid):
    while True:
        a = input(f"  {prompt} [{'/'.join(valid)}]: ").strip().lower()
        if a in valid:
            return a
        print(f"    please answer one of {valid}")


def spin(board, channel, speed):
    """Closed-loop spin one channel, hands off. Returns deltas for all 4."""
    wait_quiet(board)
    before = board.read_encoders()
    cmd = [speed if i == channel else 0 for i in range(4)]
    board.set_speed(cmd)
    time.sleep(SPIN_S)
    board.set_speed([0, 0, 0, 0])
    time.sleep(SETTLE_S)
    after = board.read_encoders()
    return [a - b for a, b in zip(after, before)]


def main():
    bus = open_smbus(DEFAULT_BUS)
    board = HiwonderEMM(bus, DEFAULT_ADDRESS)

    try:
        mv = board.read_battery_mv()
        _st, _msg = battery_state(mv / 1000.0)
        print(f"battery {_msg}")
        if _st != "ok":
            print(f"  {_st.upper()}: fine for this test, but the speed")
            print("  calibration later needs a healthy pack.")

        # -- the fix: motor type is volatile, set it every single time -------
        board.set_motor_type(MOTOR_TYPE_JGB37_520)
        board.set_encoder_polarity(0)
        time.sleep(0.2)
        got = board.get_motor_type()
        print(f"motor type set to {MOTOR_TYPE_JGB37_520}, board reports {got}")
        if got != MOTOR_TYPE_JGB37_520:
            print("  ERROR: the board did not accept the motor type. Stopping.")
            return 1

        print("\nTRACKS IN THE AIR, HANDS OFF. Each channel is spun with the")
        print("closed-loop path for 1.5 s. You only watch and answer.")
        input("press Enter to start ")

        channels, signs, enc_signs = {}, {}, {}
        used = set()

        for ch in (0, 1):
            print(f"\n{'=' * 68}\nchannel {ch}\n{'=' * 68}")
            d = spin(board, ch, SPIN_SPEED)
            print(f"  encoder deltas: {fmt(d)}")

            if abs(d[ch]) < MOVED_COUNTS:
                print(f"  channel {ch} did NOT turn (its encoder barely moved).")
                cross = [i for i in range(4) if abs(d[i]) >= MOVED_COUNTS]
                if cross:
                    print(f"  but channels {cross} counted, which is odd. "
                          f"Report this.")
                continue

            print(f"  channel {ch} turned, encoder {d[ch]:+d} counts.")
            side = ask("which track ran", ["left", "right", "none"])
            if side == "none":
                print("  encoder counted but you saw no track move. That means "
                      "the motor spins but the track is not driven. Report it.")
                continue
            if side in used:
                print(f"  you already assigned {side}. Something is wrong; "
                      f"re-run.")
                return 1
            used.add(side)

            fb = ask("did that track drive the tank forward or backward",
                     ["f", "b"])
            channels[side] = ch
            signs[side] = 1 if fb == "f" else -1
            # encoder counts per unit of FORWARD wheel motion
            enc_signs[side] = (1 if d[ch] > 0 else -1) * signs[side]
            print(f"  -> {side}: channel {ch}, command sign {signs[side]:+d}, "
                  f"encoder sign {enc_signs[side]:+d}")

        # -- result -----------------------------------------------------------
        print(f"\n{'=' * 68}\nRESULT\n{'=' * 68}")
        if len(channels) < 2:
            missing = {"left", "right"} - set(channels)
            print(f"  Only mapped: {channels}")
            print(f"  Still missing: {sorted(missing)}")
            print("  One motor is not turning even on the closed-loop path.")
            print("  Next step is to swap the two motor plugs and re-run: if the")
            print("  fault follows the plug it is the motor, if it stays on the")
            print("  same channel it is the board.")
            return 1

        print("  paste these into tank_hw_config.json:\n")
        print('    "channels":      ' + repr(channels).replace("'", '"'))
        print('    "signs":         ' + repr(signs).replace("'", '"'))
        print('    "encoder_signs": ' + repr(enc_signs).replace("'", '"'))
        if signs["left"] == signs["right"]:
            print("\n  NOTE: both sides share a command sign. Normal chassis")
            print("  wiring mirrors them, so double check before floor driving.")

    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        board.stop()
        print("\nmotors stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
