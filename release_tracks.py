#!/usr/bin/env python3
"""Release the motors so the tank can be PUSHED BY HAND, and hold them released.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python release_tracks.py

Ctrl-C restores the motor type and stops the board.

WHY THIS IS NEEDED AT ALL, and it surprises everyone once. The Hiwonder board
closes its own speed loop, so a motor commanded to ZERO is not coasting - it is
ACTIVELY HOLDING zero. Push the tank and the controller fights you, the tracks
slide instead of rolling, and the distance the chassis moves stops being the
distance the tracks rolled. CLAUDE.md 16.5 records it as a bench trap.

Setting motor type 0 tells the board there is no motor attached. It then stops
driving AND stops holding, which is the state a hand push needs.

WHY IT HOLDS THE RELEASE RATHER THAN SETTING IT AND EXITING. Register 0x14 is
volatile (CLAUDE.md 11.2) and anything that opens the board sets it back:
`MotorBridge.configure_board` writes type 3 on every startup, because with type
0 the board silently refuses to drive and that cost a bring-up session once. So
a fire-and-forget release would be undone by the next process to touch I2C. It
stays here, in the foreground, where the operator can see it.

THE OTHER WAY, and it is better if you can do it: CUT POWER TO THE MOTOR BOARD.
Type 0 is the power-on default, so an unpowered or freshly powered board is
already released, and a board that cannot be commanded cannot be commanded
wrongly. Use this script when the board shares a supply with the Jetson and
cannot be cycled on its own.

RUN THE CONTROL NODE WITH --no-board ALONGSIDE THIS. The ordinary dry run opens
I2C to read the encoders and stops the board at startup, and `configure_board`
would re-arm the motor type underneath you. `--no-board` opens nothing.
"""
from __future__ import annotations

import argparse
import sys
import time

from motor_bridge import (MOTOR_TYPE_JGB37_520, MOTOR_TYPE_NONE, HiwonderEMM,
                          load_config, open_smbus)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restore-type", type=int, default=MOTOR_TYPE_JGB37_520,
                    help="motor type to put back on exit (default 3, the "
                         "JGB37-520 these tracks use)")
    ap.add_argument("--encoders", action="store_true",
                    help="print the encoder totals once a second. The counter "
                         "is hardware and keeps running with the motors "
                         "released, so this says whether an encoder is "
                         "actually dead or merely not being driven.")
    a = ap.parse_args()

    cfg = load_config()
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))

    board.stop()
    time.sleep(0.1)
    board.set_motor_type(MOTOR_TYPE_NONE)
    time.sleep(0.2)
    got = board.get_motor_type()
    if got != MOTOR_TYPE_NONE:
        # Do NOT report success on a board that did not take the write. The
        # I2C harness on this robot drops and truncates writes (CLAUDE.md
        # 16.4), and a release that silently failed leaves someone shoving a
        # tank that is fighting back and concluding the gearbox is seized.
        print(f"REFUSING TO CLAIM THE TRACKS ARE FREE: motor type reads {got}, "
              f"wanted {MOTOR_TYPE_NONE}.")
        print("The board did not take the write. Retry, or cut power to the "
              "motor board instead - an unpowered board is released by "
              "definition.")
        return 1

    print(f"battery {board.read_battery_mv() / 1000.0:.2f} V")
    print("TRACKS RELEASED (motor type 0 = no motor). Push the tank by hand.")
    print("NOTE: released means FREE. On a slope or a bench edge the tank can "
          "now roll on its own - it was the motor holding it, not friction.")
    print("Ctrl-C restores type "
          f"{a.restore_type} and stops the board.")
    print()
    print("Run the control node in another terminal WITH --no-board, or it "
          "will re-arm the motor type underneath this.")

    ch = {k: int(cfg["channels"][k]) for k in ("left", "right")}
    try:
        while True:
            if a.encoders:
                try:
                    enc = board.read_encoders()
                    print(f"  encoders  left {enc[ch['left']]:>12d}   "
                          f"right {enc[ch['right']]:>12d}", flush=True)
                except Exception as e:
                    print(f"  encoder read failed: {type(e).__name__}: {e}",
                          flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print()
    finally:
        # Restore in a finally, and stop AFTER restoring: a board left at type
        # 0 refuses to drive later and the symptom - "the tank will not move" -
        # points at everything except a register nobody remembers setting.
        try:
            board.set_motor_type(int(a.restore_type))
            time.sleep(0.1)
            board.stop()
            print(f"restored motor type {board.get_motor_type()}, board stopped.")
        except Exception as e:
            print(f"COULD NOT RESTORE: {type(e).__name__}: {e}. "
                  f"Power-cycle the motor board before driving.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
