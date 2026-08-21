#!/usr/bin/env python3
"""Continuity tester for the I2C harness, using no instruments.

A full i2cdetect sweep of an idle bus finishes in milliseconds because every
address NACKs immediately. If SDA is held low the controller cannot generate a
START, so every address instead burns a ~104 ms timeout and the sweep takes
seconds. That difference is a reliable, calibrated detector for "is this line
being pulled to ground".

Calibrated on this Jetson:
    bus 7, lines free       -> 0.06 s   (measured directly)
    bus 5, lines never high -> 11.68 s  (measured directly)

The 11.68 s figure came from bus 5, which has nothing attached and so never
sees its lines pulled high. Holding bus 7's SDA at ground puts that controller
in the same "line is not high" state, so it should time out identically at
~104 ms per address. That extrapolation is sound but has not been measured on
bus 7 directly; the first successful bridge test will confirm it.

Use it to test a wire, a header pin, or a whole harness leg:

    connect the wire under test between Jetson pin 3 (SDA) and pin 6 (GND)

    SHORTED -> the wire conducts, and pins 3 and 6 are where you think they are
    OPEN    -> the wire is broken, or you are not on pins 3 and 6

SAFETY: only ever bridge pin 3 to pin 6. Pins 1 (3.3V), 2 (5V) and 4 (5V) are
power rails. Shorting any of those to ground can damage the carrier board.

Every sample is printed, so an unchanging reading is visibly a live reading and
not a stalled program. The run ends with an explicit verdict.
"""

import argparse
import subprocess
import sys
import time

# Below this, the sweep clearly never blocked. Above it, lines were held low.
# The real values differ by ~200x, so the exact threshold does not matter.
FAST_MAX_S = 0.50
SLOW_MIN_S = 2.00


def sweep_seconds(bus):
    """Time one full i2cdetect sweep. Returns elapsed seconds."""
    start = time.monotonic()
    subprocess.run(
        ["i2cdetect", "-y", "-r", str(bus)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return time.monotonic() - start


def classify(elapsed):
    """Map a sweep duration onto a continuity verdict."""
    if elapsed >= SLOW_MIN_S:
        return "SHORTED"
    if elapsed <= FAST_MAX_S:
        return "OPEN"
    return "UNCLEAR"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bus", type=int, default=7,
                    help="i2c bus behind header pins 3/5 (default 7)")
    ap.add_argument("--seconds", type=float, default=25.0,
                    help="how long to sample (default 25)")
    args = ap.parse_args()

    print()
    print("  I2C harness continuity test")
    print("  " + "-" * 58)
    print("  Bridge Jetson pin 3 (SDA) to pin 6 (GND) with the wire under test.")
    print("  Touch it on and off a few times while this runs.")
    print(f"  Sampling bus {args.bus} for {args.seconds:.0f} seconds.")
    print()

    deadline = time.monotonic() + args.seconds
    samples = 0
    ever_shorted = False

    try:
        while time.monotonic() < deadline:
            elapsed = sweep_seconds(args.bus)
            verdict = classify(elapsed)
            samples += 1
            if verdict == "SHORTED":
                ever_shorted = True
            remaining = max(0.0, deadline - time.monotonic())
            # \r keeps this on one line so a steady reading still visibly ticks.
            sys.stdout.write(
                f"\r  sample {samples:3d}   {elapsed:6.2f} s   {verdict:8s}"
                f"   {remaining:4.0f} s left "
            )
            sys.stdout.flush()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass

    print("\n")
    print("  " + "-" * 58)
    if ever_shorted:
        print("  RESULT: SHORTED was seen.")
        print("  The wire conducts and pins 3 and 6 are where you think they are.")
        return 0
    print(f"  RESULT: never went low across {samples} samples.")
    print("  Either the wire is broken, or those are not pins 3 and 6.")
    print("  Retry with a different wire to tell the two apart.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
