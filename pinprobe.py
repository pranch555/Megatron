#!/usr/bin/env python3
"""Locate 40-pin header pins empirically, with no instruments.

Board pins 32 and 33 are the only header GPIOs that sit at a stable logic 1
(verified by reading all 22 header lines: every other one already reads 0).
Grounding either of them drives it to 0, and that transition is a direct,
unambiguous reading rather than an inferred side effect.

Use it to answer "is this pin really a ground?":

    run this, then bridge board pin 32 to the pin you believe is a ground

    pin 32 goes 0 -> that pin really is a ground, and your wire conducts
    pin 32 stays 1 -> it is not a ground, or the wire is broken

Ground pins on this header are 6, 9, 14, 20, 25, 30, 34 and 39. If you are
counting from the wrong end of the header, the pin you think is 6 is actually
36, which is a GPIO and not a ground, so this test tells the two apart.

SAFETY: pin 32 is configured as an input, so it sources no current and cannot
short a rail. Still avoid touching the probe wire to pins 1 (3.3V), 2 and 4
(5V), and 17 (3.3V).

The mapping from board pin to GPIO line comes from Jetson.GPIO's own table for
this carrier, cross-checked against gpioinfo (board pin 40 -> line 51 -> PI.00
in both).
"""

import argparse
import subprocess
import sys
import time

CHIP = "gpiochip0"
# board pin -> (gpiochip0 line, tegra port name)
PROBES = {32: (41, "PG.06"), 33: (43, "PH.00")}
GROUND_PINS = [6, 9, 14, 20, 25, 30, 34, 39]


def read_lines(offsets):
    """Read GPIO lines. Returns list of ints, or None if the read failed."""
    try:
        out = subprocess.run(
            ["gpioget", CHIP] + [str(o) for o in offsets],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    try:
        return [int(v) for v in out.stdout.split()]
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30.0,
                    help="how long to sample (default 30)")
    args = ap.parse_args()

    pins = sorted(PROBES)
    offsets = [PROBES[p][0] for p in pins]

    baseline = read_lines(offsets)
    if baseline is None:
        print("  could not read the GPIO lines - is libgpiod installed?")
        return 2

    print()
    print("  40-pin header probe")
    print("  " + "-" * 60)
    for p, v in zip(pins, baseline):
        line, port = PROBES[p]
        state = "HIGH (usable)" if v == 1 else "already low (not usable)"
        print(f"  board pin {p:2d}   line {line:3d}   {port:7s}   {state}")
    print()
    if 1 not in baseline:
        print("  Neither probe pin is high, so nothing here can detect a ground.")
        return 2
    print(f"  Bridge board pin {pins[baseline.index(1)]} to the pin you believe is a")
    print(f"  ground. Grounds are pins {GROUND_PINS}.")
    print("  Do NOT touch pins 1, 2, 4 or 17 - those are power rails.")
    print()

    deadline = time.monotonic() + args.seconds
    grounded = set()
    samples = 0

    try:
        while time.monotonic() < deadline:
            vals = read_lines(offsets)
            if vals is None:
                break
            samples += 1
            shown = []
            for p, v, base in zip(pins, vals, baseline):
                if base == 1 and v == 0:
                    grounded.add(p)
                shown.append(f"pin {p}={v}")
            remaining = max(0.0, deadline - time.monotonic())
            sys.stdout.write(
                f"\r  sample {samples:4d}   " + "   ".join(shown)
                + f"   {remaining:4.0f} s left "
            )
            sys.stdout.flush()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass

    print("\n")
    print("  " + "-" * 60)
    if grounded:
        print(f"  RESULT: pin(s) {sorted(grounded)} were pulled to 0.")
        print("  Your wire conducts, and the pin you touched really is a ground.")
        print("  You can now count the rest of the header from that anchor.")
        return 0
    print(f"  RESULT: no probe pin ever went low across {samples} samples.")
    print("  Either the wire is broken, or the pin you touched is not a ground,")
    print("  which means you are counting the header from the wrong end.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
