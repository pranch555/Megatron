#!/usr/bin/env python3
"""Prove a jumper wire conducts, using the Jetson's own UART as a loopback.

Header pin 8 is UART TX and pin 10 is UART RX (/dev/ttyTHS1). Bridging them
with a wire sends anything transmitted straight back into the receiver. If the
exact random string we sent comes back, that string physically travelled down
the wire. There is no other path it could have taken.

That asymmetry is the point:

    echo received -> DEFINITIVE. The wire conducts and pins 8 and 10 are
                     where you think they are. Keep that wire, it is known
                     good, and count to pins 3/5/6 from that anchor.

    no echo       -> INCONCLUSIVE, exactly like every other negative result
                     in software. Try another wire before concluding anything.

Run it with sudo, because this account is not in the dialout group:

    sudo python3 wiretest.py

Pins 8 and 10 are both UART signals. Neither is a power rail, so bridging them
is safe. Keep the wire off pins 1, 2, 4 and 17.
"""

import os
import sys
import termios
import time

DEVICE = "/dev/ttyTHS1"
BAUD = termios.B115200
PROBE = b"TANKWIRE0123456789\n"
SETTLE_S = 0.30


def open_raw(path):
    """Open a tty in raw 8N1 mode with non-blocking reads."""
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    cc = list(attrs[6])
    cc[termios.VMIN] = 0
    cc[termios.VTIME] = 0
    # raw: no input/output processing, 8N1, receiver on, ignore modem lines
    termios.tcsetattr(fd, termios.TCSANOW, [
        0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0, BAUD, BAUD, cc,
    ])
    return fd


def drain(fd):
    """Discard anything already sitting in the receive buffer."""
    deadline = time.monotonic() + 0.2
    while time.monotonic() < deadline:
        try:
            if not os.read(fd, 256):
                break
        except BlockingIOError:
            break
        except OSError:
            break


def try_echo(fd):
    """Send the probe, return whatever comes back within the settle window."""
    drain(fd)
    os.write(fd, PROBE)
    got = b""
    deadline = time.monotonic() + SETTLE_S
    while time.monotonic() < deadline:
        try:
            chunk = os.read(fd, 256)
        except BlockingIOError:
            chunk = b""
        except OSError:
            break
        if chunk:
            got += chunk
            if PROBE.strip() in got:
                break
        time.sleep(0.01)
    return got


def phase(fd, label, prompt):
    """Run one measured phase and report whether the probe came back."""
    print(f"  {label}")
    print(f"  {prompt}")
    input("  press Enter when ready... ")
    seen = False
    for attempt in range(5):
        if PROBE.strip() in try_echo(fd):
            seen = True
            break
    print(f"  -> {'ECHO RECEIVED' if seen else 'no echo'}\n")
    return seen


def main():
    try:
        fd = open_raw(DEVICE)
    except PermissionError:
        print(f"  cannot open {DEVICE} - re-run with: sudo python3 wiretest.py")
        return 2
    except OSError as exc:
        print(f"  cannot open {DEVICE}: {exc}")
        return 2

    print()
    print("  jumper wire continuity test, via UART loopback on pins 8 and 10")
    print("  " + "-" * 60)
    print()

    try:
        # Negative control first. If this one echoes, the port is in some
        # internal loopback mode and the whole test means nothing.
        control = phase(fd, "STEP 1 of 2 - control",
                        "Leave pins 8 and 10 EMPTY. Nothing bridged.")
        if control:
            print("  " + "-" * 60)
            print("  ABORT: the port echoed with nothing connected.")
            print("  Something is looping it back internally, so a pass in")
            print("  step 2 would prove nothing. Do not trust this test.")
            return 2

        live = phase(fd, "STEP 2 of 2 - wire under test",
                     "Bridge pin 8 to pin 10 with the wire you want to check.")
    except (KeyboardInterrupt, EOFError):
        print("\n  stopped")
        return 1
    finally:
        os.close(fd)

    print("  " + "-" * 60)
    if live:
        print("  RESULT: the wire conducts, and pins 8 and 10 are correct.")
        print("  This wire is known good - use it for the I2C harness, and")
        print("  count to pins 3, 5 and 6 from pins 8 and 10 as your anchor.")
        return 0
    print("  RESULT: no echo. This is INCONCLUSIVE, not proof of a bad wire.")
    print("  Try every other jumper you have before drawing a conclusion.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
