"""gimbal_point.py - put the camera at a KNOWN angle and hold it there.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python gimbal_point.py --tilt 30

WHY THIS EXISTS. `measure_near_field.py` and `measure_camera_tilt.py` both
need the camera at a stated angle, and both were written before anything
could command one. Setting it by hand is wrong twice over: the hand is not
accurate, and worse, the angle the fusion USES is the one the board reports,
not the one the mount happens to be at. Pushing the camera by hand leaves
those two disagreeing with nothing to say so. This commands an angle, waits
for the READ-BACK to reach it and stay there, and prints the MEASURED angle,
which is the number to write down.

    a commanded angle is not an angle          REALSENSE_PLAN 2.1
    a measured one is, and only the board can measure it

IT HOLDS UNTIL Ctrl-C, deliberately, and it keeps COMMANDING the hold. On a
serial port the servo keeps its target on its own; over the network
`gimbal_server.py` PARKS it after `gimbal_link.DEADMAN_S` of silence, so the
hold re-sends the target every `KEEPALIVE_S` (see there for what happened
before it did). The live read-back stays on screen either way, so a mount
that slips or a board that stops reporting is visible while the measurement
is being taken rather than inferred from a bad table afterwards. The camera and
the gimbal are separate USB devices, so `measure_near_field.py` runs in
another terminal at the same time with nothing to arbitrate.

THE APPROACH DIRECTION IS FIXED, AND THAT IS THE POINT. Measured backlash is
0.98 deg (`tank_gimbal_calib.json`), which at 1 m is 1.7 cm - the same order
as the tape. So the target is approached from ONE side every time: the tool
drives `--approach-deg` short of the target first, settles, then comes in.
Two runs of this tool land in the same place; a hand and a run do not.

ON EXIT IT STOPS WHERE IT IS on a serial port. `SerialGimbal.close` halts
rather than parking, so the angle you measured at is the angle it is still at
when the tool returns. OVER THE NETWORK the Pi's deadman parks it about two
seconds after exit, which is the deadman doing its job. `--park` asks for
centre straight away, when you want it out of the way.

WHAT TO POINT IT AT, for the two tools this was written for:

    measure_camera_tilt.py      --pan 0 --tilt 0
        It measures the mount's tilt at the gimbal's ZERO and can write it to
        tank_camera_mount.json as `tilt_zero_deg`. Run it at any other angle
        and that constant records the gimbal's position instead of the
        mount's offset, which is a wrong number in a file nothing rechecks.

    measure_near_field.py       --pan 0 --tilt 0     (first table)
                                --pan 0 --tilt 30    (second table)
        Its docstring asks for "30 to 45 degrees" down. THE SOFTWARE LIMIT IS
        30 (`gimbal.TILT_MAX_DEG`, down-positive, from the measured
        calibration) and the firmware clamps there too, so 30 is as far as
        this goes and 45 is not available without moving the mount.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Optional, Tuple

import gimbal as G
import gimbal_driver as GD
import gimbal_link as GL

SAMPLE_S = 1.0          # how long to average the settled read-back over
DEFAULT_PORT = "/dev/ttyUSB0"

# THE DEADMAN HAS TO BE FED. Over the network `gimbal_server.py` PARKS the
# servo after `gimbal_link.DEADMAN_S` (2.0 s) without a command, so a hold
# that only READS hands the camera back to park two seconds after it arrives.
# At `--pan 0 --tilt 0` that is invisible, because park IS 0/0. At any other
# angle the camera swings home under the measurement. Seen 2026-09-28: a
# `--pan 180` run read +179.25, went SILENT through the park, then sat at
# +0.44 while `measure_camera_tilt.py` measured the FRONT floor as if it were
# the rear. Re-sending the same target costs nothing on a servo already there.
# Half the server's own warn threshold, so the server never even warns.
KEEPALIVE_S = 0.5 * GL.DEADMAN_S * GL.DEADMAN_WARN_FRAC        # 0.25 s

# ARRIVED means the READ-BACK sat inside the settle band for this long, not
# that a command left the socket. `NetworkGimbal.set_target` returns as soon
# as the socket has the bytes, and its docstring says so. On 2026-09-28 this
# tool printed `confirmed` and then averaged a camera that was still swinging
# round: MEASURED -95.41 deg against a hold that settled at -0.44. It also
# meant the backlash APPROACH never happened over the network - the target
# overtook it 0.1 s later. 0.3 s is about five frames of the measured 18 Hz
# feedback.
STILL_S = 0.3

# How long an honest servo gets beyond its own slew time: the measured
# 0.17 s command-to-motion latency, the 0.1 s settle, STILL_S and a slow link,
# with room over. A board that has not arrived by then is not going to, and
# saying so beats hanging.
ARRIVE_MARGIN_S = 1.5


def _pan_err(pan: float, target: float) -> float:
    """Signed pan error, WRAPPED. +180 and -180 are the same direction, and a
    board reporting -179.9 at a +180 target is on target, not 360 deg off."""
    return ((pan - target + 180.0) % 360.0) - 180.0


def _settle_tol_deg(gim) -> float:
    """The settle band. `SerialGimbal` carries it as `pos_tol_deg`, read from
    the calibration; `NetworkGimbal` does not, because the board is on the
    far side of the link, so read the same file rather than typing a copy."""
    tol = getattr(gim, "pos_tol_deg", None)
    if tol:
        return float(tol)
    try:
        cal = GD.load_calibration()
        return float(cal.get("settle_band_deg", GD.DEFAULT_POS_TOL_DEG)
                     or GD.DEFAULT_POS_TOL_DEG)
    except Exception:                                   # noqa: BLE001
        return float(GD.DEFAULT_POS_TOL_DEG)


class _Feeder:
    """ONE clock for "when did the board last hear from us", shared by every
    phase of a run. The first version gave the arrival wait, the average and
    the hold a timer each, restarted at every hand-over, and the silences
    added up across the joins: 0.615 s in `tests/test_gimbal_point.py`
    against the server's 0.5 s warn threshold. Under the 2.0 s park, but a
    warning an operator learns to ignore is CLAUDE.md 16.12's trap."""

    def __init__(self, gim, clock: Callable[[], float]) -> None:
        self.gim = gim
        self.clock = clock
        self.last = clock()

    def send(self, pan: float, tilt: float, confirm: bool = False) -> bool:
        ok = self.gim.set_target(pan, tilt, confirm=confirm)
        self.last = self.clock()
        return ok

    def keep(self, pan: float, tilt: float) -> None:
        if self.clock() - self.last >= KEEPALIVE_S:
            self.send(pan, tilt)


def _arrive(gim, feeder: _Feeder, pan: float, tilt: float, tol: float,
            sleep: Callable[[float], None],
            clock: Callable[[], float]) -> Tuple[bool, float]:
    """Wait until the read-back is at (pan, tilt) and has STAYED there for
    STILL_S, re-sending the target every KEEPALIVE_S so a deadman cannot park
    it mid-wait. Returns (arrived, seconds waited). Never hangs: the deadline
    is twice the slew from where the board says it is, plus ARRIVE_MARGIN_S.
    """
    t0 = clock()
    p, t, _ = gim.read()
    d_pan = abs(_pan_err(p, pan)) if p is not None else (G.PAN_MAX_DEG
                                                          - G.PAN_MIN_DEG)
    d_tilt = abs(t - tilt) if t is not None else (G.TILT_MAX_DEG
                                                  - G.TILT_MIN_DEG)
    slew = max(d_pan / max(G.MAX_PAN_RATE_DPS, 1.0),
               d_tilt / max(G.MAX_TILT_RATE_DPS, 1.0))
    deadline = t0 + 2.0 * slew + ARRIVE_MARGIN_S
    inside_since: Optional[float] = None
    while True:
        now = clock()
        if now >= deadline:
            return False, now - t0
        feeder.keep(pan, tilt)
        p, t, _ = gim.read()
        if (p is not None and abs(_pan_err(p, pan)) <= tol
                and abs(t - tilt) <= tol):
            if inside_since is None:
                inside_since = now
            elif now - inside_since >= STILL_S:
                return True, now - t0
        else:
            inside_since = None
        sleep(0.02)


def _settled(gim, sleep: Callable[[float], None], clock: Callable[[], float],
             seconds: float = SAMPLE_S,
             feed: Optional[Callable[[], None]] = None,
             ) -> Tuple[Optional[float], Optional[float], int]:
    """Mean read-back over `seconds`, and how many samples it rests on.

    A single read carries the board's 0.088 deg quantisation and its 0.088
    deg read noise; the mean over a second of an 18 Hz feedback stream does
    not. Returns Nones when the board reported nothing at all, which is a
    real outcome and must not read as 0.0 - that is CLAUDE.md 11.3 defect 2,
    where a confident zero railed both wheels.

    `feed`, when given, is called every poll and keeps the held target alive
    (`_Feeder.keep` decides whether a send is due). `--read` passes none,
    because it promises to command nothing.
    """
    pans, tilts = [], []
    t_end = clock() + seconds
    while clock() < t_end:
        if feed is not None:
            feed()
        p, t, _ = gim.read()
        if p is not None:
            pans.append(p)
            tilts.append(t)
        sleep(0.02)
    if not pans:
        return None, None, 0
    return sum(pans) / len(pans), sum(tilts) / len(tilts), len(pans)


def _go(gim, feeder: _Feeder, pan: float, tilt: float, label: str,
        tol: float, sleep: Callable[[float], None],
        clock: Callable[[], float]) -> bool:
    # confirm=True keeps the SERIAL path's own blocking confirm exactly as it
    # was; over the network it is accepted and is not a wait, which is why
    # `_arrive` is the arbiter on both.
    feeder.send(pan, tilt, confirm=True)
    ok, waited = _arrive(gim, feeder, pan, tilt, tol, sleep, clock)
    print(f"  {label:<12} pan {pan:+7.2f}  tilt {tilt:+6.2f}   "
          + (f"arrived, read-back still inside +/-{tol:.2f} deg "
             f"({waited:.1f} s)" if ok else
             f"DID NOT ARRIVE within {waited:.1f} s"))
    return ok


def run(gim, pan: float, tilt: float, approach: float, hold_s: float,
        hz: float, park: bool,
        sleep: Callable[[float], None],
        clock: Callable[[], float]) -> int:
    for line in gim.banner():
        print(line)
    print()

    want_pan, want_tilt = float(pan), float(tilt)
    got_pan, got_tilt = GD.clamp(want_pan, want_tilt)
    tol = _settle_tol_deg(gim)
    feeder = _Feeder(gim, clock)
    if (abs(got_pan - want_pan) > GD.POS_QUANT_DEG
            or abs(got_tilt - want_tilt) > GD.POS_QUANT_DEG):
        print(f"CLAMPED: asked pan {want_pan:+.1f} tilt {want_tilt:+.1f}, "
              f"the limits give pan {got_pan:+.1f} tilt {got_tilt:+.1f}. "
              f"Measure at the clamped angle or move the mount; do not write "
              f"the asked-for number down.")
        print()

    # THE APPROACH. Both axes come in from the same side every run, so the
    # backlash lands on the same side of the reading. Where the approach
    # point is itself outside the limits it clamps, and then that axis is
    # approached from the other side - said out loud rather than absorbed,
    # because a repeat run at a different target may not match this one.
    if approach > 0.0:
        a_pan, a_tilt = GD.clamp(got_pan - approach, got_tilt - approach)
        if (abs(a_pan - got_pan) > GD.POS_QUANT_DEG
                or abs(a_tilt - got_tilt) > GD.POS_QUANT_DEG):
            _go(gim, feeder, a_pan, a_tilt, "approach", tol, sleep, clock)
            sleep(getattr(gim, "settle_s", G.SETTLE_S))
            for name, a, g in (("pan", a_pan, got_pan),
                               ("tilt", a_tilt, got_tilt)):
                if abs(a - g) <= GD.POS_QUANT_DEG:
                    print(f"  NOTE {name} could not back off: the target is "
                          f"at its limit, so this axis arrives from wherever "
                          f"it already was and the backlash is not pinned.")
        else:
            print("  approach     skipped: the limits leave no room to back "
                  "off on either axis")

    arrived = _go(gim, feeder, got_pan, got_tilt, "target", tol, sleep,
                  clock)
    # `NetworkGimbal` wears `SerialGimbal`'s surface but keeps its settle on
    # the far side of the link, where the servo is. `gimbal.SETTLE_S` is the
    # ONE contract value both of them derive from, so it is the right
    # fallback rather than a second number typed here.
    sleep(getattr(gim, "settle_s", G.SETTLE_S))

    def _feed() -> None:
        feeder.keep(got_pan, got_tilt)

    m_pan, m_tilt, n = _settled(gim, sleep, clock, feed=_feed)
    print()
    if n == 0:
        print("THE BOARD REPORTED NO POSITION. Either it is not a gimbal "
              "module (feedback carries pan/tilt only under module type 2) "
              "or the feedback stream is not running. The camera may well be "
              "pointing correctly - there is simply nothing to confirm it "
              "with, so do NOT record an angle from this run.")
    else:
        print(f"MEASURED   pan {m_pan:+7.2f} deg   tilt {m_tilt:+6.2f} deg "
              f"down   ({n} samples)")
        print(f"ERROR      pan {_pan_err(m_pan, got_pan):+7.2f}       "
              f"tilt {m_tilt - got_tilt:+6.2f}")
        print()
        if arrived:
            print("WRITE DOWN THE MEASURED ROW, not the commanded one.")
        else:
            print("DO NOT WRITE THIS DOWN: the read-back never settled on "
                  "the target, so the row above is a camera in motion or "
                  "stuck, not an angle.")

    if hold_s > 0.0:
        print()
        print(f"Holding. Leave this running while you measure; Ctrl-C when "
              f"done.")
        period = 1.0 / hz if hz > 0 else 0.5
        t_end = clock() + hold_s
        next_print = clock()
        try:
            while clock() < t_end:
                now = clock()
                _feed()
                if now >= next_print:
                    p, t, _ = gim.read()
                    if p is None:
                        print("  read-back: SILENT")
                    else:
                        print(f"  pan {p:+7.2f}  tilt {t:+6.2f}   "
                              f"err {_pan_err(p, got_pan):+6.2f} / "
                              f"{t - got_tilt:+6.2f}")
                    next_print = now + period
                sleep(min(KEEPALIVE_S, period) / 2.0)
        except KeyboardInterrupt:
            print()

    c = gim.counters()
    noisy = {k: v for k, v in c.items() if isinstance(v, int) and v}
    if noisy:
        print(f"counters: {noisy}")

    if park:
        print("parking")
        gim.park()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Point the gimbal at a known angle and hold it.")
    ap.add_argument("--port", default=DEFAULT_PORT,
                    help=f"serial port on THIS machine (default {DEFAULT_PORT}), or "
                         f"tcp://host:5557 for a board served by "
                         f"gimbal_server.py on another machine")
    ap.add_argument("--baud", type=int, default=GD.BAUD)
    ap.add_argument("--pan", type=float, default=0.0,
                    help="pan LEFT-positive, degrees")
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="tilt DOWN-positive, degrees")
    ap.add_argument("--approach-deg", type=float, default=20.0,
                    help="back off this far first so backlash lands on the "
                         "same side every run; 0 disables")
    ap.add_argument("--hold-s", type=float, default=3600.0,
                    help="hold the angle this long, Ctrl-C to stop early")
    ap.add_argument("--hz", type=float, default=2.0,
                    help="read-back print rate while holding")
    ap.add_argument("--read", action="store_true",
                    help="report where it is now and exit, commanding nothing")
    ap.add_argument("--park", action="store_true",
                    help="return to centre on exit instead of stopping where "
                         "it is")
    ap.add_argument("--fake", action="store_true",
                    help="run against the simulated board from "
                         "tests/test_gimbal_driver.py - no hardware, proves "
                         "the path before you are lying under the tank")
    a = ap.parse_args()

    # EXPLICIT, even though `SerialGimbal.__init__` loads it too. At import
    # `gimbal`'s limits are the 180 deg/s PLACEHOLDER, and `--fake` reads
    # MAX_PAN_RATE_DPS before any gimbal exists - which is the exact trap the
    # 2026-09-09 handoff records, where four grading tools scored a policy
    # against a servo a third slower than the measured one. The banner
    # printing twice is the price and it says which file it came from.
    G.load_calibration()

    if a.fake:
        # Relative to THIS FILE, not to the working directory: the tool is
        # run by absolute path as often as not, and `"tests"` only resolves
        # when the shell happens to be sitting in the repo root.
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "tests"))
        from test_gimbal_driver import Bench            # noqa: PLC0415
        bench = Bench(module_type=GD.MODULE_TYPE_GIMBAL,
                      rate_dps=G.MAX_PAN_RATE_DPS)
        gim = bench.gimbal()
        sleep, clock = bench.sleep, bench.now
        hold = min(a.hold_s, 3.0)
    else:
        # A `tcp://host:port` endpoint is a board wired to ANOTHER machine and
        # served by `gimbal_server.py` there - the Pi 5 case. `NetworkGimbal`
        # wears `SerialGimbal`'s surface exactly (tests/test_gimbal_link.py
        # group 7 introspects both rather than trusting a written list), so
        # everything below this line is the same code either way.
        try:
            if GL.is_network(a.port):
                gim = GL.NetworkGimbal(a.port, log=print)
            else:
                gim = GD.open_gimbal(a.port, baud=a.baud)
        except Exception as exc:                        # noqa: BLE001
            print(f"cannot open {a.port}: {type(exc).__name__}: {exc}")
            if not GL.is_network(a.port):
                print("If the board is wired to the Pi rather than to this "
                      "machine, run `gimbal_server.py --port /dev/ttyAMA0` "
                      "there and point this at tcp://raspberrypi5:5557.")
            return 2
        sleep, clock = time.sleep, time.monotonic
        hold = a.hold_s

    try:
        if a.read:
            p, t, n = _settled(gim, sleep, clock)
            if n == 0:
                print("SILENT - the board reported no position.")
                return 1
            print(f"MEASURED   pan {p:+7.2f} deg   tilt {t:+6.2f} deg down "
                  f"({n} samples)")
            return 0
        return run(gim, a.pan, a.tilt, a.approach_deg, hold, a.hz, a.park,
                   sleep, clock)
    finally:
        # close() stops where it is rather than parking, which is what keeps
        # the measured angle true after the tool returns.
        gim.close()


if __name__ == "__main__":
    sys.exit(main())
