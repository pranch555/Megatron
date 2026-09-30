"""gimbal_point.py: the bench tool that puts the camera at a KNOWN angle.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gimbal_point.py

WHY THIS FILE EXISTS. On 2026-09-28 the tool was run over the network against
the real gimbal on the Pi, `--pan 180`, to measure the camera's roll looking
backwards. It printed `confirmed` twice, printed `MEASURED pan +84.87` (an
average taken while the camera was still swinging round), reached +179.25,
went SILENT, and then held at +0.44 for the rest of the run. The Pi's
deadman had parked the servo, because the hold only READ and never sent
another command. `measure_camera_tilt.py` then measured the FRONT floor and
the result was nearly handed over as the rear one. At `--pan 0` the same
fault is invisible, because park IS 0/0 - which is how it survived.

So the board here is a FAKE PI with the three properties that produced that:

    set_target returns at once      NetworkGimbal's contract: "sent", never
                                    "arrived"
    0.17 s command-to-motion        tank_gimbal_calib.json latency_s
    parks after DEADMAN_S silence   gimbal_server.py's deadman, the same
                                    gimbal_link.DEADMAN_S constant

and group 1 proves the fake reproduces the field failure BEFORE any check
leans on it. A fake that cannot fail the old way cannot show the new way
fixed anything.

TIME IS SIMULATED, so a ten-second hold costs nothing and every timing claim
is exact. NO REAL BOARD, NO PI: this pins the tool's logic, not the link.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import gimbal as G                                            # noqa: E402
import gimbal_link as GL                                      # noqa: E402
import gimbal_point as GP                                     # noqa: E402

G.load_calibration()

STEP_S = 0.005          # the fake's integration step
LATENCY_S = 0.17        # measured command-to-motion, tank_gimbal_calib.json
FEEDBACK_HZ = 18.0      # measured feedback rate


class FakePi:
    """A servo behind a link, with the Pi server's deadman. Wears the part of
    NetworkGimbal's surface gimbal_point touches, and nothing else."""

    def __init__(self, pan=0.0, tilt=0.0, pan_jam=None):
        self.t = 0.0
        self.pan, self.tilt = float(pan), float(tilt)
        self.goal = (self.pan, self.tilt)
        self.queue = []                 # (t_apply, pan, tilt)
        self.last_cmd_t = 0.0
        self.parked = 0
        self.cmds = []                  # (t_sent, pan, tilt)
        self.hist = []                  # (t, pan, tilt)
        self.pan_jam = pan_jam          # the servo cannot pass this pan
        self._rep = (self.pan, self.tilt)
        self._rep_t = 0.0

    # -- the clock ---------------------------------------------------------
    def now(self):
        return self.t

    def sleep(self, dt):
        end = self.t + max(float(dt), 0.0)
        while self.t < end - 1e-12:
            h = min(STEP_S, end - self.t)
            self._advance(h)

    def _advance(self, h):
        self.t += h
        while self.queue and self.queue[0][0] <= self.t:
            _, p, q = self.queue.pop(0)
            self.goal = (p, q)
        if self.t - self.last_cmd_t > GL.DEADMAN_S and self.goal != (0.0, 0.0):
            self.goal = (0.0, 0.0)
            self.parked += 1
        gp, gt = self.goal
        dp = max(-G.MAX_PAN_RATE_DPS * h, min(G.MAX_PAN_RATE_DPS * h,
                                               gp - self.pan))
        dq = max(-G.MAX_TILT_RATE_DPS * h, min(G.MAX_TILT_RATE_DPS * h,
                                                gt - self.tilt))
        self.pan += dp
        self.tilt += dq
        if self.pan_jam is not None and self.pan > self.pan_jam:
            self.pan = self.pan_jam
        if self.t - self._rep_t >= 1.0 / FEEDBACK_HZ:
            self._rep = (self.pan, self.tilt)
            self._rep_t = self.t
        self.hist.append((self.t, self.pan, self.tilt))

    # -- NetworkGimbal's surface ----------------------------------------------
    def set_target(self, pan, tilt, *, confirm=True, deadline_s=None,
                   speed=0.0, accel=0.0):
        self.cmds.append((self.t, float(pan), float(tilt)))
        self.last_cmd_t = self.t
        self.queue.append((self.t + LATENCY_S, float(pan), float(tilt)))
        return True                     # SENT. Never "arrived".

    def read(self):
        return self._rep[0], self._rep[1], int(self._rep_t * 1e9)

    def banner(self):
        return ["  gimbal: FAKE Pi, deadman %.1f s" % GL.DEADMAN_S]

    def counters(self):
        return {}

    def close(self):
        pass


def run_tool(pi, pan, tilt, hold_s=10.0, approach=20.0):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = GP.run(pi, pan, tilt, approach, hold_s, 2.0, False,
                    pi.sleep, pi.now)
    return rc, buf.getvalue()


def measured_row(out):
    m = re.search(r"MEASURED\s+pan\s+([+-][\d.]+)\s+deg\s+tilt\s+([+-][\d.]+)",
                  out)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def main() -> int:                                            # noqa: C901
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    tol = GP._settle_tol_deg(FakePi())

    # -- 1. the fake reproduces the FIELD failure --------------------------
    pi = FakePi(pan=177.23, tilt=24.53)
    pi.set_target(180.0, 0.0)
    pi.sleep(6.0)                       # the OLD hold: read, never re-send
    check("the fake Pi PARKS a camera that is sent one target and then only "
          "read - the 2026-09-28 failure, reproduced before anything leans on "
          "the fake",
          pi.parked >= 1 and abs(pi.pan) < 1.0,
          f"parked {pi.parked}x, pan now {pi.pan:+.2f} after 6 s")

    # -- 2. the hold feeds the deadman, at pan 180 ---------------------------
    pi = FakePi(pan=177.23, tilt=24.53)
    rc, out = run_tool(pi, 180.0, 0.0, hold_s=10.0)
    t_hold = [h for h in pi.hist if h[0] >= pi.t - 10.0]
    worst = min(h[1] for h in t_hold)
    check("a 10 s HOLD at pan 180 stays at 180 - the deadman never fires",
          pi.parked == 0 and worst > 180.0 - tol,
          f"parked {pi.parked}x, lowest pan during the hold {worst:+.2f}")

    gaps = [b[0] - a[0] for a, b in zip(pi.cmds, pi.cmds[1:])]
    warn = GL.DEADMAN_S * GL.DEADMAN_WARN_FRAC
    check("the longest silence between commands is under the SERVER'S WARN "
          "threshold, so it never even warns, let alone parks",
          max(gaps) < warn,
          f"longest gap {max(gaps):.3f} s against warn {warn:.2f} s and "
          f"deadman {GL.DEADMAN_S:.1f} s")

    # -- 3. MEASURED is a settled angle, not an average of the swing ---------
    mp, mt = measured_row(out)
    check("the MEASURED row is taken AFTER arrival: field run read +84.87 "
          "for a camera that ended at +179.25",
          mp is not None and abs(GP._pan_err(mp, 180.0)) <= tol
          and abs(mt) <= tol,
          f"MEASURED pan {mp} tilt {mt}, settle band +/-{tol:.2f}")
    check("an honest arrival SAYS arrived and says to write the row down",
          "arrived" in out and "WRITE DOWN THE MEASURED ROW" in out
          and "DO NOT WRITE" not in out)

    # the same from the field's other start: +177 back to the front
    pi = FakePi(pan=177.23, tilt=24.53)
    rc, out = run_tool(pi, 0.0, 0.0, hold_s=1.0)
    mp, _ = measured_row(out)
    check("from +177 to pan 0 the MEASURED row is the front, not the -95.41 "
          "the field run printed",
          mp is not None and abs(mp) <= tol, f"MEASURED pan {mp}")

    # -- 4. the backlash APPROACH is actually reached ------------------------
    pi = FakePi(pan=0.0, tilt=0.0)
    rc, out = run_tool(pi, 180.0, 0.0, hold_s=0.5)
    first_final = next(c for c in pi.cmds if c[1] == 180.0)
    at_that = [h for h in pi.hist if h[0] <= first_final[0]][-1]
    check("the servo REACHES the approach point before the target is sent - "
          "over the network the target used to overtake it 0.1 s later",
          abs(at_that[1] - 160.0) <= tol and abs(at_that[2] + 20.0) <= tol,
          f"when 180 was first sent the servo was at pan {at_that[1]:+.2f} "
          f"tilt {at_that[2]:+.2f}, approach 160 / -20")

    # -- 5. a board that never gets there is SAID, and does not hang ---------
    pi = FakePi(pan=0.0, tilt=0.0, pan_jam=90.0)
    t0 = pi.t
    rc, out = run_tool(pi, 180.0, 0.0, hold_s=0.5)
    check("a JAMMED servo reports DID NOT ARRIVE and refuses the row, "
          "within a bounded wait",
          "DID NOT ARRIVE" in out and "DO NOT WRITE THIS DOWN" in out
          and (pi.t - t0) < 15.0,
          f"simulated time spent {pi.t - t0:.1f} s")

    # -- 6. --read commands NOTHING ----------------------------------------
    pi = FakePi(pan=33.0, tilt=5.0)
    p, t, n = GP._settled(pi, pi.sleep, pi.now)
    check("--read's average sends no command at all",
          len(pi.cmds) == 0 and n > 0 and abs(p - 33.0) < 0.01,
          f"{len(pi.cmds)} commands, {n} samples, pan {p}")

    # -- 7. pan error is WRAPPED ------------------------------------------
    check("the pan error wraps: -179.9 at a +180 target is 0.1 off, not 360",
          abs(GP._pan_err(-179.9, 180.0) - 0.1) < 1e-9
          and abs(GP._pan_err(179.25, 180.0) + 0.75) < 1e-9
          and abs(GP._pan_err(0.44, 0.0) - 0.44) < 1e-9)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    print("NOTE: NO REAL BOARD AND NO PI. The deadman, the latency and the "
          "18 Hz\n      feedback are modelled from the measured values; the "
          "real link is untested here.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
