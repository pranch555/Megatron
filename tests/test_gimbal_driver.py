"""gimbal_driver and measure_gimbal, against a SIMULATED Waveshare board.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gimbal_driver.py

Shaped after `tests/test_motor_bridge.py` group 14, which is the test that
pinned the I2C write-verify fix (CLAUDE.md 16.12c) against boards that
truncate, drop, permanently fail, and cannot echo. The failure modes here are
the same four and so are the assertions: a board that obeys must be confirmed
with NO retries, and a board that does not must be caught, bounded, and
counted.

THE SIMULATED BOARD IS THE FIRMWARE, not a mock of this module's expectations.
It parses the JSON, applies gimbal_module.h's own clamps, moves a servo at a
rate, maps the angle through the same 4095-tick arithmetic the firmware uses,
and emits `{"T":1001,...}` lines with "pan"/"tilt" present only under module
type 2 - exactly as ugv_advance.h's baseInfoFeedback() does. So a sign or
convention error in gimbal_driver shows up as a servo pointing the wrong way,
not merely as a wrong byte.

TIME IS SIMULATED. The board advances only when the driver sleeps, so every
timing assertion here is exact and none of them is slow. Group 12 is the one
that uses a REAL serial port, over a pty, and it SKIPS LOUDLY without pyserial
rather than passing quietly - CLAUDE.md 27.6c is the whole reason:

    "a lazy import keeps a module loadable on a machine that cannot exercise
     it, and then the tests report green about a path they never entered."
"""

from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gimbal_driver as GD                                    # noqa: E402
import measure_gimbal as MG                                   # noqa: E402

try:
    import gimbal as G                                        # noqa: E402
except Exception:                                             # noqa: BLE001
    G = None

BASE_NS = 1_700_000_000_000_000_000


# ===========================================================================
# the simulated General Driver board
# ===========================================================================

class FakeBoard:
    """gimbal_module.h and ugv_advance.h, in python, over a bytes buffer.

    Everything it models is a line from the firmware:
      - gimbalCtrlSimple clamps X to [-180,180] and Y to [-30,90]
      - the tick mapping is pos = 2047 +/- round(map(v, 0, 360, 0, 4095))
        and the read-back is its inverse, so the quantisation is real
      - "pan"/"tilt" ride the feedback ONLY under module type 2
      - {"T":135} halts the current move
    """

    def __init__(self, clock, *, module_type: int = 0,
                 feedback_period: float = 0.1, rate_dps: float = 180.0,
                 drop_writes: int = 0, truncate_writes: int = 0,
                 never_obeys: bool = False, fixable_module: bool = True,
                 raise_on_write: bool = False, quantise: bool = True) -> None:
        self._clock = clock
        self.t = 0.0
        self.module_type = module_type
        self.period = feedback_period
        self.rate = rate_dps
        self.drop_writes = drop_writes
        self.truncate_writes = truncate_writes
        self.never_obeys = never_obeys
        self.fixable_module = fixable_module
        self.raise_on_write = raise_on_write
        self.quantise = quantise
        self.is_open = True
        # firmware space: X right-positive, Y up-positive
        self.x = 0.0
        self.y = 0.0
        self.tx = 0.0
        self.ty = 0.0
        self.out = b""
        self.writes = 0          # lines the host handed to write()
        self.applied = 0         # commands the board actually acted on
        self.commands = []       # every command the board PARSED
        self._next_fb = 0.0
        # json_cmd.h CMD_LED_CTRL: both PWM outputs, a missing key reads 0
        self.io4 = 0
        self.io5 = 0

    # -- the pyserial surface ----------------------------------------------

    @property
    def in_waiting(self) -> int:
        if not self.is_open:
            raise OSError("port is closed")
        return len(self.out)

    def read(self, n: int) -> bytes:
        if not self.is_open:
            raise OSError("port is closed")
        got, self.out = self.out[:n], self.out[n:]
        return got

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise OSError("port is closed")
        if self.raise_on_write:
            raise OSError("write timeout")
        self.writes += 1
        if self.drop_writes > 0:
            self.drop_writes -= 1
            return len(data)                      # ACKed and not applied
        if self.truncate_writes > 0:
            self.truncate_writes -= 1
            data = data[:len(data) // 2]          # contact lost mid-line
        for line in data.split(b"\n"):
            line = line.strip()
            if line:
                self._handle(line)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False

    # -- the firmware -------------------------------------------------------

    @staticmethod
    def _clampf(v, lo, hi):
        return min(max(v, lo), hi)

    def _handle(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("ascii"))
        except Exception:                          # noqa: BLE001
            return                                 # a truncated line is noise
        self.commands.append(msg)
        t = int(msg.get("T", -1))
        if t == GD.CMD_MODULE_TYPE:
            if self.fixable_module:
                self.module_type = int(msg.get("cmd", 0))
            self.applied += 1
        elif t == GD.CMD_GIMBAL_CTRL_SIMPLE:
            if not self.never_obeys:
                self.tx = self._clampf(float(msg["X"]), GD.FW_PAN_MIN_DEG,
                                       GD.FW_PAN_MAX_DEG)
                self.ty = self._clampf(float(msg["Y"]), GD.FW_TILT_UP_MIN_DEG,
                                       GD.FW_TILT_UP_MAX_DEG)
            self.applied += 1
        elif t == GD.CMD_GIMBAL_CTRL_STOP:
            if not self.never_obeys:
                self.tx, self.ty = self.x, self.y  # halt where it is
            self.applied += 1
        elif t in (GD.CMD_BASE_FEEDBACK, GD.CMD_BASE_FEEDBACK_FLOW):
            self.applied += 1
        elif t == GD.CMD_LED_CTRL:
            self.io4 = int(msg.get("IO4", 0))
            self.io5 = int(msg.get("IO5", 0))
            self.applied += 1

    def _tick(self, dt: float) -> None:
        step = self.rate * dt
        for name in ("x", "y"):
            cur = getattr(self, name)
            tgt = getattr(self, "t" + name)
            d = tgt - cur
            setattr(self, name, tgt if abs(d) <= step
                    else cur + math.copysign(step, d))

    def _q(self, v: float, up: bool) -> float:
        """Through the firmware's own tick mapping and back."""
        if not self.quantise:
            return v
        pos = 2047 + (1 if up else -1) * round(v * GD.SERVO_TICKS_PER_TURN / 360.0)
        return (pos - 2047) * 360.0 / GD.SERVO_TICKS_PER_TURN * (1 if up else -1)

    def _emit(self) -> None:
        msg = {"T": GD.FEEDBACK_BASE_INFO, "L": 0, "R": 0,
               "r": 0.0, "p": 0.0, "y": 0.0, "temp": 30.0, "v": 11.4}
        if self.module_type == GD.MODULE_TYPE_GIMBAL:
            msg[GD.FB_PAN_KEY] = self._q(self.x, True)
            msg[GD.FB_TILT_KEY] = self._q(self.y, False)
        self.out += (json.dumps(msg) + "\n").encode("ascii")

    def advance(self, t: float) -> None:
        while self._next_fb <= t:
            self._tick(max(0.0, self._next_fb - self.t))
            self.t = self._next_fb
            self._emit()
            self._next_fb += self.period
        self._tick(max(0.0, t - self.t))
        self.t = t


class Bench:
    """A clock the test owns. The board only moves when the driver sleeps."""

    def __init__(self, **kw) -> None:
        self.t = 0.0
        self.board = FakeBoard(self.now, **kw)

    def now(self) -> float:
        return self.t

    def now_ns(self) -> int:
        return BASE_NS + int(self.t * 1e9)

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)
        self.board.advance(self.t)

    def open(self, port, baud):
        return self.board

    def gimbal(self, **kw) -> GD.SerialGimbal:
        return GD.SerialGimbal("fake", GD.BAUD, open_fn=self.open,
                               clock=self.now, now_ns=self.now_ns,
                               sleep=self.sleep, **kw)


def approx(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


def main() -> int:                                          # noqa: C901
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    # -- 1. the protocol, against the firmware it was read from -------------
    check("the command numbers are the firmware's",
          (GD.CMD_GIMBAL_CTRL_SIMPLE, GD.CMD_GIMBAL_CTRL_MOVE,
           GD.CMD_GIMBAL_CTRL_STOP, GD.CMD_BASE_FEEDBACK,
           GD.CMD_BASE_FEEDBACK_FLOW, GD.CMD_MODULE_TYPE,
           GD.FEEDBACK_BASE_INFO, GD.MODULE_TYPE_GIMBAL, GD.BAUD)
          == (133, 134, 135, 130, 131, 4, 1001, 2, 115200),
          "json_cmd.h, ugv_advance.h, General_Driver.ino Serial.begin(115200)")
    check("the firmware's silent clamps are recorded, and the tilt one is "
          "ASYMMETRIC",
          (GD.FW_PAN_MIN_DEG, GD.FW_PAN_MAX_DEG) == (-180.0, 180.0)
          and (GD.FW_TILT_UP_MIN_DEG, GD.FW_TILT_UP_MAX_DEG) == (-30.0, 90.0),
          "gimbal_module.h constrainFloat(Xinput,-180,180) and "
          "(Yinput,-30,90). The asymmetry is the evidence that Y is UP")
    check("one servo tick is 360/4095 deg, so quantisation cannot matter here",
          approx(GD.POS_QUANT_DEG, 0.0879, 1e-4),
          f"{GD.POS_QUANT_DEG:.5f} deg, against a {GD.DEFAULT_POS_TOL_DEG} deg "
          f"confirm band")

    # -- 2. signs, BOTH directions on BOTH axes -----------------------------
    # A round trip cannot catch a flipped sign - it flips both ways and comes
    # back. What pins it is that a LEFT command must produce a NEGATIVE
    # firmware X under the assumed convention, and a DOWN command a NEGATIVE
    # firmware Y, and that each is the opposite for the opposite input.
    x_l, y_d = GD.to_firmware(+30.0, +20.0)
    x_r, y_u = GD.to_firmware(-30.0, -20.0)
    check("pan LEFT-positive and tilt DOWN-positive map to the board's "
          "right-positive X and up-positive Y, on both signs",
          x_l < 0 and x_r > 0 and y_d < 0 and y_u > 0
          and approx(x_l, -30.0, 1e-9) and approx(y_d, -20.0, 1e-9),
          f"left +30 -> X {x_l:+.0f}; right -30 -> X {x_r:+.0f}; "
          f"down +20 -> Y {y_d:+.0f}; up -20 -> Y {y_u:+.0f}")
    check("from_firmware is the exact inverse, on both signs",
          GD.from_firmware(*GD.to_firmware(37.5, -12.25)) == (37.5, -12.25)
          and GD.from_firmware(*GD.to_firmware(-37.5, 12.25)) == (-37.5, 12.25))
    check("a CALIBRATED sign overrides the assumed one rather than being "
          "stored and ignored",
          GD.to_firmware(+30.0, +20.0, +1.0, +1.0) == (30.0, 20.0),
          "the bench writes pan_sign to tank_gimbal_calib.json; a conversion "
          "that read the module constant would leave that measurement inert "
          "(CLAUDE.md 20.7b)")
    check("the firmware tilt window, expressed DOWN-positive, is the negation "
          "with its ends swapped",
          GD.firmware_window_down_deg() == (-90.0, 30.0),
          "-30..+90 up-positive is 90 up and 30 down = -90..+30 down-positive")

    # -- 3. A COOPERATIVE BOARD. THE HONEST CASE MUST PASS. -----------------
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    pan, tilt, t_ns = g.read()
    check("a cooperative board reports an angle, and it is a real timestamp",
          approx(pan, 0.0, 0.1) and approx(tilt, 0.0, 0.1)
          and t_ns is not None and t_ns > BASE_NS - 1,
          f"pan {pan} tilt {tilt}")
    ok = g.set_target(40.0, 15.0)
    pan, tilt, _ = g.read()
    check("set_target lands FIRST TIME on a board that obeys, and the servo "
          "physically got there",
          ok and approx(pan, 40.0, 0.2) and approx(tilt, 15.0, 0.2),
          f"read back pan {pan:.2f} tilt {tilt:.2f}")
    check("and it took ZERO retries, though the slew took real time",
          g.write_retries == 0 and g.write_failures == 0
          and g.write_errors == 0,
          f"counters {g.counters()}. A servo that is MOVING is obeying; "
          f"re-asserting on a timer would make this nonzero on every healthy "
          f"move, which is CLAUDE.md 16.12's false-alarm trap")
    check("the board was commanded in ITS convention, not ours",
          any(c.get("T") == GD.CMD_GIMBAL_CTRL_SIMPLE
              and approx(c.get("X"), -40.0, 1e-6)
              and approx(c.get("Y"), -15.0, 1e-6) for c in b.board.commands),
          "left +40 and down +15 reach the board as X -40, Y -15")

    check("the board's OWN IMU stabiliser is switched off explicitly at "
          "startup, not merely left alone",
          any(c.get("T") == GD.CMD_GIMBAL_STEADY and c.get("s") == 0
              for c in b.board.commands),
          "gimbal_module.h gimbalSteady calls gimbalCtrlSimple every cycle "
          "from the ESP32's own IMU, so left on it overwrites every target "
          "and set_target reads as a dead bus. The setting survives a power "
          "cycle and a boot mission can set it, so assert it (CLAUDE.md 11.2)")

    # -- 4. A BOARD THAT DROPS THE FIRST WRITE ------------------------------
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    b.board.drop_writes = 1
    ok = g.set_target(40.0, 0.0)
    pan, _, _ = g.read()
    check("a DROPPED command is detected, re-sent, and lands",
          ok and approx(pan, 40.0, 0.2),
          f"read back {pan}")
    check("and it is counted exactly once for the drive log",
          g.write_retries == 1 and g.write_failures == 0,
          f"counters {g.counters()}")

    # A truncated line is invalid JSON, so the board discards it. On a line
    # protocol truncation and loss are INDISTINGUISHABLE from the host, which
    # is a real difference from the I2C case of CLAUDE.md 16.12c where byte 0
    # landed and the rest did not - there is no `write_truncated` counter here
    # because there is no way to earn one.
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    b.board.truncate_writes = 1
    ok = g.set_target(-40.0, 0.0)
    pan, _, _ = g.read()
    check("a TRUNCATED command is retried through the same way",
          ok and approx(pan, -40.0, 0.2) and g.write_retries == 1,
          "a half-written JSON line fails to parse, so the board ignores it")

    # -- 5. A BOARD THAT NEVER OBEYS ----------------------------------------
    b = Bench()
    g = b.gimbal(stream_feedback=True)
    b.sleep(0.25)
    g.read()                       # a real caller has a position by now
    b.board.never_obeys = True
    budget = g.confirm_deadline_s(60.0, 0.0)
    t_before = b.t
    ok = g.set_target(60.0, 0.0)
    elapsed = b.t - t_before
    check("a board that never obeys returns False rather than claiming "
          "success", ok is False, f"counters {g.counters()}")
    check("and it gives up on a DERIVED deadline instead of hanging the "
          "caller",
          elapsed <= budget + 4 * GD.POLL_S,
          f"gave up after {elapsed:.2f} s against a deadline of "
          f"{budget:.2f} s = 2x the geometric slew + settle + the whole "
          f"retry budget")

    # WITH NO POSITION YET the deadline has to fall back to the whole travel,
    # because "how far is it from here" has no answer. Failing LONG is the
    # only safe direction: a deadline that undercuts an honest slew reports a
    # working gimbal as broken, which is CLAUDE.md 16.12's trap.
    b2 = Bench()
    g2 = b2.gimbal()
    check("with no read-back yet, the deadline is the conservative "
          "whole-range one, never a short guess",
          g2.confirm_deadline_s(60.0, 0.0) > budget,
          f"{g2.confirm_deadline_s(60.0, 0.0):.2f} s cold against "
          f"{budget:.2f} s once the position is known")
    check("it stopped re-sending after WRITE_ATTEMPTS rather than hammering "
          "the port for the whole deadline",
          g.write_retries == GD.WRITE_ATTEMPTS - 1 and g.write_failures == 1,
          f"{g.write_retries} retries, bounded at "
          f"{GD.WRITE_ATTEMPTS - 1}")
    check("and it did not raise",
          True, "reaching this line is the assertion")

    # -- 6. A BOARD THAT CANNOT REPORT ITS POSITION -------------------------
    b = Bench(module_type=0, fixable_module=False)
    g = b.gimbal()
    b.sleep(3.0)
    g.read()
    check("a board that answers but never reports pan/tilt is detected",
          g.verify_position is False and g.frames > 0,
          f"{g.frames} frames, {g.positionless} of them without angles")
    check("and it is detected ONCE, not polled forever",
          len(g.notes) == 1 and "module type" in g.notes[0],
          f"notes {g.notes}")
    check("read() stays NULL rather than falling back to zero",
          g.read() == (None, None, None),
          "camera_link.py:221 - null is a different claim from an angle of "
          "zero and is recorded as one")
    frames_at = g.frames
    ok = g.set_target(40.0, 0.0)
    check("set_target degrades to write-and-carry-on instead of retrying "
          "against a confirmation that will never come",
          ok is True and g.write_failures == 0 and g.write_retries == 0,
          "same shape as MotorBridge dropping the 0x33 readback on a board "
          "that cannot echo")
    check("and it cost no extra polling to do it",
          g.frames == frames_at,
          "it returned without entering the confirm loop at all")

    # The module type IS re-sent once, because the first few frames after boot
    # legitimately have no angles in them (ugv_advance.h adds them only under
    # case 2). A board that can be fixed, is.
    b = Bench(module_type=0, fixable_module=True)
    g = b.gimbal()
    b.sleep(0.5)
    pan, _, _ = g.read()
    check("a board that merely BOOTED in the wrong module type is fixed, not "
          "condemned",
          pan is not None and g.verify_position is True,
          f"pan {pan}; module type set at construction and re-sent on the "
          f"first bare frame")

    # -- 7. LIMITS: delegated, then clamped again to what the BOARD accepts --
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    want = GD.TILT_MAX_DEG + 40.0        # past the contract, inside the board
    g.set_target(0.0, want, confirm=False)
    sent = [c for c in b.board.commands
            if c.get("T") == GD.CMD_GIMBAL_CTRL_SIMPLE][-1]
    y_lim = GD.to_firmware(0.0, GD.TILT_MAX_DEG, g.pan_sign, g.tilt_sign)[1]
    check("an out-of-range target is clamped through gimbal.clamp, not "
          "reimplemented here",
          approx(sent["Y"], y_lim, 1e-6),
          f"asked for {want:+.0f} down, sent Y {sent['Y']:+.2f}, which is the "
          f"contract limit {GD.TILT_MAX_DEG:+.0f}")
    if G is not None:
        check("and the contract's limits sit INSIDE the firmware's own silent "
              "clamps, which is the safe direction",
              (GD.firmware_window_down_deg()[0] <= G.TILT_MIN_DEG
               and G.TILT_MAX_DEG <= GD.firmware_window_down_deg()[1]
               and GD.firmware_pan_window_deg()[0] <= G.PAN_MIN_DEG
               and G.PAN_MAX_DEG <= GD.firmware_pan_window_deg()[1]),
              f"contract tilt [{G.TILT_MIN_DEG:+.0f}, {G.TILT_MAX_DEG:+.0f}] "
              f"inside firmware {GD.firmware_window_down_deg()}. Wider would "
              f"mean confirming against an angle the board silently refuses")

    # A target the FIRMWARE would swallow is NAMED rather than presenting as a
    # servo that never moves.
    # THE `clamped` COUNTER EXISTS FOR A DRIFT THAT CANNOT HAPPEN TODAY, and
    # that is worth being explicit about rather than writing a test that
    # passes for the wrong reason. gimbal.py's limits currently sit INSIDE the
    # firmware's, so `clamp` never lets a target reach the firmware window at
    # all and the counter can never fire through the public path. The
    # condition it guards is the contract drifting WIDER than the board - so
    # the test creates exactly that, by standing the contract clamp down for
    # one call. A test that could only pass because today's limits are narrow
    # would silently stop testing anything the day they were widened.
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    fw_lo, _ = GD.firmware_window_down_deg(g.tilt_sign)
    real_clamp, GD.clamp = GD.clamp, lambda p, t: (p, t)
    try:
        before = g.clamped
        g.set_target(0.0, fw_lo - 10.0, confirm=False)
        sent = [c for c in b.board.commands
                if c.get("T") == GD.CMD_GIMBAL_CTRL_SIMPLE][-1]
    finally:
        GD.clamp = real_clamp
    check("a target outside what the BOARD accepts is counted as `clamped`, "
          "and sent at the edge rather than past it",
          g.clamped == before + 1
          and approx(sent["Y"], GD.FW_TILT_UP_MAX_DEG, 1e-6),
          f"clamped {g.clamped}, sent Y {sent['Y']:+.1f}. Without this the "
          f"firmware swallows the excess silently and the confirm loop reads "
          f"as a dead servo")

    # The clamp signature is RESOLVED AT IMPORT and anything unrecognised
    # raises there. A per-call guess that fell through on a surprise would
    # apply no limit at all, which is CLAUDE.md 18.1: a stale name is still a
    # valid name, and a clamp that silently does nothing is how an
    # out-of-range angle reaches a servo. Both directions asserted.
    if G is not None:
        check("the delegated clamp signature is pinned, not guessed per call",
              GD.CLAMP_ARITY == 2,
              "gimbal.clamp(pan_deg, tilt_deg) -> (pan, tilt)")
    real_g = GD._G
    try:
        class _Weird:
            @staticmethod
            def clamp(a, b, c, d):                  # not a shape it knows
                return a, b
        GD._G = _Weird
        raised = ""
        try:
            GD._clamp_arity()
        except RuntimeError as exc:
            raised = str(exc)
        check("and a clamp whose signature MOVED raises, naming what changed, "
              "rather than picking a branch at random",
              "4 positional" in raised and "silently applies no limit"
              not in raised and bool(raised),
              raised[:110])
    finally:
        GD._G = real_g

    # -- 8. STALENESS: an old angle is a confident lie ----------------------
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    check("a fresh measurement reads as a number", g.read()[0] is not None)
    b.t += 10.0                         # time passes, the board says nothing
    check("a measurement older than the staleness window reads as NULL",
          g.read() == (None, None, None) and g.stale_reads >= 1,
          f"stale window {g.stale_s:.2f} s = {GD.FEEDBACK_STALE_PERIODS:.0f} "
          f"feedback periods. CLAUDE.md 17.6: a threshold set from a BELIEVED "
          f"rate is a bug waiting for a log to be read")
    check("the staleness window is DERIVED from the measured feedback rate, "
          "not typed",
          approx(g.stale_s,
                 GD.FEEDBACK_STALE_PERIODS * g.feedback_period_s, 1e-9))
    check("and the no-progress timer cannot be shorter than the board's own "
          "report rate",
          g.reassert_s >= 2.0 * g.feedback_period_s,
          f"reassert {g.reassert_s:.2f} s vs a {g.feedback_period_s:.2f} s "
          f"period. Under two periods an obeying servo looks stationary and "
          f"every honest move earns a retry")

    # -- 9. STOP: repeat and confirm, and it never raises -------------------
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    g.set_target(60.0, 0.0, confirm=False)
    b.sleep(0.1)                                    # catch it mid-slew
    writes_before = b.board.writes
    ok = g.stop()
    pan_a, _, _ = g.read()
    b.sleep(0.5)
    pan_b, _, _ = g.read()
    check("stop() halts a move in progress and CONFIRMS it stopped",
          ok is True and g.stop_confirmed is True
          and approx(pan_a, pan_b, 4.0 * GD.POS_QUANT_DEG)
          and abs(pan_a) < 59.0,
          f"stopped at {pan_a:.1f} deg, still there at {pan_b:.1f}; "
          f"reason '{g.stop_reason}'")
    check("and it wrote STOP_WRITES times back to back, to beat a dropped "
          "line",
          b.board.writes - writes_before >= GD.STOP_WRITES,
          f"{b.board.writes - writes_before} writes; a shutdown path has no "
          f"next write to correct a lost one (CLAUDE.md 16.12)")

    # THE HONEST CASE MUST PASS: a real slew takes time, and a deadline that
    # undercuts it screams at every clean shutdown.
    b = Bench(rate_dps=20.0)                        # a slow, obedient gimbal
    g = b.gimbal()
    b.sleep(0.25)
    g.set_target(GD.PAN_MAX_DEG, 0.0, confirm=False)
    b.sleep(0.2)
    check("an OBEDIENT but slow gimbal is confirmed stopped rather than "
          "reported failed",
          g.stop() is True,
          "16.12: 'test that it passes on the honest case as well as failing "
          "on the dishonest one'")

    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    b.board.never_obeys = True                      # ignores {"T":135} too
    b.board.tx, b.board.ty = 170.0, 80.0            # and keeps slewing
    t_before = b.t
    ok = g.stop(deadline_s=1.0)
    check("a gimbal that will not stop returns False rather than claiming it "
          "did", ok is False and g.stop_confirmed is False,
          f"reason '{g.stop_reason}'")
    check("and it gives up on the deadline instead of hanging a shutdown path",
          (b.t - t_before) <= 1.0 + GD.STOP_WRITES * GD.STOP_GAP_S + 4 * GD.POLL_S,
          f"{b.t - t_before:.2f} s against a 1.0 s deadline")

    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    b.board.close()
    threw = False
    try:
        r_closed = g.stop()
    except Exception as exc:                        # noqa: BLE001
        threw, r_closed = True, None
    check("stop() on an ALREADY CLOSED port does not raise",
          not threw and r_closed is False,
          "it runs in shutdown paths, where a stop that throws is worse than "
          "one that fails")
    threw = False
    try:
        g.park()
        g.close()
        g.close()
    except Exception:                               # noqa: BLE001
        threw = True
    check("park() and a double close() on a dead port do not raise either",
          not threw)

    b = Bench()
    g = b.gimbal(calib={"park_pan_deg": 12.0, "park_tilt_down_deg": -8.0})
    b.sleep(0.25)
    g.set_target(70.0, 20.0)
    ok = g.park()
    pan, tilt, _ = g.read()
    check("park() goes to the CALIBRATED parked pose and confirms it",
          ok and approx(pan, 12.0, 0.3) and approx(tilt, -8.0, 0.3),
          f"parked at {pan:.2f}, {tilt:.2f}; distinct from stop(), which "
          f"halts wherever it happens to be")

    # park() repeats the WRITE and confirms ONCE. Retrying the whole confirm
    # would multiply an already generous deadline by STOP_WRITES, and a
    # shutdown path that refuses to finish for half a minute is its own kind
    # of failure.
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    g.set_target(60.0, 0.0)        # drive it AWAY from the park pose first,
    b.board.never_obeys = True     # or "already there" confirms instantly and
    budget = g.confirm_deadline_s(0.0, 0.0)   # the test proves nothing
    t_before = b.t
    ok = g.park()
    check("park() on a gimbal that will not move is bounded by ONE deadline, "
          "not STOP_WRITES of them",
          ok is False
          and (b.t - t_before) <= budget + GD.STOP_WRITES * GD.STOP_GAP_S
          + 4 * GD.POLL_S,
          f"{b.t - t_before:.2f} s against one {budget:.2f} s deadline; "
          f"{GD.STOP_WRITES} of them would be "
          f"{GD.STOP_WRITES * budget:.1f} s of a shutdown path refusing to "
          f"finish")

    # -- 10. A PORT THAT DIES MID-RUN ---------------------------------------
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    check("angles before the port dies", g.read()[0] is not None)
    b.board.raise_on_write = True
    ok = g.set_target(30.0, 0.0, confirm=False)
    check("a write that raises is counted, not propagated",
          ok is False and g.write_errors >= 1,
          f"counters {g.counters()}")
    b.board.close()
    threw = False
    try:
        for _ in range(5):
            b.sleep(0.1)
            out = g.read()
    except Exception:                               # noqa: BLE001
        threw = True
    check("a DEAD port degrades to NoGimbal behaviour rather than blocking or "
          "raising",
          not threw and out == (None, None, None) and g.read_failures >= 1,
          "a camera thread that blocks on a wedged USB device takes the "
          "colour path down with it")

    # -- 11. the reporting surface ------------------------------------------
    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    c = g.counters()
    check("counters() carries the same shape MotorBridge logs as `i2c`",
          set(c) == {"retries", "failures", "errors", "read_failures",
                     "clamped", "frames", "positionless", "stale", "pos_ok"},
          f"{c}")
    b.board.out += b"not json at all\n"
    pan_before = g.read()[0]
    check("garbage on the wire is counted and dropped, never parsed as an "
          "angle",
          g.read_failures >= 1 and g.read()[0] == pan_before,
          "the board also prints plain-text notices; a non-JSON line is "
          "noise, not a fault, and it must not disturb the last good angle")
    st = g.state()
    if G is not None:
        check("state() builds a real gimbal.GimbalState",
              isinstance(st, G.GimbalState) and approx(st.pan_deg, 0.0, 0.2),
              f"{st}")
    b.t += 10.0
    check("state() returns None when there is no measurement, NOT a "
          "zeroed one",
          g.state() is None,
          "GimbalState(0,0,0,0) is a valid state meaning 'centred and "
          "still'; handing it back for 'the port is dead' is the null-versus-"
          "zero confusion all over again")

    b = Bench()
    g = b.gimbal()
    b.sleep(0.25)
    for line in g.banner():
        assert isinstance(line, str)
    check("the banner names the contract source and says the pan sign is "
          "ASSUMED",
          any("ASSUMED" in ln for ln in g.banner())
          and any(GD.CONTRACT_SOURCE in ln for ln in g.banner()),
          g.banner()[-1].strip())

    # -- 12. THE REAL TRANSPORT, over a pty. SKIPS LOUDLY. ------------------
    #
    # CLAUDE.md 27.6c: every one of 70 checks passed with `zmq.TCP_NODELAY` in
    # the code, a socket option that does not exist, because pyzmq was absent
    # and no test had ever opened a socket. The codec was tested exhaustively
    # and the TRANSPORT was not tested at all. Everything above this line runs
    # against an object that merely LOOKS like a serial port; this is the only
    # group that opens a real one.
    skipped_transport = True
    try:
        import serial                                        # noqa: PLC0415
        have_serial = True
    except ImportError:
        have_serial = False
    if not have_serial:
        print("\n[--] REAL SERIAL TRANSPORT: SKIPPED, pyserial is not "
              "installed.")
        print("     THE TRANSPORT IS THEREFORE UNTESTED. Everything above ran "
              "against a\n     stand-in object. `pip install pyserial` and "
              "re-run before trusting\n     gimbal_driver._open_serial, its "
              "timeouts, or its byte handling.")
        print("     This is CLAUDE.md 27.6c: a suite that passes quietly "
              "about a path it\n     never entered is how a nonexistent "
              "socket option shipped.")
    elif not hasattr(os, "openpty"):                          # pragma: no cover
        print("\n[--] REAL SERIAL TRANSPORT: SKIPPED, no openpty on this "
              "platform.")
    else:
        master, slave = os.openpty()
        try:
            ser = GD._open_serial(os.ttyname(slave), GD.BAUD)
            g = GD.SerialGimbal(os.ttyname(slave), GD.BAUD,
                                open_fn=lambda *_a: ser)
            sent = os.read(master, 4096)
            check("a REAL serial port carries the setup commands as "
                  "newline-delimited JSON",
                  b'"T":4' in sent and b'"T":131' in sent
                  and sent.endswith(b"\n"),
                  repr(sent[:120]))
            frame = json.dumps({"T": GD.FEEDBACK_BASE_INFO, "L": 0, "R": 0,
                                GD.FB_PAN_KEY: -30.0,
                                GD.FB_TILT_KEY: -15.0}) + "\n"
            os.write(master, frame.encode("ascii"))
            deadline = __import__("time").monotonic() + 2.0
            pan = None
            while __import__("time").monotonic() < deadline and pan is None:
                pan, tilt, _ = g.read()
            check("and a real frame comes back through the real port with the "
                  "signs applied",
                  approx(pan, 30.0, 1e-6) and approx(tilt, 15.0, 1e-6),
                  f"board X -30 Y -15 -> pan {pan} left, tilt {tilt} down")
            check("a non-blocking read on a real port returns immediately "
                  "when there is nothing to say",
                  g.read()[0] is not None and ser.timeout == 0,
                  "timeout=0 is what makes read() safe to call from the "
                  "camera loop")
            skipped_transport = False
            g.close()
        finally:
            os.close(master)
            try:
                os.close(slave)
            except OSError:
                pass

    # -- 13 to 16. THE BENCH VERDICTS, against data whose answer is known ---
    #
    # CLAUDE.md 17.10b: "A bench script that cannot tell a deadband from
    # measurement noise sends the next session to change the wrong constant.
    # Test the VERDICT, not just the arithmetic." And 20.1b: "a diagnostic
    # that can only ever answer, answers wrongly."
    def vpos(rows):
        return MG.position_verdict(rows)["verdict"]

    six = (-40.0, -20.0, 0.0, 20.0, 40.0, 60.0)
    clean = [{"commanded": c, "up": [c, c + 0.01], "down": [c, c - 0.01]}
             for c in six]
    check("a clean axis reads CLEAN", vpos(clean) == "clean")

    lash = [{"commanded": c, "up": [c - 0.5, c - 0.52],
             "down": [c + 0.5, c + 0.48]} for c in six]
    v = MG.position_verdict(lash)
    check("1 deg of BACKLASH is found, and measured",
          v["verdict"] == "backlash" and approx(v["backlash_deg"], 1.0, 0.05),
          f"{v['backlash_deg']} deg. Both approach directions are required "
          f"for this to be visible at all (REALSENSE_PLAN 2.2)")

    flip = [{"commanded": c, "up": [c - s * 0.5, c - s * 0.52],
             "down": [c + s * 0.5, c + s * 0.48]}
            for c, s in zip(six, (1, -1, 1, -1, 1, -1))]
    check("the SAME MAGNITUDE with the sign flipping reads NOISE, not "
          "backlash",
          vpos(flip) == "noise",
          "sign consistency is the discriminator: noise cannot prefer a "
          "direction, and a mean of alternating gaps is zero, which is why "
          "the magnitude and the sign are two separate statistics")

    check("a 0.9 slope reads GAIN, which wants a different fix",
          vpos([{"commanded": c, "up": [0.9 * c, 0.9 * c + 0.01],
                 "down": [0.9 * c, 0.9 * c - 0.01]} for c in six]) == "gain")
    check("a 3 deg shift reads OFFSET, which is a calibration constant",
          vpos([{"commanded": c, "up": [c + 3.0, c + 3.01],
                 "down": [c + 3.0, c + 2.99]} for c in six]) == "offset")

    check("ONE reading per direction gives NO VERDICT, because there is no "
          "scatter to compare an effect against",
          vpos([{"commanded": c, "up": [c - 0.5], "down": [c + 0.5]}
                for c in six]) == "no_verdict",
          "17.10b: a deadband called off one low row among five was the "
          "defect that cost a session")
    check("too few positions gives NO VERDICT rather than a slope off a short "
          "lever arm",
          vpos(clean[:3]) == "no_verdict", "CLAUDE.md 16.2")

    check("a steady feedback stream reads STEADY",
          MG.feedback_verdict([0.1] * 40)["verdict"] == "steady")
    check("a stream that is a rate PLUS STALLS is named as such, so nobody "
          "sizes a watchdog off its median",
          MG.feedback_verdict(([0.02] * 36) + [0.5] * 4)["verdict"] == "bursty",
          "CLAUDE.md 17.6: the odom watchdog sat at 0.15 s against a p90 gap "
          "of 0.168 s and zeroed the wheels on 17.5% of one drive")
    check("four gaps is not a rate", MG.feedback_verdict([0.1] * 4)["verdict"]
          == "no_verdict")

    # The colouring question REALSENSE_PLAN 2.2 says the bench exists to
    # settle, and its threshold is derived from two imported constants.
    budget = MG.ANGLE_BUDGET_DEG
    check("the colour angle budget is DERIVED from the voxel size and the "
          "fusion range, not chosen",
          approx(budget, math.degrees(MG._VOXEL_M / MG._MAX_RANGE_M), 1e-9),
          f"{budget:.4f} deg = {MG._VOXEL_M * 100:.0f} cm / "
          f"{MG._MAX_RANGE_M:.0f} m. A point that moves less than one voxel "
          f"cannot land in the wrong one")
    slow = MG.latency_verdict(0.05, 0.2, 50.0, 5.0)
    fast = MG.latency_verdict(0.05, 0.2, 50.0, 180.0)
    check("a SLOW sweep can be coloured while it moves",
          slow["verdict"] == "colour_while_moving")
    check("a FAST sweep cannot, and the script says what rate would be "
          "acceptable instead of only refusing",
          fast["verdict"] == "park_to_colour"
          and fast["colour_while_slewing_below_dps"] > 0,
          f"cap the sweep at {fast['colour_while_slewing_below_dps']:.0f} "
          f"deg/s, or colour only parked frames")
    check("with no feedback rate there is no colouring rule to derive",
          MG.latency_verdict(0.05, 0.2, None, 5.0)["verdict"] == "no_verdict")

    check("the tilt travel is compared against REALSENSE_PLAN 11.1's table, "
          "read from gimbal.py rather than retyped",
          MG.limit_verdict({"tilt_min_deg": -70.0,
                            "tilt_max_deg": 30.0})["verdict"] == "covers_11_1"
          and MG.limit_verdict({"tilt_min_deg": -40.0,
                                "tilt_max_deg": 30.0})["verdict"]
          == "short_of_11_1"
          and MG.limit_verdict({"tilt_min_deg": -70.0})["verdict"]
          == "no_verdict",
          f"needs [{MG.limit_verdict({}).get('needed_min_deg', -65)}, "
          f"{MG.limit_verdict({}).get('needed_max_deg', 25)}] down-positive")

    # -- 17. the file the bench writes must be one gimbal.py will READ ------
    if G is not None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "tank_gimbal_calib.json")
            MG.write_calibration(p, {"tilt_min_deg": -60.0,
                                     "tilt_max_deg": 20.0,
                                     "settle_s": 0.21, "measured": True},
                                 {"feedback_hz": 12.5, "latency_s": 0.04,
                                  "pan_sign": -1.0, "tilt_sign": -1.0}, "t")
            refused = ""
            try:
                lim = G.load_calibration(p)
            except Exception as exc:                          # noqa: BLE001
                lim, refused = None, str(exc)
            check("gimbal.load_calibration ACCEPTS what measure_gimbal writes",
                  lim is not None and approx(lim.tilt_min_deg, -60.0, 1e-9),
                  refused or "it refuses unknown keys on purpose, so the "
                             "driver's timing lives under `driver`")
            back = GD.load_calibration(p)
            check("and gimbal_driver reads the nested driver block back out",
                  back.get("feedback_hz") == 12.5
                  and back.get("latency_s") == 0.04
                  and back.get("measured") is True,
                  f"{ {k: back[k] for k in sorted(back) if k != 'notes'} }")
            # A bench that measures a range the BOARD will not command must
            # say so at the moment it writes the file. gimbal.load_calibration
            # validates only that ranges are non-empty and rates positive - it
            # does not know about the firmware window and should not, since
            # that is a property of the board rather than of the kinematics.
            # Without this, a file saying tilt_max_deg +60 down loads cleanly
            # and is then swallowed silently by gimbal_module.h.
            import io as _io
            import contextlib as _ctx
            p2 = os.path.join(td, "wide.json")
            buf = _io.StringIO()
            with _ctx.redirect_stdout(buf):
                MG.write_calibration(
                    p2, {"tilt_max_deg": GD.firmware_window_down_deg()[1] + 30.0,
                         "measured": True}, {}, "t")
            wide = buf.getvalue()
            buf2 = _io.StringIO()
            with _ctx.redirect_stdout(buf2):
                MG.write_calibration(
                    p2, {"tilt_max_deg": GD.firmware_window_down_deg()[1] - 5.0,
                         "measured": True}, {}, "t")
            narrow = buf2.getvalue()
            check("a bench range WIDER than the firmware will command is "
                  "warned about, and a range inside it is not",
                  "BINDING" in wide.upper() or "BOARD WILL COMMAND" in wide,
                  "and the measurement is still written as measured - "
                  "truncating it to fit a software limit is how a real "
                  "finding gets lost")
            check("and an in-range calibration is written silently, so the "
                  "warning means something when it appears",
                  "BOARD WILL COMMAND" not in narrow,
                  "16.12: a check that fires on the honest case is a check "
                  "people learn to ignore")

            g2 = GD.SerialGimbal("fake", GD.BAUD,
                                 open_fn=Bench().open, calib=back)
            check("a MEASURED feedback rate sizes the staleness window, "
                  "replacing the placeholder",
                  approx(g2.stale_s, GD.FEEDBACK_STALE_PERIODS / 12.5, 1e-9)
                  and g2.calibrated is True,
                  f"stale {g2.stale_s:.3f} s from 12.5 Hz, against the "
                  f"placeholder "
                  f"{GD.FEEDBACK_STALE_PERIODS * GD.DEFAULT_FEEDBACK_PERIOD_S:.3f}")

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    if skipped_transport:
        print("NOTE: the real serial transport was NOT exercised. See group 12.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
