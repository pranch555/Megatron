"""motor_bridge verification against a simulated Hiwonder board.

The simulated board implements the smbus2 block-read/block-write interface
over a register file, and models the physical consequence of a speed command:
wheels spin at counts / counts_per_radps and the encoder totals accumulate,
including the per-wheel command sign and encoder sign. That means a wiring or
sign error in motor_bridge shows up as a wrong recovered wheel speed, not just
a wrong byte.

Run:  python C:/simTankJetson/tests/test_motor_bridge.py
"""

from __future__ import annotations

import math
import os
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from motor_bridge import (  # noqa: E402
    INT32_SPAN,
    MOTOR_TYPE_JGB37_520,
    REG_BATTERY,
    REG_ENCODER,
    REG_ENCODER_POLARITY,
    REG_MOTOR_TYPE,
    REG_PWM,
    REG_SPEED,
    WHEEL_KEYS,
    HiwonderEMM,
    MotorBridge,
    _from_int32_le,
    _to_int8,
)

COUNTS_PER_REV = 1980.0
COUNTS_PER_RADPS = 3.15
ADDR = 0x34

# Deliberately scrambled wiring so a mapping bug cannot pass by luck.
CFG = {
    "i2c_bus": 7,
    "address": ADDR,
    "motor_type": MOTOR_TYPE_JGB37_520,
    "encoder_polarity": 0,
    "channels": {"front_left": 2, "front_right": 0, "rear_left": 3, "rear_right": 1},
    "signs": {"front_left": 1, "front_right": -1, "rear_left": 1, "rear_right": -1},
    "encoder_signs": {"front_left": 1, "front_right": -1, "rear_left": -1, "rear_right": 1},
    "counts_per_rev": COUNTS_PER_REV,
    "counts_per_radps": COUNTS_PER_RADPS,
    "max_speed_counts": 100,
    "max_wheel_radps": 14.0,
    "wheel_radius_m": 0.044,
    "speed_ema": 0.0,
}


class SimulatedBoard:
    """smbus2-compatible fake with an encoder physics model."""

    def __init__(self, battery_mv: int = 11780):
        self.regs: dict[int, list[int]] = {}
        self.regs[REG_BATTERY] = [battery_mv & 0xFF, (battery_mv >> 8) & 0xFF]
        self.regs[REG_MOTOR_TYPE] = [0]
        self.regs[REG_ENCODER_POLARITY] = [0]
        self.regs[REG_SPEED] = [0, 0, 0, 0]
        self.regs[REG_PWM] = [0, 0, 0, 0]
        self.counts = [0, 0, 0, 0]
        self.writes: list[tuple[int, list[int]]] = []
        self.bad_address_calls = 0

    # -- smbus2 interface ---------------------------------------------------

    def write_i2c_block_data(self, addr, reg, data):
        if addr != ADDR:
            self.bad_address_calls += 1
        self.regs[reg] = list(data)
        self.writes.append((reg, list(data)))

    def read_i2c_block_data(self, addr, reg, length):
        if addr != ADDR:
            self.bad_address_calls += 1
        if reg == REG_ENCODER:
            out = []
            for c in self.counts:
                u = c % INT32_SPAN
                out += [u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF, (u >> 24) & 0xFF]
            return out[:length]
        return list(self.regs.get(reg, [0] * length))[:length]

    # -- physics ------------------------------------------------------------

    def signed_speeds(self) -> list[int]:
        return [b - 256 if b > 127 else b for b in self.regs[REG_SPEED]]

    def advance(self, dt: float):
        """Spin the wheels for dt seconds at the commanded speed."""
        speeds = self.signed_speeds()
        for name in WHEEL_KEYS:
            ch = CFG["channels"][name]
            # board units -> physical forward rad/s for this wheel
            forward_radps = (speeds[ch] / COUNTS_PER_RADPS) * CFG["signs"][name]
            d = forward_radps / (2.0 * math.pi) * COUNTS_PER_REV * dt
            self.counts[ch] += int(round(d * CFG["encoder_signs"][name]))


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def tick(self, dt):
        self.t += dt


def approx(a, b, tol):
    return abs(a - b) <= tol


def main() -> int:
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    # -- 1. byte encoding ---------------------------------------------------
    ok = (_to_int8(0) == 0 and _to_int8(127) == 127 and _to_int8(-1) == 0xFF
          and _to_int8(-128) == 0x80 and _to_int8(200) == 127 and _to_int8(-200) == 0x80)
    rt = all(_from_int32_le([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF]) == v
             for v in (0, 1, -1, 2 ** 31 - 1, -2 ** 31, 123456789, -987654321))
    check("int8 encode clamps and wraps; int32 LE decode round-trips", ok and rt)

    # -- 2. battery, type, polarity ----------------------------------------
    sim = SimulatedBoard(battery_mv=11780)
    board = HiwonderEMM(sim, ADDR)
    mv = board.read_battery_mv()
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(1)
    check("battery / motor type / polarity registers",
          mv == 11780 and board.get_motor_type() == 3 and board.get_encoder_polarity() == 1,
          f"battery {mv} mV = {board.read_battery_v():.2f} V, "
          f"type {board.get_motor_type()}, polarity {board.get_encoder_polarity()}")

    # -- 3. channel mapping and command signs -------------------------------
    sim = SimulatedBoard()
    clock = FakeClock()
    br = MotorBridge(HiwonderEMM(sim, ADDR), CFG, clock=clock)
    br.configure_board()
    out = br.set_wheel_speeds(10.0, 5.0)
    # expected: fl(ch2)=+10*3.15*+1=+32, rl(ch3)=+32,
    #           fr(ch0)=+5*3.15*-1=-16, rr(ch1)=-16
    want = [0, 0, 0, 0]
    want[2] = round(10.0 * COUNTS_PER_RADPS) * 1
    want[3] = round(10.0 * COUNTS_PER_RADPS) * 1
    want[0] = round(5.0 * COUNTS_PER_RADPS) * -1
    want[1] = round(5.0 * COUNTS_PER_RADPS) * -1
    check("scrambled channel map and per-wheel signs applied correctly",
          out == want, f"commanded {out}, expected {want}")

    # -- 4. saturation clamp -------------------------------------------------
    # Both sides driven forward hard. Left wheels have sign +1 so they clamp to
    # +100; right wheels have sign -1 so the same forward request clamps to
    # -100. Clamping must therefore be applied AFTER the sign, per channel.
    out = br.set_wheel_speeds(100.0, 100.0)
    ok = (out[2] == 100 and out[3] == 100 and out[0] == -100 and out[1] == -100
          and br.saturated)
    check("saturation clamps to max_speed_counts in both directions and flags it",
          ok, f"commanded {out}, saturated={br.saturated}")
    br.set_wheel_speeds(0.0, 0.0)
    check("saturation flag clears on a normal command", not br.saturated)

    # -- 5. encoder differentiation recovers the true wheel speeds ----------
    sim = SimulatedBoard()
    clock = FakeClock()
    br = MotorBridge(HiwonderEMM(sim, ADDR), CFG, clock=clock)
    br.configure_board()
    target_l, target_r = 8.0, -3.0
    br.set_wheel_speeds(target_l, target_r)
    br.read_wheel_speeds()            # establishes the baseline
    worst = 0.0
    for _ in range(50):
        sim.advance(0.02)
        clock.tick(0.02)
        jl, jr = br.read_wheel_speeds()
        worst = max(worst, abs(jl - target_l), abs(jr - target_r))
    # quantization floor: 1 count over 20 ms at 1980 counts/rev
    q = (1.0 / COUNTS_PER_REV) * 2.0 * math.pi / 0.02
    # commanded counts are integers, so the achieved speed differs from the
    # request by up to half a count of resolution
    cmd_q = 0.5 / COUNTS_PER_RADPS
    check("read_wheel_speeds recovers commanded speeds through scrambled wiring",
          worst <= q + cmd_q + 1e-6,
          f"worst error {worst:.4f} rad/s vs allowance {q + cmd_q:.4f} "
          f"(encoder quantization {q:.4f} + command rounding {cmd_q:.4f})")

    # -- 6. sign correctness, not just magnitude ----------------------------
    br.set_wheel_speeds(-6.0, 6.0)
    br.reset_odometry()
    br.read_wheel_speeds()
    for _ in range(10):
        sim.advance(0.02)
        clock.tick(0.02)
    jl, jr = br.read_wheel_speeds()
    check("reversing one side flips the reported sign, not the other",
          jl < -5.0 and jr > 5.0, f"jl={jl:.3f} (want ~-6), jr={jr:.3f} (want ~+6)")

    # -- 7. int32 wraparound -------------------------------------------------
    sim = SimulatedBoard()
    clock = FakeClock()
    br = MotorBridge(HiwonderEMM(sim, ADDR), CFG, clock=clock)
    # Park every channel just inside the int32 limit on the side it is about
    # to cross, then advance all four wheels 120 counts FORWARD. Channels with
    # encoder_sign +1 wrap off the positive end, those with -1 off the
    # negative end, so both wrap directions are exercised and the two wheels
    # of each side agree instead of cancelling.
    base = {}
    for name in WHEEL_KEYS:
        ch = CFG["channels"][name]
        base[ch] = (2 ** 31 - 50) if CFG["encoder_signs"][name] > 0 else (-2 ** 31 + 50)
        sim.counts[ch] = base[ch]
    br.read_wheel_speeds()
    for name in WHEEL_KEYS:
        ch = CFG["channels"][name]
        sim.counts[ch] = base[ch] + 120 * CFG["encoder_signs"][name]
    clock.tick(0.02)
    jl, jr = br.read_wheel_speeds()
    expected = 120 / COUNTS_PER_REV * 2 * math.pi / 0.02
    ok = approx(jl, expected, 1e-6) and approx(jr, expected, 1e-6)
    check("int32 encoder wraparound (both directions) does not produce a spike",
          ok, f"jl={jl:.4f}, jr={jr:.4f}, expected {expected:.4f} for both")

    # -- 8. first read has no baseline and must be quiet --------------------
    sim = SimulatedBoard()
    br = MotorBridge(HiwonderEMM(sim, ADDR), CFG, clock=FakeClock())
    sim.counts = [999999, -50000, 12345, -1]
    jl, jr = br.read_wheel_speeds()
    check("first read after construction returns 0, not a garbage spike",
          jl == 0.0 and jr == 0.0, f"jl={jl}, jr={jr}")

    # -- 9. stop() zeroes both actuation registers --------------------------
    sim = SimulatedBoard()
    br = MotorBridge(HiwonderEMM(sim, ADDR), CFG, clock=FakeClock())
    br.set_wheel_speeds(9.0, 9.0)
    br.stop()
    check("stop() zeroes speed and PWM registers",
          sim.regs[REG_SPEED] == [0, 0, 0, 0] and sim.regs[REG_PWM] == [0, 0, 0, 0])

    # -- 10. context manager stops on exit, including on exception ----------
    sim = SimulatedBoard()
    br = MotorBridge(HiwonderEMM(sim, ADDR), CFG, clock=FakeClock())
    try:
        with br:
            br.set_wheel_speeds(12.0, 12.0)
            raise RuntimeError("simulated control loop crash")
    except RuntimeError:
        pass
    check("context manager stops the motors even when the loop raises",
          sim.regs[REG_SPEED] == [0, 0, 0, 0])

    # -- 11. config validation ----------------------------------------------
    bad = dict(CFG, counts_per_rev=0.0)
    try:
        MotorBridge(HiwonderEMM(SimulatedBoard(), ADDR), bad)
        ok = False
        msg = "uncalibrated config accepted"
    except ValueError as e:
        ok = True
        msg = str(e).split(".")[0]
    check("uncalibrated config is rejected at construction", ok, msg)

    bad = dict(CFG, channels={"front_left": 0, "front_right": 0, "rear_left": 1, "rear_right": 2})
    try:
        MotorBridge(HiwonderEMM(SimulatedBoard(), ADDR), bad)
        ok = False
        msg = "duplicate channel accepted"
    except ValueError as e:
        ok = True
        msg = str(e).split(",")[0]
    check("duplicate channel assignment is rejected", ok, msg)

    # -- 12. every transaction used the configured address ------------------
    check("all I2C transactions used address 0x34", sim.bad_address_calls == 0)

    # -- 13. stop() must be CONFIRMED, not merely written -------------------
    # CLAUDE.md 16.4. Measured 2026-08-22 at 11.35 V: the board ignored a
    # zero-speed block write outright, and separately applied only its first
    # byte. During driving that self-heals (the loop rewrites every 20 ms); at
    # SHUTDOWN there is no next write and the board holds its last command
    # with no timeout, so the tank drives away with nothing left to correct it.
    class FlakyBoard:
        """Obeys 1 write in `every`; wheels decay once actually commanded 0."""

        def __init__(self, every=1, never=False, throws=False):
            self.every, self.never, self.throws = every, never, throws
            self.n = self.writes = 0
            self.cmd, self.speed = 40.0, 8.0

        def stop(self):
            self.writes += 1
            self.n += 1
            if self.throws:
                raise OSError("i2c bus error")
            if not self.never and self.n % self.every == 0:
                self.cmd = 0.0

        def read_encoders(self):
            return [0, 0, 0, 0]

        def tick(self):
            """One poll interval of real coast: tau 0.195 s, poll 0.05 s."""
            if self.cmd == 0.0:
                self.speed *= math.exp(-0.05 / 0.195)

        def set_speed(self, v):
            pass

        def set_pwm(self, v):
            pass

    def bridge_for(board):
        b = MotorBridge(board, dict(CFG))

        def rws():
            board.tick()
            return (board.speed, board.speed)

        b.read_wheel_speeds = rws
        return b

    bd = FlakyBoard(every=1)
    check("a board that obeys the first write confirms immediately",
          bridge_for(bd).stop() is True)

    bd = FlakyBoard(every=3)
    ok = bridge_for(bd).stop()
    check("a board ignoring 2 of every 3 writes is still stopped, because "
          "stop() REPEATS", ok and bd.writes >= 3, f"{bd.writes} writes")

    bd = FlakyBoard(never=True)
    br = bridge_for(bd)
    t0 = time.monotonic()
    ok = br.stop(deadline_s=0.4)
    t1 = time.monotonic()
    check("a board that NEVER obeys returns False rather than claiming success",
          ok is False and br.stop_confirmed is False)
    check("and it gives up on the deadline instead of hanging a shutdown path",
          (t1 - t0) < 1.0, f"returned in {t1 - t0:.2f} s")

    # The deadline must outlast a REAL coast or every clean shutdown screams.
    bd = FlakyBoard(every=1)
    t0 = time.monotonic()
    ok = bridge_for(bd).stop()
    t1 = time.monotonic()
    dwell = 0.195 * math.log(8.0 / MotorBridge.STOP_CONFIRM_RADPS)
    check("an obedient board is confirmed even though the coast takes ~0.55 s",
          ok is True and (t1 - t0) > 0.3,
          f"confirmed in {t1 - t0:.2f} s; a real coast to "
          f"{MotorBridge.STOP_CONFIRM_RADPS} rad/s needs {dwell:.2f} s")

    bd = FlakyBoard(throws=True)
    try:
        bridge_for(bd).stop(deadline_s=0.3)
        threw = False
    except Exception:                                      # noqa: BLE001
        threw = True
    check("a throwing board does not propagate out of stop()", not threw,
          "stop() runs in shutdown paths; raising there is worse than failing")

    bd = FlakyBoard(every=1)
    bridge_for(bd).stop(confirm=False)
    check("confirm=False still writes", bd.writes >= 1)

    # -- 14. speed writes are VERIFIED and retried ---------------------------
    # set_speed is one 4-byte block [right, left, 0, 0] on this channel map.
    # A write that loses contact after byte 0 commands the RIGHT track and
    # leaves the LEFT holding zero - observed on hardware 2026-08-22 as "the
    # right track always starts first and the left barely moves".
    class TruncBoard:
        """Applies only byte 0 on the first `n_trunc` writes, then all of it."""

        def __init__(self, n_trunc=0, n_drop=0, echo=True):
            self.applied = [0, 0, 0, 0]
            self.n_trunc, self.n_drop, self.echo = n_trunc, n_drop, echo
            self.writes = 0

        def set_speed(self, v):
            self.writes += 1
            if self.n_drop > 0:
                self.n_drop -= 1
                return                                  # whole block lost
            if self.n_trunc > 0:
                self.n_trunc -= 1
                self.applied[0] = _to_int8(v[0])        # byte 0 only
                return
            self.applied = [_to_int8(x) for x in v]

        def read_speed(self):
            if not self.echo:
                raise OSError("register not readable")
            return list(self.applied)

        def set_pwm(self, v):
            pass

        def stop(self):
            self.set_speed([0, 0, 0, 0])

        def read_encoders(self):
            return [0, 0, 0, 0]

    # THE REAL ROBOT'S 2-MOTOR MAP, not the 4-wheel CFG above: this failure is
    # specific to it. tank_hw_config.json has right=ch0 and left=ch1, so the
    # block is [right, left, 0, 0] and byte 0 is the RIGHT track.
    CFG2 = dict(CFG)
    CFG2["channels"] = {"left": 1, "right": 0}
    CFG2["signs"] = {"left": 1, "right": 1}
    CFG2["encoder_signs"] = {"left": 1, "right": 1}
    ch_l, ch_r = CFG2["channels"]["left"], CFG2["channels"]["right"]
    check("byte 0 of the speed block is the RIGHT track (why truncation "
          "favours it)", ch_r == 0 and ch_l == 1)

    bd = TruncBoard(n_trunc=0)
    br = MotorBridge(bd, dict(CFG2))
    out = br.set_wheel_speeds(3.0, 3.0)
    check("a clean board takes the block first time",
          bd.applied == [_to_int8(x) for x in out] and br.write_retries == 0)

    bd = TruncBoard(n_trunc=2)
    br = MotorBridge(bd, dict(CFG2))
    out = br.set_wheel_speeds(3.0, 3.0)
    check("a TRUNCATED write is detected and retried until both tracks land",
          bd.applied[ch_l] == _to_int8(out[ch_l])
          and bd.applied[ch_r] == _to_int8(out[ch_r]),
          f"{bd.writes} writes, {br.write_truncated} truncations seen")
    check("and the truncation is counted for the drive log",
          br.write_truncated == 2 and br.write_failures == 0)

    bd = TruncBoard(n_drop=3)
    br = MotorBridge(bd, dict(CFG2))
    out = br.set_wheel_speeds(3.0, 3.0)
    check("a dropped block is also retried through",
          bd.applied[ch_l] == _to_int8(out[ch_l]) and br.write_failures == 0)

    bd = TruncBoard(n_trunc=99)
    br = MotorBridge(bd, dict(CFG2))
    br.set_wheel_speeds(3.0, 3.0)
    check("a permanently truncating board gives up after WRITE_ATTEMPTS "
          "rather than stalling the control loop",
          bd.writes == MotorBridge.WRITE_ATTEMPTS and br.write_failures == 1,
          f"{bd.writes} writes then gave up")

    bd = TruncBoard(n_trunc=99, echo=False)
    br = MotorBridge(bd, dict(CFG2))
    br.set_wheel_speeds(3.0, 3.0)
    br.set_wheel_speeds(3.0, 3.0)
    check("a board that cannot echo 0x33 stops being polled, no loop cost",
          br.verify_writes is False and bd.writes <= MotorBridge.WRITE_ATTEMPTS + 1,
          "degrades to write-and-carry-on")

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
