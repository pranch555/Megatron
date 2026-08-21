"""motor_calibrate driven end to end against a simulated board.

The simulated board has a KNOWN physical truth (channel map, command signs,
encoder signs, counts per revolution, speed scale). The calibration script is
answered by a scripted operator who reports what that truth would look like
from outside the robot. The test then asserts the written config recovers the
truth. That checks the whole procedure, not just its arithmetic.

Test 3 covers the case the handoff flags as unknown: motors with no encoders.

Run:  python C:/simTankJetson/tests/test_calibrate.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import motor_calibrate as mc  # noqa: E402
from motor_bridge import REG_ENCODER, REG_PWM, REG_SPEED  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{len(results)}] {name}")
    if detail:
        print(f"    {detail}")
    print(f"    {'PASS' if ok else 'FAIL'}")


# -- the physical truth the script must discover ----------------------------
TRUE_CHANNELS = {"front_left": 2, "front_right": 0, "rear_left": 3, "rear_right": 1}
TRUE_SIGNS = {"front_left": 1, "front_right": -1, "rear_left": 1, "rear_right": -1}
TRUE_ENC = {"front_left": 1, "front_right": -1, "rear_left": -1, "rear_right": 1}
TRUE_CPR = 1980.0
TRUE_CPRS = 3.15          # board units per rad/s
TRUE_PWM_TO_RADPS = 0.25  # open-loop: rad/s per unit of duty
CH_TO_WHEEL = {v: k for k, v in TRUE_CHANNELS.items()}


class CalibBoard:
    """Simulated board that turns PWM and speed commands into encoder counts."""

    def __init__(self, has_encoders=True, battery_mv=11900, saturate_at=None):
        self.regs = {
            0x00: [battery_mv & 0xFF, (battery_mv >> 8) & 0xFF],
            0x14: [0], 0x15: [0],
            REG_SPEED: [0, 0, 0, 0], REG_PWM: [0, 0, 0, 0],
        }
        self.counts = [0, 0, 0, 0]
        self.has_encoders = has_encoders
        self.saturate_at = saturate_at   # rad/s ceiling, or None for linear

    def write_i2c_block_data(self, addr, reg, data):
        self.regs[reg] = list(data)

    def read_i2c_block_data(self, addr, reg, length):
        if reg == REG_ENCODER:
            out = []
            for c in self.counts:
                u = int(c) % (1 << 32)
                out += [u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF, (u >> 24) & 0xFF]
            return out[:length]
        return list(self.regs.get(reg, [0] * length))[:length]

    # -- physics -------------------------------------------------------------

    def _signed(self, reg):
        return [b - 256 if b > 127 else b for b in self.regs[reg]]

    def advance(self, dt):
        if not self.has_encoders:
            return
        pwm = self._signed(REG_PWM)
        spd = self._signed(REG_SPEED)
        for ch in range(4):
            name = CH_TO_WHEEL[ch]
            if pwm[ch] != 0:
                forward = pwm[ch] * TRUE_PWM_TO_RADPS * TRUE_SIGNS[name]
            else:
                forward = (spd[ch] / TRUE_CPRS) * TRUE_SIGNS[name]
                if self.saturate_at is not None:
                    forward = max(-self.saturate_at, min(self.saturate_at, forward))
            d = forward / (2.0 * math.pi) * TRUE_CPR * dt * TRUE_ENC[name]
            self.counts[ch] += d

    def hand_turn(self, wheel: str, turns: float):
        """Operator rotates a wheel forward by hand."""
        if not self.has_encoders:
            return
        ch = TRUE_CHANNELS[wheel]
        self.counts[ch] += turns * TRUE_CPR * TRUE_ENC[wheel]


class FakeTiming:
    """Advances the board instead of waiting."""

    def __init__(self, board):
        self.board = board
        self.t = 0.0

    def sleep(self, dt):
        self.board.advance(dt)
        self.t += dt

    def monotonic(self):
        return self.t


class Operator:
    """Scripted answers, generated from the physical truth."""

    def __init__(self, board, hand_turns=5.0):
        self.board = board
        self.hand_turns = hand_turns
        self.queue = ["3", "0", ""]          # motor type, polarity, stand ready
        for ch in range(4):                  # step 3: which wheel moved
            self.queue.append(CH_TO_WHEEL[ch])
        for name in ("front_left", "front_right", "rear_left", "rear_right"):
            self.queue.append("f" if TRUE_SIGNS[name] > 0 else "b")
        self.queue += ["", str(hand_turns), "TURN", ""]   # step 5 then step 6
        self.log = []

    def __call__(self, prompt):
        if not self.queue:
            raise AssertionError(f"operator ran out of answers at: {prompt!r}")
        a = self.queue.pop(0)
        self.log.append((prompt.strip(), a))
        if a == "TURN":
            self.board.hand_turn("front_left", self.hand_turns)
            return ""
        return a


def run_calibration(board, operator, out_path):
    saved = mc.TIMING
    mc.TIMING = FakeTiming(board)
    try:
        return mc.run(bus=board, out_path=out_path, prompt_fn=operator)
    finally:
        mc.TIMING = saved


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="tankcal_")
    try:
        # -- 1. full run recovers the physical truth -----------------------
        board = CalibBoard()
        op = Operator(board)
        out = os.path.join(tmp, "tank_hw_config.json")
        cfg = run_calibration(board, op, out)

        ok_ch = cfg["channels"] == TRUE_CHANNELS
        ok_sg = cfg["signs"] == TRUE_SIGNS
        ok_en = cfg["encoder_signs"] == TRUE_ENC
        check("channel map, command signs and encoder signs are recovered exactly",
              ok_ch and ok_sg and ok_en,
              f"channels {cfg['channels']}\n    signs {cfg['signs']}\n"
              f"    encoder_signs {cfg['encoder_signs']}")

        err_cpr = abs(cfg["counts_per_rev"] - TRUE_CPR) / TRUE_CPR
        check("counts per revolution measured within 1%",
              err_cpr < 0.01,
              f"measured {cfg['counts_per_rev']:.1f}, true {TRUE_CPR:.1f} "
              f"({100*err_cpr:.3f}% error)")

        err_s = abs(cfg["counts_per_radps"] - TRUE_CPRS) / TRUE_CPRS
        check("speed scale measured within 2%",
              err_s < 0.02,
              f"measured {cfg['counts_per_radps']:.4f} board units per rad/s, "
              f"true {TRUE_CPRS:.4f} ({100*err_s:.3f}% error)")

        # -- 2. the config it writes actually drives MotorBridge -----------
        from motor_bridge import HiwonderEMM, MotorBridge, load_config
        loaded = load_config(out)
        b2 = CalibBoard()
        br = MotorBridge(HiwonderEMM(b2, loaded["address"]), loaded,
                         clock=lambda: br_clock[0])
        br_clock = [0.0]
        br.configure_board()
        br.set_wheel_speeds(6.0, -4.0)
        br.read_wheel_speeds()
        for _ in range(50):
            b2.advance(0.02)
            br_clock[0] += 0.02
        jl, jr = br.read_wheel_speeds()
        check("the written config round-trips through MotorBridge on real physics",
              abs(jl - 6.0) < 0.25 and abs(jr + 4.0) < 0.25,
              f"commanded (6.0, -4.0) rad/s, measured back ({jl:.3f}, {jr:.3f})")

        # -- 3. motors without encoders are refused ------------------------
        board = CalibBoard(has_encoders=False)
        op = Operator(board)
        try:
            run_calibration(board, op, os.path.join(tmp, "never.json"))
            ok, msg = False, "no error raised"
        except mc.Abort as e:
            msg = str(e).split("\n")[0]
            ok = "encoder" in str(e).lower()
        check("motors with no encoders abort with a clear explanation",
              ok, msg)
        check("no config file is written when calibration aborts",
              not os.path.exists(os.path.join(tmp, "never.json")))

        # -- 4. a saturating drivetrain is detected ------------------------
        board = CalibBoard(saturate_at=8.0)
        op = Operator(board)
        cfg2 = run_calibration(board, op, os.path.join(tmp, "sat.json"))
        check("a drivetrain that tops out reports its real ceiling",
              abs(cfg2["max_wheel_radps"] - 8.0) < 0.3,
              f"true ceiling 8.0 rad/s, measured {cfg2['max_wheel_radps']:.2f}; "
              f"the policy needs ~12.4 rad/s, so this config should trigger the "
              f"headroom warning")

        # -- 5. the written file is valid JSON with everything needed ------
        with open(out, encoding="utf-8") as f:
            raw = json.load(f)
        need = ("i2c_bus", "address", "motor_type", "encoder_polarity", "channels",
                "signs", "encoder_signs", "counts_per_rev", "counts_per_radps",
                "max_speed_counts", "max_wheel_radps", "wheel_radius_m")
        missing = [k for k in need if k not in raw]
        check("the config file contains every field MotorBridge needs",
              not missing, f"{len(raw)} keys written, missing {missing or 'none'}")

        # -- 6. motors are left stopped after a run ------------------------
        check("motors are stopped when calibration finishes",
              board.regs[REG_SPEED] == [0, 0, 0, 0]
              and board.regs[REG_PWM] == [0, 0, 0, 0])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
