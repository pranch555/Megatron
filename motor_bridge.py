"""Hiwonder 4-Channel Encoder Motor Driver bridge for the tank.

Two layers:

  HiwonderEMM  - register-level I2C access to the board. Knows nothing about
                 the tank: channels are 0..3 in board order.
  MotorBridge  - the robot-level view. Converts the policy's (wl, wr) in rad/s
                 into per-channel board units and back, using the measured
                 values in tank_hw_config.json produced by calibrate_2motor.py.

Board facts (from the handoff / PX4 hiwonder_emm driver register map):
  I2C address 0x34, bus speed 400 kHz.
  0x00  battery millivolts, uint16 little endian
  0x14  motor type          uint8   0 none / 1 TT / 2 N20 / 3 JGB37-520
  0x15  encoder polarity    uint8
  0x1F  open-loop PWM       4 x int8
  0x33  closed-loop speed   4 x int8
  0x3C  encoder totals      4 x int32 little endian

The board runs its own closed-loop speed control on register 0x33, which is
why the frozen Task A driver's velocity-target assumption transfers to
hardware at all. Register 0x1F (raw PWM) is open loop and is used ONLY by the
calibration script; the control loop must never touch it.

UNIT CAUTION: the board's 0x33 speed unit is believed to be encoder pulses per
10 ms, but nothing here depends on that. MotorBridge uses `counts_per_radps`,
a single measured linear scale from calibrate_2motor.py step 4, so any linear
unit works. If the board turns out to be non-linear near the top of its range,
calibration step 5 will show it as a bent curve.

The bus object is injected, so the whole file is testable off-hardware against
a simulated board (see tests/test_motor_bridge.py).
"""

from __future__ import annotations

import collections
import json
import math
import time
from typing import Sequence

# ---------------------------------------------------------------------------
# Register-level board access
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# THE PACK, AND WHY EVERY THRESHOLD HERE IS DERIVED
# ---------------------------------------------------------------------------
# 2026-09-03: the tank runs a 4S LiPo, 6200 mAh, 14.8 V nominal. It replaced a
# 3S pack, and every voltage guard in this repo was a 3S LOW guard sized for
# that pack and left behind. On 4S the worst of them, 10.00 V in
# motor_symmetry_test.py, is 2.50 V PER CELL - deep over-discharge that
# permanently damages the pack - and the code called it fine.
#
# So the thresholds are DERIVED from BATTERY_CELLS and standard per-cell LiPo
# figures. Changing the pack is one edit, here, and every caller follows. That
# is CLAUDE.md 12.2's rule: a constant a human types in four places will be
# wrong in at least one of them.
# 2026-09-09: the pack fitted is a 3S again, confirmed against the board's own
# reading. It matters because the guard is NOT symmetric about a wrong answer:
# at 12.55 V a 4S config reports 3.14 V per cell and screams CHARGE IT NOW,
# while the same voltage on the 3S actually fitted is 4.18 V per cell, i.e.
# full. One of those refuses to let a healthy tank drive and the other lets a
# damaged pack keep driving, so the cell count is the thing to be sure of
# rather than the thresholds.
BATTERY_CELLS = 3

CELL_FULL_V = 4.20          # fully charged, resting
CELL_NOMINAL_V = 3.70
CELL_LOW_V = 3.50           # land the drive
CELL_CRITICAL_V = 3.30      # refuse to start; under 3.0 is permanent damage

BATTERY_FULL_V = BATTERY_CELLS * CELL_FULL_V           # 12.60 on 3S
BATTERY_NOMINAL_V = BATTERY_CELLS * CELL_NOMINAL_V     # 11.10 on 3S
BATTERY_LOW_V = BATTERY_CELLS * CELL_LOW_V             # 10.50 on 3S
BATTERY_CRITICAL_V = BATTERY_CELLS * CELL_CRITICAL_V   # 9.90 on 3S

# THE HIGH GUARD, WHICH DID NOT EXIST AT ALL BEFORE 2026-09-03.
# A full 4S pack rests at 16.8 V and TANK_SPEC.md rates these motors
# (JGB37-3865-520) at 12 V, so a full pack is 140% of rated. The Hiwonder
# board's own input rating is NOT recorded anywhere in this repo and has to be
# read off the hardware.
#
# Until it is, this WARNS and does not refuse. A correctly charged pack must
# not trip it, because CLAUDE.md 16.12 measured the cost of the other choice:
# "a safety check that false-alarms is worse than no check, because people
# learn to ignore it". 17.00 V sits above any healthy 4S resting voltage and
# below anything a 5S pack would ever read, so what it actually catches is the
# wrong pack being fitted.
# IT HAS TO DERIVE, and on 3S that stops being a detail. The typed 17.00 was
# chosen for a 4S pack: above a healthy 16.8 V rest, below anything 5S. Left
# typed on a 3S config it can NEVER fire - a full 4S pack rests at 16.8 V,
# under the 17.00 - so the one case the guard exists for, THE WRONG PACK
# FITTED, would be exactly the case it misses. And that case is the expensive
# one: TANK_SPEC.md rates these motors at 12 V, so a full 4S is 140% of rated.
#
# The margin is the same 0.20 V the typed value used (16.80 -> 17.00), kept so
# the reasoning behind it survives the pack change rather than being re-chosen.
#
# WHAT IT STILL CANNOT CATCH, said plainly: a FLAT 4S pack reads about 12.5 V,
# under this threshold, and looks like a healthy 3S. The high guard catches a
# charged wrong pack, not a discharged one. Count the balance leads if it
# matters - 3S has 4 wires, 4S has 5.
BATTERY_HIGH_MARGIN_V = 0.20
BATTERY_HIGH_V = BATTERY_FULL_V + BATTERY_HIGH_MARGIN_V    # 12.80 on 3S


def battery_state(volts):
    """(state, message) for a pack voltage. state is one of
    "ok" / "low" / "critical" / "high". Never raises, and returns
    ("unknown", ...) for a missing reading rather than guessing, because a
    confident zero here reads as a flat battery."""
    try:
        v = float(volts)
    except (TypeError, ValueError):
        return "unknown", "battery voltage unavailable"
    if v <= 0.0:
        return "unknown", "battery voltage unavailable"
    per_cell = v / BATTERY_CELLS
    if v >= BATTERY_HIGH_V:
        return "high", (f"{v:.2f} V is above a full {BATTERY_CELLS}S pack "
                        f"({BATTERY_FULL_V:.2f} V). Wrong pack fitted?")
    # NOTE THE ASYMMETRY, and it is deliberate. The LOW boundary is exclusive
    # (14.00 V reads ok) while the CRITICAL boundary is INCLUSIVE (13.20 V
    # reads critical). Sitting exactly on the low threshold costs nothing;
    # sitting exactly on the critical one is 3.30 V per cell, and the cost of
    # rounding that the wrong way is a destroyed pack. So it rounds toward
    # safety on the side where being wrong is expensive.
    if v <= BATTERY_CRITICAL_V:
        return "critical", (f"{v:.2f} V is {per_cell:.2f} V per cell. "
                            f"CHARGE IT NOW - under {CELL_CRITICAL_V:.2f} V "
                            f"per cell damages the pack.")
    if v < BATTERY_LOW_V:
        return "low", (f"{v:.2f} V is {per_cell:.2f} V per cell, low. Top "
                       f"speed scales with voltage, so measurements taken "
                       f"here will not match a charged pack.")
    return "ok", f"{v:.2f} V ({per_cell:.2f} V per cell)"


REG_BATTERY = 0x00
REG_MOTOR_TYPE = 0x14
REG_ENCODER_POLARITY = 0x15
REG_PWM = 0x1F
REG_SPEED = 0x33
REG_ENCODER = 0x3C

MOTOR_TYPE_NONE = 0
MOTOR_TYPE_TT = 1
MOTOR_TYPE_N20 = 2
MOTOR_TYPE_JGB37_520 = 3
MOTOR_TYPE_NAMES = {0: "none", 1: "TT", 2: "N20", 3: "JGB37-520"}

DEFAULT_ADDRESS = 0x34
DEFAULT_BUS = 7
INT32_SPAN = 1 << 32


def open_smbus(bus_number: int):
    """Open a real I2C bus. Imported lazily so this module loads on Windows."""
    try:
        from smbus2 import SMBus
    except ImportError as e:  # pragma: no cover - hardware path
        raise ImportError(
            "smbus2 is required to talk to the motor board. On the Orin Nano:\n"
            "    sudo apt install -y python3-smbus i2c-tools\n"
            "    pip3 install smbus2"
        ) from e
    return SMBus(bus_number)


def _to_int8(value: int) -> int:
    """Two's complement byte for a signed value, clamped to the int8 range."""
    v = int(max(-128, min(127, value)))
    return v & 0xFF


def _from_int32_le(b: Sequence[int]) -> int:
    u = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
    return u - INT32_SPAN if u >= (1 << 31) else u


class HiwonderEMM:
    """Register-level driver for the Hiwonder 4-channel encoder motor board."""

    def __init__(self, bus, address: int = DEFAULT_ADDRESS):
        self.bus = bus
        self.address = address

    # -- raw helpers --------------------------------------------------------

    def _write(self, reg: int, data: Sequence[int]) -> None:
        self.bus.write_i2c_block_data(self.address, reg, list(data))

    def _read(self, reg: int, length: int) -> list[int]:
        return list(self.bus.read_i2c_block_data(self.address, reg, length))

    # -- board state --------------------------------------------------------

    def read_battery_mv(self) -> int:
        b = self._read(REG_BATTERY, 2)
        return b[0] | (b[1] << 8)

    def read_battery_v(self) -> float:
        return self.read_battery_mv() / 1000.0

    def set_motor_type(self, motor_type: int) -> None:
        if motor_type not in MOTOR_TYPE_NAMES:
            raise ValueError(f"motor type must be one of {sorted(MOTOR_TYPE_NAMES)}")
        self._write(REG_MOTOR_TYPE, [motor_type & 0xFF])

    def get_motor_type(self) -> int:
        return self._read(REG_MOTOR_TYPE, 1)[0]

    def set_encoder_polarity(self, polarity: int) -> None:
        self._write(REG_ENCODER_POLARITY, [polarity & 0xFF])

    def get_encoder_polarity(self) -> int:
        return self._read(REG_ENCODER_POLARITY, 1)[0]

    # -- actuation ----------------------------------------------------------

    def set_speed(self, speeds: Sequence[int]) -> None:
        """Closed-loop speed for all 4 channels, board units, int8 range."""
        if len(speeds) != 4:
            raise ValueError("set_speed expects exactly 4 channel values")
        self._write(REG_SPEED, [_to_int8(s) for s in speeds])

    def read_speed(self) -> list[int]:
        """Read register 0x33 back as four signed values.

        The board echoes the last speed command it actually APPLIED, which is
        what makes a truncated block write detectable: a write that lost
        contact after byte 0 reads back with byte 0 changed and the rest
        stale. Confirmed supported on this board 2026-08-22.
        """
        return [b - 256 if b > 127 else b for b in self._read(REG_SPEED, 4)]

    def set_pwm(self, pwms: Sequence[int]) -> None:
        """OPEN LOOP duty for all 4 channels. Calibration only, never the loop."""
        if len(pwms) != 4:
            raise ValueError("set_pwm expects exactly 4 channel values")
        self._write(REG_PWM, [_to_int8(p) for p in pwms])

    def stop(self) -> None:
        """Zero both actuation registers. Safe to call repeatedly."""
        self.set_speed([0, 0, 0, 0])
        self.set_pwm([0, 0, 0, 0])

    # -- sensing ------------------------------------------------------------

    def read_encoders(self) -> list[int]:
        """Cumulative encoder counts for all 4 channels, signed 32-bit."""
        b = self._read(REG_ENCODER, 16)
        return [_from_int32_le(b[i * 4:i * 4 + 4]) for i in range(4)]


# ---------------------------------------------------------------------------
# Robot-level bridge
# ---------------------------------------------------------------------------

# THIS ROBOT USES THE 2-KEY SCHEMA BELOW. The four-key layout is retained only
# so a genuine 4-motor chassis still works; tank_hw_config.json here contains
# {"left": 1, "right": 0} and MotorBridge picks the layout from those keys.
WHEEL_KEYS = ("front_left", "front_right", "rear_left", "rear_right")
LEFT_KEYS = ("front_left", "rear_left")
RIGHT_KEYS = ("front_right", "rear_right")

# 2-motor differential chassis: one driven wheel per side, the rest idlers
# coupled by the track. The board then has two unused channels, commanded 0.
WHEEL_KEYS_2 = ("left", "right")
LEFT_KEYS_2 = ("left",)
RIGHT_KEYS_2 = ("right",)

DEFAULT_CONFIG = {
    "i2c_bus": DEFAULT_BUS,
    "address": DEFAULT_ADDRESS,
    "motor_type": MOTOR_TYPE_JGB37_520,
    "encoder_polarity": 0,
    # wheel name -> board channel index 0..3
    "channels": {"front_left": 0, "front_right": 1, "rear_left": 2, "rear_right": 3},
    # per wheel: +1 if a positive board command drives that wheel forward
    "signs": {"front_left": 1, "front_right": 1, "rear_left": 1, "rear_right": 1},
    # per wheel: +1 if encoder counts increase when the wheel drives forward
    "encoder_signs": {"front_left": 1, "front_right": 1, "rear_left": 1, "rear_right": 1},
    "counts_per_rev": 0.0,        # encoder counts per ONE full wheel revolution
    "counts_per_radps": 0.0,      # board speed units per rad/s (measured, linear)
    "max_speed_counts": 100,      # board units, safety cap below the int8 limit
    "max_wheel_radps": 0.0,       # measured top speed, informational
    "wheel_radius_m": 0.044,
    "speed_ema": 0.0,             # 0 = raw differentiation (matches sim)
}

CONFIG_PATH = "tank_hw_config.json"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    return merged


def save_config(cfg: dict, path: str = CONFIG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")


class MotorBridge:
    """rad/s in, rad/s out. The only object the control loop should touch.

    set_wheel_speeds(wl, wr) takes the TankPolicy output directly.
    read_wheel_speeds() returns (jl, jr), the mean measured left/right wheel
    angular velocity that TankPolicy.step() needs back as input.
    """

    def __init__(self, board: HiwonderEMM, cfg: dict, clock=time.monotonic):
        self.board = board
        self.cfg = cfg
        self._clock = clock

        cpr = float(cfg.get("counts_per_rev", 0.0))
        cprs = float(cfg.get("counts_per_radps", 0.0))
        if cpr <= 0.0:
            raise ValueError(
                "counts_per_rev is not set in tank_hw_config.json. "
                "Run calibrate_2motor.py (step 3) before driving."
            )
        if cprs <= 0.0:
            raise ValueError(
                "counts_per_radps is not set in tank_hw_config.json. "
                "Run calibrate_2motor.py (step 4) before driving."
            )
        self.counts_per_rev = cpr
        self.counts_per_radps = cprs
        self.stop_confirmed = None      # set by stop(): True/False, None = never called
        # I2C write health, for the drive log. See _write_speed_verified.
        self.verify_writes = True       # cleared if the board cannot echo 0x33
        self.write_retries = 0          # writes that needed a second go
        self.write_truncated = 0        # byte 0 landed, the rest did not
        self.write_failures = 0         # still wrong after WRITE_ATTEMPTS
        self.write_errors = 0           # the bus raised
        self.max_counts = int(cfg.get("max_speed_counts", 100))
        self.ema = float(cfg.get("speed_ema", 0.0))
        # windowed encoder differentiation, see read_wheel_speeds_windowed
        self._hist: "collections.deque" = collections.deque(maxlen=256)
        self._wjl = 0.0
        self._wjr = 0.0
        self.speed_window_ok = False

        # The channels dict decides the chassis layout: four named wheels for a
        # 4-motor chassis, or plain left/right for a 2-motor differential one.
        keys = set(cfg["channels"])
        if keys == set(WHEEL_KEYS):
            self.wheel_keys, self.left_keys, self.right_keys = (
                WHEEL_KEYS, LEFT_KEYS, RIGHT_KEYS)
        elif keys == set(WHEEL_KEYS_2):
            self.wheel_keys, self.left_keys, self.right_keys = (
                WHEEL_KEYS_2, LEFT_KEYS_2, RIGHT_KEYS_2)
        else:
            raise ValueError(
                f"channels keys must be {sorted(WHEEL_KEYS)} for a 4-motor "
                f"chassis or {sorted(WHEEL_KEYS_2)} for a 2-motor differential "
                f"chassis, got {sorted(keys)}"
            )

        self.channels = {k: int(cfg["channels"][k]) for k in self.wheel_keys}
        self.signs = {k: int(cfg["signs"][k]) for k in self.wheel_keys}
        self.enc_signs = {k: int(cfg.get("encoder_signs", {}).get(k, 1))
                          for k in self.wheel_keys}

        chans = sorted(self.channels.values())
        if len(set(chans)) != len(chans) or not all(0 <= c <= 3 for c in chans):
            raise ValueError(
                f"channels must be distinct board indices in 0..3, got "
                f"{self.channels}"
            )

        self._last_counts: list[int] | None = None
        self._last_t: float | None = None
        self._jl = 0.0
        self._jr = 0.0
        self.last_counts_cmd = [0, 0, 0, 0]
        self.saturated = False

    # -- setup --------------------------------------------------------------

    def configure_board(self) -> None:
        """Push motor type and encoder polarity. Call once at startup."""
        self.board.set_motor_type(int(self.cfg["motor_type"]))
        self.board.set_encoder_polarity(int(self.cfg["encoder_polarity"]))
        self.board.stop()

    # -- actuation ----------------------------------------------------------

    def radps_to_counts(self, radps: float) -> int:
        return int(round(radps * self.counts_per_radps))

    # WRITE THE WHOLE BLOCK, AND CHECK IT ARRIVED.
    #
    # set_speed is ONE 4-byte block to register 0x33, laid out by the channel
    # map. On this robot that is [right, left, 0, 0] - so a write that loses
    # contact partway through applies byte 0 and drops the rest, commanding
    # the RIGHT track and leaving the LEFT holding whatever it had. Observed
    # on hardware 2026-08-22: a truncated write pivoted the tank ~170 deg
    # about its stationary left track, and on a real drive the right track
    # consistently started first while the left lagged or barely moved.
    #
    # Both wheels are inherently commanded together - it is one transaction,
    # there is no per-wheel ordering to fix. What was missing was any check
    # that the transaction LANDED. The board echoes the applied command back
    # from 0x33, so the write is now verified and retried until both bytes
    # read correct.
    #
    # Cost: at 400 kHz a 4-byte block is about 100 us and the readback
    # similar, against a 20 ms control period. Verifying every command is
    # roughly 1% of the budget. Attempts are bounded so a dead bus degrades
    # to "write and carry on" rather than stalling the control loop.
    WRITE_ATTEMPTS = 4

    def _write_speed_verified(self, out: list[int]) -> bool:
        """Write the speed block and confirm the board applied all of it."""
        want = [_to_int8(v) for v in out]
        for attempt in range(self.WRITE_ATTEMPTS):
            try:
                self.board.set_speed(out)
            except Exception:                          # noqa: BLE001
                self.write_errors += 1
                continue
            if not self.verify_writes:
                return True
            try:
                back = [_to_int8(v) for v in self.board.read_speed()]
            except Exception:                          # noqa: BLE001
                # Board cannot echo the register. Stop paying for a readback
                # that will never tell us anything, and say so once.
                self.verify_writes = False
                return True
            if back == want:
                if attempt:
                    self.write_retries += attempt
                return True
            # Which bytes made it? A partial block is the signature we care
            # about; anything else is a plain corrupt or ignored write.
            landed = [i for i in range(4) if back[i] == want[i]]
            if 0 in landed and len(landed) < 4:
                self.write_truncated += 1
        self.write_failures += 1
        return False

    def set_wheel_speeds(self, wl: float, wr: float) -> list[int]:
        """Command left and right wheel pairs in rad/s. Returns the board units."""
        per_wheel = {name: wl for name in self.left_keys}
        per_wheel.update({name: wr for name in self.right_keys})
        # Unused board channels stay at 0 for the whole command.
        out = [0, 0, 0, 0]
        sat = False
        for name, radps in per_wheel.items():
            counts = self.radps_to_counts(radps) * self.signs[name]
            if abs(counts) > self.max_counts:
                counts = self.max_counts if counts > 0 else -self.max_counts
                sat = True
            out[self.channels[name]] = counts
        self._write_speed_verified(out)
        self.last_counts_cmd = out
        self.saturated = sat
        return out

    # A stop that is WRITTEN is not a stop that ARRIVED.
    #
    # Measured 2026-08-22 at 11.35 V, with the bus to this process alone: the
    # board silently ignored a zero-speed block write outright (the tank drove
    # at full speed through a whole 2.5 s window) and, separately, applied only
    # the FIRST BYTE of a four-byte write, so one track ran and the tank
    # pivoted about 170 deg. smbus2 raised nothing either time - the board
    # ACKed and did not act. Three failures in six attempts.
    #
    # During driving this self-heals: the control loop rewrites every 20 ms, so
    # a lost write is corrected before anyone sees it. At SHUTDOWN there is no
    # next write, and the board's speed controller holds its last command with
    # no timeout and no deadman. A single dropped stop therefore leaves the
    # tank driving with every piece of software that could correct it already
    # exited. See CLAUDE.md 16.4.
    STOP_WRITES = 5             # back-to-back, to beat a dropped/partial block
    STOP_GAP_S = 0.02
    STOP_POLL_S = 0.05
    STOP_CONFIRM_RADPS = 0.5    # both wheels under this counts as stopped

    def stop(self, confirm: bool = True, deadline_s: float = 1.5) -> bool:
        """Command zero and CONFIRM the wheels actually stopped.

        Returns True if both wheels were seen below STOP_CONFIRM_RADPS (or
        were never turning). Writes repeatedly throughout, so a dropped or
        truncated block is overridden by a later one.

        THE DEADLINE MUST OUTLAST A REAL COAST, or this cries wolf on every
        clean shutdown. From WHEEL_MAX_RADPS 8.18 with the measured fall tau
        0.195 s, reaching 0.5 rad/s takes 0.195 * ln(8.18/0.5) = 0.55 s, so
        the 1.5 s default leaves nearly 3x margin. An earlier version polled
        only 5 x 20 ms = 100 ms and would have reported failure on a board
        that had obeyed perfectly.

        Never raises and never blocks past `deadline_s`: this runs in shutdown
        paths, where a stop that throws is worse than one that fails. A False
        return means software has done all it can and the caller should CUT
        POWER.

        confirm=False writes and returns immediately, for bench callers that
        are about to command something else anyway.
        """
        self.last_counts_cmd = [0, 0, 0, 0]
        t0 = self._clock()

        def _write():
            try:
                self.board.stop()               # speed 0 AND pwm 0
            except Exception:                   # noqa: BLE001 - keep trying
                pass

        for _ in range(self.STOP_WRITES):       # beat a dropped block first
            _write()
            time.sleep(self.STOP_GAP_S)
        if not confirm:
            self.stop_confirmed = True
            return True

        ok = False
        while self._clock() - t0 < deadline_s:
            try:
                jl, jr = self.read_wheel_speeds()
                if max(abs(jl), abs(jr)) < self.STOP_CONFIRM_RADPS:
                    ok = True
                    break
            except Exception:                   # noqa: BLE001
                pass
            _write()                            # keep asserting it while waiting
            time.sleep(self.STOP_POLL_S)
        self.stop_confirmed = ok
        return ok

    # -- sensing ------------------------------------------------------------

    # THE WINDOW, and why the per-tick read was rejected in 2026-08-19.
    #
    # `read_wheel_speeds` differences the cumulative counts over ONE control
    # tick. At 20 ms and 4 rad/s a wheel accrues 3.4 integer counts, and the
    # board batches its registers, so individual ticks read zero and then
    # burst. Measured over the 2026-08-21 drive logs: during a boot pivot
    # that demonstrably delivered 96% of its commanded rotation, 17.3% of
    # ticks read BOTH tracks as stopped. That is what "the encoders are
    # garbage" meant, and per tick it is true.
    #
    # Integrated over a window it is not true at all. The same logs, with a
    # +-150 ms window, give an encoder-derived yaw rate that tracks the
    # FAST-LIO chassis yaw at slope 0.79-1.01 with r >= 0.94 and only
    # 110-214 ms of lag - by a distance the best proprioception this robot
    # has. The batching averages out because over 150 ms every count the
    # board withheld has arrived.
    #
    # The price is a group delay of about half the window, which is why the
    # window is no longer than it has to be.
    SPEED_WINDOW_S = 0.15

    def read_wheel_speeds_windowed(self, window_s: float = SPEED_WINDOW_S
                                   ) -> tuple[float, float]:
        """(jl, jr) in rad/s, differenced over `window_s` rather than one
        tick. Returns (0.0, 0.0) until the history spans the window.

        `self.speed_window_ok` records whether the last call had a real
        window under it, so a caller can fall back rather than feed a
        confident zero to a policy - CLAUDE.md 11.3 defect 2 is what a
        confident zero does.
        """
        counts = self.board.read_encoders()
        now = self._clock()
        self._hist.append((now, tuple(counts)))
        while len(self._hist) > 2 and now - self._hist[1][0] >= window_s:
            self._hist.popleft()
        t0, c0 = self._hist[0]
        dt = now - t0
        if dt < window_s * 0.5:
            self.speed_window_ok = False
            return self._wjl, self._wjr
        radps = {}
        for name in self.wheel_keys:
            ch = self.channels[name]
            d = counts[ch] - c0[ch]
            if d > (1 << 31):
                d -= INT32_SPAN
            elif d < -(1 << 31):
                d += INT32_SPAN
            revs = (d * self.enc_signs[name]) / self.counts_per_rev
            radps[name] = revs * 2.0 * math.pi / dt
        self._wjl = sum(radps[n] for n in self.left_keys) / len(self.left_keys)
        self._wjr = sum(radps[n] for n in self.right_keys) / len(self.right_keys)
        self.speed_window_ok = True
        return self._wjl, self._wjr

    def read_wheel_speeds(self) -> tuple[float, float]:
        """(jl, jr) in rad/s, the mean of each side's two wheels.

        Differentiates the board's cumulative encoder counts. Handles int32
        wraparound. The first call after construction or reset_odometry() has
        no previous sample and returns the last known value (0.0 at startup).
        """
        counts = self.board.read_encoders()
        now = self._clock()
        if self._last_counts is None or self._last_t is None:
            self._last_counts, self._last_t = counts, now
            return self._jl, self._jr

        dt = now - self._last_t
        if dt <= 0.0:
            return self._jl, self._jr

        radps = {}
        for name in self.wheel_keys:
            ch = self.channels[name]
            d = counts[ch] - self._last_counts[ch]
            # int32 wraparound correction
            if d > (1 << 31):
                d -= INT32_SPAN
            elif d < -(1 << 31):
                d += INT32_SPAN
            revs = (d * self.enc_signs[name]) / self.counts_per_rev
            radps[name] = revs * 2.0 * math.pi / dt

        jl = sum(radps[n] for n in self.left_keys) / len(self.left_keys)
        jr = sum(radps[n] for n in self.right_keys) / len(self.right_keys)

        if self.ema > 0.0:
            a = self.ema
            jl = a * self._jl + (1.0 - a) * jl
            jr = a * self._jr + (1.0 - a) * jr

        self._jl, self._jr = jl, jr
        self._last_counts, self._last_t = counts, now
        return jl, jr

    def reset_odometry(self) -> None:
        """Drop the differentiation baseline. Call alongside TankPolicy.reset()."""
        self._last_counts = None
        self._last_t = None
        self._jl = 0.0
        self._jr = 0.0
        self._hist.clear()
        self._wjl = 0.0
        self._wjr = 0.0
        self.speed_window_ok = False

    # -- lifecycle ----------------------------------------------------------

    def __enter__(self) -> "MotorBridge":
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.stop()
        except Exception:  # noqa: BLE001 - never mask the original exception
            pass


def connect(config_path: str = CONFIG_PATH, bus=None) -> MotorBridge:
    """Convenience: load the config, open the bus, build a configured bridge."""
    cfg = load_config(config_path)
    if bus is None:
        bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    bridge = MotorBridge(board, cfg)
    bridge.configure_board()
    return bridge
