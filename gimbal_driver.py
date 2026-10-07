"""gimbal_driver.py - the Waveshare pan-tilt over USB serial, with the write CHECKED.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_gimbal.py --port /dev/ttyUSB0

    # and in the camera node
    /mnt/ssd/tank_venv/bin/python pi_camera_node.py --bind tcp://*:5556 \
        --gimbal /dev/ttyUSB0

THE ONE RULE THIS FILE EXISTS FOR. CLAUDE.md 16.4 and 16.12c: the motor board
demonstrably DROPPED whole writes and TRUNCATED others, smbus2 raised nothing,
and for four months nothing checked that the transaction had LANDED. It cost
this project a fortnight of chasing the policy for a wiring fault. The fix that
worked was write, READ BACK, and retry until the read-back agrees, bounded, with
counters logged every step:

    "Note both wheels were ALWAYS commanded together ... What was missing was
     any check that the transaction LANDED. 'Send it to both at once' was
     already true; 'make sure both got it' was not."

The ST3215 servos on this gimbal REPORT THEIR POSITION, so there is no excuse
for a commanded angle standing in for a measured one, and REALSENSE_PLAN 2.1
says it in one line: "a commanded angle is not an angle". CLAUDE.md 17.3 is the
record of what a modelled measurement costs - the policy's own yaw rate was a
0.986x echo of its own command for four months and could not disagree with it
about anything.

-- HOW THIS DIFFERS FROM motor_bridge, AND IT MATTERS --------------------------

MotorBridge reads back a REGISTER: the board echoes the applied command
immediately, so a mismatch is unambiguously a lost write. Here the read-back is
a PHYSICAL POSITION, and a servo that has been told to move 90 degrees does not
report 90 degrees until it has got there. Confirming naively would report failure
on a gimbal that is obeying perfectly, which is CLAUDE.md 16.12's exact trap:

    "A safety check that false-alarms is worse than no check, because people
     learn to ignore it."

So the discriminator is not "has it arrived yet" but "is it MOVING TOWARD the
target". A servo that is slewing is obeying and is left alone; a servo whose
error has not closed by more than the read noise within REASSERT_S never got the
command, and only that case is re-sent and counted. See `set_target`.

-- THE SERIAL PROTOCOL IS DERIVED FROM THE FIRMWARE SOURCE, NOT GUESSED --------

Every constant in the PROTOCOL block below is taken from the board's own
firmware, waveshareteam/ugv_base_general, which is what is flashed on the
General Driver for Robots:

    General_Driver/json_cmd.h        the command numbers and their JSON keys
    General_Driver/gimbal_module.h   the angle clamps and the tick mapping
    General_Driver/ugv_advance.h     baseInfoFeedback(), the reply shape
    General_Driver/ugv_config.h      GIMBAL_PAN_ID 2, GIMBAL_TILT_ID 1
    General_Driver/General_Driver.ino  Serial.begin(115200)

Read that as "sourced" rather than as "verified": NOTHING HERE HAS TOUCHED A
BOARD. A firmware revision, a different flash, or a wrong reading of the sign
conventions all land in the same place - the PROTOCOL block and the SIGN block -
and both are small on purpose so first contact is a one-line correction rather
than a rewrite. `measure_gimbal.py` is the bench gate that finds out.

-- ANGLE CONVENTION -----------------------------------------------------------

This module speaks the project's convention on the outside and the firmware's on
the inside, and converts in exactly ONE place (`to_firmware` / `from_firmware`):

    pan_left_deg    LEFT positive       matches gimbal.py
    tilt_down_deg   DOWN positive       matches camera_link's `tilt_down_deg`
                                        and colour_fusion's mount chain

The firmware's own T:133 takes X and Y where Y is UP positive (its window is
-30 to +90, asymmetric the way a camera that must look up at a shelf is, see
REALSENSE_PLAN 11.1). The two signs are named constants, they are overridable
from tank_gimbal_calib.json, and neither can be confirmed by a read-back: the
read-back goes through the SAME firmware mapping, so a convention flip flips
both together and looks perfectly consistent. Only a human watching the camera
can settle it, which is why `measure_gimbal.py` asks.

-- NULL IS NOT ZERO -----------------------------------------------------------

`read()` returns (None, None, None) when there is no fresh measurement, exactly
as `pi_camera_node.NoGimbal` does, and camera_link.py:221 says why: None means
no gimbal, which "is a different thing from an angle of zero and is recorded as
one". A STALE angle is worse than no angle - it is a confident lie - so a
measurement older than the staleness window reports None too.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(HERE, "tank_gimbal_calib.json")


# ===========================================================================
# THE SHARED CONTRACT lives in gimbal.py. This module must still IMPORT on a
# machine that has not got it, because a bench script and a test suite are
# both allowed to run before the contract lands - but a fallback that is
# silent about being a fallback is CLAUDE.md 26's bug, where silence looked
# exactly like working. `CONTRACT_SOURCE` says which one is in force and the
# banner prints it.
# ===========================================================================

try:                                              # pragma: no cover - trivial
    import gimbal as _G
    CONTRACT_SOURCE = "gimbal.py"
except Exception:                                 # noqa: BLE001
    _G = None
    CONTRACT_SOURCE = "FALLBACK (gimbal.py absent)"


# ===========================================================================
# PROTOCOL - waveshareteam/ugv_base_general, General_Driver/
# ===========================================================================

# General_Driver.ino:101   Serial.begin(115200)
BAUD = 115200

# json_cmd.h. The board takes one JSON object per line and answers with one
# JSON object per line (ugv_advance.h ends every feedback with Serial.println).
CMD_MODULE_TYPE = 4              # {"T":4,"cmd":2}   0 none, 1 RoArm, 2 Gimbal
CMD_BASE_FEEDBACK = 130          # {"T":130}         one feedback frame
CMD_BASE_FEEDBACK_FLOW = 131     # {"T":131,"cmd":1} stream it, default OFF
CMD_GIMBAL_CTRL_SIMPLE = 133     # {"T":133,"X":45,"Y":45,"SPD":0,"ACC":0}
CMD_GIMBAL_CTRL_MOVE = 134       # {"T":134,"X":45,"Y":45,"SX":300,"SY":300}
CMD_GIMBAL_CTRL_STOP = 135       # {"T":135}
CMD_GIMBAL_STEADY = 137          # {"T":137,"s":0,"y":0}  0 off, 1 on
CMD_FEEDBACK_FLOW_INTERVAL = 142  # {"T":142,"cmd":0} extra ms between frames
FEEDBACK_BASE_INFO = 1001        # the "T" the board puts on its own replies

# THE LIGHT on the gimbal (Pranav, 2026-10-05: "there is a flashlight that is
# on the gimbal that can be turned on and off from pi"). json_cmd.h's
# CMD_LED_CTRL, two PWM outputs at 0-255:
#     {"T":132,"IO4":255,"IO5":255}
# Waveshare's own app (waveshareteam/ugv_rpi base_ctrl.py lights_ctrl) sends
# IO4 as the "base" light and IO5 as the "head" light, the one on the
# pan-tilt. SOURCED FROM THAT APP, NOT CHECKED ON THIS BOARD, so the default
# lights BOTH outputs: whichever one the lamp is wired to comes on, and on
# this robot the other drives nothing (the wheels are on the Hiwonder board).
# The firmware reads both keys on every T:132 and a missing key reads as 0,
# so both are always sent. `--light-channels IO5` narrows it once a bench
# has shown which output the lamp is on.
CMD_LED_CTRL = 132
LIGHT_MAX = 255
LIGHT_CHANNELS = ("IO4", "IO5")
MODULE_TYPE_GIMBAL = 2           # ugv_advance.h baseInfoFeedback() case 2

# ugv_advance.h baseInfoFeedback(): "pan" and "tilt" are added to the feedback
# ONLY under `case 2`, so they are absent until the module type has been set.
# That is why `_ensure_module_type` exists and why a feedback frame with no
# angles in it is a CONFIGURATION fault rather than a dead servo.
FB_PAN_KEY = "pan"
FB_TILT_KEY = "tilt"

# gimbal_module.h gimbalCtrlSimple():
#     Xinput = constrainFloat(Xinput, -180, 180);
#     Yinput = constrainFloat(Yinput,  -30,  90);
# THE FIRMWARE CLAMPS SILENTLY. Ask for more and it goes to the edge and stays
# there, so a naive confirm loop would retry against a target the board will
# never reach and report a dead servo. `set_target` clamps to this window
# itself and counts it, so the failure is named instead of guessed at.
FW_PAN_MIN_DEG, FW_PAN_MAX_DEG = -180.0, 180.0
# TILT IS MEASURED, 2026-09-08, not merely sourced. `find_tilt_stop.py` opened
# BOTH our clamps to 60 degrees down and commanded 35: the board accepted 30
# (reached 29.89, a 0.11 shortfall which is ordinary backlash) and refused 35,
# reporting 29.89 with our own `clamped` counter at ZERO - so the refusal came
# from the board and not from us. Waveshare's own UI agrees from a third
# direction: `ugv_rpi/cv_ctrl.py:467` clamps its up-positive tilt at -30.
#
# So 30 degrees down is a FIRMWARE limit on this board, and the only way past
# it is a reflash. Whether the mount could physically go further is still
# unknown and cannot be found out through this firmware.
FW_TILT_UP_MIN_DEG, FW_TILT_UP_MAX_DEG = -30.0, 90.0

# gimbal_module.h maps degrees to servo ticks with map(v, 0, 360, 0, 4095) and
# back with mapFloat(pos - 2047, 0, 4095, 0, 360), so one tick is:
SERVO_TICKS_PER_TURN = 4095.0
POS_QUANT_DEG = 360.0 / SERVO_TICKS_PER_TURN      # 0.0879 deg, negligible here

# ugv_config.h. Recorded because a feedback frame that reports {"T":1005,
# "id":N,"status":0} is naming one of these two servos as unreachable.
GIMBAL_PAN_ID = 2
GIMBAL_TILT_ID = 1


# ===========================================================================
# SIGNS - the two things a read-back can never confirm
# ===========================================================================

# firmware Y is UP positive (its -30..+90 window matches REALSENSE_PLAN 11.1's
# "positive is up" table, which wants -25 to +65). We are DOWN positive.
# Confidence: high. The asymmetry of the window is itself the evidence.
TILT_SIGN = -1.0

# firmware X: the UI maps its "rotate left" input to X = -180 and "rotate
# right" to X = +180 (gimbal_module.h gimbalUserCtrl), so firmware X reads as
# RIGHT positive and we are LEFT positive.
#
# ASSUMED, AND IT IS THE MOST LIKELY THING IN THIS FILE TO BE WRONG. It rests
# on a UI label, not on a measurement, and it cannot be settled by read-back
# because the read-back uses the same mapping and flips with it. A human has
# to watch the camera turn. `measure_gimbal.py --phase s` asks, and writes the
# answer to tank_gimbal_calib.json as `pan_sign`, which overrides this.
PAN_SIGN = -1.0


# ===========================================================================
# TIMING - three placeholders, all replaced by measure_gimbal.py
# ===========================================================================

# How long a command may show NO progress before the write is judged lost.
# PLACEHOLDER. It has to outlast the board's real command-to-motion latency or
# an honest slew is re-sent and counted, which is the CLAUDE.md 16.12
# false-alarm trap. The ESP32 parses a line and calls SyncWritePosEx within its
# main loop and the ST3215 starts moving in well under 100 ms, so 0.25 s is
# about 2.5x a plausible worst case. measure_gimbal.py phase C measures it and
# writes `latency_s`; this default is what stands in until it has been run.
DEFAULT_REASSERT_S = 0.25

# How far the position error must close to count as "moving toward the goal".
# PLACEHOLDER for the measured read scatter. Servo quantisation is 0.0879 deg,
# so 0.3 deg is about 3.4 ticks and is a guess at the noise floor, not a
# measurement of it. measure_gimbal.py phase B measures the repeat scatter and
# writes `read_noise_deg`.
DEFAULT_PROGRESS_EPS_DEG = 0.3

# How close the read-back must sit to the target to call the move done.
# PLACEHOLDER for the measured settle band. phase B/C write `settle_band_deg`.
DEFAULT_POS_TOL_DEG = 1.0

# A measurement older than this reports None rather than a number, because a
# stale angle is a confident lie and None is honest.
#
# CLAUDE.md 17.6: "a threshold set from a believed rate is a bug waiting for a
# log to be read" - the odom watchdog sat at 0.15 s against a stream whose p90
# gap was 0.168 s and zeroed the wheels on 17.5% of one drive. So this is
# THREE feedback periods, and the period is a measured field in the
# calibration file rather than a belief about the board.
FEEDBACK_STALE_PERIODS = 3.0
# PLACEHOLDER period. The board streams as fast as its main loop allows and
# nobody has measured what that is. measure_gimbal.py phase A measures it and
# writes `feedback_hz`. 0.1 s is deliberately pessimistic: too LONG a period
# makes the staleness window generous, which fails toward reporting a slightly
# old angle rather than toward reporting None on a healthy board.
DEFAULT_FEEDBACK_PERIOD_S = 0.1

# One command is about 50 bytes; at 115200 8N1 that is 50 * 10 / 115200 =
# 4.3 ms on the wire. 0.2 s is 46x that, so a write only times out when the
# device is genuinely wedged - and then it raises, is counted, and the caller
# carries on rather than the camera thread stopping dead.
WRITE_TIMEOUT_S = 0.2

# Poll granularity while confirming a move: one control period of the node's
# 50 Hz loop, which is the finest cadence anything on this robot acts at.
POLL_S = 0.02

# Bounded like MotorBridge.WRITE_ATTEMPTS, and for the same reason: a dead bus
# must degrade to write-and-carry-on rather than stalling the caller.
WRITE_ATTEMPTS = 4

# Back-to-back writes on a shutdown path, to beat a dropped or truncated line.
# MotorBridge.STOP_WRITES is 5 for the identical reason (CLAUDE.md 16.12).
STOP_WRITES = 5
STOP_GAP_S = 0.02


# ===========================================================================
# the contract, and the fallback that says it is one
# ===========================================================================

def _fallback_limits() -> Tuple[float, float, float, float]:
    """The firmware clamps, expressed in THIS module's convention.

    Derived, not typed twice: negating an UP-positive window gives a
    DOWN-positive one with the ends swapped, so -30..+90 up becomes -90..+30
    down. These are the widest angles the board will accept; gimbal.py is
    entitled to be narrower (a camera can foul its own mount well inside the
    servo's range) and never wider.
    """
    t_a = TILT_SIGN * FW_TILT_UP_MIN_DEG
    t_b = TILT_SIGN * FW_TILT_UP_MAX_DEG
    p_a = PAN_SIGN * FW_PAN_MIN_DEG
    p_b = PAN_SIGN * FW_PAN_MAX_DEG
    return min(p_a, p_b), max(p_a, p_b), min(t_a, t_b), max(t_a, t_b)


def _contract_value(name: str, fallback: float) -> float:
    v = getattr(_G, name, None) if _G is not None else None
    return float(v) if isinstance(v, (int, float)) else float(fallback)


_fp_lo, _fp_hi, _ft_lo, _ft_hi = _fallback_limits()

PAN_MIN_DEG = _contract_value("PAN_MIN_DEG", _fp_lo)
PAN_MAX_DEG = _contract_value("PAN_MAX_DEG", _fp_hi)
TILT_MIN_DEG = _contract_value("TILT_MIN_DEG", _ft_lo)
TILT_MAX_DEG = _contract_value("TILT_MAX_DEG", _ft_hi)

# Rates. The fallback is the ST3215's own no-load figure derated hard, and it
# is used for ONE thing only: sizing the confirm deadline, where being too slow
# is safe (a longer deadline) and being too fast cries wolf. gimbal.py owns the
# real numbers. PLACEHOLDER until measure_gimbal.py phase C measures a slew.
FALLBACK_RATE_DPS = 60.0
MAX_PAN_RATE_DPS = _contract_value("MAX_PAN_RATE_DPS", FALLBACK_RATE_DPS)
MAX_TILT_RATE_DPS = _contract_value("MAX_TILT_RATE_DPS", FALLBACK_RATE_DPS)

# Settle time after a large slew. gimbal.py owns it (its own comment calls
# 0.15 s "the loosest of these numbers", a placeholder with no measurement
# behind it). FALLBACK_SETTLE_S is used only when the contract is absent, and
# it is deliberately the LONGER of the two: this number sizes a deadline, and
# CLAUDE.md 16.12 is what a deadline that undercuts the honest case costs.
FALLBACK_SETTLE_S = 0.3
CONTRACT_SETTLE_S = _contract_value("SETTLE_S", FALLBACK_SETTLE_S)

GimbalState = getattr(_G, "GimbalState", None)


def _clamp_arity() -> int:
    """How many positionals gimbal.clamp takes. RESOLVED ONCE, AT IMPORT.

    Two shapes are reasonable for a function called `clamp` - a pair clamp
    `clamp(pan, tilt)` and a scalar one `clamp(v, lo, hi)` - and calling the
    wrong one applies no limit at all. Working it out per call and FALLING
    THROUGH on a surprise is the CLAUDE.md 18.1 failure: a stale name is still
    a valid name, and a silent wrong branch is worse than an error. So an
    unexpected signature raises HERE, at import, naming what moved.

    Returns 0 when there is no contract to delegate to, which is the only
    case that legitimately falls back to a local clamp.
    """
    fn = getattr(_G, "clamp", None) if _G is not None else None
    if not callable(fn):
        return 0
    try:
        params = [p for p in inspect.signature(fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError) as exc:          # pragma: no cover
        raise RuntimeError(
            f"gimbal.clamp has no readable signature ({exc}). This module "
            f"delegates clamping to it and must know which shape it is; "
            f"guessing would silently apply no limit at all.") from exc
    n = len(params)
    if n not in (2, 3):
        raise RuntimeError(
            f"gimbal.clamp takes {n} positional arguments "
            f"({[p.name for p in params]}). gimbal_driver knows two shapes: "
            f"clamp(pan, tilt) and clamp(value, lo, hi). Teach it this one "
            f"rather than letting it pick a branch at random - a clamp that "
            f"silently does nothing is how an out-of-range angle reaches a "
            f"servo.")
    return n


CLAMP_ARITY = _clamp_arity()


def clamp(pan_left_deg: float, tilt_down_deg: float) -> Tuple[float, float]:
    """Clamp to the shared contract. DELEGATES to gimbal.clamp when it exists.

    Two limits must never drift apart, so this does not reimplement one. The
    local clamp on the last line is reached ONLY when gimbal.py is absent -
    `CLAMP_ARITY` has already refused anything it does not understand.
    """
    fn = getattr(_G, "clamp", None) if _G is not None else None
    if CLAMP_ARITY == 3:
        return (float(fn(pan_left_deg, PAN_MIN_DEG, PAN_MAX_DEG)),
                float(fn(tilt_down_deg, TILT_MIN_DEG, TILT_MAX_DEG)))
    if CLAMP_ARITY == 2:
        out = fn(pan_left_deg, tilt_down_deg)
        return float(out[0]), float(out[1])
    return (min(max(pan_left_deg, PAN_MIN_DEG), PAN_MAX_DEG),
            min(max(tilt_down_deg, TILT_MIN_DEG), TILT_MAX_DEG))


def load_calibration(path: str = CALIB_PATH) -> Dict[str, Any]:
    """The bench file as a plain dict, or {} when it has not been written.

    THE LIMITS AND THE TIMINGS COME FROM THE SAME FILE AND ARE NOT THE SAME
    THING. `gimbal.load_calibration` owns the LIMITS: it returns a
    `GimbalLimits`, and it deliberately REFUSES an unknown key so a misspelled
    `pan_max` cannot leave a placeholder limit running behind a file that says
    it was measured. What this module needs on top of that is the transport
    timing - the feedback rate, the command-to-motion latency, the read
    scatter - none of which is a limit and none of which belongs in that
    dataclass. `measure_gimbal.py` writes both, under `driver`.

    So this reads the raw JSON and merges: `driver` wins, top level is the
    fall-through, which means a flat file works too. It calls
    `gimbal.load_calibration` FIRST and lets it raise, because that is the
    check on the limits half and skipping it would be reading the file behind
    the contract's back.
    """
    fn = getattr(_G, "load_calibration", None) if _G is not None else None
    if callable(fn):
        try:
            fn(path)
        except FileNotFoundError:
            pass
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:                               # noqa: BLE001
        return {}
    if not isinstance(raw, dict):
        return {}
    out = {k: v for k, v in raw.items() if not isinstance(v, (dict, list))}
    sub = raw.get("driver")
    if isinstance(sub, dict):
        out.update(sub)
    return out


# ===========================================================================
# the one place the two conventions meet
# ===========================================================================

# The signs are PARAMETERS with the module constants as defaults, not reads of
# the module constants, because a bench that finds the pan sign backwards
# writes it to tank_gimbal_calib.json and a SerialGimbal carries it per
# instance. A conversion that quietly ignored the calibrated value would be
# CLAUDE.md 20.7b exactly: a measured constant sitting in a file while a
# default does the work.

def to_firmware(pan_left_deg: float, tilt_down_deg: float,
                pan_sign: float = PAN_SIGN,
                tilt_sign: float = TILT_SIGN) -> Tuple[float, float]:
    """Our convention (left+, down+) to the board's X, Y (right+, up+)."""
    return pan_sign * pan_left_deg, tilt_sign * tilt_down_deg


def from_firmware(x_deg: float, y_deg: float,
                  pan_sign: float = PAN_SIGN,
                  tilt_sign: float = TILT_SIGN) -> Tuple[float, float]:
    """The board's X, Y back to ours. Exactly the inverse of `to_firmware`.

    Both signs are +-1, so each conversion is its own inverse; it is written as
    two named functions anyway because a caller reading `from_firmware` at the
    parse site cannot then wonder which way round it went.
    """
    return x_deg / pan_sign, y_deg / tilt_sign


def firmware_window_down_deg(tilt_sign: float = TILT_SIGN) -> Tuple[float, float]:
    """The firmware tilt clamp expressed DOWN positive, ends in order."""
    a, b = tilt_sign * FW_TILT_UP_MIN_DEG, tilt_sign * FW_TILT_UP_MAX_DEG
    return min(a, b), max(a, b)


def firmware_pan_window_deg(pan_sign: float = PAN_SIGN) -> Tuple[float, float]:
    a, b = pan_sign * FW_PAN_MIN_DEG, pan_sign * FW_PAN_MAX_DEG
    return min(a, b), max(a, b)


# ===========================================================================
# the driver
# ===========================================================================

# Two consecutive reads inside this band, this far apart, count as "stopped".
# The band is 4x the servo quantisation (0.0879 deg), which is the smallest
# change the board can express at all, so a genuinely still servo cannot fail
# it and a slewing one cannot pass it.
STOP_STILL_DEG = 4.0 * POS_QUANT_DEG
STOP_STILL_S = 0.15

# Feedback frames with no "pan"/"tilt" in them before the board is declared
# unable to report position. ugv_advance.h only adds those keys under module
# type 2, so the first few are a configuration race and are answered by
# re-sending the module type; a run of them is a board that will never answer.
# 20 frames is about 2 s at the placeholder feedback period, which is two
# module-type round trips.
POSITIONLESS_FRAMES_LIMIT = 20

# Bytes drained per _pump(). At 115200 the board cannot produce more than
# 11.5 kB/s, so 64 kB is over 5 s of backlog: the cap exists to bound a wedged
# call, never to throttle a healthy one.
PUMP_MAX_BYTES = 65536

# The confirm deadline is 2x the geometric slew time plus the settle band plus
# the whole retry budget. The last term is a real constraint rather than
# padding: if the deadline did not contain WRITE_ATTEMPTS re-assertions then
# the retries could never all happen and the bound would be decorative.
# CLAUDE.md 16.12 sized MotorBridge.stop()'s deadline at nearly 3x the real
# coast for the same reason - a deadline that does not outlast the honest case
# reports failure on a device that obeyed perfectly.
DEADLINE_SLEW_MARGIN = 2.0


class SerialGimbal:
    """The Waveshare pan-tilt over USB serial.

    Drop-in for `pi_camera_node.NoGimbal`: `read()` and `close()` have the same
    signatures and `read()` returns the same (pan, tilt, t_ns) triple, with the
    same None-means-no-measurement contract. Everything else is additive.

    WHAT IT DOES NOT DO: it does not run a reader thread. `read()` drains
    whatever bytes are already waiting and returns; it never blocks. A thread
    would hand the camera loop a lock to contend for and a shutdown race, to
    solve a problem a 30 Hz caller does not have - the camera reads far faster
    than the board publishes, so the buffer never builds up. `pump()` is
    exposed for a caller that wants to drain without wanting an angle.

    WHICH CLOCK. `t_gimbal_ns` is CLOCK_REALTIME (`time.time_ns`) at the
    moment the line was PARSED, because it rides the wire beside
    `t_capture_ns`, which camera_link also stamps on realtime. Mixing a
    monotonic stamp in there is CLAUDE.md 15.4 and 20.23, which is the same
    two-clocks bug twice. Note what it is NOT: the board sends no timestamp of
    its own, so the true measurement is older than this stamp by the serial
    transit plus the board's own sampling delay. That offset has never been
    measured. `measure_gimbal.py` phase A bounds it.
    """

    def __init__(self, port: str, baud: int = BAUD, *,
                 open_fn: Optional[Callable[..., Any]] = None,
                 calib: Optional[Dict[str, Any]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 now_ns: Callable[[], int] = time.time_ns,
                 sleep: Callable[[float], None] = time.sleep,
                 stream_feedback: bool = True) -> None:
        self.port_name = port
        self._clock = clock
        self._now_ns = now_ns
        self._sleep = sleep

        cal = dict(calib) if calib is not None else load_calibration()
        self.calib = cal
        # `measured`, the key gimbal.GimbalLimits already uses. A file of
        # hand-written guesses is still guesses, so this is read FROM the file
        # rather than set true by the act of loading one.
        self.calibrated = bool(cal.get("measured", cal.get("calibrated", False)))
        # Every one of these is a PLACEHOLDER until measure_gimbal.py has run.
        # They are read from the calibration file rather than typed twice.
        _latency = float(cal.get("latency_s", DEFAULT_REASSERT_S)) or DEFAULT_REASSERT_S
        self.progress_eps_deg = float(
            cal.get("read_noise_deg", DEFAULT_PROGRESS_EPS_DEG)) or DEFAULT_PROGRESS_EPS_DEG
        self.pos_tol_deg = float(
            cal.get("settle_band_deg", DEFAULT_POS_TOL_DEG)) or DEFAULT_POS_TOL_DEG
        # gimbal.py owns SETTLE_S; typing a second one here is exactly the
        # drift this project keeps paying for. FALLBACK_SETTLE_S only applies
        # when the contract is absent.
        self.settle_s = float(cal.get("settle_s", CONTRACT_SETTLE_S)) or CONTRACT_SETTLE_S
        hz = float(cal.get("feedback_hz", 0.0))
        period = (1.0 / hz) if hz > 0 else DEFAULT_FEEDBACK_PERIOD_S
        self.feedback_period_s = period
        self.stale_s = FEEDBACK_STALE_PERIODS * period
        # THE NO-PROGRESS TIMER CANNOT BE SHORTER THAN THE BOARD'S OWN REPORT
        # RATE. Between two feedback frames `read()` returns the same number,
        # so an obeying servo looks stationary for up to one whole period; a
        # timer under that re-sends on every honest move and makes
        # `write_retries` nonzero always, which is CLAUDE.md 16.12's
        # false-alarm trap (a check that cries wolf is a check people learn to
        # ignore). Two periods is the floor: one to see a frame, one to see it
        # change. DERIVED from the measured feedback rate, so tightening the
        # latency figure can never accidentally break this.
        self.reassert_s = max(_latency, 2.0 * period)
        self.park_pan_deg = float(cal.get("park_pan_deg", 0.0))
        self.park_tilt_down_deg = float(cal.get("park_tilt_down_deg", 0.0))
        # A calibrated sign OVERRIDES the assumed module constant, so first
        # contact is a JSON edit rather than a code change. See the SIGN block.
        self.pan_sign = float(cal.get("pan_sign", PAN_SIGN)) or PAN_SIGN
        self.tilt_sign = float(cal.get("tilt_sign", TILT_SIGN)) or TILT_SIGN

        # -- health, in the same shape MotorBridge exposes its i2c counters --
        self.write_retries = 0      # commands that needed a second go
        self.write_failures = 0     # never confirmed inside the deadline
        self.write_errors = 0       # the port raised on write
        self.read_failures = 0      # the port raised on read, or a bad line
        self.clamped = 0            # target outside what the FIRMWARE accepts
        self.frames = 0             # feedback frames parsed
        self.positionless = 0       # frames with no pan/tilt in them
        self.stale_reads = 0        # read() calls with nothing fresh to say
        self.verify_position = True  # cleared if the board never reports one
        self.stop_confirmed: Optional[bool] = None
        self.stop_reason = ""
        self.notes: list = []       # one line per thing detected once
        # The light's last COMMANDED level, None until one is sent. The board
        # never reports the LED, so this is what was asked for and nothing
        # more; the camera's own brightness is the only proof it is lit.
        self.light: Optional[int] = None
        self.light_writes = 0

        self._buf = b""
        self._pan: Optional[float] = None
        self._tilt: Optional[float] = None
        self._t_ns: Optional[int] = None
        self._t_read: Optional[float] = None
        self._target: Optional[Tuple[float, float]] = None
        self._module_resent = False
        self._rate_anchor: Optional[Tuple[float, float, float]] = None
        self._pan_rate_dps = 0.0
        self._tilt_rate_dps = 0.0

        # OPENING IS ALLOWED TO FAIL LOUDLY, running is not. An operator who
        # typed --gimbal asked for one, so a port that is not there is a
        # startup error they must see (CLAUDE.md 26: silence looked exactly
        # like working). A port that dies LATER degrades to None angles,
        # because a wedged USB device must not take the colour path down.
        self.ser = (open_fn(port, baud) if open_fn is not None
                    else _open_serial(port, baud))

        self._send({"T": CMD_MODULE_TYPE, "cmd": MODULE_TYPE_GIMBAL})
        # TURN THE BOARD'S OWN STABILISER OFF, EXPLICITLY.
        #
        # gimbal_module.h `gimbalSteady` runs its own loop calling
        # gimbalCtrlSimple(0, inputBiasY - icm_pitch, 0, 0) from the ESP32's
        # IMU, every cycle. Left on, it would overwrite every target this
        # module sets, and the read-back would honestly report a servo going
        # somewhere nobody asked for - so `set_target` would retry, fail, and
        # look like a dead bus.
        #
        # It is not enough that we never switch it on: the board keeps the
        # setting, and it has a boot-mission facility (json_cmd.h T:602) that
        # can replay arbitrary commands at power-up. CLAUDE.md 11.2 is the
        # precedent and it cost real time - motor type register 0x14 resets to
        # "no motor" on every power cycle and the board then silently refuses
        # to drive. The house answer is to assert the state you need at
        # startup rather than to assume it.
        self._send({"T": CMD_GIMBAL_STEADY, "s": 0, "y": 0})
        if stream_feedback:
            self._send({"T": CMD_BASE_FEEDBACK_FLOW, "cmd": 1})
        else:
            self._send({"T": CMD_BASE_FEEDBACK})

    # -- the wire -----------------------------------------------------------

    def _send(self, obj: Dict[str, Any]) -> bool:
        """One JSON object, one line. Never raises; counts and carries on."""
        line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("ascii")
        try:
            self.ser.write(line)
            flush = getattr(self.ser, "flush", None)
            if callable(flush):
                flush()
            return True
        except Exception:                            # noqa: BLE001
            self.write_errors += 1
            return False

    def pump(self) -> int:
        """Drain what is waiting, parse complete lines. Returns frames seen."""
        got = 0
        try:
            n = int(getattr(self.ser, "in_waiting", 0) or 0)
            if n > 0:
                self._buf += self.ser.read(min(n, PUMP_MAX_BYTES))
        except Exception:                            # noqa: BLE001
            self.read_failures += 1
            return 0
        if b"\n" not in self._buf:
            return 0
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw.decode("ascii", "replace"))
            except Exception:                        # noqa: BLE001
                # The board also prints plain-text notices; a line that is not
                # JSON is noise, not a fault, so it is counted and dropped.
                self.read_failures += 1
                continue
            if not isinstance(msg, dict):
                self.read_failures += 1
                continue
            if int(msg.get("T", -1)) != FEEDBACK_BASE_INFO:
                continue
            self.frames += 1
            got += 1
            if FB_PAN_KEY in msg and FB_TILT_KEY in msg:
                try:
                    pan, tilt = from_firmware(float(msg[FB_PAN_KEY]),
                                              float(msg[FB_TILT_KEY]),
                                              self.pan_sign, self.tilt_sign)
                except (TypeError, ValueError):
                    self.read_failures += 1
                    continue
                if not (math.isfinite(pan) and math.isfinite(tilt)):
                    self.read_failures += 1
                    continue
                self._update_rate(pan, tilt)
                self._pan, self._tilt = pan, tilt
                self._t_ns = self._now_ns()
                self._t_read = self._clock()
            else:
                self._note_positionless()
        return got

    def _update_rate(self, pan: float, tilt: float) -> None:
        """Finite-difference the read-back into deg/s, for `GimbalState`.

        THE CLOCK UNDER THIS RATE IS ARRIVAL, NOT MEASUREMENT, and that is a
        known weakness rather than an oversight: the board sends no timestamp
        of its own, so the only time available is when the line was parsed.
        CLAUDE.md 15.8 is what dividing by an arrival gap costs - the safety
        layer turned 21 to 410 ms of scheduling jitter into 1.3 to 2.0 m/s of
        imaginary speed and latched the estop 14 times across two drives.

        The defence is the same one that fixed it there: refuse the short
        gaps. A gap under one feedback period is two frames that arrived
        together, and differencing them divides a quantisation step by
        approximately nothing. Those samples update the anchor and report no
        rate rather than reporting a large one.
        """
        now = self._clock()
        prev = self._rate_anchor
        if prev is None:
            self._rate_anchor = (pan, tilt, now)
            return
        dt = now - prev[2]
        if dt < self.stale_s / FEEDBACK_STALE_PERIODS:
            return                       # under one feedback period: too short
        if dt > self.stale_s:
            self._rate_anchor = (pan, tilt, now)   # a gap, not a measurement
            self._pan_rate_dps = 0.0
            self._tilt_rate_dps = 0.0
            return
        self._pan_rate_dps = (pan - prev[0]) / dt
        self._tilt_rate_dps = (tilt - prev[1]) / dt
        self._rate_anchor = (pan, tilt, now)

    def _note_positionless(self) -> None:
        """A feedback frame with no angles in it is a CONFIGURATION fault.

        ugv_advance.h adds "pan"/"tilt" only under module type 2, so the first
        few frames after boot legitimately have none. The module type is
        re-sent ONCE, and after that a run of bare frames means the board will
        never report a position: it is detected once, said once, and never
        polled for again, exactly as MotorBridge stops polling a board that
        cannot echo 0x33.
        """
        self.positionless += 1
        if not self._module_resent:
            self._module_resent = True
            self._send({"T": CMD_MODULE_TYPE, "cmd": MODULE_TYPE_GIMBAL})
            return
        if (self.verify_position and self._t_ns is None
                and self.positionless >= POSITIONLESS_FRAMES_LIMIT):
            self.verify_position = False
            self.notes.append(
                f"the board answers but reports no pan/tilt after "
                f"{self.positionless} frames: module type is not "
                f"{MODULE_TYPE_GIMBAL}, or no gimbal is wired to servo ids "
                f"{GIMBAL_PAN_ID}/{GIMBAL_TILT_ID}. Angles stay null and "
                f"moves go out unconfirmed.")

    # -- the NoGimbal interface --------------------------------------------

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[int]]:
        """(pan_left_deg, tilt_down_deg, t_gimbal_ns), or Nones.

        None means "no fresh measurement", never "zero". A measurement older
        than `stale_s` is reported as None as well, because a stale angle
        would colour a room confidently and wrongly.
        """
        self.pump()
        if self._t_read is None or self._pan is None:
            return None, None, None
        if (self._clock() - self._t_read) > self.stale_s:
            self.stale_reads += 1
            return None, None, None
        return self._pan, self._tilt, self._t_ns

    def close(self) -> None:
        """Never raises: this runs in shutdown paths."""
        try:
            self.stop()
        except Exception:                            # noqa: BLE001
            pass
        try:
            self.ser.close()
        except Exception:                            # noqa: BLE001
            pass

    def __enter__(self) -> "SerialGimbal":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False

    # -- commanding ---------------------------------------------------------

    def confirm_deadline_s(self, pan_left_deg: float, tilt_down_deg: float) -> float:
        """How long an HONEST board may take to get there. See DEADLINE_SLEW_MARGIN."""
        pan, tilt, _ = (self._pan, self._tilt, None)
        d_pan = (abs(pan_left_deg - pan) if pan is not None
                 else abs(PAN_MAX_DEG - PAN_MIN_DEG))
        d_tilt = (abs(tilt_down_deg - tilt) if tilt is not None
                  else abs(TILT_MAX_DEG - TILT_MIN_DEG))
        slew = max(d_pan / max(MAX_PAN_RATE_DPS, 1.0),
                   d_tilt / max(MAX_TILT_RATE_DPS, 1.0))
        return (DEADLINE_SLEW_MARGIN * slew + self.settle_s
                + self.reassert_s * WRITE_ATTEMPTS)

    def _send_target(self, pan_left_deg: float, tilt_down_deg: float,
                     speed: float, accel: float) -> bool:
        x, y = to_firmware(pan_left_deg, tilt_down_deg,
                           self.pan_sign, self.tilt_sign)
        return self._send({"T": CMD_GIMBAL_CTRL_SIMPLE,
                           "X": round(x, 3), "Y": round(y, 3),
                           "SPD": speed, "ACC": accel})

    def set_target(self, pan_left_deg: float, tilt_down_deg: float, *,
                   confirm: bool = True, deadline_s: Optional[float] = None,
                   speed: float = 0.0, accel: float = 0.0) -> bool:
        """Command an angle and CONFIRM the servo went there. Never raises.

        Returns True when the read-back reached the target inside the deadline,
        or when the board cannot report a position at all and the write went
        out (there is nothing left to check, and see `verify_position`).

        THE CONFIRM RULE, and it is the whole point of this method. A servo
        that has been told to move 90 degrees does not report 90 degrees yet,
        so "not there" cannot mean "the write was lost". What separates them is
        whether the error is CLOSING: a slewing servo is obeying and is left
        alone; an error that has not closed by more than the read noise within
        `reassert_s` is a command the board never received, and only that gets
        re-sent and counted as a retry. Re-asserting on a timer instead would
        make `write_retries` nonzero on every healthy move, which teaches an
        operator to ignore the counter that exists to warn them (CLAUDE.md
        16.12).
        """
        pan, tilt = clamp(float(pan_left_deg), float(tilt_down_deg))
        # The FIRMWARE clamps too, and silently (gimbal_module.h). Clamping
        # here as well means the goal we confirm against is one the board can
        # actually reach, so a target outside its window is named as `clamped`
        # instead of presenting as a servo that never moves.
        p_lo, p_hi = firmware_pan_window_deg(self.pan_sign)
        t_lo, t_hi = firmware_window_down_deg(self.tilt_sign)
        f_pan = min(max(pan, p_lo), p_hi)
        f_tilt = min(max(tilt, t_lo), t_hi)
        if (abs(f_pan - pan) > POS_QUANT_DEG
                or abs(f_tilt - tilt) > POS_QUANT_DEG):
            self.clamped += 1
        pan, tilt = f_pan, f_tilt
        self._target = (pan, tilt)

        sent = self._send_target(pan, tilt, speed, accel)
        if not confirm or not self.verify_position:
            return sent

        if deadline_s is None:
            deadline_s = self.confirm_deadline_s(pan, tilt)
        t0 = self._clock()
        t_send = t0
        best = float("inf")
        sends = 1
        while (self._clock() - t0) < deadline_s:
            self._sleep(POLL_S)
            got_pan, got_tilt, _ = self.read()
            if not self.verify_position:
                # Decided mid-wait that this board never reports a position.
                # Nothing left to confirm against, so stop paying for it.
                return sent
            if got_pan is None:
                continue
            err = max(abs(got_pan - pan), abs(got_tilt - tilt))
            if err <= self.pos_tol_deg:
                return True
            if err < best - self.progress_eps_deg:
                best = err                    # it is moving. Leave it alone.
                t_send = self._clock()
            elif ((self._clock() - t_send) >= self.reassert_s
                  and sends < WRITE_ATTEMPTS):
                self._send_target(pan, tilt, speed, accel)
                self.write_retries += 1
                sends += 1
                t_send = self._clock()
                best = err
        self.write_failures += 1
        return False

    def stop(self, confirm: bool = True, deadline_s: float = 1.5) -> bool:
        """Halt where it is, repeat the write, and CONFIRM motion ceased.

        Never raises and never blocks past `deadline_s`: like
        MotorBridge.stop() it runs in shutdown paths, where a stop that throws
        is worse than one that fails (CLAUDE.md 16.12).

        {"T":135} drops servo torque for SERVO_STOP_DELAY and re-enables it,
        so it halts the current move and then HOLDS. Written STOP_WRITES times
        back to back for the same reason MotorBridge does: one dropped or
        truncated line on a shutdown path has no next write to correct it.

        Confirmation is "two consecutive reads inside STOP_STILL_DEG", not
        "reached a target", because there is no target - the question is
        whether it is still moving.

        WHERE THIS IS WEAKER THAN MotorBridge.stop(), stated rather than
        hidden: a board that reports no position cannot be confirmed, and this
        returns True anyway with `stop_reason` saying so. A gimbal left slewing
        is not the hazard a tank left driving is, so screaming CUT POWER at
        every clean shutdown of a position-less board would buy nothing and
        cost the operator's attention. The reason string is logged either way.
        """
        try:
            self.stop_confirmed = None
            self.stop_reason = ""
            for _ in range(STOP_WRITES):
                self._send({"T": CMD_GIMBAL_CTRL_STOP})
                self._sleep(STOP_GAP_S)
            if not confirm:
                self.stop_confirmed = True
                self.stop_reason = "written, not confirmed (confirm=False)"
                return True
            if not self.verify_position:
                self.stop_confirmed = True
                self.stop_reason = ("written, unconfirmable: the board "
                                    "reports no position")
                return True
            t0 = self._clock()
            prev: Optional[Tuple[float, float]] = None
            t_prev = 0.0
            while (self._clock() - t0) < deadline_s:
                self._sleep(POLL_S)
                pan, tilt, _ = self.read()
                if pan is None:
                    continue
                now = self._clock()
                if (prev is not None and (now - t_prev) >= STOP_STILL_S
                        and abs(pan - prev[0]) <= STOP_STILL_DEG
                        and abs(tilt - prev[1]) <= STOP_STILL_DEG):
                    self.stop_confirmed = True
                    self.stop_reason = "confirmed still"
                    return True
                if prev is None or (now - t_prev) >= STOP_STILL_S:
                    prev = (pan, tilt)
                    t_prev = now
                self._send({"T": CMD_GIMBAL_CTRL_STOP})   # keep asserting it
            self.stop_confirmed = False
            self.stop_reason = "still moving at the deadline"
            return False
        except Exception as exc:                     # noqa: BLE001
            self.stop_confirmed = False
            self.stop_reason = f"raised and was swallowed: {exc!r}"
            return False

    def park(self, confirm: bool = True) -> bool:
        """Go to the parked pose and confirm it. Never raises.

        Distinct from stop() on purpose. stop() halts wherever it is, which is
        what a shutdown path wants; park() puts the camera somewhere KNOWN, so
        the next run does not start with the header reporting an angle nobody
        expected. Both are repeat-and-confirm and neither throws.
        """
        try:
            pan, tilt = clamp(self.park_pan_deg, self.park_tilt_down_deg)
            # REPEAT THE WRITE, THEN CONFIRM ONCE. The repeats are what beat a
            # dropped line, exactly as MotorBridge.stop() does, and they are
            # unconfirmed so they are nearly free. Retrying the whole CONFIRM
            # instead would multiply an already generous deadline by
            # STOP_WRITES - on a gimbal that reports its position but will not
            # move, that is half a minute of a shutdown path refusing to
            # finish, which is its own kind of failure.
            for _ in range(STOP_WRITES - 1):
                self.set_target(pan, tilt, confirm=False)
                self._sleep(STOP_GAP_S)
            return self.set_target(pan, tilt, confirm=confirm)
        except Exception:                            # noqa: BLE001
            return False

    # -- the light ----------------------------------------------------------

    def set_light(self, level: int, channels: Optional[Tuple[str, ...]] = None
                  ) -> bool:
        """Set the gimbal light, 0 (off) to LIGHT_MAX. Never raises.

        Written twice back to back: the board gives no read-back for the LED,
        so a dropped line cannot be detected and retried the way a target is.
        The caller re-sends every couple of seconds while a run is lit, which
        also brings the lamp back after a board reset. Channels not named are
        sent as 0.
        """
        try:
            lv = max(0, min(LIGHT_MAX, int(round(float(level)))))
        except (TypeError, ValueError):
            return False
        chans = tuple(channels) if channels else LIGHT_CHANNELS
        bad = [c for c in chans if c not in LIGHT_CHANNELS]
        if bad:
            self.notes.append(f"set_light: unknown channel(s) {bad}, "
                              f"this board has {LIGHT_CHANNELS}")
            return False
        msg: Dict[str, Any] = {"T": CMD_LED_CTRL}
        for c in LIGHT_CHANNELS:
            msg[c] = lv if c in chans else 0
        ok = self._send(msg)
        ok = self._send(msg) or ok
        self.light_writes += 1
        if ok:
            self.light = lv
        return ok

    # -- reporting ----------------------------------------------------------

    def counters(self) -> Dict[str, Any]:
        """The drive-log payload, shaped like MotorBridge's `i2c` block.

        CLAUDE.md 16.12c logs write_retries / write_truncated / write_failures
        / write_errors every step "so a run can be read for how often the
        harness actually glitched instead of inferring it from motion". Same
        idea, same names where they mean the same thing. There is no
        `truncated` here: a truncated JSON line fails to parse and lands in
        `read_failures`, and a truncated COMMAND is simply not obeyed, which
        shows up as a retry.
        """
        return {
            "retries": self.write_retries,
            "failures": self.write_failures,
            "errors": self.write_errors,
            "read_failures": self.read_failures,
            "clamped": self.clamped,
            "frames": self.frames,
            "positionless": self.positionless,
            "stale": self.stale_reads,
            "pos_ok": bool(self.verify_position),
        }

    def snapshot(self) -> Dict[str, Any]:
        pan, tilt, t_ns = self.read()
        return {"pan_left_deg": pan, "tilt_down_deg": tilt, "t_gimbal_ns": t_ns,
                "pan_rate_dps": self._pan_rate_dps if pan is not None else 0.0,
                "tilt_rate_dps": self._tilt_rate_dps if pan is not None else 0.0,
                "target": self._target, "measured": self.calibrated}

    def state(self):
        """A `gimbal.GimbalState`, or None when there is no measurement.

        NONE RATHER THAN ZEROS. `GimbalState(0, 0, 0, 0)` is a valid state that
        means "centred and still", and handing that back for "the port is dead"
        is exactly the null-versus-zero confusion camera_link.py:221 exists to
        prevent. A caller that wants a number when there is none has to say so.

        Returns a plain dict when gimbal.py is absent, so this module stays
        usable on a machine without the contract.
        """
        pan, tilt, _ = self.read()
        if pan is None:
            return None
        if GimbalState is None:
            return self.snapshot()
        return GimbalState(pan_deg=pan, tilt_deg=tilt,
                           pan_rate_dps=self._pan_rate_dps,
                           tilt_rate_dps=self._tilt_rate_dps)

    def banner(self) -> list:
        lo_t, hi_t = firmware_window_down_deg(self.tilt_sign)
        cal = "MEASURED" if self.calibrated else "UNMEASURED (placeholders)"
        return [
            f"  gimbal: serial {self.port_name} @ {BAUD} 8N1, "
            f"limits pan {PAN_MIN_DEG:+.0f}..{PAN_MAX_DEG:+.0f} "
            f"tilt(down+) {TILT_MIN_DEG:+.0f}..{TILT_MAX_DEG:+.0f} deg",
            f"          contract {CONTRACT_SOURCE}, {cal}; firmware clamps "
            f"tilt to {lo_t:+.0f}..{hi_t:+.0f} down-positive",
            f"          signs pan {self.pan_sign:+.0f} tilt "
            f"{self.tilt_sign:+.0f}; the PAN sign is ASSUMED - see the SIGN "
            f"block, only a human can settle it",
        ]


def _open_serial(port: str, baud: int):
    """Open the real port. Loud about pyserial, which is not in requirements.

    CLAUDE.md 27.6c: a lazy import kept a module loadable on a machine that
    could not exercise it, every test reported green, and the first real
    bring-up died on the untested path. So the import is lazy for the same
    good reason (this file must load with no gimbal anywhere) and the failure
    NAMES the missing package instead of surfacing as an ImportError from
    three frames down.
    """
    try:
        import serial                                # noqa: PLC0415
    except ImportError as exc:                       # pragma: no cover
        raise RuntimeError(
            "pyserial is not installed, so the gimbal cannot be opened. "
            "It is not in requirements.txt because nothing needed it until "
            "now: `/mnt/ssd/tank_venv/bin/pip install pyserial`."
        ) from exc
    # timeout=0 makes every read non-blocking, which is what lets read() be
    # safe to call from the camera loop. write_timeout bounds a wedged device.
    return serial.Serial(port, baud, timeout=0, write_timeout=WRITE_TIMEOUT_S)


def open_gimbal(port: Optional[str], **kw):
    """`None` gives no gimbal at all. Anything else gives a SerialGimbal."""
    if not port:
        return None
    return SerialGimbal(port, **kw)
