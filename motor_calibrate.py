"""
!!! DO NOT USE ON THIS ROBOT - SUPERSEDED BY calibrate_2motor.py !!!

This tank has TWO driven wheels, one motor per side, driving tracks. This script
assumes FOUR independently driven wheels and probes them with OPEN-LOOP PWM,
and neither is true here:

  - four wheels: it will abort when channels 2 and 3 move nothing
  - open-loop PWM (register 0x1F) does not turn these motors AT ALL; only the
    closed-loop speed path (0x33) works

Kept only as a reference for a genuine 4-motor chassis. For this robot use
calibrate_2motor.py.

Interactive calibration for the Hiwonder board. Writes tank_hw_config.json.

Run ON THE JETSON, with the tank on a stand and the TRACKS IN THE AIR:

    python3 /home/pranav/simTankJetson/motor_calibrate.py

Six steps:
  1. find the board on the I2C bus and read the battery
  2. set motor type and encoder polarity
  3. work out which board channel drives which wheel
  4. work out the command sign and encoder sign for each wheel
  5. measure encoder counts per wheel revolution
  6. measure the speed scale (board units per rad/s) and the top speed

Nothing is written until every step has completed. Ctrl-C stops the motors and
exits at any point.

ENCODER CHECK: step 5 is also the go/no-go test for whether the motors have
encoders at all. The whole control stack assumes the board's onboard
closed-loop speed control, which needs them. If the counts never move, the
script stops and says so rather than writing a config that cannot work.
"""

from __future__ import annotations

import math
import sys
import time

from motor_bridge import (
    CONFIG_PATH,
    DEFAULT_ADDRESS,
    DEFAULT_BUS,
    DEFAULT_CONFIG,
    MOTOR_TYPE_JGB37_520,
    MOTOR_TYPE_NAMES,
    WHEEL_KEYS,
    HiwonderEMM,
    open_smbus,
    save_config,
)

PROBE_PWM = 30          # open-loop duty for channel identification, gentle
PROBE_S = 1.2           # seconds per probe burst
SETTLE_S = 0.4


class _Timing:
    """Indirection so tests can run the whole script without real waiting."""
    sleep = staticmethod(time.sleep)
    monotonic = staticmethod(time.monotonic)


TIMING = _Timing()

WHEEL_PROMPTS = {
    "front_left": "FRONT LEFT",
    "front_right": "FRONT RIGHT",
    "rear_left": "REAR LEFT",
    "rear_right": "REAR RIGHT",
}


class Abort(Exception):
    pass


def ask(prompt: str, valid=None, default=None, prompt_fn=input) -> str:
    """Prompt until the answer is in `valid`. Blank takes the default."""
    suffix = f" [{'/'.join(valid)}]" if valid else ""
    if default is not None:
        suffix += f" (default {default})"
    while True:
        try:
            raw = prompt_fn(f"{prompt}{suffix}: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise Abort("aborted at prompt")
        if not raw and default is not None:
            return str(default)
        if valid is None or raw in valid:
            return raw
        print(f"  please answer one of: {', '.join(valid)}")


def ask_float(prompt: str, default=None, prompt_fn=input) -> float:
    while True:
        raw = ask(prompt, None, default, prompt_fn)
        try:
            return float(raw)
        except ValueError:
            print("  please enter a number")


def banner(step: int, title: str) -> None:
    print(f"\n{'=' * 68}\nSTEP {step}: {title}\n{'=' * 68}")


# ---------------------------------------------------------------------------

def step1_connect(board: HiwonderEMM) -> float:
    banner(1, "board connection and battery")
    try:
        mv = board.read_battery_mv()
    except Exception as e:  # noqa: BLE001
        raise Abort(
            f"could not read the board at address 0x{board.address:02X}: {e}\n"
            f"  check wiring (board IIC SCL/SDA/GND to the 40-pin header pins 5/3/6)\n"
            f"  and run: i2cdetect -y -r {DEFAULT_BUS}   (expect 0x34)"
        )
    v = mv / 1000.0
    print(f"  board responded. battery {mv} mV = {v:.2f} V")
    if mv == 0:
        print("  WARNING: 0 mV. The logic may be powered over I2C with the motor "
              "supply off. Motors will not turn until the main battery is on.")
    elif v < 9.0:
        print(f"  WARNING: {v:.2f} V is low for a 3S pack. Charge before trusting "
              f"the top-speed measurement in step 6.")
    return v


def step2_motor_type(board: HiwonderEMM, prompt_fn=input) -> tuple[int, int]:
    banner(2, "motor type and encoder polarity")
    print("  motor types: " + ", ".join(f"{k}={v}" for k, v in MOTOR_TYPE_NAMES.items()))
    t = int(ask("  motor type", [str(k) for k in MOTOR_TYPE_NAMES],
                str(MOTOR_TYPE_JGB37_520), prompt_fn))
    if t == 0:
        raise Abort("motor type 0 means no motor configured; nothing to calibrate")
    pol = int(ask("  encoder polarity", ["0", "1"], "0", prompt_fn))
    board.set_motor_type(t)
    board.set_encoder_polarity(pol)
    TIMING.sleep(0.1)
    readback = board.get_motor_type()
    if readback != t:
        print(f"  WARNING: wrote motor type {t} but read back {readback}")
    else:
        print(f"  motor type {t} ({MOTOR_TYPE_NAMES[t]}), polarity {pol} accepted")
    return t, pol


def _probe(board: HiwonderEMM, channel: int, pwm: int) -> list[int]:
    """Pulse one channel open loop. Returns encoder deltas for all 4 channels."""
    before = board.read_encoders()
    duty = [0, 0, 0, 0]
    duty[channel] = pwm
    board.set_pwm(duty)
    TIMING.sleep(PROBE_S)
    board.set_pwm([0, 0, 0, 0])
    TIMING.sleep(SETTLE_S)
    after = board.read_encoders()
    return [a - b for a, b in zip(after, before)]


def step3_channels(board: HiwonderEMM, prompt_fn=input) -> dict:
    banner(3, "which board channel drives which wheel")
    print("  Each channel is pulsed on its own. Watch the tracks and say which")
    print("  wheel turned. TRACKS MUST BE IN THE AIR.")
    ask("  press Enter when the tank is on a stand", None, "", prompt_fn)

    remaining = list(WHEEL_KEYS)
    channels: dict[str, int] = {}
    for ch in range(4):
        while True:
            print(f"\n  pulsing channel {ch} ...")
            _probe(board, ch, PROBE_PWM)
            opts = [w for w in remaining] + ["none", "again"]
            short = {w: w for w in remaining}
            short["none"] = "none"
            short["again"] = "again"
            print("     options: " + ", ".join(opts))
            a = ask(f"  which wheel moved on channel {ch}", list(short), None, prompt_fn)
            if a == "again":
                continue
            if a == "none":
                raise Abort(
                    f"channel {ch} moved nothing. Either that channel is unused, the "
                    f"motor supply is off, or PROBE_PWM ({PROBE_PWM}) is too low to "
                    f"break stiction. Check the motor supply, then re-run."
                )
            channels[a] = ch
            remaining.remove(a)
            break
    print(f"\n  channel map: {channels}")
    return channels


def step4_signs(board: HiwonderEMM, channels: dict, prompt_fn=input) -> tuple[dict, dict]:
    banner(4, "command direction and encoder direction per wheel")
    print("  Each wheel is pulsed with a POSITIVE command. Say whether that wheel")
    print("  drove the tank FORWARD or BACKWARD.")
    signs, enc_signs = {}, {}
    for name in WHEEL_KEYS:
        ch = channels[name]
        print(f"\n  pulsing {WHEEL_PROMPTS[name]} (channel {ch}) with +{PROBE_PWM} ...")
        deltas = _probe(board, ch, PROBE_PWM)
        d = deltas[ch]
        a = ask(f"  did {WHEEL_PROMPTS[name]} drive the tank forward or backward",
                ["f", "b"], None, prompt_fn)
        signs[name] = 1 if a == "f" else -1
        if d == 0:
            raise Abort(
                f"{WHEEL_PROMPTS[name]} (channel {ch}) turned but its encoder count "
                f"did not change. That channel has no working encoder. The stack "
                f"needs encoders on all four channels for the board's closed-loop "
                f"speed control. Check the 6-wire connector at the board end."
            )
        # encoder sign: counts per unit of FORWARD wheel motion
        enc_signs[name] = int(math.copysign(1, d)) * signs[name]
        print(f"    command sign {signs[name]:+d}, encoder delta {d:+d} "
              f"-> encoder sign {enc_signs[name]:+d}")

    if all(s == signs["front_left"] for s in signs.values()):
        print("\n  NOTE: all four wheels share the same command sign. That is "
              "possible but unusual; left and right motors are normally mirrored. "
              "Double check before driving on the floor.")
    return signs, enc_signs


def step5_counts_per_rev(board: HiwonderEMM, channels: dict, enc_signs: dict,
                         prompt_fn=input) -> float:
    banner(5, "encoder counts per wheel revolution")
    name = "front_left"
    ch = channels[name]
    print(f"  Mark the {WHEEL_PROMPTS[name]} wheel (a piece of tape on the rim).")
    print("  You will rotate it by hand EXACTLY N full turns in the FORWARD")
    print("  direction. More turns gives a better estimate; 5 is plenty.")
    ask("  press Enter when the mark is at a reference point", None, "", prompt_fn)
    before = board.read_encoders()[ch]
    turns = ask_float("  how many full forward turns will you make", 5, prompt_fn)
    ask("  rotate the wheel now, then press Enter", None, "", prompt_fn)
    after = board.read_encoders()[ch]
    delta = (after - before) * enc_signs[name]

    if delta == 0:
        raise Abort(
            "the encoder count did not change while the wheel was turned by hand.\n"
            "  Either the encoder is not connected (a 2-wire motor connector means\n"
            "  no encoder) or the board is not reading it. The board's closed-loop\n"
            "  speed control - which this whole stack depends on - cannot work\n"
            "  without encoders. Resolve this before going further."
        )
    if delta < 0:
        print(f"  counts went DOWN ({delta}) while turning forward. The encoder sign "
              f"from step 4 disagrees with this measurement; using this one.")
        delta = -delta
    cpr = delta / turns
    print(f"  {delta} counts over {turns:g} turns -> {cpr:.1f} counts per revolution")
    if cpr < 20:
        print("  WARNING: that is very low. Check you turned the wheel the number "
              "of turns you said.")
    return cpr


def step6_speed_scale(board: HiwonderEMM, channels: dict, signs: dict,
                      enc_signs: dict, counts_per_rev: float,
                      prompt_fn=input) -> tuple[float, float, list]:
    banner(6, "speed scale and top speed")
    print("  The board is commanded at a series of closed-loop speeds and the")
    print("  actual wheel speed is measured from the encoders. TRACKS IN THE AIR.")
    ask("  press Enter to start", None, "", prompt_fn)

    samples = []
    for cmd in (10, 20, 30, 45, 60, 80, 100):
        duty = [0, 0, 0, 0]
        for name in WHEEL_KEYS:
            duty[channels[name]] = cmd * signs[name]
        board.set_speed(duty)
        TIMING.sleep(0.8)                     # spin up
        t0 = TIMING.monotonic()
        e0 = board.read_encoders()
        TIMING.sleep(1.0)
        e1 = board.read_encoders()
        dt = TIMING.monotonic() - t0
        board.set_speed([0, 0, 0, 0])

        radps = []
        for name in WHEEL_KEYS:
            ch = channels[name]
            d = (e1[ch] - e0[ch]) * enc_signs[name]
            radps.append(d / counts_per_rev * 2.0 * math.pi / dt)
        mean = sum(radps) / 4.0
        spread = max(radps) - min(radps)
        samples.append((cmd, mean, spread))
        print(f"  command {cmd:4d} -> {mean:6.2f} rad/s   "
              f"(per wheel spread {spread:5.2f})")
        TIMING.sleep(0.3)

    board.stop()

    usable = [(c, r) for c, r, _ in samples if r > 0.2]
    if len(usable) < 3:
        raise Abort(
            "the wheels barely turned under closed-loop speed commands. Either the "
            "motor supply is off or the board is not in encoder mode. Re-check "
            "step 2 (motor type) and the battery."
        )

    # Least-squares slope through the origin: counts_per_radps = sum(c*r)/sum(r*r)
    num = sum(c * r for c, r in usable)
    den = sum(r * r for r in (r for _, r in usable))
    counts_per_radps = num / den

    # Top speed: where more command stops buying more speed
    best = max(r for _, r in usable)
    max_wheel_radps = best

    print(f"\n  speed scale : {counts_per_radps:.3f} board units per rad/s")
    print(f"  top speed   : {max_wheel_radps:.2f} rad/s")

    resid = max(abs(c - r * counts_per_radps) for c, r in usable)
    if resid > 0.15 * max(c for c, _ in usable):
        print(f"  WARNING: the command-to-speed relationship is not very linear "
              f"(worst residual {resid:.1f} board units). The top of the range may "
              f"be saturating. Consider lowering max_speed_counts.")

    need = 12.4
    if max_wheel_radps < need:
        print(f"  WARNING: the policy asks for up to about {need} rad/s at full "
              f"speed, but this tank tops out at {max_wheel_radps:.2f} rad/s. It "
              f"will saturate on fast turns. Lower V_MAX or accept slower motion.")
    else:
        print(f"  headroom is fine: policy peaks near {need} rad/s, tank reaches "
              f"{max_wheel_radps:.2f} rad/s")
    return counts_per_radps, max_wheel_radps, samples


# ---------------------------------------------------------------------------

def run(bus=None, address: int = DEFAULT_ADDRESS, bus_number: int = DEFAULT_BUS,
        out_path: str = CONFIG_PATH, prompt_fn=input) -> dict:
    if bus is None:
        bus = open_smbus(bus_number)
    board = HiwonderEMM(bus, address)

    try:
        volts = step1_connect(board)
        motor_type, polarity = step2_motor_type(board, prompt_fn)
        channels = step3_channels(board, prompt_fn)
        signs, enc_signs = step4_signs(board, channels, prompt_fn)
        cpr = step5_counts_per_rev(board, channels, enc_signs, prompt_fn)
        cprs, vmax, samples = step6_speed_scale(
            board, channels, signs, enc_signs, cpr, prompt_fn)
    finally:
        try:
            board.stop()
        except Exception:  # noqa: BLE001
            pass

    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "i2c_bus": bus_number,
        "address": address,
        "motor_type": motor_type,
        "encoder_polarity": polarity,
        "channels": channels,
        "signs": signs,
        "encoder_signs": enc_signs,
        "counts_per_rev": round(cpr, 3),
        "counts_per_radps": round(cprs, 4),
        "max_wheel_radps": round(vmax, 3),
        "max_speed_counts": int(min(127, round(cprs * vmax))),
        "battery_v_at_calibration": round(volts, 2),
        "speed_samples": [[c, round(r, 3), round(s, 3)] for c, r, s in samples],
    })
    save_config(cfg, out_path)
    print(f"\n{'=' * 68}")
    print(f"wrote {out_path}")
    print(f"{'=' * 68}")
    for k in ("channels", "signs", "encoder_signs", "counts_per_rev",
              "counts_per_radps", "max_wheel_radps", "max_speed_counts"):
        print(f"  {k}: {cfg[k]}")
    print("\nNext: bench test with the tracks still in the air (validation ladder "
          "step 1), then the open-floor drive.")
    return cfg


def main() -> int:
    try:
        run()
    except Abort as e:
        print(f"\nCALIBRATION STOPPED: {e}")
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted; motors stopped")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
