"""measure_steering_response.py - the pure logic, without a robot attached.

The script itself needs a motor board, so nothing here drives anything. What
IS testable is the arithmetic and the verdict, and both have already been
wrong once: the first version of `summarise_c` reported a uniform 55%
shortfall as "THE DEADBAND IS REAL", which is the wrong fault with the wrong
fix behind it.

WHY THAT MATTERS ENOUGH TO TEST. A deadband is RATE DEPENDENT - slow
commands fall short, fast ones do not - and is modelled by
S.STICTION_FRAC. A uniform shortfall at every rate is a GAIN error or track
SLIP, and STICTION_FRAC cannot model it at all. A bench script that
confuses them sends the next session to change the wrong constant, which is
CLAUDE.md 16.7's whole lesson arriving through the tooling instead of
through a drive log.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sim"))

_spec = importlib.util.spec_from_file_location(
    "msr", os.path.join(ROOT, "measure_steering_response.py"))
MSR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MSR)
S = MSR.S

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


class FakeBoard:
    """Cumulative encoder counts, four channels, exactly like the real one."""

    def __init__(self):
        self.c = [0, 0, 0, 0]

    def read_encoders(self):
        return list(self.c)


def _rows(deliver, enc_over_tape=1.0, pose_over_tape=None, direction=True):
    out = []
    for w in (0.10, 0.20, 0.32, 0.50, 1.00):
        nom = math.degrees(w * min(math.radians(90) / w, 25.0))
        got = nom * deliver(w)
        r = {"w_cmd_radps": w, "seconds": 0.0, "nominal_deg": round(nom, 1),
             "measured_deg": round(got, 1),
             "encoder_deg": round(got * enc_over_tape, 1),
             "turned_commanded_direction": direction,
             "delivered": round(got / nom, 3)}
        if pose_over_tape is not None:
            r["pose_deg"] = round(got * pose_over_tape, 1)
        out.append(r)
    return out


# --------------------------------------------------------------------------
# 1. the encoder arithmetic round-trips
# --------------------------------------------------------------------------

def test_encoder_math():
    print("\n1. cumulative counts -> implied chassis yaw")
    cfg = json.load(open(os.path.join(ROOT, "tank_hw_config.json")))
    b = FakeBoard()
    worst = 0.0
    for w, t in ((0.10, 15.7), (0.32, 4.9), (1.00, 1.57), (2.00, 0.79)):
        b.c = [0, 0, 0, 0]
        a0 = MSR._wheel_angles(b, cfg)
        # a PERFECT pivot: each wheel turns w*t/(2*YAW_GAIN) rad, opposite ways
        dth = w * t / (2 * S.YAW_GAIN)
        cpr, ch = cfg["counts_per_rev"], cfg["channels"]
        b.c[ch["right"]] = int(round(+dth / (2 * math.pi) * cpr))
        b.c[ch["left"]] = int(round(-dth / (2 * math.pi) * cpr))
        a1 = MSR._wheel_angles(b, cfg)
        yaw = math.degrees(S.YAW_GAIN * ((a1["right"] - a0["right"])
                                         - (a1["left"] - a0["left"])))
        worst = max(worst, abs(yaw - math.degrees(w * t)))
    check("a perfect pivot round-trips through the encoder maths",
          worst < 0.1,
          f"worst error {worst:.3f} deg - integer count quantisation only")

    # the signs and the channel map must both be honoured, or a left turn
    # reads as a right one and the direction check below is meaningless
    b.c = [0, 0, 0, 0]
    a0 = MSR._wheel_angles(b, cfg)
    b.c[cfg["channels"]["right"]] = 1000
    a1 = MSR._wheel_angles(b, cfg)
    check("the channel map is honoured - ch0 is the RIGHT track",
          a1["right"] - a0["right"] > 0.0
          and abs(a1["left"] - a0["left"]) < 1e-9,
          "moving ch0 must move the right wheel and only the right wheel")


# --------------------------------------------------------------------------
# 2. the verdict tells the three faults apart
# --------------------------------------------------------------------------

def test_verdicts():
    print("\n2. deadband, gain error and slip are DIFFERENT verdicts")
    import io
    import contextlib

    def verdict(rows):
        with contextlib.redirect_stdout(io.StringIO()):
            return MSR.summarise_c(rows)

    v = verdict(_rows(lambda w: 0.30 if w < 0.317 else 1.0))
    check("rate-dependent shortfall reads as a DEADBAND",
          v["verdict"] == "deadband"
          and abs(v["floor_delivered"] - 0.30) < 0.02
          and abs(v["knee_w_radps"] - 0.32) < 1e-6,
          f"knee {v.get('knee_w_radps')} rad/s, floor "
          f"{v.get('floor_delivered')}")
    check("and it says whether that floor is inside the training range",
          v["floor_inside_training_range"] is True,
          f"0.30 against RAND_STICTION_FRAC {S.RAND_STICTION_FRAC}")

    v = verdict(_rows(lambda w: 0.55, enc_over_tape=1 / 0.55))
    check("a UNIFORM shortfall is NOT reported as a deadband",
          v["verdict"] == "uniform_shortfall",
          "every rate short by the same amount is a gain error or slip, and "
          "STICTION_FRAC cannot model either")
    check("and with the encoders disagreeing with the tape it is named SLIP",
          v["encoder_over_tape"] > 1.5,
          f"encoders/tape {v['encoder_over_tape']} - the wheels turned and "
          f"the tank did not")

    v = verdict(_rows(lambda w: 0.72, enc_over_tape=1.0))
    check("the same uniform shortfall with the encoders AGREEING is a gain "
          "error, not slip",
          v["verdict"] == "uniform_shortfall"
          and 0.85 <= v["encoder_over_tape"] <= 1.15,
          f"encoders/tape {v['encoder_over_tape']} - the wheels are short too")

    v = verdict(_rows(lambda w: 1.0))
    check("a tank that turns what it is told reads CLEAN",
          v["verdict"] == "clean")

    v = verdict(_rows(lambda w: 1.0, direction=False))
    check("a turn in the wrong direction is flagged whatever else passed",
          v.get("wrong_direction") is True,
          "a sign error must never be summarised as a clean result")


# --------------------------------------------------------------------------
# 3. the trial plan is sane
# --------------------------------------------------------------------------

def test_plan():
    print("\n3. the default trial plan straddles the modelled deadband")
    rates = [float(r) for r in "0.10,0.20,0.32,0.50,1.00".split(",")]
    knee = 3 / S.COUNTS_PER_RADPS * 2 * S.YAW_GAIN
    below = [r for r in rates if r < knee]
    above = [r for r in rates if r >= knee]
    check("there are trials on BOTH sides of the modelled knee",
          len(below) >= 2 and len(above) >= 2,
          f"knee {knee:.3f} rad/s: {len(below)} below, {len(above)} above - "
          f"one side alone cannot tell a deadband from a gain error")
    worst = max(min(math.radians(90) / w, 25.0) for w in rates)
    check("no single trial runs longer than the cap",
          worst <= 25.0 + 1e-9, f"slowest trial {worst:.1f} s")
    over = [w for w in rates
            if math.degrees(w * min(math.radians(90) / w, 25.0)) > 180.0]
    check("no trial asks for more than 180 deg, which a protractor cannot "
          "read unambiguously",
          not over, f"{len(over)} trials over 180 deg")


def main():
    print("=" * 74)
    print("measure_steering_response.py - arithmetic and verdict, no robot")
    print("=" * 74)
    test_encoder_math()
    test_verdicts()
    test_plan()
    print("\n" + "=" * 74)
    if FAILED:
        print(f"FAILED: {len(FAILED)} check(s)")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
