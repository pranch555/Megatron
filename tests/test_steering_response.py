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
    """Synthetic trials. `expect_deg` is the QUANTISED command, which is the
    denominator the real script uses - scoring against the raw command folds
    up to 6% of integer rounding into the answer."""
    out = []
    for w in (0.10, 0.20, 0.32, 0.50, 1.00):
        dur = min(math.radians(90) / w, 25.0)
        counts = round(w / (2 * S.YAW_GAIN) * S.COUNTS_PER_RADPS)
        w_real = 2 * S.YAW_GAIN * (counts / S.COUNTS_PER_RADPS)
        expect = math.degrees(w_real * dur)
        got = expect * deliver(w)
        r = {"w_cmd_radps": w, "seconds": round(dur, 2), "counts": counts,
             "nominal_deg": round(math.degrees(w * dur), 1),
             "expect_deg": round(expect, 1),
             "measured_deg": round(got, 1),
             "encoder_deg": round(got * enc_over_tape, 1),
             "turned_commanded_direction": direction,
             "delivered": round(got / expect, 3),
             "delivered_enc": round(got * enc_over_tape / expect, 3)}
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

    v = verdict(_rows(lambda w: 0.60 if w < 0.317 else 1.0))
    check("rate-dependent shortfall reads as a DEADBAND",
          v["verdict"] == "deadband"
          and abs(v["floor_delivered"] - 0.60) < 0.02
          and abs(v["knee_w_radps"] - 0.32) < 1e-6,
          f"knee {v.get('knee_w_radps')} rad/s, floor "
          f"{v.get('floor_delivered')}")
    check("and it says whether that floor is inside the training range",
          v["floor_inside_training_range"] is True,
          f"0.60 against RAND_STICTION_FRAC {S.RAND_STICTION_FRAC}")
    v = verdict(_rows(lambda w: 0.20 if w < 0.317 else 1.0))
    check("a floor OUTSIDE the randomised range is called out, because a "
          "range that excludes reality trains against a machine that does "
          "not exist",
          v["floor_inside_training_range"] is False,
          f"0.20 against {S.RAND_STICTION_FRAC}")

    # THE CASE THAT WAS GOT WRONG ON THE REAL BENCH RUN, 2026-08-23. One low
    # reading among five, with a 110% reading beside it, was reported as a
    # deadband. A deadband is rate dependent and cannot over-deliver, so
    # this has to come back as scatter, not as a fault to go and fix.
    noisy = {0.10: 1.00, 0.20: 1.10, 0.32: 1.00, 0.50: 0.74, 1.00: 0.97}
    v = verdict(_rows(lambda w: noisy[w]))
    check("an unordered mix of high and low readings is SCATTER, not a "
          "deadband",
          v["verdict"] == "scatter",
          "one short row beside an over-delivering one is measurement "
          "noise; the first version of this script called it a deadband")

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


# --------------------------------------------------------------------------
# 4. measure_dead_zone.py - the verdict, which has three ways to be wrong
# --------------------------------------------------------------------------

def test_dead_zone_verdict():
    print("\n4. the dead-zone verdict tells the mechanisms apart")

    import io
    import contextlib
    src = open(os.path.join(ROOT, "measure_dead_zone.py")).read()
    i = src.index("        by_h, by_b = {}, {}")
    j = src.index('    with open(OUT, "w") as f:')
    body = src[i:j]

    def verdict(rows):
        buf = io.StringIO()
        g = {"rows": rows, "print": lambda *a, **k: print(*a, **k, file=buf),
             "math": math}
        exec("if rows:\n" + "\n".join("    " + l for l in body.splitlines()), g)
        # NORMALISE WHITESPACE before matching. The script wraps its verdict
        # across several print() calls, so a phrase like "true sensor minimum
        # range" is split by a newline and indentation and a naive `in` test
        # misses it. That is a test bug, and it read as a verdict bug.
        return " ".join(buf.getvalue().split())

    def sweep(blind_fn, heights, bearings,
              ladder=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                      0.40, 0.55, 0.80, 1.10)):
        """A REALISTIC sweep: a ladder of ranges at each height and bearing,
        with `seen` decided by the model under test.

        The ladder must BRACKET the boundary - some placements seen, some
        not. A fixture where everything is seen measures where the boundary
        is NOT, and the script now refuses such a run outright. That refusal
        is why this helper exists: the first fixtures here were all-seen, and
        they were the same mistake the bench run made.
        """
        rows = []
        for h in heights:
            for b in bearings:
                lim = blind_fn(h, b)
                for r in ladder:
                    rows.append({"object_height_m": h, "bearing_deg": b,
                                 "range_from_sensor_m": r,
                                 "closest_in_band_m": r,
                                 "seen": r >= lim})
        return rows

    # the two physical models, as blind-radius functions
    RIM = {0.0: 0.045, 90.0: 0.0953, 180.0: 0.225}

    def deck(h, b):
        return (RIM[min(RIM, key=lambda k: abs(k - abs(b)))]
                * (0.2805 - h) / 0.0315)

    def tilt(h, b):
        return (0.249 - h) / math.tan(math.radians(29.719))

    # deck-edge occlusion: the rim is 0.045 / 0.0953 / 0.225 m from the
    # sensor, so the profile is 1.0 / 2.1 / 5.0 and it is parameter-free
    out = verdict(sweep(deck, (0.07, 0.18), (0, 90, 180)))
    check("bearing-dependent 1.0/2.1/5.0 reads as DECK EDGE",
          "DECK EDGE" in out and "WORSE THAN 0.36" in out,
          "and it says the rear is worse, not better - the opposite of what "
          "lowering the constant assumes")

    out = verdict(sweep(tilt, (0.07, 0.18), (0, 90, 180)))
    check("bearing-INdependent reads as BEAM TILT",
          "BEAM TILT" in out and "DECK EDGE" not in out.split("->")[-1])

    # THE TRAP. A live FAST-LIO `blind: 0.3` rises with object height where
    # the geometry falls, so it flattens the curve and mimics a sensor
    # minimum range. Reporting that as "honest" would be the wrong answer to
    # the exact question this script exists to settle.
    out = verdict(sweep(lambda h, b: 0.28, (0.07, 0.18, 0.25), (0,)))
    check("a FLAT curve at 0.21-0.30 m is flagged as a possible `blind` cut, "
          "not reported as a sensor minimum",
          "blind" in out and "/unilidar/cloud" in out
          and "true sensor minimum" not in out,
          "a software cut RISES with height where geometry FALLS; they cross "
          "at 0.11 m, so flat is exactly what it fakes")

    out = verdict(sweep(lambda h, b: 0.06, (0.07, 0.18, 0.25), (0,)))
    check("but a flat curve well inside that window IS a sensor minimum",
          "true sensor minimum" in out)

    # the bug that made a clean deck-edge dataset read as ambiguous
    out = verdict(sweep(deck, (0.18,), (0, 90, 180))
                  + sweep(deck, (0.07,), (0,)))
    check("the bearing comparison holds HEIGHT CONSTANT",
          "DECK EDGE" in out,
          "mixing heights across bearings moves the radius 6x on its own and "
          "swamps the 5x the test is looking for")

    out = verdict(sweep(deck, (0.07, 0.18), (0,)))
    check("with no bearing sweep it says so rather than guessing",
          "NO BEARING SWEEP" in out)

    # THE FAILURE THAT ACTUALLY HAPPENED AT THE BENCH, 2026-08-23. Every
    # placement was made at ONE range with the object touching the tank, two
    # heights 2 cm apart, and nothing ever failed to be seen. The script
    # printed a confident "BEAM TILT, bearing independent". It had measured
    # nothing: "the closest range at which it was still seen" is only
    # meaningful if some ranges FAILED.
    def Rc(h, b, r, c):
        return {"seen": True, "object_height_m": h, "bearing_deg": b,
                "range_from_sensor_m": r, "closest_in_band_m": c}

    out = verdict([Rc(.18, 0, .045, .504), Rc(.18, 90, .045, .936),
                   Rc(.16, 0, .045, .529), Rc(.16, 90, .045, .938)])
    check("a run at ONE range with no misses is REFUSED, not summarised",
          "CANNOT SUPPORT A VERDICT" in out
          and "BEAM TILT" not in out and "DECK EDGE" not in out,
          "every placement seen at one range measures where the boundary is "
          "not, which is not where it is")
    check("and it names each reason",
          "only 1 distinct range" in out
          and "never bracketed" in out
          and "differ by only 2 cm" in out)
    check("while still reporting the one number that IS meaningful",
          "0.504" in out and "1.86x" in out,
          "the closest in-band return needs no sweep to mean something")

    # a proper sweep, with the boundary bracketed, must still conclude
    out = verdict(sweep(tilt, (0.05, 0.20), (0,)))
    check("a real sweep with misses in it is NOT refused",
          "CANNOT SUPPORT A VERDICT" not in out
          and "FUNCTION OF HEIGHT" in out)


def main():
    print("=" * 74)
    print("bench scripts - arithmetic and verdicts, no robot attached")
    print("=" * 74)
    test_encoder_math()
    test_verdicts()
    test_plan()
    test_dead_zone_verdict()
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
