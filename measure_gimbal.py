"""measure_gimbal.py - REALSENSE_PLAN 14 step 1, the gimbal bench gate.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_gimbal.py --port /dev/ttyUSB0

    # every phase, and the one that needs a human watching the camera
    /mnt/ssd/tank_venv/bin/python measure_gimbal.py --port /dev/ttyUSB0 --phase afbcs

    # exercise the verdict logic with no hardware at all
    /mnt/ssd/tank_venv/bin/python measure_gimbal.py --self-test

REALSENSE_PLAN section 14 sets the gate in one line:

    "commanded vs READ-BACK at 6 positions BOTH directions; latency, settle,
     backlash; tilt limits vs 11.1's table"

and 2.2 says why the latency number in particular is worth the bench time:

    "measure the feedback rate and the command-to-motion latency. That one
     number decides whether frames captured while the gimbal is moving can be
     coloured at all, or only frames captured while it is parked."

-- THE PHASES -----------------------------------------------------------------

    A  FEEDBACK      how often the board reports, and how steady that is
    F  SIGNS         which way it physically turns. A HUMAN answers this one
    B  POSITIONS     6 angles per axis, approached from BOTH directions
    C  LATENCY       command to first motion, and settle after a big slew
    S  LIMITS        where the read-back stops tracking, vs 11.1's table

-- THIS SCRIPT IS ALLOWED TO SAY IT DOES NOT KNOW -----------------------------

CLAUDE.md 17.10b cost a session to this exact class of mistake. A bench script
reported "A DEADBAND, and it is real at the CHASSIS... as little as 78%" off
one low row among five while the row beside it read 117%, and the rule that
came out of it is the one this file is built around:

    "A bench script that cannot tell a deadband from measurement noise sends
     the next session to change the wrong constant. Test the VERDICT, not just
     the arithmetic."

and CLAUDE.md 20.1b, one level further out:

    "a diagnostic that can only ever answer, answers wrongly. Make it able to
     say NO VERDICT, and make it say WHY."

So every verdict here is a pure function of the rows, every one of them can
return `no_verdict` with a reason, and `tests/test_gimbal_driver.py` groups 13
to 16 drive them with SYNTHETIC data whose right answer is known - including
the cases where the right answer is "not enough evidence".

Three faults live in the position table and they want three different fixes,
so they must not be reported alike:

    BACKLASH   the two approach directions disagree, SIGN-CONSISTENTLY, by
               more than the repeat scatter. That sign consistency IS the
               discriminator: noise cannot prefer a direction.
    GAIN       both directions agree, and the fitted slope is not 1
    OFFSET     both directions agree, slope is 1, intercept is not 0
    NOISE      the differences are large but not sign-consistent
    NO VERDICT too few points, or an effect smaller than its own scatter

A single reading can never produce any of the first four. `--repeats` defaults
to 2 so the scatter is MEASURED rather than assumed, and an effect that does
not clear its own scatter is reported as no verdict rather than as a finding.

-- WHAT IT WRITES -------------------------------------------------------------

`tank_gimbal_calib.json`, in the shape `gimbal.load_calibration` reads, which
REFUSES an unknown key on purpose. The limits half goes at the top level as
`gimbal.GimbalLimits` fields; the transport timing the DRIVER needs goes under
`driver`, because a feedback rate is not a limit.

NOTHING IN THIS FILE HAS BEEN RUN AGAINST A GIMBAL. It is written against the
board's own firmware source (see gimbal_driver's PROTOCOL block) and against a
simulated board in the test suite. First contact will find something.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gimbal_driver as GD                                    # noqa: E402

try:
    import gimbal as G                                        # noqa: E402
except Exception:                                             # noqa: BLE001
    G = None

CALIB_PATH = os.path.join(HERE, "tank_gimbal_calib.json")

# The colour budget, DERIVED rather than chosen. An angular error `e` at range
# `R` displaces a coloured point by R*e, and a point that moves less than one
# voxel cannot land in the wrong voxel:
#
#     e_max = VOXEL_M / MAX_RANGE_M
#
# evaluated at the FURTHEST range the fusion colours, because that is where the
# same angle costs the most. Both constants are imported, never typed, so a
# change to either moves this with it.
try:
    from cloud_map import VOXEL_M as _VOXEL_M                  # noqa: E402
except Exception:                                             # noqa: BLE001
    _VOXEL_M = 0.04
try:
    from colour_fusion import MAX_RANGE_M as _MAX_RANGE_M      # noqa: E402
except Exception:                                             # noqa: BLE001
    _MAX_RANGE_M = 6.0

ANGLE_BUDGET_DEG = math.degrees(_VOXEL_M / _MAX_RANGE_M)

# How many feedback frames phase A needs before it will report a rate. Fewer
# than this and the reported Hz is one or two gaps, which is a draw and not a
# measurement - CLAUDE.md 23.4 is a 311 ms "finding" that rested on a single
# usable segment and evaporated when the publish rate was simply counted.
MIN_FEEDBACK_FRAMES = 30

# Phase B needs both approach directions at every position, and at least this
# many positions, or a slope fit is being read off too short a lever arm -
# CLAUDE.md 16.2: "do not read an intercept off a short lever arm and call it
# a measurement".
MIN_POSITIONS = 4


# ===========================================================================
# THE VERDICTS. Pure functions of rows, so the tests can drive them.
# ===========================================================================

def _mean(v: Sequence[float]) -> float:
    return sum(v) / len(v) if v else 0.0


def _sd(v: Sequence[float]) -> float:
    if len(v) < 2:
        return 0.0
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _fit(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Least squares y = a*x + b. Returns (slope, intercept, rms residual)."""
    n = len(xs)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return float("nan"), float("nan"), float("nan")
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b = my - a * mx
    rms = math.sqrt(sum((y - (a * x + b)) ** 2 for x, y in zip(xs, ys)) / n)
    return a, b, rms


def feedback_verdict(gaps_s: Sequence[float]) -> Dict[str, Any]:
    """Phase A. How fast does the board report, and how steady is it?

    NO VERDICT under MIN_FEEDBACK_FRAMES gaps. A rate off two samples is a
    draw from a distribution nobody has looked at.
    """
    if len(gaps_s) < MIN_FEEDBACK_FRAMES:
        return {"verdict": "no_verdict",
                "why": f"only {len(gaps_s)} feedback gaps, need "
                       f"{MIN_FEEDBACK_FRAMES}. A rate off a handful of "
                       f"samples is a draw, not a measurement",
                "frames": len(gaps_s)}
    ordered = sorted(gaps_s)
    med = ordered[len(ordered) // 2]
    p90 = ordered[min(len(ordered) - 1, int(0.90 * len(ordered)))]
    worst = ordered[-1]
    hz = 1.0 / med if med > 0 else float("inf")
    # A stream whose p90 is more than 3x its median is not a rate, it is a
    # rate plus stalls, and sizing a staleness window off the median would
    # then trip on healthy traffic. CLAUDE.md 17.6 is that bug: the odom
    # watchdog sat at 0.15 s against a p90 gap of 0.168 s and zeroed the
    # wheels on 17.5% of one drive.
    steady = p90 <= 3.0 * med
    return {"verdict": "steady" if steady else "bursty",
            "feedback_hz": round(hz, 2),
            "median_gap_s": round(med, 5),
            "p90_gap_s": round(p90, 5),
            "max_gap_s": round(worst, 5),
            "frames": len(gaps_s),
            "why": ("gaps are regular; three periods is a safe staleness "
                    "window" if steady else
                    "p90 gap is over 3x the median, so this is a rate PLUS "
                    "stalls. Size the staleness window off the p90, not the "
                    "median, or a healthy stream trips it")}


def position_verdict(rows: Sequence[Dict[str, Any]],
                     quant_deg: float = GD.POS_QUANT_DEG) -> Dict[str, Any]:
    """Phase B. Backlash vs gain vs offset vs noise, off commanded/read rows.

    Each row is {"commanded": deg, "up": [reads...], "down": [reads...]},
    where "up" was approached from below and "down" from above.

    THE DISCRIMINATOR IS SIGN CONSISTENCY, not size. Backlash is a mechanical
    lost-motion band: the servo always stops short of where it was heading, so
    the up-approach reads low and the down-approach reads high, AT EVERY
    POSITION. Noise of the same magnitude cannot prefer a direction, so it
    splits the signs roughly evenly. That is the whole test, and it is the
    reason both directions are commanded (REALSENSE_PLAN 2.2: "approached from
    BOTH directions so backlash shows up as a gap rather than as noise").
    """
    rows = [r for r in rows if r.get("up") and r.get("down")]
    if len(rows) < MIN_POSITIONS:
        return {"verdict": "no_verdict",
                "why": f"only {len(rows)} positions with both approach "
                       f"directions, need {MIN_POSITIONS}. A slope read off a "
                       f"short lever arm is not a measurement (CLAUDE.md 16.2)",
                "positions": len(rows)}

    repeats = min(len(r["up"]) for r in rows) + min(len(r["down"]) for r in rows)
    # THE SCATTER IS MEASURED WITHIN A DIRECTION, NEVER ACROSS BOTH. Pooling
    # the two columns folds the very gap being tested into the yardstick used
    # to judge it, so a real 1 deg backlash inflates its own noise floor and
    # scores as clean. This was caught by the self-test on the first run,
    # which is the whole argument for CLAUDE.md 17.10b's rule: test the
    # VERDICT against data whose answer you already know, not just the
    # arithmetic.
    scatter = max(quant_deg,
                  _mean([0.5 * (_sd(list(r["up"])) + _sd(list(r["down"])))
                         for r in rows]))
    # With one reading per direction there IS no scatter estimate, so every
    # effect below is unfalsifiable. Say so rather than reporting one.
    single = repeats < 4

    gaps = [_mean(r["down"]) - _mean(r["up"]) for r in rows]
    gap = _mean(gaps)                      # the signed backlash estimate
    gap_abs = _mean([abs(g) for g in gaps])  # how big the disagreement IS
    pos = sum(1 for g in gaps if g > scatter)
    neg = sum(1 for g in gaps if g < -scatter)
    consistent = (pos == 0 or neg == 0) and (pos + neg) >= max(2, len(rows) - 1)

    cmds = [float(r["commanded"]) for r in rows]
    reads = [_mean(list(r["up"]) + list(r["down"])) for r in rows]
    slope, intercept, resid = _fit(cmds, reads)

    out = {"positions": len(rows),
           "scatter_deg": round(scatter, 4),
           "gap_deg": round(gap, 4),
           "gap_abs_deg": round(gap_abs, 4),
           "gap_sign_consistent": bool(consistent),
           "slope": None if math.isnan(slope) else round(slope, 5),
           "intercept_deg": None if math.isnan(intercept) else round(intercept, 4),
           "residual_deg": None if math.isnan(resid) else round(resid, 4)}

    if single:
        out.update({"verdict": "no_verdict",
                    "why": "one reading per direction, so there is no scatter "
                           "to compare an effect against. Re-run with "
                           "--repeats 2 or more"})
        return out

    if consistent and gap_abs > 2.0 * scatter:
        out.update({"verdict": "backlash",
                    "backlash_deg": round(gap_abs, 4),
                    "why": f"the two approach directions disagree by "
                           f"{gap_abs:.3f} deg with the SAME sign at "
                           f"{max(pos, neg)} of {len(rows)} positions, against "
                           f"a repeat scatter of {scatter:.3f} deg. Noise "
                           f"cannot prefer a direction"})
        return out

    # Big disagreement, no preferred direction. `gap_abs` rather than
    # `abs(gap)` is the whole point here: signed gaps that alternate average
    # to zero, so testing the mean would call an axis with 1 deg of random
    # slop "clean". The MAGNITUDE is what is large; the SIGN is what is
    # inconsistent, and those are two separate statistics.
    if gap_abs > 2.0 * scatter:
        out.update({"verdict": "noise",
                    "why": f"the directions differ by {gap_abs:.3f} deg but "
                           f"the sign flips ({pos} up-high, {neg} down-high), "
                           f"and backlash cannot change sign with position. "
                           f"Read it as scatter and raise --repeats"})
        return out

    if not math.isnan(slope) and abs(slope - 1.0) > 0.02 and resid < 2.0 * scatter:
        out.update({"verdict": "gain",
                    "why": f"both directions agree, so this is not backlash, "
                           f"but the read-back tracks the command at slope "
                           f"{slope:.4f} on a clean line (residual "
                           f"{resid:.3f} deg). That is a SCALE error in the "
                           f"tick mapping, not lost motion"})
        return out

    if not math.isnan(intercept) and abs(intercept) > 2.0 * scatter:
        out.update({"verdict": "offset",
                    "why": f"slope is {slope:.4f} and the whole axis is "
                           f"shifted by {intercept:+.3f} deg. That is a ZERO "
                           f"offset - the servo horn is not where the firmware "
                           f"thinks 2047 ticks is. It is a calibration "
                           f"constant, not a fault"})
        return out

    out.update({"verdict": "clean",
                "why": f"both directions agree to within {2.0 * scatter:.3f} "
                       f"deg, slope {slope:.4f}, offset {intercept:+.3f} deg. "
                       f"Nothing here needs modelling"})
    return out


def latency_verdict(latency_s: Optional[float], settle_s: Optional[float],
                    feedback_hz: Optional[float], slew_dps: Optional[float],
                    budget_deg: float = ANGLE_BUDGET_DEG) -> Dict[str, Any]:
    """Phase C, and this is the one REALSENSE_PLAN 2.2 says the bench is for.

    "That one number decides whether frames captured while the gimbal is
     moving can be coloured at all, or only frames captured while it is
     parked."

    The colouring question is not really about the latency, it is about how
    STALE the angle is when a frame is fused. An angle that is `age` seconds
    old, while the gimbal turns at `rate`, is wrong by `rate * age`, and an
    angular error `e` at range R moves a coloured point by R*e. So the frame
    can be coloured while moving if

        rate * age  <=  VOXEL_M / MAX_RANGE_M          (= budget_deg)

    which rearranges to a MAXIMUM SLEW RATE at which moving frames are still
    worth colouring. That is the number this prints, and it is derived from
    the cloud's own voxel size and the fusion's own range, not chosen.

    The age is one feedback period: worst case the newest angle was reported
    just before the shutter and the next one has not arrived yet.
    """
    if not latency_s or not feedback_hz or feedback_hz <= 0:
        return {"verdict": "no_verdict",
                "why": "phase C needs both a latency and a feedback rate; one "
                       "of them is missing, so no colouring rule can be "
                       "derived"}
    age_s = 1.0 / feedback_hz
    max_rate_dps = budget_deg / age_s
    out = {"latency_s": round(latency_s, 4),
           "settle_s": None if settle_s is None else round(settle_s, 4),
           "angle_budget_deg": round(budget_deg, 4),
           "feedback_age_s": round(age_s, 4),
           "colour_while_slewing_below_dps": round(max_rate_dps, 2)}
    if slew_dps and slew_dps > 0:
        out["measured_slew_dps"] = round(slew_dps, 2)
        if slew_dps <= max_rate_dps:
            out.update({"verdict": "colour_while_moving",
                        "why": f"at {slew_dps:.0f} deg/s a {age_s * 1e3:.0f} ms "
                               f"old angle is wrong by "
                               f"{slew_dps * age_s:.3f} deg, inside the "
                               f"{budget_deg:.3f} deg that keeps a point at "
                               f"{_MAX_RANGE_M:.0f} m inside one "
                               f"{_VOXEL_M * 100:.0f} cm voxel. Frames taken "
                               f"mid-sweep can be coloured"})
        else:
            out.update({"verdict": "park_to_colour",
                        "why": f"at {slew_dps:.0f} deg/s a {age_s * 1e3:.0f} ms "
                               f"old angle is wrong by "
                               f"{slew_dps * age_s:.3f} deg, which is "
                               f"{slew_dps * age_s / budget_deg:.1f}x the "
                               f"budget. Either colour only parked frames, or "
                               f"cap the sweep at "
                               f"{max_rate_dps:.0f} deg/s"})
    else:
        out.update({"verdict": "no_verdict",
                    "why": "no slew rate was measured, so there is nothing to "
                           "compare the budget against"})
    return out


def limit_verdict(reached: Dict[str, float],
                  clamp_limited: Optional[Dict[str, bool]] = None
                  ) -> Dict[str, Any]:
    """Phase S. The measured travel against REALSENSE_PLAN 11.1's table.

    11.1: "A tilt range of about -25 to +65 degrees covers floor to 1.5 m at
    the standoff distances this mission uses. Measure the gimbal's actual
    limits at bench step 1 and check them against this table before assuming a
    height is reachable."

    That range is UP-positive; this file is DOWN-positive throughout, so the
    requirement is -65 (looking up) to +25 (looking down). It is not typed
    twice: it is read from `gimbal.TILT_MIN_DEG` / `TILT_MAX_DEG`, which carry
    that negation with the derivation written beside it.
    """
    need_lo = G.TILT_MIN_DEG if G is not None else -65.0
    need_hi = G.TILT_MAX_DEG if G is not None else +25.0
    lo = reached.get("tilt_min_deg")
    hi = reached.get("tilt_max_deg")
    if lo is None or hi is None:
        return {"verdict": "no_verdict",
                "why": "phase S did not reach both tilt stops"}
    # THE TOLERANCE IS THE SERVO'S OWN RESOLUTION, not zero.
    #
    # A servo commanded to the clamp stops one or two quantisation steps
    # short of it, because 0.0879 deg is the smallest angle the board can
    # express at all. Against a 1e-6 tolerance that reads as a shortfall:
    # this bench reached -64.879 against -65.0 and reported "Heights in
    # 11.1's table are NOT reachable and the tour must not plan for them"
    # over 0.12 deg, which is 1.4 counts. A verdict that alarms on the
    # hardware working is CLAUDE.md 16.12's false alarm - people learn to
    # ignore it - so the band is 4 counts, the same one `set_target` calls
    # arrived, and an end that merely sat against the CLAMP is not short at
    # all: nothing was found there to be short of.
    cl = clamp_limited or {}
    tol = 4.0 * GD.POS_QUANT_DEG
    lo_short = (lo > need_lo + tol) and not cl.get("tilt_min_deg", False)
    hi_short = (hi < need_hi - tol) and not cl.get("tilt_max_deg", False)
    ok = not (lo_short or hi_short)
    short = []
    if lo_short:
        short.append(f"looking UP: reached {-lo:.1f} deg, 11.1 wants "
                     f"{-need_lo:.1f}")
    if hi_short:
        short.append(f"looking DOWN: reached {hi:.1f} deg, 11.1 wants "
                     f"{need_hi:.1f}")
    return {"verdict": "covers_11_1" if ok else "short_of_11_1",
            "tilt_min_deg": round(lo, 3), "tilt_max_deg": round(hi, 3),
            "needed_min_deg": need_lo, "needed_max_deg": need_hi,
            "why": ("the measured travel covers REALSENSE_PLAN 11.1's table, "
                    "so every target height in it is reachable" if ok else
                    "; ".join(short) + ". Heights in 11.1's table beyond that "
                    "are NOT reachable and the tour must not plan for them")}


# ===========================================================================
# THE PHASES. Everything below here touches hardware.
# ===========================================================================

def _wait(gim, seconds: float, sample: Optional[List] = None) -> None:
    """Poll the gimbal for `seconds`, optionally recording every new sample."""
    t_end = time.monotonic() + seconds
    last_ns = None
    while time.monotonic() < t_end:
        pan, tilt, t_ns = gim.read()
        if sample is not None and t_ns is not None and t_ns != last_ns:
            sample.append((time.monotonic(), pan, tilt, t_ns))
            last_ns = t_ns
        time.sleep(0.002)


def phase_a_feedback(gim, seconds: float) -> Dict[str, Any]:
    """How often the board reports, measured rather than believed."""
    print(f"\n  PHASE A - FEEDBACK RATE ({seconds:.0f} s)")
    samples: List = []
    _wait(gim, seconds, samples)
    gaps = [samples[i][0] - samples[i - 1][0] for i in range(1, len(samples))]
    out = feedback_verdict(gaps)
    print(f"    {len(samples)} frames, {out['verdict'].upper()}")
    if out["verdict"] != "no_verdict":
        print(f"    {out['feedback_hz']:.1f} Hz   median gap "
              f"{out['median_gap_s'] * 1e3:.1f} ms   p90 "
              f"{out['p90_gap_s'] * 1e3:.1f}   max "
              f"{out['max_gap_s'] * 1e3:.1f}")
    print(f"    {out['why']}")
    # WHAT THIS CANNOT MEASURE, said out loud. The board sends no timestamp,
    # so every angle is stamped when its LINE WAS PARSED, and the true
    # measurement is older by the serial transit plus the board's own sampling
    # delay. The transit is bounded: about 60 bytes at 115200 8N1 is
    # 60 * 10 / 115200 = 5.2 ms. The sampling delay is NOT bounded by anything
    # here and nobody has measured it.
    print("    NOTE: angles are stamped at PARSE time. Serial transit bounds "
          "one part of\n          the error at about 5 ms; the board's own "
          "sampling delay is unmeasured.")
    return out


def phase_f_signs(gim, magnitude: float, ask=input) -> Dict[str, Any]:
    """Which way does it physically turn? ONLY A HUMAN CAN ANSWER THIS.

    The firmware maps our angle to servo ticks and the read-back maps it back
    through the same arithmetic, so a convention flip flips BOTH and the table
    looks perfectly self-consistent. There is no instrument on this robot that
    can tell the difference. That is exactly the situation CLAUDE.md 17.10
    describes for the pivot test - "what is the point of the deadband curve -
    how about it turning in place a certain amount of degrees and asking me
    how much it turned" - and the answer is the same: put a human in the loop
    and let them referee.

    THIS IS THE ONE MEASUREMENT ON THIS BENCH WITH NO INSTRUMENT, and the
    precedent is CLAUDE.md 19.3: three instrumented versions of
    `measure_dead_zone.py` produced confident wrong answers in one evening,
    each from a different piece of cleverness, and what finally settled it was
    printing the raw distribution and letting a human look at it.

        "When three instrumented tests in a row disagree with the operator,
         stop writing tests. Print the raw distribution and let a human look
         at it. A verdict can be wrong in ways a histogram cannot."

    Pranav was right from driving the robot four separate times before that.
    Here there is not even a histogram to print: the question is which way a
    thing physically turned, and the only sensor for it is an eye.
    """
    print(f"\n  PHASE F - SIGN CONVENTION ({magnitude:.0f} deg each way)")
    print("    Stand behind the tank, looking the way it drives.")
    out: Dict[str, Any] = {}

    gim.park()
    time.sleep(0.5)
    gim.set_target(+magnitude, 0.0)
    ans = (ask(f"    Commanded pan {+magnitude:.0f} (this build expects the "
               f"camera to swing LEFT).\n    Did it go LEFT? [y/n] ")
           or "").strip().lower()
    out["pan_sign"] = GD.PAN_SIGN if ans.startswith("y") else -GD.PAN_SIGN
    gim.park()
    time.sleep(0.5)
    gim.set_target(0.0, +magnitude)
    ans = (ask(f"    Commanded tilt {+magnitude:.0f} (this build expects the "
               f"camera to look DOWN).\n    Did it look DOWN? [y/n] ")
           or "").strip().lower()
    out["tilt_sign"] = GD.TILT_SIGN if ans.startswith("y") else -GD.TILT_SIGN
    gim.park()
    for k, v in out.items():
        flipped = "" if v == getattr(GD, k.upper()) else "   <- FLIPPED"
        print(f"    {k} {v:+.0f}{flipped}")
    if out["pan_sign"] != GD.PAN_SIGN or out["tilt_sign"] != GD.TILT_SIGN:
        print("    A flipped sign is written to the calibration file and the "
              "driver picks it\n    up. gimbal_driver's SIGN block should be "
              "corrected too, so a machine with\n    no calibration file is "
              "not left with the wrong default.")
    return out


def _read_settled(gim, settle_s: float) -> Tuple[Optional[float], Optional[float]]:
    time.sleep(settle_s)
    pan, tilt, _ = gim.read()
    return pan, tilt


def phase_b_positions(gim, axis: str, targets: Sequence[float],
                      repeats: int, approach_deg: float,
                      settle_s: float) -> Dict[str, Any]:
    """6 positions, both approach directions, `repeats` times each.

    The approach is what makes the table mean anything: to reach a target from
    BELOW the servo is first driven `approach_deg` below it, and from ABOVE it
    is driven `approach_deg` above. A mechanical lost-motion band then shows up
    as a consistent gap between the two columns rather than as scatter within
    one (REALSENSE_PLAN 2.2).
    """
    print(f"\n  PHASE B - {axis.upper()}: {len(targets)} positions, both "
          f"directions, x{repeats}")
    rows: List[Dict[str, Any]] = []
    lo, hi = ((G.PAN_MIN_DEG, G.PAN_MAX_DEG) if axis == "pan"
              else (G.TILT_MIN_DEG, G.TILT_MAX_DEG)) if G is not None else (
        (GD.PAN_MIN_DEG, GD.PAN_MAX_DEG) if axis == "pan"
        else (GD.TILT_MIN_DEG, GD.TILT_MAX_DEG))

    def _go(v: float) -> None:
        if axis == "pan":
            gim.set_target(v, 0.0)
        else:
            gim.set_target(0.0, v)

    def _get() -> Optional[float]:
        pan, tilt = _read_settled(gim, settle_s)
        return pan if axis == "pan" else tilt

    for want in targets:
        row: Dict[str, Any] = {"commanded": float(want), "up": [], "down": []}
        for _ in range(repeats):
            _go(max(lo, want - approach_deg))     # approach from BELOW
            _go(want)
            v = _get()
            if v is not None:
                row["up"].append(v)
            _go(min(hi, want + approach_deg))     # approach from ABOVE
            _go(want)
            v = _get()
            if v is not None:
                row["down"].append(v)
        rows.append(row)
        u, d = _mean(row["up"]), _mean(row["down"])
        print(f"    {want:+8.1f}   up {u:+8.2f}   down {d:+8.2f}   "
              f"gap {d - u:+7.3f}")
    out = position_verdict(rows)
    print(f"    {out['verdict'].upper()}: {out['why']}")
    out["rows"] = rows
    return out


def phase_c_latency(gim, axis: str, a_deg: float, b_deg: float,
                    settle_s: float, noise_deg: float) -> Dict[str, Any]:
    """Command to first motion, peak slew, and settle after a big slew."""
    print(f"\n  PHASE C - LATENCY AND SETTLE ({axis} {a_deg:+.0f} -> "
          f"{b_deg:+.0f})")

    def _go(v: float, confirm: bool = True) -> None:
        if axis == "pan":
            gim.set_target(v, 0.0, confirm=confirm)
        else:
            gim.set_target(0.0, v, confirm=confirm)

    _go(a_deg)
    time.sleep(settle_s)
    start_pan, start_tilt, _ = gim.read()
    start = start_pan if axis == "pan" else start_tilt
    if start is None:
        print("    NO VERDICT: no read-back at the start pose")
        return {"verdict": "no_verdict",
                "why": "the board reported no angle at the start pose"}

    samples: List = []
    t0 = time.monotonic()
    _go(b_deg, confirm=False)
    _wait(gim, abs(b_deg - a_deg) / 30.0 + 2.0 * settle_s + 1.0, samples)

    # ONE ENTRY PER SAMPLE, ON THE AXIS BEING MOVED.
    #
    # This read `s[1 + idx]` over `s = [pan, tilt]`, so it took TILT while
    # slewing pan and ran off the end while slewing tilt. Measuring pan
    # latency against the stationary tilt channel is what produced the
    # `latency_s 0.0064` in the first real calibration file: not a fast
    # gimbal, a stopped axis whose hold-dither crossed the noise band on the
    # first sample. Written out longhand now, because the bug was invisible
    # inside a nested comprehension and an off-by-one in an axis index cannot
    # be seen by any test that only checks the number is a number.
    series = [(t - t0, pan if axis == "pan" else tilt)
              for (t, pan, tilt, _ns) in samples]
    series = [(t, v) for t, v in series if v is not None]
    if len(series) < 5:
        print("    NO VERDICT: too few samples during the slew")
        return {"verdict": "no_verdict",
                "why": f"only {len(series)} samples during the slew"}

    # LATENCY: the first sample that has moved further than the read noise.
    # Using the noise band rather than "any change" is the point - a single
    # quantisation step is not motion, and calling it motion would report a
    # latency of one feedback period on every board.
    # It must move TOWARD THE TARGET, by more than the noise band, and still
    # be beyond it on the NEXT sample. The first version tested `abs(v -
    # start)` against a single sample and got none of that right: a servo
    # holding position dithers, dither has no preferred direction, and one
    # stray reading is not a departure. On this gimbal that version reported
    # 0.0064 s against a measured 0.146 s, a factor of 23.
    #
    # AND THE ANSWER IS QUANTISED BY THE FEEDBACK PERIOD. The board reports
    # every `feedback_period_s`, so the true command-to-motion time lies in
    # `[latency - feedback_period_s, latency]`. `latency_verdict` is handed
    # the rate so it can say so, because a latency quoted finer than its own
    # sampling period is CLAUDE.md 13.6b's "number that reads as measured and
    # was not quite measured".
    sgn = 1.0 if b_deg > a_deg else -1.0
    thresh = max(3.0 * noise_deg, 4.0 * GD.POS_QUANT_DEG)
    latency = None
    for i in range(len(series) - 1):
        t, v = series[i]
        if (sgn * (v - start) > thresh
                and sgn * (series[i + 1][1] - start) > thresh):
            latency = t
            break

    # SLEW: the fastest sustained rate, taken as the median of the per-gap
    # rates over the middle of the move. The median rather than the max
    # because one short gap divides a quantisation step by nearly nothing and
    # reports an enormous rate - CLAUDE.md 15.8's exact arithmetic.
    rates = []
    for i in range(1, len(series)):
        dt = series[i][0] - series[i - 1][0]
        if dt > 0:
            rates.append(abs(series[i][1] - series[i - 1][1]) / dt)
    # p90 of the per-gap rates, NOT the median. The median answers "how fast
    # was it typically going", which over a trapezoidal profile is dominated
    # by the acceleration and deceleration ramps and understates the cruise
    # rate. The maximum is not usable either: one short gap divides a
    # quantisation step by nearly nothing and reports an enormous rate, which
    # is CLAUDE.md 15.8's arithmetic exactly. p90 sits on the plateau and no
    # single bad gap can set it.
    #
    # IT ALSO NEEDS A LONG ENOUGH MOVE, and that is not a detail. Measured on
    # this hardware 2026-09-07: a 50 deg tilt step reports 105.6 deg/s while
    # its full 88 deg travel reports 171.8, and a 90 deg pan step reports 189
    # while a 358 deg one reports 275.8. A servo that never reaches cruise
    # cannot tell you its cruise rate, so the caller passes the widest move
    # the axis has.
    moving = sorted(r for r in rates if r > 1.0)
    slew = moving[int(0.9 * (len(moving) - 1))] if moving else None

    # SETTLE: from the command, the first time it is inside the band and STAYS
    # there for the rest of the record. "Stays" matters: an overshoot passes
    # through the band on its way past.
    # THE ARRIVAL BAND MUST BE THE ONE THE DRIVER USES, not a tighter one.
    #
    # This was `max(noise_deg, 2 * POS_QUANT_DEG)` = 0.176 deg while phase B
    # computes the real arrival band from the read scatter AND the backlash
    # and gets 2.02 deg. So a servo that had genuinely stopped, 0.24 deg from
    # its commanded angle because of ~1.0 deg of backlash, never counted as
    # settled and phase C reported "settle not seen" on every run - leaving
    # `settle_s` at the 0.15 placeholder the handoff calls "the loosest of
    # these numbers". Two definitions of "arrived" in one tool is how a
    # measurement quietly never gets made.
    band = max(getattr(gim, "pos_tol_deg", 0.0),
               3.0 * noise_deg, 4.0 * GD.POS_QUANT_DEG)
    fb_hz = (gim.calib.get("feedback_hz")
             or (1.0 / gim.feedback_period_s))
    # SETTLE IS RINGING, NOT TRAVEL. Measured from the moment the angle FIRST
    # touches the arrival band to the moment it stays there, so a 356 deg slew
    # does not report its own flight time as settling. Timed from the command
    # it read 1.957 s on this gimbal, which would have gone into the contract
    # as `settle_s` and made every confirmed move wait two seconds - and would
    # have told the simulator the camera is unusable for 2 s after each sweep
    # leg. `gimbal.GimbalLimits.settle_s` is explicit that it means the wait
    # "after a large slew, before a frame's angles can be trusted".
    #
    # FLOORED AT ONE FEEDBACK PERIOD. This gimbal does not overshoot - the
    # traces rise monotonically into the band and stop - so the honest answer
    # is "no ringing resolvable", and the smallest interval the instrument can
    # resolve is its own sampling period. Reporting less would be a number
    # finer than the instrument, which is CLAUDE.md 13.6b.
    settle = None
    first_in = None
    for i, (t, v) in enumerate(series):
        if first_in is None and abs(v - b_deg) <= band:
            first_in = t
        if all(abs(w - b_deg) <= band for _, w in series[i:]):
            settle = max(t - (first_in if first_in is not None else t),
                         1.0 / max(fb_hz, 1e-6))
            break

    out = latency_verdict(latency, settle, fb_hz, slew)
    print(f"    latency {('%.3f s' % latency) if latency else 'not seen'}   "
          f"slew {('%.0f deg/s' % slew) if slew else 'n/a'}   "
          f"settle {('%.3f s' % settle) if settle else 'not seen'}")
    print(f"    {out['verdict'].upper()}: {out['why']}")
    return out


def _wait_until_still(gim, axis: str, timeout_s: float = 12.0,
                      quiet_s: float = 0.8,
                      move_eps_deg: float = 0.15) -> Optional[float]:
    """Poll until the angle has not changed for `quiet_s`. Returns it.

    THIS EXISTS BECAUSE A FIXED SLEEP IS NOT AN ARRIVAL. The first version of
    phase S waited `settle_s * 3` = 0.45 s and then read the angle, on a
    gimbal whose full tilt travel takes about 2 s. So it read the servo IN
    FLIGHT and wrote that down as a mechanical stop, producing
    `tilt_min_deg -26.7, tilt_max_deg -63.1` - a range whose max is below its
    min. `gimbal._apply_limits` then refused to load the file, which is the
    only reason this was caught at all rather than training against it.

    The rule is the same one CLAUDE.md 16.12 draws for `MotorBridge.stop()`:
    a deadline must be measured against the real motion it is waiting for, and
    a check that fires on the honest case is worse than no check.
    """
    t0 = time.monotonic()
    last: Optional[float] = None
    last_change = t0
    while time.monotonic() - t0 < timeout_s:
        pan, tilt, _ = gim.read()
        v = pan if axis == "pan" else tilt
        if v is not None:
            if last is None or abs(v - last) > move_eps_deg:
                last, last_change = v, time.monotonic()
            elif time.monotonic() - last_change > quiet_s:
                return v
        time.sleep(0.01)
    return last


def phase_s_limits(gim, settle_s: float) -> Dict[str, Any]:
    """Is the CONTRACT tilt range actually reachable? Against 11.1's table.

    WHAT THIS CAN AND CANNOT SEE, stated plainly because the first version's
    docstring claimed the wrong one. It said the firmware clamp made it safe
    to probe the whole -90..+30 window and that it therefore finds "a
    MECHANICAL stop sitting INSIDE the firmware window". It cannot.
    `gim.set_target` applies `gimbal.clamp` BEFORE the command goes out, so
    every probe is clamped to the CONTRACT window (-65..+25 at the
    placeholders) and the firmware window is never approached. Phase S can
    only ever confirm the contract, never exceed it.

    That is the conservative direction and it is left that way ON PURPOSE.
    Driving a servo into a mechanical stop to find out where it is costs
    stall current on a servo carrying the only camera this robot has, and the
    answer buys nothing: the sweep never commands past the contract window, so
    a stop beyond it cannot be hit in service.

    So the question it really answers is the useful one: CAN THE HARDWARE
    REACH WHAT WE INTEND TO COMMAND? A reached angle at the clamp means yes
    and gives a lower bound on the true travel. A reached angle short of the
    clamp means a real mechanical stop inside the range we drive, which is
    the case that must never be silent.
    """
    print("\n  PHASE S - TILT TRAVEL vs REALSENSE_PLAN 11.1")
    lo_fw, hi_fw = GD.firmware_window_down_deg(gim.tilt_sign)
    got: Dict[str, float] = {}
    clamp_limited: Dict[str, bool] = {}
    for name, want in (("tilt_min_deg", lo_fw), ("tilt_max_deg", hi_fw)):
        gim.set_target(0.0, want, confirm=False)
        # WAIT FOR THE MOTION TO STOP, never for a fixed time. See
        # `_wait_until_still` for the inverted range a fixed sleep produced.
        tilt = _wait_until_still(gim, "tilt", timeout_s=12.0,
                                 quiet_s=max(0.8, 4.0 * settle_s))
        asked, _ = GB_clamp_tilt(want)
        if tilt is not None:
            got[name] = tilt
            # AT THE CLAMP MEANS "AT LEAST THIS FAR", NOT "THIS FAR".
            #
            # `set_target` clamps to the contract window, so a servo that
            # obeys stops exactly there, short only by its own quantisation
            # (0.0879 deg). Writing that back as the measured limit makes the
            # NEXT run clamp to the smaller number and stop a little shorter
            # again - a ratchet that silently eats the gimbal's travel one
            # calibration at a time. The tolerance is 4 quantisation steps,
            # the same band `set_target` calls arrived.
            at_clamp = abs(tilt - asked) <= 4.0 * GD.POS_QUANT_DEG
            clamp_limited[name] = at_clamp
            print(f"    commanded {want:+7.1f}  clamped to {asked:+7.1f}  "
                  f"reached {tilt:+7.1f}  "
                  f"{'at the clamp (>= this, no stop found)' if at_clamp else 'SHORT - a real stop'}")
    out = limit_verdict(got, clamp_limited)
    out["clamp_limited"] = clamp_limited
    print(f"    {out['verdict'].upper()}: {out['why']}")
    gim.park()
    return out


def GB_clamp_tilt(tilt_down_deg: float) -> Tuple[float, float]:
    """What `set_target` will actually command, after the contract clamp."""
    return GD.clamp(0.0, tilt_down_deg)[1], 0.0


# ===========================================================================

def _spread(lo: float, hi: float, n: int) -> List[float]:
    """`n` positions across the range, inside the stops by one gap.

    The stops themselves are excluded on purpose: a target AT a limit cannot
    be approached from both directions, and phase B's whole method is that it
    can be.
    """
    step = (hi - lo) / (n + 1)
    return [lo + step * (i + 1) for i in range(n)]


def write_calibration(path: str, limits: Dict[str, Any],
                      driver: Dict[str, Any], notes: str) -> None:
    """Write the file `gimbal.load_calibration` reads.

    It REFUSES unknown keys on purpose, so the top level carries only
    `gimbal.GimbalLimits` fields plus the extras that loader allows, and
    everything the DRIVER needs goes in one nested `driver` object. A feedback
    rate is not a limit and does not belong in that dataclass.
    """
    # A MEASURED RANGE WIDER THAN THE FIRMWARE ALLOWS IS NOT A CAPABILITY.
    # gimbal.load_calibration validates that the ranges are non-empty and the
    # rates positive; it does not know about the board's own clamps, and it
    # should not - the firmware window is a property of the board, not of the
    # kinematics. So a file saying tilt_max_deg +60 down would load cleanly
    # and then be silently swallowed by gimbal_module.h's constrainFloat.
    # `gimbal_driver` counts that as `clamped` at command time, so it is named
    # rather than silent, but the operator should hear it HERE, when the
    # number is written, not later off a counter.
    #
    # It is NOT truncated. The bench measured a mechanical range and
    # truncating a measurement to fit a software limit is how a real finding
    # gets lost. What is written is what was measured, with the binding limit
    # named beside it.
    _warn: List[str] = []
    _t_lo, _t_hi = GD.firmware_window_down_deg()
    _p_lo, _p_hi = GD.firmware_pan_window_deg()
    for _k, _lo, _hi in (("tilt_min_deg", _t_lo, _t_hi),
                         ("tilt_max_deg", _t_lo, _t_hi),
                         ("pan_min_deg", _p_lo, _p_hi),
                         ("pan_max_deg", _p_lo, _p_hi)):
        _v = limits.get(_k)
        if _v is not None and not (_lo - 1e-9 <= _v <= _hi + 1e-9):
            _warn.append(f"{_k} {_v:+.1f} is outside the firmware's "
                         f"[{_lo:+.1f}, {_hi:+.1f}]")
    doc: Dict[str, Any] = dict(limits)
    doc["driver"] = driver
    doc["method"] = ("measure_gimbal.py - commanded vs READ-BACK at N "
                     "positions per axis approached from BOTH directions, "
                     "plus feedback rate, command-to-motion latency and "
                     "settle. REALSENSE_PLAN 14 step 1.")
    doc["date"] = time.strftime("%Y-%m-%d")
    doc["notes"] = notes
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"\n  wrote {path}")
    if _warn:
        print("  ** THE MECHANISM REACHES FURTHER THAN THE BOARD WILL "
              "COMMAND:")
        for _w in _warn:
            print(f"  **   {_w}")
        print("  ** The FIRMWARE is the binding limit (gimbal_module.h "
              "gimbalCtrlSimple clamps\n  ** X to +-180 and Y to -30..+90, "
              "silently). The measurement is written as\n  ** measured - "
              "truncating it would lose a real finding - but the tour must "
              "not\n  ** plan for travel nothing can command. Narrow "
              "gimbal.py's limits to match the\n  ** board, or reflash it.")
    if G is not None:
        try:
            G.load_calibration(path)
        except Exception as exc:                      # noqa: BLE001
            print(f"  ** gimbal.load_calibration REFUSED it: {exc}")
            print("  ** the limits half will not be picked up until that is "
                  "fixed. The file\n  ** is still on disk; nothing was lost.")
            print("  ** One expected cause: SWEEP_PERIOD_S and SCAN_PERIOD_S "
                  "are DERIVED from\n  ** max_pan_rate_dps, so a measured "
                  "rate lower than the sweeps need makes a\n  ** regime "
                  "unexecutable and gimbal.py raises at load naming it. That "
                  "is the\n  ** right failure - a gimbal falling behind its "
                  "own trajectory on the floor\n  ** would be the wrong one.")


def self_test() -> int:
    """Drive every verdict with synthetic rows. No hardware, no serial port."""
    print("measure_gimbal self-test: the VERDICTS, against known answers\n")
    bad = 0

    def want(name: str, got: str, expect: str) -> None:
        nonlocal bad
        ok = got == expect
        bad += 0 if ok else 1
        print(f"  [{'ok  ' if ok else 'FAIL'}] {name}: {got} (want {expect})")

    want("30 even gaps", feedback_verdict([0.1] * 40)["verdict"], "steady")
    want("4 gaps", feedback_verdict([0.1] * 4)["verdict"], "no_verdict")
    want("stalling stream",
         feedback_verdict(([0.02] * 36) + [0.5] * 4)["verdict"], "bursty")

    clean = [{"commanded": c, "up": [c, c + 0.01], "down": [c, c - 0.01]}
             for c in (-40, -20, 0, 20, 40, 60)]
    want("a clean axis", position_verdict(clean)["verdict"], "clean")
    lash = [{"commanded": c, "up": [c - 0.5, c - 0.52], "down": [c + 0.5, c + 0.48]}
            for c in (-40, -20, 0, 20, 40, 60)]
    want("1 deg of backlash", position_verdict(lash)["verdict"], "backlash")
    flip = [{"commanded": c, "up": [c - s * 0.5, c - s * 0.52],
             "down": [c + s * 0.5, c + s * 0.48]}
            for c, s in zip((-40, -20, 0, 20, 40, 60), (1, -1, 1, -1, 1, -1))]
    want("the same size, sign flipping", position_verdict(flip)["verdict"], "noise")
    gain = [{"commanded": c, "up": [0.9 * c, 0.9 * c + 0.01],
             "down": [0.9 * c, 0.9 * c - 0.01]} for c in (-40, -20, 0, 20, 40, 60)]
    want("a 0.9 slope", position_verdict(gain)["verdict"], "gain")
    off = [{"commanded": c, "up": [c + 3.0, c + 3.01], "down": [c + 3.0, c + 2.99]}
           for c in (-40, -20, 0, 20, 40, 60)]
    want("a 3 deg zero offset", position_verdict(off)["verdict"], "offset")
    want("one reading per direction",
         position_verdict([{"commanded": c, "up": [c - 0.5], "down": [c + 0.5]}
                           for c in (-40, -20, 0, 20, 40, 60)])["verdict"],
         "no_verdict")
    want("three positions",
         position_verdict(clean[:3])["verdict"], "no_verdict")

    want("slow sweep", latency_verdict(0.05, 0.2, 50.0, 5.0)["verdict"],
         "colour_while_moving")
    want("fast sweep", latency_verdict(0.05, 0.2, 50.0, 180.0)["verdict"],
         "park_to_colour")
    want("no rate", latency_verdict(0.05, 0.2, None, 5.0)["verdict"],
         "no_verdict")

    want("covers 11.1", limit_verdict({"tilt_min_deg": -70.0,
                                       "tilt_max_deg": 30.0})["verdict"],
         "covers_11_1")
    want("short of 11.1", limit_verdict({"tilt_min_deg": -40.0,
                                         "tilt_max_deg": 30.0})["verdict"],
         "short_of_11_1")
    want("one stop only", limit_verdict({"tilt_min_deg": -70.0})["verdict"],
         "no_verdict")

    print(f"\n  angle budget {ANGLE_BUDGET_DEG:.4f} deg "
          f"(= {_VOXEL_M * 100:.0f} cm voxel / {_MAX_RANGE_M:.0f} m, both "
          f"imported)")
    print("\n" + ("SELF-TEST PASSED" if not bad else f"{bad} FAILED"))
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default=None,
                    help="serial port the General Driver board is on, "
                         "e.g. /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=GD.BAUD)
    ap.add_argument("--phase", default="abc",
                    help="which phases to run, any of a (feedback) f (signs) "
                         "b (positions) c (latency) s (limits)")
    ap.add_argument("--positions", type=int, default=6,
                    help="positions per axis. REALSENSE_PLAN 14 step 1 says "
                         "six")
    ap.add_argument("--repeats", type=int, default=2,
                    help="times each position is visited from each direction. "
                         "TWO IS THE MINIMUM that measures its own scatter, "
                         "and an effect that does not clear its scatter is "
                         "reported as no verdict")
    ap.add_argument("--approach-deg", type=float, default=20.0,
                    help="how far past a target the axis is driven before "
                         "coming back to it, so backlash shows as a gap")
    ap.add_argument("--seconds", type=float, default=5.0,
                    help="phase A sampling window")
    ap.add_argument("--sign-magnitude", type=float, default=45.0)
    ap.add_argument("--out", default=CALIB_PATH)
    ap.add_argument("--no-write", action="store_true",
                    help="measure and print, write nothing")
    ap.add_argument("--self-test", action="store_true",
                    help="drive the verdict logic against synthetic data and "
                         "exit. No hardware needed")
    a = ap.parse_args()

    if a.self_test:
        return self_test()
    if not a.port:
        ap.error("--port is required (or use --self-test)")

    gim = GD.SerialGimbal(a.port, a.baud)
    for line in gim.banner():
        print(line)
    print(f"  angle budget {ANGLE_BUDGET_DEG:.4f} deg at "
          f"{_MAX_RANGE_M:.0f} m, from a {_VOXEL_M * 100:.0f} cm voxel")

    limits: Dict[str, Any] = {}
    driver: Dict[str, Any] = {}
    notes: List[str] = []
    phases = a.phase.lower()
    try:
        if "a" in phases:
            fb = phase_a_feedback(gim, a.seconds)
            if fb["verdict"] != "no_verdict":
                driver["feedback_hz"] = fb["feedback_hz"]
                notes.append(f"feedback {fb['verdict']} at "
                             f"{fb['feedback_hz']:.1f} Hz")
        if "f" in phases:
            driver.update(phase_f_signs(gim, a.sign_magnitude))
        settle = gim.settle_s
        noise = gim.progress_eps_deg
        if "b" in phases:
            lo_p, hi_p = GD.PAN_MIN_DEG, GD.PAN_MAX_DEG
            lo_t, hi_t = GD.TILT_MIN_DEG, GD.TILT_MAX_DEG
            pan = phase_b_positions(gim, "pan",
                                    _spread(lo_p, hi_p, a.positions),
                                    a.repeats, a.approach_deg, settle)
            tilt = phase_b_positions(gim, "tilt",
                                     _spread(lo_t, hi_t, a.positions),
                                     a.repeats, a.approach_deg, settle)
            noise = max(pan.get("scatter_deg", noise),
                        tilt.get("scatter_deg", noise))
            driver["read_noise_deg"] = round(noise, 4)
            lash = max(pan.get("backlash_deg", 0.0), tilt.get("backlash_deg", 0.0))
            if lash:
                limits["backlash_deg"] = round(lash, 4)
            # The confirm band has to sit OUTSIDE both the scatter and the
            # backlash, or set_target retries against a servo that has already
            # arrived as far as it is ever going to.
            driver["settle_band_deg"] = round(max(3.0 * noise, 2.0 * lash,
                                                  4.0 * GD.POS_QUANT_DEG), 4)
            notes.append(f"pan {pan['verdict']}, tilt {tilt['verdict']}")
        if "c" in phases:
            # BOTH AXES, AND EACH OVER ITS WIDEST TRAVEL.
            #
            # Two faults here, both measured on the real gimbal 2026-09-07.
            # This ran PAN ONLY and wrote `max_pan_rate_dps`, leaving
            # `max_tilt_rate_dps` at its placeholder - and the two axes are
            # not alike: 275.8 deg/s pan against 171.8 tilt, a 60% gap, where
            # the placeholder assumed one number for both. And it slewed half
            # the pan range, which is not far enough for the servo to reach
            # cruise: the same axis reports 189 deg/s over 90 deg and 275.8
            # over 358. A rate measured on a move the servo never finishes
            # accelerating through is a rate for a machine that does not
            # exist, which is CLAUDE.md 17.1's failure in a new place.
            #
            # 0.99 of the span keeps the endpoints off the clamp, so the
            # confirm at the start pose cannot sit forever against a stop.
            settles = []
            for _ax, _lo, _hi, _key in (
                    ("pan", GD.PAN_MIN_DEG, GD.PAN_MAX_DEG,
                     "max_pan_rate_dps"),
                    ("tilt", GD.TILT_MIN_DEG, GD.TILT_MAX_DEG,
                     "max_tilt_rate_dps")):
                _mid = 0.5 * (_lo + _hi)
                _a = _mid + 0.99 * (_lo - _mid)
                _b = _mid + 0.99 * (_hi - _mid)
                lat = phase_c_latency(gim, _ax, _a, _b, settle, noise)
                if lat.get("measured_slew_dps"):
                    limits[_key] = lat["measured_slew_dps"]
                if lat.get("settle_s"):
                    settles.append(lat["settle_s"])
                if _ax == "pan":
                    if lat.get("latency_s"):
                        driver["latency_s"] = lat["latency_s"]
                    notes.append(f"colour: {lat['verdict']}")
                elif lat.get("latency_s"):
                    driver["latency_tilt_s"] = lat["latency_s"]
            # The SLOWER axis sets the settle, because a frame is only safe to
            # colour once BOTH axes have stopped.
            if settles:
                limits["settle_s"] = max(settles)
        if "s" in phases:
            lim = phase_s_limits(gim, settle)
            # ONLY A REAL STOP BECOMES A LIMIT. An end that merely reached the
            # contract clamp proves the travel is AT LEAST that, which is not
            # a measurement of where the travel ends, and writing it back
            # ratchets the range inward on every future run. See
            # `phase_s_limits` for the arithmetic.
            if lim["verdict"] != "no_verdict":
                cl = lim.get("clamp_limited", {})
                for _k in ("tilt_min_deg", "tilt_max_deg"):
                    if _k in lim and not cl.get(_k, False):
                        limits[_k] = lim[_k]
            notes.append(f"tilt travel: {lim['verdict']}")
    finally:
        gim.park()
        c = gim.counters()
        print(f"\n  gimbal counters: {c}")
        gim.close()

    # `measured` is true only when the phases that produce LIMITS actually
    # ran. A file written from phase A alone carries a feedback rate and
    # PLACEHOLDER limits, and marking that measured is the exact lie
    # GimbalLimits' own docstring refuses.
    limits["measured"] = bool(limits) and ("b" in phases or "s" in phases
                                           or "c" in phases)
    if a.no_write:
        print("\n  --no-write: nothing written")
        print(json.dumps({"limits": limits, "driver": driver}, indent=2,
                         sort_keys=True))
        return 0
    write_calibration(a.out, limits, driver, "; ".join(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
