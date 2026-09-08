#!/usr/bin/env python3
"""The gimbal: one definition, two regimes, and a servo that cannot teleport.

WHAT THIS FILE IS DEFENDING, in one sentence: the sim and the robot must move
the camera identically, and the policy must be told what the servo DID rather
than what it was asked for.

Both halves of that have already cost this project real time in another
guise. CLAUDE.md section 22 is the first: fifty observation dims were a
constant in training and a permanent hazard field on the robot, and nobody
noticed for two weeks because no test ever put the two distributions side by
side. CLAUDE.md 17.3 is the second: `obs[13]` and `obs[14]` were a model of
the wheel COMMAND rather than a measurement, so the policy "cannot disagree
with the command about anything", and that survived four months.

So the assertions here are about DIRECTIONS, DISTRIBUTIONS and ACHIEVED
outcomes, never about a number merely being in range. Group 2 measures the
sweep's dwell histogram rather than trusting the comment; group 3 asks a
rate-limited axis what rate it reports; group 7 pushes the tilt convention
through the REAL `colour_fusion.camera_to_odom` and asks which way the camera
ended up looking.

EVERY LIMIT UNDER TEST IS A PLACEHOLDER. No gimbal has been connected
(REALSENSE_PLAN 2.2). These tests pin the STRUCTURE - that clamping clamps,
that the rate limit binds, that the sweep is reproducible - so that when the
bench numbers land, replacing them is a one-file edit and every property here
still holds.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gimbal as G
from gimbal import GimbalLimits, GimbalState, SweepRegime

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def _raises(fn, kind=Exception, what=""):
    try:
        fn()
    except kind as e:
        return what.lower() in str(e).lower() if what else True
    return False


def _restore():
    """Put the module back on its placeholders after a calibration test."""
    G._apply_limits(GimbalLimits(), "PLACEHOLDER (never loaded)")


def _pan_trace(regime, n=200001):
    """One full period of pan, densely sampled. Endpoint excluded: it is the
    period boundary and would double-count the same instant as t = 0."""
    period = G.sweep_period_s(regime)
    ts = np.linspace(0.0, period, n, endpoint=False)
    pans = np.array([G.sweep_angles(float(t), regime)[0] for t in ts])
    tilts = np.array([G.sweep_angles(float(t), regime)[1] for t in ts])
    return ts, pans, tilts


def _bands(pans):
    """Share of samples in each |pan| band, and the share PER DEGREE of arc.

    Per degree is the number that means anything: the FRONT band is 120
    degrees of arc and DEAD ASTERN only 40, so a raw share comparison would
    call a uniform sweep biased.
    """
    a = np.abs(pans)
    widths = {
        "FRONT": 2.0 * G.FRONT_BAND_DEG,
        "FLANK": 2.0 * (G.FLANK_BAND_DEG - G.FRONT_BAND_DEG),
        "QUARTER": 2.0 * (G.QUARTER_BAND_DEG - G.FLANK_BAND_DEG),
        "ASTERN": 2.0 * (G.PAN_MAX_DEG - G.QUARTER_BAND_DEG),
    }
    masks = {
        "FRONT": a < G.FRONT_BAND_DEG,
        "FLANK": (a >= G.FRONT_BAND_DEG) & (a < G.FLANK_BAND_DEG),
        "QUARTER": (a >= G.FLANK_BAND_DEG) & (a < G.QUARTER_BAND_DEG),
        "ASTERN": a >= G.QUARTER_BAND_DEG,
    }
    share = {k: float(m.mean()) for k, m in masks.items()}
    per_deg = {k: share[k] / widths[k] for k in share}
    return share, per_deg, widths


# ==========================================================================

def test_clamp():
    print("\n1. CLAMPING - both ends of both axes, and pan does not wrap")

    # BOTH ENDS OF BOTH AXES. CLAUDE.md 22.10 defect 5: a one-sided assertion
    # on a limit can only catch it moving one way, and a `>=` check that was
    # never exercised from below passed with the constant mutated to a value
    # that made the feature structurally impossible.
    check("pan clamps at the MAX stop",
          G.clamp(G.PAN_MAX_DEG + 40.0, 0.0)[0] == G.PAN_MAX_DEG,
          f"asked {G.PAN_MAX_DEG + 40.0:+.1f}, got "
          f"{G.clamp(G.PAN_MAX_DEG + 40.0, 0.0)[0]:+.1f}")
    check("pan clamps at the MIN stop",
          G.clamp(G.PAN_MIN_DEG - 40.0, 0.0)[0] == G.PAN_MIN_DEG)
    check("tilt clamps at the DOWN stop",
          G.clamp(0.0, G.TILT_MAX_DEG + 30.0)[1] == G.TILT_MAX_DEG)
    check("tilt clamps at the UP stop",
          G.clamp(0.0, G.TILT_MIN_DEG - 30.0)[1] == G.TILT_MIN_DEG)

    # The honest case, or the check trains people to ignore it (CLAUDE.md
    # 16.12: a safety check that false-alarms is worse than no check).
    inside = G.clamp(37.0, -12.0)
    check("and an angle already inside the limits passes through untouched",
          inside == (37.0, -12.0), str(inside))

    # PAN CLAMPS RATHER THAN WRAPPING, and that is a stated choice, not an
    # accident. A wrap would send +200 to -160, which crosses a hard stop the
    # gimbal may have; clamping parks against it.
    check("pan CLAMPS rather than wrapping - +200 does not become -160",
          G.clamp(200.0, 0.0)[0] == G.PAN_MAX_DEG,
          "commanding through a stop that exists strips a servo; refusing to "
          "cross one that does not exist merely costs coverage, and which of "
          "the two this gimbal has is not yet known")


def test_sweep_deterministic():
    print("\n2a. THE SWEEP IS DETERMINISTIC, PURE AND PERIODIC")

    # REALSENSE_PLAN 18.4: "a policy trained against one gimbal behaviour and
    # deployed against another is section 22 with a new sensor attached". The
    # only defence is that the function has no state to differ about.
    for reg in (SweepRegime.CRUISE, SweepRegime.SCAN):
        a = [G.sweep_angles(t * 0.137, reg) for t in range(500)]
        b = [G.sweep_angles(t * 0.137, reg) for t in range(500)]
        check(f"{reg.name}: the same t gives the same angles, every time",
              a == b)
        p = G.sweep_period_s(reg)
        same = all(
            abs(G.sweep_angles(t, reg)[0]
                - G.sweep_angles(t + 3.0 * p, reg)[0]) < 1e-9
            and abs(G.sweep_angles(t, reg)[1]
                    - G.sweep_angles(t + 3.0 * p, reg)[1]) < 1e-9
            for t in np.linspace(0.0, p, 977))
        check(f"{reg.name}: it is periodic with sweep_period_s "
              f"({p:.4f} s), three periods on", same)

    # Continuity, including ACROSS the period boundary. A trajectory that
    # jumps is one the servo cannot follow, and it would show up on the robot
    # as the gimbal lagging its own commanded angle only outside the sim.
    for reg in (SweepRegime.CRUISE, SweepRegime.SCAN):
        p = G.sweep_period_s(reg)
        dt = p / 20000.0
        ts = np.arange(0.0, 2.0 * p, dt)
        pans = np.array([G.sweep_angles(float(t), reg)[0] for t in ts])
        rate = np.abs(np.diff(pans)) / dt
        check(f"{reg.name}: continuous everywhere including across the "
              f"period boundary, worst {rate.max():.1f} deg/s",
              rate.max() <= G.MAX_PAN_RATE_DPS * 1.001,
              f"ceiling {G.MAX_PAN_RATE_DPS:.1f} deg/s. A sweep the real "
              f"gimbal cannot track is a sim/robot divergence with extra steps")

    # Both regimes stay inside the stops at all times, so the trajectory never
    # relies on `clamp` to rescue it.
    for reg in (SweepRegime.CRUISE, SweepRegime.SCAN):
        _, pans, tilts = _pan_trace(reg, 40001)
        check(f"{reg.name}: never leaves the limits on its own",
              pans.min() >= G.PAN_MIN_DEG - 1e-9
              and pans.max() <= G.PAN_MAX_DEG + 1e-9
              and tilts.min() >= G.TILT_MIN_DEG - 1e-9
              and tilts.max() <= G.TILT_MAX_DEG + 1e-9,
              f"pan [{pans.min():+.1f}, {pans.max():+.1f}], "
              f"tilt [{tilts.min():+.1f}, {tilts.max():+.1f}]")


def test_sweep_dwell():
    print("\n2b. CRUISE DWELL - measured, not trusted")

    # REALSENSE_PLAN 18.4 measured the floor shadow beyond the body: 0.41 m
    # over the REAR against 0.14 m over the FLANK at 0.50 m camera height,
    # because the occluding silhouette edge is 0.185 m behind the rotation
    # centre at the rear and only 0.095 m off the centreline at the flank.
    # "Straight astern is the WORST direction the gimbal can point." The
    # dwell ratio is set from that 2.93x shadow ratio, so this measures it
    # rather than reading the comment back.
    _, pans, _ = _pan_trace(SweepRegime.CRUISE)
    share, per_deg, widths = _bands(pans)
    print(f"         band      arc     share    per degree")
    for k in ("FRONT", "FLANK", "QUARTER", "ASTERN"):
        print(f"         {k:<9}{widths[k]:5.0f}   {100*share[k]:6.2f}%   "
              f"{100*per_deg[k]:.4f}%/deg")

    check("DEAD ASTERN gets the LEAST dwell per degree of any band",
          per_deg["ASTERN"] < min(per_deg["FLANK"], per_deg["QUARTER"],
                                  per_deg["FRONT"]),
          "the 0.41 m rear shadow against 0.14 m over the flank")
    ratio = min(per_deg["FLANK"], per_deg["QUARTER"]) / per_deg["ASTERN"]
    check(f"the flanks and rear quarters get {ratio:.2f}x the dwell per "
          f"degree that astern gets",
          ratio >= 2.5,
          f"SWEEP_DWELL_RATIO is {G.SWEEP_DWELL_RATIO}, set from the "
          f"0.41 / 0.14 = 2.93x shadow ratio. The sweep spends extra time on "
          f"a direction in proportion to how much better it sees.")
    blind = share["FLANK"] + share["QUARTER"]
    check(f"flanks and quarters together hold {100*blind:.1f}% of the period",
          blind > 0.70,
          "these are the arcs outside the LiDAR's 200 degree live FOV, where "
          "the camera is the only sensor there is")

    # The other direction: the front is transit, because the LiDAR's own 150
    # degree fan already covers it. A sweep that lingered ahead would be
    # spending its time where it adds nothing.
    check("the FRONT band is transit, not dwell",
          per_deg["FRONT"] < per_deg["FLANK"],
          f"{100*per_deg['FRONT']:.4f}%/deg ahead against "
          f"{100*per_deg['FLANK']:.4f}%/deg over the flank")

    # Tilt: level ahead, down astern, so the rear pass looks AT the floor
    # behind the body rather than over it.
    check("tilt is near level looking ahead and down looking astern",
          G.sweep_angles(0.0, SweepRegime.CRUISE)[1] < 10.0
          and max(G.sweep_angles(float(t), SweepRegime.CRUISE)[1]
                  for t in np.linspace(0, G.SWEEP_PERIOD_S, 5000)) >= 19.9,
          f"ahead {G.sweep_angles(0.0, SweepRegime.CRUISE)[1]:.1f} deg down, "
          f"rear ramps to {G.SWEEP_TILT_REAR_DEG:.1f}. At "
          f"{G.CAMERA_HEIGHT_M:.4f} m that centre ray lands "
          f"{G.CAMERA_HEIGHT_M / math.tan(math.radians(G.SWEEP_TILT_REAR_DEG)):.2f} m "
          f"out, beyond the 0.82 m rear floor shadow")


def test_scan_regime():
    print("\n2c. SCAN - coverage completeness beats dwell bias")

    # Pranav: "there will be times when the tank will be around a lot of
    # things and the tank will need to be able to drive out of any situation
    # so it should move the gimble to scan the area around the tank QUICKLY".
    # A wedged tank needs ALL of its surroundings, not the best-lit part.
    _, pans, tilts = _pan_trace(SweepRegime.SCAN)
    share, per_deg, widths = _bands(pans)
    spread = max(per_deg.values()) / min(per_deg.values())
    print(f"         band      arc     share    per degree")
    for k in ("FRONT", "FLANK", "QUARTER", "ASTERN"):
        print(f"         {k:<9}{widths[k]:5.0f}   {100*share[k]:6.2f}%   "
              f"{100*per_deg[k]:.4f}%/deg")
    check(f"SCAN is UNIFORM per degree - no band favoured, spread "
          f"{spread:.4f}x",
          spread < 1.02,
          "when the tank is boxed in it needs to know about all of its "
          "surroundings, not the statistically best-lit part of them")

    check("SCAN holds tilt CONSTANT rather than ramping it",
          float(tilts.max() - tilts.min()) < 1e-9
          and abs(float(tilts[0]) - G.SCAN_TILT_DOWN_DEG) < 1e-9,
          f"{G.SCAN_TILT_DOWN_DEG:.1f} deg down. With a "
          f"{G.DEPTH_VFOV_HALF_DEG:.0f} deg depth half-FOV the frame's bottom "
          f"edge lands on the floor at "
          f"{G.CAMERA_HEIGHT_M / math.tan(math.radians(G.SCAN_TILT_DOWN_DEG + G.DEPTH_VFOV_HALF_DEG)):.3f} m "
          f"against the {G.NEAR_FIELD_BLIND_M:.3f} m the minimum range makes "
          f"blind, so it reaches as near the body as the camera physically can")

    # THE NUMBER THE TWO REGIMES EXIST TO TRADE. Printed rather than only
    # asserted, so it can be checked against the bench when a gimbal is
    # finally connected: both scale exactly as 1 / max_pan_rate_dps.
    cr = G.coverage_time_s(SweepRegime.CRUISE)
    sc = G.coverage_time_s(SweepRegime.SCAN)
    print(f"\n         FULL-RANGE COVERAGE TIME, at the placeholder "
          f"{G.MAX_PAN_RATE_DPS:.0f} deg/s ceiling")
    print(f"           CRUISE   {cr:5.2f} s to cover "
          f"{G.PAN_MAX_DEG - G.PAN_MIN_DEG:.0f} deg, "
          f"{G.SWEEP_PERIOD_S:5.2f} s per cycle")
    print(f"           SCAN     {sc:5.2f} s to cover "
          f"{G.PAN_MAX_DEG - G.PAN_MIN_DEG:.0f} deg, "
          f"{G.SCAN_PERIOD_S:5.2f} s per cycle")
    print(f"           SCAN is {cr / sc:.2f}x sooner all the way round.")
    print(f"         WHEN THE GIMBAL IS CONNECTED: these scale as "
          f"1 / max_pan_rate_dps, so a servo half as fast as the derated "
          f"spec sheet doubles both.")
    check(f"SCAN gets all the way round {cr / sc:.2f}x sooner than CRUISE",
          sc < cr and cr / sc > 2.0,
          f"{sc:.2f} s against {cr:.2f} s")

    # Both regimes actually reach both stops, or "coverage" is a word rather
    # than a property.
    #
    # THE TOLERANCE IS DERIVED FROM THE SAMPLING, not chosen. The stops are
    # reached at a single INSTANT - the trajectory is a triangle there - so a
    # grid that does not land on that instant reads a peak short by at most
    # one sample-step of travel, `MAX_PAN_RATE_DPS * period / n`. Writing 1e-6
    # here instead would fail on a correct sweep and read as "the sweep does
    # not reach its stop", which is CLAUDE.md 13.6b exactly: it was the first
    # version of this check, and it failed pointing at the sweep rather than
    # at the grid.
    n = 40001
    for reg in (SweepRegime.CRUISE, SweepRegime.SCAN):
        _, p, _ = _pan_trace(reg, n)
        tol = G.MAX_PAN_RATE_DPS * G.sweep_period_s(reg) / n
        check(f"{reg.name} reaches BOTH pan stops within one period",
              p.max() >= G.PAN_MAX_DEG - tol
              and p.min() <= G.PAN_MIN_DEG + tol,
              f"[{p.min():+.4f}, {p.max():+.4f}] against "
              f"[{G.PAN_MIN_DEG:+.1f}, {G.PAN_MAX_DEG:+.1f}], sampling "
              f"tolerance {tol:.4f} deg")
        check(f"{reg.name}: coverage_time_s is inside one period and is not "
              f"infinite", 0.0 < G.coverage_time_s(reg) <= G.sweep_period_s(reg))

    # THE REGIME IS AN INPUT, NOT HIDDEN STATE. If the robot switched on a
    # stall and the sim never did, the policy would meet a trajectory it never
    # trained against - CLAUDE.md 22 with a new sensor attached.
    check("regime_for maps stalled -> SCAN and not-stalled -> CRUISE, in ONE "
          "place both sides import",
          G.regime_for(True) is SweepRegime.SCAN
          and G.regime_for(False) is SweepRegime.CRUISE)
    check("and the two regimes really are different trajectories, so passing "
          "the wrong one is not harmless",
          any(abs(G.sweep_angles(t, SweepRegime.CRUISE)[0]
                  - G.sweep_angles(t, SweepRegime.SCAN)[0]) > 1.0
              for t in np.linspace(0.0, 4.0, 401)))


def test_rate_limit():
    print("\n3. THE SERVO CANNOT TELEPORT, and it reports what it DID")

    dt = 0.02                      # one body step at 50 Hz
    st = GimbalState(0.0, 0.0, 0.0, 0.0)

    # BOTH DIRECTIONS ON BOTH AXES. A limiter tested only on the positive side
    # is a limiter half tested.
    for sgn in (+1.0, -1.0):
        far = GimbalState(0.0, 0.0, 0.0, 0.0)
        out = G.step_towards(far, sgn * 1000.0, sgn * 1000.0, dt)
        check(f"pan slews at most MAX_PAN_RATE * dt in one step "
              f"({'+' if sgn > 0 else '-'}ve)",
              abs(out.pan_deg) <= G.MAX_PAN_RATE_DPS * dt + 1e-9,
              f"moved {out.pan_deg:+.4f} deg against a "
              f"{sgn * G.MAX_PAN_RATE_DPS * dt:+.4f} deg budget")
        check(f"tilt slews at most MAX_TILT_RATE * dt in one step "
              f"({'+' if sgn > 0 else '-'}ve)",
              abs(out.tilt_deg) <= G.MAX_TILT_RATE_DPS * dt + 1e-9)

    # The axes are separate servos, so a diagonal slew is not slower than an
    # axis-aligned one. A shared budget would be a coupling the hardware does
    # not have.
    diag = G.step_towards(st, 1000.0, 1000.0, dt)
    axis = G.step_towards(st, 1000.0, 0.0, dt)
    check("the two axes are limited INDEPENDENTLY - a diagonal slew is not "
          "slower than an axis-aligned one",
          abs(diag.pan_deg - axis.pan_deg) < 1e-12,
          f"diagonal {diag.pan_deg:.4f} vs axis-only {axis.pan_deg:.4f}")

    # THE HONEST CASE. A limiter that never lets anything through would pass
    # every assertion above (CLAUDE.md 16.12).
    near = G.step_towards(st, 0.5, -0.5, dt)
    check("and a target INSIDE one step's budget is reached exactly, not "
          "rate-limited",
          abs(near.pan_deg - 0.5) < 1e-12 and abs(near.tilt_deg + 0.5) < 1e-12,
          f"({near.pan_deg:+.4f}, {near.tilt_deg:+.4f})")

    # THE ACHIEVED RATE, WHICH IS THE WHOLE POINT. CLAUDE.md 17.3: obs 13/14
    # on the robot were a lag applied to the last COMMANDED wheel speeds, so
    # the policy "cannot disagree with the command about anything" - not a
    # slipping track, not a stalled one, not a dropped write. A gimbal
    # reporting its commanded rate while jammed hands the policy the same lie.
    sat = G.step_towards(st, 1000.0, 0.0, dt)
    check("a saturated axis reports the rate it ACHIEVED, which is the "
          "ceiling",
          abs(sat.pan_rate_dps - G.MAX_PAN_RATE_DPS) < 1e-9,
          f"{sat.pan_rate_dps:.2f} deg/s")
    at_stop = GimbalState(G.PAN_MAX_DEG, 0.0, 0.0, 0.0)
    jam = G.step_towards(at_stop, 1000.0, 0.0, dt)
    check("AND AN AXIS JAMMED AGAINST ITS STOP REPORTS ZERO, not the rate it "
          "was asked for",
          jam.pan_rate_dps == 0.0 and jam.pan_deg == G.PAN_MAX_DEG,
          "this is the check that would have caught CLAUDE.md 17.3 four "
          "months early: a policy commanding full rate into a stop can SEE "
          "that nothing moved")
    check("the same at the opposite stop, so the property is not one-sided",
          G.step_towards(GimbalState(G.PAN_MIN_DEG, 0.0, 0.0, 0.0),
                         -1000.0, 0.0, dt).pan_rate_dps == 0.0)
    check("a tilt axis jammed against its DOWN stop reports zero too",
          G.step_towards(GimbalState(0.0, G.TILT_MAX_DEG, 0.0, 0.0),
                         0.0, 1000.0, dt).tilt_rate_dps == 0.0)

    # Clamping survives the step: a target past a stop parks AT the stop.
    out = G.step_towards(GimbalState(G.TILT_MAX_DEG - 0.1, 0.0, 0.0, 0.0),
                         0.0, 0.0, dt)
    check("a step never leaves the limits", G.clamp(out.pan_deg,
                                                    out.tilt_deg)
          == (out.pan_deg, out.tilt_deg))

    # dt <= 0: nothing moved, so there is no rate to divide out.
    z = G.step_towards(GimbalState(10.0, 5.0, 99.0, 99.0), 90.0, 20.0, 0.0)
    check("dt = 0 moves nothing and reports zero rates rather than dividing "
          "by zero",
          z.pan_deg == 10.0 and z.tilt_deg == 5.0
          and z.pan_rate_dps == 0.0 and z.tilt_rate_dps == 0.0)

    # A REGIME SWITCH IS A SLEW, NOT A TELEPORT. The two trajectories differ,
    # so switching steps the TARGET - and the rate limiter is what turns that
    # into motion the servo can perform. Same in sim, because the sim calls
    # these same two functions.
    s = GimbalState(*G.sweep_angles(1.0, SweepRegime.CRUISE), 0.0, 0.0)
    worst = 0.0
    for i in range(200):
        tgt = G.sweep_angles(1.0 + i * 0.02, SweepRegime.SCAN)
        s = G.step_towards(s, tgt[0], tgt[1], 0.02)
        worst = max(worst, abs(s.pan_rate_dps))
    check("switching CRUISE -> SCAN mid-flight slews at the rate limit, it "
          "does not teleport",
          worst <= G.MAX_PAN_RATE_DPS + 1e-9,
          f"worst achieved pan rate {worst:.1f} deg/s against a "
          f"{G.MAX_PAN_RATE_DPS:.1f} deg/s ceiling")


def test_action():
    print("\n4. action_to_target IS A RATE COMMAND")

    st = GimbalState(10.0, 0.0, 0.0, 0.0)
    step = G.MAX_PAN_RATE_DPS * G.POLICY_DT_S

    # a = +1 is one policy period of travel at full rate, so the servo is
    # saturated for the whole period and arrives just as the next decision
    # lands. A POSITION command would let a = +1 mean "be at +180 now", which
    # the servo cannot do and the simulator would happily do.
    p, _ = G.action_to_target(st, 1.0, 0.0)
    check(f"a = +1 asks for exactly one policy period of travel at full rate "
          f"({step:.2f} deg)",
          abs(p - (10.0 + step)) < 1e-9, f"{p:+.4f} from {st.pan_deg:+.1f}")
    p, _ = G.action_to_target(st, -1.0, 0.0)
    check("a = -1 is the mirror of it",
          abs(p - (10.0 - step)) < 1e-9, f"{p:+.4f}")

    # a = 0 must mean HOLD, not "return to centre". That distinction is the
    # difference between a policy that can park the camera and one that
    # cannot.
    p, t = G.action_to_target(GimbalState(120.0, -30.0, 0.0, 0.0), 0.0, 0.0)
    check("a = 0 HOLDS the current angle rather than returning to centre",
          (p, t) == (120.0, -30.0), f"({p:+.1f}, {t:+.1f})")

    # It is relative to where the gimbal IS, which is what makes it a rate.
    a = G.action_to_target(GimbalState(0.0, 0.0, 0.0, 0.0), 0.5, 0.0)[0]
    b = G.action_to_target(GimbalState(40.0, 0.0, 0.0, 0.0), 0.5, 0.0)[0]
    check("the same action from a different angle gives a different target - "
          "it is a RATE, not a position",
          abs((b - a) - 40.0) < 1e-9, f"{a:+.3f} vs {b:+.3f}")

    tstep = G.MAX_TILT_RATE_DPS * G.POLICY_DT_S
    _, t = G.action_to_target(st, 0.0, 1.0)
    check(f"the tilt axis uses its OWN ceiling ({tstep:.2f} deg per period)",
          abs(t - tstep) < 1e-9)

    # Pushing into a stop yields the stop, and `step_towards` then reports a
    # zero achieved rate, so the policy can observe that it is jammed.
    at = GimbalState(G.PAN_MAX_DEG, G.TILT_MAX_DEG, 0.0, 0.0)
    tgt = G.action_to_target(at, 1.0, 1.0)
    check("an action pushing into a stop yields the stop, so the policy can "
          "observe that it is jammed",
          tgt == (G.PAN_MAX_DEG, G.TILT_MAX_DEG)
          and G.step_towards(at, tgt[0], tgt[1], 0.02).pan_rate_dps == 0.0)

    # END TO END at the rate the policy actually runs: one action held for one
    # policy period of body steps arrives exactly at the target.
    s = GimbalState(0.0, 0.0, 0.0, 0.0)
    tgt = G.action_to_target(s, 1.0, 0.0)
    for _ in range(4):             # POLICY_DECIM body steps at 50 Hz
        s = G.step_towards(s, tgt[0], tgt[1], 0.02)
    check("a = +1 held for one policy period of body steps arrives exactly "
          "at the target",
          abs(s.pan_deg - tgt[0]) < 1e-9,
          f"{s.pan_deg:+.4f} against {tgt[0]:+.4f} after 4 x 20 ms")


def test_obs_block():
    print("\n5. THE OBSERVATION - bounded, derived, and wrap-free")

    check(f"GIMBAL_OBS_N is {G.GIMBAL_OBS_N} and equals len(obs_block(...))",
          G.GIMBAL_OBS_N == len(G.obs_block(GimbalState(0, 0, 0, 0))),
          "CLAUDE.md 13.3: the observation width read 212 while the fan was "
          "40 + 11 earlier the same day, which is why the FORMULA is the "
          "contract and the integer is not")

    # EVERY ENTRY IN [-1, 1], including at and beyond the stops and with the
    # rates saturated. A network fed an out-of-range channel is a network fed
    # a channel it never trained on.
    worst = 0.0
    for pan in np.linspace(G.PAN_MIN_DEG - 90.0, G.PAN_MAX_DEG + 90.0, 271):
        for tilt in np.linspace(G.TILT_MIN_DEG - 30.0, G.TILT_MAX_DEG + 30.0,
                                61):
            for rate in (-1e6, -G.MAX_PAN_RATE_DPS, 0.0, 1e6):
                o = G.obs_block(GimbalState(float(pan), float(tilt),
                                            rate, rate))
                worst = max(worst, float(np.abs(o).max()))
                if len(o) != G.GIMBAL_OBS_N or not np.all(np.isfinite(o)):
                    worst = float("inf")
    check(f"every entry stays in [-1, 1] over the whole domain, worst "
          f"|value| {worst:.6f}", worst <= 1.0 + 1e-12)

    # PAN IS SIN/COS, SO THE WRAP IS NOT A CLIFF. CLAUDE.md 14.1: obs 6/7
    # shipped a WORLD-frame angle for weeks behind a test that asserted
    # sin^2 + cos^2 = 1, which is true in either frame. So this asserts the
    # DISCONTINUITY is absent, not that the pair is on the unit circle.
    a = G.obs_block(GimbalState(+180.0, 0.0, 0.0, 0.0))
    b = G.obs_block(GimbalState(-180.0, 0.0, 0.0, 0.0))
    check("+180 and -180 give the SAME observation - pan does not step "
          "across the wrap",
          float(np.abs(a - b).max()) < 1e-9,
          f"largest difference {float(np.abs(a - b).max()):.2e}. A raw "
          f"normalised angle would report +1.000 and -1.000 there, a step of "
          f"2.0 across a boundary the hardware does not have")
    c = G.obs_block(GimbalState(+179.0, 0.0, 0.0, 0.0))
    d = G.obs_block(GimbalState(-179.0, 0.0, 0.0, 0.0))
    check("and two degrees either side of the wrap are two degrees apart in "
          "the observation",
          float(np.abs(c - d).max()) < 0.05,
          f"{float(np.abs(c - d).max()):.5f}, against the 1.99 a normalised "
          f"angle would give")

    # But sin/cos still has to be a FAITHFUL encoding, or the wrap-freedom is
    # bought by throwing the angle away. Directions, both signs.
    fwd = G.obs_block(GimbalState(0.0, 0.0, 0.0, 0.0))
    aft = G.obs_block(GimbalState(180.0, 0.0, 0.0, 0.0))
    left = G.obs_block(GimbalState(90.0, 0.0, 0.0, 0.0))
    right = G.obs_block(GimbalState(-90.0, 0.0, 0.0, 0.0))
    check("dead ahead reads cos = +1, dead astern cos = -1",
          fwd[1] > 0.999 and aft[1] < -0.999)
    check("panned LEFT reads sin > 0 and panned RIGHT sin < 0 - the sign is "
          "the one in the parameter name",
          left[0] > 0.999 and right[0] < -0.999)

    # TILT HITS EXACTLY -1 AND +1 AT ITS STOPS. The range is asymmetric
    # (-65 up, +30 down), so a divide-by-max would put the up stop at -2.2.
    lo = G.obs_block(GimbalState(0.0, G.TILT_MIN_DEG, 0.0, 0.0))[2]
    hi = G.obs_block(GimbalState(0.0, G.TILT_MAX_DEG, 0.0, 0.0))[2]
    check("tilt reads exactly -1 fully UP and +1 fully DOWN, despite the "
          "range being asymmetric",
          abs(lo + 1.0) < 1e-12 and abs(hi - 1.0) < 1e-12,
          f"[{G.TILT_MIN_DEG:+.1f}, {G.TILT_MAX_DEG:+.1f}] deg -> "
          f"[{lo:+.6f}, {hi:+.6f}]; a divide-by-max would put the up stop at "
          f"{G.TILT_MIN_DEG / max(abs(G.TILT_MIN_DEG), abs(G.TILT_MAX_DEG)):+.2f}")
    check("and tilting DOWN increases that entry, so the sign matches "
          "tilt_down_deg",
          G.obs_block(GimbalState(0.0, 10.0, 0.0, 0.0))[2]
          > G.obs_block(GimbalState(0.0, -10.0, 0.0, 0.0))[2])

    # The rates are the ACHIEVED ones and they reach the ends of their range.
    sat = G.step_towards(GimbalState(0, 0, 0, 0), 1e6, 1e6, 0.02)
    o = G.obs_block(sat)
    check("a saturated servo reads +1 on both rate channels",
          abs(o[3] - 1.0) < 1e-9 and abs(o[4] - 1.0) < 1e-9)
    jam = G.step_towards(GimbalState(G.PAN_MAX_DEG, G.TILT_MAX_DEG, 0, 0),
                         1e6, 1e6, 0.02)
    o = G.obs_block(jam)
    check("a JAMMED servo reads 0 on both, while commanding full rate",
          o[3] == 0.0 and o[4] == 0.0,
          "what the servo did, not what it was told - CLAUDE.md 17.3")


def test_calibration():
    print("\n6. THE LIMITS ARE PLACEHOLDERS, AND THE FILE OVERRIDES THEM")

    check("LIMITS_MEASURED is False out of the box",
          G.LIMITS_MEASURED is False,
          "NO GIMBAL HAS BEEN CONNECTED. REALSENSE_PLAN 2.2 bench step 1 is "
          "commanded-vs-read-back at six positions from both directions, plus "
          "latency, settle and backlash")
    check("and limits_source says so rather than staying silent",
          "PLACEHOLDER" in G.limits_source(), G.limits_source())
    check("the placeholder tilt range is box_inspect.GimbalSpec's, NEGATED "
          "once because that file is up-positive and this one is down-positive",
          (G.TILT_MIN_DEG, G.TILT_MAX_DEG) == (-65.0, +30.0),
          "GimbalSpec is [-30, +65] up-positive, from REALSENSE_PLAN 11.1's "
          "tilt table. verify_fixlists 30 pins the negation.")

    root = tempfile.mkdtemp(prefix="gimbal_")
    try:
        # A MISSING FILE LEAVES THE PLACEHOLDERS AND THE FLAG FALSE.
        missing = os.path.join(root, "nope.json")
        lim = G.load_calibration(missing)
        check("a missing calibration file leaves the placeholders in force "
              "and LIMITS_MEASURED False",
              G.LIMITS_MEASURED is False and lim.measured is False
              and G.PAN_MAX_DEG == 180.0 and G.TILT_MAX_DEG == 30.0)
        check("and it names the missing path in limits_source",
              "nope.json" in G.limits_source(), G.limits_source())

        # A REAL FILE OVERRIDES, AND EVERYTHING DERIVED MOVES WITH IT.
        path = os.path.join(root, "cal.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"pan_min_deg": -150.0, "pan_max_deg": 150.0,
                       "tilt_min_deg": -40.0, "tilt_max_deg": 30.0,
                       "max_pan_rate_dps": 90.0, "max_tilt_rate_dps": 60.0,
                       "settle_s": 0.31, "measured": True,
                       "notes": "bench 2026-xx-xx"}, f)
        before = (G.SWEEP_PERIOD_S, G.SCAN_PERIOD_S)
        G.load_calibration(path)
        check("a calibration file overrides every limit",
              (G.PAN_MIN_DEG, G.PAN_MAX_DEG, G.TILT_MIN_DEG, G.TILT_MAX_DEG,
               G.MAX_PAN_RATE_DPS, G.MAX_TILT_RATE_DPS, G.SETTLE_S)
              == (-150.0, 150.0, -40.0, 30.0, 90.0, 60.0, 0.31))
        check("and LIMITS_MEASURED follows the FILE, not the act of loading one",
              G.LIMITS_MEASURED is True and "cal.json" in G.limits_source())

        # THE DERIVED VALUES MOVED TOO. This is the check that catches a
        # future `load_calibration` that updates the limits and forgets the
        # sweep table - CLAUDE.md 18.1, version-bumping one caller is not
        # version-bumping the project.
        check("EVERY DERIVED VALUE moved with them - the sweep periods are "
              "recomputed, not left stale",
              (G.SWEEP_PERIOD_S, G.SCAN_PERIOD_S) != before
              and G.SWEEP_PERIOD_S > 0.0 and G.SCAN_PERIOD_S > 0.0,
              f"{before[0]:.2f}/{before[1]:.2f} s -> "
              f"{G.SWEEP_PERIOD_S:.2f}/{G.SCAN_PERIOD_S:.2f} s at half the "
              f"rate and a narrower range")
        _, pans, tilts = _pan_trace(SweepRegime.CRUISE, 20001)
        check("and the SWEEP obeys the narrowed limits - it does not still "
              "run to 180",
              pans.max() <= 150.0 + 1e-9 and pans.min() >= -150.0 - 1e-9
              and tilts.max() <= 30.0 + 1e-9,
              f"pan [{pans.min():+.1f}, {pans.max():+.1f}], "
              f"tilt max {tilts.max():+.1f}")
        _, sp, _ = _pan_trace(SweepRegime.SCAN, 20001)
        check("both regimes stay inside the new rate ceiling",
              max(abs(np.diff(pans)).max() / (G.SWEEP_PERIOD_S / 20001),
                  abs(np.diff(sp)).max() / (G.SCAN_PERIOD_S / 20001))
              <= G.MAX_PAN_RATE_DPS * 1.01)

        # UNKNOWN KEYS ARE REFUSED. CLAUDE.md 18.1: a stale name is still a
        # valid name, and a misspelled key silently ignored leaves a
        # calibration file sitting there claiming a fix that never landed.
        bad = os.path.join(root, "typo.json")
        with open(bad, "w", encoding="utf-8") as f:
            json.dump({"pan_max": 150.0}, f)
        check("a MISSPELLED key is refused rather than silently ignored",
              _raises(lambda: G.load_calibration(bad), ValueError, "unknown"))

        # BOTH DIRECTIONS on the allowed set. `driver` is gimbal_driver.py's
        # nested half of the same bench run - feedback rate, latency,
        # read-back scatter, the two firmware sign conventions - none of which
        # is a kinematic limit. It must survive a load here, or one
        # measurement would have to be split across two files that could then
        # disagree. A refusal that also refused it would be a false alarm, and
        # CLAUDE.md 16.12 is what a false-alarming check costs.
        drv = os.path.join(root, "drv.json")
        with open(drv, "w", encoding="utf-8") as f:
            json.dump({"pan_max_deg": 120.0, "measured": True,
                       "driver": {"feedback_hz": 50.0, "latency_s": 0.04,
                                  "pan_sign": -1, "tilt_sign": 1}}, f)
        G.load_calibration(drv)
        check("a nested `driver` block rides alongside the limits without "
              "being refused, and without this module reading it",
              G.PAN_MAX_DEG == 120.0 and G.LIMITS_MEASURED is True
              and not hasattr(G.limits(), "driver"),
              "gimbal.py owns the kinematic limits and nothing else; "
              "gimbal_driver.py reads its own half of the same file")

        # A calibration that cannot be executed is refused loudly rather than
        # producing a gimbal that silently cannot move.
        for name, blob, why in (
                ("empty pan range", {"pan_min_deg": 10.0, "pan_max_deg": 10.0},
                 "pan range"),
                ("inverted tilt range",
                 {"tilt_min_deg": 40.0, "tilt_max_deg": -40.0}, "tilt range"),
                ("a zero rate", {"max_pan_rate_dps": 0.0}, "positive")):
            p2 = os.path.join(root, "b.json")
            with open(p2, "w", encoding="utf-8") as f:
                json.dump(blob, f)
            check(f"{name} is refused at load time, not discovered on the floor",
                  _raises(lambda: G.load_calibration(p2), ValueError, why))
    finally:
        _restore()
    check("the module is back on its placeholders after the calibration tests",
          G.LIMITS_MEASURED is False and G.PAN_MAX_DEG == 180.0)


def test_conventions():
    print("\n7. THE SIGN CONVENTIONS, ASSERTED THROUGH THE REAL FUSION")

    # CLAUDE.md 14.1: a unit-circle assertion does not test a FRAME. So this
    # pushes this module's angles through colour_fusion's REAL frame chain and
    # asks which way the camera ended up looking.
    import colour_fusion as CF
    import box_inspect as BI

    mount = CF.CameraMount(base_x_m=0.0, base_y_m=0.0, base_z_m=0.0)

    def look(pan=0.0, tilt=0.0):
        R, _ = CF.camera_to_odom((0.0, 0.0, 0.0), mount, pan, tilt)
        return R @ np.array([0.0, 0.0, 1.0])

    check("this module's TILT_MAX (down) really points the camera DOWN "
          "through colour_fusion, and TILT_MIN points it UP",
          look(tilt=G.TILT_MAX_DEG)[2] < -0.4
          and look(tilt=G.TILT_MIN_DEG)[2] > 0.4,
          f"tilt {G.TILT_MAX_DEG:+.0f} -> look z {look(tilt=G.TILT_MAX_DEG)[2]:+.3f}, "
          f"tilt {G.TILT_MIN_DEG:+.0f} -> look z {look(tilt=G.TILT_MIN_DEG)[2]:+.3f}")
    check("a positive pan really points it LEFT and a negative pan right",
          look(pan=90.0)[1] > 0.99 and look(pan=-90.0)[1] < -0.99)

    # THE NEGATION, PINNED. box_inspect is up-positive, this file is
    # down-positive, and the repo will always hold both because a human with a
    # protractor should not have to negate.
    g = BI.GimbalSpec()
    check("the tilt limits are box_inspect.GimbalSpec's, negated exactly once",
          G.TILT_MIN_DEG == -g.tilt_max_deg and G.TILT_MAX_DEG == -g.tilt_min_deg,
          f"GimbalSpec up-positive [{g.tilt_min_deg:+.0f}, "
          f"{g.tilt_max_deg:+.0f}] -> down-positive "
          f"[{G.TILT_MIN_DEG:+.0f}, {G.TILT_MAX_DEG:+.0f}]")
    check("and every angle the CRUISE sweep commands is one GimbalSpec would "
          "also accept, once negated",
          all(g.tilt_ok(-G.sweep_angles(float(t), SweepRegime.CRUISE)[1])
              for t in np.linspace(0.0, G.SWEEP_PERIOD_S, 2000)))

    # The near field WAS a mechanical limit no sweep could fix. It is not one
    # any more: measure_near_field.py ran on 2026-09-07 and the minimum range
    # came back BELOW the lens height, so the disc is gone and the near floor
    # is bounded by the bottom of the vertical FOV instead - which IS a tilt
    # question. Both sides of the clamp are asserted, because a check on the
    # live value alone would pass for any absurd range under the lens and the
    # unclamped formula alone threw ValueError the day the range moved.
    check(f"NEAR_FIELD_BLIND_M is derived from the minimum range and the lens "
          f"height, not typed, and is ZERO ({G.NEAR_FIELD_BLIND_M:.4f} m)",
          abs(G.NEAR_FIELD_BLIND_M
              - math.sqrt(max(G.MIN_RANGE_M ** 2
                              - G.CAMERA_HEIGHT_M ** 2, 0.0))) < 1e-12
          and G.NEAR_FIELD_BLIND_M == 0.0
          and abs(math.sqrt(max(0.52 ** 2 - G.CAMERA_HEIGHT_M ** 2, 0.0))
                  - 0.3244) < 5e-4,
          "At the old 0.52 spec figure this read 0.3244 m and reproduced "
          "REALSENSE_PLAN 18.3's 'cam 0.40 m -> floor invisible within "
          "0.332 m' from different arithmetic. At the measured 0.35 it is "
          "zero: the floor directly under the lens is 0.4064 m away, already "
          "outside the minimum range.")
    check("the mirrored camera height and minimum range agree with "
          "colour_fusion, which owns them",
          G.CAMERA_HEIGHT_M == CF.CameraMount().base_z_m
          and G.MIN_RANGE_M == CF.MIN_RANGE_M,
          f"{G.CAMERA_HEIGHT_M} / {G.MIN_RANGE_M}. They are mirrored rather "
          f"than imported because this module must load without "
          f"colour_fusion; verify_fixlists 30 pins the pairs.")


def main():
    print("=" * 74)
    print("THE GIMBAL - one definition, two regimes, a servo that cannot "
          "teleport")
    print("=" * 74)
    test_clamp()
    test_sweep_deterministic()
    test_sweep_dwell()
    test_scan_regime()
    test_rate_limit()
    test_action()
    test_obs_block()
    test_calibration()
    test_conventions()
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed"
          if bad else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
