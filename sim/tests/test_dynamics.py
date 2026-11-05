"""Verification for sim/tank_dynamics.py.

The point of an analytic body is that it reproduces MEASURED behaviour. So
every test here checks the simulator against a number that was measured on the
real tank, not against another piece of code.

  1. the actuator step responses, against the measured time constants
  2. the yaw response curve, against every measured row of tank_spec.json
  3. stopping distance, against the measured CHASSIS coast (S.STOPPING_DISTANCE_M)
  4. the arc integrator, against a 200x finer Euler reference
  5. saturation preserves the differential ratio (the bring-up failure)
  6. int8 quantisation granularity
  7. the (v, w) action box is entirely executable, which is why V_MAX is 0.31
  8. reverse, straight-line and pure-pivot sanity
  9. the EMA and batching behave

Run:
    /mnt/ssd/simTankJetson/.venv/bin/python sim/tests/test_dynamics.py
"""

from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from sim import tank_spec_sim as S                          # noqa: E402
from sim.tank_dynamics import TankDynamics                  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


def fresh(n=1, quantise=False, rise_variable=True):
    d = TankDynamics(n, quantise=quantise, rise_tau_variable=rise_variable)
    d.set_nominal()
    return d


def drive_open_loop(d, wl_target, wr_target, steps):
    """Bypass the command path and drive the wheels directly, which is what
    the bench measurements did."""
    tl = torch.full((d.n,), float(wl_target))
    tr = torch.full((d.n,), float(wr_target))
    trace = []
    for _ in range(steps):
        d.wl = d._lag(d.wl, tl)
        d.wr = d._lag(d.wr, tr)
        d.v = S.WHEEL_RADIUS_M * 0.5 * (d.wl + d.wr)
        d.w = d.yaw_gain * (d.wr - d.wl)
        d._integrate()
        trace.append((float(d.wl[0]), float(d.v[0]), float(d.w[0])))
    return trace


# --------------------------------------------------------------------------
# 1. actuator step responses vs the measured time constants
# --------------------------------------------------------------------------

def test_step_response():
    print("\n1. actuator step response vs measured time constants")

    # Rising to the operating point: 63.2% of target at t = tau = 0.061 s.
    for target, tau in S.RISE_TAU_KNOTS:
        d = fresh()
        n = int(round(tau / S.CONTROL_DT))
        trace = drive_open_loop(d, target, target, n)
        got = trace[-1][0] / target
        check(f"rise to {target:.2f} rad/s reaches 63% at tau={tau:.3f} s",
              abs(got - 0.632) < 0.03, f"got {got * 100:.1f}%")

    # Falling from speed: 36.8% remaining at t = fall tau.
    d = fresh()
    drive_open_loop(d, 7.4, 7.4, 400)              # settle at 7.4
    start = float(d.wl[0])
    n = int(round(S.FALL_TAU_S / S.CONTROL_DT))
    trace = drive_open_loop(d, 0.0, 0.0, n)
    got = trace[-1][0] / start
    check(f"fall from 7.4 rad/s leaves 37% at tau={S.FALL_TAU_S:.3f} s",
          abs(got - 0.368) < 0.03, f"got {got * 100:.1f}%")

    # The asymmetry itself, which is what shapes steering.
    ratio = S.FALL_TAU_S / S.RISE_TAU_KNOTS[-1][1]
    # On the FLOOR the two are close (MID360_PLAN 7, 8.14). The old 4-7x was measured with the tracks
    # in the air, against a table that read 61 ms at speed.
    check("on the floor coasting and driving are close, as the chassis measured",
          0.5 <= ratio <= 1.5, f"fall/rise = {ratio:.1f}x")

    # A commanded reversal must take the DRIVING branch, not the coast
    # branch. Compare it against what coasting would have given over the same
    # interval, which is the meaningful comparison.
    d = fresh()
    drive_open_loop(d, 5.0, 5.0, 400)
    before = float(d.wl[0])
    drive_open_loop(d, -5.0, -5.0, 3)
    moved_drive = before - float(d.wl[0])

    d = fresh()
    drive_open_loop(d, 5.0, 5.0, 400)
    drive_open_loop(d, 0.0, 0.0, 3)          # coast branch, same 3 steps
    moved_coast = before - float(d.wl[0])

    # The error is twice as large, so a reversal on the driving tau moves further than a coast does
    # on its shorter one. What matters is that it takes the DRIVING branch, not that the gap is large.
    check("a commanded reversal takes the driving branch, moving faster "
          "than a coast would",
          moved_drive > 1.3 * moved_coast,
          f"reversal moved {moved_drive:.3f} rad/s, coast {moved_coast:.3f}")


# --------------------------------------------------------------------------
# 2. the measured yaw response curve, every row characterize.py wrote
# --------------------------------------------------------------------------

def test_yaw_curve():
    print("\n2. yaw response vs every measured row of tank_spec.json")
    # (wheel differential rad/s, measured yaw rate rad/s) from characterize.py B1
    measured = [
        (2.480, 0.6566),
        (4.920, 1.3070),
        (8.187, 2.1411),
        (12.295, 3.1832),
        (14.962, 3.8968),
    ]
    worst = 0.0
    for diff, want in measured:
        d = fresh()
        half = diff / 2.0
        drive_open_loop(d, -half, half, 600)       # settle
        got = float(d.w[0])
        err = abs(got - want) / want
        worst = max(worst, err)
        check(f"differential {diff:6.3f} rad/s -> yaw {want:.4f} rad/s",
              err < 0.04, f"got {got:.4f}, {err * 100:.1f}% off")
    check("every measured row reproduced within 4%", worst < 0.04,
          f"worst {worst * 100:.1f}%")

    # A pure pivot must not translate the robot.
    d = fresh()
    drive_open_loop(d, -4.0, 4.0, 200)
    check("a pure pivot does not move the robot",
          abs(float(d.x[0])) < 1e-6 and abs(float(d.y[0])) < 1e-6,
          f"x={float(d.x[0]):.2e} y={float(d.y[0]):.2e}")


# --------------------------------------------------------------------------
# 3. stopping distance
# --------------------------------------------------------------------------

def test_stopping_distance():
    print(f"\n3. stopping distance vs the measured {S.STOPPING_DISTANCE_M} m (chassis)")
    d = fresh()
    top = S.MAX_BODY_SPEED_MS / S.WHEEL_RADIUS_M
    drive_open_loop(d, top, top, 1200)             # settle at full speed
    v0 = float(d.v[0])
    check("reaches the measured 0.36 m/s top speed",
          abs(v0 - S.MAX_BODY_SPEED_MS) < 0.005, f"got {v0:.4f} m/s")

    x0 = float(d.x[0])
    drive_open_loop(d, 0.0, 0.0, 500)              # 10 s, well past settling
    # drive_open_loop bypasses step(), so the wheel dead time is added back here: the tank carries
    # on at full speed for that long before the coast even begins.
    travelled = float(d.x[0]) - x0 + v0 * S.CMD_DEAD_STEPS_NOMINAL * S.CONTROL_DT
    err = abs(travelled - S.STOPPING_DISTANCE_M) / S.STOPPING_DISTANCE_M
    check("stopping distance matches the measurement",
          err < 0.20, f"got {travelled:.4f} m vs {S.STOPPING_DISTANCE_M} m, "
                     f"{err * 100:.1f}% off")
    # A pure exponential under-predicts the measured coast by ~15%: the real
    # decay fits linear slightly better (R^2 0.965 vs 0.946), and clipping
    # encoder quantisation noise at zero biases the measured integral upward.
    # 20% brackets both effects without hiding a real modelling error.

    # Settling time. The old target of 1.82 s came from Phase B2's
    # stopping_time_s, which was the time to reach 98% of an integrated path
    # that kept growing on pose noise after the robot had already stopped.
    # For a first-order lag the honest figure is tau*ln(50).
    d = fresh()
    drive_open_loop(d, top, top, 1200)
    n = 0
    while float(d.v[0]) > 0.02 * S.MAX_BODY_SPEED_MS and n < 1000:
        drive_open_loop(d, 0.0, 0.0, 1)
        n += 1
    settle = n * S.CONTROL_DT
    expect_settle = S.FALL_TAU_S * math.log(50.0)
    check(f"settles to 2% of top speed in about tau*ln(50) = "
          f"{expect_settle:.2f} s",
          abs(settle - expect_settle) < 0.25,
          f"got {settle:.2f} s, expected {expect_settle:.2f} s")


# --------------------------------------------------------------------------
# 4. the arc integrator
# --------------------------------------------------------------------------

def test_integrator():
    print("\n4. exact arc integration vs a 200x finer Euler reference")
    for v, w, secs in [(0.31, 0.0, 3.0), (0.31, 0.6, 3.0),
                       (0.20, -0.45, 5.0), (-0.10, 0.30, 2.0)]:
        d = fresh()
        d.v[:] = v
        d.w[:] = w
        steps = int(secs / S.CONTROL_DT)
        for _ in range(steps):
            d._integrate()

        # Reference: plain Euler at 200x the rate, a completely different
        # discretisation of the same continuous system.
        sub = 200
        dt = S.CONTROL_DT / sub
        x = y = yaw = 0.0
        for _ in range(steps * sub):
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
            yaw += w * dt
        err = math.hypot(float(d.x[0]) - x, float(d.y[0]) - y)
        check(f"v={v:+.2f} w={w:+.2f} over {secs:.0f}s matches to <1 mm",
              err < 1e-3, f"error {err * 1000:.3f} mm")

    # A closed circle must return to the start. Pick w so that a whole
    # number of control steps is exactly one revolution, otherwise the test
    # measures its own rounding rather than the integrator.
    d = fresh()
    steps = 524
    w = 2 * math.pi / (steps * S.CONTROL_DT)     # 0.59954 rad/s, under W_MAX
    d.v[:] = 0.31
    d.w[:] = w
    for _ in range(steps):
        d._integrate()
    err = math.hypot(float(d.x[0]), float(d.y[0]))
    arc = 0.31 * steps * S.CONTROL_DT
    yaw_err = abs(float(d.yaw[0]))
    check("a full circle closes to within 20 um over 3.25 m of arc",
          err < 20e-6,
          f"closure error {err * 1e6:.2f} um over {arc:.2f} m of arc")

    # Prove the residual is float32 round-off and not a modelling error: for
    # a circle, a heading error of e leaves a position error of exactly R*e.
    # If the integrator were wrong the two would not agree.
    radius = 0.31 / w
    check("and the residual is entirely explained by float32 round-off in the "
          "accumulated heading, so the integrator itself is exact",
          abs(err - radius * yaw_err) < 1e-6,
          f"closure {err * 1e6:.2f} um vs R x yaw_err "
          f"{radius * yaw_err * 1e6:.2f} um (yaw error {yaw_err:.2e} rad)")


# --------------------------------------------------------------------------
# 5. saturation, the bring-up failure
# --------------------------------------------------------------------------

def test_saturation():
    print("\n5. saturation scales both wheels, it does not clip each")
    d = fresh()
    # Ask for more than the drivetrain can do, with a turn mixed in.
    v = torch.tensor([0.9])
    w = torch.tensor([0.5])
    wl, wr = d.cmd_to_wheels(v, w)

    want_ratio = ((v - 0.5 * S.TRACK_WIDTH_EFF_M * w) /
                  (v + 0.5 * S.TRACK_WIDTH_EFF_M * w)).item()
    got_ratio = (wl / wr).item()
    check("the turn ratio survives saturation intact",
          abs(got_ratio - want_ratio) < 1e-5,
          f"wanted {want_ratio:.6f}, got {got_ratio:.6f}")
    check("and the peak wheel lands exactly on the ceiling",
          abs(max(abs(wl.item()), abs(wr.item())) - S.WHEEL_MAX_RADPS) < 1e-4,
          f"peak {max(abs(wl.item()), abs(wr.item())):.4f}")

    # What independent clipping would have done, for the record.
    raw_l = ((v - 0.5 * S.TRACK_WIDTH_EFF_M * w) / S.WHEEL_RADIUS_M).item()
    raw_r = ((v + 0.5 * S.TRACK_WIDTH_EFF_M * w) / S.WHEEL_RADIUS_M).item()
    clip_l = max(-S.WHEEL_MAX_RADPS, min(S.WHEEL_MAX_RADPS, raw_l))
    clip_r = max(-S.WHEEL_MAX_RADPS, min(S.WHEEL_MAX_RADPS, raw_r))
    diff_scaled = abs(wr.item() - wl.item())
    diff_clipped = abs(clip_r - clip_l)
    check("independent clipping would have destroyed the differential, which "
          "is exactly what happened on hardware",
          diff_clipped < 0.25 * diff_scaled,
          f"scaled keeps {diff_scaled:.3f} rad/s, clipping keeps "
          f"{diff_clipped:.3f}")


# --------------------------------------------------------------------------
# 6. quantisation
# --------------------------------------------------------------------------

def test_quantisation():
    print("\n6. int8 board quantisation")
    d = fresh(quantise=True)
    vals = torch.linspace(0.0, 3.0, 601)
    q = d._quantise(vals)
    uniq = torch.unique(q)
    gaps = torch.diff(uniq)
    step = float(gaps.median())
    check("the speed granularity is about 0.2 rad/s",
          abs(step - 1.0 / S.COUNTS_PER_RADPS) < 1e-4,
          f"got {step:.4f}, expected {1.0 / S.COUNTS_PER_RADPS:.4f}")
    check("quantisation never exceeds half a step of error",
          float((q - vals).abs().max()) <= 0.5 / S.COUNTS_PER_RADPS + 1e-6)
    check("and it clamps at the board's int8 limit",
          float(d._quantise(torch.tensor([99.0]))[0]) <=
          S.MAX_SPEED_COUNTS / S.COUNTS_PER_RADPS + 1e-6)


# --------------------------------------------------------------------------
# 7. the action box is fully executable
# --------------------------------------------------------------------------

def test_action_box():
    print("\n7. every corner of the (v, w) action box is physically reachable")
    d = fresh()
    corners = [(S.V_MAX, S.W_MAX), (S.V_MAX, -S.W_MAX),
               (S.V_MIN, S.W_MAX), (S.V_MIN, -S.W_MAX),
               (S.V_MAX, 0.0), (0.0, S.W_MAX)]
    worst = 0.0
    for v, w in corners:
        wl, wr = d.cmd_to_wheels(torch.tensor([v]), torch.tensor([w]))
        peak = max(abs(wl.item()), abs(wr.item()))
        worst = max(worst, peak)
        check(f"v={v:+.3f} w={w:+.2f} needs {peak:.3f} rad/s, ceiling "
              f"{S.WHEEL_MAX_RADPS:.3f}",
              peak <= S.WHEEL_MAX_RADPS + 1e-6)
    check("nothing in the action box ever saturates",
          worst <= S.WHEEL_MAX_RADPS + 1e-6,
          f"worst corner {worst:.4f} of {S.WHEEL_MAX_RADPS:.4f}")

    # And the old box would NOT have been reachable, which is why V_MAX moved.
    wl, wr = d.cmd_to_wheels(torch.tensor([0.36]), torch.tensor([0.6]))
    raw = (0.36 + 0.5 * S.TRACK_WIDTH_EFF_M * 0.6) / S.WHEEL_RADIUS_M
    check("the old V_MAX 0.36 with W_MAX 0.6 would have saturated, "
          "which is the failure that made capping speed hurt steering",
          raw > S.WHEEL_MAX_RADPS,
          f"would need {raw:.3f} rad/s of {S.WHEEL_MAX_RADPS:.3f}")


# --------------------------------------------------------------------------
# 8. closed-loop sanity
# --------------------------------------------------------------------------

def test_closed_loop():
    print("\n8. closed-loop driving sanity")
    d = fresh(quantise=True)
    av = torch.full((1,), S.V_MAX)
    aw = torch.zeros(1)
    for _ in range(500):                     # 10 s
        d.step(av, aw)
    check("straight-line speed converges on V_MAX",
          abs(float(d.v[0]) - S.V_MAX) < 0.01,
          f"got {float(d.v[0]):.4f} of {S.V_MAX:.4f}")
    check("and it went straight", abs(float(d.y[0])) < 1e-6)
    dist = float(d.x[0])
    check("distance travelled is consistent with the speed",
          abs(dist - S.V_MAX * 10.0) < 0.20, f"{dist:.3f} m in 10 s")

    # A commanded W_MAX does not produce exactly W_MAX, and both reasons are
    # real hardware, not simulation error:
    #
    #   1. the command conversion uses the effective track width 0.168, so it
    #      implies a yaw gain of r/L = 0.2619, while the tank's measured gain
    #      is 0.2583. The deployed node has the same 1.4% mismatch, so the sim
    #      should reproduce it rather than hide it.
    #   2. the board quantises each wheel to an int8, and a symmetric pivot
    #      rounds both wheels outward, which widens the differential.
    d = fresh(quantise=False)
    for _ in range(300):
        d.step(torch.zeros(1), torch.full((1,), S.W_MAX))
    unquantised = float(d.w[0])
    predicted = S.W_MAX * S.YAW_GAIN / (S.WHEEL_RADIUS_M / S.TRACK_WIDTH_EFF_M)
    check("without quantisation the turn rate matches the controller's own "
          "1.4% model mismatch exactly",
          abs(unquantised - predicted) < 2e-3,
          f"got {unquantised:.4f}, predicted {predicted:.4f}")

    d = fresh(quantise=True)
    for _ in range(300):
        d.step(torch.zeros(1), torch.full((1,), S.W_MAX))
    check("with quantisation the turn rate stays within 6% of W_MAX",
          abs(float(d.w[0]) - S.W_MAX) < 0.06 * S.W_MAX,
          f"got {float(d.w[0]):.4f} of {S.W_MAX}")

    d = fresh(quantise=True)
    for _ in range(300):
        d.step(torch.full((1,), S.V_MIN), torch.zeros(1))
    check("reverse works and goes backwards",
          float(d.v[0]) < -0.09 and float(d.x[0]) < -0.4,
          f"v={float(d.v[0]):.4f}, x={float(d.x[0]):.3f}")

    # The EMA is state, and it is what the observation carries.
    d = fresh(quantise=False)
    d.step(torch.full((1,), 1.0), torch.zeros(1))
    check("one EMA step moves 1 - CMD_EMA of the way to the target",
          abs(float(d.cmd_v[0]) - (1.0 - S.CMD_EMA)) < 1e-6, f"got {float(d.cmd_v[0]):.4f}")
    tau_ema = -S.CONTROL_DT / math.log(S.CMD_EMA)
    check("the command filter lands inside one 80 ms decision, well inside the actuator lag",
          tau_ema < 0.05, f"{tau_ema:.4f} s")


# --------------------------------------------------------------------------
# 8b. the slack and the push, pinned to the chassis timed on one clock
# --------------------------------------------------------------------------

def test_slack_and_push():
    print("\n8b. the track slack and the push, against MID360_PLAN 8.14")
    W = 3.82 * S.WHEEL_RADIUS_M / (0.5 * S.TRACK_WIDTH_EFF_M)      # what the test turned at
    HOLD, REST = 60, 60                                            # steps, 1.2 s each

    def moves(way_of, n=4, slack=True):
        d = TankDynamics(1)
        d.set_slack(slack)
        d.reset_idx(torch.tensor([0]), randomise=False)
        d.set_nominal()
        d.gap_l[:] = 0.0
        out = []
        for m in range(n):
            way = way_of(m)
            body, enc = [], []
            for i in range(HOLD + REST):
                d.step(torch.zeros(1), torch.tensor([W * way if i < HOLD else 0.0]))
                body.append(float(d.w[0]) * way)
                enc.append(float(d.enc_w[0]) * way)
            out.append((body, enc))
        return out[-1]

    def at(series, level, start=0, rising=True):
        for i in range(start, len(series)):
            if (series[i] > level) == rising:
                return (i - start + 1) * S.CONTROL_DT * 1e3
        return float("nan")

    same, same_enc = moves(lambda m: 1.0)
    rev, rev_enc = moves(lambda m: 1.0 if m % 2 else -1.0)
    settled = sum(same[HOLD - 8:HOLD]) / 8
    s63, r63 = at(same, 0.63 * settled), at(rev, 0.63 * settled)
    stop37 = at(same, 0.37 * settled, HOLD, False)
    check("63% going the same way lands on the measured 232 ms", abs(s63 - 232) <= 30, f"{s63:.0f} ms")
    check("63% after a reversal lands on the measured 504 ms", abs(r63 - 504) <= 30, f"{r63:.0f} ms")
    check("a stop falls to 37% at the measured 251 ms", abs(stop37 - 251) <= 30, f"{stop37:.0f} ms")
    check("so a reversal costs about the 243-272 ms measured", 200 <= r63 - s63 <= 320, f"{r63 - s63:.0f} ms")
    check("the slack changes where it settles by nothing, bar a rise that started later",
          abs(sum(rev[HOLD - 8:HOLD]) / 8 - settled) < 0.05, f"{sum(rev[HOLD - 8:HOLD]) / 8:.3f} {settled:.3f}")
    moved = at(rev, 0.12)
    check("ON A REVERSAL THE ENCODERS READ SPEED WHILE THE BODY HAS NOT MOVED, which is the point",
          rev_enc[int(moved / 20) - 3] > 0.5 * settled, f"encoders {rev_enc[int(moved / 20) - 3]:.2f} just before the body moves at {moved:.0f} ms")
    off, _ = moves(lambda m: 1.0 if m % 2 else -1.0, slack=False)
    check("with the slack off a reversal is a plain start", abs(at(off, 0.63 * settled) - s63) <= 40, f"{at(off, 0.63 * settled):.0f} ms")

    from cmd_lead import CommandLead, GAIN_DOWN, GAIN_UP, TAU_S
    check("the push is the same numbers as the robot's", (GAIN_UP, GAIN_DOWN, TAU_S) ==
          (S.CMD_LEAD_GAIN_UP, S.CMD_LEAD_GAIN_DOWN, S.CMD_LEAD_TAU_S), f"{GAIN_UP} {GAIN_DOWN} {TAU_S}")
    d = TankDynamics(1)
    d.set_nominal()
    rob = CommandLead(max_radps=float(d.wheel_max[0]))
    rng = torch.Generator().manual_seed(7)
    worst = 0.0
    for _ in range(400):
        tl, tr = (torch.rand(2, generator=rng) * 12.0 - 6.0).tolist()
        a, b = d._lead(torch.tensor([tl]), torch.tensor([tr]), None)
        ra, rb = rob.step(tl, tr, S.CONTROL_DT)
        worst = max(worst, abs(float(a[0]) - ra), abs(float(b[0]) - rb))
    check("and it computes what cmd_lead.CommandLead computes, limit included", worst < 1e-3, f"worst {worst:.5f} rad/s")
    d.lead_l[:] = 4.0
    d.lead_r[:] = 4.0
    a, _ = d._lead(torch.zeros(1), torch.zeros(1), torch.tensor([True]))
    check("where safety acted exactly its command goes through, and the filter forgets",
          float(a[0]) == 0.0 and float(d.lead_l[0]) == 0.0, f"{float(a[0])} {float(d.lead_l[0])}")


# --------------------------------------------------------------------------
# 9. batching and randomisation
# --------------------------------------------------------------------------

def test_batching():
    print("\n9. batching and domain randomisation")
    n = 64
    d = TankDynamics(n)
    d.set_nominal()
    av = torch.full((n,), 0.2)
    aw = torch.linspace(-S.W_MAX, S.W_MAX, n)
    for _ in range(100):
        d.step(av, aw)
    check("all 64 environments advanced", bool(torch.all(d.x != 0)))
    check("turn rate is monotonic in commanded turn rate",
          bool(torch.all(torch.diff(d.w) > -1e-6)))

    # Identical envs must stay bit-identical; different ones must diverge.
    d2 = TankDynamics(4)
    d2.set_nominal()
    for _ in range(50):
        d2.step(torch.full((4,), 0.25), torch.full((4,), 0.3))
    check("identical environments stay identical",
          bool(torch.allclose(d2.x, d2.x[0].expand(4), atol=0)))

    d3 = TankDynamics(256)
    idx = torch.arange(256)
    d3.reset_idx(idx, randomise=True)
    check("randomisation spreads the track width",
          float(d3.track_width.std()) > 1e-4)
    check("randomisation keeps the yaw gain in the stated range",
          bool(torch.all(d3.yaw_gain >= S.YAW_GAIN * S.RAND_YAW_GAIN[0] - 1e-6)
               and torch.all(d3.yaw_gain <=
                             S.YAW_GAIN * S.RAND_YAW_GAIN[1] + 1e-6)))
    check("the yaw-pull range covers the measured +1.9 deg/m mechanical pull",
          float(d3.yaw_pull.max()) >= math.radians(1.9)
          and float(d3.yaw_pull.min()) <= -math.radians(1.9))

    # The pull must SURVIVE quantisation - the reason the wheel-bias model
    # was replaced. A commanded straight line with a +1.9 deg/m pull must
    # actually curve at +1.9 deg/m, not at 0 or at a full-count 5x.
    d4 = TankDynamics(1)
    d4.set_nominal()
    d4.yaw_pull[:] = math.radians(1.9)          # the measured value exactly
    for _ in range(500):                        # 10 s at V_MAX, ~3.1 m
        d4.step(torch.full((1,), S.V_MAX), torch.zeros(1))
    dist = math.hypot(float(d4.x[0]), float(d4.y[0]))
    pull_deg_per_m = math.degrees(float(d4.yaw[0])) / dist
    check("a commanded straight line curves at the measured pull rate",
          abs(pull_deg_per_m - 1.9) < 0.3,
          f"{pull_deg_per_m:+.2f} deg/m over {dist:.2f} m, want +1.90")

    # Reset must actually clear motion.
    d3.set_nominal()
    for _ in range(20):
        d3.step(torch.full((256,), 0.3), torch.zeros(256))
    d3.reset_idx(torch.arange(0, 128), randomise=False)
    check("reset zeroes motion for the selected envs only",
          bool(torch.all(d3.v[:128] == 0) and torch.all(d3.v[128:] != 0)))


def main():
    print("=" * 74)
    print("sim/tank_dynamics.py verification")
    print("=" * 74)
    print(S.summary())
    test_step_response()
    test_yaw_curve()
    test_stopping_distance()
    test_integrator()
    test_saturation()
    test_quantisation()
    test_action_box()
    test_closed_loop()
    test_slack_and_push()
    test_batching()

    print("\n" + "=" * 74)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
