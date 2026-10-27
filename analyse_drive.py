"""analyse_drive.py - read a drive log and say WHY the tank steered badly.

    /mnt/ssd/tank_venv/bin/python analyse_drive.py logs/drive_v3_<stamp>.jsonl

or just the newest, which is what you usually want:

    /mnt/ssd/tank_venv/bin/python analyse_drive.py \
        "$(ls -t logs/drive_v3_*.jsonl | head -1)"

THE INTERPRETER IS NOT OPTIONAL. The Jetson's login shell is a conda base env
whose `python3` has no numpy.

Five measurements, each of which separates one candidate cause from another.
It exists because four of this project's diagnoses have been log INFERENCES
that a bench measurement then killed (CLAUDE.md 16.7), and the common thread
was reading an aggregate without the control that makes it mean something.
Every table here carries its own control.

  1. MAP CAGE          is the nearest return growing closer with DISTANCE
                       DRIVEN, and does it survive a full stop? If so it is
                       MEMORY, not geometry - the room did not change, the
                       map did. Distance comes from the ENCODERS: the first
                       version of this section summed pose deltas and was
                       therefore told the tank had travelled 26.9 m over a
                       stretch it spent latched in ESTOP, which is the
                       construction CLAUDE.md 16.1 retired. It also binned
                       by log DURATION over ten, so an 84-minute log with
                       eight minutes of driving got 505 s buckets and the
                       whole ramp collapsed into bucket one - and it then
                       printed "the near returns are real geometry" about a
                       map that had gone from 1.35 m to 0.10 m. Every
                       statistic here now also excludes steps where the
                       estimator is dead or the pose is frozen, and the
                       section REFUSES a verdict rather than guessing when
                       there is no clean baseline or under 2 m of driving.
  2. STEERING SIGN     does the policy turn toward the waypoint? Split by
                       whether the map is clean, because a frame or sign bug
                       fails in BOTH halves and a map fault only in one.
  3. OVERSHOOT         how far past the waypoint bearing does it go after
                       crossing it? Reported separately for a clean and a
                       caged map, for the same reason.
  4. POSE LAG          cross-correlate the pose-differenced yaw rate against
                       obs 14. Only peaks strictly INSIDE the sweep are
                       reported: a near-constant-rate spin makes the
                       correlation monotone, so a boundary peak is a window
                       artefact and not a lag. That distinction is the whole
                       reason POSE_LEAD_S is 0.26 and not 0.46.
  5. TURN AND DRIVE    does forward speed actually depend on heading error,
                       or are the two commands independent?

Reads the same jsonl step_logger writes. Needs numpy, nothing else.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

# The Jetson's login shell is a conda base env with no numpy, so a bare
# `python3 <this>` dies on the import below with a traceback and no hint.
# Say what to run instead. A tool that is only ever used on the robot should
# not make its operator diagnose its own dependencies.
try:
    import numpy as np
except ModuleNotFoundError:                                  # noqa: F401
    import os as _os
    import sys as _sys
    _venv = "/mnt/ssd/tank_venv/bin/python"
    _me = _os.path.basename(_os.path.abspath(__file__))
    print(f"{_me}: numpy is missing from {_sys.executable}\n")
    print("This is almost certainly the wrong interpreter. Run:\n")
    if _os.path.exists(_venv):
        print(f"    {_venv} {_me} {' '.join(_sys.argv[1:])}".rstrip())
    else:
        print(f"    <your venv>/bin/python {_me}")
    print("\n(the deployment venv, the same one run_tank.sh uses)")
    raise SystemExit(2)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sim"))
import tank_spec_sim as S                                    # noqa: E402
import sensor_fan as FAN                                     # noqa: E402
from ray_extractor import RAY_MIN_M as RX_RAY_MIN            # noqa: E402

# Rays are cast from the SENSOR; this is how far the collision envelope's
# front face sits ahead of it, so a forward ray reading R is R - this of air
# in front of the bumper. Same identity tank_api.RuntimeConfig derives the
# stop distance from.
FRONT_FROM_SENSOR_M = 0.5 * S.LENGTH_M - S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M

R_WHEEL = S.WHEEL_RADIUS_M
TRACK = S.TRACK_WIDTH_EFF_M


# THE PAN LIMITS, DERIVED. Typed here they would go stale the first time a
# bench run widened them, and the whole point of `gimbal.py` is that both the
# robot and the simulator read one definition. Falls back to a plain full
# circle when `gimbal` will not import, so a log can still be read on a
# machine that has none of the hardware modules.
try:
    import gimbal as _GIM
    _GIM.load_calibration()
    _GIMLIM = (_GIM.PAN_MIN_DEG, _GIM.PAN_MAX_DEG)
except Exception:                                          # noqa: BLE001
    _GIMLIM = (-180.0, 180.0)


def load(path):
    steps, events = [], []
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") == "step":
                steps.append(d)
            elif d.get("type") == "event":
                events.append(d)
    return steps, events


class Drive:
    """Vectorised view of one log, plus the quantities the log does not store.

    `wl`/`wr` are what the safety layer APPLIED, so inverting them recovers
    the command the tank actually received rather than the one the policy
    asked for - which is the number that explains the motion.
    """

    def __init__(self, steps, events):
        self.steps = steps
        self.events = events
        g = lambda k, d=0.0: np.array([s.get(k, d) for s in steps], float)
        self.t = g("t")
        self.x, self.y, self.yaw = g("x"), g("y"), g("yaw")
        self.v, self.w = g("v"), g("w")
        self.wl, self.wr = g("wl"), g("wr")
        self.mode = np.array([s.get("mode", "") for s in steps])
        self.state = np.array([s.get("state", "") for s in steps])
        self.uyaw = np.unwrap(self.yaw)
        # THE POSE THE POLICY ACTUALLY STEERS ON. `yaw` is FAST-LIO's raw
        # output; `yawp` is that advanced by POSE_LEAD_S plus the measured
        # odom arrival age, and it is `yawp` that reaches the policy, the
        # planner and the arrival check (control_node_v3._lead_pose). Section
        # 4 used to measure `yaw` while its own title said it measured the
        # pose the policy steers on, and CLAUDE.md 21.3 then concluded the
        # pose age was "inside what model_3000 learned against" from the
        # wrong number. Both are reported now, and which is which is stated.
        _yp = [s.get("yawp") for s in steps]
        self.has_yawp = any(z is not None for z in _yp)
        self.uyawp = (np.unwrap(np.array([self.yaw[i] if z is None else z
                                          for i, z in enumerate(_yp)], float))
                      if self.has_yawp else None)
        self.v_cmd = 0.5 * (self.wl + self.wr) * R_WHEEL
        self.w_cmd = (self.wr - self.wl) * R_WHEEL / TRACK
        n_fan = FAN.N_FAN
        self.min_fan = np.array([min(s["rays"][:n_fan]) if s.get("rays")
                                 else np.inf for s in steps])
        self.min_all = np.array([min(s["rays"]) if s.get("rays") else np.inf
                                 for s in steps])
        self.n_wps = np.array([len(s.get("wps") or ()) for s in steps])
        self.wp_bear = np.full(len(steps), np.nan)
        for i, s in enumerate(steps):
            wps = s.get("wps") or ()
            if wps:
                b = math.atan2(wps[0][1] - self.y[i], wps[0][0] - self.x[i])
                self.wp_bear[i] = (b - self.yaw[i] + math.pi) % (2 * math.pi) \
                    - math.pi
        # DISTANCE DRIVEN, INTEGRATED FROM THE ENCODERS, not summed from the
        # pose. CLAUDE.md 16.1 retired pose-summed |delta| as a distance
        # measure and this tool walked straight back into it: on
        # drive_v3_2026-08-23_23-35-45 the pose claims 26.9 m of travel over
        # a stretch the tank spent latched in ESTOP, while the encoders
        # correctly say 0.000 m. A cage diagnosis keyed to a distance that
        # grows while the tank is parked cannot work.
        dt = np.diff(self.t, prepend=self.t[0])
        np.clip(dt, 0.0, 0.5, out=dt)
        self.driven = np.cumsum(np.abs(self.v) * dt)
        # IS THE ESTIMATOR ALIVE? Two independent signs, because either alone
        # misses cases: the watchdog's own verdict, and a pose that has not
        # changed in over a second (the loop runs at 50 Hz against odom at
        # 12, so ~4 identical steps in a row is normal and 50 is not).
        self.dead_odom = self.state == "watchdog_odom"
        frozen = np.zeros(len(self.t), bool)
        last_change = self.t[0]
        for i in range(1, len(self.t)):
            if (self.x[i] != self.x[i - 1] or self.y[i] != self.y[i - 1]
                    or self.yaw[i] != self.yaw[i - 1]):
                last_change = self.t[i]
            frozen[i] = (self.t[i] - last_change) > 1.0
        self.pose_frozen = frozen

        # centred yaw rate from the pose: unbiased in TIME, unlike a trailing
        # difference, which matters for the lag estimate in section 4
        self.w_pose = np.full(len(steps), np.nan)
        self.w_pose_led = np.full(len(steps), np.nan)
        h = 5
        for i in range(h, len(steps) - h):
            dt = self.t[i + h] - self.t[i - h]
            if 0.0 < dt < 1.0:
                self.w_pose[i] = (self.uyaw[i + h] - self.uyaw[i - h]) / dt
                if self.uyawp is not None:
                    self.w_pose_led[i] = ((self.uyawp[i + h]
                                           - self.uyawp[i - h]) / dt)

    def auto_segments(self, min_len=100):
        idx = np.where((self.mode == "AUTO") | (self.mode == "EXPLORE"))[0]
        if not len(idx):
            return []
        out, a, prev = [], idx[0], idx[0]
        for i in idx[1:]:
            if i != prev + 1:
                out.append((a, prev))
                a = i
            prev = i
        out.append((a, prev))
        return [(p, q) for p, q in out if q - p >= min_len]


MAX_WINDOWS = 24                 # printed; the rest is elided out loud


def sec_map_cage(d):
    print("\n1. IS THE MAP CAGING THE TANK?")
    print("   The x axis is DISTANCE DRIVEN, from the encoders. That is the")
    print("   axis the question lives on - a cage accumulates as the robot")
    print("   moves - and it is the only one immune to the estimator, which")
    print("   claims metres of travel on a parked tank (CLAUDE.md 16.1).")

    total = d.driven[-1]
    if total < 2.0:
        print(f"\n   NO VERDICT: the tank drove {total:.2f} m in this log. "
              f"Under 2 m there is nothing to accumulate.")
        return
    step = max(1.0, total / 12.0)
    print(f"\n     driven          nearest fan ray        estimator   modes")
    edges = np.arange(0.0, total + step, step)
    for lo in edges[:-1]:
        m = (d.driven >= lo) & (d.driven < lo + step)
        if m.sum() < 5:
            continue
        dead = np.mean(d.dead_odom[m] | d.pose_frozen[m])
        print(f"   {lo:5.1f}-{lo + step:<5.1f} m    med {np.median(d.min_fan[m]):4.2f}"
              f"   min {d.min_fan[m].min():4.2f}      "
              f"{'DEAD ' + str(int(dead * 100)) + '%' if dead > 0.2 else 'ok':9s}  "
              f"{'/'.join(sorted(set(d.mode[m])))[:26]}")

    # THE TEST. Baseline before the tank has gone anywhere, against the state
    # once it has driven. Both taken from steps with a LIVE estimator, or the
    # comparison is between two different sensors.
    live = ~(d.dead_odom | d.pose_frozen)
    base = live & (d.driven < 1.0)
    if base.sum() < 20:
        print("\n   NO VERDICT: no live stretch before the tank had driven 1 m,")
        print("   so there is no clean baseline in this log to compare against.")
        return
    b = float(np.median(d.min_fan[base]))
    print(f"\n   BASELINE, live estimator, before 1 m driven: "
          f"nearest fan ray {b:.2f} m")
    worst, worst_at = b, 0.0
    for lo in edges[:-1]:
        m = live & (d.driven >= lo) & (d.driven < lo + step)
        if m.sum() < 20:
            continue
        v = float(np.median(d.min_fan[m]))
        if v < worst:
            worst, worst_at = v, lo
    print(f"   WORST afterwards:                            "
          f"nearest fan ray {worst:.2f} m at {worst_at:.1f} m driven")
    ratio = b / max(worst, 1e-6)

    # DOES IT SURVIVE A STOP? That is what separates memory from geometry.
    stopped = live & (np.abs(d.v) < 0.01) & (d.driven > 1.0)
    sv = None
    if stopped.sum() > 100:
        sv = float(np.median(d.min_fan[stopped]))

    # THE RATIO ALONE OVER-CALLS IT, and this section did on
    # drive_v3_2026-08-24_01-45-18: it read 2.4x and asserted "MEMORY, not
    # geometry" about a drive whose deep cage had in fact just been fixed.
    # Driving toward a wall legitimately reduces the nearest ray, so a
    # baseline taken in open floor against a worst taken next to something
    # produces a ratio with no fault in it.
    #
    # DEPTH is the discriminator the ratio is missing. Rays march from
    # RAY_MIN_M, so a reading at that floor means a cell touching the
    # sensor - inside the chassis, where nothing real can be and where the
    # tank could not have driven if it were. A median AT the floor is
    # unambiguous. A median at 0.30 m is 0.24 m off the bumper and is
    # exactly where a real obstacle the tank drove up to would sit.
    #
    # Recovery was considered as the discriminator and rejected: the ray
    # median recovers in the PRE-fix logs too, because the tank turns and
    # the fan points at different cells while the immortal ones sit behind
    # it. Recovery of the FAN does not prove recovery of the MAP.
    deep = RX_RAY_MIN * 1.5
    print()
    if worst <= deep:
        # WHAT A MARCH-FLOOR READING ACTUALLY MEANS, corrected 2026-08-24.
        # This said "inside the chassis, where nothing real can be" and that
        # is FALSE: clear_footprint erases the body every scan, so the
        # smallest reading the grid can even hold is the body edge, 0.062 m
        # dead ahead and 0.099-0.110 m at the fan extremes. 0.10 m is
        # OUTSIDE the body at every fan bearing - 3.8 cm off the bumper. It
        # does not mean impossible, it means ESSENTIALLY TOUCHING, and a
        # tank that has wedged itself against furniture really can read it.
        #
        # So the discriminator is not the geometry, it is the CONTACT
        # RECORD: if the safety layer was not calling `blocked` and the tank
        # was not being stopped, nothing was there.
        print(f"   -> {ratio:.1f}x closer, and the worst median {worst:.2f} m is "
              f"at the {RX_RAY_MIN:.2f} m ray-march floor,")
        print(f"      which is {worst - 0.062:.2f} m off the bumper - "
              f"essentially touching.")
        blocked = float(np.mean(d.state == "blocked"))
        if sv is not None:
            print(f"      While STOPPED after driving it still read {sv:.2f} m "
                  f"over {stopped.sum()} steps,")
            print(f"      and `blocked` fired on {blocked * 100:.1f}% of the "
                  f"whole drive.")
        if blocked < 0.10:
            print(f"      A real obstacle that close would have the safety "
                  f"layer calling `blocked`")
            print(f"      continuously. At {blocked * 100:.1f}% it was not, so "
                  f"read this as MEMORY.")
        else:
            print(f"      `blocked` was firing hard, so the tank may genuinely "
                  f"have been wedged.")
            print(f"      NOT DECISIVE from this section alone - check where it "
                  f"ended up.")
    elif ratio >= 2.0:
        print(f"   -> {ratio:.1f}x closer after driving, but the worst median is "
              f"{worst:.2f} m - which is")
        print(f"      {worst - FRONT_FROM_SENSOR_M:.2f} m off the bumper and "
              f"entirely plausible as a real obstacle the tank")
        print(f"      drove up to. NOT DECISIVE either way. What IS absent is "
              f"the deep cage:")
        print(f"      medians walking down to the {RX_RAY_MIN:.2f} m floor and "
              f"pinning there.")
        if sv is not None:
            print(f"      While stopped after driving: {sv:.2f} m over "
                  f"{stopped.sum()} steps. Read that as")
            print(f"      real geometry unless the tank was parked in open "
                  f"floor.")
    elif ratio >= 1.3:
        print(f"   -> {ratio:.1f}x closer after driving, worst median "
              f"{worst:.2f} m. Nothing here")
        print("      looks like a cage.")
    else:
        print(f"   -> no growth ({ratio:.1f}x). The near returns behave like "
              f"real geometry.")


def sec_sign(d, clean=0.35):
    print(f"\n2. DOES THE POLICY TURN TOWARD THE WAYPOINT?")
    print(f"   Split on whether the map is clean. A frame or sign bug fails in")
    print(f"   BOTH rows; a map fault only in the caged one. 50% is a coin flip.")
    auto = (((d.mode == "AUTO") | (d.mode == "EXPLORE")) & (d.n_wps > 0)
            & ~(d.dead_odom | d.pose_frozen))
    turning = np.abs(d.w_cmd) > 0.20
    print("\n     map              n     toward wp   |wp bearing|   |w_cmd|   v_cmd")
    for label, m in (("clean  >= %.2f m" % clean, d.min_all >= clean),
                     ("caged   < %.2f m" % clean, d.min_all < clean)):
        mm = auto & turning & m
        if mm.sum() < 20:
            print(f"     {label}  n={mm.sum()} too few")
            continue
        agree = np.mean(np.sign(d.w_cmd[mm]) == np.sign(d.wp_bear[mm]))
        print(f"     {label}  {mm.sum():5d}     {agree * 100:5.1f}%      "
              f"{math.degrees(np.abs(d.wp_bear[mm]).mean()):6.1f} deg   "
              f"{np.abs(d.w_cmd[mm]).mean():.2f}     {d.v_cmd[mm].mean():+.3f}")


def sec_overshoot(d, clean=0.35):
    print("\n3. HOW FAR PAST ITS TARGET HEADING DOES IT GO?")
    print("   Peak |waypoint bearing| reached after each zero crossing.")
    auto = (((d.mode == "AUTO") | (d.mode == "EXPLORE")) & (d.n_wps > 0)
            & ~(d.dead_odom | d.pose_frozen))
    print("\n     map            crossings   median   p90    max")
    for label, m in (("clean", d.min_all >= clean), ("caged", d.min_all < clean)):
        sel = np.where(auto & m)[0]
        over = []
        for k in range(len(sel) - 1):
            i, j = sel[k], sel[k + 1]
            if j != i + 1 or abs(d.wp_bear[i]) > 1.0:
                continue
            if np.sign(d.wp_bear[i]) == np.sign(d.wp_bear[j]):
                continue
            sg, pk = np.sign(d.wp_bear[j]), 0.0
            for q in range(j, min(j + 200, len(d.wp_bear))):
                if np.isnan(d.wp_bear[q]) or np.sign(d.wp_bear[q]) != sg:
                    break
                pk = max(pk, abs(d.wp_bear[q]))
            over.append(math.degrees(pk))
        if not over:
            print(f"     {label:<10s}   none")
            continue
        o = np.array(over)
        # THE METRIC SATURATES AT 180 AND THAT MUST NOT BE READ AS A NUMBER.
        # It measures the peak |bearing| before the sign flips back, so a
        # tank that simply KEEPS ROTATING sweeps the bearing through the
        # whole range and scores ~178 - the same as one that overshot by
        # 178 and then recovered. Those are different failures: one is a
        # late brake, the other is no brake at all. Say which.
        sat = float(np.median(o)) > 150.0
        print(f"     {label:<10s}   {len(o):7d}   {np.median(o):6.0f}  "
              f"{np.percentile(o, 90):5.0f}  {o.max():5.0f}"
              f"{'   <- SATURATED' if sat else ''}")
        if sat:
            print(f"                  a median of {np.median(o):.0f} deg is this "
                  f"metric hitting its ceiling. It does not")
            print(f"                  mean 'overshot by {np.median(o):.0f} deg', "
                  f"it means the turn NEVER STOPPED -")
            print(f"                  the bearing swept the full circle. Read "
                  f"the deg/m in the header.")


def _lag_scan(d, wa, max_lag_steps, label):
    """Cross-correlate the encoder rate against a pose-differenced rate over a
    SIGNED lag sweep, and report per segment.

    THE SWEEP RUNS NEGATIVE, and that is not cosmetic. It used to be
    `range(max_lag_steps + 1)`, so it could only ever find the pose LAGGING
    the encoder. Since 2026-08-24 the node predicts the pose FORWARD
    (POSE_LEAD_S plus the measured arrival age), which can leave it FRESHER
    than the encoder rate - a negative lag - and a one-sided sweep reports
    that as 0 ms with a mediocre correlation instead of as an over-lead. The
    tool could not see the thing it exists to measure.
    """
    print(f"\n     {label}")
    print("     segment            peak lead   corr   gain   verdict")
    good = []
    for a, b in d.auto_segments():
        wo, w_a = d.w[a:b + 1], wa[a:b + 1]
        lags = list(range(-max_lag_steps, max_lag_steps + 1))
        cs = []
        for lag in lags:
            # lag > 0: the pose trails the encoder. lag < 0: it leads.
            if lag >= 0:
                o, aa = wo[:len(wo) - lag] if lag else wo, w_a[lag:] if lag else w_a
            else:
                m = -lag
                o, aa = wo[m:], w_a[:len(w_a) - m]
            k = ~np.isnan(aa) & ~np.isnan(o)
            cs.append(np.corrcoef(o[k], aa[k])[0, 1] if k.sum() > 100
                      else np.nan)
        cs = np.array(cs)
        if np.all(np.isnan(cs)):
            continue
        pi = int(np.nanargmax(cs))
        p = lags[pi]
        dt = np.median(np.diff(d.t[a:b + 1]))
        interior = 0 < pi < len(lags) - 1
        if p >= 0:
            o, aa = wo[:len(wo) - p] if p else wo, w_a[p:] if p else w_a
        else:
            m = -p
            o, aa = wo[m:], w_a[:len(w_a) - m]
        kk = ~np.isnan(aa) & ~np.isnan(o)
        gain = np.polyfit(o[kk], aa[kk], 1)[0] if kk.sum() > 100 else np.nan
        ms = p * dt * 1000.0
        verdict = "usable" if interior and cs[pi] > 0.85 else (
            "AT BOUNDARY - artefact" if not interior else "corr too low")
        print(f"     {d.t[a]:6.0f}-{d.t[b]:<6.0f}s      {ms:6.0f} ms  "
              f"{cs[pi]:.3f}  {gain:5.2f}   {verdict}")
        if verdict == "usable":
            good.append(ms)
    return good


def sec_pose_lag(d, max_lag_steps=30):
    print("\n4. HOW OLD IS THE POSE THE POLICY STEERS ON?")
    print("   obs 14 is the encoder rate, ~75 ms old. The pose-differenced")
    print("   rate is centred, so the lead between them IS the pose lag minus")
    print("   that 75 ms. A peak at the EDGE of the sweep is a window")
    print("   artefact - a steady spin correlates at every lag - and is")
    print("   reported as untrustworthy rather than used.")
    print("   TWO POSES ARE MEASURED. `yaw` is FAST-LIO raw; `yawp` is what")
    print("   the policy, the planner and the arrival check actually read")
    print("   (control_node_v3._lead_pose). Reading `yaw` and calling it the")
    print("   pose the policy steers on is how CLAUDE.md 21.3 concluded the")
    print("   pose age was in-distribution when the led pose is far fresher.")
    good = _lag_scan(d, d.w_pose, max_lag_steps,
                     "RAW pose (`yaw`) - what FAST-LIO published:")
    if d.has_yawp:
        led = _lag_scan(d, d.w_pose_led, max_lag_steps,
                        "LED pose (`yawp`) - WHAT THE POLICY STEERS ON:")
        if led:
            lo = min(led) + S_WINDOW * 500
            hi = max(led) + S_WINDOW * 500
            print(f"\n     => POSE AGE AT THE POLICY, after the lead: "
                  f"{lo:.0f} to {hi:.0f} ms")
            print(f"        Compare S.POSE_LAG_STEPS_RANGE, the band the sim "
                  f"TRAINS: 40 to 400 ms.")
            if hi < 40.0:
                print(f"        OVER-LED: the policy is being handed a pose "
                      f"FRESHER than anything it")
                print(f"        trained on. Benign in sim (less lag measures "
                      f"strictly better) but it is")
                print(f"        a distribution gap, and a one-sided sweep "
                      f"could not have shown it.")
    else:
        print("\n     (no `yawp` in this log - pre-2026-08-24. The number "
              "below is the RAW pose,")
        print("      which is NOT what the policy steers on if a pose lead "
              "was in force.)")
    if good:
        print(f"\n     RAW usable leads {', '.join(f'{m:.0f}' for m in good)} "
              f"ms, + half the {S_WINDOW * 1000:.0f} ms encoder window")
        # LABELLED "RAW", not "at the policy". This is FAST-LIO's own
        # lateness, which is the right input for FITTING POSE_LEAD_S and the
        # wrong number to compare against S.POSE_LAG_STEPS_RANGE. The led
        # block above is the one to compare.
        print(f"     => RAW POSE AGE (what the lead has to cancel) "
              f"{min(good) + S_WINDOW * 500:.0f} to "
              f"{max(good) + S_WINDOW * 500:.0f} ms")
        print(f"        at W_MAX {S.W_MAX} rad/s that is "
              f"{math.degrees(S.W_MAX * (np.mean(good) / 1000 + S_WINDOW / 2)):.0f}"
              f" deg of rotation FAST-LIO is behind by")
    else:
        print("\n     no segment gave a trustworthy peak. Do not read a lag "
              "out of this log.")
    # LIVE-ESTIMATOR STEPS ONLY. `oage` is (now - t_odom), so once FAST-LIO
    # stops publishing it grows without bound - and it is the watchdog, not
    # the arrival age, that is measuring that. Including dead steps reported
    # a median arrival age of 174 SECONDS on a log that is 72%
    # watchdog_odom, and then subtracted it to claim FAST-LIO has a NEGATIVE
    # internal lag of -173 s. Same defect as CLAUDE.md 20.1b item 3: a
    # statistic computed over the steps where the thing being measured was
    # not running.
    oa = np.array([s.get("oage") for s in d.steps
                   if s.get("oage") is not None
                   and s.get("state") != "watchdog_odom"], dtype=float)
    n_dead = sum(1 for s in d.steps if s.get("state") == "watchdog_odom")
    if n_dead:
        print(f"\n     ({n_dead} steps excluded: watchdog_odom, the estimator "
              f"was not publishing)")
    if len(oa) > 100:
        print(f"\n     ODOM ARRIVAL AGE, logged from 2026-08-24: median "
              f"{np.median(oa) * 1000:.0f} ms, p90 "
              f"{np.percentile(oa, 90) * 1000:.0f}, max {oa.max() * 1000:.0f}")
        if good:
            est = np.mean(good) / 1000 + S_WINDOW / 2 - float(np.median(oa))
            print(f"     => FAST-LIO's own internal lag is the remainder, "
                  f"about {est * 1000:.0f} ms.")
            print(f"        THAT is the part that is a constant. The arrival "
                  f"age is measurable live,")
            print(f"        so POSE_LEAD_S can become "
                  f"{est:.3f} + (now - t_odom) once two or three logs")
            print(f"        agree on it. One log is not a fit.")
    else:
        print("\n     odom arrival age not logged (pre-2026-08-24 node), so "
              "the split between")
        print("     arrival age and FAST-LIO's internal lag cannot be taken "
              "from this log.")


S_WINDOW = 0.15          # motor_bridge.SPEED_WINDOW_S


def sec_turn_and_drive(d):
    print("\n5. IS FORWARD SPEED GATED ON HEADING ERROR, OR INDEPENDENT OF IT?")
    print("   If v_cmd does not fall as the heading error grows, the tank is")
    print("   being told to turn and to drive at the same time.")
    auto = (((d.mode == "AUTO") | (d.mode == "EXPLORE")) & (d.n_wps > 0)
            & ~(d.dead_odom | d.pose_frozen))
    print("\n     |wp bearing|      n    mean v_cmd   mean |w_cmd|   driving on")
    for lo, hi in ((0, 15), (15, 45), (45, 90), (90, 135), (135, 180)):
        m = auto & (np.degrees(np.abs(d.wp_bear)) >= lo) \
            & (np.degrees(np.abs(d.wp_bear)) < hi)
        if m.sum() < 20:
            continue
        print(f"       {lo:3d}-{hi:3d} deg    {m.sum():5d}     "
              f"{d.v_cmd[m].mean():+.3f}       {np.abs(d.w_cmd[m]).mean():.2f}"
              f"         {np.mean(d.v_cmd[m] > 0.15) * 100:4.0f}%")


def sec_loop(d):
    """Where does the loop's time actually go?

    CLAUDE.md 17.7: the stalls recur at ~6 Hz, last ~115 ms and consume
    36-45% of wall time, and could not be localised because nothing was
    timed. It also disproved the standing explanation - 16.11 item 2 blames
    replans, and 17.7 measured replan steps as FASTER than average. Logs
    from before 2026-08-24 carry no `tms`, so this says so rather than
    inventing a breakdown.
    """
    print("\n6. WHERE DOES THE LOOP'S TIME GO?")
    tms = [s.get("tms") for s in d.steps]
    have = [t for t in tms if isinstance(t, dict) and t]
    if len(have) < 50:
        print("   this log predates per-stage timing (`tms`), so the ~6 Hz")
        print("   stall cannot be localised from it. Any drive from")
        print("   2026-08-24 on carries it.")
        dt = np.diff(d.t)
        dt = dt[(dt > 0) & (dt < 1.0)]
        if len(dt):
            print(f"\n     loop step  median {np.median(dt)*1000:5.1f} ms   "
                  f"p95 {np.percentile(dt, 95)*1000:5.1f}   "
                  f"max {dt.max()*1000:5.1f}   "
                  f"over 40 ms: {np.mean(dt > 0.040)*100:.1f}%")
        return
    # The UNION of every step's stages, in order of first appearance. It was
    # `have[0]`'s keys, and the node fills `log` and `pub` only AFTER it has
    # written the step (control_node_v3.run), so the first record never has
    # them and this section silently dropped the publish stage from every
    # log: drive_v3_2026-10-07_16-30-36 read "0.1% of steps over 40 ms"
    # while `pub` alone was over 40 ms on 7.8% of MANUAL and 9.3% of IDLE
    # steps (CLAUDE.md 39.2). For the same reason `log` and `pub` in a
    # record are the PREVIOUS iteration's, one step behind the rest.
    keys = []
    for h in have:
        for k in h:
            if k != "loop" and k not in keys:
                keys.append(k)
    total = np.array([sum(h.get(k, 0.0) for k in keys) for h in have])
    # _stage_ms() has ALREADY converted every value to milliseconds,
    # INCLUDING "loop". Multiplying again here reported a 20 ms loop as
    # 20000 ms and an unaccounted remainder of 20 seconds, which is
    # nonsense on its face and still got printed - the units were only
    # obvious because a control loop cannot take 20 s per step.
    loop = np.array([h.get("loop", 0.0) for h in have])
    print(f"     {len(have)} timed steps")
    print("\n     stage       median   p95     max    share of accounted")
    for k in sorted(keys, key=lambda k: -np.median([h.get(k, 0.0)
                                                    for h in have])):
        a = np.array([h.get(k, 0.0) for h in have])
        print(f"     {k:10s} {np.median(a):6.1f} {np.percentile(a, 95):6.1f} "
              f"{a.max():7.1f}    {100.0 * a.sum() / max(total.sum(), 1e-9):5.1f}%")
    print(f"     {'ACCOUNTED':10s} {np.median(total):6.1f} "
          f"{np.percentile(total, 95):6.1f} {total.max():7.1f}")
    print(f"     {'loop step':10s} {np.median(loop):6.1f} "
          f"{np.percentile(loop, 95):6.1f} {loop.max():7.1f}")
    slow = total > 40.0
    print(f"\n     steps over 40 ms of accounted work: {slow.sum()} "
          f"({100.0 * slow.mean():.1f}%)")
    if slow.any():
        print("     what dominates THOSE steps:")
        for k in sorted(keys, key=lambda k: -np.array(
                [h.get(k, 0.0) for h in have])[slow].sum())[:4]:
            a = np.array([h.get(k, 0.0) for h in have])[slow]
            print(f"       {k:10s} median {np.median(a):6.1f} ms   "
                  f"{100.0 * a.sum() / max(total[slow].sum(), 1e-9):4.0f}% "
                  f"of the slow steps' work")
    # WHAT THE PLANNER COSTS THE CONTROL LOOP. It runs ON the control
    # thread, so every millisecond it takes is a millisecond the policy is
    # not deciding and the wheels are holding their last command - and the
    # board holds a command forever (CLAUDE.md 16.12). The SIMULATOR plans
    # instantaneously, so none of this is in the training distribution.
    pl = np.array([h.get("plan", 0.0) for h in have])
    ran = pl > 0.5
    auto = np.array([s.get("mode") in ("AUTO", "EXPLORE") for s in d.steps
                     if isinstance(s.get("tms"), dict) and s.get("tms")])
    if ran.any():
        t_auto = float(loop[auto].sum()) / 1000.0 if auto.any() else 0.0
        print(f"\n     THE PLANNER, which runs ON the control thread:")
        print(f"       replans            {int(ran.sum())}")
        print(f"       each one costs     median {np.median(pl[ran]):.1f} ms  "
              f"p95 {np.percentile(pl[ran], 95):.1f}  max {pl[ran].max():.1f}")
        if t_auto > 0:
            n_auto = int((ran & auto).sum())
            spent = float(pl[ran & auto].sum()) / 1000.0
            print(f"       in AUTO            {n_auto} replans over "
                  f"{t_auto:.1f} s = {n_auto / t_auto:.1f} Hz")
            print(f"       blocking AUTO for  {spent:.1f} s of {t_auto:.1f} s "
                  f"= {100.0 * spent / t_auto:.0f}% of the time the tank was "
                  f"driving itself")
            deg = np.median(pl[ran & auto]) / 1000.0 * 2.0
            print(f"       at W_MAX that is   {math.degrees(deg):.0f} deg of "
                  f"rotation per replan on a command the policy did not "
                  f"choose")

    gap = loop - total
    print(f"\n     UNACCOUNTED (loop step minus the stages above):")
    print(f"       median {np.median(gap):.1f} ms   p95 "
          f"{np.percentile(gap, 95):.1f}   max {gap.max():.1f}")
    print("       this is the sleep plus anything outside the timed blocks;")
    print("       a large p95 here means the stall is NOT in the stages.")


def sec_gimbal(d):
    """HOW WELL DID THE GIMBAL DO, and WHO WAS AIMING IT?

    The gimbal block has ridden every step as `gim` since the worker landed
    and NOTHING read it - not this file, not the console. The counters were
    collected at both ends and displayed nowhere, which is the same shape as
    `aimed_ticks` being counted and never published: the data existed and
    the question could not be answered.

    THE FIRST NUMBER IS WHO AIMED, and everything else is worthless without
    it. A scripted sweep, a policy aiming badly and a policy never consulted
    all move the camera plausibly. `aimed` is the worker's cumulative count
    of ticks where the POLICY's aim was fresh and used, so its RATE over
    AUTO steps is the fraction of the drive the model was actually flying
    the camera. Under `--no-sweep` a low number means the camera held still;
    under the default it means the metronome ran.

    `track` is the SERVO's own error, |measured - commanded| in degrees, and
    it answers a different question: not where the policy looked but whether
    the hardware went there. A large track with a healthy `aimed` is a servo
    that cannot keep up with what the policy asks, which makes the trained
    aim a fiction on this hardware - CLAUDE.md 17.3 with a new device.
    """
    print("\n7. THE GIMBAL: who aimed it, and did it go where it was told?")
    gim = [s.get("gim") for s in d.steps]
    have = [g for g in gim if isinstance(g, dict) and g]
    if len(have) < 20:
        print("   no gimbal block in this log - the drive ran without one,")
        print("   or predates it. Nothing to measure, and that is not the")
        print("   same as a gimbal that did badly.")
        return

    pan = np.array([g.get("pan") if g.get("pan") is not None else np.nan
                    for g in have], float)
    trk = np.array([g.get("track") if g.get("track") is not None else np.nan
                    for g in have], float)
    reported = np.isfinite(pan)
    print(f"\n   steps with a gimbal block   {len(have)} of {len(d.steps)}")
    print(f"   of those, REPORTING a position   {reported.sum()} "
          f"({100.0 * reported.mean():.1f}%)")
    if reported.sum() < 10:
        print("   the board never reported a position, so the policy's aim")
        print("   integrated from a frozen centre and the angles rode as")
        print("   NULL. NO VERDICT on how well it aimed - fix the feedback")
        print("   first (GimbalWorker.measured_state).")
        return

    # -- WHO AIMED IT -----------------------------------------------------
    aimed = np.array([g.get("aimed", 0) or 0 for g in have], float)
    if np.all(aimed == 0):
        print("\n   AIMED: 0 for the whole drive. Either this log predates the")
        print("   counter, or the policy never aimed once - with --no-sweep")
        print("   that means the camera HELD, without it the sweep ran.")
    else:
        da = np.diff(aimed)
        da = da[(da >= 0) & (da < 1e4)]          # ignore a restart's reset
        gained = da.sum()
        # NORMALISE BY THE STEPS WHERE THE POLICY COULD AIM AT ALL, not by
        # the whole log. `set_aim` is only called on the policy path, so an
        # idle tank cannot aim and counting its steps against the policy
        # buries the answer: the first run of this section reported "0.12
        # per step" for a drive that aimed on 585 of 662 AUTO steps, which
        # is 88% and the opposite conclusion. The denominator was the bug.
        phases = [str(st.get("phase", "")) for st in d.steps
                  if isinstance(st.get("gim"), dict) and st.get("gim")]
        n_pol = sum(1 for ph in phases if ph in ("auto", "explore"))
        print(f"\n   POLICY AIMED on {gained:.0f} worker ticks")
        if n_pol >= 10:
            print(f"     over {n_pol} steps on the policy path "
                  f"(auto/explore): {gained / n_pol:.2f} per step")
            print(f"     over {len(da)} steps of the WHOLE log: "
                  f"{gained / max(len(da), 1):.2f} per step - low here just")
            print("       means the tank was idle, not that the aim failed")
        else:
            print(f"     the tank was never on the policy path in this log "
                  f"({n_pol} such steps), so there was nothing to aim for.")
            print("     NO VERDICT on the aim - set a goal and drive again.")
        print("   rising = the model is flying the camera. Flat = it is not,")
        print("   and every angle below is the sweep or a hold.")

    # -- DID IT GO WHERE IT WAS TOLD --------------------------------------
    t = trk[np.isfinite(trk)]
    if len(t):
        print(f"\n   servo tracking error |measured - commanded|")
        print(f"     median {np.median(t):5.2f} deg   p90 {np.percentile(t, 90):5.2f}"
              f"   max {t.max():6.2f}")
        print("     a big error with a healthy AIMED is a servo that cannot")
        print("     keep up with what the policy asks, not a bad policy")

    # -- WHERE DID IT LOOK ------------------------------------------------
    p = pan[reported]
    fwd = np.mean(np.abs(p) <= 45.0) * 100.0
    flank = np.mean((np.abs(p) > 45.0) & (np.abs(p) <= 135.0)) * 100.0
    rear = np.mean(np.abs(p) > 135.0) * 100.0
    print(f"\n   where it looked   forward +/-45 {fwd:5.1f}%   "
          f"flank {flank:5.1f}%   rear {rear:5.1f}%")
    print(f"     pan range visited {p.min():+7.1f} to {p.max():+7.1f} deg "
          f"of {_GIMLIM[0]:+.0f}..{_GIMLIM[1]:+.0f}")
    # COVERAGE, in 30 deg bins, because "it moved" and "it looked around"
    # are different claims and a camera oscillating over 20 degrees
    # satisfies the first.
    bins = np.arange(-180.0, 181.0, 30.0)
    hit = np.unique(np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2))
    print(f"     coverage {len(hit)} of {len(bins) - 1} 30-deg sectors visited")

    # -- JAMMED AGAINST A STOP --------------------------------------------
    at_stop = np.mean((p <= _GIMLIM[0] + 1.0) | (p >= _GIMLIM[1] - 1.0)) * 100
    if at_stop > 1.0:
        print(f"\n   AT A PAN STOP on {at_stop:.1f}% of reporting steps. The")
        print("   policy can observe this (obs_block reports zero rate when")
        print("   jammed), but a policy living on a stop is not aiming.")

    # -- WAS THE HARDWARE THE FAULT ---------------------------------------
    last = have[-1]
    bad = {k: last.get(k, 0) for k in ("retry", "fail", "err", "rerr", "stale")
           if last.get(k, 0)}
    print(f"\n   board counters at the end: "
          f"{bad if bad else 'all zero - the board obeyed'}")
    link = last.get("link")
    if link:
        print(f"   link: rtt {link.get('rtt')} ms, age {link.get('age')} ms, "
              f"msgs {link.get('n')}, dropped {link.get('drop')}")

def sec_header(d, path):
    cfg = next((e for e in d.events if e.get("kind") == "config"), {})
    print("=" * 74)
    print(f"{os.path.basename(path)}   {len(d.steps)} steps, "
          f"{d.t[-1] - d.t[0]:.0f} s")
    print("=" * 74)
    print(f"  checkpoint  {cfg.get('checkpoint', '?')}")
    print(f"  vel source  {cfg.get('vel_source', '?')}   "
          f"pose lead {cfg.get('pose_lead_s', 'ABSENT (pre-2026-08-24 node)')}")
    print(f"  stop dist   {cfg.get('stop_distance', '?')}   "
          f"arrival {cfg.get('arrival_radius', '?')}   "
          f"speed {cfg.get('speed_scale', '?')}")
    vs = Counter(s.get("vsrc") for s in d.steps)
    print(f"  vsrc live   {dict(vs)}")
    worst = {}
    for s in d.steps:
        for k, val in (s.get("i2c") or {}).items():
            worst[k] = max(worst.get(k, 0), val)
    print(f"  i2c         {worst or 'not logged'}")
    print(f"  modes       {dict(Counter(d.mode))}")
    print(f"  states      {dict(Counter(d.state).most_common(6))}")
    for a, b in d.auto_segments():
        rot = math.degrees(np.abs(np.diff(d.uyaw[a:b + 1])).sum())
        pl = np.hypot(np.diff(d.x[a:b + 1]), np.diff(d.y[a:b + 1])).sum()
        net = math.hypot(d.x[b] - d.x[a], d.y[b] - d.y[a])
        print(f"  AUTO {d.t[a]:6.1f}-{d.t[b]:<6.1f}s  rotated {rot:5.0f} deg "
              f"over {pl:4.2f} m ({rot / max(pl, 1e-3):4.0f} deg/m), "
              f"net displacement {net:4.2f} m")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log")
    ap.add_argument("--clean", type=float, default=0.35,
                    help="min ray above which the map counts as clean (m)")
    a = ap.parse_args()
    steps, events = load(a.log)
    if len(steps) < 50:
        print(f"{a.log}: only {len(steps)} step records, nothing to measure")
        return 1
    d = Drive(steps, events)
    sec_header(d, a.log)
    sec_map_cage(d)
    sec_sign(d, a.clean)
    sec_overshoot(d, a.clean)
    sec_pose_lag(d)
    sec_turn_and_drive(d)
    sec_loop(d)
    sec_gimbal(d)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
