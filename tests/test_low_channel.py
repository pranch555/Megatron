#!/usr/bin/env python3
"""The LOW channel must not report the FLOOR.

WHAT THIS PINS, and why it is a whole file of its own.

`_accumulate_low` kept every return with `0.0 < z < BAND_Z_MIN`. The floor
plane is fitted to z = 0 every scan, so that band's floor sat at the CENTRE
of the floor's own noise distribution and half of every floor return landed
in it. One scan one vote, OCCUPIED_AT 3.0, and three scans later the entire
visible floor is a confirmed low obstacle.

Measured on the real drive logs (2026-08-24): the channel fired on 80-96% of
fan readings, median 0.525 m, on 98-100% of the DEAD-AHEAD rays, and it kept
firing with the tank PARKED. 45% of firings had no main-band return at all
within 3 m - open floor reported as a hazard 0.5 m away, in every direction,
forever. The mode of the distribution, 0.42-0.55 m, is exactly where
CLAUDE.md 19.5 and 20.13 measured the floor first returning.

The simulator has no floor: `world_gen.low_visible()` returns only the low
boxes it placed, so in training these 50 of the 258 observation dims read
"nothing low within 1.5 m" on 97.3% of fan rays. An ablation on the real
observations measured them worth 0.39-0.43 rad/s rms of yaw command, and a
closed-loop test on an open floor with a goal 2 m straight ahead - same
policy, same timing, only this channel changed - went from 15 deg of total
rotation to 169.

THE TEST THAT WOULD HAVE CAUGHT IT is group 1: an EMPTY ROOM, a flat floor,
nothing else, and the assertion that the channel reports nothing. No test
had ever handed this module a floor. Every existing low-channel test builds
a scene out of explicit obstacles, which is a world the fault cannot appear
in - the same shape as CLAUDE.md 14.1's unit-circle assertion, which was
true in either frame and so tested neither.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ray_extractor_v2 import (LOW_MIN_POINTS, LOW_RAY_MAX, LOW_Z_MIN_M,
                              OccupancyGridV2)
from sensor_fan import N_FAN, all_angles_rad

SPEC = tuple(all_angles_rad())
FLOOR_RMS_M = 0.023        # floor_plane.RANSAC_TOL_M's own measured comment

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def floor_cloud(rng, n=20000, sigma=FLOOR_RMS_M, tilt_deg=0.0,
                obj_h=None, obj_x=0.8, obj_half=0.075):
    """An EMPTY ROOM: floor returns only, sensor at the origin.

    Range is sampled with a near bias (r = rmin + span * u^2) because the
    LiDAR is mounted 32 deg down, so most of its returns land on the near
    floor. A uniform disc understates the near-field density that is exactly
    what saturates the channel.
    """
    r = 0.35 + (3.0 - 0.35) * rng.random(n) ** 2
    th = rng.uniform(-math.pi, math.pi, n)
    x, y = r * np.cos(th), r * np.sin(th)
    z = rng.normal(0.0, sigma, n) + x * math.tan(math.radians(tilt_deg))
    if obj_h is not None:
        m = (np.abs(x - obj_x) < obj_half) & (np.abs(y) < obj_half)
        z[m] = obj_h + rng.normal(0.0, 0.005, int(m.sum()))
    return np.stack([x, y, z], 1).astype(np.float32)


def fan_low(enabled, scans=15, seed=1, **kw):
    g = OccupancyGridV2(low_enabled=enabled)
    rng = np.random.default_rng(seed)
    for _ in range(scans):
        g.update(floor_cloud(rng, **kw), (0.0, 0.0), 0.0)
    return g.extract_low_rays((0.0, 0.0), 0.0, SPEC)[:N_FAN]


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    print(f"\n  floor RMS {FLOOR_RMS_M*1000:.0f} mm, gate {LOW_Z_MIN_M*1000:.0f} mm "
          f"and {LOW_MIN_POINTS} points per cell\n")

    # -- 1. THE ONE THAT MATTERS: an empty room reports an empty channel ----
    # Up to and including the MEASURED floor RMS. Group 1b records what
    # happens above it, which is not a pass/fail but a margin.
    for sigma in (0.005, 0.010, 0.015, FLOOR_RMS_M):
        low = fan_low(True, sigma=sigma)
        fired = float(np.mean(low < LOW_RAY_MAX - 0.01))
        check(f"empty flat floor, {sigma*1000:.0f} mm noise -> channel silent",
              fired == 0.0,
              f"{fired:.1%} of fan rays reported a low obstacle "
              f"(median reading {np.median(low):.3f} m)")

    # -- 1b. THE MARGIN, AND IT IS THIN. Written down beside the number ----
    # per CLAUDE.md 13.6b: a bare constant can only be trusted, a constant
    # with its derivation beside it can be CHECKED. One seed is not a
    # measurement - at the first gate tried (45 mm, 1.96 sigma) a single seed
    # read 0.0% and twelve seeds read 5 of 12 firing. Everything here is 12
    # seeds, gate 50 mm = 2.17 sigma, 3 returns per cell:
    #
    #   floor RMS   tilt   worst   mean   seeds firing
    #     20 mm     0.0     0%     0.0%      0 of 12
    #     23 mm     0.0     0%     0.0%      0 of 12    <- the MEASURED value
    #     26 mm     0.0     6%     0.5%      1 of 12
    #     30 mm     0.0    40%    31.5%     12 of 12
    #     35 mm     0.0    90%    78.8%     12 of 12
    #     23 mm     0.9     0%     0.0%      0 of 12
    #     23 mm     1.8    32%    21.0%     12 of 12
    #     23 mm     3.0    96%    84.7%     12 of 12
    #
    # So the gate holds at the measured floor RMS and up to ~0.9 deg of
    # residual tilt, and is gone by 30 mm or 1.8 deg. That is a real margin
    # but not a large one, and it is the reason LOW_ENABLED_DEFAULT is False
    # rather than the channel simply being re-tuned: the usable window is
    # 0.050 to 0.070 m, 20 mm wide, so obstacles between the 0.033 m ground
    # clearance and 0.050 m stop the tank and are invisible to BOTH channels.
    # Closing that needs a better floor estimate, not a different threshold.
    #
    # This asserts the cliff is where it is documented, so that moving
    # LOW_Z_MIN_M or the floor fit fails here rather than on carpet.
    clean = np.mean([float(np.mean(fan_low(True, sigma=FLOOR_RMS_M, seed=s)
                                   < LOW_RAY_MAX - 0.01)) for s in (1, 2, 3, 4)])
    broken = np.mean([float(np.mean(fan_low(True, sigma=0.035, seed=s)
                                    < LOW_RAY_MAX - 0.01)) for s in (1, 2, 3, 4)])
    check("the gate's margin is where it is documented: clean at the measured "
          "23 mm, gone at 35 mm",
          clean == 0.0 and broken > 0.5,
          f"23 mm -> {clean:.0%} fired; 35 mm -> {broken:.0%} fired. "
          f"Gate is {LOW_Z_MIN_M/FLOOR_RMS_M:.2f} sigma of the measured "
          f"{FLOOR_RMS_M*1000:.0f} mm floor RMS.")

    # -- 2. and it is silent OFF, whatever the floor does -------------------
    low = fan_low(False, sigma=0.030, tilt_deg=3.0)
    check("channel OFF is silent even on a noisy, tilted floor",
          float(np.mean(low < LOW_RAY_MAX - 0.01)) == 0.0,
          f"median reading {np.median(low):.3f} m, min {low.min():.3f} m")

    # -- 3. OFF is the state training shows the policy ----------------------
    check("channel OFF reports exactly LOW_RAY_MAX on every ray",
          bool(np.all(low == LOW_RAY_MAX)),
          f"unique values {np.unique(low)}")

    # -- 4. a REAL low obstacle still gets through the gate -----------------
    # 0.033 m is the ground clearance and 0.070 m the main band's floor, so
    # this is the class the channel exists for: tall enough to stop the tank,
    # short enough that no band ray will ever see it.
    low = fan_low(True, sigma=FLOOR_RMS_M, obj_h=0.060, obj_x=0.8)
    ahead = low[N_FAN // 2 - 3:N_FAN // 2 + 4]
    seen = bool(np.any(np.abs(ahead - 0.8) < 0.2))
    check("a 60 mm obstacle 0.8 m dead ahead is still detected",
          seen, f"dead-ahead readings {np.round(ahead, 2)}")

    # -- 5. the gate is NOT sufficient, and must not pretend to be ----------
    # At the 1.56-1.82 deg residual mount tilt measured on 2026-08-24
    # (CLAUDE.md 20.14) the floor genuinely climbs 4.7 cm over 1.5 m and no
    # threshold inside a 7 cm band can reject it.
    #
    # THE FIRST VERSION OF THIS GROUP ASSERTED `level == 0.0` OVER 4 SEEDS
    # AT 0.9 DEG. That is the CLAUDE.md 13.6b flake this file's own docstring
    # claims to avoid, and review caught it: 0.9 deg is inside the knee, so a
    # 4-seed block is clean by luck. Swept properly over 40 seeds:
    #
    #     tilt      seeds firing   worst   mean
    #     0.0 deg      0 of 40      0.0%   0.0%
    #     0.5 deg      0 of 40      0.0%   0.0%
    #     0.7 deg      0 of 40      0.0%   0.0%
    #     0.9 deg      2 of 40      8.0%   0.4%   <- the knee starts here
    #     1.3 deg     24 of 40     20.0%   5.7%
    #     1.8 deg     40 of 40     44.0%  22.5%
    #
    # So the honest bound is 0.5 deg or below, NOT the "about 1 deg" the
    # first version wrote and CLAUDE.md 22.6 repeated. The assertion below is
    # on the two ENDS, which are 0 of 40 and 40 of 40 and cannot flake; the
    # knee is documented rather than asserted, because asserting inside a
    # knee is what went wrong.
    tilted = np.mean([float(np.mean(fan_low(True, sigma=FLOOR_RMS_M,
                                            tilt_deg=1.8, seed=s)
                                    < LOW_RAY_MAX - 0.01))
                      for s in range(1, 9)])
    level = max(float(np.mean(fan_low(True, sigma=FLOOR_RMS_M,
                                      tilt_deg=0.5, seed=s)
                              < LOW_RAY_MAX - 0.01))
                for s in range(1, 9))
    check("1.8 deg of residual mount tilt breaks the channel while 0.5 deg "
          "does not - the gate is necessary, not sufficient",
          tilted > 0.05 and level == 0.0,
          f"1.8 deg -> {tilted:.0%} of fan rays fired (8 seeds, all fire); "
          f"0.5 deg -> worst seed {level:.0%}. The knee is at 0.9 deg. Get "
          f"the mount under 0.5 deg before --low-channel.")

    # -- 6. the height gate is where it says it is --------------------------
    g = OccupancyGridV2(low_enabled=True)
    rng = np.random.default_rng(7)
    below = np.zeros((3000, 3), dtype=np.float32)
    below[:, 0] = 0.8
    below[:, 1] = rng.uniform(-0.05, 0.05, 3000)
    below[:, 2] = LOW_Z_MIN_M - 0.005          # just under the gate
    for _ in range(15):
        g.update(below, (0.0, 0.0), 0.0)
    under = g.extract_low_rays((0.0, 0.0), 0.0, SPEC)[:N_FAN]
    above = below.copy()
    above[:, 2] = LOW_Z_MIN_M + 0.005          # just over it
    g2 = OccupancyGridV2(low_enabled=True)
    for _ in range(15):
        g2.update(above, (0.0, 0.0), 0.0)
    over = g2.extract_low_rays((0.0, 0.0), 0.0, SPEC)[:N_FAN]
    check("the gate cuts at LOW_Z_MIN_M, not at zero",
          float(under.min()) == LOW_RAY_MAX and float(over.min()) < LOW_RAY_MAX,
          f"{LOW_Z_MIN_M*1000-5:.0f} mm -> min {under.min():.3f} m, "
          f"{LOW_Z_MIN_M*1000+5:.0f} mm -> min {over.min():.3f} m")

    # -- 7. one stray point in a cell is not an obstacle --------------------
    g = OccupancyGridV2(low_enabled=True)
    sparse = np.array([[0.8, 0.0, 0.055]], dtype=np.float32)
    for _ in range(30):
        g.update(sparse, (0.0, 0.0), 0.0)
    one = g.extract_low_rays((0.0, 0.0), 0.0, SPEC)[:N_FAN]
    dense = np.repeat(sparse, LOW_MIN_POINTS, axis=0)
    g2 = OccupancyGridV2(low_enabled=True)
    for _ in range(30):
        g2.update(dense, (0.0, 0.0), 0.0)
    many = g2.extract_low_rays((0.0, 0.0), 0.0, SPEC)[:N_FAN]
    check(f"1 return in a cell is rejected, {LOW_MIN_POINTS} are accepted",
          float(one.min()) == LOW_RAY_MAX and float(many.min()) < LOW_RAY_MAX,
          f"1 point -> min {one.min():.3f} m, "
          f"{LOW_MIN_POINTS} points -> min {many.min():.3f} m")

    # -- 8. THE REAL LEVELLING CHAIN, and it defeats the gate ---------------
    # EVERY GROUP ABOVE LEVELS THE FLOOR AS ZERO-MEAN GAUSSIAN. The robot
    # does not: `floor_plane.FloorPlane` fits to the PER-PATCH MINIMUM, which
    # is what makes it immune to clutter and what makes it a LOWER ENVELOPE
    # of the floor's own noise. After levelling, the floor's returns are
    # centred WELL ABOVE zero and the bias grows with cloud density:
    #
    #     cloud points   mean levelled height   fraction over the 50 mm gate
    #         2 000            +10.4 mm                  4.3%
    #        20 000            +42.9 mm                 37.8%   <- typical
    #        40 000            +48.4 mm                 47.1%
    #
    # So the gate is about +0.3 sigma above the true post-levelling mean, not
    # the 2.17 sigma the sweep in ray_extractor_v2 computes, and NO fixed
    # height threshold can work when the reference itself moves with point
    # count. This group asserts the LIMITATION so that turning the channel
    # back on cannot be done by reading the optimistic sweep alone.
    #
    # This is the test that would have caught it: put the REAL estimator in
    # the loop instead of assuming its output.
    try:
        from floor_plane import FloorPlane
        rng = np.random.default_rng(3)
        fp = FloorPlane()
        for _ in range(5):
            fp.update(floor_cloud(rng, n=20000), (0.0, 0.0))
        lev = fp.height_above(floor_cloud(rng, n=20000))
        biased = float(np.mean(lev)) > 0.5 * LOW_Z_MIN_M
        check("the REAL floor estimator is a lower envelope, so the gate is "
              "measured against a distribution the robot never emits",
              biased,
              f"levelled floor returns sit at {np.mean(lev)*1000:+.1f} mm, "
              f"{np.mean(lev > LOW_Z_MIN_M):.1%} of them above the "
              f"{LOW_Z_MIN_M*1000:.0f} mm gate. Re-enabling the channel needs "
              f"a SECOND mean/median floor reference, not a bigger constant.")
    except Exception as exc:                       # pragma: no cover
        check("real floor estimator available for the levelling check",
              False, f"{type(exc).__name__}: {exc}")

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
