#!/usr/bin/env python3
"""The geodesic field is cached; the descent is not.

WHY THIS EXISTS. The path planner ran on the control thread, in full, every
5 loop iterations. Measured on drive_v3_2026-08-24_19-33-51, 80 s of real
driving with model_3000 and the low channel already fixed:

    plan stage         median 103.5 ms, p95 139.9, max 148.0
    every other stage  under 1.4 ms
    659 replans, 69.9 s spent inside the planner
    POLICY DECISIONS   6.6 Hz against a trained 12.5 Hz
    the board held ONE command for 74% of driving time, in gaps over 80 ms

80 ms is the whole trained decision period. So for three quarters of the time
it was driving, the tank was executing one unchanged command for longer than
it was ever trained to hold one, while continuing to turn at up to 1.5 rad/s -
about 13 deg of rotation nobody asked for per stall, then a correction
computed from sensor data sampled BEFORE the stall.

97% of that cost is `wf.distance_field_m`, which floods the geodesic out from
the GOAL and does not depend on where the robot is standing. The descent that
does depend on the robot is 0.14 ms. So the field is cached on a timer and
the descent runs every call.

THE CACHE MAKES THE ROBOT MORE LIKE TRAINING. sim/tank_task rebuilds its plan
field every S.REPLAN_PERIOD_S (2.0 s) and re-descends at WAYPOINT_EVERY
(10 Hz). FIELD_REBUILD_S is that same constant, imported not retyped.

Group 1 is the one that matters: a cached descent must be BYTE-IDENTICAL to a
fresh plan_to at every robot position, or this is a behaviour change wearing a
performance change's clothes.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim"))

import world_planner as wp                                    # noqa: E402
from ray_extractor_v2 import OccupancyGridV2                  # noqa: E402
from world_map import WorldMap                                # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def a_map(seed=0, n=40000, span=4.0, at=(0.0, 0.0)):
    rng = np.random.default_rng(seed)
    w = WorldMap()
    pts = np.stack([rng.uniform(at[0] - span, at[0] + span, n),
                    rng.uniform(at[1] - span, at[1] + span, n),
                    rng.uniform(0.1, 0.3, n)], 1).astype(np.float32)
    g = OccupancyGridV2()
    for _ in range(6):
        g.update(pts, at, 0.0)
    w.integrate_grid(g, at)
    return w


def same_plan(a, b):
    import dataclasses
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    for k in da:
        x, y = da[k], db[k]
        if isinstance(x, float) and isinstance(y, float):
            if math.isnan(x) and math.isnan(y):
                continue
            if x == y or abs(x - y) < 1e-12:
                continue
            return False, k
        if x != y:
            return False, k
    return True, None


def room_map(block=True):
    """A 6 x 6 m room, and optionally a 1 m solid block centred on (2, 0)
    that makes a goal there UNROUTABLE (inflated, it is wider than
    GOAL_NUDGE_M, so there is no free cell to nudge the goal to)."""
    xs = np.arange(-3.0, 3.0001, 0.02)
    walls = [np.stack([xs, np.full_like(xs, y)], 1) for y in (-3.0, 3.0)]
    walls += [np.stack([np.full_like(xs, x), xs], 1) for x in (-3.0, 3.0)]
    pts = np.concatenate(walls)
    xyz = np.concatenate([pts, np.full((len(pts), 1), 0.2)], 1)
    w = WorldMap()
    g = OccupancyGridV2()
    for _ in range(6):
        g.update(xyz.astype(np.float32), (0.0, 0.0), 0.0)
    w.integrate_grid(g, (0.0, 0.0))
    if block:
        # Painted SOLID in the map itself. A grid fed points only paints the
        # faces the sensor sees, so a block built from a scan keeps an
        # unknown interior, and unknown is routable.
        from world_map import OCCUPIED_AT
        x0, y0 = w.world_to_cell(1.5, -0.5)
        x1, y1 = w.world_to_cell(2.5, 0.5)
        w.hits[y0:y1 + 1, x0:x1 + 1] = 2.0 * OCCUPIED_AT
        w.observed[y0:y1 + 1, x0:x1 + 1] = True
    return w


class _Src:
    pose = (0.0, 0.0, 0.0)
    t_odom = t_cloud = 0.0

    def poll(self):
        pass

    def take_cloud(self):
        return None

    def shutdown(self):
        pass


class _Act:
    def set_wheel_speeds(self, wl, wr):
        pass

    def stop(self):
        return True


class _Log:
    def __init__(self):
        self.events = []

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def step(self, **kw):
        pass


SLOW_S = 0.30          # the stand-in wavefront's cost, about the real 196 ms


def controller(world, blocking, clock):
    import control_node_v3 as CN
    ctl = CN.TankController(_Src(), _Act(), object(), world=world,
                            clock=clock, logger=_Log(),
                            blocking_loop=blocking)
    return ctl


def timed(fn, *a):
    t0 = time.perf_counter()
    fn(*a)
    return (time.perf_counter() - t0) * 1e3


def wait_job(ctl, timeout=5.0):
    job = ctl._route_job
    if job is not None:
        job[0].result(timeout)


def test_background_refresh():
    """THE 2026-10-15 LOOP FIX, through the real TankController (CLAUDE.md
    39.6). The wavefront is made deliberately slow (SLOW_S) so that "did the
    control thread wait for it" is a timing question with a wide margin:
    under 50 ms against at least 300."""
    import control_node_v3 as CN
    import wavefront as wf
    real = wf.distance_field_m
    calls = []

    def slow(*a, **k):
        calls.append(1)
        time.sleep(SLOW_S)
        return real(*a, **k)

    wf.distance_field_m = slow
    try:
        _background_refresh(CN, calls)
    finally:
        wf.distance_field_m = real


def _background_refresh(CN, calls):
    now = [100.0]
    clock = lambda: now[0]                                  # noqa: E731
    goal = {"cmd": "goto", "x": -2.0, "y": 1.5}

    # -- 6. goto builds the route ONCE, and the replan uses it ------------
    for blocking, want in ((False, 1), (True, 2)):
        calls.clear()
        ctl = controller(room_map(block=False), blocking, clock)
        ack = ctl._handle(dict(goal))
        ctl._replan((0.0, 0.0))
        check(f"goto then the first replan: {want} wavefront build(s) with "
              f"blocking_loop={blocking}",
              ack.ok and len(calls) == want and ctl.plan.ok,
              f"ack {ack.ok} {ack.reason!r}, builds {len(calls)}, "
              f"plan ok {ctl.plan.ok}. The old loop built the same field "
              f"twice per goal on the control thread.")

    # -- 7. the 2 s refresh goes to the worker ----------------------------
    ctl = controller(room_map(block=False), False, clock)
    ctl._handle(dict(goal))
    ctl._replan((0.0, 0.0))
    before = ctl._route
    plan_before = ctl.plan
    now[0] += CN.FIELD_REBUILD_S
    ms = timed(ctl._replan, (0.0, 0.0))
    check("a due refresh does not make the control thread wait",
          ms < 50.0 and ctl._route_job is not None,
          f"replan took {ms:.1f} ms against a {SLOW_S * 1e3:.0f} ms build")
    ok, fld = same_plan(plan_before, ctl.plan)
    check("and while it is in flight the old field keeps driving",
          ctl._route is before and ok, f"first difference: {fld}")
    t_sub = now[0]
    wait_job(ctl)
    now[0] += 0.3
    ctl._replan((0.0, 0.0))
    check("the new field is used from the first replan after it lands, "
          "aged from when its map was copied",
          ctl._route is not before and ctl._route_t == t_sub
          and ctl._route_job is None and ctl.plan.ok,
          f"route_t {ctl._route_t} vs submitted {t_sub}")
    fresh = wp.plan_to(ctl.world, (0.0, 0.0), ctl.goal,
                       lookaheads=CN.LOOKAHEADS_M)
    ok, fld = same_plan(fresh, ctl.plan)
    check("and the plan it gives is the plan a fresh inline build gives",
          ok, f"first difference: {fld}")
    ev = [kw for k, kw in ctl.logger.events if k == "route"]
    check("each background build is logged with its cost and lateness",
          len(ev) == 1 and ev[0]["ok"] and ev[0]["ms"] >= SLOW_S * 1e3 * 0.9,
          str(ev))

    # the same refresh on the old loop blocks, so the switch really is one
    ctl = controller(room_map(block=False), True, clock)
    ctl._handle(dict(goal))
    ctl._replan((0.0, 0.0))
    now[0] += CN.FIELD_REBUILD_S
    ms = timed(ctl._replan, (0.0, 0.0))
    check("--blocking-loop restores the old refresh, on the control thread",
          ms >= SLOW_S * 1e3 * 0.9 and ctl._route_job is None,
          f"replan took {ms:.0f} ms")

    # -- 8. a goal for a different place never inherits a stale build -----
    ctl = controller(room_map(block=False), False, clock)
    ctl._handle(dict(goal))
    ctl._replan((0.0, 0.0))
    now[0] += CN.FIELD_REBUILD_S
    ctl._replan((0.0, 0.0))                     # refresh in flight
    ctl._handle({"cmd": "goto", "x": -2.0, "y": -1.5})
    seeded = ctl._route
    wait_job(ctl)
    n = len(calls)
    ctl._replan((0.0, 0.0))
    check("a build that lands after the goal moved is discarded, and the "
          "new goal's field from goto is kept",
          ctl._route is seeded and len(calls) == n and ctl.plan.ok
          and wp.same_goal(ctl._route.key,
                           wp.route_key(ctl.world, ctl.goal,
                                        ctl.cfg.geofence, True)),
          f"goal {ctl.goal}, route goal {ctl._route.key[:2]}, "
          f"builds on that replan {len(calls) - n}")

    # -- 9. an unroutable goal is retried on the worker -------------------
    ctl = controller(room_map(block=True), False, clock)
    ctl.goal = (2.0, 0.0)
    ctl.arbiter.set_mode(CN.MODE_AUTO)
    ctl._replan((0.0, 0.0))
    check("a goal inside an obstacle is refused with a reason",
          not ctl.plan.ok and "obstacle" in ctl.plan.reason
          and ctl._route_fail is not None, repr(ctl.plan.reason))
    ctl.world = room_map(block=False)           # the obstacle is gone
    calls.clear()
    ms = timed(ctl._replan, (0.0, 0.0))
    check("when it becomes routable the build does not land on the "
          "control thread",
          ms < 50.0 and not ctl.plan.ok and ctl._route_job is not None,
          f"replan took {ms:.1f} ms")
    wait_job(ctl)
    ctl._replan((0.0, 0.0))
    check("and the tank gets its route from the worker's answer",
          ctl.plan.ok and ctl._route_fail is None and len(calls) == 1,
          f"plan ok {ctl.plan.ok}, builds {len(calls)}")


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    print()
    w = a_map()

    # -- 1. THE ONE THAT MATTERS -------------------------------------------
    goal = (3.0, 2.0)
    rf, reason = wp.build_route(w, goal)
    bad, first = 0, None
    for rx in np.linspace(-3.5, 3.5, 15):
        for ry in np.linspace(-3.5, 3.5, 15):
            fresh = wp.plan_to(w, (rx, ry), goal)
            cached = wp.route_from(rf, (rx, ry))
            ok, fld = same_plan(fresh, cached)
            if not ok:
                bad += 1
                first = first or (round(rx, 2), round(ry, 2), fld)
    check("a cached descent is identical to a fresh plan_to at every robot "
          "position, field by field",
          bad == 0,
          f"{225 - bad} of 225 positions identical"
          + (f"; first difference at {first}" if first else ""))

    # -- 2. the key invalidates on everything that can move under it -------
    k0 = wp.route_key(w, goal, None, True)
    check("the same situation gives the same key",
          k0 == wp.route_key(w, goal, None, True))
    check("a moved goal invalidates", k0 != wp.route_key(w, (3.1, 2.0), None, True))
    check("the through-unknown flag invalidates",
          k0 != wp.route_key(w, goal, None, False))
    # THE MAP MOVES. world_map pads and recentres as the tank explores, which
    # shifts _ox and the array shape; a cached field would index wrong cells.
    before_shape = w.codes().shape
    g2 = OccupancyGridV2()
    rng = np.random.default_rng(5)
    far = np.stack([rng.uniform(8, 12, 20000), rng.uniform(8, 12, 20000),
                    rng.uniform(0.1, 0.3, 20000)], 1).astype(np.float32)
    for _ in range(6):
        g2.update(far, (10.0, 10.0), 0.0)
    w.integrate_grid(g2, (10.0, 10.0))
    check("the map padding and recentring invalidates - the cached field "
          "would otherwise index the wrong cells",
          k0 != wp.route_key(w, goal, None, True),
          f"grid went {before_shape} -> {w.codes().shape}")

    # -- 3. an unroutable goal is reported, not cached ---------------------
    w2 = a_map(seed=1)
    rf2, why = wp.build_route(w2, (500.0, 500.0))
    check("a goal off the map returns no field and a reason, so the caller "
          "cannot cache a broken route",
          rf2 is None and why != "", f"reason={why!r}")

    # -- 4. the split is worth having --------------------------------------
    w3 = a_map(seed=2)
    rf3, _ = wp.build_route(w3, (3.0, 2.0))
    for _ in range(5):
        wp.route_from(rf3, (0.0, 0.0))
    t0 = time.perf_counter()
    for _ in range(200):
        wp.route_from(rf3, (0.0, 0.0))
    t_cheap = (time.perf_counter() - t0) / 200 * 1000
    t0 = time.perf_counter()
    for _ in range(10):
        wp.plan_to(w3, (0.0, 0.0), (3.0, 2.0))
    t_full = (time.perf_counter() - t0) / 10 * 1000
    check("the per-step half is at least 20x cheaper than a full replan",
          t_full / max(t_cheap, 1e-9) >= 20.0,
          f"full replan {t_full:.2f} ms, cached descent {t_cheap:.2f} ms, "
          f"{t_full/max(t_cheap,1e-9):.0f}x. On the robot the full form cost "
          f"a median 103.5 ms ON THE CONTROL THREAD and halved the policy's "
          f"decision rate to 6.6 Hz.")

    # -- 5. the node's rebuild period is the SIMULATOR's, not a new number --
    import control_node_v3 as CN
    import tank_spec_sim as S
    check("FIELD_REBUILD_S is the simulator's own plan cadence, so the "
          "robot's plan is exactly as fresh as the trained one",
          CN.FIELD_REBUILD_S == S.REPLAN_PERIOD_S,
          f"node {CN.FIELD_REBUILD_S} s vs sim REPLAN_PERIOD_S "
          f"{S.REPLAN_PERIOD_S} s")

    # -- 6-9. the refresh is on a worker, through the real controller -----
    test_background_refresh()

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
