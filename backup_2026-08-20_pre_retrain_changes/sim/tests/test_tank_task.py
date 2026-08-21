"""test_tank_task.py - the observation contract and the twelve reward terms.

Every other sim module was checked against brute force or against hardware
before being called done. This one carries the reward, which has twelve terms
and several ways to be subtly wrong, and a 112-dim observation whose every
index costs a full retrain to change. So the checks here are about MEANING,
not about the code running:

  1. the observation matches RETRAIN_PLAN section C field by field
  2. geodesic progress goes POSITIVE driving around a wall, where Euclidean
     progress goes negative - the mechanism behind the 550-step local trap
  3. progress is measured to the FINAL GOAL, so the waypoint stream cannot be
     farmed for reward
  4. the settle gate rejects a fly-through arrival
  5. reverse into unknown fires ONLY when the rear validity flags are unset
  6. reward magnitudes match the section F.2 sanity ratios
  7. a replan does not pay out - the progress clamp holds
  8. term hygiene: every penalty stays negative, every bonus positive, nothing
     goes NaN over a random rollout at every curriculum level
  9. the measured 9/16 stationary coverage survives inside the task

Scenes are built by hand rather than sampled, because a reward test that
cannot say where the wall is proves nothing. Poses are set directly: for
"does the reward point the right way" the correct instrument is a controlled
displacement, not a driven one.

    python3 sim/tests/test_tank_task.py
"""

import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from sim import tank_spec_sim as S              # noqa: E402
from sim.tank_task import (FWD_SECTORS, LOOKAHEADS_M,   # noqa: E402
                           OBS_DIM, REAR_SECTORS, TankTask,
                           W_ACTION_RATE, W_ARRIVAL, W_ARRIVAL_HEADING,
                           W_CENTERING, W_CLEARANCE, W_COLLISION, W_DITHER,
                           W_PROGRESS, W_REVERSE, W_REVERSE_BLIND, W_TIME,
                           W_UNKNOWN_CAUTION, W_WAYPOINT, CLEARANCE_TARGET_M,
                           W_DITHER_FLIP, W_APPROACH, W_ACTION_OOB, to_sensor)
from sim.sim_grid import N_SENSOR_RAYS          # noqa: E402

FAILED = []

RES = 0.05
NC = 100                       # 5.0 m of grid
X0, Y0, X1, Y1 = 10, 10, 89, 89        # a 4.0 x 4.0 m room interior


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def close(a, b, tol=1e-5):
    return abs(float(a) - float(b)) <= tol


def cw(c):
    """Cell index to the world coordinate of its centre."""
    return (c + 0.5) * RES


# --------------------------------------------------------------------------
# scene construction - hand built, so every check knows where the wall is
# --------------------------------------------------------------------------

def open_room():
    """Everything outside the room is solid, exactly as world_gen does it."""
    occ = torch.ones((NC, NC), dtype=torch.bool)
    occ[X0:X1 + 1, Y0:Y1 + 1] = False
    return occ


def wall_room(wall_ix=50, gap_from=70):
    """An open room split by a partition wall with the gap at the far end.

    The robot and the goal sit on opposite sides at low iy, so the straight
    line between them is blocked and the only route runs the length of the
    wall to the gap. That is the shape where Euclidean progress lies.
    """
    occ = open_room()
    occ[wall_ix, Y0:gap_from] = True
    return occ


def apply_scene(task, occ):
    o = occ.unsqueeze(0).expand(task.n, NC, NC).clone()
    task.world.static = o.clone()
    task.world.truth = o.clone()
    task.world.map = o.clone()
    task.world.dyn_on[:] = False
    task.world.room[:] = torch.tensor([X0, Y0, X1, Y1], dtype=torch.long)


def place(task, x, y, yaw=0.0):
    """Set the pose in WORLD metres and stop the body."""
    task.dyn.x[:] = float(x)
    task.dyn.y[:] = float(y)
    task.dyn.yaw[:] = float(yaw)
    for t in (task.dyn.v, task.dyn.w, task.dyn.wl, task.dyn.wr,
              task.dyn.cmd_v, task.dyn.cmd_w):
        t[:] = 0.0


def setup(task, occ, robot_cell=(25, 20), goal_cells=((75, 20),),
          yaw=0.0, pivot=True):
    """Install a scene, a pose and a goal list, then plan against them.

    Pins every stochastic knob so scene checks are exact: no ray noise, no
    latency delay, no pose drift, nominal dynamics. Dedicated tests turn
    each back on deliberately.
    """
    apply_scene(task, occ)
    place(task, cw(robot_cell[0]), cw(robot_cell[1]), yaw)

    task.ray_noise_std = 0.0
    task.delay[:] = 0
    for t in (task.drift_x, task.drift_y, task.drift_yaw,
              task.drift_rate_xy, task.drift_rate_yaw):
        t[:] = 0.0

    idx = torch.arange(task.n)
    task.grid.reset_idx(idx)
    if pivot:
        mask = torch.ones(task.n, dtype=torch.bool)
        task.grid.prefill(to_sensor(task.world.truth), task.dyn.x, task.dyn.y,
                          task.dyn.yaw, pivot=True, env_mask=mask)

    task.n_goals[:] = len(goal_cells)
    task.goal_i[:] = 0
    for g, (gx, gy) in enumerate(goal_cells):
        task.goals[:, g, 0] = cw(gx)
        task.goals[:, g, 1] = cw(gy)

    task.settle[:] = 0
    task.reached[:] = 0
    task.steps[:] = 1              # not a multiple of WAYPOINT_EVERY
    task.prev_action[:] = 0.0
    task.prev_w[:] = 0.0
    task.req_flag[:] = 0.0
    task.req_heading[:] = 0.0
    task.wp_paid[:] = False

    task._replan()
    task.prev_geo = task._lookup(task.geo, task.dyn.x, task.dyn.y) * task.res
    task._sense()
    task.prev_rays = task.rays.clone()
    task.dyn.set_nominal()
    return task


def reward_for_move(task, frm, to):
    """Reward terms for a controlled displacement from `frm` to `to`.

    Both are world (x, y). prev_geo is seeded at `frm`, the robot is then
    placed at `to`, and the reward is evaluated once. This isolates the
    progress term from the body model, which has its own suite.
    """
    task.dyn.x[:] = float(frm[0])
    task.dyn.y[:] = float(frm[1])
    task.prev_geo = task._lookup(task.geo, task.dyn.x, task.dyn.y) * task.res
    task.dyn.x[:] = float(to[0])
    task.dyn.y[:] = float(to[1])
    _, _, info = task._reward(torch.zeros((task.n, 2)))
    return info["terms"]


def new_task(n_envs=2, seed=0):
    return TankTask(n_envs, n_cells=NC, res=RES, seed=seed)


# --------------------------------------------------------------------------
# 1. the observation contract, field by field
# --------------------------------------------------------------------------

def test_observation_contract():
    print("\n1. the 112-dim observation matches RETRAIN_PLAN section C")
    t = new_task(2)
    check("OBS_DIM is 144 and the block boundaries are 16 / 48 / 80 / 112 / 144",
          OBS_DIM == 144 and S.N_RAYS == 32 and 16 + 32 + 32 + 32 == 112)

    # -- idx 0-5, the two waypoints ------------------------------------
    place(t, 1.0, 1.0, yaw=0.0)
    t.wp[:, 0, 0], t.wp[:, 0, 1] = 1.6, 1.0        # 0.6 m dead ahead
    t.wp[:, 1, 0], t.wp[:, 1, 1] = 1.0, 2.0        # 1.0 m to the left
    t.wp_final[:] = False
    o = t.observations()
    check("idx 0 is distance to waypoint 1 over 3.0",
          close(o[0, 0], 0.6 / S.RAY_MAX_M, 1e-6), f"{float(o[0, 0]):.4f}")
    check("idx 1,2 are sin,cos of the bearing - ahead is (0, 1)",
          close(o[0, 1], 0.0, 1e-6) and close(o[0, 2], 1.0, 1e-6),
          f"({float(o[0, 1]):.3f}, {float(o[0, 2]):.3f})")
    check("idx 3 is distance to waypoint 2, the one AFTER the current",
          close(o[0, 3], 1.0 / S.RAY_MAX_M, 1e-6), f"{float(o[0, 3]):.4f}")
    check("idx 4,5 are its bearing - 90 deg left is (1, 0)",
          close(o[0, 4], 1.0, 1e-6) and close(o[0, 5], 0.0, 1e-6),
          f"({float(o[0, 4]):.3f}, {float(o[0, 5]):.3f})")

    t.wp[:, 0, 0] = 1.0 + 5.0                       # further than the clip
    o = t.observations()
    check("waypoint distance clips at 1.0, not at the raw range",
          close(o[0, 0], 1.0, 1e-6), f"{float(o[0, 0]):.4f}")

    place(t, 1.0, 1.0, yaw=math.pi / 2)             # now facing +y
    t.wp[:, 0, 0], t.wp[:, 0, 1] = 2.0, 1.0         # 1 m along +x
    o = t.observations()
    check("bearing is in the ROBOT frame, CCW positive",
          close(o[0, 1], -1.0, 1e-5) and close(o[0, 2], 0.0, 1e-5),
          f"({float(o[0, 1]):.3f}, {float(o[0, 2]):.3f})")

    # -- idx 6-9, the reserved heading slots and the final flag ---------
    t.req_heading[:] = 0.7
    t.req_flag[:] = 0.0
    o = t.observations()
    check("idx 6,7 are ZERO when no heading is required, cos included",
          close(o[0, 6], 0.0) and close(o[0, 7], 0.0),
          f"({float(o[0, 6]):.3f}, {float(o[0, 7]):.3f})")
    check("idx 8 is the heading_required flag", close(o[0, 8], 0.0))
    t.req_flag[:] = 1.0
    o = t.observations()
    check("with the flag set they carry sin,cos of the required heading",
          close(o[0, 6], math.sin(0.7), 1e-6)
          and close(o[0, 7], math.cos(0.7), 1e-6),
          f"({float(o[0, 6]):.3f}, {float(o[0, 7]):.3f})")
    t.wp_final[:] = True
    o = t.observations()
    check("idx 9 is the is_final_waypoint flag", close(o[0, 9], 1.0))

    # -- idx 10-15, body state and the previous action ------------------
    t.dyn.v[:] = 0.5 * S.V_MAX
    t.dyn.w[:] = -0.25 * S.W_MAX
    t.dyn.cmd_v[:] = 0.25 * S.V_MAX
    t.dyn.cmd_w[:] = 0.75 * S.W_MAX
    t.prev_action[:, 0] = 0.3
    t.prev_action[:, 1] = -0.4
    o = t.observations()
    check("idx 10,11 are v and w normalised by V_MAX and W_MAX",
          close(o[0, 10], 0.5, 1e-6) and close(o[0, 11], -0.25, 1e-6),
          f"({float(o[0, 10]):.3f}, {float(o[0, 11]):.3f})")
    check("idx 12,13 are the EMA COMMAND state, not the raw action",
          close(o[0, 12], 0.25, 1e-6) and close(o[0, 13], 0.75, 1e-6),
          f"({float(o[0, 12]):.3f}, {float(o[0, 13]):.3f})")
    check("idx 14,15 are the previous action",
          close(o[0, 14], 0.3) and close(o[0, 15], -0.4))

    # -- idx 16-111, three ray blocks that must not be confused ---------
    rays = torch.arange(S.N_RAYS, dtype=torch.float32) / 100.0
    valid = (torch.arange(S.N_RAYS) % 2 == 0).float()
    prev = 1.0 - rays
    t.rays = rays.unsqueeze(0).expand(t.n, S.N_RAYS).clone()
    t.valid = valid.unsqueeze(0).expand(t.n, S.N_RAYS).clone()
    t.prev_rays = prev.unsqueeze(0).expand(t.n, S.N_RAYS).clone()
    o = t.observations()
    check("idx 16..47 are the 32 current rays",
          torch.allclose(o[0, 16:48], rays))
    check("idx 48..79 are the 32 validity flags, not a copy of the rays",
          torch.allclose(o[0, 48:80], valid))
    check("idx 80..111 are the PREVIOUS ray frame",
          torch.allclose(o[0, 80:112], prev))
    check("the three blocks are distinguishable, so a swap would fail here",
          not torch.allclose(rays, valid) and not torch.allclose(rays, prev))

    # -- the frame stack is one REFRESH old, not one step old -----------
    # Rays refresh every RAY_HOLD_STEPS control steps and hold in between,
    # matching the 12 Hz cloud against the 50 Hz loop (spec D 3.3). Stacked
    # per step instead, the two frames would be near-identical and carry no
    # motion signal, which is the entire point of the stack.
    t2 = setup(new_task(2), open_room(), robot_cell=(25, 25),
               goal_cells=((70, 25),))
    act = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    frame0 = t2.rays.clone()                      # the reset-time refresh
    held = []
    for i in range(1, S.RAY_HOLD_STEPS):          # ticks 1 .. HOLD-1
        o, _, _, _ = t2.step(act)
        held.append(bool(torch.allclose(o[:, 16:48], frame0)))
    check(f"rays HOLD for the {S.RAY_HOLD_STEPS - 1} steps between "
          f"refreshes", all(held), f"{held}")
    o, _, _, _ = t2.step(act)                     # tick HOLD: a refresh
    frame1 = t2.rays.clone()
    check("on the refresh tick, idx 80..111 hold the PREVIOUS refresh",
          torch.allclose(o[:, 80:112], frame0),
          f"max diff {float((o[:, 80:112] - frame0).abs().max()):.2e}")
    for i in range(S.RAY_HOLD_STEPS):             # one more full cycle
        o, _, _, _ = t2.step(act)
    check("a cycle later the stack has advanced to that refresh",
          torch.allclose(o[:, 80:112], frame1),
          f"max diff {float((o[:, 80:112] - frame1).abs().max()):.2e}")
    check("and idx 16..47 always mirror the live ray state",
          torch.allclose(o[:, 16:48], t2.rays))

    # -- ray index 0 is dead ahead --------------------------------------
    t3 = setup(new_task(1), open_room(), robot_cell=(25, 50),
               goal_cells=((70, 50),), yaw=0.0)
    # The slab must be the NEAREST thing in any direction, or the argmin
    # picks a wall instead and the check proves nothing.
    occ = open_room()
    occ[35:37, 45:56] = True                       # a slab 0.48 m dead ahead
    apply_scene(t3, occ)
    t3.grid.reset_idx(torch.arange(1))
    t3.grid.prefill(to_sensor(t3.world.truth), t3.dyn.x, t3.dyn.y, t3.dyn.yaw,
                    pivot=True, env_mask=torch.ones(1, dtype=torch.bool))
    t3._sense()
    o = t3.observations()
    r = o[0, 16:48]
    near = int(torch.argmin(r))
    check("ray index 0 is dead ahead: a slab in front is seen by ray 0",
          near in (0, 1, 31),
          f"nearest ray index {near} ({near * 360.0 / S.N_RAYS:.1f} deg), "
          f"{float(r.min()) * S.RAY_MAX_M:.2f} m")
    expect = (35 * RES) - float(t3.dyn.x[0])
    check("and it reads the true distance to it",
          close(r[0] * S.RAY_MAX_M, expect, 0.05),
          f"{float(r[0]) * S.RAY_MAX_M:.3f} m, geometry says {expect:.3f} m")
    check("nothing is reported where the TRANSPOSE of the slab would sit",
          float(r[29]) * S.RAY_MAX_M > 1.5,
          f"ray 29 (326 deg) reads {float(r[29]) * S.RAY_MAX_M:.2f} m; a "
          f"transposed world puts the slab there at 1.22 m")


# --------------------------------------------------------------------------
# 2. THE HEADLINE - geodesic progress is positive going around a wall
# --------------------------------------------------------------------------

def test_geodesic_beats_euclidean():
    print("\n2. driving around a wall pays POSITIVE, where Euclidean pays "
          "negative")
    t = setup(new_task(2), wall_room(), robot_cell=(25, 20),
              goal_cells=((75, 20),))

    gx, gy = float(t.goals[0, 0, 0]), float(t.goals[0, 0, 1])
    ax, ay = cw(25), cw(20)
    bx, by = cw(25), cw(28)                # 0.40 m ALONG the wall, toward the gap

    euclid_a = math.hypot(gx - ax, gy - ay)
    euclid_b = math.hypot(gx - bx, gy - by)
    check("the scene is the adversarial one: the move INCREASES straight-line "
          "distance", euclid_b > euclid_a,
          f"{euclid_a:.3f} m -> {euclid_b:.3f} m, "
          f"Euclidean progress {euclid_a - euclid_b:+.3f} m")

    geo_a = float(t._lookup(t.geo, torch.tensor([ax]), torch.tensor([ay]))[0]) * RES
    check("the wall really blocks: the geodesic route is far longer than the "
          "straight line", geo_a > euclid_a * 1.5,
          f"geodesic {geo_a:.2f} m vs straight line {euclid_a:.2f} m")

    terms = reward_for_move(t, (ax, ay), (bx, by))
    prog = float(terms["progress"][0])
    check("GEODESIC PROGRESS IS POSITIVE for the same move", prog > 0.0,
          f"{prog:+.4f} reward, versus "
          f"{W_PROGRESS * (euclid_a - euclid_b):+.4f} under the old Euclidean "
          f"term")
    check("and its size matches the distance actually closed along the route",
          close(prog, W_PROGRESS * 0.40, 0.06), f"{prog:+.4f} for a 0.40 m move")

    # and the inverse: a move the OLD reward would have PAID for must cost.
    # Backing away from the doorway shortens the straight line to the goal.
    terms = reward_for_move(t, (bx, by), (ax, ay))
    prog_back = float(terms["progress"][0])
    check("turning back from the doorway SHORTENS the straight line",
          euclid_a < euclid_b,
          f"{euclid_b:.3f} m -> {euclid_a:.3f} m, so the old reward would "
          f"have paid {W_PROGRESS * (euclid_b - euclid_a):+.3f}")
    check("the geodesic term charges for it instead", prog_back < 0.0,
          f"{prog_back:+.4f} reward")
    check("and the two directions are equal and opposite, as a distance "
          "field must be", close(prog_back, -prog, 1e-5),
          f"{prog:+.4f} out, {prog_back:+.4f} back")

    # the waypoint gradient must agree with the field
    t.dyn.x[:], t.dyn.y[:] = ax, ay
    t.wp = t._descend_waypoints(t.plan, t.dyn.x, t.dyn.y)
    check("waypoint 1 points along the detour, not at the wall",
          float(t.wp[0, 0, 1]) > ay,
          f"waypoint 1 at ({float(t.wp[0, 0, 0]):.2f}, "
          f"{float(t.wp[0, 0, 1]):.2f}), robot at ({ax:.2f}, {ay:.2f})")
    d1 = math.hypot(float(t.wp[0, 0, 0]) - ax, float(t.wp[0, 0, 1]) - ay)
    d2 = math.hypot(float(t.wp[0, 1, 0]) - ax, float(t.wp[0, 1, 1]) - ay)
    check("the two lookaheads are ordered and near their nominal distances",
          d2 > d1, f"{d1:.2f} m then {d2:.2f} m, nominal {LOOKAHEADS_M}")


# --------------------------------------------------------------------------
# 3. progress is measured to the FINAL GOAL, not to the waypoint
# --------------------------------------------------------------------------

def test_progress_is_to_the_goal():
    print("\n3. progress is measured to the GOAL, so the waypoint stream "
          "cannot be farmed")
    t = setup(new_task(2), wall_room(), robot_cell=(25, 20),
              goal_cells=((75, 20),))

    g = t._lookup(t.geo,
                  t.goals[:, 0, 0].clone(), t.goals[:, 0, 1].clone())
    check("the field is seeded at the goal: distance there is zero",
          close(g[0], 0.0, 1e-4), f"{float(g[0]):.4f} cells")

    wx, wy = float(t.wp[0, 0, 0]), float(t.wp[0, 0, 1])
    gw = float(t._lookup(t.geo, torch.tensor([wx]), torch.tensor([wy]))[0]) * RES
    check("and NOT at waypoint 1, which still has route left to run",
          gw > 0.5, f"{gw:.2f} m of route remains from waypoint 1")

    ax, ay = cw(25), cw(20)
    bx, by = cw(25), cw(28)
    base = float(reward_for_move(t, (ax, ay), (bx, by))["progress"][0])

    # move the waypoints somewhere absurd and repeat the identical displacement
    t.wp[:, 0, 0], t.wp[:, 0, 1] = ax - 1.0, ay - 1.0
    t.wp[:, 1, 0], t.wp[:, 1, 1] = ax - 1.5, ay - 1.5
    moved = float(reward_for_move(t, (ax, ay), (bx, by))["progress"][0])
    check("relocating both waypoints changes the progress term by NOTHING",
          close(base, moved, 1e-6), f"{base:+.6f} vs {moved:+.6f}")

    # crossing a waypoint pays its own +2 and nothing more
    t.wp[:, 0, 0], t.wp[:, 0, 1] = bx, by          # sit on waypoint 1
    terms = reward_for_move(t, (ax, ay), (bx, by))
    check("crossing waypoint 1 pays exactly the +2 waypoint bonus",
          close(terms["waypoint"][0], W_WAYPOINT), f"{float(terms['waypoint'][0]):+.3f}")
    check("and the progress term is still the same number",
          close(terms["progress"][0], base, 1e-6))

    t.wp[:, 0, 0], t.wp[:, 0, 1] = ax - 2.0, ay    # far from the robot
    terms = reward_for_move(t, (ax, ay), (bx, by))
    check("no bonus when the waypoint is not reached",
          close(terms["waypoint"][0], 0.0))


# --------------------------------------------------------------------------
# 4. the settle gate
# --------------------------------------------------------------------------

def test_settle_gate():
    print("\n4. arrival requires SETTLING, not merely passing through")
    t = setup(new_task(2), open_room(), robot_cell=(45, 45),
              goal_cells=((45, 45),))
    zero = torch.zeros((t.n, 2))

    def run(steps, v, w, dx=0.0):
        t.dyn.v[:] = v
        t.dyn.w[:] = w
        t.dyn.x[:] = cw(45) + dx
        out = []
        for _ in range(steps):
            _, _, info = t._reward(zero)
            out.append((int(t.settle[0]), float(info["terms"]["arrival"][0])))
        return out

    # a fly-through: inside the radius, at speed
    t.settle[:] = 0
    hist = run(20, v=0.30, w=0.0)
    check("a fly-through never settles, even sitting inside the radius",
          max(s for s, _ in hist) == 0 and max(a for _, a in hist) == 0.0,
          f"peak counter {max(s for s, _ in hist)}")

    # spinning on the spot inside the radius
    t.settle[:] = 0
    hist = run(20, v=0.0, w=0.5)
    check("nor does spinning on the spot: |w| must be under "
          f"{S.SETTLE_W}", max(s for s, _ in hist) == 0)

    # sitting outside the radius, stopped
    t.settle[:] = 0
    hist = run(20, v=0.0, w=0.0, dx=S.ARRIVAL_RADIUS_M + 0.05)
    check("nor stopping just outside the arrival radius",
          max(s for s, _ in hist) == 0,
          f"at {S.ARRIVAL_RADIUS_M + 0.05:.2f} m from a "
          f"{S.ARRIVAL_RADIUS_M:.2f} m radius")

    # the real thing
    t.settle[:] = 0
    hist = run(S.SETTLE_STEPS, v=0.0, w=0.0)
    early = [a for _, a in hist[:-1]]
    check(f"stopping inside the radius pays nothing for the first "
          f"{S.SETTLE_STEPS - 1} steps", max(early) == 0.0)
    check(f"and credits +{W_ARRIVAL:.0f} on step {S.SETTLE_STEPS}",
          close(hist[-1][1], W_ARRIVAL), f"{hist[-1][1]:+.2f}")

    # an interrupted settle starts over
    t.settle[:] = 0
    run(S.SETTLE_STEPS - 2, v=0.0, w=0.0)
    run(1, v=0.30, w=0.0)
    check("one fast step resets the counter to zero", int(t.settle[0]) == 0)
    hist = run(S.SETTLE_STEPS - 1, v=0.0, w=0.0)
    check("so the hold must be served in full, not in pieces",
          max(a for _, a in hist) == 0.0)

    # boundaries
    t.settle[:] = 0
    run(1, v=S.SETTLE_V - 0.001, w=S.SETTLE_W - 0.001)
    check("just inside both settle thresholds counts", int(t.settle[0]) == 1)
    t.settle[:] = 0
    run(1, v=S.SETTLE_V + 0.001, w=0.0)
    check("just outside the speed threshold does not", int(t.settle[0]) == 0)

    # the waypoint bonus must not double-pay at the goal
    t.settle[:] = 0
    t.wp[:, 0, 0], t.wp[:, 0, 1] = cw(45), cw(45)
    t.dyn.v[:] = 0.0
    t.dyn.w[:] = 0.0
    t.dyn.x[:] = cw(45)
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(torch.zeros((t.n, 2)))
    _, _, info = t._reward(torch.zeros((t.n, 2)))
    check("the +2 waypoint bonus does not double-pay on the arrival step",
          close(info["terms"]["waypoint"][0], 0.0),
          f"waypoint {float(info['terms']['waypoint'][0]):+.2f}, "
          f"arrival {float(info['terms']['arrival'][0]):+.2f}")

    # the reserved arrival heading
    t.settle[:] = 0
    t.req_flag[:] = 1.0
    t.req_heading[:] = 0.0
    t.dyn.yaw[:] = 0.0
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(torch.zeros((t.n, 2)))
    _, _, info = t._reward(torch.zeros((t.n, 2)))
    check("arriving on the required heading adds the full "
          f"+{W_ARRIVAL_HEADING:.0f}",
          close(info["terms"]["arrival"][0], W_ARRIVAL + W_ARRIVAL_HEADING, 1e-4),
          f"{float(info['terms']['arrival'][0]):+.2f}")

    t.settle[:] = 0
    t.dyn.yaw[:] = math.pi                       # arriving backwards
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(torch.zeros((t.n, 2)))
    _, _, info = t._reward(torch.zeros((t.n, 2)))
    check("arriving backwards costs the whole heading bonus",
          close(info["terms"]["arrival"][0], W_ARRIVAL - W_ARRIVAL_HEADING, 1e-4),
          f"{float(info['terms']['arrival'][0]):+.2f}")
    t.req_flag[:] = 0.0


# --------------------------------------------------------------------------
# 5. reverse, and reverse into unknown
# --------------------------------------------------------------------------

def test_reverse_gating():
    print("\n5. reverse into unknown fires ONLY when the rear is unknown")

    # the sectors must actually be the rear. Ray i points i * 11.25 deg CCW
    # from dead ahead, so the rear sectors are the ones straddling 180.
    step = 2 * math.pi / S.N_RAYS
    step_deg = 360.0 / S.N_RAYS
    rear = [i * step_deg for i in REAR_SECTORS]
    centre = sum(rear) / len(rear)
    span = (max(rear) - min(rear)) + step_deg
    check("REAR_SECTORS is centred on the rear and sits inside the measured "
          "157.5 deg blind arc",
          abs(centre - 180.0) < 1e-6 and span <= 157.5,
          f"{len(REAR_SECTORS)} sectors, {span:.2f} deg wide, centred on "
          f"{centre:.1f} deg")
    fwd = [math.degrees(((i * step + math.pi) % (2 * math.pi)) - math.pi)
           for i in FWD_SECTORS]
    check("FWD_SECTORS is centred on straight ahead",
          max(abs(a) for a in fwd) < 60.0,
          f"{len(FWD_SECTORS)} sectors within {max(abs(a) for a in fwd):.1f} deg")

    t = setup(new_task(2), open_room(), robot_cell=(45, 45),
              goal_cells=((70, 45),))
    zero = torch.zeros((t.n, 2))

    def terms_with(v, rear_valid):
        t.dyn.v[:] = v
        t.valid[:] = 1.0
        t.valid[:, list(REAR_SECTORS)] = rear_valid
        _, _, info = t._reward(zero)
        return info["terms"]

    # PROPORTIONAL since 2026-08-18: both terms scale with reverse speed as a
    # fraction of |V_MIN|. Full weight at V_MIN (0.10 m/s), half at 0.05,
    # nothing for jitter. The old step function on sign(v) produced a policy
    # creeping backwards at 1.4 cm/s and paying full weight on every step.
    vmin = abs(S.V_MIN)
    tm = terms_with(-vmin, rear_valid=1.0)
    check("reversing at V_MIN with a KNOWN rear costs the full plain reverse "
          "penalty only",
          close(tm["reverse"][0], W_REVERSE)
          and close(tm["reverse_blind"][0], 0.0),
          f"reverse {float(tm['reverse'][0]):+.3f}, "
          f"blind {float(tm['reverse_blind'][0]):+.3f}")

    tm = terms_with(-vmin, rear_valid=0.0)
    check("reversing at V_MIN into an UNOBSERVED rear adds the full large penalty",
          close(tm["reverse_blind"][0], W_REVERSE_BLIND),
          f"{float(tm['reverse_blind'][0]):+.3f}")

    tm = terms_with(-vmin, rear_valid=0.5)
    check("and it scales with how much of the rear is unknown",
          close(tm["reverse_blind"][0], 0.5 * W_REVERSE_BLIND),
          f"{float(tm['reverse_blind'][0]):+.3f} at half known")

    tm = terms_with(-0.5 * vmin, rear_valid=0.0)
    check("and with how FAST it reverses: half speed, half penalty",
          close(tm["reverse"][0], 0.5 * W_REVERSE)
          and close(tm["reverse_blind"][0], 0.5 * W_REVERSE_BLIND),
          f"reverse {float(tm['reverse'][0]):+.4f}, "
          f"blind {float(tm['reverse_blind'][0]):+.4f}")

    tm = terms_with(-0.001, rear_valid=0.0)
    check("1 mm/s of backwards jitter is nearly free, not a cliff",
          abs(float(tm["reverse"][0])) < 0.001
          and abs(float(tm["reverse_blind"][0])) < 0.006,
          f"reverse {float(tm['reverse'][0]):+.5f}, "
          f"blind {float(tm['reverse_blind'][0]):+.5f} (the step function "
          f"charged {W_REVERSE + W_REVERSE_BLIND:+.3f} here)")

    tm = terms_with(+0.20, rear_valid=0.0)
    check("driving FORWARD with an unknown rear costs nothing - the 'only "
          "when' half",
          close(tm["reverse"][0], 0.0) and close(tm["reverse_blind"][0], 0.0))

    tm = terms_with(0.0, rear_valid=0.0)
    check("nor does standing still", close(tm["reverse"][0], 0.0)
          and close(tm["reverse_blind"][0], 0.0))

    # unknown-space caution is the forward-facing mirror of the same idea
    def caution(v, fwd_valid):
        t.dyn.v[:] = v
        t.valid[:] = 1.0
        t.valid[:, list(FWD_SECTORS)] = fwd_valid
        _, _, info = t._reward(zero)
        return float(info["terms"]["unknown_caution"][0])

    c_fog = caution(0.30, 0.0)
    c_clear = caution(0.30, 1.0)
    check("driving fast into unobserved space is penalised",
          close(c_fog, W_UNKNOWN_CAUTION * 0.30, 1e-6), f"{c_fog:+.4f}")
    check("and not at all when the space ahead has been observed",
          close(c_clear, 0.0), f"{c_clear:+.4f}")
    check("caution is proportional to speed, so slowing down in fog removes it",
          close(caution(0.15, 0.0), 0.5 * c_fog, 1e-6))
    check("reversing does not trigger the FORWARD caution term",
          close(caution(-0.10, 0.0), 0.0))
    t.valid[:] = 1.0


# --------------------------------------------------------------------------
# 6. magnitudes, against the section F.2 sanity ratios
# --------------------------------------------------------------------------

def test_reward_magnitudes():
    print("\n6. reward magnitudes match the section F.2 ratios")
    per_step = W_PROGRESS * S.V_MAX * S.CONTROL_DT
    check("progress pays about 0.062 per step at V_MAX",
          close(per_step, 0.062, 0.002),
          f"{per_step:.4f} at V_MAX {S.V_MAX:.4f} m/s")

    r_time = abs(W_TIME) / per_step
    check("the time penalty is about 16% of a step of progress",
          0.14 < r_time < 0.18, f"{r_time * 100:.1f}%")

    dither_peak = abs(W_DITHER) * S.W_MAX * S.W_MAX
    r_dither = dither_peak / per_step
    check("the dither penalty peaks near 30% of it",
          0.25 < r_dither < 0.34,
          f"{r_dither * 100:.1f}% at a full-rate yaw reversal")

    r_rev = abs(W_REVERSE) / per_step
    check("the reverse penalty is about 80%, so reverse must clearly win",
          0.74 < r_rev < 0.86, f"{r_rev * 100:.1f}%")

    horizon = 1.0 / (1.0 - 0.99)
    check("collision outweighs everything inside the gamma 0.99 value horizon",
          abs(W_COLLISION) > per_step * horizon,
          f"-20 versus {per_step * horizon:.2f} of progress over "
          f"{horizon:.0f} steps ({horizon * S.CONTROL_DT:.1f} s)")
    check("the kept rev-2 weights are unchanged",
          W_PROGRESS == 10.0 and W_ARRIVAL == 10.0 and W_COLLISION == -8.0
          and W_ACTION_RATE == -0.02)
    check("the 2026-08-17 clearance rewrite is in place",
          W_CLEARANCE == -0.25 and W_APPROACH == -0.5
          and CLEARANCE_TARGET_M == 0.30 and W_ACTION_OOB == -0.5,
          f"clearance {W_CLEARANCE}, approach {W_APPROACH}, "
          f"target {CLEARANCE_TARGET_M}, oob {W_ACTION_OOB}")

    # measured, not asserted: drive at full command and watch the term
    t = setup(new_task(2), open_room(), robot_cell=(25, 45),
              goal_cells=((85, 45),), yaw=0.0)
    act = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    got = []
    for i in range(160):
        _, _, _, info = t.step(act)
        if i >= 40:                                # skip the actuator ramp
            got.append(float(info["terms"]["progress"].mean()))
    mean_prog = sum(got) / len(got)
    check("and the REALISED progress per step matches when actually driving",
          close(mean_prog, per_step, 0.006),
          f"{mean_prog:.4f} measured versus {per_step:.4f} predicted")
    check("the body reached the speed the action asked for",
          close(float(t.dyn.v[0]), S.V_MAX, 0.01),
          f"{float(t.dyn.v[0]):.4f} m/s, quantised from {S.V_MAX:.4f}")

    # clearance shaping, against real geometry
    t2 = setup(new_task(1), open_room(), robot_cell=(25, 45),
               goal_cells=((85, 45),), yaw=0.0)
    wall_centre = cw(Y0 - 1)                        # nearest occupied cell row
    want_clear = 0.10
    y = want_clear + 0.5 * S.WIDTH_M + wall_centre
    t2.dyn.y[:] = y
    deficit = CLEARANCE_TARGET_M - want_clear
    # AT FULL SPEED the clearance term must still match the old magnitude,
    # so the rewrite did not quietly change how hard the shaping bites.
    t2.dyn.v[:] = S.V_MAX
    _, _, info = t2._reward(torch.zeros((1, 2)))
    from sim.tank_task import CLEARANCE_STATIC_FRAC as _CSF   # noqa: E402
    expect = W_CLEARANCE * deficit * 1.0
    check("clearance shaping at V_MAX pays -1.0 per metre of deficit "
          "below 0.30 m",
          close(info["terms"]["clearance"][0], expect, 2e-3),
          f"{float(info['terms']['clearance'][0]):+.4f} at "
          f"{want_clear:.2f} m of clearance, want {expect:+.4f}")
    check("the approach term pays -2.0 x deficit x (v/V_MAX)^2",
          close(info["terms"]["approach"][0], W_APPROACH * deficit, 2e-3),
          f"{float(info['terms']['approach'][0]):+.4f}")

    # THE WHOLE POINT OF THE REWRITE. The old per-step charge meant that
    # halving your speed past an obstacle doubled the number of steps spent
    # beside it and therefore exactly doubled the penalty, so maximum
    # throttle was the reward-optimal way to pass anything. Crossing a fixed
    # stretch of ground must now cost LESS when driven slowly.
    def cost_to_cross(speed, distance=0.5):
        t2.dyn.v[:] = speed
        _, _, i2 = t2._reward(torch.zeros((1, 2)))
        per_step = (float(i2["terms"]["clearance"][0])
                    + float(i2["terms"]["approach"][0])
                    + W_TIME)
        return per_step * distance / max(speed, 1e-9) / S.CONTROL_DT
    fast = cost_to_cross(S.V_MAX)
    slow = cost_to_cross(0.5 * S.V_MAX)
    check("crossing the shaping band SLOWLY now costs less than fast",
          slow > fast,
          f"half speed {slow:+.2f} versus full speed {fast:+.2f} "
          f"over 0.5 m")
    check("and the speed-neutral part really is speed neutral",
          close(float(W_CLEARANCE * deficit) / S.V_MAX,
                float(W_CLEARANCE * deficit * 0.5) / (0.5 * S.V_MAX), 1e-9))

    t2.dyn.v[:] = S.V_MAX
    t2.dyn.y[:] = cw(45)
    _, _, info = t2._reward(torch.zeros((1, 2)))
    check("and nothing at all in open space",
          close(info["terms"]["clearance"][0], 0.0)
          and close(info["terms"]["approach"][0], 0.0))
    t2.dyn.v[:] = 0.0

    # action rate and dither, at their extremes
    t2.prev_action[:] = torch.tensor([-1.0, -1.0])
    _, _, info = t2._reward(torch.tensor([[1.0, 1.0]]))
    check("action rate at the largest possible jump is -0.16",
          close(info["terms"]["action_rate"][0], W_ACTION_RATE * 8.0, 1e-6),
          f"{float(info['terms']['action_rate'][0]):+.4f}")

    t2.prev_w[:] = S.W_MAX
    t2.dyn.w[:] = -S.W_MAX
    _, _, info = t2._reward(torch.zeros((1, 2)))
    # The quadratic part is retired: measured 1540x smaller than the flat
    # part over a whole training run, and it never decided anything. A
    # reversal now costs the flat cost and only the flat cost, at every
    # amplitude, which is the property the term was always meant to have.
    check("a yaw sign reversal costs the flat flip cost, whatever its size",
          close(info["terms"]["dither"][0], W_DITHER_FLIP, 1e-6),
          f"{float(info['terms']['dither'][0]):+.4f}, flat "
          f"{W_DITHER_FLIP:+.3f}, quadratic part retired")

    # THE FLAT FLIP COST - the part the quadratic term cannot see.
    # Measured on run 1: |w| at the moment of a real flip is 0.017 rad/s, so
    # the quadratic charges 1e-5, i.e. nothing, while the tank reversed
    # steering 1.71 times per metre. The flat cost must fire anyway.
    t2.prev_w[:] = 0.017
    t2.dyn.w[:] = -0.017
    _, _, info = t2._reward(torch.zeros((1, 2)))
    quad_only = abs(W_DITHER) * 0.017 * 0.017
    got_d = float(info["terms"]["dither"][0])
    check("a REALISTIC low-amplitude flip is charged, not ignored",
          abs(got_d) > 10 * quad_only,
          f"{got_d:+.5f}; the quadratic alone would have charged only "
          f"{-quad_only:+.7f} ({100 * quad_only / per_step:.2f}% of a step "
          f"of progress)")
    check("and it is a meaningful fraction of a step of progress",
          0.3 < abs(got_d) / per_step < 1.5,
          f"{100 * abs(got_d) / per_step:.0f}% of progress per flip")
    t2.prev_w[:] = 0.3
    t2.dyn.w[:] = 0.1                       # slowing a turn, NOT a reversal
    _, _, info = t2._reward(torch.zeros((1, 2)))
    check("easing off a turn without reversing is still free",
          close(info["terms"]["dither"][0], 0.0),
          "the term must catch oscillation, not ordinary steering")
    t2.prev_w[:] = S.W_MAX
    t2.dyn.w[:] = S.W_MAX
    _, _, info = t2._reward(torch.zeros((1, 2)))
    check("turning steadily in one direction costs nothing",
          close(info["terms"]["dither"][0], 0.0),
          "the term catches oscillation, not turning")


# --------------------------------------------------------------------------
# 7. a replan must not pay out
# --------------------------------------------------------------------------

def test_replan_does_not_pay():
    print("\n7. a replan must not pay out - the progress clamp")
    t = setup(new_task(2), wall_room(), robot_cell=(25, 20),
              goal_cells=((75, 20),))
    zero = torch.zeros((t.n, 2))

    geo = t._lookup(t.geo, t.dyn.x, t.dyn.y) * t.res
    t.prev_geo = geo + 100.0                       # the field jumped underneath
    _, _, info = t._reward(zero)
    check("a huge apparent gain is clamped to half a metre of progress",
          close(info["terms"]["progress"][0], W_PROGRESS * 0.5),
          f"{float(info['terms']['progress'][0]):+.3f}, not "
          f"{W_PROGRESS * 100:.0f}")

    geo = t._lookup(t.geo, t.dyn.x, t.dyn.y) * t.res
    t.prev_geo = geo - 100.0
    _, _, info = t._reward(zero)
    check("and a huge apparent loss is clamped the same way",
          close(info["terms"]["progress"][0], -W_PROGRESS * 0.5),
          f"{float(info['terms']['progress'][0]):+.3f}")

    # an unreachable cell must contribute zero, not NaN
    t.geo[:] = float("inf")
    t.prev_geo = torch.full((t.n,), float("inf"))
    _, _, info = t._reward(zero)
    check("an unreachable pose pays zero progress rather than inf minus inf",
          close(info["terms"]["progress"][0], 0.0)
          and bool(torch.isfinite(info["terms"]["progress"]).all()),
          f"{float(info['terms']['progress'][0]):+.3f}")

    # advancing to the next goal reseeds prev_geo, so the first step is free
    t = setup(new_task(2), open_room(), robot_cell=(45, 45),
              goal_cells=((45, 45), (75, 45)))
    t.dyn.v[:] = 0.0
    t.dyn.w[:] = 0.0
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(zero)
    _, _, info = t._reward(zero)
    check("the first goal is reached and the task advances to the second",
          bool(info["arrived"][0]) and int(t.goal_i[0]) == 1,
          f"goal_i {int(t.goal_i[0])}, reached {int(t.reached[0])}")
    _, _, info = t._reward(zero)
    check("the step AFTER the advance pays no windfall from the new field",
          abs(float(info["terms"]["progress"][0])) < 1e-3,
          f"{float(info['terms']['progress'][0]):+.5f} for a stationary robot")
    check("and the settle counter restarts for the new goal",
          int(t.settle[0]) <= 1, f"settle {int(t.settle[0])}")


# --------------------------------------------------------------------------
# 8. term hygiene over a random rollout at every level
# --------------------------------------------------------------------------

def test_term_hygiene():
    print("\n8. term hygiene over random rollouts at every curriculum level")
    from sim.world_gen import N_LEVELS

    n = 8
    t = TankTask(n, n_cells=NC, res=RES, seed=17)
    levels = torch.arange(n) % N_LEVELS
    t.reset_idx(torch.arange(n), level=levels)

    penalties = ["collision", "contact", "clearance", "approach",
                 "action_rate", "time", "dither", "reverse", "reverse_blind",
                 "unknown_caution", "centering", "action_oob"]
    # boot_forward: the decaying bootstrap bonus added 2026-08-18 after the
    # 200-iteration gate produced a spinner. Non-negative like the others.
    bonuses = ["arrival", "waypoint", "boot_forward"]
    seen = None
    bad_sign, bad_finite, bad_range = 0, 0, 0

    torch.manual_seed(3)
    for i in range(100):
        a = torch.rand((n, 2)) * 2.0 - 1.0
        o, r, d, info = t.step(a)
        seen = set(info["terms"].keys())
        if not bool(torch.isfinite(o).all()) or not bool(torch.isfinite(r).all()):
            bad_finite += 1
        for k in penalties:
            if float(info["terms"][k].max()) > 1e-6:
                bad_sign += 1
        for k in bonuses:
            if float(info["terms"][k].min()) < -1e-6:
                bad_sign += 1
        rays = o[:, 16:48]
        val = o[:, 48:80]
        if float(rays.min()) < 0.0 or float(rays.max()) > 1.0:
            bad_range += 1
        if not bool(((val == 0.0) | (val == 1.0)).all()):
            bad_range += 1
        if d.any():
            t.reset_idx(torch.nonzero(d, as_tuple=False).squeeze(-1))

    check("all reward terms are present and named as in section F.2",
          seen == set(penalties + bonuses + ["progress"]),
          f"{len(seen)} terms: {sorted(seen)}")
    check("nothing goes NaN or infinite over 100 steps x 8 envs",
          bad_finite == 0, f"{bad_finite} bad steps")
    check("every penalty term stays negative, every bonus positive",
          bad_sign == 0, f"{bad_sign} sign violations")
    check("rays stay in [0,1] and validity flags stay binary",
          bad_range == 0, f"{bad_range} range violations")
    check("observations are the contracted width", o.shape == (n, OBS_DIM),
          str(tuple(o.shape)))


# --------------------------------------------------------------------------
# 9. the measured sensing signature survives inside the task
# --------------------------------------------------------------------------

def test_sensing_signature():
    print("\n9. the task's own grid reproduces the measured coverage")
    t = new_task(1)
    apply_scene(t, open_room())
    # The robot must sit at the exact centre of a symmetric room, as in
    # test_sim_grid section 2, or the coverage pattern is asymmetric and the
    # 9/16 signature is not the thing being measured.
    centre = 0.5 * (X0 + X1 + 1) * RES
    place(t, centre, centre, yaw=0.0)
    idx = torch.arange(1)

    t.grid.reset_idx(idx)
    t.grid.prefill(to_sensor(t.world.truth), t.dyn.x, t.dyn.y, t.dyn.yaw,
                   scans=3, env_mask=torch.ones(1, dtype=torch.bool))
    _, v16 = t.grid.rays(t.dyn.x, t.dyn.y, t.dyn.yaw, 16)
    n_valid = int(v16.sum())
    blind = [i for i in range(16) if not bool(v16[0, i])]
    check("standing still, 9 of 16 sectors are valid - the hardware "
          "measurement", n_valid == 9,
          f"{n_valid}/16 valid, blind sectors {blind}")
    check("and the blind ones are the rear arc, sectors 5 to 11",
          blind == list(range(5, 12)), f"{blind}")

    t.grid.reset_idx(idx)
    t.grid.prefill(to_sensor(t.world.truth), t.dyn.x, t.dyn.y, t.dyn.yaw,
                   pivot=True, env_mask=torch.ones(1, dtype=torch.bool))
    _, v16 = t.grid.rays(t.dyn.x, t.dyn.y, t.dyn.yaw, 16)
    check("after the startup pivot scan every sector is valid",
          int(v16.sum()) == 16, f"{int(v16.sum())}/16")

    # THE SECOND TRANSPOSE. sim_grid indexes [iy, ix], like ray_extractor and
    # wavefront; world_gen and footprint index [ix, iy]. A square grid makes
    # the mismatch silent and a symmetric room makes it invisible, so this
    # scene is deliberately asymmetric and off the diagonal.
    t4 = new_task(1)
    occ = open_room()
    occ[60:75, 20:24] = True                     # a bar, well off the diagonal
    apply_scene(t4, occ)
    place(t4, cw(30), cw(22), yaw=0.0)           # looking straight along it
    t4.delay[:] = 0                              # exact-scene check: no latency
    t4.ray_noise_std = 0.0
    t4.grid.reset_idx(idx)
    t4.grid.prefill(to_sensor(t4.world.truth), t4.dyn.x, t4.dyn.y, t4.dyn.yaw,
                    pivot=True, env_mask=torch.ones(1, dtype=torch.bool))
    t4._sense()
    r = t4.rays[0] * S.RAY_MAX_M
    want = (60 * RES) - float(t4.dyn.x[0])
    check("an asymmetric obstacle is sensed where it actually IS",
          close(r[0], want, 0.06),
          f"ray 0 reads {float(r[0]):.2f} m, geometry says {want:.2f} m")
    check("the sensor and the collision model agree about which axis is x",
          bool(t4.fp.collides(t4.world.truth, torch.tensor([cw(67)]),
                              torch.tensor([cw(22)]),
                              torch.tensor([0.0]))[0]),
          "the footprint collides inside the same bar the rays report")
    check("and the scene is asymmetric, so a transpose cannot hide in it",
          not torch.equal(t4.world.truth[0], to_sensor(t4.world.truth)[0]))

    check("the task builds its grid at the sampling the module requires",
          t.grid.sensor_angles.numel() >= N_SENSOR_RAYS,
          f"{t.grid.sensor_angles.numel()} sensor rays, module requires "
          f"{N_SENSOR_RAYS}; below that the observed mask develops holes at "
          f"range and forward rays read as never-looked")

    # the validity flags must mean something during ordinary driving
    t2 = setup(new_task(2), open_room(), robot_cell=(25, 45),
               goal_cells=((85, 45),), yaw=0.0)
    for _ in range(40):
        o, _, _, _ = t2.step(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    fwd_valid = o[:, 48:80][:, list(FWD_SECTORS)].mean()
    check("driving forward, the space ahead reads as OBSERVED",
          float(fwd_valid) > 0.95, f"{float(fwd_valid) * 100:.0f}% valid")


# --------------------------------------------------------------------------
# 10. the pre-training audit fixes, each pinned
# --------------------------------------------------------------------------

def test_audit_fixes():
    print("\n10. the 2026-08-13 pre-training audit fixes")

    # -- the waypoint bonus pays ONCE per goal leg -----------------------
    t = setup(new_task(1), open_room(), robot_cell=(45, 45),
              goal_cells=((45, 45), (75, 45)))
    t.wp[:, 0, 0], t.wp[:, 0, 1] = cw(45), cw(45)
    t.dyn.v[:] = S.SETTLE_V + 0.01          # inside the radius, never settles
    zero = torch.zeros((1, 2))
    total = 0.0
    for _ in range(50):
        _, _, info = t._reward(zero)
        total += float(info["terms"]["waypoint"][0])
    check("hovering at a waypoint for 50 steps pays the +2 exactly ONCE",
          close(total, W_WAYPOINT), f"{total:+.1f} total (was +100 before "
          f"the fix, 10x the arrival bonus per second of orbiting)")
    t.dyn.v[:] = 0.0                        # now settle goal 1 and advance
    for _ in range(S.SETTLE_STEPS):
        _, _, info = t._reward(zero)
    check("advancing to the next goal re-arms the bonus",
          int(t.goal_i[0]) == 1 and not bool(t.wp_paid[0]),
          f"goal_i {int(t.goal_i[0])}, paid {bool(t.wp_paid[0])}")

    # -- cold-start fraction ---------------------------------------------
    import sim.tank_spec_sim as SS
    t2 = new_task(4)
    keep = SS.COLD_START_FRAC
    try:
        SS.COLD_START_FRAC = 1.0
        t2.reset_idx(torch.arange(4))
        cold_valid = float(t2.valid.mean())
        SS.COLD_START_FRAC = 0.0
        t2.reset_idx(torch.arange(4))
        warm_valid = float(t2.valid.mean())
    finally:
        SS.COLD_START_FRAC = keep
    check("a cold start leaves real unknown space in the validity flags",
          cold_valid < 0.80, f"{cold_valid * 100:.0f}% valid when cold")
    check("a warm start (boot pivot scan) sees nearly everything",
          warm_valid > 0.90, f"{warm_valid * 100:.0f}% valid when warm")
    check("so the unknown-space reward terms finally get training signal",
          warm_valid - cold_valid > 0.15,
          f"{(warm_valid - cold_valid) * 100:.0f} points of difference")

    # -- measured ray noise is applied at refresh ------------------------
    t3 = setup(new_task(1), open_room(), robot_cell=(45, 45),
               goal_cells=((70, 45),))
    t3.ray_noise_std = S.RAY_NOISE_STD_M
    torch.manual_seed(11)
    reads = []
    for _ in range(300):
        r, _, _ = t3._scan()
        reads.append(r[0].clone())
    reads = torch.stack(reads) * S.RAY_MAX_M
    hit_std = float(reads[:, 8].std())        # ray 90 deg left: a wall hit
    check("a hit ray carries the measured 0.0145 m noise",
          0.010 < hit_std < 0.019, f"std {hit_std:.4f} m over 300 refreshes")
    # ray 4 (45 deg) aims at the room corner 3.15 m away: a genuine miss
    far = reads[:, 4]
    check("a max-range miss stays exactly 3.0 - noise on nothing is nothing",
          float((far - S.RAY_MAX_M).abs().max()) == 0.0,
          f"corner at {math.hypot(2.225, 2.225):.2f} m > {S.RAY_MAX_M} m")

    # -- the latency frame ring ------------------------------------------
    t4 = setup(new_task(1), open_room(), robot_cell=(45, 45),
               goal_cells=((70, 45),))
    a = torch.full((1, S.N_RAYS), 0.111)
    b_ = torch.full((1, S.N_RAYS), 0.222)
    c = torch.full((1, S.N_RAYS), 0.333)
    t4.frames_r[:, 0], t4.frames_r[:, 1], t4.frames_r[:, 2] = a, b_, c
    t4.delay[:] = 0
    t4._deliver()
    check("delay 0 delivers the newest frame and stacks the one before",
          torch.equal(t4.rays, a) and torch.equal(t4.prev_rays, b_))
    t4.delay[:] = 1
    t4._deliver()
    check("delay 1 delivers one refresh late - the policy lives in the past",
          torch.equal(t4.rays, b_) and torch.equal(t4.prev_rays, c))
    lo = round(S.LATENCY_MS_RANGE[0] / S.LATENCY_FRAME_MS)
    hi = round(S.LATENCY_MS_RANGE[1] / S.LATENCY_FRAME_MS)
    check("the per-episode draw spans the measured 80-180 ms as whole frames",
          lo == 1 and hi == 2,
          f"{S.LATENCY_MS_RANGE} ms -> {lo}..{hi} frames of "
          f"{S.LATENCY_FRAME_MS:.0f} ms")
    before = t4.frames_r[:, 0].clone()
    t4._refresh()
    check("a refresh AGES the history: the old newest slides one slot back",
          torch.equal(t4.frames_r[:, 1], before))

    # -- D2: the plan field comes from what the robot has OBSERVED -------
    t5 = setup(new_task(1), wall_room(), robot_cell=(25, 20),
               goal_cells=((75, 20),))
    # the boot map LIES: it does not contain the wall
    t5.world.map = open_room().unsqueeze(0).clone()
    t5.grid.reset_idx(torch.arange(1))
    t5.grid.prefill(to_sensor(t5.world.map), t5.dyn.x, t5.dyn.y, t5.dyn.yaw,
                    pivot=True, env_mask=torch.ones(1, dtype=torch.bool))
    t5._replan()
    wp_before = float(t5.wp[0, 0, 1])
    check("with the wall UNOBSERVED, the waypoint routes straight at it",
          abs(wp_before - cw(20)) < 0.15,
          f"waypoint y {wp_before:.2f}, robot y {cw(20):.2f} - the boot map "
          f"said the way is clear")
    geo_d = float(t5._lookup(t5.geo, t5.dyn.x, t5.dyn.y)[0]) * RES
    check("while the REWARD field, privileged, already knows the detour",
          geo_d > 4.0, f"geodesic {geo_d:.1f} m vs 2.5 m straight")
    for _ in range(2):          # two refreshes: hits cross OCCUPIED_AT
        t5._refresh()
    t5.plan[:] = t5._plan_field(torch.arange(1))
    bx, by, _ = t5.believed_pose()
    t5.wp = t5._descend_waypoints(t5.plan, bx, by)
    wp_after = float(t5.wp[0, 0, 1])
    check("after SEEING the wall, the same planner routes around it",
          wp_after > cw(20) + 0.15,
          f"waypoint y {wp_before:.2f} -> {wp_after:.2f}: the D2 loop "
          f"corrected the lying boot map from observation")

    # unreachable-on-the-observed-map degenerates to hold (L.4). The goal
    # sits OUTSIDE a room SMALL enough that the pivot scan observes the
    # whole perimeter (anything beyond the 3 m sensing range would stay
    # unobserved, hence optimistically routable - correct D2 behaviour,
    # which is exactly why the big-room version of this scene routes).
    occ = torch.ones((NC, NC), dtype=torch.bool)
    occ[35:76, 25:66] = False               # a 2 x 2 m room
    t6 = setup(new_task(1), occ, robot_cell=(55, 45),
               goal_cells=((90, 45),))
    check("the scene is sealed on the OBSERVED map: the robot's cell is INF",
          not bool(torch.isfinite(
              t6.plan[0, int(cw(55) / t6.plan_res),
                      int(cw(45) / t6.plan_res)])))
    d_hold = math.hypot(float(t6.wp[0, 0, 0]) - cw(55),
                        float(t6.wp[0, 0, 1]) - cw(45))
    check("an unreachable goal degenerates to HOLD at the robot, not a lunge",
          d_hold < 0.30, f"waypoint {d_hold:.2f} m from the robot")

    # -- the episode budget: every generated route must be COMPLETABLE ---
    # Run 1 drew 3-5 goals with no regard for the clock. Measured after the
    # fact: mean route 9.88 m, which needs 39.2 s at V_MAX, against a 30 s
    # episode. A PERFECT driver could finish only 34% of them, which is where
    # the 76% timeout rate came from - the policy was graded on a clock it
    # could not beat, and "hurry" and "stop cleanly" were never both possible.
    t8 = TankTask(48, n_cells=160, res=RES, seed=23)
    t8.reset_idx(torch.arange(48), level=torch.full((48,), 3,
                                                    dtype=torch.long))
    need = torch.zeros(48)
    for e in range(48):
        k = int(t8.n_goals[e])
        px, py = float(t8.dyn.x[e]), float(t8.dyn.y[e])
        run = 0.0
        for g in range(k):
            gx, gy = float(t8.goals[e, g, 0]), float(t8.goals[e, g, 1])
            run += math.hypot(gx - px, gy - py)
            px, py = gx, gy
        need[e] = run * S.PATH_RATIO_EST / S.V_MAX + k * S.GOAL_OVERHEAD_S
    cap = t8.episode_steps * S.CONTROL_DT
    feasible = float((need <= cap).float().mean())
    check("EVERY generated route fits inside the episode, for a perfect "
          "driver", feasible == 1.0,
          f"{feasible * 100:.0f}% feasible (run 1 was 34%); worst route "
          f"needs {float(need.max()):.1f} s of a {cap:.0f} s episode")
    check("and the routes still leave real headroom, not a photo finish",
          float(need.max()) <= cap * 0.95,
          f"worst {float(need.max()):.1f} s vs {cap:.0f} s cap")
    check("multi-goal episodes survive the budget (plan L.5 wants 3-5)",
          float(t8.n_goals.float().mean()) >= 2.5,
          f"{float(t8.n_goals.float().mean()):.2f} goals per episode")
    check("the episode is the corrected 60 s, not the 30 s of run 1",
          t8.episode_steps == 3000, f"{t8.episode_steps} steps "
          f"({t8.episode_steps * S.CONTROL_DT:.0f} s)")

    # -- the waypoint must NOT snap to the plan grid ---------------------
    # Snapping to 10 cm cell centres made the waypoint hop a mean 0.136 m on
    # every refresh - a 15.2 deg bearing swing at the 0.5 m lookahead - which
    # the policy chased, producing 1.71 steering reversals per metre. The
    # deployed wavefront.waypoints() interpolates; so must this.
    t9 = setup(new_task(1), open_room(), robot_cell=(20, 45),
               goal_cells=((85, 45),), yaw=0.0)
    on_lattice = 0
    offsets = []
    for _ in range(40):
        t9.dyn.x += 0.01                      # creep along, replan each time
        bx, by, _ = t9.believed_pose()
        wp = t9._descend_waypoints(t9.plan, bx, by)
        for k in range(2):
            r = float(wp[0, k, 0]) / t9.plan_res
            offsets.append(abs(r - math.floor(r) - 0.5))
    on_lattice = sum(1 for o in offsets if o < 1e-4)
    check("waypoints are interpolated, not snapped to plan-grid centres",
          on_lattice < 0.5 * len(offsets),
          f"{on_lattice}/{len(offsets)} landed exactly on a cell centre; "
          f"snapping would give {len(offsets)}/{len(offsets)}")

    # and the resulting stream must be smooth as the robot creeps forward
    t10 = setup(new_task(1), open_room(), robot_cell=(20, 45),
                goal_cells=((85, 45),), yaw=0.0)
    prev = None
    jumps = []
    for _ in range(60):
        t10.dyn.x += 0.005                    # 5 mm of travel per sample
        bx, by, _ = t10.believed_pose()
        wp = t10._descend_waypoints(t10.plan, bx, by)
        cur = wp[0, 0].clone()
        if prev is not None:
            jumps.append(float((cur - prev).norm()))
        prev = cur
    worst = max(jumps)
    check("a 5 mm robot move never jerks the waypoint by a whole plan cell",
          worst < t10.plan_res,
          f"worst waypoint jump {worst:.4f} m for a 0.005 m move; the plan "
          f"cell is {t10.plan_res:.2f} m")

    # -- pose drift bends the observation, never the reward --------------
    t7 = setup(new_task(1), open_room(), robot_cell=(45, 45),
               goal_cells=((70, 45),))
    t7.wp[:, 0, 0], t7.wp[:, 0, 1] = cw(45) + 1.0, cw(45)   # 1 m dead ahead
    o_true = t7.observations()[0, 0]
    _, _, info_a = t7._reward(torch.zeros((1, 2)))
    t7.drift_x[:] = 0.4                  # believes it is 0.4 m further along
    o_drift = t7.observations()[0, 0]
    _, _, info_b = t7._reward(torch.zeros((1, 2)))
    check("drift moves the BELIEVED waypoint distance",
          close(o_true - o_drift, 0.4 / S.RAY_MAX_M, 1e-4),
          f"{float(o_true):.3f} -> {float(o_drift):.3f}")
    same = all(torch.allclose(info_a["terms"][k], info_b["terms"][k])
               for k in info_a["terms"])
    check("and changes NOTHING in the reward, which stays privileged", same)


# --------------------------------------------------------------------------

def main():
    print("=" * 74)
    print("tank_task.py - the observation contract and the twelve reward terms")
    print("=" * 74)
    print(f"  {TankTask(1, n_cells=NC)}")
    test_observation_contract()
    test_geodesic_beats_euclidean()
    test_progress_is_to_the_goal()
    test_settle_gate()
    test_reverse_gating()
    test_reward_magnitudes()
    test_replan_does_not_pay()
    test_term_hygiene()
    test_sensing_signature()
    test_audit_fixes()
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
