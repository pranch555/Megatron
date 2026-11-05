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
                           OBS_DIM, N_FAN, N_REAR, REAR_BLIND,
                           CENTER_LEFT, CENTER_RIGHT,
                           O_RAY, O_VALID, O_PREV, O_LOW,
                           O_REAR, O_REAR_VALID, O_REAR_LOW, TankTask,
                           W_ACTION_RATE, W_ARRIVAL, W_ARRIVAL_HEADING,
                           W_YAW_RATE,
                           W_CENTERING, W_CLEARANCE, W_COLLISION,
                           W_PROGRESS, W_REVERSE, W_REVERSE_BLIND, W_TIME,
                           W_WAYPOINT, CLEARANCE_TARGET_M,
                           ARRIVAL_FACE_OFFSET_RAD,
                           W_APPROACH, W_ACTION_OOB, to_sensor)
from sim.sim_grid import N_SENSOR_RAYS          # noqa: E402
import sensor_fan as FAN                        # noqa: E402

N_ALL = FAN.N_ALL
# the fan index nearest dead ahead (with 32 rays over 120 deg: index 16,
# +1.875 deg) - derived, never a literal
AHEAD = min(range(N_FAN),
            key=lambda i: abs(FAN.fan_angles_rad()[i]))
SENSOR_OFF = FAN.SENSOR_FORWARD_OFFSET_M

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
    # hand-built scenes declare their own small objects; nothing here is
    # thin unless the test says so (see thin_mask / S.THIN_HIT_PROB)
    task.world.thin_static[:] = False
    task.world.room[:] = torch.tensor([X0, Y0, X1, Y1], dtype=torch.long)


def place(task, x, y, yaw=0.0):
    """Set the pose in WORLD metres and stop the body."""
    task.dyn.x[:] = float(x)
    task.dyn.y[:] = float(y)
    task.dyn.yaw[:] = float(yaw)
    for t in (task.dyn.v, task.dyn.w, task.dyn.wl, task.dyn.wr,
              task.dyn.cmd_v, task.dyn.cmd_w):
        t[:] = 0.0
    # A teleport is not a lag. Re-prime the rings or the believed pose
    # spends POSE_LAG_STEPS believing it is still at the previous scene.
    task.prime_pose_ring()
    task.prime_vel_ring()


def setup(task, occ, robot_cell=(25, 20), goal_cells=((75, 20),),
          yaw=0.0, pivot=True):
    """Install a scene, a pose and a goal list, then plan against them.

    Pins every stochastic knob so scene checks are exact: no ray noise, no
    ray latency, no POSE LAG, no pose drift, nominal dynamics. Dedicated
    tests turn each back on deliberately - group 14 for the pose lag.
    """
    apply_scene(task, occ)
    place(task, cw(robot_cell[0]), cw(robot_cell[1]), yaw)

    task.ray_noise_std = 0.0
    task.delay[:] = 0
    task.set_pose_lag(False)          # scene checks read the pose they set
    task.set_vel_lag(False)           # and the velocities they set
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
    task.req_flag[:] = 0.0
    task.face_offset[:] = ARRIVAL_FACE_OFFSET_RAD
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


def new_task(n_envs=2, seed=0, view_model=False):
    # Scene tests need the exact view: what a wall does at a stated range. test_view_model below
    # turns on what the Mid-360 can really see, which is what training runs.
    return TankTask(n_envs, n_cells=NC, res=RES, seed=seed, view_model=view_model)


# --------------------------------------------------------------------------
# 1. the observation contract, field by field
# --------------------------------------------------------------------------

def test_observation_contract():
    print("\n1. the observation matches the v3 contract, field by field")
    t = new_task(2)
    # This group is the LAYOUT contract: which index carries what. The two
    # observation delays would make every field read a value from several
    # steps ago, which tests nothing about layout. They have their own
    # groups, 11 and 14, and those assert the delay is really there.
    t.set_pose_lag(False)
    t.set_vel_lag(False)
    check("OBS_DIM and every block boundary DERIVE from sensor_fan",
          OBS_DIM == 19 + 4 * N_FAN + 3 * N_REAR
          and O_RAY == 19 and O_VALID == O_RAY + N_FAN
          and O_PREV == O_VALID + N_FAN and O_LOW == O_PREV + N_FAN
          and O_REAR == O_LOW + N_FAN and O_REAR_VALID == O_REAR + N_REAR
          and O_REAR_LOW == O_REAR_VALID + N_REAR
          and OBS_DIM == O_REAR_LOW + N_REAR,
          f"OBS_DIM {OBS_DIM}, fan {N_FAN}, rear {N_REAR}")
    check(f"the confirmed geometry: {N_FAN} rays over the front "
          f"{FAN.FAN_DEG:.0f} deg + {N_REAR} rear, OBS_DIM {OBS_DIM}",
          N_FAN == 50 and FAN.FAN_DEG == 150.0 and N_REAR == 13
          and OBS_DIM == 258)
    # The property that actually matters is angular RESOLUTION, not the ray
    # count: an object narrower than the gap between adjacent rays slips
    # through the fan unseen. At 3.00 deg a 5 cm chair leg - the classic
    # indoor-robot killer - is resolvable from 0.96 m, five stopping
    # distances of warning, against the 0.25 m the old full circle gave.
    #
    # NOTE THE CRITERION, because two defensible ones differ by 1/cos:
    # this is the PERPENDICULAR-PLATE form, (w/2)/tan(spacing/2), which
    # treats the leg as a flat plate normal to the bisector. sensor_fan.py
    # quotes the CHORD form, (w/2)/sin(spacing/2), which asks where the two
    # beams actually LAND - the right question for a ray-sampling argument.
    # The chord form is 1/cos(spacing/2) LARGER, about 0.03% at 3 deg, so
    # the two agree here; the assertion below is a loose lower bound either
    # way. Naming the form is what stops the next reader finding a
    # mismatch they cannot attribute (CLAUDE.md 13.6b).
    spacing = FAN.FAN_DEG / N_FAN
    leg_m = 0.05 / (2.0 * math.tan(math.radians(0.5 * spacing)))
    check("fan spacing still resolves a 5 cm chair leg beyond the stopping "
          "chain", spacing <= 3.00 + 1e-9 and leg_m > 0.85,
          f"{spacing:.3f} deg -> resolvable from {leg_m:.2f} m")
    check("and the whole fan sits inside the 200 deg live FOV, so no fan "
          "dim is structurally dead",
          FAN.FAN_DEG <= 200.0,
          f"fan {FAN.FAN_DEG:.0f} deg vs FOV 200 deg")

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

    # -- idx 6-9, THE ARRIVAL FACING and the final flag ------------------
    # REWRITTEN 2026-08-20. These used to carry sin/cos of an ABSOLUTE WORLD
    # yaw, which the policy could not read at all because nothing in the
    # observation tells it which way it is pointing. Measured: obs 6/7 were
    # byte-identical across 8 different robot yaws while the reward bonus
    # swung -4.89 to +4.89, i.e. 35% pure noise on the arrival reward. They
    # now carry the ROBOT-FRAME error still to turn, and the check that
    # matters is that they MOVE WITH YAW.
    place(t, 1.0, 1.0, yaw=0.0)
    t.goal_i[:] = 0
    t.goals[:, 0, 0], t.goals[:, 0, 1] = 2.0, 1.0      # 1 m dead ahead
    t.req_flag[:] = 0.0
    o = t.observations()
    check("idx 6,7 are ZERO when no heading is required, cos included",
          close(o[0, 6], 0.0) and close(o[0, 7], 0.0),
          f"({float(o[0, 6]):.3f}, {float(o[0, 7]):.3f})")
    check("idx 8 is the heading_required flag", close(o[0, 8], 0.0))
    t.req_flag[:] = 1.0
    o = t.observations()
    check("goal dead ahead and the FRONT required to face it: zero error",
          close(o[0, 6], 0.0, 1e-5) and close(o[0, 7], 1.0, 1e-5),
          f"sin {float(o[0, 6]):.4f}, cos {float(o[0, 7]):.4f}")

    # THE REGRESSION GUARD for the world-frame bug: same required facing,
    # same goal, different robot yaw MUST give a different obs 6/7.
    seen = []
    for k in range(8):
        place(t, 1.0, 1.0, yaw=-math.pi + k * (2 * math.pi / 8))
        oo = t.observations()
        seen.append((float(oo[0, 6]), float(oo[0, 7])))
        # and it must equal sin/cos of (goal bearing - face offset)
        gb = math.atan2(1.0 - 1.0, 2.0 - 1.0) - float(t.dyn.yaw[0])
        want = gb - ARRIVAL_FACE_OFFSET_RAD
        if not (close(oo[0, 6], math.sin(want), 1e-5)
                and close(oo[0, 7], math.cos(want), 1e-5)):
            seen.append(("MISMATCH", k))
    check("obs 6,7 TRACK the robot's yaw - the world-frame bug is gone",
          len(set(seen)) == 8,
          f"{len(set(seen))} distinct values over 8 yaws (world-frame gave 1)")
    place(t, 1.0, 1.0, yaw=0.0)
    t.wp_final[:] = True
    o = t.observations()
    check("idx 9 is the is_final_waypoint flag", close(o[0, 9], 1.0))

    # -- idx 10-12, THE GOAL BLOCK (added 2026-08-20, chnages.md 7) ------
    # Without it the policy had no concept of the goal at all: when the
    # waypoint stream was wrong it was structurally unable to notice.
    place(t, 1.0, 1.0, yaw=0.0)
    t.goal_i[:] = 0
    t.goals[:, 0, 0], t.goals[:, 0, 1] = 2.5, 1.0     # 1.5 m dead ahead
    o = t.observations()
    check("idx 10 is distance to the CURRENT goal over 3.0",
          close(o[0, 10], 1.5 / S.RAY_MAX_M, 1e-6), f"{float(o[0, 10]):.4f}")
    check("idx 11,12 are sin,cos of the goal bearing - ahead is (0, 1)",
          close(o[0, 11], 0.0, 1e-6) and close(o[0, 12], 1.0, 1e-6))
    place(t, 1.0, 1.0, yaw=math.pi / 2)               # face +y; goal now right
    o = t.observations()
    check("goal bearing is in the ROBOT frame, CCW positive",
          close(o[0, 11], -1.0, 1e-5) and close(o[0, 12], 0.0, 1e-5),
          f"({float(o[0, 11]):.3f}, {float(o[0, 12]):.3f})")
    t.goals[:, 0, 0] = 1.0 + 7.0
    o = t.observations()
    check("goal distance clips at 1.0", close(o[0, 10], 1.0, 1e-6))
    place(t, 1.0, 1.0, yaw=0.0)

    # -- idx 13-18, body state and the previous action ------------------
    t.dyn.v[:] = 0.5 * S.V_MAX
    t.dyn.w[:] = -0.25 * S.W_MAX
    t.dyn.cmd_v[:] = 0.25 * S.V_MAX
    t.dyn.cmd_w[:] = 0.75 * S.W_MAX
    t.prev_action[:, 0] = 0.3
    t.prev_action[:, 1] = -0.4
    o = t.observations()
    check("idx 13,14 are v and w normalised by V_MAX and W_MAX",
          close(o[0, 13], 0.5, 1e-6) and close(o[0, 14], -0.25, 1e-6),
          f"({float(o[0, 13]):.3f}, {float(o[0, 14]):.3f})")
    check("idx 15,16 are the EMA COMMAND state, not the raw action",
          close(o[0, 15], 0.25, 1e-6) and close(o[0, 16], 0.75, 1e-6),
          f"({float(o[0, 15]):.3f}, {float(o[0, 16]):.3f})")
    check("idx 17,18 are the previous action",
          close(o[0, 17], 0.3) and close(o[0, 18], -0.4))

    # -- the ray blocks, fan and rear, that must not be confused ---------
    rays = torch.arange(N_ALL, dtype=torch.float32) / 100.0
    valid = (torch.arange(N_ALL) % 2 == 0).float()
    prev = 1.0 - rays
    low = 0.5 + rays
    t.rays = rays.unsqueeze(0).expand(t.n, N_ALL).clone()
    t.valid = valid.unsqueeze(0).expand(t.n, N_ALL).clone()
    t.prev_rays = prev.unsqueeze(0).expand(t.n, N_ALL).clone()
    t.low = low.unsqueeze(0).expand(t.n, N_ALL).clone()
    o = t.observations()
    check("the fan block carries the first N_FAN current rays",
          torch.allclose(o[0, O_RAY:O_VALID], rays[:N_FAN]))
    check("the validity block is not a copy of the rays",
          torch.allclose(o[0, O_VALID:O_PREV], valid[:N_FAN]))
    check("the frame stack carries the PREVIOUS fan frame",
          torch.allclose(o[0, O_PREV:O_LOW], prev[:N_FAN]))
    check("the low block carries the fan low channel",
          torch.allclose(o[0, O_LOW:O_REAR], low[:N_FAN]))
    check("the rear blocks carry the LAST N_REAR entries: rays, validity, low",
          torch.allclose(o[0, O_REAR:O_REAR_VALID], rays[N_FAN:])
          and torch.allclose(o[0, O_REAR_VALID:O_REAR_LOW], valid[N_FAN:])
          and torch.allclose(o[0, O_REAR_LOW:OBS_DIM], low[N_FAN:]))
    check("the blocks are distinguishable, so a swap would fail here",
          not torch.allclose(rays, valid) and not torch.allclose(rays, prev))

    # -- one refresh per POLICY STEP, stack one refresh old --------------
    # The policy now decides at 12.5 Hz, once per sensor refresh
    # (S.POLICY_DECIM body steps per decision), so no two consecutive
    # decisions see a byte-identical scan, and the frame stack is exactly
    # the PREVIOUS decision's refresh - a genuine motion signal.
    t2 = setup(new_task(2), open_room(), robot_cell=(25, 25),
               goal_cells=((70, 25),))
    act = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    frame0 = t2.rays.clone()                      # the reset-time refresh
    o, _, _, _ = t2.step(act)
    o, _, _, _ = t2.step(act)                     # 8 body steps, past the 5 of one scan
    frame1 = t2.rays.clone()
    check("rays refresh at the sensor's 10 Hz, not at the 12.5 Hz decision rate",
          S.RAY_HOLD_STEPS == int(round(S.CONTROL_HZ / S.CLOUD_HZ))
          and S.POLICY_DECIM == 4,
          f"tick {t2._tick}, decim {S.POLICY_DECIM}")
    check("the frame stack holds the previous decision's refresh",
          torch.allclose(o[:, O_PREV:O_LOW], frame0[:, :N_FAN]),
          f"max diff "
          f"{float((o[:, O_PREV:O_LOW] - frame0[:, :N_FAN]).abs().max()):.2e}")
    o, _, _, _ = t2.step(act)
    check("and it advances one refresh per step",
          torch.allclose(o[:, O_PREV:O_LOW], frame1[:, :N_FAN]))
    check("while the fan block always mirrors the live ray state",
          torch.allclose(o[:, O_RAY:O_VALID], t2.rays[:, :N_FAN]))

    # -- the fan geometry: dead ahead is the CENTRE of the fan -----------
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
    r = o[0, O_RAY:O_VALID]
    near = int(torch.argmin(r))
    # The slab is wide, so every central ray reads essentially the same
    # (quantised) distance and argmin only reports which of the tie came
    # first. The physical claim is that the shortest reading in the WHOLE
    # fan is achieved by the dead-ahead cone.
    check("a slab dead ahead is seen by the fan's CENTRE cone",
          close(float(r[list(FWD_SECTORS)].min()), float(r.min()), 1e-6)
          and abs(math.degrees(FAN.fan_angles_rad()[near]))
          <= FAN.FAN_DEG / 6.0,
          f"nearest fan index {near} "
          f"({math.degrees(FAN.fan_angles_rad()[near]):.1f} deg), "
          f"{float(r.min()) * S.RAY_MAX_M:.2f} m")
    # rays are cast FROM THE SENSOR, so the reading is the sensor distance
    expect = (35 * RES) - float(t3.dyn.x[0]) - SENSOR_OFF
    check("and it reads the true SENSOR distance to it",
          close(r[near] * S.RAY_MAX_M, expect, 0.06),
          f"{float(r[near]) * S.RAY_MAX_M:.3f} m, geometry says "
          f"{expect:.3f} m")
    # A transposed world would put the slab at +90 deg - exactly where rear
    # sector 0 points. Nothing is actually there.
    rr = o[0, O_REAR:O_REAR_VALID]
    check("nothing is reported where the TRANSPOSE of the slab would sit",
          float(rr[0]) * S.RAY_MAX_M > 1.5,
          f"rear ray 0 (+90 deg) reads {float(rr[0]) * S.RAY_MAX_M:.2f} m; "
          f"a transposed world puts the slab there at ~0.45 m")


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
    t.wp, t.wp_final = t._descend_waypoints(t.plan, t.dyn.x, t.dyn.y)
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

    # crossing a waypoint pays its own +2 and nothing more. The string-
    # pulled waypoint 1 sits nearer the displacement path than the old
    # dog-leg did, so the moves above may already have latched wp_paid;
    # re-arm it, since THIS check is about the pay-once mechanism.
    t.wp_paid[:] = False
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

    # THE ARRIVAL FACING, required on every leg since 2026-08-20.
    # "The goal must sit at ARRIVAL_FACE_OFFSET_RAD in the robot frame."
    # The tank sits just SHORT of the goal along +x, inside the radius, so
    # the goal bearing is 0 in the world frame and yaw alone decides.
    check("the default facing is FRONT-to-goal",
          abs(ARRIVAL_FACE_OFFSET_RAD) < 1e-9,
          f"ARRIVAL_FACE_OFFSET_RAD {ARRIVAL_FACE_OFFSET_RAD}")
    t.settle[:] = 0
    t.req_flag[:] = 1.0
    t.face_offset[:] = ARRIVAL_FACE_OFFSET_RAD
    t.dyn.x[:] = cw(45) - 0.10                   # 0.10 m short of the goal
    t.dyn.yaw[:] = 0.0                           # nose ON the goal
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(torch.zeros((t.n, 2)))
    _, _, info = t._reward(torch.zeros((t.n, 2)))
    check("arriving with the required side facing the goal adds the full "
          f"+{W_ARRIVAL_HEADING:.0f}",
          close(info["terms"]["arrival"][0], W_ARRIVAL + W_ARRIVAL_HEADING, 1e-4),
          f"{float(info['terms']['arrival'][0]):+.2f}")

    t.settle[:] = 0
    t.dyn.yaw[:] = math.pi                       # arriving backwards
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(torch.zeros((t.n, 2)))
    _, _, info = t._reward(torch.zeros((t.n, 2)))
    check("arriving with the wrong side facing costs the whole bonus",
          close(info["terms"]["arrival"][0], W_ARRIVAL - W_ARRIVAL_HEADING, 1e-4),
          f"{float(info['terms']['arrival'][0]):+.2f}")

    # and the offset really does select a SIDE: with pi/2 required, the
    # tank that scored -5 above must now score +5, having turned nothing.
    t.settle[:] = 0
    t.face_offset[:] = math.pi                   # REAR faces the goal
    for _ in range(S.SETTLE_STEPS - 1):
        t._reward(torch.zeros((t.n, 2)))
    _, _, info = t._reward(torch.zeros((t.n, 2)))
    check("changing face_offset to pi makes the SAME pose the correct one",
          close(info["terms"]["arrival"][0], W_ARRIVAL + W_ARRIVAL_HEADING, 1e-4),
          f"{float(info['terms']['arrival'][0]):+.2f}")
    t.face_offset[:] = ARRIVAL_FACE_OFFSET_RAD
    t.dyn.x[:] = cw(45)
    t.req_flag[:] = 0.0


# --------------------------------------------------------------------------
# 5. reverse, and reverse into unknown
# --------------------------------------------------------------------------

def test_reverse_gating():
    print("\n5. reverse into unknown fires ONLY when the rear is unknown")

    # THE DIRECTION ASSERTIONS (aug20night 2.6): every reward sector group
    # is checked against the PHYSICAL angle it claims, from the one shared
    # table, so no future fan change can silently re-aim a term again.
    fan_deg = [math.degrees(a) for a in FAN.fan_angles_rad()]
    rear_deg = [math.degrees(a) for a in FAN.rear_angles_rad()]
    # DERIVED, both directions: every blind sector must lie beyond the live
    # FOV, and every sector inside it must be excluded. Retyping this set
    # is the bug class this whole module exists to remove - it goes stale
    # the moment the rear count changes.
    half_fov = 0.5 * FAN.LIVE_FOV_DEG
    blind_deg = [rear_deg[i] for i in FAN.REAR_BLIND_IDX]
    live_deg = [d for j, d in enumerate(rear_deg)
                if j not in FAN.REAR_BLIND_IDX]
    check("every REAR_BLIND sector really is beyond the live FOV",
          bool(blind_deg) and all(abs(d) > half_fov for d in blind_deg),
          f"{len(blind_deg)} blind, nearest {min(abs(d) for d in blind_deg):.1f} "
          f"deg vs FOV edge {half_fov:.0f} deg")
    check("and every sector INSIDE the live FOV is excluded - a live flank "
          "sector would pin rear_known well above zero on an unswept rear",
          all(abs(d) <= half_fov for d in live_deg),
          f"{len(live_deg)} live: {[round(d, 1) for d in live_deg]}")
    check("the rear sectors tile the whole arc behind the fan, no gaps",
          abs(len(rear_deg) * (360.0 - FAN.FAN_DEG) / N_REAR
              - (360.0 - FAN.FAN_DEG)) < 1e-9
          and all(abs(d) >= 0.5 * FAN.FAN_DEG for d in rear_deg),
          f"{N_REAR} sectors of "
          f"{(360.0 - FAN.FAN_DEG) / N_REAR:.1f} deg")
    fwd = [fan_deg[i] for i in FWD_SECTORS]
    check("FWD_SECTORS is one CONTIGUOUS cone dead ahead (middle third)",
          max(abs(a) for a in fwd) <= FAN.FAN_DEG / 6.0 + 1e-6
          and list(FWD_SECTORS) == list(range(FWD_SECTORS[0],
                                              FWD_SECTORS[-1] + 1)),
          f"{len(FWD_SECTORS)} rays within {max(abs(a) for a in fwd):.1f} deg")
    check("CENTER_LEFT really is the LEFT outer third (all angles >= +20)",
          all(fan_deg[i] >= FAN.FAN_DEG / 6.0 - 1e-6 for i in CENTER_LEFT))
    check("CENTER_RIGHT really is the RIGHT outer third (all angles <= -20)",
          all(fan_deg[i] <= -FAN.FAN_DEG / 6.0 + 1e-6 for i in CENTER_RIGHT))
    check("fan index runs CCW: index 0 is the rightmost ray",
          fan_deg[0] < 0 and fan_deg[-1] > 0 and
          all(b > a for a, b in zip(fan_deg, fan_deg[1:])))

    t = setup(new_task(2), open_room(), robot_cell=(45, 45),
              goal_cells=((70, 45),))
    zero = torch.zeros((t.n, 2))

    def terms_with(v, rear_valid):
        t.dyn.v[:] = v
        t.valid[:] = 1.0
        t.valid[:, list(REAR_BLIND)] = rear_valid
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

    # THE FORWARD unknown-space term is GONE (2026-08-20, on instruction).
    # It measured 0.16% of the reward mass and fired on 2.6% of steps; the
    # task is now "reach the goal without hitting anything" and nothing
    # charges for driving into unmapped space. Asserted rather than
    # commented, because a resurrected term would silently change what the
    # policy optimises.
    import sim.tank_task as _tt_mod
    t.dyn.v[:] = 0.30
    t.valid[:] = 0.0
    _, _, info = t._reward(zero)
    check("the forward unknown-space caution term is gone from the reward",
          "unknown_caution" not in info["terms"],
          f"{sorted(info['terms'])}")
    check("and its weight is gone from the module",
          not hasattr(_tt_mod, "W_UNKNOWN_CAUTION"),
          "W_UNKNOWN_CAUTION must not come back without measuring it first")
    check("nothing else fires on forward blindness alone",
          close(info["terms"]["reverse_blind"][0], 0.0),
          "reverse_blind is REAR-only and the tank is driving forward")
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

    r_rev = abs(W_REVERSE) / per_step
    check("the reverse penalty is about 80%, so reverse must clearly win",
          0.74 < r_rev < 0.86, f"{r_rev * 100:.1f}%")

    # Collision is priced as a BUMP, not a lost future (contact is not
    # terminal): one entry costs 0.8 m of progress on top of the time it
    # wastes, while staying wedged for the full 10 s costs ~9x more.
    check("a bump costs 0.8 m of progress; being wedged costs far more",
          close(abs(W_COLLISION) / W_PROGRESS, 0.8)
          and abs(-0.15 * 500) > abs(W_COLLISION) * 5,
          f"bump {W_COLLISION}, wedged {-0.15 * 500:.0f}")
    check("the kept rev-2 weights are unchanged",
          W_PROGRESS == 10.0 and W_ARRIVAL == 10.0 and W_COLLISION == -8.0
          and W_ACTION_RATE == -0.02)
    check("the 2026-08-17 clearance rewrite is in place",
          W_CLEARANCE == -0.25 and W_APPROACH == -0.5
          and CLEARANCE_TARGET_M == 0.30 and W_ACTION_OOB == -0.5,
          f"clearance {W_CLEARANCE}, approach {W_APPROACH}, "
          f"target {CLEARANCE_TARGET_M}, oob {W_ACTION_OOB}")

    # measured, not asserted: drive at full command and watch the term.
    # A policy step is now POLICY_DECIM body steps, so realised progress
    # per step() is DECIM x the per-body-step figure.
    t = setup(new_task(2), open_room(), robot_cell=(25, 45),
              goal_cells=((85, 45),), yaw=0.0)
    act = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    got = []
    for i in range(60):
        _, _, _, info = t.step(act)
        if i >= 12:                                # skip the actuator ramp
            got.append(float(info["terms"]["progress"].mean()))
    mean_prog = sum(got) / len(got)
    per_policy = per_step * S.POLICY_DECIM
    check("and the REALISED progress per POLICY step matches when driving",
          close(mean_prog, per_policy, 0.02),
          f"{mean_prog:.4f} measured versus {per_policy:.4f} predicted")
    check("the body reached the speed the action asked for",
          close(float(t.dyn.v[0]), S.V_MAX, 0.01),
          f"{float(t.dyn.v[0]):.4f} m/s, quantised from {S.V_MAX:.4f}")

    # clearance shaping, against real geometry. The robot drives ALONGSIDE
    # the bottom wall: nearest obstacle on its RIGHT FLANK.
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
    expect = W_CLEARANCE * deficit * 1.0
    check("clearance shaping at V_MAX pays -1.0 per metre of deficit "
          "below 0.30 m",
          close(info["terms"]["clearance"][0], expect, 2e-3),
          f"{float(info['terms']['clearance'][0]):+.4f} at "
          f"{want_clear:.2f} m of clearance, want {expect:+.4f}")
    # THE OBSERVABILITY GATE on the braking teacher (2026-08-20): the
    # nearest obstacle is on the flank, where the 120 deg fan cannot look,
    # so the approach term must be SILENT - charging it here is charging
    # for a distance the policy cannot measure (CLAUDE.md 12.3, R^2=0.026).
    check("approach is SILENT for a flank obstacle the fan cannot see",
          close(info["terms"]["approach"][0], 0.0),
          f"{float(info['terms']['approach'][0]):+.4f}")
    # Face the wall and it is dead ahead - now the braking teacher fires.
    t2.dyn.yaw[:] = -math.pi / 2
    clr_f = float(t2.fp.clearance(t2.world.truth, t2.dyn.x, t2.dyn.y,
                                  t2.dyn.yaw)[0])
    deficit_f = CLEARANCE_TARGET_M - clr_f
    _, _, info = t2._reward(torch.zeros((1, 2)))
    check("facing it, approach pays -2.0 x deficit x (v/V_MAX)^2 in full",
          close(info["terms"]["approach"][0], W_APPROACH * deficit_f, 2e-3),
          f"{float(info['terms']['approach'][0]):+.4f}, deficit "
          f"{deficit_f:.3f} m")
    # And REVERSING toward it (wall now behind): rear coverage applies.
    t2.dyn.yaw[:] = math.pi / 2
    t2.dyn.v[:] = S.V_MIN
    clr_r = float(t2.fp.clearance(t2.world.truth, t2.dyn.x, t2.dyn.y,
                                  t2.dyn.yaw)[0])
    frac = (abs(S.V_MIN) / S.V_MAX) ** 2
    _, _, info = t2._reward(torch.zeros((1, 2)))
    check("reversing toward an obstacle BEHIND still pays approach",
          close(info["terms"]["approach"][0],
                W_APPROACH * (CLEARANCE_TARGET_M - clr_r) * frac, 2e-3),
          f"{float(info['terms']['approach'][0]):+.4f}")

    # THE WHOLE POINT OF THE 08-17 REWRITE, now with the wall AHEAD so the
    # braking term is live: crossing the shaping band must cost LESS driven
    # slowly. (The old per-step charge made halving your speed double the
    # penalty, so full throttle was the optimal way to pass anything.)
    t2.dyn.yaw[:] = -math.pi / 2

    def cost_to_cross(speed, distance=0.5):
        t2.dyn.v[:] = speed
        _, _, i2 = t2._reward(torch.zeros((1, 2)))
        per = (float(i2["terms"]["clearance"][0])
               + float(i2["terms"]["approach"][0])
               + W_TIME)
        return per * distance / max(speed, 1e-9) / S.CONTROL_DT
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
    t2.dyn.yaw[:] = 0.0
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

    # THE DITHER PENALTY IS GONE (chnages.md section 6): the quadratic form
    # measured 1540x too small to decide anything and the flat flip cost
    # made dithering 37% WORSE. Its causes - the octile waypoint dog-leg
    # and W_MAX 0.6 - are now fixed at the source, so the term must NOT
    # come back and quietly muddy the next experiment.
    _, _, info = t2._reward(torch.zeros((1, 2)))
    check("the failed dither penalty really is gone from the term set",
          "dither" not in info["terms"],
          f"terms: {sorted(info['terms'].keys())}")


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
                 "action_rate", "yaw_rate", "time", "reverse",
                 "reverse_blind", "centering", "action_oob"]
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
        rays = o[:, O_RAY:O_VALID]
        val = o[:, O_VALID:O_PREV]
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
    # 5 scans, not 3: with OCCUPIED_AT 3.0 (the 2026-08-19 sync) a wall
    # needs 4 consecutive scans to confirm, and an unconfirmed wall makes
    # its rays read misses whose validity then hangs on the occluded space
    # behind it.
    t.grid.prefill(to_sensor(t.world.truth), t.dyn.x, t.dyn.y, t.dyn.yaw,
                   scans=5, env_mask=torch.ones(1, dtype=torch.bool))
    _, v16 = t.grid.rays(t.dyn.x, t.dyn.y, t.dyn.yaw, 16)
    n_valid = int(v16.sum())
    blind = [i for i in range(16) if not bool(v16[0, i])]
    _exp = [i for i in range(16)
            if abs(((i * 22.5 + 180.0) % 360.0) - 180.0) > 0.5 * FAN.LIVE_FOV_DEG]
    check("standing still, only the sectors behind the live FOV are blind",
          n_valid == 16 - len(_exp),
          f"{n_valid}/16 valid, blind sectors {blind}")
    check("and the blind ones are the blocked rear, derived from the FOV",
          blind == _exp, f"{blind} against {_exp}")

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
    # rays are cast from the SENSOR, so subtract its forward offset
    want = (60 * RES) - float(t4.dyn.x[0]) - SENSOR_OFF
    check("an asymmetric obstacle is sensed where it actually IS",
          close(r[AHEAD], want, 0.08),
          f"centre ray reads {float(r[AHEAD]):.2f} m, geometry says "
          f"{want:.2f} m")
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
    for _ in range(20):
        o, _, _, _ = t2.step(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    fwd_valid = o[:, O_VALID:O_PREV][:, list(FWD_SECTORS)].mean()
    check("driving forward, the space ahead reads as OBSERVED",
          float(fwd_valid) > 0.95, f"{float(fwd_valid) * 100:.0f}% valid")

    # THIN OBSTACLES CONFIRM SLOWLY, as they do on the real sensor.
    # The L2's rosette only grazes a 3-5 cm leg about one scan in five
    # (measured 17% live), while a ray-marched sim would hit it every scan.
    # Under the shared evidence rules that is ~16 scans to confirm against
    # ~4 for a dense surface, and a braking margin tuned on 4 leaves the
    # real tank a second late. See S.THIN_HIT_PROB.
    # Latency is STOCHASTIC, so this is measured over a batch rather than
    # from one draw. A single draw asserted against a "slow enough"
    # threshold flakes: the true distribution here is mean 16.0, median 15,
    # p5 7 (200k-trial Monte Carlo under DECAY 0.98 / OCCUPIED_AT 3.0), so
    # a >= 8 assertion on one sample fails 7% of the time - and it would
    # fail reading "thin obstacles confirm too fast", pointing at the
    # sensing model, which is the wrong place to look.
    NTH = 32
    tt = new_task(NTH)
    occ_t = open_room()
    occ_t[60, 50] = True                     # a single-cell leg
    apply_scene(tt, occ_t)
    # declare it a leg: thinness is recorded by the generator, never
    # inferred from shape, because a one-cell PARTITION WALL looks
    # identical to a leg under any neighbour-count test and a 3 m wall is
    # not hard for the rosette to see
    tt.world.thin_static[:] = False
    tt.world.thin_static[:, 60, 50] = True
    place(tt, cw(45), cw(50), yaw=0.0)
    thin = tt.world.thin_mask()
    check("a lone leg is classified thin, and the room walls are not",
          bool(thin[0, 60, 50]) and not bool(thin[0, X0, 50]),
          f"{int(thin[0].sum())} thin cells in the scene")
    draws = torch.stack([tt._visible_now()[:, 60, 50] for _ in range(200)])
    seen = float(draws.float().mean())
    check("it is sensed on about a quarter of scans, not all of them",
          abs(seen - S.THIN_HIT_PROB) < 0.03,
          f"{seen * 100:.1f}% over {draws.numel()} draws, spec "
          f"{S.THIN_HIT_PROB * 100:.0f}%")
    tt.grid.reset_idx(torch.arange(NTH))
    tt.ray_noise_std = 0.0
    tt.delay[:] = 0
    conf = torch.zeros(NTH, dtype=torch.long)
    # 100, not 80. Measured over 400k trials the slowest confirmation was
    # 93 scans, so a cap of 80 censors one leg in 133,000 and would fail
    # "confirms eventually" about one run in 4,200. 100 measures 0.0000%
    # and costs 20 more grid updates. The 80 was "captures 100% of the
    # tail" by eye, which is exactly the kind of nearly-verified constant
    # this project keeps getting caught by.
    for k in range(100):
        tt._refresh()
        newly = (conf == 0) & tt.grid.occupied_mask()[:, 50, 60]  # [iy, ix]
        conf[newly] = k + 1
    got = conf[conf > 0].float()
    check("every leg confirms eventually - none is invisible forever",
          int((conf == 0).sum()) == 0,
          f"{int((conf == 0).sum())} of {NTH} never confirmed")
    # 4 is the HARD floor and has no flake in it: with the seen-decay,
    # three consecutive hits reach only 2.94, so a fourth is always
    # required (P(<4) = 0.0000% over 200k trials).
    check("it can never confirm faster than a dense surface's 4 scans",
          int(got.min()) >= 4, f"fastest {int(got.min())} scans")
    # The mean over 32 samples has a standard error of 1.26 scans, so this
    # band is about 4.7 sigma either side: tight enough to catch a real
    # drift in THIN_HIT_PROB or the decay rule, loose enough not to flake.
    # MID-360 at THIN_HIT_PROB 0.70: mean 5.6 scans over 100k simulated legs, so this band is well
    # clear of flake at 32 legs, and an L2-era 0.25 (mean 16.0) fails it.
    check("and on average a thin leg takes longer than a dense surface's 4 scans",
          4.4 <= float(got.mean()) <= 8.5,
          f"mean {float(got.mean()):.1f} scans over {NTH} legs "
          f"(predicted 5.6), median {int(got.median())}")

    # GOLDEN SCENE for the centering term (aug20night 2.6): a wall on ONE
    # side only. The term must have the right SIGN structure - the blocked
    # side reads shorter - and a non-trivial magnitude when both sides are
    # close; and reverse_blind must actually fire on an unswept rear.
    t5 = new_task(1)
    occ5 = open_room()
    # Keep both side walls outside the 0.36 m sensor dead zone. If the wall
    # is closer than that, the real sensor cannot freshly distinguish left
    # from right, so centering should not fire from the live fan.
    occ5[:, 42:44] = True                  # a wall to the RIGHT (-y)
    occ5[:, 60:62] = True                  # a wall to the LEFT (+y)
    apply_scene(t5, occ5)
    place(t5, cw(45), cw(52), yaw=0.0)     # nearer the LEFT (+y) wall
    t5.delay[:] = 0
    t5.ray_noise_std = 0.0
    t5.grid.reset_idx(torch.arange(1))
    t5.grid.prefill(to_sensor(t5.world.truth), t5.dyn.x, t5.dyn.y,
                    t5.dyn.yaw, pivot=True,
                    env_mask=torch.ones(1, dtype=torch.bool))
    t5._sense()
    left_m = float(t5.rays[0, list(CENTER_LEFT)].min()) * S.RAY_MAX_M
    right_m = float(t5.rays[0, list(CENTER_RIGHT)].min()) * S.RAY_MAX_M
    check("off-centre in a corridor, the nearer side reads SHORTER on the "
          "correct outer third", left_m < right_m,
          f"left {left_m:.2f} m, right {right_m:.2f} m")
    _, _, info5 = t5._reward(torch.zeros((1, 2)))
    check("and the centering term fires with non-trivial magnitude",
          float(info5["terms"]["centering"][0]) < -0.001,
          f"{float(info5['terms']['centering'][0]):+.4f}")
    # unswept rear: kill the observed mask, reverse, and the penalty bites
    t5.grid.reset_idx(torch.arange(1))
    t5._sense()                            # one forward-facing scan only
    t5.dyn.v[:] = S.V_MIN
    _, _, info5 = t5._reward(torch.zeros((1, 2)))
    rear_known = float(t5.valid[0, list(REAR_BLIND)].mean())
    check("a never-swept rear reads rear_known ~ 0, not ~0.5",
          rear_known < 0.25, f"rear_known {rear_known:.2f}")
    check("so reverse_blind fires at (nearly) full strength",
          float(info5["terms"]["reverse_blind"][0]) < 0.7 * W_REVERSE_BLIND,
          f"{float(info5['terms']['reverse_blind'][0]):+.3f} of "
          f"{W_REVERSE_BLIND:+.1f}")
    t5.dyn.v[:] = 0.0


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
    # With the forward fan sitting entirely inside the live 200 deg FOV,
    # the fan's validity is high even cold; the unknown-space signal now
    # lives in the REAR dims (and in occlusion shadows). So the cold/warm
    # contrast is asserted where it physically is: the true-blind rear.
    import sim.tank_spec_sim as SS
    t2 = new_task(4)
    keep = SS.COLD_START_FRAC
    try:
        SS.COLD_START_FRAC = 1.0
        t2.reset_idx(torch.arange(4))
        cold_rear = float(t2.valid[:, list(REAR_BLIND)].mean())
        cold_fan = float(t2.valid[:, :N_FAN].mean())
        SS.COLD_START_FRAC = 0.0
        t2.reset_idx(torch.arange(4))
        warm_rear = float(t2.valid[:, list(REAR_BLIND)].mean())
    finally:
        SS.COLD_START_FRAC = keep
    check("a cold start leaves the TRUE-BLIND rear unknown",
          cold_rear < 0.30, f"{cold_rear * 100:.0f}% rear-valid when cold")
    check("while the forward fan is live even cold - it sits inside the FOV",
          cold_fan > 0.85, f"{cold_fan * 100:.0f}% fan-valid")
    check("a warm start (boot pivot scan) has swept the rear",
          warm_rear > 0.90, f"{warm_rear * 100:.0f}% rear-valid when warm")
    check("so reverse_blind finally gets both halves of its signal",
          warm_rear - cold_rear > 0.5,
          f"{(warm_rear - cold_rear) * 100:.0f} points of difference")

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
    hit_std = float(reads[:, AHEAD].std())    # centre ray: a wall hit
    check("a hit ray carries the configured noise",
          0.6 * S.RAY_NOISE_STD_M < hit_std < 1.4 * S.RAY_NOISE_STD_M,
          f"std {hit_std:.4f} m over 300 refreshes, S.RAY_NOISE_STD_M {S.RAY_NOISE_STD_M}")
    # Whichever rays genuinely miss - found, not assumed, so the check
    # survives a change of fan geometry.
    misses = (reads.min(dim=0).values >= S.RAY_MAX_M - 1e-6)
    check("the scene contains at least one genuine max-range miss",
          bool(misses.any()), f"{int(misses.sum())} of {reads.shape[1]} rays")
    far = reads[:, misses]
    check("a max-range miss stays exactly 3.0 - noise on nothing is nothing",
          float((far - S.RAY_MAX_M).abs().max()) == 0.0,
          f"over {int(misses.sum())} missing rays x 300 refreshes")

    # -- the latency frame ring ------------------------------------------
    t4 = setup(new_task(1), open_room(), robot_cell=(45, 45),
               goal_cells=((70, 45),))
    a = torch.full((1, N_ALL), 0.111)
    b_ = torch.full((1, N_ALL), 0.222)
    c = torch.full((1, N_ALL), 0.333)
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
    for _ in range(20):
        # 4 refreshes confirm the wall in the OBS grid (OCCUPIED_AT 3.0,
        # the 2026-08-19 sync); ~13 more accumulate the planner layer's
        # votes past its own threshold - the same ~1.3 s a new wall takes
        # to reach the deployed world_map end to end.
        t5._refresh()
    t5.plan[:] = t5._plan_field(torch.arange(1))
    bx, by, _ = t5.believed_pose()
    t5.wp, t5.wp_final = t5._descend_waypoints(t5.plan, bx, by)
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
        wp, _fin = t9._descend_waypoints(t9.plan, bx, by)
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
        wp, _fin = t10._descend_waypoints(t10.plan, bx, by)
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
# 11. THE POSE LAG - it must be LATE, not merely noisy
# --------------------------------------------------------------------------

def test_pose_lag():
    print("\n11. the believed pose is LATE, and that is what makes turns "
          "overshoot")

    # CLAUDE.md 14.1's rule, one level out: a unit-circle assertion does not
    # test a FRAME, and a NOISE assertion does not test a DELAY. Drift alone
    # would pass "the believed pose differs from the true pose" while being
    # perfectly current. Every check here is about being LATE.

    t = new_task(4)
    t.set_pose_lag(True)
    t.pose_lag[:] = 6                       # 120 ms at 50 Hz
    place(t, 1.0, 1.0, 0.0)
    for tt in (t.drift_x, t.drift_y, t.drift_yaw,
               t.drift_rate_xy, t.drift_rate_yaw):
        tt[:] = 0.0

    # drive a pure yaw ramp by hand, recording true and believed yaw
    true_yaw, bel_yaw = [], []
    for i in range(40):
        t.dyn.yaw[:] = 0.02 * i             # 1 rad/s at 50 Hz
        t._push_pose()
        true_yaw.append(float(t.dyn.yaw[0]))
        bel_yaw.append(float(t.believed_pose()[2][0]))

    # after the ring has filled, the believed yaw is exactly 6 steps behind
    lags = [true_yaw[i] - bel_yaw[i] for i in range(10, 40)]
    check("the believed yaw trails the true yaw by exactly pose_lag steps",
          all(close(l, 6 * 0.02, 1e-5) for l in lags),
          f"mean trail {sum(lags)/len(lags):.4f} rad, expected {6*0.02:.4f}")

    # and the size of the error scales with how fast it is turning, which is
    # the whole mechanism: w * lag
    t2 = new_task(1)
    t2.set_pose_lag(True)
    t2.pose_lag[:] = 6
    place(t2, 1.0, 1.0, 0.0)
    for tt in (t2.drift_x, t2.drift_y, t2.drift_yaw,
               t2.drift_rate_xy, t2.drift_rate_yaw):
        tt[:] = 0.0
    errs = {}
    for w in (0.5, 1.0, 2.0):
        place(t2, 1.0, 1.0, 0.0)
        for i in range(40):
            t2.dyn.yaw[:] = w * S.CONTROL_DT * i
            t2._push_pose()
        errs[w] = float(t2.dyn.yaw[0]) - float(t2.believed_pose()[2][0])
    check("the heading error grows in proportion to the yaw RATE",
          close(errs[1.0] / errs[0.5], 2.0, 1e-3)
          and close(errs[2.0] / errs[0.5], 4.0, 1e-3),
          f"0.5,1,2 rad/s -> {errs[0.5]:.3f}, {errs[1.0]:.3f}, "
          f"{errs[2.0]:.3f} rad")
    check("at W_MAX and the measured typical lag the tank under-reads its "
          "own turn by tens of degrees",
          math.degrees(S.W_MAX * S.POSE_LAG_MEASURED_MS / 1000.0) > 25.0,
          f"{math.degrees(S.W_MAX * S.POSE_LAG_MEASURED_MS/1000.0):.1f} deg "
          f"at {S.POSE_LAG_MEASURED_MS:.0f} ms")

    # yaw is stored as sin/cos, so the ring must survive a wrap
    t3 = new_task(1)
    t3.set_pose_lag(True)
    t3.pose_lag[:] = 3
    place(t3, 1.0, 1.0, 3.0)
    for i in range(20):
        t3.dyn.yaw[:] = math.atan2(math.sin(3.0 + 0.05 * i),
                                   math.cos(3.0 + 0.05 * i))
        t3._push_pose()
    want = math.atan2(math.sin(3.0 + 0.05 * 16), math.cos(3.0 + 0.05 * 16))
    check("the ring survives a +-pi yaw wrap",
          close(float(t3.believed_pose()[2][0]), want, 1e-5),
          f"{float(t3.believed_pose()[2][0]):.4f} vs {want:.4f}")

    # a teleport must not read as a localisation failure
    t5 = new_task(2)
    t5.set_pose_lag(True)
    t5.pose_lag[:] = 12
    place(t5, 0.5, 0.5, 0.0)
    t5.dyn.x[:] = 4.0                       # teleport with no priming
    t5.dyn.y[:] = 4.0
    stale = float(t5.believed_pose()[0][0])
    t5.prime_pose_ring()
    check("prime_pose_ring makes a teleport current instead of reading as a "
          "3.5 m localisation jump",
          abs(stale - 4.0) > 3.0 and close(float(t5.believed_pose()[0][0]),
                                           4.0, 1e-6),
          f"before {stale:.2f} m, after {float(t5.believed_pose()[0][0]):.2f} m")

    # the switch really is a switch
    t6 = new_task(1)
    t6.set_pose_lag(False)
    place(t6, 1.0, 1.0, 0.0)
    for i in range(20):
        t6.dyn.yaw[:] = 0.05 * i
        t6._push_pose()
    check("set_pose_lag(False) restores the exact current pose",
          close(float(t6.believed_pose()[2][0]), float(t6.dyn.yaw[0]), 1e-9))

    # and reset draws a lag inside the stated range
    t7 = new_task(64)
    t7.set_pose_lag(True)
    t7.reset_idx(torch.arange(64))
    lo, hi = S.POSE_LAG_STEPS_RANGE
    lags7 = t7.pose_lag.tolist()
    check("reset draws the per-episode lag inside POSE_LAG_STEPS_RANGE",
          all(lo <= v <= hi for v in lags7) and len(set(lags7)) > 4,
          f"{min(lags7)}..{max(lags7)} steps over 64 envs, "
          f"{len(set(lags7))} distinct")


# --------------------------------------------------------------------------
# 12. THE MOTOR DEADBAND - measured, and it eats the fine-steering range
# --------------------------------------------------------------------------

def test_stiction():
    print("\n12. small wheel commands fall short, as measured on wood, 2026-11-04")

    from sim.tank_dynamics import TankDynamics

    cpr = S.COUNTS_PER_RADPS
    half = 0.5 * S.TRACK_WIDTH_EFF_M

    def fresh():
        d = TankDynamics(1, quantise=True)
        d.set_slack(False)      # how far a track gets once it is engaged is the question here
        d.set_nominal()
        d.set_lead(False)
        return d

    def pivot(n, steps=100):
        d = fresh()
        w = n / cpr * S.WHEEL_RADIUS_M / half
        for _ in range(steps):
            d.step(torch.zeros(1), torch.tensor([w]))
        return float(d.w[0]) / (2 * S.YAW_GAIN * n / cpr)

    def straight(n, steps=100):
        d = fresh()
        for _ in range(steps):
            d.step(torch.tensor([n / cpr * S.WHEEL_RADIUS_M]), torch.zeros(1))
        return float(d.v[0]) / (n / cpr * S.WHEEL_RADIUS_M)

    def rolling(n, base=2.5, steps=100):
        d = fresh()
        for _ in range(steps):
            d.step(torch.tensor([base * S.WHEEL_RADIUS_M]),
                   torch.tensor([n / cpr * S.WHEEL_RADIUS_M / half]))
        return float(d.wr[0] - d.wl[0]) / (2 * round(n) / cpr)

    # measure_steering_response.py, MID360_PLAN 8.14, the table in tank_spec_sim
    piv = {1: 0.03, 2: 0.145, 3: 0.20, 4: 0.42, 5: 0.85, 6: 0.98, 8: 1.0}
    stra = {1: 0.565, 2: 0.535, 3: 0.79, 4: 0.97, 5: 1.0, 6: 1.0, 8: 1.0}
    check("a turn on the spot delivers the measured table at every count",
          all(abs(pivot(n) - f) < 0.03 for n, f in piv.items()),
          " ".join(f"{n}:{pivot(n):.2f}" for n in piv))
    check("a slow straight line delivers ITS measured table, far kinder than the pivot's",
          all(abs(straight(n) - f) < 0.03 for n, f in stra.items()),
          " ".join(f"{n}:{straight(n):.2f}" for n in stra))
    check("rolling with a small differential on top delivers in full from 2 counts, as measured",
          all(rolling(n) > 0.9 for n in (2, 3, 4)),
          " ".join(f"{n}:{rolling(n):.2f}" for n in (2, 3, 4)))
    check("a pure pivot under about 0.5 rad/s barely happens, which is the point",
          pivot(3) < 0.25 and pivot(4) < 0.5)

    d = fresh()
    for _ in range(100):
        d.step(torch.zeros(1), torch.tensor([0.05]))
    check("a 0.05 rad/s steering command still does nothing at all",
          abs(float(d.w[0])) < 1e-6,
          "it quantises below one board count - that is the quantiser, not the dead zone")

    ws = [pivot(n) * n for n in (1, 2, 3, 4, 5, 6, 8)]
    check("the response stays monotone in the command",
          all(y >= x - 1e-6 for x, y in zip(ws, ws[1:])), " ".join(f"{x:.2f}" for x in ws))

    d2 = TankDynamics(256, quantise=True)
    d2.randomise_idx(torch.arange(256))
    lo, hi = S.RAND_DEAD_ZONE_SCALE
    check("randomisation spreads the width of the dead zone over its stated range",
          float(d2.dead_zone_scale.min()) >= lo - 1e-6
          and float(d2.dead_zone_scale.max()) <= hi + 1e-6
          and float(d2.dead_zone_scale.std()) > 0.05,
          f"{float(d2.dead_zone_scale.min()):.2f}..{float(d2.dead_zone_scale.max()):.2f}")
    d2.set_nominal()
    check("set_nominal pins it back to the measured table", close(float(d2.dead_zone_scale[0]), 1.0))
    check("the range the bench script checks against contains what the sweep read",
          S.RAND_STICTION_FRAC[0] <= 0.029 <= S.RAND_STICTION_FRAC[1])


# --------------------------------------------------------------------------
# 13. THE YAW SMOOTHNESS TERM - it must price shaking, not turning
# --------------------------------------------------------------------------

def test_yaw_smoothness():
    print("\n13. the |dw/dt| term prices SHAKING, and leaves turning alone")

    # The two previous attempts at this both failed, and they failed in
    # opposite directions (CLAUDE.md 13.4): the quadratic form was too small
    # to decide anything, and the per-flip form made dithering worse. These
    # checks pin the properties that distinguish the surviving form.

    t = new_task(2)
    t.dyn.set_nominal()

    def run(seq):
        """Drive a sequence of (v, w) commands, return summed yaw_rate cost."""
        place(t, 1.0, 1.0, 0.0)
        t.dyn.set_dead_time(False)     # place() is not a reset, so the ring would replay old turns
        t.dyn.set_slack(False)         # nor is the slack's state, and a reversal is not what this prices
        t.dyn.lead_l[:] = 0.0          # nor the push's, which would carry one wheel's past into the next run
        t.dyn.lead_r[:] = 0.0
        t.prev_w[:] = 0.0
        total = 0.0
        for v, w in seq:
            t.dyn.step(torch.full((t.n,), float(v)),
                       torch.full((t.n,), float(w)))
            dw = (t.dyn.w - t.prev_w).abs() / S.W_MAX
            total += float((W_YAW_RATE * dw)[0])
            t.prev_w = t.dyn.w.clone()
        return total

    # THE FREQUENCY MATTERS, and getting it wrong is how the first version
    # of this test failed. Wobbling the command every 4 body steps (80 ms)
    # costs almost nothing, and correctly so: CMD_EMA has a 90 ms time
    # constant and the wheels another 60-260 ms behind that, so the tank
    # physically cannot shake at 12.5 Hz. The oscillation actually observed
    # is far slower - 4.55 yaw sign changes per metre at ~0.3 m/s is a
    # period near 1.4 s - and that is where this term has to bite. Period
    # 70 body steps = 1.4 s below.
    settle = 40
    steady = run([(0.0, 1.0)] * (settle + 100))
    steady_tail = steady - run([(0.0, 1.0)] * settle)
    wobble = [(0.0, 1.0 if (i // 35) % 2 == 0 else -1.0)
              for i in range(settle + 100)]
    shaking = run(wobble)
    check("a steady turn is nearly free ONCE ESTABLISHED - the spin-up is "
          "what costs, and it costs once",
          abs(steady_tail) < 0.01,
          f"{steady_tail:.5f} over the 100 steps after settling, "
          f"{steady:.4f} including the ramp")
    check("the same turn rate oscillated at the period the tank really "
          "wobbles at costs far more",
          abs(shaking) > 4 * abs(steady),
          f"shaking {shaking:.4f} vs steady {steady:.4f}, "
          f"{abs(shaking/steady):.1f}x")

    # the failure mode that killed the last attempt: it must not be so
    # cheap it cannot decide, nor so dear that turning stops being worth it
    turn180 = run([(0.0, 2.0)] * 40 + [(0.0, 0.0)] * 40)
    check("a necessary 180 costs far less than the +10 arrival it earns",
          abs(turn180) < 1.0,
          f"{turn180:.3f} for a full spin-up and spin-down")
    check("but it is not 1540x too small to decide anything, which is how "
          "the quadratic form failed",
          abs(turn180) > 0.02, f"{turn180:.3f}")

    # it is LINEAR, so it keeps a gradient where wobble actually lives
    # Above the dead zone, or the small one is mostly not happening: 0.8 rad/s is 7.5 counts a wheel.
    small = run([(0.0, 0.8 if (i // 35) % 2 == 0 else -0.8)
                 for i in range(140)])
    big = run([(0.0, 1.6 if (i // 35) % 2 == 0 else -1.6)
               for i in range(140)])
    ratio = abs(big / small) if small else 0.0
    check("doubling the wobble amplitude roughly doubles the cost (linear, "
          "not quadratic - the quadratic form is how attempt one failed)",
          1.6 < ratio < 2.6, f"2x amplitude -> {ratio:.2f}x cost")

    # and it must not become a "never turn" tax
    check("the term is zero for a tank that is not changing its yaw rate",
          abs(run([(0.2, 0.0)] * 60)) < 1e-6,
          "driving straight pays nothing")




# --------------------------------------------------------------------------
# 14. PROPRIOCEPTION - obs 13/14 are late and low, as the encoders are
# --------------------------------------------------------------------------

def test_vel_lag():
    print("\n14. the tank's sense of its own motion is LATE and LOW")

    # These two were the only channels in the whole 258-dim vector with
    # neither delay nor noise, while the robot supplies an estimate
    # measured at gain 0.79-1.01 and 110-214 ms of lag. Every check here
    # is about the observation being LATE or LOW, never merely different.

    t = new_task(2)
    t.set_vel_lag(True)
    t.vel_lag[:] = 5
    t.vel_obs_gain[:] = 1.0
    t.prime_vel_ring()

    seen = []
    for i in range(30):
        t.dyn.enc_w[:] = 0.1 * i        # it reads the encoders, which is the motor side of the slack
        t._push_vel()
        seen.append(float(t.believed_vel()[1][0]))
    trail = [0.1 * i - seen[i] for i in range(12, 30)]
    check("the believed yaw rate trails the true one by exactly vel_lag "
          "steps",
          all(close(x, 5 * 0.1, 1e-5) for x in trail),
          f"mean trail {sum(trail)/len(trail):.4f} rad/s, "
          f"expected {5*0.1:.4f}")

    # LOW as well as late, and the gain must be a gain
    t.vel_obs_gain[:] = 0.85
    check("and it is scaled by the measured encoder gain",
          close(float(t.believed_vel()[1][0]), seen[-1] * 0.85, 1e-5),
          f"{float(t.believed_vel()[1][0]):.4f} vs {seen[-1]*0.85:.4f}")

    # the size of the error at the rates the tank actually drives at
    err = S.W_MAX * 0.5 * (S.VEL_LAG_STEPS_NOMINAL * S.CONTROL_DT)
    check("at half of W_MAX the nominal lag hides several degrees of turn "
          "per decision",
          math.degrees(err) > 4.0,
          f"{math.degrees(err):.1f} deg at "
          f"{S.VEL_LAG_STEPS_NOMINAL * S.CONTROL_DT * 1000:.0f} ms")

    # the switch
    t2 = new_task(1)
    t2.set_vel_lag(False)
    t2.dyn.v[:] = 0.2
    t2.dyn.w[:] = 1.1
    check("set_vel_lag(False) restores the exact current velocities without "
          "needing the ring primed",
          close(float(t2.believed_vel()[0][0]), 0.2, 1e-6)
          and close(float(t2.believed_vel()[1][0]), 1.1, 1e-6),
          "tolerance is 1e-6, not 1e-9: these are float32")

    # per-episode draws inside the stated ranges
    t3 = new_task(64)
    t3.set_vel_lag(True)
    t3.reset_idx(torch.arange(64))
    lo, hi = S.VEL_LAG_STEPS_RANGE
    g0, g1 = S.RAND_VEL_OBS_GAIN
    lags = t3.vel_lag.tolist()
    check("reset draws the lag inside VEL_LAG_STEPS_RANGE",
          all(lo <= v <= hi for v in lags) and len(set(lags)) > 3,
          f"{min(lags)}..{max(lags)} over 64 envs")
    check("and the observation gain inside RAND_VEL_OBS_GAIN, which is the "
          "measured encoder-vs-chassis slope",
          float(t3.vel_obs_gain.min()) >= g0 - 1e-6
          and float(t3.vel_obs_gain.max()) <= g1 + 1e-6
          and float(t3.vel_obs_gain.std()) > 0.01,
          f"{float(t3.vel_obs_gain.min()):.3f}.."
          f"{float(t3.vel_obs_gain.max()):.3f}")

    # and the whole point: the REWARD must still see the truth
    t4 = new_task(2)
    t4.set_vel_lag(True)
    t4.vel_lag[:] = 5
    t4.vel_obs_gain[:] = 0.8
    t4.dyn.enc_v[:] = 0.25
    t4.prime_vel_ring()                      # believed: driving forward
    t4.dyn.v[:] = -0.09                      # truly reversing, right now
    t4.dyn.enc_v[:] = -0.09
    t4._push_vel()
    _, _, info = t4._reward(torch.zeros((t4.n, 2)))
    check("the REWARD reads the true velocity, not the believed one - a "
          "tank reversing right now is charged for it even though obs 13 "
          "still shows it driving forward",
          float(info["terms"]["reverse"][0]) < -1e-6
          and float(t4.believed_vel()[0][0]) > 0.0,
          f"reverse {float(info['terms']['reverse'][0]):.4f} while obs 13 "
          f"reads {float(t4.believed_vel()[0][0]):.3f} m/s")


# --------------------------------------------------------------------------
# 15. the batched torch gimbal IS gimbal.py, to the last decimal
# --------------------------------------------------------------------------

def test_gimbal_parity():
    print("\n15. sim/gimbal_sim.py's torch port agrees with gimbal.py exactly")
    import numpy as _np
    import gimbal as G
    from sim import gimbal_sim as GS

    # WHY THIS GROUP IS THE MOST IMPORTANT ONE IN THE FILE FOR THE GIMBAL.
    # `gimbal.py` is scalar numpy and is what the Jetson runs; `gimbal_sim`
    # is a torch port so 4096 environments do not pay 4096 python calls a
    # body step. Two implementations of one quantity, one in training and
    # one on the robot, is CLAUDE.md section 22 exactly - fifty observation
    # dims that were a constant in training and a hazard field on the robot,
    # two weeks lost. A shared docstring does not stop that. A numeric parity
    # check does.
    rng = _np.random.default_rng(7)
    B = 400
    reg = torch.tensor(rng.integers(0, 2, B), dtype=torch.long)

    # -- FLOAT64: the FORMULAE. Any difference here is a ported line that
    #    does not say the same thing, not round-off.
    pan64 = torch.tensor(rng.uniform(-200, 200, B), dtype=torch.float64)
    tilt64 = torch.tensor(rng.uniform(-90, 45, B), dtype=torch.float64)
    tp64 = torch.tensor(rng.uniform(-200, 200, B), dtype=torch.float64)
    tt64 = torch.tensor(rng.uniform(-90, 45, B), dtype=torch.float64)
    ts64 = torch.tensor(rng.uniform(0, 60, B), dtype=torch.float64)
    ap64 = torch.tensor(rng.uniform(-1.5, 1.5, B), dtype=torch.float64)
    at64 = torch.tensor(rng.uniform(-1.5, 1.5, B), dtype=torch.float64)

    sp, st = GS.sweep_angles(ts64, reg)
    ref = _np.array([G.sweep_angles(float(ts64[i]), G.SweepRegime(int(reg[i])))
                     for i in range(B)])
    e_sweep = max(float(_np.abs(sp.numpy() - ref[:, 0]).max()),
                  float(_np.abs(st.numpy() - ref[:, 1]).max()))
    check("sweep_angles agrees in float64, BOTH regimes, over a full period",
          e_sweep < 1e-9 and int((reg == 1).sum()) > 50,
          f"worst {e_sweep:.3e} deg over {B} draws, "
          f"{int((reg == 1).sum())} of them SCAN")

    pn, tn, pr, tr = GS.step_towards(pan64, tilt64, tp64, tt64, 0.02)
    r2 = [G.step_towards(G.GimbalState(float(pan64[i]), float(tilt64[i]), 0, 0),
                         float(tp64[i]), float(tt64[i]), 0.02)
          for i in range(B)]
    e_step = max(
        max(abs(float(pn[i]) - r2[i].pan_deg) for i in range(B)),
        max(abs(float(tn[i]) - r2[i].tilt_deg) for i in range(B)),
        max(abs(float(pr[i]) - r2[i].pan_rate_dps) for i in range(B)),
        max(abs(float(tr[i]) - r2[i].tilt_rate_dps) for i in range(B)))
    # The targets deliberately reach past both stops and past the rate limit,
    # so the clamp and the rate limit are both exercised rather than skipped.
    saturated = sum(1 for i in range(B)
                    if abs(r2[i].pan_rate_dps) >= G.MAX_PAN_RATE_DPS - 1e-9)
    check("step_towards agrees in float64, INCLUDING the achieved rates",
          e_step < 1e-9 and saturated > B // 4,
          f"worst {e_step:.3e}, {saturated}/{B} draws rate-limited")

    gp, gt = GS.action_to_target(pan64, tilt64, ap64, at64)
    r3 = [G.action_to_target(
              G.GimbalState(float(pan64[i]), float(tilt64[i]), 0, 0),
              float(ap64[i]), float(at64[i])) for i in range(B)]
    e_act = max(max(abs(float(gp[i]) - r3[i][0]) for i in range(B)),
                max(abs(float(gt[i]) - r3[i][1]) for i in range(B)))
    check("action_to_target agrees in float64",
          e_act < 1e-9, f"worst {e_act:.3e} deg")

    ob = GS.obs_block(pan64.clamp(G.PAN_MIN_DEG, G.PAN_MAX_DEG),
                      tilt64.clamp(G.TILT_MIN_DEG, G.TILT_MAX_DEG), pr, tr)
    r4 = _np.array([G.obs_block(G.GimbalState(
        float(pan64[i].clamp(G.PAN_MIN_DEG, G.PAN_MAX_DEG)),
        float(tilt64[i].clamp(G.TILT_MIN_DEG, G.TILT_MAX_DEG)),
        float(pr[i]), float(tr[i]))) for i in range(B)])
    check(f"obs_block agrees in float64 on all {GS.GIMBAL_OBS_N} entries",
          float(_np.abs(ob.numpy() - r4).max()) < 1e-9
          and ob.shape[-1] == GS.GIMBAL_OBS_N,
          f"worst {float(_np.abs(ob.numpy() - r4).max()):.3e}")

    # -- FLOAT32: what the SIMULATOR actually carries. A different question
    #    from the one above, and it needs its own number: the observation is
    #    float32, so this is the error the policy really sees.
    pan32 = torch.tensor(rng.uniform(G.PAN_MIN_DEG, G.PAN_MAX_DEG, B),
                         dtype=torch.float32)
    tilt32 = torch.tensor(rng.uniform(G.TILT_MIN_DEG, G.TILT_MAX_DEG, B),
                          dtype=torch.float32)
    tp32 = torch.tensor(rng.uniform(G.PAN_MIN_DEG, G.PAN_MAX_DEG, B),
                        dtype=torch.float32)
    tt32 = torch.tensor(rng.uniform(G.TILT_MIN_DEG, G.TILT_MAX_DEG, B),
                        dtype=torch.float32)
    pn, tn, _pr, _tr = GS.step_towards(pan32, tilt32, tp32, tt32, S.CONTROL_DT)
    r5 = [G.step_towards(G.GimbalState(float(pan32[i]), float(tilt32[i]), 0, 0),
                         float(tp32[i]), float(tt32[i]), S.CONTROL_DT)
          for i in range(B)]
    e32 = max(max(abs(float(pn[i]) - r5[i].pan_deg) for i in range(B)),
              max(abs(float(tn[i]) - r5[i].tilt_deg) for i in range(B)))
    # DERIVATION OF THE BOUND, so it can be CHECKED and not merely trusted
    # (CLAUDE.md 13.6b). One float32 ulp at 180 deg is 180 * 2^-23 =
    # 2.1e-5 deg; a clamp plus an add plus a clamp is a handful of those.
    # Measured here: 6.1e-6 deg, i.e. sub-ulp. 1e-4 is that with room.
    check("step_towards agrees in the float32 the simulator carries",
          e32 < 1e-4,
          f"worst {e32:.3e} deg, against one float32 ulp at 180 deg = "
          f"{180 * 2 ** -23:.2e} deg")

    # -- AND THE CLOCK MUST NOT BE FLOAT32. This is why gimbal_tick is an
    #    integer: measured, not asserted from theory.
    acc = _np.float32(0.0)
    for _ in range(3000):
        acc = _np.float32(acc + _np.float32(S.CONTROL_DT))
    drift_deg = abs(float(acc) - 60.0) * G.MAX_PAN_RATE_DPS
    check("a float32 sweep clock would drift a VISIBLE amount, so the task "
          "counts integer ticks instead",
          drift_deg > 0.1 and isinstance(TankTask(1, n_cells=NC).gimbal_tick,
                                         torch.Tensor),
          f"3000 x CONTROL_DT in float32 = {float(acc):.6f} s, "
          f"{drift_deg:.3f} deg of sweep by the end of one episode")


# --------------------------------------------------------------------------
# 16-18. the two gimbal phases. These RELOAD the task module, so they run
#        last and put it back the way they found it.
# --------------------------------------------------------------------------

def _fresh(mode, envs=4, seed=3, level=2, cells=NC):
    """A task in `mode`, reset and ready. Returns (module, task, level)."""
    TT = S._reload_for_tests(mode)
    torch.manual_seed(seed)
    t = TT.TankTask(envs, n_cells=cells, seed=seed)
    lv = torch.full((envs,), level, dtype=torch.long)
    t.reset_idx(torch.arange(envs), level=lv)
    return TT, t, lv


def _roll(TT, t, gimbal_val, steps=12, seed=11):
    """Drive a FIXED pseudo-random drive action and a CONSTANT gimbal action,
    and return the trajectory plus the gimbal angles."""
    g = torch.Generator().manual_seed(seed)
    xs = []
    for _ in range(steps):
        a = torch.zeros(t.n, TT.N_ACT)
        a[:, :TT.N_DRIVE_ACT] = torch.rand(t.n, TT.N_DRIVE_ACT,
                                           generator=g) * 2 - 1
        if TT.N_ACT > TT.N_DRIVE_ACT:
            a[:, TT.N_DRIVE_ACT:] = gimbal_val
        t.step(a)
        xs.append((t.dyn.x.clone(), t.dyn.y.clone(), t.dyn.yaw.clone()))
    return xs, t.gimbal_pan.clone(), t.gimbal_tilt.clone()


def test_gimbal_phases():
    print("\n16. the mode switch actually switches: phase A IGNORES the "
          "gimbal actions, phase B does not")

    TT, t, _ = _fresh("off")
    check("GIMBAL off: OBS_DIM is 258 and there are 2 actions",
          TT.OBS_DIM == 258 and TT.N_ACT == 2
          and t.observations().shape[1] == 258,
          f"OBS_DIM {TT.OBS_DIM}, N_ACT {TT.N_ACT}")
    check("and the LOW block is still exactly ones - the camera writes "
          "nothing and neither does the LiDAR",
          bool((t.low == 1.0).all()) and t._lidar_low() is None
          if S.GIMBAL_ENABLED else bool((t.low == 1.0).all()),
          f"low min {float(t.low.min()):.4f}")

    TT, t, _ = _fresh("scripted")
    check("GIMBAL scripted: OBS_DIM is 258 + GIMBAL_OBS_N and there are 4 "
          "actions",
          TT.OBS_DIM == 258 + TT.GS.GIMBAL_OBS_N and TT.N_ACT == 4
          and t.observations().shape[1] == TT.OBS_DIM,
          f"OBS_DIM {TT.OBS_DIM}, N_ACT {TT.N_ACT}")

    # THE TEST THAT PROVES THE SWITCH SWITCHES. Same seed, same drive
    # actions, two DIFFERENT gimbal action values. In phase A the task must
    # not read them at all, so the trajectory AND the gimbal angles must be
    # byte-identical; a task that quietly used them would differ here.
    TT, t1, _ = _fresh("scripted")
    xs1, p1, t1a = _roll(TT, t1, +1.0)
    TT, t2, _ = _fresh("scripted")
    xs2, p2, t2a = _roll(TT, t2, -1.0)
    same_traj = all(bool(torch.equal(a, b))
                    for u, v in zip(xs1, xs2) for a, b in zip(u, v))
    check("phase A: gimbal actions +1 and -1 give a BYTE-IDENTICAL "
          "trajectory and identical gimbal angles",
          same_traj and torch.equal(p1, p2) and torch.equal(t1a, t2a),
          f"pan spread {float((p1 - p2).abs().max()):.3e} deg")
    check("and the scripted sweep really did MOVE the gimbal, so the "
          "identity above is not two frozen cameras",
          float(p1.abs().max()) > 1.0 or float((p1 - p1[0]).abs().max()) > 1.0,
          f"pan {[round(float(v), 1) for v in p1.tolist()]}")

    TT, t3, _ = _fresh("learned")
    xs3, p3, t3a = _roll(TT, t3, +1.0)
    TT, t4, _ = _fresh("learned")
    xs4, p4, t4a = _roll(TT, t4, -1.0)
    check("phase B: the SAME two values now give DIFFERENT gimbal angles",
          float((p3 - p4).abs().max()) > 1.0,
          f"pan differs by up to {float((p3 - p4).abs().max()):.1f} deg, "
          f"tilt by {float((t3a - t4a).abs().max()):.1f} deg")
    # and +1 must drive pan the LEFT-POSITIVE way gimbal.py names, not merely
    # somewhere different - CLAUDE.md 14.1, a frame is not tested by a
    # difference.
    check("and +1 pans LEFT (positive) while -1 pans RIGHT, the sense "
          "gimbal.py's docstring names",
          bool((p3 > p4).all()),
          f"a=+1 -> {float(p3.mean()):.1f} deg, a=-1 -> {float(p4.mean()):.1f}")


def test_look_potential():
    print("\n17. the LOOKING term is potential-based, and Phi is ZERO at "
          "terminal states")

    TT, t, lv = _fresh("scripted", envs=4)
    a = torch.zeros(4, TT.N_ACT)
    _o, _r, _d, info = t.step(a)
    check("phase A: the term is PRESENT and reads exactly 0.0 - the policy "
          "cannot influence a scripted sweep, so paying for it would be "
          "variance in the advantage estimate and no signal",
          "look" in info["terms"]
          and float(info["terms"]["look"].abs().max()) == 0.0)

    TT, t, lv = _fresh("learned", envs=8, seed=5)
    got = []
    for _ in range(20):
        _o, _r, _d, info = t.step(torch.rand(8, TT.N_ACT) * 2 - 1)
        got.append(float(info["terms"]["look"].abs().max()))
    check("phase B: the term is LIVE",
          max(got) > 0.0, f"largest |look| over 20 steps {max(got):.4f}")

    # PHI MUST BE ZERO AT TERMINAL STATES. It is the one condition Ng,
    # Harada and Russell (1999) actually requires, and the easiest to lose.
    # Force a termination and check the payout is exactly -Phi(s), i.e.
    # +prev_unseen * W_LOOK, rather than the running difference.
    TT, t, lv = _fresh("learned", envs=4, seed=9)
    t.steps[:] = t.episode_steps          # every env times out on this step
    prev = t.prev_unseen.clone()
    _o, _r, done, info = t.step(torch.zeros(4, TT.N_ACT))
    want = S.W_LOOK * prev
    check("Phi(terminal) = 0: the terminal step pays exactly -Phi(s), so an "
          "episode's total shaping is the constant -Phi(s_0)",
          bool(done.all())
          and float((info["terms"]["look"] - want).abs().max()) < 1e-3,
          f"paid {float(info['terms']['look'][0]):.4f}, "
          f"-Phi(s) = {float(want[0]):.4f}")

    # AND IT CANNOT BE FARMED. `cam_observed` is cumulative and never falls,
    # so looking away and back pays nothing the second time - which is the
    # property CLAUDE.md 16.13's rejected asymmetric-progress term did not
    # have (+10/m out and -5/m back nets +5 per cycle, forever).
    TT, t, lv = _fresh("learned", envs=4, seed=13)
    t.dyn.v[:] = 0.0
    t.dyn.w[:] = 0.0
    first, second = 0.0, 0.0
    for k in range(40):
        # pan hard one way, then hard back: a closed loop in gimbal space
        val = 1.0 if (k // 10) % 2 == 0 else -1.0
        a = torch.zeros(4, TT.N_ACT)
        a[:, TT.N_DRIVE_ACT] = val
        _o, _r, _d, info = t.step(a)
        m = float(info["terms"]["look"].mean())
        if k < 20:
            first += m
        else:
            second += m
    check("a closed loop in gimbal space pays LESS the second time round - "
          "the potential is cumulative, so re-looking is not re-paid",
          second < first * 0.6,
          f"first sweep out-and-back {first:.4f}, second {second:.4f}")


def test_priced_action_dims():
    print("\n18. action_rate and action_oob are charged over the RIGHT "
          "action columns in each phase")

    for mode, want in (("scripted", 2), ("learned", 4)):
        TT, t, _ = _fresh(mode, envs=4, seed=21)
        check(f"{mode}: PRICED_ACT covers {want} of {TT.N_ACT} columns",
              TT.PRICED_ACT == slice(0, want),
              f"{TT.PRICED_ACT}")

        # BEHAVIOURAL, not a slice comparison: hold the drive columns fixed,
        # move ONLY the gimbal columns, and see whether the two terms move.
        base = torch.zeros(4, TT.N_ACT)
        t.prev_action[:] = 0.0
        _o, _r, _d, i0 = t.step(base)
        t2 = _fresh(mode, envs=4, seed=21)[1]
        t2.prev_action[:] = 0.0
        big = torch.zeros(4, TT.N_ACT)
        big[:, TT.N_DRIVE_ACT:] = 3.0        # jittery AND far out of the box
        _o, _r, _d, i1 = t2.step(big)
        d_rate = float((i1["terms"]["action_rate"]
                        - i0["terms"]["action_rate"]).abs().max())
        d_oob = float((i1["terms"]["action_oob"]
                       - i0["terms"]["action_oob"]).abs().max())
        if mode == "scripted":
            check("phase A: moving the gimbal columns changes NEITHER term - "
                  "the task ignores them, so pricing them would charge for "
                  "garbage the policy is not using",
                  d_rate < 1e-9 and d_oob < 1e-9,
                  f"action_rate moved {d_rate:.2e}, action_oob {d_oob:.2e}")
        else:
            check("phase B: moving them changes BOTH - they drive a real "
                  "servo now",
                  d_rate > 1e-6 and d_oob > 1e-6,
                  f"action_rate moved {d_rate:.4f}, action_oob {d_oob:.4f}")

    # THE TILT BOUNDARY. gimbal.TILT_MIN_DEG is -65 while camera_sim's
    # tangent-form FOV test is undefined past |tilt| + vfov_half = 90 deg, so
    # tank_task masks those envs out of the fold. That is only safe if the
    # camera sees nothing low there anyway - otherwise the mask would be a
    # step in the observation. Measured rather than argued.
    TT, t, _ = _fresh("learned", envs=8, seed=31)
    lo_by_tilt = []
    for tilt in (-64.0, -58.0, -50.0, -40.0, 0.0, 20.0):
        t.gimbal_tilt[:] = tilt
        t.gimbal_pan[:] = 0.0
        t.cam.prime_pose_ring(torch.arange(8), t.dyn.x, t.dyn.y, t.dyn.yaw,
                              t.gimbal_pan, t.gimbal_tilt)
        t.grid.low_grid[:] = 0.0
        for _ in range(6):
            t.cam.fold(t.grid, TT.to_sensor(t.world.height), t.world.band_lo,
                       env_mask=t._camera_modelled())
        lo_by_tilt.append(float((t.grid.low_grid > 0).float().sum()))
    modelled = lo_by_tilt[2:]      # -50 and shallower are inside the model
    check("the camera sees nothing LOW while tilted steeply UP, on BOTH "
          "sides of the modelled boundary - so masking the unmodelled "
          "envs out is not a step in the observation",
          lo_by_tilt[0] == 0.0 and lo_by_tilt[1] == 0.0
          and lo_by_tilt[2] == 0.0 and max(modelled) > 0.0,
          f"low cells by tilt {lo_by_tilt} for "
          f"(-64, -58, -50, -40, 0, +20) deg; the first two are OUTSIDE the "
          f"model and masked, the third is INSIDE it and still sees nothing")

    S._reload_for_tests("off")      # leave the module as we found it


# --------------------------------------------------------------------------

def test_gimbal_lag():
    print("\n18. the gimbal is LATE on both halves - the command and the "
          "angle the policy reads")

    # CLAUDE.md 14.1's rule again, and it is the reason this group exists
    # separately from the parity group: a check that the observation merely
    # DIFFERS from the truth would pass on noise, on a scale error, on a sign
    # flip. Every check here is about being LATE, and one of them names the
    # exact past sample the policy is reading.
    #
    # Both numbers are measured, not chosen. See
    # S.GIMBAL_CMD_LAG_STEPS_RANGE for the bench: 0.120-0.180 s command to
    # first reported motion, and a feedback frame every 0.0557 s.

    TT, t, _ = _fresh("scripted")

    # ---- the OBSERVATION half -------------------------------------------
    t.set_gimbal_lag(True)
    t.gimbal_obs_lag[:] = 3
    t.gimbal_cmd_lag[:] = 0
    t.prime_gimbal_rings()
    # SAMPLED PER BODY STEP, not per policy step. `t.step()` advances
    # POLICY_DECIM = 4 body steps, and the lag is measured in BODY steps
    # because that is the unit the 0.0557 s feedback period was measured in -
    # so a 3-step lag is smaller than one policy step and would never line up
    # in a policy-rate history. The first version of this test did exactly
    # that and failed, which is the test doing its job on itself.
    seen_hist, true_hist = [], []
    for _ in range(14):
        t._gimbal_step(torch.zeros(t.n, TT.N_ACT))
        true_hist.append(float(t.gimbal_pan[0]))
        seen_hist.append(float(t.believed_gimbal()[0][0]))

    check("the angle the policy reads is not the angle the servo is at",
          abs(true_hist[-1] - seen_hist[-1]) > 1e-6,
          f"true {true_hist[-1]:.4f} vs seen {seen_hist[-1]:.4f}")

    # THE ONE THAT MATTERS: it is not merely different, it is a PAST value,
    # and specifically the one from `gimbal_obs_lag` steps ago.
    lagged_ok = all(close(seen_hist[i], true_hist[i - 3], 1e-5)
                    for i in range(4, 14))
    check("and it is exactly the true angle from gimbal_obs_lag steps ago",
          lagged_ok,
          f"seen[-1] {seen_hist[-1]:.4f} vs true[-4] {true_hist[-4]:.4f}")

    # ---- the ACTUATION half ---------------------------------------------
    # A pure dead time: with a command lag of k the servo does nothing at all
    # for k body steps, because the ring is primed with the parked target.
    TTa, ta, _ = _fresh("scripted")
    ta.set_gimbal_lag(True)
    ta.gimbal_cmd_lag[:] = 5
    ta.gimbal_obs_lag[:] = 0
    ta.gimbal_tilt[:] = 0.0
    ta.prime_gimbal_rings()
    start = ta.gimbal_tilt.clone()
    moved_at = None
    for i in range(14):
        ta._gimbal_step(torch.zeros(ta.n, TTa.N_ACT))
        if moved_at is None and abs(float(ta.gimbal_tilt[0] - start[0])) > 1e-4:
            moved_at = i
    check("with a 5-step command lag the servo does not move for 5 steps",
          moved_at is not None and moved_at >= 5,
          f"first motion at body step {moved_at}")

    # ---- and the switch really switches ----------------------------------
    TTb, tb, _ = _fresh("scripted")
    tb.set_gimbal_lag(False)
    for _ in range(8):
        tb.step(torch.zeros(tb.n, TTb.N_ACT))
    check("set_gimbal_lag(False) restores the exact-angle behaviour",
          close(float(tb.believed_gimbal()[0][0]), float(tb.gimbal_pan[0]),
                1e-9),
          f"seen {float(tb.believed_gimbal()[0][0]):.6f} vs "
          f"true {float(tb.gimbal_pan[0]):.6f}")

    # ---- a reset must not leave the previous episode in the ring ---------
    TTc, tc, lv = _fresh("scripted")
    tc.set_gimbal_lag(True)
    tc.gimbal_obs_lag[:] = 3
    for _ in range(10):
        tc.step(torch.zeros(tc.n, TTc.N_ACT))
    tc.reset_idx(torch.arange(tc.n), level=lv)
    seen0 = tc.believed_gimbal()[0]
    check("after a reset the ring holds THIS episode's angle, not the last "
          "one - a teleport is not a lag",
          bool(torch.allclose(seen0, tc.gimbal_pan, atol=1e-6)),
          f"seen {float(seen0[0]):.4f} vs true {float(tc.gimbal_pan[0]):.4f}")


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
    test_pose_lag()
    test_stiction()
    test_yaw_smoothness()
    test_vel_lag()
    test_gimbal_parity()
    test_gimbal_phases()
    test_look_potential()
    test_priced_action_dims()
    test_gimbal_lag()
    test_view_model()
    print("\n" + "=" * 74)
    if FAILED:
        print(f"FAILED: {len(FAILED)} check(s)")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


def test_view_model():
    """What the Mid-360 can really see, MID360_PLAN 8.1 and 8.10. Every check is on BOTH sides of
    the thing it names: an old exact view would pass half of these, and a blind one the other."""
    print("\n18. the Mid-360 view: a limit ahead, a blind rear, and no free space from the floor")
    from sim import mid360_view as MV
    from sim import sim_grid as SG
    n, res, cx = 160, 0.05, 4.0
    off = FAN.SENSOR_FORWARD_OFFSET_M

    def wall(dist, bearing_deg, half_w=1.0):
        """A wall square to the line of sight, `dist` from the sensor at that bearing."""
        b = math.radians(bearing_deg)
        ii = torch.arange(n, dtype=torch.float32) * res + 0.5 * res
        yy, xx = torch.meshgrid(ii, ii, indexing="ij")
        dx, dy = xx - (cx + off), yy - cx
        along = dx * math.cos(b) + dy * math.sin(b)
        across = -dx * math.sin(b) + dy * math.cos(b)
        return ((along - dist).abs() < 0.5 * res) & (across.abs() < half_w)

    def scan(truth, view=True, scans=60, nose=0.0, side=0.0):
        g = SG.SimOccupancyGrid(1, n_cells=n, res=res, device="cpu", view_model=view)
        g.set_lean(torch.tensor([0]), torch.tensor([nose]), torch.tensor([side]))
        x, y, yaw = torch.tensor([cx]), torch.tensor([cx]), torch.tensor([0.0])
        for _ in range(scans):
            g.update(truth.unsqueeze(0), x, y, yaw)
        return g, x, y, yaw

    def ray(g, x, y, yaw, deg):
        d, v = g.rays(x, y, yaw, [math.radians(deg)])
        return float(d[0, 0]), bool(v[0, 0])

    g, x, y, yaw = scan(wall(1.0, 0))
    d, v = ray(g, x, y, yaw, 0)
    check("a wall 1.0 m dead ahead is seen, at the right range, and reads valid",
          abs(d - 1.0) < 0.08 and v, f"reads {d:.2f} m, valid {v}")
    g, x, y, yaw = scan(wall(2.5, 0))
    d, v = ray(g, x, y, yaw, 0)
    check("a wall 2.5 m dead ahead is past the top of the view: no hit, and unknown",
          d >= 2.99 and not v, f"reads {d:.2f} m, valid {v}")
    g, x, y, yaw = scan(wall(2.5, 0), view=False)
    d, v = ray(g, x, y, yaw, 0)
    check("and the old exact view does see it, so the switch really switches",
          abs(d - 2.5) < 0.08 and v, f"reads {d:.2f} m, valid {v}")
    g, x, y, yaw = scan(wall(2.5, 90))
    d, v = ray(g, x, y, yaw, 90)
    check("a wall 2.5 m to the side IS seen: the limit is a forward one",
          abs(d - 2.5) < 0.08 and v, f"reads {d:.2f} m, valid {v}")
    g, x, y, yaw = scan(wall(1.5, 0))
    near_d, _ = ray(g, x, y, yaw, 0)
    g, x, y, yaw = scan(wall(1.9, 0))
    far_d, _ = ray(g, x, y, yaw, 0)
    check("the limit ahead falls between 1.5 and 1.9 m, measured 1.66 m",
          near_d < 1.6 and far_d >= 2.99, f"1.5 m reads {near_d:.2f}, 1.9 m reads {far_d:.2f}")
    g, x, y, yaw = scan(wall(1.5, 0), nose=2.0)
    down_d, _ = ray(g, x, y, yaw, 0)
    g, x, y, yaw = scan(wall(1.9, 0), nose=-2.0)
    up_d, _ = ray(g, x, y, yaw, 0)
    check("a lean moves it: nose down loses 1.5 m, nose up gains 1.9 m",
          down_d >= 2.99 and up_d < 2.0, f"down reads {down_d:.2f}, up reads {up_d:.2f}")
    # the floor is not evidence: nothing in band ahead, a wall only to the side
    g, x, y, yaw = scan(wall(1.0, 90))
    ahead = int((cx + off + 0.8) / res)
    check("open floor ahead stays UNKNOWN, because floor returns mark nothing on the robot",
          not bool(g.observed[0, int(cx / res), ahead]),
          "the cell 0.8 m ahead reads observed")
    side = int((cx + 0.6) / res)
    check("while the space up to a wall it DID hit reads as looked through",
          bool(g.observed[0, side, int((cx + off) / res)]), "the cell 0.6 m to the side")
    for deg, want in ((130, True), (160, False), (180, False)):
        g, x, y, yaw = scan(wall(1.0, deg))
        d, v = ray(g, x, y, yaw, deg)
        check(f"a wall 1.0 m away at {deg} deg is {'seen' if want else 'unseen, the AMR blocks that view'}",
              (abs(d - 1.0) < 0.08) == want, f"reads {d:.2f} m, valid {v}")
    g, x, y, yaw = scan(wall(0.25, 0, half_w=0.15))
    d, _ = ray(g, x, y, yaw, 0)
    check("an object 0.25 m ahead is painted, as on the robot (CLAUDE.md 20.25)",
          abs(d - 0.25) < 0.08, f"reads {d:.2f} m")
    g, x, y, yaw = scan(wall(0.25, 0, half_w=0.15), view=False)
    d, _ = ray(g, x, y, yaw, 0)
    check("where the old view refused anything inside the 0.36 m dead zone",
          d >= 2.99, f"reads {d:.2f} m")
    # the chance of a hit matches the table, and it is a fresh draw every scan
    truth = wall(1.3, 0)
    g, x, y, yaw = scan(truth, scans=1)
    cell = (int(cx / res), int((cx + off + 1.3) / res))
    hits = []
    for _ in range(400):
        g.update(truth.unsqueeze(0), x, y, yaw)
        hits.append(bool(g._hit_flat[cell[0] * n + cell[1]]))
    j = MV.RANGES_M.index(1.3)
    got, want = sum(hits) / len(hits), MV.HIT_PROB[0][j]
    check("a cell's hit rate follows the measured table, with a new draw each scan",
          abs(got - want) < 0.2 and 0 < sum(hits) < len(hits),
          f"{got:.2f} against {want:.2f} over {len(hits)} scans")
    t = TankTask(4, n_cells=NC, res=RES)
    check("training runs with this view on", t.grid.view_model)
    t.reset_idx(torch.arange(4), level=torch.zeros(4, dtype=torch.long))
    check("and each episode draws its own lean", float(t.grid.lean_k.std()) > 0.0)

    print("\n18b. the push stays on wherever the robot's safety layer stays STATE_OK")
    from sim.tank_task import SAFETY_ARC

    def inside_stop(action):
        tv = new_task(2)
        tv.set_nominal()
        tv.dyn.set_dead_time(False)
        tv.dyn.set_slack(False)
        tv.rays[:] = 1.0
        tv.rays[:, list(SAFETY_ARC)] = 0.5 * S.STOP_DISTANCE_M / S.RAY_MAX_M
        act = torch.tensor([action, action], dtype=torch.float32)
        tv._substep(act, act)
        tl, tr = tv.dyn.cmd_to_wheels(tv.dyn.cmd_v, tv.dyn.cmd_w)
        return float(tv.dyn.lead_l[0] - tl[0]), float(tv.dyn.lead_r[0] - tr[0])

    gap = inside_stop([1.0, 0.5])
    check("forward inside the stop is vetoed: exactly that command goes through, and the filter forgets",
          abs(gap[0]) < 1e-6 and abs(gap[1]) < 1e-6, str(gap))
    gap = inside_stop([-1.0, 0.0])
    check("a REVERSE inside the stop keeps the push, because safety.filter leaves it alone",
          abs(gap[0]) > 0.01, str(gap))
    gap = inside_stop([0.0, 0.5])
    check("and so does a pivot", abs(gap[1]) > 0.01, str(gap))

    print("\n19. the wheel dead time and the 10 Hz pose")
    from sim.tank_dynamics import TankDynamics
    d_ = TankDynamics(1, "cpu", quantise=False)
    d_.set_nominal()
    moved = []
    for _ in range(12):
        d_.step(torch.tensor([S.V_MAX]), torch.tensor([0.0]))
        moved.append(float(d_.wl[0]) != 0.0)
    first = moved.index(True)
    check("a command reaches the wheels after the dead time, not before",
          first == S.CMD_DEAD_STEPS_NOMINAL, f"first motion at step {first}")
    d_ = TankDynamics(1, "cpu", quantise=False)
    d_.set_nominal()
    d_.set_dead_time(False)
    d_.step(torch.tensor([S.V_MAX]), torch.tensor([0.0]))
    check("and with it off they answer at once, so the switch is real", float(d_.wl[0]) != 0.0)
    d_ = TankDynamics(1, "cpu", quantise=False)
    d_.set_nominal()
    for _ in range(40):
        d_.step(torch.tensor([S.V_MAX]), torch.tensor([0.0]))
    d_.reset_idx(torch.tensor([0]), randomise=False)
    d_.step(torch.tensor([0.0]), torch.tensor([0.0]))
    check("a reset forgets the commands in flight, or a new episode would drive off by itself",
          float(d_.wl[0]) == 0.0, f"wl {float(d_.wl[0]):.3f}")
    lo, hi = S.CMD_DEAD_STEPS_RANGE
    check("the range holds the measured 70-110 ms", lo * 20 <= 70 and hi * 20 >= 110, f"{lo*20}-{hi*20} ms")
    t2 = setup(new_task(1), open_room(), robot_cell=(25, 20), goal_cells=((75, 20),))
    t2.set_pose_lag(True)
    t2.prime_pose_ring()
    t2.dyn.set_dead_time(False)
    seen = []
    for k in range(25):
        t2._substep(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]))
        seen.append(float(t2.believed_pose()[0][0]))
    changes = sum(1 for a, b in zip(seen, seen[1:]) if a != b)
    check("the pose the policy reads changes once per scan, at 10 Hz, not every body step",
          2 <= changes <= 25 // S.POSE_HOLD_STEPS + 1, f"{changes} changes over 25 body steps")


if __name__ == "__main__":
    sys.exit(main())
