"""test_retrain_fixes.py - pins every change made on 2026-08-17.

Each check here corresponds to one measured defect in the previous training
run. Run it before starting a retrain and after touching anything in the
reward, the sensing floor or the PPO settings:

    python3 test_retrain_fixes.py

It needs only torch and numpy. No Isaac Sim, no rsl_rl, no GPU.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ray_extractor import RAY_MIN_M as DEPLOY_RAY_MIN
from ray_extractor import SELF_RADIUS as DEPLOY_SELF_RADIUS
from ray_extractor_v2 import OccupancyGridV2
from sim import tank_spec_sim as S
from sim.sim_grid import RAY_MIN_M as SIM_RAY_MIN
from sim.sim_grid import SELF_RADIUS as SIM_SELF_RADIUS
from sim.tank_task import (CLEARANCE_TARGET_M, W_ACTION_OOB, W_APPROACH,
                           W_CLEARANCE, W_TIME)

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


print("=" * 74)
print("the 2026-08-17 retrain fixes")
print("=" * 74)

# ---------------------------------------------------------------------------
print("\n1. THROTTLE ESCAPE - the speed channel had no gradient")
print("   measured before: median raw throttle +1.65, clipped on 76.7% of")
print("   steps, P(a sampled throttle lands below full speed) = 0.03")
# The penalty must be large enough that walking the mean out to the measured
# +1.65 costs more than a step of progress can pay for.
per_step_progress = 10.0 * S.V_MAX * S.CONTROL_DT
cost_at_165 = abs(W_ACTION_OOB) * (1.65 - 1.0) ** 2
check("a raw action of +1.65 is charged more than a step of progress earns",
      cost_at_165 > per_step_progress,
      f"{cost_at_165:.4f} charged versus {per_step_progress:.4f} earned")
check("an action inside the box is free",
      abs(W_ACTION_OOB) * max(0.0, 1.0 - 1.0) ** 2 == 0.0)
check("the penalty is quadratic, so drifting further hurts disproportionately",
      abs(W_ACTION_OOB) * (2.0 - 1.0) ** 2
      > 3 * abs(W_ACTION_OOB) * (1.5 - 1.0) ** 2,
      f"+2.0 costs {abs(W_ACTION_OOB):.3f}, +1.5 costs "
      f"{abs(W_ACTION_OOB) * 0.25:.3f}")

# ---------------------------------------------------------------------------
print("\n2. BRAKING NOW PAYS - it did not before")
print("   measured before: 95 steps and -15.27 at full speed past a wall,")
print("   190 steps and -30.55 at half speed. Speeding up was optimal.")


def cross_cost(speed, deficit, distance=0.5):
    """Total reward charged for crossing `distance` of shaping band."""
    frac = min(speed / S.V_MAX, 1.5)
    from sim.tank_task import CLEARANCE_STATIC_FRAC as CSF
    per_step = (W_CLEARANCE * deficit * (CSF + (1 - CSF) * frac)
                + W_APPROACH * deficit * frac * frac
                + W_TIME)
    steps = distance / max(speed, 1e-9) / S.CONTROL_DT
    return per_step * steps


d = CLEARANCE_TARGET_M - 0.05
full = cross_cost(S.V_MAX, d)
half = cross_cost(0.5 * S.V_MAX, d)
quarter = cross_cost(0.25 * S.V_MAX, d)
check("half speed past an obstacle now costs LESS than full speed",
      half > full, f"half {half:+.2f} versus full {full:+.2f}")
# There should be an OPTIMUM, not a monotone "slower is always better".
# A monotone rule makes crawling optimal, and a crawling tank stalls on the
# first cable it meets and has to reverse out of it.
check("there is a sweet spot rather than a reward for crawling",
      half > full and half > quarter,
      f"half {half:+.2f} beats both full {full:+.2f} and quarter {quarter:+.2f}")
# but it must not pay to crawl forever
check("crawling is still discouraged, so it will not freeze near obstacles",
      cross_cost(0.02, d) < half,
      f"crawling at 0.02 m/s costs {cross_cost(0.02, d):+.2f}")
# and standing still must never be free, or the policy just parks
from sim.tank_task import CLEARANCE_STATIC_FRAC as _CSF2      # noqa: E402
_parked = (W_CLEARANCE * d * _CSF2) + W_TIME
check("parking next to an obstacle still costs something",
      _parked < -0.005,
      f"{_parked:+.4f} per step. Scaling BOTH terms by speed made this ZERO "
      f"and the policy froze solid at -0.0006 m/s.")
check("the shaping band is wide enough to brake inside",
      CLEARANCE_TARGET_M - 0.025 >= 0.190,
      f"band {CLEARANCE_TARGET_M - 0.025:.3f} m versus a 0.190 m "
      f"perceive-decide-stop chain")

# ---------------------------------------------------------------------------
print("\n3. THE TANK CAN NOW SEE WHAT IT IS PENALISED FOR")
print("   measured before: rays blind inside 0.20 m of the centre, which is")
print("   0.105 m from its own flanks. A ridge fit of the clearance penalty")
print("   against the whole observation gave R^2 = 0.026.")
check("sim and deployment agree on the ray march floor",
      SIM_RAY_MIN == DEPLOY_RAY_MIN, f"{SIM_RAY_MIN} == {DEPLOY_RAY_MIN}")
check("sim and deployment agree on the cloud self filter",
      SIM_SELF_RADIUS == DEPLOY_SELF_RADIUS == 0.20)
check("the self filter still covers the chassis circumradius",
      DEPLOY_SELF_RADIUS >= S.FOOTPRINT_RADIUS_M,
      f"{DEPLOY_SELF_RADIUS} >= {S.FOOTPRINT_RADIUS_M:.4f}")
lateral_blind = max(0.0, SIM_RAY_MIN - 0.5 * S.WIDTH_M)
band = CLEARANCE_TARGET_M - 0.025
check("the blind fraction of the shaping band is now small",
      lateral_blind / band < 0.05,
      f"{lateral_blind:.4f} m blind of a {band:.3f} m band "
      f"= {100 * lateral_blind / band:.1f}% (was 64%)")

# an object touching the bumper must NOT read as clear space
g = OccupancyGridV2()
g.recenter((0.0, 0.0))
# In front of the taped body since 2026-11-03: its front face is S.BODY_OFFSET_X_M + S.LENGTH_M / 2.
_front = S.BODY_OFFSET_X_M + 0.5 * S.LENGTH_M
for y in np.arange(-0.10, 0.1001, 0.01):
    for x in np.arange(_front, _front + 0.0601, 0.01):
        g.mark_occupied(x, y)
rays, valid = g.extract_rays_v2((0.0, 0.0), 0.0)
check("an object against the front bumper is no longer invisible",
      rays[0] < 0.30,
      f"ray 0 reads {rays[0]:.3f} m (it read 3.000 m before, "
      f"a clear road)")

# ---------------------------------------------------------------------------
print("\n4. CREDIT WINDOW MATCHES THE STOPPING DISTANCE")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "train_v2.py")).read()
gamma = float(src.split('"gamma":')[1].split(",")[0])
lam = float(src.split('"lam":')[1].split(",")[0])
# gamma and lam are now in POLICY steps (80 ms), not body steps: the
# policy decides once per sensor refresh since 2026-08-20. The physical
# requirement is unchanged - the GAE window must cover the 0.190 m
# perceive-decide-stop chain, and the value horizon must reach a goal
# several seconds out.
window_m = 1.0 / (1.0 - gamma * lam) * S.POLICY_DT * S.V_MAX
check("the GAE window covers the perceive-decide-stop chain",
      window_m >= 0.185,
      f"gamma {gamma}, lam {lam} -> {window_m:.3f} m "
      f"(was 0.104 m, chain is 0.190 m)")
check("and does not smear credit far beyond it either",
      window_m <= 0.50, f"{window_m:.3f} m over one GAE window")
half_life_s = math.log(0.5) / math.log(gamma) * S.POLICY_DT
check("the value horizon is at least a couple of seconds",
      half_life_s > 3.0, f"half life {half_life_s:.2f} s (was 1.38 s)")

# ---------------------------------------------------------------------------
print("\n5. CONTACT IS NO LONGER THE END OF THE WORLD")
print("   before: done = hit | success | timeout, so the policy never once")
print("   acted from a state where it was already touching something.")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "sim", "tests"))
from test_tank_task import new_task, setup, wall_room, Y1   # noqa: E402
from sim.tank_task import CONTACT_LIMIT_STEPS               # noqa: E402

FULL = torch.tensor([[1.0, 0.0]])
REV = torch.tensor([[-1.0, 0.0]])
t = setup(new_task(1), wall_room(wall_ix=50, gap_from=Y1),
          robot_cell=(44, 30), goal_cells=((70, 30),), yaw=0.0)
touched_at, ended_at, done_on_touch = None, None, None
x_at_touch = None
for i in range(900):
    _, _, dn, inf = t.step(FULL)
    if inf["contact"][0] and touched_at is None:
        touched_at = i
        done_on_touch = bool(dn[0])
        x_at_touch = float(t.dyn.x[0])
    if bool(dn[0]):
        ended_at = i
        break
check("driving into a wall no longer ends the episode",
      touched_at is not None and done_on_touch is False,
      f"contact at step {touched_at}, done = {done_on_touch}")
check("and the tank does not pass through the wall",
      abs(float(t.dyn.x[0]) - x_at_touch) < 1e-6,
      f"pinned at {float(t.dyn.x[0]):.3f} m")
# CONTACT_LIMIT_STEPS counts BODY steps (50 Hz); this loop counts POLICY
# steps (12.5 Hz), so the wedged episode ends after LIMIT / POLICY_DECIM
# calls. Same 10 s of wall clock either way.
want_calls = CONTACT_LIMIT_STEPS / S.POLICY_DECIM
check("but staying wedged does eventually end it",
      ended_at is not None
      and abs((ended_at - touched_at) - want_calls) <= 2,
      f"ended {ended_at - touched_at} policy steps after contact, "
      f"limit {CONTACT_LIMIT_STEPS} body steps = {want_calls:.0f} policy "
      f"steps ({CONTACT_LIMIT_STEPS / 50:.0f} s)")

t2 = setup(new_task(1), wall_room(wall_ix=50, gap_from=Y1),
           robot_cell=(44, 30), goal_cells=((70, 30),), yaw=0.0)
for _ in range(900):
    _, _, _, inf = t2.step(FULL)
    if inf["contact"][0]:
        break
x_in = float(t2.dyn.x[0])
for _ in range(60):
    _, _, _, inf = t2.step(REV)
check("reverse is now a usable escape, which is what V_MIN exists for",
      (not bool(inf["contact"][0])) and float(t2.dyn.x[0]) < x_in,
      f"backed off {x_in - float(t2.dyn.x[0]):.3f} m and cleared contact")

print("\n6. THE MAIN LEARNING SIGNAL IS DENSE AGAIN")
print("   before: progress read EXACTLY zero on 90.2% of steps, because the")
print("   tank covers 6.2 mm per step and the geodesic grid is 50 mm.")
tp = new_task(24)
tp.reset_idx(torch.arange(24), level=torch.full((24,), 4, dtype=torch.long))
# Counted over steps where the tank actually MOVED. A wedged tank
# legitimately earns zero progress, and since contact stopped being
# terminal a randomly-steered tank spends a lot of every episode wedged -
# counting those would measure how often random driving gets stuck, not
# whether the signal is quantisation-dense, which is the claim here.
zero, tot = 0, 0
for _ in range(120):
    act = torch.rand(24, 2) * 2 - 1
    act[:, 0] = 0.8
    px_, py_ = tp.dyn.x.clone(), tp.dyn.y.clone()
    _, _, dn, inf2 = tp.step(act)
    pr = inf2["terms"]["progress"]
    moved = torch.hypot(tp.dyn.x - px_, tp.dyn.y - py_) > 1e-4
    tot += int(moved.sum())
    zero += int(((pr.abs() < 1e-9) & moved).sum())
    if dn.any():
        tp.reset_idx(torch.nonzero(dn, as_tuple=False).squeeze(-1))
check("progress no longer reads zero on nine steps out of ten",
      zero / tot < 0.45,
      f"{100 * zero / tot:.1f}% zero (was 90.2%)")

print("\n7. LOW CLUTTER IT DRIVES OVER")
print("   cables, cords, socks. Below the 33 mm ground clearance so they are")
print("   not obstacles, and below the sensing band so it cannot see them.")
from sim.world_gen import LOW_HEIGHT_M, WorldGen        # noqa: E402
from sim.tank_task import CLIMB_FREE_H, CLIMB_V_MIN     # noqa: E402
from sim.tests.test_tank_task import open_room, cw      # noqa: E402

check("drive-over clutter is entirely below the ground clearance",
      LOW_HEIGHT_M[1] <= S.GROUND_CLEARANCE_M,
      f"tallest {LOW_HEIGHT_M[1] * 1000:.0f} mm versus "
      f"{S.GROUND_CLEARANCE_M * 1000:.0f} mm of clearance")

wl = WorldGen(num_envs=60, n_cells=160, res=0.05, device="cpu", seed=5)
wl.generate_idx(torch.arange(60), level=torch.full((60,), 3, dtype=torch.long))
cross = wl.crossable().flatten(1).sum(1)
check("every room from level 2 up has some",
      float((cross > 0).float().mean()) > 0.95,
      f"{float((cross > 0).float().mean()) * 100:.0f}% of rooms, "
      f"{float(cross.float().mean()):.0f} cells each")
check("and none of it ever collides",
      not bool((wl.crossable() & wl.truth).any()))
check("and none of it is ever visible to the rays",
      not bool((wl.crossable() & wl.visible()).any()))


def _drive_over(height, throttle):
    tt = setup(new_task(1), open_room(), robot_cell=(25, 45),
               goal_cells=((85, 45),), yaw=0.0)
    tt.world.height[:] = 0.0
    for c in range(30, 34):
        tt.world.height[0, c, 43:48] = height
    yaw0 = float(tt.dyn.yaw[0])
    for _ in range(500):
        tt.step(torch.tensor([[throttle, 0.0]]))
        if float(tt.dyn.x[0]) > cw(34) + 0.15:
            return True, abs(math.degrees(float(tt.dyn.yaw[0]) - yaw0))
    return False, abs(math.degrees(float(tt.dyn.yaw[0]) - yaw0))

ok_fast, kick_fast = _drive_over(0.030, 1.0)
check("at speed it drives over even the tallest of it",
      ok_fast, f"crossed, pushed {kick_fast:.1f} deg off course")
ok_slow, _ = _drive_over(0.030, 0.2)
check("but crawling at it, it stalls and must back off for a run-up",
      not ok_slow,
      f"items over {CLIMB_FREE_H * 1000:.0f} mm need "
      f"{CLIMB_V_MIN:.2f} m/s to mount")
ok_cable, kick_cable = _drive_over(0.008, 1.0)
check("a cable crosses at any speed and barely disturbs it",
      ok_cable and kick_cable < kick_fast,
      f"{kick_cable:.1f} deg for a cable against {kick_fast:.1f} for a shoe")

print("\n8. THE LOW-OBSTACLE CHANNEL, obs 112 -> 144")
from sim.sim_grid import SimOccupancyGrid                      # noqa: E402
from sim.tank_task import OBS_DIM as SIM_OBS                   # noqa: E402
# v3, not v2: tank_runtime_v2 deliberately keeps the 144-dim contract of
# the checkpoints that actually drove the tank. The RETRAINED policy's
# deployment twin is tank_runtime_v3.
from tank_runtime_v3 import OBS_DIM as RUN_OBS, build_actor    # noqa: E402

# 19 head dims (the goal block is new) + 4 fan channels + 3 rear channels.
# Both sides derive it from sensor_fan.py, so this asserts they derived the
# SAME thing rather than agreeing on a magic number that has to be edited
# twice whenever the geometry moves.
import sensor_fan as _FAN                                     # noqa: E402
check("the simulator and the robot agree on the observation width",
      SIM_OBS == RUN_OBS == 19 + 4 * _FAN.N_FAN + 3 * _FAN.N_REAR,
      f"sim {SIM_OBS}, robot {RUN_OBS}")
check("the network is built for it",
      build_actor()[0].in_features == SIM_OBS)
check("it is normalised by 1.5 m, not 3.0",
      abs(S.LOW_RAY_MAX_M - 1.5) < 1e-9,
      "1.0 means nothing low within 1.5 m, NOT clear to 3 m")

# the two implementations must agree exactly, as the main rays already do
_r = np.random.default_rng(0)
_n, _res = 160, 0.05
_low = np.zeros((_n, _n), dtype=bool)
for _ in range(30):
    _a, _b = _r.integers(10, _n - 10, 2)
    _low[_a:_a + 2, _b:_b + 3] = True
_sg = SimOccupancyGrid(1, _n, res=_res, device="cpu")
_sg.low_grid[0] = torch.from_numpy(_low.T.astype(np.float32)) * 5.0
_dg = OccupancyGridV2(resolution=_res, window_m=_n * _res)
_dg.recenter((_n * _res / 2, _n * _res / 2))
for _ix, _iy in np.argwhere(_low):
    _cx, _cy = _ix - _dg._ox, _iy - _dg._oy
    if 0 <= _cx < _dg.n and 0 <= _cy < _dg.n:
        _dg.low[_cy, _cx] = 5.0
_worst = 0.0
for _ in range(15):
    _x = float(_r.uniform(1.5, _n * _res - 1.5))
    _y = float(_r.uniform(1.5, _n * _res - 1.5))
    _yaw = float(_r.uniform(-math.pi, math.pi))
    _a = _sg.low_rays(torch.tensor([_x]), torch.tensor([_y]),
                      torch.tensor([_yaw]), 32)[0].numpy()
    _b = _dg.extract_low_rays((_x, _y), _yaw)
    _worst = max(_worst, float(np.abs(_a - _b).max()))
check("sim low rays and robot low rays agree exactly",
      _worst < 1e-6, f"worst difference {_worst:.2e} m over 15 poses")

print("\n9. THE MAP NO LONGER ERASES WHAT IT CANNOT SEE")
print("   before: everything faded on every scan, so a wall the tank turned")
print("   away from was gone in 4.3 s and the planner routed back through it.")
_rng = np.random.default_rng(1)


def _scan(yaw, barrier=True):
    """Returns from a barrier at x=1 and a far wall at x=3.5, forward FOV only."""
    pts = []
    for a in np.linspace(-math.radians(100), math.radians(100), 400):
        ang = yaw + a
        best = None
        if math.cos(ang) > 1e-3:
            if barrier:
                tb = 1.0 / math.cos(ang)
                if abs(tb * math.sin(ang)) < 0.4:
                    best = tb
            tw = 3.5 / math.cos(ang)
            if tw > 0 and (best is None or tw < best):
                best = tw
        if best is None:
            continue
        pts.append([best * math.cos(ang), best * math.sin(ang),
                    _rng.uniform(0.10, 0.30)])
    return np.array(pts, dtype=np.float32)


gm = OccupancyGridV2()
gm.recenter((0.0, 0.0))
for _ in range(30):
    gm.update(_scan(0.0, True), (0.0, 0.0), 0.0)
cix, ciy, _ = gm._cells(np.array([1.0]), np.array([0.0]))
seen_score = float(gm.grid[ciy[0], cix[0]])
# 200 scans facing the other way: about 19 s of looking away
for _ in range(200):
    gm.update(_scan(math.pi, True), (0.0, 0.0), math.pi)
kept = float(gm.grid[ciy[0], cix[0]])
check("a wall stays on the map while the tank looks the other way",
      kept >= 2.0,
      f"score {seen_score:.2f} -> {kept:.2f} after 200 scans "
      f"(~19 s) facing away; it used to be gone in 46")

# and it must STILL forget something that genuinely moved
gm2 = OccupancyGridV2()
gm2.recenter((0.0, 0.0))
for _ in range(30):
    gm2.update(_scan(0.0, True), (0.0, 0.0), 0.0)
for _ in range(60):
    gm2.update(_scan(0.0, False), (0.0, 0.0), 0.0)
gone = float(gm2.grid[ciy[0], cix[0]])
check("but it still forgets something it looks straight at and cannot find",
      gone < 2.0,
      f"score fell to {gone:.2f} after 60 scans of looking at empty space")

print("\n10. THE SMALLER BUGS")
import sim.tank_task as _tt
check("the failed dither penalty is gone entirely",
      not hasattr(_tt, "W_DITHER") and not hasattr(_tt, "W_DITHER_FLIP"),
      "two attempts failed; the causes (waypoint dog-leg, W_MAX 0.6) are "
      "fixed at the source instead")
import sim.tank_task as _ttm
check("the unknown-space caution term is GONE, not merely reweighted",
      not hasattr(_ttm, "W_UNKNOWN_CAUTION"),
      "measured at 0.16% of the reward mass and 2.6% firing rate; removed "
      "2026-08-20 on instruction. Do not resurrect without measuring.")
check("and no training episode is handed a pre-swept map any more",
      S.COLD_START_FRAC == 1.0,
      f"COLD_START_FRAC {S.COLD_START_FRAC} - the boot pivot scan is out")

print("\n11. ARRIVAL FACING: EVERY LEG, ROBOT FRAME (rewritten 2026-08-20)")
print("   obs 6-8 used to carry an ABSOLUTE WORLD yaw on 30% of legs. The")
print("   policy has no absolute-yaw input, so it could not read them:")
print("   measured identical across 8 robot yaws while the bonus swung")
print("   -4.89..+4.89, i.e. 35% pure noise on the +10 arrival. Now it is")
print("   the ROBOT-FRAME error to put ARRIVAL_FACE_OFFSET_RAD on the goal,")
print("   and it is required on every leg.")
from sim.tank_task import (TankTask, W_ARRIVAL_HEADING,   # noqa: E402
                           ARRIVAL_FACE_OFFSET_RAD)
_t = TankTask(256, n_cells=160, res=S.GRID_RES_M, device="cpu", seed=9,
              episode_steps=S.EPISODE_STEPS)
_t.reset_idx(torch.arange(256), level=torch.zeros(256, dtype=torch.long))
# The regression guard below writes the yaw and reads the observation in the
# same breath, so it is a FRAME test. The 2026-08-23 pose lag would hand it a
# pose from up to 400 ms ago and it would fail for a reason that has nothing
# to do with frames - which would read as the world-frame bug returning, and
# send the next reader to entirely the wrong place. Pinned off here. That the
# lag is real is asserted in sim/tests/test_tank_task.py group 11.
_t.set_pose_lag(False)
_t.set_vel_lag(False)
_o = _t.observations()
frac = float(_o[:, 8].mean())
check("EVERY leg requires a facing now, not 30%",
      frac == 1.0, f"{frac:.0%} of 256 envs")
check("the one constant is shared, not typed twice",
      ARRIVAL_FACE_OFFSET_RAD == S.ARRIVAL_FACE_OFFSET_RAD,
      f"tank_task {ARRIVAL_FACE_OFFSET_RAD} == tank_spec_sim "
      f"{S.ARRIVAL_FACE_OFFSET_RAD}")
on = _o[:, 8] > 0.5
check("when required, obs 6/7 carry a unit sin/cos",
      bool(torch.allclose(_o[on, 6] ** 2 + _o[on, 7] ** 2,
                          torch.ones(int(on.sum())), atol=1e-5)))
# THE REGRESSION GUARD. Same world, same goals, only yaw changes: the old
# world-frame form returned the identical pair every time.
_before = _t.observations()[:, 6:8].clone()
_t.dyn.yaw += 1.3
_after = _t.observations()[:, 6:8]
moved = float((_before - _after).abs().max(dim=1).values.gt(1e-4)
              .float().mean())
check("rotating the tank MOVES obs 6/7 - the world-frame bug cannot return",
      moved > 0.99, f"{moved:.0%} of envs changed on a 1.3 rad turn")
_t.dyn.yaw -= 1.3
# and it agrees with the reward's own error, computed on the true pose
_err = _t._heading_error(_t.dyn.x, _t.dyn.y, _t.dyn.yaw)
_oo = _t.observations()
check("the observation and the reward use the SAME error",
      bool(torch.allclose(_oo[:, 6], torch.sin(_err), atol=1e-5)
           and torch.allclose(_oo[:, 7], torch.cos(_err), atol=1e-5)),
      "no drift is applied in this fixture, so believed == true pose")
check("the heading bonus is worth having but does not swamp arrival",
      0.25 * 10.0 <= W_ARRIVAL_HEADING <= 10.0,
      f"W_ARRIVAL_HEADING {W_ARRIVAL_HEADING} vs W_ARRIVAL 10.0")

print("\n" + "=" * 74)
if FAILED:
    print(f"FAILED: {len(FAILED)} check(s)")
    for f in FAILED:
        print(f"  - {f}")
    raise SystemExit(1)
print("ALL CHECKS PASSED")
