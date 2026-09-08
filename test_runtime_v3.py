"""test_runtime_v3.py - the deployed v3 runtime must agree with the sim.

The whole retrain rests on one claim: what the robot feeds the network is
what the simulator fed it during training. Two independent implementations
now build that vector - `sim/tank_task.py::observations` (batched torch) and
`tank_runtime_v3.py::build_obs` (numpy, on the Jetson) - so this file makes
them prove it on the same scene, element by element.

It also pins the three properties the fan change is FOR, and the decimation:

  1. observation parity, every one of the OBS_DIM dims
  2. the ray angle table is the same object on both sides, and the fan
     really does span the front FAN_DEG with the rear sectors behind
  3. the EMA advances per BODY step while the network runs once per
     POLICY step - a mismatch here is a sim-to-real gap in the one filter
     the policy sees itself through
  4. loading a v2 (144-dim) checkpoint fails LOUDLY rather than half-loading

    /mnt/ssd/tank_venv/bin/python test_runtime_v3.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sensor_fan as FAN                                    # noqa: E402
from sim import tank_spec_sim as S                          # noqa: E402
from sim.tank_task import OBS_DIM as SIM_OBS_DIM            # noqa: E402
from sim.tank_task import TankTask                          # noqa: E402
import tank_runtime_v3 as RT                                # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}"
          + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


# --------------------------------------------------------------------------
# 1. the contract constants agree
# --------------------------------------------------------------------------

def test_contract():
    print("\n1. both sides derive the SAME layout from sensor_fan")
    # The number is derived on both sides; asserting the FORMULA as well
    # as the value is what keeps a geometry change from needing a hand edit
    # in two files that could disagree.
    check("OBS_DIM agrees, and matches the layout formula",
          RT.OBS_DIM == SIM_OBS_DIM
          == 19 + 4 * FAN.N_FAN + 3 * FAN.N_REAR,
          f"runtime {RT.OBS_DIM}, sim {SIM_OBS_DIM}")
    from sim.tank_task import (O_RAY, O_VALID, O_PREV, O_LOW, O_REAR,
                               O_REAR_VALID, O_REAR_LOW)
    check("every block offset agrees",
          (RT.O_RAY, RT.O_VALID, RT.O_PREV, RT.O_LOW, RT.O_REAR,
           RT.O_REAR_VALID, RT.O_REAR_LOW)
          == (O_RAY, O_VALID, O_PREV, O_LOW, O_REAR, O_REAR_VALID,
              O_REAR_LOW))
    ang = RT.RAY_ANGLES
    check("the runtime casts the shared angle table",
          np.allclose(ang, np.asarray(FAN.all_angles_rad(), dtype=np.float32)))
    fan_deg = np.degrees(ang[:RT.N_FAN])
    half = 0.5 * FAN.FAN_DEG
    check(f"the fan spans the front {FAN.FAN_DEG:.0f} deg, index 0 "
          f"rightmost, advancing CCW",
          fan_deg.min() > -half and fan_deg.max() < half
          and fan_deg[0] < 0 < fan_deg[-1]
          and bool(np.all(np.diff(fan_deg) > 0)),
          f"{fan_deg.min():.2f} .. {fan_deg.max():.2f} deg")
    rear_deg = np.degrees(ang[RT.N_FAN:])
    check(f"and all {RT.N_REAR} rear sectors point behind the fan",
          bool(np.all(np.abs(rear_deg) >= half - 1e-6)),
          f"{[round(float(a), 1) for a in rear_deg]}")


# --------------------------------------------------------------------------
# 2. observation parity against the simulator
# --------------------------------------------------------------------------

class _FakeNet:
    """The parity checks are about the OBSERVATION, so the network is a
    stub. Returning a fixed action also keeps prev_action deterministic."""

    def __call__(self, t):
        return torch.tensor([[0.37, -0.21]], dtype=torch.float32)


def _parity_once(mode: str) -> None:
    """Build ONE scene and compare the two implementations, in `mode`.

    PARAMETERISED BY MODE, 2026-09-07. This ran only with the gimbal OFF, so
    the 263-dim contract phase A trains had NEVER been compared between the
    two sides - HANDOFF_GIMBAL section 0 called that "THE ONE THING THAT MUST
    HAPPEN BEFORE THE RETRAIN". It got sharper the day the simulator's gimbal
    observation grew a transport delay: if the runtime builds those five dims
    differently the deployed policy reads garbage there and nothing catches
    it, which is CLAUDE.md section 22 on the exact contract about to be
    trained.

    `_reload_for_tests` reloads the spec, the task AND the runtime twin in
    import order, because each derives its width at import.
    """
    TTmod = S._reload_for_tests(mode)
    RTm = sys.modules["tank_runtime_v3"]
    tag = "2" if mode == "off" else "2b"
    print(f"\n{tag}. gimbal {mode}: the runtime's {RTm.OBS_DIM} dims match "
          f"the simulator's, element by element")
    torch.manual_seed(5)
    nc = 100
    res = 0.05
    t = TTmod.TankTask(1, n_cells=nc, res=res, seed=3)

    occ = torch.ones((nc, nc), dtype=torch.bool)
    occ[10:90, 10:90] = False
    occ[60:64, 30:70] = True                       # a slab to hit
    o3 = occ.unsqueeze(0)
    t.world.static = o3.clone()
    t.world.truth = o3.clone()
    t.world.map = o3.clone()
    t.world.dyn_on[:] = False
    t.world.room[:] = torch.tensor([10, 10, 89, 89], dtype=torch.long)

    t.dyn.x[:], t.dyn.y[:], t.dyn.yaw[:] = 1.63, 2.27, 0.41
    t.dyn.v[:], t.dyn.w[:] = 0.19, -0.33
    t.dyn.cmd_v[:], t.dyn.cmd_w[:] = 0.21, -0.29
    t.prev_action[:, 0], t.prev_action[:, 1] = 0.37, -0.21
    for d in (t.drift_x, t.drift_y, t.drift_yaw):
        d[:] = 0.0
    t.ray_noise_std = 0.0
    t.delay[:] = 0

    t.goals[:, 0, 0], t.goals[:, 0, 1] = 3.55, 2.90
    t.n_goals[:] = 1
    t.goal_i[:] = 0
    t.req_flag[:] = 1.0                  # required on every leg since 08-20
    t.wp_final[:] = True
    t.wp[:, 0, 0], t.wp[:, 0, 1] = 2.10, 2.44
    t.wp[:, 1, 0], t.wp[:, 1, 1] = 2.71, 2.83

    idx = torch.arange(1)
    t.grid.reset_idx(idx)
    t.grid.prefill(t.world.truth.transpose(-2, -1), t.dyn.x, t.dyn.y,
                   t.dyn.yaw, scans=6,
                   env_mask=torch.ones(1, dtype=torch.bool))
    if S.GIMBAL_ENABLED:
        # DRIVE THE SWEEP, so the true angle and the believed one DIFFER.
        # With a parked gimbal they are equal, and this group would then pass
        # while the runtime read the TRUE angle instead of the late one.
        # Mutation-tested: that is exactly what happened on the first
        # version, and a parity check that cannot see the delay is not
        # checking the contract that is about to be trained.
        t.set_gimbal_lag(True)
        t.gimbal_obs_lag[:] = 3
        t.gimbal_cmd_lag[:] = 0
        t.prime_gimbal_rings()
        for _ in range(10):
            t._gimbal_step(torch.zeros(1, TTmod.N_ACT))

    t._sense()
    sim_obs = t.observations()[0].numpy()

    # Hand the runtime the SAME sensor frames, in metres, and the same pose
    rt = RTm.TankPolicyV3.__new__(RTm.TankPolicyV3)
    rt.device = "cpu"
    rt.net = _FakeNet()
    rt.reset()
    rt.cmd_v = float(t.dyn.cmd_v[0])
    rt.cmd_w = float(t.dyn.cmd_w[0])
    rt.prev_action = t.prev_action[0].numpy().copy()
    rt.push_scan((t.prev_rays[0] * S.RAY_MAX_M).numpy(),
                 t.valid[0].numpy(),
                 (t.low[0] * S.LOW_RAY_MAX_M).numpy())
    rt.push_scan((t.rays[0] * S.RAY_MAX_M).numpy(),
                 t.valid[0].numpy(),
                 (t.low[0] * S.LOW_RAY_MAX_M).numpy())

    # THE PARITY CONTRACT, and it moved on 2026-08-23. The deployment
    # runtime is handed whatever the robot's sensors report and builds the
    # vector from that - it applies no delay of its own, because on the
    # robot the delay is physical: FAST-LIO's pose is late and the encoder
    # velocities are late. The SIMULATOR has ground truth, so it has to
    # manufacture the same lateness, which is what believed_pose() and
    # believed_vel() are. Comparing the runtime against the sim's TRUE
    # pose would be comparing it against something the robot never sees.
    bx, by, byaw = t.believed_pose()
    bv, bw = t.believed_vel()
    if S.GIMBAL_ENABLED:
        # THE LATE ANGLES, for the same reason the pose and velocity are late.
        # On the robot `push_gimbal` is handed the last frame the driver
        # received and the board reports every 55.7 ms (measured 2026-09-07),
        # so the runtime applies no delay of its own and the simulator has to
        # manufacture it. Comparing against the sim's TRUE gimbal angle would
        # be comparing the runtime against something the robot never sees.
        gp, gt, gpr, gtr = t.believed_gimbal()
        rt.push_gimbal(float(gp[0]), float(gt[0]),
                       float(gpr[0]), float(gtr[0]))
    pose = (float(bx[0]), float(by[0]), float(byaw[0]))
    wps = [(float(t.wp[0, 0, 0]), float(t.wp[0, 0, 1])),
           (float(t.wp[0, 1, 0]), float(t.wp[0, 1, 1]))]
    goal = (float(t.goals[0, 0, 0]), float(t.goals[0, 0, 1]))
    rt_obs = rt.build_obs(pose, wps, goal, float(bv[0]),
                          float(bw[0]), is_final=True,
                          require_heading=True)

    diff = np.abs(rt_obs - sim_obs)
    worst = int(diff.argmax())
    check(f"gimbal {mode}: every one of the {RTm.OBS_DIM} dims agrees "
          f"to 1e-6",
          float(diff.max()) < 1e-6,
          f"worst dim {worst} by {float(diff.max()):.2e} "
          f"(runtime {rt_obs[worst]:.6f}, sim {sim_obs[worst]:.6f})")

    # and the scene is not degenerate - a vector of zeros would "agree" too
    check("the scene actually exercises the vector",
          float(np.abs(sim_obs).max()) > 0.5
          and float(sim_obs[RTm.O_RAY:RTm.O_VALID].min()) < 0.9
          and float(sim_obs[RTm.O_VALID:RTm.O_PREV].sum()) > 0,
          f"min fan ray {float(sim_obs[RTm.O_RAY:RTm.O_VALID].min()):.3f}, "
          f"valid {float(sim_obs[RTm.O_VALID:RTm.O_PREV].mean()):.2f}")

    # goal block, checked by hand against the geometry
    gb = math.atan2(goal[1] - pose[1], goal[0] - pose[0]) - pose[2]
    check("the goal block carries the true goal distance and bearing",
          abs(rt_obs[10] - min(math.hypot(goal[0] - pose[0],
                                          goal[1] - pose[1])
                               / S.RAY_MAX_M, 1.0)) < 1e-6
          and abs(rt_obs[11] - math.sin(gb)) < 1e-6
          and abs(rt_obs[12] - math.cos(gb)) < 1e-6)



def test_obs_parity():
    """Both contracts: the 258-dim one that model_4000 loads and the 263-dim
    one phase A trains. Ends back in `off`, which is what the rest of this
    file was imported under."""
    for mode in ("off", "scripted"):
        _parity_once(mode)
    S._reload_for_tests("off")


# --------------------------------------------------------------------------
# 3. decimation: network at 12.5 Hz, EMA at 50 Hz
# --------------------------------------------------------------------------

class _CountingNet:
    def __init__(self):
        self.calls = 0

    def __call__(self, t):
        self.calls += 1
        return torch.tensor([[1.0, 0.0]], dtype=torch.float32)


def test_decimation():
    print("\n3. the network runs at 12.5 Hz, the EMA at 50 Hz")
    rt = RT.TankPolicyV3.__new__(RT.TankPolicyV3)
    rt.device = "cpu"
    net = _CountingNet()
    rt.net = net
    rt.reset()

    pose = (0.0, 0.0, 0.0)
    wps = [(1.0, 0.0), (2.0, 0.0)]
    goal = (3.0, 0.0)
    cmds = []
    for _ in range(S.POLICY_DECIM * 3):
        cmds.append(rt.step(pose, wps, goal, 0.0, 0.0)[0])

    check(f"{S.POLICY_DECIM * 3} body steps ran the network exactly 3 times",
          net.calls == 3, f"{net.calls} calls")
    check("but the EMA advanced on every body step",
          all(b > a for a, b in zip(cmds, cmds[1:])),
          f"cmd_v {cmds[0]:.4f} -> {cmds[-1]:.4f}")

    # the EMA must match the simulator's own filter exactly
    want = 0.0
    for _ in range(S.POLICY_DECIM * 3):
        want = S.CMD_EMA * want + (1.0 - S.CMD_EMA) * S.V_MAX
    # 1e-7, not 1e-9: V_MAX arrives through float32 tensors on the sim side
    # and python floats here, so the two accumulate a few ulps apart. That
    # is round-off, not a filter mismatch.
    check("and it lands where the sim's per-body-step EMA does",
          abs(cmds[-1] - want) < 1e-7, f"{cmds[-1]:.9f} vs {want:.9f}")


# --------------------------------------------------------------------------
# 4. a v2 checkpoint must not silently load
# --------------------------------------------------------------------------

def test_v2_ckpt_rejected():
    print("\n4. a 144-dim v2 checkpoint fails loudly, never half-loads")
    import tempfile
    from torch import nn
    old = nn.Sequential(nn.Linear(144, 128), nn.ELU(),
                        nn.Linear(128, 128), nn.ELU(),
                        nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 2))
    sd = {f"actor.{k}": v for k, v in old.state_dict().items()}
    path = os.path.join(tempfile.gettempdir(), "_v2_fake_ckpt.pt")
    torch.save({"model_state_dict": sd}, path)
    try:
        RT.load_actor(path)
        check("loading a v2 checkpoint into the v3 runtime raises", False,
              "it loaded silently")
    except Exception as e:
        check("loading a v2 checkpoint into the v3 runtime raises",
              True, f"{type(e).__name__}")
    finally:
        os.remove(path)


# --------------------------------------------------------------------------
# 5. TIME-AWARE decimation: what a LATE loop does
# --------------------------------------------------------------------------

def test_time_aware():
    print("\n5. a late loop gets fewer decisions, not stretched ones")

    def fresh():
        rt = RT.TankPolicyV3.__new__(RT.TankPolicyV3)
        rt.device = "cpu"
        rt.net = _CountingNet()
        rt.reset()
        return rt

    pose, wps, goal = (0.0, 0.0, 0.0), [(1.0, 0.0), (2.0, 0.0)], (3.0, 0.0)

    # 1. WITHOUT dt nothing changes. This is the compatibility guarantee:
    #    every existing caller keeps the count-based behaviour it had.
    a = fresh()
    for _ in range(S.POLICY_DECIM * 5):
        a.step(pose, wps, goal, 0.0, 0.0)
    check("with no dt the decimation is still by call count, unchanged",
          a.net.calls == 5, f"{a.net.calls} calls in {S.POLICY_DECIM*5} steps")

    # 2. At exactly CONTROL_DT the two paths must agree to the bit, or the
    #    change is a silent behaviour edit rather than a late-loop fix.
    b, c = fresh(), fresh()
    for _ in range(S.POLICY_DECIM * 5):
        b.step(pose, wps, goal, 0.0, 0.0)
        c.step(pose, wps, goal, 0.0, 0.0, dt=S.CONTROL_DT)
    check("at exactly CONTROL_DT the timed path reproduces the counted one",
          b.net.calls == c.net.calls
          and abs(b.cmd_v - c.cmd_v) < 1e-9
          and abs(b.cmd_w - c.cmd_w) < 1e-9,
          f"{b.net.calls} vs {c.net.calls} calls, "
          f"cmd_v {b.cmd_v:.9f} vs {c.cmd_v:.9f}")

    # 3. THE POINT. A loop running at a quarter speed must not hold one
    #    decision four times as long. Measured on the robot, 4 late calls
    #    held a decision 160-450 ms against a trained 80.
    slow_dt = 4 * S.CONTROL_DT                       # 80 ms per call
    d = fresh()
    for _ in range(8):
        d.step(pose, wps, goal, 0.0, 0.0, dt=slow_dt)
    check("a 4x slow loop decides every 80 ms of WALL time, not every 4 "
          "calls",
          d.net.calls == 8,
          f"{d.net.calls} decisions in 8 calls at {slow_dt*1000:.0f} ms each")

    e = fresh()
    for _ in range(8):
        e.step(pose, wps, goal, 0.0, 0.0)             # same calls, no dt
    check("the same 8 calls WITHOUT dt would have held only 2 decisions "
          "over 640 ms - that is the bug",
          e.net.calls == 2, f"{e.net.calls} decisions")

    # 4. The EMA must follow the same trajectory in TIME regardless of how
    #    the loop is chopped up. Two runs over the same 400 ms.
    f = fresh()
    for _ in range(20):
        f.step(pose, wps, goal, 0.0, 0.0, dt=S.CONTROL_DT)      # 20 x 20 ms
    g = fresh()
    for _ in range(5):
        g.step(pose, wps, goal, 0.0, 0.0, dt=4 * S.CONTROL_DT)  # 5 x 80 ms
    check("400 ms of command filtering lands in the same place whether the "
          "loop ran 20 steps or 5",
          abs(f.cmd_v - g.cmd_v) < 0.02,
          f"{f.cmd_v:.4f} vs {g.cmd_v:.4f} m/s")

    # 5. A pathological stall must not snap the command straight to target.
    h = fresh()
    h.step(pose, wps, goal, 0.0, 0.0, dt=S.CONTROL_DT)
    before = h.cmd_v
    h.step(pose, wps, goal, 0.0, 0.0, dt=5.0)        # a 5 second stall
    check("a 5 s stall is clamped, not snapped straight to the target",
          h.cmd_v < S.V_MAX * 0.9999 and h.cmd_v > before,
          f"cmd_v {before:.4f} -> {h.cmd_v:.4f}, target {S.V_MAX:.4f}")
    check("and the clamp is bounded, so the filter cannot run backwards on "
          "a negative or zero dt",
          fresh().step(pose, wps, goal, 0.0, 0.0, dt=-1.0)[0] >= 0.0)


def main():
    print("=" * 74)
    print("tank_runtime_v3 - deployed observation vs the simulator's")
    print("=" * 74)
    test_contract()
    test_obs_parity()
    test_decimation()
    test_v2_ckpt_rejected()
    test_time_aware()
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
