"""test_runtime_v2.py - the deployed v2 stack against the sim it trained in.

Every check compares a DEPLOYED numpy implementation against the TORCH one the
policy actually trained against. Agreement by inspection is not evidence; the
old stack was verified this way to 4e-7 and it is why the sign and frame bugs
that did appear were in the plumbing rather than the maths.

    /mnt/ssd/tank_venv/bin/python test_runtime_v2.py
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ray_extractor_v2 import N_RAYS, OccupancyGridV2          # noqa: E402
from sim import tank_spec_sim as S                            # noqa: E402
from sim.sim_grid import SimOccupancyGrid                     # noqa: E402
from sim.tank_dynamics import TankDynamics                    # noqa: E402
from tank_runtime_v2 import (OBS_DIM, TankPolicyV2,           # noqa: E402
                             build_actor, cmd_to_wheels)

CK = []


def ck(name, cond, detail=""):
    CK.append((name, bool(cond), detail))


# ---------------------------------------------------------------- wheels
rng = np.random.RandomState(0)
dyn = TankDynamics(1, device="cpu")
worst = 0.0
for _ in range(400):
    v = float(rng.uniform(-0.4, 0.4))
    w = float(rng.uniform(-1.2, 1.2))
    tl, tr = dyn.cmd_to_wheels(torch.tensor([v]), torch.tensor([w]))
    dl, dr = cmd_to_wheels(v, w, track_width=float(dyn.track_width[0]),
                           wheel_max=float(dyn.wheel_max[0]))
    worst = max(worst, abs(dl - float(tl[0])), abs(dr - float(tr[0])))
# tolerance is 1e-5, not 1e-6: the sim runs float32 and the deployed path
# float64, so the two disagree in the last float32 digit. Observed worst is
# ~1.1e-6 rad/s against a wheel ceiling of 8.18, i.e. 1.3e-5 percent. A real
# sign or scale error would be orders of magnitude larger, so this still
# catches everything it needs to.
ck("cmd_to_wheels matches TankDynamics over 400 random (v, w)",
   worst < 1e-5, "worst %.2e rad/s (float32 vs float64)" % worst)

# saturation must scale BOTH wheels, preserving the differential
wl, wr = cmd_to_wheels(0.31, 0.6)
raw_l = (0.31 - 0.3 * S.TRACK_WIDTH_EFF_M) / S.WHEEL_RADIUS_M
raw_r = (0.31 + 0.3 * S.TRACK_WIDTH_EFF_M) / S.WHEEL_RADIUS_M
ck("saturation preserves the turn differential",
   abs((wr - wl) / (raw_r - raw_l) - min(wl, wr) / min(raw_l, raw_r)) < 1e-6,
   "ratio held")
ck("saturation respects the wheel ceiling",
   max(abs(wl), abs(wr)) <= S.WHEEL_MAX_RADPS + 1e-9,
   "peak %.4f vs %.4f" % (max(abs(wl), abs(wr)), S.WHEEL_MAX_RADPS))

# ---------------------------------------------------------------- EMA
# Drive the deployed EMA and the sim dynamics with the same action stream and
# require cmd_v / cmd_w - the values the policy SEES at idx 12,13 - to agree.
dyn2 = TankDynamics(1, device="cpu")
cmd_v = cmd_w = 0.0
worst_v = worst_w = 0.0
for _ in range(300):
    a0 = float(rng.uniform(-1, 1))
    a1 = float(rng.uniform(-1, 1))
    v_t = a0 * S.V_MAX if a0 >= 0 else a0 * abs(S.V_MIN)
    w_t = a1 * S.W_MAX
    cmd_v = S.CMD_EMA * cmd_v + (1 - S.CMD_EMA) * v_t
    cmd_w = S.CMD_EMA * cmd_w + (1 - S.CMD_EMA) * w_t
    dyn2.step(torch.tensor([v_t]), torch.tensor([w_t]))
    worst_v = max(worst_v, abs(cmd_v - float(dyn2.cmd_v[0])))
    worst_w = max(worst_w, abs(cmd_w - float(dyn2.cmd_w[0])))
ck("EMA state matches TankDynamics over 300 steps",
   worst_v < 1e-6 and worst_w < 1e-6,
   "worst dv %.2e  dw %.2e" % (worst_v, worst_w))

# ---------------------------------------------------------------- obs layout
# The v2_* / v2b_* files are the PRE-low-channel generation: 112-dim
# actors, which cannot load into this 144-dim runtime. The "_FINAL" name is
# misleading - the 2026-08-18 run directory is newer, and its checkpoints
# are the 144-dim contract this file tests. (All of them are superseded for
# DEPLOYMENT by CLAUDE.md 11.7; this is only about keeping the v2 reference
# suite honest instead of silently red.)
ckpt = "checkpoints/2026-08-18_23-05-45/model_1999.pt"
pol = TankPolicyV2(ckpt) if os.path.exists(ckpt) else None
if pol is None:
    ck("checkpoint present", False, ckpt)
else:
    ck("actor loads strict from the real checkpoint", True, ckpt)

    rays = np.linspace(0.4, 3.0, N_RAYS).astype(np.float32)
    valid = (np.arange(N_RAYS) % 3 != 0)
    pol.reset()
    pol.push_scan(rays, valid)
    first = pol.rays_n.copy()
    pol.push_scan(rays * 0.5, valid)

    o = pol.build_obs((1.0, 2.0, 0.0), [(1.5, 2.0), (2.2, 2.0)], 0.2, 0.1)
    ck("obs is 112 float32", o.shape == (OBS_DIM,) and o.dtype == np.float32)
    ck("idx 0 waypoint 1 distance / 3.0", abs(o[0] - 0.5 / 3.0) < 1e-6, "%.5f" % o[0])
    ck("idx 1,2 bearing dead ahead -> sin 0, cos 1",
       abs(o[1]) < 1e-6 and abs(o[2] - 1.0) < 1e-6)
    ck("idx 3 waypoint 2 distance / 3.0", abs(o[3] - 1.2 / 3.0) < 1e-6, "%.5f" % o[3])
    ck("idx 8 heading flag off by default", o[8] == 0.0)
    ck("idx 10 v / V_MAX", abs(o[10] - 0.2 / S.V_MAX) < 1e-6)
    ck("idx 11 w / W_MAX", abs(o[11] - 0.1 / S.W_MAX) < 1e-6)
    ck("idx 16..47 are the LATEST refresh, normalised",
       np.allclose(o[16:48], np.clip(rays * 0.5 / S.RAY_MAX_M, 0, 1), atol=1e-6))
    ck("idx 48..79 are the validity flags",
       np.allclose(o[48:80], valid.astype(np.float32)))
    ck("idx 80..111 are the PREVIOUS refresh, not the latest",
       np.allclose(o[80:112], first, atol=1e-6))

    # bearing sign: a waypoint to the LEFT must read positive sin (CCW+)
    ol = pol.build_obs((0.0, 0.0, 0.0), [(0.0, 1.0), (0.0, 2.0)], 0.0, 0.0)
    ck("waypoint to the left gives sin(bearing) > 0 (CCW positive)",
       ol[1] > 0.99, "%.4f" % ol[1])
    oy = pol.build_obs((0.0, 0.0, math.pi / 2), [(0.0, 1.0), (0.0, 2.0)], 0.0, 0.0)
    ck("same waypoint with yaw rotated onto it reads dead ahead",
       abs(oy[1]) < 1e-6 and oy[2] > 0.99)

    # ordering: the observation must carry the PREVIOUS action and the EMA
    # state as it stood BEFORE this step's action was folded in.
    pol.reset()
    pol.push_scan(rays, valid)
    o1 = pol.build_obs((0, 0, 0), [(1, 0), (2, 0)], 0.0, 0.0)
    ck("boot: idx 12,13 and 14,15 are zero",
       np.allclose(o1[12:16], 0.0))
    v1, w1 = pol.step((0, 0, 0), [(1, 0), (2, 0)], 0.0, 0.0)
    o2 = pol.build_obs((0, 0, 0), [(1, 0), (2, 0)], 0.0, 0.0)
    ck("after one step idx 12 carries the post-EMA cmd_v",
       abs(o2[12] - v1 / S.V_MAX) < 1e-6, "%.6f" % o2[12])
    ck("after one step idx 14,15 carry that step's action",
       np.allclose(o2[14:16], pol.prev_action, atol=1e-6))
    ck("EMA moves only 20% toward target on the first step",
       abs(v1) <= abs(S.V_MAX) * 0.2 + 1e-6, "cmd_v %.5f" % v1)

    # determinism
    pol.reset(); pol.push_scan(rays, valid)
    a_1 = pol.act(pol.build_obs((0, 0, 0), [(1, 0), (2, 0)], 0.0, 0.0))
    pol.reset(); pol.push_scan(rays, valid)
    a_2 = pol.act(pol.build_obs((0, 0, 0), [(1, 0), (2, 0)], 0.0, 0.0))
    ck("policy is deterministic", np.allclose(a_1, a_2), str(np.round(a_1, 5)))
    ck("action is inside [-1, 1]", np.all(np.abs(a_1) <= 1.0))

# ------------------------------------------------- rays: deployed vs sim
# Same occupancy written into both grids, same pose, compare ray for ray.
sim_g = SimOccupancyGrid(1, n_cells=160, res=0.05, origin_x=-4.0, origin_y=-4.0,
                         device="cpu")
dep_g = OccupancyGridV2(resolution=0.05, window_m=8.0)
dep_g.recenter((0.0, 0.0))

occ_pts = []
for t in np.arange(-2.0, 2.0, 0.02):
    occ_pts.append((2.0, t))                 # wall at x = +2
    occ_pts.append((t, -1.5))                # wall at y = -1.5
for (wx, wy) in occ_pts:
    ix, iy = int(math.floor(wx / 0.05)) - dep_g._ox, int(math.floor(wy / 0.05)) - dep_g._oy
    if 0 <= ix < dep_g.n and 0 <= iy < dep_g.n:
        dep_g.grid[iy, ix] = 5.0
    six = int(math.floor((wx - (-4.0)) / 0.05))
    siy = int(math.floor((wy - (-4.0)) / 0.05))
    if 0 <= six < 160 and 0 <= siy < 160:
        sim_g.grid[0, siy, six] = 5.0
dep_g.observed[:] = True
sim_g.observed[:] = True

worst_r = 0.0
for yaw in (0.0, 0.7, -1.3, 2.9):
    for (rx, ry) in ((0.0, 0.0), (0.5, -0.4), (-0.9, 0.3)):
        d_s, v_s = sim_g.rays(torch.tensor([rx]), torch.tensor([ry]),
                              torch.tensor([yaw]), N_RAYS)
        d_d, v_d = dep_g.extract_rays_v2((rx, ry), yaw, N_RAYS)
        worst_r = max(worst_r, float(np.abs(d_d - d_s[0].numpy()).max()))
        if not np.array_equal(v_d, v_s[0].numpy()):
            worst_r = 99.0
ck("32 rays match sim_grid.rays() over 12 poses",
   worst_r < 1e-6, "worst %.2e m" % worst_r)

# validity must distinguish "clear to 3 m" from "never looked"
dep_g.observed[:] = False
_, v_none = dep_g.extract_rays_v2((0.0, 0.0), 0.0, N_RAYS)
d_any, v_any = dep_g.extract_rays_v2((0.0, 0.0), 0.0, N_RAYS)
ck("unobserved space: rays that miss are INVALID",
   not v_none[(d_any >= 3.0)].any(), "%d valid of %d" % (v_none.sum(), N_RAYS))
ck("unobserved space: rays that HIT are still valid",
   v_none[d_any < 3.0].all() if (d_any < 3.0).any() else True)

print()
n = 0
for name, ok, detail in CK:
    print("  %s  %-58s %s" % ("PASS" if ok else "FAIL", name, detail))
    n += ok
print("\n  %d/%d checks passed\n" % (n, len(CK)))
sys.exit(0 if n == len(CK) else 1)
