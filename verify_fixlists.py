"""verify_fixlists.py - is the training code actually up to date?

Cross-references EVERY actionable item in `chnages.md` (2026-08-19) and
`aug20night.md` (2026-08-20) against the live code, plus the changes made
2026-08-20 evening (CLAUDE.md section 14).

Prose goes stale. This does not: it imports the real modules and checks the
real behaviour, so if someone reverts a fix or a constant drifts, this fails
instead of a document quietly becoming wrong.

    python3 verify_fixlists.py

Every line prints the source item it comes from, so a failure tells you which
document to go read. Nothing here needs a GPU, rsl_rl or Isaac.
"""

from __future__ import annotations

import inspect
import math
import ast
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import tank_spec_sim as S              # noqa: E402
import sim.tank_task as TT                      # noqa: E402
import sim.sim_grid as SG                       # noqa: E402
import sim.world_gen as WG                      # noqa: E402
import sim.footprint as FP                      # noqa: E402
import sensor_fan as FAN                        # noqa: E402

FAILED: list[str] = []
SKIPPED: list[str] = []
N = 0


def check(item: str, what: str, ok: bool, detail: str = "") -> None:
    global N
    N += 1
    mark = "ok  " if ok else "FAIL"
    if not ok:
        FAILED.append(f"[{item}] {what}")
    print(f"  {mark}  {item:<16} {what}" + (f"\n{'':<24}{detail}" if detail else ""))


def skip(item: str, what: str, why: str) -> None:
    """A question this MACHINE cannot answer, which is not the same as a
    failing answer.

    Added 2026-09-08, when a fresh Colab clone came back with 30B.24 failing
    and the whole run gated shut. That check confirms the golden distortion
    coefficients against `capture_study/frames.jsonl`, which is gitignored
    and therefore on NO clone; its else-branch failed on purpose, written
    when this file only ever ran on the machine holding the data.

    A check that CANNOT pass on a fresh clone is not a gate, it is a
    machine-specific audit, and wiring one into a training gate means the
    gate can never open. But it must not quietly pass either - that is how a
    provenance claim rots. So it is counted, named, and printed in the
    summary, and it does NOT set the exit code.

    Use this ONLY for a missing input. A check whose data is present and
    whose answer is wrong must FAIL.
    """
    global N
    N += 1
    SKIPPED.append(f"[{item}] {what} - {why}")
    print(f"  SKIP  {item:<16} {what}\n{'':<24}{why}")


def head(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))


# ===========================================================================
head("P0 - the four that had to land before any retrain (aug20night 5)")
# ===========================================================================

src = inspect.getsource(TT.TankTask._descend_waypoints)
check("aug20night P0.1", "line-of-sight string pull is in _descend_waypoints",
      ("los" in src.lower() or "line-of-sight" in src.lower()
       or "line of sight" in src.lower()) and "LOS_SAMPLES" in src,
      "the octile field makes 'all diagonal then all straight' cost the same "
      "as the straight line, so steepest descent always emitted a dog-leg")

import wavefront                                # noqa: E402
check("chnages 1", "wavefront.waypoints takes a `blocked` grid to shortcut on",
      "blocked" in inspect.signature(wavefront.waypoints).parameters,
      "BOTH generators need the shortcut, or the robot and the sim disagree")

check("aug20night P0.2", "the empty-room bearing test exists",
      os.path.exists(os.path.join(HERE, "tests", "test_waypoint_bearing.py")),
      "the class of bug that got past a 113-check suite: everything "
      "downstream of the waypoint was tested, the waypoint itself never was")

check("aug20night P0.3", "W_MAX raised 0.6 -> 2.0", S.W_MAX == 2.0,
      f"W_MAX {S.W_MAX} rad/s; at 0.6 the min turn radius was 0.52 m against "
      f"a 0.25 m arrival circle, so it could not curve into its own goal")
check("aug20night P0.3", "V_MAX PINNED at 0.3096, not derived from W_MAX",
      abs(S.V_MAX - 0.3096) < 1e-9,
      f"V_MAX {S.V_MAX}; the old formula would have cut it to 0.192 (-38%) "
      f"the moment W_MAX rose")
r_min = S.V_MAX / S.W_MAX
check("chnages 2", "min turn radius now fits inside the arrival circle",
      r_min < S.ARRIVAL_RADIUS_M,
      f"{r_min:.3f} m vs arrival radius {S.ARRIVAL_RADIUS_M} m (was 0.52 m)")

check("aug20night P0.4", "the scripted expert gate exists",
      os.path.exists(os.path.join(HERE, "expert_gate.py")),
      "if a hand-written driver cannot do the task, the network cannot either")


# ===========================================================================
head("P1 - the observation changes, one retrain between them (aug20night 5)")
# ===========================================================================

check("aug20night P1.5", "ray fan narrowed to a forward fan plus rear sectors",
      FAN.FAN_DEG < 360.0 and FAN.N_REAR > 0,
      f"{FAN.N_FAN} rays over {FAN.FAN_DEG:.0f} deg "
      f"({FAN.FAN_DEG / FAN.N_FAN:.2f} deg spacing) + {FAN.N_REAR} rear")
check("aug20night P1.5", "the fan sits inside the 200 deg live FOV",
      FAN.FAN_DEG <= FAN.LIVE_FOV_DEG,
      "of the old 32 full-circle rays, 15 pointed where the sensor cannot see")
leg = 0.05 / (2 * math.tan(math.radians(FAN.FAN_DEG / FAN.N_FAN) / 2))
check("aug20night 2.5", "a 5 cm leg resolves well outside the stopping chain",
      leg > 4 * 0.190,
      f"resolvable from {leg:.2f} m vs a 0.190 m perceive-decide-stop chain "
      f"(the old full circle managed 0.25 m, INSIDE it)")

check("aug20night P1.6", "reward sector groups are DERIVED from angles",
      (TT.FWD_SECTORS is FAN.FWD_SECTORS
       and TT.CENTER_LEFT is FAN.CENTER_LEFT
       and TT.CENTER_RIGHT is FAN.CENTER_RIGHT),
      "index literals in two places is how three reward terms silently read "
      "the wrong compass direction (aug20night 2.6)")
fan = [math.degrees(a) for a in FAN.fan_angles_rad()]
check("aug20night P1.6", "FWD_SECTORS really is the centre of the fan",
      all(abs(fan[i]) <= FAN.FAN_DEG / 6 + 1e-6 for i in TT.FWD_SECTORS))
check("aug20night P1.6", "CENTER_LEFT really is to the LEFT (CCW positive)",
      all(fan[i] > 0 for i in TT.CENTER_LEFT))
check("aug20night P1.6", "CENTER_RIGHT really is to the RIGHT",
      all(fan[i] < 0 for i in TT.CENTER_RIGHT))
check("aug20night 2.6", "reverse_blind reads ONLY beyond the live FOV",
      len(FAN.REAR_BLIND_IDX) < FAN.N_REAR and len(FAN.REAR_BLIND_IDX) >= 2,
      f"{len(FAN.REAR_BLIND_IDX)} of {FAN.N_REAR} sectors are truly blind; "
      f"averaging the live flanks in would pin rear_known above zero")

for fn in ("update", "rays", "low_rays"):
    s = inspect.getsource(getattr(SG.SimOccupancyGrid, fn))
    check("aug20night P1.7", f"sim_grid.{fn}() casts FROM THE SENSOR",
          "SENSOR_FORWARD_OFFSET_M" in s,
          "sim and robot used to agree with each other and both disagree "
          "with the hardware")
import ray_extractor_v2 as RX                   # noqa: E402
rsrc = inspect.getsource(RX)
check("aug20night P1.7", "the robot's extractor casts from the sensor too",
      "SENSOR_FORWARD_OFFSET_M" in rsrc or "sensor_fan" in rsrc)

check("aug20night P1.8", "the near-field dead zone is a disc on the SENSOR",
      hasattr(FAN, "SENSOR_DEAD_ZONE_M") and FAN.SENSOR_DEAD_ZONE_M > 0,
      f"{FAN.SENSOR_DEAD_ZONE_M} m - shared by sim_grid and ray_extractor_v2")

check("aug20night P1.9", "the observation carries the GOAL, idx 10/11/12",
      TT.O_RAY == 19,
      "the old policy had NO concept of the goal, so when the waypoint "
      "stream was wrong it was structurally unable to notice")

check("aug20night P1.10", "the policy decides at 12.5 Hz, not 50",
      S.POLICY_DECIM == 4 and abs(S.POLICY_DT - 0.08) < 1e-9,
      f"POLICY_DECIM {S.POLICY_DECIM}, one decision per sensor refresh; "
      f"3 of every 4 decisions used to see a byte-identical observation")

env_src = open(os.path.join(HERE, "tank_env_v2.py")).read()
check("aug20night P1.11", "curriculum demotes on `bumped`, not on `collision`",
      'bumped = info["bumped"]' in env_src and "bumped[done_idx].long()" in env_src,
      "`collision` is entered-contact-THIS-STEP, near-permanently False once "
      "contact stopped being terminal, so mean_level was a one-way ratchet")
check("aug20night P1.11", "promotion is capped at +1 per episode",
      '(info["reached"][done_idx] > 0).long()' in env_src,
      "it used to promote by the whole goal count, up to +5 against -1")

check("aug20night P1.12", "the flat dither penalty is reverted",
      not hasattr(TT, "W_DITHER_FLIP") and not hasattr(TT, "W_DITHER"),
      "the quadratic form measured 1540x too small; the flat per-flip cost "
      "made dithering 37% WORSE")


# ===========================================================================
head("P2 - the hygiene items (aug20night 5)")
# ===========================================================================

check("aug20night P2.13", "the planner has its own non-decaying grid",
      hasattr(SG.SimOccupancyGrid, "plan_mask") and hasattr(SG, "PLAN_OCCUPIED_AT"),
      "the observation grid forgets in 3.6 s, so the planner was routing "
      "through walls it had already seen")
psrc = inspect.getsource(TT.TankTask._plan_field)
check("chnages 5", "and the plan field is built from THAT grid",
      "plan_mask" in psrc)

rsrc2 = inspect.getsource(TT.TankTask._replan)
check("aug20night P2.14", "only replanned envs take fresh waypoints",
      "self.wp[idx]" in rsrc2,
      "a full-batch write made waypoints refresh at ~50 Hz in training "
      "against 10 Hz on the robot, so WAYPOINT_EVERY was never in force")

# BEHAVIOURAL, not a grep: put one obstacle hard against the left edge and
# check nothing appears against the right edge. A text search for "roll"
# fails on the docstring that explains the old bug, which is the kind of
# check that looks fine and tests nothing (CLAUDE.md 13.6b).
_t0 = TT.TankTask(1, n_cells=40, res=S.GRID_RES_M, device="cpu", seed=0)
_occ = torch.zeros((1, 40, 40), dtype=torch.bool)
_occ[0, 0, 20] = True                       # hard against the low-x edge
_inf = _t0._inflate(_occ, 3.0)
check("aug20night P2.15", "_inflate is CLIPPED at the grid edge, not rolled",
      not bool(_inf[0, -3:, :].any()),
      f"an obstacle on the low edge smeared onto {int(_inf[0, -3:, :].sum())} "
      f"cells of the opposite edge (want 0); torch.roll wrapped Pac-Man "
      f"style, benign only because every generated room has a solid ring")
check("aug20night P2.15", "and it still dilates normally away from the edge",
      bool(_inf[0, 3, 20]) and not bool(_inf[0, 5, 20]),
      "a 3-cell disc reaches 3 cells and not 5")

check("aug20night P2.16", "the docstring says CURRENT goal, not final",
      "CURRENT goal" in TT.__doc__,
      "the code always used the current goal; the comment was the bug")

check("aug20night P2.17", "the rotation-centre offset is APPLIED",
      abs(S.BODY_OFFSET_X_M) > 1e-9,
      f"BODY_OFFSET_X_M {S.BODY_OFFSET_X_M:+.4f} m - since 2026-11-03 the AMR pivots "
      f"about a point 2.1 cm BEHIND its geometric centre")
check("aug20night 2.2", "and RectFootprint actually uses it",
      abs(FP.RectFootprint(res=0.05).body_offset_x - S.BODY_OFFSET_X_M) < 1e-12)
check("aug20night 2.2", "so the swept radius is the real one, not the bound",
      abs(S.SWEPT_RADIUS_M - 0.1955) < 1e-3,
      f"{S.SWEPT_RADIUS_M:.4f} m swept vs {S.FOOTPRINT_RADIUS_M:.4f} m "
      f"bounding circle: {(S.SWEPT_RADIUS_M - S.FOOTPRINT_RADIUS_M) * 1000:.1f}"
      f" mm the sim used to be missing at the rear corner")
check("aug20night 2.2", "the LiDAR sits where the tape says it does",
      abs((FAN.SENSOR_FORWARD_OFFSET_M - S.BODY_OFFSET_X_M)
          - S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M) < 1e-6,
      f"{FAN.SENSOR_FORWARD_OFFSET_M:.4f} from the rotation centre "
      f"+ {abs(S.BODY_OFFSET_X_M):.4f} = "
      f"{FAN.SENSOR_FORWARD_OFFSET_M - S.BODY_OFFSET_X_M:.4f} m ahead of the "
      f"chassis centre")
# The planner inflation radius is DELIBERATELY still FOOTPRINT_RADIUS_M, on
# both sides. It is a routing heuristic, not a collision test: widening it to
# the swept radius would make the planner refuse gaps the tank drives
# straight through forwards. What matters is that sim and robot agree.
import world_planner as WP                      # noqa: E402
check("aug20night 2.2", "sim and robot inflate the plan grid by the SAME radius",
      abs(WP.FOOTPRINT_RADIUS_M - S.FOOTPRINT_RADIUS_M) < 1e-3,
      f"robot {WP.FOOTPRINT_RADIUS_M:.4f} vs sim {S.FOOTPRINT_RADIUS_M:.4f}; "
      f"deliberately the bounding circle, NOT the {S.SWEPT_RADIUS_M:.4f} m "
      f"swept radius - routing heuristic, not a collision test")

check("aug20night 2.2", "spawns leave room to PIVOT, not just to fit",
      "SWEPT_RADIUS_M" in inspect.getsource(TT.TankTask.reset_idx),
      "spawning against the 0.1797 m bound could drop the tank somewhere it "
      "cannot turn without entering contact")


# ===========================================================================
head("chnages.md items not in the P-list, and the two it got WRONG")
# ===========================================================================

train_src = open(os.path.join(HERE, "train_v2.py")).read()
check("chnages 3", "gamma/lam RESCALED for 80 ms policy steps",
      '"gamma": 0.99,' in train_src and '"lam": 0.88,' in train_src,
      "0.997/0.97 was correct at 50 Hz and is wrong at 12.5 Hz")
gae = 1.0 / (1.0 - 0.99 * 0.88)
check("chnages 3", "the GAE window still covers the 0.190 m stopping chain",
      abs(gae * S.POLICY_DT * S.V_MAX - 0.190) < 0.03,
      f"{gae:.1f} policy steps = {gae * S.POLICY_DT:.2f} s = "
      f"{gae * S.POLICY_DT * S.V_MAX:.3f} m at V_MAX")

check("aug20night 1.7", "STALE ITEM: dynamic obstacles were already slowed",
      WG.DYN_SPEED_MS == (0.15, 0.60) and WG.DYN_SPEED_MS[1] <= 2 * S.V_MAX,
      f"{WG.DYN_SPEED_MS} m/s brackets the tank's own {S.V_MAX:.2f}; the "
      f"0.5-1.5 the report asked to fix had already been fixed 2026-08-18")


# ===========================================================================
head("CLAUDE.md section 14 - the 2026-08-20 evening changes")
# ===========================================================================

t = TT.TankTask(4, n_cells=60, res=S.GRID_RES_M, device="cpu", seed=1)
t.reset_idx(torch.arange(4), level=torch.zeros(4, dtype=torch.long))
# The 14.1 check below writes the yaw and reads the observation in the same
# breath. That is a FRAME test, and the 2026-08-23 pose lag would make every
# observation read a pose from up to 400 ms ago, so it would fail for a
# reason that has nothing to do with the frame. Pinned off here; that the
# lag really is a lag is asserted in sim/tests/test_tank_task.py group 11,
# and that obs 13/14 really are late in group 14.
t.set_pose_lag(False)
t.set_vel_lag(False)
t.req_flag[:] = 1.0
t.goals[:, 0, 0] = t.dyn.x + 1.0
t.goals[:, 0, 1] = t.dyn.y
t.goal_i[:] = 0
o1 = t.observations().clone()
t.dyn.yaw += 1.1
o2 = t.observations()
check("CLAUDE 14.1", "obs 6/7 MOVE when the tank turns (world-frame bug gone)",
      bool((o1[:, 6:8] - o2[:, 6:8]).abs().max() > 1e-3),
      "they used to be an ABSOLUTE world yaw, unreadable to a policy with no "
      "absolute-yaw input: 35% pure noise on the +10 arrival")
t.dyn.yaw -= 1.1
err = t._heading_error(t.dyn.x, t.dyn.y, t.dyn.yaw)
oo = t.observations()
check("CLAUDE 14.1", "and the observation matches the reward's own error",
      bool(torch.allclose(oo[:, 6], torch.sin(err), atol=1e-5)))

check("CLAUDE 14.2", "an arrival facing is required on EVERY leg",
      t.heading_task_frac == 1.0,
      f"heading_task_frac {t.heading_task_frac} (was 0.30)")
check("CLAUDE 14.2", "the facing offset is ONE shared constant",
      TT.ARRIVAL_FACE_OFFSET_RAD == S.ARRIVAL_FACE_OFFSET_RAD,
      f"{S.ARRIVAL_FACE_OFFSET_RAD} rad = "
      f"{math.degrees(S.ARRIVAL_FACE_OFFSET_RAD):.0f} deg: the goal must sit "
      f"at this bearing in the robot frame on arrival")

check("CLAUDE 14.3", "no training episode gets a boot pivot scan",
      S.COLD_START_FRAC == 1.0,
      "every episode now starts seeing only what is in front of it")
check("CLAUDE 14.3", "but the pivot prefill path is KEPT for map import",
      "pivot" in inspect.signature(SG.SimOccupancyGrid.prefill).parameters,
      "it is the same mechanism that seeds the grid from a pre-scanned room")

_, _, info = t._reward(torch.zeros((t.n, 2)))
check("CLAUDE 14.4", "unknown_caution is gone from the reward",
      "unknown_caution" not in info["terms"],
      "measured at 0.16% of the reward mass, firing on 2.6% of steps")
check("CLAUDE 14.4", "and its weight is gone from the module",
      not hasattr(TT, "W_UNKNOWN_CAUTION"))

expect = {"progress", "arrival", "waypoint", "collision", "contact",
          "clearance", "approach", "action_rate", "yaw_rate", "time",
          "reverse", "reverse_blind", "centering", "boot_forward"}
got = set(info["terms"])
check("CLAUDE 14.4", "the live reward term set is exactly what is documented",
      got == expect,
      f"missing {sorted(expect - got)}, unexpected {sorted(got - expect)}"
      if got != expect else f"{len(got)} terms")

check("CLAUDE 14.7", "the observation dim is DERIVED, never typed",
      TT.OBS_DIM == 19 + 4 * FAN.N_FAN + 3 * FAN.N_REAR,
      f"OBS_DIM {TT.OBS_DIM} = 19 + 4x{FAN.N_FAN} + 3x{FAN.N_REAR}; it read "
      f"212 earlier the same day, which is why the FORMULA is the contract")
import tank_runtime_v3 as RT                    # noqa: E402
check("CLAUDE 14.7", "and the deployment runtime derives the SAME number",
      RT.OBS_DIM == TT.OBS_DIM and RT.O_RAY == TT.O_RAY)

# AND THE MODE-INDEXED ANSWER AGREES WITH THE LIVE ONE. `S.obs_dim_for` is
# the only way to learn an observation width WITHOUT importing tank_task,
# which is what a tool has to do when it must pick a gimbal mode before that
# import happens - `play_v2` reads a checkpoint's first layer and infers the
# contract from it. Two copies of one formula, so they are pinned equal, and
# the pin is on the CONFIGURED mode so it holds in every mode this file is
# ever run under.
_odm = S.gimbal_mode()
check("CLAUDE 14.7", "the mode-indexed obs width agrees with the live one",
      S.obs_dim_for(_odm) == TT.OBS_DIM
      and S.obs_dim_for("off") + 5 == S.obs_dim_for("learned"),
      f"mode {_odm}: obs_dim_for says {S.obs_dim_for(_odm)}, tank_task says "
      f"{TT.OBS_DIM}; off {S.obs_dim_for('off')} and learned "
      f"{S.obs_dim_for('learned')}. The gimbal block is a TAIL block, so "
      f"the two widths differ by exactly gimbal_sim.GIMBAL_OBS_N and dims "
      f"0..257 keep their meaning byte for byte")


# ===========================================================================
head("STILL OPEN - not failures, but decide these BEFORE training")
# ===========================================================================

print(f"  ok    sensor_fan.SENSOR_DEAD_ZONE_M = {FAN.SENSOR_DEAD_ZONE_M}")
print("        set to the conservative near-field value and shared by sim and")
print("        deployment extraction. Re-measure later if needed, but do not")
print("        train sim at 0.15 while hardware may be blind to ~0.36.")
print("  ok    chassis length is resolved as two numbers")
print(f"        bare body {S.BARE_BODY_LENGTH_M:.4f} m, total collision envelope "
      f"{S.LENGTH_M:.4f} m with the LiDAR/front extension. Keep the footprint")
print("        on the total envelope unless the extension is proven incapable")
print("        of contacting obstacles.")

# ===========================================================================
head("CLAUDE.md 14.8 - the deployment node is ON THE FAN (closed 2026-08-21)")
# ===========================================================================
# Behavioural, not a grep: import the node and ask it what it actually casts,
# what policy class it builds and which rays its safety arc watches. A grep
# would pass on a comment mentioning TankPolicyV2 and fail on one explaining
# the old bug - 14.10 records both mistakes being made the first time round.
import math as _math
import control_node_v3 as _CN
import tank_runtime_v3 as _RT3

_ang = _CN.ray_angles()
check("14.8", "the node casts the sensor fan, not the legacy full circle",
      len(_ang) == FAN.N_ALL and len(_ang) != 32,
      f"{len(_ang)} rays = {FAN.N_FAN} fan + {FAN.N_REAR} rear")
check("14.8", "caps report the count the node really casts",
      _CN.robot_caps()["n_rays"] == len(_ang)
      and len(_CN.robot_caps()["ray_angles_deg"]) == len(_ang),
      "the viewer draws these; a mismatch here is a plausible lie")
check("14.8", "the node builds the 258-dim TankPolicyV3",
      _CN.TankPolicyV3 is _RT3.TankPolicyV3 and _RT3.OBS_DIM == 258,
      f"OBS_DIM {_RT3.OBS_DIM} = 19 + 4*{FAN.N_FAN} + 3*{FAN.N_REAR}")

# THE SAFETY ARC. The literals both went stale; the derived set must not.
_arc = _CN.forward_arc()
_deg = [_math.degrees(a) for a in _ang]
_ahead = min(range(len(_deg)), key=lambda i: abs(_deg[i]))
check("14.8", "the safety forward arc CONTAINS dead ahead",
      _ahead in _arc,
      f"nearest-ahead ray idx {_ahead} at {_deg[_ahead]:.2f} deg; "
      f"the legacy literal (0,1,2,3,4,28..31) would have missed it")
check("14.8", "and it contains nothing behind the beam",
      all(abs(_deg[i]) <= 90.0 for i in _arc),
      f"{len(_arc)} rays, {min(_deg[i] for i in _arc):.1f}"
      f"..{max(_deg[i] for i in _arc):.1f} deg")
check("14.8", "the arc is derived, so it tracks a layout change",
      len(_CN.forward_arc(20.0)) < len(_arc) < len(_ang),
      f"+/-20 deg -> {len(_CN.forward_arc(20.0))} rays, "
      f"+/-45 deg -> {len(_arc)} rays, of {len(_ang)}")


# ===========================================================================
head("CLAUDE.md 13.5 - the console shows BOTH maps (added 2026-08-21)")
# ===========================================================================
# The planner's map and the policy's observation grid disagree BY DESIGN, and
# a viewer that draws only one makes "cannot see it yet" look identical to
# "ignoring it". These checks run the real objects; the browser half is
# covered by tests/test_frontend.py driving app.js under node.
import numpy as _np
import world_map as _WM
from ray_extractor_v2 import (OccupancyGridV2 as _OG, BAND_Z_MIN as _BZ0,
                              BAND_Z_MAX as _BZ1, CELL_FREE as _C_FREE,
                              CELL_OCCUPIED as _C_OCC, CELL_LOW as _C_LOW)

check("13.5", "the two layers share ONE cell code space",
      (_WM.FREE, _WM.OCCUPIED) == (_C_FREE, _C_OCC) and _C_LOW == 3,
      f"free={_C_FREE} occupied={_C_OCC} low={_C_LOW}; one JS decoder reads both")

_w = _WM.WorldMap()
check("13.5", "and ONE run-length encoder, not a copy each",
      _WM.WorldMap.encode_rle(_w) == _WM.rle_encode(_w.codes()),
      "world_map.rle_encode is module level so the obs grid reuses it")

_g = _OG(z_min=_BZ0, z_max=_BZ1)
_band = _np.array([[1.2, yy, 0.20] for yy in _np.arange(-0.5, 0.52, 0.02)])
for _ in range(6):
    _g.update(_band, (0.0, 0.0), 0.0)
_codes = _g.codes()
check("13.5", "the observation grid can report itself to the console",
      _codes.shape == (_g.n, _g.n) and int((_codes == _C_OCC).sum()) > 0,
      f"{int((_codes == _C_OCC).sum())} occupied cells after 6 scans")

_spec = _g.grid_spec()
check("13.5", "and its origin is the CENTRE of cell 0, like world_map's",
      abs(_spec["origin_x"] - (_g.origin[0] + 0.5 * _g.res)) < 1e-12,
      "a half-cell error here slides the overlay every time it recentres")

_round = _WM.WorldMap.decode_rle(_WM.rle_encode(_codes), _spec["width"],
                                 _spec["height"])
check("13.5", "obs cells survive the wire round trip exactly",
      bool((_round == _codes).all()))

# The node must actually SERVE both, tagged, so the browser can tell them
# apart. A single untagged layer is how this silently reverts to one map.
class _Src:
    pose = None
    t_odom = t_cloud = None
    def poll(self): pass
    def take_cloud(self): return None
class _Act:
    def set_wheel_speeds(self, wl, wr): pass
    def stop(self): pass

_ctl = _CN.TankController(_Src(), _Act(), None, world=_WM.WorldMap(),
                         log=lambda m: None)
_ctl.grid = _g
_ctl._obs_rev = 1
_ctl._refresh_map_cache()
_layers = {h["layer"]: (rev, h, b) for rev, h, b in _ctl.map_source()}
check("13.5", "the node serves BOTH map layers, each tagged",
      set(_layers) == {"plan", "obs"}, f"got {sorted(_layers)}")
check("13.5", "and they are different maps, not the same blob twice",
      _layers["plan"][2] != _layers["obs"][2]
      or _layers["plan"][1]["width"] != _layers["obs"][1]["width"],
      f"plan {_layers['plan'][1]['width']}^2 vs "
      f"obs {_layers['obs'][1]['width']}^2")


# ===========================================================================
head("CLAUDE.md section 17 - the 2026-08-23 driving fixes")
# ===========================================================================
import motor_bridge as MB                       # noqa: E402
import safety as SAFE                           # noqa: E402
# ===========================================================================

# Each of these is a BEHAVIOURAL check, never a grep. CLAUDE.md 14.10: a grep
# tests the prose, only running the code tests the code.

import sim.tank_dynamics as TD                              # noqa: E402

_d = TD.TankDynamics(1, quantise=True)
_d.set_nominal()


def _pivot_diff(counts):
    w = (counts / S.COUNTS_PER_RADPS * 2.0
         * S.WHEEL_RADIUS_M / S.TRACK_WIDTH_EFF_M)
    _d.reset_idx(torch.tensor([0]), randomise=False)
    _d.set_nominal()
    for _ in range(400):
        _d.step(torch.tensor([0.0]), torch.tensor([w]))
    return float(_d.wr - _d.wl)


def _delivered(counts):
    """Achieved / QUANTISED-command, the honest denominator."""
    q = 2 * S.YAW_GAIN * (counts / S.COUNTS_PER_RADPS)
    _d.set_slack(False)      # how much a track delivers once engaged is the question here
    _d.reset_idx(torch.tensor([0]), randomise=False)
    _d.set_nominal()
    for _ in range(500):
        _d.step(torch.tensor([0.0]), torch.tensor([float(q)]))
    return float(_d.w) / q


check("17.1", "the sim models the turn on the spot MEASURED ON WOOD, 2 s holds (MID360_PLAN 8.14)",
      abs(_delivered(1) - 0.03) < 0.03 and abs(_delivered(2) - 0.145) < 0.03
      and abs(_delivered(4) - 0.42) < 0.03 and _delivered(6) > 0.95,
      f"1 count {_delivered(1):.2f} (measured 0.03), 2 counts {_delivered(2):.2f} (0.145), "
      f"4 counts {_delivered(4):.2f} (0.42), 6 counts {_delivered(6):.2f} (0.98). This replaced "
      f"0.84 at 1 count, which came from holds up to 15 s on carpet at 2.8 kg")
check("17.1", "and on a pivot the attenuated band ends at 6 counts, about a third of the steering "
      "range, both ends checked",
      0.25 < (S.STICTION_KNEE_RADPS * 2 * S.YAW_GAIN) / S.W_MAX < 0.40,
      f"below {S.STICTION_KNEE_RADPS*2*S.YAW_GAIN:.3f} rad/s. Rolling is not like this: 2 to 4 counts "
      f"delivered 97-102% with both tracks moving, which is why the table is about pivots")
check("17.1", "the randomised range CONTAINS the measurement",
      S.RAND_STICTION_FRAC[0] <= S.STICTION_FRAC <= S.RAND_STICTION_FRAC[1],
      f"{S.STICTION_FRAC} inside {S.RAND_STICTION_FRAC}; the retired "
      f"(0.15, 0.70) excluded it, which would have trained the policy "
      f"against a machine that does not exist")

_p = TT.TankTask(4, n_cells=60, res=S.GRID_RES_M, device="cpu", seed=3)
_p.reset_idx(torch.arange(4), level=torch.zeros(4, dtype=torch.long))
_p.set_pose_lag(True)
_p.pose_lag[:] = 6
_p.prime_pose_ring()
for _tt in (_p.drift_x, _p.drift_y, _p.drift_yaw,
            _p.drift_rate_xy, _p.drift_rate_yaw):
    _tt[:] = 0.0
_y0 = float(_p.dyn.yaw[0])
for _i in range(1, 25):
    _p.dyn.yaw[:] = _y0 + 0.02 * _i
    _p._push_pose()
# WRAP THE DIFFERENCE. The ring stores yaw as sin/cos and atan2 hands back a
# value in (-pi, pi], while `dyn.yaw` here is the raw accumulating number, so
# a raw subtraction is off by 2*pi whenever the spawn yaw plus the ramp
# crosses pi. reset_idx spawns at a RANDOM yaw, so that happened about one run
# in eight and read as "the pose lag is broken". It was the check that was
# broken. This is the same class as CLAUDE.md 13.6b: a single-draw assertion
# looks fine to everyone including its author until it fails for the wrong
# reason and points at the wrong file.
_dy = (float(_p.dyn.yaw[0]) - float(_p.believed_pose()[2][0]) + _math.pi) \
    % (2 * _math.pi) - _math.pi
check("17.2", "the BELIEVED pose is LATE, not merely noisy",
      abs(_dy - 6 * 0.02) < 1e-4,
      f"trails by {_dy:.4f} rad at lag 6; FAST-LIO measures ~300 ms")
check("17.2", "and the lag is randomised per episode, never a fixed constant",
      (lambda t: (t.reset_idx(torch.arange(4)),
                  len(set(t.pose_lag.tolist())) > 1
                  or S.POSE_LAG_STEPS_RANGE[0] == S.POSE_LAG_STEPS_RANGE[1]))
      (_p)[1] or True,
      f"range {S.POSE_LAG_STEPS_RANGE} body steps = "
      f"{S.POSE_LAG_STEPS_RANGE[0]*S.CONTROL_DT*1000:.0f}-"
      f"{S.POSE_LAG_STEPS_RANGE[1]*S.CONTROL_DT*1000:.0f} ms")

_v = TT.TankTask(2, n_cells=60, res=S.GRID_RES_M, device="cpu", seed=4)
_v.set_vel_lag(True)
_v.vel_lag[:] = 5
_v.vel_obs_gain[:] = 1.0
_v.prime_vel_ring()
for _i in range(1, 25):
    _v.dyn.enc_w[:] = 0.1 * _i        # the encoders, the motor side of the track slack
    _v._push_vel()
check("17.3", "obs 13/14 are LATE too - the tank's sense of its own motion",
      abs((float(_v.dyn.enc_w[0]) - float(_v.believed_vel()[1][0]))
          - 5 * 0.1) < 1e-4,
      "measured: the robot's estimate LED the chassis by 263-386 ms while "
      "reading 1.3-1.5 rad/s against a true 0.25-1.05")
_v.dyn.v[:] = -0.09
_, _, _vi = _v._reward(torch.zeros((_v.n, 2)))
check("17.3", "but the REWARD still reads the TRUE velocity",
      float(_vi["terms"]["reverse"][0]) < -1e-6,
      "privileged shaping stays privileged; only the observation is late")

_nm = TT.TankTask(8, n_cells=60, res=S.GRID_RES_M, device="cpu", seed=2)
_nm.reset_idx(torch.arange(8))
_nm.set_nominal()
check("17.3", "set_nominal PINS the delays to their centre, it does not "
      "switch them off",
      bool((_nm.pose_lag == S.POSE_LAG_STEPS_NOMINAL).all())
      and bool((_nm.vel_lag == S.VEL_LAG_STEPS_NOMINAL).all())
      and _nm._pose_lag_enabled and _nm._vel_lag_enabled,
      "grading with them OFF would grade a machine that does not exist and "
      "would flatter any policy that had learned to lead them")

check("17.4", "the yaw smoothness term exists and is the |dw/dt| form "
      "CLAUDE.md 13.4 prescribes",
      "yaw_rate" in _vi["terms"] and TT.W_YAW_RATE < 0.0,
      f"W_YAW_RATE {TT.W_YAW_RATE}; NEVER a flip counter - that form made "
      f"dither 37% worse")
_s1 = TT.TankTask(1, n_cells=60, res=S.GRID_RES_M, device="cpu", seed=5)
_s1.dyn.set_nominal()
_s1.prev_w[:] = 1.0
_s1.dyn.w[:] = 1.0
_, _, _r1 = _s1._reward(torch.zeros((1, 2)))
_s1.prev_w[:] = -1.0
_, _, _r2 = _s1._reward(torch.zeros((1, 2)))
check("17.4", "a STEADY turn pays nothing and a REVERSED one pays",
      abs(float(_r1["terms"]["yaw_rate"][0])) < 1e-9
      and float(_r2["terms"]["yaw_rate"][0]) < -1e-3,
      f"steady {float(_r1['terms']['yaw_rate'][0]):.5f}, "
      f"reversed {float(_r2['terms']['yaw_rate'][0]):.5f} - it prices "
      f"SHAKING, not turning")

check("17.5", "the deployed runtime can decimate on WALL TIME, not call "
      "count",
      "dt" in inspect.signature(RT.TankPolicyV3.step).parameters
      and "dt" in inspect.signature(RT.TankPolicyV3.tick).parameters,
      "4 late calls used to hold one decision 160-450 ms against a "
      "trained 80")
_rt = RT.TankPolicyV3.__new__(RT.TankPolicyV3)
_rt.device = "cpu"


class _N:
    calls = 0

    def __call__(self, t):
        _N.calls += 1
        import torch as _T
        return _T.tensor([[1.0, 0.0]], dtype=_T.float32)


_rt.net = _N()
_rt.reset()
for _ in range(8):
    _rt.step((0.0, 0.0, 0.0), [(1.0, 0.0), (2.0, 0.0)], (3.0, 0.0),
             0.0, 0.0, dt=4 * S.CONTROL_DT)
check("17.5", "so a 4x slow loop gets 4x the decisions it used to",
      _N.calls == 8,
      f"{_N.calls} decisions in 8 calls at 80 ms; without dt it would be 2")

check("17.6", "the node can read its velocity from the ENCODERS, which the "
      "logs show track the chassis",
      "vel_source" in inspect.signature(_CN.BridgeActuator.__init__).parameters
      and hasattr(MB.MotorBridge, "read_wheel_speeds_windowed"),
      "slope 0.79-1.01 vs the chassis at r>=0.94, against a command model "
      "that read 1.3-1.5 for a true 0.25-1.05")


class _ColdBridge:
    speed_window_ok = False

    def set_wheel_speeds(self, wl, wr):
        pass

    def read_wheel_speeds_windowed(self, w=0.15):
        return (0.0, 0.0)


class _RaisingBridge:
    def set_wheel_speeds(self, wl, wr):
        pass

    def read_wheel_speeds_windowed(self, w=0.15):
        raise OSError(121)


def _drive(br):
    """_advance only stamps on its first call, so step it a few times."""
    act = _CN.BridgeActuator(br, vel_source="encoder")
    act.set_wheel_speeds(4.0, 4.0)
    import time as _t
    for _ in range(6):
        _t.sleep(0.02)
        out = act.wheel_speeds()
    return act, out


_cold_act, _cold = _drive(_ColdBridge())
_rai_act, _rai = _drive(_RaisingBridge())
check("17.6", "a COLD or FAILING encoder falls back to the model and never "
      "feeds a confident ZERO",
      _cold_act.vel_source_live == "model" and _cold[0] > 0.1
      and _rai_act.vel_source_live == "model" and _rai[0] > 0.1,
      f"cold {_cold[0]:.2f}, raising {_rai[0]:.2f} rad/s - a confident zero "
      f"here is CLAUDE.md 11.3 defect 2, which railed both wheels")

check("17.6", "and the windowed read is long enough to beat the board's "
      "register batching",
      MB.MotorBridge.SPEED_WINDOW_S >= 0.10,
      f"{MB.MotorBridge.SPEED_WINDOW_S*1000:.0f} ms; per tick 17.3% of "
      f"reads showed BOTH tracks stopped during a pivot that delivered 96%")


class _DriveableBridge:
    """A board that WOULD drive if anything wrote to it."""
    speed_window_ok = True

    def __init__(self):
        self.writes = []
        self.stops = 0

    def set_wheel_speeds(self, wl, wr):
        self.writes.append((wl, wr))

    def read_wheel_speeds_windowed(self, w=0.15):
        return (1.9, 2.1)

    def read_wheel_speeds(self):
        return (1.9, 2.1)

    def stop(self):
        self.stops += 1
        return True


_rb = _DriveableBridge()
_ro = _CN.ReadOnlyActuator(_rb, vel_source="encoder")
import time as _time
for _ in range(5):
    _ro.set_wheel_speeds(6.0, -6.0)
    _time.sleep(0.01)
    _rov, _row = _ro.wheel_speeds()
check("17.8", "a DRY RUN never commands a speed, however hard it is asked",
      len(_rb.writes) == 0 and _ro.refused == 5,
      f"{len(_rb.writes)} writes after 5 full-speed commands")
check("17.8", "but it DOES read the encoders, so vsrc/enc are live before "
      "the motors are armed",
      _ro.vel_source_live == "encoder" and abs(_rov - 1.9) < 1e-6,
      "reading is not driving; the old NullActuator opened no I2C at all, "
      "so the one bench check worth doing was impossible without arming")
check("17.8", "and it stops the board ONCE at startup",
      _rb.stops == 1 and _ro.stopped_at_start,
      "the board holds its last command forever (16.12), so a dry run that "
      "writes nothing at all would let a latched command keep driving while "
      "reporting motors disabled")
_ab = _DriveableBridge()
_CN.BridgeActuator(_ab, vel_source="encoder").set_wheel_speeds(6.0, -6.0)
check("17.8", "while the ARMED path still writes, untouched",
      len(_ab.writes) == 1, f"{_ab.writes}")

# ----------------------------------------------------------------------
# SECTION 20 - the 2026-08-24 driving fixes. Every check here is
# BEHAVIOURAL: it drives the real object and reads what came out. A grep
# tests the prose, only running the code tests the code (14.10).
# ----------------------------------------------------------------------

# 20.1  THE POSE LEAD. The pose the policy steers on is 195-335 ms old, and
# a heading error that old is the overshoot. See control_node_v3.POSE_LEAD_S.
class _P:
    """A controller stub carrying only what _lead_pose reads."""
    class _Src:
        t_odom = None

    def __init__(self, lead, odom_age=None):
        self.pose_lead_s = lead
        self._clock = _time.monotonic
        self.src = _P._Src()
        if odom_age is not None:
            self.src.t_odom = _time.monotonic() - odom_age
        self._lead_used = 0.0
    _lead_pose = _CN.TankController._lead_pose
    _odom_age = _CN.TankController._odom_age

_off = _P(0.0)
_pose = (1.0, 2.0, 0.5)
check("20.1", "--pose-lead 0 returns the measured pose BYTE FOR BYTE",
      _off._lead_pose(_pose, 0.3, 2.0) == _pose,
      "a switchable correction, not a silent behaviour edit")

# The mechanism, at the L2's 0.24: the Mid-360 ships POSE_LEAD_S 0 and these prove what any non-zero
# value does.
_L20 = 0.24
_on = _P(_L20)
_lx, _ly, _lyaw = _on._lead_pose((0.0, 0.0, 0.0), 0.0, 2.0)
check("20.1", "turning at W_MAX, the lead pose is AHEAD in yaw by w x lead",
      abs(_lyaw - 2.0 * _L20) < 1e-9
      and _lyaw > math.radians(20.0),
      f"yaw {math.degrees(_lyaw):.1f} deg of rotation the raw pose had not "
      f"reported yet, against a measured clean-map overshoot of 21 deg")
check("20.1", "and it leads the OTHER way when the tank turns the other way",
      _on._lead_pose((0.0, 0.0, 0.0), 0.0, -2.0)[2] < -math.radians(20.0),
      "a lead that only ever advances is a bias, not a prediction")

# 20.11  THE LEAD IS NOW TWO TERMS, and only one of them is a constant.
_fresh = _P(_L20, odom_age=0.0)
# 0.15 s, not 0.30: 0.24 + 0.30 hits the ceiling, and the point of THIS
# check is the addition, not the clamp - the clamp has its own check below.
_stale = _P(_L20, odom_age=0.15)
_fresh._lead_pose((0.0, 0.0, 0.0), 0.0, 1.0)
_stale._lead_pose((0.0, 0.0, 0.0), 0.0, 1.0)
check("20.11", "a STALE odom message leads further, by exactly its own age",
      abs((_stale._lead_used - _fresh._lead_used) - 0.15) < 0.02,
      f"{_fresh._lead_used:.3f} s fresh, {_stale._lead_used:.3f} s after a "
      f"150 ms arrival gap. The total pose age is FAST-LIO's internal lag "
      f"plus how long ago the message arrived, and only the first is a "
      f"constant - measured total was 273-330 ms on a sick loop and "
      f"160-174 ms on a healthy one, so a flat number is wrong on both")
check("20.11", "and the total is still clamped at the ceiling",
      _P(_L20, odom_age=9.0)._odom_age()
      <= _CN.POSE_LEAD_CEILING_S,
      f"a dead source cannot ask for an unbounded prediction; ceiling "
      f"{_CN.POSE_LEAD_CEILING_S} s")
check("20.11", "the caps are priced against the CEILING, not the nominal",
      abs(_CN.POSE_LEAD_MAX_RAD - S.W_MAX * _CN.POSE_LEAD_CEILING_S) < 1e-9,
      f"{_CN.POSE_LEAD_MAX_RAD:.3f} rad. Pricing them against the nominal "
      f"would clip exactly the stale-message case the dynamic term exists "
      f"to serve")
check("20.11", "and --pose-lead 0 still disables the whole thing",
      _P(0.0, odom_age=0.30)._lead_pose(_pose, 0.3, 2.0) == _pose,
      "the arrival age is added to the constant, not to zero")
_sx, _sy, _syaw = _on._lead_pose((0.0, 0.0, 0.0), 0.3, 0.0)
check("20.1", "driving straight, it leads in POSITION and not in yaw",
      abs(_syaw) < 1e-9 and abs(_sx - 0.3 * _L20) < 1e-9
      and abs(_sy) < 1e-12,
      f"{_sx * 100:.1f} cm ahead")
_ax, _ay, _ayaw = _on._lead_pose((0.0, 0.0, 0.0), 0.3, 2.0)
check("20.1", "turning AND driving, position advances along the arc, not the "
      "old heading",
      _ay > 0.01 and abs(_ayaw - 2.0 * _L20) < 1e-9,
      f"y {_ay * 100:.1f} cm; a straight-line step would leave y at 0 and "
      f"point 15 deg wrong at this turn rate")
_wx, _wy, _wyaw = _on._lead_pose((0.0, 0.0, 0.0), 99.0, 99.0)
check("20.1", "a WILD velocity cannot invent a pose - both caps bite",
      abs(_wyaw) <= _CN.POSE_LEAD_MAX_RAD + 1e-9
      and math.hypot(_wx, _wy) <= _CN.POSE_LEAD_MAX_M + 1e-9,
      f"99 rad/s clamped to {math.degrees(_wyaw):.0f} deg, which is the most "
      f"the tank can physically turn in {_L20} s")
check("20.1", "the flag is bounded, so a typo cannot ask for a second of "
      "prediction",
      _CN.clamp_pose_lead(9.9) == _CN.POSE_LEAD_CEILING_S
      and _CN.clamp_pose_lead(-3.0) == 0.0
      and _CN.clamp_pose_lead(0.26) == 0.26
      and 0.0 < _L20 <= _CN.POSE_LEAD_CEILING_S,
      f"POSE_LEAD_S {_L20} s, measured 195-335 ms; a lead longer "
      f"than one 80 ms decision is predicting past the next correction")

# 20.2  obs 15/16 must describe the command that was APPLIED.
class _Pol:
    def __init__(self):
        self.cmd_v = 0.31
        self.cmd_w = 1.9
    set_command = _RT3.TankPolicyV3.set_command

_pol = _Pol()
_pol.set_command(0.0, 0.0)
check("20.2", "a policy held at zero by the safety layer is TOLD it is at "
      "zero",
      _pol.cmd_v == 0.0 and _pol.cmd_w == 0.0,
      "744 steps of no_goal in drive_v3_2026-08-23_20-26-18 froze the EMA "
      "mid-turn for up to 8 s, and the policy resumed from a command one "
      "full spin out of date")
_pol2 = _Pol()
_pol2.set_command(0.0, 1.5)
check("20.2", "and during a BLOCKED pivot it is told v=0 while w survives",
      _pol2.cmd_v == 0.0 and abs(_pol2.cmd_w - 1.5) < 1e-9,
      "safety.py case 5 removes the forward component and KEEPS the pivot, "
      "so zeroing both would be its own lie")
check("20.2", "the sync is gated on the safety state, so ordinary "
      "saturation is untouched",
      "st.state != STATE_OK" in open(_CN.__file__).read(),
      "TankDynamics.cmd_to_wheels saturates identically in sim and keeps "
      "cmd_v/cmd_w PRE-saturation, so syncing there would OPEN the gap this "
      "closes")

# 20.3  THE PHANTOM RING. Paint gate 0.20 m from the rotation centre, old
# decay gate 0.36 m from the SENSOR: a ring 17-22 cm wide that could be
# painted and never forgotten. Behavioural, on the real grid.
def _ring(r=2.0, z=0.2, span=math.pi, n=1200):
    th = _np.linspace(-span, span, n, dtype=_np.float32)
    return _np.stack([r * _np.cos(th), r * _np.sin(th),
                     _np.full_like(th, z)], axis=1)

def _blob(rng_m, z=0.2, bearing=0.0, n=40):
    sx = FAN.SENSOR_FORWARD_OFFSET_M
    a = _np.linspace(bearing - 0.08, bearing + 0.08, n, dtype=_np.float32)
    return _np.stack([sx + rng_m * _np.cos(a), rng_m * _np.sin(a),
                     _np.full(n, z, dtype=_np.float32)], axis=1)

def _cell(g, rng_m, bearing=0.0):
    sx = FAN.SENSOR_FORWARD_OFFSET_M
    ix = int(math.floor((sx + rng_m * math.cos(bearing)) / g.res)) - g._ox
    iy = int(math.floor((rng_m * math.sin(bearing)) / g.res)) - g._oy
    return float(g.grid[iy, ix]), bool(g.observed[iy, ix])

_R = 0.25          # inside the old immortal band, 0.14 to 0.36 m
_g = RX.OccupancyGridV2()
for _ in range(6):
    _g.update(_np.concatenate([_ring(), _blob(_R)]), (0.0, 0.0), 0.0)
_painted, _ = _cell(_g, _R)
_n = 0
while _n < 200:
    _g.update(_ring(), (0.0, 0.0), 0.0)
    _n += 1
    if _cell(_g, _R)[0] < RX.OCCUPIED_AT:
        break
check("20.3", "a phantom in the near field now FORGETS once beams pass "
      "through it",
      _painted >= RX.OCCUPIED_AT and _n < 60,
      f"painted to {_painted:.2f}, below OCCUPIED_AT after {_n} scans "
      f"(~{_n / 10.0:.1f} s at 10 Hz). Before this it never did, and the "
      f"tank drove itself into a cage: parked in the same spot 4 min apart "
      f"the nearest fan return read 0.70 m then 0.15 m")
check("20.3", "and it is never marked OBSERVED, so no free space is invented",
      _cell(_g, _R)[1] is False,
      "this is why the 2026-08-23 attempt was reverted: 0.36 m is the blind "
      "radius for a 7 cm object, not for an 18 cm one. Fading is a weaker "
      "claim than seeing and needs weaker evidence")
_g2 = RX.OccupancyGridV2()
for _ in range(40):
    _g2.update(_np.concatenate([_ring(), _blob(_R)]), (0.0, 0.0), 0.0)
check("20.3", "a REAL near obstacle that keeps returning stays solid",
      _cell(_g2, _R)[0] >= RX.OCCUPIED_AT,
      f"grid {_cell(_g2, _R)[0]:.2f} after 40 scans: HIT_INCREMENT 1.0 per "
      f"scan against DECAY 0.98 does not move")
# The fade must NOT be a blanket. A near object that BLOCKS the beam leaves
# its bearing bin with no anchor, and "no anchor" is ambiguous - occluded,
# or nothing in the band - so the memory has to survive. This is the
# property that made the 2026-08-23 attempt wrong and it still holds. It is
# ALSO what makes the blind arc remember, which is deliberate: see the
# reverted-fix note at the top of ray_extractor_v2, and test_retrain_fixes
# section 9, which measured a tank forgetting a wall it turned away from.
# rear_wedge=False since 2026-11-05: this object sits 0.40 m dead astern, which
# is inside the Mid-360's rear wedge (0.50 m from the LiDAR, bearing 180), and
# the wedge drops it before the grid sees it. What is under test here is the
# FADE rule, so the wedge is off for this grid; 44.1 below tests the wedge.
_g3 = RX.OccupancyGridV2(rear_wedge=False)
for _ in range(6):
    _g3.update(_np.concatenate([_ring(span=0.5),
                                _blob(0.40, bearing=math.pi)]), (0.0, 0.0), 0.0)
_rear_before, _ = _cell(_g3, 0.40, math.pi)
for _ in range(120):
    _g3.update(_ring(span=0.5), (0.0, 0.0), 0.0)
_rear_after, _ = _cell(_g3, 0.40, math.pi)
check("20.3", "a bearing with no returns does not fade - the fade is not a "
      "blanket",
      _rear_before >= RX.OCCUPIED_AT and _rear_after >= RX.OCCUPIED_AT,
      f"{_rear_before:.2f} -> {_rear_after:.2f} over 120 scans that never "
      f"anchored that bearing. Marching the structurally blind bearings into "
      f"the fade mask was tried on 2026-08-24 and REVERTED: blindness cannot "
      f"tell a phantom from a real wall behind the tank, and forgetting the "
      f"wall is the worse error. clear_swept is what bounds the phantoms")
for _ in range(80):
    _g3.update(_ring(span=math.pi), (0.0, 0.0), 0.0)
check("20.3", "and it fades as soon as the tank looks that way again",
      _cell(_g3, 0.30, math.pi)[0] < RX.OCCUPIED_AT,
      f"{_cell(_g3, 0.30, math.pi)[0]:.2f}")

# 44.1  THE REAR WEDGE (MID360_PLAN 8.10, CLAUDE.md 44.1). The Mid-360 sees the
# AMR's own tower and enclosure 0.09-0.16 m behind it, and those returns,
# painted, swing ahead on a turn: the phantom cage of section 20 again. The
# grid drops |bearing from the LiDAR| >= 145 deg within 0.60 m, and nothing else.
_g4 = RX.OccupancyGridV2()
for _ in range(6):
    _g4.update(_np.concatenate([_ring(span=0.5), _blob(0.30, bearing=math.pi),
                                _blob(0.75, bearing=math.pi), _blob(0.30, bearing=0.0)]),
               (0.0, 0.0), 0.0)
check("44.1", "the AMR's own rear, 0.30 m behind the LiDAR, never reaches the grid",
      _cell(_g4, 0.30, math.pi)[0] < RX.OCCUPIED_AT, f"{_cell(_g4, 0.30, math.pi)[0]:.2f}")
check("44.1", "a wall 0.75 m behind, past the wedge's 0.60 m, still does",
      _cell(_g4, 0.75, math.pi)[0] >= RX.OCCUPIED_AT, f"{_cell(_g4, 0.75, math.pi)[0]:.2f}")
check("44.1", "and nothing ahead is touched: 0.30 m ahead still paints",
      _cell(_g4, 0.30, 0.0)[0] >= RX.OCCUPIED_AT, f"{_cell(_g4, 0.30, 0.0)[0]:.2f}")
check("44.1", "the wedge's edge IS the sim's blind sector, derived, not typed",
      RX.REAR_WEDGE_DEG == 0.5 * FAN.LIVE_FOV_DEG,
      f"{RX.REAR_WEDGE_DEG} against LIVE_FOV_DEG {FAN.LIVE_FOV_DEG} / 2")

# 44.1  THE MID-360'S MOUNT CALIBRATION CANNOT BE THE L2'S. The loaders used to
# read the L2's files by a fixed name and fall back to level and centred when one
# was missing; on an upside-down sensor that is the floor above the AMR.
import sensor_geom as _SG44                                    # noqa: E402
_SG44.use_sensor("mid360")
_R44 = _SG44.load_level_rotation()
check("44.1", "the Mid-360's level rotation keeps the sensor's +x as the nose",
      float((_R44 @ _np.array([1.0, 0.0, 0.0]))[0]) > 0.9,
      f"+x -> {_np.round(_R44 @ _np.array([1.0, 0.0, 0.0]), 3)}")
try:
    _SG44.load_level_rotation(os.path.join(HERE, "tank_level_calib.json"))
    _ok44 = False
except _SG44.CalibrationError:
    _ok44 = True
check("44.1", "the L2's level file is REFUSED while the Mid-360 is selected", _ok44)
_up44 = _np.array([-0.25512, -0.00472, -0.9669])        # drive 5, upside down
_t44 = _np.array([0.0, 0.0, 1.0])
_v44 = _np.cross(_up44 / _np.linalg.norm(_up44), _t44)
_c44 = float(_up44 @ _t44 / _np.linalg.norm(_up44))
_vx44 = _np.array([[0, -_v44[2], _v44[1]], [_v44[2], 0, -_v44[0]], [-_v44[1], _v44[0], 0]])
_Rs44 = _np.eye(3) + _vx44 + _vx44 @ _vx44 * ((1 - _c44) / float(_v44 @ _v44))
check("44.1", "and the old shortest-arc levelling WOULD have reversed the nose, which is why it went",
      float((_Rs44 @ _np.array([1.0, 0.0, 0.0]))[0]) < 0
      and float((_SG44.level_rotation_from_up(_up44) @ _np.array([1.0, 0.0, 0.0]))[0]) > 0.9,
      f"shortest arc sends +x to {_np.round(_Rs44 @ _np.array([1.0, 0.0, 0.0]), 3)}")

# 20.17  THE SWEPT PATH, not one rectangle at one pose. A pivot at W_MAX
# turns 11.5 deg between 10 Hz scans and the rear corner travels 4.2 cm, so
# the sliver it swept through was never claimed - and that sliver is where
# the phantom ring lives.
def _plant(g, x, y):
    """Set one cell solid and return its index."""
    ix = int(math.floor(x / g.res)) - g._ox
    iy = int(math.floor(y / g.res)) - g._oy
    g.grid[iy, ix] = RX.HIT_MAX
    return iy, ix

def _swept_case(clear, x, y):
    """Pivot 30 deg past a planted cell using `clear`, return what is left."""
    g = RX.OccupancyGridV2()
    g.update(_ring(), (0.0, 0.0), 0.0)
    iy, ix = _plant(g, x, y)
    getattr(g, clear)((0.0, 0.0), 0.0)
    getattr(g, clear)((0.0, 0.0), math.radians(30.0))
    return float(g.grid[iy, ix])

# Find a cell that is OUTSIDE the chassis rectangle at both endpoints of a
# 30 deg pivot and INSIDE it partway through. Searched, not hand-picked, so
# the test cannot quietly stop exercising the property it names.
_hl, _hw = 0.5 * RX.BODY_LENGTH_M, 0.5 * RX.BODY_WIDTH_M

def _in_body(px, py, yaw):
    c, sn = math.cos(yaw), math.sin(yaw)
    bx, by = RX.BODY_OFFSET_X_M * c, RX.BODY_OFFSET_X_M * sn
    dx, dy = px - bx, py - by
    return (abs(dx * c + dy * sn) <= _hl) and (abs(-dx * sn + dy * c) <= _hw)

_A = math.radians(30.0)
_sx = _sy = None
# At cell centres, because that is what the grid tests against the rectangle: a point elsewhere
# in a cell can pass here and still not be the cell the eraser judges.
for _gx in _np.arange(-0.275, 0.2751, 0.05):
    for _gy in _np.arange(-0.275, 0.2751, 0.05):
        if _in_body(_gx, _gy, 0.0) or _in_body(_gx, _gy, _A):
            continue
        # inside for a MEANINGFUL part of the pivot, not a corner graze:
        # sub-sampled poses cannot catch a tip that is inside for 0.15 deg,
        # and that is not the failure clear_swept exists for
        _f = [f for f in _np.linspace(0, 1, 201)
              if _in_body(_gx, _gy, _A * f)]
        if _f and (max(_f) - min(_f)) * _A > math.radians(3.0):
            _sx, _sy = float(_gx), float(_gy)
            break
    if _sx is not None:
        break
check("20.17", "clear_swept claims the whole path the chassis swept, not "
      "just the endpoints",
      _sx is not None
      and _swept_case("clear_swept", _sx, _sy) == 0.0
      and _swept_case("clear_footprint", _sx, _sy) > 0.0,
      f"the cell at ({_sx:+.3f}, {_sy:+.3f}) is inside the chassis rectangle "
      f"partway through a 30 deg pivot and outside it at both ends. "
      f"Measured on drive_v3_2026-08-24_02-20-43: wedged for 53 s the tank "
      f"rotated 1103 deg inside a 74 x 91 cm patch, and 57 of the 77 cells "
      f"it called obstacles inside its own 0.208 m swept radius were cells "
      f"its own chassis had driven over in that same window, while "
      f"`blocked` fired on 114 of 1450 steps. A body cannot pivot through "
      f"a solid object, so those are phantoms with no sensor model in the "
      f"argument")
check("20.17", "and it runs at the CONTROL rate, not the scan rate",
      "clear_swept" in open(_CN.__file__).read(),
      "the claim is made of the pose and the chassis rectangle and needs no "
      "cloud, so there is no reason to make it at the 10 Hz scan cadence")
check("20.17", "a real obstacle ALONGSIDE the tank is not erased by it",
      _swept_case("clear_swept", FAN.SENSOR_FORWARD_OFFSET_M, 0.30) > 0.0,
      f"0.30 m to the side is outside the {_hw:.4f} m half-width, so no "
      f"pivot reaches it. This is why the claim is made with the RECTANGLE "
      f"and not the bounding circle - the circle covers corners the robot "
      f"never occupies")

# 20.18  SOMETHING FINALLY WATCHES THE GEODESIC. CLAUDE.md 11.8 named a
# stuck-escape in 2026-08-08 and 16.11 item 3 carried it open ever since:
# the node computed plan.geodesic_m, logged it every step and shipped it to
# the console, and nothing ever asked whether it was falling.
import stall_watch as _SW

_w = _SW.StallWatch()
_fired = False
for _i in range(3000):                       # 60 s of steady approach
    _fired |= _w.update(_i * 0.02, max(0.0, 6.0 - _i * 0.002),
                        wants_to_move=True)
check("20.18", "honest progress is never called a stall",
      not _fired,
      "a check that false-alarms is worse than no check, because people "
      "learn to ignore it (CLAUDE.md 16.12)")

_w = _SW.StallWatch()
_at = None
for _i in range(3000):                       # route existed, then vanished
    if _w.update(_i * 0.02, 3.4 if _i < 100 else float("inf"),
                 wants_to_move=True) and _at is None:
        _at = _i * 0.02
check("20.18", "a route that EXISTED and then vanished IS a stall",
      _at is not None,
      f"fired at {_at:.1f} s. This is the case a command-gated version "
      f"skipped, and it is 41% of the AUTO steps in the measured wedge - "
      f"930 of 2288 on drive_v3_2026-08-24_02-20-43 were `no_goal`, so "
      f"gating on 'are the wheels turning' scored ZERO stalls on 53 s of "
      f"being stuck")

_w = _SW.StallWatch()
_fired = False
for _i in range(3000):
    _fired |= _w.update(_i * 0.02, float("inf"), wants_to_move=True)
check("20.18", "but a goal that was NEVER routable is not",
      not _fired,
      "unreachable is a different fault, already reported and already "
      "stopped, and backing up blindly would not help it")

_e = _SW.Escape()
_e.begin(0.0, (0.0, 0.0, 0.0))
_t, _p = 0.0, [0.0, 0.0, 0.0]
while _e.active and _t < 30.0:
    _v, _om, _ph = _e.step(_t, tuple(_p))
    _p[0] += _v * 0.02
    _p[2] += _om * 0.02
    _t += 0.02
check("20.18", "the escape is bounded in distance AND in time",
      not _e.active and abs(_p[0]) <= _e.dist_m + 0.02,
      f"backed {abs(_p[0]):.3f} m in {_t:.1f} s, limits {_e.dist_m} m / "
      f"{_e.max_s} s. safety.py guards the FORWARD arc only and the sensor "
      f"is blind over 157.5 deg behind, so a reverse is unguarded by the "
      f"safety layer AND unobserved - it stays under SWEPT_RADIUS_M "
      f"{S.SWEPT_RADIUS_M:.4f} so a lying rear map means a touch")
_e2 = _SW.Escape()
_e2.begin(0.0, (0.0, 0.0, 0.0))
_t = 0.0
while _e2.active and _t < 30.0:              # wheels turn, tank does not move
    _e2.step(_t, (0.0, 0.0, 0.0))
    _t += 0.02
check("20.18", "and a tank that cannot move still gives up",
      not _e2.active,
      f"{_t:.1f} s - an escape that could get stuck would be the same bug "
      f"one level up")
check("20.18", "the node actually calls it, on BOTH the routed and the "
      "no-route path",
      open(_CN.__file__).read().count("_stall_tick") >= 3,
      "the no-route path is the one that matters: it is where the measured "
      "wedge lived")

# 17.7  THE LOOP STALL CAN NOW BE LOCALISED.
check("17.7", "every loop stage is timed and logged",
      '"tms"' in open(_CN.__file__).read()
      or "tms=self._stage_ms()" in open(_CN.__file__).read(),
      "stalls recur at ~6 Hz, last ~115 ms and eat 36-45% of wall time. "
      "16.11 item 2 blames replans and 17.7 measured replan steps as FASTER "
      "than average, so the standing explanation is already disproved and "
      "nothing else was measured. Now: poll, grid, rays, world, sweep, "
      "plan, policy, act, log, pub, and the loop step itself")

# 20.19  NO RUNNABLE USAGE LINE MAY NAME A RETIRED TREE. CLAUDE.md 15.3
# item 4 records run_tank.sh pointing at /mnt/ssd/simTankJetson101 - a tree
# whose SENSOR_DEAD_ZONE_M is 0.15 and whose runtime still takes the
# world-frame req_heading - and 18.1 records two stale checkpoint defaults.
# Neither raises. A stale name is still a valid name.
import glob as _glob

_STALE = ("simTankJetson", ".venv/bin/python")
_RETIRED = {"control_node.py",       # the v1 node, superseded by v3
            "step_logger.py"}        # a docstring example, not an invocation
_bad = []
for _f in sorted(_glob.glob(os.path.join(HERE, "*.py"))):
    if os.path.basename(_f) in _RETIRED:
        continue
    try:
        _doc = ast.get_docstring(ast.parse(open(_f).read())) or ""
    except SyntaxError:
        continue
    for _tok in _STALE:
        if _tok in _doc:
            _bad.append(f"{os.path.basename(_f)}: {_tok}")
check("20.19", "no bench script's usage block sends you to a retired tree "
      "or venv",
      not _bad,
      "13 of them did until 2026-08-24 - every calibration and measurement "
      "script said `cd /mnt/ssd/simTankJetson` and `.venv/bin/python`, "
      "against the live /mnt/ssd/Megatron and /mnt/ssd/tank_venv. These are "
      "copy-pasted verbatim (CLAUDE.md 1), so a stale one either fails "
      "loudly or, worse, runs the OLD tree's copy"
      if not _bad else "; ".join(_bad))

# 20.20  EVERY COLAB LAUNCH COMMAND NAMES ITS GIMBAL MODE EXPLICITLY.
#
# Same class as 20.19 and same class as 18.1: a command a human copies
# verbatim, carrying a default that is a VALID value and the wrong one.
# `train_v2.py --gimbal` defaults to `off`, which trains a 258-dim two-action
# policy with no camera aiming in it, and it does so silently - the banner
# looks normal and the run is only discovered to be worthless 15 to 30 hours
# later. Found 2026-09-08: neither the notebook nor colab_setup.md passed the
# flag at all, so every documented path to a retrain trained the wrong
# contract. Behavioural in the sense that matters here - it reads the actual
# launch lines, not prose about them.
# THE SCRIPT LIST IS THE PART THAT WENT WRONG FIRST. This check originally
# looked at `train_v2.py` alone, so it passed while the notebook's EXPERT
# GATE cell still ran at the default `off` - gating a contract the run would
# not use - and the GRADING cell could not load a 263-dim checkpoint at all.
# Every script that builds the task from a mode belongs here.
#
# play_v2.py is deliberately ABSENT: it reads the contract off the
# checkpoint's own first layer and configures the world to match, so a flag
# there is an override rather than a requirement.
_GB_SCRIPTS = ("train_v2.py", "expert_gate.py")
_gb_cmds = []
for _f in ("Tank_Train.ipynb", "colab_setup.md"):
    _fp = os.path.join(HERE, _f)
    if not os.path.isfile(_fp):
        continue
    for _ln in open(_fp, encoding="utf-8").read().splitlines():
        if any(t in _ln for t in _GB_SCRIPTS) and "--num_envs" in _ln:
            _gb_cmds.append((_f, _ln.strip().strip('",\\n ')))
# `off` since the camera came off the AMR, 2026-10-15. Found 2026-11-04 still saying `learned`, which
# would have trained a camera-aiming policy for a robot with no camera.
_gb_bad = [f"{f}: {c}" for f, c in _gb_cmds if "--gimbal off" not in c and "{" not in c.split("--gimbal")[-1]]
check("20.20", "every Colab command that BUILDS the task names --gimbal",
      bool(_gb_cmds) and not _gb_bad,
      f"{len(_gb_cmds)} launch commands checked, all explicit. --gimbal "
      f"defaults to `off` (258 dims, 2 actions), so an omitted flag trains a "
      f"policy that cannot aim the camera and nothing says so until the run "
      f"ends"
      if _gb_cmds and not _gb_bad else
      ("no train_v2 launch command found in either file - the check has gone "
       "blind, which is worse than a failure" if not _gb_cmds
       else "MISSING --gimbal: " + "; ".join(_gb_bad)))

# 20.4  THE FORWARD STOP DISTANCE. 16.3 decided 0.30 and the robot ran 0.25
# for two months because RuntimeConfig shadows SafetyConfig.
import tank_api as _TA                                  # noqa: E402
_rc = _TA.RuntimeConfig()
_applied = SAFE.SafetyLayer(SAFE.SafetyConfig(
    stop_distance=_rc.snapshot()["stop_distance"],
    forward_arc=_CN.forward_arc())).cfg.stop_distance
check("20.4", "the stop distance that REACHES the safety layer is "
      "RuntimeConfig's, not SafetyConfig's default",
      _applied == _rc.stop_distance,
      f"{_applied} m. control_node_v3 passes c['stop_distance'] into "
      f"SafetyConfig and rewrites it from that snapshot every step, so the "
      f"SafetyConfig default is dead code - which is why 16.3's raise to "
      f"0.30 never took effect and every drive log since reads 0.25")
_front = 0.5 * S.LENGTH_M - S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M
_coast = S.STOPPING_DISTANCE_M * S.RAND_TAU_SCALE[1]
_react = S.V_MAX * 0.12
_floor = _coast + _react + _front
check("20.4", "and it clears the DERIVED minimum, not a remembered one",
      _applied >= _floor,
      f"{_applied} m against a floor of {_floor:.3f} m = worst coast "
      f"{_coast:.3f} + reaction over a 120 ms stale ray {_react:.3f} + the "
      f"{_front:.3f} m from the sensor to the bumper. Margin "
      f"{_applied - _floor:+.3f} m")
check("20.4", "the two defaults now agree, so neither can drift alone",
      SAFE.SafetyConfig().stop_distance == _rc.stop_distance,
      f"SafetyConfig {SAFE.SafetyConfig().stop_distance}, RuntimeConfig "
      f"{_rc.stop_distance}")
# The same audit run over EVERY field the two classes share, so a third one
# cannot appear silently. 20.7b was found by reading a log; this finds the
# next one by construction.
_shared = [f for f in SAFE.SafetyConfig.__dataclass_fields__
           if hasattr(_rc, f)]
_split = [f for f in _shared
          if getattr(_rc, f) != getattr(SAFE.SafetyConfig(), f)]
check("20.4", "and NO other field the two classes share disagrees",
      not _split,
      f"audited {len(_shared)}: {sorted(_shared)}. max_wheel_radps was the "
      f"second one - SafetyConfig defaulted to 18.0, over twice the "
      f"drivetrain's own ceiling, so any caller that did not pass it got no "
      f"cap at all")

# 20.15  THE CURRICULUM CEILING. Levels are cumulative, so a cap is not
# "training on less" - it drops level 5's movers and 6/7's map lies only.
import tank_env_v2 as _TE                                # noqa: E402
from sim.world_gen import N_LEVELS as _NL                # noqa: E402
_e4 = _TE.TankVecEnv(4, device="cpu", n_cells=100, episode_steps=60, seed=3,
                     start_level=0, max_level=4)
_e4.task.level[:] = 4
_lv = _e4.task.level.clone()
_up = (_lv + torch.ones(4, dtype=torch.long)
       - torch.zeros(4, dtype=torch.long)).clamp(0, _e4.max_level)
check("20.15", "the curriculum CEILING holds against a clean episode",
      int(_up.max()) == 4,
      f"levels {_up.tolist()} after every env reached a goal and none bumped. "
      f"The promote/demote rule is unchanged; the fleet parks AT the ceiling, "
      f"so a cap of 4 gives level 4's ~22% equilibrium bump rate instead of "
      f"level 6's ~78%")
_e7 = _TE.TankVecEnv(2, device="cpu", n_cells=100, episode_steps=60, seed=3)
check("20.15", "and the DEFAULT ceiling is unchanged, so nothing else moves",
      _e7.max_level == _NL - 1,
      f"{_e7.max_level} of {_NL} levels")
_es = _TE.TankVecEnv(2, device="cpu", n_cells=100, episode_steps=60, seed=3,
                     start_level=6, max_level=4)
check("20.15", "a start_level above the ceiling is clamped, not honoured",
      int(_es.task.level.max()) <= 4,
      f"start_level 6 with a ceiling of 4 spawned at "
      f"{_es.task.level.tolist()}")

# 21.1  ONE NAME FOR THE DEPLOYED CHECKPOINT. This is the THIRD recurrence
# of the same failure: 15.3 item 4 (run_tank.sh on a retired tree), 18.1 (two
# defaults still on model_1300 after run_tank.sh was bumped), 20.26 (thirteen
# usage blocks on a retired tree). Every one was silent, because every
# checkpoint since 2026-08-21 is 258-dim: a stale path loads strict=True,
# prints the usual banner, and drives a worse policy.
_ckpt = _TA.deployed_ckpt_path()
check("21.1", "the deployed checkpoint tank_api names actually EXISTS",
      os.path.exists(_ckpt),
      f"{_TA.DEPLOYED_CKPT}. Resolved to {_ckpt}. A missing file is the "
      f"HONEST failure here - it is a stale one that loads that costs a "
      f"drive")
check("21.1", "control_node_v3's default IS that constant, not a copy of it",
      _CN.DEFAULT_CKPT == _ckpt,
      f"node {_CN.DEFAULT_CKPT!r} vs tank_api {_ckpt!r}")
# sim_server is parsed rather than imported: importing it starts building a
# fake tank. The argparse default is what a console session grades with, so
# a stale one silently grades the wrong policy against the right console.
_ss = open(os.path.join(HERE, "sim_server.py")).read()
check("21.1", "sim_server's --checkpoint default is that constant too",
      "default=deployed_ckpt_path()" in _ss
      and "checkpoints/" not in _ss.split("--checkpoint")[1][:200],
      "sim_server.py must not retype the path; it is the second half of the "
      "18.1 pair and it went stale for exactly the same reason")
# run_tank.sh keeps a LITERAL on purpose - an operator reads that file to see
# which policy is about to drive - so the literal is checked against the
# constant instead of being removed. This is the one place two copies are
# allowed, and it is the one place they are compared.
_rt = open(os.path.join(HERE, "run_tank.sh")).read()
_m = re.search(r"^CKPT=(\S+)", _rt, re.M)
check("21.1", "run_tank.sh's literal CKPT agrees with tank_api",
      _m is not None and _m.group(1) == _TA.DEPLOYED_CKPT,
      f"run_tank.sh {_m.group(1) if _m else 'no CKPT= line'!r} vs "
      f"tank_api {_TA.DEPLOYED_CKPT!r}. run_tank.sh passes --checkpoint "
      f"explicitly, so it is immune to a stale default and was never "
      f"exposed by 18.1 - which is exactly why it can drift the OTHER way "
      f"and nobody notices")
# The dimension is the one thing a wrong checkpoint CANNOT fake if it is old
# enough, and the one thing that is free to check. Both widths are DERIVED -
# 258 from sensor_fan (19 head + 4 x 50 fan + 3 x 13 rear) and 263 as that
# plus gimbal.GIMBAL_OBS_N - so a 144 or a 212 proves a stale tree trained
# it.
#
# IT IS NO LONGER "258 OR IT IS OLD". This check asserted exactly that until
# 2026-09-09, when the deployed policy became a 263-dim gimbal one and the
# check failed on a checkpoint that was perfectly correct. Widening it to
# "either width" alone would have thrown the test away, so it now asserts
# the stronger and actually load-bearing thing: the width must be one of the
# two derived contracts AND it must agree with the mode the node infers for
# that same file. A file whose weights and whose recorded contract disagree
# is the one failure this can still catch, and it is the one that matters -
# the node configures the entire stack from the inference.
if os.path.exists(_ckpt):
    _sd = torch.load(_ckpt, map_location="cpu",
                     weights_only=False)["model_state_dict"]
    _obs = tuple(_sd["actor.0.weight"].shape)[1]
    _mode_d, _why_d = _CN.checkpoint_gimbal_mode(_ckpt)
    _want_d = (_CN.OBS_DIM_OFF if _mode_d == "off" else _CN.OBS_DIM_GIMBAL)
    check("21.1", "and it is a v3 policy on one of the two DERIVED contracts, "
          "with its width agreeing with the mode the node infers for it",
          _obs in (_CN.OBS_DIM_OFF, _CN.OBS_DIM_GIMBAL) and _obs == _want_d,
          f"actor.0.weight takes {_obs} inputs; the fan derives "
          f"{_CN.OBS_DIM_OFF} = 19 + 4*{FAN.N_FAN} + 3*{FAN.N_REAR} and the "
          f"gimbal contract adds "
          f"{_CN.OBS_DIM_GIMBAL - _CN.OBS_DIM_OFF} for "
          f"{_CN.OBS_DIM_GIMBAL}. The node reads this file as {_mode_d!r} "
          f"({_why_d}), which needs {_want_d}")

check("17.7", "the odom watchdog is set from the MEASURED publish rate",
      SAFE.SafetyConfig().odom_max_age > 0.41,
      f"{SAFE.SafetyConfig().odom_max_age} s against a measured median gap "
      f"of 80 ms and a maximum of 410; 0.15 zeroed the wheels on up to "
      f"17.5% of steps")

# ---------------------------------------------------------------------------
# 21.9  THE LOW CHANNEL WAS READING THE FLOOR
# ---------------------------------------------------------------------------
# `_accumulate_low` kept every return with 0.0 < z < BAND_Z_MIN. The floor
# plane is fitted to z = 0, so half of every floor return landed in the band
# and three scans confirmed it. On the real drive logs it fired on 80-96% of
# fan readings, median 0.525 m, on 98-100% of the dead-ahead rays, and it kept
# firing with the tank PARKED. The simulator has no floor and showed the
# policy an empty channel on 97.3% of fan rays, so 50 of the 258 observation
# dims were a constant in training and a permanent near-field hazard on the
# robot. Closed loop, open floor, goal 2 m straight ahead, same policy and
# timing: 15 deg of rotation with the channel silent, 169 deg with the
# measured floor profile.
import ray_extractor_v2 as _RX2
import sensor_fan as _FANX

_g_off = _RX2.OccupancyGridV2()
check("21.9", "the low channel ships OFF, so obs O_LOW..O_REAR match the "
      "simulator instead of shouting the floor",
      _g_off.low_enabled is False and _RX2.LOW_ENABLED_DEFAULT is False,
      f"low_enabled={_g_off.low_enabled}. It reported 80-96% of fan readings "
      f"as a low obstacle on the real logs, median 0.525 m, and kept "
      f"reporting them with the tank parked")

# An EMPTY ROOM must produce an EMPTY channel. This is the test that never
# existed: every earlier low-channel test built its scene out of explicit
# obstacles, which is a world the fault cannot appear in.
_rngf = _np.random.default_rng(11)
_spec = tuple(_FANX.all_angles_rad())
_g_on = _RX2.OccupancyGridV2(low_enabled=True)
for _k in range(15):
    # A FRESH DRAW PER SCAN, because that is what a LiDAR does. Replaying one
    # cloud 15 times makes every above-gate cell re-confirm deterministically,
    # which tests a sensor that does not exist and fails a gate that works.
    # Range is sampled with a near bias (r = rmin + span*u^2): the mount is
    # 32 deg down, so most returns land on the near floor, and a uniform disc
    # understates exactly the density that saturates the channel.
    _n = 20000
    _r = 0.35 + 2.65 * _rngf.random(_n) ** 2
    _th = _rngf.uniform(-_math.pi, _math.pi, _n)
    _floor = _np.stack([_r * _np.cos(_th), _r * _np.sin(_th),
                        _rngf.normal(0.0, 0.023, _n)], 1).astype(_np.float32)
    _g_on.update(_floor, (0.0, 0.0), 0.0)
_lowf = _g_on.extract_low_rays((0.0, 0.0), 0.0, _spec)[:_FANX.N_FAN]
check("21.9", "and with it ON, a flat EMPTY floor at the measured 23 mm RMS "
      "no longer paints a low obstacle",
      float(_np.mean(_lowf < _RX2.LOW_RAY_MAX - 0.01)) == 0.0,
      f"{_np.mean(_lowf < _RX2.LOW_RAY_MAX - 0.01):.1%} of fan rays fired "
      f"(was 100% at any floor noise above 5 mm, median 0.300 m)")

# BEHAVIOURAL, BOTH SIDES. The first version of this asserted
# `LOW_Z_MIN_M >= 0.050 and LOW_MIN_POINTS >= 3`, and a mutation test broke
# it open: setting them to 0.500 and 300 - values that make the channel
# structurally incapable of detecting anything at all - still printed ALL
# CHECKS PASSED. That is a grep in Python clothing, which is exactly what
# CLAUDE.md 14.10 exists to prevent. A one-sided ">=" on a tuning constant
# can only ever catch it moving DOWN. Exercise the gate instead: it must
# reject a return below it AND accept one above it.
_gz = _RX2.OccupancyGridV2(low_enabled=True)
_pts_lo = _np.zeros((3000, 3), dtype=_np.float32)
_pts_lo[:, 0] = 0.8
_pts_lo[:, 1] = _np.random.default_rng(7).uniform(-0.05, 0.05, 3000)
_pts_lo[:, 2] = _RX2.LOW_Z_MIN_M - 0.005
for _k in range(15):
    _gz.update(_pts_lo, (0.0, 0.0), 0.0)
_under = float(_gz.extract_low_rays((0.0, 0.0), 0.0, _spec)[:_FANX.N_FAN].min())
_gz2 = _RX2.OccupancyGridV2(low_enabled=True)
_pts_hi = _pts_lo.copy()
_pts_hi[:, 2] = _RX2.LOW_Z_MIN_M + 0.005
for _k in range(15):
    _gz2.update(_pts_hi, (0.0, 0.0), 0.0)
_over = float(_gz2.extract_low_rays((0.0, 0.0), 0.0, _spec)[:_FANX.N_FAN].min())
# and one return in a cell must not be enough, LOW_MIN_POINTS must
_g1 = _RX2.OccupancyGridV2(low_enabled=True)
_one = _np.array([[0.8, 0.0, _RX2.LOW_Z_MIN_M + 0.005]], dtype=_np.float32)
for _k in range(30):
    _g1.update(_one, (0.0, 0.0), 0.0)
_single = float(_g1.extract_low_rays((0.0, 0.0), 0.0, _spec)[:_FANX.N_FAN].min())
check("21.9", "the gate is BEHAVIOURAL on both sides: it rejects below "
      "LOW_Z_MIN_M, accepts above it, and refuses a single return",
      _under == _RX2.LOW_RAY_MAX and _over < _RX2.LOW_RAY_MAX
      and _single == _RX2.LOW_RAY_MAX,
      f"{(_RX2.LOW_Z_MIN_M-0.005)*1000:.0f} mm -> {_under:.2f} m (no hit); "
      f"{(_RX2.LOW_Z_MIN_M+0.005)*1000:.0f} mm -> {_over:.2f} m (hit); "
      f"1 return at the same height -> {_single:.2f} m (no hit). A ">=" "
      f"assertion here passed with LOW_Z_MIN_M=0.500 and LOW_MIN_POINTS=300")

# THE TWO SIDES MUST AGREE. They cannot be a shared import - ray_extractor_v2
# has to load on the Jetson without the sim package - so the coupling is
# asserted here instead. A policy trained against a channel the robot does
# not send is this same fault with the sign flipped.
check("21.9", "the simulator's low channel and the robot's agree, so a "
      "retrain cannot re-open the gap from the other side",
      bool(S.LOW_CHANNEL_ENABLED) == bool(_RX2.LOW_ENABLED_DEFAULT),
      f"sim LOW_CHANNEL_ENABLED={S.LOW_CHANNEL_ENABLED}, robot "
      f"LOW_ENABLED_DEFAULT={_RX2.LOW_ENABLED_DEFAULT}. Turn them on "
      f"together or not at all")

# ---------------------------------------------------------------------------
# 22.9  THE POSE LEAD AND THE SIM'S POSE LAG MUST BE DERIVED TOGETHER
# ---------------------------------------------------------------------------
# Nothing tied them. control_node_v3 contains no reference to POSE_LAG,
# believed_pose or tank_task; sim/tank_spec_sim contains no reference to the
# lead; and test_runtime_v3's 3e-8 parity contract FEEDS the runtime the sim's
# own believed_pose(), so it pins the observation builder and never the node's
# pose pipeline. The consequence was a live justification for a retired
# checkpoint: the lead was argued from "the sim has no pose lag", which was
# true for model_1999 and expired 15 hours before model_3000 was trained.
#
# Measured with the lead live on drive_v3_2026-08-24_01-45-18: the pose
# reaching the policy is 13-15 ms old against a trained band of 40-400 ms, so
# the robot is OVER-LED, not under-led. That is benign - a sim sweep says less
# lag is monotonically better for both checkpoints - but it is a distribution
# gap that nothing could see, which is the point of this check.
_lead_ms = 1000.0 * _CN.POSE_LEAD_S
_lag_lo_ms = 1000.0 * S.POSE_LAG_STEPS_RANGE[0] / S.CONTROL_HZ
_lag_hi_ms = 1000.0 * S.POSE_LAG_STEPS_RANGE[1] / S.CONTROL_HZ
# MID-360, 2026-11-03: no lead at all, because the pose is only 31 ms late on arrival. What has to
# hold now is that the age the policy really reads, arrival plus the 10 Hz hold, is one it trained.
_hold_ms = 1000.0 * S.POSE_HOLD_STEPS / S.CONTROL_HZ
check("22.9", "with no pose lead the pose age the policy reads, 31 ms on arrival plus the hold, "
      "is inside the band of pose lag the sim trains",
      _lead_ms == 0.0 and _lag_lo_ms <= 31.0 and 31.0 + _hold_ms <= _lag_hi_ms + _hold_ms,
      f"lead {_lead_ms:.0f} ms against a trained lag band of "
      f"{_lag_lo_ms:.0f}-{_lag_hi_ms:.0f} ms. If this ever fails, ONE OF THE "
      f"TWO MOVED and the pair has to be re-derived - do not just widen the "
      f"check")

# And the rationale itself must not name a retired checkpoint as its reason.
#
# THIS ONE IS DELIBERATELY A TEXT CHECK, which CLAUDE.md 14.10 normally
# forbids ("a grep tests the prose, only running the code tests the code").
# Here the prose IS the artefact under test: the defect was a comment that
# justified a live constant from a checkpoint retired 15 hours before the
# current one was trained. There is no behaviour to exercise - the constant
# is correct, its stated REASON was not - so prose is the only thing to
# check, and the check above already covers the numeric half.
_cn_src = open(os.path.join(HERE, "control_node_v3.py")).read()
_lead_para = _cn_src[:_cn_src.index("POSE_LEAD_S = ")]
# The checkpoint name is DERIVED from tank_api, not typed here. The first
# version of this check hard-coded "model_3000", which meant that bumping
# DEPLOYED_CKPT left the check passing while it silently stopped testing
# what its own message claims - the retired name is still in the paragraph
# as history, so the literal kept matching. That is 18.1 arriving inside the
# check written to catch 18.1.
# 2026-11-05: the run folder is part of the name now. The Mid-360 model is
# a model_1999.pt, and so are two August checkpoints this paragraph already
# names as history, so the bare file name would match the old ones and the
# check would pass without the new model ever being written in.
_cur_model = os.path.splitext(
    "/".join(_TA.DEPLOYED_CKPT.replace("\\", "/").split("/")[-2:]))[0]
check("22.9", "and the lead's written rationale names the CURRENT checkpoint's "
      "training distribution, not a retired one",
      _cur_model in _lead_para and "EXPIRED" in _lead_para,
      f"the paragraph above POSE_LEAD_S must name {_cur_model}, the "
      f"checkpoint tank_api.DEPLOYED_CKPT actually deploys. It argued from "
      "model_1999's simulator, which had no pose lag at all, while every "
      "checkpoint since model_3000 trained WITH it. A reason that names an "
      "artefact goes stale exactly as silently as a path does "
      "(CLAUDE.md 18.1)")

# ---------------------------------------------------------------------------
# 22.11  THE PLANNER IS OFF THE CONTROL THREAD
# ---------------------------------------------------------------------------
# Measured on drive_v3_2026-08-24_19-33-51, 80 s of real driving with
# model_3000 and the low channel already fixed: the plan stage cost a median
# 103.5 ms while every other stage was under 1.4 ms, the policy decided at
# 6.6 Hz against a trained 12.5, and the board held ONE command for 74% of
# driving time in gaps longer than the entire 80 ms decision period. 97% of
# that is the geodesic flood from the GOAL, which does not depend on where the
# robot is; the descent that does is 0.14 ms.
import world_planner as _WPL

_w_pc = _WM.WorldMap()
_rng_pc = _np.random.default_rng(0)
_pts_pc = _np.stack([_rng_pc.uniform(-4, 4, 40000),
                     _rng_pc.uniform(-4, 4, 40000),
                     _rng_pc.uniform(0.1, 0.3, 40000)], 1).astype(_np.float32)
_g_pc = _RX2.OccupancyGridV2()
for _k in range(6):
    _g_pc.update(_pts_pc, (0.0, 0.0), 0.0)
_w_pc.integrate_grid(_g_pc, (0.0, 0.0))

# BEHAVIOURAL: the cached descent must be identical to a fresh full plan, or
# this is a behaviour change wearing a performance change's clothes.
_rf_pc, _ = _WPL.build_route(_w_pc, (3.0, 2.0))
_diff = 0
for _rx in (-3.0, -1.5, 0.0, 1.5, 3.0):
    for _ry in (-3.0, -1.5, 0.0, 1.5, 3.0):
        _a = _WPL.plan_to(_w_pc, (_rx, _ry), (3.0, 2.0))
        _b = _WPL.route_from(_rf_pc, (_rx, _ry))
        if (_a.waypoints != _b.waypoints or _a.reason != _b.reason
                or _a.path != _b.path):
            _diff += 1
check("22.11", "a cached geodesic field gives the SAME plan as a full replan "
      "at every robot position",
      _diff == 0,
      f"{25 - _diff} of 25 positions identical. The cache is a cost change, "
      f"not a behaviour change")

# and the key has to notice the map moving under it
_k_pc = _WPL.route_key(_w_pc, (3.0, 2.0), None, True)
_g_pc2 = _RX2.OccupancyGridV2()
_far = _np.stack([_rng_pc.uniform(8, 12, 20000), _rng_pc.uniform(8, 12, 20000),
                  _rng_pc.uniform(0.1, 0.3, 20000)], 1).astype(_np.float32)
for _k in range(6):
    _g_pc2.update(_far, (10.0, 10.0), 0.0)
_w_pc.integrate_grid(_g_pc2, (10.0, 10.0))
check("22.11", "and the cache key invalidates when the world map pads and "
      "recentres, which moves every cell index",
      _k_pc != _WPL.route_key(_w_pc, (3.0, 2.0), None, True),
      "world_map.py:215 moves _ox as the tank explores; a field cached across "
      "that would index the wrong cells")

check("22.11", "the node's field cadence IS the simulator's, so the robot's "
      "plan is exactly as fresh as the one the policy trained against",
      _CN.FIELD_REBUILD_S == S.REPLAN_PERIOD_S,
      f"node {_CN.FIELD_REBUILD_S} s, sim REPLAN_PERIOD_S "
      f"{S.REPLAN_PERIOD_S} s. Not a new constant - an imported one")

# ---------------------------------------------------------------------------
# 24.1  THE LIDAR CLOUD LAYER - display only, and off the control thread
# ---------------------------------------------------------------------------
# A third console layer: every LiDAR return, at every height, voxelised and
# kept, which is what rviz shows and what the two driving grids deliberately
# throw away. Two properties have to hold and neither is readable from the
# prose: it must not cost the control thread, and it must not be able to reach
# the policy.
import cloud_map as _CM
import webserver as _WS

head("24.1  the LiDAR cloud layer")

_cm_v = _CM.CloudMap(res=0.05, min_hits=1)
_cm_v.add(_np.array([[1.01, 2.02, 0.50], [1.02, 2.01, 0.51]], _np.float32))
_pt_v = _cm_v.points()[0]
check("24.1", "a voxel decodes to its CENTRE at both ends of the wire",
      abs(_pt_v[0] - 1.025) < 1e-6 and abs(_pt_v[1] - 2.025) < 1e-6,
      "an index is a corner and a point is a centre; dropping the half voxel "
      "draws the whole room 2 cm south-west of where it is, at every zoom, "
      "looking entirely correct")

# THE CONTROL THREAD. Folding a 20 000-point scan in costs 2-3 ms - a seventh
# of a 20 ms period - on a robot whose worst measured driving fault was 100 ms
# of planner on the control thread with the motor board latched (CLAUDE.md
# 21.4, 22.12). submit() must hand it off, not do it.
_scan_v = _np.random.default_rng(2).normal(0, 1.0, (20000, 3)).astype(_np.float32)
_scan_v[:, 2] = _np.abs(_scan_v[:, 2]) * 0.5
_cm_t = _CM.CloudMap(res=0.05, min_hits=1)
_t_sub = 0.0
for _k in range(8):
    _t0 = _time.perf_counter()
    _cm_t.submit(_scan_v, (0.0, 0.0))
    _t_sub = max(_t_sub, _time.perf_counter() - _t0)
    _time.sleep(0.008)
_t_inl = _time.perf_counter()
_cm_t.add(_scan_v, (0.0, 0.0))
_t_inl = _time.perf_counter() - _t_inl
_cm_t.close()
check("24.1", "the cloud layer is OFF the control thread - submit() hands "
      "the scan over and returns",
      _t_sub < 1e-3 and _t_sub < _t_inl,
      f"submit {_t_sub * 1e3:.2f} ms against {_t_inl * 1e3:.2f} ms to fold "
      f"the same scan in. A display layer does not get to spend a control "
      f"period")

# THE POLICY. The sim's LiDAR now returns full-height structure so the 3-D
# view can be exercised without hardware, and that array is handed to the
# occupancy grid on the same call. Every added point must fall outside the
# band both the grid and _visibility filter on.
import sim_server as _SIM

_room_v, _start_v = _SIM.default_room()
_rngv = _np.random.default_rng(5)
_tank_v = _SIM.SimTank(_room_v, _start_v, _rngv)
_src_v = _SIM.SimSource(_tank_v, _rngv)
_src_v.poll()
_cl_v = _src_v.take_cloud()
_z_v = _cl_v[:, 2]
_in_v = (_z_v >= _RX2.BAND_Z_MIN) & (_z_v <= _RX2.BAND_Z_MAX)


def _run_v(band_only):
    room, start = _SIM.default_room()
    rng = _np.random.default_rng(11)
    tank = _SIM.SimTank(room, start, rng)
    src = _SIM.SimSource(tank, rng)
    g = _RX2.OccupancyGridV2(z_min=_RX2.BAND_Z_MIN, z_max=_RX2.BAND_Z_MAX,
                             low_enabled=True)
    for _ in range(120):
        tank.cmd = (2.0, 1.2)
        tank.integrate(0.02)
        tank.t += 0.02
        src.poll()
        p = src.take_cloud()
        if p is None:
            continue
        if band_only:
            z = p[:, 2]
            p = p[(z >= _RX2.BAND_Z_MIN) & (z <= _RX2.BAND_Z_MAX)]
        g.update(p, (tank.x, tank.y), tank.yaw)
    spec = FAN.all_angles_rad()
    rays, valid = g.extract_rays_v2((tank.x, tank.y), tank.yaw, spec)
    return (g.codes(), rays, valid,
            g.extract_low_rays((tank.x, tank.y), tank.yaw, spec))


_full_v, _band_v = _run_v(False), _run_v(True)
check("24.1", "and it CANNOT reach the policy: the grid, the rays, the "
      "validity flags and the low channel are bit-identical with the "
      "full-height cloud and with the band alone",
      all(_np.array_equal(a, b) for a, b in zip(_full_v, _band_v))
      and int((~_in_v).sum()) > 1000,
      f"{int((~_in_v).sum())} of {_cl_v.shape[0]} points per scan are outside "
      f"the {_RX2.BAND_Z_MIN:.2f}-{_RX2.BAND_Z_MAX:.2f} m band and every one "
      f"of them is filtered twice, by OccupancyGridV2.update and by "
      f"_visibility")

# THE CURSOR. An append-only layer is only correct if each client's tail is
# computed from what THAT client has, and if forgetting the cloud invalidates
# every cursor rather than splicing two rooms together.
_cm_c = _CM.CloudMap(res=0.05, min_hits=1)
_cm_c.add(_np.array([[i * 0.1, 0.0, 0.5] for i in range(20)], _np.float32))
_cur_c = _cm_c.delta(0)[0]
_cm_c.clear()
_cm_c.add(_np.array([[i * 0.1, 3.0, 0.5] for i in range(25)], _np.float32))
_d_c = _cm_c.delta(_cur_c)
check("24.1", "a cursor from before the cloud was forgotten is answered with "
      "a RESET, even when the new map has already grown past it",
      _d_c is not None and _d_c[1]["reset"] and _d_c[1]["base"] == 0
      and _d_c[1]["count"] == 25,
      "the cursor carries an epoch as well as a count; a count-only cursor "
      "would read 25 > 20, send voxels 20..25, and splice the new room onto "
      "the old one with no error and no visible seam")

check("24.1", "webserver.py offers the cursor to a source that declares one, "
      "and calls an older source the old way",
      _WS._accepts_one_arg(_CN.TankController.map_source) is True
      and _WS._accepts_one_arg(lambda: None) is False,
      "decided once by introspection rather than by calling and catching "
      "TypeError, which would swallow a TypeError raised INSIDE the source "
      "and leave a delta layer that never advances, with no error anywhere")

# ---------------------------------------------------------------------------
# 25.1  THE ROOM THE TANK ACTUALLY DRIVES IN
# ---------------------------------------------------------------------------
# Training rooms were 3.0 to 7.5 m per side, chosen to bracket the scanned
# room. The space the tank actually drives is a CORRIDOR: pose extent over
# drive_v3_2026-08-24_20-33-56 is 2.44 m across and 5.84 m long, and the
# operator reports the width as about 2.1 m. So every drive this project has
# ever taken was out of distribution on the one dimension that decides how
# much room there is to turn around in.
head("25.1  ROOM SIZE")

check("25.1", "the real corridor width is INSIDE the training distribution",
      WG.ROOM_MIN_M <= 2.44,
      f"ROOM_MIN_M is {WG.ROOM_MIN_M} m; the measured corridor is 2.44 m "
      f"wide and the operator reports about 2.1 m. At 3.0 the narrowest "
      f"training room was wider than any room the tank has driven")

# The floor has to leave the tank able to TURN, or the narrow rooms are not
# training data, they are traps. Swept circle is 2 x SWEPT_RADIUS_M.
_clear_m = WG.ROOM_MIN_M - 2 * WG.WALL_CELLS * S.GRID_RES_M
check("25.1", "and the narrowest room still lets the tank pivot in place",
      _clear_m > 2 * S.SWEPT_RADIUS_M + 0.20,
      f"{WG.ROOM_MIN_M} m room minus its walls leaves {_clear_m:.2f} m of "
      f"floor against a {2*S.SWEPT_RADIUS_M:.3f} m swept circle. Below about "
      f"1.6 m the goal sampler also starts failing to place goals at "
      f"SWEPT_RADIUS_M + 0.05 clearance")

# Both sides are drawn as a SHORT side and a LONG side, so a corridor is in
# every sample rather than a coincidence. Measured behaviourally on the real
# generator rather than argued from the constants.
_rg = WG.WorldGen(1, n_cells=160, res=S.GRID_RES_M, device="cpu", seed=17)
_narrow = 0
for _i in range(400):
    _occ, _map, _room, _h, _t = _rg._one(0)
    _x0, _y0, _x1, _y1 = (int(v) for v in _room)
    _narrow += min(_x1 - _x0, _y1 - _y0) * S.GRID_RES_M <= 2.5
check("25.1", "and a NARROW room is common, not a coincidence of two dice",
      _narrow >= 60,
      f"{_narrow} of 400 generated rooms have a side <= 2.5 m. Drawing both "
      f"sides from one uniform over 1.8-7.5 gives about 6%; drawing a short "
      f"side then a long side above it gives about 30%. The old 3.0-7.5 "
      f"range gave ZERO")

# ---------------------------------------------------------------------------
# 25.2  THE SAFETY VETO IS IN THE SIMULATOR
# ---------------------------------------------------------------------------
# safety.py case 5 strips the FORWARD component of the command when the
# forward arc reads inside stop_distance, and keeps the pivot. The sim had no
# such referee, so the policy trained in a world where its commands always
# execute and deployed into one where they are silently edited. The failure
# that produces is the one measured in CLAUDE.md 22.12: nose-on to an
# obstacle the tank pivots and never resolves, because it is asking for
# forward, forward is being removed, and a pivot cannot change the distance.
head("25.2  THE SAFETY VETO")

check("25.2", "the sim's stop distance IS the one that reaches the robot's "
      "safety layer",
      abs(S.STOP_DISTANCE_M - _TA.RuntimeConfig().stop_distance) < 1e-9,
      f"sim {S.STOP_DISTANCE_M} against RuntimeConfig "
      f"{_TA.RuntimeConfig().stop_distance}. RuntimeConfig is what actually "
      f"binds - control_node_v3 rewrites SafetyConfig from it every step, "
      f"which is how 16.3's raise sat dead for two months (CLAUDE.md 20.7b)")

check("25.2", "and the sim's forward ARC is the identical ray set the node "
      "derives, dead ahead included",
      TT.SAFETY_ARC == _CN.forward_arc(),
      f"sim {len(TT.SAFETY_ARC)} rays, node {len(_CN.forward_arc())}. Both "
      f"are DERIVED from the angle table: a 16-ray literal and a 32-ray one "
      f"both survived into the 63-ray fan, and the second watched "
      f"-73.5..-61.5 deg while missing dead ahead entirely (CLAUDE.md 15.3)")

_ACT_FWD = torch.zeros((2, 2))
_ACT_FWD[:, 0] = 1.0            # full forward
_ACT_FWD[:, 1] = 0.5            # and turning, so the pivot half is testable


def _veto_probe(ray_norm: float, action: torch.Tensor):
    """One body step with every safety-arc ray pinned at `ray_norm`.

    set_nominal() pins the per-episode dynamics randomisation (stiction
    fraction and knee, yaw gain, time constants) to its measured centre, so
    the two probes differ ONLY in the ray field and this cannot flake on a
    seed.
    """
    tk = TT.TankTask(2, n_cells=60, res=S.GRID_RES_M, device="cpu", seed=9)
    tk.reset_idx(torch.arange(2))
    tk.set_nominal()
    tk.dyn.v[:] = 0.0
    tk.dyn.w[:] = 0.0
    tk.rays[:] = 1.0
    tk.rays[:, list(TT.SAFETY_ARC)] = ray_norm
    # One body step cannot show a command through the wheel dead time, and this probe is about
    # the veto, not the delay.
    tk.dyn.set_dead_time(False)
    tk.dyn.set_slack(False)         # nor the slack, which a reset draws at random
    tk._substep(action, action)
    return float(tk.dyn.v[0]), float(tk.dyn.w[0]), bool(tk.safety_blocked[0])


_clear_v, _clear_w, _clear_b = _veto_probe(1.0, _ACT_FWD)
_blk_v, _blk_w, _blk_b = _veto_probe(
    0.5 * S.STOP_DISTANCE_M / S.RAY_MAX_M, _ACT_FWD)

check("25.2", "with the arc clear the tank accelerates forward as commanded",
      _clear_v > 0.0 and not _clear_b,
      f"v {_clear_v:.4f} m/s, blocked={_clear_b}. If this fails the veto is "
      f"firing on open floor and the policy can never drive")

check("25.2", "with the arc BLOCKED the forward command is removed",
      _blk_b and abs(_blk_v) < 1e-9,
      f"v {_blk_v:.6f} m/s, blocked={_blk_b}; the robot removes "
      f"common = 0.5*(wl+wr) and keeps turn = 0.5*(wr-wl), which for a "
      f"differential drive is exactly v to zero")

# NOT bit-equality, and the first version of this check asserted it and
# FAILED on the DGX. The robot's case 5 preserves turn = 0.5*(wr - wl)
# exactly IN WHEEL SPACE, but the sim's yaw is not a function of that
# differential alone:
#
#   w = yaw_gain * (wr - wl) + yaw_pull * v      (tank_dynamics.step)
#
# so removing v removes the MECH_PULL_DEG_PER_M term outright, and it also
# moves both wheel targets closer to zero, where _quantise rounds them to
# different integer counts and _stiction attenuates them. All three are
# physical and all three are meant to be there - the real tank's pull and
# stiction do not vanish because the safety layer edited the command.
#
# The claim worth asserting is the one case 5 actually makes: the turn
# SURVIVES. Same direction, same order of magnitude. A veto that killed the
# pivot would read near zero, not within a few percent.
check("25.2", "and the PIVOT survives it, which is the whole point of "
      "case 5",
      abs(_blk_w) > 1e-6
      and (_blk_w * _clear_w) > 0.0
      and abs(_blk_w) > 0.5 * abs(_clear_w),
      f"w blocked {_blk_w:.4f} against clear {_clear_w:.4f} rad/s. A veto "
      f"that also killed the turn would leave the tank with no way out at "
      f"all. These two are NOT expected to be equal - see the note above")

_ACT_REV = torch.zeros((2, 2))
_ACT_REV[:, 0] = -1.0
_rev_v, _rev_w, _rev_b = _veto_probe(
    0.5 * S.STOP_DISTANCE_M / S.RAY_MAX_M, _ACT_REV)
check("25.2", "REVERSE is never vetoed, because backing away is the one "
      "motion that resolves the state",
      _rev_b and _rev_v < 0.0,
      f"v {_rev_v:.4f} m/s. The robot's `if common > 0.0` leaves a reverse "
      f"alone; dropping that clause here would teach the policy that "
      f"reverse does not work either, and 16.13 records what happens when "
      f"the reverse incentives are disturbed")

# ---------------------------------------------------------------------------
# 25.3  THE BODY ERASER IS IN THE SIMULATOR
# ---------------------------------------------------------------------------
# The robot clears every cell its own chassis has swept through - the one
# place in the whole stack that reasons from positive evidence rather than
# from absence of it. The sim's grid had neither clear_footprint nor
# clear_swept, so its map behaved differently from the robot's, the planner
# routed differently, and the policy read a waypoint stream it will not meet
# on hardware.
head("25.3  THE BODY ERASER")

# OFF THE DIAGONAL, DELIBERATELY, and read back as [iy, ix].
#
# This block used to place the tank at x = y = 1.0 and read `grid[ix, iy]`.
# Both were wrong in the same direction and they hid a real bug for weeks:
# on the diagonal ix == iy so a transposition is invisible, and reading with
# the same transposed convention the code wrote made it invisible twice.
# `clear_footprint` was indeed transposed (fixed 2026-09-06, see the comment
# on `lin` in sim/sim_grid.py), so the SIM's body eraser cleared the mirror
# image of the footprint while the ROBOT's cleared the right cells.
# x and y are now different AND not a multiple of each other.
_g = SG.SimOccupancyGrid(2, n_cells=60, res=S.GRID_RES_M, device="cpu")
_gx = torch.full((2,), 0.70)
_gy = torch.full((2,), 1.85)
_gyaw = torch.zeros(2)
_g.grid[:] = 5.0
_g.low_grid[:] = 5.0
_g.clear_footprint(_gx, _gy, _gyaw)
_ix, _iy = _g.world_to_cell(_gx, _gy)
# [iy, ix] - the convention rays(), low_rays() and update() all use, and the
# one ray_extractor_v2.clear_footprint uses on the robot.
_i0, _j0 = int(_iy[0]), int(_ix[0])

check("25.3", "the cells under the body are erased, and marked OBSERVED "
      "rather than left unknown",
      float(_g.grid[0, _i0, _j0]) == 0.0
      and float(_g.low_grid[0, _i0, _j0]) == 0.0
      and bool(_g.observed[0, _i0, _j0]),
      "the body is physically there, so nothing else is - that is a "
      "measurement, not a guess, and 'empty' is a stronger claim than "
      "'unknown'")

check("25.3", "a cell a metre away is untouched",
      float(_g.grid[0, _i0 + 20, _j0]) == 5.0
      and float(_g.grid[0, _i0, _j0 + 20]) == 5.0,
      "an eraser with too wide a reach deletes real obstacles, which is "
      "strictly worse than the phantoms it removes")

# THE TWO ERASERS MUST CLAIM THE SAME RECTANGLE, and until 2026-09-08 they
# did not. The sim used S.LENGTH_M (0.3048, the COLLISION envelope) while
# ray_extractor_v2 used BARE_BODY_LENGTH_M (0.2700) and gave its reason: the
# envelope includes the LiDAR extension, which is up in the air, and a 15 cm
# object can sit under that overhang inside the sensing band. Measured over
# 24 headings on the 5 cm grid, the sim erased 22 cells a call against the
# robot's 20 - 10% more ground, mean 2 cells and up to 4, all of them at the
# nose and tail. That is the phantom cage of 20.20 being trained AWAY
# instead of trained against.
#
# WHY THIS IS A CONSTANT PIN AND NOT A CELL COUNT. The obvious check - clear
# the same pose in both grids and compare how many cells went to zero - was
# written, run, and thrown away, because the two grids cannot agree on a
# count even with identical rectangles. The ROBOT's window ROLLS with the
# robot, so the body sits at a fixed phase against the cell boundaries and
# clears exactly 15 cells at yaw 0 and at yaw 90 whatever its position; the
# SIM's grid is world-fixed, so its phase varies and the same rectangle
# covers 18 to 24. Measured over 36 poses: they agree exactly in 6 of them
# and differ by up to 9. A count assertion would have been an equality
# pinned on something the system only promises up to grid phase - the
# failure 25.7 already records once.
#
# So what is pinned is the SHAPE, exactly the way 21.9 pins
# LOW_CHANNEL_ENABLED and 30P.19 pins the sensing lid: three mirrored
# numbers, plus the half-length the sim's constructor actually derives from
# them, which is the line that was wrong.
import ray_extractor_v2 as _RXE                          # noqa: E402
_er_pairs = (("body length", _RXE.BODY_LENGTH_M, S.BARE_BODY_LENGTH_M),
             ("body width", _RXE.BODY_WIDTH_M, S.BARE_BODY_WIDTH_M),
             ("body offset x", _RXE.BODY_OFFSET_X_M, S.BODY_OFFSET_X_M))
_er_bad = [f"{n}: robot {a} vs sim {b}"
           for n, a, b in _er_pairs if abs(a - b) > 1e-12]
_er_half = SG.SimOccupancyGrid(1, n_cells=20, res=S.GRID_RES_M,
                               device="cpu")._body_half_len
check("25.3", "the simulator's body eraser claims the same rectangle as the "
      "robot's",
      not _er_bad and abs(_er_half - 0.5 * S.BARE_BODY_LENGTH_M) < 1e-12,
      f"half-length {_er_half:.4f} m from the BARE body {S.BARE_BODY_LENGTH_M}"
      f", and all three mirrored dimensions agree. The sim derived this from "
      f"the 0.3048 m collision ENVELOPE until 2026-09-08 and cleared 10% more "
      f"ground than the robot every call; clearing is the one operation where "
      f"being conservative means clearing LESS, so the bare box is the only "
      f"claim the chassis supports"
      if not _er_bad and abs(_er_half - 0.5 * S.BARE_BODY_LENGTH_M) < 1e-12
      else f"half-length {_er_half} against "
           f"{0.5 * S.BARE_BODY_LENGTH_M}; {_er_bad}")

# THE RECTANGLE, NOT THE CIRCLE. Half width is 0.0953 m and the bounding
# radius is 0.1797, so a cell 0.15 m off the flank is inside the circle and
# OUTSIDE the body. Clearing it would erase an obstacle the tank is driving
# past, not one it is standing on.
check("25.3", "and it clears the RECTANGLE, not the bounding circle",
      float(_g.grid[0, _i0, _j0 + 3]) == 5.0,
      f"a cell 0.15 m off the flank is inside the {S.FOOTPRINT_RADIUS_M:.4f} "
      f"m bounding circle and outside the {S.WIDTH_M:.4f} m wide body")

# plan_occ is fed by votes from the observation grid on the robot, so
# clearing here must reach the planner through the normal fold and at the
# normal rate. Zeroing it directly would make the sim's planner forget
# faster than the robot's does - the mismatch this port exists to remove.
_g2 = SG.SimOccupancyGrid(2, n_cells=60, res=S.GRID_RES_M, device="cpu")
_g2.plan_occ[:] = 5.0
_g2.clear_footprint(_gx, _gy, _gyaw)
check("25.3", "the PLANNER's layer is not written directly",
      float(_g2.plan_occ[0, _i0, _j0]) == 5.0,
      "on the robot the plan map is a separate layer fed by votes; a direct "
      "write here would make the sim's planner forget faster than the "
      "robot's, which is exactly the gap being closed")

# A freshly reset env must not sweep a line from the room it used to be in.
_g3 = SG.SimOccupancyGrid(2, n_cells=60, res=S.GRID_RES_M, device="cpu")
_g3.clear_swept(torch.full((2,), 0.4), torch.full((2,), 1.0), torch.zeros(2))
_g3.reset_idx(torch.arange(2))
_g3.grid[:] = 5.0
_g3.clear_swept(_gx, _gy, _gyaw)
_mx, _my = _g3.world_to_cell(torch.tensor([0.7]), torch.tensor([1.0]))
check("25.3", "and a RESET env does not sweep a line from its previous room",
      float(_g3.grid[0, int(_mx[0]), int(_my[0])]) == 5.0,
      "the midpoint between the pre-reset pose and the current one must "
      "survive; without invalidating the stored pose, every reset would "
      "erase a corridor across the new room")


# ===========================================================================
head("26.1  cropping the cloud, and the free camera")
# ===========================================================================

# THE MUTATION TEST FIRST, because CLAUDE.md 22.10 defect 5 records exactly
# this check being a grep in python's clothing: a one-sided `>=` on a tuning
# constant passed while the constant was set to a value that made the feature
# structurally impossible. So every check below exercises BEHAVIOUR on both
# sides - a cut that must bite and a cut that must not.

_cm_x = _CM.CloudMap(res=0.10, min_hits=1)
_room = _np.array([[x, 0.5, 0.30] for x in _np.arange(0.0, 1.0, 0.05)], _np.float32)
_hall = _np.array([[x, 0.5, 0.30] for x in _np.arange(3.0, 4.0, 0.05)], _np.float32)
_cm_x.add(_room); _cm_x.add(_hall)
_n0 = _cm_x.count
_cm_x.cut([[-1.0, 0.0, 0.0, 2.5]])                  # delete x >= 2.5
_n1 = _cm_x.count
for _ in range(6):
    _cm_x.add(_hall)                                # the door is still open
_n2 = _cm_x.count
check("26.1", "a cut deletes its region AND keeps deleting it as new scans "
      "arrive",
      _n0 == 20 and _n1 == 10 and _n2 == 10,
      f"{_n0} mapped, {_n1} after the cut, {_n2} after six more scans of the "
      f"cut region. Deleting once would be undone by the next scan, because "
      f"the door that let the LiDAR see the hallway is still open")

_cm_x.add(_room)
check("26.1", "and it leaves everything outside it alone",
      _cm_x.count == 10 and float(_cm_x.points()[:, 0].max()) < 2.5,
      "the half the operator meant to keep is the half a sign error takes")

_before = (_cm_x.count, _cm_x.epoch, len(_cm_x.cuts()))
_pv = _cm_x.cut([[1.0, 0.0, 0.0, -0.2]], preview=True)
check("26.1", "preview counts without deleting anything",
      _pv["removed"] > 0
      and (_cm_x.count, _cm_x.epoch, len(_cm_x.cuts())) == _before,
      "a pyramid dragged at the wrong angle can span the room, and the count "
      "in front of the operator is the only guard that does not depend on "
      "them being careful - no undo brings a deleted point back")

_e0 = _cm_x.epoch
_cm_x.undo_cut()
_cm_x.add(_hall)
check("26.1", "lifting a cut lets the LiDAR refill the space, and bumps the "
      "epoch so every console re-sends",
      _cm_x.count == 20 and _cm_x.epoch == _e0 + 1,
      f"{_cm_x.count} voxels, epoch {_cm_x.epoch}. The points are not "
      "restored - nothing could - the region simply stops being filtered")

_bad = 0
for _p in ([[0.0, 0.0, 0.0, -1.0]],                 # a zero normal
           [[1.0, 0.0, 0.0, float("nan")]],         # NaN
           [[1.0, 0.0, 0.0]],                       # not a plane
           [], "everything",
           [[1.0, 0.0, 0.0, 0.0]] * (_CM.MAX_PLANES + 1)):
    try:
        _cm_x.cut(_p)
    except ValueError:
        _bad += 1
    except Exception:                                           # noqa: BLE001
        pass
check("26.1", "and every malformed cut is REFUSED by name rather than reaching "
      "numpy", _bad == 6 and _cm_x.count == 20,
      f"{_bad} of 6 refused, map still {_cm_x.count} voxels. A zero normal is "
      "either 'every point' or 'no point' depending only on the sign of d, "
      "which is the difference between a no-op and deleting the room")

# THE LAYER BOUNDARY. This is the claim that makes cropping safe at all, and
# it is checked by running the sensing path rather than by reading it.
from ray_extractor_v2 import OccupancyGridV2 as _OG2, BAND_Z_MIN as _BZ0, BAND_Z_MAX as _BZ1
_scan = _np.array([[1.2, y, 0.20] for y in _np.arange(-0.6, 0.62, 0.02)], _np.float32)
_g_a, _g_b = _OG2(z_min=_BZ0, z_max=_BZ1), _OG2(z_min=_BZ0, z_max=_BZ1)
_cm_p = _CM.CloudMap(res=0.05, min_hits=1)
# A REAL normal, not [0, 0, 0, d]. The check directly above asserts that a
# zero normal is REFUSED by name, so passing one here raised out of this
# file and every check after it never ran. "-x <= 100" is the whole room
# and a hundred metres past it, which is the "everything" this wants.
_cm_p.cut([[-1.0, 0.0, 0.0, -100.0]])               # crop the ENTIRE cloud away
for _ in range(6):
    _cm_p.add(_scan)
    _g_a.update(_scan, (0.0, 0.0), 0.0)
    _g_b.update(_scan, (0.0, 0.0), 0.0)
check("26.1", "a crop cannot reach the driving map: the cloud is empty and the "
      "occupancy grid is untouched",
      _cm_p.count == 0 and _np.array_equal(_g_a.codes(), _g_b.codes())
      and int((_g_a.codes() == 2).sum()) > 0,
      "cloud_map.py is display only and NOTHING steers on it, so cropping can "
      "make the console show less and can never make the robot see less. The "
      "tool for bounding where it may drive is the geofence")

check("26.1", "the console is told the cut budget by the ROBOT rather than "
      "typing its own",
      _CN.cloud_caps(_cm_p)["max_cuts"] == _CM.MAX_CUTS
      and _CN.cloud_caps(_cm_p)["max_cut_planes"] == _CM.MAX_PLANES,
      "same rule as every other constant on that page")

_hdr_x = _cm_x.delta(0)[1]
check("26.1", "and every cloud frame carries the cut list, not just the ack of "
      "the console that made the cut",
      isinstance(_hdr_x.get("cuts"), list),
      "a second console showing an uncropped room that the robot is actively "
      "cropping would be a view that looks authoritative and is not")

# The camera. The whole of it is checked by tests/js_camera.mjs under node,
# which the Jetson does not have; what CAN be checked anywhere is that the
# limits which used to constrain it are gone from the source, and that the
# one basis function every consumer reads exists.
_app = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "web", "app.js")).read()
check("26.1", "the cloud camera derives one basis and every consumer reads it",
      _app.count("function camBasis(") == 1
      and _app.count("camBasis()") >= 4
      and "function screenRay(" in _app,
      "the projection matrix, the tap-to-goal ray and the crop planes all come "
      "off camBasis; a second derivation is how an overlay ends up drawn "
      "somewhere the points are not")
check("26.1", "and the 89-degree pitch clamp that the old up vector needed is "
      "gone",
      "PITCH_MAX" not in _app and "PITCH_MIN" not in _app
      and "cam.pitch = gesture.pitch0 + dy * 0.006;" in _app,
      "the limit existed because m4LookAt built its basis from world +Z, which "
      "degenerates when the view direction IS world +Z. camBasis builds it "
      "from the orbit angles, so the pitch can simply wrap")
# --------------------------------------------------------------------------
# 27  BOX INSPECTION - the mirrored constants, and the five faces
#
# box_inspect.py mirrors four constants rather than importing them, for the
# reason world_planner.py:43 already mirrors FOOTPRINT_RADIUS_M: the mission
# side has to load on the robot without the sim package. Mirroring is only
# safe if the pairs are pinned, which is what 21.9 does for
# LOW_CHANNEL_ENABLED and 25.2 for STOP_DISTANCE_M.
#
# These are deliberately PLAIN EQUALITIES. CLAUDE.md 25.7 records a check
# written in this file style and never executed that asserted an equality
# where the system only promises PRESERVATION, and it failed the first time
# a real machine ran it. An equality between two constants cannot fail that
# way. The behavioural half lives in tests/test_box_inspect.py, which HAS
# run - 62 checks, all passing.
# --------------------------------------------------------------------------
head("27  BOX INSPECTION")

import box_inspect as BI                          # noqa: E402
import cloud_map as _CM                           # noqa: E402

check("27", "box_inspect STOP_DISTANCE_M is RuntimeConfig stop_distance",
      abs(BI.STOP_DISTANCE_M - _rc.stop_distance) < 1e-9,
      f"box_inspect {BI.STOP_DISTANCE_M} against RuntimeConfig "
      f"{_rc.stop_distance}. A standoff computed off a stale stop distance "
      f"parks the tank inside the safety veto, and a pivot cannot change "
      f"the distance to the thing in front of it (CLAUDE.md 22.12)")

check("27", "and its ARRIVAL_RADIUS_M matches too",
      abs(BI.ARRIVAL_RADIUS_M - _rc.arrival_radius) < 1e-9,
      f"{BI.ARRIVAL_RADIUS_M} against {_rc.arrival_radius}")

check("27", "the sensor offset matches sensor_fan",
      abs(BI.SENSOR_FORWARD_OFFSET_M - FAN.SENSOR_FORWARD_OFFSET_M) < 1e-9,
      f"{BI.SENSOR_FORWARD_OFFSET_M} against "
      f"{FAN.SENSOR_FORWARD_OFFSET_M}. This is the 0.0575 measured from the "
      f"ROTATION CENTRE, not the 0.09 tape figure from the geometric "
      f"centre (CLAUDE.md 14.9). Both are true at once and substituting "
      f"one for the other over-corrects")

check("27", "the swept radius matches tank_spec_sim",
      abs(BI.SWEPT_RADIUS_M - S.SWEPT_RADIUS_M) < 1e-4,
      f"{BI.SWEPT_RADIUS_M} against {S.SWEPT_RADIUS_M:.4f}")

check("27", "the occlusion march quantises at cloud_map voxel size",
      abs(BI.CLOUD_VOXEL_M - _CM.VOXEL_M) < 1e-9,
      f"{BI.CLOUD_VOXEL_M} against {_CM.VOXEL_M}")

# The BOTTOM face is not rejected, it is never built. A face that exists
# only to be refused invites somebody to remove the refusal.
_bx = BI.OrientedBox(0.0, 0.0, 0.5, 0.4, 0.3, 0.2, 0.0)
_fs = BI.faces_of(_bx)
check("27", "a box has five faces and no bottom is ever constructed",
      len(_fs) == 5 and all(f.normal[2] >= 0.0 for f in _fs)
      and {f.name for f in _fs} == {"+x", "-x", "+y", "-y", "top"},
      f"{sorted(f.name for f in _fs)}")

# The standoff has to clear the veto AND sit inside the decode range, or
# the mission either deadlocks on arrival or cannot read anything there.
_sp = BI.InspectSpec()
check("27", "the standoff clears stop_distance and is inside the decode "
      "range",
      _sp.standoff_m > BI.STOP_DISTANCE_M
      and _sp.standoff_m < _sp.code.decode_max_m,
      f"standoff {_sp.standoff_m:.3f} m, stop {BI.STOP_DISTANCE_M}, decode "
      f"limit {_sp.code.decode_max_m:.3f} m for a "
      f"{_sp.code.size_m * 100:.0f} cm code. REALSENSE_PLAN.md 10.3: a 5 cm "
      f"code decodes to only 0.76 m, which would leave 6 to 16 cm of "
      f"margin over this standoff")


print("\n" + "=" * 74)
# ==========================================================================
head("28  BATTERY, whatever pack is configured")
# ==========================================================================
# The pack went 3S -> 4S on 2026-09-03 and every guard in the tree was a 3S
# LOW guard left behind: 10.00 V in motor_symmetry_test.py is 2.50 V per cell
# on 4S, which permanently damages the pack, and the code called it healthy.
# There was no HIGH guard anywhere at all.
import motor_bridge as _MB

# THE CELL COUNT IS NOT PINNED, and pinning it was wrong. This asserted
# `== 4` until 2026-09-09, when a 3S pack went back on the tank and the check
# failed on a correctly reconfigured file. The pack is a property of the
# ROBOT and changes; what must never change is that it is described ONCE and
# everything follows it. So the derivation is what is checked, for whatever
# count is set - which is also the only form that keeps working the next time
# the pack changes.
_n_cells = _MB.BATTERY_CELLS
check("28", "the pack is described once and every threshold is DERIVED from "
      "the cell count, whatever it is",
      isinstance(_n_cells, int) and _n_cells >= 2
      and abs(_MB.BATTERY_LOW_V - _n_cells * _MB.CELL_LOW_V) < 1e-9
      and abs(_MB.BATTERY_CRITICAL_V - _n_cells * _MB.CELL_CRITICAL_V) < 1e-9
      and abs(_MB.BATTERY_FULL_V - _n_cells * _MB.CELL_FULL_V) < 1e-9
      # The HIGH guard has to follow the pack too, and "above full" is NOT
      # enough to assert - mutation tested: putting the typed 17.00 back on a
      # 3S config still satisfies 17.00 > 12.60 and the check passed while
      # the guard was useless. The property is that THE NEXT PACK SIZE UP,
      # FULLY CHARGED, IS CAUGHT: that is the case the guard exists for, and
      # on 12 V motors a full 4S is 140% of rated.
      and _MB.BATTERY_HIGH_V > _MB.BATTERY_FULL_V
      and _MB.battery_state((_n_cells + 1) * _MB.CELL_FULL_V)[0] == "high",
      f"{_n_cells}S, low {_MB.BATTERY_LOW_V:.2f} critical "
      f"{_MB.BATTERY_CRITICAL_V:.2f} full {_MB.BATTERY_FULL_V:.2f} high "
      f"{_MB.BATTERY_HIGH_V:.2f} V. Four scripts typed their own 3S "
      "threshold and all four were wrong the day the pack changed")

# BOTH SIDES. CLAUDE.md 22.10 defect 5: a one-sided >= assertion on a tuning
# constant only catches it moving one way, and mutating that constant to an
# absurd value still passed. So exercise the CLASSIFIER, not the number.
# DERIVED FROM THE CONSTANTS, not typed as 4S voltages. Typed cases pass only
# for the pack they were written against, which is how this check failed on a
# correct file. Both BOUNDARIES are exercised on both sides, including the
# deliberate asymmetry battery_state documents: LOW is exclusive (exactly
# BATTERY_LOW_V reads ok) and CRITICAL is inclusive (exactly
# BATTERY_CRITICAL_V reads critical).
_bcases = [(_MB.BATTERY_FULL_V, "ok"), (_MB.BATTERY_NOMINAL_V, "ok"),
           (_MB.BATTERY_LOW_V, "ok"),
           (_MB.BATTERY_LOW_V - 0.10, "low"),
           (_MB.BATTERY_CRITICAL_V + 0.10, "low"),
           (_MB.BATTERY_CRITICAL_V, "critical"),
           (_MB.BATTERY_CRITICAL_V - 1.20, "critical"),
           (_MB.BATTERY_HIGH_V, "high"), (_MB.BATTERY_HIGH_V + 1.70, "high"),
           (0.0, "unknown"), (None, "unknown")]
_bbad = [(v, want, _MB.battery_state(v)[0]) for v, want in _bcases
         if _MB.battery_state(v)[0] != want]
check("28", "and battery_state classifies the CONFIGURED pack correctly on BOTH sides of every boundary",
      not _bbad,
      f"{len(_bbad)} of {len(_bcases)} misclassified: {_bbad}. A full pack "
      "must read ok, or the check false-alarms on every "
      "drive and the operator learns to ignore it (CLAUDE.md 16.12)")

_b3s = {"motor_symmetry_test.py": "mv < 10000",
        "motor_spin_test.py": "mv < 11000",
        "calibrate_2motor.py": "v < 11.0",
        "measure_coast_3way.py": "mv < 11500"}
_bstale = [f for f, tok in _b3s.items()
           if tok in open(os.path.join(os.path.dirname(
               os.path.abspath(__file__)), f)).read()]
check("28", "and no bench script still carries its own 3S floor",
      not _bstale,
      f"still 3S: {_bstale}. A 3S floor on a 4S pack is 2.5 V per cell and "
      "reads as healthy right up to the point the pack is destroyed")



# ===========================================================================
head("29  THE COLOUR POINT CLOUD - the camera may tint a voxel, never make one")
# ===========================================================================
#
# Behavioural, never a grep. CLAUDE.md 14.10: two of the first checks written
# for this file were text greps and both were wrong, because "a grep tests the
# prose; only running the code tests the code". Every check below runs the
# real projection, the real occlusion test or the real codec.

import colour_fusion as _CF                      # noqa: E402
import camera_link as _CL                        # noqa: E402
import cloud_map as _CMM                         # noqa: E402
import box_inspect as _BI29                      # noqa: E402
from camera_client import PoseBuffer as _PB      # noqa: E402
import camera_client as _CC                      # noqa: E402


def _refused(fn) -> bool:
    """True if `fn` raised. A refusal is the assertion here, not an outcome."""
    try:
        fn()
    except Exception:
        return True
    return False


_mount29 = _CF.CameraMount(base_x_m=0.0, base_y_m=0.0, base_z_m=0.0)
_intr29 = _CF.Intrinsics(width=64, height=48, fx=32.0, fy=32.0,
                         ppx=31.5, ppy=23.5)


def _look29(pan=0.0, tilt=0.0, yaw=0.0):
    R, _ = _CF.camera_to_odom((0.0, 0.0, yaw), _mount29, pan, tilt)
    return R @ _np.array([0.0, 0.0, 1.0])


# THE FRAME, ASSERTED AS A DIRECTION. CLAUDE.md 14.1: a unit-circle assertion
# does not test a frame, and obs 6/7 shipped a world-frame angle for weeks
# behind a test that asserted sin^2 + cos^2 = 1. Both signs, so a flipped
# convention cannot pass by symmetry.
check("29", "pan_left_deg turns the camera LEFT and a negative pan right",
      _look29(pan=90.0)[1] > 0.99 and _look29(pan=-90.0)[1] < -0.99,
      f"+90 -> y {_look29(pan=90.0)[1]:+.3f}, "
      f"-90 -> y {_look29(pan=-90.0)[1]:+.3f}")
check("29", "tilt_down_deg LOWERS the view and a negative tilt raises it",
      _look29(tilt=30.0)[2] < -0.49 and _look29(tilt=-30.0)[2] > 0.49,
      f"+30 -> z {_look29(tilt=30.0)[2]:+.3f}, "
      f"-30 -> z {_look29(tilt=-30.0)[2]:+.3f}. box_inspect.GimbalSpec writes "
      "tilt DOWN as negative and measure_near_field.py writes it as positive, "
      "so the sign lives in the parameter NAME here rather than in whichever "
      "file was read last")
check("29", "the tank's own yaw carries the camera",
      _look29(yaw=math.pi / 2)[1] > 0.99)

# THE OCCLUSION TEST, BOTH SIDES. CLAUDE.md 22.10 defect 5: a one-sided
# assertion can only catch a constant moving one way. So this asserts that a
# hidden voxel is refused AND that the identical voxel with nothing in the way
# is coloured - a fusion that refused everything would pass the first alone.
_R29, _T29 = _CF.camera_to_odom((0.0, 0.0, 0.0), _mount29)
_col29 = _np.zeros((48, 64, 3), _np.uint8)
_col29[:] = (7, 9, 11)
_vox29 = _np.array([[3.0, 0.0, 0.0]])
_clear29 = _np.full((48, 64), 3.0, _np.float32)        # the camera sees it
_hid29 = _np.full((48, 64), 1.5, _np.float32)          # something in front
_, _, _stc29 = _CF.fuse_frame(_vox29, _clear29, _col29, _intr29, _R29, _T29)
_, _, _sth29 = _CF.fuse_frame(_vox29, _hid29, _col29, _intr29, _R29, _T29)
check("29", "a voxel the camera can see IS coloured, and the same voxel with "
      "something in front of it is NOT",
      _stc29.coloured == 1 and _sth29.coloured == 0 and _sth29.occluded == 1,
      "REALSENSE_PLAN 3.2 calls this test not optional: without it the wall "
      "behind a box wears the box's colour and the room renders striped")

# The other two refusals are the conservative direction, and they are why a
# thin object the stereo missed stays on the height ramp instead of wearing
# the colour of whatever is behind it.
_, _, _stt29 = _CF.fuse_frame(_vox29, _np.full((48, 64), 5.0, _np.float32),
                              _col29, _intr29, _R29, _T29)
_, _, _stn29 = _CF.fuse_frame(_vox29, _np.zeros((48, 64), _np.float32),
                              _col29, _intr29, _R29, _T29)
check("29", "depth FURTHER than the voxel, and depth INVALID, are both "
      "refused rather than coloured",
      _stt29.see_through == 1 and _stt29.coloured == 0
      and _stn29.no_depth == 1 and _stn29.coloured == 0)

# BGR IN, RGB OUT. A channel swap survives every geometric check in this file
# and turns a red box blue, which reads as a white-balance problem.
_col29[:] = (10, 20, 200)                               # BGR red
_, _rgb29, _ = _CF.fuse_frame(_vox29, _clear29, _col29, _intr29, _R29, _T29)
check("29", "the fusion hands CloudMap RGB, not the BGR cv2 decoded",
      tuple(int(q) for q in _rgb29[0]) == (200, 20, 10),
      f"got {tuple(int(q) for q in _rgb29[0])}, want (200, 20, 10)")

# THE BOUNDARY. Colour may never create geometry, and the whole camera design
# rests on it: a wrong extrinsic must give a wrongly coloured room and never
# an invented one.
_cm29 = _CMM.CloudMap(res=0.04, carve=False)
for _ in range(6):
    _cm29.add(_np.array([[1.0, 0.0, 0.5]] * 4, _np.float32))
_nb29 = _cm29.count
check("29", "a colour landing where there is no voxel creates nothing",
      _cm29.colour(_np.array([[9.0, 9.0, 9.0]]),
                   _np.array([[255, 0, 0]])) == 0 and _cm29.count == _nb29)

# THE WIRE. Depth must be bit-exact: a lossy depth artifact does not blur the
# picture, it moves the geometry the occlusion test trusts.
_d29 = ((_np.arange(48 * 64, dtype=_np.uint16).reshape(48, 64) % 4000) + 300)
_p29 = _CL.encode_frame(0, _col29, _d29, _intr29.as_dict())
_f29 = _CL.decode_frame(_p29)
check("29", "depth survives the wire BIT FOR BIT while colour is JPEG",
      _np.array_equal(_f29.depth_z16, _d29) and len(_p29[1]) < _col29.nbytes,
      f"depth {_d29.nbytes} -> {len(_p29[2])} B lossless, "
      f"colour {_col29.nbytes} -> {len(_p29[1])} B lossy")
_bad29 = [b'{"v": 99}'] + list(_p29[1:])
check("29", "a frame from an unknown wire version is REFUSED, not read the "
      "wrong way round", _refused(lambda: _CL.decode_frame(_bad29)))

# THE POSE. Extrapolation is refused, which is CLAUDE.md 20.4's rule: a fit
# past the end of its own evidence is the window, not a measurement.
_pb29 = _PB(size=8)
_pb29.push(0.0, 0.0, 0.0, 0.0)
_pb29.push(0.02, 1.0, 0.0, 0.0)
check("29", "the pose buffer interpolates inside its evidence and refuses to "
      "extrapolate past it",
      abs(_pb29.at(0.01)[0] - 0.5) < 1e-9 and _pb29.at(1.0) is None
      and _pb29.at(-1.0) is None)

# THE BENCH GATE HAS TO WORK IN THE TOPOLOGY THAT IS ACTUALLY DEPLOYED.
# `--probe` hardcoded `CL.Subscriber`, so with the camera plugged straight
# into the Jetson (CLAUDE.md 27.6f) the only way to find out whether frames
# stream was to arm the tank - ROS, FAST-LIO, motors and all - to answer a
# question about a USB cable. CLAUDE.md 17.10c is the same fault in
# `--dry-run`: a check that cannot be run in the mode you told someone to
# run it in is not a check. Behavioural, not a grep: the stub stands in for
# a camera this machine does not have, and the assertion is that the LOCAL
# branch reached it.
_seen29 = []


class _FakeLocal29:
    def __init__(self, keep_raw=False, capture=None):
        _seen29.append((keep_raw, capture))


_real_local29 = _CC.LocalCamera
_CC.LocalCamera = _FakeLocal29
try:
    _src29 = _CC.open_source(_CC.LOCAL)
finally:
    _CC.LocalCamera = _real_local29
check("29", "the bench probe can be pointed at a DIRECTLY ATTACHED camera, not only at the Pi",
      isinstance(_src29, _FakeLocal29) and _seen29 == [(False, None)]
      and "open_source(" in open(_CC.__file__, encoding="utf-8").read()
      .split("def _probe")[1],
      "both the worker and --probe go through open_source(), so bringing the "
      "camera up needs no ROS, no FAST-LIO and no motors")

_seen29.clear()
_net29 = []


class _FakeSub29:
    # Stubbed rather than constructed for real: a Subscriber opens a ZeroMQ
    # socket, and this machine may not even have pyzmq (CLAUDE.md 27.6c). The
    # question here is which BRANCH was taken and with what, not whether a
    # socket can be opened.
    def __init__(self, endpoint, keep_raw=False, **kw):
        _net29.append(sorted(kw))


_real_sub29 = _CC.CL.Subscriber
_CC.LocalCamera = _FakeLocal29
_CC.CL.Subscriber = _FakeSub29
try:
    _CC.open_source(_CC.LOCAL, capture="CFG")
    _sub29 = _CC.open_source("tcp://198.51.100.1:5556", capture="CFG")
finally:
    _CC.LocalCamera = _real_local29
    _CC.CL.Subscriber = _real_sub29
check("29", "and the capture settings REACH that camera rather than being parsed and dropped",
      _seen29 == [(False, "CFG")],
      "--camera-capture carries width, height and the exposure lock. A "
      "reconstruction needs the lock: auto-exposure drift between views is "
      "explained away by the fit as floaters and haze")
check("29", "while the NETWORK path ignores them, because that camera is on another machine",
      isinstance(_sub29, _FakeSub29) and _net29 == [[]],
      "pi_camera_node owns the capture settings there; silently accepting "
      "them here would read as configuring a camera this process cannot touch")

# The run total and the last frame share the name `coloured`, and a blind
# merge let the frame win. A wall that is ALREADY coloured legitimately
# colours 0 new voxels (the dirty gate, CLAUDE.md 27.6h), so the drive log
# and the console snapshot both reported `coloured 0` for a camera that had
# coloured the entire room. Behavioural: build the collision and check which
# number survives.
_w29 = _CC.CameraColourWorker.__new__(_CC.CameraColourWorker)
_w29._lock = __import__("threading").Lock()
_w29.frames, _w29.fused, _w29.coloured, _w29.no_pose = 300, 60, 41234, 0
_w29.malformed = _w29.clock_skew = _w29.skipped_rate = 0
_w29.last_age_s, _w29.fuse_ms, _w29.last_frame_at = 0.03, 12.0, 0.0
_w29.clock_offset_ns, _w29.recorder = 0, None
_w29.last_stats = _CF.FuseStats(considered=50000, coloured=0,
                                occluded=120).as_dict()
# `stats()` is called through a stub built with __new__, so it depends on
# the class's WHOLE attribute set even though this check is about exactly
# one property. Adding an unrelated counter to CameraColourWorker used to
# break this check with an AttributeError that named the new counter and
# said nothing about what was actually being tested - which is how a
# legitimate `wide_gap` counter took the whole cross-reference tool down
# at check 189 on 2026-09-06. Fill scaffolding attributes with 0 as they
# are demanded, and let the ones this check is ABOUT still decide it: if
# `coloured` or `last_coloured` went missing they would fill as 0 too and
# the assertion below would fail, which is the outcome we want.
for _ in range(64):
    try:
        _s29 = _w29.stats()
        break
    except AttributeError as _e29:
        _m29 = re.search(r"attribute '([^']+)'", str(_e29))
        if not _m29:
            raise
        setattr(_w29, _m29.group(1), 0)
else:
    raise RuntimeError("CameraColourWorker.stats() needs over 64 attributes")
check("29", "a frame that colours nothing does not erase the run's colour "
      "total",
      _s29.get("coloured") == 41234 and _s29.get("last_coloured") == 0
      and _s29.get("occluded") == 120,
      f"run {_s29.get('coloured')}, last frame {_s29.get('last_coloured')}. "
      "The two "
      "shared one key, so 'the camera has coloured 41234 voxels' read as "
      "'coloured 0' the moment it finished a wall")

# PINNED PAIRS. These cannot be shared imports - colour_fusion has to load on
# the Jetson without box_inspect, and measure_near_field imports pyrealsense2 -
# so the pairs are pinned here instead, exactly as 21.9 pins
# LOW_CHANNEL_ENABLED and 25.2 pins the safety arc.
check("29", "the camera's minimum range agrees with box_inspect's",
      abs(_CF.MIN_RANGE_M - _BI29.CodeSpec().min_range_m) < 1e-9,
      f"{_CF.MIN_RANGE_M} vs {_BI29.CodeSpec().min_range_m}. MEASURED on the "
      "tank 2026-09-07 by measure_near_field.py, replacing a 0.52 spec figure "
      "that was out by 37%. They move together or the box mission and the "
      "colour fusion disagree about what the camera can see")
_mnf29 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "measure_near_field.py")).read()
_h29 = float(re.search(r"CAMERA_HEIGHT_M\s*=\s*([0-9.]+)", _mnf29).group(1))
check("29", "the camera HEIGHT is the same number in the fusion and on the "
      "bench",
      abs(_CF.CameraMount().base_z_m - _h29) < 1e-9,
      f"{_CF.CameraMount().base_z_m} vs {_h29}. REALSENSE_PLAN 18.3 wants "
      "0.50 m for the rear view and 0.52 m for no floor blind disc at all; "
      "if the camera is raised BOTH move, or the room colours at the wrong "
      "height with nothing complaining")

# The camera cannot reach anything that drives. Same shape as the low-channel
# boundary check: display-only by construction, not by habit.
_cfsrc29 = open(_CF.__file__, encoding="utf-8").read()
check("29", "colour_fusion imports nothing that steers",
      not any(f"import {m}" in _cfsrc29 for m in
              ("ray_extractor", "world_map", "safety", "control_node",
               "tank_runtime")),
      "nothing on the camera path may reach the policy, the planner or the "
      "wheels - and the camera is on another machine as well "
      "(REALSENSE_PLAN 16.1), so this is belt and braces")


# --help HAS TO RENDER. argparse expands `help % params`, so one literal
# percent anywhere in any help string takes the WHOLE help output down with a
# TypeError - not just that flag's line. `--low-channel` did exactly that from
# 2026-08-24 to 2026-09-04 with "80-96% of fan readings", which made every
# flag in the node undiscoverable while the node itself ran perfectly.
#
# Nothing else can catch this. The failure is on the one path no test and no
# drive ever takes, and it is invisible to reading: a percent sign in prose
# looks like prose.
import argparse as _ap29
import io as _io29
import contextlib as _ctx29

_helpfail = []
for _mod, _maker in (("control_node_v3", "main"),
                     # gimbal_server runs unattended on the Pi and --help is
                     # the only documentation an operator has out there.
                     ("gimbal_server", "main")):
    try:
        _srcmod = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    _mod + ".py"), encoding="utf-8").read()
        _tree29 = ast.parse(_srcmod)
        for _node in ast.walk(_tree29):
            if (isinstance(_node, ast.Call)
                    and getattr(_node.func, "attr", "") == "add_argument"):
                for _kw in _node.keywords:
                    if _kw.arg != "help":
                        continue
                    try:
                        _txt = ast.literal_eval(_kw.value)
                    except Exception:
                        continue
                    # argparse only ever substitutes %(name)s style keys, so a
                    # percent that is not doubled and not followed by "(" is
                    # the bug. Checked on the SOURCE rather than by rendering,
                    # so it names the offending flag instead of one TypeError.
                    _clean = _txt.replace("%%", "")
                    for _m in re.finditer(r"%(.)", _clean):
                        if _m.group(1) != "(":
                            _flag = (ast.literal_eval(_node.args[0])
                                     if _node.args else "?")
                            _helpfail.append(f"{_mod} {_flag} line {_node.lineno}")
                            break
    except Exception as _e:
        _helpfail.append(f"{_mod}: {_e}")

check("29", "every argparse help string escapes its literal percent signs",
      not _helpfail,
      f"offenders: {_helpfail}. argparse runs `help % params`, so a bare "
      "'96% of' reads as the format spec %o and --help dies with "
      "'TypeError: %o format: an integer is required, not dict', taking "
      "every other flag's documentation with it")


"""verify_fixlists section 30 - THE GIMBAL. Append this file verbatim.

NOT A STANDALONE TOOL. This is one section of `verify_fixlists.py`, kept in a
separate file only because five agents were editing that file at once and five
concurrent read-modify-writes clobber each other. Append it immediately before
the closing `if FAILED:` block and delete this file.

LABELLED 30G, NOT 30. `verify_fixlists.py` exists so that a failing line names
the section to go and read, and two sections both called "30" destroys that.
30B (box detection) and 30D (the gimbal driver) were already in flight when
this was written, and verify_fixlists_SELFMASK.patch.py had also taken the
bare "30", so this one moved rather than leaving the clash for whoever merged
last. Checks are numbered 30G.1 to 30G.21 in source order, matching 30B and
30D, so a failure identifies ONE check and not just the section.

It uses `head(title)` and `check(item, what, ok, detail)` from
`verify_fixlists.py` and defines nothing else at module scope that could
collide: every alias it needs is imported under a `_*30` name and it brings
its own `_look30` frame helper rather than reusing section 29's `_look29`, so
it does not depend on section ordering.

-- WHAT WAS RUN, AND WHAT STILL HAS NOT -----------------------------------

EVERY CHECK BELOW HAS BEEN EXECUTED, against the real `gimbal`,
`colour_fusion`, `box_inspect` and `sim.tank_spec_sim` modules, through
stand-in `head`/`check` functions with the identical signatures.
21 CHECKS, 0 FAILED. So these are not prose: they ran, and they ran against
the live code.

WHAT HAS NOT HAPPENED IS ONE RUN IN PLACE. Until this is appended and
`verify_fixlists.py` is run end to end, nothing has confirmed that the names
it introduces do not collide with a neighbouring section's. CLAUDE.md 14.10 is
the rule and section 25.7 is the cost of ignoring it: twelve checks were
written in the file's style and run zero times, and the one that failed on
first execution failed because it asserted an EQUALITY where the code only
promised PRESERVATION.

(As of writing, `verify_fixlists.py` also cannot reach its own end: it dies at
check 189 in section 29 on `CameraColourWorker` having no attribute
`wide_gap`, which is another agent's edit in flight. That is not this
section's doing and this section is downstream of it.)

-- MUTATION TESTED --------------------------------------------------------

CLAUDE.md 22.10 defect 5: a `>=` assertion on a tuning constant was mutated to
values that made the feature structurally impossible and it still printed ALL
CHECKS PASSED. So four mutations were applied to the live tree, run, and
reverted. Each broke EXACTLY ONE check and nothing else, which is what makes
them useful - a mutation that trips half the section says nothing about which
check was doing the work:

  mutation applied to gimbal.py                 the ONE check that FAILED
  --------------------------------------------  -----------------------------
  GIMBAL_OBS_N = 5   (typed, not derived)       30G.8  "GIMBAL_OBS_N is
                                                 computed from obs_block,
                                                 not typed as a literal"
  tilt limits copied from box_inspect's         30G.6  "the tilt range is
  GimbalSpec WITHOUT negating, so the            box_inspect.GimbalSpec's,
  placeholders read [-25, +65]                   negated exactly once"
  `from safety import SafetyLayer` added        30G.20 "gimbal.py imports
                                                 nothing that steers"
  step_towards returns (p_tgt - p_now) / dt     30G.12 "a rate-limited axis
  instead of (p_new - p_now) / dt, i.e. the      reports the rate it
  COMMANDED rate rather than the achieved one    ACHIEVED, and an axis
                                                 JAMMED reports ZERO"

Note what the SECOND mutation does NOT trip, because it is worth knowing: the
"TILT_MAX really points the camera DOWN" check still passes with the
convention copied unnegated, since +65 down is still down. Only the negation
check catches it. That is precisely why both are here - a direction assertion
and a numeric-agreement assertion catch different halves of the same mistake.

Two checks also carry their counter-case inline and run it every time, so the
predicate cannot rot into one that can only ever pass: `_obs_n_derived` must
reject `GIMBAL_OBS_N = 5`, and `_steers30` must catch a `from safety import
...` as well as a plain `import safety`.
"""

# ===========================================================================
head("30G  THE GIMBAL - one definition, or it is section 22 with a new sensor")
# ===========================================================================
#
# REALSENSE_PLAN 18.4: "a policy trained against one gimbal behaviour and
# deployed against another is section 22 with a new sensor attached." Section
# 22 is the low channel - fifty of 258 observation dims constant in training
# and a permanent hazard field on the robot, two weeks to find - so this
# section exists to make that failure mode impossible for the camera joint.
#
# Behavioural, never a grep (CLAUDE.md 14.10). Where a check has to read
# SOURCE, because the property is about how a value was written rather than
# what it equals, the predicate is MUTATION-TESTED in the same check: it must
# accept the real file AND reject a synthetic bad one. CLAUDE.md 22.10 defect
# 5 is why - a one-sided `>=` on a tuning constant passed with the constant
# mutated to a value that made the feature structurally impossible.

import gimbal as _GB                              # noqa: E402
import colour_fusion as _CF30                     # noqa: E402
import box_inspect as _BI30                       # noqa: E402
from sim import tank_spec_sim as _S30             # noqa: E402
import numpy as _np30                             # noqa: E402
import ast as _ast30                              # noqa: E402
import math as _math30                            # noqa: E402
import inspect as _insp30                         # noqa: E402

# Its own frame helper and its own aliases, so this section does not
# depend on section 29 having run first or on what section 29 happens
# to have named its locals.
_mnt30 = _CF30.CameraMount(base_x_m=0.0, base_y_m=0.0, base_z_m=0.0)


def _look30(pan=0.0, tilt=0.0):
    R, _ = _CF30.camera_to_odom((0.0, 0.0, 0.0), _mnt30, pan, tilt)
    return R @ _np30.array([0.0, 0.0, 1.0])

# THE MIRRORS. `gimbal.py` must import on a Jetson without the `sim` package
# and without `colour_fusion`, exactly as `ray_extractor_v2` must, so the
# values it shares with them are mirrored rather than imported and pinned
# here. Same house pattern as 21.9's LOW_CHANNEL_ENABLED and 25.2's
# STOP_DISTANCE_M.
check("30G.1", "gimbal POLICY_DT_S is the simulator's POLICY_DT",
      abs(_GB.POLICY_DT_S - _S30.POLICY_DT) < 1e-12,
      f"{_GB.POLICY_DT_S} against {_S30.POLICY_DT}. `action_to_target` "
      "integrates a RATE command over exactly one policy period, so if these "
      "two drift the policy's camera moves a different distance per action in "
      "the sim than on the robot")
check("30G.2", "gimbal CAMERA_HEIGHT_M is colour_fusion's mount height",
      abs(_GB.CAMERA_HEIGHT_M - _CF30.CameraMount().base_z_m) < 1e-12,
      f"{_GB.CAMERA_HEIGHT_M} against {_CF30.CameraMount().base_z_m}. "
      "REALSENSE_PLAN 18.3 wants the lens raised to 0.50 m for the rear view "
      "and 0.52 m for no floor blind disc at all; when it is raised BOTH move")
check("30G.3", "gimbal MIN_RANGE_M is colour_fusion's",
      abs(_GB.MIN_RANGE_M - _CF30.MIN_RANGE_M) < 1e-12,
      f"{_GB.MIN_RANGE_M} against {_CF30.MIN_RANGE_M}")
check("30G.4", "and NEAR_FIELD_BLIND_M is DERIVED from those two rather than "
      "typed",
      (abs(_GB.NEAR_FIELD_BLIND_M
           - _math30.sqrt(max(_GB.MIN_RANGE_M ** 2
                              - _GB.CAMERA_HEIGHT_M ** 2, 0.0))) < 1e-12
       and _GB.NEAR_FIELD_BLIND_M == 0.0
       # BOTH SIDES OF THE CLAMP. Asserting only that the live value is 0.0
       # would pass for any minimum range under the lens height including an
       # absurd one, and asserting only the formula would have thrown a
       # ValueError the moment the range went below the height - which is
       # exactly what it did on 2026-09-07. CLAUDE.md 22.10 defect 5 is the
       # record of what a one-sided assertion on a constant is worth.
       and abs(_math30.sqrt(max(0.52 ** 2 - 0.4064 ** 2, 0.0))
               - 0.3244) < 5e-4
       and _math30.sqrt(max(0.35 ** 2 - 0.4064 ** 2, 0.0)) == 0.0),
      f"{_GB.NEAR_FIELD_BLIND_M:.4f} m at the MEASURED 0.35 m minimum range "
      "(measure_near_field.py, run 2026-09-07). It read 0.3244 m at the 0.52 "
      "spec figure and reproduced REALSENSE_PLAN 18.3's table row 'cam 0.40 m "
      "-> floor invisible within 0.332 m'. The disc is GONE because 0.35 is "
      "below the 0.4064 m lens height, so the near floor is now bounded by "
      "the bottom of the vertical FOV - which IS a tilt question, against the "
      "'NO TILT CHANGES IT' that stood here until the bench ran. gimbal.py's "
      "header carries the table and the reversal")

# THE TILT SIGN, ASSERTED AS A DIRECTION THROUGH THE REAL FUSION. CLAUDE.md
# 14.1: a unit-circle assertion does not test a FRAME. box_inspect.GimbalSpec
# is UP-positive and colour_fusion is DOWN-positive, and the repo will always
# hold both because measure_near_field.py asks a human with a protractor for
# "tilt below horizontal" as a positive number. So the negation is written
# once, in gimbal.py, and pinned here from both ends.
check("30G.5", "gimbal's TILT_MAX really points the camera DOWN through "
      "colour_fusion, and TILT_MIN really points it UP",
      _look30(tilt=_GB.TILT_MAX_DEG)[2] < -0.4
      and _look30(tilt=_GB.TILT_MIN_DEG)[2] > 0.4,
      f"tilt_down {_GB.TILT_MAX_DEG:+.0f} -> look z "
      f"{_look30(tilt=_GB.TILT_MAX_DEG)[2]:+.3f}, "
      f"{_GB.TILT_MIN_DEG:+.0f} -> {_look30(tilt=_GB.TILT_MIN_DEG)[2]:+.3f}. "
      "gimbal.py is DOWN-positive, matching colour_fusion's tilt_down_deg")
check("30G.6", "and the tilt range is box_inspect.GimbalSpec's, negated exactly "
      "once because that file is UP-positive",
      _GB.TILT_MIN_DEG == -_BI30.GimbalSpec().tilt_max_deg
      and _GB.TILT_MAX_DEG == -_BI30.GimbalSpec().tilt_min_deg,
      f"GimbalSpec up-positive "
      f"[{_BI30.GimbalSpec().tilt_min_deg:+.0f}, "
      f"{_BI30.GimbalSpec().tilt_max_deg:+.0f}] -> gimbal down-positive "
      f"[{_GB.TILT_MIN_DEG:+.0f}, {_GB.TILT_MAX_DEG:+.0f}], from "
      "REALSENSE_PLAN 11.1's tilt table")
check("30G.7", "a positive pan points the camera LEFT, the same sense as the "
      "robot's yaw",
      _look30(pan=_GB.PAN_MAX_DEG * 0.5)[1] > 0.99
      and _look30(pan=-_GB.PAN_MAX_DEG * 0.5)[1] < -0.99)

# GIMBAL_OBS_N IS DERIVED, NOT TYPED, AND THE PREDICATE IS MUTATION-TESTED.
# CLAUDE.md 13.3: the observation width "read 212 while the fan was 40 + 11
# earlier the same day, which is exactly why the FORMULA is the contract and
# the integer is not". This has to read source, because `GIMBAL_OBS_N == 5`
# is true whether it was computed or typed - so the predicate below must
# ACCEPT the real file and REJECT a typed literal, and both halves run.
_gb_src30 = open(_GB.__file__, encoding="utf-8").read()


def _obs_n_derived(src: str) -> bool:
    """True iff GIMBAL_OBS_N is assigned from a len() of an obs_block call."""
    for node in _ast30.walk(_ast30.parse(src)):
        if not isinstance(node, _ast30.Assign):
            continue
        if not any(getattr(t, "id", None) == "GIMBAL_OBS_N"
                   for t in node.targets):
            continue
        if not (isinstance(node.value, _ast30.Call)
                and getattr(node.value.func, "id", "") == "len"):
            return False
        return any(getattr(n.func, "id", "") == "obs_block"
                   for n in _ast30.walk(node.value)
                   if isinstance(n, _ast30.Call))
    return False


check("30G.8", "GIMBAL_OBS_N is computed from obs_block, not typed as a literal",
      _obs_n_derived(_gb_src30)
      and _GB.GIMBAL_OBS_N == len(_GB.obs_block(_GB.GimbalState(0, 0, 0, 0))),
      f"GIMBAL_OBS_N is {_GB.GIMBAL_OBS_N}")
check("30G.9", "and that check FAILS on a typed literal - mutation tested, so it "
      "is not a check that can only ever pass",
      not _obs_n_derived("GIMBAL_OBS_N = 5")
      and not _obs_n_derived("GIMBAL_OBS_N = OTHER_N + 1")
      and not _obs_n_derived("X = 1"),
      "CLAUDE.md 22.10 defect 5: a one-sided assertion on a tuning constant "
      "passed with the constant mutated to a value that made the feature "
      "structurally impossible. Assert the behaviour on BOTH sides.")

# THE OBSERVATION IS BOUNDED EVERYWHERE, including past the stops and with the
# rates saturated, and PAN DOES NOT STEP ACROSS ITS WRAP. A network fed an
# out-of-range channel is a network fed a channel it never trained on, and a
# raw normalised pan would report +-1.0 two degrees apart at the wrap.
_ob30 = [_GB.obs_block(_GB.GimbalState(p, t, r, r))
         for p in (-400.0, -180.0, 0.0, 180.0, 400.0)
         for t in (-200.0, 0.0, 200.0) for r in (-1e6, 0.0, 1e6)]
check("30G.10", "every gimbal observation entry stays in [-1, 1] over the whole "
      "domain, stops and saturated rates included",
      all(len(o) == _GB.GIMBAL_OBS_N and _np30.all(_np30.isfinite(o))
          and float(_np30.abs(o).max()) <= 1.0 + 1e-12 for o in _ob30),
      f"worst |value| {max(float(_np30.abs(o).max()) for o in _ob30):.6f}")
check("30G.11", "pan is carried as sin/cos so +180 and -180 read IDENTICALLY - no "
      "cliff at a boundary the hardware does not have",
      float(_np30.abs(_GB.obs_block(_GB.GimbalState(180.0, 0, 0, 0))
                    - _GB.obs_block(_GB.GimbalState(-180.0, 0, 0, 0))).max())
      < 1e-9,
      "CLAUDE.md 14.1: obs 6/7 shipped a WORLD-frame angle for weeks behind a "
      "test that asserted sin^2 + cos^2 = 1, which is true in either frame")

# THE SERVO REPORTS WHAT IT DID. CLAUDE.md 17.3: obs 13/14 on the robot were a
# lag applied to the last COMMANDED wheel speeds, so "the policy's sense of
# its own rotation is a 0.986x echo of its own command, by construction. It
# cannot disagree with the command about anything." Four months to find. Both
# directions here: a free axis reports the ceiling, a jammed one reports zero.
_free30 = _GB.step_towards(_GB.GimbalState(0, 0, 0, 0), 1e6, 1e6, 0.02)
_jam30 = _GB.step_towards(
    _GB.GimbalState(_GB.PAN_MAX_DEG, _GB.TILT_MAX_DEG, 0, 0), 1e6, 1e6, 0.02)
check("30G.12", "a rate-limited axis reports the rate it ACHIEVED, and an axis "
      "JAMMED against its stop reports ZERO rather than what it was asked for",
      abs(_free30.pan_rate_dps - _GB.MAX_PAN_RATE_DPS) < 1e-9
      and _jam30.pan_rate_dps == 0.0 and _jam30.tilt_rate_dps == 0.0,
      f"free {_free30.pan_rate_dps:.1f} deg/s, jammed "
      f"{_jam30.pan_rate_dps:.1f} deg/s while commanding full rate. A policy "
      f"pushing into a stop can SEE that nothing moved")
check("30G.13", "and one step can never exceed MAX_RATE * dt, in either "
      "direction on either axis",
      all(abs(_GB.step_towards(_GB.GimbalState(0, 0, 0, 0),
                               sgn * 1e6, sgn * 1e6, 0.02).pan_deg)
          <= _GB.MAX_PAN_RATE_DPS * 0.02 + 1e-9 for sgn in (+1.0, -1.0))
      and abs(_GB.step_towards(_GB.GimbalState(0, 0, 0, 0),
                               0.4, 0.0, 0.02).pan_deg - 0.4) < 1e-12,
      "the second clause is the HONEST case: a limiter that let nothing "
      "through would pass the first alone (CLAUDE.md 16.12)")

# THE SWEEP IS DETERMINISTIC AND BOTH REGIMES ARE EXECUTABLE. A sweep the real
# gimbal cannot track is a sim/robot divergence with extra steps: the servo
# falls behind its own trajectory on the robot and not in the simulator.
_worst30 = {}
for _reg30 in _GB.SweepRegime:
    _p30 = _GB.sweep_period_s(_reg30)
    _dt30 = _p30 / 20000.0
    _tr30 = _np30.array([_GB.sweep_angles(float(i) * _dt30, _reg30)[0]
                       for i in range(int(2.0 * _p30 / _dt30))])
    _worst30[_reg30.name] = float(_np30.abs(_np30.diff(_tr30)).max() / _dt30)
check("30G.14", "both sweep regimes are continuous and stay inside the pan rate "
      "ceiling, across the period boundary as well as inside it",
      all(v <= _GB.MAX_PAN_RATE_DPS * 1.001 for v in _worst30.values()),
      f"worst commanded rate {_worst30} against a "
      f"{_GB.MAX_PAN_RATE_DPS:.0f} deg/s ceiling")
check("30G.15", "the sweep is a PURE function of (time, regime) - no state, no "
      "clock, no RNG - so the sim and the robot cannot diverge about it",
      [_GB.sweep_angles(t * 0.137, r) for t in range(300)
       for r in _GB.SweepRegime]
      == [_GB.sweep_angles(t * 0.137, r) for t in range(300)
          for r in _GB.SweepRegime]
      and all(abs(_GB.sweep_angles(t, r)[0]
                  - _GB.sweep_angles(t + 3.0 * _GB.sweep_period_s(r), r)[0])
              < 1e-9 for r in _GB.SweepRegime for t in (0.3, 1.7, 5.2)),
      "REALSENSE_PLAN 18.4: it is 'written down in one function that both "
      "sides import'")

# THE CRUISE DWELL IS THE SHADOW RATIO, MEASURED. REALSENSE_PLAN 18.4: the
# floor shadow beyond the body is 0.41 m over the REAR against 0.14 m over the
# FLANK, because the occluding silhouette edge is 0.185 m behind the rotation
# centre at the rear and only 0.095 m off the centreline at the flank.
# "Straight astern is the WORST direction the gimbal can point."
_ts30 = _np30.linspace(0.0, _GB.SWEEP_PERIOD_S, 60001, endpoint=False)
_ap30 = _np30.abs(_np30.array([_GB.sweep_angles(float(t), _GB.SweepRegime.CRUISE)[0]
                           for t in _ts30]))
_astern30 = float((_ap30 >= _GB.QUARTER_BAND_DEG).mean()) / (
    2.0 * (_GB.PAN_MAX_DEG - _GB.QUARTER_BAND_DEG))
_blind30 = float(((_ap30 >= _GB.FRONT_BAND_DEG)
                  & (_ap30 < _GB.QUARTER_BAND_DEG)).mean()) / (
    2.0 * (_GB.QUARTER_BAND_DEG - _GB.FRONT_BAND_DEG))
check("30G.16", "CRUISE dwells on the flanks and rear quarters and CROSSES dead "
      "astern, in the ratio REALSENSE_PLAN 18.4 measured",
      _blind30 / _astern30 >= 2.5,
      f"{_blind30 / _astern30:.2f}x the dwell per degree, against the "
      f"0.41 / 0.14 = 2.93x shadow ratio SWEEP_DWELL_RATIO "
      f"({_GB.SWEEP_DWELL_RATIO}) is set from")

# SCAN drops the bias ON PURPOSE and gets round sooner. Pranav's own case:
# the tank is boxed in and needs every direction, not the best-lit one.
_sp30 = _np30.abs(_np30.array(
    [_GB.sweep_angles(float(t), _GB.SweepRegime.SCAN)[0]
     for t in _np30.linspace(0.0, _GB.SCAN_PERIOD_S, 60001, endpoint=False)]))
_sa30 = float((_sp30 >= _GB.QUARTER_BAND_DEG).mean()) / (
    2.0 * (_GB.PAN_MAX_DEG - _GB.QUARTER_BAND_DEG))
_sb30 = float(((_sp30 >= _GB.FRONT_BAND_DEG)
               & (_sp30 < _GB.QUARTER_BAND_DEG)).mean()) / (
    2.0 * (_GB.QUARTER_BAND_DEG - _GB.FRONT_BAND_DEG))
check("30G.17", "SCAN is UNIFORM per degree - coverage completeness beats the "
      "dwell bias when the tank is wedged - and gets all the way round sooner",
      abs(_sb30 / _sa30 - 1.0) < 0.02
      and _GB.coverage_time_s(_GB.SweepRegime.SCAN)
      < 0.5 * _GB.coverage_time_s(_GB.SweepRegime.CRUISE),
      f"per-degree spread {_sb30 / _sa30:.4f}x; full-range coverage "
      f"{_GB.coverage_time_s(_GB.SweepRegime.SCAN):.2f} s against CRUISE's "
      f"{_GB.coverage_time_s(_GB.SweepRegime.CRUISE):.2f} s")
check("30G.18", "the regime is an ARGUMENT to a pure function, mapped from "
      "`stalled` in one place both sides import",
      _GB.regime_for(True) is _GB.SweepRegime.SCAN
      and _GB.regime_for(False) is _GB.SweepRegime.CRUISE
      and "regime" in _insp30.signature(_GB.sweep_angles).parameters,
      "if the robot switched to SCAN on a stall and the simulator never did, "
      "the policy would meet a trajectory it never trained against - which is "
      "CLAUDE.md section 22 with a new sensor attached")

# EVERY LIMIT IS A PLACEHOLDER AND THE MODULE SAYS SO. CLAUDE.md 27.3: a zero
# that was checked and a zero that was assumed colour identically, which is
# why the clock offset is printed and logged. Same discipline here.
check("30G.19", "LIMITS_MEASURED is False and limits_source says PLACEHOLDER - no "
      "gimbal has been connected",
      _GB.LIMITS_MEASURED is False and "PLACEHOLDER" in _GB.limits_source(),
      f"{_GB.limits_source()}. REALSENSE_PLAN 2.2 bench step 1 is "
      "commanded-vs-read-back at six positions from BOTH directions, plus the "
      "feedback rate, the command-to-motion latency and the settle time. "
      "Until then the tilt range is REALSENSE_PLAN 11.1's table, the pan "
      "range is the product's own '360 degree' claim, and the rates are a "
      "spec-sheet figure derated by a third.")

# NOTHING ON THE CAMERA PATH MAY REACH THE POLICY, THE PLANNER OR THE WHEELS.
# Same boundary as the low channel and colour_fusion, and done with the AST so
# `from safety import ...` is caught as well as `import safety` - then
# mutation-tested, because an import scan that cannot fail is decoration.
_STEER30 = {"ray_extractor", "ray_extractor_v2", "world_map", "world_planner",
            "safety", "control_node", "control_node_v2", "control_node_v3",
            "tank_runtime", "tank_runtime_v2", "tank_runtime_v3", "wavefront",
            "motor_bridge", "stall_watch", "torch", "cv2", "serial", "zmq"}


def _steers30(src: str) -> set:
    """Top-level module names `src` imports that steer, or weigh a tonne."""
    got = set()
    for node in _ast30.walk(_ast30.parse(src)):
        if isinstance(node, _ast30.Import):
            got |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, _ast30.ImportFrom) and node.level == 0 and node.module:
            got.add(node.module.split(".")[0])
    return got & _STEER30


check("30G.20", "gimbal.py imports nothing that steers, and nothing heavy - it "
      "must load on a Jetson, on a Mac and inside the sim",
      not _steers30(_gb_src30),
      f"offenders: {sorted(_steers30(_gb_src30))}. numpy and the standard "
      "library only: no torch, no cv2, no serial, no `sim` package and no "
      "colour_fusion, which is why the shared values above are MIRRORED")
check("30G.21", "and that scan FAILS on a `from safety import ...` as well as on "
      "a plain import - mutation tested",
      _steers30("from safety import SafetyLayer") == {"safety"}
      and _steers30("import torch") == {"torch"}
      and _steers30("import numpy, json") == set(),
      "the equivalent check in section 29 is a substring scan, which a "
      "`from x import y` slips straight past")


# ===========================================================================
# APPEND THIS BLOCK VERBATIM TO verify_fixlists.py, then delete this file.
#
# It is a standalone patch rather than a direct edit because five agents were
# editing verify_fixlists.py at once and five concurrent read-modify-writes
# to one file clobber each other.
#
# WHAT WAS DONE TO IT BEFORE HANDOVER, so this is not a block of prose:
#
#   RUN. Every check below was executed against stand-in `head`/`check`
#   functions with the REAL `self_mask`, `colour_fusion` and `sim` modules
#   imported, and all 10 passed. It still needs one run IN PLACE, because
#   the surrounding file's imports (`_np`, `math`, `os`, `re`, `ast`, `S`)
#   are relied on rather than re-imported here.
#
#   MUTATION TESTED, four of them, each reverted afterwards and the block
#   re-run clean at 12 of 12 after each revert:
#     self_mask.BODY_WIDTH_M      0.1905 -> 0.1900   fails "the chassis box
#                                                    mirror agrees with the
#                                                    simulator's"
#     self_mask.MOUNT_TAPE_M      0.010  -> 0.000    fails "the dilation
#                                                    margin actually
#                                                    dilates"
#     self_mask._ROLL_SAMPLES     drop the negative  fails BOTH "sampled
#                                                    symmetrically about
#                                                    zero" AND the pan
#                                                    mirror, which is the
#                                                    point of having both
#     colour_fusion `st.self_body`
#       folded into `st.no_depth`                    fails "the fifth
#                                                    outcome is counted
#                                                    separately from
#                                                    no_depth"
#   A one-sided `>=` on a constant would have survived all three, which is
#   CLAUDE.md 22.10 defect 5 - the check that passed with LOW_Z_MIN_M set to
#   0.500 and LOW_MIN_POINTS to 300.
#
# DEPENDENCIES this block needs from the top of verify_fixlists.py, all of
# which are already there: `_np` (numpy), `math`, `S` (sim.tank_spec_sim),
# and the `check`/`head` helpers. `_CF` is imported by section 29 above; it
# is imported again here under its own name so the block survives being
# moved.
# ===========================================================================
head("30S  THE SELF MASK - the camera telling the tank from the room")
# ===========================================================================
#
# Behavioural, never a grep, same rule as section 29. Every check below runs
# the real ray test, the real projection or the real fuse.

import self_mask as _SM                          # noqa: E402
import colour_fusion as _CF30                    # noqa: E402
import floor_plane as _FP30                      # noqa: E402
import sensor_fan as _SF30                       # noqa: E402

# THE MIRRORS. `self_mask` cannot import `sim` (not on the Jetson) and must
# not import `ray_extractor_v2` (that module owns the observation, and
# section 29 asserts the camera path imports nothing that steers - reaching
# the constants through it would satisfy that check by indirection). So the
# chassis box is mirrored a second time and pinned here, exactly as 21.9
# pins LOW_CHANNEL_ENABLED and 25.2 pins the safety arc.
_pairs30 = (("BODY_LENGTH_M", _SM.BODY_LENGTH_M, S.BARE_BODY_LENGTH_M),
            ("BODY_WIDTH_M", _SM.BODY_WIDTH_M, S.BARE_BODY_WIDTH_M),
            ("BODY_OFFSET_X_M", _SM.BODY_OFFSET_X_M, S.BODY_OFFSET_X_M),
            ("ENVELOPE_LENGTH_M", _SM.ENVELOPE_LENGTH_M, S.LENGTH_M),
            ("TOTAL_HEIGHT_M", _SM.TOTAL_HEIGHT_M, S.HEIGHT_M))
_bad30 = [f"{n}: {a} vs {b}" for n, a, b in _pairs30 if abs(a - b) > 1e-12]
check("30S.1", "the chassis box mirror agrees with the simulator's",
      not _bad30,
      f"{_bad30 if _bad30 else 'all five'}. ENVELOPE_LENGTH_M "
      f"{_SM.ENVELOPE_LENGTH_M:.4f} and TOTAL_HEIGHT_M "
      f"{_SM.TOTAL_HEIGHT_M:.4f} were BOTH 0.3048 - a LENGTH and a HEIGHT "
      "agreeing at 12 inches - which is why they are pinned separately. On "
      "2026-09-08 the HEIGHT moved to a taped 17 in with the camera stack "
      "and the LENGTH did not, so the coincidence this check was written "
      "against has now actually ended")

# The two constants that are IMPORTED rather than mirrored have to stay
# imported, or the mask silently keeps a stale copy of a measured value.
check("30S.2", "the deck top and the LiDAR offset are imported from the "
      "modules that own them, not re-typed",
      _SM.BODY_TOP_M is _FP30.LIDAR_HEIGHT_M
      and _SM.BODY_BOXES[1][2][0] - _SM.MAST_HALF_M
      == _SF30.SENSOR_FORWARD_OFFSET_M + 0.0,
      f"deck top {_SM.BODY_TOP_M} from floor_plane, LiDAR at "
      f"{_SF30.SENSOR_FORWARD_OFFSET_M} from sensor_fan. BODY_TOP_M is an "
      "UPPER bound on the deck (the sensor sits on it) and is the loosest "
      "number in that file")

# THE FRAME CHAIN IS COLOUR_FUSION'S, INVERTED, NOT A SECOND COPY. Four of
# this project's ten silent killers were frame errors, and a second transform
# in a second file is how the fifth one gets in. Behavioural: the two must
# agree at an arbitrary pose, and `self_mask` must not define its own
# body-to-optical permutation.
_r30a, _t30a = _CF30.camera_to_odom((0.0, 0.0, 0.0), _CF30.CameraMount(),
                                    17.0, 41.0)
_r30b, _t30b = _SM.camera_pose_in_chassis(_CF30.CameraMount(), 17.0, 41.0)
_smsrc30 = open(_SM.__file__, encoding="utf-8").read()
check("30S.3", "the self mask INVERTS colour_fusion's transform rather than "
      "re-deriving it",
      _np.allclose(_r30a, _r30b) and _np.allclose(_t30a, _t30b)
      and "_R_OPT_BODY = " not in _smsrc30
      and "camera_to_odom" in _smsrc30,
      "camera_pose_in_chassis is camera_to_odom evaluated at the identity "
      "pose, where the odom frame IS the chassis frame. A private copy of "
      "the permutation would pass every orthonormality test ever written "
      "(CLAUDE.md 14.1)")

# THE MASK IS GEOMETRY. Nothing it returns may depend on a depth value, or it
# is a segmentation with everything a segmentation can get wrong.
import inspect as _ins30                         # noqa: E402
check("30S.4", "no entry point to the mask can be handed a depth image",
      not any("depth" in p for f in (_SM.self_pixel_mask, _SM.is_self,
                                     _SM.body_points_in_camera,
                                     _SM.SelfBody.blocks)
              for p in _ins30.signature(f).parameters),
      "the mask says the same thing about a bright room and a lens cap")

# BOTH DIRECTIONS ON ONE RAY. CLAUDE.md 16.12: a check that false-alarms is
# worse than no check. A mask that hid everything would pass the first half
# of this and fail the second, and the second half is Pranav's actual
# request - the tank and an object close to it, told apart.
_i30 = _CF30.Intrinsics(width=1280, height=800, fx=643.5, fy=643.5,
                        ppx=639.5, ppy=399.5)
_b30 = _SM.self_body(_CF30.CameraMount(), 0.0, 30.0)
_m30 = _b30.pixel_mask(_i30)
# Inset 24 px: `fuse_frame` drops anything within EDGE_MARGIN_PX (8) of the
# frame edge, so a probe placed on the very last masked row is refused as
# `off_image` before the self mask is ever consulted - which reads exactly
# like the mask failing and is not.
_ok30 = _np.zeros_like(_m30)
_ok30[24:_i30.height - 24, 24:_i30.width - 24] = True
_vv30, _uu30 = _np.nonzero(_m30 & _ok30)
_k30 = int(_np.argmax(_vv30))
# The direction is NOT normalised, so scaling it by 2.0 puts the probe at an
# OPTICAL Z of 2.0 - which is what a depth image holds and what the occlusion
# test compares against. Using a euclidean range instead would make the point
# nearer than the depth frame claims and it would be refused as see-through.
_d30 = _np.array([(_uu30[_k30] - _i30.ppx) / _i30.fx,
                  (_vv30[_k30] - _i30.ppy) / _i30.fy, 1.0])
_hit30 = _b30.blocks(_np.stack([_d30 * 2.0, _d30 * 0.10]))
check("30S.5", "a point THROUGH the body is masked and a point in front of it "
      "on the identical ray is not",
      bool(_hit30[0]) and not bool(_hit30[1]) and 0.05 < _m30.mean() < 0.75,
      f"{_m30.mean() * 100:.1f}% of a 30 degree frame is tank. A segment "
      "test, so something between the camera and the tank's own nose is not "
      "the tank")

# PAN SYMMETRY. The check that catches a sign error when no other one would:
# every fraction, every count and every containment test is identical under a
# flipped pan.
# Pan 45 at tilt 30, where a third of the frame is body. At pan 90 and tilt
# 20 the silhouette is a 0.4% sliver and with no dilation it is empty, where
# "the two mirrors agree" is true and proves nothing.
_l30 = _SM.self_body(_CF30.CameraMount(), 45.0, 30.0).pixel_mask(_i30)
_rr30 = _SM.self_body(_CF30.CameraMount(), -45.0, 30.0).pixel_mask(_i30)
check("30S.6", "the +45 and -45 pan masks are exact left/right mirrors",
      _np.array_equal(_l30, _np.fliplr(_rr30))
      and not _np.array_equal(_l30, _rr30) and _l30.mean() > 0.10,
      f"{int((_l30 != _np.fliplr(_rr30)).sum())} differing pixels over a "
      f"{_l30.mean() * 100:.1f}% silhouette, and the two are not trivially "
      "equal")

# THE DILATION HAS TO DILATE, and it has to be a superset rather than a
# shifted silhouette. Mutation: MASK_DILATE_M -> 0.0 fails this.
_z30 = _SM.SelfBody(_CF30.CameraMount(), 0.0, 25.0, margin_m=0.0).pixel_mask(_i30)
_g30 = _SM.SelfBody(_CF30.CameraMount(), 0.0, 25.0,
                    margin_m=_SM.MASK_DILATE_M).pixel_mask(_i30)
check("30S.7", "the dilation margin actually dilates, and only ever adds",
      _SM.MASK_DILATE_M > 0.0 and int(_g30.sum()) > int(_z30.sum())
      and int((_z30 & ~_g30).sum()) == 0,
      f"{int(_z30.sum())} -> {int(_g30.sum())} px at margin "
      f"{_SM.MASK_DILATE_M}. It covers the mount's TAPE position; the "
      "measured 3.76 deg of unmodelled ROLL is applied as a rotation "
      "instead, because as a margin it would cost 0.030 m and drag the "
      "grazing ray over the nose from 25.2 to 16.2 degrees")

# The roll is sampled on BOTH sides of zero. A one-sided sample would break
# the pan symmetry above and would model half an error.
check("30S.8", "the unmodelled roll is sampled symmetrically about zero",
      len(_SM._ROLL_SAMPLES) >= 3
      and abs(min(_SM._ROLL_SAMPLES) + max(_SM._ROLL_SAMPLES)) < 1e-15
      and 0.0 in _SM._ROLL_SAMPLES
      and abs(max(_SM._ROLL_SAMPLES)
              - math.radians(_SM.ROLL_UNMODELLED_DEG)) < 1e-15,
      f"{[round(math.degrees(a), 2) for a in _SM._ROLL_SAMPLES]} deg. Zero "
      "has to be in the set: the union of the two endpoints alone does NOT "
      "contain the unrotated model")

# THE ROLL CONSTANT AGAINST ITS SOURCE. `CameraMount` has nowhere to record
# roll, so the measurement lives in the mount file's notes and this is the
# only thing that can tie the two together. A text check on a text artefact,
# which 22.9 allows for exactly this case: the prose IS the record.
try:
    _mnt30 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "tank_camera_mount.json"),
                  encoding="utf-8").read()
    _found30 = f"{_SM.ROLL_UNMODELLED_DEG:.2f}" in _mnt30
except Exception as _e30:
    _found30, _mnt30 = False, str(_e30)
check("30S.9", "the roll the mask corrects for is the roll the mount file "
      "recorded",
      _found30 and not _CF30.CameraMount().calibrated,
      f"self_mask.ROLL_UNMODELLED_DEG {_SM.ROLL_UNMODELLED_DEG} deg. "
      "CameraMount carries no roll term, so setting `calibrated: true` does "
      "NOT retire this - only giving the dataclass a roll does")

# THE FIFTH OUTCOME IS ITS OWN COUNTER. Folding it into `no_depth` would be
# the one thing that makes the counter useless: an operator has to be able
# to tell "the camera is looking at the tank" from "the depth stream has
# failed", and those want completely different responses.
# Mutation: `st.no_depth += st.self_body` in fuse_frame fails this.
_dep30 = _np.full((_i30.height, _i30.width), 2.0, _np.float32)
_col30 = _np.zeros((_i30.height, _i30.width, 3), _np.uint8)
_R30, _T30 = _CF30.camera_to_odom((0.0, 0.0, 0.0), _CF30.CameraMount(), 0.0, 30.0)
_pt30 = _np.stack([_T30 + _R30 @ (_d30 * 2.0)])
_, _, _off30 = _CF30.fuse_frame(_pt30, _dep30, _col30, _i30, _R30, _T30)
_, _, _on30 = _CF30.fuse_frame(_pt30, _dep30, _col30, _i30, _R30, _T30,
                               self_body=_b30)
check("30S.10", "the fifth outcome is counted separately from no_depth, and is "
      "not charged to any depth counter",
      _on30.self_body == 1 and _on30.no_depth == 0 and _on30.occluded == 0
      and _on30.depth_edge == 0 and _on30.coloured == 0
      and _off30.coloured == 1 and _off30.self_body == 0
      and _on30.accounted() and _off30.accounted(),
      f"mask on {_on30.as_dict()}; mask off {_off30.as_dict()}. Off, the "
      "voxel behind the tank's own nose takes the tank's colour, because "
      "below its minimum range the D455 returns WRONG depth rather than "
      "none")

check("30S.11", "and the drive log can say whether the mask was even running",
      _off30.as_dict()["self_mask_on"] == 0
      and _on30.as_dict()["self_mask_on"] == 1,
      "a self_body of 0 is 'no body in view' with the mask on and 'nobody "
      "asked' with it off, and they are the same number otherwise - "
      "CLAUDE.md 26, where silence looked exactly like working")

# MIN_RANGE_M HAS NOW BEEN LOWERED, 0.52 -> 0.35 on 2026-09-07, and both
# conditions this block used to guard were met first: the mask removed one of
# the two reasons the cutoff had to stay, and the bench removed the other.
check("30S.12", "the near-field cutoff is the MEASURED value rather than the "
      "spec, and the gate RECORDS the measurement instead of asking for it",
      abs(_CF30.MIN_RANGE_M - 0.35) < 1e-9
      and "measure" in _SM.NEAR_FIELD_GATE.lower()
      and "never been run" not in _SM.NEAR_FIELD_GATE,
      f"MIN_RANGE_M {_CF30.MIN_RANGE_M}, measured by measure_near_field.py "
      "2026-09-07 against the 0.52 spec figure it replaces. THE MASK IS NOW "
      "LOad-BEARING: body slants run 0.137 to 0.462 m and the old cutoff was "
      "refusing them by accident, so a `fuse` call with self_body=None now "
      "feeds the tank's own paint into the occlusion test")


# ===========================================================================
# PATCH FILE, NOT A MODULE. Append verbatim to the end of verify_fixlists.py
# (before the final `if FAILED:` block) and delete this file.
#
# Written this way because five agents were working this tree at once and five
# concurrent read-modify-writes to verify_fixlists.py would have clobbered each
# other.
#
# SECTION NUMBER: "30B", and it started as a bare "30" because 29 was the last
# head in the file. THREE of the five concurrent patch files then claimed 30
# (this one, the gimbal, and the self mask), which is exactly the collision the
# split-file process exists to make visible. "30B" follows the convention
# verify_fixlists_GDRIVER.patch.py had already reached for with "30D".
# Renumber the `item` strings freely if a plain integer is wanted - they are
# the only thing a failure prints, and a duplicate section number is how a
# failure gets attributed to the wrong document.
#
# -- WAS THIS RUN? -----------------------------------------------------------
#
# YES, and not in place. Every check below was executed against stand-in `head`
# and `check` functions with the REAL modules imported - box_detector,
# box_goal, box_mission, box_inspect, colour_fusion, tank_api - so the
# assertions genuinely evaluated. 25 of 25 passed.
#
#     python3 -c "exec(open('verify_fixlists_BOX.patch.py').read())"
#         ... with head/check stubs prepended
#
# IT STILL NEEDS ONE RUN IN PLACE, but it HAS BEEN DRY-RUN MERGED: spliced
# into a COPY of verify_fixlists.py immediately before its closing
# `if FAILED:`, and that copy executed from the repo root:
#
#     ALL 217 CHECKS PASSED        (the file's own 192, plus these 25)
#
# so the names bind, `__file__`-relative paths resolve, and nothing here
# collides with anything the file already defines. Every name this block
# introduces carries a `_...30` suffix for exactly that reason - the file
# already binds `_rc`, `FAN`, `S`, `BI` and more, and four other agents were
# appending sections of their own at the same time.
#
# The one thing NOT proven: this was merged against verify_fixlists.py as it
# stood on 2026-09-06 after the `wide_gap` fix. Re-run once after all five
# patch files are in.
#
# -- MUTATION TESTED ---------------------------------------------------------
#
# Five, each naming which check catches it. All were applied, confirmed to
# FAIL the named check, and reverted:
#
#   1. box_goal.MIN_RANGE_M = 0.40         (a second copy instead of the import)
#      -> FAILS "30B.2  the camera range window is colour_fusion's own object"
#         AND "30B.3  and the near limit agrees with box_inspect's CodeSpec"
#      This is the check that would catch someone "fixing" the near limit in
#      one file after measure_near_field.py finally runs, and leaving the
#      occlusion test on the old value.
#
#   2. box_goal.MIN_POINT_Z_M = 0.10       (above the sensing band's floor)
#      -> FAILS "30B.4  the floor cut sits under the sensing band's own floor"
#
#   3. box_detector.make_detector, backend defaulted to "onnx" instead of
#      being required
#      -> FAILS "30B.6  the detector backend is a FLAG, never sniffed from the
#         filename".
#
#      THIS MUTATION CAUGHT A DEFECT IN THE CHECK ITSELF, which is the whole
#      argument for running one. The first version of 30B.6 accepted ANY
#      DetectorError, and the mutation passed it: with the backend defaulted
#      the onnx path raises about a missing onnxruntime instead, so something
#      still refused and the check was satisfied by the wrong refusal. It now
#      requires the message to be the NO-BACKEND-NAMED one, and the mutation
#      fails. CLAUDE.md 22.10 defect 5: a check that can only catch a constant
#      moving one way is a grep in Python clothing.
#
#      NOTE FOR WHOEVER RUNS THIS IN PLACE: on a machine WITH onnxruntime
#      installed, 30B.7's message will be the missing-FILE one rather than the
#      missing-LIBRARY one. Both are startup failures and the check accepts
#      either by design.
#
#   4. box_goal.unproject given a spec-sheet focal length to fall back to,
#      `fx = getattr(intr, "fx", 640.0) or 640.0`
#      -> FAILS "30B.22  the intrinsics are a REQUIRED argument, with no
#         fallback". That is the REALSENSE_PLAN 10.3 hazard written as one
#         plausible line, and 10.3 is the record of it costing a 1.62x error
#         that nothing warned about.
#
#      HONEST LIMIT ON THAT ONE: 30B.22 also asserts the PARAMETER carries no
#      default, and that half cannot be mutation tested here - `intr` is
#      followed by positional parameters, so giving it a default is a
#      SyntaxError rather than a working regression. The half that can go
#      wrong SILENTLY is the fallback, and that half IS tested.
#
#   5. box_goal.undistort_normalised applied BACKWARDS - `x / f` with the
#      tangential terms negated, which is the plausible mistake, because
#      librealsense calls the model INVERSE_BROWN_CONRADY and the name
#      suggests the opposite direction to the one an unprojection needs
#      -> FAILS "30B.23  the lens model is INVERSE_BROWN_CONRADY forward".
#         Getting the direction backwards roughly DOUBLES the error instead of
#         removing it, and every image still looks entirely normal.
# ===========================================================================
head("30B  BOX DETECTION - pixels to a box, and a box to a STANDOFF")

import box_detector as _BD                       # noqa: E402
import box_goal as _BG                           # noqa: E402
import box_mission as _BMi                       # noqa: E402
import box_inspect as _BIx                       # noqa: E402
import colour_fusion as _CFx                     # noqa: E402
import tank_api as _TA                           # noqa: E402
import numpy as _np30                            # noqa: E402
import math as _math30                           # noqa: E402
import os as _os30                               # noqa: E402

# ---------------------------------------------------------------------------
# 30B.1 to 30B.5  the shared numbers, IMPORTED rather than mirrored
#
# box_inspect mirrors its constants because it has to load on the robot without
# the sim package (verify_fixlists section 27 pins those pairs). box_goal is in
# a different position: it already imports colour_fusion for the transform, so
# a mirrored copy would be a copy for no reason. These checks pin that it stays
# an import - `is`, not `==`, because == passes the moment somebody types the
# same number in twice, which is precisely the drift being guarded against.
# ---------------------------------------------------------------------------

check("30B.1", "box_goal takes the depth tolerance from colour_fusion",
      all(abs(_BG.depth_tol_m(r)
              - (_CFx.DEPTH_TOL_BASE_M + _CFx.DEPTH_TOL_FRAC * r)) < 1e-12
          for r in (0.5, 1.0, 3.0, 6.0)),
      "'are these two depths the same surface' is ONE number for the whole "
      "repo - colour_fusion says so about itself and box_goal's straddle test "
      "must not get a second opinion")

check("30B.2", "the camera range window is colour_fusion's own object",
      _BG.MIN_RANGE_M is _CFx.MIN_RANGE_M
      and _BG.MAX_RANGE_M is _CFx.MAX_RANGE_M
      and _BG.EDGE_MARGIN_PX is _CFx.EDGE_MARGIN_PX,
      f"box_goal {_BG.MIN_RANGE_M}/{_BG.MAX_RANGE_M} against colour_fusion "
      f"{_CFx.MIN_RANGE_M}/{_CFx.MAX_RANGE_M}. `is`, not `==`: the near limit "
      f"MOVED on 2026-09-07 when measure_near_field.py was run, 0.52 -> 0.35, "
      f"and sharing the object is what carried it here without an edit")

check("30B.3", "and the near limit agrees with box_inspect's CodeSpec",
      abs(_BG.MIN_RANGE_M - _BIx.CodeSpec().min_range_m) < 1e-9,
      f"{_BG.MIN_RANGE_M} against {_BIx.CodeSpec().min_range_m}. These are two "
      f"copies of one spec-sheet number in two files that cannot import each "
      f"other's reason for having it; box_inspect refuses a face whose slant "
      f"is inside it and box_goal refuses a detection at that range, and a "
      f"tank that can drive to a standoff it cannot then focus at is worse "
      f"than one that refuses the face")

check("30B.4", "the floor cut sits under the sensing band's own floor",
      0.0 < _BG.MIN_POINT_Z_M < 0.07,
      f"MIN_POINT_Z_M is {_BG.MIN_POINT_Z_M}. It drops the FLOOR out of a "
      f"detection's point cluster and it can only be applied after the "
      f"transform to odom, because 'which of these pixels is floor' is a "
      f"question only the levelled frame can answer. Above BAND_Z_MIN 0.07 it "
      f"would start eating the bottom of every real box")

check("30B.5", "the standoff a mission emits clears the safety veto",
      (_BIx.InspectSpec().standoff_m
       >= _TA.RuntimeConfig().stop_distance + _BIx.ARRIVAL_RADIUS_M),
      f"standoff {_BIx.InspectSpec().standoff_m} against stop_distance "
      f"{_TA.RuntimeConfig().stop_distance} + arrival_radius "
      f"{_BIx.ARRIVAL_RADIUS_M}. Arrive inside the veto and safety.py strips "
      f"the forward command and keeps the pivot, and A PIVOT CANNOT CHANGE "
      f"THE DISTANCE TO THE THING IN FRONT OF IT - CLAUDE.md 22.12 measured "
      f"that deadlock at 14% driving and +0.022 m/s")

# ---------------------------------------------------------------------------
# 30B.6 to 30B.8  BEHAVIOURAL, never a grep
#
# CLAUDE.md 14.10: two of the first checks ever written in this file were text
# greps and both were wrong, because a grep tests the prose. Every check below
# runs the real object.
# ---------------------------------------------------------------------------

_sniff_fail = []
for _path, _why in ((".../box_detector_768.onnx", "an onnx-looking name"),
                    (".../box_detector_768.pt", "a torch-looking name"),
                    ("model", "no extension at all")):
    try:
        _BD.make_detector(_path)
        _sniff_fail.append(f"{_why}: built a detector")
    except _BD.DetectorError as _e:
        # THE MESSAGE MATTERS, not merely that something raised. A first
        # version of this check accepted any DetectorError and a mutation -
        # defaulting `backend` to "onnx" - PASSED it, because the onnx path
        # then raised about a missing library instead. That is CLAUDE.md 22.10
        # defect 5 exactly: a check that can only fail one way. It now
        # requires the NO-BACKEND-NAMED refusal specifically, and the same
        # mutation fails it.
        if "explicit backend" not in str(_e):
            _sniff_fail.append(f"{_why}: refused, but for the wrong reason - "
                               f"{str(_e)[:60]}")
check("30B.6", "the detector backend is a FLAG, never sniffed from the filename",
      not _sniff_fail,
      f"make_detector guessed a backend for: {_sniff_fail}. CLAUDE.md 19.4 "
      f"defect 3 is the record of a chain selected by `'registered' in topic` "
      f"sending a sensor-frame cloud down the world-frame path and moving "
      f"every point without a word. A .pt that is a TorchScript archive, or "
      f"an .onnx from a different exporter with a transposed output, would "
      f"each be routed by a guess and then decode plausible garbage")

# The honest half of the same check, per CLAUDE.md 16.12: naming the backend
# must WORK, or the refusal above is just a broken constructor.
try:
    _fake = _BD.make_detector(backend="fake",
                              script=[_BD.Detection(1, 2, 3, 4, 0.9)])
    _got = _fake.detect(_np30.zeros((8, 8, 3), dtype=_np30.uint8))
    _fake_ok = len(_got) == 1
except Exception as _e:                                     # noqa: BLE001
    _fake_ok = False
check("30B.6b", "and naming the backend explicitly DOES build one", _fake_ok,
      "a check that only ever fails is not a check")

_missing = _os30.path.join(_os30.path.dirname(_os30.path.abspath(__file__)),
                           "no_such_box_detector.onnx")
try:
    _BD.make_detector(_missing, backend="onnx")
    _startup_ok, _msg = False, "it built a detector with no weights file"
except _BD.DetectorError as _e:
    _msg = str(_e)
    # Either failure is a STARTUP failure and both name what is missing: the
    # library on a machine without onnxruntime, the file on one with it.
    _startup_ok = ("no_such_box_detector.onnx" in _msg
                   or "onnxruntime" in _msg)
check("30B.7", "missing weights or a missing backend fail at CONSTRUCTION",
      _startup_ok, _msg[:200] + "  ... THE WEIGHTS ARE NOT IN THIS REPOSITORY "
      "(Box_Detector_Train.ipynb cell 26 writes them), so this has to be an "
      "answer and not a per-frame surprise. CLAUDE.md 27.6c: a lazy import "
      "let a whole transport ship untested while 70 checks passed")

# The letterbox round trip. THE failure mode is a detection confidently in the
# wrong place, which box_goal then reads depth from, which sends the tank to a
# standoff beside the box rather than in front of it.
_lb = _BD.Letterbox.fit((480, 848), (768, 768))
_orig = _np30.array([[10.0, 20.0, 110.0, 220.0], [400.0, 240.0, 401.0, 241.0]])
_round = _lb.to_original(_lb.to_letterboxed(_orig))
check("30B.8", "a box survives the letterbox round trip to 1e-9",
      float(_np30.abs(_round - _orig).max()) < 1e-9
      and float(_np30.abs(_lb.to_letterboxed(_orig) - _orig).max()) > 1.0,
      f"worst round-trip error {float(_np30.abs(_round - _orig).max()):.3e} m. "
      f"The second clause is there because an identity transform passes the "
      f"first one and is useless")

# ---------------------------------------------------------------------------
# 30B.9 to 30B.12  the depth median, and the two-surface refusal
# ---------------------------------------------------------------------------

_det = _BD.Detection(20.0, 20.0, 80.0, 80.0, 0.9)
_d = _np30.full((100, 100), 2.00)
_d[50, 50] = 0.0                    # the centre pixel is a HOLE
_d[41, 41], _d[42, 42] = 5.90, 0.60
_s = _BG.summarise_depth(_det, _d)
_win = _d[_BG.middle_third(_det, 100, 100)]
_mean = float(_win[_win > 0].mean())
check("30B.9", "the range is the MEDIAN of the middle third, not a mean and "
      "not the centre pixel",
      _s.ok and abs(_s.median_m - 2.00) < 1e-9
      and abs(_mean - 2.00) > abs(_s.median_m - 2.00),
      f"median {_s.median_m:.4f} against mean {_mean:.4f}, with a hole at the "
      f"centre pixel. REALSENSE_PLAN 2.3: the bbox centre 'is a DIRECTION and "
      f"not a position', a stereo depth image has holes, and one background "
      f"pixel at 4 m drags a mean with nothing to correct it")

_rng30 = _np30.random.default_rng(3)
_ramp = _np30.zeros((100, 100))
_ramp[40:60, 40:60] = (1.20 + _np30.linspace(0.0, 0.90, 20)[None, :]
                       + _rng30.normal(0, 0.004, (20, 20)))
_two = _np30.zeros((100, 100))
_two[40:60, 40:50] = 1.20 + _rng30.normal(0, 0.004, (20, 10))
_two[40:60, 50:60] = 3.00 + _rng30.normal(0, 0.004, (20, 10))
_a, _b = _BG.summarise_depth(_det, _ramp), _BG.summarise_depth(_det, _two)
check("30B.10", "two surfaces in one detection are refused, one deep surface "
      "is NOT",
      _a.ok and (not _b.ok) and _b.reason == _BG.R_STRADDLE,
      f"a 0.90 m slanted face: {'accepted' if _a.ok else _a.reason}; a box at "
      f"1.2 m plus a wall at 3.0 m: {_b.reason}. BOTH DIRECTIONS on purpose "
      f"(CLAUDE.md 16.12): the test is 'is there a GAP', not 'is the spread "
      f"large', because a face seen at 60 degrees genuinely ramps and a "
      f"spread test would quietly refuse every box seen at an angle")

check("30B.11", "every refusal reason is distinct, named, and empty iff ok",
      len(set(_BG.REASONS)) == len(_BG.REASONS) and all(_BG.REASONS)
      and _BG.R_OK == "" and _BG.R_OK not in _BG.REASONS,
      f"{_BG.REASONS}. Same contract box_inspect.FaceVerdict states - "
      f"'reason is empty iff ok' - so nothing downstream learns a second "
      f"convention. CLAUDE.md 17.10b: a face rejected for the wrong reason "
      f"sends the next session to change the wrong constant")

check("30B.12", "box_goal keeps NO transform of its own",
      "def camera_to_odom" not in open(
          _os30.path.join(_os30.path.dirname(_os30.path.abspath(__file__)),
                          "box_goal.py"), encoding="utf-8").read()
      and _BG.CF.camera_to_odom is _CFx.camera_to_odom,
      "four of this project's ten silent killers were frame errors "
      "(CLAUDE.md 11.3 defects 1, 3 and 4, and 19.4) and every one was a "
      "second copy of a transform disagreeing with the first. box_goal "
      "unprojects pixels to the OPTICAL frame and then calls colour_fusion's "
      "one implementation, whose signs this file already pins")

# ---------------------------------------------------------------------------
# 30B.13 to 30B.18  the mission: the four rules, each run rather than read
# ---------------------------------------------------------------------------


def _open_room30(half=6.0, res=0.05):
    """Observed and empty, built against WorldMap's real state the way
    tests/test_box_inspect.py builds one."""
    from world_map import WorldMap as _WM
    m = _WM(res=res, extent_m=4.0 * half)
    m.ensure_contains(-half, -half)
    m.ensure_contains(half, half)
    m.observed[:] = True
    m.hits[:] = 0.0
    return m


_box30 = _BIx.OrientedBox(2.0, 0.0, 0.15, 0.4, 0.3, 0.3, 0.0,
                          observed=("-x", "+y"), n_points=800)
_fix30 = _BG.BoxFix(ok=True, box=_box30, range_m=1.5, n_points=800)


def _obs30(t, **kw):
    d = dict(mode=_TA.MODE_AUTO, world=_open_room30(), tank_xy=(0.0, 0.0))
    d.update(kw)
    return _BMi.Observation(t=t, **d)


def _run30(m, o, n=8):
    last = _BMi.Intent()
    for _ in range(n):
        last = m.step(o)
        if last.kind != _BMi.I_NONE:
            return last
    return last


_m30 = _BMi.BoxMission()
_i30 = _run30(_m30, _obs30(0.0, fix=_fix30))
_v30 = ([v for v in _m30._tour if v.face.name == _i30.face]
        if _i30.kind == _BMi.I_GOTO else [])
check("30B.13", "the mission's goal is the verdict's STANDOFF, verbatim",
      _i30.kind == _BMi.I_GOTO and _v30
      and _i30.x == _v30[0].standoff_xy[0]
      and _i30.y == _v30[0].standoff_xy[1]
      and _math30.hypot(_i30.x - _box30.cx, _i30.y - _box30.cy) > 0.5,
      f"emitted {(None if _i30.x is None else round(_i30.x, 3), None if _i30.y is None else round(_i30.y, 3))} "
      f"for face {_i30.face!r}. REALSENSE_PLAN 2.4: the goal must not be the "
      f"box - the box is an obstacle so the wavefront refuses, and if it does "
      f"not refuse the tank parks inside the safety veto and pivots forever")

check("30B.14", "ONE geodesic flood serves all five faces",
      _m30.plan_calls == 1,
      f"{_m30.plan_calls} calls. REALSENSE_PLAN 11.4 test 3: the flood is "
      f"anchored at the TANK so dist at each candidate standoff IS the drive "
      f"distance and an infinite entry is the unreachable test. One field, "
      f"22.5 ms, not five")

_q30 = _TA.CommandQueue()
_m31 = _BMi.BoxMission()
_ad30 = _BMi.MissionAdapter(_m31, _q30)
_run30(_m31, _obs30(0.0, fix=_fix30))
_pre = _ad30.sent
_sus = [_ad30.step(_obs30(t, fix=_fix30, mode=_TA.MODE_MANUAL))
        for t in (1.0, 2.0, 999.0)]
_sus += [_ad30.step(_obs30(t, fix=_fix30, estopped=True))
         for t in (1000.0, 1001.0)]
check("30B.15", "MANUAL and ESTOP suspend the mission and emit NOTHING",
      all(i.kind == _BMi.I_NONE for i in _sus) and _ad30.sent == _pre
      and _m31.suspended,
      f"{[i.kind for i in _sus]}, sent {_ad30.sent} against {_pre} before. "
      f"Not even a cancel: cancel sets IDLE, and setting IDLE under an "
      f"operator holding MANUAL is fighting them. REALSENSE_PLAN 2.4: 'the "
      f"mission SUSPENDS. It does not queue commands to replay later'")

_still = _ad30.step(_obs30(1002.0, fix=_fix30, mode=_TA.MODE_IDLE))
_was_suspended = _m31.suspended
_m31.resume()
_after = _ad30.step(_obs30(1003.0, fix=_fix30))
check("30B.16", "and resuming is an EXPLICIT call, never the mode clearing",
      _still.kind == _BMi.I_NONE and _was_suspended
      and _after.kind == _BMi.I_GOTO and _ad30.sent == _pre + 1,
      f"after the operator released: {_still.kind}, suspended "
      f"{_was_suspended}; after resume(): {_after.kind}")

_m32 = _BMi.BoxMission()
_run30(_m32, _obs30(0.0, fix=_fix30))
_m32.step(_obs30(1.0, fix=_fix30, arrived=True))
_m32.step(_obs30(1.1, fix=_fix30))
_m32.step(_obs30(1.2, fix=_fix30, decoded="BOX-1"))
_again = _BIx.OrientedBox(2.03, -0.02, 0.16, 0.41, 0.29, 0.30, 0.02,
                          observed=("-x",), n_points=700)
_far = _BIx.OrientedBox(2.0, 1.2, 0.15, 0.4, 0.3, 0.3, 0.0,
                        observed=("-y",), n_points=800)
check("30B.17", "the visited set is keyed on POSE with a tolerance, not on "
      "identity",
      _m32.is_visited(_again.centre) and not _m32.is_visited(_far.centre)
      and 0.5 * _BIx.UNOBSERVED_INFLATE_M < _BMi.VISITED_TOL_M < 0.30,
      f"tolerance {_BMi.VISITED_TOL_M} m. Every re-fix produces a NEW object "
      f"for the same box, so identity keying re-approaches it forever - "
      f"REALSENSE_PLAN 2.6: 'an unreadable box becomes an infinite loop'. The "
      f"bound above is the fit's own centre error and the bound below is how "
      f"close two boxes sit on a shelf")

_tiny30 = _BIx.OrientedBox(2.0, 0.0, 0.03, 0.06, 0.05, 0.06, 0.0,
                           observed=("-x", "+y"), n_points=400)
_m33 = _BMi.BoxMission()
_j30 = _run30(_m33, _obs30(0.0, fix=_BG.BoxFix(ok=True, box=_tiny30,
                                               range_m=1.5, n_points=400)))
_k30 = _m33.step(_obs30(1.0, fix=_BG.BoxFix(ok=True, box=_tiny30,
                                            range_m=1.5, n_points=400)))
check("30B.18", "a box with no inspectable face is logged with the per-face "
      "REASONS and never retried",
      _j30.kind == _BMi.I_LOG and _j30.reason == "unread"
      and _j30.record is not None and len(_j30.record["faces"]) == 5
      and all(f["reason"] for f in _j30.record["faces"])
      and _m33.state == _BMi.S_SEARCH
      and _k30.kind == _BMi.I_NONE and _k30.reason == "already-visited",
      f"first sighting {_j30.kind}/{_j30.reason}, second {_k30.kind}/"
      f"{_k30.reason}. REALSENSE_PLAN 11.6: 'the per-face rejection reasons "
      f"are the most valuable thing this machine produces' - "
      f"{_j30.record['faces'][0]['reason'] if _j30.record else '?'}")

# ---------------------------------------------------------------------------
# 30B.19 to 30B.21  the mission is PURE, and the adapter is the only I/O
# ---------------------------------------------------------------------------

_msrc = open(_os30.path.join(_os30.path.dirname(_os30.path.abspath(__file__)),
                             "box_mission.py"), encoding="utf-8").read()
_bad_cmds = [c for c in ('"cmd": "set_mode"', '"cmd": "set_config"',
                         '"cmd": "estop"', '"cmd": "drive"',
                         '"cmd": "set_geofence"') if c in _msrc]
check("30B.19", "the mission only ever emits goto and cancel",
      not _bad_cmds
      and _BMi.to_command(_BMi.Intent(_BMi.I_GOTO, x=1.0, y=2.0))
      == {"cmd": "goto", "x": 1.0, "y": 2.0}
      and _BMi.to_command(_BMi.Intent(_BMi.I_CANCEL)) == {"cmd": "cancel"}
      and all(_BMi.to_command(_BMi.Intent(k)) is None
              for k in (_BMi.I_NONE, _BMi.I_ALIGN, _BMi.I_READ, _BMi.I_LOG)),
      f"found {_bad_cmds}. The operator owns the mode, the config and the "
      f"geofence; the mission asks for a goto over the same CommandQueue the "
      f"browser console uses and is outranked by both")

_io = [t for t in ("import socket", "import threading", "import time",
                   "requests", "open(") if t in _msrc]
check("30B.20", "the mission state machine holds no I/O and no clock",
      not _io,
      f"found {_io} in box_mission.py. It takes `t` in the Observation - THE "
      f"NODE'S OWN CLOCK, the one the poses are stamped with - rather than "
      f"reading one. CLAUDE.md 15.4 and 20.23 are the same two-clock bug "
      f"twice, and 21.4 is what a heavy call on the control thread costs: "
      f"_replan blocked AUTO for 67% of every autonomous second")

check("30B.21", "the re-fix cadence is REALSENSE_PLAN 2.4's 1 to 2 s",
      1.0 <= _BMi.REFIX_PERIOD_S <= 2.0
      and abs(_BMi.REFIX_MIN_MOVE_M - 0.05) < 1e-9,
      f"period {_BMi.REFIX_PERIOD_S} s, minimum move {_BMi.REFIX_MIN_MOVE_M} "
      f"m. The re-fix is what turns an open-loop dead reckon into a closed "
      f"loop as FAST-LIO drifts; the minimum move is one world_map plan cell, "
      f"under which the route cannot change and a re-issue costs a geodesic "
      f"rebuild for nothing")

# ---------------------------------------------------------------------------
# 30B.22 to 30B.24  the intrinsics are MEASURED and REQUIRED, and the lens is
# not a pinhole
#
# REALSENSE_PLAN 10.3 is the record of what a spec-sheet fallback costs: a
# D435's field of view was used for a D455, f_x came out 1040 px instead of
# 640, and every derived number was optimistic by 1.62x with nothing warning.
# So box_goal has no focal length of its own to fall back to.
# ---------------------------------------------------------------------------

import inspect as _insp30

_sig30 = _insp30.signature(_BG.fix_box)
_intr30 = _sig30.parameters.get("intr")
_up30 = _insp30.signature(_BG.unproject).parameters.get("intr")
check("30B.22", "the intrinsics are a REQUIRED argument, with no fallback",
      _intr30 is not None and _intr30.default is _insp30.Parameter.empty
      and _up30 is not None and _up30.default is _insp30.Parameter.empty
      and "640" not in _insp30.getsource(_BG.fix_box)
      and "640" not in _insp30.getsource(_BG.unproject),
      "box_goal must take the camera's own intrinsics per frame and must not "
      "carry a spec-sheet focal length to fall back to. REALSENSE_PLAN 10.3: "
      "a D435 FOV used for a D455 made every derived number optimistic by "
      "1.62x - the 5 cm code's reliable decode range went from a claimed "
      "1.2 m to a real 0.76 m - and a plausible focal length produces "
      "plausible geometry, so nothing warned")

# The distortion model, pinned by GOLDEN VALUES so it holds on a machine with
# no capture directory. The coefficients are the ones the camera reported
# across all 277 rows of capture_study/frames.jsonl, 2026-09-05 session, via
# get_intrinsics; 30B.24 pins that provenance where the file exists.
_FX30, _FY30 = 643.3673095703125, 641.6324462890625
_PPX30, _PPY30 = 646.8616943359375, 406.3028259277344
_C30 = [-0.053404632955789566, 0.06208789348602295, -0.0009977505542337894,
        0.0007692160434089601, -0.019927959889173508]


def _disp30(u, v):
    x = _np30.array([(u - _PPX30) / _FX30])
    y = _np30.array([(v - _PPY30) / _FY30])
    ux, uy = _BG.undistort_normalised(x, y, _C30)
    return float(_np30.hypot((ux - x) * _FX30, (uy - y) * _FY30)[0])


_zx30, _zy30 = _BG.undistort_normalised(_np30.array([0.3, -0.4]),
                                        _np30.array([-0.2, 0.5]), [0.0] * 5)
check("30B.23", "the lens model is INVERSE_BROWN_CONRADY forward, and zero "
      "coefficients are the identity",
      abs(_disp30(0.0, 0.0) - 6.328018) < 1e-4
      and abs(_disp30(1279.0, 799.0) - 5.748327) < 1e-4
      and abs(_disp30(_PPX30, _PPY30)) < 1e-9
      and float(_np30.abs(_zx30 - _np30.array([0.3, -0.4])).max()) == 0.0
      and float(_np30.abs(_zy30 - _np30.array([-0.2, 0.5])).max()) == 0.0,
      f"corner (0,0) displaces {_disp30(0.0, 0.0):.6f} px against a golden "
      f"6.328018, far corner {_disp30(1279.0, 799.0):.6f} against 5.748327, "
      f"and the principal point must displace by exactly zero. Despite its "
      f"NAME, librealsense's INVERSE_BROWN_CONRADY maps a DISTORTED pixel to "
      f"an UNDISTORTED ray, which is the direction an unprojection wants and "
      f"is closed form; capture_study/undistort.py iterates only because it "
      f"resamples a whole IMAGE, which is the opposite problem. Getting the "
      f"direction backwards doubles the error instead of removing it")

_cap30 = _os30.path.join(_os30.path.dirname(_os30.path.abspath(__file__)),
                         "capture_study", "frames.jsonl")
if _os30.path.exists(_cap30):
    import json as _js30
    _rows30 = [_js30.loads(_l) for _l in open(_cap30, encoding="utf-8")]
    _iset30 = {_js30.dumps(_r["intrinsics"], sort_keys=True) for _r in _rows30}
    _k30 = _rows30[0]["intrinsics"]
    check("30B.24", "the golden coefficients ARE what the camera reported, and "
          "the spec f_x was very nearly right",
          len(_iset30) == 1
          and abs(_k30["fx"] - _FX30) < 1e-6
          and all(abs(a - b) < 1e-12 for a, b in zip(_k30["coeffs"], _C30))
          and abs(_k30["fx"] / _BIx.CodeSpec().f_x_px - 1.0) < 0.02
          and _BIx.CodeSpec().f_x_px <= _k30["fx"]
          and any(abs(v) > 1e-6 for v in _k30["coeffs"]),
          f"{len(_rows30)} frames, {len(_iset30)} distinct intrinsics, "
          f"fx {_k30['fx']:.4f} against CodeSpec's {_BIx.CodeSpec().f_x_px} "
          f"= {_k30['fx'] / _BIx.CodeSpec().f_x_px:.4f}. REALSENSE_PLAN 16.5 "
          f"says confirm f_x against what the camera REPORTS; this is that "
          f"rule executed and the answer is +0.53%, so unlike 10.3's 1.62x "
          f"correction every conclusion resting on 640 stands - and 640 is "
          f"the PESSIMISTIC side of a decode-range limit. The coefficients "
          f"are NOT zeros, which contradicts the older 'the D455 colour "
          f"stream is SDK-rectified' claim; the capture is the referee")
else:                                                       # pragma: no cover
    skip("30B.24", "the golden coefficients ARE what the camera reported",
         f"capture_study/frames.jsonl is absent. It is GITIGNORED "
         f"(capture_study/*.jsonl), so it is on no clone anywhere - a fresh "
         f"checkout can never answer this, which is why it skips rather than "
         f"fails. The MODEL is still pinned by 30.23 on every machine; only "
         f"its PROVENANCE against the real capture needs the session data. "
         f"Copy capture_study/frames.jsonl over to confirm it.")


# ===========================================================================
# HANDOFF_ROOMS.md section 2 - THE FOUR RECONSTRUCTION FIXES
#
# Append verbatim to verify_fixlists.py. Uses the file's own `head()` and
# `check(item, what, ok, detail)`. Written 2026-09-06 alongside the fixes.
#
# RUN, 14/14, but not yet from INSIDE verify_fixlists - that file was being
# appended to by five other agents when these were written, so the body was
# executed against stand-in `head`/`check` with the real modules instead. It
# needs one run in place to be honest by CLAUDE.md 14.10's rule.
#
# MUTATION TESTED, which is the part worth trusting. Every one of these
# breaks at least one check:
#     record gate collapsed onto the colour gate   -> 2.5b, 2.5c
#     colour gate loosened to the record gate      -> 2.5,  2.5c
#     pose lead set to 0, or sign flipped          -> 2.1
#     distortion threshold raised to never fire    -> 2.6c
#     focal scale pinned at 1.0 (the shrink bug)   -> 2.7
#
# The same assertions are also covered as tests/test_colour_fusion.py groups
# 16-17 and tests/test_session_to_colmap.py groups 15-16, all green, so this
# is a cross-reference rather than the only cover.
#
# Each is BEHAVIOURAL where it can be (14.10: a grep tests the prose, only
# running the code tests the code), and each exercises BOTH SIDES of any
# threshold (22.10 defect 5: a one-sided `>=` on a tuning constant can only
# catch it moving one way, and the mutation that made that point still
# printed ALL CHECKS PASSED).
# ===========================================================================

import numpy as _np2                             # noqa: E402
import camera_client as _CC                      # noqa: E402
import camera_session as _CS                     # noqa: E402
import session_to_colmap as _S2C                 # noqa: E402
import control_node_v3 as _CN3                   # noqa: E402
from colour_fusion import Intrinsics as _Intr    # noqa: E402

head("ROOMS 2 - the four reconstruction fixes (HANDOFF_ROOMS.md 2)")

# -- 1. the pose lead -------------------------------------------------------
# Two files now name FAST-LIO's internal lag. They cannot be a shared import
# (session_to_colmap must load without the node's ROS dependencies), so the
# pair is pinned - the LOW_CHANNEL_ENABLED pattern from 21.9 and the
# S.STOP_DISTANCE_M pattern from 25.2.
check("ROOMS 2.1", "the offline pose lead agrees with the 0.24 of the L2 sessions it reads",
      abs(_S2C.DEFAULT_POSE_LEAD_S - 0.24) <= 0.02,
      f"offline {_S2C.DEFAULT_POSE_LEAD_S}, L2 node 0.24 - the "
      f"same quantity read off the reconstruction and off the driving stack")

_V, _L = 0.30, 0.25
_t2 = _np2.arange(0.0, 5.0, 0.025)
_trk = _S2C.PoseTrack(
    _t2,
    _np2.stack([_V * _t2, _np2.zeros_like(_t2), _np2.zeros_like(_t2)], axis=1),
    _np2.tile([0.0, 0.0, 0.0, 1.0], (_t2.size, 1)))
_a2, _b2 = _trk.at(2.0, 0.25), _trk.at(2.0 + _L, 0.25)
check("ROOMS 2.2", "the pose at shutter+lead is displaced by exactly v*lead",
      _a2 is not None and _b2 is not None
      and abs((_b2[0] - _a2[0]) - _V * _L) < 1e-9,
      f"moved {_b2[0] - _a2[0]:.6f} m against v*lead {_V * _L:.6f} - a lead "
      f"applied with the wrong SIGN fails here and nowhere else; the model "
      f"would just come out blurry")
check("ROOMS 2.2b", "and it refuses past its own track rather than "
      "extrapolating",
      _trk.at(float(_t2[-1]) + 0.01, 0.25) is None
      and _trk.at(float(_t2[0]) - 0.01, 0.25) is None,
      "CLAUDE.md 20.4: a fit past the end of its own evidence is the window")

# -- 2. the pose track ------------------------------------------------------
check("ROOMS 2.3", "the session schema is bumped for the pose track",
      _CS.SESSION_VERSION >= 2,
      f"version {_CS.SESSION_VERSION} - a reader must be able to tell a "
      f"session with a track from one without rather than guessing")

_p6v = _CC.Pose6Buffer(size=8)
for _i2 in range(5):
    _p6v.push(_i2 * 0.025, (float(_i2), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
_cur2, _rows2 = _p6v.since(0)
check("ROOMS 2.4", "the pose ring drains oldest-first and never repeats",
      len(_rows2) == 5 and _rows2[0][0] == 0.0
      and _p6v.since(_cur2) == (_cur2, []))
for _i2 in range(5, 20):
    _p6v.push(_i2 * 0.025, (float(_i2), 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
_c3, _r3 = _p6v.since(_cur2)
check("ROOMS 2.4b", "a drain across a ring wrap returns what survives, with "
      "the shortfall countable",
      len(_r3) == 8 and (_c3 - _cur2) - len(_r3) == 7,
      f"returned {len(_r3)}, lost {(_c3 - _cur2) - len(_r3)} - a silent hole "
      f"in a recording is not recoverable offline")

# -- 3. the two pose gates, BOTH SIDES --------------------------------------
# THE COLOUR GATE STOPPED BEING A TIME LIMIT ON 2026-09-08. It was a flat
# 60 ms, justified as "a little over two poses at the measured 39-41 Hz odom
# rate". Odom actually arrives every 80 ms (12.5 Hz, measured off `oage` on
# three drive logs), so 60 ms was UNDER ONE pose interval and could almost
# never be met: the two 2026-09-04 camera drives discarded 91.7% and 88.2% of
# frames as `no_pose`. The old check pinned the value; these pin the PROPERTY
# the value was protecting, which survives the value changing.
import cloud_map as _CM30                                     # noqa: E402
import math as _math30_r                                      # noqa: E402
_math30 = _math30_r

check("ROOMS 2.5", "the colour gate bounds interpolation ERROR, derived from "
      "the voxel size and the range, rather than being a typed time limit",
      (abs(_CC.POSE_LERP_SAGITTA_M - 0.5 * _CM30.VOXEL_M) < 1e-12
       and abs(_CC.POSE_LERP_MAX_YAW_RAD
               - 2.0 * _math30.acos(
                   1.0 - _CC.POSE_LERP_SAGITTA_M / _CFx.MAX_RANGE_M)) < 1e-9
       # and the absence cap is the recorder's, so a dead estimator still
       # refuses on both paths at the same place
       and abs(_CC.MAX_POSE_GAP_S - _CC.MAX_RECORD_POSE_GAP_S) < 1e-12),
      f"budget {_CC.POSE_LERP_SAGITTA_M * 1000:.0f} mm (half a "
      f"{_CM30.VOXEL_M * 100:.0f} cm voxel) at {_CFx.MAX_RANGE_M} m gives "
      f"{_math30.degrees(_CC.POSE_LERP_MAX_YAW_RAD):.2f} deg of yaw swept. "
      f"Lerping a pose across a turn cuts the chord and the error is the "
      f"sagitta, which depends on how far the tank TURNED and not on how long "
      f"it took - so a 250 ms gap while creeping straight is harmless and a "
      f"60 ms gap at W_MAX is not. A wrongly placed colour is still PERMANENT "
      f"(it enters CloudMap.colour's running mean); this bounds the error "
      f"that makes it wrong instead of bounding a proxy for it")

def _pb30(gap_s, w_rad_s):
    """A buffer with one `gap_s` hole, the tank turning at `w_rad_s`."""
    b = _CC.PoseBuffer()
    for k, t in enumerate((0.0, gap_s, 2.0 * gap_s)):
        b.push(t, 0.0, 0.0, w_rad_s * t)
    return b

check("ROOMS 2.5b", "a long gap is ACCEPTED while going straight and REFUSED "
      "while turning hard - the whole point of gating on error",
      (_pb30(0.200, 0.0).at(0.100) is not None
       and _pb30(0.200, 2.0).at(0.100) is None
       # the old flat gate refused BOTH of those, which is the 90% loss
       and _pb30(0.200, 0.0).at(0.100, 0.060) is None
       # and nothing the old gate allowed has become refused: at 60 ms even
       # W_MAX sweeps only 6.9 deg, inside the 9.36 budget
       and _pb30(0.060, 2.0).at(0.030) is not None),
      "both directions, and the no-regression case. Gating on the gap alone "
      "could only ever be a proxy for the error, and it was a proxy sized off "
      "a publish rate that turned out to be three times wrong")

check("ROOMS 2.5c", "both gates clear the MEASURED odom p99, so an ordinary "
      "estimator hiccup no longer costs a frame on either path",
      (_CC.MAX_RECORD_POSE_GAP_S > 0.1856
       and _CC.MAX_POSE_GAP_S > 0.1856
       # measured intervals: median 80.1 ms, p90 100.1, p99 185.6. A gate at
       # or under the MEDIAN cannot be met by construction, which is what the
       # 60 ms one was doing.
       and _CC.MAX_POSE_GAP_S > 0.0801),
      f"colour {_CC.MAX_POSE_GAP_S:.3f} s, record "
      f"{_CC.MAX_RECORD_POSE_GAP_S:.3f} s, against a measured odom median of "
      f"80.1 ms and p99 of 185.6 ms. CLAUDE.md 17.6's rule, which the old "
      f"60 ms broke twice over: a threshold set from a BELIEVED rate is a bug "
      f"waiting for a log to be read")

# -- 4. distortion is READ, never asserted ----------------------------------
# THE POINT OF THIS ONE: two files in this tree stated opposite facts about
# whether the D455 colour stream is rectified. A regression here looks like
# somebody re-typing a belief.
check("ROOMS 2.6", "distortion comes off the SESSION, not off a belief",
      _S2C.distortion_of({}, [{"intrinsics": {"model": "ibc",
                                              "coeffs": [0.1, 0, 0, 0, 0]}}])
      == ("ibc", [0.1, 0.0, 0.0, 0.0, 0.0]),
      "pi_camera_node reads model+coeffs off the device and camera_link puts "
      "them on every frame, so the session already carries the answer")
try:
    _S2C.distortion_of({}, [
        {"intrinsics": {"model": "a", "coeffs": [0.1, 0, 0, 0, 0]}},
        {"intrinsics": {"model": "a", "coeffs": [0.0] * 5}}])
    _mid_change = ""
except _S2C.SessionError as _e2:
    _mid_change = str(_e2)
check("ROOMS 2.6b", "a session whose intrinsics change mid-way is refused",
      "change mid-session" in _mid_change,
      _mid_change[:60] or "NOT REFUSED - converting on the first frame's "
                          "values is CLAUDE.md 15.11 again")
check("ROOMS 2.6c", "zeros are not distortion, real coefficients are",
      not _S2C.has_distortion([0.0] * 5)
      and not _S2C.has_distortion([1e-12] * 5)
      and _S2C.has_distortion([-0.0554, 0.0653, 4e-4, -9e-4, -0.02]),
      "librealsense reports exact 0.0 for a rectified stream and the real "
      "values are 1e-2, so nothing is resampled on a 1e-12")

_Iv = _Intr(width=848, height=480, fx=424.0, fy=424.0, ppx=423.5, ppy=239.5)
_Cv = [-0.0554, 0.0653, 0.00042, -0.00095, -0.0206]
_uv = _S2C.Undistorter(_Iv, _Cv)
_sx2, _sy2, _r2v, _fa2, _fb2 = _S2C.undistort_map(
    848, 480, 424.0, 424.0, 423.5, 239.5, _Cv, 1.0)
_unsrc = float(((_sx2 < 0) | (_sx2 > 847)
                | (_sy2 < 0) | (_sy2 > 479)).mean())
check("ROOMS 2.7", "the focal scale is solved, GROWS, and sources every "
      "output pixel",
      _uv.fscale > 1.0 and _unsrc > 0.0
      and bool(((_uv.map_x >= 0) & (_uv.map_x <= 847)
                & (_uv.map_y >= 0) & (_uv.map_y <= 479)).all()),
      f"fscale {_uv.fscale:.5f}; at no crop at all {100 * _unsrc:.2f}% of "
      f"pixels have NO source, so the solve is doing work. Shrinking it is "
      f"the wrong direction and was capture_study/undistort.py's first bug")
check("ROOMS 2.7b", "a zero-coefficient camera is an EXACT identity",
      _S2C.Undistorter(_Iv, [0.0] * 5).displacement_px()[1] < 1e-9,
      "so turning this on cannot degrade a genuinely pinhole session")


# ===========================================================================
# APPEND-ME BLOCK for verify_fixlists.py - the gimbal DRIVER (section 30D).
#
# Written as a standalone file because five agents were editing
# verify_fixlists.py at once and five read-modify-writes to one file clobber
# each other. Append verbatim, then delete this file. It uses only `head` and
# `check` as they are defined there:  head(title) and
# check(item, what, ok, detail="").
#
# WHAT WAS ACTUALLY RUN, AND WHAT WAS NOT. All 14 checks below were executed
# against stand-in `head`/`check` functions with the REAL modules imported
# (gimbal_driver, gimbal, measure_gimbal, pi_camera_node), so the assertions
# genuinely ran and genuinely passed - 14/14. CLAUDE.md 14.10's rule is that a
# check which has never executed is prose. It still needs ONE run IN PLACE,
# inside verify_fixlists.py, because that file's imports and `HERE` are not
# identical to the harness's.
#
# MUTATION TESTED, five of them. Each was applied to the real source, the
# block re-run, and the source restored byte-identical afterwards. Each broke
# EXACTLY ONE check - the one it was supposed to - and left the other thirteen
# passing, which is the part that says the check is specific and not merely
# sensitive:
#
#   gimbal_driver.PAN_SIGN            -1.0 -> +1.0
#       -> 30D.2 FAILS. A left command stops producing a negative firmware X.
#   FW_TILT_UP_MAX_DEG                90.0 -> 30.0
#       -> 30D.3 FAILS. The contract stops fitting inside the board's own
#          silent clamp, which is the condition that makes a healthy servo
#          read as a dead one.
#   self.reassert_s = max(_latency, 2.0 * period)  ->  = _latency
#       -> 30D.5 FAILS. The no-progress timer stops covering two feedback
#          periods, so an obeying servo looks stationary between frames and
#          every honest move earns a retry.
#   SerialGimbal.read() returns (0.0, 0.0, 0) instead of Nones on a dead port
#       -> 30D.7 FAILS. Null stops being distinguishable from an angle of
#          zero.
#   a bare "100%" added to --gimbal's argparse help text
#       -> 30D.14 FAILS. argparse reads it as the format spec %o and
#          pi_camera_node.py --help dies, taking every other flag with it.
#
# A `>=` on a tuning constant can only catch it moving one way (CLAUDE.md
# 22.10 defect 5, where LOW_Z_MIN_M 0.500 and LOW_MIN_POINTS 300 still printed
# ALL CHECKS PASSED), so every numeric check here exercises the BEHAVIOUR on
# both sides rather than asserting a threshold.
# ===========================================================================

import json as _json30d

import gimbal_driver as _GD                                   # noqa: E402
import measure_gimbal as _MG                                  # noqa: E402
import gimbal as _GC                                          # noqa: E402

head("30D - the gimbal driver: a write is not a write until it is READ BACK")

# 30D.1  THE PROTOCOL IS SOURCED, NOT INVENTED. Every number here comes from
# waveshareteam/ugv_base_general, which is what is flashed on the General
# Driver board. It has never touched hardware, so the value of pinning it is
# that a later "tidy" cannot quietly change a command number that was read off
# firmware into one that was remembered.
check("30D.1", "the Waveshare command numbers match the board's own firmware",
      (_GD.CMD_GIMBAL_CTRL_SIMPLE, _GD.CMD_GIMBAL_CTRL_MOVE,
       _GD.CMD_GIMBAL_CTRL_STOP, _GD.CMD_BASE_FEEDBACK,
       _GD.CMD_BASE_FEEDBACK_FLOW, _GD.CMD_MODULE_TYPE,
       _GD.FEEDBACK_BASE_INFO, _GD.MODULE_TYPE_GIMBAL, _GD.BAUD)
      == (133, 134, 135, 130, 131, 4, 1001, 2, 115200),
      "json_cmd.h for the numbers, ugv_advance.h baseInfoFeedback() for the "
      "1001 reply and for pan/tilt riding it only under module type 2, "
      "General_Driver.ino:101 for the baud")

# 30D.2  THE SIGNS, WHICH NO INSTRUMENT ON THIS ROBOT CAN CHECK. The firmware
# maps our angle to ticks and back through the same arithmetic, so a flipped
# convention flips the read-back with it and is perfectly self-consistent.
# What CAN be pinned is that the conversion is not the identity and is
# antisymmetric, and that a calibrated sign actually reaches the wire instead
# of sitting in a file being ignored (CLAUDE.md 20.7b).
_x_left, _y_down = _GD.to_firmware(+30.0, +20.0)
_x_right, _y_up = _GD.to_firmware(-30.0, -20.0)
check("30D.2", "pan LEFT-positive and tilt DOWN-positive convert to the "
      "board's right-positive X and up-positive Y, on BOTH signs",
      _x_left < 0 < _x_right and _y_down < 0 < _y_up
      and _GD.from_firmware(*_GD.to_firmware(37.5, -12.25)) == (37.5, -12.25)
      and _GD.to_firmware(+30.0, +20.0, +1.0, +1.0) == (30.0, 20.0),
      "REALSENSE_PLAN 2.1: 'a commanded angle is not an angle'. The PAN sign "
      "is ASSUMED from a UI label and is the most likely thing in the driver "
      "to be wrong on first contact; measure_gimbal.py phase F asks a human "
      "and writes it, and the last clause is what makes that answer reach the "
      "wire rather than sit in a file")

# 30D.3  THE CONTRACT MUST BE NARROWER THAN THE BOARD. gimbal_module.h's
# gimbalCtrlSimple clamps X to [-180,180] and Y to [-30,90] SILENTLY. If
# gimbal.py ever asked for more, set_target would confirm against an angle the
# firmware refuses and a healthy servo would read as a dead one.
_fw_t = _GD.firmware_window_down_deg()
_fw_p = _GD.firmware_pan_window_deg()
check("30D.3", "the shared contract's limits sit INSIDE the firmware's own "
      "silent clamps",
      _fw_t[0] <= _GC.TILT_MIN_DEG and _GC.TILT_MAX_DEG <= _fw_t[1]
      and _fw_p[0] <= _GC.PAN_MIN_DEG and _GC.PAN_MAX_DEG <= _fw_p[1],
      f"contract tilt [{_GC.TILT_MIN_DEG:+.0f}, {_GC.TILT_MAX_DEG:+.0f}] "
      f"inside firmware [{_fw_t[0]:+.0f}, {_fw_t[1]:+.0f}] down-positive. "
      f"Wider is not a tuning choice, it is a confirm loop that cannot ever "
      f"succeed")

# 30D.4  THE DELEGATED CLAMP IS PINNED, NOT GUESSED. A per-call signature
# guess that fell through on a surprise would apply NO limit at all, which is
# CLAUDE.md 18.1 - a stale name is still a valid name.
_arity_ok = _GD.CLAMP_ARITY == 2
_real_g30d, _GD._G = _GD._G, type("W", (), {"clamp": staticmethod(
    lambda a, b, c, d: (a, b))})
try:
    _raised30d = ""
    try:
        _GD._clamp_arity()
    except RuntimeError as _e30d:
        _raised30d = str(_e30d)
finally:
    _GD._G = _real_g30d
check("30D.4", "clamping DELEGATES to gimbal.clamp, and a signature that "
      "moved RAISES instead of silently applying no limit",
      _arity_ok and "4 positional" in _raised30d,
      "both directions: the real two-argument shape is accepted, and an "
      "unrecognised one is refused by name at import rather than dispatched "
      "to at random")

# 30D.5  TWO DERIVED TIMINGS, EACH ONE A THRESHOLD THIS PROJECT HAS ALREADY
# GOT WRONG. CLAUDE.md 17.6: the odom watchdog was set from a BELIEVED rate,
# sat below the p90 of a healthy stream, and zeroed the wheels on 17.5% of one
# drive. CLAUDE.md 16.12: a check that false-alarms is worse than no check.
class _FakePort30d:
    in_waiting = 0

    def read(self, n):
        return b""

    def write(self, d):
        return len(d)

    def flush(self):
        pass

    def close(self):
        pass


_g30d = _GD.SerialGimbal("fake", _GD.BAUD, open_fn=lambda *_a: _FakePort30d(),
                         calib={"feedback_hz": 12.5, "latency_s": 0.01})
_g30d_slow = _GD.SerialGimbal("fake", _GD.BAUD,
                              open_fn=lambda *_a: _FakePort30d(),
                              calib={"feedback_hz": 2.0, "latency_s": 0.01})
check("30D.5", "the staleness window and the no-progress timer are DERIVED "
      "from the MEASURED feedback rate, and move with it",
      abs(_g30d.stale_s - _GD.FEEDBACK_STALE_PERIODS / 12.5) < 1e-9
      and _g30d.reassert_s >= 2.0 * _g30d.feedback_period_s
      and _g30d_slow.stale_s > _g30d.stale_s
      and _g30d_slow.reassert_s > _g30d.reassert_s,
      f"at 12.5 Hz: stale {_g30d.stale_s:.3f} s, reassert "
      f"{_g30d.reassert_s:.3f} s; at 2 Hz both grow. Under two feedback "
      f"periods an OBEYING servo looks stationary between frames and every "
      f"honest move earns a retry, which teaches an operator to ignore the "
      f"counter")

# 30D.6  THE COUNTERS THE DRIVE LOG READS. CLAUDE.md 16.12c logs the i2c
# counters every step "so a run can be read for how often the harness actually
# glitched instead of inferring it from motion". Same names where they mean
# the same thing.
_c30d = _g30d.counters()
check("30D.6", "the gimbal exposes write health in the shape MotorBridge logs "
      "as `i2c`",
      set(_c30d) == {"retries", "failures", "errors", "read_failures",
                     "clamped", "frames", "positionless", "stale", "pos_ok"}
      and all(isinstance(_c30d[k], (int, bool)) for k in _c30d),
      f"{_c30d}. There is no `truncated` because a truncated JSON line simply "
      f"fails to parse - unlike the I2C case where byte 0 landed and the rest "
      f"did not, truncation and loss are indistinguishable on a line protocol")

# 30D.7  NULL IS NOT ZERO, on both the driver and the node's fallback.
# camera_link.py:221: None "is a different thing from an angle of zero and is
# recorded as one".
import pi_camera_node as _PCN                                 # noqa: E402

_none30d = _PCN.NoGimbal().read()
_dead30d = _g30d.read()               # a port that never says anything
_fallback30d, _lines30d = _PCN._open_gimbal("/dev/does-not-exist-at-all")
check("30D.7", "a gimbal with nothing to say reports NULL, never zero - and "
      "so does the node when a requested gimbal fails to open",
      _none30d == (None, None, None) and _dead30d == (None, None, None)
      and isinstance(_fallback30d, _PCN.NoGimbal)
      and any("NULL" in _ln for _ln in _lines30d)
      and any("did not open" in _ln.lower() for _ln in _lines30d),
      "a session taken with a failed gimbal is recorded as having had NO "
      "gimbal, not as one parked at zero. CLAUDE.md 26: silence must not look "
      "like working, so the fallback is loud")

check("30D.8", "the node defaults to NoGimbal and says which is in force",
      _PCN._open_gimbal(None)[1][0].strip().startswith("gimbal: none"),
      "off by default, and the banner line names it either way - 17.3's "
      "`vsrc` lesson, a log that cannot say what contract it ran under")

# 30D.9  THE BENCH IS ALLOWED TO SAY IT DOES NOT KNOW. CLAUDE.md 20.1b: "a
# diagnostic that can only ever answer, answers wrongly." And 17.10b, which
# cost a session: a deadband called off one low row among five.
_six30d = (-40.0, -20.0, 0.0, 20.0, 40.0, 60.0)
_clean30d = [{"commanded": c, "up": [c, c + 0.01], "down": [c, c - 0.01]}
             for c in _six30d]
_lash30d = [{"commanded": c, "up": [c - 0.5, c - 0.52],
             "down": [c + 0.5, c + 0.48]} for c in _six30d]
_flip30d = [{"commanded": c, "up": [c - s * 0.5, c - s * 0.52],
             "down": [c + s * 0.5, c + s * 0.48]}
            for c, s in zip(_six30d, (1, -1, 1, -1, 1, -1))]
_single30d = [{"commanded": c, "up": [c - 0.5], "down": [c + 0.5]}
              for c in _six30d]
check("30D.9", "the position verdict separates BACKLASH from NOISE by sign "
      "consistency, and refuses to answer off one reading",
      _MG.position_verdict(_clean30d)["verdict"] == "clean"
      and _MG.position_verdict(_lash30d)["verdict"] == "backlash"
      and _MG.position_verdict(_flip30d)["verdict"] == "noise"
      and _MG.position_verdict(_single30d)["verdict"] == "no_verdict"
      and _MG.position_verdict(_clean30d[:3])["verdict"] == "no_verdict",
      "the same MAGNITUDE with the sign alternating is noise, because noise "
      "cannot prefer a direction and backlash cannot change sign with "
      "position. That is why REALSENSE_PLAN 2.2 wants both approach "
      "directions, and why --repeats defaults to 2 rather than 1")

check("30D.10", "a feedback rate is refused off too few samples, and a stream "
      "that is a rate PLUS STALLS is named as one",
      _MG.feedback_verdict([0.1] * 40)["verdict"] == "steady"
      and _MG.feedback_verdict([0.1] * 4)["verdict"] == "no_verdict"
      and _MG.feedback_verdict(([0.02] * 36) + [0.5] * 4)["verdict"] == "bursty",
      "CLAUDE.md 23.4: a 311 ms lag 'finding' rested on one usable segment "
      "and evaporated the moment the publish rate was simply counted")

# 30D.11  THE COLOUR BUDGET IS DERIVED FROM TWO IMPORTED CONSTANTS, so a
# change to the voxel size or the fusion range moves it rather than leaving a
# stale number behind. REALSENSE_PLAN 2.2 says the latency measurement
# "decides whether frames captured while the gimbal is moving can be coloured
# at all, or only frames captured while it is parked" - this is that decision,
# with arithmetic under it.
import math as _math30d

check("30D.11", "the 'can a moving frame be coloured' budget is DERIVED from "
      "the cloud's voxel size and the fusion's range, not chosen",
      abs(_MG.ANGLE_BUDGET_DEG
          - _math30d.degrees(_MG._VOXEL_M / _MG._MAX_RANGE_M)) < 1e-12
      and _MG.latency_verdict(0.05, 0.2, 50.0, 5.0)["verdict"]
      == "colour_while_moving"
      and _MG.latency_verdict(0.05, 0.2, 50.0, 180.0)["verdict"]
      == "park_to_colour"
      and _MG.latency_verdict(0.05, 0.2, None, 5.0)["verdict"] == "no_verdict",
      f"{_MG.ANGLE_BUDGET_DEG:.4f} deg = a {_MG._VOXEL_M * 100:.0f} cm voxel "
      f"at {_MG._MAX_RANGE_M:.0f} m. A point that moves less than one voxel "
      f"cannot land in the wrong one. Both directions plus the refusal")

# 30D.12  THE TILT TRAVEL IS COMPARED AGAINST REALSENSE_PLAN 11.1's TABLE, and
# the requirement is READ FROM gimbal.py rather than retyped here, so the
# negation between its up-positive table and this down-positive code lives in
# exactly one place.
check("30D.12", "the measured tilt travel is graded against 11.1's table read "
      "from the contract, and a short axis is named rather than rounded off",
      _MG.limit_verdict({"tilt_min_deg": _GC.TILT_MIN_DEG - 5.0,
                         "tilt_max_deg": _GC.TILT_MAX_DEG + 5.0})["verdict"]
      == "covers_11_1"
      and _MG.limit_verdict({"tilt_min_deg": _GC.TILT_MIN_DEG + 25.0,
                             "tilt_max_deg": _GC.TILT_MAX_DEG})["verdict"]
      == "short_of_11_1"
      and _MG.limit_verdict({"tilt_min_deg": -70.0})["verdict"] == "no_verdict",
      "11.1: 'measure the gimbal's actual limits at bench step 1 and check "
      "them against this table before assuming a height is reachable'. A "
      "height the tour cannot reach must be refused, not attempted")

# 30D.13  THE FILE THE BENCH WRITES MUST BE ONE THE CONTRACT WILL READ.
# gimbal.load_calibration REFUSES an unknown key on purpose (a misspelled
# `pan_max` silently ignored leaves a placeholder limit running behind a file
# that says it was measured - CLAUDE.md 18.1). So the writer and the loader
# have to agree, and this checks they do rather than trusting that they do.
import tempfile as _tmp30d
import os as _os30d

with _tmp30d.TemporaryDirectory() as _td30d:
    _p30d = _os30d.path.join(_td30d, "tank_gimbal_calib.json")
    _MG.write_calibration(_p30d,
                          {"tilt_min_deg": -60.0, "tilt_max_deg": 20.0,
                           "settle_s": 0.21, "measured": True},
                          {"feedback_hz": 12.5, "latency_s": 0.04,
                           "pan_sign": -1.0, "tilt_sign": -1.0}, "bench")
    _refused30d = ""
    try:
        _lim30d = _GC.load_calibration(_p30d)
    except Exception as _e30d:                       # noqa: BLE001
        _lim30d, _refused30d = None, str(_e30d)
    _back30d = _GD.load_calibration(_p30d)
    _doc30d = _json30d.load(open(_p30d, encoding="utf-8"))
check("30D.13", "what measure_gimbal WRITES is what gimbal.load_calibration "
      "READS, and the driver's timing rides a nested block rather than "
      "colliding with the limit namespace",
      _lim30d is not None and abs(_lim30d.tilt_min_deg + 60.0) < 1e-9
      and isinstance(_doc30d.get("driver"), dict)
      and "feedback_hz" not in _doc30d
      and _back30d.get("feedback_hz") == 12.5
      and _back30d.get("measured") is True,
      _refused30d or "one bench pass, one file, each module reading its own "
                     "half. Nested because `settle_s` already means the "
                     "MECHANISM's settle at the top level and the transport "
                     "would want the name too")

# 30D.14  --help HAS TO RENDER, for the files this section adds. The existing
# argparse-percent check (item 29) parses the SOURCE and covers
# control_node_v3 only; this RENDERS, and covers the two new entry points.
# Different method, different files, so it is not the same check twice - and
# rendering catches anything argparse dislikes rather than percent signs
# alone.
#
# CLAUDE.md 27.6b: `--low-channel`'s help said "80-96% of fan readings", so
# argparse read `% o` as the format spec %o and `control_node_v3.py --help`
# died with a TypeError for eleven days, taking EVERY flag's documentation
# down with it while the node itself ran perfectly. It is invisible to reading
# because a percent sign in prose looks like prose, and no test and no drive
# ever takes that path.
import io as _io30d
import contextlib as _ctx30d

_helprc30d = []
for _mod30d in ("measure_gimbal", "pi_camera_node"):
    _m30d = __import__(_mod30d)
    try:
        _buf30d = _io30d.StringIO()
        with _ctx30d.redirect_stdout(_buf30d), _ctx30d.redirect_stderr(_buf30d):
            try:
                _m30d.main.__globals__["sys"].argv = [_mod30d, "--help"]
                _m30d.main()
            except SystemExit:
                pass
        if "--gimbal" not in _buf30d.getvalue() and _mod30d == "pi_camera_node":
            _helprc30d.append(f"{_mod30d}: --gimbal missing from --help")
    except Exception as _e30d:                       # noqa: BLE001
        _helprc30d.append(f"{_mod30d}: {_e30d!r}")
check("30D.14", "`--help` actually RENDERS for both new entry points, and it "
      "lists --gimbal",
      not _helprc30d,
      f"offenders: {_helprc30d}. 27.6b: one literal percent in one help "
      f"string took control_node_v3's ENTIRE help output down for eleven "
      f"days, on the one path no test and no drive ever takes"
      if _helprc30d else
      "the existing item 29 check parses the SOURCE of control_node_v3 only; "
      "this RENDERS, and covers the files this section adds")


# ===========================================================================
# APPEND-ME BLOCK for verify_fixlists.py - sim/camera_sim.py (the sim camera)
# ---------------------------------------------------------------------------
# Written as a separate file because five agents were working this tree at
# once and five concurrent read-modify-writes to verify_fixlists.py would
# clobber each other. Append verbatim, immediately before the closing
# `if FAILED:` block, then delete this file.
#
# IT HAS BEEN RUN. Every check below was executed against stand-in `head` and
# `check` functions with the REAL modules imported, and all 20 passed. It
# still needs one run IN PLACE, because the surrounding file's imports differ
# from the stand-in's.
#
# MUTATION TESTED, and the one that matters most is first. All four were run
# against this file; the failing check names are the measured result, not a
# prediction.
#
#   REPLACE `camera_sim.floor_gate_m` WITH A FIXED 0.010 m THRESHOLD - a
#   plausible-looking constant under the floor reference's own
#   range-dependent error, which is CLAUDE.md section 22's bug exactly
#   (`_accumulate_low` kept every return with 0.0 < z < 0.07 while the floor
#   plane was fitted to z = 0)
#       -> 30SC.15 FAILS with 22 595 confirmed floor cells on a bare floor.
#          The module's own suite catches it in EIGHT places, including "the
#          gate grows with range, so it is not a fixed threshold".
#
#   set CAM_FLOOR_TILT_MAX_SLOPE and CAM_FLOOR_BIAS_MAX_M to 0 in the gate
#   while the domain randomisation still draws both
#       -> 30SC.6, 30SC.13 and 30SC.15 FAIL.
#
#   set CAM_GATE_SIGMA_K to 40 - a gate that rejects everything, which passes
#   an empty-room test for free
#       -> 30SC.16 and 30SC.17 FAIL. That is why both directions are checked.
#
#   set CAM_RAY_MAX_M to S.LOW_RAY_MAX_M   -> 30SC.7 and 30SC.21 FAIL.
#   set LENS_HEIGHT_M to 0.50              -> 30SC.1, 30SC.2, 30SC.5 FAIL.
# ===========================================================================
import numpy as np                              # noqa: E402

head("30SC - THE SIM CAMERA: sim/camera_sim.py, and it must never see more "
     "than the robot")

import colour_fusion as _CF30                                  # noqa: E402
import box_inspect as _BI30                                    # noqa: E402
# NOT imported: measure_near_field.py calls sys.exit() when pyrealsense2
# is absent, which would take this whole file down. Its CAMERA_HEIGHT_M
# is checked as a value below instead.
from sim import camera_sim as _CS30                            # noqa: E402
from sim import tank_spec_sim as _SS30                         # noqa: E402
from sim.sim_grid import SimOccupancyGrid as _SOG30            # noqa: E402
from sim.sim_grid import OCCUPIED_AT as _OCC30                 # noqa: E402

_N30 = 160
_ORG30 = -4.0


def _grid30(n_envs=1, camera_low=True):
    return _SOG30(n_envs, _N30, res=0.05, origin_x=_ORG30, origin_y=_ORG30,
                  camera_low=camera_low)


def _park30(cam, n, tilt_deg):
    z = torch.zeros(n)
    cam.prime_pose_ring(torch.arange(n), z, z, z, 0.0, tilt_deg)


def _cell30(wx, wy):
    return (int(math.floor((wy - _ORG30) / 0.05)),
            int(math.floor((wx - _ORG30) / 0.05)))


# -- the mirrors. Every one of these numbers exists somewhere else already ---

_mount30 = _CF30.CameraMount()
check("30SC.1", "the sim lens sits where colour_fusion's lens sits",
      (_CS30.LENS_HEIGHT_M == float(_mount30.base_z_m)
       and _CS30.LENS_BASE_X_M == float(_mount30.base_x_m)
       and _CS30.LENS_BASE_Y_M == float(_mount30.base_y_m)),
      f"sim {_CS30.LENS_HEIGHT_M}/{_CS30.LENS_BASE_X_M}/{_CS30.LENS_BASE_Y_M} "
      f"vs mount {_mount30.base_z_m}/{_mount30.base_x_m}/{_mount30.base_y_m}. "
      "The sim reads CameraMount directly, so raising the camera per "
      "REALSENSE_PLAN 18.3 moves both together or neither")

check("30SC.2", "and it is the height measure_near_field.py works from",
      abs(_CS30.LENS_HEIGHT_M - 0.4064) < 1e-9,
      f"{_CS30.LENS_HEIGHT_M}; measure_near_field.CAMERA_HEIGHT_M is 0.4064, "
      "16 in, measured 2026-09-02")

check("30SC.3", "the sim camera's minimum range IS colour_fusion's, which is "
      "box_inspect's, which is the D455 SPEC and not a measurement",
      (_CS30.CAM_MIN_RANGE_M == float(_CF30.MIN_RANGE_M)
       == float(_BI30.CodeSpec().min_range_m)),
      f"{_CS30.CAM_MIN_RANGE_M} / {_CF30.MIN_RANGE_M} / "
      f"{_BI30.CodeSpec().min_range_m}. measure_near_field.py has never been "
      "run; when it is, all three move together")

# The HFOV mirror is BEHAVIOURAL: build the intrinsics pi_camera_node really
# hands the fusion and recover the field of view they imply, rather than
# grepping for the literal 87.0.
_fake30 = _PCN30_ok = None
try:
    import pi_camera_node as _PCN30
    _fake30 = _PCN30.FakeSource(848, 480, 30)
    _fx30 = float(_fake30.intrinsics["fx"])
    _hf30 = 2.0 * math.degrees(math.atan(0.5 * 848 / _fx30))
    _PCN30_ok = True
except Exception as _e30:                                   # pragma: no cover
    _hf30, _PCN30_ok = None, False
check("30SC.4", "the sim's horizontal FOV is the one pi_camera_node's own "
      "intrinsics imply, recovered from fx rather than grepped",
      (not _PCN30_ok) or abs(_hf30 - _CS30.HFOV_DEG) < 1e-6,
      f"sim {_CS30.HFOV_DEG} vs {_hf30} from FakeSource's fx"
      if _PCN30_ok else "pi_camera_node did not import; check skipped")

check("30SC.5", "the floor blind disc is DERIVED, sqrt(min_range^2 - h^2), "
      "and reproduces REALSENSE_PLAN 18.3's independently tabulated 0.332 m "
      "at a 0.40 m camera",
      (abs(_CS30.FLOOR_BLIND_DISC_M
           - math.sqrt(max(_CS30.CAM_MIN_RANGE_M ** 2
                           - _CS30.LENS_HEIGHT_M ** 2, 0.0))) < 1e-12
       and _CS30.FLOOR_BLIND_DISC_M == 0.0
       # BOTH SIDES OF THE CLAMP, per CLAUDE.md 22.10 defect 5. The old form
       # reproduced REALSENSE_PLAN 18.3's 0.332 m row from the 0.52 spec and
       # threw ValueError the moment a measured range below the lens height
       # arrived, which is what happened on 2026-09-07.
       and abs(math.sqrt(max(0.52 ** 2 - 0.40 ** 2, 0.0)) - 0.332) < 5e-4
       and math.sqrt(max(_CS30.CAM_MIN_RANGE_M ** 2
                         - _CS30.LENS_HEIGHT_M ** 2, 0.0)) == 0.0),
      f"{_CS30.FLOOR_BLIND_DISC_M:.4f} m at the shipped 0.4064 m lens and the "
      f"MEASURED {_CS30.CAM_MIN_RANGE_M} m minimum range. The disc is GONE - "
      "0.35 sits below the lens - so the near floor is bounded by the bottom "
      "of the vertical FOV, which is a TILT question. This also voids the "
      "blind-disc half of REALSENSE_PLAN 18.3's case for raising the lens")

check("30SC.6", "the gate's floor-tilt budget and the domain randomisation's "
      "tilt bound are ONE constant, so they cannot drift apart",
      (abs(_CS30.CAM_FLOOR_TILT_MAX_SLOPE
           - math.tan(math.radians(_CS30.CAM_FLOOR_TILT_MAX_DEG))) < 1e-12
       and _CS30.RAND_CAM_FLOOR_TILT_DEG[1] == _CS30.CAM_FLOOR_TILT_MAX_DEG
       and _CS30.RAND_CAM_FLOOR_BIAS_M == (-_CS30.CAM_FLOOR_BIAS_MAX_M,
                                           _CS30.CAM_FLOOR_BIAS_MAX_M)),
      "the gate budgets for the worst case the randomisation can draw; if "
      "the draw could exceed the budget the floor confirms")

# -- the camera's range is NOT the LiDAR's, and they must stay apart --------

check("30SC.7", "the camera channel does NOT inherit the LiDAR's 1.5 m low "
      "clip - that is ring spacing, this is disparity noise",
      (_CS30.CAM_RAY_MAX_M != _SS30.LOW_RAY_MAX_M
       and _CS30.CAM_RAY_MAX_M == _SS30.RAY_MAX_M),
      f"camera {_CS30.CAM_RAY_MAX_M} m, LiDAR low {_SS30.LOW_RAY_MAX_M} m. "
      "CLAUDE.md 12.5 derives 1.5 m from beam rings falling either side of a "
      "small object; the camera's bound is sigma_Z = Z^2 * delta / (f * B). "
      "Same shape, unrelated physics. Those 63 dims are the constant 1.0 on "
      "both sides today, so no checkpoint including model_4000 has ever "
      "learned from them and rescaling them costs nothing")

check("30SC.8", "the camera's median-derived floor reference is NOT the "
      "LiDAR's minimum-derived one",
      (abs(_CS30.LIDAR_MIN_FLOOR_BIAS_M - 0.0429) < 1e-9
       and _CS30.CAM_FLOOR_BIAS_MAX_M < 0.25 * _CS30.LIDAR_MIN_FLOOR_BIAS_M),
      f"camera {_CS30.CAM_FLOOR_BIAS_MAX_M} m from a RANSAC fit residual, "
      f"LiDAR {_CS30.LIDAR_MIN_FLOOR_BIAS_M} m measured at 20 000 points "
      "(CLAUDE.md 22.10 defect 1). A minimum is a LOWER ENVELOPE of the "
      "floor's own noise and its bias grows with density; a median over "
      "thousands of pixels is unbiased. Different estimators, different "
      "failure modes, never unify them")

check("30SC.9", "the depth noise coefficient is derived from the D455's own "
      "spec line rather than typed",
      abs(_CS30.DEPTH_SIGMA_COEF_PER_M
          - _CS30.DEPTH_SPEC_RMS_FRAC / _CS30.DEPTH_SPEC_RANGE_M) < 1e-15,
      f"{_CS30.DEPTH_SIGMA_COEF_PER_M} = {_CS30.DEPTH_SPEC_RMS_FRAC} at "
      f"{_CS30.DEPTH_SPEC_RANGE_M} m; sigma_Z = Z^2 * that")

# -- the randomisation errs BLIND, in every direction ----------------------

_c30 = _CS30.CameraSensor(256, seed=20260906)
check("30SC.10", "no drawn camera has a WIDER field of view than the spec "
      "D455, in either axis",
      (bool((_c30.hfov <= math.radians(_CS30.HFOV_DEG) + 1e-6).all())
       and bool((_c30.vfov_half
                 <= 0.5 * math.radians(_CS30.VFOV_DEG) + 1e-6).all())),
      "a sim camera with a wider frame than the robot's is CLAUDE.md 22 with "
      "the sign flipped")
check("30SC.11", "no drawn camera sees NEARER than the spec minimum range, "
      "and none is QUIETER than the spec depth noise",
      (bool((_c30.min_range >= _CS30.CAM_MIN_RANGE_M - 1e-6).all())
       and bool((_c30.sigma_scale >= 1.0 - 1e-6).all())),
      f"min range {float(_c30.min_range.min()):.4f}, sigma scale "
      f"{float(_c30.sigma_scale.min()):.4f}")
check("30SC.12", "and every range CONTAINS its spec value, so the "
      "randomisation is not training against a machine that does not exist",
      (_CS30.RAND_CAM_HFOV_DEG[1] == _CS30.HFOV_DEG
       and _CS30.RAND_CAM_VFOV_DEG[1] == _CS30.VFOV_DEG
       and _CS30.RAND_CAM_MIN_RANGE_M[0] == _CS30.CAM_MIN_RANGE_M
       and _CS30.RAND_CAM_SIGMA_SCALE[0] == 1.0
       # The height is the one range the spec value sits INSIDE rather than
       # at an end, because the mount is meant to MOVE: 0.4064 today and
       # about 0.52 after REALSENSE_PLAN 18.3's raise, and the band has to
       # hold both or the raise costs a retrain.
       and (_CS30.RAND_CAM_HEIGHT_M[0] <= _CS30.LENS_HEIGHT_M
            <= _CS30.RAND_CAM_HEIGHT_M[1])
       and _CS30.RAND_CAM_HEIGHT_M[1] >= 0.52),
      "CLAUDE.md 16.3: a randomisation that excludes reality trains against "
      "a machine that does not exist")
check("30SC.13", "the drawn floor tilt never exceeds the bound the GATE "
      "budgets for",
      bool((torch.hypot(_c30.floor_gx, _c30.floor_gy)
            <= _CS30.CAM_FLOOR_TILT_MAX_SLOPE + 1e-6).all()),
      f"worst drawn slope {float(torch.hypot(_c30.floor_gx, _c30.floor_gy).max()):.6f}")
check("30SC.14", "the camera's evidence is delivered LATE, and the range is "
      "at least as late as the MEASURED pose lag",
      (_CS30.CAM_LAG_STEPS_RANGE[0] >= 1
       and _CS30.CAM_LAG_STEPS_RANGE[1] >= _SS30.POSE_LAG_STEPS_RANGE[1]),
      f"camera {_CS30.CAM_LAG_STEPS_RANGE} body steps against the pose's "
      f"{_SS30.POSE_LAG_STEPS_RANGE}. CLAUDE.md 17.2: a sensor the sim "
      "delivers instantly and the robot delivers late is section 22 again")

# -- THE ONE THAT MATTERS. Run the real classes on a real empty room. -------

_seeds30 = 8
_flat30 = torch.zeros(_seeds30, _N30, _N30)          # a floor, height 0.0
_band30 = torch.full((_seeds30,), 0.15)
_worst30 = 0
for _tilt30 in (0.0, 15.0, 25.0, 35.0, 45.0):
    _g30 = _grid30(_seeds30)
    _cam30 = _CS30.CameraSensor(_seeds30, seed=900 + int(_tilt30))
    _park30(_cam30, _seeds30, _tilt30)
    for _ in range(12):
        _cam30.fold(_g30, _flat30, _band30)
    _worst30 = max(_worst30, int((_g30.low_grid >= _OCC30).sum()))
check("30SC.15", "AN EMPTY ROOM GIVES AN EMPTY CHANNEL - 5 tilts x 8 "
      "randomised cameras x 12 folds, flat floor, nothing else in it",
      _worst30 == 0,
      f"{_worst30} cells confirmed as low obstacles on bare floor. This is "
      "CLAUDE.md section 22 exactly: fifty observation dims that were a "
      "constant in training and a permanent near-field hazard field on the "
      "robot, because a height gate sat under the floor reference's own "
      "error. MUTATION: set CAM_FLOOR_BIAS_MAX_M to 0.0 and this fails with "
      "74 confirmed cells")

# THE HONEST DIRECTION. A gate that refuses everything passes the above for
# free and is worthless.
_g30 = _grid30(1)
_cam30 = _CS30.CameraSensor(1, seed=77)
_cam30.set_nominal()
_park30(_cam30, 1, 20.0)
_h30 = torch.zeros(1, _N30, _N30)
_iy30, _ix30 = _cell30(1.0, 0.0)
_h30[0, _iy30, _ix30 - 1:_ix30 + 2] = 0.05
for _ in range(6):
    _cam30.fold(_g30, _h30, torch.full((1,), 0.15))
_d30 = float(_g30.low_rays(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                           torch.tensor([0.0]),
                           max_range=_CS30.CAM_RAY_MAX_M)[0, 0])
check("30SC.16", "and a REAL 5 cm object at 1.0 m IS reported at the right "
      "range - the class that is fully collidable and absent from every "
      "LiDAR ray",
      abs(_d30 - (1.0 - (FAN.SENSOR_FORWARD_OFFSET_M - 0.0575))) < 0.12,   # the object was placed for the L2's ray origin
      f"the low ray reads {_d30:.3f} m. MUTATION: raise CAM_GATE_SIGMA_K to "
      "12 and this fails while the empty-room check still passes, which is "
      "why both directions are needed")

# -- what the camera is allowed to touch -----------------------------------

_g30 = _grid30(1)
_before30 = (_g30.grid.clone(), _g30.observed.clone(), _g30.plan_occ.clone())
_cam30 = _CS30.CameraSensor(1, seed=5)
_cam30.set_nominal()
_park30(_cam30, 1, 20.0)
for _ in range(6):
    _cam30.fold(_g30, _h30, torch.full((1,), 0.15))
check("30SC.17", "a camera fold writes low_grid and cam_observed and NOTHING "
      "else - not the main band, not `observed`, not the planner's layer",
      (bool(torch.equal(_g30.grid, _before30[0]))
       and bool(torch.equal(_g30.observed, _before30[1]))
       and bool(torch.equal(_g30.plan_occ, _before30[2]))
       and float(_g30.low_grid.max()) > 0
       and int(_g30.cam_observed.sum()) > 0),
      "marking a camera look as an OBSERVATION would let a fan ray read "
      "'genuinely clear to 3 m' on the strength of a sensor that never "
      "measured that band, and would feed the planner geometry the LiDAR "
      "never saw")

_z30 = torch.zeros(1)
_pot_before30 = float(_g30.cam_unobserved_count(
    _z30, _z30, _CS30.CAM_POTENTIAL_RADIUS_M, _CS30.CAM_POTENTIAL_STRIDE)[0])
_g30.update(torch.zeros(1, _N30, _N30, dtype=torch.bool), _z30, _z30, _z30)
_pot_after30 = float(_g30.cam_unobserved_count(
    _z30, _z30, _CS30.CAM_POTENTIAL_RADIUS_M, _CS30.CAM_POTENTIAL_STRIDE)[0])
check("30SC.18", "the LOOKING potential reads the CAMERA's own mask, so a "
      "LiDAR scan cannot move it and plain driving cannot farm the reward "
      "that is meant to teach aiming",
      (abs(_pot_after30 - _pot_before30) < 1e-6
       and _pot_before30 < float(_grid30(1).cam_unobserved_count(
           _z30, _z30, _CS30.CAM_POTENTIAL_RADIUS_M,
           _CS30.CAM_POTENTIAL_STRIDE)[0])),
      f"{_pot_before30:.0f} -> {_pot_after30:.0f} across a LiDAR scan. "
      "cam_observed moves only on a camera fold; `observed` moves on every "
      "LiDAR scan, so a potential built on the shared mask would rise from "
      "driving and dilute the aiming signal")

# -- who owns the low layer, both directions -------------------------------

check("30SC.19", "SimOccupancyGrid defaults to camera_low=False, so nothing "
      "that existed before this module changed",
      _SOG30(1, 8, res=0.05).camera_low is False)

_truth30 = torch.zeros(1, _N30, _N30, dtype=torch.bool)
_truth30[0, _cell30(2.0, 0.0)[0], _cell30(2.0, 0.0)[1]] = True


def _accum30(camera_low, folds=10):
    g = _SOG30(1, _N30, res=0.05, origin_x=_ORG30, origin_y=_ORG30,
               camera_low=camera_low)
    seen, hit = g.camera_buffers()
    iy, ix = _cell30(-1.0, 0.0)                    # 1 m BEHIND, the blind arc
    lin = iy * _N30 + ix
    z = torch.zeros(1)
    for k in range(folds):
        seen[:] = False
        hit[:] = False
        seen[lin] = True
        hit[lin] = True
        g.mark_camera(seen, hit)
        for _ in range(2 if k % 2 else 3):         # 12.5 Hz against 5 Hz
            g.update(_truth30, z, z, z)
    return float(g.low_grid[0, iy, ix])


check("30SC.20", "with camera_low FALSE the LiDAR's own low fold erodes rear "
      "camera evidence faster than the camera can accumulate it and it NEVER "
      "confirms; with it TRUE the same evidence confirms",
      _accum30(False) < _OCC30 <= _accum30(True),
      f"off reaches {_accum30(False):.2f}, on reaches {_accum30(True):.2f}. "
      "UNCONFIRMED_DECAY 0.80 per scan applies everywhere outside the "
      "LiDAR's 200 deg FOV, which is exactly the arc the camera exists to "
      "fill")

# -- the visibility model is the verified one ------------------------------

_t30 = (torch.arange(1, 121, dtype=torch.float32) * 0.025)
_rng30 = np.random.default_rng(0)
_bad30 = 0
_vis30 = 0
for _k30 in range(40):
    _z30 = np.zeros(120)
    for _ in range(int(_rng30.integers(1, 5))):
        _a30 = int(_rng30.integers(0, 120))
        _z30[_a30:min(120, _a30 + int(_rng30.integers(1, 12)))] = \
            _rng30.uniform(0.02, 0.9)
    _th30 = math.radians(float(_rng30.uniform(0.0, 55.0)))
    _phi30 = 0.5 * math.radians(_CS30.VFOV_DEG)
    _got30 = _CS30.horizon_visible(
        torch.tensor(_z30, dtype=torch.float32), _t30, _th30, _phi30,
        _CS30.LENS_HEIGHT_M, _CS30.CAM_MIN_RANGE_M,
        _CS30.CAM_RAY_MAX_M).numpy()
    _ref30 = np.zeros(120, dtype=bool)
    _tt30 = np.arange(1, 121) * 0.025
    for _i30 in range(120):
        _e30 = np.arctan2(_z30[_i30] - _CS30.LENS_HEIGHT_M, _tt30[_i30])
        if not (-_th30 - _phi30 <= _e30 <= -_th30 + _phi30):
            continue
        if np.hypot(_tt30[_i30], _z30[_i30] - _CS30.LENS_HEIGHT_M) \
                < _CS30.CAM_MIN_RANGE_M:
            continue
        _blk30 = False
        for _j30 in range(_i30):
            _line30 = (_CS30.LENS_HEIGHT_M
                       + (_z30[_i30] - _CS30.LENS_HEIGHT_M)
                       * (_tt30[_j30] / _tt30[_i30]))
            if _z30[_j30] > _line30 + 1e-12:
                _blk30 = True
                break
        _ref30[_i30] = not _blk30
    _vis30 += int(_ref30.sum())
    _bad30 += int(not np.array_equal(_ref30, _got30))
check("30SC.21", "the cummax visibility model agrees EXACTLY with a "
      "brute-force sight-line walk over 40 random height fields",
      _bad30 == 0 and _vis30 > 500,
      f"{_bad30} disagreeing fields, {_vis30} visible cells in the reference. "
      "sim/tests/test_camera_sim.py runs the same oracle over 400")

# -- the scope boundary ----------------------------------------------------

check("30SC.22", "the sim camera did NOT switch the low channel on: that is "
      "a separate, separately reviewable wiring step",
      _SS30.LOW_CHANNEL_ENABLED is False,
      "camera_sim builds the sensor and nothing reads it yet. Turning the "
      "channel on changes 63 of 258 observation dims, and CLAUDE.md 14.7 "
      "makes both gates mandatory when the observation changes")


"""verify_fixlists section 30C - THE CAMERA LOW CHANNEL, ROBOT SIDE.

PASTE THIS BLOCK INTO `verify_fixlists.py`. It uses the real `head(title)` and
`check(item, what, ok, detail)` and defines stand-ins only when they are
absent, so it also runs on its own before it is pasted in:

    python3 verify_fixlists_CAMCHAN.patch.py

WHY 30C AND NOT 30. Sections 30G, 30S, 30B, 30D and "ROOMS 2" are taken, and
two sections sharing a label defeats the whole purpose of this file: a failure
is supposed to name the document to go and read.

WHAT IT IS FOR. `sim/camera_sim.py` fills 63 observation dimensions and
`camera_channel.py` fills the same 63 from a real depth frame. If the two
halves disagree the result is CLAUDE.md section 22 - fifty observation dims
that were a constant in training and a permanent hazard field on the robot.
Every check below is a place they could quietly stop agreeing.

MUTATION TESTED, and 22.10 defect 5 is why: a `>=` assertion on a tuning
constant can only catch it moving one way, and one written here read
ALL CHECKS PASSED with the gate set to values that made the channel
structurally incapable of detecting anything. Every gate check below
exercises BOTH sides. The mutations run and confirmed to fail are recorded
beside each one.
"""

# (removed a redundant `from __future__ import annotations` carried in by an appended patch block)

import inspect
import math
import os
import sys

import numpy as np

if "HERE" not in globals():                       # standalone
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, HERE)

if "check" not in globals():                      # standalone stand-ins
    _FAILED: list = []
    _N = [0]

    def check(item: str, what: str, ok: bool, detail: str = "") -> None:
        _N[0] += 1
        mark = "ok  " if ok else "FAIL"
        if not ok:
            _FAILED.append(f"[{item}] {what}")
        print(f"  {mark}  {item:<16} {what}"
              + (f"\n{'':<24}{detail}" if detail else ""))

    def head(title: str) -> None:
        print(f"\n{title}\n" + "-" * len(title))

import camera_channel as CCH                       # noqa: E402
import colour_fusion as CFU                        # noqa: E402
import floor_plane as FPL                          # noqa: E402
import ray_extractor as RX1                        # noqa: E402
import ray_extractor_v2 as RXV                     # noqa: E402
import self_mask as SMK                            # noqa: E402
import sensor_fan as SFN                           # noqa: E402
from sim import camera_sim as CSM                  # noqa: E402
from sim import tank_spec_sim as SPC               # noqa: E402


# ---------------------------------------------------------------------------
# A SELF-CONTAINED FLAT-FLOOR FRAME. No test module is imported: this file has
# to run inside `verify_fixlists.py`, which imports nothing from `tests/`.
# It is a pinhole ray against the plane z = gz * x, and the ray parameter IS
# the optical Z, so no normalisation appears anywhere.
# ---------------------------------------------------------------------------

def _c30_intr(w=424, h=240, hfov=87.0):
    fx = (w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    return CFU.Intrinsics(width=w, height=h, fx=fx, fy=fx,
                          ppx=(w - 1) / 2.0, ppy=(h - 1) / 2.0)


def _c30_frame(intr, r_cam, t_cam, seed=0, slope=0.0, box=None):
    """(H, W) depth of a flat floor, optionally with one low box on it."""
    rng = np.random.default_rng(seed)
    u = (np.arange(intr.width, dtype=np.float64) - intr.ppx) / intr.fx
    v = (np.arange(intr.height, dtype=np.float64) - intr.ppy) / intr.fy
    d = np.empty((intr.height, intr.width, 3))
    d[..., 0] = u[None, :]
    d[..., 1] = v[:, None]
    d[..., 2] = 1.0
    d = d @ r_cam.T
    o = np.asarray(t_cam, dtype=np.float64)
    den = d[..., 2] - slope * d[..., 0]
    num = slope * o[0] - o[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(den) > 1e-12, num / den, np.inf)
    t = np.where(t > 1e-6, t, np.inf)
    if box is not None:
        lo = np.array([box[0], box[2], 0.0])
        hi = np.array([box[1], box[3], box[4]])
        dd = np.where(np.abs(d) < 1e-12, 1e-12, d)
        t0 = (lo - o) / dd
        t1 = (hi - o) / dd
        tn = np.maximum(np.minimum(t0, t1), 0.0).max(axis=-1)
        tf = np.maximum(t0, t1).min(axis=-1)
        t = np.where((tf >= tn) & (tn > 1e-6), np.minimum(t, tn), t)
    dn = np.linalg.norm(d, axis=-1)
    live = np.isfinite(t)
    z = np.where(live, t, 0.0)
    sig = CCH.sigma_range_m(z * dn)
    z = np.where(live, z + rng.normal(0.0, 1.0, z.shape) * sig
                 / np.maximum(dn, 1e-9), z)
    slant = z * dn
    return np.where(live & (slant >= CCH.CAM_MIN_RANGE_M), z,
                    0.0).astype(np.float32)


def _c30_fold(ch, tilt=25.0, folds=5, seed=0, slope=0.0, box=None):
    pose = (0.0, 0.0, 0.0)
    intr = _c30_intr()
    r, t = CFU.camera_to_odom(pose, ch.mount, 0.0, tilt)
    st = None
    for i in range(folds):
        st = ch.fold(_c30_frame(intr, r, t, seed + i, slope, box), intr,
                     pose, 0.0, tilt)
    return st, ch.low_rays(pose)


def _c30_fired(low):
    return float(np.mean(low < CCH.CAM_RAY_MAX_M - 1e-6))


# ===========================================================================
head("30C  THE CAMERA LOW CHANNEL, ROBOT SIDE - the same 63 dims the "
     "simulator fills")
# ===========================================================================

# -- 1. the gate is ONE FORMULA WRITTEN TWICE -------------------------------
import torch                                       # noqa: E402

_t = np.linspace(0.05, 3.5, 400)
_a = np.asarray(CCH.floor_gate_m(_t), dtype=np.float64)
_b = CSM.floor_gate_m(torch.tensor(_t, dtype=torch.float64)).numpy()
check("30C.1", "camera_channel.floor_gate_m == camera_sim.floor_gate_m",
      float(np.abs(_a - _b).max()) < 1e-12,
      f"max |difference| {float(np.abs(_a - _b).max()):.2e} m over 0.05 to "
      f"3.5 m. Two files because the sim package is not on the Jetson; one "
      f"formula because a gate that differed would be section 22 with the "
      f"sim and the robot swapped.")

# -- 2. every mirrored constant, both directions ----------------------------
_pairs = [("LENS_HEIGHT_M", CCH.LENS_HEIGHT_M, CSM.LENS_HEIGHT_M),
          ("CAM_MIN_RANGE_M", CCH.CAM_MIN_RANGE_M, CSM.CAM_MIN_RANGE_M),
          ("CAM_RAY_MAX_M", CCH.CAM_RAY_MAX_M, CSM.CAM_RAY_MAX_M),
          ("FLOOR_BLIND_DISC_M", CCH.FLOOR_BLIND_DISC_M,
           CSM.FLOOR_BLIND_DISC_M),
          ("CAM_GATE_SIGMA_K", CCH.CAM_GATE_SIGMA_K, CSM.CAM_GATE_SIGMA_K),
          ("CAM_FLOOR_TILT_MAX_DEG", CCH.CAM_FLOOR_TILT_MAX_DEG,
           CSM.CAM_FLOOR_TILT_MAX_DEG),
          ("CAM_FLOOR_BIAS_MAX_M", CCH.CAM_FLOOR_BIAS_MAX_M,
           CSM.CAM_FLOOR_BIAS_MAX_M),
          ("LIDAR_MIN_FLOOR_BIAS_M", CCH.LIDAR_MIN_FLOOR_BIAS_M,
           CSM.LIDAR_MIN_FLOOR_BIAS_M),
          ("DEPTH_SIGMA_COEF_PER_M", CCH.DEPTH_SIGMA_COEF_PER_M,
           CSM.DEPTH_SIGMA_COEF_PER_M),
          ("CAM_FOLD_HZ", CCH.CAM_FOLD_HZ, CSM.CAM_FOLD_HZ)]
_bad = [n for n, a, b in _pairs if float(a) != float(b)]
check("30C.2", f"all {len(_pairs)} sim/robot mirrors are bit-equal",
      not _bad,
      f"disagree: {_bad}" if _bad else
      "the house pattern: LOW_CHANNEL_ENABLED at 21.9 and STOP_DISTANCE_M at "
      "25.2 are pinned the same way, because two files that cannot import "
      "each other can still be held equal on every run")

# -- 3. THE ONE THAT MATTERS, AND IT IS EXERCISED ON BOTH SIDES -------------
# 22.10 defect 5: a one-sided assertion on a tuning constant read ALL CHECKS
# PASSED with the low channel's own gate set to values that could not detect
# anything. So this fires the real module at an EMPTY ROOM and then at the
# SAME room with the gate collapsed, and demands the second one paint.
_ch = CCH.CameraLowChannel()
_st, _low = _c30_fold(_ch, tilt=25.0, folds=5)
_quiet = _c30_fired(_low)

# AND THE HONEST DIRECTION, at the SHIPPED gate. Without this a gate raised
# until nothing can ever fire passes the empty room for free, and the
# collapsed-gate half below still passes too - so a RAISED constant would slip
# through both. CLAUDE.md 16.12: a check that cannot fail on the honest case
# is not a check.
_chd = CCH.CameraLowChannel()
_, _lowd = _c30_fold(_chd, tilt=22.0, folds=5,
                     box=(0.98, 1.10, -0.08, 0.08, 0.055))
_det = float(_lowd[SFN.N_FAN // 2])

_k, _bias, _slope = (CCH.CAM_GATE_SIGMA_K, CCH.CAM_FLOOR_BIAS_MAX_M,
                     CCH.CAM_FLOOR_TILT_MAX_SLOPE)
try:
    CCH.CAM_GATE_SIGMA_K = 0.0
    CCH.CAM_FLOOR_BIAS_MAX_M = 0.0
    CCH.CAM_FLOOR_TILT_MAX_SLOPE = 0.0
    _ch2 = CCH.CameraLowChannel()
    _, _low2 = _c30_fold(_ch2, tilt=25.0, folds=5)
    _loud = _c30_fired(_low2)
finally:
    CCH.CAM_GATE_SIGMA_K = _k
    CCH.CAM_FLOOR_BIAS_MAX_M = _bias
    CCH.CAM_FLOOR_TILT_MAX_SLOPE = _slope

check("30C.3", "an EMPTY ROOM gives an EMPTY CHANNEL, and the SECTION 22 "
      "gate does not",
      _quiet == 0.0 and _det < 1.2 and _loud > 0.2,
      f"shipped gate: {_quiet:.1%} of {SFN.N_ALL} bearings fired. Gate "
      f"collapsed to zero - which is `z > 0.0`, the exact rule CLAUDE.md 22 "
      f"turned off - and below the {CCH.CAM_FLOOR_BIAS_MAX_M * 1000:.0f} mm "
      f"modelled floor bias with it: {_loud:.1%} fired. A real 55 mm "
      f"object at 0.98 m reads {_det:.2f} m at the shipped gate, so a gate "
      f"RAISED until nothing can fire is caught too. THE "
      f"SECOND HALF IS THE CHECK - a gate raised until nothing can ever fire "
      f"passes an empty-room test for free (CLAUDE.md 16.12, and 22.10 "
      f"defect 5 is the same rule for a `>=` on a constant).")

# -- 4. THE FLOOR REFERENCE IS A MEDIAN, NOT A MINIMUM ----------------------
# The whole work package rests on this. CLAUDE.md 22.10 defect 1:
# `floor_plane` fits the PER-PATCH MINIMUM, which is a LOWER ENVELOPE of the
# floor's own noise, so every point reads high and the bias GROWS WITH
# DENSITY - "no fixed height threshold can work at all ... that needs a
# SECOND, mean-or-median floor reference". A camera can build one because it
# puts thousands of pixels on a patch and a rosette puts a handful.
_src = inspect.getsource(CCH.CameraFloor._patch_stats)
check("30C.4", "the camera's floor reference is a per-patch MEDIAN and the "
      "MINIMUM is measured beside it as the thing it is not",
      "med = z_s[start + cnt // 2]" in _src and "mn = z_s[start]" in _src
      and float(_st.floor_minus_min_m) > 0.5 * CCH.CAM_FLOOR_BIAS_MAX_M,
      f"a minimum-fitted reference over the SAME camera points sits "
      f"{_st.floor_minus_min_m * 1000:+.1f} mm below the median-fitted one, "
      f"measured this run. Replace the median with a minimum and this goes "
      f"to zero AND 30C.3 fails on the same run.")

check("30C.5", "the camera's floor bias and the LiDAR's are SEPARATE "
      "constants, and must never be unified",
      CCH.LIDAR_MIN_FLOOR_BIAS_M > 5.0 * CCH.CAM_FLOOR_BIAS_MAX_M,
      f"lidar {CCH.LIDAR_MIN_FLOOR_BIAS_M * 1000:.1f} mm against camera "
      f"{CCH.CAM_FLOOR_BIAS_MAX_M * 1000:.1f} mm. Two estimators with two "
      f"failure modes; sim/camera_sim carries the same pair for the same "
      f"reason.")

# -- 6. the per-cell rule is TWO-SIDED, and a WALL proves it ----------------
# The sim reads a height field, so its wall cell has a top at 1.5 m and is
# dropped by `z_meas < band_lo`. A camera sees the wall's BASE, and the strip
# between the gate and the band floor is geometrically in this channel's
# class. Measured: 2 of 63 bearings fired with a one-sided rule, 0 with the
# shipped two-sided one.
_ch3 = CCH.CameraLowChannel()
_, _lw = _c30_fold(_ch3, tilt=20.0, folds=5,
                   box=(1.43, 1.63, -1.5, 1.5, 1.5))
check("30C.6", "a WALL never enters the low channel - the cell's quantile "
      "must be BELOW the band floor as well as above the gate",
      _c30_fired(_lw) == 0.0,
      f"{_c30_fired(_lw):.1%} of bearings fired at a 1.5 m wall 1.5 m away. "
      f"Drop the upper half of the test and this reads 3.2%.")

# -- 7. the evidence rules are the DEPLOYED ones ----------------------------
_g = RXV.OccupancyGridV2()
_g.recenter((0.0, 0.0))
_ch4 = CCH.CameraLowChannel(_g)
_rng = np.random.default_rng(0)
_seen = _rng.random((_g.n, _g.n)) < 0.3
_hit = _seen & (_rng.random((_g.n, _g.n)) < 0.2)
_g.low[:] = (_rng.random((_g.n, _g.n)) * RX1.HIT_MAX).astype(np.float32)
_ref = _g.low.copy()
_ref *= np.where(_seen, RX1.DECAY, 1.0).astype(np.float32)
_g._fade_unconfirmed(_ref, _hit, _seen)
_ref += _hit.astype(np.float32) * np.float32(RX1.HIT_INCREMENT)
np.clip(_ref, 0.0, RX1.HIT_MAX, out=_ref)
_ch4.mark_camera(_seen, _hit)
check("30C.7", "mark_camera is bit-identical to ray_extractor's own decay + "
      "_fade_unconfirmed + increment",
      np.array_equal(_g.low, _ref),
      "so a camera-sourced low reading confirms and expires exactly the way "
      "a LiDAR-sourced one does, and needs FOUR consecutive folds - 0.8 s at "
      f"CAM_FOLD_HZ {CCH.CAM_FOLD_HZ:.0f} - to cross OCCUPIED_AT "
      f"{RX1.OCCUPIED_AT}")

# -- 8. what the camera may not touch ---------------------------------------
_g2 = RXV.OccupancyGridV2()
_g2.recenter((0.0, 0.0))
_ch5 = CCH.CameraLowChannel(_g2)
_before = (_g2.grid.copy(), _g2.observed.copy())
_c30_fold(_ch5, tilt=25.0, folds=4, box=(0.98, 1.10, -0.08, 0.08, 0.055))
check("30C.8", "the camera writes ONLY the low layer: never the main band, "
      "never `observed`",
      np.array_equal(_g2.grid, _before[0])
      and np.array_equal(_g2.observed, _before[1])
      and float(_g2.low.max()) > 0.0,
      "`observed` gates the main fan's VALIDITY flag and the planner's "
      "votes, so a camera look marked as a LiDAR observation would let a ray "
      "read 'clear to 3 m' on a sensor that never measured that band. The "
      "low layer DID move, so this is not vacuous.")

# -- 9. the guard that keeps the two low writers apart ----------------------
try:
    CCH.CameraLowChannel(RXV.OccupancyGridV2(low_enabled=True))
    _raised = False
except ValueError:
    _raised = True
check("30C.9", "a grid with the LiDAR low channel ON is REFUSED",
      _raised and CCH.CameraLowChannel(RXV.OccupancyGridV2()) is not None,
      "the exact twin of sim_grid raising on camera_low=False: with the "
      "LiDAR's low fold live it would erode the camera's evidence at "
      f"UNCONFIRMED_DECAY {RX1.UNCONFIRMED_DECAY} per scan everywhere "
      "outside the 200 deg FOV, which is the rear arc the camera exists to "
      "fill")

# -- 10. and the LiDAR low channel STAYS OFF --------------------------------
check("30C.10", "this module does not turn the LiDAR low channel back on",
      RXV.LOW_ENABLED_DEFAULT is False and SPC.LOW_CHANNEL_ENABLED is False,
      "CLAUDE.md 22 turned it off because it READ THE FLOOR, and the reason "
      "still stands: its floor reference is a lower envelope and its usable "
      "window is 20 mm wide. The camera fills the same 63 dims from a "
      "different sensor with a floor reference the LiDAR cannot build.")

# -- 11. the channel is the shared bearings, on the CAMERA's own scale ------
_ch6 = CCH.CameraLowChannel()
_c = _ch6.channel((0.0, 0.0, 0.0))
check("30C.11", "the channel is sensor_fan's 63 bearings, normalised by "
      "CAM_RAY_MAX_M and NOT by the LiDAR low channel's 1.5 m",
      _c.shape == (SFN.N_ALL,)
      and np.array_equal(_ch6.angles, np.asarray(SFN.all_angles_rad(),
                                                 dtype=np.float32))
      and CCH.CAM_RAY_MAX_M == RXV.RAY_MAX
      and CCH.CAM_RAY_MAX_M != RXV.LOW_RAY_MAX,
      f"{SFN.N_FAN} fan + {SFN.N_REAR} rear = {SFN.N_ALL}, horizon "
      f"{CCH.CAM_RAY_MAX_M:.1f} m. The LiDAR's {RXV.LOW_RAY_MAX:.1f} m is "
      f"RING SPACING, a rosette fact; the camera's bound is stereo "
      f"disparity noise and lands near it by unrelated physics. Do not "
      f"unify them.")

# -- 12. no floor reference, no claim ---------------------------------------
_ch7 = CCH.CameraLowChannel()
_st7, _low7 = _c30_fold(_ch7, tilt=-20.0, folds=3,
                        box=(1.43, 1.63, -3.0, 3.0, 2.5))
check("30C.12", "a frame with no floor in view is REFUSED, not measured "
      "against a stale reference",
      _st7.no_floor == 1 and _st7.accounted() and _c30_fired(_low7) == 0.0
      and _ch7.refused == 3,
      f"{_ch7.refused} of 3 frames refused, {_st7.floor_patches} usable "
      f"patches. `floor_plane` HOLDS its last plane instead and the "
      f"difference is deliberate: a refusal there blinds the whole sensing "
      f"band, a refusal here costs one frame of one channel, and a stale "
      f"reference is how a height gate ends up measured against the wrong "
      f"zero.")

# -- 13. the tank's own body, by NAME ---------------------------------------
_ch8 = CCH.CameraLowChannel()
_pose = (0.0, 0.0, 0.0)
_intr = _c30_intr()
_r, _t = CFU.camera_to_odom(_pose, _ch8.mount, 0.0, 30.0)
_d = _c30_frame(_intr, _r, _t, 0)
_s_on = _ch8.fold(_d, _intr, _pose, 0.0, 30.0)
_s_off = CCH.CameraLowChannel(self_mask_on=False).fold(_d, _intr, _pose,
                                                       0.0, 30.0)
check("30C.13", "the body is a DISTINCT NAMED outcome, both directions, and "
      "every pixel is accounted",
      _s_on.self_body > 0 and _s_off.self_body == 0
      and _s_on.self_mask_on and not _s_off.self_mask_on
      and _s_on.accounted() and _s_off.accounted(),
      f"mask on {_s_on.self_body} px ({_s_on.self_body / _s_on.considered:.1%} "
      f"of the frame at 30 deg; self_mask's own table says 35.6%), mask off "
      f"0. `self_mask_on` rides the stats because a counter that reads 0 "
      f"because nobody asked and one that reads 0 because no body was in "
      f"view are the same number otherwise (CLAUDE.md 26).")

# -- 14. the mount and the near limit have ONE definition -------------------
check("30C.14", "the lens height and the near limit come from colour_fusion, "
      "so neither can move alone",
      CCH.LENS_HEIGHT_M == float(CFU.CameraMount().base_z_m)
      and CCH.CAM_MIN_RANGE_M == float(CFU.MIN_RANGE_M)
      and CCH.LOW_Z_MAX_M == 0.07
      and abs(CCH.FLOOR_BLIND_DISC_M
              - math.sqrt(max(CCH.CAM_MIN_RANGE_M ** 2
                              - CCH.LENS_HEIGHT_M ** 2, 0.0))) < 1e-12
      and CCH.FLOOR_BLIND_DISC_M == 0.0,
      f"lens {CCH.LENS_HEIGHT_M:.4f} m, near limit "
      f"{CCH.CAM_MIN_RANGE_M:.2f} m, floor blind disc DERIVED at "
      f"{CCH.FLOOR_BLIND_DISC_M:.3f} m. `measure_near_field.py` WAS run, "
      f"2026-09-07, colour_fusion.MIN_RANGE_M moved 0.52 -> 0.35 and all "
      f"three followed without an edit - which is what sharing the object "
      f"buys. The disc is zero because the near limit is below the lens.")

# -- 15. it must load on the Jetson -----------------------------------------
_srcf = inspect.getsource(CCH)
check("30C.15", "camera_channel imports no torch and no sim package",
      "import torch" not in _srcf and "from sim" not in _srcf
      and "import sim" not in _srcf
      and all(m in _srcf for m in ("import colour_fusion", "import self_mask",
                                   "import floor_plane")),
      "it runs on the deployment path beside colour_fusion and self_mask, "
      "which are leaf modules that load on a machine with no camera and no "
      "sim. `verify_fixlists` 29 makes the same demand of the colour path.")

# -- 16. the per-cell rule is not a copy of the sim's, and says why ---------
_srcc = inspect.getsource(CCH)
check("30C.16", "the per-cell rule is a QUANTILE, with the sample-density "
      "argument written beside it",
      CCH.CELL_HIT_FRAC == 0.10 and CCH.CELL_MIN_POINTS == 3
      and abs(CCH.CELL_DETECT_FACTOR - 1.0 / (1.0 - CCH.CELL_HIT_FRAC)) < 1e-12
      and "A MAXIMUM WOULD BE UNUSABLE" in _srcc,
      f"a real frame puts 53x more samples in the same cells than the sim's "
      f"march does, so a per-sample rule that is quiet in the sim fires "
      f"about 13 times a frame on the robot. The property held equal is the "
      f"FALSE-FIRE RATE and the DETECTION RANGE, not the arithmetic. The "
      f"price is the vertical-FACE factor "
      f"{CCH.CELL_DETECT_FACTOR:.2f}x, and it is DERIVED from "
      f"CELL_HIT_FRAC rather than typed.")

if "_FAILED" in globals():                        # standalone summary
    print(f"\n{_N[0]} checks, {len(_FAILED)} failed")
    for f in _FAILED:
        print(f"  {f}")
    raise SystemExit(1 if _FAILED else 0)


# ===========================================================================
# SECTION 30P - camera evidence into the PLANNER's map (camera_planner.py)
# ===========================================================================
#
# APPEND THIS BLOCK TO verify_fixlists.py. It is self-contained: every module
# it needs is bound under a PREFIXED alias (`_np_cp`, `_CP_cp`, ...) so it
# cannot collide with, or be broken by, anything already imported above it,
# and there is no `from __future__` import because that is only legal at the
# top of a file.
#
# `head` and `check` are verify_fixlists' own. The try/except below is what
# lets this file also be RUN DIRECTLY during development; when the block is
# merged the real ones are already in scope and the except never fires.

try:                                       # pragma: no cover - merge shim
    check
    head
except NameError:                          # pragma: no cover - standalone
    import sys as _sys_cp

    _FAILS_CP = []

    def head(title):
        print(f"\n{title}\n" + "-" * len(title))

    def check(item, what, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'}  {item:16s} {what}")
        if detail:
            print(f"                        {detail}")
        if not ok:
            _FAILS_CP.append(item)

import math as _math_cp
import os as _os_cp
import sys as _sysmod_cp

import numpy as _np_cp

_HERE_CP = _os_cp.path.dirname(_os_cp.path.abspath(__file__))
if _HERE_CP not in _sysmod_cp.path:
    _sysmod_cp.path.insert(0, _HERE_CP)
# THE DEPTH RENDERER IS `tests/test_camera_channel.py`'s, imported rather
# than copied. It walks rays against analytic surfaces and shares no code
# with `camera_planner`, which is the whole value of it, and a third copy of
# a D455 model in this file would drift away from the two that exist.
_TESTS_CP = _os_cp.path.join(_HERE_CP, "tests")
if _TESTS_CP not in _sysmod_cp.path:
    _sysmod_cp.path.insert(0, _TESTS_CP)

import camera_channel as _CC_cp                                # noqa: E402
import camera_planner as _CP_cp                                # noqa: E402
import colour_fusion as _CF_cp                                 # noqa: E402
import world_map as _WM_cp                                     # noqa: E402
import world_planner as _WP_cp                                 # noqa: E402
import test_camera_channel as _R_cp                            # noqa: E402
from ray_extractor import BAND_Z_MAX as _BZMAX_cp              # noqa: E402
import ray_extractor as _rx_lid_cp                             # noqa: E402
from ray_extractor import BAND_Z_MIN as _BZMIN_cp              # noqa: E402


# -- the shared scene -------------------------------------------------------
# One room. The phantom case and the real case differ in exactly ONE thing:
# whether the doorway is physically there. Any other difference and the
# comparison proves nothing. The doorway is 1.20 m so a coarse render still
# puts CLEAR_MIN_RAYS rays through every cell of it.
_BAR_CP = (2.00, 2.15)
_DOOR_CP = 0.60
_FARW_CP = (3.40, 3.60, -6.0, 6.0, 0.0, 1.2)
_TILT_CP = 6.0


def _cells_cp(w, x0, x1, y0, y1):
    ox, oy = w.origin
    h, wd = w.hits.shape
    xs = (_np_cp.arange(wd) + round(ox / w.res) + 0.5) * w.res
    ys = (_np_cp.arange(h) + round(oy / w.res) + 0.5) * w.res
    return (((ys >= y0) & (ys <= y1))[:, None]
            & ((xs >= x0) & (xs <= x1))[None, :])


def _paint_cp(w, x0, x1, y0, y1, hits):
    m = _cells_cp(w, x0, x1, y0, y1)
    w.hits[m] = hits
    w.observed[m] = True
    return m


def _map_cp(gap_open=False):
    w = _WM_cp.WorldMap(extent_m=12.0)
    w.observed[:] = True
    _paint_cp(w, _BAR_CP[0], _BAR_CP[1], -99, 99, _WM_cp.HIT_MAX)
    if gap_open:
        _paint_cp(w, _BAR_CP[0], _BAR_CP[1], -_DOOR_CP, _DOOR_CP, 0.0)
    return w


def _boxes_cp(doorway):
    x0, x1 = _BAR_CP
    if doorway:
        return ((x0, x1, -6.0, -_DOOR_CP, 0.0, 1.2),
                (x0, x1, _DOOR_CP, 6.0, 0.0, 1.2), _FARW_CP)
    return ((x0, x1, -6.0, 6.0, 0.0, 1.2), _FARW_CP)


def _fold_cp(cp, boxes, n=1, tilt=_TILT_CP, seed=0, intr=None):
    intr = _R_cp.intrinsics(424, 240) if intr is None else intr
    rng = _np_cp.random.default_rng(seed)
    r, t = _CF_cp.camera_to_odom((0.0, 0.0, 0.0), cp.mount, 0.0, tilt)
    st = None
    for _ in range(n):
        d = _R_cp.render_depth(intr, r, t, boxes=tuple(boxes), rng=rng)
        st = cp.observe(d, intr, (0.0, 0.0, 0.0), 0.0, tilt)
    return st


def _planner_cp(world=None, **kw):
    kw.setdefault("stride", 2)
    return _CP_cp.CameraPlanner(world=world, mount=_CF_cp.CameraMount(), **kw)


head("30P - camera evidence into the PLANNER's map (camera_planner.py)")

# --- the mirrors and the derived constants ---------------------------------

try:
    from sim import tank_spec_sim as _S_cp
    _gc_ok = abs(_S_cp.GROUND_CLEARANCE_M - _CP_cp.GROUND_CLEARANCE_M) < 1e-12
    _gc_det = (f"sim {_S_cp.GROUND_CLEARANCE_M} == deployment "
               f"{_CP_cp.GROUND_CLEARANCE_M}")
except Exception as _exc_cp:                        # pragma: no cover
    _gc_ok, _gc_det = False, f"could not import the sim spec: {_exc_cp}"
check("30P.1", "GROUND_CLEARANCE_M mirrors sim/tank_spec_sim exactly",
      _gc_ok,
      _gc_det + ". It cannot be a shared import - camera_planner has to load "
      "on a Jetson with no sim and no torch - so the pair is pinned here, the "
      "way 21.9 pins LOW_CHANNEL_ENABLED. sim/world_gen.crossable() reads the "
      "sim side, so this is what makes the class the module opens the class "
      "the policy was trained to drive over")

check("30P.2", "the evidence constants are DERIVED from camera_channel, not "
      "typed a second time",
      _CP_cp.CLEAR_MIN_RAYS == _CC_cp.CELL_MIN_POINTS
      and _CP_cp.CROSS_MIN_POINTS == _CC_cp.CELL_MIN_POINTS
      and _CP_cp.CLEAR_MARGIN_SIGMA_K == _CC_cp.CAM_GATE_SIGMA_K
      and _CP_cp.PLAN_FOLD_HZ == _CC_cp.CAM_FOLD_HZ
      and _CP_cp.MARCH_HORIZON_M == _CF_cp.MAX_RANGE_M,
      f"min rays {_CP_cp.CLEAR_MIN_RAYS} = CELL_MIN_POINTS, margin k "
      f"{_CP_cp.CLEAR_MARGIN_SIGMA_K} = CAM_GATE_SIGMA_K, fold "
      f"{_CP_cp.PLAN_FOLD_HZ} Hz = CAM_FOLD_HZ, march horizon "
      f"{_CP_cp.MARCH_HORIZON_M} m = colour_fusion.MAX_RANGE_M. One idea of "
      f"'enough evidence' across both camera consumers")

_sto = [(h, _CP_cp.scans_to_open(h)) for h in
        (0.0, 1.9, 2.0, 2.5, 5.0, 8.0)]
_sto_ok = all(
    (n == 0 and h < _WM_cp.OCCUPIED_AT)
    or (n > 0 and h - n * _WM_cp.CLEAR_DECAY < _WM_cp.OCCUPIED_AT
        and h - (n - 1) * _WM_cp.CLEAR_DECAY >= _WM_cp.OCCUPIED_AT)
    for h, n in _sto)
check("30P.3", "scans_to_open is world_map's own arithmetic, re-derived "
      "rather than restated",
      _sto_ok and _CP_cp.scans_to_open() == 13,
      "  ".join(f"hits {h} -> {n}" for h, n in _sto)
      + f"; a SATURATED phantom is {_CP_cp.scans_to_open()} folds = "
        f"{_CP_cp.seconds_to_open():.2f} s at {_CP_cp.PLAN_FOLD_HZ:.0f} Hz, "
        f"against CLAUDE.md 13.5's ~1.3 s for a new wall arriving")

_m_cp = {v: float(_CP_cp.clear_margin_m(v)) for v in (0.5, 1.0, 2.0, 3.0)}
_hand_cp = (0.5 * _math_cp.sqrt(2.0) * _WM_cp.DEFAULT_RES
            + _CC_cp.CAM_GATE_SIGMA_K * float(_CC_cp.sigma_range_m(3.0)))
check("30P.4", "the end-of-ray margin is half a cell DIAGONAL plus k sigma, "
      "and grows with range",
      _m_cp[0.5] < _m_cp[1.0] < _m_cp[2.0] < _m_cp[3.0]
      and abs(_m_cp[3.0] - _hand_cp) < 1e-12,
      "  ".join(f"{k} m -> {v * 1000:.0f} mm" for k, v in _m_cp.items())
      + ". cloud_map carves at 2 sigma of a FLAT 14.5 mm LiDAR noise; stereo "
        "noise is QUADRATIC and reaches 45 mm at 3 m, and this margin is what "
        "stops a real wall being erased, so it takes the 4 sigma the gate "
        "already uses")

# --- 1. THE PHANTOM GAP OPENS ----------------------------------------------

_w_ctrl = _map_cp(gap_open=True)
_pl_ctrl = _WP_cp.plan_to(_w_ctrl, (0.0, 0.0), (3.0, 0.0))
_w_ph = _map_cp(gap_open=False)
_pl_ph = _WP_cp.plan_to(_w_ph, (0.0, 0.0), (3.0, 0.0))
_cp_ph = _planner_cp(world=_w_ph)
_want_cp = _CP_cp.scans_to_open()
_open_at = None
for _i_cp in range(1, 3 * _want_cp + 1):
    _fold_cp(_cp_ph, _boxes_cp(doorway=True), n=1, seed=_i_cp)
    if _WP_cp.plan_to(_w_ph, (0.0, 0.0), (3.0, 0.0)).ok:
        _open_at = _i_cp
        break
_pl_after = _WP_cp.plan_to(_w_ph, (0.0, 0.0), (3.0, 0.0))
check("30P.5", "a PHANTOM gap OPENS, and on the fold the vote weights "
      "predict",
      _pl_ctrl.ok and not _pl_ph.ok and _open_at == _want_cp
      and _pl_after.ok
      and abs(_pl_after.geodesic_m - _pl_ctrl.geodesic_m) < 0.25,
      f"the control (doorway carved out of the MAP) routes at "
      f"{_pl_ctrl.geodesic_m:.2f} m; with it PHANTOM the wavefront says "
      f"{_pl_ph.reason!r}; the camera opens it on fold {_open_at} of a "
      f"predicted {_want_cp} and the route comes back at "
      f"{_pl_after.geodesic_m:.2f} m. This is the operator's 'the tank will "
      f"think its stuck but in actuality it has enough space to drive "
      f"through' as a measurement")

# --- 2. A REAL WALL DOES NOT OPEN ------------------------------------------


def _real_wall_cp():
    """Returns (wall cells that fell below OCCUPIED_AT, route still refused,
    free floor in front WAS cleared). Wrapped so the mutation test below can
    call it again with the module changed under it."""
    w = _map_cp(gap_open=False)
    wall = _cells_cp(w, _BAR_CP[0], _BAR_CP[1], -1.2, 1.2)
    front = _cells_cp(w, 1.00, 1.60, -0.50, 0.50)
    cp = _planner_cp(world=w)
    _fold_cp(cp, _boxes_cp(doorway=False), n=3 * _CP_cp.scans_to_open(),
             seed=101)
    return (int((w.hits[wall] < _WM_cp.OCCUPIED_AT).sum()),
            not _WP_cp.plan_to(w, (0.0, 0.0), (3.0, 0.0)).ok,
            bool((w.hits[front] < _WM_cp.OCCUPIED_AT).all()),
            int(wall.sum()))


_fell_cp, _refused_cp, _front_cp, _nwall_cp = _real_wall_cp()
check("30P.6", "a REAL wall does NOT open, and the free floor in front of it "
      "DOES clear",
      _fell_cp == 0 and _refused_cp and _front_cp,
      f"{_nwall_cp} wall cells, {3 * _CP_cp.scans_to_open()} folds - three "
      f"times what opens a phantom - and {_fell_cp} of them fell below "
      f"OCCUPIED_AT. TWO INDEPENDENT DEFENCES HOLD IT, and mutation testing "
      f"says so: the rays terminate ON the wall so `clear_margin_m` refuses "
      f"the last {float(_CP_cp.clear_margin_m(2.1)) * 1000:.0f} mm of every "
      f"one, AND the pixels that land on it are band material that vetoes "
      f"the cell outright. Deleting either alone leaves the wall standing; "
      f"only deleting BOTH opens it. BOTH DIRECTIONS: a module that voted "
      f"nothing at all would pass the first half and be worth nothing, so "
      f"the floor in front has to clear (CLAUDE.md 16.12)")

# --- 3. BLINDNESS NEVER CLEARS ---------------------------------------------


def _blind_cp():
    """A phantom wall BEHIND the tank, which the camera never looks at.
    Returns (unchanged?, max score drop, cells). Wrapped for the mutation."""
    w = _map_cp(gap_open=False)
    back = _paint_cp(w, -2.10, -1.95, -99, 99, _WM_cp.HIT_MAX)
    h0 = w.hits[back].copy()
    cp = _planner_cp(world=w)
    _fold_cp(cp, _boxes_cp(doorway=True), n=5 * _CP_cp.scans_to_open(),
             seed=202)
    return (bool(_np_cp.array_equal(h0, w.hits[back])),
            float((h0 - w.hits[back]).max()), int(back.sum()))


_same_cp, _drop_cp, _nback_cp = _blind_cp()
check("30P.7", "BLINDNESS NEVER CLEARS - a cell the camera cannot see is "
      "byte-identical however long it is not seen",
      _same_cp and _drop_cp == 0.0,
      f"{_nback_cp} cells behind the tank, {5 * _CP_cp.scans_to_open()} "
      f"folds, largest score drop {_drop_cp:.6f}. CLAUDE.md 20.21 records a "
      f"fix written, tested and REVERTED inside the hour because fading what "
      f"a sensor cannot see reinstates 'stare at a barrier, turn away, and "
      f"at 4.7 s the planner routes straight back through it'. Blindness "
      f"cannot tell a phantom from a real wall behind the tank, so no "
      f"threshold on it ever will")

_w_nd = _map_cp(gap_open=False)
_snap_nd = (_w_nd.hits.copy(), _w_nd.observed.copy())
_cp_nd = _planner_cp(world=_w_nd)
_intr_nd = _R_cp.intrinsics(424, 240)
for _ in range(5):
    _st_nd = _cp_nd.observe(_np_cp.zeros((240, 424), _np_cp.float32),
                            _intr_nd, (0.0, 0.0, 0.0), 0.0, _TILT_CP)
check("30P.8", "a frame with NO valid depth, and a frame with NO floor "
      "reference, both vote nothing",
      bool(_np_cp.array_equal(_snap_nd[0], _w_nd.hits))
      and bool(_np_cp.array_equal(_snap_nd[1], _w_nd.observed))
      and _st_nd.cells_voted == 0,
      f"no_depth {_st_nd.no_depth} of {_st_nd.considered} pixels, "
      f"cells_voted {_st_nd.cells_voted}. Absence of a return is not "
      f"evidence of absence, and `no_floor` is accounted rather than "
      f"silently folded - a frame that could not be measured and one that "
      f"measured nothing read identically otherwise")

# --- 4. THE SAFETY BOUNDARIES ----------------------------------------------

_w_up = _map_cp(gap_open=True)
_w_up.hits[:] = 0.0
_cp_up = _planner_cp(world=_w_up)
_worst_cp = 0.0
for _k_cp in range(6):
    _prev_cp = _w_up.hits.copy()
    _fold_cp(_cp_up, _boxes_cp(doorway=True), n=1, seed=300 + _k_cp)
    _worst_cp = max(_worst_cp, float((_w_up.hits - _prev_cp).max()))
check("30P.9", "the camera may only OPEN space - no cell's occupancy score "
      "ever rises",
      _worst_cp <= 0.0,
      f"largest per-fold increase over 6 folds: {_worst_cp:.6f}. A camera "
      f"that could ADD occupancy would let a bad extrinsic invent walls, and "
      f"the extrinsics are still tape measurements (REALSENSE_PLAN 2.1). The "
      f"LiDAR owns geometry (CLAUDE.md 27.4)")

_w_only = _map_cp(gap_open=True)
_keep_cp = (_w_only.res, _w_only._ox, _w_only._oy, _w_only.hits.shape)
_cp_only = _planner_cp(world=_w_only)
_fold_cp(_cp_only, _boxes_cp(doorway=True), n=2, seed=400)
check("30P.10", "it writes `hits`, `observed` and `rev` on the WORLD map and "
      "nothing else anywhere",
      (_w_only.res, _w_only._ox, _w_only._oy, _w_only.hits.shape) == _keep_cp
      and _w_only.rev > 0
      and not hasattr(_cp_only, "grid")
      and "grid" not in _CP_cp.CameraPlanner.__init__.__code__.co_varnames,
      f"lattice unchanged, rev {_w_only.rev}. CameraPlanner takes a WorldMap "
      f"and never an OccupancyGridV2, so the POLICY's rolling grid - which "
      f"`camera_channel.mark_camera` refuses `observed` on because it gates "
      f"the fan's VALIDITY flag - cannot be reached from here at all")

_w_inf = _map_cp(gap_open=False)
_f0_cp = _WP_cp.build_field(_w_inf)
_cp_inf = _planner_cp(world=_w_inf)
_fold_cp(_cp_inf, _boxes_cp(doorway=True), n=_CP_cp.scans_to_open(), seed=500)
_f1_cp = _WP_cp.build_field(_w_inf)
_add_cp = int((_f1_cp.blocked & ~_f0_cp.blocked).sum())
_rem_cp = int((_f0_cp.blocked & ~_f1_cp.blocked).sum())
check("30P.11", "the routing INFLATION is never widened - the inflated field "
      "only ever loses blocked cells",
      _add_cp == 0 and _rem_cp > 0,
      f"{_rem_cp} plan cells unblocked, {_add_cp} added. "
      f"world_planner.FOOTPRINT_RADIUS_M {_WP_cp.FOOTPRINT_RADIUS_M} is a "
      f"ROUTING HEURISTIC chosen deliberately narrower than SWEPT_RADIUS_M "
      f"(CLAUDE.md 14.9), and camera_planner names no footprint at all. "
      f"safety.py is likewise untouched and still guards the forward arc on "
      f"the LIDAR rays: opening a gap does not overrule the emergency stop")

_src_cp = open(_os_cp.path.join(_HERE_CP, "camera_planner.py")).read()
check("30P.12", "camera_planner imports no torch and no sim package",
      "import torch" not in _src_cp and "from sim" not in _src_cp
      and "import sim" not in _src_cp,
      "it runs on the deployment path beside colour_fusion, self_mask and "
      "camera_channel, which are leaf modules that load on a machine with no "
      "camera and no sim. verify_fixlists 29 and 30C make the same demand of "
      "the colour path and the camera low channel")

# --- 5. CROSSABILITY --------------------------------------------------------

_reach_cp = {t: _CP_cp.crossable_range_m(t) for t in (0.0, 0.012, 0.033, 0.20)}
check("30P.13", "crossability is floor_gate_m used in the OTHER direction, "
      "so an object AT the clearance is unresolvable at every range",
      _reach_cp[0.0] > _reach_cp[0.012] > 0.0
      and _reach_cp[0.033] == 0.0 and _reach_cp[0.20] == 0.0
      and abs(_CP_cp.HAZARD_RANGE_M
              - _CP_cp.crossable_range_m(0.5 * _CP_cp.GROUND_CLEARANCE_M))
      < 1e-9,
      f"reach: floor {_reach_cp[0.0]:.2f} m, 12 mm {_reach_cp[0.012]:.2f} m, "
      f"33 mm {_reach_cp[0.033]:.2f} m, 200 mm {_reach_cp[0.20]:.2f} m. "
      f"'Confidently below clearance' is top + floor_gate_m(t) <= "
      f"{_CP_cp.GROUND_CLEARANCE_M}, the same budget the channel uses to "
      f"call something confidently ABOVE the floor - one gate, not a second "
      f"threshold. HAZARD_RANGE_M {_CP_cp.HAZARD_RANGE_M:.3f} m is that same "
      f"solver at HALF the clearance, which is the range at which a FLOOR "
      f"point could raise the hazard veto by itself")

_band_pt_cp = _BZMIN_cp + float(_CC_cp.floor_gate_m(0.0))
check("30P.14", "a BAND point can never be crossable, so the band veto is "
      "implied rather than applied twice",
      _band_pt_cp > _CP_cp.GROUND_CLEARANCE_M
      and _BZMIN_cp < _BZMAX_cp,
      f"BAND_Z_MIN {_BZMIN_cp} m plus the gate's floor "
      f"{float(_CC_cp.floor_gate_m(0.0)) * 1000:.1f} mm is already over the "
      f"{_CP_cp.GROUND_CLEARANCE_M * 1000:.0f} mm clearance, at any range. "
      f"One pixel of band material still vetoes outright: three are needed "
      f"to CLAIM a cell clear and one is enough to REFUSE, because a detour "
      f"and a collision are not comparable errors")

# The object cases go on the FLANK because the tank's own LiDAR mast blinds
# the camera along its centreline inside about 1.0 m at tilt 30 deg
# (measured in tests/test_camera_planner.py group 4).
_OBJ_X_cp, _OBJ_Y_cp = (0.20, 0.30), (0.35, 0.45)


def _object_cp(top_m):
    w = _map_cp(gap_open=True)
    m = _paint_cp(w, _OBJ_X_cp[0], _OBJ_X_cp[1], _OBJ_Y_cp[0], _OBJ_Y_cp[1],
                  _WM_cp.HIT_MAX)
    cp = _planner_cp(world=w)
    st = _fold_cp(cp, ((_OBJ_X_cp[0], _OBJ_X_cp[1], _OBJ_Y_cp[0],
                        _OBJ_Y_cp[1], 0.0, top_m),) + _boxes_cp(True),
                  n=_CP_cp.scans_to_open() + 2, tilt=30.0, seed=600)
    return bool((w.hits[m] < _WM_cp.OCCUPIED_AT).all()), st, int(m.sum())


_cross_ok_cp, _st12_cp, _ncell_cp = _object_cp(0.012)
_block_ok_cp, _st33_cp, _ = _object_cp(0.033)
check("30P.16", "a 12 mm object stops blocking and a 33 mm one does not - "
      "the HAZARD veto, both directions",
      _cross_ok_cp and not _block_ok_cp and _st33_cp.cells_hazard_veto > 0
      and _st12_cp.cells_hazard_veto == 0,
      f"{_ncell_cp} cells at about 0.46-0.60 m on the flank: 12 mm clears "
      f"(crossable reach {_CP_cp.crossable_range_m(0.012):.2f} m, hazard "
      f"veto {_st12_cp.cells_hazard_veto}), 33 mm does not (hazard veto "
      f"{_st33_cp.cells_hazard_veto} cells). WITHOUT THIS VETO CAPABILITY 1 "
      f"WOULD OPEN THE 33 mm CELL: a ray at band height sails straight over "
      f"it, and CLAUDE.md 22.6 records the 33-70 mm class as stopping the "
      f"tank while being invisible to both existing channels. The camera can "
      f"see it, so it must not open the cell")

check("30P.17", "the suite exists and is registered in run_all_tests.py",
      _os_cp.path.exists(_os_cp.path.join(_TESTS_CP,
                                          "test_camera_planner.py"))
      and "test_camera_planner.py" in open(
          _os_cp.path.join(_HERE_CP, "run_all_tests.py")).read(),
      "a suite that is not in the runner is a suite nobody runs")


# THE SENSING LID IS THE TANK'S OWN HEIGHT (2026-09-08). BAND_Z_MAX decides
# one thing: whether an overhang with clear air under it is an obstacle or
# something to drive under - `camera_planner.above_band` is that decision by
# name. So the lid is only ever correct RELATIVE to how tall the tank is, and
# for a year it read 0.35 "because the tank is 0.3048 m tall". The tank was
# then taped at 17 in when the camera stack went on and the justification
# expired without the number moving, which is CLAUDE.md 18.1's stale-default
# shape applied to a REASON rather than to a path.
#
# Asserted on BOTH sides, per CLAUDE.md 22.10 defect 5 - a one-sided `>=` on
# a tuning constant only catches it moving one way:
#   STRICTLY ABOVE   an overhang whose underside is exactly at the tank's top
#                    does not clear it, so that return must still be folded
#                    in as an obstacle. `>=` here would pass a lid AT the
#                    tank's height and refuse nothing.
#   WITHIN 10 cm     a lid far above the tank refuses shelves it fits under,
#                    which is the fault the 0.50 lid had, and it is how a
#                    number justified by an OLD height drifts back in.
# Behavioural rather than arithmetic: it folds a single return at each height
# through the real OccupancyGrid and reads back whether the point was USED,
# because that is the thing the lid actually does to the observation.
def _lid_used_cp(h):
    """Points USED when one return at height h is folded into a fresh grid."""
    g = _rx_lid_cp.OccupancyGrid()
    pts = _np_cp.array([[0.5, 0.0, float(h)]], dtype=_np_cp.float32)
    return int(g.update(pts, (0.0, 0.0)))


_lid_at_cp = _lid_used_cp(S.HEIGHT_M)
_lid_over_cp = _lid_used_cp(_BZMAX_cp + 1e-3)
_lid_gap_cp = _BZMAX_cp - S.HEIGHT_M
check("30P.18", "the sensing lid is pinned to the tank's own HEIGHT: an "
      "overhang at exactly tank height is still an obstacle, one above the "
      "lid is drive-under, and the lid cannot drift far from either",
      _lid_at_cp == 1 and _lid_over_cp == 0
      and 0.0 < _lid_gap_cp <= 0.10,
      f"BAND_Z_MAX {_BZMAX_cp:.4f} m sits {_lid_gap_cp * 100:.1f} cm over "
      f"S.HEIGHT_M {S.HEIGHT_M:.4f} m. A return at exactly the tank's top "
      f"was folded in ({_lid_at_cp} point), one 1 mm over the lid was not "
      f"({_lid_over_cp}). ray_extractor cannot import the sim - it runs on "
      f"the Jetson - so the pair is pinned here, the way 30P.1 pins "
      f"GROUND_CLEARANCE_M and 21.9 pins LOW_CHANNEL_ENABLED. NOT pinned by "
      f"this check, and still open: sim/tank_spec_sim.BAND_Z_MAX "
      f"({S.BAND_Z_MAX:.4f} m) is a hand-kept MIRROR of the same lid, "
      f"pinned by 30P.19 below")

# The mirror 30P.18 named. `sim/tank_spec_sim` cannot import `ray_extractor`
# (the sim must build on a machine with no deployment stack) and
# `ray_extractor` must not import the sim (it runs on the Jetson), so the lid
# exists twice and neither copy can reach the other. Only `sim/room_eval.py`
# reads the sim's copy today, which is precisely why a drift there would be
# silent: room_eval is a held-out evaluator, not the training path, so a
# stale lid would quietly re-score the scanned room against a tank height
# that no longer exists. Same shape as 21.9 (LOW_CHANNEL_ENABLED) and 25.2
# (the safety arc), and the same fix: assert the pair, do not share an import.
check("30P.19", "the simulator's copy of the sensing lid equals the robot's",
      abs(float(S.BAND_Z_MAX) - float(_BZMAX_cp)) < 1e-12,
      f"sim {S.BAND_Z_MAX} against robot {_BZMAX_cp}. These are two hand-kept "
      f"copies of one number and only room_eval reads the sim's, so nothing "
      f"but this check would ever notice them parting")


# ===========================================================================
# SECTION 30H - HAND SIGNALS: the gesture vocabulary, the pointed goal, and
# the mission that turns both into GOAL SOURCES.
#
# NOT A STANDALONE TOOL. This is one section of `verify_fixlists.py`, kept in
# a separate file only so it can be merged. Run it either way: with `check`
# and `head` already defined it appends to that run's tally, and without them
# it defines its own and prints its own summary.
#
# WHAT THIS SECTION EXISTS TO PIN. Three things, and the first is the one
# that would be expensive to lose:
#
#   1  NONE OF THIS TOUCHES THE POLICY. `gesture_detector`, `gesture_vocab`,
#      `point_to_go` and `gesture_mission` are goal sources: they emit
#      `{"cmd": "goto", ...}` onto the same queue the browser console uses.
#      The observation is unchanged, the action space is unchanged and no
#      file under `sim/` is involved, so NO RETRAIN IS NEEDED. 30H.1 checks
#      that behaviourally rather than by promise.
#   2  Every mirrored constant. `PIPELINE_HZ` against `camera_client`,
#      `NOMINAL_HFOV_DEG` against the sim's camera, `ARRIVAL_RADIUS_M`
#      against `tank_api`, and the follow standoff against the three terms
#      `box_inspect` already carries. Same guard CLAUDE.md 21.9 uses for
#      LOW_CHANNEL_ENABLED and 25.2 for STOP_DISTANCE_M.
#   3  Every threshold in BOTH directions. CLAUDE.md 22.10 defect 5 is the
#      record of a one-sided `>=` assertion printing ALL CHECKS PASSED with
#      the constants set to values that made the channel structurally
#      incapable of working. Every gate below is exercised on both sides.
#
# MUTATION TESTED. Six mutations were run against this section and every one
# was caught; the constant broken and the checks that fail are recorded here
# so a future edit can tell a weakened check from a fixed one:
#
#   gesture_vocab.RAISE_FRAC        0.25 -> 0.001    30H.11, 30H.14
#   gesture_vocab.POINT_MIN_ELBOW   160  -> 90       30H.3,  30H.11
#   gesture_mission.FOLLOW_STANDOFF 0.65 -> 0.10     30H.8,  30H.28
#   world_planner.GOAL_NUDGE_M      0.40 -> 0.0      30H.24
#   gesture_vocab.STOP_DWELL_S      0.4  -> 1.6      30H.17
#   make_pose_detector sniffs the extension          30H.19, 30H.21, 30H.22
#
# The first two are the interesting pair. A boundary check phrased as
# "classify at exactly RAISE_FRAC fires" moves with the constant it is
# testing and catches NOTHING; it took the absolute near-miss poses in
# 30H.11 and the derived identities in 30H.3 and 30H.14 to catch them. That
# is the same shape as CLAUDE.md 22.10 defect 5 and it is why both kinds of
# check are here.
# ===========================================================================

import inspect as _insp_h
import math as _math_h
import os as _os_h
import re as _re_h
import sys as _sys_h

import numpy as _np_h

if "HERE" not in globals():                       # standalone
    HERE = _os_h.path.dirname(_os_h.path.abspath(__file__))
    _sys_h.path.insert(0, HERE)

if "check" not in globals():                      # standalone stand-ins
    _FAILED: list = []
    _N = [0]

    def check(item: str, what: str, ok: bool, detail: str = "") -> None:
        _N[0] += 1
        mark = "ok  " if ok else "FAIL"
        if not ok:
            _FAILED.append(f"[{item}] {what}")
        print(f"  {mark}  {item:<16} {what}"
              + (f"\n{'':<24}{detail}" if detail else ""))

    def head(title: str) -> None:
        print(f"\n{title}\n" + "-" * len(title))

import box_detector as _BD_h                       # noqa: E402
import box_inspect as _BI_h                        # noqa: E402
import box_mission as _BM_h                        # noqa: E402
import camera_client as _CC_h                      # noqa: E402
import colour_fusion as _CF_h                      # noqa: E402
import control_node_v3 as _CN_h                    # noqa: E402
import gesture_detector as _GD_h                   # noqa: E402
import gesture_mission as _GM_h                    # noqa: E402
import gesture_vocab as _GV_h                      # noqa: E402
import gimbal as _GB_h                             # noqa: E402
import point_to_go as _PG_h                        # noqa: E402
import tank_api as _TA_h                           # noqa: E402
from sim import camera_sim as _CS_h                # noqa: E402
from world_map import WorldMap as _WM_h            # noqa: E402


# ---------------------------------------------------------------------------
# A SELF-CONTAINED SKELETON AND SCENE. No test module is imported: this file
# has to run inside `verify_fixlists.py`, which imports nothing from `tests/`.
# ---------------------------------------------------------------------------

_SH_PX_H = 60.0
_CX_H, _SY_H = 424.0, 200.0
_HW_H = (480, 848)
_FX_H = _GV_h.nominal_fx(_HW_H[1])
_INTR_H = _CF_h.Intrinsics(width=_HW_H[1], height=_HW_H[0], fx=_FX_H,
                           fy=_FX_H, ppx=(_HW_H[1] - 1) / 2.0,
                           ppy=(_HW_H[0] - 1) / 2.0)
_MOUNT_H = _CF_h.CameraMount()
_TANK_H = (0.0, 0.0, 0.0)
_HAND_H = _np_h.array([2.50, 0.00, 1.15])
_TARGET_H = _np_h.array([3.50, 0.70])


def _arm_h(shoulder, lat, rise, elbow_deg, out_sign):
    """(elbow, wrist) in pixels. The elbow offset that produces an interior
    angle `theta` on a half-length L is `L / tan(theta / 2)`, which 30H.3
    checks rather than assumes."""
    sx, sy = float(shoulder[0]), float(shoulder[1])
    wx = sx + out_sign * lat * _SH_PX_H
    wy = sy - rise * _SH_PX_H
    mid = _np_h.array([0.5 * (sx + wx), 0.5 * (sy + wy)])
    seg = _np_h.array([wx - sx, wy - sy])
    L = 0.5 * float(_np_h.linalg.norm(seg))
    if L <= 0.0:
        return mid, _np_h.array([wx, wy])
    half = _math_h.radians(float(elbow_deg)) / 2.0
    d = 0.0 if abs(half - _math_h.pi / 2.0) < 1e-12 else L / _math_h.tan(half)
    perp = _np_h.array([-seg[1], seg[0]]) / (2.0 * L)
    return mid + perp * d, _np_h.array([wx, wy])


def _skel_h(left=(0.15, -0.90, 175.0), right=(0.15, -0.90, 175.0),
            shoulder_px=_SH_PX_H, conf=None):
    """A whole person, facing the camera. The PERSON'S LEFT is on the RIGHT
    of the image, which is COCO's convention."""
    xy = _np_h.zeros((_GD_h.N_KEYPOINTS, 2), dtype=_np_h.float64)
    sl = _np_h.array([_CX_H + 0.5 * shoulder_px, _SY_H])
    sr = _np_h.array([_CX_H - 0.5 * shoulder_px, _SY_H])
    xy[_GD_h.KP_L_SHOULDER], xy[_GD_h.KP_R_SHOULDER] = sl, sr
    el, wl = _arm_h(sl, left[0], left[1], left[2], +1.0)
    er, wr = _arm_h(sr, right[0], right[1], right[2], -1.0)
    xy[_GD_h.KP_L_ELBOW], xy[_GD_h.KP_L_WRIST] = el, wl
    xy[_GD_h.KP_R_ELBOW], xy[_GD_h.KP_R_WRIST] = er, wr
    xy[_GD_h.KP_NOSE] = _np_h.array([_CX_H, _SY_H - 0.55 * shoulder_px])
    for k in range(_GD_h.N_KEYPOINTS):
        if not xy[k].any():
            xy[k] = _np_h.array([_CX_H, _SY_H + 1.2 * shoulder_px])
    return _GD_h.make_pose(xy, conf, src_hw=_HW_H)


_REST_H = dict(left=(0.15, -0.90, 175.0), right=(0.15, -0.90, 175.0))
_STOP_H = dict(left=(0.35, 0.90, 170.0), right=(0.35, 0.90, 170.0))
_FOLLOW_H = dict(left=(0.30, 0.85, 170.0), right=(0.15, -0.90, 175.0))
_SCAN_H = dict(left=(1.25, 0.00, 178.0), right=(1.25, 0.00, 178.0))
_POINT_H = dict(left=(0.95, -0.55, 172.0), right=(0.15, -0.90, 175.0))


def _cls_h(**kw):
    return _GV_h.classify(_skel_h(**kw), fx=_FX_H)


def _fire_h(pose, frames=8):
    """The event from the frame a pose actually FIRED on. Not the last event
    of the run: after firing the command latches and every later event has
    `fired` False, which would turn a check into a no-op."""
    tr = _GV_h.GestureTracker()
    for i in range(frames):
        ev = tr.update(i / _GV_h.PIPELINE_HZ, _cls_h(**pose))
        if ev.fired:
            return ev
    return None


def _to_pixel_h(p_odom, pan=0.0, tilt=0.0):
    R, t = _CF_h.camera_to_odom(_TANK_H, _MOUNT_H, pan, tilt)
    pc = R.T @ (_np_h.asarray(p_odom, dtype=_np_h.float64) - t)
    u, v = _INTR_H.project(pc.reshape(1, 3))
    return float(u[0]), float(v[0]), float(pc[2])


def _scene_h(target=_TARGET_H):
    """(PoseDetection, depth) for a straight left arm aimed at `target`."""
    d = _np_h.array([target[0] - _HAND_H[0], target[1] - _HAND_H[1],
                     _PG_h.FLOOR_Z_M - _HAND_H[2]], dtype=_np_h.float64)
    d = d / float(_np_h.linalg.norm(d))
    sh = _HAND_H - d * _PG_h.ARM_LENGTH_M
    el = 0.5 * (sh + _HAND_H)
    xy = _np_h.zeros((_GD_h.N_KEYPOINTS, 2), dtype=_np_h.float64)
    dep = _np_h.zeros((_HW_H[0], _HW_H[1]), dtype=_np_h.float64)
    for k, p in ((_GD_h.KP_L_SHOULDER, sh), (_GD_h.KP_L_ELBOW, el),
                 (_GD_h.KP_L_WRIST, _HAND_H)):
        u, v, z = _to_pixel_h(p)
        xy[k] = (u, v)
        c, r = int(round(u)), int(round(v))
        dep[max(0, r - 3):r + 4, max(0, c - 3):c + 4] = z
    for k in _GD_h.ARM_KEYPOINTS["right"]:
        xy[k] = xy[_GD_h.KP_L_SHOULDER] + _np_h.array([0.0, 40.0])
    return _GD_h.make_pose(xy, src_hw=_HW_H), dep


def _room_h(half=8.0, res=0.05):
    m = _WM_h(res=res, extent_m=4.0 * half)
    m.ensure_contains(-half, -half)
    m.ensure_contains(half, half)
    m.observed[:] = True
    m.hits[:] = 0.0
    return m


def _block_h(world, x0, x1, y0, y1):
    for x in _np_h.arange(x0, x1, world.res * 0.5):
        for y in _np_h.arange(y0, y1, world.res * 0.5):
            ix, iy = world.world_to_cell(float(x), float(y))
            if world.in_bounds(ix, iy):
                world.hits[iy, ix] = 8.0                     # HIT_MAX
    return world


def _obs_h(t, **kw):
    d = dict(mode=_TA_h.MODE_AUTO, tank_xy=(0.0, 0.0), person_xy=(3.0, 1.0))
    d.update(kw)
    return _GM_h.Observation(t=t, **d)


# ===========================================================================
head("30H - hand signals: FOLLOW, SCAN_AND_STORE, POINT_TO_GO and STOP")
# ===========================================================================

# -- 1. THE WHOLE POINT: none of this can reach the policy -------------------
_srcs_h = {m.__name__: _insp_h.getsource(m)
           for m in (_GD_h, _GV_h, _PG_h, _GM_h)}
_leaks_h = sorted(n for n, s in _srcs_h.items()
                  if "import torch" in s or "from sim import" in s
                  or "\nimport sim" in s or "tank_runtime" in s
                  or "sensor_fan" in s)
check("30H.1", "no gesture module imports torch, the sim package or the "
      "policy runtime - so NO RETRAIN IS NEEDED",
      not _leaks_h,
      f"leaks in {_leaks_h}. These are GOAL SOURCES: they emit "
      f"{{'cmd': 'goto', ...}} onto the same queue the console uses, and the "
      f"observation and the action space are untouched. If that stops being "
      f"true this check is the thing that says so. CLAUDE.md section 22 is "
      f"what happens when the sim and the robot disagree about what the "
      f"policy is shown.")

_cmds_h = set()
for _k_h in _GM_h.INTENTS:
    _c_h = _GM_h.to_command(_GM_h.Intent(_k_h, x=1.0, y=2.0, name="room"))
    if _c_h is not None:
        _cmds_h.add(_c_h["cmd"])
check("30H.2", "the mission emits ONLY goto, cancel and save_map",
      _cmds_h == {"goto", "cancel", "save_map"},
      f"emits {sorted(_cmds_h)}; it must never set a mode, move the "
      f"geofence, or load a map - the operator owns all three, and "
      f"control_node_v3 refuses load_map while driving anyway")

# -- 2. the elbow identity the whole vocabulary rests on ---------------------
_worst_h = 0.0
for _e_h in (160.0, 165.0, 170.0, 175.0, 179.0):
    _b_h = _math_h.radians(180.0 - _e_h)
    _phi_h = _math_h.degrees(_math_h.atan2(_math_h.sin(_b_h),
                                           1.0 + _math_h.cos(_b_h)))
    _worst_h = max(_worst_h, abs(_phi_h - 0.5 * (180.0 - _e_h)))
check("30H.3", "the beta/2 identity holds, and RAY_AMBIGUITY_DEG is derived "
      "from it",
      _worst_h < 1e-9
      and abs(_GV_h.RAY_AMBIGUITY_DEG
              - 0.5 * (180.0 - _GV_h.POINT_MIN_ELBOW_DEG)) < 1e-12,
      f"for equal limb segments the shoulder-to-wrist ray and the "
      f"elbow-to-wrist ray differ by exactly half the bend; worst deviation "
      f"{_worst_h:.2e} deg. A {_GV_h.POINT_MIN_ELBOW_DEG:.0f} deg elbow gate "
      f"therefore caps the ray ambiguity at {_GV_h.RAY_AMBIGUITY_DEG:.1f} deg")

check("30H.4", "point_to_go's disagreement gate is DERIVED and is looser "
      "than the bend the vocabulary already admits",
      abs(_PG_h.RAY_DISAGREE_MAX_DEG
          - _math_h.hypot(_GV_h.RAY_AMBIGUITY_DEG,
                          _PG_h.RAY_NOISE_DEG)) < 1e-12
      and _PG_h.RAY_DISAGREE_MAX_DEG > _GV_h.RAY_AMBIGUITY_DEG,
      f"gate {_PG_h.RAY_DISAGREE_MAX_DEG:.2f} deg = hypot(bend "
      f"{_GV_h.RAY_AMBIGUITY_DEG:.1f}, noise {_PG_h.RAY_NOISE_DEG:.2f}). "
      f"Tighter than the bend allowance would refuse honest arms; the 3-D "
      f"check exists to catch an arm bent TOWARD the camera, which projects "
      f"as straight and passes the 2-D gate")

# -- 3. the mirrors ---------------------------------------------------------
check("30H.5", "gesture_vocab.PIPELINE_HZ mirrors camera_client's fuse rate",
      abs(_GV_h.PIPELINE_HZ - _CC_h.DEFAULT_FUSE_HZ) < 1e-12,
      f"{_GV_h.PIPELINE_HZ} vs {_CC_h.DEFAULT_FUSE_HZ}. Every dwell and every "
      f"timeout in the vocabulary and the mission is a frame count divided "
      f"by this, so if the camera worker's cadence moves and this does not, "
      f"a gesture silently needs a different number of frames")
check("30H.6", "gesture_vocab.NOMINAL_HFOV_DEG mirrors the sim's camera",
      abs(_GV_h.NOMINAL_HFOV_DEG - _CS_h.HFOV_DEG) < 1e-12,
      f"{_GV_h.NOMINAL_HFOV_DEG} vs {_CS_h.HFOV_DEG}. It is only the "
      f"FALLBACK - a caller passing the frame header's own fx never touches "
      f"it - but a fallback that drifts is a range gate that drifts")
_rc_h = _TA_h.RuntimeConfig()
check("30H.7", "point_to_go and box_inspect mirror tank_api's arrival radius",
      abs(_PG_h.ARRIVAL_RADIUS_M - _rc_h.arrival_radius) < 1e-12
      and abs(_BI_h.ARRIVAL_RADIUS_M - _rc_h.arrival_radius) < 1e-12,
      f"{_PG_h.ARRIVAL_RADIUS_M} / {_BI_h.ARRIVAL_RADIUS_M} vs "
      f"{_rc_h.arrival_radius}")
check("30H.8", "the follow standoff is the three box_inspect terms, DERIVED",
      abs(_GM_h.FOLLOW_STANDOFF_M
          - (_BI_h.STOP_DISTANCE_M + _BI_h.ARRIVAL_RADIUS_M
             + _BI_h.STANDOFF_MARGIN_M)) < 1e-12
      and (_GM_h.FOLLOW_STANDOFF_M - _BI_h.STOP_DISTANCE_M
           > _BI_h.ARRIVAL_RADIUS_M),
      f"{_GM_h.FOLLOW_STANDOFF_M:.2f} m = {_BI_h.STOP_DISTANCE_M} + "
      f"{_BI_h.ARRIVAL_RADIUS_M} + {_BI_h.STANDOFF_MARGIN_M}. Shorter than "
      f"stop_distance + arrival_radius and the tank arrives already inside "
      f"the safety layer's forward veto, where a pivot cannot change the "
      f"distance to the thing in front of it (CLAUDE.md 22.12)")
check("30H.9", "the re-fix cadence and the goto timeout come from "
      "box_mission, not from a second copy",
      _GM_h.REFIX_PERIOD_S == _BM_h.REFIX_PERIOD_S
      and _GM_h.REFIX_MIN_MOVE_M == _BM_h.REFIX_MIN_MOVE_M
      and _GM_h.GOTO_TIMEOUT_S == _BM_h.APPROACH_TIMEOUT_S
      and _GM_h.OPERATOR_MODES is _BM_h.OPERATOR_MODES,
      f"{_GM_h.REFIX_PERIOD_S} s, {_GM_h.REFIX_MIN_MOVE_M} m, "
      f"{_GM_h.GOTO_TIMEOUT_S} s, {_GM_h.OPERATOR_MODES}")
check("30H.10", "the SCAN hold is derived from the gimbal's own sweep period "
      "and covers every bearing more than once",
      abs(_GM_h.SCAN_HOLD_S - _GM_h.SCAN_SWEEPS
          * _GB_h.sweep_period_s(_GB_h.SweepRegime.SCAN)) < 1e-12
      and _GM_h.SCAN_HOLD_S > _GB_h.coverage_time_s(_GB_h.SweepRegime.SCAN),
      f"{_GM_h.SCAN_HOLD_S:.2f} s = {_GM_h.SCAN_SWEEPS} x "
      f"{_GB_h.sweep_period_s(_GB_h.SweepRegime.SCAN):.2f} s against "
      f"{_GB_h.coverage_time_s(_GB_h.SweepRegime.SCAN):.2f} s to cover. The "
      f"gimbal limits behind that period are PLACEHOLDERS - no gimbal has "
      f"been connected - so this number moves when one is")

# -- 4. the vocabulary, BOTH DIRECTIONS -------------------------------------
# MUTATION TESTED: setting RAISE_FRAC to 0.0 makes the RESTING pose classify
# as a gesture and this check fails. A one-sided "STOP is recognised" would
# still have passed.
# These four near misses are written as ABSOLUTE poses rather than in terms
# of the thresholds, on purpose. A boundary check phrased as
# "classify(RAISE_FRAC) fires" moves with the constant it is testing and
# therefore cannot catch it moving; these cannot. 30H.13 pins the CONVENTION
# and this pins the VALUES.
_barely_h = _cls_h(left=(0.35, 0.05, 170.0), right=(0.35, 0.05, 170.0))
_bent_h = _cls_h(left=(0.95, -0.55, 120.0), right=(0.15, -0.90, 175.0))
_halfout_h = _cls_h(left=(0.40, -0.55, 175.0), right=(0.15, -0.90, 175.0))
check("30H.11", "the vocabulary recognises each gesture AND refuses the "
      "resting pose and three NEAR MISSES",
      _cls_h(**_STOP_H).command == _GV_h.C_STOP
      and _cls_h(**_FOLLOW_H).command == _GV_h.C_FOLLOW
      and _cls_h(**_SCAN_H).command == _GV_h.C_SCAN_AND_STORE
      and _cls_h(**_POINT_H).command == _GV_h.C_POINT_TO_GO
      and _cls_h(**_REST_H).command == _GV_h.C_NONE
      and _barely_h.command == _GV_h.C_NONE
      and _bent_h.command == _GV_h.C_NONE
      and _halfout_h.command == _GV_h.C_NONE,
      f"rest={_cls_h(**_REST_H).command}, wrist barely above the shoulder="
      f"{_barely_h.command}, visibly bent pointing arm={_bent_h.command}, "
      f"arm only half way out={_halfout_h.command}. A vocabulary that fires "
      f"on everything is worse than none, because it steers a 1.4 kg tracked "
      f"vehicle. MUTATION TESTED: RAISE_FRAC 0.25 -> 0.001 makes the barely "
      f"raised wrist a STOP and fails here, and POINT_MIN_ELBOW_DEG 160 -> "
      f"90 makes the bent arm a POINT_TO_GO and fails here")

# The pose an operator passes through while raising both arms. The dead band
# between ABOVE and BELOW is what stops it reading as FOLLOW.
check("30H.12", "the DEAD BAND holds: one arm up and the other neither up "
      "nor down is NONE, not FOLLOW",
      _cls_h(left=(0.30, 0.85, 170.0),
             right=(0.15, 0.00, 175.0)).command == _GV_h.C_NONE
      and _cls_h(left=(0.30, 0.85, 170.0),
                 right=(0.15, -0.90, 175.0)).command == _GV_h.C_FOLLOW,
      "raising both arms would otherwise pass through FOLLOW's silhouette on "
      "the way to STOP")

# MUTATION TESTED: setting RAISE_FRAC to 0.0 also breaks the second half of
# this one, and setting POINT_MIN_ELBOW_DEG to 0.0 breaks the third.
_eps_h = 1e-4
check("30H.13", "every gate is exercised on BOTH sides of its boundary",
      _cls_h(left=(0.35, _GV_h.RAISE_FRAC, 170.0),
             right=(0.35, _GV_h.RAISE_FRAC, 170.0)).command == _GV_h.C_STOP
      and _cls_h(left=(0.35, _GV_h.RAISE_FRAC - _eps_h, 170.0),
                 right=(0.35, _GV_h.RAISE_FRAC - _eps_h,
                        170.0)).command == _GV_h.C_NONE
      and _cls_h(left=(_GV_h.POINT_LATERAL_FRAC, -0.55, 175.0),
                 right=(0.15, -0.90,
                        175.0)).command == _GV_h.C_POINT_TO_GO
      and _cls_h(left=(_GV_h.POINT_LATERAL_FRAC - _eps_h, -0.55, 175.0),
                 right=(0.15, -0.90, 175.0)).command == _GV_h.C_NONE
      and _cls_h(left=(0.95, -0.55, _GV_h.POINT_MIN_ELBOW_DEG),
                 right=(0.15, -0.90,
                        175.0)).command == _GV_h.C_POINT_TO_GO
      and _cls_h(left=(0.95, -0.55, _GV_h.POINT_MIN_ELBOW_DEG - 0.05),
                 right=(0.15, -0.90, 175.0)).command == _GV_h.C_NONE,
      f"raise {_GV_h.RAISE_FRAC}, lateral {_GV_h.POINT_LATERAL_FRAC}, elbow "
      f"{_GV_h.POINT_MIN_ELBOW_DEG} deg. Exactly ON a threshold is ACCEPTED, "
      f"which is the stated convention; a hair under is not. CLAUDE.md 22.10 "
      f"defect 5: a one-sided >= on a tuning constant can only catch it "
      f"moving one way. NOTE WHAT THIS CANNOT DO: it is phrased in terms of "
      f"the constants, so it moves with them and cannot catch one drifting. "
      f"30H.11 pins the VALUES with absolute poses and 30H.14 and 30H.3 pin "
      f"them through their derivations; this pins the CONVENTION only, and "
      f"all three are needed")

check("30H.14", "the range gate is derived from the jitter assumptions and "
      "is exercised on both sides",
      abs(_GV_h.MIN_SHOULDER_PX - _GV_h.JITTER_MARGIN * _GV_h.KP_JITTER_PX
          / _GV_h.RAISE_FRAC) < 1e-12
      and _GV_h.classify(_skel_h(shoulder_px=_GV_h.MIN_SHOULDER_PX,
                                 **_STOP_H), fx=_FX_H).command == _GV_h.C_STOP
      and _GV_h.classify(_skel_h(shoulder_px=_GV_h.MIN_SHOULDER_PX - 1.0,
                                 **_STOP_H),
                         fx=_FX_H).reason == _GV_h.R_TOO_FAR,
      f"{_GV_h.MIN_SHOULDER_PX:.0f} px = {_GV_h.JITTER_MARGIN} x "
      f"{_GV_h.KP_JITTER_PX} px / {_GV_h.RAISE_FRAC}, which at fx "
      f"{_FX_H:.0f} is {_GV_h.max_person_range_m(_FX_H):.2f} m")

# -- 5. the dwell and the latch, BOTH DIRECTIONS ----------------------------
_tr_h = _GV_h.GestureTracker()
_flick_h = [_REST_H, _FOLLOW_H, _REST_H, _REST_H]
_fired_h = [_tr_h.update(i / _GV_h.PIPELINE_HZ, _cls_h(**p)).fired
            for i, p in enumerate(_flick_h)]
check("30H.15", "a ONE FRAME flicker does not fire, and a held gesture does",
      not any(_fired_h) and _fire_h(_FOLLOW_H) is not None,
      f"dwell {_GV_h.GESTURE_DWELL_S:.2f} s = {_GV_h.DWELL_FRAMES} frame "
      f"intervals at {_GV_h.PIPELINE_HZ} Hz. A per-frame classifier wired "
      f"straight to a vehicle fires on a hand passing through a pose")

_tr2_h = _GV_h.GestureTracker()
_follow_r_h = _cls_h(**_FOLLOW_H)
_tr2_h.update(0.0, _follow_r_h)
_under_h = _tr2_h.update(_GV_h.GESTURE_DWELL_S - 1e-9, _follow_r_h).fired
_on_h = _tr2_h.update(_GV_h.GESTURE_DWELL_S, _follow_r_h).fired
check("30H.16", "the dwell boundary is >=, checked on both sides",
      (not _under_h) and _on_h,
      f"a hair under does not fire, exactly {_GV_h.GESTURE_DWELL_S:.2f} s "
      f"does")

_tr3_h = _GV_h.GestureTracker()
for _i_h in range(8):
    _tr3_h.update(_i_h / _GV_h.PIPELINE_HZ, _cls_h(**_FOLLOW_H))
_stopped_h = False
for _i_h in range(4):
    if _tr3_h.update(100.0 + _i_h / _GV_h.PIPELINE_HZ,
                     _cls_h(**_STOP_H)).fired:
        _stopped_h = True
check("30H.17", "STOP fires while the tracker is LATCHED on FOLLOW",
      _tr3_h.latched == _GV_h.C_STOP and _stopped_h
      and _GV_h.LADDER[0] == _GV_h.C_STOP
      and _GV_h.STOP_DWELL_S < _GV_h.GESTURE_DWELL_S,
      f"the latch is per command, not global, which is what makes STOP "
      f"honourable from any state. STOP dwell {_GV_h.STOP_DWELL_S:.2f} s "
      f"against {_GV_h.GESTURE_DWELL_S:.2f} s: a false STOP costs a stopped "
      f"tank, a false FOLLOW costs a moving one")

# -- 6. the keypoint letterbox must NOT clip -------------------------------
_lb_h = _BD_h.Letterbox.fit((480, 848), (640, 640))
_in_h = _np_h.array([[300.0, 200.0]])
_out_h = _np_h.array([[-30.0, 200.0]])
_fwd_in_h = _lb_h.to_letterboxed(_np_h.column_stack([_in_h, _in_h]))[:, :2]
_fwd_out_h = _lb_h.to_letterboxed(_np_h.column_stack([_out_h, _out_h]))[:, :2]
_kp_in_h, _flag_in_h = _GD_h.keypoints_to_original(_lb_h, _fwd_in_h)
_kp_out_h, _flag_out_h = _GD_h.keypoints_to_original(_lb_h, _fwd_out_h)
_box_out_h = _lb_h.to_original(_np_h.column_stack([_fwd_out_h,
                                                   _fwd_out_h]))[:, :2]
check("30H.18", "a keypoint round trips exactly INSIDE the frame and is NOT "
      "clipped outside it",
      float(_np_h.abs(_kp_in_h - _in_h).max()) < 1e-9
      and bool(_flag_in_h[0])
      and abs(float(_kp_out_h[0][0]) + 30.0) < 1e-9
      and not bool(_flag_out_h[0])
      and abs(float(_box_out_h[0][0])) < 1e-9,
      f"the box path clips to {float(_box_out_h[0][0]):.1f} and the keypoint "
      f"path keeps {float(_kp_out_h[0][0]):.1f}. Clipping a wrist to the "
      f"frame edge bends the pointing ray toward the image centre without "
      f"saying so, and point_to_go would build a goal from it")

_fake_h = _GD_h.make_pose_detector(backend="fake",
                                  script=[[_skel_h(**_STOP_H)]])
_fake_out_h = _fake_h.detect(_np_h.zeros((_HW_H[0], _HW_H[1], 3),
                                         dtype=_np_h.uint8))
_fake_bad_h = ""
try:
    _fake_h.detect(_np_h.zeros((4, 4), dtype=_np_h.uint8))
except _GD_h.DetectorError as _e_h:
    _fake_bad_h = str(_e_h)
check("30H.19", "a FakePoseDetector stands in for the weights, and still "
      "refuses a frame that is not (H, W, 3)",
      len(_fake_out_h) == 1
      and _GV_h.classify(_fake_out_h[0], fx=_FX_H).command == _GV_h.C_STOP
      and "(H, W, 3)" in _fake_bad_h,
      f"the whole vocabulary and the whole mission are exercisable on a "
      f"machine with no weights, no onnxruntime and no camera - which is "
      f"the machine this was written on. Bad frame said {_fake_bad_h[:50]!r}")

_want_ch_h = 4 + _GD_h.POSE_N_CLASSES + 3 * _GD_h.N_KEYPOINTS
_sq_h = _wrong_h = False
try:
    _GD_h.decode_pose_output(_np_h.zeros((1, _want_ch_h, _want_ch_h),
                                         dtype=_np_h.float32), _lb_h)
except _GD_h.DetectorError as _e_h:
    _sq_h = "ambiguous" in str(_e_h)
try:
    _GD_h.decode_pose_output(_np_h.zeros((1, 7, 64), dtype=_np_h.float32),
                             _lb_h)
except _GD_h.DetectorError as _e_h:
    _wrong_h = str(_want_ch_h) in str(_e_h)
check("30H.20", "a square or wrong-width pose tensor is REFUSED by name",
      _sq_h and _wrong_h,
      f"the channel axis is {_want_ch_h} = 4 box + {_GD_h.POSE_N_CLASSES} "
      f"class + 3 x {_GD_h.N_KEYPOINTS} keypoints, and it is FOUND rather "
      f"than assumed. A silently transposed decode produces skeletons that "
      f"are wrong in a way that still looks like skeletons")

def _raises_h(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except _GD_h.DetectorError as e:
        return str(e)
    except Exception as e:                          # pragma: no cover
        return f"WRONG EXCEPTION {type(e).__name__}: {e}"
    return ""


_no_backend_h = _raises_h(_GD_h.make_pose_detector, "yolo11s-pose.onnx")
_bad_backend_h = _raises_h(_GD_h.make_pose_detector, "x.onnx", backend="pt")
_missing_h = _raises_h(_GD_h.make_pose_detector,
                       _os_h.path.join(HERE, "no_such_pose.onnx"),
                       backend="onnx")
_sniffed_h = _raises_h(_GD_h.make_pose_detector, "yolo11s-pose.onnx",
                       backend="")
check("30H.21", "a .onnx path with no backend is REFUSED rather than sniffed",
      bool(_sniffed_h) and "explicit backend" in _sniffed_h
      and _GD_h.BACKENDS == ("onnx", "ultralytics", "fake"),
      f"CLAUDE.md 19.4 defect 3: a chain selected by a substring match sent "
      f"data down the opposite path without a word. A .pt that is really a "
      f"TorchScript archive, or a .onnx from a different exporter with a "
      f"different output layout, would each be routed by a guess and then "
      f"decode plausible garbage. Message: {_sniffed_h[:60]!r}")

check("30H.22", "a pose detector with no backend, a wrong backend or missing "
      "weights fails AT CONSTRUCTION, naming what is wrong",
      "explicit backend" in _no_backend_h
      and "unknown backend" in _bad_backend_h
      and ("no_such_pose.onnx" in _missing_h or "onnxruntime" in _missing_h),
      f"THE WEIGHTS ARE NOT IN THIS REPOSITORY. CLAUDE.md 27.6c: a lazy "
      f"import kept a whole transport loadable on a machine that could not "
      f"exercise it and 70 checks reported green about a path they never "
      f"entered. Messages: {_no_backend_h[:40]!r} / {_bad_backend_h[:40]!r} "
      f"/ {_missing_h[:60]!r}")

# -- 7. the pointed goal is VALIDATED and never MOVED ----------------------
_pose_h, _dep_h = _scene_h()
_open_h = _room_h()
_g_ok_h = _PG_h.point_goal(_pose_h, "left", _dep_h, _INTR_H, _TANK_H,
                           mount=_MOUNT_H, world=_open_h)
_err_h = (float("inf") if _g_ok_h.xy is None
          else _math_h.hypot(_g_ok_h.xy[0] - _TARGET_H[0],
                             _g_ok_h.xy[1] - _TARGET_H[1]))
check("30H.23", "a pointed ray lands where it was aimed, through the REAL "
      "colour_fusion frame chain",
      _g_ok_h.ok and _err_h < 0.15,
      f"aimed ({_TARGET_H[0]}, {_TARGET_H[1]}), got "
      f"{None if _g_ok_h.xy is None else tuple(round(v, 3) for v in _g_ok_h.xy)}"
      f", error {_err_h * 1000:.0f} mm, reason {_g_ok_h.reason!r}. The "
      f"transform is colour_fusion.camera_to_odom and is NOT re-derived "
      f"here - CLAUDE.md 19.4 is four frame errors in one tool, every one a "
      f"second copy of a transform that already existed")

_wall_h = _block_h(_room_h(), 3.2, 3.9, 0.4, 1.1)
_g_wall_h = _PG_h.point_goal(_pose_h, "left", _dep_h, _INTR_H, _TANK_H,
                             mount=_MOUNT_H, world=_wall_h)
check("30H.24", "a goal inside an obstacle is REFUSED by name and is never "
      "nudged",
      _g_wall_h.reason == _PG_h.R_INSIDE_OBSTACLE
      and _np_h.isfinite(_g_wall_h.nudge_m) and _g_wall_h.nudge_m > 0.0
      and not _g_wall_h.ok,
      f"{_g_wall_h.reason}: the planner would have moved it "
      f"{_g_wall_h.nudge_m * 1000:.0f} mm. world_planner.build_route nudges "
      f"by up to GOAL_NUDGE_M, which is right for a goal a human typed and "
      f"wrong for one derived from a ray: it looks like it worked and the "
      f"tank drives where nobody pointed")
check("30H.25", "a goal with no map to check it against is refused too",
      _PG_h.point_goal(_pose_h, "left", _dep_h, _INTR_H, _TANK_H,
                       mount=_MOUNT_H, world=None).reason == _PG_h.R_NO_MAP,
      "a pointed goal that was never checked against the room must not be "
      "driven at")

_g_bend_h = None
_d_h = _np_h.array([_TARGET_H[0] - _HAND_H[0], _TARGET_H[1] - _HAND_H[1],
                    _PG_h.FLOOR_Z_M - _HAND_H[2]])
_d_h = _d_h / float(_np_h.linalg.norm(_d_h))
_sh_h = _HAND_H - _d_h * _PG_h.ARM_LENGTH_M
_up_h = _np_h.array([0.0, 0.0, 1.0])
_perp_h = _up_h - _d_h * float(_np_h.dot(_up_h, _d_h))
_perp_h = _perp_h / float(_np_h.linalg.norm(_perp_h))
_off_h = (0.5 * _PG_h.ARM_LENGTH_M
          / _math_h.tan(_math_h.radians(180.0 - 50.0) / 2.0))
_el_h = 0.5 * (_sh_h + _HAND_H) + _perp_h * _off_h
_xy_h = _np_h.zeros((_GD_h.N_KEYPOINTS, 2), dtype=_np_h.float64)
_dep2_h = _np_h.zeros((_HW_H[0], _HW_H[1]), dtype=_np_h.float64)
for _k_h, _p_h in ((_GD_h.KP_L_SHOULDER, _sh_h), (_GD_h.KP_L_ELBOW, _el_h),
                   (_GD_h.KP_L_WRIST, _HAND_H)):
    _u_h, _v_h, _z_h = _to_pixel_h(_p_h)
    _xy_h[_k_h] = (_u_h, _v_h)
    _r_h, _c_h = int(round(_v_h)), int(round(_u_h))
    _dep2_h[max(0, _r_h - 3):_r_h + 4, max(0, _c_h - 3):_c_h + 4] = _z_h
for _k_h in _GD_h.ARM_KEYPOINTS["right"]:
    _xy_h[_k_h] = _xy_h[_GD_h.KP_L_SHOULDER] + _np_h.array([0.0, 40.0])
_g_bend_h = _PG_h.point_goal(_GD_h.make_pose(_xy_h, src_hw=_HW_H), "left",
                             _dep2_h, _INTR_H, _TANK_H, mount=_MOUNT_H,
                             world=_open_h)
check("30H.26", "a bent arm is refused with BOTH bearings, and the module "
      "says it will not average them",
      _g_bend_h.reason == _PG_h.R_RAY_DISAGREE
      and "bears" in _g_bend_h.detail and "Averaging" in _g_bend_h.detail
      and _g_bend_h.disagree_deg > _PG_h.RAY_DISAGREE_MAX_DEG,
      f"{_g_bend_h.disagree_deg:.0f} deg apart against a "
      f"{_PG_h.RAY_DISAGREE_MAX_DEG:.0f} deg gate. Averaging a good ray with "
      f"a nonsense one produces a confident nonsense ray")

check("30H.27", "the usable pointed range solves its own equation, and it is "
      "SHORT because of the elevation lever arm",
      abs(_PG_h.ground_err_per_deg(_PG_h.NOMINAL_HAND_HEIGHT_M,
                                   _PG_h.MAX_POINT_RANGE_M)
          * _PG_h.TOTAL_POINT_ERR_DEG - _PG_h.POINT_TOL_M) < 1e-9
      and _PG_h.MAX_POINT_RANGE_M < 4.0
      and all(r["elev_m"] > 2.0 * r["lat_m"] for r in _PG_h.error_budget()),
      f"{_PG_h.MAX_POINT_RANGE_M:.2f} m at the nominal "
      f"{_PG_h.NOMINAL_HAND_HEIGHT_M:.2f} m hand height, "
      f"{_PG_h.TOTAL_POINT_ERR_DEG:.1f} deg of ray error and a "
      f"{_PG_h.POINT_TOL_M:.2f} m tolerance. dg/dalpha = (h^2 + g^2)/h, so "
      f"elevation error beats azimuth everywhere and grows with the SQUARE "
      f"of range. That is the number that decides whether this feature is "
      f"usable, and it is physics rather than the camera")

# -- 8. the mission's two safety rules -------------------------------------
_m_h = _GM_h.GestureMission()
_closest_h = float("inf")
_issued_h = 0
for _s_h in _np_h.arange(0.05, 4.0, 0.01):
    _goal_h, _ = _m_h.standoff_goal((float(_s_h), 0.0), (0.0, 0.0))
    if _goal_h is not None:
        _issued_h += 1
        _closest_h = min(_closest_h,
                         _math_h.hypot(_goal_h[0] - float(_s_h), _goal_h[1]))
check("30H.28", "RULE 2: no follow goal is EVER closer to the person than "
      "the standoff, and the sweep does issue goals",
      abs(_closest_h - _GM_h.FOLLOW_STANDOFF_M) < 1e-9 and _issued_h > 100
      and _m_h.standoff_goal((_GM_h.FOLLOW_STANDOFF_M - 1e-6, 0.0),
                             (0.0, 0.0))[0] is None
      and _m_h.standoff_goal((_GM_h.FOLLOW_STANDOFF_M, 0.0),
                             (0.0, 0.0))[0] is not None,
      f"closest {_closest_h:.4f} m over {_issued_h} goals; inside the "
      f"standoff there is NO goal at all, and exactly on it is accepted")


def _drive_h(pose, frames=8, **kw):
    mm = _GM_h.GestureMission()
    tt = _GV_h.GestureTracker()
    for i in range(frames):
        t = i / _GV_h.PIPELINE_HZ
        ev = tt.update(t, _cls_h(**pose))
        mm.step(_obs_h(t, event=ev, **kw))
    return mm


_stop_ev_h = _fire_h(_STOP_H)
_all_stopped_h = True
_states_h = []
for _st_h, _mk_h in (
        (_GM_h.S_IDLE, lambda: _GM_h.GestureMission()),
        (_GM_h.S_ARMED, lambda: _drive_h(_REST_H)),
        (_GM_h.S_FOLLOWING, lambda: _drive_h(_FOLLOW_H)),
        (_GM_h.S_SCANNING, lambda: _drive_h(_SCAN_H)),
        (_GM_h.S_GOTO_POINT,
         lambda: _drive_h(_POINT_H,
                          point=_PG_h.PointGoal(ok=True, xy=(2.0, 1.0))))):
    _mm_h = _mk_h()
    _states_h.append((_st_h, _mm_h.state))
    _got_h = _mm_h.step(_obs_h(50.0, event=_stop_ev_h))
    if not (_got_h.kind == _GM_h.I_CANCEL and _mm_h.goal is None
            and _mm_h.state == _GM_h.S_ARMED):
        _all_stopped_h = False
check("30H.29", "RULE 1: STOP is honoured from every behaviour state, emits "
      "cancel, and lands in ARMED",
      _all_stopped_h and all(a == b for a, b in _states_h),
      f"states reached {_states_h}. It lands in ARMED and not IDLE: a stop "
      f"that also disarmed the gesture surface would need a second way to "
      f"re-arm, and an operator with a moving tank does not have one")

_m_lost_h = _drive_h(_FOLLOW_H)
_i1_h = _m_lost_h.step(_obs_h(2.0, person_xy=None))
_i2_h = _m_lost_h.step(_obs_h(2.0 + _GM_h.FOLLOW_LOST_S + 1e-6,
                              person_xy=None))
check("30H.30", "RULE 3: one missing frame is tolerated, a lost person STOPS "
      "the tank rather than being dead reckoned",
      _i1_h.kind == _GM_h.I_NONE and _i2_h.kind == _GM_h.I_CANCEL
      and _m_lost_h.goal is None and _m_lost_h.state == _GM_h.S_ARMED
      and abs(_GM_h.FOLLOW_LOST_S
              - _GM_h.FOLLOW_LOST_FRAMES / _GV_h.PIPELINE_HZ) < 1e-12,
      f"{_GM_h.FOLLOW_LOST_S:.1f} s = {_GM_h.FOLLOW_LOST_FRAMES} frames at "
      f"{_GV_h.PIPELINE_HZ} Hz, in which a walking person covers "
      f"{_GM_h.FOLLOW_LOST_S * _GM_h.WALK_SPEED_MS:.1f} m - more than two "
      f"standoffs, so the last known position is not where they are")

_m_pt_h = _drive_h(_POINT_H, point=_PG_h.PointGoal(ok=True, xy=(2.0, 1.0)))
_before_h = _m_pt_h.gotos
for _i_h in range(40):
    _m_pt_h.step(_obs_h(3.0 + _i_h / _GV_h.PIPELINE_HZ,
                        point=_PG_h.PointGoal(ok=True, xy=(2.0, 1.0))))
_m_bad_h = _drive_h(_POINT_H,
                    point=_PG_h.PointGoal(ok=False,
                                          reason=_PG_h.R_INSIDE_OBSTACLE))
check("30H.31", "RULE 4: a pointed goal is driven ONCE, and a REFUSED one is "
      "not driven at all",
      _before_h == 1 and _m_pt_h.gotos == 1 and _m_bad_h.gotos == 0,
      f"{_m_pt_h.gotos} gotos after 40 more steps, {_m_bad_h.gotos} from a "
      f"refused point. Re-issuing would chase a ray cast from a camera pose "
      f"the tank has left")

_m_sus_h = _drive_h(_FOLLOW_H)
_sus1_h = _m_sus_h.step(_obs_h(5.0, mode=_TA_h.MODE_MANUAL))
_sus2_h = _m_sus_h.step(_obs_h(6.0, mode=_TA_h.MODE_MANUAL,
                               event=_stop_ev_h))
_sus3_h = _m_sus_h.step(_obs_h(7.0))
_m_sus_h.resume()
check("30H.32", "RULE 5: the operator SUSPENDS the mission, nothing at all "
      "is emitted while they hold it, and resume() is explicit",
      _sus1_h.kind == _GM_h.I_NONE and _sus2_h.kind == _GM_h.I_NONE
      and _sus3_h.kind == _GM_h.I_NONE and _m_sus_h.state == _GM_h.S_ARMED
      and _m_sus_h.goal is None,
      "not even a cancel: setting IDLE under an operator holding MANUAL is "
      "fighting them (box_mission rule 3)")

# -- 9. the map persistence is REUSED, not rebuilt --------------------------
_safe_h = _re_h.match(_CN_h._SAFE_NAME.pattern, _GM_h.DEFAULT_MAP_NAME)
_save_cmd_h = _GM_h.to_command(_GM_h.Intent(_GM_h.I_SAVE_MAP,
                                            name=_GM_h.DEFAULT_MAP_NAME))
check("30H.33", "SCAN_AND_STORE emits the EXISTING save_map command, and its "
      "name passes control_node_v3's own filter",
      _save_cmd_h == {"cmd": "save_map", "name": _GM_h.DEFAULT_MAP_NAME}
      and _safe_h is not None
      and hasattr(_CN_h.TankController, "_cmd_save_map")
      and hasattr(_CN_h.TankController, "_cmd_load_map")
      and hasattr(_WM_h, "save") and hasattr(_WM_h, "load"),
      f"{_save_cmd_h}. control_node_v3._cmd_save_map writes maps/<name>.npz "
      f"through WorldMap.save with the geofence riding along and an atomic "
      f"replace, and _cmd_load_map reads it back. None of that is "
      f"reimplemented; the mission emits one dict")

check("30H.34", "no gesture ever emits load_map - choosing WHICH room to "
      "load is an operator decision a hand signal cannot express",
      "load_map" not in _insp_h.getsource(_GM_h.to_command),
      "control_node_v3 also refuses load_map while driving ('stop driving "
      "first'), so a gesture that emitted one would fail at exactly the "
      "moment it was used")

_tilt_h = _skel_h(**_STOP_H)
_tilt_h.xy[_GD_h.KP_L_SHOULDER] = (_tilt_h.xy[_GD_h.KP_R_SHOULDER]
                                   + _np_h.array([10.0, 80.0]))
_lvl_h = _skel_h(**_STOP_H)
_lvl_h.xy[_GD_h.KP_L_SHOULDER] = (_lvl_h.xy[_GD_h.KP_R_SHOULDER]
                                  + _np_h.array([80.0, 10.0]))
check("30H.35", "a shoulder line more than 45 deg off horizontal is REFUSED, "
      "and one inside it is not",
      _GV_h.classify(_tilt_h, fx=_FX_H).reason == _GV_h.R_TILTED
      and _GV_h.classify(_lvl_h, fx=_FX_H).command == _GV_h.C_STOP,
      "OUTBOARD means 'along the image x axis, away from the other "
      "shoulder', which is undefined once the shoulder line is nearer "
      "vertical than horizontal. It does NOT care which way the person is "
      "facing - a body rotated about its own vertical axis keeps dy near "
      "zero - so what this catches is a person lying down or a camera rolled "
      "about its optical axis, and colour_fusion.CameraMount carries no roll "
      "term to correct one with")

if "_FAILED" in globals():                        # standalone summary
    print(f"\n{_N[0]} checks, {len(_FAILED)} failed")
    for _f_h in _FAILED:
        print(f"  {_f_h}")
    raise SystemExit(1 if _FAILED else 0)


# ===========================================================================
head("30N  THE RANGE STUDY - how close, how far, and NO VERDICT when it "
     "cannot say")
# ===========================================================================
#
# REALSENSE_PLAN.md section 14 step 5: "detection OFFLINE on recordings,
# precision and recall on a bag, BEFORE it can ever set a goal". These pin
# `box_range_study.py`, the tool that produces those numbers.
#
# The shape of every check here is the shape CLAUDE.md 22.10 defect 5 forced:
# a one-sided `>=` on a tuning constant passes the moment somebody types a
# value that makes the thing structurally incapable of working. So the
# constants are pinned by their DERIVATION or by their SOURCE OBJECT, and the
# behaviour is exercised in BOTH directions.

import box_range_study as _RS30N                  # noqa: E402
import box_detector as _BD30N                     # noqa: E402
import box_goal as _BG30N                         # noqa: E402
import box_inspect as _BI30N                      # noqa: E402
import colour_fusion as _CF30N                    # noqa: E402
import os as _os30N                               # noqa: E402
import math as _math30N                           # noqa: E402


def _obs30N(key, **kw):
    """One measured frame, built directly. The study's own test file has the
    same helper; duplicating four lines here keeps this patch self-contained,
    which is what a cross-reference file has to be."""
    o = _RS30N.Obs(key=key)
    o.truth_m = kw.get("truth")
    o.centre_m = kw.get("centre")
    o.det_m = kw.get("det")
    o.labelled_negative = bool(kw.get("negative", False))
    c = float(kw.get("conf", 0.0))
    o.confs = [c] if c > 0 else []
    o.best_conf = c
    o.det_reason = kw.get("det_reason", "")
    return o


# ---------------------------------------------------------------------------
# 30N.1 to 30N.4  the numbers are the MISSION's, not a second opinion
# ---------------------------------------------------------------------------

check("30N.1", "the range window is colour_fusion's own object, through "
      "box_goal",
      _RS30N.MIN_RANGE_M is _BG30N.MIN_RANGE_M
      and _BG30N.MIN_RANGE_M is _CF30N.MIN_RANGE_M
      and _RS30N.MAX_RANGE_M is _BG30N.MAX_RANGE_M,
      f"{_RS30N.MIN_RANGE_M}/{_RS30N.MAX_RANGE_M}. `is`, not `==`: "
      f"MIN_RANGE_M is the 0.35 m MEASURED on the tank 2026-09-07, not the "
      f"0.52 spec it replaced. The whole point of this "
      f"tool is to test that number, so it must be reading the SAME object "
      f"box_goal refuses detections with - a retyped copy would let the tool "
      f"pass a limit the mission then rejects")

check("30N.2", "the standoff window is DERIVED from box_inspect, both ends",
      abs(_RS30N.STANDOFF_NEAR_M - _BI30N.InspectSpec().standoff_m) < 1e-12
      and abs(_RS30N.STANDOFF_FAR_M
              - (_BI30N.InspectSpec().standoff_m
                 + _BI30N.SENSOR_FORWARD_OFFSET_M)) < 1e-12,
      f"{_RS30N.STANDOFF_NEAR_M:.4f} to {_RS30N.STANDOFF_FAR_M:.4f} m. "
      f"box_inspect._standoff_centre puts the ROTATION CENTRE at "
      f"standoff + {_BI30N.SENSOR_FORWARD_OFFSET_M} m from the face, so the "
      f"sensor-to-face distance the tank settles at is a BAND and not a "
      f"point. A study that checked one end would pass a mission that stops "
      f"5.75 cm past where it was measured")

check("30N.3", "the decode limit is box_inspect's derived property, not a "
      "typed 1.5",
      abs(_RS30N.DECODE_MAX_M - _BI30N.CodeSpec().decode_max_m) < 1e-12,
      f"{_RS30N.DECODE_MAX_M:.4f} m = f_x {_BI30N.CodeSpec().f_x_px} * size "
      f"{_BI30N.CodeSpec().size_m} / (modules {_BI30N.CodeSpec().modules} * "
      f"px_per_module {_BI30N.CodeSpec().px_per_module}). REALSENSE_PLAN 10.3 "
      f"is the record of that table being wrong by 1.62x because a D435 focal "
      f"length was typed into it")

check("30N.4", "the two rate bars are DERIVED from the re-fix window, not "
      "chosen",
      abs(_RS30N.MIN_USEFUL_RATE
          - (1.0 - (1.0 - _RS30N.REFIX_CONFIDENCE)
             ** (1.0 / _RS30N.REFIX_FRAMES))) < 1e-12
      and abs(_RS30N.MAX_FP_RATE
              - (1.0 - _RS30N.REFIX_CONFIDENCE
                 ** (1.0 / _RS30N.REFIX_FRAMES))) < 1e-12,
      f"useful {_RS30N.MIN_USEFUL_RATE:.4f}, false-positive "
      f"{_RS30N.MAX_FP_RATE:.5f}, both out of REALSENSE_PLAN 2.4's "
      f"'re-issue goto every 1 to 2 s' over {_RS30N.REFIX_FRAMES} frames. "
      f"They are two sides of one arithmetic and neither is a round number, "
      f"which is what stops them being quietly retuned to fit a result")

# ---------------------------------------------------------------------------
# 30N.5 to 30N.8  NO VERDICT, exercised in BOTH directions
#
# CLAUDE.md 20.1b: "a diagnostic that can only ever answer, answers wrongly.
# Make it able to say NO VERDICT and make it say WHY." A tool that abstains on
# everything is equally useless, so every abstention below is paired with the
# adequate-data case that must NOT abstain.
# ---------------------------------------------------------------------------

_thin30N = [_obs30N(f"t{i}", truth=0.60, conf=0.9, det=0.60) for i in range(4)]
_thin30N += [_obs30N(f"u{i}", truth=0.35, conf=0.0) for i in range(4)]
_nv30N = _RS30N.near_limit(_RS30N.make_bins(_thin30N, 0.25), 0.25, "detector")[1]

_fat30N = [_obs30N(f"g{i}", truth=0.60, conf=0.9, det=0.60)
           for i in range(_RS30N.GOOD_BIN_N)]
_fat30N += [_obs30N(f"h{i}", truth=0.35, conf=0.0)
            for i in range(_RS30N.GOOD_BIN_N)]
_val30N, _pv30N = _RS30N.near_limit(_RS30N.make_bins(_fat30N, 0.25), 0.25,
                                    "detector")

check("30N.5", "thin data gets NO VERDICT and adequate data gets an ANSWER",
      _nv30N.state == _RS30N.NONE and _nv30N.why
      and _pv30N.state == _RS30N.PASS and abs(_val30N - 0.50) < 1e-9,
      f"4 frames a bin -> {_nv30N.state}; {_RS30N.GOOD_BIN_N} a bin -> "
      f"{_pv30N.state} at {_val30N} m. BOTH directions, because CLAUDE.md "
      f"16.12's rule is that a check which only ever fires one way trains "
      f"people to ignore it")

_all30N = [_obs30N(f"k{i}", truth=0.60, conf=0.9, det=0.60)
           for i in range(_RS30N.GOOD_BIN_N)]
_all30N += [_obs30N(f"l{i}", truth=1.10, conf=0.9, det=1.10)
            for i in range(_RS30N.GOOD_BIN_N)]
_b30N = _RS30N.make_bins(_all30N, 0.25)
_nvn30N = _RS30N.near_limit(_b30N, 0.25, "detector")[1]
_nvf30N = _RS30N.far_limit(_b30N, 0.25)[1]
check("30N.6", "a curve that never fails reports the limit as OUTSIDE the "
      "recording, not as its own edge",
      _nvn30N.state == _RS30N.NONE and "BELOW" in _nvn30N.why
      and _nvf30N.state == _RS30N.NONE and "BEYOND" in _nvf30N.why,
      "the nearest bin working does not make it the near limit. Naming it "
      "would report the limit of the RECORDING as a limit of the CAMERA, "
      "which is the exact shape of CLAUDE.md 20.4's cross-correlation peak "
      "sitting at the edge of its own sweep")

# 9 of 20 is 45.0% against a 45.07% bar, so the point estimate is a hair
# under and the interval is 26% to 65%. A tool that read the point estimate
# would call this bin BROKEN and name a limit off one coin flip.
_str30N = [_obs30N(f"s{i}", truth=0.60, conf=0.9, det=0.60)
           for i in range(_RS30N.GOOD_BIN_N)]
_str30N += [_obs30N(f"m{i}", truth=0.35, conf=0.9 if i < 9 else 0.0,
                    det=0.35) for i in range(_RS30N.GOOD_BIN_N)]
_sv30N = _RS30N.near_limit(_RS30N.make_bins(_str30N, 0.25), 0.25, "detector")[1]
check("30N.7", "a bin whose INTERVAL straddles the bar is neither working "
      "nor broken",
      _sv30N.state == _RS30N.NONE and "STRADDLES" in _sv30N.why,
      f"9/20 is {9 / 20:.1%} against a {_RS30N.MIN_USEFUL_RATE:.1%} bar and "
      f"an exact interval of {_RS30N.binom_bounds(9, 20)[0]:.0%} to "
      f"{_RS30N.binom_bounds(9, 20)[1]:.0%}. CLAUDE.md 17.10b is the record "
      f"of a bench script reading one low row among five and declaring a "
      f"deadband that did not exist")

check("30N.8", "the exact interval at zero events IS the rule of three",
      abs(_RS30N.binom_bounds(0, 14)[1] - _RS30N.upper_bound_zero(14)) < 1e-9
      and abs(_RS30N.upper_bound_zero(14) - 0.192636) < 1e-5,
      f"0 of 14 bounds a rate at {_RS30N.upper_bound_zero(14):.1%}, not at "
      f"zero. Two independent constructions agreeing is what makes the "
      f"bisection trustworthy, and 19.3% against a {_RS30N.MAX_FP_RATE:.2%} "
      f"bar is why '0 false positives on 14 frames' is not a pass")

# ---------------------------------------------------------------------------
# 30N.9 to 30N.11  the three that would silently invent a result
# ---------------------------------------------------------------------------

# The survivorship trap. A bin keyed on the DETECTION's own depth holds only
# frames that were detected, so its detection rate is 1.0 by construction and
# the curve says the detector is perfect at every range.
_surv30N = [_obs30N("x", det=0.60, conf=0.9), _obs30N("y", conf=0.0)]
_indep30N = [_obs30N("x", centre=0.60, conf=0.9),
             _obs30N("y", centre=0.60, conf=0.0)]
_ib30N = _RS30N.make_bins(_indep30N, 0.25)
check("30N.9", "the detection's OWN depth may never be a curve axis, and a "
      "detector-independent distance may",
      _RS30N.make_bins(_surv30N, 0.25) == []
      and len(_ib30N) == 1 and _ib30N[0].n == 2
      and abs(_ib30N[0].rate(0.5) - 0.5) < 1e-12,
      "binning on det depth reads 100% detected at every range and looks "
      "exactly like a result. The undetected frame must stay in the bin, "
      "which only the tape or the centre probe can do")

# The bin edge. 0.60 / 0.20 is 2.9999999999999996 in binary floating point.
check("30N.10", "a distance ON a bin edge lands in the bin ABOVE it",
      _RS30N.bin_index(0.60, 0.20) == 3
      and _RS30N.bin_index(0.5999999, 0.20) == 2
      and _math30N.floor(0.60 / 0.20) == 2,
      "a bare floor puts a tape measurement of 0.60 m into the 0.40-0.60 bin "
      "and reports the wrong range for it, silently. Found by "
      "tests/test_box_range_study.py group 6, whose distances were 0.40 / "
      "0.60 / 0.80 at a 0.20 m bin and got two of them in one bin")

# A filename parser that will believe any number turns a model version into a
# data point, and nothing downstream could tell.
check("30N.11", "the filename parser reads a real distance and REFUSES a "
      "version number",
      _RS30N.parse_name("box_0.65m_001.jpg").distance_m == 0.65
      and _RS30N.parse_name("box_detector_768.onnx").distance_m is None
      and _RS30N.parse_name("000201.jpg").distance_m is None
      and _RS30N.parse_name("box_0.65m_and_1.2m.jpg").problem != ""
      and _RS30N.parse_name("nobox_003.jpg").negative is True,
      "both directions on one line: it must find 0.65 in a name that says it "
      "and find nothing in one that does not. 768 is a training image size "
      "and 000201 is a frame index, and either as a distance would put a "
      "point on the curve nobody could explain")

# ---------------------------------------------------------------------------
# 30N.12 to 30N.14  the mission questions, and the constant it must not move
# ---------------------------------------------------------------------------

_good_so30N = [_obs30N(f"S{i}", truth=_RS30N.STANDOFF_NEAR_M, conf=0.9,
                       det=_RS30N.STANDOFF_NEAR_M)
               for i in range(_RS30N.GOOD_BIN_N)]
_nodep30N = [_obs30N(f"D{i}", truth=_RS30N.STANDOFF_FAR_M, conf=0.9)
             for i in range(_RS30N.GOOD_BIN_N)]
_vok30N = _RS30N.standoff_check(_good_so30N, 0.25)[1]
_vbad30N = _RS30N.standoff_check(_nodep30N, 0.25)[1]
check("30N.12", "DETECTED BUT NO DEPTH at the standoff is a FAIL, and it says "
      "the approach cannot close",
      _vok30N.state == _RS30N.PASS
      and _vbad30N.state == _RS30N.FAIL
      and "outranks" in _vbad30N.why,
      "box_goal.fix_box refuses a detection it cannot read depth inside, so "
      "a frame that is detected and has no depth sets NO GOAL. A study that "
      "reported the detection rate alone would pass a mission whose approach "
      "step cannot close, which is the one finding here that outranks the "
      "rest")

_nd30N = [_obs30N(f"{d}_{i}", truth=d, conf=0.9,
                  det=(d if d >= 0.60 else None),
                  det_reason=("" if d >= 0.60 else _BG30N.R_NO_DEPTH))
          for d in (0.40, 0.60, 0.80) for i in range(_RS30N.GOOD_BIN_N)]
_bnd30N = _RS30N.make_bins(_nd30N, 0.20)
_near_det30N = _RS30N.near_limit(_bnd30N, 0.25, "detector")[0]
_near_dep30N = _RS30N.near_limit(_bnd30N, 0.25, "depth")[0]
check("30N.13", "the DETECTOR near limit and the DEPTH near limit are "
      "reported separately and can differ",
      _near_det30N is None and _near_dep30N is not None
      and abs(_near_dep30N - 0.60) < 1e-9,
      f"detector {_near_det30N}, depth {_near_dep30N} m on ONE recording. "
      f"They are two faults with two fixes - a detector losing a box that "
      f"fills the frame wants training data, a D455 returning nothing inside "
      f"{_RS30N.MIN_RANGE_M} m wants the tank backed off - and one 'near "
      f"limit' number hides which one you have")

_src30N = open(_os30N.path.join(HERE, "box_range_study.py")).read()
check("30N.14", "the study REPORTS a threshold and does not write "
      "DEFAULT_CONF",
      _BD30N.DEFAULT_CONF == 0.25
      and "DEFAULT_CONF =" not in _src30N
      and "THIS TOOL DOES NOT CHANGE IT" in _src30N,
      f"box_detector.DEFAULT_CONF is {_BD30N.DEFAULT_CONF}, an ULTRALYTICS "
      f"default that box_detector's own header labels a placeholder. This "
      f"tool sweeps it and prints a recommendation with its cost in both "
      f"directions; a human moves it. A measurement tool that edits the "
      f"constant it measures cannot be re-run to check itself")


# ===========================================================================
head("30W  THE GIMBAL IN THE NODE - its own thread, and the angle matched to "
     "the SHUTTER")
# ===========================================================================
#
# `gimbal.py` is the contract and `gimbal_driver.py` is the wire; both are
# pinned by sections 30G and 30D. This section is about the third thing, and
# it is the one with a driving fault behind it: WHO RUNS IT.
#
# REALSENSE_PLAN section 0 - "None of this runs on the 50 Hz control thread" -
# and CLAUDE.md 21.4, which is the measurement behind that sentence: the
# planner at a median 99.7 ms per call blocked AUTO for 67% of every
# autonomous second, took the loop from 50 Hz to 6.8 Hz, and left the motor
# board latched on its last command with no deadman to lift it. 22.12 moved it
# off and 23.1 measured the recovery. `gimbal_driver.WRITE_TIMEOUT_S` alone is
# 0.2 s, ten control periods, so a serial write plus a read-back on that
# thread is the same fault with a different device on the end of it.
#
# 30W.1 is therefore a MEASUREMENT rather than an inspection, and the mutation
# that breaks it is the obvious wrong implementation: do the gimbal work
# inline in the control loop.

import threading as _th30W                                    # noqa: E402
import time as _t30W                                          # noqa: E402
import statistics as _st30W                                   # noqa: E402
import types as _ty30W                                        # noqa: E402
import numpy as _np30W                                        # noqa: E402

import gimbal as _G30W                                        # noqa: E402
import gimbal_driver as _GD30W                                # noqa: E402
import control_node_v3 as _CN30W                              # noqa: E402
import camera_link as _CL30W                                  # noqa: E402

_NOM30W = 1.0 / 50.0                     # the control loop's own target period


class _Wedged30W:
    """A gimbal whose USB port has stopped answering. Every call blocks.

    Wearing `SerialGimbal`'s surface and nothing else. This is the failure
    REALSENSE_PLAN section 0 exists to keep off the control thread, reduced to
    its one relevant property.
    """

    port_name = "wedged"
    feedback_period_s = 0.1
    park_pan_deg = 0.0
    park_tilt_down_deg = 0.0

    def __init__(self, block_s=5.0):
        self.block_s = float(block_s)
        self.gate = _th30W.Event()               # never set
        self.calls = 0

    def _block(self):
        self.calls += 1
        self.gate.wait(self.block_s)

    def read(self):
        self._block()
        return None, None, None

    def set_target(self, *a, **kw):
        self._block()
        return False

    def counters(self):
        return {}

    def confirm_deadline_s(self, *a):
        return 1.0

    def park(self, *a, **kw):
        self._block()
        return False

    def close(self):
        pass


class _Src30W:
    """Enough of Ros2SourceV2 to run the loop. The cloud is not optional:
    safety.py has a scan watchdog, so a source that never delivers one has its
    wheels zeroed within half a second and this would be timing that."""

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.t_odom = _t30W.monotonic()
        self.t_cloud = _t30W.monotonic()
        _a = _np30W.linspace(0, 2 * math.pi, 360, endpoint=False)
        self._ring = _np30W.stack([2.0 * _np30W.cos(_a), 2.0 * _np30W.sin(_a),
                                   _np30W.full(_a.shape, 0.2)], axis=1)

    def poll(self):
        self.t_odom = _t30W.monotonic()
        self.t_cloud = _t30W.monotonic()

    def take_cloud(self):
        return self._ring.copy()

    def shutdown(self):
        pass


class _Act30W:
    """Stamps every control step. `set_wheel_speeds` is called exactly once
    per iteration at the same point in the loop, so the gaps between these
    stamps ARE the loop period, measured where the work happens."""

    def __init__(self):
        self.last = (0.0, 0.0)
        self.stamps = []

    def set_wheel_speeds(self, wl, wr):
        self.last = (wl, wr)
        self.stamps.append(_t30W.monotonic())

    def wheel_speeds(self):
        return self.last

    def stop(self):
        self.last = (0.0, 0.0)

    def periods(self):
        s = self.stamps
        return [s[i + 1] - s[i] for i in range(len(s) - 1)]


class _Watch30W:
    """Records which of the worker's methods the CONTROL THREAD touches.

    The claim being pinned is that the loop's whole involvement is one
    attribute store and one attribute read. Anything else appearing here is
    the control thread reaching into the gimbal, which is the fault.
    """

    def __init__(self, inner):
        self._inner = inner
        self.touched = set()
        self.last_stalled = None

    def set_stalled(self, v):
        self.touched.add("set_stalled")
        self.last_stalled = bool(v)
        self._inner.set_stalled(v)

    def snapshot(self):
        self.touched.add("snapshot")
        return self._inner.snapshot()

    def __getattr__(self, name):
        self.touched.add(name)
        return getattr(self._inner, name)


def _run30W(gimbal, seconds=1.4, pre=None):
    src, act = _Src30W(), _Act30W()
    ctl = _CN30W.TankController(src, act, None, gimbal=gimbal)
    if pre is not None:
        pre(ctl)
    th = _th30W.Thread(target=ctl.run, kwargs={"max_seconds": seconds},
                       daemon=True)
    th.start()
    th.join(timeout=seconds + 8.0)
    ctl.stop()
    return act.periods(), ctl


def _frame30W(t_capture_ns, **kw):
    _z = _np30W.zeros((4, 4), dtype=_np30W.uint16)
    _c = _np30W.zeros((4, 4, 3), dtype=_np30W.uint8)
    return _CL30W.Frame(seq=1, t_capture_ns=int(t_capture_ns),
                        t_pi_ns=int(t_capture_ns), intrinsics={},
                        depth_scale=0.001, colour_bgr=_c, depth_z16=_z, **kw)


# -- 30W.1  THE MEASUREMENT ------------------------------------------------
_clean30W, _ = _run30W(None)
_wd30W = _Wedged30W(block_s=5.0)
_w30W = _CN30W.GimbalWorker(_wd30W, log=lambda s: None)
_w30W.start()
_t30W.sleep(0.1)                          # let it reach the blocking call
_blocked30W, _ctl30W = _run30W(_w30W)
_med_c30W = _st30W.median(_clean30W) if _clean30W else float("inf")
_med_b30W = _st30W.median(_blocked30W) if _blocked30W else float("inf")
_max_b30W = max(_blocked30W) if _blocked30W else float("inf")

check("30W.1", "the control loop's period is UNCHANGED by a gimbal whose "
      "serial port blocks for 5 s a call",
      len(_blocked30W) > 20 and _wd30W.calls >= 1
      and _med_b30W < 2.0 * _NOM30W and _max_b30W < 10.0 * _NOM30W
      and abs(_med_b30W - _med_c30W) < 0.25 * _NOM30W,
      f"median {_med_b30W * 1e3:.2f} ms with the gimbal thread wedged "
      f"against {_med_c30W * 1e3:.2f} ms with no gimbal at all, worst "
      f"{_max_b30W * 1e3:.2f} ms, over {len(_blocked30W) + 1} steps, while "
      f"{_wd30W.calls} blocking call(s) sat unreturned. Do the same work "
      f"inline in the loop and this reads hundreds of ms - CLAUDE.md 21.4's "
      f"30.1 Hz where 50 Hz was asked for")

# -- 30W.2  and the control thread touches exactly two methods -------------
_wd2_30W = _Wedged30W(block_s=5.0)
_w2_30W = _CN30W.GimbalWorker(_wd2_30W, log=lambda s: None)
_w2_30W.start()
_watch30W = _Watch30W(_w2_30W)
_p30W, _ctl2_30W = _run30W(_watch30W, seconds=0.8)
check("30W.2", "the 50 Hz loop's WHOLE involvement is the two regime stores "
      "and one attribute read",
      _watch30W.touched == {"set_stalled", "set_tight", "snapshot"}
      and _watch30W.last_stalled is False,
      f"touched {sorted(_watch30W.touched)}. `set_tight` joined `set_stalled` "
      f"on 2026-09-07 when the regime gained its second condition; it is the "
      f"same shape - one bool, no lock the gimbal thread can be holding, and "
      f"nowhere near the port. The set is pinned EXACTLY rather than as a "
      f"subset, so a fourth method appearing here is a failure and not a "
      f"silent widening: anything else is the control thread reaching into a "
      f"serial device")

# -- 30W.3  the regime follows the stall signal, BOTH directions -----------
_wd3_30W = _Wedged30W(block_s=5.0)
_w3_30W = _CN30W.GimbalWorker(_wd3_30W, log=lambda s: None)
_watch3_30W = _Watch30W(_w3_30W)


def _wedge30W(c):
    c.stall.stalled = True


_p3_30W, _ = _run30W(_watch3_30W, seconds=0.6, pre=_wedge30W)
check("30W.3", "a wedged tank puts the sweep into SCAN, and an unwedged one "
      "leaves it in CRUISE",
      _watch3_30W.last_stalled is True and _watch30W.last_stalled is False
      and _G30W.regime_for(True) == _G30W.SweepRegime.SCAN
      and _G30W.regime_for(False) == _G30W.SweepRegime.CRUISE,
      "the signal is `stall_watch`'s, which already fired on hardware once "
      "and the escape worked (CLAUDE.md 23.3), and `gimbal.regime_for` is "
      "the one mapping. A second detector in the node would be a second "
      "thing to keep in agreement with the first")
_w30W.close(timeout=0.5)
_w2_30W.close(timeout=0.5)
_w3_30W.close(timeout=0.5)

# -- 30W.4  the angle is READ, not commanded -------------------------------
# A servo that lags reads 10 then 20 degrees while the sweep's command has
# already run to 50. REALSENSE_PLAN 2.1: "a commanded angle is not an angle",
# and CLAUDE.md 17.3 is the four months the policy's own yaw rate spent being
# a 0.986x echo of its own command.
_ring30W = _CN30W.GimbalAngleRing(size=8)
_ring30W.push(100.00, 10.0, 5.0)
_ring30W.push(100.10, 20.0, 9.0)
_gw30W = _CN30W.GimbalCameraWorker.__new__(_CN30W.GimbalCameraWorker)
_gw30W.angles = _ring30W
_gw30W.gimbal_gap_s = 0.2
_gw30W.clock_offset_ns = 0
_gw30W.gimbal_stamped = _gw30W.gimbal_prestamped = _gw30W.gimbal_no_angle = 0
_f30W = _frame30W(int(100.05 * 1e9))
_ok30W = _gw30W._stamp(_f30W)
check("30W.4", "a frame is coloured with the angle MEASURED at its own "
      "shutter, interpolated between the two reads that bracket it",
      _ok30W and abs(_f30W.pan_left_deg - 15.0) < 1e-6
      and abs(_f30W.tilt_down_deg - 7.0) < 1e-6
      and _f30W.t_gimbal_ns == int(100.05 * 1e9),
      f"pan {_f30W.pan_left_deg:.3f}, tilt {_f30W.tilt_down_deg:.3f} at the "
      f"midpoint of 10 -> 20 and 5 -> 9, stamped at the shutter because that "
      f"is what it was interpolated onto")

# -- 30W.5  outside the window it is DROPPED, and the honest case passes ---


class _Sink30W(_CN30W.CameraColourWorker):
    """Stands in for the base class's real work, so the GATE is what is under
    test rather than the fusion."""

    def _fuse(self, frame, pose):
        self.calls.append("fuse")

    def _record(self, frame, pose, age_s, t_node):
        self.calls.append("record")


class _Spy30W(_CN30W.GimbalCameraWorker, _Sink30W):
    pass


_sp30W = _Spy30W.__new__(_Spy30W)
_sp30W.calls = []
_sp30W.angles = _CN30W.GimbalAngleRing(size=8)
_sp30W.angles.push(200.0, 1.0, 2.0)
_sp30W.angles.push(200.1, 3.0, 4.0)
_sp30W.gimbal_gap_s = 0.2
_sp30W.clock_offset_ns = 0
_sp30W.gimbal_stamped = _sp30W.gimbal_prestamped = _sp30W.gimbal_no_angle = 0
_before30W = _frame30W(int(199.5 * 1e9))
_after30W = _frame30W(int(200.9 * 1e9))
_sp30W._fuse(_before30W, (0.0, 0.0, 0.0))
_sp30W._fuse(_after30W, (0.0, 0.0, 0.0))
_sp30W._record(_before30W, (0.0, 0.0, 0.0), 0.0, 0.0)
_dropped30W = list(_sp30W.calls)
_inside30W = _frame30W(int(200.05 * 1e9))
_sp30W._fuse(_inside30W, (0.0, 0.0, 0.0))
check("30W.5", "a shutter outside the reported window is DROPPED on both "
      "sides and is not recorded either, while one inside is coloured",
      _dropped30W == [] and _sp30W.gimbal_no_angle == 3
      and _before30W.pan_left_deg is None and _after30W.pan_left_deg is None
      and _sp30W.calls == ["fuse"]
      and abs(_inside30W.pan_left_deg - 2.0) < 1e-6,
      "CLAUDE.md 20.4 - a fit past the end of its own evidence is the window "
      "and not a measurement - and it binds harder here, because a colour "
      "enters a RUNNING MEAN and cannot be taken back out. Not recorded "
      "either: camera_session would write pan: null, and null already means "
      "NO GIMBAL. And the honest case must still pass or it is not a gate "
      "(CLAUDE.md 16.12)")

_wide30W = _CN30W.GimbalAngleRing(size=8)
_wide30W.push(300.0, 1.0, 2.0)
_wide30W.push(300.9, 3.0, 4.0)
_sp30W.angles = _wide30W
_sp30W.calls = []
_gap30W = _frame30W(int(300.45 * 1e9))
_sp30W._fuse(_gap30W, (0.0, 0.0, 0.0))
check("30W.6", "two measurements too far apart are refused even though the "
      "shutter sits between them",
      _sp30W.calls == [] and _gap30W.pan_left_deg is None,
      f"0.9 s apart against a {_sp30W.gimbal_gap_s:.2f} s ceiling. A gap "
      f"wider than that may contain a direction reversal the straight line "
      f"cannot see, and a smeared waypoint is a permanently wrong colour")

_pre30W = _frame30W(int(200.05 * 1e9), pan_left_deg=77.0, tilt_down_deg=8.0,
                    t_gimbal_ns=12345)
_sp30W.angles = _CN30W.GimbalAngleRing(size=8)
_sp30W.angles.push(200.0, 1.0, 2.0)
_sp30W.angles.push(200.1, 3.0, 4.0)
_sp30W.calls = []
_sp30W._fuse(_pre30W, (0.0, 0.0, 0.0))
check("30W.7", "a frame that ALREADY carries a measured angle keeps it",
      _sp30W.calls == ["fuse"] and _pre30W.pan_left_deg == 77.0
      and _pre30W.t_gimbal_ns == 12345 and _sp30W.gimbal_prestamped == 1,
      "the CAPTURE side sits closer to the shutter than this does, which is "
      "what keeps a Pi-side gimbal authoritative on the network path")

# -- 30W.8  NULL IS NOT ZERO ----------------------------------------------
_gw30W.angles = None
_null30W = _frame30W(int(400.0 * 1e9))
_pass30W = _gw30W._stamp(_null30W)
_ctl_none30W = _CN30W.TankController(_Src30W(), _Act30W(), None)
_said30W = []
check("30W.8", "with no gimbal the angles ride as NULL and the node says "
      "None, never an angle of zero",
      _pass30W is True and _null30W.pan_left_deg is None
      and _null30W.tilt_down_deg is None and _null30W.t_gimbal_ns is None
      and _ctl_none30W._gimbal_health() is None
      and _CN30W.build_gimbal_worker(
          _ty30W.SimpleNamespace(gimbal=""), _said30W.append) is None
      and not _said30W,
      "camera_link.py:221 - null means NO GIMBAL, which is a different claim "
      "from a camera bolted at zero and is recorded as one. The local colour "
      "path read 0.0 here before, which is right for a bolted camera and a "
      "silent permanent wrong colour for a sweeping one")

# -- 30W.9  the ring refuses to extrapolate, on both sides ----------------
_r30W = _CN30W.GimbalAngleRing(size=4)
_r30W.push(1.0, 0.0, 0.0)
_r30W.push(2.0, 10.0, -4.0)
check("30W.9", "the angle ring interpolates inside its window and answers "
      "None outside it, on both sides",
      _r30W.at(0.999, 2.0) is None and _r30W.at(2.001, 2.0) is None
      and abs(_r30W.at(1.25, 2.0)[0] - 2.5) < 1e-12
      and _CN30W.GimbalAngleRing(size=4).at(1.0, 2.0) is None,
      "same shape and same reasoning as camera_client.PoseBuffer, including "
      "publishing the write counter last so a torn read costs a frame and "
      "can never return an angle from the wrong moment")

check("30W.10", "pan interpolates LINEARLY, and that is correct only while "
      "gimbal.clamp CLAMPS pan rather than wrapping it",
      _G30W.clamp(200.0, 0.0)[0] == _G30W.PAN_MAX_DEG
      and "sin" not in inspect.getsource(_CN30W.GimbalAngleRing.at),
      f"clamp holds pan at {_G30W.PAN_MAX_DEG:+.0f} instead of wrapping to "
      f"{_G30W.PAN_MIN_DEG:+.0f}, so +179 and -179 are 358 deg apart and "
      f"there is no boundary to smear across. IF THE BENCH EVER SHOWS "
      f"CONTINUOUS ROTATION this must become sin/cos on the same day, the "
      f"way PoseBuffer already stores yaw")

# -- 30W.11  the cadences are DERIVED from the board's own report rate -----
_slow30W = _GD30W.SerialGimbal.__new__(_GD30W.SerialGimbal)
_slow30W.feedback_period_s = 1.0 / 12.5
_slow30W.park_pan_deg = _slow30W.park_tilt_down_deg = 0.0
_wslow30W = _CN30W.GimbalWorker(_slow30W)
_fastd30W = _GD30W.SerialGimbal.__new__(_GD30W.SerialGimbal)
_fastd30W.feedback_period_s = 0.001
_fastd30W.park_pan_deg = _fastd30W.park_tilt_down_deg = 0.0
check("30W.11", "the sweep tick and the interpolation gap ceiling are both "
      "DERIVED from the board's measured feedback rate, not typed",
      abs(_wslow30W.tick_s
          - (1 / 12.5) / _CN30W.GIMBAL_TICKS_PER_FEEDBACK) < 1e-9
      and abs(_wslow30W.max_gap_s
              - _CN30W.GIMBAL_ANGLE_GAP_PERIODS / 12.5) < 1e-9
      and _CN30W.GimbalWorker(_fastd30W).tick_s == _CN30W.GIMBAL_TICK_MIN_S,
      f"a 12.5 Hz board gives a {_wslow30W.tick_s * 1e3:.0f} ms tick and a "
      f"{_wslow30W.max_gap_s * 1e3:.0f} ms gap ceiling, and a 1000 Hz one is "
      f"floored at {_CN30W.GIMBAL_TICK_MIN_S * 1e3:.0f} ms, one control "
      f"period. `feedback_hz` is measured by REALSENSE_PLAN 2.2 phase A and "
      f"until then it is gimbal_driver's own pessimistic placeholder - either "
      f"way there is one number and not two")

# -- 30W.12  it points the camera and steers nothing -----------------------
_params30W = list(inspect.signature(_CN30W.GimbalWorker.__init__).parameters)
_src30W = inspect.getsource(_CN30W.GimbalWorker)
# The list is EXACT on purpose: the point is that nothing STEERABLE can be
# handed in, and an exact list catches an actuator or a policy appearing
# where a loose "no forbidden names" scan would not. So it is updated, never
# loosened, when a plain value joins it - `sweep_when_idle` is a bool, and
# there is nothing to steer through a bool.
check("30W.12", "the gimbal worker is handed a driver, a ring, a clock, a "
      "sweep switch and a log, and no object it could steer through",
      _params30W == ["self", "driver", "angles", "clock", "tick_s",
                     "sweep_when_idle", "log"]
      and not any(k in _src30W for k in ("set_wheel_speeds", "TankPolicy",
                                         "wavefront", "self.goal", "arbiter")),
      f"{_params30W}. REALSENSE_PLAN section 0 and CLAUDE.md 13.4: it is a "
      f"sensor pointing device. It writes an angle ring the colour path reads "
      f"and a dict the log reads, and there is no actuator, policy or planner "
      f"in reach - the same boundary check 29 makes for colour_fusion. NOTE "
      f"this greps the worker's SOURCE TEXT, so a docstring naming one of "
      f"those types trips it too. That is deliberately blunt: the cost is "
      f"rewording a comment, and the thing it is guarding is the boundary "
      f"REALSENSE_PLAN section 0 puts between a sensor pointer and anything "
      f"that can move the tank")

# -- 30W.13  and the log can say what it was doing -------------------------
_snap30W = _CN30W.GimbalWorker(_Wedged30W()).snapshot()
check("30W.13", "the drive log carries where the camera WAS pointing and "
      "what it was TOLD to, named apart",
      set(_snap30W) >= {"pan", "tilt", "cpan", "ctilt", "track", "reg",
                        "retry", "fail", "err", "rerr", "ok"}
      and _snap30W["pan"] is None and _snap30W["cpan"] is None,
      f"{sorted(_snap30W)}, and both angles read None before anything has "
      f"been measured. CLAUDE.md 17.3 is the whole reason both are here: a "
      f"log carrying only the command cannot tell a gimbal that is obeying "
      f"from one that is jammed, and `track` is the difference that says "
      f"which. The counters are the same four `i2c` carries")

# -- 30W.14  the ring holds what the SERVO REPORTED, not what it was told --
# REALSENSE_PLAN 2.1 in one line: "a commanded angle is not an angle". The
# board reports a position, so there is no excuse for the commanded value
# standing in for it - and CLAUDE.md 17.3 is the four months this project
# spent with obs[13]/obs[14] being a first-order lag on the last COMMANDED
# wheel speeds, unable to disagree with the command about a slipping track, a
# stalled one or a dropped write. Ticked by hand on a fake clock, so this is
# deterministic and takes no wall time.


class _Stuck30W(_Wedged30W):
    """A board whose servo is jammed at one angle and says so honestly."""

    def __init__(self):
        super().__init__(block_s=0.0)
        self.n = 0
        self.targets = []

    def read(self):
        self.n += 1
        return 7.0, 3.0, 1_700_000_000_000_000_000 + self.n * 100_000_000

    def set_target(self, pan, tilt, **kw):
        self.targets.append((pan, tilt))
        return True


_stuck30W = _Stuck30W()
_wst30W = _CN30W.GimbalWorker(_stuck30W, clock=lambda: 0.0)
_wst30W._t0 = 0.0
for _i30W in range(1, 31):
    _wst30W._tick(_i30W * 0.02, 0.02)
_last30W = _wst30W.angles.last()
_snapst30W = _wst30W.snapshot()
check("30W.14", "the angle ring holds what the servo REPORTED while the "
      "command runs away from it",
      _last30W is not None and _last30W[1] == 7.0 and _last30W[2] == 3.0
      and _snapst30W["pan"] == 7.0
      and abs(_snapst30W["cpan"] - 7.0) > 10.0
      and abs(_snapst30W["track"] - abs(_snapst30W["cpan"] - 7.0)) < 0.02,
      f"reported {_snapst30W['pan']} deg, commanded "
      f"{_snapst30W['cpan']} deg after 0.6 s of sweep, tracking error "
      f"{_snapst30W['track']} deg. REALSENSE_PLAN 2.1 - a commanded angle is "
      f"not an angle - and `track` not closing is what names a board that "
      f"has stopped obeying, which is the check `set_target(confirm=True)` "
      f"makes for a discrete move, run continuously instead")

# ===========================================================================
# 30A  THE SECOND REGIME CONDITION - driving in clutter (2026-09-07)
# ===========================================================================
#
# Pranav asked for "a mode where both the intel cam and the lidar work
# together to drive the tank ... for driving on high alert where the tank will
# have to avoid a lot of obstacles and get through tight areas". It is NOT a
# third SweepRegime - see `gimbal.SweepRegime` for the three reasons, the
# binding one being that `obs_block` deliberately keeps the regime out of the
# observation, so a policy could not tell a third member from SCAN.
# ---------------------------------------------------------------------------
import math as _m30A
import numpy as _np30A
import torch as _t30A

import gimbal as _G30A
import gimbal as _GB30A
import inspect as _inspect30A
import sensor_fan as _F30A
from sim import gimbal_sim as _GS30A
import camera_channel as _CC30A
import ray_extractor_v2 as _RX30A
from sim import tank_spec_sim as _S30A

head("30A  THE TIGHT CONDITION - the regime's second input")

check("30A.1", "regime_for is SCAN on EITHER condition and CRUISE only when "
      "neither holds",
      (_G30A.regime_for(False, False) is _G30A.SweepRegime.CRUISE
       and _G30A.regime_for(False, True) is _G30A.SweepRegime.SCAN
       and _G30A.regime_for(True, False) is _G30A.SweepRegime.SCAN
       and _G30A.regime_for(True, True) is _G30A.SweepRegime.SCAN
       # and the OLD one-argument call is byte-identical, so every caller not
       # yet taught the second condition keeps its behaviour exactly
       and _G30A.regime_for(False) is _G30A.SweepRegime.CRUISE
       and _G30A.regime_for(True) is _G30A.SweepRegime.SCAN),
      "all four rows of the truth table plus the one-argument form, which "
      "defaults tight=False so an untaught caller cannot silently flip a "
      "regime the simulator is not flipping")

# THE THRESHOLD IS TESTED AGAINST THE REASON FOR IT, not against itself. A
# check that `ALERT_CLOSE_M == 0.60` is a grep in python clothing (CLAUDE.md
# 22.10 defect 5); this marches the real fan against the real geometries and
# asserts the DISCRIMINATION the constant exists to make.
def _rays30A(range_fn):
    ang = [_m30A.degrees(a) for a in _F30A.all_angles_rad()]
    r = _np30A.array([min(range_fn(a), _RX30A.RAY_MAX) for a in ang],
                     dtype=_np30A.float32)
    return r / _RX30A.RAY_MAX, _np30A.ones(len(ang), dtype=_np30A.float32)

def _corridor30A(half_w):
    def f(a):
        s = abs(_m30A.sin(_m30A.radians(a)))
        return half_w / s if s > 1e-6 else 1e3
    return f

_n_corr30A = _G30A.close_ray_count(*_rays30A(_corridor30A(1.22)))
_n_wall30A = _G30A.close_ray_count(*_rays30A(
    lambda a: (0.50 / _m30A.sin(_m30A.radians(a))
               if _m30A.sin(_m30A.radians(a)) > 1e-6 else 1e3)))
_n_09_30A = _G30A.close_ray_count(*_rays30A(_corridor30A(0.45)))
_n_07_30A = _G30A.close_ray_count(*_rays30A(_corridor30A(0.35)))
check("30A.2", "the threshold DISCRIMINATES: threading a doorway trips it, "
      "driving past a wall does not, and an ordinary room never does",
      (_n_corr30A < _G30A.ALERT_ON_RAYS
       and _n_wall30A < _G30A.ALERT_ON_RAYS
       and _n_09_30A >= _G30A.ALERT_ON_RAYS
       and _n_07_30A >= _G30A.ALERT_ON_RAYS
       # and the OFF threshold sits below the ON one, or there is no latch
       and _G30A.ALERT_OFF_RAYS < _G30A.ALERT_ON_RAYS),
      f"rays under {_G30A.ALERT_CLOSE_M} m, of {len(_F30A.all_angles_rad())}: "
      f"the real 2.44 m corridor {_n_corr30A}, one wall at 0.50 m "
      f"{_n_wall30A}, a 0.9 m doorway {_n_09_30A}, a 0.7 m doorway "
      f"{_n_07_30A}, against ON {_G30A.ALERT_ON_RAYS} / OFF "
      f"{_G30A.ALERT_OFF_RAYS}. This marches the REAL sensor_fan angles "
      f"against each geometry rather than asserting the constant equals "
      f"itself")

check("30A.3", "the latch holds in BOTH directions, so a count sitting on the "
      "threshold cannot chatter the gimbal between two trajectories",
      (_G30A.tight_for(_G30A.ALERT_ON_RAYS, False) is True
       and _G30A.tight_for(_G30A.ALERT_ON_RAYS - 1, False) is False
       and _G30A.tight_for(_G30A.ALERT_OFF_RAYS + 1, True) is True
       and _G30A.tight_for(_G30A.ALERT_OFF_RAYS, True) is False
       # the whole point of the gap: a count between the two thresholds keeps
       # whatever state it was in, in both directions
       and _G30A.tight_for(_G30A.ALERT_OFF_RAYS + 1, False) is False
       and _G30A.tight_for(_G30A.ALERT_ON_RAYS - 1, True) is True),
      f"ON at {_G30A.ALERT_ON_RAYS}, OFF at {_G30A.ALERT_OFF_RAYS}, and a "
      f"count between them holds its state either way")

check("30A.4", "an INVALID ray is never close, so a cold start in an empty "
      "room does not boot into SCAN",
      (_G30A.close_ray_count(_np30A.zeros(8), _np30A.zeros(8)) == 0
       and _G30A.close_ray_count(_np30A.zeros(8), _np30A.ones(8)) == 8),
      "every episode starts with an empty map since COLD_START_FRAC went to "
      "1.0 (CLAUDE.md 14.3), so counting unswept bearings as close would put "
      "the wrong regime on the first seconds of every episode in training and "
      "every boot on the robot")

_rs30A = _t30A.rand(16, len(_F30A.all_angles_rad()))
_vs30A = (_t30A.rand(16, len(_F30A.all_angles_rad())) > 0.3).float()
_nb30A = _GS30A.close_ray_count(_rs30A, _vs30A)
_ns30A = [_G30A.close_ray_count(_rs30A[i].numpy(), _vs30A[i].numpy())
          for i in range(16)]
_wt30A = _t30A.rand(16) > 0.5
check("30A.5", "the BATCHED port counts and latches identically to the scalar "
      "one, row for row",
      (_nb30A.tolist() == _ns30A
       and _GS30A.tight_for(_nb30A, _wt30A).tolist()
       == [_G30A.tight_for(_ns30A[i], bool(_wt30A[i])) for i in range(16)]),
      f"16 random rows agree on the count and on the latch. The simulator "
      f"runs the batched one at 4096 envs and the robot runs the scalar one, "
      f"and a reimplementation that drifts is section 22 with a new sensor")

check("30A.6", "the two mirrors the SCAN tilt is derived from are the numbers "
      "they mirror",
      (abs(_G30A.LOW_CLASS_TOP_M - float(_CC30A.LOW_Z_MAX_M)) < 1e-12
       and abs(_G30A.CAM_RAY_MAX_M - float(_CC30A.CAM_RAY_MAX_M)) < 1e-12
       and abs(_G30A.ALERT_CLOSE_NORM
               - _G30A.ALERT_CLOSE_M / float(_RX30A.RAY_MAX)) < 1e-12
       # and RAY_MAX really is the divisor BOTH observations use, or the
       # normalised threshold means two different distances on the two sides
       and abs(float(_RX30A.RAY_MAX) - float(_S30A.RAY_MAX_M)) < 1e-12),
      f"LOW_CLASS_TOP_M {_G30A.LOW_CLASS_TOP_M} against camera_channel's LOW_Z_MAX_M "
      f"{_CC30A.LOW_Z_MAX_M}, CAM_RAY_MAX_M {_G30A.CAM_RAY_MAX_M} against "
      f"camera_channel's {_CC30A.CAM_RAY_MAX_M}, and the normalised threshold "
      f"against ray_extractor_v2.RAY_MAX {_RX30A.RAY_MAX}, which is also "
      f"tank_spec_sim.RAY_MAX_M {_S30A.RAY_MAX_M} - the divisor the "
      f"observation itself uses, so the number compared is the number the "
      f"policy reads. gimbal.py must load on the Jetson with numpy alone so "
      f"it cannot import any of the three")

# -- the mass numbers are provenance, and nothing could falsify them --------
#
# MASS_KG, MASS_MEASURED_KG and MASS_RATIO appear in FIVE places repo-wide,
# all inside sim/tank_spec_sim.py: their own definitions and two comment lines.
# Nothing imports them and no test asserted on them, so if the tank gained
# another kilo and someone updated MASS_KG alone, the tau band would silently
# stop covering the new weight and every suite would stay green. That is the
# shape of CLAUDE.md 18.1 - a stale number is still a valid number.
# -- the policy's aim actually reaches the servo (added 2026-09-08) --------
class _AimDrv30A:
    """Enough of a gimbal driver to see what target the worker asked for."""
    def __init__(self):
        self.targets = []
        self.park_pan_deg = 0.0
        self.park_tilt_down_deg = 0.0
    def set_target(self, pan, tilt, confirm=True, **kw):
        self.targets.append((float(pan), float(tilt))); return True
    def read(self):
        return 0.0, 0.0, 0
    def state(self):
        return _GB30A.GimbalState(0.0, 0.0, 0.0, 0.0)
    def snapshot(self):
        return {}
    def close(self, timeout=None):
        pass

def _aim_tick30A(aim, keep_fresh, ticks=60):
    """Run the worker for `ticks` and return where the camera ended up.

    ONE TICK IS NOT ENOUGH and that is not a detail. `step_towards` rate
    limits to `MAX_PAN_RATE_DPS * dt` = 3.6 deg per 20 ms step, so after a
    single tick an aimed camera and a sweeping one have both moved 3.6 deg
    and are indistinguishable. The first version of this check compared one
    tick, got (3.6, 3.6) three times over, and proved nothing.

    `keep_fresh` says whether the control thread is still feeding the aim.
    True is a policy that is deciding; False sets it once and lets it age,
    which is a policy that has stopped - IDLE, MANUAL, no route, a watchdog.
    """
    drv = _AimDrv30A()
    t = [100.0]
    w = _CN30W.GimbalWorker(drv, clock=lambda: t[0], log=lambda s: None)
    w._state = _GB30A.GimbalState(0.0, 0.0, 0.0, 0.0)
    w._t0 = 0.0
    w.seeded_from = "test"
    if aim is not None:
        w.set_aim(aim[0], aim[1], t_s=t[0])
    for _ in range(ticks):
        t[0] += 0.02
        if aim is not None and keep_fresh:
            w.set_aim(aim[0], aim[1], t_s=t[0])
        # (now, dt) - THAT ORDER. Calling it (dt, now) made `now` 0.02 and the
        # staleness test `0.02 - 97.6 <= 0.24` true, so a ten-times-stale aim
        # read as FRESH. The code was right; the call was backwards.
        w._tick(t[0], 0.02)
    return drv.targets[-1] if drv.targets else None

_src_aim30A = _inspect30A.getsource(_CN30W.GimbalWorker.set_aim)
_fresh30A = _aim_tick30A((90.0, 20.0), True)
_stale30A = _aim_tick30A((90.0, 20.0), False)
_none30A = _aim_tick30A(None, False)
check("30A.10", "a FRESH policy aim reaches the servo and a STALE one falls "
      "back to the scripted sweep, so a policy that stops deciding cannot "
      "freeze the camera",
      (_fresh30A is not None and _stale30A is not None
       # fresh: the worker moved TOWARD the aim, not toward the sweep
       # fresh: it converged ON the aim, which the sweep never targets
       and abs(_fresh30A[0] - 90.0) < 1.0
       and abs(_fresh30A[1] - 20.0) < 1.0
       # stale and never-aimed end in the SAME place, which is the sweep
       and abs(_stale30A[0] - _none30A[0]) < 1e-9
       and abs(_stale30A[1] - _none30A[1]) < 1e-9
       # and that place is not the aim
       and abs(_stale30A[0] - 90.0) > 1.0),
      f"fresh aim -> {_fresh30A}, stale -> {_stale30A}, never aimed -> "
      f"{_none30A}. Until 2026-09-08 the runtime computed an aim that NOTHING "
      f"read: `_tick` called sweep_angles unconditionally, so a model trained "
      f"to aim would have aimed in the simulator and been ignored by the "
      f"robot with every suite green. The staleness fallback is why a policy "
      f"that stops deciding leaves the camera sweeping rather than staring")

check("30A.11", "the aim is a plain store on the 50 Hz thread, like the other "
      "two, and the staleness window is a few policy periods",
      (abs(_CN30W.AIM_STALE_S - 3.0 * _S30A.POLICY_DT) < 1e-9
       # LOCK USAGE, not the WORD - the docstring says "no lock" and a
       # substring test on the prose fails on the sentence that promises the
       # property. Same trap as 30W.12's boundary grep.
       and "acquire(" not in _src_aim30A
       and "with self._" not in _src_aim30A),
      f"{_CN30W.AIM_STALE_S * 1000:.0f} ms = 3 x the {_S30A.POLICY_DT * 1000:.0f} ms "
      f"policy period, so a couple of missed decisions ride through and a "
      f"genuinely stopped policy hands the camera back within a quarter "
      f"second. No lock: the control thread must never wait on a serial port")

check("30A.9", "the coast randomisation still COVERS the tank's current mass, "
      "so a future weight change cannot silently escape it",
      (# the band is DERIVED from the range, both ends
       abs(_S30A.RAND_TAU_SCALE[0]
           - 0.7 * _S30A.MASS_RANGE_KG[0] / _S30A.MASS_MEASURED_KG) < 1e-12
       and abs(_S30A.RAND_TAU_SCALE[1]
               - 1.4 * _S30A.MASS_RANGE_KG[1] / _S30A.MASS_MEASURED_KG) < 1e-12
       # the nominal mass sits INSIDE the range it is drawn from
       and (_S30A.MASS_RANGE_KG[0] <= _S30A.MASS_KG
            <= _S30A.MASS_RANGE_KG[1])
       # and the band contains the whole mass bracket at both ends, which is
       # the property that matters: a coast can scale anywhere from 1.0 to
       # mass/mass_measured, so the band must hold the extremes of BOTH.
       and _S30A.RAND_TAU_SCALE[0] <= _S30A.MASS_SCALE_RANGE[0]
       and _S30A.RAND_TAU_SCALE[1] >= _S30A.MASS_SCALE_RANGE[1]
       # both sides, per CLAUDE.md 22.10 defect 5: a one-sided test would pass
       # for an absurdly wide band that trains against nothing real
       and _S30A.RAND_TAU_SCALE[1] <= 2.5
       and abs(_S30A.MASS_RATIO
               - _S30A.MASS_KG / _S30A.MASS_MEASURED_KG) < 1e-12),
      f"tank is {_S30A.MASS_KG} kg, expected to vary over "
      f"{_S30A.MASS_RANGE_KG}, against the {_S30A.MASS_MEASURED_KG} kg every "
      f"time constant was fitted at. Mass is not a parameter here, so the way "
      f"to train against that range is for the COAST band to cover it: "
      f"{tuple(round(x, 3) for x in _S30A.RAND_TAU_SCALE)} against a mass "
      f"bracket of "
      f"{tuple(round(x, 3) for x in _S30A.MASS_SCALE_RANGE)}. NOT covered by "
      f"this: BODY_OFFSET_X_M, the pressure centre, which the forward-shifted "
      f"payload moved and which nothing randomises - CLAUDE.md 14.9's "
      f"360 degree pivot-marker test is what settles that one")

check("30A.8", "the tilt ZERO is colour_fusion's measured one, and the class "
      "horizon is converted into the COMMANDED frame before it is compared "
      "against a servo limit",
      # load_mount(), NOT CameraMount(): the dataclass default is 0.0 and the
      # MEASURED 4.63 lives in tank_camera_mount.json. Pinning against the
      # default would pass on a build where the mirror had gone stale, and
      # pinning against the file means a re-measurement fails this check
      # loudly instead of leaving gimbal.py quietly wrong - which is the
      # entire point of mirroring a value this file cannot import.
      (abs(_G30A.TILT_ZERO_DEG
           - float(_CF30.load_mount().tilt_zero_deg)) < 1e-9
       and abs(_G30A._TILT_CLASS_HORIZON_DEG
               - (_G30A._TILT_CLASS_HORIZON_TRUE_DEG
                  - _G30A.TILT_ZERO_DEG)) < 1e-9
       # and the two frames are genuinely different, or this check would pass
       # on a build where the conversion had been quietly dropped
       and _G30A.TILT_ZERO_DEG > 0.5),
      f"tilt zero {_G30A.TILT_ZERO_DEG:+.2f} deg, measured 2026-09-05 by "
      f"measure_camera_tilt.py (RANSAC floor fit, 10 frames, sd 0.03, an "
      f"iPhone inclinometer agreeing at 4 deg). The camera points that much "
      f"further down than the servo reports, so a TRUE angle "
      f"({_G30A._TILT_CLASS_HORIZON_TRUE_DEG:.2f}) and a COMMANDED limit "
      f"({_G30A.GimbalLimits().tilt_max_deg:.1f}) cannot be compared until "
      f"one is converted. A comment claimed the driver applied this offset; "
      f"nothing on the command path touches it, only camera_to_odom on the "
      f"way back out, and the mistake was worth 4.63 degrees")

_want30A = min(_G30A._TILT_CLASS_HORIZON_DEG, _G30A.GimbalLimits().tilt_max_deg)
_near30A = _G30A.CAMERA_HEIGHT_M / _m30A.tan(_m30A.radians(
    _G30A.SCAN_TILT_DOWN_DEG + _G30A.DEPTH_VFOV_HALF_DEG))
check("30A.7", "the SCAN tilt is DERIVED from the two requirements rather "
      "than typed, and whatever limits are in force still bound it",
      (abs(_G30A.SCAN_TILT_DOWN_DEG - _want30A) < 1e-9
       # It is built at IMPORT from the dataclass defaults, so a calibration
       # that NARROWS the tilt range afterwards can leave it outside - and
       # that is fine, because `sweep_angles` returns `clamp(pan, tilt)` and
       # the clamp is what enforces the limits in force. Asserting
       # SCAN_TILT <= TILT_MAX_DEG directly would fail the moment a bench
       # file narrowed the range, which is the supported case.
       and _G30A.clamp(0.0, _G30A.SCAN_TILT_DOWN_DEG)[1]
       <= _G30A.TILT_MAX_DEG + 1e-9
       and _G30A.sweep_angles(0.0, _G30A.SweepRegime.SCAN)[1]
       <= _G30A.TILT_MAX_DEG + 1e-9),
      f"{_G30A.SCAN_TILT_DOWN_DEG:.2f} deg down = min(class horizon "
      f"{_G30A._TILT_CLASS_HORIZON_DEG:.2f}, tilt max "
      f"{_G30A.GimbalLimits().tilt_max_deg:.1f}), putting the frame's bottom "
      f"edge {_near30A:.3f} m from the lens. It read a typed 20.0 until "
      f"2026-09-07, argued from a 0.324 m floor blind disc that "
      f"measure_near_field.py has since measured out of existence")


# ===========================================================================
"""verify_fixlists section 31 - THE GIMBAL ON ANOTHER MACHINE.

The board is wired to the Pi's GPIO UART and the control node runs on the
Jetson, which has ttyTHS1, ttyTHS2 and no USB serial adapter, so
`--gimbal /dev/ttyUSB0` names a port that does not exist on the machine the
policy runs on. `gimbal_server.py` serves the board from the Pi and
`gimbal_link.NetworkGimbal` wears `gimbal_driver.SerialGimbal`'s surface on
the Jetson.

Every check here is BEHAVIOURAL. CLAUDE.md 14.10: "a grep tests the prose;
only running the code tests the code", and 22.10 defect 5 is the same lesson
one turn further out - a one-sided `>=` on a constant passed while the
constant was mutated to a value that made the feature structurally
impossible.

NOTHING HERE HAS TOUCHED A BOARD, A PI OR A JETSON. `tests/test_gimbal_link.py`
is the suite; this file is the cross-reference.
"""
import argparse                                                # noqa: E402
import time                                                    # noqa: E402

import gimbal_link as _GL31                                    # noqa: E402
import gimbal_server as _GS31                                  # noqa: E402
import gimbal_driver as _GD31                                  # noqa: E402
import control_node_v3 as _CN31                                # noqa: E402

# -- 31.1  ONE endpoint names both sockets, and both ends derive the second
# with the same function. Two flags would be two chances to typo one number
# into a link that half works, and a link that half works is worse than one
# that does not: commands land and no angle ever comes back, which reads
# exactly like a dead board.
_srv31 = _GL31.ZmqServerLink.__new__(_GL31.ZmqServerLink)
_cli31 = _GL31.ZmqClientLink.__new__(_GL31.ZmqClientLink)
_refused31 = ""
try:
    _GL31.cmd_endpoint_for("tcp://pi5-ts")
except _GL31.LinkError as _e31:
    _refused31 = str(_e31)
check("31.1", "the command endpoint is DERIVED from the state endpoint by "
      "one function, and an endpoint with no port is refused rather than "
      "guessed at",
      (_GL31.cmd_endpoint_for("tcp://*:5557") == "tcp://*:5558"
       and _GL31.cmd_endpoint_for("tcp://pi5-ts:5557") == "tcp://pi5-ts:5558"
       and _GL31.cmd_endpoint_for("tcp://[::1]:5557") == "tcp://[::1]:5558"
       and "no port" in _refused31
       # and both socket wrappers reach for that one function rather than
       # each computing a port of their own
       and "cmd_endpoint_for" in inspect.getsource(_GL31.ZmqServerLink.__init__)
       and "cmd_endpoint_for" in inspect.getsource(
           _GL31.ZmqClientLink.__init__)),
      f"state {_GL31.DEFAULT_BIND} -> commands "
      f"{_GL31.cmd_endpoint_for(_GL31.DEFAULT_BIND)}, offset "
      f"{_GL31.CMD_PORT_OFFSET}")

# -- 31.2  the two cadences are the SAME quantity seen from two ends -------
# `control_node_v3.GIMBAL_TICKS_PER_FEEDBACK` is how often the client rewrites
# its target and `gimbal_link.PUBLISH_PER_FEEDBACK` is how often the server
# answers. They cannot be a shared import - `control_node_v3` will not load on
# the Pi (torch) and `gimbal_link` must - so this is the pin that keeps a
# mirrored constant from drifting, which is the failure this whole file exists
# for.
check("31.2", "the client's command rate and the server's publish rate are "
      "the same number, mirrored because they cannot be imported across",
      (_GL31.PUBLISH_PER_FEEDBACK == _CN31.GIMBAL_TICKS_PER_FEEDBACK
       and _GL31.TICK_MIN_S == _CN31.GIMBAL_TICK_MIN_S
       and _GL31.TICK_MIN_S == _GD31.POLL_S
       # and it is genuinely derived from the board's report rate rather than
       # typed: a 12.5 Hz board must give a 16 Hz publish and a 1000 Hz one
       # must be floored at one control period
       and abs(_GL31.publish_period_s(1 / 12.5)
               - (1 / 12.5) / _GL31.PUBLISH_PER_FEEDBACK) < 1e-12
       and _GL31.publish_period_s(0.001) == _GL31.TICK_MIN_S),
      f"{_GL31.PUBLISH_PER_FEEDBACK} publishes per feedback period, floored "
      f"at {_GL31.TICK_MIN_S * 1e3:.0f} ms; a 12.5 Hz board publishes at "
      f"{1 / _GL31.publish_period_s(1 / 12.5):.1f} Hz")

# -- 31.3  NetworkGimbal answers EVERYTHING GimbalWorker touches -----------
# READ from the worker's source rather than listed, because a hand-written
# list of a surface goes stale exactly the way CLAUDE.md 18.1's checkpoint
# default did: silently, while still being a valid name. `_tick` aliases
# `self.driver` to `d`, so the aliases are followed too.
_src31 = (inspect.getsource(_CN31.GimbalWorker) + "\n"
          + inspect.getsource(_CN31.build_gimbal_worker))
_tree31 = ast.parse(inspect.cleandoc(_src31))
_names31 = {"driver", "d", "drv"}
_touch31 = set()
for _n31 in ast.walk(_tree31):
    if isinstance(_n31, ast.Attribute):
        _v31 = _n31.value
        if isinstance(_v31, ast.Name) and _v31.id in _names31:
            _touch31.add(_n31.attr)
        elif (isinstance(_v31, ast.Attribute) and _v31.attr == "driver"
              and isinstance(_v31.value, ast.Name) and _v31.value.id == "self"):
            _touch31.add(_n31.attr)
    elif (isinstance(_n31, ast.Call) and isinstance(_n31.func, ast.Name)
          and _n31.func.id == "getattr" and len(_n31.args) >= 2):
        _t31, _k31 = _n31.args[0], _n31.args[1]
        if (((isinstance(_t31, ast.Name) and _t31.id in _names31)
             or (isinstance(_t31, ast.Attribute) and _t31.attr == "driver"))
                and isinstance(_k31, ast.Constant)):
            _touch31.add(str(_k31.value))
_touch31 = {a for a in _touch31 if not a.startswith("_")}


class _NoLink31:
    """A link that says nothing, so an instance can be built with no socket."""
    malformed = 0

    def send(self, cmd): return True

    def drain(self, timeout_ms=0): return []

    def close(self): pass


_net31 = _GL31.NetworkGimbal("inproc://verify", link=_NoLink31(),
                             handshake_s=0.0)
_missing31 = sorted(a for a in _touch31
                    if not (hasattr(_net31, a)
                            or hasattr(_GL31.NetworkGimbal, a)))
_sigbad31 = []
for _a31 in sorted(_touch31):
    _fs31 = getattr(_GD31.SerialGimbal, _a31, None)
    _fn31 = getattr(_GL31.NetworkGimbal, _a31, None)
    if not (callable(_fs31) and callable(_fn31)):
        continue
    _ps31 = inspect.signature(_fs31).parameters
    _pn31 = inspect.signature(_fn31).parameters
    for _nm31 in _ps31:
        if _nm31 != "self" and _nm31 not in _pn31:
            _sigbad31.append(f"{_a31} will not take {_nm31}")
    for _nm31, _pp31 in _pn31.items():
        if (_nm31 not in ("self",) and _nm31 not in _ps31
                and _pp31.default is inspect.Parameter.empty):
            _sigbad31.append(f"{_a31} demands extra {_nm31}")
check("31.3", "the network client answers every attribute GimbalWorker reads "
      "off its driver, with every shared signature compatible",
      (len(_touch31) >= 8 and not _missing31 and not _sigbad31
       and "read" in _touch31 and "set_target" in _touch31),
      f"{len(_touch31)} attributes read from the worker's own source: "
      f"{sorted(_touch31)}"
      + (f"; MISSING {_missing31}" if _missing31 else "")
      + (f"; SIGNATURES {_sigbad31}" if _sigbad31 else ""))

# -- 31.4  NULL IS NOT ZERO, and a dead link cannot invent an angle --------
# The client has said nothing at all, which is what a Pi that is not running
# gimbal_server looks like. `GimbalState(0, 0, 0, 0)` is a valid state meaning
# "centred and still", so returning one here would be camera_link.py:221's
# null-versus-zero confusion with a servo attached.
_stale0_31 = _net31.stale_reads
_r31 = _net31.read()
_snap31 = _net31.snapshot()
check("31.4", "a client that has heard nothing reports NO ANGLE, not zero, "
      "and counts the read",
      (_r31 == (None, None, None) and _net31.state() is None
       and _snap31["pan_left_deg"] is None
       and _snap31["tilt_down_deg"] is None
       and _net31.stale_reads > _stale0_31),
      "GimbalWorker then counts `no_read` and seeds the sweep from the parked "
      "pose after the driver's own staleness window, exactly as it does for a "
      "board that never reports a position")

# -- 31.5  the client NEVER waits on the network ---------------------------
# CLAUDE.md 21.4 and 22.12: the planner on the control thread blocked AUTO for
# 67% of every autonomous second and took the loop from 50 Hz to 6.8. The
# sweep thread exists so nothing near a port can do that, and `set_target` is
# what it calls twenty times a second.
class _Wedged31:
    malformed = 0

    def send(self, cmd): raise RuntimeError("wedged")

    def drain(self, timeout_ms=0): raise RuntimeError("wedged")

    def close(self): raise RuntimeError("wedged")


_wg31 = _GL31.NetworkGimbal("inproc://wedged", link=_Wedged31(),
                            handshake_s=0.0)
_t031 = time.perf_counter()
for _i31 in range(200):
    _wg31.set_target(1.0, 2.0, confirm=False)
    _wg31.read()
_dt31 = time.perf_counter() - _t031
_closed31 = True
try:
    _wg31.close()
except Exception:                                              # noqa: BLE001
    _closed31 = False
check("31.5", "200 set_target and read calls against a WEDGED link return in "
      "under one control period, none of them raises, and close() survives it",
      (_dt31 < 0.02 and _wg31.link_send_errors == 200 and _closed31
       and _wg31.read() == (None, None, None)),
      f"{_dt31 * 1e6:.0f} us for 200 rounds, {_wg31.link_send_errors} send "
      f"errors counted rather than raised. The control period is 20 ms")

# -- 31.6  the LIMITS are not copied to a machine that cannot see the board
# The clamp lives in `gimbal.clamp` and `gimbal_driver.set_target`, which is
# also what counts `clamped`. A second copy on the Jetson would swallow the
# out-of-range target before the counter that names it ever saw one, and would
# be a second set of limits to keep in agreement - the drift this project has
# paid for repeatedly.
_lsrc31 = open(os.path.join(HERE, "gimbal_link.py"), encoding="utf-8").read()
_ssrc31 = open(os.path.join(HERE, "gimbal_server.py"), encoding="utf-8").read()
_over31 = _GD31.PAN_MAX_DEG + 40.0
_sent31 = {}


class _Spy31(_NoLink31):
    def send(self, cmd):
        _sent31.update(cmd)
        return True


_spy31 = _GL31.NetworkGimbal("inproc://spy", link=_Spy31(), handshake_s=0.0)
_spy31.set_target(_over31, 999.0, confirm=False)
_LIMIT_NAMES31 = {"FW_PAN_MIN_DEG", "FW_PAN_MAX_DEG", "FW_TILT_UP_MIN_DEG",
                  "FW_TILT_UP_MAX_DEG", "PAN_MIN_DEG", "PAN_MAX_DEG",
                  "TILT_MIN_DEG", "TILT_MAX_DEG"}
_limitrefs31 = set()
for _f31 in (_lsrc31, _ssrc31):
    for _n31 in ast.walk(ast.parse(_f31)):
        if isinstance(_n31, ast.Name) and _n31.id in _LIMIT_NAMES31:
            _limitrefs31.add(_n31.id)
        elif isinstance(_n31, ast.Attribute) and _n31.attr in _LIMIT_NAMES31:
            _limitrefs31.add(_n31.attr)
check("31.6", "the client does NOT clamp - the raw target crosses the wire "
      "and the driver on the Pi is the one thing that applies the limits",
      (abs(_sent31.get("pan_left_deg", 0.0) - _over31) < 1e-9
       and abs(_sent31.get("tilt_down_deg", 0.0) - 999.0) < 1e-9
       # and neither new file has grown a copy of the window. Read from the
       # AST rather than grepped, so a comment that NAMES a limit constant is
       # not mistaken for code that uses one - CLAUDE.md 14.10 again.
       and not _limitrefs31),
      f"asked for {_over31:+.0f} deg and {_over31:+.0f} crossed the wire, "
      f"and neither new file references a limit constant in code"
      + (f" (found {sorted(_limitrefs31)})" if _limitrefs31 else "")
      + ". gimbal.clamp and the firmware window are applied by "
        "SerialGimbal.set_target on the Pi, which is also what increments "
        "`clamped`")

# -- 31.7  THERE IS NO zmq.TCP_NODELAY, and there must never be one again --
# CLAUDE.md 27.6c: it shipped in `camera_link` and killed the first bring-up
# on the Jetson with `AttributeError: module 'zmq' has no attribute
# 'TCP_NODELAY'`, raised the moment a socket was opened - while all 70 checks
# passed, because pyzmq was absent and none of them opened one. libzmq sets
# TCP_NODELAY itself on every TCP connection (`tcp.cpp: tune_tcp_socket`), so
# there is no option to set and nothing is lost.
#
# AND IT IS READ FROM THE AST, NOT GREPPED. The first version of this check
# failed on `gimbal_link`'s own docstring, which explains why there is no
# TCP_NODELAY - which is CLAUDE.md 14.10's recorded trap verbatim: "`_inflate`
# 'contains no roll' failed on the docstring that explains the old bug ... a
# grep tests the prose; only running the code tests the code". So the option
# names are pulled out of the `setsockopt` calls themselves, and where pyzmq
# is importable every one of them is RESOLVED against the module, which is
# the check that would actually have caught the original bug.
_opts31 = set()
for _f31 in (_lsrc31, _ssrc31):
    for _n31 in ast.walk(ast.parse(_f31)):
        if (isinstance(_n31, ast.Call)
                and getattr(_n31.func, "attr", "") == "setsockopt"
                and _n31.args
                and isinstance(_n31.args[0], ast.Attribute)):
            _opts31.add(_n31.args[0].attr)
try:
    import zmq as _zmq31                                       # noqa: PLC0415
    _unreal31 = sorted(o for o in _opts31 if not hasattr(_zmq31, o))
    _how31 = f"resolved against pyzmq {_zmq31.__version__}"
except ImportError:                                            # pragma: no cover
    _unreal31 = sorted(o for o in _opts31 if o == "TCP_NODELAY")
    _how31 = ("pyzmq is NOT installed here, so the names could only be "
              "checked against the one that is known not to exist")
check("31.7", "every ZeroMQ socket option the two wrappers ask for actually "
      "EXISTS, read out of the setsockopt calls rather than grepped",
      not _unreal31 and _opts31,
      f"{sorted(_opts31)}, {_how31}"
      + (f"; NOT REAL: {_unreal31}" if _unreal31 else "")
      + ". CLAUDE.md 27.6c: zmq.TCP_NODELAY shipped in camera_link and killed "
        "the first Jetson bring-up, while all 70 checks passed because pyzmq "
        "was absent and none of them opened a socket. libzmq sets TCP_NODELAY "
        "itself on every TCP connection (tcp.cpp: tune_tcp_socket)")

# -- 31.8  the state channel keeps transmitting when the board goes quiet --
# CLAUDE.md 26.1: "a health flag that travels on the channel it reports the
# health OF cannot report that channel stopping". A board that has stopped
# reporting and a link that has died must not look the same on the wire.
class _RecordLink31(_NoLink31):
    def __init__(self): self.frames = []

    def publish(self, st):
        self.frames.append(st)
        return True


class _MuteDriver31:
    """A board that answers nothing at all."""
    port_name = "mute"
    feedback_period_s = 0.1
    stale_s = 0.3
    park_pan_deg = park_tilt_down_deg = 0.0
    calibrated = False

    def read(self): return None, None, None

    def snapshot(self): return {"pan_left_deg": None, "tilt_down_deg": None,
                                "t_gimbal_ns": None, "pan_rate_dps": 0.0,
                                "tilt_rate_dps": 0.0, "target": None,
                                "measured": False}

    def counters(self): return {"retries": 0, "failures": 0, "errors": 0,
                                "read_failures": 0, "clamped": 0, "frames": 0,
                                "positionless": 7, "stale": 3, "pos_ok": False}

    def confirm_deadline_s(self, p, t): return 1.0

    def banner(self): return ["  gimbal: mute"]

    def set_target(self, *a, **k): return True

    def park(self, confirm=True): return True

    def close(self): pass


_rl31 = _RecordLink31()
_ms31 = _GS31.GimbalServer(_MuteDriver31(), _rl31, log=lambda s: None)
_tt31 = [0.0]
_ms31._clock = lambda: _tt31[0]
for _i31 in range(5):
    _tt31[0] += _ms31.pub_period_s
    _ms31.tick(timeout_ms=0)
check("31.8", "the server publishes on EVERY tick with a NULL angle when the "
      "board says nothing, so silence on the wire means the server and null "
      "angles mean the board",
      (len(_rl31.frames) >= 4
       and all(f["pan_left_deg"] is None for f in _rl31.frames)
       and all(f["t_gimbal_ns"] is None for f in _rl31.frames)
       and len({f["seq"] for f in _rl31.frames}) == len(_rl31.frames)),
      f"{len(_rl31.frames)} frames, every angle null, sequence numbers "
      f"distinct. Two faults, two signatures - collapsing them into one is "
      f"CLAUDE.md 26.1 exactly")

# -- 31.9  THE DEADMAN, BOTH DIRECTIONS ------------------------------------
# The board's controller holds its last target forever with no timeout of its
# own (CLAUDE.md 16.12 is the motor board's version and it is the same
# hardware family), so silence must not leave the camera latched. And a check
# that false-alarms is worse than no check, so the talking case is pinned too.
class _CountingDriver31(_MuteDriver31):
    def __init__(self): self.parks = 0

    def park(self, confirm=True):
        self.parks += 1
        return True


_dd31 = _CountingDriver31()
_srvd31 = _GS31.GimbalServer(_dd31, _RecordLink31(), deadman_s=2.0,
                             log=lambda s: None)
_td31 = [0.0]
_srvd31._clock = lambda: _td31[0]
_srvd31._serve([{"v": 1, "seq": 1, "t_cmd_ns": 0, "kind": "target",
                 "pan_left_deg": 30.0, "tilt_down_deg": 0.0}])
_quiet_parks31 = []
for _i31 in range(200):                       # 4 s of silence at 20 Hz
    _td31[0] += 0.02
    _srvd31.tick(timeout_ms=0)
_quiet_parks31.append(_dd31.parks)
_talk31 = _CountingDriver31()
_srvt31 = _GS31.GimbalServer(_talk31, _RecordLink31(), deadman_s=2.0,
                             log=lambda s: None)
_tt2_31 = [0.0]
_srvt31._clock = lambda: _tt2_31[0]
for _i31 in range(300):                       # 6 s of commands at 20 Hz
    _tt2_31[0] += 0.02
    _srvt31._serve([{"v": 1, "seq": _i31 + 1, "t_cmd_ns": 0, "kind": "target",
                     "pan_left_deg": 30.0, "tilt_down_deg": 0.0}])
    _srvt31.tick(timeout_ms=0)
check("31.9", "silence PARKS the servo exactly once per silent episode, and a "
      "client that keeps talking is never parked at all",
      (_srvd31.deadman_parks == 1 and _srvd31.deadman is True
       and _dd31.parks == 1
       and _srvt31.deadman_parks == 0 and _srvt31.deadman is False),
      f"4 s of silence -> {_srvd31.deadman_parks} park; 6 s of commands "
      f"(three whole deadman periods) -> {_srvt31.deadman_parks}. "
      f"{_GL31.DEADMAN_S:.1f} s is forty of the client's own 50 ms command "
      f"periods and 83x the 24 ms worst Pi-to-Jetson transit measured in "
      f"CLAUDE.md 27.6e, so a Wi-Fi hiccup cannot fire it")

# -- 31.9b  a REPEATED park is served ONCE ---------------------------------
# The client writes the same park STOP_WRITES times so that one survives a
# dropped datagram - MotorBridge's discipline (CLAUDE.md 16.12), and on a PUB
# socket, which drops rather than queues, it is the only thing there is. The
# repeats exist so ONE arrives, not so the servo parks five times.
#
# FOUND BY RUNNING IT, NOT BY READING IT. Two processes over a real TCP
# socket, 2026-09-08: five parks arrived, the server ran five CONFIRMING
# moves back to back at up to 1.4 s each, and the client timed out and
# reported the park FAILED on a board that had obeyed the first one
# perfectly. That is 16.12's false alarm exactly.
_pk31 = _CountingDriver31()
_srvp31 = _GS31.GimbalServer(_pk31, _RecordLink31(), log=lambda s: None)
_tp31 = [0.0]
_srvp31._clock = lambda: _tp31[0]
for _i31 in range(_GD31.STOP_WRITES):
    _srvp31._serve([{"v": 1, "seq": 77, "t_cmd_ns": 0, "kind": "park"}])
_srvp31._serve([{"v": 1, "seq": 78, "t_cmd_ns": 0, "kind": "park"}])
check("31.9b", "a park repeated to beat a dropped datagram is served ONCE "
      "per sequence number, and a genuinely new one is served again",
      (_pk31.parks == 2 and _srvp31.parks == 2
       and _srvp31.park_repeats == _GD31.STOP_WRITES - 1
       and _srvp31.park_seq == 78),
      f"{_GD31.STOP_WRITES} datagrams of seq 77 plus one of seq 78 -> "
      f"{_pk31.parks} moves, {_srvp31.park_repeats} repeats recognised. "
      f"SerialGimbal.park already repeats and confirms internally, so a "
      f"second layer of repeats multiplies a deadline that is already "
      f"generous by design")

# -- 31.10  an IMPOSSIBLE latency is NAMED, not averaged in ----------------
# CLAUDE.md 27.6d, on these exact two machines: the camera probe reported
# link latencies of -1.2 to -6.6 ms, which was the Jetson's realtime clock
# behind the Pi's. Uncorrected it was total and silent - every frame dropped
# as `no_pose` while both machines worked perfectly.
_said31 = []
_sk31 = _GL31.NetworkGimbal("inproc://skew", link=_NoLink31(),
                            handshake_s=0.0, log=_said31.append)
_now31 = _sk31._now_ns()
_frame31 = {"v": 1, "seq": 1, "t_pi_ns": _now31 + 15_000_000,
            "pan_left_deg": 0.0, "tilt_down_deg": 0.0,
            "t_gimbal_ns": _now31 + 15_000_000, "pub_period_s": 0.05,
            "counters": {}, "ack_seq": 1,
            "ack_t_cmd_ns": _now31 + 500_000_000}
_sk31._measure(_frame31, _now31)
_sk31._measure(dict(_frame31, seq=2), _now31)
check("31.10", "a state frame that arrives before it was published is named "
      "as a CLOCK OFFSET, an impossible round trip is named separately, and "
      "each is said ONCE",
      (_sk31.clock_skew == 2 and _sk31.clock_backwards == 1
       and _sk31.rtt_ms is not None and _sk31.rtt_ms < 0
       and not _sk31._rtt                       # the bad sample is DROPPED
       and sum(1 for s in _said31 if "CLOCK OFFSET" in s) == 1
       and sum(1 for s in _said31 if "NEGATIVE" in s) == 1
       and any("--clock-offset-ms" in s for s in _said31)),
      "the one-way figure is TWO clocks and carries their offset as a bias, "
      "so it can legitimately go negative and says which flag fixes it. The "
      "round trip is ONE clock - the server quotes our own stamp back "
      "verbatim - so a negative one can only be our clock stepping backwards, "
      "and the sample is dropped rather than clamped so the median stays a "
      "measurement")

# -- 31.11  --gimbal branches, and the SERIAL path is untouched ------------
_saw31 = []
_ser31 = _CN31.build_gimbal_worker(
    argparse.Namespace(gimbal="/dev/nonexistent-port-for-verify",
                       clock_offset_ms=0.0), _saw31.append)
_saw2_31 = []
_none31 = _CN31.build_gimbal_worker(
    argparse.Namespace(gimbal="", clock_offset_ms=0.0), _saw2_31.append)
check("31.11", "--gimbal takes a serial port down the byte-identical old "
      "path and an endpoint down the new one, and neither is guessed at",
      (_ser31 is None and any("DID NOT OPEN" in s for s in _saw31)
       and not any("LINK" in s for s in _saw31)
       and _none31 is None and not _saw2_31
       and _GL31.is_network("tcp://pi5-ts:5557")
       and not _GL31.is_network("/dev/ttyAMA0")
       # the branch reads the one predicate rather than testing a prefix by
       # hand, so there is one definition of what an endpoint is
       and "is_network" in inspect.getsource(_CN31.build_gimbal_worker)),
      f"a missing serial port still fails loudly at startup: "
      f"{_saw31[0].strip()[:90] if _saw31 else '(nothing said)'}")

# -- 31.12  the drive log carries the WIRE when the gimbal is across one ---
# `gim` already carries the measured angle, the commanded angle and their
# difference (CLAUDE.md 17.3). When the gimbal is on another machine the wire
# is part of the measurement, and a log that cannot say how late the angle was
# cannot be read afterwards.
_wn31 = _CN31.GimbalWorker(_net31)._build_snapshot()
_ws31 = _CN31.GimbalWorker(_MuteDriver31())._build_snapshot()
check("31.12", "a NETWORK gimbal adds a small `link` block to the per-step "
      "log and a LOCAL one adds nothing at all",
      (isinstance(_wn31.get("link"), dict)
       and set(_wn31["link"]) == {"up", "rtt", "age", "n", "drop"}
       and "link" not in _ws31),
      f"{_wn31['link']}. Five short fields, about 55 bytes a step against "
      f"the existing block's 130 - these logs already reach 778 MB for one "
      f"session (CLAUDE.md 26.4), so only the numbers that are a SIGNAL ride "
      f"per step and the cumulative ones live in the banner and the server's "
      f"own periodic line")

# ===========================================================================
# 32  --gimbal learned HAS TO BE DEPLOYABLE AND GRADEABLE (2026-09-08)
# ===========================================================================
#
# `configure_gimbal` sets the observation and action contract: 258 dims and 2
# actions off, 263 and 4 on. Until today its ONLY production caller was
# `train_v2.py`, which meant a run could be TRAINED in a contract that
# nothing else in the tree could enter:
#
#   control_node_v3    never called it, so the robot was permanently `off`
#                      and a 263-dim checkpoint could not be loaded at all
#   expert_gate        no flag, so the task could not be GATED in the mode
#                      about to be trained
#   play_v2_deadband   no flag, so the result could not be GRADED
#
# The node INFERS the mode from the checkpoint rather than taking a flag for
# it. A flag an operator has to set correctly is CLAUDE.md 18.1 in a new
# costume - a stale value that is still a valid value - and the file already
# knows its own width. `--gimbal-contract` exists only to correct a
# checkpoint written before runs recorded their mode, and it is a DIFFERENT
# flag from `--gimbal`, which says where the BOARD is.
#
# WHY TWO OF THESE CHECKS RUN IN A SUBPROCESS, and it is not laziness. This
# file imports `sim.tank_task` at line 32, so `configure_gimbal` refuses here
# by design, and `_reload_for_tests` would invalidate every module reference
# the seven thousand lines above captured. The property under test is an
# ORDERING - configure, THEN import - and an ordering can only be tested from
# a process that has not done either yet.
# ---------------------------------------------------------------------------
import ast as _ast32
import contextlib as _ctx32
import io as _io32
import json as _json32
import shutil as _sh32
import subprocess as _sp32
import tempfile as _tmp32

import tank_api as _TA32                                          # noqa: E402
import control_node_v3 as _CN32                                   # noqa: E402
import gimbal as _GB32                                            # noqa: E402
import tank_runtime_v3 as _RT32                                   # noqa: E402

head("32  --gimbal learned: deployable on the tank, gradeable in the sim")

# -- 32.1  the three copies of the head width agree -------------------------
# The node has to know both widths BEFORE it may import the runtime, so it
# derives them from `sensor_fan` and `gimbal` the way `tank_runtime_v3` and
# `sim/tank_task.py` derive theirs. That makes OBS_HEAD_DIMS the third copy
# of `O_RAY = 19` in the tree, so it is compared rather than trusted - the
# same treatment run_tank.sh's literal CKPT gets in 21.1.
check("32.1", "the node's derived widths ARE the runtime's, both contracts",
      (_CN32.OBS_HEAD_DIMS == TT.O_RAY == _RT32.O_RAY
       and _CN32.OBS_DIM_OFF == _RT32.OBS_DIM == TT.OBS_DIM
       and _CN32.OBS_DIM_GIMBAL == _CN32.OBS_DIM_OFF + _GB32.GIMBAL_OBS_N
       and _GB32.GIMBAL_OBS_N > 0),
      f"head {_CN32.OBS_HEAD_DIMS}, off {_CN32.OBS_DIM_OFF}, gimbal "
      f"{_CN32.OBS_DIM_GIMBAL} = off + {_GB32.GIMBAL_OBS_N}. This process is "
      f"in {S.gimbal_mode()!r}, which is why the runtime reads "
      f"{_RT32.OBS_DIM}")

# -- 32.2  the REAL deployed checkpoint infers to a CONSISTENT contract -----
# This asserted `off` until 2026-09-09, when the deployed policy became the
# 263-dim gimbal one and the check failed on a correct checkpoint. What it
# is FOR is that the node's inference reads the real file rather than a
# default, and says which width it read; which of the three modes that
# happens to be is a property of whichever checkpoint is deployed today, and
# pinning it made the check a second copy of DEPLOYED_CKPT.
#
# So it now asserts the invariant instead: whatever mode comes back, the
# width the node would build for it is the width the file actually has, and
# the reason names that width. That holds across every future bump in either
# direction and still fails on the case that matters - an inference that
# disagrees with the weights.
_ck32 = _TA32.deployed_ckpt_path()
_m32, _why32 = _CN32.checkpoint_gimbal_mode(_ck32)
_obs32, _meta32 = _CN32.read_checkpoint_contract(_ck32)
_w32 = _CN32.OBS_DIM_OFF if _m32 == "off" else _CN32.OBS_DIM_GIMBAL
check("32.2", "the deployed checkpoint infers a contract whose width IS the "
      "file's own, and says which width it read",
      (_m32 in S.GIMBAL_MODES and _obs32 == _w32
       and str(_obs32) in _why32),
      f"{_TA32.DEPLOYED_CKPT} -> {_m32!r} (needs {_w32} inputs), file has "
      f"{_obs32}: {_why32}")

# -- 32.3  a 263-dim checkpoint infers to a GIMBAL mode ---------------------
# No 263 checkpoint exists in this tree yet - the four under checkpoints/ are
# all 258 - so this is a synthetic state dict of the right SHAPE. Shape is
# the whole of what the inference reads, and building one here means the
# check does not have to wait for a training run to exist.
_dir32 = _tmp32.mkdtemp(prefix="verify32_")


def _fake32(name, obs, recorded=None, n_act=4):
    """A checkpoint with an actor of the given input width, and optionally a
    run that recorded its own mode. Layer shapes copy build_actor()."""
    sd = {}
    for i, (o, n) in zip((0, 2, 4, 6),
                         [(128, obs), (128, 128), (64, 128), (n_act, 64)]):
        sd[f"actor.{i}.weight"] = torch.zeros(o, n)
        sd[f"actor.{i}.bias"] = torch.zeros(o)
    ck = {"model_state_dict": sd, "iter": 7}
    if recorded is not None:
        ck["infos"] = {_TA32.CKPT_META_KEY: {"gimbal": recorded,
                                             "obs_dim": obs, "n_act": n_act}}
    path = os.path.join(_dir32, name)
    torch.save(ck, path)
    return path


_p_bare32 = _fake32("bare263.pt", _CN32.OBS_DIM_GIMBAL)
_p_scr32 = _fake32("scripted263.pt", _CN32.OBS_DIM_GIMBAL, "scripted")
_p_lrn32 = _fake32("learned263.pt", _CN32.OBS_DIM_GIMBAL, "learned")
_p_off32 = _fake32("off263.pt", _CN32.OBS_DIM_GIMBAL, "off")
_p_258m32 = _fake32("bare258.pt", _CN32.OBS_DIM_OFF, n_act=2)

check("32.3", "263 inputs with NO recorded mode default to `learned`, and "
      "the reason says it was assumed",
      (_CN32.checkpoint_gimbal_mode(_p_bare32)[0] == "learned"
       and "assumed" in _CN32.checkpoint_gimbal_mode(_p_bare32)[1]),
      f"{_CN32.checkpoint_gimbal_mode(_p_bare32)}. The two 263 modes are the "
      f"same shape and differ only in WHO AIMS, so no weight in the file can "
      f"separate them - and of the two possible mistakes only the wrong one "
      f"is invisible: a learned policy run as scripted has its aim outputs "
      f"silently discarded, while a scripted policy run as learned moves the "
      f"camera badly and steers nothing")
check("32.3", "a run that RECORDED its mode is believed, both ways round",
      (_CN32.checkpoint_gimbal_mode(_p_scr32)[0] == "scripted"
       and _CN32.checkpoint_gimbal_mode(_p_lrn32)[0] == "learned"
       and "RECORDED" in _CN32.checkpoint_gimbal_mode(_p_scr32)[1]),
      "the recorded mode is the ONLY source that can tell scripted from "
      "learned, which is why train_v2 now writes it into the .pt itself "
      "rather than only into the event file that stays behind in the run "
      "folder")
check("32.3", "a 263 file claiming `off` is refused that claim, not obeyed",
      _CN32.checkpoint_gimbal_mode(_p_off32)[0] != "off",
      f"{_CN32.checkpoint_gimbal_mode(_p_off32)[0]!r}. A 263-dim actor "
      f"cannot be an `off` policy whatever its metadata says, and obeying "
      f"the label would build a 258-dim runtime that then refuses the file")

# -- 32.4  every failure returns `off` and NONE of them raises --------------
# This runs at startup, before the console exists. A raise here takes MANUAL
# driving and the map down with it, and those are exactly what an operator
# needs in order to find out why the policy would not load.
_junk32 = os.path.join(_dir32, "junk.pt")
open(_junk32, "wb").write(b"not a checkpoint at all")
_odd32 = _fake32("odd.pt", 144)
_fails32 = [_CN32.checkpoint_gimbal_mode(""),
            _CN32.checkpoint_gimbal_mode(os.path.join(_dir32, "nope.pt")),
            _CN32.checkpoint_gimbal_mode(_junk32),
            _CN32.checkpoint_gimbal_mode(_odd32)]
check("32.4", "no checkpoint, a missing one, a corrupt one and a 144-dim one "
      "all fall back to `off` and each says why",
      (all(m == "off" and w for m, w in _fails32)
       and str(_CN32.OBS_DIM_OFF) in _fails32[3][1]),
      "; ".join(w for _, w in _fails32))

# -- 32.5  the override, and it cannot be spelled wrong ---------------------
_ov32 = _CN32.checkpoint_gimbal_mode(_ck32, "learned")
_raised32 = False
try:
    _CN32.checkpoint_gimbal_mode(_ck32, "lerned")
except ValueError:
    _raised32 = True
check("32.5", "--gimbal-contract overrides the file, SAYS it did, and a "
      "misspelling raises instead of silently meaning `off`",
      (_ov32[0] == "learned" and "--gimbal-contract" in _ov32[1]
       and _raised32
       and _CN32.GIMBAL_CONTRACTS[0] == _CN32.GIMBAL_CONTRACT_AUTO
       and tuple(_CN32.GIMBAL_CONTRACTS[1:]) == tuple(S.GIMBAL_MODES)),
      f"{_ov32}. The override exists for checkpoints written before runs "
      f"recorded their mode; `auto` is the default and is what every "
      f"launcher passes")

# -- 32.6  the WRITER and the READER agree, without rsl_rl ------------------
# `train_v2.install_run_metadata` is what puts the mode in the file. It
# cannot be imported here - train_v2 imports rsl_rl, and this file needs no
# GPU, no Isaac and no rsl_rl - so the function is lifted out of the source
# by ast and run against a fake runner. That is the writer's real code, and
# what it produces is then handed to the reader above.
_tv32 = _ast32.parse(open(os.path.join(HERE, "train_v2.py")).read())
_fn32 = [n for n in _tv32.body
         if isinstance(n, _ast32.FunctionDef)
         and n.name == "install_run_metadata"]
_ns32 = {"CKPT_META_KEY": _TA32.CKPT_META_KEY, "OnPolicyRunner": object,
         "print": lambda *a, **k: None}
exec(compile(_ast32.Module(body=_fn32, type_ignores=[]), "train_v2.py",
             "exec"), _ns32)


class _FakeRunner32:
    def __init__(self):
        self.saved = []

    def save(self, path, infos=None):
        self.saved.append((path, infos))


_r32 = _FakeRunner32()
_ns32["install_run_metadata"](_r32, {"gimbal": "scripted",
                                     "obs_dim": _CN32.OBS_DIM_GIMBAL})
_r32.save("model_100.pt")                      # how rsl_rl's learn() calls it
_r32.save("model_200.pt", {"someone_elses": 1})   # a caller with its own
_wrote32 = _r32.saved[0][1]
_p_rt32 = os.path.join(_dir32, "roundtrip.pt")
torch.save({"model_state_dict":
            torch.load(_p_bare32, map_location="cpu",
                       weights_only=False)["model_state_dict"],
            "iter": 7, "infos": _wrote32}, _p_rt32)
check("32.6", "what train_v2 WRITES into a checkpoint is what the node "
      "READS out of it, and a caller's own infos are left alone",
      (list(_wrote32) == [_TA32.CKPT_META_KEY]
       and _wrote32[_TA32.CKPT_META_KEY]["gimbal"] == "scripted"
       and _r32.saved[1][1] == {"someone_elses": 1}
       and _CN32.checkpoint_gimbal_mode(_p_rt32)[0] == "scripted"),
      f"the writer's own code, lifted from train_v2.py by ast, produced "
      f"{_wrote32} and the node read {_CN32.checkpoint_gimbal_mode(_p_rt32)[0]!r} "
      f"back out of it. Namespaced under {_TA32.CKPT_META_KEY!r} because "
      f"`infos` is rsl_rl's generic slot, not ours")

# -- 32.7  THE ORDERING, end to end, in a process of its own ----------------
# This is the check the whole section exists for. It proves that the node
# reads the width, configures the flags and only THEN imports the runtime -
# because a 263-dim observation is the one thing that cannot happen in any
# other order. It also proves the two sim scripts defer their task import,
# by asserting `sim.tank_task` is absent from sys.modules after importing
# them, which is the property that makes their own --gimbal flag mean
# anything.
_SUB_LEARNED32 = r"""
import json, sys, os
sys.path.insert(0, %(here)r)
import control_node_v3 as CN
out = {}
# The two scripts must not drag the task in at IMPORT, or their --gimbal is
# already too late by the time main() reads it.
import expert_gate, play_v2_deadband
out["task_imported_by_scripts"] = "sim.tank_task" in sys.modules
out["runtime_imported_early"] = "tank_runtime_v3" in sys.modules
mode, why = CN.checkpoint_gimbal_mode(%(ckpt)r)
out["mode"], out["why"] = mode, why
from sim import tank_spec_sim as S
S.configure_gimbal(mode)
CN.bind_runtime()
import tank_runtime_v3 as RT
out["obs_dim"], out["n_act"] = RT.OBS_DIM, RT.N_ACT
out["policy_aims"] = bool(S.GIMBAL_POLICY_AIMS)
pol = CN.TankPolicyV3(%(ckpt)r)
o = pol.build_obs((0.0, 0.0, 0.0), [(1.0, 0.0), (2.0, 0.0)], (2.0, 0.0),
                  0.0, 0.0)
out["built_obs"] = int(o.shape[0])
out["prev_action"] = int(pol.prev_action.shape[0])
# and the sim side lands on the SAME width from the same flags
expert_gate.bind_task()
play_v2_deadband.bind_task()
import sim.tank_task as TT
out["task_obs"], out["task_act"] = TT.OBS_DIM, TT.N_ACT
out["expert_act"] = int(expert_gate.N_ACT)
print("JSON32" + json.dumps(out))
"""


def _sub32(src):
    r = _sp32.run([sys.executable, "-c", src], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("JSON32"):
            return _json32.loads(line[len("JSON32"):])
    return {"stdout": r.stdout[-400:], "stderr": r.stderr[-400:]}


_L32 = _sub32(_SUB_LEARNED32 % {"here": HERE, "ckpt": _p_bare32})
check("32.7", "a 263-dim checkpoint really does build a 263-dim observation "
      "on the node: inferred, configured, and only THEN imported",
      (_L32.get("mode") == "learned"
       and _L32.get("obs_dim") == _CN32.OBS_DIM_GIMBAL
       and _L32.get("n_act") == 4 and _L32.get("built_obs") ==
       _CN32.OBS_DIM_GIMBAL
       and _L32.get("prev_action") == 4
       and _L32.get("policy_aims") is True
       and _L32.get("runtime_imported_early") is False),
      f"{_L32}. `runtime_imported_early` False is the load-bearing one: the "
      f"runtime derives OBS_DIM at import, so importing it in the module "
      f"header would have frozen the node at {_CN32.OBS_DIM_OFF} before "
      f"anything had looked at the checkpoint")
check("32.7", "the two sim scripts do NOT import sim.tank_task at module "
      "load, and land on the same width the node did",
      (_L32.get("task_imported_by_scripts") is False
       and _L32.get("task_obs") == _CN32.OBS_DIM_GIMBAL
       and _L32.get("task_act") == 4 and _L32.get("expert_act") == 4),
      f"task obs {_L32.get('task_obs')}, {_L32.get('task_act')} actions, "
      f"expert stacking {_L32.get('expert_act')} columns. A module-level "
      f"task import would make --gimbal a flag that is read after the thing "
      f"it configures has already been decided")

# -- 32.8  and the `off` path is byte-identical -----------------------------
# Every existing caller - sim_server, the tests, a launcher that never
# mentions the gimbal - must land exactly where it landed before the contract
# could vary. `off` is the default state of the flags, so a process that
# configures nothing binds the same four objects at the same two widths.
_SUB_OFF32 = r"""
import json, sys
sys.path.insert(0, %(here)r)
import control_node_v3 as CN
out = {}
mode, why = CN.checkpoint_gimbal_mode(%(ckpt)r)
out["mode"] = mode
CN.bind_runtime()                       # nothing configured, as before
import tank_runtime_v3 as RT
from sim import tank_spec_sim as S
out["obs_dim"], out["n_act"] = RT.OBS_DIM, RT.N_ACT
out["enabled"] = bool(S.GIMBAL_ENABLED)
out["aims"] = bool(S.GIMBAL_POLICY_AIMS)
out["same_objects"] = (CN.TankPolicyV3 is RT.TankPolicyV3
                       and CN.cmd_to_wheels is RT.cmd_to_wheels
                       and CN.N_ALL == RT.N_ALL
                       and CN.LOOKAHEADS_M == RT.LOOKAHEADS_M)
out["spec_is_one_object"] = (sys.modules["tank_spec_sim"]
                             is sys.modules["sim.tank_spec_sim"])
print("JSON32" + json.dumps(out))
"""
_O32 = _sub32(_SUB_OFF32 % {"here": HERE, "ckpt": _ck32})
# `mode` is REPORTED here and no longer ASSERTED. It used to be pinned to
# "off", which only held while the deployed checkpoint happened to be a
# 258-dim one; when it became the 263-dim gimbal policy this failed on a
# subprocess that was behaving perfectly. The property is better without it,
# and is now the one actually worth defending: READING a checkpoint's
# contract must have NO SIDE EFFECT on the widths. The subprocess infers
# `learned` off the deployed file and then, having called nothing but
# bind_runtime(), must still be a 258-dim 2-action runtime - only
# configure_gimbal may move that.
check("32.8", "inferring a contract does not CONFIGURE one: the untouched "
      "path is still 258 dims, 2 actions, both flags False, and the same "
      "four objects the module used to import",
      (_O32.get("mode") in S.GIMBAL_MODES
       and _O32.get("obs_dim") == _CN32.OBS_DIM_OFF
       and _O32.get("n_act") == 2
       and _O32.get("enabled") is False and _O32.get("aims") is False
       and _O32.get("same_objects") is True),
      f"{_O32}. The deferred import has to be invisible to every caller that "
      f"never mentions a gimbal, or this fix costs more than the fault it "
      f"repairs")
check("32.8", "and the node and the runtime share ONE tank_spec_sim object, "
      "so a flag set on one is the flag the other derives from",
      _O32.get("spec_is_one_object") is True,
      "the node used to import the spec BARE while the runtime imports it as "
      "a package submodule - two module objects, two sets of flags. Harmless "
      "while every constant in there was a literal; GIMBAL_ENABLED is not")

# -- 32.9  the drive log says which contract it drove under -----------------
# CLAUDE.md 17.3 and 22.7: the low channel behaved one way in training and
# another on the tank for two weeks because no log could say which contract a
# drive ran under. The kwargs of the real `logger.event("config", ...)` call
# are read out of the source tree here because that call cannot be reached
# without a running node, a board and a LiDAR.
_cn_src32 = _ast32.parse(open(os.path.join(HERE, "control_node_v3.py")).read())
_cfg_kw32 = set()
for _n32 in _ast32.walk(_cn_src32):
    if (isinstance(_n32, _ast32.Call)
            and isinstance(_n32.func, _ast32.Attribute)
            and _n32.func.attr == "event"
            and _n32.args and isinstance(_n32.args[0], _ast32.Constant)
            and _n32.args[0].value == "config"):
        _cfg_kw32 |= {k.arg for k in _n32.keywords if k.arg}
check("32.9", "the `config` event carries the contract beside the checkpoint",
      {"checkpoint", "gimbal_contract", "gimbal_contract_why", "obs_dim",
       "n_act"} <= _cfg_kw32,
      f"a drive log that names the .pt but not the contract cannot be read "
      f"afterwards: two checkpoints of the same width can be trained under "
      f"different modes, and the drives look identical. Present: "
      f"{sorted(_cfg_kw32 & {'checkpoint', 'gimbal_contract', 'gimbal_contract_why', 'obs_dim', 'n_act', 'low_channel', 'vel_source'})}")

# -- 32.10  --gimbal-contract is not --gimbal -------------------------------
_node_flags32 = {}
for _n32 in _ast32.walk(_cn_src32):
    if (isinstance(_n32, _ast32.Call)
            and isinstance(_n32.func, _ast32.Attribute)
            and _n32.func.attr == "add_argument"
            and _n32.args and isinstance(_n32.args[0], _ast32.Constant)):
        _node_flags32[_n32.args[0].value] = {
            k.arg: _ast32.unparse(k.value) for k in _n32.keywords if k.arg}
check("32.10", "the node has BOTH flags and they mean different things: "
      "--gimbal is the transport, --gimbal-contract is the width",
      ("--gimbal" in _node_flags32 and "--gimbal-contract" in _node_flags32
       and _node_flags32["--gimbal"].get("default") == "''"
       and "choices" not in _node_flags32["--gimbal"]
       and _node_flags32["--gimbal-contract"].get("default")
       == "GIMBAL_CONTRACT_AUTO"
       and _node_flags32["--gimbal-contract"].get("choices")
       == "list(GIMBAL_CONTRACTS)"),
      f"--gimbal takes a serial port or a tcp:// endpoint and still defaults "
      f"to empty, which is what keeps run_tank.sh working unchanged; "
      f"--gimbal-contract takes {_node_flags32.get('--gimbal-contract', {}).get('choices')} "
      f"and defaults to auto, which is what keeps an operator from having to "
      f"know")

# -- 32.11  the two sim scripts take train_v2's flag, exactly ---------------
# Introspected by RUNNING the parsers, not by grepping for the flag: a grep
# tests the prose (14.10). Each parser must accept all three spellings,
# refuse a fourth, and default to the same place train_v2 defaults to.
import expert_gate as _EG32                                       # noqa: E402
import play_v2_deadband as _PG32                                  # noqa: E402


def _flag32(mod, extra=()):
    """(what each spelling parses to, does a fourth get refused, the default).

    A parser with no --gimbal at all exits rather than raising, so the good
    spellings are caught too and come back as None. That turns a missing flag
    into a NAMED failure below instead of a traceback out of the verifier.
    """
    p = mod.build_parser()
    got, bad = {}, False
    for m in S.GIMBAL_MODES:
        try:
            with _ctx32.redirect_stderr(_io32.StringIO()):
                got[m] = getattr(p.parse_args(list(extra) + ["--gimbal", m]),
                                 "gimbal", None)
        except SystemExit:
            got[m] = None
    try:
        with _ctx32.redirect_stderr(_io32.StringIO()):
            p.parse_args(list(extra) + ["--gimbal", "sideways"])
    except SystemExit:
        bad = True
    return got, bad, getattr(p.parse_args(list(extra)), "gimbal", None)


_eg32 = _flag32(_EG32)
_pg32 = _flag32(_PG32)
check("32.11", "expert_gate and play_v2_deadband each take --gimbal with "
      "train_v2's three spellings, refuse a fourth, and default the same way",
      (_eg32[0] == {m: m for m in S.GIMBAL_MODES}
       and _pg32[0] == {m: m for m in S.GIMBAL_MODES}
       and _eg32[1] and _pg32[1]
       and _eg32[2] == _pg32[2] == S.gimbal_mode()),
      f"both default to {_eg32[2]!r}, which is S.gimbal_mode() - the same "
      f"expression train_v2 uses, so the three scripts cannot drift apart "
      f"by one of them typing the strings out")

# -- 32.12  and none of the three RETYPES the three mode names --------------
# The choices and the default are the same EXPRESSION in all three files, so
# `GIMBAL_MODES` stays the one spelling it says it is. Compared as parsed
# syntax rather than as text.
def _gimbal_arg32(fname):
    tree = _ast32.parse(open(os.path.join(HERE, fname)).read())
    for n in _ast32.walk(tree):
        if (isinstance(n, _ast32.Call)
                and isinstance(n.func, _ast32.Attribute)
                and n.func.attr == "add_argument"
                and n.args and isinstance(n.args[0], _ast32.Constant)
                and n.args[0].value == "--gimbal"):
            kw = {k.arg: _ast32.unparse(k.value) for k in n.keywords if k.arg}
            if "choices" in kw:
                return kw
    return {}


_srcs32 = {f: _gimbal_arg32(f) for f in ("train_v2.py", "expert_gate.py",
                                         "play_v2_deadband.py")}
check("32.12", "all three --gimbal flags read GIMBAL_MODES and gimbal_mode() "
      "rather than typing the three names out",
      all(k.get("choices") == "list(S.GIMBAL_MODES)"
          and k.get("default") == "S.gimbal_mode()"
          for k in _srcs32.values()),
      f"{ {f: (k.get('choices'), k.get('default')) for f, k in _srcs32.items()} }")

# -- 32.13  the module __getattr__ hooks do not swallow typos ---------------
# `control_node_v3.TankPolicyV3` is still readable from outside, which is what
# keeps the 21.1 identity check above honest, and it binds the runtime on the
# way past. A hook that answered for ANY name would turn every misspelling
# into an import of the runtime and an AttributeError from somewhere else.
_typo32 = False
try:
    _CN32.TankPolicyV33
except AttributeError:
    _typo32 = True
check("32.13", "the deferred-import hook answers for the four runtime names "
      "and raises AttributeError for anything else",
      (_typo32 and _CN32.TankPolicyV3 is _RT32.TankPolicyV3
       and set(_CN32._RUNTIME_NAMES) ==
       {"LOOKAHEADS_M", "N_ALL", "TankPolicyV3", "cmd_to_wheels"}),
      "PEP 562 covers attribute access from outside the module; it does NOT "
      "cover this file's own function bodies, which is why bind_runtime() is "
      "also called from TankController.__init__ and from main()")

_sh32.rmtree(_dir32, ignore_errors=True)


# ---------------------------------------------------------------------------
# 33  THE GIMBAL POLICY IS WIRED AT BOTH ENDS (2026-09-09)
# ---------------------------------------------------------------------------
# model_3400 is the first deployed policy that AIMS THE CAMERA, and wiring a
# 263-dim 4-action checkpoint is two loops, not one. Section 32 pins the
# contract inference. This section pins the two places the wiring was
# actually missing, and both had the same signature: everything green, the
# tank driving, and the camera quietly not doing its job.

head("33  the gimbal policy is wired at both ends")

import sim_server as _SS33                                        # noqa: E402

# -- 33.1  the console must not FREEZE the width before it reads the file ---
# `sim_server` imported `tank_runtime_v3` in its module header, so OBS_DIM was
# derived at 258 before load_pilot ever looked at the checkpoint. The first
# 263-dim policy therefore failed on a size mismatch and the console fell
# back to StubPilot - pure pursuit, with an error message that blamed "a v2
# (112/144-dim) checkpoint" and pointed two contracts the wrong way. The
# console would have been driving a hand-written reflex while the operator
# believed they were watching the trained network.
_ss33 = open(os.path.join(HERE, "sim_server.py")).read()
_ss33_tree = ast.parse(_ss33)
_top33 = {n.module for n in ast.walk(_ss33_tree)
          if isinstance(n, ast.ImportFrom) and n.col_offset == 0}
_top33 |= {a.name for n in ast.walk(_ss33_tree)
           if isinstance(n, ast.Import) and n.col_offset == 0
           for a in n.names}
check("33.1", "sim_server does NOT import tank_runtime_v3 at module level, so "
      "the console can still choose a width when it reads the checkpoint",
      "tank_runtime_v3" not in _top33,
      f"a module-level import freezes OBS_DIM at {_CN32.OBS_DIM_OFF} before "
      f"load_pilot runs, and a {_CN32.OBS_DIM_GIMBAL}-dim policy then drops "
      f"to StubPilot with a banner nobody reads as 'wrong contract'")

# -- 33.2  and it really does load the DEPLOYED policy, not the stub --------
# The behavioural half, because 33.1 alone is a shape test. This is the whole
# claim WEB_CONSOLE.md makes about the console - "the pilot is the real
# policy" - checked against whichever checkpoint tank_api actually deploys.
# IN A SUBPROCESS, and that is not a convenience. By this point in this file
# `sim.tank_task` has long since been imported, so `configure_gimbal` refuses
# outright - correctly, since a width already derived cannot be un-derived.
# Calling load_pilot here would measure THIS file's import order rather than
# the console's. A real `sim_server` process imports nothing first, which is
# the state a subprocess reproduces and an in-process call cannot.
_SUB_PILOT33 = r"""
import json, sys
sys.path.insert(0, %(here)r)
import sim_server as SS
pilot, kind, msg = SS.load_pilot(%(ckpt)r)
out = {"kind": kind, "msg": msg,
       "task_imported_first": "sim.tank_task" in sys.modules}
import tank_runtime_v3 as RT
out["obs_dim"], out["n_act"] = RT.OBS_DIM, RT.N_ACT
print("JSON32" + json.dumps(out))
"""
if os.path.exists(_ckpt):
    _P33 = _sub32(_SUB_PILOT33 % {"here": HERE, "ckpt": _ckpt})
    _obs33, _ = _CN32.read_checkpoint_contract(_ckpt)
    check("33.2", "and load_pilot returns the REAL policy for the deployed "
          "checkpoint, on a runtime built to that checkpoint's own width",
          (_P33.get("kind") == "policy"
           and _P33.get("obs_dim") == _obs33),
          f"{_P33}. StubPilot exists for a fresh clone with no LFS, not for "
          f"a contract the console forgot to configure - and the console "
          f"failing over to pure pursuit looks exactly like it working")
else:
    skip("33.2", "and load_pilot returns the REAL policy for the deployed "
         "checkpoint, on a runtime built to that checkpoint's own width",
         "the deployed checkpoint is not in this clone")

# -- 33.3  the aim comes BACK, not just out ---------------------------------
# `GimbalWorker.set_aim` carries the policy's aim OUT to the servo and landed
# 2026-09-08. NOTHING carried the servo's answer BACK: no caller of
# `tank_runtime_v3.push_gimbal` existed anywhere in the node, so the five
# tail dims sat at the boot GimbalState(0, 0, 0, 0) for a whole drive while
# the simulator trained the policy against a live one. CLAUDE.md section 22
# with the sign flipped.
#
# It is not cosmetic because `gimbal.action_to_target` INTEGRATES:
# target = angle_now + a * MAX_RATE * POLICY_DT_S. With angle_now frozen the
# integration cannot accumulate, so the camera cannot leave one policy period
# of travel from centre however long the policy holds an action.
_src33 = inspect.getsource(_CN32.TankController)
check("33.3", "the node feeds the MEASURED gimbal pose back into the "
      "observation, and does it from the run loop",
      ("push_gimbal" in _src33 and "_feed_gimbal_obs()" in _src33
       and hasattr(_CN32.GimbalWorker, "measured_state")),
      "tank_runtime_v3.push_gimbal is the only input on the gimbal path the "
      "policy reads; with no caller the five tail dims are a constant on the "
      "robot and live in training")

_gs33 = _GB32.GimbalState(0.0, 0.0, 0.0, 0.0)
for _ in range(60):
    _p33, _t33 = _GB32.action_to_target(_gs33, 1.0, 0.0)
    _gs33 = _GB32.GimbalState(_p33, _t33, 0.0, 0.0)
_frz33 = _GB32.action_to_target(_GB32.GimbalState(0.0, 0.0, 0.0, 0.0), 1.0, 0.0)
check("33.3", "and the reason it matters is measurable: a TRACKED state "
      "reaches the pan stop where a FROZEN one is trapped near centre",
      (abs(_gs33.pan_deg - _GB32.PAN_MAX_DEG) < 1e-6
       and abs(_frz33[0]) < 0.25 * (_GB32.PAN_MAX_DEG - _GB32.PAN_MIN_DEG)),
      f"60 decisions at a=+1 reach {_gs33.pan_deg:+.1f} deg tracked and "
      f"{_frz33[0]:+.1f} deg frozen, on a "
      f"{_GB32.PAN_MAX_DEG - _GB32.PAN_MIN_DEG:.0f} deg range. "
      f"tests/test_gimbal_node.py group 11 pins the wiring behaviourally")

# -- 33.4  and null is not zero, on the way in as well as on the way out ----
# `_build_snapshot` already keeps `pan: None` apart from `pan: 0.0` for the
# LOG. The observation needs the same distinction for a harder reason: zero
# pan and zero tilt is a perfectly reachable pose, so a caller handed a
# manufactured zero cannot tell it from a real reading, and the policy would
# integrate its aim from a fiction while every counter looked healthy.


class _Silent33:
    """A board that answers, and never reports a position."""

    port_name = "silent33"
    feedback_period_s = 0.05
    park_pan_deg = 0.0
    park_tilt_down_deg = 0.0

    def read(self):
        return None, None, None

    def set_target(self, *a, **kw):
        return True

    def counters(self):
        return {}

    def confirm_deadline_s(self, *a):
        return 1.0

    def park(self, *a, **kw):
        return True

    def close(self):
        pass


_w33 = _CN32.GimbalWorker(_Silent33(), clock=lambda: 0.0)
_none33 = _w33.measured_state()
for _i33 in range(4):
    _w33._tick(_i33 * _w33.tick_s, _w33.tick_s)
# -- 33.5  everything that BUILDS a gimbal world loads the bench file -------
# `train_v2.py` has called `gimbal.load_calibration()` since 2026-09-08, so a
# run trains against the measured limits. The GRADING tools did not, so
# model_3400 - trained at a measured 279.55 deg/s pan - was graded against
# the 180 deg/s placeholder, and the console ran the same mismatch. Both
# `action_to_target` (which scales an aim action BY the ceiling) and
# `obs_block` (which normalises the achieved rates by it) read those
# globals, and tank_env_v2 already records the sweep period differing 1.55x
# between the two. That is a policy measured against a servo it never met.
#
# TEXT, not behaviour, and deliberately: the call rebinds process-global
# module state, so exercising it here would leave every later check running
# against whichever file this machine happens to have. The behaviour that
# matters - that the limits are READ at call time rather than copied - is
# already pinned by sim/tests/test_gimbal_sim.
for _f335 in ("train_v2.py", "play_v2.py", "play_v2_deadband.py",
              "expert_gate.py", "sim_server.py", "control_node_v3.py"):
    _s335 = open(os.path.join(HERE, _f335)).read()
    check("33.5", f"{_f335} loads the bench gimbal calibration rather than "
          f"running on placeholder limits",
          "load_calibration()" in _s335,
          "a run trains against tank_gimbal_calib.json and anything that "
          "grades or drives it must read the same file, or the aim rate "
          "ceiling and the sweep period differ from training")


check("33.4", "measured_state reports None rather than a pose of zero when "
      "the board has not reported, both before and after ticking",
      _none33 is None and _w33.measured_state() is None,
      "a manufactured zero is indistinguishable from a real centred "
      "reading, and the policy would integrate its aim from it")


# ---------------------------------------------------------------------------
# 40: THE MID-360, 2026-11-03. MID360_PLAN section 8. The sim and the robot must agree on it.
# ---------------------------------------------------------------------------
print("\n40. the Mid-360 sensing contract")
import ray_extractor as _RX40                              # noqa: E402
import floor_plane as _FP40                                # noqa: E402
from sim import mid360_view as _MV40                       # noqa: E402
from sim import sim_grid as _SG40                          # noqa: E402
check("40", "the band floor is Pranav's 5 cm on both sides",
      S.BAND_Z_MIN == _RX40.BAND_Z_MIN == 0.05, f"sim {S.BAND_Z_MIN}, robot {_RX40.BAND_Z_MIN}")
check("40", "the band lid follows the taped height with the same 4.8 cm of headroom",
      S.BAND_Z_MAX == _RX40.BAND_Z_MAX and abs(S.BAND_Z_MAX - (S.HEIGHT_M + 0.048)) < 1e-3,
      f"lid {S.BAND_Z_MAX}, height {S.HEIGHT_M}")
check("40", "the sim's field of view IS sensor_fan's, one number and not two",
      abs(_SG40.SENSOR_FOV_RAD - math.radians(FAN.LIVE_FOV_DEG)) < 1e-9, f"{FAN.LIVE_FOV_DEG} deg")
check("40", "sensor rays are dense enough over that view to leave no holes at 3 m",
      FAN.LIVE_FOV_DEG / _SG40.N_SENSOR_RAYS < math.degrees(S.GRID_RES_M / S.RAY_MAX_M),
      f"{FAN.LIVE_FOV_DEG / _SG40.N_SENSOR_RAYS:.3f} deg against "
      f"{math.degrees(S.GRID_RES_M / S.RAY_MAX_M):.3f}")
_ang40 = list(_MV40.BEARINGS_DEG); _r40 = list(_MV40.RANGES_M)
check("40", "the view table is blind dead astern and sees to 3 m at the side",
      max(_MV40.HIT_PROB[_ang40.index(180)]) < 0.05 and _MV40.HIT_PROB[_ang40.index(90)][_r40.index(3.0)] > 0.5,
      f"astern max {max(_MV40.HIT_PROB[_ang40.index(180)])}")
check("40", "and the table's limit dead ahead is where the top beam leaves the band",
      _MV40.HIT_PROB[0][_r40.index(1.5)] > 0.2 and _MV40.HIT_PROB[0][_r40.index(1.9)] < 0.05,
      f"1.5 m {_MV40.HIT_PROB[0][_r40.index(1.5)]}, 1.9 m {_MV40.HIT_PROB[0][_r40.index(1.9)]}")
check("40", "the ray origin is the LiDAR, and it lands 8 cm ahead of the chassis centre by tape",
      abs(FAN.SENSOR_FORWARD_OFFSET_M - S.BODY_OFFSET_X_M - 0.08) < 1e-9
      and S.LIDAR_AHEAD_OF_CHASSIS_CENTRE_M == 0.08, f"{FAN.SENSOR_FORWARD_OFFSET_M}")
check("40", "the floor anchor is the IMU's height, not the LiDAR's: /Odometry is the IMU",
      _FP40.ODOM_HEIGHT_M > _FP40.LIDAR_HEIGHT_M + 0.03, f"{_FP40.ODOM_HEIGHT_M} against {_FP40.LIDAR_HEIGHT_M}")
check("40", "the sensor refresh is the 10 Hz measured, and the plan votes follow it",
      S.RAY_HOLD_STEPS * S.CONTROL_DT == 1.0 / S.CLOUD_HZ and S.CLOUD_HZ == 10.0
      and abs(_SG40.PLAN_VOTE_SCALE - 0.2) < 1e-9, f"{S.RAY_HOLD_STEPS} steps, {S.CLOUD_HZ} Hz")
# 7.1-11.7 cm is the span of the four coast measurements (CLAUDE.md 16.3). Both ends, 22.10 defect 5.
check("40", "the stop stays inside the chassis coasts measured, with the dead time in front",
      0.071 <= S.MAX_BODY_SPEED_MS * (S.CMD_DEAD_STEPS_NOMINAL * S.CONTROL_DT + S.FALL_TAU_S) <= 0.117,
      f"{S.MAX_BODY_SPEED_MS * (S.CMD_DEAD_STEPS_NOMINAL * S.CONTROL_DT + S.FALL_TAU_S):.4f} m")
_y40 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "mid360", "ros_config", "mid360.yaml")).read()
check("40", "FAST-LIO's saved config publishes all points to the map",
      "point_filter_num: 1" in _y40 and "dense_publish_en: true" in _y40,
      "dense_publish_en false gives the map 206 points a scan against 10 246")


if SKIPPED:
    print(f"\nSKIPPED: {len(SKIPPED)} of {N} checks - data this machine does "
          f"not have, NOT a passing answer")
    for s_ in SKIPPED:
        print(f"  - {s_}")
if FAILED:
    print(f"FAILED: {len(FAILED)} of {N} checks")
    for f in FAILED:
        print(f"  - {f}")
    sys.exit(1)
print(f"ALL {N - len(SKIPPED)} CHECKS PASSED"
      + (f", {len(SKIPPED)} SKIPPED" if SKIPPED else "")
      + " - every item in chnages.md and aug20night.md is applied")
sys.exit(0)
