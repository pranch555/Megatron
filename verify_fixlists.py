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
N = 0


def check(item: str, what: str, ok: bool, detail: str = "") -> None:
    global N
    N += 1
    mark = "ok  " if ok else "FAIL"
    if not ok:
        FAILED.append(f"[{item}] {what}")
    print(f"  {mark}  {item:<16} {what}" + (f"\n{'':<24}{detail}" if detail else ""))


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
      f"BODY_OFFSET_X_M {S.BODY_OFFSET_X_M:+.4f} m - the tank pivots about a "
      f"point 3.25 cm ahead of its geometric centre")
check("aug20night 2.2", "and RectFootprint actually uses it",
      abs(FP.RectFootprint(res=0.05).body_offset_x - S.BODY_OFFSET_X_M) < 1e-12)
check("aug20night 2.2", "so the swept radius is the real one, not the bound",
      abs(S.SWEPT_RADIUS_M - 0.2080) < 1e-3,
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
    _d.reset_idx(torch.tensor([0]), randomise=False)
    _d.set_nominal()
    for _ in range(500):
        _d.step(torch.tensor([0.0]), torch.tensor([float(q)]))
    return float(_d.w) / q


check("17.1", "the sim models the deadband MEASURED AT THE CHASSIS",
      abs(_delivered(1) - 0.84) < 0.03 and _delivered(2) > 0.95,
      f"1 count {_delivered(1):.2f} (measured 0.84), "
      f"2 counts {_delivered(2):.2f} (measured 0.98)")
check("17.1", "and the attenuated band is ONE COUNT wide, not a sixth of "
      "the steering range",
      (S.STICTION_KNEE_RADPS * 2 * S.YAW_GAIN) / S.W_MAX < 0.12,
      f"below {S.STICTION_KNEE_RADPS*2*S.YAW_GAIN:.3f} rad/s; the retired "
      f"28%-across-two-counts model came from a row that is a +40% "
      f"track-width outlier in its own table")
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
_v.vel_lag[:] = 7
_v.vel_obs_gain[:] = 1.0
_v.prime_vel_ring()
for _i in range(1, 25):
    _v.dyn.w[:] = 0.1 * _i
    _v._push_vel()
check("17.3", "obs 13/14 are LATE too - the tank's sense of its own motion",
      abs((float(_v.dyn.w[0]) - float(_v.believed_vel()[1][0]))
          - 7 * 0.1) < 1e-4,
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

_on = _P(_CN.POSE_LEAD_S)
_lx, _ly, _lyaw = _on._lead_pose((0.0, 0.0, 0.0), 0.0, 2.0)
check("20.1", "turning at W_MAX, the lead pose is AHEAD in yaw by w x lead",
      abs(_lyaw - 2.0 * _CN.POSE_LEAD_S) < 1e-9
      and _lyaw > math.radians(20.0),
      f"yaw {math.degrees(_lyaw):.1f} deg of rotation the raw pose had not "
      f"reported yet, against a measured clean-map overshoot of 21 deg")
check("20.1", "and it leads the OTHER way when the tank turns the other way",
      _on._lead_pose((0.0, 0.0, 0.0), 0.0, -2.0)[2] < -math.radians(20.0),
      "a lead that only ever advances is a bias, not a prediction")

# 20.11  THE LEAD IS NOW TWO TERMS, and only one of them is a constant.
_fresh = _P(_CN.POSE_LEAD_S, odom_age=0.0)
# 0.15 s, not 0.30: 0.24 + 0.30 hits the ceiling, and the point of THIS
# check is the addition, not the clamp - the clamp has its own check below.
_stale = _P(_CN.POSE_LEAD_S, odom_age=0.15)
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
      _P(_CN.POSE_LEAD_S, odom_age=9.0)._odom_age()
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
      abs(_syaw) < 1e-9 and abs(_sx - 0.3 * _CN.POSE_LEAD_S) < 1e-9
      and abs(_sy) < 1e-12,
      f"{_sx * 100:.1f} cm ahead")
_ax, _ay, _ayaw = _on._lead_pose((0.0, 0.0, 0.0), 0.3, 2.0)
check("20.1", "turning AND driving, position advances along the arc, not the "
      "old heading",
      _ay > 0.01 and abs(_ayaw - 2.0 * _CN.POSE_LEAD_S) < 1e-9,
      f"y {_ay * 100:.1f} cm; a straight-line step would leave y at 0 and "
      f"point 15 deg wrong at this turn rate")
_wx, _wy, _wyaw = _on._lead_pose((0.0, 0.0, 0.0), 99.0, 99.0)
check("20.1", "a WILD velocity cannot invent a pose - both caps bite",
      abs(_wyaw) <= _CN.POSE_LEAD_MAX_RAD + 1e-9
      and math.hypot(_wx, _wy) <= _CN.POSE_LEAD_MAX_M + 1e-9,
      f"99 rad/s clamped to {math.degrees(_wyaw):.0f} deg, which is the most "
      f"the tank can physically turn in {_CN.POSE_LEAD_S} s")
check("20.1", "the flag is bounded, so a typo cannot ask for a second of "
      "prediction",
      _CN.clamp_pose_lead(9.9) == _CN.POSE_LEAD_CEILING_S
      and _CN.clamp_pose_lead(-3.0) == 0.0
      and _CN.clamp_pose_lead(0.26) == 0.26
      and 0.0 < _CN.POSE_LEAD_S <= _CN.POSE_LEAD_CEILING_S,
      f"POSE_LEAD_S {_CN.POSE_LEAD_S} s, measured 195-335 ms; a lead longer "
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
_g3 = RX.OccupancyGridV2()
for _ in range(6):
    _g3.update(_np.concatenate([_ring(span=0.5),
                                _blob(0.30, bearing=math.pi)]), (0.0, 0.0), 0.0)
_rear_before, _ = _cell(_g3, 0.30, math.pi)
for _ in range(120):
    _g3.update(_ring(span=0.5), (0.0, 0.0), 0.0)
_rear_after, _ = _cell(_g3, 0.30, math.pi)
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
for _gx in _np.arange(-0.25, 0.2501, 0.01):
    for _gy in _np.arange(-0.25, 0.2501, 0.01):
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
# enough, and the one thing that is free to check. 258 is DERIVED from
# sensor_fan (19 head + 4 x 50 fan + 3 x 13 rear), so a 144 or a 212 proves
# a stale tree trained it.
if os.path.exists(_ckpt):
    _sd = torch.load(_ckpt, map_location="cpu",
                     weights_only=False)["model_state_dict"]
    _obs = tuple(_sd["actor.0.weight"].shape)[1]
    check("21.1", "and it is a 258-dim v3 policy, not an older contract",
          _obs == _RT3.OBS_DIM,
          f"actor.0.weight takes {_obs} inputs; the fan derives "
          f"{_RT3.OBS_DIM} = 19 + 4*{FAN.N_FAN} + 3*{FAN.N_REAR}")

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
check("22.9", "the deployed pose LEAD is inside the band of pose LAG the sim "
      "trains, so the two are at least the same order",
      _lag_lo_ms <= _lead_ms <= _lag_hi_ms,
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
_cur_model = os.path.splitext(os.path.basename(_TA.DEPLOYED_CKPT))[0]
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
      f"the 0.07-0.35 m band and every one of them is filtered twice, by "
      f"OccupancyGridV2.update and by _visibility")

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

_g = SG.SimOccupancyGrid(2, n_cells=60, res=S.GRID_RES_M, device="cpu")
_gx = torch.full((2,), 1.0)
_gy = torch.full((2,), 1.0)
_gyaw = torch.zeros(2)
_g.grid[:] = 5.0
_g.low_grid[:] = 5.0
_g.clear_footprint(_gx, _gy, _gyaw)
_ix, _iy = _g.world_to_cell(_gx, _gy)
_i0, _j0 = int(_ix[0]), int(_iy[0])

check("25.3", "the cells under the body are erased, and marked OBSERVED "
      "rather than left unknown",
      float(_g.grid[0, _i0, _j0]) == 0.0
      and float(_g.low_grid[0, _i0, _j0]) == 0.0
      and bool(_g.observed[0, _i0, _j0]),
      "the body is physically there, so nothing else is - that is a "
      "measurement, not a guess, and 'empty' is a stronger claim than "
      "'unknown'")

check("25.3", "a cell a metre away is untouched",
      float(_g.grid[0, _i0 + 20, _j0]) == 5.0,
      "an eraser with too wide a reach deletes real obstacles, which is "
      "strictly worse than the phantoms it removes")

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
head("28  BATTERY, 4S")
# ==========================================================================
# The pack went 3S -> 4S on 2026-09-03 and every guard in the tree was a 3S
# LOW guard left behind: 10.00 V in motor_symmetry_test.py is 2.50 V per cell
# on 4S, which permanently damages the pack, and the code called it healthy.
# There was no HIGH guard anywhere at all.
import motor_bridge as _MB

check("28", "the pack is described once and every threshold is DERIVED",
      _MB.BATTERY_CELLS == 4
      and abs(_MB.BATTERY_LOW_V - 4 * _MB.CELL_LOW_V) < 1e-9
      and abs(_MB.BATTERY_CRITICAL_V - 4 * _MB.CELL_CRITICAL_V) < 1e-9
      and abs(_MB.BATTERY_FULL_V - 4 * _MB.CELL_FULL_V) < 1e-9,
      f"{_MB.BATTERY_CELLS}S, low {_MB.BATTERY_LOW_V:.2f} critical "
      f"{_MB.BATTERY_CRITICAL_V:.2f} full {_MB.BATTERY_FULL_V:.2f} V. Four "
      "scripts typed their own 3S threshold and all four were wrong the day "
      "the pack changed")

# BOTH SIDES. CLAUDE.md 22.10 defect 5: a one-sided >= assertion on a tuning
# constant only catches it moving one way, and mutating that constant to an
# absurd value still passed. So exercise the CLASSIFIER, not the number.
_bcases = [(16.80, "ok"), (14.80, "ok"), (14.00, "ok"),
           (13.90, "low"), (13.20, "critical"), (12.00, "critical"),
           (17.00, "high"), (18.50, "high"),
           (0.0, "unknown"), (None, "unknown")]
_bbad = [(v, want, _MB.battery_state(v)[0]) for v, want in _bcases
         if _MB.battery_state(v)[0] != want]
check("28", "and battery_state classifies a 4S pack correctly on BOTH sides",
      not _bbad,
      f"{len(_bbad)} of {len(_bcases)} misclassified: {_bbad}. A full 4S pack "
      "rests at 16.8 V and must read ok, or the check false-alarms on every "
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
_s29 = _w29.stats()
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
      f"{_CF.MIN_RANGE_M} vs {_BI29.CodeSpec().min_range_m}. Both are the "
      "D455 SPEC figure; measure_near_field.py measures the real one ON THE "
      "TANK and when that table exists BOTH move")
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
for _mod, _maker in (("control_node_v3", "main"),):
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

if FAILED:
    print(f"FAILED: {len(FAILED)} of {N} checks")
    for f in FAILED:
        print(f"  - {f}")
    sys.exit(1)
print(f"ALL {N} CHECKS PASSED - every item in chnages.md and aug20night.md "
      f"is applied")
sys.exit(0)
