"""view_v2.py - WATCH the analytic sim drive, inside Isaac Sim.

Training itself never opens Isaac Sim (decision D1: the body is analytic).
This viewer is the other half of D1: "keep Isaac Lab for the viewer, set
root states directly". It launches the Isaac Sim GUI, builds each
procedurally generated room as real 3D geometry, references the tank USD,
and every frame PUPPETS the tank prim from the analytic sim's pose. No
physics runs at all - what moves the tank is exactly the model that
training uses, so what you see is what the policy trains against.

Run FROM C:/IsaacLab, WITHOUT --headless, so the window opens:

  .\\isaaclab.bat -p C:/tank_rl/view_v2.py --num_envs 4

Loads the NEWEST checkpoint under C:/IsaacLab/logs/tank_v2 automatically,
or pass one explicitly:

  .\\isaaclab.bat -p C:/tank_rl/view_v2.py --num_envs 4 ^
      --checkpoint checkpoints/2026-08-30_15-40-11/model_4000.pt

With --random it drives on policy noise alone (useful to compare "before").

What you are looking at, per environment (colours FIXED 2026-08-18: the
old viewer extruded every occupied cell to wall height, so a 35 mm shoe
rendered as a 2 m pillar and the drive-over items were not drawn at all):
  grey         walls, partitions, alcoves - 2 m, always visible
  orange       SHORT solid objects inside the 0.07-0.48 m sensing band
               (boxes, bags, legs) drawn at their TRUE height
  red          THE TRAP: solid, 33-70 mm, taller than the ground clearance
               so it stops the tank, shorter than the band so the main fan
               cannot see it. Only the low channel reports these
  yellow-green thin plates: drive-over items under 33 mm (cables, socks).
               The tank crosses them but is slowed and yawed doing so
  red spheres  dynamic obstacles (curriculum level 5+), people and pets at
               0.15-0.60 m/s (slowed 2026-08-18 from 0.5-1.5)
  green sphere the current goal (the tank must SETTLE inside 0.25 m of it)
  cyan spheres the two waypoints the policy is chasing (0.5 m / 1.2 m
               lookaheads on the route planned from its OWN accumulated map)
  the tank     driving on the measured dynamics: asymmetric lag, int8
               quantisation, yaw pull, EMA-filtered commands

Close the window (or Ctrl+C the terminal) to stop.
"""

import argparse
import glob
import os
import re
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tank v2 visual viewer")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--checkpoint", type=str, default="",
                    help="rsl_rl checkpoint; default: newest in logs/tank_v2")
parser.add_argument("--random", action="store_true",
                    help="ignore the checkpoint and drive on noise")
parser.add_argument("--level", type=int, default=2,
                    help="curriculum level 0..7 for every environment")
parser.add_argument("--seed", type=int, default=3)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ---- everything below runs after the app is up ----------------------------
import time

import numpy as np
import torch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt
import omni.usd

# Import the sim package that lives NEXT TO THIS FILE, not a copy somewhere
# else. This used to be a hard-coded "C:/tank_rl", which silently ran the
# viewer against a stale sim/ that predated the 144-dim observation, the
# obstacle heights and the low channel (caught 2026-08-18: AttributeError
# on height_static). The repo folder is the source of truth.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import tank_spec_sim as S                 # noqa: E402
from sim.tank_task import N_ACT, OBS_DIM, TankTask  # noqa: E402
from sim.world_gen import MAX_DYNAMIC              # noqa: E402

TANK_USD = "C:/tank_rl/Final_Tank_Tuned.usd"
ENV_SPACING = 10.0
WALL_HEIGHT = 0.30
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def newest_checkpoint() -> str:
    best, best_key = "", (-1.0, -1)
    for p in glob.glob("C:/IsaacLab/logs/tank_v2/*/model_*.pt"):
        m = re.search(r"model_(\d+)\.pt$", p)
        key = (os.path.getmtime(os.path.dirname(p)), int(m.group(1)))
        if key > best_key:
            best, best_key = p, key
    return best


def load_actor(path: str) -> torch.nn.Module:
    """The rsl_rl 3.0.1 actor: keep 'actor.' keys, strip, load strict."""
    net = torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 64), torch.nn.ELU(),
        # DERIVED: 2 with the gimbal off, 4 with it on. strict=True below
        # then rejects a checkpoint of the other width LOUDLY, which is the
        # failure CLAUDE.md 18.1 asked for and did not get when two stale
        # defaults loaded a superseded 258-dim policy in silence.
        torch.nn.Linear(64, N_ACT),
    )
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    sd = {k[len("actor."):]: v for k, v in ckpt["model_state_dict"].items()
          if k.startswith("actor.")}
    net.load_state_dict(sd, strict=True)
    net.eval()
    print(f"[view_v2] loaded actor from {path} (iteration {ckpt.get('iter')})")
    return net


# ------------------------------------------------------------- stage setup

stage: Usd.Stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
world = UsdGeom.Xform.Define(stage, "/World")

light = UsdLux.DistantLight.Define(stage, "/World/sun")
light.CreateIntensityAttr(3000.0)
UsdGeom.XformCommonAPI(light.GetPrim()).SetRotate((45.0, 0.0, 30.0))
dome = UsdLux.DomeLight.Define(stage, "/World/dome")
dome.CreateIntensityAttr(500.0)

# one grey floor under everything
n_side = int(np.ceil(np.sqrt(args.num_envs)))
extent = n_side * ENV_SPACING + 4.0
floor = UsdGeom.Mesh.Define(stage, "/World/floor")
floor.CreatePointsAttr(Vt.Vec3fArray([
    Gf.Vec3f(-2.0, -2.0, 0.0), Gf.Vec3f(extent, -2.0, 0.0),
    Gf.Vec3f(extent, extent, 0.0), Gf.Vec3f(-2.0, extent, 0.0)]))
floor.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
floor.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
floor.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.35, 0.35, 0.38)]))


def env_origin(e: int):
    return (ENV_SPACING * (e % n_side), ENV_SPACING * (e // n_side))


def set_pose(prim, x, y, z, yaw_deg):
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(float(x), float(y), float(z)))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))


# Colours by what the SENSOR can do with the object, not by what it is.
COL_WALL = Gf.Vec3f(0.55, 0.55, 0.60)     # 2 m, always in band
COL_BAND = Gf.Vec3f(0.95, 0.55, 0.15)     # short, inside 0.07-0.48: main fan sees it
COL_TRAP = Gf.Vec3f(0.90, 0.15, 0.15)     # 33-70 mm: solid AND invisible to the main fan
COL_LOW = Gf.Vec3f(0.75, 0.85, 0.20)      # under 33 mm: drive-over, low channel only
LOW_DRAW_H = 0.012                        # plates this thick so they are visible at all


def _boxes(cells, ox, oy, res, heights, colour, pts, counts, idxs, cols):
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
             (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    for (ix, iy), hz in zip(cells, heights):
        base = len(pts)
        for z in (0.0, float(hz)):
            for cx, cy in corners:
                pts.append(Gf.Vec3f(ox + (ix + cx) * res,
                                    oy + (iy + cy) * res, z))
        for f in faces:
            counts.append(4)
            idxs.extend(base + np.array(f))
            cols.append(colour)


def build_room_mesh(e: int, occ: np.ndarray, res: float,
                    height: np.ndarray = None) -> None:
    """One Mesh prim of boxes for every occupied cell that touches free
    space, drawn at its TRUE height and coloured by sensor class, plus thin
    plates for the drive-over items (which are not in `occ` at all).

    Before 2026-08-18 every cell was extruded to WALL_HEIGHT and the low
    items were skipped, which made the world look like it had no small
    obstacles when it in fact had them in 92-100% of rooms from level 2."""
    path = f"/World/env_{e}/room"
    stage.RemovePrim(Sdf.Path(path))
    ox, oy = env_origin(e)
    if height is None:
        height = np.where(occ, WALL_HEIGHT, 0.0).astype(np.float32)

    pad = np.pad(~occ, 1)                     # free-space mask, padded
    shell = occ & (pad[:-2, 1:-1] | pad[2:, 1:-1]
                   | pad[1:-1, :-2] | pad[1:-1, 2:])
    pts, counts, idxs, cols = [], [], [], []

    hs = height
    solid = np.argwhere(shell)
    hsol = np.array([hs[ix, iy] for ix, iy in solid]) if len(solid) else np.zeros(0)
    walls = solid[hsol >= 1.0]
    band = solid[(hsol >= 0.07) & (hsol < 1.0)]
    trap = solid[(hsol > 0.033) & (hsol < 0.07)]
    _boxes(walls, ox, oy, res, [WALL_HEIGHT] * len(walls), COL_WALL,
           pts, counts, idxs, cols)
    _boxes(band, ox, oy, res, [hs[ix, iy] for ix, iy in band], COL_BAND,
           pts, counts, idxs, cols)
    _boxes(trap, ox, oy, res, [hs[ix, iy] for ix, iy in trap], COL_TRAP,
           pts, counts, idxs, cols)
    # drive-over items: present in height, ABSENT from occ by design
    low = np.argwhere((hs > 0.0) & (hs <= 0.033) & ~occ)
    _boxes(low, ox, oy, res, [LOW_DRAW_H] * len(low), COL_LOW,
           pts, counts, idxs, cols)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in idxs]))
    dc = mesh.CreateDisplayColorAttr(Vt.Vec3fArray(cols))
    dc.SetMetadata("interpolation", "uniform")   # one colour per face


def sphere(path: str, radius: float, rgb) -> Usd.Prim:
    sp = UsdGeom.Sphere.Define(stage, path)
    sp.CreateRadiusAttr(radius)
    sp.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))
    return sp.GetPrim()


# ------------------------------------------------------------- the task

task = TankTask(args.num_envs, n_cells=160, res=S.GRID_RES_M,
                device=DEVICE, seed=args.seed)
lv = torch.full((args.num_envs,), int(args.level), dtype=torch.long,
                device=DEVICE)
task.reset_idx(torch.arange(args.num_envs, device=DEVICE), level=lv)

policy = None
if not args.random:
    ck = args.checkpoint or newest_checkpoint()
    if ck:
        policy = load_actor(ck)
    else:
        print("[view_v2] no checkpoint found under logs/tank_v2 - driving "
              "on RANDOM actions (same as --random)")

tank_prims, goal_prims, wp_prims, dyn_prims = [], [], [], []
for e in range(args.num_envs):
    UsdGeom.Xform.Define(stage, f"/World/env_{e}")
    build_room_mesh(e, task.world.static[e].cpu().numpy(), task.res,
                    task.world.height_static[e].cpu().numpy())
    # The referenced USD brings its OWN xformOp stack, which
    # XformCommonAPI refuses to drive ("incompatible xformable"). So the
    # reference goes on a CHILD and we move a clean parent Xform.
    tp = UsdGeom.Xform.Define(stage, f"/World/env_{e}/tank").GetPrim()
    inner = stage.DefinePrim(f"/World/env_{e}/tank/body", "Xform")
    inner.GetReferences().AddReference(TANK_USD)
    tank_prims.append(tp)
    goal_prims.append(sphere(f"/World/env_{e}/goal", 0.07, (0.1, 0.9, 0.2)))
    wp_prims.append((sphere(f"/World/env_{e}/wp1", 0.05, (0.2, 0.8, 0.9)),
                     sphere(f"/World/env_{e}/wp2", 0.035, (0.2, 0.6, 0.9))))
    dyn_prims.append([sphere(f"/World/env_{e}/dyn_{j}", 0.18, (0.9, 0.2, 0.2))
                      for j in range(MAX_DYNAMIC)])

print(f"[view_v2] {args.num_envs} envs at level {args.level} on {DEVICE}; "
      f"close the window to stop")

# ------------------------------------------------------------- the loop

obs = task.observations()
b = torch.arange(args.num_envs, device=DEVICE)
frame = 0
while simulation_app.is_running():
    with torch.no_grad():
        if policy is not None:
            act = policy(obs.cpu()).clamp(-1.0, 1.0).to(DEVICE)
        else:
            act = torch.rand(args.num_envs, N_ACT, device=DEVICE) * 2.0 - 1.0
    obs, rew, done, info = task.step(act)

    if bool(done.any()):
        idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
        task.reset_idx(idx, level=lv[idx])
        obs = task.observations()
        for e in idx.tolist():
            build_room_mesh(e, task.world.static[e].cpu().numpy(), task.res,
                            task.world.height_static[e].cpu().numpy())

    gx = task.goals[b, task.goal_i, 0].cpu().numpy()
    gy = task.goals[b, task.goal_i, 1].cpu().numpy()
    x = task.dyn.x.cpu().numpy(); y = task.dyn.y.cpu().numpy()
    yaw = np.degrees(task.dyn.yaw.cpu().numpy())
    wp = task.wp.cpu().numpy()
    for e in range(args.num_envs):
        ox, oy = env_origin(e)
        set_pose(tank_prims[e], ox + x[e], oy + y[e], 0.0, yaw[e])
        set_pose(goal_prims[e], ox + gx[e], oy + gy[e], 0.10, 0.0)
        set_pose(wp_prims[e][0], ox + wp[e, 0, 0], oy + wp[e, 0, 1], 0.08, 0.0)
        set_pose(wp_prims[e][1], ox + wp[e, 1, 0], oy + wp[e, 1, 1], 0.08, 0.0)
        for j in range(MAX_DYNAMIC):
            on = bool(task.world.dyn_on[e, j])
            set_pose(dyn_prims[e][j],
                     ox + float(task.world.dyn_x[e, j]),
                     oy + float(task.world.dyn_y[e, j]),
                     0.18 if on else -5.0, 0.0)

    simulation_app.update()
    frame += 1
    if frame % 250 == 0:
        print(f"[view_v2] t={frame * S.POLICY_DT:6.1f} s sim,  "
              f"goals reached {int(task.reached.sum())},  "
              f"mean progress/step {float(info['terms']['progress'].mean()):+.4f}")

simulation_app.close()
