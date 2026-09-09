"""play_v2.py - grade a trained policy. Deterministic, fixed difficulty.

Training metrics cannot tell you whether a policy is good:

  - they are collected WITH exploration noise; deployment runs the mean action
  - they are collected against a MOVING curriculum, so a rising reward can
    just mean the rooms got easier
  - CLAUDE.md section 5: "Adaptive-population ratios overstate
    fixed-difficulty performance (selection effect)"

So this script freezes the curriculum at one level, drives the deterministic
mean action, and reports RETRAIN_PLAN section P.

WHAT IT MEASURES (P.5 - "so that clean is a number rather than an impression")

  path ratio          driven path length / straight line, PER GOAL LEG.
                      The best real hardware run was 1.02x.
  |dw/dt|             mean and peak yaw acceleration
  dither              yaw-rate sign changes per metre driven
  approach profile    speed over the final 1 m of a leg must DECREASE.
                      Reported as the fraction of arrivals that were
                      monotone, which is the settle behaviour the camera
                      will eventually need.
  clearance           the DISTRIBUTION of per-episode minimum clearance,
                      not the mean - the mean hides the near misses.
  time to goal        control steps per completed leg

and the outcome counts: success (settled at the FINAL goal), collision,
timeout, goals per episode.

USAGE (from C:/IsaacLab, no Isaac Sim app is launched - the body is analytic)

  .\\isaaclab.bat -p C:/tank_rl/play_v2.py --level 3 --num_envs 64 --episodes 200

  .\\isaaclab.bat -p C:/tank_rl/play_v2.py --level 4 --episodes 200 ^
      --checkpoint checkpoints/2026-09-09_04-44-42/model_3400.pt

Defaults to the newest checkpoint under whichever log root exists: the
Windows C:/IsaacLab/logs/tank_v2, the Colab Drive mount, or <repo>/logs/tank_v2
(and $TANK_LOG_ROOT overrides all three). On Colab, plain `python play_v2.py`
is enough - nothing here imports rsl_rl.
Add --csv out.csv to dump one row per episode.
Add --device cpu to keep the GPU free while a training run is going.

P.4 - THE HELD-OUT SCANNED ROOM, via --room:

  .\\isaaclab.bat -p C:/tank_rl/play_v2.py --room --num_envs 64 --episodes 100

RETRAIN_PLAN P.4 calls this "the number that answers 'can it go to any point
in the room', and nothing in the old validation set measured it". The room is
a Polycam scan of the real room, rasterised onto the same 5 cm lattice by
`sim/room_eval.py`, and the policy has never trained on it. Each episode is
ONE point-to-point leg between a start/goal pair the real wavefront planner
has already confirmed mutually reachable, so a failure is the policy's and
never an impossible request.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import tank_spec_sim as S                 # noqa: E402
from tank_api import deployed_ckpt_path            # noqa: E402
# sim.tank_task is imported INSIDE main(), not here. It derives OBS_DIM,
# N_ACT and PRICED_ACT from the gimbal mode at import time, and
# `S.configure_gimbal` RAISES once it has been imported - so a module-level
# import would freeze this script at the default mode (`off`, 258 dims, 2
# actions) and make `--gimbal` a flag that silently does nothing. That is
# the trap `train_v2.py` documents at its own deferred import, and it bit
# here on 2026-09-08: grading a 263-dim gimbal run was impossible because
# this file could only ever build a 258-dim world for it.


HERE = os.path.dirname(os.path.abspath(__file__))
COLAB_DRIVE = "/content/drive/MyDrive"


def log_roots() -> list:
    """Every place train_v2.py might have written a run folder.

    Same resolution order as train_v2.default_log_root(), but as a LIST: play
    is often run on a different machine from training (a Colab notebook
    grading a run whose Drive folder is mounted, say), so it searches all of
    them instead of picking one. $TANK_LOG_ROOT wins when it is set.
    """
    override = os.environ.get("TANK_LOG_ROOT", "").strip()
    if override:
        return [override]
    return [
        "C:/IsaacLab/logs/tank_v2",
        os.path.join(COLAB_DRIVE, "tank_rl", "logs", "tank_v2"),
        os.path.join(HERE, "logs", "tank_v2"),
    ]


def room_npz(explicit: str = "") -> str:
    """Find room_band.npz, the held-out Polycam scan used by --room.

    sim/room_eval.py hardcodes C:/tank_rl/room_band.npz, which exists only on
    the Windows training machine, so --room would die anywhere else. The file
    is not in this repo; copy it next to this script (or into the Drive folder)
    to run the P.4 exam off Windows.
    """
    if explicit:
        return explicit
    for p in (os.path.join(HERE, "room_band.npz"),
              os.path.join(COLAB_DRIVE, "tank_rl", "room_band.npz"),
              "C:/tank_rl/room_band.npz"):
        if os.path.exists(p):
            return p
    raise SystemExit(
        "--room needs room_band.npz, which is not in this repo. Searched:\n"
        f"  {os.path.join(HERE, 'room_band.npz')}\n"
        f"  {os.path.join(COLAB_DRIVE, 'tank_rl', 'room_band.npz')}\n"
        "  C:/tank_rl/room_band.npz\n"
        "Copy it from the Windows machine, or pass --room_npz <path>. "
        "Everything except --room works without it.")


def newest_checkpoint(roots=None) -> str:
    """Newest run folder, then the highest iteration inside it."""
    best, best_key = "", (-1.0, -1)
    for root in (roots or log_roots()):
        for p in glob.glob(os.path.join(root, "*", "model_*.pt")):
            m = re.search(r"model_(\d+)\.pt$", p)
            if m is None:
                continue
            key = (os.path.getmtime(os.path.dirname(p)), int(m.group(1)))
            if key > best_key:
                best, best_key = p, key
    return best


def _ckpt_gimbal_mode(path: str) -> str:
    """Which observation contract this checkpoint was trained under.

    Read from `actor.0.weight`, whose second dimension IS the observation
    width, so it is the checkpoint stating its own contract rather than a
    filename or a folder date being trusted. `control_node_v3` carries the
    same reader for the deployment path; the two are NOT shared, because
    this is the sim path and importing the node here would drag the whole
    deployment stack (grid, safety, world map) into a grading script. The
    pair is pinned instead, the way 21.9 pins LOW_CHANNEL_ENABLED.

    THE RUN RECORDS ITS OWN MODE and that is read FIRST. `train_v2` writes
    {"tank": {"gimbal": ..., "obs_dim": ..., ...}} into the checkpoint's
    `infos` slot for exactly this, because SCRIPTED AND LEARNED ARE BOTH 263
    WIDE with 4 actions - deliberately, so phase 2 can warm-start from phase
    1 with a plain --resume_ckpt - and no weight in the file separates them.
    The width is the FALLBACK, for checkpoints written before that metadata
    existed; there it cannot tell the two apart and says `learned`, which is
    the safe way round because both build an identical observation and an
    identical net and differ only in who aims the camera at run time.

    When both are present they are CROSS-CHECKED. A recorded contract that
    disagrees with the weights it ships beside is worse than no record at
    all, so it is refused rather than silently preferred.
    """
    try:
        ck = torch.load(path, weights_only=False, map_location="cpu")
        w = ck["model_state_dict"]["actor.0.weight"]
    except Exception as exc:                       # noqa: BLE001
        raise SystemExit(
            f"cannot read the contract from {path}: {exc}. Pass --gimbal "
            f"explicitly (off / scripted / learned).")
    n_obs = int(w.shape[1])
    rec = ((ck.get("infos") or {}).get("tank") or {})
    mode = rec.get("gimbal")
    if mode in ("off", "scripted", "learned"):
        if int(rec.get("obs_dim", n_obs)) != n_obs:
            raise SystemExit(
                f"{path} records gimbal `{mode}` with obs_dim "
                f"{rec.get('obs_dim')}, but its actor is {n_obs} wide. The "
                f"recorded contract and the weights disagree - pass --gimbal "
                f"explicitly and treat this checkpoint as suspect.")
        return mode
    if n_obs == S.obs_dim_for("off"):
        return "off"
    if n_obs == S.obs_dim_for("learned"):
        return "learned"
    raise SystemExit(
        f"{path} has a {n_obs}-wide observation, which is neither the "
        f"{S.obs_dim_for('off')} of `off` nor the "
        f"{S.obs_dim_for('learned')} of a gimbal run. This checkpoint was "
        f"trained against a different sensor_fan geometry and no --gimbal "
        f"value will make it load.")


def load_actor(path: str, device) -> torch.nn.Module:
    """The rsl_rl 3.0.1 actor. Its raw output IS the distribution mean, so
    calling it directly is the deterministic policy - no sampling."""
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
    ck = torch.load(path, weights_only=False, map_location="cpu")
    sd = {k[len("actor."):]: v for k, v in ck["model_state_dict"].items()
          if k.startswith("actor.")}
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval(), ck.get("iter", "?")


class Metrics:
    """Per-env accumulators, kept on the GPU. Only episode ends sync."""

    def __init__(self, n, device):
        z = lambda: torch.zeros(n, dtype=torch.float32, device=device)
        self.path = z()             # metres driven this episode
        self.leg_path = z()         # metres driven on the current goal leg
        self.leg_start = torch.zeros((n, 2), dtype=torch.float32,
                                     device=device)
        self.dw_sum = z()
        self.dw_peak = z()
        self.sign_flips = z()
        self.min_clear = torch.full((n,), 1e9, device=device)
        # CONTACT, counted over the WHOLE episode. info["collision"] is
        # "entered contact THIS step", so testing it only at the episode end
        # scores a collision solely when contact began on the very last step,
        # which for timeout-ended episodes is near never. That is how a run
        # with p1 min-clearance of 0.000 m reported 0.0% collisions.
        self.hits = z()             # contact ENTRIES this episode
        self.contact_steps = z()    # steps spent touching
        self.steps = z()
        self.leg_steps = z()
        # approach profile: peak speed in the 0.5-1.0 m band and the 0-0.5 m
        # band before an arrival; monotone means the near band is slower
        self.v_far = z()
        self.v_near = z()
        # completed-leg results, appended at each arrival
        self.leg_ratio = []
        self.leg_time = []
        self.leg_monotone = []

    def reset_idx(self, idx, x, y):
        for t in (self.path, self.leg_path, self.dw_sum, self.dw_peak,
                  self.sign_flips, self.steps, self.leg_steps,
                  self.hits, self.contact_steps,
                  self.v_far, self.v_near):
            t[idx] = 0.0
        self.min_clear[idx] = 1e9
        self.leg_start[idx, 0] = x[idx]
        self.leg_start[idx, 1] = y[idx]


def main():
    p = argparse.ArgumentParser(description="Tank v2 deterministic evaluation")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--log_root", type=str, default="",
                   help="where to look for run folders when --checkpoint is "
                        "not given. Empty means auto, see log_roots()")
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--episodes", type=int, default=200,
                   help="stop once this many episodes have FINISHED")
    # POLICY steps (12.5 Hz) since the 2026-08-20 decimation, not body
    # steps: 1500 of them is 120 s, twice a full 60 s episode.
    p.add_argument("--max_steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gimbal", type=str, default="auto",
                   choices=("auto", "off", "scripted", "learned"),
                   help="observation contract to build. auto reads it off "
                        "the checkpoint's first layer: 258 wide is `off`, "
                        "263 is a gimbal run. scripted and learned are BOTH "
                        "263x4, so auto cannot tell them apart and assumes "
                        "learned - pass the mode explicitly to grade a "
                        "scripted run.")
    p.add_argument("--nominal", action="store_true",
                   help="pin domain randomisation to the measured values")
    p.add_argument("--csv", type=str, default="")
    p.add_argument("--room", action="store_true",
                   help="RETRAIN_PLAN P.4: run in the HELD-OUT scanned room "
                        "instead of procedural ones, on verified-reachable "
                        "start/goal pairs. --level is ignored.")
    p.add_argument("--room_npz", type=str, default="",
                   help="path to room_band.npz for --room. Empty means look "
                        "next to this script, then the Colab Drive folder, "
                        "then C:/tank_rl/room_band.npz")
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available()
                       or "cpu" in args.device else "cpu")
    torch.manual_seed(args.seed)

    roots = [args.log_root] if args.log_root else log_roots()
    ck = args.checkpoint or newest_checkpoint(roots)
    if not ck:
        # Fall back to the DEPLOYED policy rather than dying. The log roots
        # are where TRAINING writes, so they are the right first look on a
        # box that trains; on the Jetson they hold at most a sanity run, and
        # refusing to grade the checkpoint the robot actually drives is a
        # worse answer than grading it. Not searched by mtime: the four run
        # folders in checkpoints/ all take their mtime from whenever the
        # tree was last checked out, so "newest folder" there means "newest
        # checkout", which is not a fact about any policy.
        ck = deployed_ckpt_path()
        if not os.path.exists(ck):
            print("no model_*.pt found. Searched:")
            for r in roots:
                print(f"  {r}")
            print(f"  {ck}   (tank_api.DEPLOYED_CKPT)")
            print("Pass --checkpoint, or --log_root, or set $TANK_LOG_ROOT.")
            return 1
        print("no run folder found; falling back to the DEPLOYED checkpoint")
    # THE CONTRACT COMES OFF THE CHECKPOINT, so grading cannot quietly build
    # the wrong world. 18.1's rule: a stale default is still a VALID name,
    # and `off` would load nothing here - it would fail strict=True with a
    # shape error, which is loud but leaves the run ungradeable.
    mode = args.gimbal
    if mode == "auto":
        mode = _ckpt_gimbal_mode(ck)
        print(f"gimbal     : {mode} (read off the checkpoint)")
    else:
        print(f"gimbal     : {mode} (from --gimbal)")
    S.configure_gimbal(mode)

    # THE BENCH GIMBAL, NOT THE PLACEHOLDERS. `train_v2.py` calls this, so a
    # run trains against the measured limits; until this line landed the
    # grading tools did not, and graded that policy against a gimbal with a
    # 1.55x different sweep period and a different rate ceiling. Both
    # `gimbal.action_to_target` (which scales an aim action BY the ceiling)
    # and `gimbal.obs_block` (which normalises the achieved rates by it) read
    # those globals, so grading on placeholders measures a policy against a
    # servo it never trained on. CLAUDE.md section 22 with a new device.
    import gimbal as _GBC                                      # noqa: PLC0415
    _GBC.load_calibration()
    if not _GBC.LIMITS_MEASURED and S.GIMBAL_ENABLED:
        print(f"WARNING: gimbal limits are PLACEHOLDERS "
              f"({_GBC.limits_source()}); this does NOT match a run trained "
              f"against a bench file. Run measure_gimbal.py.")

    global N_ACT, OBS_DIM, TankTask, to_sensor
    from sim.tank_task import (N_ACT, OBS_DIM, TankTask,   # noqa: E402
                               to_sensor)

    policy, it = load_actor(ck, dev)
    print(f"checkpoint : {ck}")
    print(f"iteration  : {it}")
    print(f"world      : " + ("HELD-OUT scanned room, one point-to-point leg "
                              "per episode (P.4)" if args.room else
                              f"procedural, level {args.level}, "
                              f"curriculum FROZEN"))
    print(f"envs       : {args.num_envs} on {dev}, deterministic mean action")
    print(f"randomised : {'no - nominal' if args.nominal else 'yes'}\n")

    n = args.num_envs
    task = TankTask(n, n_cells=160, res=S.GRID_RES_M, device=dev,
                    seed=args.seed)
    lv = torch.full((n,), args.level, dtype=torch.long, device=dev)
    idx_all = torch.arange(n, device=dev)
    task.reset_idx(idx_all, level=lv)
    if args.nominal:
        task.set_nominal()      # dynamics AND the two obs delays

    room = None
    if args.room:
        # P.4: the held-out Polycam scan of the real room. The policy has
        # never trained on this geometry - CLAUDE.md section 6 keeps it as a
        # clean benchmark. Pairs are pre-verified mutually reachable by the
        # same wavefront the policy's planner uses, so any failure here is
        # the policy's and never an impossible request.
        from sim.room_eval import load_room, sample_pairs, summary
        npz = room_npz(args.room_npz)
        print(f"room scan  : {npz}")
        print(summary(npz), "\n")
        occ_np, _, _ = load_room(res=S.GRID_RES_M, n_cells=160, npz_path=npz)
        room = sample_pairs(occ_np, n_pairs=max(100, args.episodes),
                            seed=args.seed)
        occ_t = torch.from_numpy(occ_np).to(dev)
        room_occ = occ_t.unsqueeze(0).expand(n, 160, 160).clone()
        room_ptr = [0]

        def install_room(idx):
            """Put the scanned room and one verified pair into `idx` envs."""
            task.world.static[idx] = room_occ[idx]
            task.world.truth[idx] = room_occ[idx]
            task.world.map[idx] = room_occ[idx]
            task.world.dyn_on[idx] = False
            for e in idx.tolist():
                (sx, sy), (gx, gy), _geo = room[room_ptr[0] % len(room)]
                room_ptr[0] += 1
                # the pair coordinates come from numpy as float64; the body
                # state is float32 and an index-put will not silently cast
                ft = dict(dtype=torch.float32, device=dev)
                task.dyn.reset_idx(torch.tensor([e], device=dev),
                                   x=torch.tensor([sx], **ft),
                                   y=torch.tensor([sy], **ft),
                                   yaw=torch.rand(1, **ft) * 2 * math.pi)
                task.n_goals[e] = 1              # ONE point-to-point leg
                task.goal_i[e] = 0
                task.goals[e, 0, 0] = gx
                task.goals[e, 0, 1] = gy
            task.settle[idx] = 0
            task.steps[idx] = 0
            task.reached[idx] = 0
            task.wp_paid[idx] = False
            mask = torch.zeros(n, dtype=torch.bool, device=dev)
            mask[idx] = True
            task.grid.reset_idx(idx)
            task.grid.prefill(to_sensor(task.world.map), task.dyn.x,
                              task.dyn.y, task.dyn.yaw, pivot=True,
                              env_mask=mask)
            task._replan(idx)
            task.prev_geo[idx] = (task._lookup(task.geo, task.dyn.x,
                                               task.dyn.y) * task.res)[idx]
            task._sense(env_mask=mask)

        install_room(idx_all)

    m = Metrics(n, dev)
    m.reset_idx(idx_all, task.dyn.x, task.dyn.y)
    prev_x, prev_y = task.dyn.x.clone(), task.dyn.y.clone()
    prev_w = task.dyn.w.clone()
    rows = []
    obs = task.observations()

    while len(rows) < args.episodes and int(m.steps.max()) < args.max_steps:
        with torch.no_grad():
            act = policy(obs).clamp(-1.0, 1.0)
        obs, rew, done, info = task.step(act)

        # ---- per-step accumulation, all on device ----------------------
        step_d = torch.hypot(task.dyn.x - prev_x, task.dyn.y - prev_y)
        m.path += step_d
        m.leg_path += step_d
        # per POLICY step now (S.POLICY_DT), which is the interval over
        # which the yaw rate actually changed between two decisions
        dw = (task.dyn.w - prev_w).abs() / S.POLICY_DT
        m.dw_sum += dw
        m.dw_peak = torch.maximum(m.dw_peak, dw)
        m.sign_flips += ((task.dyn.w * prev_w) < 0).float()
        clear = task.fp.clearance(task.world.truth, task.dyn.x, task.dyn.y,
                                  task.dyn.yaw)
        m.min_clear = torch.minimum(m.min_clear, clear)
        m.hits += info["collision"].float()
        m.contact_steps += info["contact"].float()
        m.steps += 1.0
        m.leg_steps += 1.0

        b = torch.arange(n, device=dev)
        gx = task.goals[b, task.goal_i, 0]
        gy = task.goals[b, task.goal_i, 1]
        d_goal = torch.hypot(gx - task.dyn.x, gy - task.dyn.y)
        far_band = (d_goal >= 0.5) & (d_goal < 1.0)
        near_band = d_goal < 0.5
        m.v_far = torch.where(far_band,
                              torch.maximum(m.v_far, task.dyn.v), m.v_far)
        m.v_near = torch.where(near_band,
                               torch.maximum(m.v_near, task.dyn.v), m.v_near)

        prev_x, prev_y = task.dyn.x.clone(), task.dyn.y.clone()
        prev_w = task.dyn.w.clone()

        # ---- a settled arrival closes a leg -----------------------------
        arr = info["arrived"]
        if bool(arr.any()):
            ai = torch.nonzero(arr, as_tuple=False).squeeze(-1)
            straight = torch.hypot(gx[ai] - m.leg_start[ai, 0],
                                   gy[ai] - m.leg_start[ai, 1])
            ok = straight > 0.3          # ignore degenerate near-zero legs
            if bool(ok.any()):
                sel = ai[ok]
                m.leg_ratio += (m.leg_path[sel] / straight[ok]).tolist()
                m.leg_time += m.leg_steps[sel].tolist()
                m.leg_monotone += (m.v_near[sel]
                                   <= m.v_far[sel] + 1e-6).float().tolist()
            m.leg_path[ai] = 0.0
            m.leg_steps[ai] = 0.0
            m.v_far[ai] = 0.0
            m.v_near[ai] = 0.0
            m.leg_start[ai, 0] = task.dyn.x[ai]
            m.leg_start[ai, 1] = task.dyn.y[ai]

        # ---- episode end -------------------------------------------------
        if bool(done.any()):
            di = torch.nonzero(done, as_tuple=False).squeeze(-1)
            path = m.path[di].tolist()
            flips = m.sign_flips[di].tolist()
            dwm = (m.dw_sum[di] / m.steps[di].clamp(min=1)).tolist()
            for k, e in enumerate(di.tolist()):
                if len(rows) >= args.episodes:
                    break
                rows.append({
                    # stuck is terminal-wedged; it used to fall through
                    # to "timeout" and hide there
                    "outcome": ("success" if bool(info["success"][e])
                                else "stuck" if bool(info["stuck"][e])
                                else "timeout"),
                    "hits": int(m.hits[e]),
                    "contact_steps": float(m.contact_steps[e]),
                    "goals": int(info["reached"][e]),
                    "steps": float(m.steps[e]),
                    "path_m": path[k],
                    "dither_per_m": flips[k] / max(path[k], 1e-6),
                    "dw_mean": dwm[k],
                    "dw_peak": float(m.dw_peak[e]),
                    "min_clear": float(m.min_clear[e]),
                })
            task.reset_idx(di, level=lv[di])
            if room is not None:
                install_room(di)
            if args.nominal:
                task.set_nominal()
            m.reset_idx(di, task.dyn.x, task.dyn.y)
            if len(rows) % 50 == 0:
                print(f"  ... {len(rows)}/{args.episodes} episodes",
                      flush=True)
            prev_x, prev_y = task.dyn.x.clone(), task.dyn.y.clone()
            prev_w = task.dyn.w.clone()
            obs = task.observations()

    # ------------------------------------------------------------- report
    if not rows:
        print("no episodes finished - raise --max_steps")
        return 1

    n_ep = len(rows)
    succ = sum(r["outcome"] == "success" for r in rows)
    stuck = sum(r["outcome"] == "stuck" for r in rows)
    tout = sum(r["outcome"] == "timeout" for r in rows)
    goals = sum(r["goals"] for r in rows)
    hits = sum(r["hits"] for r in rows)             # contact entries, all eps
    ep_hit = sum(1 for r in rows if r["hits"] > 0)  # episodes that touched
    ratio = float("inf") if hits == 0 else goals / hits

    def pct(v):
        return 100.0 * v / n_ep

    def q(vals, p):
        if not vals:
            return float("nan")
        s = sorted(vals)
        return s[min(len(s) - 1, int(p * len(s)))]

    clears = [r["min_clear"] for r in rows]
    dith = [r["dither_per_m"] for r in rows]
    dwm = [r["dw_mean"] for r in rows]
    dwp = [r["dw_peak"] for r in rows]

    w = 74
    print("=" * w)
    print(f"OUTCOMES over {n_ep} episodes " + ("in the HELD-OUT scanned room" if args.room else f"at level {args.level}"))
    print("=" * w)
    print(f"  success (settled at final goal) {succ:5d}   {pct(succ):5.1f}%")
    print(f"  stuck (wedged, terminal)        {stuck:5d}   {pct(stuck):5.1f}%")
    print(f"  timeout                         {tout:5d}   {pct(tout):5.1f}%")
    print(f"  episodes that touched anything  {ep_hit:5d}   {pct(ep_hit):5.1f}%"
          f"    bar: under 10%")
    print(f"  contact entries, all episodes   {hits:5d}   "
          f"{hits / n_ep:5.2f} per episode")
    print(f"  goals reached                   {goals:5d}   "
          f"{goals / n_ep:5.2f} per episode")
    print(f"  goals : contacts                "
          f"{('  inf' if ratio == float('inf') else format(ratio, '5.2f'))} : 1"
          f"    bar: D3 >= 3.0, D4 >= 2.5")

    print("\n" + "=" * w)
    print("SMOOTHNESS (RETRAIN_PLAN P.5)")
    print("=" * w)
    if m.leg_ratio:
        print(f"  path length ratio      mean {sum(m.leg_ratio)/len(m.leg_ratio):6.3f}x"
              f"   median {q(m.leg_ratio, 0.5):6.3f}x"
              f"   p90 {q(m.leg_ratio, 0.9):6.3f}x")
        print(f"                         best hardware run was 1.02x, "
              f"over {len(m.leg_ratio)} legs")
        print(f"  time to goal           mean {sum(m.leg_time)/len(m.leg_time):6.0f} steps"
              f"   ({sum(m.leg_time)/len(m.leg_time)*S.POLICY_DT:.1f} s)")
        mono = 100.0 * sum(m.leg_monotone) / len(m.leg_monotone)
        print(f"  approach decelerates   {mono:5.1f}% of arrivals slowed over "
              f"the final 0.5 m")
    else:
        print("  no completed goal legs - nothing to measure")
    print(f"  |dw/dt|                mean {sum(dwm)/n_ep:6.2f}"
          f"   peak {max(dwp):6.2f} rad/s^2")
    print(f"  yaw sign changes       {sum(dith)/n_ep:6.2f} per metre "
          f"(the dither meter)")
    print(f"  min clearance          p0 {q(clears, 0.0):5.3f}"
          f"   p1 {q(clears, 0.01):5.3f}"
          f"   p5 {q(clears, 0.05):5.3f}"
          f"   p50 {q(clears, 0.5):5.3f} m")
    print(f"                         the distribution, not the mean - the "
          f"low tail is what hits things")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nper-episode rows written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
