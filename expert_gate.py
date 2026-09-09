"""expert_gate.py - the scripted pure-pursuit expert, and the pre-run gate.

THE RULE THIS FILE ENFORCES (chnages.md, aug20night.md section 6):

    If a simple hand-written driver cannot do the task, the neural network
    definitely cannot, and you have a TASK bug rather than an RL problem.

The waypoint dog-leg survived a 113-check suite, a three-agent audit and two
3.5-hour training runs, and a 40-line scripted driver found it in seconds.
That distinction - "the task is impossible" versus "the policy is bad" - has
cost this project more time than anything else, so this gate is now
MANDATORY before every training run:

    python expert_gate.py --num_envs 64 --episodes 200            (full gate)
    python expert_gate.py --num_envs 16 --episodes 16 --levels 0,1  (smoke)

The expert reads ONLY what the policy reads - the observation vector - so a
broken observation fails the gate exactly as it would fail training. It
steers at waypoint 1, brakes on the final-flag distance, and settles inside
the arrival radius. No learning, no map access, no privileged state.

Per level it reports: success rate, path length ratio (driven metres over
the geodesic route), yaw sign changes per metre, minimum clearance, bump and
stuck and timeout rates. The gate PASSES when the simple rooms (levels 0-1)
are essentially solved; the cluttered and lying-map levels are REPORTED for
reading, not asserted - a waypoint follower has no obstacle reflexes, and
its score there is the baseline the trained policy exists to beat.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import tank_spec_sim as S                    # noqa: E402
from sim.world_gen import N_LEVELS                    # noqa: E402

# `from sim.tank_task import ...` USED TO LIVE HERE AND CANNOT ANY MORE, for
# exactly the reason train_v2.py gives at the same spot: `sim/tank_task.py`
# DERIVES OBS_DIM, N_ACT and PRICED_ACT from the gimbal flags AT IMPORT, so
# `--gimbal` has to be applied before anything pulls the task in. Importing
# it up here would have made `--gimbal learned` gate a 2-action task while
# printing that it was 4 - a gate that passes on a contract nobody is about
# to train. `configure_gimbal` REFUSES if it is called too late, so the
# ordering fails loudly rather than quietly measuring the wrong task.
#
# `bind_task()` publishes the names into this module's globals, so the two
# functions below read them exactly as they did when the import was static.
_TASK_NAMES = ("CENTER_LEFT", "CENTER_RIGHT", "FWD_SECTORS", "N_ACT",
               "N_DRIVE_ACT", "O_LOW", "O_RAY", "O_REAR", "O_VALID",
               "TankTask")


def bind_task() -> None:
    """Import `sim.tank_task` and publish what this file uses. Idempotent."""
    global CENTER_LEFT, CENTER_RIGHT, FWD_SECTORS, N_ACT, N_DRIVE_ACT
    global O_LOW, O_RAY, O_REAR, O_VALID, TankTask
    if "TankTask" in globals():
        return
    import sim.tank_task as _TT                                   # noqa: PLC0415
    (CENTER_LEFT, CENTER_RIGHT, FWD_SECTORS, N_ACT, N_DRIVE_ACT,
     O_LOW, O_RAY, O_REAR, O_VALID, TankTask) = (
        _TT.CENTER_LEFT, _TT.CENTER_RIGHT, _TT.FWD_SECTORS, _TT.N_ACT,
        _TT.N_DRIVE_ACT, _TT.O_LOW, _TT.O_RAY, _TT.O_REAR, _TT.O_VALID,
        _TT.TankTask)


def __getattr__(name: str):
    """Bind the task on first ATTRIBUTE access (PEP 562), so that reading
    `expert_gate.N_ACT` from outside behaves as it did when the import was
    static. It does NOT cover this file's own function bodies - a bare
    `N_ACT` there is a global lookup and never reaches here - which is why
    `main()` calls `bind_task()` explicitly after choosing the mode."""
    if name in _TASK_NAMES:
        bind_task()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# the expert driver - the whole thing. Keep it dumb; that is the instrument.
# ---------------------------------------------------------------------------

class PurePursuitExpert:
    """Steer at waypoint 1; brake on the final leg; settle in the radius.

    Reads ONLY the observation vector - the same dims the policy gets -
    so a broken observation fails the gate exactly as it would fail
    training. No learning, no map access, no privileged state.

    Tuned constants are physics, not fit: K_W turns a bearing into a turn
    rate the EMA can track, the brake ramp covers the 0.19 m
    perceive-decide-stop chain, STOP_D leaves coast room inside the 0.25 m
    arrival radius.

    THE MINIMAL REFLEX, and why it is not cheating. A pure waypoint
    follower with no obstacle response at all wedges itself on door frames:
    measured, every one of its stuck events was already TOUCHING a wall
    (clearance 4-27 mm) with the waypoint sitting dead ahead - it drove
    into geometry the waypoint stream had correctly routed it past, because
    a 0.5 m lookahead point says nothing about the tank's own 0.19 m width
    or its heading error. That is a limitation of the FOLLOWER, and reading
    it as a task bug would make the gate useless at exactly the levels
    where obstacles start.

    So the expert gets what the policy gets: the rays. Two lines, still
    hand-written and still stateless - slow down for what is ahead, and
    steer away from whichever side is closer. If the task is drivable, a
    driver this simple can drive it.
    """

    K_W = 2.5              # rad/s of commanded turn per rad of bearing error
    PIVOT_AT = math.radians(75)   # face the waypoint first beyond this
    BRAKE_FROM = 0.58      # m, start slowing on the final leg
    STOP_D = 0.18          # m, command zero and let the settle gate run
    # reflex
    SLOW_FROM = 0.70       # m, start easing off for something ahead
    SLOW_TO = 0.28         # m, crawl
    VEER_FROM = 0.45       # m, start steering away from a near side
    K_VEER = 0.9           # steering authority given to the reflex

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        d1 = obs[:, 0] * S.RAY_MAX_M
        bear = torch.atan2(obs[:, 1], obs[:, 2])
        final = obs[:, 9] > 0.5

        fan = obs[:, O_RAY:O_VALID] * S.RAY_MAX_M
        low = obs[:, O_LOW:O_REAR] * S.LOW_RAY_MAX_M
        ahead = torch.minimum(fan[:, list(FWD_SECTORS)].min(dim=1).values,
                              low[:, list(FWD_SECTORS)].min(dim=1).values)
        left = torch.minimum(fan[:, list(CENTER_LEFT)].min(dim=1).values,
                             low[:, list(CENTER_LEFT)].min(dim=1).values)
        right = torch.minimum(fan[:, list(CENTER_RIGHT)].min(dim=1).values,
                              low[:, list(CENTER_RIGHT)].min(dim=1).values)

        a_w = self.K_W * bear / S.W_MAX
        # veer away from the nearer flank, hardest when it is nearest
        push = ((self.VEER_FROM - right).clamp(min=0.0)
                - (self.VEER_FROM - left).clamp(min=0.0)) / self.VEER_FROM
        a_w = (a_w + self.K_VEER * push).clamp(-1.0, 1.0)

        v = torch.ones_like(d1)
        v = v * (bear.abs() < self.PIVOT_AT).float()          # pivot first
        v = v * ((ahead - self.SLOW_TO)
                 / (self.SLOW_FROM - self.SLOW_TO)).clamp(0.0, 1.0)
        brake = ((d1 - self.STOP_D)
                 / (self.BRAKE_FROM - self.STOP_D)).clamp(0.0, 1.0)
        v = torch.where(final, v * brake, v)
        settle = final & (d1 < self.STOP_D)
        v = torch.where(settle, torch.zeros_like(v), v)
        a_w = torch.where(settle, torch.zeros_like(a_w), a_w)
        # THE FULL ACTION WIDTH, N_ACT, not a two-element list.
        #
        # THIS SITE WAS INVISIBLE TO A GREP and that is worth recording: the
        # other eight places that carry the action width write the number
        # somewhere findable - `num_actions = 2`, `nn.Linear(64, 2)`,
        # `torch.rand(n, 2)`, the slice `17:19` - while this one encoded it
        # as the LENGTH OF A LIST and never wrote the number at all. Same
        # class of invisibility as CLAUDE.md 27.6b, where a percent sign
        # that looked like prose was actually a format spec and took
        # `--help` down for a month.
        #
        # THE GIMBAL COLUMNS ARE ZERO, IN BOTH PHASES, AND THAT IS A
        # DECISION. In the scripted phase the task ignores them, so zero is
        # simply correct. In the LEARNED phase zero means HOLD and not
        # "recentre" - `gimbal.action_to_target` integrates a RATE, so a = 0
        # leaves the target where the gimbal already is - and the expert
        # holds whatever bearing its episode started at.
        #
        # It could not do better without breaking the property this gate
        # exists for. THE EXPERT READS ONLY THE OBSERVATION (CLAUDE.md 13.6,
        # and the class docstring above), and the scripted sweep is a pure
        # function of ELAPSED TIME, which is not in the observation and
        # deliberately is not - the tail block carries where the camera IS,
        # never what phase a clock is at. An expert that followed the sweep
        # would have to be handed task state, and then a passing gate would
        # no longer prove the observation is sufficient to drive on.
        #
        # SO THE GATE MEASURES DRIVING AND DELIBERATELY DOES NOT MEASURE
        # AIMING. Its load-bearing number is the PATH RATIO - 0.86 to 0.94
        # at every level across the last five tables - and that is a
        # property of the waypoint stream, which the gimbal does not touch.
        zero = torch.zeros_like(v)
        cols = [v, a_w] + [zero] * (N_ACT - N_DRIVE_ACT)
        return torch.stack(cols, dim=1)


# ---------------------------------------------------------------------------
# the gate harness
# ---------------------------------------------------------------------------

def run_level(level: int, num_envs: int, episodes: int, device: str,
              seed: int, n_cells: int) -> dict:
    t = TankTask(num_envs, n_cells=n_cells, res=S.GRID_RES_M,
                 device=device, seed=seed + 1000 * level)
    lv = torch.full((num_envs,), level, dtype=torch.long, device=t.device)
    t.reset_idx(torch.arange(num_envs, device=t.device), level=lv)
    expert = PurePursuitExpert()

    z = lambda: torch.zeros(num_envs, dtype=torch.float32, device=t.device)
    driven, route, flips, min_clr = z(), z(), z() + 0.0, z() + 1e9
    bumped = torch.zeros(num_envs, dtype=torch.bool, device=t.device)
    last_sign = z()
    route += t.prev_geo.clamp(min=0.0)          # geodesic of the first leg

    done_stats = {"n": 0, "success": 0, "stuck": 0, "timeout": 0,
                  "bumped": 0, "ratio_sum": 0.0, "ratio_n": 0,
                  "flips_pm_sum": 0.0, "clr_sum": 0.0, "goals": 0}

    obs = t.observations()
    px, py = t.dyn.x.clone(), t.dyn.y.clone()
    while done_stats["n"] < episodes:
        a = expert.act(obs)
        obs, _r, done, info = t.step(a)

        driven += torch.hypot(t.dyn.x - px, t.dyn.y - py)
        px, py = t.dyn.x.clone(), t.dyn.y.clone()
        bumped |= info["collision"]

        w = t.dyn.w
        strong = w.abs() > 0.05
        flip = strong & (last_sign != 0.0) & (torch.sign(w) != last_sign)
        flips += flip.float()
        last_sign = torch.where(strong, torch.sign(w), last_sign)

        clr = t.fp.clearance(t.world.truth, t.dyn.x, t.dyn.y, t.dyn.yaw)
        min_clr = torch.minimum(min_clr, clr)

        adv = info["arrived"] & ~info["success"]
        if bool(adv.any()):
            # prev_geo was just reseeded on the new field at the current pose
            route += torch.where(adv, t.prev_geo.clamp(min=0.0),
                                 torch.zeros_like(route))

        if bool(done.any()):
            idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            for e in idx.tolist():
                done_stats["n"] += 1
                ok = bool(info["success"][e])
                done_stats["success"] += int(ok)
                done_stats["stuck"] += int(bool(info["stuck"][e]))
                done_stats["timeout"] += int(bool(info["timeout"][e]))
                done_stats["bumped"] += int(bool(bumped[e]))
                done_stats["goals"] += int(info["reached"][e])
                d, ro = float(driven[e]), float(route[e])
                if ok and ro > 0.3:
                    done_stats["ratio_sum"] += d / ro
                    done_stats["ratio_n"] += 1
                if d > 0.5:
                    done_stats["flips_pm_sum"] += float(flips[e]) / d
                done_stats["clr_sum"] += float(min_clr[e])
            t.reset_idx(idx, level=lv[idx])
            driven[idx] = 0.0
            route[idx] = t.prev_geo[idx].clamp(min=0.0)
            flips[idx] = 0.0
            min_clr[idx] = 1e9
            bumped[idx] = False
            last_sign[idx] = 0.0
            obs = t.observations()
            px, py = t.dyn.x.clone(), t.dyn.y.clone()

    n = max(1, done_stats["n"])
    return {
        "level": level,
        "episodes": done_stats["n"],
        "success": done_stats["success"] / n,
        "stuck": done_stats["stuck"] / n,
        "timeout": done_stats["timeout"] / n,
        "bumped": done_stats["bumped"] / n,
        "goals_per_ep": done_stats["goals"] / n,
        "path_ratio": (done_stats["ratio_sum"] / done_stats["ratio_n"]
                       if done_stats["ratio_n"] else float("nan")),
        "flips_per_m": done_stats["flips_pm_sum"] / n,
        "min_clearance": done_stats["clr_sum"] / n,
    }


def build_parser() -> argparse.ArgumentParser:
    """The gate's flags, as a function so a test can read them.

    Pulled out of `main()` on 2026-09-08 for one reason: `--gimbal` has to
    agree with `train_v2.py --gimbal` - same name, same choices, same
    default - and a check that greps for that agreement tests the prose
    rather than the code (CLAUDE.md 14.10). `verify_fixlists` section 32
    calls this and reads the argparse action.
    """
    p = argparse.ArgumentParser(description="scripted-expert pre-run gate")
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--episodes", type=int, default=200,
                   help="episodes per curriculum level")
    p.add_argument("--levels", type=str, default="",
                   help="comma list, default all 8")
    p.add_argument("--device", type=str,
                   default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n_cells", type=int, default=160)
    # THE SAME FLAG train_v2.py TAKES, and the same three spellings, because
    # a gate run in a different contract from the training run is not a gate
    # on the task about to be trained. The choices and the default are read
    # from `tank_spec_sim` rather than typed, so there is one spelling of the
    # three modes in the tree.
    p.add_argument("--gimbal", type=str, default=S.gimbal_mode(),
                   choices=list(S.GIMBAL_MODES),
                   help="which observation and action contract to gate. "
                        "off: 258 obs, 2 actions. scripted / learned: 263 "
                        "and 4. The expert drives on the DRIVE columns in "
                        "every mode and holds the gimbal still - see the "
                        "comment at the end of PurePursuitExpert.act for "
                        "why zero is the right expert aim and why the gate "
                        "deliberately does not measure aiming.")
    return p


def main() -> int:
    args = build_parser().parse_args()

    # BEFORE the task is imported, and `configure_gimbal` raises if it is
    # not. Everything the gate touches - the expert's action width, the
    # observation it reads, the task itself - is derived from these flags.
    S.configure_gimbal(args.gimbal)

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
    bind_task()

    levels = ([int(x) for x in args.levels.split(",") if x != ""]
              if args.levels else list(range(N_LEVELS)))

    print("=" * 78)
    print("EXPERT GATE - pure pursuit on the task's own waypoint stream")
    print(f"  {args.num_envs} envs on {args.device}, "
          f"{args.episodes} episodes per level, levels {levels}")
    import sim.tank_task as _TT                                   # noqa: PLC0415
    print(f"  gimbal {args.gimbal}: obs {_TT.OBS_DIM}, {_TT.N_ACT} actions"
          + ("" if args.gimbal == "off" else
             ", and the expert holds the gimbal still in both gimbal modes"))
    print("=" * 78)
    print(f"{'lv':>2} {'eps':>4} {'success':>8} {'ratio':>6} {'flips/m':>8}"
          f" {'minclr':>7} {'bump':>6} {'stuck':>6} {'tmout':>6}"
          f" {'goals':>6} {'secs':>6}")

    rows = []
    for lv in levels:
        t0 = time.time()
        r = run_level(lv, args.num_envs, args.episodes, args.device,
                      args.seed, args.n_cells)
        rows.append(r)
        print(f"{r['level']:>2} {r['episodes']:>4} {r['success']:>8.1%}"
              f" {r['path_ratio']:>6.3f} {r['flips_per_m']:>8.2f}"
              f" {r['min_clearance']:>7.3f} {r['bumped']:>6.1%}"
              f" {r['stuck']:>6.1%} {r['timeout']:>6.1%}"
              f" {r['goals_per_ep']:>6.2f} {time.time() - t0:>6.0f}",
              flush=True)

    # The gate asserts only what a blind waypoint follower MUST manage:
    # the simple rooms. Its clutter-level scores are the baseline to beat.
    verdict = True
    for r in rows:
        if r["level"] <= 1:
            if r["success"] < 0.90:
                print(f"GATE FAIL: level {r['level']} success "
                      f"{r['success']:.1%} < 90% - the task itself is "
                      f"broken; do not train")
                verdict = False
            if not math.isnan(r["path_ratio"]) and r["path_ratio"] > 1.20:
                print(f"GATE FAIL: level {r['level']} path ratio "
                      f"{r['path_ratio']:.2f} > 1.20 - waypoints are "
                      f"steering it off the route; do not train")
                verdict = False
    print("=" * 78)
    print("GATE PASSED - the task is drivable; a policy that fails it is a "
          "policy problem" if verdict else
          "GATE FAILED - fix the task before burning GPU time")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
