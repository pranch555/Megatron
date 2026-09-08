"""profile_sim_step.py - where does a training step's time go, and is the GPU
actually busy?

Background, 2026-08-22. A 4096-env run on a Colab RTX PRO 6000 (Blackwell,
96 GB) printed `collection: 8.822s, learning 0.050s` per iteration, so the
run is 99.4% simulator. GPU memory sat flat at 6.9 GB, which is NOT evidence
of anything: the sim preallocates every tensor, and PyTorch's caching
allocator never hands memory back, so a fully busy sim and an idle one draw
the same flat line. The only honest utilisation number is SM busy time, and
Colab's resource panel does not show it. This script measures it.

It answers three questions, each from data rather than from reasoning:

  1. GPU BUSY FRACTION. Sum of kernel time on the device divided by wall
     time over a steady-state window. 95% means the GPU is the limit and
     only faster kernels help. 30% means the GPU is waiting on the CPU -
     Python, kernel launches, or host-device synchronisation points - and
     more environments per step are nearly free.
  2. WHERE THE TIME GOES, by sim phase. Every phase of TankTask.step() and
     the reset path is wrapped in a profiler range WITHOUT editing the sim
     (instance-level monkeypatch), so the table names sensing, planning,
     reward, physics, world generation and the rest with both CPU and
     device time, plus how many host-device syncs each policy step incurs.
  3. SCALING (optional --scan). Rebuilds the fleet at several sizes and
     measures env-steps/s at each. If doubling the fleet nearly doubles
     throughput, the GPU had headroom; the curve flattens where it runs
     out.

Run it on the SAME machine and device as training, with nothing else on the
GPU - a profile taken while a training run shares the card measures the
contention, not the sim:

    python3 profile_sim_step.py --num_envs 4096 --device cuda:0
    python3 profile_sim_step.py --num_envs 4096 --device cuda:0 \\
        --checkpoint checkpoints/2026-08-30_15-40-11/model_4000.pt
    python3 profile_sim_step.py --device cuda:0 --scan 1024,2048,4096,8192,16384

`--checkpoint` drives the sim with a trained actor instead of random actions.
That matters for the reset path: a trained policy reaches goals, and every
goal advance triggers a geodesic-field replan (`_field`), which a random
policy almost never does. Profile with the policy you will train with if the
reset path turns out to be the cost.

Steady state is forced the way rsl_rl forces it: `init_at_random_ep_len`
scatters the episode clocks so resets are spread over the window instead of
all landing on one step, which is the regime the training loop actually
runs in.

No Isaac Sim, no rsl_rl: torch and the sim package only.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import tank_spec_sim as S               # noqa: E402
from sim.tank_task import N_ACT, OBS_DIM, TankTask  # noqa: E402


# ---------------------------------------------------------------- helpers

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def load_actor(path: str, device: torch.device) -> torch.nn.Module:
    """The rsl_rl 3.0.1 actor, same construction as play_v2.load_actor."""
    net = torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 64), torch.nn.ELU(),
        torch.nn.Linear(64, 2),
    )
    ck = torch.load(path, weights_only=False, map_location="cpu")
    sd = {k[len("actor."):]: v for k, v in ck["model_state_dict"].items()
          if k.startswith("actor.")}
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


class Fleet:
    """TankTask plus the two things TankVecEnv adds that matter for timing:
    auto-reset of done envs and the curriculum's level bookkeeping. The
    observation handling mirrors tank_env_v2.step() exactly, so a profiled
    step is the same work the runner sees. Not the wrapper itself, because
    that imports tensordict, which this script does not need."""

    def __init__(self, num_envs: int, device: torch.device, seed: int,
                 episode_steps: int, start_level: int):
        self.device = device
        self.n = num_envs
        self.task = TankTask(num_envs, n_cells=160, res=S.GRID_RES_M,
                             device=str(device), seed=seed,
                             episode_steps=episode_steps)
        lv = torch.full((num_envs,), int(start_level), dtype=torch.long,
                        device=device)
        self.task.reset_idx(torch.arange(num_envs, device=device), level=lv)
        # rsl_rl's init_at_random_ep_len: scatter the clocks so resets are
        # spread across the window rather than all on one step
        g = torch.Generator(device="cpu").manual_seed(seed)
        rand = torch.randint(0, episode_steps, (num_envs,), generator=g)
        self.task.steps[:] = rand.to(device)
        self.obs = self.task.observations()
        self.max_level = 7

    def step(self, actions: torch.Tensor) -> torch.Tensor:
        obs, rew, done, info = self.task.step(actions)
        done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_idx.numel():
            lv = self.task.level[done_idx]
            lv = (lv + (info["reached"][done_idx] > 0).long()
                  - info["bumped"][done_idx].long()).clamp(0, self.max_level)
            self.task.reset_idx(done_idx, level=lv)
            obs = self.task.observations()
        self.obs = obs
        return obs


def install_phase_ranges(task: TankTask) -> List[str]:
    """Wrap the phases of a step in profiler ranges, on the INSTANCES, so the
    sim source is untouched. Names are hierarchical: an outer range's time
    includes its inner ones (reset/total contains reset/world_gen etc.)."""
    from torch.profiler import record_function

    targets = [
        (task, "_refresh", "sense/refresh(ray march + grid fold)"),
        (task, "_sense", "reset/sense"),
        (task.grid, "prefill", "reset/prefill(5 boot scans)"),
        (task.world, "generate_idx", "reset/world_gen(numpy, per env)"),
        (task.world, "sample_free", "reset/sample_free(numpy, per env)"),
        (task, "_field", "plan/geo_field(reset+advance wavefront)"),
        (task, "_plan_field", "plan/plan_field(rotating replan wavefront)"),
        (task, "_descend_waypoints", "plan/descend_waypoints(10 Hz)"),
        (task, "_reward", "reward"),
        (task, "observations", "observations"),
        (task, "reset_idx", "reset/total"),
        (task.world, "step_dynamic", "world/step_dynamic"),
        (task.fp, "collides", "physics/collides"),
        (task.fp, "max_height", "physics/max_height"),
        (task.fp, "clearance_and_bearing", "physics/clearance"),
        (task.dyn, "step", "physics/dyn.step"),
    ]
    names = []
    for obj, attr, label in targets:
        fn = getattr(obj, attr)

        def make(fn=fn, label=label):
            def wrapped(*a, **k):
                with record_function(label):
                    return fn(*a, **k)
            return wrapped

        setattr(obj, attr, make())
        names.append(label)
    return names


class SmiSampler:
    """nvidia-smi utilization.gpu sampled in a thread. SM busy percentage
    as the driver reports it - coarse (it is the fraction of the sample
    period in which ANY kernel ran), so it overstates against the
    profiler's kernel-sum figure, but it is the same number `nvidia-smi
    dmon` shows and it needs nothing from torch."""

    def __init__(self, period_s: float = 0.25):
        self.period = period_s
        self.samples: List[float] = []
        self.mem: List[float] = []
        self._stop = threading.Event()
        self.ok = shutil.which("nvidia-smi") is not None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2.0).stdout
                u, m = out.strip().split("\n")[0].split(",")
                # PARSED INDEPENDENTLY, because on unified-memory parts
                # (GB10 / DGX Spark) `memory.used` returns [N/A] while
                # `utilization.gpu` is a normal number. One try block around
                # both appended the utilisation, threw on the memory, and
                # left `samples` non-empty with `mem` empty - which then hit
                # `max([])` in measure_rate and killed the whole scan.
                try:
                    self.samples.append(float(u))
                except ValueError:
                    pass
                try:
                    self.mem.append(float(m))
                except ValueError:
                    pass
            except Exception:
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        if self.ok:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.ok:
            self._t.join(timeout=3.0)


def actions_for(fleet: Fleet, actor: Optional[torch.nn.Module],
                gen: torch.Generator) -> torch.Tensor:
    if actor is None:
        # N_ACT, not 2. This is one of the two sites that wrote the
        # action width as a SHAPE ARGUMENT rather than as a named count, so
        # a grep for `num_actions` could not find it.
        return torch.rand((fleet.n, N_ACT), generator=gen,
                          device=fleet.device) * 2.0 - 1.0
    with torch.no_grad():
        return actor(fleet.obs)


# ---------------------------------------------------------------- measures

def measure_rate(fleet: Fleet, actor, gen, steps: int) -> Dict[str, float]:
    """Steady-state throughput with nothing in the way: one sync at the end.
    This is the number the runner's `collection` time is made of."""
    sync(fleet.device)
    with SmiSampler() as smi:
        t0 = time.perf_counter()
        c0 = time.process_time()
        for _ in range(steps):
            fleet.step(actions_for(fleet, actor, gen))
        sync(fleet.device)
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
    out = {"wall_s": wall, "step_ms": 1e3 * wall / steps,
           "fleet_steps_s": steps / wall,
           "env_steps_s": steps * fleet.n / wall,
           "body_steps_s": steps * fleet.n * S.POLICY_DECIM / wall,
           "cpu_s": cpu}
    if smi.samples:
        out["smi_util_mean"] = sum(smi.samples) / len(smi.samples)
        out["smi_util_max"] = max(smi.samples)
        # nan rather than an exception: a card that does not report memory
        # still reports utilisation, and utilisation is what this measures.
        out["smi_mem_mb"] = max(smi.mem) if smi.mem else float("nan")
    return out


def device_time_us(evt) -> float:
    """torch renamed cuda_time_total -> device_time_total across 2.x."""
    for name in ("self_device_time_total", "self_cuda_time_total"):
        v = getattr(evt, name, None)
        if v is not None:
            return float(v)
    return 0.0


def device_time_incl_us(evt) -> float:
    for name in ("device_time_total", "cuda_time_total"):
        v = getattr(evt, name, None)
        if v is not None:
            return float(v)
    return 0.0


SYNC_NAMES = ("cudaStreamSynchronize", "cudaDeviceSynchronize",
              "cudaMemcpyAsync", "cudaMemcpy", "cudaEventSynchronize",
              "Memcpy DtoH", "aten::item", "aten::_local_scalar_dense",
              "aten::nonzero")


def profile_window(fleet: Fleet, actor, gen, steps: int, phases: List[str],
                   top_kernels: int) -> None:
    from torch.profiler import ProfilerActivity, profile

    dev = fleet.device
    acts = [ProfilerActivity.CPU]
    if dev.type == "cuda":
        acts.append(ProfilerActivity.CUDA)

    sync(dev)
    t0 = time.perf_counter()
    with profile(activities=acts, record_shapes=False, with_stack=False) as prof:
        for _ in range(steps):
            fleet.step(actions_for(fleet, actor, gen))
        sync(dev)
    wall_us = 1e6 * (time.perf_counter() - t0)

    ka = prof.key_averages()
    by_name = {e.key: e for e in ka}

    # kernel busy time: the device-side events, self time, no double count
    dev_type_cuda = None
    try:
        from torch.autograd import DeviceType
        dev_type_cuda = DeviceType.CUDA
    except Exception:
        pass
    kern_us = 0.0
    kern_n = 0
    kernels = []
    for e in ka:
        is_dev = (dev_type_cuda is not None
                  and getattr(e, "device_type", None) == dev_type_cuda)
        if is_dev:
            kern_us += device_time_us(e)
            kern_n += e.count
            kernels.append(e)

    per_step = lambda us: us / steps / 1e3   # -> ms per policy step

    print()
    print(f"  profiled window: {steps} policy steps, {per_step(wall_us):.1f} ms "
          f"per step, {fleet.n * steps / (wall_us / 1e6):.0f} env-steps/s "
          f"(profiler overhead included, so slower than measure_rate)")
    if dev.type == "cuda":
        busy = 100.0 * kern_us / max(wall_us, 1.0)
        print(f"  GPU BUSY: {busy:.1f}% of wall  ({per_step(kern_us):.1f} ms of "
              f"kernels per step, {kern_n / steps:.0f} kernel launches per step)")
        if busy < 50:
            print("  -> the GPU is mostly WAITING. The cost is per-step CPU "
                  "work (Python, launches, syncs), not per-env GPU work, so "
                  "more envs per step are close to free. See --scan.")
        elif busy > 85:
            print("  -> the GPU is the limit. More envs will not be free; "
                  "only cheaper kernels or fewer of them help.")
        else:
            print("  -> mixed: part CPU-bound, part GPU-bound. --scan shows "
                  "how much headroom is left.")

    # host-device synchronisation points per step
    print()
    print("  host<->device sync points per policy step (each one drains the "
          "queue and serialises CPU and GPU):")
    any_sync = False
    for nm in SYNC_NAMES:
        e = by_name.get(nm)
        if e is not None and e.count:
            any_sync = True
            print(f"    {nm:<28} {e.count / steps:8.1f} /step   "
                  f"{per_step(e.cpu_time_total):7.2f} ms/step on the CPU side")
    if not any_sync:
        print("    (none recorded - on CPU there is nothing to sync with)")

    # phase table
    print()
    print(f"  {'phase':<46}{'calls/step':>11}{'cpu ms/step':>13}"
          f"{'dev ms/step':>13}")
    print("  " + "-" * 83)
    rows = []
    for label in phases:
        e = by_name.get(label)
        if e is None:
            continue
        rows.append((label, e.count / steps, per_step(e.cpu_time_total),
                     per_step(device_time_incl_us(e))))
    # outer ranges include inner ones; sort by CPU time so the big buckets
    # read first, and the nesting is visible from the names
    for label, calls, cpu_ms, dev_ms in sorted(rows, key=lambda r: -r[2]):
        print(f"  {label:<46}{calls:>11.2f}{cpu_ms:>13.2f}{dev_ms:>13.2f}")
    print("  (ranges nest: reset/total contains reset/*, plan/geo_field and "
          "reset/sense; cpu time is inclusive wall on the CPU side)")

    # top kernels / ops
    print()
    if kernels:
        print(f"  top {top_kernels} device kernels by self time:")
        for e in sorted(kernels, key=lambda e: -device_time_us(e))[:top_kernels]:
            print(f"    {per_step(device_time_us(e)):7.2f} ms/step  "
                  f"{e.count / steps:7.1f}/step  {e.key[:70]}")
    print(f"  top {top_kernels} CPU ops by self time:")
    ops = [e for e in ka if e.key not in phases and not (
        dev_type_cuda is not None
        and getattr(e, "device_type", None) == dev_type_cuda)]
    for e in sorted(ops, key=lambda e: -e.self_cpu_time_total)[:top_kernels]:
        print(f"    {per_step(e.self_cpu_time_total):7.2f} ms/step  "
              f"{e.count / steps:7.1f}/step  {e.key[:70]}")


def build(num_envs: int, device: torch.device, args) -> Fleet:
    t0 = time.perf_counter()
    fleet = Fleet(num_envs, device, args.seed, args.episode_steps,
                  args.start_level)
    sync(device)
    print(f"  built {num_envs} envs in {time.perf_counter() - t0:.1f} s")
    return fleet


def warm(fleet: Fleet, actor, gen, steps: int) -> None:
    for _ in range(steps):
        fleet.step(actions_for(fleet, actor, gen))
    sync(fleet.device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--device", type=str,
                   default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint", type=str, default="",
                   help="drive with this rsl_rl actor instead of random actions")
    p.add_argument("--warmup", type=int, default=30,
                   help="policy steps before timing (first steps pay one-off "
                        "allocation and the profiler's own warmup)")
    p.add_argument("--steps", type=int, default=60,
                   help="policy steps in the unprofiled timing window")
    p.add_argument("--profile_steps", type=int, default=24,
                   help="policy steps under the profiler - one rsl_rl "
                        "rollout's worth by default")
    p.add_argument("--scan", type=str, default="",
                   help="comma-separated fleet sizes to measure throughput "
                        "at, e.g. 1024,2048,4096,8192")
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episode_steps", type=int, default=S.EPISODE_STEPS)
    p.add_argument("--start_level", type=int, default=3,
                   help="curriculum level to build at. A run past its first "
                        "few hundred iterations sits at 3 to 6; level 0 has "
                        "no clutter and under-counts planning and sensing")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    print(f"[profile] torch {torch.__version__}  device {device}"
          + (f"  ({torch.cuda.get_device_name(device)})"
             if device.type == "cuda" else ""))
    print(f"[profile] obs {OBS_DIM}, POLICY_DECIM {S.POLICY_DECIM}, "
          f"level {args.start_level}, episode {args.episode_steps} body steps")
    actor = load_actor(args.checkpoint, device) if args.checkpoint else None
    print(f"[profile] actions: "
          f"{'trained actor ' + args.checkpoint if actor else 'uniform random'}")

    if args.scan:
        sizes = [int(s) for s in args.scan.split(",") if s.strip()]
        print()
        print("SCALING: steady-state throughput vs fleet size")
        print(f"  {'envs':>7}{'ms/step':>10}{'env-steps/s':>13}"
              f"{'vs prev':>9}{'peak mem GB':>13}{'smi util%':>11}")
        prev = None
        for n in sizes:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            fleet = build(n, device, args)
            warm(fleet, actor, gen, args.warmup)
            r = measure_rate(fleet, actor, gen, args.steps)
            mem = (torch.cuda.max_memory_allocated(device) / 2**30
                   if device.type == "cuda" else float("nan"))
            ratio = (r["env_steps_s"] / prev) if prev else float("nan")
            util = r.get("smi_util_mean", float("nan"))
            print(f"  {n:>7}{r['step_ms']:>10.1f}{r['env_steps_s']:>13.0f}"
                  f"{ratio:>9.2f}{mem:>13.2f}{util:>11.0f}")
            prev = r["env_steps_s"]
            del fleet
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print("  'vs prev' near 2.0 on a doubling = the GPU had headroom; "
              "near 1.0 = it is saturated at the smaller size.")
        print("  rsl_rl collection time per iteration = 24 x ms/step.")
        return

    print()
    print(f"THROUGHPUT at {args.num_envs} envs, unprofiled")
    fleet = build(args.num_envs, device, args)
    warm(fleet, actor, gen, args.warmup)
    r = measure_rate(fleet, actor, gen, args.steps)
    print(f"  {r['step_ms']:.1f} ms per policy step  ->  "
          f"{r['env_steps_s']:.0f} env-steps/s  "
          f"({r['body_steps_s']:.0f} body steps/s)")
    print(f"  implied rsl_rl collection time: {24 * r['step_ms'] / 1e3:.2f} s "
          f"per iteration of 24 steps")
    if "smi_util_mean" in r:
        _mem = r.get("smi_mem_mb", float("nan"))
        _memtxt = ("memory not reported (unified memory)"
                   if _mem != _mem else f"memory {_mem / 1024:.1f} GB")
        print(f"  nvidia-smi utilization.gpu over the window: "
              f"mean {r['smi_util_mean']:.0f}%, max {r['smi_util_max']:.0f}%, "
              f"{_memtxt}")

    print()
    print(f"PROFILE at {args.num_envs} envs")
    phases = install_phase_ranges(fleet.task)
    profile_window(fleet, actor, gen, args.profile_steps, phases, args.top)


if __name__ == "__main__":
    main()
