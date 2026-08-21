"""Closed-loop equivalence test: tank_runtime.TankPolicy vs the sim's own code.

The reference side is a direct transcription of the Isaac Lab control path,
built on the SIMULATOR's real modules imported from C:/tank_rl:
  - obstacle_math.FrozenDriver
  - obstacle_math.DriverObsBuffer
  - obstacle_math.ray_distances
transcribing TankRoomEnv._get_observations / TankObstacleEnv._pre_physics_step
step ordering exactly.

Both sides are driven by the same deterministic fake plant, so any ordering,
indexing or scaling divergence compounds over the run instead of cancelling.

Run:  python C:/simTankJetson/tests/test_runtime.py
"""

from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, "C:/tank_rl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import obstacle_math as om  # noqa: E402  (the simulator's real module)

from tank_runtime import (  # noqa: E402
    EMA_ALPHA,
    MAX_WHEEL_SPEED,
    RAY_COUNT,
    RAY_MAX,
    V_MAX,
    W_MAX,
    TankPolicy,
    load_actor,
)

DRIVER_CKPT = "C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt"
NAV_CKPT = "C:/IsaacLab/logs/tank_room/2026-08-07_17-19-43/model_3798.pt"

DEV = "cpu"
STEPS = 600

# Fake plant constants (not the real robot; just a deterministic closed loop)
WHEEL_R = 0.044
HALF_TRACK = 0.10
DT = 1.0 / 50.0


class FakePlant:
    """Deterministic first-order plant so both paths see identical feedback."""

    def __init__(self):
        self.x, self.y, self.yaw = 0.0, 0.0, 0.3
        self.v, self.w = 0.0, 0.0
        self.jl, self.jr = 0.0, 0.0

    def apply(self, wl: float, wr: float):
        v_t = 0.5 * (wl + wr) * WHEEL_R
        w_t = (wr - wl) * WHEEL_R / (2.0 * HALF_TRACK)
        self.v += 0.25 * (v_t - self.v)
        self.w += 0.25 * (w_t - self.w)
        self.jl += 0.50 * (wl - self.jl)
        self.jr += 0.50 * (wr - self.jr)
        self.yaw += self.w * DT
        self.x += self.v * math.cos(self.yaw) * DT
        self.y += self.v * math.sin(self.yaw) * DT


def make_world():
    """Three oriented boxes plus a goal, in the sim's tensor layout."""
    box_pos = torch.tensor([[[1.6, 0.35], [3.0, -0.60], [4.4, 0.20]]])
    box_yaw = torch.tensor([[0.4, -0.9, 1.2]])
    box_half = torch.tensor([[[0.40, 0.05], [0.18, 0.22], [0.35, 0.06]]])
    box_active = torch.ones(1, 3, dtype=torch.bool)
    goal = torch.tensor([[5.5, 0.8]])
    return box_pos, box_yaw, box_half, box_active, goal


RAY_ANGLES = torch.arange(RAY_COUNT) * (2.0 * math.pi / RAY_COUNT)


def sense(plant, world, ray_buf, step):
    """Rays held for 5 steps (10 Hz), matching training. No noise (see below)."""
    box_pos, box_yaw, box_half, box_active, goal = world
    if step % 5 == 0:
        pos = torch.tensor([[plant.x, plant.y]])
        yaw = torch.tensor([plant.yaw])
        ray_buf = om.ray_distances(
            pos, yaw, RAY_ANGLES, box_pos, box_yaw, box_half, box_active, RAY_MAX
        )
    dx = float(goal[0, 0]) - plant.x
    dy = float(goal[0, 1]) - plant.y
    dist = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx) - plant.yaw
    return dist, bearing, ray_buf


# ---------------------------------------------------------------------------
# Reference: transcription of the Isaac Lab step ordering
# ---------------------------------------------------------------------------

class SimReference:
    def __init__(self):
        self.driver = om.FrozenDriver(DRIVER_CKPT, DEV)
        self.nav = load_actor(NAV_CKPT, 25, DEV)
        self.dbuf = om.DriverObsBuffer(1, DEV)
        self.cmd = torch.zeros(1, 2, device=DEV)
        self.prev_nav_action = torch.zeros(1, 2, device=DEV)

    @torch.no_grad()
    def step(self, dist, bearing, v, w, jl, jr, ray_buf):
        # --- TankRoomEnv._get_observations ---
        obs = torch.cat(
            [
                torch.tensor([[dist]], dtype=torch.float32),
                torch.tensor([[math.sin(bearing)]], dtype=torch.float32),
                torch.tensor([[math.cos(bearing)]], dtype=torch.float32),
                torch.tensor([[v]], dtype=torch.float32),
                torch.tensor([[w]], dtype=torch.float32),
                self.cmd,
                self.prev_nav_action,
                ray_buf / RAY_MAX,
            ],
            dim=1,
        )
        actions = self.nav(obs)

        # --- TankObstacleEnv._pre_physics_step ---
        a = actions.clamp(-1.0, 1.0)
        nav_action = a
        target_v = (a[:, 0] + 1.0) * 0.5 * V_MAX
        target_w = a[:, 1] * W_MAX
        target = torch.stack((target_v, target_w), dim=1)
        self.cmd = EMA_ALPHA * self.cmd + (1.0 - EMA_ALPHA) * target

        vt = torch.tensor([v], dtype=torch.float32)
        wt = torch.tensor([w], dtype=torch.float32)
        jlt = torch.tensor([jl], dtype=torch.float32)
        jrt = torch.tensor([jr], dtype=torch.float32)
        dobs = self.dbuf.build(
            self.cmd[:, 0], self.cmd[:, 1], vt, wt, jlt, jrt, MAX_WHEEL_SPEED
        )
        wheel = self.driver.act(dobs).clamp(-1.0, 1.0)
        self.dbuf.push(wheel, vt, wt)
        targets = wheel * MAX_WHEEL_SPEED

        # --- TankRoomEnv._get_rewards (tail): prev_nav_action <- nav_action ---
        self.prev_nav_action = nav_action.clone()

        return float(targets[0, 0]), float(targets[0, 1])


# ---------------------------------------------------------------------------

def main():
    for p in (DRIVER_CKPT, NAV_CKPT):
        if not os.path.exists(p):
            print(f"FAIL: missing checkpoint {p}")
            return 1

    torch.manual_seed(0)
    ref = SimReference()
    pol = TankPolicy(DRIVER_CKPT, NAV_CKPT, device=DEV)

    world = make_world()
    plant_r, plant_p = FakePlant(), FakePlant()
    rays_r = torch.full((1, RAY_COUNT), RAY_MAX)
    rays_p = torch.full((1, RAY_COUNT), RAY_MAX)

    worst = 0.0
    worst_step = -1
    max_cmd = 0.0
    for i in range(STEPS):
        d_r, b_r, rays_r = sense(plant_r, world, rays_r, i)
        d_p, b_p, rays_p = sense(plant_p, world, rays_p, i)

        wl_r, wr_r = ref.step(d_r, b_r, plant_r.v, plant_r.w, plant_r.jl, plant_r.jr, rays_r)
        wl_p, wr_p = pol.step(
            d_p, b_p, plant_p.v, plant_p.w, plant_p.jl, plant_p.jr,
            rays_p[0].tolist(),
        )

        err = max(abs(wl_r - wl_p), abs(wr_r - wr_p))
        if err > worst:
            worst, worst_step = err, i
        max_cmd = max(max_cmd, abs(wl_r), abs(wr_r))

        plant_r.apply(wl_r, wr_r)
        plant_p.apply(wl_p, wr_p)

    print(f"[1] closed loop {STEPS} steps")
    print(f"    worst |wheel| divergence : {worst:.3e} rad/s (step {worst_step})")
    print(f"    peak commanded wheel speed: {max_cmd:.2f} rad/s")
    print(f"    reference final pose      : x={plant_r.x:.3f} y={plant_r.y:.3f} yaw={plant_r.yaw:.3f}")
    print(f"    runtime   final pose      : x={plant_p.x:.3f} y={plant_p.y:.3f} yaw={plant_p.yaw:.3f}")
    ok1 = worst < 1e-5
    print(f"    {'PASS' if ok1 else 'FAIL'} (tolerance 1e-5)")

    # -- 2. the loop must actually have exercised the policy ----------------
    moved = math.hypot(plant_r.x, plant_r.y) > 1.0
    print(f"[2] plant travelled {math.hypot(plant_r.x, plant_r.y):.2f} m "
          f"(non-trivial trajectory required)")
    print(f"    {'PASS' if moved else 'FAIL'}")

    # -- 3. reset() clears all state ----------------------------------------
    pol2 = TankPolicy(DRIVER_CKPT, NAV_CKPT, device=DEV)
    rays0 = [RAY_MAX] * RAY_COUNT
    first = pol2.step(2.0, 0.1, 0.0, 0.0, 0.0, 0.0, rays0)
    for _ in range(20):
        pol2.step(1.5, -0.3, 0.2, 0.1, 4.0, 5.0, rays0)
    pol2.reset()
    again = pol2.step(2.0, 0.1, 0.0, 0.0, 0.0, 0.0, rays0)
    ok3 = max(abs(first[0] - again[0]), abs(first[1] - again[1])) < 1e-9
    print(f"[3] reset() restores the initial response: first={first[0]:.6f},{first[1]:.6f} "
          f"after-reset={again[0]:.6f},{again[1]:.6f}")
    print(f"    {'PASS' if ok3 else 'FAIL'}")

    # -- 4. output bounds ----------------------------------------------------
    ok4 = max_cmd <= MAX_WHEEL_SPEED + 1e-6
    print(f"[4] wheel commands stay within +-{MAX_WHEEL_SPEED} rad/s")
    print(f"    {'PASS' if ok4 else 'FAIL'}")

    # -- 5. bearing wrapping must not matter ---------------------------------
    pa = TankPolicy(DRIVER_CKPT, NAV_CKPT, device=DEV)
    pb = TankPolicy(DRIVER_CKPT, NAV_CKPT, device=DEV)
    ra = pa.step(2.0, 0.7, 0.1, 0.0, 3.0, 3.0, rays0)
    rb = pb.step(2.0, 0.7 + 2.0 * math.pi, 0.1, 0.0, 3.0, 3.0, rays0)
    ok5 = max(abs(ra[0] - rb[0]), abs(ra[1] - rb[1])) < 1e-5
    print(f"[5] bearing +2pi gives the same command ({ra[0]:.6f} vs {rb[0]:.6f})")
    print(f"    {'PASS' if ok5 else 'FAIL'}")

    # -- 6. wrong-checkpoint-in-wrong-slot must fail loudly ------------------
    try:
        load_actor(NAV_CKPT, 28, DEV)
        ok6 = False
        print("[6] loading the 25-dim navigator into the 28-dim driver slot: NO ERROR")
    except ValueError as e:
        ok6 = True
        print(f"[6] swapped checkpoints rejected: {e}")
    print(f"    {'PASS' if ok6 else 'FAIL'}")

    allok = ok1 and moved and ok3 and ok4 and ok5 and ok6
    print("\n" + ("ALL TESTS PASSED" if allok else "SOME TESTS FAILED"))
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
