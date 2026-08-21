"""Full-stack integration: simulated robot driven by the real deployment code.

Everything except the robot and the I2C bus is the code that will run on the
Jetson: OccupancyGrid, TankPolicy, SafetyLayer, MotorBridge, StepLogger and
control_loop. The loop is closed through MotorBridge's rad/s -> board units
conversion and back through encoder differentiation, so a sign or scale error
anywhere in that chain shows up as the robot failing to reach its goal.

The plant is a deliberately different first-order differential-drive model,
not Isaac physics. This tests the PLUMBING - frames, signs, units, ordering,
timing - not the policy's competence, which was already measured in sim.

Run:  python C:/simTankJetson/tests/test_integration.py
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from control_node import LoopConfig, SensorSource, control_loop  # noqa: E402
from motor_bridge import HiwonderEMM, MotorBridge  # noqa: E402
from ray_extractor import OccupancyGrid  # noqa: E402
from safety import SafetyConfig, SafetyLayer  # noqa: E402
from step_logger import StepLogger, read_log, summarize  # noqa: E402
from tank_runtime import ROBOT_RADIUS, TankPolicy  # noqa: E402
from test_motor_bridge import CFG, COUNTS_PER_RADPS, SimulatedBoard  # noqa: E402

DRIVER_CKPT = "C:/IsaacLab/logs/tank_velocity/2026-08-05_23-21-45/model_2200.pt"
NAV_CKPT = "C:/IsaacLab/logs/tank_room/2026-08-07_17-19-43/model_3798.pt"

DT = 1.0 / 50.0
WHEEL_R = 0.044
HALF_TRACK = 0.10
TAU = 0.08

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{len(results)}] {name}")
    if detail:
        print(f"    {detail}")
    print(f"    {'PASS' if ok else 'FAIL'}")


# ---------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 500.0

    def __call__(self):
        return self.t


class Plant:
    """First-order differential drive with pose integration."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.x, self.y, self.yaw = x, y, yaw
        self.v, self.w = 0.0, 0.0

    def advance(self, wl, wr, dt):
        v_t = 0.5 * (wl + wr) * WHEEL_R
        w_t = (wr - wl) * WHEEL_R / (2.0 * HALF_TRACK)
        a = 1.0 - math.exp(-dt / TAU)
        self.v += a * (v_t - self.v)
        self.w += a * (w_t - self.w)
        self.yaw += self.w * dt
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt


def box_points(cx, cy, yaw, hx, hy, spacing=0.01, zs=(0.12, 0.30, 0.45)):
    us, vs = [], []
    for u in np.linspace(-hx, hx, max(2, int(2 * hx / spacing))):
        us += [u, u]; vs += [-hy, hy]
    for v in np.linspace(-hy, hy, max(2, int(2 * hy / spacing))):
        us += [-hx, hx]; vs += [v, v]
    u, v = np.array(us), np.array(vs)
    x = cx + u * math.cos(yaw) - v * math.sin(yaw)
    y = cy + u * math.sin(yaw) + v * math.cos(yaw)
    return np.concatenate(
        [np.stack([x, y, np.full_like(x, z)], axis=1) for z in zs]
    ).astype(np.float32)


class World:
    """Boxes plus a floor plane that must be invisible to the sensing band."""

    def __init__(self, boxes):
        self.boxes = boxes
        clouds = [box_points(*b) for b in boxes] if boxes else []
        # floor returns at 2 cm: inside the LiDAR's view, below the 7 cm band
        gx, gy = np.meshgrid(np.arange(-2, 6, 0.10), np.arange(-3, 3, 0.10))
        floor = np.stack([gx.ravel(), gy.ravel(),
                          np.full(gx.size, 0.02, dtype=np.float32)], axis=1)
        clouds.append(floor.astype(np.float32))
        self.cloud = np.concatenate(clouds, axis=0) if clouds else np.zeros((0, 3), np.float32)

    def clearance(self, x, y):
        """Distance from (x, y) to the nearest box surface."""
        best = 1e9
        for cx, cy, yw, hx, hy in self.boxes:
            dx, dy = x - cx, y - cy
            px = dx * math.cos(yw) + dy * math.sin(yw)
            py = -dx * math.sin(yw) + dy * math.cos(yw)
            qx = max(-hx, min(hx, px))
            qy = max(-hy, min(hy, py))
            best = min(best, math.hypot(px - qx, py - qy))
        return best


class SimSource(SensorSource):
    def __init__(self, plant, world, clock, scan_divisor=5):
        self.plant, self.world, self.clock = plant, world, clock
        self.scan_divisor = scan_divisor
        self.n = 0
        self._served = -1

    def poll(self):
        self.n += 1

    def pose(self):
        return (self.plant.x, self.plant.y, self.plant.yaw)

    def velocity(self):
        return (self.plant.v, self.plant.w)

    def cloud(self):
        tick = self.n // self.scan_divisor
        if tick == self._served:
            return None
        self._served = tick
        return self.world.cloud

    def odom_time(self):
        return self.clock()

    def cloud_time(self):
        return self.clock()


def run_scenario(name, boxes, goals, start=(0.0, 0.0, 0.0), max_steps=2500,
                 max_wheel=18.0, log_dir=None):
    """Drive the full stack through a scenario. Returns a result dict."""
    clock = Clock()
    plant = Plant(*start)
    world = World(boxes)
    sim = SimulatedBoard()
    bridge = MotorBridge(HiwonderEMM(sim, CFG["address"]), CFG, clock=clock)
    bridge.configure_board()
    policy = TankPolicy(DRIVER_CKPT, NAV_CKPT, device="cpu")
    safety = SafetyLayer(
        SafetyConfig(max_wheel_radps=max_wheel, log_transitions=False), clock=clock)
    source = SimSource(plant, world, clock)
    grid = OccupancyGrid(decay=0.9)

    trace = {"min_clearance": 1e9, "path": []}

    def sleep(dt):
        """Advance simulated time, the board's encoders and the plant."""
        if dt <= 0.0:
            dt = DT
        speeds = sim.signed_speeds()
        left = (speeds[CFG["channels"]["front_left"]] / COUNTS_PER_RADPS
                * CFG["signs"]["front_left"])
        right = (speeds[CFG["channels"]["front_right"]] / COUNTS_PER_RADPS
                 * CFG["signs"]["front_right"])
        sim.advance(dt)
        plant.advance(left, right, dt)
        clock.t += dt
        trace["min_clearance"] = min(trace["min_clearance"],
                                     world.clearance(plant.x, plant.y))
        trace["path"].append((plant.x, plant.y))

    logger = None
    tmp = None
    if log_dir is None:
        tmp = tempfile.mkdtemp(prefix="tankint_")
        log_dir = tmp
    logger = StepLogger(log_dir, name=f"{name}.jsonl", flush_every=50)

    try:
        summary = control_loop(
            source, policy, bridge, safety, logger, goals,
            grid=grid,
            cfg=LoopConfig(max_steps=max_steps, print_every=0),
            clock=clock, sleep=sleep,
        )
    finally:
        logger.close()

    summary.update(trace)
    summary["log_path"] = logger.path
    summary["tmp"] = tmp
    summary["final_pose"] = (plant.x, plant.y, plant.yaw)
    return summary


# ---------------------------------------------------------------------------

def main() -> int:
    for p in (DRIVER_CKPT, NAV_CKPT):
        if not os.path.exists(p):
            print(f"FAIL: missing checkpoint {p}")
            return 1

    tmps = []

    # -- A. open floor, goal 2 m ahead (validation ladder step 2) -----------
    r = run_scenario("open_floor", boxes=[], goals=[(2.0, 0.0)])
    tmps.append(r["tmp"])
    check("open floor: reaches a goal 2 m straight ahead",
          r["goals_reached"] == 1,
          f"{r['goals_reached']}/1 goals in {r['steps']} steps "
          f"({r['steps']*DT:.1f} s simulated), final pose "
          f"({r['final_pose'][0]:.2f}, {r['final_pose'][1]:.2f})")

    # -- B. the floor must not be mistaken for an obstacle ------------------
    recs = read_log(r["log_path"])
    steps = [s for s in recs if s.get("type") == "step"]
    min_ray_seen = min((s["min_fwd_ray"] for s in steps if "min_fwd_ray" in s),
                       default=None)
    check("floor returns at 2 cm never register as an obstacle",
          min_ray_seen is not None and min_ray_seen > 2.9,
          f"minimum forward ray over the whole open-floor run: {min_ray_seen:.3f} m "
          f"(3.0 = nothing seen, which is correct for an empty floor)")

    # -- C. sign coherence across the full chain ----------------------------
    # A swapped wire or a flipped yaw convention drives these to near 0%. They
    # do not reach exactly 100% even when everything is correct: during a
    # direction reversal the wheel is still coasting one way while the command
    # has already flipped, so a few steps legitimately disagree.
    text = summarize(recs)
    pcts = {}
    for ln in text.split("\n"):
        for key, tag in (("left", "left  wheel command/measurement sign agreement:"),
                         ("right", "right wheel command/measurement sign agreement:"),
                         ("turn", "turn direction agreement")):
            if tag in ln:
                pcts[key] = float(ln.split(":")[1].strip().split("%")[0])
    ok = len(pcts) == 3 and all(v >= 95.0 for v in pcts.values())
    check("commanded and measured directions agree through the I2C layer",
          ok,
          f"left {pcts.get('left')}%, right {pcts.get('right')}%, "
          f"turn {pcts.get('turn')}% (threshold 95%; a swapped wire or flipped "
          f"yaw sign would read near 0%, the shortfall here is reversal transients)")

    # -- D. one box between tank and goal (ladder step 3) -------------------
    boxes = [(1.5, 0.0, 0.0, 0.12, 0.45)]      # 0.9 m wide wall across the path
    r2 = run_scenario("one_box", boxes=boxes, goals=[(3.0, 0.0)], max_steps=3000)
    tmps.append(r2["tmp"])
    check("one box: reaches a goal 3 m ahead with a wall in the way",
          r2["goals_reached"] == 1,
          f"{r2['goals_reached']}/1 goals in {r2['steps']} steps "
          f"({r2['steps']*DT:.1f} s simulated), reason '{r2['reason']}'")
    check("one box: never collided",
          r2["min_clearance"] > ROBOT_RADIUS,
          f"closest approach to the box surface {r2['min_clearance']:.3f} m "
          f"(collision threshold {ROBOT_RADIUS} m)")

    # -- E. a multi-goal route ----------------------------------------------
    r3 = run_scenario("route", boxes=[(1.6, 0.6, 0.5, 0.15, 0.3)],
                      goals=[(2.5, 0.0), (2.5, 1.6), (0.0, 0.0)], max_steps=6000)
    tmps.append(r3["tmp"])
    check("multi-goal route: visits every waypoint in order",
          r3["goals_reached"] == 3,
          f"{r3['goals_reached']}/3 goals in {r3['steps']} steps "
          f"({r3['steps']*DT:.1f} s simulated), reason '{r3['reason']}'")
    check("multi-goal route: never collided",
          r3["min_clearance"] > ROBOT_RADIUS,
          f"closest approach {r3['min_clearance']:.3f} m")

    # -- F. the speed cap is respected end to end ---------------------------
    r4 = run_scenario("capped", boxes=[], goals=[(2.0, 0.0)], max_wheel=5.0,
                      max_steps=3000)
    tmps.append(r4["tmp"])
    recs4 = read_log(r4["log_path"])
    peak = max(max(abs(s["wl"]), abs(s["wr"]))
               for s in recs4 if s.get("type") == "step")
    check("a 5 rad/s cap is never exceeded at the motor interface",
          peak <= 5.0 + 1e-6 and r4["goals_reached"] == 1,
          f"peak commanded wheel speed {peak:.3f} rad/s, still reached the goal "
          f"in {r4['steps']*DT:.1f} s (slower, as expected)")

    # -- G. estop stops the robot mid-drive ---------------------------------
    clock = Clock()
    plant = Plant()
    world = World([])
    sim = SimulatedBoard()
    bridge = MotorBridge(HiwonderEMM(sim, CFG["address"]), CFG, clock=clock)
    bridge.configure_board()
    policy = TankPolicy(DRIVER_CKPT, NAV_CKPT, device="cpu")
    safety = SafetyLayer(SafetyConfig(log_transitions=False), clock=clock)
    source = SimSource(plant, world, clock)
    fired = {"done": False}

    def sleep_estop(dt):
        if dt <= 0.0:
            dt = DT
        speeds = sim.signed_speeds()
        left = (speeds[CFG["channels"]["front_left"]] / COUNTS_PER_RADPS
                * CFG["signs"]["front_left"])
        right = (speeds[CFG["channels"]["front_right"]] / COUNTS_PER_RADPS
                 * CFG["signs"]["front_right"])
        sim.advance(dt); plant.advance(left, right, dt); clock.t += dt
        if plant.x > 0.5 and not fired["done"]:
            safety.estop()
            fired["done"] = True

    control_loop(source, policy, bridge, safety, None, [(5.0, 0.0)],
                 grid=OccupancyGrid(decay=0.9),
                 cfg=LoopConfig(max_steps=1500, print_every=0),
                 clock=clock, sleep=sleep_estop)
    check("estop mid-drive brings the robot to a halt and keeps it there",
          fired["done"] and abs(plant.v) < 0.02 and sim.regs[0x33] == [0, 0, 0, 0],
          f"estop fired at x=0.5 m, final speed {plant.v:.4f} m/s, "
          f"final board speed register {sim.regs[0x33]}")

    # -- H. dry run never commands a motor -----------------------------------
    clock = Clock()
    plant = Plant()
    sim = SimulatedBoard()
    bridge = MotorBridge(HiwonderEMM(sim, CFG["address"]), CFG, clock=clock)
    bridge.configure_board()
    policy = TankPolicy(DRIVER_CKPT, NAV_CKPT, device="cpu")
    safety = SafetyLayer(SafetyConfig(log_transitions=False), clock=clock)
    source = SimSource(plant, World([]), clock)
    nonzero = {"seen": False}

    def sleep_dry(dt):
        if any(s != 0 for s in sim.signed_speeds()):
            nonzero["seen"] = True
        clock.t += (dt if dt > 0 else DT)

    control_loop(source, policy, bridge, safety, None, [(2.0, 0.0)],
                 grid=OccupancyGrid(decay=0.9),
                 cfg=LoopConfig(max_steps=300, print_every=0, dry_run=True),
                 clock=clock, sleep=sleep_dry)
    check("--dry-run runs the whole stack without ever commanding a motor",
          not nonzero["seen"],
          "board speed register stayed at zero for all 300 steps while the "
          "policy was running")

    for t in tmps:
        if t:
            shutil.rmtree(t, ignore_errors=True)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
