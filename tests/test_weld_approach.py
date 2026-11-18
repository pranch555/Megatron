"""weld_orbit_run's mark and approach: the AMR drives itself to the weld.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_weld_approach.py

Pranav, 2026-11-18: the AMR starts away from the weld, drives round a corner
to it on its own, and does the scripted capture, with no marker and no
trained detector. `--mark` saves the weld's place on the AMR's map from where
the AMR is parked at the lap's start; `--approach` sends it there as a goal,
aims the camera at the weld the whole way, and starts the lap where it
arrives. A fake AMR node (the console's /api/state and /api/cmd?wait=1
behaviour); no network, no gimbal, no camera.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import colour_fusion as CF                                    # noqa: E402
import gimbal as GB                                           # noqa: E402
import weld_orbit as W                                        # noqa: E402
import weld_orbit_run as R                                    # noqa: E402

GB.load_calibration()
MOUNT = CF.CameraMount()
fails = []
n_checks = [0]


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


class Clock:
    """A fake monotonic clock the fake sleep advances."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeNode:
    """The console as the approach sees it. A goto puts it in AUTO and the
    AMR drives toward the goal at `speed` per poll; within 0.2 m it arrives
    (IDLE, note "arrived ..."), as control_node_v3 does at its 0.25 m radius.
    `script` can force a mode at a poll count, for ESTOP and MANUAL cases."""

    def __init__(self, pose=(0.0, 0.0, 0.0), t_node=50.0, ack=None,
                 speed=0.05, script=None, stale_idle_polls=0, never_arrive=False,
                 drop_note=None):
        self.pose = list(pose)
        self.t_node = t_node
        self.mode, self.note = "IDLE", ""
        self.goal = None
        self.ack = ack
        self.speed = speed
        self.script = script or {}
        self.polls = 0
        self.stale = stale_idle_polls
        self.never_arrive = never_arrive
        self.drop_note = drop_note
        self.sent = []

    def state(self):
        self.polls += 1
        self.t_node += 0.1
        if self.polls in self.script:
            self.mode = self.script[self.polls]
        if self.mode == "AUTO" and self.goal is not None:
            if self.stale > 0:
                self.stale -= 1
                return self._snap("IDLE", "")
            dx, dy = self.goal[0] - self.pose[0], self.goal[1] - self.pose[1]
            d = math.hypot(dx, dy)
            if self.drop_note and d < 1.0:
                self.mode, self.note, self.goal = "IDLE", self.drop_note, None
            elif d < 0.2 and not self.never_arrive:
                self.mode, self.note, self.goal = "IDLE", "arrived (goal)", None
            else:
                step = min(self.speed, d)
                self.pose[0] += step * dx / max(d, 1e-9)
                self.pose[1] += step * dy / max(d, 1e-9)
                self.pose[2] = math.atan2(dy, dx)
        return self._snap(self.mode, self.note)

    def _snap(self, mode, note):
        return {"t": round(self.t_node, 3), "mode": mode, "note": note,
                "pose": {"x": self.pose[0], "y": self.pose[1], "yaw": self.pose[2]},
                "vel": {"v": 0.0, "w": 0.0}, "safety": {"state": "ok"}}

    def cmd_ack(self, obj, timeout_s=6.0):
        self.sent.append(obj)
        if self.ack is not None:
            return self.ack
        if obj.get("cmd") == "goto":
            self.goal = (obj["x"], obj["y"])
            self.mode, self.note = "AUTO", ""
        return {"type": "ack", "ok": True, "cmd": obj.get("cmd")}

    def cmd(self, obj):
        self.sent.append(obj)
        if obj.get("cmd") == "cancel":
            self.mode, self.goal = "IDLE", None
        return True


class FakeGimbal:
    def __init__(self):
        self.targets = []

    def set_target(self, pan, tilt):
        self.targets.append((pan, tilt))


def run_approach(node, weld, spot, stop_at=None, timeout_s=R.APPROACH_TIMEOUT_S):
    clk = Clock()
    gim = FakeGimbal()
    polls = [0]

    def should_stop():
        polls[0] += 1
        return stop_at is not None and polls[0] >= stop_at
    ok, why = R.approach(node, node.state, gim, MOUNT, weld, spot, should_stop,
                         clock=clk, sleep=clk.sleep, log=lambda *_: None,
                         timeout_s=timeout_s)
    return ok, why, gim


# ==========================================================================
print("== 1. where the weld is, from where the AMR is parked ==")
for yaw_deg, side, want in ((0, "right", (0.0, -0.595)), (0, "left", (0.0, 0.595)),
                            (90, "right", (0.595, 0.0)), (180, "right", (0.0, 0.595)),
                            (-90, "left", (0.595, 0.0))):
    got = R.weld_beside((0.0, 0.0, math.radians(yaw_deg)), 0.595, side)
    check(f"facing {yaw_deg:+d} deg, weld on the {side}: at ({want[0]:+.3f}, {want[1]:+.3f})",
          math.hypot(got[0] - want[0], got[1] - want[1]) < 1e-9,
          f"got ({got[0]:+.4f}, {got[1]:+.4f})")
# The lap's own geometry agrees: park the AMR at the circle's tangent pose
# (clockwise, weld on the right) and the mark lands on the circle's centre.
# (0.8 m: with a default mount at_radius refuses the real 0.595 m circle for
# its tilt; the real run allows the recorded tilt at the stop, apply_aim.)
geo = W.OrbitGeometry.at_radius((2.0, 1.0), 0.01, 0.8, MOUNT, -1)
worst = 0.0
for th in range(0, 360, 30):
    pose = geo.tangent_pose(math.radians(th))
    wx, wy = R.weld_beside(pose, geo.radius_m, "right")
    worst = max(worst, math.hypot(wx - 2.0, wy - 1.0))
check("parked anywhere on the lap's clockwise circle, the mark IS the weld "
      "(the lap's tangent_pose and the mark agree)", worst < 1e-6, f"worst {worst:.2e} m")
cam = R.weld_beside(geo.tangent_pose(0.7), geo.radius_m, "right")
pan, _t, _l, _s = W.look_at(geo.tangent_pose(0.7), (cam[0], cam[1], 0.01), MOUNT)
check("... and from there the camera looks to the RIGHT at it (pan negative)",
      pan < -60.0, f"pan {pan:+.1f} deg")

# ==========================================================================
print("\n== 2. --mark: only from a parked AMR with a trustworthy position ==")


def states(seq):
    it = iter(seq)
    last = [None]

    def fn():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]
    return fn


def snap(x=1.0, y=2.0, yaw=0.5, v=0.0, w=0.0, safety="ok", t=40.0, **kw):
    d = {"t": t, "pose": {"x": x, "y": y, "yaw": yaw}, "vel": {"v": v, "w": w},
         "safety": {"state": safety}, "mode": "MANUAL"}
    d.update(kw)
    return d


clk = Clock()
site = R.mark_site(states([snap(t=40.0 + 0.1 * i) for i in range(15)]), 0.595,
                   "right", clock=clk, sleep=clk.sleep, wall=lambda: 5000.0)
want = R.weld_beside((1.0, 2.0, 0.5), 0.595, "right")
check("parked: the weld and the lap's start are saved, with the run it was made in",
      abs(site["weld_odom"][0] - want[0]) < 1e-3 and abs(site["weld_odom"][1] - want[1]) < 1e-3
      and site["mark_pose"][:2] == [1.0, 2.0] and site["node_started"] is not None,
      json.dumps(site))


def refused(seq, words):
    c = Clock()
    try:
        R.mark_site(states(seq), 0.595, "right", clock=c, sleep=c.sleep,
                    wall=lambda: 5000.0)
    except RuntimeError as exc:
        return all(wd in str(exc) for wd in words), str(exc)
    return False, "was NOT refused"


for name, seq, words in (
        ("moving", [snap(v=0.1)] * 15, ["moving"]),
        ("turning", [snap(w=0.3)] * 15, ["moving"]),
        ("FAST-LIO silent (watchdog_odom)", [snap(safety="watchdog_odom")] * 15, ["cannot be trusted"]),
        ("FAST-LIO diverged", [snap(safety="diverged")] * 15, ["cannot be trusted"]),
        ("wheel odometry (weld_base.py)", [snap(odometry="wheels")] * 15, ["wheel odometry"]),
        ("the pose sliding 5 cm while parked",
         [snap(x=1.0 + 0.005 * i) for i in range(15)], ["moved"]),
        ("no state at all", [None] * 15, ["no state"])):
    ok, msg = refused(seq, words)
    check(f"refused: {name}", ok, msg[:110])

# ==========================================================================
print("\n== 3. a mark holds only in the run of ./run_tank.sh it was made in ==")
site = {"node_started": 4960.0, "marked": "x"}
check("same run (node start time unchanged): allowed",
      R.session_problem(site, {"t": 100.0}, wall=lambda: 5060.0) == "")
why = R.session_problem(site, {"t": 10.0}, wall=lambda: 5300.0)
check("a later run (the node restarted): refused, saying FAST-LIO's map restarted",
      "EARLIER run" in why and "--mark again" in why, why[:110])
check("a mark that does not say its run: refused",
      R.session_problem({}, {"t": 1.0}) != "")
check("no state from the node: refused", R.session_problem(site, None) != "")

# ==========================================================================
print("\n== 4. --approach: a goal to the lap's start, the camera on the weld ==")
weld = (3.0, 2.0, 0.01)
spot = (3.0, 2.595)
node = FakeNode(pose=(0.0, 0.0, 0.0))
ok, why, gim = run_approach(node, weld, spot)
gotos = [c for c in node.sent if c.get("cmd") == "goto"]
check("drives there and says it arrived", ok and "arrived" in why, why)
check("... with exactly ONE goal, to the lap's start (what a click on the AMR map sends)",
      len(gotos) == 1 and abs(gotos[0]["x"] - 3.0) < 1e-6 and abs(gotos[0]["y"] - 2.595) < 1e-6,
      json.dumps(gotos))
p = node.pose
pan_end, tilt_end, _l, _s = W.look_at((p[0], p[1], p[2]), weld, MOUNT)
check("the camera was aimed at the weld along the way and ends on it",
      len(gim.targets) >= 3 and abs(W.wrap_deg(gim.targets[-1][0] - pan_end)) <= R.APPROACH_AIM_STEP_DEG + 1e-6,
      f"{len(gim.targets)} aims, last pan {gim.targets[-1][0]:+.1f} vs {pan_end:+.1f}")
check("... and not on every poll (it re-aims only past "
      f"{R.APPROACH_AIM_STEP_DEG} deg)", len(gim.targets) < node.polls,
      f"{len(gim.targets)} aims in {node.polls} polls")
check("no cancel was sent on a clean arrival",
      not any(c.get("cmd") == "cancel" for c in node.sent))

node = FakeNode(ack={"ok": False, "reason": "Can't go there: inside an obstacle"})
ok, why, _g = run_approach(node, weld, spot)
check("a refused goal: not started, and the AMR's own reason is shown",
      not ok and "inside an obstacle" in why, why)

node = FakeNode(script={20: "ESTOP"})
ok, why, _g = run_approach(node, weld, spot)
check("ESTOP on the way: stops, says ESTOP", not ok and "ESTOP" in why, why)

node = FakeNode(script={20: "MANUAL"})
ok, why, _g = run_approach(node, weld, spot)
check("someone takes the wheels on the way: stops, says MANUAL",
      not ok and "MANUAL" in why, why)

node = FakeNode(never_arrive=True, speed=0.0)
ok, why, _g = run_approach(node, weld, spot, timeout_s=30.0)
check("never gets there: the goal is CANCELLED at the timeout",
      not ok and "cancelled" in why and any(c.get("cmd") == "cancel" for c in node.sent), why)

node = FakeNode()
ok, why, _g = run_approach(node, weld, spot, stop_at=10)
check("Ctrl-C on the way: the goal is cancelled",
      not ok and any(c.get("cmd") == "cancel" for c in node.sent), why)

node = FakeNode(drop_note="no route - it is walled off")
ok, why, _g = run_approach(node, weld, spot)
check("the goal ends without arriving: stops, with the AMR's note",
      not ok and "walled off" in why, why)

node = FakeNode(stale_idle_polls=3)
ok, why, _g = run_approach(node, weld, spot)
check("an IDLE snapshot from before the goal was taken is not read as the end",
      ok, why)

# Arrived, but outside the radius the lap can enter its circle from.
node = FakeNode()
orig = node.state


def far_arrival():
    s = orig()
    if s["mode"] == "IDLE" and s["note"].startswith("arrived"):
        s["pose"]["x"] += 0.6
    return s


node.state = far_arrival
ok, why = R.approach(node, node.state, FakeGimbal(), MOUNT, weld, spot,
                         lambda: False, clock=Clock(), sleep=lambda s: None,
                         log=lambda *_: None)
check("arrived too far from the lap's start: refused before the lap",
      not ok and "more than" in why, why)

# ==========================================================================
print("\n== 5. the mark is saved into weld_aim.json and read back ==")
with tempfile.TemporaryDirectory() as d:
    aim = os.path.join(d, "weld_aim.json")
    try:
        R.save_site(aim, {"weld_odom": [0, 0], "mark_pose": [0, 0, 0]})
        no_aim = False
    except RuntimeError as exc:
        no_aim = "record the aim first" in str(exc)
    check("no recorded aim: the mark is refused, saying to record the aim first", no_aim)
    with open(aim, "w") as f:
        json.dump({"radius_m": 0.5953, "weld_side": "right", "pan_deg": -80.0}, f)
    try:
        R.load_site(aim)
        unmarked = False
    except RuntimeError as exc:
        unmarked = "--mark" in str(exc)
    check("an aim with no mark: --approach is refused, saying to --mark", unmarked)
    site = {"weld_odom": [1.5, -0.4], "mark_pose": [1.5, 0.19, 3.14],
            "radius_m": 0.5953, "weld_side": "right", "node_started": 1.0}
    R.save_site(aim, site)
    with open(aim) as f:
        back = json.load(f)
    check("the mark is saved beside the recorded aim, which is untouched",
          back["site"] == site and back["pan_deg"] == -80.0 and back["radius_m"] == 0.5953)
    check("and read back for --approach", R.load_site(aim) == site)

# ==========================================================================
print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed")
if fails:
    print("FAILED:")
    for f in fails:
        print(f"  {f}")
    sys.exit(1)
print("ALL CHECKS PASSED")
