"""pose_slip: does the wheel check catch the 2026-11-09 runaway, and stay quiet
on honest driving?

CLAUDE.md 16.12: a safety check that false-alarms is worse than no check,
because people learn to ignore it. Every group asserts BOTH directions, and
the thresholds are pinned against the real drive logs where they are present
(group 7), not only against the synthetic shapes in groups 1 to 6.
"""
import math
import os
import random
import re
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                     # noqa: E402

import pose_slip as PS                                 # noqa: E402
from pose_slip import PoseSlipWatch                    # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def drive(seconds, speed, truth, pose_delay=0.08, noise_m=0.01,
          measured=True, watch=None, seed=0):
    """Feed a watch at the node's rates: wheels at 50 Hz, poses at 10 Hz.

    speed(t) is what the ENCODERS say, truth(t) where FAST-LIO says the AMR
    is. The pose arriving at t describes truth(t - pose_delay): FAST-LIO is
    late, which is the honest disagreement the watch must forgive.
    Returns (watch, [verdict times]).
    """
    rng = random.Random(seed)
    w = watch or PoseSlipWatch()
    fired = []
    t, next_pose = 0.0, 0.0
    while t < seconds:
        w.feed_wheels(t, speed(t), measured)
        if t >= next_pose - 1e-9:
            x, y = truth(max(t - pose_delay, 0.0))
            vd = w.feed_pose(t, x + rng.gauss(0, noise_m),
                             y + rng.gauss(0, noise_m))
            if vd is not None:
                fired.append(t)
            next_pose += 0.1
        t += 0.02
    return w, fired


def integrate(speed, dt=0.002):
    """truth(t) for a straight run along x at speed(t)."""
    cache = {}

    def truth(t):
        k = round(t, 3)
        if k not in cache:
            n = int(t / dt)
            cache[k] = (sum(speed(i * dt) for i in range(n)) * dt, 0.0)
        return cache[k]
    return truth


print("== 1. honest driving never trips it ==")
# Start, cruise at V_MAX, stop. FAST-LIO 0.2 s late: the worst measured
# estimator lag (16.1, 218 ms), so the pose keeps moving for 0.2 s after the
# tracks stop, which is the 5-8 cm "unwind" the tolerance exists for.
def cruise(t):
    if t < 0.5:
        return 0.31 * t / 0.5
    return 0.31 if t < 8.0 else 0.0
w, fired = drive(12.0, cruise, integrate(cruise), pose_delay=0.2)
check("12 s of start, cruise and stop, pose 0.2 s late, is not a slip",
      not fired, f"worst accumulated {w.worst_acc_m:.2f} m")
check("and nothing near the threshold builds up",
      w.worst_acc_m < 0.5 * PS.ACC_M, f"{w.worst_acc_m:.2f} m")

# A pivot in place with the reported centre 4 cm off the turning point: the
# 11-09 pivots fitted 0-5 cm before the estimator degraded.
def pivot_truth(t):
    a = 1.5 * t
    return 0.04 * math.cos(a), 0.04 * math.sin(a)
w, fired = drive(10.0, lambda t: 0.0, pivot_truth)
check("a 10 s pivot with the centre 4 cm off is not a slip", not fired,
      f"worst {w.worst_acc_m:.2f} m")

print("\n== 2. the 2026-11-09 runaway DOES trip it ==")
# 466.0-469.5 s: both tracks stopped, the pose sliding 0.35 m/s.
def slide(t):
    return (0.0, 0.0) if t < 2.0 else (0.35 * (t - 2.0), 0.0)
w, fired = drive(10.0, lambda t: 0.0, slide)
check("tracks stopped and the pose sliding 0.35 m/s is caught", bool(fired),
      f"fired at {fired[:1]}")
if fired:
    after = fired[0] - 2.0
    check("caught within 4 s of the slide starting, not before 1.5 s",
          1.5 <= after <= 4.0, f"{after:.1f} s after it began; the pose had "
          f"slid {0.35 * after:.2f} m")
    check("and it speaks ONCE per run", len(fired) == 1, f"{len(fired)}")
    r = w.last.reason()
    check("its reason says what it saw and names the hand-moved case",
          "more than the tracks rolled" in r and "lifted or pushed" in r, r)

print("\n== 3. while DRIVING: a sustained overstatement trips it, a short one does not ==")
# The tracks drive 0.20 m/s; the pose claims 0.45 m/s.
def over(t):
    return (0.45 * t, 0.0)
w, fired = drive(8.0, lambda t: 0.20, over)
check("pose 0.45 m/s against tracks 0.20 m/s, sustained, is caught",
      bool(fired), f"fired at {fired[:1]}")
# drive_v3_2026-08-24_20-33-56 at 315 s: 0.41 then 0.49 m in two seconds
# against 0.22 and 0.23 from the encoders, then back in agreement. That drive
# reached 7 goals of 7.
def glitch(t):
    if t < 3.0:
        return (0.22 * t, 0.0)
    if t < 5.0:
        return (0.66 + 0.45 * (t - 3.0), 0.0)
    return (1.56 + 0.22 * (t - 5.0), 0.0)
w, fired = drive(12.0, lambda t: 0.22, glitch)
check("the two-second 08-24 overstatement is NOT caught", not fired,
      f"worst accumulated {w.worst_acc_m:.2f} m against ACC_M {PS.ACC_M}")

print("\n== 4. nothing is judged on a speed that was not MEASURED ==")
w, fired = drive(10.0, lambda t: 0.0, slide, measured=False)
check("the same slide, with the speed from the command model, says nothing",
      not fired, "comparing the pose to the AMR's own intention proves nothing")

print("\n== 5. one verdict per run; a fresh run, or a reset, can speak again ==")
def two_slides(t):
    if t < 2.0:
        return (0.0, 0.0)
    if t < 8.0:
        return (0.35 * (t - 2.0), 0.0)
    if t < 12.0:
        return (2.1, 0.0)
    return (2.1 + 0.35 * (t - 12.0), 0.0)
w, fired = drive(18.0, lambda t: 0.0, two_slides)
check("two slides with agreement between them give two verdicts",
      len(fired) == 2, f"{fired}")
w = PoseSlipWatch()
w, fired = drive(10.0, lambda t: 0.0, slide, watch=w)
w.reset()
check("reset() clears the run", w.accumulated_m == 0.0 and w.last is None)

print("\n== 6. a gap in the poses restarts the count ==")
w = PoseSlipWatch()
for k in range(30):               # 3 s of sliding poses, wheels stopped
    t = 0.1 * k
    w.feed_wheels(t, 0.0)
    w.feed_pose(t, 0.35 * t, 0.0)
acc_before = w.accumulated_m
w.feed_wheels(5.0, 0.0)
w.feed_pose(5.0, 2.0, 0.0)        # 2 s of silence
check("a 2 s gap ends the run", w.accumulated_m == 0.0,
      f"{acc_before:.2f} m before the gap")

print("\n== 7. replayed against the real drives ==")
NUM = rb"(-?[\d.]+(?:[eE][-+]?\d+)?)"
RX = re.compile(rb'"t":' + NUM + rb',.*?"mode":"(\w+)","x":' + NUM
                + rb',"y":' + NUM + rb',"yaw":' + NUM + rb',"v":' + NUM)
RV = re.compile(rb'"vsrc":(?:"(\w+)"|null)')
RO = re.compile(rb'"oage":' + NUM)


def replay(name):
    """[(t, mode)] of every verdict over a real drive log, or None."""
    path = os.path.join(ROOT, "logs", name)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        if fh.read(40).startswith(b"version https://git-lfs"):
            return None
    w, out, prev = PoseSlipWatch(), [], None
    with open(path, "rb") as fh:
        for raw in fh:
            if b"\x00" in raw:
                break
            if not raw.startswith(b'{"type":"step"'):
                continue
            m = RX.search(raw)
            if not m:
                continue
            t, mode = float(m.group(1)), m.group(2).decode()
            x, y, yaw, v = (float(m.group(k)) for k in (3, 4, 5, 6))
            vs, oa = RV.search(raw), RO.search(raw)
            w.feed_wheels(t, v, bool(vs) and vs.group(1) == b"encoder")
            if (x, y, yaw) == prev:
                continue
            prev = (x, y, yaw)
            age = float(oa.group(1)) if oa else 0.0
            vd = w.feed_pose(t - (age if 0.0 <= age < 0.5 else 0.0), x, y)
            if vd is not None:
                out.append((t, mode))
    return out


mid = replay("drive_v3_2026-11-09_23-57-28.jsonl")
if mid is None:
    print("  SKIP  drive_v3_2026-11-09_23-57-28.jsonl not present: the "
          "threshold is NOT pinned against the drive it was written for")
else:
    auto = [t for t, m in mid if m in ("AUTO", "EXPLORE")]
    check("11-09: it would have stopped the AMR in the 465 s runaway",
          any(464.0 <= t <= 469.0 for t in auto),
          f"AUTO verdicts at {[round(t, 1) for t in auto]}; the goal turned "
          f"'inside an obstacle' at 468.3 s")
    check("11-09: and in the 347 s burst, the first sign of it",
          any(345.0 <= t <= 352.0 for t in auto), f"{auto}")
    check("11-09: never in the first four minutes, when the pose was good",
          not any(t < 240.0 for t, _ in mid), f"{mid}")
for name, why in (("drive_v3_2026-08-24_20-33-56.jsonl", "7 goals of 7"),
                  ("drive_v3_2026-10-19_14-45-50.jsonl",
                   "8 min, FAST-LIO steady (CLAUDE.md 39.10)"),
                  ("drive_v3_2026-10-19_11-29-49.jsonl", "39.9 drive 3")):
    got = replay(name)
    if got is None:
        print(f"  SKIP  {name} not present")
        continue
    auto = [t for t, m in got if m in ("AUTO", "EXPLORE")]
    check(f"{name[9:28]}: never stops a drive that went fine ({why})",
          not auto, f"{auto}")

print("\n== 8. the NODE: stop under the policy, warn under a human ==")
import control_node_v3 as CN                           # noqa: E402
from tank_api import MODE_AUTO, MODE_ESTOP, MODE_MANUAL  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Src:
    pose = (0.0, 0.0, 0.0)
    t_odom = 0.0
    t_cloud = None

    def poll(self):
        pass

    def take_cloud(self):
        return None

    def shutdown(self):
        pass


class Act:
    vel_source_live = "encoder"

    def __init__(self):
        self.cmd = (0.0, 0.0)

    def set_wheel_speeds(self, wl, wr):
        self.cmd = (wl, wr)

    def wheel_speeds(self):
        return (0.0, 0.0)            # the tracks are STOPPED

    def stop(self):
        return True


class Log:
    def __init__(self):
        self.events, self.steps = [], []

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def step(self, **kw):
        self.steps.append(kw)

    def close(self):
        pass


def slide_through(ctl, clock, src, seconds):
    """The node's own _watch_slip, the pose sliding 0.35 m/s, tracks still."""
    actions = []
    t0 = clock.t
    k = 0
    while clock.t - t0 < seconds:
        clock.t += 0.02
        k += 1
        new = k % 5 == 0              # a pose every 100 ms
        if new:
            src.t_odom = clock.t
            src.pose = (0.35 * (clock.t - t0), 0.0, 0.0)
        a = ctl._watch_slip(new, src.pose[0], src.pose[1], 0.0)
        if a:
            actions.append(a)
    return actions


clock, src, log = Clock(), Src(), Log()
ctl = CN.TankController(src, Act(), None, clock=clock, logger=log,
                        vel_from_wheels=True)
ctl.arbiter.set_mode(MODE_AUTO)
acts = slide_through(ctl, clock, src, 6.0)
check("in AUTO it STOPS", acts == ["stop"], f"{acts}")
check("the divergence latch is set and the arbiter is in ESTOP",
      ctl.safety.diverged and ctl.arbiter.mode == MODE_ESTOP,
      f"diverged {ctl.safety.diverged}, mode {ctl.arbiter.mode}")
st = ctl.safety.filter(5.0, 5.0, [3.0] * 63)
check("the wheels are held at zero, with the reason on the console",
      st.wl == 0.0 and st.wr == 0.0 and "tracks rolled" in " ".join(st.reasons),
      f"{st.state}: {st.reasons}")
ev = [kw for k, kw in log.events if k == "pose_slip"]
check("a pose_slip event is logged with action stop",
      len(ev) == 1 and ev[0]["action"] == "stop", f"{ev}")
ctl._handle({"cmd": "estop", "on": False})
check("clearing the estop clears the latch and restarts the count",
      not ctl.safety.diverged and ctl.slip.accumulated_m == 0.0)

clock, src, log = Clock(), Src(), Log()
ctl = CN.TankController(src, Act(), None, clock=clock, logger=log,
                        vel_from_wheels=True)
ctl.arbiter.set_mode(MODE_MANUAL)
acts = slide_through(ctl, clock, src, 6.0)
check("in MANUAL it only WARNS", acts == ["warn"], f"{acts}")
check("and latches nothing", not ctl.safety.diverged
      and ctl.arbiter.mode == MODE_MANUAL, f"mode {ctl.arbiter.mode}")


class NoEnc(Act):
    vel_source_live = "model"


clock, src, log = Clock(), Src(), Log()
ctl = CN.TankController(src, NoEnc(), None, clock=clock, logger=log,
                        vel_from_wheels=True)
ctl.arbiter.set_mode(MODE_AUTO)
check("with the encoders failed over to the model it judges nothing",
      slide_through(ctl, clock, src, 6.0) == [] and not ctl.safety.diverged)

print("\n== 9. the real loop stops painting while the pose is not trusted ==")


class CloudSrc:
    """A pose and a small cloud on every poll, on the real clock."""

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.t_odom = self.t_cloud = time.monotonic()
        self.cloud = np.stack([np.full(200, 1.0), np.linspace(-1, 1, 200),
                               np.full(200, 0.2)], 1).astype(np.float32)

    def poll(self):
        self.t_odom = self.t_cloud = time.monotonic()

    def take_cloud(self):
        return self.cloud

    def shutdown(self):
        pass


src = CloudSrc()
ctl = CN.TankController(src, Act(), None, logger=Log(), vel_from_wheels=True)
th = threading.Thread(target=ctl.run, daemon=True)
th.start()
try:
    time.sleep(0.6)
    r0 = ctl._obs_rev
    check("painting while the pose is trusted", r0 > 0, f"rev {r0}")
    ctl.safety.latch_diverged("test")
    time.sleep(0.1)
    r1 = ctl._obs_rev
    time.sleep(0.6)
    r2 = ctl._obs_rev
    check("NOTHING is painted while latched", r2 == r1, f"{r1} -> {r2}")
    ctl.safety.clear_diverged()
    time.sleep(0.6)
    check("and painting resumes once it is cleared", ctl._obs_rev > r2,
          f"{r2} -> {ctl._obs_rev}")
finally:
    ctl._stop.set()
    th.join(5.0)

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
