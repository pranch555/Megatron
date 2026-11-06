"""tests/test_person_lock.py - the LOCK sign, the lock, and the camera that follows.

    cd /mnt/ssd/Megatron
    python3 tests/test_person_lock.py

Groups 1 to 4 are WHO: the sign, the gate while locked, the lock's states
and the aim point. Groups 5 to 10 are WHERE: the ray
geometry against a brute-force camera, the histories, the yaw feed, the
tracker, a closed loop with the AMR pivoting under a locked camera, and the
whole vision node. Every rule is checked from both
sides (CLAUDE.md 16.12): a lock that never re-finds anybody passes a
"strangers cannot take it" test.

Nothing here touches a camera, a gimbal or a network beyond 127.0.0.1.
"""

from __future__ import annotations

import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import face_id as FI                                         # noqa: E402
import gesture_detector as GD                                # noqa: E402
import gesture_vocab as GV                                   # noqa: E402
import gimbal_tracker as GT                                  # noqa: E402
import person_lock as PL                                     # noqa: E402
import vision_node as VN                                     # noqa: E402
from test_gesture_vocab import (FRAME_HW, FX, P_FOLLOW_L, P_POINT_L,  # noqa: E402
                                P_REST, P_SCAN, P_STOP, skeleton)

FAILED: list = []
ZERO = 4.63          # the mount's measured tilt zero, as gimbal.TILT_ZERO_DEG


def check(name, cond, detail=""):
    print(f"    {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def group(title):
    print(f"\n{title}")


def near(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def cls(**kw):
    return GV.classify(skeleton(**kw), fx=FX)


# A hand flat on the chest, the other arm hanging: the LOCK sign, both ways.
P_LOCK_L = dict(left=(-0.55, -0.45, 80.0), right=(0.15, -0.90, 175.0))
P_LOCK_R = dict(left=(0.15, -0.90, 175.0), right=(-0.55, -0.45, 80.0))


def track(tid, name="", t=0.0, box=(0.0, 0.0, 100.0, 300.0)):
    """A track whose face has been recognised as `name` at `t`, or no face."""
    k = FI.PersonTrack(tid, box, t)
    if name:
        for _ in range(FI.VOTE_NEED):
            k.vote.update(t, name)
    return k


def reading(cmd=GV.C_NONE, shoulder=60.0):
    return GV.GestureReading(command=cmd, reason="" if cmd != GV.C_NONE
                             else GV.R_NO_RULE, shoulder_px=shoulder)


# == 1 ======================================================================

group("1  the LOCK sign: a hand on the chest, and everything near it that is not")
r = cls(**P_LOCK_L)
check("left hand on the chest, right arm down, is LOCK", r.command == GV.C_LOCK,
      f"{r.command} {r.detail}")
r = cls(**P_LOCK_R)
check("and the mirror image", r.command == GV.C_LOCK, f"{r.command}")
check("the reading names the acting arm", r.side == "right", r.side)
for name, kw in (("STOP", P_STOP), ("FOLLOW", P_FOLLOW_L), ("SCAN", P_SCAN),
                 ("POINT", P_POINT_L)):
    got = cls(**kw).command
    check(f"{name} still reads as itself", got != GV.C_LOCK and got != GV.C_NONE,
          got)
check("resting is still NONE", cls(**P_REST).command == GV.C_NONE)
near_misses = {
    "folded arms (both wrists inboard)":
        dict(left=(-0.55, -0.45, 80.0), right=(-0.55, -0.45, 80.0)),
    "hand on its own side of the chest (0.25 in)":
        dict(left=(-0.25, -0.45, 80.0), right=(0.15, -0.90, 175.0)),
    "hand on the belly (1.2 below the shoulder)":
        dict(left=(-0.55, -1.20, 80.0), right=(0.15, -0.90, 175.0)),
    "other arm held out":
        dict(left=(-0.55, -0.45, 80.0), right=(0.95, -0.55, 172.0)),
    "other arm level, not down":
        dict(left=(-0.55, -0.45, 80.0), right=(0.15, 0.00, 175.0)),
    "straight arm across the body":
        dict(left=(-0.55, -0.45, 175.0), right=(0.15, -0.90, 175.0)),
    "hand raised high across the face":
        dict(left=(-0.55, 0.60, 80.0), right=(0.15, -0.90, 175.0)),
}
for name, kw in near_misses.items():
    got = cls(**kw)
    check(f"NOT LOCK: {name}", got.command != GV.C_LOCK, got.command)

# The three LOCK gates on both sides of their boundaries.
eps = 1e-3
base_r = (0.15, -0.90, 175.0)
check("a wrist just inside the inboard gate is accepted",
      cls(left=(-GV.LOCK_INBOARD_FRAC - eps, -0.45, 80.0), right=base_r).command
      == GV.C_LOCK)
check("just outside it is refused",
      cls(left=(-GV.LOCK_INBOARD_FRAC + eps, -0.45, 80.0), right=base_r).command
      != GV.C_LOCK)
check("a wrist just above the drop gate is accepted",
      cls(left=(-0.55, -GV.LOCK_DROP_MAX_FRAC + eps, 80.0), right=base_r).command
      == GV.C_LOCK)
check("just below it is refused",
      cls(left=(-0.55, -GV.LOCK_DROP_MAX_FRAC - eps, 80.0), right=base_r).command
      != GV.C_LOCK)
check("an elbow just inside the bend gate is accepted",
      cls(left=(-0.55, -0.45, GV.LOCK_MAX_ELBOW_DEG - 0.05), right=base_r).command
      == GV.C_LOCK)
check("just straighter is refused",
      cls(left=(-0.55, -0.45, GV.LOCK_MAX_ELBOW_DEG + 0.05), right=base_r).command
      != GV.C_LOCK)
conf = np.ones(GD.N_KEYPOINTS)
conf[GD.KP_L_ELBOW] = 0.0
r = GV.classify(skeleton(conf=conf, **P_LOCK_L), fx=FX)
check("no elbow: LOCK is skipped by name, not guessed",
      r.command == GV.C_NONE and "LOCK needs the left elbow" in r.detail, r.detail)

# == 2 ======================================================================

group("2  the gate while locked: only the locked person, STOP from anyone")
gate = FI.CommandGate()
me, other, stranger = track(1, "Pranav"), track(2, "Other"), track(3)
people = [(me, reading(GV.C_NONE, 50.0)), (other, reading(GV.C_FOLLOW, 90.0))]
g = gate.choose(people, 0.0)
check("UNLOCKED, the nearest enrolled person's FOLLOW counts",
      g.reading.command == GV.C_FOLLOW and g.who == "Other")
g = gate.choose(people, 0.0, locked_track=1, locked_name="Pranav")
check("LOCKED on Pranav, Other's FOLLOW does not",
      g.reading.command == GV.C_NONE and g.track == 1, g.reading.reason)
people = [(me, reading(GV.C_FOLLOW, 50.0)), (other, reading(GV.C_NONE, 90.0))]
g = gate.choose(people, 0.0, locked_track=1, locked_name="Pranav")
check("and Pranav's own FOLLOW does, though Other is nearer",
      g.reading.command == GV.C_FOLLOW and g.who == "Pranav")
people = [(me, reading(GV.C_FOLLOW, 50.0)), (stranger, reading(GV.C_STOP, 40.0))]
g = gate.choose(people, 0.0, locked_track=1, locked_name="Pranav")
check("a stranger's STOP still counts while locked", g.reading.command == GV.C_STOP)
people = [(other, reading(GV.C_FOLLOW, 90.0))]
g = gate.choose(people, 0.0, locked_track=1, locked_name="Pranav")
check("locked person out of view: everybody else is ignored, by name",
      g.reading.command == GV.C_NONE and g.reading.reason == FI.R_LOCKED_AWAY
      and "ignored" in g.reading.detail, g.reading.detail)
late = FI.IDENTITY_HOLD_S + 1.0
people = [(me, reading(GV.C_FOLLOW, 50.0))]
g = gate.choose(people, late, locked_track=1, locked_name="Pranav")
check("the locked body whose face has not been seen lately is not obeyed",
      g.reading.command == GV.C_NONE
      and g.reading.reason == FI.R_LOCK_UNCONFIRMED, g.reading.detail)
g = FI.CommandGate(require_identity=False).choose(
    [(stranger, reading(GV.C_FOLLOW))], 0.0, locked_track=3)
check("--anyone: the locked body is obeyed without a face",
      g.reading.command == GV.C_FOLLOW)

# == 3 ======================================================================

group("3  the lock: LOCKED, SEARCHING, re-found by face only, and given up")
pose = skeleton(**P_REST)
lk = PL.PersonLock()
ok, note = lk.lock(0.0, 5, "", "test")
check("no name, no lock", not ok and not lk.active, note)
ok, note = lk.lock(0.0, 5, "Pranav", "LOCK sign")
check("a named lock takes", ok and lk.state == PL.S_LOCKED, note)
ev = [e.kind for e in lk.drain()]
check("and says so once", ev == ["lock"], str(ev))
mine = track(5, "Pranav")
got = lk.update(0.2, [(mine, pose)])
check("its track in view: LOCKED and handed back", got is not None
      and got[0] is mine and lk.state == PL.S_LOCKED)
check("the aim point is remembered", lk.last_aim is not None)
got = lk.update(0.4, [])
check("out of view: SEARCHING", got is None and lk.state == PL.S_SEARCHING
      and [e.kind for e in lk.drain()] == ["searching"])
s1 = track(6)                                     # a new body, no face yet
check("a stranger where they stood is NOT taken as them",
      lk.update(0.6, [(s1, pose)]) is None and lk.state == PL.S_SEARCHING)
o1 = track(7, "Other")
check("another enrolled person is NOT taken as them",
      lk.update(0.8, [(o1, pose)]) is None and lk.state == PL.S_SEARCHING)
back = track(8, "Pranav", t=1.0)
got = lk.update(1.0, [(o1, pose), (back, pose)])
check("the same NAME on a new track IS re-found", got is not None
      and got[0] is back and lk.track == 8 and lk.state == PL.S_LOCKED)
check("and that is reported as a re-find",
      [e.kind for e in lk.drain()] == ["reacquired"] and lk.reacquires == 1)
# Identity expiring is a person looking away: the lock keeps the body.
got = lk.update(1.0 + FI.IDENTITY_HOLD_S + 1.0, [(back, pose)])
check("a face merely not seen lately keeps the lock on the body",
      got is not None and lk.state == PL.S_LOCKED)
# Identity revoked by strangers' faces: the body is somebody else now.
for _ in range(FI.VOTE_NEED):
    back.vote.update(10.0, "")
got = lk.update(10.0, [(back, pose)])
check("strangers' faces outvoting it make the lock let go of that body",
      got is None and lk.state == PL.S_SEARCHING and back.vote.revoked)
lk.drain()
ts = lk.t_seen
check("then, with nobody found, it holds until the give-up",
      lk.update(ts + PL.LOCK_GIVE_UP_S - 1.0, []) is None and lk.active)
lk.update(ts + PL.LOCK_GIVE_UP_S + 1.0, [])
check("and after LOCK_GIVE_UP_S it lets go, with a reason",
      not lk.active and [e.kind for e in lk.drain()] == ["unlock"])
check("releasing nothing says so", lk.release(99.0, "x") is False)

lk = PL.PersonLock(require_identity=False)
anon = track(1)
lk.lock(0.0, 1, "", "test")
lk.update(0.0, [(anon, skeleton(**P_REST))])
near_p = skeleton(cx=424.0 + 30.0, **P_REST)
far_p = skeleton(cx=424.0 + 300.0, **P_REST)
got = lk.update(0.4, [(track(2), far_p)])
check("--anyone: a body far from where they were is not taken",
      got is None and lk.state == PL.S_SEARCHING)
got = lk.update(0.6, [(track(3), near_p)])
check("--anyone: a body close to where they were is", got is not None
      and lk.track == 3)

# == 4 ======================================================================

group("4  where on a person to aim")
p = skeleton(**P_REST)
u, v, s = PL.aim_point(p)
sl, sr = p.point(GD.KP_L_SHOULDER), p.point(GD.KP_R_SHOULDER)
want = 0.5 * (sl + sr) + np.array([0.0, PL.AIM_DROP_FRAC * np.linalg.norm(sl - sr)])
check("the chest, a quarter shoulder width under the shoulder line",
      near(u, want[0]) and near(v, want[1]), f"({u:.1f}, {v:.1f})")
c = np.ones(GD.N_KEYPOINTS)
c[GD.KP_L_SHOULDER] = c[GD.KP_R_SHOULDER] = 0.0
p2 = skeleton(conf=c, **P_REST)
a2 = PL.aim_point(p2)
x0, y0, x1, y1 = p2.box
check("no shoulders: the top third of the box",
      a2 is not None and near(a2[1], y0 + (y1 - y0) / 3))
flat = GD.make_pose(np.zeros((GD.N_KEYPOINTS, 2)), np.zeros(GD.N_KEYPOINTS))
check("a degenerate person is not aimed at", PL.aim_point(flat) is None,
      str(flat.box))

# == 5 ======================================================================

group("5  the ray: pixel to gimbal angles, against a brute-force camera")
LENS = GT.Lens(fx=640.0, fy=640.0, cx=640.0, cy=360.0)


def basis(pan_deg, tilt_total_deg):
    """Camera forward, right, down in the chassis frame (x fwd, y left, z up),
    built by rotating, not by the formula under test."""
    p, t = math.radians(pan_deg), math.radians(tilt_total_deg)
    rz = np.array([[math.cos(p), -math.sin(p), 0.0],
                   [math.sin(p), math.cos(p), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[math.cos(t), 0.0, math.sin(t)],      # pitch nose DOWN by t
                   [0.0, 1.0, 0.0],
                   [-math.sin(t), 0.0, math.cos(t)]])
    R = rz @ ry
    return R @ np.array([1.0, 0, 0]), R @ np.array([0, -1.0, 0]), \
        R @ np.array([0, 0, -1.0])


def project(P, pan, tilt, zero=ZERO, lens=LENS):
    fwd, right, down = basis(pan, tilt + zero)
    z = float(P @ fwd)
    if z <= 1e-6:
        return None
    return (lens.cx + lens.fx * float(P @ right) / z,
            lens.cy + lens.fy * float(P @ down) / z)


def angle_between(a, b):
    """atan2 of the cross and dot products: acos loses precision near zero,
    which is the only place this is ever asked about."""
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))),
                                   float(np.dot(a, b))))


f0, _, _ = basis(0.0, 30.0)
check("the reference camera tilted 30 deg DOWN looks down",
      f0[2] < 0 and near(math.degrees(math.asin(-f0[2])), 30.0, 1e-9))
u, v = GT.pixel_to_gimbal(LENS.cx, LENS.cy, LENS, 12.0, 7.0)
check("the principal point changes nothing", near(u, 12.0) and near(v, 7.0))
pl, _ = GT.pixel_to_gimbal(LENS.cx - 100, LENS.cy, LENS, 0.0, 0.0)
pr, _ = GT.pixel_to_gimbal(LENS.cx + 100, LENS.cy, LENS, 0.0, 0.0)
check("a person LEFT of centre pans LEFT (+), right pans right (-)",
      pl > 0.0 > pr, f"{pl:+.2f} / {pr:+.2f}")
_, td = GT.pixel_to_gimbal(LENS.cx, LENS.cy + 100, LENS, 0.0, 0.0)
_, tu = GT.pixel_to_gimbal(LENS.cx, LENS.cy - 100, LENS, 0.0, 0.0)
check("BELOW centre tilts DOWN (+), above tilts up", td > 0.0 > tu,
      f"{td:+.2f} / {tu:+.2f}")
worst, n = 0.0, 0
rng = np.random.default_rng(7)
for _ in range(400):
    pan, tilt = rng.uniform(-150, 150), rng.uniform(-60, 28)
    fwd, _, _ = basis(pan, tilt + ZERO)
    d = fwd + rng.normal(scale=0.35, size=3)
    pix = project(d, pan, tilt)
    if pix is None or not (0 <= pix[0] < 1280 and 0 <= pix[1] < 720):
        continue
    p2_, t2_ = GT.pixel_to_gimbal(pix[0], pix[1], LENS, pan, tilt, ZERO)
    fwd2, _, _ = basis(p2_, t2_ + ZERO)
    worst = max(worst, angle_between(fwd2, d))
    n += 1
check(f"{n} random targets: the new axis points AT the target",
      n > 200 and worst < 1e-6, f"worst {worst:.2e} deg")
# Why the ray is written out: the small-angle form is wrong at tilt.
fwd, right, down = basis(0.0, 30.0)
d = fwd - 0.6 * right + 0.3 * down
pix = project(d, 0.0, 30.0 - ZERO)
small = math.degrees(math.atan2(LENS.cx - pix[0], LENS.fx))
exact, _ = GT.pixel_to_gimbal(pix[0], pix[1], LENS, 0.0, 30.0 - ZERO, ZERO)
true_az = math.degrees(math.atan2(d[1], d[0]))
check("at 30 deg of tilt the exact pan is the target's azimuth",
      near(exact, true_az, 1e-9), f"{exact:.2f} vs {true_az:.2f}")
check("and the small-angle pan would be more than 10% short",
      abs(small - exact) / abs(exact) > 0.10, f"small {small:.1f}, exact {exact:.1f}")

# == 6 ======================================================================

group("6  histories: interpolate inside, hold briefly past the end, never guess")
h = GT.History()
for t, a in ((0.0, 0.0), (0.1, 10.0), (0.2, 20.0), (0.6, 60.0)):
    h.push(t, a, -a)
got = h.at(0.15, 0.3)
check("interpolated between samples", got is not None and near(got[0], 15.0, 1e-9)
      and near(got[1], -15.0, 1e-9), str(got))
check("refused across a gap wider than allowed", h.at(0.4, 0.3) is None)
check("held just past the newest", h.at(0.65, 0.3, hold_s=0.1) == (60.0, -60.0))
check("refused further past it", h.at(0.8, 0.3, hold_s=0.1) is None)
check("refused before the oldest", h.at(-0.1, 0.3) is None)
h.push(0.5, 999.0, 999.0)
check("a sample from a clock that stepped back is dropped", h.last()[1] == 60.0)

# == 7 ======================================================================

group("7  the AMR's yaw: unwrapped, interpolated, predicted, and held when stale")
yf = GT.YawFeed(stream_lag_s=0.1)
yf.push(1.0, math.radians(170.0), 0.0)
yf.push(1.1, math.radians(-170.0), 0.0)
check("170 to -170 deg is +20, not -340", near(yf.yaw_at(1.0), 190.0, 1e-9),
      f"{yf.yaw_at(1.0):.1f}")
check("stamped arrival minus the stream lag", near(yf.yaw_at(0.95), 180.0, 1e-9))
yf = GT.YawFeed(stream_lag_s=0.1)
yf.push(1.0, 0.0, math.radians(90.0))           # 90 deg/s
check("predicted ahead with the AMR's own rate",
      near(yf.yaw_ahead(1.0, 0.1), 18.0, 1e-9), f"{yf.yaw_ahead(1.0, 0.1):.2f}")
check("and the prediction is capped",
      near(yf.yaw_ahead(1.0, 5.0), GT.YAW_FF_MAX_DEG))
check("a stale stream holds rather than keeps turning",
      yf.yaw_ahead(1.0 + GT.YAW_FRESH_S + 0.2, 0.27) == 0.0)
yf._on_state({"pose": {"x": 0, "y": 0, "yaw": 0.5}, "vel": {"w": 0.0}})
check("a console snapshot is read as radians", yf.frames == 2)

# == 8 ======================================================================

group("8  the tracker: home, aim, cancel the AMR's turn, hold still, slew, signal")
tr = GT.GimbalTracker()
check("unlocked it looks home", tr.command(0.0) == (GT.HOME_PAN_DEG,
                                                   GT.HOME_TILT_DOWN_DEG))
tr.set_mode(GT.M_TRACK, 0.0)
tr.observe(0.0, 30.0, -5.0, yaw_deg=0.0, frame=GT.F_ODOM)
p, q = tr.target(0.0, 0.0)
check("one sighting, and it points there", near(p, 30.0) and near(q, -5.0))
p, _ = tr.target(0.05, 20.0)
check("the AMR turns 20 deg left: pan goes 20 deg right, with no new frame",
      near(p, 10.0), f"pan {p:.2f}")
p, _ = tr.target(0.10, -15.0)
check("and back past zero the other way", near(p, 45.0), f"pan {p:.2f}")
# dead band
tr = GT.GimbalTracker()
tr.set_mode(GT.M_TRACK, 0.0)
for i, jit in enumerate((0.0, 0.4, -0.3, 0.2)):
    tr.observe(0.2 * i, 20.0 + jit, 0.0, frame=GT.F_TANK)
b0 = tr.describe()["bearing"]
check("settles", tr.settled)
for i, jit in enumerate((1.0, -1.2, 0.8, -0.9, 1.5)):
    tr.observe(1.0 + 0.2 * i, 20.0 + jit, 0.0, frame=GT.F_TANK)
check("then jitter under SETTLE_OUT_DEG moves nothing",
      tr.describe()["bearing"] == b0 and tr.held >= 5, f"held {tr.held}")
tr.observe(3.0, 30.0, 0.0, frame=GT.F_TANK)
check("and a real 10 deg move does", tr.describe()["bearing"] > b0 + 5.0)
# slew
tr = GT.GimbalTracker()
tr.set_mode(GT.M_TRACK, 0.0)
tr.observe(0.0, 0.0, 0.0)
tr.command(0.0)
tr.observe(0.05, 120.0, 0.0)
p, _ = tr.command(0.05)
check("a 120 deg jump is slewed, not stepped",
      0.0 < p <= GT.SLEW_PAN_DPS * 0.05 + 1e-9, f"{p:.1f} in 50 ms")
# clamp
tr = GT.GimbalTracker(pan_limits=(-90.0, 90.0))
tr.set_mode(GT.M_TRACK, 0.0)
tr.observe(0.0, 150.0, 80.0)
check("a target past the stops is clamped", tr.command(0.0) == (90.0, 30.0))
# nod and shake
tr = GT.GimbalTracker()
base = tr.command(0.0)
tr.nod(0.0)
seq = [tr.command(0.01 + GT.SIGNAL_STEP_S * i)[1] - base[1] for i in range(5)]
check("a nod dips the tilt and comes back",
      near(seq[0], GT.SIGNAL_DEG) and near(seq[1], 0.0)
      and near(seq[2], GT.SIGNAL_DEG) and near(seq[4], 0.0), str(seq))
tr.shake(2.0)
pans = [tr.command(2.01 + GT.SIGNAL_STEP_S * i)[0] - base[0] for i in range(5)]
check("a shake swings the pan both ways and comes back",
      pans[0] > 0 > pans[1] and near(pans[4], 0.0), str(pans))
# search
tr = GT.GimbalTracker()
tr.set_mode(GT.M_TRACK, 0.0)
tr.observe(0.0, 10.0, 0.0)
tr.set_mode(GT.M_SEARCH, 1.0)
held = tr.target(1.0 + GT.SEARCH_AFTER_S - 0.1, None)[0]
sweep = [tr.target(1.0 + GT.SEARCH_AFTER_S + 0.5 * i, None)[0] for i in range(13)]
check("searching holds where they were first", near(held, 10.0))
check("then sweeps either side, no wider than the amplitude",
      max(sweep) > 10.0 + 10 and min(sweep) < 10.0 - 10
      and max(abs(s_ - 10.0) for s_ in sweep) <= GT.SEARCH_AMPL_DEG + 1e-9)
# frames
tr = GT.GimbalTracker()
tr.set_mode(GT.M_TRACK, 0.0)
tr.observe(0.0, 10.0, 0.0, frame=GT.F_TANK)
tr.observe(0.2, 10.0, 0.0, yaw_deg=50.0, frame=GT.F_ODOM)
check("a chassis estimate and a room sighting are never mixed",
      tr.describe()["frame"] == GT.F_ODOM and tr.describe()["bearing"] == 60.0)
c1 = tr.command(0.2, 50.0)
c2 = tr.command(0.25, None)
check("room frame with the AMR's heading lost: hold the last command",
      c1 == c2, f"{c1} then {c2}")

# == 9 =====================================================================

group("9  closed loop: the AMR pivots 86 deg under a locked camera")


class SimGimbal:
    """A servo with the MEASURED lag and rates: a command acts LAG_S after it
    is sent, then the angle slews toward it. `read` is where it really is."""

    def __init__(self, clock, lag=0.17, pan_dps=280.0, tilt_dps=164.0):
        self.clock, self.lag = clock, lag
        self.rate = (pan_dps, tilt_dps)
        self.pan, self.tilt = 0.0, 0.0
        self.target = (0.0, 0.0)
        self.q = deque()
        self.t = clock()

    def _advance(self, t):
        while self.t < t - 1e-12:
            step = min(0.005, t - self.t)
            self.t += step
            while self.q and self.q[0][0] <= self.t:
                self.target = self.q.popleft()[1]
            self.pan = GT._toward(self.pan, self.target[0], self.rate[0] * step)
            self.tilt = GT._toward(self.tilt, self.target[1], self.rate[1] * step)

    def read(self):
        self._advance(self.clock())
        return self.pan, self.tilt, int(self.clock() * 1e9)

    def set_target(self, p, q, confirm=True):
        self.q.append((self.clock() + self.lag, (float(p), float(q))))
        return True

    def park(self, confirm=True):
        return True

    def close(self):
        pass


def pivot_run(use_yaw: bool):
    """Person fixed in the room 40 deg left and 15 deg up. The AMR sits for
    2 s, pivots left at 1.5 rad/s for 1 s, sits again. Frames at 5 Hz reach
    the tracker 0.2 s after capture. Returns the worst and RMS pointing error
    from the moment the pivot starts, and how many frames saw the person."""
    now = [0.0]

    def clock():
        return now[0]

    def yaw_true(t):
        return math.degrees(1.5 * min(max(t - 2.0, 0.0), 1.0))

    B, E = 40.0, 15.0
    gim = SimGimbal(clock)
    feed = GT.YawFeed(stream_lag_s=0.1, clock=clock) if use_yaw else None
    w = GT.TrackerWorker(gim, yaw=feed, lens=LENS, clock=clock,
                         lead_s=GT.FF_LEAD_S,
                         tilt_zero_deg=ZERO, tracker=GT.GimbalTracker())
    w.locked(0.0)
    pending = deque()
    errs, seen = [], 0
    for i in range(int(5.0 / 0.05)):
        t = round(i * 0.05, 6)
        now[0] = t
        if feed is not None and i % 2 == 0 and t >= 0.1:
            tt = t - 0.1
            feed.push(t, math.radians(yaw_true(tt)),
                      1.5 if 2.0 <= tt <= 3.0 else 0.0)
        if i % 4 == 0:                           # a frame is captured now
            pan_c, tilt_c, _ = gim.read()
            a = math.radians(B - yaw_true(t))
            P = np.array([math.cos(math.radians(E)) * math.cos(a),
                          math.cos(math.radians(E)) * math.sin(a),
                          math.sin(math.radians(E))])
            pix = project(P, pan_c, tilt_c)
            if pix is not None and 0 <= pix[0] < 1280 and 0 <= pix[1] < 720:
                pending.append((t + 0.2, t + GT.CAPTURE_LAG_S, pix))
                seen += 1
        while pending and pending[0][0] <= t + 1e-9:
            _, t_read, pix = pending.popleft()
            w.see(t_read, pix[0], pix[1], (720, 1280, 3))
        w.tick(t)
        if t >= 2.0:
            pan_a, _, _ = gim.read()
            errs.append(abs(GT.wrap180(B - yaw_true(t) - pan_a)))
    if os.environ.get("TRACE_PIVOT"):
        print("      t  " + " ".join(f"{2.0 + 0.05 * i:4.2f}" for i in
                                     range(0, len(errs), 2)))
        print("    err  " + " ".join(f"{e:4.1f}" for e in errs[::2]))
    # Mid-pivot, after the start transient and before the stop: 2.5 to 2.95 s.
    mid = max(errs[10:20])
    return (max(errs), math.sqrt(sum(e * e for e in errs) / len(errs)), seen,
            mid)


# MEASURED HERE, 2026-11-06, and why the bars are where they are. A STEP in
# turn rate (0 to 1.5 rad/s and back, instantly) is the worst case: the camera
# cannot know the AMR started or stopped turning until the console says so,
# 0.1 s of stream lag plus up to 0.1 s between snapshots plus the servo's
# 0.17 s. That is about 0.3 s at 86 deg/s, and the transients measured 17 deg
# at the start and 27 at the stop. The real AMR cannot step its turn rate (the
# command EMA and the coast smooth it), so this is a bound, not a forecast.
with_max, with_rms, with_seen, with_mid = pivot_run(True)
wo_max, wo_rms, wo_seen, wo_mid = pivot_run(False)
print(f"    ..   pointing error from the pivot on: with yaw feed max "
      f"{with_max:.1f} rms {with_rms:.1f} mid-pivot {with_mid:.1f} deg; frames "
      f"only max {wo_max:.1f} rms {wo_rms:.1f} mid-pivot {wo_mid:.1f} deg")
check("with the yaw fed forward the person never leaves the shot",
      with_max < 30.0 and with_seen == 25,
      f"max {with_max:.1f} deg against a 44.5 deg half field of view")
check("and through the steady turn the camera holds inside the dead band",
      with_mid < GT.SETTLE_OUT_DEG, f"{with_mid:.1f} deg")
check("the yaw feed is what buys it: frames alone lag the turn badly",
      with_rms < 0.5 * wo_rms and wo_mid > 4 * GT.SETTLE_OUT_DEG,
      f"rms {with_rms:.1f} vs {wo_rms:.1f}, mid-pivot {wo_mid:.1f}")

# == 10 =====================================================================

group("10 the vision node: sign to lock, aim every frame, sign to let go")
FRAME = np.zeros((FRAME_HW[0], FRAME_HW[1], 3), np.uint8)
DT = 1.0 / GV.PIPELINE_HZ


def towards(vv, c, seed):
    rr = np.random.default_rng(seed).normal(size=FI.EMBED_DIM)
    rr = rr - (rr @ vv) * vv
    rr = rr / np.linalg.norm(rr)
    return c * vv + math.sqrt(1 - c * c) * rr


ME = FI.unit(np.random.default_rng(1).normal(size=FI.EMBED_DIM))


class RecAimer:
    def __init__(self):
        self.calls = []

    def see(self, t, u_, v_, shape):
        self.calls.append(("see", round(t, 2), u_, v_))

    def locked(self, t):
        self.calls.append(("locked", round(t, 2)))

    def released(self, t):
        self.calls.append(("released", round(t, 2)))

    def searching(self, t):
        self.calls.append(("searching", round(t, 2)))

    def reacquired(self, t):
        self.calls.append(("reacquired", round(t, 2)))

    def status(self):
        return {"mode": "fake"}


def gallery_me():
    g_ = FI.Gallery()
    for i in range(3):
        g_.add("Pranav", towards(ME, 0.95, 10 + i))
    return g_


FACE = FI.Face(box=(10.0, 10.0, 60.0, 60.0), score=0.9)


def make_node(script, embedding=None):
    events = []
    aimer = RecAimer()
    emb = towards(ME, 0.9, 99) if embedding is None else embedding
    node = VN.VisionNode(GD.FakePoseDetector(script),
                         FI.FakeFaceEngine([[(FACE, emb)]]),
                         gallery_me(), VN.ConsoleLink(log=events.append),
                         face_every=1, aimer=aimer, log=events.append)
    return node, aimer, events


rest, lock_p = skeleton(**P_REST), skeleton(**P_LOCK_L)
script = ([[rest]] * 5 + [[lock_p]] * 6 + [[rest]] * 5 + [[lock_p]] * 6
          + [[rest]] * 3)
node, aimer, events = make_node(script)
res = [node.step(FRAME, i * DT) for i in range(len(script))]
kinds = [c[0] for c in aimer.calls]
check("the LOCK sign held locks on, and the camera is told once",
      kinds.count("locked") == 1, str([c for c in aimer.calls if c[0] != "see"]))
check("the log names who", any(e.get("kind") == "lock" and e.get("name") == "Pranav"
                               for e in events))
first_lock = kinds.index("locked") if "locked" in kinds else len(kinds)
sees = [c for c in aimer.calls[first_lock:] if c[0] == "see"]
want = PL.aim_point(rest)
check("every locked frame hands the camera the chest pixel", len(sees) >= 5
      and any(near(c[2], want[0]) and near(c[3], want[1]) for c in sees),
      f"{len(sees)} frames")
check("the same sign again lets go, and the camera is told",
      kinds.count("released") == 1 and kinds.index("released") > first_lock)
check("after letting go nothing is aimed",
      kinds[-1] != "see" and res[-1].aim is None
      and res[-1].lock.get("state") == PL.S_UNLOCKED)
check("no LOCK ever reached the AMR", not any(e.get("kind") in ("sent", "dry_run")
                                             for e in events))

# A stranger making the sign gets no lock: the gate never lets it through.
stranger = FI.unit(np.random.default_rng(5).normal(size=FI.EMBED_DIM))
n2, aim2, ev2 = make_node(([[rest]] * 5 + [[lock_p]] * 8), embedding=stranger)
for i in range(13):
    n2.step(FRAME, i * DT)
check("a stranger making the LOCK sign locks on nobody",
      not n2.lock.active and not any(c[0] == "locked" for c in aim2.calls))

print()
if FAILED:
    print(f"FAILED {len(FAILED)}: " + "; ".join(FAILED))
    sys.exit(1)
print("ALL CHECKS PASSED")
