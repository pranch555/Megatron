"""tests/test_face_enroll.py - the phone-style enrolment, without a camera.

    python tests/test_face_enroll.py

Faces are made by projecting a 3D five-point face (eyes, nose tip, mouth
corners) through a camera at a known yaw and pitch, which gives exactly the
15 numbers YuNet reports. So "turn your head left" is a number, and the guide
can be driven round the whole ring in milliseconds.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import face_enroll as FE                                     # noqa: E402

FAILED: list = []


def check(name, cond, detail=""):
    print(f"    {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def group(title):
    print(f"\n{title}")


# A head, in mm: x to the image's right, y down, z toward the camera. The
# person's right eye is on the image's left. Nose 30 mm proud of the eyes.
HEAD = np.array([[-31.5, 0.0, 0.0], [31.5, 0.0, 0.0], [0.0, 32.0, 30.0],
                 [-25.0, 70.0, 5.0], [25.0, 70.0, 5.0]])


def raw_face(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, scale=2.0,
             at=(640.0, 360.0)):
    """YuNet's 15 numbers for HEAD turned by `yaw` (+ = nose to the image's
    right, the person turning to THEIR left) and `pitch` (+ = looking down)."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0],
                   [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)],
                   [0, -math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0],
                   [0, 0, 1]])
    pts = (rz @ rx @ ry @ HEAD.T).T
    xy = pts[:, :2] * scale + np.asarray(at)
    w = 140.0 * scale
    box = [at[0] - w / 2, at[1] - w / 2, w, w]
    return np.array(box + list(xy.ravel()) + [0.95], np.float32)


# == 1 ======================================================================

group("1  reading the head's direction from five landmarks")
r0 = FE.head_reading(raw_face())
check("straight on reads straight", abs(r0.yaw_deg) < 1e-6 and r0.ok)
worst = 0.0
for yaw in (-40, -25, -12, 12, 25, 40):
    r = FE.head_reading(raw_face(yaw))
    worst = max(worst, abs(r.yaw_deg - yaw))
check("yaw is read with its sign and its size, to 40 deg", worst < 1.0,
      f"worst {worst:.2f} deg")
vs = [FE.head_reading(raw_face(0, p)).v for p in (-30, -15, 0, 15, 30)]
check("nodding down moves the nose toward the mouth, monotonically",
      all(b > a for a, b in zip(vs, vs[1:])), str([round(v, 3) for v in vs]))
r_roll = FE.head_reading(raw_face(25, 0, roll_deg=20))
check("a tilted head (roll) does not read as a turn",
      abs(r_roll.yaw_deg - 25) < 1.5, f"{r_roll.yaw_deg:.1f}")
swapped = raw_face(25).copy()
swapped[4:6], swapped[6:8] = raw_face(25)[6:8], raw_face(25)[4:6]
check("the answer does not depend on which eye YuNet calls right",
      abs(FE.head_reading(swapped).yaw_deg - FE.head_reading(raw_face(25)).yaw_deg)
      < 1e-9)
check("nonsense landmarks are refused, not read",
      not FE.head_reading(np.full(15, np.nan)).ok
      and not FE.head_reading(np.zeros(15)).ok)

# == 2 ======================================================================

group("2  sharpness: a blurred face reads lower, at any size")
rng = np.random.default_rng(1)
sharp_img = rng.integers(0, 255, (120, 120)).astype(float)
k = np.ones(7) / 7.0
blur = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), 0, sharp_img)
blur = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), 1, blur)
check("blur lowers it a lot", FE.sharpness(blur) < 0.2 * FE.sharpness(sharp_img))
big = np.kron(sharp_img, np.ones((2, 2)))
check("the same face twice as big is judged on the same scale",
      0.3 < FE.sharpness(big) / FE.sharpness(sharp_img) < 3.0)

# == 3 ======================================================================

group("3  a head rolled slowly round fills every segment, one at a time")
SHARP = 100.0
PX = 160.0


def drive(path, dt=0.1, sharp=SHARP, px=PX, guide=None, embed=None, t0=0.0):
    """Feed a guide one (yaw, pitch) per frame. Returns the guide and the
    takes in order as (t, slot)."""
    g = guide or FE.EnrollGuide()
    takes = []
    e_base = np.ones(128) / math.sqrt(128.0)
    for i, (yw, pt) in enumerate(path):
        t = t0 + i * dt
        st = g.look(t, px, raw_face(yw, pt), sharp)
        if st.take:
            e = embed(i) if embed else e_base
            if g.commit(t, st, e, sharp):
                takes.append((t, st.slot))
    return g, takes


def lap(frames, radius=25.0, per_lap=200):
    return [(radius * math.cos(2 * math.pi * i / per_lap),
             radius * math.sin(2 * math.pi * i / per_lap)) for i in range(frames)]


still = [(0.0, 0.0)] * 40
circle = lap(400)                              # 40 s at 10 Hz, two laps
g, takes = drive(still + circle)
slots = [s for _, s in takes]
check("it finishes", g.done, str(g.progress()))
check("three straight-on views first", slots[:3] == ["center"] * 3, str(slots[:4]))
ring = [s for s in slots if s != "center"]
check("then every one of the twelve sides, each exactly ONCE",
      sorted(ring) == list(range(FE.N_RING)), str(ring))
gaps = [b[0] - a[0] for a, b in zip(takes, takes[1:])]
check("never two takes closer than CAPTURE_GAP_S",
      min(gaps) >= FE.CAPTURE_GAP_S - 1e-9, f"min {min(gaps):.2f} s")
check("fifteen views in all", len(g.embeddings) == 15)

g, takes = drive(still + [(0.0, 0.0)] * 300)
check("holding still never fills the ring", g.ring_count == 0
      and g.centers == FE.CENTER_SAMPLES)
g, takes = drive(still + [(25.0, 0.0)] * 300)
check("holding one side fills that ONE segment and no other",
      g.ring_count == 1, str(g.filled))
g, _ = drive(still + [(60.0, 0.0)] * 50 + [(8.0, 0.0)] * 50)
check("too far (60 deg) and too little (8 deg) fill nothing",
      g.ring_count == 0, g.note)

# == 4 ======================================================================

group("4  the pace and the refusals")
g = FE.EnrollGuide()
drive(still, guide=g)
st = g.look(10.0, PX, raw_face(25, 0), SHARP)
st2 = g.look(10.0 + FE.HOLD_S / 2, PX, raw_face(25, 0), SHARP)
check("a new side is not taken the instant the head reaches it",
      not st.take and not st2.take)
st3 = g.look(10.0 + FE.HOLD_S + 0.01, PX, raw_face(25, 0), SHARP)
check("it is taken once the head has stayed there HOLD_S", st3.take)
g = FE.EnrollGuide()
drive(still, guide=g)
blurred = [g.look(20.0 + 0.1 * i, PX, raw_face(25, 0), 0.2 * SHARP).take
           for i in range(30)]
check("a blurred face (moving head) is never taken",
      not any(blurred) and "blurred" in g.note, g.note)
g = FE.EnrollGuide()
st = g.look(0.0, 40.0, raw_face(), SHARP)
check("a face too small to make a good template is refused by name",
      not st.take and "closer" in g.note, g.note)
st = g.look(0.0, PX, raw_face(), SHARP, n_faces=2)
check("two faces in view: nothing, and it says so",
      not st.take and "2 faces" in g.note, g.note)

other = np.zeros(128)
other[0] = 1.0
me = np.ones(128) / math.sqrt(128.0)
g, takes = drive(still + circle, embed=lambda i: other if i > 120 else me)
check("a view that is somebody else is refused, so the gallery stays one "
      "person", g.ring_count < FE.N_RING and not g.done
      and all(float(e @ me) > 0.99 for e in g.embeddings), g.note)

# == 5 ======================================================================

group("5  a timeout keeps a nearly-complete set, and nothing less")
g, _ = drive(still + lap(170))                # most of one lap
check(f"most of the ring ({g.ring_count} of 12) is worth keeping",
      not g.done and g.ring_count >= FE.MIN_RING_TO_SAVE and g.complete_enough())
g, _ = drive(still + [(25.0, 0.0)] * 50)
check("one side is not", not g.complete_enough())
check("the ring is mirrored: turning to YOUR left fills the screen's left",
      FE.EnrollGuide.slot_of(-20.0, 0.0) == FE.SIDE_NAMES.index("left")
      and FE.EnrollGuide().direction(FE.head_reading(raw_face(20)))[0] < 0)

print()
if FAILED:
    print(f"FAILED {len(FAILED)}: " + "; ".join(FAILED))
    sys.exit(1)
print("ALL CHECKS PASSED")
