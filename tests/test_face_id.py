"""tests/test_face_id.py - who counts, and what a signal is allowed to do.

    cd ~/Megatron
    python3 tests/test_face_id.py

Group 7 is the whole chain: scripted skeletons and scripted faces through the REAL
tracker, vote, gate, gesture tracker and mission, down to a real HTTP request
against a stand-in console. Groups 6 and 8 are the safety ones. Every rule is
checked in both directions (CLAUDE.md 16.12), because a gate that refuses
everybody passes a refusal-only suite.

Group 9 needs the real models and says out loud when it was skipped
(CLAUDE.md 27.6c). Set LFW_DIR to a folder of lfw_funneled to also run real faces
through the real pipeline.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import face_enroll as FE                                     # noqa: E402
import face_id as FI                                         # noqa: E402
import gesture_detector as GD                                # noqa: E402
import gesture_mission as GM                                 # noqa: E402
import gesture_vocab as GV                                   # noqa: E402
import vision_node as VN                                     # noqa: E402

FAILED: list = []


def check(name, cond, detail=""):
    print(f"    {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def group(title):
    print(f"\n{title}")


# -- fixtures ----------------------------------------------------------------

def vec(seed):
    return FI.unit(np.random.default_rng(seed).normal(size=FI.EMBED_DIM))


def towards(v, cos_wanted, seed=99):
    """A unit vector with exactly this cosine to `v`."""
    r = np.random.default_rng(seed).normal(size=FI.EMBED_DIM)
    r = r - (r @ v) * v
    r = r / np.linalg.norm(r)
    return cos_wanted * v + math.sqrt(1.0 - cos_wanted ** 2) * r


PRANAV, OTHER, STRANGER = vec(1), vec(2), vec(3)


def skeleton(pose="none", cx=300.0, shoulders=80.0, top=100.0, face=True):
    """A person, by the same geometry gesture_vocab's rules are written in."""
    s = shoulders
    xy = np.zeros((17, 2))
    ls, rs = np.array([cx + s / 2, top + s]), np.array([cx - s / 2, top + s])
    xy[GD.KP_L_SHOULDER], xy[GD.KP_R_SHOULDER] = ls, rs
    xy[GD.KP_NOSE] = (cx, top + 0.25 * s)
    xy[1], xy[2] = (cx + 0.1 * s, top + 0.15 * s), (cx - 0.1 * s, top + 0.15 * s)
    xy[3], xy[4] = (cx + 0.2 * s, top + 0.2 * s), (cx - 0.2 * s, top + 0.2 * s)
    xy[GD.KP_L_HIP], xy[GD.KP_R_HIP] = ls + (0, 2.2 * s), rs + (0, 2.2 * s)
    down_l, down_r = ls + (0.05 * s, 1.3 * s), rs + (-0.05 * s, 1.3 * s)
    up_l, up_r = ls + (0.2 * s, -1.2 * s), rs + (-0.2 * s, -1.2 * s)
    if pose == "stop":
        lw, rw = up_l, up_r
    elif pose == "follow":
        lw, rw = up_l, down_r
    else:
        lw, rw = down_l, down_r
    xy[GD.KP_L_WRIST], xy[GD.KP_R_WRIST] = lw, rw
    xy[GD.KP_L_ELBOW], xy[GD.KP_R_ELBOW] = (ls + lw) / 2, (rs + rw) / 2
    conf = np.ones(17)
    if not face:
        conf[:5] = 0.0
    return GD.make_pose(xy, conf)


def face_in_crop(px=60.0):
    return FI.Face(box=(10.0, 10.0, float(px), float(px)), score=0.9)


FRAME = np.zeros((720, 1280, 3), np.uint8)
DT = 1.0 / GV.PIPELINE_HZ


def make_node(poses_script, faces_script, *, gallery=None, require=True,
              console=None, face_every=1):
    g = gallery
    if g is None:
        g = FI.Gallery()
        for i in range(3):
            g.add("Pranav", towards(PRANAV, 0.95, seed=10 + i))
    events = []
    con = console if console is not None else VN.ConsoleLink(log=events.append)
    node = VN.VisionNode(GD.FakePoseDetector(poses_script),
                         FI.FakeFaceEngine(faces_script), g, con,
                         require_identity=require, face_every=face_every,
                         log=events.append)
    return node, con, events


def run(node, steps, t0=0.0):
    out = []
    for i in range(steps):
        out.append(node.step(FRAME, t0 + i * DT))
    return out


# -- 1 ------------------------------------------------------------------------

group("1  the gallery matches at the threshold, on both sides of it")
g = FI.Gallery()
check("an empty gallery matches nobody", g.match(PRANAV)[0] == "")
for i in range(3):
    g.add("Pranav", towards(PRANAV, 0.9, seed=20 + i), enrolled_on="2026-11-04")
g.add("Other", OTHER, enrolled_on="2026-11-04")
check("an enrolled person matches", g.match(PRANAV)[0] == "Pranav")
check("a different enrolled person matches themself", g.match(OTHER)[0] == "Other")
check("a stranger matches nobody", g.match(STRANGER)[0] == "",
      f"best {g.best(STRANGER)[1]:.3f}")
one = FI.Gallery(match_cos=0.5)
one.add("A", PRANAV)
check("just over the threshold is a match",
      one.match(towards(PRANAV, 0.5001))[0] == "A")
check("just under it is not", one.match(towards(PRANAV, 0.4999))[0] == "")
multi = FI.Gallery(match_cos=0.8)
multi.add("A", PRANAV)
multi.add("A", OTHER)
check("the BEST view counts, not the average of two very different views",
      multi.match(OTHER)[0] == "A" and multi.match(PRANAV)[0] == "A")
for bad_name in ("", "1abc", "a/b", "x" * 41, "../evil"):
    try:
        FI.Gallery().add(bad_name, PRANAV)
        check(f"name {bad_name!r} refused", False)
    except FI.GalleryError:
        check(f"name {bad_name!r} refused", True)
for bad_vec, why in ((np.zeros(FI.EMBED_DIM), "zero length"),
                     (np.ones(10), "wrong size"),
                     (np.full(FI.EMBED_DIM, np.nan), "NaN")):
    try:
        FI.Gallery().add("A", bad_vec)
        check(f"a {why} embedding refused", False)
    except FI.GalleryError:
        check(f"a {why} embedding refused", True)
cap = FI.Gallery()
for i in range(FI.MAX_TEMPLATES + 5):
    cap.add("A", vec(100 + i))
check("views per person are capped", len(cap.people["A"]) == FI.MAX_TEMPLATES)

# -- 2 ------------------------------------------------------------------------

group("2  the gallery file holds numbers only, and forgetting really forgets")
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "sub", "gallery.npz")
    g.save(p)
    back = FI.Gallery.load(p)
    check("names survive a round trip", back.names == g.names)
    check("the date survives", back.enrolled["Pranav"] == "2026-11-04")
    check("matching survives", back.match(PRANAV)[0] == "Pranav")
    with np.load(p, allow_pickle=False) as z:
        keys = sorted(z.keys())
        shapes = {k: z[k].shape for k in keys}
    check("nothing but names, dates and embeddings is in the file",
          all(k in ("names", "enrolled") or k.startswith("emb_") for k in keys))
    check("every stored array is N x 128, so it cannot be an image",
          all(shapes[k][1] == FI.EMBED_DIM for k in keys if k.startswith("emb_")))
    check("no temporary file is left behind", os.listdir(os.path.dirname(p))
          == ["gallery.npz"])
    check("forgetting says so", back.forget("Pranav") is True)
    check("forgetting nobody says so", back.forget("Pranav") is False)
    back.save(p)
    again = FI.Gallery.load(p)
    check("a forgotten person is gone from the file", "Pranav" not in again.names)
    check("and is not recognised", again.match(PRANAV)[0] == "")
    check("a missing file is an empty gallery, not an error",
          len(FI.Gallery.load(os.path.join(d, "nope.npz"))) == 0)
    junk = os.path.join(d, "junk.npz")
    with open(junk, "wb") as f:
        f.write(b"not a gallery")
    try:
        FI.Gallery.load(junk)
        check("a corrupt file is refused rather than read as empty", False)
    except FI.GalleryError:
        check("a corrupt file is refused rather than read as empty", True)

# -- 3 ------------------------------------------------------------------------

group("3  a person is recognised by three of five looks, and can lose it")
v = FI.IdentityVote()
check("one match is not enough", v.update(0.0, "A") == "")
check("two is not", v.update(0.4, "A") == "")
check("three is", v.update(0.8, "A") == "A")
v = FI.IdentityVote()
for t, n in ((0.0, "A"), (0.4, ""), (0.8, "A"), (1.2, ""), (1.6, "A")):
    r = v.update(t, n)
check("three of five with misses between still counts", r == "A")
v = FI.IdentityVote()
for t, n in ((0.0, "A"), (0.4, "B"), (0.8, "A"), (1.2, "B"), (1.6, "")):
    r = v.update(t, n)
check("a split vote gives nobody", r == "")
v = FI.IdentityVote()
for i in range(3):
    v.update(i * 0.4, "A")
check("no face is no vote: the identity holds",
      v.update(3.0, None) == "A")
check("up to the hold", v.identity(0.8 + FI.IDENTITY_HOLD_S - 0.5) == "A")
check("and not past it", v.identity(0.8 + FI.IDENTITY_HOLD_S + 0.01) == "")
check("once expired it does not come back", v.identity(1.0) == "")
v = FI.IdentityVote()
for i in range(3):
    v.update(i * 0.4, "A")
for i in range(3):
    r = v.update(1.2 + i * 0.4, "")
check("three strangers' faces take permission away at once", r == "")
v = FI.IdentityVote()
for i in range(3):
    v.update(i * 0.4, "A")
for i in range(3):
    r = v.update(1.2 + i * 0.4, "B")
check("and three of someone else moves it to them", r == "B")

# -- 4 ------------------------------------------------------------------------

group("4  faces are only looked for where a person is")
sk = skeleton(cx=300.0, shoulders=80.0, top=100.0)
box = FI.head_crop(sk, (720, 1280))
check("the crop contains the nose",
      box[0] <= 300.0 <= box[2] and box[1] <= 120.0 <= box[3], str(box))
check("it scales with the shoulders",
      FI.head_crop(skeleton(shoulders=160.0, top=200.0), (720, 1280))[2]
      - FI.head_crop(skeleton(shoulders=160.0, top=200.0), (720, 1280))[0]
      > (box[2] - box[0]) * 1.5)
edge = FI.head_crop(skeleton(cx=5.0, top=0.0), (720, 1280))
check("it is clipped to the frame", edge[0] == 0 and edge[1] == 0)
noface = FI.head_crop(skeleton(face=False), (720, 1280))
check("no head keypoints falls back to the top of the box", noface is not None)
check("a crop too small to hold a face gives nothing",
      FI.head_crop(skeleton(cx=5.0, top=-300.0), (720, 1280)) is None)

gal = FI.Gallery()
gal.add("Pranav", PRANAV)
e = FI.FakeFaceEngine([[(face_in_crop(60.0), PRANAV)]])
seen = FI.identify_person(e, gal, FRAME, sk)
check("a big face is identified", seen.vote == "Pranav" and e.embeds == 1)
check("the box comes back in frame pixels", seen.box[0] == 10.0 + box[0])
check("the returned object carries no embedding",
      not any(isinstance(getattr(seen, k), np.ndarray)
              for k in seen.__dataclass_fields__))
e = FI.FakeFaceEngine([[(face_in_crop(FI.MIN_FACE_PX - 1), PRANAV)]])
seen = FI.identify_person(e, gal, FRAME, sk)
check("a face under the minimum is not evidence either way",
      seen.vote is None and e.embeds == 0)
e = FI.FakeFaceEngine([[(face_in_crop(60.0), STRANGER)]])
check("a stranger votes for nobody",
      FI.identify_person(e, gal, FRAME, sk).vote == "")
e = FI.FakeFaceEngine([[]])
check("no face gives None", FI.identify_person(e, gal, FRAME, sk) is None)
near = FI.Face(box=(70.0, 20.0, 60.0, 60.0), score=0.7)
far = FI.Face(box=(0.0, 100.0, 60.0, 60.0), score=0.99)
e = FI.FakeFaceEngine([[(far, STRANGER), (near, PRANAV)]])
check("in a crowd it takes the face at this skeleton's nose, not the surest",
      FI.identify_person(e, gal, FRAME, sk).vote == "Pranav")

# -- 5 ------------------------------------------------------------------------

group("5  a track keeps a person, and a new track starts with nothing")
tr = FI.PersonTracker()
a0 = tr.update(0.0, [skeleton(cx=300.0)])[0][0]
a1 = tr.update(0.2, [skeleton(cx=310.0)])[0][0]
check("a person who moved a little is the same track", a0 is a1)
two = tr.update(0.4, [skeleton(cx=312.0), skeleton(cx=800.0)])
check("a second person gets a second track",
      two[0][0] is a0 and two[1][0] is not a0)
for i in range(3):
    a0.vote.update(0.5 + i * 0.1, "Pranav")
check("the first is recognised", a0.identity(0.8) == "Pranav")
check("the second is not", two[1][0].identity(0.8) == "")
gone = tr.update(0.9 + FI.TRACK_LOST_S + 0.5, [skeleton(cx=312.0)])[0][0]
check("somebody standing where they stood, after a gap, is a NEW track",
      gone is not a0)
check("and permission does not move to them", gone.identity(2.5) == "")
check("overlap of a box with itself is one",
      abs(FI.iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-9)
check("overlap of apart boxes is zero", FI.iou((0, 0, 1, 1), (5, 5, 6, 6)) == 0.0)

# -- 6 ------------------------------------------------------------------------

group("6  anyone can stop the AMR, and only an enrolled person can send it")


def entry(pose, who=""):
    k = FI.PersonTrack(1, (0, 0, 1, 1), 0.0)
    if who:
        for i in range(3):
            k.vote.update(i * 0.1, who)
    return k, GV.classify(skeleton(pose), frame_width_px=1280)


check("the fixture's STOP reads as STOP",
      GV.classify(skeleton("stop"), frame_width_px=1280).command == GV.C_STOP)
check("the fixture's FOLLOW reads as FOLLOW",
      GV.classify(skeleton("follow"), frame_width_px=1280).command == GV.C_FOLLOW)
check("the fixture's rest pose reads as nothing",
      GV.classify(skeleton("none"), frame_width_px=1280).command == GV.C_NONE)
gate = FI.CommandGate()
T = 0.3
check("nobody in view gives nothing", gate.choose([], T).reading.command == GV.C_NONE)
check("a stranger's STOP counts",
      gate.choose([entry("stop")], T).reading.command == GV.C_STOP)
check("an enrolled person's STOP counts",
      gate.choose([entry("stop", "A")], T).reading.command == GV.C_STOP)
check("a stranger's FOLLOW does not",
      gate.choose([entry("follow")], T).reading.command == GV.C_NONE)
check("and it says why",
      gate.choose([entry("follow")], T).reading.reason == FI.R_NOT_ENROLLED)
check("an enrolled person's FOLLOW does",
      gate.choose([entry("follow", "A")], T).reading.command == GV.C_FOLLOW)
check("and it names them", gate.choose([entry("follow", "A")], T).who == "A")
check("a stranger signalling beside an idle enrolled person produces nothing",
      gate.choose([entry("follow"), entry("none", "A")], T).reading.command
      == GV.C_NONE)
check("a stranger's STOP beats an enrolled person's FOLLOW",
      gate.choose([entry("stop"), entry("follow", "A")], T).reading.command
      == GV.C_STOP)
check("a person standing still with nobody enrolled says that",
      gate.choose([entry("none")], T).reading.reason == FI.R_NO_ENROLLED)
near_k, near_r = entry("follow", "A")
far_k = FI.PersonTrack(2, (0, 0, 1, 1), 0.0)
for i in range(3):
    far_k.vote.update(i * 0.1, "B")
far_r = GV.classify(skeleton("none", shoulders=50.0), frame_width_px=1280)
check("two enrolled people: the nearer one counts",
      gate.choose([(far_k, far_r), (near_k, near_r)], T).who == "A")
openg = FI.CommandGate(require_identity=False)
check("--anyone takes a stranger's FOLLOW",
      openg.choose([entry("follow")], T).reading.command == GV.C_FOLLOW)
exp_k, exp_r = entry("follow", "A")
check("a permission that has expired no longer counts",
      gate.choose([(exp_k, exp_r)], 0.2 + FI.IDENTITY_HOLD_S + 0.1).reading.command
      == GV.C_NONE)

# -- 7 ------------------------------------------------------------------------

group("7  the whole chain, skeleton and face in, intent out")
N = 12
sk_stop, sk_follow = skeleton("stop"), skeleton("follow")
node, con, ev = make_node([sk_follow], [[(face_in_crop(), towards(PRANAV, 0.95))]])
res = run(node, N)
fired = [r.event.command for r in res if r.event.fired]
check("an enrolled FOLLOW fires once", fired == [GV.C_FOLLOW], str(fired))
check("the mission refuses it for want of a position, and says so",
      all(GM.to_command(r.intent) is None for r in res)
      and any("no odom position" in r.intent.note for r in res))
check("they were greeted", [e["name"] for e in ev if e["kind"] == "greet"]
      == ["Pranav"])

node, con, ev = make_node([sk_follow], [[(face_in_crop(), STRANGER)]])
res = run(node, N)
check("a stranger's FOLLOW never fires",
      not any(r.event.fired for r in res))
check("the log says why, once",
      len([e for e in ev if e["kind"] == "ignored"]) == 1)
check("and nobody was greeted", not [e for e in ev if e["kind"] == "greet"])

node, con, ev = make_node([sk_stop], [[(face_in_crop(), STRANGER)]])
res = run(node, N)
fired = [r for r in res if r.event.fired]
check("a stranger's STOP fires once", [r.event.command for r in fired]
      == [GV.C_STOP])
check("and asks for a cancel", GM.to_command(fired[0].intent) == {"cmd": "cancel"})
check("which a dry run does not send", fired[0].sent == "dry-run")

node, con, ev = make_node([sk_follow], [[(face_in_crop(), towards(PRANAV, 0.95))]],
                          gallery=FI.Gallery())
res = run(node, N)
check("with nobody enrolled no model runs on the face at all",
      node.engine.detects == 0)
check("and FOLLOW does not fire", not any(r.event.fired for r in res))

node, con, ev = make_node([sk_follow], [[]], require=False)
res = run(node, N)
check("--anyone fires FOLLOW with no face seen",
      [r.event.command for r in res if r.event.fired] == [GV.C_FOLLOW])

script = [[(face_in_crop(), towards(PRANAV, 0.95))]] * 4 + [[]]
node, con, ev = make_node([sk_follow], script)
res = run(node, 12)
check("turning away after being recognised keeps permission",
      [r.event.command for r in res if r.event.fired] == [GV.C_FOLLOW])
script = [[(face_in_crop(), towards(PRANAV, 0.95))]]
node, con, ev = make_node([skeleton("none")], script, face_every=2)
run(node, 8)
check("faces are looked at every Nth reading, until recognised",
      node.engine.detects == FI.VOTE_NEED, f"{node.engine.detects}")
run(node, 60, t0=8 * DT)
check("and not at all once the person is known (FaceScheduler)",
      node.engine.detects == FI.VOTE_NEED, f"{node.engine.detects}")
check("while their identity holds on the tracked body, well past the old "
      "IDENTITY_HOLD_S", node.people.tracks[0].identity(67 * DT) == "Pranav"
      and 67 * DT > 2 * FI.IDENTITY_HOLD_S)
empty_node, _, _ = make_node([[]], script)
run(empty_node, 5)
check("an empty room runs no face model", empty_node.engine.detects == 0)
two_people = [skeleton("none", cx=300.0), skeleton("none", cx=900.0)]
pair, _, _ = make_node([two_people], script)
res = run(pair, 2)
check("each person gets a look", pair.engine.detects == 4)

# -- 8 ------------------------------------------------------------------------

group("8  the console: dry run sends nothing, armed sends only a cancel")


class Stand(BaseHTTPRequestHandler):
    posts: list = []
    gets = 0
    mode = "AUTO"
    token_seen = ""
    delay = 0.0

    def log_message(self, *a):
        pass

    def _reply(self, obj):
        b = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        Stand.gets += 1
        Stand.token_seen = self.path
        self._reply({"mode": Stand.mode, "pose": {"x": 1.5, "y": -2.0}})

    def do_POST(self):
        time.sleep(Stand.delay)
        n = int(self.headers.get("Content-Length") or 0)
        Stand.posts.append((self.path, json.loads(self.rfile.read(n))))
        self._reply({"ok": True})


srv = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}"


def wait_for(cond, s=3.0):
    t = time.monotonic()
    while time.monotonic() - t < s:
        if cond():
            return True
        time.sleep(0.01)
    return False


log8: list = []
dry = VN.ConsoleLink(URL, armed=False, log=log8.append, poll_s=0.05)
check("the dry run reads the AMR's mode",
      wait_for(lambda: dry.state().get("mode") == "AUTO"))
check("and its position", dry.state().get("xy") == (1.5, -2.0))
check("sending in a dry run says so", dry.send({"cmd": "cancel"}) == "dry-run")
time.sleep(0.2)
check("and posts nothing", Stand.posts == [])
check("a dry run has no sender thread at all",
      not any(t.name == "console-send" for t in dry._threads))
dry.close()

armed = VN.ConsoleLink(URL, armed=True, token="abc", log=log8.append, poll_s=0.05)
check("an armed cancel is queued", armed.send({"cmd": "cancel"}) == "queued")
check("and arrives", wait_for(lambda: len(Stand.posts) == 1))
check("with the body the console expects", Stand.posts[0][1] == {"cmd": "cancel"})
check("and waits for the loop's answer", "wait=1" in Stand.posts[0][0])
check("carrying the token", "token=abc" in Stand.posts[0][0])
for bad in ({"cmd": "goto", "x": 1.0, "y": 2.0}, {"cmd": "save_map", "name": "room"},
            {"cmd": "set_mode", "mode": "AUTO"}, {"cmd": "estop"}, {}):
    check(f"{bad.get('cmd')} is not allowed", armed.send(bad) == "not-allowed")
time.sleep(0.2)
check("and none of those reached the console", len(Stand.posts) == 1)
check("the allowed list is exactly one command", VN.ALLOWED_COMMANDS == ("cancel",))
armed.close()

check("armed with no console cannot be armed",
      VN.ConsoleLink("", armed=True).armed is False)

Stand.posts.clear()
Stand.mode = "AUTO"
live = VN.ConsoleLink(URL, armed=True, log=log8.append, poll_s=0.02)
wait_for(lambda: live.state().get("mode") == "AUTO")
node, _, ev = make_node([sk_stop], [[]], console=live)
res = run(node, 6)
check("end to end: a STOP signal reaches the console as one cancel",
      wait_for(lambda: Stand.posts == [("/api/cmd?wait=1", {"cmd": "cancel"})]),
      str(Stand.posts))
Stand.posts.clear()
Stand.mode = "MANUAL"
wait_for(lambda: live.state().get("mode") == "MANUAL")
node, _, ev = make_node([sk_stop], [[]], console=live)
res = run(node, 6)
time.sleep(0.2)
check("an operator holding MANUAL outranks it: nothing is sent", Stand.posts == [])
Stand.mode = "IDLE"
wait_for(lambda: live.state().get("mode") == "IDLE")
node.step(FRAME, 1.3)
check("and giving the AMR back lifts the suspension",
      node.mission.state != GM.S_SUSPENDED)
live.close()

Stand.delay = 1.0
slow = VN.ConsoleLink(URL, armed=True, log=log8.append, poll_s=0.05)
t0 = time.perf_counter()
for _ in range(VN.SEND_QUEUE_MAX + 5):
    slow.send({"cmd": "cancel"})
check("a slow console cannot stall the loop", time.perf_counter() - t0 < 0.1,
      f"{(time.perf_counter() - t0) * 1e3:.1f} ms")
Stand.delay = 0.0
slow.close()

dead = VN.ConsoleLink("http://127.0.0.1:9", armed=True, log=log8.append, poll_s=0.05)
check("a dead console reads as down",
      wait_for(lambda: dead.state().get("up") is False))
t0 = time.perf_counter()
node, _, _ = make_node([sk_stop], [[]], console=dead)
run(node, 6)
check("and the loop carries on", time.perf_counter() - t0 < 1.0)
check("the failure is logged rather than lost",
      wait_for(lambda: any(e.get("kind") == "send_failed" for e in log8)))
dead.close()
srv.shutdown()

try:
    VN.main(["--source", "webcam", "--armed"])
    check("--armed without --console stops the program", False)
except SystemExit as e:
    check("--armed without --console stops the program", "--console" in str(e))
try:
    VN.main(["--source", "webcam", "--enroll", "A"])
    check("--enroll without consent stops the program", False)
except SystemExit as e:
    check("--enroll without consent stops the program", "consent" in str(e))


class Frames:
    def __init__(self):
        self.n = 0

    def read(self):
        self.n += 1
        return FRAME


clock_now = [0.0]


def tick():
    """enroll() reads the clock twice a frame, so frames are 0.1 s apart."""
    clock_now[0] += 0.05
    return clock_now[0]


# A five-point head turned by (yaw, pitch), as YuNet reports it: the same
# geometry as tests/test_face_enroll.py, which drives the guide on its own.
_HEAD = np.array([[-31.5, 0.0, 0.0], [31.5, 0.0, 0.0], [0.0, 32.0, 30.0],
                  [-25.0, 70.0, 5.0], [25.0, 70.0, 5.0]])


def turned_face(yaw, pitch, px=160.0):
    y, p = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0],
                   [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)],
                   [0, -math.sin(p), math.cos(p)]])
    xy = (rx @ ry @ _HEAD.T).T[:, :2] * 2.0 + 300.0
    raw = np.array([10.0, 10.0, px, px] + list(xy.ravel()) + [0.95], np.float32)
    return FI.Face(box=(10.0, 10.0, float(px), float(px)), score=0.95, raw=raw)


ROLL = ([(0.0, 0.0)] * 40
        + [(25.0 * math.cos(2 * math.pi * i / 200),
            25.0 * math.sin(2 * math.pi * i / 200)) for i in range(400)])


def roll_script(emb=lambda i: towards(PRANAV, 0.97, seed=i), px=160.0):
    return [[(turned_face(yw, pt, px), emb(i))] for i, (yw, pt) in enumerate(ROLL)]


enr = FI.Gallery()
n = VN.enroll(Frames(), FI.FakeFaceEngine(roll_script()), enr, "Pranav",
              timeout_s=60.0, clock=tick, say=lambda s: None)
FULL = 15 + FE.CENTER_SAMPLES * len(FI.FAR_TEMPLATE_PX)
check("a guided enrolment takes the straight views, every side, and the "
      "straight views as seen from afar",
      n == FULL and len(enr.people["Pranav"]) == FULL, f"{n} of {FULL}")
check("and that fits in the gallery", FULL <= FI.MAX_TEMPLATES)
check("and records the date", bool(enr.enrolled["Pranav"]))
n = VN.enroll(Frames(), FI.FakeFaceEngine(roll_script()), enr, "Pranav",
              timeout_s=60.0, clock=tick, say=lambda s: None)
check("enrolling the same name again REPLACES it, a clean set",
      n == FULL and len(enr.people["Pranav"]) == FULL)
enr = FI.Gallery()
fe = FI.FakeFaceEngine([[(turned_face(0, 0), PRANAV), (turned_face(0, 0, 90.0), OTHER)]])
n = VN.enroll(Frames(), fe, enr, "Pranav", timeout_s=5.0, clock=tick,
              say=lambda s: None)
check("two faces in view enrols nobody", n == 0 and len(enr) == 0)
enr = FI.Gallery()
n = VN.enroll(Frames(), FI.FakeFaceEngine(roll_script(px=FI.ENROLL_MIN_FACE_PX - 1)),
              enr, "Pranav", timeout_s=8.0, clock=tick, say=lambda s: None)
check("a face too far away enrols nobody", n == 0 and len(enr) == 0)
enr = FI.Gallery()
n = VN.enroll(Frames(), FI.FakeFaceEngine(roll_script(
    emb=lambda i: towards(PRANAV, 0.97, seed=i) if i < 60 else STRANGER)),
    enr, "Pranav", timeout_s=60.0, clock=tick, say=lambda s: None)
check("someone else stepping in part way saves nothing", n == 0 and len(enr) == 0)

# -- 8b -----------------------------------------------------------------------

group("8b the face model is in memory only while somebody needs recognising")
built = []


def factory():
    built.append(1)
    return FI.FakeFaceEngine([[(face_in_crop(), towards(PRANAV, 0.95))]])


lazy = FI.LazyFaceEngine(factory)
check("a lazy engine loads nothing until it is used",
      not lazy.loaded and not built)
lazy.detect(FRAME)
check("its first use loads it", lazy.loaded and len(built) == 1)
check("release takes it out of memory, once", lazy.release("x") and not lazy.loaded
      and lazy.release("again") is False)
lazy.detect(FRAME)
check("and the next use loads it again", lazy.loaded and lazy.loads == 2)

built.clear()
log_ev = []
lazy = FI.LazyFaceEngine(factory, log=log_ev.append)
g = FI.Gallery()
for i in range(3):
    g.add("Pranav", towards(PRANAV, 0.95, seed=10 + i))
node = VN.VisionNode(GD.FakePoseDetector([skeleton("none")]), lazy, g,
                     VN.ConsoleLink(), face_every=1, log=log_ev.append)
res = run(node, 30)
check("once the person is known, the model is RELEASED",
      not lazy.loaded and lazy.releases >= 1 and not res[-1].faces_loaded,
      f"loaded {lazy.loaded}, releases {lazy.releases}")
first_free = next((i for i, r in enumerate(res) if not r.faces_loaded), None)
check("about UNLOAD_AFTER_S after the last look, not before",
      first_free is not None
      and abs(first_free * DT - (FI.VOTE_NEED - 1) * DT - FI.UNLOAD_AFTER_S) <= DT + 1e-9,
      f"released at {None if first_free is None else first_free * DT:.1f} s")
check("and the log says so", any(e.get("kind") == "faces"
                                 and e.get("state") == "released" for e in log_ev))
check("the known person keeps their permission with the model gone",
      node.people.tracks[0].identity(29 * DT) == "Pranav")
def standing(cx):
    """skeleton() leaves the knees and ankles at (0, 0), which drags every
    person's box to the frame's corner so that ANY two of them overlap. For
    the crossing rule the legs have to be where legs are."""
    sk = skeleton("none", cx=cx)
    xy = np.array(sk.xy, dtype=float)
    for k, hip in ((13, GD.KP_L_HIP), (14, GD.KP_R_HIP)):
        xy[k] = xy[hip] + (0.0, 90.0)
        xy[k + 2] = xy[hip] + (0.0, 180.0)
    return GD.make_pose(xy, np.asarray(sk.conf))


node.pose_detector = GD.FakePoseDetector([[standing(300.0), standing(1000.0)]])
node.people = FI.PersonTracker()
node.faces = FI.FaceScheduler()
res = run(node, 1, t0=30 * DT)
for k in node.people.tracks:                   # the first is already known
    if k.box[0] < 640:
        for _ in range(FI.VOTE_NEED):
            k.vote.update(30 * DT, "Pranav")
res = run(node, 3, t0=31 * DT)
check("a NEW person in view brings the model back, for them alone",
      lazy.loads >= 2 and len(res[0].looks) == 1
      and list(res[0].looks.values()) == ["unknown"], str(res[0].looks))


def step_plan(s, t0, t1, people, dt=DT):
    """Run the scheduler every reading from t0 to t1, as the node does, and
    return the last plan. It keeps identities alive only when it runs."""
    t, p = t0, {}
    while t <= t1 + 1e-9:
        p = s.plan(t, people)
        t += dt
    return p


sched = FI.FaceScheduler()
a, b = FI.PersonTrack(1, (0, 0, 100, 300), 0.0), FI.PersonTrack(2, (500, 0, 600, 300), 0.0)
for k in (a, b):
    for _ in range(FI.VOTE_NEED):
        k.vote.update(0.0, "Pranav" if k is a else "Other")
check("two known people apart: nobody is looked at",
      sched.plan(1.0, [(a, 60.0), (b, 60.0)]) == {})
check("and both identities are kept alive past the hold",
      step_plan(sched, 1.0, FI.IDENTITY_HOLD_S + 3.0, [(a, 60.0), (b, 60.0)]) == {}
      and a.identity(FI.IDENTITY_HOLD_S + 3.0) == "Pranav")
b.box = (40, 0, 140, 300)
p = sched.plan(10.0, [(a, 60.0), (b, 60.0)])
check("when their boxes overlap they are CROSSING: both looked at again",
      p == {1: "crossing", 2: "crossing"}, str(p))
step_plan(sched, 10.0, 10.0 + FI.IDENTITY_HOLD_S + 0.4, [(a, 60.0), (b, 60.0)])
check("and neither identity is kept meanwhile, so a swap costs permission",
      a.identity(10.0 + FI.IDENTITY_HOLD_S + 0.4) == "")
c = FI.PersonTrack(3, (0, 0, 100, 300), 0.0)
for _ in range(FI.VOTE_NEED):
    c.vote.update(0.0, "Pranav")
s2 = FI.FaceScheduler()
check("a known person is not re-checked before REVERIFY_S",
      step_plan(s2, 0.2, FI.REVERIFY_S - 1.0, [(c, 60.0)]) == {})
p = step_plan(s2, FI.REVERIFY_S - 0.8, FI.REVERIFY_S + 0.5, [(c, 60.0)])
check("then is, and keeps their identity while it looks",
      p == {3: "re-verify"} and c.identity(FI.REVERIFY_S + 0.5) == "Pranav", str(p))
p = step_plan(s2, FI.REVERIFY_S + 0.7, FI.REVERIFY_S + FI.REVERIFY_LOOK_S + 0.5,
              [(c, 60.0)])
check("no face in REVERIFY_LOOK_S: it stops looking until the next round",
      p == {} and c.identity(FI.REVERIFY_S + FI.REVERIFY_LOOK_S + 0.5) == "Pranav",
      str(p))
d = FI.PersonTrack(4, (0, 0, 100, 300), 0.0)
for _ in range(FI.VOTE_NEED):
    d.vote.update(0.0, "")
s3 = FI.FaceScheduler()
check("a stranger's face is not looked at again straight away",
      s3.plan(0.2, [(d, 40.0)]) == {} and d.vote.revoked)
check("but is after STRANGER_RECHECK_S",
      s3.plan(0.2 + FI.STRANGER_RECHECK_S, [(d, 40.0)]) == {4: "stranger re-check"})
s3.plan(0.2 + FI.STRANGER_RECHECK_S + FI.STRANGER_LOOK_S + 0.1, [(d, 40.0)])
check("and AT ONCE when they come straight closer: a far face is not a "
      "stranger, only a small one",
      s3.plan(7.5, [(d, 40.0 * FI.STRANGER_GROW)]) == {4: "stranger re-check"})
check("the model is wanted for UNLOAD_AFTER_S after the last look, then not",
      s3.wants_model(7.5 + FI.UNLOAD_AFTER_S - 0.1)
      and not s3.wants_model(7.5 + FI.UNLOAD_AFTER_S + 0.1))

# -- 9 ------------------------------------------------------------------------

group("9  the real models")
problems = FI.check_models()
if problems:
    print("    SKIPPED, the real models are not here, so these paths did not run:")
    for b in problems:
        print(f"      {b}")
else:
    check("the model files match their checksums", problems == [])
    eng = FI.OpenCvFaceEngine()
    blank = np.full((480, 640, 3), 128, np.uint8)
    check("YuNet finds no face on a grey frame", eng.detect(blank) == [])
    pd = GD.make_pose_detector(os.path.join(FI.MODEL_DIR, FI.POSE_FILE),
                               backend="onnx")
    check("the pose model finds nobody on a grey frame",
          pd.detect(GD.bgr_to_rgb(blank)) == [])
    lfw = os.environ.get("LFW_DIR", "")
    if not lfw:
        print("    SKIPPED real faces: set LFW_DIR to run them through the pipeline")
    else:
        import cv2

        def first(name, n):
            return cv2.imread(os.path.join(lfw, name, f"{name}_{n:04d}.jpg"))

        real = FI.Gallery()
        a1, a2, b1 = (first("George_W_Bush", 1), first("George_W_Bush", 2),
                      first("Tony_Blair", 1))
        f1 = eng.detect(a1)
        check("a real face is found", len(f1) >= 1, f"{f1[0].px:.0f} px")
        real.add("A", eng.embed(a1, f1[0]))
        check("another photo of them matches",
              real.match(eng.embed(a2, eng.detect(a2)[0]))[0] == "A")
        check("a photo of someone else does not",
              real.match(eng.embed(b1, eng.detect(b1)[0]))[0] == "")

print()
if FAILED:
    print(f"{len(FAILED)} CHECK(S) FAILED:")
    for name in FAILED:
        print(f"  - {name}")
    sys.exit(1)
print("ALL CHECKS PASSED")
