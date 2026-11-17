"""tools/mid360/course.py and session_report.py, against a fake console.

The course runner drives the real AMR through the console's own API, so the
things that matter are where it sends the AMR, that it stops the course on an
ESTOP, that a stuck leg is cancelled rather than left driving, and that a
marked course is never replayed in a FAST-LIO session whose frame has moved.
The report must read a drive log the way the node logged it and score the legs
with the node's own pose_slip. Both directions for each.
"""
import json
import math
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "mid360"))

import course as C                                     # noqa: E402
import session_report as R                             # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


class FakeAMR:
    """Moves 0.3 m toward its goal per state poll; arrives within 0.2 m."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0, refuse_x_over=None,
                 estop_after_polls=None, stuck=False):
        self.x, self.y, self.yaw, self.t = x, y, yaw, 100.0
        self.mode, self.note, self.goal = "IDLE", "", None
        self.refuse_x_over, self.estop_after, self.stuck = refuse_x_over, estop_after_polls, stuck
        self.polls, self.cmds = 0, []

    def state(self):
        self.polls += 1
        self.t += 0.2
        if self.estop_after is not None and self.polls >= self.estop_after:
            self.mode, self.goal = "ESTOP", None
        if self.mode == "AUTO" and self.goal and not self.stuck:
            gx, gy = self.goal
            d = math.hypot(gx - self.x, gy - self.y)
            step = min(0.3, d)
            if d > 1e-9:
                self.x += (gx - self.x) * step / d
                self.y += (gy - self.y) * step / d
            if math.hypot(gx - self.x, gy - self.y) < 0.2:
                self.mode, self.note, self.goal = "IDLE", "arrived", None
        return {"t": round(self.t, 3), "mode": self.mode, "note": self.note,
                "pose": {"x": self.x, "y": self.y, "yaw": self.yaw},
                "safety": {"state": "ok", "reasons": []}}

    def cmd(self, body):
        self.cmds.append(body)
        if body["cmd"] == "goto":
            if self.refuse_x_over is not None and body["x"] > self.refuse_x_over:
                return {"ok": False, "reason": "no route - it is walled off"}
            self.goal, self.mode, self.note = (body["x"], body["y"]), "AUTO", ""
            return {"ok": True}
        if body["cmd"] == "cancel":
            self.goal, self.mode, self.note = None, "IDLE", "cancelled"
            return {"ok": True}
        return {"ok": False, "reason": "unknown"}


def serve(amr):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(amr.state())

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            self._send(amr.cmd(json.loads(self.rfile.read(n))))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, C.Console(f"http://127.0.0.1:{srv.server_address[1]}")


FAST = dict(poll_s=0.0, settle_s=0.0, sleep=lambda s: None, log=lambda m: None)

print("== 1. a built-in course is laid out from where the AMR stands ==")
amr = FakeAMR(x=1.0, y=2.0, yaw=math.pi / 2)
srv, con = serve(amr)
res = C.run_course(con, "open180", drive_log="drive_v3_x.jsonl", **FAST)
srv.shutdown()
g = res["legs"][0]["goal"]
check("1.2 m AHEAD of a robot facing +y is +1.2 in y", abs(g[0] - 1.0) < 1e-6
      and abs(g[1] - 3.2) < 1e-6, f"{g}")
check("all four legs arrive", [l["outcome"] for l in res["legs"]] == ["arrived"] * 4,
      f"{[l['outcome'] for l in res['legs']]}")
check("and every leg carries node times for the drive log",
      all(l["t_end"] > l["t_start"] for l in res["legs"]))

print("\n== 2. a refused leg is recorded and the course goes on ==")
amr = FakeAMR(refuse_x_over=1.5)
srv, con = serve(amr)
res = C.run_course(con, "straight", drive_log="drive_v3_x.jsonl", **FAST)
srv.shutdown()
out = [l["outcome"] for l in res["legs"]]
check("the 2 m leg is refused with the planner's reason, the next one runs",
      out == ["refused", "arrived"] and "walled off" in res["legs"][0]["note"], f"{out}")

print("\n== 3. an ESTOP ends the course ==")
amr = FakeAMR(estop_after_polls=12)
srv, con = serve(amr)
res = C.run_course(con, "open180", drive_log="drive_v3_x.jsonl", **FAST)
srv.shutdown()
out = [l["outcome"] for l in res["legs"]]
check("the course stops at the leg the ESTOP landed on", out[-1] == "estop"
      and len(out) < 4, f"{out}")
check("and sends no goal after it", sum(1 for c in amr.cmds if c["cmd"] == "goto") == len(out))

print("\n== 4. a leg that never arrives is CANCELLED, not left driving ==")
amr = FakeAMR(stuck=True)
srv, con = serve(amr)
ticks = iter(range(10 ** 6))
res = C.run_course(con, "straight", drive_log="drive_v3_x.jsonl", timeout_s=5.0,
                   clock=lambda: float(next(ticks)), **FAST)
srv.shutdown()
check("both legs time out", [l["outcome"] for l in res["legs"]] == ["timeout"] * 2)
check("and each sent a cancel", sum(1 for c in amr.cmds if c["cmd"] == "cancel") == 2)

print("\n== 5. a marked course only runs in the session it was marked in ==")
with tempfile.TemporaryDirectory() as tmp:
    amr = FakeAMR(x=0.5, y=0.5)
    srv, con = serve(amr)
    C.mark(con, "passage", "door", course_dir=tmp, drive_log="drive_v3_A.jsonl")
    amr.x, amr.y = 2.0, 0.5
    c = C.mark(con, "passage", "end", course_dir=tmp, drive_log="drive_v3_A.jsonl")
    check("two spots marked, in order, where the AMR stood",
          [(s["name"], s["x"]) for s in c["spots"]] == [("door", 0.5), ("end", 2.0)])
    res = C.run_course(con, "passage", drive_log="drive_v3_A.jsonl", course_dir=tmp, **FAST)
    check("same session: it runs, to the marked spots",
          [l["goal"] for l in res["legs"]] == [[0.5, 0.5], [2.0, 0.5]])
    try:
        C.run_course(con, "passage", drive_log="drive_v3_B.jsonl", course_dir=tmp, **FAST)
        refused = False
    except SystemExit as e:
        refused = "marked in" in str(e)
    srv.shutdown()
    check("another session: refused, because FAST-LIO's frame moved", refused)

print("\n== 6. session_report scores the legs with the node's own pose_slip ==")


def step(i, t, x, y, v, mode="AUTO", state="ok"):
    rays = ",".join(["3.0"] * 63)
    valid = ",".join(["1.0"] * 63)
    return ('{"type":"step","i":%d,"t":%.5f,"step":%d,"phase":"auto","mode":"%s",'
            '"x":%.6f,"y":%.6f,"yaw":0.0,"v":%.4f,"w":0.0,"rays":[%s],"valid":[%s],'
            '"state":"%s","vsrc":"encoder","oage":0.03}\n'
            % (i, t, i, mode, x, y, v, rays, valid, state))


with tempfile.TemporaryDirectory() as tmp:
    log = os.path.join(tmp, "drive_v3_2026-12-01_10-00-00.jsonl")
    with open(log, "w") as f:
        f.write('{"type":"header"}\n{"type":"event","kind":"config","t":0.0,'
                '"checkpoint":"ck.pt","lidar_model":"mid360","cmd_lead":true}\n')
        x, i = 0.0, 0
        for k in range(500):                  # 0-10 s: driving, pose honest
            t = k * 0.02
            if k % 5 == 0:
                x = 0.2 * t
            f.write(step(i, t, x, 0.0, 0.2)); i += 1
        x0 = x
        for k in range(500):                  # 10-20 s: tracks stopped, pose slides
            t = 10.0 + k * 0.02
            if k % 5 == 0:
                x = x0 + 0.35 * (t - 10.0)
            f.write(step(i, t, x, 0.0, 0.0)); i += 1
    cdir = os.path.join(tmp, "courses")
    os.makedirs(cdir)
    with open(os.path.join(cdir, "open180_2026-12-01_10-00-05.json"), "w") as f:
        json.dump({"course": "open180", "drive_log": os.path.basename(log),
                   "legs": [{"spot": "out1", "t_start": 0.0, "t_end": 9.98, "outcome": "arrived"},
                            {"spot": "back1", "t_start": 10.0, "t_end": 19.98, "outcome": "timeout"}]}, f)
    bags = os.path.join(tmp, "bags")
    os.makedirs(os.path.join(bags, "mid360_2026-12-01_09-59-00"))
    res = R.report(log, course_dir=cdir, bag_root=bags, out=lambda m: None)
    a, b = res["legs"]
    check("legs come from the course file", res["legs_from"] == "course"
          and a["leg"] == "open180:out1", f"{res['legs_from']}")
    check("the tracks rolled 2.0 m on the honest leg", abs(a["rolled_m"] - 2.0) < 0.05,
          f"{a['rolled_m']}")
    check("the honest leg has no slip, the sliding one is past the node's 0.8 m",
          a["slip_max_m"] < 0.1 and b["slip_max_m"] >= 0.8,
          f"{a['slip_max_m']} / {b['slip_max_m']}")
    check("the loop rate is steps over the whole run", abs(res["loop_hz"] - 50.0) < 0.5,
          f"{res['loop_hz']}")
    check("a recording with no metadata.yaml is reported NOT closed",
          res["recording"]["found"] and not res["recording"]["closed"])
    open(os.path.join(bags, "mid360_2026-12-01_09-59-00", "metadata.yaml"), "w").close()
    res2 = R.report(log, course_dir=cdir, bag_root=bags, out=lambda m: None)
    check("and closed once it has one", res2["recording"]["closed"])
    check("the report is written beside the log", os.path.exists(log + ".report.json"))

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
