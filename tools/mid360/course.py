#!/usr/bin/env python3
"""course.py - drive a fixed test course through the console, and keep the result.

The same course on every session is what lets a new model be judged against the
old one, and what lets a FAST-LIO slip be found again in a recording (CLAUDE.md
48, 50). It sends exactly what a click on the AMR map sends, `goto` through
POST /api/cmd?wait=1, so the planner, the policy and the safety layer are the
ones that drive; this only chooses the spots and watches.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tools/mid360/course.py list
    /mnt/ssd/tank_venv/bin/python tools/mid360/course.py run open180
    /mnt/ssd/tank_venv/bin/python tools/mid360/course.py mark passage start
    /mnt/ssd/tank_venv/bin/python tools/mid360/course.py run passage

`./run_tank.sh --lidar mid360 --drive` must be running (it records the LiDAR,
IMU and pose too). Leave the console open: Space or the red button is STOP, and
an ESTOP ends the course here as well.

BUILT-IN COURSES are relative to where the AMR stands when `run` starts, x ahead
and y to its left, so they need no map. Check the floor first with spot_check.py:
open180 and square want at least 0.7 m clear all round, straight 2.5 m ahead.

ROOM COURSES are marked by driving the route once by hand in MANUAL: `mark NAME
SPOT` saves where the AMR is now as the next spot of course NAME, in
logs/courses/NAME.json. FAST-LIO's frame starts again whenever it restarts, so
the file remembers which drive log it was marked in and `run` refuses it in any
other session. Mark and run in the same ./run_tank.sh.

Each run writes logs/courses/<course>_<stamp>.json: every leg with the goal it
sent, the node times it started and ended (the same clock as the drive log's
`t`), how it ended and the console's note. tools/mid360/session_report.py reads
it beside the drive log.
"""

import argparse
import glob
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COURSE_DIR = os.path.join(HERE, "logs", "courses")
LEG_TIMEOUT_S = 90.0       # a 2 m leg at the 0.1 m/s a cluttered room allows
                           # is 20 s; 90 s is a stall the stall watch could not
                           # clear, and then this cancels and moves on
POLL_S = 0.2
SETTLE_S = 2.0             # between legs, so the next one starts from rest

BUILT_IN = {
    "open180": {"about": "out 1.2 m and back, twice: three 180 deg turns on "
                         "open floor (0.7 m clear all round)",
                "spots": [("out1", 1.2, 0.0), ("back1", 0.0, 0.0),
                          ("out2", 1.2, 0.0), ("back2", 0.0, 0.0)]},
    "straight": {"about": "2 m straight ahead and back (2.5 m clear ahead)",
                 "spots": [("out", 2.0, 0.0), ("back", 0.0, 0.0)]},
    "square": {"about": "a 1.2 m square to the left: four 90 deg turns "
                        "(0.7 m clear all round)",
               "spots": [("a", 1.2, 0.0), ("b", 1.2, 1.2), ("c", 0.0, 1.2),
                         ("home", 0.0, 0.0)]},
}


class Console:
    """The console's HTTP API, nothing more."""

    def __init__(self, url: str, token: str = ""):
        self.url = url.rstrip("/")
        self.token = token

    def _q(self, extra=None):
        q = dict(extra or {})
        if self.token:
            q["token"] = self.token
        return ("?" + urllib.parse.urlencode(q)) if q else ""

    def state(self) -> dict:
        with urllib.request.urlopen(self.url + "/api/state" + self._q(),
                                    timeout=3.0) as r:
            return json.loads(r.read().decode())

    def cmd(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.url + "/api/cmd" + self._q({"wait": "1"}),
            data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=6.0) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read().decode())
            except Exception:                                  # noqa: BLE001
                return {"ok": False, "reason": f"HTTP {e.code}"}


def newest_drive_log() -> str:
    logs = sorted(glob.glob(os.path.join(HERE, "logs", "drive_v3_*.jsonl")))
    return os.path.basename(logs[-1]) if logs else ""


def to_odom(start, x, y):
    """A spot given relative to the start pose, into the odom frame."""
    sx, sy, syaw = start
    c, s = math.cos(syaw), math.sin(syaw)
    return sx + c * x - s * y, sy + s * x + c * y


def course_spots(name: str, start, course_dir: str = None):
    """[(spot name, odom x, odom y)] and the marked file, if it was one."""
    if name in BUILT_IN:
        return [(n, *to_odom(start, x, y)) for n, x, y in BUILT_IN[name]["spots"]], None
    path = os.path.join(course_dir or COURSE_DIR, name + ".json")
    if not os.path.exists(path):
        raise SystemExit(f"no course {name!r}: not built in, and no {path}. "
                         f"Mark one with: course.py mark {name} SPOT")
    with open(path) as f:
        c = json.load(f)
    return [(s["name"], s["x"], s["y"]) for s in c["spots"]], c


def run_course(con: Console, name: str, timeout_s: float = LEG_TIMEOUT_S,
               settle_s: float = SETTLE_S, poll_s: float = POLL_S,
               clock=time.monotonic, sleep=time.sleep, log=print,
               drive_log: str = None, course_dir: str = None) -> dict:
    st = con.state()
    start = (st["pose"]["x"], st["pose"]["y"], st["pose"]["yaw"])
    spots, marked = course_spots(name, start, course_dir)
    drive_log = newest_drive_log() if drive_log is None else drive_log
    if marked is not None and marked.get("drive_log") != drive_log:
        raise SystemExit(f"course {name!r} was marked in {marked.get('drive_log')}, "
                         f"this session is {drive_log}. FAST-LIO's frame "
                         f"restarted between them, so its spots are somewhere "
                         f"else now. Mark it again in this session.")
    out = {"course": name, "started": time.strftime("%Y-%m-%d_%H-%M-%S"),
           "drive_log": drive_log, "start_pose": start, "legs": []}
    for spot, gx, gy in spots:
        leg = {"spot": spot, "goal": [round(gx, 3), round(gy, 3)]}
        st = con.state()
        leg["t_start"] = st.get("t")
        ack = con.cmd({"cmd": "goto", "x": gx, "y": gy})
        if not ack.get("ok"):
            leg.update(outcome="refused", note=ack.get("reason", ""),
                       t_end=st.get("t"))
            out["legs"].append(leg)
            log(f"  {spot:8s} REFUSED: {leg['note']}")
            continue
        t0 = clock()
        outcome = None
        while outcome is None:
            sleep(poll_s)
            st = con.state()
            mode, note = st.get("mode"), str(st.get("note", ""))
            if mode == "ESTOP":
                outcome = "estop"
            elif mode == "IDLE" and note.startswith("arrived"):
                outcome = "arrived"
            elif mode == "IDLE":
                outcome = "dropped"          # the goal went without arriving
            elif clock() - t0 > timeout_s:
                con.cmd({"cmd": "cancel"})
                outcome = "timeout"
        p = st.get("pose", {})
        leg.update(outcome=outcome, note=str(st.get("note", "")),
                   t_end=st.get("t"), end=[p.get("x"), p.get("y")],
                   miss_m=round(math.hypot(p.get("x", 0) - gx,
                                           p.get("y", 0) - gy), 3),
                   reasons=(st.get("safety") or {}).get("reasons", []))
        out["legs"].append(leg)
        log(f"  {spot:8s} {outcome.upper():8s} {clock() - t0:5.1f} s, "
            f"{leg['miss_m']:.2f} m from the spot. {leg['note']}")
        if outcome == "estop":
            log("  ESTOP: the course stops here. Clear it on the console and "
                "run the course again from the start.")
            break
        sleep(settle_s)
    return out


def mark(con: Console, name: str, spot: str, course_dir: str = None,
         drive_log: str = None) -> dict:
    cdir = course_dir or COURSE_DIR
    os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, name + ".json")
    drive_log = newest_drive_log() if drive_log is None else drive_log
    c = {"course": name, "drive_log": drive_log, "spots": []}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old.get("drive_log") == drive_log:
            c = old
        else:
            print(f"  {path} was marked in another session; starting it again")
    p = con.state()["pose"]
    c["spots"].append({"name": spot, "x": p["x"], "y": p["y"]})
    with open(path, "w") as f:
        json.dump(c, f, indent=1)
    print(f"  {name}: spot {len(c['spots'])} '{spot}' at ({p['x']:.2f}, "
          f"{p['y']:.2f}). {path}")
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--console", default="http://127.0.0.1:8080")
    ap.add_argument("--token", default="")
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("course")
    r.add_argument("--timeout", type=float, default=LEG_TIMEOUT_S)
    m = sub.add_parser("mark")
    m.add_argument("course")
    m.add_argument("spot")
    a = ap.parse_args(argv)
    if a.what == "list":
        for k, v in BUILT_IN.items():
            print(f"  {k:9s} {v['about']}")
        for p in sorted(glob.glob(os.path.join(COURSE_DIR, "*.json"))):
            try:
                with open(p) as f:
                    c = json.load(f)
            except (OSError, ValueError):
                continue
            if "spots" in c:
                print(f"  {c['course']:9s} marked, {len(c['spots'])} spots, "
                      f"in {c.get('drive_log')}")
        return 0
    con = Console(a.console, a.token)
    try:
        con.state()
    except (urllib.error.URLError, OSError) as e:
        print(f"no console at {a.console}: {e}. Is ./run_tank.sh running?")
        return 1
    if a.what == "mark":
        mark(con, a.course, a.spot)
        return 0
    print(f"course {a.course}")
    res = run_course(con, a.course, timeout_s=a.timeout)
    os.makedirs(COURSE_DIR, exist_ok=True)
    path = os.path.join(COURSE_DIR, f"{a.course}_{res['started']}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    n = sum(1 for leg in res["legs"] if leg["outcome"] == "arrived")
    print(f"arrived {n} of {len(res['legs'])}. Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
