#!/usr/bin/env python3
"""session_report.py - score a data session's drive log, leg by leg.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tools/mid360/session_report.py
    /mnt/ssd/tank_venv/bin/python tools/mid360/session_report.py logs/drive_v3_2026-11-09_23-57-28.jsonl

With no argument it reads the newest drive log. Course results that name the log
(logs/courses/<course>_<stamp>.json, written by course.py) give the legs; with
none, every AUTO stretch is a leg, so old drives can be scored the same way.

Per leg: how it ended, how long, how far the TRACKS rolled (encoders, never the
pose: CLAUDE.md 16.1), how much it turned per metre, the worst disagreement
between the pose and the tracks (pose_slip, replayed over the log, the same
numbers the node acts on: CLAUDE.md 48.2), and the share of time the safety
layer held it (`blocked`) or it had no route (`no_goal`). Then the session: the
checkpoint and settings it ran, the loop rate, the pose age, every pose_slip the
node logged, and whether this session's LiDAR recording exists and closed.

Writes the same as JSON beside the log, <log>.report.json, which is what a later
session compares a new model against.
"""

import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
from pose_slip import PoseSlipWatch                    # noqa: E402

NUM = rb"(-?[\d.]+(?:[eE][-+]?\d+)?)"
RX = re.compile(rb'"t":' + NUM + rb',.*?"phase":"(\w*)","mode":"(\w+)","x":' + NUM
                + rb',"y":' + NUM + rb',"yaw":' + NUM + rb',"v":' + NUM + rb',"w":' + NUM)
RS = re.compile(rb'"state":"(\w+)"')
RV = re.compile(rb'"vsrc":(?:"(\w+)"|null)')
RO = re.compile(rb'"oage":' + NUM)
RR = re.compile(rb'"rays":\[([^\]]*)\]')
RVA = re.compile(rb'"valid":\[([^\]]*)\]')
BAG_ROOT = "/mnt/ssd/bags"


def load(path):
    """Steps as arrays, and every non-step event, from a drive log."""
    cols = {k: [] for k in ("t", "x", "y", "yaw", "v", "w", "oage", "near")}
    txt = {k: [] for k in ("phase", "mode", "state", "vsrc")}
    events = []
    with open(path, "rb") as fh:
        for raw in fh:
            if b"\x00" in raw:                 # a power cut's tail (47.5)
                break
            if raw.startswith(b'{"type":"step"'):
                m = RX.search(raw)
                if not m:
                    continue
                for k, g in (("t", 1), ("x", 4), ("y", 5), ("yaw", 6), ("v", 7), ("w", 8)):
                    cols[k].append(float(m.group(g)))
                txt["phase"].append(m.group(2).decode())
                txt["mode"].append(m.group(3).decode())
                s, vs, o = RS.search(raw), RV.search(raw), RO.search(raw)
                txt["state"].append(s.group(1).decode() if s else "")
                txt["vsrc"].append((vs.group(1) or b"").decode() if vs else "")
                cols["oage"].append(float(o.group(1)) if o else float("nan"))
                rr, va = RR.search(raw), RVA.search(raw)
                near = 0
                if rr and va:
                    r = np.array(rr.group(1).split(b","), dtype=float)
                    ok = np.array(va.group(1).split(b","), dtype=float) > 0
                    near = int(((r < 0.35) & ok).sum())
                cols["near"].append(near)
            elif raw.startswith(b"{"):
                try:
                    events.append(json.loads(raw.replace(b"Infinity", b"1e9")))
                except ValueError:
                    pass
    d = {k: np.asarray(v, float) for k, v in cols.items()}
    d.update({k: np.asarray(v) for k, v in txt.items()})
    return d, events


def slip_trace(d):
    """The node's own pose_slip, replayed: accumulated metres at every step."""
    w, acc, prev = PoseSlipWatch(), np.zeros(len(d["t"])), None
    for i in range(len(d["t"])):
        w.feed_wheels(d["t"][i], d["v"][i], measured=(d["vsrc"][i] == "encoder"))
        p = (d["x"][i], d["y"][i], d["yaw"][i])
        if p != prev:
            prev = p
            age = d["oage"][i]
            w.feed_pose(d["t"][i] - (age if 0.0 <= age < 0.5 else 0.0), p[0], p[1])
        acc[i] = w.accumulated_m
    return acc


def legs_from(d, events, log_name, course_dir):
    """[(name, t0, t1, outcome)] from course files naming this log, else AUTO runs."""
    legs = []
    for p in sorted(glob.glob(os.path.join(course_dir, "*_*.json"))):
        try:
            with open(p) as f:
                c = json.load(f)
        except (OSError, ValueError):
            continue
        if c.get("drive_log") != log_name or "legs" not in c:
            continue
        for leg in c["legs"]:
            if leg.get("t_start") is not None and leg.get("t_end") is not None:
                legs.append((f"{c['course']}:{leg['spot']}", float(leg["t_start"]),
                             float(leg["t_end"]), leg.get("outcome", "?")))
    if legs:
        return legs, "course"
    auto = np.isin(d["mode"], ("AUTO", "EXPLORE"))
    i, n = 0, len(auto)
    arrived = [e["t"] for e in events if e.get("kind") == "arrived"]
    while i < n:
        if auto[i]:
            j = i
            while j + 1 < n and auto[j + 1]:
                j += 1
            t0, t1 = d["t"][i], d["t"][j]
            out = "arrived" if any(t0 <= a <= t1 + 0.2 for a in arrived) else "ended"
            legs.append((f"auto@{t0:.0f}s", t0, t1, out))
            i = j + 1
        else:
            i += 1
    return legs, "auto"


def leg_stats(d, acc, t0, t1):
    m = (d["t"] >= t0) & (d["t"] <= t1)
    if m.sum() < 2:
        return None
    dt = np.clip(np.diff(d["t"][m], prepend=d["t"][m][0]), 0, 0.2)
    rolled = float(np.sum(np.abs(d["v"][m]) * dt))
    turned = float(np.degrees(np.sum(np.abs(np.diff(np.unwrap(d["yaw"][m]))))))
    st = d["state"][m]
    return {"seconds": round(t1 - t0, 1), "rolled_m": round(rolled, 2),
            "deg_per_m": round(turned / rolled, 0) if rolled > 0.2 else None,
            "slip_max_m": round(float(acc[m].max()), 2),
            "blocked": round(float(np.mean(st == "blocked")), 3),
            "no_goal": round(float(np.mean(st == "no_goal")), 3)}


def recording_for(log_name, bag_root=BAG_ROOT):
    """This session's bag: the newest mid360_<stamp> at or before the log's stamp."""
    stamp = log_name.replace("drive_v3_", "").replace(".jsonl", "")
    bags = sorted(b for b in glob.glob(os.path.join(bag_root, "mid360_*"))
                  if os.path.basename(b).replace("mid360_", "") <= stamp)
    if not bags:
        return {"found": False}
    b = bags[-1]
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(b) for f in fs)
    return {"found": True, "path": b, "closed": os.path.exists(os.path.join(b, "metadata.yaml")),
            "mb": round(size / 1048576, 1)}


def report(path, course_dir=None, bag_root=BAG_ROOT, out=print):
    course_dir = course_dir or os.path.join(HERE, "logs", "courses")
    name = os.path.basename(path)
    d, events = load(path)
    if len(d["t"]) < 10:
        out(f"{name}: too few steps to score ({len(d['t'])})")
        return None
    cfg = next((e for e in events if e.get("kind") == "config"), {})
    acc = slip_trace(d)
    legs, source = legs_from(d, events, name, course_dir)
    res = {"log": name, "checkpoint": cfg.get("checkpoint"), "lidar_model": cfg.get("lidar_model"),
           "cmd_lead": cfg.get("cmd_lead"), "seconds": round(float(d["t"][-1] - d["t"][0]), 1),
           # steps over the whole run, not the median gap: the loop catches
           # up after a slow step, so the median gap reads fast (57.7 Hz on
           # the 2026-11-09 drive against 25092 steps in 502 s, 50 Hz)
           "loop_hz": round(float((len(d["t"]) - 1) / max(d["t"][-1] - d["t"][0], 1e-6)), 1),
           "pose_age_ms_median": (round(float(np.nanmedian(d["oage"])) * 1e3, 0)
                                  if np.isfinite(d["oage"]).any() else None),
           "legs_from": source, "legs": [],
           "pose_slip_events": [{k: e.get(k) for k in ("t", "action", "mode", "acc_m")}
                                for e in events if e.get("kind") == "pose_slip"],
           "recording": recording_for(name, bag_root)}
    out(f"{name}: {res['seconds']:.0f} s, checkpoint {res['checkpoint']}, "
        f"LiDAR {res['lidar_model']}, cmd_lead {res['cmd_lead']}")
    out(f"  loop {res['loop_hz']} Hz, pose age median {res['pose_age_ms_median']} ms, "
        f"legs from {source}")
    out(f"  {'leg':22s} {'outcome':9s} {'s':>6s} {'rolled':>7s} {'deg/m':>6s} "
        f"{'slip m':>7s} {'blocked':>8s} {'no_goal':>8s}")
    for leg_name, t0, t1, outcome in legs:
        s = leg_stats(d, acc, t0, t1)
        if s is None:
            continue
        s.update(leg=leg_name, outcome=outcome)
        res["legs"].append(s)
        out(f"  {leg_name:22s} {outcome:9s} {s['seconds']:6.1f} {s['rolled_m']:7.2f} "
            f"{'-' if s['deg_per_m'] is None else int(s['deg_per_m']):>6} "
            f"{s['slip_max_m']:7.2f} {100 * s['blocked']:7.1f}% {100 * s['no_goal']:7.1f}%")
    parked = (np.abs(d["v"]) < 0.003) & (np.abs(d["w"]) < 0.01)
    res["near_returns_parked_mean"] = round(float(d["near"][parked].mean()), 1) if parked.any() else None
    res["slip_max_m"] = round(float(acc.max()), 2)
    out(f"  worst pose-wheel slip {res['slip_max_m']} m (the node stops at 0.8); "
        f"{len(res['pose_slip_events'])} pose_slip events logged; near returns "
        f"under 0.35 m while parked, mean {res['near_returns_parked_mean']}")
    r = res["recording"]
    out("  recording: " + (f"{r['path']}, {r['mb']} MB, "
                           + ("closed" if r["closed"] else "NOT CLOSED: ros2 bag reindex")
                           if r["found"] else f"none found under {bag_root}"))
    with open(path + ".report.json", "w") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        path = argv[0]
    else:
        logs = sorted(glob.glob(os.path.join(HERE, "logs", "drive_v3_*.jsonl")))
        if not logs:
            print("no drive logs in logs/")
            return 1
        path = logs[-1]
    return 0 if report(path) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
