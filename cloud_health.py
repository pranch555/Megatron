#!/usr/bin/env python3
"""cloud_health.py - is the point cloud resetting, and is the estimator drifting?

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python cloud_health.py            # newest drive log
    /mnt/ssd/tank_venv/bin/python cloud_health.py logs/drive_v3_....jsonl

WHY THIS EXISTS. "The console drops all the points and rescans the area" has
one visible symptom and several possible causes, and they are only
distinguishable by counters that were already being logged and never read.

WHAT A RESET ACTUALLY IS. The cloud wire has an ADD stream and a DEAD list and
no MODIFY. Retiring a voxel leaves a dead slot; when dead slots reach
`DEAD_COMPACT_FRAC` of the array the map COMPACTS, which renumbers slots and
bumps the EPOCH, and an epoch bump invalidates every browser's cursor so the
whole room is resent. That resend is what an operator watches refill.

So a reset is never the display's fault. It means something retired a large
number of voxels, and this prints what.

THE SIGNATURE TO LOOK FOR, measured against the real class:

    stable room, healthy pose     carved ~0/s, dead 0, epoch never moves
    pose drifting 5 cm/s          the same wall repainted at slightly wrong
                                  positions: a 34k-voxel room smears to 268k,
                                  carves 386k, and the epoch bumps every 15 s

A high CARVE RATE with the tank barely moving is the tell. The carve only
retires a voxel when a ray demonstrably passes through it, so a room that is
not changing cannot carve - unless the pose it is being measured from is
wrong.

IT HAS NO VERDICT ABOUT THE CAUSE, on purpose. CLAUDE.md 19.3: three
instrumented tests in a row disagreed with the operator about the near field,
and the tool that got the answer printed the distribution and let a human look
at it. This says WHAT the counters did and names what would produce it.
"""
from __future__ import annotations

import glob
import json
import os
import sys


def main() -> int:
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        found = sorted(glob.glob(os.path.join(here, "logs", "drive_v3_*.jsonl")),
                       key=os.path.getmtime)
        if not found:
            print("no logs/drive_v3_*.jsonl found; pass one as an argument")
            return 2
        path = found[-1]
    print(f"{os.path.basename(path)}\n")

    cloud, diverged, config = [], 0, None
    for line in open(path, errors="replace"):
        if '"kind":"cloud"' in line:
            try:
                cloud.append(json.loads(line))
            except ValueError:
                pass
        elif '"kind":"diverged"' in line:
            diverged += 1
        elif config is None and '"kind":"config"' in line:
            try:
                config = json.loads(line)
            except ValueError:
                pass

    if not cloud:
        print("  no cloud events. Either the layer is off (--no-cloud) or "
              "this log predates it.")
        return 1

    a, b = cloud[0], cloud[-1]
    dur = max(b.get("t", 0.0) - a.get("t", 0.0), 1e-6)
    carved = b.get("carved", 0) - a.get("carved", 0)
    scans = b.get("scans", 0) - a.get("scans", 0)

    print(f"  {dur:.0f} s of log, {scans} scans folded\n")
    print(f"  voxels        {a.get('vox', 0):>8} -> {b.get('vox', 0):<8}"
          f"  cap {b.get('cap', 0)}")
    print(f"  slots         {a.get('slots', 0):>8} -> {b.get('slots', 0)}")
    print(f"  dead now      {b.get('dead', 0):>8}")
    print(f"  CARVED        {carved:>8}   = {carved / dur:.0f} voxels/s")

    # The epoch is only in logs taken after 2026-09-04. Fall back to the
    # `dead` sawtooth, which is the same event seen from outside: a
    # compaction sets dead back to zero.
    eps = [c["epoch"] for c in cloud if "epoch" in c]
    if eps:
        bumps = eps[-1] - eps[0]
        print(f"  RESETS        {bumps:>8}   (epoch {eps[0]} -> {eps[-1]})")
    else:
        drops = sum(1 for x, y in zip(cloud, cloud[1:])
                    if y.get("dead", 0) < x.get("dead", 0) * 0.5
                    and x.get("dead", 0) > 100)
        bumps = drops
        print(f"  RESETS        {drops:>8}   (inferred from the dead-slot "
              "sawtooth; this log predates the epoch field)")
    if bumps:
        print(f"                one every {dur / bumps:.0f} s, each resending "
              f"the whole {b.get('vox', 0)}-voxel room")
    if diverged:
        print(f"  DIVERGED      {diverged:>8}   safety-layer localisation "
              "trips")

    print()
    rate = carved / dur
    if bumps == 0 and rate < 50:
        print("  Healthy. Nothing is being retired in quantity and the "
              "console is never told to start over.")
    else:
        print("  Something is retiring voxels in quantity. The carve only "
              "fires when a ray")
        print("  demonstrably passes THROUGH a voxel, so a room that is not "
              "changing cannot")
        print("  carve - unless the pose it is measured from is moving when "
              "the tank is not.")
        print()
        print("  Read it against the room: a 6 x 5 m room is about 34 000 "
              "voxels at 4 cm.")
        print(f"  This one reached {b.get('vox', 0)}. Several times the room "
              "means the same wall")
        print("  is being painted at several positions, which is a drifting "
              "estimator.")
        print()
        print("  Next: check the LiDAR mount (CLAUDE.md 19.5b and 20.14 - it "
              "has come loose")
        print("  twice and threadlock was never applied), then "
              "dump_near_field.py, whose")
        print("  residual floor tilt is the direct read: 0.03-0.19 deg firm, "
              "1.16-3.78 deg loose.")
    if config:
        print(f"\n  this drive: checkpoint "
              f"{os.path.basename(str(config.get('checkpoint', '?')))}, "
              f"camera {config.get('camera') or 'off'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
