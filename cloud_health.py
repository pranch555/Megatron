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

CARVE RATE IS NOT A FAULT SIGNAL, and an earlier version of this file said it
was. That claim - "a room that is not changing cannot carve" - is FALSE, and
it sent one session looking at a LiDAR mount that was fine. Measured against
the real class, a parked tank in a room that never changes:

    identical rays every scan, no noise         0 voxels/s carved
    identical rays, 1.45 cm range noise        63
    RESAMPLED rays every scan, no noise       706
    resampled rays + 1.45 cm noise           1277      <- a real LiDAR

A spinning sensor does not put its beams in the same places twice, so the
nearest return in an angular bin moves between scans and voxels are carved and
re-observed continuously. **Four figures a second is normal.**

WHAT IS ACTUALLY A DRIFT SIGNAL is the VOXEL COUNT against the size of the
room. A 6 x 5 m room is about 34 000 voxels at 4 cm. Several times that means
the same wall is being painted at several positions, which is the estimator
moving; `cloud_map.MAX_VOXELS` makes the same argument for its own cap.
`diverged` trips are the other half of it.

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
    vox = b.get("vox", 0)
    print(f"  carve rate {rate:.0f}/s is "
          + ("NORMAL - a spinning sensor resamples, so hundreds to a couple "
             "of thousand"
             if rate < 4000 else
             "HIGH even for a resampling sensor (normal is under ~2000)"))
    print("  a second is what a static room does. It is not a fault signal.")
    print()
    if vox > 120000:
        print(f"  VOXELS {vox} against about 34 000 for a 6 x 5 m room. "
              "Several times the")
        print("  room means the same wall painted at several positions, "
              "which IS a drifting")
        print("  estimator. Check `diverged` above, then the LiDAR mount "
              "(CLAUDE.md 19.5b,")
        print("  20.14), then dump_near_field.py - residual floor tilt reads "
              "0.03-0.19 deg")
        print("  firm and 1.16-3.78 deg loose.")
    else:
        print(f"  VOXELS {vox} is in range for a room this size, so the "
              "estimator is placing")
        print("  the walls consistently. No drift indicated.")
    print()
    if bumps:
        print(f"  The {bumps} RESETS are compaction: carve churn retires "
              "slots, and at")
        print("  DEAD_COMPACT_MIN the map compacts, renumbers and bumps the "
              "epoch, which")
        print("  makes every browser redownload the room. Churn is inherent, "
              "so this is")
        print("  bounded rather than eliminated - if it is frequent on a "
              "large map, that")
        print("  is the constant to look at, not the sensor.")
    else:
        print("  No resets: no client was ever told to start over.")
    if config:
        print(f"\n  this drive: checkpoint "
              f"{os.path.basename(str(config.get('checkpoint', '?')))}, "
              f"camera {config.get('camera') or 'off'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
