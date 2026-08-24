"""spot_check.py - is this patch of floor clear enough for a bench test?

    ./run_tank.sh                     # NO --drive. Let it sit ~15 s. Ctrl-C.
    /mnt/ssd/tank_venv/bin/python spot_check.py

THE INTERPRETER IS NOT OPTIONAL. The Jetson's login shell is a conda base
env whose `python3` has no numpy, so a bare `python3 spot_check.py` dies on
the import with a traceback and no hint. Every tool in this repo that touches
the cloud, the grid or a log wants the deployment venv.

Prints what the tank can actually see from where it is parked, as a nearest
return per 30 degree sector, and says whether the spot will contaminate a
heading test.

WHY THIS EXISTS. The open-floor 180 (CLAUDE.md 20.8) only measures the
heading loop if the policy is not ALSO steering around furniture - otherwise
avoidance and overshoot are mixed in one number and neither can be read.
"Is there enough space" is a judgement call by eye and a measurement by
sensor, and the sensor is the one that agrees with what the policy sees:
the tank does not care where the sofa is, it cares what the fan reads.

THE BARS, and one of them is anchored to real driving rather than chosen:

  >= 0.70 m   FINE. Measured: in drive_v3_2026-08-24_01-45-18 the first
              AUTO leg drove a straight line at 51 deg/m with the nearest
              return at 0.68-0.72 m. Clutter at that range did not disturb
              it.
  0.45-0.70   USABLE, but the policy will steer around it and some of the
              heading error you measure will be avoidance.
  < 0.45 m    MOVE. stop_distance is 0.30 m from the SENSOR, and during a
              pivot the rear corner sweeps SWEPT_RADIUS_M from the rotation
              centre, which sits 0.0575 m behind the sensor - so a reading
              under 0.27 m cannot be pivoted past at all, and one under 0.45
              will trip `blocked` partway round and strip the forward
              command mid-turn.

The REAR sectors are reported separately and held to a looser bar: they are
13 coarse wedges of 16.2 deg each, they sit outside the 200 deg live FOV, and
they read from memory rather than from a live return.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

# The Jetson's login shell is a conda base env with no numpy, so a bare
# `python3 <this>` dies on the import below with a traceback and no hint.
# Say what to run instead. A tool that is only ever used on the robot should
# not make its operator diagnose its own dependencies.
try:
    import numpy as np
except ModuleNotFoundError:                                  # noqa: F401
    import os as _os
    import sys as _sys
    _venv = "/mnt/ssd/tank_venv/bin/python"
    _me = _os.path.basename(_os.path.abspath(__file__))
    print(f"{_me}: numpy is missing from {_sys.executable}\n")
    print("This is almost certainly the wrong interpreter. Run:\n")
    if _os.path.exists(_venv):
        print(f"    {_venv} {_me} {' '.join(_sys.argv[1:])}".rstrip())
    else:
        print(f"    <your venv>/bin/python {_me}")
    print("\n(the deployment venv, the same one run_tank.sh uses)")
    raise SystemExit(2)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sim"))
import sensor_fan as FAN                                     # noqa: E402
import tank_spec_sim as S                                    # noqa: E402

FINE_M = 0.70
USABLE_M = 0.45
# the smallest reading a pivot can physically clear: the rear corner sweeps
# SWEPT_RADIUS_M about the rotation centre, and rays are cast from the sensor
# SENSOR_FORWARD_OFFSET_M ahead of it
PIVOT_FLOOR_M = S.SWEPT_RADIUS_M + FAN.SENSOR_FORWARD_OFFSET_M


def newest_log(log_dir: str) -> str:
    hits = sorted(glob.glob(os.path.join(log_dir, "drive_v3_*.jsonl")),
                  key=os.path.getmtime)
    if not hits:
        raise SystemExit(f"no drive_v3_*.jsonl in {log_dir}")
    return hits[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", nargs="?", default="")
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    ap.add_argument("--steps", type=int, default=100,
                    help="how many of the LAST steps to fold together. The "
                         "min over a second or two of scans, not one frame: "
                         "a thin object is grazed about one scan in four "
                         "(S.THIN_HIT_PROB), so a single frame under-reports "
                         "a chair leg by design.")
    a = ap.parse_args()
    path = a.log or newest_log(a.log_dir)

    rows, stat = [], None
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") == "step" and d.get("rays"):
                rows.append(d["rays"])
                stat = d
    if len(rows) < 10:
        raise SystemExit(f"{path}: only {len(rows)} scans, let it run longer")

    r = np.asarray(rows[-a.steps:], dtype=float).min(axis=0)
    ang = np.degrees(np.asarray(FAN.all_angles_rad()))
    fan = r[:FAN.N_FAN]
    fan_ang = ang[:FAN.N_FAN]
    rear = r[FAN.N_FAN:]

    print("=" * 66)
    print(f"{os.path.basename(path)}   last {min(a.steps, len(rows))} scans")
    print(f"parked at ({stat['x']:+.2f}, {stat['y']:+.2f}), "
          f"heading {math.degrees(stat['yaw']):+.0f} deg")
    print("=" * 66)
    print("\nNearest return per sector, 0 deg = straight ahead, + = left\n")
    for lo in range(-180, 180, 30):
        m = (fan_ang >= lo) & (fan_ang < lo + 30)
        if not m.any():
            continue
        v = float(fan[m].min())
        flag = "" if v >= FINE_M else ("  <- close" if v >= USABLE_M
                                       else "  <- TOO CLOSE")
        print(f"   {lo:+4d} to {lo + 30:+4d}   {v:4.2f} m  "
              f"{'#' * int(min(v, 3.0) * 12)}{flag}")
    print(f"\n   rear sectors (coarse, from memory)   nearest "
          f"{float(rear.min()):4.2f} m")

    worst = float(fan.min())
    print()
    if worst >= FINE_M:
        print(f"-> GOOD SPOT. Nearest anything in the fan is {worst:.2f} m, at "
              f"or beyond the {FINE_M:.2f} m")
        print(f"   that measurably did not disturb straight-line driving. Run "
              f"the 180 here.")
    elif worst >= USABLE_M:
        print(f"-> USABLE BUT NOT CLEAN. Nearest is {worst:.2f} m. The tank "
              f"will steer around it,")
        print(f"   so some of the heading error you measure will be avoidance "
              f"rather than")
        print(f"   overshoot. Move it if you can; if you cannot, say so when "
              f"you read the result.")
    else:
        print(f"-> MOVE IT. Nearest is {worst:.2f} m. stop_distance is "
              f"{0.30:.2f} m from the sensor,")
        print(f"   so `blocked` will fire partway through the turn and strip "
              f"the forward")
        print(f"   command mid-manoeuvre, and anything under "
              f"{PIVOT_FLOOR_M:.2f} m cannot be pivoted past")
        print(f"   at all. The number you get will not be a heading "
              f"measurement.")
    print()
    print("The goal only has to be BEHIND the tank, not far. A goal 1.2 m back "
          "demands")
    print("the same 180 deg of heading change as one 2 m back and needs much "
          "less floor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
