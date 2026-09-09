"""stall_watch: does it fire on the real wedge, and stay quiet on honest driving?

CLAUDE.md 16.12: a safety check that false-alarms is worse than no check,
because people learn to ignore it. Every group here asserts BOTH directions.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stall_watch import Escape, StallWatch, REAR_CLEAR_M   # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


print("== 1. honest driving never trips it ==")
w = StallWatch()
t, geo, fired = 0.0, 6.0, False
while t < 60.0:                      # a full minute of steady approach
    geo = max(0.0, geo - 0.10 * 0.02)          # V_MAX-ish, 0.1 m/s of gain
    fired |= w.update(t, geo, wants_to_move=True)
    t += 0.02
check("60 s of steady progress is not a stall", not fired, f"geo {geo:.2f}")

print("\n== 2. a SLOW but real pass still counts as progress ==")
w = StallWatch()
t, geo, fired = 0.0, 6.0, False
while t < 60.0:                      # V_MIN-ish crawl through a doorway
    geo = max(0.0, geo - 0.05 * 0.02)
    fired |= w.update(t, geo, wants_to_move=True)
    t += 0.02
check("a 0.05 m/s crawl is not a stall", not fired,
      "0.15 m of geodesic takes 3.0 s against an 8 s window")

print("\n== 3. the measured wedge DOES trip it ==")
# drive_v3_2026-08-24_02-20-43: rotating hard, geodesic flat, not in contact
w = StallWatch()
t, fired_at = 0.0, None
while t < 30.0:
    # rotate at 1.5 rad/s and jitter the geodesic by a few cm, as the real
    # replans did, without ever actually falling
    geo = 3.4 + 0.04 * math.sin(t)
    if w.update(t, geo, wants_to_move=True) and fired_at is None:
        fired_at = t
    t += 0.02
check("flat geodesic while turning hard IS a stall", fired_at is not None,
      f"fired at t = {fired_at:.1f} s" if fired_at else "never fired")
check("and it fires on the window, not later", fired_at is not None
      and abs(fired_at - w.window_s) < 0.5,
      f"{fired_at:.2f} s against a {w.window_s} s window" if fired_at else "-")
check("map jitter alone cannot look like progress", fired_at is not None,
      "the 0.04 m wobble is under the 0.15 m progress_m threshold by design")

print("\n== 4. a tank that is NOT trying is not accused ==")
w = StallWatch()
fired = False
for i in range(3000):                # 60 s with no goal at all
    fired |= w.update(i * 0.02, 3.4, wants_to_move=False)
check("no goal is not a stall", not fired,
      "IDLE, ESTOP and an arrived goal all sit here")
w = StallWatch()
fired = False
for i in range(3000):                # a goal that was NEVER routable
    fired |= w.update(i * 0.02, float("inf"), wants_to_move=True)
check("a goal that was never routable is not a stall", not fired,
      "unreachable is a different fault, already reported and stopped, and "
      "backing up blindly would not help it")
w = StallWatch()
fired_at = None
for i in range(3000):                # routable, THEN the route vanishes
    g = 3.4 if i < 100 else float("inf")
    if w.update(i * 0.02, g, wants_to_move=True) and fired_at is None:
        fired_at = i * 0.02
check("a route that EXISTED and then vanished IS a stall",
      fired_at is not None,
      f"fired at {fired_at:.1f} s - this is the case the first version "
      f"skipped, and it is 41% of the AUTO steps in the measured wedge"
      if fired_at else "never fired")

print("\n== 5. recovery clears it ==")
w = StallWatch()
for i in range(600):
    w.update(i * 0.02, 3.4, wants_to_move=True)
was = w.stalled
for i in range(600, 900):
    w.update(i * 0.02, 3.0, wants_to_move=True)        # 0.4 m of real gain
check("stalls, then un-stalls once the geodesic falls again",
      was and not w.stalled)

print("\n== 6. the escape is bounded in BOTH distance and time ==")
e = Escape()
e.begin(0.0, (0.0, 0.0, 0.0))
seen, t, pose = [], 0.0, [0.0, 0.0, 0.0]
while e.active and t < 30.0:
    v, om, ph = e.step(t, tuple(pose))
    seen.append(ph)
    pose[0] += v * 0.02
    pose[2] += om * 0.02
    t += 0.02
check("it terminates", not e.active, f"after {t:.1f} s")
check("it backs off then turns",
      "escape_back" in seen and "escape_turn" in seen)
check("the reverse stays under the swept radius",
      abs(pose[0]) <= e.dist_m + 0.02,
      f"backed {abs(pose[0]):.3f} m, limit {e.dist_m} m - so a lying rear "
      f"map means a touch, not a crash")
check("and it turns the commanded amount",
      abs(abs(pose[2]) - e.turn_rad) < 0.05,
      f"{math.degrees(abs(pose[2])):.0f} deg")

print("\n== 7. a stuck escape still terminates ==")
e = Escape()
e.begin(0.0, (0.0, 0.0, 0.0))
t = 0.0
while e.active and t < 30.0:         # pose never changes: wheels spinning
    e.step(t, (0.0, 0.0, 0.0))
    t += 0.02
check("a tank that cannot move gives up on the deadline", not e.active,
      f"{t:.1f} s against max_s {e.max_s}")

print("\n== 8. a VALID rear return cancels the reverse ==")
e = Escape()
e.begin(0.0, (0.0, 0.0, 0.0), rear_m=[3.0, 0.30, 3.0],
        rear_valid=[1.0, 1.0, 1.0])
check("something real behind means pivot, do not reverse", e.phase == "turn",
      f"0.30 m < REAR_CLEAR_M {REAR_CLEAR_M}")
e = Escape()
e.begin(0.0, (0.0, 0.0, 0.0), rear_m=[3.0, 0.30, 3.0],
        rear_valid=[0.0, 0.0, 0.0])
check("but an INVALID close reading does not", e.phase == "back",
      "the rear returns to unknown seconds after the tank stops looking, so "
      "refusing on unknown would mean never escaping at all")
e = Escape()
e.begin(0.0, (0.0, 0.0, 0.0), rear_m=[3.0, 3.0, 3.0],
        rear_valid=[1.0, 1.0, 1.0])
check("a clear rear reverses normally", e.phase == "back")

print("\n== 9. REPLAY: the real drives, through the real watcher ==")
# CLAUDE.md 15.8's pattern - tie the threshold to measured data, not to an
# argument. The first version of this detector scored ZERO on the wedge
# below, which is how the `wants_to_move` gate was found.
import json
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def replay(name):
    path = os.path.join(HERE, "logs", name)
    if not os.path.exists(path):
        return None
    # A CLONE HAS THE FILE AND NOT THE CONTENT. logs/*.jsonl go through git
    # LFS, and the Colab notebook clones with GIT_LFS_SKIP_SMUDGE=1 on
    # purpose - these logs are 1.3 GB and a training run does not need them.
    # So `exists` is True and the file is a 128-byte pointer, which reaches
    # json.loads as `version https://git-lfs.github.com/spec/v1` and raises.
    # Found 2026-09-08 when a fresh Colab clone failed this suite and gated
    # the whole training run shut. Absent and un-fetched are the same
    # question to this test, so they take the same answer: SKIP.
    with open(path, "rb") as _f:
        if _f.read(42).startswith(b"version https://git-lfs.github.com/spec"):
            return None
    wa, fires = StallWatch(), []
    for ln in open(path):
        d = json.loads(ln)
        if d.get("type") != "step" or d.get("mode") not in ("AUTO", "EXPLORE"):
            continue
        geo = d.get("geo")
        geo = float("inf") if geo is None else float(geo)
        if wa.update(d["t"], geo,
                     wants_to_move=d.get("phase") not in ("arrived", "idle",
                                                          "estop")):
            fires.append(round(d["t"], 1))
            wa.reset()               # the node's escape does this
    return fires


_wedged = replay("drive_v3_2026-08-24_02-20-43.jsonl")
_ok = replay("drive_v3_2026-08-24_01-45-18.jsonl")
if _wedged is None or _ok is None:
    print("  SKIP  drive logs not present (git-lfs not fetched)")
else:
    check("the drive that wedged for 53 s is caught", len(_wedged) >= 3,
          f"{len(_wedged)} stalls, first {_wedged[0]} s. The tank sat at "
          f"(-2.4,+1.9) from t=69 s rotating 1103 deg; 4 of these fire "
          f"there")
    check("and the drive that mostly worked is not spammed", len(_ok) <= 2,
          f"{len(_ok)} stalls in 119 s - it fires once, near the end, "
          f"which is where the operator reported it starting to overturn")
    check("so the two are actually discriminated",
          len(_wedged) >= 2 * max(len(_ok), 1),
          f"{len(_wedged)} against {len(_ok)}")

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
