"""FLOWCHART.md stays true to the code, and the check that says so can fail.

The generated half of FLOWCHART.md is rebuilt from the code by
tools/flowchart.py; the hand-written half is prose. Both drift in different
ways, so both are checked:

  1. the generated half is current (regenerating changes nothing)
  2. every .py file parses - four bench scripts sat unrunnable for six weeks
     because nothing ever compiled them
  3. every source file belongs to a subsystem, so a new file forces a
     decision about where it sits on the chart
  4. every file the HAND-WRITTEN half names still exists, so a rename or a
     deletion cannot leave the prose pointing at nothing
  5. the checker FAILS on each kind of drift (CLAUDE.md 16.12: a check that
     cannot fail is decoration), against a throwaway repo in a temp dir
"""
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import flowchart as F   # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


print("== 1-3. the real repo ==")
src, deps, what, broken, data_refs = F.scan(ROOT)
check("every .py file parses", not broken, "; ".join(broken) or f"{len(src)} files")
unassigned = [r for r in src if F.group_of(r) is None]
check("every source file belongs to a subsystem", not unassigned,
      ("add to SUBSYSTEMS in tools/flowchart.py: " + ", ".join(unassigned))
      if unassigned else f"{len(src)} files")
chart = open(os.path.join(ROOT, F.CHART), encoding="utf-8").read()
fresh = F.splice(chart, F.render(src, deps, what, data_refs))
check("the generated half of FLOWCHART.md is current", fresh == chart,
      "" if fresh == chart else "run: python3 tools/flowchart.py")

print("\n== 4. the hand-written half names only files that exist ==")
hand = chart.split(F.BEGIN)[0]
named = set(re.findall(r"`([\w./-]+\.(?:py|sh|js|html|css|json|ipynb|md))`", hand))
named = {n for n in named if not n.startswith("/")}   # absolute = outside the repo
missing = []
for n in sorted(named):
    if os.path.exists(os.path.join(ROOT, n)):
        continue
    hits = [r for r in src if r == n or r.endswith("/" + n)]
    if not hits and not os.path.exists(os.path.join(ROOT, os.path.basename(n))):
        missing.append(n)
check(f"all {len(named)} files named in the prose exist", not missing,
      ", ".join(missing))

print("\n== 5. the checker fails on each kind of drift ==")
tmp = tempfile.mkdtemp(prefix="flowchart_test_")
try:
    os.makedirs(os.path.join(tmp, "tools"))
    shutil.copy(os.path.join(ROOT, "tools", "flowchart.py"), os.path.join(tmp, "tools"))
    with open(os.path.join(tmp, "safety.py"), "w") as fh:
        fh.write('"""Safety layer."""\nimport sensor_fan\n')
    with open(os.path.join(tmp, "sensor_fan.py"), "w") as fh:
        fh.write('"""The ray fan."""\n')
    with open(os.path.join(tmp, F.CHART), "w") as fh:
        fh.write("# chart\n\n" + F.BEGIN + "\n" + F.END + "\n")

    check("a fresh chart is reported stale until generated",
          F.main(["--check", "--root", tmp]) == 1)
    check("generating it succeeds", F.main(["--root", tmp]) == 0)
    check("then --check passes", F.main(["--check", "--root", tmp]) == 0)
    got = open(os.path.join(tmp, F.CHART)).read()
    check("the import safety -> sensor_fan is drawn",
          "n_safety_py --> n_sensor_fan_py" in got)

    with open(os.path.join(tmp, "safety.py"), "a") as fh:
        fh.write("import math\n")            # no local change: still current
    check("a change that moves no link leaves it current",
          F.main(["--check", "--root", tmp]) == 0)

    os.remove(os.path.join(tmp, "sensor_fan.py"))
    with open(os.path.join(tmp, "safety.py"), "w") as fh:
        fh.write('"""Safety layer."""\n')
    check("removing a file and its import makes it stale",
          F.main(["--check", "--root", tmp]) == 1)
    F.main(["--root", tmp])

    with open(os.path.join(tmp, "brand_new_thing.py"), "w") as fh:
        fh.write('"""Nobody has decided where this goes."""\n')
    check("a file in no subsystem fails the check",
          F.main(["--check", "--root", tmp]) == 1)
    os.remove(os.path.join(tmp, "brand_new_thing.py"))

    with open(os.path.join(tmp, "motor_spin_test.py"), "w") as fh:
        fh.write("from motor_bridge import (\nfrom motor_bridge import x\n    y)\n")
    check("a file that does not parse fails the check (the 2026-09-03 edit)",
          F.main(["--check", "--root", tmp]) == 1)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
