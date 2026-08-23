"""test_notebook.py - the training notebook is valid JSON AND valid Python.

Added 2026-08-22 after an IndentationError shipped in Tank_Train.ipynb: an
`assert` with a two-line message and no parentheses, so the second line parsed
as a statement at the wrong indent. The notebook was checked for JSON validity
and that passed, which proves nothing about the code inside the cells.

    python3 tests/test_notebook.py

Checks:
  1. every code cell compiles as Python (IPython magics and shell escapes are
     replaced by `pass` AT THE SAME INDENT - replacing them at column 0 breaks
     any `!cmd` inside an `if`, which is a bug this test made once already)
  2. every script the notebook invokes exists in the repo
  3. no cell carries stale saved output, which is how last session's numbers
     get read as this run's
"""

import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(HERE, "Tank_Train.ipynb")


def cells(nb, kind="code"):
    return [(i, c) for i, c in enumerate(nb["cells"]) if c["cell_type"] == kind]


def as_python(src: str) -> str:
    """Strip IPython magics and shell escapes, preserving indentation."""
    out = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith(("!", "%")):
            out.append(" " * (len(line) - len(s)) + "pass")
        else:
            out.append(line)
    return "\n".join(out)


def main() -> int:
    fails = []

    def check(name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if detail:
            print(f"          {detail}")
        if not ok:
            fails.append(name)

    if not os.path.isfile(NB):
        print(f"no notebook at {NB}")
        return 1
    with open(NB, encoding="utf-8") as f:
        nb = json.load(f)
    check("notebook is valid JSON", True, f"{len(nb['cells'])} cells")

    # 1. every code cell parses
    bad = []
    for i, c in cells(nb):
        try:
            ast.parse(as_python("".join(c["source"])))
        except SyntaxError as e:
            bad.append(f"cell {i}: {e.msg} (line {e.lineno})")
    check("every code cell compiles as Python", not bad, "; ".join(bad))

    # 2. the scripts it runs exist
    named, missing = set(), []
    for _, c in cells(nb):
        src = "".join(c["source"])
        named |= set(re.findall(r"\{REPO\}/([A-Za-z0-9_./]+\.py)", src))
        named |= set(re.findall(r'"([A-Za-z0-9_./]+\.py)"', src))
    for p in sorted(named):
        if not os.path.isfile(os.path.join(HERE, p)):
            missing.append(p)
    check("every script the notebook invokes exists", not missing,
          f"{len(named)} referenced" + (f"; MISSING {missing}" if missing else ""))

    # 3. no stale saved output
    stale = [i for i, c in cells(nb) if c.get("outputs")]
    check("no cell carries saved output", not stale,
          f"cells {stale} still hold output from a previous session"
          if stale else "")

    print("\n" + ("ALL CHECKS PASSED" if not fails
                  else f"{len(fails)} FAILED: {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
