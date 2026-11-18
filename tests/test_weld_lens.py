"""weld_orbit_run's liquid lens: the lap sets the focus recorded with the aim.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_weld_lens.py

The lap never drove the liquid lens until 2026-11-18: closing lens_view.py
(which the lap needs, for the camera) switches the lens driver off, so every
lap picture was at the lens's blurred rest focus. `start_lens` wakes it at
the code lens_view's autofocus found at the recorded circle, `keep_lens`
wakes it again if it drops asleep mid-lap, and `apply_aim` takes the code
from weld_aim.json. Fake lens objects with liquid_lens.LiquidLens's
interface; no I2C, no camera, no AMR.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import liquid_lens as LL                                      # noqa: E402
import weld_orbit_run as R                                    # noqa: E402

fails = []
n_checks = [0]


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


class FakeLens:
    """LiquidLens's interface: start(code) -> bool, stop(), close(), awake()."""

    def __init__(self, start_ok=True, start_raises=None, awake_seq=(True,),
                 awake_raises=None, bus_no=1):
        self.start_ok = start_ok
        self.start_raises = start_raises
        self.awake_seq = list(awake_seq)
        self.awake_raises = awake_raises
        self.bus_no = bus_no
        self.code = None
        self.starts = []
        self.stopped = 0
        self.closed = 0

    def start(self, code=LL.START_CODE):
        self.starts.append(code)
        if self.start_raises is not None:
            raise self.start_raises
        if self.start_ok:
            self.code = code
        return self.start_ok

    def stop(self):
        self.stopped += 1

    def close(self):
        self.closed += 1

    def awake(self):
        if self.awake_raises is not None:
            raise self.awake_raises
        return self.awake_seq.pop(0) if len(self.awake_seq) > 1 else self.awake_seq[0]


BUSES = [1, 7]

# ==========================================================================
print("== 1. start_lens: the lap's focus, or a loud reason why not ==")
called = []


def finder_never():
    called.append(1)
    return FakeLens()


lens, note = R.start_lens(None, BUSES, finder=finder_never)
check("no focus code: no lens, the finder is never called",
      lens is None and not called, f"called {len(called)}")
check("... and the note says the pictures will be blurred and how to get a code",
      "blur" in note.lower() and "lens_view" in note and "--lens-code" in note,
      note[:90])

lens, note = R.start_lens(455, BUSES, finder=lambda: None)
check("no driver answers: no lens, and the note names the I2C buses and the "
      "cable pins", lens is None and "1, 7" in note and "pin 1" in note
      and "pin 27" in note and "pin 28" in note, note[:120])


def finder_raises():
    raise OSError("no I2C bus 1: [Errno 2]")


try:
    lens, note = R.start_lens(455, BUSES, finder=finder_raises)
    raised = None
except Exception as exc:  # noqa: BLE001
    lens, note, raised = None, "", exc
check("a finder that raises: no lens and a note, never an exception",
      raised is None and lens is None and "Errno 2" in note,
      repr(raised) if raised else note[:90])

fl = FakeLens(start_raises=LL.LensWontWake("the board resets when woken"))
lens, note = R.start_lens(455, BUSES, finder=lambda: fl)
check("a driver that will not stay awake: no lens, the bus closed, the reason "
      "in the note", lens is None and fl.closed == 1 and "resets" in note,
      f"closed {fl.closed}: {note[:80]}")

fl = FakeLens(start_ok=False)
lens, note = R.start_lens(455, BUSES, finder=lambda: fl)
check("a code that never reads back: no lens, the outputs switched off and "
      "the bus closed", lens is None and fl.stopped == 1 and fl.closed == 1
      and "455" in note, f"stopped {fl.stopped} closed {fl.closed}: {note[:80]}")

fl = FakeLens(bus_no=1)
lens, note = R.start_lens(455.0, BUSES, finder=lambda: fl)
check("the happy path: the lens back, started ONCE with the int code",
      lens is fl and fl.starts == [455] and isinstance(fl.starts[0], int),
      f"starts {fl.starts}")
check("... and the note gives the code and its volts (liquid_lens.code_volts)",
      "455" in note and f"{LL.code_volts(455):.2f} V" in note, note)

# ==========================================================================
print("\n== 2. keep_lens: woken again if it drops asleep mid-lap ==")
logs = []
fl = FakeLens(awake_seq=(True,))
ok = R.keep_lens(fl, 455, log=logs.append)
check("an awake lens: True, nothing written, nothing logged",
      ok is True and fl.starts == [] and not logs, f"starts {fl.starts}")

logs = []
fl = FakeLens(awake_seq=(False,))
ok = R.keep_lens(fl, 455, log=logs.append)
check("an asleep lens: started again ONCE at the lap's code, True, and the "
      "operator is told", ok is True and fl.starts == [455] and len(logs) == 1
      and "asleep" in logs[0], f"starts {fl.starts}, logs {logs}")

logs = []
fl = FakeLens(awake_seq=(False,), start_ok=False)
ok = R.keep_lens(fl, 455, log=logs.append)
check("an asleep lens that will not start: False, and the log says FAILED",
      ok is False and fl.starts == [455] and logs and "FAILED" in logs[0],
      f"{ok} {logs}")

logs = []
fl = FakeLens(awake_raises=OSError("[Errno 121] Remote I/O error"))
try:
    ok = R.keep_lens(fl, 455, log=logs.append)
    raised = None
except Exception as exc:  # noqa: BLE001
    ok, raised = None, exc
check("a lens whose read raises OSError: False, never an exception",
      raised is None and ok is False and logs, repr(raised) if raised else str(logs))

# ==========================================================================
print("\n== 3. apply_aim: the lap takes the focus code from weld_aim.json ==")
REPO_AIM = os.path.join(os.path.dirname(HERE), "weld_aim.json")
with open(REPO_AIM, "r", encoding="utf-8") as f:
    AIM = json.load(f)


def aim_args(aim_path, lens_code=None):
    """The attributes apply_aim reads and writes, as main() leaves them."""
    return argparse.Namespace(
        weld=None, weld_ahead=None, weld_left=None, weld_right=None,
        weld_z=None, radius_m=None, focus_explicit=False, direction="ccw",
        direction_explicit=False, zone_side=None, exposure_us=8000.0,
        gain_db=40.0, exposure_explicit=True, no_aim=False, aim=aim_path,
        lens_code=lens_code)


tmp = tempfile.mkdtemp(prefix="weld_lens_")
with_code = os.path.join(tmp, "with_code.json")
without = os.path.join(tmp, "without.json")
with open(with_code, "w", encoding="utf-8") as f:
    json.dump(dict(AIM, lens_code=455), f)
with open(without, "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in AIM.items() if k != "lens_code"}, f)

logs = []
a = aim_args(with_code)
R.apply_aim(a, log=logs.append)
check("no --lens-code: the recorded code 455 becomes the lap's",
      a.lens_code == 455 and isinstance(a.lens_code, int), f"{a.lens_code!r}")
check("... and the aim line says so", any("lens code 455" in s for s in logs),
      logs[-1][:120] if logs else "nothing logged")
a = aim_args(with_code, lens_code=300)
R.apply_aim(a, log=lambda *_: None)
check("--lens-code 300 given: it wins over the recorded 455",
      a.lens_code == 300, f"{a.lens_code!r}")
a = aim_args(without)
R.apply_aim(a, log=lambda *_: None)
check("an aim recorded before the lens code was saved: stays None (the lap "
      "then says the pictures will be blurred)", a.lens_code is None,
      f"{a.lens_code!r}")
check("... and the rest of the aim still applies (circle and side)",
      a.radius_m == AIM["radius_m"] and a.direction == "cw",
      f"radius {a.radius_m} direction {a.direction}")

# ==========================================================================
print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed")
if fails:
    print("FAILED:")
    for f in fails:
        print(f"  {f}")
    sys.exit(1)
print("ALL CHECKS PASSED")
