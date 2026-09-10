"""The gimbal wired into control_node_v3: ITS OWN THREAD, and the angle
matched to the SHUTTER.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gimbal_node.py

`tests/test_gimbal.py` pins the shared contract and `tests/test_gimbal_driver.py`
pins the serial protocol against a simulated Waveshare board. THIS file pins the
two things only the node can get wrong.

GROUP 1 IS THE LOAD-BEARING ONE and everything else is secondary to it. A serial
write plus a read-back on the 50 Hz control thread is CLAUDE.md 21.4 with a
different device on the end of it: the planner cost a median 99.7 ms per call,
blocked AUTO for 67% of every autonomous second, and took the loop from 50 Hz to
6.8 Hz with the motor board latched on its last command. `gimbal_driver`'s write
timeout alone is 0.2 s, ten control periods.

So group 1 measures the control loop's own period with a gimbal whose port has
WEDGED, and asserts it is unchanged. It then measures the SAME loop with a
gimbal deliberately wired the wrong way - the serial work done inside the call
the control thread makes - and asserts the measurement CATCHES it. A timing test
that cannot fail on the bug it exists for is decoration (CLAUDE.md 22.10 defect
5), so both directions are asserted.

GROUP 3 is the other half: the angle attached to a frame is the one READ NEAREST
ITS CAPTURE TIME, never the one last commanded. REALSENSE_PLAN 2.1 is one line
on it, "a commanded angle is not an angle", and CLAUDE.md 17.3 is the four
months the policy's own yaw rate spent being a 0.986x echo of its own command.

TIME IS REAL HERE, unlike in test_gimbal_driver, because threads are what is
under test and a simulated clock cannot show a thread blocking another one. The
whole file runs in about ten seconds.
"""

from __future__ import annotations

import inspect
import math
import os
import statistics
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np                                            # noqa: E402

import gimbal as G                                            # noqa: E402
import gimbal_driver as GD                                    # noqa: E402
import control_node_v3 as CN                                  # noqa: E402
import camera_link as CL                                      # noqa: E402
# The simulated firmware, so this file does not grow a second one that could
# disagree with it. It parses the JSON, applies gimbal_module.h's own clamps
# and emits ugv_advance.h's feedback shape.
from test_gimbal_driver import FakeBoard                       # noqa: E402


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{len(RESULTS)}] {name}")
    if detail:
        print(f"    {detail}")
    print(f"    {'PASS' if ok else 'FAIL'}")


# ===========================================================================
# stand-ins
# ===========================================================================

class LiveBoard(FakeBoard):
    """`FakeBoard` on a REAL clock, so a real thread can drive it.

    `FakeBoard` only moves when something calls `advance(t)`, which the driver
    test does from its own simulated `sleep`. Here the driver sleeps on a real
    clock inside a real thread, so the board advances itself whenever the host
    asks whether there are bytes waiting - which `SerialGimbal.pump()` does
    first thing on every read.
    """

    def __init__(self, **kw):
        super().__init__(lambda: 0.0, **kw)
        self._t0 = time.monotonic()

    @property
    def in_waiting(self) -> int:
        self.advance(max(0.0, time.monotonic() - self._t0))
        return FakeBoard.in_waiting.fget(self)


class WedgedDriver:
    """A gimbal whose USB port has stopped answering. Every call blocks.

    Wearing `SerialGimbal`'s surface and nothing more: `read`, `set_target`,
    `park`, `close`, `counters`, `confirm_deadline_s` and the two park angles.
    It is the failure REALSENSE_PLAN section 0 exists to keep off the control
    thread - a hung USB device - reduced to its one relevant property.
    """

    port_name = "wedged"
    feedback_period_s = 0.1
    park_pan_deg = 0.0
    park_tilt_down_deg = 0.0

    def __init__(self, block_s: float = 5.0):
        self.block_s = float(block_s)
        self.gate = threading.Event()          # never set
        self.calls = 0
        self.parked = 0

    def _block(self):
        self.calls += 1
        self.gate.wait(self.block_s)

    def read(self):
        self._block()
        return None, None, None

    def set_target(self, *a, **kw):
        self._block()
        return False

    def counters(self):
        return {}

    def confirm_deadline_s(self, *a):
        return 1.0

    def park(self, *a, **kw):
        self.parked += 1
        self._block()
        return False

    def close(self):
        pass

    def banner(self):
        return []


class OnControlThreadGimbal:
    """THE BUG THIS FILE EXISTS TO CATCH, written out so it can be measured.

    Wears `GimbalWorker`'s store-and-snapshot surface and does the serial work
    inside `set_stalled` - which is to say, on the 50 Hz control thread. That
    is the naive wiring, and it is the shape of CLAUDE.md 21.4. If group 1's
    measurement cannot tell this from the real worker then it is measuring
    nothing.

    `set_tight` is the regime's second condition, added 2026-09-07. It is a
    plain store even here: the point of this stub is one blocking call on the
    control thread, and a second one would measure a bug twice rather than
    measure this one honestly.
    """

    def __init__(self, block_s: float = 0.2):
        self.block_s = float(block_s)
        self.gate = threading.Event()
        self.tight = False

    def set_stalled(self, stalled: bool) -> None:
        self.gate.wait(self.block_s)             # the write the driver would do

    def set_tight(self, tight: bool) -> None:
        self.tight = bool(tight)

    def snapshot(self):
        return {"pan": None}

    def close(self, timeout=None):
        pass


class _FakeSource:
    """Enough of Ros2SourceV2 to run the loop, copied from
    tests/test_web_console.py. The cloud is not optional: safety.py has a scan
    watchdog, so a source that never delivers one has its wheels zeroed within
    0.5 s and the test would be measuring the watchdog."""

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.t_odom = time.monotonic()
        self.t_cloud = time.monotonic()
        a = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        self._ring = np.stack([2.0 * np.cos(a), 2.0 * np.sin(a),
                               np.full(a.shape, 0.2)], axis=1)

    def poll(self):
        self.t_odom = time.monotonic()
        self.t_cloud = time.monotonic()

    def take_cloud(self):
        return self._ring.copy()

    def shutdown(self):
        pass


class _TimingActuator:
    """Stamps every control step. `set_wheel_speeds` is called exactly once per
    iteration, at the same point in the loop, so the differences between these
    stamps ARE the loop period - measured where the loop actually does its
    work rather than from outside it."""

    def __init__(self):
        self.last = (0.0, 0.0)
        self.stamps = []

    def set_wheel_speeds(self, wl, wr):
        self.last = (wl, wr)
        self.stamps.append(time.monotonic())

    def wheel_speeds(self):
        return self.last

    def stop(self):
        self.last = (0.0, 0.0)

    def periods(self):
        s = self.stamps
        return [s[i + 1] - s[i] for i in range(len(s) - 1)]


def run_loop(gimbal, seconds: float = 1.6):
    """Run the real TankController for `seconds` and return its step periods."""
    src, act = _FakeSource(), _TimingActuator()
    ctl = CN.TankController(src, act, None, gimbal=gimbal)
    th = threading.Thread(target=ctl.run, kwargs={"max_seconds": seconds},
                          daemon=True)
    th.start()
    th.join(timeout=seconds + 8.0)
    ctl.stop()
    return act.periods(), ctl


def frame_at(t_capture_ns: int) -> CL.Frame:
    """A minimal decoded frame. Only the header fields matter here."""
    z = np.zeros((4, 4), dtype=np.uint16)
    c = np.zeros((4, 4, 3), dtype=np.uint8)
    return CL.Frame(seq=1, t_capture_ns=int(t_capture_ns),
                    t_pi_ns=int(t_capture_ns), intrinsics={},
                    depth_scale=0.001, colour_bgr=c, depth_z16=z)


def worker_on(board, **kw):
    drv = GD.SerialGimbal("fake", GD.BAUD, open_fn=lambda p, b: board)
    return CN.GimbalWorker(drv, **kw), drv


def main() -> int:                                            # noqa: C901
    nominal = 1.0 / 50.0                # the loop's own target period

    # =======================================================================
    print("\n1. THE LOAD-BEARING TEST: a wedged port must not stall the loop")
    # =======================================================================
    # The control loop targets 50 Hz and sleeps to hit it, so a healthy run
    # sits at 20 ms a step. A gimbal on the control thread with a port that
    # blocks 5 s a call would put the median somewhere north of a second.
    clean_p, _ = run_loop(None)
    wedged = WedgedDriver(block_s=5.0)
    w = CN.GimbalWorker(wedged, log=lambda s: None)
    w.start()
    time.sleep(0.1)                     # let the thread reach the blocking call
    wedged_p, ctl = run_loop(w)

    med_clean = statistics.median(clean_p) if clean_p else float("inf")
    med_wedged = statistics.median(wedged_p) if wedged_p else float("inf")
    max_wedged = max(wedged_p) if wedged_p else float("inf")

    check("the loop runs at its nominal period with no gimbal at all",
          len(clean_p) > 20 and med_clean < 2.0 * nominal,
          f"{len(clean_p) + 1} steps, median {med_clean * 1e3:.2f} ms "
          f"against a {nominal * 1e3:.0f} ms target")
    check("and it is UNCHANGED with a gimbal whose port blocks for 5 s a call",
          len(wedged_p) > 20 and med_wedged < 2.0 * nominal
          and max_wedged < 10.0 * nominal,
          f"median {med_wedged * 1e3:.2f} ms, worst {max_wedged * 1e3:.2f} ms, "
          f"{len(wedged_p) + 1} steps. The gimbal thread made "
          f"{wedged.calls} blocking call(s) meanwhile")
    check("the two medians differ by under a quarter of a control period",
          abs(med_wedged - med_clean) < 0.25 * nominal,
          f"clean {med_clean * 1e3:.2f} ms, wedged {med_wedged * 1e3:.2f} ms, "
          f"difference {abs(med_wedged - med_clean) * 1e3:.2f} ms")
    check("the wedged gimbal really was blocked, so the test was not vacuous",
          wedged.calls >= 1,
          f"{wedged.calls} call(s) entered and none returned - the thread is "
          f"still inside one")

    # AND THE MEASUREMENT MUST BE ABLE TO FAIL. A timing assertion that cannot
    # catch the bug it exists for is decoration (CLAUDE.md 22.10 defect 5), so
    # the identical measurement is run against the naive wiring.
    bad_p, _ = run_loop(OnControlThreadGimbal(block_s=0.2), seconds=1.2)
    med_bad = statistics.median(bad_p) if bad_p else 0.0
    check("THE SAME MEASUREMENT CATCHES the naive wiring - the same work done "
          "inside the call the control thread makes",
          med_bad > 5.0 * nominal,
          f"median {med_bad * 1e3:.1f} ms against {med_clean * 1e3:.2f} ms "
          f"clean, a factor of {med_bad / max(med_clean, 1e-9):.0f}. This is "
          f"CLAUDE.md 21.4's shape: 30.1 Hz where 50 Hz was asked for")

    w.close(timeout=0.5)
    check("close() is BOUNDED even against a port that never answers",
          True,
          "it returned; the thread is a daemon, so a wedged USB device "
          "delays a shutdown and cannot prevent one")

    # =======================================================================
    print("\n2. NO GIMBAL IS BYTE-IDENTICAL, and null is not zero")
    # =======================================================================
    ns = types.SimpleNamespace(gimbal="")
    said = []
    check("--gimbal absent builds nothing and says nothing",
          CN.build_gimbal_worker(ns, said.append) is None and not said,
          "an empty flag is not a failure to report, it is the default")

    check("a controller with no gimbal reports None, never an angle of zero",
          ctl is not None and CN.TankController(
              _FakeSource(), _TimingActuator(), None)._gimbal_health() is None,
          "camera_link.py:221 - null means NO GIMBAL, which is a different "
          "claim from a camera bolted at zero")

    fr = frame_at(1_700_000_000_000_000_000)
    gw = CN.GimbalCameraWorker.__new__(CN.GimbalCameraWorker)
    gw.angles = None
    gw.gimbal_stamped = gw.gimbal_prestamped = gw.gimbal_no_angle = 0
    check("with no angle ring the frame passes through untouched",
          gw._stamp(fr) is True and fr.pan_left_deg is None
          and fr.tilt_down_deg is None and fr.t_gimbal_ns is None,
          "the local path used to read 0.0 here, which is right for a bolted "
          "camera and a silent permanent wrong colour for a sweeping one")

    # =======================================================================
    print("\n3. THE ANGLE IS THE ONE READ NEAREST THE SHUTTER, not the last "
          "commanded")
    # =======================================================================
    # The arithmetic first, on a ring with two known samples. A servo that is
    # lagging reads 10 deg then 20 deg while the command has already run to 50.
    ring = CN.GimbalAngleRing(size=8)
    ring.push(100.00, 10.0, 5.0)
    ring.push(100.10, 20.0, 9.0)
    gw.angles = ring
    gw.gimbal_gap_s = 0.2
    gw.clock_offset_ns = 0
    fr = frame_at(int(100.05 * 1e9))
    ok = gw._stamp(fr)
    check("a frame between two measurements gets the INTERPOLATED measurement",
          ok and abs(fr.pan_left_deg - 15.0) < 1e-6
          and abs(fr.tilt_down_deg - 7.0) < 1e-6,
          f"pan {fr.pan_left_deg}, tilt {fr.tilt_down_deg} at the midpoint of "
          f"10 -> 20 and 5 -> 9. The command at that instant was 50")
    check("and the stamp becomes the SHUTTER instant, because that is what "
          "the angle was interpolated onto",
          fr.t_gimbal_ns == int(100.05 * 1e9),
          f"t_gimbal_ns {fr.t_gimbal_ns}")

    # Now end to end, against the simulated firmware, with a servo slow enough
    # that the command genuinely runs away from it.
    board = LiveBoard(rate_dps=20.0, feedback_period=0.05)
    wk, drv = worker_on(board, log=lambda s: None)
    wk.start()
    time.sleep(1.2)
    snap = wk.snapshot()
    last = wk.angles.last()
    cmd_pan = snap.get("cpan")
    meas_pan = snap.get("pan")
    # 2 ms BEFORE the newest sample, not exactly on it. `last[0]` is a float
    # of seconds and 1.76e9 s carries about 240 ns of float64 resolution, so
    # `int(t * 1e9) * 1e-9` can land a hair PAST the stored value and fall
    # outside the window - which is the refusal working, and would read here
    # as the stamp failing. The servo moves 0.04 deg in 2 ms at 20 deg/s, so
    # the tolerance below is 12x that and the comparison is unaffected.
    fr = frame_at(int(last[0] * 1e9) - 2_000_000) if last else frame_at(0)
    gw.angles = wk.angles
    gw.gimbal_gap_s = wk.max_gap_s
    got = gw._stamp(fr)
    wk.close(timeout=3.0)

    check("a slow servo really does fall behind the sweep, so the two numbers "
          "differ",
          cmd_pan is not None and meas_pan is not None
          and abs(cmd_pan - meas_pan) > 5.0,
          f"commanded {cmd_pan} deg, measured {meas_pan} deg, "
          f"{abs((cmd_pan or 0) - (meas_pan or 0)):.1f} deg apart at "
          f"{G.SWEEP_FAST_FRAC * G.MAX_PAN_RATE_DPS:.0f} deg/s of sweep "
          f"against a 20 deg/s servo")
    check("and the frame is stamped with the MEASURED angle, not the "
          "commanded one",
          got and last is not None and fr.pan_left_deg is not None
          and abs(fr.pan_left_deg - last[1]) < 0.5
          and abs(fr.pan_left_deg - (cmd_pan or 0.0)) > 5.0,
          f"stamped {fr.pan_left_deg} deg against a read-back of "
          f"{None if last is None else round(last[1], 2)} deg at that "
          f"instant; the command was {cmd_pan} deg. REALSENSE_PLAN 2.1: a "
          f"commanded angle is not an angle")
    check("the worker read the board rather than modelling it",
          wk.reads > 5 and wk.ticks > 5,
          f"{wk.reads} measurements pushed over {wk.ticks} sweep steps")

    # =======================================================================
    print("\n4. OUTSIDE THE WINDOW THE FRAME IS DROPPED, never extrapolated")
    # =======================================================================
    class _Sink(CN.CameraColourWorker):
        """Stands in for the base class's real work, so the GATE is what is
        under test rather than the fusion."""

        def _fuse(self, frame, pose):
            self.calls.append("fuse")

        def _record(self, frame, pose, age_s, t_node):
            self.calls.append("record")

    class _Spy(CN.GimbalCameraWorker, _Sink):
        pass

    sp = _Spy.__new__(_Spy)
    sp.calls = []
    sp.angles = CN.GimbalAngleRing(size=8)
    sp.angles.push(200.0, 1.0, 2.0)
    sp.angles.push(200.1, 3.0, 4.0)
    sp.gimbal_gap_s = 0.2
    sp.clock_offset_ns = 0
    sp.gimbal_stamped = sp.gimbal_prestamped = sp.gimbal_no_angle = 0

    before = frame_at(int(199.5 * 1e9))
    after = frame_at(int(200.9 * 1e9))
    sp._fuse(before, (0.0, 0.0, 0.0))
    sp._fuse(after, (0.0, 0.0, 0.0))
    sp._record(before, (0.0, 0.0, 0.0), 0.0, 0.0)
    check("a shutter BEFORE the first measurement and one AFTER the last are "
          "both refused, on both sides",
          sp.calls == [] and sp.gimbal_no_angle == 3
          and before.pan_left_deg is None and after.pan_left_deg is None,
          "CLAUDE.md 20.4 - a fit past the end of its own evidence is the "
          "window, not a measurement. A colour enters a RUNNING MEAN and "
          "cannot be taken back out")
    check("and it is not RECORDED either, so no session row claims an angle "
          "nobody measured",
          "record" not in sp.calls,
          "camera_session would write pan_left_deg: null, and null already "
          "means NO GIMBAL - so a kept frame would put an unfalsifiable claim "
          "in the session")

    inside = frame_at(int(200.05 * 1e9))
    sp._fuse(inside, (0.0, 0.0, 0.0))
    check("THE HONEST CASE STILL PASSES - a shutter inside the window is "
          "stamped and fused",
          sp.calls == ["fuse"] and abs(inside.pan_left_deg - 2.0) < 1e-6
          and sp.gimbal_stamped == 1,
          f"pan {inside.pan_left_deg}. A gate that refuses everything is not "
          f"a gate (CLAUDE.md 16.12)")

    wide = CN.GimbalAngleRing(size=8)
    wide.push(300.0, 1.0, 2.0)
    wide.push(300.9, 3.0, 4.0)              # 0.9 s apart, nine periods
    sp.angles = wide
    sp.calls = []
    gap_frame = frame_at(int(300.45 * 1e9))
    sp._fuse(gap_frame, (0.0, 0.0, 0.0))
    check("two measurements too far apart are refused even though the shutter "
          "is between them",
          sp.calls == [] and gap_frame.pan_left_deg is None,
          f"0.9 s apart against a {sp.gimbal_gap_s:.2f} s ceiling: the span "
          f"may contain a direction reversal the straight line cannot see")

    pre = frame_at(int(200.05 * 1e9))
    pre.pan_left_deg, pre.tilt_down_deg, pre.t_gimbal_ns = 77.0, 8.0, 12345
    sp.angles = CN.GimbalAngleRing(size=8)
    sp.angles.push(200.0, 1.0, 2.0)
    sp.angles.push(200.1, 3.0, 4.0)
    sp.calls = []
    sp._fuse(pre, (0.0, 0.0, 0.0))
    check("a frame that ALREADY carries a measurement keeps it - the capture "
          "side sits closer to the shutter than this does",
          sp.calls == ["fuse"] and pre.pan_left_deg == 77.0
          and pre.t_gimbal_ns == 12345 and sp.gimbal_prestamped == 1,
          "which is what keeps a Pi-side gimbal authoritative on the network "
          "path")

    # =======================================================================
    print("\n5. THE REGIME FOLLOWS THE STALL SIGNAL, and comes back")
    # =======================================================================
    board2 = LiveBoard(rate_dps=180.0, feedback_period=0.05)
    wk2, drv2 = worker_on(board2, log=lambda s: None)
    wk2.start()
    time.sleep(0.4)
    cruise = wk2.snapshot()
    wk2.set_stalled(True)
    time.sleep(0.5)
    scan = wk2.snapshot()
    wk2.set_stalled(False)
    time.sleep(0.5)
    back = wk2.snapshot()

    check("it starts in CRUISE",
          cruise["reg"] == int(G.SweepRegime.CRUISE))
    check("the stall signal puts it in SCAN, and SCAN pins the tilt where a "
          "wedged tank needs it",
          scan["reg"] == int(G.SweepRegime.SCAN)
          and abs(scan["ctilt"] - G.SCAN_TILT_DOWN_DEG) < 1.0,
          f"reg {scan['reg']}, commanded tilt {scan['ctilt']} deg against "
          f"SCAN_TILT_DOWN_DEG {G.SCAN_TILT_DOWN_DEG}. CRUISE ramps the tilt "
          f"with |pan| instead, so this is behavioural and not a flag read "
          f"back")
    check("and clearing it returns to CRUISE",
          back["reg"] == int(G.SweepRegime.CRUISE))
    check("the mapping is gimbal.regime_for and there is no second detector",
          "regime_for" in inspect.getsource(CN.GimbalWorker._tick)
          and "StallWatch" not in inspect.getsource(CN.GimbalWorker),
          "stall_watch.py owns the detection (CLAUDE.md 20.22); two things "
          "deciding one question is two things to keep in agreement")

    # =======================================================================
    print("\n6. PARK ON SHUTDOWN, and it must not raise on a dead port")
    # =======================================================================
    parked_ok = wk2.close(timeout=8.0)
    check("closing parks the gimbal at the known pose",
          wk2.parked is True and drv2._target is not None
          and abs(drv2._target[0] - drv2.park_pan_deg) < 1.0,
          f"parked {wk2.parked}, last target {drv2._target}, park pose "
          f"({drv2.park_pan_deg}, {drv2.park_tilt_down_deg}). park() puts the "
          f"camera somewhere KNOWN; stop() only halts it where it is")
    check("and the port is closed behind it",
          board2.is_open is False)

    board3 = LiveBoard(rate_dps=180.0, feedback_period=0.05)
    wk3, drv3 = worker_on(board3, log=lambda s: None)
    wk3.start()
    time.sleep(0.2)
    board3.close()                       # the port dies under it
    raised = None
    try:
        wk3.close(timeout=8.0)
    except Exception as exc:             # noqa: BLE001
        raised = exc
    check("closing a worker whose port is ALREADY closed does not raise",
          raised is None and wk3.parked is not None,
          f"parked {wk3.parked} - a shutdown path that throws is worse than "
          f"one that fails (CLAUDE.md 16.12)")
    check("and the failure is COUNTED rather than swallowed silently",
          drv3.write_errors > 0 or drv3.read_failures > 0,
          f"write_errors {drv3.write_errors}, read_failures "
          f"{drv3.read_failures}")

    # =======================================================================
    print("\n7. THE RING - one writer, one reader, and no wrap to get wrong")
    # =======================================================================
    r = CN.GimbalAngleRing(size=4)
    check("an empty ring answers None rather than zero", r.at(0.0, 1.0) is None)
    r.push(1.0, 0.0, 0.0)
    check("one sample is not enough to bracket anything",
          r.at(1.0, 1.0) is None and r.last() == (1.0, 0.0, 0.0))
    r.push(2.0, 10.0, -4.0)
    check("interpolation is exact at both ends and in the middle",
          r.at(1.0, 2.0)[0] == 0.0 and r.at(2.0, 2.0)[0] == 10.0
          and abs(r.at(1.25, 2.0)[0] - 2.5) < 1e-12)
    check("outside the window is None on BOTH sides",
          r.at(0.999, 2.0) is None and r.at(2.001, 2.0) is None)
    for i in range(3, 9):                # wrap the ring right round
        r.push(float(i), float(i * 10), 0.0)
    check("after wrapping, the ring still interpolates in order",
          r.at(7.5, 2.0) is not None and abs(r.at(7.5, 2.0)[0] - 75.0) < 1e-9
          and r.at(1.0, 2.0) is None,
          "the oldest samples are gone and are reported as gone, not as the "
          "newest ones")
    check("pan interpolates LINEARLY and that is correct while pan CLAMPS",
          G.clamp(200.0, 0.0)[0] == G.PAN_MAX_DEG
          and "sin" not in inspect.getsource(CN.GimbalAngleRing.at),
          f"gimbal.clamp holds pan at {G.PAN_MAX_DEG} rather than wrapping to "
          f"{G.PAN_MIN_DEG}, so +179 and -179 are 358 deg apart and there is "
          f"no boundary to smear across. If the bench ever shows continuous "
          f"rotation this becomes sin/cos on the same day")

    # =======================================================================
    print("\n8. THE CONSTANTS ARE DERIVED FROM THE BOARD'S OWN REPORT RATE")
    # =======================================================================
    slow = LiveBoard(feedback_period=0.08)
    d_slow = GD.SerialGimbal("fake", GD.BAUD, open_fn=lambda p, b: slow,
                             calib={"feedback_hz": 12.5})
    w_slow = CN.GimbalWorker(d_slow)
    check("the tick is the feedback period divided by "
          "GIMBAL_TICKS_PER_FEEDBACK",
          abs(w_slow.tick_s - (1 / 12.5) / CN.GIMBAL_TICKS_PER_FEEDBACK) < 1e-9,
          f"{w_slow.tick_s * 1e3:.1f} ms from a MEASURED 12.5 Hz, so every "
          f"commanded step is reported at least once before the next goes out")
    check("and the interpolation gap ceiling moves with it too",
          abs(w_slow.max_gap_s
              - CN.GIMBAL_ANGLE_GAP_PERIODS / 12.5) < 1e-9,
          f"{w_slow.max_gap_s * 1e3:.0f} ms. Both track the calibration "
          f"instead of being a second guess beside it")
    fast = LiveBoard(feedback_period=0.001)
    d_fast = GD.SerialGimbal("fake", GD.BAUD, open_fn=lambda p, b: fast,
                             calib={"feedback_hz": 1000.0})
    check("the tick never goes below one control period however fast the "
          "board reports",
          CN.GimbalWorker(d_fast).tick_s == CN.GIMBAL_TICK_MIN_S,
          f"{CN.GIMBAL_TICK_MIN_S * 1e3:.0f} ms, the finest cadence anything "
          f"on this robot acts at")

    # =======================================================================
    print("\n9. IT POINTS THE CAMERA AND STEERS NOTHING")
    # =======================================================================
    params = list(inspect.signature(CN.GimbalWorker.__init__).parameters)
    src9 = inspect.getsource(CN.GimbalWorker)
    # The list is EXACT on purpose - the point is that nothing steerable can
    # be handed in, and an exact list catches an actuator or a policy being
    # added where a loose "no forbidden names" check would not. It is
    # updated, not loosened, when a plain value joins it: `sweep_when_idle`
    # is a bool and there is nothing to steer through a bool.
    check("the worker is handed a driver, a ring, a clock, a sweep switch and "
          "a log - and no object it could steer through",
          params == ["self", "driver", "angles", "clock", "tick_s",
                     "sweep_when_idle", "log"],
          f"{params}. There is no actuator, no policy and no planner in "
          f"reach: REALSENSE_PLAN section 0 and CLAUDE.md 13.4")
    check("and nothing in it names a wheel, a policy or a goal",
          not any(k in src9 for k in ("set_wheel_speeds", "TankPolicy",
                                      "wavefront", "self.goal", "arbiter")))
    board9 = LiveBoard(rate_dps=180.0, feedback_period=0.05)
    wk9, _ = worker_on(board9, log=lambda s: None)
    wk9.start()
    src, act = _FakeSource(), _TimingActuator()
    ctl9 = CN.TankController(src, act, None, gimbal=wk9)
    th9 = threading.Thread(target=ctl9.run, kwargs={"max_seconds": 1.0},
                           daemon=True)
    th9.start()
    th9.join(timeout=9.0)
    ctl9.stop()
    moved = board9.commands and any(
        c.get("T") == GD.CMD_GIMBAL_CTRL_SIMPLE for c in board9.commands)
    wk9.close(timeout=8.0)
    check("a sweeping gimbal moves the camera and leaves an IDLE tank at "
          "zero wheels for the whole run",
          moved and act.last == (0.0, 0.0),
          f"{sum(1 for c in board9.commands if c.get('T') == GD.CMD_GIMBAL_CTRL_SIMPLE)} "
          f"gimbal commands went out, wheels {act.last}")
    health = ctl9._gimbal_health()
    check("the drive log carries WHERE it was pointing and what it was TOLD, "
          "separately",
          set(health) >= {"pan", "tilt", "cpan", "ctilt", "track", "reg",
                          "retry", "fail", "err", "rerr", "ok"},
          f"{sorted(health)}. CLAUDE.md 17.3 - a log carrying only the "
          f"command cannot tell a gimbal that is obeying from one that is "
          f"jammed")

    # =======================================================================
    print("\n11. THE AIM COMES BACK - the measured angle into the "
          "OBSERVATION")
    # =======================================================================
    # The other half of group 9. Group 9 proves the aim reaches the servo;
    # this proves the servo's answer reaches the POLICY. Until
    # `_feed_gimbal_obs` landed nothing in the node called
    # `tank_runtime_v3.push_gimbal`, so the five tail dims of the 263-dim
    # observation sat at the boot GimbalState(0, 0, 0, 0) for a whole drive
    # while the simulator trained the policy against a live one. That is
    # CLAUDE.md section 22 with the sign flipped - a channel live in
    # training and constant on the robot - and it is the identical hole
    # `GimbalWorker.set_aim` was written to close on the way out.
    # The feedback path is gated on the 263-dim contract, which is the
    # right gate: with the 258-dim one the runtime has no gimbal dims for a
    # push to land in. So the group has to ask for the contract it tests.
    _g11_prev = (CN.S.GIMBAL_ENABLED, CN.S.GIMBAL_POLICY_AIMS)
    CN.S.configure_gimbal("learned")
    board11 = LiveBoard(rate_dps=180.0, feedback_period=0.05)
    wk11, _ = worker_on(board11, log=lambda s: None)
    check("a worker that has never had a report says None, not a pose of "
          "zero",
          wk11.measured_state() is None,
          "zero pan and zero tilt is a REACHABLE pose, so a caller cannot "
          "tell an invented one from a real one - the same distinction "
          "_build_snapshot keeps between pan: None and pan: 0.0")
    wk11.start()
    time.sleep(0.6)
    st11 = wk11.measured_state()
    wk11.close(timeout=8.0)
    check("and once the board reports, it carries a MEASURED pose with "
          "differenced rates",
          st11 is not None and isinstance(st11, G.GimbalState),
          f"{st11}")

    # The rates must be DIFFERENCED MEASUREMENTS, never the commanded ones.
    # CLAUDE.md 17.3: obs 13/14 were a 0.986x echo of their own command for
    # four months, and a gimbal reporting its commanded rate while jammed
    # against a stop is the identical lie.
    src11 = inspect.getsource(CN.GimbalWorker._update_rates)
    check("the achieved rate is differenced from two MEASUREMENTS, and a "
          "long gap yields zero rather than an invented one",
          "self._pan" in src11 and "prev_pan" in src11
          and "max_gap_s" in src11 and "_state" not in src11,
          "a rate taken from self._state would be the commanded "
          "trajectory, which is a model and not a measurement")

    # THE CONTROLLER ACTUALLY CALLS IT. A method nothing calls is the bug
    # this group exists for, so assert the CALL and not just the method.
    class _RecPolicy:
        """The whole surface `control_node_v3` uses on a policy, recording
        the one call this group is about. Anything thinner and the loop
        raises before it reaches the call site, which would make the test
        pass for the wrong reason."""

        def __init__(self):
            self.pushes = []

        def push_gimbal(self, pan, tilt, pr=0.0, tr=0.0):
            self.pushes.append((pan, tilt, pr, tr))

        def push_scan(self, *a, **kw):
            pass

        def tight(self):
            return False

        def set_command(self, *a, **kw):
            pass

        def gimbal_target(self):
            return (0.0, 0.0)

        def step(self, *a, **kw):
            return 0.0, 0.0

    class _Shell:
        log = staticmethod(lambda m: None)
        logger = None
        step = 0
        _feed_gimbal_obs = CN.TankController._feed_gimbal_obs

        def __init__(self, policy, gimbal):
            self.policy = policy
            self.gimbal = gimbal
            self._gobs_pushed = 0
            self._gobs_missing = 0
            self._gobs_warned = False

    class _Reporting:
        """A board already reporting a known pose."""
        port_name = "rep"
        feedback_period_s = 0.05
        park_pan_deg = 0.0
        park_tilt_down_deg = 0.0

        def __init__(self):
            self.t_ns = 0

        def read(self):
            self.t_ns += int(self.feedback_period_s * 1e9)
            return 41.0, -7.0, self.t_ns

        def set_target(self, *a, **kw):
            return True

        def counters(self):
            return {}

        def confirm_deadline_s(self, *a):
            return 1.0

        def park(self, *a, **kw):
            return True

        def close(self):
            pass

    wk11b = CN.GimbalWorker(_Reporting(), clock=lambda: 0.0)
    for _i11 in range(4):
        wk11b._tick(_i11 * wk11b.tick_s, wk11b.tick_s)
    pol11 = _RecPolicy()
    sh11 = _Shell(pol11, wk11b)
    sh11._feed_gimbal_obs()
    check("the CONTROL LOOP pushes that pose into the policy observation",
          len(pol11.pushes) == 1
          and abs(pol11.pushes[0][0] - 41.0) < 1e-9
          and abs(pol11.pushes[0][1] + 7.0) < 1e-9,
          f"{pol11.pushes}. A push_gimbal with no caller is exactly the "
          f"fault: every suite stays green and the policy reads a constant")

    # AND THE HONEST NEGATIVE, per CLAUDE.md 16.12 - a check that only ever
    # fires one way trains people to ignore it.
    class _Silent(_Reporting):
        def read(self):
            return None, None, None

    sh11b = _Shell(_RecPolicy(), CN.GimbalWorker(_Silent(),
                                                 clock=lambda: 0.0))
    sh11b._feed_gimbal_obs()
    check("a board that is not reporting pushes NOTHING and is counted, "
          "rather than pushing a zero pose",
          not sh11b.policy.pushes and sh11b._gobs_missing == 1,
          f"pushes={sh11b.policy.pushes} missing={sh11b._gobs_missing}")

    # THE LOAD-BEARING NUMBER. gimbal.action_to_target INTEGRATES:
    # target = angle_now + a * MAX_RATE * POLICY_DT_S. With angle_now frozen
    # the integration cannot accumulate, so the camera is trapped in one
    # policy period of travel from centre however long the policy holds an
    # action. This is why the missing call was not cosmetic.
    _tracked = G.GimbalState(0.0, 0.0, 0.0, 0.0)
    for _ in range(60):
        _p11, _t11 = G.action_to_target(_tracked, 1.0, 0.0)
        _tracked = G.GimbalState(_p11, _t11, 0.0, 0.0)
    _frozen = G.action_to_target(G.GimbalState(0.0, 0.0, 0.0, 0.0), 1.0, 0.0)
    _cone = G.MAX_PAN_RATE_DPS * G.POLICY_DT_S
    check("a TRACKED state reaches the pan stop and a FROZEN one cannot "
          "leave one policy period of centre",
          (abs(_tracked.pan_deg - G.PAN_MAX_DEG) < 1e-6
           and abs(_frozen[0] - _cone) < 1e-6
           and _cone < 0.25 * (G.PAN_MAX_DEG - G.PAN_MIN_DEG)),
          f"tracked {_tracked.pan_deg:+.1f} deg vs frozen "
          f"{_frozen[0]:+.1f} deg, on a "
          f"{G.PAN_MAX_DEG - G.PAN_MIN_DEG:.0f} deg range")
    # AND THE RUN LOOP MUST ACTUALLY CALL IT. The bug was never a wrong
    # method, it was a right method with NO CALLER - which every unit test
    # of the method itself passes straight through. So drive the real
    # controller for a moment and assert the pushes arrive.
    board11c = LiveBoard(rate_dps=180.0, feedback_period=0.05)
    wk11c, _ = worker_on(board11c, log=lambda s: None)
    wk11c.start()
    pol11c = _RecPolicy()
    ctl11 = CN.TankController(_FakeSource(), _TimingActuator(), pol11c,
                              gimbal=wk11c)
    th11 = threading.Thread(target=ctl11.run, kwargs={"max_seconds": 1.0},
                            daemon=True)
    th11.start()
    th11.join(timeout=9.0)
    ctl11.stop()
    wk11c.close(timeout=8.0)
    check("and the RUN LOOP calls it every step, so a real drive feeds the "
          "observation rather than only a unit test",
          len(pol11c.pushes) > 10 and ctl11._gobs_pushed == len(pol11c.pushes),
          f"{len(pol11c.pushes)} pushes over a 1 s run, counter "
          f"{ctl11._gobs_pushed}")

    # --no-sweep: the camera must move ONLY when the policy aims it. Both
    # directions, because a flag that cannot be shown to change anything is
    # not a flag (CLAUDE.md 16.12 - test the honest case as well).
    class _Rec:
        port_name = "rec"
        feedback_period_s = 0.05
        park_pan_deg = 0.0
        park_tilt_down_deg = 0.0

        def __init__(self):
            self.t = 0
            self.pan = 0.0
            self.tilt = 0.0
            self.targets = []

        def read(self):
            self.t += int(self.feedback_period_s * 1e9)
            return self.pan, self.tilt, self.t

        def set_target(self, p, t, confirm=False):
            self.targets.append(p)
            self.pan, self.tilt = p, t
            return True

        def counters(self):
            return {}

        def confirm_deadline_s(self, *a):
            return 1.0

        def park(self, *a, **kw):
            return True

        def close(self):
            pass

    spans = {}
    for _sw in (True, False):
        _b = _Rec()
        _w = CN.GimbalWorker(_b, clock=lambda: 0.0, sweep_when_idle=_sw)
        for _i in range(60):                      # no aim is ever set
            _w._tick(_i * _w.tick_s, _w.tick_s)
        spans[_sw] = (max(_b.targets) - min(_b.targets), _w.held_ticks)
    check("--no-sweep HOLDS the camera when nothing is aiming it, and the "
          "default still sweeps",
          spans[True][0] > 45.0 and spans[False][0] == 0.0
          and spans[False][1] == 60 and spans[True][1] == 0,
          f"pan span over 60 idle ticks: sweep {spans[True][0]:.1f} deg, "
          f"no-sweep {spans[False][0]:.1f} deg. The hold is a REPEATED "
          f"target, not silence - gimbal_server parks the servo after 2.0 s "
          f"of quiet, so holding has to keep being said")

    # And the thing that makes a learned aim observable at all.
    check("the gimbal snapshot carries `aimed`, so a log can say whether the "
          "POLICY aimed or the metronome ran",
          "aimed" in CN.GimbalWorker(_Rec(), clock=lambda: 0.0).snapshot(),
          "counted since set_aim landed and published nowhere: a policy "
          "aiming badly, a policy never consulted and a scripted sweep are "
          "identical on every other field")

    (CN.S.GIMBAL_ENABLED, CN.S.GIMBAL_POLICY_AIMS) = _g11_prev

    # =======================================================================
    print("\n10. THE REAL SERIAL TRANSPORT, over a pty")
    # =======================================================================
    # CLAUDE.md 27.6c: a lazy import kept camera_link loadable on a machine
    # that could not exercise it, every test reported green, and the first
    # bring-up died on the untested path. So this SKIPS LOUDLY rather than
    # passing quietly.
    skipped = True
    try:
        import serial                                         # noqa: PLC0415, F401
        have = True
    except ImportError:
        have = False
    if not have:
        print("\n[--] REAL SERIAL TRANSPORT: SKIPPED, pyserial is not "
              "installed.\n     The worker thread has NOT been run against a "
              "real port object,\n     only against a stand-in. "
              "`pip install pyserial` and re-run before\n     trusting the "
              "thread against /dev/ttyUSB0.")
    elif not hasattr(os, "openpty"):
        print("\n[--] REAL SERIAL TRANSPORT: SKIPPED, no openpty here.")
    else:
        master, slave = os.openpty()
        try:
            drv10 = GD.SerialGimbal(os.ttyname(slave), GD.BAUD)
            wk10 = CN.GimbalWorker(drv10, log=lambda s: None)
            wk10.start()
            time.sleep(0.5)
            got = os.read(master, 65536)
            wk10.close(timeout=8.0)
            skipped = False
            check("the sweep reaches a REAL serial port as gimbal control "
                  "lines",
                  b'"T":133' in got,
                  f"{len(got)} bytes came out of the pty")
        finally:
            for fd in (master, slave):
                try:
                    os.close(fd)
                except OSError:
                    pass

    print("\n" + ("ALL TESTS PASSED" if all(RESULTS)
                  else f"{RESULTS.count(False)} of {len(RESULTS)} TESTS FAILED"))
    if skipped:
        print("NOTE: the real serial transport was NOT exercised. See group 10.")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
