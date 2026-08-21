"""Unit tests for safety.py and step_logger.py.

Run:  python C:/simTankJetson/tests/test_safety.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from safety import (  # noqa: E402
    STATE_BLOCKED,
    STATE_CAPPED,
    STATE_ESTOP,
    STATE_NO_GOAL,
    STATE_OK,
    STATE_WATCHDOG_ODOM,
    STATE_WATCHDOG_SCAN,
    SafetyConfig,
    SafetyLayer,
)
from step_logger import StepLogger, iter_steps, read_log, summarize  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{len(results)}] {name}")
    if detail:
        print(f"    {detail}")
    print(f"    {'PASS' if ok else 'FAIL'}")


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def tick(self, dt):
        self.t += dt


CLEAR = [3.0] * 16


def fresh(cap=18.0, stop=0.25):
    clk = FakeClock()
    s = SafetyLayer(SafetyConfig(max_wheel_radps=cap, stop_distance=stop,
                                 log_transitions=False), clock=clk)
    s.feed_odom()
    s.feed_scan()
    s.set_goal_valid(True)
    return s, clk


def main() -> int:
    # -- 1. clear path passes through untouched -----------------------------
    s, _ = fresh()
    st = s.filter(5.0, 7.0, CLEAR)
    check("a clear path passes the command through unchanged",
          st.state == STATE_OK and st.wl == 5.0 and st.wr == 7.0,
          f"state={st.state}, out=({st.wl}, {st.wr})")

    # -- 2. stale odom stops -------------------------------------------------
    s, clk = fresh()
    clk.tick(0.5)
    s.feed_scan()
    st = s.filter(5.0, 5.0, CLEAR)
    check("stale odometry stops the robot",
          st.state == STATE_WATCHDOG_ODOM and st.wl == 0.0 and st.wr == 0.0,
          f"state={st.state}")

    # -- 3. stale scan stops -------------------------------------------------
    s, clk = fresh()
    clk.tick(0.6)
    s.feed_odom()
    st = s.filter(5.0, 5.0, CLEAR)
    check("stale scan stops the robot",
          st.state == STATE_WATCHDOG_SCAN and st.wl == 0.0,
          f"state={st.state}")

    # -- 4. estop latches ----------------------------------------------------
    s, _ = fresh()
    s.estop()
    st = s.filter(5.0, 5.0, CLEAR)
    ok_a = st.state == STATE_ESTOP and st.wl == 0.0
    s.feed_odom(); s.feed_scan()
    st = s.filter(5.0, 5.0, CLEAR)
    ok_b = st.state == STATE_ESTOP
    s.clear_estop()
    s.feed_odom(); s.feed_scan()
    st = s.filter(5.0, 5.0, CLEAR)
    ok_c = st.state == STATE_OK and st.wl == 5.0
    check("estop latches until explicitly cleared",
          ok_a and ok_b and ok_c,
          "stops, stays stopped across steps, then releases on clear_estop()")

    # -- 5. missing goal stops ----------------------------------------------
    s, _ = fresh()
    s.set_goal_valid(False)
    st = s.filter(5.0, 5.0, CLEAR)
    check("no valid goal means no motion", st.state == STATE_NO_GOAL and st.wl == 0.0)

    # -- 6. blocked ahead removes forward motion but keeps the pivot --------
    s, _ = fresh()
    rays = list(CLEAR)
    rays[0] = 0.20                      # obstacle 20 cm dead ahead
    st = s.filter(6.0, 10.0, rays)      # forward 8, turn +2
    # common 8 removed, turn 2 kept -> (-2, +2)
    ok = (st.state == STATE_BLOCKED
          and abs(st.wl + 2.0) < 1e-9 and abs(st.wr - 2.0) < 1e-9)
    check("an obstacle ahead removes forward drive but preserves the turn",
          ok, f"in=(6.0, 10.0) out=({st.wl}, {st.wr}); the robot pivots free "
              f"instead of deadlocking against the wall")

    # -- 7. a pure pivot is allowed while blocked ---------------------------
    st = s.filter(-3.0, 3.0, rays)
    check("a pure pivot command is untouched while blocked",
          abs(st.wl + 3.0) < 1e-9 and abs(st.wr - 3.0) < 1e-9,
          f"out=({st.wl}, {st.wr})")

    # -- 8. obstacles outside the forward arc do not block ------------------
    s, _ = fresh()
    rays = list(CLEAR)
    rays[8] = 0.05                      # directly behind, very close
    rays[4] = 0.10                      # directly left
    st = s.filter(6.0, 6.0, rays)
    check("obstacles behind and to the side do not trigger the forward stop",
          st.state == STATE_OK and st.wl == 6.0,
          f"state={st.state} with rays[8]=0.05 and rays[4]=0.10")

    # -- 9. speed cap scales proportionally, preserving the turn ratio ------
    s, _ = fresh(cap=8.0)
    st = s.filter(10.0, 20.0, CLEAR)
    ratio_in = 10.0 / 20.0
    ratio_out = st.wl / st.wr
    check("the speed cap scales both wheels and preserves the turn ratio",
          st.state == STATE_CAPPED and abs(max(abs(st.wl), abs(st.wr)) - 8.0) < 1e-9
          and abs(ratio_in - ratio_out) < 1e-9,
          f"in=(10, 20) out=({st.wl:.3f}, {st.wr:.3f}); ratio {ratio_in:.3f} "
          f"-> {ratio_out:.3f} (independent clipping would have straightened it)")

    # -- 10. precedence: estop beats everything -----------------------------
    s, _ = fresh(cap=8.0)
    s.estop()
    rays = list(CLEAR)
    rays[0] = 0.1
    st = s.filter(100.0, -100.0, rays)
    check("estop takes precedence over blocked and capped",
          st.state == STATE_ESTOP and st.wl == 0.0 and st.wr == 0.0)

    # -- 11. persistence requirement ----------------------------------------
    s, _ = fresh()
    s.cfg.stop_persistence = 3
    rays = list(CLEAR)
    rays[0] = 0.1
    states = [s.filter(6.0, 6.0, rays).state for _ in range(4)]
    check("stop_persistence delays the block until N consecutive samples",
          states[:2] == [STATE_OK, STATE_OK] and states[2] == STATE_BLOCKED,
          f"states over 4 steps: {states}")

    # -- 12. logger round trip ----------------------------------------------
    tmp = tempfile.mkdtemp(prefix="tanklog_")
    try:
        with StepLogger(tmp, name="t.jsonl", flush_every=3) as lg:
            lg.header({"note": "unit test"})
            for i in range(25):
                lg.step(dist=2.0 - i * 0.05, bearing=0.1, v=0.3, w=0.0,
                        jl=6.0, jr=6.0, rays=[3.0] * 16,
                        wl=6.0, wr=6.0, safety="ok")
            lg.event("goal_reached", index=0)
        recs = read_log(os.path.join(tmp, "t.jsonl"))
        steps = list(iter_steps(recs))
        ok = len(steps) == 25 and any(r.get("type") == "event" for r in recs)
        check("logger writes and reads back every record",
              ok, f"{len(recs)} records, {len(steps)} steps, "
                  f"{sum(1 for r in recs if r['type']=='event')} events")

        # -- 13. summary computes the sign diagnostics -------------------
        text = summarize(recs)
        ok = ("sign agreement" in text and "25 steps" in text)
        check("summarize() reports the loop rate and sign diagnostics",
              ok, text.replace("\n", "\n      "))

        # -- 14. a truncated log still parses ----------------------------
        p = os.path.join(tmp, "trunc.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.write('{"type":"step","i":0,"t":0.0,"v":1.0}\n')
            f.write('{"type":"step","i":1,"t":0.02,"v":')   # crash mid-write
        recs = read_log(p)
        check("a log truncated by a crash still loads what was written",
              len(recs) == 1, f"recovered {len(recs)} of 2 records")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
