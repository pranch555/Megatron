"""Append-only JSONL logger for every control step, plus a replay reader.

Every drive should be logged. The first hardware bugs on a stack like this are
sign and frame errors, and they are almost impossible to diagnose from the
robot's behaviour alone but obvious in thirty seconds of replayed numbers.

Records are buffered and flushed every `flush_every` steps so the 50 Hz loop
never blocks on disk. A crash therefore loses at most that many records; the
context manager and close() both flush.

Usage in the loop:

    with StepLogger("C:/simTankJetson/logs") as log:
        ...
        log.step(dist=d, bearing=b, v=v, w=w, jl=jl, jr=jr, rays=rays,
                 wl=wl, wr=wr, safety=status.state, pose=(x, y, yaw))

FIELDS THAT DIAGNOSE THINGS, added as they were needed. A drive log that
cannot answer a question is a drive that has to be repeated:

    vsrc    where obs 13/14 came from this step, "encoder" or "model".
            Added 2026-08-23. Until then the log could not say, and a
            proprioception model that read 1.3-1.5 rad/s while the chassis
            turned at 0.25-1.05 survived four months because of it.
    i2c     {retry, trunc, fail, err} write-health counters
    enc     the raw encoder read, per side, rad/s

Replay afterwards:

    from step_logger import read_log, summarize
    recs = read_log("C:/simTankJetson/logs/drive_2026-08-08_14-22-01.jsonl")
    print(summarize(recs))
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime
from typing import Iterator


class StepLogger:
    def __init__(
        self,
        directory: str,
        name: str | None = None,
        flush_every: int = 25,
        log_obs: bool = False,
    ):
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        fname = name or f"drive_{stamp}.jsonl"
        self.path = os.path.join(directory, fname)
        self.flush_every = int(flush_every)
        self.log_obs = bool(log_obs)
        self._fh = open(self.path, "w", encoding="utf-8")
        self._n = 0
        self._t0 = time.monotonic()
        self._closed = False
        self.header({"started": stamp, "log_obs": self.log_obs})

    # -- writing ------------------------------------------------------------

    def header(self, info: dict) -> None:
        self._write({"type": "header", **info})

    def step(self, **fields) -> None:
        """Log one control step. Pass whatever the loop has; nothing is required."""
        rec = {"type": "step", "i": self._n, "t": round(time.monotonic() - self._t0, 5)}
        for k, v in fields.items():
            rec[k] = _jsonable(v)
        self._write(rec)
        self._n += 1
        if self._n % self.flush_every == 0:
            self._fh.flush()

    def event(self, kind: str, **fields) -> None:
        """Log something that is not a control step (goal reached, estop, ...)."""
        self._write({
            "type": "event", "kind": kind,
            "t": round(time.monotonic() - self._t0, 5),
            **{k: _jsonable(v) for k, v in fields.items()},
        })
        self._fh.flush()

    def _write(self, rec: dict) -> None:
        if self._closed:
            raise RuntimeError("StepLogger is closed")
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    # -- lifecycle ----------------------------------------------------------

    @property
    def n_steps(self) -> int:
        return self._n

    def close(self) -> None:
        if not self._closed:
            try:
                self._fh.flush()
            finally:
                self._fh.close()
                self._closed = True

    def __enter__(self) -> "StepLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _jsonable(v):
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float):
        return round(v, 6)
    return v


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def read_log(path: str) -> list[dict]:
    """Load a log. Tolerates a truncated final line from a crash."""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break      # truncated tail after a crash; keep what we have
    return out


def iter_steps(records: list[dict]) -> Iterator[dict]:
    return (r for r in records if r.get("type") == "step")


def summarize(records: list[dict]) -> str:
    """Human-readable summary aimed at the sign and frame bugs seen first."""
    steps = list(iter_steps(records))
    if not steps:
        return "no step records"

    def col(key):
        return [r[key] for r in steps if isinstance(r.get(key), (int, float))]

    lines = [f"{len(steps)} steps over {steps[-1]['t'] - steps[0]['t']:.1f} s"]
    dt = [steps[i]["t"] - steps[i - 1]["t"] for i in range(1, len(steps))]
    if dt:
        dt_s = sorted(dt)
        lines.append(
            f"  loop period: median {dt_s[len(dt_s)//2]*1000:.2f} ms, "
            f"worst {max(dt)*1000:.2f} ms (target 20.00 ms)"
        )
    for key, unit in (("dist", "m"), ("v", "m/s"), ("w", "rad/s"),
                      ("jl", "rad/s"), ("jr", "rad/s"),
                      ("wl", "rad/s"), ("wr", "rad/s")):
        c = col(key)
        if c:
            lines.append(f"  {key:<5} min {min(c):8.3f}  max {max(c):8.3f}  "
                         f"mean {sum(c)/len(c):8.3f}  {unit}")

    # sign sanity: commanded vs measured wheel speed should correlate
    pairs = [(r["wl"], r["jl"]) for r in steps
             if isinstance(r.get("wl"), (int, float)) and isinstance(r.get("jl"), (int, float))]
    if len(pairs) > 20:
        agree = sum(1 for c, m in pairs if c * m > 0 or abs(c) < 0.5)
        lines.append(f"  left  wheel command/measurement sign agreement: "
                     f"{100.0*agree/len(pairs):.1f}%")
    pairs = [(r["wr"], r["jr"]) for r in steps
             if isinstance(r.get("wr"), (int, float)) and isinstance(r.get("jr"), (int, float))]
    if len(pairs) > 20:
        agree = sum(1 for c, m in pairs if c * m > 0 or abs(c) < 0.5)
        lines.append(f"  right wheel command/measurement sign agreement: "
                     f"{100.0*agree/len(pairs):.1f}%")

    # turn direction sanity: (wr - wl) > 0 should mean w > 0 (CCW)
    turns = [(r["wr"] - r["wl"], r["w"]) for r in steps
             if all(isinstance(r.get(k), (int, float)) for k in ("wl", "wr", "w"))]
    turns = [(d, w) for d, w in turns if abs(d) > 1.0]
    if len(turns) > 20:
        agree = sum(1 for d, w in turns if d * w > 0)
        lines.append(f"  turn direction agreement ((wr-wl) vs yaw rate): "
                     f"{100.0*agree/len(turns):.1f}%  "
                     f"[low means a swapped left/right or a yaw sign flip]")

    states = {}
    for r in steps:
        s = r.get("safety")
        if s:
            states[s] = states.get(s, 0) + 1
    if states:
        lines.append("  safety states: " + ", ".join(
            f"{k} {v} ({100.0*v/len(steps):.1f}%)" for k, v in sorted(states.items())))

    evs = [r for r in records if r.get("type") == "event"]
    if evs:
        kinds = {}
        for e in evs:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        lines.append("  events: " + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items())))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python step_logger.py <log.jsonl>")
        raise SystemExit(2)
    print(summarize(read_log(sys.argv[1])))
