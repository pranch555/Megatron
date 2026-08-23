"""read_events.py - read a training run's tensorboard event file, no tensorboard.

    python3 read_events.py logs/tank_v2/<timestamp>
    python3 read_events.py logs/tank_v2/<timestamp> --tags progress,arrival
    python3 read_events.py logs/tank_v2/<timestamp> --every 20

WHY THIS EXISTS. tensorboard's own EventAccumulator imports a compat stub that
uses np.string_, removed in NumPy 2.0, so on any machine with NumPy 2 the
reader raises AttributeError even though the WRITER works fine (train_v2.py
hides tensorflow for a sibling reason). CLAUDE.md 15.1 had to establish which
tree a checkpoint came from by counting reward tags in an event file, so being
able to read one without a working tensorboard is worth forty lines.

The file is a TFRecord stream: for each record, a little-endian uint64 length,
a uint32 CRC of that length, `length` bytes of a serialised Event protobuf,
and a uint32 CRC of the data. CRCs are masked CRC32C; they are skipped here
rather than checked, and a truncated final record (a killed run) is ignored.

Only what is needed is decoded - Event.step (field 2, varint) and
Event.summary (field 5) -> Summary.value (field 1) -> Value.tag (field 1,
string) and Value.simple_value (field 2, float). Every other field is skipped
by wire type, so unknown fields cost nothing.
"""

import argparse
import glob
import os
import struct
import sys


def _varint(buf, i):
    r = s = 0
    while True:
        b = buf[i]; i += 1
        r |= (b & 0x7F) << s
        if not b & 0x80:
            return r, i
        s += 7


def _fields(buf, start=0, end=None):
    """Yield (field_number, wire_type, payload_or_value, next_index)."""
    i, end = start, len(buf) if end is None else end
    while i < end:
        key, i = _varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i); yield fn, wt, v
        elif wt == 1:
            yield fn, wt, buf[i:i + 8]; i += 8
        elif wt == 2:
            n, i = _varint(buf, i); yield fn, wt, buf[i:i + n]; i += n
        elif wt == 5:
            yield fn, wt, buf[i:i + 4]; i += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")


def read_event_file(path):
    """Yield (step, tag, value) for every scalar in the file."""
    with open(path, "rb") as f:
        blob = f.read()
    i, n = 0, len(blob)
    while i + 12 <= n:
        (ln,) = struct.unpack_from("<Q", blob, i)
        if i + 12 + ln > n:            # truncated tail: a killed run
            break
        rec = blob[i + 12:i + 12 + ln]
        i += 12 + ln + 4
        step = 0
        summaries = []
        for fn, wt, v in _fields(rec):
            if fn == 2 and wt == 0:
                step = v
            elif fn == 5 and wt == 2:
                summaries.append(v)
        for s in summaries:
            for fn, wt, v in _fields(s):
                if fn != 1 or wt != 2:
                    continue
                tag, val = None, None
                for f2, w2, v2 in _fields(v):
                    if f2 == 1 and w2 == 2:
                        tag = v2.decode("utf-8", "replace")
                    elif f2 == 2 and w2 == 5:
                        (val,) = struct.unpack("<f", v2)
                if tag is not None and val is not None:
                    yield step, tag, val


def load(run_dir):
    """{tag: {step: value}} for a run directory or a single event file."""
    if os.path.isdir(run_dir):
        files = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
        if not files:
            raise SystemExit(f"no event file in {run_dir}")
    else:
        files = [run_dir]
    out = {}
    for p in files:
        for step, tag, val in read_event_file(p):
            out.setdefault(tag, {})[step] = val
    return out


DEFAULT = ["Mean reward", "Reward / progress", "Reward / action_oob",
           "Reward / arrival", "Reward / collision", "Curriculum / mean_level",
           "Policy / mean_noise_std", "Train/mean_reward",
           "Train/mean_episode_length"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="run directory or event file")
    ap.add_argument("--tags", default="", help="comma-separated substrings to match")
    ap.add_argument("--every", type=int, default=10, help="print every Nth step")
    ap.add_argument("--list", action="store_true", help="just list the tags")
    a = ap.parse_args()

    data = load(a.run)
    if a.list:
        for t in sorted(data):
            print(f"  {t:42s} {len(data[t])} points")
        return 0

    if a.tags:
        want = [t for t in sorted(data)
                if any(s.strip().lower() in t.lower() for s in a.tags.split(","))]
    else:
        want = [t for t in DEFAULT if t in data] or sorted(data)
    if not want:
        print("no matching tags; --list to see what is there")
        return 1

    steps = sorted({s for t in want for s in data[t]})
    steps = [s for s in steps if s % a.every == 0] or steps
    short = [t.split("/")[-1].strip()[:11] for t in want]
    print("  step " + "".join(f"{h:>13s}" for h in short))
    for s in steps:
        row = "".join(f"{data[t][s]:13.4f}" if s in data[t] else f"{'-':>13s}"
                      for t in want)
        print(f"{s:6d} {row}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
