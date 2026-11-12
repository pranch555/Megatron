"""weld_send: a lap reaches the DGX bit for bit, or it is not marked sent.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_weld_send.py

Pranav, 2026-10-07: "all that the Jetson has to do is send the images but
there should be no drop in quality." Every check here sends to a LOCAL
folder standing in for the DGX: the copy and the far-side `sha256sum -c` are
the same code either way, only the SSH hop is missing, and that hop cannot
be tested until the DGX accepts this Jetson's key.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import weld_send as S                                         # noqa: E402

fails = []
n_checks = [0]


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def make_lap(root, name, finished=True, age_s=10.0):
    """A small lap folder shaped like weld_orbit_run's: raw frames with
    every byte value in them, frames.jsonl, meta.json."""
    run = os.path.join(root, name)
    os.makedirs(os.path.join(run, "images"))
    for k in range(3):
        with open(os.path.join(run, "images", f"s00_{k}.pgm"), "wb") as f:
            f.write(b"P5\n64 64\n255\n" + bytes((i * 7 + k) % 256 for i in range(4096)))
    with open(os.path.join(run, "frames.jsonl"), "w") as f:
        f.write(json.dumps({"station": 0, "file": "images/s00_0.pgm"}) + "\n")
    meta = {"mode": "orbit"}
    if finished:
        meta["finished"] = "2026-10-07_17-00-00"
    with open(os.path.join(run, "meta.json"), "w") as f:
        json.dump(meta, f)
    t = time.time() - age_s
    for d, _s, ns in os.walk(run):
        for n in ns:
            os.utime(os.path.join(d, n), (t, t))
    return run


def same(a, b):
    return all(open(os.path.join(a, r), "rb").read() == open(os.path.join(b, r), "rb").read()
               for r in S.lap_files(a))


print("\n== where to ==")
check("USER@HOST:/path is remote, a folder is local, C:/x is not a host",
      S.split_dest("pranav@spark:/home/p/w") == ("pranav@spark", "/home/p/w")
      and S.split_dest("/mnt/x") == (None, "/mnt/x")
      and S.split_dest("C:/x") == (None, "C:/x"))
cmd = " ".join(S.verify_cmd("u@h:/w", "orbit_1"))
check("the check runs ON the far side, against its own copies",
      cmd.startswith("ssh ") and "u@h" in cmd and "cd /w/orbit_1 && sha256sum -c" in cmd, cmd)

with tempfile.TemporaryDirectory() as td:
    src, dst = os.path.join(td, "jetson"), os.path.join(td, "dgx")
    os.makedirs(src)
    run = make_lap(src, "orbit_A")
    print("\n== a lap, sent ==")
    ok = S.send(run, dst, log=lambda *_: None)
    got = os.path.join(dst, "orbit_A")
    check("sent, verified, and marked sent", ok and S.already_sent(run, dst))
    check("every file arrives byte for byte (checked independently of the "
          "manifest)", same(run, got))
    check("the manifest lists every file of the lap and nothing else",
          sorted(l.split("  ", 1)[1].strip() for l in
                 open(os.path.join(run, S.MANIFEST))) == S.lap_files(run))
    check("weld_develop.py goes with it, so the DGX can develop the frames",
          os.path.exists(os.path.join(dst, "_tools", "weld_develop.py")))

    print("\n== damage on the far side ==")
    p = os.path.join(got, "images", "s00_1.pgm")
    b = bytearray(open(p, "rb").read())
    b[2000] ^= 1
    open(p, "wb").write(b)
    v = subprocess.run(S.verify_cmd(dst, "orbit_A"), capture_output=True, text=True)
    check("ONE flipped bit in one received frame fails the far-side check",
          v.returncode != 0 and "s00_1.pgm: FAILED" in v.stdout + v.stderr)
    st = os.stat(run + "/images/s00_1.pgm")
    os.utime(p, (st.st_atime, st.st_mtime))       # size AND time unchanged
    ok = S.send(run, dst, log=lambda *_: None)
    check("damage that keeps the size and time is still repaired: re-sent by "
          "CONTENT, checked again, identical", ok and same(run, got))

    print("\n== what is not sent ==")
    live = make_lap(src, "orbit_B", finished=False)
    check("a lap still running (no 'finished' in meta.json) is refused",
          not S.send(live, dst, log=lambda *_: None)
          and not os.path.exists(os.path.join(dst, "orbit_B")))
    fresh = make_lap(src, "orbit_C", age_s=0.0)
    check("a lap whose files changed seconds ago is refused (still closing)",
          not S.finished(fresh)[0])

    print("\n== --new ==")
    import shutil
    shutil.rmtree(fresh)                       # its timing would race the run
    make_lap(src, "orbit_E")
    S.CAPTURES = src
    S.CONFIG = os.path.join(td, "weld_send.json")
    out = subprocess.run([sys.executable, "-c",
                          "import sys; sys.path.insert(0, %r); import weld_send as S; "
                          "S.CAPTURES=%r; S.CONFIG=%r; "
                          "sys.exit(S.main(['--new', '--to', %r]))"
                          % (os.path.dirname(HERE), src, S.CONFIG, dst)],
                         capture_output=True, text=True)
    txt = out.stdout + out.stderr
    check("--new skips the lap already sent there and the one still running, "
          "and sends the rest once finished",
          "orbit_A" not in txt and "orbit_B: not sent" in txt
          and "orbit_E: SENT and verified" in txt,
          txt.strip().replace("\n", " | ")[:300])
    check("--to is remembered for next time",
          json.load(open(S.CONFIG)).get("to") == dst)

print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed")
if fails:
    print("FAILED:")
    for f_ in fails:
        print(f"  {f_}")
sys.exit(1 if fails else 0)
