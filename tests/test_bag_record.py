"""tools/mid360/bag_record.sh, and run_tank.sh's use of it.

Every --lidar mid360 run now records the LiDAR, the IMU and the pose, because
the 2026-11-09 drive lost its position and nothing had been recorded that
could replay it (CLAUDE.md 48). A recorder is only worth having if it CLOSES
its file: a bag cut off mid-write has no metadata.yaml. So the groups below
are mostly about stopping, with a stand-in `ros2` that records, never writes,
or ignores SIGINT.

POSIX ONLY: process groups, setsid and SIGINT semantics. On Windows it says
so and skips; run it under WSL or on the Jetson.
"""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "tools", "mid360", "bag_record.sh")
RUN_TANK = os.path.join(ROOT, "run_tank.sh")

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


if os.name != "posix" or not shutil.which("setsid") or not shutil.which("timeout"):
    print("  SKIP  needs Linux (setsid, timeout, process groups): the "
          "recorder is NOT tested on this machine. Run it under WSL or on "
          "the Jetson.")
    sys.exit(0)

FAKE_ROS2 = r'''#!/usr/bin/env python3
"""Stands in for `ros2 bag record -o OUT topics...`."""
import os, signal, sys, time
mode = os.environ.get("FAKE_ROS2_MODE", "ok")
args = sys.argv[1:]
out = args[args.index("-o") + 1]
os.makedirs(out, exist_ok=True)
db = os.path.join(out, os.path.basename(out) + "_0.db3")
def close(*_):
    with open(os.path.join(out, "metadata.yaml"), "w") as f:
        f.write("rosbag2_bagfile_information:\n  version: 5\n")
    sys.exit(0)
if mode == "ignore_int":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
elif signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
    # As Python itself does: a SIGINT ignored at startup stays ignored.
    # That is the trap a background job from a script falls into
    # (CLAUDE.md 40.3), so the stand-in must fall into it too.
    signal.signal(signal.SIGINT, close)
with open(db, "ab") as f:
    while True:
        if mode != "silent":
            f.write(b"x" * 4096)
            f.flush()
        time.sleep(0.1)
'''


def env_with_fake(tmp, mode="ok", **extra):
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir, exist_ok=True)
    fake = os.path.join(bindir, "ros2")
    with open(fake, "w") as f:
        f.write(FAKE_ROS2)
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR | stat.S_IXGRP)
    env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"],
               FAKE_ROS2_MODE=mode, MIN_FREE_GB="0", GROW_WAIT_S="1")
    env.update(extra)
    return env


def start(tmp, mode="ok", minutes=60, script=SCRIPT, **extra):
    out = os.path.join(tmp, "bags", "mid360_test")
    log = os.path.join(tmp, "bag.log")
    r = subprocess.run(["bash", script, "start", out, str(minutes), log],
                       capture_output=True, text=True,
                       env=env_with_fake(tmp, mode, **extra), timeout=60)
    return r, out


def stop(pgid, out, script=SCRIPT):
    return subprocess.run(["bash", script, "stop", str(pgid), out],
                          capture_output=True, text=True, timeout=60)


def alive(pgid):
    try:
        os.killpg(int(pgid), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


print("== 1. it records, and Ctrl-C closes the file properly ==")
with tempfile.TemporaryDirectory() as tmp:
    r, out = start(tmp)
    pgid = r.stdout.strip()
    check("start exits 0 and prints a process group id",
          r.returncode == 0 and pgid.isdigit(),
          f"rc {r.returncode} {r.stderr.strip()}")
    if pgid.isdigit():
        check("the recording is growing", os.path.getsize(
            os.path.join(out, "mid360_test_0.db3")) > 0)
        check("it runs in its own process group, apart from this one",
              alive(pgid) and os.getpgid(int(pgid)) != os.getpgid(0))
        cmd = open(f"/proc/{pgid}/cmdline", "rb").read().split(b"\0")
        check("under a time limit of MINUTES x 60 s, by SIGINT",
              cmd[:4] == [b"timeout", b"-s", b"INT", b"3600"], f"{cmd[:6]}")
        s = stop(pgid, out)
        check("stop closes it cleanly", "closed cleanly" in s.stdout, s.stdout)
        check("metadata.yaml is written",
              os.path.exists(os.path.join(out, "metadata.yaml")))
        check("and nothing is left running", not alive(pgid))

print("\n== 2. too little disk: it refuses and starts nothing ==")
with tempfile.TemporaryDirectory() as tmp:
    r, out = start(tmp, MIN_FREE_GB="999999")
    check("exit 3 with the free space named", r.returncode == 3
          and "GB free" in r.stderr, f"rc {r.returncode}: {r.stderr.strip()}")
    check("no recording was created", not os.path.exists(out))

print("\n== 3. a recorder that never writes is stopped and reported ==")
with tempfile.TemporaryDirectory() as tmp:
    r, out = start(tmp, mode="silent")
    check("exit 4, 'did not grow'", r.returncode == 4
          and "did not grow" in r.stderr, f"rc {r.returncode}: {r.stderr.strip()}")
    time.sleep(0.5)
    left = subprocess.run(["pgrep", "-f", os.path.join(tmp, "bags")],
                          capture_output=True, text=True).stdout.split()
    check("and nothing is left running", not left, f"{left}")

print("\n== 4. a recorder that ignores SIGINT is escalated, and SAID so ==")
with tempfile.TemporaryDirectory() as tmp:
    r, out = start(tmp, mode="ignore_int")
    pgid = r.stdout.strip()
    if r.returncode == 0 and pgid.isdigit():
        t0 = time.monotonic()
        s = stop(pgid, out)
        took = time.monotonic() - t0
        check("stop says it needed TERM", "needed TERM" in s.stdout, s.stdout)
        check("and that the file is NOT closed, with the repair command",
              "NOT closed" in s.stdout and "reindex" in s.stdout)
        check("nothing is left running", not alive(pgid))
        check("it gave SIGINT a fair 15 s first, no more",
              14.0 < took < 25.0, f"{took:.1f} s")
    else:
        check("the ignore-SIGINT recorder started", False, r.stderr)

print("\n== 5. the two guards on SIGINT, each one alone ==")
TEXT = open(SCRIPT).read()
NO_LIMIT = 'timeout -s INT "$((minutes * 60))" '
RESTORE = "signal.signal(signal.SIGINT, signal.SIG_DFL)"
check("the script has both guards to take away",
      NO_LIMIT in TEXT and RESTORE in TEXT)
for label, text, closes in (
        ("without the time limit, the SIGINT restore alone still closes it",
         TEXT.replace(NO_LIMIT, ""), True),
        ("without EITHER, the recorder ignores Ctrl-C and is cut off",
         TEXT.replace(NO_LIMIT, "").replace(RESTORE, "pass"), False)):
    with tempfile.TemporaryDirectory() as tmp:
        variant = os.path.join(tmp, "bag_record.sh")
        with open(variant, "w") as f:
            f.write(text)
        r, out = start(tmp, script=variant)
        pgid = r.stdout.strip()
        if not pgid.isdigit():
            check(label, False, f"did not start: {r.stderr.strip()}")
            continue
        s = stop(pgid, out, script=variant)
        clean = "closed cleanly" in s.stdout
        check(label, clean == closes and not alive(pgid), s.stdout.strip())

print("\n== 6. run_tank.sh ==")
r = subprocess.run(["bash", "-n", RUN_TANK], capture_output=True, text=True)
check("it parses", r.returncode == 0, r.stderr)
r = subprocess.run(["bash", RUN_TANK, "--lidar", "mid360", "--help"],
                   capture_output=True, text=True, timeout=30)
check("--help names --no-record and --record-minutes",
      "--no-record" in r.stdout and "--record-minutes" in r.stdout)
r = subprocess.run(["bash", RUN_TANK, "--record-minutes", "abc"],
                   capture_output=True, text=True, timeout=30)
check("--record-minutes refuses a non-number", r.returncode == 2
      and "whole number" in r.stdout, f"rc {r.returncode}")
src = open(RUN_TANK).read()
body = src[src.index("cleanup() {"):src.index("trap 'cleanup; exit 130'")]
check("cleanup closes the recording BEFORE stopping FAST-LIO",
      0 <= body.find("bag_record.sh stop") < body.find("FAST-LIO:$FASTLIO_PID"))
rec_start = src.index("# " + "-" * 64 + " recording")
rec_end = src.index("# " + "-" * 64 + " 3. control")
check("the recording starts only after the clean pose check",
      src.index("    start_mid360_chain\nfi") < src.index("bag_record.sh start"))
check("and a recording that fails is a warning, never a stop",
      "die " not in src[rec_start:rec_end])

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
