"""weld_send.py - send a lap's pictures to the DGX, bit for bit, and prove it.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python weld_send.py --to USER@HOST:/path/weld_runs --new
    /mnt/ssd/tank_venv/bin/python weld_send.py --new          # after the first time
    /mnt/ssd/tank_venv/bin/python weld_send.py /mnt/ssd/weld_captures/orbit_<stamp>

Pranav, 2026-10-07: "i want to send the weld information to the DGX where i
can run the model. all that the Jetson has to do is send the images but
there should be no drop in quality because that's what the model will need
to find spatter and other faults."

NO DROP IN QUALITY, BY CONSTRUCTION. The lap folder is sent exactly as the
capture wrote it: `images/*.pgm` are the camera's own raw BayerRG8 frames,
untouched since the sensor (WELD_INSPECTION.md 3a), with `frames.jsonl`
(pose, gimbal, where the weld is in each frame, sharpness) and `meta.json`.
Nothing is converted, compressed or resized on the Jetson. The DGX makes the
colour pictures (`_tools/weld_develop.py`, sent alongside) and runs the
model on them.

AND PROVED, NOT ASSUMED. Before sending, every file's SHA-256 is written to
`MANIFEST.sha256` in the run folder; after sending, `sha256sum -c` runs ON
THE DGX against the copies it received. Only if every file matches is the
lap marked sent (`SENT.json`, with the destination and the time). A failed
or interrupted send is simply re-run: rsync resumes, and the check repeats.

WHEN. `run_weld.sh` calls this after each lap, before asking for another
(the AMR is stopped then, so the upload cannot slow the gimbal's link), when
a destination is saved in `weld_send.json`. Unreachable, it says so within
seconds and the lap stays on the Jetson; `--new` sends every lap not yet
sent, whenever the DGX is back.

A lap still being written (no `finished` in its meta.json) is never sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = "/mnt/ssd/weld_captures"
CONFIG = os.path.join(HERE, "weld_send.json")
MANIFEST = "MANIFEST.sha256"
SENT = "SENT.json"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=accept-new"]
# What goes with the lap so the DGX can develop it without this repo.
TOOLS = ("weld_develop.py",)
QUIET_S = 3.0                    # no file in the lap changed this recently


# ==========================================================================
# where to
# ==========================================================================

def split_dest(dest: str) -> Tuple[Optional[str], str]:
    """('user@host', '/path') for a remote destination, (None, path) for a
    local one. A Windows-style 'C:/x' is not a host."""
    if ":" in dest and not (len(dest) > 1 and dest[1] == ":"):
        host, path = dest.split(":", 1)
        return host, path
    return None, dest


def load_dest(given: Optional[str]) -> Optional[str]:
    if given:
        return given
    try:
        with open(CONFIG, "r", encoding="utf-8") as f:
            return json.load(f).get("to")
    except (OSError, ValueError):
        return None


def save_dest(dest: str) -> None:
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump({"to": dest, "saved": time.strftime("%Y-%m-%d %H:%M"),
                   "note": "weld_send.py's destination: USER@HOST:/path "
                           "(over SSH) or a local folder"}, f, indent=2)
        f.write("\n")


# ==========================================================================
# the lap folder
# ==========================================================================

def finished(run: str) -> Tuple[bool, str]:
    """Is this lap done being written? (meta.json gets `finished` last)."""
    try:
        with open(os.path.join(run, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False, "no meta.json yet: the lap is still running"
    if not meta.get("finished"):
        return False, "meta.json has no 'finished': the lap is still running"
    newest = max((os.path.getmtime(os.path.join(d, n))
                  for d, _s, ns in os.walk(run) for n in ns
                  if n not in (MANIFEST, SENT)), default=0.0)
    if time.time() - newest < QUIET_S:
        return False, "files changed in the last few seconds: still closing"
    return True, ""


def lap_files(run: str) -> List[str]:
    """Every file of the lap, relative, sorted; not the manifest or marker."""
    out = []
    for d, _subs, names in os.walk(run):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), run)
            if rel in (MANIFEST, SENT):
                continue
            out.append(rel)
    return sorted(out)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(run: str) -> Tuple[int, int]:
    """MANIFEST.sha256 in `sha256sum -c` format. (files, bytes)."""
    files = lap_files(run)
    total = 0
    with open(os.path.join(run, MANIFEST), "w", encoding="utf-8") as f:
        for rel in files:
            p = os.path.join(run, rel)
            total += os.path.getsize(p)
            f.write(f"{sha256(p)}  {rel}\n")
    return len(files), total


def already_sent(run: str, dest: str) -> bool:
    try:
        with open(os.path.join(run, SENT), "r", encoding="utf-8") as f:
            s = json.load(f)
        return s.get("to") == dest and s.get("verified") is True
    except (OSError, ValueError):
        return False


# ==========================================================================
# sending and checking
# ==========================================================================

def run_cmd(cmd: List[str], log=print) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def rsync_cmd(src: str, dest: str, bwlimit_kbps: int = 0,
              by_content: bool = False) -> List[str]:
    """rsync of `src` (a folder, sent AS a folder) into `dest`. `by_content`
    compares every file's contents instead of its size and time, so a copy
    damaged on the far side with its size and time intact is still re-sent."""
    host, path = split_dest(dest)
    cmd = ["rsync", "-a", "--partial", "--mkpath"]
    if by_content:
        cmd.append("--checksum")
    if bwlimit_kbps > 0:
        cmd.append(f"--bwlimit={int(bwlimit_kbps)}")
    if host:
        cmd += ["-e", "ssh " + " ".join(SSH_OPTS)]
    cmd += [src.rstrip("/"), (f"{host}:{path}" if host else path).rstrip("/") + "/"]
    return cmd


def verify_cmd(dest: str, run_name: str) -> List[str]:
    """`sha256sum -c` on the RECEIVING side, against its own copies."""
    host, path = split_dest(dest)
    inner = (f"cd {shlex.quote(os.path.join(path, run_name))} && "
             f"sha256sum -c --quiet {MANIFEST}")
    if host:
        return ["ssh", *SSH_OPTS, host, inner]
    return ["bash", "-c", inner]


def reachable(dest: str) -> Tuple[bool, str]:
    host, path = split_dest(dest)
    if not host:
        return True, ""
    r = run_cmd(["ssh", *SSH_OPTS, host, "true"])
    if r.returncode == 0:
        return True, ""
    why = (r.stderr or r.stdout).strip().splitlines()
    return False, (why[-1] if why else f"ssh exit {r.returncode}")


def send(run: str, dest: str, bwlimit_kbps: int = 0, force: bool = False,
         log=print) -> bool:
    run = os.path.abspath(run.rstrip("/"))
    name = os.path.basename(run)
    ok, why = finished(run)
    t_wait = time.monotonic() + 3 * QUIET_S     # just ended: let it close
    while not ok and "closing" in why and time.monotonic() < t_wait:
        time.sleep(0.5)
        ok, why = finished(run)
    if not ok and not force:
        log(f"  {name}: not sent, {why}")
        return False
    t0 = time.monotonic()
    n, total = write_manifest(run)
    log(f"  {name}: {n} files, {total / 1e6:.1f} MB, sending to {dest}")
    r = run_cmd(rsync_cmd(run, dest, bwlimit_kbps))
    if r.returncode != 0:
        log(f"  {name}: rsync FAILED: {(r.stderr or r.stdout).strip()[-400:]}")
        return False
    host, path = split_dest(dest)
    for tool in TOOLS:                       # small, so always refreshed
        src = os.path.join(HERE, tool)
        if os.path.exists(src):
            run_cmd(rsync_cmd(src, f"{host}:{path}/_tools" if host
                              else os.path.join(path, "_tools"), bwlimit_kbps))
    v = run_cmd(verify_cmd(dest, name))
    if v.returncode != 0:
        # A copy there that does not match: send again comparing CONTENTS,
        # then check once more. Two failures in a row is reported, not hidden.
        log(f"  {name}: the far side's check failed; re-sending by content")
        r = run_cmd(rsync_cmd(run, dest, bwlimit_kbps, by_content=True))
        v = run_cmd(verify_cmd(dest, name))
    secs = time.monotonic() - t0
    if v.returncode != 0:
        log(f"  {name}: arrived, but the check on the far side FAILED; "
            f"NOT marked sent. Run it again.\n    "
            f"{(v.stdout + v.stderr).strip()[-600:]}")
        return False
    with open(os.path.join(run, SENT), "w", encoding="utf-8") as f:
        json.dump({"to": dest, "sent": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "files": n, "bytes": total, "seconds": round(secs, 1),
                   "verified": True,
                   "how": "every file's SHA-256 matched on the receiving "
                          "side (sha256sum -c MANIFEST.sha256 there)"},
                  f, indent=2)
        f.write("\n")
    log(f"  {name}: SENT and verified bit for bit on the far side, "
        f"{total / 1e6:.1f} MB in {secs:.1f} s")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", help="lap folders to send")
    ap.add_argument("--new", action="store_true",
                    help=f"every finished lap in {CAPTURES} not yet sent there")
    ap.add_argument("--to", default=None,
                    help="USER@HOST:/path on the DGX (or a local folder). "
                         "Saved in weld_send.json for next time")
    ap.add_argument("--bwlimit", type=int, default=0, metavar="KBPS",
                    help="cap the upload, KB/s (0 = none)")
    ap.add_argument("--force", action="store_true",
                    help="send even a lap that does not look finished")
    a = ap.parse_args(argv)

    dest = load_dest(a.to)
    if not dest:
        print("say where to send them once: --to USER@HOST:/path/weld_runs "
              "(it is remembered in weld_send.json)")
        return 2
    if a.to:
        save_dest(a.to)
    runs = list(a.runs)
    if a.new:
        for n in sorted(os.listdir(CAPTURES)):
            p = os.path.join(CAPTURES, n)
            if (n.startswith(("orbit_", "track_")) and os.path.isdir(p)
                    and os.path.isdir(os.path.join(p, "images"))
                    and not already_sent(p, dest)):
                runs.append(p)
    if not runs:
        print("nothing to send")
        return 0
    ok, why = reachable(dest)
    if not ok:
        host, _p = split_dest(dest)
        print(f"cannot reach {host}: {why}\n"
              f"  Is the DGX on and on Tailscale, and does it accept this "
              f"Jetson's key? On the DGX, add this line to "
              f"~/.ssh/authorized_keys:\n    "
              + open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
              + "\n  The laps stay here; `weld_send.py --new` sends them later.")
        return 1
    good = sum(send(r, dest, a.bwlimit, a.force) for r in runs)
    print(f"{good} of {len(runs)} lap(s) sent and verified")
    if good:
        host, path = split_dest(dest)
        print(f"\non the DGX, for a lap:\n"
              f"  python {path}/_tools/weld_develop.py {path}/<lap> --best-only\n"
              f"  python detect_defects.py {path}/<lap>/developed "
              f"--out {path}/<lap>/defects --mode tiles")
    return 0 if good == len(runs) else 1


if __name__ == "__main__":
    sys.exit(main())
