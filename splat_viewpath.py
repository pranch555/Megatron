#!/usr/bin/env python3
"""Write the CAPTURE VIEWPOINTS into a trained .ply, as header comments.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python splat_viewpath.py \
        --ply room1.ply --session sessions/cam_2026-09-05_21-25-02

WHY THIS EXISTS, and it is not a nicety.

A gaussian splat is only defined NEAR the viewpoints it was trained on. It is
photorealistic there and degenerates into coloured haze outside, because
nothing ever constrained it outside. A capture that pushed the tank two metres
in one direction therefore supports a narrow corridor of viewpoints and
nothing else.

A .ply carries none of that. It is a bag of gaussians with no record of where
the camera was, so a viewer opening one has no way to know which viewpoints
are meaningful - and every viewer's instinct, including the one in this repo,
is to frame the bounding box from outside, which is exactly where the fit is
worst. The first real reconstruction rendered beautifully from its own capture
path and looked like abstract art in the console, from the same file, on the
same day. That is the whole problem this file solves.

WHY THE PLY HEADER RATHER THAN A SIDECAR. A sidecar is a second file to lose,
to fail to copy, and to teach a file picker about. PLY headers are text, they
carry `comment` lines by specification, and every reader is required to skip
comments it does not understand - so a viewer that knows nothing about this
still loads the file, and one that does gets the path for free. One file, no
new UI, no format fork.

THE PATH IS SMOOTHED AND THINNED, not copied. 277 raw poses is a jittery
trajectory and a large header; a smoothed sample of about 60 glides, and the
smoothing removes the hand-push wobble that would make a viewer lurch.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

import numpy as np

# How many viewpoints to write. Enough to describe the path and to step
# through by hand, few enough that the header stays small: 60 lines of about
# 60 characters is under 4 kB against a file of tens of megabytes.
DEFAULT_VIEWS = 60

# Smoothing window over the raw poses, in samples. A hand push wobbles at
# roughly the rate a person's steps do, and the recording is 5 Hz, so about
# four seconds of window takes that out without flattening the actual route.
SMOOTH_WIN = 21

MARKER = "viewpath"


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Moving average along axis 0, edge-padded so the ends are not pulled in."""
    k = max(1, min(k, len(x)))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(xp[:, i], ker, "valid")
                     for i in range(x.shape[1])], axis=1)


def read_session_poses(session: str, roll_deg: float = 0.0
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """(eyes, forwards) in the world frame, straight from the SESSION.

    Read from the session rather than from the COLMAP model, deliberately.
    `session_to_colmap` already owns the pose chain and is pinned to reduce
    exactly to `colour_fusion.camera_to_odom`, so reusing it means there is
    ONE definition of where the camera was - and no second reader of a binary
    format to get the world-to-camera inversion backwards in, which would put
    the path through the room in reverse.

    Pass the same `--camera-roll-deg` the conversion used, or the path is
    built through a slightly different chain than the splat was trained on.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import session_to_colmap as SC          # noqa: E402

    meta, rows = SC.load_session(session)
    # Both return (value, source): the SOURCE matters, because a session must
    # be read against the numbers it was RECORDED with rather than whatever
    # the JSON files say today.
    mount, _mount_src = SC.mount_from_meta(meta)
    geo = SC.geometry_from_meta(meta)
    frames, _refused, _z = SC.pose_frames(session, rows, mount, geo,
                                          roll_deg=roll_deg)
    eyes = [np.asarray(f.t_wc, dtype=np.float64) for f in frames]
    fwds = [np.asarray(f.r_wc, dtype=np.float64) @ np.array([0.0, 0.0, 1.0])
            for f in frames]
    return np.array(eyes), np.array(fwds)


def build_path(eyes: np.ndarray, fwds: np.ndarray,
               n: int = DEFAULT_VIEWS) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Smoothed, resampled (eye, forward) pairs."""
    if len(eyes) == 0:
        return []
    e = smooth(eyes, SMOOTH_WIN)
    f = smooth(fwds, SMOOTH_WIN)
    nrm = np.linalg.norm(f, axis=1, keepdims=True)
    f = np.divide(f, nrm, out=np.tile(np.array([1.0, 0.0, 0.0]), (len(f), 1)),
                  where=nrm > 1e-9)
    if len(e) == 1:
        return [(e[0], f[0])]
    idx = np.linspace(0, len(e) - 1, min(n, len(e)))
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(e) - 1)
    t = (idx - lo)[:, None]
    E = e[lo] * (1 - t) + e[hi] * t
    F = f[lo] * (1 - t) + f[hi] * t
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    return list(zip(E, F))


def inject(ply_path: str, path: List[Tuple[np.ndarray, np.ndarray]],
           out_path: str = "") -> str:
    """Rewrite `ply_path` with the viewpath in its header.

    The header is ASCII up to and including `end_header`; the body is whatever
    it was, copied byte for byte. Existing viewpath comments are dropped so
    the tool is idempotent - running it twice must not stack two paths, which
    a reader would silently concatenate into a route that teleports.
    """
    with open(ply_path, "rb") as f:
        raw = f.read()
    key = b"end_header"
    cut = raw.find(key)
    if cut < 0:
        raise SystemExit(f"{ply_path}: no end_header, is this a PLY?")
    eol = raw.find(b"\n", cut) + 1
    head = raw[:cut].decode("ascii", "replace")
    body = raw[eol:]

    lines = [ln for ln in head.splitlines()
             if not ln.startswith(f"comment {MARKER}")]
    for e, fw in path:
        lines.append(
            f"comment {MARKER} {e[0]:.4f} {e[1]:.4f} {e[2]:.4f} "
            f"{fw[0]:.4f} {fw[1]:.4f} {fw[2]:.4f}")
    new_head = ("\n".join(lines) + "\nend_header\n").encode("ascii")

    dst = out_path or ply_path
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(new_head)
        f.write(body)
    os.replace(tmp, dst)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, help="the trained .ply to annotate")
    ap.add_argument("--session", required=True,
                    help="the camera session the splat was trained from")
    ap.add_argument("--camera-roll-deg", type=float, default=0.0,
                    help="the same value the conversion used, or the path is "
                         "built through a different chain than the fit")
    ap.add_argument("--views", type=int, default=DEFAULT_VIEWS)
    ap.add_argument("--out", default="", help="default: rewrite in place")
    a = ap.parse_args()

    eyes, fwds = read_session_poses(a.session, a.camera_roll_deg)
    print(f"{len(eyes)} training views")
    path = build_path(eyes, fwds, a.views)
    if not path:
        raise SystemExit("no poses, nothing to write")
    e = np.array([p[0] for p in path])
    print(f"path: {len(path)} viewpoints, "
          f"x {e[:, 0].min():+.2f}..{e[:, 0].max():+.2f}  "
          f"y {e[:, 1].min():+.2f}..{e[:, 1].max():+.2f}  "
          f"z {e[:, 2].min():+.2f}..{e[:, 2].max():+.2f}")
    dst = inject(a.ply, path, a.out)
    print(f"wrote {dst}")
    print("The viewer starts on this path instead of framing the bounding "
          "box from outside, where a splat has nothing to say.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
