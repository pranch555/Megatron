"""Measure the D455's tilt from its OWN depth, by fitting the floor plane.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_camera_tilt.py

Point the camera at a stretch of CLEAR FLOOR and run it. No ROS, no motors,
no LiDAR - it is the camera alone.

WHY NOT A PHONE. A phone's inclinometer measures the phone, and getting the
phone parallel to the optical axis is the whole difficulty: the D455's front
face is not its optical axis and the case has no reference surface. This
measures the axis that actually projects colour, which is the one the fusion
uses. It is also CLAUDE.md 12.2's rule - measure the constant from the data
rather than typing it - applied to the one sensing constant on the camera
path that is still a human's number.

THE SIGN, DERIVED RATHER THAN GUESSED. The RealSense optical frame is +X
right, +Y DOWN, +Z forward. Write the floor normal (pointing up) as `n`.
With the camera pitched DOWN by t, world-up seen from the camera leans
BACKWARD, so:

    n = (0, -cos t, -sin t)      n[1] < 0 always;  n[2] < 0 when tilted down

    tilt_down_deg = degrees(asin(-n[2]))     positive = nose down

which is `CameraMount.tilt_zero_deg`'s convention exactly (down-positive,
colour_fusion.py:412). At t = 0 it reads 0, and the sign follows from the
geometry rather than from a coin flip.

THE CONTROL, AND IT IS WHAT MAKES THIS A MEASUREMENT. A plane fit will
happily fit a table top, a rug edge, or a wall, and report a confident angle
about the wrong surface. So the fit is REJECTED unless the implied camera
height above the plane it found lands near the known mount height. If the
tilt is right but the height reads 0.12 m, it fitted something on the floor;
if it reads 1.1 m, it fitted a desk. That check costs nothing and it is the
difference between a number and an opinion (CLAUDE.md 19.3).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

CAMERA_HEIGHT_M = 0.4064        # colour_fusion.CameraMount.base_z_m
HEIGHT_TOL_M = 0.08             # how far the control may miss before refusing
RANSAC_ITERS = 400
INLIER_TOL_M = 0.015


def fit_plane(pts: np.ndarray, rng: np.random.Generator):
    """RANSAC a plane, then least-squares refit on its inliers.

    Returns (n, centroid, inlier_mask, rms) with |n| = 1 and n[1] < 0, i.e.
    the normal is oriented UP in the camera's own frame.
    """
    best_n = best_c = None
    best_cnt = -1
    n_pts = len(pts)
    for _ in range(RANSAC_ITERS):
        i = rng.choice(n_pts, 3, replace=False)
        a, b, c = pts[i]
        nrm = np.cross(b - a, c - a)
        norm = np.linalg.norm(nrm)
        if norm < 1e-9:
            continue
        nrm = nrm / norm
        cnt = int(np.count_nonzero(np.abs((pts - a) @ nrm) < INLIER_TOL_M))
        if cnt > best_cnt:
            best_cnt, best_n, best_c = cnt, nrm, a
    if best_n is None:
        return None
    inl = np.abs((pts - best_c) @ best_n) < INLIER_TOL_M
    sel = pts[inl]
    if len(sel) < 200:
        return None
    # Least squares refit: the normal is the smallest singular direction.
    cen = sel.mean(axis=0)
    _, _, vt = np.linalg.svd(sel - cen, full_matrices=False)
    n = vt[-1] / np.linalg.norm(vt[-1])
    if n[1] > 0:                       # orient UP: +Y is DOWN in optical
        n = -n
    rms = float(np.sqrt(np.mean(((sel - cen) @ n) ** 2)))
    return n, cen, inl, rms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--height", type=float, default=CAMERA_HEIGHT_M,
                    help="known mount height, used as the CONTROL")
    ap.add_argument("--min-range", type=float, default=0.30)
    ap.add_argument("--max-range", type=float, default=4.0)
    ap.add_argument("--bottom-frac", type=float, default=0.55,
                    help="fraction of the image, from the bottom, searched "
                         "for the floor")
    ap.add_argument("--write", action="store_true",
                    help="write tilt_zero_deg into tank_camera_mount.json, "
                         "which the control node loads by itself. Every other "
                         "calibration on this robot does this (CLAUDE.md "
                         "11.6): a number a human has to copy is a number "
                         "that will one day be copied wrong, or not at all.")
    ap.add_argument("--live", action="store_true",
                    help="measure forever, one line a second, so the camera "
                         "can be ROTATED ON ITS MOUNT against a moving "
                         "readout instead of by guess-and-check. Ctrl-C to "
                         "stop. Aim for roll near zero.")
    a = ap.parse_args()

    from pi_camera_node import RealSenseSource
    src = RealSenseSource(848, 480, 30)
    intr = src.intrinsics
    fx, fy = intr["fx"], intr["fy"]
    ppx, ppy = intr["ppx"], intr["ppy"]
    w, h = intr["width"], intr["height"]
    print(f"D455 {w}x{h}  fx {fx:.1f} fy {fy:.1f}  ppx {ppx:.1f} ppy {ppy:.1f}"
          f"  depth_scale {src.depth_scale:.6f}")
    print(f"control: the floor must come out {a.height:.4f} m below the lens, "
          f"+/- {HEIGHT_TOL_M*100:.0f} cm\n")

    if a.live:
        print("LIVE. Rotate the camera on its mount until ROLL reads near "
              "zero, then Ctrl-C and re-run with --write.")
        print("A physical fix beats a software one here: rotating takes the "
              "error to zero EVERYWHERE, while a correction term is exact "
              "only where it was solved (CLAUDE.md 19.5b).\n")
    v0 = int(h * (1.0 - a.bottom_frac))
    vv, uu = np.mgrid[v0:h, 0:w]
    dx = (uu - ppx) / fx
    dy = (vv - ppy) / fy
    rng = np.random.default_rng(0)

    print(f"{'#':>3}  {'tilt down':>10}  {'roll':>8}  {'height':>8}  "
          f"{'inliers':>8}  {'rms':>7}   verdict")
    rows = []
    # `--live` runs until Ctrl-C so the camera can be TWISTED against a moving
    # readout. The rows are identical either way; only how many there are and
    # what ends the loop differ.
    def _frames():
        k = 0
        while a.live or k < a.frames:
            yield k
            k += 1

    try:
      for k in _frames():
          got = src.read(2000)
          if got is None:
              print(f"{k+1:>3}  no frame")
              continue
          _, depth, _ = got
          z = depth[v0:, :].astype(np.float32) * src.depth_scale
          ok = (z > a.min_range) & (z < a.max_range)
          if int(ok.sum()) < 500:
              print(f"{k+1:>3}  only {int(ok.sum())} valid depth pixels in the "
                    f"search band - point it at floor")
              continue
          pts = np.stack([dx[ok] * z[ok], dy[ok] * z[ok], z[ok]], axis=1)
          fit = fit_plane(pts.astype(np.float64), rng)
          if fit is None:
              print(f"{k+1:>3}  no plane")
              continue
          n, cen, inl, rms = fit
          tilt = math.degrees(math.asin(max(-1.0, min(1.0, -n[2]))))
          roll = math.degrees(math.asin(max(-1.0, min(1.0, -n[0]))))
          height = -float(n @ cen)
          frac = float(inl.mean())
          good = abs(height - a.height) <= HEIGHT_TOL_M
          print(f"{k+1:>3}  {tilt:>+9.2f}d  {roll:>+7.2f}d  {height:>7.4f}m  "
                f"{frac:>7.1%}  {rms*1000:>6.1f}mm   "
                f"{'floor' if good else 'NOT THE FLOOR - rejected'}")
          if good:
              rows.append((tilt, roll, height))

    except KeyboardInterrupt:
        if not a.live:
            raise
        print("\n(stopped)")
    finally:
        src.close()
    print()
    if len(rows) < 3:
        print(f"REFUSING A NUMBER: only {len(rows)} of {a.frames} fits passed "
              f"the height control.")
        print("Point the camera at a clear stretch of floor 0.6 to 2 m ahead "
              "and run it again.")
        print("A tilt from a plane that is not the floor is worse than no "
              "measurement at all.")
        return 1
    t = np.array([r[0] for r in rows])
    r = np.array([r[1] for r in rows])
    hh = np.array([r[2] for r in rows])
    print(f"{len(rows)} of {a.frames} fits passed the control.")
    print(f"  tilt down   {t.mean():+.2f} deg   sd {t.std():.2f}   "
          f"range {t.min():+.2f} to {t.max():+.2f}")
    print(f"  roll        {r.mean():+.2f} deg   sd {r.std():.2f}    "
          f"(NOT modelled - colour_fusion.load_mount docstring)")
    print(f"  height      {hh.mean():.4f} m    sd {hh.std():.4f}   "
          f"vs {a.height:.4f} assumed")
    print()
    print("Put this in tank_camera_mount.json as tilt_zero_deg:")
    print(f"    \"tilt_zero_deg\": {t.mean():.2f}")
    print("Positive is NOSE DOWN. Leave calibrated false - this is one pose, "
          "and REALSENSE_PLAN 2.1 wants a board at five or six.")

    if a.write:
        # MERGE, never overwrite. The file also carries the mount POSITION,
        # which this tool does not measure, so rewriting it wholesale would
        # silently discard a calibration that took a tape measure. `calibrated`
        # is deliberately NOT set: this is one pose from one instrument and
        # REALSENSE_PLAN 2.1 wants a board solved at five or six, so the
        # launch banner must keep warning.
        try:
            with open(MOUNT_PATH, "r", encoding="utf-8") as f:
                cal = json.load(f)
        except FileNotFoundError:
            cal = {}
        cal["tilt_zero_deg"] = round(float(t.mean()), 2)
        cal["method"] = ("measure_camera_tilt.py - RANSAC floor-plane fit "
                         "from the D455's own depth")
        cal["measured"] = time.strftime("%Y-%m-%d %H:%M")
        cal["notes"] = (
            f"tilt {t.mean():+.2f} deg down, sd {t.std():.2f} over {len(rows)} "
            f"frames. CONTROL: the fitted floor came out {hh.mean():.4f} m "
            f"below the lens against {a.height:.4f} assumed, so the plane "
            f"really is the floor. Roll measured {r.mean():+.2f} deg "
            f"(sd {r.std():.2f}) and is NOT modelled - CameraMount has no "
            f"roll term, so that error is uncorrected. calibrated stays false: "
            f"the POSITION is still tape and REALSENSE_PLAN 2.1 wants a board "
            f"at five or six pan/tilt pairs.")
        cal.setdefault("calibrated", False)
        with open(MOUNT_PATH, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2)
            f.write("\n")
        print()
        print(f"WROTE {MOUNT_PATH}: tilt_zero_deg {cal['tilt_zero_deg']:+.2f}. "
              f"The node loads it by itself; nothing to copy.")
        if abs(r.mean()) > 1.0:
            print(f"ROLL IS {r.mean():+.2f} DEG AND NOTHING CORRECTS IT. At "
                  f"3 m that is {abs(math.radians(r.mean())) * 3.0 * 0.995 * 100:.0f}"
                  f" cm at the frame edges, zero at the centre. Rotate the "
                  f"camera on its mount and re-run: --live gives a moving "
                  f"readout to twist against.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
