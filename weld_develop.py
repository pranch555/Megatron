"""weld_develop.py - turn an orbit run's raw frames into ordinary images.

    /mnt/ssd/tank_venv/bin/python weld_develop.py /mnt/ssd/weld_captures/orbit_<stamp>
    python3 weld_develop.py <run folder> --best-only --format jpg

Runs anywhere with numpy and opencv (the Jetson, the DGX, a laptop). The
capture writes the sensor's raw Bayer mosaic (images/*.pgm, lossless,
8.5 ms a frame) because a lossless PNG costs 877 ms a frame on the Jetson
(measured 2026-10-02) and would not keep up while driving. This does the
slow part afterwards, off the robot.

The mosaic's layout is read from the run's own meta.json
(`camera.pixel_format`): BayerRG8 up to 2026-10-07, BayerBG8 since the
camera was mounted upside down and the capture turns each frame 180 deg
(blackfly.CAMERA_UPSIDE_DOWN, WELD_INSPECTION.md 8.27). A run with no
meta.json is taken as BayerRG8, which every run before that was.

Output goes to <run>/developed/, one PNG (lossless) per frame by default.
`--best-only` keeps the sharpest frame of each station's burst, by the
`sharp_weld` score frames.jsonl already carries. `--wb gray` applies a
grey-world white balance, because the raw mosaic has none (the camera's own
white balance only acts on its BGR8 output), and the room light read purple
on the first frames (WELD_INSPECTION.md 3a). Nothing in the run folder is
changed except adding developed/.
"""

import argparse
import json
import os
import sys

import numpy as np
import cv2

# GenICam BayerRG (red at 0,0) is OpenCV's BayerBG: OpenCV names the pattern
# by the second row's second and third pixels, so every name is offset by
# one (blackfly.GENICAM_TO_CV2 is the same map). Pinned by
# tests/test_weld_orbit.py group 11 against synthetic mosaics.
DEMOSAIC = {"BayerRG8": cv2.COLOR_BayerBG2BGR_EA,
            "BayerBG8": cv2.COLOR_BayerRG2BGR_EA,
            "BayerGR8": cv2.COLOR_BayerGB2BGR_EA,
            "BayerGB8": cv2.COLOR_BayerGR2BGR_EA}


def pixel_format(run: str) -> str:
    """The run's mosaic layout from its meta.json, BayerRG8 if it has none."""
    try:
        with open(os.path.join(run, "meta.json"), encoding="utf-8") as f:
            fmt = (json.load(f).get("camera") or {}).get("pixel_format") or "BayerRG8"
    except FileNotFoundError:
        return "BayerRG8"
    if fmt not in DEMOSAIC:
        raise ValueError(f"meta.json says {fmt}; no demosaic for it")
    return fmt


def develop(raw: np.ndarray, wb: str, fmt: str = "BayerRG8") -> np.ndarray:
    bgr = cv2.cvtColor(raw, DEMOSAIC[fmt])
    if wb == "gray":
        m = bgr.reshape(-1, 3).mean(axis=0)
        gain = m.mean() / np.maximum(m, 1e-6)
        bgr = np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return bgr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="the run folder (has frames.jsonl and images/)")
    ap.add_argument("--best-only", action="store_true",
                    help="one frame per station: the sharpest of its burst")
    ap.add_argument("--format", choices=("png", "jpg"), default="png")
    ap.add_argument("--wb", choices=("none", "gray"), default="gray")
    args = ap.parse_args()

    path = os.path.join(args.run, "frames.jsonl")
    if not os.path.exists(path):
        sys.exit(f"no frames.jsonl in {args.run}")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    fmt = pixel_format(args.run)
    print(f"mosaic layout {fmt} (from meta.json)")
    if args.best_only:
        best = {}
        for r in rows:
            k = r["station"]
            if k not in best or r.get("sharp_weld", 0) > best[k].get("sharp_weld", 0):
                best[k] = r
        rows = [best[k] for k in sorted(best)]
    out_dir = os.path.join(args.run, "developed")
    os.makedirs(out_dir, exist_ok=True)
    ext = ".png" if args.format == "png" else ".jpg"
    prm = ([cv2.IMWRITE_PNG_COMPRESSION, 3] if ext == ".png"
           else [cv2.IMWRITE_JPEG_QUALITY, 95])
    for i, r in enumerate(rows):
        raw = cv2.imread(os.path.join(args.run, r["file"]), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2:
            print(f"  skipped {r['file']}: not a raw mosaic")
            continue
        name = (f"az{int(round(r['azimuth_deg'])):03d}_s{r['station']:02d}"
                f"_{r.get('burst_index', 0)}{ext}")
        cv2.imwrite(os.path.join(out_dir, name), develop(raw, args.wb, fmt), prm)
        print(f"  [{i + 1}/{len(rows)}] {name}  sharp {r.get('sharp_weld')}  "
              f"weld at px {r.get('weld_px')}")
    print(f"developed {len(rows)} frames into {out_dir}")


if __name__ == "__main__":
    main()
