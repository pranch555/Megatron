"""Make your own class vectors from boxed examples: teach it your welds.

    python make_classes.py my_examples.json --out model/my_classes.pt
    python detect_defects.py photos --classes model/my_classes.pt

my_examples.json lists photos and boxes drawn round examples of each defect, in the photo's
own pixels (x1, y1, x2, y2), one label per box:

    {"refs": [
      {"image": "examples/input/booth_plate_3.jpg",
       "boxes": [[1411, 463, 1528, 552], [1916, 1074, 2004, 1168]],
       "labels": ["spatter", "porosity"]}
    ]}

Image paths are relative to the JSON file. Every class needs at least one box; more photos
with more boxes give steadier vectors (ours: 10 photos, 227 spatter, 47 porosity, 121 slag).
Each photo's boxes are turned into one vector per class by YOLOE's visual-prompt encoder, and
each class's vectors are averaged over the photos - the same way model/weld_defect_classes.pt
was made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Class vectors for detect_defects.py from your own boxed examples.")
    ap.add_argument("examples", help="JSON with photos, boxes and labels (see the top of this file)")
    ap.add_argument("--out", default="model/my_classes.pt")
    ap.add_argument("--classes", help="comma-separated class order (default: as they first appear)")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--imgsz", type=int, default=1600, help="must match settings.json imgsz (1600)")
    a = ap.parse_args()

    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    src = Path(a.examples)
    refs = json.loads(src.read_text())["refs"]
    names = a.classes.split(",") if a.classes else list(dict.fromkeys(lb for r in refs for lb in r["labels"]))
    index = {c: i for i, c in enumerate(names)}
    model = YOLOE(str(HERE / "model" / "yoloe-11s-seg.pt"))
    acc, hits = None, torch.zeros(len(names))

    for r in refs:
        pairs = [(b, index[lb]) for b, lb in zip(r["boxes"], r["labels"]) if lb in index]
        if not pairs:
            continue
        img = cv2.imread(str((src.parent / r["image"]).resolve()), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"cannot read {r['image']}")
        boxes = np.asarray([p[0] for p in pairs], np.float32)
        cls = np.asarray([p[1] for p in pairs], np.int64)
        model.predict(img, visual_prompts={"bboxes": boxes, "cls": cls}, refer_image=img,
                      predictor=YOLOEVPSegPredictor, imgsz=a.imgsz, device=a.device, conf=0.99, verbose=False)
        vpe = model.model.pe[0].detach().float().cpu()          # one row per class in this photo, sorted
        if acc is None:
            acc = torch.zeros(len(names), vpe.shape[-1])
        for row, ci in enumerate(sorted(set(cls.tolist()))):
            acc[ci] += vpe[row]
            hits[ci] += 1
        print(f"  {r['image']}: {len(pairs)} boxes")

    missing = [c for c, h in zip(names, hits) if h == 0]
    if acc is None or missing:
        raise SystemExit(f"every class needs at least one box; none for: {missing or names}")
    pe = F.normalize(acc / hits[:, None], dim=-1, p=2)[None]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"names": names, "pe": pe}, out)
    print(f"{names} -> {out} (class vectors {tuple(pe.shape)})")
    print("Add each class's threshold to model/settings.json class_conf (start at 0.12).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
