"""Find spatter, porosity and slag on weld photos with YOLOE.

    python detect_defects.py examples/input
    python detect_defects.py my_photo.jpg --out results --device cpu

For each photo it writes <name>_defects.jpg (boxes drawn) and <name>_defects.json (every
detection) into --out, and prints the counts.

How it works: YOLOE (Ultralytics' open-vocabulary detector) is told what spatter, porosity and
slag look like by a small tensor of class vectors (model/weld_defect_classes.pt), made from
boxed examples on 10 of our weld photos. The settings in model/settings.json are the ones the
inspection booth runs with. See README.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLOUR = {"spatter": (59, 59, 255), "porosity": (0, 230, 255), "slag": (255, 140, 185)}   # BGR


def load_model(device: str, class_file: Path):
    from ultralytics import YOLOE

    settings = json.loads((HERE / "model" / "settings.json").read_text())
    classes = torch.load(class_file, map_location="cpu", weights_only=True)
    settings["classes"] = list(classes["names"])
    model = YOLOE(str(HERE / "model" / "yoloe-11s-seg.pt"))
    # The class vectors are given directly, so YOLOE never needs its text model (MobileCLIP).
    model.set_classes(classes["names"], classes["pe"])
    return model, settings


def precision_kwargs(device: str) -> dict:
    """fp16 on a GPU, spelled the way this ultralytics version wants it."""
    if device == "cpu":
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": "fp16"}
    except Exception:
        pass
    return {"half": True}


def predict(model, img: np.ndarray, s: dict, device: str, min_area: float) -> list[dict]:
    """One pass. Detect at the lowest threshold any class asks for, then filter per class:
    the classes do not share a confidence scale (spatter scores 0.2-0.9, porosity rarely 0.15)."""
    lowest = min([s["conf"]] + list(s["class_conf"].values()))
    r = model.predict(img, conf=lowest, iou=s["iou"], imgsz=s["imgsz"], max_det=s["max_det"],
                      device=device, retina_masks=True, agnostic_nms=False, verbose=False,
                      **precision_kwargs(device))[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    names = r.names if isinstance(r.names, dict) else dict(enumerate(r.names))
    masks = r.masks.data.cpu().numpy() if r.masks is not None else None
    out = []
    for i, (box, conf, c) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                           r.boxes.cls.cpu().numpy().astype(int))):
        name = str(names[int(c)])
        if conf < s["class_conf"].get(name, s["conf"]):
            continue
        area = float((masks[i] > 0.5).sum()) if masks is not None else float((box[2] - box[0]) * (box[3] - box[1]))
        if area < min_area:
            continue
        out.append({"class": name, "conf": round(float(conf), 3), "box": [float(v) for v in box], "area_px": area})
    return out


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def positions(n: int, tile: int, overlap: float) -> list[int]:
    if n <= tile:
        return [0]
    k = int(np.ceil((n - tile) / (tile * (1 - overlap)))) + 1
    return [int(round(v)) for v in np.linspace(0, n - tile, k)]


def detect(model, img: np.ndarray, s: dict, device: str, mode: str) -> tuple[list[dict], str]:
    h, w = img.shape[:2]
    # The booth's frames are 2448 x 2048 and get shrunk to 1600 px before the model sees them;
    # the examples were made that way, at about 14 pixels per mm. min_area_px is at full sensor
    # resolution, so it shrinks with the frame.
    work = s["work_long_side"]
    min_area_work = s["min_area_px_full_res"] * (work / 2448) ** 2
    if mode == "auto":
        mode = "whole" if max(h, w) <= 2 * work else "tiles"
    if mode == "whole":
        k = min(1.0, work / max(h, w))
        small = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
        dets = predict(model, small, s, device, min_area_work)
        for d in dets:
            d["box"] = [v / k for v in d["box"]]
            d["area_px"] = d["area_px"] / (k * k)
        return dets, "whole"
    # A large photo (a 12 MP phone photo, say) at its own resolution, in booth-sized tiles, so
    # small spatter is not shrunk away; the same defect seen by two tiles is kept once.
    tile, found = work, []
    for y in positions(h, tile, 0.15):
        for x in positions(w, tile, 0.15):
            for d in predict(model, img[y:y + tile, x:x + tile], s, device, min_area_work):
                b = d["box"]
                d["box"] = [b[0] + x, b[1] + y, b[2] + x, b[3] + y]
                found.append(d)
    found.sort(key=lambda d: -d["conf"])
    keep = []
    for d in found:
        if not any(k["class"] == d["class"] and iou(k["box"], d["box"]) > 0.4 for k in keep):
            keep.append(d)
    return keep, "tiles"


def draw(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img.copy()
    t = max(2, round(max(img.shape[:2]) / 900))
    for d in sorted(dets, key=lambda d: d["conf"]):
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOUR.get(d["class"], (255, 255, 255)), t)
    counts = {c: sum(d["class"] == c for d in dets) for c in COLOUR}
    y = 14 + 16 * t
    for c, n in counts.items():
        cv2.putText(out, f"{c}: {n}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 0, 0), 3 * t, cv2.LINE_AA)
        cv2.putText(out, f"{c}: {n}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, COLOUR[c], t, cv2.LINE_AA)
        y += 18 * t
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Find spatter, porosity and slag on weld photos (YOLOE).")
    ap.add_argument("inputs", nargs="+", help="photos, or folders of photos")
    ap.add_argument("--out", default="output", help="where the drawn photos and JSON go (default: output)")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                    help="0 for the first GPU, or cpu (default: GPU if there is one)")
    ap.add_argument("--mode", choices=["auto", "whole", "tiles"], default="auto",
                    help="whole: shrink to 1600 px like the booth; tiles: 1600 px tiles at full size; "
                         "auto: whole up to 3200 px, tiles above")
    ap.add_argument("--conf", action="append", default=[], metavar="CLASS=VALUE",
                    help="override a class's threshold, e.g. --conf porosity=0.08 (repeatable)")
    ap.add_argument("--classes", default=str(HERE / "model" / "weld_defect_classes.pt"),
                    help="class vectors (default: ours; make your own with make_classes.py)")
    a = ap.parse_args()

    paths = []
    for p in map(Path, a.inputs):
        paths += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS) if p.is_dir() else [p]
    if not paths:
        print("no photos found"); return 1
    model, s = load_model(a.device, Path(a.classes))
    for kv in a.conf:
        c, v = kv.split("=")
        s["class_conf"][c.strip()] = float(v)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"{len(paths)} photo(s), device {a.device}, thresholds {s['class_conf']}")
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  {p.name}: could not read"); continue
        t0 = time.time()
        dets, used = detect(model, img, s, a.device, a.mode)
        ms = int((time.time() - t0) * 1000)
        counts = {c: sum(d["class"] == c for d in dets) for c in s["classes"]}
        cv2.imwrite(str(out / f"{p.stem}_defects.jpg"), draw(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / f"{p.stem}_defects.json").write_text(json.dumps(
            {"photo": p.name, "width": img.shape[1], "height": img.shape[0], "mode": used, "ms": ms,
             "counts": counts, "detections": [{**d, "box": [round(v, 1) for v in d["box"]], "area_px": round(d["area_px"])}
                                              for d in dets]}, indent=1))
        print(f"  {p.name}: {counts}  ({used}, {ms} ms)")
    print(f"written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
