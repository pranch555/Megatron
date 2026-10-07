# Weld defect detector (YOLOE): spatter, porosity, slag

This folder finds **spatter, porosity and slag** on photos of welds and draws a box round each
one. It is the defect detector from WeldInsight, the weld-inspection booth we built at
L&T Technology Services, packaged to run on its own. On the booth's own photos it gives exactly
the same boxes as the booth does: 186 of 186 on the three example photos here.

The detector is **YOLOE**, Ultralytics' open-vocabulary detector. It was not trained on welds.
It is *told* what each defect looks like by a small set of class vectors, made from boxes we drew
round examples on 10 of our weld photos. Those vectors are in `model/weld_defect_classes.pt`.

## What's in the folder

| | |
|---|---|
| `detect_defects.py` | runs the detector on photos or folders of photos |
| `make_classes.py` | makes your own class vectors from your own boxed examples (optional) |
| `model/yoloe-11s-seg.pt` | YOLOE weights (Ultralytics, unchanged, 28 MB) |
| `model/weld_defect_classes.pt` | what spatter, porosity and slag look like: 3 vectors of 512 numbers, from 10 photos with 227 spatter, 47 porosity and 121 slag boxes |
| `model/settings.json` | the booth's settings: input size, per-class thresholds |
| `examples/input/` | three photos from the booth camera and one phone photo |
| `examples/output/` | what the detector found on them: a drawn photo and a JSON file each |
| `examples/my_examples_template.json` | the file format for `make_classes.py` |
| `requirements.txt` | the Python packages |

## Set up (once)

You need Python 3.10 to 3.12. A GPU (NVIDIA, CUDA) is much faster but not required.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows;  on Linux or Mac: source .venv/bin/activate

# 1. PyTorch, for your machine: pick your OS and CUDA version at https://pytorch.org/get-started/locally/
#    e.g. with an NVIDIA GPU and CUDA 12.6:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
#    or CPU only:
pip install torch torchvision

# 2. the rest
pip install -r requirements.txt
```

Check it works:

```bash
python detect_defects.py examples/input --out my_output
```

Compare `my_output/` with `examples/output/`. The counts should be the same:

| photo | spatter | porosity | slag |
|---|---|---|---|
| booth_spatter_porosity.jpg | 50 | 7 | 6 |
| booth_plate_2.jpg | 101 | 1 | 6 |
| booth_plate_3.jpg | 9 | 4 | 2 |
| phone_too_cold_plate.jpg | 161 | 3 | 14 |

## Run it

```bash
python detect_defects.py photo.jpg
python detect_defects.py folder_of_photos --out results
python detect_defects.py photo.jpg --device cpu
python detect_defects.py photo.jpg --conf porosity=0.08 --conf spatter=0.2
```

| Option | Default | What it does |
|---|---|---|
| `inputs` | | photos, or folders (searched through subfolders) |
| `--out` | `output` | where the results go |
| `--device` | the GPU if there is one | `0` for the first GPU, `cpu` for none |
| `--mode` | `auto` | `whole`: shrink the photo to 1600 px, as the booth does. `tiles`: cut it into 1600 px tiles at full size, so small spatter is not shrunk away. `auto`: whole up to 3200 px, tiles above (a 12 MP phone photo gets tiles) |
| `--conf CLASS=VALUE` | from `settings.json` | change one class's threshold for this run (repeatable) |
| `--classes` | `model/weld_defect_classes.pt` | use other class vectors, e.g. your own from `make_classes.py` |

**For each photo it writes:**
- `<name>_defects.jpg`: the photo with the boxes. Spatter is red, porosity yellow, slag purple, with the counts top left.
- `<name>_defects.json`: every detection, as below. `box` is `[x1, y1, x2, y2]` in the photo's own pixels, and `area_px` is the area of its outline.

```json
{"photo": "booth_plate_3.jpg", "width": 2448, "height": 2048, "mode": "whole", "ms": 87,
 "counts": {"spatter": 9, "porosity": 4, "slag": 2},
 "detections": [{"class": "spatter", "conf": 0.809, "box": [818.5, 560.0, 847.6, 587.5], "area_px": 798}, ...]}
```

**Speed:** on an NVIDIA RTX 4000 Ada laptop GPU, a booth photo takes about 0.1 to 0.25 s once the
model is warm. The first photo takes about 2 s, and a tiled 12 MP phone photo about 2 s. CPU
works but is much slower; we haven't timed it.

## How it decides

- **Input size:** YOLOE looks at the photo at 1600 px (`imgsz`). We measured that smaller sizes
  lose small spatter: on one frame, at the same threshold, 1024 px found 5 spatter, 1280 px 10
  and 1600 px 11.
- **One threshold per class.** The classes don't score on the same scale: spatter scores 0.2 to
  0.9, while porosity rarely reaches 0.15. So it detects at the lowest threshold, then keeps:
  - spatter at 0.12 or more
  - porosity at 0.10 or more
  - slag at 0.12 or more
  
  Tiny blobs (under about 5 px at 1600 px) are dropped.
- **What we measured:**
  - **Porosity**, on a weld left out of the examples (measured with an earlier, smaller example
    set):
    - at 0.12: precision 0.75, recall 0.60;
    - at 0.05: precision 0.65, recall 0.88.
    
    No setting is good at both, so pick by whether a missed pore or a false alarm costs you more.
    With this example set we use 0.10: it finds the clear round pores mid-bead (they score 0.07
    to 0.10) and still puts no false boxes on three clean weld strips.
  - **Slag**, leaving out one photo at a time over 121 boxes: precision 0.58, recall 0.67 at 0.12.
    That precision is a lower bound: by eye, most of the "false" boxes were real slag nobody
    had boxed.
  - **Spatter** wasn't measured against held-back boxes. By eye it is clean at 0.12 on our plates.

## Limits: read before trusting a result

- **It boxes anything in the photo that looks like a defect,** including dust on the table, writing
  on the plate and labels. You can see this in `examples/output/` (specks on the white table,
  boxes on the marker handwriting). Our booth only keeps defects close to a weld bead, found by a
  separate bead model that is **not** in this folder. Crop your photos to the weld, or ignore
  boxes far from it.
- **Tuned for our setup:**
  - camera: a 5 MP machine-vision camera, about 22 px per mm, 112 × 94 mm in view, close-up
    and lit;
  - parts: MIG welds on steel test plates.
  
  Different steel, light, distance or camera may need other thresholds, or your own class
  vectors.
- **Pixels only.** Boxes are in pixels. Sizes in mm need a scale in the photo (our booth uses a
  printed marker), which this folder doesn't do.
- **Not a certified inspection.** It is a fast first look that says where to check.

## Teach it your own welds (optional)

If your welds look different from ours, box examples on your own photos and make your own class
vectors:

1. Draw boxes round examples of each defect on a few of your photos, in any tool that gives
   pixel boxes (for example CVAT, Label Studio or LabelImg). Aim for at least 5 photos and 20 or
   more boxes per class; more is steadier.
2. Write them in the format of `examples/my_examples_template.json`: image path relative to the
   JSON, one `[x1, y1, x2, y2]` box and one label per example. Labels can be any names, such as
   `crack`; every class needs at least one box.
3. Run:
   ```bash
   python make_classes.py my_examples.json --out model/my_classes.pt
   python detect_defects.py my_photos --classes model/my_classes.pt
   ```
4. Add a threshold for each new class to `class_conf` in `model/settings.json` (start at 0.12).
   Then raise it until the false boxes go, and lower it until the misses go.

`make_classes.py` builds vectors the same way ours were built. Run on our 10 example photos, it
gives back `weld_defect_classes.pt` exactly (cosine similarity 1.0 for each class).

## If something goes wrong

- **`CUDA` / `no GPU` errors:** add `--device cpu`, or install the PyTorch build that matches your
  CUDA version.
- **Versions are pinned on purpose:**
  - **`ultralytics==8.4.138`:** a newer version (8.4.143, with a newer PyTorch) ran the same
    frame 3.5 times slower on our machine.
  - **`numpy<2` with `opencv-python<5`:** these two have to move together.
- **If ultralytics starts downloading `mobileclip`** (about 600 MB), something is asking YOLOE for
  text prompts. This folder never does: the class vectors are passed in directly.

## Licence and credit

- **YOLOE and the `ultralytics` package:** by Ultralytics, under AGPL-3.0
  (https://www.ultralytics.com/license). Commercial use needs their licence.
- **The example photos, class vectors and settings:** from the WeldInsight project at L&T
  Technology Services, 6 October 2026.
