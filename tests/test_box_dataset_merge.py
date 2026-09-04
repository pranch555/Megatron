"""test_box_dataset_merge.py - the Colab notebook's dataset merge, on a
synthetic Roboflow-shaped tree.

    cd /Users/pranav/Downloads/Megatron
    python3 tests/test_box_dataset_merge.py

WHY THIS EXISTS. `Box_Detector_Train.ipynb` merges the Roboflow Universe
datasets listed in its config cell into one single-class set, and every one of its interesting steps is a
silent-failure shape this project has been bitten by before: a class filter that
keeps the wrong class, a polygon that becomes the wrong box, a duplicate image
that leaks an evaluation frame into train, a split carve that fires on datasets
that did not need it. None of those raise. They all produce a dataset that
trains fine and a model that is quietly worse.

The code under test is EXECUTED OUT OF THE NOTEBOOK, not copied here, so the
notebook cannot drift away from what this asserts.

Two defects were found by writing it, and both would have shipped:

  1. the split carve parsed the dataset out of the filename with
     `fn.split("__")[0]`, but the slug is "workspace__project" and already
     contains "__". Every dataset looked like it had no valid split, so every
     one had 10 percent carved off train ON TOP of the valid split it already
     had.
  2. an out-of-range label (cx 1.4) was clamped at the CENTRE, which slides a
     box that lies entirely outside the frame onto the edge and keeps it as a
     real annotation. Corners are clamped now, so it collapses to zero area and
     the degenerate test drops it, while a partly-out box is correctly clipped.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(HERE, "Box_Detector_Train.ipynb")

fails = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def cell_containing(nb, marker):
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if marker in src:
            return src
    raise AssertionError(f"no code cell contains {marker!r}")


def build_tree(raw):
    def mk(slug, names, splits):
        root = os.path.join(raw, slug)
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "data.yaml"), "w") as f:
            f.write("names:\n" + "".join(f"  - {n}\n" for n in names))
        for sp, items in splits.items():
            for stem, lines, tag in items:
                os.makedirs(os.path.join(root, sp, "images"), exist_ok=True)
                os.makedirs(os.path.join(root, sp, "labels"), exist_ok=True)
                with open(os.path.join(root, sp, "images", stem + ".jpg"), "wb") as f:
                    f.write(b"FAKEIMG" + tag.encode())
                with open(os.path.join(root, sp, "labels", stem + ".txt"), "w") as f:
                    f.write("\n".join(lines) + "\n")

    # A: single class, has its own valid split. "shared" also lives in B.
    mk("wsA__boxes", ["Box"], {
        "train": [("a1", ["0 0.5 0.5 0.2 0.3"], "A1"),
                  ("shared", ["0 0.4 0.4 0.1 0.1"], "SHARED")],
        "valid": [("a2", ["0 0.5 0.5 0.4 0.4"], "A2")],
    })
    # B: three classes, only index 2 is a box.
    mk("wsB__multi", ["person", "pallet", "cardboard box"], {
        "train": [("b1", ["0 0.1 0.1 0.1 0.1",
                          "2 0.6 0.6 0.2 0.2",
                          "1 0.9 0.9 0.1 0.1"], "B1"),
                  ("shared", ["2 0.4 0.4 0.1 0.1"], "SHARED")],
        "valid": [("b2", ["2 0.5 0.5 0.3 0.3"], "B2")],
    })
    # C: SEGMENTATION polygons, and NO valid split at all.
    poly = "0 0.20 0.30 0.60 0.30 0.60 0.70 0.20 0.70"
    mk("wsC__seg", ["box"], {
        "train": [(f"c{i}", [poly], f"C{i}") for i in range(20)],
    })
    # D: a degenerate label, a fully-out label, a partly-out label, a negative.
    mk("wsD__junk", ["box"], {
        "train": [("d1", ["0 0.5 0.5 0.0000001 0.5", "0 1.4 0.5 0.2 0.2"], "D1"),
                  ("d3", ["0 0.95 0.5 0.2 0.4"], "D3")],
        "valid": [("d2", [], "D2")],
    })


def main() -> int:
    try:
        import yaml  # noqa: F401
    except ImportError:
        print("SKIPPED: needs pyyaml")
        return 0

    with open(NB) as f:
        nb = json.load(f)

    inventory = cell_containing(nb, "PROPOSED = {}")
    merge = cell_containing(nb, "label_lines_to_boxes")
    write_yaml = cell_containing(nb, 'DATA_YAML = f"{MERGED_DIR}/data.yaml"')

    tmp = tempfile.mkdtemp(prefix="box_merge_test_")
    try:
        raw = os.path.join(tmp, "raw")
        merged = os.path.join(tmp, "merged")
        os.makedirs(raw)
        build_tree(raw)

        downloaded = {d: os.path.join(raw, d) for d in sorted(os.listdir(raw))}
        g = {"downloaded": downloaded, "MERGED_DIR": merged, "__name__": "__main__"}

        print("\n-- 1. class inventory ------------------------------------------")
        exec(inventory, g)
        proposed = g["PROPOSED"]
        check("single-class dataset keeps its one class",
              proposed["wsA__boxes"] == [0], str(proposed["wsA__boxes"]))
        check("multi-class dataset keeps only the box class",
              proposed["wsB__multi"] == [2], str(proposed["wsB__multi"]))

        print("\n-- 2. merge ----------------------------------------------------")
        g["KEEP"] = dict(proposed)
        g["DROP_EMPTY_DATASETS"] = False
        exec(merge, g)
        exec(write_yaml, g)

        def read(split):
            d = os.path.join(merged, split, "labels")
            return {fn: [l.strip() for l in open(os.path.join(d, fn)) if l.strip()]
                    for fn in sorted(os.listdir(d))}

        tr, va, te = read("train"), read("valid"), read("test")

        print("\n-- 3. assertions -----------------------------------------------")
        every_zero = all(l.split()[0] == "0"
                         for sp in (tr, va, te) for ls in sp.values() for l in ls)
        check("every kept label is remapped to class 0", every_zero)

        c0 = next(v for k, v in tr.items() if k.startswith("wsC__seg"))
        cx, cy, w, h = [float(x) for x in c0[0].split()[1:]]
        check("segmentation polygon becomes its bounding box",
              abs(cx - 0.4) < 1e-6 and abs(cy - 0.5) < 1e-6
              and abs(w - 0.4) < 1e-6 and abs(h - 0.4) < 1e-6,
              f"cx={cx} cy={cy} w={w} h={h}")

        b1 = tr.get("wsB__multi__train__b1.txt", None)
        check("person and pallet dropped, cardboard box kept",
              b1 is not None and len(b1) == 1 and b1[0].startswith("0 0.6"), str(b1))

        shared = [k for k in list(tr) + list(va) + list(te) if "shared" in k]
        check("an image present in two datasets is kept exactly once",
              len(shared) == 1, str(shared))

        d1 = tr.get("wsD__junk__train__d1.txt", None)
        check("degenerate and fully-out labels are dropped",
              d1 == [], str(d1))
        check("the image with no surviving label is kept as a negative",
              os.path.exists(os.path.join(
                  merged, "train", "images", "wsD__junk__train__d1.jpg")))

        d3 = tr.get("wsD__junk__train__d3.txt", None)
        ok3 = False
        if d3:
            cx3, _, w3, h3 = [float(x) for x in d3[0].split()[1:]]
            ok3 = (abs(cx3 - 0.925) < 1e-6 and abs(w3 - 0.15) < 1e-6
                   and abs(h3 - 0.4) < 1e-6)
        check("a partly-out box is CLIPPED, not slid onto the edge",
              ok3, str(d3))

        # The defect this test was written for. wsA, wsB and wsD all ship a
        # valid split; only wsC does not. Carving from the other three would be
        # invisible in training and would shrink train for no reason.
        ctr = [k for k in tr if k.startswith("wsC__seg")]
        cva = [k for k in va if k.startswith("wsC__seg")]
        check("the dataset with no valid split gets 10 percent of its OWN train",
              len(ctr) == 18 and len(cva) == 2, f"{len(ctr)} train / {len(cva)} valid")
        check("datasets that already had a valid split are NOT carved",
              len([k for k in va if k.startswith("wsA__boxes")]) == 1
              and len([k for k in va if k.startswith("wsD__junk")]) == 1)

        check("no filename collides across splits", not (set(tr) & set(va) & set(te)))

        import yaml as _y
        dy = _y.safe_load(open(os.path.join(merged, "data.yaml")))
        check("data.yaml declares exactly one class named box",
              dy["names"] == {0: "box"}, str(dy["names"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL CHECKS PASSED" if not fails
                  else f"{len(fails)} FAILED: {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
