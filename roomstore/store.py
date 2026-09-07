"""The ROOM LIBRARY: a directory per room, a JSON manifest inside each one.

numpy and the standard library. No torch, so a room can be listed, renamed and
inspected on any machine, including one with no GPU.

WHY A MANIFEST PER ROOM AND NO DATABASE, which was the choice to justify.

  1. THE MANIFEST LIVES WITH THE DATA. A room directory is self-describing:
     rsync it to another box and it carries its own identity, provenance and
     camera. A SQLite index is a SECOND thing to keep in step with the files,
     and CLAUDE.md 15.11 is this project's own record of what that costs - a
     `tank_spec.json` that read as the source of truth and was a record of the
     last run.

  2. THERE IS NO SEPARATE INDEX FILE AT ALL, so nothing can go stale. `list()`
     scans `<root>/*/room.json`. Measured on this store the scan is well under
     a millisecond for tens of rooms (`python -m roomstore list --timing`), and
     the library is bounded by how many rooms a person can drive a tank around,
     which is tens, not millions. An index is an optimisation with a staleness
     failure mode attached, bought against a cost that is not being paid.

  3. THE WRITE PATTERN DOES NOT WANT A DATABASE. One operator adds a room now
     and then; many clients read. SQLite's real advantages are concurrent
     writers and querying, and neither is in the requirement.

  4. TEXT SURVIVES A HEADLESS BOX. A manifest can be read, diffed and repaired
     over SSH with `cat` and an editor. A corrupt SQLite file on a machine with
     no sqlite3 binary installed is a bad afternoon.

  The cost, stated plainly: no transactions. `add` therefore writes the
  manifest LAST, after every artefact is in place, and writes it through a
  temporary file plus `os.replace`, which is atomic on a POSIX filesystem. A
  crash mid-add leaves a directory with no `room.json`, and `list()` ignores
  those rather than reporting a half-room. `python -m roomstore doctor` names
  them.

LAYOUT

    <root>/                          default /home/dgx/rooms
      <room_id>/
        room.json                    the manifest, schema 1
        model.ply                    the gaussians, interchange format
        model.pt                     the checkpoint, if the run had one
        sparse/0/{cameras,images,points3D}.bin   the COLMAP model
        thumb.jpg                    rendered at add time, if a GPU was there
        renders/                     anything the service chose to keep

ARTEFACTS ARE HARDLINKED WHERE POSSIBLE. A 131 MB .ply hardlinked into the
store costs zero bytes and survives the training run being deleted, which a
symlink does not. The fallback is a copy, taken automatically when the source
is on another filesystem.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import plyio, posemath

SCHEMA = 1
MANIFEST = "room.json"

DEFAULT_ROOT = os.environ.get("ROOMSTORE_ROOT", "/home/dgx/rooms")

# A room id becomes a directory name and a URL path segment, so it is
# restricted to what is safe in both without escaping: lower-case, digits,
# dash, underscore. The 64 character ceiling is well inside every filesystem's
# name limit and long enough for a date plus a description.
ROOM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# How many viewpoints to keep when deriving a path from a COLMAP model. Matches
# splat_viewpath.DEFAULT_VIEWS, because the two paths must be interchangeable:
# a viewer stepping through them should not be able to tell whether the path
# came from the ply header or was derived here.
DEFAULT_VIEWS = 60
SMOOTH_WIN = 21


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_of(path: str) -> Optional[str]:
    try:
        t = os.path.getmtime(path)
    except OSError:
        return None
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


class StoreError(Exception):
    pass


@dataclass
class Room:
    """One entry in the library. `data` is the manifest verbatim."""
    id: str
    root: str
    data: Dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.data.get("name", self.id)

    @property
    def dir(self) -> str:
        return os.path.join(self.root, self.id)

    def path(self, key: str) -> Optional[str]:
        """Resolve a manifest path entry against the room directory.

        Manifest paths are RELATIVE when the artefact was ingested and ABSOLUTE
        when it was linked by reference (`add --by-reference`). Resolving both
        here means no caller has to know which it got.
        """
        v = self.data.get(key)
        if not v:
            return None
        return v if os.path.isabs(v) else os.path.join(self.dir, v)

    @property
    def model_path(self) -> str:
        """The file the renderer should load.

        The checkpoint is preferred when present: it is the trainer's own
        output in the trainer's own layout, so loading it involves no format
        translation that could be wrong. The .ply is the fallback and the
        interchange format. `tests/test_roomstore.py` group 6 asserts the two
        load to identical arrays, so this preference is a speed and safety
        choice and not a fidelity one.
        """
        for key in ("ckpt", "ply"):
            p = self.path(key)
            if p and os.path.exists(p):
                return p
        raise StoreError(f"room {self.id}: neither ckpt nor ply is present")

    def summary(self) -> Dict[str, Any]:
        """The listing view. Small enough that a phone on a slow link gets the
        whole library in one response."""
        d = self.data
        return {
            "id": self.id,
            "name": d.get("name", self.id),
            "captured_utc": d.get("captured_utc"),
            "trained_utc": d.get("trained_utc"),
            "added_utc": d.get("added_utc"),
            "n_gaussians": d.get("model", {}).get("n_gaussians"),
            "sh_degree": d.get("model", {}).get("sh_degree"),
            "psnr": d.get("metrics", {}).get("final_test_psnr"),
            "camera": d.get("camera", {}),
            "bounds": d.get("bounds", {}),
            "n_viewpoints": len(d.get("viewpath", [])),
            "viewpath_source": d.get("viewpath_source"),
            "has_thumb": bool(d.get("thumb")),
            "bytes_on_disk": d.get("bytes_on_disk"),
        }


class RoomStore:
    def __init__(self, root: str = DEFAULT_ROOT):
        self.root = os.path.abspath(root)

    # ------------------------------------------------------------- reading

    def ensure_root(self) -> None:
        os.makedirs(self.root, exist_ok=True)

    def _read(self, room_id: str) -> Room:
        p = os.path.join(self.root, room_id, MANIFEST)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("schema") != SCHEMA:
            raise StoreError(
                f"{p}: schema {data.get('schema')}, this build reads {SCHEMA}")
        data["id"] = room_id           # the DIRECTORY is the identity, always
        return Room(room_id, self.root, data)

    def list(self) -> List[Room]:
        """Every complete room, newest addition first.

        A directory with no manifest is skipped silently here and reported by
        `doctor`. That split is deliberate: a half-written room must not break
        the listing a phone depends on, and must not be invisible to the
        operator either.
        """
        out: List[Room] = []
        if not os.path.isdir(self.root):
            return out
        for name in sorted(os.listdir(self.root)):
            if not ROOM_ID_RE.match(name):
                continue
            if not os.path.exists(os.path.join(self.root, name, MANIFEST)):
                continue
            try:
                out.append(self._read(name))
            except (OSError, ValueError, StoreError):
                continue
        out.sort(key=lambda r: r.data.get("added_utc") or "", reverse=True)
        return out

    def get(self, room_id: str) -> Room:
        if not ROOM_ID_RE.match(room_id or ""):
            raise StoreError(f"invalid room id {room_id!r}")
        if not os.path.exists(os.path.join(self.root, room_id, MANIFEST)):
            raise StoreError(f"no room {room_id!r} in {self.root}")
        return self._read(room_id)

    def incomplete(self) -> List[str]:
        """Directories that look like rooms but carry no manifest."""
        if not os.path.isdir(self.root):
            return []
        return [n for n in sorted(os.listdir(self.root))
                if os.path.isdir(os.path.join(self.root, n))
                and not os.path.exists(os.path.join(self.root, n, MANIFEST))]

    # ------------------------------------------------------------- writing

    def _write_manifest(self, room_id: str, data: Dict[str, Any]) -> str:
        """Atomic: temp file then os.replace, which is atomic on POSIX.

        This is what stands in for a transaction. A reader either sees the old
        manifest or the new one, never a half-written one.
        """
        d = os.path.join(self.root, room_id)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, MANIFEST)
        tmp = dst + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=False)
            f.write("\n")
        os.replace(tmp, dst)
        return dst

    def rename(self, room_id: str, new_name: str) -> Room:
        """Change the HUMAN name. The id, which is the directory and the URL,
        is immutable: a link a phone has bookmarked must keep working."""
        r = self.get(room_id)
        if not new_name.strip():
            raise StoreError("new name is empty")
        r.data["name"] = new_name.strip()
        r.data["renamed_utc"] = utc_now()
        self._write_manifest(room_id, r.data)
        return self.get(room_id)

    def delete(self, room_id: str) -> str:
        """Remove the room directory and everything in it.

        Refuses anything that is not a room, so a mistyped id cannot delete the
        store root or a sibling directory. The check is that the manifest is
        there, which is the same predicate `list` uses.
        """
        r = self.get(room_id)
        d = os.path.realpath(r.dir)
        if os.path.dirname(d) != os.path.realpath(self.root):
            raise StoreError(f"{d} is not directly under {self.root}")
        shutil.rmtree(d)
        return d

    # ------------------------------------------------------------- ingest

    @staticmethod
    def _ingest(src: str, dst: str) -> Tuple[str, str]:
        """Hardlink `src` to `dst`, copying if that is not possible.

        Returns (basename, how). A hardlink is the right default: it costs zero
        bytes on the same filesystem AND survives the source being deleted,
        which a symlink does not. Cross-device or a filesystem without links
        falls back to a copy without comment, because the store's contract is
        "the bytes are here", not "the bytes are here in a particular way".
        """
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
            return os.path.basename(dst), "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return os.path.basename(dst), "copy"

    def add(self, room_id: str, run_dir: str, data_dir: str = "",
            name: str = "", session: str = "", by_reference: bool = False,
            overwrite: bool = False, views: int = DEFAULT_VIEWS,
            with_images: bool = False) -> Room:
        """Register one trained room. This is the one command.

        `run_dir`  a train_colmap.py output: point_cloud.ply, ckpt_*.pt,
                   metrics.json
        `data_dir` the COLMAP dataset it was trained from: sparse/0 and
                   images/. Optional, but without it there is no camera
                   intrinsic and no fallback capture path, so the service has
                   to guess a field of view and frame from outside the room.
        """
        if not ROOM_ID_RE.match(room_id or ""):
            raise StoreError(
                f"invalid room id {room_id!r}: lower case, digits, dash and "
                f"underscore, starting alphanumeric, up to 64 characters")
        room_dir = os.path.join(self.root, room_id)
        if os.path.exists(os.path.join(room_dir, MANIFEST)) and not overwrite:
            raise StoreError(f"room {room_id!r} already exists; pass "
                             f"--overwrite to replace it")
        if not os.path.isdir(run_dir):
            raise StoreError(f"no such run directory {run_dir}")

        ply = plyio.find_ply(run_dir)
        ckpt = plyio.find_ckpt(run_dir)
        if not ply and not ckpt:
            raise StoreError(
                f"{run_dir} holds neither point_cloud.ply nor ckpt_*.pt, so "
                f"there is nothing to render")

        self.ensure_root()
        os.makedirs(room_dir, exist_ok=True)
        man: Dict[str, Any] = {
            "schema": SCHEMA,
            "id": room_id,
            "name": (name or room_id).strip(),
            "added_utc": utc_now(),
        }
        how: Dict[str, str] = {}

        if by_reference:
            # Record absolute paths and copy nothing. Cheap, and the room dies
            # if the run directory is deleted, which is why it is not default.
            if ply:
                man["ply"] = os.path.abspath(ply)
            if ckpt:
                man["ckpt"] = os.path.abspath(ckpt)
        else:
            if ply:
                man["ply"], how["ply"] = self._ingest(
                    ply, os.path.join(room_dir, "model.ply"))
            if ckpt:
                man["ckpt"], how["ckpt"] = self._ingest(
                    ckpt, os.path.join(room_dir, "model.pt"))
        man["ingest"] = how or {"mode": "by_reference"}

        # -------------------------------------------------- the COLMAP model
        sparse_src = ""
        if data_dir:
            for cand in (os.path.join(data_dir, "sparse", "0"),
                         os.path.join(data_dir, "sparse")):
                if os.path.isdir(cand) and any(
                        f.startswith("cameras.") for f in os.listdir(cand)):
                    sparse_src = cand
                    break
            if not sparse_src:
                raise StoreError(f"no COLMAP model under {data_dir}/sparse")
            dst = os.path.join(room_dir, "sparse", "0")
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(sparse_src):
                self._ingest(os.path.join(sparse_src, f),
                             os.path.join(dst, f))
            man["sparse"] = os.path.join("sparse", "0")

        man["source"] = {
            "run": os.path.abspath(run_dir),
            "data": os.path.abspath(data_dir) if data_dir else None,
            "session": os.path.abspath(session) if session else None,
            "images": os.path.abspath(os.path.join(data_dir, "images"))
            if data_dir and os.path.isdir(os.path.join(data_dir, "images"))
            else None,
        }
        if with_images and man["source"]["images"]:
            dst = os.path.join(room_dir, "images")
            os.makedirs(dst, exist_ok=True)
            for f in sorted(os.listdir(man["source"]["images"])):
                self._ingest(os.path.join(man["source"]["images"], f),
                             os.path.join(dst, f))
            man["images"] = "images"

        # -------------------------------------------------------- the model
        model_file = (man.get("ckpt") and os.path.join(room_dir, "model.pt")) \
            or (man.get("ply") and os.path.join(room_dir, "model.ply"))
        read_from = ply or ""
        if by_reference:
            read_from = ply or ""
        if not read_from:
            raise StoreError(
                f"{run_dir} has a checkpoint but no .ply. The manifest's "
                f"geometry summary is read from the .ply because reading it "
                f"needs no torch; re-run the trainer to write one, or add "
                f"with --by-reference and accept no bounds.")
        g = plyio.load_gaussians(read_from)
        lo, hi = plyio.bounds_from_means(g["means"])
        man["model"] = {
            "n_gaussians": int(g["means"].shape[0]),
            "sh_degree": plyio.sh_degree_of(g["shN"].shape[1]),
            "bytes_gpu": int(sum(a.nbytes for a in g.values())),
        }
        man["bounds"] = {
            "min": [round(float(v), 4) for v in lo],
            "max": [round(float(v), 4) for v in hi],
            "centre": [round(float(v), 4) for v in (lo + hi) / 2.0],
            "trim_percent": 0.5,
        }

        # -------------------------------------------------------- the camera
        man["camera"] = self._camera_from_sparse(
            os.path.join(room_dir, man["sparse"])) if man.get("sparse") else {
                # No COLMAP model: fall back to the D455's own vertical field
                # at 1280x800, which is what every capture in this repo uses
                # (HANDOFF_COLOUR 4.3: 1280x800 is free, same fx as 720).
                # Flagged as assumed so a viewer can say so.
                "width": 1280, "height": 800, "fov_y_deg": 58.0,
                "source": "assumed_d455",
            }

        # ------------------------------------------------------ the viewpath
        path = plyio.read_viewpath(read_from) if read_from else []
        src = "ply_header"
        if not path and man.get("sparse"):
            path = self._viewpath_from_sparse(
                os.path.join(room_dir, man["sparse"]), views)
            src = "colmap_model"
        if not path:
            src = "none"
        man["viewpath"] = [[round(float(v), 4) for v in p] for p in path]
        man["viewpath_source"] = src

        # ----------------------------------------------------- capture times
        imgs = man["source"]["images"]
        man["captured_utc"] = None
        man["captured_utc_source"] = "unknown"
        if session and os.path.isdir(session):
            man["captured_utc"] = utc_of(session)
            man["captured_utc_source"] = "session_mtime"
        elif imgs and os.path.isdir(imgs):
            names = sorted(os.listdir(imgs))
            if names:
                man["captured_utc"] = utc_of(os.path.join(imgs, names[0]))
                man["captured_utc_source"] = "first_image_mtime"
        man["trained_utc"] = utc_of(ckpt or ply)

        # ------------------------------------------------------ the metrics
        mp = os.path.join(run_dir, "metrics.json")
        if os.path.exists(mp):
            try:
                with open(mp, "r", encoding="utf-8") as f:
                    m = json.load(f)
                man["metrics"] = {k: v for k, v in m.items() if k != "history"}
            except (OSError, ValueError):
                man["metrics"] = {}
        else:
            man["metrics"] = {}

        man["bytes_on_disk"] = _dir_bytes(room_dir)
        self._write_manifest(room_id, man)
        _ = model_file
        return self.get(room_id)

    # ---------------------------------------------------------- COLMAP bits

    @staticmethod
    def _camera_from_sparse(sparse: str) -> Dict[str, Any]:
        """Intrinsics of the camera the room was CAPTURED with.

        Defaulting a viewer to the capture's own field of view means the first
        frame a phone gets looks like the frames the fit was trained on, which
        is where a splat is photorealistic. Any other default is a choice to
        start the user somewhere the model is worse.
        """
        from .splatdeps import import_colmap_io
        ci = import_colmap_io()
        cams, imgs, _pts = ci.read_model(sparse)
        first = sorted(imgs.values(), key=lambda r: r.name)[0]
        c = cams[first.camera_id]
        k = c.K()
        return {
            "width": int(c.width),
            "height": int(c.height),
            "fx": float(k[0, 0]), "fy": float(k[1, 1]),
            "cx": float(k[0, 2]), "cy": float(k[1, 2]),
            "fov_y_deg": round(posemath.fov_y_deg_from_k(k, int(c.height)), 3),
            "model": c.model,
            "n_views": len(imgs),
            "source": "colmap_model",
        }

    @staticmethod
    def _viewpath_from_sparse(sparse: str, views: int) -> List[List[float]]:
        """Derive the capture path from the training cameras.

        Same construction as `flythrough.py` and `splat_viewpath.py`: take each
        training view's centre and optical axis, smooth to remove the wobble of
        a hand-pushed capture, and resample to a fixed count. The smoothing
        window is 21 samples, which at the 5 Hz recording cadence is about four
        seconds - long enough to take out a person's stride and short enough
        not to flatten the route (splat_viewpath.SMOOTH_WIN).
        """
        from .splatdeps import import_colmap_io
        ci = import_colmap_io()
        _cams, imgs, _pts = ci.read_model(sparse)
        recs = sorted(imgs.values(), key=lambda r: r.name)
        eyes, fwds = [], []
        for r in recs:
            vm = r.world_to_camera()
            e, f = posemath.eye_forward_from_viewmat(vm)
            eyes.append(e)
            fwds.append(f)
        if not eyes:
            return []
        e = posemath.smooth_path(np.array(eyes), SMOOTH_WIN)
        f = posemath.smooth_path(np.array(fwds), SMOOTH_WIN)
        n = np.linalg.norm(f, axis=1, keepdims=True)
        f = np.divide(f, n, out=np.tile(np.array([1.0, 0.0, 0.0]),
                                        (len(f), 1)), where=n > 1e-9)
        e = posemath.resample_path(e, min(views, len(e)))
        f = posemath.resample_path(f, min(views, len(f)))
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        return [list(map(float, np.concatenate([ei, fi])))
                for ei, fi in zip(e, f)]


def _dir_bytes(d: str) -> int:
    """Bytes this directory holds. Hardlinked artefacts are counted once each
    here even though they cost nothing extra on disk, because the number a
    person wants is 'how big is this room', not 'how much did adding it cost'.
    """
    tot = 0
    for base, _dirs, files in os.walk(d):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return tot


def scan_timing(root: str = DEFAULT_ROOT, repeats: int = 20
                ) -> Tuple[int, float]:
    """(rooms, median milliseconds per full listing).

    Exists so the 'no index needed' claim in this module's docstring is a
    measurement rather than an assertion. Run it as the library grows.
    """
    s = RoomStore(root)
    ts = []
    n = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        n = len(s.list())
        ts.append((time.perf_counter() - t0) * 1000.0)
    return n, float(np.median(ts))
