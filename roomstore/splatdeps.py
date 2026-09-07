"""Locate and import the existing splat code, in ONE place.

The store deliberately owns no rasteriser and no COLMAP reader of its own. It
imports `train_colmap.render_view` and `colmap_io` from the trainer that
produced the models. Two rasterisers that disagree is a bug generator, and the
same is true of two readers of a binary format: a world-to-camera inversion
done backwards in a second reader puts the whole capture path through the room
in reverse and every image still renders.

The path is resolved once, here, so a machine that keeps the trainer somewhere
else changes one environment variable rather than every import site:

    ROOMSTORE_SPLAT_DIR=/home/dgx/splat        the default

Both importers raise with the resolved path in the message. A missing trainer
is a deployment fault and the operator needs to be told WHERE it was looked
for, not merely that an import failed.
"""
from __future__ import annotations

import os
import sys
from typing import Any

DEFAULT_SPLAT_DIR = "/home/dgx/splat"


def splat_dir() -> str:
    return os.environ.get("ROOMSTORE_SPLAT_DIR", DEFAULT_SPLAT_DIR)


def _ensure_on_path() -> str:
    d = splat_dir()
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def import_colmap_io() -> Any:
    d = _ensure_on_path()
    try:
        import colmap_io                       # noqa: E402
    except ImportError as exc:
        raise ImportError(
            f"cannot import colmap_io from {d}. Set ROOMSTORE_SPLAT_DIR to "
            f"the directory holding train_colmap.py and colmap_io.py."
        ) from exc
    return colmap_io


def import_render_view() -> Any:
    """`train_colmap.render_view`, the one rasterisation path.

    Importing train_colmap pulls torch and gsplat, so this is called only by
    the renderer. The store, the manifest and the pose maths must stay
    importable without a GPU, which is what makes them testable at all.
    """
    d = _ensure_on_path()
    try:
        from train_colmap import render_view   # noqa: E402
    except ImportError as exc:
        raise ImportError(
            f"cannot import train_colmap.render_view from {d}. This needs the "
            f"gsplat venv: run with {d}/venv/bin/python."
        ) from exc
    return render_view


def available(kind: str) -> bool:
    """Is `colmap_io` or `render_view` importable here. For test skips."""
    try:
        import_colmap_io() if kind == "colmap_io" else import_render_view()
        return True
    except ImportError:
        return False
