"""roomstore: a library of reconstructed rooms, and a service that renders them.

The load is on the DGX. A client sends a camera pose and gets pixels back, so a
phone can look around a 528 551-gaussian room without downloading it and
without a GPU of its own.

    /home/dgx/splat/venv/bin/python -m roomstore --help

Import layers, and the split is deliberate:

    plyio, posemath, store     numpy and the standard library. No torch, so
                               they are testable on any machine, which is why
                               they hold every piece of exact arithmetic.
    renderer, server           torch and gsplat. GPU only.

`roomstore/tests/test_roomstore.py` runs entirely in the first layer.
"""
__all__ = ["plyio", "posemath", "store", "splatdeps"]
