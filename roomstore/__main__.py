"""roomstore command line: add, list, rename, rm, thumb, serve, selftest, bench.

Every command below is runnable as written on the DGX. Nothing is a
placeholder.

    # register the two rooms that already exist on this box
    /home/dgx/splat/venv/bin/python -m roomstore add room1 \
        --run /home/dgx/splat/runs/room1 --data /home/dgx/splat/data/room1 \
        --name "Room 1"
    /home/dgx/splat/venv/bin/python -m roomstore add room2 \
        --run /home/dgx/splat/runs/room2 --data /home/dgx/splat/data/room2 \
        --name "Room 2"

    # what is in the library
    /home/dgx/splat/venv/bin/python -m roomstore list

    # prove the renders are real, not blank
    /home/dgx/splat/venv/bin/python -m roomstore selftest --out /tmp/rs_selftest

    # measure it
    /home/dgx/splat/venv/bin/python -m roomstore bench --room room2

    # run the service. START IT DETACHED or it dies with the ssh session that
    # launched it - which is exactly what happened the first time, and the
    # symptom is a service that answered fine for one person and is simply
    # gone the next time anyone looks.
    ssh -f dgx@100.84.99.64 "cd /home/dgx/code && setsid ./roomstore/run_roomstore.sh \
        > /home/dgx/rooms/serve.log 2>&1 < /dev/null"

    # reach it from a laptop or phone without opening a port
    ssh -N -L 8777:127.0.0.1:8777 dgx@100.84.99.64
    #   then open http://127.0.0.1:8777

WHICH MACHINE EACH COMMAND RUNS ON, because two of them are not the DGX and
the difference is not guessable from the command itself.

    # ON THE DGX. Everything above, and the tests. The system python3 there
    # has no numpy, so the venv interpreter is not optional - `python3 -m
    # roomstore` fails with ModuleNotFoundError and it looks like a broken
    # install rather than the wrong interpreter.
    cd /home/dgx/code && /home/dgx/splat/venv/bin/python -m roomstore.tests.test_roomstore

    # ON THE CLIENT - a laptop or the Mac, NOT the DGX. This measures the
    # round trip a real viewer sees, so running it on the server measures
    # loopback and answers a question nobody asked.
    python3 -m roomstore benchhttp \
        --url http://100.84.99.64:8777 \
        --token "$(ssh dgx@100.84.99.64 cat /home/dgx/rooms/.token)"

DO NOT PASTE A LIST OF SUBCOMMANDS INTO A SHELL. `list | show | rename` is a
menu when a human writes it and a PIPELINE when bash reads it, and bash wins.
Each command above is one line and runs as written.

The store root defaults to /home/dgx/rooms and follows $ROOMSTORE_ROOT. The
trainer it borrows `render_view` and `colmap_io` from defaults to
/home/dgx/splat and follows $ROOMSTORE_SPLAT_DIR.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from typing import List, Optional

import numpy as np

from . import posemath, store
from .store import RoomStore, StoreError


def _fmt_bytes(n: Optional[int]) -> str:
    if not n:
        return "-"
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return str(n)


# --------------------------------------------------------------------- add

def cmd_add(a: argparse.Namespace) -> int:
    s = RoomStore(a.root)
    room = s.add(a.id, a.run, a.data, name=a.name, session=a.session,
                 by_reference=a.by_reference, overwrite=a.overwrite,
                 with_images=a.with_images)
    m = room.data
    print(f"added {room.id}  '{room.name}'")
    print(f"  gaussians   {m['model']['n_gaussians']:,}  "
          f"sh degree {m['model']['sh_degree']}")
    print(f"  camera      {m['camera'].get('width')}x{m['camera'].get('height')}"
          f"  fov_y {m['camera'].get('fov_y_deg')} deg  "
          f"({m['camera'].get('source')})")
    b = m["bounds"]
    ex = [round(hi - lo, 2) for lo, hi in zip(b["min"], b["max"])]
    print(f"  extent      {ex[0]} x {ex[1]} x {ex[2]} m  "
          f"centre {b['centre']}")
    print(f"  viewpath    {len(m['viewpath'])} viewpoints "
          f"({m['viewpath_source']})")
    print(f"  on disk     {_fmt_bytes(m.get('bytes_on_disk'))}  "
          f"ingest {m.get('ingest')}")
    if not a.no_thumb:
        try:
            p = _thumb(s, room.id, a.thumb_width, a.thumb_height, None)
            print(f"  thumbnail   {p}")
        except Exception as exc:                     # noqa: BLE001
            print(f"  thumbnail   SKIPPED: {exc}")
            print("              (no GPU here? add --no-thumb, or run "
                  "`roomstore thumb` on the DGX later)")
    return 0


# -------------------------------------------------------------------- list

def cmd_list(a: argparse.Namespace) -> int:
    s = RoomStore(a.root)
    rooms = s.list()
    if a.json:
        print(json.dumps([r.summary() for r in rooms], indent=2))
        return 0
    if not rooms:
        print(f"no rooms in {s.root}")
        return 0
    print(f"{'id':<16} {'name':<22} {'gaussians':>10} {'psnr':>6} "
          f"{'views':>6} {'size':>9}  added")
    for r in rooms:
        d = r.summary()
        psnr = d.get("psnr")
        print(f"{d['id']:<16} {d['name'][:22]:<22} "
              f"{(d.get('n_gaussians') or 0):>10,} "
              f"{(f'{psnr:.2f}' if psnr else '-'):>6} "
              f"{d.get('n_viewpoints', 0):>6} "
              f"{_fmt_bytes(d.get('bytes_on_disk')):>9}  "
              f"{d.get('added_utc')}")
    bad = s.incomplete()
    if bad:
        print(f"\nincomplete (no {store.MANIFEST}): {bad}")
    if a.timing:
        n, ms = store.scan_timing(s.root)
        print(f"\nfull listing of {n} rooms: {ms:.3f} ms median of 20. "
              f"This is the measurement behind 'no index file needed'.")
    return 0


def cmd_show(a: argparse.Namespace) -> int:
    print(json.dumps(RoomStore(a.root).get(a.id).data, indent=2))
    return 0


def cmd_rename(a: argparse.Namespace) -> int:
    r = RoomStore(a.root).rename(a.id, a.name)
    print(f"{r.id} is now named '{r.name}'")
    return 0


def cmd_rm(a: argparse.Namespace) -> int:
    s = RoomStore(a.root)
    r = s.get(a.id)
    if not a.yes:
        print(f"about to delete {r.dir} "
              f"({_fmt_bytes(r.data.get('bytes_on_disk'))}) "
              f"holding '{r.name}'")
        if input("type the room id to confirm: ").strip() != a.id:
            print("not confirmed, nothing deleted")
            return 1
    print(f"deleted {s.delete(a.id)}")
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    s = RoomStore(a.root)
    ok = True
    for r in s.list():
        problems = []
        for key in ("ckpt", "ply", "thumb"):
            p = r.path(key)
            if r.data.get(key) and (not p or not os.path.exists(p)):
                problems.append(f"{key} missing at {r.data[key]}")
        if not r.data.get("viewpath"):
            problems.append("no viewpath: a viewer will frame from outside "
                            "the room, where the fit is worst")
        if r.data.get("camera", {}).get("source") == "assumed_d455":
            problems.append("camera intrinsics are ASSUMED, not from a COLMAP "
                            "model; re-add with --data")
        print(f"{r.id:<16} {'OK' if not problems else 'PROBLEMS'}")
        for p in problems:
            ok = False
            print(f"    - {p}")
    for d in s.incomplete():
        ok = False
        print(f"{d:<16} INCOMPLETE: no {store.MANIFEST}. An `add` was "
              f"interrupted; delete the directory or re-run add --overwrite.")
    return 0 if ok else 1


# ------------------------------------------------------------------- thumb

def _thumb(s: RoomStore, room_id: str, w: int, h: int,
           view: Optional[int]) -> str:
    """Render one frame from the capture path and write it as thumb.jpg."""
    from .renderer import RenderService, default_view, encode_jpeg
    room = s.get(room_id)
    svc = RenderService(s)
    try:
        eye, fwd = default_view(room, view)
        cam = room.data.get("camera", {})
        k = posemath.intrinsics(w, h, float(cam.get("fov_y_deg", 58.0)))
        arr, _t = svc.render(room_id, posemath.look_at(eye, fwd), k, w, h)
    finally:
        svc.close()
    p = os.path.join(room.dir, "thumb.jpg")
    with open(p, "wb") as f:
        f.write(encode_jpeg(arr, 85))
    room.data["thumb"] = "thumb.jpg"
    room.data["thumb_view"] = view
    s._write_manifest(room_id, room.data)            # noqa: SLF001
    return p


def cmd_thumb(a: argparse.Namespace) -> int:
    s = RoomStore(a.root)
    ids = [a.id] if a.id else [r.id for r in s.list()]
    for rid in ids:
        print(f"{rid}: {_thumb(s, rid, a.width, a.height, a.view)}")
    return 0


# ---------------------------------------------------------------- selftest

def cmd_selftest(a: argparse.Namespace) -> int:
    """Render every room from a real capture viewpoint and PROVE it is not blank.

    'It returned a JPEG' is not evidence. A camera inside a wall, an inverted
    viewmat and an empty parameter set all return a JPEG, and all three return
    a UNIFORM one. This checks the distribution of the pixels, which is the
    cheapest thing that can tell those apart, and writes the images out so a
    human can look as well (CLAUDE.md 19.3).
    """
    from .renderer import RenderService, default_view, encode_jpeg, image_stats
    s = RoomStore(a.root)
    rooms = [s.get(a.room)] if a.room else s.list()
    if not rooms:
        print(f"no rooms in {s.root}")
        return 1
    os.makedirs(a.out, exist_ok=True)
    svc = RenderService(s, a.budget_mb)
    failures = 0
    try:
        for room in rooms:
            cam = room.data.get("camera", {})
            w = a.width or int(cam.get("width", 1280))
            h = a.height or int(cam.get("height", 800))
            k = posemath.intrinsics(w, h, float(cam.get("fov_y_deg", 58.0)))
            n_vp = len(room.data.get("viewpath") or [])
            # Three viewpoints along the path, not one. A single sample can be
            # lucky: it can land on the one pose where the fit happens to be
            # solid, or unlucky and land in a doorway. Start, middle and end
            # cover the capture.
            idxs = sorted({0, n_vp // 2, max(0, n_vp - 1)}) if n_vp else [None]
            for i in idxs:
                eye, fwd = default_view(room, i)
                t0 = time.perf_counter()
                arr, t = svc.render(room.id, posemath.look_at(eye, fwd), k,
                                    w, h)
                jpg = encode_jpeg(arr, 85)
                dt = (time.perf_counter() - t0) * 1000.0
                st = image_stats(arr)
                # THE BARS, and each one is a different failure.
                #   std < 2.0        a uniform frame: black, white or a flat
                #                    fill. That is what an inverted viewmat or
                #                    an empty parameter set produces.
                #   nonzero < 0.02   fewer than 2 percent of pixels are above
                #                    near-black, i.e. the camera is looking at
                #                    nothing. A real interior render of a room
                #                    measures far above this.
                #   unique < 64      a render with fewer than 64 distinct
                #                    colours in a 20k-pixel sample is a
                #                    constant or a two-tone mask, not a room.
                bad = []
                if st["std"] < 2.0:
                    bad.append(f"uniform (std {st['std']:.2f} < 2.0)")
                if st["nonzero_frac"] < 0.02:
                    bad.append(f"near-black ({st['nonzero_frac']*100:.1f}% "
                               f"of pixels lit < 2%)")
                if st["unique_colours"] < 64:
                    bad.append(f"flat ({st['unique_colours']} colours < 64)")
                tag = f"{room.id}_view{i if i is not None else 'def'}"
                p = os.path.join(a.out, f"{tag}.jpg")
                with open(p, "wb") as f:
                    f.write(jpg)
                verdict = "FAIL " + "; ".join(bad) if bad else "ok"
                if bad:
                    failures += 1
                print(f"{tag:<24} {w}x{h}  render {t['render_ms']:6.1f} ms  "
                      f"e2e {dt:6.1f} ms  {len(jpg)/1024:6.1f} kB  "
                      f"mean {st['mean']:5.1f} std {st['std']:5.1f} "
                      f"lit {st['nonzero_frac']*100:5.1f}% "
                      f"colours {st['unique_colours']:5d}  {verdict}")
                print(f"    eye {np.round(eye, 3).tolist()}  "
                      f"fwd {np.round(fwd, 3).tolist()}  -> {p}")
    finally:
        svc.close()

    # THE LRU IS A CLAIM, so measure it rather than asserting it in a comment.
    # A budget between one room and two forces exactly one eviction per swap,
    # and the counters say whether it happened. Without this the residency
    # story is "it looked fast", which is what a warm page cache also looks
    # like.
    if len(rooms) >= 2 and not a.room:
        a_, b_ = rooms[0], rooms[1]
        mb = [r.data["model"]["bytes_gpu"] / 1e6 for r in (a_, b_)]
        budget = int(max(mb) + 1)          # holds the larger, never both
        print(f"\nLRU eviction, budget {budget} MB against rooms of "
              f"{mb[0]:.1f} and {mb[1]:.1f} MB:")
        svc2 = RenderService(s, budget)
        try:
            k = posemath.intrinsics(320, 200, 60.0)
            for rid in (a_.id, b_.id, a_.id, a_.id):
                eye, fwd = default_view(s.get(rid))
                svc2.render(rid, posemath.look_at(eye, fwd), k, 320, 200)
                st = svc2.status()
                print(f"  after {rid:<10} resident "
                      f"{[r['id'] for r in st['resident']]}  "
                      f"loads {st['loads']}  evictions {st['evictions']}  "
                      f"{st['resident_mb']} MB of {st['budget_mb']} MB")
            st = svc2.status()
            # THREE loads, not four. The fourth render asks for a room that
            # is already resident, and the whole point of the cache is that it
            # costs nothing - so `loads` staying at 3 is the assertion, and an
            # earlier version of this check that expected 4 was wrong about
            # the feature it was testing.
            ok = (st["evictions"] == 2 and st["loads"] == 3
                  and len(st["resident"]) == 1
                  and st["resident_mb"] <= st["budget_mb"])
            print(f"  {'ok' if ok else 'FAIL'}: two swaps evict twice, the "
                  f"repeat render of a resident room reloads nothing, and the "
                  f"budget is never exceeded")
            failures += 0 if ok else 1
        finally:
            svc2.close()

    print(f"\n{'PASSED' if not failures else str(failures) + ' FAILED'}. "
          f"Images in {a.out} - look at them, a distribution test cannot see "
          f"a room rendered upside down.")
    return 1 if failures else 0


# ------------------------------------------------------------------- bench

def cmd_bench(a: argparse.Namespace) -> int:
    """Measure what this actually costs. No assertions, only numbers."""
    from .renderer import RenderService, default_view, encode_jpeg
    s = RoomStore(a.root)
    room = s.get(a.room) if a.room else s.list()[0]
    svc = RenderService(s, a.budget_mb)
    sizes = [(1280, 800), (800, 500)]
    if a.size:
        sizes = [tuple(int(v) for v in sz.split("x")) for sz in a.size]
    try:
        cam = room.data.get("camera", {})
        fov = float(cam.get("fov_y_deg", 58.0))
        vp = room.data.get("viewpath") or []
        print(f"room {room.id}: {room.data['model']['n_gaussians']:,} "
              f"gaussians, sh degree {room.data['model']['sh_degree']}")

        t0 = time.perf_counter()
        res = svc.preload(room.id)
        print(f"cold load (disk -> GPU): {time.perf_counter() - t0:.3f} s, "
              f"{res.bytes_gpu / 1e6:.1f} MB resident "
              f"({res.bytes_gpu / max(1, res.n_gaussians):.0f} B/gaussian)")

        for (w, h) in sizes:
            k = posemath.intrinsics(w, h, fov)
            gpu, e2e, enc, size = [], [], [], []
            for i in range(a.n):
                # Walk the capture path rather than re-rendering one pose: a
                # fixed pose lets every cache in the stack warm to it and
                # measures a best case the user never sees.
                j = (i * max(1, len(vp) // max(1, a.n))) % max(1, len(vp))
                eye, fwd = default_view(room, j if vp else None)
                t_a = time.perf_counter()
                arr, t = svc.render(room.id, posemath.look_at(eye, fwd), k,
                                    w, h)
                t_b = time.perf_counter()
                jpg = encode_jpeg(arr, a.quality)
                t_c = time.perf_counter()
                gpu.append(t["render_ms"])
                e2e.append((t_b - t_a) * 1000.0)
                enc.append((t_c - t_b) * 1000.0)
                size.append(len(jpg))
            med = statistics.median
            tot = med(e2e) + med(enc)
            print(f"\n{w}x{h}  n={a.n}  jpeg q{a.quality}")
            print(f"  rasterise      median {med(gpu):7.2f} ms   "
                  f"p95 {np.percentile(gpu, 95):7.2f}")
            print(f"  + readback     median {med(e2e):7.2f} ms   "
                  f"(GPU render plus the device-to-host copy)")
            print(f"  jpeg encode    median {med(enc):7.2f} ms   "
                  f"p95 {np.percentile(enc, 95):7.2f}")
            print(f"  server total   median {tot:7.2f} ms  "
                  f"-> {1000.0 / tot:5.1f} fps for one client, "
                  f"serialised on one GPU")
            print(f"  jpeg bytes     median {med(size)/1024:7.1f} kB   "
                  f"-> {med(size) * 8 * (1000.0/tot) / 1e6:6.2f} Mbit/s "
                  f"at that rate")

        if a.quality_sweep:
            print("\njpeg quality sweep at "
                  f"{sizes[0][0]}x{sizes[0][1]} (one frame):")
            k = posemath.intrinsics(sizes[0][0], sizes[0][1], fov)
            eye, fwd = default_view(room)
            arr, _ = svc.render(room.id, posemath.look_at(eye, fwd), k,
                                sizes[0][0], sizes[0][1])
            ref = None
            for q in (50, 60, 70, 80, 90, 95):
                t_a = time.perf_counter()
                b = encode_jpeg(arr, q)
                ms = (time.perf_counter() - t_a) * 1000.0
                from PIL import Image
                import io as _io
                dec = np.asarray(Image.open(_io.BytesIO(b)).convert("RGB"),
                                 dtype=np.float32)
                if ref is None:
                    ref = arr.astype(np.float32)
                mse = float(((dec - ref) ** 2).mean())
                p = 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))
                print(f"  q{q:<3} {len(b)/1024:7.1f} kB  encode {ms:5.2f} ms  "
                      f"psnr vs the raw render {p:5.1f} dB")
    finally:
        svc.close()
    return 0


# --------------------------------------------------------------- benchvideo

def cmd_benchvideo(a: argparse.Namespace) -> int:
    from . import benchvideo
    s = RoomStore(a.root)
    room = a.room or s.list()[0].id
    return benchvideo.run(s.root, room, a.width, a.height, a.n, a.fps,
                          a.budget_mb)


# ---------------------------------------------------------------- benchhttp

def cmd_benchhttp(a: argparse.Namespace) -> int:
    """Measure the service END TO END, from wherever this is run.

    The point of running it from a laptop over Tailscale rather than on the
    DGX is that the numbers a user feels are round trips, not GPU
    milliseconds, and this project's own rule is to measure the machine the
    thing runs on (HANDOFF_COLOUR section 7: a performance assertion usually
    measures the wrong machine). Stdlib only, so it runs anywhere.

    IT MEASURES BOTH CONNECTION MODES, and the difference is not small.
    `urllib.request.urlopen` opens a fresh TCP connection for every call, so a
    loop over it measures a handshake per frame - two extra round trips - and
    on a tailnet that was measured at over 100 ms of the answer. A browser
    does not do that: `fetch` reuses one keep-alive connection, which is why
    the handler sets `protocol_version = "HTTP/1.1"`. The keep-alive row is
    what the viewer gets; the fresh-connection row is what a naive script
    gets, and reporting only the second would have understated the service by
    a factor of three.
    """
    import http.client
    import urllib.error
    import urllib.parse
    import urllib.request

    base = a.url.rstrip("/")
    parts = urllib.parse.urlsplit(base)
    tok = ("?token=" + a.token) if a.token else ""

    with urllib.request.urlopen(f"{base}/api/rooms{tok}", timeout=20) as r:
        rooms = json.loads(r.read())["rooms"]
    if not rooms:
        print(f"{base} has no rooms")
        return 1
    rid = a.room or rooms[0]["id"]
    with urllib.request.urlopen(f"{base}/api/rooms/{rid}{tok}",
                                timeout=20) as r:
        room = json.loads(r.read())
    vp = room.get("viewpath") or []
    print(f"{base}  room {rid}  {room['model']['n_gaussians']:,} gaussians")

    # A bare round trip, for scale. Everything below has this in it, so a
    # frame time is only meaningful next to it.
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80,
                                      timeout=20)
    pings = []
    for _ in range(20):
        t0 = time.perf_counter()
        conn.request("GET", "/healthz")
        conn.getresponse().read()
        pings.append((time.perf_counter() - t0) * 1000.0)
    print(f"  bare HTTP round trip on a kept-alive connection: "
          f"median {statistics.median(pings):.1f} ms "
          f"(min {min(pings):.1f}, max {max(pings):.1f})")

    def url_for(i: int, w: int, h: int) -> str:
        # Walk the capture and add half a degree of yaw per frame: a repeated
        # identical request would measure a cache nobody has.
        v = vp[i % len(vp)] if vp else [0, 0, 1.2, 1, 0, 0]
        yaw = math.degrees(math.atan2(v[4], v[3])) + i * 0.5
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, v[5]))))
        u = (f"/api/render?room={rid}"
             f"&eye={v[0]:.4f},{v[1]:.4f},{v[2]:.4f}"
             f"&yaw={yaw:.2f}&pitch={pitch:.2f}"
             f"&w={w}&h={h}&q={a.quality}&s=bench")
        return u + ("&token=" + a.token if a.token else "")

    for (w, h) in [tuple(int(v) for v in sz.split("x")) for sz in a.size]:
        print(f"\n{w}x{h} q{a.quality}  n={a.n}")
        for mode in ("keep-alive", "new connection"):
            lat, byt, srv = [], [], []
            for i in range(a.n):
                u = url_for(i, w, h)
                t0 = time.perf_counter()
                try:
                    if mode == "keep-alive":
                        conn.request("GET", u)
                        r = conn.getresponse()
                        body = r.read()
                        st = r.getheader("Server-Timing", "")
                    else:
                        with urllib.request.urlopen(base + u,
                                                    timeout=30) as r:
                            body = r.read()
                            st = r.headers.get("Server-Timing", "")
                except (urllib.error.HTTPError, OSError) as exc:
                    print(f"  {mode}: FAILED {exc}")
                    conn = http.client.HTTPConnection(
                        parts.hostname, parts.port or 80, timeout=20)
                    break
                lat.append((time.perf_counter() - t0) * 1000.0)
                byt.append(len(body))
                if "total;dur=" in st:
                    srv.append(float(st.split("total;dur=")[1].split(",")[0]))
            if not lat:
                continue
            ls = sorted(lat)
            med = ls[len(ls) // 2]
            smed = statistics.median(srv) if srv else 0.0
            print(f"  {mode:<15} median {med:7.1f} ms  "
                  f"p95 {ls[int(len(ls) * 0.95)]:7.1f}  min {ls[0]:7.1f}  "
                  f"server {smed:6.1f}  elsewhere {med - smed:7.1f}  "
                  f"-> {1000.0 / med:5.1f} fps")
        print(f"  bytes          median {statistics.median(byt) / 1024:7.1f} kB"
              f"  -> {statistics.median(byt) * 8 * (1000.0 / med) / 1e6:.1f} "
              f"Mbit/s at that rate")
    conn.close()
    return 0


# ------------------------------------------------------------------- serve

def cmd_serve(a: argparse.Namespace) -> int:
    from .server import serve
    serve(a.root, a.host, a.port, a.budget_mb, a.preload, a.token, a.quality,
          a.verbose, a.no_gpu)
    return 0


# --------------------------------------------------------------------- cli

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="roomstore", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=store.DEFAULT_ROOT,
                    help=f"store root (default {store.DEFAULT_ROOT}, "
                         f"$ROOMSTORE_ROOT)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_sub(name: str, **kw) -> argparse.ArgumentParser:
        """A subparser that also accepts --root AFTER the command name.

        argparse puts a top-level option before the subcommand and nowhere
        else, so `roomstore serve --root X` is a usage error while
        `roomstore --root X serve` works. CLAUDE.md section 1 records that
        commands here get copy-pasted literally, so a flag that is valid in
        one position and an error in the other is a trap rather than a
        convention. `argparse.SUPPRESS` as the default is what makes it safe:
        when the flag is absent the subparser sets no attribute at all, so the
        top-level value survives instead of being clobbered with a default.
        """
        p = sub.add_parser(name, **kw)
        p.add_argument("--root", default=argparse.SUPPRESS,
                       help=argparse.SUPPRESS)
        return p

    p = add_sub("add", help="register one trained room")
    p.add_argument("id")
    p.add_argument("--run", required=True, help="a train_colmap.py output dir")
    p.add_argument("--data", default="", help="the COLMAP dataset it trained "
                                              "from; without it there is no "
                                              "camera and no capture path")
    p.add_argument("--name", default="")
    p.add_argument("--session", default="", help="the camera session it came "
                                                 "from, recorded for "
                                                 "provenance")
    p.add_argument("--by-reference", action="store_true",
                   help="record absolute paths instead of ingesting; the room "
                        "then dies with the training run")
    p.add_argument("--with-images", action="store_true",
                   help="also ingest the source frames (they are the largest "
                        "artefact and are not needed to render)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-thumb", action="store_true",
                   help="skip the thumbnail render, which needs a GPU")
    p.add_argument("--thumb-width", type=int, default=480)
    p.add_argument("--thumb-height", type=int, default=300)
    p.set_defaults(fn=cmd_add)

    p = add_sub("list", help="what is in the library")
    p.add_argument("--json", action="store_true")
    p.add_argument("--timing", action="store_true",
                   help="measure the full scan, which is the evidence that "
                        "no index file is needed")
    p.set_defaults(fn=cmd_list)

    p = add_sub("show", help="one room's whole manifest")
    p.add_argument("id")
    p.set_defaults(fn=cmd_show)

    p = add_sub("rename", help="change the human name; the id is fixed")
    p.add_argument("id")
    p.add_argument("name")
    p.set_defaults(fn=cmd_rename)

    p = add_sub("rm", help="delete a room and its files")
    p.add_argument("id")
    p.add_argument("--yes", action="store_true", help="skip the confirmation")
    p.set_defaults(fn=cmd_rm)

    p = add_sub("doctor", help="report rooms with missing pieces")
    p.set_defaults(fn=cmd_doctor)

    p = add_sub("thumb", help="render a thumbnail (needs the GPU)")
    p.add_argument("id", nargs="?", default="")
    p.add_argument("--view", type=int, default=None)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=300)
    p.set_defaults(fn=cmd_thumb)

    p = add_sub("selftest",
                       help="render every room and check it is not blank")
    p.add_argument("--room", default="")
    p.add_argument("--out", default="/tmp/roomstore_selftest")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--budget-mb", type=int, default=6144)
    p.set_defaults(fn=cmd_selftest)

    p = add_sub("bench", help="measure latency and throughput")
    p.add_argument("--room", default="")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--quality", type=int, default=80)
    p.add_argument("--size", action="append", default=[],
                   help="WxH, repeatable; default 1280x800 and 800x500")
    p.add_argument("--quality-sweep", action="store_true")
    p.add_argument("--budget-mb", type=int, default=6144)
    p.set_defaults(fn=cmd_bench)

    p = add_sub("benchvideo",
                       help="JPEG per frame against an H.264 stream, measured")
    p.add_argument("--room", default="")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--budget-mb", type=int, default=6144)
    p.set_defaults(fn=cmd_benchvideo)

    p = add_sub("benchhttp",
                       help="measure a RUNNING service end to end from here")
    p.add_argument("--url", default="http://127.0.0.1:8777")
    p.add_argument("--room", default="")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--quality", type=int, default=80)
    p.add_argument("--token", default=os.environ.get("ROOMSTORE_TOKEN", ""))
    p.add_argument("--size", action="append", default=[],
                   help="WxH, repeatable; default 1280x800 and 800x500")
    p.set_defaults(fn=cmd_benchhttp, size_default=["1280x800", "800x500"])

    p = add_sub("serve", help="run the HTTP service")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 by default. Anything else prints a warning "
                        "about what has been exposed.")
    p.add_argument("--port", type=int, default=8777)
    p.add_argument("--budget-mb", type=int, default=6144,
                   help="resident gaussian budget; see renderer.py for the "
                        "derivation of the default")
    p.add_argument("--preload", action="append", default=[],
                   help="room id to make resident at startup, repeatable")
    p.add_argument("--token", default=os.environ.get("ROOMSTORE_TOKEN", ""),
                   help="shared secret. NOT authentication; read the "
                        "server.py docstring.")
    p.add_argument("--quality", type=int, default=80,
                   help="default JPEG quality; clients may override with q=")
    p.add_argument("--no-gpu", action="store_true",
                   help="listing only, for testing the HTTP contract without "
                        "torch")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_serve)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    # An `action="append"` default cannot itself be a list of defaults: argparse
    # APPENDS to it rather than replacing it, so a user asking for one size
    # would silently get three. Fill it in here instead.
    if getattr(a, "size", None) == [] and hasattr(a, "size_default"):
        a.size = a.size_default
    try:
        return int(a.fn(a))
    except StoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
