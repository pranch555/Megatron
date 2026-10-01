"""twin_scan.py - read QR codes with a camera and fill the digital twin,
WITHOUT the rest of the robot stack running.

    cd /mnt/ssd/Megatron
    # the D455 on this Jetson (the control node must NOT be running; only one
    # process can open the camera)
    /mnt/ssd/tank_venv/bin/python twin_scan.py --source d455

    # any USB webcam, e.g. on a laptop
    /mnt/ssd/tank_venv/bin/python twin_scan.py --source webcam --webcam 0

    # no camera at all: a pretend AMR that reads a code every 4 s
    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake --every 4

    # the same, walking the WELD bay's inspection round instead
    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake --twin weld

    # the same, walking the ROOM's coupon inspection round instead
    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake --twin room

    # one code, once, then exit
    /mnt/ssd/tank_venv/bin/python twin_scan.py --code SKU-10042

WHILE DRIVING, DO NOT USE THIS. The control node owns the D455 then, so run
`./run_tank.sh --camera local --twin http://localhost:8090` and the node reads
the codes off the frames it already has (camera_client.CameraColourWorker).
This script and that flag share `twin_qr.QrFrameTap`, so a code read here and
a code read while driving go through the same decoder, the same debouncer and
the same POST.

ONE POST FOR EVERY TWIN. Every read goes to POST /api/scan with no twin
named; the server routes it by catalogue, code by code (a SKU- code to the
warehouse, WLD-300xx to the weld bay, WLD-310xx to the room). `--twin` only chooses
which catalogue the FAKE source reads from, so the fake path exercises exactly
the routing a real read takes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request

import twin_qr


def _get(url: str):
    with urllib.request.urlopen(url, timeout=3.0) as r:
        return json.loads(r.read().decode("utf-8"))


def _status(tap: twin_qr.QrFrameTap, poster: twin_qr.TwinPoster) -> str:
    srv = {True: "server ok", False: "SERVER UNREACHABLE", None: "server ?"}[poster.server_ok]
    return (f"  {tap.info()['fps']:5.1f} fps in, {tap.taken} decoded, "
            f"{tap.reads} codes read, last {tap.last_code or '-':12s} "
            f"{tap.decode_ms:5.1f} ms/decode, {srv}, "
            f"queued {poster.q.qsize()}")


def run_fake(a) -> int:
    """A pretend AMR: every `--every` seconds, read one code through the same
    POST path a real read takes. In the warehouse it reads an EMPTY slot (so a
    box appears); in the weld bay it reads the next PENDING weld in round
    order (so it walks the round the way an inspector would), and a random
    weld once every one has been inspected; the room's coupons are welds
    under the same rules, so it walks them the same way."""
    poster = twin_qr.TwinPoster(a.server, source="amr", token=a.token,
                                info=lambda: {"camera": "fake", "scan_hz": 1.0 / a.every},
                                log=print).start()
    rng = random.Random(a.seed)
    base = a.server.rstrip("/")
    # api prefix, the layout key holding the things to read, and their noun
    api, key, noun = {"weld": ("/api/weld/", "welds", "welds"),
                      "room": ("/api/room/", "welds", "coupon welds")}.get(
                          a.twin, ("/api/", "slots", "slots"))
    lay = _get(base + api + "layout")
    things = lay[key]
    print(f"  fake AMR: {len(things)} {noun} in {lay.get('name')}, "
          f"one read every {a.every:g} s")
    try:
        while True:
            st = _get(base + api + "state")
            todo = [t for t in things if t["id"] not in st["items"]]
            if a.twin in ("weld", "room"):
                # Both twins serve `welds` in round order, so the first one
                # not yet inspected is the next stop on the round.
                t = todo[0] if todo else rng.choice(things)
            else:
                t = rng.choice(todo or things)
            print(f"  read {t['code']}  -> {t['label']}  ({t['name']})")
            poster.send_scan(t["code"])
            time.sleep(a.every)
    except KeyboardInterrupt:
        return 0
    finally:
        poster.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="read QR codes and fill the digital twin")
    ap.add_argument("--server", default="http://localhost:8090")
    ap.add_argument("--token", default="")
    ap.add_argument("--source", choices=("d455", "webcam", "image", "fake"), default="d455")
    ap.add_argument("--webcam", type=int, default=0, help="camera index for --source webcam")
    ap.add_argument("--image", default="", help="a photo to scan repeatedly, for --source image")
    ap.add_argument("--hz", type=float, default=twin_qr.DEFAULT_HZ,
                    help=f"decodes per second (default {twin_qr.DEFAULT_HZ:g})")
    ap.add_argument("--every", type=float, default=4.0, help="seconds between fake reads")
    ap.add_argument("--twin", choices=("warehouse", "weld", "room"), default="warehouse",
                    help="which catalogue --source fake reads from (default warehouse)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--code", default="", help="send this one code and exit")
    a = ap.parse_args()

    if a.code:
        p = twin_qr.TwinPoster(a.server, source="amr", token=a.token)
        try:
            print(json.dumps(p._post("/api/scan", {"code": a.code, "source": "amr"}), indent=2))
        except Exception as e:                  # noqa: BLE001
            print(f"  could not reach {a.server}: {e}")
            return 1
        return 0
    if a.source == "fake":
        return run_fake(a)

    try:
        decoder = twin_qr.QrDecoder()
    except ImportError:
        print("  OpenCV is missing: pip install opencv-python-headless")
        return 1
    poster = twin_qr.TwinPoster(a.server, source="amr", token=a.token, log=print)
    tap = twin_qr.QrFrameTap(poster, hz=a.hz, camera=a.source, decoder=decoder,
                             log=print).start()

    import cv2
    grab = None
    if a.source == "d455":
        from camera_client import LocalCamera
        cam = LocalCamera()

        def grab():
            return cam.recv(timeout_ms=500)
    elif a.source == "webcam":
        cap = cv2.VideoCapture(a.webcam)
        if not cap.isOpened():
            print(f"  webcam {a.webcam} did not open")
            return 1

        def grab():
            ok, img = cap.read()
            return img if ok else None
    else:
        img0 = cv2.imread(a.image)
        if img0 is None:
            print(f"  could not read {a.image!r}")
            return 1

        def grab():
            time.sleep(1.0 / max(a.hz, 0.5))
            return img0

    print(f"  scanning with {a.source} at {a.hz:g} Hz, posting to {a.server}. Ctrl-C stops.")
    t_last = 0.0
    try:
        while True:
            f = grab()
            if f is not None:
                tap.offer(f)
            if time.monotonic() - t_last > 2.0:
                t_last = time.monotonic()
                sys.stdout.write("\r" + _status(tap, poster))
                sys.stdout.flush()
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        tap.close()


if __name__ == "__main__":
    raise SystemExit(main())
