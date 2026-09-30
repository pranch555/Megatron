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

    # one code, once, then exit
    /mnt/ssd/tank_venv/bin/python twin_scan.py --code SKU-10042

WHILE DRIVING, DO NOT USE THIS. The control node owns the D455 then, so run
`./run_tank.sh --camera local --twin http://localhost:8090` and the node reads
the codes off the frames it already has (camera_client.CameraColourWorker).
This script and that flag share `twin_qr.QrFrameTap`, so a code read here and
a code read while driving go through the same decoder, the same debouncer and
the same POST.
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
    """A pretend AMR: every `--every` seconds, read the code of an EMPTY slot
    (so a box appears), through the same POST path a real read takes."""
    poster = twin_qr.TwinPoster(a.server, source="amr", token=a.token,
                                info=lambda: {"camera": "fake", "scan_hz": 1.0 / a.every},
                                log=print).start()
    rng = random.Random(a.seed)
    lay = _get(a.server.rstrip("/") + "/api/layout")
    print(f"  fake AMR: {len(lay['slots'])} slots in {lay.get('name')}, one read every {a.every:g} s")
    try:
        while True:
            st = _get(a.server.rstrip("/") + "/api/state")
            empty = [s for s in lay["slots"] if s["id"] not in st["items"]]
            pool = empty or lay["slots"]
            s = rng.choice(pool)
            print(f"  read {s['code']}  -> {s['label']}  ({s['name']})")
            poster.send_scan(s["code"])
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
