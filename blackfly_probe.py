"""blackfly_probe.py - is the weld camera alive, what is it, and is the frame sharp.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python blackfly_probe.py
    /mnt/ssd/tank_venv/bin/python blackfly_probe.py --out /mnt/ssd/weld_captures/probe.png

Opens the FLIR Blackfly S through Aravis (WELD_INSPECTION.md section 3,
installed by setup_blackfly.sh), prints what the camera says about itself,
lets auto exposure settle, grabs one frame and saves it as a PNG with a
sharpness score beside it.

The score is the variance of the Laplacian of the grey image, over the whole
frame and over a 3 x 3 grid of tiles. It is RELATIVE: it only means something
against another frame of the same scene, which is how the focus band gets
measured (move the target, watch the number peak). The per-tile grid matters
because looking down at a floor, only a horizontal band of the frame is ever
in focus (WELD_INSPECTION.md 3b item 3), and a whole-frame number hides that.

It changes nothing that persists on the camera: auto exposure and gain are
turned on for this run only, and nothing is saved to the camera's user sets.
"""

import argparse
import os
import sys
import time

import numpy as np

import gi
gi.require_version("Aravis", "0.8")
from gi.repository import Aravis  # noqa: E402

# Frames to throw away while auto exposure settles. At the 10 fps set below
# that is 3 s, which is ample for an indoor scene that is not changing.
SETTLE_FRAMES = 30
FRAME_RATE_HZ = 10.0
POP_TIMEOUT_US = 3_000_000


def feature(dev, name):
    """A feature's value as text, or a short reason it could not be read.

    Through the GenICam node, because Aravis 0.8.20 (Ubuntu 22.04's) has no
    ArvDevice.get_feature_value_as_string; that arrived in a later release."""
    node = dev.get_feature(name)
    if node is None:
        return "(no such feature)"
    try:
        return node.get_value_as_string()
    except Exception as exc:  # noqa: BLE001
        return f"(unreadable: {exc.__class__.__name__})"


def sharpness(grey, tiles=3):
    import cv2
    lap = cv2.Laplacian(grey, cv2.CV_64F)
    h, w = grey.shape
    grid = np.zeros((tiles, tiles))
    for r in range(tiles):
        for c in range(tiles):
            grid[r, c] = lap[r * h // tiles:(r + 1) * h // tiles,
                             c * w // tiles:(c + 1) * w // tiles].var()
    return float(lap.var()), grid


def to_bgr(data, w, h, fmt):
    import cv2
    raw = np.frombuffer(data, dtype=np.uint8)
    if fmt == "BGR8":
        return raw.reshape(h, w, 3).copy()
    if fmt == "RGB8":
        return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if fmt == "Mono8":
        return cv2.cvtColor(raw.reshape(h, w), cv2.COLOR_GRAY2BGR)
    bayer = {"BayerRG8": cv2.COLOR_BayerRG2BGR, "BayerGR8": cv2.COLOR_BayerGR2BGR,
             "BayerGB8": cv2.COLOR_BayerGB2BGR, "BayerBG8": cv2.COLOR_BayerBG2BGR}
    if fmt in bayer:
        # OpenCV's Bayer names are offset by one from GenICam's: GenICam
        # BayerRG (R at 0,0) is OpenCV's BayerBG. Use the GenICam->OpenCV map.
        fix = {"BayerRG8": cv2.COLOR_BayerBG2BGR, "BayerGR8": cv2.COLOR_BayerGB2BGR,
               "BayerGB8": cv2.COLOR_BayerGR2BGR, "BayerBG8": cv2.COLOR_BayerRG2BGR}
        return cv2.cvtColor(raw.reshape(h, w), fix[fmt])
    raise ValueError(f"no converter for pixel format {fmt}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="/mnt/ssd/weld_captures/probe.png",
                    help="where to save the frame (directory is created)")
    args = ap.parse_args()

    Aravis.update_device_list()
    n = Aravis.get_n_devices()
    if n == 0:
        sys.exit("no GenICam camera found. Is it plugged into a USB-A port on "
                 "the Jetson, and was setup_blackfly.sh run?")
    for i in range(n):
        print(f"device {i}: {Aravis.get_device_id(i)}  "
              f"({Aravis.get_device_protocol(i)})")

    cam = Aravis.Camera.new(None)
    dev = cam.get_device()
    # ASYNC, not Aravis's default SYNC. Measured on this Jetson 2026-10-01:
    # in SYNC mode the 52-byte leader arrives and the first 1 MB payload
    # transfer never completes (n_transferred_bytes 52, every pop a
    # timeout); in ASYNC mode the same stream delivers complete frames.
    if hasattr(dev, "set_usb_mode"):
        dev.set_usb_mode(Aravis.UvUsbMode.ASYNC)
    print()
    for name in ("DeviceVendorName", "DeviceModelName", "DeviceSerialNumber",
                 "DeviceFirmwareVersion", "SensorWidth", "SensorHeight",
                 "DeviceLinkSpeed", "DeviceTemperature"):
        print(f"  {name:22s} {feature(dev, name)}")
    formats = list(cam.dup_available_pixel_formats_as_strings())
    print(f"  {'pixel formats':22s} {', '.join(formats)}")

    fmt = next((f for f in ("BGR8", "RGB8", "BayerRG8", "BayerGR8",
                            "BayerGB8", "BayerBG8", "Mono8") if f in formats), None)
    if fmt is None:
        sys.exit("none of the 8-bit formats this probe converts is offered")
    cam.set_pixel_format_from_string(fmt)
    try:
        cam.set_frame_rate(FRAME_RATE_HZ)
    except Exception as exc:  # noqa: BLE001
        print(f"  (frame rate not set: {exc})")
    cam.set_exposure_time_auto(Aravis.Auto.CONTINUOUS)
    try:
        cam.set_gain_auto(Aravis.Auto.CONTINUOUS)
    except Exception:  # noqa: BLE001
        pass

    stream = cam.create_stream(None, None)
    payload = cam.get_payload()
    for _ in range(8):
        stream.push_buffer(Aravis.Buffer.new_allocate(payload))

    good = bad = 0
    frame = None
    t0 = time.monotonic()
    cam.start_acquisition()
    try:
        for _ in range(SETTLE_FRAMES + 1):
            buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
            if buf is None:
                print("  timed out waiting for a frame")
                break
            if buf.get_status() == Aravis.BufferStatus.SUCCESS:
                good += 1
                frame = (bytes(buf.get_data()), buf.get_image_width(),
                         buf.get_image_height())
            else:
                bad += 1
            stream.push_buffer(buf)
    finally:
        cam.stop_acquisition()
    dt = time.monotonic() - t0

    print()
    print(f"  frames {good} good, {bad} incomplete, in {dt:.1f} s, format {fmt}")
    print(f"  exposure {cam.get_exposure_time():.0f} us   gain "
          f"{cam.get_gain():.1f} dB   (auto, settled over {SETTLE_FRAMES} frames)")
    if frame is None:
        sys.exit("no complete frame. If 'incomplete' is high, check "
                 "usbfs_memory_mb is 1000 and the camera is on a USB 3 port.")

    import cv2
    data, w, h = frame
    img = to_bgr(data, w, h, fmt)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, img)
    whole, grid = sharpness(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    print(f"  saved {args.out}  ({w} x {h})")
    print(f"  sharpness, whole frame: {whole:.1f}   (relative; compare frames "
          f"of the same scene)")
    print("  sharpness by tile, top row first:")
    for row in grid:
        print("    " + "  ".join(f"{v:8.1f}" for v in row))


if __name__ == "__main__":
    main()
