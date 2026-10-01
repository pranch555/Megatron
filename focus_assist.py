"""focus_assist.py - a live sharpness number to turn the lens focus ring against.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python focus_assist.py
    /mnt/ssd/tank_venv/bin/python focus_assist.py --save /mnt/ssd/weld_captures/focus_best.png

HOW TO USE IT (WELD_INSPECTION.md 3b: working distance 1.2 m, f/8):

  1. Set the IRIS ring to f/8 first, then start this. Exposure is measured
     once at start and then frozen, so the number only moves with focus.
     Turning the iris afterwards changes the brightness and the number with
     it; restart after any iris change.
  2. Put a printed page of small text 1.2 m from the FRONT of the lens,
     square on to the camera and in the middle of the picture.
  3. Turn the FOCUS ring slowly. The number climbs to a peak and falls away.
     Go back to the peak, then lock the ring (its lock screw, or tape).
  4. Ctrl-C to stop. With --save, the sharpest frame seen is written out.

Which ring is which: the iris ring changes BRIGHTNESS, the focus ring changes
SHARPNESS. If the picture gets darker or lighter as you turn, it is the iris.

THE NUMBER is the variance of the Laplacian over the centre of the frame,
on a 2x area-downsampled grey image. It is RELATIVE: compare it only against
itself on the same scene. Two choices behind it, both about sensor noise,
which ALSO raises a Laplacian variance:
  - downsampling averages noise away while keeping the edges of printed text
  - exposure and gain are frozen after the first second, so the noise floor
    stays constant and the peak is the focus, not a gain change
"""

import argparse
import os
import sys
import time

import numpy as np

import gi
gi.require_version("Aravis", "0.8")
from gi.repository import Aravis  # noqa: E402

FRAME_RATE_HZ = 8.0
SETTLE_FRAMES = 12          # auto exposure runs over these, then it is frozen
CENTRE_FRAC = 0.30          # side of the measured square, as a frame fraction
POP_TIMEOUT_US = 3_000_000
BAR_WIDTH = 40


def open_camera():
    Aravis.update_device_list()
    if Aravis.get_n_devices() == 0:
        sys.exit("no GenICam camera found. Is it plugged into a USB-A port on "
                 "the Jetson, and was setup_blackfly.sh run?")
    cam = Aravis.Camera.new(None)
    dev = cam.get_device()
    # ASYNC: SYNC mode delivers only the 52-byte leader on this Jetson
    # (blackfly_probe.py, WELD_INSPECTION.md 3).
    if hasattr(dev, "set_usb_mode"):
        dev.set_usb_mode(Aravis.UvUsbMode.ASYNC)
    cam.set_pixel_format_from_string("Mono8")
    cam.set_frame_rate(FRAME_RATE_HZ)
    return cam


def score(grey):
    import cv2
    h, w = grey.shape
    s = int(min(h, w) * CENTRE_FRAC)
    y0, x0 = (h - s) // 2, (w - s) // 2
    roi = grey[y0:y0 + s, x0:x0 + s]
    small = cv2.resize(roi, (s // 2, s // 2), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--save", default="",
                    help="write the sharpest frame seen here on exit")
    args = ap.parse_args()

    cam = open_camera()
    cam.set_exposure_time_auto(Aravis.Auto.CONTINUOUS)
    try:
        cam.set_gain_auto(Aravis.Auto.CONTINUOUS)
    except Exception:  # noqa: BLE001
        pass

    stream = cam.create_stream(None, None)
    payload = cam.get_payload()
    for _ in range(6):
        stream.push_buffer(Aravis.Buffer.new_allocate(payload))

    best, best_frame, n, frozen = 0.0, None, 0, False
    cam.start_acquisition()
    print("measuring exposure ... keep the target still for a second")
    try:
        while True:
            buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
            if buf is None:
                print("\nno frame in 3 s - is the camera still connected?")
                break
            ok = buf.get_status() == Aravis.BufferStatus.SUCCESS
            if ok:
                w, h = buf.get_image_width(), buf.get_image_height()
                grey = np.frombuffer(buf.get_data(), dtype=np.uint8).reshape(h, w).copy()
            stream.push_buffer(buf)
            if not ok:
                continue
            n += 1
            if not frozen:
                if n < SETTLE_FRAMES:
                    continue
                cam.set_exposure_time_auto(Aravis.Auto.OFF)
                try:
                    cam.set_gain_auto(Aravis.Auto.OFF)
                except Exception:  # noqa: BLE001
                    pass
                frozen = True
                print(f"exposure frozen at {cam.get_exposure_time():.0f} us, gain "
                      f"{cam.get_gain():.1f} dB. Turn the focus ring now; Ctrl-C to stop.\n")
            v = score(grey)
            if v > best:
                best, best_frame = v, grey
            fill = int(BAR_WIDTH * v / best) if best > 0 else 0
            print(f"\r  sharpness {v:9.1f}   peak {best:9.1f}   "
                  f"[{'#' * fill}{' ' * (BAR_WIDTH - fill)}]   ",
                  end="", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        cam.stop_acquisition()

    print(f"peak sharpness this run: {best:.1f}")
    if args.save and best_frame is not None:
        import cv2
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        cv2.imwrite(args.save, best_frame)
        print(f"sharpest frame saved to {args.save}")


if __name__ == "__main__":
    main()
