"""make_icons.py - draw the PWA icons with numpy and zlib. No Pillow.

The Jetson venv is five packages and Pillow is not one of them, so the icons
are rasterised here and committed. Re-run only if the artwork changes:

    python web/make_icons.py
"""
import struct
import zlib

import numpy as np

BG = (23, 27, 34)
RING = (48, 55, 71)
ACCENT = (143, 176, 255)
INK = (27, 36, 55)


def render(n: int) -> np.ndarray:
    s = n / 512.0
    img = np.zeros((n, n, 3), dtype=np.float64)
    img[:] = BG
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64) + 0.5
    cx = cy = n / 2.0
    r = np.hypot(xx - cx, yy - cy)

    def ring(rad, width, colour, alpha=1.0):
        m = np.clip(1.0 - np.abs(r - rad * s) / (width * s * 0.5), 0.0, 1.0)
        for c in range(3):
            img[:, :, c] += (colour[c] - img[:, :, c]) * m * alpha

    ring(150, 14, RING)
    ring(96, 10, RING)
    ring(150, 8, ACCENT, 0.55)

    # the sensing wedge
    ang = np.degrees(np.arctan2(-(yy - cy), xx - cx))
    wedge = (ang >= 0) & (ang <= 45) & (r <= 150 * s)
    for c in range(3):
        img[:, :, c] = np.where(wedge, img[:, :, c] + (ACCENT[c] - img[:, :, c]) * 0.30,
                                img[:, :, c])

    # chassis
    body = (np.abs(xx - cx) <= 60 * s) & (np.abs(yy - cy) <= 44 * s)
    for c in range(3):
        img[:, :, c] = np.where(body, ACCENT[c], img[:, :, c])

    # nose, so the icon has a heading like the tank on the map does
    nose = (xx - cx >= 16 * s) & (xx - cx <= 60 * s) & \
           (np.abs(yy - cy) <= (60 * s - (xx - cx)) * 0.72)
    for c in range(3):
        img[:, :, c] = np.where(nose, INK[c], img[:, :, c])

    # rounded corners, so it does not look wrong on a home screen
    rad = 96 * s
    dx = np.maximum(np.abs(xx - cx) - (n / 2 - rad), 0)
    dy = np.maximum(np.abs(yy - cy) - (n / 2 - rad), 0)
    outside = np.hypot(dx, dy) > rad
    for c in range(3):
        img[:, :, c] = np.where(outside, BG[c], img[:, :, c])
    return np.clip(img, 0, 255).astype(np.uint8)


def write_png(path: str, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


if __name__ == "__main__":
    for size in (192, 512):
        write_png(f"icon-{size}.png", render(size))
        print(f"wrote icon-{size}.png")
