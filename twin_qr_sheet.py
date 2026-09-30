"""twin_qr_sheet.py - printable QR labels for the demo warehouse.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python twin_qr_sheet.py --empty --limit 12
    # -> twin_data/labels.html, open it and print

or, with twin_server.py running, open  http://<jetson>:8090/labels?empty=1
on any laptop and print from the browser. Same function either way.

Each label is one catalogue code, the item it stands for, and the slot it
fills, so whoever sticks it on a box can see where the twin will put it.

--empty prints only codes whose slot is EMPTY in the opening stock. Those are
the ones that make a box APPEAR when read, which is the demo; a code for a
stocked slot only turns that slot's tag green.

SIZE. The code prints 8 cm square. REALSENSE_PLAN 16.5 puts a 10 cm code's
decode range at about 1.5 m on the D455, so 8 cm reads out to about 1.2 m.
Print at 100% scale ("actual size"), not "fit to page".
"""

from __future__ import annotations

import argparse
import base64
import html
import os
from typing import List, Optional

import twin_layout

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "twin_data", "labels.html")
QR_CM = 8.0


def qr_png(text: str, px_per_module: int = 12) -> bytes:
    import cv2
    enc = cv2.QRCodeEncoder.create()
    m = enc.encode(text)                        # includes the quiet zone
    big = cv2.resize(m, (m.shape[1] * px_per_module, m.shape[0] * px_per_module),
                     interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", big)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def pick(layout: twin_layout.Layout, rack: str = "", empty: bool = False,
         limit: int = 0) -> List[twin_layout.Slot]:
    pre = set(layout.prefill)
    out = []
    for sid in layout.order:
        s = layout.slots[sid]
        if rack and s.rack != rack:
            continue
        if empty and sid in pre:
            continue
        out.append(s)
    return out[:limit] if limit > 0 else out


def render_html(layout: twin_layout.Layout, slots: List[twin_layout.Slot]) -> str:
    cards = []
    for s in slots:
        b64 = base64.b64encode(qr_png(s.code)).decode("ascii")
        cards.append(
            f'<div class="label"><img src="data:image/png;base64,{b64}" alt="">'
            f'<div class="code">{html.escape(s.code)}</div>'
            f'<div class="name">{html.escape(s.name)}</div>'
            f'<div class="slot">{html.escape(s.label())}</div></div>')
    title = html.escape(f"{layout.raw.get('name', 'Warehouse')} labels")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{title}</title><style>
@page {{ margin: 1cm; }}
body {{ font-family: system-ui, sans-serif; margin: 0; color: #1d2530; }}
.note {{ padding: 12px 16px; font-size: 14px; }}
@media print {{ .note {{ display: none; }} }}
.grid {{ display: flex; flex-wrap: wrap; gap: 0.6cm; padding: 0.4cm; }}
.label {{ width: 8.8cm; border: 1px dashed #b8c0ca; border-radius: 6px;
  padding: 0.4cm; text-align: center; break-inside: avoid; }}
.label img {{ width: {QR_CM}cm; height: {QR_CM}cm; image-rendering: pixelated; }}
.code {{ font: 700 20px ui-monospace, monospace; margin-top: 4px; }}
.name {{ font-size: 15px; margin-top: 2px; }}
.slot {{ font-size: 12px; color: #5b6673; margin-top: 2px; }}
</style></head><body>
<div class="note">{len(slots)} labels. Print at 100% (actual size) so each code is {QR_CM:g} cm.</div>
<div class="grid">{''.join(cards)}</div></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser(description="printable QR labels for the twin")
    ap.add_argument("--layout", default=twin_layout.DEFAULT_LAYOUT)
    ap.add_argument("--rack", default="", help="only this rack, e.g. B1")
    ap.add_argument("--empty", action="store_true",
                    help="only codes whose slot starts EMPTY (these make a box appear)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    lay = twin_layout.load(a.layout)
    slots = pick(lay, a.rack, a.empty, a.limit)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(render_html(lay, slots))
    print(f"  {len(slots)} labels -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
