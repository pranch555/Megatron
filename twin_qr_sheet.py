"""twin_qr_sheet.py - printable QR labels for the demo warehouse, the demo
weld bay and the demo room's weld-inspection coupons.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python twin_qr_sheet.py --empty --limit 12
    # -> twin_data/labels.html, open it and print
    /mnt/ssd/tank_venv/bin/python twin_qr_sheet.py --twin weld --pending
    # -> twin_data/weld_labels.html
    /mnt/ssd/tank_venv/bin/python twin_qr_sheet.py --twin room --pending
    # -> twin_data/room_labels.html

or, with twin_server.py running, open  http://<jetson>:8090/labels?empty=1
(or /labels?twin=weld&pending=1, or /labels?twin=room&pending=1) on any
laptop and print from the browser. Same functions either way.

Each warehouse label is one catalogue code, the item it stands for, and the
slot it fills, so whoever sticks it on a box can see where the twin will put
it. Each weld label is one weld's code, the weld's name and id, and where it
is, so whoever lays it on the floor puts it beside the right weld. A room
label is the same for one test coupon: its weld's code, name and id, and its
zone, so whoever lays out the taped zones puts each tag by the right coupon.

--empty prints only codes whose slot is EMPTY in the opening stock. Those are
the ones that make a box APPEAR when read, which is the demo; a code for a
stocked slot only turns that slot's tag green. --pending is the weld bay's
equivalent: only welds NOT inspected in the opening state, whose first read
records a new inspection rather than a re-inspection. The room uses the same
--pending, because its coupons are graded under the weld bay's rules.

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

import room_layout
import twin_layout
import weld_layout

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "twin_data", "labels.html")
DEFAULT_WELD_OUT = os.path.join(HERE, "twin_data", "weld_labels.html")
DEFAULT_ROOM_OUT = os.path.join(HERE, "twin_data", "room_labels.html")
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


def pick_welds(layout, station: str = "", pending: bool = False,
               limit: int = 0) -> List[weld_layout.Weld]:
    """Welds in round order, the order an inspector lays the tags out in.

    `layout` is a weld_layout.WeldLayout or a room_layout.RoomLayout; both
    have `welds`, `order` and `prefill`, and a room weld's `station` is its
    own id, so `station` picks exactly one coupon there."""
    pre = set(layout.prefill)
    out = []
    for wid in layout.order:
        w = layout.welds[wid]
        if station and w.station != station:
            continue
        if pending and wid in pre:
            continue
        out.append(w)
    return out[:limit] if limit > 0 else out


def _card(code: str, name: str, where: str) -> str:
    """One label. Every sheet uses it, so they all print identically."""
    b64 = base64.b64encode(qr_png(code)).decode("ascii")
    return (f'<div class="label"><img src="data:image/png;base64,{b64}" alt="">'
            f'<div class="code">{html.escape(code)}</div>'
            f'<div class="name">{html.escape(name)}</div>'
            f'<div class="slot">{html.escape(where)}</div></div>')


def _page(title: str, cards: List[str], hint: str = "") -> str:
    title = html.escape(title)
    hint = f" {html.escape(hint)}" if hint else ""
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
<div class="note">{len(cards)} labels. Print at 100% (actual size) so each code is {QR_CM:g} cm.{hint}</div>
<div class="grid">{''.join(cards)}</div></body></html>"""


def render_html(layout: twin_layout.Layout, slots: List[twin_layout.Slot]) -> str:
    cards = [_card(s.code, s.name, s.label()) for s in slots]
    return _page(f"{layout.raw.get('name', 'Warehouse')} labels", cards)


def render_weld_html(layout: weld_layout.WeldLayout,
                     welds: List[weld_layout.Weld]) -> str:
    cards = [_card(w.code, f"{w.name} · {w.id}", w.label()) for w in welds]
    return _page(f"{layout.raw.get('name', 'Weld bay')} labels", cards,
                 "Lay each tag on the floor beside its weld, on the side the "
                 "AMR inspects from.")


def render_room_html(layout: room_layout.RoomLayout,
                     welds: List[room_layout.Coupon]) -> str:
    cards = [_card(w.code, f"{w.name} · {w.id}", w.label()) for w in welds]
    return _page(f"{layout.raw.get('name', 'Room')} labels", cards,
                 "Lay each tag on the floor beside its coupon, inside the tape, "
                 "on the side the AMR inspects from.")


def main() -> int:
    ap = argparse.ArgumentParser(description="printable QR labels for the twins")
    ap.add_argument("--twin", choices=("warehouse", "weld", "room"), default="warehouse")
    ap.add_argument("--layout", default="",
                    help="the layout JSON (default: the twin's demo layout)")
    ap.add_argument("--rack", default="", help="warehouse: only this rack, e.g. B1")
    ap.add_argument("--empty", action="store_true",
                    help="warehouse: only codes whose slot starts EMPTY "
                         "(these make a box appear)")
    ap.add_argument("--station", default="",
                    help="weld bay: only this workpiece, e.g. P1; room: only this "
                         "coupon, e.g. Z2-1")
    ap.add_argument("--pending", action="store_true",
                    help="weld bay and room: only welds NOT inspected in the "
                         "opening state")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="",
                    help="default twin_data/labels.html, or weld_labels.html for "
                         "--twin weld, or room_labels.html for --twin room")
    a = ap.parse_args()
    if a.twin == "weld":
        wl = weld_layout.load(a.layout or weld_layout.DEFAULT_LAYOUT)
        items = pick_welds(wl, a.station, a.pending, a.limit)
        body = render_weld_html(wl, items)
        out = a.out or DEFAULT_WELD_OUT
    elif a.twin == "room":
        rl = room_layout.load(a.layout or room_layout.DEFAULT_LAYOUT)
        items = pick_welds(rl, a.station, a.pending, a.limit)
        body = render_room_html(rl, items)
        out = a.out or DEFAULT_ROOM_OUT
    else:
        lay = twin_layout.load(a.layout or twin_layout.DEFAULT_LAYOUT)
        items = pick(lay, a.rack, a.empty, a.limit)
        body = render_html(lay, items)
        out = a.out or DEFAULT_OUT
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"  {len(items)} labels -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
