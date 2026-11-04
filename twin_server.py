"""twin_server.py - the digital twin's server. Python standard library only.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python twin_server.py            # port 8090

then open the printed URL on any laptop or phone on the same network.

WHAT THIS IS. Read-mostly views of three DRAWN sites that fill in live as the
AMR reads QR codes:

    the WAREHOUSE  (`twin_layout.py`, `web/twin/demo_warehouse.json`), whose
                   racks fill as each slot's code is read
    the WELD BAY   (`weld_layout.py`, `web/weld/demo_weld.json`), where each
                   read of a weld's tag records an inspection, pass or defect
    the ROOM       (`room_layout.py`, `web/room/demo_room.json`), a drawn copy
                   of a real lab room with four taped zones of test coupons,
                   where each read of a coupon's tag records an inspection of
                   its weld under EXACTLY the weld bay's contract

Each catalogue code belongs to exactly one slot or weld, and no code
is in two catalogues (the server refuses to start otherwise). A scan arrives
as one small POST, the server decides which twin it belongs to and what it
means, saves it, and pushes it to every open browser of THAT twin within a
frame.

    GET  /                  the DOORS: the welcome page (web/home/)
    GET  /twin/             the warehouse twin (web/twin/)
    GET  /weld/             the weld inspection twin (web/weld/)
    GET  /room/             the room's weld inspection twin (web/room/)
    GET  /home/ /twin/ /weld/ /room/ /theme/<file>
                            static files, path-traversal checked; nothing else
                            under web/ is served from here
    GET  /api/links         where the AMR map is, whether it is up, the twins
    GET  /labels            printable QR labels; ?twin=weld for the weld tags,
                            ?twin=room for the room's coupon tags

EVERY TWIN has the same endpoints under its own prefix: `/api/` for the
warehouse, `/api/weld/` for the weld bay, `/api/room/` for the room.

    GET  <prefix>layout     everything to draw
    GET  <prefix>state      one snapshot, for curl
    GET  <prefix>events     SERVER-SENT EVENTS: a snapshot, then every change
    POST <prefix>simulate   the demo button
    POST <prefix>reset      the opening state
    POST /api/weld/scan     always the weld bay
    POST /api/room/scan     always the room

    POST /api/scan          {"code": "SKU-10042", "source": "amr"}. ROUTED by
                            catalogue: a warehouse code to the warehouse, a
                            weld bay code (WLD-300xx) to the weld bay, a room
                            code (WLD-310xx) to the room, and a code in none
                            of them is recorded as unknown in ALL THREE feeds.
                            "twin": "warehouse"|"weld"|"room" in the body
                            overrides that. A weld bay or room scan may carry
                            "grade": "pass"|"fail" and "defect"; without them
                            it is graded from the layout's demo condition.
    POST /api/heartbeat     {"source": "amr", "camera": "d455", ...}. ONE AMR
                            serves every twin, so this is shared and its `amr`
                            event goes out on every event stream.

THE ROOM TWIN'S AMR IS THE REAL ONE. The room is a drawn copy of the real lab
and the AMR really is in it, so its event stream also carries `pose` events:
where the AMR is in ROOM coordinates, about 10 times a second, with the goal
it is driving to and its planned route. They come from the robot console's
own state stream (`/ws?maps=0&readonly=1`: state frames only, and the robot
refuses commands on it), converted by `room_pose` with the room's `dock` as
the place the AMR started. The warehouse and the weld bay are fictional sites;
their AMR stays a stand-in.

    POST /api/room/goal     {"x": 2.8, "z": 3.1}, a spot on the room's floor.
                            Sent to the robot as its own `goto`, converted back
                            into the robot's frame, and the reply is the
                            ROBOT's answer: the route length, or why it will
                            not go (its planner is the judge, on its own map).
    POST /api/room/stop     the robot's `cancel`: stop driving to the goal.

WHY SERVER-SENT EVENTS AND NOT THE CONSOLE'S WEBSOCKET. Everything here flows
one way, server to browser; the only inputs are POSTs from the scanner and
the demo buttons. EventSource reconnects by itself and needs no framing code,
so this file carries none of webserver.py's RFC 6455 codec.

THE ROOM TWIN CAN SEND THE AMR TO A SPOT, AND NOTHING ELSE CAN. Until
2026-10-13 nothing here could drive the tank at all; Pranav then asked for the
room twin to set goals "like the AMR map". Exactly two commands can leave this
server, `goto` and `cancel`, only from the room twin, only while the AMR's
position is live and anchored to the room, and through the console's own
`POST /api/cmd`, so the robot's arbiter, planner and safety layer judge them
exactly as they judge the AMR map's. `--view-only` turns even those off (a
screen for managers who should watch, not drive). The state stream stays
read-only either way. `--console-token` is the console's `--token`, if it has
one.

TWO CLOCKS. Every message carries `server_now`, and the page measures "how
long ago" against the SERVER's clock, never its own: a manager's laptop is
not synchronised with the Jetson, and CLAUDE.md 15.4 is what comparing two
unsynchronised clocks does.

SILENCE MUST NOT LOOK LIKE WORKING (CLAUDE.md 26.1). The page shows two
separate liveness facts: is the page connected to this server (a `ping`
every PING_S), and is anything actually scanning (a heartbeat from the AMR
younger than AMR_OFFLINE_S). "Connected, AMR offline" and "connected, AMR
scanning, nothing in view" are different states and are drawn differently.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import queue
import random
import socket
import struct
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

import room_layout
import twin_layout
import weld_layout

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")
# Only these folders of web/ are served from here. The AMR console's own files
# live in web/ too and are served by the robot (webserver.py); opened from
# this port it would reach for a websocket that is not here.
STATIC_ROOTS = ("home", "twin", "weld", "room", "theme")
TWINS = ("warehouse", "weld", "room")
DEFAULT_CONSOLE = "http://127.0.0.1:8080"
# 1 s, not the 2 s it was: the doors page now draws the AMR's live ray fan from
# this probe (`radar`), and a fan that jumps every 2 s reads as a stall. One
# GET of a ~3 kB snapshot a second costs the console nothing it would notice.
CONSOLE_POLL_S = 1.0
# The console's state stream, for the room twin's live AMR. State frames only
# (no map, no cloud: those are megabytes and this wants about 60 bytes of
# pose), and read-only, so the robot itself refuses any command on it.
CONSOLE_STREAM_PATH = "/ws?maps=0&readonly=1"
# The console sends state at 10 Hz and pings every few seconds, so this much
# silence is a dead link, not a quiet one.
CONSOLE_STREAM_SILENT_S = 3.0
CONSOLE_STREAM_MAX_FRAME = 16 * 1024 * 1024
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
# A pose the robot itself says not to trust. `pose` keeps arriving in both
# cases: frozen at the last odometry when the estimator has gone silent, and
# invented when it has diverged (CLAUDE.md 15.8, 21.3).
# A goal is sent only on a pose this fresh, the twin page's own staleness rule
# (twin_kit LIVE_STALE_S): a goal is turned into the robot's frame through
# the anchor, and a click on a page that is drawing a lost AMR was aimed at a
# picture, not at the robot.
GOAL_POSE_MAX_AGE_S = 3.0
# The route drawn in the room is the robot's planned path, thinned to at most
# this many points; it rides every pose event, so it is kept small.
ROUTE_MAX_POINTS = 40
# The only commands the twins may send, and only the room twin sends them.
TWIN_COMMANDS = ("goto", "cancel")
POSE_DISTRUST = {"watchdog_odom": "no odometry: the LiDAR estimator has gone quiet",
                 "diverged": "localisation diverged"}
DEFAULT_STATE = os.path.join(HERE, "twin_data", "state.json")
DEFAULT_PORT = 8090

PING_S = 5.0                # keepalive on the event stream
AMR_OFFLINE_S = 6.0         # three missed 2 s heartbeats
AMR_EVENT_MIN_S = 2.0       # heartbeats are re-broadcast at most this often
FEED_LEN = 40               # recent scans kept for a page that loads late
CLIENT_QUEUE = 512          # events a slow browser may fall behind by
MAX_BODY = 64 * 1024        # nothing legitimate POSTs more than a few bytes
MAX_CODE_LEN = 128

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".woff2": "font/woff2",
}

# Slot states. EMPTY is the absence of an entry, so a snapshot only ever
# lists what is on a shelf.
STOCK = "stock"             # on the shelf, not yet read by the AMR
VERIFIED = "verified"       # the AMR read its code

# What a scan did. One word each, so the page and the tests agree on them.
FILLED = "filled"           # the slot was empty; a box appears
CONFIRMED = "verified"      # the slot held stock; its tag turns green
RESCANNED = "rescanned"     # already verified; its time is refreshed
UNKNOWN = "unknown"         # not in the catalogue; shown, never dropped

# Weld outcomes. A weld with no entry is PENDING (not inspected yet), so, as
# with the shelves, a snapshot only lists what has actually been looked at.
PASS = "pass"
FAIL = "fail"
GRADES = (PASS, FAIL)
# Counted BESIDE pass/fail, not instead of them: a re-inspection that passes
# adds one to `pass` and one to `reinspect`.
REINSPECT = "reinspect"
DEFAULT_DEFECT = "Defect"   # a FAIL posted with no defect text
MAX_DEFECT_LEN = 64
# The opening state: the previous shift inspected the first part of the round
# between this many seconds ago, the start of the round longest ago.
PREFILL_AGE_S = (1.0 * 3600.0, 6.0 * 3600.0)
PREVIOUS_SHIFT = "previous shift"


class CatalogueClash(ValueError):
    """A code is in more than one catalogue. /api/scan routes by catalogue,
    so such a code would land in whichever twin is checked first and look
    absent from the others. Refused at start rather than resolved by an order
    nobody chose."""


class AmrLink:
    """The ONE AMR every twin shows, under its own lock.

    The robot does not know which twin it is serving; it heartbeats once.
    Keeping liveness here, and having each twin's snapshot READ it, means the
    warehouse, the weld bay and the room can never disagree about whether
    the AMR is online, which copies updated separately eventually would.
    """

    KEEP = ("source", "camera", "fps", "frames", "decodes", "last_code",
            "scan_hz", "decode_ms")

    def __init__(self):
        self.lock = threading.Lock()
        self.amr: Dict[str, Any] = {"online": False, "t": 0.0}
        self._sent = 0.0

    def heartbeat(self, info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Record an AMR heartbeat. Returns an event only when it is worth
        broadcasting: the AMR just came online, or AMR_EVENT_MIN_S passed."""
        now = time.time()
        with self.lock:
            was = self.amr.get("online", False)
            keep = {k: info[k] for k in self.KEEP if k in info}
            self.amr = dict(keep, online=True, t=now)
            if was and now - self._sent < AMR_EVENT_MIN_S:
                return None
            self._sent = now
            return dict(self.amr)

    def tick(self) -> Optional[Dict[str, Any]]:
        """Called once a second. Emits one `amr` event when heartbeats stop."""
        now = time.time()
        with self.lock:
            if self.amr.get("online") and now - self.amr.get("t", 0) > AMR_OFFLINE_S:
                self.amr = dict(self.amr, online=False)
                return dict(self.amr)
        return None

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.amr)


class TwinState:
    """Everything that changes, under one lock, saved on every change.

    `rev` increases by one per change. A browser that receives a snapshot at
    rev N ignores any queued event at or below N, so subscribing before the
    snapshot is taken (which the handler does, to lose nothing) cannot apply
    an event twice.

    `amr` is the shared AmrLink. A state built on its own (the tests do) gets
    a private one, which behaves exactly as the single-twin server did.
    """

    def __init__(self, layout: twin_layout.Layout, path: Optional[str],
                 amr: Optional[AmrLink] = None):
        self.layout = layout
        self.path = path
        self.lock = threading.Lock()
        self.rev = 0
        self.items: Dict[str, Dict[str, Any]] = {}
        self.feed: Deque[Dict[str, Any]] = deque(maxlen=FEED_LEN)
        self.counts = {FILLED: 0, CONFIRMED: 0, RESCANNED: 0, UNKNOWN: 0}
        self.link = amr if amr is not None else AmrLink()
        if not self._load():
            self._reset_locked()
            self._save()

    @property
    def amr(self) -> Dict[str, Any]:
        return self.link.snapshot()

    # -- persistence --------------------------------------------------------

    def _load(self) -> bool:
        if not self.path or not os.path.exists(self.path):
            return False
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        # A state saved against a DIFFERENT layout would put boxes on slots
        # that no longer exist, or on the wrong ones. Start fresh instead.
        if d.get("digest") != self.layout.digest:
            return False
        items = {k: v for k, v in (d.get("items") or {}).items()
                 if k in self.layout.slots}
        self.items = items
        self.rev = int(d.get("rev", 0))
        self.feed.extend(d.get("feed") or [])
        self.counts.update(d.get("counts") or {})
        return True

    def _save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"digest": self.layout.digest, "rev": self.rev,
                       "items": self.items, "feed": list(self.feed),
                       "counts": self.counts}, f)
        os.replace(tmp, self.path)

    # -- changes -------------------------------------------------------------

    def _reset_locked(self) -> None:
        now = time.time()
        self.items = {sid: {"state": STOCK, "t": now, "source": "stock"}
                      for sid in self.layout.prefill}
        self.feed.clear()
        self.counts = {FILLED: 0, CONFIRMED: 0, RESCANNED: 0, UNKNOWN: 0}
        self.rev += 1

    def reset(self) -> Dict[str, Any]:
        with self.lock:
            self._reset_locked()
            self._save()
            return self._snapshot_locked()

    def scan(self, code: str, source: str = "amr",
             t: Optional[float] = None) -> Dict[str, Any]:
        """Apply one read and return the event to broadcast."""
        code = str(code).strip()[:MAX_CODE_LEN]
        now = time.time() if t is None else float(t)
        with self.lock:
            slot = self.layout.by_code.get(code)
            if slot is None:
                result = UNKNOWN
            else:
                prev = self.items.get(slot.id)
                if prev is None:
                    result = FILLED
                elif prev.get("state") == STOCK:
                    result = CONFIRMED
                else:
                    result = RESCANNED
                first = (prev or {}).get("first", now) if result == RESCANNED else now
                self.items[slot.id] = {"state": VERIFIED, "t": now,
                                       "first": first, "source": source}
            self.counts[result] = self.counts.get(result, 0) + 1
            self.rev += 1
            ev = {"rev": self.rev, "result": result, "code": code,
                  "source": source, "t": now}
            if slot is not None:
                ev.update(slot=slot.id, name=slot.name, label=slot.label(),
                          category=slot.category)
            self.feed.appendleft(ev)
            self._save()
            return ev

    def simulate(self, rng: random.Random) -> Dict[str, Any]:
        """Scan a random catalogue code, preferring EMPTY slots so the demo
        button usually makes a box appear rather than a tag change colour."""
        with self.lock:
            empty = [s for s in self.layout.order if s not in self.items]
            stock = [s for s, v in self.items.items() if v.get("state") == STOCK]
        pool = empty if (empty and (rng.random() < 0.75 or not stock)) else stock
        if not pool:
            pool = list(self.layout.order)
        sid = rng.choice(pool)
        return self.scan(self.layout.slots[sid].code, source="sim")

    def heartbeat(self, info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Kept for callers holding a bare TwinState: the shared link's."""
        return self.link.heartbeat(info)

    def tick(self) -> Optional[Dict[str, Any]]:
        return self.link.tick()

    def _snapshot_locked(self) -> Dict[str, Any]:
        n = len(self.layout.slots)
        filled = len(self.items)
        verified = sum(1 for v in self.items.values() if v.get("state") == VERIFIED)
        return {"rev": self.rev, "digest": self.layout.digest,
                "items": self.items, "feed": list(self.feed),
                "counts": dict(self.counts), "amr": self.link.snapshot(),
                "stats": {"slots": n, "filled": filled, "verified": verified}}

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self._snapshot_locked()))


def parse_grade(grade: Any, defect: Any = None) -> Tuple[Optional[str], str]:
    """A grade posted WITH a scan, checked. (None, "") when there is none.

    Raises ValueError on anything but "pass" or "fail", so the handler can
    answer 400 BEFORE any state changes. A scanner that sends a grade nobody
    understands has a bug, and recording its read as a demo-graded inspection
    would hide that bug behind a plausible result.
    """
    if grade is None:
        return None, ""
    if grade not in GRADES:
        raise ValueError(f"grade must be 'pass' or 'fail', got {grade!r}")
    if grade == PASS:
        return PASS, ""
    text = "" if defect is None else str(defect).strip()[:MAX_DEFECT_LEN]
    return FAIL, text or DEFAULT_DEFECT


def prefill_ages(layout: Any) -> List[float]:
    """How long ago, in seconds, each prefilled weld was inspected in the
    opening state, in round order. `layout` is a WeldLayout or a RoomLayout;
    only its `raw` and `prefill` are read.

    Seeded by `prefill.seed`, which neither weld_layout nor room_layout uses
    (each prefill is simply the first part of the round), so a reset always
    tells the same story. Sorted so the ages DECREASE along the round: the
    round was walked in order, so its first stop was visited longest ago.
    """
    pf = layout.raw.get("prefill") or {}
    rng = random.Random(int(pf.get("seed", 5)))
    lo, hi = PREFILL_AGE_S
    return sorted((rng.uniform(lo, hi) for _ in layout.prefill), reverse=True)


def _weld_counts() -> Dict[str, int]:
    return {PASS: 0, FAIL: 0, UNKNOWN: 0, REINSPECT: 0}


class _RoundState:
    """A ROUND of things, each visited once or more, the first part of it
    already visited in the opening state. WeldState is the one subclass, and
    it serves both the weld bay and the room.

    The same shape and rules as TwinState: one lock, saved atomically on
    every change, `rev` up by one per change, and a state saved against a
    different layout is not loaded. The warehouse's TwinState is left as its
    own class on purpose: its prefill is a seeded sample rather than the
    start of a round, and its file handling differs in small ways (it does
    not drop a non-dict item on load) that a shared base would change.

    A subclass supplies `_ids` (the layout's id -> thing map), `_fresh_counts`,
    `_reset_locked` and `_snapshot_locked`.
    """

    def __init__(self, layout: Any, path: Optional[str],
                 amr: Optional[AmrLink] = None):
        self.layout = layout
        self.path = path
        self.lock = threading.Lock()
        self.rev = 0
        self.items: Dict[str, Dict[str, Any]] = {}
        self.feed: Deque[Dict[str, Any]] = deque(maxlen=FEED_LEN)
        self.counts = self._fresh_counts()
        self.link = amr if amr is not None else AmrLink()
        if not self._load():
            self._reset_locked()
            self._save()

    def _ids(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _fresh_counts(self) -> Dict[str, int]:
        raise NotImplementedError

    def _reset_locked(self) -> None:
        raise NotImplementedError

    def _snapshot_locked(self) -> Dict[str, Any]:
        raise NotImplementedError

    # -- persistence --------------------------------------------------------

    def _load(self) -> bool:
        if not self.path or not os.path.exists(self.path):
            return False
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        # Ids and codes are numbered along the round, so a state saved
        # against a different layout would mark the wrong things. Start fresh.
        if d.get("digest") != self.layout.digest:
            return False
        known = self._ids()
        self.items = {k: v for k, v in (d.get("items") or {}).items()
                      if k in known and isinstance(v, dict)}
        self.rev = int(d.get("rev", 0))
        self.feed.extend(d.get("feed") or [])
        self.counts.update(d.get("counts") or {})
        return True

    def _save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"digest": self.layout.digest, "rev": self.rev,
                       "items": self.items, "feed": list(self.feed),
                       "counts": self.counts}, f)
        os.replace(tmp, self.path)

    # -- changes -------------------------------------------------------------

    def reset(self) -> Dict[str, Any]:
        with self.lock:
            self._reset_locked()
            self._save()
            return self._snapshot_locked()

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self._snapshot_locked()))


class WeldState(_RoundState):
    """Weld inspections, for the weld bay AND the room (the persistence and
    rules are _RoundState's).

    An item is one weld's LATEST inspection, plus when it was FIRST inspected
    and how many times. A weld with no item is pending.

    `layout` is a weld_layout.WeldLayout or a room_layout.RoomLayout: only
    `welds`, `order`, `by_code`, `prefill`, `digest` and `raw` are read, and
    each weld's `truth`, `defect`, `name`, `label()`, `zone`, `station` and
    `type`. `twin` is the name every event carries ("weld" or "room"), so a
    page can tell whose read it is. ONE class for both on purpose: the room's
    contract is the weld bay's word for word, and a second copy of these rules
    would be the first thing to drift.
    """

    def __init__(self, layout: Any, path: Optional[str],
                 amr: Optional[AmrLink] = None, twin: str = "weld"):
        # Set BEFORE the base class runs: it may reset, and a reset is fine,
        # but anything it does must already know whose twin this is.
        self.twin = twin
        super().__init__(layout, path, amr)

    def _ids(self) -> Dict[str, Any]:
        return self.layout.welds

    def _fresh_counts(self) -> Dict[str, int]:
        return _weld_counts()

    # -- changes -------------------------------------------------------------

    def _reset_locked(self) -> None:
        now = time.time()
        self.items = {}
        for wid, age in zip(self.layout.prefill, prefill_ages(self.layout)):
            w = self.layout.welds[wid]
            t = now - age
            self.items[wid] = {"state": w.truth, "defect": w.defect, "t": t,
                               "first": t, "source": PREVIOUS_SHIFT,
                               "graded_by": "demo", "n": 1}
        self.feed.clear()
        self.counts = _weld_counts()
        self.rev += 1

    def scan(self, code: str, source: str = "amr", t: Optional[float] = None,
             grade: Optional[str] = None, defect: Any = None) -> Dict[str, Any]:
        """Apply one read and return the event to broadcast.

        Graded from `grade` when the scanner judged the weld itself, else from
        the demo condition. Raises ValueError on a bad grade, before anything
        changes."""
        grade, defect = parse_grade(grade, defect)
        code = str(code).strip()[:MAX_CODE_LEN]
        now = time.time() if t is None else float(t)
        with self.lock:
            return self._scan_locked(code, source, now, grade, defect)

    def _scan_locked(self, code: str, source: str, now: float,
                     grade: Optional[str], defect: str) -> Dict[str, Any]:
        w = self.layout.by_code.get(code)
        item: Optional[Dict[str, Any]] = None
        prev: Optional[Dict[str, Any]] = None
        if w is None:
            result = UNKNOWN
        else:
            prev = self.items.get(w.id)
            if grade is None:
                result, text, by = w.truth, w.defect, "demo"
            else:
                result, text, by = grade, defect, "amr"
            item = {"state": result, "defect": text if result == FAIL else "",
                    "t": now, "first": prev.get("first", now) if prev else now,
                    "source": source, "graded_by": by,
                    "n": int(prev.get("n", 1)) + 1 if prev else 1}
            self.items[w.id] = item
        reinspect = prev is not None
        self.counts[result] = self.counts.get(result, 0) + 1
        if reinspect:
            self.counts[REINSPECT] = self.counts.get(REINSPECT, 0) + 1
        self.rev += 1
        ev: Dict[str, Any] = {"rev": self.rev, "twin": self.twin, "result": result,
                              "reinspect": reinspect, "code": code,
                              "source": source, "t": now}
        if w is not None and item is not None:
            ev.update(weld=w.id, name=w.name, label=w.label(), zone=w.zone,
                      station=w.station, type=w.type, grade=result,
                      defect=item["defect"], graded_by=item["graded_by"],
                      item=dict(item))
        self.feed.appendleft(ev)
        self._save()
        return ev

    def simulate(self, rng: random.Random) -> Dict[str, Any]:
        """Inspect the NEXT pending weld in round order, so the demo button
        walks the round the way an inspector would. Once every weld has been
        looked at, re-inspect a random one."""
        with self.lock:
            wid = next((i for i in self.layout.order if i not in self.items), None)
            if wid is None:
                wid = rng.choice(self.layout.order)
            return self._scan_locked(self.layout.welds[wid].code, "sim",
                                     time.time(), None, "")

    def _snapshot_locked(self) -> Dict[str, Any]:
        states = [v.get("state") for v in self.items.values()]
        return {"rev": self.rev, "digest": self.layout.digest,
                "items": self.items, "feed": list(self.feed),
                "counts": dict(self.counts), "amr": self.link.snapshot(),
                "stats": {"welds": len(self.layout.welds),
                          "inspected": len(self.items),
                          "passed": states.count(PASS),
                          "failed": states.count(FAIL)}}


class Hub:
    """Fan-out to every open event stream. A browser that stops reading gets
    its queue filled and is then DROPPED, rather than holding up everyone
    else or growing without bound."""

    def __init__(self):
        self.lock = threading.Lock()
        self.clients: List["queue.Queue[Tuple[str, Dict[str, Any]]]"] = []

    def subscribe(self) -> "queue.Queue":
        q: "queue.Queue" = queue.Queue(maxsize=CLIENT_QUEUE)
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q: "queue.Queue") -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def publish(self, kind: str, data: Dict[str, Any]) -> None:
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait((kind, data))
            except queue.Full:
                self.unsubscribe(q)
                try:
                    q.put_nowait(("_drop", {}))
                except queue.Full:
                    pass

    def __len__(self) -> int:
        with self.lock:
            return len(self.clients)


def _beside(state_path: Optional[str], prefix: str) -> Optional[str]:
    if not state_path:
        return None
    return os.path.join(os.path.dirname(state_path),
                        prefix + os.path.basename(state_path))


def derive_weld_state(state_path: Optional[str]) -> Optional[str]:
    """The weld bay's state file, kept BESIDE the warehouse's: twin_data/
    state.json gives twin_data/weld_state.json. None (in memory) stays None,
    so a test that runs the warehouse without a file runs the weld bay
    without one too."""
    return _beside(state_path, "weld_")


def derive_room_state(state_path: Optional[str]) -> Optional[str]:
    """The room's state file, beside the warehouse's as the weld bay's is:
    twin_data/state.json gives twin_data/room_state.json, and None stays
    None."""
    return _beside(state_path, "room_")


def catalogue_clash(*layouts: Any) -> List[str]:
    """Every code that is in more than one of the given catalogues (each a
    layout with a `by_code` map). Should be none. Called with the warehouse
    and the weld bay, as it always was, or with all three twins."""
    seen: Dict[str, int] = {}
    for lay in layouts:
        for code in set(lay.by_code):
            seen[code] = seen.get(code, 0) + 1
    return sorted(c for c, n in seen.items() if n > 1)


class TwinServer:
    def __init__(self, layout: twin_layout.Layout, state_path: Optional[str],
                 host: str = "0.0.0.0", port: int = DEFAULT_PORT,
                 token: str = "", web_dir: str = WEB_DIR, seed: int = 0,
                 console: str = DEFAULT_CONSOLE, *,
                 weld: Optional[weld_layout.WeldLayout] = None,
                 weld_state_path: Optional[str] = "derive",
                 room: Optional[room_layout.RoomLayout] = None,
                 room_state_path: Optional[str] = "derive",
                 can_drive: bool = True, console_token: str = ""):
        if weld is None:
            weld = weld_layout.load()
        if room is None:
            room = room_layout.load()
        named = list(zip(TWINS, (layout, weld, room)))
        clash = catalogue_clash(*(lay for _, lay in named))
        if clash:
            where = {c: [n for n, lay in named if c in lay.by_code] for c in clash[:3]}
            eg = "; ".join(f"{c} in the {' and the '.join(ns)}" for c, ns in where.items())
            raise CatalogueClash(
                f"{len(clash)} code(s) are in more than one catalogue, e.g. {eg}; "
                "/api/scan could not tell which twin they belong to. Change one "
                "catalogue's prefix or start.")
        self.layout = layout
        self.layout_json = json.dumps(layout.to_json()).encode("utf-8")
        # ONE AMR, THREE TWINS: every state reads the same link, and each twin
        # has its own Hub so a warehouse page never receives weld or room
        # events.
        self.amr = AmrLink()
        self.state = TwinState(layout, state_path, amr=self.amr)
        self.hub = Hub()
        if weld_state_path == "derive":
            weld_state_path = derive_weld_state(state_path)
        self.weld_layout = weld
        self.weld_layout_json = json.dumps(weld.to_json()).encode("utf-8")
        self.weld_state = WeldState(weld, weld_state_path, amr=self.amr)
        self.weld_hub = Hub()
        if room_state_path == "derive":
            room_state_path = derive_room_state(state_path)
        self.room_layout = room
        self.room_layout_json = json.dumps(room.to_json()).encode("utf-8")
        # The room speaks the weld bay's contract word for word, so
        # it is the weld bay's state class under its own name and file.
        self.room_state = WeldState(room, room_state_path, amr=self.amr, twin="room")
        self.room_hub = Hub()
        self.host, self.port = host, int(port)
        self.token = token
        self.web_dir = os.path.realpath(web_dir)
        self.rng = random.Random(seed)
        self.stopping = threading.Event()
        self.console = console.rstrip("/") if console else ""
        self.console_status: Dict[str, Any] = {"up": False, "checked": False}
        # The real AMR in the room twin: the last `pose` event sent (with
        # `at`, this server's clock), the console `t` it came from, and why
        # there is none when the console has a pose but no anchor.
        self.room_pose_last: Optional[Dict[str, Any]] = None
        # The anchor the last pose was converted with, for turning a clicked
        # goal back into the robot's frame.
        self._origin_last: Optional[Dict[str, float]] = None
        self.can_drive = bool(can_drive)
        self.console_token = console_token
        self._pose_t: Any = None
        self._streamed = False
        self.pose_note = ""
        self.httpd: Optional[ThreadingHTTPServer] = None
        self._threads: List[threading.Thread] = []

    # -- the actions, shared by HTTP and by tests ---------------------------

    def do_scan(self, code: str, source: str = "amr") -> Dict[str, Any]:
        ev = self.state.scan(code, source)
        self.hub.publish("scan", self._stamp(ev))
        return ev

    def do_simulate(self) -> Dict[str, Any]:
        ev = self.state.simulate(self.rng)
        self.hub.publish("scan", self._stamp(ev))
        return ev

    def do_reset(self) -> Dict[str, Any]:
        snap = self.state.reset()
        self.hub.publish("snapshot", self._stamp(snap))
        return snap

    def do_weld_scan(self, code: str, source: str = "amr",
                     grade: Optional[str] = None, defect: Any = None) -> Dict[str, Any]:
        ev = self.weld_state.scan(code, source, grade=grade, defect=defect)
        self.weld_hub.publish("scan", self._stamp(ev))
        return ev

    def do_weld_simulate(self) -> Dict[str, Any]:
        ev = self.weld_state.simulate(self.rng)
        self.weld_hub.publish("scan", self._stamp(ev))
        return ev

    def do_weld_reset(self) -> Dict[str, Any]:
        snap = self.weld_state.reset()
        self.weld_hub.publish("snapshot", self._stamp(snap))
        return snap

    # The room's actions return the event AS PUBLISHED, server_now included,
    # because the room's contract makes the POST reply that same event plus
    # "ok": a page that applies its own simulate reply and the copy that
    # arrives on the stream sees one message, not two that differ.

    def do_room_scan(self, code: str, source: str = "amr",
                     grade: Optional[str] = None, defect: Any = None) -> Dict[str, Any]:
        ev = self._stamp(self.room_state.scan(code, source, grade=grade, defect=defect))
        self.room_hub.publish("scan", ev)
        return ev

    def do_room_simulate(self) -> Dict[str, Any]:
        ev = self._stamp(self.room_state.simulate(self.rng))
        self.room_hub.publish("scan", ev)
        return ev

    def do_room_goal(self, x: Any, z: Any) -> Tuple[int, Dict[str, Any]]:
        """Send the AMR to a spot on the room's floor: the robot's own `goto`,
        in the robot's frame. Returns (http status, reply), and the reply is
        the ROBOT's ack with the goal it accepted turned back into the room,
        so a goal its planner nudged clear of a wall is drawn where it really
        is. Every refusal says why, here or from the robot (CONTROL_API.md:
        goto MUST be able to say no)."""
        if not self.can_drive:
            return 403, {"ok": False, "reason": "this twin server is view-only (--view-only)"}
        try:
            gx, gz = float(x), float(z)
        except (TypeError, ValueError):
            return 400, {"ok": False, "reason": "need numeric 'x' and 'z'"}
        floor = self.room_layout.raw.get("floor") or {}
        if not (math.isfinite(gx) and math.isfinite(gz)
                and 0.0 <= gx <= float(floor.get("w", 0)) and 0.0 <= gz <= float(floor.get("d", 0))):
            return 400, {"ok": False, "reason": "that spot is not on the room's floor"}
        last, origin = self.room_pose_last, self._origin_last
        if last is None or origin is None:
            return 409, {"ok": False, "reason": "the AMR's position is not live in this room"}
        if not last.get("ok") or time.time() - last["at"] > GOAL_POSE_MAX_AGE_S:
            return 409, {"ok": False, "reason": "the AMR's position is lost"
                         + (f": {last['why']}" if last.get("why") else "")}
        dock = self.room_layout.raw.get("dock")
        ox, oy = room_to_odom(gx, gz, origin, dock)
        code, ack = self._console_cmd({"cmd": "goto", "x": round(ox, 4), "y": round(oy, 4)})
        if ack.get("ok") and "x" in ack and "y" in ack:
            try:
                ax, az = odom_to_room(float(ack["x"]), float(ack["y"]), origin, dock)
                ack["room"] = {"x": round(ax, 3), "z": round(az, 3)}
            except (TypeError, ValueError):
                pass
        return code, ack

    def do_room_stop(self) -> Tuple[int, Dict[str, Any]]:
        """The robot's `cancel`: stop driving to the goal. Needs no pose; a stop
        must work whatever the twin thinks of the AMR's position."""
        if not self.can_drive:
            return 403, {"ok": False, "reason": "this twin server is view-only (--view-only)"}
        return self._console_cmd({"cmd": "cancel"})

    def _console_cmd(self, cmd: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """One command to the console, waiting for the control loop's ack
        (webserver POST /api/cmd?wait=1). Only TWIN_COMMANDS ever get here."""
        import urllib.error
        import urllib.request
        if cmd.get("cmd") not in TWIN_COMMANDS:
            return 400, {"ok": False, "reason": f"the twins cannot send {cmd.get('cmd')!r}"}
        if not self.console:
            return 503, {"ok": False, "reason": "no AMR console configured"}
        url = self.console + "/api/cmd?wait=1" + (
            "&token=" + quote(self.console_token) if self.console_token else "")
        req = urllib.request.Request(url, data=json.dumps(cmd).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as r:
                body = json.loads(r.read().decode("utf-8") or "{}")
                if r.status == 202:
                    # A console older than ?wait=1 queues the command and says
                    # nothing more. It WAS sent; whether the robot took it is
                    # unknown, and the reply must not claim either way.
                    return 200, {"ok": True, "queued": True, "cmd": cmd.get("cmd"),
                                 "reason": "sent, but this AMR console does not report "
                                           "whether the AMR accepted it"}
                return 200, body
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read().decode("utf-8") or "{}")
            except ValueError:
                body = {}
            reason = body.get("reason") or f"the AMR console answered {e.code}"
            if e.code == 403:
                reason = "the AMR console wants a token (start this server with --console-token)"
            return (502 if e.code >= 500 else 409), {"ok": False, "reason": reason}
        except Exception as e:                  # noqa: BLE001
            return 503, {"ok": False, "reason": f"the AMR console is not answering ({type(e).__name__})"}

    def do_room_reset(self) -> Dict[str, Any]:
        snap = self.room_state.reset()
        self.room_hub.publish("snapshot", self._stamp(snap))
        return snap

    def route(self, code: str) -> Optional[str]:
        """Which twin a code belongs to, by catalogue, or None for none of
        them. The order cannot matter: a code in two catalogues refuses to
        start (CatalogueClash)."""
        c = str(code).strip()[:MAX_CODE_LEN]
        if c in self.layout.by_code:
            return "warehouse"
        if c in self.weld_layout.by_code:
            return "weld"
        if c in self.room_layout.by_code:
            return "room"
        return None

    def do_routed_scan(self, code: str, source: str = "amr",
                       twin: Optional[str] = None, grade: Optional[str] = None,
                       defect: Any = None) -> Dict[str, Any]:
        """What POST /api/scan does, and the reply it sends.

        A code in no catalogue is recorded as unknown in EVERY twin. The
        robot cannot say which site it is in, so a manager watching any page
        must see that something was read and not understood; dropping it
        from one of them is CLAUDE.md 26.1's silence that looks like working.
        """
        where = twin or self.route(code)
        if where == "warehouse":
            ev = self.do_scan(code, source)
            return {"ok": ev["result"] != UNKNOWN, **ev, "twin": "warehouse"}
        if where == "weld":
            ev = self.do_weld_scan(code, source, grade, defect)
            return {"ok": ev["result"] != UNKNOWN, **ev}
        if where == "room":
            ev = self.do_room_scan(code, source, grade, defect)
            return {"ok": ev["result"] != UNKNOWN, **ev}
        ev = self.do_scan(code, source)
        self.do_weld_scan(code, source)
        self.do_room_scan(code, source)
        return {"ok": False, "result": UNKNOWN, "code": ev["code"],
                "twins": list(TWINS)}

    def do_heartbeat(self, info: Dict[str, Any]) -> None:
        ev = self.amr.heartbeat(info)
        if ev is not None:
            self._publish_amr(ev)

    def _publish_amr(self, ev: Dict[str, Any]) -> None:
        stamped = self._stamp(ev)
        for hub in (self.hub, self.weld_hub, self.room_hub):
            hub.publish("amr", stamped)

    @staticmethod
    def _stamp(d: Dict[str, Any]) -> Dict[str, Any]:
        return dict(d, server_now=time.time())

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> "TwinServer":
        server = self

        class Handler(_Handler):
            twin = server

        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        for target, name in ((self.httpd.serve_forever, "twin-http"),
                             (self._ticker, "twin-tick"),
                             (self._watch_console, "twin-console")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def _ticker(self) -> None:
        while not self.stopping.wait(1.0):
            ev = self.amr.tick()
            if ev is not None:
                self._publish_amr(ev)

    def _watch_console(self) -> None:
        """Follow the robot console: how the AMR is, for the doors page, and
        where it is, for the room twin.

        Server side, so the browser needs no cross-origin permission, and on
        its own thread, so a robot that is off costs a refused connection every
        CONSOLE_POLL_S and nothing else.

        STREAM FIRST. The console's state stream delivers every snapshot (10 Hz)
        on one connection. Polling /api/state that fast would cost the robot a
        connection and a printed line per request: the console prints every
        HTTP request in the operator's terminal, so even this server's old 1 Hz
        probe put a line a second there. When the stream cannot be had (a
        console locked with --token, an older console, a test's HTTP-only
        stand-in, or none) the one-shot probe says which, once per
        CONSOLE_POLL_S, as before. A console started with --token answers 403:
        that is still a console that is UP, and the page says so."""
        while not self.stopping.is_set():
            self._streamed = False
            why = (stream_console(self.console, self._on_console_state, self.stopping,
                                  token=self.console_token)
                   if self.console else "down")
            if self._streamed:
                self._pose_lost(f"lost the AMR console's stream ({why})")
            if self.stopping.is_set():
                break
            status, snap = _probe(self.console, token=self.console_token)
            self.console_status = dict(status, stream=why)
            if snap is not None:
                self._feed_pose(snap)
            else:
                self._pose_lost("no state from the AMR console"
                                + (" (it wants a token)" if status.get("locked") else ""))
            self.stopping.wait(CONSOLE_POLL_S)

    def _on_console_state(self, snap: Dict[str, Any]) -> None:
        self._streamed = True
        self.console_status = dict(console_summary(snap), stream="live")
        self._feed_pose(snap)

    def _feed_pose(self, snap: Dict[str, Any]) -> None:
        """One console snapshot in, at most one `pose` event out on the room's
        stream. A snapshot whose `t` was already seen is not a new pose (the
        stream and the robot both tick at 10 Hz, unsynchronised)."""
        p = room_pose(snap, self.room_layout.raw.get("dock"))
        if p is None:
            self.pose_note = ("unanchored" if isinstance(snap.get("pose"), dict)
                              and snap.get("odom_origin") is None else "")
            return
        t = snap.get("t")
        if t is not None and t == self._pose_t:
            return
        self._pose_t = t
        safety = snap.get("safety") if isinstance(snap.get("safety"), dict) else {}
        why = POSE_DISTRUST.get(str(safety.get("state") or ""), "")
        vel = snap.get("vel") if isinstance(snap.get("vel"), dict) else {}
        try:
            v = round(float(vel.get("v") or 0.0), 3)
        except (TypeError, ValueError):
            v = 0.0
        dock = self.room_layout.raw.get("dock")
        origin = snap.get("odom_origin")
        ev = dict(p, ok=not why, why=why, mode=str(snap.get("mode") or ""), v=v,
                  phase=str(snap.get("phase") or ""), note=str(snap.get("note") or ""),
                  goal=room_goal(snap.get("goal"), origin, dock),
                  route=room_route(snap.get("path"), origin, dock),
                  can_drive=self.can_drive)
        self._origin_last = dict(origin)
        self.pose_note = ""
        self.room_pose_last = dict(ev, at=time.time())
        self.room_hub.publish("pose", self._stamp(ev))

    def _pose_lost(self, why: str) -> None:
        """Say ONCE that the room's AMR stopped being tracked, rather than let
        a page show a frozen AMR as if it were still live (CLAUDE.md 26.1). A
        page that misses this still goes stale on its own clock."""
        last = self.room_pose_last
        if last is None or not last.get("ok"):
            return
        ev = {k: v for k, v in last.items() if k != "at"}
        ev.update(ok=False, why=why)
        self.room_pose_last = dict(ev, at=time.time())
        self.room_hub.publish("pose", self._stamp(ev))

    def links(self) -> Dict[str, Any]:
        """What /api/links serves."""
        port = None
        try:
            port = urlparse(self.console).port if self.console else None
        except ValueError:
            port = None
        pose = self.room_pose_last
        if pose is not None:
            pose = dict(pose, age_s=round(time.time() - pose["at"], 1))
        return {"console_port": port or 8080, "twin_port": self.port,
                "console": dict(self.console_status), "twins": list(TWINS),
                "fan": fan_geometry(), "room_pose": pose,
                "room_pose_note": self.pose_note, "can_drive": self.can_drive}

    def stop(self) -> None:
        self.stopping.set()
        for hub in (self.hub, self.weld_hub, self.room_hub):
            hub.publish("_drop", {})
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()

    def urls(self) -> List[Tuple[str, str]]:
        # webserver.TankServer's enumeration needs only `host` and `port`, and
        # it is the tested one (tests/test_web_console.test_addresses), so it
        # is borrowed rather than copied. A second copy would drift.
        import webserver
        probe = webserver.TankServer.__new__(webserver.TankServer)
        probe.host, probe.port = self.host, self.port
        return probe.urls()


def probe_console(base: str, timeout: float = 1.0) -> Dict[str, Any]:
    """One look at the AMR console's /api/state, summarised for the doors.

    Returns {"up": False} when nothing answers. The numbers are the robot's
    own; nothing is estimated here."""
    return _probe(base, timeout)[0]


def _probe(base: str, timeout: float = 1.0,
           token: str = "") -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """probe_console's answer AND the snapshot it came from (None when there
    was none), so a console that only speaks HTTP still moves the room's AMR,
    once a probe."""
    import urllib.error
    import urllib.request
    out: Dict[str, Any] = {"up": False, "checked": True, "t": time.time()}
    if not base:
        return out, None
    try:
        url = base + "/api/state" + ("?token=" + quote(token) if token else "")
        with urllib.request.urlopen(url, timeout=timeout) as r:
            snap = json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        out.update(up=e.code in (401, 403), locked=e.code in (401, 403))
        return out, None
    except Exception:                           # noqa: BLE001
        return out, None
    if not isinstance(snap, dict):
        return out, None
    return console_summary(snap), snap


def console_summary(snap: Dict[str, Any]) -> Dict[str, Any]:
    """A console snapshot as the doors page reads it: up, mode, phase, safety,
    battery and the ray fan. The same summary whether it came by the state
    stream or by a one-shot probe."""
    safety = snap.get("safety") or {}
    mv = snap.get("battery_mv")
    return {"up": True, "checked": True, "t": time.time(),
            "mode": str(snap.get("mode") or ""), "phase": str(snap.get("phase") or ""),
            "safety": str(safety.get("state") or "") if isinstance(safety, dict) else "",
            "battery_v": round(mv / 1000.0, 2) if isinstance(mv, (int, float)) and mv > 0 else None,
            "lidar": snap.get("lidar"),
            "radar": _radar(snap)}


def room_pose(snap: Dict[str, Any], dock: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Where the AMR is in the ROOM twin, from one console snapshot. None when
    it cannot be said: no pose, no anchor, no dock, or anything malformed.

    THE ANCHOR. FAST-LIO's frame starts where the AMR was when FAST-LIO
    started, and `odom_origin` is the chassis pose the console publishes for
    that instant (control_node_v3.odom_origin: not zero, the LiDAR is 5.75 cm
    ahead of the chassis and turned -5.33 deg). The room's `dock` is where the
    AMR physically starts, measured by tape. So the pose RELATIVE TO THE
    ORIGIN, turned by the dock's heading, is the pose relative to the dock:

        phi = dock heading - origin yaw
        (X east, Y north) = R(phi) (pose - origin)
        room x = dock x + X,   room z = dock z - Y   (z grows away from north)
        room yaw = dock heading + (pose yaw - origin yaw)

    Both frames turn counter-clockwise seen from above (ROS yaw; the twin's
    heading 90 is north), so there is no sign flip in the angle. This is only
    as right as the start was: FAST-LIO must be started with the AMR on the
    dock, facing the dock's heading."""
    if not isinstance(dock, dict):
        return None
    pose, origin = snap.get("pose"), snap.get("odom_origin")
    if not isinstance(pose, dict) or not isinstance(origin, dict):
        return None
    try:
        ox, oy, oyaw = float(pose["x"]), float(pose["y"]), float(pose["yaw"])
        x0, y0, yaw0 = float(origin["x"]), float(origin["y"]), float(origin["yaw"])
        dx, dz = float(dock["x"]), float(dock["z"])
        head = math.radians(float(dock.get("heading_deg") or 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (ox, oy, oyaw, x0, y0, yaw0, dx, dz, head)):
        return None
    rx, rz = odom_to_room(ox, oy, origin, dock)
    yaw = math.atan2(math.sin(head + oyaw - yaw0), math.cos(head + oyaw - yaw0))
    return {"x": round(rx, 4), "z": round(rz, 4), "yaw": round(yaw, 5)}


def _anchor(origin: Dict[str, Any], dock: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
    """(origin x, origin y, phi, dock x, dock z), phi = dock heading - origin yaw."""
    head = math.radians(float(dock.get("heading_deg") or 0.0))
    return (float(origin["x"]), float(origin["y"]), head - float(origin["yaw"]),
            float(dock["x"]), float(dock["z"]))


def odom_to_room(x: float, y: float, origin: Dict[str, Any],
                 dock: Dict[str, Any]) -> Tuple[float, float]:
    """A point in the robot's frame to the room's (x, z). room_pose's maths."""
    x0, y0, phi, dx, dz = _anchor(origin, dock)
    ex, ey = x - x0, y - y0
    east = math.cos(phi) * ex - math.sin(phi) * ey
    north = math.sin(phi) * ex + math.cos(phi) * ey
    return dx + east, dz - north


def room_to_odom(rx: float, rz: float, origin: Dict[str, Any],
                 dock: Dict[str, Any]) -> Tuple[float, float]:
    """The inverse of odom_to_room: a spot on the room's floor in the robot's
    frame, which is what `goto` takes."""
    x0, y0, phi, dx, dz = _anchor(origin, dock)
    east, north = rx - dx, dz - rz
    return (x0 + math.cos(phi) * east + math.sin(phi) * north,
            y0 - math.sin(phi) * east + math.cos(phi) * north)


def room_goal(goal: Any, origin: Any, dock: Any) -> Optional[Dict[str, Any]]:
    """The robot's current goal (a console snapshot's `goal`) in the room, with
    how far it is by the route, or None when there is none."""
    if not isinstance(goal, dict) or not isinstance(origin, dict) or not isinstance(dock, dict):
        return None
    try:
        rx, rz = odom_to_room(float(goal["x"]), float(goal["y"]), origin, dock)
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(rx) and math.isfinite(rz)):
        return None
    geo = goal.get("geodesic_m")
    return {"x": round(rx, 3), "z": round(rz, 3),
            "geodesic_m": round(float(geo), 2) if isinstance(geo, (int, float)) and math.isfinite(geo) else None,
            "reachable": bool(goal.get("reachable", True)),
            "reason": str(goal.get("reason") or "")}


def room_route(path: Any, origin: Any, dock: Any) -> List[List[float]]:
    """The robot's planned route (a snapshot's `path`) in the room, thinned to
    at most ROUTE_MAX_POINTS points, ends kept."""
    if not isinstance(path, list) or len(path) < 2 or not isinstance(origin, dict) \
            or not isinstance(dock, dict):
        return []
    step = max(1, math.ceil((len(path) - 1) / (ROUTE_MAX_POINTS - 1)))
    keep = path[::step]
    if keep[-1] is not path[-1]:
        keep.append(path[-1])
    out = []
    try:
        for p in keep:
            rx, rz = odom_to_room(float(p[0]), float(p[1]), origin, dock)
            out.append([round(rx, 3), round(rz, 3)])
    except (TypeError, ValueError, IndexError):
        return []
    return out


def _ws_read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if data is None or len(data) < n:
        raise ConnectionError("the console closed the stream")
    return data


def _ws_read_frame(f) -> Tuple[bool, int, bytes]:
    b0, b1 = _ws_read_exact(f, 2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", _ws_read_exact(f, 2))[0]
    elif n == 127:
        n = struct.unpack("!Q", _ws_read_exact(f, 8))[0]
    if n > CONSOLE_STREAM_MAX_FRAME:
        raise ValueError(f"a {n} byte frame")
    mask = _ws_read_exact(f, 4) if b1 & 0x80 else None
    data = _ws_read_exact(f, n) if n else b""
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return bool(b0 & 0x80), b0 & 0x0F, data


def _ws_client_frame(payload: bytes, opcode: int) -> bytes:
    """A client frame must be masked (RFC 6455 5.3). Only pong and close are
    ever sent: this client has nothing to say to the robot."""
    mask = os.urandom(4)
    n = len(payload)
    head = bytes([0x80 | opcode])
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 65536:
        head += bytes([0x80 | 126]) + struct.pack("!H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack("!Q", n)
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def stream_console(base: str, on_state, stopping: threading.Event,
                   connect_timeout: float = 1.0, token: str = "") -> str:
    """Follow the console's state stream, calling `on_state(snapshot)` for
    every state frame, until it ends. Returns why it ended:

        down     nothing answered            locked   the console wants a token
        no-ws    it answered, not a stream   closed   the stream was closed
        silent   nothing for CONSOLE_STREAM_SILENT_S
        stopped  `stopping` was set          bad      a frame too large to be ours

    Reads only. The connection asks for `readonly=1`, so the robot refuses any
    command on it anyway, and the only frames this ever sends are a pong and
    a close."""
    try:
        u = urlparse(base)
        host, port = u.hostname or "127.0.0.1", u.port or 80
    except ValueError:
        return "down"
    try:
        sock = socket.create_connection((host, port), timeout=connect_timeout)
    except OSError:
        return "down"
    try:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        path = CONSOLE_STREAM_PATH + ("&token=" + quote(token) if token else "")
        sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                      "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
                     .encode("ascii"))
        f = sock.makefile("rb")
        status = f.readline(1024).decode("latin-1").split()
        headers: Dict[str, str] = {}
        while True:
            line = f.readline(8192)
            if not line or line in (b"\r\n", b"\n"):
                break
            k, _, v = line.decode("latin-1").partition(":")
            headers[k.strip().lower()] = v.strip()
        code = int(status[1]) if len(status) > 1 and status[1].isdigit() else 0
        if code in (401, 403):
            return "locked"
        want = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        if code != 101 or headers.get("sec-websocket-accept") != want:
            return "no-ws"
        sock.settimeout(CONSOLE_STREAM_SILENT_S)
        parts: List[bytes] = []
        part_op = 0
        while not stopping.is_set():
            fin, op, data = _ws_read_frame(f)
            if op == 0x8:
                return "closed"
            if op == 0x9:
                sock.sendall(_ws_client_frame(data, 0xA))
                continue
            if op == 0x0:
                parts.append(data)
            elif op in (0x1, 0x2):
                parts, part_op = [data], op
            else:
                continue
            if not fin:
                continue
            msg_op, payload = part_op, b"".join(parts)
            parts = []
            if msg_op != 0x1:
                continue                    # a map frame from an older console
            try:
                msg = json.loads(payload.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(msg, dict) and msg.get("type") == "state":
                on_state(msg)
        try:
            sock.sendall(_ws_client_frame(struct.pack("!H", 1000), 0x8))
        except OSError:
            pass
        return "stopped"
    except socket.timeout:
        return "silent"
    except ValueError:
        return "bad"
    except (ConnectionError, OSError):
        return "closed"
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _radar(snap: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What the AMR sees right now, for the doors page's AMR door: the ranges
    of its ray fan, which of them are live, and how fast it is moving.

    The console's own numbers, rounded to the millimetre and nothing else. The
    ray DIRECTIONS are not here: they are fixed by sensor_fan and go out once
    in /api/links as `fan`, the same way the console sends them once in its
    caps rather than with every state. Anything malformed gives None, and the
    page then draws the door without a fan rather than a wrong one."""
    try:
        rays = [round(float(r), 3) for r in snap.get("rays") or []]
        valid = snap.get("ray_valid") or []
        vel = snap.get("vel") or {}
        if not rays:
            return None
        return {"rays": rays,
                "valid": [1 if (i < len(valid) and valid[i]) else 0 for i in range(len(rays))],
                "v": round(float(vel.get("v") or 0.0), 3),
                "w": round(float(vel.get("w") or 0.0), 3)}
    except (TypeError, ValueError, AttributeError):
        return None


_FAN: Optional[Dict[str, Any]] = None


def fan_geometry() -> Optional[Dict[str, Any]]:
    """The ray directions the console's rays are cast along, from
    `sensor_fan`, which is the ONE definition of them (CLAUDE.md 13.2). Derived
    here rather than typed into the page, because a viewer with its own copy of
    the angles draws a fan that looks normal and points somewhere the robot
    never looked (CLAUDE.md 13.7 item 4). sensor_fan imports only `math`, so
    this server stays standard library only; a tree without it gives None and
    the door draws no fan."""
    global _FAN
    if _FAN is None:
        try:
            import math
            import sensor_fan as F
            _FAN = {"angles_deg": [round(math.degrees(a), 3) for a in F.all_angles_rad()],
                    "n_fan": int(F.N_FAN), "n_rear": int(F.N_REAR),
                    "rear_sector_deg": round(float(F.REAR_SPAN_DEG) / int(F.N_REAR), 3),
                    "sensor_forward_offset_m": float(F.SENSOR_FORWARD_OFFSET_M),
                    "dead_zone_m": float(F.SENSOR_DEAD_ZONE_M)}
        except Exception:                       # noqa: BLE001
            return None
    return _FAN


class _Handler(BaseHTTPRequestHandler):
    twin: TwinServer
    server_version = "TwinServer/1"
    # A client that promises a body and never sends it would otherwise hold
    # its thread forever. Also bounds a WRITE to a browser that has stopped
    # reading the event stream; that stream is dropped, as Hub intends.
    timeout = 15

    def log_message(self, fmt, *args):         # the console stays readable
        pass

    # -- GET -----------------------------------------------------------------

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        if path == "/api/layout":
            return self._bytes(200, self.twin.layout_json, "application/json")
        if path == "/api/links":
            return self._json(200, TwinServer._stamp(self.twin.links()))
        if path == "/api/state":
            snap = self.twin.state.snapshot()
            snap["viewers"] = len(self.twin.hub)
            return self._json(200, TwinServer._stamp(snap))
        if path == "/api/events":
            return self._events(self.twin.hub, self.twin.state)
        if path == "/api/weld/layout":
            return self._bytes(200, self.twin.weld_layout_json, "application/json")
        if path == "/api/weld/state":
            snap = self.twin.weld_state.snapshot()
            snap["viewers"] = len(self.twin.weld_hub)
            return self._json(200, TwinServer._stamp(snap))
        if path == "/api/weld/events":
            return self._events(self.twin.weld_hub, self.twin.weld_state)
        if path == "/api/room/layout":
            return self._bytes(200, self.twin.room_layout_json, "application/json")
        if path == "/api/room/state":
            snap = self.twin.room_state.snapshot()
            snap["viewers"] = len(self.twin.room_hub)
            return self._json(200, TwinServer._stamp(snap))
        if path == "/api/room/events":
            return self._events(self.twin.room_hub, self.twin.room_state,
                                after=self.twin.room_pose_last)
        if path == "/labels":
            return self._labels(parse_qs(u.query))
        if path in ("", "/", "/index.html"):
            return self._static("home/index.html")
        if path in ("/twin", "/weld", "/room"):
            # Relative asset paths in a twin page need the trailing slash.
            self.send_response(301)
            self.send_header("Location", path + "/" + (("?" + u.query) if u.query else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if path.endswith("/"):
            path += "index.html"
        rel = unquote(path.lstrip("/"))
        if rel.split("/", 1)[0] not in STATIC_ROOTS:
            return self._json(404, {"ok": False, "error": "not found"})
        return self._static(rel)

    def _labels(self, query: Dict[str, list]):
        """Printable QR labels, made on request. OpenCV is imported HERE and
        only here, so the server itself stays standard-library only and still
        runs on a machine without it; that machine just cannot print."""
        try:
            import twin_qr_sheet
        except ImportError as e:
            return self._json(501, {"ok": False, "error": f"labels need OpenCV: {e}"})
        q = {k: (v[0] if v else "") for k, v in query.items()}
        try:
            limit = int(q.get("limit") or 0)
        except ValueError:
            limit = 0
        if q.get("twin") == "weld":
            # `pending` is pending in the OPENING state, as `empty` is for the
            # warehouse: a sheet printed before the demo is the same sheet
            # whatever has been scanned since.
            welds = twin_qr_sheet.pick_welds(
                self.twin.weld_layout, station=q.get("station", ""),
                pending=q.get("pending", "") not in ("", "0"), limit=limit)
            body = twin_qr_sheet.render_weld_html(self.twin.weld_layout, welds)
            return self._bytes(200, body.encode("utf-8"), CONTENT_TYPES[".html"])
        if q.get("twin") == "room":
            # The room's welds are picked by the weld bay's rule: `pending` is
            # pending in the OPENING state, for the same reason.
            welds = twin_qr_sheet.pick_welds(
                self.twin.room_layout, pending=q.get("pending", "") not in ("", "0"),
                limit=limit)
            body = twin_qr_sheet.render_room_html(self.twin.room_layout, welds)
            return self._bytes(200, body.encode("utf-8"), CONTENT_TYPES[".html"])
        slots = twin_qr_sheet.pick(self.twin.layout, rack=q.get("rack", ""),
                                   empty=q.get("empty", "") not in ("", "0"),
                                   limit=limit)
        body = twin_qr_sheet.render_html(self.twin.layout, slots)
        return self._bytes(200, body.encode("utf-8"), CONTENT_TYPES[".html"])

    def _static(self, rel: str):
        root = self.twin.web_dir
        full = os.path.realpath(os.path.join(root, rel))
        if not (full == root or full.startswith(root + os.sep)) or not os.path.isfile(full):
            return self._json(404, {"ok": False, "error": "not found"})
        ext = os.path.splitext(full)[1].lower()
        with open(full, "rb") as f:
            body = f.read()
        return self._bytes(200, body, CONTENT_TYPES.get(ext, "application/octet-stream"))

    def _events(self, hub: Hub, state: Any, after: Optional[Dict[str, Any]] = None):
        # SUBSCRIBE FIRST, then snapshot. Anything that lands in between is
        # queued AND in the snapshot; the page drops it by `rev`.
        q = hub.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self._sse("snapshot", TwinServer._stamp(state.snapshot()))
            # The room's last known AMR pose, so a page opened mid-drive draws
            # the AMR where it is rather than on the dock until the next one.
            if after is not None:
                self._sse("pose", TwinServer._stamp(
                    {k: v for k, v in after.items() if k != "at"}))
            while not self.twin.stopping.is_set():
                try:
                    kind, data = q.get(timeout=PING_S)
                except queue.Empty:
                    kind, data = "ping", {"server_now": time.time()}
                if kind == "_drop":
                    break
                self._sse(kind, data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            hub.unsubscribe(q)
            # The "keep-alive" header above makes BaseHTTPRequestHandler wait
            # for a SECOND request on this socket once the stream ends. A
            # stream has no length, so the socket can never carry one; the
            # wait only ever ended in a ConnectionResetError traceback on
            # the console when the browser went away.
            self.close_connection = True

    def _sse(self, kind: str, data: Dict[str, Any]) -> None:
        payload = f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(payload)
        self.wfile.flush()

    # -- POST ----------------------------------------------------------------

    def do_POST(self):
        u = urlparse(self.path)
        if not self._authorised(parse_qs(u.query)):
            return self._json(401, {"ok": False, "error": "bad or missing token"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self._json(413, {"ok": False, "error": "body too large"})
        raw = self.rfile.read(n) if n > 0 else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except (ValueError, UnicodeDecodeError) as e:
            return self._json(400, {"ok": False, "error": f"bad JSON: {e}"})

        tw = self.twin
        if u.path in ("/api/scan", "/api/weld/scan", "/api/room/scan"):
            code = body.get("code")
            if not isinstance(code, str) or not code.strip():
                return self._json(400, {"ok": False, "error": "need a non-empty 'code'"})
            # Checked before anything is routed, so a bad request changes no
            # twin. A warehouse read has no grade, but a scanner that sends
            # one nobody understands has a bug wherever the code lands.
            try:
                grade, defect = parse_grade(body.get("grade"), body.get("defect"))
            except ValueError as e:
                return self._json(400, {"ok": False, "error": str(e)})
            source = str(body.get("source", "amr"))[:32]
            if u.path == "/api/weld/scan":
                ev = tw.do_weld_scan(code, source, grade, defect)
                return self._json(200, {"ok": ev["result"] != UNKNOWN, **ev})
            if u.path == "/api/room/scan":
                ev = tw.do_room_scan(code, source, grade, defect)
                return self._json(200, {"ok": ev["result"] != UNKNOWN, **ev})
            twin = body.get("twin")
            if twin is not None and twin not in TWINS:
                return self._json(400, {"ok": False,
                                        "error": f"'twin' must be one of {list(TWINS)}"})
            return self._json(200, tw.do_routed_scan(code, source, twin, grade, defect))
        if u.path == "/api/heartbeat":
            tw.do_heartbeat(body)
            return self._json(200, {"ok": True})
        if u.path == "/api/simulate":
            return self._json(200, {"ok": True, **tw.do_simulate()})
        if u.path == "/api/reset":
            snap = tw.do_reset()
            return self._json(200, {"ok": True, "rev": snap["rev"]})
        if u.path == "/api/weld/simulate":
            return self._json(200, {"ok": True, **tw.do_weld_simulate()})
        if u.path == "/api/weld/reset":
            snap = tw.do_weld_reset()
            return self._json(200, {"ok": True, "rev": snap["rev"]})
        if u.path == "/api/room/simulate":
            return self._json(200, {"ok": True, **tw.do_room_simulate()})
        if u.path == "/api/room/reset":
            snap = tw.do_room_reset()
            return self._json(200, {"ok": True, "rev": snap["rev"]})
        if u.path == "/api/room/goal":
            code, ack = tw.do_room_goal(body.get("x"), body.get("z"))
            return self._json(code, ack)
        if u.path == "/api/room/stop":
            code, ack = tw.do_room_stop()
            return self._json(code, ack)
        return self._json(404, {"ok": False, "error": "unknown endpoint"})

    def _authorised(self, query: Dict[str, list]) -> bool:
        tok = self.twin.token
        if not tok:
            return True
        got = self.headers.get("X-Twin-Token") or (query.get("token") or [""])[0]
        return got == tok

    # -- replies -------------------------------------------------------------

    def _json(self, code: int, obj: Any):
        return self._bytes(code, json.dumps(obj).encode("utf-8"), "application/json")

    def _bytes(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="serve the warehouse, weld bay and room weld-inspection "
                    "digital twins and fill them from QR scans")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--layout", default=twin_layout.DEFAULT_LAYOUT,
                    help="the warehouse JSON (default web/twin/demo_warehouse.json)")
    ap.add_argument("--state", default=DEFAULT_STATE,
                    help="where the shelf contents are saved between runs "
                         "(default twin_data/state.json)")
    ap.add_argument("--weld-layout", default=weld_layout.DEFAULT_LAYOUT,
                    help="the weld bay JSON (default web/weld/demo_weld.json)")
    ap.add_argument("--weld-state", default=None,
                    help="where the weld inspections are saved between runs "
                         "(default: beside --state, named weld_<that name>, "
                         "i.e. twin_data/weld_state.json)")
    ap.add_argument("--room-layout", default=room_layout.DEFAULT_LAYOUT,
                    help="the room JSON (default web/room/demo_room.json)")
    ap.add_argument("--room-state", default=None,
                    help="where the room's weld inspections are saved between runs "
                         "(default: beside --state, named room_<that name>, "
                         "i.e. twin_data/room_state.json)")
    ap.add_argument("--reset", action="store_true",
                    help="start ALL THREE twins from their opening state, "
                         "discarding saved scans and inspections")
    ap.add_argument("--console", default=DEFAULT_CONSOLE,
                    help="the AMR console (control_node_v3 or sim_server), as "
                         "this machine reaches it. The doors page shows whether "
                         "it is up; the browser opens it on its own hostname "
                         "at this URL's port. Default http://127.0.0.1:8080")
    ap.add_argument("--token", default="",
                    help="if set, every POST must carry it as the X-Twin-Token "
                         "header or ?token=. Viewing never needs it.")
    ap.add_argument("--view-only", action="store_true",
                    help="the room twin cannot send the AMR anywhere: no goals, "
                         "no stop. For a screen that should watch, not drive.")
    ap.add_argument("--console-token", default="",
                    help="the AMR console's --token, if it was started with one, "
                         "so this server can follow it and send the room twin's "
                         "goals to it")
    a = ap.parse_args()

    layout = twin_layout.load(a.layout)
    weld = weld_layout.load(a.weld_layout)
    room = room_layout.load(a.room_layout)
    tw = TwinServer(layout, a.state, host=a.host, port=a.port, token=a.token,
                    console=a.console, weld=weld,
                    weld_state_path=a.weld_state or "derive",
                    room=room, room_state_path=a.room_state or "derive",
                    can_drive=not a.view_only, console_token=a.console_token)
    if a.reset:
        tw.state.reset()
        tw.weld_state.reset()
        tw.room_state.reset()
    tw.start()
    snap = tw.state.snapshot()["stats"]
    ws = tw.weld_state.snapshot()["stats"]
    rs = tw.room_state.snapshot()["stats"]
    print("\n  MEGATRON DOORS and DIGITAL TWINS (three twins)")
    print(f"    warehouse  /twin/   {layout.raw.get('name', '')}: {len(layout.racks)} racks, "
          f"{snap['slots']} slots, {snap['filled']} on shelves, "
          f"{snap['verified']} verified by the AMR")
    print(f"    weld bay   /weld/   {weld.raw.get('name', '')}: {len(weld.stations)} "
          f"workpieces, {ws['welds']} welds, {ws['inspected']} inspected, "
          f"{ws['failed']} with a defect")
    print(f"    room       /room/   {room.raw.get('name', '')}: {len(room.zones)} "
          f"zones, {rs['welds']} coupon welds, {rs['inspected']} inspected, "
          f"{rs['failed']} with a defect")
    print("    driving    " + ("OFF (--view-only): the room twin only watches the AMR"
                                if a.view_only else
                                "the room twin can send the AMR to a spot and stop it "
                                "(--view-only turns that off)"))
    print("    saved to   " + "  and  ".join(
        s.path or "(memory only)" for s in (tw.state, tw.weld_state, tw.room_state)) + "\n")
    for url, label in tw.urls():
        print(f"    {url:32s} {label}")
    print(f"\n  scans come in on POST /api/scan. From the robot:"
          f"\n    ./run_tank.sh --camera local --twin http://localhost:{tw.port}"
          f"\n  or with no robot at all:"
          f"\n    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake"
          f"\n    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake --twin weld"
          f"\n    /mnt/ssd/tank_venv/bin/python twin_scan.py --source fake --twin room\n")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        tw.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
