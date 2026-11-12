"""weld_review.py - every picture a lap takes, checked by the defect model, beside
the controls that start and stop the lap. One page.

    /mnt/ssd/Megatron/gpu_python.sh /mnt/ssd/Megatron-weld/weld_review.py
                                                     # http://<jetson>:8094/

Pranav, 2026-10-13: "i want to first see how the images were processed. were
the defects correctly shown? make a quick UI that imports the images taken and
run against the model. show me the defects there and in the same UI add the
start and stop for capturing around the weld." Then: "every image taken should
be shown there right after capturing and the model should detect to see if it
found anything."

THE PICTURES. The newest lap in /mnt/ssd/weld_captures (and any lap picked on
the page) is watched every POLL_S. Each frame appears as soon as the lap writes
its line in frames.jsonl, developed from its RAW mosaic with weld_develop's own
develop() (the lap's layout from meta.json, grey world): what `weld_develop.py`
makes, and what the model is handed, as an array. There is no JPEG between the
sensor and the model; the JPEGs are only for the page. A stop shot again
overwrites its file names (weld_orbit_run.Capturer), so a frame is keyed by its
file AND its shot time, and the newest line for a file is the one shown.

THE MODEL is `weld_defects_yoloe/` on MAIN, with its own detect(), draw() and
settings.json, so a box here is a box `detect_defects.py` would draw. It runs
on the CPU (the Orin's GPU cannot hold it, WELD_INSPECTION.md 8.24), the
sharpest frame of each stop first and the other burst frames after. Results
are kept in the lap's own `review/` folder, so a lap is looked at once.

IT RUNS BESIDE A LAP, SO IT RUNS BELOW IT. The lap's image lock and camera are
on the CPU too, and 8.26 recorded a starved camera thread stopping the
Blackfly for good. This is a separate process (no shared interpreter lock with
the lap) at `nice` NICE with MODEL_THREADS threads, so the lap's processes get
the CPU first and the model takes what is left.

CAPTURE. This page does not run a lap; run_weld.sh does, and the page drives
its controls: the lap's live picture and the weld click (weld_orbit_run's page
on :8092), Start (its /go), and STOP, which is the AMR base's estop on :8080,
the same latched stop as the STOP page there. The lap aborts on it ("the node
left MANUAL"), and run_weld.sh waits for Clear stop before the next lap.
"""

from __future__ import annotations

import argparse
import copy
import glob
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weld_develop as WD  # noqa: E402

PORT = 8094                 # 8080 AMR base, 8090 twins, 8092 the lap's page,
                            # 8093 the live model view
CAPTURES = "/mnt/ssd/weld_captures"
LAP_PAGE = "http://127.0.0.1:8092"
BASE = "http://127.0.0.1:8080"
DETECTOR_DIR = ("/mnt/ssd/Megatron/weld_defects_yoloe/"
                "weld_defects_yoloe_2026-10-06")
MODES = ("whole", "tiles")
LAP_NAME = re.compile(r"^orbit_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
FRAME_FILE = re.compile(r"^images/(s\d{2}_\d+)\.pgm$")
UID = re.compile(r"^s\d{2}_\d+_\d+$")
VIEW_W = 1224               # the picture on the page: half the sensor width
THUMB_W = 360
MIN_BOX_PX = 8              # a box drawn at least this big on a scaled
                            # picture: a 12 px spatter ball is 2 px at THUMB_W
NICE = 10
MODEL_THREADS = 3
POLL_S = 0.5
HTTP_TIMEOUT_S = 1.0


# -- files -------------------------------------------------------------------

def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_rows(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass            # a line still being written
    except OSError:
        pass
    return rows


def save_jpg(path, img, quality):
    """Written beside, then renamed, so the page never reads half a file."""
    part = f"{path}.{threading.get_ident()}.part.jpg"   # two writers, two names
    if not cv2.imwrite(part, img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]):
        raise OSError(f"could not write {part}")
    os.replace(part, path)


def save_json(path, obj):
    part = f"{path}.{threading.get_ident()}.part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(part, path)


def lap_dir(name):
    if not LAP_NAME.match(name or ""):
        raise ValueError("not a lap name")
    d = os.path.join(CAPTURES, name)
    if not os.path.isdir(d):
        raise ValueError("no such lap")
    return d


def list_laps():
    """Laps with at least one picture, newest first."""
    out = []
    for d in sorted(glob.glob(os.path.join(CAPTURES, "orbit_*")), reverse=True):
        name = os.path.basename(d)
        if not LAP_NAME.match(name):
            continue                    # _sim runs and anything else
        n = len(glob.glob(os.path.join(d, "images", "*.pgm")))
        if n == 0:
            continue
        meta = read_json(os.path.join(d, "meta.json"))
        out.append({"name": name, "frames": n,
                    "finished": bool(meta and meta.get("finished")),
                    "outcome": (meta or {}).get("outcome")
                    or ("" if meta else "running, or stopped"),
                    "taken": len((meta or {}).get("stations_taken") or []),
                    "total": (meta or {}).get("stations_total")})
    return out


def lap_frames(d):
    """The lap's frames as they are on disk: the NEWEST line of frames.jsonl
    for each file (a retaken stop writes over its files), in capture order,
    with the sharpest of each stop marked."""
    latest = {}
    for r in read_rows(os.path.join(d, "frames.jsonl")):
        m = FRAME_FILE.match(str(r.get("file", "")))
        if m and os.path.exists(os.path.join(d, r["file"])):
            latest[r["file"]] = (m.group(1), r)
    out = []
    for fid, r in latest.values():
        t = float(r.get("t_mono", 0.0))
        out.append({"uid": f"{fid}_{int(round(t * 1e4))}", "id": fid,
                    "file": r["file"], "t": t,
                    "station": int(r.get("station", -1)),
                    "az": float(r.get("azimuth_deg", 0.0)),
                    "burst": int(r.get("burst_index", 0)),
                    "sharp": r.get("sharp_weld"),
                    "progress": r.get("progress_deg"),
                    "coasted": bool(r.get("coasted", False))})
    out.sort(key=lambda f: f["t"])
    best = {}
    for f in out:
        k = f["station"]
        if k not in best or (f["sharp"] or 0.0) > (best[k]["sharp"] or 0.0):
            best[k] = f
    for f in out:
        f["best"] = best.get(f["station"]) is f
    return out


def pic_path(d, uid, kind, size, mode):
    """review/<uid>[_<mode>][_v|_t].jpg"""
    tail = {"full": "", "view": "_v", "thumb": "_t"}[size]
    mid = "" if kind == "plain" else f"_{mode}"
    return os.path.join(d, "review", f"{uid}{mid}{tail}.jpg")


def result_path(d, uid, mode):
    return os.path.join(d, "review", f"{uid}_{mode}.json")


def scaled(img, width, dets=None, colour=None):
    """The picture at `width`, boxes 2 px thick and at least MIN_BOX_PX."""
    h, w = img.shape[:2]
    k = width / w
    out = cv2.resize(img, (width, int(round(h * k))), interpolation=cv2.INTER_AREA)
    half = MIN_BOX_PX / 2
    for d in sorted(dets or [], key=lambda d: d["conf"]):
        x1, y1, x2, y2 = (v * k for v in d["box"])
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        hw, hh = max(0.5 * (x2 - x1), half), max(0.5 * (y2 - y1), half)
        cv2.rectangle(out, (int(cx - hw), int(cy - hh)), (int(cx + hw), int(cy + hh)),
                      colour.get(d["class"], (255, 255, 255)), 2)
    return out


def develop(d, f):
    """The frame as the model sees it, and the page's plain pictures."""
    raw = cv2.imread(os.path.join(d, f["file"]), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        raise ValueError(f"{f['file']} is not a raw mosaic")
    img = WD.develop(raw, "gray", WD.pixel_format(d))
    if not os.path.exists(pic_path(d, f["uid"], "plain", "thumb", None)):
        os.makedirs(os.path.join(d, "review"), exist_ok=True)
        save_jpg(pic_path(d, f["uid"], "plain", "full", None), img, 90)
        save_jpg(pic_path(d, f["uid"], "plain", "view", None), scaled(img, VIEW_W), 88)
        save_jpg(pic_path(d, f["uid"], "plain", "thumb", None), scaled(img, THUMB_W), 85)
    return img


def load_detector(folder):
    """detect_defects.py from its own folder, imported as a module."""
    path = os.path.join(folder, "detect_defects.py")
    spec = importlib.util.spec_from_file_location("detect_defects", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- the model ---------------------------------------------------------------

class Analyser:
    """One look at a time. The best frame of the earliest stop with no
    result goes first, then the oldest waiting frame."""

    def __init__(self, detector_dir, device, mode, threads):
        self.detector_dir, self.device, self.mode = detector_dir, device, mode
        self.threads = threads
        self.D = self.model = self.settings = None
        self.loading = "loading the model"
        self.lock = threading.Lock()
        self.want = {}              # (lap, uid, mode) -> frame, capture order
        self.state = {}             # (lap, uid, mode) -> running | error: ...
        self.stop_done = set()      # (lap, station, mode) with any result
        self.busy = None
        self.looks = 0
        self.last_ms = None

    def load(self):
        try:
            D = load_detector(self.detector_dir)
            import torch
            torch.set_num_threads(self.threads)
            model, settings = D.load_model(self.device,
                                           D.HERE / "model" / "weld_defect_classes.pt")
            self.D, self.model, self.settings = D, model, settings
            self.loading = ""
            print(f"model loaded: {self.device}, {self.threads} threads, "
                  f"thresholds {settings['class_conf']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            self.loading = f"the model did not load: {exc}"
            print(self.loading, flush=True)

    def queue(self, lap, frames, mode, force=False):
        d = lap_dir(lap)
        with self.lock:
            for f in frames:
                key = (lap, f["uid"], mode)
                if self.state.get(key) == "running":
                    continue
                if not force and os.path.exists(result_path(d, f["uid"], mode)):
                    self.stop_done.add((lap, f["station"], mode))
                    continue
                if force:
                    self.state.pop(key, None)
                if key not in self.want and str(self.state.get(key, "")).startswith("error"):
                    continue            # not retried every poll; Re-run does
                self.want[key] = f      # refreshes the best-of-stop flag

    def status(self, lap, uid, mode):
        with self.lock:
            if (lap, uid, mode) in self.want:
                return "queued"
            return self.state.get((lap, uid, mode), "")

    def _next(self):
        with self.lock:
            if not self.want:
                return None
            pick = next((k for k, f in self.want.items()
                         if f["best"] and (k[0], f["station"], k[2]) not in self.stop_done),
                        next(iter(self.want)))
            f = self.want.pop(pick)
            self.state[pick] = "running"
            self.busy = pick
            return pick, f

    def run(self):
        while self.model is None:
            time.sleep(0.5)
        while True:
            nxt = self._next()
            if nxt is None:
                time.sleep(0.2)
                continue
            key, f = nxt
            try:
                self._look(key, f)
                with self.lock:
                    self.state.pop(key, None)
                    self.stop_done.add((key[0], f["station"], key[2]))
            except Exception as exc:  # noqa: BLE001
                msg = f"error: {exc.__class__.__name__}: {str(exc)[:200]}"
                print(f"   {key[0]} {key[1]}: {msg}", flush=True)
                with self.lock:
                    self.state[key] = msg
            with self.lock:
                self.busy = None

    def _look(self, key, f):
        lap, uid, mode = key
        d = lap_dir(lap)
        img = develop(d, f)
        s = copy.deepcopy(self.settings)
        t0 = time.monotonic()
        dets, used = self.D.detect(self.model, img, s, self.device, mode)
        ms = int((time.monotonic() - t0) * 1000)
        counts = {c: sum(x["class"] == c for x in dets) for c in s["classes"]}
        save_jpg(pic_path(d, uid, "boxes", "full", mode), self.D.draw(img, dets), 90)
        save_jpg(pic_path(d, uid, "boxes", "view", mode),
                 scaled(img, VIEW_W, dets, self.D.COLOUR), 88)
        save_jpg(pic_path(d, uid, "boxes", "thumb", mode),
                 scaled(img, THUMB_W, dets, self.D.COLOUR), 85)
        save_json(result_path(d, uid, mode), {
            "photo": f["file"], "width": img.shape[1], "height": img.shape[0],
            "mode": used, "ms": ms, "counts": counts, "device": self.device,
            "thresholds": dict(s["class_conf"]),
            "input": (f"raw {WD.pixel_format(d)} developed by weld_develop "
                      f"(grey world), handed to the model as an array"),
            "station": f["station"], "azimuth_deg": f["az"],
            "burst_index": f["burst"], "sharp_weld": f["sharp"], "t_mono": f["t"],
            "detections": [{**x, "box": [round(v, 1) for v in x["box"]],
                            "area_px": round(x["area_px"])} for x in dets]})
        with self.lock:
            self.looks += 1
            self.last_ms = ms


# -- the lap's controls --------------------------------------------------------

def get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as r:
            return json.loads(r.read().decode() or "null")
    except (OSError, ValueError):
        return None


def post_json(url, body):
    """(http status, reply as a dict). 0 when nothing answered."""
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2.0) as r:
            txt = r.read().decode()
            return r.status, (json.loads(txt) if txt.strip().startswith("{") else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(txt)
        except ValueError:
            return e.code, {"note": txt[:200]}
    except OSError as exc:
        return 0, {"note": f"no answer: {exc}"}


class Capture:
    """The lap's status and the base's, read every POLL_S."""

    def __init__(self):
        self.lock = threading.Lock()
        self.lap = None
        self.base = None

    def run(self):
        while True:
            lap, base = get_json(LAP_PAGE + "/status.json"), get_json(BASE + "/api/state")
            with self.lock:
                self.lap, self.base = lap, base
            time.sleep(POLL_S)

    def snapshot(self):
        with self.lock:
            return {"lap": self.lap, "base": self.base}

    @staticmethod
    def view_jpg():
        try:
            with urllib.request.urlopen(LAP_PAGE + "/view.jpg",
                                        timeout=HTTP_TIMEOUT_S) as r:
                return r.read()
        except OSError:
            return None


class Watcher:
    """Every frame of the newest lap, and of the lap the page has open, is
    developed for the page as soon as it is written and queued for the model."""

    def __init__(self, analyser):
        self.a = analyser
        self.viewing = None

    def run(self):
        while True:
            try:
                laps = list_laps()
                names = [n for n in dict.fromkeys(
                    ([laps[0]["name"]] if laps else []) + [self.viewing]) if n]
                for name in names:
                    d = lap_dir(name)
                    frames = lap_frames(d)
                    for f in frames:
                        if not os.path.exists(pic_path(d, f["uid"], "plain", "thumb", None)):
                            develop(d, f)
                    self.a.queue(name, frames, self.a.mode)
            except Exception as exc:  # noqa: BLE001
                print(f"   watcher: {exc}", flush=True)
            time.sleep(POLL_S)


# -- the page ----------------------------------------------------------------

def lap_report(a, name):
    d = lap_dir(name)
    meta = read_json(os.path.join(d, "meta.json")) or {}
    cam = meta.get("camera") or {}
    frames = []
    for f in lap_frames(d):
        r = read_json(result_path(d, f["uid"], a.mode))
        frames.append({**f, "plain": os.path.exists(pic_path(d, f["uid"], "plain", "thumb", None)),
                       "status": "done" if r else a.status(name, f["uid"], a.mode),
                       "counts": r["counts"] if r else None,
                       "n": len(r["detections"]) if r else None,
                       "ms": r["ms"] if r else None})
    return {"name": name, "mode": a.mode, "frames": frames,
            "meta": {"finished": meta.get("finished"), "outcome": meta.get("outcome"),
                     "taken": meta.get("stations_taken"),
                     "total": meta.get("stations_total"),
                     "exposure_us": cam.get("exposure_us"), "gain_db": cam.get("gain_db"),
                     "pixel_format": cam.get("pixel_format")}}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weld review</title>
<style>
 :root { color-scheme: dark; --bg:#111; --panel:#1a1a1a; --line:#333; --mut:#999;
         --sp:#ff4d4d; --po:#ffe600; --sl:#b98cff; --ok:#3fbf6f; --bad:#ff4d4d; }
 * { box-sizing: border-box; }
 [hidden] { display: none !important; }   /* or .viewer's display: grid wins */
 body { margin:0; background:var(--bg); color:#ddd; font:15px/1.4 system-ui,sans-serif; }
 header { display:flex; flex-wrap:wrap; gap:6px 18px; align-items:center; padding:10px 16px;
          background:var(--panel); border-bottom:1px solid var(--line); position:sticky; top:0; z-index:3; }
 h1 { font-size:18px; margin:0; } h2 { font-size:15px; margin:0 0 8px; color:#fff; }
 .mut { color:var(--mut); font-size:13px; }
 main { display:grid; grid-template-columns: minmax(300px, 400px) 1fr; gap:14px; padding:14px; }
 @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
 section { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; min-width:0; }
 button, select { font:inherit; padding:7px 12px; border-radius:8px; border:1px solid #444;
          background:#262626; color:#eee; cursor:pointer; }
 button:disabled { opacity:.4; cursor:default; }
 #start { background:var(--ok); color:#111; border-color:var(--ok); font-weight:600; }
 #stop { background:var(--bad); color:#fff; border-color:var(--bad); font-weight:700; padding:7px 22px; }
 .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0; }
 #live { width:100%; border-radius:6px; background:#000; cursor:crosshair; display:block; min-height:120px; }
 .msg { padding:8px 10px; border-radius:8px; background:#222; margin:8px 0; }
 .msg.bad { background:#3a1414; color:#ffb3b3; } .msg.ready { background:#14301f; }
 .msg.drive { background:#2b2610; }
 .sp { color:var(--sp); } .po { color:var(--po); } .sl { color:var(--sl); }
 .stops { display:flex; flex-direction:column; gap:10px; }
 .stop { display:grid; grid-template-columns: 64px 1fr; gap:8px; align-items:start; }
 .az { font:600 18px/1.2 ui-monospace,monospace; color:#fff; padding-top:4px; }
 .frames { display:flex; flex-wrap:wrap; gap:8px; }
 .fr { width:180px; border:2px solid transparent; border-radius:8px; background:#222; cursor:pointer; overflow:hidden; }
 .fr.sel { border-color:#4da3ff; } .fr img { width:100%; display:block; aspect-ratio: 2448/2048; background:#000; }
 .fr .cap { padding:4px 6px; font-size:12px; display:flex; justify-content:space-between; gap:6px; }
 .badge { font:600 12px ui-monospace,monospace; }
 .viewer { display:grid; grid-template-columns: 1fr; gap:10px; margin-top:12px; }
 #big { width:100%; border-radius:6px; background:#000; cursor:zoom-in; display:block; }
 .loupes { display:flex; flex-wrap:wrap; gap:10px; }
 .loupe { width:380px; max-width:100%; height:380px; border:1px solid var(--line); border-radius:6px;
          background-color:#000; background-repeat:no-repeat; position:relative; }
 .loupe span { position:absolute; left:6px; top:4px; font-size:12px; background:#000a; padding:1px 5px; border-radius:4px; }
 table { border-collapse:collapse; font-size:13px; width:100%; max-width:520px; }
 td, th { padding:3px 8px; border-bottom:1px solid #2a2a2a; text-align:left; }
 tr.det { cursor:pointer; } tr.det:hover { background:#252525; }
 .totals { font:600 14px ui-monospace,monospace; }
</style></head><body>
<header>
 <h1>Weld review</h1>
 <span id="model" class="mut">model: loading</span>
 <span class="mut">model mode
  <select id="mode"><option value="whole">whole (1600 px, ~7 s)</option>
  <option value="tiles">tiles (full size, ~25 s)</option></select></span>
</header>
<main>
<section>
 <h2>Capture round the weld</h2>
 <img id="live" alt="the lap's live view">
 <div class="mut">Click the middle of the beads to set the weld.</div>
 <div id="cap" class="msg">...</div>
 <div class="row">
  <button id="start" disabled>Start</button>
  <button id="stop" disabled>STOP</button>
  <button id="clear" disabled>Clear stop</button>
 </div>
 <div id="base" class="mut"></div>
 <div id="capnote" class="mut"></div>
</section>
<section>
 <div class="row">
  <h2 style="margin:0">Pictures</h2>
  <select id="lap"></select>
  <label class="mut"><input type="checkbox" id="follow" checked> follow the newest lap</label>
  <button id="rerun">Run the model again</button>
 </div>
 <div id="lapinfo" class="mut"></div>
 <div id="totals" class="totals"></div>
 <div id="stops" class="stops"></div>
 <div class="viewer" id="viewer" hidden>
  <div class="row"><b id="vtitle"></b>
   <label class="mut"><input type="checkbox" id="boxes" checked> boxes</label>
   <span class="mut">loupe zoom <select id="zoom"><option value="1">1:1</option>
   <option value="2">2:1</option></select></span>
   <span class="mut">click the picture or a row to look closer</span></div>
  <img id="big" alt="">
  <div class="loupes">
   <div class="loupe" id="lplain"><span>as captured</span></div>
   <div class="loupe" id="lbox"><span>with the model's boxes</span></div>
  </div>
  <div id="vcounts" class="totals"></div>
  <table><thead><tr><th>class</th><th>conf</th><th>w x h px</th><th>where</th></tr></thead>
   <tbody id="dets"></tbody></table>
 </div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
const W = 2448, H = 2048;
let lap = null, follow = true, mode = 'whole', sel = null, frames = [], cap = {};
let loupeAt = [0.5, 0.5];

async function jget(u) { try { const r = await fetch(u, {cache: 'no-store'}); return r.ok ? r.json() : null; } catch (e) { return null; } }
async function jpost(u, b) {
  try { const r = await fetch(u, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b || {})});
        let j = {}; try { j = await r.json(); } catch (e) {} return [r.status, j]; }
  catch (e) { return [0, {note: String(e)}]; }
}
function pic(uid, kind, size) { return `/pic?lap=${lap}&uid=${uid}&kind=${kind}&size=${size}&mode=${mode}`; }
function cnt(c) { return c ? `<span class="sp">S ${c.spatter ?? 0}</span> <span class="po">P ${c.porosity ?? 0}</span> <span class="sl">Sl ${c.slag ?? 0}</span>` : ''; }

// ---- capture ----
function capText(s) {
  if (!s.lap) return ['bad', 'The capture program is not running. On the Jetson: cd /mnt/ssd/Megatron-weld && ./run_weld.sh --marker-frame --gain-db 15'];
  const L = s.lap, v = L.vision || {}, of = `${L.taken ?? 0} of ${L.n_stations ?? '?'}`;
  if (L.phase === 'acquire' || L.phase === 'starting')
    return v.operator_locked ? ['ready', 'Weld set. Press Start when the floor round it is clear (the circle is about 1.6 m across).']
                             : ['', 'Click the middle of the beads in the picture, then press Start.'];
  if (L.phase === 'enter') return ['drive', 'Driving onto the circle.'];
  if (L.phase === 'orbit') return ['drive', `Driving round: ${of} stops taken.`];
  if (L.phase === 'pause') return ['drive', `Stopped, taking pictures: ${of} stops taken.`];
  if (L.phase === 'done') return ['ready', 'Lap done.'];
  if (L.phase === 'abort') return ['bad', 'Lap stopped' + (L.message ? ': ' + L.message : '.')];
  return ['', L.phase || ''];
}
async function pollCap() {
  const s = await jget('/cap/status'); if (!s) return; cap = s;
  const [cls, txt] = capText(s); $('cap').className = 'msg ' + cls; $('cap').textContent = txt;
  const b = s.base, est = b && (b.mode === 'ESTOP' || (b.safety || {}).state === 'estop');
  $('base').innerHTML = !b ? '<span class="sp">The AMR base is not answering on :8080.</span>'
    : est ? `<b class="sp">STOPPED (latched)${b.estop_reason ? ': ' + b.estop_reason : ''}.</b> Press Clear stop before the next lap.`
    : `AMR base: ${b.mode}, safety ${(b.safety || {}).state}, battery ${b.battery_v ?? '?'} V`;
  const L = s.lap;
  // Pressable whenever a lap is up and waiting: the lap says why when it
  // refuses (no weld clicked yet, the base not ready), which a greyed-out
  // button never did (2026-10-13: "the button was not highlighted to start").
  $('start').disabled = !(L && (L.phase === 'acquire' || L.phase === 'starting'));
  $('stop').disabled = !b; $('clear').disabled = !est;
}
let liveBusy = false;
function liveNext() {
  if (liveBusy) return; liveBusy = true;
  const img = new Image();
  img.onload = () => { $('live').src = img.src; liveBusy = false; setTimeout(liveNext, 250); };
  img.onerror = () => { liveBusy = false; setTimeout(liveNext, 2000); };
  img.src = '/cap/view.jpg?t=' + Date.now();
}
$('live').onclick = e => {
  const r = $('live').getBoundingClientRect();
  jpost('/cap/click', {x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height});
};
$('start').onclick = async () => { const [c, j] = await jpost('/cap/start'); $('capnote').textContent = c === 200 ? 'Started.' : 'Not started: ' + (j.note || c); };
async function stop() { const [c, j] = await jpost('/cap/stop'); $('capnote').textContent = c === 200 ? 'STOP sent: the wheels are stopped and latched.' : 'STOP did not reach the base: ' + (j.note || c) + '. Use the STOP page on :8080 or cut power.'; }
$('stop').onclick = stop;
$('clear').onclick = async () => { const [c, j] = await jpost('/cap/clear'); $('capnote').textContent = c === 200 ? 'Stop cleared; the next lap comes up on its own.' : 'Not cleared: ' + (j.note || c); };
// NO keyboard STOP. Space was STOP here and latched the base four times on
// 2026-10-13 with nothing moving: Space is how a long page is scrolled. The
// STOP button and the :8080 STOP page are the stops.
document.addEventListener('keydown', e => {
  if (e.code === 'Space' && document.activeElement && document.activeElement.tagName === 'BUTTON') e.preventDefault();
});

// ---- pictures ----
async function pollLaps() {
  const j = await jget('/api/laps'); if (!j) return;
  $('model').textContent = j.model; mode = j.mode; $('mode').value = mode;
  const s = $('lap'), cur = s.value;
  s.innerHTML = j.laps.map(l => `<option value="${l.name}">${l.name.replace('orbit_', '')} - ${l.frames} pictures${l.finished ? '' : ' (' + l.outcome + ')'}</option>`).join('');
  if (follow && j.laps.length) lap = j.laps[0].name;
  else if (!lap && j.laps.length) lap = j.laps[0].name;
  s.value = lap || cur;
}
$('lap').onchange = () => { lap = $('lap').value; follow = false; $('follow').checked = false; sel = null; $('viewer').hidden = true; $('stops').innerHTML = ''; pollLap(); };
$('follow').onchange = () => { follow = $('follow').checked; pollLaps(); };
$('mode').onchange = async () => { await jpost('/api/mode', {mode: $('mode').value}); mode = $('mode').value; $('stops').innerHTML = ''; pollLap(); };
$('rerun').onclick = () => lap && jpost('/api/analyse', {lap, force: true});

async function pollLap() {
  if (!lap) return;
  const j = await jget('/api/lap?name=' + lap); if (!j || j.name !== lap) return;
  frames = j.frames; const m = j.meta;
  $('lapinfo').textContent = `${lap}: ` + (m.finished ? `${m.outcome}, ${(m.taken || []).length} of ${m.total} stops` : 'running, or stopped before it finished')
    + (m.exposure_us ? `, ${Math.round(m.exposure_us / 100) / 10} ms at ${Math.round(m.gain_db)} dB` : '') + `. Model: ${j.mode} mode.`;
  const byStop = {};
  for (const f of frames) (byStop[f.station] = byStop[f.station] || []).push(f);
  const stops = Object.keys(byStop).map(Number).sort((a, b) => byStop[a][0].az - byStop[b][0].az);
  const tot = {spatter: 0, porosity: 0, slag: 0}; let nb = 0;
  for (const k of stops) { const b = byStop[k].find(f => f.best && f.counts); if (b) { nb++; for (const c in tot) tot[c] += b.counts[c] || 0; } }
  $('totals').innerHTML = nb ? `Best picture of each stop (${nb} of ${stops.length} checked): ${cnt(tot)}` : '';
  const box = $('stops');
  for (const k of stops) {
    let row = document.getElementById('stop' + k);
    if (!row) {
      row = document.createElement('div'); row.className = 'stop'; row.id = 'stop' + k;
      row.innerHTML = `<div class="az">${Math.round(byStop[k][0].az)}&deg;</div><div class="frames"></div>`;
      box.appendChild(row);
    }
    const fx = row.querySelector('.frames');
    for (const f of byStop[k].sort((a, b) => a.burst - b.burst)) {
      let el = document.getElementById('f' + f.uid);
      if (!el) {
        el = document.createElement('div'); el.className = 'fr'; el.id = 'f' + f.uid;
        el.innerHTML = '<img alt=""><div class="cap"><span class="nm"></span><span class="badge"></span></div>';
        el.onclick = () => select(f.uid); fx.appendChild(el);
      }
      const want = f.status === 'done' ? pic(f.uid, 'boxes', 'thumb') + '&v=' + f.ms : (f.plain ? pic(f.uid, 'plain', 'thumb') : '');
      const im = el.querySelector('img'); if (want && im.dataset.src !== want) { im.dataset.src = want; im.src = want; }
      el.querySelector('.nm').textContent = `frame ${f.burst + 1}${f.best ? ' ★' : ''}${f.coasted ? ' coasted' : ''}`;
      el.querySelector('.badge').innerHTML = f.status === 'done' ? cnt(f.counts)
        : `<span class="mut" title="${f.status}">${f.status === 'running' ? 'checking...' : f.status.startsWith('error') ? 'error' : 'waiting'}</span>`;
      el.classList.toggle('sel', f.uid === sel);
    }
  }
  // #<frame> in the address opens that picture: a link to one look
  const h = decodeURIComponent(location.hash.slice(1));
  if (!sel && h && frames.some(x => x.uid === h)) { select(h); return; }
  if (sel) render(false);
}

function select(uid) { sel = uid; history.replaceState(null, '', '#' + uid); loupeAt = [0.5, 0.5]; document.querySelectorAll('.fr').forEach(e => e.classList.toggle('sel', e.id === 'f' + uid)); render(true); }
let shown = '';
async function render(force) {
  const f = frames.find(x => x.uid === sel); if (!f) return;
  $('viewer').hidden = false;
  $('vtitle').textContent = `${Math.round(f.az)} deg, frame ${f.burst + 1}${f.best ? ' (sharpest of this stop)' : ''}`;
  const done = f.status === 'done', withBoxes = done && $('boxes').checked;
  const key = [sel, f.status, f.ms, withBoxes, mode].join('|');
  if (!force && key === shown) return; shown = key;
  $('big').src = withBoxes ? pic(sel, 'boxes', 'view') + '&v=' + f.ms : pic(sel, 'plain', 'view');
  $('lplain').style.backgroundImage = `url(${pic(sel, 'plain', 'full')})`;
  $('lbox').style.backgroundImage = done ? `url(${pic(sel, 'boxes', 'full')}&v=${f.ms})` : 'none';
  moveLoupe();
  $('vcounts').innerHTML = done ? `${cnt(f.counts)} <span class="mut">(${f.n} boxes, ${(f.ms / 1000).toFixed(1)} s)</span>` : '<span class="mut">the model has not checked this picture yet</span>';
  const d = done ? await jget(`/api/dets?lap=${lap}&uid=${sel}&mode=${mode}`) : null;
  $('dets').innerHTML = (d || []).map(x => {
    const cx = (x.box[0] + x.box[2]) / 2, cy = (x.box[1] + x.box[3]) / 2;
    return `<tr class="det" data-x="${cx / W}" data-y="${cy / H}"><td class="${x.class === 'spatter' ? 'sp' : x.class === 'porosity' ? 'po' : 'sl'}">${x.class}</td>`
         + `<td>${x.conf.toFixed(2)}</td><td>${Math.round(x.box[2] - x.box[0])} x ${Math.round(x.box[3] - x.box[1])}</td><td>${Math.round(cx)}, ${Math.round(cy)}</td></tr>`;
  }).join('');
  document.querySelectorAll('tr.det').forEach(tr => tr.onclick = () => { loupeAt = [+tr.dataset.x, +tr.dataset.y]; moveLoupe(); });
}
function moveLoupe() {
  const z = +$('zoom').value;
  for (const id of ['lplain', 'lbox']) {
    const el = $(id), L = el.clientWidth, Lh = el.clientHeight;
    el.style.backgroundSize = `${W * z}px ${H * z}px`;
    el.style.backgroundPosition = `${L / 2 - loupeAt[0] * W * z}px ${Lh / 2 - loupeAt[1] * H * z}px`;
  }
}
$('big').onclick = e => { const r = $('big').getBoundingClientRect(); loupeAt = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; moveLoupe(); };
$('boxes').onchange = () => render(true);
$('zoom').onchange = moveLoupe;

liveNext(); pollCap(); setInterval(pollCap, 700);
pollLaps().then(pollLap); setInterval(pollLaps, 2500); setInterval(pollLap, 1200);
</script></body></html>
"""


def make_handler(a, cap, watcher):
    page = PAGE.encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _send(self, code, ctype, body, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass                    # the browser moved on mid-picture

        def _json(self, obj, code=200):
            self._send(code, "application/json", json.dumps(obj, default=float).encode())

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._send(200, "text/html; charset=utf-8", page)
                if u.path == "/api/laps":
                    with a.lock:
                        busy, nq, looks, ms = a.busy, len(a.want), a.looks, a.last_ms
                    model = (a.loading or f"model on {a.device}: "
                             + (f"checking {busy[1].split('_')[0]}" if busy else "idle")
                             + f", {nq} waiting, {looks} checked"
                             + (f", last {ms / 1000:.1f} s" if ms else ""))
                    return self._json({"laps": list_laps(), "mode": a.mode, "model": model})
                if u.path == "/api/lap":
                    watcher.viewing = q.get("name")
                    return self._json(lap_report(a, q.get("name", "")))
                if u.path == "/api/dets":
                    if q.get("mode") not in MODES or not UID.match(q.get("uid", "")):
                        raise ValueError("bad frame")
                    r = read_json(result_path(lap_dir(q.get("lap", "")), q["uid"], q["mode"]))
                    top = sorted((r or {}).get("detections", []), key=lambda x: -x["conf"])
                    return self._json(top[:200])
                if u.path == "/pic":
                    if (q.get("kind") not in ("plain", "boxes")
                            or q.get("size") not in ("full", "view", "thumb")
                            or q.get("mode") not in MODES or not UID.match(q.get("uid", ""))):
                        raise ValueError("bad picture")
                    p = pic_path(lap_dir(q.get("lap", "")), q["uid"], q["kind"], q["size"], q["mode"])
                    if not os.path.exists(p):
                        return self._send(404, "text/plain", b"not yet")
                    with open(p, "rb") as f:
                        # a plain picture never changes; a boxed one carries
                        # its result's version as v
                        return self._send(200, "image/jpeg", f.read(),
                                          cache="v" in q or q["kind"] == "plain")
                if u.path == "/cap/status":
                    return self._json(cap.snapshot())
                if u.path == "/cap/view.jpg":
                    jpg = cap.view_jpg()
                    if jpg is None:
                        return self._send(503, "text/plain", b"the lap's page is not up")
                    return self._send(200, "image/jpeg", jpg)
                return self._send(404, "text/plain", b"no")
            except ValueError as exc:
                return self._json({"ok": False, "note": str(exc)}, 400)

        def do_POST(self):
            p = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(min(n, 4096)).decode() or "{}") if n > 0 else {}
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError:
                return self._json({"ok": False, "note": "bad json"}, 400)
            try:
                if p == "/api/mode":
                    if body.get("mode") not in MODES:
                        raise ValueError("mode is whole or tiles")
                    a.mode = body["mode"]
                    return self._json({"ok": True})
                if p == "/api/analyse":
                    name = str(body.get("lap", ""))
                    a.queue(name, lap_frames(lap_dir(name)), a.mode, bool(body.get("force")))
                    return self._json({"ok": True})
                if p == "/cap/click":
                    x, y = float(body["x"]), float(body["y"])
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        raise ValueError("outside the picture")
                    code, rep = post_json(LAP_PAGE + "/click", {"x": x, "y": y})
                elif p == "/cap/start":
                    code, rep = post_json(LAP_PAGE + "/go", {})
                elif p == "/cap/stop":
                    code, rep = post_json(BASE + "/api/cmd",
                                          {"cmd": "estop", "why": "review page STOP"})
                elif p == "/cap/clear":
                    code, rep = post_json(BASE + "/api/cmd", {"cmd": "clear_estop"})
                else:
                    return self._send(404, "text/plain", b"no")
                ok = 200 <= code < 300
                return self._json({"ok": ok, **rep}, 200 if ok else (code or 502))
            except (KeyError, TypeError, ValueError) as exc:
                return self._json({"ok": False, "note": f"bad values: {exc}"}, 400)
    return H


def addresses(port):
    out = []
    try:
        import subprocess
        txt = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True,
                             text=True, timeout=2).stdout
        for line in txt.splitlines():
            parts = line.split()
            if "inet" in parts:
                ip = parts[parts.index("inet") + 1].split("/")[0]
                if not ip.startswith(("127.", "172.17.", "172.18.")):
                    out.append(ip)
    except Exception:  # noqa: BLE001
        pass
    out.sort(key=lambda ip: ip.startswith("100."))      # Tailscale last
    return [f"http://{ip}:{port}/" for ip in out] or [f"http://localhost:{port}/"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--device", default="cpu",
                    help="cpu (default); the Orin's GPU ran out of memory on this "
                         "model on 2026-10-09")
    ap.add_argument("--mode", choices=MODES, default="whole")
    ap.add_argument("--threads", type=int, default=MODEL_THREADS)
    ap.add_argument("--nice", type=int, default=NICE,
                    help="CPU priority below the lap's processes (0 = same)")
    ap.add_argument("--detector-dir", default=DETECTOR_DIR)
    args = ap.parse_args()

    if args.nice > 0:
        os.nice(args.nice)
    a = Analyser(args.detector_dir, args.device, args.mode, args.threads)
    cap = Capture()
    watcher = Watcher(a)
    for target, name in ((a.load, "load"), (a.run, "model"), (cap.run, "capture"),
                         (watcher.run, "watcher")):
        threading.Thread(target=target, name=name, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(a, cap, watcher))
    srv.daemon_threads = True
    print(f"weld review: model on {args.device} ({args.mode}), nice {args.nice}; "
          f"open any of:")
    for url in addresses(args.port):
        print(f"   {url}")
    print("Ctrl-C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
