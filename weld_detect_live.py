"""weld_detect_live.py - the weld defect model on the weld camera, live, in a browser.

    /mnt/ssd/Megatron/gpu_python.sh /mnt/ssd/Megatron-weld/weld_detect_live.py
                                                      # http://<jetson>:8093/

Pranav, 2026-10-09: "i have the weld in front of it and the model that is
supposed to detect if its defect or not. i want to see how the model does
here." So: the Blackfly's live picture beside the model's last look at it.

THE MODEL is `weld_defects_yoloe/` on MAIN (YOLOE-11s, spatter / porosity /
slag class vectors from the WeldInsight booth). Its own `detect()` and
`draw()` are called unchanged with its own settings.json, so a box here is a
box `detect_defects.py` would draw on the same frame. It finds DEFECTS: it
has no model of the weld bead itself (its README: the booth's bead model is
not in that folder), so a clean weld reads as zero boxes, and anything that
looks like spatter off the weld is boxed too.

ON THE CPU BY DEFAULT, one look every ~5-7 s (WELD_INSPECTION.md 8.24). On
this Orin the GPU runs out of memory building the full-size masks, even with
nothing else running: measured again 2026-10-09, with the caching allocator
the NVML assert, without it `CUDA error: out of memory`. `--device 0` is
there to try again; a failure is shown on the page and the loop carries on.

THE CAMERA side is `lens_view.Viewer`, unchanged: BGR8 at 8 fps, auto
exposure to 100 ms, auto white balance, ASYNC USB. So the live picture,
click-to-focus box, sharpness and exposure controls behave as in the lens
view. Nothing is saved to the camera. Only one process can open the camera:
stop `lens_view.py`, `focus_assist.py` or `run_weld.sh` first.

WHY THIS VENV: ultralytics and torch are in /mnt/ssd/tank_venv_gpu (8.24),
and that venv does not see system packages, so Ubuntu's python3-gi (Aravis)
is APPENDED to the path: venv packages still win (numpy 2.2.6, cv2 4.14).

"Save this look" writes the exact frame the model saw (lossless PNG) with
the model's drawing and JSON in `detect_defects.py`'s own format, to
/mnt/ssd/weld_captures/live_detect/.
"""

import argparse
import copy
import importlib.util
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import gi  # noqa: F401
except ImportError:
    sys.path.append("/usr/lib/python3/dist-packages")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import lens_view as LV  # noqa: E402

PORT = 8093                 # 8080 console, 8090 twins, 8092 lens view
DETECTOR_DIR = ("/mnt/ssd/Megatron/weld_defects_yoloe/"
                "weld_defects_yoloe_2026-10-06")
SAVE_DIR = "/mnt/ssd/weld_captures/live_detect"
SMALL_W = LV.FULL_W         # width of the scaled pictures, as the lens view
MIN_BOX_SMALL_PX = 8        # a box drawn at least this big on the scaled
                            # picture: a 12 px spatter ball is 5 px there
LIST_MAX = 60               # detections listed on the page, by confidence
LIVE_FPS = 5.0              # the model looks every few seconds; a live
                            # picture needs no more, and fewer frames is less
                            # for a starved camera thread to fall behind on
N_BUFFERS = 12              # 2.4 s of frames at 5 fps before Aravis drops
POP_TIMEOUT_US = 1_000_000
STALL_S = 3.0               # no frame this long (exposure tops out at 0.1 s
                            # under auto) and the stream is restarted


def load_detector(folder):
    """detect_defects.py from its own folder, imported as a module."""
    path = os.path.join(folder, "detect_defects.py")
    spec = importlib.util.spec_from_file_location("detect_defects", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def annotate_small(img, dets, colour, width=SMALL_W):
    """The frame scaled to `width` with every box drawn 2 px thick and at
    least MIN_BOX_SMALL_PX across, so small spatter shows when scaled down.
    The 1:1 view uses the model's own draw() instead."""
    h, w = img.shape[:2]
    k = width / w
    out = cv2.resize(img, (width, int(round(h * k))), interpolation=cv2.INTER_AREA)
    half = MIN_BOX_SMALL_PX / 2
    for d in sorted(dets, key=lambda d: d["conf"]):
        x1, y1, x2, y2 = (v * k for v in d["box"])
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        hw, hh = max(0.5 * (x2 - x1), half), max(0.5 * (y2 - y1), half)
        cv2.rectangle(out, (int(cx - hw), int(cy - hh)), (int(cx + hw), int(cy + hh)),
                      colour.get(d["class"], (255, 255, 255)), 2)
    return out


class LiveViewer(LV.Viewer):
    """The lens view's camera, keeping the newest full frame for the model.

    Its acquisition loop is replaced, its picture-making (`_publish`) is not.
    FOUND 2026-10-09: with the model on 4 of the 6 cores, lens_view's own
    loop, which also encodes both JPEGs between pops, fell from 8 frames a
    second to about 1 and then received NOTHING, the camera still on USB and
    the Aravis stream thread waiting. So here the camera thread only pops,
    copies and returns buffers; the encoding runs on its own thread at its
    own pace; and a stream silent for STALL_S is torn down and restarted.
    """

    def __init__(self):
        super().__init__()
        self.latest = None          # (BGR image, time.time(), frame number)
        self.restarts = 0
        self.fps = 0.0
        self._new = threading.Condition()
        try:
            LV.retry(self.cam.set_frame_rate, LIVE_FPS)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"frame rate {LIVE_FPS}: {exc}")

    def run(self):
        import gc
        threading.Thread(target=self._publisher, name="publish", daemon=True).start()
        Aravis = LV.Aravis
        while self.running:
            stream = self.cam.create_stream(None, None)
            payload = self.cam.get_payload()
            for _ in range(N_BUFFERS):
                stream.push_buffer(Aravis.Buffer.new_allocate(payload))
            self.cam.start_acquisition()
            last = time.monotonic()
            times = []
            try:
                while self.running:
                    buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
                    now = time.monotonic()
                    if buf is None:
                        if now - last > STALL_S:
                            self.restarts += 1
                            print(f"   camera: no frame for {now - last:.1f} s, "
                                  f"restarting the stream ({self.restarts})", flush=True)
                            break
                        continue
                    if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                        self.incomplete += 1
                        stream.push_buffer(buf)
                        continue
                    w, h = buf.get_image_width(), buf.get_image_height()
                    img = LV.upright(np.frombuffer(buf.get_data(), np.uint8)
                                     .reshape(h, w, 3))
                    stream.push_buffer(buf)
                    last = now
                    times = [t for t in times if now - t < 3.0] + [now]
                    self.fps = (len(times) - 1) / max(1e-6, times[-1] - times[0]) \
                        if len(times) > 1 else 0.0
                    self.frames += 1
                    with self._new:
                        self.latest = (img, time.time(), self.frames)
                        self._new.notify_all()
            finally:
                try:
                    self.cam.stop_acquisition()
                except Exception:  # noqa: BLE001
                    pass
                del stream
                gc.collect()
            time.sleep(0.5)

    def _publisher(self):
        done = -1
        while self.running:
            with self._new:
                self._new.wait_for(lambda: self.latest is not None
                                   and self.latest[2] != done, timeout=0.5)
                item = self.latest
            if item is None or item[2] == done:
                continue
            done = item[2]
            try:
                LV.Viewer._publish(self, item[0])
            except Exception as exc:  # noqa: BLE001
                print(f"   picture: {exc}", flush=True)
            with self.lock:
                self.stats.update(fps=round(self.fps, 1), restarts=self.restarts)


class ModelLoop:
    """Takes the newest frame, runs the model, keeps the result. One look at
    a time; frames that arrive meanwhile are skipped, not queued."""

    def __init__(self, viewer, D, model, settings, device, mode):
        self.v, self.D, self.model = viewer, D, model
        self.settings, self.device, self.mode = settings, device, mode
        self.lock = threading.Lock()
        self.paused = False
        self.running = True
        self.busy_since = None
        self.error = ""
        self.seq = 0
        self.looks = 0
        self.res = None             # the last look, see run()
        self._crop_cache = (None, b"")

    def run(self):
        last_n = -1
        while self.running:
            item = self.v.latest
            if self.paused or item is None or item[2] == last_n:
                time.sleep(0.05)
                continue
            img, t_cap, n = item
            last_n = n
            with self.lock:
                s, mode = copy.deepcopy(self.settings), self.mode
            self.busy_since = time.time()
            try:
                t0 = time.monotonic()
                dets, used = self.D.detect(self.model, img, s, self.device, mode)
                ms = int((time.monotonic() - t0) * 1000)
            except Exception as exc:  # noqa: BLE001
                self.error = f"{exc.__class__.__name__}: {str(exc)[:300]}"
                print(f"   model error: {self.error}", flush=True)
                self.busy_since = None
                time.sleep(2.0)
                continue
            self.error = ""
            self.busy_since = None
            counts = {c: sum(d["class"] == c for d in dets) for c in s["classes"]}
            drawn = self.D.draw(img, dets)
            small = annotate_small(img, dets, self.D.COLOUR)
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            res = {"img": img, "drawn": drawn, "jpg": jpg.tobytes() if ok else b"",
                   "dets": dets, "counts": counts, "ms": ms, "mode": used,
                   "t_cap": t_cap, "frame": n, "conf": dict(s["class_conf"]),
                   "size": [img.shape[1], img.shape[0]]}
            with self.lock:
                self.res = res
                self.seq += 1
                self.looks += 1

    def crop_jpg(self):
        """The model's own drawing at 1:1, at the lens view's focus box."""
        with self.lock:
            res, seq = self.res, self.seq
        if res is None:
            return b""
        key = (seq, self.v.focus_frac)
        if self._crop_cache[0] == key:
            return self._crop_cache[1]
        d = res["drawn"]
        h, w = d.shape[:2]
        fx, fy = self.v.focus_frac
        y0, y1, x0, x1 = LV.window(h, w, int(fx * w), int(fy * h), LV.CROP_PX)
        ok, jpg = cv2.imencode(".jpg", d[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        out = jpg.tobytes() if ok else b""
        self._crop_cache = (key, out)
        return out

    def status(self):
        with self.lock:
            res, seq, mode = self.res, self.seq, self.mode
            conf = dict(self.settings["class_conf"])
        now = time.time()
        st = {"device": self.device, "mode": mode, "paused": self.paused,
              "busy_s": round(now - self.busy_since, 1) if self.busy_since else None,
              "error": self.error, "seq": seq, "looks": self.looks, "conf": conf}
        if res is not None:
            st["last"] = {"counts": res["counts"], "ms": res["ms"], "mode": res["mode"],
                          "age_s": round(now - res["t_cap"], 1), "frame": res["frame"],
                          "n": len(res["dets"]), "conf": res["conf"]}
        return st

    def detections(self):
        with self.lock:
            res = self.res
        if res is None:
            return []
        top = sorted(res["dets"], key=lambda d: -d["conf"])[:LIST_MAX]
        return [{"class": d["class"], "conf": d["conf"],
                 "box": [round(v, 1) for v in d["box"]],
                 "w_px": round(d["box"][2] - d["box"][0]),
                 "h_px": round(d["box"][3] - d["box"][1]),
                 "area_px": round(d["area_px"])} for d in top]

    def save(self):
        """The look as detect_defects.py would write it, plus the frame."""
        with self.lock:
            res = self.res
        if res is None:
            raise RuntimeError("the model has not looked yet")
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(res["t_cap"]))
        os.makedirs(SAVE_DIR, exist_ok=True)
        base = os.path.join(SAVE_DIR, f"look_{stamp}_f{res['frame']}")
        cv2.imwrite(base + ".png", res["img"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(base + "_defects.jpg", res["drawn"], [cv2.IMWRITE_JPEG_QUALITY, 90])
        with self.v.lock:
            cam = {k: self.v.stats.get(k) for k in
                   ("exposure_ms", "gain_db", "auto", "sharp", "mean", "focus_px")}
        with open(base + "_defects.json", "w", encoding="utf-8") as f:
            json.dump({"photo": os.path.basename(base) + ".png",
                       "width": res["size"][0], "height": res["size"][1],
                       "mode": res["mode"], "ms": res["ms"], "counts": res["counts"],
                       "device": self.device, "thresholds": res["conf"],
                       "camera": cam,
                       "detections": [{**d, "box": [round(v, 1) for v in d["box"]],
                                       "area_px": round(d["area_px"])}
                                      for d in res["dets"]]}, f, indent=1)
        return base


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weld defects live</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#111; color:#ddd; font:15px/1.4 system-ui,sans-serif; }
 header { display:flex; flex-wrap:wrap; gap:8px 22px; align-items:center;
          padding:10px 16px; background:#1b1b1b; position:sticky; top:0; z-index:2; }
 .big { font:600 28px/1 ui-monospace,monospace; color:#fff; }
 .lab { font-size:12px; color:#999; text-transform:uppercase; letter-spacing:.06em; }
 .sp { color:#ff3b3b; } .po { color:#ffe600; } .sl { color:#b98cff; }
 button { font:inherit; padding:6px 11px; border-radius:8px; border:1px solid #444;
          background:#262626; color:#eee; cursor:pointer; }
 button.on { background:#3fbf6f; color:#111; border-color:#3fbf6f; }
 input[type=number] { width:5em; font:inherit; padding:5px 6px; border-radius:6px;
          border:1px solid #444; background:#1d1d1d; color:#eee; }
 .panel { display:flex; flex-wrap:wrap; gap:10px 26px; padding:10px 16px;
          background:#161616; border-bottom:1px solid #262626; }
 .grp { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
 .grp > .lab { width:100%; }
 main { display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 420px), 1fr));
        gap:12px; padding:12px 16px; }
 figure { margin:0; min-width:0; }
 figcaption { font-size:12px; color:#999; margin-bottom:4px; }
 img { width:100%; height:auto; display:block; background:#000; }
 .click { cursor:crosshair; }
 .px { image-rendering:pixelated; }
 .warn { color:#ffb347; } .ok { color:#3fbf6f; } .bad { color:#ff6b6b; }
 table { border-collapse:collapse; font:13px ui-monospace,monospace; }
 td, th { padding:2px 10px 2px 0; text-align:right; } th { color:#999; font-weight:500; }
 td:first-child, th:first-child { text-align:left; }
 #list { padding:0 16px 24px; overflow-x:auto; }
</style></head><body>
<header>
 <div><div class="lab">spatter</div><div class="big sp" id="c_spatter">-</div></div>
 <div><div class="lab">porosity</div><div class="big po" id="c_porosity">-</div></div>
 <div><div class="lab">slag</div><div class="big sl" id="c_slag">-</div></div>
 <div><div class="lab">model</div><div id="mstate">starting</div></div>
 <div><div class="lab">camera</div><div id="cam">-</div></div>
 <div id="note" class="warn"></div>
</header>
<div class="panel">
 <div class="grp"><div class="lab">model</div>
  <button id="pause">Pause</button>
  <button id="mwhole">Whole frame (fast)</button><button id="mtiles">Full-res tiles (slow)</button>
  <button id="save">Save this look</button>
 </div>
 <div class="grp"><div class="lab">thresholds (lower finds more, and more false boxes)</div>
  <span class="sp">spatter</span> <input id="t_spatter" type="number" step="0.01" min="0.01" max="0.99">
  <span class="po">porosity</span> <input id="t_porosity" type="number" step="0.01" min="0.01" max="0.99">
  <span class="sl">slag</span> <input id="t_slag" type="number" step="0.01" min="0.01" max="0.99">
  <button id="setc">Apply</button><button id="resc">Booth defaults</button>
 </div>
 <div class="grp"><div class="lab">exposure (nothing is saved to the camera)</div>
  <button id="ae">Auto</button>
  <input id="exp" type="number" step="0.1" min="0.02" value="8"> ms
  <input id="gain" type="number" step="0.5" min="0" value="12"> dB
  <button id="setx">Set</button>
 </div>
 <div class="grp" style="width:100%"><div class="lab">last saved</div><span id="saved">none yet</span></div>
</div>
<main>
 <figure><figcaption>LIVE: click to move the box (orange) that both 1:1 views show</figcaption>
  <img id="live" class="click" alt=""></figure>
 <figure><figcaption id="capm">THE MODEL'S LAST LOOK (boxes enlarged to show when scaled)</figcaption>
  <img id="model" class="click" alt=""></figure>
 <figure><figcaption>LIVE AT 1:1</figcaption><img id="lcrop" class="px" alt=""></figure>
 <figure><figcaption>THE MODEL'S DRAWING AT 1:1 (the box above, on the frame it looked at)</figcaption>
  <img id="mcrop" class="px" alt=""></figure>
</main>
<div id="list"></div>
<script>
const $ = id => document.getElementById(id);
const CL = ['spatter', 'porosity', 'slag'];
const post = (u, body) => fetch(u, {method:'POST', headers:{'Content-Type':'application/json'},
  body: JSON.stringify(body || {})}).then(r => r.json());
let note = '';
const say = j => { note = j.note || ''; return j; };
function chain(img, url) {
  const next = () => setTimeout(() => { img.src = url + '?t=' + Date.now(); }, 80);
  img.onload = next; img.onerror = () => setTimeout(next, 500); next();
}
chain($('live'), '/full.jpg'); chain($('lcrop'), '/crop.jpg');
function focusAt(ev, el) {
  const r = el.getBoundingClientRect();
  post('/focus', {x:(ev.clientX - r.left) / r.width, y:(ev.clientY - r.top) / r.height})
    .then(() => { $('mcrop').src = '/det_crop.jpg?t=' + Date.now(); });
}
$('live').onclick = ev => focusAt(ev, $('live'));
$('model').onclick = ev => focusAt(ev, $('model'));
$('pause').onclick = () => post('/pause').then(say);
$('mwhole').onclick = () => post('/mode', {mode:'whole'}).then(say);
$('mtiles').onclick = () => post('/mode', {mode:'tiles'}).then(say);
$('setc').onclick = () => { const b = {}; CL.forEach(c => b[c] = +$('t_' + c).value);
  post('/conf', b).then(say); };
$('resc').onclick = () => post('/conf', {reset:true}).then(j => { say(j); seededC = false; });
$('save').onclick = () => { $('saved').textContent = 'saving...';
  post('/save').then(j => { $('saved').textContent = j.ok ? j.path + '.png (+ _defects.jpg, _defects.json)' : 'NOT saved: ' + j.note;
    $('saved').className = j.ok ? 'ok' : 'bad'; }); };
$('ae').onclick = () => post('/ae').then(say);
$('setx').onclick = () => post('/exposure', {ms:+$('exp').value, db:+$('gain').value}).then(say);
let seq = -1, seededC = false, seededX = false;
function listDets() {
  fetch('/dets.json').then(r => r.json()).then(ds => {
    if (!ds.length) { $('list').innerHTML = '<p>No boxes on the last look.</p>'; return; }
    $('list').innerHTML = '<table><tr><th>class</th><th>conf</th><th>w x h px</th><th>area px</th><th>centre x, y</th></tr>'
      + ds.map(d => '<tr><td class="' + d['class'].slice(0, 2) + '">' + d['class'] + '</td><td>' + d.conf.toFixed(3)
        + '</td><td>' + d.w_px + ' x ' + d.h_px + '</td><td>' + d.area_px + '</td><td>'
        + Math.round((d.box[0] + d.box[2]) / 2) + ', ' + Math.round((d.box[1] + d.box[3]) / 2) + '</td></tr>').join('')
      + '</table>';
  }).catch(() => {});
}
async function poll() {
  try {
    const s = await (await fetch('/stats.json')).json();
    const m = s.model, L = m.last;
    if (L) CL.forEach(c => { $('c_' + c).textContent = L.counts[c]; });
    let ms = m.device === 'cpu' ? 'CPU' : 'GPU ' + m.device;
    ms += ', ' + m.mode + (m.paused ? ', PAUSED' : '');
    if (m.busy_s != null) ms += ', looking (' + m.busy_s.toFixed(0) + ' s)';
    if (L) ms += ' | last look ' + L.age_s.toFixed(0) + ' s ago, took ' + (L.ms / 1000).toFixed(1) + ' s';
    else if (m.busy_s == null) ms += ' | waiting for a frame';
    $('mstate').textContent = ms;
    $('pause').textContent = m.paused ? 'Resume' : 'Pause';
    $('pause').className = m.paused ? 'on' : '';
    $('mwhole').className = m.mode === 'whole' ? 'on' : '';
    $('mtiles').className = m.mode === 'tiles' ? 'on' : '';
    if (!seededC) { CL.forEach(c => { $('t_' + c).value = m.conf[c]; }); seededC = true; }
    if (m.seq !== seq) {
      seq = m.seq;
      $('model').src = '/det_full.jpg?t=' + Date.now();
      $('mcrop').src = '/det_crop.jpg?t=' + Date.now();
      if (L) $('capm').textContent = "THE MODEL'S LAST LOOK, frame " + L.frame + ', ' + L.mode + ', ' + L.n + ' boxes';
      listDets();
    }
    if (isFinite(s.exposure_ms)) {
      $('cam').textContent = s.exposure_ms.toFixed(1) + ' ms, ' + s.gain_db.toFixed(1) + ' dB'
        + (s.auto ? ' (auto)' : ' (held)') + ', brightness ' + s.mean.toFixed(0)
        + ', sharpness at box ' + s.sharp.toFixed(0) + ', live ' + (s.fps ?? 0) + ' fps'
        + (s.restarts ? ', stream restarted ' + s.restarts + 'x' : '');
      $('ae').textContent = s.auto ? 'Auto (on): click to hold' : 'Held: click for auto';
      $('ae').className = s.auto ? '' : 'on';
      if (!seededX) { $('exp').value = s.exposure_ms.toFixed(1); $('gain').value = s.gain_db.toFixed(1); seededX = true; }
    }
    const n = [];
    if (m.error) n.push('model error: ' + m.error);
    if (s.clip_pct > 2) n.push(s.clip_pct + '% clipped: too bright');
    if (s.mean < 40) n.push('dark: more light or exposure');
    if (note) n.push(note);
    $('note').textContent = n.join('  |  ');
    $('note').className = m.error ? 'bad' : 'warn';
  } catch (e) { $('note').textContent = 'no connection to the Jetson'; }
  setTimeout(poll, 400);
}
poll();
</script></body></html>"""


def make_handler(v, ml, booth_conf):
    class H(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            return self._send(code, "application/json", json.dumps(obj).encode())

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._send(200, "text/html; charset=utf-8", PAGE.encode())
            if p in ("/full.jpg", "/crop.jpg"):
                with v.lock:
                    body = v.full_jpg if p == "/full.jpg" else v.crop_jpg
                if body:
                    return self._send(200, "image/jpeg", body)
                return self._send(404, "text/plain", b"not yet")
            if p == "/det_full.jpg":
                with ml.lock:
                    body = ml.res["jpg"] if ml.res else b""
                if body:
                    return self._send(200, "image/jpeg", body)
                return self._send(404, "text/plain", b"not yet")
            if p == "/det_crop.jpg":
                body = ml.crop_jpg()
                if body:
                    return self._send(200, "image/jpeg", body)
                return self._send(404, "text/plain", b"not yet")
            if p == "/stats.json":
                with v.lock:
                    st = dict(v.stats)
                st["model"] = ml.status()
                return self._json(st)
            if p == "/dets.json":
                return self._json(ml.detections())
            return self._send(404, "text/plain", b"no")

        def do_POST(self):
            p = self.path.split("?")[0]
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(min(n, 4096)).decode() or "{}") if n > 0 else {}
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, "text/plain", b"bad json")
            note = ""
            try:
                if p == "/focus":
                    x, y = float(body["x"]), float(body["y"])
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        raise ValueError("outside the picture")
                    v.focus_frac = (x, y)
                    v.peak = 0.0
                elif p == "/pause":
                    ml.paused = not ml.paused
                elif p == "/mode":
                    mode = str(body.get("mode"))
                    if mode not in ("whole", "tiles"):
                        raise ValueError("mode is whole or tiles")
                    with ml.lock:
                        ml.mode = mode
                    if mode == "tiles":
                        note = ("tiles: the full 2448 x 2048 frame in 1600 px tiles, "
                                "about 4x slower than whole")
                elif p == "/conf":
                    with ml.lock:
                        cc = ml.settings["class_conf"]
                        if body.get("reset"):
                            cc.clear()
                            cc.update(booth_conf)
                        else:
                            new = {}
                            for c in cc:
                                if c in body:
                                    val = float(body[c])
                                    if not 0.01 <= val <= 0.99:
                                        raise ValueError(f"{c} threshold 0.01-0.99")
                                    new[c] = val
                            cc.update(new)
                    note = "thresholds apply from the next look"
                elif p == "/save":
                    base = ml.save()
                    return self._json({"ok": True, "path": base})
                elif p == "/ae":
                    v.set_auto(not v.auto)
                elif p == "/exposure":
                    note = v.set_manual(body.get("ms"), body.get("db"))
                else:
                    return self._send(404, "text/plain", b"no")
            except (KeyError, TypeError, ValueError) as exc:
                return self._json({"ok": False, "note": f"bad values: {exc}"}, 400)
            except Exception as exc:  # noqa: BLE001
                return self._json({"ok": False, "note": str(exc)}, 500)
            return self._json({"ok": True, "note": note})
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--device", default="cpu",
                    help="cpu (default), or 0 for the GPU, which ran out of "
                         "memory on this Orin on 2026-10-09")
    ap.add_argument("--mode", choices=["whole", "tiles"], default="whole",
                    help="whole: shrink to 1600 px like the booth (default); "
                         "tiles: 1600 px tiles at full resolution, slower")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 6) - 3),
                    help="torch CPU threads; three cores are left for the "
                         "camera, the pictures and the page")
    ap.add_argument("--detector-dir", default=DETECTOR_DIR)
    args = ap.parse_args()

    D = load_detector(args.detector_dir)
    import torch
    torch.set_num_threads(args.threads)
    print(f"loading the model from {args.detector_dir} ...", flush=True)
    model, settings = D.load_model(args.device, D.HERE / "model" / "weld_defect_classes.pt")
    booth_conf = dict(settings["class_conf"])

    v = LiveViewer()
    threading.Thread(target=v.run, name="camera", daemon=True).start()
    ml = ModelLoop(v, D, model, settings, args.device, args.mode)
    threading.Thread(target=ml.run, name="model", daemon=True).start()

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(v, ml, booth_conf))
    print(f"weld defects live: model on {args.device}, mode {args.mode}, "
          f"thresholds {booth_conf}, open any of:")
    for u in LV.addresses(args.port):
        print(f"   {u}")
    for n in v.notes:
        print(f"   (camera setting not applied: {n})")
    if LV.BF.CAMERA_UPSIDE_DOWN:
        print("   picture turned 180 deg: the camera is mounted upside down "
              "(blackfly.CAMERA_UPSIDE_DOWN)")
    print("Ctrl-C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ml.running = False
        v.running = False
        srv.server_close()


if __name__ == "__main__":
    main()
