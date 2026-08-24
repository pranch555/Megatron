/* app.js - the tank console.
 *
 * No framework, no build step, no CDN. The Jetson serves these files from
 * python's own http.server and the browser runs them as they are, which means
 * there is nothing to install, nothing to compile, and nothing that can be out
 * of date relative to the robot.
 *
 * THE ROBOT'S CONSTANTS COME FROM THE ROBOT. Chassis size, V_MAX, ray count,
 * the speed-scale range: all of it arrives in the `hello` frame. Nothing about
 * the tank's geometry is typed into this file, because a measured value copied
 * into a second place is the failure CLAUDE.md section 12.2 generalises from
 * five separate instances.
 *
 * Layout of this file:
 *   1  state and helpers
 *   2  the socket
 *   3  the map, decoded from binary frames
 *   4  the view transform
 *   5  drawing
 *   6  pointer input: pan, pinch, tap-to-goal, fence drawing
 *   7  manual driving: pad, keyboard, heartbeat
 *   8  the control panels
 */

'use strict';

/* ------------------------------------------------------------------ 1 */

const $ = (id) => document.getElementById(id);
const CELL = { UNKNOWN: 0, FREE: 1, OCCUPIED: 2, LOW: 3 };

// The plate. Unknown is very nearly the page ground, so unlooked-at space
// reads as absence rather than as a dark floor; free is lifted and cool, so
// the looked-at world is visibly CARVED OUT of the void; occupied is the one
// warm hue on the map. See style.css for why cold means sensing.
// Unknown sits at the ground's own value so unlooked-at space reads as
// absence, not as a dark floor. Free is lifted well clear of it, because the
// looked-at / never-looked-at distinction is the one this map exists to make.
const COLOR = {
  unknown: [30, 34, 44, 255],
  free: [48, 55, 71, 255],
  occupied: [217, 180, 137, 255],
};

/* THE SECOND MAP. There are genuinely two (CLAUDE.md 13.5): the PLANNER's
 * map remembers the room and is what the route is computed on, and the
 * OBSERVATION grid forgets in seconds and is what the policy's rays actually
 * read. They disagree by design - a new wall takes about 1.3 s to reach the
 * planner - and that disagreement is the single most useful thing this view
 * can show, because it is the difference between "the tank is ignoring a
 * wall" and "the tank cannot see that wall yet".
 *
 * So the observation layer draws ONLY its returns, over the planner's map,
 * with everything else fully transparent. Painting its free space too would
 * just cover the room with a second floor and hide the comparison. */
const OBS_COLOR = {
  0: [0, 0, 0, 0],                  // unknown: show the planner's map through
  1: [0, 0, 0, 0],                  // free: ditto
  2: [120, 231, 255, 235],          // live return, in the sensing band
  3: [255, 176, 76, 225],           // live return BELOW the band: low hazard
};

const S = {
  ws: null,
  url: '',
  connected: false,
  backoff: 400,
  lastFrame: 0,
  hello: null,
  caps: {},
  state: null,
  map: null,            // {header, cells, canvas} - the PLANNER's map
  obsMap: null,         // the same, for the fast-decaying OBSERVATION grid
  pending: null,        // a clicked goal, awaiting GO
  fence: null,          // {mode:'circle'|'polygon', ...} while drawing
  cmdId: 1,
  acks: new Map(),
  show: { rays: true, low: true, path: true, fence: true, obs: true },
};

const view = { cx: 0, cy: 0, ppm: 60, follow: true };

const canvas = $('map-canvas');
const ctx = canvas.getContext('2d');
const radar = $('radar');
const rctx = radar.getContext('2d');

function fmt(x, n = 2) {
  return (x === null || x === undefined || Number.isNaN(x)) ? '-' : Number(x).toFixed(n);
}

function toast(text, kind = '') {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.textContent = text;
  $('toasts').appendChild(el);
  setTimeout(() => el.remove(), kind === 'bad' ? 6000 : 3200);
}

function banner(text) {
  const el = $('banner');
  if (!text) { el.hidden = true; return; }
  el.textContent = text;
  el.hidden = false;
}

/* ------------------------------------------------------------------ 2 */

function wsUrl() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  // The token, if the robot was started with one, rides in the page URL so a
  // bookmark or a QR code carries it. It is a lab-LAN shared secret, not auth.
  const token = new URLSearchParams(location.search).get('token');
  return `${proto}//${location.host}/ws${token ? '?token=' + encodeURIComponent(token) : ''}`;
}

function connect() {
  setLink('connecting', '');
  let ws;
  try {
    ws = new WebSocket(wsUrl());
  } catch (err) {
    return retry();
  }
  ws.binaryType = 'arraybuffer';
  S.ws = ws;

  ws.onopen = () => {
    S.connected = true;
    S.backoff = 400;
    setLink('live', 'live');
    send({ cmd: 'list_maps' }, (ack) => { if (ack.ok) fillMapList(ack.maps); });
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data !== 'string') { onMapFrame(ev.data); return; }
    let msg;
    try { msg = JSON.parse(ev.data); } catch (err) { return; }
    if (msg.type === 'hello') onHello(msg);
    else if (msg.type === 'state') onState(msg);
    else if (msg.type === 'ack') onAck(msg);
  };

  ws.onclose = () => { S.connected = false; retry(); };
  ws.onerror = () => { try { ws.close(); } catch (e) { /* already gone */ } };
}

function retry() {
  setLink(`reconnecting in ${(S.backoff / 1000).toFixed(1)}s`, 'down');
  setTimeout(connect, S.backoff);
  S.backoff = Math.min(S.backoff * 1.7, 8000);
}

function setLink(text, cls) {
  $('link-text').textContent = text;
  $('link-dot').className = 'dot ' + cls;
}

function send(cmd, onAckFn) {
  if (!S.ws || S.ws.readyState !== 1) {
    if (onAckFn) onAckFn({ ok: false, reason: 'not connected' });
    return false;
  }
  cmd.id = S.cmdId++;
  if (onAckFn) S.acks.set(cmd.id, onAckFn);
  S.ws.send(JSON.stringify(cmd));
  return true;
}

function onAck(msg) {
  const fn = S.acks.get(msg.id);
  if (fn) { S.acks.delete(msg.id); fn(msg); return; }
  if (!msg.ok) toast(`${msg.cmd}: ${msg.reason || 'refused'}`, 'bad');
}

function onHello(msg) {
  S.hello = msg;
  S.caps = msg.caps || {};
  const ss = S.caps.speed_scale;
  if (ss) {
    const el = $('speed');
    el.min = Math.round(ss.min * 100);
    el.max = Math.round(ss.max * 100);
  }
  if (S.caps.wheel_max_radps) $('maxwheel').max = S.caps.wheel_max_radps;

  const bits = [];
  if (S.caps.simulated) bits.push('SIMULATED TANK - nothing here moves real hardware.');
  if (S.caps.policy === 'stub') {
    bits.push('Running the STAND-IN pilot, not the trained policy: ' +
              'no compatible checkpoint was loadable.');
  } else if (S.caps.policy === 'none') {
    bits.push('No policy loaded - manual driving only.');
  }
  banner(bits.join(' '));
  $('build-hint').textContent =
    `protocol ${msg.protocol}, state ${msg.state_hz} Hz, map ${msg.map_hz} Hz` +
    (S.caps.n_rays ? `, ${S.caps.n_rays} rays to ${S.caps.ray_max_m} m` : '');
  refreshSpeedHint();
}

function onState(msg) {
  S.state = msg;
  S.lastFrame = performance.now();
  paintHud(msg);
  syncControls(msg);
  if (view.follow && msg.pose) { view.cx = msg.pose.x; view.cy = msg.pose.y; }
}

/* ------------------------------------------------------------------ 3 */

/* Binary map frame: 'TMAP' | uint32 header length | JSON header | RLE cells.
 * RLE is (uint8 value, uint16 count) triples, row major from cell (0, 0). */
function onMapFrame(buf) {
  const dv = new DataView(buf);
  if (dv.getUint8(0) !== 84 || dv.getUint8(1) !== 77 ||
      dv.getUint8(2) !== 65 || dv.getUint8(3) !== 80) return;   // 'TMAP'
  const hlen = dv.getUint32(4, true);
  let header;
  try {
    header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hlen)));
  } catch (err) { return; }

  const n = header.width * header.height;
  const cells = new Uint8Array(n);
  const body = new Uint8Array(buf, 8 + hlen);
  let out = 0;
  for (let i = 0; i + 2 < body.length; i += 3) {
    const v = body[i];
    const run = body[i + 1] | (body[i + 2] << 8);
    if (out + run > n) break;             // corrupt frame: draw what we have
    if (v !== 0) cells.fill(v, out, out + run);
    out += run;
  }
  // Which map is this? Frames carry header.layer; a backend that predates
  // the split sends none, and that one is the planner's.
  const layer = header.layer || 'plan';
  const entry = { header, cells, canvas: buildMapCanvas(header, cells, layer) };
  if (layer === 'obs') { S.obsMap = entry; updateMapHint(); return; }

  S.map = entry;
  $('hud-cov').textContent = header.coverage !== undefined
    ? Math.round(header.coverage * 100) + '%' : '-';
  updateMapHint();
}

function updateMapHint() {
  const m = S.map, o = S.obsMap;
  const parts = [];
  if (m) {
    parts.push(`planner ${m.header.width} x ${m.header.height} cells at ` +
               `${m.header.res * 100} cm, ` +
               `${(m.header.coverage * 100).toFixed(0)}% observed ` +
               `(revision ${m.header.rev})`);
  }
  if (o) {
    // The observation window is fixed and rolls with the tank, so its size is
    // a property of the sensor, not of how much room has been explored.
    const span = (o.header.width * o.header.res).toFixed(1);
    parts.push(`live ${span} x ${span} m window, ` +
               `${(o.header.coverage * 100).toFixed(0)}% currently observed`);
  }
  $('map-hint').textContent = parts.join(' | ') || '-';
}

function buildMapCanvas(header, cells, layer) {
  const { width: w, height: h } = header;
  const obs = layer === 'obs';
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const img = c.getContext('2d').createImageData(w, h);
  const px = img.data;
  // Grid row 0 is the LOWEST y; canvas row 0 is the TOP. Flip, or the whole
  // room is drawn mirrored and every click lands somewhere else.
  for (let gy = 0; gy < h; gy++) {
    const row = (h - 1 - gy) * w;
    for (let gx = 0; gx < w; gx++) {
      const v = cells[gy * w + gx];
      const col = obs
        ? (OBS_COLOR[v] || OBS_COLOR[0])
        : (v === CELL.OCCUPIED ? COLOR.occupied
          : v === CELL.FREE ? COLOR.free : COLOR.unknown);
      const o = (row + gx) * 4;
      px[o] = col[0]; px[o + 1] = col[1]; px[o + 2] = col[2]; px[o + 3] = col[3];
    }
  }
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}

/* ------------------------------------------------------------------ 4 */

let W = 0, H = 0;

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const r = canvas.getBoundingClientRect();
  W = Math.max(1, Math.round(r.width));
  H = Math.max(1, Math.round(r.height));
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const rr = radar.getBoundingClientRect();
  radar.width = Math.round(Math.max(1, rr.width) * dpr);
  radar.height = Math.round(Math.max(1, rr.height) * dpr);
  rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

const X = (wx) => (wx - view.cx) * view.ppm + W / 2;
const Y = (wy) => H / 2 - (wy - view.cy) * view.ppm;
const invX = (sx) => (sx - W / 2) / view.ppm + view.cx;
const invY = (sy) => (H / 2 - sy) / view.ppm + view.cy;

function fitToMap() {
  if (!S.map) {
    if (S.state && S.state.pose) { view.cx = S.state.pose.x; view.cy = S.state.pose.y; }
    view.ppm = 60;
    return;
  }
  // Fit the OBSERVED part, not the whole allocated map: the map grows in 4 m
  // blocks, so fitting the allocation zooms out to a mostly empty square.
  const b = observedBounds();
  if (!b) return;
  const pad = 0.6;
  const wm = Math.max(0.5, b.x1 - b.x0 + 2 * pad);
  const hm = Math.max(0.5, b.y1 - b.y0 + 2 * pad);
  view.ppm = Math.max(8, Math.min(W / wm, H / hm));
  view.cx = (b.x0 + b.x1) / 2;
  view.cy = (b.y0 + b.y1) / 2;
  view.follow = false;
  $('btn-follow').setAttribute('aria-pressed', 'false');
}

function observedBounds() {
  const m = S.map;
  if (!m) return null;
  const { width: w, height: h, res, origin_x, origin_y } = m.header;
  let x0 = w, x1 = -1, y0 = h, y1 = -1;
  for (let gy = 0; gy < h; gy++) {
    const row = gy * w;
    for (let gx = 0; gx < w; gx++) {
      if (m.cells[row + gx] !== CELL.UNKNOWN) {
        if (gx < x0) x0 = gx;
        if (gx > x1) x1 = gx;
        if (gy < y0) y0 = gy;
        if (gy > y1) y1 = gy;
      }
    }
  }
  if (x1 < 0) return null;
  return {
    x0: origin_x + x0 * res, x1: origin_x + x1 * res,
    y0: origin_y + y0 * res, y1: origin_y + y1 * res,
  };
}

/* ------------------------------------------------------------------ 5 */

function draw() {
  requestAnimationFrame(draw);
  if (!W) return;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = groundFill();
  ctx.fillRect(0, 0, W, H);

  drawMap();
  if (S.show.obs) drawObsMap();
  drawGrid();
  if (S.show.fence) drawFence();
  const st = S.state;
  if (st && st.pose) {
    if (S.show.path) drawPath(st);
    drawGoal(st);
    if (S.show.rays) drawRays(st);
    drawTank(st);
  }
  drawPending();
  drawScale();
  drawRadar();
  markStale();
}

// Cached: building a gradient every frame at 60 fps is pure waste, and the
// only thing it depends on is the canvas size.
let ground = null, groundW = 0, groundH = 0;

function groundFill() {
  if (ground && groundW === W && groundH === H) return ground;
  const g = ctx.createRadialGradient(W * 0.5, H * 0.42, 0,
                                     W * 0.5, H * 0.42, Math.hypot(W, H) * 0.62);
  g.addColorStop(0, '#252b39');
  g.addColorStop(0.55, '#1c212b');
  g.addColorStop(1, '#161a21');
  ground = g; groundW = W; groundH = H;
  return g;
}

function drawMap() {
  const m = S.map;
  if (!m) return;
  const { width: w, height: h, res, origin_x, origin_y } = m.header;
  // origin_x is the CENTRE of cell 0, so the image corner is half a cell out.
  const x0 = origin_x - res / 2;
  const y1 = origin_y - res / 2 + h * res;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(m.canvas, X(x0), Y(y1), w * res * view.ppm, h * res * view.ppm);
}

/* The observation grid, over the planner's map. Same projection, its own
 * origin: it is a window that ROLLS with the tank, so its origin moves every
 * few centimetres even when no cell changes. */
function drawObsMap() {
  const m = S.obsMap;
  if (!m) return;
  const { width: w, height: h, res, origin_x, origin_y } = m.header;
  const x0 = origin_x - res / 2;
  const y1 = origin_y - res / 2 + h * res;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(m.canvas, X(x0), Y(y1), w * res * view.ppm, h * res * view.ppm);
}

function drawGrid() {
  // A one-metre graticule, so distance is readable without measuring.
  const step = view.ppm < 22 ? 5 : (view.ppm < 55 ? 2 : 1);
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.055)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  const x0 = Math.floor(invX(0) / step) * step;
  for (let x = x0; x <= invX(W); x += step) {
    ctx.moveTo(Math.round(X(x)) + 0.5, 0);
    ctx.lineTo(Math.round(X(x)) + 0.5, H);
  }
  const y0 = Math.floor(invY(H) / step) * step;
  for (let y = y0; y <= invY(0); y += step) {
    ctx.moveTo(0, Math.round(Y(y)) + 0.5);
    ctx.lineTo(W, Math.round(Y(y)) + 0.5);
  }
  ctx.stroke();
  ctx.restore();
}

function drawFence() {
  const live = S.fence;
  const f = live ? liveFence() : (S.state && S.state.config && S.state.config.geofence);
  if (!f || f.type === 'none') return;
  ctx.save();
  ctx.strokeStyle = live ? '#e8b84d' : 'rgba(232,184,77,0.6)';
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 6]);
  ctx.beginPath();
  if (f.type === 'circle' && f.r > 0) {
    ctx.arc(X(f.cx), Y(f.cy), f.r * view.ppm, 0, Math.PI * 2);
  } else if (f.type === 'polygon' && f.points && f.points.length) {
    f.points.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1]))
                                  : ctx.moveTo(X(p[0]), Y(p[1]))));
    if (!live) ctx.closePath();
  }
  ctx.stroke();
  if (live && f.type === 'polygon') {
    ctx.setLineDash([]);
    ctx.fillStyle = '#e8b84d';
    f.points.forEach((p) => {
      ctx.beginPath();
      ctx.arc(X(p[0]), Y(p[1]), 4, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  ctx.restore();
}

function liveFence() {
  const f = S.fence;
  if (!f) return null;
  if (f.mode === 'circle') {
    return { type: 'circle', cx: f.cx, cy: f.cy, r: f.r || 0 };
  }
  return { type: 'polygon', points: f.points };
}

function drawPath(st) {
  if (!st.path || st.path.length < 2) return;
  ctx.save();
  ctx.strokeStyle = 'rgba(134,227,192,0.95)';
  ctx.lineWidth = 3;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.beginPath();
  st.path.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1]))
                               : ctx.moveTo(X(p[0]), Y(p[1]))));
  ctx.stroke();

  // The two waypoints the policy is actually chasing. Drawing them separately
  // is the fastest way to see what the tank is thinking.
  ctx.fillStyle = '#ffffff';
  (st.waypoints || []).forEach((p, i) => {
    ctx.beginPath();
    ctx.arc(X(p[0]), Y(p[1]), i === 0 ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}

function drawGoal(st) {
  if (!st.goal) return;
  const gx = X(st.goal.x), gy = Y(st.goal.y);
  const ok = st.goal.reachable !== false;
  ctx.save();
  ctx.strokeStyle = ok ? '#f2a2c0' : '#ff6f6f';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(gx, gy, 11, 0, Math.PI * 2);
  ctx.moveTo(gx - 17, gy); ctx.lineTo(gx - 5, gy);
  ctx.moveTo(gx + 5, gy); ctx.lineTo(gx + 17, gy);
  ctx.moveTo(gx, gy - 17); ctx.lineTo(gx, gy - 5);
  ctx.moveTo(gx, gy + 5); ctx.lineTo(gx, gy + 17);
  ctx.stroke();
  ctx.restore();
}

// A return's colour carries its range. Near returns are the ones that decide
// whether the tank stops, so they burn white-aqua; distant ones fall back
// through blue to indigo. The length says the same thing, but length has to be
// measured against the grid and colour does not, so at a glance the fan shows
// WHERE the room closes in. Pure green-channel interpolation: aqua to indigo.
function rayColor(t, a) {
  // Range is already in the line's length, but length has to be read against
  // the grid and brightness does not. Near returns are the ones that decide
  // whether the tank stops, so they come through near-white; distant ones
  // settle toward the accent. Value does the work, not hue.
  return `rgba(${Math.round(238 - 95 * t)},${Math.round(244 - 68 * t)},255,${a})`;
}

// THE ANGLE TABLE THE BACKEND ACTUALLY CAST, never a local assumption.
//
// This used to be `(i * 2 * Math.PI) / n` in two places, which silently
// assumed the rays are spread evenly around a full circle. The retrained
// policy casts a narrow FRONT FAN plus coarse rear sectors, so that
// assumption draws every ray pointing somewhere the robot never looked -
// and it looks completely normal. This viewer exists to diagnose why the
// tank misses things in front of it, so a plausible lie here defeats the
// tool at the exact moment it is needed. caps.ray_angles_deg ships the real
// table (sensor_fan.py); the full-circle form remains only as the fallback
// for an older backend that sends no table.
function rayAngles(n) {
  const t = S.caps.ray_angles_deg;
  if (Array.isArray(t) && t.length === n) {
    return t.map((d) => (d * Math.PI) / 180);
  }
  return Array.from({ length: n }, (_, i) => (i * 2 * Math.PI) / n);
}

function drawRays(st) {
  const rays = st.rays || [];
  const valid = st.ray_valid || [];
  const low = st.ray_low || [];
  const n = rays.length;
  if (!n) return;
  const max = (S.caps.ray_max_m || 3.0);
  const lowMax = (S.caps.low_ray_max_m || 1.5);

  // RAYS ORIGINATE AT THE SENSOR, NOT AT THE POSE. The pose is the point the
  // tank rotates about; the LiDAR sits ahead of it, and the backend casts
  // from there (CLAUDE.md 14.9). Drawing from the pose slides the entire fan
  // backwards by that offset, which is most of a grid cell and is worst
  // exactly where it matters, close in.
  const off = (S.caps.sensor_forward_offset_m || 0);
  const px = X(st.pose.x + off * Math.cos(st.pose.yaw));
  const py = Y(st.pose.y + off * Math.sin(st.pose.yaw));

  const nFan = S.caps.n_fan || n;
  const sectorDeg = S.caps.rear_sector_deg || 0;

  ctx.save();
  drawDeadZone(px, py);
  ctx.lineWidth = 1.5;
  const angs = rayAngles(n);
  for (let i = 0; i < n; i++) {
    const a = st.pose.yaw + angs[i];
    const dx = Math.cos(a), dy = -Math.sin(a);
    const r = rays[i];
    const hit = r < max - 0.05;
    const len = r * view.ppm;
    const ex = px + dx * len, ey = py + dy * len;

    // A REAR ENTRY IS A SECTOR, NOT A RAY. It reports the nearest thing
    // anywhere in a wedge about five times wider than a fan ray's spacing.
    // Drawn as a hairline it claims a precision the sensor does not have, so
    // it is drawn as the wedge it actually is.
    if (i >= nFan && sectorDeg > 0) {
      drawRearSector(px, py, a, sectorDeg, r, max, valid[i], hit);
      continue;
    }

    const t = Math.min(1, Math.max(0, r / max));

    // A live return gets a soft wide pass under the crisp one, so it reads as
    // light rather than as a drawn line. Two strokes, not a canvas shadow:
    // shadowBlur on 32 rays at 60 fps is what makes a phone drop frames.
    if (valid[i] && hit) {
      ctx.strokeStyle = rayColor(t, 0.14);
      ctx.lineWidth = 5;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.lineWidth = 1.5;
    }

    if (!valid[i]) {
      // "Never looked" must not read as "clear to 3 m". This is the whole
      // reason the validity channel exists.
      ctx.strokeStyle = 'rgba(255,255,255,0.16)';
      ctx.setLineDash([3, 5]);
    } else if (hit) {
      ctx.strokeStyle = rayColor(t, 0.8);
      ctx.setLineDash([]);
    } else {
      ctx.strokeStyle = rayColor(t, 0.16);
      ctx.setLineDash([]);
    }
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    if (valid[i] && hit) {
      ctx.setLineDash([]);
      ctx.fillStyle = rayColor(t, 0.28);
      ctx.beginPath();
      ctx.arc(ex, ey, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(ex, ey, 2, 0, Math.PI * 2);
      ctx.fill();
    }
    // The low channel: things under the main band that stop the tank dead and
    // that the main fan physically cannot see.
    if (S.show.low && low[i] !== undefined && low[i] < lowMax - 0.05) {
      const l = low[i] * view.ppm;
      ctx.setLineDash([]);
      ctx.strokeStyle = '#e89a6b';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(px + dx * (l - 4), py + dy * (l - 4));
      ctx.lineTo(px + dx * (l + 4), py + dy * (l + 4));
      ctx.stroke();
      ctx.lineWidth = 1.5;
    }
  }
  ctx.setLineDash([]);
  ctx.restore();
}

/* Nothing can be freshly seen inside this disc, so a ray reading short here
 * is memory, not a live return. Worth seeing, because "the tank stopped for
 * something it can no longer confirm" looks identical to a live obstacle. */
function drawDeadZone(px, py) {
  const dz = S.caps.sensor_dead_zone_m || 0;
  if (!dz) return;
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.13)';
  ctx.setLineDash([2, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(px, py, dz * view.ppm, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

/* One coarse rear sector: a filled wedge out to whatever it reported. */
function drawRearSector(px, py, a, sectorDeg, r, max, isValid, hit) {
  const half = (sectorDeg * Math.PI) / 180 / 2;
  const len = r * view.ppm;
  // Canvas angles run clockwise because screen y points down, so the world
  // angle negates and the sweep direction with it.
  const a0 = -a - half, a1 = -a + half;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(px, py);
  ctx.arc(px, py, len, a0, a1);
  ctx.closePath();
  if (!isValid) {
    // Never swept. The rear arc starts every drive like this and it is the
    // reason reversing blind is penalised in training.
    ctx.fillStyle = 'rgba(255,255,255,0.05)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.setLineDash([3, 5]);
    ctx.stroke();
  } else {
    const t = Math.min(1, Math.max(0, r / max));
    ctx.fillStyle = rayColor(t, hit ? 0.17 : 0.07);
    ctx.fill();
    ctx.strokeStyle = rayColor(t, hit ? 0.55 : 0.16);
    ctx.setLineDash([]);
    ctx.stroke();
  }
  ctx.restore();
}

function drawTank(st) {
  const ch = S.caps.chassis || {};
  const L = (ch.length_m || 0.3048) * view.ppm;
  const Wd = (ch.width_m || 0.1905) * view.ppm;
  const R = (ch.footprint_radius_m || 0.18) * view.ppm;
  const px = X(st.pose.x), py = Y(st.pose.y);

  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(-st.pose.yaw);            // screen y is down, so yaw negates

  const estop = st.mode === 'ESTOP';
  const lit = estop ? '255,111,111' : '143,176,255';

  // Footprint circle: the real ROBOT_RADIUS, so what the tank cannot fit
  // through is visible rather than remembered.
  ctx.strokeStyle = `rgba(${lit},0.28)`;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 5]);
  ctx.beginPath();
  ctx.arc(0, 0, R, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // The chassis sits in its own pool of light.
  ctx.fillStyle = `rgba(${lit},0.10)`;
  ctx.beginPath();
  ctx.arc(0, 0, R * 0.92, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = estop ? 'rgba(255,111,111,0.95)' : 'rgba(143,176,255,0.95)';
  ctx.strokeStyle = estop ? '#ffd0d0' : '#ffffff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.rect(-L / 2, -Wd / 2, L, Wd);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#1b2437';           // nose, so heading is never ambiguous
  ctx.beginPath();
  ctx.moveTo(L / 2, 0);
  ctx.lineTo(L / 2 - Math.max(6, L * 0.28), -Wd / 2);
  ctx.lineTo(L / 2 - Math.max(6, L * 0.28), Wd / 2);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawPending() {
  if (!S.pending) return;
  const t = (performance.now() % 1400) / 1400;
  const px = X(S.pending.x), py = Y(S.pending.y);
  ctx.save();
  ctx.strokeStyle = `rgba(134,227,192,${1 - t})`;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(px, py, 8 + t * 22, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = '#86e3c0';
  ctx.beginPath();
  ctx.arc(px, py, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawScale() {
  const el = $('scalebar');
  const targets = [0.5, 1, 2, 5, 10, 20];
  let m = targets[targets.length - 1];
  for (const t of targets) { if (t * view.ppm >= 60) { m = t; break; } }
  el.querySelector('span').style.width = Math.round(m * view.ppm) + 'px';
  el.querySelector('b').textContent = m < 1 ? `${m * 100} cm` : `${m} m`;
}

function drawRadar() {
  const st = S.state;
  const w = radar.clientWidth || 150, h = radar.clientHeight || 150;
  rctx.clearRect(0, 0, w, h);
  rctx.fillStyle = 'rgba(0,0,0,0.22)';
  rctx.fillRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2;
  const max = S.caps.ray_max_m || 3.0;
  const scale = (Math.min(w, h) / 2 - 8) / max;

  rctx.strokeStyle = 'rgba(255,255,255,0.10)';
  rctx.lineWidth = 1;
  for (let r = 1; r <= Math.floor(max); r++) {
    rctx.beginPath();
    rctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
    rctx.stroke();
  }

  // The near-field blind disc, and the arc the emergency stop is watching.
  const dz = (S.caps.sensor_dead_zone_m || 0) * scale;
  if (dz > 0) {
    rctx.strokeStyle = 'rgba(255,255,255,0.16)';
    rctx.setLineDash([2, 3]);
    rctx.beginPath();
    rctx.arc(cx, cy, dz, 0, Math.PI * 2);
    rctx.stroke();
    rctx.setLineDash([]);
  }
  const arc = S.caps.forward_arc_idx;

  if (st && st.rays) {
    const n = st.rays.length;
    const angs = rayAngles(n);                 // the cast table, not a guess
    const nFan = S.caps.n_fan || n;
    const inArc = new Set(Array.isArray(arc) ? arc : []);
    for (let i = 0; i < n; i++) {
      const a = angs[i];                       // 0 = nose, CCW
      const dx = -Math.sin(a), dy = -Math.cos(a);
      const r = Math.min(st.rays[i], max) * scale;
      const ok = st.ray_valid && st.ray_valid[i];
      // Rear entries are COARSE SECTORS, about five fan-spacings wide each.
      // A fat dim stroke says "somewhere in here" where a hairline would
      // claim a bearing the sensor never measured.
      const rear = i >= nFan;
      rctx.lineWidth = rear ? 5 : 1;
      rctx.strokeStyle = ok
        ? (rear ? 'rgba(214,228,255,0.30)' : 'rgba(214,228,255,0.85)')
        : (rear ? 'rgba(255,255,255,0.07)' : 'rgba(255,255,255,0.14)');
      rctx.beginPath();
      rctx.moveTo(cx, cy);
      rctx.lineTo(cx + dx * r, cy + dy * r);
      rctx.stroke();
      rctx.lineWidth = 1;
      // The safety arc, so it is visible WHICH rays can trigger the stop.
      if (inArc.has(i)) {
        rctx.strokeStyle = 'rgba(255,196,120,0.5)';
        rctx.beginPath();
        rctx.arc(cx, cy, Math.min(max, 0.999 * max) * scale,
                 Math.atan2(dy, dx) - 0.02, Math.atan2(dy, dx) + 0.02);
        rctx.stroke();
      }
      if (S.show.low && st.ray_low && st.ray_low[i] < (S.caps.low_ray_max_m || 1.5) - 0.05) {
        const l = st.ray_low[i] * scale;
        rctx.fillStyle = '#e89a6b';
        rctx.beginPath();
        rctx.arc(cx + dx * l, cy + dy * l, 2.4, 0, Math.PI * 2);
        rctx.fill();
      }
    }
  }
  rctx.fillStyle = '#ffffff';
  rctx.beginPath();
  rctx.moveTo(cx, cy - 8);
  rctx.lineTo(cx - 5, cy + 5);
  rctx.lineTo(cx + 5, cy + 5);
  rctx.closePath();
  rctx.fill();
}

function markStale() {
  if (!S.connected) return;
  const age = performance.now() - S.lastFrame;
  const dot = $('link-dot');
  if (age > 1500 && !dot.classList.contains('stale')) {
    dot.className = 'dot stale';
    $('link-text').textContent = 'no data';
  } else if (age <= 1500 && dot.classList.contains('stale')) {
    dot.className = 'dot live';
    $('link-text').textContent = 'live';
  }
}

/* ---------------------------------------------------------------- HUD */

// Set a warn/bad tone WITHOUT clobbering the element's own classes. Assigning
// className here would strip .cell-val and the readout would lose its type.
function setTone(el, tone) {
  el.classList.remove('warn', 'bad');
  if (tone) el.classList.add(tone);
}

function paintHud(st) {
  if (st.boot) {
    $('link-text').textContent = st.note || 'waiting';
    return;
  }
  $('hud-v').textContent = fmt(st.vel && st.vel.v, 2);
  $('hud-w').textContent = fmt(st.vel && st.vel.w, 2);

  // WHERE v AND w CAME FROM, on the face of the gauge that reports them.
  // Until 2026-08-23 they were an open-loop model of the tank's own command
  // and nothing on this page said so, which is most of why it went
  // unnoticed for four months (CLAUDE.md 17.3). A reading whose provenance
  // is invisible is a reading nobody checks.
  const src = (st.vel && st.vel.src) || '';
  const wKey = $('hud-w-key');
  if (wKey) {
    wKey.textContent = src ? `Turn - ${src}` : 'Turn';
    setTone(wKey, src === 'model' ? 'warn' : '');
  }
  $('hud-wheels').textContent =
    `${fmt(st.wheels.left, 1)} / ${fmt(st.wheels.right, 1)}`;

  const rays = st.rays || [];
  const valid = st.ray_valid || [];
  let near = Infinity;
  for (let i = 0; i < rays.length; i++) if (valid[i] && rays[i] < near) near = rays[i];
  const rayEl = $('hud-ray');
  rayEl.textContent = Number.isFinite(near) ? fmt(near, 2) + ' m' : '-';
  setTone(rayEl, near < 0.35 ? 'bad' : (near < 0.6 ? 'warn' : ''));

  const safe = $('hud-safety');
  const sstate = (st.safety && st.safety.state) || '-';
  safe.textContent = sstate;
  setTone(safe, sstate === 'ok' ? '' : (sstate === 'capped' ? 'warn' : 'bad'));

  const bits = [];
  if (st.phase) bits.push(st.phase);
  if (st.note) bits.push(st.note);
  if (st.explore && st.explore.active) {
    bits.push(`${st.explore.frontiers_left} places left to look`);
  }
  if (st.scan && !st.scan.done) {
    bits.push(`scanning ${Math.round(st.scan.rotation_deg)} deg, ` +
              `coverage ${(st.scan.coverage * 100).toFixed(0)}%`);
  }
  if (src === 'model') {
    bits.push('velocity from the COMMAND MODEL, not the encoders');
  }
  if (st.battery_mv) bits.push((st.battery_mv / 1000).toFixed(2) + ' V');
  $('task-hint').textContent = bits.join(' - ');
}

let controlsTouched = 0;

function syncControls(st) {
  document.querySelectorAll('.mode').forEach((b) => {
    b.classList.toggle('is-on', b.dataset.mode === st.mode);
  });
  const es = $('estop');
  es.setAttribute('aria-pressed', st.mode === 'ESTOP' ? 'true' : 'false');
  es.textContent = st.mode === 'ESTOP' ? 'CLEAR' : 'STOP';

  $('btn-explore').classList.toggle('is-on', st.mode === 'EXPLORE');

  // Do not fight the operator's thumb: skip echoing config back into the
  // sliders for a moment after they touch one.
  const c = st.config;
  if (!c || performance.now() - controlsTouched < 1200) return;
  setSlider('speed', Math.round(c.speed_scale * 100));
  setSlider('maxwheel', c.max_wheel_radps);
  setSlider('stopdist', c.stop_distance);
  setSlider('arrive', c.arrival_radius);
  $('unknown').checked = !!c.plan_through_unknown;
  paintSliderOutputs();
}

function setSlider(id, val) {
  const el = $(id);
  if (document.activeElement !== el) el.value = val;
}

function paintSliderOutputs() {
  $('speed-out').textContent = $('speed').value + '%';
  $('wheel-out').textContent = Number($('maxwheel').value).toFixed(2);
  $('stop-out').textContent = Number($('stopdist').value).toFixed(2);
  $('arrive-out').textContent = Number($('arrive').value).toFixed(2);
  refreshSpeedHint();
}

function refreshSpeedHint() {
  const vmax = S.caps.v_max;
  if (!vmax) return;
  const f = Number($('speed').value) / 100;
  $('speed-hint').textContent =
    `About ${(vmax * f).toFixed(2)} m/s flat out. This slows the whole control ` +
    `loop in step with the wheels, so the tank drives exactly as it was ` +
    `trained to, only slower.`;
}

/* ------------------------------------------------------------------ 6 */

const pointers = new Map();
let gesture = null;

canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 1) {
    gesture = { kind: 'maybe-tap', x0: e.clientX, y0: e.clientY,
                t0: performance.now(), cx: view.cx, cy: view.cy, moved: 0 };
    if (S.fence && S.fence.mode === 'circle') {
      const r = canvas.getBoundingClientRect();
      S.fence.cx = invX(e.clientX - r.left);
      S.fence.cy = invY(e.clientY - r.top);
      S.fence.r = 0;
      gesture.kind = 'fence-circle';
    }
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    gesture = { kind: 'pinch', d0: Math.hypot(a.x - b.x, a.y - b.y),
                ppm0: view.ppm };
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (!pointers.has(e.pointerId)) return;
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (!gesture) return;

  if (gesture.kind === 'pinch' && pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (gesture.d0 > 10) {
      view.ppm = clamp(gesture.ppm0 * (d / gesture.d0), 6, 400);
    }
    return;
  }
  const dx = e.clientX - gesture.x0;
  const dy = e.clientY - gesture.y0;
  gesture.moved = Math.max(gesture.moved, Math.hypot(dx, dy));

  if (gesture.kind === 'fence-circle') {
    const r = canvas.getBoundingClientRect();
    S.fence.r = Math.hypot(invX(e.clientX - r.left) - S.fence.cx,
                           invY(e.clientY - r.top) - S.fence.cy);
    return;
  }
  if (gesture.moved > 8) {
    gesture.kind = 'pan';
    view.follow = false;
    $('btn-follow').setAttribute('aria-pressed', 'false');
    view.cx = gesture.cx - dx / view.ppm;
    view.cy = gesture.cy + dy / view.ppm;
  }
});

function endPointer(e) {
  const g = gesture;
  pointers.delete(e.pointerId);
  if (pointers.size === 0) gesture = null;
  if (!g) return;

  if (g.kind === 'fence-circle') {
    if (S.fence.r > 0.25) commitFence();
    return;
  }
  if (g.kind !== 'maybe-tap') return;
  if (g.moved > 8 || performance.now() - g.t0 > 700) return;

  const r = canvas.getBoundingClientRect();
  const wx = invX(e.clientX - r.left);
  const wy = invY(e.clientY - r.top);

  if (S.fence && S.fence.mode === 'polygon') {
    S.fence.points.push([wx, wy]);
    $('fence-hint').textContent =
      `${S.fence.points.length} corner${S.fence.points.length === 1 ? '' : 's'} - ` +
      'tap to add more, then Finish area.';
    $('fence-close').hidden = S.fence.points.length < 3;
    return;
  }
  proposeGoal(wx, wy);
}

canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);

canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const wx = invX(mx), wy = invY(my);
  view.ppm = clamp(view.ppm * (e.deltaY < 0 ? 1.15 : 1 / 1.15), 6, 400);
  // Keep the world point under the cursor pinned, which is what makes wheel
  // zoom feel like zooming rather than like teleporting.
  view.cx = wx - (mx - W / 2) / view.ppm;
  view.cy = wy + (my - H / 2) / view.ppm;
  view.follow = false;
  $('btn-follow').setAttribute('aria-pressed', 'false');
}, { passive: false });

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/* -- tap to goal ------------------------------------------------------- */

function proposeGoal(wx, wy) {
  S.pending = { x: wx, y: wy };
  const st = S.state;
  const bar = $('goalbar');
  bar.hidden = false;
  bar.classList.remove('bad');
  $('goalbar-title').textContent = 'Drive to this spot';
  let sub = `x ${wx.toFixed(2)}, y ${wy.toFixed(2)}`;
  if (st && st.pose) {
    sub += ` - ${Math.hypot(wx - st.pose.x, wy - st.pose.y).toFixed(2)} m away`;
  }
  $('goalbar-sub').textContent = sub;
  $('goalbar-go').disabled = false;
}

$('goalbar-cancel').onclick = () => { S.pending = null; $('goalbar').hidden = true; };

$('goalbar-go').onclick = () => {
  if (!S.pending) return;
  const p = S.pending;
  $('goalbar-go').disabled = true;
  send({ cmd: 'goto', x: p.x, y: p.y }, (ack) => {
    if (ack.ok) {
      S.pending = null;
      $('goalbar').hidden = true;
      toast(`Driving ${ack.geodesic_m} m` + (ack.nudged ? ' (goal moved clear of a wall)' : ''),
            'good');
    } else {
      // CONTROL_API.md: goto MUST be able to say no, and the operator must be
      // told why. Silently accepting an impossible goal is the worst case.
      const bar = $('goalbar');
      bar.classList.add('bad');
      $('goalbar-title').textContent = "Can't go there";
      $('goalbar-sub').textContent = ack.reason || 'refused';
      $('goalbar-go').disabled = false;
    }
  });
};

/* ------------------------------------------------------------------ 7 */

/* Manual driving. The server drops the wheels to zero if no drive command
 * arrives for 300 ms, so this ticks at 20 Hz while the pad or a key is held
 * and stops the instant it is released. */

const drive = { v: 0, w: 0, active: false, timer: null };

function driveTick() {
  if (!drive.active) return;
  send({ cmd: 'drive', v: drive.v, w: drive.w });
}

function startDriving() {
  if (drive.active) return;
  drive.active = true;
  if (S.state && S.state.mode !== 'MANUAL') {
    send({ cmd: 'set_mode', mode: 'MANUAL' }, (ack) => {
      if (!ack.ok) { stopDriving(); toast(ack.reason || 'cannot take manual control', 'bad'); }
    });
  }
  drive.timer = setInterval(driveTick, 50);
  driveTick();
}

function stopDriving() {
  drive.active = false;
  if (drive.timer) { clearInterval(drive.timer); drive.timer = null; }
  drive.v = drive.w = 0;
  send({ cmd: 'drive', v: 0, w: 0 });
  $('joystick').classList.remove('is-live');
  $('joyknob').style.transform = '';
}

function setDriveFromVector(nx, ny) {
  // nx, ny are -1..1 with +y forward. Reverse is capped: the L2's 157.5 deg
  // rear blind arc means the safety layer's forward hard stop cannot help
  // going backwards, so backwards is deliberately slow.
  const vmax = S.caps.v_max || 0.31;
  const wmax = S.caps.w_max || 0.6;
  drive.v = ny >= 0 ? ny * vmax : ny * vmax * 0.4;
  drive.w = -nx * wmax;
}

const joy = $('joystick');
const knob = $('joyknob');

joy.addEventListener('pointerdown', (e) => {
  joy.setPointerCapture(e.pointerId);
  joy.classList.add('is-live');
  startDriving();
  moveJoy(e);
});
joy.addEventListener('pointermove', (e) => {
  if (drive.active && joy.hasPointerCapture(e.pointerId)) moveJoy(e);
});
['pointerup', 'pointercancel', 'pointerleave'].forEach((ev) =>
  joy.addEventListener(ev, () => { if (drive.active) stopDriving(); }));

function moveJoy(e) {
  const r = joy.getBoundingClientRect();
  const rad = r.width / 2;
  let dx = (e.clientX - r.left - rad) / (rad * 0.78);
  let dy = (e.clientY - r.top - rad) / (rad * 0.78);
  const m = Math.hypot(dx, dy);
  if (m > 1) { dx /= m; dy /= m; }
  knob.style.transform = `translate(${dx * rad * 0.62}px, ${dy * rad * 0.62}px)`;
  setDriveFromVector(dx, -dy);
}

const keys = new Set();
const KEYMAP = { KeyW: 'f', ArrowUp: 'f', KeyS: 'b', ArrowDown: 'b',
                 KeyA: 'l', ArrowLeft: 'l', KeyD: 'r', ArrowRight: 'r' };

window.addEventListener('keydown', (e) => {
  if (e.target.matches('input, select, textarea')) return;
  if (e.code === 'Space') { e.preventDefault(); send({ cmd: 'estop', on: true }); return; }
  if (!KEYMAP[e.code]) return;
  e.preventDefault();
  keys.add(KEYMAP[e.code]);
  applyKeys();
});
window.addEventListener('keyup', (e) => {
  if (!KEYMAP[e.code]) return;
  keys.delete(KEYMAP[e.code]);
  applyKeys();
});
window.addEventListener('blur', () => { keys.clear(); if (drive.active) stopDriving(); });

function applyKeys() {
  if (!keys.size) { if (drive.active) stopDriving(); return; }
  const ny = (keys.has('f') ? 1 : 0) - (keys.has('b') ? 1 : 0);
  const nx = (keys.has('r') ? 1 : 0) - (keys.has('l') ? 1 : 0);
  startDriving();
  setDriveFromVector(nx, ny);
}

/* ------------------------------------------------------------------ 8 */

document.querySelectorAll('.mode').forEach((b) => {
  b.onclick = () => send({ cmd: 'set_mode', mode: b.dataset.mode }, (ack) => {
    if (!ack.ok) toast(ack.reason || 'refused', 'bad');
  });
});

$('estop').onclick = () => {
  const on = S.state && S.state.mode === 'ESTOP' ? false : true;
  send({ cmd: 'estop', on }, (ack) => {
    if (ack.ok) toast(on ? 'STOPPED' : 'estop cleared', on ? 'bad' : 'good');
  });
};

$('btn-cancel').onclick = () => send({ cmd: 'cancel' }, () => {
  S.pending = null; $('goalbar').hidden = true;
});

$('btn-explore').onclick = () => {
  const on = S.state && S.state.mode === 'EXPLORE';
  send({ cmd: 'explore', action: on ? 'stop' : 'start' }, (ack) => {
    if (!ack.ok) toast(ack.reason || 'refused', 'bad');
  });
};

$('btn-rescan').onclick = () => send({ cmd: 'scan' }, (ack) => {
  if (ack.ok) toast('spinning to map the room', 'good');
});

/* sliders -------------------------------------------------------------- */

let cfgTimer = null;
function pushConfig() {
  clearTimeout(cfgTimer);
  cfgTimer = setTimeout(() => {
    send({
      cmd: 'set_config',
      speed_scale: Number($('speed').value) / 100,
      max_wheel_radps: Number($('maxwheel').value),
      stop_distance: Number($('stopdist').value),
      arrival_radius: Number($('arrive').value),
      plan_through_unknown: $('unknown').checked,
    }, (ack) => { if (!ack.ok) toast(ack.reason || 'refused', 'bad'); });
  }, 120);
}

['speed', 'maxwheel', 'stopdist', 'arrive'].forEach((id) => {
  $(id).addEventListener('input', () => {
    controlsTouched = performance.now();
    paintSliderOutputs();
    pushConfig();
  });
});
$('unknown').addEventListener('change', () => { controlsTouched = performance.now(); pushConfig(); });

['rays', 'low', 'path', 'fence', 'obs'].forEach((k) => {
  $('show-' + k).addEventListener('change', (e) => { S.show[k] = e.target.checked; });
});

/* geofence ------------------------------------------------------------- */

$('fence-circle').onclick = () => {
  S.fence = { mode: 'circle', cx: 0, cy: 0, r: 0 };
  $('fence-close').hidden = true;
  $('fence-hint').textContent = 'Drag on the map from the centre outward.';
};
$('fence-poly').onclick = () => {
  S.fence = { mode: 'polygon', points: [] };
  $('fence-close').hidden = true;
  $('fence-hint').textContent = 'Tap the corners on the map, then Finish area.';
};
$('fence-close').onclick = () => commitFence();
$('fence-clear').onclick = () => {
  S.fence = null;
  $('fence-close').hidden = true;
  send({ cmd: 'set_geofence', geofence: { type: 'none' } }, (ack) => {
    $('fence-hint').textContent = ack.ok ? 'No fence. The tank may go anywhere it can reach.'
                                         : (ack.reason || 'refused');
  });
};

function commitFence() {
  const f = liveFence();
  S.fence = null;
  $('fence-close').hidden = true;
  if (!f) return;
  send({ cmd: 'set_geofence', geofence: f }, (ack) => {
    if (ack.ok) {
      toast('fence set', 'good');
      $('fence-hint').textContent = 'The tank will not plan a route outside the fence.';
    } else {
      toast(ack.reason || 'refused', 'bad');
    }
  });
}

/* maps ----------------------------------------------------------------- */

function fillMapList(maps) {
  const sel = $('map-list');
  sel.innerHTML = '';
  (maps || []).forEach((m) => {
    const o = document.createElement('option');
    o.value = m.name;
    o.textContent = `${m.name} (${Math.round(m.bytes / 1024)} kB)`;
    sel.appendChild(o);
  });
  if (!sel.options.length) {
    const o = document.createElement('option');
    o.textContent = 'no saved maps';
    o.disabled = true;
    sel.appendChild(o);
  }
}

$('map-save').onclick = () => send({ cmd: 'save_map', name: $('map-name').value.trim() },
  (ack) => {
    if (ack.ok) { toast(`saved "${ack.name}"`, 'good'); fillMapList(ack.maps); }
    else toast(ack.reason || 'refused', 'bad');
  });

$('map-load').onclick = () => {
  const name = $('map-list').value;
  if (!name) return;
  send({ cmd: 'load_map', name }, (ack) => {
    if (ack.ok) { toast(`loaded "${ack.name}"`, 'good'); setTimeout(fitToMap, 700); }
    else toast(ack.reason || 'refused', 'bad');
  });
};

$('map-clear').onclick = () => {
  if (!window.confirm('Forget everything the tank has mapped?')) return;
  send({ cmd: 'clear_map' }, (ack) => {
    if (ack.ok) toast('map cleared', 'good');
  });
};

$('cloud-import').onclick = () => {
  const path = $('cloud-path').value.trim();
  if (!path) { toast('give the path to a cloud file on the robot', 'bad'); return; }
  toast('importing, this can take a moment');
  send({ cmd: 'import_cloud', path }, (ack) => {
    if (!ack.ok) { toast(ack.reason || 'refused', 'bad'); return; }
    toast(`imported ${ack.points} points, ${ack.occupied_cells} obstacle cells`, 'good');
    if (ack.warning) toast(ack.warning, 'bad');
    setTimeout(fitToMap, 700);
  });
};

/* view buttons --------------------------------------------------------- */

$('btn-follow').onclick = (e) => {
  view.follow = !view.follow;
  e.currentTarget.setAttribute('aria-pressed', String(view.follow));
};
$('btn-zoom-in').onclick = () => { view.ppm = clamp(view.ppm * 1.3, 6, 400); };
$('btn-zoom-out').onclick = () => { view.ppm = clamp(view.ppm / 1.3, 6, 400); };
$('btn-fit').onclick = fitToMap;

/* phone tabs ----------------------------------------------------------- */

document.querySelectorAll('.tab').forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll('.tab').forEach((o) => o.classList.toggle('is-on', o === t));
    document.querySelector('.rail').dataset.show = t.dataset.tab;
    setTimeout(resize, 60);
  };
});

/* ------------------------------------------------------------------ go */

window.addEventListener('resize', resize);
window.addEventListener('orientationchange', () => setTimeout(resize, 200));
document.querySelector('.rail').dataset.show = 'map';

resize();
paintSliderOutputs();
fillMapList([]);
connect();
requestAnimationFrame(draw);

// Service workers need a SECURE CONTEXT. The robot serves plain HTTP on a LAN
// address, which is not one, so on Android this simply does not run - and that
// is fine: the console is a normal page and works without it. iOS still gives
// a standalone home-screen launch from the apple-mobile-web-app meta tags.
// Both conditions are checked, because `'serviceWorker' in navigator` is true
// on some hosts where the value is undefined.
if (navigator.serviceWorker && window.isSecureContext) {
  // Caches the shell only, so the console opens instantly and shows
  // "reconnecting" rather than a browser error page when the robot is off.
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
