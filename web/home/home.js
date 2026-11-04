/* home.js - the doors page: what is behind each door, the name plates, the
 * twin chooser and the "open my last view" option. The decisions are in
 * home_logic.js (tested under node); this file only fetches, draws and wires.
 *
 *   /api/links           every second: is the AMR map up, and the AMR's live
 *                        ray fan (twin_server.py relays both, because the
 *                        robot console is another origin)
 *   <twin prefix>layout  once per twin: what the twin door draws
 *   <twin prefix>state   every few seconds: what is on its floor now */
import {
  amrFootprint, apiPrefix, consoleStatus, fanRays, fitIso, greeting, kindOf, paintOrder, project, roomLive, sceneOf, seenRange, twinLine,
} from './home_logic.js';

const M = window.Megatron;
const $ = (id) => document.getElementById(id);
const RM = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
const KEY_REM = 'megatron-home-remember', KEY_LAST = 'megatron-home-last';
function read(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function store(k, v) { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) { /* blocked */ } }

// This page is served by the twin server, so its own port IS the twin port.
M.setPorts({ twin: +location.port || (location.protocol === 'https:' ? 443 : 80) });

/* ================================================================ clock */
function tickClock() {
  const d = new Date();
  $('greet').textContent = greeting(d.getHours());
  $('clock').textContent = d.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' }) + ' · ' +
    d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
tickClock();
setInterval(tickClock, 10000);

/* ================================================================ the two links */
const doors = { map: $('door-1'), twin: $('door-2') };
function paintLinks() {
  $('door-map').href = M.url('map');
  $('door-twin').href = M.url('twin');
}
function onDoor(e) {
  const a = e.currentTarget, target = a.getAttribute('data-door');
  if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;   // a new tab is the browser's
  e.preventDefault();
  store(KEY_LAST, target);
  if (RM) { location.href = M.url(target); return; }
  doors[target].classList.add('open');
  setTimeout(() => M.go(target), 420);
}
$('door-map').addEventListener('click', onDoor);
$('door-twin').addEventListener('click', onDoor);
window.addEventListener('pageshow', (ev) => { if (ev.persisted) for (const k in doors) doors[k].classList.remove('open'); });
window.addEventListener('megatron:mode', () => { paintLinks(); repaintAll(); });

/* ================================================================ open my last view
 * Only on a visit that did NOT come through a Megatron link: the brand button
 * on every page brings you here on purpose, and must never bounce you off
 * again. The AMR map is only jumped to once the console has answered, so a
 * robot that is off can never trap the doors behind a dead redirect. */
const rem = $('rem');
rem.checked = read(KEY_REM) === '1';
rem.addEventListener('change', () => store(KEY_REM, rem.checked ? '1' : null));
let jumpToMap = false;
if (rem.checked && !M.arrived) {
  const last = read(KEY_LAST);
  if (last === 'twin') location.replace(M.url('twin'));
  else if (last === 'map') jumpToMap = true;
}

/* ================================================================ palettes
 * The twin door's model uses the twins' own scene colours (twin.js, weld.js,
 * room.js), so the thumbnail and the page it opens look like the same place.
 * The AMR door reads the map's tokens straight out of theme.css. */
const TONES = {
  day: {
    bg: '#eef1f5', slabTop: '#f3f5f8', slabL: '#e6eaee', slabR: '#dce1e7', wall: '#fbfcfd', wallTop: '#dfe4ea',
    rib: '#e6eaef', door: '#d6dbe1', dock: '#3a434e', line: null, zoneMix: 0,
    post: '#3a424c', beam: '#59636e', shelf: '#d3d8de', box: '#d2ad78', 'box-ver': '#d2ad78', lid: '#22b35e', pallet: '#c7a472',
    steel: '#9aa5b1', plate: '#aab3bd', stand: '#f2b630', timber: '#b7895a', screen: '#f07a2a', fixture: '#8d97a2', stem: '#56606b',
    'weld-pass': '#22b35e', 'weld-fail': '#d9493f', 'weld-pending': '#8a94a0',
    wood: '#c9a37a', 'desk-white': '#f2f2ef', 'desk-black': '#2a2f36', 'desk-grey': '#b4bab4', leg: '#3a424c', alu: '#c3c9d0', robot: '#c9ced4',
    chair: '#2a2f36', cabinet: '#2a2f36', 'screen-dark': '#15181c', belt: '#1c1f23',
    amr: '#fdfdfe', amrLine: '#272d35', mast: '#272d35', ring: '34, 179, 94', tape: '#f2c230', tapeInk: '#3a434e',
  },
  night: {
    bg: '#0b131b', slabTop: '#132130', slabL: '#0e1a26', slabR: '#0a141d', wall: '#1b2a39', wallTop: '#2c4155',
    rib: '#22344a', door: '#0e1822', dock: '#243546', line: 'rgba(63, 208, 201, .18)', zoneMix: 0.62,
    post: '#6f8aa3', beam: '#55708a', shelf: '#223242', box: '#4b5d70', 'box-ver': '#3fd0c9', lid: null, pallet: '#5d5040',
    steel: '#6f8aa3', plate: '#5a7189', stand: '#b8902e', timber: '#7a6247', screen: '#9a4a22', fixture: '#4a6178', stem: '#9fb3c6',
    'weld-pass': '#3fd0c9', 'weld-fail': '#ff5a4f', 'weld-pending': '#7c93a8',
    wood: '#6b5a48', 'desk-white': '#6a7a8c', 'desk-black': '#0f151c', 'desk-grey': '#4a5866', leg: '#16222e', alu: '#4a6178', robot: '#9aa8b6',
    chair: '#16222e', cabinet: '#16222e', 'screen-dark': '#0b131b', belt: '#0b1016',
    amr: '#ffb547', amrLine: '#0b131b', mast: '#ffb547', ring: '255, 181, 71', tape: '#b8902e', tapeInk: '#aebdcc',
  },
};
const night = () => M.mode() === 'night';
const tones = () => TONES[night() ? 'night' : 'day'];
function css(name, fb) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fb;
}
function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function shade(hex, f) { const c = rgb(hex); return `rgb(${c.map(v => Math.round(v * (1 - f))).join(',')})`; }
function mix(a, b, k) { const x = rgb(a), y = rgb(b); return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * k)).join(',')})`; }
function luma(hex) { const [r, g, b] = rgb(hex); return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255; }

/* ================================================================ canvases */
const views = {};
function view(id) {
  const cv = $(id), v = { cv, ctx: cv.getContext('2d'), w: 0, h: 0, dpr: 1, dirty: true };
  views[id] = v;
  return v;
}
const vMap = view('cv-map'), vTwin = view('cv-twin');
const ro = new ResizeObserver((es) => {
  for (const e of es) {
    const v = Object.values(views).find(x => x.cv === e.target);
    if (!v) continue;
    v.w = e.contentRect.width; v.h = e.contentRect.height; v.dpr = Math.min(2, window.devicePixelRatio || 1);
    v.cv.width = Math.max(1, Math.round(v.w * v.dpr)); v.cv.height = Math.max(1, Math.round(v.h * v.dpr));
    v.dirty = true;
  }
});
ro.observe(vMap.cv); ro.observe(vTwin.cv);
function repaintAll() { twinCache = null; for (const k in views) views[k].dirty = true; }

/* ================================================================ door 01: the AMR */
let links = null, fan = null, consoleUp = false;
// The room's real AMR (roomLive): the latest pose, and the one drawn, which
// eases toward it so a 1 Hz poll reads as motion, as the fan does.
let live = null, liveDisp = null;
function setLive(lv) {
  if (!!lv !== !!live) { twinCache = null; liveDisp = null; }  // the parked AMR comes and goes from the cache
  live = lv;
  vTwin.dirty = true;
}
let disp = null, target = null;                      // displayed and latest ray ranges

function paintConsole() {
  const st = consoleStatus(links && links.console);
  const d = doors.map;
  for (const s of ['live', 'offline', 'locked', 'checking', 'stopped']) d.classList.toggle(s, st.state === s);
  $('map-chip').querySelector('.txt').textContent = st.chip;
  $('map-sub').textContent = st.line;
  $('map-note').textContent = st.state === 'offline' ? 'AMR offline' : '';
  consoleUp = st.state === 'live' || st.state === 'stopped' || st.state === 'locked';
}

async function pollLinks() {
  try {
    const r = await fetch('/api/links', { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    links = await r.json();
    if (links.fan) fan = links.fan;
    setLive(roomLive(links, twinId));
    paintTwinPlate();
    M.setPorts({ console: links.console_port, twin: links.twin_port });
    paintLinks();
    const rays = fanRays(links.console && links.console.radar, fan);
    target = rays;
    if (!rays) disp = null;
    else if (!disp || disp.length !== rays.length) disp = rays.map(x => ({ ...x }));
  } catch (e) {
    links = null; target = null; disp = null;
    setLive(null);
  }
  paintConsole();
  vMap.dirty = true;
  if (jumpToMap && links && links.console && links.console.checked) {
    jumpToMap = false;
    if (consoleUp) location.replace(M.url('map'));
  }
  setTimeout(pollLinks, document.hidden ? 5000 : 1000);
}

function drawMap(now, dt) {
  const v = vMap, { ctx } = v, w = v.w, h = v.h;
  if (!w || !h) return;
  // Ease the drawn fan toward the latest ranges, so a 1 Hz feed reads as motion.
  let moving = false;
  if (disp && target) {
    const k = RM ? 1 : 1 - Math.exp(-dt * 5);
    for (let i = 0; i < disp.length; i++) {
      const d = target[i].r - disp[i].r;
      if (Math.abs(d) > 0.002) { disp[i].r += d * k; moving = true; } else disp[i].r = target[i].r;
      disp[i].valid = target[i].valid;
    }
  }
  if (!v.dirty && !moving) return;
  v.dirty = false;
  ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, css('--map-ground-0', '#f6f8fa')); g.addColorStop(1, css('--map-ground-2', '#e8ecf1'));
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  const lineRGB = css('--map-line-rgb', '23, 32, 43'), accRGB = css('--map-accent-rgb', '34, 179, 94');
  const nearRGB = css('--map-ray-near-rgb', '13, 110, 60'), dot = css('--map-ray-dot', '#0d6e3c');
  // The AMR sits low in the frame, nose up, so the open third of the door at
  // rest shows the AMR and the near field, and lifting the shutter shows the
  // rest of the fan. 3 m is the fan's clip range (sensor_fan, tank_runtime).
  // The sides may clip a 3 m ray at +/-75 deg; real rooms rarely give one, and
  // fitting the full width would shrink the near field the open strip shows.
  const cx = w / 2, cy = h * 0.84;
  const ppm = Math.max(8, Math.min((cy - 14) / 3.1, (w / 2 - 10) / 2.2));
  const off = fan ? fan.sensor_forward_offset_m : 0.0575;
  const sx = cx, sy = cy - off * ppm;
  const P = (a, r) => [sx - Math.sin(a) * r * ppm, sy - Math.cos(a) * r * ppm];
  // range rings and spokes, centred on the sensor because the rays are
  ctx.lineWidth = 1;
  for (let r = 1; r <= 3; r++) {
    ctx.beginPath(); ctx.arc(sx, sy, r * ppm, 0, 2 * Math.PI);
    ctx.strokeStyle = `rgba(${lineRGB}, ${r === 3 ? 0.16 : 0.1})`; ctx.stroke();
    const [lx, ly] = P(-Math.PI / 4, r);
    ctx.fillStyle = `rgba(${lineRGB}, .45)`; ctx.font = `500 10.5px ${css('--mono', 'monospace')}`;
    ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText(`${r} m`, lx + 4, ly - 2);
  }
  ctx.beginPath();
  for (let k = 0; k < 12; k++) { const a = k * Math.PI / 6, [ex, ey] = P(a, 3.15); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); }
  ctx.strokeStyle = `rgba(${lineRGB}, .05)`; ctx.stroke();
  if (fan) {
    ctx.beginPath(); ctx.arc(sx, sy, fan.dead_zone_m * ppm, 0, 2 * Math.PI);
    ctx.setLineDash([3, 4]); ctx.strokeStyle = `rgba(${lineRGB}, .22)`; ctx.stroke(); ctx.setLineDash([]);
  }
  if (disp && fan) {
    const half = (fan.rear_sector_deg || 16) * Math.PI / 360;
    // rear sectors: wedges, because each covers ~16 deg and a hairline would
    // claim a bearing the sensor never measured (CLAUDE.md 15.7)
    for (const ray of disp) {
      if (!ray.rear) continue;
      ctx.beginPath(); ctx.moveTo(sx, sy);
      const steps = 6;
      for (let s = 0; s <= steps; s++) { const [px, py] = P(ray.a - half + 2 * half * s / steps, ray.r); ctx.lineTo(px, py); }
      ctx.closePath();
      ctx.fillStyle = `rgba(${lineRGB}, ${ray.valid ? 0.04 : 0.015})`; ctx.fill();
      ctx.strokeStyle = `rgba(${lineRGB}, ${ray.valid ? 0.12 : 0.05})`; ctx.stroke();
    }
    const fanR = disp.filter(r => !r.rear);
    // GREEN ONLY WHERE SOMETHING WAS MEASURED (seenRange). The rays that
    // measured nothing are dashed and grey, as the AMR map draws them.
    ctx.beginPath(); ctx.moveTo(sx, sy);
    for (const ray of fanR) { const [px, py] = P(ray.a, seenRange(ray)); ctx.lineTo(px, py); }
    ctx.closePath();
    ctx.fillStyle = `rgba(${accRGB}, .13)`; ctx.fill();
    ctx.beginPath();
    for (const ray of fanR) { if (!ray.valid) continue; const [px, py] = P(ray.a, ray.r); ctx.moveTo(sx, sy); ctx.lineTo(px, py); }
    ctx.strokeStyle = `rgba(${nearRGB}, .16)`; ctx.stroke();
    ctx.beginPath();
    for (const ray of fanR) { if (ray.valid) continue; const [px, py] = P(ray.a, ray.r); ctx.moveTo(sx, sy); ctx.lineTo(px, py); }
    ctx.setLineDash([3, 4]); ctx.strokeStyle = `rgba(${lineRGB}, .2)`; ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath();
    let pen = false;
    for (const ray of fanR) {
      if (!ray.valid) { pen = false; continue; }
      const [px, py] = P(ray.a, ray.r);
      if (pen) ctx.lineTo(px, py); else ctx.moveTo(px, py);
      pen = true;
    }
    ctx.strokeStyle = `rgba(${accRGB}, .75)`; ctx.lineWidth = 1.5;
    if (night()) { ctx.shadowColor = `rgba(${accRGB}, .8)`; ctx.shadowBlur = 8; }
    ctx.stroke(); ctx.shadowBlur = 0; ctx.lineWidth = 1;
    ctx.fillStyle = dot;
    for (const ray of fanR) {
      if (!ray.valid || ray.r >= 2.98) continue;            // 3.0 m is the clip: nothing was hit
      const [px, py] = P(ray.a, ray.r); ctx.fillRect(px - 1.6, py - 1.6, 3.2, 3.2);
    }
  }
  // The AMR, nose up: body, tracks, and the LiDAR at the sensor.
  const amr = css('--map-amr-rgb', '29, 37, 48'), edge = css('--map-amr-edge', '#ffffff'), nose = css('--map-amr-nose', '#22b35e');
  const L = 0.3048 * ppm, W = 0.1905 * ppm, back = 0.0325 * ppm;
  ctx.save(); ctx.translate(cx, cy + back);
  ctx.fillStyle = `rgba(${amr}, ${consoleUp ? 1 : 0.35})`; ctx.strokeStyle = edge; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.roundRect ? ctx.roundRect(-W / 2, -L / 2, W, L, 3) : ctx.rect(-W / 2, -L / 2, W, L);
  ctx.fill(); ctx.stroke();
  ctx.restore();
  ctx.beginPath(); ctx.arc(sx, sy, Math.max(2.5, 0.028 * ppm), 0, 2 * Math.PI); ctx.fillStyle = nose; ctx.fill();
  // what it is doing, in the corner the shutter leaves open
  const radar = links && links.console && links.console.radar;
  if (radar && consoleUp) {
    ctx.fillStyle = `rgba(${lineRGB}, .6)`; ctx.font = `500 11px ${css('--mono', 'monospace')}`;
    ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    ctx.fillText(`${radar.v.toFixed(2)} m/s · ${radar.w.toFixed(2)} rad/s${links.console.lidar === false ? ' · no LiDAR' : ''}`, 12, h - 10);
  }
}

/* ================================================================ door 02: the twin */
const layouts = new Map();           // twin id -> layout
let twinId = M.twin(), tstate = null, stateKey = '', scene = null, twinCache = null, twinError = '';

function twinRow(id) { return M.twins().find(t => t.id === id) || M.twins()[0]; }
function paintTwinPlate() {
  const row = twinRow(twinId);
  $('twin-title').textContent = row.label;
  $('door-twin').setAttribute('aria-label', `Open the ${row.lower}`);
  const lay = layouts.get(twinId);
  $('twin-sub').textContent = twinError || (lay ? twinLine(kindOf(lay), tstate, live) : 'Loading');
  $('twin-note').textContent = row.label;
}

async function getJSON(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
async function loadTwin(id) {
  if (!layouts.has(id)) layouts.set(id, await getJSON(apiPrefix(id) + 'layout'));
  return layouts.get(id);
}
let stateTimer = 0;
async function pollState() {
  clearTimeout(stateTimer);
  const id = twinId;
  try {
    const lay = await loadTwin(id);
    const st = await getJSON(apiPrefix(id) + 'state');
    if (id !== twinId) return;                       // the twin changed while this was in flight
    twinError = '';
    const key = `${id}:${lay.digest}:${st.rev}:${st.amr && st.amr.online ? 1 : 0}`;
    tstate = st;
    if (key !== stateKey || !scene) { stateKey = key; scene = sceneOf(lay, st); twinCache = null; vTwin.dirty = true; }
  } catch (e) {
    if (id === twinId) twinError = 'The twin server is not answering';
  }
  if (id === twinId) paintTwinPlate();
  stateTimer = setTimeout(pollState, document.hidden ? 10000 : 3000);
}

/* Choosing a twin here changes door 02 and stays on the doors (theme.js's
 * `megatron:choose` is cancelable for exactly this). The door rolls down,
 * the new twin loads behind it, and it rolls back up. */
window.addEventListener('megatron:choose', (e) => e.preventDefault());
window.addEventListener('megatron:twin', (e) => swapTwin(e.detail.twin));
async function swapTwin(id) {
  if (id === twinId) return;
  const d = doors.twin;
  d.classList.add('swapping');
  const shut = new Promise(r => setTimeout(r, RM ? 0 : 300));
  twinId = id; tstate = null; scene = null; stateKey = ''; twinError = '';
  setLive(roomLive(links, id));
  paintLinks(); paintTwinPlate();
  await Promise.all([shut, pollState()]);
  if (twinId === id) d.classList.remove('swapping');
}
$('pick').addEventListener('click', (e) => {
  const b = e.currentTarget;
  if (b.getAttribute('aria-expanded') === 'true') M.closeTwinMenu(true); else M.openTwinMenu(b);
});

function cuboid(ctx, fit, p, col, line, lw) {
  const q = (a, b, c, d, fill) => {
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    if (line) { ctx.strokeStyle = line; ctx.lineWidth = lw; ctx.stroke(); }
  };
  const P = (x, y, z) => project(fit, x, y, z);
  q(P(p.x0, p.y0, p.z1), P(p.x1, p.y0, p.z1), P(p.x1, p.y1, p.z1), P(p.x0, p.y1, p.z1), shade(col, 0.1));
  q(P(p.x1, p.y0, p.z0), P(p.x1, p.y0, p.z1), P(p.x1, p.y1, p.z1), P(p.x1, p.y1, p.z0), shade(col, 0.2));
  q(P(p.x0, p.y1, p.z0), P(p.x1, p.y1, p.z0), P(p.x1, p.y1, p.z1), P(p.x0, p.y1, p.z1), col);
}
function quad(ctx, pts, fill, line, lw) {
  ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (line) { ctx.strokeStyle = line; ctx.lineWidth = lw; ctx.stroke(); }
}

function renderTwin(v) {
  const c = document.createElement('canvas');
  c.width = v.cv.width; c.height = v.cv.height;
  const ctx = c.getContext('2d'), T = tones(), w = v.w, h = v.h;
  ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  ctx.fillStyle = T.bg; ctx.fillRect(0, 0, w, h);
  if (!scene) return { c, fit: null };
  const S = scene, fit = fitIso(S, w, h, 14, 0.75), lw = T.line ? 0.6 : 0;
  const P = (x, y, z) => project(fit, x, y, z), m = S.margin;
  // the slab
  quad(ctx, [P(-m, 0, S.d + m), P(S.w + m, 0, S.d + m), P(S.w + m, -0.3, S.d + m), P(-m, -0.3, S.d + m)], T.slabL, T.line, lw);
  quad(ctx, [P(S.w + m, 0, -m), P(S.w + m, 0, S.d + m), P(S.w + m, -0.3, S.d + m), P(S.w + m, -0.3, -m)], T.slabR, T.line, lw);
  quad(ctx, [P(-m, 0, -m), P(S.w + m, 0, -m), P(S.w + m, 0, S.d + m), P(-m, 0, S.d + m)], T.slabTop, T.line, lw);
  // zones, with their names painted on the floor
  const font = css('--sans', 'sans-serif');
  for (const z of S.zones) {
    const q = z.tape ? 0 : Math.min(0.14, 0.01 * Math.max(S.w, S.d));
    const corners = [P(z.x0 + q, 0, z.z0 + q), P(z.x1 - q, 0, z.z0 + q), P(z.x1 - q, 0, z.z1 - q), P(z.x0 + q, 0, z.z1 - q)];
    const fill = z.tape ? mix(z.color, T.slabTop, 0.5) : mix(z.color, T.slabTop, T.zoneMix);
    quad(ctx, corners, fill, z.tape ? null : T.line, lw);
    if (z.tape) {
      ctx.setLineDash([4, 4]); quad(ctx, corners, null, T.tape, 2);
      ctx.lineDashOffset = 4; quad(ctx, corners, null, night() ? '#0b131b' : '#1d2530', 2);
      ctx.setLineDash([]); ctx.lineDashOffset = 0;
    }
    const hm = Math.max(0.1, Math.min(1.1, 0.28 * Math.min(z.x1 - z.x0, z.z1 - z.z0)));
    if (!z.at || hm * fit.sc < 7) continue;
    const [px, py] = P(z.at[0], 0, z.at[1]), k = fit.sc * hm / 100;
    const C30 = Math.cos(Math.PI / 6);
    ctx.setTransform(v.dpr * C30 * k, v.dpr * 0.5 * k, -v.dpr * C30 * k, v.dpr * 0.5 * k, v.dpr * px, v.dpr * py);
    ctx.font = `800 100px ${font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = z.tape ? T.tapeInk : (night() ? 'rgba(220, 230, 239, .55)' : (luma(z.color) > 0.72 ? 'rgba(29, 37, 48, .55)' : '#ffffff'));
    ctx.fillText(z.label, 0, 0);
    ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  }
  // the dock
  if (S.dock) {
    const r = S.amr.l * 0.8;
    quad(ctx, [P(S.dock.x - r, 0.005, S.dock.z - r), P(S.dock.x + r, 0.005, S.dock.z - r), P(S.dock.x + r, 0.005, S.dock.z + r), P(S.dock.x - r, 0.005, S.dock.z + r)],
      mix(T.dock, T.slabTop, 0.55), null, 0);
  }
  // the two walls that stand (x = 0 and z = 0), and the doors in them
  const t = S.wallT, H = S.wallH, wall = T.wall;
  cuboid(ctx, fit, { x0: -t, x1: S.w, y0: 0, y1: H, z0: -t, z1: 0 }, wall, T.line, lw);
  cuboid(ctx, fit, { x0: -t, x1: 0, y0: 0, y1: H, z0: 0, z1: S.d }, wall, T.line, lw);
  quad(ctx, [P(-t, H, -t), P(S.w, H, -t), P(S.w, H, 0), P(-t, H, 0)], T.wallTop, T.line, lw);
  quad(ctx, [P(-t, H, 0), P(0, H, 0), P(0, H, S.d), P(-t, H, S.d)], T.wallTop, T.line, lw);
  if (!S.office && fit.sc > 7) {
    ctx.strokeStyle = T.rib; ctx.lineWidth = Math.max(0.6, 0.05 * fit.sc); ctx.beginPath();
    for (let x = 0.6; x < S.w; x += 1.05) { const a = P(x, 0.1, 0.01), b = P(x, H - 0.1, 0.01); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }
    for (let z = 0.6; z < S.d; z += 1.05) { const a = P(0.01, 0.1, z), b = P(0.01, H - 0.1, z); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }
    ctx.stroke();
  }
  const lay = layouts.get(twinId);
  for (const d of (lay && lay.doors) || []) {
    const dh = Math.min(d.height || 3.2, H * 0.8);
    if (d.wall === 'west') quad(ctx, [P(0.02, 0, d.from), P(0.02, 0, d.to), P(0.02, dh, d.to), P(0.02, dh, d.from)], T.door, T.line, lw);
    else if (d.wall === 'north') quad(ctx, [P(d.from, 0, 0.02), P(d.to, 0, 0.02), P(d.to, dh, 0.02), P(d.from, dh, 0.02)], T.door, T.line, lw);
  }
  // everything on the floor, far to near, with the AMR parked at its dock
  // unless the real one is being drawn where it is (drawTwin)
  const prims = S.prims.slice();
  if (S.dock && !live) {
    const along = Math.round(((S.dock.heading_deg || 0) % 180 + 180) % 180) === 90 ? 'z' : 'x';
    const hl = (along === 'x' ? S.amr.l : S.amr.w) / 2, hz = (along === 'x' ? S.amr.w : S.amr.l) / 2, x = S.dock.x, z = S.dock.z;
    prims.push({ x0: x - hl, x1: x + hl, y0: 0.04 * S.amr.h, y1: S.amr.h, z0: z - hz, z1: z + hz, tone: 'amr' });
    const ms = 0.05 * S.amr.l / 0.96;
    prims.push({ x0: x - ms, x1: x + ms, y0: S.amr.h, y1: S.amr.h * 2.2, z0: z - ms, z1: z + ms, tone: 'mast' });
  }
  for (const p of paintOrder(prims)) {
    const col = T[p.tone] || T.fixture;
    cuboid(ctx, fit, p, col, p.tone === 'amr' ? T.amrLine : T.line, p.tone === 'amr' ? Math.max(0.6, lw) : lw);
    if (p.tone === 'box-ver' && T.lid && fit.sc > 5) {
      const cx = (p.x0 + p.x1) / 2, cz = (p.z0 + p.z1) / 2, hx = (p.x1 - p.x0) * 0.22, hz = (p.z1 - p.z0) * 0.22;
      quad(ctx, [P(cx - hx, p.y1 + 0.001, cz - hz), P(cx + hx, p.y1 + 0.001, cz - hz), P(cx + hx, p.y1 + 0.001, cz + hz), P(cx - hx, p.y1 + 0.001, cz + hz)], T.lid, null, 0);
    }
  }
  // the two front walls, low, so they frame the floor without hiding it
  const fh = Math.min(0.32, H * 0.3);
  cuboid(ctx, fit, { x0: -t, x1: S.w + t, y0: 0, y1: fh, z0: S.d, z1: S.d + t }, wall, T.line, lw);
  cuboid(ctx, fit, { x0: S.w, x1: S.w + t, y0: 0, y1: fh, z0: -t, z1: S.d }, wall, T.line, lw);
  return { c, fit };
}

function drawTwin(now, dt) {
  const v = vTwin, { ctx } = v;
  if (!v.w || !v.h) return;
  const online = !!(tstate && tstate.amr && tstate.amr.online);
  let moving = false;
  if (live) {
    if (!liveDisp) liveDisp = { ...live };
    const k = RM ? 1 : 1 - Math.exp(-dt * 4);
    const dx = live.x - liveDisp.x, dz = live.z - liveDisp.z;
    let dy = live.yaw - liveDisp.yaw;
    dy = Math.atan2(Math.sin(dy), Math.cos(dy));
    if (Math.hypot(dx, dz) > 0.002 || Math.abs(dy) > 0.002) {
      liveDisp.x += dx * k; liveDisp.z += dz * k; liveDisp.yaw += dy * k; moving = true;
    }
  }
  const breathing = !RM && (live ? live.fresh : online);
  if (!v.dirty && !moving && !breathing) return;
  v.dirty = false;
  if (!twinCache || twinCache.c.width !== v.cv.width || twinCache.c.height !== v.cv.height) twinCache = renderTwin(v);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(twinCache.c, 0, 0);
  // The room's real AMR, where it is: its footprint on the floor, its top, and
  // a nose. Drawn over the cached scene, so it can move without a re-render.
  if (live && liveDisp && scene && twinCache.fit) {
    ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
    const T = tones(), fit = twinCache.fit, a = scene.amr;
    const top = amrFootprint(liveDisp.x, liveDisp.z, liveDisp.yaw, a.l, a.w).map(([x, z]) => project(fit, x, a.h, z));
    ctx.globalAlpha = live.fresh ? 1 : 0.45;
    ctx.beginPath(); top.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath();
    ctx.fillStyle = T.amr; ctx.fill(); ctx.strokeStyle = T.amrLine; ctx.lineWidth = 1; ctx.stroke();
    const nose = project(fit, liveDisp.x + Math.cos(liveDisp.yaw) * a.l * 0.42, a.h, liveDisp.z - Math.sin(liveDisp.yaw) * a.l * 0.42);
    ctx.beginPath(); ctx.arc(nose[0], nose[1], Math.max(1.5, 0.12 * a.l * fit.sc), 0, 2 * Math.PI);
    ctx.fillStyle = `rgb(${T.ring})`; ctx.fill();
    ctx.globalAlpha = 1;
  }
  // An AMR that is sending heartbeats, or a live one, gets a ring that
  // breathes, as on the twin pages.
  const at = live && liveDisp ? liveDisp : (scene && scene.dock);
  if (breathing && at && twinCache.fit) {
    ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
    const T = tones(), [rx, ry] = project(twinCache.fit, at.x, 0, at.z);
    const r = scene.amr.l * (1 + 0.12 * Math.sin(now / 220)) * twinCache.fit.sc;
    ctx.beginPath(); ctx.ellipse(rx, ry, r * Math.SQRT2 * 0.866, r * Math.SQRT2 * 0.5, 0, 0, 2 * Math.PI);
    ctx.strokeStyle = `rgba(${T.ring}, .7)`; ctx.lineWidth = 2; ctx.stroke();
  }
}

/* ================================================================ the loop */
let last = performance.now();
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (document.hidden) return;
  drawMap(now, dt);
  drawTwin(now, dt);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden) { vMap.dirty = true; vTwin.dirty = true; } });
if (document.fonts && document.fonts.ready) document.fonts.ready.then(repaintAll);

paintLinks();
paintConsole();
paintTwinPlate();
pollLinks();
pollState();
requestAnimationFrame(frame);
