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
  cloud: null,          // the LiDAR's own 3-D map; see section 3b
  cloudStat: null,      // the ROBOT's CloudMap counters, off the state channel
  cloudHist: [],        // {t, vox, scans} ring, for rates. See updateCloudLive
  viewMode: 'map',      // 'map' | 'cloud'
  pending: null,        // a clicked goal, awaiting GO
  fence: null,          // {mode:'circle'|'polygon', ...} while drawing
  // Cropping the point cloud. `list` is the ROBOT's cut list, echoed in every
  // cloud frame header, never accumulated here - the robot owns it, and a
  // second console must not show a room it thinks is uncropped.
  crop: { on: false, rect: null, pending: null, list: [] },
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
  // The cloud panel's text depends on whether there is a robot at all, and
  // "no points yet" is a very different sentence when nothing is connected.
  updateCloudHint();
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
  applyCloudCaps();
  $('build-hint').textContent =
    `protocol ${msg.protocol}, state ${msg.state_hz} Hz, map ${msg.map_hz} Hz` +
    (S.caps.n_rays ? `, ${S.caps.n_rays} rays to ${S.caps.ray_max_m} m` : '');
  refreshSpeedHint();
}

function onState(msg) {
  S.state = msg;
  S.lastFrame = performance.now();
  // The cloud's own counters ride the STATE channel, not the map channel,
  // because a cloud with nothing new sends no map frames at all. See the
  // note beside snap["cloud"] in control_node_v3._publish.
  if (msg.cloud !== undefined) noteCloudStat(msg.cloud);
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

  // Which CODEC? Three layers ride this one channel and two of them are
  // run-length-encoded grids; the third is a voxel cloud, which is neither a
  // grid nor whole - it arrives as a tail. Dispatch on what the header SAYS
  // it is rather than on which layer it claims to be, so a new layer in a
  // known format needs nothing here.
  if (header.encoding === 'vox16') {
    onCloudFrame(header, new Uint8Array(buf, 8 + hlen));
    return;
  }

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

/* ----------------------------------------------------------------- 3b */

/* THE LIDAR'S OWN MAP.
 *
 * The two grid layers above are the tank's OPINIONS: the planner map is where
 * it believes it may drive, the observation grid is what its rays read right
 * now. Both are 2-D, both keep only the 0.07-0.35 m band, and both throw away
 * the floor, the ceiling, the tops of the tables and everything above knee
 * height - which is right for a policy and useless for a person, because that
 * discarded majority is exactly what makes a room legible.
 *
 * This layer is the raw thing: every return the LiDAR has made, at every
 * height, voxelised and kept. It is what rviz shows. NOTHING STEERS ON IT,
 * and the console says so, because a view that looks authoritative and is not
 * consulted by the robot is a good way to misread a drive.
 *
 * THE WIRE FORMAT IS APPEND-ONLY. A published voxel is never unpublished, so
 * each frame carries `base` - the ordinal of its first voxel - and the client
 * writes it at that offset in one pre-allocated GPU buffer. Two consequences
 * worth knowing: a repeated frame overwrites its own slots rather than
 * duplicating them, and the browser never needs a CPU copy of a quarter of a
 * million points. `epoch` changes when the robot forgets the cloud, and that
 * is the only thing that ever invalidates what is already drawn.
 *
 * cloud_map.decode_vox16 in python is the same decoder; tests/test_frontend.py
 * checks the two against each other, for the reason the RLE pair is checked -
 * one binary format with two implementations is the pairing that silently
 * draws a plausible room that is not the room. */

const cloudCanvas = $('cloud-canvas');

const CLOUD_DEFAULTS = { voxel_m: 0.04, max_voxels: 400000, z_max_m: 4.0 };

function newCloudState() {
  return {
    res: CLOUD_DEFAULTS.voxel_m,
    n: 0,              // voxels drawn, i.e. the high-water ordinal
    total: 0,          // what the robot says it has
    epoch: -1,
    dropped: 0,
    full: false,
    over: 0,           // voxels past the GPU buffer, so it can be said out loud
    z0: Infinity, z1: -Infinity,
    x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity,
    last: null,        // most recent decoded batch: tests, and debugging
  };
}

/* int16 voxel indices -> world metres, at the CENTRE of each voxel. The +0.5
 * is the whole of the contract with python's decode_vox16; dropping it draws
 * the room half a voxel south-west of where it is and looks entirely fine. */
function decodeVox16(header, body) {
  const n = header.count | 0;
  const res = header.res;
  const out = new Float32Array(n * 3);
  const dv = new DataView(body.buffer, body.byteOffset, body.byteLength);
  const want = n * 6;
  const have = Math.min(want, body.byteLength);
  for (let b = 0, o = 0; b + 6 <= have; b += 6, o += 3) {
    out[o] = (dv.getInt16(b, true) + 0.5) * res;
    out[o + 1] = (dv.getInt16(b + 2, true) + 0.5) * res;
    out[o + 2] = (dv.getInt16(b + 4, true) + 0.5) * res;
  }
  return out;
}

function onCloudFrame(header, body) {
  let c = S.cloud;
  // Start over, in place. NOT by re-entering this function: `header.reset` is
  // still true on the way back in, so that recurses until the stack goes -
  // and the frame that sets it is the one the robot sends after "Forget the
  // cloud", which is the likeliest button on the panel.
  if (!c || header.reset || header.epoch !== c.epoch) {
    c = S.cloud = newCloudState();
    c.epoch = header.epoch;
    glResetCloud();
  }
  c.res = header.res;
  c.total = header.total | 0;
  // The cut list is the ROBOT's, on every frame, so a console that did not
  // make the crop still knows the room is cropped.
  cropSetList(header.cuts);
  c.dropped = header.dropped | 0;
  c.full = !!header.full;

  const pts = decodeVox16(header, body);
  c.last = pts;
  for (let i = 0; i < pts.length; i += 3) {
    const x = pts[i], y = pts[i + 1], z = pts[i + 2];
    if (x < c.x0) c.x0 = x;
    if (x > c.x1) c.x1 = x;
    if (y < c.y0) c.y0 = y;
    if (y > c.y1) c.y1 = y;
    if (z < c.z0) c.z0 = z;
    if (z > c.z1) c.z1 = z;
  }
  // `base`, not `+= count`. The robot owns the ordinal; taking its word for
  // it means a resend lands on its own slots instead of being appended twice.
  const base = header.base | 0;
  const written = glUploadCloud(base, pts);
  c.over += (header.count | 0) - written;
  c.n = Math.max(c.n, base + written);
  updateCloudHint();
}

function cloudMax() {
  const cc = S.caps.cloud || {};
  return cc.max_voxels || CLOUD_DEFAULTS.max_voxels;
}

function updateCloudHint() {
  const c = S.cloud;
  const cc = S.caps.cloud || {};
  const bar = $('cloud-count');
  if (cc.enabled === false) {
    $('cloudmap-hint').textContent =
      'The robot is building no point cloud (--no-cloud). Nothing to show.';
    bar.textContent = 'cloud off';
    return;
  }
  if (!c || !c.n) {
    // NOT the same sentence when there is nothing on the other end. "No
    // points yet" reads as a robot that is looking and has not found any,
    // which is a sensing problem; a page served without a backend has no
    // robot to be reporting on.
    $('cloudmap-hint').textContent = S.connected
      ? 'No points yet. The cloud fills in as the LiDAR sweeps the room.'
      : 'Not connected to a robot, so there is nothing to show here.';
    bar.textContent = S.connected ? 'no points' : 'offline';
    return;
  }
  $('cloud-z0').textContent = c.z0.toFixed(2) + ' m';
  $('cloud-z1').textContent = c.z1.toFixed(2) + ' m';
  const bits = [`${c.n.toLocaleString()} points at ${Math.round(c.res * 100)} cm`,
                `${(c.z1 - c.z0).toFixed(1)} m tall`];
  if (c.dropped) bits.push(`${c.dropped.toLocaleString()} dropped - the robot's cap is full`);
  if (c.over) bits.push(`${c.over.toLocaleString()} past this browser's buffer`);
  $('cloudmap-hint').textContent = bits.join(', ') + '.';
  bar.textContent = `${c.n.toLocaleString()} pts`;
}

/* -- cloud liveness -------------------------------------------------------
 *
 * WHY THIS IS NOT JUST "did a map frame arrive". `CloudMap.delta` returns
 * None once a client has seen every voxel, so a cloud that has stopped
 * GROWING sends nothing - and on the wire that is byte-identical to a dead
 * link, a crashed worker, or a LiDAR that stopped publishing. Those need
 * four different responses from an operator and they looked identical.
 *
 * The robot's counters ride the state channel at STATE_HZ regardless, so
 * `scans` ticking is positive proof it is still folding scans even while the
 * voxel count stands still. The pair names the fault:
 *
 *    scans ticking, vox growing   LIVE
 *    scans ticking, vox static    live, nothing new in view
 *    full                         FULL - it will never publish again
 *    scans static                 STALLED - worker or LiDAR stopped
 *    no state at all              offline
 */
const CLOUD_HIST_MS = 3000;

function noteCloudStat(cs) {
  S.cloudStat = cs;
  if (!cs) { S.cloudHist.length = 0; return; }
  const now = performance.now();
  S.cloudHist.push({ t: now, vox: cs.vox | 0, scans: cs.scans | 0 });
  while (S.cloudHist.length > 1 && now - S.cloudHist[0].t > CLOUD_HIST_MS) {
    S.cloudHist.shift();
  }
}

function cloudRates() {
  const h = S.cloudHist;
  if (h.length < 2) return null;
  const a = h[0], b = h[h.length - 1];
  const dt = (b.t - a.t) / 1000;
  if (dt <= 0.2) return null;
  return { pts: (b.vox - a.vox) / dt, scans: (b.scans - a.scans) / dt };
}

function updateCloudLive() {
  const el = $('cloud-live'), txt = $('cloud-live-txt');
  if (!el || !txt) return;
  const set = (cls, label, title) => {
    el.className = 'chip flat live ' + cls + (el.classList.contains('beat') ? ' beat' : '');
    txt.textContent = label;
    el.title = title || '';
  };
  const stale = !S.lastFrame || (performance.now() - S.lastFrame) > 2000;
  if (!S.connected || stale) {
    el.classList.remove('beat');
    set('live-bad', 'offline', 'No state from the robot for over 2 s.');
    return;
  }
  const cs = S.cloudStat;
  if (!cs) {
    el.classList.remove('beat');
    set('live-idle', 'cloud off', 'The robot is building no point cloud (--no-cloud).');
    return;
  }
  const r = cloudRates();
  // The dot blinks in step with the scan counter, so liveness reads without
  // reading. A counter that has stopped simply stops blinking.
  if (r && r.scans > 0.2) {
    el.classList.toggle('beat');
  } else {
    el.classList.remove('beat');
  }
  if (cs.full) {
    set('live-bad', 'FULL - frozen',
        'The cloud hit its ' + (cs.cap || 0).toLocaleString() + ' voxel cap. It is '
        + 'append-only and evicts nothing, so NOTHING new will ever be published. '
        + (cs.drop || 0).toLocaleString() + ' voxels discarded so far.');
    return;
  }
  if (!r) { set('live-idle', 'live', 'Waiting for a second sample.'); return; }
  if (r.scans < 0.2) {
    set('live-bad', 'STALLED',
        'The robot has folded no scan for ' + (CLOUD_HIST_MS / 1000) + ' s. The LiDAR '
        + 'or the cloud worker has stopped; the map on screen is not current.');
    return;
  }
  if (cs.sdrop) {
    set('live-warn', Math.round(r.pts) + ' pts/s',
        cs.sdrop.toLocaleString() + ' scans dropped: the cloud worker is not keeping '
        + 'up with the LiDAR, so the map is built from only some of the scans.');
    return;
  }
  const pct = cs.cap ? Math.round(100 * cs.vox / cs.cap) : 0;
  if (pct >= 90) {
    set('live-warn', '+' + Math.round(r.pts) + ' pts/s',
        pct + '% of the ' + cs.cap.toLocaleString() + ' voxel cap. At 100% the cloud '
        + 'stops publishing new geometry permanently.');
    return;
  }
  set(r.pts > 1 ? 'live-ok' : 'live-idle',
      r.pts > 1 ? '+' + Math.round(r.pts) + ' pts/s' : 'live, nothing new',
      r.scans.toFixed(1) + ' scans/s folded, ' + cs.vox.toLocaleString() + ' voxels ('
      + pct + '% of cap).');
}

// 4 Hz, not per animation frame: this writes text into the DOM and the answer
// cannot change faster than the state channel delivers it (STATE_HZ 10).
setInterval(updateCloudLive, 250);

/* -- the camera ---------------------------------------------------------
 *
 * One orbit camera, and it is deliberately UNCONSTRAINED: pitch runs all the
 * way over the top, roll is available, and the target is free in all three
 * axes. An operator reading a room off a sparse cloud has to be able to put
 * their eye anywhere, and every limit this camera used to carry was there to
 * work around one arithmetic weakness rather than to protect anything.
 *
 * THE WEAKNESS WAS THE UP VECTOR, and it is now gone. The old camera stopped
 * at 89 degrees of pitch because it asked m4LookAt to build its basis from
 * world +Z, which degenerates when the view direction IS world +Z. `camBasis`
 * builds the basis from the ORBIT ANGLES instead: the horizontal right vector
 * depends on yaw alone, so it is well defined at every pitch including
 * straight down and straight up, and the pitch can simply wrap.
 *
 * `pitch` at +pi/2 is looking straight down, and the Top preset still gives
 * the same x-right, y-up orientation as the 2-D map, so switching views does
 * not rotate the room under the operator. */

const PITCH_TOP = Math.PI / 2;         // straight down. No longer a LIMIT.
const CAM_DIST_MIN = 0.02;             // 2 cm: inside a voxel, which is as
const CAM_DIST_MAX = 500;              // close as "no limit" can mean here

const cam = {
  tx: 0, ty: 0, tz: 0.45,
  dist: 8, yaw: -Math.PI / 2, pitch: 0.62,
  roll: 0,              // radians. Ctrl-drag, or a two-finger twist.
  fov: 52 * Math.PI / 180,
  follow: true,
  placed: false,        // has the view been framed on the room yet
  ceil: CLOUD_DEFAULTS.z_max_m,
  ceilTouched: false,   // has the operator moved the ceiling slider
  size: 4,
  flat: 0,
};

/* The one place the camera's orientation is defined. Everything that needs a
 * direction - the matrix, the tap-to-goal ray, the crop planes - reads it
 * from here, because a second derivation of this basis is how an overlay ends
 * up drawn somewhere the points are not. */
function camBasis() {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const eye = [cam.tx + cam.dist * cp * cy,
               cam.ty + cam.dist * cp * sy,
               cam.tz + cam.dist * sp];
  const f = [-cp * cy, -cp * sy, -sp];            // eye -> target, unit
  let r = [-sy, cy, 0];                           // yaw alone: never degenerate
  let u = [r[1] * f[2] - r[2] * f[1],             // right x forward
           r[2] * f[0] - r[0] * f[2],
           r[0] * f[1] - r[1] * f[0]];
  if (cam.roll) {
    const cr = Math.cos(cam.roll), sr = Math.sin(cam.roll);
    const r2 = [r[0] * cr + u[0] * sr, r[1] * cr + u[1] * sr, r[2] * cr + u[2] * sr];
    const u2 = [u[0] * cr - r[0] * sr, u[1] * cr - r[1] * sr, u[2] * cr - r[2] * sr];
    r = r2; u = u2;
  }
  return { eye, f, r, u };
}

function camEye() { return camBasis().eye; }

function m4Perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0,
                           0, f, 0, 0,
                           0, 0, (far + near) * nf, -1,
                           0, 0, 2 * far * near * nf, 0]);
}

function m4LookAt(eye, tgt, up) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz,
      xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1]);
}

function m4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1]
                   + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

/* NEAR AND FAR SCALE WITH THE ORBIT DISTANCE, and they have to: a fixed
 * 0.05 m near plane clips the whole room away once the camera is 2 cm from a
 * voxel, and a fixed 200 m far plane throws the room away when it is 300 m
 * out. Both are ends of the range this camera now reaches. The ratio stays
 * around 4000:1 at every distance, which is what the depth buffer wants. */
function camMVP() {
  const b = camBasis();
  const near = clamp(cam.dist * 0.01, 0.004, 1.0);
  const far = cam.dist * 20 + 200;
  const proj = m4Perspective(cam.fov, Math.max(W, 1) / Math.max(H, 1),
                             near, far);
  // The basis's own up, not world +Z, so a rolled camera rolls and a camera
  // looking straight down still has a defined right vector.
  return m4Mul(proj, m4LookAt(b.eye, [cam.tx, cam.ty, cam.tz], b.u));
}

/* World point -> screen pixels, or null if it is behind the camera. Every
 * overlay in the cloud view goes through this, so the tank, the route and the
 * points cannot disagree about where anything is. */
function project(mvp, x, y, z) {
  const w = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  if (w <= 1e-4) return null;
  const cx = (mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12]) / w;
  const cy = (mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13]) / w;
  return { x: (cx * 0.5 + 0.5) * W, y: (0.5 - cy * 0.5) * H, w: w };
}

/* Screen pixel -> a ray direction out of the eye, in world metres. NOT
 * normalised: its component along forward is exactly 1, which is what makes
 * "how far along the view axis" the same number as "how far from the target
 * plane" in camZoom below.
 *
 * This is the inverse of `project` and the two must stay each other's
 * inverse. Built from `camBasis` rather than by inverting the matrix - fewer
 * places for a transpose to hide - and it is the ONE ray function: tap to
 * goal, cursor-anchored zoom and the crop planes all call it, so none of them
 * can develop its own idea of which way the camera is looking. */
function screenRay(b, sx, sy) {
  const ndcx = (2 * sx / Math.max(W, 1)) - 1;
  const ndcy = 1 - (2 * sy / Math.max(H, 1));
  const th = Math.tan(cam.fov / 2), aspect = Math.max(W, 1) / Math.max(H, 1);
  const kx = ndcx * th * aspect, ky = ndcy * th;
  return [b.f[0] + kx * b.r[0] + ky * b.u[0],
          b.f[1] + kx * b.r[1] + ky * b.u[1],
          b.f[2] + kx * b.r[2] + ky * b.u[2]];
}

/* Screen pixel -> the point on the FLOOR under it, or null when the ray never
 * reaches z = 0. From under the floor, or with the camera rolled, or looking
 * up at the ceiling, that ray legitimately misses - all three are reachable
 * now - and a miss is not a goal. */
function unprojectToFloor(sx, sy) {
  const b = camBasis();
  const d = screenRay(b, sx, sy);
  if (Math.abs(d[2]) < 1e-6) return null;
  const t = -b.eye[2] / d[2];
  if (t <= 0 || t > 400) return null;
  return { x: b.eye[0] + t * d[0], y: b.eye[1] + t * d[1] };
}

/* -- WebGL --------------------------------------------------------------
 *
 * Raw GL, no library, same rule as the rest of this page: the Jetson serves
 * these files from python's own http.server and there is nothing to build.
 * A quarter of a million points is precisely what gl.POINTS is for; the same
 * loop on the 2-D canvas is a per-point fillRect and a phone would not hold
 * 30 fps. If the context cannot be created the view says so in words rather
 * than showing an empty black rectangle. */

const CLOUD_VS = `
attribute vec3 aPos;
uniform mat4 uMVP;
uniform float uSize;
uniform float uZLo;
uniform float uZSpan;
uniform float uCeil;
varying float vT;
void main() {
  if (aPos.z > uCeil) {                 // clipped away, cheaply
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vT = 0.0;
    return;
  }
  vec4 p = uMVP * vec4(aPos, 1.0);
  gl_Position = p;
  gl_PointSize = clamp(uSize / max(p.w, 0.08), 1.0, 18.0);
  vT = clamp((aPos.z - uZLo) / max(uZSpan, 0.001), 0.0, 1.0);
}`;

/* Height ramp: deep blue at the floor through cyan and green to a warm top.
 * It is the same idea as rviz's axis colouring and it is what makes a flat
 * grey wall of points read as a room. `uFlat` blends it out for anyone who
 * would rather see one colour. */
const CLOUD_FS = `
precision mediump float;
varying float vT;
uniform float uFlat;
vec3 ramp(float t) {
  vec3 a = vec3(0.18, 0.33, 0.62);
  vec3 b = vec3(0.24, 0.72, 0.85);
  vec3 c = vec3(0.42, 0.86, 0.58);
  vec3 d = vec3(0.95, 0.82, 0.44);
  vec3 e = vec3(0.93, 0.55, 0.42);
  if (t < 0.25) return mix(a, b, t / 0.25);
  if (t < 0.50) return mix(b, c, (t - 0.25) / 0.25);
  if (t < 0.75) return mix(c, d, (t - 0.50) / 0.25);
  return mix(d, e, (t - 0.75) / 0.25);
}
void main() {
  vec2 q = gl_PointCoord - vec2(0.5);
  if (dot(q, q) > 0.25) discard;        // round points, not squares
  vec3 col = mix(ramp(vT), vec3(0.66, 0.74, 0.88), uFlat);
  gl_FragColor = vec4(col, 1.0);
}`;

let gl = null, glProg = null, glBuf = null, glCap = 0, glFailed = '';
const glLoc = {};

function initGL() {
  if (gl || glFailed) return !!gl;
  if (!cloudCanvas || !cloudCanvas.getContext) { glFailed = 'no canvas'; return false; }
  try {
    gl = cloudCanvas.getContext('webgl', { antialias: true, alpha: false,
                                           depth: true });
  } catch (err) { gl = null; }
  if (!gl) { glFailed = 'this browser would not give us a WebGL context'; return false; }
  const vs = glShader(gl.VERTEX_SHADER, CLOUD_VS);
  const fs = glShader(gl.FRAGMENT_SHADER, CLOUD_FS);
  if (!vs || !fs) { gl = null; glFailed = 'the point shader would not compile'; return false; }
  glProg = gl.createProgram();
  gl.attachShader(glProg, vs);
  gl.attachShader(glProg, fs);
  gl.bindAttribLocation(glProg, 0, 'aPos');
  gl.linkProgram(glProg);
  if (!gl.getProgramParameter(glProg, gl.LINK_STATUS)) {
    glFailed = 'the point shader would not link';
    gl = null;
    return false;
  }
  ['uMVP', 'uSize', 'uZLo', 'uZSpan', 'uCeil', 'uFlat'].forEach((k) => {
    glLoc[k] = gl.getUniformLocation(glProg, k);
  });
  // ONE buffer, allocated for the robot's whole cap, because the wire format
  // addresses voxels by ordinal. Growing it later would mean either keeping a
  // CPU copy of every point or losing the ones already uploaded.
  glCap = cloudMax();
  glBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, glBuf);
  gl.bufferData(gl.ARRAY_BUFFER, glCap * 12, gl.DYNAMIC_DRAW);
  gl.enable(gl.DEPTH_TEST);
  return true;
}

function glShader(kind, src) {
  const s = gl.createShader(kind);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.error('cloud shader:', gl.getShaderInfoLog(s));
    return null;
  }
  return s;
}

/* Returns how many points actually landed, which is not always what was
 * offered: a browser buffer smaller than the robot's cap has to say so rather
 * than silently drawing three quarters of a room. */
function glUploadCloud(base, pts) {
  const count = pts.length / 3;
  if (!gl && !initGL()) return count;      // no GL: nothing to upload, and the
                                           // decode still ran, so the counters
                                           // and the tests stay honest
  if (base >= glCap) return 0;
  const n = Math.min(count, glCap - base);
  const view = n === count ? pts : pts.subarray(0, n * 3);
  gl.bindBuffer(gl.ARRAY_BUFFER, glBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, base * 12, view);
  return n;
}

function glResetCloud() {
  if (gl && glBuf) {
    gl.bindBuffer(gl.ARRAY_BUFFER, glBuf);
    gl.bufferData(gl.ARRAY_BUFFER, glCap * 12, gl.DYNAMIC_DRAW);
  }
}

/* The GL clear colour, read from the stylesheet's own --bg rather than typed
 * here. A second copy of a colour is the mildest form of the failure
 * CLAUDE.md 12.2 generalises, and it shows up as a seam down the edge of the
 * canvas the day someone restyles the page. */
let glBg = null;

function glClear() {
  if (glBg) return glBg;
  let hex = '';
  try {
    hex = getComputedStyle(document.documentElement)
      .getPropertyValue('--bg').trim();
  } catch (err) { hex = ''; }
  const m = /^#([0-9a-f]{6})$/i.exec(hex);
  glBg = m
    ? [parseInt(m[1].slice(0, 2), 16) / 255,
       parseInt(m[1].slice(2, 4), 16) / 255,
       parseInt(m[1].slice(4, 6), 16) / 255, 1.0]
    : [0.09, 0.106, 0.133, 1.0];
  return glBg;
}

function drawCloudGL(mvp) {
  if (!gl && !initGL()) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  gl.viewport(0, 0, cloudCanvas.width, cloudCanvas.height);
  gl.clearColor(...glClear());
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const c = S.cloud;
  if (!c || !c.n) return;
  const lo = Number.isFinite(c.z0) ? c.z0 : 0;
  const hi = Number.isFinite(c.z1) ? c.z1 : 2.5;
  gl.useProgram(glProg);
  gl.uniformMatrix4fv(glLoc.uMVP, false, mvp);
  gl.uniform1f(glLoc.uSize, cam.size * dpr * 0.9);
  gl.uniform1f(glLoc.uZLo, lo);
  gl.uniform1f(glLoc.uZSpan, Math.max(0.2, hi - lo));
  gl.uniform1f(glLoc.uCeil, cam.ceil);
  gl.uniform1f(glLoc.uFlat, cam.flat);
  gl.bindBuffer(gl.ARRAY_BUFFER, glBuf);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.POINTS, 0, Math.min(c.n, glCap));
}

/* -- the cloud view -----------------------------------------------------
 *
 * GL paints the points; everything an operator has to act on is drawn here in
 * 2-D through the SAME matrix, so the tank cannot end up somewhere the points
 * are not. */

function drawCloudScene() {
  const st = S.state;
  if (cam.follow && st && st.pose) { cam.tx = st.pose.x; cam.ty = st.pose.y; }
  const mvp = camMVP();
  drawCloudGL(mvp);

  ctx.clearRect(0, 0, W, H);
  if (!gl) {
    cloudMessage(glFailed || 'starting the 3D view...');
    return;
  }
  drawFloorGrid(mvp);
  if (st && st.pose) {
    if (S.show.path) drawPath3(mvp, st);
    drawGoal3(mvp, st);
    drawTank3(mvp, st);
  }
  drawCloudPending(mvp);
  drawCrop();
  const cc = S.caps.cloud || {};
  if (cc.enabled === false) {
    cloudMessage('This robot is building no point cloud (--no-cloud).');
  } else if (!S.cloud || !S.cloud.n) {
    cloudMessage('No LiDAR points yet.');
  }
  // The radar is its own canvas in the drive panel and shows what the tank
  // sees RIGHT NOW; it is not part of either map and must keep running in
  // both views, or switching to the cloud silently freezes it.
  drawRadar();
  markStale();
}

function cloudMessage(text) {
  ctx.save();
  ctx.font = '500 15px ' + (getComputedStyle(document.body).fontFamily || 'sans-serif');
  ctx.textAlign = 'center';
  ctx.fillStyle = 'rgba(243,245,249,0.72)';
  ctx.fillText(text, W / 2, H / 2);
  ctx.restore();
}

/* A one-metre floor graticule, projected. Without a ground reference an orbit
 * camera over a sparse cloud gives no sense of scale or of which way is up. */
function drawFloorGrid(mvp) {
  const half = 8;
  const cx = Math.round(cam.tx), cy = Math.round(cam.ty);
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = -half; i <= half; i++) {
    seg3(mvp, cx + i, cy - half, 0, cx + i, cy + half, 0);
    seg3(mvp, cx - half, cy + i, 0, cx + half, cy + i, 0);
  }
  ctx.stroke();
  ctx.restore();
}

/* One segment, dropped entirely if either end is behind the camera. Clipping
 * properly would be more correct and this is a graticule. */
function seg3(mvp, x0, y0, z0, x1, y1, z1) {
  const a = project(mvp, x0, y0, z0), b = project(mvp, x1, y1, z1);
  if (!a || !b) return;
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
}

function drawPath3(mvp, st) {
  const pts = st.path || [];
  if (pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = 'rgba(134,227,192,0.85)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 1; i < pts.length; i++) {
    seg3(mvp, pts[i - 1][0], pts[i - 1][1], 0.02, pts[i][0], pts[i][1], 0.02);
  }
  ctx.stroke();
  ctx.fillStyle = 'rgba(134,227,192,0.95)';
  (st.waypoints || []).forEach((p) => {
    const s = project(mvp, p[0], p[1], 0.03);
    if (!s) return;
    ctx.beginPath();
    ctx.arc(s.x, s.y, 4, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}

function drawGoal3(mvp, st) {
  if (!st.goal) return;
  const r = (st.config && st.config.arrival_radius) || 0.25;
  const ok = st.goal.reachable !== false;
  ring3(mvp, st.goal.x, st.goal.y, r,
        ok ? 'rgba(242,162,192,0.9)' : 'rgba(255,111,111,0.9)');
  // A second, small ring at the centre: at a shallow orbit angle the arrival
  // circle foreshortens into a line and the goal would otherwise vanish.
  ring3(mvp, st.goal.x, st.goal.y, 0.05, ok ? '#f2a2c0' : '#ff6f6f');
}

function drawCloudPending(mvp) {
  if (!S.pending) return;
  ring3(mvp, S.pending.x, S.pending.y, 0.22, 'rgba(143,176,255,0.95)');
}

function ring3(mvp, x, y, r, stroke) {
  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.beginPath();
  let prev = null;
  for (let i = 0; i <= 28; i++) {
    const a = i * Math.PI * 2 / 28;
    const s = project(mvp, x + r * Math.cos(a), y + r * Math.sin(a), 0.015);
    if (s && prev) { ctx.moveTo(prev.x, prev.y); ctx.lineTo(s.x, s.y); }
    prev = s;
  }
  ctx.stroke();
  ctx.restore();
}

/* The chassis as a box, at the measured size, with the nose face filled so
 * heading is readable from any orbit angle. Same dimensions the 2-D view uses
 * and the same source: the robot's own `hello`. */
function drawTank3(mvp, st) {
  const ch = S.caps.chassis || {};
  const L = (ch.length_m || 0.3048) / 2;
  const Wd = (ch.width_m || 0.1905) / 2;
  const Ht = ch.height_m || 0.3048;
  const { x, y, yaw } = st.pose;
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const at = (fx, fy, fz) => project(mvp, x + fx * c - fy * s,
                                     y + fx * s + fy * c, fz);
  const P = [at(-L, -Wd, 0), at(L, -Wd, 0), at(L, Wd, 0), at(-L, Wd, 0),
             at(-L, -Wd, Ht), at(L, -Wd, Ht), at(L, Wd, Ht), at(-L, Wd, Ht)];
  const estop = st.mode === 'ESTOP';
  const lit = estop ? '255,111,111' : '143,176,255';
  const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0],
                 [4, 5], [5, 6], [6, 7], [7, 4],
                 [0, 4], [1, 5], [2, 6], [3, 7]];
  ctx.save();
  // The nose face, filled, so which end is the front never has to be guessed.
  if (P[1] && P[2] && P[6] && P[5]) {
    ctx.fillStyle = `rgba(${lit},0.30)`;
    ctx.beginPath();
    ctx.moveTo(P[1].x, P[1].y);
    ctx.lineTo(P[2].x, P[2].y);
    ctx.lineTo(P[6].x, P[6].y);
    ctx.lineTo(P[5].x, P[5].y);
    ctx.closePath();
    ctx.fill();
  }
  ctx.strokeStyle = `rgba(${lit},0.95)`;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  EDGES.forEach(([i, j]) => {
    if (!P[i] || !P[j]) return;
    ctx.moveTo(P[i].x, P[i].y);
    ctx.lineTo(P[j].x, P[j].y);
  });
  ctx.stroke();
  ctx.restore();
}

/* -- cropping the cloud -------------------------------------------------
 *
 * The operator drags a rectangle over the part of the cloud they do not want
 * - the half of the hallway an open door let the LiDAR see - and the robot
 * deletes it and keeps deleting it. cloud_map.py holds the volume; this end
 * only has to turn a rectangle on the glass into one.
 *
 * WHAT A RECTANGLE IS, GEOMETRICALLY: the four corner rays out of the eye,
 * bounding an infinite pyramid. Four side planes, each containing the eye and
 * two adjacent corner rays, plus a fifth NEAR plane through the eye.
 *
 * THE NEAR PLANE IS REDUNDANT, AND IT IS KEPT ANYWAY. The obvious worry is
 * the mirror image behind the camera - crop the doorway in front and silently
 * delete a wedge of the room behind - and it cannot happen: an intersection
 * of half-spaces is CONVEX, a convex cone cannot contain both a direction and
 * its opposite, and `screenRay` gives every ray a forward component of
 * exactly 1 however far off-screen the drag went. tests/js_camera.mjs pins
 * that the four side planes alone already exclude the mirror. The fifth plane
 * stays because "in front of the eye" is then a stated property of the volume
 * rather than one that has to be re-derived, and it costs one dot product.
 *
 * IT IS A CUT THROUGH EVERYTHING AT THAT BEARING, not a cut of what is
 * visible. A perspective view has no depth in it, so a rectangle drawn from
 * an angle takes the near wall as well as the far one. That is why the count
 * is previewed before anything is deleted, and why looking straight down -
 * where the pyramid is nearly a vertical prism and the footprint is the
 * rectangle itself - is the easy way to use this. */

const CROP_MIN_PX = 12;   // below this a drag is a slip, not a selection

function cropActive() {
  return S.viewMode === 'cloud' && !!S.crop.on;
}

function cropMaxCuts() {
  const cc = S.caps.cloud || {};
  return cc.max_cuts || 16;
}

const _c3 = (a, b) => [a[1] * b[2] - a[2] * b[1],
                       a[2] * b[0] - a[0] * b[2],
                       a[0] * b[1] - a[1] * b[0]];
const _d3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/* Screen rectangle -> the half-space planes cloud_map.cut() takes, or null if
 * the rectangle is too thin to define a pyramid. A voxel is inside when
 * `a*x + b*y + c*z + d <= 0` for every plane returned. */
function cropPlanes(rect) {
  const x0 = Math.min(rect.x0, rect.x1), x1 = Math.max(rect.x0, rect.x1);
  const y0 = Math.min(rect.y0, rect.y1), y1 = Math.max(rect.y0, rect.y1);
  if (x1 - x0 < CROP_MIN_PX || y1 - y0 < CROP_MIN_PX) return null;
  const b = camBasis();
  const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const dirs = corners.map((c) => screenRay(b, c[0], c[1]));
  const mid = screenRay(b, (x0 + x1) / 2, (y0 + y1) / 2);
  const planes = [];
  for (let i = 0; i < 4; i++) {
    const n = _c3(dirs[i], dirs[(i + 1) % 4]);
    const len = Math.hypot(n[0], n[1], n[2]);
    if (len < 1e-9) return null;
    n[0] /= len; n[1] /= len; n[2] /= len;
    // The winding of the corner list decides which way the cross product
    // points, and the winding flips with roll, with pitch past the vertical
    // and with a mirrored aspect. So do not reason about it: the CENTRE ray
    // is inside the pyramid by construction, and that settles the sign.
    if (_d3(n, mid) > 0) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
    planes.push([n[0], n[1], n[2], -_d3(n, b.eye)]);
  }
  // ... and the near plane. Redundant by convexity - see the header - and
  // kept so that "in front of the eye" is written down rather than implied.
  planes.push([-b.f[0], -b.f[1], -b.f[2], _d3(b.f, b.eye)]);
  return planes;
}

/* The live rectangle, and the boxes of the cuts already in force. The boxes
 * are drawn ONLY while cropping: a cut is invisible the rest of the time by
 * design - the points are simply gone - but while editing, "why is that
 * doorway not filling in" has to have an answer on the screen. */
function drawCrop() {
  if (!cropActive()) return;
  const mvp = camMVP();
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = 'rgba(232,154,107,0.75)';   // --low, the warm warn hue
  ctx.lineWidth = 1.4;
  (S.crop.list || []).forEach((c) => {
    if (c && c.box) box3(mvp, c.box);
  });
  ctx.restore();

  const r = S.crop.rect;
  if (!r) return;
  const x = Math.min(r.x0, r.x1), y = Math.min(r.y0, r.y1);
  const w = Math.abs(r.x1 - r.x0), h = Math.abs(r.y1 - r.y0);
  ctx.save();
  // --low, not --halt: red on this page means ESTOP and nothing else.
  ctx.fillStyle = 'rgba(232,154,107,0.14)';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(232,154,107,0.95)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(x + 0.5, y + 0.5, w, h);
  ctx.restore();
}

/* An axis-aligned box in metres, wireframed through the same matrix the
 * points go through. */
function box3(mvp, bx) {
  const [x0, y0, z0, x1, y1, z1] = bx;
  const P = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
             [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
  ctx.beginPath();
  [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
   [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([i, j]) => {
    seg3(mvp, P[i][0], P[i][1], P[i][2], P[j][0], P[j][1], P[j][2]);
  });
  ctx.stroke();
}

/* A finished drag. NOTHING IS DELETED HERE: the robot is asked how many
 * points the volume holds, and the operator confirms that number. A pyramid
 * dragged at the wrong angle can span the room, and a count in front of a
 * person is the only guard against that which does not rely on them being
 * careful - undo cannot bring a deleted point back. */
function cropCommitDrag() {
  const rect = S.crop.rect;
  const planes = rect && cropPlanes(rect);
  if (!planes) { S.crop.rect = null; cropHint(); return; }
  S.crop.pending = planes;
  send({ cmd: 'cut_cloud', planes: planes, preview: true }, (ack) => {
    if (!ack.ok) {
      S.crop.rect = null; S.crop.pending = null;
      toast(ack.reason || 'refused', 'bad');
      cropHint();
      return;
    }
    cropSetList(ack.cuts);
    const n = ack.removed | 0;
    const bar = $('cutbar');
    bar.hidden = false;
    bar.classList.toggle('bad', n > 0.5 * Math.max(1, ack.total | 0));
    $('cutbar-title').textContent = n
      ? `Delete ${n.toLocaleString()} points?`
      : 'Nothing in there yet';
    $('cutbar-sub').textContent = n
      ? `of ${(ack.total | 0).toLocaleString()} - and this area stays cropped `
        + 'as the LiDAR keeps scanning'
      : 'The area is empty, but cropping it still keeps it empty from now on.';
    $('cutbar-go').disabled = false;
  });
}

function cropSetList(list) {
  if (Array.isArray(list)) S.crop.list = list;
  cropHint();
}

function cropHint() {
  const n = (S.crop.list || []).length;
  const gone = (S.crop.list || []).reduce((a, c) => a + ((c && c.removed) | 0), 0);
  $('crop-count').textContent = n
    ? `${n} crop${n === 1 ? '' : 's'}, ${gone.toLocaleString()} points`
    : 'no crops';
  $('crop-undo').disabled = !n;
  $('crop-clear').disabled = !n;
  const chip = $('cloud-crop');
  if (chip) {
    chip.classList.toggle('seg-on', cropActive());
    chip.setAttribute('aria-pressed', String(cropActive()));
  }
  $('crop-hint').textContent = cropActive()
    ? `Drag a box over what to delete. Right-drag or two fingers to move the `
      + `view, alt-drag to orbit. ${n} of ${cropMaxCuts()} crops used.`
    : 'Crop deletes part of the PICTURE only. Nothing steers on the point '
      + 'cloud - use a geofence to bound where the tank may drive.';
}

function setCropMode(on) {
  S.crop.on = !!on;
  S.crop.rect = null;
  S.crop.pending = null;
  $('cutbar').hidden = true;
  if (S.crop.on) setViewMode('cloud');
  cropHint();
}

/* Frame the room. Returns whether it actually had a room to frame, which is
 * what stops the first entry into the view from counting as "placed" when the
 * cloud is still empty - otherwise the one automatic fit is spent on nothing
 * and the operator arrives at an empty screen once the points turn up. */
function fitCloud() {
  const c = S.cloud;
  if (!c || !c.n || !Number.isFinite(c.x0)) {
    // Nothing to frame yet. Sit on the tank and KEEP following it, so the
    // first points to arrive appear in view rather than somewhere off screen.
    if (S.state && S.state.pose) { cam.tx = S.state.pose.x; cam.ty = S.state.pose.y; }
    cam.dist = 6;
    cam.follow = true;
    $('cloud-follow').checked = true;
    return false;
  }
  {
    cam.tx = (c.x0 + c.x1) / 2;
    cam.ty = (c.y0 + c.y1) / 2;
    // AIM LOW, not at the middle of the height range. The room is mostly
    // floor and the floor is what carries its shape; targeting mid-height
    // pushes the near floor edge off the bottom of the screen.
    cam.tz = c.z0 + Math.min(0.6, 0.3 * (c.z1 - c.z0));
    const span = Math.max(c.x1 - c.x0, c.y1 - c.y0, 1.0);
    // 1.6, not the 1/(2 tan) the geometry alone gives: a tilted camera sees
    // the near half of the floor much larger than the far half, so the naive
    // fit clips the edge nearest the viewer.
    cam.dist = clamp(span / (2 * Math.tan(cam.fov / 2)) * 1.6, 1.5, 60);
  }
  cam.follow = false;
  $('cloud-follow').checked = false;
  return true;
}

/* Slide the orbit target IN THE SCREEN PLANE, so a drag moves the room with
 * the finger at every camera angle, and moves it UP AND DOWN as well as
 * across. One pixel is `mpp` metres at the target's depth, in both axes, so
 * the point the drag started on stays under the finger.
 *
 * IT USED TO SLIDE ALONG THE FLOOR, and that is why the pitch was clamped:
 * the vertical component was divided by sin(pitch), which runs away to
 * infinity as the camera approaches the horizon and was floored at 0.25 to
 * stop a near-horizon drag throwing the view into the next room. The screen
 * plane has no such singularity, it needs no floor, and it can raise the
 * target off z = 0 - which is the whole of "move the map however I want". */
function camPan(g, dx, dy) {
  const b = camBasis();
  const mpp = 2 * cam.dist * Math.tan(cam.fov / 2) / Math.max(H, 1);
  cam.tx = g.tx0 - dx * mpp * b.r[0] + dy * mpp * b.u[0];
  cam.ty = g.ty0 - dx * mpp * b.r[1] + dy * mpp * b.u[1];
  cam.tz = g.tz0 - dx * mpp * b.r[2] + dy * mpp * b.u[2];
  camUnfollow();
}

function camUnfollow() {
  cam.follow = false;
  const el = $('cloud-follow');
  if (el) el.checked = false;
}

/* Dolly, optionally keeping the world point under the cursor pinned - which
 * is what makes wheel zoom feel like zooming rather than teleporting, and is
 * exactly what the 2-D map already does.
 *
 * THE ANCHOR PLANE IS THE TARGET PLANE, not the floor. A floor anchor is
 * undefined whenever the cursor ray runs parallel to z = 0 or points at the
 * ceiling, and both are ordinary camera positions now. The target plane is
 * perpendicular to the view, so a ray from the eye always meets it.
 *
 * While `follow` is on the target IS the tank, so there is nothing to anchor
 * to: zoom then simply dollies and the tank stays centred, which is what the
 * checkbox promises. */
function camZoom(factor, sx, sy) {
  const d0 = cam.dist;
  cam.dist = clamp(d0 * factor, CAM_DIST_MIN, CAM_DIST_MAX);
  if (cam.follow || sx == null || d0 <= 0) return;
  const b = camBasis();
  const k = 1 - cam.dist / d0;
  const th = Math.tan(cam.fov / 2), aspect = Math.max(W, 1) / Math.max(H, 1);
  const ox = ((2 * sx / Math.max(W, 1)) - 1) * th * aspect * d0;
  const oy = (1 - (2 * sy / Math.max(H, 1))) * th * d0;
  cam.tx += k * (ox * b.r[0] + oy * b.u[0]);
  cam.ty += k * (ox * b.r[1] + oy * b.u[1]);
  cam.tz += k * (ox * b.r[2] + oy * b.u[2]);
}

function paintCloudOutputs() {
  cam.size = Number($('cloud-size').value);
  cam.ceil = Number($('cloud-ceil').value) / 100;
  $('cloud-size-out').textContent = String(cam.size);
  $('cloud-ceil-out').textContent = cam.ceil.toFixed(2) + ' m';
  cam.follow = $('cloud-follow').checked;
  updateCloudHint();
}

/* The ceiling slider's TOP has to be the robot's own z clamp, not a number
 * typed here: a slider that stops below the tallest voxel silently hides the
 * top of the room and looks like a sensing fault. Same rule as every other
 * constant on this page - it comes from `hello`. */
function applyCloudCaps() {
  const cc = S.caps.cloud || {};
  const zmax = cc.z_max_m || CLOUD_DEFAULTS.z_max_m;
  const el = $('cloud-ceil');
  el.max = String(Math.round(zmax * 100));
  // Only move the handle if the operator has not. `hello` arrives again on
  // every reconnect, and a wifi blip that silently slides the ceiling back to
  // the top mid-session is a control that undoes itself.
  if (!cam.ceilTouched) {
    el.value = el.max;
    cam.ceil = zmax;
    $('cloud-ceil-out').textContent = cam.ceil.toFixed(2) + ' m';
  }
  if (cc.enabled === false && S.viewMode === 'cloud') setViewMode('map');
  updateCloudHint();
}

function setViewMode(mode) {
  S.viewMode = (mode === 'cloud') ? 'cloud' : 'map';
  const on = S.viewMode === 'cloud';
  if (!on && S.crop.on) {
    // Cropping is a 3-D gesture: a box on the 2-D map has no pyramid in it.
    // Leaving the view therefore leaves the mode, rather than arming a drag
    // that would resolve against the wrong projection.
    S.crop.on = false;
    S.crop.rect = null;
    S.crop.pending = null;
    $('cutbar').hidden = true;
  }
  cloudCanvas.hidden = !on;
  $('cloud-bar').hidden = !on;
  $('view-map').classList.toggle('seg-on', !on);
  $('view-cloud').classList.toggle('seg-on', on);
  $('view-map').setAttribute('aria-pressed', String(!on));
  $('view-cloud').setAttribute('aria-pressed', String(on));
  // The map view's zoom chips do nothing to an orbit camera and the reverse;
  // keeping them live would be a control that silently does not apply.
  $('btn-follow').hidden = on;
  // The map legend names four CELL STATES, and the cloud has none of them.
  // Leaving it up would label the view with the wrong vocabulary; the scale
  // bar is worse, because in a perspective view a bar of fixed pixel length
  // is not a fixed number of metres anywhere.
  $('map-legend').hidden = on;
  $('cloud-legend').hidden = !on;
  $('scalebar').hidden = on;
  $('crop-bar').hidden = !on;
  cropHint();
  if (on) {
    initGL();
    resize();
    // FRAME THE ROOM ON THE WAY IN. An orbit camera dropped at a default
    // distance in a metre-scale world usually lands looking at nothing, and
    // an empty view is indistinguishable from a LiDAR that has stopped
    // publishing. Only the first time, so returning to the view keeps
    // whatever the operator was looking at.
    if (!cam.placed) cam.placed = fitCloud();
  }
  updateCloudHint();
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

  // The GL canvas backs the same CSS box. It takes no 2-D transform: the
  // shader works in device pixels and the projection carries the aspect.
  if (cloudCanvas) {
    cloudCanvas.width = Math.round(W * dpr);
    cloudCanvas.height = Math.round(H * dpr);
  }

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

  // The two views share this canvas and share nothing else. In Cloud view the
  // 2-D canvas paints NO background - that is what lets the GL canvas
  // underneath show through - and every overlay is projected instead of
  // orthographic. Map view is byte for byte what it was.
  if (S.viewMode === 'cloud') { drawCloudScene(); return; }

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

/* WHICH BUTTON DOES WHAT, in the cloud view. Written down here because the
 * alternative is discovering it by trial:
 *
 *    left            orbit  (or drag the crop box, while cropping)
 *    right / middle  pan, in the screen plane
 *    shift + left    pan
 *    alt + left      orbit, so orbiting is still reachable while cropping
 *    ctrl + left     roll
 *    wheel           zoom, toward the cursor
 *    two fingers     pinch to zoom, slide to pan, TWIST to roll
 *
 * The right button needs `contextmenu` suppressed or the menu eats the drag.
 * It is suppressed on the CANVAS only, so right-click still works everywhere
 * else on the page. */
canvas.addEventListener('contextmenu', (e) => {
  if (S.viewMode === 'cloud') e.preventDefault();
});

canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 1) {
    gesture = { kind: 'maybe-tap', x0: e.clientX, y0: e.clientY,
                t0: performance.now(), cx: view.cx, cy: view.cy, moved: 0,
                // The orbit camera's state at the start of the drag, for the
                // same reason view.cx/cy are captured: a gesture must be
                // absolute against where it began, or it accelerates.
                yaw0: cam.yaw, pitch0: cam.pitch, roll0: cam.roll,
                tx0: cam.tx, ty0: cam.ty, tz0: cam.tz,
                pan: e.shiftKey || e.button === 1 || e.button === 2,
                roll: e.ctrlKey || e.metaKey,
                orbit: e.altKey };
    if (S.fence && S.fence.mode === 'circle') {
      const r = canvas.getBoundingClientRect();
      S.fence.cx = invX(e.clientX - r.left);
      S.fence.cy = invY(e.clientY - r.top);
      S.fence.r = 0;
      gesture.kind = 'fence-circle';
    } else if (cropActive() && !gesture.pan && !gesture.roll && !gesture.orbit) {
      const r = canvas.getBoundingClientRect();
      gesture.kind = 'crop';
      S.crop.rect = { x0: e.clientX - r.left, y0: e.clientY - r.top,
                      x1: e.clientX - r.left, y1: e.clientY - r.top };
    }
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    // A second finger cancels whatever one finger had started, including a
    // half-drawn crop box: two fingers means "move the view", and leaving a
    // rectangle live would commit a cut nobody drew.
    S.crop.rect = null;
    gesture = { kind: 'pinch', d0: Math.hypot(a.x - b.x, a.y - b.y),
                ppm0: view.ppm, dist0: cam.dist,
                a0: Math.atan2(b.y - a.y, b.x - a.x), roll0: cam.roll,
                mx0: (a.x + b.x) / 2, my0: (a.y + b.y) / 2,
                tx0: cam.tx, ty0: cam.ty, tz0: cam.tz };
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (!pointers.has(e.pointerId)) return;
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (!gesture) return;

  if (gesture.kind === 'pinch' && pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (S.viewMode === 'cloud') {
      // Pinch dollies the orbit camera, the midpoint slides it, and a TWIST
      // rolls it. Two fingers is the only pan gesture on a phone here,
      // because one finger is already orbiting - and it is the only roll
      // gesture for the same reason.
      if (gesture.d0 > 10) {
        cam.dist = clamp(gesture.dist0 * (gesture.d0 / d),
                         CAM_DIST_MIN, CAM_DIST_MAX);
      }
      const ang = Math.atan2(b.y - a.y, b.x - a.x);
      // Unwrapped against the start angle, or a twist through the +/-pi seam
      // snaps the room upside down.
      let dth = ang - gesture.a0;
      while (dth > Math.PI) dth -= 2 * Math.PI;
      while (dth < -Math.PI) dth += 2 * Math.PI;
      cam.roll = gesture.roll0 - dth;
      camPan(gesture, (a.x + b.x) / 2 - gesture.mx0,
             (a.y + b.y) / 2 - gesture.my0);
      return;
    }
    if (gesture.d0 > 10) {
      view.ppm = clamp(gesture.ppm0 * (d / gesture.d0), 6, 400);
    }
    return;
  }
  const dx = e.clientX - gesture.x0;
  const dy = e.clientY - gesture.y0;
  gesture.moved = Math.max(gesture.moved, Math.hypot(dx, dy));

  if (gesture.kind === 'crop') {
    const r = canvas.getBoundingClientRect();
    S.crop.rect.x1 = e.clientX - r.left;
    S.crop.rect.y1 = e.clientY - r.top;
    return;
  }

  if (S.viewMode === 'cloud' && gesture.kind !== 'fence-circle') {
    if (gesture.moved > 8) {
      gesture.kind = 'orbit';
      if (gesture.pan) {
        camPan(gesture, dx, dy);
      } else if (gesture.roll) {
        cam.roll = gesture.roll0 - dx * 0.006;
      } else {
        // NO CLAMP ON THE PITCH. It wraps, so the camera goes over the top
        // and out the other side, and `camBasis` stays well defined the whole
        // way round - see its comment for why that used to be impossible.
        cam.yaw = gesture.yaw0 - dx * 0.006;
        cam.pitch = gesture.pitch0 + dy * 0.006;
        camUnfollow();
      }
    }
    return;
  }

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
  if (g.kind === 'crop') { cropCommitDrag(); return; }
  if (g.kind !== 'maybe-tap') return;
  if (g.moved > 8 || performance.now() - g.t0 > 700) return;
  // A tap while cropping is a slipped drag, not a goal. Sending the tank
  // somewhere because a crop box came out 3 px wide is the worst reading of
  // an ambiguous gesture available.
  if (cropActive()) { S.crop.rect = null; return; }

  const r = canvas.getBoundingClientRect();
  let wx, wy;
  if (S.viewMode === 'cloud') {
    // A tap in a 3-D view has to mean something on the FLOOR, since that is
    // the only surface a goal can sit on. A ray that never reaches z = 0 -
    // tapping the sky above the horizon - is not a goal and is ignored.
    const hit = unprojectToFloor(e.clientX - r.left, e.clientY - r.top);
    if (!hit) return;
    wx = hit.x; wy = hit.y;
  } else {
    wx = invX(e.clientX - r.left);
    wy = invY(e.clientY - r.top);
  }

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
  if (S.viewMode === 'cloud') {
    const r = canvas.getBoundingClientRect();
    camZoom(e.deltaY < 0 ? 1 / 1.15 : 1.15,
            e.clientX - r.left, e.clientY - r.top);
    return;
  }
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

/* the cloud view ------------------------------------------------------- */

$('view-map').onclick = () => setViewMode('map');
$('view-cloud').onclick = () => setViewMode('cloud');
$('cloud-view').onclick = () => setViewMode('cloud');
$('cloud-fit').onclick = () => { setViewMode('cloud'); fitCloud(); };

$('cloud-top').onclick = () => {
  // Straight down, and yaw due north, which is the SAME orientation as the
  // 2-D map: x to the right, y up. Switching views must not rotate the room.
  // The presets also LEVEL the camera: with roll available, "Top" that left
  // the room tilted would be a preset that does not do what it says.
  cam.pitch = PITCH_TOP;
  cam.yaw = -Math.PI / 2;
  cam.roll = 0;
};
$('cloud-side').onclick = () => { cam.pitch = 0.16; cam.roll = 0; };
$('cloud-level').onclick = () => { cam.roll = 0; };

$('cloud-ceil').addEventListener('input', (e) => {
  cam.ceilTouched = true;
  cam.ceil = Number(e.target.value) / 100;
  $('cloud-ceil-out').textContent = cam.ceil.toFixed(2) + ' m';
});
$('cloud-size').addEventListener('input', (e) => {
  cam.size = Number(e.target.value);
  $('cloud-size-out').textContent = String(cam.size);
});
$('cloud-colour').addEventListener('change', (e) => {
  cam.flat = e.target.value === 'flat' ? 1 : 0;
});
$('cloud-follow').addEventListener('change', (e) => { cam.follow = e.target.checked; });
$('cloud-clear').onclick = () => {
  send({ cmd: 'clear_cloud' }, (ack) => {
    if (ack.ok) {
      // The robot bumps its epoch, so the next frame arrives with reset set
      // and rebuilds this from nothing. Clearing here as well only makes the
      // button feel immediate.
      S.cloud = null;
      glResetCloud();
      updateCloudHint();
      toast('point cloud cleared');
    } else {
      toast(ack.reason || 'refused', 'bad');
    }
  });
};

/* cropping the cloud --------------------------------------------------- */

$('cloud-crop').onclick = () => setCropMode(!S.crop.on);
$('crop-start').onclick = () => setCropMode(!S.crop.on);
$('crop-done').onclick = () => setCropMode(false);

$('cutbar-cancel').onclick = () => {
  S.crop.rect = null;
  S.crop.pending = null;
  $('cutbar').hidden = true;
};

$('cutbar-go').onclick = () => {
  const planes = S.crop.pending;
  if (!planes) return;
  $('cutbar-go').disabled = true;
  send({ cmd: 'cut_cloud', planes: planes }, (ack) => {
    S.crop.rect = null;
    S.crop.pending = null;
    $('cutbar').hidden = true;
    if (!ack.ok) { toast(ack.reason || 'refused', 'bad'); return; }
    cropSetList(ack.cuts);
    // The robot bumped its epoch, so the whole cloud is on its way back
    // WITHOUT the cropped voxels. Dropping it here as well only makes the
    // button feel immediate; the frame is what makes it true.
    S.cloud = null;
    glResetCloud();
    updateCloudHint();
    toast(`${(ack.removed | 0).toLocaleString()} points cropped`, 'good');
  });
};

$('crop-undo').onclick = () => {
  send({ cmd: 'undo_cut' }, (ack) => {
    if (!ack.ok) { toast(ack.reason || 'refused', 'bad'); return; }
    cropSetList(ack.cuts);
    // SAY WHAT IT ACTUALLY DID. Lifting a crop cannot bring a deleted point
    // back; it stops the region being filtered, so the LiDAR fills it in
    // again if it looks there. An "undo" that quietly means something weaker
    // than undo is worse than no undo at all.
    toast('crop lifted - the area refills as the LiDAR sees it again', 'good');
  });
};

$('crop-clear').onclick = () => {
  send({ cmd: 'clear_cuts' }, (ack) => {
    if (!ack.ok) { toast(ack.reason || 'refused', 'bad'); return; }
    cropSetList(ack.cuts);
    toast('all crops lifted - the room refills as the LiDAR sees it', 'good');
  });
};

/* geofence ------------------------------------------------------------- */

$('fence-circle').onclick = () => {
  // Drawing a fence is a FLOOR-PLAN operation - a drag on a tilted 3-D view
  // has no radius in it - so the view goes back to the map rather than the
  // drag quietly resolving against the wrong projection.
  setViewMode('map');
  S.fence = { mode: 'circle', cx: 0, cy: 0, r: 0 };
  $('fence-close').hidden = true;
  $('fence-hint').textContent = 'Drag on the map from the centre outward.';
};
$('fence-poly').onclick = () => {
  setViewMode('map');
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
paintCloudOutputs();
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
