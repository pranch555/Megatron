/* home_logic.js - the doors page's pure logic: no DOM, no canvas, nothing
 * that needs a browser, so tests/js_home.mjs runs every function here under
 * node against the REAL layouts the twin server serves.
 *
 * WHAT THE DOORS SHOW. Two doors, the AMR map and the chosen twin, and what is
 * drawn behind each one is real:
 *   - the AMR door draws the AMR's live ray fan, the console's own ranges
 *     paired with sensor_fan's own angles (both relayed by twin_server.py's
 *     /api/links, because the console is another origin);
 *   - the twin door draws the chosen twin's own layout as a small isometric
 *     model, with its live state on it (full slots, inspected welds).
 * Every word on the name plates comes from the same two sources. Nothing here
 * is a sample. */

export const MODE_WORDS = {
  IDLE: 'Idle', MANUAL: 'Manual drive', AUTO: 'Driving to a goal',
  EXPLORE: 'Exploring', ESTOP: 'Stopped',
};

export function greeting(hour) {
  return hour < 12 ? 'Good morning' : hour < 18 ? 'Good afternoon' : 'Good evening';
}

/* Where a twin's API lives on the twin server. The warehouse came first and
 * kept the bare /api/; every twin after it is /api/<id>/ (twin_server.py's
 * docstring). */
export function apiPrefix(id) {
  return id === 'warehouse' ? '/api/' : `/api/${id}/`;
}

export function kindOf(layout) {
  const k = layout && layout.kind;
  return k === 'weld' || k === 'room' ? k : 'warehouse';
}

/* The AMR door's chip and plate line, from /api/links `console`. Four states,
 * drawn differently, because "nothing answered" and "it answered but wants a
 * token" are different things to do about (CLAUDE.md 26.1). */
export function consoleStatus(c) {
  if (!c || !c.checked) return { state: 'checking', chip: 'Checking', line: 'Looking for the AMR' };
  if (!c.up) return { state: 'offline', chip: 'Offline', line: 'Not running · nothing answers yet' };
  if (c.locked) return { state: 'locked', chip: 'Locked', line: 'Running · needs its access token' };
  const mode = String(c.mode || '').toUpperCase();
  const parts = [MODE_WORDS[mode] || (mode ? mode[0] + mode.slice(1).toLowerCase() : 'Running')];
  if (c.lidar === false) parts.push('no LiDAR');
  if (typeof c.battery_v === 'number' && c.battery_v > 0) parts.push(`battery ${c.battery_v.toFixed(1)} V`);
  if (c.safety && c.safety !== 'ok') parts.push(`safety: ${String(c.safety).replace(/_/g, ' ')}`);
  return { state: mode === 'ESTOP' ? 'stopped' : 'live', chip: mode === 'ESTOP' ? 'Stopped' : 'Live', line: parts.join(' · ') };
}

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/* The room's REAL AMR, for door 02, from /api/links `room_pose`
 * (twin_server.room_pose, already in room coordinates). Only the room: it is a
 * drawn copy of the real lab, while the warehouse and the weld bay are
 * fictional sites whose AMR is a stand-in. Null when there is no pose to draw;
 * otherwise `fresh` says whether it is current, by the twin page's own rule
 * (twin_kit LIVE_STALE_S), so the two pages never disagree about it. */
export const LIVE_STALE_S = 3;
export function roomLive(links, twin) {
  const p = links && links.room_pose;
  if (twin !== 'room' || !p) return null;
  const x = Number(p.x), z = Number(p.z), yaw = Number(p.yaw), age = Number(p.age_s);
  if (![x, z, yaw].every(Number.isFinite)) return null;
  return { x, z, yaw, fresh: !!p.ok && Number.isFinite(age) && age < LIVE_STALE_S };
}

/* The four floor corners of an AMR `l` long and `w` wide, centred on (x, z)
 * and facing `yaw` in the twin's convention (0 east, +pi/2 north, so forward
 * is (cos yaw, -sin yaw) in x and z), front pair first. */
export function amrFootprint(x, z, yaw, l, w) {
  const fx = Math.cos(yaw), fz = -Math.sin(yaw), sx = -fz, sz = fx;
  const hl = l / 2, hw = w / 2;
  return [[x + fx * hl + sx * hw, z + fz * hl + sz * hw], [x + fx * hl - sx * hw, z + fz * hl - sz * hw],
          [x - fx * hl - sx * hw, z - fz * hl - sz * hw], [x - fx * hl + sx * hw, z - fz * hl + sz * hw]];
}

/* The twin door's plate line, from that twin's /state `stats` and `amr`, and
 * for the room the live AMR (`roomLive`), which says more than the scanner's
 * heartbeat does. */
export function twinLine(kind, state, live = null) {
  if (!state || !state.stats) return 'Loading';
  const s = state.stats;
  let text;
  if (kind === 'warehouse') {
    text = `${s.filled | 0} of ${s.slots | 0} slots filled`;
    if ((s.verified | 0) > 0) text += ` · ${s.verified | 0} verified`;
  } else {
    text = `${s.inspected | 0} of ${plural(s.welds | 0, 'weld', 'welds')} inspected`;
    text += ` · ${plural(s.failed | 0, 'defect', 'defects')}`;
  }
  if (live) text += live.fresh ? ' · AMR live' : ' · AMR position lost';
  else if (state.amr && state.amr.online) text += ' · AMR scanning';
  return text;
}

/* ------------------------------------------------------------ the AMR's fan */

/* Pair the console's ranges with sensor_fan's angles. Returns null when the
 * two do not line up, and the door then draws no fan at all: a fan drawn with
 * the wrong angles looks perfectly normal and points somewhere the robot never
 * looked (CLAUDE.md 13.7 item 4). The first n_fan entries are fan rays, the
 * rest are rear SECTORS and are drawn as wedges (CLAUDE.md 15.7). */
export function fanRays(radar, fan) {
  if (!radar || !fan || !Array.isArray(radar.rays) || !Array.isArray(fan.angles_deg)) return null;
  const n = fan.angles_deg.length;
  if (radar.rays.length !== n || !(fan.n_fan > 0) || fan.n_fan > n) return null;
  const out = [];
  for (let i = 0; i < n; i++) {
    const r = +radar.rays[i];
    if (!Number.isFinite(r)) return null;
    out.push({ a: fan.angles_deg[i] * Math.PI / 180, r, valid: !!(radar.valid && radar.valid[i]), rear: i >= fan.n_fan });
  }
  return out;
}

/* How far the green "seen" fan reaches along one ray: its range if it measured
 * something, nothing if it did not. A ray with no data still carries its 3.0 m
 * clip, so with no LiDAR running the whole fan used to draw as open floor. */
export const seenRange = (ray) => (ray.valid ? ray.r : 0);

/* ------------------------------------------------------------ the twin model */

const C30 = Math.cos(Math.PI / 6), S30 = 0.5;

/* x right-and-down, z left-and-down, y up: the viewer stands past the far
 * corner (+x, +z) looking back at the origin, so the two walls that stand are
 * the ones at x = 0 and z = 0, which is where the twin pages stand theirs. */
export function project(fit, x, y, z) {
  return [fit.ox + (x - z) * C30 * fit.sc, fit.oy + ((x + z) * S30 - y) * fit.sc];
}

/* Scale and offset that fit the whole site (slab and standing walls) into a
 * box. `pad` is per side; `bias` 0..1 places any spare height (0 top, 1
 * bottom), which the doors use to keep the model in the part of the frame the
 * shutter leaves open. */
export function fitIso(scene, W, H, pad = 10, bias = 0.5) {
  const m = scene.margin, w = scene.w, d = scene.d, h = scene.wallH, t = scene.wallT;
  const pts = [[-m, -0.3, -m], [w + m, -0.3, -m], [-m, -0.3, d + m], [w + m, -0.3, d + m],
    [-t, h, -t], [w, h, -t], [-t, h, d]];
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y, z] of pts) {
    const sx = (x - z) * C30, sy = (x + z) * S30 - y;
    x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
  }
  const aw = Math.max(1, W - 2 * pad), ah = Math.max(1, H - 2 * pad);
  const sc = Math.max(0.05, Math.min(aw / (x1 - x0), ah / (y1 - y0)));
  return { sc, ox: pad + (aw - (x1 - x0) * sc) / 2 - x0 * sc, oy: pad + (ah - (y1 - y0) * sc) * bias - y0 * sc };
}

function box(x0, x1, y0, y1, z0, z1, tone) { return { x0, x1, y0, y1, z0, z1, tone }; }

/* Long things are cut into short pieces before sorting, because the painter's
 * order below is by centre, and a 6 m pipe's centre can sit "behind" a stand
 * that is really in front of one of its ends. */
function pieces(b, maxLen = 1.0) {
  const lx = b.x1 - b.x0, lz = b.z1 - b.z0;
  const along = lx >= lz ? 'x' : 'z', len = Math.max(lx, lz);
  if (len <= maxLen * 1.5) return [b];
  const n = Math.ceil(len / maxLen), out = [];
  for (let i = 0; i < n; i++) {
    const p = { ...b };
    if (along === 'x') { p.x0 = b.x0 + lx * i / n; p.x1 = b.x0 + lx * (i + 1) / n; } else { p.z0 = b.z0 + lz * i / n; p.z1 = b.z0 + lz * (i + 1) / n; }
    out.push(p);
  }
  return out;
}

function warehousePrims(lay, state, prims) {
  const items = (state && state.items) || {};
  for (const r of lay.racks || []) {
    const ax = r.axis === 'x', bays = r.bays | 0, levels = r.levels | 0, top = r.height;
    for (let k = 0; k <= bays; k++) {
      for (const side of [0, 1]) {
        const a = k * r.bay_w, c = side ? r.depth - 0.05 : 0.05;
        const [px, pz] = ax ? [r.x0 + a, r.z0 + c] : [r.x0 + c, r.z0 + a];
        prims.push(box(px - 0.05, px + 0.05, 0, top, pz - 0.05, pz + 0.05, 'post'));
      }
    }
    for (let b = 0; b < bays; b++) {
      const a0 = b * r.bay_w, a1 = a0 + r.bay_w;
      for (let l = 0; l <= levels; l++) {
        const y = l < levels ? r.base_h + l * r.level_h : top;
        const [x0, x1, z0, z1] = ax ? [r.x0 + a0, r.x0 + a1, r.z0, r.z1] : [r.x0, r.x1, r.z0 + a0, r.z0 + a1];
        prims.push(box(x0, x1, y - 0.06, y, z0, z1, l < levels ? 'shelf' : 'beam'));
      }
    }
  }
  for (const s of lay.slots || []) {
    const it = items[s.id];
    if (!it || (it.state !== 'stock' && it.state !== 'verified')) continue;
    const hx = s.sx / 2, hz = s.sz / 2;
    const b = box(s.x - hx, s.x + hx, s.y + 0.002, s.y + s.sy, s.z - hz, s.z + hz, it.state === 'verified' ? 'box-ver' : 'box');
    prims.push(b);
  }
  for (const d of lay.decor || []) {
    if (d.type !== 'pallet') continue;
    prims.push(box(d.x - 0.6, d.x + 0.6, 0, 0.15, d.z - 0.5, d.z + 0.5, 'pallet'));
    for (let lv = 0; lv < (d.stack | 0); lv++) {
      for (const [dx, dz] of [[-0.29, -0.24], [0.29, -0.24], [-0.29, 0.24], [0.29, 0.24]]) {
        const y = 0.15 + lv * 0.43;
        prims.push(box(d.x + dx - 0.27, d.x + dx + 0.27, y, y + 0.41, d.z + dz - 0.22, d.z + dz + 0.22, 'box'));
      }
    }
  }
}

function weldMarkers(lay, state, prims, scale) {
  const items = (state && state.items) || {};
  const pin = 0.9 * scale, head = 0.32 * scale, stem = 0.05 * scale;
  for (const w of lay.welds || []) {
    const it = items[w.id], st = it && (it.state === 'pass' || it.state === 'fail') ? it.state : 'pending';
    const x = w.at ? w.at[0] : w.x, z = w.at ? w.at[1] : w.z;
    const y0 = (w.y || 0) + (w.sy || 0) * 0.5;
    prims.push(box(x - stem, x + stem, y0, y0 + pin, z - stem, z + stem, 'stem'));
    prims.push(box(x - head / 2, x + head / 2, y0 + pin, y0 + pin + head, z - head / 2, z + head / 2, 'weld-' + st));
  }
}

function weldPrims(lay, state, prims) {
  const dims = lay.dims || {};
  const rects = [];
  for (const s of lay.stations || []) {
    rects.push([s.x0, s.z0, s.x1, s.z1]);
    const ax = s.axis === 'x';
    const mid = ax ? (s.z0 + s.z1) / 2 : (s.x0 + s.x1) / 2;
    const span = (lo, hi) => ax ? [s.x0 + lo, s.x0 + hi, mid, mid] : [mid, mid, s.z0 + lo, s.z0 + hi];
    const across = (half, lo, hi) => {
      const [a0, a1, c0, c1] = span(lo, hi);
      return ax ? [a0, a1, c0 - half, c1 + half] : [a0 - half, a1 + half, c0, c1];
    };
    if (s.type === 'pipe') {
      const p = dims.pipe || { od: 0.36, stand_h: 0.3 };
      for (const at of s.stands_at || []) {
        const [x0, x1, z0, z1] = across(0.22, at - 0.12, at + 0.12);
        prims.push(box(x0, x1, 0, p.stand_h, z0, z1, 'stand'));
      }
      const [x0, x1, z0, z1] = across(p.od / 2, 0, s.length);
      prims.push(box(x0, x1, p.stand_h - p.od * 0.3, p.stand_h + p.od * 0.7, z0, z1, 'steel'));
    } else if (s.type === 'beam') {
      const b = dims.beam || { flange: 0.3, depth: 0.3, dunnage_h: 0.08 };
      for (const at of [0.4, s.length / 2, s.length - 0.4]) {
        const [x0, x1, z0, z1] = across(0.3, at - 0.08, at + 0.08);
        prims.push(box(x0, x1, 0, b.dunnage_h, z0, z1, 'timber'));
      }
      const [x0, x1, z0, z1] = across(b.flange / 2, 0, s.length);
      prims.push(box(x0, x1, b.dunnage_h, b.dunnage_h + b.depth, z0, z1, 'steel'));
    } else {
      const t = (dims.plate && dims.plate.t) || 0.03;
      prims.push(box(s.x0, s.x1, 0, t, s.z0, s.z1, 'plate'));
    }
  }
  fixtures(lay, rects, prims);
  weldMarkers(lay, state, prims, 1);
}

/* Anything else the layout says is in the way (screens, benches, gas racks):
 * drawn as plain blocks, a thin one tall like the welding screens it is. */
function fixtures(lay, skip, prims) {
  // Zones are listed as obstacles in the room, for the pretend AMR's routing;
  // they are tape on the floor, not furniture.
  skip = skip.concat((lay.zones || []).map(z => [z.x0, z.z0, z.x1, z.z1]));
  const same = (o) => skip.some(r => Math.abs(r[0] - o[0]) < 1e-6 && Math.abs(r[1] - o[1]) < 1e-6 &&
    Math.abs(r[2] - o[2]) < 1e-6 && Math.abs(r[3] - o[3]) < 1e-6);
  for (const o of lay.obstacles || []) {
    if (!Array.isArray(o) || o.length < 4 || same(o)) continue;
    const thin = Math.min(o[2] - o[0], o[3] - o[1]) <= 0.25;
    prims.push(box(o[0], o[2], 0, thin ? 1.8 : 0.9, o[1], o[3], thin ? 'screen' : 'fixture'));
  }
}

const DESK_TONE = { wood: 'wood', white: 'desk-white', black: 'desk-black', grey: 'desk-grey' };

function roomPrims(lay, state, prims) {
  const skip = [];
  for (const f of lay.furniture || []) {
    const b = f.box;
    if (!Array.isArray(b) || b.length < 4) continue;
    skip.push(b);
    // `top` is a desk's height, but a cabinet's is the list of what stands on it.
    const [x0, z0, x1, z1] = b;
    const top = typeof f.top === 'number' ? f.top : f.type === 'cabinet' ? (f.height || 1.05) : 0.74;
    if (f.type === 'desk' || f.type === 'table' || f.type === 'robot') {
      const tone = DESK_TONE[f.style] || (f.type === 'desk' ? 'wood' : 'desk-white');
      prims.push(box(x0, x1, top - 0.04, top, z0, z1, tone));
      for (const [lx, lz] of [[x0 + 0.04, z0 + 0.04], [x1 - 0.04, z0 + 0.04], [x0 + 0.04, z1 - 0.04], [x1 - 0.04, z1 - 0.04]]) {
        prims.push(box(lx - 0.025, lx + 0.025, 0, top - 0.04, lz - 0.025, lz + 0.025, 'leg'));
      }
      if (f.type === 'robot') {
        const [cx, cz] = Array.isArray(f.arm) ? f.arm : [(x0 + x1) / 2, (z0 + z1) / 2];
        prims.push(box(cx - 0.07, cx + 0.07, top, top + 0.55, cz - 0.07, cz + 0.07, 'robot'));
      }
      for (const m of f.monitors || []) {
        const along = f.face === '+x' || f.face === '-x';
        const back = f.face === '+x' ? x0 + 0.08 : f.face === '-x' ? x1 - 0.12 : f.face === '+z' ? z0 + 0.08 : z1 - 0.12;
        const c = (along ? z0 : x0) + m.at, hw = (m.w || 0.55) / 2, mh = m.h || 0.33;
        if (along) prims.push(box(back, back + 0.04, top + 0.12, top + 0.12 + mh, c - hw, c + hw, 'screen-dark'));
        else prims.push(box(c - hw, c + hw, top + 0.12, top + 0.12 + mh, back, back + 0.04, 'screen-dark'));
      }
    } else if (f.type === 'chair') {
      prims.push(box(x0, x1, 0, 0.48, z0, z1, 'chair'));
    } else if (f.type === 'conveyor') {
      // a black belt on a steel frame, open underneath
      prims.push(box(x0, x1, top - 0.09, top - 0.01, z0, z1, 'steel'));
      prims.push(box(x0 + 0.02, x1 - 0.02, top - 0.01, top, z0 + 0.03, z1 - 0.03, 'belt'));
      for (const lx of [x0 + 0.1, (x0 + x1) / 2, x1 - 0.1]) {
        for (const lz of [z0 + 0.04, z1 - 0.04]) prims.push(box(lx - 0.02, lx + 0.02, 0, top - 0.09, lz - 0.02, lz + 0.02, 'steel'));
      }
    } else {
      prims.push(box(x0, x1, 0, top, z0, z1, 'cabinet'));
    }
  }
  for (const w of lay.welds || []) {
    const x = w.at ? w.at[0] : w.x, z = w.at ? w.at[1] : w.z;
    prims.push(box(x - 0.2, x + 0.2, 0, 0.02, z - 0.11, z + 0.11, 'plate'));
  }
  fixtures(lay, skip, prims);
  weldMarkers(lay, state, prims, 0.32);
}

/* Everything the twin door draws, in metres, from the layout the twin server
 * serves and the state it reports. Pure: the same input always gives the same
 * scene, which is what lets the door cache its drawing until something
 * changes. */
export function sceneOf(layout, state) {
  const kind = kindOf(layout);
  const w = layout.floor.w, d = layout.floor.d;
  const walls = layout.walls || {};
  const ui = layout.ui || {};
  const prims = [];
  if (kind === 'warehouse') warehousePrims(layout, state, prims);
  else if (kind === 'weld') weldPrims(layout, state, prims);
  else roomPrims(layout, state, prims);
  const amrScale = ui.amr_scale || 1;
  const tape = ui.zone_style === 'tape';
  const zones = (layout.zones || []).map(z => ({
    x0: z.x0, z0: z.z0, x1: z.x1, z1: z.z1, color: z.color, label: z.label || '', at: z.label_at || null, tape,
  }));
  const max = Math.max(w, d);
  return {
    kind, w, d,
    // The walls are drawn short of full height, because a 2.75 m wall around a
    // 5 m room hides the room in a thumbnail. Never taller than they are.
    wallH: Math.min(walls.height || 3, 0.22 * max),
    wallT: walls.thickness || 0.25,
    margin: Math.max(0.15, 0.025 * max),
    office: walls.style === 'office',
    zones,
    prims: prims.flatMap(p => pieces(p)),
    dock: layout.dock || null,
    amr: { l: 0.96 * amrScale, w: 0.64 * amrScale, h: 0.46 * amrScale },
  };
}

/* Painter's order: far to near, which from this view is ascending x + z, and
 * bottom to top within a column. */
export function paintOrder(prims) {
  return prims.slice().sort((a, b) => ((a.x0 + a.x1) + (a.z0 + a.z1)) - ((b.x0 + b.x1) + (b.z0 + b.z1)) || a.y0 - b.y0);
}
