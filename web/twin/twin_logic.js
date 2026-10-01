/* twin_logic.js - everything in the twin page that is not drawing.
 *
 * Kept free of three.js and of the DOM on purpose, so node can import it and
 * tests/js_twin.mjs can check the parts that would be wrong without looking
 * wrong: the AMR's route around the racks, the order events are applied in,
 * and what "how long ago" means when the server's clock is not the browser's.
 */

/* ---------------------------------------------------------------- routes */

/* A coarse occupancy grid of the floor for the pretend AMR to route on.
 * Racks are inflated by `inflate` so the model never clips a corner, and the
 * floor edge counts as a wall. 0.25 m cells: a 28 x 18 m hall is 112 x 72,
 * which A* crosses in well under a millisecond. */
export function buildGrid(layout, cell = 0.25, inflate = 0.45) {
  const W = layout.floor.w, D = layout.floor.d;
  const nx = Math.ceil(W / cell), nz = Math.ceil(D / cell);
  const blocked = new Uint8Array(nx * nz);
  const edge = inflate;
  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      const x = (ix + 0.5) * cell, z = (iz + 0.5) * cell;
      if (x < edge || z < edge || x > W - edge || z > D - edge) blocked[iz * nx + ix] = 1;
    }
  }
  const boxes = (layout.racks || []).map(r => [r.x0, r.z0, r.x1, r.z1]);
  for (const d of layout.decor || []) {
    if (d.type === 'pallet') boxes.push([d.x - 0.6, d.z - 0.5, d.x + 0.6, d.z + 0.5]);
  }
  // Plain [x0, z0, x1, z1] footprints for layouts that are not racks (the
  // weld bay's workpieces and benches). Absent on the warehouse, so its
  // grid is unchanged.
  for (const o of layout.obstacles || []) boxes.push([o[0], o[1], o[2], o[3]]);
  for (const [x0, z0, x1, z1] of boxes) {
    const a = Math.max(0, Math.floor((x0 - inflate) / cell));
    const b = Math.min(nx - 1, Math.floor((x1 + inflate) / cell));
    const c = Math.max(0, Math.floor((z0 - inflate) / cell));
    const e = Math.min(nz - 1, Math.floor((z1 + inflate) / cell));
    for (let iz = c; iz <= e; iz++) for (let ix = a; ix <= b; ix++) blocked[iz * nx + ix] = 1;
  }
  return { nx, nz, cell, blocked };
}

function cellOf(g, x, z) {
  return [Math.min(g.nx - 1, Math.max(0, Math.floor(x / g.cell))),
          Math.min(g.nz - 1, Math.max(0, Math.floor(z / g.cell)))];
}

/* The nearest free cell by breadth-first search. A scan point sits 0.85 m
 * off a rack face and the inflation is 0.45 m, so it is normally free; this
 * is for the dock or a layout someone edited. */
function nearestFree(g, ix, iz) {
  if (!g.blocked[iz * g.nx + ix]) return [ix, iz];
  const seen = new Uint8Array(g.nx * g.nz);
  const q = [[ix, iz]];
  seen[iz * g.nx + ix] = 1;
  while (q.length) {
    const [x, z] = q.shift();
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const a = x + dx, b = z + dz;
      if (a < 0 || b < 0 || a >= g.nx || b >= g.nz || seen[b * g.nx + a]) continue;
      if (!g.blocked[b * g.nx + a]) return [a, b];
      seen[b * g.nx + a] = 1;
      q.push([a, b]);
    }
  }
  return [ix, iz];
}

/* True when the straight segment between two world points crosses no
 * blocked cell, sampled at a quarter cell. */
export function lineFree(g, p, q) {
  const dx = q[0] - p[0], dz = q[1] - p[1];
  const n = Math.max(1, Math.ceil(Math.hypot(dx, dz) / (g.cell * 0.25)));
  for (let i = 0; i <= n; i++) {
    const [ix, iz] = cellOf(g, p[0] + dx * i / n, p[1] + dz * i / n);
    if (g.blocked[iz * g.nx + ix]) return false;
  }
  return true;
}

/* A* over 8 neighbours with no corner cutting, then a string pull so the
 * AMR drives straight lines rather than a staircase. Returns world points
 * from `from` to `to` inclusive, or a straight line if no route exists (a
 * picture that crosses a rack beats a picture that freezes). */
export function planPath(g, from, to) {
  const [sx, sz] = nearestFree(g, ...cellOf(g, from[0], from[1]));
  const [tx, tz] = nearestFree(g, ...cellOf(g, to[0], to[1]));
  const N = g.nx * g.nz, start = sz * g.nx + sx, goal = tz * g.nx + tx;
  const gs = new Float64Array(N).fill(Infinity), came = new Int32Array(N).fill(-1);
  const closed = new Uint8Array(N);
  const h = i => { const x = i % g.nx, z = (i / g.nx) | 0;
    const a = Math.abs(x - tx), b = Math.abs(z - tz);
    return Math.max(a, b) + (Math.SQRT2 - 1) * Math.min(a, b); };
  const heap = [];                                   // [f, i] binary heap
  const push = (f, i) => { heap.push([f, i]); let k = heap.length - 1;
    while (k > 0) { const p = (k - 1) >> 1; if (heap[p][0] <= heap[k][0]) break;
      [heap[p], heap[k]] = [heap[k], heap[p]]; k = p; } };
  const pop = () => { const top = heap[0], last = heap.pop();
    if (heap.length) { heap[0] = last; let k = 0;
      for (;;) { const l = 2 * k + 1, r = l + 1; let m = k;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === k) break; [heap[m], heap[k]] = [heap[k], heap[m]]; k = m; } }
    return top; };
  gs[start] = 0; push(h(start), start);
  let found = false;
  while (heap.length) {
    const [, i] = pop();
    if (closed[i]) continue;
    if (i === goal) { found = true; break; }
    closed[i] = 1;
    const x = i % g.nx, z = (i / g.nx) | 0;
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dz) continue;
      const a = x + dx, b = z + dz;
      if (a < 0 || b < 0 || a >= g.nx || b >= g.nz) continue;
      const j = b * g.nx + a;
      if (g.blocked[j] || closed[j]) continue;
      if (dx && dz && (g.blocked[z * g.nx + a] || g.blocked[b * g.nx + x])) continue;
      const ng = gs[i] + (dx && dz ? Math.SQRT2 : 1);
      if (ng < gs[j]) { gs[j] = ng; came[j] = i; push(ng + h(j), j); }
    }
  }
  if (!found) return [from.slice(), to.slice()];
  const cells = [];
  for (let i = goal; i !== -1; i = came[i]) cells.push(i);
  cells.reverse();
  const pts = cells.map(i => [((i % g.nx) + 0.5) * g.cell, (((i / g.nx) | 0) + 0.5) * g.cell]);
  pts[0] = from.slice(); pts[pts.length - 1] = to.slice();
  // String pull: from each anchor, jump to the furthest point still in view.
  const out = [pts[0]];
  let k = 0;
  while (k < pts.length - 1) {
    let j = pts.length - 1;
    while (j > k + 1 && !lineFree(g, pts[k], pts[j])) j--;
    out.push(pts[j]);
    k = j;
  }
  return out;
}

export function pathLength(pts) {
  let s = 0;
  for (let i = 1; i < pts.length; i++) s += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  return s;
}

/* ---------------------------------------------------------------- model */

export function emptyModel() {
  return { rev: -1, items: {}, feed: [], counts: {}, amr: { online: false },
           offset: 0, lastMsg: 0 };
}

/* The browser's estimate of the SERVER's clock is its own clock plus
 * `offset`, re-measured on every message that carries `server_now`. "How
 * long ago" is always measured on that, never on the browser's clock alone,
 * because a manager's laptop and the Jetson are not synchronised. */
export function touch(model, data, browserNow) {
  if (data && typeof data.server_now === 'number') model.offset = data.server_now - browserNow;
  model.lastMsg = browserNow;
}

export function serverNow(model, browserNow) { return browserNow + model.offset; }

/* Apply a snapshot. Returns {added, removed, changed} slot ids so the scene
 * can redraw only those, without animation (a snapshot is a restatement,
 * not news). */
export function applySnapshot(model, snap) {
  const before = model.items;
  const after = snap.items || {};
  const added = [], removed = [], changed = [];
  for (const k of Object.keys(after)) {
    if (!(k in before)) added.push(k);
    else if (before[k].state !== after[k].state) changed.push(k);
  }
  for (const k of Object.keys(before)) if (!(k in after)) removed.push(k);
  model.items = { ...after };
  model.feed = (snap.feed || []).slice();
  model.counts = { ...(snap.counts || {}) };
  model.amr = { ...(snap.amr || {}) };
  model.rev = snap.rev;
  return { added, removed, changed };
}

/* Apply one scan. Returns null when it is stale (at or below the snapshot's
 * rev, which happens when it was queued while the snapshot was being taken),
 * otherwise the event, so the caller animates each change exactly once. */
export function applyScan(model, ev, feedMax = 40) {
  if (typeof ev.rev === 'number' && ev.rev <= model.rev) return null;
  model.rev = ev.rev;
  model.counts[ev.result] = (model.counts[ev.result] || 0) + 1;
  if (ev.slot && ev.result !== 'unknown') {
    const prev = model.items[ev.slot];
    model.items[ev.slot] = { state: 'verified', t: ev.t, source: ev.source,
                             first: prev && prev.state === 'verified' ? prev.first : ev.t };
  }
  model.feed.unshift(ev);
  if (model.feed.length > feedMax) model.feed.length = feedMax;
  return ev;
}

export function stats(model, nSlots) {
  const vals = Object.values(model.items);
  const filled = vals.length;
  const verified = vals.filter(v => v.state === 'verified').length;
  const c = model.counts || {};
  const reads = (c.filled || 0) + (c.verified || 0) + (c.rescanned || 0);
  return { slots: nSlots, filled, verified, reads, unknown: c.unknown || 0,
           pct: nSlots ? Math.round(100 * filled / nSlots) : 0 };
}

/* ---------------------------------------------------------------- words */

export function fmtAgo(s) {
  if (!isFinite(s)) return 'never';
  if (s < 5) return 'just now';
  if (s < 60) return `${Math.floor(s)} s ago`;
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

export const RESULT_WORDS = {
  filled: 'Stored',
  verified: 'Verified',
  rescanned: 'Re-scanned',
  unknown: 'Unknown code',
};

/* Search: an exact code or slot id first, then a name that contains it. */
export function search(slots, q) {
  const s = (q || '').trim().toLowerCase();
  if (!s) return [];
  const exact = slots.filter(x => x.code.toLowerCase() === s || x.id.toLowerCase() === s);
  if (exact.length) return exact;
  return slots.filter(x => x.name.toLowerCase().includes(s) || x.code.toLowerCase().includes(s)
                         || x.rack.toLowerCase() === s);
}
