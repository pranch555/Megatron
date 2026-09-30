// js_twin.mjs - the twin page's pure logic, run under node against the REAL
// expanded layout. Called by tests/test_twin.py with the layout JSON path;
// prints one JSON object of results and never throws past it.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const [, , layoutPath, logicPath] = process.argv;
const L = await import(pathToFileURL(logicPath).href);
const lay = JSON.parse(readFileSync(layoutPath, 'utf8'));
const out = {};

// 1. Every slot reachable from the dock, and no route segment crosses a rack.
const g = L.buildGrid(lay);
let blockedSegs = 0, straightFallbacks = 0, worst = 0;
for (const s of lay.slots) {
  const p = L.planPath(g, [lay.dock.x, lay.dock.z], s.scan);
  for (let i = 1; i < p.length; i++) if (!L.lineFree(g, p[i - 1], p[i])) blockedSegs++;
  if (p.length === 2 && !L.lineFree(g, p[0], p[1])) straightFallbacks++;
  worst = Math.max(worst, L.pathLength(p));
}
out.routes = { slots: lay.slots.length, blockedSegs, straightFallbacks, worst };

// 2. A route never passes through a rack's footprint (checked against the
//    raw rectangles, not the inflated grid the planner used).
let throughRack = 0;
for (const s of lay.slots.filter((_, i) => i % 7 === 0)) {
  const p = L.planPath(g, [lay.dock.x, lay.dock.z], s.scan);
  for (let i = 1; i < p.length; i++) {
    for (let k = 0; k <= 40; k++) {
      const x = p[i - 1][0] + (p[i][0] - p[i - 1][0]) * k / 40;
      const z = p[i - 1][1] + (p[i][1] - p[i - 1][1]) * k / 40;
      if (lay.racks.some(r => x > r.x0 && x < r.x1 && z > r.z0 && z < r.z1)) throughRack++;
    }
  }
}
out.throughRack = throughRack;

// 3. Event order: a scan at or below the snapshot's rev is dropped, one
//    above it is applied exactly once.
const m = L.emptyModel();
const d = L.applySnapshot(m, { rev: 10, items: { 'A1-01-1': { state: 'stock' } }, feed: [], counts: {}, amr: {} });
const stale = L.applyScan(m, { rev: 10, result: 'filled', slot: 'A1-01-2', t: 1 });
const fresh = L.applyScan(m, { rev: 11, result: 'filled', slot: 'A1-01-2', t: 2 });
const again = L.applyScan(m, { rev: 11, result: 'filled', slot: 'A1-01-2', t: 2 });
out.order = { added: d.added, stale: stale === null, fresh: !!fresh, again: again === null,
              items: Object.keys(m.items).sort(), filled: m.counts.filled, feed: m.feed.length };

// 4. A second snapshot reports exactly what changed.
const d2 = L.applySnapshot(m, { rev: 20, items: { 'A1-01-1': { state: 'verified' }, 'B1-01-1': { state: 'stock' } }, feed: [], counts: {}, amr: {} });
out.diff = { added: d2.added, removed: d2.removed, changed: d2.changed };

// 5. "How long ago" is on the SERVER's clock: a browser 100 s fast still
//    says "just now" for an event the server stamped a second ago.
const m2 = L.emptyModel();
L.touch(m2, { server_now: 1000 }, 1100);
out.clock = { ago: L.fmtAgo(L.serverNow(m2, 1101) - 1000) };

// 6. Search: exact code, exact slot, name, rack.
const s0 = lay.slots[17];
out.search = {
  code: L.search(lay.slots, s0.code).map(x => x.id),
  slot: L.search(lay.slots, s0.id).map(x => x.id),
  rack: L.search(lay.slots, 'b2').length,
  none: L.search(lay.slots, 'zzzz-nothing').length,
  expect: s0.id,
};
out.fmt = [L.fmtAgo(0), L.fmtAgo(30), L.fmtAgo(125), L.fmtAgo(7200), L.fmtAgo(Infinity)];
console.log(JSON.stringify(out));
