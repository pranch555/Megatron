// js_weld.mjs - the weld inspection page's pure logic, run under node against
// the REAL expanded layout (what /api/weld/layout serves).
//
//   node tests/js_weld.mjs <layout.json> <web/weld/weld_logic.js> <web/twin/twin_logic.js>
//
// Prints exactly one line of JSON, {"checks": [{name, ok, detail}, ...]}, and
// never throws past it: a crash inside a check becomes that check failing
// with the error message, and a crash outside every check becomes one more
// failing check, so the caller always has something to read.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const checks = [];
function check(name, ok, detail = '') {
  checks.push({ name, ok: !!ok, detail: String(detail) });
}
// Run one check body; an exception is that check failing, not the harness.
async function run(name, body) {
  try {
    const r = await body();
    check(name, r.ok, r.detail);
  } catch (e) {
    check(name, false, `threw: ${e && e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : e}`);
  }
}

const EXPORTS = ['RESULT_WORDS', 'applyInspection', 'applyWeldSnapshot', 'feedLine',
                 'gradeOf', 'searchWelds', 'weldStats'];

async function main() {
  const [, self, layoutPath, weldPath, twinPath] = process.argv;
  if (!layoutPath || !weldPath || !twinPath) {
    check('the harness was given a layout and both modules', false,
          'usage: node tests/js_weld.mjs <layout.json> <weld_logic.js> <twin_logic.js>');
    return;
  }
  const W = await import(pathToFileURL(weldPath).href);
  const T = await import(pathToFileURL(twinPath).href);
  const lay = JSON.parse(readFileSync(layoutPath, 'utf8'));
  const welds = lay.welds || [];
  const byId = Object.fromEntries(welds.map(w => [w.id, w]));
  const dock = [lay.dock.x, lay.dock.z];
  const obstacles = lay.obstacles || [];

  // Plan every route once; checks 1 and 2 read the same routes.
  const g = T.buildGrid(lay);
  const routes = welds.map(w => ({ w, p: T.planPath(g, dock, w.scan) }));

  // 1 ---------------------------------------------------------------------
  await run('every weld is reachable from the dock, no route segment crosses a blocked cell', () => {
    let blockedSegs = 0, straightFallbacks = 0, wrongEnd = 0, worst = 0;
    for (const { w, p } of routes) {
      for (let i = 1; i < p.length; i++) if (!T.lineFree(g, p[i - 1], p[i])) blockedSegs++;
      if (p.length === 2 && !T.lineFree(g, p[0], p[1])) straightFallbacks++;
      const last = p[p.length - 1];
      if (Math.hypot(last[0] - w.scan[0], last[1] - w.scan[1]) > 1e-9) wrongEnd++;
      worst = Math.max(worst, T.pathLength(p));
    }
    return { ok: welds.length === 48 && blockedSegs === 0 && straightFallbacks === 0 && wrongEnd === 0,
             detail: `welds ${welds.length}, blocked segments ${blockedSegs}, straight fallbacks `
                     + `${straightFallbacks}, wrong end ${wrongEnd}, longest ${worst.toFixed(1)} m` };
  });

  // 2 ---------------------------------------------------------------------
  // Against the RAW footprints, not the inflated grid the planner used, so a
  // planner bug and a grid bug cannot cancel out. 2 cm samples.
  await run('no route passes through a workpiece, bench or screen footprint', () => {
    let hits = 0, samples = 0;
    const where = [];
    for (const { w, p } of routes) {
      for (let i = 1; i < p.length; i++) {
        const n = Math.max(1, Math.ceil(Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) / 0.02));
        for (let k = 0; k <= n; k++) {
          const x = p[i - 1][0] + (p[i][0] - p[i - 1][0]) * k / n;
          const z = p[i - 1][1] + (p[i][1] - p[i - 1][1]) * k / n;
          samples++;
          const o = obstacles.find(([x0, z0, x1, z1]) => x > x0 && x < x1 && z > z0 && z < z1);
          if (o) { hits++; if (where.length < 3) where.push(`${w.id} at (${x.toFixed(2)}, ${z.toFixed(2)})`); }
        }
      }
    }
    return { ok: obstacles.length > 0 && hits === 0,
             detail: `${obstacles.length} footprints, ${samples} samples, ${hits} inside`
                     + (where.length ? `: ${where.join('; ')}` : '') };
  });

  // 3 ---------------------------------------------------------------------
  await run('buildGrid blocks the cell at the centre of every obstacle', () => {
    const free = [];
    for (const [x0, z0, x1, z1] of obstacles) {
      const ix = Math.floor((x0 + x1) / 2 / g.cell), iz = Math.floor((z0 + z1) / 2 / g.cell);
      if (!g.blocked[iz * g.nx + ix]) free.push([x0, z0, x1, z1].join(','));
    }
    return { ok: obstacles.length > 0 && free.length === 0,
             detail: `${obstacles.length} obstacles, ${free.length} centres free ${free.join(' ')}` };
  });

  // 4 ---------------------------------------------------------------------
  await run('an inspection at or below the snapshot rev is dropped, above it applied once', () => {
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 10, items: { 'P1-1': { state: 'pass', defect: '' } },
                             feed: [], counts: {}, amr: {} });
    const ev = { rev: 11, twin: 'weld', result: 'pass', reinspect: false, code: byId['P1-2'].code,
                 weld: 'P1-2', name: 'Girth weld 2', zone: '1', grade: 'pass', defect: '', t: 5,
                 item: { state: 'pass', defect: '', t: 5, first: 5, source: 'amr', graded_by: 'demo', n: 1 } };
    const stale = W.applyInspection(m, { ...ev, rev: 10 });
    const fresh = W.applyInspection(m, ev);
    const again = W.applyInspection(m, ev);
    const ok = stale === null && fresh === ev && again === null && m.rev === 11
      && m.counts.pass === 1 && m.feed.length === 1 && W.gradeOf(m.items['P1-2']) === 'pass';
    return { ok, detail: `stale ${stale === null}, fresh ${fresh === ev}, again ${again === null}, `
                         + `rev ${m.rev}, pass ${m.counts.pass}, feed ${m.feed.length}` };
  });

  // 5 ---------------------------------------------------------------------
  await run('a re-inspection bumps the re-check count and replaces the stored record', () => {
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 3, feed: [], counts: { pass: 1 }, amr: {},
                             items: { 'B2-2': { state: 'pass', defect: '', t: 1, first: 1, n: 1 } } });
    const item = { state: 'fail', defect: 'Porosity', t: 9, first: 1, source: 'amr', graded_by: 'amr', n: 2 };
    const r = W.applyInspection(m, { rev: 4, result: 'fail', reinspect: true, code: byId['B2-2'].code,
                                     weld: 'B2-2', zone: '2', grade: 'fail', defect: 'Porosity', t: 9, item });
    const it = m.items['B2-2'];
    const ok = !!r && m.counts.reinspect === 1 && m.counts.fail === 1 && m.counts.pass === 1
      && it.n === 2 && it.state === 'fail' && it.defect === 'Porosity' && it.first === 1
      && it !== item;                                    // a copy, not the event's own object
    return { ok, detail: `reinspect ${m.counts.reinspect}, record ${JSON.stringify(it)}` };
  });

  await run('an inspection without a stored record still records the grade', () => {
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 0, items: {}, feed: [], counts: {}, amr: {} });
    W.applyInspection(m, { rev: 1, result: 'fail', reinspect: false, code: 'x', weld: 'S1-2',
                           grade: 'fail', defect: 'Crack', t: 20, source: 'amr', graded_by: 'demo' });
    const a = { ...m.items['S1-2'] };
    W.applyInspection(m, { rev: 2, result: 'pass', reinspect: true, code: 'x', weld: 'S1-2',
                           grade: 'pass', defect: '', t: 30, source: 'amr', graded_by: 'amr' });
    const b = m.items['S1-2'];
    const ok = a.state === 'fail' && a.defect === 'Crack' && a.n === 1 && a.first === 20
      && b.state === 'pass' && b.defect === '' && b.n === 2 && b.first === 20 && b.t === 30
      && m.counts.reinspect === 1;
    return { ok, detail: `first ${JSON.stringify(a)}, then ${JSON.stringify(b)}` };
  });

  await run('an unknown code is counted and fed but stores no record', () => {
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 0, items: {}, feed: [], counts: {}, amr: {} });
    W.applyInspection(m, { rev: 1, result: 'unknown', reinspect: false, code: 'NOPE-1', t: 1 });
    return { ok: Object.keys(m.items).length === 0 && m.counts.unknown === 1 && m.feed.length === 1,
             detail: `items ${Object.keys(m.items).length}, unknown ${m.counts.unknown}, feed ${m.feed.length}` };
  });

  await run('the feed is newest first and trimmed to feedMax', () => {
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 0, items: {}, feed: [], counts: {}, amr: {} });
    for (let r = 1; r <= 7; r++) W.applyInspection(m, { rev: r, result: 'unknown', code: `C${r}` }, 5);
    const codes = m.feed.map(e => e.code);
    return { ok: codes.join() === 'C7,C6,C5,C4,C3', detail: codes.join(',') };
  });

  // 6 ---------------------------------------------------------------------
  await run('a snapshot reports exactly what was added, removed and changed, defect text included', () => {
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 1, feed: [], counts: {}, amr: {}, items: {
      'P1-1': { state: 'pass', defect: '' },
      'P1-2': { state: 'fail', defect: 'Porosity' },
      'P1-3': { state: 'pass', defect: '' },
      'P2-1': { state: 'pass', defect: '' },
    } });
    const d = W.applyWeldSnapshot(m, { rev: 2, feed: [], counts: {}, amr: {}, items: {
      'P1-1': { state: 'pass', defect: '', t: 99, n: 4 },   // other fields only: not a change
      'P1-2': { state: 'fail', defect: 'Crack' },            // defect text only
      'P2-1': { state: 'fail', defect: 'Undercut' },         // state
      'B1-1': { state: 'pass', defect: '' },
    } });
    const ok = JSON.stringify(d) === JSON.stringify({ added: ['B1-1'], removed: ['P1-3'],
                                                      changed: ['P1-2', 'P2-1'] })
      && m.rev === 2 && Object.keys(m.items).length === 4;
    return { ok, detail: JSON.stringify(d) };
  });

  // 7 ---------------------------------------------------------------------
  await run('weldStats: totals, percentages, top defect tie-break and per-zone rows', () => {
    const empty = W.weldStats(T.emptyModel(), welds, lay.zones);
    const m = T.emptyModel();
    m.items = {
      'P1-1': { state: 'pass', defect: '' },
      'P1-2': { state: 'fail', defect: 'Porosity' },
      'B1-1': { state: 'fail', defect: 'Crack' },
      'B1-2': { state: 'fail', defect: 'Porosity' },
      'S1-1': { state: 'fail', defect: 'Crack' },
      'S1-2': { state: 'pass', defect: '' },
      'S1-3': { state: 'fail', defect: 'Undercut' },
      'GONE-9': { state: 'fail', defect: 'Aardvark' },      // not in the layout: ignored
    };
    m.counts = { pass: 3, fail: 6, unknown: 2, reinspect: 1 };
    const s = W.weldStats(m, welds, lay.zones);
    const sum = k => s.zones.reduce((a, z) => a + z[k], 0);
    const zids = s.zones.map(z => z.id).join();
    const titles = s.zones.map(z => z.title).join('|');
    const z1 = s.zones[0], z2 = s.zones[1], z3 = s.zones[2];
    // 300 synthetic welds: plain rounding would say 100% at 299 and 0% at 1.
    const many = Array.from({ length: 300 }, (_, i) => ({ id: `X-${i}`, zone: '1' }));
    const mm = T.emptyModel();
    for (let i = 0; i < 299; i++) mm.items[`X-${i}`] = { state: i ? 'pass' : 'fail', defect: i ? '' : 'Crack' };
    const nearly = W.weldStats(mm, many, []);
    const one = W.weldStats({ items: { 'X-0': { state: 'pass' } }, counts: {} }, many, []);
    const fails = [];
    const want = (name, got, exp) => { if (got !== exp) fails.push(`${name} ${got} != ${exp}`); };
    want('empty passRate', empty.passRate, null);
    want('empty inspected', empty.inspected, 0);
    want('empty pct', empty.pct, 0);
    want('empty topDefect', empty.topDefect, null);
    want('empty pending', empty.pending, 48);
    want('total', s.total, 48);
    want('inspected', s.inspected, 7);
    want('passed', s.passed, 2);
    want('failed', s.failed, 5);
    want('pending', s.pending, 41);
    want('pct', s.pct, 15);                      // 7 / 48 = 14.6
    want('passRate', s.passRate, 29);            // 2 / 7 = 28.6
    want('reads', s.reads, 9);
    want('unknown', s.unknown, 2);
    want('reinspected', s.reinspected, 1);
    want('topDefect', JSON.stringify(s.topDefect), JSON.stringify({ name: 'Crack', n: 2 }));
    want('zone order', zids, '1,2,3');
    want('zone titles', titles, 'Pipe spools|Structural|Plate seams');
    want('zone totals', sum('total'), s.total);
    want('zone inspected', sum('inspected'), s.inspected);
    want('zone passed', sum('passed'), s.passed);
    want('zone failed', sum('failed'), s.failed);
    want('z1', [z1.total, z1.inspected, z1.passed, z1.failed, z1.pct].join(), '12,2,1,1,17');
    want('z2', [z2.total, z2.inspected, z2.passed, z2.failed, z2.pct].join(), '18,2,0,2,11');
    want('z3', [z3.total, z3.inspected, z3.passed, z3.failed, z3.pct].join(), '18,3,1,2,17');
    want('z1 label', z1.label, 'ZONE 1');
    want('299 of 300 pct', nearly.pct, 99);
    want('298 of 299 passRate', nearly.passRate, 99);
    want('1 of 300 pct', one.pct, 1);
    want('integer pct', Number.isInteger(s.pct) && Number.isInteger(s.passRate), true);
    return { ok: fails.length === 0, detail: fails.length ? fails.join('; ') : JSON.stringify(s) };
  });

  // 8 ---------------------------------------------------------------------
  await run('searchWelds: code, weld id, station, zone, defect, nonsense and empty', () => {
    const items = {
      'P1-3': { state: 'fail', defect: 'Porosity' },
      'B5-3': { state: 'fail', defect: 'Porosity' },
      'S1-2': { state: 'pass', defect: '' },                // had porosity once, passed since
      'S4-1': { state: 'pass', defect: 'Porosity' },        // stale text on a pass: not a hit
      'B1-2': { state: 'fail', defect: 'Crack' },
    };
    const ids = q => W.searchWelds(welds, q, items).map(w => w.id);
    const c = welds[20];
    const r = {
      code: ids(c.code), codeLower: ids(` ${c.code.toLowerCase()} `), id: ids('p2-3'),
      station: ids(' B2 '), zone3: ids('zone 3').length, z1: ids('z1').length, zone2: ids('Zone2').length,
      poros: ids('poros'), crack: ids('CRACK'), process: ids('gtaw').length,
      none: ids('zzzz-nothing').length, empty: ids('   ').length, nul: W.searchWelds(welds, null, items).length,
    };
    const roundOrder = ids('girth').every((id, i, a) => !i
      || welds.findIndex(w => w.id === a[i - 1]) < welds.findIndex(w => w.id === id));
    const ok = r.code.join() === c.id && r.codeLower.join() === c.id && r.id.join() === 'P2-3'
      && r.station.join() === 'B2-1,B2-2,B2-3' && r.zone3 === 18 && r.z1 === 12 && r.zone2 === 18
      && r.poros.join() === 'P1-3,B5-3' && r.crack.join() === 'B1-2' && r.process === 12
      && r.none === 0 && r.empty === 0 && r.nul === 0 && roundOrder;
    return { ok, detail: JSON.stringify({ ...r, roundOrder }) };
  });

  // 9 ---------------------------------------------------------------------
  await run('feedLine words a pass, a defect, a re-check and an unknown code', () => {
    const base = { code: 'WLD-30014', weld: 'B1-2', name: 'Stiffener fillet 2', zone: '2' };
    const pass = W.feedLine({ ...base, result: 'pass', reinspect: false, defect: '' });
    const fail = W.feedLine({ ...base, result: 'fail', reinspect: false, defect: 'Crack' });
    const re = W.feedLine({ ...base, result: 'fail', reinspect: true, defect: 'Crack' });
    const unk = W.feedLine({ result: 'unknown', reinspect: false, code: 'ABC-1' });
    const ok = pass.kind === 'pass' && pass.word === 'Pass' && pass.title === 'Stiffener fillet 2 · B1-2'
      && pass.meta === 'WLD-30014 · Zone 2'
      && fail.kind === 'fail' && fail.word === 'Defect' && fail.meta === 'WLD-30014 · Zone 2 · Crack'
      && re.word.startsWith('Re-check') && re.word === 'Re-check: Defect' && re.kind === 'fail'
      && unk.kind === 'unknown' && unk.word === 'Unknown code' && unk.title === 'Unknown code'
      && unk.meta === 'ABC-1 not in the weld catalogue';
    return { ok, detail: JSON.stringify({ pass, fail, re, unk }) };
  });

  // 10 --------------------------------------------------------------------
  // The warehouse has no `obstacles` key. Its grid must not depend on whether
  // the key is absent or empty, and must match the pre-change algorithm
  // (floor edge plus inflated racks), rebuilt here independently.
  const rackLayout = { floor: lay.floor,
                       racks: obstacles.map(([x0, z0, x1, z1]) => ({ x0, z0, x1, z1 })) };
  await run('twin_logic: a layout without obstacles builds the same grid as before', () => {
    const absent = T.buildGrid({ ...rackLayout, obstacles: undefined });
    const empty = T.buildGrid({ ...rackLayout, obstacles: [] });
    const count = gr => gr.blocked.reduce((a, v) => a + v, 0);
    // Reference: the pre-change buildGrid, racks and floor edge only.
    const cell = 0.25, inflate = 0.45, Wd = lay.floor.w, D = lay.floor.d;
    const nx = Math.ceil(Wd / cell), nz = Math.ceil(D / cell);
    const ref = new Uint8Array(nx * nz);
    for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
      const x = (ix + 0.5) * cell, z = (iz + 0.5) * cell;
      if (x < inflate || z < inflate || x > Wd - inflate || z > D - inflate) ref[iz * nx + ix] = 1;
    }
    for (const r of rackLayout.racks) {
      const a = Math.max(0, Math.floor((r.x0 - inflate) / cell)), b = Math.min(nx - 1, Math.floor((r.x1 + inflate) / cell));
      const c = Math.max(0, Math.floor((r.z0 - inflate) / cell)), e = Math.min(nz - 1, Math.floor((r.z1 + inflate) / cell));
      for (let iz = c; iz <= e; iz++) for (let ix = a; ix <= b; ix++) ref[iz * nx + ix] = 1;
    }
    const same = absent.blocked.every((v, i) => v === ref[i]);
    return { ok: count(absent) === count(empty) && count(absent) > 0 && same,
             detail: `absent ${count(absent)}, empty ${count(empty)}, reference ${count({ blocked: ref })}, `
                     + `cell for cell ${same}` };
  });

  await run('twin_logic: obstacles are inflated exactly like racks', () => {
    const asRacks = T.buildGrid(rackLayout);
    const asObst = T.buildGrid({ floor: lay.floor, obstacles });
    const diff = asRacks.blocked.reduce((a, v, i) => a + (v !== asObst.blocked[i] ? 1 : 0), 0);
    return { ok: diff === 0, detail: `${diff} cells differ of ${asRacks.blocked.length}` };
  });

  // The contract the drawing code is written against ---------------------
  await run('weld_logic exports exactly the agreed names', () => {
    const got = Object.keys(W).sort();
    const words = JSON.stringify(W.RESULT_WORDS);
    const ok = got.join() === EXPORTS.join()
      && words === JSON.stringify({ pass: 'Pass', fail: 'Defect', unknown: 'Unknown code' });
    return { ok, detail: `${got.join(', ')}; RESULT_WORDS ${words}` };
  });

  await run('gradeOf reads pending, pass and fail', () => {
    const r = [W.gradeOf(undefined), W.gradeOf(null), W.gradeOf({ state: 'pass' }),
               W.gradeOf({ state: 'fail', defect: 'Crack' }), W.gradeOf({ state: 'verified' })];
    return { ok: r.join() === 'pending,pending,pass,fail,pending', detail: r.join() };
  });

  // House rule: hyphens only, no em or en dashes in code, comments or strings.
  await run('no em or en dashes in weld_logic.js or this harness', () => {
    const bad = [];
    for (const f of [weldPath, self]) {
      readFileSync(f, 'utf8').split('\n').forEach((line, i) => {
        if (/[\u2013\u2014]/.test(line)) bad.push(`${f}:${i + 1}`);
      });
    }
    return { ok: bad.length === 0, detail: bad.join(' ') || 'none' };
  });
}

try {
  await main();
} catch (e) {
  check('the harness ran to the end', false, `threw: ${e && e.message ? e.message : e}`);
}
console.log(JSON.stringify({ checks }));
