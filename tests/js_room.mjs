// js_room.mjs - the room twin page's logic, run under node against the
// expanded layout (what /api/room/layout serves).
//
//   node tests/js_room.mjs <layout.json> <web/weld/weld_logic.js> <web/twin/twin_logic.js>
//
// The room's live job is weld inspection under the weld bay's contract, so
// its page reuses web/weld/weld_logic.js rather than a logic module of its
// own; this harness checks that module against the ROOM's layout, and that
// the pretend AMR can actually drive the room.
//
// Prints exactly one line of JSON, {"checks": [{name, ok, detail}, ...]}, and
// never throws past it: a crash inside a check becomes that check failing
// with the error message, and a crash outside every check becomes one more
// failing check, so the caller always has something to read.
//
// The routes are planned on the grid the PAGE builds, twin_logic.buildGrid
// with the layout's own ui.cell and ui.inflate (the room is 5.2 m square, so
// its cells are centimetres, not the warehouse's 25), over `obstacles`, which
// holds every furniture box AND every taped zone: the AMR drives around the
// zones, never over the coupons lying in them.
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

const f2 = v => Number(v).toFixed(2);

async function main() {
  const [, self, layoutPath, weldPath, twinPath] = process.argv;
  if (!layoutPath || !weldPath || !twinPath) {
    check('the harness was given a layout and both modules', false,
          'usage: node tests/js_room.mjs <layout.json> <weld_logic.js> <twin_logic.js>');
    return;
  }
  const W = await import(pathToFileURL(weldPath).href);
  const T = await import(pathToFileURL(twinPath).href);
  const lay = JSON.parse(readFileSync(layoutPath, 'utf8'));
  const welds = lay.welds || [];
  const zones = lay.zones || [];
  const dock = [lay.dock.x, lay.dock.z];
  const obstacles = lay.obstacles || [];
  const ui = lay.ui || {};
  // Exactly what twin_kit does: `ui().cell ?? 0.25, ui().inflate ?? 0.45`.
  const cell = ui.cell ?? 0.25, inflate = ui.inflate ?? 0.45;
  const g = T.buildGrid(lay, cell, inflate);
  const W_ = lay.floor.w, D = lay.floor.d;

  // Name an obstacle by the furniture or zone it came from, so a failure
  // says WHAT seals a scan point in.
  const furn = lay.furniture || [];
  const same = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-9);
  const nameOf = o => {
    const f = furn.find(q => q.box && same(q.box, o));
    if (f) return `${f.id} [${o.map(f2).join(', ')}]`;
    const z = zones.find(q => same([q.x0, q.z0, q.x1, q.z1], o));
    return `${z ? `zone ${z.id}` : 'obstacle'} [${o.map(f2).join(', ')}]`;
  };
  const cellOf = (x, z) => [Math.min(g.nx - 1, Math.max(0, Math.floor(x / g.cell))),
                            Math.min(g.nz - 1, Math.max(0, Math.floor(z / g.cell)))];
  const isBlocked = (x, z) => { const [ix, iz] = cellOf(x, z); return !!g.blocked[iz * g.nx + ix]; };
  // What blocks the cell a point falls in: inflated obstacles, or the floor edge.
  const why = (x, z) => {
    const [ix, iz] = cellOf(x, z);
    const cx = (ix + 0.5) * g.cell, cz = (iz + 0.5) * g.cell;
    const by = obstacles.filter(([x0, z0, x1, z1]) =>
      ix >= Math.max(0, Math.floor((x0 - inflate) / g.cell)) && ix <= Math.floor((x1 + inflate) / g.cell)
      && iz >= Math.max(0, Math.floor((z0 - inflate) / g.cell)) && iz <= Math.floor((z1 + inflate) / g.cell)).map(nameOf);
    if (cx < inflate || cz < inflate || cx > W_ - inflate || cz > D - inflate) by.push('the floor edge');
    return by.join(' + ') || 'nothing (?)';
  };
  // Distance from a point to an axis-aligned box, 0 inside.
  const boxDist = (x, z, [x0, z0, x1, z1]) =>
    Math.hypot(Math.max(x0 - x, 0, x - x1), Math.max(z0 - z, 0, z - z1));
  // Walk a route at 1 cm; count samples strictly inside a raw footprint or
  // zone and keep the smallest clearance to any of them.
  const walk = (p, label, hitsOut) => {
    let hits = 0, samples = 0, clear = Infinity;
    for (let i = 1; i < p.length; i++) {
      const n = Math.max(1, Math.ceil(Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) / 0.01));
      for (let k = 0; k <= n; k++) {
        const x = p[i - 1][0] + (p[i][0] - p[i - 1][0]) * k / n;
        const z = p[i - 1][1] + (p[i][1] - p[i - 1][1]) * k / n;
        samples++;
        for (const o of obstacles) {
          const d = boxDist(x, z, o);
          if (d < clear) clear = d;
          if (x > o[0] && x < o[2] && z > o[1] && z < o[3]) {
            hits++;
            if (hitsOut.length < 4) hitsOut.push(`${label} at (${f2(x)}, ${f2(z)}) inside ${nameOf(o)}`);
            break;
          }
        }
      }
    }
    return { hits, samples, clear };
  };
  const blockedSegs = p => {
    const segs = [];
    for (let i = 1; i < p.length; i++) if (!T.lineFree(g, p[i - 1], p[i])) segs.push(i);
    return segs;
  };

  // Every leg the pretend AMR can drive: the dock to each scan point and
  // back, and every scan point to every other (it does not go home between
  // reads). Planned once; checks 1 to 3 read the same routes.
  const pts = [['dock', dock], ...welds.map(w => [w.id, w.scan])];
  const legs = [];
  for (const [na, pa] of pts) {
    for (const [nb, pb] of pts) if (na !== nb) legs.push({ na, nb, pa, pb, p: T.planPath(g, pa, pb) });
  }
  const fromDock = legs.filter(l => l.na === 'dock');

  // 1 ---------------------------------------------------------------------
  await run('every weld is reachable from the dock: no blocked segment, no straight-line fallback', () => {
    const bad = [];
    let worst = 0;
    for (const { nb, pb, p } of fromDock) {
      const segs = blockedSegs(p);
      const fallback = p.length === 2 && !T.lineFree(g, p[0], p[1]);
      const last = p[p.length - 1], first = p[0];
      const ends = Math.hypot(last[0] - pb[0], last[1] - pb[1]) < 1e-9
                && Math.hypot(first[0] - dock[0], first[1] - dock[1]) < 1e-9;
      if (fallback) bad.push(`${nb}: NO ROUTE, straight-line fallback (${f2(dock[0])}, ${f2(dock[1])}) -> `
                             + `(${f2(pb[0])}, ${f2(pb[1])})`);
      else if (segs.length) bad.push(`${nb}: segment ${segs.join(',')} crosses a blocked cell`);
      if (!ends) bad.push(`${nb}: route does not run dock to scan point`);
      worst = Math.max(worst, T.pathLength(p));
    }
    return { ok: welds.length > 0 && fromDock.length === welds.length && bad.length === 0,
             detail: `welds ${welds.length}, grid ${g.nx}x${g.nz} at ${cell} m, inflate ${inflate} m, `
                     + `longest ${worst.toFixed(2)} m` + (bad.length ? `; ${bad.join('; ')}` : '') };
  });

  // 2 ---------------------------------------------------------------------
  await run('every scan-to-scan and back-to-dock leg is clear on the grid', () => {
    const bad = legs.filter(l => l.na !== 'dock')
      .filter(l => blockedSegs(l.p).length || (l.p.length === 2 && !T.lineFree(g, l.p[0], l.p[1])))
      .map(l => `${l.na}->${l.nb}`);
    const n = legs.length - fromDock.length;
    return { ok: n === welds.length * welds.length && bad.length === 0,
             detail: `${n} legs, ${bad.length} cross a blocked cell`
                     + (bad.length ? ` (${bad.slice(0, 8).join(', ')}${bad.length > 8 ? ', ...' : ''})` : '') };
  });

  // 3 ---------------------------------------------------------------------
  // Against the RAW furniture boxes and zone rectangles, not the inflated
  // grid the planner used, so a planner bug and a grid bug cannot cancel
  // out. Every leg, 1 cm samples.
  await run('no route enters a furniture box or a taped zone', () => {
    const where = [];
    let hits = 0, samples = 0, clear = Infinity;
    for (const l of legs) {
      const r = walk(l.p, `${l.na}->${l.nb}`, where);
      hits += r.hits; samples += r.samples; clear = Math.min(clear, r.clear);
    }
    const nz = obstacles.filter(o => zones.some(z => same([z.x0, z.z0, z.x1, z.z1], o))).length;
    return { ok: obstacles.length > 0 && nz === zones.length && hits === 0,
             detail: `${obstacles.length} obstacles (${nz} of them zones), ${legs.length} legs, ${samples} samples, `
                     + `${hits} inside, closest pass ${clear.toFixed(3)} m` + (where.length ? `: ${where.join('; ')}` : '') };
  });

  // 4 ---------------------------------------------------------------------
  // planPath quietly moves a blocked start or end to the nearest free cell,
  // which would draw the AMR stopping somewhere other than the scan point.
  await run('every scan point, and the dock, sits in a free cell', () => {
    const bad = [];
    for (const [n, p] of pts) {
      if (isBlocked(p[0], p[1])) bad.push(`${n} (${f2(p[0])}, ${f2(p[1])}) blocked by ${why(p[0], p[1])}`);
    }
    return { ok: welds.length > 0 && bad.length === 0,
             detail: bad.length ? bad.join('; ') : `${welds.length} scan points and the dock are free` };
  });

  await run('buildGrid blocks the centre of every obstacle, zones included', () => {
    const free = obstacles.filter(([x0, z0, x1, z1]) => !isBlocked((x0 + x1) / 2, (z0 + z1) / 2)).map(nameOf);
    return { ok: obstacles.length > 0 && free.length === 0,
             detail: `${obstacles.length} obstacles, ${free.length} centres free ${free.join(' ')}` };
  });

  // 5 ---------------------------------------------------------------------
  await run('weldStats on the room: every zone in the layout order, with its title and its welds', () => {
    const fails = [];
    const want = (name, got, exp) => { if (got !== exp) fails.push(`${name} ${got} != ${exp}`); };
    const firstSeen = [];
    for (const w of welds) if (!firstSeen.includes(String(w.zone))) firstSeen.push(String(w.zone));
    const per = id => welds.filter(w => String(w.zone) === String(id)).length;
    const s = W.weldStats(T.emptyModel(), welds, zones);
    want('total', s.total, welds.length);
    want('pending', s.pending, welds.length);
    want('inspected', s.inspected, 0);
    want('zone count', s.zones.length, zones.length);
    want('zone order', s.zones.map(z => String(z.id)).join(), zones.map(z => String(z.id)).join());
    want('zone order is the round order', s.zones.map(z => String(z.id)).join(), firstSeen.join());
    want('zone titles', s.zones.map(z => z.title).join('|'), zones.map(z => z.title).join('|'));
    want('zone labels', s.zones.map(z => z.label).join('|'), zones.map(z => z.label).join('|'));
    want('zone totals', s.zones.map(z => z.total).join(), zones.map(z => per(z.id)).join());
    want('zone sum', s.zones.reduce((t, z) => t + z.total, 0), s.total);
    // The demo room is 4 zones of 3 coupons; said here as well as derived, so
    // a layout that silently lost a zone fails by name.
    want('4 zones x 3 welds', `${zones.length}x${zones.map(z => per(z.id)).join('/')}`, '4x3/3/3/3');
    const m = T.emptyModel();
    m.items = { [welds[0].id]: { state: 'fail', defect: 'Porosity' }, [welds[1].id]: { state: 'pass', defect: '' } };
    const t = W.weldStats(m, welds, zones);
    const z0 = t.zones.find(z => String(z.id) === String(welds[0].zone));
    want('one zone inspected', z0 && [z0.inspected, z0.passed, z0.failed].join(), '2,1,1');
    return { ok: fails.length === 0, detail: fails.length ? fails.join('; ') : JSON.stringify(s.zones) };
  });

  // 6 ---------------------------------------------------------------------
  await run('searchWelds on the room: "zone 2", "z4", an exact code, a station id', () => {
    const ids = q => W.searchWelds(welds, q, {}).map(w => w.id);
    const inZone = id => welds.filter(w => String(w.zone) === id).map(w => w.id).join();
    const c = welds[welds.length - 1], st = welds[4];
    const r = { zone2: ids('zone 2'), z4: ids('z4'), code: ids(` ${c.code.toLowerCase()} `),
                station: ids(st.station), none: ids('zzzz-nothing').length };
    const ok = r.zone2.length === 3 && r.zone2.join() === inZone('2')
      && r.z4.length === 3 && r.z4.join() === inZone('4')
      && r.code.join() === c.id && r.station.join() === st.id && st.station === st.id && r.none === 0;
    return { ok, detail: JSON.stringify(r) };
  });

  // 7 ---------------------------------------------------------------------
  // The events below are the server's room events: the weld bay's keys,
  // twin "room". feedLine and applyInspection must read them unchanged.
  const ev = (w, rev, result, extra = {}) => ({
    rev, twin: 'room', result, reinspect: false, code: w.code, source: 'amr', t: rev, server_now: rev,
    weld: w.id, name: w.name, label: w.label, zone: w.zone, station: w.station, type: w.type,
    grade: result, defect: result === 'fail' ? 'Undercut' : '', graded_by: 'demo',
    item: { state: result, defect: result === 'fail' ? 'Undercut' : '', t: rev, first: rev,
            source: 'amr', graded_by: 'demo', n: 1 }, ...extra });

  await run('feedLine words a room pass, defect, re-check and unknown code', () => {
    const w = welds[3];
    const pass = W.feedLine(ev(w, 1, 'pass'));
    const fail = W.feedLine(ev(w, 2, 'fail'));
    const re = W.feedLine(ev(w, 3, 'fail', { reinspect: true }));
    const unk = W.feedLine({ rev: 4, twin: 'room', result: 'unknown', reinspect: false, code: 'ABC-1' });
    const title = `${w.name} · ${w.id}`, meta = `${w.code} · Zone ${w.zone}`;
    const ok = pass.kind === 'pass' && pass.word === 'Pass' && pass.title === title && pass.meta === meta
      && fail.kind === 'fail' && fail.word === 'Defect' && fail.meta === `${meta} · Undercut`
      && re.word === 'Re-check: Defect' && re.kind === 'fail'
      && unk.kind === 'unknown' && unk.title === 'Unknown code';
    return { ok, detail: JSON.stringify({ pass, fail, re, unk }) };
  });

  await run('applyInspection takes a room event: stale dropped, the stored record copied', () => {
    const w = welds[5];
    const m = T.emptyModel();
    W.applyWeldSnapshot(m, { rev: 10, items: {}, feed: [], counts: {}, amr: {} });
    const e = ev(w, 11, 'fail');
    const stale = W.applyInspection(m, { ...e, rev: 10 });
    const fresh = W.applyInspection(m, e);
    const again = W.applyInspection(m, e);
    const it = m.items[w.id];
    const ok = stale === null && fresh === e && again === null && m.rev === 11
      && W.gradeOf(it) === 'fail' && it.defect === 'Undercut' && it !== e.item
      && m.counts.fail === 1 && m.feed.length === 1;
    return { ok, detail: `stale ${stale === null}, fresh ${fresh === e}, again ${again === null}, `
                         + `record ${JSON.stringify(it)}` };
  });

  // 8 ---------------------------------------------------------------------
  // House rule: hyphens only, no em or en dashes in code, comments or strings.
  await run('no em or en dashes in this harness', () => {
    const bad = [];
    readFileSync(self, 'utf8').split('\n').forEach((line, i) => {
      if (/[\u2013\u2014]/.test(line)) bad.push(`${self}:${i + 1}`);
    });
    return { ok: bad.length === 0, detail: bad.join(' ') || 'none' };
  });
}

try {
  await main();
} catch (e) {
  check('the harness ran to the end', false, `threw: ${e && e.message ? e.message : e}`);
}
console.log(JSON.stringify({ checks }));
