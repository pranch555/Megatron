// js_home.mjs - the doors page's pure logic (web/home/home_logic.js), run under
// node against the REAL layouts the twin server serves and the REAL fan
// geometry it relays from sensor_fan.
//
//   node tests/js_home.mjs <home_logic.js> <inputs.json>
//
// inputs.json: {"layouts": {"warehouse": ..., "weld": ..., "room": ...}, "fan": {...}}
// Prints exactly one line of JSON, {"checks": [{name, ok, detail}, ...]}, and
// never throws past it (the same contract as js_weld.mjs).
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const checks = [];
function check(name, ok, detail = '') { checks.push({ name, ok: !!ok, detail: String(detail) }); }
async function run(name, body) {
  try { const r = await body(); check(name, r.ok, r.detail); } catch (e) {
    check(name, false, `threw: ${e && e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : e}`);
  }
}

// A deterministic picker, so a failure reproduces.
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

function warehouseState(lay) {
  const r = rng(3), items = {}; let filled = 0, verified = 0;
  for (const s of lay.slots) {
    const u = r();
    if (u < 0.3) { items[s.id] = { state: 'verified' }; filled++; verified++; } else if (u < 0.6) { items[s.id] = { state: 'stock' }; filled++; }
  }
  return { rev: 7, items, stats: { slots: lay.slots.length, filled, verified }, amr: { online: false } };
}
function weldState(lay) {
  const r = rng(5), items = {}; let pass = 0, fail = 0;
  for (const w of lay.welds) {
    const u = r();
    if (u < 0.4) { items[w.id] = { state: 'pass' }; pass++; } else if (u < 0.55) { items[w.id] = { state: 'fail' }; fail++; }
  }
  return { rev: 3, items, stats: { welds: lay.welds.length, inspected: pass + fail, passed: pass, failed: fail }, amr: { online: true }, _pass: pass, _fail: fail };
}

async function main() {
  const [, , logicPath, inputsPath] = process.argv;
  if (!logicPath || !inputsPath) { check('the harness was given the module and its inputs', false, 'usage: node tests/js_home.mjs <home_logic.js> <inputs.json>'); return; }
  const H = await import(pathToFileURL(logicPath).href);
  const inp = JSON.parse(readFileSync(inputsPath, 'utf8'));
  const L = inp.layouts, fan = inp.fan;

  await run('the AMR door says CHECKING, OFFLINE, LOCKED, LIVE and STOPPED, and only when they are true', () => {
    const got = [
      H.consoleStatus(null).state, H.consoleStatus({ checked: false }).state,
      H.consoleStatus({ checked: true, up: false }).state,
      H.consoleStatus({ checked: true, up: true, locked: true }).state,
      H.consoleStatus({ checked: true, up: true, mode: 'IDLE', battery_v: 11.8, safety: 'ok' }).state,
      H.consoleStatus({ checked: true, up: true, mode: 'ESTOP', safety: 'estop' }).state,
    ];
    const want = ['checking', 'checking', 'offline', 'locked', 'live', 'stopped'];
    return { ok: JSON.stringify(got) === JSON.stringify(want), detail: got.join(',') };
  });
  await run('the AMR plate words the console: mode, battery, and safety only when it is NOT ok', () => {
    const a = H.consoleStatus({ checked: true, up: true, mode: 'AUTO', battery_v: 11.84, safety: 'ok' }).line;
    const b = H.consoleStatus({ checked: true, up: true, mode: 'MANUAL', battery_v: null, safety: 'watchdog_odom' }).line;
    return { ok: a === 'Driving to a goal · battery 11.8 V' && b === 'Manual drive · safety: watchdog odom', detail: `${a} | ${b}` };
  });

  await run('each twin is asked at the prefix the twin server serves it on', () => ({
    ok: H.apiPrefix('warehouse') === '/api/' && H.apiPrefix('weld') === '/api/weld/' && H.apiPrefix('room') === '/api/room/'
      && H.kindOf(L.warehouse) === 'warehouse' && H.kindOf(L.weld) === 'weld' && H.kindOf(L.room) === 'room',
    detail: `${H.kindOf(L.warehouse)} ${H.kindOf(L.weld)} ${H.kindOf(L.room)}`,
  }));

  const ws = warehouseState(L.warehouse), wd = weldState(L.weld), rm = weldState(L.room);
  await run('the twin plate counts what the state says, with singular and plural right', () => {
    const a = H.twinLine('warehouse', ws), b = H.twinLine('weld', wd);
    const one = H.twinLine('room', { stats: { welds: 12, inspected: 1, failed: 1 }, amr: { online: false } });
    const ok = a === `${ws.stats.filled} of ${L.warehouse.slots.length} slots filled · ${ws.stats.verified} verified`
      && b === `${wd.stats.inspected} of ${L.weld.welds.length} welds inspected · ${wd.stats.failed} defects · AMR scanning`
      && one === '1 of 12 welds inspected · 1 defect' && H.twinLine('weld', null) === 'Loading';
    return { ok, detail: `${a} | ${b} | ${one}` };
  });

  await run('the fan pairs the console ranges with sensor_fan angles: every ray, rear ones flagged', () => {
    const n = fan.angles_deg.length;
    const rays = H.fanRays({ rays: Array.from({ length: n }, (_, i) => 0.5 + i / 100), valid: Array(n).fill(1) }, fan);
    const rear = rays.filter(r => r.rear).length;
    const firstRear = rays.findIndex(r => r.rear);
    const a24 = rays[24].a * 180 / Math.PI;
    return { ok: rays.length === n && rear === fan.n_rear && firstRear === fan.n_fan && Math.abs(a24 - fan.angles_deg[24]) < 1e-9,
      detail: `${rays.length} rays, ${rear} rear from ${firstRear}, ray 24 at ${a24.toFixed(2)} deg` };
  });
  await run('a fan whose ranges do not line up with the angles is NOT drawn (no fan beats a wrong one)', () => {
    const n = fan.angles_deg.length;
    const short = H.fanRays({ rays: Array(n - 1).fill(1), valid: [] }, fan);
    const long = H.fanRays({ rays: Array(n + 1).fill(1), valid: [] }, fan);   // the case only the length test catches
    const nan = H.fanRays({ rays: Array(n).fill(1).map((v, i) => (i === 5 ? 'x' : v)), valid: [] }, fan);
    const none = H.fanRays(null, fan), nofan = H.fanRays({ rays: Array(n).fill(1) }, null);
    return { ok: short === null && long === null && nan === null && none === null && nofan === null,
      detail: [short, long, nan, none, nofan].map(v => (v === null ? 'null' : `${v.length} rays`)).join(',') };
  });

  for (const [id, st] of [['warehouse', ws], ['weld', wd], ['room', rm]]) {
    const lay = L[id], sc = H.sceneOf(lay, st);
    await run(`${id}: every block of the model is a real box on the floor`, () => {
      const bad = sc.prims.filter(p => ![p.x0, p.x1, p.y0, p.y1, p.z0, p.z1].every(Number.isFinite)
        || p.x0 > p.x1 || p.y0 > p.y1 || p.z0 > p.z1
        || p.x0 < -0.5 || p.z0 < -0.5 || p.x1 > lay.floor.w + 0.5 || p.z1 > lay.floor.d + 0.5);
      return { ok: sc.prims.length > 0 && bad.length === 0, detail: `${sc.prims.length} blocks, ${bad.length} bad${bad.length ? ': ' + JSON.stringify(bad[0]) : ''}` };
    });
    await run(`${id}: the model fits its door at every size, slab and walls included`, () => {
      const out = [];
      for (const [W, Hh] of [[593, 555], [342, 174], [1200, 300], [300, 900]]) {
        const fit = H.fitIso(sc, W, Hh, 14, 0.75), m = sc.margin;
        const pts = [[-m, -0.3, -m], [sc.w + m, -0.3, -m], [-m, -0.3, sc.d + m], [sc.w + m, -0.3, sc.d + m], [-sc.wallT, sc.wallH, -sc.wallT], [sc.w, sc.wallH, -sc.wallT], [-sc.wallT, sc.wallH, sc.d]];
        for (const [x, y, z] of pts) {
          const [px, py] = H.project(fit, x, y, z);
          if (px < -0.5 || py < -0.5 || px > W + 0.5 || py > Hh + 0.5) out.push(`${W}x${Hh}: (${px.toFixed(1)}, ${py.toFixed(1)})`);
        }
      }
      return { ok: out.length === 0, detail: out.slice(0, 3).join(' ') };
    });
    await run(`${id}: the painter's order is far to near`, () => {
      const o = H.paintOrder(sc.prims), key = p => p.x0 + p.x1 + p.z0 + p.z1;
      let ok = o.length === sc.prims.length;
      for (let i = 1; i < o.length && ok; i++) ok = key(o[i - 1]) <= key(o[i]) + 1e-9;
      return { ok, detail: `${o.length} blocks` };
    });
  }

  await run('warehouse: one box per filled slot, verified ones marked, empty slots left empty', () => {
    const sc = H.sceneOf(L.warehouse, ws);
    const pallets = (L.warehouse.decor || []).filter(d => d.type === 'pallet').reduce((n, d) => n + 4 * (d.stack | 0), 0);
    const boxes = sc.prims.filter(p => p.tone === 'box').length, ver = sc.prims.filter(p => p.tone === 'box-ver').length;
    const empty = H.sceneOf(L.warehouse, { items: {} }).prims.filter(p => p.tone === 'box' || p.tone === 'box-ver').length;
    return { ok: ver === ws.stats.verified && boxes - pallets === ws.stats.filled - ws.stats.verified && empty === pallets,
      detail: `${ver} verified, ${boxes - pallets} stock, ${empty} boxes with nothing scanned (pallets ${pallets})` };
  });
  for (const id of ['weld', 'room']) {
    const st = id === 'weld' ? wd : rm;
    await run(`${id}: one pin per weld, coloured by its inspection`, () => {
      const sc = H.sceneOf(L[id], st);
      const n = t => sc.prims.filter(p => p.tone === t).length;
      const total = L[id].welds.length;
      return { ok: n('weld-pass') === st._pass && n('weld-fail') === st._fail && n('weld-pending') === total - st._pass - st._fail,
        detail: `pass ${n('weld-pass')}/${st._pass}, defect ${n('weld-fail')}/${st._fail}, pending ${n('weld-pending')}` };
    });
  }
  await run('room: the taped zones are drawn as tape, never as furniture blocks', () => {
    const sc = H.sceneOf(L.room, rm);
    const over = sc.prims.filter(p => (p.tone === 'fixture' || p.tone === 'screen') && sc.zones.some(z =>
      p.x0 >= z.x0 - 1e-6 && p.x1 <= z.x1 + 1e-6 && p.z0 >= z.z0 - 1e-6 && p.z1 <= z.z1 + 1e-6));
    return { ok: sc.zones.length === 4 && sc.zones.every(z => z.tape) && over.length === 0, detail: `${sc.zones.length} zones, ${over.length} blocks on a zone` };
  });
  await run('room: a cabinet stands at a height even though its `top` is a list of what is on it', () => {
    const sc = H.sceneOf(L.room, rm), cab = sc.prims.filter(p => p.tone === 'cabinet');
    return { ok: cab.length > 0 && cab.every(p => p.y1 > 0.5 && p.y1 < 2.5), detail: cab.map(p => p.y1).join(',') };
  });
}

main().catch(e => check('the harness ran to the end', false, String(e && e.stack || e)))
  .finally(() => { process.stdout.write(JSON.stringify({ checks }) + '\n'); });
