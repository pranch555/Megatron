/* weld_logic.js - everything in the weld inspection page that is not drawing.
 *
 * The weld twin's sibling of web/twin/twin_logic.js, and kept pure for the
 * same reason: no three.js and no DOM, so node can import it and
 * tests/js_weld.mjs can check the parts that would be wrong without looking
 * wrong. Here that is the order inspection events are applied in, what a
 * snapshot says changed (a defect renamed on a weld that stays failed is a
 * change), the numbers a manager reads off the header, and what a search
 * for "poros" or "zone 2" finds.
 *
 * Routing is NOT duplicated here. The page plans the pretend AMR's route
 * with twin_logic.buildGrid and planPath, which read `layout.obstacles`, and
 * "how long ago" comes from twin_logic.fmtAgo on the server's clock. The
 * model is the one twin_logic.emptyModel() builds.
 *
 * It imports nothing, so the two pages can be served from different paths
 * without this module caring where the other one lives.
 */

export const RESULT_WORDS = { pass: 'Pass', fail: 'Defect', unknown: 'Unknown code' };

/* A weld with no record has not been inspected yet. Anything that is not a
 * recognised grade also reads as pending rather than as a pass, because
 * showing an unknown state green would claim an inspection nobody made. */
export function gradeOf(item) {
  if (!item) return 'pending';
  if (item.state === 'pass') return 'pass';
  if (item.state === 'fail') return 'fail';
  return 'pending';
}

/* Apply a snapshot. Returns {added, removed, changed} weld ids so the scene
 * redraws only those, without animation (a snapshot is a restatement, not
 * news). Unlike the warehouse, "changed" also fires when only the defect
 * text moved: a weld that stays failed but is re-graded from Porosity to
 * Crack needs its marker and tooltip redrawn. */
export function applyWeldSnapshot(model, snap) {
  const before = model.items || {};
  const after = (snap && snap.items) || {};
  const added = [], removed = [], changed = [];
  for (const k of Object.keys(after)) {
    if (!(k in before)) added.push(k);
    else if (before[k].state !== after[k].state
             || (before[k].defect || '') !== (after[k].defect || '')) changed.push(k);
  }
  for (const k of Object.keys(before)) if (!(k in after)) removed.push(k);
  model.items = { ...after };
  model.feed = ((snap && snap.feed) || []).slice();
  model.counts = { ...((snap && snap.counts) || {}) };
  model.amr = { ...((snap && snap.amr) || {}) };
  model.rev = snap.rev;
  return { added, removed, changed };
}

/* Apply one inspection. Returns null when it is stale (at or below the
 * snapshot's rev, which happens when it was queued while the snapshot was
 * being taken), otherwise the event, so the caller animates each change
 * exactly once. The server's stored record is taken verbatim; the fallback
 * only exists for an event that lacks it, and it keeps the first-inspected
 * time and the inspection count of a weld seen before, so a re-check does
 * not read as a first look. */
export function applyInspection(model, ev, feedMax = 40) {
  if (typeof ev.rev === 'number' && ev.rev <= model.rev) return null;
  model.rev = ev.rev;
  if (!model.counts) model.counts = {};
  model.counts[ev.result] = (model.counts[ev.result] || 0) + 1;
  if (ev.reinspect) model.counts.reinspect = (model.counts.reinspect || 0) + 1;
  if (ev.weld && ev.result !== 'unknown') {
    if (!model.items) model.items = {};
    if (ev.item) {
      model.items[ev.weld] = { ...ev.item };
    } else {
      const prev = model.items[ev.weld];
      model.items[ev.weld] = {
        state: ev.grade || ev.result, defect: ev.defect || '', t: ev.t,
        first: prev && prev.first != null ? prev.first : ev.t,
        source: ev.source, graded_by: ev.graded_by,
        n: prev ? (prev.n || 1) + 1 : 1,
      };
    }
  }
  if (!model.feed) model.feed = [];
  model.feed.unshift(ev);
  if (model.feed.length > feedMax) model.feed.length = feedMax;
  return ev;
}

/* A percentage for a header, rounded, except that it never says 100 while
 * anything is left and never says 0 once anything has happened. Plain
 * rounding reads 199 of 200 as "100% inspected", and a manager reading 100%
 * stops looking. */
function percent(a, b) {
  if (!b) return 0;
  if (a >= b) return 100;
  if (a <= 0) return 0;
  return Math.min(99, Math.max(1, Math.round(100 * a / b)));
}

/* The header numbers. Only welds in the layout are counted, so a record left
 * over from an older layout cannot push "inspected" past the total.
 * `reads` and `unknown` come from the event counters (every read, including
 * re-checks); `inspected`, `passed` and `failed` describe the welds as they
 * stand now. */
export function weldStats(model, welds, zones) {
  const items = (model && model.items) || {};
  const c = (model && model.counts) || {};
  const ws = welds || [];
  let inspected = 0, passed = 0, failed = 0;
  const defects = new Map();
  const perZone = new Map();
  for (const z of zones || []) {
    perZone.set(String(z.id), { id: z.id, label: z.label, title: z.title,
                                total: 0, inspected: 0, passed: 0, failed: 0, pct: 0 });
  }
  for (const w of ws) {
    const g = gradeOf(items[w.id]);
    const z = perZone.get(String(w.zone));
    if (z) z.total++;
    if (g === 'pending') continue;
    inspected++;
    if (z) z.inspected++;
    if (g === 'pass') { passed++; if (z) z.passed++; }
    else {
      failed++; if (z) z.failed++;
      const name = items[w.id].defect || RESULT_WORDS.fail;
      defects.set(name, (defects.get(name) || 0) + 1);
    }
  }
  let topDefect = null;
  for (const [name, n] of defects) {
    // Ties go to the alphabetically first name so the header does not
    // flicker between two equally common defects as events arrive.
    if (!topDefect || n > topDefect.n || (n === topDefect.n && name < topDefect.name)) {
      topDefect = { name, n };
    }
  }
  const zoneRows = [...perZone.values()];
  for (const z of zoneRows) z.pct = percent(z.inspected, z.total);
  const total = ws.length;
  return {
    total, inspected, passed, failed, pending: total - inspected,
    pct: percent(inspected, total),
    passRate: inspected ? percent(passed, inspected) : null,
    reads: (c.pass || 0) + (c.fail || 0),
    unknown: c.unknown || 0,
    reinspected: c.reinspect || 0,
    topDefect,
    zones: zoneRows,
  };
}

/* Search, in order of how specific the query is, falling through when a
 * step finds nothing:
 *   1. an exact code or weld id,
 *   2. an exact station id ("b2" is the three welds on beam B2),
 *   3. a zone, written "zone 2", "zone2" or "z2",
 *   4. otherwise a name or code containing it, a welder or process matching
 *      it exactly, or a weld that is FAILED NOW with a defect containing it.
 * The defect match reads the current record on purpose: "poros" lists the
 * porosity found so far and still open, not every weld that might have it
 * (the demo condition is never sent to the page) and not one since passed.
 * Results keep the round order of `welds`. */
export function searchWelds(welds, q, items) {
  const s = (q || '').trim().toLowerCase();
  if (!s) return [];
  const ws = welds || [];
  const low = v => String(v == null ? '' : v).toLowerCase();

  const exact = ws.filter(w => low(w.code) === s || low(w.id) === s);
  if (exact.length) return exact;

  const station = ws.filter(w => low(w.station) === s);
  if (station.length) return station;

  const zm = /^(?:zone\s*|z)([a-z0-9]+)$/.exec(s);
  if (zm) {
    const zone = ws.filter(w => low(w.zone) === zm[1]);
    if (zone.length) return zone;
  }

  const its = items || {};
  return ws.filter(w => {
    if (low(w.name).includes(s) || low(w.code).includes(s)) return true;
    if (low(w.welder) === s || low(w.process) === s) return true;
    const it = its[w.id];
    return gradeOf(it) === 'fail' && low(it.defect).includes(s);
  });
}

/* One feed row or toast. `kind` picks the colour, `word` the badge. */
export function feedLine(ev) {
  const kind = ev.result === 'pass' || ev.result === 'fail' ? ev.result : 'unknown';
  if (kind === 'unknown' || !ev.weld) {
    return { title: 'Unknown code', meta: `${ev.code} not in the weld catalogue`,
             word: RESULT_WORDS.unknown, kind: 'unknown' };
  }
  const word = (ev.reinspect ? 'Re-check: ' : '') + RESULT_WORDS[kind];
  let meta = `${ev.code} · Zone ${ev.zone}`;
  if (kind === 'fail' && ev.defect) meta += ` · ${ev.defect}`;
  return { title: `${ev.name} · ${ev.weld}`, meta, word, kind };
}
