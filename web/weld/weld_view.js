/* weld_view.js - the weld-inspection half of a twin page: what a weld LOOKS
 * like once inspected and how the panels report it. Shared by the weld bay
 * (weld.js) and the lab room's four inspection zones (../room/room.js), which
 * differ only in what the welds sit on: a page builds its own workpieces and
 * hands this module the bead meshes, and everything below is the same.
 *
 *   on the floor   a status ring round every weld, its QR tag, a map pin once
 *                  inspected (a check for a pass, "!" for a defect), a red bead
 *                  and a slowly breathing halo for a defect
 *   in the panels  the four KPIs, the feed, per-zone progress in the legend,
 *                  the card, search, hover and the toasts
 *
 * SIZES are a parameter because the weld bay is a 30 m hall and the room is a
 * 5 m room: the same 0.6 m pin that reads well over a pipe spool would stand
 * taller than a test coupon is long. Defaults are the weld bay's.
 *
 * WHAT IS DRAWN vs WHAT IS KNOWN. The KPIs and the feed change the moment an
 * inspection arrives; the marker on the floor changes when the pretend AMR
 * gets there. `drawn` holds what each weld's marker currently shows, so a
 * mode change repaints what is ON SCREEN rather than revealing a result the
 * AMR has not driven to yet. The palette keys this module paints with (pass,
 * fail, failBead, bead, pending, qrTag) are the page's, via definePalette.
 */
import { THREE, L, $, esc, C, onPaint, mat, canvasTex, tween, ease, pulse, clearIncoming, enqueue,
  dropQueue, toast, ICONS, bump, blinkAMR, nowS, flyTo, view, clock, model, fx, scene, layout } from '../twin/twin_kit.js';
import * as W from './weld_logic.js';

ICONS.defect = '<svg viewBox="0 0 20 20"><path d="M10 3.2 17.4 16H2.6z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M10 8v3.8M10 13.4v.2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
const ICON_OF = { pass: 'verified', fail: 'defect', unknown: 'unknown' };

/* A QR tag's face. Not a real code (the real ones are printed from /labels);
 * three finder squares and noise read as a QR at a glance. */
export function qrTexture() {
  return canvasTex(84, 84, (g, w) => {
    const n = 21, px = 4;
    g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, w);
    g.fillStyle = '#1d2530';
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (rnd() < 0.48) g.fillRect(x * px, y * px, px, px);
    for (const [fx0, fy0] of [[0, 0], [n - 7, 0], [0, n - 7]]) {
      g.fillStyle = '#ffffff'; g.fillRect(fx0 * px - 2, fy0 * px - 2, 8 * px + 4, 8 * px + 4);
      g.fillStyle = '#1d2530'; g.fillRect(fx0 * px, fy0 * px, 7 * px, 7 * px);
      g.fillStyle = '#ffffff'; g.fillRect((fx0 + 1) * px, (fy0 + 1) * px, 5 * px, 5 * px);
      g.fillStyle = '#1d2530'; g.fillRect((fx0 + 2) * px, (fy0 + 2) * px, 3 * px, 3 * px);
    }
  });
}

/* A rounded-rectangle outline, for the status rings. */
export function ringShape(w, h, r, t) {
  const rr = (s, x0, y0, x1, y1, rad, hole) => {
    const p = hole ? new THREE.Path() : s;
    p.moveTo(x0 + rad, y0); p.lineTo(x1 - rad, y0); p.quadraticCurveTo(x1, y0, x1, y0 + rad);
    p.lineTo(x1, y1 - rad); p.quadraticCurveTo(x1, y1, x1 - rad, y1);
    p.lineTo(x0 + rad, y1); p.quadraticCurveTo(x0, y1, x0, y1 - rad);
    p.lineTo(x0, y0 + rad); p.quadraticCurveTo(x0, y0, x0 + rad, y0);
    return p;
  };
  const sh = new THREE.Shape();
  rr(sh, -w / 2, -h / 2, w / 2, h / 2, r);
  sh.holes.push(rr(sh, -w / 2 + t, -h / 2 + t, w / 2 - t, h / 2 - t, Math.max(0.005, r - t), true));
  return new THREE.ShapeGeometry(sh, 5);
}

/* The view. `sizes` overrides the weld bay's dimensions; `tagSpot(w)` returns
 * the [x, z] of a weld's QR tag on the floor (it depends on what the weld sits
 * on, so the page knows it). */
export function weldView({ sizes = {}, tagSpot }) {
  const S = { ringPad: 0.36, ringR: 0.12, ringT: 0.05, ringY: 0.018, pinPass: 0.4, pinFail: 0.62, pinLift: 0.06,
    haloPad: 0.34, haloW: 0.09, tag: 0.16, pulsePad: 0.2, pulseW: 0.07, pulseGrow: 2.2, flyY: 0.4, flyZoom: 2.6, ...sizes };
  let welds = [], weldById = new Map();
  const drawn = new Map();          // weld id -> 'pending' | 'pass' | 'fail', as on screen
  const beadRefs = new Map();       // weld id -> [[InstancedMesh, index], ...], filled by the page
  const markers = new Map();        // weld id -> {ring, fill}
  const pins = new Map();           // weld id -> Sprite
  const halos = new Map();          // weld id -> Mesh, the slow red pulse under a defect
  let ringMats = null, fillMat = null, haloMat = null;

  function addBead(wid, mesh, i) { (beadRefs.get(wid) || beadRefs.set(wid, []).get(wid)).push([mesh, i]); }

  function buildMarkers() {
    ringMats = {
      pending: mat('pending', { transparent: true, opacity: 0.8, depthWrite: false }, THREE.MeshBasicMaterial),
      pass: mat('pass', { transparent: true, opacity: 0.95, depthWrite: false }, THREE.MeshBasicMaterial),
      fail: mat('fail', { transparent: true, opacity: 1, depthWrite: false }, THREE.MeshBasicMaterial),
    };
    fillMat = mat('fail', { transparent: true, opacity: 0.16, depthWrite: false }, THREE.MeshBasicMaterial);
    haloMat = mat('fail', { transparent: true, opacity: 0.3, depthWrite: false }, THREE.MeshBasicMaterial);
    const tagMat = mat('qrTag', { map: qrTexture(), roughness: 0.8 });
    const tagGeo = new THREE.PlaneGeometry(S.tag, S.tag);
    for (const w of welds) {
      const mw = w.sx + S.ringPad, mh = w.sz + S.ringPad;
      const ring = new THREE.Mesh(ringShape(mw, mh, S.ringR, S.ringT), ringMats.pending);
      ring.rotation.x = -Math.PI / 2; ring.position.set(w.x, S.ringY, w.z);
      const fill = new THREE.Mesh(new THREE.PlaneGeometry(mw - S.ringT, mh - S.ringT), fillMat);
      fill.rotation.x = -Math.PI / 2; fill.position.set(w.x, S.ringY - 0.002, w.z); fill.visible = false;
      fx.add(ring, fill);
      markers.set(w.id, { ring, fill });
      const spot = tagSpot(w);
      if (spot) {
        const tag = new THREE.Mesh(tagGeo, tagMat);
        tag.rotation.x = -Math.PI / 2;
        tag.position.set(spot[0], spot[2] ?? 0.012, spot[1]);
        tag.receiveShadow = true;
        scene.add(tag);
      }
    }
    // A repaint redraws what is ON SCREEN (see `drawn`), not the model.
    onPaint(() => { for (const w of welds) paintBeads(w.id); });
  }

  const pinTex = {};
  function pinTexture(kind) {
    if (!pinTex[kind]) {
      const m = new THREE.SpriteMaterial({ transparent: true, depthWrite: false });
      onPaint(() => {
        if (m.map) m.map.dispose();
        m.map = canvasTex(128, 168, (g) => {
          const col = '#' + new THREE.Color(kind === 'fail' ? C.fail : C.pass).getHexString();
          g.fillStyle = 'rgba(0,0,0,0.18)';
          g.beginPath(); g.ellipse(64, 160, 18, 6, 0, 0, Math.PI * 2); g.fill();
          g.fillStyle = col;
          g.beginPath(); g.arc(64, 58, 52, Math.PI * 0.84, Math.PI * 2.16); g.lineTo(64, 156); g.closePath(); g.fill();
          g.lineWidth = 6; g.strokeStyle = 'rgba(255,255,255,0.95)'; g.stroke();
          g.strokeStyle = '#ffffff'; g.fillStyle = '#ffffff'; g.lineCap = 'round'; g.lineJoin = 'round';
          if (kind === 'fail') {
            g.lineWidth = 15; g.beginPath(); g.moveTo(64, 30); g.lineTo(64, 66); g.stroke();
            g.beginPath(); g.arc(64, 86, 8.5, 0, Math.PI * 2); g.fill();
          } else {
            g.lineWidth = 13; g.beginPath(); g.moveTo(40, 60); g.lineTo(57, 77); g.lineTo(89, 42); g.stroke();
          }
        });
        m.needsUpdate = true;
      });
      pinTex[kind] = m;
    }
    return pinTex[kind];
  }

  function setPin(w, kind) {
    let p = pins.get(w.id);
    if (kind === 'pending') { if (p) { fx.remove(p); pins.delete(w.id); } return; }
    if (!p) {
      p = new THREE.Sprite(pinTexture(kind));
      p.center.set(0.5, 0);
      p.userData.weld = w.id;
      fx.add(p);
      pins.set(w.id, p);
    }
    p.material = pinTexture(kind);
    const h = kind === 'fail' ? S.pinFail : S.pinPass;
    p.scale.set(h * 128 / 168, h, 1);
    p.position.set(w.x, w.y + w.sy + S.pinLift, w.z);
  }

  function setHalo(w, on) {
    let h = halos.get(w.id);
    if (on && !h) {
      const r = Math.max(w.sx, w.sz) / 2 + S.haloPad;
      h = new THREE.Mesh(new THREE.RingGeometry(r, r + S.haloW, 48), haloMat);
      h.rotation.x = -Math.PI / 2; h.position.set(w.x, S.ringY + 0.002, w.z);
      fx.add(h);
      halos.set(w.id, h);
    } else if (!on && h) { fx.remove(h); h.geometry.dispose(); halos.delete(w.id); }
  }

  function paintBeads(wid) {
    const kind = drawn.get(wid) || 'pending';
    const col = new THREE.Color(kind === 'fail' ? C.failBead : C.bead);
    for (const [m, i] of beadRefs.get(wid) || []) { m.setColorAt(i, col); m.instanceColor.needsUpdate = true; }
  }

  /* Show weld `wid` as the model now has it: ring, fill, pin, halo, bead. */
  function drawWeld(wid) {
    const w = weldById.get(wid);
    if (!w) return;
    const kind = W.gradeOf(model.items[wid]);
    drawn.set(wid, kind);
    const mk = markers.get(wid);
    mk.ring.material = ringMats[kind];
    mk.fill.visible = kind === 'fail';
    setPin(w, kind);
    setHalo(w, kind === 'fail');
    paintBeads(wid);
  }

  /* A ring that runs out across the floor from a weld that was just graded. */
  function ringPulse(w, color) {
    const r0 = Math.max(w.sx, w.sz) / 2 + S.pulsePad;
    const m = new THREE.Mesh(new THREE.RingGeometry(r0, r0 + S.pulseW, 56),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9, depthWrite: false }));
    m.rotation.x = -Math.PI / 2; m.position.set(w.x, S.ringY + 0.006, w.z);
    fx.add(m);
    tween(1.4, k => { const s = 1 + S.pulseGrow * ease.out(k); m.scale.set(s, s, s); m.material.opacity = 0.9 * (1 - k); },
      () => { fx.remove(m); m.geometry.dispose(); m.material.dispose(); });
  }

  /* Put one inspection on the floor: the visual half of a read, when the
   * pretend AMR gets there. Decided from the MODEL, not the event's word. */
  function applyVisual(ev) {
    const w = weldById.get(ev.weld);
    if (!w) return;
    clearIncoming(w.id);
    drawWeld(w.id);
    const col = drawn.get(w.id) === 'fail' ? C.fail : C.pass;
    pulse(w, col);
    ringPulse(w, col);
  }

  /* ------------------------------------------------------------ panels */
  function metaHTML(ev) {
    if (ev.result === 'unknown' || !ev.weld) return `<b>${esc(ev.code)}</b> not in the weld catalogue`;
    const def = ev.result === 'fail' ? ` · <span class="def">${esc(ev.defect || 'Defect')}</span>` : '';
    return `<b>${esc(ev.code)}</b> · Zone ${esc(ev.zone)}${def}`;
  }

  function renderFeed(freshRev = null) {
    const ol = $('feed-list');
    ol.innerHTML = '';
    for (const ev of model.feed) {
      const f = W.feedLine(ev);
      const li = document.createElement('li');
      li.innerHTML = `<div class="ic ${f.kind}">${ICONS[ICON_OF[f.kind]]}</div>
        <div class="f-main"><div class="f-title">${esc(f.title)}</div><div class="f-meta">${metaHTML(ev)}</div></div>
        <div class="f-right"><div class="f-word ${f.kind}">${esc(f.word)}</div>
        <div class="f-time" data-t="${ev.t}">${L.fmtAgo(nowS() - ev.t)}</div></div>`;
      if (ev.rev === freshRev) li.classList.add('fresh');
      if (f.kind === 'fail') li.classList.add('fail-row');
      if (ev.weld && f.kind !== 'unknown') li.addEventListener('click', () => select(ev.weld, true));
      ol.appendChild(li);
    }
    $('feed-empty').hidden = model.feed.length > 0;
  }

  const zoneEls = new Map();
  function zoneRow(z, sw, row) {
    row.className = 'lg-row lg-zone';
    const name = document.createElement('span');
    name.className = 'z-name';
    name.innerHTML = `<b>${esc(z.label || z.id)}</b> ${esc(z.title || '')}`;
    const count = document.createElement('span');
    count.className = 'z-count';
    const bar = document.createElement('span');
    bar.className = 'z-bar';
    bar.innerHTML = '<i class="p"></i><i class="f"></i>';
    row.append(sw, name, count, bar);
    zoneEls.set(String(z.id), { count, p: bar.children[0], f: bar.children[1] });
  }

  /* "Last inspection" before anything happens this session is the previous
   * shift's most recent one, not "none yet", since the opening state has
   * inspected welds in it. */
  function lastInspection() {
    const ev = model.feed.find(e => e.result !== 'unknown') || null;
    if (ev) return { t: ev.t, sub: `${ev.name} · ${ev.weld}` };
    let best = null;
    for (const [wid, it] of Object.entries(model.items)) if (!best || it.t > best.it.t) best = { wid, it };
    if (!best) return null;
    return { t: best.it.t, sub: `${best.wid} · ${best.it.source || 'earlier'}` };
  }

  let lastStats = null;
  function renderKPIs() {
    const st = W.weldStats(model, welds, layout.zones);
    $('k-ins').textContent = `${st.pct}%`;
    $('k-ins-bar').style.width = `${st.pct}%`;
    $('k-ins-sub').textContent = `${st.inspected} of ${st.total} welds`;
    const pr = $('k-pass');
    pr.textContent = st.passRate == null ? '-' : `${st.passRate}%`;
    pr.className = 'k-value ' + (st.passRate == null ? 'muted' : 'green');
    $('k-pass-sub').textContent = st.passRate == null ? 'nothing inspected yet' : `${st.passed} passed`;
    const df = $('k-def');
    df.textContent = st.failed;
    df.className = 'k-value ' + (st.failed ? 'red' : 'muted');
    $('k-def-sub').textContent = st.topDefect ? `most common: ${st.topDefect.name}` : 'none found';
    $('k-def-sub').title = $('k-def-sub').textContent;
    const last = lastInspection();
    $('k-last').textContent = last ? L.fmtAgo(nowS() - last.t) : 'none yet';
    $('k-last-sub').textContent = last ? last.sub : 'waiting for the AMR';
    for (const z of st.zones) {
      const el = zoneEls.get(String(z.id));
      if (!el) continue;
      el.count.innerHTML = `${z.inspected}/${z.total}` + (z.failed ? ` · <span class="bad">${z.failed} bad</span>` : '');
      el.p.style.width = `${z.total ? 100 * z.passed / z.total : 0}%`;
      el.f.style.width = `${z.total ? 100 * z.failed / z.total : 0}%`;
    }
    if (lastStats) {
      const kp = document.querySelectorAll('.kpi');
      if (st.inspected !== lastStats.inspected) bump(kp[0]);
      if (st.passed !== lastStats.passed) bump(kp[1]);
      if (st.failed !== lastStats.failed) bump(kp[2]);
    }
    lastStats = st;
  }

  /* ---------------- selection, card, tooltip */
  let selected = null;
  function fillCard(wid) {
    const w = weldById.get(wid), it = model.items[wid], g = W.gradeOf(it);
    const st = $('c-status');
    st.className = 'c-status ' + g;
    st.textContent = g === 'pending' ? 'Not inspected yet' : g === 'pass' ? 'Passed' : `Defect · ${it.defect || 'Defect'}`;
    $('c-name').textContent = `${w.name} · ${w.id}`;
    $('c-code').textContent = w.code;
    $('c-loc').textContent = w.label;
    $('c-joint').textContent = `${w.joint} · ${w.process} · ${w.wps}`;
    $('c-welder').textContent = w.welder || '-';
    $('c-time').textContent = it ? `${L.fmtAgo(nowS() - it.t)}${it.n > 1 ? `, ${it.n} times` : ''}` : 'not yet';
    $('c-by').innerHTML = !it ? '-'
      : it.graded_by === 'amr' ? 'AMR inspection'
      : 'Demo data <span class="note">(no inspection model on the AMR yet)</span>';
  }
  function select(wid, fly) {
    const w = weldById.get(wid);
    if (!w) return;
    selected = wid;
    fillCard(wid);
    $('card').hidden = false;
    pulse(w, C.info);
    if (fly) { view.lastUserInput = clock(); flyTo(new THREE.Vector3(w.x, S.flyY, w.z), S.flyZoom, null, 900); }
  }
  function deselect() { $('card').hidden = true; selected = null; }
  $('card-x').addEventListener('click', deselect);

  const aabb = new THREE.Box3(), hitP = new THREE.Vector3();
  function pick(ray) {
    let best = null, bestD = Infinity;
    const hit = ray.intersectObjects([...pins.values()], false)[0];
    if (hit) { best = hit.object.userData.weld; bestD = hit.distance; }
    const p = S.ringPad / 3;
    for (const w of welds) {
      aabb.min.set(w.x - w.sx / 2 - p, w.y, w.z - w.sz / 2 - p);
      aabb.max.set(w.x + w.sx / 2 + p, w.y + w.sy + p, w.z + w.sz / 2 + p);
      if (ray.ray.intersectBox(aabb, hitP)) {
        const d = hitP.distanceTo(ray.ray.origin);
        if (d < bestD) { bestD = d; best = w.id; }
      }
    }
    return best;
  }
  function tip(wid) {
    const w = weldById.get(wid), it = model.items[wid], g = W.gradeOf(it);
    const word = g === 'pending' ? 'not inspected' : g === 'pass' ? 'pass' : (it.defect || 'defect');
    return `${esc(w.name)} · ${esc(w.id)}<span class="st ${g}">${esc(word)}</span><b>${esc(w.code)}</b>`;
  }

  /* ---------------- the event stream */
  let firstSnapshot = true;
  function onSnapshot(snap) {
    const reset = !firstSnapshot && snap.rev !== model.rev;
    const d = W.applyWeldSnapshot(model, snap);
    // A snapshot is a restatement, not news: no animation, and anything the
    // AMR was on its way to do is dropped because the snapshot already has it.
    if (firstSnapshot || reset) dropQueue();
    if (firstSnapshot || reset) for (const w of welds) drawWeld(w.id);
    else for (const wid of [...d.added, ...d.removed, ...d.changed]) drawWeld(wid);
    firstSnapshot = false;
    renderFeed(); renderKPIs();
    if (selected) fillCard(selected);
  }
  function onScan(ev) {
    if (!W.applyInspection(model, ev)) return;
    renderFeed(ev.rev); renderKPIs();
    const f = W.feedLine(ev);
    if (f.kind === 'unknown') {
      toast({ kind: 'unknown', t1: 'Unknown code', t2: `<b>${esc(ev.code)}</b> is not a weld tag here, so nothing was recorded` });
    } else {
      if (f.kind === 'fail') {
        toast({ kind: 'fail', icon: 'defect', t1: `${esc(f.word)} · ${esc(ev.defect || 'Defect')}`, t2: `${esc(f.title)} · <b>${esc(ev.code)}</b>` });
      } else {
        toast({ kind: 'pass', icon: 'verified', t1: `${esc(f.word)} · ${esc(f.title)}`, t2: `<b>${esc(ev.code)}</b> → ${esc(ev.label)}` });
      }
      enqueue(ev);
      if (selected === ev.weld) fillCard(selected);
    }
    if (ev.source !== 'sim') blinkAMR();
  }

  function frame(dt, now) {
    if (!haloMat) return;
    // a defect's halo breathes, slowly, so it reads as "needs attention"
    const k = 0.5 + 0.5 * Math.sin(now / 420);
    haloMat.opacity = 0.14 + 0.3 * k;
    for (const h of halos.values()) { const s = 1 + 0.07 * k; h.scale.set(s, s, s); }
  }

  /* The pieces a page passes to start(). */
  return {
    beadRefs, addBead, drawn, pins,
    index(lay) { welds = lay.welds; weldById = new Map(welds.map(w => [w.id, w])); },
    weld: id => weldById.get(id),
    buildMarkers,
    paintBeads,
    spec: {
      zoneRow,
      target: ev => weldById.get(ev.weld),
      apply: applyVisual,
      snapshot: onSnapshot,
      scan: onScan,
      search: {
        find: q => W.searchWelds(welds, q, model.items),
        row: w => {
          const it = model.items[w.id], g = W.gradeOf(it);
          const st = g === 'pending' ? 'not inspected' : g === 'pass' ? '<span class="ok">passed</span>' : `<span class="bad">${esc(it.defect || 'defect')}</span>`;
          return `<div><div>${esc(w.name)} · ${esc(w.id)}</div><div class="r-code">${esc(w.code)}</div></div><div class="r-loc">Zone ${esc(w.zone)} · ${esc(w.station)}<br>${st}</div>`;
        },
        choose: w => select(w.id, true),
      },
      picking: { pick, tip, select, deselect },
      tickUI() { renderKPIs(); if (selected) fillCard(selected); },
      frame,
      debug: () => `pins ${pins.size}  fails ${halos.size}`,
      expose: { drawn, pins },
    },
  };
}
