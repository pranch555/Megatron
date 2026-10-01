/* twin.js - the warehouse digital twin: a DRAWN warehouse whose racks fill in
 * live as the AMR reads QR codes.
 *
 * Nothing in this scene is captured. Walls, zones and racks are built from
 * /api/layout (twin_layout.py expands web/twin/demo_warehouse.json), and the
 * only live input is the event stream from twin_server.py: "code X was read,
 * it belongs to slot Y". Each slot has exactly one code, so a read either
 * slides a box onto an empty shelf or turns a stocked slot's tag green.
 *
 * Everything that is not about racks and boxes (the hall, the camera, the
 * pretend AMR, the chips, the event stream) is in twin_kit.js, shared with
 * the weld twin (../weld/weld.js). This file is what a read MEANS here.
 *
 * The AMR drawn here is a STAND-IN. The demo warehouse is fictional, so there
 * is no real pose to put it at; it drives to the slot that was just read so
 * the viewer can see where the item went. Switch it off with "Animate AMR"
 * and every read is applied the moment it arrives.
 */
import { THREE, RoundedBoxGeometry, L, $, esc, C, definePalette, onPaint, mat, canvasTex, roundRect,
  textPlane, hash, ease, tween, instanced, pulse, clearIncoming, enqueue, dropQueue, toast, ICONS,
  bump, blinkAMR, nowS, flyTo, view, clock, model, start, scene, layout } from './twin_kit.js';

/* The warehouse's own colours, both modes (the hall's are in the kit). */
definePalette({
  frame: 0x3a424c, beam: 0x59636e, shelf: 0xd3d8de,
  tagEmpty: 0xd9dee4, tagStock: 0x98a2ad, pallet: 0xc7a472, kraft: 0xffffff,
}, {
  frame: 0x6f8aa3, beam: 0x55708a, shelf: 0x223242,
  tagEmpty: 0x243546, tagStock: 0x6d8397, pallet: 0x8a7352, kraft: 0xb9b2a8,
});

/* ================================================================ state */
let slots = [], slotById = new Map();
const boxes = new Map();          // slot id -> Mesh
const tagIndex = new Map();       // slot id -> instance index
let tags = null;                  // InstancedMesh of slot tags

/* A cardboard box face: kraft, a strip of tape, a shipping label. Three
 * shades so a full rack does not read as one wallpapered block. */
function kraftMaterial(base) {
  const tex = canvasTex(256, 256, (g, w, h) => {
    g.fillStyle = base; g.fillRect(0, 0, w, h);
    const grd = g.createRadialGradient(w / 2, h / 2, w * 0.2, w / 2, h / 2, w * 0.75);
    grd.addColorStop(0, 'rgba(255,255,255,0.06)'); grd.addColorStop(1, 'rgba(90,60,20,0.16)');
    g.fillStyle = grd; g.fillRect(0, 0, w, h);
    g.fillStyle = 'rgba(255,240,210,0.35)'; g.fillRect(w * 0.44, 0, w * 0.12, h);
    g.fillStyle = '#fbfaf6'; roundRect(g, w * 0.12, h * 0.56, w * 0.3, h * 0.28, 6); g.fill();
    g.fillStyle = '#2b2f36';
    for (let i = 0; i < 11; i++) g.fillRect(w * 0.15 + i * 6.1, h * 0.62, (i % 3) ? 2 : 4, h * 0.13);
    g.fillRect(w * 0.15, h * 0.785, w * 0.18, 3);
  });
  // The texture is the box; the palette's `kraft` only dims it at night.
  return mat('kraft', { map: tex, roughness: 0.88, metalness: 0 });
}

/* ================================================================ build */
/* A rack in its own frame: `along` runs the length, `across` the depth.
 * Everything below builds in those two and maps once, here. */
function rackMap(r) {
  const fz = r.axis === 'x';
  const front = (r.face === '+z' || r.face === '+x') ? r.depth : 0;
  return {
    front,
    at: (along, across) => fz ? [r.x0 + along, r.z0 + across] : [r.x0 + across, r.z0 + along],
    size: (sa, sc) => fz ? [sa, sc] : [sc, sa],
    out: (r.face === '+z' || r.face === '+x') ? 1 : -1,
  };
}

function buildRacks() {
  const ups = [], beams = [], shelves = [], ties = [], tagList = [];
  for (const r of layout.racks) {
    const M = rackMap(r), L2 = r.bays * r.bay_w, H = r.height - 0.04;
    for (let k = 0; k <= r.bays; k++) for (const c of [0.045, r.depth - 0.045]) {
      const [x, z] = M.at(k * r.bay_w, c); const [sx, sz] = M.size(0.075, 0.075);
      ups.push([x, H / 2, z, sx, H, sz]);
    }
    const tops = [];
    for (let lv = 1; lv <= r.levels; lv++) tops.push(r.base_h + (lv - 1) * r.level_h);
    for (const y of [...tops, H - 0.05]) {
      for (const c of [0.045, r.depth - 0.045]) {
        const [x, z] = M.at(L2 / 2, c); const [sx, sz] = M.size(L2, 0.05);
        beams.push([x, y - 0.045, z, sx, 0.075, sz]);
      }
      for (let k = 0; k <= r.bays; k++) {
        const [x, z] = M.at(k * r.bay_w, r.depth / 2); const [sx, sz] = M.size(0.045, r.depth - 0.09);
        ties.push([x, y - 0.045, z, sx, 0.045, sz]);
      }
    }
    for (const y of tops) {
      const [x, z] = M.at(L2 / 2, r.depth / 2); const [sx, sz] = M.size(L2 - 0.02, r.depth - 0.06);
      shelves.push([x, y - 0.012, z, sx, 0.024, sz]);
    }
    // the rack's id, painted on top at its first bay, readable from above
    const id = textPlane(r.id, 0.62, () => ({ color: C.idInk, bg: C.idBg, border: C.idLine, fontPx: 150, radius: 0.18 }));
    const [ix, iz] = M.at(Math.min(0.75, L2 / 2), r.depth / 2);
    id.rotation.x = -Math.PI / 2; id.position.set(ix, r.height + 0.005, iz);
    scene.add(id);
  }
  for (const s of slots) {
    const r = layout.racks.find(q => q.id === s.rack);
    const M = rackMap(r);
    const along = (s.bay - 0.5) * r.bay_w;
    const [x, z] = M.at(along, M.front + M.out * 0.03);
    const [sx, sz] = M.size(0.3, 0.025);
    tagIndex.set(s.id, tagList.length);
    tagList.push([x, s.y - 0.045, z, sx, 0.085, sz]);
  }
  scene.add(instanced(ups, mat('frame', { roughness: 0.55, metalness: 0.25 })));
  scene.add(instanced(beams, mat('beam', { roughness: 0.6, metalness: 0.2 })));
  scene.add(instanced(ties, mat('frame', { roughness: 0.6, metalness: 0.2 })));
  scene.add(instanced(shelves, mat('shelf', { roughness: 0.85 })));
  tags = instanced(tagList, new THREE.MeshBasicMaterial({ color: 0xffffff }), { cast: false });
  // Each tag's colour is its slot's state, so a repaint re-derives all of them.
  onPaint(() => { for (const s of slots) setTag(s.id); });
  scene.add(tags);
}

let kraft = [];
function buildPallets() {
  kraft = [kraftMaterial('#d2ad78'), kraftMaterial('#c89f68'), kraftMaterial('#dcbb8a')];
  const palletMat = mat('pallet', { roughness: 0.95 });
  const small = new RoundedBoxGeometry(0.56, 0.42, 0.46, 2, 0.03);
  for (const d of layout.decor || []) {
    if (d.type !== 'pallet') continue;
    const g = new THREE.Group();
    const deck = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.05, 1.0), palletMat);
    deck.position.y = 0.12;
    g.add(deck);
    for (const x of [-0.5, 0, 0.5]) { const f = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 1.0), palletMat); f.position.set(x, 0.05, 0); g.add(f); }
    for (let lv = 0; lv < (d.stack || 1); lv++) for (const [x, z] of [[-0.29, -0.24], [0.29, -0.24], [-0.29, 0.24], [0.29, 0.24]]) {
      const b = new THREE.Mesh(small, kraft[Math.floor(hash(`${d.x}${d.z}${lv}${x}${z}`) * 3)]);
      b.position.set(x, 0.145 + 0.21 + lv * 0.43, z);
      g.add(b);
    }
    g.traverse(o => { o.castShadow = true; o.receiveShadow = true; });
    g.position.set(d.x, 0, d.z);
    scene.add(g);
  }
}

/* ================================================================ boxes */
const boxGeoCache = new Map();
function boxGeo(s) {
  const key = `${s.sx}|${s.sy}|${s.sz}`;
  if (!boxGeoCache.has(key)) boxGeoCache.set(key, new RoundedBoxGeometry(s.sx, s.sy, s.sz, 2, 0.035));
  return boxGeoCache.get(key);
}
function faceNormal(s) { return { '+x': [1, 0], '-x': [-1, 0], '+z': [0, 1], '-z': [0, -1] }[s.face]; }

function addBox(sid, animate) {
  const s = slotById.get(sid);
  if (!s || boxes.has(sid)) return boxes.get(sid);
  const h = hash(sid);
  const m = new THREE.Mesh(boxGeo(s), kraft[Math.floor(h * 3) % 3]);
  const fy = 0.8 + 0.2 * hash(sid + 'y'), fw = 0.9 + 0.1 * hash(sid + 'w');
  m.scale.set(fw, fy, fw);
  m.castShadow = true; m.receiveShadow = true;
  m.userData.slot = sid;
  const rest = new THREE.Vector3(s.x, s.y + s.sy * fy / 2 + 0.001, s.z);
  m.position.copy(rest);
  scene.add(m);
  boxes.set(sid, m);
  if (animate) {
    const [nx, nz] = faceNormal(s);
    const from = rest.clone().add(new THREE.Vector3(nx * 1.1, 0.18, nz * 1.1));
    m.position.copy(from);
    tween(0.6, k => m.position.lerpVectors(from, rest, ease.back(k)));
  }
  return m;
}
function removeBox(sid) {
  const m = boxes.get(sid);
  if (m) { scene.remove(m); boxes.delete(sid); }
}
/* A green check on the LID of every box the AMR has read, because from the
 * isometric view the lid is what shows and the slot tag is a few pixels. */
let stickerGeo = null, stickerMat = null;
function sticker(m, on) {
  if (!stickerGeo) {
    stickerGeo = new THREE.PlaneGeometry(0.34, 0.34);
    stickerMat = new THREE.MeshBasicMaterial({ transparent: true });
    onPaint(() => {
      if (stickerMat.map) stickerMat.map.dispose();
      stickerMat.map = canvasTex(128, 128, (g, w, h) => {
        g.fillStyle = C.tick; roundRect(g, 6, 6, w - 12, h - 12, 26); g.fill();
        g.strokeStyle = C.tickInk; g.lineWidth = 13; g.lineCap = 'round'; g.lineJoin = 'round';
        g.beginPath(); g.moveTo(w * 0.28, h * 0.53); g.lineTo(w * 0.44, h * 0.68); g.lineTo(w * 0.73, h * 0.36); g.stroke();
      });
      stickerMat.needsUpdate = true;
    });
  }
  let st = m.userData.sticker;
  if (on && !st) {
    st = new THREE.Mesh(stickerGeo, stickerMat);
    st.rotation.x = -Math.PI / 2;
    // Box geometry is centred, so its lid is at +sy/2 in the box's own frame.
    st.position.y = m.geometry.parameters.height / 2 + 0.004;
    st.scale.set(1 / m.scale.x, 1 / m.scale.z, 1);
    m.add(st);
    m.userData.sticker = st;
  } else if (!on && st) {
    m.remove(st);
    m.userData.sticker = null;
  }
}

function setTag(sid) {
  const i = tagIndex.get(sid);
  if (i === undefined) return;
  const it = model.items[sid];
  const col = !it ? C.tagEmpty : it.state === 'verified' ? C.accent : C.tagStock;
  tags.setColorAt(i, new THREE.Color(col));
  tags.instanceColor.needsUpdate = true;
  const m = boxes.get(sid);
  if (m) sticker(m, !!it && it.state === 'verified');
}

/* Put one read on the shelf: the visual half of a scan. Decided from what
 * is DRAWN, not from the event's word, so a reconnect that already redrew
 * the slot cannot make a second box. */
function applyVisual(ev) {
  const sid = ev.slot;
  clearIncoming(sid);
  if (!boxes.has(sid)) addBox(sid, true);
  setTag(sid);
  pulse(slotById.get(sid));
}

/* ================================================================ UI */
function renderFeed(freshRev = null) {
  const ol = $('feed-list');
  ol.innerHTML = '';
  for (const ev of model.feed) {
    const li = document.createElement('li');
    const title = ev.result === 'unknown' ? 'Unknown code' : esc(ev.name);
    const meta = ev.result === 'unknown'
      ? `<b>${esc(ev.code)}</b> not in the catalogue`
      : `<b>${esc(ev.code)}</b> · ${esc(String(ev.label).replace('Rack ', ''))}`;
    li.innerHTML = `<div class="ic ${ev.result}">${ICONS[ev.result] || ICONS.info}</div>
      <div class="f-main"><div class="f-title">${title}</div><div class="f-meta">${meta}</div></div>
      <div class="f-right"><div class="f-word ${ev.result}">${esc(L.RESULT_WORDS[ev.result] || ev.result)}</div>
      <div class="f-time" data-t="${ev.t}">${L.fmtAgo(nowS() - ev.t)}</div></div>`;
    if (ev.rev === freshRev) li.classList.add('fresh');
    if (ev.slot) li.addEventListener('click', () => select(ev.slot, true));
    ol.appendChild(li);
  }
  $('feed-empty').hidden = model.feed.length > 0;
}

let lastStats = null;
function renderKPIs() {
  const st = L.stats(model, slots.length);
  $('k-occ').textContent = `${st.pct}%`;
  $('k-occ-bar').style.width = `${st.pct}%`;
  $('k-occ-sub').textContent = `${st.filled} of ${st.slots} slots`;
  $('k-ver').textContent = st.verified;
  $('k-ver-sub').textContent = st.filled ? `${Math.round(100 * st.verified / st.filled)}% of stock` : 'shelves empty';
  $('k-reads').textContent = st.reads;
  $('k-reads-sub').textContent = st.unknown ? `${st.unknown} unknown code${st.unknown > 1 ? 's' : ''}` : 'all codes recognised';
  const last = model.feed[0];
  $('k-last').textContent = last ? L.fmtAgo(nowS() - last.t) : 'none yet';
  $('k-last-sub').textContent = last ? (last.result === 'unknown' ? last.code : last.name) : 'waiting for the AMR';
  if (lastStats) {
    const kp = document.querySelectorAll('.kpi');
    if (st.filled !== lastStats.filled) bump(kp[0]);
    if (st.verified !== lastStats.verified) bump(kp[1]);
    if (st.reads !== lastStats.reads) bump(kp[2]);
  }
  lastStats = st;
}

/* ---------------- selection, card, tooltip */
let selected = null;
function fillCard(sid) {
  const s = slotById.get(sid), it = model.items[sid];
  const st = $('c-status');
  st.className = 'c-status ' + (!it ? 'empty' : it.state);
  st.textContent = !it ? 'Empty slot' : it.state === 'verified' ? 'Verified by AMR' : 'In stock';
  $('c-name').textContent = s.name;
  $('c-code').textContent = s.code;
  $('c-loc').textContent = s.label;
  $('c-cat').textContent = s.category || '-';
  $('c-time').textContent = it && it.state === 'verified' ? L.fmtAgo(nowS() - it.t) : 'not scanned yet';
}
function select(sid, fly) {
  const s = slotById.get(sid);
  if (!s) return;
  selected = sid;
  fillCard(sid);
  $('card').hidden = false;
  pulse(s, C.info);
  if (fly) { view.lastUserInput = clock(); flyTo(new THREE.Vector3(s.x, 0.8, s.z), 2.4, null, 900); }
}
function deselect() { $('card').hidden = true; selected = null; }
$('card-x').addEventListener('click', deselect);

const aabb = new THREE.Box3();
function pick(ray) {
  let best = null, bestD = Infinity;
  const hit = ray.intersectObjects([...boxes.values()], false)[0];
  if (hit) { best = hit.object.userData.slot; bestD = hit.distance; }
  const p = new THREE.Vector3();
  for (const s of slots) {
    if (boxes.has(s.id)) continue;
    aabb.min.set(s.x - s.sx / 2, s.y, s.z - s.sz / 2);
    aabb.max.set(s.x + s.sx / 2, s.y + s.sy, s.z + s.sz / 2);
    if (ray.ray.intersectBox(aabb, p)) {
      const d = p.distanceTo(ray.ray.origin);
      if (d < bestD) { bestD = d; best = s.id; }
    }
  }
  return best;
}

/* ================================================================ network */
let firstSnapshot = true;
function onSnapshot(snap) {
  const reset = !firstSnapshot && snap.rev !== model.rev;
  const d = L.applySnapshot(model, snap);
  // A snapshot is a restatement, not news: no animation, and anything the
  // AMR was on its way to do is dropped because the snapshot already has it.
  if (firstSnapshot || reset) dropQueue();
  for (const sid of d.removed) removeBox(sid);
  for (const sid of d.added) addBox(sid, false);
  for (const sid of [...d.added, ...d.removed, ...d.changed]) setTag(sid);
  if (firstSnapshot) for (const sid of Object.keys(model.items)) { addBox(sid, false); setTag(sid); }
  firstSnapshot = false;
  renderFeed(); renderKPIs();
}
function onScan(ev) {
  if (!L.applyScan(model, ev)) return;
  renderFeed(ev.rev); renderKPIs();
  const words = L.RESULT_WORDS[ev.result] || ev.result;
  if (ev.result === 'unknown') {
    toast({ kind: 'unknown', t1: 'Unknown code', t2: `<b>${esc(ev.code)}</b> is not in the catalogue, so nothing was placed` });
  } else {
    toast({ kind: ev.result, t1: `${words} · ${esc(ev.name)}`, t2: `<b>${esc(ev.code)}</b> → ${esc(ev.label)}` });
    enqueue(ev);
    if (selected === ev.slot) fillCard(selected);
  }
  if (ev.source !== 'sim') blinkAMR();
}

/* ================================================================ boot */
start({
  what: 'warehouse',
  layoutUrl: '/api/layout',
  eventsUrl: '/api/events',
  api: '/api',
  labels: '/labels?empty=1&limit=24',
  resetText: 'Reset the demo? Every scan is cleared and the shelves go back to the opening stock.',
  prepare(lay) {
    slots = lay.slots;
    slotById = new Map(slots.map(s => [s.id, s]));
    $('site').textContent = `${lay.name} · ${lay.site || ''} · ${lay.racks.length} racks, ${slots.length} slots`;
    document.title = `${lay.name} · Warehouse Twin`;
  },
  build() { buildRacks(); buildPallets(); },
  target: ev => slotById.get(ev.slot),
  apply: applyVisual,
  snapshot: onSnapshot,
  scan: onScan,
  search: {
    find: q => L.search(slots, q),
    none: 'No item, code or rack matches',
    row: s => {
      const it = model.items[s.id];
      return `<div><div>${esc(s.name)}</div><div class="r-code">${esc(s.code)}</div></div><div class="r-loc">${esc(s.label)}<br>${!it ? 'empty' : it.state === 'verified' ? 'verified' : 'in stock'}</div>`;
    },
    choose: s => select(s.id, true),
  },
  picking: {
    pick,
    tip: sid => { const s = slotById.get(sid), it = model.items[sid]; return `${esc(it ? s.name : 'Empty slot')}<b>${esc(s.code)}</b>`; },
    select, deselect,
  },
  tickUI() { renderKPIs(); if (selected) fillCard(selected); },
  debug: () => `boxes ${boxes.size}`,
  expose: { boxes },
});
