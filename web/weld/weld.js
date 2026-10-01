/* weld.js - the weld inspection digital twin: a DRAWN fabrication bay in
 * three zones, with workpieces on the floor whose welds the AMR drives to and
 * inspects. Each weld has one QR tag on the floor beside it; a read of that
 * tag records an inspection, and the weld's marker turns green (passed) or red
 * (defect found).
 *
 * Nothing here is captured. The bay comes from /api/weld/layout
 * (weld_layout.py expands web/weld/demo_weld.json) and the only live input is
 * the event stream /api/weld/events from twin_server.py. The hall, the camera,
 * the pretend AMR, the chips and the stream handling are twin_kit.js, shared
 * with every twin; what an inspected weld looks like and how the panels report
 * it is weld_view.js, shared with the room's inspection zones; this file is
 * only the bay's workpieces and decor. The bookkeeping that is not drawing
 * (stats, search, event order, words) is weld_logic.js, tested under node by
 * tests/js_weld.mjs.
 *
 * THE GRADE. The AMR reads the tag; nothing on the robot judges a weld yet, so
 * unless the scanner sends a grade, the server grades from the demo's fixed
 * condition for that weld (weld_layout.py). The card says which ("Graded by").
 *
 */
import { THREE, $, C, definePalette, mat, canvasTex, textPlane, instanced, start, scene, fx, layout } from '../twin/twin_kit.js';
import { weldView } from './weld_view.js';

/* The weld bay's own colours, both modes (the hall's are in the kit). A pass
 * is the twin's accent and a defect the theme's stop red, exactly as in
 * weld.css, so the floor and the panels agree. */
definePalette({
  steel: 0x9aa5b1, steelDark: 0x6b7682, plate: 0xaab3bd, bead: 0x56606b, heat: 0x7c7f9c,
  stand: 0xf2b630, standTop: 0x3a424c, timber: 0xb7895a, qrTag: 0xffffff,
  benchTop: 0x7d8792, benchLeg: 0x3a424c, cylA: 0x3f7fc4, cylB: 0x8d97a2, cylC: 0xd4a62a,
  screenFrame: 0x3a424c, screen: 0xf07a2a, chalk: 0xffffff,
  pass: 0x22b35e, fail: 0xd9493f, failBead: 0xe0574c, pending: 0x6f7a87,
}, {
  steel: 0x6f8aa3, steelDark: 0x4d6680, plate: 0x5a7189, bead: 0x9fb3c6, heat: 0x7d7aa8,
  stand: 0xb8902e, standTop: 0x16222e, timber: 0x7a6247, qrTag: 0xb9c6d3,
  benchTop: 0x4a6178, benchLeg: 0x16222e, cylA: 0x4f7fb8, cylB: 0x5f7387, cylC: 0xa0832e,
  screenFrame: 0x2c4155, screen: 0x9a4a22, chalk: 0xaebdcc,
  pass: 0x3fd0c9, fail: 0xff5a4f, failBead: 0xff6b5e, pending: 0x7c93a8,
});

/* The weld-inspection view: rings, tags, pins, halos and the panels. Its tag
 * sits on the floor between the weld and where the AMR stands, just outside
 * the workpiece's footprint. */
let stationById = new Map();
const V = weldView({
  tagSpot: w => {
    const s = stationById.get(w.station), M = smap(s);
    const [nx, nz] = M.size(0, M.out), off = s.across / 2 + 0.22;
    return [nx ? (s.x0 + s.x1) / 2 + nx * off : w.x, nz ? (s.z0 + s.z1) / 2 + nz * off : w.z];
  },
});

/* A station in its own frame: `along` runs its length, `across` its width.
 * Every workpiece below builds in those two and maps once, here (the same
 * idea as the warehouse's rackMap). */
function smap(s) {
  const fx_ = s.axis === 'x';
  return {
    at: (a, c) => fx_ ? [s.x0 + a, s.z0 + c] : [s.x0 + c, s.z0 + a],
    size: (sa, sc) => fx_ ? [sa, sc] : [sc, sa],
    out: (s.face === '+z' || s.face === '+x') ? 1 : -1,
    // the unit vector along the station, for things that must be turned
    dir: fx_ ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1),
  };
}

/* Instanced meshes of any geometry with a rotation each: {p, q, s}. */
function instancedRot(list, geo, material, { cast = true, receive = true } = {}) {
  const m = new THREE.InstancedMesh(geo, material, Math.max(1, list.length));
  const mt = new THREE.Matrix4(), p = new THREE.Vector3(), s = new THREE.Vector3();
  list.forEach((b, i) => m.setMatrixAt(i, mt.compose(p.set(...b.p), b.q, s.set(...b.s))));
  m.count = list.length;
  m.castShadow = cast; m.receiveShadow = receive;
  m.instanceMatrix.needsUpdate = true;
  m.computeBoundingSphere();
  return m;
}
const UP = new THREE.Vector3(0, 1, 0);
const along = dir => new THREE.Quaternion().setFromUnitVectors(UP, dir);

/* ================================================================ build */
function buildStations() {
  const D = layout.dims;
  const steel = mat('steel', { roughness: 0.42, metalness: 0.55 });
  const steelDark = mat('steelDark', { roughness: 0.5, metalness: 0.5 });
  const plateMat = mat('plate', { roughness: 0.62, metalness: 0.45 });
  const standMat = mat('stand', { roughness: 0.6 });
  const standTop = mat('standTop', { roughness: 0.6 });
  const timber = mat('timber', { roughness: 0.95 });
  const heatMat = mat('heat', { roughness: 0.5, metalness: 0.5 });
  const chalk = mat('chalk', { roughness: 1 });
  const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 40, 1);

  const standBoxes = [], cradles = [], dunnage = [], webs = [], ticks = [];
  const steelBoxes = [], plateBoxes = [];
  const beadBoxes = [], beadBoxOwner = [];       // beam fillets and plate seam segments
  const bands = [], bandOwner = [];              // pipe girth welds
  const heatBands = [];
  const pipes = [], flanges = [];

  for (const s of layout.stations) {
    const M = smap(s), cA = s.across / 2;
    if (s.type === 'pipe') {
      const r = D.pipe.od / 2, cy = D.pipe.stand_h + r, q = along(M.dir);
      const [px, pz] = M.at(s.length / 2, cA);
      pipes.push({ p: [px, cy, pz], q, s: [r, s.length - 0.08, r] });
      for (const a of [0.04, s.length - 0.04]) {
        const [fx0, fz0] = M.at(a, cA);
        flanges.push({ p: [fx0, cy, fz0], q, s: [r * 1.32, 0.05, r * 1.32] });
      }
      for (const a of s.stands_at) {
        const [x, z] = M.at(a, cA);
        let [sx, sz] = M.size(0.12, s.across - 0.08);
        standBoxes.push([x, 0.02, z, sx, 0.04, sz]);
        [sx, sz] = M.size(0.07, 0.07);
        standBoxes.push([x, (D.pipe.stand_h - 0.07) / 2, z, sx, D.pipe.stand_h - 0.07, sz]);
        [sx, sz] = M.size(0.11, 0.40);
        cradles.push([x, D.pipe.stand_h - 0.04, z, sx, 0.08, sz]);
      }
      s.welds.forEach((wid, k) => {
        const [x, z] = M.at(s.welds_at[k], cA);
        bands.push({ p: [x, cy, z], q, s: [r + 0.014, 0.05, r + 0.014] });
        bandOwner.push(wid);
        heatBands.push({ p: [x, cy, z], q, s: [r + 0.004, 0.15, r + 0.004] });
      });
    } else if (s.type === 'beam') {
      const b = D.beam, tf = 0.02, tw = 0.014, y0 = b.dunnage_h;
      for (const a of s.stands_at) {
        const [x, z] = M.at(a, cA); const [sx, sz] = M.size(0.14, s.across);
        dunnage.push([x, y0 / 2, z, sx, y0, sz]);
      }
      const [x, z] = M.at(s.length / 2, cA);
      let [sx, sz] = M.size(s.length, b.flange);
      steelBoxes.push([x, y0 + tf / 2, z, sx, tf, sz], [x, y0 + b.depth - tf / 2, z, sx, tf, sz]);
      [sx, sz] = M.size(s.length, tw);
      webs.push([x, y0 + b.depth / 2, z, sx, b.depth - 2 * tf, sz]);
      const hIn = b.depth - 2 * tf, wSt = b.flange / 2 - tw / 2 - 0.012;
      s.welds.forEach((wid, k) => {
        const a = s.welds_at[k];
        for (const side of [-1, 1]) {
          const off = side * (tw / 2 + wSt / 2);
          const [stx, stz] = M.at(a, cA + off); const [ssx, ssz] = M.size(0.014, wSt);
          webs.push([stx, y0 + b.depth / 2, stz, ssx, hIn, ssz]);
          // the fillet beads: up the web, and along both flanges
          const [vx, vz] = M.at(a, cA + side * (tw / 2 + 0.008)); const [vsx, vsz] = M.size(0.034, 0.016);
          beadBoxes.push([vx, y0 + b.depth / 2, vz, vsx, hIn, vsz]); beadBoxOwner.push(wid);
          const [hx, hz] = M.at(a, cA + off); const [hsx, hsz] = M.size(0.034, wSt);
          beadBoxes.push([hx, y0 + tf + 0.008, hz, hsx, 0.016, hsz]); beadBoxOwner.push(wid);
          beadBoxes.push([hx, y0 + b.depth - tf - 0.008, hz, hsx, 0.016, hsz]); beadBoxOwner.push(wid);
        }
      });
    } else {
      const t = D.plate.t, half = cA - 0.012;
      for (const c of [half / 2, s.across - half / 2]) {
        const [x, z] = M.at(s.length / 2, c); const [sx, sz] = M.size(s.length, half);
        plateBoxes.push([x, t / 2, z, sx, t, sz]);
      }
      const seg = s.length / s.welds.length;
      s.welds.forEach((wid, k) => {
        const [x, z] = M.at(s.welds_at[k], cA); const [sx, sz] = M.size(seg - 0.05, 0.03);
        beadBoxes.push([x, t + 0.004, z, sx, 0.016, sz]); beadBoxOwner.push(wid);
        if (k > 0) {
          // a chalk tick where one inspection segment ends and the next begins
          const [tx, tz] = M.at(seg * k, cA); const [tsx, tsz] = M.size(0.014, 0.24);
          ticks.push([tx, t + 0.0015, tz, tsx, 0.003, tsz]);
        }
      });
    }
    // The workpiece's id, painted on the floor (or on the plate) at its start.
    const id = textPlane(s.id, 0.42, () => ({ color: C.idInk, bg: C.idBg, border: C.idLine, fontPx: 150, radius: 0.18 }));
    const [lx, lz] = s.type === 'plate' ? M.at(0.42, s.across * 0.2) : M.at(-0.5, cA);
    id.rotation.x = -Math.PI / 2;
    id.position.set(lx, s.type === 'plate' ? D.plate.t + 0.004 : 0.014, lz);
    scene.add(id);
  }

  scene.add(instancedRot(pipes, unitCyl, steel), instancedRot(flanges, unitCyl, steel));
  scene.add(instancedRot(heatBands, unitCyl, heatMat));
  scene.add(instanced(standBoxes, standMat), instanced(cradles, standTop), instanced(dunnage, timber));
  scene.add(instanced(steelBoxes, steelDark), instanced(webs, steelDark), instanced(plateBoxes, plateMat));
  if (ticks.length) scene.add(instanced(ticks, chalk, { cast: false }));

  // Beads are the welds themselves: one instance colour each, so a defect
  // turns its own bead red without a material per weld.
  const beadMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55, metalness: 0.35 });
  const boxBeads = instanced(beadBoxes, beadMat);
  const ringBeads = instancedRot(bands, unitCyl, beadMat);
  beadBoxOwner.forEach((wid, i) => V.addBead(wid, boxBeads, i));
  bandOwner.forEach((wid, i) => V.addBead(wid, ringBeads, i));
  scene.add(boxBeads, ringBeads);
}

/* ================================================================ decor */
function buildDecor() {
  const benchTop = mat('benchTop', { roughness: 0.5, metalness: 0.4 });
  const benchLeg = mat('benchLeg', { roughness: 0.6 });
  const frame = mat('screenFrame', { roughness: 0.6 });
  const cyl = ['cylA', 'cylB', 'cylC'].map(k => mat(k, { roughness: 0.45, metalness: 0.2 }));
  const capMat = mat('benchLeg', { roughness: 0.5, metalness: 0.4 });
  const cylGeo = new THREE.CylinderGeometry(0.11, 0.11, 1.3, 24);
  const domeGeo = new THREE.SphereGeometry(0.11, 24, 10, 0, Math.PI * 2, 0, Math.PI / 2);
  const capGeo = new THREE.CylinderGeometry(0.045, 0.055, 0.1, 14);
  const boxes = { top: [], leg: [], frame: [] };
  for (const d of layout.decor || []) {
    if (d.type === 'cylinders') {
      const n = d.n || 3;
      for (let i = 0; i < n; i++) {
        const x = d.x + (i - (n - 1) / 2) * 0.34, m = cyl[i % 3];
        const c = new THREE.Mesh(cylGeo, m); c.position.set(x, 0.67, d.z);
        const dome = new THREE.Mesh(domeGeo, m); dome.position.set(x, 1.32, d.z);
        const cap = new THREE.Mesh(capGeo, capMat); cap.position.set(x, 1.47, d.z);
        for (const o of [c, dome, cap]) { o.castShadow = true; o.receiveShadow = true; scene.add(o); }
      }
      // the restraint chain's rail behind them
      boxes.frame.push([d.x, 1.0, d.z - 0.16, 0.34 * n + 0.1, 0.04, 0.03]);
      boxes.frame.push([d.x, 0.01, d.z, 0.34 * n + 0.1, 0.02, 0.5]);
    } else if (d.type === 'bench') {
      const ax = (d.axis || 'x') === 'x';
      const [a, c] = ax ? [1.8, 0.8] : [0.8, 1.8];
      boxes.top.push([d.x, 0.86, d.z, a, 0.06, c], [d.x, 0.22, d.z, a - 0.1, 0.03, c - 0.1]);
      for (const sa of [-1, 1]) for (const sc of [-1, 1]) {
        boxes.leg.push([d.x + sa * (a / 2 - 0.06), 0.42, d.z + sc * (c / 2 - 0.06), 0.06, 0.84, 0.06]);
      }
      const vx = ax ? d.x + a / 2 - 0.22 : d.x, vz = ax ? d.z : d.z + c / 2 - 0.22;
      boxes.leg.push([vx, 0.98, vz, 0.2, 0.16, 0.22]);
    } else if (d.type === 'screen') {
      // A welding screen: a dark frame and a translucent orange curtain.
      const alongX = (d.x1 - d.x0) > (d.z1 - d.z0);
      const cx = (d.x0 + d.x1) / 2, cz = (d.z0 + d.z1) / 2, len = alongX ? d.x1 - d.x0 : d.z1 - d.z0;
      for (const e of [-1, 1]) {
        const px = alongX ? cx + e * len / 2 : cx, pz = alongX ? cz : cz + e * len / 2;
        boxes.frame.push([px, 1.0, pz, 0.05, 2.0, 0.05], [px, 0.015, pz, alongX ? 0.08 : 0.5, 0.03, alongX ? 0.5 : 0.08]);
      }
      boxes.frame.push([cx, 2.0, cz, alongX ? len : 0.04, 0.04, alongX ? 0.04 : len]);
      const curtain = new THREE.Mesh(new THREE.BoxGeometry(alongX ? len - 0.06 : 0.01, 1.8, alongX ? 0.01 : len - 0.06),
        mat('screen', { transparent: true, opacity: 0.3, depthWrite: false, side: THREE.DoubleSide }, THREE.MeshBasicMaterial));
      curtain.position.set(cx, 1.05, cz);
      fx.add(curtain);
    }
  }
  scene.add(instanced(boxes.top, benchTop), instanced(boxes.leg, benchLeg), instanced(boxes.frame, frame));
}

/* ================================================================ boot */
start({
  what: 'weld bay',
  layoutUrl: '/api/weld/layout',
  eventsUrl: '/api/weld/events',
  api: '/api/weld',
  labels: '/labels?twin=weld&pending=1&limit=24',
  resetText: 'Reset the demo? Every inspection from this session is cleared and the bay goes back to where the previous shift left it.',
  prepare(lay) {
    V.index(lay);
    stationById = new Map(lay.stations.map(s => [s.id, s]));
    const z = (lay.zones || []).length;
    $('site').textContent = `${lay.name} · ${lay.site || ''} · ${z} zones, ${lay.stations.length} workpieces, ${lay.welds.length} welds`;
    document.title = `${lay.name} · Weld Twin`;
  },
  build() { buildStations(); buildDecor(); V.buildMarkers(); },
  flyZoom: 2.1,
  ...V.spec,
  search: { ...V.spec.search, none: 'No weld, code, workpiece or defect matches' },
});
