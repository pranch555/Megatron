/* twin.js - the warehouse digital twin: a DRAWN warehouse whose racks fill in
 * live as the AMR reads QR codes.
 *
 * Nothing in this scene is captured. Walls, zones and racks are built from
 * /api/layout (twin_layout.py expands web/twin/demo_warehouse.json), and the
 * only live input is the event stream from twin_server.py: "code X was read,
 * it belongs to slot Y". Each slot has exactly one code, so a read either
 * slides a box onto an empty shelf or turns a stocked slot's tag green.
 *
 * The AMR drawn here is a STAND-IN. The demo warehouse is fictional, so there
 * is no real pose to put it at; it drives to the slot that was just read so
 * the viewer can see where the item went. Switch it off with "Animate AMR"
 * and every read is applied the moment it arrives.
 *
 * Three rules, each from this repo's own history:
 *   - silence must not look like working: the page shows whether it is
 *     connected AND whether the AMR is sending heartbeats, separately;
 *   - "how long ago" is measured on the SERVER's clock (twin_logic.touch),
 *     never the browser's, because a laptop is not synchronised with the Jetson;
 *   - nothing here can drive the tank: this page talks only to twin_server.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import * as L from './twin_logic.js';

const $ = id => document.getElementById(id);
const QS = new URLSearchParams(location.search);
const TOKEN = QS.get('token') || '';
// ?lite=1: no shadows and 1x pixels, for a weak GPU or a headless test browser
// rendering in software (measured here at 0.1 frames a second with shadows).
const LITE = QS.has('lite');

/* DAY AND NIGHT. The page's panels take their colours from ../theme/theme.css;
 * a WebGL scene cannot read CSS, so its two palettes live here, matched to the
 * same two themes: Clean suite by day, Night shift by night. At night amber
 * means the AMR and teal means the warehouse, as on every Megatron page, so
 * `accent` (what the warehouse verified) and `amr` (the robot's own lights)
 * are separate keys even though by day both are the one green.
 *
 * Switching mode RECOLOURS the scene in place (repaint) rather than rebuilding
 * it, so every box on the shelves, the AMR mid-drive and the camera all stay
 * exactly where they were. Every colour is set through onPaint() so that it
 * is one list to walk. */
const PAL = {
  day: {
    bg: 0xeef1f5, slab: 0xf3f5f8, wall: 0xfbfcfd, rib: 0xebeef2, pilaster: 0xf4f6f8,
    cap: 0xdfe4ea, doorFrame: 0x9aa4af, frame: 0x3a424c, beam: 0x59636e, shelf: 0xd3d8de,
    tagEmpty: 0xd9dee4, tagStock: 0x98a2ad, accent: 0x22b35e, info: 0x2f86d6,
    amrBody: 0xfdfdfe, amrTrack: 0x272d35, amrBlack: 0x15181c, amr: 0x22b35e, amber: 0xf0a238,
    pallet: 0xc7a472, dockPad: 0x3a434e, kraft: 0xffffff, hatch: 0xffffff,
    hemiSky: 0xffffff, hemiGround: 0xdfe4ea, hemiI: 2.5, sun: 0xffffff, sunI: 1.9,
    zoneMix: 0, zoneInk: '#ffffff', zoneInkA: 1,
    signInk: '#5b6571', signBg: '#e5e9ee', signLine: '#cdd3da',
    idInk: '#2e3640', idBg: '#ffffff', idLine: '#cfd5dc', dockInk: '#4b5561',
    tick: '#22b35e', tickInk: '#ffffff',
  },
  night: {
    bg: 0x0b131b, slab: 0x132130, wall: 0x1b2a39, rib: 0x172533, pilaster: 0x1e2e3e,
    cap: 0x2c4155, doorFrame: 0x4a6178, frame: 0x6f8aa3, beam: 0x55708a, shelf: 0x223242,
    tagEmpty: 0x243546, tagStock: 0x6d8397, accent: 0x3fd0c9, info: 0x7fb3ff,
    amrBody: 0xdce6ef, amrTrack: 0x16222e, amrBlack: 0x0b131b, amr: 0xffb547, amber: 0xffb547,
    pallet: 0x8a7352, dockPad: 0x243546, kraft: 0xb9b2a8, hatch: 0x9a9a9a,
    hemiSky: 0xcfdcea, hemiGround: 0x0b131b, hemiI: 2.1, sun: 0xe6eef8, sunI: 1.5,
    zoneMix: 0.62, zoneInk: '#dce6ef', zoneInkA: 0.55,
    signInk: '#aebdcc', signBg: '#16222e', signLine: '#2c4155',
    idInk: '#dce6ef', idBg: '#16222e', idLine: '#2c4155', dockInk: '#8aa0b3',
    tick: '#3fd0c9', tickInk: '#0b131b',
  },
};
const modeNow = () => (window.Megatron && window.Megatron.mode()) === 'night' ? 'night' : 'day';
const C = { ...PAL[modeNow()] };
// The page's own font (Figtree by day, Sora by night), read from theme.css so
// the lettering painted into the scene matches the lettering around it.
function sceneFont() {
  const f = getComputedStyle(document.documentElement).getPropertyValue('--sans').trim();
  return f || '"Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif';
}
let FONT = sceneFont();
const painters = [];
function onPaint(fn) { painters.push(fn); fn(); return fn; }
// A material whose colour comes from the palette: `key` names it in C.
function mat(key, opts = {}, Kind = THREE.MeshStandardMaterial) {
  const m = new Kind(opts);
  onPaint(() => m.color.setHex(C[key]));
  return m;
}

/* ================================================================ state */
const model = L.emptyModel();
let layout = null, slots = [], slotById = new Map(), grid = null;
let renderer, scene, camera, controls, composer, aoPass, fx;
let useAO = QS.get('ao') !== '0' && !QS.has('lite'), animateAMR = true, follow = true;
let lastUserInput = -1e9;
const boxes = new Map();          // slot id -> Mesh
const tagIndex = new Map();       // slot id -> instance index
let tags = null;                  // InstancedMesh of slot tags
const wallGroups = [];
const tweens = [];
const clock = () => performance.now() / 1000;

/* ================================================================ helpers */
function hash(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967295; }
const ease = { out: k => 1 - Math.pow(1 - k, 3), inOut: k => k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2,
  back: k => { const c1 = 1.5, c3 = c1 + 1; return 1 + c3 * Math.pow(k - 1, 3) + c1 * Math.pow(k - 1, 2); } };
function tween(dur, fn, done) { tweens.push({ t0: clock(), dur, fn, done }); }
function runTweens() {
  const now = clock();
  for (let i = tweens.length - 1; i >= 0; i--) {
    const t = tweens[i], k = Math.min(1, (now - t.t0) / t.dur);
    t.fn(k);
    if (k >= 1) { tweens.splice(i, 1); t.done && t.done(); }
  }
}

function canvasTex(w, h, draw) {
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  draw(g, w, h);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

/* Lettering painted into the scene. `style` is a FUNCTION of the palette, so
 * a mode change can redraw it: new colours, new font, and a new width, since
 * Sora and Figtree do not set the same word at the same length. */
function textPlane(text, heightM, style = () => ({})) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
    new THREE.MeshStandardMaterial({ transparent: true, roughness: 1, depthWrite: false }));
  onPaint(() => {
    const { color = '#ffffff', alpha = 1, weight = 800, bg = null, border = null, radius = 0.2, fontPx = 180 } = style();
    const probe = document.createElement('canvas').getContext('2d');
    probe.font = `${weight} ${fontPx}px ${FONT}`;
    const tw = probe.measureText(text).width;
    const H = Math.round(fontPx * 1.35), W = Math.round(tw + fontPx * (bg ? 0.9 : 0.25));
    const tex = canvasTex(W, H, (g, w, h) => {
      if (bg) { roundRect(g, 4, 4, w - 8, h - 8, h * radius); g.fillStyle = bg; g.fill();
        if (border) { g.lineWidth = 6; g.strokeStyle = border; g.stroke(); } }
      g.font = `${weight} ${fontPx}px ${FONT}`;
      g.globalAlpha = alpha;
      g.fillStyle = color; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(text, w / 2, h / 2 + fontPx * 0.04);
    });
    if (m.material.map) m.material.map.dispose();
    m.material.map = tex; m.material.needsUpdate = true;
    m.geometry.dispose();
    m.geometry = new THREE.PlaneGeometry(heightM * W / H, heightM);
  });
  return m;
}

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

/* ================================================================ scene */
function initRenderer() {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: QS.has('shot') });
  renderer.setPixelRatio(LITE ? 1 : Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = !LITE;
  // r186 removed PCFSoftShadowMap and falls back to this with a warning.
  renderer.shadowMap.type = THREE.PCFShadowMap;
  $('stage').appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color();
  onPaint(() => scene.background.setHex(C.bg));
  fx = new THREE.Group();                    // effects: kept out of the AO pass
  scene.add(fx);

  camera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 500);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.screenSpacePanning = false;       // pan along the floor, not the screen
  controls.minPolarAngle = 0.0;
  controls.maxPolarAngle = 1.22;
  controls.minZoom = 0.6;
  controls.maxZoom = 6;
  controls.zoomSpeed = 1.2;
  controls.addEventListener('start', () => { lastUserInput = clock(); });

  const hemi = new THREE.HemisphereLight();
  scene.add(hemi);
  const sun = new THREE.DirectionalLight();
  onPaint(() => {
    hemi.color.setHex(C.hemiSky); hemi.groundColor.setHex(C.hemiGround); hemi.intensity = C.hemiI;
    sun.color.setHex(C.sun); sun.intensity = C.sunI;
  });
  sun.castShadow = true;
  // 2048 covers the 28 x 18 m hall at about 1.4 cm a texel, and 4096 is four
  // times the fill cost for a laptop's integrated GPU.
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0003;
  sun.shadow.normalBias = 0.025;
  sun.shadow.radius = 3;
  scene.add(sun, sun.target);
  scene.userData.sun = sun;

  composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  aoPass = new GTAOPass(scene, camera, 256, 256);
  aoPass.updateGtaoMaterial({ radius: 0.55, distanceExponent: 1.0, thickness: 1.6, scale: 1.25, samples: 16 });
  aoPass.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 });
  aoPass.blendIntensity = 0.95;
  // The AO pass renders the scene again for depth and normals, and a
  // transparent beam or glow would be treated as solid there and cast a
  // grey halo. Hide the effects for exactly that pass.
  const aoRender = aoPass.render.bind(aoPass);
  aoPass.render = (...a) => { const v = fx.visible; fx.visible = false; try { aoRender(...a); } finally { fx.visible = v; } };
  composer.addPass(aoPass);
  composer.addPass(new OutputPass());
}

function sizeAll() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h);
  composer.setSize(w, h);
  composer.setPixelRatio(renderer.getPixelRatio());
  fitFrustum();
}

/* Fit the drawn warehouse into the part of the window the panels do not
 * cover. The frustum is made ASYMMETRIC rather than moving the camera, so
 * orbiting still turns about the middle of the warehouse. */
const ISO = new THREE.Vector3(1, 1.1, 1.22).normalize();
function fitFrustum() {
  if (!layout) return;
  const w = window.innerWidth, h = window.innerHeight;
  const feed = document.querySelector('.feed').getBoundingClientRect();
  const wide = feed.left > w * 0.5;
  const free = { x0: 12, x1: wide ? feed.left - 8 : w - 12, y0: wide ? 150 : 200, y1: wide ? h - 64 : feed.top - 60 };
  const W = layout.floor.w, D = layout.floor.d, H = layout.walls.height;
  const tmp = new THREE.PerspectiveCamera();
  tmp.position.copy(new THREE.Vector3(W / 2, 0, D / 2)).addScaledVector(ISO, 100);
  tmp.lookAt(W / 2, 0, D / 2); tmp.updateMatrixWorld();
  const inv = tmp.matrixWorldInverse;
  let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity;
  for (const x of [-0.5, W + 0.5]) for (const z of [-0.5, D + 0.5]) for (const y of [-0.3, H * 0.5]) {
    const v = new THREE.Vector3(x, y, z).applyMatrix4(inv);
    a = Math.min(a, v.x); b = Math.max(b, v.x); c = Math.min(c, v.y); d = Math.max(d, v.y);
  }
  const ppm = Math.min((free.x1 - free.x0) / (b - a), (free.y1 - free.y0) / (d - c));
  const fx0 = (free.x0 + free.x1) / 2, fy0 = (free.y0 + free.y1) / 2;
  const cx = (a + b) / 2, cy = (c + d) / 2;
  camera.left = cx - fx0 / ppm; camera.right = camera.left + w / ppm;
  camera.top = cy + fy0 / ppm; camera.bottom = camera.top - h / ppm;
  camera.updateProjectionMatrix();
}

function home(dur = 0) {
  const W = layout.floor.w, D = layout.floor.d;
  const tgt = new THREE.Vector3(W / 2, 0, D / 2);
  flyTo(tgt, 1, ISO, dur);
}

function flyTo(target, zoom, dir = null, dur = 900) {
  const t0 = controls.target.clone(), z0 = camera.zoom;
  const off0 = camera.position.clone().sub(controls.target);
  const off1 = dir ? dir.clone().normalize().multiplyScalar(100) : off0.clone().setLength(100);
  if (dur <= 0) {
    controls.target.copy(target); camera.position.copy(target).add(off1);
    camera.zoom = zoom; camera.updateProjectionMatrix(); controls.update(); return;
  }
  tween(dur / 1000, k => {
    const e = ease.inOut(k);
    controls.target.lerpVectors(t0, target, e);
    const off = new THREE.Vector3().lerpVectors(off0.clone().setLength(100), off1, e).setLength(100);
    camera.position.copy(controls.target).add(off);
    camera.zoom = z0 + (zoom - z0) * e;
    camera.updateProjectionMatrix();
  });
}

/* ================================================================ build */
const unitBox = new THREE.BoxGeometry(1, 1, 1);
function instanced(list, material, { cast = true, receive = true } = {}) {
  const m = new THREE.InstancedMesh(unitBox, material, Math.max(1, list.length));
  const mat = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3();
  list.forEach((b, i) => m.setMatrixAt(i, mat.compose(p.set(b[0], b[1], b[2]), q, s.set(b[3], b[4], b[5]))));
  m.count = list.length;
  m.castShadow = cast; m.receiveShadow = receive;
  m.instanceMatrix.needsUpdate = true;
  m.computeBoundingSphere();
  return m;
}

function buildFloor() {
  const W = layout.floor.w, D = layout.floor.d, t = layout.walls.thickness;
  const slab = new THREE.Mesh(new RoundedBoxGeometry(W + 2 * t + 0.7, 0.36, D + 2 * t + 0.7, 3, 0.12),
    mat('slab', { roughness: 0.95 }));
  slab.position.set(W / 2, -0.18, D / 2);
  slab.receiveShadow = true;
  scene.add(slab);

  for (const z of layout.zones || []) {
    const inset = 0.14, r = 0.3;
    const x0 = z.x0 + inset, x1 = z.x1 - inset, z0 = z.z0 + inset, z1 = z.z1 - inset;
    const sh = new THREE.Shape();
    sh.moveTo(x0 + r, -z0); sh.lineTo(x1 - r, -z0); sh.quadraticCurveTo(x1, -z0, x1, -z0 - r);
    sh.lineTo(x1, -z1 + r); sh.quadraticCurveTo(x1, -z1, x1 - r, -z1);
    sh.lineTo(x0 + r, -z1); sh.quadraticCurveTo(x0, -z1, x0, -z1 + r);
    sh.lineTo(x0, -z0 - r); sh.quadraticCurveTo(x0, -z0, x0 + r, -z0);
    // The layout's zone colours are chosen for a white floor; at night they
    // are mixed toward the slab so the zones read as zones and not as lamps.
    const zm = new THREE.MeshStandardMaterial({ roughness: 1 });
    const zc = () => new THREE.Color(z.color).lerp(new THREE.Color(C.slab), C.zoneMix);
    const m = new THREE.Mesh(new THREE.ShapeGeometry(sh, 6), zm);
    m.rotation.x = -Math.PI / 2; m.position.y = 0.004; m.receiveShadow = true;
    scene.add(m);
    const lbl = textPlane(z.label || z.id, 1.35, () => ({ color: C.zoneInk, alpha: C.zoneInkA }));
    const at = z.label_at || [(z.x0 + z.x1) / 2, z.z1 - 1];
    lbl.rotation.x = -Math.PI / 2; lbl.position.set(at[0], 0.012, at[1]);
    lbl.receiveShadow = true;
    scene.add(lbl);
    const sw = document.createElement('div');
    sw.className = 'lg-row';
    sw.innerHTML = `<i class="sw"></i>${z.label || z.id}`;
    $('lg-zones').appendChild(sw);
    // the legend shows the colour actually drawn, in either mode
    onPaint(() => { const c = zc(); zm.color.copy(c); sw.firstChild.style.background = `#${c.getHexString()}`; });
  }

  // A hatched safety strip inside every door: the loading bay.
  for (const d of layout.doors || []) {
    const hatch = canvasTex(256, 512, (g, w, h) => {
      g.fillStyle = '#f3c843'; g.fillRect(0, 0, w, h);
      g.strokeStyle = '#2f343b'; g.lineWidth = 26;
      for (let k = -h; k < w + h; k += 72) { g.beginPath(); g.moveTo(k, 0); g.lineTo(k + h, h); g.stroke(); }
    });
    const depth = 1.4, len = d.to - d.from;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat('hatch', { map: hatch, roughness: 1 }));
    m.rotation.x = -Math.PI / 2; m.receiveShadow = true;
    const mid = (d.from + d.to) / 2, W = layout.floor.w, Dd = layout.floor.d;
    if (d.wall === 'west') { m.position.set(depth / 2, 0.01, mid); m.scale.set(depth, len, 1); }
    if (d.wall === 'east') { m.position.set(W - depth / 2, 0.01, mid); m.scale.set(depth, len, 1); }
    if (d.wall === 'north') { m.position.set(mid, 0.01, depth / 2); m.scale.set(len, depth, 1); }
    if (d.wall === 'south') { m.position.set(mid, 0.01, Dd - depth / 2); m.scale.set(len, depth, 1); }
    scene.add(m);
  }
}

function buildWalls() {
  const W = layout.floor.w, D = layout.floor.d, H = layout.walls.height, t = layout.walls.thickness;
  const DOOR_H = 3.3;
  const wallMat = mat('wall', { roughness: 0.92 });
  const ribMat = mat('rib', { roughness: 0.9 });
  const pilMat = mat('pilaster', { roughness: 0.9 });
  const capMat = mat('cap', { roughness: 0.8 });
  const frameMat = mat('doorFrame', { roughness: 0.7 });
  // name, span along the wall, how a coordinate along it maps to (x, z),
  // the inner face, and the outward normal
  const defs = {
    north: { len: W + 2 * t, a0: -t, at: (u, off) => [u, -off], n: [0, -1], sz: (lu, lo) => [lu, lo] },
    south: { len: W + 2 * t, a0: -t, at: (u, off) => [u, D + off], n: [0, 1], sz: (lu, lo) => [lu, lo] },
    west: { len: D, a0: 0, at: (u, off) => [-off, u], n: [-1, 0], sz: (lu, lo) => [lo, lu] },
    east: { len: D, a0: 0, at: (u, off) => [W + off, u], n: [1, 0], sz: (lu, lo) => [lo, lu] },
  };
  for (const [name, w] of Object.entries(defs)) {
    const g = new THREE.Group();
    g.userData.normal = new THREE.Vector3(w.n[0], 0, w.n[1]);
    g.userData.name = name;
    const doors = (layout.doors || []).filter(d => d.wall === name).sort((p, q) => p.from - q.from);
    const solid = [], ribs = [], pils = [], frames = [];
    let u = w.a0;
    const piece = (u0, u1, y0, y1) => {
      if (u1 - u0 < 1e-3) return;
      const [cx, cz] = w.at((u0 + u1) / 2, t / 2);
      const [sx, sz] = w.sz(u1 - u0, t);
      solid.push([cx, (y0 + y1) / 2, cz, sx, y1 - y0, sz]);
    };
    for (const d of doors) {
      piece(u, d.from, 0, H);
      piece(d.from, d.to, DOOR_H, H);
      for (const [p, len] of [[d.from, 0.12], [d.to, 0.12]]) {
        const [cx, cz] = w.at(p, -0.03); const [sx, sz] = w.sz(len, 0.08);
        frames.push([cx, DOOR_H / 2, cz, sx, DOOR_H, sz]);
      }
      const [cx, cz] = w.at((d.from + d.to) / 2, -0.03); const [sx, sz] = w.sz(d.to - d.from + 0.12, 0.08);
      frames.push([cx, DOOR_H + 0.06, cz, sx, 0.12, sz]);
      u = d.to;
    }
    piece(u, w.a0 + w.len, 0, H);
    const inDoor = p => doors.some(d => p > d.from - 0.15 && p < d.to + 0.15);
    for (let p = w.a0 + 0.6; p < w.a0 + w.len - 0.3; p += 1.05) {
      if (inDoor(p)) continue;
      const [cx, cz] = w.at(p, -0.025); const [sx, sz] = w.sz(0.11, 0.05);
      ribs.push([cx, H / 2, cz, sx, H - 0.08, sz]);
    }
    for (let p = w.a0 + 3.5; p < w.a0 + w.len - 1; p += 7) {
      if (inDoor(p)) continue;
      const [cx, cz] = w.at(p, -0.08); const [sx, sz] = w.sz(0.42, 0.16);
      pils.push([cx, H / 2, cz, sx, H, sz]);
    }
    const [ccx, ccz] = w.at(w.a0 + w.len / 2, t / 2); const [csx, csz] = w.sz(w.len + 0.02, t + 0.04);
    g.add(instanced(solid, wallMat), instanced(ribs, ribMat), instanced(pils, pilMat),
          instanced([[ccx, H + 0.03, ccz, csx, 0.06, csz]], capMat));
    if (frames.length) g.add(instanced(frames, frameMat));
    for (const s of (layout.signs || []).filter(s => s.wall === name)) {
      const sign = textPlane(s.text, 1.0, () => ({ color: C.signInk, bg: C.signBg, border: C.signLine, fontPx: 150, radius: 0.12 }));
      const [cx, cz] = w.at(s.at, -0.07);
      sign.position.set(cx, H - 1.0, cz);
      sign.rotation.y = { north: 0, south: Math.PI, west: Math.PI / 2, east: -Math.PI / 2 }[name];
      sign.userData.sign = true;
      g.add(sign);
    }
    scene.add(g);
    wallGroups.push(g);
  }
}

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
function buildDecor() {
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
  if (layout.dock) {
    const k = layout.dock;
    const pad = new THREE.Mesh(new RoundedBoxGeometry(1.5, 0.05, 1.5, 2, 0.02), mat('dockPad', { roughness: 0.7 }));
    pad.position.set(k.x, 0.025, k.z); pad.receiveShadow = true;
    scene.add(pad);
    const stripe = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 0.08), mat('amr', {}, THREE.MeshBasicMaterial));
    stripe.rotation.x = -Math.PI / 2; stripe.position.set(k.x, 0.052, k.z + 0.62);
    scene.add(stripe);
    const lbl = textPlane('AMR DOCK', 0.34, () => ({ color: C.dockInk }));
    lbl.rotation.x = -Math.PI / 2; lbl.position.set(k.x, 0.013, k.z + 1.05);
    scene.add(lbl);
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

/* ================================================================ effects */
const outlines = new Map();       // slot id -> LineSegments, "the AMR is on its way"
function outlineGeo(s) {
  return new THREE.EdgesGeometry(new THREE.BoxGeometry(s.sx + 0.12, s.sy + 0.1, s.sz + 0.12));
}
function showIncoming(sid) {
  const s = slotById.get(sid);
  if (!s || outlines.has(sid)) return;
  const l = new THREE.LineSegments(outlineGeo(s), new THREE.LineBasicMaterial({ color: C.amber, transparent: true, opacity: 0.9 }));
  l.position.set(s.x, s.y + s.sy / 2, s.z);
  fx.add(l);
  outlines.set(sid, l);
}
function clearIncoming(sid) {
  const l = outlines.get(sid);
  if (l) { fx.remove(l); l.geometry.dispose(); outlines.delete(sid); }
}
function pulse(sid, color = C.accent) {
  const s = slotById.get(sid);
  if (!s) return;
  const g = new THREE.Group();
  const glow = new THREE.Mesh(new THREE.BoxGeometry(s.sx + 0.1, s.sy + 0.08, s.sz + 0.1),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.35, depthWrite: false }));
  const edges = new THREE.LineSegments(outlineGeo(s), new THREE.LineBasicMaterial({ color, transparent: true }));
  g.add(glow, edges);
  g.position.set(s.x, s.y + s.sy / 2, s.z);
  fx.add(g);
  tween(1.6, k => {
    const sc = 1 + 0.12 * ease.out(k);
    g.scale.set(sc, sc, sc);
    glow.material.opacity = 0.35 * (1 - k);
    edges.material.opacity = 1 - k;
  }, () => { fx.remove(g); glow.geometry.dispose(); edges.geometry.dispose(); });
}
function beam(from, to) {
  const dir = new THREE.Vector3().subVectors(from, to);
  const len = dir.length();
  const geo = new THREE.CylinderGeometry(0.02, 0.5, 1, 32, 1, true);
  const bm = new THREE.MeshBasicMaterial({ color: C.amr, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide });
  const m = new THREE.Mesh(geo, bm);
  m.position.copy(from).add(to).multiplyScalar(0.5);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  m.scale.set(1, len, 1);
  fx.add(m);
  tween(1.0, k => { bm.opacity = 0.28 * Math.sin(Math.PI * k); }, () => { fx.remove(m); geo.dispose(); bm.dispose(); });
}

/* Put one read on the shelf: the visual half of a scan. Decided from what
 * is DRAWN, not from the event's word, so a reconnect that already redrew
 * the slot cannot make a second box. */
function applyVisual(ev) {
  const sid = ev.slot;
  clearIncoming(sid);
  if (!boxes.has(sid)) addBox(sid, true);
  setTag(sid);
  pulse(sid);
}

/* ================================================================ the AMR */
const amr = { g: null, head: null, ring: null, x: 0, z: 0, yaw: 0, path: null, seg: 1, speed: 1.6,
  job: null, queue: [], phase: 'idle', t: 0, idleSince: 0, doneAt: 0, applied: false,
  atDock: true, homed: true };

function buildAMR() {
  const white = mat('amrBody', { roughness: 0.45 });
  const dark = mat('amrTrack', { roughness: 0.7 });
  const black = mat('amrBlack', { roughness: 0.4, metalness: 0.3 });
  const glow = mat('amr', { emissiveIntensity: 1.2 });
  onPaint(() => glow.emissive.setHex(C.amr));
  const g = new THREE.Group();
  for (const z of [-0.3, 0.3]) {
    const tr = new THREE.Mesh(new RoundedBoxGeometry(1.0, 0.22, 0.18, 3, 0.08), dark);
    tr.position.set(0, 0.11, z); g.add(tr);
  }
  const body = new THREE.Mesh(new RoundedBoxGeometry(0.86, 0.26, 0.5, 3, 0.07), white);
  body.position.set(0, 0.31, 0); g.add(body);
  for (const z of [-0.252, 0.252]) {
    const st = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.035, 0.01), glow);
    st.position.set(0.02, 0.33, z); g.add(st);
  }
  const lidar = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.11, 0.12, 28), black);
  lidar.position.set(0.24, 0.5, 0); g.add(lidar);
  const mast = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.46, 0.05), dark);
  mast.position.set(-0.2, 0.66, 0); g.add(mast);
  const head = new THREE.Group();
  head.position.set(-0.2, 0.92, 0);
  const cam = new THREE.Mesh(new RoundedBoxGeometry(0.13, 0.1, 0.3, 2, 0.02), dark);
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.03, 20), black);
  lens.rotation.z = Math.PI / 2; lens.position.set(0.075, 0, 0);
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.022, 12, 8), glow);
  led.position.set(0, 0.065, 0.1);
  head.add(cam, lens, led);
  g.add(head);
  g.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.66, 0.74, 56),
    mat('amr', { transparent: true, opacity: 0.45, depthWrite: false }, THREE.MeshBasicMaterial));
  ring.rotation.x = -Math.PI / 2;
  fx.add(ring);
  scene.add(g);
  amr.g = g; amr.head = head; amr.ring = ring;
  const k = layout.dock || { x: layout.floor.w / 2, z: layout.floor.d / 2, heading_deg: 0 };
  amr.x = k.x; amr.z = k.z; amr.yaw = (k.heading_deg || 0) * Math.PI / 180;
  amr.idleSince = clock();
}

function headingTo(dx, dz) { return Math.atan2(-dz, dx); }
function angDiff(a, b) { let d = a - b; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return d; }

function enqueue(ev) {
  if (!animateAMR) { applyVisual(ev); return; }
  showIncoming(ev.slot);
  amr.queue.push(ev);
  // A burst of reads (a pallet of labels waved past the camera) must not
  // turn into a minute of the AMR touring the warehouse. Keep the newest
  // two for it to drive to and put the rest on the shelf now.
  while (amr.queue.length > 2) applyVisual(amr.queue.shift());
}

function startJob(job) {
  const s = slotById.get(job.slot);
  amr.job = job;
  amr.dest = job.home ? [job.home.x, job.home.z] : s.scan;
  amr.path = L.planPath(grid, [amr.x, amr.z], amr.dest);
  amr.seg = 1;
  const len = L.pathLength(amr.path);
  amr.speed = job.home ? 1.1 : Math.max(1.7, len / 3.8);
  amr.phase = 'drive';
  amr.applied = false;
  if (!job.home) { amr.atDock = false; amr.homed = false; }
  if (!job.home && follow && clock() - lastUserInput > 8) {
    flyTo(new THREE.Vector3(s.x, 0.8, s.z), 1.9, null, 1100);
  }
}

function updateAMR(dt) {
  if (!amr.g) return;
  const now = clock();
  if (amr.phase === 'idle') {
    if (amr.queue.length) startJob(amr.queue.shift());
    else {
      // Two separate clocks: the AMR goes back to its dock 10 s after its
      // last job, and the VIEW goes back to the overview 14 s after it,
      // unless someone has been moving the view themselves.
      if (!amr.atDock && layout.dock && now - amr.idleSince > 10) startJob({ home: layout.dock });
      if (follow && !amr.homed && now - amr.doneAt > 14 && now - lastUserInput > 14) { amr.homed = true; home(1400); }
    }
  }
  if (amr.phase === 'drive') {
    const p = amr.path[amr.seg];
    const dx = p[0] - amr.x, dz = p[1] - amr.z, dist = Math.hypot(dx, dz);
    if (dist < 0.04) {
      amr.seg++;
      if (amr.seg >= amr.path.length) {
        if (amr.job.home) {
          amr.phase = 'park';
        } else {
          amr.phase = 'aim'; amr.t = now;
        }
      }
    } else {
      const want = headingTo(dx, dz), d = angDiff(want, amr.yaw);
      amr.yaw += Math.sign(d) * Math.min(Math.abs(d), 4.2 * dt);
      const v = amr.speed * (Math.abs(d) > 0.6 ? 0.15 : 1 - Math.abs(d) * 0.8);
      const step = Math.min(dist, v * dt);
      amr.x += dx / dist * step; amr.z += dz / dist * step;
    }
  }
  if (amr.phase === 'park') {
    const want = (layout.dock.heading_deg || 0) * Math.PI / 180, d = angDiff(want, amr.yaw);
    amr.yaw += Math.sign(d) * Math.min(Math.abs(d), 3 * dt);
    if (Math.abs(d) < 0.01) { amr.phase = 'idle'; amr.atDock = true; }
  }
  // The camera head turns to whatever it is about to read.
  let headWant = 0;
  if (amr.job && !amr.job.home && (amr.phase === 'aim' || amr.phase === 'scan' || amr.phase === 'drive')) {
    const s = slotById.get(amr.job.slot);
    const near = Math.hypot(s.x - amr.x, s.z - amr.z) < 3.2;
    if (near || amr.phase !== 'drive') headWant = angDiff(headingTo(s.x - amr.x, s.z - amr.z), amr.yaw);
  }
  amr.head.rotation.y += angDiff(headWant, amr.head.rotation.y) * Math.min(1, dt * 7);
  if (amr.phase === 'aim' && now - amr.t > 0.35) {
    amr.phase = 'scan'; amr.t = now;
    const s = slotById.get(amr.job.slot);
    const from = new THREE.Vector3(); amr.head.getWorldPosition(from);
    beam(from, new THREE.Vector3(s.x, s.y + s.sy / 2, s.z));
  }
  if (amr.phase === 'scan') {
    if (!amr.applied && now - amr.t > 0.35) { amr.applied = true; applyVisual(amr.job); }
    if (now - amr.t > 1.0) { amr.phase = 'idle'; amr.job = null; amr.idleSince = now; amr.doneAt = now; }
  }
  amr.g.position.set(amr.x, 0, amr.z);
  amr.g.rotation.y = amr.yaw;
  const busy = amr.phase === 'drive' || amr.phase === 'aim' || amr.phase === 'scan';
  const sc = 1 + (busy ? 0.08 * Math.sin(now * 6) : 0);
  amr.ring.position.set(amr.x, 0.015, amr.z);
  amr.ring.scale.set(sc, sc, sc);
  amr.ring.material.opacity = model.amr.online || busy ? 0.5 : 0.18;
}

/* ================================================================ frame */
function updateWalls(dt) {
  const v = camera.position.clone().sub(controls.target); v.y = 0;
  const flat = v.length() > 1e-3 ? v.normalize() : v;
  const topDown = camera.position.clone().sub(controls.target).normalize().y > 0.93;
  for (const g of wallGroups) {
    const cut = !topDown && g.userData.normal.dot(flat) > 0.18;
    const want = cut ? 0.07 : 1;
    g.scale.y += (want - g.scale.y) * Math.min(1, dt * 7);
    for (const o of g.children) if (o.userData.sign) o.visible = g.scale.y > 0.6;
  }
}

function clampTarget() {
  const t = controls.target, W = layout.floor.w, D = layout.floor.d;
  const cx = Math.min(W, Math.max(0, t.x)), cz = Math.min(D, Math.max(0, t.z));
  if (cx !== t.x || cz !== t.z) {
    camera.position.x += cx - t.x; camera.position.z += cz - t.z;
    t.x = cx; t.z = cz;
  }
}

let frames = 0, slowFrames = 0, lastT = performance.now();
function tick(now) {
  requestAnimationFrame(tick);
  // Capped so a stalled tab does not teleport the AMR, but high enough that a
  // slow laptop at 10 frames a second still sees it move at its real speed.
  const dt = Math.min(0.1, (now - lastT) / 1000);
  const ms = now - lastT;
  lastT = now;
  controls.update();
  clampTarget();
  runTweens();
  updateWalls(dt);
  updateAMR(dt);
  debugTick();
  for (const l of outlines.values()) l.material.opacity = 0.45 + 0.45 * Math.sin(now / 160);
  const sun = scene.userData.sun;
  if (useAO) composer.render(); else renderer.render(scene, camera);
  // Soft shadows are the expensive half of the look. If this machine cannot
  // hold about 30 fps with them, say so once and switch them off.
  frames++;
  if (useAO && frames > 40 && frames < 160 && ms > 40) slowFrames++;
  if (useAO && frames === 160 && slowFrames > 60) {
    setAO(false);
    toast({ kind: 'info', t1: 'Soft shadows switched off', t2: 'This screen was drawing under 25 frames a second with them.' });
  }
  if (sun && frames === 1) sun.shadow.needsUpdate = true;
}

/* ================================================================ UI */
const ICONS = {
  filled: '<svg viewBox="0 0 20 20"><path d="M3 6.5 10 3l7 3.5v7L10 17l-7-3.5z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="m6.8 10 2.2 2.2 4.2-4.4" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  verified: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="m6.8 10.2 2.2 2.2 4.2-4.6" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  rescanned: '<svg viewBox="0 0 20 20"><path d="M15.5 8A6 6 0 1 0 16 11.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M16 4v4.2h-4.2" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  unknown: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 6.2v4.6M10 13.6v.2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  info: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 9v4.6M10 6.4v.2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
};
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const now_s = () => L.serverNow(model, Date.now() / 1000);

function toast({ kind, t1, t2 }) {
  const box = $('toasts');
  const el = document.createElement('div');
  el.className = 'toast';
  el.innerHTML = `<div class="ic ${kind === 'info' ? 'rescanned' : kind}">${ICONS[kind] || ICONS.info}</div><div><div class="t1">${t1}</div><div class="t2">${t2}</div></div>`;
  box.prepend(el);
  while (box.children.length > 3) box.lastChild.remove();
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, 4600);
}

function renderFeed(freshRev = null) {
  const ol = $('feed-list');
  ol.innerHTML = '';
  for (const ev of model.feed) {
    const li = document.createElement('li');
    const title = ev.result === 'unknown' ? 'Unknown code' : esc(ev.name);
    const meta = ev.result === 'unknown'
      ? `<b>${esc(ev.code)}</b> not in the catalogue`
      : `<b>${esc(ev.code)}</b> \u00b7 ${esc(String(ev.label).replace('Rack ', ''))}`;
    li.innerHTML = `<div class="ic ${ev.result}">${ICONS[ev.result] || ICONS.info}</div>
      <div class="f-main"><div class="f-title">${title}</div><div class="f-meta">${meta}</div></div>
      <div class="f-right"><div class="f-word ${ev.result}">${esc(L.RESULT_WORDS[ev.result] || ev.result)}</div>
      <div class="f-time" data-t="${ev.t}">${L.fmtAgo(now_s() - ev.t)}</div></div>`;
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
  $('k-last').textContent = last ? L.fmtAgo(now_s() - last.t) : 'none yet';
  $('k-last-sub').textContent = last ? (last.result === 'unknown' ? last.code : last.name) : 'waiting for the AMR';
  if (lastStats) {
    const kp = document.querySelectorAll('.kpi');
    if (st.filled !== lastStats.filled) bump(kp[0]);
    if (st.verified !== lastStats.verified) bump(kp[1]);
    if (st.reads !== lastStats.reads) bump(kp[2]);
  }
  lastStats = st;
}
function bump(el) { el.classList.remove('bump'); void el.offsetWidth; el.classList.add('bump'); }

function renderChips() {
  const live = $('chip-live'), a = $('chip-amr');
  const connected = es && es.readyState === 1 && Date.now() / 1000 - model.lastMsg < 3 * 5 + 1;
  live.className = 'chip ' + (connected ? 'ok' : 'warn');
  live.querySelector('.txt').textContent = connected ? 'Live' : 'Reconnecting';
  document.querySelector('.live-tag').classList.toggle('on', connected);
  const am = model.amr || {};
  if (am.online) {
    const sim = am.camera === 'fake';
    a.className = 'chip ok';
    a.querySelector('.txt').textContent = sim ? 'AMR (simulated)' : 'AMR scanning';
    a.title = `camera ${am.camera || '?'}, ${am.fps ?? '?'} frames/s in, ${am.scan_hz ?? '?'} decodes/s, ${am.decodes ?? 0} codes read`
      + (am.last_code ? `, last ${am.last_code}` : '');
  } else {
    a.className = 'chip';
    a.querySelector('.txt').textContent = 'AMR offline';
    a.title = 'No heartbeat from the AMR. Start it with ./run_tank.sh --camera local --twin http://<this server>:8090, or twin_scan.py.';
  }
}
function tickUI() {
  for (const el of document.querySelectorAll('.f-time')) el.textContent = L.fmtAgo(now_s() - Number(el.dataset.t));
  renderKPIs();
  renderChips();
  if (selected) fillCard(selected);
}

/* ---------------- selection, card, tooltip, search */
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
  $('c-time').textContent = it && it.state === 'verified' ? L.fmtAgo(now_s() - it.t) : 'not scanned yet';
}
function select(sid, fly) {
  const s = slotById.get(sid);
  if (!s) return;
  selected = sid;
  fillCard(sid);
  $('card').hidden = false;
  pulse(sid, C.info);
  if (fly) { lastUserInput = clock(); flyTo(new THREE.Vector3(s.x, 0.8, s.z), 2.4, null, 900); }
}
$('card-x').addEventListener('click', () => { $('card').hidden = true; selected = null; });

const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), aabb = new THREE.Box3();
function pick(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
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
let down = null, hoverT = 0;
renderer_ready_listeners();
function renderer_ready_listeners() {
  window.addEventListener('pointerdown', e => { if (e.target.tagName === 'CANVAS') down = [e.clientX, e.clientY]; });
  window.addEventListener('pointerup', e => {
    if (!down || e.target.tagName !== 'CANVAS') { down = null; return; }
    const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
    down = null;
    if (moved > 5) return;
    const sid = pick(e);
    if (sid) select(sid, false); else { $('card').hidden = true; selected = null; }
  });
  window.addEventListener('pointermove', e => {
    const tip = $('tip');
    if (e.target.tagName !== 'CANVAS' || down || !renderer) { tip.hidden = true; return; }
    const t = performance.now();
    if (t - hoverT < 50) return;
    hoverT = t;
    const sid = pick(e);
    renderer.domElement.style.cursor = sid ? 'pointer' : '';
    if (!sid) { tip.hidden = true; return; }
    const s = slotById.get(sid), it = model.items[sid];
    tip.innerHTML = `${esc(it ? s.name : 'Empty slot')}<b>${esc(s.code)}</b>`;
    tip.style.left = e.clientX + 'px'; tip.style.top = e.clientY + 'px';
    tip.hidden = false;
  });
}

const input = $('search'), results = $('results');
let hits = [], sel = 0;
function showResults() {
  hits = L.search(slots, input.value).slice(0, 8);
  results.innerHTML = '';
  if (!input.value.trim()) { results.hidden = true; return; }
  if (!hits.length) { results.innerHTML = '<li class="none">No item, code or rack matches</li>'; results.hidden = false; return; }
  hits.forEach((s, i) => {
    const li = document.createElement('li');
    if (i === sel) li.className = 'sel';
    const it = model.items[s.id];
    li.innerHTML = `<div><div>${esc(s.name)}</div><div class="r-code">${esc(s.code)}</div></div><div class="r-loc">${esc(s.label)}<br>${!it ? 'empty' : it.state === 'verified' ? 'verified' : 'in stock'}</div>`;
    li.addEventListener('mousedown', ev => { ev.preventDefault(); choose(i); });
    results.appendChild(li);
  });
  results.hidden = false;
}
function choose(i) { const s = hits[i]; if (!s) return; results.hidden = true; input.blur(); select(s.id, true); }
input.addEventListener('input', () => { sel = 0; showResults(); });
input.addEventListener('keydown', e => {
  if (e.key === 'ArrowDown') { sel = Math.min(hits.length - 1, sel + 1); showResults(); e.preventDefault(); }
  if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); showResults(); e.preventDefault(); }
  if (e.key === 'Enter') choose(sel);
  if (e.key === 'Escape') { input.value = ''; results.hidden = true; input.blur(); }
});
input.addEventListener('blur', () => setTimeout(() => { results.hidden = true; }, 120));

/* ---------------- controls */
function toggle(btn, on) { btn.classList.toggle('on', on); btn.setAttribute('aria-pressed', String(on)); }
function setAO(on) { useAO = on; toggle($('btn-ao'), on); }
$('btn-home').addEventListener('click', () => { lastUserInput = clock(); home(900); });
$('btn-top').addEventListener('click', () => { lastUserInput = clock();
  flyTo(new THREE.Vector3(layout.floor.w / 2, 0, layout.floor.d / 2), 0.95, new THREE.Vector3(0.001, 1, 0.02), 900); });
$('btn-follow').addEventListener('click', () => { follow = !follow; toggle($('btn-follow'), follow); });
$('btn-anim').addEventListener('click', () => { animateAMR = !animateAMR; toggle($('btn-anim'), animateAMR);
  if (!animateAMR) while (amr.queue.length) applyVisual(amr.queue.shift()); });
$('btn-ao').addEventListener('click', () => setAO(!useAO));
$('btn-more').addEventListener('click', e => { const m = $('menu'); m.hidden = !m.hidden; $('btn-more').setAttribute('aria-expanded', String(!m.hidden)); e.stopPropagation(); });
document.addEventListener('click', e => { if (!e.target.closest('.more')) $('menu').hidden = true; });
$('btn-labels').addEventListener('click', () => window.open('/labels?empty=1&limit=24', '_blank'));
$('btn-sim').addEventListener('click', () => post('/api/simulate'));
$('btn-reset').addEventListener('click', () => { if (confirm('Reset the demo? Every scan is cleared and the shelves go back to the opening stock.')) post('/api/reset'); });
window.addEventListener('keydown', e => {
  if (e.target === input) return;
  if (e.key === '/') { input.focus(); e.preventDefault(); }
  if (e.key === 's' || e.key === 'S') post('/api/simulate');
  if (e.key === 'h' || e.key === 'H') home(900);
});

async function post(path) {
  try {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(TOKEN ? { 'X-Twin-Token': TOKEN } : {}) }, body: '{}' });
    if (!r.ok) throw new Error(`${r.status} ${(await r.json().catch(() => ({}))).error || ''}`);
  } catch (e) {
    toast({ kind: 'unknown', t1: 'The server refused that', t2: esc(e.message) });
  }
}

/* ================================================================ network */
let es = null, firstSnapshot = true;
function onSnapshot(snap) {
  L.touch(model, snap, Date.now() / 1000);
  const reset = !firstSnapshot && snap.rev !== model.rev;
  const d = L.applySnapshot(model, snap);
  if (firstSnapshot || reset) {
    // A snapshot is a restatement, not news: no animation, and anything the
    // AMR was on its way to do is dropped because the snapshot already has it.
    amr.queue.length = 0;
    for (const sid of [...outlines.keys()]) clearIncoming(sid);
  }
  for (const sid of d.removed) removeBox(sid);
  for (const sid of d.added) addBox(sid, false);
  for (const sid of [...d.added, ...d.removed, ...d.changed]) setTag(sid);
  if (firstSnapshot) for (const sid of Object.keys(model.items)) { addBox(sid, false); setTag(sid); }
  firstSnapshot = false;
  document.documentElement.dataset.twin = 'live';
  renderFeed(); renderKPIs(); renderChips();
}
function onScan(ev) {
  L.touch(model, ev, Date.now() / 1000);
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
  if (ev.source !== 'sim') { const a = $('chip-amr'); a.classList.remove('blink'); void a.offsetWidth; a.classList.add('blink'); }
}
function connect() {
  document.documentElement.dataset.twin = 'connecting';
  es = new EventSource('/api/events');
  es.addEventListener('snapshot', e => onSnapshot(JSON.parse(e.data)));
  es.addEventListener('scan', e => onScan(JSON.parse(e.data)));
  es.addEventListener('amr', e => { const d = JSON.parse(e.data); L.touch(model, d, Date.now() / 1000); model.amr = d; renderChips(); });
  es.addEventListener('ping', e => { L.touch(model, JSON.parse(e.data), Date.now() / 1000); });
  es.onerror = () => renderChips();
}

/* ================================================================ debug */
/* ?debug=1 draws the page's own state in a corner: start-up stage, rev,
 * frame rate, what the AMR is doing and the last error. A screenshot then
 * says WHY a scan did not show, which a blank panel never can. */
const DEBUG = QS.has('debug');
// For a test harness driving a real browser: read-only handles on the state.
if (DEBUG) window.__twin = { model, amr, boxes, frames: () => frames, fps: () => fps, err: () => lastError,
  zoom: () => camera && camera.zoom };
let lastError = '';
window.addEventListener('error', e => { lastError = String(e.message || e); });
window.addEventListener('unhandledrejection', e => { lastError = 'promise: ' + String(e.reason && e.reason.message || e.reason); });
let fpsN = 0, fpsT = performance.now(), fps = 0;
function debugTick() {
  if (!DEBUG) return;
  fpsN++;
  const t = performance.now();
  if (t - fpsT < 1000) return;
  fps = fpsN * 1000 / (t - fpsT); fpsN = 0; fpsT = t;
  let el = $('dbg');
  if (!el) { el = document.createElement('pre'); el.id = 'dbg';
    el.style.cssText = 'position:fixed;left:240px;bottom:12px;z-index:30;margin:0;padding:8px 10px;background:rgba(23,32,43,.9);color:#cfe;font:11px/1.35 monospace;border-radius:8px;pointer-events:none';
    document.body.appendChild(el); }
  el.textContent = `stage ${document.documentElement.dataset.twin || '-'}  rev ${model.rev}  feed ${model.feed.length}  boxes ${boxes.size}\n`
    + `fps ${fps.toFixed(1)}  ao ${useAO}  amr ${amr.phase} q${amr.queue.length}  es ${es ? es.readyState : '-'}\n`
    + `err ${lastError || 'none'}`;
}

/* ================================================================ boot */
async function boot() {
  try {
    const r = await fetch('/api/layout');
    if (!r.ok) throw new Error(`the server answered ${r.status}`);
    layout = await r.json();
  } catch (e) {
    $('boot').classList.add('bad');
    $('boot-msg').textContent = `Could not load the warehouse: ${e.message}. Is twin_server.py running?`;
    return;
  }
  // How far start-up got, readable from outside (a test, or a headless
  // screenshot) without a debugger: layout, built, connecting, live.
  document.documentElement.dataset.twin = 'layout';
  slots = layout.slots;
  slotById = new Map(slots.map(s => [s.id, s]));
  grid = L.buildGrid(layout);
  $('site').textContent = `${layout.name} · ${layout.site || ''} · ${layout.racks.length} racks, ${slots.length} slots`;
  document.title = `${layout.name} · Warehouse Twin`;

  initRenderer();
  const W = layout.floor.w, D = layout.floor.d;
  const sun = scene.userData.sun;
  // From the camera's side, so the inside faces of the two walls left
  // standing are lit and shadows fall away from the viewer, behind things.
  sun.position.set(W * 0.92, 34, D * 1.05);
  sun.target.position.set(W / 2, 0, D / 2);
  const ext = Math.max(W, D) * 0.75;
  Object.assign(sun.shadow.camera, { left: -ext, right: ext, top: ext, bottom: -ext, near: 1, far: 90 });
  sun.shadow.camera.updateProjectionMatrix();

  buildFloor(); buildWalls(); buildRacks(); buildDecor(); buildAMR();
  sizeAll();
  home(0);
  window.addEventListener('resize', sizeAll);
  setAO(useAO);
  document.documentElement.dataset.twin = 'built';
  connect();
  setInterval(tickUI, 1000);
  requestAnimationFrame(tick);
  if (QS.has('shot')) $('boot').remove(); else setTimeout(() => $('boot').classList.add('gone'), 250);
}
boot();
