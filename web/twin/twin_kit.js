/* twin_kit.js - what every Megatron digital twin page draws and does the same
 * way: the hall (floor, zones, walls, the dock), the camera, the pretend AMR
 * that drives to whatever was just read, the effects, the status chips, the
 * toasts, the controls, the search box, picking, the event stream and the
 * start-up sequence.
 *
 * WHY A KIT. There are two twins now, the warehouse (twin.js) and the weld bay
 * (../weld/weld.js), and they differ only in WHAT stands on the floor and what
 * a read means. Everything above was 800 lines of twin.js. A second copy would
 * drift (CLAUDE.md 12.2: every copy of a constant this project kept, it paid
 * for), so both pages import this one.
 *
 * HOW A PAGE USES IT. A page calls definePalette() with its own colours, then
 * start() with a spec: where its layout and events are, build() for its own
 * scene, and the hooks that say what a read means. The AMR asks the page for a
 * TARGET (a box with x, y, z, sx, sy, sz and a `scan` point on the floor) and
 * calls the page back to APPLY the read when it gets there. A slot and a weld
 * are both such a box, so nothing below knows which it is driving to.
 *
 * Three rules, each from this repo's own history (unchanged from twin.js):
 *   - silence must not look like working: the page shows whether it is
 *     connected AND whether the AMR is sending heartbeats, separately;
 *   - "how long ago" is measured on the SERVER's clock (twin_logic.touch),
 *     never the browser's, because a laptop is not synchronised with the Jetson;
 *   - nothing here can drive the tank: these pages talk only to twin_server.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import * as L from './twin_logic.js';

export { THREE, RoundedBoxGeometry, L };

export const $ = id => document.getElementById(id);
export const QS = new URLSearchParams(location.search);
export const TOKEN = QS.get('token') || '';
// ?lite=1: no shadows and 1x pixels, for a weak GPU or a headless test browser
// rendering in software (measured here at 0.1 frames a second with shadows).
export const LITE = QS.has('lite');
// ?debug=1 draws the page's own state in a corner (see debugTick).
export const DEBUG = QS.has('debug');
export const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* DAY AND NIGHT. The page's panels take their colours from ../theme/theme.css;
 * a WebGL scene cannot read CSS, so its two palettes live here, matched to the
 * same two themes: Clean suite by day, Night shift by night. At night amber
 * means the AMR and teal means the twin, as on every Megatron page, so
 * `accent` (what the twin confirmed) and `amr` (the robot's own lights) are
 * separate keys even though by day both are the one green.
 *
 * These are the keys the KIT draws with. A page adds its own (racks, welds)
 * through definePalette, before it builds anything.
 *
 * Switching mode RECOLOURS the scene in place (repaint) rather than rebuilding
 * it, so everything on the floor, the AMR mid-drive and the camera all stay
 * exactly where they were. Every colour is set through onPaint() so that it
 * is one list to walk. */
const PAL = {
  day: {
    bg: 0xeef1f5, slab: 0xf3f5f8, wall: 0xfbfcfd, rib: 0xebeef2, pilaster: 0xf4f6f8,
    cap: 0xdfe4ea, doorFrame: 0x9aa4af, accent: 0x22b35e, info: 0x2f86d6,
    amrBody: 0xfdfdfe, amrTrack: 0x272d35, amrBlack: 0x15181c, amr: 0x22b35e, amber: 0xf0a238,
    dockPad: 0x3a434e, hatch: 0xffffff, skirt: 0x5f6670, tint: 0xffffff,
    hemiSky: 0xffffff, hemiGround: 0xdfe4ea, hemiI: 2.5, sun: 0xffffff, sunI: 1.9,
    zoneMix: 0, zoneInk: '#ffffff', zoneInkA: 1,
    signInk: '#5b6571', signBg: '#e5e9ee', signLine: '#cdd3da',
    idInk: '#2e3640', idBg: '#ffffff', idLine: '#cfd5dc', dockInk: '#4b5561',
    tick: '#22b35e', tickInk: '#ffffff',
  },
  night: {
    bg: 0x0b131b, slab: 0x132130, wall: 0x1b2a39, rib: 0x172533, pilaster: 0x1e2e3e,
    cap: 0x2c4155, doorFrame: 0x4a6178, accent: 0x3fd0c9, info: 0x7fb3ff,
    amrBody: 0xdce6ef, amrTrack: 0x16222e, amrBlack: 0x0b131b, amr: 0xffb547, amber: 0xffb547,
    dockPad: 0x243546, hatch: 0x9a9a9a, skirt: 0x2c4155, tint: 0x8796a6,
    hemiSky: 0xcfdcea, hemiGround: 0x0b131b, hemiI: 2.1, sun: 0xe6eef8, sunI: 1.5,
    zoneMix: 0.62, zoneInk: '#dce6ef', zoneInkA: 0.55,
    signInk: '#aebdcc', signBg: '#16222e', signLine: '#2c4155',
    idInk: '#dce6ef', idBg: '#16222e', idLine: '#2c4155', dockInk: '#8aa0b3',
    tick: '#3fd0c9', tickInk: '#0b131b',
  },
};
const modeNow = () => (window.Megatron && window.Megatron.mode()) === 'night' ? 'night' : 'day';
export const C = { ...PAL[modeNow()] };

/* A page's own colours, both modes. Call it at the top of the page module,
 * before any mat() that names one of them. */
export function definePalette(day, night) {
  Object.assign(PAL.day, day);
  Object.assign(PAL.night, night);
  Object.assign(C, PAL[modeNow()]);
}

// The page's own font (Figtree by day, Sora by night), read from theme.css so
// the lettering painted into the scene matches the lettering around it.
function sceneFont() {
  const f = getComputedStyle(document.documentElement).getPropertyValue('--sans').trim();
  return f || '"Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif';
}
let FONT = sceneFont();
const painters = [];
export function onPaint(fn) { painters.push(fn); fn(); return fn; }

/* Re-run every painter against the current mode. Before 2026-09-30 nothing
 * ever called this: the moon button changed the panels and left the 3D scene
 * in the other mode. theme.js announces every change as `megatron:mode`. The
 * night font may not be loaded at the moment the mode flips, and lettering
 * measured in a fallback font comes out the wrong width, so it repaints once
 * more when the font has arrived. */
export function repaint() {
  Object.assign(C, PAL[modeNow()]);
  FONT = sceneFont();
  for (const f of painters) f();
  if (scene && scene.userData.sun) scene.userData.sun.shadow.needsUpdate = true;
}
window.addEventListener('megatron:mode', () => {
  repaint();
  if (document.fonts && document.fonts.load) document.fonts.load(`800 100px ${FONT}`).then(repaint, () => {});
});

// A material whose colour comes from the palette: `key` names it in C.
export function mat(key, opts = {}, Kind = THREE.MeshStandardMaterial) {
  const m = new Kind(opts);
  onPaint(() => m.color.setHex(C[key]));
  return m;
}

/* ================================================================ state */
// Live bindings: a page imports these by name and sees them once start() has
// set them.
export const model = L.emptyModel();
export let layout = null, grid = null;
export let renderer, scene, camera, controls, composer, aoPass, fx;
export const view = { useAO: QS.get('ao') !== '0' && !LITE, animateAMR: true, follow: true, lastUserInput: -1e9 };

/* SCALE. The warehouse and the weld bay are 28-30 m halls; the room twin is a
 * real 5.2 m room. The camera fits whatever floor it is given, so the HALL
 * needs no scaling, but everything the kit sizes in metres does: lettering,
 * the dock, the pretend AMR and its speed, the scan beam, the route grid.
 * A layout's optional `ui` block says how; a layout without one draws
 * exactly as it always did (every default below is the old constant).
 *   scale      lettering, dock, beam and outline sizes        (1)
 *   amr_scale  the pretend AMR's size; 1 is a 1 m model        (1)
 *   speed      the pretend AMR's speeds                        (1)
 *   cell, inflate  the route grid (twin_logic.buildGrid)       (0.25, 0.45)
 *   ao_radius  ambient occlusion reach, metres                 (0.55)
 *   sun_h      the sun's height above the floor, metres        (34)
 *   fly_zoom   how far the view zooms in on each read          (page's own) */
export const ui = () => (layout && layout.ui) || {};
const uiScale = () => ui().scale ?? 1;
const wallGroups = [];
const tweens = [];
export const clock = () => performance.now() / 1000;

/* ================================================================ helpers */
export function hash(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967295; }
export const ease = { out: k => 1 - Math.pow(1 - k, 3), inOut: k => k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2,
  back: k => { const c1 = 1.5, c3 = c1 + 1; return 1 + c3 * Math.pow(k - 1, 3) + c1 * Math.pow(k - 1, 2); } };
export function tween(dur, fn, done) { tweens.push({ t0: clock(), dur, fn, done }); }
function runTweens() {
  const now = clock();
  for (let i = tweens.length - 1; i >= 0; i--) {
    const t = tweens[i], k = Math.min(1, (now - t.t0) / t.dur);
    t.fn(k);
    if (k >= 1) { tweens.splice(i, 1); t.done && t.done(); }
  }
}

export function canvasTex(w, h, draw) {
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d');
  draw(g, w, h);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
export function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

/* Lettering painted into the scene. `style` is a FUNCTION of the palette, so
 * a mode change can redraw it: new colours, new font, and a new width, since
 * Sora and Figtree do not set the same word at the same length. */
export function textPlane(text, heightM, style = () => ({})) {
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
  controls.addEventListener('start', () => { view.lastUserInput = clock(); });

  const hemi = new THREE.HemisphereLight();
  scene.add(hemi);
  const sun = new THREE.DirectionalLight();
  onPaint(() => {
    hemi.color.setHex(C.hemiSky); hemi.groundColor.setHex(C.hemiGround); hemi.intensity = C.hemiI;
    sun.color.setHex(C.sun); sun.intensity = C.sunI;
  });
  sun.castShadow = true;
  // 2048 covers a 28 x 18 m hall at about 1.4 cm a texel, and 4096 is four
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
  aoPass.updateGtaoMaterial({ radius: ui().ao_radius ?? 0.55, distanceExponent: 1.0, thickness: 1.6 * Math.max(uiScale(), 0.3), scale: 1.25, samples: 16 });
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

/* Fit the drawn hall into the part of the window the panels do not cover.
 * The frustum is made ASYMMETRIC rather than moving the camera, so orbiting
 * still turns about the middle of the hall. */
// The overview's direction. A layout may tilt it (ui.iso): in a 5 m room a
// 35 degree view lets a desk row along the near wall hide the middle of the
// floor, so the room looks down more steeply. The azimuth is unchanged, so
// the same two walls stand.
const isoDir = () => new THREE.Vector3(...(ui().iso || [1, 1.1, 1.22])).normalize();
function fitFrustum() {
  if (!layout) return;
  const w = window.innerWidth, h = window.innerHeight;
  const feed = document.querySelector('.feed').getBoundingClientRect();
  const wide = feed.left > w * 0.5;
  const free = { x0: 12, x1: wide ? feed.left - 8 : w - 12, y0: wide ? 150 : 200, y1: wide ? h - 64 : feed.top - 60 };
  // Never let the room collapse. On a short screen (a small phone held sideways) the
  // panels can leave no space between y0 and y1, and a negative height turns the
  // frustum inside out, which draws an empty page with no error anywhere. A scene
  // the panels partly cover is better than none.
  free.y0 = Math.max(Math.min(free.y0, free.y1 - 120), 0);
  free.y1 = Math.max(free.y1, free.y0 + 120);
  const W = layout.floor.w, D = layout.floor.d, H = layout.walls.height;
  const tmp = new THREE.PerspectiveCamera();
  tmp.position.copy(new THREE.Vector3(W / 2, 0, D / 2)).addScaledVector(isoDir(), 100);
  tmp.lookAt(W / 2, 0, D / 2); tmp.updateMatrixWorld();
  const inv = tmp.matrixWorldInverse;
  let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity;
  const m = 0.5 * Math.max(uiScale(), 0.3);
  for (const x of [-m, W + m]) for (const z of [-m, D + m]) for (const y of [-0.3 * Math.max(uiScale(), 0.3), H * 0.5]) {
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

export function home(dur = 0) {
  const W = layout.floor.w, D = layout.floor.d;
  const tgt = new THREE.Vector3(W / 2, 0, D / 2);
  flyTo(tgt, 1, isoDir(), dur);
}

export function flyTo(target, zoom, dir = null, dur = 900) {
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
/* Many boxes in one draw call. `list` is [x, y, z, sx, sy, sz] CENTRES. */
export function instanced(list, material, { cast = true, receive = true } = {}) {
  const m = new THREE.InstancedMesh(unitBox, material, Math.max(1, list.length));
  const mt = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3();
  list.forEach((b, i) => m.setMatrixAt(i, mt.compose(p.set(b[0], b[1], b[2]), q, s.set(b[3], b[4], b[5]))));
  m.count = list.length;
  m.castShadow = cast; m.receiveShadow = receive;
  m.instanceMatrix.needsUpdate = true;
  m.computeBoundingSphere();
  return m;
}

/* The zones' legend rows go into #lg-zones; a page that wants more in a row
 * (the weld twin's per-zone progress) passes `zoneRow(zone, swatch)` and gets
 * the row element back to fill. */
function buildFloor(zoneRow) {
  const W = layout.floor.w, D = layout.floor.d, t = layout.walls.thickness;
  // The slab's thickness and overhang are drawn at the hall's scale, so a
  // small room does not stand on a 36 cm plinth.
  const k = Math.max(uiScale(), 0.4), sh0 = 0.36 * k;
  const slab = new THREE.Mesh(new RoundedBoxGeometry(W + 2 * t + 0.7 * k, sh0, D + 2 * t + 0.7 * k, 3, Math.min(0.12, sh0 / 3)),
    mat('slab', { roughness: 0.95 }));
  slab.position.set(W / 2, -sh0 / 2, D / 2);
  slab.receiveShadow = true;
  scene.add(slab);

  // TAPE zones (ui.zone_style "tape") are areas marked out with floor tape
  // on a carpet: a see-through fill inside a yellow and black taped edge,
  // rather than the halls' painted floor. One stripe texture, shared.
  const tape = ui().zone_style === 'tape';
  let tapeMat = null;
  if (tape) {
    const t = canvasTex(64, 64, (g, w, h) => {
      g.fillStyle = '#f2c230'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#20242a';
      for (let k = -h; k < w + h; k += 32) { g.beginPath(); g.moveTo(k, 0); g.lineTo(k + 16, 0); g.lineTo(k + 16 + h, h); g.lineTo(k + h, h); g.fill(); }
    });
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(1 / 0.09, 1 / 0.09);     // ShapeGeometry UVs are metres: a stripe pair every 9 cm
    tapeMat = mat('tint', { map: t, roughness: 0.6 });
  }
  for (const z of layout.zones || []) {
    const inset = tape ? 0.02 : 0.14 * uiScale(), r = tape ? 0.04 : 0.3 * uiScale();
    const x0 = z.x0 + inset, x1 = z.x1 - inset, z0 = z.z0 + inset, z1 = z.z1 - inset;
    const sh = new THREE.Shape();
    sh.moveTo(x0 + r, -z0); sh.lineTo(x1 - r, -z0); sh.quadraticCurveTo(x1, -z0, x1, -z0 - r);
    sh.lineTo(x1, -z1 + r); sh.quadraticCurveTo(x1, -z1, x1 - r, -z1);
    sh.lineTo(x0 + r, -z1); sh.quadraticCurveTo(x0, -z1, x0, -z1 + r);
    sh.lineTo(x0, -z0 - r); sh.quadraticCurveTo(x0, -z0, x0 + r, -z0);
    // The layout's zone colours are chosen for a white floor; at night they
    // are mixed toward the slab so the zones read as zones and not as lamps.
    const zm = new THREE.MeshStandardMaterial({ roughness: 1, transparent: tape, opacity: tape ? 0.42 : 1, depthWrite: !tape });
    const zc = () => new THREE.Color(z.color).lerp(new THREE.Color(C.slab), C.zoneMix);
    const m = new THREE.Mesh(new THREE.ShapeGeometry(sh, 6), zm);
    m.rotation.x = -Math.PI / 2; m.position.y = tape ? 0.005 : 0.004; m.receiveShadow = true;
    scene.add(m);
    if (tape) {
      const bw = 0.045, hole = new THREE.Path();
      hole.moveTo(x0 + bw, -z0 - bw); hole.lineTo(x1 - bw, -z0 - bw); hole.lineTo(x1 - bw, -z1 + bw); hole.lineTo(x0 + bw, -z1 + bw); hole.lineTo(x0 + bw, -z0 - bw);
      const edge = new THREE.Shape(sh.getPoints(6));
      edge.holes.push(hole);
      const tm = new THREE.Mesh(new THREE.ShapeGeometry(edge, 6), tapeMat);
      tm.rotation.x = -Math.PI / 2; tm.position.y = 0.007; tm.receiveShadow = true;
      scene.add(tm);
    }
    const lbl = textPlane(z.label || z.id, ui().zone_label_h ?? 1.35 * uiScale(), () => ({ color: C.zoneInk, alpha: C.zoneInkA }));
    const at = z.label_at || [(z.x0 + z.x1) / 2, z.z1 - 1];
    lbl.rotation.x = -Math.PI / 2; lbl.position.set(at[0], tape ? 0.009 : 0.012, at[1]);
    lbl.receiveShadow = true;
    scene.add(lbl);
    const row = document.createElement('div');
    row.className = 'lg-row';
    const sw = document.createElement('i');
    sw.className = 'sw';
    if (zoneRow) zoneRow(z, sw, row);
    else { row.append(sw, document.createTextNode(z.label || z.id)); }
    $('lg-zones').appendChild(row);
    // the legend shows the colour actually drawn, in either mode
    onPaint(() => { const c = zc(); zm.color.copy(c); sw.style.background = `#${c.getHexString()}`; });
  }

  // A hatched safety strip inside every door: the loading bay. An office
  // door (`hatch: false`) has none.
  for (const d of layout.doors || []) {
    if (d.hatch === false) continue;
    const hatch = canvasTex(256, 512, (g, w, h) => {
      g.fillStyle = '#f3c843'; g.fillRect(0, 0, w, h);
      g.strokeStyle = '#2f343b'; g.lineWidth = 26;
      for (let k = -h; k < w + h; k += 72) { g.beginPath(); g.moveTo(k, 0); g.lineTo(k + h, h); g.stroke(); }
    });
    const depth = 1.4, len = d.to - d.from;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat('hatch', { map: hatch, roughness: 1 }));
    m.rotation.x = -Math.PI / 2; m.receiveShadow = true;
    const mid = (d.from + d.to) / 2, Dd = layout.floor.d;
    if (d.wall === 'west') { m.position.set(depth / 2, 0.01, mid); m.scale.set(depth, len, 1); }
    if (d.wall === 'east') { m.position.set(W - depth / 2, 0.01, mid); m.scale.set(depth, len, 1); }
    // A plane lies in x-y before its -90 deg turn about x, so its y extent
    // becomes the z extent on the floor: north and south doors run along x.
    if (d.wall === 'north') { m.position.set(mid, 0.01, depth / 2); m.scale.set(len, depth, 1); }
    if (d.wall === 'south') { m.position.set(mid, 0.01, Dd - depth / 2); m.scale.set(len, depth, 1); }
    scene.add(m);
  }
}

/* Wall groups by name, so a page can hang things on a wall (a TV, a board)
 * that fold away with it when the wall is cut for the view. */
const wallByName = new Map();
export function mountOnWall(name, obj) {
  const g = wallByName.get(name);
  if (!g) return null;
  obj.userData.sign = true;            // hidden while the wall is folded down
  g.add(obj);
  return obj;
}

function buildWalls() {
  const W = layout.floor.w, D = layout.floor.d, H = layout.walls.height, t = layout.walls.thickness;
  // An OFFICE wall is plain painted board: no cladding ribs, no pilasters,
  // and a skirting strip along the floor instead. A hall wall is unchanged.
  const office = layout.walls.style === 'office';
  const frameW = office ? 0.06 : 0.12;
  const wallMat = mat('wall', { roughness: 0.92 });
  const ribMat = mat('rib', { roughness: 0.9 });
  const pilMat = mat('pilaster', { roughness: 0.9 });
  const capMat = mat('cap', { roughness: 0.8 });
  const frameMat = mat('doorFrame', { roughness: 0.7 });
  const skirtMat = mat('skirt', { roughness: 0.8 });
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
    const solid = [], ribs = [], pils = [], frames = [], skirt = [];
    let u = w.a0;
    const piece = (u0, u1, y0, y1) => {
      if (u1 - u0 < 1e-3) return;
      const [cx, cz] = w.at((u0 + u1) / 2, t / 2);
      const [sx, sz] = w.sz(u1 - u0, t);
      solid.push([cx, (y0 + y1) / 2, cz, sx, y1 - y0, sz]);
    };
    const runs = [];                   // wall spans with no door, for the skirting
    for (const d of doors) {
      const DOOR_H = d.height || 3.3;
      piece(u, d.from, 0, H);
      runs.push([u, d.from]);
      piece(d.from, d.to, DOOR_H, H);
      for (const [p, len] of [[d.from, frameW], [d.to, frameW]]) {
        const [cx, cz] = w.at(p, -0.03); const [sx, sz] = w.sz(len, 0.08);
        frames.push([cx, DOOR_H / 2, cz, sx, DOOR_H, sz]);
      }
      const [cx, cz] = w.at((d.from + d.to) / 2, -0.03); const [sx, sz] = w.sz(d.to - d.from + frameW, 0.08);
      frames.push([cx, DOOR_H + frameW / 2, cz, sx, frameW, sz]);
      u = d.to;
    }
    piece(u, w.a0 + w.len, 0, H);
    runs.push([u, w.a0 + w.len]);
    if (office) for (const [u0, u1] of runs) {
      const a = Math.max(u0, 0), b = Math.min(u1, name === 'north' || name === 'south' ? W : D);
      if (b - a < 1e-3) continue;
      const [cx, cz] = w.at((a + b) / 2, -0.008); const [sx, sz] = w.sz(b - a, 0.016);
      skirt.push([cx, 0.05, cz, sx, 0.1, sz]);
    }
    const inDoor = p => doors.some(d => p > d.from - 0.15 && p < d.to + 0.15);
    for (let p = w.a0 + 0.6; !office && p < w.a0 + w.len - 0.3; p += 1.05) {
      if (inDoor(p)) continue;
      const [cx, cz] = w.at(p, -0.025); const [sx, sz] = w.sz(0.11, 0.05);
      ribs.push([cx, H / 2, cz, sx, H - 0.08, sz]);
    }
    for (let p = w.a0 + 3.5; !office && p < w.a0 + w.len - 1; p += 7) {
      if (inDoor(p)) continue;
      const [cx, cz] = w.at(p, -0.08); const [sx, sz] = w.sz(0.42, 0.16);
      pils.push([cx, H / 2, cz, sx, H, sz]);
    }
    const [ccx, ccz] = w.at(w.a0 + w.len / 2, t / 2); const [csx, csz] = w.sz(w.len + 0.02, t + 0.04);
    g.add(instanced(solid, wallMat), instanced(ribs, ribMat), instanced(pils, pilMat),
          instanced([[ccx, H + 0.03, ccz, csx, 0.06, csz]], capMat));
    if (frames.length) g.add(instanced(frames, frameMat));
    if (skirt.length) g.add(instanced(skirt, skirtMat, { cast: false }));
    for (const s of (layout.signs || []).filter(s => s.wall === name)) {
      const sign = textPlane(s.text, 1.0 * uiScale(), () => ({ color: C.signInk, bg: C.signBg, border: C.signLine, fontPx: 150, radius: 0.12 }));
      const [cx, cz] = w.at(s.at, -0.07);
      sign.position.set(cx, H - 1.0 * uiScale(), cz);
      sign.rotation.y = { north: 0, south: Math.PI, west: Math.PI / 2, east: -Math.PI / 2 }[name];
      sign.userData.sign = true;
      g.add(sign);
    }
    scene.add(g);
    wallGroups.push(g);
    wallByName.set(name, g);
  }
}

function buildDock() {
  if (!layout.dock) return;
  const k = layout.dock, a = ui().amr_scale ?? 1;
  // The pad, its stripe and its label turn with the dock's heading, so a dock
  // against any wall reads the right way round. At heading 90 (the halls'
  // docks) this is exactly the old drawing.
  const g = new THREE.Group();
  const pad = new THREE.Mesh(new RoundedBoxGeometry(1.5 * a, 0.05 * a, 1.5 * a, 2, 0.02 * a), mat('dockPad', { roughness: 0.7 }));
  pad.position.y = 0.025 * a; pad.receiveShadow = true;
  const stripe = new THREE.Mesh(new THREE.PlaneGeometry(1.1 * a, 0.08 * a), mat('amr', {}, THREE.MeshBasicMaterial));
  stripe.rotation.x = -Math.PI / 2; stripe.position.set(0, 0.052 * a + 0.001, 0.62 * a);
  const lbl = textPlane('AMR DOCK', 0.34 * a, () => ({ color: C.dockInk }));
  lbl.rotation.x = -Math.PI / 2; lbl.position.set(0, 0.013, 1.05 * a);
  g.add(pad, stripe, lbl);
  g.position.set(k.x, 0, k.z);
  g.rotation.y = ((k.heading_deg ?? 90) - 90) * Math.PI / 180;
  scene.add(g);
}

/* ================================================================ effects */
/* A TARGET is anything the AMR can be sent to read: {id, x, y, z, sx, sy, sz,
 * scan: [x, z]}, with y the BOTTOM of the box. A warehouse slot and a weld
 * are both one. */
const outlines = new Map();       // target id -> LineSegments, "the AMR is on its way"
const pad = () => 0.12 * Math.min(1, 0.4 + uiScale());
function outlineGeo(s) {
  return new THREE.EdgesGeometry(new THREE.BoxGeometry(s.sx + pad(), s.sy + pad() * 0.8, s.sz + pad()));
}
export function showIncoming(s) {
  if (!s || outlines.has(s.id)) return;
  const l = new THREE.LineSegments(outlineGeo(s), new THREE.LineBasicMaterial({ color: C.amber, transparent: true, opacity: 0.9 }));
  l.position.set(s.x, s.y + s.sy / 2, s.z);
  fx.add(l);
  outlines.set(s.id, l);
}
export function clearIncoming(id) {
  const l = outlines.get(id);
  if (l) { fx.remove(l); l.geometry.dispose(); outlines.delete(id); }
}
export function pulse(s, color = C.accent) {
  if (!s) return;
  const g = new THREE.Group();
  const glow = new THREE.Mesh(new THREE.BoxGeometry(s.sx + pad() * 0.8, s.sy + pad() * 0.66, s.sz + pad() * 0.8),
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
export function beam(from, to) {
  const dir = new THREE.Vector3().subVectors(from, to);
  const len = dir.length();
  const geo = new THREE.CylinderGeometry(0.02, 0.5, 1, 32, 1, true);
  const bm = new THREE.MeshBasicMaterial({ color: C.amr, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide });
  const m = new THREE.Mesh(geo, bm);
  m.position.copy(from).add(to).multiplyScalar(0.5);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  m.scale.set(uiScale(), len, uiScale());
  fx.add(m);
  tween(1.0, k => { bm.opacity = 0.28 * Math.sin(Math.PI * k); }, () => { fx.remove(m); geo.dispose(); bm.dispose(); });
}

/* ================================================================ the AMR */
/* The pretend AMR. A STAND-IN: the warehouse and the weld bay are fictional,
 * so there is no real pose to put it at. It drives to the target of each read
 * so the viewer can see where it happened. `hooks.target(job)` names the
 * target of a read and `hooks.apply(job)` puts the read into the scene when
 * the AMR gets there. The room twin is the exception: see "the live AMR". */
export const amr = { g: null, head: null, ring: null, x: 0, z: 0, yaw: 0, path: null, seg: 1, speed: 1.6,
  job: null, queue: [], phase: 'idle', t: 0, idleSince: 0, doneAt: 0, applied: false,
  atDock: true, homed: true };
const hooks = { target: () => null, apply: () => {}, zoom: 1.9 };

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
  const a = ui().amr_scale ?? 1;
  g.scale.setScalar(a);
  ring.userData.base = a;
  amr.g = g; amr.head = head; amr.ring = ring;
  const k = layout.dock || { x: layout.floor.w / 2, z: layout.floor.d / 2, heading_deg: 0 };
  amr.x = k.x; amr.z = k.z; amr.yaw = (k.heading_deg || 0) * Math.PI / 180;
  amr.idleSince = clock();
}

function headingTo(dx, dz) { return Math.atan2(-dz, dx); }
function angDiff(a, b) { let d = a - b; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return d; }

/* ================================================================ the live AMR */
/* The REAL AMR. Only the room twin's stream carries `pose` events: the room is
 * a drawn copy of a real lab and the AMR really is in it, at room coordinates
 * twin_server.room_pose has already worked out. From the first pose this page
 * sees, the AMR on screen is the robot's and the stand-in is off for good:
 * reads land at once, where the robot is, and nothing moves it but the robot.
 *
 * A pose older than LIVE_STALE_S, or one the robot itself distrusts (`ok`
 * false: its estimator went quiet or diverged, or the server lost the robot),
 * leaves the AMR where it was last seen and the chip says so. It never goes
 * back to pretending: an AMR that drove off on its own after the real one
 * stopped reporting would be the silence that looks like working (CLAUDE.md
 * 26.1). Reload the page to get the stand-in back. */
const LIVE_STALE_S = 3;          // poses arrive at 10 Hz; three seconds is a lost robot
const LIVE_TAU_S = 0.12;         // drawn AMR closes on the newest pose over ~one state period
const LIVE_JUMP_M = 1.0;         // further than this in one pose is a re-anchor: jump, don't slide
const live = { on: false, x: 0, z: 0, yaw: 0, ok: false, why: '', mode: '', v: 0, rx: -1e9, n: 0,
  goal: null, route: [], note: '', canDrive: false };
function onPose(p) {
  const x = Number(p.x), z = Number(p.z), yaw = Number(p.yaw);
  if (!Number.isFinite(x) || !Number.isFinite(z) || !Number.isFinite(yaw)) return;
  const first = !live.on;
  const hadGoal = live.goal;
  Object.assign(live, { on: true, x, z, yaw, ok: !!p.ok, why: String(p.why || ''),
    mode: String(p.mode || ''), v: Number(p.v) || 0, rx: clock(), n: live.n + 1,
    goal: validGoal(p.goal), route: Array.isArray(p.route) ? p.route : [],
    note: String(p.note || ''), canDrive: !!p.can_drive });
  // The robot clears its goal and says "arrived" when it gets there (its own
  // arrival radius); any other way a goal goes away is a stop.
  if (hadGoal && !live.goal && p.ok) {
    if (live.note === 'arrived') toast({ kind: 'verified', t1: 'Arrived', t2: 'The AMR reached the spot.' });
  }
  if (goals) renderGoalUI();
  if (first) {
    // Whatever the stand-in was on its way to do is put into the scene now,
    // and the AMR appears where the robot is rather than sliding there.
    if (amr.job && !amr.job.home && !amr.applied) hooks.apply(amr.job);
    flushQueue(); dropQueue();
    amr.job = null; amr.phase = 'live';
    amr.x = x; amr.z = z; amr.yaw = yaw;
  }
}
/* What the chip and a test read: is the AMR on screen the robot, and is it
 * current. */
export function liveAMR() {
  const age = clock() - live.rx;
  return { on: live.on, fresh: live.on && live.ok && age < LIVE_STALE_S, age, ok: live.ok,
    why: live.why, mode: live.mode, v: live.v, x: live.x, z: live.z, yaw: live.yaw, n: live.n };
}
function updateLiveAMR(dt) {
  const k = 1 - Math.exp(-dt / LIVE_TAU_S);
  if (Math.hypot(live.x - amr.x, live.z - amr.z) > LIVE_JUMP_M) {
    amr.x = live.x; amr.z = live.z; amr.yaw = live.yaw;
  } else {
    amr.x += (live.x - amr.x) * k; amr.z += (live.z - amr.z) * k;
    amr.yaw += angDiff(live.yaw, amr.yaw) * k;
  }
  amr.phase = 'live';
  amr.head.rotation.y += angDiff(0, amr.head.rotation.y) * Math.min(1, dt * 7);
  amr.g.position.set(amr.x, 0, amr.z);
  amr.g.rotation.y = amr.yaw;
  const fresh = liveAMR().fresh, moving = fresh && Math.abs(live.v) > 0.02;
  const rs = (1 + (moving ? 0.08 * Math.sin(clock() * 6) : 0)) * (amr.ring.userData.base || 1);
  amr.ring.position.set(amr.x, 0.015, amr.z);
  amr.ring.scale.set(rs, rs, rs);
  amr.ring.material.opacity = fresh ? 0.55 : 0.12;
}
/* A read while the real AMR is on screen: it happened where the robot is, so
 * it lands now, with the scan beam drawn from the robot when the target is
 * within reach of it. */
function readNow(ev) {
  const s = hooks.target(ev);
  if (s && amr.head && Math.hypot(s.x - amr.x, s.z - amr.z) < 3.2 * uiScale()) {
    const from = new THREE.Vector3(); amr.head.getWorldPosition(from);
    beam(from, new THREE.Vector3(s.x, s.y + s.sy / 2, s.z));
  }
  hooks.apply(ev);
}

/* ================================================================ goals */
/* Send the REAL AMR to a spot: the room twin only (spec.goals). The AMR map's
 * flow, on purpose, so the two screens behave alike: tap the floor, a bar says
 * how far that is, Go sends it, and the ROBOT answers, with the route length
 * or with why it will not go; its planner, on its own map, is the judge, not
 * this drawing. While it drives the bar says how far is left and offers Stop.
 * The goal pin and route drawn come from the robot's own state, so a goal set
 * on the AMR map shows here too. Only `goto` and `cancel` can be sent, and the
 * twin server refuses both when the AMR's position is not live
 * (twin_server.do_room_goal). */
let goals = null;                 // spec.goals: { goal, stop } POST paths
const goalUI = { pending: null, sending: false, refused: '', sentAt: -1e9, hintAt: -1e9, routeKey: '' };
const marks = { pending: null, goal: null, route: null };
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
function validGoal(g) {
  if (!g || !Number.isFinite(Number(g.x)) || !Number.isFinite(Number(g.z))) return null;
  return { x: Number(g.x), z: Number(g.z), geodesic_m: Number.isFinite(Number(g.geodesic_m)) && g.geodesic_m !== null ? Number(g.geodesic_m) : null };
}
async function postJSON(path, body) {
  try {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(TOKEN ? { 'X-Twin-Token': TOKEN } : {}) },
      body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    return { ...j, ok: r.ok && j.ok !== false };
  } catch (e) {
    return { ok: false, reason: 'the twin server is not answering' };
  }
}
/* A pin: a ring on the floor, a pole and a flag, sized to the AMR. */
function pin(key, opacity) {
  const a = ui().amr_scale ?? 1, g = new THREE.Group();
  const m = mat(key, { transparent: true, opacity, depthWrite: false }, THREE.MeshBasicMaterial);
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.55 * a, 0.68 * a, 48), m);
  ring.rotation.x = -Math.PI / 2; ring.position.y = 0.012;
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.025 * a, 0.025 * a, 1.5 * a, 8), m);
  pole.position.y = 0.75 * a;
  const flag = new THREE.Mesh(new THREE.BoxGeometry(0.42 * a, 0.26 * a, 0.02 * a), m);
  flag.position.set(0.21 * a, 1.36 * a, 0);
  g.add(ring, pole, flag);
  g.visible = false;
  fx.add(g);
  return g;
}
/* The route as a flat ribbon on the floor: a WebGL line is one pixel wide
 * whatever it is asked for, which is invisible at the overview's zoom. */
function ribbon(points, width) {
  const pos = [], idx = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i], q = points[Math.min(i + 1, points.length - 1)], o = points[Math.max(i - 1, 0)];
    let dx = q[0] - o[0], dz = q[1] - o[1];
    const n = Math.hypot(dx, dz) || 1; dx /= n; dz /= n;
    pos.push(p[0] - dz * width / 2, 0.014, p[1] + dx * width / 2, p[0] + dz * width / 2, 0.014, p[1] - dx * width / 2);
    if (i) { const k = 2 * i; idx.push(k - 2, k - 1, k, k - 1, k + 1, k); }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  return geo;
}
function buildGoalMarks() {
  marks.pending = pin('amber', 0.85);
  marks.goal = pin('accent', 0.95);
  marks.route = new THREE.Mesh(new THREE.BufferGeometry(),
    mat('accent', { transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide }, THREE.MeshBasicMaterial));
  marks.route.visible = false;
  fx.add(marks.route);
}
function updateGoalMarks() {
  if (!marks.goal) return;
  const p = goalUI.pending, g = live.on ? live.goal : null, fresh = liveAMR().fresh;
  marks.pending.visible = !!p;
  if (p) marks.pending.position.set(p.x, 0, p.z);
  marks.goal.visible = !!g;
  if (g) marks.goal.position.set(g.x, 0, g.z);
  for (const o of marks.goal.children) o.material.opacity = fresh ? 0.95 : 0.35;
  const route = g && live.route.length > 1 ? live.route : [];
  const key = route.length ? JSON.stringify(route) : '';
  if (key !== goalUI.routeKey) {
    goalUI.routeKey = key;
    marks.route.geometry.dispose();
    marks.route.geometry = route.length ? ribbon(route, 0.18 * (ui().amr_scale ?? 1)) : new THREE.BufferGeometry();
  }
  marks.route.visible = route.length > 1;
  marks.route.material.opacity = fresh ? 0.55 : 0.2;
}
/* What the drawing has at a spot, said in the bar so nobody is surprised when
 * the robot nudges or refuses a goal there. The drawing is an estimate from
 * photos; the robot's map decides. */
function drawnAt(x, z) {
  for (const z0 of layout.zones || []) {
    if (x >= z0.x0 && x <= z0.x1 && z >= z0.z0 && z <= z0.z1) return (z0.label || 'a zone').toLowerCase();
  }
  for (const f of layout.furniture || []) {
    const b = f.box;
    if (b && x >= b[0] && x <= b[2] && z >= b[1] && z <= b[3]) return { desk: 'a desk', table: 'a table', robot: 'the robot arm\'s table',
      cabinet: 'a cabinet', conveyor: 'the conveyor', chair: 'a chair' }[f.type] || 'furniture';
  }
  return '';
}
function goalHint(t1, t2) {
  if (clock() - goalUI.hintAt < 8) return;
  goalUI.hintAt = clock();
  toast({ kind: 'info', t1, t2 });
}
function floorTap(ray) {
  const p = new THREE.Vector3();
  if (!ray.ray.intersectPlane(floorPlane, p)) return;
  if (p.x < 0 || p.z < 0 || p.x > layout.floor.w || p.z > layout.floor.d) return;
  const lv = liveAMR();
  if (!lv.on) { goalHint('The AMR is not connected', 'Tapping the floor sends the AMR there once it is running in this room.'); return; }
  if (!lv.fresh) { goalHint('The AMR\'s position is lost', 'It cannot be sent anywhere until it is live again.'); return; }
  if (!live.canDrive) { goalHint('This screen only watches', 'The twin server was started with --view-only.'); return; }
  goalUI.pending = { x: p.x, z: p.z, on: drawnAt(p.x, p.z) };
  goalUI.refused = '';
  renderGoalUI();
}
async function sendGoal() {
  const p = goalUI.pending;
  if (!p || goalUI.sending) return;
  goalUI.sending = true; goalUI.refused = ''; renderGoalUI();
  const r = await postJSON(goals.goal, { x: Math.round(p.x * 1000) / 1000, z: Math.round(p.z * 1000) / 1000 });
  goalUI.sending = false;
  if (r.ok) {
    if (goalUI.pending === p) goalUI.pending = null;
    goalUI.sentAt = clock();
    if (r.queued) toast({ kind: 'info', t1: 'Sent to the AMR', t2: 'This AMR console does not say whether it took the spot; its route appears here if it did.' });
    else toast({ kind: 'verified', t1: Number.isFinite(r.geodesic_m) ? `Driving ${r.geodesic_m.toFixed(1)} m` : 'Driving',
      t2: r.nudged ? 'The goal was moved clear of a wall.' : 'The AMR is on its way.' });
  } else {
    // CONTROL_API.md: goto MUST be able to say no, and the operator must be
    // told why. The reason is the robot's, or the twin server's.
    goalUI.refused = r.reason || r.error || 'refused';
  }
  renderGoalUI();
}
async function sendStop() {
  goalUI.pending = null;
  const r = await postJSON(goals.stop, {});
  if (r.ok) toast({ kind: 'info', t1: 'Stopped', t2: 'The AMR is no longer driving to the spot.' });
  else toast({ kind: 'unknown', t1: 'The AMR did not stop', t2: esc(r.reason || r.error || 'no answer') });
  renderGoalUI();
}
function goalBar() {
  let bar = $('goalbar');
  if (bar) return bar;
  bar = document.createElement('div');
  bar.id = 'goalbar'; bar.className = 'goalbar'; bar.hidden = true;
  bar.setAttribute('role', 'status');
  bar.innerHTML = '<div class="gb-text"><div class="gb-title"></div><div class="gb-sub"></div></div>'
    + '<button type="button" class="gb-cancel">Cancel</button><button type="button" class="gb-go">Go</button>'
    + '<button type="button" class="gb-stop">Stop</button>';
  document.body.appendChild(bar);
  bar.querySelector('.gb-cancel').addEventListener('click', () => { goalUI.pending = null; goalUI.refused = ''; renderGoalUI(); });
  bar.querySelector('.gb-go').addEventListener('click', sendGoal);
  bar.querySelector('.gb-stop').addEventListener('click', sendStop);
  return bar;
}
function renderGoalUI() {
  if (!goals) return;
  const bar = goalBar(), p = goalUI.pending, g = live.on ? live.goal : null;
  const set = (title, sub, show, bad = false) => {
    bar.querySelector('.gb-title').textContent = title;
    bar.querySelector('.gb-sub').textContent = sub;
    for (const k of ['cancel', 'go', 'stop']) bar.querySelector('.gb-' + k).hidden = !show.includes(k);
    bar.classList.toggle('bad', bad);
    bar.hidden = false;
  };
  if (p) {
    const away = live.on ? Math.hypot(p.x - live.x, p.z - live.z) : NaN;
    if (goalUI.refused) set('Can\'t go there', goalUI.refused, ['cancel', 'go'], true);
    else set(goalUI.sending ? 'Asking the AMR...' : 'Drive to this spot',
      (Number.isFinite(away) ? `${away.toFixed(2)} m away in a straight line` : '')
      + (p.on ? ` · on ${p.on} in the drawing; the AMR's own map decides` : ''), ['cancel', 'go']);
    bar.querySelector('.gb-go').disabled = goalUI.sending;
  } else if (g && live.mode.toUpperCase() === 'AUTO') {
    set('Driving to the spot', g.geodesic_m !== null ? `${g.geodesic_m.toFixed(1)} m to go by its route` : 'planning the route', ['stop']);
  } else if (clock() - goalUI.sentAt < 2) {
    set('Driving to the spot', 'starting', ['stop']);
  } else {
    bar.hidden = true;
  }
  document.body.classList.toggle('has-goalbar', !bar.hidden);
}

/* Hand a read to the AMR. With "Animate AMR" off it is applied at once. */
export function enqueue(ev) {
  if (live.on) { readNow(ev); return; }
  if (!view.animateAMR) { hooks.apply(ev); return; }
  showIncoming(hooks.target(ev));
  amr.queue.push(ev);
  // A burst of reads (a pallet of labels waved past the camera) must not
  // turn into a minute of the AMR touring the hall. Keep the newest two for
  // it to drive to and put the rest into the scene now.
  while (amr.queue.length > 2) hooks.apply(amr.queue.shift());
}
/* Drop everything the AMR was on its way to do: a snapshot already has it. */
export function dropQueue() {
  amr.queue.length = 0;
  for (const id of [...outlines.keys()]) clearIncoming(id);
}
export function flushQueue() { while (amr.queue.length) hooks.apply(amr.queue.shift()); }

function startJob(job) {
  const s = job.home ? null : hooks.target(job);
  if (!job.home && !s) { amr.phase = 'idle'; return; }
  amr.job = job;
  amr.dest = job.home ? [job.home.x, job.home.z] : s.scan;
  amr.path = L.planPath(grid, [amr.x, amr.z], amr.dest);
  amr.seg = 1;
  const len = L.pathLength(amr.path);
  amr.speed = (job.home ? 1.1 : Math.max(1.7, len / 3.8)) * (ui().speed ?? 1);
  amr.phase = 'drive';
  amr.applied = false;
  if (!job.home) { amr.atDock = false; amr.homed = false; }
  if (!job.home && view.follow && clock() - view.lastUserInput > 8) {
    flyTo(new THREE.Vector3(s.x, 0.8, s.z), hooks.zoom, null, 1100);
  }
}

function updateAMR(dt) {
  if (!amr.g) return;
  if (live.on) { updateLiveAMR(dt); return; }
  const now = clock();
  if (amr.phase === 'idle') {
    if (amr.queue.length) startJob(amr.queue.shift());
    else {
      // Two separate clocks: the AMR goes back to its dock 10 s after its
      // last job, and the VIEW goes back to the overview 14 s after it,
      // unless someone has been moving the view themselves.
      if (!amr.atDock && layout.dock && now - amr.idleSince > 10) startJob({ home: layout.dock });
      if (view.follow && !amr.homed && now - amr.doneAt > 14 && now - view.lastUserInput > 14) { amr.homed = true; home(1400); }
    }
  }
  if (amr.phase === 'drive') {
    const p = amr.path[amr.seg];
    const dx = p[0] - amr.x, dz = p[1] - amr.z, dist = Math.hypot(dx, dz);
    if (dist < 0.04 * (ui().amr_scale ?? 1)) {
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
    const s = hooks.target(amr.job);
    const near = Math.hypot(s.x - amr.x, s.z - amr.z) < 3.2 * uiScale();
    if (near || amr.phase !== 'drive') headWant = angDiff(headingTo(s.x - amr.x, s.z - amr.z), amr.yaw);
  }
  amr.head.rotation.y += angDiff(headWant, amr.head.rotation.y) * Math.min(1, dt * 7);
  if (amr.phase === 'aim' && now - amr.t > 0.35) {
    amr.phase = 'scan'; amr.t = now;
    const s = hooks.target(amr.job);
    const from = new THREE.Vector3(); amr.head.getWorldPosition(from);
    beam(from, new THREE.Vector3(s.x, s.y + s.sy / 2, s.z));
  }
  if (amr.phase === 'scan') {
    if (!amr.applied && now - amr.t > 0.35) { amr.applied = true; hooks.apply(amr.job); }
    if (now - amr.t > 1.0) { amr.phase = 'idle'; amr.job = null; amr.idleSince = now; amr.doneAt = now; }
  }
  amr.g.position.set(amr.x, 0, amr.z);
  amr.g.rotation.y = amr.yaw;
  const busy = amr.phase === 'drive' || amr.phase === 'aim' || amr.phase === 'scan';
  const sc = 1 + (busy ? 0.08 * Math.sin(now * 6) : 0);
  amr.ring.position.set(amr.x, 0.015, amr.z);
  const rs = sc * (amr.ring.userData.base || 1);
  amr.ring.scale.set(rs, rs, rs);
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
let pageFrame = null;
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
  if (goals) updateGoalMarks();
  if (pageFrame) pageFrame(dt, now);
  debugTick();
  for (const l of outlines.values()) l.material.opacity = 0.45 + 0.45 * Math.sin(now / 160);
  const sun = scene.userData.sun;
  if (view.useAO) composer.render(); else renderer.render(scene, camera);
  // Soft shadows are the expensive half of the look. If this machine cannot
  // hold about 30 fps with them, say so once and switch them off.
  frames++;
  if (view.useAO && frames > 40 && frames < 160 && ms > 40) slowFrames++;
  if (view.useAO && frames === 160 && slowFrames > 60) {
    setAO(false);
    toast({ kind: 'info', t1: 'Soft shadows switched off', t2: 'This screen was drawing under 25 frames a second with them.' });
  }
  if (sun && frames === 1) sun.shadow.needsUpdate = true;
}

/* ================================================================ UI */
export const ICONS = {
  filled: '<svg viewBox="0 0 20 20"><path d="M3 6.5 10 3l7 3.5v7L10 17l-7-3.5z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="m6.8 10 2.2 2.2 4.2-4.4" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  verified: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="m6.8 10.2 2.2 2.2 4.2-4.6" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  rescanned: '<svg viewBox="0 0 20 20"><path d="M15.5 8A6 6 0 1 0 16 11.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M16 4v4.2h-4.2" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  unknown: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 6.2v4.6M10 13.6v.2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  info: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 9v4.6M10 6.4v.2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
};
export const nowS = () => L.serverNow(model, Date.now() / 1000);

/* `kind` is both the icon and the CSS class of the icon's chip; `icon`
 * overrides the icon when the two differ (a weld defect uses the unknown
 * icon on a red chip of its own class). */
export function toast({ kind, t1, t2, icon }) {
  const box = $('toasts');
  const el = document.createElement('div');
  el.className = 'toast';
  el.innerHTML = `<div class="ic ${kind === 'info' ? 'rescanned' : kind}">${ICONS[icon || kind] || ICONS.info}</div><div><div class="t1">${t1}</div><div class="t2">${t2}</div></div>`;
  box.prepend(el);
  while (box.children.length > 3) box.lastChild.remove();
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, 4600);
}

export function bump(el) { if (!el) return; el.classList.remove('bump'); void el.offsetWidth; el.classList.add('bump'); }
export function blinkAMR() { const a = $('chip-amr'); a.classList.remove('blink'); void a.offsetWidth; a.classList.add('blink'); }

let es = null;
function renderChips() {
  const live = $('chip-live'), a = $('chip-amr');
  const connected = es && es.readyState === 1 && Date.now() / 1000 - model.lastMsg < 3 * 5 + 1;
  live.className = 'chip ' + (connected ? 'ok' : 'warn');
  live.querySelector('.txt').textContent = connected ? 'Live' : 'Reconnecting';
  document.querySelector('.live-tag').classList.toggle('on', connected);
  const am = model.amr || {};
  const lv = liveAMR();
  if (lv.on) {
    const how = { auto: 'driving itself', explore: 'exploring', manual: 'driven by hand', idle: 'idle', estop: 'stopped (e-stop)' }[lv.mode.toLowerCase()] || lv.mode.toLowerCase() || '';
    a.className = 'chip ' + (lv.fresh ? 'ok' : 'warn');
    a.querySelector('.txt').textContent = lv.fresh ? 'AMR live' : 'AMR position lost';
    a.title = lv.fresh
      ? `Where the AMR really is, from its LiDAR, about 10 times a second${how ? '; ' + how : ''}.`
        + (am.online ? ` Camera ${am.camera || '?'}, ${am.decodes ?? 0} codes read.` : '')
      : `Last seen here ${L.fmtAgo(lv.age)}. ${lv.why || 'No position from the AMR.'}`;
    return;
  }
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

export function toggle(btn, on) { btn.classList.toggle('on', on); btn.setAttribute('aria-pressed', String(on)); }
export function setAO(on) { view.useAO = on; toggle($('btn-ao'), on); }

export async function post(path) {
  try {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(TOKEN ? { 'X-Twin-Token': TOKEN } : {}) }, body: '{}' });
    if (!r.ok) throw new Error(`${r.status} ${(await r.json().catch(() => ({}))).error || ''}`);
  } catch (e) {
    toast({ kind: 'unknown', t1: 'The server refused that', t2: esc(e.message) });
  }
}

/* The bottom bar and its menu, the same buttons on every twin. */
function wireControls(api, labels, resetText) {
  $('btn-home').addEventListener('click', () => { view.lastUserInput = clock(); home(900); });
  $('btn-top').addEventListener('click', () => { view.lastUserInput = clock();
    flyTo(new THREE.Vector3(layout.floor.w / 2, 0, layout.floor.d / 2), 0.95, new THREE.Vector3(0.001, 1, 0.02), 900); });
  $('btn-follow').addEventListener('click', () => { view.follow = !view.follow; toggle($('btn-follow'), view.follow); });
  $('btn-anim').addEventListener('click', () => { view.animateAMR = !view.animateAMR; toggle($('btn-anim'), view.animateAMR);
    if (!view.animateAMR) flushQueue(); });
  $('btn-ao').addEventListener('click', () => setAO(!view.useAO));
  $('btn-more').addEventListener('click', e => { const m = $('menu'); m.hidden = !m.hidden; $('btn-more').setAttribute('aria-expanded', String(!m.hidden)); e.stopPropagation(); });
  document.addEventListener('click', e => { if (!e.target.closest('.more')) $('menu').hidden = true; });
  $('btn-labels').addEventListener('click', () => window.open(labels, '_blank'));
  $('btn-sim').addEventListener('click', () => post(api + '/simulate'));
  $('btn-reset').addEventListener('click', () => { if (confirm(resetText)) post(api + '/reset'); });
  window.addEventListener('keydown', e => {
    if (e.target === $('search') || e.target.closest && e.target.closest('input, textarea, [role="menu"]')) return;
    if (e.key === '/') { $('search').focus(); e.preventDefault(); }
    if (e.key === 's' || e.key === 'S') post(api + '/simulate');
    if (e.key === 'h' || e.key === 'H') home(900);
    if (e.key === 'Escape' && goals && goalUI.pending) { goalUI.pending = null; goalUI.refused = ''; renderGoalUI(); }
  });
}

/* The search box: `find(q)` returns hits, `row(hit)` their HTML, `choose`
 * acts on the one picked. Arrow keys move, Enter picks, Escape clears. */
function wireSearch({ find, row, choose, none }) {
  const input = $('search'), results = $('results');
  let hits = [], sel = 0;
  function show() {
    hits = find(input.value).slice(0, 8);
    results.innerHTML = '';
    if (!input.value.trim()) { results.hidden = true; return; }
    if (!hits.length) { results.innerHTML = `<li class="none">${esc(none)}</li>`; results.hidden = false; return; }
    hits.forEach((h, i) => {
      const li = document.createElement('li');
      if (i === sel) li.className = 'sel';
      li.innerHTML = row(h);
      li.addEventListener('mousedown', ev => { ev.preventDefault(); pick(i); });
      results.appendChild(li);
    });
    results.hidden = false;
  }
  function pick(i) { const h = hits[i]; if (!h) return; results.hidden = true; input.blur(); choose(h); }
  input.addEventListener('input', () => { sel = 0; show(); });
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown') { sel = Math.min(hits.length - 1, sel + 1); show(); e.preventDefault(); }
    if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); show(); e.preventDefault(); }
    if (e.key === 'Enter') pick(sel);
    if (e.key === 'Escape') { input.value = ''; results.hidden = true; input.blur(); }
  });
  input.addEventListener('blur', () => setTimeout(() => { results.hidden = true; }, 120));
}

/* Click and hover on the canvas. `pick(raycaster)` returns a target id or
 * null; a drag of more than 5 px is an orbit, not a click. */
function wirePicking({ pick, tip, select, deselect }) {
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const cast = ev => {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return pick(ray);
  };
  let down = null, hoverT = 0;
  window.addEventListener('pointerdown', e => { if (e.target.tagName === 'CANVAS') down = [e.clientX, e.clientY]; });
  window.addEventListener('pointerup', e => {
    if (!down || e.target.tagName !== 'CANVAS') { down = null; return; }
    const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
    down = null;
    if (moved > 5) return;
    const id = cast(e);
    if (id) { select(id, false); return; }
    deselect();
    if (goals) floorTap(ray);
  });
  window.addEventListener('pointermove', e => {
    const el = $('tip');
    if (e.target.tagName !== 'CANVAS' || down || !renderer) { el.hidden = true; return; }
    const t = performance.now();
    if (t - hoverT < 50) return;
    hoverT = t;
    const id = cast(e);
    renderer.domElement.style.cursor = id ? 'pointer' : '';
    if (!id) { el.hidden = true; return; }
    el.innerHTML = tip(id);
    el.style.left = e.clientX + 'px'; el.style.top = e.clientY + 'px';
    el.hidden = false;
  });
}

/* ================================================================ network */
function connect(path, on) {
  document.documentElement.dataset.twin = 'connecting';
  es = new EventSource(path);
  es.addEventListener('snapshot', e => {
    const snap = JSON.parse(e.data);
    L.touch(model, snap, Date.now() / 1000);
    on.snapshot(snap);
    document.documentElement.dataset.twin = 'live';
    renderChips();
  });
  es.addEventListener('scan', e => { const ev = JSON.parse(e.data); L.touch(model, ev, Date.now() / 1000); on.scan(ev); });
  es.addEventListener('amr', e => { const d = JSON.parse(e.data); L.touch(model, d, Date.now() / 1000); model.amr = d; renderChips(); });
  es.addEventListener('ping', e => { L.touch(model, JSON.parse(e.data), Date.now() / 1000); });
  // Only the room twin's stream carries these (twin_server.room_pose).
  es.addEventListener('pose', e => { const p = JSON.parse(e.data); L.touch(model, p, Date.now() / 1000); onPose(p); });
  es.onerror = () => renderChips();
}

/* ================================================================ debug */
/* ?debug=1 draws the page's own state in a corner: start-up stage, rev,
 * frame rate, what the AMR is doing and the last error. A screenshot then
 * says WHY a read did not show, which a blank panel never can. */
let lastError = '';
window.addEventListener('error', e => { lastError = String(e.message || e); });
window.addEventListener('unhandledrejection', e => { lastError = 'promise: ' + String(e.reason && e.reason.message || e.reason); });
let fpsN = 0, fpsT = performance.now(), fps = 0, debugExtra = () => '';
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
  el.textContent = `stage ${document.documentElement.dataset.twin || '-'}  rev ${model.rev}  feed ${model.feed.length}  ${debugExtra()}\n`
    + `fps ${fps.toFixed(1)}  ao ${view.useAO}  amr ${amr.phase} q${amr.queue.length}  es ${es ? es.readyState : '-'}`
    + (live.on ? `  live ${liveAMR().fresh ? 'fresh' : 'stale'} n${live.n} ${live.x.toFixed(2)},${live.z.toFixed(2)}` : '') + '\n'
    + `err ${lastError || 'none'}`;
}

/* ================================================================ boot */
/* Start a twin page. The spec:
 *   what        "warehouse" or "weld bay", for the boot and error lines
 *   layoutUrl   its /api/.../layout
 *   eventsUrl   its /api/.../events
 *   api         the prefix its simulate and reset POSTs go to
 *   labels      the printable QR labels' address
 *   resetText   the reset confirmation
 *   prepare(layout)  index the layout, write the site line; before any drawing
 *   build()          the page's own scene, after the floor and walls
 *   zoneRow(zone, swatch, row)  optional: fill a zone's legend row
 *   target(ev) / apply(ev)      the AMR hooks (see the AMR section)
 *   flyZoom     zoom the view flies to for each read (default 1.9)
 *   snapshot(snap) / scan(ev)   the event stream
 *   search      {find, row, choose, none}
 *   picking     {pick, tip, select, deselect}
 *   tickUI()    once a second: KPIs, the open card
 *   frame(dt, now)  every frame, for the page's own animation
 *   debug()     extra text for the ?debug=1 line
 *   expose      extra read-only handles for a test harness (window.__twin)
 *   goals       optional {goal, stop}: POST paths that send the REAL AMR to a
 *               tapped spot and stop it. The room twin only (see "goals"). */
export async function start(spec) {
  try {
    const r = await fetch(spec.layoutUrl);
    if (!r.ok) throw new Error(`the server answered ${r.status}`);
    layout = await r.json();
  } catch (e) {
    $('boot').classList.add('bad');
    $('boot-msg').textContent = `Could not load the ${spec.what}: ${e.message}. Is twin_server.py running?`;
    return;
  }
  // How far start-up got, readable from outside (a test, or a headless
  // screenshot) without a debugger: layout, built, connecting, live.
  document.documentElement.dataset.twin = 'layout';
  grid = L.buildGrid(layout, ui().cell ?? 0.25, ui().inflate ?? 0.45);
  spec.prepare(layout);
  Object.assign(hooks, { target: spec.target, apply: spec.apply, zoom: ui().fly_zoom ?? spec.flyZoom ?? 1.9 });
  pageFrame = spec.frame || null;
  if (spec.debug) debugExtra = spec.debug;
  if (DEBUG) window.__twin = { model, amr, live: liveAMR, goalUI, liveGoal: () => live.goal,
    // Where a floor point is on screen, so a test can tap an exact spot.
    screenOf: (x, z) => { const v = new THREE.Vector3(x, 0, z).project(camera), r = renderer.domElement.getBoundingClientRect();
      return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height]; }, frames: () => frames, fps: () => fps, err: () => lastError,
    zoom: () => camera && camera.zoom, ...(spec.expose || {}) };

  initRenderer();
  const W = layout.floor.w, D = layout.floor.d;
  const sun = scene.userData.sun;
  // From the camera's side, so the inside faces of the two walls left
  // standing are lit and shadows fall away from the viewer, behind things.
  sun.position.set(W * 0.92, ui().sun_h ?? 34, D * 1.05);
  sun.target.position.set(W / 2, 0, D / 2);
  const ext = Math.max(W, D) * 0.75;
  Object.assign(sun.shadow.camera, { left: -ext, right: ext, top: ext, bottom: -ext, near: 1, far: 90 });
  sun.shadow.camera.updateProjectionMatrix();

  buildFloor(spec.zoneRow); buildWalls(); spec.build(); buildDock(); buildAMR();
  if (spec.goals) { goals = spec.goals; buildGoalMarks(); }
  sizeAll();
  home(0);
  window.addEventListener('resize', sizeAll);
  setAO(view.useAO);
  wireControls(spec.api, spec.labels, spec.resetText);
  wireSearch(spec.search);
  wirePicking(spec.picking);
  document.documentElement.dataset.twin = 'built';
  connect(spec.eventsUrl, { snapshot: spec.snapshot, scan: spec.scan });
  setInterval(() => {
    for (const el of document.querySelectorAll('.f-time')) el.textContent = L.fmtAgo(nowS() - Number(el.dataset.t));
    spec.tickUI();
    renderChips();
    if (goals) renderGoalUI();
  }, 1000);
  requestAnimationFrame(tick);
  // Lettering is painted into canvases in the page's font. If the font had
  // not arrived when the scene was built, paint it again once it has.
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(repaint, () => {});
  if (QS.has('shot')) $('boot').remove(); else setTimeout(() => $('boot').classList.add('gone'), 250);
}
