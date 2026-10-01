/* room.js - the room digital twin: a DRAWN copy of the robotics lab, laid out
 * from Pranav's photos of it, in the same software look as the warehouse and
 * the weld bay. Its live job is WELD INSPECTION: the middle of the room is
 * taped out into four zones, each holding three welded test pieces (coupons)
 * on the floor, and the AMR goes zone to zone reading the QR tag beside each
 * weld (Pranav, 2026-09-30: "divide the space in the center of the room into
 * 4 zones for weld inspection").
 *
 *   zone 1  butt joints     two plates, one bead down the seam
 *   zone 2  fillet joints   a T: a web plate standing on a base plate
 *   zone 3  lap joints      one plate over another, a fillet along the edge
 *   zone 4  pipe joints     two short pipe pieces on V-blocks, a girth weld
 *
 * WHERE THE NUMBERS COME FROM. There were no tape measurements, only photos,
 * so web/room/demo_room.json is an estimate built from things of known size
 * (an office door is about 0.9 x 2.1 m, a lateral file 0.9 m wide, a desk top
 * 0.74 m high) and from which wall each thing sits on. It is believable, not
 * surveyed: expect furniture to be within roughly 10-30 cm of where it really
 * is. The zones are where Pranav asked for them, not where tape is yet.
 *
 * THE FOUR WALLS, so the photos can be matched to the scene. The camera looks
 * from the south-east, so the north and west walls stand and the east and
 * south walls fold down out of the way:
 *   west   the big whiteboard between two pinboards; a wood standing desk
 *          and a white desk under it
 *   north  the two TVs; the UR arm on its black extrusion table, turned to
 *          lie flat along the wall; a filing cabinet in the north-east corner.
 *          The photos also have a white work table beside the robot; it was
 *          removed from the twin on request, so buildTable has no caller today
 *   east   the door with its frosted sidelight, and the glass whiteboard
 *   south  two wood standing desks with a black filing cabinet between them
 *
 * Everything shared with the other twins (hall, camera, pretend AMR, chips,
 * stream) is ../twin/twin_kit.js; what an inspected weld looks like and how
 * the panels report it is ../weld/weld_view.js, the weld bay's own; the
 * bookkeeping is ../weld/weld_logic.js. This file is only the room and the
 * coupons.
 */
import { THREE, RoundedBoxGeometry, $, C, definePalette, onPaint, mat, canvasTex, roundRect,
  textPlane, start, scene, fx, layout, mountOnWall } from '../twin/twin_kit.js';
import { weldView } from '../weld/weld_view.js';

/* The room's own colours, both modes. Most materials carry a texture painted
 * in true colour; their palette entry is then a TINT, white by day and a
 * blue-grey by night, the same trick the warehouse uses for its boxes. */
definePalette({
  doorFrame: 0x3b2326, skirt: 0x4d5560, wall: 0xf7f8f8,
  tint: 0xffffff, woodTint: 0xffffff, deskBlack: 0x1f2329, deskWhite: 0xf2f2ef,
  bezel: 0x15181c, chairBlack: 0x24282e, chairGrey: 0x9da2a8, cabinet: 0x1b1e23, cabinetFace: 0x272b31,
  alu: 0xc3c9d0, urSilver: 0xd5dae0, urBlue: 0x86b8e6, urBand: 0x2a2e33, paper: 0xffffff, pink: 0xff7aae,
  kraft: 0xc9a06a, boardFrame: 0x2f2b2c, pinFrame: 0x6b4226, fabric: 0xb3bac1, beige: 0xe8dcc0,
  bagGreen: 0x3a9c54, caseBlack: 0x202428, plastic: 0xf4f4f4, router: 0x1f6fb4, spray: 0x6b4fbf,
  oreo: 0x1f4fb0, estop: 0xd23b2f, estopRing: 0xf2c230, steel: 0xc9ced4,
  plate: 0xb9c1ca, plateDark: 0xa2abb5, heat: 0x8c86a6, vblock: 0x3a424c,
  pass: 0x22b35e, fail: 0xd9493f, failBead: 0xe0574c, bead: 0x56606b, pending: 0xc3cbd4, qrTag: 0xffffff,
}, {
  doorFrame: 0x241a1d, skirt: 0x2c4155, wall: 0x1b2a39,
  tint: 0x8796a6, woodTint: 0x8a8d96, deskBlack: 0x0f151c, deskWhite: 0x6a7a8c,
  bezel: 0x0a0f14, chairBlack: 0x121a23, chairGrey: 0x4a5868, cabinet: 0x0e141b, cabinetFace: 0x16202a,
  alu: 0x6f8090, urSilver: 0x8a9bac, urBlue: 0x4f7fa8, urBand: 0x0e141b, paper: 0x9aa8b6, pink: 0x9a4a6a,
  kraft: 0x7a6447, boardFrame: 0x16202a, pinFrame: 0x4a3423, fabric: 0x4b5a6a, beige: 0x6f6a5e,
  bagGreen: 0x237a35, caseBlack: 0x10161d, plastic: 0x8090a0, router: 0x1d4c78, spray: 0x4a3a80,
  oreo: 0x1d3c78, estop: 0xb03a30, estopRing: 0xa08a30, steel: 0x7f90a1,
  plate: 0x5a7189, plateDark: 0x4d6680, heat: 0x7d7aa8, vblock: 0x16222e,
  pass: 0x3fd0c9, fail: 0xff5a4f, failBead: 0xff6b5e, bead: 0x9fb3c6, pending: 0x7f97ad, qrTag: 0xb9c6d3,
});

/* ================================================================ helpers */
const FACE = { '+x': [1, 0], '-x': [-1, 0], '+z': [0, 1], '-z': [0, -1] };
const shadow = o => { o.traverse(c => { if (c.isMesh) { c.castShadow = true; c.receiveShadow = true; } }); return o; };
function box(w, h, d, m, r = 0) {
  const g = r > 0 ? new RoundedBoxGeometry(w, h, d, 2, Math.min(r, w / 2 - 1e-4, h / 2 - 1e-4, d / 2 - 1e-4)) : new THREE.BoxGeometry(w, h, d);
  return new THREE.Mesh(g, m);
}
function cyl(r, h, m, seg = 24) { return new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), m); }
function at(o, x, y, z) { o.position.set(x, y, z); return o; }
/* A cylinder from p to q, for the robot arm's links. */
function cylBetween(p, q, r, m) {
  const a = new THREE.Vector3(...p), b = new THREE.Vector3(...q), d = b.clone().sub(a);
  const c = cyl(r, d.length(), m, 28);
  c.position.copy(a).add(b).multiplyScalar(0.5);
  c.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
  return c;
}

/* Furniture is built in its OWN frame: origin at the centre of its floor box,
 * local x along its length, local +z towards its FRONT (the side a person
 * sits at, `face` in the JSON), y up. One rotation then stands it in the
 * room. `along(a)` turns the JSON's "a metres from the low end" into local x,
 * whichever way the piece faces. */
function frameOf(f) {
  const [x0, z0, x1, z1] = f.box;
  const n = FACE[f.face || '+z'];
  const alongX = n[0] === 0;
  const len = alongX ? x1 - x0 : z1 - z0, depth = alongX ? z1 - z0 : x1 - x0;
  const sign = (f.face === '+z' || f.face === '-x' || !f.face) ? 1 : -1;
  return {
    len, depth, cx: (x0 + x1) / 2, cz: (z0 + z1) / 2,
    yaw: Math.atan2(n[0], n[1]),
    along: a => sign * (a - len / 2),
    fromBack: d => d - depth / 2,
  };
}
function stand(group, F) {
  group.position.set(F.cx, 0, F.cz);
  group.rotation.y = F.yaw;
  scene.add(shadow(group));
  return group;
}

/* ================================================================ textures */
function seeded(seed) { let s = seed >>> 0 || 1; return () => (s = (s * 16807) % 2147483647) / 2147483647; }

function woodTexture(w = 512, h = 256, base = '#94602f', dark = '#6e4520', seed = 3) {
  return canvasTex(w, h, (g) => {
    const rnd = seeded(seed);
    g.fillStyle = base; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 90; i++) {
      const y = rnd() * h, a = 0.08 + rnd() * 0.18;
      g.strokeStyle = `rgba(60,35,15,${a})`; g.lineWidth = 1 + rnd() * 3;
      g.beginPath(); g.moveTo(0, y);
      for (let x = 0; x <= w; x += 32) g.lineTo(x, y + Math.sin(x / (40 + rnd() * 80) + i) * (2 + rnd() * 4));
      g.stroke();
    }
    // the rustic desks have darker knots and a burnished edge
    for (let i = 0; i < 6; i++) {
      const x = rnd() * w, y = rnd() * h, r = 6 + rnd() * 14;
      const gr = g.createRadialGradient(x, y, 1, x, y, r); gr.addColorStop(0, dark); gr.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = gr; g.beginPath(); g.ellipse(x, y, r * 2.2, r, 0, 0, Math.PI * 2); g.fill();
    }
    const e = g.createLinearGradient(0, 0, 0, h);
    e.addColorStop(0, 'rgba(40,20,5,0.35)'); e.addColorStop(0.08, 'rgba(0,0,0,0)'); e.addColorStop(0.92, 'rgba(0,0,0,0)'); e.addColorStop(1, 'rgba(40,20,5,0.35)');
    g.fillStyle = e; g.fillRect(0, 0, w, h);
  });
}
function oakDoorTexture() {
  return canvasTex(256, 600, (g, w, h) => {
    const rnd = seeded(11);
    g.fillStyle = '#b8742f'; g.fillRect(0, 0, w, h);
    // cathedral grain: nested arches up the door
    for (let k = 0; k < 9; k++) {
      const cx = 30 + rnd() * (w - 60), top = 40 + rnd() * h * 0.7;
      for (let j = 0; j < 7; j++) {
        g.strokeStyle = `rgba(110,55,15,${0.18 + rnd() * 0.18})`; g.lineWidth = 1.5 + rnd() * 2;
        const sp = 6 + j * 7;
        g.beginPath(); g.moveTo(cx - sp, h); g.quadraticCurveTo(cx - sp * 0.4, top + j * 18, cx, top + j * 12);
        g.quadraticCurveTo(cx + sp * 0.4, top + j * 18, cx + sp, h); g.stroke();
      }
    }
    for (let i = 0; i < 40; i++) { g.strokeStyle = `rgba(120,60,20,${0.08 + rnd() * 0.1})`; g.lineWidth = 1;
      const x = rnd() * w; g.beginPath(); g.moveTo(x, 0); g.lineTo(x + rnd() * 6 - 3, h); g.stroke(); }
  });
}

/* The carpet, as in the photos: navy tiles laid quarter-turned, each with
 * light-blue streaks and the odd yellow-green fleck, inside a lime-green
 * border along every wall. Drawn in the current mode's colours, since a tint
 * cannot turn lime into the night palette's olive. */
function carpetTexture(W, D, border) {
  const px = 2048, sx = px / W, sz = px / D;
  const night = (window.Megatron && window.Megatron.mode()) === 'night';
  const navy = night ? '#18233a' : '#2a3a5e', navy2 = night ? '#1c2943' : '#31446b';
  const streak = night ? 'rgba(120,160,215,0.30)' : 'rgba(150,190,235,0.45)';
  const cyan = night ? 'rgba(90,200,230,0.45)' : 'rgba(80,190,240,0.7)';
  const fleck = night ? 'rgba(170,190,60,0.35)' : 'rgba(200,215,70,0.65)';
  const green = night ? '#4c5a26' : '#9db53e';
  return canvasTex(px, px, (g) => {
    const rnd = seeded(29);
    g.fillStyle = green; g.fillRect(0, 0, px, px);
    const x0 = border * sx, z0 = border * sz, x1 = px - x0, z1 = px - z0;
    g.save(); g.beginPath(); g.rect(x0, z0, x1 - x0, z1 - z0); g.clip();
    const T = 0.6, tw = T * sx, th = T * sz;
    for (let i = 0; i * T < W; i++) for (let j = 0; j * T < D; j++) {
      const X = i * tw, Z = j * th, turned = (i + j) % 2 === 0;
      g.fillStyle = turned ? navy : navy2; g.fillRect(X, Z, tw, th);
      for (let k = 0; k < 26; k++) {
        const a = rnd(), b = rnd(), L2 = 0.12 + rnd() * 0.4;
        g.strokeStyle = rnd() < 0.08 ? cyan : streak; g.lineWidth = 2 + rnd() * 3;
        g.beginPath();
        if (turned) { g.moveTo(X + a * tw, Z + b * th); g.lineTo(X + Math.min(1, a + L2) * tw, Z + b * th); }
        else { g.moveTo(X + a * tw, Z + b * th); g.lineTo(X + a * tw, Z + Math.min(1, b + L2) * th); }
        g.stroke();
      }
      if (rnd() < 0.35) { g.strokeStyle = fleck; g.lineWidth = 3; const a = rnd(), b = rnd();
        g.beginPath(); g.moveTo(X + a * tw, Z + b * th); g.lineTo(X + a * tw + (turned ? 0.18 * tw : 0), Z + b * th + (turned ? 0 : 0.18 * th)); g.stroke(); }
      g.strokeStyle = 'rgba(0,0,0,0.18)'; g.lineWidth = 2; g.strokeRect(X, Z, tw, th);
    }
    g.restore();
    g.strokeStyle = 'rgba(0,0,0,0.15)'; g.lineWidth = 3; g.strokeRect(x0, z0, x1 - x0, z1 - z0);
  });
}

/* Marker on a whiteboard: wobbly strokes, boxes and arrows in the photos'
 * green, red and black. Illegible on purpose; it is a board in use. */
function scribbleTexture(w, h, inks, seed, density = 1) {
  return canvasTex(w, h, (g) => {
    const rnd = seeded(seed);
    g.fillStyle = '#fbfcfc'; g.fillRect(0, 0, w, h);
    const word = (x, y, len, ink, size) => {
      g.strokeStyle = ink; g.lineWidth = size * 0.16; g.lineCap = 'round'; g.lineJoin = 'round';
      g.beginPath(); let px = x;
      g.moveTo(px, y);
      while (px < x + len) { px += size * (0.25 + rnd() * 0.3); g.lineTo(px, y - size * (rnd() * 0.9 - 0.2)); }
      g.stroke();
    };
    const blocks = Math.round(9 * density);
    for (let b = 0; b < blocks; b++) {
      const ink = inks[Math.floor(rnd() * inks.length)];
      const bx = 20 + rnd() * (w - 260), by = 30 + rnd() * (h - 140), size = 10 + rnd() * 10;
      const lines = 2 + Math.floor(rnd() * 5);
      for (let l = 0; l < lines; l++) word(bx + (rnd() < 0.3 ? 14 : 0), by + l * size * 1.5, 40 + rnd() * 170, ink, size);
      if (rnd() < 0.35) { g.strokeStyle = ink; g.lineWidth = 2; roundRect(g, bx - 8, by - size * 1.4, 150 + rnd() * 80, lines * size * 1.5 + size, 8); g.stroke(); }
      if (rnd() < 0.3) { g.strokeStyle = ink; g.lineWidth = 2.5; const ax = bx + 200, ay = by;
        g.beginPath(); g.moveTo(bx + 150, ay); g.lineTo(ax, ay - 10); g.lineTo(ax - 10, ay - 16); g.moveTo(ax, ay - 10); g.lineTo(ax - 12, ay - 2); g.stroke(); }
    }
    const sheen = g.createLinearGradient(0, 0, w, h);
    sheen.addColorStop(0, 'rgba(255,255,255,0)'); sheen.addColorStop(0.45, 'rgba(255,255,255,0.18)'); sheen.addColorStop(0.55, 'rgba(255,255,255,0)');
    g.fillStyle = sheen; g.fillRect(0, 0, w, h);
  });
}
function posterTexture(seed, calendar) {
  return canvasTex(220, 320, (g, w, h) => {
    const rnd = seeded(seed);
    g.fillStyle = '#fbfbf8'; g.fillRect(0, 0, w, h);
    for (let half = 0; half < 2; half++) {
      const y0 = half * h / 2;
      g.fillStyle = '#c23b3b'; g.fillRect(12, y0 + 12, 46, 10);
      g.fillStyle = '#2a3b6a'; g.fillRect(64, y0 + 12, 120, 10);
      g.fillStyle = '#6a6f76'; g.fillRect(170, y0 + 26, 26, 40);
      for (let l = 0; l < 10; l++) { g.fillStyle = `rgba(80,90,105,${0.35 + rnd() * 0.3})`; g.fillRect(14 + (l % 2) * 92, y0 + 34 + Math.floor(l / 2) * 22, 80 - rnd() * 20, 4); }
    }
  });
}
function calendarTexture() {
  return canvasTex(96, 180, (g, w, h) => {
    g.fillStyle = '#23305e'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#e8ecf6'; g.fillRect(8, 10, w - 16, 12);
    for (let r = 0; r < 6; r++) for (let c = 0; c < 2; c++) { g.fillStyle = '#d8deec'; g.fillRect(10 + c * 40, 32 + r * 24, 34, 18); }
  });
}
/* Screen faces, as the photos have them: a blue lake wallpaper, a terminal,
 * the cloud viewer, and dark panels. */
function screenTexture(kind) {
  return canvasTex(256, 160, (g, w, h) => {
    if (kind === 'blue') {
      const gr = g.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, '#0d3f9c'); gr.addColorStop(0.55, '#2b7be0'); gr.addColorStop(1, '#0a2a6a');
      g.fillStyle = gr; g.fillRect(0, 0, w, h);
      g.fillStyle = 'rgba(5,20,60,0.75)';
      g.beginPath(); g.moveTo(0, 95); [[30, 60], [60, 80], [95, 40], [130, 75], [170, 50], [210, 70], [256, 55]].forEach(p => g.lineTo(...p)); g.lineTo(256, 100); g.lineTo(0, 100); g.fill();
      g.fillStyle = '#ffd36b'; g.beginPath(); g.arc(120, 112, 3, 0, Math.PI * 2); g.fill();
    } else if (kind === 'terminal') {
      g.fillStyle = '#2c0f2e'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#3a3f46'; g.fillRect(0, 0, w, 10);
      const rnd = seeded(5);
      for (let y = 18; y < h - 6; y += 7) {
        g.fillStyle = rnd() < 0.2 ? '#8ae234' : rnd() < 0.3 ? '#729fcf' : '#d3d7cf';
        g.fillRect(6, y, 30 + rnd() * 150, 3);
      }
    } else if (kind === 'scene') {
      g.fillStyle = '#e9edf1'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#c9cdd2'; g.beginPath(); g.moveTo(30, 150); g.lineTo(110, 20); g.lineTo(220, 40); g.lineTo(250, 150); g.fill();
      const cols = ['#2e7d32', '#6a1b9a', '#1565c0', '#c62828', '#f9a825'];
      const rnd = seeded(9);
      for (let i = 0; i < 70; i++) { g.fillStyle = cols[i % 5]; g.fillRect(90 + rnd() * 70, 50 + rnd() * 70, 4 + rnd() * 8, 4 + rnd() * 8); }
      g.fillStyle = '#b07a3a'; g.fillRect(40, 60, 30, 40);
    } else {
      const gr = g.createLinearGradient(0, 0, w, h); gr.addColorStop(0, '#20272f'); gr.addColorStop(0.5, '#151a20'); gr.addColorStop(1, '#0e1216');
      g.fillStyle = gr; g.fillRect(0, 0, w, h);
      g.fillStyle = 'rgba(255,255,255,0.05)'; g.beginPath(); g.moveTo(w * 0.55, 0); g.lineTo(w * 0.75, 0); g.lineTo(w * 0.35, h); g.lineTo(w * 0.15, h); g.fill();
    }
  });
}
function blindsTexture() {
  return canvasTex(64, 512, (g, w, h) => {
    g.fillStyle = '#f2f3f2'; g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 14) { g.fillStyle = 'rgba(150,155,160,0.35)'; g.fillRect(0, y, w, 2); g.fillStyle = 'rgba(255,255,255,0.8)'; g.fillRect(0, y + 3, w, 3); }
  });
}
/* ================================================================ materials */
let M = null;
function materials() {
  if (M) return M;
  const std = (k, o = {}) => mat(k, { roughness: 0.6, ...o });
  M = {
    wood: mat('woodTint', { map: woodTexture(), roughness: 0.55 }),
    deskBlack: std('deskBlack', { roughness: 0.45, metalness: 0.3 }),
    deskWhite: std('deskWhite', { roughness: 0.55 }),
    bezel: std('bezel', { roughness: 0.35, metalness: 0.2 }),
    chairBlack: std('chairBlack', { roughness: 0.75 }),
    chairGrey: std('chairGrey', { roughness: 0.9 }),
    cabinet: std('cabinet', { roughness: 0.4, metalness: 0.35 }),
    cabinetFace: std('cabinetFace', { roughness: 0.35, metalness: 0.4 }),
    alu: std('alu', { roughness: 0.35, metalness: 0.7 }),
    urSilver: std('urSilver', { roughness: 0.3, metalness: 0.65 }),
    urBlue: std('urBlue', { roughness: 0.45 }),
    urBand: std('urBand', { roughness: 0.6 }),
    paper: std('paper', { roughness: 0.95 }),
    pink: std('pink', { roughness: 0.95 }),
    kraft: std('kraft', { roughness: 0.9 }),
    boardFrame: std('boardFrame', { roughness: 0.5 }),
    pinFrame: mat('woodTint', { map: woodTexture(256, 64, '#6b4226', '#4a2c18', 7), roughness: 0.6 }),
    fabric: std('fabric', { roughness: 1 }),
    beige: std('beige', { roughness: 0.6 }),
    bagGreen: std('bagGreen', { roughness: 0.5 }),
    caseBlack: std('caseBlack', { roughness: 0.7 }),
    plastic: std('plastic', { roughness: 0.5 }),
    router: std('router', { roughness: 0.4, metalness: 0.2 }),
    spray: std('spray', { roughness: 0.3, metalness: 0.4 }),
    oreo: std('oreo', { roughness: 0.6 }),
    estop: std('estop', { roughness: 0.4 }),
    estopRing: std('estopRing', { roughness: 0.5 }),
    steel: std('steel', { roughness: 0.25, metalness: 0.8 }),
    door: mat('woodTint', { map: oakDoorTexture(), roughness: 0.55 }),
    blinds: mat('tint', { map: blindsTexture(), roughness: 0.9 }),
  };
  M.screens = {};
  for (const k of ['blue', 'terminal', 'scene', 'off']) {
    M.screens[k] = k === 'off' ? mat('tint', { map: screenTexture(k), roughness: 0.2, metalness: 0.1 })
      : mat('tint', { map: screenTexture(k) }, THREE.MeshBasicMaterial);
  }
  return M;
}

/* ================================================================ furniture */
/* A monitor facing local +z, its centre at (x, y, z). `mount` is "arm" (a
 * clamp pole behind it, as on the standing desks) or "stand". */
function monitor(g, x, y, z, w, h, screen, mount, top, backZ) {
  const m = materials();
  const panel = at(box(w, h, 0.03, m.bezel, 0.006), x, y, z);
  const face = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.018, h - 0.018), m.screens[screen] || m.screens.off);
  face.position.set(x, y, z + 0.0155);
  const back = at(box(w * 0.5, h * 0.45, 0.03, m.bezel, 0.006), x, y, z - 0.028);
  g.add(panel, face, back);
  if (mount === 'arm') {
    const px = x, pz = backZ + 0.05;
    g.add(at(cyl(0.016, y - top + 0.06, m.deskBlack, 14), px, top + (y - top + 0.06) / 2, pz));
    g.add(at(box(0.035, 0.03, Math.abs(z - pz) + 0.02, m.deskBlack, 0.01), px, y - 0.02, (z + pz) / 2));
    g.add(at(box(0.11, 0.015, 0.09, m.deskBlack, 0.004), px, top + 0.008, pz));
  } else {
    g.add(at(box(0.045, y - top - h / 2 + 0.06, 0.03, m.bezel, 0.01), x, top + (y - top - h / 2 + 0.06) / 2, z - 0.05));
    g.add(at(box(0.22, 0.012, 0.16, m.bezel, 0.005), x, top + 0.006, z - 0.03));
  }
}

function deskItem(g, it, x, top, F) {
  const m = materials(), front = F.depth / 2;
  switch (it.type) {
    case 'keyboard': g.add(at(box(0.44, 0.022, 0.14, m.bezel, 0.006), x, top + 0.011, front - 0.2)); break;
    case 'mousepad': g.add(at(box(Math.min(0.85, F.len * 0.55), 0.003, 0.36, m.deskBlack), x, top + 0.0015, front - 0.25)); break;
    case 'router': {
      g.add(at(box(0.2, 0.045, 0.14, m.router, 0.01), x, top + 0.023, -front + 0.2));
      for (const s of [-0.07, 0.07]) g.add(at(cyl(0.006, 0.2, m.bezel, 8), x + s, top + 0.14, -front + 0.15));
      break;
    }
    case 'spray': g.add(at(cyl(0.032, 0.22, m.spray, 16), x, top + 0.11, -front + 0.2)); break;
    case 'notebook': g.add(at(box(0.22, 0.02, 0.3, m.paper, 0.004), x, top + 0.01, front - 0.3)); break;
    case 'bottle': {
      const b = at(cyl(0.035, 0.2, new THREE.MeshStandardMaterial({ color: 0xe6f2fb, transparent: true, opacity: 0.55, roughness: 0.1 }), 16), x, top + 0.1, front - 0.32);
      g.add(b, at(cyl(0.017, 0.025, m.router, 10), x, top + 0.212, front - 0.32)); break;
    }
    case 'headphones': g.add(at(box(0.2, 0.06, 0.18, m.caseBlack, 0.06), x, top + 0.03, front - 0.38)); break;
    case 'box': g.add(at(box(0.22, 0.09, 0.16, m.kraft, 0.005), x, top + 0.045, -front + 0.18)); break;
    case 'case': g.add(at(box(0.32, 0.1, 0.18, m.caseBlack, 0.02), x, top + 0.05, front - 0.35)); break;
  }
}

function buildDesk(f) {
  const F = frameOf(f), m = materials(), g = new THREE.Group(), top = f.top || 0.74;
  const wood = f.style === 'wood';
  g.add(at(box(F.len, 0.032, F.depth, wood ? m.wood : m.deskWhite, 0.012), 0, top - 0.016, 0));
  if (wood) {
    // the electric standing desk: a T leg at each end, a crossbar, a keypad
    for (const s of [-1, 1]) {
      const x = s * (F.len / 2 - 0.14);
      g.add(at(box(0.07, top - 0.06, 0.09, m.deskBlack, 0.01), x, (top - 0.06) / 2 + 0.03, -0.02));
      g.add(at(box(0.07, 0.04, F.depth - 0.1, m.deskBlack, 0.01), x, 0.02, 0));
      g.add(at(box(0.06, 0.035, 0.08, m.deskBlack, 0.01), x, top - 0.05, -0.02));
    }
    g.add(at(box(F.len - 0.32, 0.04, 0.05, m.deskBlack), 0, top - 0.06, -F.depth / 2 + 0.12));
    g.add(at(box(0.14, 0.025, 0.05, m.deskBlack, 0.006), F.along(F.len - 0.2) * 0 + (-F.len / 2 + 0.22), top - 0.045, F.depth / 2 - 0.04));
  } else {
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
      g.add(at(box(0.05, top - 0.03, 0.05, m.deskWhite, 0.008), sx * (F.len / 2 - 0.04), (top - 0.03) / 2, sz * (F.depth / 2 - 0.04)));
    }
    g.add(at(box(F.len - 0.1, 0.07, 0.02, m.deskWhite), 0, top - 0.068, F.depth / 2 - 0.035));
  }
  for (const mon of f.monitors || []) {
    const lift = mon.mount === 'arm' ? 0.24 : 0.13;
    monitor(g, F.along(mon.at), top + lift + mon.h / 2, -F.depth / 2 + 0.17, mon.w, mon.h, mon.screen, mon.mount, top, -F.depth / 2);
  }
  for (const it of f.items || []) deskItem(g, it, F.along(it.at), top, F);
  stand(g, F);
}

function buildChair(f) {
  const m = materials(), g = new THREE.Group();
  const seatMat = f.seat === 'grey' ? m.chairGrey : m.chairBlack;
  for (let i = 0; i < 5; i++) {
    const a = i * Math.PI * 2 / 5, leg = new THREE.Group();
    leg.add(at(box(0.3, 0.03, 0.045, m.chairBlack, 0.01), 0.15, 0.075, 0));
    leg.add(at(new THREE.Mesh(new THREE.SphereGeometry(0.025, 10, 8), m.chairBlack), 0.29, 0.027, 0));
    leg.rotation.y = a; g.add(leg);
  }
  g.add(at(cyl(0.022, 0.32, m.chairBlack, 12), 0, 0.25, 0));
  g.add(at(box(0.5, 0.07, 0.47, seatMat, 0.03), 0, 0.46, 0.02));
  const back = new THREE.Group();
  back.add(at(box(0.47, 0.54, 0.045, m.chairBlack, 0.04), 0, 0.27, 0));
  back.add(at(box(0.5, 0.05, 0.06, m.chairBlack, 0.02), 0, 0.03, 0));
  back.position.set(0, 0.52, -0.24); back.rotation.x = -0.12;
  g.add(back, at(box(0.05, 0.12, 0.05, m.chairBlack, 0.01), 0, 0.53, -0.22));
  for (const s of [-1, 1]) {
    g.add(at(box(0.03, 0.2, 0.03, m.chairBlack, 0.008), s * 0.26, 0.6, -0.03));
    g.add(at(box(0.055, 0.03, 0.25, m.chairBlack, 0.012), s * 0.26, 0.71, 0.0));
  }
  const n = FACE[f.face || '+z'];
  // A chair faces the desk, so its seat's front is local +z towards `face`.
  g.position.set(f.at[0], 0, f.at[1]);
  g.rotation.y = Math.atan2(n[0], n[1]);
  scene.add(shadow(g));
}

function cabinetTop(g, item, x, top, F) {
  const m = materials();
  switch (item) {
    case 'case': g.add(at(box(0.42, 0.24, 0.3, m.caseBlack, 0.03), x, top + 0.12, -0.05)); break;
    case 'bag': g.add(at(box(0.36, 0.2, 0.3, m.bagGreen, 0.08), x, top + 0.1, 0.06)); break;
    case 'pens': {
      g.add(at(cyl(0.045, 0.12, m.bezel, 14), x, top + 0.06, 0.1));
      for (let i = 0; i < 5; i++) g.add(at(cyl(0.004, 0.16, i % 2 ? m.estopRing : m.router, 6), x - 0.02 + i * 0.01, top + 0.14, 0.1));
      break;
    }
    case 'box': g.add(at(box(0.12, 0.22, 0.1, m.kraft, 0.004), x, top + 0.11, -0.1)); break;
    case 'monitor': monitor(g, x, top + 0.13 + 0.17, -0.05, 0.52, 0.32, 'off', 'stand', top, -F.depth / 2); break;
    case 'pc': g.add(at(box(0.3, 0.09, 0.28, m.caseBlack, 0.01), x, top + 0.045, 0.08)); break;
  }
}

function buildCabinet(f) {
  const F = frameOf(f), m = materials(), g = new THREE.Group(), H = f.height || 1.32;
  g.add(at(box(F.len, H, F.depth, m.cabinet, 0.008), 0, H / 2, 0));
  const dh = (H - 0.06) / 3;
  for (let i = 0; i < 3; i++) {
    const y = 0.04 + dh * (i + 0.5);
    g.add(at(box(F.len - 0.04, dh - 0.03, 0.014, m.cabinetFace, 0.004), 0, y, F.depth / 2 + 0.006));
    g.add(at(box(F.len * 0.62, 0.018, 0.012, m.cabinet), 0, y + dh / 2 - 0.05, F.depth / 2 + 0.015));
  }
  g.add(at(cyl(0.012, 0.01, m.steel, 12).rotateX(Math.PI / 2), 0, H - 0.04, F.depth / 2 + 0.004));
  const items = f.top || [];
  items.forEach((it, i) => cabinetTop(g, it, (i + 0.5) * F.len / items.length - F.len / 2, H, F));
  stand(g, F);
}

function buildTable(f) {
  const F = frameOf(f), m = materials(), g = new THREE.Group(), top = f.top || 0.76;
  g.add(at(box(F.len, 0.035, F.depth, m.deskWhite, 0.012), 0, top - 0.018, 0));
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    g.add(at(box(0.05, top - 0.03, 0.05, m.deskWhite, 0.008), sx * (F.len / 2 - 0.04), (top - 0.03) / 2, sz * (F.depth / 2 - 0.04)));
  }
  g.add(at(box(F.len - 0.1, 0.08, 0.02, m.deskWhite), 0, top - 0.07, F.depth / 2 - 0.035));
  // the clutter on it, at absolute room positions (the photos' robot hands,
  // a carton, a carrier bag and a tray of parts)
  const loc = p => [p[0] - F.cx, p[1] - F.cz];
  for (const it of f.items || []) {
    const [x, z] = loc(it.at);
    if (it.type === 'carton') {
      g.add(at(box(0.4, 0.26, 0.3, m.kraft, 0.01), x, top + 0.13, z));
      const flap = at(box(0.4, 0.008, 0.15, m.kraft), x, top + 0.29, z - 0.18); flap.rotation.x = -0.9; g.add(flap);
    } else if (it.type === 'hands') {
      for (let i = 0; i < 3; i++) {
        g.add(at(box(0.08, 0.09, 0.16, m.plastic, 0.02), x - 0.12 + i * 0.12, top + 0.045, z));
        for (let k = 0; k < 3; k++) g.add(at(box(0.016, 0.014, 0.1, m.plastic, 0.006), x - 0.145 + i * 0.12 + k * 0.025, top + 0.1, z + 0.09));
        g.add(at(box(0.06, 0.07, 0.06, m.bezel, 0.01), x - 0.12 + i * 0.12, top + 0.125, z - 0.04));
      }
    } else if (it.type === 'bag') {
      g.add(at(box(0.28, 0.2, 0.18, m.plastic, 0.08), x, top + 0.1, z));
      g.add(at(box(0.1, 0.06, 0.005, m.estop), x, top + 0.12, z + 0.092));
    } else if (it.type === 'tray') {
      g.add(at(box(0.36, 0.07, 0.22, m.plastic, 0.01), x, top + 0.035, z));
      g.add(at(box(0.14, 0.06, 0.1, m.router, 0.01), x - 0.08, top + 0.08, z));
    }
  }
  stand(g, F);
}

/* The UR arm on its extrusion table. Approximate UR5e proportions: links of
 * about 0.42 and 0.39 m, silver tubes, light-blue joint caps, posed as in the
 * photos with the upper arm up and the gripper hanging forward and down. */
function buildRobot(f) {
  const F = frameOf({ ...f, face: '+z' }), m = materials(), g = new THREE.Group(), top = f.top || 0.84;
  const W = F.len, Dp = F.depth;
  g.add(at(box(W, 0.04, Dp, m.deskBlack, 0.006), 0, top - 0.02, 0));
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const x = sx * (W / 2 - 0.03), z = sz * (Dp / 2 - 0.03);
    g.add(at(box(0.045, top - 0.1, 0.045, m.alu), x, (top - 0.1) / 2 + 0.06, z));
    g.add(at(new THREE.Mesh(new THREE.SphereGeometry(0.03, 10, 8), m.deskBlack), x, 0.03, z));
  }
  for (const y of [top - 0.065, 0.2]) {
    g.add(at(box(W - 0.06, 0.045, 0.045, m.alu), 0, y, Dp / 2 - 0.03), at(box(W - 0.06, 0.045, 0.045, m.alu), 0, y, -Dp / 2 + 0.03));
    g.add(at(box(0.045, 0.045, Dp - 0.06, m.alu), W / 2 - 0.03, y, 0), at(box(0.045, 0.045, Dp - 0.06, m.alu), -W / 2 + 0.03, y, 0));
  }
  g.add(at(box(W - 0.12, 0.012, Dp - 0.12, m.deskBlack), 0, 0.23, 0));
  const [ax, az] = [f.arm[0] - F.cx, f.arm[1] - F.cz];
  // white paper under the arm, the pink sheet, and the Oreo box beside it
  g.add(at(box(0.5, 0.002, 0.42, m.paper), ax + 0.05, top + 0.001, az + 0.04));
  const sh = f.sheet || [F.cx, F.cz];
  g.add(at(box(0.3, 0.003, 0.22, m.pink), sh[0] - F.cx, top + 0.003, sh[1] - F.cz));
  g.add(at(box(0.08, 0.13, 0.14, m.oreo, 0.006), ax + 0.3, top + 0.065, az - 0.18));

  const arm = new THREE.Group();
  arm.position.set(ax, top, az);
  const jc = (r, len, p, axis) => {           // a joint housing with blue end caps
    const j = new THREE.Group();
    j.add(cyl(r, len, m.urSilver, 28));
    for (const s of [-1, 1]) j.add(at(cyl(r * 1.01, 0.018, m.urBlue, 28), 0, s * (len / 2 - 0.006), 0));
    j.add(at(cyl(r * 1.02, 0.012, m.urBand, 28), 0, 0, 0));
    if (axis === 'x') j.rotation.z = Math.PI / 2;
    if (axis === 'z') j.rotation.x = Math.PI / 2;
    j.position.set(...p);
    return j;
  };
  arm.add(at(cyl(0.085, 0.02, m.urSilver, 32), 0, 0.01, 0));
  arm.add(jc(0.07, 0.12, [0, 0.08, 0], 'y'));
  const S = [0.02, 0.17, 0], E = [0.12, 0.6, 0], Wr = [0.12, 0.52, 0.34];
  arm.add(jc(0.065, 0.16, S, 'x'));
  arm.add(cylBetween([0.1, S[1], 0], [0.1, E[1], 0], 0.047, m.urSilver));
  arm.add(jc(0.058, 0.15, E, 'x'));
  arm.add(cylBetween([0.04, E[1], 0], [0.04, Wr[1] + 0.02, Wr[2]], 0.04, m.urSilver));
  arm.add(jc(0.045, 0.11, [0.06, Wr[1], Wr[2]], 'x'));
  arm.add(jc(0.045, 0.1, [0.1, Wr[1] - 0.06, Wr[2]], 'y'));
  arm.add(jc(0.042, 0.09, [0.1, Wr[1] - 0.12, Wr[2] + 0.04], 'z'));
  const grip = new THREE.Group();
  grip.position.set(0.1, Wr[1] - 0.2, Wr[2] + 0.06);
  grip.add(at(box(0.08, 0.1, 0.07, m.urBlue, 0.012), 0, 0, 0));
  grip.add(at(box(0.09, 0.03, 0.08, m.urBand, 0.008), 0, 0.06, 0));
  for (const s of [-1, 1]) grip.add(at(box(0.016, 0.08, 0.035, m.alu, 0.004), s * 0.026, -0.09, 0));
  arm.add(grip);
  g.add(arm);

  // the teach pendant, with its e-stop
  const [px, pz] = [f.pendant[0] - F.cx, f.pendant[1] - F.cz];
  const pend = new THREE.Group();
  pend.add(at(box(0.34, 0.04, 0.25, m.bezel, 0.03), 0, 0.02, 0));
  const scr = new THREE.Mesh(new THREE.PlaneGeometry(0.22, 0.15), materials().screens.off);
  scr.rotation.x = -Math.PI / 2; scr.position.set(0.02, 0.0405, 0.0); pend.add(scr);
  pend.add(at(cyl(0.026, 0.012, m.estopRing, 18), -0.13, 0.046, -0.08), at(cyl(0.018, 0.022, m.estop, 18), -0.13, 0.058, -0.08));
  pend.position.set(px, top, pz); pend.rotation.y = 0.18;
  g.add(pend);
  stand(g, F);
}

/* ================================================================ walls */
/* Things hung on a wall, built facing local +z with local x along the wall,
 * then mounted on that wall's group in the kit so they fold away with it. */
const WALL = {
  north: (u, Wd, Dd) => ({ p: [u, 0], yaw: 0 }),
  south: (u, Wd, Dd) => ({ p: [u, Dd], yaw: Math.PI }),
  west: (u, Wd, Dd) => ({ p: [0, u], yaw: Math.PI / 2 }),
  east: (u, Wd, Dd) => ({ p: [Wd, u], yaw: -Math.PI / 2 }),
};
function hang(item, build) {
  const w = item.to - item.from, h = item.y[1] - item.y[0];
  const { p, yaw } = WALL[item.wall]((item.from + item.to) / 2, layout.floor.w, layout.floor.d);
  const g = new THREE.Group();
  build(g, w, h);
  g.position.set(p[0], (item.y[0] + item.y[1]) / 2, p[1]);
  g.rotation.y = yaw;
  shadow(g);
  mountOnWall(item.wall, g);
}

function buildWallItems() {
  const m = materials();
  const boardMat = mat('tint', { map: scribbleTexture(1024, 512, ['#1f8f6a', '#2bb3a0', '#c93a3a', '#222'], 4), roughness: 0.25 });
  const glassMat = mat('tint', { map: scribbleTexture(1024, 600, ['#222', '#2bb3a0', '#c93a3a'], 8, 0.8), roughness: 0.15, metalness: 0.05 });
  let poster = 1;
  for (const it of layout.wall_items || []) {
    switch (it.type) {
      case 'whiteboard': hang(it, (g, w, h) => {
        g.add(at(box(w, h, 0.03, m.boardFrame, 0.006), 0, 0, 0.015));
        g.add(at(new THREE.Mesh(new THREE.PlaneGeometry(w - 0.06, h - 0.06), boardMat), 0, 0, 0.031));
        g.add(at(box(w * 0.5, 0.025, 0.06, m.alu), -w * 0.1, -h / 2 + 0.01, 0.05));
      }); break;
      case 'pinboard': hang(it, (g, w, h) => {
        g.add(at(box(w, h, 0.03, m.pinFrame, 0.006), 0, 0, 0.015));
        g.add(at(box(w - 0.07, h - 0.07, 0.005, m.fabric), 0, 0, 0.031));
        const pm = mat('tint', { map: posterTexture(poster++, false), roughness: 0.9 });
        g.add(at(new THREE.Mesh(new THREE.PlaneGeometry(0.3, 0.44), pm), 0.08, 0.18, 0.036));
        if (it.calendar) g.add(at(new THREE.Mesh(new THREE.PlaneGeometry(0.17, 0.32), mat('tint', { map: calendarTexture() })), 0.32, -0.2, 0.037));
      }); break;
      case 'tv': hang(it, (g, w, h) => {
        g.add(at(box(w, h, 0.05, m.bezel, 0.01), 0, 0, 0.06));
        g.add(at(new THREE.Mesh(new THREE.PlaneGeometry(w - 0.02, h - 0.02), m.screens.off), 0, 0, 0.0855));
        g.add(at(box(w * 0.4, h * 0.4, 0.035, m.deskBlack), 0, 0, 0.018));
      }); break;
      case 'thermostat': hang(it, (g, w, h) => { g.add(at(box(w, h, 0.025, m.paper, 0.006), 0, 0, 0.0125)); }); break;
      case 'switch': case 'outlet': hang(it, (g, w, h) => { g.add(at(box(w, h, 0.008, m.beige, 0.002), 0, 0, 0.004)); }); break;
      case 'glassboard': hang(it, (g, w, h) => {
        g.add(at(box(w, h, 0.01, glassMat, 0.004), 0, 0, 0.03));
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) g.add(at(cyl(0.012, 0.03, m.steel, 12).rotateX(Math.PI / 2), sx * (w / 2 - 0.05), sy * (h / 2 - 0.05), 0.02));
        g.add(at(box(w * 0.4, 0.02, 0.05, m.alu), 0, -h / 2 - 0.02, 0.04));
      }); break;
      case 'sidelight': hang(it, (g, w, h) => {
        g.add(at(box(w, h, 0.05, mat('doorFrame', { roughness: 0.6 }), 0.004), 0, 0, -0.005));
        g.add(at(new THREE.Mesh(new THREE.PlaneGeometry(w - 0.08, h - 0.1), m.blinds), 0, 0, 0.022));
      }); break;
    }
  }
  // The door leaf, closed, in the opening the kit cut for it.
  for (const d of layout.doors || []) {
    const it = { wall: d.wall, from: d.from + 0.03, to: d.to - 0.03, y: [0, (d.height || 2.13) - 0.02] };
    hang(it, (g, w, h) => {
      g.add(at(box(w, h, 0.045, m.door, 0.004), 0, 0, -0.01));
      // the lever on the latch side: hinges are on the `hinge` end
      const latch = (d.hinge === '+z' || d.hinge === '+x') ? -1 : 1;
      const lever = new THREE.Group();
      lever.add(at(cyl(0.028, 0.02, m.steel, 16).rotateX(Math.PI / 2), 0, 0, 0.02));
      lever.add(at(box(0.11, 0.018, 0.018, m.steel, 0.006), 0.05 * -latch, 0, 0.04));
      lever.position.set(latch * (w / 2 - 0.08) * (d.wall === 'east' ? 1 : 1), 1.0 - h / 2, 0);
      g.add(lever);
    });
  }
}

function buildCarpet() {
  const W = layout.floor.w, D = layout.floor.d;
  const mm = new THREE.MeshStandardMaterial({ roughness: 1 });
  onPaint(() => { if (mm.map) mm.map.dispose(); mm.map = carpetTexture(W, D, 0.42); mm.needsUpdate = true; });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(W, D), mm);
  m.rotation.x = -Math.PI / 2; m.position.set(W / 2, 0.002, D / 2); m.receiveShadow = true;
  scene.add(m);
}

function buildFurniture() {
  for (const f of layout.furniture || []) {
    if (f.type === 'desk') buildDesk(f);
    else if (f.type === 'chair') buildChair(f);
    else if (f.type === 'cabinet') buildCabinet(f);
    else if (f.type === 'table') buildTable(f);
    else if (f.type === 'robot') buildRobot(f);
  }
}

/* ================================================================ coupons */
/* The welded test pieces, built from /api/room/layout's `dims` (room_layout.py
 * owns every size). Each is built in its own frame with local +z towards its
 * FACE, the side the AMR inspects it from, so a lap joint's exposed edge and a
 * T's fillet always face the aisle. Beads are instanced, one colour each, so
 * the shared view can turn a defect's bead red. */
function buildCoupons() {
  const D = layout.dims, m = materials();
  const plate = mat('plate', { roughness: 0.45, metalness: 0.6 });
  const plateDark = mat('plateDark', { roughness: 0.5, metalness: 0.55 });
  const heat = mat('heat', { roughness: 0.4, metalness: 0.6 });
  const vblock = mat('vblock', { roughness: 0.6 });
  const beadMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, metalness: 0.4 });
  const boxBeads = [], boxOwner = [], cylBeads = [], cylOwner = [];
  const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 32);
  const toX = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(1, 0, 0));
  const q45 = s => new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), s * Math.PI / 4);
  for (const w of layout.welds) {
    const g = new THREE.Group(), sgn = w.face === '-z' ? -1 : 1;
    // local (x, y, z) to world, for the instanced beads: a turn of pi when
    // the coupon faces -z, which for an axis-x coupon flips x and z
    const wp = (x, y, z) => [w.at[0] + sgn * x, y, w.at[1] + sgn * z];
    if (w.type === 'butt') {
      const d = D.butt;
      for (const s of [-1, 1]) g.add(at(box(d.l, d.t, d.w, plate, 0.002), 0, d.t / 2, s * (d.w + d.gap) / 2));
      for (const s of [-1, 1]) g.add(at(box(d.l, 0.0008, 0.018, heat), 0, d.t + 0.0004, s * 0.016));
      boxBeads.push({ p: wp(0, d.t + 0.003, 0), s: [d.l - 0.01, 0.007, 0.016] }); boxOwner.push(w.id);
    } else if (w.type === 'fillet') {
      const d = D.fillet;
      g.add(at(box(d.l, d.t, d.base_w, plate, 0.002), 0, d.t / 2, 0));
      g.add(at(box(d.l, d.web_h, d.t, plateDark, 0.002), 0, d.t + d.web_h / 2, 0));
      for (const s of [-1, 1]) {
        boxBeads.push({ p: wp(0, d.t + 0.004, s * (d.t / 2 + 0.003)), s: [d.l - 0.01, 0.011, 0.011], q: q45(s) });
        boxOwner.push(w.id);
      }
    } else if (w.type === 'lap') {
      // The base plate straddles the weld line; the top plate lies BEHIND it
      // (away from the face), so the welded edge is the one the AMR sees.
      const d = D.lap;
      g.add(at(box(d.l, d.t, d.w, plate, 0.002), 0, d.t / 2, d.w / 2 - d.overlap));
      g.add(at(box(d.l, d.t, d.w, plateDark, 0.002), 0, d.t * 1.5, -d.w / 2));
      boxBeads.push({ p: wp(0, d.t + 0.004, 0.004), s: [d.l - 0.01, 0.011, 0.011], q: q45(1) }); boxOwner.push(w.id);
    } else if (w.type === 'pipe') {
      const d = D.pipe, r = d.od / 2, cy = d.block_h + r - 0.012;
      for (const s of [-1, 1]) {
        g.add(at(box(0.05, d.block_h, 0.12, vblock, 0.006), s * (d.l / 2 - 0.05), d.block_h / 2, 0));
        g.add(at(cyl(r, d.l / 2 - 0.006, plate, 32).rotateZ(Math.PI / 2), s * (d.l / 4 + 0.003), cy, 0));
      }
      g.add(at(cyl(r + 0.002, 0.05, heat, 32).rotateZ(Math.PI / 2), 0, cy, 0));
      cylBeads.push({ p: wp(0, cy, 0), q: toX, s: [r + 0.006, 0.02, r + 0.006] }); cylOwner.push(w.id);
    }
    g.position.set(w.at[0], 0, w.at[1]);
    g.rotation.y = sgn > 0 ? 0 : Math.PI;
    scene.add(shadow(g));
  }
  const inst = (list, geo) => {
    const mesh = new THREE.InstancedMesh(geo, beadMat, Math.max(1, list.length));
    const mt = new THREE.Matrix4(), v = new THREE.Vector3(), s = new THREE.Vector3(), q0 = new THREE.Quaternion();
    list.forEach((b, i) => mesh.setMatrixAt(i, mt.compose(v.set(...b.p), b.q || q0, s.set(...b.s))));
    mesh.count = list.length; mesh.castShadow = true; mesh.receiveShadow = true;
    mesh.instanceMatrix.needsUpdate = true; mesh.computeBoundingSphere();
    scene.add(mesh);
    return mesh;
  };
  const bb = inst(boxBeads, new THREE.BoxGeometry(1, 1, 1));
  boxOwner.forEach((wid, i) => V.addBead(wid, bb, i));
  const cb = inst(cylBeads, unitCyl);
  cylOwner.forEach((wid, i) => V.addBead(wid, cb, i));
}

/* ================================================================ the view */
/* The weld bay's inspection view at the room's scale: a ring a few cm round
 * each weld instead of a third of a metre, pins about a hand tall. The QR tag
 * lies just in front of the coupon, on the face the AMR inspects from. */
const HALF_DEPTH = { butt: 0.10, fillet: 0.08, lap: 0.07, pipe: 0.08 };
const V = weldView({
  sizes: { ringPad: 0.07, ringR: 0.025, ringT: 0.016, ringY: 0.011, pinPass: 0.13, pinFail: 0.19, pinLift: 0.02,
    haloPad: 0.07, haloW: 0.022, tag: 0.055, pulsePad: 0.05, pulseW: 0.02, pulseGrow: 1.6, flyY: 0.05, flyZoom: 2.8 },
  tagSpot: w => {
    const sgn = w.face === '-z' ? -1 : 1;
    return [w.at[0], w.at[1] + sgn * ((HALF_DEPTH[w.type] || 0.08) + 0.05), 0.010];
  },
});

/* ================================================================ boot */
start({
  what: 'room',
  layoutUrl: '/api/room/layout',
  eventsUrl: '/api/room/events',
  api: '/api/room',
  labels: '/labels?twin=room&pending=1&limit=24',
  resetText: 'Reset the demo? Every inspection from this session is cleared and the zones go back to where the previous shift left them.',
  prepare(lay) {
    V.index(lay);
    $('site').textContent = `${lay.name} · ${lay.site || ''} · ${(lay.zones || []).length} zones, ${lay.welds.length} welds`;
    document.title = `${lay.name} · Room Twin`;
  },
  build() { buildCarpet(); buildFurniture(); buildWallItems(); buildCoupons(); V.buildMarkers(); },
  ...V.spec,
  search: { ...V.spec.search, none: 'No weld, code, zone or defect matches' },
});
