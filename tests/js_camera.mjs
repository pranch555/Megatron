/* js_camera.mjs - the cloud view's camera and crop geometry, checked by
 * running the REAL web/app.js under node.
 *
 * WHY THIS EXISTS. The 3-D view carries two pieces of geometry that can be
 * wrong while looking entirely plausible:
 *
 *   1. the camera basis, which the projection matrix, the tap-to-goal ray and
 *      the crop planes all derive from. If they disagree, the overlays land
 *      somewhere the points are not - and a room of unlabelled points gives a
 *      person nothing to notice that against.
 *   2. the crop pyramid, which DELETES. A plane with the wrong sign does not
 *      draw wrongly, it removes the half of the room the operator meant to
 *      keep, and no undo brings a point back.
 *
 * So every check here is a ROUND TRIP against `project` - the same matrix the
 * GPU is handed - rather than an assertion about the algebra in isolation.
 * The one thing that cannot be checked this way is whether `project` itself
 * is right, and that is what the tank, the route and the points agreeing on
 * screen already demonstrates.
 *
 *     node tests/js_camera.mjs
 *
 * Prints JSON on stdout: {"ok": bool, "checks": [[name, ok, detail], ...]}
 */

import { loadApp } from './js_stub_dom.mjs';

const { t, nodes } = loadApp(['S', 'cam', 'camBasis', 'camMVP', 'project',
                              'screenRay', 'unprojectToFloor', 'cropPlanes',
                              'camPan', 'camZoom', 'resize', 'PITCH_TOP',
                              'CAM_DIST_MIN', 'CAM_DIST_MAX',
                              // W and H are top-level `let`s inside the vm and
                              // are NOT properties of its global object, so
                              // they cannot be poked from out here. Reading
                              // them through a closure is the difference
                              // between testing the real 800x600 arithmetic
                              // and testing a silent 1x1 canvas where every
                              // aspect-ratio error cancels itself out.
                              'setCropMode', 'setViewMode', 'cropActive',
                              'drawCrop', 'cropSetList', 'cropHint',
                              'WH: () => ({ W, H })']);

const checks = [];
const ok = (name, cond, detail = '') => checks.push([name, !!cond, String(detail)]);

// A NON-SQUARE canvas, deliberately: at 1:1 every aspect-ratio mistake
// cancels itself out and the round trips below pass on arithmetic that would
// smear a real 16:9 phone.
const W = 800, H = 600;
for (const id of ['map-canvas', 'cloud-canvas', 'radar']) {
  nodes.get(id).getBoundingClientRect = () => ({ left: 0, top: 0,
                                                 width: W, height: H });
}
t.resize();
if (t.WH().W !== W || t.WH().H !== H) {
  console.log(JSON.stringify({ ok: false, checks,
    reason: `resize() gave ${JSON.stringify(t.WH())}, wanted ${W}x${H}` }));
  process.exit(1);
}

// EVERY TOLERANCE BELOW IS 2e-3 PIXELS, and that is not slack: camMVP builds
// a Float32Array, so a round trip through it carries about 1e-4 px of
// rounding at these distances. Measured worst without any of these fixes in
// place: 1.2e-4 px. A sign error, a transposed matrix or a missing aspect
// term is tens to hundreds of pixels, so the gap between "float32" and
// "wrong" is five orders of magnitude wide.
const PX = 2e-3;

const cam = t.cam;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a) => Math.hypot(a[0], a[1], a[2]);

function setCam(o) { Object.assign(cam, o); }

/* -- 1. the basis is orthonormal EVERYWHERE, including over the top ------ */

const ANGLES = [-2.9, -1.6, -Math.PI / 2, -0.35, 0, 0.62, 1.4,
                Math.PI / 2, 1.9, 3.0];
let worstOrtho = 0;
for (const pitch of ANGLES) {
  for (const yaw of [-2.0, -Math.PI / 2, 0.4, 2.7]) {
    for (const roll of [0, 0.7, -2.2]) {
      setCam({ pitch, yaw, roll, dist: 6, tx: 1, ty: -2, tz: 0.4 });
      const b = t.camBasis();
      worstOrtho = Math.max(worstOrtho,
        Math.abs(len(b.f) - 1), Math.abs(len(b.r) - 1), Math.abs(len(b.u) - 1),
        Math.abs(dot(b.f, b.r)), Math.abs(dot(b.f, b.u)), Math.abs(dot(b.r, b.u)));
    }
  }
}
// The OLD camera stopped at 89 degrees of pitch because its up vector
// degenerated at 90. pi/2 and 1.9 rad are in the sweep above on purpose.
ok('the camera basis stays orthonormal at every pitch, including straight ' +
   'down and over the top', worstOrtho < 1e-9, `worst ${worstOrtho}`);

/* -- 2. screenRay and project are each other's inverse ------------------ */

let worstRT = 0;
for (const pitch of [-1.2, 0.0, 0.62, Math.PI / 2, 2.4]) {
  setCam({ pitch, yaw: -1.1, roll: 0.5, dist: 7, tx: 0.5, ty: 0.5, tz: 0.3 });
  const b = t.camBasis();
  const mvp = t.camMVP();
  for (const [sx, sy] of [[10, 10], [400, 300], [790, 590], [123, 456]]) {
    const d = t.screenRay(b, sx, sy);
    // Any positive multiple of the ray is the same pixel; 3 m out is a room.
    const p = [b.eye[0] + 3 * d[0], b.eye[1] + 3 * d[1], b.eye[2] + 3 * d[2]];
    const s = t.project(mvp, p[0], p[1], p[2]);
    if (!s) { worstRT = Infinity; break; }
    worstRT = Math.max(worstRT, Math.hypot(s.x - sx, s.y - sy));
  }
}
ok('a ray cast from a pixel projects back to that pixel', worstRT < PX,
   `worst ${worstRT} px`);

/* -- 3. Top is the 2-D map's orientation -------------------------------- */

setCam({ pitch: t.PITCH_TOP, yaw: -Math.PI / 2, roll: 0, dist: 8,
         tx: 0, ty: 0, tz: 0 });
{
  const mvp = t.camMVP();
  const o = t.project(mvp, 0, 0, 0);
  const px = t.project(mvp, 1, 0, 0);
  const py = t.project(mvp, 0, 1, 0);
  // Straight down USED TO BE unreachable - PITCH_MAX was 89 degrees because
  // the up vector degenerated at 90 - so this is the preset that proves the
  // rebuilt basis: +x to the right, +y UP the screen, same as the 2-D map.
  ok('Top looks straight down with x right and y up, as the 2-D map does',
     px.x > o.x + 10 && Math.abs(px.y - o.y) < PX
     && py.y < o.y - 10 && Math.abs(py.x - o.x) < PX,
     `o ${o.x.toFixed(1)},${o.y.toFixed(1)} x ${px.x.toFixed(1)},${px.y.toFixed(1)} `
     + `y ${py.x.toFixed(1)},${py.y.toFixed(1)}`);
}

/* -- 4. a pan keeps the world under the finger -------------------------- */

let worstPan = 0;
for (const pitch of [0.05, 0.62, 1.3, t.PITCH_TOP, 2.2]) {
  setCam({ pitch, yaw: 0.3, roll: 0.2, dist: 5, tx: 0, ty: 0, tz: 0.5,
           follow: true });
  const b0 = t.camBasis();
  const mvp0 = t.camMVP();
  const sx = 300, sy = 200, dx = 90, dy = -60;
  const d = t.screenRay(b0, sx, sy);
  // A point on the TARGET plane, which is where camPan's metres-per-pixel is
  // exact - anywhere else parallax is real and is not an error.
  const p = [b0.eye[0] + cam.dist * d[0], b0.eye[1] + cam.dist * d[1],
             b0.eye[2] + cam.dist * d[2]];
  t.camPan({ tx0: cam.tx, ty0: cam.ty, tz0: cam.tz }, dx, dy);
  const s = t.project(t.camMVP(), p[0], p[1], p[2]);
  worstPan = Math.max(worstPan, Math.hypot(s.x - (sx + dx), s.y - (sy + dy)));
  // Panning is what turns "keep the tank centred" off - the target IS the
  // tank while follow is on, so a moved target and a checked box are a lie.
  if (cam.follow) worstPan = Infinity;
}
ok('a drag moves the point under the finger with it, at every pitch and with '
   + 'roll on', worstPan < PX, `worst ${worstPan} px`);

/* -- 5. wheel zoom keeps the point under the cursor --------------------- */

let worstZoom = 0;
for (const pitch of [0.1, 0.62, t.PITCH_TOP]) {
  setCam({ pitch, yaw: -1.4, roll: 0, dist: 9, tx: 2, ty: 1, tz: 0.4,
           follow: false });
  const b0 = t.camBasis();
  const sx = 620, sy = 140;
  const d = t.screenRay(b0, sx, sy);
  const p = [b0.eye[0] + cam.dist * d[0], b0.eye[1] + cam.dist * d[1],
             b0.eye[2] + cam.dist * d[2]];
  t.camZoom(1 / 1.15, sx, sy);
  const s = t.project(t.camMVP(), p[0], p[1], p[2]);
  worstZoom = Math.max(worstZoom, Math.hypot(s.x - sx, s.y - sy));
}
ok('zooming at the cursor keeps that point under the cursor', worstZoom < PX,
   `worst ${worstZoom} px`);

// While follow is on the target IS the tank, so there is nothing to anchor to
// and zoom must NOT slide the target off it.
setCam({ pitch: 0.6, yaw: -1.0, roll: 0, dist: 6, tx: 3, ty: -1, tz: 0.4,
         follow: true });
t.camZoom(1 / 1.15, 700, 90);
ok('but it does not slide the target while the tank is being followed',
   cam.tx === 3 && cam.ty === -1 && cam.tz === 0.4 && cam.dist < 6,
   `${cam.tx},${cam.ty},${cam.tz} dist ${cam.dist}`);

// The limits are wide, not absent: a zero or negative distance is a
// degenerate camera, not a free one.
setCam({ dist: 1, follow: true });
t.camZoom(1e-9, null, null);
ok('zoom bottoms out at a positive distance rather than at zero',
   cam.dist === t.CAM_DIST_MIN && cam.dist > 0, String(cam.dist));
t.camZoom(1e9, null, null);
ok('and tops out rather than running away', cam.dist === t.CAM_DIST_MAX,
   String(cam.dist));

/* -- 6. THE CROP PYRAMID ------------------------------------------------ */

const inside = (planes, p) =>
  planes.every((pl) => pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] <= 0);

let boxBad = null, boxTested = 0;
for (const pitch of [0.2, 0.62, 1.2, t.PITCH_TOP]) {
  for (const roll of [0, 1.1, -2.5]) {
    setCam({ pitch, yaw: -1.7, roll, dist: 8, tx: 0.4, ty: -0.7, tz: 0.35,
             follow: false });
    const rect = { x0: 180, y0: 120, x1: 470, y1: 380 };
    const planes = t.cropPlanes(rect);
    if (!planes) { boxBad = `no planes at pitch ${pitch} roll ${roll}`; break; }
    if (planes.length !== 5) { boxBad = `${planes.length} planes, want 5`; break; }
    const mvp = t.camMVP();
    // THE ROUND TRIP. Whether a point is in the volume must agree with
    // whether it lands in the rectangle on screen, because that is the only
    // thing the operator can see and therefore the only thing they consent
    // to. A margin of 1 px keeps points exactly on the boundary out of it -
    // those genuinely may fall either way.
    for (let i = 0; i < 4000; i++) {
      const p = [(i * 7919 % 1000) / 100 - 5,
                 (i * 6271 % 1000) / 100 - 5,
                 (i * 3733 % 400) / 100 - 1];
      const s = t.project(mvp, p[0], p[1], p[2]);
      const inVol = inside(planes, p);
      const M = 1.0;
      const inRectSure = s && s.x > rect.x0 + M && s.x < rect.x1 - M
                         && s.y > rect.y0 + M && s.y < rect.y1 - M;
      const outRectSure = !s || s.x < rect.x0 - M || s.x > rect.x1 + M
                          || s.y < rect.y0 - M || s.y > rect.y1 + M;
      if (inRectSure && !inVol) {
        boxBad = `pitch ${pitch} roll ${roll}: ${p} is in the box on screen `
                 + `but outside the cut volume`;
        break;
      }
      if (outRectSure && inVol) {
        boxBad = `pitch ${pitch} roll ${roll}: ${p} is outside the box on `
                 + `screen but inside the cut volume`;
        break;
      }
      boxTested++;
    }
    if (boxBad) break;
  }
  if (boxBad) break;
}
ok('the crop volume holds exactly what the rectangle covers on screen, at '
   + 'every camera angle and with roll on', !boxBad, boxBad || `${boxTested} points`);

/* THE MIRROR. The worry is a cut of the doorway in front also deleting a
 * wedge of the room behind the camera, and it is worth pinning that it cannot
 * happen: an intersection of half-spaces is CONVEX, and a convex cone cannot
 * hold both a direction and its opposite. So the four side planes exclude the
 * mirror on their own and the near plane is redundant - which is exactly what
 * app.js's comment claims, and a claim about geometry in prose is worth
 * nothing until something runs it. */
setCam({ pitch: 0.5, yaw: 0.0, roll: 0, dist: 6, tx: 0, ty: 0, tz: 0.3,
         follow: false });
{
  const rect = { x0: 260, y0: 200, x1: 420, y1: 340 };
  const planes = t.cropPlanes(rect);
  const b = t.camBasis();
  const d = t.screenRay(b, (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2);
  const fwd = [b.eye[0] + 4 * d[0], b.eye[1] + 4 * d[1], b.eye[2] + 4 * d[2]];
  const mirror = [b.eye[0] - 4 * d[0], b.eye[1] - 4 * d[1], b.eye[2] - 4 * d[2]];
  ok('a point inside the box in front of the camera is in the cut volume',
     inside(planes, fwd), String(fwd));
  ok('and its mirror behind the camera is not in the volume',
     !inside(planes, mirror), String(mirror));
  const first4 = planes.slice(0, 4);
  ok('and the four side planes exclude it on their own: the volume is convex, '
     + 'so the near plane is belt and braces rather than load-bearing',
     !inside(first4, mirror) && inside(first4, fwd),
     `mirror in4 ${inside(first4, mirror)}, fwd in4 ${inside(first4, fwd)}`);
}

// A slip is not a selection.
ok('a rectangle too small to be deliberate yields no cut',
   t.cropPlanes({ x0: 100, y0: 100, x1: 104, y1: 180 }) === null);
ok('and a zero-area one yields no cut',
   t.cropPlanes({ x0: 100, y0: 100, x1: 100, y1: 100 }) === null);

// Dragged in any direction, the same rectangle.
{
  setCam({ pitch: 0.7, yaw: -1.2, roll: 0.3, dist: 5, tx: 0, ty: 0, tz: 0.2 });
  const a = t.cropPlanes({ x0: 200, y0: 150, x1: 500, y1: 400 });
  const b2 = t.cropPlanes({ x0: 500, y0: 400, x1: 200, y1: 150 });
  let same = a.length === b2.length;
  for (let i = 0; i < a.length && same; i++) {
    for (let j = 0; j < 4; j++) same = same && Math.abs(a[i][j] - b2[i][j]) < 1e-12;
  }
  ok('dragging up-left gives the same cut as dragging down-right', same);
}

/* -- 7. tap-to-goal survives the camera going anywhere ------------------ */

setCam({ pitch: t.PITCH_TOP, yaw: -Math.PI / 2, roll: 0, dist: 8,
         tx: 1.5, ty: -0.5, tz: 0.4, follow: false });
{
  const hit = t.unprojectToFloor(W / 2, H / 2);
  ok('a tap at the centre looking straight down lands on the target',
     hit && Math.abs(hit.x - 1.5) < 1e-6 && Math.abs(hit.y + 0.5) < 1e-6,
     JSON.stringify(hit));
}
// Tapping the sky. A ray that never reaches z = 0 is not a goal, and with the
// pitch unclamped the camera reaches plenty of places where the upper half of
// the screen is sky.
setCam({ pitch: 0.05, yaw: 0.2, roll: 0, dist: 4, tx: 0, ty: 0, tz: 1.0 });
ok('a tap above the horizon is a miss, not a goal',
   t.unprojectToFloor(W / 2, 20) === null, JSON.stringify(t.unprojectToFloor(W / 2, 20)));
// From UNDER the floor, looking up, the same tap hits its underside - which
// is a real point on z = 0 and is treated as one. Recorded rather than
// asserted away: it is what an unconstrained camera means.
setCam({ pitch: -1.2, yaw: 0.2, roll: 0, dist: 4, tx: 2, ty: -1, tz: 0.0 });
{
  const h = t.unprojectToFloor(W / 2, H / 2);
  ok('and from under the floor a tap still lands on the floor, from below',
     h && Math.abs(h.x - 2) < PX && Math.abs(h.y + 1) < PX, JSON.stringify(h));
}

/* -- 8. the crop MODE, and that leaving the view leaves the mode --------- */

t.setCropMode(true);
ok('turning cropping on opens the 3-D view, because a box on the 2-D map has '
   + 'no pyramid in it', t.cropActive() && t.S.viewMode === 'cloud',
   `${t.S.viewMode}, active ${t.cropActive()}`);
t.setViewMode('map');
ok('and leaving the view leaves the mode, rather than arming a drag that '
   + 'would resolve against the wrong projection',
   !t.S.crop.on && t.S.crop.rect === null && t.S.crop.pending === null,
   JSON.stringify({ on: t.S.crop.on, rect: t.S.crop.rect }));

// The cut list is the ROBOT's. Drawing must survive an entry with no box -
// a cut that removed nothing has nothing to draw a box around.
t.setCropMode(true);
t.cropSetList([{ removed: 12, box: [0, 0, 0, 1, 1, 1] }, { removed: 0, box: null }]);
let drewOk = true;
try { t.drawCrop(); } catch (err) { drewOk = false; ok('drawCrop threw', false, String(err)); }
ok('the crop overlay draws a cut that removed nothing without throwing',
   drewOk && t.S.crop.list.length === 2);
t.setCropMode(false);

/* -- 9. the planes python will be handed, for the cross-language check --- */

setCam({ pitch: 0.8, yaw: -1.3, roll: 0.4, dist: 7, tx: 0.6, ty: -0.4,
         tz: 0.3, follow: false });
const xrect = { x0: 210, y0: 160, x1: 540, y1: 430 };
const xplanes = t.cropPlanes(xrect);
const xmvp = t.camMVP();
const xpts = [], xwant = [];
for (let i = 0; i < 900; i++) {
  const p = [(i * 7919 % 1200) / 100 - 6,
             (i * 6271 % 1200) / 100 - 6,
             (i * 3733 % 500) / 100 - 1];
  const sp = t.project(xmvp, p[0], p[1], p[2]);
  const M = 1.0;
  const sure = sp && ((sp.x > xrect.x0 + M && sp.x < xrect.x1 - M
                       && sp.y > xrect.y0 + M && sp.y < xrect.y1 - M) ? 1
                      : ((sp.x < xrect.x0 - M || sp.x > xrect.x1 + M
                          || sp.y < xrect.y0 - M || sp.y > xrect.y1 + M) ? 0 : -1));
  const v = sp ? sure : 0;              // behind the camera: outside
  if (v < 0) continue;                  // within a pixel of the edge: skip
  xpts.push(p);
  xwant.push(v);
}

const bad = checks.filter((c) => !c[1]);
console.log(JSON.stringify({ ok: bad.length === 0, checks,
                             cross: { planes: xplanes, points: xpts,
                                      inside: xwant } }));
process.exit(bad.length ? 1 : 0);
