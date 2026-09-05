/* js_splat.mjs - the gaussian splat viewer, checked by running the REAL
 * web/splat.js under node, in the SAME vm context as the real web/app.js.
 *
 * WHY THE SAME CONTEXT. The one thing this module must not do is grow a
 * second camera. app.js already owns the orbit basis, the projection and the
 * screen ray, and CLAUDE.md 13.7 item 4 is what a viewer with its own copy
 * looks like: a fan drawn at `i * 2pi / n`, entirely plausible on screen,
 * pointing where the robot never looked. So both files are loaded into one
 * context and the check is that a gaussian centre projected through the
 * splat renderer's view and proj lands on the SAME PIXEL app.js's own
 * `project` puts it on. That is a round trip against the matrix the point
 * shader is actually handed, not an assertion about algebra in isolation.
 *
 * The five kinds of claim here, and why each one needs its own check:
 *
 *   1  the PLY decodes to the same numbers python wrote. Two implementations
 *      of one binary format, in two languages, is this project's classic
 *      silently-wrong pairing.
 *   2  the covariance really is R S S^T R^T. Checked as a PROPERTY - the
 *      principal axes come back out as eigenvectors with the right
 *      eigenvalues - rather than against a second copy of the same formula.
 *   3  the screen-space covariance is the linearisation it claims to be.
 *      Checked twice, against finite differences of the real pixel
 *      projection and against a Monte Carlo of the actual projected cloud,
 *      because this is the one piece of maths the shader transcribes and the
 *      shader cannot be run here.
 *   4  the depth sort really is back to front, really is a permutation, and
 *      costs what the report says it costs.
 *   5  the failures are LOUD. No file, no WebGL2, a PLY that is not a splat
 *      file: each has to come back as a sentence naming which one it was.
 *
 *     node tests/js_splat.mjs <ply.bin> <pos.f64> <cov.f64> <rgba.u8>
 *                             <ascii.ply> <missing.ply> <truncated.ply>
 *
 * Prints JSON on stdout: {"checks": [[name, ok, detail], ...], "perf": {...}}
 */

import { readFileSync } from 'node:fs';
import { runInContext } from 'node:vm';
import { loadApp } from './js_stub_dom.mjs';

const [plyPath, posPath, covPath, rgbaPath, asciiPath, missingPath,
       truncPath] = process.argv.slice(2);

const checks = [];
const ck = (name, ok, detail = '') => checks.push([name, !!ok, String(detail)]);
const perf = {};
const out = (extra) => {
  console.log(JSON.stringify(Object.assign({ checks, perf }, extra || {})));
  process.exit(0);
};

/* -- load app.js, then splat.js beside it, in one context ---------------- */

const { t, sandbox, nodes } = loadApp(
  ['cam', 'camBasis', 'camMVP', 'project', 'm4LookAt', 'm4Perspective',
   'm4Mul', 'resize', 'clamp', 'WH: () => ({ W, H })']);

// splat.js needs a couple of globals the console stub does not carry, and
// they have to be absent-but-named rather than faked: no Worker here is the
// honest state of a node run, and the module has to fall back to sorting on
// the main thread and SAY that it did.
let Splat = null;
try {
  runInContext(readFileSync(new URL('../web/splat.js', import.meta.url), 'utf8'),
               sandbox, { filename: 'splat.js' });
  Splat = sandbox.Splat;
} catch (err) {
  ck('web/splat.js loads', false, `${err.name}: ${err.message}`);
  out({});
}
ck('web/splat.js loads beside app.js and exports its API',
   !!(Splat && Splat.create && Splat.parsePly && Splat.splatSort),
   Splat ? Object.keys(Splat).join(',') : 'nothing');

const abuf = (p) => {
  const b = readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};

/* -- 1. the PLY decodes to what python wrote ----------------------------- */

let data = null;
try {
  const t0 = Date.now();
  data = Splat.parsePly(abuf(plyPath));
  perf.parse_ms = Date.now() - t0;
} catch (err) {
  ck('the binary PLY parses', false, `${err.name}: ${err.message}`);
  out({});
}

const wantPos = new Float64Array(abuf(posPath));
const wantCov = new Float64Array(abuf(covPath));
const wantRgba = new Uint8Array(abuf(rgbaPath));

ck('the header count matches what python wrote',
   data.n === wantPos.length / 3, `${data.n} vs ${wantPos.length / 3}`);

/* The comparison is RELATIVE to the magnitude of the RECORD the entry belongs to, not to the
 * entry itself. A covariance off-diagonal passes through zero at every axis
 * aligned gaussian, and dividing by it turns a difference of nothing into an
 * enormous relative error while a genuinely wrong quaternion convention -
 * which moves the whole 3x3 - would be missed in the noise. */
function worstOf(got, want, group) {
  let worst = 0, at = -1;
  for (let g = 0; g * group < want.length; g++) {
    let mag = 0;
    for (let k = 0; k < group; k++) mag = Math.max(mag, Math.abs(want[g * group + k]));
    mag = Math.max(mag, 1e-30);
    for (let k = 0; k < group; k++) {
      const i = g * group + k;
      const d = Math.abs(got[i] - want[i]) / mag;
      if (d > worst) { worst = d; at = i; }
    }
  }
  return { worst, at };
}
{
  const r = worstOf(data.pos, wantPos, 3);
  ck('every gaussian CENTRE agrees with python', r.worst < 1e-6,
     `worst relative ${r.worst.toExponential(2)} at ${r.at}`);
}
{
  // The covariance is where the exp() on the scales and the quaternion
  // convention both live. A viewer that forgets the exp draws a room made of
  // dust and no geometric check on the centres would notice.
  const r = worstOf(data.cov, wantCov, 6);
  ck('every COVARIANCE agrees with python (so exp(scale) and rot_0=w hold)',
     r.worst < 1e-5, `worst relative ${r.worst.toExponential(2)} at ${r.at}`);
}
{
  let bad = -1;
  for (let i = 0; i < wantRgba.length; i++) {
    if (data.rgba[i] !== wantRgba[i]) { bad = i; break; }
  }
  ck('every COLOUR and OPACITY agrees with python (SH band 0, sigmoid)',
     bad < 0, bad < 0 ? '' : `byte ${bad}: js ${data.rgba[bad]} vs `
                             + `python ${wantRgba[bad]}`);
}
// Deliberately awkward fixture: extra properties before, between and after
// the ones that matter. A parser that assumes the reference property order
// passes on a clean file and decodes noise on a real one.
ck('the fixture really did carry unused properties to step over',
   data.header.props.length > Splat.REQUIRED.length,
   `${data.header.props.length} properties, ${Splat.REQUIRED.length} used`);

/* the ascii spelling of the same file must decode identically */
try {
  const asc = Splat.parsePly(abuf(asciiPath));
  let worst = 0;
  for (let i = 0; i < asc.pos.length; i++) {
    worst = Math.max(worst, Math.abs(asc.pos[i] - data.pos[i]));
  }
  ck('the ascii PLY decodes to the same centres as the binary one',
     asc.n === data.n && worst < 1e-4, `n ${asc.n}, worst ${worst}`);
} catch (err) {
  ck('the ascii PLY decodes to the same centres as the binary one', false,
     `${err.name}: ${err.message}`);
}

/* -- 5a. the refusals are loud and they NAME the fault -------------------- */

function refuses(name, path, wants) {
  try {
    Splat.parsePly(abuf(path));
    ck(name, false, 'it accepted the file');
  } catch (err) {
    ck(name, err.message.includes(wants), err.message.slice(0, 120));
  }
}
refuses('a PLY with no opacity property is refused BY NAME', missingPath,
        'opacity');
refuses('a TRUNCATED PLY is refused rather than decoding noise', truncPath,
        'truncated');
try {
  Splat.parsePlyHeader(new Uint8Array(64).buffer);
  ck('a file that is not a PLY at all is refused', false, 'it accepted it');
} catch (err) {
  ck('a file that is not a PLY at all is refused',
     err.message.includes('end_header'), err.message.slice(0, 120));
}

/* -- 2. the covariance is R S S^T R^T, checked as a property ------------- */
/*
 * Not against a second copy of the formula. Sigma = M M^T with M = R diag(s)
 * has, by construction, the ROTATED AXES as eigenvectors and the SQUARED
 * SCALES as eigenvalues. So rotate a basis vector by the same quaternion,
 * multiply it by Sigma, and the answer must be s_i^2 times the vector back.
 * A transposed R, a swapped quaternion order or a missing normalisation all
 * break that; none of them changes the trace, which is what a lazier check
 * would have looked at.
 */
function rotate(q, v) {
  const [w, x, y, z] = q;
  const n = Math.hypot(w, x, y, z);
  const W = w / n, X = x / n, Y = y / n, Z = z / n;
  return [
    (1 - 2 * (Y * Y + Z * Z)) * v[0] + 2 * (X * Y - W * Z) * v[1] + 2 * (X * Z + W * Y) * v[2],
    2 * (X * Y + W * Z) * v[0] + (1 - 2 * (X * X + Z * Z)) * v[1] + 2 * (Y * Z - W * X) * v[2],
    2 * (X * Z - W * Y) * v[0] + 2 * (Y * Z + W * X) * v[1] + (1 - 2 * (X * X + Y * Y)) * v[2],
  ];
}
function sigMul(c, v) {
  return [c[0] * v[0] + c[1] * v[1] + c[2] * v[2],
          c[1] * v[0] + c[3] * v[1] + c[4] * v[2],
          c[2] * v[0] + c[4] * v[1] + c[5] * v[2]];
}
{
  let worst = 0;
  const S = [0.031, 0.0072, 0.11];
  for (const q of [[1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5], [0.2, -0.7, 0.3, 0.61],
                   [0.9238, 0, 0.3827, 0], [-0.3, 0.4, -0.5, 0.7]]) {
    const c = Splat.covFromScaleRot(S[0], S[1], S[2], q[0], q[1], q[2], q[3],
                                    null, new Float64Array(6), 0);
    for (let i = 0; i < 3; i++) {
      const e = [0, 0, 0]; e[i] = 1;
      const ax = rotate(q, e);
      const got = sigMul(c, ax);
      const lam = S[i] * S[i];
      for (let k = 0; k < 3; k++) {
        worst = Math.max(worst, Math.abs(got[k] - lam * ax[k]) / lam);
      }
    }
  }
  ck('Sigma has the rotated axes as eigenvectors and s^2 as eigenvalues',
     worst < 1e-9, `worst relative ${worst.toExponential(2)}`);
}
{
  // The axis transform has to move the ELLIPSOID as well as the centre.
  // Rotating the centres alone stands the room up and leaves every gaussian
  // on its side, which reads as motion blur rather than as an axis bug.
  const A = Splat.AXES.yup_to_zup;
  const c0 = Splat.covFromScaleRot(0.05, 0.01, 0.02, 0.6, 0.1, -0.3, 0.73,
                                   null, new Float64Array(6), 0);
  const c1 = Splat.covFromScaleRot(0.05, 0.01, 0.02, 0.6, 0.1, -0.3, 0.73,
                                   A, new Float64Array(6), 0);
  // A Sigma A^T, done here the obvious slow way as the reference.
  const M = [[c0[0], c0[1], c0[2]], [c0[1], c0[3], c0[4]], [c0[2], c0[4], c0[5]]];
  const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) s += A[i * 3 + a] * M[a][b] * A[j * 3 + b];
      }
      R[i][j] = s;
    }
  }
  const wantC = [R[0][0], R[0][1], R[0][2], R[1][1], R[1][2], R[2][2]];
  let worst = 0;
  for (let i = 0; i < 6; i++) {
    worst = Math.max(worst, Math.abs(c1[i] - wantC[i]));
  }
  ck('an axis change rotates the COVARIANCE too, not just the centre',
     worst < 1e-12 && Math.abs(c1[0] - c0[0]) + Math.abs(c1[3] - c0[3]) > 1e-9,
     `worst ${worst.toExponential(2)}`);
}

/* -- 3. one camera, and the screen covariance is the real linearisation -- */

const W = 800, H = 600;          // NOT square: at 1:1 an aspect error cancels
for (const id of ['map-canvas', 'cloud-canvas', 'radar']) {
  nodes.get(id).getBoundingClientRect = () => ({ left: 0, top: 0,
                                                 width: W, height: H });
}
t.resize();
if (t.WH().W !== W || t.WH().H !== H) {
  ck('the harness set the canvas up', false, JSON.stringify(t.WH()));
  out({});
}

/* The recipe the integration note asks app.js to expose, spelled out here so
 * the test is checking the recipe rather than a private convenience. If this
 * ever stops matching camMVP, the console has two cameras. */
function viewProj() {
  const b = t.camBasis();
  const near = t.clamp(t.cam.dist * 0.01, 0.004, 1.0);
  const far = t.cam.dist * 20 + 200;
  return {
    view: t.m4LookAt(b.eye, [t.cam.tx, t.cam.ty, t.cam.tz], b.u),
    proj: t.m4Perspective(t.cam.fov, W / H, near, far),
    b,
  };
}

const viewer = Splat.create(nodes.get('cloud-canvas'));
{
  let worstMvp = 0, worstPx = 0;
  const POSES = [
    { dist: 8, yaw: -1.57, pitch: 0.62, roll: 0, tx: 0, ty: 0, tz: 0.45 },
    { dist: 2.5, yaw: 0.9, pitch: -0.4, roll: 0.7, tx: 1.5, ty: -2, tz: 1.1 },
    { dist: 40, yaw: 2.7, pitch: 1.5, roll: -2.2, tx: -3, ty: 4, tz: 0.2 },
    { dist: 0.3, yaw: 0.1, pitch: 0.05, roll: 0, tx: 0.2, ty: 0.2, tz: 0.6 },
  ];
  const PTS = [[1, 0.5, 0.3], [-2, 3, 1.2], [0.05, -0.05, 0.9], [6, -4, 2.1]];
  for (const p of POSES) {
    Object.assign(t.cam, p);
    const { view, proj, b } = viewProj();
    const mvp = t.camMVP();
    const r = viewer.checkMatrices(view, proj, mvp);
    worstMvp = Math.max(worstMvp, r.worst / Math.max(r.scale, 1e-6));
    const focal = 0.5 * H / Math.tan(t.cam.fov / 2);
    for (const q of PTS) {
      const s = t.project(mvp, q[0], q[1], q[2]);
      const g = Splat.projectCov2D(view, focal, [1e-6, 0, 0, 1e-6, 0, 1e-6],
                                   q[0], q[1], q[2]);
      if (!s && !g.ok) continue;
      if (!s || !g.ok) { worstPx = Infinity; continue; }
      worstPx = Math.max(worstPx, Math.abs((W / 2 + g.cx) - s.x),
                         Math.abs((H / 2 - g.cy) - s.y));
    }
  }
  // 2e-3 px is the same floor js_camera.mjs measured for a float32 round
  // trip through this matrix. A transpose, a sign or a missing aspect term
  // is tens to hundreds of pixels; the gap is five orders of magnitude.
  ck('proj * view is byte-for-byte the MVP app.js hands its point shader',
     worstMvp < 1e-6, `worst relative element ${worstMvp.toExponential(2)}`);
  ck('a gaussian centre lands on the SAME PIXEL as app.js project()',
     worstPx < 2e-3, `worst ${worstPx.toExponential(2)} px`);
}

/* The Jacobian, against finite differences of the real pixel projection.
 * This is the half of the maths that a sign slip does not break, it SHEARS,
 * and a sheared room reads as a bad reconstruction rather than a bad
 * renderer. */
function pixelOf(view, focal, x, y, z) {
  const vx = view[0] * x + view[4] * y + view[8] * z + view[12];
  const vy = view[1] * x + view[5] * y + view[9] * z + view[13];
  const vz = view[2] * x + view[6] * y + view[10] * z + view[14];
  return [focal * vx / -vz, focal * vy / -vz];
}
{
  Object.assign(t.cam, { dist: 6, yaw: -1.1, pitch: 0.5, roll: 0.3,
                         tx: 0.4, ty: -0.7, tz: 0.5 });
  const { view } = viewProj();
  const focal = 0.5 * H / Math.tan(t.cam.fov / 2);
  const p = [1.3, 0.6, 0.85];
  const h = 1e-4;
  // Numerical d(pixel)/d(world), then compared against the analytic
  // d(pixel)/d(view) composed with the view rotation, which is exactly the
  // T = J W the code builds.
  const Jn = [[0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < 3; k++) {
    const a = p.slice(), b = p.slice();
    a[k] += h; b[k] -= h;
    const pa = pixelOf(view, focal, a[0], a[1], a[2]);
    const pb = pixelOf(view, focal, b[0], b[1], b[2]);
    Jn[0][k] = (pa[0] - pb[0]) / (2 * h);
    Jn[1][k] = (pa[1] - pb[1]) / (2 * h);
  }
  /* The analytic T is not exposed on its own, so it is recovered from the
   * function under test: feeding it Sigma = e_k e_k^T gives
   * Sigma_2d = T e_k (T e_k)^T, whose entries are T[0][k]^2, T[0][k]T[1][k]
   * and T[1][k]^2. Signs come back from the cross term. That reads the real
   * code path rather than a private copy of it. */
  let worst = 0;
  for (let k = 0; k < 3; k++) {
    const cov = [0, 0, 0, 0, 0, 0];
    cov[[0, 3, 5][k]] = 1;
    const r = Splat.projectCov2D(view, focal, cov, p[0], p[1], p[2]);
    const a = r.cov[0] - Splat.LOWPASS_PX2;
    const c = r.cov[2] - Splat.LOWPASS_PX2;
    const b = r.cov[1];
    const t0 = Math.sign(Jn[0][k]) * Math.sqrt(Math.max(a, 0));
    const t1 = (t0 !== 0) ? b / t0 : Math.sign(Jn[1][k]) * Math.sqrt(Math.max(c, 0));
    const sc = Math.max(Math.abs(Jn[0][k]), Math.abs(Jn[1][k]), 1e-9);
    worst = Math.max(worst, Math.abs(t0 - Jn[0][k]) / sc,
                     Math.abs(t1 - Jn[1][k]) / sc);
  }
  ck('the projection Jacobian matches finite differences of the real pixel map',
     worst < 1e-5, `worst relative ${worst.toExponential(2)}`);
}

/* And the whole thing at once, against a Monte Carlo of the projected cloud.
 * This is the only check here that does not share a single line with the
 * code it is checking: draw points from the 3D gaussian, project each one
 * exactly, and take the empirical 2D covariance. */
{
  Object.assign(t.cam, { dist: 5, yaw: -1.9, pitch: 0.35, roll: -0.4,
                         tx: 0, ty: 0, tz: 0.5 });
  const { view } = viewProj();
  const focal = 0.5 * H / Math.tan(t.cam.fov / 2);
  const mu = [0.7, -0.4, 0.9];
  const S = [0.02, 0.006, 0.035];
  const q = [0.42, -0.31, 0.66, 0.53];
  const cov = Splat.covFromScaleRot(S[0], S[1], S[2], q[0], q[1], q[2], q[3],
                                    null, new Float64Array(6), 0);
  // M = R diag(s), rebuilt here so the sampler does not borrow the code
  // under test.
  const M = [];
  for (let i = 0; i < 3; i++) {
    const e = [0, 0, 0]; e[i] = 1;
    M.push(rotate(q, e).map((v) => v * S[i]));   // column i
  }
  let seed = 12345;
  const rnd = () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12))
                      * Math.cos(2 * Math.PI * rnd());
  const N = 400000;
  let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < N; i++) {
    const z0 = gauss(), z1 = gauss(), z2 = gauss();
    const x = mu[0] + M[0][0] * z0 + M[1][0] * z1 + M[2][0] * z2;
    const y = mu[1] + M[0][1] * z0 + M[1][1] * z1 + M[2][1] * z2;
    const z = mu[2] + M[0][2] * z0 + M[1][2] * z1 + M[2][2] * z2;
    const px = pixelOf(view, focal, x, y, z);
    sx += px[0]; sy += px[1];
    sxx += px[0] * px[0]; sxy += px[0] * px[1]; syy += px[1] * px[1];
  }
  const mx = sx / N, my = sy / N;
  const eA = sxx / N - mx * mx, eB = sxy / N - mx * my, eC = syy / N - my * my;
  const g = Splat.projectCov2D(view, focal, cov, mu[0], mu[1], mu[2]);
  const a = g.cov[0] - Splat.LOWPASS_PX2;
  const b = g.cov[1];
  const c = g.cov[2] - Splat.LOWPASS_PX2;
  const rel = Math.max(Math.abs(a - eA) / eA, Math.abs(c - eC) / eC,
                       Math.abs(b - eB) / Math.sqrt(eA * eC));
  // Sampling error at N = 400 000 is about sqrt(2/N) = 0.22% on a variance,
  // so 2% is nine sigma of noise and still four orders below any structural
  // mistake. The cross term is scaled by sqrt(aA*aC) because it can pass
  // through zero and a relative error on it would be meaningless there.
  ck('the screen-space covariance matches a Monte Carlo of the projected cloud',
     rel < 0.02, `worst relative ${(rel * 100).toFixed(2)}%`);
  perf.mc_rel = rel;
}

/* The low pass has to be exactly what stops a sub-pixel gaussian from
 * degenerating, and it has to be measurable, not merely present. */
{
  const { view } = viewProj();
  const focal = 0.5 * H / Math.tan(t.cam.fov / 2);
  const tiny = [1e-12, 0, 0, 1e-12, 0, 1e-12];
  const g = Splat.projectCov2D(view, focal, tiny, 0.7, -0.4, 0.9);
  const det = g.cov[0] * g.cov[2] - g.cov[1] * g.cov[1];
  ck('a gaussian far below one pixel still has an invertible screen conic',
     det > 0.05 && g.cov[0] >= Splat.LOWPASS_PX2 * 0.999,
     `det ${det.toExponential(3)}, diag ${g.cov[0].toExponential(3)}`);
}
{
  // Behind the eye must be refused, not projected to a mirrored ghost.
  const { view } = viewProj();
  const b = t.camBasis();
  const behind = [b.eye[0] - b.f[0], b.eye[1] - b.f[1], b.eye[2] - b.f[2]];
  const g = Splat.projectCov2D(view, 400, [1e-4, 0, 0, 1e-4, 0, 1e-4],
                               behind[0], behind[1], behind[2]);
  ck('a gaussian behind the camera is refused rather than mirrored',
     g.ok === false, `t = ${g.t}`);
}

/* -- 4. the sort ---------------------------------------------------------- */

function makeCloud(n, seed) {
  let s = seed;
  const rnd = () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
  const p = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) p[i] = (rnd() * 2 - 1) * 5;
  return p;
}
{
  const n = 20000;
  const pos = makeCloud(n, 7);
  const order = new Uint32Array(n);
  const keys = new Float64Array(n);
  const counts = new Uint32Array(Splat.SORT_BUCKETS);
  const d = [0.3, -0.8, 0.5];
  const L = Math.hypot(d[0], d[1], d[2]);
  Splat.splatSort(pos, n, d[0] / L, d[1] / L, d[2] / L, order, keys, counts);
  const seen = new Uint8Array(n);
  let dup = 0;
  for (let i = 0; i < n; i++) { if (seen[order[i]]++) dup++; }
  ck('the sort output is a permutation, every gaussian exactly once',
     dup === 0 && order.every((v) => v < n), `${dup} duplicates`);
  let inversions = 0, prev = Infinity;
  const depth = (i) => (pos[i * 3] * d[0] + pos[i * 3 + 1] * d[1]
                        + pos[i * 3 + 2] * d[2]) / L;
  for (let i = 0; i < n; i++) {
    const dd = depth(order[i]);
    if (dd > prev + 1e-3) inversions++;
    prev = dd;
  }
  // BACK TO FRONT is the whole point: draw a transparent surface the other
  // way round and the far wall composites in front of the near one, which
  // looks like a reconstruction artefact rather than like a renderer bug.
  ck('and it is FURTHEST FIRST, within one bucket width',
     inversions === 0, `${inversions} inversions`);
  // A degenerate cloud - one plane, every depth identical - must not divide
  // by zero or drop anything.
  const flat = new Float32Array(n * 3);
  Splat.splatSort(flat, n, 0, 0, 1, order, keys, counts);
  const seen2 = new Uint8Array(n);
  let dup2 = 0;
  for (let i = 0; i < n; i++) { if (seen2[order[i]]++) dup2++; }
  ck('a cloud with every gaussian at one depth still sorts to a permutation',
     dup2 === 0);
}
{
  // What it COSTS. Reported so the frame rate claim in the write up is a
  // measurement rather than an estimate.
  for (const n of [100000, 500000, 1000000]) {
    const pos = makeCloud(n, 11);
    const order = new Uint32Array(n);
    const keys = new Float64Array(n);
    const counts = new Uint32Array(Splat.SORT_BUCKETS);
    Splat.splatSort(pos, n, 0.5, 0.5, 0.7071, order, keys, counts);  // warm
    const reps = n > 600000 ? 5 : 10;
    const t0 = Date.now();
    for (let r = 0; r < reps; r++) {
      Splat.splatSort(pos, n, 0.5, 0.5, 0.7071, order, keys, counts);
    }
    perf['sort_ms_' + n] = (Date.now() - t0) / reps;
  }
  // A REGRESSION GUARD, NOT A FRAME BUDGET, and the distinction is the whole
  // point. This asserted 16.7 ms - one 60 Hz frame - on whatever box ran the
  // suite. That is the wrong machine: the sort runs in the OPERATOR'S
  // BROWSER, and the box running the tests is a dev Mac or the robot's Orin,
  // neither of which is drawing anything. Measured, the same correct code is
  // 5.9 ms on the Mac and 35.4 ms on the Orin, so the assertion failed on the
  // robot while defending nothing about the robot.
  //
  // What is worth defending is that the sort stays LINEAR. It is a counting
  // sort over quantised depth, O(n); the regression that matters is somebody
  // replacing it with a comparison sort, which in JS at 1M is several hundred
  // milliseconds. 150 ms sits above the slowest machine that runs this suite
  // (35.4 ms on the Orin, 4.2x of headroom) and far below that regression, so
  // it separates the two without being a claim about frame rate.
  ck('a million gaussian sort stays LINEAR, so nobody has quietly swapped the '
     + 'counting sort for a comparison sort',
     perf.sort_ms_1000000 < 150,
     `${perf.sort_ms_1000000.toFixed(1)} ms at 1M (Mac 5.9, Orin 35.4). `
     + 'The frame-rate claim belongs to the viewing browser, not to this box.');
}

/* -- 5b. no data and no WebGL2 both SAY so -------------------------------- */
{
  const v = Splat.create(nodes.get('cloud-canvas'));
  const s0 = v.status();
  ck('with no file loaded the viewer says so in words',
     /no splat reconstruction/i.test(s0.text) && !s0.ok, s0.text.slice(0, 80));
  // The stub canvas answers null for anything but '2d', which is exactly what
  // a browser without WebGL2 does.
  v.draw({ view: new Float32Array(16), proj: new Float32Array(16),
           fwd: [0, 0, -1], eye: [0, 0, 1], fov: 1, viewport: [W, H] });
  const s1 = v.status();
  ck('a browser with no WebGL2 is told which capability is missing',
     /webgl2/i.test(s1.text), s1.text.slice(0, 90));
  ck('and the point cloud view is named as still working, so it is not a '
     + 'dead end', /point cloud/i.test(s1.text), s1.text.slice(0, 90));
}

/* -- the GL path, against a recording WebGL2 stand-in --------------------- */
/*
 * A local fake rather than the shared one in js_stub_dom.mjs: that stub is
 * WebGL1 shaped and app.js depends on it staying that way. This one records
 * enough to answer the three questions that are invisible everywhere else -
 * is the instance count the gaussian count, does the per instance attribute
 * carry the SORTED ORDER, and is the blend the premultiplied "over" the
 * fragment shader is written for. A wrong blend does not fail, it renders a
 * room that is subtly too dark at every overlap.
 */
function fakeGL2() {
  const K = {
    ARRAY_BUFFER: 0x8892, DYNAMIC_DRAW: 0x88E8, TEXTURE_2D: 0x0DE1,
    FLOAT: 0x1406, UNSIGNED_BYTE: 0x1401, UNSIGNED_INT: 0x1405,
    RGBA: 0x1908, RG: 0x8227, RGBA8: 0x8058, RGBA32F: 0x8814, RG32F: 0x8230,
    TRIANGLE_STRIP: 0x0005, COLOR_BUFFER_BIT: 0x4000, BLEND: 0x0BE2,
    DEPTH_TEST: 0x0B71, ONE: 1, ONE_MINUS_SRC_ALPHA: 0x0303,
    VERTEX_SHADER: 0x8B31, FRAGMENT_SHADER: 0x8B30,
    COMPILE_STATUS: 0x8B81, LINK_STATUS: 0x8B82,
    TEXTURE0: 0x84C0, TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812F,
  };
  let bound = null;
  const g = Object.assign({}, K, {
    uniforms: {}, draws: [], blend: null, divisor: {}, ptr: {}, texes: [],
    shaders: [], enabled: {},
    getExtension() { return null; },
    createShader(kind) { const s = { kind, src: '' }; g.shaders.push(s); return s; },
    shaderSource(s, src) { s.src = src; },
    compileShader() {}, getShaderParameter() { return true; },
    getShaderInfoLog() { return ''; },
    createProgram() { return {}; }, attachShader() {},
    bindAttribLocation() {}, linkProgram() {},
    getProgramParameter() { return true; }, getProgramInfoLog() { return ''; },
    getUniformLocation(p, n) { return n; },
    createBuffer() { return { bytes: null }; },
    bindBuffer(t2, b) { bound = b; },
    bufferData(t2, arg) {
      bound.bytes = (typeof arg === 'number') ? new Uint8Array(arg)
                                              : new Uint8Array(arg.buffer.slice(0));
      bound.last = arg;
    },
    createTexture() { const x = { id: g.texes.length }; g.texes.push(x); return x; },
    bindTexture() {}, texParameteri() {}, activeTexture() {},
    texImage2D(t2, l, internal, w, h, b2, fmt, type, data) {
      g.texes[g.texes.length - 1].shape = [internal, w, h, data ? data.length : 0];
    },
    viewport() {}, clearColor() {}, clear() {}, useProgram() {},
    enable(c) { g.enabled[c] = true; }, disable(c) { g.enabled[c] = false; },
    blendFuncSeparate(a, b2, c2, d2) { g.blend = [a, b2, c2, d2]; },
    uniformMatrix4fv(l, tr, v) { g.uniforms[l] = Array.from(v); },
    uniform1f(l, v) { g.uniforms[l] = v; },
    uniform1i(l, v) { g.uniforms[l] = v; },
    uniform2f(l, a, b2) { g.uniforms[l] = [a, b2]; },
    enableVertexAttribArray() {},
    vertexAttribIPointer(i, size, type) { g.ptr[i] = { size, type, buf: bound }; },
    vertexAttribDivisor(i, d2) { g.divisor[i] = d2; },
    drawArraysInstanced(mode, first, count, inst) {
      g.draws.push({ mode, first, count, inst, order: bound && bound.last });
    },
  });
  return g;
}
{
  const canvas = Object.assign(nodes.get('cloud-canvas'), {});
  const gl = fakeGL2();
  canvas._gl = gl;
  canvas.width = W; canvas.height = H;
  const v = Splat.create(canvas);
  v.setData(data, { name: 'fixture.ply' });
  const s = v.status();
  ck('with a file loaded the viewer stops apologising', s.text === '' && s.ok,
     s.text);
  ck('and it says WHERE the sort runs, so a stutter can be explained',
     s.sortWhere === 'main thread', s.sortWhere);

  Object.assign(t.cam, { dist: 6, yaw: -1.2, pitch: 0.5, roll: 0,
                         tx: 0, ty: 0, tz: 0.5 });
  const { view, proj, b } = viewProj();
  const drew = v.draw({ view, proj, fwd: b.f, eye: b.eye, fov: t.cam.fov,
                        viewport: [W, H] });
  ck('one instanced quad per gaussian, four vertices each',
     drew === data.n && gl.draws.length === 1
     && gl.draws[0].count === 4 && gl.draws[0].inst === data.n
     && gl.draws[0].mode === gl.TRIANGLE_STRIP,
     JSON.stringify(gl.draws[0] && { c: gl.draws[0].count, i: gl.draws[0].inst }));
  ck('the per instance attribute is the index, with divisor 1',
     gl.divisor[0] === 1 && gl.ptr[0] && gl.ptr[0].size === 1
     && gl.ptr[0].type === gl.UNSIGNED_INT,
     JSON.stringify(gl.ptr[0] && { s: gl.ptr[0].size, t: gl.ptr[0].type }));
  {
    // The bytes that reached the GPU ARE the sorted order, back to front.
    const up = gl.draws[0].order;
    let ok = up && up.length === data.n;
    let inversions = 0;
    if (ok) {
      let prev = Infinity;
      for (let i = 0; i < up.length; i++) {
        const j = up[i];
        const dd = data.pos[j * 3] * b.f[0] + data.pos[j * 3 + 1] * b.f[1]
                 + data.pos[j * 3 + 2] * b.f[2];
        if (dd > prev + 1e-3) inversions++;
        prev = dd;
      }
    }
    ck('the index buffer uploaded to the GPU is the back-to-front order',
       ok && inversions === 0, `${inversions} inversions`);
  }
  ck('the blend is the premultiplied over the fragment shader writes for',
     gl.blend && gl.blend[0] === gl.ONE
     && gl.blend[1] === gl.ONE_MINUS_SRC_ALPHA, JSON.stringify(gl.blend));
  ck('depth testing is OFF, because sorted transparency does the ordering',
     gl.enabled[gl.DEPTH_TEST] === false, String(gl.enabled[gl.DEPTH_TEST]));
  {
    // The focal the shader gets has to be the one the fov implies, or every
    // splat is the wrong size by a constant and the room looks soft.
    const wantF = 0.5 * H / Math.tan(t.cam.fov / 2);
    ck('uFocal is 0.5 * viewport height / tan(fovy / 2)',
       Math.abs(gl.uniforms.uFocal - wantF) < 1e-6,
       `${gl.uniforms.uFocal} vs ${wantF}`);
    ck('uViewport is the drawing buffer, so the low pass is in real pixels',
       gl.uniforms.uViewport[0] === W && gl.uniforms.uViewport[1] === H,
       JSON.stringify(gl.uniforms.uViewport));
    ck('the view matrix reaching the shader is the one that was handed over',
       gl.uniforms.uView.every((x, i) => x === view[i]));
  }
  {
    // Four textures, and the position one has to be RGBA32F: a half float
    // position quantises a room at 5 m to about 5 mm, which is a visible
    // crawl as the camera moves.
    const pos = gl.texes[0];
    ck('the gaussian data lives in textures, positions at full float',
       gl.texes.length === 4 && pos.shape[0] === gl.RGBA32F
       && pos.shape[1] === Splat.TEX_W,
       JSON.stringify(gl.texes.map((x) => x.shape && x.shape[0])));
  }
  {
    // The ceiling has to reach the shader, because it is the control that
    // takes the roof off and an operator dragging a slider that does nothing
    // reads as a broken view.
    v.setCeil(1.25);
    v.draw({ view, proj, fwd: b.f, eye: b.eye, fov: t.cam.fov,
             viewport: [W, H] });
    ck('the ceiling slider reaches the shader', gl.uniforms.uCeil === 1.25,
       String(gl.uniforms.uCeil));
  }
  {
    // The shader source has to be GLSL ES 3.00 and has to use the index
    // attribute. This is a weak grep and is labelled as one: the GLSL cannot
    // be executed here, so what it buys is catching a shader that was edited
    // into something that could not compile at all.
    const vs = gl.shaders.find((x) => x.kind === gl.VERTEX_SHADER);
    ck('the vertex shader is GLSL ES 3.00 and reads the sorted index (grep)',
       vs && vs.src.startsWith('#version 300 es') && vs.src.includes('aIndex')
       && vs.src.includes('texelFetch'), vs ? vs.src.slice(0, 24) : 'none');
  }
  perf.n_fixture = data.n;
}

out({});
