/* js_cloud.mjs - the vox16c cloud codec, the colour blend and the DELETIONS,
 * checked by running the real web/app.js under node.
 *
 * WHY THIS IS SEPARATE FROM js_harness.mjs. That file asks one question - do
 * two implementations of one binary format agree - and it exits on the first
 * disagreement, which is right for a codec. This file asks three different
 * questions and it is worth knowing which of them failed:
 *
 *   1  does the rgba block decode, and does a confidence of ZERO leave the
 *      voxel on the height ramp. That is the difference between an unseen
 *      wall drawn in ramp colours and an unseen wall drawn in BLACK, which
 *      looks like a hole in the room rather than like a voxel with no colour.
 *   2  does a retired slot actually stop being drawn. The protocol stopped
 *      being append-only, so this is new and there is nothing else in the
 *      stack that would notice a dead voxel still on screen: it looks exactly
 *      like a live one.
 *   3  does an OLD robot - plain vox16, no colour, no deletions - still
 *      render, rather than taking the page down.
 *
 * The claims in (1) and (2) live in GPU memory, not in a variable, so this
 * harness runs app.js against the recording WebGL stand-in in js_stub_dom.mjs
 * and reads the bytes back out of the buffers. A slot offset that is one
 * voxel out fails here; on a real GPU it would be one stray point in a room.
 *
 *     node tests/js_cloud.mjs <c.bin> <c_xyz.bin> <c_rgba.bin>
 *                             <dead.bin> <old.bin> <built.bin> <resend.bin>
 *                             <wire.bin>
 *
 * Prints JSON on stdout: {"checks": [[name, ok, detail], ...], ...}
 */

import { readFileSync } from 'node:fs';
import { loadApp } from './js_stub_dom.mjs';

const [cPath, xyzPath, rgbaPath, deadPath, oldPath, builtPath, resendPath,
       wirePath] = process.argv.slice(2);

const checks = [];
const ck = (name, ok, detail = '') => checks.push([name, !!ok, String(detail)]);
const out = (extra) => {
  console.log(JSON.stringify(Object.assign({ checks }, extra || {})));
  process.exit(0);
};

const EXPORTS = ['onMapFrame', 'S', 'cam', 'decodeVox16', 'decodeVoxRGBA',
                 'deadRuns', 'glKillSlots', 'glBufs', 'DEAD_Z',
                 'CLOUD_VS', 'CLOUD_FS', 'drawCloudGL', 'paintCloudColour',
                 'cloudLiveCount', 'setCloudSource', 'curCloud',
                 'updateCloudLive', 'noteCloudStat', 'CLOUD_COLOUR_MODES'];

function abuf(path) {
  const b = readFileSync(path);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

function headerOf(path) {
  const b = readFileSync(path);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const hlen = dv.getUint32(4, true);
  return JSON.parse(new TextDecoder().decode(
    new Uint8Array(b.buffer, b.byteOffset + 8, hlen)));
}

try {
  const { t, sandbox, nodes } = loadApp(EXPORTS, { gl: true });
  const S = t.S;

  const wantXyz = new Float64Array(abuf(xyzPath));
  const wantRgba = new Uint8Array(abuf(rgbaPath));
  const h1 = headerOf(cPath);

  /* -- 1. the vox16c frame ------------------------------------------------ */
  t.onMapFrame(abuf(cPath));
  const c = S.cloud;
  ck('a vox16c frame lands in the cloud layer', !!c && c.n === h1.count,
     c ? `n=${c.n} of ${h1.count}` : 'nothing decoded');
  if (!c) out({});
  ck('and it is tagged with the encoding it arrived in', c.encoding === 'vox16c',
     c.encoding);

  let worst = 0, at = -1;
  for (let i = 0; i < wantXyz.length; i++) {
    const d = Math.abs(c.last[i] - wantXyz[i]);
    if (d > worst) { worst = d; at = i; }
  }
  ck('the xyz block decodes to the same metres python wrote', worst < 1e-4,
     `worst ${worst} m at ${at}`);

  let badCol = -1;
  for (let i = 0; i < wantRgba.length; i++) {
    if (c.lastCol[i] !== wantRgba[i]) { badCol = i; break; }
  }
  ck('the rgba block decodes byte for byte', c.lastCol
     && c.lastCol.length === wantRgba.length && badCol < 0,
     badCol >= 0 ? `byte ${badCol}: js ${c.lastCol[badCol]} vs python `
                   + `${wantRgba[badCol]}` : `${wantRgba.length} bytes`);

  let nConf = 0, nZero = 0;
  for (let i = 3; i < wantRgba.length; i += 4) {
    if (wantRgba[i]) nConf++; else nZero++;
  }
  ck('the fixture has voxels on BOTH sides of the confidence gate',
     nConf > 0 && nZero > 0, `${nConf} coloured, ${nZero} at confidence 0`);
  ck('and the console counts the coloured ones', c.coloured === nConf,
     `${c.coloured} vs ${nConf}`);

  /* -- 2. what actually reached the GPU ----------------------------------- */
  const bufs = t.glBufs.live;
  ck('the live source got a position and a colour buffer',
     !!bufs && !!bufs.pos.bytes && !!bufs.col.bytes);
  const pos = new Float32Array(bufs.pos.bytes.buffer,
                               bufs.pos.bytes.byteOffset, h1.count * 3);
  let gpuWorst = 0;
  for (let i = 0; i < h1.count * 3; i++) {
    gpuWorst = Math.max(gpuWorst, Math.abs(pos[i] - wantXyz[i]));
  }
  ck('the positions uploaded are the positions decoded', gpuWorst < 1e-4,
     `worst ${gpuWorst} m`);

  const gcol = bufs.col.bytes;
  let gpuColBad = -1;
  for (let i = 0; i < wantRgba.length; i++) {
    if (gcol[i] !== wantRgba[i]) { gpuColBad = i; break; }
  }
  ck('the colours uploaded are the colours decoded', gpuColBad < 0,
     gpuColBad >= 0 ? `byte ${gpuColBad}` : '');

  // THE FALLBACK, at the only place it is a fact rather than an intention:
  // the alpha byte in GPU memory for a voxel no camera has seen.
  let zeroSlot = -1;
  for (let v = 0; v < h1.count; v++) {
    if (wantRgba[v * 4 + 3] === 0) { zeroSlot = v; break; }
  }
  ck('an unseen voxel reaches the GPU with confidence 0, not with a colour',
     zeroSlot >= 0 && gcol[zeroSlot * 4 + 3] === 0,
     zeroSlot >= 0 ? `slot ${zeroSlot} alpha ${gcol[zeroSlot * 4 + 3]}` : 'none');
  // ...and the shader multiplies the true-colour mix by that confidence, so
  // zero means the ramp. This half is a SOURCE check and not a rendered one:
  // there is no GL in node to rasterise with, and saying so is better than
  // implying the pixel was measured.
  ck('and the fragment shader blends true colour BY that confidence',
     /mix\(\s*base\s*,\s*vCol\s*,\s*uTrue\s*\*\s*vConf\s*\)/.test(t.CLOUD_FS),
     'source check, not a rendered pixel');

  /* -- 3. the height ramp / camera / flat toggle -------------------------- */
  t.drawCloudGL(new Float32Array(16));
  const gl = nodes.get('cloud-canvas')._gl;
  ck('the colour attribute is uploaded NORMALISED, so 255 reads as 1.0',
     sandboxAttrNorm(sandbox), JSON.stringify(gl.attribs.ptr1 ? {
       size: gl.attribs.ptr1.size, norm: gl.attribs.ptr1.norm } : null));
  ck('the ramp is the default and true colour is off', gl.uniforms.uTrue === 0,
     String(gl.uniforms.uTrue));
  t.paintCloudColour('camera');
  t.drawCloudGL(new Float32Array(16));
  ck('switching to camera colour turns it on', gl.uniforms.uTrue === 1,
     String(gl.uniforms.uTrue));
  t.paintCloudColour('flat');
  t.drawCloudGL(new Float32Array(16));
  ck('and flat is still its own mode',
     gl.uniforms.uFlat === 1 && gl.uniforms.uTrue === 0,
     `flat ${gl.uniforms.uFlat} true ${gl.uniforms.uTrue}`);
  t.paintCloudColour('height');

  /* -- 4. DELETIONS ------------------------------------------------------- */
  ck('coalescing turns contiguous deaths into runs',
     JSON.stringify(t.deadRuns([7, 5, 6, 20, 21, 100, 5]))
       === JSON.stringify([[5, 3], [20, 2], [100, 1]]),
     JSON.stringify(t.deadRuns([7, 5, 6, 20, 21, 100, 5])));

  const h2 = headerOf(deadPath);
  const nBefore = c.n;
  t.onMapFrame(abuf(deadPath));
  ck('the delete frame stayed in the same epoch', S.cloud === c,
     `epoch ${S.cloud.epoch}`);
  ck('and it appended its new voxels', c.n === h2.base + h2.count,
     `${c.n} vs ${h2.base + h2.count}`);
  ck('every retired slot is recorded once', c.deadN === h2.dead.length,
     `${c.deadN} of ${h2.dead.length}`);

  const pos2 = new Float32Array(bufs.pos.bytes.buffer,
                                bufs.pos.bytes.byteOffset, c.n * 3);
  let alive = 0, wrong = -1;
  for (let i = 0; i < h2.dead.length; i++) {
    const s = h2.dead[i];
    if (!(pos2[s * 3] >= t.DEAD_Z && pos2[s * 3 + 1] >= t.DEAD_Z
          && pos2[s * 3 + 2] >= t.DEAD_Z)) { wrong = s; break; }
  }
  ck('A DEAD SLOT STOPS BEING DRAWN: the sentinel is in its position',
     wrong < 0, wrong >= 0 ? `slot ${wrong} still holds ${pos2[wrong * 3 + 2]}` : '');

  const deadSet = new Set(h2.dead);
  let survivor = -1;
  for (let s = 0; s < c.n; s++) {
    if (deadSet.has(s)) continue;
    alive++;
    if (pos2[s * 3 + 2] >= t.DEAD_Z && survivor < 0) survivor = s;
  }
  ck('and nothing else was killed with it', survivor < 0,
     survivor >= 0 ? `slot ${survivor} was not in the dead list` : `${alive} alive`);

  ck('the vertex shader discards the sentinel before it can be drawn',
     /aPos\.z\s*>=\s*uDead/.test(t.CLOUD_VS)
       && gl.uniforms.uDead === t.DEAD_Z,
     `uDead ${gl.uniforms.uDead}`);
  // The sentinel has to be out of reach of any coordinate the wire can carry.
  // int16 indices at this resolution top out four orders of magnitude below.
  ck('and no decodable coordinate can reach it',
     t.DEAD_Z > 32768 * h1.res * 1000, `res ${h1.res} m`);

  ck('the point count on screen drops by what died',
     t.cloudLiveCount(c) === c.n - h2.dead.length,
     `${t.cloudLiveCount(c)} vs ${c.n - h2.dead.length}`);
  ck('a repeated delete list is idempotent',
     (() => { const was = c.deadN; t.onMapFrame(abuf(deadPath));
              return c.deadN === was; })(),
     `deadN ${c.deadN}`);
  // THE RESURRECTION CASE, and it is the one that would have shipped. A slot
  // can be retired before this client's add cursor has reached it, and the
  // add stream still walks over that slot afterwards - writing its position
  // straight back over the sentinel. Re-send the early slots after the deaths
  // and the dead ones must stay dead.
  t.onMapFrame(abuf(resendPath));
  ck('a re-sent add does not resurrect a slot that has since died',
     (() => {
       const p = new Float32Array(bufs.pos.bytes.buffer,
                                  bufs.pos.bytes.byteOffset, c.n * 3);
       return h2.dead.every((s) => p[s * 3 + 2] >= t.DEAD_Z);
     })(), `slots ${h2.dead.join(', ')} after a re-send of base 0`);
  ck('and the re-send did not double-count anything as dead',
     c.deadN === h2.dead.length, `${c.deadN} of ${h2.dead.length}`);
  ck('the draw range still covers the dead slots, which the shader discards',
     gl.draws.length > 0, `${gl.draws.length} draws`);

  /* -- 4b. the robot's OWN dead row, inside the add block ----------------- */
  // cloud_map cannot skip the row of a slot that has died, because the client
  // indexes by slot. It writes the int16 minimum in all three axes instead.
  // Taken at face value that is a point 1310 m away: drawn, and folded into
  // the height range, where it flattens the ramp over the whole room and
  // sends Fit to a box a kilometre wide. Nothing else here would catch it -
  // the frame is valid, the decode is correct, and the room just looks
  // washed out.
  const hw = headerOf(wirePath);
  const zBefore = [c.z0, c.z1], deadBefore = c.deadN;
  t.onMapFrame(abuf(wirePath));
  ck('a sentinel row in the add block does not move the height range',
     c.z0 === zBefore[0] && c.z1 === zBefore[1],
     `z ${c.z0}..${c.z1} was ${zBefore[0]}..${zBefore[1]}`);
  const pw = new Float32Array(bufs.pos.bytes.buffer,
                              bufs.pos.bytes.byteOffset, c.n * 3);
  let wireOk = true, wireSeen = 0, wireLive = 0;
  for (let i = 0; i < hw.count; i++) {
    const s = hw.base + i;
    const sentinel = pw[s * 3] >= t.DEAD_Z;
    // rows 2 and 3 of this fixture are the wire's dead marker
    if (i === 2 || i === 3) { wireSeen++; if (!sentinel) wireOk = false; }
    else { wireLive++; if (sentinel) wireOk = false; }
  }
  ck('and its slots hold this end\'s sentinel instead, while the rest do not',
     wireOk && wireSeen === 2 && wireLive === hw.count - 2,
     `${wireSeen} sentinel rows, ${wireLive} live`);
  ck('it is counted as a death even though `dead` was empty this frame',
     c.deadN === deadBefore + 2 && (hw.dead || []).length === 0,
     `deadN ${deadBefore} -> ${c.deadN}, dead list ${(hw.dead || []).length}`);

  /* -- 5. the liveness chip, which deletions broke ------------------------ */
  // A carve that removes as fast as the LiDAR adds holds the robot's voxel
  // count exactly flat. The old chip read that as "nothing new in view".
  S.connected = true;
  sandbox.__setNow(10000);
  S.lastFrame = 10000;
  const flat = { vox: 5000, scans: 100, cap: 400000, drop: 0, sdrop: 0,
                 full: false };
  t.noteCloudStat(flat);
  sandbox.__setNow(12000);
  S.lastFrame = 12000;
  S.cloudFlow.adds += 600;
  S.cloudFlow.dead += 600;
  t.noteCloudStat({ vox: 5000, scans: 120, cap: 400000, drop: 0, sdrop: 0,
                    full: false });
  t.updateCloudLive();
  const chip = nodes.get('cloud-live-txt').textContent;
  ck('a flat voxel count with churn under it does NOT read as idle',
     chip.indexOf('nothing new') < 0, `chip says "${chip}"`);
  ck('and it names the adds and the deletions separately',
     /\+\d+\s*\/\s*-\d+ pts\/s/.test(chip), `chip says "${chip}"`);

  // A stopped LiDAR still has to win over every flow test.
  sandbox.__setNow(20000);
  S.lastFrame = 20000;
  t.noteCloudStat(flat);
  sandbox.__setNow(23000);
  S.lastFrame = 23000;
  t.noteCloudStat({ vox: 5000, scans: 100, cap: 400000, drop: 0, sdrop: 0,
                    full: false });
  t.updateCloudLive();
  ck('a stopped scan counter still reads STALLED',
     nodes.get('cloud-live-txt').textContent === 'STALLED',
     nodes.get('cloud-live-txt').textContent);

  // A LOCKED map folds no scans BY DESIGN. Reporting that as a dead LiDAR
  // would send an operator to check a sensor that is working perfectly.
  sandbox.__setNow(30000);
  S.lastFrame = 30000;
  t.noteCloudStat({ vox: 5000, scans: 100, cap: 400000, drop: 0, sdrop: 0,
                    full: false, state: 'locked' });
  sandbox.__setNow(33000);
  S.lastFrame = 33000;
  t.noteCloudStat({ vox: 5000, scans: 100, cap: 400000, drop: 0, sdrop: 0,
                    full: false, state: 'locked' });
  t.updateCloudLive();
  ck('but a LOCKED map is not a stalled one',
     nodes.get('cloud-live-txt').textContent === 'locked',
     nodes.get('cloud-live-txt').textContent);

  /* -- 6. an OLD robot, plain vox16 --------------------------------------- */
  const hOld = headerOf(oldPath);
  t.onMapFrame(abuf(oldPath));
  const c3 = S.cloud;
  ck('a vox16 frame from an older robot still renders',
     !!c3 && c3.n === hOld.count && c3.encoding === 'vox16',
     c3 ? `n=${c3.n} encoding=${c3.encoding}` : 'nothing decoded');
  ck('and it carries no colour block at all', c3.lastCol === null,
     String(c3.lastCol && c3.lastCol.length));
  ck('the epoch bump cleared the deletions with the slots they addressed',
     c3.deadN === 0 && c3.deadMask === null, `deadN ${c3.deadN}`);
  const gcol3 = t.glBufs.live.col.bytes;
  let anyConf = 0;
  for (let i = 3; i < hOld.count * 4; i += 4) anyConf += gcol3[i];
  ck('so every one of its points falls back to the height ramp', anyConf === 0,
     `summed confidence ${anyConf}`);

  /* -- 7. LIVE and BUILT are two maps ------------------------------------- */
  const liveBefore = { n: S.cloud.n, epoch: S.cloud.epoch };
  t.onMapFrame(abuf(builtPath));
  ck('a built frame lands in the BUILT slot', !!S.cloudBuilt && S.cloudBuilt.n > 0,
     S.cloudBuilt ? String(S.cloudBuilt.n) : 'nothing');
  ck('and it does not touch the live one',
     S.cloud.n === liveBefore.n && S.cloud.epoch === liveBefore.epoch,
     `${S.cloud.n} vs ${liveBefore.n}`);
  ck('the two have separate GPU buffers',
     !!t.glBufs.built && t.glBufs.built.pos !== t.glBufs.live.pos);
  ck('the view still shows LIVE until something asks for BUILT',
     S.cloudSrc === 'live' && t.curCloud() === S.cloud, S.cloudSrc);
  t.setCloudSource('built');
  ck('and selecting BUILT switches which one is drawn',
     t.curCloud() === S.cloudBuilt, S.cloudSrc);
  gl.draws.length = 0;
  t.drawCloudGL(new Float32Array(16));
  ck('the draw reads the BUILT buffer',
     t.glBufs.built.pos === (gl.attribs.ptr0 || {}).buf,
     'attribute 0 buffer');
  t.setCloudSource('live');

  out({ dead: headerOf(deadPath).dead.length });
} catch (err) {
  ck('the cloud harness ran', false, `${err.name}: ${err.message}`);
  out({});
}

/* The colour attribute must be declared NORMALISED. Without it a uint8 255
 * arrives in the shader as 255.0, every confidence saturates and every colour
 * blows out to white, which looks like a broken camera rather than a broken
 * vertexAttribPointer. */
function sandboxAttrNorm(sandbox) {
  const gl = sandbox.__nodes.get('cloud-canvas')._gl;
  const p = gl.attribs.ptr1;
  return !!p && p.size === 4 && p.norm === true;
}
