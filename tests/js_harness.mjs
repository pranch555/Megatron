/* js_harness.mjs - run the REAL web/app.js under node, with a stub DOM.
 *
 * Why bother: the map travels as a hand-rolled binary format that Python
 * encodes and JavaScript decodes. Two implementations of one format, in two
 * languages, with nothing checking that they agree - which is exactly the
 * shape of bug that renders a plausible room that is not the room, and it
 * would only ever show up as "the map looks a bit odd" on a phone.
 *
 * So: load app.js for real, hand it the bytes Python produced, and compare
 * the cells it decodes against the cells Python encoded.
 *
 *     node tests/js_harness.mjs <packed-map.bin> <expected-cells.bin>
 *                                 [<packed-obs.bin> <expected-obs-cells.bin>]
 *                                 [<packed-cloud.bin> <expected-xyz.bin>]
 *
 * The optional third and fourth arguments check the SECOND map layer. There
 * are two maps (CLAUDE.md 13.5) and they travel over one channel tagged by
 * header.layer, so the two failure modes worth pinning are the frame landing
 * in the wrong slot and the overlay painting its own free space opaque -
 * which would quietly hide the planner's map underneath it and defeat the
 * entire point of drawing both.
 *
 * The fifth and sixth check the THIRD layer, the LiDAR point cloud, whose
 * codec is different again: int16 voxel indices, append-only, addressed by
 * ordinal. Its silent failure is the half-voxel one - drop the `+ 0.5` that
 * turns an index into a centre and the room is drawn 2 cm south-west of
 * where it is, at every scale, looking entirely correct.
 *
 * Prints JSON on stdout: {"ok": bool, "reason": str, ...}
 *
 * The DOM stub is in js_stub_dom.mjs and shared with js_camera.mjs. The
 * CAMERA is checked there, not here: this file is about one binary format
 * having two implementations, and that is a different kind of claim.
 */

import { readFileSync } from 'node:fs';
import { loadApp } from './js_stub_dom.mjs';

const [packedPath, expectedPath, obsPath, obsCellsPath,
       cloudPath, cloudXyzPath] = process.argv.slice(2);

// The DOM stub lives in js_stub_dom.mjs so that this harness and the camera
// one cannot drift into two different browsers.
const { t: __t, sandbox } = loadApp(['onMapFrame', 'S', 'COLOR', 'OBS_COLOR',
                                     'cam', 'decodeVox16']);
sandbox.__t = __t;

/* -- the actual check ---------------------------------------------------- */

const out = (o) => { console.log(JSON.stringify(o)); process.exit(o.ok ? 0 : 1); };

try {
  const packed = readFileSync(packedPath);
  const expected = readFileSync(expectedPath);
  const buf = packed.buffer.slice(packed.byteOffset,
                                  packed.byteOffset + packed.byteLength);

  sandbox.__t.onMapFrame(buf);
  const map = sandbox.__t.S.map;
  if (!map) out({ ok: false, reason: 'app.js decoded nothing at all' });

  const got = map.cells;
  if (got.length !== expected.length) {
    out({ ok: false, reason: `decoded ${got.length} cells, python wrote ${expected.length}` });
  }
  let bad = -1;
  for (let i = 0; i < got.length; i++) {
    if (got[i] !== expected[i]) { bad = i; break; }
  }
  if (bad >= 0) {
    out({ ok: false, reason: `cell ${bad}: js ${got[bad]} vs python ${expected[bad]}`,
          width: map.header.width, height: map.header.height });
  }

  // The image the browser will actually draw, checked for the vertical flip:
  // grid row 0 is the LOWEST y, canvas row 0 is the TOP.
  const img = map.canvas.getContext('2d')._img;
  const { width: w, height: h } = map.header;
  let flip = 'ok';
  if (!img) flip = 'no image was produced';
  else {
    for (let gy = 0; gy < h && flip === 'ok'; gy++) {
      for (let gx = 0; gx < w; gx++) {
        const v = expected[gy * w + gx];
        const o = ((h - 1 - gy) * w + gx) * 4;
        const r = img.data[o];
        // Read the palette from app.js rather than restating it here. This
        // check is about ROW ORDER; a second copy of the colours would just
        // fail the day someone restyles the map.
        const pal = sandbox.__t.COLOR;
        const want = (v === 2 ? pal.occupied : v === 1 ? pal.free : pal.unknown)[0];
        if (r !== want) { flip = `pixel (${gx}, ${gy}) is ${r}, expected ${want}`; break; }
      }
    }
  }
  if (flip !== 'ok') out({ ok: false, reason: 'image row order: ' + flip });

  /* -- the SECOND layer, if the caller supplied one --------------------- */
  let obs = null;
  if (obsPath && obsCellsPath) {
    const op = readFileSync(obsPath);
    const oc = readFileSync(obsCellsPath);
    sandbox.__t.onMapFrame(op.buffer.slice(op.byteOffset,
                                           op.byteOffset + op.byteLength));
    const om = sandbox.__t.S.obsMap;
    if (!om) out({ ok: false, reason: 'the obs layer decoded into nothing' });
    // ROUTING: an obs frame must not land in the planner's slot.
    if (sandbox.__t.S.map.header.layer === 'obs') {
      out({ ok: false, reason: 'an obs frame overwrote the planner map' });
    }
    if (om.cells.length !== oc.length) {
      out({ ok: false, reason: `obs decoded ${om.cells.length}, python wrote ${oc.length}` });
    }
    for (let i = 0; i < om.cells.length; i++) {
      if (om.cells[i] !== oc[i]) {
        out({ ok: false, reason: `obs cell ${i}: js ${om.cells[i]} vs python ${oc[i]}` });
      }
    }
    // TRANSPARENCY: unknown and free must be fully transparent on this layer,
    // and a return must not be. Otherwise the overlay is an opaque second
    // floor and the comparison the two maps exist for is invisible.
    const oimg = om.canvas.getContext('2d')._img;
    if (!oimg) out({ ok: false, reason: 'the obs layer produced no image' });
    const ow = om.header.width, oh = om.header.height;
    let alphaBad = null, opaqueSeen = 0;
    for (let gy = 0; gy < oh && !alphaBad; gy++) {
      for (let gx = 0; gx < ow; gx++) {
        const v = oc[gy * ow + gx];
        const a = oimg.data[((oh - 1 - gy) * ow + gx) * 4 + 3];
        if ((v === 0 || v === 1) && a !== 0) {
          alphaBad = `cell code ${v} at (${gx}, ${gy}) has alpha ${a}, must be 0`;
          break;
        }
        if ((v === 2 || v === 3)) {
          if (a === 0) { alphaBad = `a live return at (${gx}, ${gy}) is invisible`; break; }
          opaqueSeen++;
        }
      }
    }
    if (alphaBad) out({ ok: false, reason: 'obs overlay alpha: ' + alphaBad });
    if (!opaqueSeen) out({ ok: false, reason: 'the obs fixture had no returns to check' });
    obs = { cells: om.cells.length, returns: opaqueSeen, layer: om.header.layer };
  }

  /* -- the THIRD layer: the point cloud --------------------------------- */
  let cloud = null;
  if (cloudPath && cloudXyzPath) {
    const cp = readFileSync(cloudPath);
    // python wrote float64 xyz triples, voxel CENTRES in metres
    const xb = readFileSync(cloudXyzPath);
    const want = new Float64Array(xb.buffer.slice(xb.byteOffset,
                                                 xb.byteOffset + xb.byteLength));
    sandbox.__t.onMapFrame(cp.buffer.slice(cp.byteOffset,
                                           cp.byteOffset + cp.byteLength));
    const c = sandbox.__t.S.cloud;
    if (!c) out({ ok: false, reason: 'the cloud layer decoded into nothing' });
    // ROUTING: a cloud frame is not a grid and must not land in either grid.
    if (sandbox.__t.S.map.header.layer === 'cloud'
        || (sandbox.__t.S.obsMap && sandbox.__t.S.obsMap.header.layer === 'cloud')) {
      out({ ok: false, reason: 'a cloud frame overwrote a grid layer' });
    }
    const got3 = c.last;
    if (!got3 || got3.length !== want.length) {
      out({ ok: false, reason: `cloud decoded ${got3 ? got3.length : 0} floats, `
                               + `python wrote ${want.length}` });
    }
    // float32 against python's float64: the wire is int16 * res, so the only
    // error possible is the scale or the half-voxel offset, and both are far
    // bigger than a float32 rounding.
    let worst = 0, at = -1;
    for (let i = 0; i < want.length; i++) {
      const d = Math.abs(got3[i] - want[i]);
      if (d > worst) { worst = d; at = i; }
    }
    if (worst > 1e-4) {
      out({ ok: false, reason: `cloud xyz[${at}] js ${got3[at]} vs python `
                               + `${want[at]} (worst ${worst})` });
    }
    // The running bounds are what "Fit" and the height ramp both read, so an
    // empty or infinite box is a black screen with no explanation.
    if (!Number.isFinite(c.z0) || !Number.isFinite(c.z1) || c.z1 < c.z0) {
      out({ ok: false, reason: `cloud z bounds are ${c.z0}..${c.z1}` });
    }
    cloud = { n: c.n, total: c.total, res: c.res, worst,
              z0: c.z0, z1: c.z1, epoch: c.epoch };
  }

  out({ ok: true, cells: got.length, width: w, height: h,
        header: map.header.rev, obs, cloud });
} catch (err) {
  out({ ok: false, reason: `${err.name}: ${err.message}` });
}
