/* splat.js - a 3D Gaussian Splatting viewer for the tank console.
 *
 * WHAT THIS IS FOR. The Cloud view draws every LiDAR return the robot has
 * folded, as points. That is the right instrument for "is the map wrong", and
 * it is a poor picture of the room: a voxel is a voxel and a wall of them
 * reads as a wall of them. A 3DGS reconstruction, produced offline on a
 * machine with a GPU from the camera frames camera_session.py records, reads
 * as the room. This module renders one, in the same console, through the same
 * camera, over the same LAN with nothing to fetch from the internet.
 *
 * WHAT THIS IS NOT. It is not a map, it is not evidence about anything the
 * tank can drive over, and nothing in it reaches the policy. It is a FILE,
 * made at a moment in the past, and like the built cloud (app.js
 * paintCloudSource) it does not update as the robot drives. The console must
 * say so; `statusText()` below is written to be shown, not swallowed.
 *
 * -- the four rules this file was written against ------------------------
 *
 * 1  NO SECOND CAMERA. app.js already owns the orbit camera, the basis, the
 *    projection and the screen ray, and CLAUDE.md 13.7 item 4 is what happens
 *    when a viewer grows its own: a fan drawn at `i * 2pi / n` looked
 *    completely normal while pointing where the robot never looked. So this
 *    module takes `view` and `proj` FROM THE CALLER and never builds them.
 *    `checkMatrices()` exists so the console can assert, at runtime, that the
 *    pair it handed over multiplies out to the same MVP app.js gives the
 *    point shader. A promise is not a check.
 *
 * 2  NO CDN, NO BUILD STEP, NO MODULE LOADER. One classic script, same as
 *    app.js. The Jetson serves these files from python's own http.server over
 *    a LAN that may have no route to the internet.
 *
 * 3  SILENCE MUST NOT LOOK LIKE WORKING. Every refusal in here - no file, no
 *    WebGL2, a PLY with no gaussians in it, a file too large for this GPU -
 *    lands in `statusText()` as a sentence naming which one it was. An empty
 *    black rectangle is the failure this console keeps being asked not to
 *    have.
 *
 * 4  THE SORT IS THE PERFORMANCE PROBLEM, so it is a counting sort, off the
 *    main thread, and it is ONE function: `splatSort` below is both what the
 *    worker runs (its own source is what the worker is built from) and what
 *    the test calls. Two copies of a sort is two sorts that drift.
 *
 * -- the maths, once, so the shader can be read against it ---------------
 *
 * A gaussian is a centre, a 3x3 covariance, a colour and an opacity. The file
 * stores the covariance factored as a scale and a rotation, both in the forms
 * the reference implementation writes them: scales are LOGARITHMS and opacity
 * is a LOGIT, so both need un-doing on load (see `covFromScaleRot` and
 * `SIGMOID`). Sigma = R S S^T R^T.
 *
 * Rendering one is not "a point with a size". Every frame the 3D covariance
 * has to be pushed through the camera to a 2D screen-space covariance, which
 * is the linearisation of the perspective projection about the centre:
 *
 *      Sigma_2d = J W Sigma W^T J^T          W = the view rotation
 *                                            J = d(pixel) / d(view point)
 *
 * and then the splat is drawn as the ellipse that conic describes, with
 * alpha = opacity * exp(-0.5 * d^T Sigma_2d^-1 d). `projectCov2D` below is
 * that computation in JS. It exists to be TESTED - the GLSL cannot be run
 * under node - and the vertex shader is a line for line transcription of it.
 *
 * Splats are transparent, so they must be composited back to front, so they
 * must be depth sorted every time the camera moves. That is the whole reason
 * this file has a worker in it.
 */

(function () {
  'use strict';

  /* -- constants, each with the derivation beside it -------------------- */

  /* Spherical harmonics band 0. The reference 3DGS exporter stores the base
   * colour as an SH DC coefficient, and Y_0_0 = 0.5 * sqrt(1/pi), so
   * colour = 0.5 + C0 * f_dc. Higher bands (f_rest_*) are view dependent and
   * are deliberately ignored: they are 45 more floats per gaussian for a
   * shimmer on specular surfaces, and this console is looking at a room. */
  const SH_C0 = 0.28209479177387814;

  /* The screen-space low pass, in DEVICE PIXELS SQUARED, added to the
   * diagonal of Sigma_2d. Without it a gaussian smaller than a pixel
   * projects to a near-singular conic: the ellipse degenerates, the
   * determinant goes to zero and the splat either vanishes or blows up as
   * the camera moves. 0.3 px^2 is 0.55 px of standard deviation, i.e. the
   * splat is never allowed to be narrower than about half a sample spacing,
   * which is the Nyquist limit of the grid it is being drawn on. It is the
   * value the reference rasteriser uses and the reason is the same. */
  const LOWPASS_PX2 = 0.3;

  /* How far out the quad is drawn, in standard deviations. exp(-3^2/2) is
   * 0.011, so the hard edge of the quad cuts a splat at 1.1% of its own peak
   * alpha; with ALPHA_MIN below discarding at 1/255 = 0.39% the visible cut
   * is smaller still for anything but a fully opaque splat. Going to 2 sigma
   * would halve the fill cost and cut at 13%, which is a visible square. */
  const SIGMA_CUTOFF = 3.0;

  /* Below this the fragment contributes less than one 8-bit level, so
   * drawing it costs a blend and changes nothing. */
  const ALPHA_MIN = 1.0 / 255.0;

  /* Counting sort buckets. 65536 over a 10 m room is a 0.15 mm bucket, which
   * is four orders of magnitude finer than a gaussian, so ordering inside a
   * bucket is not a visible choice. The histogram itself is 256 KB, which is
   * why this is a power of two rather than "as many as we can afford". */
  const SORT_BUCKETS = 65536;

  /* Re-sort when the view direction has turned by more than this, or the eye
   * has moved more than SORT_MOVE_M. Sorting on EVERY frame at a million
   * gaussians costs more than the frame budget; sorting never is visibly
   * wrong the moment the camera orbits. 0.5 degrees is well under the angle
   * at which two overlapping splats swap depth order at room scale, and it
   * means a slow orbit re-sorts about once every three frames rather than
   * every frame. */
  const SORT_ANGLE_RAD = 0.5 * Math.PI / 180;
  const SORT_MOVE_M = 0.05;

  /* Texture width. The gaussians live in textures rather than in per-instance
   * attributes because the SORT changes their ORDER every time the camera
   * moves, and reordering attributes means re-uploading the whole 40 bytes
   * per gaussian each sort - 40 MB a sort at a million. Indexing a static
   * texture through a sorted index buffer uploads 4 bytes per gaussian
   * instead. 2048 is inside every WebGL2 MAX_TEXTURE_SIZE (the floor the
   * spec guarantees is 2048) so no device has to be asked. */
  const TEX_W = 2048;

  /* The parser refuses rather than truncating above this. 2048 x 2048 is the
   * guaranteed texture, so 4 194 304 gaussians is the hard architectural
   * ceiling of the layout above, not a taste. At that count the four textures
   * are 185 MB of VRAM and the sort is moving 17 MB of indices, so anything
   * near it is already a bad experience; see the note in the report. */
  const MAX_SPLATS = TEX_W * TEX_W;

  const SIGMOID = (x) => 1 / (1 + Math.exp(-x));

  /* -- axis conventions -------------------------------------------------
   *
   * This console's world is the odom frame: Z up, metres, x forward at the
   * pose FAST-LIO reports. A reconstruction trained through COLMAP is
   * usually Y DOWN and Z forward, which lands the room on its face.
   *
   * The transform is a rotation A applied to BOTH the centre and the
   * covariance, pos' = A pos and Sigma' = A Sigma A^T. Rotating the centres
   * alone tips the room upright and leaves every gaussian lying on its side,
   * which reads as motion blur rather than as an axis bug - so the two must
   * never be done separately, and `parsePly` does both or neither.
   *
   * 'yup_to_zup' is the same (x, y, z) -> (x, -z, y) the room scan pipeline
   * in CLAUDE.md section 6 already uses, so a file prepared for that path
   * needs no new convention learned. */
  const AXES = {
    identity: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    yup_to_zup: [1, 0, 0, 0, 0, -1, 0, 1, 0],
    // COLMAP / the reference 3DGS training frame: y down, z forward.
    // (x, y, z) -> (x, z, -y).
    colmap_to_zup: [1, 0, 0, 0, 0, 1, 0, -1, 0],
  };

  /* -- PLY --------------------------------------------------------------
   *
   * The interchange format everything in this ecosystem writes. Header is
   * ASCII, terminated by "end_header\n"; the body is one packed record per
   * vertex in the order the properties are declared. The property NAMES are
   * the contract: x, y, z, scale_0..2, rot_0..3, opacity, f_dc_0..2. Anything
   * else in the record (normals, the 45 f_rest_* bands) is stepped over by
   * the stride rather than parsed.
   *
   * Nothing here guesses. A file missing a required property is refused by
   * name, because a viewer that quietly substitutes a default for `opacity`
   * renders a room that is subtly wrong and says nothing.
   */

  const PLY_TYPE_BYTES = {
    char: 1, uchar: 1, int8: 1, uint8: 1,
    short: 2, ushort: 2, int16: 2, uint16: 2,
    int: 4, uint: 4, int32: 4, uint32: 4,
    float: 4, float32: 4,
    double: 8, float64: 8,
  };

  const REQUIRED = ['x', 'y', 'z', 'opacity',
                    'scale_0', 'scale_1', 'scale_2',
                    'rot_0', 'rot_1', 'rot_2', 'rot_3',
                    'f_dc_0', 'f_dc_1', 'f_dc_2'];

  /* Header only. Returned separately from the body parse so a caller can say
   * "this file has 1.2 million gaussians, that will be 50 MB of VRAM" before
   * committing to reading it. */
  function parsePlyHeader(buffer) {
    const bytes = new Uint8Array(buffer);
    // The header is ASCII and short. Scan a bounded prefix for the
    // terminator rather than decoding a 200 MB file to find it.
    const limit = Math.min(bytes.length, 1 << 16);
    let end = -1;
    for (let i = 0; i + 10 <= limit; i++) {
      if (bytes[i] === 0x65 /* e */ && bytes[i + 1] === 0x6e /* n */
          && bytes[i + 2] === 0x64 /* d */ && bytes[i + 3] === 0x5f /* _ */
          && bytes[i + 4] === 0x68 && bytes[i + 5] === 0x65
          && bytes[i + 6] === 0x61 && bytes[i + 7] === 0x64
          && bytes[i + 8] === 0x65 && bytes[i + 9] === 0x72) {
        end = i + 10;
        break;
      }
    }
    if (end < 0) throw new Error('not a PLY file: no end_header in the first 64 KB');
    // Step past the newline that closes the terminator line, however it is
    // spelled. A file written on Windows carries \r\n and dropping only the
    // \n leaves a stray byte at the head of the body, which shifts every
    // record by one and decodes into a cloud of noise.
    while (end < bytes.length && (bytes[end] === 0x0d || bytes[end] === 0x0a)) {
      end++;
      if (bytes[end - 1] === 0x0a) break;
    }
    let text = '';
    for (let i = 0; i < end; i++) text += String.fromCharCode(bytes[i]);
    const lines = text.split(/\r?\n/);

    let format = '', count = 0, stride = 0;
    const props = [];
    let inVertex = false;
    // THE CAPTURE PATH, if the file carries one. `splat_viewpath.py` writes
    // `comment viewpath ex ey ez fx fy fz` lines, one per smoothed viewpoint.
    //
    // WHY A VIEWER NEEDS THIS AT ALL: a gaussian fit is photorealistic near
    // the views it was trained on and coloured haze outside them, because
    // nothing ever constrained it outside. A .ply records none of that, so
    // every viewer frames the bounding box - which is the one place the fit
    // has nothing to say. The first real reconstruction here rendered
    // beautifully along its own path and looked like abstract art in this
    // console, from the same bytes.
    //
    // A file without the comments still loads: `views` is simply empty and
    // the caller falls back to framing the box, which is what it did before.
    const views = [];
    for (const raw of lines) {
      const tok = raw.trim().split(/\s+/);
      if (tok[0] === 'comment' && tok[1] === 'viewpath' && tok.length >= 8) {
        const v = tok.slice(2, 8).map(Number);
        if (v.every(Number.isFinite)) {
          views.push({ eye: [v[0], v[1], v[2]], fwd: [v[3], v[4], v[5]] });
        }
        continue;
      }
      if (tok[0] === 'format') {
        format = tok[1];
      } else if (tok[0] === 'element') {
        inVertex = tok[1] === 'vertex';
        if (inVertex) count = parseInt(tok[2], 10);
      } else if (tok[0] === 'property' && inVertex) {
        if (tok[1] === 'list') {
          throw new Error('this PLY has a list property on the vertex element, '
                          + 'which is not a gaussian splat file');
        }
        const size = PLY_TYPE_BYTES[tok[1]];
        if (!size) throw new Error('unknown PLY property type "' + tok[1] + '"');
        props.push({ name: tok[2], type: tok[1], offset: stride, size });
        stride += size;
      }
    }
    if (format !== 'binary_little_endian' && format !== 'ascii') {
      throw new Error('PLY format "' + (format || 'missing')
                      + '" is not supported; export binary_little_endian');
    }
    return { format, count, props, stride, dataStart: end, views };
  }

  /* Turn a scale triple and a rotation quaternion into the six independent
   * entries of the 3x3 covariance, optionally rotated into world axes.
   *
   *   M = R diag(s),  Sigma = M M^T
   *
   * Written out rather than looped: it runs once per gaussian on load, a few
   * million times, and it is the one place a transposed R would put every
   * ellipsoid at the wrong angle while leaving the room recognisable.
   *
   * `q` is (w, x, y, z), which is the order rot_0..rot_3 are written in by
   * the reference implementation.
   *
   * `A` is a 3x3 world rotation in row-major order or null. Sigma' = A Sigma
   * A^T; folding it into M first (M' = A M) is the same thing and costs one
   * matrix product instead of two.
   */
  function covFromScaleRot(sx, sy, sz, qw, qx, qy, qz, A, out, o) {
    let n = Math.hypot(qw, qx, qy, qz);
    if (!(n > 0)) { qw = 1; qx = qy = qz = 0; n = 1; }
    qw /= n; qx /= n; qy /= n; qz /= n;
    // Rotation matrix, row major.
    const r00 = 1 - 2 * (qy * qy + qz * qz);
    const r01 = 2 * (qx * qy - qw * qz);
    const r02 = 2 * (qx * qz + qw * qy);
    const r10 = 2 * (qx * qy + qw * qz);
    const r11 = 1 - 2 * (qx * qx + qz * qz);
    const r12 = 2 * (qy * qz - qw * qx);
    const r20 = 2 * (qx * qz - qw * qy);
    const r21 = 2 * (qy * qz + qw * qx);
    const r22 = 1 - 2 * (qx * qx + qy * qy);
    // M = R diag(s): column i of R scaled by s_i.
    let m00 = r00 * sx, m01 = r01 * sy, m02 = r02 * sz;
    let m10 = r10 * sx, m11 = r11 * sy, m12 = r12 * sz;
    let m20 = r20 * sx, m21 = r21 * sy, m22 = r22 * sz;
    if (A) {
      const a = A;
      const n00 = a[0] * m00 + a[1] * m10 + a[2] * m20;
      const n01 = a[0] * m01 + a[1] * m11 + a[2] * m21;
      const n02 = a[0] * m02 + a[1] * m12 + a[2] * m22;
      const n10 = a[3] * m00 + a[4] * m10 + a[5] * m20;
      const n11 = a[3] * m01 + a[4] * m11 + a[5] * m21;
      const n12 = a[3] * m02 + a[4] * m12 + a[5] * m22;
      const n20 = a[6] * m00 + a[7] * m10 + a[8] * m20;
      const n21 = a[6] * m01 + a[7] * m11 + a[8] * m21;
      const n22 = a[6] * m02 + a[7] * m12 + a[8] * m22;
      m00 = n00; m01 = n01; m02 = n02;
      m10 = n10; m11 = n11; m12 = n12;
      m20 = n20; m21 = n21; m22 = n22;
    }
    out[o]     = m00 * m00 + m01 * m01 + m02 * m02;   // xx
    out[o + 1] = m00 * m10 + m01 * m11 + m02 * m12;   // xy
    out[o + 2] = m00 * m20 + m01 * m21 + m02 * m22;   // xz
    out[o + 3] = m10 * m10 + m11 * m11 + m12 * m12;   // yy
    out[o + 4] = m10 * m20 + m11 * m21 + m12 * m22;   // yz
    out[o + 5] = m20 * m20 + m21 * m21 + m22 * m22;   // zz
    return out;
  }

  /* The body. Returns the packed arrays the GPU wants and nothing else:
   *
   *   pos   Float32Array(3n)  centres, in the console's world metres
   *   cov   Float32Array(6n)  xx xy xz yy yz zz
   *   rgba  Uint8Array(4n)    colour, and alpha = opacity
   *
   * 40 bytes a gaussian, which is what sets the memory line in the report.
   */
  function parsePly(buffer, opts) {
    opts = opts || {};
    const hdr = parsePlyHeader(buffer);
    const byName = {};
    for (const p of hdr.props) byName[p.name] = p;
    const missing = REQUIRED.filter((k) => !byName[k]);
    if (missing.length) {
      throw new Error('this PLY is not a gaussian splat file: it has no '
                      + missing.slice(0, 4).join(', ')
                      + (missing.length > 4 ? ' (and ' + (missing.length - 4)
                         + ' more)' : ''));
    }
    if (!(hdr.count > 0)) throw new Error('this PLY declares zero vertices');
    if (hdr.count > MAX_SPLATS) {
      throw new Error(hdr.count.toLocaleString() + ' gaussians is past the '
                      + MAX_SPLATS.toLocaleString() + ' this renderer can '
                      + 'address; decimate the reconstruction offline');
    }

    const axisName = opts.axis || 'identity';
    const A = AXES[axisName];
    if (!A) throw new Error('unknown axis convention "' + axisName + '"');
    const isIdentity = axisName === 'identity';

    const n = hdr.count;
    const pos = new Float32Array(n * 3);
    const cov = new Float32Array(n * 6);
    const rgba = new Uint8Array(n * 4);

    const read = makeReader(buffer, hdr);
    const bounds = { x0: Infinity, y0: Infinity, z0: Infinity,
                     x1: -Infinity, y1: -Infinity, z1: -Infinity };
    let degenerate = 0;
    const v = new Float64Array(14);
    for (let i = 0; i < n; i++) {
      read(i, v);
      let x = v[0], y = v[1], z = v[2];
      if (!isIdentity) {
        const nx = A[0] * x + A[1] * y + A[2] * z;
        const ny = A[3] * x + A[4] * y + A[5] * z;
        const nz = A[6] * x + A[7] * y + A[8] * z;
        x = nx; y = ny; z = nz;
      }
      pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
      if (x < bounds.x0) bounds.x0 = x;
      if (y < bounds.y0) bounds.y0 = y;
      if (z < bounds.z0) bounds.z0 = z;
      if (x > bounds.x1) bounds.x1 = x;
      if (y > bounds.y1) bounds.y1 = y;
      if (z > bounds.z1) bounds.z1 = z;

      // Scales are stored as natural logarithms, opacity as a logit. Both
      // are the reference exporter's convention and neither is guessable
      // from the numbers: exp(-5) and -5 are both plausible metre values,
      // and a viewer that skips the exp draws a room made of dust.
      const s0 = Math.exp(v[3]), s1 = Math.exp(v[4]), s2 = Math.exp(v[5]);
      if (!(s0 > 0 && s1 > 0 && s2 > 0)) degenerate++;
      covFromScaleRot(s0, s1, s2, v[6], v[7], v[8], v[9],
                      isIdentity ? null : A, cov, i * 6);

      const a = SIGMOID(v[10]);
      rgba[i * 4]     = clamp255((0.5 + SH_C0 * v[11]) * 255);
      rgba[i * 4 + 1] = clamp255((0.5 + SH_C0 * v[12]) * 255);
      rgba[i * 4 + 2] = clamp255((0.5 + SH_C0 * v[13]) * 255);
      rgba[i * 4 + 3] = clamp255(a * 255);
    }
    // ROBUST BOUNDS, for framing. The min/max box is the right answer for
    // "does anything sit outside the world" and the WRONG one for "where is
    // the room": a splat fit puts a scatter of low-opacity floaters well
    // outside the geometry, and on the first real capture they stretched the
    // box to 8.5 m tall for a room about 2.5 m high. Framing on that aims the
    // camera into empty space and shows the operator a blank view of a
    // reconstruction that is actually fine.
    //
    // Percentiles instead, which is the same reasoning floor_plane.py uses
    // against clutter: throw away the tails and the bulk is what is left. 2%
    // per end, so a genuinely large room is untouched while a thin halo of
    // strays cannot set the frame.
    const core = (() => {
      const q = (arr, f) => {
        const a = Float32Array.from(arr);
        a.sort();
        return a[Math.min(a.length - 1, Math.max(0, Math.floor(f * a.length)))];
      };
      const xs = new Float32Array(n), ys = new Float32Array(n), zs = new Float32Array(n);
      for (let i = 0; i < n; i++) { xs[i] = pos[i*3]; ys[i] = pos[i*3+1]; zs[i] = pos[i*3+2]; }
      return { x0: q(xs, 0.02), x1: q(xs, 0.98), y0: q(ys, 0.02),
               y1: q(ys, 0.98), z0: q(zs, 0.02), z1: q(zs, 0.98) };
    })();

    return { n, pos, cov, rgba, bounds, core, views: hdr.views || [],
             axis: axisName,
             degenerate, header: hdr, bytes: n * 40 };
  }

  function clamp255(f) {
    return f < 0 ? 0 : f > 255 ? 255 : (f + 0.5) | 0;
  }

  /* One record reader for both encodings, so the ascii path is exercised by
   * exactly the same downstream code as the binary one. Fills a 14-slot
   * scratch in the fixed order the loop above reads it back:
   *   0..2 xyz, 3..5 scale, 6..9 rot(w,x,y,z), 10 opacity, 11..13 f_dc */
  function makeReader(buffer, hdr) {
    // The slot layout the caller reads back, which is deliberately NOT the
    // order REQUIRED is written in: that list is for the "is this a splat
    // file" check and this one is for the decode loop.
    const slots = ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2',
                   'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity',
                   'f_dc_0', 'f_dc_1', 'f_dc_2'];
    const byName = {};
    for (const p of hdr.props) byName[p.name] = p;

    if (hdr.format === 'ascii') {
      const text = new TextDecoder().decode(
        new Uint8Array(buffer, hdr.dataStart));
      const rows = text.split('\n');
      const idx = slots.map((k) => hdr.props.indexOf(byName[k]));
      // Blank trailing lines are ordinary in a hand written file.
      const live = [];
      for (const r of rows) { if (r.trim()) live.push(r); }
      return function readAscii(i, out) {
        const f = live[i].trim().split(/\s+/);
        for (let k = 0; k < slots.length; k++) out[k] = parseFloat(f[idx[k]]);
      };
    }

    const dv = new DataView(buffer, hdr.dataStart);
    const want = slots.map((k) => byName[k]);
    const stride = hdr.stride;
    const need = stride * hdr.count;
    if (dv.byteLength < need) {
      throw new Error('this PLY is truncated: the header promises '
                      + hdr.count.toLocaleString() + ' vertices, which is '
                      + need + ' bytes, and only ' + dv.byteLength + ' follow');
    }
    return function readBinary(i, out) {
      const base = i * stride;
      for (let k = 0; k < want.length; k++) {
        const p = want[k];
        const at = base + p.offset;
        switch (p.type) {
          case 'float': case 'float32': out[k] = dv.getFloat32(at, true); break;
          case 'double': case 'float64': out[k] = dv.getFloat64(at, true); break;
          case 'uchar': case 'uint8': out[k] = dv.getUint8(at); break;
          case 'char': case 'int8': out[k] = dv.getInt8(at); break;
          case 'ushort': case 'uint16': out[k] = dv.getUint16(at, true); break;
          case 'short': case 'int16': out[k] = dv.getInt16(at, true); break;
          case 'uint': case 'uint32': out[k] = dv.getUint32(at, true); break;
          default: out[k] = dv.getInt32(at, true); break;
        }
      }
    };
  }

  /* -- the sort ---------------------------------------------------------
   *
   * ONE implementation, and the worker is built from this function's own
   * source (see makeSortWorker), so the thing the test measures and the
   * thing the browser runs cannot become two different sorts.
   *
   * Counting sort on a quantised depth, which is O(n) with two linear passes
   * and no comparisons. The alternative - Array.prototype.sort on an index
   * array with a comparator - is O(n log n) THROUGH A JS CALLBACK, and at a
   * million gaussians that is seconds, not milliseconds.
   *
   * Output is FURTHEST FIRST, because the compositing is "over" and a
   * transparent surface has to be drawn back to front. Getting this backwards
   * does not fail, it renders a room where the far wall is in front of the
   * near one, and at a glance that reads as a reconstruction artefact rather
   * than as a renderer bug.
   *
   * `keys` and `counts` are handed in rather than allocated so a 60 Hz caller
   * is not asking for 4 MB from the collector every frame.
   */
  function splatSort(pos, n, dx, dy, dz, order, keys, counts) {
    const nb = counts.length;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const d = pos[i * 3] * dx + pos[i * 3 + 1] * dy + pos[i * 3 + 2] * dz;
      keys[i] = d;                      // depth, temporarily, in a float slot
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    counts.fill(0);
    // A room with every gaussian at one depth is degenerate but legal (a
    // single wall seen face on); k = 0 puts everything in bucket 0, which is
    // a stable arbitrary order and is exactly right.
    const k = hi > lo ? (nb - 1) / (hi - lo) : 0;
    for (let i = 0; i < n; i++) {
      const b = ((keys[i] - lo) * k) | 0;
      keys[i] = b;
      counts[b]++;
    }
    // Prefix sums walked DOWNWARD, so the highest bucket (furthest) is
    // written first. Doing this with an ascending scan and then reversing
    // the result is one more pass over n for the same answer.
    let acc = 0;
    for (let b = nb - 1; b >= 0; b--) {
      const c = counts[b];
      counts[b] = acc;
      acc += c;
    }
    for (let i = 0; i < n; i++) order[counts[keys[i]]++] = i;
    return order;
  }

  /* The worker, built out of the function above as a blob so there is no
   * second file to serve and no second copy of the sort. If the browser has
   * no Worker (or refuses the blob URL), the caller falls back to sorting on
   * the main thread and SAYS SO through `status().sortWhere`, because a
   * console that has quietly started stuttering should be able to tell you
   * why. */
  function makeSortWorker(onDone) {
    if (typeof Worker === 'undefined' || typeof Blob === 'undefined'
        || typeof URL === 'undefined' || !URL.createObjectURL) return null;
    const src = 'const splatSort = ' + splatSort.toString() + ';\n'
      + 'let POS = null, N = 0, KEYS = null, COUNTS = null;\n'
      + 'onmessage = function (e) {\n'
      + '  const m = e.data;\n'
      + '  if (m.cmd === "data") {\n'
      + '    POS = m.pos; N = m.n;\n'
      + '    KEYS = new Float64Array(N);\n'
      + '    COUNTS = new Uint32Array(m.buckets);\n'
      + '    return;\n'
      + '  }\n'
      + '  if (m.cmd === "sort" && POS) {\n'
      + '    const t0 = Date.now();\n'
      + '    splatSort(POS, N, m.dx, m.dy, m.dz, m.order, KEYS, COUNTS);\n'
      + '    postMessage({ order: m.order, seq: m.seq, ms: Date.now() - t0 },\n'
      + '                [m.order.buffer]);\n'
      + '  }\n'
      + '};\n';
    try {
      const url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
      const w = new Worker(url);
      // Revoking immediately is safe once the worker is constructed and
      // stops the blob leaking for the life of the page.
      URL.revokeObjectURL(url);
      w.onmessage = (e) => onDone(e.data);
      return w;
    } catch (err) {
      return null;
    }
  }

  /* -- projecting one covariance ---------------------------------------
   *
   * THE REFERENCE IMPLEMENTATION OF WHAT THE VERTEX SHADER DOES, in JS, so
   * that it can be run under node and checked against finite differences of
   * the real pixel projection. The GLSL below is a transcription of these
   * exact lines and nothing else; if the two ever diverge, this is the one
   * that is tested and the shader is the one that is wrong.
   *
   * `view` is column-major 4x4, world -> view, right handed with -Z forward,
   * which is what m4LookAt in app.js produces.
   *
   * `focal` is in device pixels: 0.5 * drawingBufferHeight / tan(fovy / 2).
   * One focal serves both axes because the pixels are square; the horizontal
   * scale then comes out of the viewport width in the shader, and that is
   * checked in the test rather than asserted here.
   *
   * Returns { ok, t, cx, cy, cov: [a, b, c] } where cov is the symmetric 2x2
   * (a = xx, b = xy, c = yy) in pixels squared, low pass already added, and
   * (cx, cy) is the centre in the same focal-scaled units the shader uses.
   */
  function projectCov2D(view, focal, cov6, x, y, z, out, lim) {
    out = out || {};
    // World -> view. Column major: element (row r, col c) is view[c * 4 + r].
    const vx = view[0] * x + view[4] * y + view[8] * z + view[12];
    const vy = view[1] * x + view[5] * y + view[9] * z + view[13];
    const vz = view[2] * x + view[6] * y + view[10] * z + view[14];
    const t = -vz;                       // distance in front of the eye
    out.t = t;
    if (!(t > 1e-4)) { out.ok = false; return out; }
    out.cx = focal * vx / t;
    out.cy = focal * vy / t;

    /* The Jacobian of (vx, vy, vz) -> (focal * vx / t, focal * vy / t) with
     * t = -vz:
     *     du/dvx = f / t          du/dvz = f * vx / t^2
     *     dv/dvy = f / t          dv/dvz = f * vy / t^2
     * The vz terms are positive because dt/dvz = -1 and d(1/t)/dvz = 1/t^2;
     * a sign slip there does not change the ellipse SIZE, it mirrors its
     * lean, so a room drawn with it looks sheared rather than broken. */
    /* CLAMP THE OFF-AXIS RATIO BEFORE BUILDING THE JACOBIAN, and this is a
     * part of the algorithm rather than a safety net.
     *
     * The linearisation is only valid near the optical axis. `j02` carries
     * vx / t^2, which blows up for a gaussian close to the eye or far outside
     * the frustum - and the resulting ellipse is not merely wrong, it is
     * enormous. Measured on a real 242k reconstruction from a real capture
     * viewpoint, WITHOUT this clamp:
     *
     *     major-axis sigma, pixels:  median 13.5   p99 6938   max 1.2e8
     *     over half the screen:      5.5% of visible gaussians
     *
     * A few hundred splats each covering the whole viewport composite to a
     * flat wash of colour, which reads as a broken renderer or a broken
     * reconstruction. The reference implementation clamps to about 1.3x the
     * frustum; the ellipse for anything out there is meaningless anyway,
     * since it is off screen, and the clamp keeps it finite.
     *
     * `lim` is [x, y] half-extents in the vx/t sense, i.e. 1.3 * (W/2)/focal.
     * It is OPTIONAL and absent means no clamp, so the tests that check this
     * function against finite differences of the true projection still
     * measure the true projection.
     */
    let cx = vx, cy = vy;
    if (lim) {
      const rx = vx / t, ry = vy / t;
      cx = Math.min(lim[0], Math.max(-lim[0], rx)) * t;
      cy = Math.min(lim[1], Math.max(-lim[1], ry)) * t;
    }
    const f_t = focal / t;
    const j02 = focal * cx / (t * t);
    const j12 = focal * cy / (t * t);

    // T = J * W, where W is the rotation part of the view matrix. Written
    // out because J has only four nonzero entries and the general product
    // would be six wasted multiplies per row per gaussian per frame.
    const w00 = view[0], w01 = view[4], w02 = view[8];
    const w10 = view[1], w11 = view[5], w12 = view[9];
    const w20 = view[2], w21 = view[6], w22 = view[10];
    const t00 = f_t * w00 + j02 * w20;
    const t01 = f_t * w01 + j02 * w21;
    const t02 = f_t * w02 + j02 * w22;
    const t10 = f_t * w10 + j12 * w20;
    const t11 = f_t * w11 + j12 * w21;
    const t12 = f_t * w12 + j12 * w22;

    // Sigma_2d = T Sigma T^T, with Sigma symmetric from the six stored
    // entries.
    const s00 = cov6[0], s01 = cov6[1], s02 = cov6[2];
    const s11 = cov6[3], s12 = cov6[4], s22 = cov6[5];
    // First row of T Sigma
    const a0 = t00 * s00 + t01 * s01 + t02 * s02;
    const a1 = t00 * s01 + t01 * s11 + t02 * s12;
    const a2 = t00 * s02 + t01 * s12 + t02 * s22;
    // Second row
    const b0 = t10 * s00 + t11 * s01 + t12 * s02;
    const b1 = t10 * s01 + t11 * s11 + t12 * s12;
    const b2 = t10 * s02 + t11 * s12 + t12 * s22;

    let ca = a0 * t00 + a1 * t01 + a2 * t02;
    const cb = a0 * t10 + a1 * t11 + a2 * t12;
    let cc = b0 * t10 + b1 * t11 + b2 * t12;
    ca += LOWPASS_PX2;
    cc += LOWPASS_PX2;
    out.cov = [ca, cb, cc];
    out.ok = true;
    return out;
  }

  /* -- the shaders ------------------------------------------------------
   *
   * GLSL ES 3.00, so WebGL2. WebGL1 has no texelFetch, no integer attributes
   * and no instancing without an extension, and the fallback would be a
   * second renderer with its own bugs. Every browser shipping since 2021 has
   * WebGL2; a browser without it is told so in words (see `status`).
   *
   * The quad is four vertices drawn as a triangle strip, instanced once per
   * gaussian, with the per instance attribute being nothing but the SORTED
   * INDEX. All the gaussian data is fetched from textures at that index, so
   * a re-sort uploads 4 bytes per gaussian instead of 40.
   */
  const SPLAT_VS = `#version 300 es
precision highp float;
precision highp int;

uniform mat4 uView;         // world -> view, -Z forward (app.js m4LookAt)
uniform mat4 uProj;         // view -> clip  (app.js m4Perspective)
uniform vec2 uViewport;     // device pixels
uniform float uFocal;       // 0.5 * viewport.y / tan(fovy / 2), device pixels
uniform float uSigma;       // how many standard deviations the quad covers
uniform float uLowpass;     // px^2 added to the screen cov diagonal
uniform float uSize;        // operator scale on the splat, 1.0 = as trained
uniform float uCeil;        // hide anything above this z, matching the cloud
uniform float uMaxPx2;      // drop splats whose screen variance exceeds this
uniform int uTexW;

uniform sampler2D uTexPos;  // rgba32f: xyz, unused
uniform sampler2D uTexCovA; // rgba32f: xx, xy, xz, yy
uniform sampler2D uTexCovB; // rg32f:   yz, zz
uniform sampler2D uTexCol;  // rgba8:   rgb, opacity

in uint aIndex;             // per instance, from the sorted order buffer

out vec4 vCol;
out vec2 vDelta;            // pixels from the splat centre
out vec3 vConic;            // inverse of the 2x2 screen covariance

void main() {
  int idx = int(aIndex);
  ivec2 uv = ivec2(idx % uTexW, idx / uTexW);
  vec3 p = texelFetch(uTexPos, uv, 0).xyz;
  vec4 ca = texelFetch(uTexCovA, uv, 0);
  vec2 cb = texelFetch(uTexCovB, uv, 0).xy;
  vec4 col = texelFetch(uTexCol, uv, 0);

  // Dropped, not drawn small: the ceiling is an operator control and it has
  // to remove the roof completely or it is not a ceiling.
  if (p.z > uCeil) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); vCol = vec4(0.0);
                     vDelta = vec2(0.0); vConic = vec3(1.0, 0.0, 1.0); return; }

  vec4 vpos = uView * vec4(p, 1.0);
  float t = -vpos.z;
  // Behind the eye, or close enough that the linearisation below is
  // meaningless. 0.05 m is inside a voxel, so nothing a person is looking at
  // is being thrown away here.
  if (t < 0.05) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); vCol = vec4(0.0);
                  vDelta = vec2(0.0); vConic = vec3(1.0, 0.0, 1.0); return; }

  // -- projectCov2D, transcribed. Keep these lines and that function the
  // -- same shape, in the same order, so a diff between them is readable.
  // CLAMP THE OFF-AXIS RATIO. See projectCov2D for the measurement: without
  // this, 5.5% of visible gaussians project to an ellipse wider than half the
  // screen and the view washes out to flat colour.
  vec2 lim = 1.3 * (0.5 * uViewport) / uFocal;
  vec2 rt = vpos.xy / t;
  vec2 cxy = clamp(rt, -lim, lim) * t;
  float f_t = uFocal / t;
  float j02 = uFocal * cxy.x / (t * t);
  float j12 = uFocal * cxy.y / (t * t);
  mat3 W = mat3(uView);          // column major, same as the JS reference
  vec3 T0 = vec3(f_t * W[0][0] + j02 * W[0][2],
                 f_t * W[1][0] + j02 * W[1][2],
                 f_t * W[2][0] + j02 * W[2][2]);
  vec3 T1 = vec3(f_t * W[0][1] + j12 * W[0][2],
                 f_t * W[1][1] + j12 * W[1][2],
                 f_t * W[2][1] + j12 * W[2][2]);
  float s00 = ca.x * uSize * uSize, s01 = ca.y * uSize * uSize;
  float s02 = ca.z * uSize * uSize, s11 = ca.w * uSize * uSize;
  float s12 = cb.x * uSize * uSize, s22 = cb.y * uSize * uSize;
  vec3 A0 = vec3(T0.x * s00 + T0.y * s01 + T0.z * s02,
                 T0.x * s01 + T0.y * s11 + T0.z * s12,
                 T0.x * s02 + T0.y * s12 + T0.z * s22);
  vec3 B0 = vec3(T1.x * s00 + T1.y * s01 + T1.z * s02,
                 T1.x * s01 + T1.y * s11 + T1.z * s12,
                 T1.x * s02 + T1.y * s12 + T1.z * s22);
  float cA = dot(A0, T0) + uLowpass;
  float cB = dot(A0, T1);
  float cC = dot(B0, T1) + uLowpass;

  // DROP A SPLAT THAT WOULD SWALLOW THE VIEWPORT. After the frustum clamp
  // the remaining monsters are genuinely large gaussians very close to the
  // eye, where the flat quad this renderer draws cannot represent the
  // ellipse anyway - the linearisation has stopped meaning anything by then.
  // Measured on the real reconstruction, 1.18% of visible splats still
  // exceeded half the screen after clamping, and a few hundred of those
  // composite to flat colour over everything behind them. gsplat's tiled
  // rasteriser bounds this implicitly by tile count; a quad has to be told.
  float mx = max(cA, cC);
  if (mx > uMaxPx2) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); vCol = vec4(0.0);
                      vDelta = vec2(0.0); vConic = vec3(1.0, 0.0, 1.0); return; }

  float det = cA * cC - cB * cB;
  if (det <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); vCol = vec4(0.0);
                    vDelta = vec2(0.0); vConic = vec3(1.0, 0.0, 1.0); return; }
  vConic = vec3(cC, -cB, cA) / det;

  // Eigen decomposition of the 2x2, to lay the quad along the ellipse rather
  // than around its bounding box. The guard matters: when cB is zero and the
  // two eigenvalues coincide the eigenvector is undefined, normalize returns
  // NaN, and a NaN gl_Position takes the whole instance out silently.
  float mid = 0.5 * (cA + cC);
  float rad = sqrt(max(mid * mid - det, 0.0));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.0);
  vec2 e1 = vec2(cB, l1 - cA);
  e1 = (dot(e1, e1) > 1e-12) ? normalize(e1) : vec2(1.0, 0.0);
  vec2 e2 = vec2(-e1.y, e1.x);
  vec2 ax1 = e1 * (uSigma * sqrt(l1));
  vec2 ax2 = e2 * (uSigma * sqrt(l2));

  // gl_VertexID 0..3 -> (-1,-1) (1,-1) (-1,1) (1,1), a triangle strip quad.
  vec2 corner = vec2(float(gl_VertexID & 1) * 2.0 - 1.0,
                     float((gl_VertexID >> 1) & 1) * 2.0 - 1.0);
  vDelta = corner.x * ax1 + corner.y * ax2;

  vec4 clip = uProj * vpos;
  // vDelta is in the same focal-scaled units the projection produces, so it
  // becomes NDC by 2 / viewport, and clip space by a further factor of w.
  gl_Position = vec4(clip.xy + vDelta / uViewport * 2.0 * clip.w,
                     clip.z, clip.w);
  vCol = col;
}`;

  const SPLAT_FS = `#version 300 es
precision highp float;

in vec4 vCol;
in vec2 vDelta;
in vec3 vConic;
uniform float uAlphaMin;
out vec4 oCol;

void main() {
  // -0.5 * d^T Sigma^-1 d, with vConic = (a, b, c) the inverse's entries.
  float power = -0.5 * (vConic.x * vDelta.x * vDelta.x
                      + vConic.z * vDelta.y * vDelta.y)
                - vConic.y * vDelta.x * vDelta.y;
  if (power > 0.0) discard;
  float a = vCol.a * exp(power);
  if (a < uAlphaMin) discard;
  // PREMULTIPLIED. The blend is (ONE, ONE_MINUS_SRC_ALPHA), which is "over"
  // for premultiplied colour and is what a back to front pass wants; the
  // straight-alpha spelling of the same thing rounds differently once a few
  // hundred splats have accumulated on one pixel.
  oCol = vec4(vCol.rgb * a, a);
}`;

  /* -- the viewer -------------------------------------------------------- */

  function create(canvas, opts) {
    opts = opts || {};
    const V = {
      canvas: canvas || null,
      gl: null,
      failed: '',
      data: null,          // whatever parsePly returned
      name: '',            // what the operator loaded, for the status line
      when: '',            // when it was BUILT, if the caller knows
      loading: '',
      n: 0,
      order: null,         // Uint32Array, current draw order
      spare: null,         // the one in flight with the worker
      keys: null, counts: null,
      worker: null,
      sortWhere: 'none',
      sortMs: 0,
      sortSeq: 0,
      sortPending: false,
      sorts: 0,
      lastDir: null,
      lastEye: null,
      size: 1.0,
      ceil: opts.ceil == null ? 1e9 : opts.ceil,
      clear: null,
      tex: null,
      prog: null,
      loc: {},
      idxBuf: null,
      drawn: 0,
      // Set when a new order lands, so a caller running an idle draw loop can
      // tell a frame that would change something from one that would not.
      dirty: false,
    };

    /* ---- GL bring up. Everything that can refuse does so by name. ---- */
    function initGL() {
      if (V.gl || V.failed) return !!V.gl;
      if (!V.canvas || !V.canvas.getContext) {
        V.failed = 'there is no canvas to draw the reconstruction on';
        return false;
      }
      let gl = null;
      try {
        gl = V.canvas.getContext('webgl2', {
          antialias: false,          // the splats ARE the antialiasing
          alpha: false, depth: false, premultipliedAlpha: true,
        });
      } catch (err) { gl = null; }
      if (!gl) {
        V.failed = 'this browser has no WebGL2, which the splat renderer '
                 + 'needs (the point cloud view still works)';
        return false;
      }
      // RGBA32F is filterable nowhere and we never filter it - every fetch is
      // a texelFetch at an exact integer - but the extension is still worth
      // asking for so a driver that needs it enabled has it.
      gl.getExtension('OES_texture_float_linear');
      const vs = compile(gl, gl.VERTEX_SHADER, SPLAT_VS);
      const fs = compile(gl, gl.FRAGMENT_SHADER, SPLAT_FS);
      if (!vs || !fs) {
        V.failed = 'the splat shader would not compile on this GPU';
        return false;
      }
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.bindAttribLocation(prog, 0, 'aIndex');
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        V.failed = 'the splat shader would not link: '
                 + (gl.getProgramInfoLog(prog) || '').slice(0, 120);
        return false;
      }
      V.gl = gl;
      V.prog = prog;
      for (const k of ['uView', 'uProj', 'uViewport', 'uFocal', 'uSigma',
                       'uLowpass', 'uSize', 'uCeil', 'uMaxPx2', 'uTexW', 'uAlphaMin',
                       'uTexPos', 'uTexCovA', 'uTexCovB', 'uTexCol']) {
        V.loc[k] = gl.getUniformLocation(prog, k);
      }
      return true;
    }

    function compile(gl, kind, src) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        if (typeof console !== 'undefined') {
          console.error('splat shader:', gl.getShaderInfoLog(s));
        }
        return null;
      }
      return s;
    }

    /* The clear colour comes out of the stylesheet, exactly as app.js's
     * glClear does, so a theme change moves both canvases together and there
     * is no second copy of a colour to go stale. */
    function clearColour() {
      if (V.clear) return V.clear;
      let hex = '';
      try {
        hex = getComputedStyle(document.documentElement)
          .getPropertyValue('--bg').trim();
      } catch (err) { hex = ''; }
      const m = /^#([0-9a-f]{6})$/i.exec(hex);
      V.clear = m
        ? [parseInt(m[1].slice(0, 2), 16) / 255,
           parseInt(m[1].slice(2, 4), 16) / 255,
           parseInt(m[1].slice(4, 6), 16) / 255, 1.0]
        : [0.09, 0.106, 0.133, 1.0];
      return V.clear;
    }

    /* Call after the page theme changes. Without it the splat canvas keeps
     * the colour it read at boot and a light theme gets a dark rectangle
     * behind the room. */
    function forgetTheme() { V.clear = null; }

    function texW() { return TEX_W; }
    function texH(n) { return Math.max(1, Math.ceil(n / TEX_W)); }

    function upload() {
      const gl = V.gl, d = V.data;
      if (!gl || !d) return;
      const w = texW(), h = texH(d.n), cap = w * h;
      // Padding is zeroed by allocation and the padding indices are never
      // in the order buffer, so a partly filled last row costs a little
      // memory and can never be drawn.
      const pos = new Float32Array(cap * 4);
      const covA = new Float32Array(cap * 4);
      const covB = new Float32Array(cap * 2);
      const col = new Uint8Array(cap * 4);
      for (let i = 0; i < d.n; i++) {
        pos[i * 4] = d.pos[i * 3];
        pos[i * 4 + 1] = d.pos[i * 3 + 1];
        pos[i * 4 + 2] = d.pos[i * 3 + 2];
        covA[i * 4] = d.cov[i * 6];
        covA[i * 4 + 1] = d.cov[i * 6 + 1];
        covA[i * 4 + 2] = d.cov[i * 6 + 2];
        covA[i * 4 + 3] = d.cov[i * 6 + 3];
        covB[i * 2] = d.cov[i * 6 + 4];
        covB[i * 2 + 1] = d.cov[i * 6 + 5];
        col[i * 4] = d.rgba[i * 4];
        col[i * 4 + 1] = d.rgba[i * 4 + 1];
        col[i * 4 + 2] = d.rgba[i * 4 + 2];
        col[i * 4 + 3] = d.rgba[i * 4 + 3];
      }
      V.tex = {
        pos: mkTex(gl, gl.RGBA32F, gl.RGBA, gl.FLOAT, w, h, pos),
        covA: mkTex(gl, gl.RGBA32F, gl.RGBA, gl.FLOAT, w, h, covA),
        covB: mkTex(gl, gl.RG32F, gl.RG, gl.FLOAT, w, h, covB),
        col: mkTex(gl, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, w, h, col),
        w, h,
      };
      if (!V.idxBuf) V.idxBuf = gl.createBuffer();
    }

    function mkTex(gl, internal, fmt, type, w, h, data) {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, fmt, type, data);
      return t;
    }

    /* ---- data in ---- */

    function setData(d, meta) {
      V.data = d;
      V.n = d ? d.n : 0;
      V.name = (meta && meta.name) || V.name;
      V.when = (meta && meta.when) || '';
      V.loading = '';
      V.lastDir = null;
      V.lastEye = null;
      V.sorts = 0;
      if (!d) { V.order = null; return; }
      V.order = new Uint32Array(d.n);
      V.spare = new Uint32Array(d.n);
      // Identity to start with, so the very first frame draws something
      // truthful in an arbitrary order rather than nothing at all while the
      // first sort is in flight.
      for (let i = 0; i < d.n; i++) V.order[i] = i;
      V.keys = new Float64Array(d.n);
      V.counts = new Uint32Array(SORT_BUCKETS);
      V.worker = makeSortWorker(onSorted);
      V.sortWhere = V.worker ? 'worker' : 'main thread';
      if (V.worker) {
        // The worker gets its own copy of the centres. A transfer would take
        // them away from the main thread, which still needs them for the
        // fallback path and for `bounds`.
        V.worker.postMessage({ cmd: 'data', pos: d.pos.slice(0), n: d.n,
                               buckets: SORT_BUCKETS });
      }
      if (initGL()) upload();
    }

    function onSorted(msg) {
      if (!msg || !msg.order) return;
      V.sortPending = false;
      V.sortMs = msg.ms;
      V.sorts++;
      // Swap: what came back becomes the draw order, what was drawn becomes
      // the buffer we lend the worker next time. No allocation per sort.
      const old = V.order;
      V.order = msg.order;
      V.spare = old;
      V.dirty = true;
    }

    /* ---- sorting ---- */

    function maybeSort(fwd, eye) {
      if (!V.data || !V.n) return;
      const moved = !V.lastEye || Math.hypot(eye[0] - V.lastEye[0],
                                             eye[1] - V.lastEye[1],
                                             eye[2] - V.lastEye[2]) > SORT_MOVE_M;
      let turned = true;
      if (V.lastDir) {
        const c = fwd[0] * V.lastDir[0] + fwd[1] * V.lastDir[1]
                + fwd[2] * V.lastDir[2];
        turned = c < Math.cos(SORT_ANGLE_RAD);
      }
      if (!moved && !turned) return;
      if (V.sortPending) return;         // one in flight is enough
      V.lastDir = fwd.slice(0, 3);
      V.lastEye = eye.slice(0, 3);
      // Depth grows AWAY from the eye along the view direction, so the key is
      // the dot with forward. The eye offset is a constant across every
      // gaussian and would only shift lo and hi together, so it is left out.
      if (V.worker) {
        V.sortPending = true;
        V.worker.postMessage({ cmd: 'sort', dx: fwd[0], dy: fwd[1], dz: fwd[2],
                               order: V.spare, seq: ++V.sortSeq },
                             [V.spare.buffer]);
        V.spare = null;                  // it belongs to the worker now
      } else {
        const t0 = now();
        splatSort(V.data.pos, V.n, fwd[0], fwd[1], fwd[2],
                  V.order, V.keys, V.counts);
        V.sortMs = now() - t0;
        V.sorts++;
        V.dirty = true;
      }
    }

    function now() {
      return (typeof performance !== 'undefined' && performance.now)
        ? performance.now() : Date.now();
    }

    /* ---- draw ----
     *
     * `c` is the camera, and every field of it comes FROM THE CALLER:
     *
     *   { view, proj, fwd, eye, viewport: [w, h] }
     *
     * view and proj are app.js's own m4LookAt and m4Perspective output, fwd
     * and eye are camBasis().f and .eye. Nothing here derives a camera, and
     * `checkMatrices` below is how a caller proves it handed over the pair
     * that multiplies out to the MVP the point shader is using.
     */
    function draw(c) {
      V.drawn = 0;
      if (!initGL()) return 0;
      const gl = V.gl;
      const vw = (c.viewport && c.viewport[0]) || V.canvas.width || 1;
      const vh = (c.viewport && c.viewport[1]) || V.canvas.height || 1;
      gl.viewport(0, 0, vw, vh);
      gl.clearColor.apply(gl, clearColour());
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (!V.data || !V.n || !V.tex) return 0;

      maybeSort(c.fwd, c.eye);
      if (!V.order) return 0;

      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      // Premultiplied "over", back to front. NOT (SRC_ALPHA, ONE_MINUS_SRC_
      // ALPHA): the fragment shader already multiplied, and doing it twice
      // darkens every overlap.
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA,
                           gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      gl.useProgram(V.prog);
      gl.uniformMatrix4fv(V.loc.uView, false, c.view);
      gl.uniformMatrix4fv(V.loc.uProj, false, c.proj);
      gl.uniform2f(V.loc.uViewport, vw, vh);
      // One focal for both axes: square pixels, and the width falls out of
      // the viewport scaling in the shader. Derived from the caller's own
      // fov so there is no second field of view on this page.
      gl.uniform1f(V.loc.uFocal, 0.5 * vh / Math.tan(c.fov / 2));
      gl.uniform1f(V.loc.uSigma, SIGMA_CUTOFF);
      gl.uniform1f(V.loc.uLowpass, LOWPASS_PX2);
      gl.uniform1f(V.loc.uSize, V.size);
      // Half the viewport's shorter side, squared: a splat whose one-sigma
      // extent is larger than that is covering the screen on its own.
      const halfMin = 0.5 * Math.min(vw, vh);
      gl.uniform1f(V.loc.uMaxPx2, halfMin * halfMin);
      gl.uniform1f(V.loc.uCeil, V.ceil);
      gl.uniform1f(V.loc.uAlphaMin, ALPHA_MIN);
      gl.uniform1i(V.loc.uTexW, V.tex.w);
      const units = [['uTexPos', V.tex.pos], ['uTexCovA', V.tex.covA],
                     ['uTexCovB', V.tex.covB], ['uTexCol', V.tex.col]];
      for (let i = 0; i < units.length; i++) {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, units[i][1]);
        gl.uniform1i(V.loc[units[i][0]], i);
      }

      gl.bindBuffer(gl.ARRAY_BUFFER, V.idxBuf);
      // The order changes every sort and nothing else does, so this is the
      // only per frame upload: 4 bytes a gaussian.
      gl.bufferData(gl.ARRAY_BUFFER, V.order, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
      gl.vertexAttribDivisor(0, 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, V.n);
      gl.disable(gl.BLEND);
      V.drawn = V.n;
      return V.n;
    }

    /* ---- honest status --------------------------------------------------
     *
     * One sentence, always, and it names WHICH refusal it was. The console
     * draws this with cloudMessage; anything that returns '' here means the
     * view is genuinely showing a reconstruction and needs no apology. */
    function statusText() {
      if (V.failed) return V.failed;
      if (V.loading) return V.loading;
      if (!V.data || !V.n) {
        return 'No splat reconstruction loaded. This view shows a photorealistic '
             + 'room built offline from the recorded camera frames; import a '
             + '.ply to see one.';
      }
      return '';
    }

    function status() {
      return {
        ok: !!(V.gl && V.data && V.n),
        failed: V.failed,
        loading: V.loading,
        n: V.n,
        name: V.name,
        when: V.when,
        bounds: V.data ? V.data.bounds : null,
        // What to FRAME on. See parsePly: the full box is stretched by
        // floaters and is not where the room is.
        core: V.data ? (V.data.core || V.data.bounds) : null,
        // The capture path, empty when the file carries none.
        views: V.data ? (V.data.views || []) : [],
        axis: V.data ? V.data.axis : null,
        sortWhere: V.sortWhere,
        sortMs: V.sortMs,
        sorts: V.sorts,
        sortPending: V.sortPending,
        bytes: V.data ? V.data.bytes : 0,
        text: statusText(),
      };
    }

    /* ---- the guard against a second camera model ------------------------
     *
     * Hand it the view and proj that were handed to `draw`, plus the MVP
     * app.js built for its own point shader, and it says whether they are
     * the same camera. This is the only thing standing between this module
     * and CLAUDE.md 13.7 item 4, where a viewer drew a fan that looked
     * entirely normal and pointed somewhere the robot never looked. It costs
     * 128 multiplies and is meant to be called once on load, not per frame.
     *
     * Tolerance is on the largest absolute element difference. Both sides
     * are Float32Array products of the same numbers in a different
     * association order, so the honest floor is a few ulps of the largest
     * element; 1e-3 relative is four orders of magnitude below any real
     * mistake (a transpose, a sign, a missing aspect term) and above the
     * rounding.
     */
    function checkMatrices(view, proj, mvp, tol) {
      const m = mul4(proj, view);
      let worst = 0, scale = 0;
      for (let i = 0; i < 16; i++) {
        worst = Math.max(worst, Math.abs(m[i] - mvp[i]));
        scale = Math.max(scale, Math.abs(mvp[i]));
      }
      const lim = (tol == null ? 1e-3 : tol) * Math.max(scale, 1e-6);
      return { ok: worst <= lim, worst, scale, limit: lim };
    }

    Object.assign(V, {
      initGL, setData, draw, status, statusText, checkMatrices, forgetTheme,
      setSize(s) { V.size = s > 0 ? s : 1; },
      setCeil(z) { V.ceil = Number.isFinite(z) ? z : 1e9; },
      setLoading(text) { V.loading = text || ''; },
      dispose() {
        if (V.worker) { V.worker.terminate(); V.worker = null; }
        V.data = null; V.n = 0; V.order = null; V.tex = null;
      },
    });
    return V;
  }

  /* Column major 4x4 product, the same association app.js's m4Mul uses. It
   * is here only for checkMatrices; nothing in the render path builds a
   * matrix. */
  function mul4(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1]
                     + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }

  /* Fetch a .ply from the robot, with progress, because a 200 MB file over a
   * LAN is tens of seconds and a console that says nothing during it is
   * indistinguishable from one that has hung. */
  function fetchPly(url, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('GET', url, true);
      xhr.responseType = 'arraybuffer';
      xhr.onprogress = (e) => {
        if (onProgress) onProgress(e.loaded, e.lengthComputable ? e.total : 0);
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
        else reject(new Error('the robot answered ' + xhr.status
                              + ' for ' + url));
      };
      xhr.onerror = () => reject(new Error('could not reach ' + url));
      xhr.send();
    });
  }

  const API = {
    VERSION: 1,
    create, parsePly, parsePlyHeader, covFromScaleRot, splatSort,
    projectCov2D, fetchPly, mul4,
    AXES, SH_C0, LOWPASS_PX2, SIGMA_CUTOFF, SORT_BUCKETS, MAX_SPLATS,
    TEX_W, ALPHA_MIN, SPLAT_VS, SPLAT_FS, REQUIRED,
  };
  if (typeof globalThis !== 'undefined') globalThis.Splat = API;
})();
