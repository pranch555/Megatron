# SPLAT_VIEWER.md - wiring `web/splat.js` into the console

A 3D Gaussian Splatting viewer for the tank console: a photorealistic
reconstruction of the room, built offline on a machine with a GPU from the
frames `camera_session.py` records, loaded into the same Cloud view, orbited
with the same camera.

Three files were added and **nothing existing was edited**:

| file | what it is |
|---|---|
| `web/splat.js` | the module. One classic script, no CDN, no build step |
| `tests/js_splat.mjs` | the node harness, run against the real `app.js` |
| `tests/test_splat_viewer.py` | the python side and the fixtures |

`web/app.js`, `web/index.html`, `web/style.css` and `web/sw.js` are
**untouched**, and `tests/test_splat_viewer.py` section 5 asserts that they
stay untouched until someone deliberately wires this in. The module installs
no listener, takes no element and touches no console state; it publishes one
global, `Splat`, and is inert until something calls it.

---

## 1. What it is, and what it is not

It is a FILE, made at a moment in the past. Like the built cloud
(`app.js paintCloudSource`) it does not update as the robot drives, it is not
a map, and nothing in it reaches the policy. **Do not read a good
reconstruction as evidence that the tank can drive**, exactly as
`WEB_CONSOLE.md` already says of the point cloud.

The point cloud stays the instrument for "is the map wrong". A voxel is a
voxel and a wall of them reads as a wall of them; that is the property that
makes the height ramp a good tool and a bad picture. The splat view is the
picture.

---

## 2. The wiring, exactly

Five files change. Every edit is small and each one is separable: the module
does nothing at all until step 3 calls `draw`.

### 2.1 `web/index.html`

**a. the canvas**, immediately before `#cloud-canvas` (line 71), so the two
sit in the same stacking slot and the 2-D overlay canvas stays on top of
both:

```html
    <!-- The splat reconstruction renders on its own WebGL2 canvas, in the
         same slot as the point cloud and never at the same time. A canvas
         can hold only ONE context type and #cloud-canvas already holds a
         WebGL1 one, so this cannot share it. -->
    <canvas id="splat-canvas" aria-hidden="true" hidden></canvas>
```

**b. the script**, before `app.js` (line 374):

```html
<script src="splat.js"></script>
<script src="app.js"></script>
```

**c. a chip in `#cloud-bar`**, next to the Live/Built one, because which of
the two things the operator is looking at has to be stated rather than
inferred from how it looks:

```html
      <button id="cloud-splat" class="chip" type="button"
              aria-pressed="false">Splat</button>
      <input id="splat-file" type="file" accept=".ply" hidden>
```

### 2.2 `web/style.css`

One rule, a copy of `#cloud-canvas`'s (line 253). Same z-index: the two are
never both visible.

```css
#splat-canvas {
  position: absolute; inset: 0; z-index: 1;
  display: block; width: 100%; height: 100%;
  pointer-events: none;
}
#splat-canvas[hidden] { display: none; }
```

### 2.3 `web/app.js`

**a. ONE derivation of the camera.** This is the edit that matters most, and
it is behaviour-identical: `camMVP` already computed `m4Mul(proj, lookAt)`,
this just hands out the two halves as well. Replace `camMVP` (line 1089):

```js
/* The camera, as its two halves. The splat renderer needs the VIEW matrix
 * on its own - the covariance projection is a linearisation about a point in
 * view space and the MVP has already thrown that frame away - so the pair is
 * built here, once, and camMVP is their product. A second derivation of this
 * is CLAUDE.md 13.7 item 4: a viewer that looked entirely normal while
 * drawing where the robot never looked. */
function camViewProj() {
  const b = camBasis();
  const near = clamp(cam.dist * 0.01, 0.004, 1.0);
  const far = cam.dist * 20 + 200;
  return {
    b,
    view: m4LookAt(b.eye, [cam.tx, cam.ty, cam.tz], b.u),
    proj: m4Perspective(cam.fov, Math.max(W, 1) / Math.max(H, 1), near, far),
  };
}

function camMVP() {
  const vp = camViewProj();
  return m4Mul(vp.proj, vp.view);
}
```

**b. the viewer, made lazily** (near the other `gl` state, around line 1237):

```js
const splatCanvas = $('splat-canvas');
let splat = null, splatChecked = false;

function splatViewer() {
  if (!splat && typeof Splat !== 'undefined' && splatCanvas) {
    splat = Splat.create(splatCanvas, { ceil: cam.ceil });
  }
  return splat;
}
```

**c. `drawCloudScene`** (line 1436). Two changes only: draw the splat instead
of the points when the mode is on, and let its own status line explain itself.

```js
function drawCloudScene() {
  const st = S.state;
  if (cam.follow && st && st.pose) { cam.tx = st.pose.x; cam.ty = st.pose.y; }
  const vp = camViewProj();
  const mvp = m4Mul(vp.proj, vp.view);
  const v = S.splatOn ? splatViewer() : null;
  if (v) {
    v.setCeil(cam.ceil);
    v.draw({ view: vp.view, proj: vp.proj, fwd: vp.b.f, eye: vp.b.eye,
             fov: cam.fov,
             viewport: [splatCanvas.width, splatCanvas.height] });
    // ONCE. Proves the pair handed to the splat renderer multiplies out to
    // the matrix the point shader is using, rather than trusting that it
    // does. Costs 128 multiplies, and it is the whole defence against this
    // view growing a second camera.
    if (!splatChecked) {
      splatChecked = true;
      const r = v.checkMatrices(vp.view, vp.proj, mvp);
      if (!r.ok) toast('the splat camera disagrees with the map camera', 'bad');
    }
  } else if (!S.splatOn) {
    drawCloudGL(mvp);
  }

  ctx.clearRect(0, 0, W, H);
  /* ... every existing line from `if (!gl)` down to drawCrop() unchanged ... */

  // and where the messages are chosen, BEFORE the existing chain:
  if (S.splatOn) {
    const msg = v ? v.statusText()
                  : 'splat.js did not load, so there is no reconstruction view';
    if (msg) cloudMessage(msg);
  } else if (S.cloudSrc === 'built' && (!shown || !shown.n)) {
    /* ... existing chain unchanged ... */
  }
}
```

Note `drawCloudScene`'s early return `if (!gl) { cloudMessage(...); return; }`
is about the POINT renderer. In splat mode a browser can legitimately have
WebGL2 and no usable WebGL1 path in this page; guard that early return with
`if (!gl && !S.splatOn)` or the splat view is hidden behind a message about a
different renderer.

**d. `resize`** (line 2078), beside the `cloudCanvas` block:

```js
  if (splatCanvas) {
    splatCanvas.width = Math.round(W * dpr);
    splatCanvas.height = Math.round(H * dpr);
  }
```

**e. the toggle**, wherever the other cloud-bar chips are bound:

```js
$('cloud-splat').addEventListener('click', () => {
  S.splatOn = !S.splatOn;
  splatCanvas.hidden = !S.splatOn;
  cloudCanvas.hidden = S.splatOn || S.viewMode !== 'cloud';
  $('cloud-splat').classList.toggle('seg-on', S.splatOn);
  $('cloud-splat').setAttribute('aria-pressed', String(S.splatOn));
  // The height key names what the point colour means and means nothing here.
  $('cloud-legend').hidden = S.splatOn;
  if (S.splatOn && !splatViewer()) toast('splat.js did not load', 'bad');
});
```

`setViewMode` also has to hide `splat-canvas` on the way out to the map view,
next to its existing `cloudCanvas.hidden = !on`.

**f. loading a file**:

```js
$('splat-file').addEventListener('change', async (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  const v = splatViewer();
  if (!v) { toast('splat.js did not load', 'bad'); return; }
  v.setLoading('Reading ' + f.name + '...');
  try {
    const buf = await f.arrayBuffer();
    // 'identity' if the reconstruction was already levelled into the odom
    // frame. See section 4 before choosing anything else.
    const d = Splat.parsePly(buf, { axis: 'identity' });
    v.setData(d, { name: f.name, when: new Date(f.lastModified).toLocaleString() });
    toast(d.n.toLocaleString() + ' gaussians', 'good');
  } catch (err) {
    v.setLoading('');
    toast(String(err.message).slice(0, 140), 'bad');
  }
});
```

### 2.4 `web/sw.js` - and this one is not optional

Two edits, and the second is the one that would bite:

```js
const CACHE_VERSION = 'tank-console-v3-6';        // bumped, per its own note
const SHELL = ['./', 'index.html', 'style.css', 'app.js', 'splat.js',
               'manifest.webmanifest', 'icon.svg', 'icon-192.png', 'icon-512.png'];
```

and in the `fetch` handler, beside the `/api` and `/ws` skips:

```js
  // NEVER cache a reconstruction. The handler below caches every successful
  // GET, and a 700 MB .ply put through it either blows the browser's storage
  // quota or evicts the shell to make room - which turns "I loaded a big
  // room once" into "the console no longer opens offline".
  if (url.pathname.endsWith('.ply')) return;
```

### 2.5 `run_all_tests.py`

One line in the table, in the same shape as its neighbours:

```python
    ("test_splat_viewer.py",
     "the gaussian splat viewer: PLY decode, covariance projection, sort", []),
```

Left undone here on purpose: that file is shared and other work is in flight
in this repo.

---

## 3. Serving the file: prefer the file picker

`webserver._static` reads the whole file into memory with a single
`fh.read()` and supports no range requests. Handing it a 700 MB `.ply` means
700 MB of Jetson RAM in one allocation, on the machine that is also running
the control loop.

So:

- **the file picker is the primary path.** The operator's browser reads the
  file off their own laptop and nothing crosses the robot at all. The
  reconstruction comes off the DGX, so it is already on a machine near the
  operator rather than on the tank.
- `Splat.fetchPly(url, onProgress)` exists and works, and is fine for a
  decimated room of a few tens of MB dropped into `web/`. It is the wrong
  tool for a full-resolution one, and there is no guard in `webserver.py`
  that would stop you finding that out during a drive.

---

## 4. The axis convention, and how to tell you got it wrong

The console's world is the odom frame: **Z up, metres**, floor at z = 0,
which is the same requirement `WEB_CONSOLE.md` already puts on an imported
survey.

**A file trained from `session_to_colmap.py` needs `identity`, and that is
why it is the default.** That tool writes its COLMAP model with the WORLD in
the odom frame - only the per-camera optical frame is the usual X right, Y
down, Z forward - so a trainer fed by it emits gaussians already levelled,
already in metres, already the right way up. The other two entries below are
for a reconstruction that came from somewhere else.

`parsePly(buf, { axis })` takes one of:

| axis | maps | when |
|---|---|---|
| `identity` | unchanged | the reconstruction was already levelled into odom |
| `yup_to_zup` | `(x, y, z) -> (x, -z, y)` | Y-up, the same transform CLAUDE.md section 6 uses for the Polycam scan |
| `colmap_to_zup` | `(x, y, z) -> (x, z, -y)` | straight out of COLMAP / the reference trainer, which is Y down |

The transform rotates the **covariance as well as the centre**. Rotating the
centres alone stands the room upright and leaves every gaussian lying on its
side, which reads as motion blur rather than as an axis bug, and that is the
failure worth knowing about because nothing on screen names it.

`status().bounds` is the check that costs nothing: a levelled room has
`z0` near 0 and `z1` near the ceiling height, and the two horizontal spans
are the room. If `bounds.y` runs from -2.8 to 0 you have a Y-down file.

**None of this has been run against a real reconstruction.** There was no
`.ply` from a trainer to hand; every check in the suite is against a
synthetic file this repo generates.

---

## 5. Performance, measured

Sort and parse are measured on this Mac (M-series, node 22, single thread).
The GPU side is **not** measured and is marked as an estimate.

```
   gaussians    parse      packed     sort per       file on disk
                           arrays     re-sort        (62 properties)
     100 000     64 ms      4 MB      0.7 ms            24.8 MB
     500 000    303 ms     20 MB      2.8 ms           124 MB
   1 000 000    564 ms     40 MB      5.9 ms           248 MB
   3 000 000   1830 ms    120 MB     17.4 ms           744 MB
```

Both are linear, as a counting sort and a strided DataView walk should be:
about 1.6 M gaussians per second parsed and 170 M per second sorted.

**Where the limits actually are**, in the order they bite:

1. **Memory, not speed.** Node's RSS peaked at 1.7 GB while parsing the 3 M
   file, because the whole 744 MB `ArrayBuffer` is live at once alongside the
   output. A phone will fail here long before the GPU does. The packed
   arrays themselves are only 40 bytes a gaussian; it is the input buffer
   that hurts, and it is freed as soon as the parse returns.
2. **GPU fill rate. ESTIMATE, NOT MEASURED.** Each gaussian is an instanced
   quad covering 3 sigma, so a splat that is 8 px across costs about 2300
   blended fragments. At a million gaussians with heavy overlap that is well
   past what an integrated GPU sustains at 60 Hz. A laptop dGPU should hold
   60 Hz to a few hundred thousand and fall to the 20s to 30s at a million;
   the Jetson's own browser, if anyone points one at this, will be far worse.
   **Nobody has run this on a GPU yet.** Report what you see rather than
   believing this paragraph.
3. **The sort stops fitting a frame at about 2.8 M** (16.7 ms). It runs in a
   worker, so past that the frame rate does not drop, the ORDER lags by one
   sort during a fast orbit. That shows as briefly wrong compositing while
   spinning, not as a stutter.
4. **VRAM** is 44 bytes a gaussian in four textures plus 4 bytes of index
   buffer: 48 MB at a million, 144 MB at three.

Practical reading: **decimate to about 500 k for a room this size.** It is
2.8 ms a sort, 20 MB of arrays, 24 MB of VRAM, and it will hold 60 Hz nearly
everywhere.

Two costs that are deliberately paid:

- the sort fires when the camera turns more than **0.5 degrees** or the eye
  moves more than **5 cm**, not every frame. A slow orbit re-sorts about once
  in three frames.
- one **index buffer upload per sort**, 4 bytes a gaussian. That is why the
  gaussians live in textures: reordering per-instance attributes instead
  would be 40 MB a sort at a million.

---

## 6. What was verified, and what was not

`python3 tests/test_splat_viewer.py` - **all checks pass**, 68 of them
(34 in python against the file and the fixtures, 34 in node against the real
`app.js` and the real `splat.js`).

Verified by measurement, not by reading:

- **the PLY decodes to the numbers python wrote**, centre for centre,
  covariance for covariance, byte for byte on the colours, from a fixture
  whose properties are in a deliberately awkward order with unused ones
  before, between and after the ones that matter. That pins the two
  conventions nothing in the file announces: scales are logarithms and
  `rot_0` is the quaternion's `w`.
- **one camera.** `proj * view` is the same matrix `app.js camMVP()` hands
  its point shader (worst relative element 0, four camera poses including
  rolled and looking straight down), and a gaussian centre projected through
  the splat path lands on the **same pixel** `app.js project()` puts it on,
  worst **1.4e-4 px** on an 800 x 600 canvas.
- **the screen-space covariance is the linearisation it claims to be**,
  twice over: its Jacobian matches finite differences of the real pixel
  projection to **1.5e-10** relative, and the whole projected 2x2 matches a
  400 000 sample Monte Carlo of the actual projected cloud to **0.23%**,
  against a 0.22% sampling floor. Neither check shares a line with the code
  under test.
- **the sort is a permutation and it is furthest first**, zero inversions
  over 20 000 gaussians, including the degenerate all-one-depth case.
- **the bytes that reach the GPU are the sorted order**, read back out of a
  recording WebGL2 stand-in, with divisor 1, one instanced quad per gaussian,
  depth test off and the premultiplied blend the fragment shader is written
  for.
- **the refusals are loud and they name the fault**: a PLY with no
  `opacity`, a truncated PLY, a file that is not a PLY, no file loaded, no
  WebGL2. Each comes back as a sentence.

**NOT verified, and this is the whole GPU half:**

- **NO GPU HAS EVER RUN THIS SHADER.** The GLSL cannot be executed under
  node. `projectCov2D` in JS is tested and the vertex shader is a line for
  line transcription of it; a transcription error is the residual risk and it
  would show as visibly wrong splat SHAPES on the first file that is loaded,
  which is at least loud. `tests/test_splat_viewer.py` section 4 greps the
  shader for the same terms and is labelled as a grep, because a grep tests
  the prose (CLAUDE.md 14.10).
- **no real reconstruction has been loaded.** Every fixture is synthetic.
- **the Web Worker path has never run.** Node has no `Worker`, so the suite
  exercises the main-thread fallback and asserts the module SAYS which one it
  took (`status().sortWhere`). The worker source is built from
  `splatSort.toString()`, so it is the same sort, but the message plumbing
  around it is untested.
- **no browser has loaded the page.** Nothing here has been integrated.

---

## 7. Judgment calls left open, because they are yours

1. **WebGL2 is required, with no WebGL1 fallback.** A fallback would need
   float textures through extensions, `ANGLE_instanced_arrays`, and a second
   shader - a second renderer with its own bugs, for browsers that have not
   shipped since 2021. The module says "this browser has no WebGL2" and names
   the point cloud as still working. Say if you would rather have the
   fallback.
2. **Spherical harmonics past band 0 are ignored.** They are 45 more floats
   per gaussian, 4x the file, for a view-dependent shimmer on specular
   surfaces. The parser steps over them by stride, so adding them later is a
   parse change and a texture, not a redesign.
3. **A splat mode versus a fourth cloud source.** The wiring above adds a
   `Splat` toggle beside `Live`/`Built`. The alternative is to make it a
   third value of `S.cloudSrc`, which is tidier in the state and messier in
   `curCloud()`, since a splat has no slots, no epoch and no deletions. I
   picked the toggle; it touches less of `app.js`.
4. **`cloudMessage` hardcodes `rgba(243,245,249,0.72)`** (`app.js` line 1481),
   which is a dark-theme colour, and `style.css` currently defines only the
   one palette. The splat module reads `--bg` from the stylesheet rather than
   restating it, so its clear colour follows a theme, but the message text
   would not. Pre-existing, not touched.
5. **Drawing splats and points together** was not built. They would need one
   depth pass to interleave correctly and the point cloud writes no usable
   depth for transparent splats. Two modes, one at a time.
6. **A `Fit` for the splat view.** `app.js fitCloud()` reads `curCloud()`,
   which knows nothing about a splat. `status().bounds` carries exactly the
   box it would need, so this is a few lines - but it is a few lines in
   `app.js`, so it is left for the integration.
