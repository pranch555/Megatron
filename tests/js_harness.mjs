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
 *
 * Prints JSON on stdout: {"ok": bool, "reason": str, ...}
 */

import { readFileSync } from 'node:fs';
import { createContext, runInContext } from 'node:vm';

const [packedPath, expectedPath] = process.argv.slice(2);
const appSrc = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');

/* -- the smallest DOM that lets app.js finish loading -------------------- */

function makeCtx2d() {
  return {
    setTransform() {}, clearRect() {}, fillRect() {}, save() {}, restore() {},
    beginPath() {}, moveTo() {}, lineTo() {}, arc() {}, rect() {}, fill() {},
    stroke() {}, closePath() {}, translate() {}, rotate() {}, setLineDash() {},
    drawImage() {},
    createImageData: (w, h) => ({ width: w, height: h,
                                  data: new Uint8ClampedArray(w * h * 4) }),
    putImageData(img) { this._img = img; },
  };
}

function el(tag = 'div') {
  const node = {
    tagName: tag, textContent: '', innerHTML: '', value: '', hidden: false,
    disabled: false, checked: false, className: '', width: 300, height: 300,
    clientWidth: 300, clientHeight: 300, style: {}, dataset: {}, options: [],
    _ctx: null, _attrs: {}, _listeners: {},
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); },
      contains(c) { return this._s.has(c); },
      toggle(c, on) { if (on === undefined) on = !this._s.has(c);
                      on ? this._s.add(c) : this._s.delete(c); return on; },
    },
    setAttribute(k, v) { this._attrs[k] = v; },
    getAttribute(k) { return this._attrs[k]; },
    addEventListener(k, fn) { (this._listeners[k] ||= []).push(fn); },
    removeEventListener() {},
    appendChild(c) { this.options.push(c); return c; },
    removeChild() {}, remove() {},
    querySelector: () => el(), querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 300, height: 300 }),
    getContext() { return (this._ctx ||= makeCtx2d()); },
    hasPointerCapture: () => true, setPointerCapture() {},
    matches: () => false, focus() {},
  };
  return node;
}

const nodes = new Map();
const document = {
  getElementById(id) {
    if (!nodes.has(id)) nodes.set(id, el());
    return nodes.get(id);
  },
  createElement: (tag) => el(tag),
  querySelector: () => el(),
  querySelectorAll: () => [],
  addEventListener() {},
  activeElement: null,
};

const sandbox = {
  document,
  window: { addEventListener() {}, devicePixelRatio: 1 },
  navigator: { serviceWorker: undefined },
  location: { protocol: 'http:', host: '127.0.0.1:8080', search: '' },
  performance: { now: () => 0 },
  requestAnimationFrame() {},      // never actually paint
  setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
  TextDecoder, URLSearchParams, Math, JSON, console,
  Uint8Array, Uint8ClampedArray, DataView, Number, Map, Set, String, Array,
  WebSocket: class {
    constructor() { this.readyState = 0; }
    send() {} close() {}
  },
};
sandbox.window.window = sandbox.window;
sandbox.globalThis = sandbox;

const ctx = createContext(sandbox);
// Expose what the test needs. app.js declares these as function statements and
// `S` as a const, so the const has to be handed out explicitly.
runInContext(appSrc + '\n;globalThis.__t = { onMapFrame, S, COLOR };', ctx,
             { filename: 'app.js' });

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

  out({ ok: true, cells: got.length, width: w, height: h,
        header: map.header.rev });
} catch (err) {
  out({ ok: false, reason: `${err.name}: ${err.message}` });
}
