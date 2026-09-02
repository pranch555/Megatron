/* js_stub_dom.mjs - the smallest DOM that lets web/app.js finish loading.
 *
 * ONE COPY, shared by every node-side harness, on purpose. Two harnesses each
 * carrying their own stub is two stubs that drift, and a stub that drifts
 * does not fail loudly - it makes app.js take a path the browser never takes
 * and then reports a clean pass on code nobody ran.
 *
 * `loadApp(exports)` runs web/app.js for real inside a vm context and hands
 * back the internals named in `exports`, plus the sandbox itself. Everything
 * app.js reaches for at load time has to exist here, so adding a browser API
 * to app.js means adding it here too - which is the point: the failure is a
 * ReferenceError on the next test run rather than a silent divergence.
 */

import { readFileSync } from 'node:fs';
import { createContext, runInContext } from 'node:vm';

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
    // 2d ONLY. Returning the 2-D stub for a 'webgl' request would hand
    // app.js an object that answers truthily and then explodes on the first
    // gl call; null is what a browser without WebGL actually does, and it is
    // the path the cloud decoder has to survive anyway.
    getContext(kind) {
      if (kind && kind !== '2d') return null;
      return (this._ctx ||= makeCtx2d());
    },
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

function makeSandbox() {
 const sandbox = {
  document,
  window: { addEventListener() {}, devicePixelRatio: 1 },
  navigator: { serviceWorker: undefined },
  location: { protocol: 'http:', host: '127.0.0.1:8080', search: '' },
  performance: { now: () => 0 },
  requestAnimationFrame() {},      // never actually paint
  setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
  TextDecoder, URLSearchParams, Math, JSON, console,
  Uint8Array, Uint8ClampedArray, Int16Array, Float32Array,
  DataView, Number, Map, Set, String, Array, Boolean,
  WebSocket: class {
    constructor() { this.readyState = 0; }
    send() {} close() {}
  },
};
 sandbox.__nodes = nodes;
 sandbox.window.window = sandbox.window;
 sandbox.globalThis = sandbox;
 return sandbox;
}

/* `names` are identifiers declared at app.js's top level. Function statements
 * would be reachable from the context anyway, but `const` ones (S, COLOR, the
 * camera) are not, so every export is handed out through one explicit line
 * rather than half of them working by accident. */
export function loadApp(names) {
  const appSrc = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');
  const sandbox = makeSandbox();
  const ctx = createContext(sandbox);
  runInContext(appSrc + `\n;globalThis.__t = { ${names.join(', ')} };`, ctx,
               { filename: 'app.js' });
  return { t: sandbox.__t, sandbox, nodes: sandbox.__nodes };
}

