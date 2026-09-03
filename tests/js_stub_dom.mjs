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

/* -- a recording, byte-accurate stand-in for WebGL ------------------------
 *
 * Off by default, because `getContext('webgl')` returning null is what a
 * browser without WebGL actually does and app.js has to survive that path.
 * Turned on, it is the only way to check the claims that live in GPU memory
 * rather than in a variable: that an uploaded colour really carries a zero
 * confidence, and that a retired slot really has the sentinel written over
 * its position. Both of those are invisible to every other kind of test, and
 * a dead voxel that is still drawn looks exactly like a live one.
 *
 * It stores buffers as real byte arrays and copies sub-data at the offsets it
 * is given, so an off-by-one in a slot offset fails here rather than showing
 * up as one stray point in a room.
 */
export function makeFakeGL() {
  const K = {
    ARRAY_BUFFER: 0x8892, DYNAMIC_DRAW: 0x88E8, STATIC_DRAW: 0x88E4,
    FLOAT: 0x1406, UNSIGNED_BYTE: 0x1401, POINTS: 0x0000,
    COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100, DEPTH_TEST: 0x0B71,
    VERTEX_SHADER: 0x8B31, FRAGMENT_SHADER: 0x8B30,
    COMPILE_STATUS: 0x8B81, LINK_STATUS: 0x8B82,
  };
  const buffers = [];
  let bound = null;
  const gl = Object.assign({}, K, {
    shaders: [], uniforms: {}, draws: [], attribs: {}, buffers,
    createShader(kind) { const s = { kind, src: '' }; gl.shaders.push(s); return s; },
    shaderSource(s, src) { s.src = src; },
    compileShader() {},
    getShaderParameter() { return true; },
    getShaderInfoLog() { return ''; },
    createProgram() { return { attribs: {} }; },
    attachShader() {},
    bindAttribLocation(p, i, name) { gl.attribs[name] = i; },
    linkProgram() {},
    getProgramParameter() { return true; },
    getUniformLocation(p, name) { return name; },
    createBuffer() { const b = { bytes: null }; buffers.push(b); return b; },
    bindBuffer(target, b) { bound = b; },
    bufferData(target, arg) {
      if (typeof arg === 'number') bound.bytes = new Uint8Array(arg);
      else bound.bytes = new Uint8Array(arg.buffer.slice(0));
    },
    bufferSubData(target, offset, data) {
      const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      bound.bytes.set(src, offset);
    },
    enable() {}, viewport() {}, clearColor() {}, clear() {}, useProgram() {},
    uniformMatrix4fv(loc, t, v) { gl.uniforms[loc] = v; },
    uniform1f(loc, v) { gl.uniforms[loc] = v; },
    enableVertexAttribArray(i) {},
    vertexAttribPointer(i, size, type, norm) {
      gl.attribs['ptr' + i] = { size, type, norm, buf: bound };
    },
    drawArrays(mode, first, count) { gl.draws.push({ mode, first, count }); },
  });
  return gl;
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
    // 2d by default, and null for 'webgl'. Returning the 2-D stub for a
    // 'webgl' request would hand app.js an object that answers truthily and
    // then explodes on the first gl call; null is what a browser without
    // WebGL actually does, and it is the path the cloud decoder has to
    // survive anyway. A harness that asks for the fake GL gets one, and only
    // then, so the no-WebGL path stays the default everywhere else.
    _gl: null,
    getContext(kind) {
      if (kind && kind !== '2d') return this._gl || null;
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
 // A CLOCK THE HARNESS CAN MOVE. Rates in app.js - the cloud liveness chip
 // above all - are differences over performance.now(), and a clock frozen at
 // zero makes every rate unmeasurable rather than wrong, which reads as a
 // pass. `__setNow` lets a test advance it and watch the answer change.
 let nowMs = 0;
 const sandbox = {
  document,
  window: { addEventListener() {}, devicePixelRatio: 1 },
  navigator: { serviceWorker: undefined },
  location: { protocol: 'http:', host: '127.0.0.1:8080', search: '' },
  performance: { now: () => nowMs },
  // app.js reads its GL clear colour and its canvas font out of the
  // stylesheet rather than restating them, so the stub has to answer.
  getComputedStyle: () => ({ getPropertyValue: () => '',
                             fontFamily: 'sans-serif' }),
  Date,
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
 sandbox.__setNow = (v) => { nowMs = v; };
 sandbox.window.window = sandbox.window;
 sandbox.globalThis = sandbox;
 return sandbox;
}

/* `names` are identifiers declared at app.js's top level. Function statements
 * would be reachable from the context anyway, but `const` ones (S, COLOR, the
 * camera) are not, so every export is handed out through one explicit line
 * rather than half of them working by accident. */
export function loadApp(names, opts) {
  const appSrc = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');
  const sandbox = makeSandbox();
  // The GL stand-in has to be attached BEFORE app.js runs: it looks the
  // canvas up at load time and initGL is called from the first paint.
  let fakeGL = null;
  if (opts && opts.gl) {
    fakeGL = makeFakeGL();
    nodes.set('cloud-canvas', Object.assign(el('canvas'), { _gl: fakeGL }));
  }
  const ctx = createContext(sandbox);
  runInContext(appSrc + `\n;globalThis.__t = { ${names.join(', ')} };`, ctx,
               { filename: 'app.js' });
  return { t: sandbox.__t, sandbox, nodes: sandbox.__nodes, gl: fakeGL };
}

