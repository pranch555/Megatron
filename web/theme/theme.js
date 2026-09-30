/* theme.js - day or night, the view switch and the roller shutter, for every
 * page that links theme.css. Classic script, no modules, no build step: the
 * console loads plain scripts and so does everything served beside it.
 *
 * DAY OR NIGHT. The device's own dark setting decides, and the moon button
 * overrides it. The override is REMEMBERED only while it disagrees with the
 * device: pressing the button back to what the device already says clears it,
 * so the page follows the device again rather than being stuck forever on a
 * choice made once. (Pranav, 2026-09-29: "device setting + button".)
 *
 * TWO ORIGINS. The AMR map is served by the robot (port 8080) and the doors
 * and the twin by twin_server.py (port 8090). Browser storage is per origin,
 * so a night mode chosen on one would be forgotten on the other. The choice
 * therefore rides the link as ?megatron_mode=day|night|auto and is stored on
 * arrival; the parameter is then removed from the address bar, and every other
 * parameter (the console's ?token=) is left alone.
 *
 * Runs in <head> so the page's first paint is already in the right mode.
 * Pages listen for the `megatron:mode` event to recolour their canvases. */
(function () {
  'use strict';
  var KEY = 'megatron-mode', Q_MODE = 'megatron_mode', Q_SHUT = 'shutter';
  var root = document.documentElement;
  var mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  var RM = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)').matches : false;
  var ports = { console: 8080, twin: 8090 };

  function readO() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  function writeO(v) { try { if (v) localStorage.setItem(KEY, v); else localStorage.removeItem(KEY); } catch (e) { /* blocked */ } }
  function device() { return mq && mq.matches ? 'night' : 'day'; }
  function mode() { var o = readO(); return (o === 'day' || o === 'night') ? o : device(); }

  var qs = new URLSearchParams(location.search);
  var arrivedByShutter = qs.get(Q_SHUT) === '1';
  if (qs.has(Q_MODE)) {
    var m = qs.get(Q_MODE);
    writeO(m === 'day' || m === 'night' ? (m === device() ? null : m) : null);
  }
  if (qs.has(Q_MODE) || qs.has(Q_SHUT)) {
    qs.delete(Q_MODE); qs.delete(Q_SHUT);
    var rest = qs.toString();
    try { history.replaceState(null, '', location.pathname + (rest ? '?' + rest : '') + location.hash); } catch (e) { /* ignore */ }
  }

  var MOON = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M15.5 12.6A6.5 6.5 0 0 1 7.4 4.5a6.5 6.5 0 1 0 8.1 8.1z" fill="currentColor"/></svg>';
  var SUN = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="3.6" fill="currentColor"/><path d="M10 1.8v2.4M10 15.8v2.4M1.8 10h2.4M15.8 10h2.4M4.2 4.2l1.7 1.7M14.1 14.1l1.7 1.7M4.2 15.8l1.7-1.7M14.1 5.9l1.7-1.7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" fill="none"/></svg>';

  function paintButtons() {
    var night = mode() === 'night';
    var btns = document.querySelectorAll('[data-mg-night]');
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i], label = night ? 'Day mode' : 'Night mode';
      b.innerHTML = (night ? SUN : MOON) + (b.classList.contains('labelled') ? '<span>' + label + '</span>' : '');
      b.title = label; b.setAttribute('aria-label', label); b.setAttribute('aria-pressed', String(night));
    }
  }
  function apply() {
    var m = mode();
    root.setAttribute('data-mode', m);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', m === 'night' ? '#0e1822' : '#1d2530');
    paintButtons();
    try { window.dispatchEvent(new CustomEvent('megatron:mode', { detail: { mode: m } })); } catch (e) { /* old browser */ }
  }
  function toggle() {
    var next = mode() === 'night' ? 'day' : 'night';
    writeO(next === device() ? null : next);
    apply();
  }
  if (mq) {
    var onDev = function () { if (!readO()) apply(); };
    if (mq.addEventListener) mq.addEventListener('change', onDev); else if (mq.addListener) mq.addListener(onDev);
  }
  root.setAttribute('data-mode', mode());

  /* ------------------------------------------------------------ links */
  function url(target) {
    var host = location.hostname, proto = location.protocol;
    var base = target === 'map' ? proto + '//' + host + ':' + ports.console + '/'
      : target === 'twin' ? proto + '//' + host + ':' + ports.twin + '/twin/'
      : proto + '//' + host + ':' + ports.twin + '/';
    var o = readO();
    return base + '?' + Q_SHUT + '=1&' + Q_MODE + '=' + (o || 'auto');
  }
  function setPorts(p) {
    if (p && +p.console) ports.console = +p.console;
    if (p && +p.twin) ports.twin = +p.twin;
    paintLinks();
  }
  function paintLinks() {
    var as = document.querySelectorAll('[data-mg-go]');
    for (var i = 0; i < as.length; i++) as[i].setAttribute('href', url(as[i].getAttribute('data-mg-go')));
    placeThumbs();
  }
  function placeThumbs() {
    var sw = document.querySelectorAll('.mg-switch');
    for (var i = 0; i < sw.length; i++) {
      var th = sw[i].querySelector('.mg-thumb'), cur = sw[i].querySelector('[aria-current="page"]');
      if (th && cur && cur.offsetWidth) { th.style.left = cur.offsetLeft + 'px'; th.style.width = cur.offsetWidth + 'px'; }
    }
  }

  /* ------------------------------------------------------------ the shutter */
  var shutter = null;
  function ensureShutter() {
    if (!shutter) { shutter = document.createElement('div'); shutter.className = 'mg-shutter'; shutter.setAttribute('aria-hidden', 'true'); document.body.appendChild(shutter); }
    return shutter;
  }
  function go(target, href) {
    var dest = href || url(target);
    if (RM) { location.href = dest; return; }
    var sw = document.querySelector('.mg-switch');
    if (sw) {
      var to = sw.querySelector('[data-mg-go="' + target + '"]'), th = sw.querySelector('.mg-thumb');
      if (to && th) { th.style.left = to.offsetLeft + 'px'; th.style.width = to.offsetWidth + 'px'; }
    }
    var s = ensureShutter();
    s.classList.remove('opening', 'closed'); void s.offsetWidth; s.classList.add('closing');
    setTimeout(function () { location.href = dest; }, 380);
  }
  function onClick(e) {
    var n = e.target.closest ? e.target.closest('[data-mg-night]') : null;
    if (n) { e.preventDefault(); toggle(); return; }
    var a = e.target.closest ? e.target.closest('[data-mg-go]') : null;
    if (!a || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (a.getAttribute('aria-current') === 'page') { e.preventDefault(); return; }
    e.preventDefault();
    go(a.getAttribute('data-mg-go'), a.getAttribute('href'));
  }
  function ready() {
    paintButtons(); paintLinks();
    document.addEventListener('click', onClick);
    window.addEventListener('resize', placeThumbs);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(placeThumbs);
    if (arrivedByShutter && !RM) {
      var s = ensureShutter(); s.classList.add('closed');
      requestAnimationFrame(function () { requestAnimationFrame(function () { s.classList.remove('closed'); s.classList.add('opening'); }); });
    }
    // A page restored from the back/forward cache keeps its closed shutter.
    window.addEventListener('pageshow', function (ev) { if (ev.persisted && shutter) shutter.classList.remove('closing', 'closed'); });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', ready); else ready();

  window.Megatron = { mode: mode, toggle: toggle, apply: apply, url: url, go: go, setPorts: setPorts, ports: ports, placeThumbs: placeThumbs };
})();
