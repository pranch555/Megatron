/* theme.js - day or night, the view switch, the twin chooser and the roller
 * shutter, for every page that links theme.css. Classic script, no modules, no
 * build step: the console loads plain scripts and so does everything served
 * beside it.
 *
 * DAY OR NIGHT. The device's own dark setting decides, and the moon button
 * overrides it. The override is REMEMBERED only while it disagrees with the
 * device: pressing the button back to what the device already says clears it,
 * so the page follows the device again rather than being stuck forever on a
 * choice made once. (Pranav, 2026-09-29: "device setting + button".)
 *
 * TWO ORIGINS. The AMR map is served by the robot (port 8080) and the doors
 * and the twins by twin_server.py (port 8090). Browser storage is per origin,
 * so a night mode chosen on one would be forgotten on the other. The choice
 * therefore rides the link as ?megatron_mode=day|night|auto and is stored on
 * arrival; the parameter is then removed from the address bar, and every other
 * parameter (the console's ?token=) is left alone.
 *
 * ONE TWIN TAB, AND A CHOOSER BESIDE IT. There are several digital twins: the
 * warehouse (/twin/), the weld inspection (/weld/) and the lab room (/room/).
 * Pranav did not want them all on screen at once (2026-09-30): "there should
 * be an option to choose between them ... and switch when they want." So the
 * switch stays two tabs, AMR map and THE CHOSEN twin, and a chevron beside the
 * twin tab opens a small menu that decides which twin that tab is. One twin
 * tab rather than one per twin, for two reasons: the bar has no room for more
 * tabs on a phone, and a manager who works with one twin should never have to
 * read past the others.
 *   - EVERY twin is one row of the TWINS table below: its id, its path on the
 *     twin server, its tab label, the lower-case name used in running text,
 *     the menu's one-line description and its icon. The menu, the links, the
 *     labels and the check on any id read from storage, a link or a page all
 *     come from that table, so adding a twin is adding a row. The first row is
 *     the default.
 *   - The choice is remembered as `megatron-twin` (a twin's id) and, for the
 *     same two-origin reason as the mode, it rides every link this script
 *     builds as ?megatron_twin= and is stored and stripped on arrival. An id
 *     that is not in the table is ignored wherever it comes from.
 *   - A twin page names itself in <meta name="megatron-twin" content="weld">,
 *     placed before this script. Arriving on it makes it the choice, so a
 *     bookmark to /weld/ can never leave the tab naming another twin while the
 *     weld twin is on screen. The page's word beats the link's for the same
 *     reason.
 *   - The chevron is injected here rather than written into each page, so the
 *     pages cannot disagree about what it is or what it does.
 *   - On a twin page, clicking the current twin tab opens the chooser too,
 *     since that is the one thing a click on "the page you are on" can
 *     usefully mean.
 *
 * Runs in <head> so the page's first paint is already in the right mode.
 * Pages listen for `megatron:mode` to recolour their canvases, and for
 * `megatron:twin` if they care which twin is chosen. */
(function () {
  'use strict';
  var KEY = 'megatron-mode', Q_MODE = 'megatron_mode', Q_SHUT = 'shutter';
  var TKEY = 'megatron-twin', Q_TWIN = 'megatron_twin';
  var root = document.documentElement;
  var mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  var RM = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)').matches : false;
  var ports = { console: 8080, twin: 8090 };

  function readO() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  function writeO(v) { try { if (v) localStorage.setItem(KEY, v); else localStorage.removeItem(KEY); } catch (e) { /* blocked */ } }
  function device() { return mq && mq.matches ? 'night' : 'day'; }
  function mode() { var o = readO(); return (o === 'day' || o === 'night') ? o : device(); }

  /* ------------------------------------------------------------ the twins */
  // Icons are drawn on a 20 x 20 grid in one style: a 1.6 stroke in the text
  // colour, round ends, and one part filled at 20% so each has a focal point.
  function icon(body) {
    return '<svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' + body + '</svg>';
  }
  var RACK = icon('<path d="M3.5 2.5v15M16.5 2.5v15M3.5 10h13M3.5 17h13"/>' +
    '<rect x="5.6" y="5.6" width="4.4" height="4.4" rx=".7" fill="currentColor" fill-opacity=".2"/>' +
    '<rect x="10.6" y="12.9" width="3.8" height="4.1" rx=".7" fill="currentColor" fill-opacity=".2"/>');
  var WELD = icon('<path d="M8.4 13.5H2.5v3.8h15v-3.8h-5.9"/>' +
    '<path d="M8.2 13.6c.5-1.6 3.1-1.6 3.6 0" fill="currentColor" fill-opacity=".2"/>' +
    '<path d="M10 9.7V6.4M7.2 10.6 5.3 8.8M12.8 10.6l1.9-1.8M4.6 12h-1M16.4 12h-1"/>');
  // A desk with a monitor on it: the desk top, two legs, a drawer under the
  // right end, and the screen on its stand.
  var DESK = icon('<path d="M2.5 13h15M4.2 13v4.5M15.8 13v4.5M11.6 13v2.9h4.2M10 9.8V13"/>' +
    '<rect x="4.2" y="2.8" width="11.6" height="7" rx=".9" fill="currentColor" fill-opacity=".2"/>');

  // THE list of twins, in menu order. Nothing else in this file names a twin.
  //   id           what is stored, what rides ?megatron_twin=, what a page's
  //                <meta name="megatron-twin"> says, and url('<id>')
  //   path         where twin_server.py serves the page, on the twin port
  //   label        the tab and the menu title
  //   lower        the same name inside a sentence, for [data-mg-twin-name]
  //   description  the menu's second line
  var TWINS = [
    { id: 'warehouse', path: '/twin/', label: 'Warehouse twin', lower: 'warehouse twin', icon: RACK,
      description: 'Racks fill as the AMR reads stock codes' },
    { id: 'weld', path: '/weld/', label: 'Weld twin', lower: 'weld twin', icon: WELD,
      description: 'The AMR inspects welds in three zones' },
    { id: 'room', path: '/room/', label: 'Room twin', lower: 'room twin', icon: DESK,
      description: 'The lab, with four weld inspection zones' }
  ];
  var BY_ID = {};
  for (var ti = 0; ti < TWINS.length; ti++) BY_ID[TWINS[ti].id] = TWINS[ti];
  var DEFAULT_TWIN = TWINS[0].id;
  var memT = null;      // the choice when storage is blocked, so the chooser still works on this page

  // Own keys only, so an id like "constructor" from a hand-typed link is not a twin.
  function isTwin(t) { return typeof t === 'string' && Object.prototype.hasOwnProperty.call(BY_ID, t); }
  function readT() { try { return localStorage.getItem(TKEY); } catch (e) { return null; } }
  function storeT(t) { memT = t; try { localStorage.setItem(TKEY, t); } catch (e) { /* blocked */ } }
  function twin() { var t = readT(); if (!isTwin(t)) t = memT; return isTwin(t) ? t : DEFAULT_TWIN; }
  function metaTwin() {
    var m = document.querySelector('meta[name="megatron-twin"]'), c = m ? m.getAttribute('content') : null;
    return isTwin(c) ? c : null;
  }
  function herePort() { return +location.port || (location.protocol === 'https:' ? 443 : 80); }
  var pageTwin = metaTwin();

  /* ------------------------------------------------------------ arrival */
  var qs = new URLSearchParams(location.search);
  var arrivedByShutter = qs.get(Q_SHUT) === '1';
  if (qs.has(Q_MODE)) {
    var m = qs.get(Q_MODE);
    writeO(m === 'day' || m === 'night' ? (m === device() ? null : m) : null);
  }
  if (isTwin(qs.get(Q_TWIN))) storeT(qs.get(Q_TWIN));
  // The page's own word comes last, so it wins over whatever the link carried.
  // A twin page is served by twin_server, so its own port IS the twin port.
  if (pageTwin) { storeT(pageTwin); ports.twin = herePort(); }
  if (qs.has(Q_MODE) || qs.has(Q_SHUT) || qs.has(Q_TWIN)) {
    qs.delete(Q_MODE); qs.delete(Q_SHUT); qs.delete(Q_TWIN);
    var rest = qs.toString();
    try { history.replaceState(null, '', location.pathname + (rest ? '?' + rest : '') + location.hash); } catch (e) { /* ignore */ }
  }

  /* ------------------------------------------------------------ day or night */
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
  // url('map'), url('home'), url('twin') for the CHOSEN twin, or a twin by its
  // id from the TWINS table, url('warehouse'), url('weld') or url('room'). A
  // link to a named twin carries that twin as the choice; every other link
  // carries the current one.
  function url(target) {
    var host = location.hostname, proto = location.protocol, base, carry = twin();
    if (target === 'map') base = proto + '//' + host + ':' + ports.console + '/';
    else {
      var t = target === 'twin' ? twin() : target;
      if (isTwin(t)) carry = t;
      base = proto + '//' + host + ':' + ports.twin + (isTwin(t) ? BY_ID[t].path : '/');
    }
    var o = readO();
    return base + '?' + Q_SHUT + '=1&' + Q_MODE + '=' + (o || 'auto') + '&' + Q_TWIN + '=' + carry;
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
  // The thumb covers a tab, and the twin tab TOGETHER with its chevron, so the
  // chosen twin reads as one split button rather than a pill with a stray arrow.
  function thumbTo(th, el) {
    var left = el.offsetLeft, right = left + el.offsetWidth, nx = el.nextElementSibling;
    if (nx && nx.classList && nx.classList.contains('mg-pick') && nx.offsetWidth) right = nx.offsetLeft + nx.offsetWidth;
    th.style.left = left + 'px'; th.style.width = (right - left) + 'px';
  }
  function placeThumbs() {
    var sw = document.querySelectorAll('.mg-switch');
    for (var i = 0; i < sw.length; i++) {
      var th = sw[i].querySelector('.mg-thumb'), cur = sw[i].querySelector('[aria-current="page"]');
      if (th && cur && cur.offsetWidth) thumbTo(th, cur);
    }
  }

  /* ------------------------------------------------------------ the twin chooser */
  var CHEV = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 4.6 6 7.6 9 4.6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  var CHECK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.4 6.6 11.4 12.5 4.8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  var MENU_ID = 'mg-twin-menu', PICK_LABEL = 'Choose a digital twin';
  var menu = null, opener = null, before = null;

  function ensurePicks() {
    var sw = document.querySelectorAll('.mg-switch');
    for (var i = 0; i < sw.length; i++) {
      var a = sw[i].querySelector('[data-mg-go="twin"]');
      if (!a) continue;
      a.classList.add('mg-has-pick');
      var b = a.nextElementSibling;
      if (!b || !b.classList.contains('mg-pick')) {
        b = document.createElement('button');
        b.className = 'mg-pick';
        a.parentNode.insertBefore(b, a.nextSibling);
      }
      b.type = 'button';
      b.setAttribute('aria-haspopup', 'menu');
      b.setAttribute('aria-expanded', 'false');
      b.setAttribute('aria-controls', MENU_ID);
      b.setAttribute('aria-label', PICK_LABEL);
      b.title = PICK_LABEL;
      if (!b.innerHTML) b.innerHTML = CHEV;
    }
  }
  function paintTwin() {
    var t = BY_ID[twin()], i;
    var tabs = document.querySelectorAll('.mg-switch [data-mg-go="twin"]');
    for (i = 0; i < tabs.length; i++) if (tabs[i].textContent !== t.label) tabs[i].textContent = t.label;
    var names = document.querySelectorAll('[data-mg-twin-name]');
    for (i = 0; i < names.length; i++) if (names[i].textContent !== t.lower) names[i].textContent = t.lower;
    paintMenu();
    paintLinks();
  }
  function setTwin(t) {
    if (!isTwin(t)) return twin();
    var was = twin();
    storeT(t);
    paintTwin();
    if (t !== was) { try { window.dispatchEvent(new CustomEvent('megatron:twin', { detail: { twin: t } })); } catch (e) { /* old browser */ } }
    return t;
  }

  function ensureMenu() {
    if (menu) return menu;
    menu = document.createElement('div');
    menu.className = 'mg-menu'; menu.id = MENU_ID; menu.hidden = true;
    menu.setAttribute('role', 'menu'); menu.setAttribute('aria-label', PICK_LABEL);
    var h = '<div class="mg-menu-head" aria-hidden="true">Digital twin</div>';
    for (var i = 0; i < TWINS.length; i++) {
      var t = TWINS[i];
      h += '<button class="mg-menu-item" type="button" role="menuitemradio" aria-checked="false" tabindex="-1" data-mg-twin="' + t.id + '">' +
        '<span class="mg-menu-icon">' + t.icon + '</span>' +
        '<span class="mg-menu-text"><span class="mg-menu-title">' + t.label + '</span><span class="mg-menu-desc">' + t.description + '</span></span>' +
        '<span class="mg-menu-check">' + CHECK + '</span></button>';
    }
    menu.innerHTML = h;
    menu.addEventListener('click', function (e) {
      var it = e.target.closest ? e.target.closest('[data-mg-twin]') : null;
      if (it) { e.preventDefault(); choose(it.getAttribute('data-mg-twin')); }
    });
    document.body.appendChild(menu);
    paintMenu();
    return menu;
  }
  function paintMenu() {
    if (!menu) return;
    var cur = twin(), its = items();
    for (var i = 0; i < its.length; i++) its[i].setAttribute('aria-checked', String(its[i].getAttribute('data-mg-twin') === cur));
  }
  function items() { return menu ? Array.prototype.slice.call(menu.querySelectorAll('.mg-menu-item')) : []; }
  function isOpen() { return !!menu && !menu.hidden; }
  // Focus never scrolls the page; a row of a menu that is scrolling (a short
  // screen) is brought into view by scrolling the menu alone.
  function focusEl(el) {
    if (!el) return;
    try { el.focus({ preventScroll: true }); } catch (e) { el.focus(); }
    if (menu && el.parentNode === menu) {
      var pad = 6, top = el.offsetTop, bot = top + el.offsetHeight;
      if (top - pad < menu.scrollTop) menu.scrollTop = top - pad;
      else if (bot + pad > menu.scrollTop + menu.clientHeight) menu.scrollTop = bot + pad - menu.clientHeight;
    }
  }
  function visiblePick() {
    var ps = document.querySelectorAll('.mg-pick');
    for (var i = 0; i < ps.length; i++) if (ps[i].offsetParent) return ps[i];
    return null;
  }
  // Under the switch, left edge on the twin tab, so it drops out of the split
  // button. Kept 16 px clear of both edges, which is what lets it fit a phone,
  // and 16 px clear of the bottom: on a screen too short for every row (a
  // phone on its side) the list scrolls inside the menu instead of running off
  // the page.
  //   Opened from a button that is NOT in a switch (the doors page's "Choose
  // twin"), it hangs off that button instead: below it when every row fits
  // there, otherwise above it when more of the list fits above, which is the
  // usual case for a button near the bottom of the screen.
  function placeMenu() {
    if (!isOpen()) return;
    var vw = document.documentElement.clientWidth || window.innerWidth;
    var vh = document.documentElement.clientHeight || window.innerHeight;
    var w = menu.offsetWidth, top = 64, left = (vw - w) / 2;    // the width is theme.css's
    var room = null;
    var live = opener && opener.offsetParent && opener.closest;
    var sw = live ? opener.closest('.mg-switch') : null;
    if (sw) {
      var tab = sw.querySelector('[data-mg-go="twin"]') || opener;
      top = sw.getBoundingClientRect().bottom + 8;
      left = tab.getBoundingClientRect().left;
    } else if (live) {
      var r = opener.getBoundingClientRect();
      menu.style.maxHeight = '';
      var need = menu.scrollHeight, below = vh - r.bottom - 8 - 16, above = r.top - 8 - 16;
      left = r.left + w > vw - 16 ? r.right - w : r.left;     // a button near the right edge: line up the right edges
      if (need <= below || below >= above) top = r.bottom + 8;
      else { room = Math.max(120, above); top = r.top - 8 - Math.min(need, room); }
    }
    left = Math.round(Math.max(16, Math.min(left, vw - 16 - w))); top = Math.round(Math.max(16, top));
    menu.style.left = left + 'px'; menu.style.top = top + 'px';
    menu.style.maxHeight = (room !== null ? room : Math.max(120, vh - top - 16)) + 'px';
  }
  function setExpanded() {
    var ps = document.querySelectorAll('[aria-controls="' + MENU_ID + '"]');
    for (var i = 0; i < ps.length; i++) ps[i].setAttribute('aria-expanded', String(isOpen() && ps[i] === opener));
  }
  // openTwinMenu() with no argument uses the first chevron on screen; with none
  // on screen (the console on a phone hides its bar switch) the menu centres
  // under the bar instead, so a page can still offer it from anywhere.
  function openTwinMenu(from, where) {
    ensureMenu();
    before = document.activeElement;
    opener = from && from.offsetParent ? from : visiblePick();
    paintMenu();
    menu.hidden = false;
    placeMenu();
    setExpanded();
    var its = items();
    var to = where === 'first' ? its[0] : where === 'last' ? its[its.length - 1]
      : (menu.querySelector('[aria-checked="true"]') || its[0]);
    focusEl(to);
  }
  function closeTwinMenu(refocus) {
    if (!isOpen()) return;
    menu.hidden = true;
    var back = opener || before;
    setExpanded();
    opener = null; before = null;
    if (refocus) focusEl(back);
  }
  function toggleMenu(from) {
    if (isOpen() && (!from || from === opener)) closeTwinMenu(true); else openTwinMenu(from);
  }
  // Picking a twin opens it, except on the page that IS that twin, and on a
  // page that says otherwise: `megatron:choose` is cancelable, and the doors
  // page cancels it so that a pick changes which twin its second door shows
  // instead of leaving the doors.
  function choose(t) {
    if (!isTwin(t)) return;
    setTwin(t);
    var stay = t === pageTwin;
    if (!stay) {
      try {
        var ev = new CustomEvent('megatron:choose', { cancelable: true, detail: { twin: t } });
        stay = !window.dispatchEvent(ev);
      } catch (e) { /* old browser: open it */ }
    }
    if (stay) { closeTwinMenu(true); return; }
    closeTwinMenu(false);
    go(t);
  }
  function onKey(e) {
    var t = e.target, k = e.key;
    if (!isOpen()) {
      // A menu button opens from the arrow keys as well as Enter and Space.
      if ((k === 'ArrowDown' || k === 'ArrowUp') && t && t.classList && t.classList.contains('mg-pick')) {
        e.preventDefault(); openTwinMenu(t, k === 'ArrowUp' ? 'last' : 'first');
      }
      return;
    }
    if (k === 'Escape') { e.preventDefault(); e.stopPropagation(); closeTwinMenu(true); return; }
    if (k === 'Tab') { var o = opener; closeTwinMenu(false); focusEl(o); return; }   // Tab then moves on from the chevron
    // Arrows step through however many twins there are and wrap at both ends;
    // Home and End jump to the first and last. Enter and Space are the
    // buttons' own click.
    var its = items(), i = its.indexOf(document.activeElement), n = its.length;
    if (k === 'ArrowDown' || k === 'ArrowUp' || k === 'Home' || k === 'End') {
      e.preventDefault(); e.stopPropagation();
      var j = k === 'Home' ? 0 : k === 'End' ? n - 1
        : k === 'ArrowDown' ? (i < 0 ? 0 : (i + 1) % n) : (i < 0 ? n - 1 : (i - 1 + n) % n);
      focusEl(its[j]);
    }
  }
  function onPointer(e) {
    if (!isOpen()) return;
    var t = e.target;
    if (menu.contains(t)) return;
    // The chevron, any other button that controls the menu, and the current
    // twin tab toggle the menu on their own click.
    if (t.closest && (t.closest('.mg-pick') || t.closest('[aria-controls="' + MENU_ID + '"]') ||
        t.closest('.mg-switch [data-mg-go="twin"][aria-current="page"]'))) return;
    closeTwinMenu(false);
  }

  /* ------------------------------------------------------------ the shutter */
  var shutter = null;
  function ensureShutter() {
    if (!shutter) { shutter = document.createElement('div'); shutter.className = 'mg-shutter'; shutter.setAttribute('aria-hidden', 'true'); document.body.appendChild(shutter); }
    return shutter;
  }
  function go(target, href) {
    var dest = href || url(target);
    closeTwinMenu(false);
    if (RM) { location.href = dest; return; }
    var sw = document.querySelector('.mg-switch');
    if (sw) {
      // A named twin slides the thumb onto the twin tab, which is where it will be.
      var to = sw.querySelector('[data-mg-go="' + (isTwin(target) ? 'twin' : target) + '"]'), th = sw.querySelector('.mg-thumb');
      if (to && th) thumbTo(th, to);
    }
    var s = ensureShutter();
    s.classList.remove('opening', 'closed'); void s.offsetWidth; s.classList.add('closing');
    setTimeout(function () { location.href = dest; }, 380);
  }
  function onClick(e) {
    var n = e.target.closest ? e.target.closest('[data-mg-night]') : null;
    if (n) { e.preventDefault(); toggle(); return; }
    var p = e.target.closest ? e.target.closest('.mg-pick') : null;
    if (p) { e.preventDefault(); toggleMenu(p); return; }
    var a = e.target.closest ? e.target.closest('[data-mg-go]') : null;
    if (!a || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (a.getAttribute('aria-current') === 'page') {
      e.preventDefault();
      if (a.getAttribute('data-mg-go') === 'twin') {
        var sw = a.closest ? a.closest('.mg-switch') : null;
        toggleMenu(sw ? sw.querySelector('.mg-pick') : null);
      }
      return;
    }
    e.preventDefault();
    go(a.getAttribute('data-mg-go'), a.getAttribute('href'));
  }
  function ready() {
    if (!pageTwin) { pageTwin = metaTwin(); if (pageTwin) { storeT(pageTwin); ports.twin = herePort(); } }
    ensurePicks();
    paintButtons(); paintTwin();
    document.addEventListener('click', onClick);
    document.addEventListener('keydown', onKey, true);
    document.addEventListener('pointerdown', onPointer, true);
    window.addEventListener('resize', function () { placeThumbs(); placeMenu(); });
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { placeThumbs(); placeMenu(); });
    if (arrivedByShutter && !RM) {
      var s = ensureShutter(); s.classList.add('closed');
      requestAnimationFrame(function () { requestAnimationFrame(function () { s.classList.remove('closed'); s.classList.add('opening'); }); });
    }
    // A page restored from the back/forward cache keeps its closed shutter,
    // and a choice made on another page while it slept.
    window.addEventListener('pageshow', function (ev) {
      if (!ev.persisted) return;
      if (shutter) shutter.classList.remove('closing', 'closed');
      if (pageTwin) storeT(pageTwin);
      closeTwinMenu(false); paintTwin();
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', ready); else ready();

  // twins() is the TWINS table without the icons, for a page that lists or
  // names them (the doors). arrived says this page was reached through a
  // Megatron link (the shutter), as opposed to typed, bookmarked or reloaded.
  function twins() {
    var out = [];
    for (var i = 0; i < TWINS.length; i++) {
      var t = TWINS[i];
      out.push({ id: t.id, path: t.path, label: t.label, lower: t.lower, description: t.description });
    }
    return out;
  }

  window.Megatron = {
    mode: mode, toggle: toggle, apply: apply, url: url, go: go, setPorts: setPorts, ports: ports, placeThumbs: placeThumbs,
    twin: twin, setTwin: setTwin, openTwinMenu: openTwinMenu, closeTwinMenu: closeTwinMenu,
    twins: twins, arrived: arrivedByShutter
  };
})();
