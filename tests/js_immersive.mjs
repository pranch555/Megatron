/* js_immersive.mjs - the console's "fill the screen" button, in the real
 * web/app.js, under node.
 *
 * WHAT IT IS FOR. The button has to take BOTH chromes: the browser's tabs and
 * URL bar, and the console's own rail and bar. Either half alone is a control
 * that looks like it worked and did not - a rail still eating a third of a
 * tablet, or a URL bar still sitting over a map that fills the screen - and
 * neither half is visible to any other kind of test here.
 *
 * The awkward case, and the one worth pinning: a RELOAD keeps the layout,
 * because it is stored, and cannot keep the full screen, because browsers
 * demand a user gesture before entering one. So the button has to read as
 * "take the browser chrome too" on the next tap rather than "undo the layout",
 * or a reload leaves the operator tapping it twice to get back to where they
 * were.
 *
 * Prints one JSON line. Run:  node tests/js_immersive.mjs
 */

import { loadApp, resetDom } from './js_stub_dom.mjs';

const checks = [];
const ok = (name, cond, detail = '') => checks.push([name, !!cond, String(detail)]);

const KEY = 'tank.immersive';
const key = (code) => ({ code, target: { matches: () => false },
                         preventDefault() {} });
const topPx = (sb) =>
  parseFloat(sb.document.body.style.getPropertyValue('--imm-top') || '0');

try {
  /* ---- a normal browser tab: there IS chrome to take ------------------- */
  let { t, sandbox, nodes } = loadApp(['setImmersive', 'immersive', 'IMMERSIVE_KEY',
                                       'isFullscreen', 'standalone']);
  const doc = sandbox.document;
  const body = doc.body;
  const btn = nodes.get('btn-fs');
  const banner = nodes.get('banner');

  ok('the button ships hidden and the script unhides it',
     btn.hidden === false, `hidden=${btn.hidden}`);
  ok('the storage key is the one this harness pins',
     t.IMMERSIVE_KEY === KEY, t.IMMERSIVE_KEY);
  ok('a first-ever load starts in the full layout, in a normal tab',
     !t.immersive() && !t.standalone() && !t.isFullscreen());

  /* ---- one tap takes BOTH ---------------------------------------------- */
  btn.onclick();
  ok('one tap collapses the console chrome', t.immersive()
     && body.classList.contains('immersive'));
  ok('AND takes the browser chrome, which is the half that was asked for',
     t.isFullscreen() && sandbox.__fullscreenCalls.length === 1,
     JSON.stringify(sandbox.__fullscreenCalls));
  ok('it goes full screen on the DOCUMENT, not on one canvas',
     doc.fullscreenElement === doc.documentElement,
     doc.fullscreenElement && doc.fullscreenElement.tagName);
  ok('and says so to a screen reader', btn.getAttribute('aria-pressed') === 'true');
  ok('and the label stops saying "fill", since it now leaves',
     /show|leave|exit/i.test(btn.getAttribute('aria-label') || ''),
     btn.getAttribute('aria-label'));

  /* ---- and the same tap gives both back -------------------------------- */
  btn.onclick();
  ok('the same button gives the layout back', !t.immersive());
  ok('and gives the browser chrome back', !t.isFullscreen(),
     JSON.stringify(sandbox.__fullscreenCalls));

  /* ---- F11 and Escape are the browser's, and only say so afterwards ---- */
  btn.onclick();
  doc.fullscreenElement = null;            // what F11 or Escape leaves behind
  sandbox.__fireDoc('fullscreenchange');
  ok('leaving full screen by F11 or Escape puts the panels back too',
     !t.immersive(),
     'otherwise the console keeps filling a screen it no longer fills');

  /* ---- the reload case -------------------------------------------------- */
  ok('the layout choice is stored', sandbox.localStorage.getItem(KEY) !== null);

  resetDom();
  const back = loadApp(['immersive', 'isFullscreen'], { storage: { [KEY]: '1' } });
  ok('a reload comes back into the collapsed layout', back.t.immersive());
  ok('but NOT into full screen, which no page may enter without a tap',
     !back.t.isFullscreen(),
     JSON.stringify(back.sandbox.__fullscreenCalls));
  back.nodes.get('btn-fs').onclick();
  ok('so the next tap takes the browser chrome rather than undoing the layout',
     back.t.immersive() && back.t.isFullscreen(),
     `immersive=${back.t.immersive()} fullscreen=${back.t.isFullscreen()}`);

  /* ---- an installed window has no chrome left to take ------------------- */
  resetDom();
  const app = loadApp(['immersive', 'isFullscreen', 'standalone'],
                      { displayMode: 'standalone' });
  ok('an installed launch knows it is one', app.t.standalone());
  app.nodes.get('btn-fs').onclick();
  ok('and there the button only moves the layout', app.t.immersive());
  ok('and does not ask for a full screen it is already in',
     app.sandbox.__fullscreenCalls.length === 0,
     JSON.stringify(app.sandbox.__fullscreenCalls));

  /* ---- the top overlays clear what is left of the bar ------------------- */
  // The stub gives every element offsetHeight 40, so these numbers are the
  // stub's. What is checked is the ARITHMETIC: that the offset is measured
  // from the bar plus a VISIBLE banner and grows when one appears, rather than
  // being a constant that a banner then covers.
  const b2 = app.nodes.get('banner');
  b2.hidden = true;
  app.sandbox.__raf.splice(0);            // drop the boot draw, keep only ours
  app.nodes.get('btn-fs').onclick();      // off
  app.nodes.get('btn-fs').onclick();      // on again, queues the measure
  app.sandbox.__flushRAF();
  const bare = topPx(app.sandbox);
  ok('the overlays are pushed clear of the bar', bare >= 40, `${bare}px`);

  b2.hidden = false;
  app.sandbox.__fire('resize');           // resize() re-measures
  const withBanner = topPx(app.sandbox);
  ok('and further clear when a banner is up, rather than under it',
     withBanner > bare, `${bare}px -> ${withBanner}px`);

  /* ---- Escape, where there is no browser full screen to catch it -------- */
  ok('and Escape leaves it in an installed window too',
     (() => { app.sandbox.__fire('keydown', key('Escape'));
              return !app.t.immersive(); })());
  app.sandbox.__fire('keydown', key('Escape'));
  ok('while Escape outside it changes nothing', !app.t.immersive());
  /* ---- the install offer, which is the only chrome-less LAUNCH --------- */
  // It must stay hidden until the browser says an install would be accepted.
  // A button that is always there is a button that does nothing over plain
  // HTTP, which is exactly where the operator would be pressing it.
  resetDom();
  const w = loadApp(['immersive']);
  const ibtn = w.nodes.get('btn-install');
  // The stub does not parse index.html, so it cannot know the button ships
  // with the `hidden` attribute. That claim is checked against the MARKUP, in
  // test_frontend.test_immersive_css; here it is set by hand so the rest of
  // this group is testing what happens next rather than the starting state.
  ibtn.hidden = true;
  ok('nothing unhides the install offer on its own',
     ibtn.hidden === true && !w.sandbox.localStorage.getItem('install'),
     `hidden=${ibtn.hidden}`);

  let prompted = 0, prevented = 0;
  const bip = { preventDefault() { prevented++; },
                prompt() { prompted++; },
                userChoice: Promise.resolve({ outcome: 'accepted' }) };
  w.sandbox.__fire('beforeinstallprompt', bip);
  ok('and appears when it does', ibtn.hidden === false);
  ok('taking the event, so the browser does not put its own bar over the map',
     prevented === 1, `preventDefault called ${prevented}x`);

  ibtn.onclick();
  ok('tapping it asks the browser to install', prompted === 1,
     `prompt called ${prompted}x`);
  ok('and it goes, since the offer cannot be used twice', ibtn.hidden === true);

  ibtn.onclick();
  ok('tapping it again does nothing rather than throwing', prompted === 1);

  // An installed window must not offer to install itself.
  resetDom();
  const w2 = loadApp(['standalone'], { displayMode: 'standalone' });
  w2.sandbox.__fire('beforeinstallprompt', { preventDefault() {}, prompt() {} });
  ok('an already-installed window never offers an install',
     w2.nodes.get('btn-install').hidden === true);
} catch (e) {
  console.log(JSON.stringify({ checks, reason: String((e && e.stack) || e) }));
  process.exit(0);
}

console.log(JSON.stringify({ checks }));
