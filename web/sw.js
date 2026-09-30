/* sw.js - caches the shell so the console opens instantly and, when the robot
 * is off, shows its own "reconnecting" state instead of a browser error page.
 *
 * SHELL ONLY. Nothing from /api and nothing from /ws is ever cached: a stale
 * robot state served from disk is far worse than no state at all. Bump
 * CACHE_VERSION whenever the shell changes, or a phone keeps an old app.js
 * against a new snapshot schema.
 */
const CACHE_VERSION = 'tank-console-v3-8';
// The theme (Clean suite by day, Night shift by night) and its bundled fonts
// are part of the shell: without them an offline console has no type.
const SHELL = ['./', 'index.html', 'style.css', 'app.js', 'splat.js',
               'manifest.webmanifest', 'icon.svg', 'icon-192.png', 'icon-512.png',
               'theme/theme.css', 'theme/theme.js',
               'theme/fonts/figtree-latin.woff2', 'theme/fonts/spline-sans-mono-latin.woff2',
               'theme/fonts/sora-latin.woff2', 'theme/fonts/azeret-mono-latin.woff2'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE_VERSION)
    .then((c) => c.addAll(SHELL))
    .then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(
      keys.filter((k) => k !== CACHE_VERSION).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.pathname.startsWith('/api')
      || url.pathname.startsWith('/ws')) return;
  // NEVER cache a reconstruction. The handler below caches every successful
  // GET, and a .ply is hundreds of megabytes: putting one through it either
  // blows the browser's storage quota or evicts the shell to make room, which
  // turns "I looked at a big room once" into "the console no longer opens
  // offline". The shell is a few hundred kB and is the whole point of this
  // worker; a reconstruction is bulk data and belongs nowhere near it.
  if (url.pathname.endsWith('.ply')) return;
  // Network first, so a redeployed console is picked up on the next load and
  // the cache is only ever the fallback.
  e.respondWith(
    fetch(e.request)
      .then((r) => {
        const copy = r.clone();
        caches.open(CACHE_VERSION).then((c) => c.put(e.request, copy));
        return r;
      })
      .catch(() => caches.match(e.request).then((r) => r || caches.match('index.html'))));
});
