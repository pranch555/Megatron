/* sw.js - caches the shell so the console opens instantly and, when the robot
 * is off, shows its own "reconnecting" state instead of a browser error page.
 *
 * SHELL ONLY. Nothing from /api and nothing from /ws is ever cached: a stale
 * robot state served from disk is far worse than no state at all. Bump
 * CACHE_VERSION whenever the shell changes, or a phone keeps an old app.js
 * against a new snapshot schema.
 */
const CACHE_VERSION = 'tank-console-v3-3';
const SHELL = ['./', 'index.html', 'style.css', 'app.js',
               'manifest.webmanifest', 'icon.svg', 'icon-192.png', 'icon-512.png'];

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
