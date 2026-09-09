# WEB_CONSOLE.md - the live console, laptop and phone

Built 2026-08-18. This is `CONTROL_API.md` actually implemented, plus the
frontend it was written to make cheap.

---

## 1. Website or app? One website, and here is why

**One responsive web page, served by the Jetson itself. Not two apps.**

- The tank already has a computer with a network connection. A page it serves
  needs no store, no signing, no install, no update channel, and no second
  codebase that drifts from the first.
- The screen is not the hard part. What is hard is that the map, the ray fan,
  the route and the command set stay correct, and that work is identical on
  both devices. Writing it twice doubles the bugs and halves the testing.
- A phone browser can do everything needed here: canvas, websockets, touch,
  pinch zoom. There is nothing a native app would unlock.

So there is **one page with two layouts**, chosen by screen width:

| | Laptop, 861 px and wider | Phone, under 861 px |
|---|---|---|
| Map | left, fills the window | full screen above the sheet |
| Controls | a permanent rail on the right | a bottom sheet behind three tabs |
| Driving | drag pad, or `WASD` / arrow keys | thumb joystick |
| Goal | click the map | tap the map |
| Zoom | wheel, or the +/- buttons | pinch |

Both are the same file, and both talk to the same socket. Landscape on a phone
falls back to the rail layout, since there is no room for a sheet.

**Home-screen icon on the phone**: there is a web manifest and a service
worker, so on iOS "Add to Home Screen" gives a proper full-screen launch. On
Android, Chrome will not offer "Install" and will not register the service
worker, because the Jetson serves plain HTTP on a LAN address and that is not
a secure context. The page still works perfectly as a normal tab, and an
Android home-screen shortcut still opens it in one. This is a browser rule,
not something to fix in the code.

### 1b. No tabs, no URL bar: what works where

Wanted: launch the console and get the page and nothing else. **No page can do
that to itself.** Every browser requires a USER GESTURE before it will go full
screen, because a page that could do it unprompted could imitate the whole
operating system. So there are exactly two ways to get there, and which one is
available depends on how the console is being served.

**One tap, works everywhere: `Fill the screen`** (section 4). The button takes
the browser's chrome through the Fullscreen API and the console's own chrome at
the same moment. `F11` and `Escape` still work and the button follows them.
This needs no install, no HTTPS and no manifest, so it is the answer on the
robot's plain-HTTP LAN address, which is where the console actually lives.

**On launch, with nothing to tap**, you need a real INSTALL, and installability
is the constraint - not the manifest, which is already asking for the right
thing (`display_override: ["fullscreen"]` over a `standalone` fallback):

| | can it be installed | what a launch gives |
|---|---|---|
| iOS, Add to Home Screen | yes, no HTTPS needed | standalone: no address bar, ever. **This is why it already works on the iPhone** |
| desktop Chrome / Edge, over HTTPS or `localhost` | yes | its own window, no tabs, no URL bar |
| desktop Chrome / Edge, over the robot's plain HTTP | **no** | - |
| Android Chrome, over HTTPS | yes | standalone |
| Android Chrome, over the robot's plain HTTP | **no** | "Add to Home screen" makes a shortcut that opens a normal tab |

Chrome and Edge will not offer "Install" over plain HTTP on a LAN address,
because that is not a secure context - the same rule that stops the service
worker registering there. It is a browser rule and there is nothing to fix in
the code.

**The desktop way round it, and it needs no install and no HTTPS.** Chrome and
Edge will open any URL in an app window from the command line:

```
"C:\Program Files\Google\Chrome\Application\chrome.exe" --app=http://192.168.1.151:8080/
```

No tabs, no URL bar, straight into the console. Add `--start-fullscreen` to
lose the window frame as well. Make a desktop shortcut with that as its target
and the console launches the way an app does. Edge takes the identical flag at
`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`.

**And the way to get a real install**: serve the console over HTTPS, or open it
at `http://localhost:8080` on the machine running it - localhost counts as a
secure context, so an install offer appears there even though the same page on
the same machine's LAN address gets none.

**The `Install` button in the bar is hidden until the browser says it would
accept one.** That is deliberate and it doubles as the diagnostic: Chrome only
fires `beforeinstallprompt` once the origin is secure, the manifest parses and
the service worker has registered with a fetch handler, so if the button is
there, everything below has already worked, and if it is not, the origin is
still the problem. Chrome's own offer lives in the browser menu, where it is
routinely missed, and its mini-infobar lands on top of the map.

### 1c. An Android tablet, on the robot's plain HTTP

Chrome will treat a named origin as secure if you tell it to, per device, and
that is enough to unlock the whole install chain. On the tablet:

1. Open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
2. Type the console's origin into the box, **exactly**, with the port and no
   trailing slash: `http://192.168.1.151:8080`
3. Set the dropdown to **Enabled**, then **Relaunch**
4. Open the console. **`Install` now appears in the bar** - that is the service
   worker having registered and the manifest having been accepted. Tap it.
5. It lands on the home screen and launches with no tabs and no URL bar, the
   way the iPhone already does.

**Give the Jetson a fixed address before doing this.** The flag pins one exact
origin, so a DHCP lease change silently un-secures it, the `Install` button
stops appearing, and the installed app is left pointing at an address that
belongs to something else. A router reservation is enough.

Samsung Internet, which is the Samsung default, has no equivalent flag. Use
Chrome for the install, or use `Fill the screen`, which needs none of this.

**If you would rather not touch a browser flag**, `Fill the screen` is one tap
and gives the identical result on screen. The only thing installing buys is not
having to tap it after each launch.

---

## 2. Try it right now, with no robot

There is a complete simulator behind the console, and it runs the DEPLOYED
policy by default (section 1). Anywhere the repo is checked out:

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python sim_server.py --prefilled
```

It prints a URL. Open it on the laptop, and open the same URL on the phone
over the same wifi. A fake 6.0 x 5.0 m room with a partition and a 0.9 m
doorway; click anywhere and the tank drives there.

- `--prefilled` starts with the room already mapped, so goals across the room
  work immediately. Drop it to watch the map get built by the startup pivot
  scan instead.
- `--port 8080` to change the port, `--token secret` to require a shared
  secret, `--speed 0.5` to start at half speed.

**What is real in that and what is not.** Real: `TankController`, the mode
arbiter, `RuntimeConfig`, the whole command set, `world_map`, `world_planner`,
`ray_extractor_v2`, `safety.py`, the web server and every byte of the
frontend. Fake: the room, the LiDAR (a 2D ray cast extruded to the height of
whatever it hit, which does model the 157.5 deg rear blind arc), and the
chassis (first-order wheel lag into the measured yaw gain). **It proves the
software works end to end. It says nothing about how the policy behaves on a
real floor.**

The fake LiDAR returns full-height structure and the floor between here and
there, so the **Cloud** view can be exercised without carrying a tank into a
room. None of those extra points can reach the policy: the floor returns sit
below the band's 0.07 m floor and are dropped by the filter both
`OccupancyGridV2.update` and `_visibility` apply, and the wall stripes that do
fall inside the 0.07 to 0.48 m band land on cells a band slice has already
painted. `tests/test_cloud_map.py` group 9 asserts that by
running the grid both ways on the same seed and comparing the codes, the rays,
the validity flags and the low channel bit for bit, rather than by saying so
here.

**The pilot is the real policy.** `sim_server.py` defaults `--checkpoint` to
`tank_api.DEPLOYED_CKPT`, the same policy `control_node_v3.py` drives, so the
console exercises the trained network and not a stand-in. The path is
deliberately NOT repeated here: this paragraph named `model_3000` for two
checkpoint bumps after that stopped being true, which is CLAUDE.md 18.1 in a
document instead of in code. Read `tank_api.py` for which policy that is.

It reads the OBSERVATION CONTRACT off the checkpoint the same way the node
does, so a 258-dim policy and a 263-dim gimbal one both just load;
`--gimbal-contract` overrides it for a pre-2026-09-08 run that did not
record its own mode. The startup line names the contract it inferred and
why. `StubPilot` - pure pursuit with a
clearance brake, nothing learned - survives only as the FALLBACK for when
that file is missing, e.g. a fresh clone without LFS. When it is in use the
console shows an orange banner and `hello.caps.policy` reads `"stub"`; with
the real policy loaded it reads the checkpoint path, so **read that field
rather than assuming**.

---

## 3. On the Jetson

```
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python control_node_v3.py
```

Still needs, in separate terminals, and **LiDAR FIRST, then FAST-LIO**:

```
ros2 launch unitree_lidar_ros2 launch.py
ros2 launch fast_lio mapping.launch.py config_file:=unilidar_l2.yaml
```

`control_node_v3.py` prints the URL to open. Useful flags:

```
--host 0.0.0.0 --port 8080     where to serve (default, i.e. the whole LAN)
--token <secret>               require ?token=<secret>; use it on any shared network
--map lab                      load maps/lab.npz at startup
--speed 0.5                    start at half speed
--no-scan                      skip the startup pivot
--dry-run                      run everything, drive nothing
--pose-velocity                differentiate the pose instead of the wheels
--no-cloud                     do not build the 3-D LiDAR point cloud layer
--cloud-voxel 0.04             its resolution; halving it quadruples the count
```

Everything else an operator might change is **not** a flag, deliberately. Per
`CONTROL_API.md` rule 2, speed, wheel ceiling, stop distance, arrival radius,
the geofence and the unknown-space policy all live in `RuntimeConfig` and are
changed live from the console.

`control_node_v2.py` is untouched and still runs the old configuration,
exactly as v1 was left alone when v2 was written.

---

## 4. What the controls do

**Mode strip and STOP.** Idle / Manual / Auto / Explore, and one red button.
Priority is `ESTOP > MANUAL > AUTO/EXPLORE > IDLE`. ESTOP **latches**: it
refuses every other transition until cleared, and clearing it returns to IDLE
rather than resuming whatever was happening. `Space` is a keyboard estop.
`safety.py` sits *below* all of it and applies to manual driving too.

**Click or tap the map.** A green marker appears with the distance and a GO
button. That second tap is on purpose: a stray tap while panning should not
send the tank somewhere. If the route is impossible the bar turns red and says
why, in words: "outside the mapped area", "that spot is inside an obstacle",
"outside the geofence", "no route - it is walled off". A goal that lands a few
centimetres inside a wall, which happens constantly when aiming at a doorway,
is nudged clear rather than refused, and the toast says it was moved.

**Manual driving.** Hold the pad, or hold `WASD` / the arrow keys. Release and
it stops. The browser sends a drive command at 20 Hz and the robot drops the
wheels to zero if none arrives for 300 ms, so a phone that walks out of wifi
range stops the tank rather than leaving the last command running. Reverse is
capped at 40% of forward speed, because the rear blind arc means the forward
hard stop cannot help going backwards.

**Explore.** Drives to the nearest frontier by *geodesic* distance, repeatedly,
until nothing reachable is unmapped, then stops. Geodesic and not straight line
because the nearest unmapped patch as the crow flies is usually behind the wall
the tank is standing next to.

**Spin and scan.** Re-runs the startup pivot to thicken the map from where the
tank is now.

**Keep-out fence.** Draw a circle by dragging, or an area by tapping corners
and pressing Finish. The planner masks everything outside it as blocked, so no
route ever leaves it, and `goto` refuses goals outside it. It is saved inside
the map file. This is the main containment for testing.

**Show.** Turn off the ray fan, the low-hazard ticks, the route or the fence.

**Fill the screen.** The arrows at the left end of the bar. It takes **both**
chromes at once: the browser's tabs and URL bar through the Fullscreen API, and
the console's own bar surface, rail and phone tabs through a class, so the map
fills the whole screen. `Escape` or the same button comes back out, and `F11`
still does what it always did - the button follows it either way.

Both halves together, because either alone is a control that looks like it
worked and did not: full screen over the three-panel layout is still a rail
eating a third of a tablet, and the collapsed layout inside a tab still has a
URL bar over it.

Nothing that stops the tank is hidden. STOP and the mode strip stay on screen
as floating chips over the map. The joystick does not, because it lives in the
rail - so manual driving means leaving, which is the same button again.

**Install.** Appears in the bar only when the browser will actually accept an
install, which over plain HTTP on a LAN address it will not - see section 1c
for how to change that on an Android tablet. Installing is the only way to get
a console that LAUNCHES with no browser chrome, since no page may enter full
screen without a tap. On iOS the equivalent is Share, then Add to Home Screen,
which needs no secure context and is why the iPhone already behaves that way.

**The layout half sticks across reloads and the full screen cannot**, because
no page may enter one without a user gesture. So a reload comes back to the
collapsed layout in an ordinary tab, and the next tap means "take the browser
chrome too" rather than "undo the layout". In an installed window there is no
browser chrome to take, so the button only moves the layout and never asks.

### Reading the map

| | |
|---|---|
| dark slate | seen, and clear |
| amber | seen, and solid |
| near black | **never looked at**, which is not the same as clear |
| dashed grey rays | that direction has never been observed |
| bright cyan rays | a live return, with a dot at the hit |
| orange ticks | the **low channel**: 33 to 70 mm things that stop the tank dead and that the main fan physically cannot see |
| green line | the planned route |
| two cyan dots | the waypoints the policy is actually chasing |
| pink ring | the goal |
| bright cyan cells | the **live map**: what the policy can see right now |
| dashed circle at the nose | the near-field blind disc, 0.36 m |
| fat dim wedges behind | the 13 **rear sectors**, each 16.2 deg wide |

The "never looked at" colour matters more than it sounds. Drawing unobserved
space as clear is how an operator sends the tank into a wall it has not seen.

### The third map: what the LiDAR actually sees

**Map / Cloud**, top right. The two grids above are the tank's OPINIONS - one
says where it may drive, the other says what its rays read right now. Both are
2-D, both keep only the 0.07 to 0.48 m band, and both throw away the floor, the
ceiling, the tops of the tables and everything above knee height.

The **Cloud** view is the raw thing: every return the LiDAR has made, at every
height, voxelised at 4 cm and kept. It is what rviz shows, and it is the
quickest way to answer "is the sensor seeing the room at all", because it is
the only view with nothing filtered out of it.

**Nothing steers on it.** It is built on its own thread, read by the web server
and by nothing else, and no policy, planner or safety check has ever seen it.
Do not read a good cloud as evidence that the tank can drive.

| | |
|---|---|
| drag | orbit |
| two fingers, or shift-drag | slide across the floor |
| pinch or scroll | zoom |
| tap | set a goal, on the floor under your finger |
| **Top** | straight down - the same orientation as the map, x right, y up |
| **Side** | eye level |
| **Ceiling** | hide everything above a height. This is the one to reach for: looking down at a room whose ceiling is mapped shows you the ceiling |

Colour is height above the floor, with the key bottom left. The point size,
the colour mode, **Fit** and **Forget the cloud** are on the Map tab.

Three things it is worth knowing:

- **It only grows.** Nothing decays, because it is not a driving map and a
  smear that has been driven through is still evidence of where the tank has
  been. `Forget the cloud` is the reset.
- **A voxel needs two scans.** One return can be a dust mote or a reflection
  off a glossy floor, and nothing here ever expires, so speckle would
  accumulate forever. Two scans costs a tenth of a second.
- **It is streamed as a tail, not re-sent.** A published voxel is never
  unpublished, so each browser is sent only what it does not have. A room
  costs a couple of hundred kB once; after that it is a few hundred voxels a
  frame. A phone joining an hour in pays for the room once.

`--no-cloud` turns it off on either the robot or the simulator, and the view
then says so rather than showing an empty black rectangle. `--cloud-voxel`
changes the resolution; halving it QUADRUPLES the voxel count for the same
room, so it costs memory and wire, not just detail.

### Two maps, and why you want both on screen

The **Show** panel has a "Live map" toggle because there are genuinely two
maps and they legitimately disagree.

- The **planner map** is the amber-and-slate one. It remembers the room and it
  is what the route is computed on.
- The **live map** is the cyan overlay. It forgets in seconds and it is what
  the policy's rays actually read.

A new obstacle appears on the live map about **1.3 s before** it reaches the
route (CLAUDE.md 13.5). So when the tank appears to be driving at something:

- **cyan present, route unchanged** - it can see it, the planner has not
  caught up yet. Normal, and it will re-route shortly.
- **no cyan** - it genuinely cannot see it. That is a sensing problem: check
  the band, the floor plane, or whether the thing is inside the 0.36 m blind
  disc where nothing can be freshly seen.
- **amber with no cyan over it** - remembered, not currently visible. Expected
  for anything behind the tank or outside the 150 deg fan.

Turning the overlay off leaves the old single-map view.

### The ray fan is drawn as what it is

50 fine rays across the front 150 deg, then **13 coarse sectors** covering the
rest. The rear entries are drawn as WEDGES rather than lines on purpose: each
one reports the nearest thing anywhere in a 16.2 deg slice, about five times a
fan ray's spacing, and a hairline would claim a bearing the sensor never
measured. The fan is also drawn from the **sensor**, 5.75 cm ahead of the
point the tank pivots about, because that is where the backend casts from.

Index 0 is **-73.5 deg, the right edge of the fan**, not dead ahead. Dead
ahead is about index 24. Anyone bench-testing from older notes will trip on
that once.

---

## 5. The speed slider is time dilation, not a cap

This is the one design decision worth reading before using it.

The obvious max-speed control clamps wheel speed. That is exactly the mistake
`CLAUDE.md` 11.4 records: the safety layer scales *after* the policy has
decided, so with the policy railed the steering differential collapsed to 1%
of output and the tank could not turn at all.

So the slider does not clamp anything. It sets `k = 1 / speed_scale`, and the
loop runs `k` times slower while dividing every commanded velocity by `k`.
Per-step displacement is then identical to what the policy trained on:

```
(v_policy / k) x (k / 50) = v_policy / 50
```

The policy never saturates, the differential is untouched, distances stay in
real metres, and **half speed means half speed exactly, with no change in
behaviour**. Manual driving is scaled by the same number but not dilated,
because there is no trained per-step displacement to preserve and a stick
should mean what it says right now.

The separate "Wheel ceiling" slider is a genuine safety clamp and is capped at
8.18 rad/s. Above that the bridge clips each wheel independently and destroys
the differential (`CLAUDE.md` 11.5); `safety.py` scales both together and
preserves it.

Setting the slider to 1.0 and leaving it there also fixes HANDOFF 0.3 defect
1 outright: v3 defaults to `k = 1.0` and applies it in v1's direction.

---

## 6. Using a room you already surveyed

The rolling grid the policy sees is an 8 m window that forgets. The console
needs something that remembers, so v3 keeps a second map: `world_map.WorldMap`,
one fixed lattice in the dock frame, growable, 5 cm cells, three states per
cell (unknown / free / occupied). Routes are planned on **that**, which is what
makes "click anywhere in the room" work at all.

To load a survey, put the cloud on the robot and use **Map -> Import a
survey** with its path. Accepted: `.pcd` (ascii or binary, which is what
FAST-LIO writes), `.ply` (ascii or binary little-endian, which is what Polycam
exports), `.npy`, `.npz`, `.xyz`.

**The cloud must be floor-levelled, with the floor at z = 0**, because the
importer keeps only the 0.07 to 0.48 m band. If nothing lands in that band the
import is refused and it tells you the z range it actually saw, which is
almost always the levelling. `sensor_geom.load_level_rotation` and
`floor_plane.py` are what do the levelling on the robot.

What the import does:

1. Points in the band become **occupied** cells.
2. Nothing becomes free, because a bare cloud carries no sensor origins and so
   cannot testify that anything was looked at and found empty.
3. A flood fill from the tank's current position, bounded by those occupied
   cells, marks the interior **free**. That is exactly the claim the walls in
   the cloud license, and no more.

That fill is deliberately run against occupancy dilated by one cell. A survey
cloud does not land on the map lattice, so a solid wall regularly rasterises
with a one-cell hole in it, and a strict fill walks through the hole, escapes
the building and reports the whole map as free space. That is a silent, total
failure that looks like a confident map. It is pinned by a test.

**Save / Load / Forget** are in the same panel. Maps go to `maps/<name>.npz`
and carry the geofence with them. Loading is refused while driving, since
swapping the map out from under a live route leaves the policy chasing
waypoints computed against a map that no longer exists.

---

## 7. Files

New:

| File | What it is |
|---|---|
| `tank_api.py` | the boundary: modes, `RuntimeConfig`, `CommandQueue`, `ModeArbiter`, snapshots. Pure stdlib, no numpy or torch |
| `world_map.py` | the persistent dock-frame map, RLE wire format, `.npz` persistence, `.pcd` / `.ply` / `.npy` / `.xyz` readers |
| `cloud_map.py` | the LiDAR's own 3-D map: voxel accumulation on a worker thread, the append-only wire format, and the epoch that makes a stale cursor unrepresentable |
| `world_planner.py` | routes over the whole map, every refusal with a reason, frontier picking |
| `webserver.py` | RFC 6455 and static files, python standard library only |
| `control_node_v3.py` | the loop, rebuilt to the seams |
| `sim_server.py` | the whole thing against a fake tank, on any laptop |
| `web/` | the console: `index.html`, `style.css`, `app.js`, manifest, service worker, icons |
| `tests/test_web_console.py` | arbiter, config, map, planner, websocket |
| `tests/test_cloud_map.py` | the cloud layer, and the proof that none of it reaches the policy |
| `tests/test_frontend.py` + `tests/js_harness.mjs` | assets, JS syntax, and the browser's decoder against python's encoder |

Unchanged: `control_node_v2.py`, `control_node.py`, `safety.py`,
`ray_extractor_v2.py`, `tank_runtime_v2.py`, `wavefront.py`, everything in
`sim/`, every checkpoint.

No new dependencies. `requirements.txt` is untouched: five packages, and the
web server uses none of them.

---

## 8. What was verified here, and what was not

Verified on this machine, `python run_all_tests.py`, **14 suites, 0 failures**,
plus `verify_fixlists.py` at **140/140**:

- the mode arbiter: estop latches and refuses transitions, the manual
  heartbeat expires to zero, clearing an estop lands in IDLE not MANUAL
- `RuntimeConfig`: every range rejected, a rejected batch changes nothing
- the world map: RLE exact round trip, runs longer than a `uint16` split
  correctly, save/load keeps the lattice, growth preserves world coordinates,
  a diverged pose is refused instead of allocated, the pinhole leak is closed
- all five cloud readers, including binary `.pcd` and a binary `.ply` with
  colour, and `binary_compressed` refused loudly rather than decoded to garbage
- the planner: routes through the doorway, and each refusal by name
- RFC 6455 against the spec's own example key, every payload length boundary,
  unmasked and oversized frames rejected
- the server over a real socket: handshake, state frames, the map frame
  decoded back to exactly the source grid, acks, **fragmented** commands
  reassembled, client pings ponged, bad JSON answered not fatal, path
  traversal blocked, the token enforced on both endpoints
- **the browser's own `app.js`, run under node with a stub DOM, decoding a map
  python encoded**, cells and image row order both exact - and the same for
  the point cloud, whose decoder agrees with `cloud_map.decode_vox16` to under
  0.1 mm. Its silent failure is the half voxel: an index is a corner and a
  point is a centre, and a decoder that forgets the `+ 0.5` draws the whole
  room 2 cm south-west of where it is, at every zoom, looking entirely correct
- **the cloud layer end to end over a real socket**: 44 frames, 17 255 voxels
  sent against a robot total of 17 255, so **zero duplicates** - the
  append-only tail is exact - and a z range of -0.02 to 1.98 m, which is the
  room's real height rather than the 28 cm band
- **the cloud layer is off the control thread**: `submit()` measured at
  0.024 ms median and 0.12 ms worst against 2.7 ms to fold the same 20 000
  point scan in. A display feature does not get to spend a seventh of a
  control period (CLAUDE.md 21.4)
- **the console rendered in a real browser**, laptop and phone viewports: the
  cloud view orbits, zooms, frames the room on entry, clips at the ceiling
  slider, and a tap on the floor in the 3-D view set a goal at (3.13, 0.95),
  planned, drove it and arrived. No page errors in any pass
- controller arbitration against a fake robot: the startup pivot outranks IDLE
  (it did not at first, so the scan silently never ran and the "Spin and scan"
  button silently did nothing), ESTOP outranks the pivot, plain IDLE drives
  nothing
- end to end against the simulator: `goto` planned a 5.54 m route, drove it,
  arrived at 0.145 m, reported `arrived` and returned to IDLE; manual driving
  moved the wheels and the heartbeat lapse zeroed them within 300 ms; the
  speed slider took effect live

Not verified here, and it needs the robot:

- anything against real hardware: I2C, the motor bridge, FAST-LIO, the L2
- the trained policy, because no compatible checkpoint exists yet
- how the console behaves on your actual phone. The layout, touch handling and
  iOS home-screen behaviour are written to spec and unexercised on a device
- whether 10 Hz state and 2 Hz map are comfortable over your wifi. The frames
  are small (a 16 x 16 m map RLEs to about 1.7 kB) but the link is untested

---

## 9. Known limits, stated rather than discovered later

- **The two GRID layers are sent whole, not as deltas.** A room-sized map RLEs
  to a couple of kB and at 2 Hz that is nothing on a LAN. A 40 m warehouse
  would want deltas for those two, and they are not built. The cloud layer is
  the exception and had to be: it is megabytes, so it streams as a tail.
- **The cloud never decays and has a hard cap.** 400 000 voxels, about four
  times what a room this size settles at. Reaching it is reported - the panel
  says how many were refused - and it means something is wrong upstream, not
  that the room is large: a drifting estimator or a loose LiDAR mount smears
  the same wall across dozens of positions. `Forget the cloud` and look at the
  mount.
- **The browser holds the cloud on the GPU and nowhere else.** One buffer,
  allocated for the robot's whole cap, addressed by voxel ordinal. A browser
  with no WebGL gets a message saying so rather than an empty rectangle.
- **No authentication by default.** `--token` is a shared secret checked on
  both the websocket and the REST endpoints. It is not TLS and does not
  pretend to be. Turn it on the moment the Jetson is on a network with anyone
  else.
- **No PWA install on Android**, per section 1. Browser rule, not a bug.
- **`sim_server.py` is not an evaluation harness.** `play_v2.py` and
  `sim/room_eval.py` are.
- **The A\* / waypoint layer question is now half answered.** `world_planner`
  plans over the whole remembered map, so the classic "goal behind a wall"
  case works. The 2026-08-08 local-trap stall (`CLAUDE.md` 11.8) is not fixed:
  nothing here adds breadcrumb stuck-escape, and a reactive policy can still
  sit in a trap the planner routes it out of. That remains open.
