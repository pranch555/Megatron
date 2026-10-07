# WELD_INSPECTION.md - the weld inspection mission, on its own branch

> **Newest state: `HANDOFF_WELD_ORBIT.md` (2026-10-05).** Read it first;
> section 7 below is the orbit's design and measurements.

Started 2026-10-01. Everything about weld inspection lives on the
`weld-inspection` branch, in this file, and nowhere on `main`.

## 0. Branch rules, read before committing anything

- **Weld work is committed ONLY to `weld-inspection`.** Pranav, 2026-10-01:
  the reason is to keep it apart from the box detection work on `main`.
- **What was already on `main` stays there** (his option C): the weld bay
  twin, the room twin with its four weld zones, and the doors page that draws
  them (`292867d`, `cc2eaa2`). Nothing is being removed from `main`.
- **This branch is checked out at `/mnt/ssd/Megatron-weld`, a git worktree.**
  `/mnt/ssd/Megatron` stays on `main`. Several Claude sessions share that
  folder at once, and switching it to this branch would switch every one of
  them, so their next commit would land here. Never `git switch` it.
- `git worktree add` was run with `GIT_LFS_SKIP_SMUDGE=1` and then
  `git lfs checkout`, which fills LFS files from the local cache without
  downloading. Do the same for any new worktree, or it pulls every drive log.
- **`run_tank.sh` hard-codes `TANK_HOME=/mnt/ssd/Megatron`**, so launching it
  from here still runs `main`'s code. That is fine while the weld mission is a
  separate process; it stops being fine the first time a weld change touches
  `control_node_v3.py`.
- Log weld changes in this file, not in `main`'s CLAUDE.md sections.

## 1. The job

The AMR drives to a zone, goes round each weld, and captures sharp images of
it. A model on the DGX inspects the images (an API later, not now). The model
does not care about viewing angle; it needs a good quality image.

The workpieces today, sizes from Pranav 2026-10-01:

```
   piece 1   flat plate        14.5 x 13 cm           below the LiDAR band
   piece 2   T, welds around   38 long x 10 wide x 12 tall cm   IN the band
   piece 3   flat plate        1 ft x 1 ft (30.5 cm)  below the LiDAR band
```

The LiDAR band is 0.07 to 0.35 m (section 5), so the T is an obstacle the
planner and safety layer see, and the two plates are not. Seam layout on
pieces 1 and 3 is not recorded yet.

## 2. Decided

| | | |
|---|---|---|
| zones | **taught**, not discovered: an operator records each zone once | 2026-10-01 |
| zone tag | **a printed tag at every zone**; it gives the zone's exact pose and its identity | 2026-10-01 |
| capture | a scripted procedure at each zone, then the next zone | 2026-10-01 |
| capture, how | **drive all the way round the 2 ft x 2 ft zone with the camera LOCKED on the weld, capturing while moving** (Pranav). Built as a CIRCLE centred on the weld, section 7 | 2026-10-02 |
| inspection | Pranav's own model; this branch only delivers the images | 2026-10-02 |
| camera | FLIR Blackfly S on the gimbal where the D455 was, Jetson USB (3) | 2026-10-01 |
| lens | Fujinon 25 mm; **OK to refocus** (3b) | 2026-10-01 |
| image | the model needs **no blur**, so full sharpness; any angle | 2026-10-01 |
| driver | **Aravis** from apt via `setup_blackfly.sh`; Spinnaker needs a Teledyne login | 2026-10-01 |
| the D455 instead | **tried and REJECTED** (Pranav: "it's terrible and can't be used at all"). On the gimbal at its 30 deg stop a centred weld is 52.4 cm from the AMR's side at 1.14 mm/px across and 2.2 along the floor (the Blackfly: 0.079), the beads only stripes, and the marker frame's 2 cm markers unreadable (18 x 9 px). Its branch `weld-d455` was deleted. **Stay on the Blackfly; the autofocus lens replaces the Fujinon, and then only the lens numbers (`weld_orbit.LENS_F_MM`, the focus) and the circle change** | 2026-10-07 |
| driving | `model_3000`, unchanged, through ordinary `goto`; it has no gimbal in its contract and the best hardware record (7 of 7, CLAUDE.md 23) | proposed |
| discovery by the Pi AI camera | later, as another way to fill the zone list | deferred |

## 3. The camera: a FLIR Blackfly S BFS-U3-50S4C, on the Jetson's USB 3

Identified 2026-10-01 from its own USB descriptor, after a reseat (the first
two looks found no USB event at all: a plug not seated, not a dead camera):

```
   Bus 002 Device 004: ID 1e10:4000 Point Grey Research, Inc. Blackfly S BFS-U3-50S4C
   iManufacturer FLIR   bcdUSB 3.10   MaxPower 896 mA   on usb 2-1.4, SuperSpeed
```

Published spec for this model (Edmund Optics listing, checked, NOT from
memory - memory said IMX264, which is the 50S5): Sony **IMX547**, 5.0 MP,
**2448 x 2048**, **2.74 um** pixels, 1/1.8", **global shutter**, 72 fps,
8/10/12 bit, colour, **C-mount lens**. Sensor area 6.71 x 5.61 mm.

Wiring: camera on the Jetson by USB; only the gimbal and the Pi AI camera
(IMX500) are on the Pi.

**It is a USB3 Vision (GenICam) camera, not a webcam**, so there is no
`/dev/video*` and OpenCV's `VideoCapture` cannot open it. Three things are
missing, all needing sudo:

- a driver: **Aravis 0.8** from Ubuntu's repositories. FLIR's Spinnaker
  SDK + PySpin would also work, but Teledyne puts it behind a login (checked
  2026-10-01: only the two programmer guide PDFs are public). `python3-gi`
  3.42.1 is already installed and `tank_venv` has
  `include-system-site-packages = true`, so `import gi` already works there
  and only the Aravis typelib is missing (`Namespace Aravis not available`)
- **access**: the device node is `crw-rw-r-- root root`, so a udev rule for
  vendor `1e10`
- **USB buffer**: `usbfs_memory_mb` is **16**; FLIR asks for 1000 for a
  camera this size

### 3a. First frames, 2026-10-01

After `setup_blackfly.sh` (usbfs 1000, node `root plugdev rw-rw-r--`):

- The camera reports itself as **Blackfly S BFS-U3-50S4C, serial 26315372,
  firmware 2104.0.351.0**, sensor 2472 x 2064 with a 2448 x 2048 image,
  USB link 500 MB/s, 35 C. It powers up in Continuous with trigger OFF.
- **Aravis must run in ASYNC USB mode on this Jetson.** In the default SYNC
  mode the 52-byte leader arrives and the first 1 MB payload transfer never
  completes (every pop a timeout, `n_transferred_bytes` 52). In ASYNC the
  same stream delivers **31 of 31 complete frames** at 2448 x 2048 BGR8.
  Both tools set it; anything new that opens the camera must too.
- Aravis 0.8.20 has no `ArvDevice.get_feature_value_as_string`; read
  features through `dev.get_feature(name).get_value_as_string()`. Ubuntu's
  `aravis-tools` ships only `arv-viewer-0.8`, no `arv-tool`.
- First frame: the ceiling (tiles and a vent, ~2.4 m), crisp at 1:1, so the
  lens is focused FAR today. Auto exposure stopped at **15 ms and made up
  the rest with 17.9 dB of gain**, so the image is noisy in room light.
  Colour reads purple (mean B 86, G 77, R 86): check white balance against
  a white sheet before trusting colour.
- The gimbal read (`gimbal_point.py --read`, which commands nothing)
  **tilt 68.7 deg UP, past its calibrated 65 deg limit**: the camera has
  tipped back with the servo relaxed. `--pan 0 --tilt 0` holds it level.

Tools, both on this branch:

```
   blackfly_probe.py   identity, formats, one auto-exposed frame, sharpness grid
   focus_assist.py     live centre sharpness with exposure frozen, to set focus
```

`focus_assist.py` smoke-tested on the ceiling: 73 readings in 10 s, steady to
about 1% on a still scene (186.8 / 184.3), best frame saved on exit.

### 3b. The lens: Fujinon HF25SA-1, 25 mm, f/1.4 to f/22

From Pranav's photo, 2026-10-01; spec checked against distributor listings:
minimum object distance 100 mm, 2/3" format (so it covers this 1/1.8"
sensor), **manual focus and manual iris, each with a locking screw**.

**It is fixed FOCAL LENGTH, not fixed focus.** Both rings are held with
masking tape, so someone set them on purpose. Find out whose setting it is
before moving it.

On this sensor, f = 25 mm = 9124 px:

```
   field of view    15.3 x 12.8 deg    2 atan(6.708/50), 2 atan(5.612/50)
   frame at 0.6 m   161 x 135 mm       0.066 mm per pixel
   frame at 0.8 m   215 x 180 mm       0.088 mm per pixel
   frame at 1.0 m   268 x 224 mm       0.110 mm per pixel
```

A telephoto view: detail to spare and a small frame. Aiming has to be good
to a few cm (1 deg at 0.8 m is 14 mm; the frame's half-height is 90 mm).

**Depth of field is the binding constraint.** Focused at 0.8 m, thin lens,
`H = f^2 / (N c)`, near `= sH/(H+s)`, far `= sH/(H-s)`:

```
              c = 2 px (5.5 um), full sharpness    c = 6 px (16 um), ~0.26 mm/px
   f/5.6        0.77 - 0.83 m     6 cm                0.72 - 0.91 m    19 cm
   f/8          0.76 - 0.85 m     9 cm                0.69 - 0.96 m    28 cm
   f/11         0.74 - 0.87 m    12 cm                0.65 - 1.04 m    39 cm
```

Diffraction caps the left column: the Airy disk is `2.44 x 0.55 um x N`,
10.7 um at f/8, about 4 of these 2.74 um pixels, so stopping past ~f/8 buys
depth by softening every image. What follows:

1. **The 0.25 m arrival tolerance is bigger than the sharp zone** at full
   sharpness. So the capture needs a fine-positioning step: distance from the
   tag, a short straight creep on the encoders to the focus distance, then a
   few frames a couple of cm apart, keeping the sharpest. That is a scripted
   straight move outside the policy, like `stall_watch`'s back-off. Open
   design question: a new node command, or MANUAL `drive`.
2. **Answered: the model needs NO BLUR, so the left column applies.** The
   lever is distance, because depth of field grows with its square. At f/8,
   c = 2 px (`H` = 14256 mm):

   ```
      focus at   sharp from - to     depth   frame         mm per pixel
       0.8 m     0.76 - 0.85 m        9 cm   21 x 18 cm      0.09
       1.0 m     0.93 - 1.08 m       14 cm   27 x 22 cm      0.11
       1.2 m     1.11 - 1.31 m       20 cm   32 x 27 cm      0.13
       1.5 m     1.36 - 1.68 m       32 cm   40 x 34 cm      0.16
   ```

   **Proposed working distance: 1.2 m, focused there, f/8**, to be confirmed
   on the bench. 0.13 mm per pixel is still far finer than a weld bead, the
   frame takes piece 1 and a piece 3 seam whole, and 20 cm of depth turns
   item 1's fine positioning into a coarse correction plus a short focus
   bracket. The T's 38 cm seams want a small pan, or 1.42 m to fit one frame.
3. **View each seam side-on.** From 0.41 m looking at a floor point 0.8 m
   away (30.5 deg down, half VFOV 6.4 deg, slant `h / sin`), the frame's top
   edge is at ~1.00 m and its bottom edge at ~0.68 m. With ~9 cm of depth
   only about 30% of the image height is sharp, and a seam running ACROSS
   the image stays in that band.
4. **About 21 cm of seam per frame at 0.8 m.** Panning +/-15 deg from one
   spot pushes the seam only 2.8 cm further away (`0.8 / cos 15 = 0.828`),
   inside f/8's depth, so one stop covers ~0.64 m of seam
   (`2 x 0.8 x tan 15 + 0.215`).
5. **Zone tag about 12 cm, read from 1.2 to 2 m during the approach.** There
   it fits the frame (0.40 m wide at 1.5 m). Blur, `b = (f^2/N) |d - s| /
   (d (s - f))` at f/8, against tag cells of 55 to 73 px: focused at 0.8 m it
   is 17 px at 1.5 m and 22 px at 2 m; focused at 1.2 m it is 5 px and 10 px.

It draws up to 896 mA against USB 3's 900 mA: keep it on a port on the
Jetson itself, never a passive hub. The camera body and a C-mount lens sit
differently on the gimbal than the D455 did, so the 0.4064 m height and the
tilt zero must be re-measured.

## 4. The plan

1. **Teach.** Drive to each zone in MANUAL and save it, or click it on the
   map. Per zone: the tag id, the workpieces' outline as a **keep-out**
   (a flat plate is invisible to the LiDAR, see 5), each weld seam, and the
   capture recipe. Positions are stored **relative to the zone's tag**, so a
   restart that moves the odom frame only costs the coarse approach.
2. **Approach** the zone with an ordinary `goto`.
3. **Find the tag** with the gimbal. Known printed size gives distance and
   heading from one image (`cv2.solvePnP`), so the seams are placed to a few
   cm. No tag: carry on with the taught positions and mark the images
   `unrefined`.
4. **Plan viewpoints** round each seam inside the camera's sharp band, drop
   the unreachable or blocked ones, walk round in one direction. The T needs
   both sides of the stem.
5. **At each viewpoint:** `goto`, wait for stopped, aim the gimbal at the
   seam from **where the tank actually stopped** (so the 0.25 m arrival
   tolerance changes distance a little and never the framing), wait for the
   gimbal to settle, take a burst, keep the sharpest, reject and retake if
   blurred or badly exposed.
6. Next viewpoint, next zone, back to the start.

Every image is saved with: weld id, zone, viewpoint, tank pose, gimbal
angles, camera intrinsics, time, sharpness score, refined or not. One folder
per run, and **that folder is the contract with the DGX**.

The mission is a separate process on the console's websocket and the
`tank_api.CommandQueue`, never on the 50 Hz control thread (CLAUDE.md 21.4).
It should be a sibling of `box_mission.py` / `box_inspect.py`, which already
do standoffs, reachability from one geodesic flood, gimbal ALIGN, a visited
set and operator suspension, and it reuses `stall_watch.py`. It can be tested
end to end in `sim_server.py` before the AMR moves.

## 5. Physical limits, with the numbers

- **The odom frame moves every time FAST-LIO starts** (no relocalisation,
  OFFICE_PLAN 5). Launch from a taped start box; 1 degree of placement error
  is 7 cm at 4 m, inside the 0.25 m arrival radius. The tag does the rest.
- **Flat plates are invisible to the LiDAR.** Its band is 0.07 to 0.35 m
  above the floor, the low channel is off (CLAUDE.md 22), ground clearance is
  0.033 m. So keep-outs are required, and the policy only avoids what its
  rays see, so a viewpoint goal must sit at least arrival radius (0.25 m) +
  swept radius (0.208 m) + a margin from any keep-out edge. Planner keep-outs
  are new work: the geofence today is one include region, not holes.
- **Anything tall enough for the LiDAR** (the T's stem, if over 7 cm) needs
  the usual 0.65 m standoff from the sensor (`box_inspect`: 0.30 stop + 0.25
  arrival + 0.10 margin), or the safety layer strips forward motion and the
  AMR pivots in place (CLAUDE.md 22.12).
- **Looking down:** the D455 lens sat at 0.4064 m and the gimbal commands at
  most 30 degrees down, so the frame centre meets the floor about
  0.4064 / tan(30) = 0.70 m ahead of the lens. Re-measure for the new camera.
- **The focus is adjustable and the depth of field is shallow** (3b). Pick
  the standoff first, then focus the lens there and lock it.
- **Tags on a small upright stand, not flat on the floor.** From a 0.41 m
  camera a floor tag 2 m away is seen at 11.5 degrees and foreshortened to
  20% of its height. An AprilTag 36h11 about 12 cm across (sized for the
  25 mm lens, 3b item 5), at a fixed corner of each zone, facing the
  approach.
- **FAST-LIO has died about 10 minutes into long drives** (CLAUDE.md 28.5).
  The mission pauses on `watchdog_odom` and early runs stay short.

## 6. Open, in order

**Superseded in part by section 7 (2026-10-02):** item 5's capture is now the
orbit with the lock, built and tested in simulation. Section 7.8 is the
current list.


1. ~~Identify the camera and lens, install a driver, take a frame~~ DONE
   (3, 3a, 3b).
2. Refocus to the working distance with `focus_assist.py` (iris to f/8
   first, text page 1.2 m from the lens front, turn to the peak, lock).
   OK'd by Pranav. Then check white balance on a white sheet. Record
   where the seams are on pieces 1 and 3.
3. Calibrate its intrinsics with a printed checkerboard.
4. Measure its sharp distance band, and its height and tilt zero on the
   gimbal.
5. Build phase 1: taught zones, mission runner, capture, run folder.
6. Phase 2: tag refinement and labels. Phase 3: image quality gate.
   Phase 4: discovery. Later: the DGX uploader. Optionally feed results to
   the room twin's `/api/room/scan`, which already speaks pass / defect.

## 7. The orbit: the camera locked on the weld while the AMR drives round it (2026-10-02)

Pranav, 2026-10-02: the camera on the gimbal is now the Blackfly; at each
zone the AMR "will drive around the zone of the weld which is 2ft by 2ft
square and drive all the way around the zone and capture images from all
sides... I need the camera to lock onto the weld even as the AMR is moving."

**Built and tested in simulation. NOT driven on hardware.** Nothing in
`control_node_v3.py` changed: the orbit drives through the console's own
MANUAL path, so `run_tank.sh` running `main`'s node is fine (section 0).

### 7.1 Why a circle, and why it makes the lock easy

- **The lens forbids the square's edges.** At f/8 and 1.2 m the sharp band
  is 1.11-1.31 m (20 cm). Following the edges changes the distance by the
  corner-to-edge ratio, 1.41, so 1.2 m becomes 1.7 m at a corner. On a
  circle centred on the weld the distance, the focus, the scale (0.13 mm per
  pixel at 1.2 m) and the lighting angle stay the same in every picture.
- **On a circle the gimbal barely moves.** The chassis yaws at v/R and the
  bearing to the centre turns at the same v/R, so in the chassis frame the
  weld does not move: pan is a constant (+85.1 deg, weld on the left, tape
  mount), measured constant to 1e-6 deg round a whole lap. The gimbal's
  0.17 s lag only meets the small wobbles of the path.

### 7.2 The focus distance sets the circle

The 30 deg tilt stop means a floor weld cannot be closer than 0.70 m
horizontally. Tape mount, weld on the floor, f/8:

```
   focus  tilt   chassis R   clear floor   AMR to zone corner   sharp band
   0.82   29.7     0.71         1.83            0.18             9 cm
   1.00   24.0     0.91         2.23            0.38            14 cm
   1.20   19.8     1.13         2.67            0.60            20 cm
```

**Lock the focus ring first; the orbit follows it** (`--focus-m`). A focus
the tilt stop cannot reach is refused by name (0.75 m: "needs 32.8 deg of
tilt down"). The zone's corner circle (0.431 m) must clear the chassis by
0.10 m with 15 deg of heading error, because flat plates are invisible to
the LiDAR (section 5).

### 7.3 What was built

| file | what |
|---|---|
| `weld_orbit.py` | pure: the lock (`look_at`, a fixed point that is exact with a lever arm, through `colour_fusion.camera_to_odom`, the ONE forward model), the circle's geometry and refusals, the circle-following controller, the stations, and the mission state machine (acquire, enter, orbit, optional pause, done, abort) |
| `weld_orbit_sim.py` | the training plant (`sim.tank_dynamics`, command EMA pre-inverted because MANUAL has none), the node's 10 Hz snapshot of a 0.24 s old pose, the 0.30 s MANUAL heartbeat, and a gimbal with the measured lag, slew, 18 Hz read-back, 0.088 deg noise and 0.98 deg backlash |
| `weld_orbit_run.py` | the program: `--mode plan / track / orbit / boresight`, `--sim`; HTTP to the node, the Pi's gimbal server, the camera; writes the run folder |
| `blackfly.py` | the camera with FIXED exposure and gain, raw BayerRG8, a timestamp per frame, a ring, raw PGM saving |
| `weld_develop.py` | raw frames to PNG/JPEG anywhere, `--best-only` per station, grey-world white balance |
| `lens_view.py` | live view in a browser on :8092 to set focus and iris (OpenCV here has no GUI) |
| `tests/test_weld_orbit.py` | 53 checks, registered in `run_all_tests.py` |

Design decisions with the number behind each:

- **Speed is chosen so the orbit's yaw is a WHOLE number of board counts.**
  One count of wheel difference is 3.07 deg/s of yaw. The default puts the
  yaw on exactly 2 counts: 0.121 m/s at R 1.125, a 59 s lap.
- **The gimbal re-aims only past a 0.5 deg deadband, and no frame is asked
  for within 0.32 s of a re-aim** (lag 0.17 + settle 0.10 + margin). The
  servo runs at SPD 0 / ACC 0, so each new target is a burst at up to
  280 deg/s (CLAUDE.md 28.4), and 0.3 deg inside an exposure is 48 px of
  smear at 9124 px of focal length. Measured over six randomised orbits: the
  worst shot averaged **1914 px/s without and 273 with (7x)**, ranging 1.5x
  to 15x per run, and the gimbal moves 10x less. The first measurement was
  one seed at 1.4x; a single run is a draw.
- **Raw frames, not PNG.** A lossless PNG of a 2448 x 2048 frame takes
  877 ms on this Jetson and a raw BayerRG8 PGM 8.5 ms (5.0 MB, read back bit
  for bit). Colour is developed later; a real frame re-mosaiced and
  developed matches the original to 1.0-1.6 grey levels with the same
  channel means, so red and blue are not swapped.
- **The pointing file is `weld_camera_mount.json`, not
  `tank_camera_mount.json`.** The latter's 4.63 deg tilt zero is the D455's.
  A 6.4 deg half-height cannot absorb an unmeasured zero, so `--mode
  boresight` measures pan and tilt zeros from one printed ArUco marker
  (`--print-marker`), solved by Newton on the real projection; the test
  recovers a 1.7 / 4.6 deg offset to 1e-3 deg.

### 7.4 Measured in simulation (tests/test_weld_orbit.py, 53 of 53)

Scored on the TRUE camera at the TRUE pose, never on the mission's belief.
Eight orbits: nominal, four randomised plants (yaw gain 0.22-0.31, pull),
clockwise, 1.0 m focus, a wrong pose-lag guess, stop-and-shoot.

```
   every orbit             done, 36 of 36 stations
   radial error, worst     2.0-3.2 cm     (the lens allows 7.5)
   true aim, worst shot    0.71-1.16 deg  (frame half-height 6.4)
   true slant, every shot  1.198-1.222 m  (sharp 1.107-1.310)
   weld image speed at the shot, moving    p95 <= 250 px/s, worst <= 400
                                 stopped   worst 20 px/s
```

Smear is speed x exposure, so moving: **2 ms gives <= 0.8 px, 15 ms
<= 6 px**; stopped at each station (`--pause-s 0.6`, 112 s a lap): 15 ms
gives <= 0.45 px. The plan printout reads these bounds from
`weld_orbit.SIM_SHOT_SPEED_*`, the same constants the test asserts.

Guards, each shown to fire AND to stay quiet on an honest lap: ESTOP
mid-lap, a silent gimbal, a start 0.9 m off the circle (refused before
moving; mutation-tested: without the guard it drove 1.15 m), and the
safety layer stripping forward motion (abort on no progress).

The full runner was also run in real time with `--sim`: 36 of 36, 108
frames, 541 MB, through its threads, node polling and frame saving.

### 7.5 THE LIGHT IS THE BINDING CONSTRAINT FOR SHOOTING WHILE MOVING

Measured 2026-10-02 with the cover off: auto exposure stopped at **15 ms and
17.9 dB, both at their ceilings**, and the frame was still underexposed (mean
55 of 255 on a white wall and bag). With the ceiling raised in `lens_view.py`
it took 100 ms. Moving needs about 2 ms for under a pixel of smear, so in
this room's light there is roughly **50x too little light at the current
iris**, and f/8 for depth of field makes it worse. Software cannot buy that.
Options, in order: a light on the camera (an LED ring or bar, ideally
strobed from the Blackfly's exposure output); or `--pause-s` (stop at each
station, the same circle); or open the iris and accept a thinner sharp band.

### 7.6 Found on the way

- **The camera droops past the gimbal's stop when relaxed**: read 41.6 deg
  down against the 30 deg firmware limit. The heavier Blackfly and lens load
  the tilt servo. Commanded, it holds (pan -90.29 / tilt 20.13 for 20.00).
- **30 deg down is the floor of the gimbal**, and asking for 35 is clamped.
  To look steeper the camera must be pitched on its bracket.
- **The system disk is full** (`/`, 56 GB card, 289 MB free; the SSD has
  817 GB). Opening Firefox on the Jetson's screen tipped it over and the
  next write failed. Firefox's cache was cleared and the window closed; a
  41 MB apport crash file from a test run was deleted. It was already
  about 96% full before today and needs a clean-up (snap chromium 1.5 GB,
  `.vscode-server` 5.3 GB). Run folders go to the SSD by default.
- A daemon thread still inside a torch op at exit aborts Python ("terminate
  called without an active exception") and apport drops a crash file on
  the system disk. Every thread in the runner is now joined on exit.

### 7.7 Verified, and what is not

Verified: 53 of 53 in `tests/test_weld_orbit.py`; the runner end to end with
`--sim`; the camera opened, auto-exposed and framed a real scene; the gimbal
commanded and read over Tailscale; `weld_develop.py` on a real frame.

**NOT verified: nothing has been driven.** Specifically:

- `blackfly.py` with FIXED exposure has not opened the real camera yet,
  because `lens_view.py` holds it while the lens is being set
- `--mode boresight` has never seen a real marker
- the camera's height, lever arm and zeros on the gimbal are tape or zero
- **track vibration is not in the simulation**: the smear bounds are the
  floor, not the forecast. The first real lap must measure it, with
  `--mode track` (the operator drives) before `--mode orbit`
- the intrinsics are the spec sheet (9124 px), not a checkerboard

### 7.8 Next, in order

1. Lock the focus ring at the chosen distance (1.0-1.2 m recommended), note
   the iris, then stop `lens_view.py`.
2. `weld_orbit_run.py --mode boresight --weld-ahead <taped D> --write`, AMR
   parked, a printed marker on the taped point.
3. Decide the light: an LED on the camera, or `--pause-s`.
4. `--mode track` with Pranav driving by hand round a weld: the lock on real
   hardware with no autonomy, and the first vibration measurement.
5. `--mode orbit`, slow, with a hand on ESTOP.
6. Zones and tags (section 4) replace `--weld-ahead`.

**Superseded by section 8 (2026-10-05):** the light is decided (the lamp on
the gimbal), the distance is 50 cm rather than 1.0-1.2 m, and the boresight
now looks sideways (`--weld-left`), not ahead.

## 8. The image lock, the gimbal light and 50 cm (2026-10-05)

Pranav, 2026-10-05:

> "there is a flashlight that is on the gimbal that can be turned on and off
> from pi. It can be turned on the entire time its capturing the images. The
> tank should be 50 cm from the weld itself and i need the camera to lock
> onto the weld, it cant deviate as the tank drives around it ... the lens is
> zoomed in so any small change in the tank will change a lot in terms of the
> view for the camera so the camera needs to stay locked onto the subject and
> constantly adjust ... We can try another thing where the tank stops and
> captures the images every 30-45 degrees ... after i have tested the
> constant driving."

**Built and tested in simulation, with a rendered camera. NOT run on the
AMR.** Nothing in `control_node_v3.py` changed. Three files that run on the
Pi changed (`gimbal_server.py`, `gimbal_link.py`, `gimbal_driver.py`); the Pi
needs the new copies before the light works (8.2).

### 8.1 50 cm is past the gimbal's tilt stop, by about 10 degrees

The gimbal stops at 30 deg down, in the board's firmware, measured
2026-09-08 (only a reflash moves it). With the camera at 0.4064 m:

```
   AMR's centre 50 cm from the weld      needs 38.6 deg down
   AMR's near side 50 cm from the weld   needs 34.0 deg down
   closest the 30 deg stop allows        0.71 m to the AMR's centre
```

At the stop the weld sits in the bottom part of the 6.4 deg half-height
frame, not the middle. **The fix is mechanical: pitch the camera down 10 to
12 deg on its bracket** (a wedge), so the gimbal works inside its range; the
boresight then measures the new tilt zero and everything follows from it.
`--mode plan --radius-m 0.5` refuses and says how many degrees;
`--tilt-zero 12` plans as if the wedge were fitted.

What 50 cm then means for the lens (f/8, c = 2 px, as 3b):

```
   focus distance, lens to weld     0.651 m      ** set the ring here **
   sharp band                       0.623-0.683 m, 6 cm deep, +/-3
   picture                          17 x 15 cm, 0.071 mm a pixel
   lap at 2 board counts of yaw     0.054 m/s, 59 s, 36 stations
```

**And the plates must fit inside about a 40 cm square.** At 50 cm the
chassis passes 0.405 m from the weld on its near side, inside the corners of
a 2 ft zone (0.431 m), and flat plates are invisible to the LiDAR (5). The
plan refuses the full 2 ft zone and names `--zone-side`; 0.40 m passes with
0.105 m to spare, 0.30 m with 0.18 m.

### 8.2 The light

`{"T":132,"IO4":L,"IO5":L}`, json_cmd.h's LED command on the General Driver
board, two PWM outputs at 0-255. Waveshare's own app sends IO4 as the "base"
light and IO5 as the "head" light on the pan-tilt. **That is sourced from
their app, not checked on this board**, so the default lights BOTH: whichever
the lamp is wired to comes on, and on this robot the other drives nothing.
`--light-channels IO5` narrows it once the bench has said which.

- `SerialGimbal.set_light` writes it twice (the board gives no read-back for
  the LED); the server applies each request once per sequence number and
  quotes back the level and the sequence, so the client can see it landed.
- The run turns it on BEFORE the lock is taken (the lock needs the light),
  re-sends it every 2 s, and turns it off on the way out however it ends.
- The Pi's server turns it off on its own deadman (2 s of silence) and on
  shutdown, so a run that dies with the light on does not leave it lit.
- **An older `gimbal_server.py` refuses the command** (unknown kind) and the
  run prints "LIGHT NOT CONFIRMED ... copy gimbal_server.py, gimbal_link.py
  and gimbal_driver.py to the Pi". Tested both ways.

### 8.3 The image lock (`weld_lock.py`)

The aim in 7 is COMPUTED: it points where the pose, the mount and the taped
weld say the weld is. At this lens each of those is visibly wrong: a weld
taped 2 cm off sits 2 cm off centre in a 17 cm frame, a 1 deg zero is 1.1 cm,
the 0.98 deg backlash flips sign with every reversal, the pose drifts. So
every frame is now MEASURED:

1. **Unwarp.** The pose and the gimbal read-back say how the camera sits over
   the floor, so each frame is warped (one floor-plane homography) to a
   top-down square of floor round the believed weld, in the odom frame's own
   axes. The view turns a full circle per lap; in this square it does not.
2. **Match.** Normalised cross-correlation of that square against the one
   taken at lock time, on a high-passed image so the lamp's falloff and the
   exposure do not matter. The offset of the best match is where the weld
   actually is, in metres. A seam is a line and matches itself all along its
   length, so a match must beat the best one elsewhere by a margin, not just
   score high.
3. **Aim, and re-centre.** The gimbal aims at the measured point. Because the
   measurement and the aim go through the SAME model, a zero error or the
   backlash cancels: the axis lands on the real weld anyway. The circle's
   centre follows the measured point (slowly, 2 s), which is what keeps the
   DISTANCE, and so the focus, right when the tape was wrong.
4. **Stop when lost.** Three rejected frames in a row, or no fix for 2 s, and
   the AMR stops where it is with the gimbal holding; it carries on when the
   weld comes back and aborts after 8 s, naming the tracker's reason.
5. **Shoot only when measured centred**: within 0.75 deg (120 px of a 1024 px
   half-height), on a fresh fix.

What it cannot do, and it matters for the first runs:

- **Know which thing is the weld.** It locks onto whatever floor is at the
  point it is given and keeps THAT centred. Without a click that is the taped
  position. **Click the weld on the live page** (8.6).
- **Fix the distance error of a wrong TILT zero.** It keeps the weld centred
  through any model error, but the distance comes from the same model: 1 deg
  of tilt zero puts the measured weld ~1.8 cm along the line of sight, and the
  sharp band is +/-3 cm. **The boresight is what removes it.** Measured below.
- Track a featureless plate (it refuses to lock and says "texture"), or see
  through a frame smeared by a gimbal burst (those are skipped).

Costs on this Jetson: ~12 ms a frame at 612 x 512 (the sensor shrunk 4x).

### 8.4 Measured in simulation (tests/test_weld_lock.py, 36 of 36)

A WORLD that is not what the run believes: weld 2.9 cm from the tape, pan
zero 1.2 deg and tilt zero 1.0 deg off, the measured 0.98 deg backlash, a
0.24 s late pose with 2 mm of jitter, randomised plant. Frames are rendered
through the TRUE camera from a synthetic weld on carpet and tracked through
the BELIEVED one; every shot is scored against the TRUE weld in the TRUE
picture. 50 cm circle, a 12 deg wedge assumed.

```
                                   without the lock     with it
   weld off centre, median shot       330-335 px        32-40 px
   weld off centre, worst shot        619-640 px        74-204 px
   shots inside the 6 cm sharp band   75-84%            100%
   stations                           36 of 36          36 of 36, 59-68 s

   boresighted (zeros right, tape still 2.9 cm out):
     mean distance off the focus      -0.1 to -0.7 cm, every shot in band
   zeros 1 deg out:                   -1.8 to -2.2 cm, 95-100% in band

   unwarp, exact model, 36 sides      0.33 px worst between where the lock
                                      puts the weld and where it is
   ... zeros 1.2 / 1.0 deg out        1.78 px worst (the error cancels)
   a 3 s blackout mid-lap             AMR held, carried on, 36 of 36
   lost for over 8 s                  ABORT naming the picture
   stop and shoot every 45 deg        8 of 8, worst 100 px off centre,
                                      13 px/s of image speed at the shot
```

The whole runner was also run end to end in real time with `--sim` (a
camera rendered at full size, the live page up): 36 of 36, 108 frames, the
lock never lost, under CPU load from a test suite running alongside.

### 8.5 Found on the way

1. **At 0.5 m the gimbal re-aimed 4.5 times a second**, closing the shutter
   for 0.32 s each time, and 61 "lost" stops in one lap. The wanted pan
   jumped 0.5 deg rms per tick: the reported yaw rate steps in whole board
   counts (3.07 deg/s) and is carried ~0.5 s ahead, and 2 mm of pose jitter
   is 0.23 deg at 0.5 m. **Fix: a 0.25 s low-pass on the wanted angle**
   (`GIMBAL_WANT_TAU_S`). Smoothing the speeds instead was tried and
   REJECTED by measurement, because the same prediction feeds the circle
   controller:

   ```
                          R 1.125 m                 R 0.5 m
                       p95  worst  re-aims    p95  worst  re-aims
      nothing          230   407     143      300   422     276
      wanted angle     231   367      47      222   377      56
      speeds           371   437     107      358   533     215
      (weld image speed at the shot, px/s; re-aims per lap; 4 seeds)
   ```

2. **"Lost" has to mean the tracker FAILED, not that no frame was tried.**
   Frames shot while the gimbal re-aims are skipped on purpose; an age test
   of 0.6 s stopped the AMR on a healthy lock. Now: three rejections in a
   row, or nothing for 2 s.
3. **A jump guard locked out the real weld.** While the AMR pivoted onto the
   circle the pose's own error moved the patch 4 cm, the 3 cm guard refused
   every frame after that at scores of 0.87-0.93, and the run aborted. A
   strong, unambiguous match may now re-anchor; the guard only stops a weak
   match walking off.
4. **The tight shot gate stalled the start.** A start a few cm inside a 0.5 m
   circle wants more tilt than the stop gives, so the aim cannot get under
   1.3 deg until the AMR moves. Locked is now enough to drive; 0.75 deg
   gates pictures only.
5. **A lock taken on a frame still swinging.** The quiet window counts from
   the last COMMAND, and the opening 70 deg slew outlasts it; under CPU load
   one `--sim` run took its reference mid-swing and every match after scored
   0.36. Now a frame is only tracked once the MEASURED angle has been steady
   0.15 s, and only locked on after 0.4 s.
6. **A click aborted the run.** The 8 s acquire timer counted from the start
   of the phase, so re-locking after a minute on the page aborted at once.
   The timer now restarts while the run waits for Start and on every new
   lock, and a fix from a REPLACED lock no longer counts as this lock's.
7. **The first second of the orbit** made every worst shot of three laps
   (the AMR still changing speed from the entry while the gimbal holds
   through a burst): no shots for 1.5 s after the orbit starts.
8. The deadband test (`test_weld_orbit.py` 9) now switches off the whole
   lock, smoothing included, to compare against; 53 of 53 still.

### 8.6 The live page, and the AMR waits for Start

`http://<jetson>:8092/` while a run is going (the URLs are printed; LAN
first). The picture at 612 x 512 with the frame centre, the 0.75 deg ring and
where the lock puts the weld; the lock's score and reason; the light. **Click
the weld** to lock onto it. In `--mode orbit` on hardware the AMR does not
move until **Start** on the page or Enter in the terminal (`--no-confirm`
skips it). ESTOP stays on the console. Same port as `lens_view.py`, which
cannot run at the same time anyway (one process can hold the camera).

### 8.7 Asked: can the Pi's AI camera help lock the weld?

Answered, not built. The fine centring is best done from the Blackfly's own
pictures, as it is now: it is the camera whose picture matters, and a second
camera a few cm away would need its own calibration before "centred" in one
meant "centred" in the other. **Where the AI camera helps is the WIDE view:
finding the weld when it is outside the Blackfly's 15 deg** (a tape error
over ~7 cm, a lock lost after a bump) and swinging the gimbal until the
Blackfly can take over. Add it if acquisition turns out to be the problem.

### 8.8 Verified, and what is not

Verified here: `tests/test_weld_lock.py` 36 of 36; `tests/test_weld_orbit.py`
53 of 53; `tests/test_gimbal_link.py` and `tests/test_gimbal_driver.py` all
passing with seven new light checks (both outputs lit, served once, the
deadman and shutdown switch it off, an older server is detected); the runner
end to end with `--sim` and the page driven with curl (status, picture, a
click re-locking, a bad request refused, Start). `run_all_tests.py`: 41
passed, 1 failed, 3 skipped; the failure is `test_camera_planner.py`'s fold
timing (441 ms against 200 ms), CLAUDE.md 28.8, untouched by this work.

**NOT verified:**

- nothing has run on the AMR; `blackfly.py` with fixed exposure has still
  never opened the real camera
- **which board output the lamp is on**, and that T:132 is what lights it
- the texture is SYNTHETIC: a real weld under the lamp, its glints and how
  well a real seam pins the match are unknown until `--mode track`
- the 10-12 deg wedge does not exist yet, so 50 cm cannot be run as mounted
- track vibration (still not in the sim), real backlash under the Blackfly's
  weight, intrinsics (spec sheet)

### 8.9 Next, in order

1. **Copy the three gimbal files to the Pi and restart its server:**
   `gimbal_server.py`, `gimbal_link.py`, `gimbal_driver.py` into
   `~/Megatron` on the Pi (it is not a clone of this branch, and the Jetson
   has no key for it, so Pranav does this).
2. **Light check, one line on the Pi** with the server stopped:
   `python3 -c "import gimbal_driver as G; g=G.SerialGimbal('/dev/ttyAMA0'); g.set_light(255); input('lit? '); g.set_light(0)"`.
   If only one output is wired, note which and pass `--light-channels`.
3. **Wedge the camera down 10-12 deg**, then
   `weld_orbit_run.py --mode plan --radius-m 0.5 --zone-side <plates>`
   until it stops refusing (with the real tilt zero after step 5).
4. **Focus at 0.651 m** with the lamp on, `lens_view.py`, iris f/8, a page
   0.651 m from the lens; hold the exposure; lock the ring.
5. **Boresight sideways**: `--mode boresight --weld-left 0.50 --write`, the
   marker 0.50 m to the AMR's left, square to its centre.
6. **`--mode track --weld-left 0.50 --radius-m 0.5`**, Pranav driving, click
   the weld on the page. The first real test of the lock, and the first
   vibration measurement.
7. **`--mode orbit --weld-left 0.50 --radius-m 0.5`**, hand on ESTOP.
8. Then stop-and-shoot: `--station-deg 45 --pause-s 0.6`.

### 8.10 Set everything before a test: `lens_view.py` now drives the gimbal and the light (2026-10-05)

Pranav: *"right now we will try it with 30 degrees ... I will keep the tank
50 cm from the weld ... I want to set the focus, exposure, and everything
before testing so give me a live view."* One page, http://<jetson>:8092/:

- **gimbal**: pan and tilt, held (re-sent every 0.25 s, because the Pi parks
  the camera after 2 s of silence), nudges of 1 deg, presets "weld left"
  (+80, 30) and "weld right" (-80, 30), the MEASURED angle, and Release
- **light**: on, off and a level, with whether the Pi confirmed it
- **exposure and gain by hand** (or auto, then hold), clamped to the camera's
  bounds and to 500 ms, with the smear it means at a shot: 0.4 px per ms
  driving, 0.03 px per ms stopped (weld_orbit's simulated bounds; track
  vibration not included)
- **focus where you click**: the 1:1 crop and the sharpness number move to
  the clicked point, because at 30 deg the weld is low in the frame
- the **settings to carry into the run**, `--exposure-us N --gain-db G`
  (nothing here is saved to the camera)

Found on the way: the Blackfly answers a write with "write_memory error
(busy)" now and then while it streams, and after one refusal Aravis's own
auto-exposure call reported "No available entry found in ExposureAuto". Every
camera write is now retried, falls back to the GenICam feature by name, and a
refusal is shown on the page instead of dropping the request.

Checked against the real camera and the real Pi (gimbal link up, 11-22 ms one
way): picture, exposure, gain, focus point and auto all work, bad values are
refused, no tracebacks. **The gimbal was NOT moved and the light NOT tried**:
the Pi still runs the old gimbal_server.py, which refuses the light, and the
page will say "NOT CONFIRMED" until the three files are copied over (8.9).

**30 deg AT 50 cm, what to expect.** With the camera's tilt zero at 0, the
AMR's CENTRE at 50 cm puts the weld about 2 deg BELOW the bottom of the
frame; its SIDE at 50 cm puts it about 4 deg (~640 px) below the middle. The
tilt zero of the Blackfly on its bracket has never been measured (the D455's
was +4.6 deg, pointing lower than the servo said), so the page is how to
find out: "weld left", then see where the weld lands. `weld_orbit_run.py`
still refuses 50 cm until the plan's tilt fits, because it cannot centre the
weld past the stop.

The SSH key for the Pi: `~/.ssh/id_ed25519_pi`, host alias `pi5`
(ras1@100.127.194.60 on Tailscale), made 2026-10-05. Not yet accepted by the
Pi: `ssh-copy-id -i ~/.ssh/id_ed25519_pi.pub pi5` once, with the Pi's
password.

**CORRECTION, same day: 50 cm is NOT required.** Pranav tested with the
camera as mounted (no wedge, nothing moved on the bracket): the AMR does not
have to be 50 cm away at the 30 deg stop. Any distance works as long as it is
the distance the LENS IS FOCUSED AT; the program derives the circle and the
tilt from it (`--radius-m`, or `--focus-m`). His first look at a real coupon
(five beads, "Too Cold") was sharp at a tilt short of the stop; the plate
filling ~90% of the frame width suggests the lens ~0.85-0.9 m away, the
AMR's centre ~0.75-0.8 m. With the camera as mounted (tilt zero 0 assumed):

```
   AMR centre   focus    tilt   sharp f/8   picture        plates up to
     0.75 m    0.858 m   28.3    +/-5.2 cm   23.0 x 19.3 cm    0.74 m
     0.80 m    0.902 m   26.8    +/-5.7 cm   24.2 x 20.3 cm    0.81 m
     0.90 m    0.992 m   24.2    +/-6.9 cm   26.6 x 22.3 cm    0.95 m
```

Farther than 50 cm buys a sharp band twice as deep, the whole coupon in one
picture and room for the plates; it costs resolution (0.1 mm a pixel, still
far finer than a bead). The closest the plan accepts as mounted is ~0.73 m,
where the commanded tilt reaches 28.5 (1.5 deg inside the stop). The 50 cm
work stays (`--tilt-zero`, the table in 8.1) for if a closer look is ever
wanted. Next: tape the AMR's centre-to-weld distance where the lens was
focused, and pass it as `--radius-m`.

### 8.11 "Record this aim": the operator's setup IS the pointing calibration (2026-10-05)

Pranav, the same afternoon, settling the test: the plate is **13 x 14.5 cm**
(`--zone-side 0.145`), the AMR follows a **50 cm circle** round the weld
(`--radius-m 0.5`, the AMR's CENTRE; its near side passes 40.5 cm from the
weld), and *"I will set the angle the gimbal is supposed to be at so make
sure to record that tilt angle."* He also found the weld visible at that
distance without the gimbal at its 30 deg stop, which the tape geometry says
needs 38.6 deg: so the Blackfly points lower than its servo reads (a large
positive tilt zero) or sits lower than the D455's 0.4064 m. Either way it is
now measured from his own aim rather than assumed.

`lens_view.py`, "Record this aim": AMR parked with the weld square to its
side at the taped distance, the gimbal aimed from the page, the weld clicked
(the orange box) and focused, then Record. It writes:

- `weld_aim.json`: the MEASURED pan and tilt (or the held target if the Pi
  sends no read-back), the distance as typed and what it was measured from,
  the weld's pixel, exposure, gain, sharpness, a picture
  (`/mnt/ssd/weld_captures/aim_<stamp>.jpg`), and the exact `weld_orbit_run`
  arguments to use
- `weld_camera_mount.json` (the old one kept as a dated `.bak`): the pan and
  tilt ZEROS solved by `weld_orbit_run.solve_zeros`, the boresight's own
  Newton, so the weld lands at the clicked pixel at those measured angles.
  At the recorded distance the orbit then commands exactly the recorded tilt,
  whatever the camera's real height and bracket angle; other distances
  inherit the tape's error. A marker boresight overwrites it.

Checked offline against cameras with KNOWN zeros (-2/+12, +3/+25, 0/0 deg; the
weld centred, and the weld clicked off centre at a mis-aim): solved to 0.000
deg, residual 0.0 px every time. It refuses, naming why, with no gimbal angle
(checked live: the Pi's server was not publishing), and warns when the
recorded tilt is within 1.5 deg of the stop, which the orbit refuses.

NOT yet done on the robot: nothing has been recorded, because the Pi's
gimbal_server.py was not running.

**Revised the same hour: a tilt past the stop is RECORDED, not refused.**
Pranav's first real aim had the weld centred at 32.5 deg measured, released
(the servo drooped past the 30 deg it can be commanded to). A first version
refused that; it was a real measurement of where the camera points, so the
zeros solved from it are right. The record now keeps it and states the
consequence: the closest circle the orbit can hold with this camera angle
(bisected on the commanded tilt reaching 28.5) and how far to pitch the
camera on its bracket to keep the asked distance. Offline with his numbers
(pan -88.8, tilt 32.5, 50 cm from the centre, weld on the right): zeros
+8.30 / +4.82 deg at 0.0 px residual; closest circle 0.611 m (focus 0.740 m),
or about 4 deg more pitch to keep 0.50 m. It also warns when the exposure
would smear the weld more than 1 px while driving (100 ms auto: 40 px).

### 8.12 The recorded aim is SET: it is the run's defaults (2026-10-05)

Pranav recorded at 12:36 and asked for it to be set. The record: the weld
**50 cm from the AMR's SIDE** (centre 0.595 m), on its **right**, the gimbal
held at pan -80 / tilt 30 (the stop), MEASURED -80.35 / 30.77 (the servo
sags ~0.8 deg past its command under the Blackfly), the weld at the frame
centre, lens to weld 0.727 m, solved zeros pan -0.48 / tilt +3.21 deg at
0.0 px residual. The camera DOES point ~3.2 deg lower than its servo says.

Now:

- `weld_orbit_run.py` reads `weld_aim.json` (`--aim`, `--no-aim` to ignore)
  and takes from it whatever the command line did not give: the circle
  (`--radius-m 0.595`), the weld's side (`--weld-right 0.595`: park the AMR
  as recorded), the direction (right means clockwise), the plate size
  (0.145 m), and exposure and gain only if they were set by hand (this
  record's were auto, 100 ms, so the run keeps 2 ms / 12 dB and says so).
  `weld_orbit_run.py --mode track` with nothing else is the recorded setup.
- **The tilt at the stop is allowed, at the recorded circle only.** The
  orbit normally keeps 1.5 deg inside the 30 deg stop and would have pushed
  this out to 0.651 m. The record shows the camera on the weld AT the stop,
  so at the recorded radius (within 1 cm) the limit becomes the recorded
  measured tilt + 0.3 deg (`OrbitGeometry(..., tilt_limit_deg=)`); any other
  radius is still refused. The price, printed with the plan: if the AMR
  drifts INSIDE the circle the weld drops low in the picture and the stop
  cannot follow, and shots wait until it is centred again.
- The lock never SENDS past the stop (`GimbalLock.update` clamps the wanted
  tilt to 30): the board clamps it anyway, and an unreachable target is
  retried and counted as a fault by the driver.
- The live page: "Recorded aim" puts the gimbal back at the recorded angle;
  the record row takes the plate size; the run line is now just
  `--mode track` plus a hand-set exposure.
- `weld_aim.json`'s derived fields (run_args, warning, zone_side_m) were
  rewritten to match; every measured value is as recorded, and the file
  says so in `edited`.

Checked: `--mode plan` with no arguments gives the recorded circle, CW,
focus 0.727 m, tilt 30.8 accepted; `--radius-m 0.55` is still refused;
`--no-aim` behaves as before.

### 8.13 Driving with the LiDAR OFF: `weld_base.py` (2026-10-05)

Pranav: *"i want a start option where the tank can start without the lidar
being powered."* The control node cannot: its pose is FAST-LIO's,
`run_tank.sh` refuses to start it until /Odometry carries a message, and its
safety layer zeroes the wheels on `watchdog_odom` without one. Changing that
is main's node, so instead a stand-in on the weld branch:

    /mnt/ssd/tank_venv/bin/python weld_base.py          # motors ARMED
    /mnt/ssd/tank_venv/bin/python weld_base.py --dry-run

- serves `/api/state` and `/api/cmd` (set_mode MANUAL/IDLE, drive, estop,
  clear_estop) on the console's port 8080, so `weld_orbit_run.py` runs
  against it unchanged, and a page at / with a big STOP
- drives the board through `motor_bridge.MotorBridge` and
  `tank_runtime_v2.cmd_to_wheels`, the node's own path
- the POSE is the node's encoder v/w (`S.WHEEL_RADIUS_M`, `S.YAW_GAIN`,
  `control_node_v3._vel_from_wheels`) integrated from cumulative counts each
  tick, starting at (0, 0, 0) where the AMR stands
- the node's MANUAL rules: a drive command older than 0.30 s and the wheels
  go to zero; caps 0.15 m/s and 0.8 rad/s; ESTOP latched until cleared; on
  exit the control loop is joined BEFORE the repeat-and-confirm stop
- `weld_orbit_run` reads `odometry: wheels` from the state and adapts: pose
  age 0.02 s instead of FAST-LIO's 0.29, and the image lock may move the
  weld up to 0.25 m instead of 0.10 (a few percent of yaw gain over a lap is
  10-20 cm of apparent weld motion at a 0.6 m circle)

**NOTHING STOPS IT FOR AN OBSTACLE.** No LiDAR, no safety layer: the STOP
button, Ctrl-C, the deadman and the caps are all there is.

Checked: `tests/test_weld_base.py` 20 of 20 against a simulated board on a
simulated clock (a clockwise 0.595 m lap closes to 0.1 cm and -359.9 deg; a
pivot reads back as the node's 0.986x echo of the command; deadman, caps,
ESTOP, HTTP). Found on the way: the first fake board rounded each tick's
counts and lost a quarter of a slow lap's turn; a real encoder accumulates
the fraction, and the fake now does. NOT checked on the real board: it was
unpowered (I2C "Remote I/O error"), and `weld_base` refused to start,
naming that. Real drift over a lap is unmeasured.

### 8.14 THE FIRST REAL LAP, 2026-10-05 13:06: aborted 18 deg in, and why

Real control node (`run_tank.sh --drive`, LiDAR and FAST-LIO), the recorded
aim (0.595 m, weld right, clockwise, gimbal at its stop), 5 ms / 44 dB (no
lamp: the Pi still refuses the key, so its gimbal server is the old one).
Run folder `/mnt/ssd/weld_captures/orbit_2026-10-05_13-06-13`.

- The AMR entered the circle and orbited; 2 stations, 6 frames, every one
  sharp and 0.740-0.750 m from the lens (band 0.692-0.766). Grainy: 44 dB.
- **The lock was on CARPET beside the plate**, not the weld: nobody clicked,
  so it held the TAPED spot (0.595 m square to the right), which was at the
  plate's left edge. Every frame has the plate in the right half.
- **The match faded in 18 deg of travel**, 0.89, 0.77, 0.52, 0.43, 0.36; the
  AMR held still as designed, found nothing for 8 s and aborted. The
  synthetic weld was a flat texture; this patch was not flat (the plate
  stands ~1 cm proud of the carpet, the carpet has pile), so the unwarp to
  z = 0 misfit it more with every degree, and the reference, refreshed only
  every 12 deg on a fix over 0.55, was never refreshed.

Changed:

- `weld_lock`: refresh every 5 deg on a fix over 0.45. An automatic
  RE-ANCHOR after 5 rejected frames was also tried and REMOVED: in the sim it
  fired during the pivot onto the circle, when the pose is worst, re-took the
  reference on the wrong patch and took one lap from 39 px median / 100% in
  band to 200 px / 67%. A lost lock holds the AMR; the operator re-locks by
  clicking. (Table beside `REANCHOR_MISSES`.)
- the weld is 1 cm up (the plate): the recorded aim's zeros were re-solved
  for it (tilt zero +3.21 -> +2.55 deg, lens to weld 0.727 -> 0.722 m) and
  `weld_aim.json` carries `weld_z_m`, which the run and the lock's unwarp
  plane use; the record row takes the height for future recordings.
- the Pi: the Jetson's key is accepted (`ssh pi5`). Its gimbal server runs
  from `~/megatron_bench` (not `~/Megatron`); the three gimbal files there
  matched the branch's last commit byte for byte, were backed up as
  `.bak-2026-10-05`, replaced, and the server restarted. The light command is
  now CONFIRMED by the Pi, BUT THE LAMP DID NOT LIGHT: the camera's
  brightness stayed 7.7-7.8 with T:132 at 255 on both IO4 and IO5, so the
  lamp is not on those outputs. How it is switched is asked of Pranav.
- `weld_orbit_run`: on hardware, **Start is refused until the operator has
  locked** (clicked the weld, or "Lock at centre"), with the reason on the
  page and in the terminal.
- still to do: `--weld-z` set to the plate's thickness, so the unwarp plane
  is the plate's top surface, not the floor.

### 8.15 THE SECOND REAL LAP, 14:38: the pose, not the picture, threw the lock

`orbit_2026-10-05_14-38-23`, 8 ms / 40 dB, clicked lock. Stopped 2 s after
Start: the match fell 0.92 -> 0.12 as the AMR began turning onto the circle,
then ABORT "the gimbal stopped reporting its angle". Read out of the logs:

- **The believed heading jumped 8 deg and back in 0.2 s.** The node's turn
  rate is the ENCODERS', and as the AMR started it read -0.52 rad/s on a
  -0.25 command, then +0.07, inside half a second (drive_v3_2026-10-05_14-38-14).
  The orbit carries the ~0.29 s old pose forward at that rate, so the aim
  jumped 10 deg and the lock's unwarp rotated 8 deg off the reference.
- **One blank gimbal frame aborted the run.** The Pi's server publishes a
  null angle when one serial read fails (~2.5% of frames); the runner passed
  it on and the mission read it as silence.

Fixed, all three measured:

- the image lock's unwarp places each frame between the two FAST-LIO poses
  that bracket it (`StatePoller.pose_bracketed`), never extrapolating, the
  colour cloud's rule (CLAUDE.md 27.3); a frame not bracketed in 1.5 s is
  dropped. ~0.3 s later fixes; the weld does not move.
- the orbit's prediction clamps the measured (v, w) to a band round a lagged
  model of its own command (`CommandModel`, +/-30% or 0.08 rad/s). Replayed
  on this lap's real data: worst carried heading 8.2 -> 4.7 deg (most of it
  the real commanded turn), the wrong-way swing removed, 13 ticks clipped.
  Two other versions were rejected in the sim: the command alone (51 of 53)
  and the command times a learned yaw gain (50 of 53). Clamped: 53 of 53.
- `GimbalIO.read` keeps the last angle through a blank; only an angle older
  than `stale_s` (1 s) aborts.

**THE MARKER LOCK** (Pranav: "I can include something around it to keep it
on track"): `weld_lock.MarkerTracker`, a printed ArUco DICT_4X4_50 tag taped
on the plate within ~5 cm of the weld. At the click the weld's offset from
the marker is kept; every frame after, marker + offset is the weld. The
runner's `--lock auto` (default) uses it whenever a marker is in the picture
at the click, else the floor patch. `--print-markers PNG` writes an A4 sheet
of ids 0-5 at 3 cm, 300 dpi (`/mnt/ssd/weld_captures/aruco_markers_A4.png`,
all six detected straight off the page). Sim: found from all 36 sides in
grainy frames with the zeros 1 deg out, the weld placed within 10-15 px; a
whole 50 cm lap 36 of 36, 100% in band, median 31 px.

Suites on the final code: `test_weld_orbit` 53 of 53, `test_weld_lock` 40
of 40. NOT yet on the AMR: the fixes or the marker.

### 8.16 "IT KEEPS LOSING CONNECTION": the LiDAR's network link dropped

Three orbits after 15:00 (15:08, 15:10 and one before) stopped with "no
progress round the circle for 5 s (blocked? safety watchdog_odom)" while
everything was switched on. Measured, not guessed:

- the kernel log: `r8168: enP8p1s0: link down` at **14:45:38**, after
  `link up` at 14:12:53 when the LiDAR was powered. It never came back:
  `/sys/class/net/enP8p1s0/carrier` still read 0 at 15:17.
- the drive log `drive_v3_2026-10-05_14-38-14`: safety `ok` until 441.2 s
  (14:45:35), then `watchdog_odom` on every step after.
- `ros2 topic hz` on `/unilidar/cloud`, `/unilidar/imu` and `/Odometry`:
  nothing in 6 s on any of them. The LiDAR driver, FAST-LIO and the node were
  all still RUNNING, which is why it looked like nothing was wrong. The
  FAST-LIO log stopped growing at 14:45 too.

So the pose froze, the node zeroed the wheels, and the orbit read it as "no
progress". A dead link means no electrical carrier at all: the cable is out
or loose at one end, or the LiDAR lost power. Software cannot cause it.

CLAUDE.md 21.7 item 3 and 28.5 record FAST-LIO "dying" ten minutes into long
drives. Those may have been this same link drop rather than FAST-LIO; the
kernel log from those days is gone, so that is a hypothesis, not a finding.
Next time, `journalctl -k | grep enP8p1s0` answers it in one line.

Changed: `weld_orbit.SAFETY_WHY` / `safety_why()` turn the node's safety
state into a plain reason. The stall abort now says "the AMR's position has
stopped updating... check the LiDAR's network cable" instead of "blocked?";
Start (page and Enter) is REFUSED with that reason while the node is in
watchdog_odom, watchdog_scan, diverged or estop; and the runner prints it
once when the state appears. `SimAMR.halt` reproduces it in the sim (wheels
zeroed, pose frozen). `test_weld_orbit` **55 of 55**.

After the link is back, restart run_tank.sh: FAST-LIO started into silence
does not recover (CLAUDE.md 11.5), and 30 minutes of missing IMU is that.

### 8.17 THE FIRST LOCKED LAP, 2026-10-06 11:52 (LiDAR off, `weld_base.py`)

The LiDAR link was still down, so the run drove on wheel odometry
(`weld_base.py`, NOTHING stops for obstacles). Three things in order.

**1. It aborted 8 s after launch, before anyone clicked.** The automatic
lock found nothing at the taped spot ("texture 1.25 grey levels rms, need
1.5"), so nothing reset the acquire clock while it waited for Start. FIXED:
the acquire clock runs only after Start (`obs.go`); `test_weld_orbit` 14
pins both halves (waits 60 s unlocked and unstarted; aborts 8 s after Start
with no lock).

**2. The picture was BLACK** (grey mean 5 of 255) at the same 8 ms / 40 dB
that gave a grainy but usable picture on 10-05, both confirmed applied in
`meta.json`. Physical: lens cap, iris or room light. Pranav fixed it.

**3. The lap** (`orbit_2026-10-06_11-52-50`): clicked, locked at 0.95,
Started, drove about 150 deg of the circle with the lock holding (scores
0.6-0.9; lost and recovered three times, 0.9 to 7.9 s each), then hit
Pranav's bag (nothing stops for obstacles with the LiDAR off). The impact
shows as the slant dropping 4-5 cm at -148 deg, the lock went weak, and the
hold aborted 8 s later. **0 pictures**, because:

- the AMR ran 2.8 cm (median) wide of its circle and the lens sat
  0.766 m from the weld against a sharp band of 0.687-0.760, and
- the aim was 1.07 deg median against the 0.75 deg shot gate.

**The weld estimate wandered 17 cm in odom** (median shift 16.8 cm). Fitted
over the 779 locked steps: "a constant error in the AMR's own frame" leaves
1.6 cm rms (the error: 6.7 cm FORWARD, 1.6 cm right); "drift growing with
distance driven" leaves 3.1 cm. So it is not mainly wheel drift. Forward is
across the camera's line of sight, i.e. a PAN error of about 6 deg. The
leading suspect: `weld_camera_mount.json`'s pan zero was solved from ONE
taught pose assuming the weld was exactly abeam of the AMR's centre; a
weld 6-7 cm ahead of or behind abeam during the recording puts exactly this
into pan zero. NOT established: a ~1.0 s frame-to-pose timing lag fits
nearly as well (2.1 cm rms), because on a circle the direction of travel
and "across the line of sight" are the same axis. Fixes taken while
STOPPED separate the two; the next run gives them.

**STOP-AND-SHOOT, on request** (Pranav: "it drives super slow ... stop
capture images and then drive and stop again"). `--stop-every DEG` sets
`--station-deg DEG` and `--pause-s 0.6`; between stops the AMR drives at
`TRANSIT_SPEED_MS` 0.12 m/s (1.9x the moving-shot speed, under
`weld_base`'s 0.15 cap, coasting ~3 cm = 3 deg after a stop) instead of
the 0.064 crawl that only matters for shooting in motion. At each stop the
shot waits for a lock fix from a frame taken at least `PAUSE_SETTLE_S` after
the stop (`rest_fix`), and the capture record now carries `fix_t` and
`stopped_t` so a run can be checked for it. Stops are skipped in the first
`ORBIT_SETTLE_S` after the orbit starts (taken at the end of the lap), as on
the move: the sim caught stations 0 and 1 shot 1 cm inside the band.
Estimated lap at 30 deg: ~48 s (31 s driving + 12 stops) against 59 s.

Sim: `test_weld_lock` 43/43 (new: 12 of 12 at 30 deg, worst 82 px, 0.12
m/s between stops, all 36 shots on an at-rest fix), `test_weld_orbit`
57/57. NOT on the AMR yet.

Note PAUSE shots do not test the focus band (they never did): a wide circle
still produces pictures, each logged with its `slant_m`, rather than none.

### 8.18 THE FIRST STOP-AND-SHOOT LAP, 2026-10-06 12:21: the floor lock cannot bridge 30 deg

`orbit_2026-10-06_12-21-25`, `--stop-every 30`, LiDAR off. 0 pictures,
aborted at the third stop. Two separate failures:

- **Stops 1 and 2: the aim settled 1.53 deg off and stayed there**, gimbal
  quiet, lock score 0.9, until each stop timed out (5 s). The 0.75 deg shot
  gate was never met. Which axis fell short is not in that log (the track
  recorded the WANTED angles only); it now records the read-back
  (`gim_meas`) and the sent command (`gim_sent`). An at-rest TRIM (learn
  the settled miss, add it to later commands) was written, tried in the sim
  with a servo that stops 1.5 deg short, and REVERTED: it pinned at its
  3 deg clamp on the tilt stop and took 0 of 12, and it worsened the moving
  laps (median 60 -> 71-82 px). Instead, stops shoot inside
  `pause_aim_tol_deg` 1.75: the frame at 0.722 m is 19.3 x 16.1 cm, the
  plate 13 x 14.5 cm, so 2.4 cm of slack each side across the width, and
  1.75 deg is 2.2 cm. The whole plate stays in the picture. Moving shots
  keep 0.75.
- **Stop 3: the floor lock lost the weld** (match 0.20) after the 30 deg
  drive at 0.12 m/s. The floor lock follows the patch's APPEARANCE and needs
  fixes every few degrees to refresh it; at transit speed it got almost none
  (fixes 2141 -> 2143 across the drive). This is the case the marker lock
  exists for: a printed ArUco tag is found from scratch in every frame, from
  any side, so a 30 deg jump costs it nothing. Pranav's plan from the start
  of the day: "if that does not work i will move onto the aruko markers".

Asked: does adding the LiDAR help? It stops the AMR for obstacles (the bag
hit at 11:52) and gives FAST-LIO's pose instead of wheel counts, but it
changes neither failure above. The LiDAR's network link is still down
(carrier 0 since 2026-10-05 14:45:38).

Suites after the revert and the stop gate: `test_weld_orbit` 57/57,
`test_weld_lock` 43/43.

### 8.19 THE FIRST PICTURES FROM A LAP, 2026-10-06 12:46

`orbit_2026-10-06_12-46-42`, `--stop-every 30`, the 1.75 deg stop gate,
FLOOR lock (no marker was in view at the click: `meta.json` "by": "floor
patch"), LiDAR off. **4 stations, 12 frames**, the first a lap has ever
captured: az 0, 30, 60, 90. Developed best-of-burst sharpness 2121-2289,
grey mean ~54 at 8 ms / 40 dB with no lamp: sharp and usable, the plate and
its beads well inside the frame from every side. The weld drifted from the
frame centre across the four (developed weld pixel 1240,989 -> 1397,1132,
about 200 px = 16 mm), well inside the frame.
`developed/contact_sheet.jpg` has all four.

Then the 5th stop (az ~+33 deg on the circle): the floor match fell to
0.47-0.49 after the 30 deg drive and the 7 cm step it implied was refused
("jump of 7.0 cm on a weak match"); held 8 s and aborted. The same failure as
8.18 stop 3: the appearance lock cannot bridge a 30 deg jump reliably. It
held for four of them this time, which says the plate's texture carries it
some of the way. The marker lock is the next run.

### 8.20 `run_weld.sh`: the whole capture with one command, and a Ctrl-C deadlock

Pranav asked for one command. `./run_weld.sh` starts the AMR base on :8080
(the full `run_tank.sh --drive` stack when the LiDAR's link is up, so the
AMR stops for obstacles; `weld_base.py` when it is down, and says loudly that
nothing stops it), checks the Pi's gimbal server over `ssh pi5` and starts
it if needed, then runs `weld_orbit_run.py --mode orbit --stop-every 30
--exposure-us 8000 --gain-db 40` in the foreground; any extra arguments are
passed through and override those. After each lap it asks whether to run
another, so the base (a minute to start with the LiDAR) stays up. A base
already answering on :8080 is reused and left running. `--wheels` forces the
LiDAR-off base.

**The base is stopped with SIGINT, never SIGTERM.** `control_node_v3`
writes its confirmed motor stop only on KeyboardInterrupt; a SIGTERM ends it
without one and the board holds its last speed forever (CLAUDE.md 16.12). A
script's background jobs normally IGNORE SIGINT, so the script runs with job
control on (`set -m`): each job gets its own process group and the signal
arrives like a terminal Ctrl-C.

**A BUG IT FOUND: `weld_base.py` deadlocked on Ctrl-C.** Its handler called
`srv.shutdown()`, which waits for `serve_forever()` to return, from the main
thread, which is the one inside `serve_forever()`. It waited on itself
forever: the process never exited and the final confirmed stop was never
written (the control thread's deadman kept the wheels at zero; encoders read
unchanged before the hung process was killed). Fixed by asking for the
shutdown from a thread of its own. Measured on the AMR: exits 2 s after
SIGINT and prints "stopped." (the confirmed stop). `tests/test_weld_base.py`
tests `Base.shutdown` directly and never the signal path, which is why it
passed; the path needs the real board, so it is verified on hardware only.

**Verified** on the AMR, LiDAR link down: the script started the base
(ready in 3 s), found the gimbal server running, ran the orbit program;
SIGINT ended the lap, the prompt took "q", the base exited with its
confirmed stop, ports 8080 and 8092 free afterwards. **NOT verified:** the
LiDAR branch (`run_tank.sh --drive` under the script), because the link is
still down.

Also: the marker sheet PNG carried no DPI, so a viewer printed the 3.0 cm
squares at 4.5 cm (as if 200 dpi). The lock never uses the marker's size, so
it does not matter for the lock; the sheet now stores 300 dpi (PIL) and a
PDF at exact A4 sits beside it in `/mnt/ssd/weld_captures/for_laptop/`.

Same day, on request ("the start script that starts the whole thing and the
whole frontend"): `run_weld.sh` step 0/3 now starts `twin_server.py` from
/mnt/ssd/Megatron on :8090 (the doors page and the warehouse, weld and room
twins) before the AMR, reusing one that already answers, and the cleanup
stops it with SIGINT AFTER the base (motors first). It prints every page:
doors :8090, AMR map / STOP :8080, weld live view :8092. Verified on the AMR,
LiDAR link down: `/`, `/twin/`, `/weld/`, `/room/`, `/api/links` all 200,
the doors page saw the base as up (MANUAL, safety ok), and after the stop
weld_base printed "stopped." (its confirmed stop) and ports 8080, 8090 and
8092 were all free. With the LiDAR, run_tank.sh finds this twin server and
reuses it. With the LiDAR off, :8080 is `weld_base.py`'s STOP page, not the
AMR map: the map needs the control node, which needs FAST-LIO.

### 8.21 ONE MARKER CANNOT CARRY A LONG WELD, and the transit fix (2026-10-06)

Pranav taped a 4.5 cm marker (id 4) on a corner of the coupon: "the weld is
long so i cant put the marker anywhere that is easy for it to lock onto".
The live lock found it at score 1.0, but his clicks landed 8.4, 10.5 and
13.5 cm from it. The gimbal keeps the WELD centred, so going round it the
marker swings round the picture's middle at that distance, and the picture
is only 0.722 m x tan(7.64 deg) = 9.7 cm either side of the weld across (less
the 2.2 cm a stop may sit off centre). The marker would be out of the
picture for most of the lap.

Built anyway, and kept: `weld_lock.MarkerTracker` now registers EVERY marker
in view at the click, uses the agreeing ones each frame (median, outliers
past `MARKER_AGREE_M` 2 cm dropped), registers a new marker against the ones
seen beside it in the same frame, and warns at the click
(`_coverage_warning`) when, from some stretch of the circle, no registered
marker would be whole in the picture. The mission can DRIVE ON through a
stretch with no fix (`vision_coast_deg`, 60 deg by default with
`--lock marker`, else 0) and shoot a stop on the last weld position, flagged
`coasted` in its record. `run_weld.sh --lock marker` gets that.

MEASURED, and it is the reason the marker lock is not the answer for this
coupon: four 4.5 cm markers at a 14 cm plate's corners sit 9.2 cm from the
weld, and at most ONE is whole in the picture at a time, so the click
registers one and the others are never seen beside it. Tried as a full sim
lap: aborted, 0 stations. The click now says "TOO FEW MARKERS IN VIEW"
for that layout. Where markers do work: three 3 cm ones 5.5 cm round a weld
(sim: 12 of 12 at 30 deg, all three registered on the way round, worst
87 px). That needs bare plate close to the weld, which this coupon lacks.

**THE FLOOR LOCK'S TRANSIT, FIXED.** 8.18's failure was the floor lock
getting 2 fixes across a 30 deg drive. The vision worker only uses a frame
once the gimbal has had no new command for `GIMBAL_QUIET_S`, and between
stops the gimbal kept making 0.5 deg re-aims as the heading wobbled. Now
the gimbal HOLDS between stops (re-aims only past `GIMBAL_HARD_DEG` 2.5
deg, as during a burst; nothing is shot in transit) and the full deadband
returns at each stop. Same two sim laps, before and after: fixes 276/264 ->
323/320, skipped frames 143/177 -> 97/127, gimbal commands 73/90 -> 57/69,
worst shot 90/118 -> 85/95 px. Real heading wobble is larger than the sim's,
so the real gain should be larger. NOT yet on the AMR.

Suites: `test_weld_lock` 48/48 (section 9 new: the warning on a lone far
marker and on four corner markers, three close markers registered round a
full lap), `test_weld_orbit` 57/57.

The system disk sat at 0 bytes free mid-session (Claude Code's own tool
output lives under /tmp on it). 5.6 MB of crash reports were deleted; the
growth is /var/log/syslog (55 MB, kernel and apport spam) and needs sudo:
`sudo apt clean && sudo logrotate -f /etc/logrotate.conf`.

### 8.22 THE FIRST FULL LAP: the marker frame, 2026-10-06 16:32

Pranav had a sheet already (a "CloudClean photo check sheet": 16 ArUco
DICT_4X4_50 markers, about 2 cm, round a blank middle, the same shape as
`weld_lock.marker_frame_layout()`). The coupon on it, the sheet on the floor,
`./run_weld.sh --marker-frame` (lock on markers, markers at z 0 under a 1 cm
weld, coast 60 deg), LiDAR off. The click registered 3-5 markers; the rest
joined on the way round. **11 of 12 stations, 33 frames, none coasted**,
lens 0.714-0.784 m. Pranav: "it successfully made a full circle even without
lidar and the circle also looked pretty accurate". `orbit_2026-10-06_16-32-43`.

It aborted at the 12th (station 0, taken last) on the SHIFT bound: "the
camera puts the weld more than 25 cm from where it was given". The weld
estimate sat 14.6 cm from the taped spot from the start (Pranav moved the
AMR by hand to centre the plate) and wheel drift added ~6-10 cm over the
lap. The bound exists to catch a lock on the wrong thing BEFORE anyone
confirms it. Fixed: pressing Start (which requires the operator's click)
rebases the bound onto the weld as clicked (`WeldEstimate.ref`; `xy0` and
`shift_m()` still report from the taped spot). After Start it bounds drift
during the lap.

Also in this round, all from the day's laps:

- **`--lost-wait`**: with an operator at the page a lost lock now holds 60 s
  for a click on the weld (which re-locks) instead of aborting at 8 s.
- **Loss snapshots**: the first frame a working lock fails on, and the
  floor lock's reference, go to the run folder (`lost_N_*`), at most 3.
- **`--marker-frame`**, `--marker-z`, `--print-marker-frame PNG` (A4 PNG
  carrying its 300 dpi plus a PDF, a 5 cm bar to check the print scale).
- **The click warning** knows a frame: 3+ markers at once is a frame, the
  rest are added on the way (`MARKER_FRAME_MIN`).
- **Defaults now 45 deg stops at 0.15 m/s between them** (Pranav: "drive a
  little faster and space out the images it captures more since weld wont
  need too many angles"): 8 views, sim laps 25-29 s on the suite's 0.5 m
  circle (about 30-35 s expected at 0.595 m), all 16 markers registered,
  worst 80 px. 0.15 is `weld_base.py`'s cap. `--stop-every 30` gives 12.

Suites: `test_weld_orbit` 57/57, `test_weld_lock` 50/50 (the frame lap
now at the 45 deg / 0.15 m/s defaults). The rebase and the new defaults are
NOT yet on the AMR.

The floor lock, for the record, failed the same way on three laps: a
sudden collapse (0.15-0.2 match) at a stop 115-135 deg round, not drift,
with 19 reference refreshes on the way. Not diagnosed; the snapshots above
will say why next time it is used.

### 8.23 THE FIRST COMPLETE LAP, 2026-10-06 16:50

`orbit_2026-10-06_16-50-44`, `./run_weld.sh --marker-frame` at the new
defaults (stop every 45 deg, 0.15 m/s between stops), LiDAR off, wheel
odometry. **DONE: 8 of 8 stations, 24 frames, nothing missed, 34 s from
entering the circle to done** (predicted 30-35). One 2.3 s stretch with no
marker in view at stop 2, driven through on the last weld position; 3 of the
24 frames are flagged `coasted` (that stop's burst). Lens 0.727-0.751 m,
inside the 0.687-0.760 sharp band; best-of-burst sharpness 1813-2429, the
plate and beads sharp from every side. `developed/contact_sheet.jpg`.

What it shows to do next: the camera centres on the CLICKED point, and this
click sat near one end of the bead group, so at 180 and 225 deg the far ends
of the beads leave the right of the frame. Click the MIDDLE of the bead
group: about 10-12 cm of beads in a 19 cm wide picture then fits from every
side.

Then, from the same lap, two operator reports:

- **"It was almost there and stopped... it didnt make a full circle."** By
  design then: the lap ended the moment every station was taken, and at 45
  deg the last is 315 deg round (the 0 deg one is shot at the start).
  `MissionConfig.close_lap` (default on) now drives on, shooting nothing,
  until the orbit is back at its start: sim lap 0.947 -> 1.004 turns, and the
  frame test now asserts >= 0.99 (fails with the old behaviour).
- **"No connection to the Jetson"** on the page: the lap had finished and,
  started in the background with no terminal to answer "another lap?",
  run_weld.sh stopped everything, page server included. Without a terminal it
  now brings the next lap up on the page straight away (waiting for Start),
  so the page stays live. Brief "no connection" flickers DURING a lap are the
  page missing a status poll while the Jetson writes 5 MB frames; the lap is
  unaffected.

Suites: `test_weld_orbit` 57/57, `test_weld_lock` 50/50.
