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

### 8.24 THE WELD DEFECT MODEL ON THE AMR'S PICTURES (2026-10-07)

Pranav: *"its the model that's trained on the welds so i want to see how
the model interprets the images from the AMR."* The model is
`weld_defects_yoloe/` (YOLOE-11s with spatter, porosity and slag class
vectors from the WeldInsight booth), which lives on MAIN by his request.

**Installed into `/mnt/ssd/tank_venv_gpu`** (the sim venv, not the AMR's),
run through `/mnt/ssd/Megatron/gpu_python.sh`. The CUDA torch was kept with
a constraints file (torch 2.11.0, numpy 2.2.6, pillow 12.3.0, torchvision
0.26.0, opencv-python <5): torchvision 0.26.0 from the jp6/cu126 index
`--no-deps`, then `ultralytics==8.4.138`. Every install `--dry-run` first,
`--no-cache-dir`, `TMPDIR=/mnt/ssd/pip_tmp` (the system disk has ~395 MB).

**Run it on the CPU** (`--device cpu`) while the robot stack is up. On the
GPU it died in the mask step (`NVML_SUCCESS == r INTERNAL ASSERT FAILED`:
an allocation failing on a Jetson, which has no NVML), and the GPU shares
the 8 GB with the control node. On the CPU memory never went under 2.2 GB
free. Self-test against its README: booth photos 50/7/6 and 9/4/2 exact,
101/1/5 (README 101/1/6), phone 163/2/14 (161/3/14): fp32 here against the
booth's fp16, borderline boxes flipping.

**Results**, best frame of each stop, raw frames developed with grey world
(`for_model/`, `defects/`, `defects_tiles/` in each run folder):

```
   lap 2026-10-06 16:50   spatter (shrunk to 1600)   spatter (--mode tiles)
     0 deg                          24                       42
    45                              28                       45
    90                              29                       39
   135                              22                       27
   180                               6                        8
   225                              10                        9
   270                               5                        6
   315                               3                        6
   lap 2026-10-07 16:30: 0 / 45 / 90 deg   16 / 16 / 7     22 / 23 / 17
```

- **It reads the AMR's pictures sensibly.** The spatter boxes sit on real
  spatter balls on the plate; nothing on the carpet. False ones: a few
  specks on the white marker paper, the "Too Cold" handwriting called slag
  once, and a shiny bead end called spatter, all of which its README warns
  about. Porosity and slag: almost nothing, 0 or 1 a frame.
- **It misses most small spatter.** Many visible specks are unboxed. The
  booth was 22 px/mm, close up and lit; the AMR is ~12.7 px/mm at 0.72 m
  with no lamp (8 ms, 40 dB).
- **`--mode tiles` (full resolution) finds 1.3-2.4x more** on the side
  views, with no new false boxes seen on the carpet. ~25 s a picture on
  the CPU against 5-7 s.
- **The view matters more than anything:** 22-29 spatter from 0-135 deg,
  3-10 from 180-315 deg, where the beads are seen end-on and the frame is
  darker and grainier.
- What would help most: the LAMP (it still does not light from software)
  and the autofocus lens closer in. Both raise px/mm and cut the gain noise.

Today's two laps (16:30, 16:33) both ABORTED on the shift bound: "the camera
puts the weld more than 10 cm from where it was given". The LiDAR link was
up, so the bound was FAST-LIO's 0.10 m, not wheel odometry's 0.25. Not yet
diagnosed.

### 8.25 LAPS TO THE DGX, BIT FOR BIT: `weld_send.py` (2026-10-07)

Pranav: *"all that the Jetson has to do is send the images but there should
be no drop in quality because that's what the model will need."*

The lap folder goes exactly as captured: `images/*.pgm` are the camera's raw
BayerRG8 frames, nothing converted, compressed or resized on the Jetson,
with `frames.jsonl` and `meta.json`, and `weld_develop.py` beside them in
`_tools/` so the DGX makes the colour pictures itself. `rsync -a --partial`
carries it; then **`sha256sum -c MANIFEST.sha256` runs ON THE DGX** against
the copies it received, and only a full match writes `SENT.json` into the
lap. A failed check re-sends by CONTENT (`--checksum`) and checks again, so
a copy damaged with its size and time intact is still repaired. A lap
without `finished` in its meta.json is never sent. 115 MB a full lap.

`run_weld.sh` sends each lap as it ends, before asking for another (the AMR
is stopped, so the upload cannot slow the gimbal's link), once a
destination is saved: `weld_send.py --to USER@HOST:/path --new` the first
time, which also sends every earlier lap. `--new` later catches up anything
missed while the DGX was away.

Tested here to a local folder standing in for the DGX
(`tests/test_weld_send.py` 12/12): byte-for-byte copies, one flipped bit
caught on the far side, silent damage repaired, a running lap refused,
`--new` skipping what was sent. **NOT tested over SSH: the DGX
(`spark-381b` on Tailscale) was offline, and it has never accepted this
Jetson's key (HANDOFF section 2).**

### 8.26 THE DEFECT MODEL ON THE LIVE CAMERA: built, and the picture is out of focus (2026-10-09, PAUSED HERE)

Pranav: *"i have the weld in front of it and the model that is supposed to
detect if its defect or not. i want to see how the model does here."* Then,
mid-session: *"ok lets stop for now... we will pick back up from where we
left."* **This section is where it stopped.**

**`weld_detect_live.py` (new, uncommitted):** the Blackfly's live picture
beside the model's last look, in a browser on port **8093**. It calls the
`weld_defects_yoloe` folder's own `detect()` and `draw()` with its own
settings.json, so a box there is a box `detect_defects.py` would draw. The page
shows counts per class, the model's scaled view, both views at 1:1 at a
clicked point, a list of detections, pause, whole/tiles, per-class thresholds,
exposure, and "Save this look" (lossless PNG + `_defects.jpg` + `_defects.json`
to `/mnt/ssd/weld_captures/live_detect/`). It runs in `tank_venv_gpu` with
Ubuntu's python3-gi appended to the path for Aravis.

```
   /mnt/ssd/Megatron/gpu_python.sh /mnt/ssd/Megatron-weld/weld_detect_live.py
   # http://<jetson>:8093/     only one process can hold the camera
```

**Measured today:**

- **The GPU cannot run this model on this Orin, even with nothing else
  running** (4.2 GB available): the mask step fails with the NVML assert
  (8.24), and with `PYTORCH_NO_CUDA_MEMORY_CACHING=1` it is a plain
  `CUDA error: out of memory`. So the CPU, at **5.3 to 5.7 s a look** in
  whole mode with 3 torch threads (8.2 s for the first look).
- **A starved camera thread stalls the Blackfly stream for good.** With the
  model on 4 threads and `lens_view.Viewer`'s own loop (which encodes two
  JPEGs between pops), the live rate fell 8 -> about 1 fps -> 0. The camera
  stayed on USB, no kernel event, no traceback, the Aravis stream thread
  waiting, `usbfs_memory_mb` still 1000. Fixed in this script only
  (`lens_view.py` untouched): the camera thread only pops, copies and returns
  buffers, encoding has its own thread, 12 buffers at 5 fps, a restart after
  3 s without a frame, the model on 3 threads. After that: **5.0 fps steady
  through 6 looks, 0 restarts, 0 incomplete.** The restart path has never
  fired, so it is untested.
- The camera exposes **no lens or focus features** over GenICam, so focus is
  by hand on the lens. Which lens is fitted was not checked this session.
- **The picture is completely out of focus**: a smooth blue-grey blur with no
  edge anywhere, sharpness about 52 at the centre, auto exposure at its
  100 ms ceiling and 11.5 dB, brightness 158 of 255. **The model put 0 boxes
  on every look, and that says NOTHING about the model yet**: there is no
  weld in the picture for it to find.

**NOT tested:** the page in a real browser (only its endpoints, by curl),
Save, tiles mode, applying thresholds or exposure from the page.

**Where to pick up, in order:**

1. Find out which lens is on (the Fujinon 25 mm focuses no closer than
   100 mm) and how far the weld is from it.
2. Focus on the weld: start the page, click the weld in the live view, and
   turn the focus ring against the 1:1 view and the sharpness number
   (or use `lens_view.py`, which has the peak bar).
3. Hold the exposure (more light rather than 100 ms if the camera will be
   moved), then read the model's boxes and save a few looks.
4. Then judge the model: boxes on real spatter, porosity, slag; misses; false
   boxes off the weld. It has no model of the bead itself, so a clean weld
   reads as zero boxes.

### 8.27 THE CAMERA IS NOW UPSIDE DOWN, and the live tools turn it back (2026-10-13)

Pranav, picking 8.26 back up with the weld on the AMR's right: *"the camera
is flipped 180 from before so can you change that."* The picture agreed: on
the marker sheet round the coupon, the top row of markers was drawn about
30% larger than the bottom row, so the top of the frame was the NEAR side,
which a camera tilted down only shows upside down. It is a roll about the
lens, so the pointing is unchanged: the gimbal at the recorded aim
(pan -80, tilt 30, measured -80.3 / 30.0 by `gimbal_point.py`) still has
the coupon in view.

**ONE SWITCH, `blackfly.CAMERA_UPSIDE_DOWN = True`**, read by every weld
camera tool, so the lap, the lock and the live views all see one upright
frame (and with it, the recorded aim, the mount zeros and the lock's signs
mean what they meant before the camera was turned):

- `blackfly.Blackfly` (the orbit's raw capture) turns each frame 180 deg as
  it is copied off the camera, with `blackfly.turn_180()`. A raw BayerRG8
  mosaic turned 180 deg on even sides puts the BLUE pixel at (0, 0), so the
  frames are labelled **BayerBG8**: the sensor's own numbers rearranged,
  nothing interpolated. `meta.json` says so (`camera.pixel_format`
  BayerBG8, `sensor_pixel_format` BayerRG8, `turned_180` true, and the
  `frames_note`). An odd-sized region is refused when the camera opens,
  rather than killing the stream.
- `weld_develop.py` reads the layout from each run's `meta.json`, so laps
  from before today (BayerRG8, or no meta.json) still develop right. It
  goes to the DGX beside every lap (`_tools/`), so the DGX reads it too.
- `lens_view.upright()` (lens_view.py, weld_detect_live.py, both of which
  print it at startup) turns their BGR8 frames with the same function.

Checked: `tests/test_weld_orbit.py` group 11 builds a four-colour scene,
mosaics it as the sensor does, turns it, and develops it under the new
label through BOTH developers: every quarter comes back its own colour in
the turned position (a wrong label would swap red and blue; a one-axis flip
would put the wrong quarter in the corner), plus the odd-size refusal and
the meta.json read. Suites: `test_weld_orbit` 62/62, `test_weld_lock`
50/50, `test_weld_send` 12/12, `test_weld_base` 20/20. On the camera: frames
arrive BayerBG8 / turned, no errors, and the developed raw frame is upright
with true colours (blue carpet, brass floor box, white sheet).

**Exposure for the lap: 8 ms at 15 dB, not run_weld.sh's 40 dB**, measured
on raw frames of the coupon: 15 dB mean 90 with 0.04% clipped, 18 dB 29%
clipped (the white sheet), 24 dB 34%. With the gimbal lamp at 255 (it now
lights from software: the lap's status reads "255 ok") the sheet peaks at
217 and the plate averages 38, nothing clipped. The camera's own BGR8 view
read 84 at 15 dB, about the same as raw on this scene; a different view (the
gimbal parked, the room out of focus) read raw 23, so measure on the coupon.

Also seen bringing it up: the first frames were black (mean 0.5 of 255 at
100 ms and 17.9 dB) until the lens was uncovered, and on that black frame
the model still put 2 to 3 spatter boxes at 0.15 to 0.21 on sensor noise.

First upright look, the "Too Cold" coupon, stopped, room light, auto
exposure 47 ms at 0 dB, whole mode, 7.4 s on the CPU: **57 spatter,
3 slag, 0 porosity**. The spatter boxes sit on real spatter balls on the
plate and none on the paper or carpet; many smaller specks are unboxed, as
8.24 found. All 3 slag boxes are on the "Too Cold" handwriting (false, as
8.24). Centre sharpness 66; at 1:1 the specks are slightly soft.

### 8.28 THE FIRST UPRIGHT LAP, 2026-10-13 11:37: 8 of 8, and 207 deg too far

`orbit_2026-10-13_11-37-41`, `./run_weld.sh --marker-frame --gain-db 15`,
LiDAR link down (wheel odometry), lamp at 255 confirmed. **DONE, 8 of 8
stations, 24 frames, BayerBG8 turned**, sent to the DGX and checked there
(`SENT.json`). Developed best-of-burst, `developed/contact_sheet.jpg`:
every view upright with true colours, the whole plate and all five beads
in frame from every side, the bead group near the centre throughout (the
operator clicked the middle of it; the automatic marker lock had first put
the weld estimate on the sheet about 9 cm away, see 8.23).

**Pranav: "it went an extra 180 degrees. its on the other side of where it
started."** Measured from `track.jsonl`: the lap ended at progress
**566.8 deg**, not 360. Two separate causes:

- **Station 5 (225 deg) was MISSED.** It paused at 204 deg, the lock had
  lost the markers ("no locked marker in the picture"), it held 5.6 s and
  drove on. After station 7 the mission kept going for the missed one
  (`max_laps` 2.0: a second lap takes only missed stations), shot it at
  562.7 deg and stopped at 566.8. `close_lap` never applied, because the
  stations were not complete at 360.
- **Every station was shot about 18 deg EARLY, and two were 5 deg apart.**
  `Stations` makes station k owed for half a spacing either side of
  k x spacing, and the mission pauses the moment one is owed. At 45 deg
  that is 22.5 deg early: stations 2-7 paused at 67.8, 112.9, 157.6,
  204.3, 247.9, 292.6 and were shot at 72.7, 116.3, 161.9, -, 251.5, 296.3.
  Station 0 was shot LATE at 20.6 (the lock was not ready at the start),
  and station 1's window opened at 22.5, so it was shot at 26.0. Hence the
  near-identical 0 and 45 deg pictures, and an 85 deg gap from 296 back
  round to 380.6. At the original 10 deg spacing the window was +/-5 deg
  and this did not show.

**FIXED the same hour.** Pranav chose "finish at 360" over a second lap or
reversing to the missed stop.

- `weld_orbit.STATION_TOL_DEG = 5.0`: a station is CURRENT within 5 deg of
  its mark (`Stations(..., tol_deg)`), not half a spacing. 5 deg is just
  over the measured coast from deciding to stop to the shot (3.4-4.9 deg on
  this lap at 0.15 m/s), so the shot lands at the mark. At 10 deg spacing
  it equals the old window, so 10 deg runs and `TrackSession` (no tol)
  behave exactly as before.
- `MissionConfig.max_laps` 2.0 -> **1.0**: the lap is DONE at
  `Stations.lap_end()`, 360 deg plus station 0's window, with any missed
  station reported. Station 0, which `ORBIT_SETTLE_S` keeps from being
  shot at the start, is taken on the way past the start. 2.0 brings back
  the second lap.
- `test_weld_orbit` 66/66 (four new: 45 deg windows, all 8 within 5 deg of
  their marks with station 0 at the end; the 10 deg window unchanged; a sim
  stop-and-shoot lap at 45 deg done 8 of 8, worst shot 2.9 deg off its
  mark, ending at 360.1 deg), `test_weld_lock` 50/50 (its 45 deg frame lap
  8 of 8, 1.005 laps). The miss itself ending the lap at lap_end is NOT
  exercised in the sim: no test forces a miss. The waiting lap was
  restarted so the next lap runs this code.

**The defect model on this lap.** `detect_defects.py` on each developed
best-of-burst view separately, full 2448 x 2048, whole mode, CPU about
7 s a view; results beside the lap in `defects/` (one `_defects.jpg` and
`_defects.json` per view, plus a contact sheet made afterwards for
viewing):

```
   view   0    45   90   135   180   225   270   315 deg
   spatter 6   11   12   14    41    35    14    13
   porosity 0   0    0    0     0     1     0     1
   slag     1   2    1    1     1     1     0     0
```

The spatter boxes sit mostly on real specks on the plate. Seen as false by
eye on the contact sheet: one box at the frame's corner on the carpet at
180 and 225, one below the plate on the sheet at 90, one on the brass floor
box at 315, and 315's porosity box on the "Too Cold" handwriting (as 8.24).
Slag boxes sit at bead ends. 180 and 225, looking along the beads, carry
three times the spatter of the other views. Many small specks stay
unboxed, as 8.24 found; `--mode tiles` (full resolution) was not run on
this lap.

**The capture folder moved into the main tree**, on request ("let the
capture folder be here but make sure to include that into gitignore"):
`/mnt/ssd/Megatron/weld_captures/` is the real folder, `weld_captures/` is
in main's `.gitignore` (added before the move, so git never listed it), and
`/mnt/ssd/weld_captures` is a symlink to it, so every tool's path and every
path already written into earlier laps and `weld_aim.json` still resolves.
Moved with the next lap's page waiting; it kept writing throughout.

### 8.29 THE REVIEW PAGE: every picture, checked by the model, beside Start and STOP (2026-10-13)

Pranav: *"i want to first see how the images were processed. were the
defects correctly shown? make a quick UI that imports the images taken and
run against the model ... and in the same UI add the start and stop for
capturing around the weld"*, then *"every image taken should be shown there
right after capturing and the model should detect to see if it found
anything."*

`weld_review.py`, http://<jetson>:8094/, run through
`/mnt/ssd/Megatron/gpu_python.sh` (the model's venv). `run_weld.sh` now
starts it too (step 0b; reused if already up, stopped after the base).

- **Pictures.** The newest lap (and any lap picked on the page) is read
  every 0.5 s. Each frame appears when the lap writes its line in
  `frames.jsonl`, developed from its RAW mosaic with `weld_develop.develop`
  (the lap's layout from meta.json, grey world), and that array is what the
  model gets: no JPEG between the sensor and the model. A retaken stop
  writes over its files, so a frame is keyed by file AND shot time, and the
  newest line wins. All frames of each stop are shown, the sharpest starred.
- **The model** is main's `weld_defects_yoloe/` (its own detect, draw and
  settings), on the CPU, the sharpest frame of each stop first, then the
  rest. Results stay in the lap's `review/` folder: drawn pictures at three
  sizes and the boxes as JSON in `detect_defects.py`'s format plus the
  input, station and shot time. Click a frame: the picture with or without
  boxes, two 1:1 close-ups side by side (as captured, and with boxes; 2:1
  too) wherever the picture or a detection row is clicked, and every box
  listed by confidence. `#<frame>` in the address opens that frame.
- **It runs beside a lap, so it runs below it**: its own process (no shared
  interpreter lock with the lap, unlike the 8.26 stall) at `nice` 10 with
  3 torch threads.
- **Capture** drives the existing pieces, it runs no lap itself: the lap's
  live view and weld click (:8092 `/view.jpg`, `/click`), Start (`/go`,
  whose refusals are shown), and STOP = the base's latched estop (:8080
  `/api/cmd estop`), the same as the STOP page there. (Space was STOP here; removed, 8.30.) Space was always STOP
  on the page (a browser would otherwise press the focused button, which
  after Start is Start).
- **`run_weld.sh` waits while the base is STOPPED** before the next lap.
  Without it a latched estop made each new lap exit at once on "refused
  MANUAL", over and over, each leaving an empty lap folder. The edit was
  made on a copy and moved into place, because bash reads a running script
  from disk as it goes; the running copy keeps the old file.

Checked on the AMR: the page up with the lap's live view and the base's
state; all 24 frames of `orbit_2026-10-13_11-37-41` shown and checked
(about 7.3 s a look, the 8 sharpest first); the viewer, close-ups and table
rendered in headless Chromium; STOP through the page latched the base
(ESTOP, wheels 0, "review page STOP"), the waiting lap aborted on it, Clear
stop released it and a fresh lap came up waiting for Start. Found on the
way: the viewer showed when empty (`[hidden]` lost to `display: grid`, as
CLAUDE.md 29.4 recorded on the twins), and the stopped lap's empty folder
was sent to the DGX like any finished lap.

NOT checked: a lap driven with the page running (whether the model at
nice 10 leaves the lock's frame rate alone: read `vision.skipped_moving`
and `fixes` from that lap's meta.json against 11:37's 1457 and 1755), the
page on a phone, `tiles` mode from the page, and the new `run_weld.sh`
(review start and the STOP wait) from a fresh start. There is no test file.

### 8.30 THE PAGE STOPPED THE AMR FOUR TIMES, AND THE LAP COULD NOT LOCK FROM WHERE IT PARKED (2026-10-13)

**Space was STOP on the review page, and it latched the base four times
with nothing moving** (base log: 12:22:10 was the test; 13:41:41, 13:43:57
and 13:45:14 were from the page while the wheels had not been commanded to
move for 15 minutes). Space is how a long page is scrolled. Each stop
aborted the waiting lap, and the RUNNING `run_weld.sh` was the copy from
before 8.29's wait, so it relaunched a lap every ~11 s, each refused
MANUAL and each leaving an empty lap folder (about 10 of them,
`orbit_2026-10-13_13-42-*` to `13-46-*`; empty, left in place). **Removed:
no keyboard STOP on the page**; the STOP button and the :8080 STOP page
are the stops. Rejected: Escape as STOP (still a key someone presses
without meaning to stop a robot).

**Start was greyed out and said nothing.** Pranav: *"i aborted it because i
couldnt start it, the button was not highlighted to start."* It lit only
when the lap reported `waiting_go`, which is false while the base is
stopped or the lock has not settled, so the page refused silently. **Start
is now pressable whenever a lap is up**, and the lap's own refusal (no weld
clicked, base not ready) is shown under it.

**The real reason the lap would not start: where the AMR was parked.** The
11:37 lap ended at 567 deg, on the far side of the plate (the 180-225 deg
side). From there the plate hides the sheet's top row of markers and the
bottom row is out of the picture, so the marker lock registered markers it
then could not see ("no locked marker in the picture (locked: 11, 12)") and
a started lap aborted 8 s later on "could not lock onto the weld". That is
the same side where the 11:37 lap missed its 225 deg stop. **Start a lap
from where the first one started** (weld on the AMR's right, about 50 cm
from its side, beads diagonal in the view with markers round the plate).
Not changed in code; a lap that checks its lock has markers in view before
offering Start would make this visible.

**Asked, not built: Pranav's next idea.** *"When the weld is placed in the
designated area then the AMR should activate and drive to the pre set
location and start the capture sequence"*, from a fixed AMR start, with
its live position and goal-setting in the twin. The twin half was built on
main the same day by another session (CLAUDE.md 36: the room twin draws
the real AMR, anchored at the tape-measured start, x 4.53, z 2.20; 37: tap
the room twin to send a goal). What remains is the weld half: knowing a
weld has been placed (a camera or a button), driving to the capture spot,
and starting `weld_orbit_run` there. Not started.

`run_weld.sh`'s STOP wait and review-page start (8.29) take effect the
next time it is started; the copy running during 8.30 was the old one.

### 8.31 THE LIQUID LENS: autofocus built, and the driver is not wired yet (2026-10-14)

Pranav: *"the camera connected and the new lens as well. i want to test out
the auto focus and see how much it can see and how far."* Then the three
parts, as Edmund product pages:

```
   camera   Blackfly S BFS-U3-50S4C (as section 3: IMX547, 2.74 um, 1/1.8")
   lens     Edmund #33-646: 16 mm, fixed f/5, focus 100 mm to infinity,
            a Corning Varioptic A-25H0 liquid lens inside, built for
            2.74 um pixels, 11.0 mm image circle (the sensor is 8.75 mm)
   driver   Edmund #12-248: a Maxim MAX14574 board, "I2C/DC input": DC
            power and I2C on one 4-pin JST, and NO USB
```

It replaces the Fujinon HF25SA-1 of 3b. **Focus is now a voltage**, 24.4 to
69.9 V rms in 1024 codes from the MAX14574, and the camera still has no
focus control of its own (none of its 318 GenICam nodes, walked today).

**THE DRIVER IS NOT CONNECTED TO ANYTHING THE JETSON CAN SEE.** No new USB
device, no serial port, and `i2cdetect` on every bus finds nothing at 0x77
(bus 7 was empty too, so the motor board was off). An undriven liquid lens
sits at its rest focus, which is why the picture today was a smooth blur
with no edge anywhere. 8.26's "completely out of focus" picture looks the
same, and 8.26 never checked which lens was on; that the liquid lens was
already fitted and undriven then is possible, not established.

**What it can see, on paper** (pinhole, 2.74 um, 16 mm; blur up to 2 pixels
counted as sharp):

```
   field of view    23.7 x 19.9 deg (30.6 diagonal)
   focused at   view            per pixel   smallest QR*   sharp from - to
     0.25 m     105 x  88 mm     0.043 mm     2.6 mm       0.243 - 0.257 m
     0.5 m      210 x 175 mm     0.086 mm     5.1 mm       0.475 - 0.528 m
     1.0 m      419 x 351 mm     0.171 mm    10.3 mm       0.903 - 1.120 m
     2.0 m      838 x 701 mm     0.342 mm    20.5 mm       1.648 - 2.544 m
     5.0 m     2.10 x 1.75 m     0.856 mm    51.4 mm       3.26 - 10.7 m
   hyperfocal 9.36 m: focused there, sharp from 4.68 m to infinity
   * 25 modules at 2.4 px a module, measured on this Orin (main CLAUDE.md 29.3)
     an 8 cm label reads to about 7.8 m when it is in focus
```

At the orbit's 50 cm a weld fills 210 x 175 mm at 0.086 mm a pixel, against
the Fujinon's 0.066 at 0.6 m, and **the sharp zone is only 53 mm deep**. That
is why focus has to be driven to the weld rather than set once.

**A SCORE THAT WAS MOSTLY NOISE, measured before building anything.** With
the lens undriven, a plain gradient score of the centre was 96 to 99%
sensor noise, and it moved 4x with gain alone on an unchanged scene
(0.0037 at 18 dB, 0.0150 at 24 dB, 50 ms). A peak hold caught one noisy
frame while auto exposure settled and read 58% for nothing. `lens_view.py`'s
own meter does the same: peak 112.3 against 58 now, on a still scene, a few
seconds after start. Its page already says to hold exposure and reset the
peak, so that meter is left as it is. The autofocus does not use it.

**The fix is to measure the noise and subtract it.** On a still scene two
consecutive frames differ only by noise, so the gradient energy of
`a - b`, halved, is the noise's own energy. Over brightness squared it does
not move with exposure or gain. Measured the same way, the detail term held
at 0.00013 to 0.00019 from 0 to 24 dB while the raw score moved 4x.

**Built:**

- `liquid_lens.py` (new): the MAX14574 driver, the noise-subtracted score,
  the sweep, and `LensControl`, which finds the driver within 2 s of it
  appearing (and drops it if it stops answering), takes focus commands,
  and runs autofocus on its own thread.
- `lens_view.py`: a **liquid lens** row on the page, with Autofocus, a focus
  slider, -16/-4/+4/+16, the code in volts, the driver's temperature and
  faults, and the sweep curve. Autofocus scores the focus box you click.
  `Viewer.fresh_crops` hands it frames that arrived after the lens moved,
  with the first one thrown away. Exposure and gain are held for the sweep
  and given back after. `--lens 1,7` picks the I2C buses, `--lens none`
  turns it off. On exit the lens output is switched off.
- `tests/test_liquid_lens.py`, 39 checks, in `run_all_tests.py`.

**The sweep:** every 32 codes over 0 to 1023, then every 4 within 48 of the
coarse best, about 55 points. The noise floor is measured once from a frame
pair (it depends on gain, not focus, and gain is held), so each point costs
two frames, one thrown away and one scored. At lens_view's 8 fps that is
about 0.31 s a point, **about 17 s a sweep, estimated, not measured**. Two
honest failures it reports: NOT FOUND when even the best point has no
detail above a quarter of the noise (measured 0.034 to 0.046 undriven, so
the bar is 5x above that), and EDGE when the best is at the end of the
range.

**Every code is read back before it is applied.** The code is written to
all four outputs, read back, and only then is UPDATE sent; up to 3 tries.
A board on this robot has dropped and truncated I2C writes with no error
before (main CLAUDE.md 16.4, 16.12c). A code that never reads back is never
applied, and the page counts retries and failures.

**The register map is NOT from the datasheet.** Analog Devices' MAX14574
PDF timed out and Corning's lens and module sheets returned 403, so it comes
from the public library github.com/hftsai/MAX14574 (const.py, from Maxim's
max14574.h): address 0x77, registers 5 to 8 the high eight bits, register 4
the low two bits of each output, register 9 UPDATE. Its 0.0445 V a code from
24.4 V agrees with Corning's A-PE-25H sheet ("24 V to 70 V, 44 mV steps").
That cross-check is the only one. If the real chip disagrees, the page says
so: the read-back fails, or the driver's own fault check reports it.

**Wiring, as the page and the docstring say it:** the board's JST to the
40-pin header, 3.3 V to pin 1, GND to pin 6, SDA to pin 27, SCL to pin 28
(bus 1). Check the board's silkscreen for which wire is which. 3.3 V keeps
the I2C lines at the Jetson's own logic level. The board's supply range was
NOT confirmed: Edmund sends the manual on request. Bus 7 (pins 3 and 5) is
searched too, and the addresses do not clash (motor board 0x34), but that
harness has dropped writes before.

**Found on the way:**

- **This started on MAIN as `measure_lens.py`**, a separate page on :8095,
  before it was clear the Blackfly is the weld camera. It was moved here and
  merged into `lens_view.py`; nothing of it is left on main.
- **It also assumed 3.45 um pixels (IMX264), the mistake section 3 already
  corrects**, and put the field of view 26% too wide (29.6 deg). The camera's
  own SensorWidth, 2472 x 2064, is the IMX547's full array, not the
  IMX264's 2464 x 2056.
- **Its page compared the server's timestamp with the browser's clock** and
  called a live feed "stalled": main CLAUDE.md 15.4's two clocks again.
  `lens_view.py` does not do this; noted so the next page does not.

**Verified:** `tests/test_liquid_lens.py` 39/39: the score (noise
subtracted, brightness free), the register writes against a fake chip (a
dropped write retried, an unread code never applied, clamping, faults,
stop), the sweep (four hidden peaks found within one fine step, EDGE, NOT
FOUND, stop), `LensControl` end to end with frames that blur by the fake
chip's APPLIED code (lands on 640 of a hidden 640, exposure held for all 56
grabs and given back), `fresh_crops` (skips the first new frame, never
returns an old one), and the page's `/lens` and `/autofocus`. **Mutation
tested:** removing the read-back, the exposure hold, or the NOT FOUND
verdict each fails it. `lens_view.py` ran on the real camera with the new
row, `--gimbal none`, 8 fps, and the row shows the wiring instruction.

**NOT verified, and it is the whole lens:** no code has reached the real
MAX14574, the A-25H0 has never moved, the settle time (`SETTLE_S` 0.06 s)
is unmeasured, the sweep's 17 s is an estimate, and the depth of field in
codes (which sets `AF_COARSE` 32) is a guess.

**Next, in order:**

1. Wire the driver board, then watch the lens row: it should say the bus,
   0x77 and a temperature within 2 s. "Open circuit" means the lens cable is
   not in the board's FPC connector.
2. Click something with edges in the whole frame, press Autofocus, and read
   the curve. One clean peak is the lens working.
3. "How far": a printed label, refocused at each distance, walked back until
   it stops reading. The table above says about 7.8 m for an 8 cm label.
4. Measure the settle time, and record code against distance at three or four
   tape-measured distances. With that table the orbit can set focus from its
   own radius in one step instead of sweeping.

### 8.32 THE LIQUID LENS FOCUSES, AND THE PAGE'S STREAM STALLED UNDER IT (2026-10-14)

Pranav moved the driver board's supply from the header's 5 V pin to 3.3 V
and wired its I2C to pins 27/28: **found on bus 1 at 0x77**, and his own
Autofocus press found **code 460 (44.87 V), 55 points in 13.8 s**. On the
weld plate, with the focus box on the beads, lens_view's sharpness number
went **58 undriven to 533 at code 460**, and the 1:1 crop shows bead ripples
and single spatter drops crisp. The lens works.

**THE CAMERA STREAM STOPPED, TWICE, AT THE START OF A SWEEP.** First at
frame 37372: the page sat on a frozen picture for minutes, the camera still
on USB, while the sweep "scored" missing frames as 0.0 at every point. Then
again at frame 144, one point into a sweep. Two suspects were tested ALONE
on the live page and neither stalls it: holding and releasing the exposure
(frames kept coming at ~8 a second through both), and the lens jumping
460 -> 0 -> 460 (14 s, no stall). Both stalls came while Pranav was using the
page at the same time, so the likeliest cause is two threads talking to the
camera at once (this page reads exposure and gain on every frame from the
camera thread while HTTP and the sweep write them). **Not established.**

Fixed regardless, because both failures were silent:

- `lens_view.Viewer.run` now restarts the stream after `STALL_S` 3 s with
  no frame, as `weld_detect_live.py` already did (8.26 found this loop
  stalling and fixed it only there). The restart fired once since, at
  4.0 s, and the picture came back on its own. `restarts` is in the stats.
- `LensControl` stops a sweep the moment frames stop (`NoFrames`), says so,
  and puts the lens back at the code it started from, instead of carrying on
  with zeros. Pinned by a new check in `tests/test_liquid_lens.py`, 40/40.

**THE DRIVER'S FAULT CHECK SAYS EVERY OUTPUT IS OPEN** (FAIL register 0x4F:
"open between outputs" and LL1 to LL4 all failed), while the lens visibly
focuses. An open lens cannot do that, so either the MAX14574's open-load
test does not suit the A-25H0, or the FPC is only partly seated. Reseat the
cable with the latch closed and read it again; if it still reads 0x4F with
the focus working, treat the check as uninformative for this lens.

**WHY "FOCUS ISN'T GREAT" WHERE IT ISN'T:** the plate is tilted to the
camera, and at f/5 the sharp zone at ~0.5 m is about 5 cm deep (8.31's
table), so the near ends of the beads fall outside it. The exposure was also
held at 100 ms, where any shake smears. Autofocus focuses the clicked box
only.

5 V on the board's supply: it answered once on 3.3 V and drives the lens
normally, so nothing is known to be damaged. The board's rated supply range
is still unconfirmed.

### 8.33 AUTOFOCUS IN UNDER A SECOND, AND THE LENS CANNOT WAKE (2026-10-15)

Pranav: *"the camera works but the auto focus is super slow. its supposed to
be possible with ms so check out why its taking so long to focus and make
sure to make it super fast."*

**Why it was slow.** 8.32's sweep took 13.8 s for 55 points, and the time
was the CAMERA, not the lens: `lens_view` streams full 5 MP BGR8 frames
capped at 8 fps, and each point waited 60 ms, threw a frame away and scored
the next, so about 0.25 s a point.

**THE LENS CANNOT MOVE TODAY, and the old code hid it.** The driver answers
on bus 1 at 0x77, but writing USERMODE with bit 0 set (`SM`, "no-sleep" in
the library's own comments: with it clear the chip SLEEPS and drives
nothing) makes it stop answering ~3 ms later and come back with EVERY
register zero. Measured over all 16 DRIVERCONF settings (boost current limit
and startup time): it resets every time. A sleep bit is not a reset by
design, so the board is browning out as its 70 V boost starts: its SUPPLY.
On 2026-10-14 the same board woke and focused (8.32), so something on that
supply has changed since: **check the 3.3 V (pin 1) and GND (pin 6) wires
are short and seated.** The old `start()` wrote ACTIVE|SM, the chip reset,
the codes then read back correctly FROM THE SLEEPING CHIP, and a 14 s sweep
of a lens that never moved reported a "best" code. Mode 0x02 (outputs on,
asleep) holds and drives nothing: the temperature reads 0 and the picture at
codes 256 and 1023 is identical.

Now `LiquidLens.start()` checks the chip is still awake 30 ms (`WAKE_S`, 5x
the measured 6 ms) after waking it and raises `LensWontWake`; the page shows
the driver PRESENT but NOT AWAKE with the reason, autofocus is refused with
it, and the watch tries again only every 10 s (`WAKE_RETRY_S`: each try
resets the board). Measured on the robot: caught in 34 ms. `stop()` now
writes USERMODE 0 (asleep): SM alone would WAKE it.

**THE CAMERA, measured on the robot:**

```
   full frame, BGR8 (ISP on)              23 fps   bandwidth (15 MB a frame)
   full frame, BayerRG8, ISP off          64 fps
   512 x 512, ISP off                    200 fps   the camera's cap
   ISP on: ~3.2 ms + 19.6 us A ROW, whatever the width
     512 x 512                            76 fps
     1024 x 192                          145 fps   <- the autofocus window
     1024 x 128                          177 fps
   a stream start                        160 ms   every time, any size
   a stream start after ANY ISP toggle  1080 ms   both ways
```

So the window keeps the preview's BGR8 and ISP and is a wide strip: no
format change, no ISP toggle, one 160 ms start each way. (Setting BGR8 turns
the ISP on and it STAYS on after switching back to Bayer: that is why a
Bayer window read 75.7 fps until `IspEnable` was cleared.)

**THE NEW SEARCH** (`liquid_lens.fast_autofocus`). The lens goes to code 0
while the window's stream starts. It is then swept through the whole range
CONTINUOUSLY, one 32-code step per frame, up and then back down, with no
waiting. A lens that lags shows its sharpest frame late on the way up and
early on the way down; modelled as a first-order lag behind the exact codes
written, the one time constant that makes both passes name the same code IS
the lens's own lag, measured every sweep (`lag_ms`). A settled pass of 5
points (every 8 codes within 16), waiting 3 x that lag, and a parabola
through the best three land it. A sweep whose best moving frame never rises
above half `DETAIL_FLOOR` stops there and says nothing to focus on.

On a virtual lens (tests group 7, 8 random targets per row): within 4 codes
at lags of 0, 10 and 30 ms (errors 0 to 1), and a 20 ms lag measured as
20.0 ms. A 3-point settled pass saved 40 ms and missed by up to 9 codes; a
third frame a point bought nothing. The first lag model (half the up/down
difference) missed by 31 to 37 codes near the ends of the range at a 50 ms
lag, because it thought the lens stopped when the codes did.

**Measured on the real camera** (the lens stand-in skipping the wake check,
its codes going to the sleeping chip, so the verdict is correctly "nothing
to focus on"; this times the camera path end to end):

```
                                      press to result   picture back
   held 5 ms exposure, 139 fps             0.92 s           +0.09 s
   this dim room (preview 100 ms,
     window 12.5 ms at 68 fps)             1.53 to 1.57 s   +0.08 s
```

The window never gets below 1/8 of the preview's light (`AF_LIGHT_LOSS_MAX`,
+18 dB of gain at most), so a dim room runs slower rather than drowning in
noise. With the weld light it is the 0.9 s row. The flat scene's moving
passes peaked at 0.043 to 0.079 x noise over five sweeps; the nothing bar is
0.125.

**THREE THINGS THAT STALLED OR HUNG THE CAMERA, found on the way:**

1. **Two threads on the control channel.** The publisher read exposure and
   gain from the camera on EVERY frame, from its own thread, while
   autofocus reconfigured it: both calls hung 2.0 s (a read_memory timeout
   and a write "busy"), and one raised and ended a sweep. Aravis is not
   thread safe. Every control call in `lens_view` now takes `cam_lock`,
   autofocus holds it from switch-in to restore, and the publisher reads
   exposure at most twice a second and only when the lock is free. This is
   very likely 8.32's "two threads talking to the camera at once".
2. **A starved stream stops for good.** Measured: a consumer slower than the
   camera runs Aravis out of buffers and the stream stops PERMANENTLY in
   0.3 to 1.5 s (8 to 11 frames, then nothing, at 6 and 8 buffers). The
   frame loop used to build two JPEGs before handing a buffer back; it now
   copies the frame and hands it to a publisher thread that takes the
   newest and skips the rest. This is the mechanism behind 8.26's and
   8.32's stalls; the 3 s restart stays for anything else.
3. **Aravis 0.8.20's stream teardown.** Its stop sets `cancel` and
   broadcasts WITHOUT the stream mutex, so destroyed right after
   `stop_acquisition` a stream hangs for good now and then: a stream thread
   just woken by the last frame misses the wakeup, and a stopped camera
   never sends another. It hung within 30 repetitions every time it was
   tried, in every thread arrangement. The page's preview loop has always
   done this, but only on a stall restart; autofocus does it twice a sweep.

**AND THE EXPERIMENT THAT KILLED THE USB.** Destroying the stream WHILE the
camera still sent avoided the hang 30 times out of 30, and then the Tegra
xHCI controller died: "Transfer event TRB DMA ptr not part of current TD",
an IOMMU fault, "xHCI host controller not responding, assume dead", and
every USB device on the Jetson disconnected (the camera, both onboard hubs,
Bluetooth). Cancelling USB transfers with data in flight is what it cannot
survive. **The camera is off the bus until the controller is reset (a
reboot).** Nothing shipped ever did that order.

~~So teardown is now three steps: stop acquisition, pop until quiet, THEN
destroy.~~ **WRONG, SUPERSEDED BY 8.34.** It was argued from a summary of
Aravis's source, not the source, and the first real autofocus with it hung
the page for good. 8.34 has the actual mechanism and the order that held
for 205 cycles on the camera.

Also found: Aravis's `set_gain_auto(OFF)` fails on this camera every time
("No available entry found in 'GainSelector'"), and `set_auto` retried it
six times before writing `GainAuto` directly: 407 ms per call. The GenICam
names are now written first (~5 ms); this speeds up "Hold exposure" too.

**Files:** `liquid_lens.py` (`LensWontWake`, `awake()`, `set_code(verify=)`,
`fast_autofocus`, `LensControl(fast=)`), `lens_view.py` (`af_region`,
`AfFeed`, `Viewer.af_feed`, `close_stream`, `cam_lock`, the publisher
thread, `--slow-af` for the old sweep), `tests/test_liquid_lens.py`
groups 7 to 9.

**Verified:** `tests/test_liquid_lens.py` **75/75**, with five mutations each
caught: no wake check, drain before stop, AfFeed stopping before joining
its thread, no lag fit (errors up to 21 codes), and Aravis's gain call
first. The camera numbers above, the wake failure and the stall and hang
mechanisms were measured on the robot.

**NOT verified (at the time; 8.34 closes all three):** a focus on a lens
that moves (it could not); the real A-25H0's lag; the teardown order on the
camera.

**Next:** done the same day, see 8.34.

### 8.34 THE LENS FOCUSES IN 1.5 s, AND THE TEARDOWN THAT HOLDS (2026-10-15)

**The supply was the 3.3 V wire.** Pranav reconnected it, and the driver now
wakes and stays awake: start 36 ms, awake on every read, temperature 29.6 C
(it read nothing asleep), codes 0, 1023 and 460 applied with read-back. The
USB was brought back with a `tegra-xusb` unbind/bind, no reboot.

**THE PAGE THEN SHOWED A STRIP, and that was my test.** A USB reset is not a
power cut, so the camera kept every setting, including the 1024 x 192
window my crashed teardown test had left it on. `lens_view` never set the
frame size, so it previewed the strip, and autofocus then "restored" the
strip. `Viewer.__init__` now SETS the whole sensor (WidthMax x HeightMax)
and autofocus restores to that, never to what it reads.

**AND THE FIRST REAL AUTOFOCUS HUNG THE PAGE**, after its two moving passes,
frames frozen, Aravis's `arv_uv_stream` thread parked in a futex wait, no
USB errors. 8.33's drain order did not hold. Aravis 0.8.20's own source
(`src/arvuvstream.c`, read this time, not summarised), on destroy:

```
   thread loop ends on `cancel`, then for every buffer context:
       libusb_cancel_transfer (each transfer)
       while (ctx->num_submitted > 0) {        <- checked OUTSIDE the lock
           lock; g_cond_wait (no timeout); unlock;
       }
```

A cancel that reports back between the check and the wait is lost, and the
thread waits forever. That needs transfers QUEUED at destroy. Destroying
while the camera sends keeps completions coming (no hang) but cancels
transfers with data in flight (the xHCI death, 8.33). So neither order is
safe while transfers are queued, and the fix is to have NONE queued:

**STARVE, STOP, DESTROY** (`close_stream`). While the camera still runs,
take every buffer back and give none back: the stream thread has nothing to
submit, and each buffer's transfers complete normally with its frame. Then
wait 20 ms (`STARVE_SETTLE_S`: the trailer callback hands a buffer over
BEFORE it lowers its count), stop the camera, and destroy: the cancel loop
finds nothing queued and never waits, and nothing in flight is cancelled.
It costs one frame per buffer, so the buffer counts went down: 12 for the
window (32 before), 3 for the preview (6), both well inside the slack a
loop that only copies the frame needs.

```
   on the camera, lens_view.close_stream itself, 2026-10-15
   window 1024 x 192, 145 fps, 12 buffers     190 cycles   0 hung, 0 unclean
   preview 2448 x 2048, 8 fps, 3 buffers       15 cycles   0 hung, 0 unclean
   destroy afterwards                          2.9 to 4.5 ms
   kernel USB errors                           none
```

Stop-first had hung within 10 to 30 cycles every time it was tried, so 205
clean is the difference, not luck.

**THE REAL AUTOFOCUS, the page's own Viewer and LensControl, the real lens,
on a K&F Concept box at the focus box:**

```
   sharpest at code 450 to 452 (44.42 to 44.51 V), every run
   peak detail 36 to 93 x noise; 1 to 3 x away from it: one clean peak
   lens lag fitted 0 to 11.5 ms (the fit also absorbs frame-timing error)
   preview sharpness 31 to 120 before, 340 to 384 after
   the small "K&F CONCEPT" print unreadable before, crisp after
   driver "open circuit" fault set throughout: uninformative for this lens
```

**Speed, press to focused, in this dim room (preview at 100 ms exposure):**

```
   2026-10-14 slow sweep                         13.8 s
   first real fast run (1/8 of the light, 68 fps)  2.2 to 2.4 s
   now (1/20 of the light, 139 fps)              1.52 to 1.59 s
      exposure switched while the preview streams       27 ms
      the preview takes back its 3 buffers and stops   255 ms
      the window opens (160 ms start + 4 frames)       217 ms
      the sweep: two moving passes, 6 settled points   932 ms
   then the picture back                         +0.28 s
```

`AF_LIGHT_LOSS_MAX` 8 -> 20: at 1/8 the peak read 70 to 93 x noise, and at
1/20 it read 36 to 42, as predicted, with the window at 139 fps instead of
68. In good light the preview's own exposure is short and none of that
applies. The exposure is now switched WHILE THE PREVIEW STILL STREAMS, so
the frames its teardown waits for come at ~23 fps, not 8.

**Verified:** `tests/test_liquid_lens.py` **76/76**; the stop-before-starve
mutation fails three checks. The 205 teardown cycles and the three real
autofocuses (twice) above, on the robot, with no USB errors.

**The next step down is not more speed in the sweep.** It is focusing
WITHOUT a sweep: this lens is fast (single-digit ms) and repeatable (450 to
452 on every run), so a table of code against distance, three or four
tape-measured points, sets focus in one I2C write (~5 ms) plus one settle,
from the distance the orbit already knows (its radius, or the ArUco marker
frame). 8.31's item 4, and now measurable.

### 8.35 FASTER REFOCUS, AND AUTOFOCUS NOW MEASURES WHAT THE BOX SHOWS (2026-10-15)

Pranav: *"it still takes a little longer than i expected"*, and then, with a
screenshot of the 1:1 view after a focus on cloth and carpet: *"after it was
focused it still looks blur even after it focused."*

**THE BLUR: autofocus was judging a different patch than he was.** His page's
own record of that focus: click at (2304, 322) near the top right, window
(sensor) 0, 1628, 1024 x 192, i.e. a strip from x 1424 to 2448 upright: about
300 px OUTSIDE the orange box on its left, and only 192 of the box's 720 rows.
The scene was dark (window mean 43 of 255 at 32.5 dB) and the peak only 8.9 to
14.5 x noise (36 to 93 on the lit box of 8.34), broad over codes 320 to 511.
And the box held cloth, floor and a chair leg at different distances: at f/5
only centimetres of depth are sharp (8.31's table), so no code makes all of it
sharp.

- The window is now `af_box()`: 712 x 288, centred on the orange box itself
  and always inside it (712 = the box's 720 less a grid step each side, so the
  camera's 4-pixel offset grid cannot push it out), and DRAWN GREEN on the
  whole-frame picture. Test group 9 checks it lies inside the box for clicks at
  every corner and edge. 288 rows at the measured 19.6 us a row is ~8.8 ms a
  frame, ~113 fps: DERIVED, not yet measured at this size.
- A weak peak (under 20 x noise in the moving passes) now averages 4 frames a
  settled point instead of 2 (`FAST_FINE_FRAMES_WEAK`).

**THE SPEED:**

- **Refocus.** After a good focus the next press sweeps +-160 codes round the
  lens's code (`FAST_LOCAL_SPAN`), 11 steps a pass instead of 33, and the
  whole range only if the peak is not safely inside (`local_missed`).
  **Full sweep** on the page forces the whole range. On the virtual lens:
  22 to 27 frames against 49 to 53, 0.42 to 0.52 s against 0.64 to 0.70 s,
  every target within 1 code; a target moved out of the window falls back and
  still lands.
- **A short way-down pass.** It covers only `FAST_DOWN_SPAN` 256 codes below
  where the way up peaked (the lens lags, so the way down meets the peak
  2 x lag x rate lower; 192 measured short at a 20 ms virtual lag), and
  carries on to the end only if it is still sharpening there. Only a pass
  that ends at an end of the RANGE waits on for a lens still arriving.
- The preview hands back 2 buffers, not 3 (one ~43 ms frame each); the
  window starts on 3 frames, not 4; the noise pair is the window's own first
  frames (the lens is placed before the window opens and is still).

**Verified:** `tests/test_liquid_lens.py` **81/81** on the virtual lens.
**NOT run on the camera:** Pranav's page held it, running the 12:59 code.
The step response of the real lens (to replace 3 x the fitted lag, which
includes frame-timing error, with the lens's own settle) is still to measure:
it needs the page closed for a minute.
