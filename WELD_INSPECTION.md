# WELD_INSPECTION.md - the weld inspection mission, on its own branch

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
| camera | FLIR Blackfly S on the gimbal where the D455 was, Jetson USB (3) | 2026-10-01 |
| lens | Fujinon 25 mm; **OK to refocus** (3b) | 2026-10-01 |
| image | the model needs **no blur**, so full sharpness; any angle | 2026-10-01 |
| driver | **Aravis** from apt via `setup_blackfly.sh`; Spinnaker needs a Teledyne login | 2026-10-01 |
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
