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

The workpieces today: a **flat metal plate with a weld on it**, and a
**T-shaped piece with welds around it** (fillet welds both sides of the stem).

## 2. Decided

| | | |
|---|---|---|
| zones | **taught**, not discovered: an operator records each zone once | 2026-10-01 |
| zone tag | **a printed tag at every zone**; it gives the zone's exact pose and its identity | 2026-10-01 |
| capture | a scripted procedure at each zone, then the next zone | 2026-10-01 |
| camera | on the gimbal where the D455 was; **fixed focus** | 2026-10-01 |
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

- a driver: FLIR's **Spinnaker SDK + PySpin** (Ubuntu 22.04 ARM64, Python
  3.10 to match `tank_venv`), recommended; or Aravis from apt (0.8.20 is
  available) as the no-account fallback
- **access**: the device node is `crw-rw-r-- root root`, so a udev rule for
  vendor `1e10`
- **USB buffer**: `usbfs_memory_mb` is **16**; FLIR asks for 1000 for a
  camera this size

**"Fixed focus" is probably a fixed FOCAL LENGTH C-mount lens**, which
normally has a focus ring and an iris, each with a lock screw. If so, the
sharp distance is ours to set: focus at the chosen standoff and lock it.
The AMR is stopped for every capture and the shutter is global, so a long
exposure costs nothing and a small aperture (deeper sharp band) is
affordable. Example, 12 mm lens at f/8 focused at 0.8 m, 2-pixel blur
limit: sharp from about 0.64 to 1.06 m. **Read the lens markings** (focal
length, max aperture) before planning any distance.

Field of view on this sensor, by focal length:

```
   lens    horizontal FOV   frame width at 0.8 m   mm per pixel there
    8 mm        45.5 deg          0.67 m                0.27
   12 mm        31.2 deg          0.45 m                0.18
   16 mm        23.7 deg          0.34 m                0.14
   25 mm        15.3 deg          0.21 m                0.09
```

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
- **The fixed focus is the deciding number.** If its sharp band starts beyond
  roughly 0.6 m of slant range the plan works as written. If it is a close-up
  lens sharp only well inside that, the AMR cannot safely get there and the
  fix is the lens or the camera, not software.
- **Tags on a small upright stand, not flat on the floor.** From a 0.41 m
  camera a floor tag 2 m away is seen at 11.5 degrees and foreshortened to
  20% of its height. An AprilTag 36h11 about 15 cm across, at a fixed corner
  of each zone, facing the approach.
- **FAST-LIO has died about 10 minutes into long drives** (CLAUDE.md 28.5).
  The mission pauses on `watchdog_odom` and early runs stay short.

## 6. Open, in order

1. ~~Identify the camera~~ DONE: FLIR Blackfly S BFS-U3-50S4C (3). Read the lens markings; install Spinnaker + PySpin, the udev rule and the USB buffer.
2. Calibrate its intrinsics with a printed checkerboard.
3. Measure its sharp distance band, and its height and tilt zero on the
   gimbal.
4. Build phase 1: taught zones, mission runner, capture, run folder.
5. Phase 2: tag refinement and labels. Phase 3: image quality gate.
   Phase 4: discovery. Later: the DGX uploader. Optionally feed results to
   the room twin's `/api/room/scan`, which already speaks pass / defect.
