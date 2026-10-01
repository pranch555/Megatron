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

## 3. The camera is not identified yet

Checked from the Jetson on 2026-10-01:

- **nothing on USB**: `lsusb` lists only the hubs, an Ethernet adapter and
  Bluetooth, and there is no `/dev/video*`
- **nothing on the ribbon (CSI) ports**: the Jetson boots an IMX219 overlay
  (`tegra234-p3767-camera-p3768-imx219-dual.dtbo`, set up in June), and the
  kernel's probe found no sensor on either port (`error -121`)
- so it is presumably plugged into the **Pi**, which has the gimbal. The
  Jetson has **no SSH key for the Pi** (`Host key verification failed`), so
  it cannot be read from here. Pi Tailscale address: `100.127.194.60`.

What decides the software: USB or ribbon, which machine, the resolution and
field of view, and above all **the distance band it is sharp in**.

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

1. Identify the camera (3).
2. Calibrate its intrinsics with a printed checkerboard.
3. Measure its sharp distance band, and its height and tilt zero on the
   gimbal.
4. Build phase 1: taught zones, mission runner, capture, run folder.
5. Phase 2: tag refinement and labels. Phase 3: image quality gate.
   Phase 4: discovery. Later: the DGX uploader. Optionally feed results to
   the room twin's `/api/room/scan`, which already speaks pass / defect.
