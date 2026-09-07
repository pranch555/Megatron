# HANDOFF - the colour cloud and the room reconstruction, 2026-09-05

> **A SESSION HAS HAPPENED SINCE. READ `HANDOFF_ROOMS.md` FIRST** - a real room
> has been captured, reconstructed and served from the DGX, and the reason it
> came out soft is measured there. The headline correction: the limit is
> per-frame inconsistency, NOT coverage, and two offline changes worth +1.12 dB
> beat quadrupling the training by eleven times.

**Read CLAUDE.md section 27 first, then this.** Section 27 is the design and
the measurements; this is the state of play and what to do next.

---

## 0. WHERE THINGS STAND

**The colour cloud WORKS on the robot.** A D455 is attached directly to the
Jetson (`--camera local`), `pyrealsense2` 2.58.4 enumerates it, and the room
colours. Pranav's reaction is the thing to understand before going further:

> *"i just see colors on teh dots not the actual image. what i want it to look
> like is the real thing not just teh dots."*

He is right, and it is not a bug. `CloudMap` is a **4 cm occupancy grid built
for the planner**. A room is about 34 000 coarse cubes in it, so even perfectly
coloured it can never look like a photograph. A photorealistic room has to be
built from the **camera frames**, which is exactly what `camera_session.py` has
been recording for (CLAUDE.md 27.5). That offline half now exists.

```
   LIVE   : coloured voxels          the robot's instrument, unchanged
   OFFLINE: gaussian splats or a textured mesh, from the recorded frames
```

**NOTHING HAS BEEN RECONSTRUCTED FROM A REAL SESSION.** Every accuracy figure
below is against SYNTHETIC ground truth. No session has ever been recorded.
That is the next action and it is Pranav's, not a machine's.

**Tagged `pointcloud-good-2026-09-04` for the known-good geometry.** Today's
work is `f4581b9`.

### 0.1 THE ONE THING THAT HAD TO LAND BEFORE ANY CAPTURE

`PoseBuffer` carried `(x, y, yaw)`. `control_node_v2._odom` took FAST-LIO's
whole quaternion and reduced it with `yaw_from_matrix`, so **z, roll and pitch
were gone before the camera ever saw them**. Sub-voxel for tinting; fatal for a
reconstruction. Measured on a synthetic room, the SAME frames placed from the
two poses:

```
   6 DOF pose      wall rms   0.54 mm
   3 DOF pose      wall rms  46.65 mm
```

**And it is not recoverable.** A session recorded without them has lost them
permanently, so this had to be right BEFORE a capture rather than after one.
`Pose6Buffer` is additive: the validated 3 DOF path keeps its own ring and its
own reader, so a bug there can cost a recording but cannot move a wheel.

### 0.2 THE CAMERA IS TILTED AND ROLLED, AND ONE OF THOSE IS UNCORRECTED

`measure_camera_tilt.py` (new) fits the floor plane from the camera's own depth
and reports both, with the implied camera height as the CONTROL that says
whether it found the floor or a table.

```
   tilt down   +4.63 deg   sd 0.03 over 10 frames    IN tank_camera_mount.json
   roll        -3.76 deg   sd 0.03                   NOT MODELLED AT ALL
   height       0.4104 m   against 0.4064 assumed    the control, 4 mm
```

`CameraMount` has no roll term. At 3 m that is about **22 cm of colour
displacement at the frame edges**, zero at the centre, growing linearly
outward. Three separate reviews called it the largest quality item ahead of any
reconstruction.

**PREFER THE SCREWDRIVER.** `measure_camera_tilt.py --live` prints a line a
second so the camera can be ROTATED against a moving readout; rotating takes
the error to zero everywhere, while a correction term is exact only at the pose
it was solved for (CLAUDE.md 19.5b). `--write` then updates
`tank_camera_mount.json` itself, because a number a human has to copy is a
number that will one day be copied wrong (CLAUDE.md 11.6).

## 1. WHAT IS ALREADY WORKING, AND MUST NOT REGRESS

Four things got the cloud to "exactly how i want it". If the room starts
resetting or ghosting again, these are what to check, in this order:

| what | where | why it matters |
|---|---|---|
| carve by CONTRADICTION | `cloud_map._observe_locked` | a voxel is retired only when a ray demonstrably passes through it, never because nobody looked. Fading on silence erases the far wall of every room the tank drives away from (CLAUDE.md 20.21). |
| `COLOUR_FULL_N = 8` | `cloud_map._conf_byte` | the vox16c `a` byte is a BLEND FACTOR, not a sample count. At `min(count,255)` a voxel needed 255 looks to show its colour, and each look retired a slot. |
| the dirty gate | `cloud_map.colour()` | only reissue when the bytes that would be sent actually differ. A settled wall stops churning. |
| `DEAD_COMPACT_MIN = 250_000` | `cloud_map._compact_locked` | compaction renumbers slots and bumps the epoch, which makes every browser redownload the room. An absolute floor keeps that rare on a room-sized map. |

**The diagnostic, and run it before believing anything about the cloud:**

```bash
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python cloud_health.py        # newest drive log
```

It reports voxels, carve rate, resets and divergence trips off the drive log.

---

## 2. TWO THINGS THAT ARE EASY TO GET WRONG, BOTH MEASURED

**CARVE RATE IS NOT A FAULT SIGNAL.** I got this wrong and sent Pranav to
inspect a LiDAR mount that was fine. Measured on a parked tank in a room that
never changes:

```
   identical rays every scan, no noise         0 voxels/s carved
   identical rays, 1.45 cm range noise        63
   RESAMPLED rays every scan, no noise       706
   resampled rays + 1.45 cm noise           1277      <- a real LiDAR
```

A spinning sensor does not put its beams in the same places twice, so
hundreds to a couple of thousand a second is HEALTHY. The robot measures
~1592/s.

**THE DRIFT SIGNAL IS THE VOXEL COUNT**, against the size of the room. A
6 x 5 m room is about 34 000 voxels at 4 cm; several times that means the same
wall painted at several positions. Pair it with `diverged` trips. On the
2026-09-03 drives, 21:24 showed 170k voxels AND 352 divergence trips - that
one looks like genuine drift and was never chased down. **If the LiDAR
"flies away" again, grab the log; that combination is the thing to look at.**

---

## 3. THE COLOUR PIPELINE, AS BUILT

```
   D455 --> LocalCamera  (--camera local, on the Jetson)          or
        --> pi_camera_node.py --> camera_link --> Subscriber      (--camera tcp://<pi>:5556)
                                   |
                          PoseBuffer.at(shutter time)      camera_client.py
                                   |
                          colour_fusion.fuse_frame         project, OCCLUDE, sample
                                   |
                          CloudMap.colour()                running mean per voxel
                                   |
                          the browser, "Camera" colour mode
                                   +
                          camera_session.py                raw frames for the DGX
```

**Direct attach is the current topology** and it is the simpler one: one
machine means one clock, so `clock_offset_ns` is 0 by construction and the
whole cross-machine chain does not apply. There is also no JPEG, so the
colour is pristine and 1280x720 is affordable.

**The Pi is not retired.** Its Hailo-8 is 26 TOPS of detector and part 3 of
the wire format is reserved for detection boxes, which need no pixels to
cross the link. That is step 2 of REALSENSE_PLAN 18.5.

**The boundary, and nothing may weaken it:** the LiDAR owns the geometry, the
camera owns the colour. `CloudMap.colour()` discards any sample landing where
it has no voxel, so a camera that is wrong about where it is pointing
produces a wrongly coloured room and never an invented one.

---

## 4. THE RECONSTRUCTION PIPELINE, AS BUILT

```
   ./run_tank.sh --camera local --camera-record sessions
        |                                sessions/cam_<stamp>/
        |                                  meta.json      calibrations, mount, quality
        |                                  frames.jsonl   pose6_levelled, floor_plane, meta
        |                                  frames/*.jpg   colour, q95
        |                                  frames/*.zst   depth, LOSSLESS
        |
        +--> session_to_colmap.py  --> COLMAP model --> gsplat on the DGX --> .ply
        |                                                                      |
        |                                              web/splat.js, the console's Splat chip
        |
        +--> session_to_mesh.py + tsdf_volume.py --> .ply / .glb textured mesh
```

**Both reconstruction paths compose the 6 DOF pose independently**, and each is
pinned to reduce EXACTLY to `colour_fusion.camera_to_odom` in the flat case
(|dR| and |dt| both 0.00e+00). That function is the single definition and both
are anchored to it by test, which is why they were not merged into a shared
helper - the anchor is the code the robot actually drives on.

They also agree WITH EACH OTHER to 1.11e-16 on rotation and 0.0000 mm on
translation. That cross-check is how the 5.4 mm bug in section 4.1 was found.

### 4.1 THE THREE POSE SUBTLETIES, ALL MEASURED, ALL PINNED

Every one of these produced plausible output while being wrong.

**`R M R.T` in `_odom` looks wrong and is right.** FAST-LIO initialises its
world frame on the sensor's attitude, so the level rotation is BOTH the world
levelling AND the lidar-to-chassis rotation - the same mount tilt - and what
comes out is the CHASSIS orientation, not the sensor's.

**The yaw alignment must be IN the quaternion.** Storing the uncorrected
matrix left `pose6_levelled` 5.33 deg from the `pose_xy_yaw` in its own row.
Pinned by driving the real `_odom` with a stub over 3 yaw offsets x 40 random
orientations.

**And OUT of the lever arm.** `_odom` rotates the LiDAR offset by the
UNCORRECTED yaw and only then publishes `yaw + yaw_off`, so the corrected
quaternion has to be un-corrected again before the arm is subtracted:

```
   xyz - R(quat) @ off                    5.422 mm    wrong
   xyz - Rz(-yaw_off) @ R(quat) @ off     0.089 mm    right
   xyz - Rz(yaw(R(quat)) - yaw_off) @ off 0.000 mm    _odom exactly
```

The 0.089 mm residual is the arm swinging with roll and pitch, which the 6 DOF
form models and `_odom`'s planar one cannot.

### 4.2 WHAT THE SESSION RECORDS, AND WHY EACH FIELD IS THERE

| field | why it exists |
|---|---|
| `pose6_levelled` | the whole pose. Position is the levelled SENSOR's, orientation is the CHASSIS's - a mixed pair, because that is what `_odom` computes and what the driving stack is validated on |
| `floor_plane` | `pose6`'s z is on FAST-LIO's origin while the cloud sits on a plane refitted every scan. Without this the z cannot be placed in the cloud's frame AT ALL. `z_above_floor = z - (a*x + b*y + c)` |
| `meta` | the frame's own capture settings and sharpness. It was being DROPPED, and sharpness cannot be recomputed later because a stored JPEG measures the JPEG |
| `lidar_offset_m`, `yaw_align_rad`, `yaw_align_applied_to_pose6` | in `meta.json`, so a session is readable against the numbers it was TAKEN with rather than whatever the JSON files say later |

`yaw_align_applied_to_pose6` defaults to **False** when absent, because that is
what every session written before 2026-09-05 actually is.

### 4.3 CAPTURE SETTINGS - THE READBACK LIES

**The D455 reports its auto-exposure and the report is wrong.** Auto settles at
image luma 114.2 and reports exposure 167 / gain 64; setting those same values
by hand gives luma 32.1, **3.6x darker**. `actual_exposure` frame metadata is
unsupported on this kernel, so there is no way to ask. Latching the readback -
the obvious design - would have frozen every capture 3.6x dark while looking
correct in the log. The latch instead matches auto's MEASURED image brightness
by search, validated on the camera at -0.0% error.

Other measured results: **1280x800 is free** (same fx as 1280x720, so 720 is a
vertical crop and 800 is 80 more rows); 1080p is not offered by this device;
**leave the IR emitter on** (its dots are below noise in the colour image and
it is worth 82.2% vs 65.1% valid depth); **q95 not PNG** (PNG's 145-214 ms
encode will not hold the cadence).

**Blur is not free.** The latch settles at 29-31 ms at maximum gain just to
match the room, and an 8 ms ceiling comes out a stop underexposed with no gain
left. At W_MAX that is 42 px of smear. **Driving slowly during a capture is the
only term with no cost in the image.**

### 4.4 WHAT TO DO NEXT, IN ORDER

**1. Rotate the camera to kill the roll**, then record the tilt:

```bash
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python measure_camera_tilt.py --live    # twist, Ctrl-C
/mnt/ssd/tank_venv/bin/python measure_camera_tilt.py --write   # clear floor
```

**2. Capture.** Drive SLOWLY, TRANSLATE rather than spin (rotation alone is a
panorama with no depth information), and look at each thing from two or three
positions. Do not change the lighting mid-capture; exposure is frozen at start.

```bash
./run_tank.sh --drive --camera local --camera-record sessions \
  --camera-capture width=1280,height=800,lock=1,sharpness=1 \
  --camera-record-hz 5
```

About 127 MB/min. `sessions/` and `maps/` are gitignored deliberately.

**3. Check the first row before trusting the session:**

```bash
head -1 sessions/cam_*/frames.jsonl
```

If `pose6_levelled` or `floor_plane` is null the session is unusable for
reconstruction, and it is better to know in ten seconds than after training.

**4. Reconstruct.** `session_to_mesh.py` needs no GPU and is the fast answer;
`session_to_colmap.py` feeds a splat trainer on the DGX.

**5. CALIBRATE THE EXTRINSICS.** This is what decides whether the room looks
right, and it is still tape (REALSENSE_PLAN 2.1 - one pose gives a transform
right at that pose and wrong everywhere else). Everything else is in place.

## 5. OPEN, WITH THE MEASUREMENT ALREADY DONE

**The carve margin has no term for the angular width of a bin.** It is
`half-diagonal + 2 sigma of range noise`, which is why resampled rays alone
carve 706/s. Widening it cuts churn 2.6x (1539 -> 583/s) and measured **zero**
cost to removal latency: a person's voxels cleared in 26 scans at every
setting, because the beams that pass where they stood reach a wall metres
further and a 12 cm margin cannot matter to them.

**Not applied**, because a more conservative carve trades against the
lingering ghosts that are the whole reason carving exists, and that is
Pranav's call. The sweep is in CLAUDE.md 27.6i. It is a one-line change.

**Other open items:** the camera height is 0.4064 m and REALSENSE_PLAN 18.3
wants 0.50-0.52 for the rear view and no floor blind disc (moving it moves
`CameraMount.base_z_m` and `measure_near_field.CAMERA_HEIGHT_M` together, and
`verify_fixlists` 29 fails if only one moves). No gimbal is connected, so the
angles ride the header as null. The Hailo detector is not wired in.

---

## 6. THE STATE, VERIFIED 2026-09-05

```
   run_all_tests.py          21 passed, 0 failed, 3 skipped   Mac AND Jetson
   verify_fixlists.py        192/192                          Mac
   tests/test_colour_fusion  106 Mac / 112 Jetson (zmq group skips without pyzmq)
   tests/test_session_to_colmap   43
   tests/test_session_to_mesh     54
   tests/test_splat_viewer        68
   tests/test_camera_capture      39
```

`verify_fixlists.py` CANNOT complete on the Jetson: it imports `tank_env_v2`,
which needs `tensordict`, a TRAINING dependency the deployment venv correctly
does not carry. Run it on the Mac. That is not a regression.

### 6.1 THE CHAIN HAS BEEN RUN END TO END, ON SYNTHETIC DATA

Every link has now passed real bytes, 2026-09-05. The converter and the trainer
agreed a dataset contract between themselves, and two agents agreeing a
contract is NOT the same as bytes having crossed the join - an interface
mismatch found during a real capture costs the capture.

```
   synthetic session   through the REAL SessionRecorder and camera_link codec
        -> session_to_colmap.py     4 images, cameras/images/points3D.bin
        -> rsync to the DGX
        -> gsplat train             psnr 8.78 -> 20.35 over 300 steps, 1.1 s
        -> point_cloud.ply
        -> web/splat.js parsed it   432 gaussians, all centres finite
```

**The check that means something is the EXTENT, not the parse.** The converter
reported the scene as `0.00 x 3.18 x 1.79 m` and the viewer measured the
trained file at `0.02 x 3.18 x 1.79 m`. So the SCALE and the FRAME survive
conversion, training and parsing - which a file that merely loaded would not
have shown. A chain that silently rescaled or flipped an axis would still parse
perfectly and look plausible on screen.

The probe is left at `/home/dgx/splat/data/e2e_probe` and
`/home/dgx/splat/runs/e2e_probe` as the reference for what a working model
looks like on disk.

**NOT VERIFIED, and it is the whole point:** no real session has been recorded,
so nothing has been reconstructed from real data. Every accuracy number is
against synthetic ground truth. The extrinsics are tape measurements and the
launch banner says so every run.

**The mesh accuracy figures, for reference** - synthetic 4.00 x 3.00 x 2.40 m
room through the REAL recorder and codec, 2 cm voxels: walls 0.4-1.7 mm rms,
extent 4.007 x 3.010 x 2.408. Note **1 cm voxels come out WORSE than 2 cm**
under realistic noise, because fewer samples average into each. 1 cm buys
detail, not accuracy.

## 7. HOW TO WORK ON THIS

Two rules this session paid for twice, both worth repeating:

> **A rate is not evidence until you know what the same rate looks like when
> nothing is wrong.** I had 1592 carves/s, invented a mechanism that
> explained it, and sent the operator to inspect hardware - without ever
> measuring the healthy value. It was the healthy value.

> **A lazy import keeps a module loadable on a machine that cannot exercise
> it, and then the tests report green about a path they never entered.**
> `zmq.TCP_NODELAY` does not exist and shipped anyway, because 70 checks
> passed without one of them opening a socket.

> **A SELF-CONSISTENT TEST IS BLIND TO A RIGID OFFSET IN THE THING IT IS
> CONSISTENT ABOUT.** The mesh's synthetic room both RENDERS and RECONSTRUCTS
> through its own pose chain, so a constant 5.4 mm camera-position error
> cancelled exactly and the walls still landed at 0.54 mm rms. Fifty checks,
> all green, all blind to it. Reducing to `camera_to_odom` did not catch it
> either, because that function takes the chassis pose as GIVEN and never
> touches the LiDAR lever arm - so the arm was outside every guard that
> existed. It was visible only against an INDEPENDENT implementation of the
> same chain. When two agents build the same transform separately, run them
> against each other before believing either; it costs minutes and it is the
> only test that can see this class of error.

> **A PERFORMANCE ASSERTION USUALLY MEASURES THE WRONG MACHINE.** The splat
> sort was pinned at "inside a 60 Hz frame budget on this box". The sort runs
> in the OPERATOR'S BROWSER; the box running the suite is a dev Mac or the
> robot's Orin, neither of which is drawing anything. Identical correct code
> measures 5.9 ms on one and 35.4 ms on the other, so it failed on the robot
> while defending nothing about the robot. Assert the property that is
> machine-independent - here, that the sort stays linear - and PRINT the time.
