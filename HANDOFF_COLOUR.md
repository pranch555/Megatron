# HANDOFF - the colour point cloud, 2026-09-04

**Read CLAUDE.md section 27 first, then this.** Section 27 is the design and
the measurements; this is the state of play and what to do next.

---

## 0. WHERE THINGS STAND

**The geometry half is DONE and confirmed on the robot.** Tagged
`pointcloud-good-2026-09-04`. The cloud fills in and stays, a person or a
moved object is forgotten from where it was, and the console is no longer
told to redownload the room every few seconds. Pranav: *"now it looks great.
exactly how i want it."*

**The colour half is BUILT AND TESTED BUT HAS NEVER COLOURED A REAL ROOM.**
Every module exists, 96 checks pass, and the link has been proved end to end
with a synthetic camera. What has not happened is a D455 pointed at a wall
with the result on screen.

```
   git checkout pointcloud-good-2026-09-04     the known-good geometry
```

---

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

## 4. WHAT TO DO NEXT, IN ORDER

### 4.1 Get colour on the screen at all

```bash
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python -c "import pyrealsense2; print('rs ok')"
./run_tank.sh --camera local
```

Console -> Cloud view -> point colour **Camera**. The hint line under it says
how many voxels carry colour and, when none do, WHY: no frames, no pose,
malformed, or every voxel refused.

`pyrealsense2` on the JETSON is the one real unknown. It was built from
source on the Pi (pi5-jetson-link-plan section 2) and the Jetson venv has
never needed it. If it will not import, that is the whole job.

### 4.2 CALIBRATE THE EXTRINSICS - this is the item that decides quality

**Everything else is correct and this is what makes the room look right.**
`CameraMount`'s defaults are TAPE MEASUREMENTS. REALSENSE_PLAN 2.1:

> "Calibrate the extrinsics against the LiDAR, not against a tape. Put a
> board where both sensors see it and solve for the transform. Then repeat at
> five or six pan/tilt pairs to recover the joint axes and the servo zero
> offsets. ONE POSE GIVES A TRANSFORM THAT IS RIGHT AT THAT POSE AND WRONG
> EVERYWHERE ELSE, and it will look correct in the one photo you check."

Until then the room colours slightly wrong - hard to see in a screenshot,
obvious as a smear where two walls meet. The launch banner says so every run.

### 4.3 Run `measure_near_field.py`

Five minutes, no ROS. It answers "how close can the D455 see, on the tank",
which is the number that replaces `colour_fusion.MIN_RANGE_M` - currently the
0.52 m SPEC figure. `verify_fixlists` section 29 pins it against
`box_inspect.CodeSpec.min_range_m`, so **when the measured table exists BOTH
move.**

A bug in its range column was fixed on 2026-09-04 (it was 25% long whenever
the gimbal was tilted); it now prints whether the centre ray hit the wall or
the FLOOR.

### 4.4 Record for the DGX

```bash
./run_tank.sh --camera local --camera-record sessions
```

Writes the four wire parts VERBATIM plus the pose used and every clock named.
2 Hz by default, about 35 MB a minute. Read the size back off the `camera`
event in the drive log before leaving it running.

---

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

## 6. THE STATE, VERIFIED 2026-09-04

```
   tests/test_colour_fusion.py     96 checks, clean under -W error::RuntimeWarning
   tests/test_cloud_map.py         all checks passed
   verify_fixlists.py              188/188
   tests/test_web_console.py       all checks passed
   tests/test_frontend.py          all checks passed
```

**Not verified:** no D455 has ever produced a coloured voxel. The occlusion
test, the wire, the recording and the fusion are all measured against
synthetic scenes only. `tests/test_ray_extractor.py` fails 4 of 12 and has
done since before any of this work - it tests the retired v1 stack against
`C:/tank_rl`, and it is SKIPPED on the Jetson and the Mac where that path
does not exist.

---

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
