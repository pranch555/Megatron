# REALSENSE_PLAN.md - the depth camera, the gimbal, the inventory mission, and the live textured reconstruction

Written 2026-09-01. **NOTHING IN HERE IS BUILT.** This is a design and a build
order, not a record of work. No file in the repo was changed to write it.

Companion reading, in this order: `CLAUDE.md` sections 22 and 25 (why the
simulator and the robot disagreeing is this project's recurring fault), 21.4
and 22.12 (why nothing heavy goes on the control thread), and the header of
`cloud_map.py` (the template every part of this follows).

Two features are specified here and they share one architecture:

1. **The inventory mission.** The camera sweeps, finds a box, sets that box as
   the goal, the tank drives to it, the camera reads the QR code, and the item
   is logged and uploaded.
2. **The live textured reconstruction.** The LiDAR point cloud updated live,
   with real colour from the RGB camera fused onto it, so the console shows the
   room as a person would see it from where the tank is standing.

---

## 0. THE ONE RULE THAT SHAPES EVERYTHING

**None of this runs on the 50 Hz control thread.**

This project has measured that fault twice and it was the single worst driving
defect in its history both times:

- the planner at a median 99.7 ms per call, blocking AUTO for 67% of every
  autonomous second, with the motor board latched on its last command
  (CLAUDE.md 21.4, fixed in 22.12)
- the cloud fold at 7.3 ms, a third of a control period, before it was moved
  onto a daemon thread (`cloud_map.py` header)

`cloud_map.py` is the pattern to copy: `submit()` copies the array, wakes a
daemon thread and returns. Measured at 0.024 ms median, 0.12 ms worst.

The camera work is heavier than either of those, so it goes one step further
out: **its own process.**

---

## 1. SYSTEM SHAPE

```
  vision_node.py     separate process, own GPU work, own crash domain
      |
      |  RealSense D455:  depth + RGB (+ its IMU, unused for now)
      |  gimbal:          serial bus servos, angle FEEDBACK not just commands
      |  pose:            /Odometry, or the node's own state channel
      |
      +--> websocket client -> webserver.py -> CommandQueue
      |         -> {"cmd": "goto", "x": ..., "y": ...}
      |         THE SAME PATH THE BROWSER CONSOLE ALREADY USES
      |
      +--> colour sidecar -> CloudMap voxels gain RGB
      |
      +--> inventory.jsonl + SQLite + an upload queue

  control_node_v3.py   UNCHANGED. 50 Hz. Still owns the wheels and the ESTOP.
```

**The integration is one line of protocol, not a refactor.** `goto` is already
a first-class command at `control_node_v3.py:1177`, and `tank_api.CommandQueue`
(line 353) is thread-safe and drained on the control loop's own terms.

Three properties fall out of that, and all three are the reason to do it this
way:

- a crash in the vision process **stops the mission and cannot stop the tank**
- the vision process can be restarted mid-drive
- every mission command is already visible in the drive log and on the console,
  because it travels the operator's own path

---

## 2. PART A: FIND A BOX, DRIVE TO IT, READ THE QR, LOG IT

### 2.1 Frames, which is where this will silently break

Four of this project's ten silent killers were frame errors (CLAUDE.md 11.3
defects 1, 3 and 4, and 19.4). The gimbal adds **two moving joints** to a chain
that until now had none:

```
  camera optical -> camera body -> TILT joint -> PAN joint -> gimbal base
                 -> chassis (rotation centre) -> odom (LEVELLED, floor at z=0)
```

Four rules, each of which has already been broken once on this robot:

- **Everything lands in the levelled odom frame**, the one `floor_plane.py`
  fits every scan. Not raw odom, not camera frame. 19.4 defect 2 mixed a raw
  odom position with a levelled cloud and produced plausible garbage.
- **FAST-LIO publishes the SENSOR pose, not the chassis.**
  `control_node_v2.py:186` subtracts `SENSOR_FORWARD_OFFSET_M` to reach the
  chassis. 19.4 defect 1 added it instead, in a tool written to hunt exactly
  this class of bug.
- **The two servo angles are MEASUREMENTS with latency, not constants.** Read
  them back, timestamp them, and interpolate to each frame's capture time. A
  commanded angle is not an angle. That is 17.3's `obs[13]/[14]` fault - the
  policy's yaw rate was a model of its own command - arriving in a new place.
- **Calibrate the extrinsics against the LiDAR, not against a tape.** Put a
  board where both sensors see it and solve for the transform. Then repeat at
  five or six pan/tilt pairs to recover the joint axes and the servo zero
  offsets. **One pose gives a transform that is right at that pose and wrong
  everywhere else**, and it will look correct in the one photo you check.

### 2.2 The gimbal

The unit is Waveshare's 360 degree 2-axis pan-tilt on the General Driver Board
for Robots: an ESP32 board taking JSON over USB serial, driving ST3215-class
serial bus servos that report position. Its own built-in camera is not used.

Bench it before trusting a single angle:

- command 30 / 60 / 90 / 180 degrees and **read the angle back**. Record
  commanded vs actual at six positions, approached from BOTH directions so
  backlash shows up as a gap rather than as noise.
- measure the **feedback rate** and the **command-to-motion latency**. That one
  number decides whether frames captured while the gimbal is moving can be
  coloured at all, or only frames captured while it is parked.
- measure the settle time after a large slew.

> **The rule, and this project has paid for it four times (15.9 killed three
> hypotheses, 16.7 a fourth): a log tells you SOMETHING is wrong, a bench
> measurement tells you WHAT. Budget the ten minutes.**

**The mount matters more than the servo.** The LiDAR bracket came loose twice
in two days (CLAUDE.md 19.5b and 20.14) and 3.78 degrees of residual displaced
a point at 3 m by 19.8 cm. A gimbal is a mount with a motor in it and it has a
zero offset that WILL drift. Threadlock it, and add a startup check that
compares a known landmark's LiDAR position against its camera position, so a
drifted extrinsic fails loudly instead of colouring the room slightly wrong
forever.

**The gimbal's real prize, and it is bigger than it looks:** it decouples
"where the tank points" from "where the camera looks". That sidesteps the
arrival-facing disagreement in CLAUDE.md 25.8 entirely, because the tank does
not need to arrive facing the box. The camera can turn.

### 2.3 Detecting a box

Two stages, because the two jobs have different requirements:

| | at range, 1 to 4 m | up close, 0.3 to 0.6 m |
|---|---|---|
| job | "there is a box, roughly there" | "this is the code, here is the payload" |
| sensor | RGB detector + depth for the 3-D fix | RGB only, full resolution |
| method | YOLOv8n via TensorRT on the Orin GPU, or a depth-only plane/box fit | `pyzbar` or OpenCV `QRCodeDetector` |

**Do the arithmetic before committing.** The D455 RGB at 1280x800 over roughly
70 degrees horizontal is about 18 px per degree, so a 5 cm QR code subtends:

```
   at 1.0 m    2.9 deg    about 52 px    21 modules -> 2.5 px/module   MARGINAL
   at 2.0 m    1.4 deg    about 26 px                  1.2 px/module   NO
   at 0.5 m    5.7 deg    about 104 px                 5.0 px/module   FINE
```

A QR decoder wants 2 to 3 px per module. **So decoding is marginal at 1 m and
reliable inside about 0.6 m**, which is the whole reason the approach step
exists and the whole reason detection and decoding are separate stages.

**Worth considering, and it is not a redesign:** ArUco or AprilTag markers
detect reliably and give full 6-DoF pose at 3 to 4 m, where a QR code is a
smudge. If a small tag can go beside the QR, the range half of this problem
disappears and the QR only ever has to be read at 0.4 m. If the QR must do both
jobs, expect the range half to be the fragile part and budget accordingly.

Whichever detector is used, **the output is a 3-D point in odom plus a
covariance**, taken from the median of the depth pixels inside the detection.
Not the RGB bounding-box centre, which is a direction and not a position.

### 2.4 Setting the goal - the STANDOFF, not the box

Pure geometry, and it is easy to get wrong in a way that deadlocks the tank:

- **The goal must not be the box.** The box is an obstacle in `world_map.py`,
  so routing to its centre means the wavefront refuses. And if it does not
  refuse, the safety layer strips the forward command at `stop_distance` 0.30 m
  from the sensor and keeps the pivot, and **a pivot cannot change the distance
  to the thing in front of it**. CLAUDE.md 22.12 measured that exact deadlock:
  inside 0.35 m the tank drove on 14% of steps at +0.022 m/s while commanding
  1.28 rad/s of yaw.
- **Goal = box centre, pulled back along the box-to-tank line** by

  ```
  standoff = stop_distance (0.30, from the SENSOR)
           + arrival_radius (0.25)
           + margin
           = about 0.6 to 0.7 m
  ```

  Let the gimbal and a short final visual servo close the rest. The camera does
  not need the chassis to be at the box.
- **Re-fix the goal as it approaches.** FAST-LIO drifts, so a box fixed at t=0
  and driven to at t=30 s is not where you left it in odom. Re-issue `goto`
  every 1 to 2 s from the newest detection while the box stays in view. That
  converts an open-loop dead reckon into a closed loop and it costs nothing.
- **Respect the mode arbiter.** If the operator takes MANUAL or hits ESTOP, the
  mission SUSPENDS. It does not queue commands to replay later.
- Respect the `Geofence` in `tank_api.py`. A detection outside it is not a
  goal.

### 2.5 Read, log, upload

At the standoff: park, gimbal micro-sweep over a few tilt and pan steps, and
decode on every frame until N consecutive agreeing reads or a timeout.

Log a record that can be **audited later**, because a wrong read that cannot be
reviewed is worse than a missing one:

```
  payload, decode confidence, n_agreeing_reads
  box pose in odom + covariance
  tank pose at read time
  timestamp - WALL and the node's own clock, both, each NAMED
  gimbal pan/tilt at read time
  the RGB crop as a JPEG
```

> **Name the clock in every timestamp field.** CLAUDE.md 15.4 and 20.23 are the
> same bug twice: two clocks that get compared have to be the same clock, and
> nothing in the type system says which clock a float came from.

**Offline first.** Write JSONL plus SQLite locally and upload from a queue with
retry and backoff. The Jetson will not always have network, and a mission that
blocks on an HTTP POST is a mission that stalls. Dedupe by payload so a second
sighting updates a record rather than duplicating it.

### 2.6 The mission state machine

```
  SEARCH     gimbal sweeps; tank stationary, or EXPLORE if the room is unmapped
  CANDIDATE  box detected, 3-D fix taken, not already in the visited set
  APPROACH   goto standoff; gimbal tracks the box; re-fix every 1-2 s
  ALIGN      parked; fine pan/tilt to centre the code
  READ       decode until N agreeing reads or timeout
  LOG        write record, enqueue upload, mark this box visited
  -> SEARCH
```

Every state needs a **timeout and a give-up path**, and the visited set must be
keyed by odom position as well as payload, or an unreadable box becomes an
infinite loop.

**Reuse `stall_watch.py` unchanged for APPROACH.** It already fired correctly
on hardware and the escape worked (CLAUDE.md 23.3), and it watches the geodesic
rather than speed, position or contact - which is the only signal that catches
a wedge that is still moving. The measured wedge in 20.22 was moving, turning
1103 degrees, and `blocked` was firing: a speed test, a yaw test and a contact
test all said "fine".

---

## 3. PART B: THE LIVE TEXTURED RECONSTRUCTION

### 3.1 FIRST find out why the cloud looks frozen. Do not start by rewriting it.

The pipeline is far more complete than "it does not update live" suggests:

- `cloud_map.py` folds each scan on a daemon thread, voxelised at 4 cm
- `webserver.py:79` ships it at `MAP_HZ` 2.0 as an **append-only delta**, with
  an (epoch, count) cursor so a client that joins late pays for the room once
- `web/app.js:2229` draws from a `requestAnimationFrame` loop, uploading
  incrementally with `bufferSubData`

That is a live design, so something specific is broken, and the four candidates
want four different fixes:

1. **The producer is not producing.** `--no-cloud` is set, or
   `src.take_cloud()` returns `None`. **Tell:** the `cloudm` stage in the `tms`
   table reads 0.0 on every step.
2. **The delta arrives and is never uploaded.** `glUploadCloud`
   (`web/app.js:663`) returns early when GL is not initialised, and the
   protocol is append-only, so the client's cursor advances anyway and **those
   voxels are never resent**. If the Cloud view was closed while the room
   filled in, opening it later shows a partial room that then never repairs.
   **Tell:** the `cloud-count` panel's `n` climbs while nothing new draws.
3. **It IS updating, and it looks static because nothing ever decays.**
   `MIN_HITS` 2, no decay, `MAX_VOXELS` 400 000. A room settles and stops
   growing BY DESIGN, and a box that is moved smears in both places forever.
   **Tell:** `n` is flat and the room is complete.
4. **`MAP_HZ` gates it.** Exactly as in CLAUDE.md 17.9, where a commit that
   raised the console map redraw rate never took effect because `MAP_HZ` in
   `webserver.py` was the real gate and the node never passed its own value.

**Read the panel counters before touching any code:** `n`, `over`, the epoch,
against `cloudm` in the `tms` table. One glance separates all four. This
project has lost days to fixing the wrong one of these (20.1b logged three such
defects in one tool, 21.6 two more).

**Then make a deliberate decision about candidate 3.** A reconstruction meant
to look like the room **wants a per-voxel last-seen timestamp and a fade**, so
a box that moves does not leave a ghost. That changes the wire format and the
renderer, and it is worth doing BEFORE colour is added rather than after.

### 3.2 Colouring the LiDAR cloud - the 80% version, and the one to build first

Keep the **LiDAR as the geometry** and use the camera only for **colour**. The
L2 is metrically better than D455 stereo depth past about 2 m, and this
preserves the accurate-measurements half of the requirement while delivering
most of the perceived effect.

Per voxel, per camera frame:

1. transform the voxel centre into the camera frame **at that frame's capture
   time**, using the interpolated pose and the interpolated gimbal angles
2. project with the RealSense intrinsics; reject anything outside the image
3. **occlusion test:** compare the projected range against the D455 depth at
   that pixel. If the camera says something is nearer by more than a tolerance,
   the voxel is hidden, so skip it.
4. accumulate a **running mean RGB with a hit count**, so one bad glance cannot
   overwrite a well-seen voxel

**Step 3 is not optional.** Skipping it paints the near wall's colour onto the
box behind it, and it is the single biggest source of ugly artifacts in every
system of this shape. The LiDAR sits at 0.255 m and the camera rides above it
on the gimbal, so the two viewpoints genuinely differ and occlusion is real
rather than theoretical.

**Wire format:** `vox16` becomes `vox16c`, +3 bytes per voxel. **Keep both
encodings.** An old client should degrade to grey, not break - the same
discipline that keeps `tank_runtime_v2.py` untouched beside v3. The existing
WebGL point renderer takes per-point colour as one extra vertex attribute.

**Cost:** one projection and one lookup per voxel per frame, vectorised in
numpy, on a thread that already exists, bounded by only colouring voxels inside
the current camera frustum.

### 3.3 The upgrade, when a coloured cloud is not enough

A coloured point cloud reads as a room. A SURFACE reads as being there.

- **nvblox** is NVIDIA's own colour TSDF, it runs on Jetson, and it integrates
  depth plus colour and meshes live. It is the right tool for the surface
  version, and it is a real dependency and a real ROS 2 node, so it is step 2.
- Feed it the **RealSense depth** for surface detail, and keep the LiDAR map as
  the metric reference and as the thing that steers. **Do not let a TSDF mesh
  become an input to anything that drives.**
- Rule out Gaussian splatting and NeRF for live work on an Orin Nano.

### 3.4 Scan strategy, for both versions

Colour opportunistically while driving, and take a proper **keyframe sweep when
parked** - which the mission already does at every box.

The reason is measured: FAST-LIO reads 7.2 to 7.8 cm SHORT while the tank
accelerates and unwinds that lag after it stops (CLAUDE.md 16.1). So parked
frames are the ones with trustworthy extrinsics. **Weight them higher**, and do
not be surprised when a wall coloured during a hard turn is smeared by a few
centimetres.

---

## 4. BUILD ORDER, WITH A GATE AT EACH RUNG

This project keeps a bench ladder because every stage below can produce
plausible output while being completely wrong.

| # | step | the gate that proves it |
|---|---|---|
| 0 | D455 on USB3, streaming | `rs-enumerate-devices`; frame rate held for 10 minutes; CPU cost measured; and the control loop's `tms` table UNCHANGED |
| 1 | gimbal on serial, angles commanded | commanded vs READ-BACK angle at 6 positions, both directions; latency, settle time and backlash measured |
| 2 | extrinsics camera -> gimbal -> chassis | a board seen by both LiDAR and camera agrees to under 2 cm at FIVE pan/tilt pairs, not one |
| 3 | static colourisation, tank parked | **look at it.** Walls the right colour, edges not smeared, no colour bleeding past occluding edges |
| 4 | live colourisation while driving | a driving-coloured region compared against the parked sweep of the same region |
| 5 | detection, OFFLINE on recordings first | precision and recall on a recorded bag, before it is ever allowed to set a goal |
| 6 | goal setting via `goto` | tank drives to the standoff and STOPS there, operator supervising with a hand on ESTOP |
| 7 | QR decode + inventory | decode rate vs distance, measured; plus a deliberately unreadable box that must TIME OUT rather than loop |

**Steps 0 to 3 need no tank motion at all, and most of the risk lives there.**

On step 3, the rule from CLAUDE.md 19.3 applies exactly: three instrumented
tests in a row disagreed with the operator about the near field, and the tool
that got the answer on its first clean run had **no test, no verdict and no
threshold** - it printed a histogram and a human looked at it. A colour
calibration is the same shape. Render it and look.

---

## 5. WHAT WILL BITE YOU

- **The gimbal mount will loosen.** It happened twice to a STATIC bracket
  (19.5b, 20.14). Threadlock plus a startup extrinsic check, not one or the
  other.
- **Clock skew between camera, servo feedback and odom.** Three streams, three
  arrival times. 15.4 and 20.23 are both this bug.
- **Power.** The D455 draws serious current over USB and the servos want their
  own rail. The I2C motor harness is already suspected of intermittent contact
  (16.4, 16.12c). Separate supply, shared ground only.
- **Occlusion artifacts** in the colour pass, if the depth-consistency test is
  skipped.
- **Odom drift between detection and arrival.** Re-fix, do not dead-reckon.
- **Append-only smear**, if colour is added before decay.
- **A vision process that thinks it is in charge.** The operator and the safety
  layer outrank it, always.

Any new top-level script must say `/mnt/ssd/Megatron` and
`/mnt/ssd/tank_venv/bin/python` in its docstring. `verify_fixlists` check 20.19
parses every top-level script's docstring and fails on the retired
`simTankJetson` and `.venv` tokens - thirteen scripts were sending people to a
dead tree before that check existed (CLAUDE.md 20.26).

---

## 6. THE BOUNDARY, STATED OUT LOUD

**The camera does not feed the policy.** Not the rays, not the 258-dim
observation, not the occupancy grid the wavefront routes on. Display and
mission only - exactly the boundary `cloud_map.py` already draws for the LiDAR
cloud in its own header.

It is genuinely tempting. The D455 would fill the 157.5 degree rear blind arc
and would see the 33 to 70 mm obstacle class that is unsensed with the low
channel off (CLAUDE.md 22.6). But **the entire content of sections 22 and 25 is
what happens when the simulator and the robot disagree about what the policy is
shown.** Adding a camera channel means a new observation contract, a new sim
model, both gates re-run, and a retrain.

Worth doing one day, on purpose. Never as a side effect of an inventory
feature.

---

## 7. DECISIONS PRANAV HAS TO MAKE BEFORE ANY OF THIS IS BUILT

1. **QR only, or a tag beside it?** ArUco or AprilTag at 3 to 4 m makes the
   detection half trivial and robust; QR-only makes it the fragile half. This
   changes what step 5 is.
2. **Does the cloud fade?** A live reconstruction with no decay ghosts every
   moved object. Deciding this before colour is added is far cheaper than
   after, because it changes the wire format.
3. **Coloured points now, or hold out for a meshed surface?** Coloured points
   is a small change to a working pipeline. nvblox is a new ROS 2 dependency
   and a much bigger step.
4. **Where does the inventory upload TO?** That decides the record schema and
   the retry policy, and it is the one piece of this with an external
   dependency.

---

## 8. VERIFIED, AND WHAT IS NOT

**Verified on this machine (2026-09-01):** the integration seams named above
exist and are what this plan claims - `goto` at `control_node_v3.py:1177`,
`CommandQueue` at `tank_api.py:353`, `CloudMap.submit()` off-thread with the
`cloudm` stage timed at `control_node_v3.py:509`, `MAP_HZ` 2.0 at
`webserver.py:79`, the append-only `vox16` cursor, and the incremental GL
upload at `web/app.js:663`.

**NOT verified, and it is everything else:** no camera has been connected, no
gimbal has been connected, no measurement in section 2.3's pixel table has been
confirmed against a real D455, and the four candidate causes in section 3.1 are
CANDIDATES. The panel counters have not been read.

> **Nothing in this document has been built or measured on hardware. Read
> section 3.1 before "fixing" the cloud, and take the bench measurements in
> section 4 before trusting a single number in section 2.**
