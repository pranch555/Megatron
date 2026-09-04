# REALSENSE_PLAN.md - the depth camera, the gimbal, the inventory mission, and the live textured reconstruction

Written 2026-09-01, **EXTENDED 2026-09-03 - see PART TWO from section 9.**

**ONE PART OF IT IS NOW BUILT: step 5c, `box_inspect.py`, section 17.**
Everything else is still design and a build order rather than a record of
work. The 2026-09-01 text said NOTHING IN HERE IS BUILT and that sentence
stopped being true on 2026-09-03; it is corrected here rather than left to be
read as authoritative, which is this project's most expensive recurring
failure.

> **PART TWO CORRECTS TWO THINGS BELOW.** Section 2.3's QR pixel table is
> optimistic by 1.62x (it is a D435 focal length, not a D455 one) - read 10.3
> before quoting it. Section 6's "the camera does not feed the policy" is
> SUPERSEDED on instruction - read 13, which prices it in three rungs.
> Sections 9 to 15 add: boxes at every height, 1-to-5-side inspection, the DGX
> question, and the camera-in-the-loop retrain.
>
> **SECTION 16 SUPERSEDES SECTION 1's SYSTEM SHAPE.** The camera and gimbal are
> on a RASPBERRY PI wired to the Jetson over Ethernet, so the vision work is on
> a second MACHINE. 16.1 is the constraint that follows and it is hard: raw
> RGB-D is 117 MB/s and does not fit on a gigabit link, so the Pi ships RESULTS
> and never frames. 16.5 records the decisions taken 2026-09-03.
>
> **SECTION 17 IS THE FIRST PART OF THIS PLAN THAT IS BUILT** - `box_inspect.py`,
> build-order step 5c, 62 checks green with no hardware attached. 17.1 records
> the yaw-fit defect that building it exposed, which was 31 to 90 degrees wrong
> on every partial view and would otherwise have shipped.
>
> **SECTION 18 IS THE CURRENT DECISION RECORD.** The IMU is out and the mount is
> mechanically fixed; the DGX is for OFFLINE reconstruction only; the camera
> being high is what makes a rear view work at all, and 0.50 to 0.60 m is the
> height to aim for; a gimbal SWEEP beats pointing dead astern, for a geometric
> reason. 18.5 sets the order of work: colour cloud first.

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

> **SUPERSEDED BY SECTION 16.** This diagram puts `vision_node.py` in a second
> PROCESS on the Jetson. It is a second MACHINE - a Raspberry Pi over Ethernet.
> Everything below about `goto`, the CommandQueue and the three properties
> still holds and is strengthened; the placement does not. Read 16 first.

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

**Do the arithmetic before committing.**

> **THIS TABLE IS WRONG AND 10.3 REPLACES IT.** The 70 degrees below is a D435
> field of view; the D455 is the wide model at about 90 degrees, so the focal
> length is 640 px and not the 1040 px these numbers imply. Every figure here
> is optimistic by 1.62x, and the real reliable-decode range for a 5 cm code is
> **0.76 m**, not the 1.2 m this implies. Left in place so the correction reads
> straight.

The D455 RGB at 1280x800 over roughly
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

> **BUILT 2026-09-04, in `colour_fusion.py`. See CLAUDE.md section 27.** The
> four steps below are implemented in that order, step 3 included, and the
> occlusion test is measured on a synthetic wall-behind-box scene at 441
> shadowed voxels refused out of 441. One change from the text below: the
> fusion runs on the JETSON, not the Pi, because 16.1's bandwidth premise was
> superseded - so the "per voxel, per camera frame" loop is where this section
> put it after all.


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

> **SUPERSEDED 2026-09-03, ON INSTRUCTION. READ SECTION 13.** This section's
> own closing sentence names the condition - "worth doing one day, on purpose"
> - and Pranav has now asked for it on purpose. Everything below is still the
> right WARNING and section 13 quotes it; it is no longer the decision. Note
> 13.0: 63 of the 258 dims are already a dead constant, so the cheap version of
> this is a REFILL of an existing channel rather than a new contract.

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

---

# PART TWO - THE 2026-09-03 SCOPE, AND WHAT IT CHANGES

Everything above was written 2026-09-01. Sections 9 to 15 are added
2026-09-03 after Pranav set out the phase in full. **Still nothing built, and
still no camera or gimbal connected** - a grep for realsense, gimbal or servo
over every .py, .js and .sh in this repo returns NOTHING.

Two things above are now CORRECTED rather than extended, and both are marked in
place below. Read 10.3 before trusting section 2.3's pixel table.

---

## 9. WHAT THE ASK ADDED

| ask | covered above? | where it is answered |
|---|---|---|
| colour the LiDAR cloud from the D455, render it textured | yes, section 3 | 10 refines it; 10.2 answers "sync them with the IMU" |
| gimbal finds boxes **at every height** - floor, desk, table top | NO | 11.1, 11.2 |
| **inspect 1 to 5 sides**, drive to the side the code is on | NO | 11.3 to 11.6 |
| offload the cloud map to the DGX Spark | NO | 12, and the recommendation is **do not** |
| **train a policy that drives on the camera** | ruled OUT by section 6 | 13, and section 6 is now superseded on instruction |

Section 6 said the camera does not feed the policy, and closed with "worth
doing one day, on purpose. Never as a side effect of an inventory feature."
Pranav has now asked for it on purpose. **That reverses the boundary
deliberately, which is exactly the condition section 6 named**, so it is in
scope. Section 13 prices it and proposes doing it in three rungs, only the
third of which is the expensive one.

---

## 10. PART A REFINED - COLOUR, AND THE SYNC QUESTION

### 10.1 The renderer change is small, and it was checked

`drawCloudGL` (`web/app.js:704`) binds ONE buffer and ONE attribute:

```
   gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0)     app.js:723
```

and the colour you currently see is computed IN THE SHADER from height
(`uZLo`, `uZSpan`, `uFlat`). So adding real colour is:

- a second buffer and attribute (3 bytes per voxel, `UNSIGNED_BYTE`,
  normalised), uploaded by the same `bufferSubData` path at `app.js:671`
- a `uTrueColour` uniform that MIXES height-coding with real colour

**Ship the mix as a slider, not a switch.** Height-coding is diagnostically
useful and true colour is pretty, and a voxel that has never been seen by the
camera has no colour at all. A slider makes the uncoloured fraction visible
instead of rendering it black and looking like a hole.

Wire format `vox16` becomes `vox16c`, +3 bytes per voxel. **Keep both**, as
section 3.2 already says: `cloud_map.MAX_PER_FRAME` 24 000 at 6 bytes is
144 kB/s and goes to 216 kB/s coloured, which is still nothing, but an old
client must degrade to grey rather than break. `tests/test_frontend.py` already
runs the real `app.js` under node and `tests/test_cloud_map.py` already pins
the decoder, so both sides of the new encoding have a home to be tested in.

### 10.2 "SYNC THEM WITH THE IMU" - the IMU is the wrong instrument, and this project has already paid for that mistake

Pranav asked whether the two sensors should be synced or calibrated using the
IMU. There are TWO separate problems hiding under one word, they need
different tools, and the IMU solves NEITHER of them:

```
  EXTRINSICS  a fixed 6-DoF transform, camera to LiDAR
              3 rotations + 3 translations = 6 unknowns
              an IMU gives you 2 of them: pitch and roll, off gravity.
              It gives you NOTHING about yaw and nothing about the three
              translations.

  TIME SYNC   two async streams with different arrival times
              an IMU is a third async stream. It does not align the other two.
```

**The yaw half is not a theoretical gap, it is CLAUDE.md 11.3 defect 4
verbatim:**

> "The LiDAR is mounted -5.33 deg off the tank's forward axis. **Gravity gives
> pitch and roll but nothing about yaw**, so this survived every other
> calibration. It rotates the entire 16-ray fan off the chassis centreline."

That defect took months and a dedicated tool (`measure_yaw_align.py`) to find,
on a mount with NO moving joints. Using gravity to align a camera on a two-axis
gimbal would reproduce it with two extra degrees of freedom to hide in.

**So do this instead:**

- **Extrinsics: solve against a TARGET both sensors can see.** A board with a
  known pattern, placed where the LiDAR gets returns off it and the camera sees
  the pattern. Solve the transform. Section 2.1 already says this and its
  warning is the important half: **repeat it at five or six pan/tilt pairs.**
  One pose gives a transform that is right at that pose and wrong everywhere
  else, and it looks correct in the one photo you check.
- **Time: interpolate on timestamps, do not assume simultaneity.** Every frame
  carries a capture time; the pose ring and the servo feedback are sampled to
  THAT time, not to arrival. CLAUDE.md 15.8's rule is the one to keep on the
  wall here: *"a rate is only as good as the clock under it. dt from message
  ARRIVAL is not dt from measurement, and dividing by it turns scheduling
  jitter into physics."*

### 10.2b The one honest job for the D455's IMU: a DRIFT ALARM

There IS a good use for it, and it is a check rather than a calibration.

The camera's IMU measures gravity. `floor_plane.py` already fits the floor
plane from the LiDAR cloud every scan, which is also a gravity reference. Those
two must agree, and the residual between them, corrected for the read-back
gimbal angles, is **a live measurement of whether the gimbal mount has moved.**

That matters because the mount WILL move. It is the only failure in this
project's history that has recurred three times:

```
   CLAUDE.md 12.2    mount tilt drifted 29.719 -> 32.754-33.87 deg, unnoticed
   CLAUDE.md 19.5b   it was A LOOSE SCREW. tightened -> back to 29.498 deg
   CLAUDE.md 20.14   loose AGAIN the next day, 28.929 deg, floor residual 1.82
```

and 3.78 deg of residual displaces a point at 3 m by **19.8 cm**. A gimbal is a
mount with two motors in it. Wire that comparison into startup and into a
periodic check, fail loudly, and it is the single cheapest defence in this
whole document.

### 10.3 CORRECTION TO SECTION 2.3 - the QR table is optimistic by 1.62x

Section 2.3's table says a 5 cm code is "about 52 px at 1.0 m". Working
backwards, 52 px for a 5 cm target at 1 m implies a focal length of
**1040 px**, which is a horizontal field of view of about 63 degrees. That is a
**D435**. The D455 is the wide-FOV model, about 90 degrees, and at 1280 px wide
that is:

```
   f_x = (1280/2) / tan(90/2) = 640 px           not 1040
```

Recomputed, px_across = f_x * size / range:

```
    size     0.4 m   0.6 m   1.0 m   1.5 m   2.0 m
     5 cm      80      53      32      21      16
     8 cm     128      85      51      34      26
    10 cm     160     107      64      43      32
    15 cm     240     160      96      64      48
```

A QR version 1 is 21 modules and a decoder wants 2 to 3 px per module, so about
42 px across the symbol as the floor. Maximum reliable decode range:

```
    5 cm QR   ->   0.76 m        <- section 2.3 implied about 1.2 m
    8 cm QR   ->   1.22 m
   10 cm QR   ->   1.52 m
   15 cm QR   ->   2.29 m
```

**THE CHEAPEST FIX IN THIS ENTIRE PROJECT IS PRINTING BIGGER CODES.** The
standoff is 0.60 to 0.70 m (11.4). A 5 cm code puts the decode range at 0.76 m,
which is 6 to 16 cm of margin over the standoff, and section 2.3's warning
about the range half being fragile becomes a warning about the CLOSE half being
fragile too. A 10 cm code puts it at 1.52 m, which is more than double the
standoff and turns a marginal operation into a comfortable one.

If the boxes are too small for a 10 cm code, that is the argument for the
ArUco or AprilTag companion in section 2.3, and it is worth answering before
anything is built.

> **These numbers are ARITHMETIC, not measurement.** f_x comes from a spec
> sheet. Bench step 0 must print the intrinsics the camera actually reports and
> re-run this table, then decode a real code at 0.4, 0.6, 0.8, 1.0 and 1.5 m
> and record the rate at each. CLAUDE.md 13.6b's rule applies: write the
> derivation next to the number so it can be CHECKED rather than trusted.

### 10.4 One more thing the D455 cannot do, and it bounds section 13

The D455 has a 95 mm stereo baseline and a minimum depth of roughly **0.52 m**
(spec; confirm at bench step 0). It is a mid-range sensor.

That is fine for colouring a room and fine for the standoff. It means the
camera **cannot see the near field at all** - not the 0.143 to 0.36 m band
where the map's paint-versus-clear gap lives (CLAUDE.md 19.6b), and not the
33 to 70 mm obstacle class that is unsensed with the low channel off
(CLAUDE.md 22.6). Do not plan on the camera closing either of those. It helps
at 0.5 to 4 m, which is where the rear blind arc is, and that is where section
13 puts it.

---

## 11. PART B NEW - BOXES AT EVERY HEIGHT, AND 1 TO 5 SIDES

This is the genuinely new design work. Section 2 above assumed a box roughly at
tank height that gets approached once. Pranav's version has boxes on the floor,
on desks and on tables, with the code on an unknown face, and some faces
physically unreachable.

### 11.1 THE KEY INSIGHT: the gimbal makes height free

The whole driving stack is 2-D and it must stay that way. `world_map` is a
5 cm 2-D grid over the 0.07 to 0.35 m band, the wavefront routes in 2-D, the
policy reads a 2-D ray fan, and every one of those is a contract that section
22 and section 25 exist because somebody broke.

**None of that has to change, because the goal is always a 2-D floor point and
the gimbal supplies the third dimension.**

```
   goal        = the floor standoff point.   2-D. Ordinary `goto`.
   height      = gimbal TILT. Not the tank's problem at all.
```

Tilt needed to centre a target, camera about 0.35 m above the floor on the
gimbal (confirm on the bench), positive is up:

```
   target h    0.6 m    0.8 m    1.0 m    1.5 m     <- floor range to the box
      0.10 m   -22.6    -17.4    -14.0     -9.5     a box on the floor
      0.40 m    +4.8     +3.6     +2.9     +1.9     a low shelf
      0.75 m   +33.7    +26.6    +21.8    +14.9     a desk top
      0.90 m   +42.5    +34.5    +28.8    +20.1     a table top
      1.10 m   +51.3    +43.2    +36.9    +26.6     a high shelf
      1.50 m   +62.4    +55.2    +49.0    +37.5     the top of a bookcase
```

Two things fall out of that table and both are design constraints:

- **A tilt range of about -25 to +65 degrees covers floor to 1.5 m** at the
  standoff distances this mission uses. Measure the gimbal's actual limits at
  bench step 1 and check them against this table before assuming a height is
  reachable.
- **Standing further back makes a high target EASIER, not harder.** 1.5 m up
  needs 62 deg of tilt at 0.6 m and 37 deg at 1.5 m. So for a tall target the
  standoff should GROW, and since 10.3 says decoding wants to be CLOSE, those
  two pull in opposite directions. That trade is why the code size decision in
  10.3 matters: a 10 cm code decodes at 1.52 m and lets the tank stand back far
  enough to look up comfortably.

### 11.2 Detecting a box at 1.5 m up, when the map does not believe in it

`world_map` cannot represent a box on a table, and it should not learn to. But
`cloud_map` ALREADY represents it: it is 3-D, it keeps every height from -0.60
to +4.00 m, and its own header says why:

> "The two grids above deliberately throw away 90% of the cloud - the floor,
> the ceiling, **the top of every table** - because the policy has no use for
> it. That discarded majority is exactly what makes a room legible to a
> person, so this keeps it."

**So the box search runs against `cloud_map`, plus the camera. Not against
`world_map`.** That is a clean separation and it costs nothing: the layer that
already holds every height is the layer the mission reads, and the layer that
steers never learns about tables.

A box on a table also has a second useful property: the table legs ARE in the
0.07 to 0.35 m band, so the planner already knows not to drive through them,
and CLAUDE.md 12.5 records that driving under furniture is a requirement rather
than an accident. The tank parks beside the table and looks up. Nothing new.

### 11.3 A BOX IS A POSE AND SIX FACES, NOT A POINT

Section 2.3 says the detector's output is "a 3-D point in odom plus a
covariance". For multi-side inspection that is not enough. The output has to be
an **oriented box**:

```
   centre (x, y, z),  extents (l, w, h),  yaw,  covariance
```

**Yaw only, not a full 3-DoF rotation.** The floor is levelled to z = 0 every
scan and boxes sit flat on things. Fitting all three rotations from a partial
view of two faces is unstable and will produce a confidently tilted box; a
yaw-only fit is both more robust and physically right. Constrain it.

Then the six faces, of which:

- **the BOTTOM is never available.** Stated by Pranav, true by gravity.
- **the TOP is available only if the camera can look DOWN on it**, which needs
  `camera_height > box_top_height`. Camera at about 0.35 m means: a box on the
  FLOOR is top-readable only if it is shorter than about 0.30 m, and **anything
  on a desk or a table is never top-readable**, because its top is at 0.8 m or
  more and the camera is at 0.35 m. That is a hard physical limit, it matches
  Pranav's own example ("if the box is on the floor and its taller than the
  tank then it wont be able to scan the top side"), and the mission must record
  it as UNREACHABLE with a reason rather than retrying it.
- **the four SIDES** are available subject to the predicate below.

So the count is 1 to 5 exactly as Pranav said, and which ones is computed, not
assumed.

### 11.4 THE REACHABILITY PREDICATE - five tests, and each one has a story

A face is inspectable if a standoff viewpoint `p` exists such that ALL of:

```
   1  p = face_centre_xy + outward_normal_xy * STANDOFF
      STANDOFF = stop_distance 0.30 + arrival_radius 0.25 + margin
               = 0.60 to 0.70 m, FROM THE SENSOR

   2  p is inside the Geofence            tank_api.py:149
   3  p is free and REACHABLE             finite geodesic in the plan field
   4  the tilt to centre the face is inside the gimbal's measured limits
   5  the line of sight p to face is clear in cloud_map (3-D, every height)
```

Test 1 is the one that deadlocks the tank if it is skipped, and section 2.4
already has the measurement: route to the box centre and the safety layer
strips the forward command at `stop_distance` and keeps the pivot, and **a
pivot cannot change the distance to the thing in front of it.** CLAUDE.md 22.12
measured that exact state: inside 0.35 m the tank drove on 14% of steps at
+0.022 m/s while commanding 1.28 rad/s of yaw.

Test 3 is FREE and this is the nice part. `world_planner.build_route` already
floods a geodesic field from the goal over the whole map, and `wavefront.py`'s
own docstring argues the case: *"A\* gives one path from one start, a wavefront
gives the geodesic distance from EVERY cell."* Build ONE field and read the
distance at all five candidate viewpoints. Measured cost, CLAUDE.md 22.12:
**22.5 ms for the field, 0.14 ms per descent.** Five viewpoints cost one field.

Test 5 is what catches "the box is shoved against a wall", which is the common
real case and the one a purely 2-D test gets wrong.

### 11.5 THE TOUR - order by geodesic, stop on first decode

```
   1  fix the box, fit the oriented box, enumerate the 5 candidate faces
   2  run the predicate; keep the inspectable ones, LOG the rejects with the
      test that rejected them
   3  build ONE geodesic field from the tank's cell; read the distance at each
      surviving viewpoint; sort ascending
   4  visit nearest first: goto standoff -> ALIGN -> READ
   5  STOP on the first successful decode
   6  all faces exhausted -> log SEEN, UNREAD, with the per-face reasons
```

With the code on a uniformly random one of `k` reachable faces, the expected
number of faces visited is `(k+1)/2`, so **2.5 stops for a typical 4-sided
box**. Greedy nearest-first is not the optimal tour for 5 stops, but rebuilding
the field per leg costs 22.5 ms off the control thread and the differences over
one box are centimetres. Do not build a TSP solver for this.

**A cheap prior that halves the tour, and it is worth building in from the
start.** A QR code is DETECTABLE much further out than it is DECODABLE, because
detection keys on the three big finder squares rather than on the modules. From
10.3's table a 10 cm code is 32 px at 2 m, which is far too coarse to decode
and plenty to spot as a high-contrast quad. So: during SEARCH, run the
DETECTOR at range, and if a code-like quad is seen on a face, **that face goes
to the front of the tour.** That is the direct answer to Pranav's *"sometimes
the side the qr code is might be different so it should be able to find which
side its on"* - the tank does not guess and it does not brute-force blindly, it
LOOKS first and then confirms up close.

### 11.6 The state machine, extended

Section 2.6's machine gains the face loop:

```
  SEARCH      gimbal sweeps pan AND tilt; tank stationary or EXPLORE
  CANDIDATE   box detected; oriented fit; not already visited
  PLAN_FACES  predicate over 5 faces; geodesic ordering; detector prior
  APPROACH    goto face standoff; gimbal tracks; re-fix every 1-2 s
  ALIGN       parked; fine pan/tilt to centre the face
  READ        decode until N agreeing reads or timeout
              success -> LOG      failure -> next face, back to APPROACH
  EXHAUSTED   no faces left -> LOG as UNREAD with per-face reasons
  LOG         record + upload queue + mark visited
  -> SEARCH
```

Everything section 2 says still holds and is not repeated: every state needs a
timeout and a give-up path; the visited set is keyed by odom position as well
as payload; `stall_watch.py` is reused unchanged for APPROACH and has already
fired correctly on hardware (CLAUDE.md 23.3); MANUAL or ESTOP SUSPENDS the
mission rather than queueing commands to replay.

One addition. **The per-face rejection reasons are the most valuable thing this
machine produces**, and they are cheap. "Box at (2.1, 0.4, 0.78), 4 faces, west
face rejected: no free standoff cell; top face rejected: box top 0.94 m above
camera 0.35 m; north and east read, no code found; south face unreachable,
geodesic infinite" is a record a person can act on. A bare "UNREAD" is not.

---

## 12. THE DGX SPARK - do not offload the cloud map, and here is the arithmetic

Pranav asked about moving cloud map creation to the DGX Spark to free the
Jetson. **The measurement says the Jetson is not short of compute, and this
particular offload buys almost nothing while adding a network dependency to the
console.**

```
   cloud fold, 20 000 points, vectorised     2 to 3 ms per scan
                                             cloud_map.py header
   at the 10 Hz scan rate                    20 to 30 ms per second
                                             = 2 to 3% of ONE core
   cores available                           6
   submit() cost ON the control thread       0.024 ms median, 0.12 ms worst
                                             (it is already a daemon thread)
   whole deployed pipeline, CLAUDE.md 12.5   5.4% of one core
```

So the thing being offloaded is **about 3% of one core out of six**, and it is
already off the control thread at a measured cost of 24 microseconds. Against
that, offloading it costs: 20 000 points x 12 bytes x 10 Hz = 2.4 MB/s on the
wire, a serialisation and deserialisation nobody pays today, and - the real
cost - **the console's map stops working when the DGX is not reachable**, which
turns a self-contained robot into a two-machine system for a feature whose
entire job is to be looked at.

> **The rule: measure the load before moving it. CLAUDE.md 12.5 says compute
> has never been the constraint on this project, and it still is not. Moving
> 3% of a core across a network is not an optimisation, it is a new failure
> mode with a rounding error attached.**

### 12.1 What the DGX IS worth using for

The instinct is right, the target is wrong. The Jetson's new load is the
CAMERA, not the map: a D455 at 1280x800x30 RGB plus 848x480x30 depth, plus a
detector, is genuinely more work than everything the robot does today put
together. Put on the DGX:

- **Training.** It already runs this repo's suites (CLAUDE.md 25.7 records
  `verify_fixlists` at 153 of 154 on the DGX, 2026-08-30) and section 13's
  retrain is a real GPU job.
- **Detector training**, and evaluating precision and recall on recorded bags,
  which is build-order step 5 and must happen offline before a detection is
  ever allowed to set a goal.
- **Offline reconstruction.** nvblox or any meshing pass over a recorded
  session, producing the pretty artefact, without the live pipeline having to
  carry it. This is the real prize and it is the version of "make the map look
  nicer" that has no latency budget at all.
- **The inventory backend**, if the upload target is otherwise undecided
  (section 7 decision 4).

Keep on the Jetson: the LiDAR, FAST-LIO, the occupancy grid, the planner, the
policy, the safety layer, the cloud map, and the live colour fusion. Everything
with a latency budget or a safety role stays where the wheels are.

---

## 13. THE CAMERA IN THE DRIVING LOOP - section 6 reversed, priced in three rungs

Pranav: *"I have to train a new model for the tank where it can use the intel
cam to look around to drive. It will be especially helpful when the tank is
boxed in and has to drive out of a small area. Since the gimbal can rotate in
any direction the tank will have eyes everywhere."*

The goal is right and the boxed-in case is the best possible motivating
example. But section 6's warning is not superstition, it is the last two
sections of CLAUDE.md:

> the entire content of sections 22 and 25 is what happens when the simulator
> and the robot disagree about what the policy is shown

Section 22 was **fifty observation dimensions that were a constant in training
and a permanent hazard field on the robot**, and it cost the project two weeks
of misdiagnosed overturning. A camera channel is exactly that shape of change.

So: three rungs, and the first one needs no retrain at all.

### 13.0 A FINDING THAT CHANGES THE ECONOMICS: 63 of the 258 dims are already dead

Read out of the code, not remembered:

```
   tank_runtime_v3.py:138    self.low_n = np.ones(N_ALL, dtype=np.float32)
   tank_runtime_v3.py:159    ...only overwritten `if low_m is not None`
   ray_extractor_v2.py:214   LOW_ENABLED_DEFAULT = False
   sim/tank_spec_sim.py:438  LOW_CHANNEL_ENABLED = False
```

With the low channel off - which is correct and stays off, section 22 - `low_m`
is never passed, so `low_n` stays `ones` forever. The low channel occupies
`N_ALL` = 50 fan + 13 rear = **63 dims, and every one of them is the constant
1.0 on both sides.**

```
   OBS_DIM = 19 + 4*50 + 3*13 = 258
   dead low-channel dims             63    24.4% of the vector
   rear range + validity dims        26    mostly INVALID on the robot
```

**A quarter of the observation carries zero information, and it is a channel
that already means "how near is the nearest thing at this bearing, normalised
by 1.5 m".** A gimbal-mounted depth camera produces exactly that quantity. The
network shape does not change, `OBS_DIM` does not change, no wire format
changes, `test_runtime_v3`'s parity contract still applies unmodified.

That is the difference between "add a camera channel" as a new contract and as
a REFILL of an existing one, and it is worth a great deal.

### 13.1 RUNG 0 - no retrain, and it is the highest value per hour in this document

**Point the gimbal backwards during an escape.**

CLAUDE.md 20.22, on why the stall escape is as timid as it is:

> "The escape is deliberately timid, and the constraint that makes it so is
> worth knowing: **`safety.py` guards the FORWARD arc only, and the sensor is
> blind over 157.5 deg behind.** A reverse is therefore unguarded by the safety
> layer AND unobserved."

which is why the numbers in `stall_watch.py` are what they are:

```
   ESCAPE_DIST_M   0.18     under SWEPT_RADIUS_M 0.208, so if the rear map is
                            lying it is a touch rather than a crash
   ESCAPE_SPEED    0.10     m/s, against V_MAX 0.3096
   ESCAPE_MAX_S    4.0
   REAR_CLEAR_M    0.45     a VALID rear reading nearer than this cancels it
```

Every one of those is small BECAUSE the rear is unobserved. **A camera that
observes the rear removes the reason.** The escape can reverse further and
faster because it is now guarded, and `REAR_CLEAR_M` stops having to guess.

This is the boxed-in case Pranav named, it needs no new observation dim, no sim
change, no gate and no retrain - the camera feeds `stall_watch` and the safety
layer, not the policy. **Build this first.** It is also the honest test of
whether the camera and the extrinsics work at all, because a wrong transform
here shows up as the escape refusing to move, which is safe and obvious.

### 13.2 RUNG 1 - refill the dead 63 dims, retrain, no new contract

The camera writes the low channel, and the low channel is what a
gimbal-mounted depth camera measures.

What this REQUIRES, and none of it is optional:

- **a sim camera model that is faithful**: the gimbal's pointing, the FOV, the
  min range (10.4: about 0.52 m, so it CANNOT fill the near field), the
  latency, and occlusion. If the sim's camera sees more than the robot's, this
  is section 22 again with the sign flipped.
- **the gimbal's pointing policy must be identical in sim and on the robot.**
  If a script sweeps the gimbal, the sim runs the same script. If the policy
  aims it, that is rung 2.
- **both gates re-run.** CLAUDE.md 14.7 makes the 64-env sanity run mandatory
  whenever the observation changes, and this changes 63 dims of it. Expert gate
  about 8 minutes on the Mac, sanity run about 6.
- a full retrain. The last one was 4096 envs and converged by about iteration
  1800 (CLAUDE.md 21.1), so budget about 1500.

The payoff is the rear blind arc filled with real data at 0.5 to 4 m, which is
the range the D455 is actually good at, on a policy input that already exists
and is already trained against.

### 13.3 RUNG 2 - new dims, or the gimbal in the action space

Only after 0 and 1, and only with a measurement saying they were not enough.

Note one thing before anyone reaches for it: putting the gimbal in the action
space takes the policy from 2 outputs to 4, and CLAUDE.md 17.8's argument
against changing the drive basis does NOT forbid this - it is about
re-parameterising two wheels, not about adding a genuinely new actuator. But
the same exploration arithmetic applies: a diagonal Gaussian at the 0.15 noise
floor now perturbs where the tank LOOKS as well as where it goes, and a policy
that has to learn to aim its own camera while learning to drive is a much
harder problem than either alone. **A scripted gimbal sweep, identical in sim
and on the robot, gets most of the value at a fraction of the risk.**

### 13.4 The boundary that does NOT move

Whatever rung is reached, `cloud_map` stays out of the sensing path and the
camera never writes `world_map` without the same evidence rules the LiDAR
obeys. The camera is allowed to make the tank see MORE; it is not allowed to
make the tank believe something the simulator did not train it to believe.

---

## 14. REVISED BUILD ORDER

Section 4's ladder still stands. These are the new rungs, interleaved:

| # | step | gate |
|---|---|---|
| 0 | D455 streaming | `rs-enumerate-devices`; **print the real intrinsics and re-run 10.3's table**; measure min-Z; 10 min at rate; control loop `tms` UNCHANGED |
| 1 | gimbal on serial | commanded vs READ-BACK at 6 positions BOTH directions; latency, settle, backlash; **tilt limits vs 11.1's table** |
| 2 | extrinsics | board agrees LiDAR vs camera under 2 cm at FIVE pan/tilt pairs |
| 2b | **IMU drift alarm** (10.2b) | deliberately loosen the mount 2 deg and confirm it FAILS; then tighten and confirm it PASSES |
| 3 | static colourisation, parked | look at it. No colour bleeding past occluding edges |
| 4 | live colourisation while driving | driving-coloured region vs the parked sweep of the same region |
| 4b | **`vox16c` on the wire** | old client degrades to grey; `tests/test_frontend.py` under node |
| 5 | detection OFFLINE on recordings | precision and recall on a bag, before it can ever set a goal |
| 5b | **oriented box fit** (11.3) | yaw and extents against a tape-measured box at 5 poses |
| 5c | ~~face predicate + tour~~  **BUILT 2026-09-03** | `box_inspect.py` + `tests/test_box_inspect.py`, **62 checks green**. Section 17. |
| 6 | goal setting via `goto` | tank drives to the standoff and STOPS, hand on ESTOP |
| 7 | QR decode + inventory | **decode rate vs distance, measured**; a deliberately unreadable box must TIME OUT |
| 7b | **multi-side tour on a real box** | code on the far side; tank finds it; and a box against a wall logs the correct rejection reason |
| 8 | **rung 0: gimbal-guarded escape** (13.1) | wedge the tank deliberately; escape reverses further than 0.18 m and stops for a real obstacle |
| 9 | rung 1: sim camera model, both gates, retrain | expert gate path ratio 0.86-0.94; sanity run against CLAUDE.md 13.8 |

~~**Step 5c is buildable and testable on any machine right now**~~ **STEP 5c IS
BUILT** - `box_inspect.py`, 62 checks green, with no camera, no gimbal and no
tank. Section 17 records what it does and the yaw-fit defect that building it
exposed.

---

## 15. DECISIONS NEEDED BEFORE BUILDING

Section 7's four are unchanged and still open. These are added:

5. **How big are the QR codes, and is there a tag beside them?** 10.3 says a
   5 cm code decodes to 0.76 m against a 0.60-0.70 m standoff, which is 6 to
   16 cm of margin. A 10 cm code decodes to 1.52 m. This one is nearly free to
   fix now and expensive to fix after the mission is tuned around it.
6. **What are the real box dimensions and heights?** 11.3's top-face rule
   (readable only if the box is shorter than the camera, about 0.35 m) decides
   how many faces are actually in play, and that changes the expected tour
   length.
7. **Does the policy aim the gimbal, or a script?** 13.3. A script is
   dramatically cheaper and must be identical in sim and on the robot.
8. **How high is the camera on the gimbal, and what is the tilt range?** Every
   number in 11.1 is computed at an assumed 0.35 m. Measure it at bench step 1.
9. **Is the Raspberry Pi AI camera in play?** The gimbal ships with an IMX500,
   which runs a detector ON SENSOR at no Jetson cost. Section 2.2 dismissed it
   in one line. If it can carry the range-detection stage, the D455 is left to
   do depth and colour only, which is what it is good at.

---

## 16. THE TOPOLOGY IS A SECOND MACHINE, NOT A SECOND PROCESS (2026-09-03)

Pranav, answering section 15: *"camera and gimble will be connected to the
raspberry pi and pi will connect to jertson via ethernet. the realsense cam is
also connect to pi through 3.2 usb cable."*

That is better than section 1 assumed and it changes the design in one large
way and three smaller ones. Section 1's diagram is SUPERSEDED by this.

```
   RASPBERRY PI                          JETSON ORIN NANO
   ------------                          ----------------
   D455 over USB 3                       Unitree L2 + FAST-LIO
   gimbal over USB serial                world_map / cloud_map / wavefront
   Pi AI cam (IMX500) on the gimbal      control_node_v3, 50 Hz, THE WHEELS
   vision_node.py                        safety layer, ESTOP
        |                                webserver + console
        +------- ETHERNET ---------------------+
                 pose 40 Hz  ->
                 voxel centres ->
                 <- colours, detections, goto
```

**Section 0's rule is now enforced by physics rather than by discipline.** The
camera work cannot touch the 50 Hz control thread because it is not on the same
computer. A crash, a hung USB device, a librealsense wedge: none of it can stop
the tank. That was the single strongest argument for the separate process and
it is now free.

### 16.1 THE HARD CONSTRAINT: raw RGB-D DOES NOT FIT ON GIGABIT ETHERNET

> **SUPERSEDED 2026-09-04 BY A MEASUREMENT, and the conclusion is reversed.**
> Everything below is about RAW frames and it is arithmetically correct. It is
> not the operating point. `pi5-jetson-link-plan` section 3 measured the real
> D455 through zstd and JPEG the next day: **188 Mbps at 720p30 and 74 at
> 848x480**, a fifth of the link and a tenth of it. So the frames DO cross,
> and `camera_link.py` ships them.
>
> Two things decide it even where the bandwidth is marginal. **The DGX needs
> the frames** - 18.2 below says a pipeline that keeps only the fused result
> throws away exactly the inputs an offline pass wants, and a Pi that fuses
> locally records nothing anywhere. And **the pose lives on the Jetson**, so
> fusing there keeps the tightest clock budget in this document (16.2, about
> 4 ms) on the near side of the link instead of the far one.
>
> What survives unchanged: the Pi does the DETECTION and ships boxes, not
> pixels, and the Pi still cannot move the tank. See CLAUDE.md 27.2.


Do this arithmetic before designing anything that streams frames:

```
   RGB   1280x800 x 3 B x 30 fps        92.2 MB/s     737 Mbit/s
   depth  848x480 x 2 B x 30 fps        24.4 MB/s     195 Mbit/s
   ----------------------------------------------------------------
   both                                117.0 MB/s     933 Mbit/s

   gigabit ethernet, practical           110   MB/s   880 Mbit/s
   -> raw needs 1.06x the whole link, with nothing left for anything else
```

It does not fit, and dropping to 848x480 RGB to make it fit would throw away
exactly the resolution the QR decode depends on (10.3: the decode range is
linear in pixel count).

**So the Pi does the vision work and ships RESULTS, not frames.** The
round trip for the colour job, which is the heaviest thing crossing the link:

```
   voxel centres   Jetson -> Pi    100 000 x 6 B = 600 kB once, then deltas
   colours         Pi -> Jetson    100 000 x 3 B = 300 kB once, then deltas
   steady state at 2 Hz            a few hundred voxels a frame = a few kB/s
   pose stream     Jetson -> Pi    40 Hz x ~64 B = 2.6 kB/s
   detections, goto, payloads      bytes
```

That is **four orders of magnitude** under raw frames. The link is not a
constraint at all once nothing streams pixels across it.

**The colour fusion therefore runs ON THE PI**, which is the opposite of what
section 3.2 assumed. The Pi has the camera frames locally at full rate and only
needs the voxel centres, which are small and mostly static. Sending frames to
the Jetson so the Jetson can colour its own voxels would be the one design that
does not fit down the wire.

### 16.2 A THIRD CLOCK, AND NOW IT IS ON A DIFFERENT MACHINE

CLAUDE.md has this bug twice already (15.4 and 20.23) and both times both
clocks were in the same process:

> **two clocks that get compared have to be the same clock, and nothing in the
> type system says which clock a float came from**

There are now THREE: the Pi's, the Jetson's, and the camera's own hardware
timestamps. And two of them are on machines that only agree if something makes
them agree.

**How much error is affordable?** Derived, not guessed. A colour sample landing
in the wrong 4 cm voxel is the failure, and rotation dominates because the
error grows with range:

```
   at 1 m, to keep the sample inside one 4 cm voxel   clock error < 20.0 ms
   at 3 m                                                          <  6.7 ms
   at 5 m                                                          <  4.0 ms
   translation at V_MAX, range independent                         <129.2 ms

   binding case: rotation at 5 m and W_MAX 2.0 rad/s  ->  about 4 ms
```

So **the Pi and the Jetson must agree to a few milliseconds.** chrony over a
direct Ethernet link reaches about 1 ms and PTP reaches microseconds, so this
is comfortable - but it is comfortable only if it is MEASURED. Add it to bench
step 0: log the offset chrony reports, and separately verify it end to end by
having both machines timestamp the same event.

Note the translation budget is 129 ms and the rotation budget at 5 m is 4 ms.
**A 30x difference.** That is the same shape as CLAUDE.md 20.10's overshoot
budget: the term that looks harmless is not the binding one. It also says
something useful about scan strategy - section 3.4 already says weight PARKED
keyframes higher, and at w = 0 the rotation term vanishes entirely.

### 16.3 The Pi AI camera stops being a footnote

Section 2.2 dismissed the gimbal's own IMX500 in one line ("its own built-in
camera is not used"). With the Pi carrying the whole vision load that is now
worth reopening, because the IMX500 runs a detector **on the sensor** and
returns boxes rather than pixels.

If it can carry the range-detection stage of 2.3, then:

- the Pi never decodes a full RGB frame just to find a box
- the D455 is left doing depth, colour and the close-range QR read, which is
  exactly what it is good at
- the detector's cost stops being a Pi CPU question at all

That is decision 9 in section 15 and this topology raises its value. It does
not change anything structural either way, so it is not a blocker.

### 16.4 What this does NOT change

- **`goto` over the CommandQueue is still the integration**, and the Pi is now
  just another websocket client on the path the browser console already uses.
  Section 1's three properties hold unchanged and are strengthened.
- **The Jetson still owns the wheels, the ESTOP and the mode arbiter.** A
  vision process on another machine has exactly as little authority as one in
  another process, which is the correct amount.
- **Rung 0 (13.1) is unaffected.** The escape guard reads camera depth behind
  the tank; that is a small message over Ethernet at the moment a stall fires,
  not a stream.
- **Rung 1 (13.2) gains a hazard and it is worth naming now.** If the camera
  ever feeds the 63 low-channel dims, those dims arrive over a NETWORK, and a
  dropped link means the policy's input changes silently. It must fall back to
  the trained constant 1.0 and SAY SO in the drive log, the same way
  `vel_source_live` records where proprioception came from (CLAUDE.md 17.3).
  **A log that cannot say which observation contract it ran under is how the
  low channel survived two weeks.**

### 16.5 DECISIONS RECORDED 2026-09-03

Answering section 15 and section 7:

- **QR codes are 10 cm.** At the D455's real focal length that decodes out to
  **1.52 m**, against a 0.60 to 0.70 m standoff. Measured against 10.3's
  formula:

  ```
     0.4 m   160 px   7.62 px/module   DECODE
     0.6 m   107 px   5.08 px/module   DECODE     <- the standoff
     0.7 m    91 px   4.35 px/module   DECODE     <- the standoff
     1.0 m    64 px   3.05 px/module   DECODE
     1.5 m    43 px   2.03 px/module   DECODE     <- the edge
     2.0 m    32 px   1.52 px/module   detect only
  ```

  So the standoff sits at 4.3 to 5.1 px per module against a floor of 2, which
  is more than double the margin. **The fragile step in section 2.3 is no
  longer fragile**, and 2.0 m remains a good detect-only range for the tour
  prior in 11.5. Still confirm against the camera's REPORTED intrinsics at
  bench step 0.
- **Camera in the policy: RUNG 0 FIRST** (13.1). Gimbal-guarded stall escape,
  no new dims, no sim change, no gates, no retrain. Rungs 1 and 2 stay designed
  and unbuilt pending a measurement that says rung 0 was not enough.
- **The cloud FADES.** Per-voxel last-seen plus a decay, done in the same pass
  as colour since both change the wire format. This resolves section 3.1
  candidate 3 and section 7 decision 2 together.
- Section 7 decision 3 (points now, mesh later) is answered by 12.1: coloured
  points live on the robot, meshing is an offline DGX job over a recorded
  session.
- Section 7 decision 4 (where the inventory uploads to) is **still open.**

---

## 17. STEP 5c IS BUILT - `box_inspect.py` (2026-09-03)

`box_inspect.py` and `tests/test_box_inspect.py`, **62 checks, all passing** on
this machine. Registered in `run_all_tests.py`; `verify_fixlists.py` gains a
section 27 pinning the mirrored constants (26 was taken by the console
camera work that landed on main while this was being written).

It takes an oriented box, the maps that already exist and a `GimbalSpec`, and
returns the faces IN TOUR ORDER, each either a place to drive to or a NAMED
REASON why not. It touches no hardware and commands nothing; the mission turns
a verdict into an ordinary `goto`.

### 17.1 THE DEFECT BUILDING IT EXPOSED, and it would have shipped

The first fit used the MINIMUM-AREA enclosing rectangle, which is the obvious
choice and is wrong. A box scanned from one side gives an L of points, and the
smallest rectangle around an L TILTS to hug it. Same boxes, same seeds, only
the criterion changed:

```
   observation              min-area yaw error      CLOSENESS yaw error
   all 4 faces + top             0.1 to 0.3 deg           0.0 deg
   2 faces, no top              30.8 to 31.0              0.0
   2 faces, CLIPPED             50.6 to 50.8              0.0
   1 face only                  89.7 to 89.9              0.0 to 2.0
```

**A 31 degree yaw error puts the face normal 31 degrees out**, so the standoff
lands somewhere the face is not pointing - and every partial view is a partial
view, so that was the COMMON case, not the corner case. The fit now uses the
closeness criterion (Zhang et al., the same problem automotive LiDAR has with
partly seen cars): it rewards points lying ON the rectangle boundary, which is
what a surface scan is.

> **It was found by a test that FAILED for a reason I had not predicted.** The
> group was written to prove the partial-view bias existed; it failed saying
> the bias was absent, and chasing that produced a far larger finding than the
> one being tested for. CLAUDE.md 20.1b is the same shape - three defects
> invisible on the log a tool was developed against, all firing on the first
> log it had not seen.

### 17.2 WHAT THE POINTS CANNOT KNOW, stated rather than papered over

Two things the test set out to assert turned out to be false, and both change
what the vision node has to supply:

- **Seeing the TOP pins the whole footprint.** The top is a full l x w
  rectangle, so a view including it leaves no lateral extent unknown.
- **Seeing one COMPLETE flank pins both ends**, because the flank's far edge IS
  the far face's plane.

So a missing face is not what makes an extent unknown. **A CUT surface is** - a
view clipped by the frustum edge or by an occluder. And a cut leaves a straight
line of points that is **indistinguishable from a real box edge**: the
information separating them is the camera's pose and field of view, which lives
in the vision node and not in a point cloud.

`fit_oriented_box` therefore reports its guess as a FLOOR, and
`OrientedBox.with_observed()` lets the caller correct it. An unobserved face's
verdict comes back `provisional=True` with the standoff pushed out by
`UNOBSERVED_INFLATE_M` 0.15, because a standoff computed off a lower-bound
extent is TOO CLOSE, on the far side, in the direction that matters.

A single visible face gives no depth at all - a 0.50 x 0.30 box fits as
0.310 x 0.014, a plane - so that is flagged `degenerate` and every verdict from
it is provisional.

### 17.3 The seven rejection reasons, each pinned by name

```
   the code does not fit on the face
   the top is above the camera and cannot be looked down on
   the tilt is outside the gimbal's range
   the slant range is past the decode limit, or inside the camera's minimum
   the standoff is outside the geofence
   the standoff is inside an obstacle, off the map, or has no route to it
   something is in the way of the view          (3-D, against cloud_map)
```

Test group 4 asserts the REASON, not just the refusal. CLAUDE.md 17.10b is the
precedent and it was expensive: a bench script reported a uniform shortfall as
"THE DEADBAND IS REAL", which is the wrong fault with the wrong fix behind it.
A face rejected for the wrong reason sends the next session to move the wrong
constant.

The geofence is tested in BOTH directions - a standoff inside it is ALLOWED,
one outside is refused - per CLAUDE.md 16.12: a check that only ever fails is
not a check.

### 17.4 Confirmed while building

- **One `build_route` serves all five faces**, asserted by counting calls. The
  flood is anchored at the TANK, so `dist` at each candidate standoff is the
  drive distance and an infinite entry is the unreachable test. The geodesic it
  reports agrees with an independent `plan_to` to under 0.25 m.
- **The standoff places the ROTATION CENTRE, not the sensor.** `goto` steers the
  rotation centre; the fan and the safety layer measure from the sensor
  0.0575 m ahead of it, and the tank arrives on distance alone so its heading
  there is arbitrary. The centre is pushed out by the whole offset, which leaves
  the sensor no nearer than the standoff at any heading.
- **A box does not occlude its own faces.** The march skips the box's own volume
  and stops short of the face; without that every face reads as occluded by its
  own front.
- **The default standoff, 0.65 m, sits inside the 10 cm code's 1.52 m decode
  range with room to spare**, asserted directly. At a 5 cm code it would have 6
  to 16 cm of margin (10.3), which is the decision 16.5 records.

### 17.5 NOT verified

- **`verify_fixlists.py` section 27 has not executed here** - that file imports
  torch and this machine has none. Its seven checks are plain equalities between
  constants, chosen for exactly that reason: CLAUDE.md 25.7 records an unrun
  check that asserted an EQUALITY where the system only promises PRESERVATION
  and failed the first time a real machine ran it. The behavioural half is in
  `tests/test_box_inspect.py` group 10, which HAS run. **Run
  `verify_fixlists.py` on the DGX or the Jetson before quoting it.**
- **`run_all_tests.py` was not run to completion here** either, for the same
  reason: `test_runtime`, `test_integration` and `test_ray_extractor` need
  torch. The nine numpy-only suites were run individually and all pass,
  `test_box_inspect` among them.
- **No camera, no gimbal, no tank.** Every default in `GimbalSpec` and the
  `f_x_px` in `CodeSpec` is a placeholder off a spec sheet. Bench steps 0 and 1
  replace them with measurements, and the tilt table in 11.1 is computed at an
  ASSUMED 0.35 m camera height.
- The module has never been handed a real detection.

---

## 18. DECISIONS AND GEOMETRY, 2026-09-03 (second pass)

### 18.1 THE IMU IS OUT, and the mount is now mechanically fixed

Pranav: *"lets not use IMU then. I have tightened all the loose things like the
lidar and the intel cam on top of gimble. everything is mounted with a screw or
ziptags so it wont be moving."*

So 10.2b's drift alarm is **withdrawn as an IMU feature**. Extrinsics are
solved against a target at five or six pan/tilt pairs (10.2) and nothing reads
the camera's IMU.

**Keep a drift check anyway, and it does not need the IMU.** It is the same
target comparison run at startup: a landmark the LiDAR sees, compared against
where the camera says it is. That is one number, it fails loudly, and it costs
nothing per run. The reason is not doubt about the screws, it is that this
project has three separate records of a mount that read fine and was not
(12.2, 19.5b, 20.14), and the failure mode is silent - the room simply colours
slightly wrong, forever, with no error anywhere.

### 18.2 THE DGX IS FOR OFFLINE RECONSTRUCTION, not for the live map

Pranav: *"forget about the dgx for now. i want to use it to make an even better
3d reconstruction of the area the tank drives in so i can offload that and then
when the mapping is complete it can process it and make an even better one than
the jetson."*

That is exactly 12.1's recommendation and it is now the decision. Confirmed:

- **NOT** the live cloud map. 12's arithmetic stands: 3% of one core out of
  six, already off the control thread at 24 microseconds.
- **YES** a batch pass over a completed session: the Jetson records, the DGX
  turns the recording into the good reconstruction. No latency budget, no
  network dependency while driving, and the robot keeps working when the DGX
  is off.

**What this needs from the live side, and it is worth building in from the
start:** the recording has to be good enough to reconstruct from. That means
the session log must carry the raw cloud, the RGB frames, the pose, the gimbal
angles and the intrinsics, all with named clocks (16.2). A colour pipeline
that only keeps the fused result throws away exactly the inputs the DGX pass
would want. **Record the inputs, not just the output.**

### 18.3 THE REAR VIEW - the camera being HIGH is what makes it work

Pranav: *"since the intel cam is so high how would it look behind the tank. it
should be looking down at the rear of the tank. would that offset it somehow."*

Good question, and **the answer is the opposite way round from the worry.**
Height is the thing that makes a rear view possible at all.

Looking back, the camera looks over the tank's own body, and the body casts a
shadow on the ground behind it. That shadow is governed by
`body_height / (camera_height - body_height)`, so it collapses as the camera
rises. Ground shadow measured BEHIND THE REAR BUMPER, body 0.30 m tall:

```
   camera height     floor shadow behind the bumper
        0.35 m              1.65 m          the camera is barely over the body
        0.40 m              0.82 m
        0.45 m              0.55 m
        0.50 m              0.41 m
        0.60 m              0.27 m
        0.70 m              0.21 m
```

**But the floor shadow is the wrong question, because obstacles are
VERTICAL.** An obstacle's top clears the shadow long before its base does, so
what matters is how TALL a thing must be to be seen. Minimum visible height,
straight astern:

```
   behind bumper    cam 0.40   cam 0.50   cam 0.60   cam 0.70
        0.10 m       0.264 m    0.227 m    0.191 m    0.154 m
        0.20 m       0.227      0.154      0.082      0.009
        0.30 m       0.191      0.082      floor      floor
        0.45 m       0.136      floor      floor      floor
        0.60 m       0.082      floor      floor      floor
```

`stall_watch` reverses `ESCAPE_DIST_M` 0.18 m, so the zone the rear guard has
to cover is roughly **0.2 to 0.6 m behind the bumper**. Read that band off the
table:

- **camera at 0.40 m: the guard is nearly useless.** It cannot see anything
  under about 0.14 to 0.23 m in the zone it exists to protect, and a 0.10 m
  obstacle at 0.3 m is exactly what a blind reverse hits.
- **camera at 0.50 m: workable.** Floor visible from 0.45 m back, 0.082 m
  visible at 0.30 m back.
- **camera at 0.60 m: good.** Floor visible from 0.30 m back.

**A SECOND, INDEPENDENT REASON FOR THE SAME NUMBER.** The D455's minimum depth
is about 0.52 m, and the slant to a floor point is `hypot(d, h)`. So a camera
at or above **0.52 m has NO minimum-range blind disc on the floor at all**,
while one at 0.40 m cannot see the floor within 0.33 m of itself:

```
   cam 0.40 m ->  floor invisible within 0.332 m horizontally
   cam 0.45 m ->  floor invisible within 0.261 m
   cam 0.50 m ->  floor invisible within 0.143 m
   cam 0.52 m ->  no blind disc at all
```

Two different physics arriving at the same threshold:

> **MEASURE THE CAMERA HEIGHT AT BENCH STEP 1. If it is under about 0.50 m,
> raising it is the cheapest capability increase available, and 0.52 m or
> above buys the whole floor with no blind disc.**

### 18.4 AND THIS IS WHY PRANAV'S SWEEP IDEA BEATS MY RUNG 0

Pranav: *"if not then we can try rung0 and then move onto rung1 or even have it
move freely how it wants so it can observe everything around the tank like on
either side as well instead of just the back."*

**Straight astern is the WORST direction the gimbal can point**, and the
geometry says so. The occluding silhouette edge is what casts the shadow, and
looking back the edge is the rear face, 0.185 m behind the rotation centre.
Looking sideways it is the flank, only 0.095 m off the centreline - roughly
half as far, so roughly half the shadow:

```
                     floor shadow beyond the body
   camera height     over the FLANK      over the REAR
        0.40 m           0.29 m              0.82 m
        0.50 m           0.14 m              0.41 m
        0.60 m           0.10 m              0.27 m
```

So a sweep that covers the rear QUARTERS and the flanks is both **more
informative and less occluded** than staring dead astern. 13.1 proposed
pointing the gimbal backwards during an escape; the better version is a sweep,
and it was Pranav's suggestion.

**The one constraint on "move freely", and it is the whole of section 22.** For
RUNG 0 - where the camera feeds `stall_watch` and the safety layer and nothing
else - free is genuinely free, and more coverage is strictly better. The moment
the POLICY reads it (rung 1), the sweep must be **deterministic and reproducible
in the simulator**, because a policy trained against one gimbal behaviour and
deployed against another is section 22 with a new sensor attached.

That is not an argument against sweeping. It is an argument for a **scripted,
periodic sweep** rather than a reactive one: it covers everything, it is
identical in sim and on the robot, and it can be written down in one function
that both sides import.

### 18.5 THE ORDER OF WORK, set by Pranav

```
   1  THE COLOUR POINT CLOUD          <- BUILT 2026-09-04, not yet connected
   2  box detection                      Pranav trains the model
   3  the gimbal for DRIVING             rung 0, then 1, and see 18.4
```

Step 1's software is written and tested (CLAUDE.md 27). What stands between it
and a coloured room on the page is not code: it is the EXTRINSIC CALIBRATION
of 2.1, the clock offset of 16.2, and running `measure_near_field.py`.

`box_inspect.py` (section 17) is already built and waiting for step 2. It needs
a detection handed to it and nothing else.

### 18.6 ONE THING TO SETTLE BEFORE THE COLOUR WIRE FORMAT IS FIXED

16.5 recorded "the cloud FADES" as decided. Building it needs a caveat that was
not on the table when that was chosen, and it is worth reading before the
format is frozen.

**A time-based fade would repeat a bug this project already wrote, tested and
REVERTED within the hour.** CLAUDE.md 20.21: fading cells the sensor cannot
currently see was implemented to kill phantoms, and `test_retrain_fixes`
section 9 killed it, because *"blindness cannot distinguish a phantom from a
real wall behind the tank."* Fading a voxel because nobody looked at it lately
erases the far wall of every room the tank drives away from.

The correct trigger is **contradiction, not silence**: retire a voxel when a
ray that should have struck it passes through instead. That is positive
evidence, it is the same rule `clear_swept` rests on, and it costs a 3-D march
per scan.

So the wire format should carry the flag byte that a retirement needs **now**,
while it is being changed for colour anyway, and the retirement MECHANISM can
land later without a second format break. That is the cheap half of the
decision and it does not commit to the expensive half.
