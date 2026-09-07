# HANDOFF - the room library, capture quality, and drift watch, 2026-09-06

**Read `HANDOFF_COLOUR.md` first for the colour pipeline, then this.** That
file is the geometry and the colour cloud; this one is what happened after the
first real reconstruction came out of the camera.

---

## 0. WHERE THINGS STAND

**A real room has been captured, reconstructed and viewed.** The whole chain
ran on real data: hand push -> 277 frames -> COLMAP -> gsplat on the DGX ->
a 528k gaussian model -> rendered on the DGX -> a JPEG on a laptop.

```
   http://100.84.99.64:8777/?token=uzJ7aXuldDFIJp2IyuEsjU6d
```

That service is RUNNING on the DGX right now, detached. It renders on the GPU
and ships JPEGs, so a phone displays a 528k gaussian room without downloading
or rasterising anything.

**Ten commits landed. Four bodies of work are UNCOMMITTED:**

```
   M web/splat.js, web/sw.js, tests/test_splat_viewer.py   the renderer fix
   ?? roomstore/          332 KB, 101 tests green on the DGX
   ?? driftwatch/         180 KB, 31 tests green
   ?? drift_check.py
   ?? capture_study/       28 MB - MOSTLY REGENERABLE DATA, see section 5
```

### 0.1 THE FINDING THAT MATTERS MOST

**The reconstruction is limited by PER-FRAME INCONSISTENCY, not by coverage
and not by compute.** I said coverage during the session and I was wrong; the
measurement says otherwise and the measurement is in `capture_study/`.

```
   4x the training and 2x the gaussians    +0.10 dB
   two offline changes, no GPU time        +1.12 dB      11x more
```

The test that settles it is the train/held-out gap. A coverage problem is a
model that fits its training images and fails on new ones. This one fits
NEITHER - train 21.2 dB against a synthetic control's 39.2 - so no single 3D
scene can satisfy these images at once. That is underfitting, and it has three
measured causes:

| cause | evidence |
|---|---|
| poses ~204 ms stale | refinement recovers 23.1 mm / 1.16 deg, and the correction is PROPORTIONAL TO ANGULAR VELOCITY (r = 0.66). A correction that scales with speed is a clock error, not a calibration error. |
| rotational blur | 33.3 ms exposure x 14.27 px/deg = up to 25 px. Frames above 5 deg/s average 18.72 dB against 22.23. |
| clipped highlights | 20.6% of frames have over 25% of pixels blown white. |

**Exonerated, with numbers, so nobody re-chases them:** exposure drift (a
per-view affine fit recovers +0.25 dB), the tape extrinsics (2% of the
rotation error), and the camera roll - correcting it bought **-0.02 dB**.

> **The general lesson: a SYSTEMATIC extrinsic error warps the model but leaves
> it sharp, so PSNR barely moves. Only RANDOM per-frame error blurs it. Chase
> the per-frame terms first.**

Coverage IS real and it is a separate defect: it explains "distorted as soon as
you move", not "soft". 20.6% of the room was never photographed and coverage
falls from 92% below the camera to 51-57% above it.

---

## 1. WHAT IS RUNNING, AND WHERE

| | |
|---|---|
| room render service | DGX, `100.84.99.64:8777`, detached, Tailscale-bound |
| gsplat env | `/home/dgx/splat/venv` - torch 2.13.0+cu130 CUDA, gsplat 1.6.0 |
| rooms | `room1` (242k gaussians, 7k iters), `room2` (528k, 30k, roll corrected) |
| the session | Jetson, `sessions/cam_2026-09-05_21-25-02`, 277 frames, 261 MB |

**Start the service after a reboot. DETACHED, or it dies with the ssh session
that launched it - which is exactly what happened the first time:**

```bash
ssh -f dgx@100.84.99.64 "cd /home/dgx/code && setsid ./roomstore/run_roomstore.sh \
    > /home/dgx/rooms/serve.log 2>&1 < /dev/null"
```

**The DGX's system `python3` has no numpy.** Every roomstore command needs
`/home/dgx/splat/venv/bin/python`, and the tests need `cd /home/dgx/code`
first. `benchhttp` runs on the CLIENT, not the server - running it on the DGX
measures loopback and answers a question nobody asked.

---

## 2. THE FOUR SOFTWARE FIXES, MEASURED AND NOT APPLIED

None touches the driving path. All are in the recorder or the offline
converter. **Pranav has not yet said to apply them.**

1. **Look the pose up at `shutter + FAST-LIO lag` in the recorder. +0.69 dB.**
   The constant already exists as `control_node_v3.POSE_LEAD_S = 0.24`. The
   camera path deliberately uses the RAW pose (CLAUDE.md 27.3) and that is
   right for live colouring, which must agree with a cloud built at the same
   raw pose. It is wrong for reconstruction, where the images must agree with
   EACH OTHER. Change the recorder only. Still a lower bound: the measurement
   had to interpolate across 0.85 s pose gaps.
2. **Record the 6 DOF pose track at pose rate** in `camera_session.py`, not one
   sample per frame. The drive log already carries 45 Hz poses under the same
   timestamp. Makes item 1 exact instead of interpolated.
3. **`no_pose` DISCARDED 4,196 OF 4,687 FRAMES - 89.5%.** Worth up to 8x more
   frames per walk, which is more than any protocol change. Measured cause:

   ```
      odom arrival interval   median 60.8 ms   p90 114.8   p99 185.6
      MAX_POSE_GAP_S       =         60.0 ms
      arrivals wider than the limit: 50.7%
   ```

   The threshold sits ON THE MEDIAN of the real data. Its comment justifies
   60 ms as "a little over two poses at the measured 39-41 Hz odom rate", but a
   camera-loaded run delivers odom at about 16 Hz. That is CLAUDE.md 17.6
   again: **a threshold set from a believed rate is a bug waiting for a log to
   be read.** Do not simply raise it without pricing the interpolation error -
   the constant's own comment does that arithmetic for 60 ms and the same sum
   works for whatever replaces it. `driftwatch` independently chose 0.25 s for
   its own gate and says why.
4. **Emit `OPENCV` with the D455 coefficients from `session_to_colmap.py`
   instead of `PINHOLE`, or undistort. +0.35 dB.** The trainer drops
   distortion, which is a systematic 4.63 px mean / 9.64 px max over 78% of
   the frame.

Items 1 and 4 are **additive**: +0.69 and +0.35 predicted +1.04, measured
**+1.12**, and gradient energy nearly doubled (0.074 -> 0.136), so the model
is genuinely sharper rather than merely better exposed.

---

## 3. THE CAPTURE PROTOCOL

Every number derived in `capture_study/protocol_budget.py`. Written for
pushing the tank by hand, because the encoders are suspect.

1. **Even out the light and latch exposure against the BRIGHTEST wall.** Gain
   is already at its 128 maximum and exposure at the 30 fps limit of 33.3 ms,
   so there is no headroom: more light is the only way to shorten the shutter,
   and a shorter shutter is what lets you walk faster.
2. **Walk 5-10 cm/s, continuously.** 2 px of blur at 0.8 m allows 0.075 m/s.
   The real capture ran at 0.024 m/s, three times slower than needed;
   translational smear was 0.15 px and cost nothing.
3. **NEVER TURN WHILE MOVING.** The binding limit is the 204 ms pose lag, not
   blur: 0.5 deg of pose error allows only **2.45 deg/s**. Stop, turn, wait one
   second, resume. 32% of frames broke this and cost 3.5 dB.
4. **Get angles by walking AROUND things, not by turning on the spot.** Two
   views 15 deg apart at 2 m need a 0.53 m baseline.
5. **Two loops at different standoffs, plus a pass through the middle.** A
   12.4 m loop in a 6 x 5 m room takes 3 minutes - the same time as the real
   capture, six times the path.
6. **One loop tilted about 20 deg UP.** At the current +4.63 deg down the top
   ray reaches only 1.44 m at 2 m range. **Update `tilt_zero_deg` in
   `tank_camera_mount.json` to match, or every pose in that pass is wrong.**
7. **Do not add frames per metre, add metres.** Halving the frames cost 0.5 dB;
   277 frames over 15-20 m beats 277 over 2.2 m.
8. **Check the first row and the `no_pose` counter before trusting a session.**

**Do NOT bother with frame selection.** Choosing the 121 sharpest frames is
**1.05 dB worse** than choosing 121 at random, because on a stop-turn-stop
capture the sharp frames are the ones taken while stopped, and the tank stopped
in only 11 distinct positions. Frame selection is a symptom of the capture, not
a fix for it. The protocol removes the need for it.

**In one sentence:** the tank was moved stop-turn-stop, so every frame is
either well-posed and redundant or novel and corrupted; walking it slowly and
continuously in a loop, never turning while moving, fixes both at once.

---

## 4. DRIFT WATCH - built, tested, NOT WIRED IN

Pranav asked for it: *"ive had a couple times when the IMU drifts and keeps
drifting so i want to cross check b/w the lidar and intel cam."*

`driftwatch/` compares what the camera SAW against what the LiDAR's two poses
say it should have seen, per frame pair, and accumulates the RESIDUALS rather
than the poses - camera noise is zero-mean so it grows as sqrt(N) while a real
drift grows as N, so sensitivity improves with window length.

**Verified in both directions, on real data:**

```
   HONEST      0 alarms in 270 windows, worst 0.48x the threshold
   INJECTED    12 cm/s phantom velocity -> 83 of 129 windows, silent before onset
   REAL DRIFT  the 2026-09-03 runaway grafted onto real frames
               -> 29 of 135 windows, worst 1006x normal, honest half quiet
```

That third one is what makes it trustworthy: it replays the pose deltas of
`drive_v3_2026-09-03_21-24-55.jsonl`, which claimed **1233 m of travel in a
7 m room** while the encoders said 7.9 m - the drift CLAUDE.md 26.4 records as
"genuine drift and was never chased down". It fires 5.3 s after onset.

Cost **29.8 ms per pair at one pair per 0.70 s = 4.3% of one core**, on the
camera daemon thread. Zero on the control thread.

**It alarms on TRANSLATION and only REPORTS rotation**, and the reason is worth
keeping: the pose stream is late, and a lag `tau` turns a change in rate into a
fixed error - at most `W_MAX * tau` = 18 deg of rotation but only
`V_MAX * tau` = 5 cm of translation. No rotation threshold below 18 deg could
be safe and 18 deg would be useless. A yaw drift is still caught through
`vec_gap` as soon as the tank translates.

**To run it offline you need BOTH inputs.** Without `--log` it has no pose
stream and silently gives an opinion on nothing - that cost me a false "2
tests failed" during the session:

```bash
cd /mnt/ssd/Megatron
/mnt/ssd/tank_venv/bin/python drift_check.py --measure \
    --log logs/drive_v3_2026-09-05_21-25-02.jsonl \
    sessions/cam_2026-09-05_21-25-02

/mnt/ssd/tank_venv/bin/python driftwatch/test_driftwatch.py \
    --session sessions/cam_2026-09-05_21-25-02 \
    --log logs/drive_v3_2026-09-05_21-25-02.jsonl        # 31 passed
```

`driftwatch/INTEGRATION.md` spells out the wiring rather than making it.
**Phone push is described and NOT built** - deliberately, since an untested
push path looks identical to a working one.

Two things it found in passing:

- **FAST-LIO's internal lag re-measured at +160 ms**, from a clear interior
  minimum rather than a sweep edge. That is a fourth independent measurement
  agreeing with the 126 / 160-174 / 254 ms already in CLAUDE.md.
- **FAST-LIO's position jitters about 2 mm per sample.** Parked, it reports
  3.4 mm of step where the camera reports 0.4 mm. That rectifies into a
  positive path bias per pair, which is why the detector pairs at 0.70 s rather
  than at the 5 Hz fuse rate - and it explains away an apparent 7.5% camera
  scale bias, which is 1.03 at real motion.

---

## 5. WHAT TO COMMIT, AND WHAT NOT TO

**Recommendation: `main`, not a branch.** Everything is additive or a verified
bug fix, nothing touches the driving path, and the Jetson deploys by pulling
`main`. A branch would leave the renderer fix somewhere the robot never sees.

**DO NOT COMMIT `capture_study/` WHOLESALE. It is 28 MB and mostly
regenerable:**

```
   9.7M  model_room2/0/points3D.bin     a copy of a COLMAP model
   7.4M  cov_room2.npz                  intermediate
   2.4M  coverage_detail.npz            intermediate
   ~5M   samples/*.jpg                  copies of session frames
```

Git keeps blobs forever, `.gitattributes` routes only `logs/*.jsonl` through
LFS, and CLAUDE.md 26.4 already records 1.7 GB of logs sitting against a 1 GB
free quota. **Commit the 20 scripts and `results_table.txt`; keep
`compare_sharp.png` and `compare_lead.png` as evidence; gitignore the rest.**

`roomstore/` (332 KB) and `driftwatch/` (180 KB) are all code and go in whole.

**The `web/splat.js` fix should go in regardless of what happens to the rest**
- see section 6. It currently exists only on the Mac.

---

## 6. THE VIEWER BUG, BECAUSE IT WILL BE TEMPTING TO UNDO

The first real reconstruction rendered as "abstract art" in the console and as
a photograph through gsplat, from the SAME file. The cause was not the camera
and not the capture:

```
   screen-space sigma, real file, real capture viewpoint
     before:  median 13.5 px   p99 6,938   max 120,204,538
      after:  median 12.6 px   p99   431   max      28,414
   over half the screen: 5.5% of visible gaussians -> 1.18%
```

Gaussians 8.6 mm wide in the world were projecting to ellipses millions of
pixels across, and a few hundred of those paint over everything. **The
perspective Jacobian carries `focal * vx / t^2`, which blows up for anything
close to the eye or far off-axis; the reference 3DGS implementation clamps the
off-axis ratio to about 1.3x the frustum before building it, and `splat.js`
never did.** A genuine omission from the algorithm, not a transcription slip -
and exactly what the viewer agent predicted when it flagged that the shader had
never been executed.

Also fixed in the same area, and each would look like a broken reconstruction:

- **`Fit` framed the point cloud, not the splat**, dropping the camera inside
  the gaussians. It now uses the splat's own bounds and steps along the capture
  path each press.
- **The bounding box is the wrong box.** Floaters stretched it to 12.3 x 13.8 x
  8.5 m; the 2nd-to-98th percentile box is 6.9 x 4.4 x 2.3 m, the real room.
- **`splat_viewpath.py`** writes the capture path into the PLY HEADER as
  `comment viewpath ex ey ez fx fy fz`, so a viewer knows where the fit is
  defined. A reader that does not understand the comments still loads the file.

> **A splat is only defined near the views it was trained on. Framing its
> bounding box from outside puts the camera exactly where the fit has nothing
> to say, and the result is indistinguishable from a broken model.**

---

## 7. OPEN, IN THE ORDER IT IS WORTH DOING

1. **Apply the four fixes in section 2**, or get Pranav's decision on them.
   Item 3 (`no_pose`) is worth the most and is an OBSERVATION, not a diagnosis
   - the mechanism is measured but nobody has run the tank to confirm the fix.
2. **A better capture, per section 3.** Everything else is downstream of it,
   and no offline step recovers the 20.6% of the room never photographed.
3. **Wire in `driftwatch`** per its INTEGRATION.md, and decide about push.
4. **Commit**, per section 5.
5. **Calibrate the extrinsics.** Worth doing for METRIC correctness against the
   LiDAR map, but NOT for image quality - that is 2% of the pose error and the
   roll correction measured -0.02 dB.
6. The camera roll is still uncorrected in the LIVE fusion. `CameraMount` has
   no roll term; `session_to_colmap --camera-roll-deg` handles it offline.

---

## 8. WHAT IS NOT VERIFIED

- **The four fixes are described and NOT applied.** The +1.12 dB was measured
  on an offline reprocessing, not by changing the robot.
- **`driftwatch` has never run live.** All of it is replay of recorded data.
  One session is one session: slow indoor drive, one floor, one light level.
  Its encoder cross-check is wired into `attribution()` and has never been
  exercised, because the session that exists was a dry run and `enc` is null.
- **`roomstore` has never held two genuinely different rooms.** `room1` and
  `room2` are two trainings of the SAME capture. Single client only; N clients
  should divide the ~142 fps ceiling but that is arithmetic, not measurement.
  No real phone - a 430x900 Chromium over the real tailnet is a proxy.
- **The extrinsics are still tape measurements.** The banner says so on every
  launch and it is still true.
- **The Jetson to DGX path is not fast and is not the bottleneck.** Measured
  10.6 MB/s over Tailscale against 15.2 MB/s on the LAN, both wifi-limited, so
  the tunnel costs almost nothing. Putting the Jetson on WIRED ethernet is
  worth about 8x; putting both on the same subnet on its own is worth 1.4x.
  With server-side rendering the model never travels anyway.
