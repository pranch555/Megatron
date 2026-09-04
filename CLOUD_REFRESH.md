# CLOUD_REFRESH.md - how the point cloud forgets a person and keeps the room

Written 2026-09-04, after the change landed and was driven, and corrected the
same day when the colour pipeline landed underneath it (sections 4 and 8). Everything here
is either a line of code you can go and read or a number measured on the
robot, and the two are labelled differently.

Companion reading: the header of `cloud_map.py`, which says what this layer
is and is not; CLAUDE.md 26, which is the fault that started it; and
CLAUDE.md 20.3 and 20.21, which are the same problem solved in 2-D a fortnight
earlier and are why the obvious version of this fix is wrong.

---

## 0. THE ONE-LINE ANSWER

**A voxel is deleted only when a beam that would have hit it came back from
somewhere further away, in its own direction.** Everything else is left
completely alone: what is behind an obstacle, what is outside the field of
view, and what the sensor simply did not look at this scan.

That is why the person's old position clears and the rest of the room does
not. It is not a time-based fade and it is not a refresh of the whole cloud.

---

## 1. WHAT WAS WRONG

`cloud_map.py` was **append-only**. Every point the LiDAR ever returned was
quantised to a voxel, published, and kept forever. There was no deletion path
at all.

Three consequences, all of them observed:

| | |
|---|---|
| a person walking past | became a permanent blob, in the shape of wherever they were |
| a box moved across the room | appeared in both places at once, both looking equally real |
| the map reaching `MAX_VOXELS` | **stopped publishing new geometry permanently** and said nothing |

The third one is CLAUDE.md 26 and it was silent: `delta()` returns nothing to
a caught-up client, which on the wire is byte-identical to a dead link, a
crashed worker, or a LiDAR that stopped.

---

## 2. THE OBVIOUS FIX IS WRONG, AND THIS PROJECT ALREADY SHIPPED IT ONCE

The natural rule is "if the sensor is looking that way and nothing came back,
delete it". It fails immediately, and not subtly:

> **A voxel can be inside the sensor's field of view and hidden behind a
> wall.** Delete it because you looked that way and did not see it, and you
> delete everything behind every wall in the room.

CLAUDE.md 20.21 records this exact fix being written, tested and **reverted
the same hour** in the 2-D occupancy grid, because a test caught it: "stare at
a barrier, turn away, and at 4.7 s the planner routes straight back through
it."

The rule that fell out of it, and which this change is built on:

> **Blindness cannot distinguish a phantom from a real wall. No threshold on
> "did I see it" will ever separate them. The question has to be "did I see
> PAST it".**

---

## 3. HOW IT ACTUALLY WORKS

### 3.1 Build a depth image, in angular bins

Once per scan, `_depth_image()` divides the whole sphere around the sensor
into bins:

```
  CARVE_BIN_DEG    0.5 deg
  _N_AZ            720 bins of azimuth
  _N_EL            360 bins of elevation
                   259 200 bins in total
```

For each bin it records **the nearest return that landed in it**. That is
"where the beam stopped in this direction".

Two properties of this table do all the real work:

- **a bin with no return at all stays `+inf` and is never used for anything.**
  That is what leaves the LiDAR's 157.5 degree rear blind arc and the vertical
  edges of its field of view completely untouched, rather than being claimed
  as empty space.
- **it is built from EVERY return**, not from the height-clamped subset the
  map itself keeps. A ceiling above `Z_MAX_M` still blocks a beam, and
  pretending otherwise would claim a ray reached past it.

### 3.2 Then ask each voxel one question

For every voxel currently tracked, compute its own bin and its own range from
the sensor, and compare:

```
  voxel range  <  bin's nearest return - margin    ->  CONTRADICTED
  voxel range  >  bin's nearest return             ->  occluded, LEAVE ALONE
  bin is +inf (nothing came back)                  ->  never looked, LEAVE ALONE
  a return landed in this voxel this scan          ->  HIT, refresh it
```

That is `cloud_map.py:955-983`, and the comment above it is the argument in
one sentence: *a voxel is contradicted only when a return in its OWN angular
bin came back NEARER than its own far corner.*

The margin is `0.5 * sqrt(3) * res`, which is the distance from a voxel's
centre to its own corner. Without it a voxel would contradict itself whenever
a beam clipped its near face.

### 3.3 WHY THIS CLEARS THE PERSON AND NOTHING ELSE

This is the part you asked about, so here it is step by step.

**While the person is standing in front of the tank:**

```
  the bins pointing at them      stop AT the person, say 1.2 m
  voxels at the person           range == the stop        -> HIT, refreshed
  voxels of the wall behind      range 3.0 m > stop 1.2 m -> OCCLUDED, untouched
  every other direction          its own stop, its own hits  -> untouched
```

**The moment they step aside:**

```
  the same bins now              stop at the WALL, say 3.0 m
  voxels where they stood        range 1.2 m < stop 3.0 m -> CONTRADICTED
  voxels of the wall behind      range 3.0 m == the stop  -> HIT, refreshed
  every other direction          unchanged, because nothing about it changed
```

**Only the 259,200-bin cone that the person was actually blocking changes
state, and inside that cone only the voxels nearer than the new stop.** The
rest of the room is not examined, not scored, not touched. There is no global
pass, no timer, and no refresh.

That is also why it works while the tank is driving: the test is purely
geometric and per-direction. It does not care how the map was built or how old
anything is.

### 3.4 Contradiction is gradual, not a delete

A single contradiction does not remove a voxel. It multiplies a score:

```
  CARVE_MAX     5.0     a fully confirmed voxel
  CARVE_DECAY   0.80    per contradicting scan  (imported from
                        ray_extractor.UNCONFIRMED_DECAY, not retyped)
  CARVE_FLOOR   0.20    below this the voxel is dropped
```

**The floor is derived from the thin object, not from the ghost.** A chair leg
is grazed by the rosette on only some scans, measured at `THIN_HIT_PROB` 0.17,
so it is constantly being contradicted between hits. At that rate its score
troughs at **0.444**, which is 2.2x the floor, so it survives. A ghost, which
is never hit again, falls from 5.0 to under 0.20 in **15 scans, about 1.5
seconds**.

That ratio is the whole tuning: fast enough that a person clears while you are
still looking at the screen, slow enough that a chair leg does not blink out.

### 3.5 A person never gets published in the first place

Carving cleans up. Probation stops the problem arising. Every voxel tracks two
counters:

```
  hits    scans in which a return landed in this voxel
  looks   scans in which it was in view AND on a clear line, so it WOULD have
          been seen if it were there
```

A wall has `hits` and `looks` climbing together. A person has `hits` stop while
`looks` keeps climbing, so the ratio collapses.

```
  PROMOTE_HITS   5      ceil(0.40 m / 1.2 m/s * 10 Hz) + 1
  PROMOTE_RATIO  0.10
```

`PROMOTE_HITS` is written as that arithmetic rather than as a number: a 0.40 m
body at 1.2 m/s crosses one 4 cm voxel column in 4 scans at 10 Hz, so **5
stops them**, at a cost of half a second of latency before real furniture
appears. `PROMOTE_RATIO` 0.10 sits below the 0.17 thin-object rate, so chair
legs still publish, and about 12x above the 0.008 a repeatedly-crossing person
reaches.

### 3.6 The rosette forced a min-filter, and it was not optional

The L2 is not a dense depth camera. It is a rosette of rings, about 20,000
returns spread over roughly 360 x 90 degrees, which is **1.27 degrees of mean
spacing against 0.5 degree bins**. So nine bins in ten are empty on any given
scan.

Without correction, almost nothing is ever carved, and the failure is the
worst kind: **the ghost stays and the operator is told the feature works.**

`CARVE_FILL_DEG` 2.5 runs a **minimum** filter over the depth image, filling
gaps from neighbouring bins. A minimum can only move the stop NEARER, which
can only ever cause a voxel to be judged occluded when it might have been
clear. It under-carves. It cannot invent a deletion.

---

## 4. THE WIRE FORMAT HAD TO CHANGE, BECAUSE THE OLD ONE COULD NOT SAY "GONE"

The protocol was append-only with an `(epoch, count)` cursor: a client says how
many voxels it has and gets the ones it does not. That is exactly right for a
map that never unpublishes, and useless for one that does.

`vox16c`:

```
  10 bytes per voxel      6 for int16 xyz, 4 for rgba
  `a` is a BLEND FACTOR, not opacity and not a sample count. The shader draws
  `mix(height_ramp, camera_colour, a/255)`, so 0 means the camera has never
  seen this voxel and it falls back to the height ramp, and an uncoloured
  room does not render black. `_conf_byte()` scales the sample count by
  255/COLOUR_FULL_N (8), in ONE place - it shipped as a raw sample count
  first, which meant a voxel seen twice drew at a/255 = 0.008 of its own
  colour, and three call sites computed the conversion independently while a
  fourth compared against them, so the reissue gate fired forever on a byte
  that never changed.
  slots                   a voxel occupies a slot; slots are never reused
                          within an epoch, so a client's cursor still works
  `dead`                  a paged list of retired slot indices, capped at
                          MAX_DEAD_PER_FRAME 8192
  compaction              when the dead fraction passes 25%, rebuild and bump
                          the epoch, which every client already handles as
                          "resend everything"
```

`vox16` still decodes. An old client gets grey points and no deletions rather
than a broken page, the same discipline that keeps `tank_runtime_v2.py`
untouched beside v3.

**One sharp edge, documented because a spec-following decoder gets it wrong:**
`delta()` writes a sentinel row (int16 minimum in all three axes) into the ADD
block for slots that have died but fall inside the range being sent. A decoder
that takes it literally uploads a point 1310 m away, draws it, and folds it
into the height bounds, which flattens the colour ramp over the whole room.
The browser translates it before the bounds or the GPU ever see it. The
sentinel index is now **reserved** rather than merely improbable: `add()`
rejects it on the way in.

---

## 5. A 255 ms STALL ON THE CONTROL THREAD, FOUND ONLY ON THE ROBOT

The change was green on the Mac and on the DGX and failed its timing check on
the Jetson.

`submit()` runs on the 50 Hz control thread and its entire job is to copy the
scan, wake the worker and return. It did that correctly under a cheap mailbox
lock, and then took the **main map lock** to increment a dropped-scan counter.
The worker holds that lock for the whole fold.

So it blocked for the rest of the fold **in exactly the case the counter exists
to record**: the worker being busy.

```
                  median      p95        max
  before        0.106 ms   213.98 ms  255.12 ms      1276% of a 20 ms period
  after         0.062 ms     0.094 ms   0.128 ms       0.64%
```

That is CLAUDE.md 21.4 exactly, and the motor board holds its last command
forever, so a 255 ms stall is 255 ms of the tank doing whatever it was last
told.

> **The rule: a statistics counter is not free if it shares a lock with the
> work. And neither the Mac nor the DGX could have found this, because both
> fold fast enough that the contended path is never taken. It needed the
> slowest machine in the fleet.**

A first version of the fix had `stats()` take the map lock and then the mailbox
lock, which is an inversion waiting for the next edit even though nothing takes
them the other way today. `stats()` now reads that one counter first and never
holds both.

---

## 6. MEASURED ON THE ROBOT, 2026-09-03

Two drives, `logs/drive_v3_2026-09-03_21-24-55.jsonl` and `..._21-33-35`.

```
  drive 21:24      169 846 live voxels    475 717 carve events    full: 0
                   slots peaked 218 716 then fell to 175 089   <- compaction ran
                   2473 scans, 703 dropped (28%)               fold max 223.9 ms
  drive 21:33       59 415 live voxels     55 116 carve events    full: 0
                    509 scans, 0 dropped                       fold max  92.7 ms

  cloudm stage     median 0.0 ms   p95 0.1 ms   max 1.2 ms   0.3% of loop work
```

Operator report: *"i walked infront of it and now the point clouds disappear
and when i move from the spot which is great."*

**The one number that is not good enough yet:** the fold peaks at 223.9 ms
against a 100 ms scan interval at 170k voxels, and 28% of scans were dropped.
Dropping is the designed behaviour, and `submit()` no longer blocks, so it
costs responsiveness rather than control. The lever is `--cloud-voxel`: voxel
count for surfaces scales as `1/res^2`, so 0.06 should be about 2.25x fewer
and 0.08 about 4x. The 59k drive folded every scan.

---

## 7. WHAT THIS LAYER STILL IS NOT

**Nothing steers on it**, and that is checked rather than asserted:

```
  control_node_v3.py:557   self.cloud.submit(...)            the 3-D display map
  control_node_v3.py:560   self.grid.update(...)             the 2-D sensing grid
  control_node_v3.py:564   rays = self.grid.extract_rays_v2  <- the POLICY reads this
  control_node_v3.py:633   st = self.safety.filter(...)      <- the SAFETY LAYER reads this
```

The same scan goes to both and nothing ever reads back out of the cloud. It is
a leaf. So none of this changed how the tank avoids anything, for better or
worse.

**It never invents geometry.** A space hidden behind a person stays unknown and
undrawn until it is actually measured. Only direct observation may claim to
know what is in a space, which is CLAUDE.md 20.3's rule.

---

## 8. VERIFIED, AND WHAT IS NOT

**Verified:** `run_all_tests.py` 16 passed on the Mac, the DGX and the Jetson;
`verify_fixlists.py` 174 checks on the Mac and the DGX; `tests/test_cloud_map.py`
173 checks including a synthetic ray-cast LiDAR, because occlusion cannot be
expressed by listing points. The tests that carry the argument:

- an empty room gives an empty map, always
- **a crate's shadow survives 65 scans of not being seen**, and its look
  counter does not move while it is hidden, which is the discriminator the
  reverted 20.21 fix did not have
- a person crossing at 1.2 m/s never publishes one voxel, and a peak-hits
  counter proves it is probation doing it rather than the sensor missing them
- a crate carried away leaves no ghost
- a thin object grazed one scan in five publishes and stays published
- with no heading the map builds and never carves, which is a refusal to guess
  a viewpoint

**NOT verified:**

- **the colour half is built but not confirmed against a real camera here.**
  Since this document was first written, `colour_fusion.py`, `camera_link.py`
  and `pi_camera_node.py` landed with `tests/test_colour_fusion.py`, and the
  `a` byte was corrected as described in section 4. What is written above is
  the geometry half. Whether a real pixel has reached a real voxel on the
  robot is not something this document can claim, and section 4's blend factor
  is the first thing to check if the colour looks washed out.
- **the fold cost at office scale.** 170k voxels already drops 28% of scans on
  the Orin, and `OFFICE_PLAN.md` estimates an office floor at 0.8M to 5.4M
  voxels at 4 cm.
- **the `--cloud-voxel 0.06` run**, which is the immediate next measurement.
