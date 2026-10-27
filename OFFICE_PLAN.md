# OFFICE_PLAN.md - driving the whole office, and why the training rooms must NOT become office-sized

Written 2026-09-03, in answer to: *"im also thinking of making the rooms super
big. i want my tank to go around the office and drive from one end to the other.
i will drive manually and capture the map layout of the office and then use that
to have the tank drive automatically by itself anywhere in that office. the
office is a large one floor building, so it should be able to drive for a long
duration."*

**NOTHING IN THIS DOCUMENT IS BUILT.** It is a sizing argument, a set of
measurements, and a build order. Every number below was measured on the DGX
against this repo's real modules unless it is explicitly labelled ARGUMENT.
Section 11 is the honest split.

Companion reading, in this order: `CLAUDE.md` 22 and 25 (the simulator and the
robot showing the policy different worlds is this project's recurring fault),
21.4 and 22.12 (why nothing heavy runs on the control thread), 14.6 (importing
a pre-scanned room, which is the seam this plan sits on), and `REALSENSE_PLAN.md`
section 0 (the same rule, one phase later).

---

## 0. THE SHORT VERSION

**The office is a PLANNER and MAP problem. It is not a policy problem, and
growing the training rooms to office size would cost a retrain, several days of
GPU, and about 70 GB of grid memory to teach the policy something it already
cannot perceive.**

The one measurement that settles it. Put the tank on the centreline of a 2.44 m
corridor, the real width from `drive_v3_2026-08-24_20-33-56` (CLAUDE.md 25.1),
and compute every one of the 63 ray entries exactly:

```
                    corridor         max |ray difference| vs a 40 m corridor
   middle of a 4 m room                    1.0000 m       23 of 63 rays differ
   middle of a 5 m room                    0.5000 m       21 of 63
   the real 5.84 m corridor                0.0800 m        9 of 63
   middle of a  6 m corridor               0.0000 m        0 of 63
   middle of a  7.5 m room (ROOM_MAX_M)    0.0000 m        0 of 63
   middle of a 12 m corridor               0.0000 m        0 of 63
   middle of a 40 m corridor               0.0000 m        0 of 63
```

**From more than 3 m inside a corridor of this width the fan is BIT-IDENTICAL
whether the corridor is 6 m long or 40 m long.** The geometry is exact and it
is one line: a ray at angle `t` off the nose hits the side wall at
`1.22 / |sin t|`, which is inside the 3.0 m clip for every `|t| >= 24.0 deg`,
and every ray inside 24 deg is already pinned at the clip. Repeated 0.5 m off
the centreline: still 0 of 63.

`ROOM_MAX_M` is already 7.5. **The training set already contains, exactly, the
observation an office corridor produces.** What it does not contain is the
DURATION of that state, and duration is bought with longer EPISODES, which
measured free, not with bigger ROOMS, which measured expensive.

The three things that actually have to change are downstream of the policy:

| | today | at office scale | section |
|---|---|---|---|
| planner | 10 cm grid, `build_route` ON the control thread | 0.8 to 9 s per call at 50 to 100 m, on a DGX; 4 to 8x that on the Jetson | 3 |
| world map | `MAX_EXTENT_M` **80.0 m**, then `MemoryError` | a 100 m office is REFUSED, measured | 2, 5 |
| localisation | FAST-LIO2 only, no loop closure, no relocalisation anywhere in the repo | drive 80 m out and back and the two ends will not meet | 5 |

> **THE RULE THIS DOCUMENT IS BUILT ON: before scaling a system, find the
> component whose observation actually changes. The policy's observation does
> not change between a 6 m corridor and a 40 m one, so scaling the policy's
> world buys nothing. The planner's, the map's and the estimator's all do.**

---

## 1. THE POLICY'S WHOLE WORLD IS ABOUT 3 METRES

All of this is read off the code, not remembered.

| constant | value | where | what it bounds |
|---|---|---|---|
| `RAY_MAX_M` | **3.0 m** | `sim/tank_spec_sim.py:338` | 50 fan rays and 13 rear sectors, clipped |
| `LOW_RAY_MAX_M` | 1.5 m | same, line 397 | the low channel, currently OFF (22.6) |
| `LOOKAHEADS_M` | **(0.5, 1.2) m** | `sim/tank_task.py:150` | both waypoints the policy chases |
| `GRID_RES_M` | 0.05 m | spec | collision and sensing grid |
| `PLAN_RES_M` | 0.10 m | spec | the wavefront grid |
| `obs[0]`, `obs[3]`, `obs[10]` | `d / RAY_MAX_M`, `.clamp(max=1.0)` | `tank_task.observations()` lines 1482, 1503 | every distance the policy reads |

Three of the 258 dims carry the goal, and `obs[10]` is the distance one. It is
`hypot(gdx, gdy) / 3.0` clipped at 1.0. **Measured at reset in today's worlds
it is already saturated on 13.7 to 18.4 percent of environments**, while
`obs[0]` saturates on 0.0 percent because the waypoint is never more than 1.2 m
away.

The network is a `[128, 128, 64]` ELU MLP with one frame of ray history and no
recurrent state (CLAUDE.md 3, 4, 13.3). **A memoryless policy fed an unchanging
observation emits an unchanging action.** There is no internal state to drift
over 30 m that would not equally drift over 6 m. That is ARGUMENT, not
measurement, and section 6 says what would test it.

---

## 2. GRID AND MEMORY SCALING, AND WHERE IT STOPS BEING VIABLE

### 2.1 What training actually uses

`train_v2.py` never passes `n_cells`, so it takes `tank_env_v2.py:52`'s default:

```
   tank_env_v2.TankVecEnv   n_cells = 160     <- what every training run uses
   expert_gate.py:224       --n_cells 160
   play_v2.py:256           n_cells = 160
   sim.tank_task.TankTask   n_cells = 140     (the class default; nothing uses it)
```

160 cells at `GRID_RES_M` 0.05 is an **8.0 m square**, and `ROOM_MAX_M` 7.5
fills it.

### 2.2 The grid is SQUARE, and that is what makes long rooms expensive

`WorldGen` allocates `(B, n, n)`. A corridor is a thin rectangle inside a
square lattice, so the cost is set by the LONG side and paid over the whole
square:

```
  longest room side   n_cells needed   cells   useful fraction of a 2.4 m corridor
             7.5 m              158      25k                             28.8%
            12.0 m              248      62k                             18.7%
            20.0 m              408     166k                             11.5%
            30.0 m              608     370k                              7.8%
            50.0 m             1008    1016k                              4.7%
```

### 2.3 Memory, computed from the actual tensors

`WorldGen` holds `static`, `truth`, `map`, `thin_static` (bool) plus
`height_static`, `height` (float32). `TankTask` holds `geo` at `n` and the plan
field at `n/2`, both float32. Per environment:

```
  n_cells  room     world_gen   tank_task   per env      x64      x4096
      160  8.0 m       0.31 MB     0.13 MB   0.44 MB   0.03 GB    1.8 GB
      320 16.0 m       1.23        0.51      1.74      0.11       7.1 GB
      640 32.0 m       4.92        2.05      6.96      0.45      28.5 GB
     1000 50.0 m      12.00        5.00     17.00      1.09      69.6 GB
     2000 100.0 m     48.00       20.00     68.00      4.35     278.5 GB
```

That is the grids alone. It excludes the PPO rollout buffers, the observation
tensor, `SimOccupancyGrid`, and the wavefront solver's own working set, which
`TankTask.FIELD_CHUNK = 512` already caps near 0.5 GiB at 160 cells "regardless
of fleet size" and which grows as `n^2` with everything else.

**A Colab T4 is 16 GB. A 16 m training world at 4096 envs is 7.1 GB of grids
before PPO has allocated anything. A 32 m world does not fit on any single
consumer card. A 50 m world is 70 GB.**

### 2.4 Throughput, MEASURED

64 envs, `TankTask` built and stepped exactly as `expert_gate.run_level` does,
DGX Spark CPU (its GPU was occupied by another job, so these are CPU numbers
and the RATIOS are the point, not the absolutes):

```
  n_cells  room      reset   step ms   env-steps/s   process RSS
      160  8.0 m     0.65 s     74.0           864        638 MB
      240 12.0 m     1.77 s    117.3           546        776 MB
      320 16.0 m     3.44 s    150.0           427        965 MB
      480 24.0 m     7.61 s    204.8           313       1485 MB
      640 32.0 m    12.91 s    322.9           198       2267 MB
```

Two separate scalings, and they are not the same shape:

- **`step` grows sublinearly in cells**: 16x the cells costs 4.4x the step,
  because most of a step is per-environment work, not per-cell work.
- **`reset` grows superlinearly**: 4x the side costs **20x** the reset. Two
  causes, both findable in the code. The wavefront's own iteration bound is
  `2*(h+w)+16`, linear in the side, over an `n^2` grid. And
  `WorldGen.sample_free` (line 664) is a **python loop over environments with a
  `.cpu().numpy()` of the full `(n, n)` occupancy per call**, called six times
  per environment per reset (one spawn plus `MAX_GOALS` = 5 goals). At 640
  cells that is 410 kB copied 6 times per env, or 157 MB of host copies for a
  64-env reset.

> **The rule: when a cost has two terms that scale differently, measure both.
> "Bigger rooms cost more per step" is true and it is the small half. The reset
> path is where a bigger room actually bites, and it is a python loop nobody
> has had a reason to look at.**

### 2.5 The verdict on training room size

| room | n_cells | 4096-env grid memory | throughput vs today | verdict |
|---|---|---|---|---|
| 7.5 m (today) | 160 | 1.8 GB | 1.00x | **keep** |
| 12 m | 248 | 4.3 GB | 0.63x | affordable, and section 6 argues it buys almost nothing |
| 16 m | 320 | 7.1 GB | 0.49x | fits a 16 GB card only just; roughly doubles a 30 h run |
| 24 m | 480 | 15.9 GB | 0.36x | does not fit a T4 at all |
| 50 m | 1000 | 69.6 GB | ~0.15x, extrapolated | not viable |

---

## 3. THE PLANNER AT OFFICE SCALE

### 3.1 The measurement

A synthetic one-floor office at 5 cm: a 2.4 m spine corridor, 6 m rooms off
both sides, partition walls with 1.0 m doorways, and scattered furniture.
`world_planner.build_field` and `build_route` are the real functions; medians of
three, DGX Spark, numpy 2.5.2.

```
 extent   plan_res   plan cells   build_field   wavefront   build_route   route_from
    8 m       0.10      80x80         0.2 ms       2.7 ms        2.8 ms      0.10 ms
    8 m       0.20      40x40         0.1          0.9           1.0         0.06
   16 m       0.10    160x160         0.5         18.8          19.5        0.26
   16 m       0.20      80x80         0.3          3.9           4.2        0.14
   30 m       0.10    300x300         1.9        151.4         177.4        0.55
   30 m       0.20    150x150         1.0         19.2          20.1        0.28
   50 m       0.10    500x500         5.1        886.5         809.2        0.96
   50 m       0.20    250x250         2.7         78.5          81.1        0.47
  100 m       0.10  1000x1000        19.8       8048.0        9000-16600    13.7
  100 m       0.20    500x500        10.6        679.4         708.4        4.65
```

The 100 m / 10 cm `build_route` figure is quoted as a RANGE because it was
re-measured six times across contended runs and landed between 9.0 and 16.6 s.
Everything else was stable to a few percent.

The scaling is close to `n^3`: the wavefront is a sequence of whole-grid minima
(`O(n^2)` each) run for `2*(h+w)+16` iterations (`O(n)`).

### 3.2 THE JETSON IS 4 TO 8x SLOWER THAN THIS TABLE

CLAUDE.md 22.12 measured the same two functions on a real 8 m map ON THE JETSON:
`build_field 0.73 ms, plan_to 22.2 ms`. The same extent here measures
`build_field 0.2 ms, build_route 2.8 ms`. So the machine factor is **3.7x on
`build_field` and 7.9x on the wavefront**, and every number in section 3.1 is a
LOWER BOUND for the robot by roughly that much:

```
                        DGX measured   x4      x8      what it means on the tank
  30 m map, 10 cm            177 ms   0.71 s  1.42 s
  50 m map, 10 cm            809 ms   3.24 s  6.47 s   longer than a whole
                                                       FIELD_REBUILD_S period
  50 m map, 20 cm             81 ms   0.32 s  0.65 s
 100 m map, 20 cm            708 ms   2.83 s  5.66 s
```

### 3.3 AND IT IS STILL ON THE CONTROL THREAD

This is the part that matters most and it is easy to miss, because CLAUDE.md
22.12 reads like the problem was solved.

`control_node_v3.py:593` calls `self._replan(...)` every `WAYPOINT_EVERY = 5`
steps, and `_replan` (line 883) calls `wp.build_route` inline at line 952
whenever the cache is older than `FIELD_REBUILD_S = S.REPLAN_PERIOD_S = 2.0 s`.

**22.12 reduced the FREQUENCY of the block from 6.6 Hz to 0.5 Hz. It did not
move the block off the thread, and it did not bound its DURATION.** At 8 m
that was the right call: 22.5 ms once every 2 s is 1.1 percent of the thread.
At 50 m on the Jetson it is a single blocking call of **3 to 6 seconds**, which
is 30 to 60 times worse per event than the 99.7 ms that CLAUDE.md 21.4 calls
"the single worst driving defect in its history", with the motor board latched
on its last command for every millisecond of it (16.12: no timeout, no deadman).

`route_from`, the cheap half, is called every 5 steps at 10 Hz and its cost
grows with ROUTE LENGTH rather than map size, because `wf.descend` walks the
whole route in python and `wf.waypoints` walks it again for the string pull:

```
   50 m office, plan_res 0.10, one goal, robot walked back along the route

   route length   descend   decimate   waypoints   route_from total
         2.0 m     0.02 ms    0.00 ms     0.03 ms         0.06 ms
         8.0       0.08       0.01        0.10            0.19
        18.0       0.17       0.02        0.20            0.41
        28.1       0.26       0.02        0.30            0.61
        38.1       0.35       0.03        0.40            0.81
        46.0       0.42       0.04        0.47            0.97
```

At 10 Hz and a 46 m route that is 9.7 ms per second of control thread on the
DGX, so 39 to 78 ms per second on the Jetson: 4 to 8 percent, real but
survivable. **It is `build_route` that has to move, not `route_from`.**

### 3.4 A COARSER GLOBAL GRID, MEASURED FROM BOTH SIDES

Dropping the ROUTE grid to 20 cm while keeping 5 cm for the map the rays read
buys a factor of **10** (50 m: 809 ms to 81 ms). Three things had to be checked
before proposing it, and one of them failed.

**Waypoint bearing, the 3 deg bar** that `tests/test_waypoint_bearing.py`
holds both generators to (CLAUDE.md 13.1). Empty 12 m room, 72 goals on a
4 m circle:

```
   plan_res 0.05 m   median 0.21   p90 0.36   MAX 0.39 deg
   plan_res 0.10 m   median 0.28   p90 0.72   MAX 0.73 deg
   plan_res 0.20 m   median 0.62   p90 1.12   MAX 1.50 deg
   plan_res 0.25 m   median 0.68   p90 1.84   MAX 2.20 deg
```

**PASSES.** The string pull re-anchors on a line-of-sight point and the
waypoints are interpolated along the polyline in continuous metres, so the cell
size never reaches the bearing directly. 20 cm is 1.50 deg worst against a 3 deg
bar.

**Geodesic length agreement**, 200 random starts on the 50 m office, same goal:
20 cm reads a median **0.217 m shorter** than 10 cm, p90 -0.117, worst -0.417.
Route refusals 11 of 200 against 13 of 200. Negligible for the reward (which
uses the SIM's own 5 cm field, not this one) and for the stall watcher, whose
`STALL_PROGRESS_M` is 0.15 m.

**Footprint inflation, and this is the one that FAILED.**
`world_planner.build_field` calls `wf.inflate(occ, footprint_m / plan_res)`.
`wf.disc_offsets` takes a radius in CELLS, and `FOOTPRINT_RADIUS_M` is 0.1797:

```
   plan_res 0.05   radius 3.59 cells   disc 37 cells   0.15 m of reach
   plan_res 0.10   radius 1.80         disc  9         0.10 m
   plan_res 0.20   radius 0.90         disc  1         0.00 m   <- COLLAPSES
   plan_res 0.25   radius 0.72         disc  1         0.00 m   <- COLLAPSES
```

**Below one cell of radius the inflation vanishes entirely and the route stops
knowing the robot has a body.** Measured as minimum clearance of the planned
path from the nearest occupied 5 cm cell, 80 starts on the 50 m office:

```
   plan_res   footprint_m    worst    p5   median    refusals
       0.10          0.18    0.191  0.191   0.191     1 of 80
       0.20          0.18    0.121  0.121   0.150     1 of 80   <- under the body
       0.20          0.20    0.191  0.191   0.291     1 of 80   <- FIXED
       0.20          0.30    0.321  0.321   0.350     2 of 80
       0.25          0.30    0.262  0.262   0.337     2 of 80
   the tank needs SWEPT_RADIUS_M 0.2080 m to pivot, FOOTPRINT_RADIUS_M 0.1797 to sit
```

The fix is one number and it is not a hack: **at `plan_res` 0.20 pass
`footprint_m = 0.20`**, which restores the worst clearance to 0.191 m,
identical to the 10 cm grid, at a tenth of the cost. The general form is
`footprint_m = max(FOOTPRINT_RADIUS_M, plan_res)`, so the inflation can never
round to zero cells.

> **The rule: a radius expressed in CELLS silently becomes zero when the cell
> grows. `wf.inflate` cannot tell "this robot has no width" from "your grid is
> too coarse to say so", and the failure is a route that hugs walls while every
> test still passes. Any constant that is a physical length divided by a
> resolution needs a floor on the quotient, not just on the length.**

Note the table is not monotonic: 0.25 m scores BETTER than 0.20 m at the same
footprint. That is coarse-cell quantisation, not a real ordering, and it is
recorded here so nobody reads it as a reason to prefer 0.25.

### 3.5 What the planner change should be

Two changes, and the first is worth more than the second:

1. **Move `build_route` off the control thread.** Same pattern as
   `cloud_map.submit()`: the control thread hands a snapshot to a worker and
   keeps driving on the previous `RouteField` until the new one lands.
   `route_key` (world_planner.py:180) already exists and already covers the
   goal, the geofence, the through-unknown flag AND the map origin and shape,
   so the staleness question is already answered in code. The control thread's
   cost becomes the `codes()` copy, which is 1.0 MB at 50 m.
   **Build it switchable, exactly as 22.12's fix was, so one drive can A/B it.**
2. **`PLAN_RES_M` 0.10 to 0.20 for the WORLD planner only**, with
   `footprint_m = max(FOOTPRINT_RADIUS_M, plan_res)`. The 5 cm map that
   `ray_extractor_v2` and the policy read does not change, and neither does
   `sim/tank_task`'s own 10 cm plan grid, which trains the policy and is only
   ever 8 m across.

Do 1 before 2. A 6 second block is a safety problem; a 10 cm grid is only a
performance one.

### 3.6 THE GEOFENCE IS NOT A PROBLEM, and it was worth checking

`world_planner._fence_mask` builds a full `meshgrid` over the plan grid and
loops over polygon edges in python, on every `build_field`. That reads like it
should be expensive at office scale. Measured:

```
 extent  plan_res  plan cells   no fence   circle   poly 4   poly 12   poly 40
   16 m      0.10     160x160      0.6 ms   0.6 ms   0.7 ms    0.9 ms    1.6 ms
   30 m      0.10     300x300      1.9      2.0      2.3       3.1       5.9
   50 m      0.10     500x500      5.1      5.4      6.4       8.7      16.8
   50 m      0.20     250x250      2.6      2.7      3.0       3.5       5.4
```

A 40-vertex polygon fence over a 50 m office costs 11.7 ms above the baseline.
Leave it alone. Reported because a negative result stops the next session
optimising it.

---

## 4. cloud_map AT OFFICE SCALE

### 4.1 The sizing

`VOXEL_M` 0.04, `MAX_VOXELS` 400 000. Voxel count is visible SURFACE area over
voxel face area: floor plus ceiling plus walls times height. Ceiling height
2.7 m, and both floor and ceiling counted, which makes these UPPER bounds
because the L2's 157.5 deg rear blind arc and its 32 deg down tilt mean the
ceiling is only partly swept.

```
  space                        area m2  wall m     v=4cm    v=6cm    v=8cm   v=10cm
  the real 2.44 x 5.84 corridor     14      17     0.05M    0.02M    0.01M    0.01M
  a 6 x 5 m room                    30      22     0.07M    0.03M    0.02M    0.01M
  small office, 20 x 15 m          300     260     0.81M    0.36M    0.20M    0.13M
  mid office,   40 x 25 m         1000     700     2.43M    1.08M    0.61M    0.39M
  large office, 60 x 40 m         2400    1400     5.36M    2.38M    1.34M    0.86M
```

**Plainly: yes, it blows the cap, by 2x for a small office and 13x for a large
one.** The corridor the tank drives today settles at about 50 000 voxels, which
is exactly what the constant's own comment predicts ("four times what a room
this size settles at").

### 4.2 But the cap is a tripwire, not a memory budget, and the memory is fine

Measured on the real class, feeding random surface points until the count is
reached:

```
     voxels   RSS delta   bytes/voxel   fold of 20k points   delta() call
    102 372        6 MB            61              0.7 ms        0.02 ms
    400 509       10 MB            25              0.8            0.03
  1 002 054       19 MB            19              1.1            0.03
  2 002 050       36 MB            18              1.7            0.03
```

**2 million voxels is 36 MB and folds a scan in 1.7 ms**, against the 2 to 3 ms
the header already records for 20 000 points and a 100 ms scan interval. Memory
and CPU are not the constraint. The constant's comment is right that reaching
400 000 in a ROOM means something is wrong; it is simply not true of a BUILDING.

### 4.3 The wire is the real limit

`MAX_PER_FRAME` 24 000 at `MAP_HZ` 2.0 is 48 000 voxels/s and 288 kB/s:

```
  the corridor      0.05M voxels     1 s to fill a fresh client    0.3 MB
  20 x 15 m office  0.81M           17 s                           4.9 MB
  40 x 25 m         2.43M           51 s                          14.6 MB
  60 x 40 m         5.36M          112 s                          32.2 MB
```

The append-only cursor means each client pays that once, not every frame, which
is exactly the property the header was designed for. Two minutes to paint a
whole building on first connect is acceptable; 32 MB to a phone on a
hotspot may not be.

### 4.4 The sizing recommendation

| what | value | why |
|---|---|---|
| `--cloud-voxel` | **0.08 m** for an office session | 0.61M voxels for a 40 x 25 m floor, 1.34M for 60 x 40 m. Halving the resolution quarters the count, and at 8 cm a doorway is still 9 voxels wide |
| `MAX_VOXELS` | **2 000 000** | measured at 36 MB and a 1.7 ms fold; keeps the tripwire above the honest office count at 8 cm and still catches a smear |
| `MAX_PER_FRAME` | leave at 24 000 | the fill time is a one-off per client |

**Say the tripwire out loud when it changes.** The whole reason 26.3 declined
to raise the cap was that the constant's own comment records it as a signal,
not a budget. Raising it for a building is legitimate; raising it silently is
how the signal gets deleted. Whatever it becomes, `_cloud_health()` (26.2) is
what makes reaching it visible, and that must ship first.

**Another agent is adding deletion and colour to `cloud_map.py` in this same
session. Nothing above is a code proposal for that file. It is the sizing
argument, and colour makes it worse: an RGB triple per voxel is at least 3 more
bytes on the wire, so section 4.3's numbers grow by 50 percent.**

---

## 5. LOCALISATION IS THE REAL BLOCKER

### 5.1 What the stack does today, established by reading it

```
   FAST-LIO2                 tightly coupled LiDAR-inertial odometry against an
                             ikd-tree map it builds as it goes. NO loop closure,
                             NO pose graph, NO global optimisation.
   world_map.WorldMap        accumulates in "the dock frame", which is whatever
                             pose FAST-LIO happened to boot at
   save_map / load_map       control_node_v3.py:1354 and :1350
   import_cloud + seed_free  world_map.py:372 and :304
   relocalisation            NONE. A grep across every .py and .js in this repo
                             for relocalise / localize-against / ICP / NDT /
                             loop closure returns nothing but log strings.
```

**`_cmd_load_map` swaps `self.world` wholesale and applies NO transform.** A
saved map is therefore only correct if the tank boots at the same pose, to the
centimetre and to the degree, as the session that made it. FAST-LIO sets its
world frame from its first scan and CLAUDE.md 11.3 defect 1 records that its
gravity alignment is commented out, so even the tilt of that frame is inherited
from the mount rather than from gravity.

### 5.2 What that costs at office scale

A boot yaw error rotates the whole map about the boot pose. The lever arm is
just `L * sin(theta)`:

```
   boot yaw error     at 10 m    at 20 m    at 50 m    at 80 m
        0.5 deg        0.09 m     0.17 m     0.44 m     0.70 m
        1.0 deg        0.17       0.35       0.87       1.40
        2.0 deg        0.35       0.70       1.75       2.79
        5.0 deg        0.87       1.74       4.36       6.97
```

The corridor the tank drives is 2.44 m wide, so the tank has about 1.1 m of
lateral margin either side. **One degree of boot yaw error puts the far end of
an 80 m building 1.4 m out, which is more than the whole corridor's margin.**

And that is before drift. FAST-LIO2 accumulates error monotonically because
nothing ever corrects it; the standard figure for a scan-matching LiDAR odometry
indoors is a fraction of a percent to a percent of distance travelled. **This
project has never measured its own drift rate, so that range is ARGUMENT.** At
0.5 percent an 80 m out-and-back returns 0.8 m from where it started, which is
16 cells of a 5 cm map and again comparable to the corridor's margin.

### 5.3 What the map does when the pose is wrong, and what it does when the pose is huge

Two failure modes, and both are already coded, which is the good news:

```
   safety.SafetyConfig.max_plausible_jump  0.30 m, LATCHES ON ONE SAMPLE
   world_map.MAX_EXTENT_M                  80.0 m, then MemoryError
```

Measured on the real class: a fresh `WorldMap` is 320 x 320 cells with origin
(-8, -8); `ensure_contains(45, 45)` grows it to 1120 x 1120; `ensure_contains
(-45, -45)` then raises

```
   MemoryError: world map would exceed 80.0 m; pose (-45.0, -45.0) is
   implausible - check for FAST-LIO divergence
```

**A one-floor office larger than 80 m in either dimension cannot be mapped
today.** Note the ceiling is on the SPAN, not on the distance from the dock, so
the practical limit is whether the whole building fits inside one 80 m box
containing the boot pose. Memory is not why:

```
   16 m map    320 x 320     0.6 MB in RAM     npz 0.00 MB   RLE wire   5.3 kB
   30 m        600 x 600     2.2 MB
   50 m       1000 x 1000    6.0 MB            npz 0.02 MB   RLE wire  53.1 kB
   80 m       1600 x 1600   15.4 MB            npz 0.06 MB   RLE wire 134.3 kB
  100 m       2000 x 2000   24.0 MB            REFUSED
```

15 MB and a 60 kB save file. **`MAX_EXTENT_M` is a divergence backstop wearing a
memory limit's clothes**, exactly like `MAX_VOXELS`, and it needs the same
treatment: raise it deliberately for a building, and keep the divergence signal
somewhere it is still audible. Raising it to 160 m costs 61 MB in RAM.

### 5.4 The architecture that solves it

This is the operator's own plan, made explicit and with the missing piece named.

```
  PHASE 1  SURVEY, once, manually
    drive the office in MANUAL, recording the LiDAR and IMU bag AND /Odometry.
    Nothing needs to be accurate here. It only needs to be complete.

  PHASE 2  RE-OPTIMISE, offline, on the DGX
    run a loop-closing SLAM over the recorded bag. FAST-LIO's own output is the
    initialisation; the output is a globally consistent cloud plus a pose graph
    whose two ends of every loop agree.
    THIS IS WHAT THE DGX IS FOR. REALSENSE_PLAN 18.2 already reserves it for
    exactly this class of work: offline reconstruction with no latency budget.

  PHASE 3  BUILD THE PRIOR MAP
    level the optimised cloud (floor_plane.py fits the plane, as it does live),
    world_map.import_cloud() for the walls, world_map.seed_free() to flood the
    interior, world_map.save() to maps/office.npz.
    ALL THREE OF THESE EXIST TODAY. This phase is the seam CLAUDE.md 14.6
    describes and it needs no new code.

  PHASE 4  LOCALISE against that map instead of building a new one
    ***THIS DOES NOT EXIST AND IT IS REAL NEW WORK.***
```

### 5.5 What phase 4 actually is

The standard shape, and the reason it is the right one here, is that it changes
nothing that already works:

```
   map  ->  odom  ->  base_link

   odom -> base_link     FAST-LIO, unchanged, high rate, smooth, drifts
   map  -> odom          a NEW low-rate correction from a scan-to-prior-map
                         matcher (ICP or NDT), 1 to 5 Hz, on its own thread
```

FAST-LIO keeps doing the only thing it is good at, which is producing a smooth
high-rate pose with no jumps. The matcher supplies the slowly-varying
correction that cancels the drift. The pose the planner and the policy read
becomes `map -> base_link`.

Five things that will bite, each with a precedent in this file:

- **The correction must NEVER be spliced into the stream `SafetyLayer.feed_pose`
  sees.** `max_plausible_jump` is 0.30 m and latches on one sample. A
  relocalisation that snaps the pose 0.5 m sideways is indistinguishable, to
  that check, from the 9791 m divergence it exists to catch. Either feed the
  raw FAST-LIO stream to the safety layer and the corrected one to the planner,
  or slew the correction in at under 0.30 m per sample. **CLAUDE.md 26.4 item 2
  already records the `diverged` latch firing on 82.7 percent of steps in an
  untracked 2026-08-28 drive, so this check is currently over-sensitive before
  anyone adds a new source of jumps to it.**
- **It is a fourth clock.** CLAUDE.md 15.4, 20.23 and REALSENSE_PLAN 16.2 are
  all the same bug. The matcher's correction has an age, that age has to be
  measured rather than assumed, and the thing that ages it has to use the same
  clock the thing being aged came from.
- **It must be able to say "I do not know where I am".** A matcher that has
  lost the map and reports a confident wrong pose is worse than one that
  reports nothing, and the control node already has the vocabulary for it
  (`"no localisation yet"`, control_node_v3.py:1330).
- **The initial pose is an operator input.** Click on the console map, or dock
  at a known mark. There is no way to derive it, and guessing it is how a
  correct map produces a confidently wrong drive.
- **The prior map must stay a PRIOR.** Curriculum levels 6 and 7 exist because a
  stored map is always wrong: chairs move, doors close. `COLD_START_FRAC` is
  1.0 and the rolling grid keeps sensing regardless (CLAUDE.md 14.6's two
  constraints, which still hold word for word).

### 5.6 Why this is the blocker and not the planner

The planner problem is arithmetic and it has a known fix in section 3. The
localisation problem changes what "the goal is at (43.2, 8.7)" MEANS. Without
it, every one of section 3's routes is computed on a map that is slowly sliding
out from under the robot, and the failure mode is a tank that drives confidently
into a wall it believes is a metre to the left.

> **The rule: the map and the planner are downstream of the pose. Fixing them
> first produces a system that is precisely, efficiently, and repeatably wrong.
> Measure the drift before building anything on top of it.**

---

## 6. WHAT THE TRAINING PLAN SHOULD ACTUALLY CHANGE

Section 0 shows the fan cannot tell a 6 m corridor from a 40 m one. So the
argument for changing training is NOT "the policy has never seen a long
corridor". It has, at every level, since `ROOM_MAX_M` was set. The honest
arguments are narrower, and each one comes with a constant and a derivation.

### 6.1 What today's generator produces, measured

`sim/world_gen.py` at level 3, 1536 rooms:

```
   short side   median 2.90   p10 2.00   max 3.95 m
   long side    median 5.40   p90 7.05   max 7.45 m
   aspect       median 1.81   p90 2.84   max 4.08
   rooms with a long side >= 10 m       0.0%   (ROOM_MAX_M is 7.5)
   rooms with aspect >= 3.0             7.3%
   goal legs    median 1.51   p90 3.20   max 6.53 m,  3.85 goals per episode
   whole route  median 6.62   p90 9.84   max 11.33 m
   partition walls per room             exactly ONE, at level >= 1
```

Against the real drive (CLAUDE.md 25.1): legs 0.78, 1.53, 1.32, 1.55, 1.63,
2.20, 2.11, **median 1.55 m**, in a 2.44 x 5.84 m corridor.

**The leg distribution is already right for the room the tank drives.** Sim
median 1.51 against real 1.55. Section 25's room fix worked. What the office
adds is not longer LEGS, it is more legs in a row without a reset.

### 6.2 THE FOUR CHANGES, in order of value

**1. LONGER EPISODES. This is the one that matters and it measured FREE.**

```
   n_cells 160, episode_steps 3000:   81.1 ms/step   789 env-steps/s
   n_cells 160, episode_steps 9000:   72.4 ms/step   884 env-steps/s
   n_cells 320, episode_steps 3000:  152.7 ms/step   419 env-steps/s
```

Tripling the episode is within run-to-run noise, and if anything faster,
because `reset` is the expensive path (section 2.4) and a longer episode resets
less often. Doubling the ROOM costs 47 percent of throughput.

Today's budget, computed from the spec:

```
   EPISODE_STEPS 3000 = 60 s
   route budget = 3000 * 0.02 * ROUTE_TIME_FRAC 0.75 = 45.0 s
   which at V_MAX / PATH_RATIO_EST is 11.83 m of route for ONE goal
```

**Propose `EPISODE_STEPS` 3000 -> 6000 (120 s).** Derivation: the operator's
ask is "drive for a long period and not falter", and the thing that tests it is
consecutive goals without a reset. At 6000 steps the budget is 90 s, which fits
`MAX_GOALS` = 5 legs at today's median 1.51 m with room for the detours the
0.75 fraction exists to cover, and it fits a single 23.9 m leg if one is ever
drawn.

Two consequences to watch rather than assume:

- The curriculum promotes and demotes ONCE PER EPISODE (`tank_env_v2.py`), so
  doubling the episode halves the curriculum's clock. A run that reached the
  level-4 ceiling by iteration 600 (CLAUDE.md 21.1) would reach it near 1200.
  **Budget iterations against episodes completed, not against iterations.**
- `gamma` and `lam` are per 80 ms decision (CLAUDE.md 13.3) and give an 8 s
  value horizon. Episode length does not touch that, and it should not: an 8 s
  horizon against a 0.190 m perceive-decide-stop chain is the thing 13.3
  derived.

**2. MORE PARTITIONS, so a room becomes a floor plan.** `_partition_with_door`
draws exactly ONE wall at level >= 1 (`world_gen.py:428`). A 7.5 m room with
three partitions is four rooms and three doorways in the SAME 160-cell grid,
at no memory or throughput cost, and that is what makes a route have TOPOLOGY
rather than a single bend.

Propose drawing `n_part` partitions, derived rather than typed:

```
   n_part = clip(floor(long_m / 2.5) - 1, 1, 3)

   long_m 2.5 to 4.9  ->  1 partition   (as today)
   long_m 5.0 to 7.4  ->  2 partitions
   long_m 7.5         ->  3 partitions
```

2.5 m is the derivation: `ROOM_MIN_M` is 1.8 because the tank must be able to
pivot (0.416 m swept circle in 1.70 m of floor), and 2.5 m leaves that plus a
0.7 m doorway's approach. Below it the sub-rooms become traps rather than
lessons, which is the same test `_partition_with_door`'s own docstring applies
to the doorway width.

A JUNCTION is one vertical and one horizontal partition each with a door, which
falls out of the above for free once the axis is drawn per partition rather
than once per room.

**3. CROSS-ROOM GOALS, so a leg traverses rather than hops.** Goals are drawn
by `sample_free` uniformly over the whole room, so half of them land near where
the tank already is. Propose: with probability `CROSS_GOAL_FRAC = 0.5`, draw
the next goal from the third of the room furthest from the previous goal along
the LONG axis. Expected leg becomes roughly `0.6 * long_m`, so about 3.2 m
median instead of 1.51.

**Implement it by narrowing the cell range handed to `_sample_free_one`, NOT by
rejection.** `sample_free` is the measured slow path (section 2.4): a python
loop with a full `(n, n)` host copy per call, six calls per env per reset. A
rejection loop there multiplies the one cost in the reset path that already
scales badly.

**4. AN EXPLICIT CORRIDOR DRAW.** Today `short_m ~ U(1.8, 4.0)` and
`long_m ~ U(max(short, 2.5), 7.5)`, giving aspect >= 3.0 on only 7.3 percent of
rooms. Propose `short_m ~ U(1.8, 3.2)` and
`long_m ~ U(max(short_m, 2.0 * short_m), 7.5)`, which forces aspect >= 2.0 on
every room and puts the median near 2.6. Cost: zero. It is the same two
`rng.uniform` calls.

### 6.3 What should NOT change

- **`ROOM_MAX_M` stays 7.5 and `n_cells` stays 160.** Section 0 is the reason:
  the fan is bit-identical past 6 m of corridor, and section 2.5 prices the
  alternative at 4 to 40 GB and half the throughput.
- **`RAY_MAX_M` stays 3.0.** It is not a tuning value. `LOW_RAY_MAX_M`'s
  comment records the physics for the low channel; the main band's 3.0 m clip
  is what the 5 cm grid and the map decay support, and raising it is a full
  observation change plus a sensing-model argument nobody has made.
- **`LOOKAHEADS_M` stays (0.5, 1.2).** The planner supplies these and they are
  route-relative, so they are already scale-free.
- **`ARRIVAL_FACE_OFFSET_RAD` stays 0.0** (CLAUDE.md 16.11, decided).

### 6.4 The one thing bigger rooms WOULD test, and the cheaper way to test it

A memoryless policy in an unchanging observation cannot drift internally, but
the CLOSED LOOP can: a small systematic heading bias integrates over distance,
and 30 m of corridor is 30 m of integration where 6 m was 6.

That is measurable without a single GPU hour. **Drive the tank down the longest
straight hallway in the office, in AUTO, with a goal at the far end, and read
`analyse_drive.py` section 3.** It is the open-floor 180's sibling and it has
never been taken either. If the heading holds over 30 m it holds over 300; if
it does not, the fix is a deployment measurement, not a retrain, exactly as it
was in sections 22 and 23.

---

## 7. obs[10], AND WHETHER IT MATTERS

`obs[10] = hypot(gdx, gdy) / RAY_MAX_M`, clamped at 1.0
(`tank_task.py:1503`). What that reads:

```
   goal   1.0 m away ->  0.333
   goal   2.0 m      ->  0.667
   goal   3.0 m      ->  1.000  SATURATED
   goal  10.0 m      ->  1.000
   goal  30.0 m      ->  1.000
```

**Measured today**, at reset over 256 envs: saturated on **18.4 percent** of
level-0 envs, 13.7 percent at level 3, 16.8 percent at level 4. Averaged over a
leg, 2.1 percent of the leg is spent saturated and 11.5 percent of legs start
beyond 3 m. On a longer leg:

```
   a 12 m leg:  75% of it is driven with obs[10] pinned at 1.0
   a 30 m leg:  90%
```

### 7.1 Does it matter

**Probably not much, and that is ARGUMENT with a measured floor under it.**
Three reasons:

1. The channel exists as a SANITY REFERENCE, not as a controller.
   `chnages.md` section 7 added it because the policy "had NO concept of the
   goal at all" and so could not notice a wrong waypoint stream. Noticing needs
   the BEARING (obs 11, 12), which never saturates, far more than the distance.
2. The thing the policy actually steers on is the waypoint block, and CLAUDE.md
   22.4 measured that directly: on real observations, the waypoint block's
   influence on the yaw command is 0.933 rms for `model_3000` while the ray
   channels are lower and the goal block is not the driver.
3. The decision that needs a distance is deceleration, and that happens inside
   `ARRIVAL_RADIUS_M` 0.25 m, where `obs[10]` reads 0.083 and is at its most
   sensitive.

### 7.2 What would measure it

The ablation that CLAUDE.md 22.4 already validated as an instrument: replay a
real drive log through `model_3000` twice, once with `obs[10]` as logged and
once pinned at 1.0, and report the rms difference in `cmd_w` and `cmd_v`. That
replay reproduces the log's own commands to a median 0.031 rad/s against a
median command of 0.55, so it is an instrument rather than an argument. **One
afternoon, no GPU, no retrain.** Do that before proposing an observation
change.

### 7.3 What a log-scaled alternative costs

If a retrain is happening anyway, the drop-in is

```
   obs[10] = log1p(d) / log1p(D_MAX)          D_MAX = 50.0 m

   goal  1 m -> 0.176      goal 10 m -> 0.610
   goal  2 m -> 0.279      goal 20 m -> 0.774
   goal  3 m -> 0.353      goal 30 m -> 0.873
   goal  5 m -> 0.456      goal 50 m -> 1.000
```

It never saturates inside a building and it keeps resolution where it matters:
the derivative at 0.25 m is 4.6x the derivative at 3 m, so close-range
discrimination gets BETTER, not worse.

**The cost is exact and it is not negotiable:** it changes the observation, so
it is a full retrain, and `tank_runtime_v3.py` has to change with it or the
robot ships a different vector from the one the policy trained on. That is
CLAUDE.md 22's fault with the sign flipped, and `test_runtime_v3`'s 3e-8 parity
contract is what would catch it. **Do not change one side.**

---

## 8. WHAT ELSE BREAKS AT LONG DURATION

Ordered by how likely each is to end a drive.

### 8.1 The drive log, MEASURED, and it is the most certain of these

`step_logger.py` is append-only JSONL with **no rotation and no size cap.**
Measured on the three largest logs in `logs/`:

```
   drive_v3_2026-08-24_14-34-47   660 033 lines   920 MB   1393 bytes/step
   drive_v3_2026-08-23_23-35-45   251 117        298 MB   1188
   drive_v3_2026-08-24_02-46-03   159 140        196 MB   1234
```

At 50 Hz that is **60 to 70 kB/s, or 214 to 251 MB per hour of wall time**,
whether or not the tank is driving: CLAUDE.md 26.4 item 3 records two logs of
778 MB and 566 MB that are 93.9 and 80.7 percent ESTOP. A four hour office
session is about **1 GB**, and the Jetson's SSD is finite. Two fixes, and
neither needs a design:

- **rotate at a size**, one file per 256 MB, numbered
- **throttle the per-step record when nothing is happening.** The `tms`
  breakdown, the `i2c` counters and the ray block do not need 50 Hz while the
  mode is IDLE or ESTOP.

The cheap version is the second one alone, because it targets exactly the
93.9 percent that is currently pure waste.

### 8.2 The `diverged` latch, ALREADY BITING

CLAUDE.md 26.4 item 2: 82.7 percent and 34.8 percent of steps `diverged` on two
untracked 2026-08-28 drives. Every trip latches and needs a human to clear the
estop. **A long unattended drive across an office cannot survive a check that
fires on 82.7 percent of steps**, and section 5.5 wants to add a relocalisation
correction to the same stream. This is sampled and not diagnosed, and CLAUDE.md
16.7's rule applies: a drive log says SOMETHING is wrong, not WHAT. Diagnose it
before the office drive, not during.

### 8.3 The stall watcher over long legs

`stall_watch.STALL_WINDOW_S` is 8.0 s and `STALL_PROGRESS_M` is 0.15 m of
geodesic fall. Both are fine at office scale and for a good reason: the test is
on the GEODESIC, which falls at the driving speed regardless of how far away
the goal is. A tank making 0.15 m/s covers 0.15 m in one second, so the margin
is 8x.

Two things do change:

- **`route_from` refusals now break the gate's input, not the gate.** The gate
  is `wants_to_move`, which is about the task (20.22), so a route that
  disappears while the field is being rebuilt in a worker thread (section 3.5)
  still counts as wanting to move. That is correct and it is the lesson 20.22
  paid for. Preserve it when threading the planner.
- **The escape is bounded to 0.18 m of reverse at 0.10 m/s** because the rear
  is unguarded by the safety layer and blind over 157.5 deg. In a 2.4 m
  corridor that is the right size. In an open office floor it is not obviously
  enough, and there is no evidence either way: the escape has fired on
  hardware exactly once (23.3).

### 8.4 The geofence at office scale

Measured cheap (section 3.6). What DOES change is that `Geofence` defaults to
`r = 4.0` for a circle, which is a room-sized number, and a building wants a
polygon with tens of vertices. `_fence_mask` handles that at 16.8 ms worst on a
50 m grid. **The operational risk is not cost, it is that a fence drawn for one
room silently confines a building drive**, and the failure reads as
"unreachable" with no indication why. `world_planner` already returns a reason
string for every refusal and `_fence_mask` is applied inside `build_field`, so
the reason exists; make sure the console shows it.

### 8.5 Battery

CLAUDE.md 26.5 has this in full and it is not repeated here except for the one
line that matters at long duration: **every voltage guard in the tree is a LOW
guard sized for 3S and there is no HIGH guard anywhere**, and on the new 4S pack
`10.00 V` and `11.00 V` are 2.50 and 2.75 V per cell, which is deep
over-discharge that all three scripts would call fine. A long office drive is
precisely the case that reaches those numbers. Fix the guards before the
duration test, not after.

The energy question is separate and unmeasured: nothing in this project has ever
recorded a run-time-to-empty. **The measurement is free and it is a byproduct of
the first long drive:** log `battery_mv` (register 0x00 is already read) once a
second and read the curve.

### 8.6 Thermals

**Completely unmeasured.** The only datum is CLAUDE.md 12.5's "the whole
deployed pipeline is 5.4 percent of one core on a 20 000 point cloud", which was
taken before the cloud map, the world map, the planner cache and the web
console existed. Nothing in the repo reads a thermal zone.

The measurement is one line in the state snapshot:
`/sys/devices/virtual/thermal/thermal_zone*/temp`, sampled at 1 Hz into the
drive log beside the `cloud` and `tms` events. **A Jetson that thermally
throttles produces exactly the symptom this project has spent two months
chasing: a control loop that misses its period while every stage reads normal.**

### 8.7 Map save size

Not a problem, measured: an 80 m map is 15.4 MB in RAM, **0.06 MB as a
compressed npz**, and 134 kB on the RLE wire. `save_map` can be called as often
as wanted.

---

## 9. BUILD ORDER, WITH A GATE AT EACH RUNG

Every rung below can produce plausible output while being completely wrong,
which is why each has a gate that is a measurement rather than an opinion.

| # | step | the gate that proves it |
|---|---|---|
| 0 | suites green | `run_all_tests.py` and `verify_fixlists.py` on the DGX. **26.4 item 1 says `verify_fixlists` currently crashes at check 161**; fix that line first or this rung cannot pass |
| 1 | drive log rotation or idle throttling | a 3 hour ESTOP-heavy session produces under 200 MB |
| 2 | the 4S voltage guards | a bench script refuses to run at 13.9 V and runs at 15.0 V; BOTH directions, per 16.12 |
| 3 | `diverged` latch diagnosed | replay the 2026-08-28 logs through the real `SafetyLayer`; trips go to 0 while a synthetic 1.37 m/s blow-up is still caught, exactly as 15.8 did it |
| 4 | **THE DRIFT MEASUREMENT** | tape a mark, drive 40 m out and 40 m back to the mark under MANUAL, read the reported pose. Repeat 3 times. This one number decides whether phase 4 of section 5.4 is needed or merely nice |
| 5 | planner OFF the control thread | `tms` `plan` stage p95 under 5 ms over a 10 minute drive, and a switch that runs it inline for the A/B |
| 6 | plan grid 0.20 m with `footprint_m` floored | on a REAL saved map: worst planned-path clearance >= 0.191 m and empty-room waypoint bearing <= 3 deg. Both are re-measurements of section 3.4 on real geometry |
| 7 | `MAX_EXTENT_M` and `MAX_VOXELS` raised deliberately | a 40 m out-and-back completes with no `MemoryError`, and the `cloud` health event (26.2) shows `vox` growing and never `full` |
| 8 | offline re-optimisation on the DGX | the two ends of a closed loop in the re-optimised cloud agree to under 0.10 m. **Look at it as well** (19.3): render the cloud and check the corridor is one corridor and not two |
| 9 | prior map built | `import_cloud` + `seed_free` + `save_map`, then `load_map` and click a goal at the far end of the building; the route is drawn and it goes through the doors |
| 10 | **localise against the prior map** | park at 5 taped marks spread over the floor; the reported pose is within 0.10 m and 2 deg of tape at each, held for 10 minutes without drifting |
| 11 | training changes (section 6) | expert gate path ratio 0.86 to 0.94 at EVERY level, which is the load-bearing number; then the 64-env sanity run against the 13.8 criteria |
| 12 | retrain | both gates green first, and push before starting: Colab trains from the repo |
| 13 | the office drive | supervised, hand on the ESTOP, one 30 m hallway leg first and the whole floor second |

**Rungs 0 to 4 need no new code and rung 4 is the one that decides the shape of
everything after it.** Rungs 5 and 6 are the planner and are independent of the
localisation work. Rungs 8 to 10 are the real project.

---

## 10. WHAT WILL BITE YOU

- **The prior map will be wrong.** Chairs move, doors close, and someone will
  put a pallet in the corridor. That is what curriculum levels 6 and 7 are for
  and `COLD_START_FRAC` 1.0 means the rolling grid never stops sensing. Do not
  turn `plan_through_unknown` off just because the map is "complete".
- **A relocalisation jump will latch the estop.** Section 5.5, first bullet.
- **The boot pose will be wrong by a degree and nobody will notice**, because
  everything looks fine for the first 10 m. Section 5.2 is the lever arm.
- **The planner worker thread will hand back a stale field after a map growth.**
  `route_key` already covers the origin and shape (world_planner.py:180)
  because `world_map.py:215` moves `_ox` when the map pads. Use it; do not
  write a second staleness check.
- **A 20 cm plan grid with an unfloored footprint routes with no body.**
  Section 3.4, and the test that catches it is the clearance measurement, not
  a doorway pass/fail: every doorway from 0.6 m up passed at every resolution
  tested, so a doorway test would have shipped the defect.
- **The LiDAR mount still wants threadlock** rather than a fourth tightening
  (CLAUDE.md 20.14), and the honest residual bound is 0.5 deg (22.10 defect 2).
  An 80 m map is the least forgiving thing this robot has ever been asked to
  build.
- **The I2C harness still wants reseating** (16.12c).
- Any new top-level script must say `/mnt/ssd/Megatron` and
  `/mnt/ssd/tank_venv/bin/python` in its docstring, or `verify_fixlists` check
  20.19 fails it.

---

## 11. VERIFIED, AND WHAT IS NOT

**Measured on the DGX (2026-09-03), against this repo's real modules:**

- section 0's corridor equivalence, computed exactly from
  `sensor_fan.all_angles_rad()` and `S.RAY_MAX_M`: 0 of 63 rays differ between
  a 6 m and a 40 m corridor of the real 2.44 m width, on and off the centreline
- section 1's constants, read from the files and line-referenced
- section 2.4's `TankTask` build, reset and step timings at five grid sizes,
  and `obs[10]` saturation at three curriculum levels over 256 environments
- section 3.1's `build_field` / `wavefront` / `build_route` / `route_from`
  timings at five extents and two plan resolutions, on a synthetic office
- section 3.4's waypoint bearing, geodesic agreement, inflation disc sizes and
  planned-path clearances, including the fix
- section 3.6's geofence timings
- section 4.2's `CloudMap` memory, fold cost and `delta()` cost at four voxel
  counts, on the real class
- section 5.3's `WorldMap` growth and the `MemoryError` at `MAX_EXTENT_M`, on
  the real class; and the npz and RLE sizes
- section 6.1's room shape, goal leg and route length distributions over 1536
  generated rooms
- section 8.1's bytes per log line, from the three largest logs on disk

**ARGUMENT, not measurement, and labelled as such where it appears:**

- **the FAST-LIO2 drift RATE.** Section 5.2's "a fraction of a percent to a
  percent of distance travelled" is a property of the algorithm class, not a
  measurement of this robot. **Nobody has ever measured this tank's drift.**
  Build-order rung 4 is that measurement and it is the single most valuable
  hour in this document
- section 1's "a memoryless policy in an unchanging observation emits an
  unchanging action". True of the network; the CLOSED loop is what 6.4 says to
  measure
- section 4.1's voxel counts, which are a surface-area estimate with the
  ceiling counted in full. The tank will see less than that
- section 7.1's "obs[10] probably does not matter". 7.2 is the ablation that
  would settle it
- the Jetson factor of 4 to 8x in section 3.2, which is derived from two
  numbers on two different machines rather than measured on one

**NOT VERIFIED AT ALL:**

- **nothing here has been built and nothing has been driven.** No office has
  been mapped, no long drive has been taken, no localisation code exists
- the DGX's GPU was occupied by another job throughout, so every sim timing in
  section 2.4 is a CPU number on a contended machine. **The ratios are the
  claim; the absolutes are not.** Re-measure on the training machine before
  budgeting a run
- section 3's office is SYNTHETIC. A real map has unknown cells, ragged
  boundaries and partial coverage, all of which change how fast the wavefront
  converges. CLAUDE.md 22.12's real 8 m map was 7.9x slower than this
  document's synthetic 8 m map on the same function, and some of that gap is
  the map and not the machine
- **the open-floor 180 has STILL never been taken** (19.1b asked for it, 20.12
  built `spot_check.py` for it, 21.7, 22.7 and 25.8 have all re-listed it).
  Neither has the long-hallway heading test of 6.4

**ALREADY STALE BY ONE COMMIT, and it is recorded here rather than left to be
found.** Every planner timing in section 3 was taken against the tree as it
stood at the start of 2026-09-03. `wavefront.py` and `world_planner.py` were
edited concurrently in the same session: the line-of-sight string pull was
lifted out of `wf.waypoints` into a `wf.string_pull` helper and then ALSO
applied to `Plan.path`, the polyline the console draws, which never had it.
That is a correct fix and it adds one extra `line_clear` pass over the whole
route inside `route_from`. **So section 3.3's `route_from` column is a LOWER
BOUND on the current tree**, and it is the column that scales with route
length, which is the office case. Re-measure it before rung 5's gate.

> **This document will stop being true. The numbers in section 3 depend on a
> planner that is about to be threaded, the numbers in section 4 depend on a
> `cloud_map.py` another agent is editing right now, and section 5.1's "no
> relocalisation exists" is a claim with a shelf life. Re-run the measurement
> before quoting the number.**

---

## 12. DECISIONS PRANAV HAS TO MAKE

1. **How big is the office, in metres, along its longest dimension?** This is
   the one input the whole document is missing. Under 80 m and `world_map`
   needs one constant raised. Over 80 m and the map has to be split, or its
   lattice reconsidered.
2. **Does the office drive have to work in ONE session, or may it be a mapping
   session followed by driving sessions?** The second is section 5.4 and it is
   the plan. The first requires no relocalisation at all, but then the drift
   from section 5.2 is unbounded and the far end of the building is wherever
   FAST-LIO thinks it is.
3. **Is the arrival contract being changed?** CLAUDE.md 25.8 lists it as still
   open and it is Pranav's call: the sim requires distance AND settle AND
   facing, `control_node_v3` arrives on distance alone. Over a 30 m leg the
   difference is much larger than over a 1.5 m one, and **it changes what the
   policy is trained to do, so it is a decision to take BEFORE the retrain.**
4. **`--cloud-voxel` for office sessions**: 0.08 m is the recommendation in 4.4.
   It is a picture-quality trade and only the operator can make it.
5. Whether the low channel is ever coming back. It gates the mount work
   (22.7 item 3) and an office floor has more cable and more clutter than a
   corridor.

## 13. ASKED 2026-10-13: AN OFFICE TWIN MEASURED BY THE LIDAR

Pranav: *"Can i make a digital twin of the whole office and use the lidar
data to make an accurate measured office space... Instead of measuring
everything in the office i want to use the lidar."* Answered, nothing built
yet. The answer, so it is not re-derived:

- **Yes, with one tape measurement.** The L2 reads **6.5 to 7% long**
  (`TANK_SPEC.md`: a 4.31 m tape span read 4.58 m), so an uncorrected map is
  7% too big. One long wall-to-wall span on tape sets a single scale for the
  whole map; two or three more check it.
- **The pipeline is mostly here.** Survey drive with the console's cloud and
  map saved (section 4), loop-closing re-optimisation on the DGX for a whole
  floor (5.4 phase 2), then the NEW piece: cloud to twin layout (level, slice
  at desk to head height, fit walls, find door gaps, furniture as boxes,
  written as the room twin's JSON format, `web/room/demo_room.json`).
- **Live position in the twin across sessions still rests on a fixed start**,
  because there is no relocalisation (5.1); 1 deg of start heading error is
  17 cm at 10 m (5.2). For the lab room this is built: CLAUDE.md 36 anchors
  the room twin's AMR at the tape-measured start, 37 sends goals from it.
- **Blockers on the day:** the LiDAR's link (`enP8p1s0`) had no carrier, and
  FAST-LIO has died on three long drives after about 10 minutes, so survey in
  short drives. Office size decides whether 5.4 phase 2 and the 80 m map cap
  (2, 5.3) matter; not yet known.
