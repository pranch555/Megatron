# RETRAIN_PLAN.md - everything to fix before training from scratch

Started 2026-08-08 after the first hardware drives. Rewritten 2026-08-12 when
the mission changed from "drive to a goal" to "map a room, then go to any point
in it". Read `TANK_SPEC.md` alongside this for the measured numbers.

Impact ratings: **HIGH** = the policy will misbehave on hardware without it.
**MED** = measurable degradation. **LOW** = polish.

> **2026-08-23: FOUR MORE HIGH ITEMS were found, and they are the ones that
> were actually making the tank drive badly. See CLAUDE.md section 17.**
> Everything in this plan is about what the policy is asked to LEARN. These
> four are about what the simulator TOLD it, and three of them had never been
> modelled at all:
>
> - **obs 13/14, the tank's own velocities, were exact truth in sim and an
>   open-loop model of the COMMAND on the robot.** Measured reading 1.3-1.5
>   rad/s while the chassis turned at 0.25-1.05, leading it by 263-386 ms.
> - **the believed POSE was never late in sim**, only noisy. On the robot it
>   is ~300 ms late.
> - **the motor deadband was measured and never modelled.** Commanded yaw
>   under 0.32 rad/s is delivered at about 30% near a standstill.
> - **the runtime decimated by CALL COUNT**, so a late loop held one decision
>   160-450 ms against a trained 80.
>
> All four are fixed, both gates are re-run, and the ordered next-action list
> is 17.13. The first three items on it are BENCH work, not training.

> **2026-08-17/18: section R at the end supersedes parts of C, D, E, F, G, M, N
> and O.** The observation is **144 dims, not 112**; the clearance, collision
> and throttle terms are rebuilt; gamma and lam moved; obstacles have heights.
> Every change there is implemented in `sim/` and pinned by
> `test_retrain_fixes.py`. Read R before trusting a number in the tables above.

---

## THE MISSION, decided 2026-08-12

The tank is an indoor inventory robot. Placed in an unfamiliar room it must:

1. **Map the room first**, driving nowhere useful until it has, then store that
   map
2. **Navigate to any point in the mapped room**, reliably, without hitting
   anything
3. Later, once a RealSense D455 is fitted, **stop at a scanning pose** in front
   of a detected box and hold still while the camera works

Only step 2's local execution is a learning problem. Everything else is
classical robotics that already half exists. See section A.

**The camera is deferred.** Train driving and mapping first. The observation
vector still reserves the arrival-heading slots (section C), because adding
them later costs a full retrain and adding them now costs two numbers.

---

## A0. THE THREE SIM DECISIONS, settled 2026-08-12

**D1. The body is integrated ANALYTICALLY, not by PhysX.**

The sim advances the tank from the measured model directly:

```
wheel speeds  <- asymmetric first-order lag, tau 0.061 s rising / 0.261 s falling
yaw rate      <- 0.2583 x (wheel differential)          R^2 = 0.99993
body speed    <- r x mean(wheel speeds),  r = 0.044 m virtual
pose          <- integrate at 50 Hz
```

Rays, collision and clearance were already analytic, so nothing else depended
on the physics engine. Keep Isaac Lab for the viewer and the vectorised
infrastructure, and set root states directly.

**This closes three HIGH-rated unknowns by deleting them**, not by guessing
better: `WHEEL_DAMPING`, `WHEEL_EFFORT_LIMIT` and `SIM_DT`/`DECIMATION` have no
meaning in an analytic body. They were the BLOCK 1 open item CLAUDE.md had
carried since before this hardware existed, and they are now closed.

It also changes how load enters the sim. There is no explicit mass any more:
**mass is already baked into the measured lag constants and yaw gain**, because
those were measured on the real 2.8 kg robot. Randomise the time constants and
the yaw gain instead of randomising a payload (see section M). This is strictly
more faithful than the old approach, which randomised a mass the robot never had
and fed it into damping values nobody had measured.

What is lost: tipping, ramps and contact dynamics. Acceptable for a 0.19 m wide,
0.31 m/s robot on flat indoor floors.

**D2. Training waypoints come from the policy's OWN accumulated grid**, not from
the ground-truth map. The reward's geodesic field stays on the ground truth as
privileged state; the waypoints the policy chases come from what it has actually
observed. That split is the same principle that made the clearance reward the
biggest unlock of run one, and it generates stale and unreachable waypoints for
free, which is training idea L.4 at no extra cost.

**D3. Network stays `[128, 128, 64]` ELU.** Growing the observation from 25 to
112 inputs only adds about 11k parameters to the first layer, roughly 39% more
in total, and leaves the deeper layers untouched. Run 1 and run 2 plateaued in
the same place under different exploration regimes, which proved the binding
constraint on this task was the reward and not capacity. Revisit only if
training plateaus with the new reward in place.

---

## A. WHAT IS LEARNED AND WHAT IS NOT

| Capability | Tool | Learned? |
|---|---|---|
| Build a map of the room | FAST-LIO2 + `ray_extractor.OccupancyGrid` | No |
| Explore a new room until it is mapped | frontier exploration | No |
| Store and reload the map | grid serialisation + a home dock | No |
| Plan a route to an arbitrary point | wavefront distance field | No |
| **Follow that route smoothly, avoiding what the map does not know** | **the policy** | **YES** |
| Detect boxes | RealSense + detector (later) | No |
| Pose for a scan | the policy, via arrival heading | YES |

**Do not learn exploration or path planning.** Both are solved, deterministic
and debuggable. Learning them would turn a hard project into an open-ended one.
The policy's job is one thing done extremely well: follow a waypoint stream
smoothly, safely and quickly in a world where the map is imperfect and things
move.

This is why "go to any point in the room" is now achievable. It was never going
to be achievable by a reactive policy alone, at any amount of training. From
CLAUDE.md, still true:

> Do not try to fix topology with more PPO.

Under the old scope the planner was optional polish. Under this scope it is
load-bearing, and the policy gets *easier* as a result.

---

## B. THE STACK TO BUILD

### B.1 Wavefront planner - BUILT 2026-08-12, `wavefront.py`

Verified by `tests/test_wavefront.py`: 43 checks, including 200 random maps
against an independently written Dijkstra, exact to floating point. Measured at
**22 ms** for an 80 x 80 field on the Jetson CPU, and the batched torch version
matches the numpy one element for element.

A parallel breadth-first flood fill from the goal across free cells, giving
every cell its geodesic (around-obstacles) distance to the goal. The waypoint is
then a lookahead step down that gradient. This is just repeated 3x3 max-pooling
over a free-space mask, so it parallelises across thousands of environments,
unlike per-environment A*.

- **Plan on a 10 cm grid, collide on the 5 cm grid.** An 80 x 80 field settles
  in about 128 iterations, which is cheap enough to replan every ~2 s of sim
  time across 4096 environments.
- **The same code runs on the Jetson** at 5-10 Hz for one robot. Sharing the
  planner between sim and deployment removes an entire class of transfer bug.
- Inflate obstacles by the footprint before the fill, so the path is drivable.

### B.2 Startup pivot scan

A slow 360 in place, well under the ~2 rad/s FAST-LIO divergence limit. Measured
behaviour says this fills every ray sector from 9/16 to 70-94%. Cold start takes
5.54 s to settle, so budget 15-20 s.

### B.3 Frontier exploration, and how it terminates

Find cells on the boundary between known-free and unknown, pick a target, plan
to it with B.1, drive, pivot-scan, repeat. Classical and deterministic. About
200 lines. No GPU. `wavefront.frontiers()` already computes the boundary.

**The stop rule:** exploration is complete when **no reachable frontier cluster
of at least `MIN_FRONTIER_CELLS` remains inside the allowed region.** All three
qualifiers are load-bearing, and leaving any of them out is why naive frontier
exploration famously never terminates.

**Reachable.** Run the wavefront from the robot, not from a goal. A frontier
with INF distance is behind a wall or beyond a doorway too narrow for the
inflated footprint. Ignore it. Glass is the nasty case: LiDAR passes through it
and maps the room beyond, so the planner will happily route into a window.
The region bound below is the main protection.

**At least `MIN_FRONTIER_CELLS`.** Start at **5 cells** (0.25 m of boundary at
5 cm resolution). Single-cell frontiers appear constantly from sensor noise,
grazing incidence and reflective surfaces, they never resolve no matter how
often the tank visits them, and chasing them is the single most common reason an
exploration loop runs forever.

**Plus a blacklist.** If the tank has driven within sensing range of a frontier
and it is *still* unknown after a pivot scan, mark it permanently dead. Some
cells simply cannot be observed: black surfaces, glass, geometry below the band.
Without a blacklist the tank oscillates between two unobservable frontiers
indefinitely.

**Plus hard budgets, always active:** total distance, wall-clock time and
battery voltage. These are the backstop for anything the three rules above miss.

#### The allowed region - what "the room" means

With a door open, the frontier at the doorway leads to the hallway, then the
next room, then the building. Exploration must be told where to stop. Three
policies, in increasing order of cleverness:

1. **Geofence (implement first).** A rectangle or radius in the dock frame.
   Frontiers outside it are ignored. Deterministic, one number, impossible to
   get subtly wrong. Set it at boot, or teach it by driving the perimeter once.
2. **Doorway detection (the default behaviour to aim for).** A doorway shows up
   on a 5 cm grid as a narrow free gap, roughly 0.6 to 1.2 m, flanked on both
   sides by occupied cells, with open space beyond. Detect those, mark them as
   **portals**, and do not cross a portal during the initial mapping pass. This
   is what makes "map the room we are in, and the door happens to be open"
   behave the way a person would expect.
3. **Multi-room, later.** Let it cross portals deliberately, one at a time, and
   record each enclosed area as a labelled region with the portals connecting
   them. Explore and inventory room by room. **Build the portal data structure
   in step 2 even though nothing uses it yet**, and multi-room becomes a
   scheduling change rather than a rewrite.

#### Re-entering exploration later

The grid keeps updating during ordinary driving, so a door opened after mapping
will produce a new frontier. If a new reachable cluster larger than
`MIN_FRONTIER_CELLS` appears inside the allowed region, the supervisor may drop
back into EXPLORE, finish it, and return to READY. Mapping is a state, not a
one-time phase.

### B.4 Map persistence via a HOME DOCK - decided 2026-08-12

Saving the grid is easy. Reloading it is not, because **FAST-LIO2 does not
relocalize**: on restart its odom origin is wherever the robot happens to be, so
a stored map cannot be aligned to the new session.

**The decision is a home dock pose.** The tank always starts from the same
physical spot, so the odom origin coincides with the map origin by construction
and no relocalization is needed. For an inventory robot this is the natural
design anyway: it lives on its dock, wakes, works, returns.

Consequences to build around:

- **A physical, repeatable dock.** Mark the floor. Repeatability of a couple of
  centimetres and a couple of degrees is enough, since the tank re-observes the
  room continuously and the arrival radius is 0.25 m.
- **The map is saved in dock-origin coordinates.** Every stored goal, every
  inventory record and every route is expressed in that one frame forever.
- **On boot: load map, pivot-scan, sanity-check.** Compare the fresh scan
  against the stored map. Broad disagreement means the tank was moved off its
  dock, so discard the map and re-explore rather than driving on a lie.
- **On "I was picked up": discard and re-map.** The plausibility watchdog in
  `safety.py` already detects impossible motion; wire that to invalidate the map.
- Scan matching (ICP of the first scan against the stored map) stays on the
  shelf as the upgrade if the dock ever proves impractical. Not needed now.

### B.4b Geofence - the containment boundary

A circle or polygon in the dock frame, stored with the map. Frontier exploration
ignores frontiers outside it, `goto` refuses goals outside it, and the planner
masks everything outside it as blocked so no route can leave. **During testing
this is the primary containment**: an unfinished policy cannot drive out of the
lab. Full spec in `CONTROL_API.md`.

### B.5 A supervisor state machine

```
BOOT -> LOAD_MAP -> PIVOT_SCAN -> [map ok?] -> READY
                                      |
                                      +-> EXPLORE (frontier loop) -> READY

READY -> GOTO(pose) -> SETTLE -> [SCAN later] -> READY -> ... -> DOCK
```

The plausibility watchdog, the stuck detector and the estop must be able to
interrupt from any state. **The RL policy is one box inside `GOTO`.** Keeping it
that way is what makes the system debuggable when something fails at 2 am.

### B.6 Stuck detection and breadcrumb escape

Still required, still not a training problem. If geodesic distance to the goal
has not decreased in N seconds, back out along recent poses and replan.

---

## C. THE OBSERVATION VECTOR - freeze this exactly once

Every change here costs a full retrain. Decide all of it before writing sim
code. **144 dimensions** (112 until 2026-08-17; indices 112..143 are the
low-obstacle channel added in R.1):

```
idx      what                                    notes
-----------------------------------------------------------------------------
  0      dist to waypoint 1 / 3.0                clipped at 1.0
  1,2    sin, cos of bearing to waypoint 1       robot frame, CCW+, 0 = ahead
  3      dist to waypoint 2 / 3.0                the waypoint AFTER the current
  4,5    sin, cos of bearing to waypoint 2
  6,7    sin, cos of required arrival heading    zeros unless idx 8 is 1
  8      heading_required flag                   0 or 1
  9      is_final_waypoint flag                  0 or 1
 10      v / V_MAX                               body forward velocity
 11      w / W_MAX                               yaw rate, CCW+
 12      cmd_v / V_MAX                           EMA state, not raw action
 13      cmd_w / W_MAX
 14,15   previous action (2)
 16..47  32 ray distances / 3.0                  index 0 ahead, CCW, 11.25 deg
 48..79  32 validity flags                       1 = cell was observed, 0 = never
 80..111 32 ray distances / 3.0, previous refresh  the frame stack
112..143 32 low ray distances / 1.5              nearest thing BELOW the band
```

Rationale for each block that is new:

- **Two waypoints, not one** (idx 0-5). A follower given one waypoint drives at
  it, arrives, then turns for the next, which produces a stop-turn-go gait at
  every corner. Given the next one as well it can round the corner in a single
  arc. Four dimensions, and it is most of the difference between ticking off
  waypoints and taking a line through a corner.
- **Arrival heading** (idx 6-8). Reserved for the camera. Train it now with a
  randomly required heading on a fraction of episodes so the capability exists.
- **32 rays over the full 360** (idx 16-47). At 16 rays the spacing is 0.39 m at
  1 m range while the tank is 0.178 m wide, so a chair leg fits cleanly between
  two rays. 32 rays halve that. See section D on why the rear is kept.
- **Validity flags** (idx 48-79). Currently RAY_MAX means both "clear to 3 m"
  and "never looked", and the policy cannot tell them apart. This is what lets
  it legitimately distrust unswept space instead of assuming it is empty.
- **32 low-obstacle rays** (idx 112-143), added 2026-08-17. The sensing band
  starts 0.07 m up, so everything under it was invisible, including the 0.033
  to 0.07 m window of objects tall enough to stop the tank and too short for
  the band to see. Same index convention as the main fan, but normalised by
  **1.5 m, not 3.0 m**. See R.1 for why a longer clip would be a lie.
- **One stacked ray frame** (idx 80-111). With 60-210 ms of observation latency,
  a single frame cannot distinguish an approaching obstacle from a receding one,
  so the policy must be conservative everywhere. One extra frame fixes that for
  32 dimensions and no meaningful compute. Cheaper and far easier to get right
  than the LSTM listed as optional polish in CLAUDE.md.

---

## D. SENSING: KEEP THE REAR, FIX THE HEIGHT

### D.1 Keep 360 coverage - decided 2026-08-12

The instinct to ignore everything behind the tank was right about the symptom
and wrong about the cure, by the tank's own measurements.

Sectors 5-11 are blind **only while stationary and only before the grid has
swept them**. The moment the tank pivots they fill to 70-94%, and after a
mapping pass they are never blind again, because the grid IS the map and the map
remembers. Once the room is pre-mapped, **behind is the best-known part of the
environment, not the worst**. Discarding it throws away information the mapping
phase was built to acquire.

There is also a hazard. The tank pivots about its centre and sweeps the full
0.1875 m radius, so **the rear corners swing into space a rear-blind policy
cannot see**. It would eventually pivot into a wall it drove past ten seconds
earlier.

So: keep all 360 degrees, double the resolution to 32 rays, and add the validity
flags so unswept sectors are explicitly marked rather than silently reported as
clear. That solves the real problem, which was never the rear itself but the
inability to tell "empty" from "unknown".

### D.2 The sensing band lid is the tank's own height - 0.07-0.35 m APPLIED 2026-08-12, 0.07-0.48 m FROM 2026-09-08

The old band was 0.07 to 0.50 m while **the tank was only 0.3048 m tall with
the LiDAR fitted**. It treated anything up to 0.50 m as a blocking obstacle,
so the robot believed it was about 0.20 m taller than it is and refused gaps
and overhangs it fits under.

`BAND_Z_MAX` went to **0.35 m** in `ray_extractor.py`. That blocked any
overhang leaving under about 2 cm of headroom and passed everything above it.
Nothing was lost: an object occupying only 0.35-0.50 m with nothing below it
is, by definition, something the tank drives under.

**THAT ARGUMENT EXPIRED WITH THE 0.3048 m TANK.** The gimbal, the RealSense
and the riser that lifts the lens clear of the LiDAR took the tank to a TAPED
17 in, so from 2026-09-08 the lid is re-derived on the height it now has:

    tank top, taped 2026-09-08                        0.4318 m
    headroom an overhang must leave to be passed       0.048 m
    BAND_Z_MAX                                         0.480 m

`BAND_Z_MAX` is therefore **0.48 m**, and it is the tank's own height plus
headroom for exactly the reason it always was. The 4.8 cm carries the same
design intent the 2 cm did, re-derived rather than carried over: a shelf at
0.50 m still passes, a coffee table at 0.40 m is now correctly refused. While
the lid sat at 0.35 the band threw away 8.2 cm of things that hit the tank and
reported them as open floor.

The sim band must match exactly, including the three-slice ray minimum, which
moves from 0.10/0.22/0.34 to roughly **0.10/0.20/0.30**. Preserve the invariant
that everything collidable is ray-visible.

(Those three slices are the retired Isaac room world, and the slice heights
above were spaced under the 0.35 lid. The current sim marches a 2-D occupancy
grid over the whole band and takes no slices, so what carries forward is only
the invariant and the requirement that `sim/tank_spec_sim.BAND_Z_MAX` mirrors
`ray_extractor.BAND_Z_MAX`, which `verify_fixlists` pins.)

~~**Still open, LOW:** the floor cutoff of 0.07 m was chosen against an assumed
0.05 m noise level, so it could likely drop to 0.05 m and catch obstacles
between the 0.033 m ground clearance and 0.07 m.~~ **Answered differently on
2026-08-17.** Lowering one fixed cutoff would have traded one blind window for
a noise-driven false-obstacle rate, and it assumes the floor plane is where the
calibration says it is. Instead the band floor is now **randomised per episode**
over `BAND_LO_RANGE_M` (0.05, 0.25) m, which models the calibration error the
robot actually meets, and a **separate low-obstacle ray channel** covers
everything underneath it. See R.1 and R.7.

### D.3 The rest of the sensing gaps

| # | Item | Sim | Real | Impact |
|---|---|---|---|---|
| 3.1 | Ray source | instantaneous analytic cast | **accumulated grid, memory confirmed essential** | **HIGH** |
| 3.2 | Resolution | continuous | **5 cm cells** | MED |
| 3.3 | Update rate | 10 Hz, held 5 steps | cloud 12.0 Hz | MED |
| 3.4 | Latency | zero | **60 ms cloud + ray hold = 160-210 ms** | **HIGH** |
| 3.5 | Coverage | perfect 360, all valid | **9/16 valid stationary until swept** | **HIGH** |
| 3.6 | Noise | Gaussian sigma 0.05 m | **measured 0.0145 m, sim is 3.4x too noisy** | MED |
| 3.7 | Occlusion memory | none | grid **remembers** what is no longer visible | MED |
| 3.8 | Never-seen cells | treated as free | **fixed by the validity flags** | closed |
| 3.9 | Below-band objects | absent from the world, invisible to the rays | cables, thresholds, low boxes, and the 0.033-0.07 m trap window | **HIGH, closed 2026-08-17 by R.1 + R.7** |
| 3.10 | Ray march floor | 0.20 m, fused into the cloud self-filter | chassis half-width is 0.0953 m, so 0.105 m of each flank was blind | **HIGH, closed 2026-08-17 by R.5** |
| 3.11 | Map decay | applied to every cell on every scan | a 157.5 deg rear arc is never refreshed, so decay erased it | **HIGH, closed 2026-08-17 by R.6** |

**3.1 is the single largest build on the sensing side**, and it now delivers
several plan items at once. Model the accumulating grid in sim:

- a per-environment 5 cm rolling grid over the same ~8 m window
- **visibility marking**: cells are inserted only when line of sight from the
  sensor reaches them, which is what produces the validity flags for free
- the same hit-increment and decay as `ray_extractor.py`, so sim and real agree
- episodes **start with a partially filled grid**, since cold start is 5.54 s
- rays marched over the grid, not cast against the geometry

That one build closes 3.1, 3.5, 3.7, 3.8 and the rear-ray dropout that CLAUDE.md
has carried unimplemented since before this hardware existed.

**3.4**: add an observation delay buffer. Unmodelled latency is a classic cause
of exactly the heading overshoot seen on hardware.

---

## E. REVERSE IS ALLOWED - decided 2026-08-12

Previously `v_cmd` was 0 to V_MAX by construction, so the tank had no reverse.
That is now changed, for two reasons that only became decisive with the other
decisions in this document.

1. **A rectangle footprint creates places the tank can enter and cannot leave.**
   Driving straight it is 0.178 m wide; pivoting it sweeps 0.375 m. With the
   circular model those were the same number, so anywhere it could drive it
   could turn. With a rectangle they are not, and a tank without reverse can
   drive into a 0.5 m slot and be permanently trapped.
2. **The rear is mapped, not blind.** The original objection was the 157.5 deg
   blind arc. After a mapping pass, plus validity flags, the tank knows what is
   behind it and knows when it does not.

Nose-in extraction, which is what prompted the question, is the everyday case:
pivoting out of a corner sweeps the corners into the walls, while backing out
straight does not.

**Spec:** `v_cmd` in **[-0.10, +0.31] m/s**, deliberately asymmetric. Reverse is
for extraction, not travel.

Supporting changes, all required:

- **Reverse must cost something.** A per-step penalty while `v < 0` (start at
  -0.05, roughly 80% of the forward progress rate) so it reverses only when it
  genuinely helps.
- **Never reverse into unobserved space.** Gate on the rear validity flags:
  large penalty for reverse motion when the rear sectors are marked unknown.
- **`safety.py` needs a rear hard stop** mirroring the forward one. It currently
  assumes no reverse exists.
- **The blocked-forward-arc logic changes.** Today a blocked arc removes only
  the common forward component and lets the differential pivot through, which
  was correct precisely *because* there was no reverse. Re-derive it.

**2026-08-17:** reverse was also unlearnable for a reason that has nothing to do
with its cost. Collision **terminated** the episode, so extraction ended the
episode it existed to extract from and the policy could never be paid for
backing out of anything. R.2's non-terminal contact is what makes this whole
section trainable.

---

## F. REWARDS

### F.1 Geodesic progress, not Euclidean - APPLIED

The old reward was `+10 per metre of Euclidean approach`. In a room with walls,
**driving around an obstacle registers as negative progress**, so the reward
actively fights the correct behaviour. That is the mechanism behind the 550-step
local trap. It was a reward bug, not a policy deficiency.

Replace it with progress along the **wavefront geodesic distance field** from
section B.1: reward the per-step reduction in around-obstacles distance to the
final goal. Driving around a wall is now unambiguously positive, and the policy
learns routes that respect topology instead of learning to want to drive through
walls and being punished for it.

**Compute the field on the ground-truth map as privileged state**, exactly as
the clearance term already does. The policy sees only rays and waypoints; the
reward is allowed to know more. That asymmetry was the single biggest unlock of
the first training run and it applies here for the same reason.

Note it is measured to the **final goal**, not the current waypoint, so the
policy cannot farm reward by gaming the waypoint stream.

### F.2 The full reward set

Kept from rev 2, which worked:

| Term | Value | Notes |
|---|---|---|
| Progress | **+10 per metre of geodesic approach** | privileged wavefront, F.1 |
| Final arrival | **+10** | only with the settle condition below |
| Collision | **-8, NOT terminal** (2026-08-17, R.2) | was -20 and terminating. The -20 priced a future the episode ended; the episode no longer ends and gamma 0.997 prices it directly |
| Clearance shaping | **-0.25 per metre of deficit below 0.30 m, speed-scaled with a 0.35 static floor, plus -0.5 x speed^2** (2026-08-17, R.2) | true analytic clearance, **re-derived against the rectangle footprint**. The old flat per-step form made charging past a wall cheaper than braking |
| Action rate | **-0.02 x \|\|da\|\|^2** | |

New, for the mission and for driving quality:

| Term | Start at | Why |
|---|---|---|
| Waypoint arrival | **+2** | keeps waypoint following aligned with the geodesic term |
| **Terminal settle** | gates the +10 | arrival credited only inside the radius **and** `\|v\| < 0.05` **and** `\|w\| < 0.2`, held ~10 steps. Forces a planned deceleration, kills the 0.155 m orbiting, and is mandatory once a camera must scan from a standstill |
| Time | **-0.01 per step** | progress reward is myopic and path-independent, so dithering currently costs nothing. Makes indecision expensive and produces commitment |
| Yaw dither | **-0.05 per yaw sign flip**, flat (2026-08-17: the quadratic half is retired, R.2) | penalises yaw sign changes. Slow oscillation is the most obviously robotic failure and the action-rate term does not catch it |
| Reverse use | **-0.05 per step while v < 0** | section E |
| Reverse into unknown | **large** | section E |
| Unknown-space caution | **-0.5 x v** when the cells ahead are unobserved (2026-08-17: was -0.1, R.2) | slow down in fog, like a person. At -0.1 the fog was worth entering at full speed |
| Corridor centering | **-0.05 per metre of left/right imbalance**, inside 0.5 m both sides | balanced left/right clearance. Humans centre in a doorway well before reaching it; the clearance term only reacts once a deficit already exists, which produces late corrections. The threshold and the weight were in normalised ray units until 2026-08-17, R.2 |
| Arrival heading | **+5 x cos(heading error)** on arrival, when required | reserved for the camera |
| **Action out of box** | **-0.5 x \|\|max(0, \|a\| - 1)\|\|^2** on the RAW actor output (new 2026-08-17, R.2) | the clip is a wall the gradient cannot see. Without this the throttle sat at +1.65 median and the env executed V_MAX regardless of the network in 97% of samples |
| **Contact** | **-0.15 per step while touching**, episode written off after 500 steps (new 2026-08-17, R.2) | collision no longer terminates, so touching must cost per step rather than once |

**Magnitude sanity check.** At V_MAX 0.31 m/s a step covers 0.0062 m, so
progress pays about **0.062 per step**. The time penalty is 16% of that, the
dither penalty peaks near 30%, and the reverse penalty is ~80%, meaning reverse
is used only when it clearly beats the alternative. Re-check these ratios if
V_MAX changes.

**Re-checked 2026-08-17** against the rebuilt terms. The clearance and approach
terms are now the only ones that scale with speed, deliberately: that is what
makes braking near an obstacle cheaper than charging past it, which is the
inversion R.2 exists to fix.

---

## G. TASK PARAMETERS

| # | Item | Old | New | Impact |
|---|---|---|---|---|
| 5.1 | V_MAX | 0.5 m/s | **0.31 m/s** - see G.1 | **HIGH** |
| 5.2 | W_MAX | 0.6 rad/s | keep | ok |
| 5.3 | V_MIN (reverse) | 0 | **-0.10 m/s** | section E |
| 5.4 | `ARRIVAL_RADIUS` | 0.15 m | **0.25 m** - robot plateaus at 0.155 | **HIGH** |
| 5.5 | Ray count / spacing | 16 at 22.5 deg | **32 at 11.25 deg** | section C |
| 5.6 | Ray max range | 3.0 m | keep | ok |
| 5.7 | Sensing band | 0.07-0.50 m | **0.07-0.48 m** | section D.2, applied 2026-08-12 at 0.35, re-derived 2026-09-08 on the taped 0.4318 m tank |
| 5.8 | Ray noise sigma | 0.05 m | **0.0145 m measured** | **FIX** |
| 5.9 | Control rate | 50 Hz | keep, no time dilation needed at V_MAX 0.31 | ok |
| 5.10 | Ray march floor | fused into `SELF_RADIUS` 0.20 m | **`RAY_MIN_M` 0.10 m**, split out; `SELF_RADIUS` stays 0.20 as the cloud filter | **HIGH**, R.5 |
| 5.11 | Low-obstacle rays | none | **32 rays, clip 1.5 m, obs idx 112..143** | **HIGH**, R.1 |
| 5.12 | Obstacle height | obstacles were infinitely tall and always visible | **every obstacle carries a height**; solid and visible are separate thresholds | **HIGH**, R.7 |
| 5.13 | gamma, lam | 0.99, 0.95 | **0.997, 0.97** so the credit window covers the stopping distance | **HIGH**, R.4 |

### G.1 V_MAX 0.31 m/s, because the old action box was not achievable

A differential drive needs surface speed `v + w*L/2` on the outer track:

```
max track surface speed  = 8.18 x 0.044      = 0.360 m/s   (linear region)
demand at w = 0.6 rad/s  = 0.6 x 0.168 / 2   = 0.050 m/s per side
therefore v_max at full turn                 = 0.310 m/s
```

**V_MAX 0.36 and W_MAX 0.6 cannot both be commanded.** Training on that box
teaches corner behaviours that exist only in sim, and on hardware saturation
eats the steering differential. That is precisely the bring-up failure where
capping wheel speed made steering *worse*, arriving through a different door.

At V_MAX 0.31 the entire action box is executable inside the board's linear
region, there is no saturation anywhere, **time dilation is no longer needed**,
and the latency budget drops from 210 ms to about 160 ms because the control
step is no longer stretched by k=1.52.

If you would rather keep 0.36, you must replicate the saturation in sim exactly
as `safety.py` does it, scaling both wheels by one factor rather than clipping
each independently. Do not do neither.

---

## H. CHASSIS AND KINEMATICS

**The robot has TWO driven wheels, one motor per side.** The USD's four wheel
joints must go: model a 2-wheel differential body.

| # | Item | Old assumption | Reality | Impact |
|---|---|---|---|---|
| 1.1 | Driven wheels | 4 independent joints in the USD | **2, one motor per side, driving tracks** | **HIGH** |
| 1.2 | Track width | implied by USD | **0.1524 m geometric, 0.168 m effective** | **HIGH** |
| 1.3 | Steering model | 4-wheel differential | 2-wheel skid steer, but LINEAR, R^2 0.99993, skid factor 1.10 | MED - simpler than feared |
| 1.4 | `ROBOT_RADIUS` | 0.18 m, never confirmed | **0.1797 m measured** - the sim value was right to 0.2% | closed |
| 1.5 | Footprint shape | circle | **0.3048 x 0.1905 m, 1.60:1**; circle is 1.89x too wide for straight gaps | **HIGH** |
| 1.6 | Mass | 1.02-2.0 kg | **2.8 kg loaded**, 40% above the trained maximum. **Closed by D1**: mass is now implicit in the measured lag constants | closed |
| 1.7 | Wheel radius | 0.044 m virtual | **0.02743 m** physical rolling radius | MED - see H.1 |
| 1.8 | Track ground-contact length | not modelled | **0.1524 m measured** | LOW - skid is near-kinematic |

**1.3 turned out far easier than feared.** Yaw response is
`yaw = 0.2583 x (wheel differential)`, R^2 = **0.99993** across a 6x range, and
the effective track width varies only 2.4%. **No PhysX track model is needed:**
a 2-wheel differential body with effective track width 0.168 m reproduces the
real kinematics.

**1.5 is now decided, not "considered": use a rectangle.** The circle believes
the tank is 1.89x wider than it is when driving straight. The 458-trial doorway
result was earned with about 7 cm of modelled margin where reality offers 15 cm.
A tank that knows it fits drives through a doorway differently from one that
thinks it barely fits, and threading gaps confidently is a large part of looking
manned. Evaluate the rectangle **at the robot's actual heading**: pivoting in
place does sweep the full 0.1797 m radius. Re-derive the clearance reward
against the new shape.

**The radius itself was never the problem.** After the 2026-08-12 re-measure
(12 x 7.5 in) the true bounding radius is 0.1797 m against the sim's 0.18. The
error was always the shape, not the size.

### H.1 Wheel radius: two conventions, 1.60x apart, do not mix them

| Convention | radius | max wheel speed | counts_per_radps |
|---|---|---|---|
| **Virtual** (what the whole deployed stack uses) | 0.044 m | 8.68 rad/s (8.18 linear) | 4.8886 |
| Physical (real rolling radius) | 0.02743 m | ~14.1 rad/s | ~3.15 |

`0.044 / 0.02743 = 1.604`. Both are correct and they agree on body speed: the
motor's measured 135 RPM is 14.14 rad/s physical, and `14.14 x 0.02743 = 0.388`
against `8.68 x 0.044 = 0.382` m/s. **Mixing them is a 1.6x error.**

The 0.044 is not a mistake to be corrected: it is a consistent virtual unit that
`counts_per_radps`, the 8.68 rad/s ceiling and the 0.2583 yaw gain were all
fitted in. **Keep everything virtual.** The physical radius has no other
consumer.

The effective track width 0.168 m is convention-independent, because the radius
cancels in `L = r x wheel_diff / yaw`.

---

## I. ACTUATION

| # | Item | Old assumption | Reality | Impact |
|---|---|---|---|---|
| 2.1 | Wheel response | near-instant velocity joints | **ASYMMETRIC: tau 0.061 s rising, 0.261 s falling** | **HIGH** |
| 2.2 | `WHEEL_DAMPING` | **5.0, guessed** | **no longer exists** (D1 analytic body) | closed |
| 2.3 | `WHEEL_EFFORT_LIMIT` | **1.0, guessed** | **no longer exists** (D1) | closed |
| 2.4 | `SIM_DT` / `DECIMATION` | **1/200, 4, guessed** | **no longer exists** (D1); integrate at 50 Hz | closed |
| 2.5 | `SPAWN_Z` | **0.05, guessed** | **no longer exists** (D1); clearance 0.0330 m still sets the band floor | closed |
| 2.6 | Max wheel speed | 18 rad/s scale | **8.68 rad/s** (8.18 linear), virtual units | **HIGH** |
| 2.7 | Deadband | none | **none measured** - command 1 already turns a wheel | LOW |
| 2.8 | Command quantisation | continuous | **int8 board units**, ~0.2 rad/s steps | MED |
| 2.9 | Startup transient | history zeroed | **resolved** - it lived in the deleted driver's buffer | closed |

**2.1 still matters even with no driver network.** The asymmetric lag shapes how
the BODY moves, and the single policy has to learn against it. A differential
drive turns by *slowing one track*, which takes 0.261 s, while speeding the
other up takes 0.061 s. Every turn that relies on deceleration arrives a quarter
second late. **A single symmetric time constant gets the steering dynamics wrong
in the direction that matters.**

**2.2 through 2.5 were the BLOCK 1 open item** CLAUDE.md carried since before
the hardware existed. They were supposed to be merged from `tank_goal_env.py`
and never were, and nobody could ever check them against a real robot because
they describe a PhysX articulation rather than anything measurable.
**Decision D1 closes all four by removing the PhysX body entirely.** The sim
now runs on measured constants instead of guessed ones.

**2.8**: the board takes an int8, so with `counts_per_radps` near 4.9 the
smallest speed increment is about 0.2 rad/s. The sim has infinite resolution.
Quantise the action in sim.

---

## J. THE DRIVER IS DELETED - decided 2026-08-12

**One network, not two.**

```
[2 waypoints] + [32 rays + validity] -> POLICY (112-dim -> v_cmd, w_cmd @ 50 Hz, EMA 0.8)
                   -> wl = (v - w*L/2) / r      L = 0.168 m EFFECTIVE
                      wr = (v + w*L/2) / r      r = 0.044 m VIRTUAL
                   -> board closed-loop speed control (tracks to 1%)
```

**Use the effective track width 0.168, not the 0.1524 geometric.** The
geometric value makes the tank rotate 10.4% slower than commanded, forever, on
every turn.

Why the driver went: the Hiwonder board already closes a speed loop on each
wheel in firmware and tracks commands to **1 percent** (measured: commanded
3.76 / 3.80, achieved 3.72 / 3.77). That is the job the driver network was
trained to do, and it was trained on the wrong dynamics anyway (four driven
wheels, no lag), so its learned slip compensation was not worth much.

This deletes the 28-dim observation contract, the 5-step history buffer, the
frozen-checkpoint coupling, the startup transient, and roughly half the training
work.

If velocity tracking disappoints on hardware later, add a small learned
correction informed by real logs, not a network trained on guessed sim dynamics.

---

## K. STATE ESTIMATION

| # | Item | Sim | Real | Impact |
|---|---|---|---|---|
| 4.1 | Pose | exact | FAST-LIO, drifts | **HIGH** |
| 4.2 | Body velocity | exact | encoder-derived, slip-blind | MED |
| 4.3 | Yaw rate | exact | derived, noisy | MED |
| 4.4 | Odom origin | fixed | **the home dock**, section B.4 | closed |
| 4.5 | Localisation failure | cannot happen | **FAST-LIO diverges SILENTLY** | **HIGH (safety)** |
| 4.6 | Sensor yaw alignment | sensor is the robot | **-5.33 deg**, corrected in code | closed |
| 4.7 | Straight-line tracking | perfect | **tank pulls +1.9 deg/m leftward** | MED |

**4.7**: randomise a per-episode wheel-speed bias in sim so the policy learns to
hold a line against a drifting platform rather than assuming symmetry.

**4.5**: the plausibility watchdog is implemented in `safety.py`. In sim, a
pose jump is a real failure mode worth simulating, but **the policy must never
be the layer relied on to notice it**. Wire divergence to invalidate the stored
map (section B.4).

**4.1**: goals live in the dock frame, which drifts over a long run. Add slow
pose drift to the sim.

---

## L. TRAINING IDEAS FOR ROBUSTNESS - all adopted 2026-08-12

Ordered by expected value.

### L.1 Train with a map that disagrees with reality - HIGH

The stored map will always be wrong: boxes move, doors close, chairs get left
out. Train with:

- obstacles **present in reality but absent from the planner's map**
- obstacles **in the map that are no longer there**
- a fraction of episodes where the map is badly stale

This is the skill that separates a robot that works on day one from one that
works in month three, and it is the entire reason for keeping a reactive policy
underneath the planner at all.

### L.2 Dynamic obstacles - HIGH

People walk through rooms. Every episode ever trained has been static. Add a few
obstacles moving at 0.5 to 1.5 m/s. Cheap to implement, and it covers the
failure mode most likely to happen in front of a human.

### L.3 Thin obstacles - HIGH

Chair and table legs are 3 to 5 cm, which is one 5 cm grid cell or none, and
they sit squarely in the sensing band. They are the classic indoor-robot killer
and the strongest argument for 32 rays. Add an explicit thin-obstacle class to
the training world rather than only boxes.

### L.4 Stale and wrong waypoints - MED

The planner will sometimes hand over a waypoint inside an obstacle, or one that
just became unreachable. Train that case deliberately so the policy degrades to
"stop and hold" rather than ramming it.

### L.5 Multi-goal episodes - MED

An inventory sweep is a sequence of poses. Train episodes as a route of 3 to 5
goals rather than one, so the policy gets good at the arrive-settle-depart
transition. That transition is exactly where orbiting and lurching live.

### L.6 Curriculum over room complexity and map error - MED

Box count was a proxy for difficulty that no longer matches the mission. Level
should span: open room, perimeter walls, partition walls with doorways,
wall-adjacent clutter, concave corners, thin obstacles, dynamic obstacles, then
map disagreement. Promote on goal, demote on collision, read skill by
`mean_level` as before.

### L.7 Localisation degradation - MED

Slow pose drift is already planned. Add the case where the policy should slow
down because confidence dropped. A manned vehicle slows in fog.

---

## M. DOMAIN RANDOMISATION

The old set (payload mass, wheel damping, friction) described PhysX parameters
that decision D1 deleted. **Mass, damping and friction are no longer randomised
directly.** They enter through the lag constants and the yaw gain, which were
measured on the real 2.8 kg robot, so the sim now sits on the true operating
point by construction rather than 40% below it. Randomise those instead:

- **Actuator time constants** x U(0.7, **1.8**) around 0.061 / 0.261 s, keeping the
  rise/fall ASYMMETRY. This is the channel through which load, battery state and
  drivetrain wear all act, so it replaces the old mass randomisation and covers
  a wider range of real variation than a payload figure ever did.
- **Track width** x U(0.95, 1.05) - measured to 2.4%, so randomise little
- **Yaw response gain** x U(0.8, 1.25) - floor surface changes skid a lot
  between carpet and hard floor
- **Sensor latency** U(80, 180) ms
- **Battery sag**: scale max wheel speed by U(0.85, 1.0) over an episode
- **Pose drift**: slow random walk on x, y, yaw
- **Wheel-speed bias** per episode, covering the +1.9 deg/m mechanical pull
- **Map staleness** per episode (section L.1)
- **Sensing band floor** per episode, U(0.05, 0.25) m (`BAND_LO_RANGE_M`,
  section R.7). This is the floor-plane calibration error, and randomising it
  is what turns "there is something solid here that I cannot see" from an
  accident into a routine event the policy must handle
- **Low-clutter yaw kick sign** per episode (R.7). A real cable pulls the same
  way every time you cross it, so the sign is fixed within an episode and drawn
  between them

Randomising what you cannot measure precisely is cheaper than measuring it
perfectly, and it is what makes the transfer robust.

---

## N. KEEP UNCHANGED - these worked

- **PPO setup**: [128,128,64] ELU, `entropy_coef 0.0` with a **MIN_NOISE_STD
  0.15 floor**, lr 5e-4 adaptive, desired_kl 0.01, clip 0.2, epochs 5,
  minibatches 4, 24 steps per env, save every 100.
  Run 1 proved the floor is mandatory; run 2 proved exploration was never the
  constraint.
  **gamma and lam are the one exception to this section: 0.997 and 0.97 since
  2026-08-17**, because the old pair gave a credit window shorter than the
  robot's stopping distance. See R.4.
- **Privileged reward signals.** The clearance term on true analytic clearance
  was the single biggest unlock, and the geodesic field (F.1) is the same idea
  applied to topology.
- **Reading the curriculum by `mean_level`**, never by training collision rate.
  Promote/demote curricula equilibrate where success equals failure by design.
- **Gate every long run behind a ~2 minute 64-env viewer sanity run.**

Note the network may want to be wider than [128,128,64] now that the
observation is 144-dim rather than 25. Try the old shape first; it is a cheap
comparison.

---

## O. TRAINING WORLD

- perimeter walls
- partition walls with doorways
- wall-adjacent clutter
- concave corners
- thin obstacles (L.3)
- dynamic obstacles (L.2)
- **obstacles with heights** (R.7): low clutter the tank drives over, and
  objects solid enough to stop it but too short for the sensing band to see
- room dimensions in the range of the real one (4.53 x 6.20 m) and larger

The zero-shot gap on the scanned room was traced to a training distribution with
no enclosing walls and no concave corners.

**Keep the scanned room as a held-out benchmark. Do not train on it.**

---

## P. VALIDATION

1. **64-env viewer sanity run**, ~2 minutes, before any long run.
2. **Fixed-difficulty play**: D3 >= 3:1, D4 >= 2.5:1.
3. **Scripted eval courses**: walls 90%+, doorway 70%+, slalom 75%+, rear 85%+.
4. **Point-to-point in the held-out scanned room.** Sample 100 random reachable
   start/goal pairs and measure success rate, path length ratio and time. **This
   is the number that answers "can it go to any point in the room", and nothing
   in the old validation set measured it.**
5. **Smoothness metrics**, so "clean" is a number rather than an impression:
   - path length ratio to straight line (the best hardware run was **1.02x**)
   - mean and peak `|dw/dt|`
   - yaw sign changes per metre (the dither meter)
   - approach speed profile over the final 1 m (should decrease monotonically)
   - time to goal at fixed difficulty
   - minimum clearance distribution, not the mean
6. **Replay a real hardware log** through the sim policy and check the commands
   match what the deployed policy produced.
7. **Observation-level sim-to-real check.** Park the real tank in a measured
   scene, log the 32 rays, rebuild the same scene in sim, and diff. If the
   accumulating-grid model is wrong, this catches it in an afternoon instead of
   after a training run.

---

## Q0. BUILD STATUS, 2026-08-12

Everything lives in `sim/`, pure torch, no Isaac Lab dependency. All tests run
with plain python.

**COPY LIST, corrected 2026-08-12 on the Windows side.** The `sim/` folder alone
is not enough - `tests/test_sim_grid.py` imports `ray_extractor` from the repo
root, so these go to `C:/tank_rl/` as well:

```
C:/tank_rl/sim/            the whole folder
C:/tank_rl/wavefront.py
C:/tank_rl/ray_extractor.py
C:/tank_rl/tests/test_wavefront.py
```

Do NOT put `.\isaaclab.bat -p C:/tank_rl/wavefront.py` in a confirmation list:
it has no `__main__` and prints nothing. Verified passing on Windows under
torch 2.11.0+cu128 and under Isaac Lab's own interpreter, all three suites.

| Module | Status | Verification |
|---|---|---|
| `wavefront.py` (repo root) | **DONE** | 43 checks, 200 random maps vs an independent Dijkstra, exact |
| `sim/tank_spec_sim.py` | **DONE** | every constant sourced from TANK_SPEC.md |
| `sim/tank_dynamics.py` | **DONE** | 51 checks against MEASURED behaviour |
| `sim/sim_grid.py` | **DONE** | 33 checks, rays match the deployed extractor exactly |
| `sim/footprint.py` | **DONE** | 20 checks; SDF vs an edge-walking polygon reference to 9e-8 m, collision and clearance vs exhaustive scans of every cell |
| `sim/world_gen.py` | **DONE** | 33 checks; rooms verified SEALED by flood fill and DRIVABLE by the real planner at all 8 levels |
| `sim/tank_task.py` (obs + reward) | **DONE 2026-08-13** | 113 checks after the pre-training audit: every obs index, all 12 reward terms, the F.2 ratios, the settle gate, the replan clamp, geodesic-positive-around-a-wall, ray-hold + latency-ring semantics, D2 lying-boot-map correction, cold starts, drift, waypoint-pays-once |
| Env wrapper + train script (`tank_env_v2.py`, `train_v2.py`) | **DONE 2026-08-13** | rsl_rl 3.0.1 VecEnv (no AppLauncher - the body is analytic), curriculum L.6 wired, smoke-trained; 16.2k steps/s at 4096 envs with D2 + latency + noise + drift live. Audit closed D 3.4, G 5.8, D2, K 4.1, the waypoint-farming exploit and the quantised-away wheel bias - see HANDOFF "PRE-TRAINING AUDIT" |
| Play / eval with smoothness metrics (`play_v2.py`) | **DONE 2026-08-13** | P.2/P.3/P.5: outcome rates, path ratio, |dw/dt|, dither per metre, approach-deceleration fraction, min-clearance percentiles. **P.4 (100-pair held-out scanned room) NOT built** |
| Training run 1 | **DONE**, superseded | 2300 iters, 98.3M steps, mean_level 4.94. 500-episode eval at D3: **14:1 goals per collision (bar 3:1, PASSES)**, 12.8% collisions (bar 10%, misses), path ratio median 1.093x, deceleration 35.3%, **76% timeouts**. Keeper `checkpoints/v2_model_2299_FINAL.pt` |
| Training run 2 | in progress 2026-08-14 | Three fixes: completable routes, a dither term that can actually see dither, interpolated waypoints. Live: **timeouts 76% -> 3%, success 1-8% -> 13-28%**. Its checkpoint and logs are what section R was measured on |
| The 2026-08-17 rebuild: obs 144, rewards, ray floor, map memory, world heights | **DONE 2026-08-17** | `test_retrain_fixes.py`, ten groups, each pinned to the measured number that motivated it: throttle clipping, braking cost, flank blindness, GAE window, contact, geodesic density, low-clutter crossing, the low channel, map decay, the smaller bugs. **Section R** |

### The three defects run 1 exposed, all fixed (details in HANDOFF CHANGE LOG)

1. **The task was impossible.** Mean generated route 9.88 m needs 39.2 s; the
   episode was 30 s. A PERFECT driver could finish 34% of them. The policy
   drives at 91% of V_MAX at the median - it was never slow, it was graded on
   a clock it could not beat. Fixed by `EPISODE_STEPS` 3000 plus a route
   budget in `reset_idx`; now 100% completable.
2. **The dither term could not see dither.** Quadratic in w, but real
   oscillation crosses zero smoothly: measured |w| at a flip is 0.017 rad/s,
   so it charged 0.02% of a step of progress while the tank reversed steering
   1.71 times per metre. `dither: -0.0000` on every log line meant "not
   measuring". Fixed with a flat per-flip cost.
3. **The curriculum was inert** for the first 66 iterations because promotion
   required full-route success. Fixed to promote on each goal, per CLAUDE.md
   section 4.

### What the verification actually established

- **The body reproduces the robot, not a physics engine.** All three measured
  rise taus, the fall tau, all five rows of the measured yaw curve, the 0.164 m
  stopping distance and the 1.82 s settling time come out of the simulator
  within a few percent. The arc integrator closes a circle to 5.5 um over
  3.25 m, and the residual is provably float32 round-off rather than model
  error.
- **Simulated rays are the same measurement as real rays.** Over 4600 ray
  comparisons across random scenes and poses, `sim/sim_grid.py` and the
  deployed `ray_extractor.py` agree exactly, zero mismatches.
- **The measured coverage signature is reproduced, not asserted.** Standing
  still the sim gives 9 of 16 valid sectors with sectors 5-11 blind, which is
  the hardware measurement exactly, and a pivot fills all 16.
- **The rectangle unlocks exactly the capability it was adopted for.** Measured
  on the 5 cm lattice: the rectangle drives a 0.20 m corridor, the disc needs
  0.40 m, a **2.0x** improvement, and the narrowest corridor it takes is its own
  width plus one cell. Pivoting in place is confirmed to sweep the full 0.1797 m
  bounding radius, so heading genuinely matters and a heading-free shape would
  be unsafe.

### A cross-module hazard the build found

**`wavefront.py` indexes `[iy, ix]`; every sim module indexes `[ix, iy]`.** Both
are internally consistent, both suites passed, and neither noticed, because on a
square grid the mismatch transposes the world instead of crashing. It even looks
correct in a centred empty room, and only fails once the room is off-centre -
which is why it survived until `world_gen` first fed a real room to the planner.

Crossed by name in `world_gen.to_planner()` / `from_planner()`, with a test that
asserts the unadapted call silently returns all-INF rather than raising. **Any
future code calling the planner with a sim grid must go through those.**

**SECOND INSTANCE, found 2026-08-13 by `test_tank_task.py`:** `sim_grid.py` is
ALSO on the [iy, ix] side, because it deliberately copies the deployed
`ray_extractor.py` (`grid[iy, ix]`). An earlier world_gen comment mislisted it,
and `tank_task.py` trusted the comment: the truth grid reached the sensor
untransposed, so the policy's rays and validity flags described a transposed
world while collision and clearance stayed correct. Fixed by
`tank_task.to_sensor()`, pinned by asymmetric off-diagonal checks in
`test_tank_task.py` sections 1 and 9. The same suite also caught the grid
being built at 128 sensor rays where `sim_grid` requires 256 (stationary
coverage collapsed 9/16 -> 2/16); `tank_task` now inherits the module default
instead of pinning a count.

### Two things the build corrected in the plan

1. ~~The fall tau is 0.4556 s on the floor~~ **WRONG, corrected 2026-08-12 by
   direct measurement.** `measure_fall_tau.py` gives **0.195 s** on the floor
   over 3 runs at 100 Hz, and a coast distance of **0.079 m**, not 0.164 m.

   The 0.4556 s had been reverse-engineered to reproduce the 0.164 m that Phase
   B2 reported - but B2 integrated `|delta position|` over 2.0 s of 12 Hz poses
   while the tank stops in ~0.44 s, so ~19 of 24 samples were pure noise and
   inflated the result by roughly 0.09 m. At 0.4556 s the sim coasted **2.3x too
   far**. `sim/tank_spec_sim.py` and `sim/tests/test_dynamics.py` are updated and
   all three suites pass.

   The decay model is **genuinely ambiguous**: exponential R^2 0.946 against
   linear 0.965. Keep the first-order lag, since the rest of the sim uses one,
   but `DECEL_LINEAR_RADPS2 = 17.10` is recorded as the alternative.
2. **The LiDAR's effective field of view is 200 deg, not 180.** Derived, not
   assumed: the measurement puts the widest valid direction at 90 deg and the
   narrowest blind one at 112.5 deg, so the half-FOV lies between them. At
   180 deg the sim gives 7 valid sectors instead of 9.

---

## Q. BUILD ORDER

1. **Wavefront planner** (B.1). Both sides depend on it, and it unblocks the
   geodesic reward.
2. **Accumulating grid with visibility marking** in sim (D.3). Delivers the
   validity flags, rear-ray dropout and four plan items at once.
3. **Sim rewrite**: 2-wheel body, rectangle footprint, asymmetric lag, real
   mass, quantised actions, the new observation and reward.
4. **Train.**
5. **Mapping stack on the Jetson** (B.2 to B.6). Independent of training and can
   proceed in parallel.
6. Camera, later.

---

## R. THE RUN 2 AUDIT AND WHAT IT CHANGED, 2026-08-17/18

Everything in this section is **implemented in `sim/` and pinned by
`test_retrain_fixes.py`**, ten groups of checks, each asserting against the
measured number that forced the change. The measurements come from
instrumenting the run 2 checkpoint and its logs, not from intuition.

The theme, and the reason there are so many at once: **five separate channels of
the learning signal were dead or inverted.** The speed channel had no gradient
at all, the progress channel read exactly zero on nine steps in ten, the
clearance channel paid more for slowing down than for speeding up, the credit
window was shorter than the robot's own stopping distance, and the rays could
not see the region the clearance penalty was charging for. None of this is
tuning. In every case the policy was behaving correctly for the problem it was
actually given, which is why more training never moved it.

### R.1 A low-obstacle channel, observation 112 -> 144 - HIGH

Indices **112..143** are 32 ray distances to the nearest thing **below** the
main sensing band, same index convention as the main fan (0 dead ahead, CCW,
11.25 deg), **normalised by 1.5 m, not 3.0 m**.

The main band starts 0.07 m up, so everything under it was invisible. That
includes the window between the **0.0330 m ground clearance** and the 0.07 m
band floor: objects tall enough to stop the tank dead and too short for it to
see. There was no observation from which a policy could have avoided them.

**Why 1.5 m and not the 3.0 m the main rays use.** The LiDAR's beam rings land
on the floor at a spacing that grows with the **square** of range: 52 mm at 1 m,
447 mm at 3 m. Past about 1.5 m a small object simply falls between two rings.
Reporting a range beyond that would not be an optimistic estimate, it would be a
claim of "clear" about ground the sensor never sampled, and the policy would
learn to trust it. Clipping at 1.5 m keeps the channel honest: within it the
floor is genuinely sampled, beyond it the channel says nothing.

### R.2 The reward set, rebuilt - HIGH

All in `sim/tank_task.py`.

| Term | Was | Now | The measurement that forced it |
|---|---|---|---|
| Raw action out of box | nothing | **`W_ACTION_OOB` -0.5** on the actor output outside [-1,1] | median raw throttle **+1.65**, clipped on **76.7%** of steps, P(a sampled throttle lands below full speed) = **0.03**. In 97% of training samples the env executed V_MAX regardless of what the network said, so the speed gradient was identically zero |
| Clearance | -2.0 per metre of deficit, flat per step | **`W_CLEARANCE` -0.25 scaled by speed, with a `CLEARANCE_STATIC_FRAC` 0.35 floor**, plus **`W_APPROACH` -0.5 scaled by speed SQUARED** | a flat per-step charge is paid once per step, so halving speed past a wall **doubled** the bill: measured **95 steps and -15.27** at full speed against **190 steps and -30.55** at half. Maximum throttle was reward-optimal next to an obstacle |
| `CLEARANCE_TARGET_M` | 0.15 m | **0.30 m** | the perceive-decide-stop chain is **0.190 m** (0.081 ray age + 0.031 command filter + 0.079 coast). A 0.125 m band was **1.52x too narrow to brake inside** |
| Collision | **-20**, terminal | **-8**, **not terminal** | see below |
| Contact | did not exist | **`W_CONTACT` -0.15 per step while touching**, `CONTACT_LIMIT_STEPS` 500 (10 s) before the episode is written off | see below |
| Unknown-space caution | -0.1 x v | **-0.5 x v** | at -0.1, charging full speed into fully unmapped space still netted **+0.021 per step**. It was worth entering the fog |
| Yaw dither | flat per flip plus a quadratic term | **flat per flip only** | the quadratic half measured **1540x smaller** than the flat cost. It never decided anything |
| Corridor centering | `< 0.5` compared against normalised rays | **compared in metres** | `self.rays` are normalised by `RAY_MAX_M`, so the bare threshold meant **1.5 m**, and the effective weight was **-0.0167 per metre** rather than -0.05 |

**Why the clearance term has a static floor.** The first attempt scaled **both**
halves by speed, which is clean in theory and made **parking free of them**. The
64-env gate caught it immediately: the policy froze solid at **-0.0006 m/s**.
`CLEARANCE_STATIC_FRAC` 0.35 is the floor that keeps standing next to a wall
from being cost-free, while still making the moving case cost 3x more. This is
what the 2 minute gate is for, and it paid for itself again here.

**Why the collision penalty dropped from -20 to -8.** Two arguments, both of
which are really the same one. First, the -20 was explicitly priced by the
future the episode ended (CLAUDE.md says so in as many words), but the episode
no longer ends, and at gamma 0.997 the value function now sees that cost itself
rather than needing it front-loaded. Second, it was drowning everything else: a
random policy re-enters contact **6.4 times per episode**, so at -20 it was
charged about **-128** against roughly **+150** for an entire good episode.
**85% of the whole training signal was one term.**

**Why contact is no longer terminal.** The policy had **never once acted from a
state where it was touching something**, so every state following a real bump
was off-distribution, which is exactly the state on hardware where behaviour
matters most. It also made the V_MIN -0.10 reverse gear unlearnable: it was
built "for extraction" while extraction ended the episode (section E). The body
**refuses to move INTO geometry** - translation is blocked, yaw is retained - so
pivoting and reversing both stay available while touching, and only being wedged
for `CONTACT_LIMIT_STEPS` 500 writes the episode off.

### R.3 The geodesic field is sampled BILINEARLY - HIGH

Nearest-cell lookup made the progress reward read **exactly zero on 90.2% of
steps**. The tank covers **6.2 mm per control step** on a **50 mm** grid, so
nine steps in ten end in the cell they started in and the main learning signal
was simply absent from them. Bilinear sampling of the same field takes that to
**24% zero**, which is genuine lateral and stationary motion.

**This retracts an earlier diagnosis.** A previous audit read those zeros as
over-inflation of the reward field and changed the inflation on that basis.
Measured: **0.0% of the zeros came from an infinite geodesic.** The diagnosis
was wrong, the inflation was never the cause, and **that change has been
reverted**. Worth remembering as a pattern: a symptom that looks like a map
problem and is actually a sampling problem.

### R.4 The credit window now matches the stopping distance - HIGH

**gamma 0.99 -> 0.997, lam 0.95 -> 0.97.**

The GAE window is `1 / (1 - gamma x lam)`. At 0.99 x 0.95 that is **16.8 steps**,
which at V_MAX is **0.104 m of travel** - against a **0.190 m**
perceive-decide-stop chain. An action taken early enough to actually avoid a
collision retained almost none of the penalty for the collision it avoided, so
the only avoidance the credit assignment could teach was avoidance that begins
too late to work. At 0.997 x 0.97 the window is **30.4 steps = 0.188 m**, sized
against the chain by construction.

Same class of defect as the clearance inversion: the reward was right and the
mechanism carrying it backwards in time was not.

### R.5 `RAY_MIN_M` 0.10 split out of `SELF_RADIUS` - HIGH

`SELF_RADIUS` was doing two unrelated jobs under one number. It **stays at
0.20 m as the CLOUD self-filter** (the chassis circumradius is 0.1797 m, so
returns inside it are the robot's own body), but the **ray march floor drops to
`RAY_MIN_M` 0.10 m**.

Rays are cast from the centre and the chassis half-width is only **0.0953 m**,
so a 0.20 m march floor blinded the robot to everything within **0.105 m of its
own flanks**, which is **64% of the range the clearance reward charges for**.
The policy was being penalised for a quantity it could not observe. Measured
directly: a ridge fit of the clearance penalty against the **whole**
observation vector returns **R^2 = 0.026**, so **97.4% of that penalty was
unpredictable noise** from where the policy sits.

Changed identically in `sim/sim_grid.py` and the deployed `ray_extractor.py`.
The sim-equals-deployed-extractor invariant that Q0 verified over 4600 rays is
precisely what makes a change like this safe to make on both sides at once, and
it is worth keeping that way.

### R.6 Map memory decays only what it looked through - HIGH

Decay now applies **only to cells the current scan looked through**, instead of
to every cell on every scan.

The tank is blind over a **157.5 deg rear arc**, so anything it turned away from
stopped being refreshed and simply faded: measured, an occupied cell fell below
the occupied threshold in **46 scans**, which is **3.7 s, or 1.1 m of driving**.
End to end, at **4.7 s the planner routed straight back through a barrier the
tank had just avoided**. Section D.1's entire argument for keeping the rear -
"the grid IS the map and the map remembers" - was false in the code that was
running.

It still forgets things it **looks at and cannot find**, in about 4 s, which is
the behaviour that was wanted: a chair that moved should disappear. The fix
separates forgetting what you looked for from forgetting what you turned your
back on.

### R.7 Obstacles have a HEIGHT - HIGH

Every obstacle now carries a height, and **two independent thresholds** decide
what that height means:

- **solid** if height > `GROUND_CLEARANCE_M` 0.0330 m: it collides
- **visible** if height >= a per-episode band floor drawn from
  `BAND_LO_RANGE_M` (0.05, 0.25) m, which models the floor-plane calibration
  error the robot actually meets rather than assuming a perfect one

| Class | Height | Note |
|---|---|---|
| `WALL_HEIGHT_M` | 2.0 m | perimeter, partitions, alcoves |
| `CLUTTER_HEIGHT_M` | 0.035 to 0.60 m | boxes and furniture, deliberately straddling the visibility floor |
| `LEG_HEIGHT_M` | 0.15 to 0.80 m | chair and table legs |
| `DYN_HEIGHT_M` | 0.50 m | people and pets, always well inside the band |
| `LOW_HEIGHT_M` | **0.004 to 0.030 m** | cables, cords, thresholds: entirely below ground clearance, so the tank drives OVER them |

Measured on the generated rooms: from level 2 up, about **45% now contain
something solid the tank cannot see**, and **16% contain an object in the 0.033
to 0.07 m trap window**. Both figures were **0%** before, which is why no
previous policy ever needed the low-obstacle channel and why none of them would
have learned to use it.

Crossing low clutter is not free either, because it is not free on hardware:

- `CROSS_DECEL` **0.55 m/s^2**, scaled by item height over ground clearance
- `CROSS_YAW_KICK` **2.5 rad/s per metre of height**, with the sign fixed per
  episode: a real cable pulls the same way each time you cross it
- a **stall** if the tank is below `CLIMB_V_MIN` **0.08 m/s** on anything over
  `CLIMB_FREE_H` **0.012 m**. Tracks climb a step with momentum or not at all,
  which makes creeping over an obstacle a losing strategy exactly as it is in
  reality

### R.8 OPEN: one "caution" observation input - UNDECIDED

Add a single scalar input, randomised during training and settable at runtime,
that dials the policy between careful and fast.

**For:** one checkpoint would serve both a crowded room and an empty corridor,
and it is the natural home for L.7's "slow down when localisation confidence
drops", which currently has an argument and no input to act through.

**Against:** every other input is a measurement of the world and this one is a
knob, so there is nothing to validate it against, and it can quietly become a
second speed limit interacting with V_MAX in ways no test would catch.

**The cost is the real issue: one dimension, decided before the run.** Adding it
afterwards is another full training run, which is the trap section C was written
to avoid. If it goes in, it goes in as **idx 144**, and it goes in now.
