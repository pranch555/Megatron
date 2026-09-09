# TRAINING_CHANGES.md - every change going into the v3 retrain, and why

Written 2026-08-18. This is the complete list of what differs between the
policy that drove into a bag on 2026-08-17 (`v2b_model_3999_FINAL.pt`, run 2)
and what the next training run will use. Every entry has three parts: what
it was, what it is now, and the MEASUREMENT that forced the change. Nothing
here was changed on intuition.

Every change is already implemented in `sim/`, `train_v2.py` and the
deployment files, and pinned by `test_retrain_fixes.py` (10 groups) plus the
`sim/tests/` suites. All pass as of 2026-08-18 on this machine.

The rule that ties the whole list together, from HANDOFF section 0:

> Five separate channels of the learning signal were dead, inverted or
> unobservable. In every case the policy was behaving correctly for the
> problem it was actually given, which is why more training never moved it.

---

## 0. THE PLAN THAT DID NOT CHANGE

For clarity, this is what stays. Do not re-litigate these:

| Setting | Value | Why it stays |
|---|---|---|
| Algorithm | rsl_rl 3.0.1 PPO, `OnPolicyRunner` | worked across three projects |
| Network | actor and critic `[128, 128, 64]` ELU | plenty for a 144-dim reactive task |
| Exploration | `entropy_coef 0.0` plus **`MIN_NOISE_STD 0.15` floor** clamped after every update | run 1 collapsed to std 0.00 without it; Task B ran away with entropy > 0 |
| Learning rate | 5e-4 adaptive at `desired_kl 0.01`, clip 0.2 | never a limiting factor |
| Rollout | `num_steps_per_env 24`, 5 epochs, 4 minibatches | tuned at 4096 envs; keep 4096 |
| Episode | 3000 steps = 60 s at 50 Hz, 3 to 5 goals per route | run 1 at 1500 could not finish routes |
| Curriculum | 8 levels of room complexity, promote on each goal, demote on collision | the promote-on-full-route version was inert for 66 iterations |
| One network | `[goal] + rays -> (v, w) -> wheels`, no Task A driver | the Hiwonder board's speed loop tracks to 1%, measured |
| Geodesic progress | +10 per metre along the wavefront field, privileged truth | Euclidean progress punished driving around obstacles |
| The 2 minute 64-env gate | mandatory before any long run | caught two run-ending bugs in this very rebuild, see section 9 |

---

## 1. THE OBSERVATION: 112 -> 144 dims

### 1.1 New low-obstacle channel, indices 112..143

| | |
|---|---|
| **Was** | nothing below the 0.07 m sensing band was observable at all |
| **Now** | 32 ray distances to the nearest thing BELOW the band, same index convention (0 dead ahead, CCW, 11.25 deg), normalised by **1.5 m not 3.0** |
| **Measured** | the tank has 0.0330 m of ground clearance and the band starts at 0.07 m, so anything 33 to 70 mm tall stops it dead and is invisible. Across 22,400 audited sensor frames there was essentially no solid-but-unseen case, so no policy had ever needed a defence. The 08-17 bag was exactly this shape |
| **Why 1.5 m** | the LiDAR is 0.249 m up tilted 32 deg down, so its beam rings land on the floor at spacing growing with the SQUARE of range: 11 mm at 0.4 m, 52 mm at 1.0 m, 114 mm at 1.5 m, 447 mm at 3.0 m. Past 1.5 m a 10 cm object gets fewer than one ring. Claiming range beyond that reports "clear" about floor the sensor never sampled |
| **Files** | `sim/sim_grid.py` (`low_grid`, `low_rays`), `ray_extractor_v2.py` (`extract_low_rays`), `sim/tank_task.py` idx 112..143. Sim and robot cross-checked to 0.00e+00 over 15 random poses |

### 1.2 `RAY_MIN_M = 0.10` split out of `SELF_RADIUS`

| | |
|---|---|
| **Was** | one constant `SELF_RADIUS 0.20` served as both the cloud self-filter AND the ray march floor |
| **Now** | `SELF_RADIUS` stays 0.20 for the cloud (chassis circumradius is 0.1797, so returns inside it are the robot's own body); ray march floor drops to **`RAY_MIN_M 0.10`** |
| **Measured** | rays are cast from the centre and the chassis half-width is 0.0953 m, so a 0.20 m floor blinded the tank to everything within 0.105 m of its flanks: **64% of the band the clearance reward charges for**. A ridge fit of the clearance penalty against the whole observation gave **R^2 = 0.026**: 97.4% of that penalty was noise from the policy's point of view. An object against the front bumper used to read 3.000 m; it now reads 0.100. Blind fraction 64% -> 1.7% |
| **Files** | `sim/sim_grid.py:79`, `ray_extractor.py:82`, changed identically |

### 1.3 Ray noise pinned to the measured value

| | |
|---|---|
| **Was** | `RAY_NOISE_STD 0.05 m` (the old Task C value) |
| **Now** | `RAY_NOISE_STD_M 0.0145 m`, measured on the L2 |
| **Why** | 0.05 was 3.4x too much; the L2 is a better sensor than the sim assumed. HANDOFF 0.12 item 4 suggests randomising this later |

### 1.5 Arrival headings ON, per goal leg, `heading_task_frac` 0.25 -> **0.30** - DECIDED 2026-08-18

> **SUPERSEDED 2026-08-20, and the version below was BROKEN.** The
> requirement was a random ABSOLUTE WORLD yaw handed to the policy as
> sin/cos at obs 6, 7. The policy has no absolute-yaw input anywhere - every
> other angle it sees has already had yaw subtracted - so it was unreadable:
> measured byte-identical across 8 different robot yaws while the reward
> bonus swung -4.89 to +4.89, i.e. **35% irreducible noise on the +10
> arrival** across a third of all legs. It is now the ROBOT-FRAME error to
> put `ARRIVAL_FACE_OFFSET_RAD` on the goal, and it is required on EVERY leg
> (`heading_task_frac` 1.0). CLAUDE.md section 14.

| | |
|---|---|
| **Was** | the plumbing existed (obs 6/7 sin,cos of a required arrival yaw, obs 8 flag, `W_ARRIVAL_HEADING 5.0` x cos(error) on arrival) at a default 0.25, BUT the flag and heading were drawn **once per episode** and reused for every goal in the route: one fixed absolute yaw at 3-5 different places, which teaches almost nothing |
| **Now** | `_draw_heading()` rolls a fresh flag and heading **per goal leg**, at reset and again on every goal advance. About 30% of legs require one |
| **Why** | the camera goal source on the roadmap needs "arrive FACING the object", a heading that depends on where the goal is. Turning it on now is free; the observation is frozen once training starts, so adding it later is a full retrain. Pinned by group 11 of `test_retrain_fixes.py`: 30% at reset, unit sin/cos when set, exact zero when not, 100% re-rolled on advance, bonus 5.0 vs arrival 10.0 |

### 1.4 Frame stack and latency (unchanged, listed for completeness)

Indices 80..111 carry the previous ray refresh. Each episode also draws an
extra 1 or 2 whole frames of delay (`LATENCY_MS_RANGE` 80 to 180 ms), so
total observation age spans 80 to 240 ms, bracketing the measured 60 to
210 ms chain. The low channel rides the same latency ring.

---

## 2. THE REWARD, TERM BY TERM

All in `sim/tank_task.py`. Full set after the changes: progress, arrival,
waypoint, collision, contact, clearance, approach, action_oob, action_rate,
time, dither, reverse, reverse_blind, unknown_caution, centering,
arrival_heading, boot_forward (decaying, section 9b).

**As of 2026-08-20 that list is out of date twice over: `dither` and
`unknown_caution` are both DELETED.** The live set is: progress, arrival
(with the facing bonus folded in), waypoint, collision, contact, clearance,
approach, action_oob, action_rate, time, reverse, reverse_blind, centering,
boot_forward. `sim/tests/test_tank_task.py` group 8 pins it.

### 2.1 `W_ACTION_OOB = -0.5` - NEW

| | |
|---|---|
| **Was** | did not exist |
| **Now** | -0.5 x (raw actor output outside [-1, 1])^2, summed over both channels |
| **Measured** | rsl_rl emits an unsquashed Gaussian and the env clamps it, so past the clip the reward is flat and nothing pulls the mean back. On `v2b_model_3999`: **median raw throttle +1.65, clipped on 76.7% of steps, P(a sampled throttle lands below full speed) = 0.03**. In 97% of samples the body executed V_MAX regardless of what the network said. **The speed gradient was identically zero.** |
| **Gate result** | `action_oob` decays to ~0 within 40 iterations. If it does not, nothing downstream is real |

### 2.2 Clearance shaping rewritten: `W_CLEARANCE` -2.0 flat -> **-0.25 x speed** with `CLEARANCE_STATIC_FRAC 0.35`

| | |
|---|---|
| **Was** | `-2.0 x deficit` charged once per control step, regardless of speed |
| **Now** | `-0.25 x deficit x (0.35 + 0.65 x speed)` where speed is the fraction of V_MAX |
| **Measured** | a flat per-step charge is a RATE, and steps spent beside an obstacle are inversely proportional to speed, so slowing down doubled the bill: **95 steps and -15.27 at full speed against 190 steps and -30.55 at half.** Conditional on being near an obstacle, full throttle was reward-optimal. Confirmed behaviourally: mean speed 0.276 m/s at under 5 cm clearance vs 0.279 m/s in the open, and **all 16 recorded collisions at 85% of top speed with no deceleration in the preceding half second** |
| **Why the 0.35 floor** | the first version scaled BOTH clearance terms by speed, which made parking free of them. The 64-env gate caught the policy sitting completely still at **-0.0006 m/s**. The floor keeps standing next to a wall from being cost-free while still making the moving case cost 3x more (section 9) |

### 2.3 `W_APPROACH = -0.5 x speed^2` - NEW

| | |
|---|---|
| **Was** | did not exist. **No term anywhere rewarded braking.** `unknown_caution` was the only speed-dependent term and it keyed on map validity, not proximity |
| **Now** | `-0.5 x deficit x speed^2` |
| **Why** | scaled by speed squared, the total over a stretch of ground is proportional to speed, so this is the term that actually pays for slowing down near things. `clearance` (linear in speed) is speed-neutral over distance; `approach` is the gradient toward braking |

### 2.4 `CLEARANCE_TARGET_M` 0.15 -> **0.30**

| | |
|---|---|
| **Measured** | the perceive-decide-stop chain is **0.190 m** (0.081 ray age + 0.031 command filter + 0.079 coast). A 0.125 m wide shaping band was **1.52x too narrow to brake inside**: braking had to begin 0.065 m before the reward said anything |

### 2.5 `W_COLLISION` -20 -> **-8**, and collision is NO LONGER TERMINAL

| | |
|---|---|
| **Was** | -20, episode ends on contact |
| **Now** | -8 charged ONCE on the way in; the body refuses to move INTO geometry (translation blocked, yaw retained); episode continues |
| **Why non-terminal** | the policy had **never once acted from a state where it was touching something**. Every state after a real bump was off-distribution, exactly the state on hardware where behaviour matters most. It also made the `V_MIN -0.10` reverse gear ("for extraction") unlearnable: extraction ended the episode. Pivoting and reversing both stay available while touching |
| **Why -8** | two arguments, really one. The -20 was explicitly priced for a TERMINAL event ("the lost future must be priced explicitly"), and the future is no longer lost. And it drowned everything: a random policy re-enters contact **6.4 times per episode**, so at -20 it was charged **-128 against about +150 for a whole good episode. 85% of the entire signal was one term.** Caught by the gate (section 9) |

### 2.6 `W_CONTACT = -0.15` per step, `CONTACT_LIMIT_STEPS = 500` - NEW

| | |
|---|---|
| **Was** | n/a, contact was terminal |
| **Now** | -0.15 per step while wedged; only 500 steps (10 s) of continuous contact writes the episode off as `stuck` |
| **Why 10 s** | raised from 2 s on request. Getting unstuck is a manoeuvre (back off, turn, try a different line), not a reflex, and a 2 s budget cut the attempt off before one could finish. Staying wedged the full 10 s costs -75, so bumping is bad and not recovering is far worse. That is the gradient wanted |

### 2.7 `_lookup` nearest-cell -> **bilinear** (geodesic progress)

| | |
|---|---|
| **Measured** | the tank covers 6.2 mm per control step and the geodesic grid is 50 mm, so it read the same value about eight times running: **`progress` was exactly zero on 90.2% of steps.** Bilinear sampling of the same field takes that to 24%, which is genuine lateral or stationary motion |
| **Retraction** | an earlier audit blamed over-inflation of the reward field and changed the inflation. Measured: **0.0% of the zeros came from an infinite geodesic.** The diagnosis was wrong and that change has been reverted. A symptom that looked like a map problem was a sampling problem |

### 2.8 `W_UNKNOWN_CAUTION` -0.1 -> **-0.5** - SUPERSEDED, THE TERM IS DELETED

> **2026-08-20: removed entirely.** Re-measured over real rollouts it was
> **0.16% of the reward mass, firing on 2.6% of steps**. The -0.1 -> -0.5
> change below was 5x on almost nothing: the weight was never the problem,
> the quantity it multiplies by was. The forward cone reads 99.0-99.98%
> observed at EVERY curriculum level, and still does with the boot pivot
> scan removed, because the fan points where the tank drives.

| | |
|---|---|
| **Measured** | at -0.1 the term maxed at -0.031 per step against +0.062 of progress, so charging full speed into completely unmapped space **still netted +0.021 per step**. It was worth entering the fog. It also fired on 0.10% of steps and contributed 0.00% of the reward mass |

### 2.9 Dither: quadratic term retired, flat `W_DITHER_FLIP -0.05` per sign change kept

| | |
|---|---|
| **Measured** | the quadratic `max(0, -w_t x w_(t-1))` is blind to real oscillation, which crosses zero smoothly: |w| at a flip is 0.017 rad/s, so it charged 0.00001 per step. Run 1 logged `dither: -0.0000` on every line while reversing steering **1.71 times per metre**. The flat per-flip cost sees every reversal regardless of amplitude, and the quadratic half measured **1540x smaller** than it and never decided anything |
| **Zigzag note** | this is the fix for the weaving. Re-running the run 1 policy with jitter-free waypoints changed nothing (1.80 flips/m), so the wobble was LEARNED because nothing charged for it. This term is what charges for it |

### 2.10 `centering` compared in metres, not normalised units

| | |
|---|---|
| **Was** | `self.rays < 0.5` on rays already normalised by `RAY_MAX_M`, so the threshold actually meant **1.5 m** and the effective weight was -0.0167/m instead of -0.05 |
| **Now** | compared in metres |

---

## 3. PPO CREDIT WINDOW, `train_v2.py`

> **SUPERSEDED 2026-08-20 by the 12.5 Hz policy rescale.** The table below
> is the 50 Hz reasoning and is kept because the ARGUMENT is still the one
> that matters; the NUMBERS moved when a policy step became 80 ms instead of
> 20 ms. Current values, in `train_v2.py`, are **gamma 0.99 and lam 0.88**,
> giving a value horizon of 100 steps = 8 s and a GAE window of 7.8 steps =
> 0.62 s = 0.19 m at V_MAX, which is the same physical window the row below
> was aiming at. Do not copy 0.997 / 0.97 out of this table.

| | Was (at 50 Hz) | Then (at 50 Hz) |
|---|---|---|
| `gamma` | 0.99 | **0.997** |
| `lam` | 0.95 | **0.97** |
| GAE window `1/(1 - gamma x lam)` | 16.8 steps = **0.104 m** at V_MAX | 30.4 steps = **0.188 m** |
| Value half-life | 1.38 s | 4.61 s |

**Measured:** the perceive-decide-stop chain is 0.190 m. At a 0.104 m window,
an action taken early enough to actually avoid a collision retained almost
none of the penalty for the collision it avoided; the only avoidance credit
assignment could teach was avoidance that begins too late to work. Measured
on the deployed checkpoint: it decelerated at goals exactly as late as the
0.104 m window permitted and not one step earlier. Same defect class as 2.2:
the reward was right and the mechanism carrying it backwards in time was not.

---

## 4. THE WORLD, `sim/world_gen.py`

### 4.1 Obstacles have a HEIGHT

| | |
|---|---|
| **Was** | a bool lattice. Every obstacle infinitely tall, always in the band, always seen, at every range, with probability 1 |
| **Now** | every cell carries a height, read by two independent thresholds: **solid** if height > `GROUND_CLEARANCE_M 0.0330` (collides); **visible** if height >= this episode's band floor |
| **Classes** | `WALL_HEIGHT_M` 2.0; `CLUTTER_HEIGHT_M` (0.035, 0.60), bottom chosen just above the 0.0330 clearance so it spans the trap; `LEG_HEIGHT_M` (0.15, 0.80); `DYN_HEIGHT_M` 0.50; **`LOW_HEIGHT_M` (0.004, 0.030)** new, cables and cords, entirely below clearance so the tank drives OVER them, `LOW_COUNT` (2, 9) per room from level 2 |
| **Measured** | before: over 300 rooms, **zero** obstacles in the 33 to 70 mm trap window. After: from level 2 up, **~45% of rooms hold something solid the tank cannot see**, and **16%** hold an object in the trap |

### 4.1b Free-standing small clutter on the OPEN floor - NEW 2026-08-18

| | |
|---|---|
| **Was** | short clutter existed only as `_wall_clutter`, boxes pushed against walls. The open floor, where the tank actually drives, held nothing short. Measured over 200 rooms per level: **only 17-22% of rooms held an object in the 33-70 mm trap, and every short object was wall-adjacent** |
| **Now** | `_free_clutter`: 1-3 cell blobs (5-15 cm) placed at least 3 cells inside the walls, one at a time so each has its own height from `CLUTTER_HEIGHT_M (0.035, 0.60)`. Count per level `FREE_CLUTTER_COUNT` {2: 1-3, 3: 2-4, 4: 2-5, 5-7: 3-6}. `LOW_COUNT` also raised (2, 9) -> **(3, 12)** |
| **Measured after** | trap-window rooms **17-22% -> 32-45%** across seeds at level 3+; **198/200** level-4 rooms have a short object touching no wall; drive-over items ~17 -> ~23 cells per room |
| **Height mix, added later the same day** | free items no longer draw uniformly from 0.035-0.60 (that is right for furniture, wrong for floor items, and made them read as "all taller than the tank" in the viewer). `FREE_HEIGHT_BANDS` / `FREE_HEIGHT_WEIGHTS`: **30%** trap 33-70 mm, **30%** low box 7-20 cm, **25%** around tank height 20-40 cm, **15%** tall 40-60 cm. Measured at level 5: rooms with a trap object **~40% -> 80%**, half of all short cells now below the tank's 0.3048 m fitted height |
| **Why** | the 08-17 failure was a bag in the middle of the floor. The world had no such thing: shoes, bags, toys, charger bricks are free-standing, and they are what the low channel exists for. Pinned by two new checks in `sim/tests/test_world_gen.py` |

### 4.1c Dynamic obstacles SLOWED, `DYN_SPEED_MS` (0.5, 1.5) -> **(0.15, 0.60)**

| | |
|---|---|
| **Was** | plan L.2 "people walk at 0.5-1.5 m/s" |
| **Why** | V_MAX is 0.31 m/s. A 1.5 m/s mover was **5x faster than the tank** and structurally unavoidable: it did not teach avoidance, it taught that collisions with red spheres are random. Seen in the viewer as movers that appeared to teleport. 0.15-0.60 brackets the tank's own speed (0.5x to 2x), the band where avoidance is learnable. Indoors near a small robot, people and pets slow down and drift. Pinned: max speed <= 2 x V_MAX |

### 4.1d The viewer now shows heights (`view_v2.py`)

Not a training change, but it is why the world looked empty. The old viewer extruded **every** occupied cell to 2 m and skipped the drive-over items entirely, so a 35 mm shoe rendered as a wall pillar and cables were invisible. Now: grey = walls, **orange** = short objects inside the band at true height, **red** = the 33-70 mm trap, **yellow-green plates** = drive-over items, red spheres = movers. Verified headlessly on a level-5 room: 11 distinct short heights from 36 mm to 62 cm, 6 trap cells, 26 low plates, all of which the old viewer hid.

### 4.2 Per-episode band floor, `BAND_LO_RANGE_M (0.05, 0.25)`

| | |
|---|---|
| **Was** | the sensing band was assumed perfectly placed at 0.07 m |
| **Now** | each episode draws its band floor from 0.05 to 0.25 m |
| **Why** | on hardware the band's true position depends on the floor-height setting and the tilt calibration, and BOTH were wrong on the drive that failed (`--floor-z` defaulted to 0.0 putting the band at 0.32 to 0.60 m; the tilt calibration was 3 to 4 deg stale, 21 cm of displacement at 3 m). Training against the miscalibration it will actually meet |

### 4.3 Crossing low clutter costs something

| Constant | Value | What it models |
|---|---|---|
| `CROSS_DECEL` | 0.55 m/s^2 scaled by height / clearance | crossing costs momentum. A deceleration, not a per-step fraction, so a 20 cm strip of cable is not charged for its length |
| `CROSS_YAW_KICK` | 2.5 rad/s per metre of item height, sign fixed per episode | one track meets it first; a real cable pulls the same way each crossing |
| `CLIMB_V_MIN` | 0.08 m/s | below this, anything over `CLIMB_FREE_H` 0.012 m stalls the tank. Tracks climb a step with momentum or not at all, so creeping over an unknown low object is a losing move in sim as in reality |

**Measured:** a cable crosses at any speed and pushes the tank 1.7 deg off
course; a 30 mm item crosses at speed but stalls it if it crawls. This is a
disturbance-rejection lesson, not a classification lesson: the tank cannot
tell any of it apart from bare floor.

---

## 5. THE MAP, `sim/sim_grid.py` and `ray_extractor.py`

### 5.1 Decay applies only to cells the current scan looked through

| | |
|---|---|
| **Was** | every cell faded 2% per scan whether or not the sensor was pointed at it |
| **Now** | only cells inside the current scan's swept region decay |
| **Measured** | with a 157.5 deg rear blind arc, anything turned away from fell below the occupied threshold in **46 scans = 3.7 s = 1.1 m of driving.** End to end, at 4.7 s the planner routed straight back through a barrier the tank had just avoided. Now a wall survives 19 s of looking away (tested); something that genuinely moved is still forgotten in about 4 s (tested) |

---

## 6. SENSING ON THE ROBOT (changed identically to sim, so the retrained policy meets what it trained on)

| Change | File | Why |
|---|---|---|
| Floor plane fitted from the cloud EVERY SCAN | `floor_plane.py` (new), `control_node_v2.py` | replaces the hand-typed `--floor-z` and absorbs mount tilt drift together. Exact to 0.0 mm with up to 95% of the floor cluttered; absorbs a 4 deg tilt error to 0.6 mm. Works because an object on the floor can only push a return UP, so the lowest return per 0.25 m patch is unbiased |
| `--floor-z` default 0.0 -> tracked | `control_node_v2.py` | the 0.0 default put the band 0.32 to 0.60 m above the real floor; the tank is 0.3048 m tall with the LiDAR fitted |
| Low channel extractor | `ray_extractor_v2.py` | see 1.1 |
| `RAY_MIN_M 0.10` | `ray_extractor.py` | see 1.2 |
| Look-through-only decay | `ray_extractor.py` | see 5.1 |

(The `--floor-z` row quotes the tank at 0.3048 m, which was its height with
only the LiDAR fitted and was correct when this was written. Taped 2026-09-08
with the camera stack on it is **0.4318 m**, and the sensing lid followed to
0.48 m. The row is left as written; the defect it records is unaffected.)

---

## 7. DEPLOYMENT CHANGES MADE 2026-08-18 (this session)

These do not affect the training run but they affect the FIRST DRIVE of the
retrained policy, and two of them were open defects.

| Change | File | Why |
|---|---|---|
| **`--time-scale` default 1.52 -> 1.0** | `control_node_v2.py` | HANDOFF 0.3 defect 1. The 1.52 belonged to the OLD 0.5 m/s policy. v2's V_MAX 0.31 was chosen so the whole action box is executable (RETRAIN_PLAN G.5.9), so nothing needs dilating. Worse, v2 applied k INVERTED relative to v1, which below saturation made per-step displacement 2.31x training. At k = 1.0 the inversion is the identity, so the defect is inert |
| **Config header in the log** | `control_node_v2.py` | HANDOFF 0.3 defect 6. v2 wrote nothing about how it was launched, which is why the 08-17 drive's `--floor-z` is unknown to this day. Now logs goal, checkpoint, time_scale, max_wheel, stop/arrival radii, floor mode, scan settings, dry_run |
| **Startup pivot scan, TWO turns in ~10 s** | `startup_scan.py` (new), `tests/test_startup_scan.py` (17 checks), `control_node_v2.py` | RETRAIN_PLAN B.2, built. Before driving, the tank pivots in place at `--scan-throttle 0.30` of `--max-wheel` (2.45 rad/s per side, 1.27 rad/s yaw, under the ~2 rad/s FAST-LIO divergence limit, 5.0 s per turn) until it has completed **`--scan-turns 2.0`** (~10 s, ~120 scans at 12 Hz) AND ray coverage reaches `--scan-coverage 0.70`, or `--scan-timeout 25` s. Two turns because the point is DENSITY: cells cross the occupied threshold only after enough hits, and a 33-70 mm object in the low channel needs repeated samples. First turn maps the room, second hardens it. Fills the grid to 70-94% instead of the 9/16 a stationary tank gets. Goes through the safety layer; a pure pivot has no forward part so the forward-arc stop lets it through nose-to-wall. `--skip-scan` disables. Steps logged with `phase: scan` / `phase: drive` |
| ~~**Sim warm-start seed matches the two-turn pivot**~~ **REVERSED 2026-08-20: `COLD_START_FRAC` is now 1.0, no training episode gets a pivot prefill. The `prefill(pivot=True)` path is kept and still tested because it is the mechanism for seeding the map from a PRE-SCANNED ROOM.** | `sim/sim_grid.py` `prefill()`, `PIVOT_HEADINGS 16`, `PIVOT_PASSES 2` | the 70% of training episodes that start "warm" are seeded with the same density the real pivot delivers: 16 headings x 2 passes instead of the old 8 x 1, so every cell is hit at least twice. The other 30% (`COLD_START_FRAC`) still start with a single forward scan, because mid-mission the tank constantly faces unswept space and the validity flags and `unknown_caution` need that signal. Deliberately KEPT: the map is never seeded from truth, only from the stored `world.map` (which lies at levels 6-7) through the raycaster, so nothing behind a wall is ever pre-filled |
| Per-step `phase` field | `step_logger` calls | so a replay can separate the scan from the drive |

Still open on the deployment side: `--vel-from-wheels` (defect 5; pose
differentiation on a stationary tank showed 35% of V_MAX and 44% of W_MAX of
pure noise on obs idx 10/11), and `control_node_v2.py` still has no
integration test. And item 1 overall: **why the tank did not move on 08-17.**

---

## 8. WHAT THE RETRAINED POLICY WILL LEARN THAT THE OLD ONE COULD NOT

Reading the changes as capabilities rather than constants:

1. **To slow down near things.** `approach` pays for it, `clearance` no
   longer punishes it, and the credit window is long enough to connect the
   braking to the collision it avoided.
2. **To modulate speed at all.** `action_oob` restores the gradient that
   the clipped Gaussian had erased.
3. **To use the reverse gear and to recover from a bump.** Contact is
   non-terminal, with 10 s and a per-step drip to learn extraction in.
4. **To avoid a thing it cannot see in the main band.** The low channel
   gives it a signal for the 33 to 70 mm trap; the world now contains one in
   16% of rooms.
5. **To not creep over low items, and to not thrash when shoved.** The
   stall, drag and yaw kick teach momentum-based crossing.
6. **To trust the rear of the map.** Look-through-only decay means a wall it
   turned away from is still there when it turns back.
7. **To drive straight.** The flat per-flip dither cost is the first term
   that actually measured the weaving.
8. ~~**To be careful in the fog.**~~ **WITHDRAWN 2026-08-20.**
   `unknown_caution` was measured at **0.16% of the reward mass, firing on
   2.6% of steps**, and has been deleted. Raising it -0.1 -> -0.5 was 5x on
   almost nothing: the forward cone reads 99.0-99.98% observed at every
   curriculum level, because the fan points where the tank drives and fills
   itself in. This capability will NOT be learned, by decision. See
   CLAUDE.md section 14.

---

## 9. THE TWO BUGS THE 64-ENV GATE CAUGHT, so nobody skips it

Both introduced by the changes above. Both invisible to reasoning. Both
obvious within 60 iterations of a 2 minute run.

1. **`W_COLLISION` -20 was priced for a terminal event.** Once contact
   stopped ending the episode, a random policy re-entered contact 6.4 times
   per episode and was charged -128 against about +150 for a whole good
   episode. Collisions were 85% of the entire signal. Repriced to -8.
2. **The policy learned to sit completely still.** Mean speed -0.0006 m/s.
   Scaling both clearance terms by speed made stopping free of them, and the
   widened band meant driving near a wall cost 8.7x what progress paid.
   Fixed with `CLEARANCE_STATIC_FRAC` 0.35 and a rescale to about 2.4x.

The general rules these left behind:

> When you change what terminates an episode, every reward weight priced
> against that termination is now wrong.

> Any penalty that vanishes at zero speed makes "stop moving" a free lunch.

> Before trusting any reward term, measure its actual contribution over a
> real rollout. A term that reads -0.0000 is not behaving, it is not
> measuring.

---

## 9b. TWO MORE BUGS THE GATE CAUGHT, 2026-08-18 - AND WHY 30 ITERATIONS IS NOT ENOUGH

Found the afternoon of 2026-08-18 by running the 64-env gate at **200
iterations** instead of 30. The 30-iteration run looked entirely healthy
(action_oob decayed, all terms present, no NaN, moving) and would have
passed. Both bugs only show once the policy has had time to settle into a
behaviour, which at 64 envs is iteration ~100-150.

**RULE CHANGE: the gate is now 200 iterations, ~2.5 minutes, and it must show
`Reward / progress` clearly positive and rising by the end, with `Mean reward`
turning upward. A gate that only proves "not broken" is not the gate.**

### 9b.1 The policy learned to SPIN IN PLACE (gate 1)

Probed `model_199.pt`: raw throttle **+0.07**, raw steer **+0.48 constant**,
body speed **0.022 m/s** (7% of V_MAX), 1 arrival in 600 steps x 256 envs,
noise std collapsed to the 0.15 floor by iteration 150. From its own term
table: the only large term was `time` -0.010/step and the only positive term
was `progress` +0.0013/step. Cheapest behaviour: minimise everything else
and eat the clock.

The reward landscape was NOT wrong. A scripted "full throttle at the
waypoint" driver earns **+0.030/step of progress**, 23x the spinner and 3x
`time`. The policy never found that region before the floor locked in.

**Fix: `W_BOOT_FORWARD = 0.03`, `BOOT_ITERS = 300`.** A bonus for forward
body speed (fraction of V_MAX) that decays linearly to ZERO by iteration
300. An on-ramp, not a repricing: nothing remains afterwards to game. Wired
through `install_iteration_hook` in `train_v2.py`; play and eval never set
the iteration so they see 0. Verified: +0.0296 at iter 0, +0.0148 at 150,
+0.0000 at 300.

### 9b.2 The reverse penalties were a CLIFF, not a slope (gate 2, and the real bug)

With the bootstrap on, gate 2 got WORSE: mean reward fell monotonically
**-5 -> -45 -> -186 -> -280**. Probed: throttle **-0.14**, body speed
**-0.014 m/s** (creeping backwards while spinning), paying **`reverse` -0.050
and `reverse_blind` -0.044 on 100% of steps**, nine times `time`.

Cause: `reversing = (self.dyn.v < 0).float()`, a **step function on the sign
of v**. 1 mm/s of settling jitter backwards paid the full -0.05 plus the full
-0.5 x (1 - rear_known). And `rear_known` DECAYS while the tank sits still
(only swept cells refresh), so `reverse_blind` ramped against time alive,
which is exactly the falling-reward curve. A step function has no gradient
from -1.4 cm/s to +1.4 cm/s: the fix is 3 cm/s away and the reward says
nothing about the direction.

Same defect class as the clearance-per-step inversion (2.2): a term
measuring a STATE where it should measure a QUANTITY.

**Fix: both terms now scale with reverse speed as a fraction of |V_MIN|:**
`reversing = (-v / 0.10).clamp(0, 1)`. Full weight at a deliberate 10 cm/s
extraction, half at 5 cm/s, and **1 mm/s of jitter costs -0.0055 instead of
-0.55** (measured in the pinned test). Pinned in `sim/tests/test_tank_task.py`
group 5 (two new checks) and the term list.

### 9b.3 Gate 3, after both fixes

| iteration | `progress` | `Mean reward` | noise std |
|---|---|---|---|
| 25 | -0.0006 | -28 | 0.44 |
| 100 | +0.0023 | -124 | 0.23 |
| 125 | +0.0047 | -131 (bottom) | 0.16 |
| 175 | +0.0134 | -111 | 0.15 |
| 199 | **+0.0121** | **-104, climbing** | 0.15 |

Probed `model_199.pt`: throttle **+0.38 std 0.33** (varying, not locked),
body speed **0.116 m/s** (5x gate 1), and **`progress` is the largest term**
at +0.015/step. The first of the three that shows learning rather than a
stable habit. Steer still biased +0.49: expected at 1/64th of the real run's
experience.

## 10. DECIDED-BEFORE-THE-RUN ITEMS (still open as of writing)

Both are structural: free now, another full retrain later.

| Item | Where | Recommendation |
|---|---|---|
| Arrival headings, obs slots 6, 7, 8 | HANDOFF 0.12 item 1 | **DECIDED ON, 2026-08-18.** See 1.5 below |
| Caution dial as idx 144 | RETRAIN_PLAN R.8 | **DECIDED OFF.** Every other input measures the world; this one is a knob with nothing to validate it against, and it can quietly become a second speed limit interacting with V_MAX |

Not blocking: `measure_floor_noise.py` (may let the band floor drop 7 -> 5 cm;
`BAND_LO_RANGE_M` already covers it), `room_band.npz` (the held-out exam,
missing from this folder, lives at `C:\tank_rl\room_band.npz`).

---

## 11. THE COMMANDS

```
:: pin the fixes (passes now)
python C:/Users/user/Downloads/simTankJetson_2026-08-18/simTankJetson/test_retrain_fixes.py

:: the gate, mandatory, 200 iterations ~2.5 minutes - progress must be positive and rising by the end (section 9b)
.\isaaclab.bat -p C:/Users/user/Downloads/simTankJetson_2026-08-18/simTankJetson/train_v2.py --num_envs 64 --max_iterations 200

:: the run
.\isaaclab.bat -p C:/tank_rl/train_v2.py --num_envs 4096 --max_iterations 2000 --headless

:: on Colab, mount Drive FIRST, then
pip install -q "rsl-rl-lib==3.0.1" tensordict tensorboard
python /content/Megatron/train_v2.py --num_envs 4096 --max_iterations 2000
```

Read the run in this order: `Curriculum / mean_level` (the skill meter),
`Policy/mean_noise_std` (>= 0.15; exactly 0.15 is the floor working),
`Episode / goals_reached` (3 to 5 is a full route), `Reward / progress`
(positive early), `Reward / action_oob` (decaying to ~0 in the first 40
iterations).

After the run: load the checkpoint into the real task and log every reward
term's actual contribution over a rollout. That is how every defect in this
file was found; none was visible from reading the code.
