# aug20night.md - verification pass on chnages.md, plus six new findings

Written 2026-08-20. Everything marked **MEASURED HERE** was reproduced on this
machine, in this session, with plain python3 and numpy, no GPU and no policy.
Everything marked **READ FROM CODE** was confirmed by opening the file and is
cited with `file:line`. Everything marked **FROM DOCS** is taken from
`CLAUDE.md` / `TANK_SPEC.md` / `HANDOFF.md` and was not re-run.

Interactive visual for all of the geometry below:
**https://claude.ai/code/artifact/9b5b7073-22c4-439b-984c-b2a6a96be8c8**

The probe that found the headline bug has been copied into the repo so this
record stays reproducible:

```
python3 tests/test_waypoint_bearing.py
```

numpy only, no torch, no GPU, runs in under a second. It currently PRINTS the
failure rather than asserting it. **Turn it into a real assertion (error under
3 degrees) once the line-of-sight shortcut lands**, so it becomes the permanent
regression test this class of bug never had.

---

## 0. THE SHORT VERSION

`chnages.md` is substantially correct. Its headline finding reproduces exactly.
Two of its items are stale because the code moved on. Six further problems were
found in this pass, and **one of them silently disables three reward terms the
moment you narrow the ray fan**, which is the change you asked for.

Nothing in `sim/` has been modified. All of this is still to do.

**Do these four first. None need a GPU:**

1. Line-of-sight shortcut in `sim/tank_task.py::_descend_waypoints`
2. Empty-room waypoint bearing test, tolerance 3 degrees
3. `W_MAX` 0.6 to 2.0, with `V_MAX` pinned at 0.3096 and decoupled
4. Write the scripted pure-pursuit expert and make it the pre-run gate

Then run the expert. If it drives straight and stops on the goal, the task is
finally learnable and a retrain is worth the GPU time. If it does not, do not
train.

---

## 1. VERIFYING chnages.md

### 1.1 The waypoint quantisation - CONFIRMED, MEASURED HERE

Ran the repo's own `wavefront.wavefront()` and `wavefront.waypoints()` on a
completely empty 8 m room, 10 cm plan grid, robot at the centre, goal 3 m out,
sweeping the goal bearing:

```
goal bearing    0    5   10   20   30   40   50   60   70   80   85   90
wp1 bearing   0.0 38.6 45.0 45.0 45.0 45.0 45.0 45.0 45.0 45.0 51.4 90.0
error        +0.0 +33.6 +35.0 +25.0 +15.0 +5.0 -5.0 -15.0 -25.0 -35.0 -33.6 +0.0

worst |wp1 bearing error| in a COMPLETELY EMPTY room: 35.0 deg
```

Matches the report exactly. For any goal between 10 and 80 degrees the policy
is commanded to drive at exactly 45 degrees. The octile field (orthogonal 1,
diagonal sqrt2) makes "all diagonal then all straight" cost the same as the
straight line, so steepest descent always emits a dog-leg and the 0.5 m
lookahead lands on the diagonal leg.

**The tank is not driving badly. It is following bad directions perfectly.**

### 1.2 W_MAX 0.6 still in place - CONFIRMED, READ FROM CODE

`sim/tank_spec_sim.py:91`. Computed from the spec module:

| quantity | value |
|---|---|
| drivetrain counter-rotate ceiling | 4.29 rad/s (246 deg/s) |
| W_MAX the policy may ask for | 0.60 rad/s (34 deg/s) |
| fraction of the tank the policy gets | **14%** |
| min turn radius at V_MAX | **0.516 m** |
| ARRIVAL_RADIUS_M | 0.25 m |
| ratio | **2.06x** |

The derived-V_MAX trap is real and confirmed by arithmetic: setting
`W_MAX = 2.0` through the line 95 formula drops V_MAX from 0.3096 to
**0.1920 m/s**, a 38% speed cut that would read as a regression.

### 1.3 Map memory 3.63 s - CONFIRMED

`sim/sim_grid.py:55`, `DECAY = 0.98`, `HIT_MAX 5.0`, `OCCUPIED_AT 2.0`.
`ln(2/5)/ln(0.98) = 45.4` updates at 12.5 Hz = **3.63 s**.

Note a partial mitigation already in the code that `chnages.md` does not
mention: since 2026-08-17 the decay only applies to cells the current scan
actually looked through (`sim/sim_grid.py:226`), so cells outside the field of
view keep their values. Rear memory therefore persists longer than 3.63 s. The
planner-versus-sensor grid split is still worth doing, but it is less urgent
than the report implies.

### 1.4 The test gap - CONFIRMED, READ FROM CODE

`sim/tests/test_tank_task.py` sets `t.wp` **by hand** at lines 193, 194, 208,
214, 416, 417, 423, 430, 505, 1002 and then verifies the observation encoding.

Exactly one test calls `_descend_waypoints` (line 380) and it checks only:

- that waypoint 1 is on the correct side of the robot (a sign check)
- that the two lookaheads are ordered by distance

**No test anywhere asserts the bearing accuracy of a generated waypoint.**
Everything downstream of the number was tested and the number never was.

**No scripted expert driver exists anywhere in the repo.** Grepped for
`pure_pursuit`, `pure-pursuit`, `scripted expert`. Zero hits.

### 1.5 The three landmines - ALL CONFIRMED

- `sim/tank_task.py:656`, the last line of `_replan`, recomputes waypoints for
  the WHOLE batch. `reset_idx` calls `_replan` at line 779. So `WAYPOINT_EVERY
  = 5` is not in force during training.
- `sim/tank_task.py:496`, `_inflate` uses `torch.roll`, which wraps at the grid
  edge. Benign today only because the outer ring is always solid.
- The module docstring says progress is measured to the FINAL GOAL; lines 287
  and 433 use `self.goal_i`, the CURRENT goal. Code is right, comment is wrong.

### 1.6 No goal-relative observation - CONFIRMED

`sim/tank_task.py:863`, `observations()`. 144 dims: two waypoints, arrival
heading, flags, velocities, previous action, 128 ray-related. **Nothing about
the goal.** When the waypoint stream is wrong the policy is structurally unable
to notice.

### 1.7 TWO ITEMS THAT ARE STALE - do not act on these as written

**Item 3, "gamma 0.99 gives a 2 second horizon".** `train_v2.py:197` already
runs **gamma 0.997**, widened 2026-08-17. That is a 6.7 s value horizon, and
the report's `0.99^500 = 0.0066` becomes `0.997^500 = 0.223`. The arrival bonus
is not invisible. Grepped every python file: 0.997 is the only gamma in the
repo.

What IS still true is the other half of the item: `RAY_HOLD_STEPS = 4`, so
**3 of every 4 decisions see a byte-identical observation**. Decimating to
12.5 Hz is still worth doing for the 4x rollout cost and the shorter credit
chain, just not for the reason given.

Also worth knowing: the GAE window is `gamma * lam = 0.997 * 0.97 = 0.9671`,
which is 30.4 steps = **0.61 s**, deliberately matched to the 0.190 m
perceive-decide-stop chain. That is the number to reason about, not gamma.

**Item 4, "dynamic obstacles at 0.5 to 1.5 m/s".** Already fixed.
`sim/world_gen.py:65` reads `DYN_SPEED_MS = (0.15, 0.60)`, slowed 2026-08-18
for exactly the reason the report gives. The promotion asymmetry in the same
item is real and is covered in section 2.1 below.

---

## 2. SIX NEW FINDINGS

### 2.1 THE CURRICULUM ONLY GOES UP - READ FROM CODE

`tank_env_v2.py:157`:

```python
lv = (lv + info["reached"][done_idx] - collision[done_idx].long()).clamp(0, N_LEVELS - 1)
```

`chnages.md` section 4 notes promotion can be +5 while demotion is at most -1.
True, but it is worse than that.

Since the 2026-08-17 change that made contact non-terminal,
`info["collision"]` is `self._entered`, which means **"entered contact on this
exact step"** (`sim/tank_task.py:1017`). An episode ends by
`stuck | success | timeout`:

- a **stuck** episode entered contact 500 steps earlier, so `_entered` is False
- a **success** or **timeout** almost never coincides with a fresh bump

So **the demotion term is near-permanently zero and `mean_level` is a one-way
ratchet.** `Episode / collision_rate`, computed from the same flag at
`tank_env_v2.py:143`, is near-meaningless for the same reason.

`info["contact"]` is the flag that was wanted. It is already in the info dict.

This is CLAUDE.md section 12.4 biting a second time:

> When you change what terminates an episode, every reward weight priced
> against that termination is now wrong.

The reward weights were repriced. **The curriculum was not.**

**Fix:** use `info["contact"]`, and cap promotion at +1 per episode.

### 2.2 THE LIDAR OFFSET: 9 cm BY TAPE, 5.75 cm BY PIVOT FIT

`tank_lidar_offset.json` records `offset_forward_m = 0.0575`, circle radius
0.0598, RMS 8.05 mm, 144 samples over 650 degrees of pivoting. Pranav
tape-measures about **9 cm**. That gap is 3.25 cm, far outside the fit's own
error bars, so it is not measurement noise.

**Both are probably right and they measure different things:**

- the **tape** measures from the geometric middle of the chassis to the LiDAR
- the **pivot fit** measures from the **centre of rotation** to the LiDAR

On a tracked vehicle those are not the same point. The centre of rotation sits
where the track pressure distribution balances, and this tank carries heavy
mass mounted high and forward.

Reading: **the tank rotates about a point roughly 3.25 cm ahead of its
geometric centre.**

**Which number to use where:**

- For undoing the pivot swing in the FAST-LIO pose, **keep 5.75 cm**. That
  number is correct by construction; it is what makes the reported position
  stop moving during a pivot. `control_node_v2.py:186` applies it, and
  `control_node_v3.py` inherits it by importing `Ros2SourceV2` at line 826.
  Substituting 9 cm would over-correct and reintroduce a swing the other way.
- For the **body rectangle**, the sim is wrong. `sim/footprint.py:90` builds a
  symmetric rectangle about `dyn.x, dyn.y`, and `sim_grid` puts the sensor
  0.0575 m ahead of that same point. The sim assumes rotation centre and
  geometric centre coincide.

**Consequence:** if the rotation centre really is 3.25 cm forward, the rear
overhang during a pivot is `0.1524 + 0.0325 = 0.185 m`, not 0.1524 m. **The
rear corner sweeps a circle 21% bigger than the sim models.** The sim believes
the tank can pivot in tighter spots than it can, which shows up as clipping
something behind while turning in place.

**How to settle it, 5 minutes, no GPU:** put a marker under the geometric
centre of the chassis, pivot 360 degrees, see whether the marker stays put or
traces a small circle. A circle of about 3 cm radius confirms the offset, and
`RectFootprint` needs the same offset applied.

### 2.3 RAYS ARE CAST FROM THE CHASSIS CENTRE, NOT THE SENSOR

**Pranav is right that they should come from the front.**

| what | origin used | correct? |
|---|---|---|
| map filling, `sim_grid.update()` line 249 | sensor, +0.0575 m fwd | yes |
| ray extraction, `sim_grid.rays()` line 428 | **chassis centre** | no |
| robot ray extraction, `ray_extractor_v2.extract_rays_v2()` line 255 | **chassis centre** | no |

Sim and robot agree with each other and both disagree with the hardware. The
`OBSERVED_FRACTION = 0.9` comment at `sim/sim_grid.py:118` even acknowledges
the mismatch ("the grid is filled from the sensor, which sits 0.0575 m ahead of
the chassis centre the rays are cast from") and works around it rather than
fixing it.

### 2.4 THE MOUNT TILT IS NOT MODELLED AT ALL

**FROM DOCS** (`TANK_SPEC.md:340`): the LiDAR sits **0.249 m** up, tilted about
**32 deg** down. That downward tilt is deliberate; it is what lets the tank see
the floor near itself. Its price is a **dead zone directly in front** where no
beam lands. Pranav reports at least **15 cm**.

**READ FROM CODE:** there is no mount angle anywhere in `sim/`. Grepped for
`MOUNT_H`, `mount_height`, `LIDAR_H`, `tilt`, `TILT`. Zero hits in
`tank_spec_sim.py`.

The near blind zone is stood in for by `SELF_RADIUS = 0.20`
(`sim/sim_grid.py:56`), whose stated job is a **cloud filter** throwing away
returns off the tank's own body, centred on the **chassis centre**. That is a
different region from a dead disc centred on the sensor.

**What changes when you fix 2.3 and 2.4 together:**

| | sim today | 9 cm offset + 15 cm dead zone |
|---|---|---|
| blind ahead of the bumper | 0.048 m | **0.088 m** |
| blind past the flanks at mid-body | 0.105 m | **0.025 m** |

So the sim is **too optimistic in front and too pessimistic at the sides**.
Both matter:

- forward blindness is the bag collision
- side blindness is the clearance reward being charged for a distance the
  policy cannot measure, which is the `R^2 = 0.026` finding already recorded in
  `sim/sim_grid.py:70`

Fixing the geometry improves both, in opposite directions.

**The saving grace, and the real danger.** Rays march the **accumulated map**,
not the live cloud, so something mapped at 1 m is still there at 10 cm. The
dead zone only bites for things **never mapped from further out**: a 5 cm bag
below the band at every range, anything that entered from the side, anything
the decay already forgot. That is exactly the 2026-08-17 collision.

**Change these three files together or not at all:** `sim/sim_grid.py`,
`ray_extractor.py`, `ray_extractor_v2.py`.

### 2.5 31% OF THE OBSERVATION CARRIES NO LIVE INFORMATION

With 32 rays spread over a full circle and a 200 degree sensor FOV:

- **15 of 32** main rays point into the arc the sensor cannot see
  (indices 9 through 23)
- **15 of 32** low-channel rays do the same
- **15 of 32** validity flags go with them
- **45 of 144 observation dims, 31%, are constant or replay**

**Pranav asked for the front 120 degrees. Here is what that buys.** The
number that matters is whether an object is wider than the gap between two
rays; narrower than that and it can slip through the fan unseen.

| fan | spacing | 5 cm chair leg | 15 cm shoe | 30 cm bag |
|---|---|---|---|---|
| **360 deg (today)** | 11.25 | 0.25 m | 0.76 m | 1.52 m |
| 200 deg (the real FOV) | 6.25 | 0.46 m | 1.37 m | 2.75 m |
| **120 deg (chosen)** | 3.75 | **0.76 m** | **2.29 m** | full 3 m |
| 90 deg | 2.81 | 1.02 m | full 3 m | full 3 m |

Read the chair-leg column. Today a chair leg only becomes reliably resolvable
at **25 cm**, which is inside the 0.190 m stopping chain plus the dead zone.
The tank essentially cannot see chair legs in time. At 120 degrees that becomes
**76 cm**, three stopping distances of warning. `sim/world_gen.py:31` already
calls chair legs "the classic indoor-robot killer".

**The one thing it costs.** The rear rays are not literally useless: since the
decay fix they replay remembered geometry, and `reverse_blind` reads their
validity flags. Cut them and reversing for extraction goes genuinely blind, and
`V_MIN = -0.10` exists precisely for extraction.

**Recommendation: 32 rays over the front 120 degrees, plus 4 coarse rear
sectors at 60 degrees each**, purely so extraction is not blind. Four dims
instead of fifteen, forward resolution untouched. If you would rather keep it
simple, 120 with no rear is still a clear net win.

### 2.6 THE INDEX REMAP TRAP - THE MOST DANGEROUS ITEM HERE

Ray indices are hard-coded into four reward terms. **The moment the fan
narrows, all four point somewhere else, and none of them error.**

Computed for each fan width:

| reward slice | at 360 deg (today) | at 120 deg | drift |
|---|---|---|---|
| `REAR_SECTORS` rays[12:21] | 135 to 225 deg, the rear | **-13 to +17 deg, straight ahead** | **178 deg** |
| `centering` left rays[4:12] | +45 to +124 deg, left flank | -43 to -17 deg, **right side** | 114 deg |
| `centering` right rays[20:28] | -135 to -56 deg, right flank | +17 to +43 deg, **left side** | 126 deg |
| `FWD_SECTORS` 0-4 + 28-31 | +/-45 deg, contiguous | **two rim clusters, 90 deg hole ahead** | 0 deg |

Three distinct failure modes:

**`reverse_blind` dies silently.** `sim/tank_task.py:1083` reads
`valid[:, REAR_SECTORS].mean()`. Those indices land almost exactly 180 degrees
from where the name says, so `rear_known` reads forward validity, which is
essentially always 1. The penalty multiplies by zero and never fires again.

**`unknown_caution` reads the wrong evidence.** `sim/tank_task.py:1088`. The
midpoint does not move, so a naive range check calls it fine. But the slice
**tears in half**: the nine rays end up in two clusters at the fan rims with a
90 degree hole straight ahead. The term keeps firing, on the two least relevant
directions in the fan. This one is easy to miss; it was nearly missed here.

**`centering` goes inert.** `sim/tank_task.py:1098`. Left and right swap sides,
which is harmless because the term takes `abs()`. What is not harmless is that
both slices collapse to 17 to 43 degrees off the nose, nearly the same
direction, so `left - right` tends toward zero and the term stops measuring
anything.

All three keep running, keep logging, keep producing plausible numbers. **This
is the same shape as the `unknown_caution` term that logged `-0.0000` for a
whole run before anyone noticed** (CLAUDE.md 12.3).

**Fix, in the same commit that narrows the fan:**

- `FWD_SECTORS` becomes the middle third of the fan
- `centering` reads the outer thirds
- `REAR_SECTORS` has no meaning at all unless the 4 coarse rear sectors are
  added
- add a golden-scene test: wall on one side only, assert the centering term has
  the right sign and a non-trivial magnitude

---

## 3. "WHY IS THERE A TURNING RADIUS AT ALL? IT IS A TANK."

**There is not one. The tank can pivot in place and always could.**
`v = 0, w != 0` is a legal action and `TankDynamics` spins the hull on the
spot. Nothing in the code forbids it.

The "0.52 m turn radius" is not a constraint, it is **arithmetic**:
`radius = v / w`. It is the circle you trace if you keep driving at full speed
while turning as hard as you are permitted.

The real limit is the **permission**, `W_MAX = 0.6 rad/s`:

| | value |
|---|---|
| drivetrain counter-rotate | 4.29 rad/s (246 deg/s) |
| policy may ask for | 0.60 rad/s (34 deg/s) |
| 180 deg pivot at hardware max | 0.73 s |
| 180 deg pivot at W_MAX 2.0 | 1.57 s |
| **180 deg pivot at W_MAX 0.6** | **5.24 s** |

**And here is the bind.** With w capped at 0.6, the tank can still turn
tightly, but only by slowing down:

| wanted radius | speed it must drop to |
|---|---|
| 0.52 m | 0.310 m/s (full speed) |
| 0.25 m | **0.150 m/s (48% of top speed)** |
| 0.15 m | 0.090 m/s (29%) |

Meanwhile `progress` pays per metre and `time` charges per step, so the policy
is pushed to arrive fast. Fast means a 0.52 m arc aimed into a 0.25 m circle.
It overshoots, swings round, overshoots again.

**The orbit is the policy correctly optimising a reward that made tight turning
expensive.** Raise `W_MAX` to 2.0 and every radius in that table is reachable
at full speed.

**Where 0.6 came from:** `sim/tank_spec_sim.py:91-95`. It was chosen so the
whole `(v, w)` box stays inside the linear region, and then `V_MAX` was
**derived from it**. The comment explains the derivation but never justifies
the 0.6. It was a free parameter that got frozen by being written down first.

---

## 4. HOW THE TRAINING ACTUALLY WORKS, for the next reader

4096 tanks in 4096 random rooms, all batched on the GPU. Pure torch, **no Isaac
Sim dependency at all**; `isaaclab.bat` is only a python environment that
already has rsl_rl in it.

| file | owns |
|---|---|
| `train_v2.py` | PPO config, the MIN_NOISE_STD 0.15 floor, the boot-bonus hook |
| `tank_env_v2.py` | rsl_rl VecEnv adapter, auto-reset, the curriculum, timeouts |
| `sim/tank_task.py` | the 144-dim observation, all 16 reward terms, contact physics |
| `sim/world_gen.py` | the 8 curriculum levels, obstacle heights, the lying map |
| `sim/sim_grid.py` | the accumulating occupancy grid and the ray extraction |

**The idea the whole reward rests on is privileged asymmetry.** Two distance
fields:

- `self.geo` on `world.static`, the **ground truth**, drives `progress`
- `self.plan` on the robot's **own accumulated grid**, drives the waypoints

The policy sees only rays and waypoints. The reward is allowed to know more.
Progress is geodesic, never Euclidean, which is what killed the old "driving
around a wall is punished" trap.

**Hyperparameters:** [128,128,64] ELU actor and critic, `entropy_coef 0.0` with
a hard 0.15 noise floor clamped after every update, lr 5e-4 adaptive at
`desired_kl 0.01`, 24 steps per env, 5 epochs, 4 minibatches, gamma 0.997,
lam 0.97, `save_interval 100`.

**The discipline that keeps earning its keep** is the 64-env, roughly 2 minute
sanity gate before any long run. It has caught four serious bugs that pure
reasoning missed, including a policy that learned to sit perfectly still and
one that learned to spin in place.

---

## 5. FIX ORDER

### P0 - validate without retraining

1. Line-of-sight shortcut in `sim/tank_task.py::_descend_waypoints`
2. Empty-room waypoint bearing test, tolerance 3 degrees
3. `W_MAX` 0.6 to 2.0 in `sim/tank_spec_sim.py`, `V_MAX` pinned at 0.3096 and
   decoupled from the line 95 formula
4. Build the scripted pure-pursuit expert, make it the pre-run gate

**After 1 to 4, re-run the expert. If it drives straight and arrives, the task
is finally learnable. If it does not, do not train.**

### P1 - all of these change the observation, so they cost exactly ONE retrain between them

5. Narrow the ray fan to the front 120 degrees, plus 4 coarse rear sectors
6. **Remap `REAR_SECTORS`, `FWD_SECTORS` and both `centering` slices in the
   same commit** (section 2.6), with a golden-scene sign test
7. Cast rays from the sensor, not the chassis centre, in all three files
8. Model the near-field dead zone as a disc on the sensor, not `SELF_RADIUS` on
   the chassis centre
9. Add 3 goal-relative dims: distance to goal, sin and cos of its bearing
10. Policy decimation to 12.5 Hz
11. Fix the curriculum demotion flag to `info["contact"]`, cap promotion at +1
12. Revert `W_DITHER_FLIP` (it made dither 37% worse)

### P2

13. Split the planning grid from the decaying observation grid
14. `reset_idx` full-batch waypoint recompute
15. `_inflate` torch.roll wraparound
16. `tank_task.py` docstring correction
17. Confirm the rotation-centre offset by marker test; if real, offset
    `RectFootprint`

---

## 6. THE PROCESS LESSON, which matters more than any single bug

The waypoint defect was measurable in 30 seconds of numpy on an empty room. It
survived a 113-check suite, a three-agent pre-training audit and two 3.5 hour
training runs.

Two habits close this whole class of bug:

1. **Golden-scene assertions on what the generator PRODUCES**, not on how a
   hand-typed value is encoded. Not "the tank correctly reads a waypoint I
   typed in" but "in an empty room, the waypoint the planner produces points at
   the goal".
2. **A scripted expert as a permanent gate.** Roughly 40 lines, no learning,
   just "steer toward the waypoint". 200 episodes per curriculum level,
   reporting success rate, path length ratio, yaw sign changes per metre and
   minimum clearance. Run it before every training run.

> **If a simple hand-written driver cannot do the task, the neural network
> definitely cannot, and you have a task bug rather than an RL problem.**

That single check is the only instrument that separates "the task is
impossible" from "the policy is bad", which is the distinction that has cost
this project the most time.

And the rule from section 2.6 generalises the CLAUDE.md 12.3 lesson:

> **Any reward term keyed to a hard-coded index is one refactor away from
> silently reading the wrong direction. Before trusting any term, measure its
> actual contribution over a real rollout, and assert which physical direction
> its indices point at.**
