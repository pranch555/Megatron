# Handoff - session of 2026-08-24, the turning fault

Previous: `SESSION_2026-08-23_blind.md` (FAST-LIO `blind`), and CLAUDE.md
sections 17 to 19. Nothing here contradicts them.

Pranav, after driving `model_1999` with the `blind` fix in: *"it drives
erratically less compared to before but the turning part is still the same.
it turns way more than it has to and starts driving the wrong way. I think
the turn command and the going straight command is being sent at the same
time because after the tank turns the wrong way it immediately starts to
drive forward no matter what."*

---

## STATE: the dominant cause was found in the drive log, and it is the MAP

**The tank paints phantom obstacles as it drives and can never erase them,
so it drives itself into a cage and spins trying to escape a wedge that is
not there.** Not the policy, not the reward, not the action space.

Everything below is measured, from `logs/drive_v3_2026-08-23_20-26-18.jsonl`
(clean I2C, `vsrc` encoder, `model_1999`). Reproduce any of it with:

```
/mnt/ssd/tank_venv/bin/python analyse_drive.py logs/drive_v3_2026-08-23_20-26-18.jsonl
```

### THE CONTROL THAT SETTLES IT

The tank, parked and motionless, in the same place four minutes apart:

| | position | nearest fan ray |
|---|---|---|
| t = 2-33 s, before it had driven anywhere | (-0.06, +0.00) | **0.70 m** |
| t = 244-304 s, after 27 m of driving | (-0.27, -0.09) | **0.15 m** |

21 cm apart, 4.7x closer, on a tank that had not moved for a minute. The
room did not change. **That is memory, not geometry.** And it grows
monotonically with distance driven: median nearest ray 0.70, 0.70, 0.28,
0.10, 0.10 over the first five 30 s windows.

### A SECOND LOG, PULLED AFTER THIS WAS WRITTEN, AND IT IS BETTER

`logs/drive_v3_2026-08-23_23-35-45.jsonl` boots CLEAN - 1.30 m of nearest fan
ray before the tank has driven a metre - so the ramp is visible bin by bin:

```
   driven (encoders)   nearest fan ray, median
        0-1 m                 1.30
        1-2 m                 0.90
        2-3 m                 0.42
        5-6 m                 0.17
        7-8 m                 0.10      <- the RAY_MIN_M floor
```

**13.0x closer after 7 m of driving, then held at 0.10 m through 33,078
consecutive stationary steps.** The steering split is sharper too:

```
   map clean (>= 0.35 m)   turns TOWARD the waypoint   70.3%
   map caged (<  0.35 m)                               50.1%   <- a coin flip
```

The pose lag re-measures at **273 to 330 ms** on this log (198 and 255 ms of
lead, corr 0.963 and 0.859, third segment rejected at the sweep boundary), so
`POSE_LEAD_S` 0.26 is confirmed by a log it was not fitted to.

Two things in that log that are NOT this fault:

- **`watchdog_odom` on 84% of steps** (211,294 of 251,097). FAST-LIO stopped
  publishing about 10 minutes in and the node sat there for another 80. Worth
  knowing separately; it is why the log is 5044 s long.
- `stop_distance` reads **0.25**, and CLAUDE.md 16.3 raised it to 0.30 two
  months ago. **The raise never took effect**: `control_node_v3` builds
  `SafetyConfig` from `RuntimeConfig` and rewrites it from that snapshot
  every step, so the `SafetyConfig` default is dead code and
  `RuntimeConfig`'s 0.25 won. Now 0.30, re-derived from the CORRECTED coast
  (16.3's own "0.205 m worst coast" was the FAST-LIO-lag figure 16.1
  replaced with 0.0939): worst coast 0.1315 + reaction over a 120 ms stale
  ray 0.0372 + the 0.0624 m from the sensor to the bumper = a 0.2310 m
  floor. 0.25 left 19 mm; 0.30 leaves 69 mm, and refuses no gap down to
  0.6 m because the frames leave the +/-45 deg arc first. See CLAUDE.md
  20.7b.

### THREE DEFECTS IN `analyse_drive.py`, found by that log

It printed *"no growth (0.4x). The near returns are real geometry"* about the
13x collapse above. All three were invisible on the log it was developed
against and fired on the first log it had not seen.

1. **It summed POSE deltas for distance driven** - the construction CLAUDE.md
   16.1 retired, walked back into by the tool written to stop exactly this.
   Over the ESTOP stretch the pose claims **26.9 m** and the encoders say
   **0.000 m**. Now integrated from `|v| * dt`.
2. **It binned by log DURATION over ten**, so 84 minutes with 8 of driving
   gave 505 s buckets and the whole ramp collapsed into bucket one. Now
   binned by DISTANCE DRIVEN.
3. **Its control compared the first and last fifth of IDLE time**, and 95% of
   that log is idle with a dead estimator, so "first fifth" landed at t ~ 200 s
   with the cage already formed. Now a live-estimator baseline before 1 m
   driven against the worst afterwards, and it **refuses a verdict** when
   there is no clean baseline or under 2 m of driving.

> **A diagnostic that can only ever answer will answer wrongly. 19.3 said
> stop writing tests and print the distribution; the same lesson for a tool
> that must have an opinion is to let it say NO VERDICT, and say why.**

Every section now also excludes dead-estimator and pose-frozen steps.

### THE MECHANISM

Two gates, measured from different origins 5.75 cm apart:

```
  PAINT   r from the ROTATION CENTRE >= 0.20 m   ray_extractor.SELF_RADIUS
  CLEAR   r from the SENSOR          >= 0.36 m   sensor_fan.SENSOR_DEAD_ZONE_M
```

A cell between those two surfaces could be painted and could never decay,
never be re-observed and never be erased. It was **immortal**, and because
the robot drives, an immortal occupied cell follows the robot around the
map. The ring is 0.217 m wide dead ahead and 0.102 m at the rear.

CLAUDE.md 19.6b flagged this leak and correctly predicted it had widened
from 6 cm to 22 cm when `blind` went 0.3 -> 0.10. It is the item that was
listed as "next"; it turns out to be the whole story.

### WHAT IT DID TO THE DRIVING, measured

Split every AUTO step on whether the map was clean (nearest ray >= 0.35 m):

| | map CLEAN | map CAGED |
|---|---|---|
| turns TOWARD the waypoint | 73.6% | 65.4% |
| mean \|w_cmd\| | 0.71 | **1.17** |
| mean v_cmd | +0.166 | **+0.051** |
| overshoot past the waypoint bearing, median | **17 deg** | **152 deg** |
| overshoot p90 | 94 deg | 173 deg |

With a caged map the tank stops translating and pivots hard: that is the
trained wedge-escape behaviour (`tank_task.py` teaches back off, turn, go
around) firing on a wedge that does not exist. Rotation per metre over the
five AUTO legs went 57 -> 172 -> 218 -> 420 -> 332 deg/m as the cage closed,
against net displacements of 1.69, 1.53, 1.09, 0.98 and **0.49 m**.

`no_goal` (the planner finding no route) ran 744 steps and `blocked` 399 -
32% of AUTO. The planner agreed the tank was boxed in.

### CLOSED-LOOP PROOF, same room, same seed, same policy

A phantom ring injected at 0.25 m for the first 3 s of the leg and then left
alone, driven through the real grid, planner, policy and safety layer:

| | path in 25 s | rotation | overshoot p90 |
|---|---|---|---|
| the OLD single-mask grid | **0.29 m** | **1085 deg/m** | 60 deg |
| the FIXED grid | **4.35 m** | **94 deg/m** | 33 deg |

0.29 m in 25 seconds at 1085 deg/m is Pranav's *"moves a few inches and then
rotates, a lot"*, exactly. 94 deg/m is the no-phantom baseline (98).

---

## HIS HYPOTHESIS: right observation, different mechanism

*"the turn command and the going straight command is being sent at the same
time"*

Measured, and the answer is no - but the thing he SAW is real.

```
   |waypoint bearing|     mean v_cmd    mean |w_cmd|   driving on
        0- 15 deg           +0.193         0.49          83%
       15- 45 deg           +0.190         0.59          80%
       45- 90 deg           +0.094         0.81          39%
       90-135 deg           +0.004         1.15           2%
      135-180 deg           +0.012         1.49           1%
```

Forward speed IS gated on heading error: it collapses 20x past 90 deg, and
only 1-13% of steps command both v > 0.05 and |w| > 1.0. The policy does not
drive and spin at once.

What he saw is the tail of that table being wide. The tank commits to
forward motion anywhere inside about 45 deg of error, and with a pose a
quarter of a second late it is often further off than it believes. So it
finishes a spin pointing somewhere arbitrary, reads a bearing that looks
acceptable, and drives. **"Immediately drives forward no matter what" is the
45 deg tolerance plus the stale heading, not two commands colliding.**

Section 17.8 already answered the action-space half and the answer has not
changed: a two-motor tank has exactly two controls, and `(v, w)` is the
better basis - per-track outputs put 1.49x more heading noise on the tank
and make "drive straight" a diagonal a diagonal Gaussian cannot express.

---

## WHAT CHANGED

### 1. The phantom ring can now be forgotten - `ray_extractor_v2.py`

`_visibility` returns **two** masks instead of one:

```
  seen   "may I record this cell as FREE?"      floor SENSOR_DEAD_ZONE_M 0.36
  fade   "may this cell be FORGOTTEN?"          floor RAY_MIN_M          0.10
```

`observed` still only ever takes `seen`, so **no free space is invented** -
that is what makes this different from the fix written and reverted on
2026-08-23, which made the paint gate match the clear gate and blinded the
tank to anything tall at 0.15-0.36 m. Nothing here refuses a paint.

**The fade mask is not a blanket.** It is built from the same per-bearing ray
stops, so a near cell only fades when a beam demonstrably passed through it
and stopped further out. Near returns are excluded from the anchor set, so a
real object at 0.20 m that blocks the beam leaves its bearing bin with no
anchor and is **not** faded. A phantom lets the beam through and is. The
geometry backs it: the L2 sits ~0.25 m up tilted 29.719 deg down, so a beam
reaching 1.5 m passes 0.20 m range at ~0.217 m of height - inside the
0.07-0.35 m band, exactly where a tall near obstacle would have stopped it.

Timings: a phantom at HIT_MAX falls below OCCUPIED_AT in 26 scans (2.6 s at
10 Hz). A real obstacle closing from the 0.32 m where a 7 cm object goes
blind to the 0.21 m swept radius takes 3.5 scans at V_MAX, so the memory
that matters outlasts the approach 7x. Cost: 2.19 ms per 20,000-point scan,
2.2% of one core at 10 Hz.

`clear_footprint` stays. It is the stronger and instant statement.

### 2. The pose the policy steers on is predicted forward - `control_node_v3.py`

`POSE_LEAD_S = 0.26`, flag `--pose-lead`, `0` restores the old behaviour byte
for byte. Measured pose age 139 to 407 ms (`analyse_drive.py` section 4,
three usable segments; the two spinning segments peak at the sweep boundary
and are rejected, which is why this is 0.26 and not 0.42). At W_MAX that is
30 deg of rotation the policy cannot see, against a measured clean-map
overshoot of 17 deg median / 94 p90.

**And `model_1999` trained with NO pose lag** - its simulator handed over the
true pose plus 0.63 deg of drift per episode. So predicting forward moves the
robot TOWARD its training distribution. The pose lag was added to the sim
after this checkpoint was trained.

What may and may not use the led pose, and the reasons are in `_lead_pose`:

| | |
|---|---|
| policy, planner, arrival check | **yes** - they read a heading error |
| `grid.update`, `extract_rays` | **no** - the cloud was registered at the pose FAST-LIO reported, and the sim likewise casts rays from the true pose at scan time and delivers them late |
| `safety.feed_pose` | **no** - the divergence check must see the raw stream or it launders the jumps it looks for |

Caps: `w * lead` clamped to W_MAX x lead, `v * lead` to V_MAX x lead x 1.1.
A prediction that wants more than the vehicle can do is a bad velocity
estimate, not a prediction. Position advances along the MIDPOINT heading.

Closed loop, 0.26 s of pose lag injected into the simulator with the pose
AND the cloud delayed together, which is what FAST-LIO does - it registers
with its own estimate, so on the robot the pose and the map it fills are
consistent with each other and both late. Four seeds; the harness's only
stochasticity is range noise, so read these as near-replicates rather than
four independent trials.

| | goal 1 reached | path | rotation | overshoot median |
|---|---|---|---|---|
| no lag, no lead (reference) | yes | 4.29 m | 98 / 95 deg/m | 18 / 39 deg |
| lag 0.26, **lead 0** | **1 of 4** | 2.46-4.60 m | 119-135 deg/m | 28-34 deg |
| lag 0.26, **lead 0.26** | **4 of 4** | 4.51-4.53 m | 117-124 deg/m | 30-33 deg |
| no lag, lead 0.26 | - | 4.25 m | 98 / 89 deg/m | 17 / 33 deg |

Three readings, and the second is a negative result:

- **Injecting the measured lag wedges the tank in 3 of 4 runs** - it stops
  at 2.46 m and stays there - and the lead restores arrival in 4 of 4.
- **The lead does NOT reduce per-crossing overshoot** (30-33 deg against
  28-34). So whatever it is buying here, it is not that. Say so plainly: the
  lag is measured and real, and that cancelling it improves driving is
  SUGGESTIVE, not established. The drive is the test.
- **Over-leading a pose that is NOT late is benign** - the last row leads by
  0.26 s against a source only ~40 ms stale and lands on the reference
  (98/89 against 98/95 deg/m, overshoot 17/33 against 18/39). That is the
  row that makes the single constant safe: the measured age spans 139 to
  407 ms, 0.26 sits in the middle of it, and being wrong by +/-140 ms costs
  nothing measurable.

`sim_server.py` sets its own lead to `0.5 / ODOM_HZ` rather than taking the
default, because its source is not late and the lead should match the pose's
actual age on the platform it runs on.

An honest limit of the harness: arrival is detected by polling the tank's
position, so a fast pass-through can be missed - which is why the last row
reads "-" rather than a count. The lead-0 failures are not that: those runs
stop at 2.46 m and never move again.

### 3. obs 15/16 now describe the command that was APPLIED

`TankPolicyV3.set_command`, called from the loop only when
`st.state != STATE_OK`. Two things could make obs 15/16 a fiction:

- the node returns `(0, 0)` **without calling `step()` at all** on no route,
  no goal, IDLE or MANUAL, so the EMA FREEZES mid-turn. 744 steps of
  `no_goal` in that drive, up to 8 s at a stretch, after which the policy
  resumed from a command it had issued one full spin earlier - `cmd_w` was
  0.8 x a stale 1.5 rad/s before the network's new action got its 20% say.
- `SafetyLayer.filter` strips the forward component when the forward arc is
  blocked and keeps the pivot, and zeroes both wheels on any watchdog. The
  policy was told it was driving at 0.31 m/s throughout.

Gated on the safety state on purpose: ordinary `cmd_to_wheels` saturation is
left alone, because `TankDynamics.cmd_to_wheels` saturates identically in
sim while keeping `cmd_v`/`cmd_w` PRE-saturation. Syncing there would OPEN
the gap this closes.

### 4. `analyse_drive.py` - new, and it is the reusable half

Five measurements, each carrying the control that makes it mean something.
Section 4 in particular **refuses to report a lag whose correlation peak sits
at the edge of the sweep**, because a steady spin correlates at every lag -
that guard is the difference between 0.26 s and 0.42 s.

It exists because four of this project's diagnoses have been log inferences
that a bench measurement then killed (CLAUDE.md 16.7), and every one of them
read an aggregate without its control.

---

## VERIFIED HERE

- `run_all_tests.py` 10 passed, `verify_fixlists.py` **102/102** (18 new
  behavioural checks, section 20), all 5 `sim/tests`, `test_map_hygiene`,
  `test_floor_plane`, `test_retrain_fixes`, `test_runtime_v3`,
  `test_runtime_v2` 26/26
- the four properties of the fade mask, on the real grid: a phantom fades in
  26 scans, a real near obstacle stays solid through 40, nothing near is ever
  marked observed, and a bearing with no returns still remembers for 120
  scans and then fades the moment the tank looks that way again
- the closed-loop drives above, through the real grid, planner, policy,
  safety layer and control loop
- `sim_server.py` still parses and constructs with its own pose lead

## IT HAS BEEN DRIVEN - the map fix holds, the overshoot does not

`logs/drive_v3_2026-08-24_01-45-18.jsonl`, 106 s, `pose_lead_s` 0.26 and
`stop_distance` 0.3 both live. Goal in front: straight line. Goal behind:
reached. Second goal behind: *"it over turned once and then kept over
turning and driving the wrong direction."*

```
                          23-35-45 (before)   01-45-18 (after)
   baseline                    1.30 m              0.72 m
   worst after driving         0.10 m              0.30 m
   ratio                       13.0x                2.4x
   deepest bin median      0.10 m, PINNED      0.30 m, nothing below
   blocked + no_goal        32% of AUTO        123 of 4712 steps
   AUTO legs, deg/m        151 / 401 / 478      51 / 143 / 362
```

0.10 m is `RAY_MIN_M`, the ray-march floor - a cell touching the sensor,
inside the chassis, where nothing real can be. **No bin in the new log goes
below 0.30 m**, which is 0.24 m off the bumper and exactly where a real
obstacle would sit. The first two legs at 51 and 143 deg/m are normal
driving.

**My own tool over-called the residual** - it read 2.4x and said "MEMORY,
not geometry" about a drive whose cage had just been fixed. Driving toward a
wall legitimately reduces the nearest ray. DEPTH is the discriminator the
ratio was missing and the verdict now uses it, saying NOT DECISIVE rather
than guessing. Recovery was considered and rejected: the fan median recovers
in the pre-fix logs too, because the tank turns and the immortal cells sit
behind it - recovery of the FAN does not prove recovery of the MAP.

### The overshoot is the whole chain, and the pose was a fifth of it

Measured clean-map overshoot: median 63 deg, p90 167. The budget at the
|w_cmd| 1.53 the policy commands past 90 deg of heading error:

```
   decision hold, S.POLICY_DT             80 ms    7.0 deg   10%
   pose age measured THIS drive          167 ms   14.6 deg   21%
   command EMA spin-down, ~3 x tau       269 ms   23.6 deg   35%
   yaw coast, FALL_TAU_S                 261 ms   22.9 deg   34%
   TOTAL                                         68.1 deg
```

68 predicted, 63 measured, and **no single term dominates** - which is
exactly why the pose lead never moved the per-crossing overshoot.

69% of that budget was ALREADY in `model_1999`'s training. What was not is
late feedback: its sim gave it the exact instantaneous true v and w and a
true pose, so it could time its deceleration perfectly. On the robot obs 14
is ~75 ms old and the pose 160-330 ms, so the same learned lead fires late
by precisely the amount it cannot see.

**No cheap deployment lever is left, and it is worth not re-attempting.** A
yaw cap has to go below 1.24 rad/s to help, and `V_MAX / 1.24 = 0.25 m` is
the arrival radius - 13.1's orbiting trap. `speed_scale` preserves the
loop-step terms by design, so `--speed 0.6` cuts 68 deg to 53, a 22% gain
and nothing structural. **The retrain is the answer and it is the only item
in front of it.**

### And the pose age varies by drive, so the lead should not be a constant

```
   23-35-45   pose age 273-330 ms   (84% watchdog_odom, sick loop)
   01-45-18   pose age 160-174 ms   (97% ok, healthy loop)
```

Flat 0.26 under-leads on one and over-leads on the other. Total = FAST-LIO's
internal lag + the odom ARRIVAL age, and only the first is a constant. The
arrival age is now logged as `oage` and section 4 reports the split whenever
it is present. **Not made adaptive yet, on purpose:** two or three logs
agreeing on that remainder turns it into a measurement instead of a new
guess. Over-leading is measured benign, so 0.26 is safe meanwhile.

## THE EMPTY-ROOM CONTROL, and a hypothesis killed

`dump_near_field.py --label empty_room`, tank in clear floor, 2026-08-24.
Four captures, both topics:

```
   inside 0.30 m slant:  0 points  (0.00% of the cloud)   x4
   first return in the band: 0.45 m horizontal
   closest return overall:   0.004-0.008 m at +2.58 m = the CEILING
```

Two results.

**1. 19.7 item 1 is CLOSED, from BOTH sides.** The safety case for `blind`
0.10 - "the tank does not return off itself" - is now measured. And a second
run with an object inside 0.30 m reported it present at the correct height
and range, so the chain has no false positive AND no false negative. A
near-field check that only ever saw an empty room would prove the returns
were filtered, not that they were correct.

**2. IT KILLED THE HYPOTHESIS IT WAS TAKEN TO TEST.** The story was that
`SELF_RADIUS` 0.20 sits 8 mm inside `S.SWEPT_RADIUS_M` 0.2080, so the tank's
own rear corners escape its self-filter and paint themselves, and `blind` 0.3
had been hiding it. The arithmetic is real, the timing fit, and it explained
every symptom - worse with rotation, a complete ring, surviving a stop,
immune to the fade. **There are no returns there at all.**

Fifth log-or-reasoning inference on this project killed by a bench
measurement, and the first one caught BEFORE the constant was changed.
`SELF_RADIUS` would have gone 0.20 -> 0.22 on an argument, and being wrong
there blinds the tank at exactly the range that matters.

**What still stands:** near cells cannot be painted from a stationary cloud,
so they are painted when the tank was ELSEWHERE and are not being cleared.
Why the fade does not reach them is the open question.

## AND THE MOUNT HAS DRIFTED AGAIN

```
                            2026-08-23 (19.5b)   2026-08-24
   mount tilt, live IMU      29.498 deg           28.929 deg
   vs tank_level_calib.json   0.221 deg apart      0.790 deg apart
   floor residual off level   0.19, 0.03 deg       1.56, 1.82 deg
```

`dump_near_field` flagged it unprompted. 19.5b established the constant does
not drift on its own - the MOUNT moves - and tightening put it back within
0.22 deg. **Check the screw, and this time use threadlock**: a mount that has
loosened twice in two days wants a mechanical fix, not a third tightening.
Not the cage (the near field is measurably empty), but heading back toward
the 19.8 cm displacement the loose case produced.

## STILL NOT VERIFIED

1. **The open-floor 180**, nothing within two metres. Two minutes, and with
   the cage gone it now isolates the heading loop cleanly. It is also the
   measurement the retrained policy gets graded against, so it is worth
   having before the run rather than after.
2. **The retrain.** Both gates green, four defects modelled, no cheap lever
   left. Push first - Colab trains from the repo.
3. One more drive at some point to fit `POSE_LEAD_S` off the new `oage`
   field, whenever convenient.

Untouched and still open: the I2C harness still wants reseating (16.12c), the
~6 Hz 115 ms loop stall is undiagnosed (17.7), `SENSOR_DEAD_ZONE_M` 0.36 is
still not a measurement (19.7 item 3, and it is now less urgent - it was the
CLEAR gate blocking decay, and decay no longer waits on it), and the retrain
is unchanged and unnecessary for any of this.

`--speed` stays **1.0**, `--max-wheel` at or below **8.18**.
