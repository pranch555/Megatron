# chnages.md - tank RL, what is broken and the fix order

Written 2026-08-19 after a full read of `C:/tank_rl` and two measurement
probes. Everything marked MEASURED was reproduced on this machine with no
policy, no noise and no obstacles. Everything marked FROM HANDOFF is taken
from `C:/tank_rl/HANDOFF.md` and was not re-run.

The same content is appended to `C:/tank_rl/HANDOFF.md` and to
`C:/Users/user/simTankJetson_2026-08-13/simTankJetson/HANDOFF.md`.

**How to read this file.** Part one below is the whole thing in plain
English, no jargon. Part two is the same material with the code paths, line
numbers and measurements. Part one covers everything except the curriculum
item, which is section 4 of part two.

---

# PART ONE - the plain English version

## 1. The waypoint problem

Your planner works out the route by asking "how many steps to the goal from
every square on the map", like flood-filling a grid. The catch is that it can
only count steps in 8 directions: up, down, left, right, and the four
diagonals.

So when it hands the tank a route, that route is built only out of those 8
directions. If the goal is at 20 degrees off to the side, the grid has no
"20 degrees" available. The nearest thing it has is 45 degrees, so it builds
an L shape: drive at 45 degrees for a while, then turn and drive straight
along the axis. Both legs add up to the same step count, so the planner
thinks it is optimal.

The tank is then told "head to a point 0.5 m ahead", and that point sits on
the 45 degree leg. Measured: **in a completely empty room with nothing in the
way, the tank is told to drive at 45 degrees for any goal sitting anywhere
between 10 and 80 degrees.** Worst case it is pointed 35 degrees away from
where the goal actually is.

I then wrote a flawless driver, no learning involved, and had it follow those
instructions. It bulged 0.67 m sideways off the straight line and arrived
facing the wrong way. That is the "goes around the goal instead of straight
at it" report, and there was no policy involved at all.

**So the tank is not driving badly. It is following bad directions
perfectly.**

The fix is what real robot planners do: after building the wiggly grid route,
look at it and ask "can I just drive straight to a point further along it
without hitting anything?" If yes, cut the corner and aim there instead. In
an empty room that collapses the whole L shape down to a straight line at the
goal.

## 2. The turning problem

Your tank has two tracks. Run one forward and one backward and it spins on
the spot, fast, about 240 degrees per second. That is what it can physically
do.

But the policy is only allowed to ask for 34 degrees per second. You gave it
14% of the tank.

Because it can barely turn, at full speed the tightest circle it can drive is
0.52 m across the radius. But the goal counts as "reached" only within
0.25 m. **The circle it can drive is twice as big as the target it has to
land in.** It genuinely cannot curve in. It has to swing past and come
around, which is the circling you keep seeing.

This was already found on 2026-08-14 and the fix was written down. It was
never applied to the file, so every run since trained against it.

One warning when applying it: the top speed in the settings file is
calculated *from* the turn limit. If you just raise the turn limit, the top
speed silently drops from 0.31 to 0.19 m/s and the whole thing gets worse.
Set the two numbers separately. The physics code already handles the case
where you ask for too much of both at once, so this is safe.

## 3. Thinking too fast and too short-sighted

Two separate things here.

**Deciding too often.** The LiDAR gives you new data about 12 times a second.
The policy makes a decision 50 times a second. So 3 out of every 4 decisions
are made on information it has already seen. It is redundant work, and it
makes training slower and harder.

**Too short-sighted.** In reinforcement learning there is a dial that says
how far into the future the agent cares about. Yours is set so it effectively
cares about the next 2 seconds. But your episodes are 60 seconds and routes
take 30 seconds or more.

The practical result: the +10 bonus for arriving nicely at a goal 10 seconds
away shrinks to 0.0066 by the time it reaches the tank's decision-making. It
is basically invisible. So the tank has no reason to slow down and settle
when it is still a few seconds out, and sure enough the "does it decelerate
on approach" number has been stuck around 35-40% across two runs.

The clean fix is to make the policy decide 12 times a second instead of 50,
matching the LiDAR. The same dial setting then covers 8 seconds instead of 2,
and training gets about 4x cheaper as a bonus.

## 5. The map forgets in under 4 seconds

Your occupancy map fades old information so stale stuff does not linger. But
the fade rate is aggressive: **anything the tank stops looking at is gone
from the map in 3.6 seconds.**

So the map the planner uses is basically "whatever I can see right now",
roughly 3 m around the tank. Anything further is treated as empty space. The
planner cheerfully draws a route straight through a wall it cannot currently
see, the tank drives at it, gets close enough to see it, and the route
suddenly jumps sideways.

That is the other half of why the waypoints look erratic.

Fix: use two maps. The fast-fading one for what the tank "sees", since it has
to match the real robot's code. A separate slow or non-fading one for the
planner, so it remembers the room it already drove through.

## 6. A penalty that does not work

You added a penalty for the tank flip-flopping its steering left-right-left.
After adding it, the flip-flopping got 37% WORSE. That is two failed attempts
at this same symptom.

The wobble is almost certainly a side effect of points 1 and 2: it is being
aimed 35 degrees off, and it cannot turn sharply, so it constantly overshoots
and corrects. Fix the cause and the wobble should mostly go away by itself.
Meanwhile the penalty is just adding confusion to every experiment, so take
it out.

If some wobble survives, penalise how FAST the steering changes rather than
counting how many times it crosses zero. That is what actually matters for a
smooth path.

## 7. The tank does not know where the goal is

Out of the 112 numbers the policy receives, not one of them says where the
goal is. It only ever sees the two waypoints the planner hands it.

So when the waypoints are wrong, it has no way to notice. It cannot think
"hang on, the goal is straight ahead". It has no concept of the goal at all.

Adding 3 numbers, how far the goal is and which direction, gives it a sanity
reference. It needs a retrain, so bundle it with the other changes.

## 8. Three small landmines

- **Waypoints refresh 5x faster in training than on the real robot.** A line
  in the reset code accidentally recalculates them for every tank whenever
  any one tank resets, which at 4096 tanks is almost every step. So the
  policy learned on a smoother stream than the real robot will give it.
- **The obstacle-padding code wraps around the map edges** like a Pac-Man
  screen. Harmless right now purely by luck, because the rooms always have a
  solid border. It will bite eventually.
- **A comment says the reward measures distance to the final goal. The code
  measures distance to the current goal.** The code is correct, the comment
  is not. Somebody will read the comment and act on it.

## The bigger lesson

The waypoint bug took about 30 seconds of plain Python on an empty room to
find, no GPU needed. It got past a 113-check test suite, a three-agent audit,
and two 3.5-hour training runs.

Why it got through: the tests set the waypoint BY HAND and then check the
tank correctly understands it. Nobody ever checked whether the waypoint the
planner produces is any good. Everything downstream of the number was tested
and the number itself never was.

Two habits that would have caught it immediately:

1. **Test against a known-correct answer.** Not "the tank correctly reads a
   waypoint I typed in" but "in an empty room, the waypoint the planner
   produces points at the goal".
2. **Write a dumb scripted driver.** About 40 lines, no learning, just "steer
   toward the waypoint". Run it before every training run. **If the simple
   driver cannot do the task, the neural network definitely cannot, and you
   have a task bug, not a learning problem.** That single check tells you
   whether to spend 3.5 hours of GPU or 10 minutes of debugging. The probe in
   this report was exactly that driver, and it failed in an empty room.

## What to do, in order

**First, and none of this needs any training:**

1. Add the corner-cutting shortcut to the waypoints
2. Add the empty-room test that catches this class of bug forever
3. Raise the turn limit, keeping top speed separate
4. Write the dumb scripted driver

Then run the dumb driver. If it now drives straight and stops on the goal,
the task is finally solvable and a retrain is worth the GPU time. If it does
not, do not train, keep debugging.

**Then, in the retrain:** slow the decision rate to match the LiDAR, add the
3 goal numbers, adjust the curriculum, remove the failed penalty.

**Later:** the two-map split and the three landmines.

---

# PART TWO - the technical detail

## The headline

**Nothing in `C:/tank_rl/sim/` has been modified since 2026-08-13/14.**
HANDOFF diagnosed the orbiting on 2026-08-14, wrote "the fix is
W_MAX 0.6 -> ~2.0", marked it NOT YET APPLIED, and five or six training runs
have gone by since against the same action space.

Two separate defects produce the two symptoms you see:

| symptom | cause |
|---|---|
| will not drive in a straight line, arcs out then comes back | the waypoint bearing is quantised to the 8-connected diagonal |
| circles the goal instead of arriving | min turn radius 0.52 m against a 0.25 m arrival radius |

Neither is a policy deficiency. The policy is doing what it was told.

---

## 1. The waypoint is quantised to 45 degrees (MEASURED)

`sim/tank_task.py::_descend_waypoints` walks downhill on an OCTILE field
(orthogonal cost 1, diagonal cost sqrt(2), set in `C:/tank_rl/wavefront.py`).
Between two points the octile-optimal route is "all diagonal, then all
straight", so the descent always emits a dog-leg and the 0.5 m lookahead
lands on the diagonal leg.

Robot at the centre of a COMPLETELY EMPTY room, goal 3 m away, sweeping the
goal bearing:

```
goal bearing   10   15   20   25   30   40   50   60   70   80  deg
wp1 bearing    45   45   45   45   45   45   45   45   45   45  deg
error          35   30   25   20   15    5   -5  -15  -25  -35  deg
```

**Worst waypoint-1 bearing error with no obstacles anywhere: 35 degrees.**
For any goal bearing between 10 and 80 degrees the policy is commanded to
drive at exactly 45 degrees.

A PERFECT pure-pursuit follower on this waypoint stream, empty room, 4 m goal
at 20 degrees, starting already aimed dead at the goal:

```
driven 4.00 m for a 3.77 m line, path ratio 1.062
max lateral excursion off the straight line: 0.67 m
arrives from a completely different heading
```

That is the "goes around the goal before going to it" report, reproduced
with no policy involved.

The geodesic REWARD field was checked for the same anisotropy and is CLEAN:
steepest descent is 0 degrees off the straight line at goal bearings 0, 22.5
and 45, within 0.0%. The reward is fine. The waypoint generator is the bug.

### Fix

Line-of-sight shortcut (string pulling) on the descended polyline:

1. descend as now, keeping the whole polyline rather than only the two
   lookahead samples
2. walk it from the far end back toward the robot and take the furthest
   point whose STRAIGHT line from the robot is clear on the INFLATED 10 cm
   plan grid
3. place waypoint 1 at `min(LOOKAHEAD_1_M, distance to that point)` along
   that straight line, and waypoint 2 the same way with `LOOKAHEAD_2_M`

In free space the waypoint bearing then equals the goal bearing exactly. It
also closes the 2.9% corner-cutting finding already in HANDOFF, because the
clearance test is the same test.

The line check is a batched Bresenham or a fixed-count sampled march along
the segment against the inflated plan grid. Both are cheap and both batch,
which matters given the stack pays 0.3-0.8 ms per kernel launch.

### The test that was missing

Empty room, sweep the goal bearing over 360 degrees, assert
`|wp1 bearing - goal bearing| < 3 deg`.

The existing 113-check suite sets `t.wp` BY HAND and verifies the observation
encoding. Not one check asks what `_descend_waypoints` actually produces.
Everything downstream of the number was tested and the number never was.

---

## 2. W_MAX 0.6 is still in place (FROM HANDOFF, confirmed still present)

`C:/tank_rl/sim/tank_spec_sim.py` line 91.

```
yaw the drivetrain can produce, counter-rotating, MEASURED   4.23 rad/s
W_MAX the policy is allowed                                  0.60 rad/s
                                          the policy gets 14% of the tank
```

Min turn radius = v / W_MAX = 0.3096 / 0.6 = **0.52 m**, against an
`ARRIVAL_RADIUS_M` of **0.25 m**. The tank physically cannot enter its own
arrival circle above about 0.15 m/s. It has no option but to orbit.

### The trap when applying it

`V_MAX` on line 95 is DERIVED from W_MAX:

```python
V_MAX = WHEEL_MAX_RADPS * WHEEL_RADIUS_M - 0.5 * W_MAX * TRACK_WIDTH_EFF_M
```

Setting `W_MAX = 2.0` through that formula drops V_MAX from 0.3096 to
**0.1920 m/s**, a 38% speed cut, and the run would look like a regression.

Decouple them. Pin `V_MAX = 0.3096` and `W_MAX = 2.0` independently and let
the saturation model handle the corner case. Checked in
`sim/tank_dynamics.py` lines 156-162: `_wheels()` already scales BOTH wheels
by a single factor rather than clipping each, which is what safety.py does on
the robot, and which preserves the commanded turn radius.

Numbers checked by hand:

- pivot in place, v = 0, w = 2.0: needs 3.82 rad/s per wheel against the
  8.182 rad/s ceiling, so a 2 rad/s pivot costs nothing
- v = 0.3096, w = 2.0: peak demand 10.85 rad/s, scale factor 0.754, both v
  and w scale together so the radius stays 0.155 m
- 0.155 m min turn radius is comfortably inside the 0.25 m arrival circle

---

## 3. 50 Hz policy on a 12.5 Hz sensor with a 2 second horizon

`RAY_HOLD_STEPS = 4`, so three of every four decisions see a byte-identical
observation. The policy re-decides 50 times a second on information that
arrives 12.5 times a second.

`gamma = 0.99` at 50 Hz is a 100-step horizon = **2.0 s**, against a 60 s
episode and routes that take 30 s or more. The +10 arrival bonus at a goal
10 s away is discounted to `0.99^500 = 0.0066` of its value.

That is the mechanism behind "approach decelerates" being stuck at 35.3% in
run 1 and 39.9% in run 2. The settle bonus is invisible from more than about
2 s out, so nothing pays for slowing down early.

### Fix

Decimate the policy to 12.5 Hz (action held for 4 body steps, body still
integrated at 50 Hz). Then:

- gamma 0.99 becomes an 8 s horizon, which is right for this task
- the control rate matches the deployed cloud rate
- rollout cost drops roughly 4x
- credit assignment gets 4x shorter

If you would rather keep 50 Hz, raise gamma to 0.997 instead, but the
decimation is the better change because it also removes the redundant
decisions.

---

## 4. mean_level 5.15 is not evidence of level-5 competence

`C:/tank_rl/tank_env_v2.py`, in `step()`:

```python
lv = (lv + info["reached"][done_idx] - collision[done_idx].long()).clamp(0, N_LEVELS - 1)
```

`reached` can be 5. `collision` is at most 1 because a collision terminates
the episode. **Promotion is up to 5x stronger than demotion**, and a timeout
holds rather than demotes, so the level ratchets upward faster than skill.

Meanwhile level 5 turns on dynamic obstacles at
`DYN_SPEED_MS = (0.5, 1.5)` m/s (`sim/world_gen.py`) against a 0.3096 m/s
tank, up to `MAX_DYNAMIC = 4` of them, in a room as small as
`ROOM_MIN_M = 3.0`. **The slowest one is 1.6x the tank's top speed and the
fastest is 4.8x.** Those collisions are largely unavoidable, and each one
dumps -20 of unattributable reward into the advantage estimates.

### Fix

- promote by +1 maximum per episode, not by the goal count
- ramp `DYN_SPEED_MS` with level: something like 0.10-0.40 m/s at level 5,
  reaching human walking pace only at level 7
- consider demoting on timeout as well, so a stalled policy cannot sit at a
  level it cannot solve

---

## 5. The map has 3.6 seconds of memory

`sim/sim_grid.py`: `DECAY = 0.98` applied on every `update()`, and `update()`
runs at 12.5 Hz. A cell at `HIT_MAX = 5.0` falls below `OCCUPIED_AT = 2.0`
in `ln(2/5)/ln(0.98) = 45` updates = **3.63 s** of not being seen.

Consequences:

- the plan field is effectively built on "whatever is within 3 m right now"
- the D2 boot map, prefilled from `world.map`, evaporates in under 4 s
- the wavefront routes straight through walls it cannot currently see, then
  the route snaps when the robot gets close enough to see them

That is the second half of the jumpy waypoint stream.

### Fix

Split the two uses. Keep the decaying grid for the RAY observation, because
it has to match `ray_extractor.py` on the robot. Plan on a separate
accumulated grid with no decay, or a much slower one (a half-life measured in
tens of seconds rather than 3.6 s).

---

## 6. Reward hygiene

- **Revert `W_DITHER_FLIP`.** It was added to fix the zigzag and dither rose
  37% (1.71 -> 2.08 flips/m). That is two failed attempts at the symptom. The
  zigzag is a geometric consequence of items 1 and 2 and should largely
  vanish once they are fixed. An ineffective penalty only muddies the next
  experiment.
- If any wobble survives, penalise `|dw/dt|` (angular acceleration), not sign
  changes. That is what actually correlates with a jerky path and it is what
  locomotion work uses.
- The waypoint bonus `W_WAYPOINT = 2.0` pays once per leg for getting within
  0.25 m of a point that is always 0.5 m ahead. It is close to a constant and
  is doing no work. Harmless, but it is not buying anything.

---

## 7. Observation gap

The policy sees ONLY the two waypoints. There is no goal-relative
information anywhere in the 112 dims. When the waypoint stream is wrong the
policy is blind, with no way to notice that the goal is straight ahead.

Add 3 dims: distance to the current goal, and sin/cos of its bearing in the
robot frame. This costs a retrain (the 112-dim layout is frozen), so bundle
it with the other changes rather than doing it alone.

---

## 8. Hygiene, found in the same pass

- `sim/tank_task.py::reset_idx` calls `_replan`, whose last line recomputes
  waypoints for the WHOLE batch. At 4096 envs with 3000-step episodes
  something resets almost every step, so waypoints effectively refresh at
  50 Hz in training against 10 Hz on the robot. `WAYPOINT_EVERY = 5` is not
  actually in force. Make `reset_idx` update only its own envs' waypoints.
- `sim/tank_task.py::_inflate` uses `torch.roll`, which WRAPS at the grid
  edge. Benign today only because the outer ring is always solid. The numpy
  `inflate()` in `wavefront.py` clips correctly. Latent landmine.
- The `sim/tank_task.py` module docstring says progress is measured to the
  FINAL GOAL. Lines 287 and 433 use `self.goal_i`, the CURRENT goal. The code
  is fine, the docstring will mislead the next reader.

---

## The process failure, which matters more than any single bug

The waypoint defect was measurable in 30 seconds of numpy on an empty room
with no GPU. It survived a 113-check suite, a three-agent pre-training audit
and two 3.5-hour training runs.

Two things would have caught it on day one:

1. **A golden-scene assertion on every observation component.** Not "the
   encoding of a hand-set waypoint is correct", but "in an empty room, the
   waypoint the descent produces points at the goal".
2. **A scripted expert.** A pure-pursuit controller on your own waypoints is
   about 40 lines. If the expert cannot do the task, the policy cannot
   either, and you know immediately that it is a task bug and not an RL
   problem. The probe in this report IS that expert, and it failed in an
   empty room.

Make the expert a permanent gate: 200 episodes per curriculum level, report
success rate, path length ratio, yaw sign changes per metre, minimum
clearance. Run it before every training run. It costs seconds and it is the
only instrument that separates "the task is impossible" from "the policy is
bad", which is the distinction that has cost this project the most time.

---

## Fix order

### P0 - validate without retraining

1. Line-of-sight shortcut in `sim/tank_task.py::_descend_waypoints`
2. Empty-room waypoint bearing test, tolerance 3 degrees
3. `W_MAX 0.6 -> 2.0` in `sim/tank_spec_sim.py`, with `V_MAX` pinned at
   0.3096 and decoupled from the W_MAX formula
4. Build the scripted pure-pursuit expert and make it the pre-run gate

After 1 to 4, re-run the expert. If it drives straight and arrives, the task
is finally learnable and a retrain is worth the GPU time. If it does not, do
not train.

### P1 - needs the retrain anyway

5. Policy decimation to 12.5 Hz (or gamma 0.997)
6. 3 goal-relative observation dims, obs 112 -> 115
7. Curriculum: promote by +1 max, ramp dynamic obstacle speed with level
8. Revert `W_DITHER_FLIP`

### P2

9. Split the planning grid from the decaying observation grid
10. `reset_idx` full-batch waypoint recompute
11. `_inflate` torch.roll wraparound
12. `tank_task.py` docstring correction

---

## Probe scripts

Kept at:

```
C:/Users/user/AppData/Local/Temp/claude/C--Users-user/c8fb0bd3-f740-4910-9eab-b2021fdff11e/scratchpad/octile_probe.py
C:/Users/user/AppData/Local/Temp/claude/C--Users-user/c8fb0bd3-f740-4910-9eab-b2021fdff11e/scratchpad/probe3.py
```

Both run under plain python with numpy only:

```
C:/Users/user/AppData/Local/Programs/Python/Python312/python C:/Users/user/AppData/Local/Temp/claude/C--Users-user/c8fb0bd3-f740-4910-9eab-b2021fdff11e/scratchpad/octile_probe.py
C:/Users/user/AppData/Local/Programs/Python/Python312/python C:/Users/user/AppData/Local/Temp/claude/C--Users-user/c8fb0bd3-f740-4910-9eab-b2021fdff11e/scratchpad/probe3.py
```

That scratchpad is session-scoped. Copy both into `C:/tank_rl/tests/` if you
want them to survive, since the empty-room bearing sweep should become a
permanent test.
