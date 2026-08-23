# TRAINING_EXPLAINED.md - what the tank is learning, and how

Written 2026-08-20, after the changes in CLAUDE.md section 14.

> **STALE IN THREE PLACES SINCE 2026-08-23. Read CLAUDE.md section 17 with
> this file.** Everything here about the shape of the problem, the PPO loop
> and the curriculum still holds. Three things it describes have changed:
>
> - **obs 0-12 are LATE.** The believed pose is now delivered 40 to 400 ms
>   behind the true one, because FAST-LIO's is (17.2). This file describes
>   it as the true pose plus a drift walk, which is what it was.
> - **obs 13/14 are LATE AND LOW.** The tank's sense of its own velocity is
>   now delivered 100 to 240 ms late at a gain of 0.79 to 1.01, because the
>   robot's encoders are (17.3). This file describes them as exact.
> - **There is a fifteenth reward term, `yaw_rate`**, the `|dw/dt|`
>   smoothness penalty at -0.15, measured at 1.80% of the expert's reward
>   mass (17.4).
>
> The reward-mass tables below therefore predate the new term and the two
> delays. The method for re-measuring them is unchanged and is the point of
> this file.

`TRAINING_CHANGES.md` is the list of WHAT was changed and why. This file is
the other half: how the whole thing actually works, so that when a training
run misbehaves you can reason about it instead of guessing. Every number in
here was measured on this machine, not estimated.

---

## 1. The shape of the problem

The tank is one neural network. Twelve and a half times a second it looks at
258 numbers and puts out 2 numbers:

```
   258 numbers            [128, 128, 64] ELU          2 numbers
   about the world   ->   about 42,000 weights   ->   throttle, steering
```

That is the whole policy. There is no planner inside it, no memory between
decisions beyond what is in those 258 numbers, and no map. Everything it
knows about the room arrives through the 258.

The 2 outputs become:

```
throttle a0  ->  v_cmd  =  a0 x 0.3096 m/s   (or a0 x 0.10 if negative)
steer    a1  ->  w_cmd  =  a1 x 2.0 rad/s
```

Those go through an EMA smoothing filter, then simple arithmetic turns them
into a left and a right wheel speed, which the motor board's own speed loop
tracks to 1%. There is no second network. That is why the old "Task A
driver" was deleted.

**Reverse is deliberately asymmetric.** Full forward is 0.31 m/s, full
reverse only 0.10 m/s. Reverse exists to back out of somewhere it has wedged
itself, not to travel.

---

## 2. What the policy sees, all 258 numbers

The layout is DERIVED from `sensor_fan.py`, never typed. Change the ray
counts and every offset moves automatically. `OBS_DIM` works out at 258
today: 19 head dims, then 4 blocks of 50 for the forward fan, then 3 blocks
of 13 for the rear.

### 2.1 The head, 19 numbers

| idx | what | frame |
|---|---|---|
| 0, 1, 2 | distance, sin, cos to **waypoint 1** (0.5 m lookahead) | robot |
| 3, 4, 5 | distance, sin, cos to **waypoint 2** (1.2 m lookahead) | robot |
| 6, 7 | sin, cos of the **arrival-facing error** still to turn | robot |
| 8 | facing required flag (1.0 on every leg now) | - |
| 9 | is this the final waypoint of the leg | - |
| 10, 11, 12 | distance, sin, cos to the **current goal** | robot |
| 13, 14 | body speed / V_MAX, yaw rate / W_MAX | - |
| 15, 16 | the EMA-filtered commands, cmd_v / V_MAX, cmd_w / W_MAX | - |
| 17, 18 | the previous action, both channels | - |

**Everything angular is in the ROBOT frame.** That word does a lot of work.
It means the number says "30 degrees to your left", not "north-north-east".
The tank has no compass, no absolute heading input anywhere, so a
world-frame angle would be unreadable to it. That is exactly the bug that
was found in obs 6/7 on 2026-08-20: they used to carry an absolute world yaw
and were provably unusable, worth 35% pure noise on the arrival reward.

Distances are divided by 3.0 m and clipped at 1.0, so "1.0" means "3 m or
more away".

### 2.2 The forward fan, 4 x 50 numbers

The front 150 degrees, 50 rays at 3.00 degree spacing, index 0 rightmost and
advancing counter-clockwise. Four things per ray:

| block | what it means |
|---|---|
| range | distance to the nearest obstacle in the sensing band, / 3.0 m |
| valid | has this direction actually been observed, or is it a guess |
| prev | the same 50 ranges from the PREVIOUS scan (this is the only motion cue) |
| low | distance to the nearest thing BELOW the band, / 1.5 m |

Why 150 degrees and 50 rays: the spacing is what matters, not the count. At
3.00 degrees a 5 cm chair leg is resolvable from 0.96 m, which is five times
the 0.190 m it takes the tank to perceive, decide and stop. The old
32-ray full circle resolved one from 0.25 m, which is INSIDE its own
stopping distance, and 15 of its 32 rays pointed into an arc the sensor
physically cannot see.

Why the **low** channel is normalised by 1.5 m and not 3.0: the LiDAR is
tilted 32 degrees down, so its rings land on the floor at a spacing growing
with the SQUARE of range. Past about 1.5 m a small object falls between
rings entirely. Claiming range beyond that would report "floor is clear"
about ground the sensor never sampled, which is precisely how the tank drove
into a bag on 2026-08-17.

### 2.3 The rear, 3 x 13 numbers

13 coarse sectors tiling the 210 degrees behind the fan, carrying range,
validity and the low channel. Not four blocks: there is no frame stack back
there.

The count must be ODD, and `sensor_fan.py` asserts it. With an odd count one
sector centre lands exactly on 180 degrees, dead astern, which is the one
bearing that matters because reverse exists for extraction. An even count
puts dead astern exactly between two rays, i.e. on the worst bearing
available.

### 2.4 What the policy does NOT see

- the map, in any form
- its own absolute position or heading
- anything about the room's layout beyond 3 m
- where obstacles are that it has not looked at
- the true clearance the reward charges it for

That last one is deliberate and is covered in section 4.

---

## 3. How one training step actually works

### 3.1 The loop, from the inside

Per POLICY step (80 ms):

1. Build the 258-dim observation from the believed pose and the accumulated
   map.
2. The network outputs a 2-dim MEAN. PPO adds Gaussian noise with a learned
   standard deviation and SAMPLES an action. That sampling is the entire
   source of exploration.
3. The action is clamped to [-1, 1] and held for **4 body steps at 50 Hz**.
   During those 4 steps the EMA keeps filtering, the body integrates, the
   world's moving obstacles move, and the reward accumulates.
4. One sensor refresh happens (12.5 Hz is the real LiDAR cadence).
5. The summed reward, the new observation and a done flag come back.

**Why decide at 12.5 Hz and not 50 Hz.** At 50 Hz, three of every four
decisions saw a byte-identical observation, because the scan had not
refreshed. That is wasted rollout and a 4x longer chain between a decision
and its consequence. Now one decision per scan, which is also what the
deployed node does.

### 3.2 What PPO is actually doing

Every iteration:

- collect **24 policy steps in each of 4096 environments** = 98,304 samples
- for each sample compute an **advantage**: was this action better or worse
  than what the critic expected from that state
- nudge the network to make better-than-expected actions more likely and
  worse-than-expected actions less likely, clipped so no single update moves
  the policy too far
- 5 passes over the data, split into 4 minibatches
- the learning rate self-adjusts to keep the policy from changing more than
  `desired_kl 0.01` per update

That is it. The network is never told the right answer. It is only ever told
"that turned out better than expected" or "worse".

### 3.3 The two time horizons, and why they are what they are

```
gamma = 0.99   at 80 ms per step  ->  value horizon 100 steps = 8 s
lam   = 0.88   gamma x lam 0.8712 ->  GAE window 7.8 steps = 0.62 s
```

- **gamma** decides how far into the future the critic bothers to look. 8 s
  is long enough that a goal several seconds away is still visibly worth
  something.
- **lam** decides how far BACKWARD a single reward is allowed to spread
  credit. 0.62 s at V_MAX is 0.19 m, which is exactly the perceive-decide-
  stop chain. That is not a coincidence and it is not tunable folklore: if
  the window were shorter, an action taken early enough to actually avoid a
  collision would retain none of the credit for avoiding it, and the only
  avoidance the tank could ever learn is avoidance that begins too late to
  work. If it were much longer, credit smears across decisions that had
  nothing to do with the outcome.

---

## 4. The reward, term by term, with MEASURED contributions

Fifteen terms. Below is what each one is for, followed by what it actually
contributed over a real 20 s rollout at curriculum level 3, driven by the
scripted expert (the best available stand-in for a competent policy).

**Read the percentages, not the weights.** A weight tells you what someone
intended; the percentage tells you what the policy actually experiences.
Three terms in this project were found to be doing nothing at all, and every
one of them looked reasonable in the source code.

```
term            mean/step   % of |mass|   fires on   per 60 s episode
progress          +0.1638      49.3%        95.1%        +122.9
arrival           +0.0853      25.5%         0.6%         +64.0
time              -0.0400      12.0%       100.0%         -30.0
clearance         -0.0202       6.1%        22.9%         -15.2
waypoint          +0.0122       3.6%         0.6%          +9.1
approach          -0.0110       3.3%        10.2%          -8.3
action_rate       -0.0005       0.1%        91.5%          -0.3
centering         -0.0001       0.0%         0.7%          -0.1
collision, contact, action_oob, reverse, reverse_blind, boot_forward
                   0.0          0.0%         0.0%           0.0   (the expert
                                                    never bumps or reverses)
```

For contrast, the same measurement with RANDOM actions, which is what
iteration 0 looks like:

```
collision         -0.0933      27.3%         1.0%         -70.0
contact           -0.0818      23.9%        14.2%         -61.3
time              -0.0400      11.7%       100.0%         -30.0
clearance         -0.0317       9.3%        36.1%         -23.7
progress          +0.0006       7.9%        82.7%          +0.5
action_rate       -0.0265       7.8%       100.0%         -19.9
reverse_blind     -0.0243       7.1%        15.3%         -18.2
approach          -0.0072       2.1%        28.1%          -5.4
```

### 4.1 The two that carry the task

**`progress`, +10 per metre.** Not per metre closer in a straight line: per
metre along the **wavefront geodesic field**, which is a full solve of "how
far is it from here to the goal, going round everything". Computed on the
GROUND TRUTH world, as privileged information the reward is allowed to have
and the policy is not.

This is the single most important design choice in the reward. The old
Euclidean version paid for straight-line approach, which means driving
around a wall MOVED YOU AWAY FROM THE GOAL and was actively punished. The
550-step stall against a local trap in 2026-08-08 was that reward bug, not a
policy deficiency.

Sampling is **bilinear**, not nearest-cell. The tank covers 6.2 mm per body
step and the field grid is 50 mm, so nearest-cell sampling returned the same
value about eight times running and `progress` read exactly zero on 90.2% of
steps. Bilinear takes that to 24%.

**`arrival`, +10, plus the facing bonus.** Paid once when the tank is inside
0.25 m of the goal AND nearly stopped (under 0.05 m/s and 0.2 rad/s) for 10
consecutive body steps. The settle requirement is what stops it orbiting the
goal forever.

The facing bonus is `5.0 x cos(error)`, where the error is how far it still
needs to turn to put the goal at `ARRIVAL_FACE_OFFSET_RAD` in its own frame.
At the default 0.0 that means the FRONT faces the goal. So a correct arrival
pays +15 and a backwards one +5. Required on every leg.

### 4.2 The one that creates urgency

**`time`, -0.01 per body step**, i.e. -0.04 per decision, -30 over a full
60 s episode. Small, constant, and it is the reason standing still is not
free. Section 5 covers why that matters more than it sounds.

### 4.3 The four that keep it off the furniture

**`collision`, -8, charged ONCE on entering contact.** Contact does NOT end
the episode. The body simply refuses to move into geometry: translation is
blocked, yaw is kept, so it can still pivot and reverse out. This matters
because when contact WAS terminal, the policy had never once acted from a
state where it was already touching something, and on real hardware there is
no reset. Everything it did after a real bump was extrapolation from zero
training data.

Why -8 and not the old -20: -20 was priced for a terminal event, where the
whole remaining future is destroyed. Once the tank lives through the bump,
the future is not lost. Left at -20, a random policy re-entering contact 6.4
times an episode was charged -128 against about +150 for a whole good
episode, so **85% of the entire learning signal was one term** and nothing
else could be heard.

**`contact`, -0.15 per body step while still wedged.** A drip that makes
staying stuck steadily worse than getting out. Ten seconds wedged costs -75.
Only after 500 body steps (10 s) of unbroken contact does the episode get
written off as `stuck`. Ten seconds because getting unstuck is a manoeuvre,
back off, turn, try another line, and a shorter budget cut the attempt off
before one could finish.

**`clearance`, -0.25 per metre of deficit inside 0.30 m.** Scaled by
`0.35 + 0.65 x speed`. All-around, and privileged: it uses TRUE analytic
clearance to the rectangle, not the rays.

The speed scaling exists because of a genuinely nasty bug. Charged flat per
step, this is a RATE, and the number of steps you spend beside an obstacle
is inversely proportional to how fast you pass it. Measured on the deployed
checkpoint: 95 steps and -15.27 at full speed versus 190 steps and -30.55 at
half. **Slowing down doubled the bill.** Full throttle was the reward-optimal
way to pass anything, and the policy had learned exactly that: all 16
recorded collisions happened at 85% of top speed with no deceleration in the
preceding half second.

The `0.35` floor is there because the first attempt at the fix scaled BOTH
clearance terms by speed, which made standing still completely free of them.
The 64-env gate caught the policy parked at -0.0006 m/s.

**`approach`, -0.5 x deficit x speed SQUARED.** This is the term that
actually pays for braking. Because it goes as speed squared, the TOTAL over
a stretch of ground is proportional to speed, so crossing slowly genuinely
costs less. `clearance` is speed-neutral over distance; `approach` is the
gradient toward slowing down. Nothing in the old reward set rewarded braking
at all.

It only charges when the nearest obstacle is where the fan can actually see
it (or, when reversing, the rear sectors). A 360 degree braking penalty
against a 150 degree fan would be charging for a distance the policy cannot
measure.

### 4.4 The small ones

- **`waypoint`, +2**, paid once per goal leg for touching waypoint 1. Nearly
  a constant, and doing very little work. Left alone.
- **`action_rate`, -0.02 x |change in action| squared.** Smoothness.
- **`action_oob`, -0.5 x (how far outside [-1,1] the RAW network output
  went) squared.** This one is subtle and important. rsl_rl emits an
  unsquashed Gaussian and the environment clamps it, so beyond the clip the
  reward is completely FLAT and nothing pulls the mean back. Measured on the
  old checkpoint: median raw throttle +1.65, clipped on 76.7% of steps, and
  the probability that a sampled throttle landed below full speed was 0.03.
  **In 97% of training samples the body executed V_MAX no matter what the
  network said, so the speed gradient was identically zero.** This term is
  what keeps the action inside the box where gradients exist. Watch it decay
  to about zero in the first 40 iterations; if it does not, nothing
  downstream is real.
- **`reverse`, -0.05**, and **`reverse_blind`, -0.5 x (fraction of the
  TRUE-BLIND rear that is unobserved)**. Both scale with how fast it is
  actually reversing, as a fraction of the 0.10 m/s reverse limit. They used
  to be step functions on the SIGN of v, which meant 1 mm/s of settling
  jitter paid the full penalty, and a policy creeping backwards at 1.4 cm/s
  paid both on 100% of steps while its reward fell -5 to -280. There is no
  gradient from -1.4 cm/s to +1.4 cm/s in a step function.
- **`centering`, -0.05 x |left minus right|** when both are under 0.5 m.
  Measured at 0.03% of the mass. It does nothing. Harmless.
- **`boot_forward`, +0.03 x forward speed fraction, decaying linearly to
  ZERO by iteration 300.** See section 5.

### 4.5 What was REMOVED, and why that is the important part

- **The dither penalty is gone.** Two attempts. The quadratic form measured
  1540x too small to ever decide anything and logged `-0.0000` on every line.
  The flat per-flip cost that replaced it made dithering 37% WORSE. The
  actual cause of the weaving was geometric: a waypoint dog-leg aiming the
  tank up to 35 degrees off, and W_MAX 0.6 leaving it unable to correct.
  Both are fixed at the source now.
- **`unknown_caution` is gone (2026-08-20).** It charged for driving fast
  into unmapped space. Measured: **0.16% of the reward mass, firing on 2.6%
  of steps**, because the quantity it multiplied by was near zero almost
  always. The forward cone reads 99.0 to 99.98% observed at every curriculum
  level, even now that the boot pivot scan has been removed, because the fan
  points where the tank is driving and fills itself in. Someone had already
  raised it from -0.1 to -0.5 to "make it bite"; that was 5x on almost
  nothing.

> **The rule both of those leave behind: before trusting any reward term,
> measure what it actually contributes over a real rollout. A term reading
> -0.0000 in the log is not a term that is behaving. It is a term that is
> not measuring.**

---

## 5. Why "stop moving" is the danger, and what stops it

This is the failure this project has hit **three separate times**, and it is
worth understanding because it will look like a healthy run for the first 100
iterations.

Measured today, at curriculum level 0, per policy step:

```
a competent driver   +0.19
standing perfectly still   -0.05
random flailing   -0.31
```

At iteration 0 the policy IS random flailing. The single fastest way for it
to improve is not to learn to drive, it is to **stop moving**, which
immediately removes collision, contact, action_rate and most of clearance.
That takes it from -0.31 to -0.05, a 6x improvement, in a few dozen
iterations. Then the exploration noise has annealed toward its floor and it
never finds the +0.19 region at all.

It has happened as:

1. mean speed **-0.0006 m/s**, parked, when both clearance terms scaled with
   speed and stopping was free of them
2. **spinning in place**, throttle +0.07, steer +0.48 constant, body speed
   0.022 m/s, 1 arrival in 600 steps x 256 envs
3. **creeping backwards at 1.4 cm/s** while spinning, paying the reverse
   penalties on 100% of steps

The defences now in place:

- **`CLEARANCE_STATIC_FRAC 0.35`** so a parked tank next to a wall still pays
- **`W_BOOT_FORWARD 0.03` decaying to zero by iteration 300**, a small bonus
  for forward speed that exists purely to get the policy into the region
  where `progress` can take over, and then vanishes so there is nothing left
  to game
- **`MIN_NOISE_STD 0.15`**, a hard floor clamped after every single update,
  so exploration cannot collapse before it finds the good region
- **proportional reverse penalties** so jitter costs ~nothing

**W_MAX went from 0.6 to 2.0 rad/s on 2026-08-20**, which means spinning in
place is now 3.3x easier to do than when defence 2 was last validated. That
is the single thing most worth watching in the sanity run.

---

## 6. The curriculum

Eight levels, 0 to 7, of room complexity and map dishonesty. Each of the 4096
environments carries its own level.

```
promote  +1   at most once per episode, if it reached ANY goal
demote   -1   if it entered contact with anything at any point
hold          a clean timeout
```

**Do not read the collision rate as a skill meter.** A promote/demote
curriculum equilibrates exactly where success balances failure, BY DESIGN, at
any skill level. Goals per episode roughly equalling bumps per episode is the
system working, not a problem. The skill meter is `Curriculum / mean_level`,
and after the run, fixed-difficulty play with `play_v2.py`.

Some things that switch on with level:

- level 2 and up: free-standing floor clutter, and low objects the tank
  drives over
- level 5 and up: **moving obstacles**, 0.15 to 0.30 m/s, rising to 0.15 to
  0.60 m/s at level 7. Deliberately bracketing the tank's own 0.31 m/s. An
  earlier version used 0.5 to 1.5 m/s, which is up to 5x the tank's top
  speed, i.e. structurally unavoidable. That does not teach avoidance, it
  teaches that collisions are random.
- level 6 and up: the stored boot map LIES. The truth and the map disagree,
  which is the entire reason a reactive policy sits under a planner at all.

---

## 7. Privileged versus observable, and why the split is on purpose

| the REWARD knows | the POLICY sees |
|---|---|
| true pose | believed pose, with drift |
| true geodesic distance to the goal | two waypoints and a goal bearing |
| true analytic clearance to every obstacle | 50 fan rays plus 13 rear sectors |
| the real world | its own accumulated map, which is stale and wrong |

This asymmetry is the biggest single unlock in the project's history. The
policy learns from a teacher that can see more than it can. That is fine and
standard. What is NOT fine is charging it for something it cannot see COMING,
which is a different thing:

- `clearance` is privileged on purpose. Sideswipes must not be free, and
  shaping only what the fan sees would make the flanks free.
- `approach`, the braking teacher, is gated on observability, because
  learning to brake for something you cannot detect is impossible. A ridge
  fit of the old ungated version against the entire observation returned
  **R squared = 0.026**: 97% of that penalty was noise from the policy's
  point of view.

---

## 8. What is deliberately made HARD

The simulator is not trying to be easy. Every one of these models a measured
property of the real robot:

- **Thin obstacles are hard to see.** A single-cell chair leg is dropped
  from the visible set on 75% of scans (`THIN_HIT_PROB 0.25`), because the
  real L2 is a rosette of rings and only grazes a 3 to 5 cm leg
  occasionally. Measured live 2026-08-19: conveyor legs at 1.8 to 3.2 m were
  hit in 17% of scans. A dropped leg is not merely unseen, rays pass THROUGH
  it and mark the space behind as observed, which is what the real sensor
  does when a ring misses. It stays fully solid to collision. The draw is per
  CELL, so a 4-cell table edge is seen on 68% of scans and a 9-cell edge on
  92%: extended things are much easier to see than lone legs, which is
  physically right.
- **The map confirms slowly.** An obstacle needs about 4 scans (0.33 s) to
  cross the confirmed threshold if hit every scan, and about 16 scans (1.3 s)
  if it is thin. A policy trained on instant confirmation never learns the
  appearance lag every real obstacle has.
- **Observations are 80 to 240 ms old**, drawn per episode, bracketing the
  measured 60 to 210 ms real chain.
- **The believed pose drifts** away from the true one on a random walk.
- **The band floor moves.** Each episode draws its sensing band floor from
  0.05 to 0.25 m, because on hardware the band's true position depends on the
  floor-height fit and the tilt calibration, and BOTH were wrong on the drive
  that failed.
- **Actuators lag**, with a rise time that shortens as the commanded step
  grows and a separate fall time, both randomised 0.7x to 1.4x.
- **Track width, yaw gain, battery and mechanical pull are randomised** per
  episode. The pull is modelled as a yaw-rate bias proportional to speed
  because it is track slip, not a command error, so the board's own 1% speed
  loop cannot cancel it.
- **Low clutter costs momentum.** Crossing a cable slows the tank and kicks
  it off course; a 30 mm item stalls it entirely if it creeps at it instead
  of carrying speed into it. Tracks climb a step with momentum or not at all.
- **No episode starts with a pre-swept map** (`COLD_START_FRAC 1.0` since
  2026-08-20). The tank sees what is in front of it at spawn and nothing
  else, and builds the rest by driving.
- **The tank does not pivot about its own middle.** It turns about its
  pressure centre, 3.25 cm ahead of the geometric centre of the chassis
  (`BODY_OFFSET_X_M -0.0325`), so the trailing corner sweeps 0.2080 m rather
  than the 0.1797 m bounding circle. A full pivot needs 41.6 cm of room, not
  35.9 cm. Rays originate from the LiDAR's real position, 9 cm ahead of the
  chassis centre and 6 cm behind the front face.

---

## 9. Importing a pre-scanned room, later

Yes, this works, and nothing about training the policy this way prevents it.
It is worth understanding exactly why.

**The policy never touches a map.** It reads rays, waypoints and a goal
bearing. The map sits upstream of all three:

```
    LiDAR scans  ->  accumulated occupancy map  ->  ray extractor  ->  policy
                                    \-> wavefront planner -> waypoints -> policy
```

If you seed that map from a scan of the room instead of leaving it empty,
every downstream number keeps exactly the same meaning. The rays report walls
further out because the map knows about them. The validity flags read 1
because those cells are known. The waypoints come from a planner that can
already see the whole room, so they are globally correct from the first step
instead of being corrected as the tank explores.

From the policy's point of view that is not a new situation. It is the same
situation it reaches a few seconds into every training episode once it has
looked around, just handed to it at step 1. The information is in the same
format, in the same units, and it is MORE correct, not less.

**The mechanism already exists on both sides:**

- in the simulator, `SimOccupancyGrid.prefill()` seeds the grid from a stored
  map through the raycaster. That is the function the boot pivot scan used to
  call, and it is deliberately kept and still tested even though training no
  longer uses it.
- `sim/room_eval.py` plus `play_v2.py --room` already rasterise a real
  Polycam scan of the room onto the same 5 cm lattice. That is the held-out
  exam and it works today.
- on the robot, `world_map.py` is the accumulated map the extractor and
  planner read. Seeding it from a scan is the same shape of operation.

**Two things to be careful about when you do it:**

1. **Seed it through the raycaster, never straight into the observation.** If
   you write occupancy into the map, the sensor model still applies, decay
   still applies, and fresh scans still correct it. If you were to bypass that
   and inject ray values directly, the tank would be reading numbers no real
   sensing chain could have produced.
2. **A stored map is allowed to be wrong, and the tank must keep sensing.**
   Furniture moves, doors close, people stand in doorways. Curriculum levels
   6 and 7 exist precisely to train the case where the stored map disagrees
   with reality, so the policy is already trained to correct a lying map from
   observation rather than trusting it. Do not turn live sensing off just
   because a map is loaded.

The one real gain from a pre-loaded map is **not** better local obstacle
avoidance, which is what the policy does. It is that the PLANNER stops having
to discover topology. A reactive policy structurally cannot solve a
dead-end or a maze, and no amount of PPO will change that. A global map plus
the wavefront planner is the answer to that class of problem, and this is
exactly how you would deliver it.

---

## 10. How to read a training run

In this order:

| what | what it should do |
|---|---|
| `Reward / action_oob` | decays from about -0.7 to near zero within 40 iterations. If not, the speed gradient is dead and nothing else matters. |
| `Reward / progress` | positive and clearly RISING by iteration 200. This is the one that says it is learning to drive rather than settling into a stable habit. |
| `Curriculum / mean_level` | the skill meter. Climbing is good. Oscillating around a frontier is normal, and a value-loss spike during a pullback is the critic re-fitting. |
| `Policy/mean_noise_std` | at or above 0.15. Sitting exactly at 0.15 is the floor doing its job, not a bug. |
| `Episode / goals_reached` | 3 to 5 is a full route. |
| `Episode / reward_sum` | should turn upward. Early negative values are expected. |
| mean episode length | growing means it is surviving longer, but 750 is the timeout cap, so 706 means most episodes are running out the clock. |

**Warning signs that mean stop and diagnose rather than train longer:**

- `progress` flat near zero while `time` is the largest term: it has found a
  stalling behaviour
- noise std pinned at 0.15 by iteration 150 with low mean speed: exploration
  collapsed before it found the good region
- mean reward falling MONOTONICALLY: something is charging against time alive

**After the run, do the thing that found every defect in this project:**
load the checkpoint into the real task, run a rollout, and log what every
reward term actually contributed. Not one of the defects listed in this file
was visible from reading the code.

---

## 11. The gates, in order

```
# 0. is the code actually up to date with both fix lists?
python verify_fixlists.py

# 1. every suite
python run_all_tests.py
for f in sim/tests/test_*.py; do python3 "$f"; done
python test_retrain_fixes.py

# 2. the scripted expert, MANDATORY
python expert_gate.py --num_envs 64 --episodes 200

# 3. the 64-env sanity run, MANDATORY, about 2.5 minutes
python train_v2.py --num_envs 64 --max_iterations 200

# 4. the run
python train_v2.py --num_envs 4096 --max_iterations 2000
```

Gate 0 cross-references every actionable item in `chnages.md` and
`aug20night.md` against the live code, not against prose. This project's
recurring failure is a document that stops being true while still reading as
authoritative, and a checked-in script is the only defence that does not rot.

Gate 2 exists because of one rule:

> If a simple hand-written driver cannot do the task, the neural network
> definitely cannot, and you have a TASK bug rather than an RL problem.

A waypoint dog-leg survived a 113-check suite, a three-agent audit and two
3.5-hour training runs. A 40-line scripted driver found it in seconds.

Gate 3 exists because it has caught four run-ending bugs that were invisible
to reading the code, and every one of them appeared within about two minutes.
