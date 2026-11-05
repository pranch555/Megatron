"""tank_task.py - the observation and the reward set (v3 contract).

Ties together the four verified pieces: `tank_dynamics` (the body),
`sim_grid` (what the sensor sees), `world_gen` (the rooms and the lying map)
and `footprint` (the rectangle), and turns them into an RL task.

THE ONE THING THAT MATTERS MOST: GEODESIC PROGRESS
--------------------------------------------------
The old reward paid `+10 per metre of EUCLIDEAN approach`. In a room with
walls, driving around an obstacle moves you further from the goal in a straight
line, so the reward actively punished the correct behaviour. That is the
mechanism behind the 550-step local trap - a reward bug, not a policy
deficiency.

Progress is now measured along the **wavefront geodesic field**, computed on
the ground-truth world as PRIVILEGED state. The policy sees only rays,
waypoints and the goal; the reward is allowed to know more. That asymmetry
was the single biggest unlock of the first training run.

It is measured to the CURRENT goal of the route (self.goal_i), never to the
current waypoint, so the policy cannot farm reward by gaming the waypoint
stream. (An older docstring said FINAL goal; the code always used the
current one, and the code is right - each leg pays toward its own goal.)

THE POLICY DECIDES AT 12.5 Hz (S.POLICY_DECIM). step() takes one action,
holds it for 4 body steps at 50 Hz (EMA-filtered per body step, exactly as
the deployed loop holds a 12.5 Hz policy), sums the reward over them, and
returns one observation per decision - one per sensor refresh, so no two
consecutive decisions ever see a byte-identical scan.

TWO WORLDS, TWO FIELDS
----------------------
    geodesic field   on world.static (TRUTH)   -> the reward. privileged.
    planner field    on world.map   (MAY LIE)  -> the waypoints the policy sees.

Above curriculum level 6 these disagree, which is the entire reason a reactive
policy sits under the planner at all.

OBSERVATION - OBS_DIM dims, all offsets DERIVED from sensor_fan.py (with the
current 50-ray 150 deg fan + 13 rear sectors: 258). Every change here costs
a full retrain.

      0      dist to waypoint 1 / 3.0, clipped at 1.0
      1,2    sin, cos of bearing to waypoint 1, robot frame, CCW+
      3      dist to waypoint 2 / 3.0
      4,5    sin, cos of bearing to waypoint 2
      6,7    sin, cos of the ARRIVAL-FACING ERROR still to turn, ROBOT frame
             (exactly zero unless idx 8). Zero error means the goal already
             sits at ARRIVAL_FACE_OFFSET_RAD, i.e. the required side of the
             tank faces it. Required on EVERY leg since 2026-08-20; it used
             to be an absolute WORLD yaw on 30% of legs, which the policy
             could not read because it has no absolute-yaw input at all.
      8      heading_required flag (1.0 on every leg at heading_task_frac 1.0)
      9      is_final_waypoint flag
     10      dist to CURRENT GOAL / 3.0, clipped at 1.0    (added 2026-08-20)
     11,12   sin, cos of bearing to the goal, robot frame
     13      v / V_MAX
     14      w / W_MAX
     15      cmd_v / V_MAX
     16      cmd_w / W_MAX
     17,18   previous action
     19..    N_FAN fan ray distances / 3.0     (front FAN_DEG, sensor_fan)
      ..     N_FAN validity flags
      ..     N_FAN fan rays / 3.0 from the PREVIOUS refresh (frame stack)
      ..     N_FAN LOW-obstacle distances / 1.5, clipped at 1.0
      ..     N_REAR rear ray distances / 3.0   (coarse rear sectors)
      ..     N_REAR rear validity flags
      ..     N_REAR rear LOW distances / 1.5

The goal block (10..12) exists because chnages.md section 7 found the policy
had NO concept of the goal at all - when the waypoint stream was wrong it was
structurally unable to notice. Three dims give it the sanity reference.

The fan replaces the old full circle: of 32 full-circle rays, 15 pointed
into the arc the sensor cannot see - 31% of the observation was constant or
replay - while forward resolution was too coarse to see a chair leg outside
0.25 m. At 3.00 deg spacing it resolves from 0.96 m. The rear keeps N_REAR
coarse sectors (range, validity AND low channel) so reversing for
extraction is not blind: the thing most likely to be behind the tank is a
low object it already drove past - the 2026-08-17 bag, again.

The low channel is normalised by 1.5 m, not 3.0, because 1.5 m is where the
sensor stops being able to resolve something low. Reading 1.0 means "nothing
low within 1.5 m", never "the floor is clear to 3 m".
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

import os
import sys

# The repo root holds wavefront.py, which is shared with the Jetson and so
# cannot live inside the sim package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from . import tank_spec_sim as S
from .footprint import RectFootprint
from .sim_grid import SimOccupancyGrid
from .tank_dynamics import TankDynamics
from .world_gen import N_LEVELS, WorldGen, from_planner, to_planner
from wavefront import wavefront_torch          # noqa: E402
import sensor_fan as FAN                       # noqa: E402
from . import camera_sim as CAM                # noqa: E402
from . import gimbal_sim as GS                 # noqa: E402
from gimbal import sweep_period_s as _sweep_period_s      # noqa: E402
# The stall rule is stall_watch's, not a second copy of it. `stall_watch.py`
# owns the detection on the robot (CLAUDE.md 20.22, and 23.3 where it fired
# on hardware and the escape worked); importing its two constants is what
# stops the simulator calling a different thing a stall.
from stall_watch import STALL_PROGRESS_M, STALL_WINDOW_S   # noqa: E402

# The ONE mapping from "wedged" to "which sweep", called rather than
# reimplemented. gimbal.regime_for is a single line and this is two calls to
# it, so a batched `torch.where` cannot disagree with the scalar.
_REGIME_STALLED = int(GS.regime_for(True))
_REGIME_DRIVING = int(GS.regime_for(False))

# ---------------------------------------------------------------------------
# OBSERVATION LAYOUT - every offset DERIVED from sensor_fan, never a literal.
# The 2026-08-17 stack had three reward terms silently reading the wrong
# compass directions because indices were hand-typed in two places
# (aug20night 2.6); deriving them is the structural fix.
# ---------------------------------------------------------------------------
N_FAN = FAN.N_FAN
N_REAR = FAN.N_REAR
O_RAY = 19                          # first fan-ray dim
O_VALID = O_RAY + N_FAN
O_PREV = O_VALID + N_FAN
O_LOW = O_PREV + N_FAN
O_REAR = O_LOW + N_FAN
O_REAR_VALID = O_REAR + N_REAR
O_REAR_LOW = O_REAR_VALID + N_REAR

# THE GIMBAL BLOCK IS A TAIL BLOCK, APPENDED AFTER THE REAR LOW CHANNEL, and
# it is never inserted into the head. `O_RAY = 19` is typed in TWO files -
# here and tank_runtime_v3.py:61 - so moving it silently invalidates every
# checkpoint and both implementations at once. Appending cannot: dims 0..257
# keep their meaning byte for byte, which is what lets
# `checkpoints/2026-08-30_15-40-11/model_4000.pt` keep loading with
# GIMBAL_ENABLED False.
O_GIMBAL = O_REAR_LOW + N_REAR
N_GIMBAL_OBS = GS.GIMBAL_OBS_N if S.GIMBAL_ENABLED else 0
OBS_DIM = O_GIMBAL + N_GIMBAL_OBS   # 258 off, 263 on, at 50 fan + 13 rear

# ---------------------------------------------------------------------------
# ACTION LAYOUT - the same rule, derived rather than typed at seven call sites
# ---------------------------------------------------------------------------
# N_DRIVE_ACT is 2 because the tank HAS two controls. CLAUDE.md 17.8, when
# Pranav asked for more outputs: "A two-motor tank has exactly two controls.
# Left track and right track. Any action space is a re-parameterisation of
# those two numbers; there is no third to add." The policy emits (v, w) and
# the arithmetic makes wheels of it - a change of basis, not more authority.
#
# THE GIMBAL IS THE FIRST GENUINELY NEW ACTUATOR ON THIS ROBOT, so it is the
# first thing that has ever justified widening the box. Two more, one per
# servo, and `gimbal_sim.N_GIMBAL_ACT` is re-derived from
# `gimbal.action_to_target`'s signature by verify_fixlists rather than
# trusted.
#
# EVERY OTHER SITE IMPORTS N_ACT. Before this there were nine places that
# wrote the width - `num_actions = 2`, four `nn.Linear(64, 2)`, two
# `torch.rand(n, 2)`, the slice `17:19`, and one that never wrote the number
# at all (expert_gate stacked a two-element list). That last one is why this
# constant exists: a grep for the literal could not see it.
N_DRIVE_ACT = 2
N_GIMBAL_ACT = GS.N_GIMBAL_ACT if S.GIMBAL_ENABLED else 0
N_ACT = N_DRIVE_ACT + N_GIMBAL_ACT
DRIVE_ACT = slice(0, N_DRIVE_ACT)
GIMBAL_ACT = slice(N_DRIVE_ACT, N_ACT)

# WHICH ACTION COLUMNS `action_rate` AND `action_oob` ARE CHARGED OVER.
# In phase A the gimbal columns are IGNORED by the task, so charging the
# policy for their magnitude and their jitter prices garbage it is not using
# - a penalty with no behavioural antecedent, which is CLAUDE.md 12.3's
# R^2 = 0.026 failure arriving from the other end. In phase B they steer a
# real servo and both terms should see them.
PRICED_ACT = slice(0, N_ACT if S.GIMBAL_POLICY_AIMS else N_DRIVE_ACT)

if S.GIMBAL_ENABLED and S.LOW_CHANNEL_ENABLED:
    # Both would write the 63 LOW dims, with two different normalisations
    # (LOW_RAY_MAX_M 1.5 for the LiDAR, CAM_RAY_MAX_M 3.0 for the camera) and
    # two different sensors' evidence. sim_grid already refuses the overlap
    # from its own side - `update()` raises if `low_occ` arrives with
    # camera_low=True - and this is the same refusal one layer up, where the
    # message can say what to do about it.
    raise RuntimeError(
        "GIMBAL_ENABLED and LOW_CHANNEL_ENABLED are both True. The camera "
        "and the LiDAR would both write the LOW block, with different "
        "normalisations. The camera replaces that channel; see "
        "tank_spec_sim.LOW_CHANNEL_ENABLED for what the LiDAR's own low "
        "fold needs before it can come back, and turn one of the two off.")

# Reward-term sector groups, angle-derived in sensor_fan. Indices are into
# the FAN block (0..N_FAN-1); the rear block lives at N_FAN..N_FAN+N_REAR-1
# of the internal N_ALL-wide ray tensors.
FWD_SECTORS = FAN.FWD_SECTORS
CENTER_LEFT = FAN.CENTER_LEFT
CENTER_RIGHT = FAN.CENTER_RIGHT

# THE SAFETY LAYER'S FORWARD ARC, derived from the same angle table
# control_node_v3.forward_arc() reads, by the same formula. 30 of the 63
# entries at the current geometry, -43.5..+43.5 deg, INCLUDING dead ahead.
# Derived and not typed: safety.FORWARD_ARC (16-ray) and V2_FORWARD_ARC
# (32-ray) both went stale into the 63-ray fan, and the second one watched
# -73.5..-61.5 deg while missing dead ahead entirely (CLAUDE.md 15.3).
SAFETY_ARC = tuple(
    i for i, _a in enumerate(FAN.all_angles_rad())
    if abs(math.degrees(math.atan2(math.sin(_a), math.cos(_a))))
    <= S.SAFETY_ARC_HALF_DEG)
assert SAFETY_ARC, "no rays within the safety arc"

# reverse_blind reads ONLY the sectors beyond the live FOV: the flank
# sectors sit inside it and would pin rear_known well above zero on a
# completely unswept rear, permanently weakening the penalty.
REAR_BLIND = tuple(N_FAN + i for i in FAN.REAR_BLIND_IDX)

LOOKAHEADS_M = (0.5, 1.2)
MAX_GOALS = 5
# The walk serves two consumers: the lookahead sampling needs 1.2 m of
# route (all-orthogonal 10 cm steps: 12 iterations), and the line-of-sight
# string pull picks its candidates from the walked points, so a longer walk
# buys a further shortcut when the goal itself is not visible. 24 covers
# 2.4-3.4 m of route; beyond that the GOAL is always a candidate too, which
# is what handles the long empty-room case exactly.
DESCENT_STEPS = 24
# Line-of-sight samples per robot-to-candidate segment. The longest segment
# is the 11.3 m plan-grid diagonal, so 64 samples is one every 0.18 m, and
# nothing blocked on the plan grid is thinner than inflation makes it
# (a one-cell obstacle inflates to 3 cells = 0.30 m). A sample cannot step
# over a wall.
LOS_SAMPLES = 64
WAYPOINT_EVERY = 5                  # replan waypoints at 10 Hz, as deployed
FRAME_DEPTH = 4                     # refresh frames kept for the latency model

# reward weights, section F.2
W_PROGRESS = 10.0
W_ARRIVAL = 10.0
# REPRICED 2026-08-17, when contact stopped being terminal.
#
# -20 was justified by the FUTURE it destroyed: "with gamma 0.99 at 50 Hz the
# value horizon is ~1.5 s so the lost future must be priced explicitly". Both
# halves of that have changed. The episode no longer ends, so the future is
# not lost - the tank lives through it, stalled against the thing it hit, and
# pays for that directly in lost time and in W_CONTACT. And the value horizon
# is now 8 s (gamma 0.99 in 80 ms POLICY steps since the 12.5 Hz rescale of
# 2026-08-20; it read 0.997 at 50 Hz before that), so the value function can
# see that cost by itself.
#
# Left at -20 it was paid on EVERY re-entry, and a random policy re-enters
# 6.4 times an episode: measured -128 of collision penalty against about +150
# for a whole episode of good progress. Collisions were 85% of the signal and
# nothing else could be heard over them.
#
# At -8 a bump costs 0.8 m of progress, on top of the time it wastes, while
# staying wedged for the full 10 s costs -75. Bumping is bad; getting stuck
# and not recovering is far worse. That is the gradient the policy needs.
W_COLLISION = -8.0
# Clearance shaping, REWRITTEN 2026-08-17 after the hardware bag collision.
#
# The old form was `W_CLEARANCE * deficit`, charged once per CONTROL STEP.
# That is a rate, and the number of steps spent beside an obstacle is
# inversely proportional to speed, so halving your speed past a wall paid
# exactly DOUBLE the penalty. Measured on the deployed checkpoint: 95 steps
# and -15.27 at full speed against 190 steps and -30.55 at half. Conditional
# on being near an obstacle, the reward's optimal action was full throttle,
# and the policy learned exactly that: mean speed 0.276 m/s at under 5 cm
# clearance against 0.279 m/s in the open, and all 16 recorded collisions at
# 85% of top speed with no deceleration in the preceding half second.
#
# Now split in two:
#   clearance  scaled by v, so the total over a stretch of ground is the same
#              whatever speed you cross it at. Removes the speeding bug.
#   approach   scaled by v SQUARED, so the total over that same stretch is
#              proportional to v. This is the term that actually pays for
#              braking, and nothing in the old set did.
# RESCALED 2026-08-17 after the 64-env gate caught the policy FREEZING.
#
# Two mistakes, both mine, both caught by the sanity run rather than by
# reasoning:
#
# 1. Scaling BOTH terms by speed made standing still completely free of them.
#    Combined with a widened 0.30 m band, the reward-optimal policy was to
#    stop moving: measured mean speed -0.0006 m/s after 60 iterations.
#    CLEARANCE_STATIC_FRAC is the floor that closes that hole - a tank parked
#    against a wall still pays, just less than one driving past it.
#
# 2. The magnitudes were about 5x too strong for the wider band. At 0.10 m of
#    clearance and full speed they charged -0.54 per step against +0.062 of
#    progress, so "never come within 20 cm of anything" beat "reach the goal"
#    - which in a 3 m room full of furniture is not a choice the tank has.
#    The pre-existing weights sat at a ratio near 1.6x; these restore that.
W_CLEARANCE = -0.25
W_APPROACH = -0.5
CLEARANCE_STATIC_FRAC = 0.35
# Widened from 0.15 m. The perceive-decide-stop chain is 0.190 m (ray age
# 0.081 + command filter 0.031 + coast 0.079), so a 0.125 m wide shaping
# band was 1.52x too narrow to brake inside: braking had to begin 0.065 m
# before the reward said anything at all.
CLEARANCE_TARGET_M = 0.30
# Penalty on raw actor output outside [-1, 1]. rsl_rl emits an UNSQUASHED
# Gaussian and the env clamps it, so the reward is FLAT beyond the clip and
# nothing stops the mean walking off. Measured on v2b_model_3999: median
# throttle output +1.65, clipped on 76.7% of steps, and P(a sampled throttle
# lands below full speed) = 0.03. In 97% of training samples the body
# executed V_MAX regardless of the network, so the speed gradient was
# identically zero. This term is what keeps the action inside the box where
# gradients exist.
W_ACTION_OOB = -0.5
# CONTACT, changed 2026-08-17. Collision used to be terminal: `done = hit |
# success | timeout`, and the environment reset the instant the rectangle
# touched anything. So the policy never once acted from a state in which it
# was already touching an obstacle, and everything it does after a real bump
# is drawn from a distribution with zero training mass. On hardware there is
# no reset: the tank nudged a bag and then drove off in a random direction,
# which is exactly what a network extrapolating off-distribution looks like.
#
# It is also why the reverse gear is dead. V_MIN = -0.10 m/s exists in the
# action space and the code calls it "reverse, for extraction not travel" -
# but extraction was made unlearnable by ending the episode at the moment
# extraction becomes necessary.
#
# Now: the body cannot pass through geometry (the move is refused, exactly as
# a real tank pushing a wall does not move), the -20 is charged ONCE on the
# way in rather than every step, a smaller per-step cost pushes it to get
# out, and only being stuck for CONTACT_LIMIT_STEPS ends the episode.
W_CONTACT = -0.15
# 10 s wedged before the episode is written off. Raised from 2 s on request
# 2026-08-17: getting unstuck is a manoeuvre, not a reflex - back off, turn,
# try a different line - and a 2 s budget cut the attempt off before the
# policy could finish one. The episode is 60 s, so a full 10 s of struggling
# is a real cost without being fatal.
CONTACT_LIMIT_STEPS = 500

# ---------------------------------------------------------------------------
# DRIVING OVER LOW CLUTTER, added 2026-08-17
# ---------------------------------------------------------------------------
# The floor will have cables, socks, paper and small items on it. With 0.0330 m
# of ground clearance the tank crosses all of them, so they are not obstacles.
# But the sensing band starts at 0.07 m, so the tank cannot see any of them
# either: a cable and bare carpet are the SAME observation. There is therefore
# no "decide whether to cross" for it to learn.
#
# What there IS to learn is not panicking. Three real effects, all of them
# things a light tracked vehicle genuinely does:
#
#   drag   crossing costs momentum, worse for taller items
#   kick   one track meets it first, so the tank yaws for no visible reason
#   stall  tracks climb a step only with momentum. Below CLIMB_V_MIN the item
#          is a wall until the tank backs off and comes at it faster. This is
#          the "get stuck on a small thing" failure, and the escape is the
#          contact-recovery behaviour above.
#
# CLIMB_V_MIN is set from the drivetrain, not guessed: the track climbs about
# to its front roller height (rolling radius 0.02743 m), and the closer the
# item gets to that, the more run-up it needs.
# Drag is a DECELERATION, not a fraction of speed per step. A fractional
# per-step loss compounds with how long the tank happens to be on the item, so
# crossing a 20 cm strip of cable took 43% of its speed - the tank was being
# charged for the strip's length rather than for climbing it. As a
# deceleration scaled by how close the item is to the ground clearance,
# crossing a 30 mm item at full speed costs about 20% and a cable costs almost
# nothing, which is what actually happens.
CROSS_DECEL = 0.55          # m/s^2 at an item the full height of the clearance
CROSS_YAW_KICK = 2.5        # rad/s of yaw disturbance per metre of item height
CLIMB_V_MIN = 0.08          # m/s below which a near-clearance item stops it
CLIMB_FREE_H = 0.012        # anything under this crosses at any speed
W_ACTION_RATE = -0.02

# YAW SMOOTHNESS, added 2026-08-23. The weight below is MEASURED, not
# chosen; see the calibration note under `yaw_rate` in _reward().
#
# WHY THIS TERM AND NOT ANOTHER. CLAUDE.md 13.4 deleted the dither penalty
# and left a standing instruction: "If wobble survives, penalise |dw/dt|,
# NEVER a count of zero crossings." Wobble survived - model_1999 measures
# 4.55 yaw sign changes per metre against model_1300's 3.11 - and the two
# previous attempts failed in ways that name the form this one must take:
#   - the QUADRATIC form measured 1540x too small to decide anything, so
#     this is LINEAR in |dw|, which keeps a gradient where the motion is
#     small, which is exactly where wobble lives
#   - the FLAT PER-FLIP cost made dithering 37% worse, so this prices the
#     total variation of the yaw rate, which is a continuous quantity a
#     policy can reduce by degrees rather than a threshold it can game
#
# AND WHY IT IS |dw|, NOT |w|. A penalty on the yaw rate itself would make
# turning expensive, and CLAUDE.md 13.1 records what that costs: W_MAX was
# 0.6 precisely because turning was priced as a nuisance, the tank could not
# curve into its own arrival circle, and it orbited. A penalty on the
# CHANGE is free for a steady turn of any size and only bites on shaking.
# A necessary 180 costs 2 x w_peak of it, once.
#
# Charged on the ACHIEVED yaw rate, not on the action. The action delta is
# already priced by W_ACTION_RATE, and what the tank is actually being
# asked to stop doing is physically shaking - which is downstream of the
# EMA, the saturation, the quantiser and the deadband, none of which the
# action can see.
W_YAW_RATE = -0.15              # per (|dw| / W_MAX) per body step; MEASURED
W_WAYPOINT = 2.0
W_TIME = -0.01
# BOOTSTRAP FORWARD BONUS, added 2026-08-18 after the 200-iteration gate.
#
# The gate produced a policy that SPINS IN PLACE: raw throttle +0.07, raw
# steer +0.48 constant, body speed 0.022 m/s (7% of V_MAX), one arrival in
# 600 steps x 256 envs, noise std collapsed to the 0.15 floor by iteration
# 150. Read from its own term table: the only large term was `time` at
# -0.010/step and the only positive term was `progress` at +0.0013/step, so
# the cheapest behaviour was "minimise everything else and eat the clock".
#
# The reward landscape is NOT wrong: a scripted "full throttle at the
# waypoint" driver earns +0.030/step of progress, 23x the spinner and 3x the
# time penalty. The policy simply never found that region before the floor
# locked in. This is an on-ramp, not a repricing: pay a small bonus for
# forward body speed that DECAYS TO ZERO over the first BOOT_ITERS
# iterations, so random forward motion is rewarded until `progress` can take
# over, and nothing remains afterwards for the policy to game. The trainer
# calls set_iteration() each iteration; play/eval never do, so they see 0.
#
# Sized so that at full weight and V_MAX it pays +0.03/step, the same order
# as the progress it is meant to bootstrap into, and 3x `time`.
W_BOOT_FORWARD = 0.03
BOOT_ITERS = 300
# THE DITHER PENALTY IS GONE, 2026-08-20 (chnages.md section 6).
#
# Two attempts were made at the zigzag symptom. The quadratic form measured
# 1540x too small to ever decide anything (`dither: -0.0000` on every log
# line of run 1). The flat per-flip cost that replaced it made the dither
# RATE 37% WORSE (1.71 -> 2.08 flips/m). Two failed attempts at a symptom
# whose actual cause was geometric: the tank was being aimed up to 35 deg
# off the goal by the octile waypoint dog-leg, and it could not turn
# sharply (W_MAX 0.6), so it perpetually overshot and corrected. Both
# causes are now fixed at the source (the line-of-sight string pull in
# _descend_waypoints, and W_MAX 2.0), and an ineffective penalty only
# muddies every subsequent experiment.
#
# If wobble SURVIVES those fixes, the right term is angular acceleration,
# |dw/dt| - what locomotion work uses and what actually correlates with a
# jerky path - NOT a count of zero crossings. Do not resurrect the flip
# counter.
W_REVERSE = -0.05
W_REVERSE_BLIND = -0.5
# THE UNKNOWN-SPACE CAUTION TERM IS GONE, 2026-08-20, on Pranav's direct
# instruction: "I only want to train it to drive around any room and avoid
# obstacles as it tries to reach its goal."
#
# It was -0.1, then -0.5 x forward speed x (1 - fraction of the forward cone
# already observed). Two separate reasons it is not missed:
#
# 1. IT NEVER MEASURED ANYTHING. Logged over real rollouts it contributed
#    0.16% of the total reward mass and fired on 2.6% of steps, because the
#    quantity it multiplies by was near zero almost always: with the boot
#    pivot scan filling the map, the forward cone read 99.6-99.98% observed
#    at EVERY curriculum level, and even at level 7 only 10.8% of steps had
#    a single unobserved ray anywhere in the fan. Raising -0.1 to -0.5 was a
#    5x on almost-nothing, which is still almost-nothing. That is CLAUDE.md
#    12.3 one level up: the WEIGHT was never the problem, the thing being
#    measured was.
# 2. It taught a behaviour that is no longer wanted. The task is now
#    "reach the goal without hitting anything", and hesitating at the edge
#    of unmapped space is a separate skill that costs time on every leg.
#
# NOTE that with COLD_START_FRAC now 1.0 (no boot pivot in training) this
# term would finally have had a live signal, so deleting it IS a behavioural
# choice and not a cleanup. The tank will drive into unmapped space at full
# speed. What still protects it there: `clearance` and `approach` (privileged
# true clearance, all-around), `collision`, `contact`, and the fact that the
# map fills in front of it as it goes. Do not resurrect this without first
# logging its real contribution - that is the whole lesson above.
W_CENTERING = -0.05
# ARRIVAL HEADING, REWRITTEN 2026-08-20. Two changes, both on instruction.
#
# 1. IT IS NOW REQUIRED ON EVERY GOAL LEG (heading_task_frac 0.30 -> 1.0).
# 2. The requirement is no longer a random absolute yaw. It is now
#    "this side of the tank points at the goal", set by ARRIVAL_FACE_OFFSET
#    below.
#
# THE BUG THIS FIXES, and it is the reason the old form could never work.
# The requirement used to be a world-frame yaw drawn at random, handed to
# the policy as sin/cos of that absolute angle at obs 6, 7. But the policy
# has NO absolute-yaw input anywhere - every other angle it sees (waypoint
# bearings, goal bearing, every ray) has already had yaw subtracted and is
# relative to its own nose. So "face 1.0 radians in world coordinates" was
# unreadable: measured, obs 6/7 were byte-identical across 8 different robot
# yaws while the reward bonus swung -4.89 to +4.89. Over 143 real arrivals
# the bonus came out mean -0.22, std 3.54 - i.e. 35% irreducible NOISE on
# the +10 arrival, the sparsest and most valuable event in the whole reward,
# on a third of all legs. Exactly the CLAUDE.md 12.3 failure class: charged
# for a quantity it could not measure.
#
# Now the error is computed in the ROBOT FRAME on both sides - the reward
# uses the true pose, the observation the believed one - so obs 6/7 carry
# the actual "how much further do I need to turn" that the bonus pays on.
W_ARRIVAL_HEADING = 5.0
# WHICH SIDE OF THE TANK FACES THE GOAL, in radians, robot frame, CCW+.
# This is the whole "face a certain side" setting and it is ONE number:
#
#     0.0        FRONT faces the goal   (the default; the LiDAR and any
#                                        future camera are forward-facing,
#                                        so this is the camera goal source
#                                        case: "arrive FACING the object")
#     +pi/2      LEFT side faces the goal
#     -pi/2      RIGHT side faces the goal
#     pi         REAR faces the goal    (back into a dock)
#
# Read it as: at arrival the goal must sit at THIS bearing in the robot
# frame. Change it here and nowhere else - the sim reward, the sim
# observation and tank_runtime_v3 all derive from this one constant, and
# `sim/tests/test_tank_task.py` asserts the three of them agree.
#
# It is stored PER ENV (self.face_offset) even though every env currently
# gets the same value. That costs nothing today and means a future
# "different side per leg" variant is a change to _draw_heading alone,
# not to the observation layout - which after training starts is frozen.
#
# DEFINED IN tank_spec_sim, not here, so tank_runtime_v3.py on the Jetson
# reads the same number without importing the sim package. Re-exported
# under the old name so `from sim.tank_task import ARRIVAL_FACE_OFFSET_RAD`
# works either way.
ARRIVAL_FACE_OFFSET_RAD = S.ARRIVAL_FACE_OFFSET_RAD


# --------------------------------------------------------------------------
# GRID CONVENTION - the SECOND boundary, and it is not the planner one
# --------------------------------------------------------------------------
# world_gen and footprint index occupancy as occ[ix, iy].
#
# sim_grid.py indexes occ[iy, ix], because it is a deliberate copy of the
# deployed `ray_extractor.py`, which does (`grid[iy, ix]`, line 89) and which
# shares that convention with `wavefront.py`. So `world_gen`'s header comment
# listing sim_grid as an [ix, iy] module is wrong about it.
#
# That means the truth grid must be transposed on its way to the SENSOR too,
# not only on its way to the planner. Handing it over untransposed does not
# crash and does not look wrong: on a square grid it silently transposes the
# world, so the policy's rays report obstacles that are not there and miss the
# ones that are, while collision and clearance - which read the same tensor in
# the [ix, iy] convention - stay correct. In a centred, symmetric room it even
# looks right.
#
# Cross it by name, exactly as world_gen.to_planner() does for the planner.

def to_sensor(occ: torch.Tensor) -> torch.Tensor:
    """sim [ix, iy] -> sim_grid / ray_extractor [iy, ix]."""
    return occ.transpose(-2, -1)


class TankTask:
    """One batched task. Owns the body, the world, the sensor and the reward."""

    def __init__(self,
                 num_envs: int,
                 n_cells: int = 140,
                 res: float = 0.05,
                 device: torch.device | str = "cpu",
                 seed: int = 0,
                 episode_steps: int = S.EPISODE_STEPS,
                 heading_task_frac: float = 1.0,
                 view_model: bool = True):
        self.n = int(num_envs)
        self.device = torch.device(device)
        self.res = float(res)
        self.n_cells = int(n_cells)
        self.episode_steps = int(episode_steps)
        self.heading_task_frac = float(heading_task_frac)
        self.iteration = 0            # set by the trainer, see W_BOOT_FORWARD

        self.dyn = TankDynamics(num_envs, device=device)
        self.world = WorldGen(num_envs, n_cells=n_cells, res=res,
                              device=device, seed=seed)
        # Do NOT pin the sensor ray count here. sim_grid derives it from the
        # cell size and the max range: below 256 rays adjacent sensor rays
        # leave unmarked cells between them at range, the observed mask
        # develops holes, and forward rays come back with validity 0 - the
        # exact signal the flags exist to carry. At 128 the measured 9/16
        # stationary coverage collapses to 2/16.
        # camera_low hands the LOW layer to the camera and takes it off the
        # LiDAR. Without it the LiDAR's own low fold erodes camera evidence
        # at UNCONFIRMED_DECAY 0.80 per scan everywhere outside the 200 deg
        # live FOV - which is precisely the rear arc the camera exists to
        # fill. sim_grid refuses `low_occ` while it is set, so `_sense` and
        # `_refresh` below stop passing one.
        self.grid = SimOccupancyGrid(num_envs, n_cells=n_cells, res=res,
                                     device=device, ray_chunk=64,
                                     camera_low=S.GIMBAL_ENABLED,
                                     view_model=view_model)
        self.fp = RectFootprint(res=res, window_m=0.6, device=device)

        z = lambda: torch.zeros(self.n, dtype=torch.float32, device=self.device)
        zl = lambda: torch.zeros(self.n, dtype=torch.long, device=self.device)

        self.goals = torch.zeros((self.n, MAX_GOALS, 2), dtype=torch.float32,
                                 device=self.device)
        self.n_goals = zl()
        self.goal_i = zl()
        self.level = zl()

        # The REWARD field: 5 cm, on ground truth, privileged.
        self.geo = torch.zeros((self.n, n_cells, n_cells), dtype=torch.float32,
                               device=self.device)
        # The PLANNER field: 10 cm (plan B.1: "plan on a 10 cm grid, collide
        # on the 5 cm grid"), computed from the policy's OWN accumulated grid
        # (decision D2), so waypoints are only as good as what the robot has
        # actually observed - which is the entire point.
        assert n_cells % 2 == 0, "n_cells must be even for the 10 cm plan grid"
        self.plan_res = 2.0 * self.res
        self.plan_n = self.n_cells // 2
        self.plan = torch.zeros((self.n, self.plan_n, self.plan_n),
                                dtype=torch.float32, device=self.device)
        self.wp = torch.zeros((self.n, 2, 2), dtype=torch.float32,
                              device=self.device)
        self.wp_final = torch.zeros(self.n, dtype=torch.bool,
                                    device=self.device)
        self.wp_paid = torch.zeros(self.n, dtype=torch.bool,
                                   device=self.device)

        self.prev_geo = z()
        # N_ACT wide, so the gimbal columns are carried for `action_rate`.
        # The OBSERVATION still shows only the DRIVE columns at 17:19 - see
        # observations() for why the gimbal's prev-action is deliberately
        # absent from the vector.
        self.prev_action = torch.zeros((self.n, N_ACT), dtype=torch.float32,
                                       device=self.device)

        # ------------------------------------------------------------ gimbal
        # Angles and ACHIEVED rates, per env, in degrees. Allocated whatever
        # the flag says so that every reference below is unconditional and
        # `set_nominal`, `reset_idx` and the tests need no branches; with the
        # gimbal off nothing ever writes them and they cost 4 floats per env.
        self.gimbal_pan = z()
        self.gimbal_tilt = z()
        self.gimbal_pan_rate = z()
        self.gimbal_tilt_rate = z()

        # GIMBAL LATENCY (2026-09-07), and NEITHER HALF was modelled before.
        # The target took effect on the body step it was issued, and the
        # observation carried the exact angle that step produced, so the
        # policy trained against a camera that points where it is told,
        # instantly, and always knows where it is looking. Measured on the
        # real gimbal: 0.168-0.180 s command to motion, and a feedback frame
        # every 0.0557 s. See S.GIMBAL_CMD_LAG_STEPS_RANGE for the bench.
        #
        # Two rings because the two halves are different failures - a late
        # COMMAND (17.2's shape) and a late MEASUREMENT (17.3's shape).
        dc = S.GIMBAL_CMD_LAG_DEPTH
        self.gcmd_ring_p = torch.zeros((self.n, dc), dtype=torch.float32,
                                       device=self.device)
        self.gcmd_ring_t = torch.zeros_like(self.gcmd_ring_p)
        self.gimbal_cmd_lag = torch.full((self.n,),
                                         S.GIMBAL_CMD_LAG_STEPS_NOMINAL,
                                         dtype=torch.long, device=self.device)
        self._gcmd_head = 0

        do = S.GIMBAL_OBS_LAG_DEPTH
        self.gobs_ring_p = torch.zeros((self.n, do), dtype=torch.float32,
                                       device=self.device)
        self.gobs_ring_t = torch.zeros_like(self.gobs_ring_p)
        self.gobs_ring_pr = torch.zeros_like(self.gobs_ring_p)
        self.gobs_ring_tr = torch.zeros_like(self.gobs_ring_p)
        self.gimbal_obs_lag = torch.full((self.n,),
                                         S.GIMBAL_OBS_LAG_STEPS_NOMINAL,
                                         dtype=torch.long, device=self.device)
        self._gobs_head = 0
        # Tests and exact-geometry checks switch this off, the same way
        # `_pose_lag_enabled` does, and for the same reason: a lag that is
        # not asserted to be LATE is not tested, so the delay lives in its
        # own group and every geometry test pins it off.
        self._gimbal_lag_enabled = True

        # THE SWEEP CLOCK IS AN INTEGER TICK, NOT A FLOAT ACCUMULATOR, and
        # that is measured rather than fastidious. Summing +CONTROL_DT in
        # float32 for one 3000-step episode lands on 60.001183 s: 1.183 ms of
        # drift, which at MAX_PAN_RATE_DPS is 0.213 deg of sweep error by the
        # end of every episode, growing without bound in a longer one. An
        # integer tick has none, and the float64 product below is exact for
        # any episode this project will ever run.
        self.gimbal_tick = zl()
        # Per-episode phase offset, float64. The robot boots at whatever
        # point of the sweep the wall clock is at, so a fleet that all
        # started at phase 0 would hand the policy a spurious correlation
        # between episode time and camera bearing that the robot does not
        # have. Drawn over one CRUISE period on reset.
        self.gimbal_phase = torch.zeros(self.n, dtype=torch.float64,
                                        device=self.device)

        # STALL, for gimbal.regime_for. `stall_watch.py` owns the detection
        # on the robot and this mirrors its rule rather than inventing one:
        # the geodesic has not fallen by STALL_PROGRESS_M within
        # STALL_WINDOW_S while the tank wants to move. Both sides then call
        # the SAME `regime_for`, which is the whole reason that function
        # exists - a robot that switches to SCAN on a stall while the
        # simulator never does is CLAUDE.md section 22 with a new sensor
        # attached.
        self.stall_best = torch.full((self.n,), float("inf"),
                                     dtype=torch.float32, device=self.device)
        self.stall_since = zl()
        # Latched per env; see `_update_tight`. False at reset, which is the
        # honest start: a fresh episode has an empty map and every ray
        # invalid, so nothing is close until something has been seen.
        self.gimbal_tight = torch.zeros(self.n, dtype=torch.bool,
                                        device=self.device)
        self.gimbal_stalled = torch.zeros(self.n, dtype=torch.bool,
                                          device=self.device)

        # ------------------------------------------------------------ camera
        # Built only when the gimbal is on: it owns per-episode draws, a pose
        # lag ring CAM_LAG_DEPTH deep and a march buffer, and an env that
        # never folds should not pay for them.
        self.cam = (CAM.CameraSensor(self.n, device=self.device, seed=seed)
                    if S.GIMBAL_ENABLED else None)
        # Cells the camera has not yet looked at, within CAM_POTENTIAL_RADIUS
        # - the LOOKING potential's previous value. Phi = -this.
        self.prev_unseen = z()

        # The extraction directions: the sensor_fan table, fan then rear,
        # cast by sim_grid from the SENSOR. All ray/valid/low state below is
        # N_ALL (36) wide - fan block first, rear block after it.
        self._angles = torch.tensor(FAN.all_angles_rad(),
                                    dtype=torch.float32, device=self.device)
        n_all = FAN.N_ALL

        # Latency model (plan D 3.4): a ring of past refresh frames. The
        # policy is DELIVERED frame `delay` (1 or 2 refreshes back, drawn per
        # episode from the measured 80-180 ms), and the obs frame stack is
        # the refresh before that. Tests may set delay to 0 for exact scenes.
        self.frames_r = torch.full((self.n, FRAME_DEPTH, n_all), 1.0,
                                   dtype=torch.float32, device=self.device)
        self.frames_v = torch.zeros_like(self.frames_r)
        # low channel rides the same latency ring, so it ages with the rays
        self.frames_l = torch.full((self.n, FRAME_DEPTH, n_all), 1.0,
                                   dtype=torch.float32, device=self.device)
        self.delay = torch.ones(self.n, dtype=torch.long, device=self.device)
        self.prev_rays = torch.full((self.n, n_all), 1.0,
                                    dtype=torch.float32, device=self.device)
        self.rays = torch.full_like(self.prev_rays, 1.0)
        self.valid = torch.zeros_like(self.rays)
        # 1.0 = "nothing low within 1.5 m", the correct boot state
        self.low = torch.full_like(self.rays, 1.0)
        # Whether the safety veto stripped forward motion on the last body
        # step. Not an observation - the robot does not tell the policy
        # either - but readable for logging and for tests.
        self.safety_blocked = torch.zeros(self.n, dtype=torch.bool,
                                          device=self.device)
        # Measured cloud noise, applied at each refresh. Tests set it to 0.
        self.ray_noise_std = S.RAY_NOISE_STD_M

        # Pose drift (plan K 4.1): the BELIEVED pose walks away from the true
        # one, as FAST-LIO's does. Observations and waypoint descent use the
        # believed pose; reward and collision always use the true one.
        self.drift_x, self.drift_y, self.drift_yaw = z(), z(), z()
        self.drift_rate_xy = z()
        self.drift_rate_yaw = z()

        # POSE LAG (2026-08-23). Drift alone made the believed pose noisy but
        # never LATE, and late is the half that makes a heading loop
        # overshoot. A ring of past true poses, delivered `pose_lag` body
        # steps behind. Yaw is stored as sin/cos so the ring can be averaged
        # or interpolated later without wrap bugs, and so a reset cannot
        # leave a discontinuity in it.
        d = S.POSE_LAG_DEPTH
        self.pose_ring_x = torch.zeros((self.n, d), dtype=torch.float32,
                                       device=self.device)
        self.pose_ring_y = torch.zeros_like(self.pose_ring_x)
        self.pose_ring_s = torch.zeros_like(self.pose_ring_x)
        self.pose_ring_c = torch.ones_like(self.pose_ring_x)
        self.pose_lag = torch.full((self.n,), S.POSE_LAG_STEPS_NOMINAL,
                                   dtype=torch.long, device=self.device)
        self._pose_head = 0
        # Tests and deterministic evaluation can zero this to get the old
        # exact-pose behaviour back; see set_pose_lag().
        self._pose_lag_enabled = True
        # What the policy reads between scans: the pose only arrives once per
        # scan (S.POSE_HOLD_STEPS), so it is held. 1 turns the hold off.
        self.pose_hold_steps = S.POSE_HOLD_STEPS
        self._hold_x = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self._hold_y = torch.zeros_like(self._hold_x)
        self._hold_s = torch.zeros_like(self._hold_x)
        self._hold_c = torch.ones_like(self._hold_x)

        # Yaw rate one body step ago, for the W_YAW_RATE smoothness term.
        # Body state, not action state: it must follow the ACHIEVED rate.
        self.prev_w = z()

        # PROPRIOCEPTION LAG (2026-08-23). obs 13/14 used to be the exact
        # instantaneous true velocities - the only two channels in the
        # whole vector with neither delay nor noise - while the robot
        # supplies an estimate that is late and low. See
        # S.VEL_LAG_STEPS_RANGE for the measurement.
        dv = S.VEL_LAG_DEPTH
        self.vel_ring_v = torch.zeros((self.n, dv), dtype=torch.float32,
                                      device=self.device)
        self.vel_ring_w = torch.zeros_like(self.vel_ring_v)
        self.vel_lag = torch.full((self.n,), S.VEL_LAG_STEPS_NOMINAL,
                                  dtype=torch.long, device=self.device)
        self.vel_obs_gain = torch.ones(self.n, dtype=torch.float32,
                                       device=self.device)
        self._vel_head = 0
        self._vel_lag_enabled = True

        self.settle = zl()
        self.steps = zl()
        # contact bookkeeping, see the W_CONTACT note
        self.contact = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.contact_steps = zl()
        # Systematic per-episode range-scale error, see S.RAND_RANGE_SCALE.
        self.range_scale = torch.ones(self.n, dtype=torch.float32,
                                      device=self.device)
        # "entered contact at least once THIS EPISODE" - what the curriculum
        # demotes on. The old demotion flag was entered-contact-on-the-final-
        # step, which is near-permanently False once contact stopped being
        # terminal, so mean_level was a one-way ratchet (aug20night 2.1).
        self.bumped = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.crossing = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.cross_sign = torch.ones(self.n, dtype=torch.float32,
                                     device=self.device)
        # Which bearing, in the ROBOT frame, the goal must sit at on
        # arrival. Per env so a future per-leg variant needs no observation
        # change; every env gets ARRIVAL_FACE_OFFSET_RAD today.
        self.face_offset = z()
        self.req_flag = z()
        self.reached = zl()

        # Both fields inflate by the circumradius. An audit blamed this for
        # `progress` reading exactly zero on 89% of steps and the fix was
        # tried here; measuring it afterwards showed 0.0% of those zeros came
        # from an infinite geodesic, so the diagnosis was wrong and this was
        # put back. The real cause was grid quantisation - see _lookup.
        self._rc = S.FOOTPRINT_RADIUS_M / self.res
        self._rc_plan = S.FOOTPRINT_RADIUS_M / self.plan_res
        # Rotating replan, grouped: every env replans every ~REPLAN_PERIOD_S,
        # but in a few LARGE batches rather than a sliver per step - the
        # wavefront cost is dominated by kernel launches, not tensor size,
        # so one call on 1/6th of the fleet every 16 steps is far cheaper
        # than 1/100th of it every step.
        self._replan_batch_steps = 16
        period_steps = S.REPLAN_PERIOD_S / S.CONTROL_DT
        self._replan_groups = max(1, int(round(period_steps
                                               / self._replan_batch_steps)))
        # Global step counter for the waypoint refresh cadence. Per-env
        # counters cannot drive it once environments reset at different
        # times, and the descent is batched over all envs anyway.
        self._tick = 0

    # ------------------------------------------------------------- planning

    # Max envs per wavefront call. The field is (E, n, n) float32 and the
    # solver holds several such tensors at once, so at 160 cells this caps
    # the working set near 0.5 GiB regardless of fleet size. A whole-fleet
    # reset of 4096 envs otherwise peaks over 3 GiB, which is most of a
    # 12 GiB card.
    FIELD_CHUNK = 512

    def _field(self, occ: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor
               ) -> torch.Tensor:
        """Geodesic REWARD field in 5 cm CELLS on ground truth, inflated.

        Crosses the sim/planner index convention by name. See world_gen.
        """
        out = []
        for i in range(0, occ.shape[0], self.FIELD_CHUNK):
            sl = slice(i, i + self.FIELD_CHUNK)
            blocked = self._inflate(occ[sl], self._rc)
            ix = torch.floor(gx[sl] / self.res).long().clamp(0, self.n_cells - 1)
            iy = torch.floor(gy[sl] / self.res).long().clamp(0, self.n_cells - 1)
            f = wavefront_torch(to_planner(blocked), ix, iy, check_every=32)
            out.append(from_planner(f))
        return out[0] if len(out) == 1 else torch.cat(out, dim=0)

    def _plan_field(self, idx: torch.Tensor) -> torch.Tensor:
        """The PLANNER field, from the policy's OWN accumulated grid (D2).

        10 cm cells (plan B.1). Built from what the robot has actually
        observed, so it is stale and wrong in exactly the ways the real
        stored map is - obstacles not yet seen are absent and the route
        goes through them; decayed phantoms linger. That delivers plan item
        L.4 for free, which is why D2 was decided. A goal unreachable on the
        OBSERVED map yields INF everywhere reachable, the descent stays at
        the robot, and the waypoint degenerates to "hold" - the L.4 stop-
        and-hold case.
        """
        h = self.plan_n
        gx_all = self.goals[idx, self.goal_i[idx], 0]
        gy_all = self.goals[idx, self.goal_i[idx], 1]
        out = []
        for i in range(0, idx.numel(), self.FIELD_CHUNK):
            sl = slice(i, i + self.FIELD_CHUNK)
            # the accumulated grid is in sensor [iy, ix] convention;
            # transpose into sim [ix, iy] first (to_sensor is its own inverse).
            # The planner routes on the grid's PLAN layer - the world_map
            # mirror that remembers the room - not on the fast-decaying
            # observation layer (chnages.md item 5): planning on the decaying
            # grid routed through walls it had already seen and snapped the
            # waypoint stream whenever one came back into view.
            occ5 = to_sensor(self.grid.plan_mask())[idx[sl]]
            k = occ5.shape[0]
            occ10 = occ5.view(k, h, 2, h, 2).any(-1).any(-2)
            blocked = self._inflate(occ10, self._rc_plan)
            ix = torch.floor(gx_all[sl] / self.plan_res).long().clamp(0, h - 1)
            iy = torch.floor(gy_all[sl] / self.plan_res).long().clamp(0, h - 1)
            # 200 sweeps cover a 14+ m route at 10 cm cells - far beyond the
            # descent's 8 m horizon. Cells further out stay INF, which the
            # descent treats as unreachable, i.e. hold; that is the right
            # degradation and it caps the cost of every replan.
            f = wavefront_torch(to_planner(blocked), ix, iy,
                                max_iters=200, check_every=32)
            out.append(from_planner(f))
        return out[0] if len(out) == 1 else torch.cat(out, dim=0)

    def _inflate(self, occ: torch.Tensor, rc: float) -> torch.Tensor:
        """Disc dilation by `rc` cells, batched, CLIPPED at the grid edge.

        torch.roll WRAPS - an obstacle at one edge would smear onto the
        opposite edge like a Pac-Man screen. That was benign only because
        the outer ring of every generated room is solid; it was a latent
        landmine (chnages.md item 8) and the numpy inflate() always clipped.
        """
        r = int(math.ceil(rc))
        b, h, w = occ.shape
        pad = torch.zeros((b, h + 2 * r, w + 2 * r), dtype=occ.dtype,
                          device=occ.device)
        pad[:, r:r + h, r:r + w] = occ
        out = occ.clone()
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy > rc * rc:
                    continue
                if dx == 0 and dy == 0:
                    continue
                out |= pad[:, r + dx:r + dx + h, r + dy:r + dy + w]
        return out

    def _lookup(self, field: torch.Tensor, x: torch.Tensor, y: torch.Tensor
                ) -> torch.Tensor:
        """Sample a distance field at a continuous position, BILINEARLY.

        Nearest-cell lookup made the progress reward a staircase. The tank
        covers 6.2 mm in a control step and a cell is 50 mm, so it read the
        SAME geodesic value for about eight steps running and `progress` came
        out exactly zero on 90.2% of them, then jumped by a whole cell on the
        ninth. Measured directly: 0.0% of those zeros were unreachable
        geodesics, 90.2% were the robot still sitting in the cell it was
        already in. The main learning signal was firing one step in eight.

        Interpolating makes it dense and per-step. The sum along a trajectory
        still telescopes to the same total, so this changes the variance of
        the signal, not its meaning.

        INF is contagious under interpolation - one unreachable corner would
        poison an otherwise fine sample - so a stencil containing any INF
        falls back to the nearest cell, which is the old behaviour.
        """
        b = torch.arange(self.n, device=self.device)
        # cell CENTRES sit at (i + 0.5) * res
        u = x / self.res - 0.5
        v = y / self.res - 0.5
        i0 = torch.floor(u).long()
        j0 = torch.floor(v).long()
        fx = (u - i0.float()).clamp(0.0, 1.0).unsqueeze(-1)
        fy = (v - j0.float()).clamp(0.0, 1.0).unsqueeze(-1)
        i0c = i0.clamp(0, self.n_cells - 1)
        j0c = j0.clamp(0, self.n_cells - 1)
        i1c = (i0 + 1).clamp(0, self.n_cells - 1)
        j1c = (j0 + 1).clamp(0, self.n_cells - 1)

        f00 = field[b, i0c, j0c]
        f10 = field[b, i1c, j0c]
        f01 = field[b, i0c, j1c]
        f11 = field[b, i1c, j1c]
        fx, fy = fx.squeeze(-1), fy.squeeze(-1)
        lerp = ((f00 * (1 - fx) + f10 * fx) * (1 - fy)
                + (f01 * (1 - fx) + f11 * fx) * fy)

        ok = (torch.isfinite(f00) & torch.isfinite(f10)
              & torch.isfinite(f01) & torch.isfinite(f11))
        nearest = field[b,
                        torch.floor(x / self.res).long().clamp(0, self.n_cells - 1),
                        torch.floor(y / self.res).long().clamp(0, self.n_cells - 1)]
        return torch.where(ok, lerp, nearest)

    def _descend_waypoints(self, field: torch.Tensor,
                           x: torch.Tensor, y: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Walk downhill on the PLAN grid, then STRING-PULL the result.

        The raw descent is octile: orthogonal steps cost 1, diagonals sqrt2,
        so "all diagonal then all straight" costs the same as the straight
        line and steepest descent always emits a dog-leg. Measured
        (chnages.md section 1): in a COMPLETELY EMPTY room the waypoint-1
        bearing error reached 35 deg - for any goal 10 to 80 deg off axis
        the policy was told to drive at exactly 45 deg. The tank was not
        driving badly; it was following bad directions perfectly.

        So the walk is now only a CANDIDATE source. After it, take the
        furthest point of the route - the goal included - whose straight
        line from the robot is clear on the inflated plan grid (a cell is
        clear iff its field value is finite), and place the lookaheads
        along that straight line, continuing along the raw route where a
        lookahead reaches past the shortcut point. In free space this
        collapses the dog-leg to the exact goal bearing; around a corner it
        cuts exactly as close as the inflated grid allows, which is the
        same clearance test the planner itself uses. The deployed
        wavefront.waypoints() applies the identical rule, so sim and robot
        see the same stream; tests/test_waypoint_bearing.py asserts both
        stay under 3 deg of bearing error in an empty room.

        Returns (waypoints (B, 2, 2), wp_final (B,)) - callers assign, so a
        reset-time replan can update ONLY its own envs instead of refreshing
        the whole fleet's waypoints at 50 Hz (chnages.md item 8).

        Batched: every environment steps together. The alternative, calling the
        numpy `waypoints()` per environment, is thousands of Python calls per
        control step.
        """
        res, nc = self.plan_res, self.plan_n
        b = torch.arange(self.n, device=self.device)
        cx = torch.floor(x / res).long().clamp(0, nc - 1)
        cy = torch.floor(y / res).long().clamp(0, nc - 1)

        out = torch.zeros((self.n, 2, 2), dtype=torch.float32,
                          device=self.device)
        got = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        cum = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        alive = torch.ones(self.n, dtype=torch.bool, device=self.device)
        # Arc length is measured from the ROBOT's true position, not from its
        # cell centre. Measuring from the cell centre makes the whole route
        # constant while the robot crosses a cell, then jump when it does -
        # which is the 0.136 m waypoint hop behind the zigzag. Starting the
        # polyline at the robot makes the sampled point move continuously.
        px, py = x.clone(), y.clone()

        # The walk is recorded so the string pull can pick candidates from
        # it. Slot `it` holds the position after iteration `it`; a slot
        # where the walk did not advance repeats the previous position with
        # poly_ok False and the previous cum, so interpolating across dead
        # slots still reads the right vertex.
        poly_x = torch.zeros((self.n, DESCENT_STEPS), dtype=torch.float32,
                             device=self.device)
        poly_y = torch.zeros_like(poly_x)
        poly_cum = torch.zeros_like(poly_x)
        poly_ok = torch.zeros((self.n, DESCENT_STEPS), dtype=torch.bool,
                              device=self.device)

        # All 8 neighbours in ONE gather per iteration. The per-neighbour
        # python loop was ~40 kernel launches per iteration, and on this
        # stack launches cost more than the arithmetic. min(dim=0) takes the
        # first minimum, matching the old first-wins neighbour order.
        nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        ndx = torch.tensor([d[0] for d in nbr], device=self.device).view(8, 1)
        ndy = torch.tensor([d[1] for d in nbr], device=self.device).view(8, 1)
        b8 = b.view(1, -1).expand(8, -1)

        for it in range(DESCENT_STEPS):
            nx = (cx.view(1, -1) + ndx).clamp(0, nc - 1)          # (8, B)
            ny = (cy.view(1, -1) + ndy).clamp(0, nc - 1)
            dv = field[b8, nx, ny]                                # (8, B)
            dmin, j = dv.min(dim=0)
            take = alive & (dmin < field[b, cx, cy])
            j = j.view(1, -1)
            bx = torch.where(take, nx.gather(0, j).squeeze(0), cx)
            by = torch.where(take, ny.gather(0, j).squeeze(0), cy)

            moved = (bx != cx) | (by != cy)
            cx, cy = bx, by
            alive = alive & moved

            # everything below is torch.where, NOT boolean-mask indexing:
            # a mask write does a hidden nonzero(), which is a GPU sync, and
            # at 2 lookaheads x 24 iterations those syncs alone were costing
            # a quarter of the whole training step. Same for the early-exit
            # alive.any() that used to live here: the fixed iteration count
            # is cheaper than 24 synchronisations.
            wx = (cx.float() + 0.5) * res
            wy = (cy.float() + 0.5) * res
            # step length along the POLYLINE from the previous sampled point,
            # which for the first iteration is the robot itself
            step_len = torch.hypot(wx - px, wy - py)
            prev_cum = cum
            cum = cum + torch.where(moved & alive, step_len,
                                    torch.zeros_like(cum))

            # INTERPOLATE onto the exact lookahead distance, exactly as the
            # deployed wavefront.waypoints() does. Snapping to the cell centre
            # instead made the waypoint HOP a mean 0.136 m on every 10 Hz
            # refresh - a 15.2 deg bearing swing at the 0.5 m lookahead - and
            # the policy faithfully chased it, which is the zigzag. It was
            # also a sim-to-real mismatch: the robot's planner interpolates.
            span = step_len.clamp(min=1e-9)
            for k, la in enumerate(LOOKAHEADS_M):
                hit = (~got[:, k]) & (cum >= la) & (moved & alive)
                f = ((la - prev_cum) / span).clamp(0.0, 1.0)
                out[:, k, 0] = torch.where(hit, px + f * (wx - px),
                                           out[:, k, 0])
                out[:, k, 1] = torch.where(hit, py + f * (wy - py),
                                           out[:, k, 1])
                got[:, k] |= hit

            keep = moved & alive
            px = torch.where(keep, wx, px)
            py = torch.where(keep, wy, py)
            poly_x[:, it] = px
            poly_y[:, it] = py
            poly_cum[:, it] = cum
            poly_ok[:, it] = keep

        # anything the route was too short for clamps to where it ended
        for k in range(2):
            miss = ~got[:, k]
            out[:, k, 0] = torch.where(miss, px, out[:, k, 0])
            out[:, k, 1] = torch.where(miss, py, out[:, k, 1])
        route_final = ~got[:, 1]

        # ---- the LINE-OF-SIGHT STRING PULL --------------------------------
        # Candidates are the walked points in route order, then the goal
        # LAST so it wins whenever it is directly visible. A cell is
        # traversable iff its field value is finite: the field was computed
        # on the inflated grid, and an unreachable-but-free pocket is always
        # fenced by blocked cells the segment must cross anyway.
        gx = self.goals[b, self.goal_i, 0]
        gy = self.goals[b, self.goal_i, 1]
        bad = ~torch.isfinite(field)

        cand_x = torch.cat([poly_x, gx.unsqueeze(1)], dim=1)       # (B, K)
        cand_y = torch.cat([poly_y, gy.unsqueeze(1)], dim=1)
        cand_ok = torch.cat(
            [poly_ok, torch.ones((self.n, 1), dtype=torch.bool,
                                 device=self.device)], dim=1)
        K = cand_x.shape[1]

        ts = (torch.arange(1, LOS_SAMPLES + 1, dtype=torch.float32,
                           device=self.device) / LOS_SAMPLES).view(1, 1, -1)
        sxs = x.view(-1, 1, 1) + (cand_x - x.view(-1, 1)).unsqueeze(-1) * ts
        sys_ = y.view(-1, 1, 1) + (cand_y - y.view(-1, 1)).unsqueeze(-1) * ts
        ixs = torch.floor(sxs / res).long().clamp(0, nc - 1)
        iys = torch.floor(sys_ / res).long().clamp(0, nc - 1)
        bK = b.view(-1, 1, 1).expand_as(ixs)
        clear = cand_ok & ~bad[bK, ixs, iys].any(dim=-1)           # (B, K)

        # furthest clear candidate; the goal (index K-1) outranks everything
        score = clear.long() * torch.arange(1, K + 1,
                                            device=self.device).view(1, K)
        best = score.argmax(dim=1)
        sx_b = cand_x.gather(1, best.unsqueeze(1)).squeeze(1)
        sy_b = cand_y.gather(1, best.unsqueeze(1)).squeeze(1)
        d_short = torch.hypot(sx_b - x, sy_b - y)
        # No clear candidate at all (robot inside an inflated cell, or a
        # degenerate zero-length segment): keep the raw descent output.
        has = clear.any(dim=1) & (d_short > 1e-6)
        goal_chosen = has & (best == (K - 1))

        cum_best = poly_cum.gather(
            1, best.clamp(max=DESCENT_STEPS - 1).unsqueeze(1)).squeeze(1)
        # composite route length: straight to the shortcut point, then the
        # rest of the raw walk (the goal candidate ends the route outright)
        total = torch.where(goal_chosen, d_short,
                            d_short + (cum - cum_best))
        ux = (sx_b - x) / d_short.clamp(min=1e-9)
        uy = (sy_b - y) / d_short.clamp(min=1e-9)

        idxK = torch.arange(DESCENT_STEPS, device=self.device).view(1, -1)
        for k, la in enumerate(LOOKAHEADS_M):
            # (a) the lookahead sits on the straight segment
            wx_s = x + ux * la
            wy_s = y + uy * la
            on_straight = d_short >= la

            # (b) past the shortcut point: continue along the raw walk from
            # the shortcut candidate, interpolating onto the exact arc
            # length, exactly as the pre-shortcut sampling did
            target = cum_best + (la - d_short)
            hitk = (poly_ok & (poly_cum >= target.unsqueeze(1))
                    & (idxK > best.unsqueeze(1)))
            any_cont = hitk.any(dim=1)
            j = hitk.int().argmax(dim=1)
            jm = (j - 1).clamp(min=0)
            x1 = poly_x.gather(1, j.unsqueeze(1)).squeeze(1)
            y1 = poly_y.gather(1, j.unsqueeze(1)).squeeze(1)
            x0 = poly_x.gather(1, jm.unsqueeze(1)).squeeze(1)
            y0 = poly_y.gather(1, jm.unsqueeze(1)).squeeze(1)
            c1 = poly_cum.gather(1, j.unsqueeze(1)).squeeze(1)
            c0 = poly_cum.gather(1, jm.unsqueeze(1)).squeeze(1)
            f = ((target - c0) / (c1 - c0).clamp(min=1e-9)).clamp(0.0, 1.0)
            wx_c = x0 + f * (x1 - x0)
            wy_c = y0 + f * (y1 - y0)
            # route exhausted before the lookahead: clamp to where it ended
            # (the goal when the goal was the shortcut)
            end_x = torch.where(goal_chosen, sx_b, px)
            end_y = torch.where(goal_chosen, sy_b, py)
            wx_c = torch.where(any_cont, wx_c, end_x)
            wy_c = torch.where(any_cont, wy_c, end_y)

            out[:, k, 0] = torch.where(
                has, torch.where(on_straight, wx_s, wx_c), out[:, k, 0])
            out[:, k, 1] = torch.where(
                has, torch.where(on_straight, wy_s, wy_c), out[:, k, 1])

        fin = torch.where(has, total <= LOOKAHEADS_M[1], route_final)
        return out, fin

    def _replan(self, idx: Optional[torch.Tensor] = None) -> None:
        """Recompute the fields for `idx` envs (all if None), then waypoints.

        The wavefront fields are the expensive part - hundreds of relaxation
        sweeps - so during training they are recomputed ONLY for the
        environments that actually reset or advanced a goal. Recomputing for
        everyone whenever anyone advances would run the full-batch wavefront
        nearly every step at 4096 envs. The waypoint descent is (B,)-cheap
        and always runs over the full batch.
        """
        if idx is None:
            idx = torch.arange(self.n, device=self.device)
        if idx.numel():
            gx = self.goals[idx, self.goal_i[idx], 0]
            gy = self.goals[idx, self.goal_i[idx], 1]
            self.geo[idx] = self._field(self.world.static[idx], gx, gy)
            self.plan[idx] = self._plan_field(idx)
        bx, by, _ = self.believed_pose()
        # Only the envs that replanned take fresh waypoints. Writing the
        # whole batch here made waypoints refresh at ~50 Hz during training
        # (something resets almost every step at 4096 envs) against 10 Hz on
        # the robot, so WAYPOINT_EVERY was never actually in force
        # (chnages.md item 8).
        wp, fin = self._descend_waypoints(self.plan, bx, by)
        self.wp[idx] = wp[idx]
        self.wp_final[idx] = fin[idx]

    # ---------------------------------------------------------------- reset

    def set_iteration(self, it: int) -> None:
        """Trainer hook: the bootstrap forward bonus decays on this."""
        self.iteration = int(it)

    def _draw_heading(self, idx: torch.Tensor) -> None:
        """Set the arrival-facing requirement for the CURRENT goal leg.

        REWRITTEN 2026-08-20 - see the ARRIVAL_FACE_OFFSET_RAD note above.
        The requirement is now "the goal must sit at face_offset in the
        robot frame when I stop", which for the default 0.0 means the FRONT
        of the tank faces the goal. It applies on EVERY leg
        (heading_task_frac 1.0), not the 30% it used to.

        The old version drew a random ABSOLUTE world yaw here and stored it.
        That was unreadable to the policy, which has no absolute-yaw input:
        measured 35% irreducible noise on the arrival reward. Nothing is
        drawn at random any more - the requirement is derived live from the
        goal bearing by _heading_error(), so it cannot go stale as the tank
        moves and it cannot disagree with what the observation shows.

        Still called at reset and on every goal advance, because
        heading_task_frac and face_offset are per env and a future variant
        may want them to differ per leg.
        """
        k = idx.numel()
        need = torch.rand(k, device=self.device) < self.heading_task_frac
        self.req_flag[idx] = need.float()
        self.face_offset[idx] = ARRIVAL_FACE_OFFSET_RAD

    def _heading_error(self, x: torch.Tensor, y: torch.Tensor,
                       yaw: torch.Tensor) -> torch.Tensor:
        """Radians still to turn to satisfy the arrival facing, robot frame.

        Zero means the goal already sits at face_offset, which is what the
        bonus pays full weight for. ONE definition, used by both the reward
        (true pose) and the observation (believed pose), so the two can
        never drift apart - that split is what the old absolute-yaw version
        got wrong.
        """
        b = torch.arange(self.n, device=self.device)
        dx = self.goals[b, self.goal_i, 0] - x
        dy = self.goals[b, self.goal_i, 1] - y
        # atan2(0, 0) is 0 and would silently read as "already facing it".
        # Arrival needs dist < 0.25 m and a near stop, so the tank is never
        # legitimately AT the goal centre, but a reset can put it there.
        degenerate = (dx * dx + dy * dy) < 1e-12
        bear = torch.atan2(dy, dx) - yaw
        err = bear - self.face_offset
        err = torch.atan2(torch.sin(err), torch.cos(err))
        return torch.where(degenerate, torch.zeros_like(err), err)

    def reset_idx(self, idx: torch.Tensor,
                  level: Optional[torch.Tensor] = None) -> None:
        if idx.numel() == 0:
            return
        if level is not None:
            self.level[idx] = level.to(self.level.dtype)

        self.world.generate_idx(idx, self.level[idx])
        self.grid.reset_idx(idx)

        # SWEPT_RADIUS_M, not FOOTPRINT_RADIUS_M: with the chassis offset
        # from the rotation centre the trailing corner sweeps 0.2080 m, so
        # spawning against the old 0.1797 m bound could drop the tank
        # somewhere it cannot turn without immediately entering contact.
        sx, sy, ok = self.world.sample_free(idx, S.SWEPT_RADIUS_M + 0.05)
        yaw = (torch.rand(idx.numel(), device=self.device) - 0.5) * 2 * math.pi
        self.dyn.reset_idx(idx, x=sx, y=sy, yaw=yaw)

        # per-env goal count: 3 to 5 goals make a route (plan L.5)
        kk = torch.randint(3, MAX_GOALS + 1, (idx.numel(),),
                           device=self.device)
        self.goal_i[idx] = 0
        for g in range(MAX_GOALS):
            gxs, gys, _ = self.world.sample_free(idx, S.SWEPT_RADIUS_M + 0.05)
            self.goals[idx, g, 0] = gxs
            self.goals[idx, g, 1] = gys

        # ROUTE BUDGET. Trim the goal count so the route is actually
        # completable inside the episode. Run 1 drew 3-5 goals with no regard
        # for the clock and produced routes a perfect driver could finish only
        # 34% of the time; the policy then spent most of every episode in a
        # state where arriving was impossible, so "hurry" and "stop cleanly"
        # were never both available. See tank_spec_sim EPISODE BUDGET.
        px, py = self.dyn.x[idx].clone(), self.dyn.y[idx].clone()
        run = torch.zeros(idx.numel(), dtype=torch.float32, device=self.device)
        need = torch.zeros((idx.numel(), MAX_GOALS), dtype=torch.float32,
                           device=self.device)
        for g in range(MAX_GOALS):
            gx, gy = self.goals[idx, g, 0], self.goals[idx, g, 1]
            run = run + torch.hypot(gx - px, gy - py)
            # seconds to drive the route this far, plus per-goal stop overhead
            need[:, g] = (run * S.PATH_RATIO_EST / S.V_MAX
                          + (g + 1) * S.GOAL_OVERHEAD_S)
            px, py = gx, gy
        budget = self.episode_steps * S.CONTROL_DT * S.ROUTE_TIME_FRAC
        n_fit = (need <= budget).long().sum(dim=1).clamp(min=1)
        self.n_goals[idx] = torch.minimum(kk, n_fit)

        self._draw_heading(idx)

        self.settle[idx] = 0
        self.steps[idx] = 0
        self.reached[idx] = 0
        self.contact[idx] = False
        self.contact_steps[idx] = 0
        self.range_scale[idx] = (torch.rand(idx.numel(), device=self.device)
                                 * (S.RAND_RANGE_SCALE[1] - S.RAND_RANGE_SCALE[0])
                                 + S.RAND_RANGE_SCALE[0])
        self.bumped[idx] = False
        self.crossing[idx] = False
        self.cross_sign[idx] = torch.where(
            torch.rand(idx.numel(), device=self.device) < 0.5,
            -torch.ones(idx.numel(), device=self.device),
            torch.ones(idx.numel(), device=self.device))
        self.prev_action[idx] = 0.0
        self.prev_w[idx] = 0.0
        self.wp_paid[idx] = False

        # -- the gimbal, and its clock ------------------------------------
        # The tick restarts and the PHASE is redrawn over one CRUISE period.
        # A fleet that all started at phase 0 would give the policy a
        # correlation between episode time and camera bearing that the robot,
        # which boots at whatever point of the sweep its wall clock is at,
        # does not have.
        self.gimbal_tick[idx] = 0
        self.gimbal_stalled[idx] = False
        self.gimbal_tight[idx] = False
        self.stall_best[idx] = float("inf")
        self.stall_since[idx] = 0
        if S.GIMBAL_ENABLED:
            self.gimbal_phase[idx] = (
                torch.rand(idx.numel(), dtype=torch.float64,
                           device=self.device) * float(_sweep_period_s(GS.SweepRegime.CRUISE)))
            # START WHERE THE SWEEP IS, not at (0, 0). Booting every episode
            # with the camera dead ahead and level would spend the first
            # second of every episode slewing to the trajectory, which is a
            # transient the robot does not have and which the policy would
            # learn to sit through. Both phases start here, so phase B
            # inherits phase A's initial-state distribution and the warm
            # start is not asked to cross one.
            pan0, tilt0 = GS.sweep_angles(self._gimbal_time()[idx],
                                          self._gimbal_regime()[idx])
            self.gimbal_pan[idx] = pan0.to(torch.float32)
            self.gimbal_tilt[idx] = tilt0.to(torch.float32)
            self.gimbal_pan_rate[idx] = 0.0
            self.gimbal_tilt_rate[idx] = 0.0
            # Per episode, like every other lag in this file. Primed AFTER
            # the angles are set, or the ring carries the previous episode.
            if self._gimbal_lag_enabled:
                lo, hi = S.GIMBAL_CMD_LAG_STEPS_RANGE
                self.gimbal_cmd_lag[idx] = torch.randint(
                    int(lo), int(hi) + 1, (idx.numel(),),
                    device=self.device, dtype=torch.long)
                lo, hi = S.GIMBAL_OBS_LAG_STEPS_RANGE
                self.gimbal_obs_lag[idx] = torch.randint(
                    int(lo), int(hi) + 1, (idx.numel(),),
                    device=self.device, dtype=torch.long)
            else:
                self.gimbal_cmd_lag[idx] = 0
                self.gimbal_obs_lag[idx] = 0
            self.prime_gimbal_rings(idx)

        # latency and pose drift, rolled per episode (plan D 3.4, K 4.1, M)
        ms = (torch.rand(idx.numel(), device=self.device)
              * (S.LATENCY_MS_RANGE[1] - S.LATENCY_MS_RANGE[0])
              + S.LATENCY_MS_RANGE[0])
        self.delay[idx] = torch.round(ms / S.LATENCY_FRAME_MS).long().clamp(
            1, FRAME_DEPTH - 2)
        self.drift_x[idx] = 0.0
        self.drift_y[idx] = 0.0
        self.drift_yaw[idx] = 0.0
        if self.grid.view_model:
            k_ = idx.numel()
            nose = (torch.rand(k_, device=self.device)
                    * (S.RAND_LEAN_NOSE_DEG[1] - S.RAND_LEAN_NOSE_DEG[0])
                    + S.RAND_LEAN_NOSE_DEG[0])
            side = (torch.rand(k_, device=self.device)
                    * (S.RAND_LEAN_SIDE_DEG[1] - S.RAND_LEAN_SIDE_DEG[0])
                    + S.RAND_LEAN_SIDE_DEG[0])
            self.grid.set_lean(idx, nose, side)
        self.prime_pose_ring(idx)
        self.prime_vel_ring(idx)
        if self._vel_lag_enabled:
            lo, hi = S.VEL_LAG_STEPS_RANGE
            self.vel_lag[idx] = torch.randint(
                lo, hi + 1, (idx.numel(),), device=self.device)
            g0, g1 = S.RAND_VEL_OBS_GAIN
            self.vel_obs_gain[idx] = (torch.rand(idx.numel(),
                                                 device=self.device)
                                      * (g1 - g0) + g0)
        else:
            self.vel_lag[idx] = 0
            self.vel_obs_gain[idx] = 1.0
        if self._pose_lag_enabled:
            lo, hi = S.POSE_LAG_STEPS_RANGE
            self.pose_lag[idx] = torch.randint(
                lo, hi + 1, (idx.numel(),), device=self.device)
        else:
            self.pose_lag[idx] = 0
        self.drift_rate_xy[idx] = (torch.rand(idx.numel(), device=self.device)
                                   * S.RAND_POSE_DRIFT_XY)
        self.drift_rate_yaw[idx] = (torch.rand(idx.numel(), device=self.device)
                                    * S.RAND_POSE_DRIFT_YAW)

        # THE BOOT MAP (D2): the grid is seeded from world.map - the STORED
        # map, which lies at curriculum levels 6-7 - never from truth. Live
        # sensing then corrects it against reality, exactly as deployment
        # reconciles a stale stored map with fresh scans.
        #
        # COLD_START_FRAC IS 1.0 SINCE 2026-08-20, so in practice every
        # episode takes the cold branch: a few scans from the start pose and
        # nothing else. The boot-pivot branch below is kept live and tested
        # because it is the same code path that would seed the grid from a
        # pre-scanned room - see the COLD_START_FRAC note in tank_spec_sim.
        cold = (torch.rand(idx.numel(), device=self.device)
                < S.COLD_START_FRAC)
        warm_mask = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        cold_mask = torch.zeros_like(warm_mask)
        warm_mask[idx[~cold]] = True
        cold_mask[idx[cold]] = True
        boot = to_sensor(self.world.map)
        if bool(warm_mask.any()):
            self.grid.prefill(boot, self.dyn.x, self.dyn.y, self.dyn.yaw,
                              pivot=True, env_mask=warm_mask)
        if bool(cold_mask.any()):
            # 5 scans, not 3: with OCCUPIED_AT 3.0 and the seen-decay, 3
            # consecutive scans reach 2.94 - just UNDER the threshold - and
            # a cold boot would start with an entirely unconfirmed forward
            # view. 5 reaches 4.8 and reproduces the measured forward
            # coverage with the obstacles actually confirmed.
            self.grid.prefill(boot, self.dyn.x, self.dyn.y, self.dyn.yaw,
                              scans=5, env_mask=cold_mask)

        self._replan(idx)
        # Seed progress and the frame stack for the RESET envs only. A full
        # overwrite here would silently zero every other env's progress
        # reward and collapse its frame stack on every incremental reset.
        self.prev_geo[idx] = (self._lookup(self.geo, self.dyn.x, self.dyn.y)
                              * self.res)[idx]
        if self.cam is not None:
            # Redraw the camera and PRIME its pose ring, for the reason
            # `prime_pose_ring` gives here and `camera_sim.reset_idx` gives
            # there: A TELEPORT IS NOT A LAG. Without it a freshly reset env
            # spends its first `lag_steps` folds painting the new room from
            # the OLD room's pose, which reads as a catastrophic localisation
            # failure the robot never has.
            #
            # NOT FOLDED HERE, deliberately. The LiDAR gets a 5-scan prefill
            # because a real boot does sweep before it drives; a camera
            # switched on has seen nothing, so the low block correctly reads
            # 1.0 ("nothing low in range") at step 1 and fills in as the
            # gimbal sweeps. That is also exactly what the channel reads with
            # the camera off, so the boot state does not move with the flag.
            # FULL-FLEET tensors, never pre-sliced to idx: camera_sim's
            # `_take` slices them itself and raises if handed short ones,
            # because a pre-sliced pose silently primes the ring from the
            # wrong envs.
            self.cam.reset_idx(idx, self.dyn.x, self.dyn.y, self.dyn.yaw,
                               self.gimbal_pan, self.gimbal_tilt)
        self._sense(env_mask=(warm_mask | cold_mask))
        # Seed the LOOKING potential for the RESET envs only. Without this
        # the first step of every episode would read Phi_before = 0 against a
        # Phi_after of minus several thousand cells and pay one enormous
        # spurious penalty - the potential must start at the value the state
        # actually has, or the telescoping the whole term rests on is broken
        # at exactly the step it resets.
        if self.cam is not None:
            self.prev_unseen[idx] = self._unseen_count()[idx]

    # --------------------------------------------------------------- sensing

    def believed_pose(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pose the robot THINKS it has: a LATE true pose, plus drift.

        Observations and waypoint descent use this; reward, collision and
        the sensor's physical origin use the true pose.

        The lag is the important half and it is new. FAST-LIO's estimate
        runs about 300 ms behind the chassis (S.POSE_LAG_STEPS_RANGE), and a
        heading estimate that old under-reads a turn by `w * lag` - 34 deg
        at W_MAX against a 300 ms lag. Without it the policy learns a
        tighter heading loop than the robot can run, and closing a loop that
        tight on a delayed measurement is what oscillates.
        """
        # Disabled bypasses the ring entirely rather than reading it at
        # lag 0. Reading at lag 0 still returns the last PUSH, so a test
        # that writes the pose directly and reads the observation without
        # stepping would silently get the previous value - which is a
        # footgun, and the kind that reads as a scene bug.
        if not self._pose_lag_enabled:
            return (self.dyn.x + self.drift_x,
                    self.dyn.y + self.drift_y,
                    self.dyn.yaw + self.drift_yaw)
        yaw = torch.atan2(self._hold_s, self._hold_c)
        return (self._hold_x + self.drift_x,
                self._hold_y + self.drift_y,
                yaw + self.drift_yaw)

    def believed_vel(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The body velocities the robot THINKS it has, for obs 13/14.

        Late, because that is what an encoder-derived estimate is, and read off
        the MOTOR side: through track slack the encoders report speed while the
        body has not moved (MID360_PLAN 8.14). Reward, collision and the
        dynamics always use the true `dyn.v` / `dyn.w`.
        """
        if not self._vel_lag_enabled:
            return self.dyn.v, self.dyn.w        # bypass, do not read a ring
        b = torch.arange(self.n, device=self.device)
        i = (self._vel_head - self.vel_lag) % S.VEL_LAG_DEPTH
        return (self.vel_ring_v[b, i] * self.vel_obs_gain,
                self.vel_ring_w[b, i] * self.vel_obs_gain)

    def set_vel_lag(self, enabled: bool) -> None:
        """Turn the proprioception delay and gain error off, for tests and
        for any before/after against the pre-2026-08-23 behaviour."""
        self._vel_lag_enabled = bool(enabled)
        # As with set_pose_lag: re-enabling restores the nominal rather than
        # leaving the zeros behind.
        self.vel_lag[:] = (S.VEL_LAG_STEPS_NOMINAL if enabled else 0)
        if not enabled:
            self.vel_obs_gain[:] = 1.0

    def _push_vel(self) -> None:
        """Record the TRUE body velocities into the lag ring."""
        self._vel_head = (self._vel_head + 1) % S.VEL_LAG_DEPTH
        h = self._vel_head
        self.vel_ring_v[:, h] = self.dyn.enc_v
        self.vel_ring_w[:, h] = self.dyn.enc_w

    def prime_vel_ring(self, idx: Optional[torch.Tensor] = None) -> None:
        """Flood the velocity ring with the current true velocities."""
        if idx is None:
            idx = torch.arange(self.n, device=self.device)
        if idx.numel() == 0:
            return
        self.vel_ring_v[idx] = self.dyn.enc_v[idx].unsqueeze(1)
        self.vel_ring_w[idx] = self.dyn.enc_w[idx].unsqueeze(1)

    def prime_pose_ring(self, idx: Optional[torch.Tensor] = None) -> None:
        """Flood the pose lag ring with the CURRENT true pose.

        Call after any teleport. Without it a reset env spends its first
        `pose_lag` steps believing it is still wherever it was before the
        teleport, which is not a lag - it is a different room, and it would
        read as a catastrophic localisation failure the robot never has.
        """
        if idx is None:
            idx = torch.arange(self.n, device=self.device)
        if idx.numel() == 0:
            return
        self.pose_ring_x[idx] = self.dyn.x[idx].unsqueeze(1)
        self.pose_ring_y[idx] = self.dyn.y[idx].unsqueeze(1)
        self.pose_ring_s[idx] = torch.sin(self.dyn.yaw[idx]).unsqueeze(1)
        self.pose_ring_c[idx] = torch.cos(self.dyn.yaw[idx]).unsqueeze(1)
        self._hold_x[idx] = self.dyn.x[idx]
        self._hold_y[idx] = self.dyn.y[idx]
        self._hold_s[idx] = torch.sin(self.dyn.yaw[idx])
        self._hold_c[idx] = torch.cos(self.dyn.yaw[idx])

    def prime_gimbal_rings(self, idx: Optional[torch.Tensor] = None) -> None:
        """Flood both gimbal rings with the CURRENT angles and zero rates.

        Same reasoning as `prime_pose_ring`: a reset env must not spend its
        first few steps acting on the previous episode's camera target or
        reporting the previous episode's camera angle. That is not a lag, it
        is a different scene, and no robot has it.
        """
        if idx is None:
            idx = torch.arange(self.n, device=self.device)
        if idx.numel() == 0:
            return
        self.gcmd_ring_p[idx] = self.gimbal_pan[idx].unsqueeze(1)
        self.gcmd_ring_t[idx] = self.gimbal_tilt[idx].unsqueeze(1)
        self.gobs_ring_p[idx] = self.gimbal_pan[idx].unsqueeze(1)
        self.gobs_ring_t[idx] = self.gimbal_tilt[idx].unsqueeze(1)
        self.gobs_ring_pr[idx] = 0.0
        self.gobs_ring_tr[idx] = 0.0

    def believed_gimbal(self):
        """Where the policy THINKS the camera is pointing, for the obs tail.

        Late by `gimbal_obs_lag` body steps, because on the robot this is the
        last frame the driver received and the board reports every 0.0557 s.
        `tank_runtime_v3.push_gimbal` is explicit that this path "must be a
        measurement" - CLAUDE.md 17.3 is what happens when it is a model of
        the command instead. The REWARD and the camera's own ray casting use
        the true angles; only the observation is late.
        """
        if not self._gimbal_lag_enabled:
            return (self.gimbal_pan, self.gimbal_tilt,
                    self.gimbal_pan_rate, self.gimbal_tilt_rate)
        b = torch.arange(self.n, device=self.device)
        i = (self._gobs_head - self.gimbal_obs_lag) % S.GIMBAL_OBS_LAG_DEPTH
        return (self.gobs_ring_p[b, i], self.gobs_ring_t[b, i],
                self.gobs_ring_pr[b, i], self.gobs_ring_tr[b, i])

    def set_nominal(self) -> None:
        """Pin the TASK-level randomisation to its measured centre, and the
        dynamics with it. For deterministic grading (`play_v2 --nominal`).

        This pins the two observation delays to their NOMINAL values rather
        than switching them off. They are real properties of the robot, not
        noise: grading with them off would grade a machine that does not
        exist, and would flatter any policy that had learned to lead them.
        `set_pose_lag(False)` / `set_vel_lag(False)` are the switches, and
        they are for tests that need an exact scene.
        """
        self.pose_lag[:] = S.POSE_LAG_STEPS_NOMINAL
        self.vel_lag[:] = S.VEL_LAG_STEPS_NOMINAL
        self.grid.lean_k[:] = 1.0
        # The gimbal delays are real properties of the servo and the serial
        # link, not noise, so nominal grading PINS them rather than removing
        # them - same rule as the two above.
        self.gimbal_cmd_lag[:] = S.GIMBAL_CMD_LAG_STEPS_NOMINAL
        self.gimbal_obs_lag[:] = S.GIMBAL_OBS_LAG_STEPS_NOMINAL
        self.vel_obs_gain[:] = 1.0
        self.dyn.set_nominal()

    def set_pose_lag(self, enabled: bool) -> None:
        """Turn the pose transport delay on or off for every environment.

        Off means `believed_pose()` reads the current true pose again, which
        is what the scene-exact tests and any before/after comparison
        against the pre-2026-08-23 behaviour need. The drift walk is
        unaffected either way.
        """
        self._pose_lag_enabled = bool(enabled)
        # Re-enabling restores the NOMINAL lag rather than leaving the zeros
        # the disable wrote. Otherwise a task could sit "enabled" with a lag
        # of zero until its next reset, which is a state that reads as the
        # model being off while every check says it is on.
        self.pose_lag[:] = (S.POSE_LAG_STEPS_NOMINAL if enabled else 0)

    def set_gimbal_lag(self, enabled: bool) -> None:
        """Turn BOTH gimbal transport delays on or off, every environment.

        Off means the servo acts on the target computed this step and the
        observation carries the angle that step produced - the pre-2026-09-07
        behaviour, which every exact-geometry test needs and which no robot
        has. Same shape as `set_pose_lag`, including restoring the NOMINAL
        lag on re-enable rather than leaving the zeros the disable wrote.
        """
        self._gimbal_lag_enabled = bool(enabled)
        self.gimbal_cmd_lag[:] = (S.GIMBAL_CMD_LAG_STEPS_NOMINAL
                                  if enabled else 0)
        self.gimbal_obs_lag[:] = (S.GIMBAL_OBS_LAG_STEPS_NOMINAL
                                  if enabled else 0)

    def _push_pose(self) -> None:
        """Record the current TRUE pose into the lag ring. Called once per
        body step, before the observation is built."""
        self._pose_head = (self._pose_head + 1) % S.POSE_LAG_DEPTH
        h = self._pose_head
        self.pose_ring_x[:, h] = self.dyn.x
        self.pose_ring_y[:, h] = self.dyn.y
        self.pose_ring_s[:, h] = torch.sin(self.dyn.yaw)
        self.pose_ring_c[:, h] = torch.cos(self.dyn.yaw)
        if self._tick % self.pose_hold_steps == 0:
            b = torch.arange(self.n, device=self.device)
            i = (h - self.pose_lag) % S.POSE_LAG_DEPTH
            self._hold_x = self.pose_ring_x[b, i]
            self._hold_y = self.pose_ring_y[b, i]
            self._hold_s = self.pose_ring_s[b, i]
            self._hold_c = self.pose_ring_c[b, i]

    # ----------------------------------------------------------- gimbal

    def _gimbal_time(self) -> torch.Tensor:
        """Sweep time per env, seconds, FLOAT64 - see gimbal_tick's note."""
        return (self.gimbal_tick.to(torch.float64) * S.CONTROL_DT
                + self.gimbal_phase)

    def _gimbal_regime(self) -> torch.Tensor:
        """CRUISE or SCAN per env, from `gimbal.regime_for`.

        TWO CONDITIONS, and the sim has to switch on BOTH of them or the
        robot runs a trajectory training never showed the policy. `stalled`
        is the wedge `stall_watch` owns; `tight` is clutter close enough to
        want full coverage, latched per env in `gimbal_tight`.
        """
        return torch.where(self.gimbal_stalled | self.gimbal_tight,
                           torch.full_like(self.gimbal_tick, _REGIME_STALLED),
                           torch.full_like(self.gimbal_tick, _REGIME_DRIVING))

    def _update_tight(self) -> None:
        """Refresh the latched `tight` flag from the observation's own rays.

        OFF THE OBSERVATION, not off privileged state: `self.rays` and
        `self.valid` are the arrays that go straight into the fan block, so
        this counts exactly what `tank_runtime_v3` counts on the robot. A
        version reading true clearances would be a second definition of
        "tight" that only the simulator could compute.

        Called once per body step beside `_update_stall`, so the two
        conditions have the same 20 ms of latency against the regime.
        """
        n = GS.close_ray_count(self.rays, self.valid)
        self.gimbal_tight = GS.tight_for(n, self.gimbal_tight)

    def _update_stall(self, geo: torch.Tensor) -> None:
        """`stall_watch.StallWatch.update`, batched, on the true geodesic.

        Its rule exactly: the best geodesic seen this leg, and a stall when
        it has not fallen by STALL_PROGRESS_M within STALL_WINDOW_S. The
        `wants_to_move` gate is implicit here and correctly so - the task
        always has a current goal it has not reached, and stall_watch's own
        note says a route that keeps disappearing IS the stall rather than an
        excuse for one, so gating on commanded motion would blind it to the
        exact case it exists for.

        Read by the gimbal on the NEXT body step, which is 20 ms of lag
        against an 8 s window. That ordering is deliberate: the geodesic is
        already computed here for `progress`, and computing it twice a step
        to save 20 ms of regime latency would be a real cost for no effect.
        """
        better = torch.isfinite(geo) & (geo <= self.stall_best
                                        - STALL_PROGRESS_M)
        self.stall_best = torch.where(better, geo, self.stall_best)
        self.stall_since = torch.where(better,
                                       torch.zeros_like(self.stall_since),
                                       self.stall_since + 1)
        self.gimbal_stalled = (self.stall_since.to(torch.float32)
                               * S.CONTROL_DT) >= STALL_WINDOW_S

    def _camera_modelled(self) -> torch.Tensor:
        """Envs whose camera tilt the sensor model is DEFINED over.

        THE TWO MODULES DISAGREE ABOUT RANGE, and this is where they are
        reconciled rather than in either of them. `gimbal.TILT_MIN_DEG` is
        -65 (65 deg UP) at the placeholder limits, while
        `camera_sim.horizon_visible` works in the tangent domain and RAISES
        at `|tilt| + vfov_half >= 90 deg` - its own comment budgets for
        "50 + 29.25 = 79.25 deg at the steepest tilt this camera is pointed
        at". The scripted sweep only ever asks for 5 to 20 deg DOWN, so this
        cannot fire in phase A; a policy aiming the tilt in phase B can drive
        it to the up stop, and then 65 + 1 + 29.25 = 95.25 deg exceeds the
        model.

        THE PREDICATE IS THE CAMERA'S OWN, evaluated on the LAGGED tilt the
        fold will actually use and on that env's own per-episode `tilt_bias`
        and `vfov_half` draws, so no new constant is introduced and a
        randomised wide FOV cannot slip past it.

        MASKING OUT IS THE CONSERVATIVE DIRECTION AND IT COSTS NOTHING
        MEASURABLE. camera_sim's house rule is "every judgement call is made
        toward BLINDNESS". A camera tilted steeply UP sees no floor: at 55
        deg up, inside the modelled band, the FOV test needs
        slope >= -tan(tilt + phi) = +0.487 while every floor cell has
        slope = (0 - 0.4064) / t < 0, so the fold already returns zero low
        hits there. The mask therefore switches between "sees nothing" and
        "sees nothing" and introduces no discontinuity in the observation -
        measured in test group 18, which sweeps the tilt across the boundary
        and asserts the low block does not step.
        """
        _x, _y, _yaw, _pan, tilt_r = self.cam.lagged_pose()
        theta = (tilt_r + self.cam.tilt_bias).abs()
        return (theta + self.cam.vfov_half) < (0.5 * math.pi - 1e-5)

    def _unseen_count(self) -> torch.Tensor:
        """Cells within the camera's reach it has NOT yet observed. -Phi."""
        return self.grid.cam_unobserved_count(
            self.dyn.x, self.dyn.y,
            CAM.CAM_POTENTIAL_RADIUS_M, CAM.CAM_POTENTIAL_STRIDE)

    def _gimbal_step(self, a: torch.Tensor) -> None:
        """Advance the gimbal one body step, then let the camera look.

        The two phases differ in ONE line - where the target comes from -
        and everything after it is identical, which is what makes phase B a
        plain `--resume_ckpt` from phase A rather than a new task.

        PHASE A  the target is `gimbal.sweep_angles(t, regime)`, the scripted
                 sweep both sides import. Actions 2 and 3 are not read at
                 all, so two different values give a byte-identical
                 trajectory (test group 16).
        PHASE B  the target is `gimbal.action_to_target(state, a2, a3)`, a
                 RATE command integrated over one policy period. Not a
                 position command: a policy trained to teleport its camera
                 deploys onto a servo that cannot, which is section 22 with
                 a new sensor attached.

        `step_towards` then rate-limits and clamps, and returns the ACHIEVED
        rates - the motion that actually happened, never the rate asked for.
        CLAUDE.md 17.3 is what that guards against.
        """
        if not S.GIMBAL_ENABLED:
            return
        pan, tilt = self.gimbal_pan, self.gimbal_tilt
        if S.GIMBAL_POLICY_AIMS:
            tgt_p, tgt_t = GS.action_to_target(pan, tilt,
                                               a[:, N_DRIVE_ACT],
                                               a[:, N_DRIVE_ACT + 1])
        else:
            sp, st = GS.sweep_angles(self._gimbal_time(),
                                     self._gimbal_regime())
            tgt_p, tgt_t = sp.to(pan.dtype), st.to(tilt.dtype)
        # ACTUATION LAG. The servo acts on the target issued
        # `gimbal_cmd_lag` body steps ago, not the one computed this step.
        # Measured 0.168-0.180 s to first motion on the real gimbal, against
        # a simulator that moved on the same step for ever.
        self._gcmd_head = (self._gcmd_head + 1) % S.GIMBAL_CMD_LAG_DEPTH
        self.gcmd_ring_p[:, self._gcmd_head] = tgt_p
        self.gcmd_ring_t[:, self._gcmd_head] = tgt_t
        if self._gimbal_lag_enabled:
            _b = torch.arange(self.n, device=self.device)
            _i = ((self._gcmd_head - self.gimbal_cmd_lag)
                  % S.GIMBAL_CMD_LAG_DEPTH)
            tgt_p = self.gcmd_ring_p[_b, _i]
            tgt_t = self.gcmd_ring_t[_b, _i]

        (self.gimbal_pan, self.gimbal_tilt,
         self.gimbal_pan_rate, self.gimbal_tilt_rate) = GS.step_towards(
            pan, tilt, tgt_p, tgt_t, S.CONTROL_DT)
        self.gimbal_tick += 1

        # OBSERVATION LAG. Record what the servo ACTUALLY did this step; the
        # observation reads it back `gimbal_obs_lag` steps later. Pushed here
        # rather than in `observations` so the ring advances once per BODY
        # step - that is the unit the feedback period was measured in, and it
        # is the same rule the camera pose ring follows below.
        self._gobs_head = (self._gobs_head + 1) % S.GIMBAL_OBS_LAG_DEPTH
        self.gobs_ring_p[:, self._gobs_head] = self.gimbal_pan
        self.gobs_ring_t[:, self._gobs_head] = self.gimbal_tilt
        self.gobs_ring_pr[:, self._gobs_head] = self.gimbal_pan_rate
        self.gobs_ring_tr[:, self._gobs_head] = self.gimbal_tilt_rate

        # The camera records where it is pointing EVERY body step, whatever
        # the fold cadence, because its lag ring is indexed in body steps -
        # that is the unit the 100-400 ms lag was measured in.
        self.cam.push_pose(self.dyn.x, self.dyn.y, self.dyn.yaw,
                           self.gimbal_pan, self.gimbal_tilt)
        if self._tick % CAM.CAM_FOLD_DECIM == 0:
            # BEFORE `_refresh`, so a fold that lands on the same tick as a
            # ray refresh reaches `low_rays` this step rather than next.
            # `to_sensor` because world_gen indexes [ix, iy] and every grid
            # in sim_grid indexes [iy, ix] - the mismatch world_gen's GRID
            # CONVENTION block names, which has cost a real bug before.
            self.cam.fold(self.grid, to_sensor(self.world.height),
                          self.world.band_lo,
                          env_mask=self._camera_modelled())

    def _scan(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """March the accumulated grid into a fresh (rays, valid) frame, with
        the measured cloud noise on actual returns. All frames are N_ALL
        wide: the sensor_fan table, fan block then rear block."""
        r, v = self.grid.rays(self.dyn.x, self.dyn.y, self.dyn.yaw,
                              self._angles)
        # The L2 reads LONG (S.RAND_RANGE_SCALE). Applied to the raw metres,
        # so it is a SYSTEMATIC per-episode stretch, distinct from the
        # per-sample cloud noise added below. A ray that hit nothing is
        # already at max range and simply re-clips.
        rs = self.range_scale.unsqueeze(1)
        r = (r * rs / S.RAY_MAX_M).clamp(0.0, 1.0)
        if S.GIMBAL_ENABLED:
            # THE CAMERA OWNS THIS BLOCK NOW, and it brings its own scale.
            # CAM_RAY_MAX_M is NOT S.LOW_RAY_MAX_M and must not be "fixed"
            # back to it: 1.5 m is a LiDAR ROSETTE fact (the rings land on
            # the floor at a spacing growing with the SQUARE of range, so
            # past ~1.5 m a small object falls between them), and a dense
            # pixel grid does not undersample that way. camera_sim derives
            # the camera's own bound from stereo disparity noise. Redefining
            # the scale is free because these 63 dims are the constant 1.0
            # on both sides today, so NO trained checkpoint has ever learned
            # anything from them - model_4000 included.
            #
            # NEITHER `rs` NOR `ray_noise_std` IS APPLIED HERE, and both
            # omissions are deliberate. `rs` is the L2's measured 6.5% long
            # read and `ray_noise_std` is the L2's cloud noise; the camera is
            # a different instrument whose noise, floor-reference bias,
            # residual tilt, FOV and minimum range are all modelled inside
            # `camera_sim.fold` and drawn per episode there. Stacking the
            # LiDAR's error model on top would be a second, unmeasured
            # sensor.
            lo = self.grid.low_rays(self.dyn.x, self.dyn.y, self.dyn.yaw,
                                    self._angles,
                                    max_range=CAM.CAM_RAY_MAX_M)
            lo = (lo / CAM.CAM_RAY_MAX_M).clamp(0.0, 1.0)
            return r, v.float(), lo
        if S.LOW_CHANNEL_ENABLED:
            lo = self.grid.low_rays(self.dyn.x, self.dyn.y, self.dyn.yaw,
                                    self._angles)
            lo = (lo * rs / S.LOW_RAY_MAX_M).clamp(0.0, 1.0)
        else:
            # "nothing low within LOW_RAY_MAX", which is what the robot's
            # extractor now reports on every ray. The channel is OFF on both
            # sides because the deployed one was reading the FLOOR; see
            # S.LOW_CHANNEL_ENABLED for the measurements and for the ordered
            # list of what has to be true before it comes back. Built here
            # rather than skipped so the observation LAYOUT never changes and
            # every checkpoint stays loadable.
            lo = torch.ones_like(r)
        if self.ray_noise_std > 0.0:
            noise = torch.randn_like(r) * (self.ray_noise_std / S.RAY_MAX_M)
            r = torch.where(r < 1.0, (r + noise).clamp(0.0, 1.0), r)
            nl = torch.randn_like(lo) * (self.ray_noise_std / S.LOW_RAY_MAX_M)
            lo = torch.where(lo < 1.0, (lo + nl).clamp(0.0, 1.0), lo)
        return r, v.float(), lo

    def _deliver(self) -> None:
        """Expose the delayed frame as the live rays, and the one before it
        as the stacked frame (obs idx 80..111)."""
        b = torch.arange(self.n, device=self.device)
        d = self.delay.clamp(0, FRAME_DEPTH - 2)
        self.rays = self.frames_r[b, d]
        self.valid = self.frames_v[b, d]
        self.prev_rays = self.frames_r[b, d + 1]
        self.low = self.frames_l[b, d]

    def _lidar_low(self) -> Optional[torch.Tensor]:
        """What the LiDAR contributes to `low_grid` - None once the camera
        owns it. `sim_grid.update` RAISES on a non-None value while
        camera_low is set, so this is the one place the ownership is
        decided rather than a condition repeated at two call sites."""
        if S.GIMBAL_ENABLED:
            return None
        return to_sensor(self.world.low_visible())

    def _visible_now(self) -> torch.Tensor:
        """What the sensor puts in its grid THIS scan.

        `world.visible()` is what reaches into the sensing band. On top of
        that, THIN objects are dropped with probability 1 - THIN_HIT_PROB,
        because the real rosette only grazes a chair leg about one scan in
        five and the sim would otherwise hit it every time. A dropped leg
        is not merely unseen: rays pass through it and mark the space
        behind as observed, which is exactly what the real sensor does when
        a ring misses. It stays fully solid to collision and clearance.
        """
        vis = self.world.visible()
        if S.THIN_HIT_PROB >= 1.0:
            return vis
        thin = self.world.thin_mask()
        miss = thin & (torch.rand(vis.shape, device=self.device)
                       >= S.THIN_HIT_PROB)
        return vis & ~miss

    def _sense(self, env_mask: Optional[torch.Tensor] = None) -> None:
        """Fold a scan into the grid, refresh the newest frame, deliver.

        With a mask (reset path) the masked envs' WHOLE frame history is
        seeded with this scan - a freshly booted robot has no older frame to
        be late with. Without a mask (tests, direct use) only the newest
        frame is replaced. The step() refresh path instead rolls the buffer
        via _refresh() so history actually ages.
        """
        # SENSOR reads world.visible(), collision and clearance read
        # world.truth. Anything solid but below this episode's band floor is
        # therefore fully collidable and completely absent from every ray.
        self.grid.update(to_sensor(self._visible_now()), self.dyn.x,
                         self.dyn.y, self.dyn.yaw, env_mask=env_mask,
                         low_occ=self._lidar_low())
        r, v, lo = self._scan()
        if env_mask is None:
            self.frames_r[:, 0] = r
            self.frames_v[:, 0] = v
            self.frames_l[:, 0] = lo
        else:
            self.frames_r[env_mask] = r[env_mask].unsqueeze(1)
            self.frames_v[env_mask] = v[env_mask].unsqueeze(1)
            self.frames_l[env_mask] = lo[env_mask].unsqueeze(1)
        self._deliver()

    def _refresh(self) -> None:
        """A real refresh tick: age the frame history and insert the new scan."""
        self.grid.update(to_sensor(self._visible_now()), self.dyn.x,
                         self.dyn.y, self.dyn.yaw,
                         low_occ=self._lidar_low())
        r, v, lo = self._scan()
        self.frames_r = torch.roll(self.frames_r, 1, dims=1)
        self.frames_v = torch.roll(self.frames_v, 1, dims=1)
        self.frames_l = torch.roll(self.frames_l, 1, dims=1)
        self.frames_r[:, 0] = r
        self.frames_v[:, 0] = v
        self.frames_l[:, 0] = lo
        self._deliver()

    # ----------------------------------------------------------- observation

    def observations(self) -> torch.Tensor:
        o = torch.zeros((self.n, OBS_DIM), dtype=torch.float32,
                        device=self.device)
        # waypoints AND the goal are judged from the BELIEVED pose - the
        # robot cannot measure its own drift, so neither may its observation
        bx, by, byaw = self.believed_pose()
        for k in range(2):
            dx = self.wp[:, k, 0] - bx
            dy = self.wp[:, k, 1] - by
            d = torch.hypot(dx, dy)
            bear = torch.atan2(dy, dx) - byaw
            base = 0 if k == 0 else 3
            o[:, base] = (d / S.RAY_MAX_M).clamp(max=1.0)
            o[:, base + 1] = torch.sin(bear)
            o[:, base + 2] = torch.cos(bear)

        # THE FRAME FIX, 2026-08-20. sin/cos of the error STILL TO TURN, in
        # the robot frame, judged from the BELIEVED pose like every other
        # angle here. This used to be sin/cos of an absolute world yaw,
        # which the policy could not use because it has no absolute-yaw
        # input - see the W_ARRIVAL_HEADING note. Exactly zero when no
        # heading is required, cos included.
        herr = self._heading_error(bx, by, byaw)
        o[:, 6] = torch.sin(herr) * self.req_flag
        o[:, 7] = torch.cos(herr) * self.req_flag
        o[:, 8] = self.req_flag
        o[:, 9] = self.wp_final.float()

        # the goal block: the sanity reference the policy never had. When
        # the waypoint stream is wrong, this is what lets it notice.
        b = torch.arange(self.n, device=self.device)
        gdx = self.goals[b, self.goal_i, 0] - bx
        gdy = self.goals[b, self.goal_i, 1] - by
        gbear = torch.atan2(gdy, gdx) - byaw
        o[:, 10] = (torch.hypot(gdx, gdy) / S.RAY_MAX_M).clamp(max=1.0)
        o[:, 11] = torch.sin(gbear)
        o[:, 12] = torch.cos(gbear)

        # The tank's sense of its own motion is LATE and slightly LOW, as
        # an encoder-derived estimate is. It used to be exact truth here
        # and a fiction on the robot; see believed_vel().
        bv, bw = self.believed_vel()
        o[:, 13] = bv / S.V_MAX
        o[:, 14] = bw / S.W_MAX
        o[:, 15] = self.dyn.cmd_v / S.V_MAX
        o[:, 16] = self.dyn.cmd_w / S.W_MAX
        # THE DRIVE COLUMNS ONLY. `prev_action` is N_ACT wide once the
        # gimbal is on, and this slice is 2 - an explicit
        # `[:, DRIVE_ACT]` rather than a bare `self.prev_action`, because
        # the bare form would throw here and SILENTLY TRUNCATE in numpy on
        # the runtime side, and a contract that breaks differently in two
        # implementations is the worst of both.
        #
        # THE GIMBAL'S PREV-ACTION IS DELIBERATELY NOT IN THE VECTOR, which
        # is why the tail is exactly GIMBAL_OBS_N wide. Two reasons, and the
        # second is the stronger:
        #   1. keeping 17:19 as the DRIVE prev-action leaves every head index
        #      meaning exactly what it meant to model_4000.
        #   2. the gimbal's prev-action is a RATE COMMAND, and the tail block
        #      already carries the ACHIEVED pan and tilt rates. Where the two
        #      agree the command is redundant; where they differ - saturated
        #      against a stop, or rate-limited - the achieved rate is the
        #      HONEST one and the command is the lie. CLAUDE.md 17.3 is four
        #      months lost to exactly that substitution on obs 13/14, where
        #      the policy read "a 0.986x echo of its own command, by
        #      construction". Adding the command back would reintroduce it.
        o[:, 17:19] = self.prev_action[:, DRIVE_ACT]

        o[:, O_RAY:O_VALID] = self.rays[:, :N_FAN]
        o[:, O_VALID:O_PREV] = self.valid[:, :N_FAN]
        o[:, O_PREV:O_LOW] = self.prev_rays[:, :N_FAN]
        o[:, O_LOW:O_REAR] = self.low[:, :N_FAN]
        o[:, O_REAR:O_REAR_VALID] = self.rays[:, N_FAN:]
        o[:, O_REAR_VALID:O_REAR_LOW] = self.valid[:, N_FAN:]
        o[:, O_REAR_LOW:O_GIMBAL] = self.low[:, N_FAN:]
        if S.GIMBAL_ENABLED:
            # THE LATE ANGLES, never the true ones. See believed_gimbal().
            o[:, O_GIMBAL:OBS_DIM] = GS.obs_block(*self.believed_gimbal())
        return o

    # ---------------------------------------------------------------- step

    def step(self, action: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """One POLICY step: the action is held for S.POLICY_DECIM body steps
        at 50 Hz and the reward is summed over them, so the policy decides
        at 12.5 Hz - once per sensor refresh, the rate the LiDAR can
        actually feed (chnages.md section 3). Deciding at 50 Hz meant 3 of
        every 4 decisions saw a byte-identical observation.

        `action` is (B, 2) in [-1, 1]. Returns obs, reward, done, info.
        Reward terms and events stop accumulating for an env the moment it
        terminates mid-hold, so nothing post-terminal leaks into a return.
        """
        a_raw = action
        a = action.clamp(-1.0, 1.0)

        rew = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        latched = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        terms_acc: Dict[str, torch.Tensor] = {}
        ev: Dict[str, torch.Tensor] = {}
        for _sub in range(S.POLICY_DECIM):
            r_i, d_i, info_i = self._substep(a, a_raw)
            live = ~latched
            livef = live.float()
            rew = rew + r_i * livef
            for key, v in info_i["terms"].items():
                acc = terms_acc.get(key)
                terms_acc[key] = (v * livef if acc is None
                                  else acc + v * livef)
            # events OR over live substeps; states freeze at termination
            for key in ("collision", "arrived"):
                cur = info_i[key] & live
                ev[key] = cur if key not in ev else (ev[key] | cur)
            for key in ("stuck", "success", "timeout", "contact", "bumped",
                        "reached", "geo"):
                ev[key] = (info_i[key] if key not in ev
                           else torch.where(live, info_i[key], ev[key]))
            latched = latched | d_i

        info = {"terms": terms_acc, **ev}
        return self.observations(), rew, latched, info

    def _substep(self, a: torch.Tensor, a_raw: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """One 50 Hz body step under a held (already clamped) action."""
        # v in [V_MIN, V_MAX], asymmetric on purpose: reverse is for extraction
        #
        # a[:, 0] and a[:, 1] are the DRIVE columns and their meaning is
        # unchanged in both gimbal phases; a[:, 2:] steer the gimbal and are
        # read in _gimbal_step below, or not at all in phase A.
        v_cmd = torch.where(a[:, 0] >= 0, a[:, 0] * S.V_MAX,
                            a[:, 0] * abs(S.V_MIN))
        w_cmd = a[:, 1] * S.W_MAX

        # -- THE SAFETY VETO, exactly as safety.filter case 5 applies it ---
        # Forward arc inside STOP_DISTANCE_M: strip the FORWARD component,
        # keep the pivot. On the robot this is done on the wheel pair
        # (common = 0.5*(wl+wr) removed, turn = 0.5*(wr-wl) kept), which for
        # a differential drive is exactly "v to zero, w untouched".
        #
        # Only forward is vetoed. The robot's `if common > 0.0` leaves a
        # REVERSE command alone, which is deliberate - backing away is the
        # one motion that can resolve the state - and dropping that clause
        # here would train the policy that reverse does not work either.
        #
        # stop_persistence is 1 on the robot, so a single blocked sample
        # acts and there is no counter to reproduce.
        #
        # self.rays is NORMALISED by RAY_MAX_M; the threshold is in metres.
        fwd_min = (self.rays[:, list(SAFETY_ARC)].min(dim=1).values
                   * S.RAY_MAX_M)
        self.safety_blocked = fwd_min < S.STOP_DISTANCE_M
        vetoed = self.safety_blocked & (v_cmd > 0.0)
        v_cmd = torch.where(vetoed, torch.zeros_like(v_cmd), v_cmd)

        # Pose BEFORE the step, so a move into geometry can be refused.
        px, py = self.dyn.x.clone(), self.dyn.y.clone()
        # Where the veto acted the robot writes exactly what safety said, with no push (_apply_lead). A
        # reverse or a pivot inside the stop is NOT that: safety.filter stays STATE_OK and the push stays on.
        self.dyn.step(v_cmd, w_cmd, lead_off=vetoed)
        self.world.step_dynamic(S.CONTROL_DT)

        # CONTACT. A real tank driving into a wall does not move through it,
        # it stalls against it, and it has to reverse or pivot out. Refusing
        # the translation while KEEPING the yaw change reproduces that: the
        # tracks still slip the hull round, so pivoting out stays available
        # and so does reversing, since a reverse move does not re-collide.
        touching = self.fp.collides(self.world.truth, self.dyn.x, self.dyn.y,
                                    self.dyn.yaw)
        self.dyn.x = torch.where(touching, px, self.dyn.x)
        self.dyn.y = torch.where(touching, py, self.dyn.y)
        # entering contact is the event worth -20; staying in it is a drip
        # -- LOW CLUTTER UNDER THE TRACKS --------------------------------
        # Height of the tallest crossable thing the footprint currently
        # covers. Read from the same rectangle collision uses, so "under me"
        # means under the actual body, not under a disc.
        low_h = self.fp.max_height(self.world.height * self.world.crossable(),
                                   self.dyn.x, self.dyn.y, self.dyn.yaw)
        self.crossing = low_h > 0.0
        if bool(self.crossing.any()):
            # STALL: too tall to mount at this speed. Refuse the move, exactly
            # as a solid does, so the policy has to back off for a run-up.
            stalled = (low_h > CLIMB_FREE_H) & (self.dyn.v.abs() < CLIMB_V_MIN)
            self.dyn.x = torch.where(stalled, px, self.dyn.x)
            self.dyn.y = torch.where(stalled, py, self.dyn.y)
            self.dyn.v = torch.where(stalled, torch.zeros_like(self.dyn.v),
                                     self.dyn.v)
            # What real encoders read in this stall is not measured, so obs 13 keeps reading zero as it
            # always has, now that it comes from the motor side.
            self.dyn.enc_v = torch.where(stalled, torch.zeros_like(self.dyn.enc_v),
                                         self.dyn.enc_v)
            # DRAG: crossing costs momentum, scaled by how close the item
            # is to the belly.
            drag = CROSS_DECEL * (low_h / S.GROUND_CLEARANCE_M).clamp(0.0, 1.0)
            self.dyn.v = torch.sign(self.dyn.v) * (
                self.dyn.v.abs() - drag * S.CONTROL_DT).clamp(min=0.0)
            # KICK: one track meets it first. Sign is fixed per env per
            # episode so it is a consistent disturbance to correct, not
            # white noise that averages to nothing.
            #
            # SCALED BY SPEED, 2026-08-20. The kick comes from one track
            # climbing while the other is still on the floor, so it needs
            # the tracks to be MOVING. Applied unconditionally it also
            # fired on a STALLED tank, at a steady 4.3 deg/s, and a tank
            # wedged against a 30 mm item simply rotated itself free after
            # ~35 s instead of having to back off for a run-up - which
            # silently deleted the stall lesson the term exists to teach.
            # At full speed the magnitude is unchanged, so the measured
            # crossing behaviour is untouched.
            kick_v = (self.dyn.v.abs() / S.V_MAX).clamp(max=1.0)
            self.dyn.yaw = self.dyn.yaw + (self.cross_sign * CROSS_YAW_KICK
                                           * low_h * kick_v * S.CONTROL_DT)

        entered = touching & (~self.contact)
        self.contact = touching
        self.contact_steps = torch.where(touching, self.contact_steps + 1,
                                         torch.zeros_like(self.contact_steps))
        self._entered = entered
        self.bumped = self.bumped | entered

        self.steps += 1
        self._tick += 1

        # The TRUE pose enters the lag ring every body step; believed_pose()
        # reads it back `pose_lag` steps later. Pushed BEFORE the drift walk
        # advances so the two error sources compose in the documented order:
        # a late pose, then a walk on top of it.
        self._push_pose()
        self._push_vel()

        # the believed pose walks away from the true one (plan K 4.1)
        k = self.n
        self.drift_x += torch.randn(k, device=self.device) * self.drift_rate_xy
        self.drift_y += torch.randn(k, device=self.device) * self.drift_rate_xy
        self.drift_yaw += (torch.randn(k, device=self.device)
                           * self.drift_rate_yaw)

        # Rays refresh at the REAL cloud cadence and are HELD in between
        # (spec D 3.3: 12 Hz cloud against 50 Hz control). This is what makes
        # idx 80..111 a genuine previous-refresh frame - stacked per step the
        # two frames are near-identical and carry no motion signal - and it
        # is also 4x cheaper than sensing every step. Collision and clearance
        # stay per-step: they are physics, not sensing. The frame ring plus
        # the per-episode delay is the D 3.4 latency model.
        # The gimbal moves, then the camera records where it is looking and
        # folds on its own 5 Hz cadence. Before the ray refresh, so a fold
        # landing on the same tick reaches the low block this step.
        self._gimbal_step(a)

        if self._tick % S.RAY_HOLD_STEPS == 0:
            self._refresh()

        # THE BODY ERASER, at the control rate, exactly where
        # control_node_v3 puts it: after the scan has been folded and the
        # rays extracted, every step rather than every scan, because the
        # claim needs no cloud. TRUE pose, matching grid.update above - the
        # sim registers its scan from the true pose and delivers it late,
        # which is what the LiDAR physically does (CLAUDE.md 17.2).
        self.grid.clear_swept(self.dyn.x, self.dyn.y, self.dyn.yaw)

        rew, done, info = self._reward(a, a_raw)
        # AFTER the reward, or the term reads zero on every step.
        self.prev_w = self.dyn.w.clone()

        # The rotating replan (plan B.1: every ~2 s per env). The plan field
        # comes from the ACCUMULATED grid, which changes as the robot sweeps,
        # so waypoints must follow what has actually been observed - this is
        # the D2 feedback loop, and it is what corrects a lying boot map.
        if self._tick % self._replan_batch_steps == 0:
            g = (self._tick // self._replan_batch_steps) % self._replan_groups
            rot = torch.nonzero(
                (torch.arange(self.n, device=self.device)
                 % self._replan_groups) == g,
                as_tuple=False).squeeze(-1)
            if rot.numel():
                self.plan[rot] = self._plan_field(rot)
        if self._tick % WAYPOINT_EVERY == 0:
            # Waypoints move with the robot, but a descent every control
            # step is wasted work: the real planner runs at ~10 Hz.
            bx, by, _ = self.believed_pose()
            self.wp, self.wp_final = self._descend_waypoints(self.plan,
                                                             bx, by)

        self.prev_action = a.clone()
        return rew, done, info

    # --------------------------------------------------------------- reward

    def _reward(self, a: torch.Tensor, a_raw: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        b = torch.arange(self.n, device=self.device)
        rew = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        terms: Dict[str, torch.Tensor] = {}

        # -- geodesic progress to the CURRENT goal, privileged -------------
        geo = self._lookup(self.geo, self.dyn.x, self.dyn.y) * self.res
        finite = torch.isfinite(geo) & torch.isfinite(self.prev_geo)
        prog = torch.where(finite, self.prev_geo - geo, torch.zeros_like(geo))
        prog = prog.clamp(-0.5, 0.5)              # a replan must not pay out
        terms["progress"] = W_PROGRESS * prog
        self.prev_geo = torch.where(finite, geo, self.prev_geo)
        if S.GIMBAL_ENABLED:
            # Same geodesic, no second lookup. Both feed gimbal.regime_for,
            # and they are refreshed together so the two conditions carry the
            # same latency against the regime rather than one lagging.
            self._update_stall(geo)
            self._update_tight()

        # -- contact --------------------------------------------------------
        # `hit` is now "entered contact this step", charged once. The pose has
        # already been rolled back by step(), so calling collides() again here
        # would report False and the -20 would never fire at all.
        hit = getattr(self, "_entered",
                      torch.zeros(self.n, dtype=torch.bool, device=self.device))
        terms["collision"] = W_COLLISION * hit.float()
        terms["contact"] = W_CONTACT * self.contact.float()

        # -- clearance shaping, against the RECTANGLE ----------------------
        # BEARING FROM THE SENSOR, not from the body. `approach` gates on
        # "could the fan have seen this", and the fan is cast from the
        # LiDAR, 0.09 m ahead of the chassis centre. Measured: an obstacle
        # 0.25 m away at 60 deg from the chassis centre is at 80.8 deg from
        # the sensor, so a +/-75 deg gate flips - and 0.25 to 0.50 m near
        # the fan edge is exactly the braking regime the term exists for.
        # The CLEARANCE still comes from the rectangle, which is what
        # actually collides.
        clr, near_bear = self.fp.clearance_and_bearing(
            self.world.truth, self.dyn.x, self.dyn.y, self.dyn.yaw,
            bearing_from_x=FAN.SENSOR_FORWARD_OFFSET_M)
        deficit = (CLEARANCE_TARGET_M - clr).clamp(min=0.0)
        # See the W_CLEARANCE note. `speed` is the fraction of V_MAX actually
        # being driven; reverse counts, since backing into something hurts
        # just as much.
        speed = (self.dyn.v.abs() / S.V_MAX).clamp(max=1.5)
        # The static fraction is what stops "park and pay nothing" being the
        # winning strategy; the rest scales with speed so crossing a stretch
        # of ground costs the same however fast you take it. Clearance stays
        # ALL-AROUND on purpose - it is deliberate privileged shaping, like
        # the geodesic field, and dropping flank shaping would make
        # sideswipes free.
        terms["clearance"] = (W_CLEARANCE * deficit
                              * (CLEARANCE_STATIC_FRAC
                                 + (1.0 - CLEARANCE_STATIC_FRAC) * speed))
        # The BRAKING teacher, by contrast, only charges when the nearest
        # obstacle sits where the fan (or, reversing, the rear sectors) can
        # observe it. A 360 deg braking penalty against a 120 deg fan is a
        # penalty the policy cannot see coming - the exact R^2 = 0.026
        # failure of CLAUDE.md 12.3, made worse by narrowing the fan.
        half_fan = math.radians(0.5 * FAN.FAN_DEG)
        # DERIVED, never typed: the rear sectors begin exactly where the fan
        # ends. This was a literal 60.0 (correct only for the 120 deg fan it
        # was written against) - the same class of stale-index bug that
        # sensor_fan.py exists to remove.
        rear_edge = half_fan
        observable = torch.where(self.dyn.v >= 0.0,
                                 near_bear.abs() <= half_fan,
                                 near_bear.abs() >= rear_edge)
        terms["approach"] = (W_APPROACH * deficit * speed * speed
                             * observable.float())

        # -- action rate ----------------------------------------------------
        # PRICED_ACT, not every column. In phase A the task ignores the two
        # gimbal outputs entirely, so charging the policy for their jitter
        # prices garbage: a penalty with no behavioural antecedent, which is
        # CLAUDE.md 12.3's R^2 = 0.026 failure arriving from the other end -
        # there the policy was charged for something it could not SEE, here
        # it would be charged for something it does not DO. In phase B they
        # drive a real servo and both terms include them.
        da = a[:, PRICED_ACT] - self.prev_action[:, PRICED_ACT]
        terms["action_rate"] = W_ACTION_RATE * (da * da).sum(dim=1)

        # -- yaw smoothness, the |dw/dt| term CLAUDE.md 13.4 prescribes -----
        #
        # CALIBRATION, so this number can be CHECKED and not merely trusted
        # (13.6b). dt is fixed, so |dw|/dt and |dw| differ by a constant and
        # the constant is folded into the weight; |dw| is normalised by
        # W_MAX so the weight reads as "cost of swinging the yaw rate
        # through its whole range once".
        #
        # MEASURED 2026-08-23, 64 envs spread over all 8 levels, 200 policy
        # steps each, at the W_YAW_RATE below - not chosen, and not
        # inherited from either failed attempt:
        #
        #                    per policy step   share of |reward mass|
        #   expert driver        -0.00719              1.80%
        #   random policy        -0.01342              4.71%
        #
        # Three things that table has to show, and does:
        #   1. NOT INERT. `action_rate` sits at 0.14% and CLAUDE.md 12.3
        #      calls that class of term "not behaving, not measuring".
        #      1.80% is 13x it.
        #   2. IT DISCRIMINATES. 2.6x heavier for a policy that shakes
        #      (37.2 yaw sign changes per metre) than for one that does not
        #      (4.03), which is the whole job.
        #   3. IT DOES NOT RE-RANK GOOD DRIVING. The expert's net reward is
        #      +0.177 per step with this term and +0.175 without it, and
        #      `progress` still leads at 34%. A term that changed the
        #      ordering would be a new task, not a smoothness nudge - see
        #      CLAUDE.md 16.13 for what that costs.
        #
        # A full 180 at W_MAX pays it twice, spin up and spin down, for
        # about -0.29 against the +10 arrival it is on the way to. Turning
        # stays clearly worth it. If wobble survives the next run, raise
        # this before inventing a fourth form: -0.25 was measured at 2.96%
        # expert / 7.61% random and was left on the table deliberately.
        dw = (self.dyn.w - self.prev_w).abs() / S.W_MAX
        terms["yaw_rate"] = W_YAW_RATE * dw

        # -- raw action outside the box, see the W_ACTION_OOB note ----------
        if a_raw is not None:
            oob = (a_raw[:, PRICED_ACT].abs() - 1.0).clamp(min=0.0)
            terms["action_oob"] = W_ACTION_OOB * (oob * oob).sum(dim=1)

        # -- time -----------------------------------------------------------
        terms["time"] = torch.full_like(rew, W_TIME)

        # -- bootstrap forward bonus, decays to zero, see W_BOOT_FORWARD ----
        boot = max(0.0, 1.0 - self.iteration / float(BOOT_ITERS))
        terms["boot_forward"] = (W_BOOT_FORWARD * boot
                                 * (self.dyn.v / S.V_MAX).clamp(min=0.0))

        # (the dither penalty lived here; see the note at W_REVERSE above)

        # -- reverse --------------------------------------------------------
        # PROPORTIONAL, fixed 2026-08-18. This was `(v < 0).float()`, a step
        # function on the SIGN of v: 1 mm/s of settling jitter backwards paid
        # the full -0.05, plus the full -0.5 x (1 - rear_known). The second
        # 200-iteration gate produced a policy creeping backwards at 1.4 cm/s
        # while spinning, paying reverse -0.050 and reverse_blind -0.044 on
        # 100% of steps, and its mean reward FELL monotonically -5 -> -280:
        # rear_known decays while the tank sits still (only swept cells
        # refresh), so the blind term ramped against time alive, and a step
        # function offers no gradient from -1.4 cm/s to +1.4 cm/s. Now both
        # scale with how MUCH it reverses, as a fraction of |V_MIN|, so a
        # deliberate 10 cm/s extraction still pays full weight and jitter
        # pays nothing.
        reversing = (-self.dyn.v / abs(S.V_MIN)).clamp(min=0.0, max=1.0)
        terms["reverse"] = W_REVERSE * reversing
        # ONLY the sectors whose centres fall outside the 200 deg live FOV
        # (REAR_BLIND, DERIVED in sensor_fan - 9 of the 13 at this geometry).
        # The four flank sectors near +/-85 sit INSIDE the live FOV and are
        # usually valid; averaging them in would pin rear_known well above
        # zero on a completely unswept rear, so the penalty could never
        # reach full strength on the exact case it exists for.
        rear_known = self.valid[:, list(REAR_BLIND)].mean(dim=1)
        terms["reverse_blind"] = (W_REVERSE_BLIND * reversing
                                  * (1.0 - rear_known))

        # (the unknown-space caution term lived here; it was measured at
        # 0.16% of the reward mass and removed on 2026-08-20 - see the note
        # where W_UNKNOWN_CAUTION used to be defined. FWD_SECTORS is still
        # exported and still used by expert_gate.py.)

        # -- corridor centering: humans centre BEFORE it gets tight --------
        # The fan's outer thirds (sensor_fan.CENTER_*): left is the higher
        # indices (CCW positive). self.rays are NORMALISED by RAY_MAX_M;
        # convert back to metres and compare honestly.
        left = self.rays[:, list(CENTER_LEFT)].min(dim=1).values * S.RAY_MAX_M
        right = (self.rays[:, list(CENTER_RIGHT)].min(dim=1).values
                 * S.RAY_MAX_M)
        both_close = (left < 0.5) & (right < 0.5)
        terms["centering"] = (W_CENTERING * (left - right).abs()
                              * both_close.float())

        # -- waypoint and goal arrival -------------------------------------
        gx = self.goals[b, self.goal_i, 0]
        gy = self.goals[b, self.goal_i, 1]
        dist_goal = torch.hypot(gx - self.dyn.x, gy - self.dyn.y)

        settled = ((dist_goal < S.ARRIVAL_RADIUS_M)
                   & (self.dyn.v.abs() < S.SETTLE_V)
                   & (self.dyn.w.abs() < S.SETTLE_W))
        self.settle = torch.where(settled, self.settle + 1,
                                  torch.zeros_like(self.settle))
        arrived = self.settle >= S.SETTLE_STEPS

        # The SAME function the observation uses, on the TRUE pose (the
        # reward is privileged, the observation is not). cos(err) is +1 when
        # the required side faces the goal and -1 when it faces away, so
        # arriving right pays +15 and arriving backwards +5.
        head_err = self._heading_error(self.dyn.x, self.dyn.y, self.dyn.yaw)
        head_bonus = (W_ARRIVAL_HEADING * torch.cos(head_err)
                      * self.req_flag * arrived.float())
        terms["arrival"] = W_ARRIVAL * arrived.float() + head_bonus

        # Waypoint bonus pays ONCE per goal leg. Paying per step inside the
        # radius was measured at +2/step - +100 per second of hovering
        # against +10 for actually settling, i.e. a direct reward for the
        # 0.155 m orbiting failure the settle gate exists to kill.
        d_wp = torch.hypot(self.wp[:, 0, 0] - self.dyn.x,
                           self.wp[:, 0, 1] - self.dyn.y)
        wp_hit = d_wp < S.ARRIVAL_RADIUS_M
        pay = wp_hit & (~self.wp_paid) & (~arrived)
        terms["waypoint"] = W_WAYPOINT * pay.float()
        self.wp_paid |= wp_hit

        for v in terms.values():
            rew = rew + v

        # -- goal advance / termination ------------------------------------
        self.reached = self.reached + arrived.long()
        last = self.goal_i >= (self.n_goals - 1)
        advance = arrived & (~last)
        success = arrived & last
        if bool(advance.any()):
            self.goal_i = torch.where(advance, self.goal_i + 1, self.goal_i)
            self.settle = torch.where(advance, torch.zeros_like(self.settle),
                                      self.settle)
            self.wp_paid = self.wp_paid & (~advance)   # re-arm for the new leg
        timeout = self.steps >= self.episode_steps
        # Wedged for CONTACT_LIMIT_STEPS means it genuinely cannot get out;
        # anything shorter is a bump it is expected to recover from.
        stuck = self.contact_steps >= CONTACT_LIMIT_STEPS
        done = stuck | success | timeout

        # -- LOOKING, potential-based, see S.W_LOOK for the measured weight -
        #
        #     Phi   = -(cells within CAM_POTENTIAL_RADIUS_M the CAMERA has
        #              not yet observed)
        #     F     = W_LOOK * (Phi_after - Phi_before)
        #           = W_LOOK * (prev_unseen - unseen)
        #
        # SAME FORM AS `progress`, which is W_PROGRESS * (prev_geo - geo) and
        # is itself potential-based shaping with Phi = -geodesic. Ng, Harada
        # and Russell (1999) proves this shape leaves the optimal policy
        # unchanged for ANY potential, so unlike the asymmetric-progress term
        # CLAUDE.md 16.13 rejected it cannot be farmed: the reward around any
        # closed loop telescopes to zero. Looking away and back pays nothing,
        # because `cam_observed` is cumulative and never falls.
        #
        # PHI MUST BE ZERO AT TERMINAL STATES - it is the one condition the
        # theorem actually requires, and the easiest to lose. A terminal Phi
        # of minus several thousand cells would make ENDING an episode worth
        # a large payout or a large fine depending on the sign, which biases
        # WHEN episodes end and is a real behaviour change wearing a shaping
        # term's clothes. `step()` latches at termination so no substep after
        # the terminal one contributes; this line makes the terminal step
        # itself pay the full -Phi_before, which is the F(s, terminal) = 0 -
        # Phi(s) the theorem prescribes. Pinned by test group 17.
        #
        # IT IS ZERO IN PHASE A. With the sweep scripted the policy cannot
        # influence Phi at all, so the term would be an uncontrollable random
        # variable added to the return: variance in the advantage estimate
        # and no signal.
        # COMPUTED HERE, OUT OF ORDER, because Phi needs `done` and the
        # loop that sums `terms` has already run - so this one term is added
        # to `rew` explicitly. That is the price of the terminal condition,
        # and it is cheaper than computing `done` twice.
        if S.GIMBAL_ENABLED:
            if S.GIMBAL_POLICY_AIMS:
                unseen = self._unseen_count()
                phi_after = torch.where(done, torch.zeros_like(unseen),
                                        -unseen)
                # Phi_before is -prev_unseen, so the difference is
                # phi_after + prev_unseen.
                terms["look"] = S.W_LOOK * (phi_after + self.prev_unseen)
                self.prev_unseen = unseen
            else:
                # Phase A: emitted, and exactly zero. A key that is PRESENT
                # and reads 0.0000 is how CLAUDE.md 12.3's rule gets applied
                # from a training log without a special run; a key that is
                # simply absent tells the reader nothing.
                terms["look"] = torch.zeros_like(rew)
            rew = rew + terms["look"]


        if bool(advance.any()):
            adv = torch.nonzero(advance, as_tuple=False).squeeze(-1)
            self._draw_heading(adv)          # a fresh requirement per leg
            self._replan(adv)
            # reseed progress for the ADVANCED envs only - see reset_idx
            self.prev_geo[adv] = (self._lookup(self.geo, self.dyn.x,
                                               self.dyn.y) * self.res)[adv]

        info = {"terms": terms, "collision": hit, "stuck": stuck,
                "contact": self.contact.clone(), "arrived": arrived,
                "bumped": self.bumped.clone(),
                "success": success, "reached": self.reached.clone(),
                "geo": geo, "timeout": timeout & ~stuck & ~success}
        return rew, done, info

    # ------------------------------------------------------------------ info

    def __repr__(self) -> str:
        return (f"TankTask({self.n} envs, obs {OBS_DIM}, "
                f"{self.n_cells}x{self.n_cells} @ {self.res} m, "
                f"{N_LEVELS} levels)")


__all__ = ["TankTask", "OBS_DIM", "N_FAN", "N_REAR",
           "O_RAY", "O_VALID", "O_PREV", "O_LOW",
           "O_REAR", "O_REAR_VALID", "O_REAR_LOW", "O_GIMBAL", "N_GIMBAL_OBS",
           "N_ACT", "N_DRIVE_ACT", "N_GIMBAL_ACT", "DRIVE_ACT", "GIMBAL_ACT",
           "PRICED_ACT",
           "FWD_SECTORS", "CENTER_LEFT", "CENTER_RIGHT", "REAR_BLIND"]
