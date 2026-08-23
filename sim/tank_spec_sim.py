"""Every measured constant the simulator needs, in one place.

Sourced from TANK_SPEC.md, which sources each value from a calibration JSON on
the Jetson. Nothing in here is a guess. If a value is uncertain, it says so and
it appears in the randomisation ranges instead of being pinned.

Copy this whole `sim/` folder to C:/tank_rl/sim/ on the training machine.

UNITS: the whole stack works in VIRTUAL wheel units, r = 0.044 m. That is what
counts_per_radps, the 8.68 rad/s ceiling and the 0.2583 yaw gain were all
fitted in. The physical rolling radius is 0.02743 m and the two differ by
1.604x. Do not mix them. See RETRAIN_PLAN.md section H.1.
"""

import math

# ---------------------------------------------------------------------------
# chassis / collision envelope
# ---------------------------------------------------------------------------
# Pranav re-measured this on 2026-08-20: the bare tank body is about 27 cm
# long, and the LiDAR/front extension brings the total physical envelope to
# 1 ft. Use the TOTAL envelope for the 2D collision footprint, because that
# is what clips walls and furniture when the robot turns.
BARE_BODY_LENGTH_M = 0.2700
LENGTH_M = 0.3048               # 12 in total, including the LiDAR extension
WIDTH_M = 0.1905                # 7.5 in
HEIGHT_M = 0.3048               # 12 in total height with the LiDAR fitted
GROUND_CLEARANCE_M = 0.0330     # 1.3 in
FOOTPRINT_RADIUS_M = 0.5 * math.hypot(LENGTH_M, WIDTH_M)      # 0.1797

# WHERE THE CHASSIS SITS RELATIVE TO THE CENTRE OF ROTATION, metres, forward
# positive. The dynamics rotate about (x, y), so (x, y) IS the rotation
# centre, and this says where the box is drawn around it.
#
# SET 2026-08-20 from Pranav's direct tape measurement, which is what
# aug20night.md section 2.2 was waiting for. Two readings of the SAME LiDAR
# disagreed because they are measured from DIFFERENT ORIGINS:
#
#   0.0900 m   LiDAR ahead of the GEOMETRIC CENTRE of the chassis, tape
#   0.0575 m   LiDAR ahead of the CENTRE OF ROTATION, from a 144-sample
#              circle fit over 650 deg of pivot, rms 8.1 mm
#              (tank_lidar_offset.json)
#
# Both hold. A tracked vehicle turns about its PRESSURE centre, not its
# geometric middle, and this tank carries mass high and forward. So:
#
#     rotation centre = geometric centre + 0.0900 - 0.0575 = +0.0325 m
#
# i.e. the tank pivots about a point 3.25 cm AHEAD of the middle of its own
# box, and the box must therefore be drawn 3.25 cm BEHIND (x, y).
#
# WHAT THIS FIXES. Before, RectFootprint drew the rectangle dead-centred on
# (x, y), so the sim believed every corner swept the same 0.1797 m bounding
# radius. Measured in sim/tests/test_footprint.py group 8:
#
#     modelled sweep (centred)     0.1797 m, every corner alike
#     real REAR corner             0.2080 m   +15.7%,  28.3 mm further out
#     real FRONT corner            0.1531 m   -14.8%
#
# The tank believed it was longer in front than it is and SHORTER BEHIND
# than it is. The rear is the half that matters: pivoting out of a wedge is
# the manoeuvre the whole reverse gear exists for, and 28.3 mm is over half
# a grid cell. A full pivot sweeps 41.6 cm across, not the 35.9 cm modelled.
#
# WHY SENSOR_FORWARD_OFFSET_M STAYS 0.0575 AND MUST NOT BE SET TO 0.09.
# That constant is measured FROM THE ROTATION CENTRE, which is exactly the
# point the sim rotates about and exactly the point FAST-LIO's pivot swing
# is undone about (control_node_v2.py:186). aug20night 2.2: "Substituting
# 9 cm would over-correct and reintroduce a swing the other way." With the
# body offset in place, the ray origin still lands 0.0575 + 0.0325 = 0.0900 m
# ahead of the CHASSIS CENTRE, which is where the LiDAR physically is. Both
# numbers are now true at once, and the assertion below keeps them that way.
BODY_OFFSET_X_M = -0.0325

# Radius of the circle the tank actually sweeps when it pivots in place,
# about the point it actually pivots about. DERIVED, never typed: with the
# body offset the trailing corner swings wider than the bounding circle.
#   BODY_OFFSET_X_M  0.0     -> 0.1797 m (the old symmetric assumption)
#   BODY_OFFSET_X_M -0.0325  -> 0.2080 m
SWEPT_RADIUS_M = math.hypot(abs(BODY_OFFSET_X_M) + 0.5 * LENGTH_M,
                            0.5 * WIDTH_M)

# THE LIDAR'S PHYSICAL POSITION, and the tie that keeps the two offsets
# honest. Pranav's tape: the LiDAR sits 0.09 m ahead of the chassis centre.
# The sim places the ray origin SENSOR_FORWARD_OFFSET_M ahead of (x, y) and
# the chassis centre BODY_OFFSET_X_M from (x, y), so the distance between
# them must come out at 0.09. Asserted at import rather than trusted,
# because these two constants live in different files and a future edit to
# either one would silently move the LiDAR.
LIDAR_AHEAD_OF_CHASSIS_CENTRE_M = 0.0900

TRACK_WIDTH_GEOM_M = 0.1524     # 6 in, centre to centre
TRACK_WIDTH_EFF_M = 0.168       # measured from 5 pivot tests, spread 2.4%
# Use the EFFECTIVE width in the command conversion. The geometric value makes
# the tank rotate 10.4% slower than commanded, on every turn, forever.

# ---------------------------------------------------------------------------
# drivetrain
# ---------------------------------------------------------------------------
WHEEL_RADIUS_M = 0.044          # VIRTUAL, see the module docstring
COUNTS_PER_RADPS = 4.8886       # board speed register units per rad/s
MAX_SPEED_COUNTS = 40           # top of the linear command region (saturates >45)
WHEEL_MAX_RADPS = MAX_SPEED_COUNTS / COUNTS_PER_RADPS          # 8.182
WHEEL_MAX_RADPS_SAT = 8.68      # absolute ceiling, outside the linear region

YAW_GAIN = 0.2583               # yaw_rate = YAW_GAIN x (wr - wl), R^2 0.99993
# Note this is NOT r / L_eff = 0.2619. The measured value wins by 1.4%.

# Actuator time constants.
#
# Rise is not first order: tau falls as the commanded step grows, because the
# board saturates PWM on a large error. Measured, tracks in the air:
RISE_TAU_KNOTS = (
    (2.05, 0.201),              # cmd 10
    (5.11, 0.161),              # cmd 25
    (8.18, 0.061),              # cmd 40, the operating point
)

# Fall tau. FOUR measurements on TWO surfaces, resolved 2026-08-22 by tape.
# The 2026-08-21 reading of this was wrong; this records why, because the
# error it made is the one this project keeps making.
#
#   Phase A, tracks IN THE AIR:  tau = 0.261 s. Rotor, gearbox and wheel
#                                inertia against internal friction only.
#   measure_fall_tau.py, FLOOR:  tau 0.195 s, coast 0.079 m, from the ENCODERS.
#                                How far the WHEELS TURNED.
#   Phase B, ON THE FLOOR:       coast 0.164 m from the FAST-LIO pose. Taken
#                                to be how far the CHASSIS WENT. It is not.
#
# THE 0.164 m WAS THE ESTIMATOR, NOT THE TANK. measure_coast_3way.py,
# 2026-08-22, wood, 3 runs with FAST-LIO healthy, against a tape measure:
#
#     pose reads SHORT during the drive   7.2 / 7.8 / 7.8 cm
#     pose reads LONG  during the coast   6.7 / 5.8 / 4.8 cm
#     pose error over the whole run       -1.8 cm
#
# FAST-LIO lags while the tank accelerates and unwinds that lag after it
# stops. Its total for a run is nearly right; the SPLIT between "driving" and
# "coasting" is what is wrong, and a coast measurement lands entirely on the
# wrong side of that split. Phase B was measuring the estimator relaxing.
#
# The 2026-08-21 note reasoned that the 0.164 could not be pose noise because
# a parked tank reads 12 mm over 236 s. That is true and it answers the wrong
# question: it measures STATIC jitter, while the error here is a TRANSIENT at
# the jerk. Same shape as CLAUDE.md 12.2 and 15.8 - a number that is real but
# is not measuring the thing it is being asked about.
#
# What a tape measure says, over six runs at 0.343 m/s, wood, and two clean
# stops recovered from the 2026-08-21 CARPET drive logs (normalised to the
# same speed; both columns are wheel-rolled distance so the encoder scale
# cancels and only the surface differs):
#
#     carpet, wheels                       6.8 cm
#     wood,   wheels                       8.0 cm     (6 runs, spread 7.9-8.3)
#     wood,   chassis by tape          8.4-11.1 cm
#
# Wood coasts 17% further than carpet, so the two surfaces are close, not a
# gulf. The wood chassis figure is a RANGE because a tape cannot separate a
# few per cent of encoder scale error from a few cm of per-stop skid: a scale
# error grows with the distance driven and a skid does not, and over 40-100 cm
# runs with +-1 cm of tape noise the two models sit 2.6 cm apart. Combined
# 6-run fit: scale 1.015 +/- 0.015, chassis coast 10.2 +/- 1.1 cm. Skid is the
# more likely half on WOOD (low grip) and the less likely half on carpet.
#
# Rescaled to MAX_BODY_SPEED_MS, those four numbers span 7.1 to 11.7 cm.
# FALL_TAU_S is set to the midpoint, and RAND_TAU_SCALE (0.7, 1.4) about it
# spans 6.6 to 13.2 cm - which CONTAINS every measurement on both surfaces
# under both models. So the unresolved scale-vs-skid question is smaller than
# the randomisation already applied and cannot change what the policy learns.
# That is why it was not worth more bench time.
#
# THE SIM HAS NO SKID. `v = WHEEL_RADIUS_M * mean(wl, wr)` couples the chassis
# to the wheels rigidly, so whatever tau goes here IS the chassis decay. It is
# a PHENOMENOLOGICAL fit: it reproduces the trajectory by coasting the wheels
# longer, so simulated wheel speeds are wrong during a stop even though the
# path is right. The path is what collides with things.
FALL_TAU_S = 0.2609             # CHASSIS, midpoint of carpet-to-wood, 2026-08-22
FALL_TAU_S_WHEELS = 0.195       # what the ENCODERS see; not what the body does
FALL_TAU_S_AIR = 0.261          # tracks in the air, for reference
FALL_TAU_S_POSE_2026_08_21 = 0.4556   # SUPERSEDED: FAST-LIO lag, not the chassis

STOPPING_DISTANCE_M = 0.0939    # CHASSIS, midpoint of the range above
STOPPING_DISTANCE_CARPET_M = 0.071    # wheels, 2 stops, 2026-08-21 drive logs
STOPPING_DISTANCE_WOOD_M = 0.088      # wood, tape, no-skid reading of the fit
STOPPING_DISTANCE_WHEELS_M = 0.079    # encoder-integrated, measure_fall_tau.py
DECEL_LINEAR_RADPS2 = 17.10     # the linear-model alternative; R^2 0.965
                                # vs 0.946 exponential, i.e. indistinguishable
MAX_BODY_SPEED_MS = 0.36        # at 11.65 V

# ---------------------------------------------------------------------------
# MOTOR DEADBAND (stiction) - measured, and previously NOT modelled at all
# ---------------------------------------------------------------------------
# `characterize.py` phase B1 pivots the tank at a commanded differential of
# +-N board counts per wheel and records what the WHEELS actually did. From
# `tank_spec.json`, with COUNTS_PER_RADPS 4.8886 so N counts is
# N / 4.8886 rad/s per wheel:
#
#   counts   commanded diff   measured diff   achieved
#      2         0.818            0.226        0.28      <- the deadband
#      3         1.227            1.376        1.12
#      4         1.636            1.645        1.01
#      5..20     2.046..8.182     2.028..8.143 0.99-1.00
#
# So a wheel commanded to about 0.41 rad/s from rest reaches about 0.11, and
# from roughly 0.6 rad/s upward the board tracks to 1%. That is start-up
# stiction / a minimum useful PWM, not a skid-steer knee: CLAUDE.md 16.7
# established it by noting the WHEELS, not just the yaw, fell short.
#
# WHY THIS MATTERS MORE THAN ITS SIZE SUGGESTS. Steering commands map to
# counts as  counts = w / (2 * YAW_GAIN) * COUNTS_PER_RADPS = 9.46 * w, so:
#
#   w < 0.053 rad/s   quantises to zero counts     - nothing happens at all
#   w < ~0.32 rad/s   under 3 counts               - heavily attenuated
#   w > ~0.32 rad/s   3 counts or more             - executes as commanded
#
# The bottom 16% of the W_MAX 2.0 steering range is therefore dead or badly
# attenuated on the real tank, and the simulator modelled all of it as
# perfectly linear. That is the fine-correction regime: a policy that holds a
# heading with small continuous corrections in sim finds, on hardware, that
# those corrections do not execute, so heading error accumulates until it
# commands something above the knee - which then over-corrects. Bang-bang
# control of a system that also has ~300 ms of pose lag oscillates.
#
# ONE MEASURED POINT IS NOT A CURVE. There is exactly one sample inside the
# deadband (2 counts) and one just outside it (3 counts); the shape between
# them is unmeasured, and CLAUDE.md 15.9 records the cost of reading a curve
# off one point. So the knee and the depth are RANDOMISED wide enough to
# contain the measurement and the uncertainty around it, on the same argument
# as the coast constants above: the ambiguity is smaller than the
# randomisation, so it cannot change what the policy learns.
# `measure_steering_response.py` measures the real curve in about ten
# minutes; narrow these once it has been run.
# The model is a two-point fit, because there are exactly two relevant
# measurements and it reproduces BOTH of them rather than splitting them:
#
#   |cmd| <= STICTION_FLOOR_RADPS   gain = STICTION_FRAC   (2 counts, 0.28)
#   floor .. knee                   gain ramps linearly
#   |cmd| >= STICTION_KNEE_RADPS    gain = 1.0             (3 counts, ~1.0)
#
# Below the floor there is NO measurement: 1 count is 0.205 rad/s and was
# never commanded, and under 0.5 counts the board quantises to zero anyway,
# so the sim already stops there. Holding the gain flat at STICTION_FRAC
# across 1 count is an interpolation, not a fact. A real motor more likely
# does nothing at all down there, which is HARSHER than modelled - so this
# choice is the optimistic one, and RAND_STICTION_FRAC reaching 0.15 is what
# covers the pessimistic reading.
STICTION_FLOOR_RADPS = 2 / COUNTS_PER_RADPS      # 0.4091, the measured point
STICTION_KNEE_RADPS = 3 / COUNTS_PER_RADPS       # 0.6137, first clean command
STICTION_FRAC = 0.28            # achieved / commanded at 2 counts, measured
RAND_STICTION_FRAC = (0.15, 0.70)   # achieved fraction at/below the floor
RAND_STICTION_KNEE = (0.80, 1.60)   # x STICTION_KNEE_RADPS, per episode

MECH_PULL_DEG_PER_M = 1.9       # leftward, both wheels commanded equally

# ---------------------------------------------------------------------------
# task parameters, RETRAIN_PLAN section G
# ---------------------------------------------------------------------------
CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ

# W_MAX RAISED 0.6 -> 2.0, and V_MAX DECOUPLED from it, 2026-08-20.
#
# The 0.6 was a free parameter that got frozen by being written down first:
# it was chosen so the whole (v, w) box stayed inside the linear region, and
# V_MAX was then DERIVED from it. The consequences, measured in chnages.md /
# aug20night.md:
#   - the drivetrain can counter-rotate at 4.29 rad/s; the policy was allowed
#     0.60 rad/s, i.e. 14% of the tank
#   - min turn radius at V_MAX was v/w = 0.52 m against a 0.25 m arrival
#     circle, so the tank PHYSICALLY could not curve into its own goal above
#     ~0.15 m/s. The orbiting was the policy correctly optimising a reward
#     that made tight turning expensive.
#
# THE TRAP when raising it: V_MAX used to be computed FROM W_MAX by
#     V_MAX = WHEEL_MAX_RADPS * WHEEL_RADIUS_M - 0.5 * W_MAX * TRACK_WIDTH_EFF_M
# Raising W_MAX through that formula silently drops V_MAX 0.3096 -> 0.1920,
# a 38% speed cut that would read as a regression. So V_MAX is now PINNED at
# the value the whole reward set and episode budget were tuned around.
#
# The corner of the box (V_MAX, W_MAX) now needs 10.85 rad/s per wheel and
# saturates; that is fine BY CONSTRUCTION: cmd_to_wheels scales BOTH wheels
# by one factor (never clips each), so v and w shrink together and the
# commanded turn RADIUS is preserved - the same rule safety.py applies on the
# robot. Checked arithmetic:
#   pivot in place  v=0, w=2.0:  3.82 rad/s per wheel, no saturation at all
#   v=0.3096, w=2.0:  scale 0.754, radius stays 0.155 m - comfortably inside
#   the 0.25 m arrival circle at any speed.
W_MAX = 2.0                     # rad/s
V_MAX = 0.3096                  # m/s, pinned; was WHEEL_MAX_RADPS *
                                # WHEEL_RADIUS_M - 0.5 * 0.6 * TRACK_WIDTH_EFF_M
V_MIN = -0.10                   # reverse, for extraction not travel

CMD_EMA = 0.8                   # cmd = 0.8 x cmd_prev + 0.2 x target

ARRIVAL_RADIUS_M = 0.25         # 0.15 is physically unreachable
SETTLE_V = 0.05                 # m/s, arrival also requires being nearly stopped
SETTLE_W = 0.2                  # rad/s
SETTLE_STEPS = 10

# WHICH SIDE OF THE TANK MUST FACE THE GOAL ON ARRIVAL, radians in the ROBOT
# frame, CCW positive, 0 = dead ahead. Set here rather than in tank_task.py
# because the deployment runtime (tank_runtime_v3.py) needs the identical
# value and imports this module but not the sim package.
#
#     0.0        FRONT faces the goal   <- default, and the camera case
#     +pi/2      LEFT side faces the goal
#     -pi/2      RIGHT side faces the goal
#     math.pi    REAR faces the goal    (backing into a dock)
#
# Read it as: at arrival the goal must sit at THIS bearing in the robot
# frame. Required on EVERY goal leg since 2026-08-20 (tank_task
# heading_task_frac 1.0). Changing this number changes what the policy is
# trained to do, so change it BEFORE training, not after.
ARRIVAL_FACE_OFFSET_RAD = 0.0

# ---------------------------------------------------------------------------
# EPISODE BUDGET - corrected 2026-08-13 after run 1
# ---------------------------------------------------------------------------
# Run 1 used 1500 steps (30 s) with 3-5 goals drawn uniformly from the room.
# Measured afterwards: the mean generated route is 9.88 m, which at V_MAX and
# the measured 1.09x path ratio needs 39.2 s. A PERFECT driver could finish
# only 34% of them. The policy was being graded on a clock it could not beat,
# which is where run 1's 76% timeout rate came from - not from driving slowly.
# Measured driving speed was 91% of V_MAX at the median.
#
# Two changes, both required. Longer episodes alone would still generate the
# occasional 15 m route; the route budget alone would shrink every episode to
# one or two goals and lose the multi-goal training L.5 asks for.
EPISODE_STEPS = 3000            # 60 s at 50 Hz
ROUTE_TIME_FRAC = 0.75          # plan to use 75% of the clock, leaving margin
                                # for detours, obstacles and re-planning
PATH_RATIO_EST = 1.15           # measured median 1.093; round up to be safe
GOAL_OVERHEAD_S = 1.05          # per goal: decelerate + settle hold + turn out

# ---------------------------------------------------------------------------
# sensing, RETRAIN_PLAN section D
# ---------------------------------------------------------------------------
N_RAYS = 32
RAY_MAX_M = 3.0
RAY_NOISE_STD_M = 0.0145        # measured; the old sim used 0.05, 3.4x too much
GRID_RES_M = 0.05               # collision and sensing grid
PLAN_RES_M = 0.10               # wavefront planning grid
BAND_Z_MIN = 0.07
BAND_Z_MAX = 0.35               # total height is 0.3048 m, not 0.50

# LOW-OBSTACLE CHANNEL, added 2026-08-17. A second set of rays reporting
# the nearest thing on the floor that sits BELOW the main band's floor: cables
# and socks the tank drives over, and the 0.033-0.07 m window of things that
# are tall enough to stop it but too short for the main band to see.
#
# Clipped at 1.5 m, and that number is physics rather than caution. The LiDAR
# is tilted 32 deg down, so its beam rings land on the floor at a spacing that
# grows with the SQUARE of distance: 11 mm apart at 0.4 m, 52 mm at 1.0 m,
# 447 mm at 3.0 m. Past about 1.5 m a small object simply falls between rings.
# Letting the channel claim range beyond that would have it report "clear"
# about ground it never sampled, which is precisely the failure that drove the
# tank through a bag on 2026-08-17.
LOW_RAY_MAX_M = 1.5

# THIN-OBSTACLE DETECTION PROBABILITY, added 2026-08-20.
#
# The simulator marches rays against ground truth, so a chair leg in front
# of a ray is hit on EVERY scan. The real L2 does not work that way: its
# beams are a rosette of rings, and a 3-5 cm leg is only intersected when a
# ring happens to cross it. Measured live 2026-08-19 - conveyor legs at
# 1.8 to 3.2 m were hit in 17% of scans.
#
# That matters because of the shared evidence rules. At OCCUPIED_AT 3.0 a
# surface hit every scan confirms in 4 scans (0.33 s), while one hit 1 scan
# in 5 needs about 16 scans (1.3 s). Tuning the braking margins against the
# sim's optimistic 4 would leave the real tank meeting thin obstacles a
# full second later than the policy expects, at 0.31 m/s, which is 0.3 m of
# unplanned approach. Thin obstacles are also the ones it can least afford
# to be late about: world_gen calls chair legs "the classic indoor-robot
# killer".
#
# 0.25 sits at the measured 17% plus margin. Applied to SENSING only; the
# leg stays fully solid to collision and clearance.
#
# PER CELL, NOT PER OBJECT - read this before quoting "one scan in five".
# The draw is independent for each cell, so an EXTENDED thin object is far
# easier to see than a lone one: a 4-cell table edge is hit somewhere along
# its length on 68% of scans and a 9-cell edge on 92%, while a single-cell
# chair leg really does sit at 25%. That is physically right - a rosette is
# much more likely to graze a 40 cm table edge than a 5 cm leg - and it is
# why the leg, not the edge, is the case this models.
THIN_HIT_PROB = 0.25

CLOUD_HZ = 12.0                 # real LiDAR rate
RAY_HOLD_STEPS = 4              # 50 Hz / 12 Hz, matches the real refresh

# POLICY DECIMATION, 2026-08-20 (chnages.md section 3). The policy now
# DECIDES at 12.5 Hz - one decision per sensor refresh - while the body
# still integrates at 50 Hz underneath (the action is held for
# POLICY_DECIM body steps, the EMA filters it per body step, exactly as
# the deployed 50 Hz loop holds a 12.5 Hz policy's output). Before this,
# 3 of every 4 decisions saw a byte-identical observation: redundant
# rollout cost and a 4x longer credit chain for nothing. The control rate
# now matches the deployed cloud rate, rollouts are ~4x cheaper, and the
# discount horizon is reasoned about in 80 ms policy steps - see the gamma
# note in train_v2.py.
POLICY_DECIM = 4                # body steps per policy decision
POLICY_DT = CONTROL_DT * POLICY_DECIM      # 80 ms
COLD_START_S = 5.54             # time for the real grid to reach steady coverage

# Observation latency (plan D 3.4). The measured chain is 60-210 ms of total
# age. The ray hold above contributes 0-80 ms; on top of it each episode
# draws an EXTRA delay of 1 or 2 whole refresh frames (80 or 160 ms), so the
# total age spans 80-240 ms, bracketing the measurement. Delivered as
# whole frames because that is how the real chain quantises too: the policy
# always sees a coherent past scan, never an interpolated one.
LATENCY_MS_RANGE = (80.0, 180.0)
LATENCY_FRAME_MS = 1000.0 * RAY_HOLD_STEPS / CONTROL_HZ      # 80 ms

# Fraction of episodes that start COLD: a few scans from the start pose (the
# measured 9/16 forward coverage) instead of the boot pivot scan.
#
# SET TO 1.0 ON 2026-08-20, on Pranav's direct instruction: "I don't want the
# tank to do the 2 turn pivot scan that fills the map. I want that removed
# from training." So NO training episode is handed a pre-swept map any more.
# Every episode now begins the way a robot dropped into an unknown room
# begins: it can see what is in front of it and nothing else, and the map
# fills in as it drives.
#
# What this changes, measured before and after:
#   - the forward fan used to read 99.6-99.98% observed at every level, so
#     the validity dims and every term multiplying by them were dead
#   - the tank now has to build its own map while driving, which is the
#     actual deployed situation between the boot scan and the first metre
#
# The pivot path is NOT deleted. SimOccupancyGrid.prefill(pivot=True) still
# exists and is still tested, because it is exactly the mechanism that seeds
# the map from a PRE-SCANNED ROOM (see "importing a known map" in
# TRAINING_EXPLAINED.md). Training simply stops using it.
#
# Consequence for deployment: startup_scan.py still pivots at boot on the
# real robot, so the tank arrives at its first step with a BETTER map than
# any training episode ever had. That direction of mismatch is safe - it is
# the same observation format carrying more true information - but it is a
# mismatch, so if you want the deployed robot to match training exactly,
# launch with --skip-scan.
COLD_START_FRAC = 1.0

# ---------------------------------------------------------------------------
# waypoints, RETRAIN_PLAN section C
# ---------------------------------------------------------------------------
LOOKAHEAD_1_M = 0.5
LOOKAHEAD_2_M = 1.2

# ---------------------------------------------------------------------------
# domain randomisation, RETRAIN_PLAN section M
# ---------------------------------------------------------------------------
RAND_TAU_SCALE = (0.7, 1.4)     # both rise and fall, keeps the asymmetry
RAND_TRACK_WIDTH = (0.95, 1.05)
RAND_YAW_GAIN = (0.8, 1.25)     # carpet versus hard floor
RAND_BATTERY = (0.85, 1.0)      # scales the wheel speed ceiling

# THE L2 READS LONG. Measured 2026-08-17, tank_range_accuracy.json, against a
# tape: `range_scale` 1.0649 (a 4.31 m tape span read as 4.58 m), with the
# file's own verdict recorded as FAIL. TANK_SPEC.md carries the same 1.065 to
# 1.070. The sim casts exact rays, so until 2026-08-22 the policy trained
# believing ranges were true and would deploy on ranges 6.5% long - at the
# 3.0 m clip that is 20 cm of phantom extra room, and it is one-sided: every
# obstacle looks FURTHER than it is, so a policy tuned on exact ranges brakes
# late on every one of them.
#
# Randomised rather than corrected, deliberately. Setting the sim to 1.065
# would only move the error, and would bake in a constant that was measured
# once on one surface at one temperature - CLAUDE.md 12.2's rule. Spanning
# 1.00 to 1.10 brackets both a perfect sensor and one rather worse than the
# one measurement, so the policy cannot depend on any particular value and
# has to keep margin that survives all of them.
#
# WHAT THIS MODELS AND WHAT IT DOES NOT. It scales the ranges the POLICY
# READS. On the robot the same long returns also fill the map, so the planner
# sees a room 6.5% too big - but FAST-LIO's odometry comes from that same
# LiDAR and is scaled with it, so the map is close to a uniformly scaled copy
# of reality and stays self-consistent for planning. What does NOT scale is
# the tank itself: its footprint and stopping distance are in true metres. So
# the residual error is exactly "obstacles and gaps look further and wider
# than they are", which is what scaling the ray read reproduces. Collision
# and clearance stay on TRUE geometry, as privileged shaping should.
RAND_RANGE_SCALE = (1.00, 1.10)

# Mechanical pull, modelled as a YAW-RATE bias proportional to body speed:
#     w = yaw_gain x (wr - wl)  +  yaw_pull x v
# The earlier wheel-speed-bias model (+-0.04 rad/s added before quantisation)
# was broken by the int8 board: the bias was smaller than the 0.2046 rad/s
# quantisation step, so each episode realised either NO pull or a full-count
# 5x pull, never the measured smooth +1.9 deg/m. The pull is track slip, not
# a command error, so it belongs in the body after the board - where the
# board's own 1% speed loop cannot cancel it, exactly as on the real floor.
# Measured +1.9 deg/m = +0.0332 rad/m sits inside the range.
RAND_YAW_PULL = (-0.06, 0.06)   # rad of yaw per metre travelled, per episode

# Pose drift (plan K 4.1 / M): FAST-LIO's believed pose drifts against
# reality. Per-episode random-walk sigma, applied per control step to the
# BELIEVED pose only - the reward and collision always use the true pose.
RAND_POSE_DRIFT_XY = 0.001      # m / sqrt(step), max; per-episode U(0, max)
RAND_POSE_DRIFT_YAW = 0.0002    # rad / sqrt(step), max

# ---------------------------------------------------------------------------
# POSE LAG - the channel the sim did not delay at all until 2026-08-23
# ---------------------------------------------------------------------------
# The ray block has carried a modelled age since the fan landed
# (LATENCY_MS_RANGE), but `believed_pose()` returned the TRUE pose plus a
# drift walk - a walk worth 0.63 deg of yaw over a whole 3000-step episode.
# So in simulation the robot knew its heading essentially perfectly and
# instantaneously, and the policy could close a heading loop as tightly as
# it liked.
#
# On the robot it cannot. Measured end to end (CLAUDE.md 16.1, and the
# 2026-08-21/22 drive logs):
#
#   FAST-LIO estimator lag        ~218 ms   7.2-7.8 cm short at 0.345 m/s
#   yaw still catching up after a cut  3.89 / 3.91 / 4.78 deg
#   /Odometry publish interval    median 80 ms, p90 100-168, max 410
#   loop sampling quantisation    0 to one publish interval
#   -> pose age at the policy     ~45 ms best, ~300 ms typical, ~800 ms worst
#
# WHY IT MATTERS FOR TURNING, in one line: a heading estimate `tau` seconds
# old under-reads a turn by `w * tau`, so at W_MAX 2.0 rad/s a 300 ms lag is
# 34 deg of rotation the policy cannot see until it has already happened.
# That is an overshoot the sim never charged for and never taught it to
# lead. It compounds, because the faster it turns the more it under-reads.
#
# Modelled as a pure transport delay in BODY steps, drawn per episode and
# fixed for the episode - the same shape as the ray `delay`. The measured
# distribution is wide and skewed, so the range is wide: 2 steps is 40 ms
# (a good scan, sampled immediately) and 20 steps is 400 ms (a late scan
# during a replan stall). Nominal evaluation pins POSE_LAG_STEPS_NOMINAL.
POSE_LAG_STEPS_RANGE = (2, 20)        # body steps at 50 Hz, i.e. 40 to 400 ms

# ---------------------------------------------------------------------------
# PROPRIOCEPTION LAG - obs 13/14, and the largest measured sim-to-real gap
# ---------------------------------------------------------------------------
# In simulation obs[13] and obs[14] are `dyn.v` and `dyn.w`: the exact,
# instantaneous, noise-free true body velocities, the same tensors the
# integrator uses. They were the only two channels in the whole 258-dim
# vector with neither delay nor noise.
#
# On the robot they are neither exact nor instantaneous nor measured.
# `control_node_v3.BridgeActuator.wheel_speeds()` returns `self._est`, a
# first-order lag applied to the last COMMANDED wheel speeds, and the
# encoder read sitting beside it is labelled "telemetry only, never fed
# forward". Measured over the 2026-08-21/22 drive logs, on driving steps
# commanding more than 1.0 rad/s:
#
#     commanded    what the policy is TOLD    what the chassis DID
#       1.46              1.32                      0.25
#       1.52              1.41                      0.51
#       1.63              1.46                      0.52
#       1.41              1.36                      1.05
#
# and by cross-correlation the modelled signal LEADS the chassis by
# 263-386 ms. So the policy believes it is turning at 1.3-1.5 rad/s while
# the tank turns at 0.25-1.05, and believes it a third of a second early.
# Combined with a pose that lags ~150 ms, the heading loop is closed on
# about 450 ms of phase error. That is what a 25-50 deg median overshoot
# (p90 85-165 deg, worst measured 214 deg) is made of.
#
# THE FIX IS ON BOTH SIDES, and the robot side is the important half:
# the ENCODERS, unused, track the chassis at gain 0.79-1.01 with r >= 0.94
# and only 110-214 ms of lag once smoothed over +-150 ms. They were
# dismissed on 2026-08-19 for reading garbage per tick, and they do - the
# board batches its registers, so 17-31% of individual ticks read a track
# as stopped even during a pivot that delivered 96% of its commanded
# rotation. Per tick they are unusable; integrated over 150 ms they are the
# best proprioception this robot has. See `--vel-source encoder`.
#
# So the sim now models what a FIXED robot supplies - an encoder-derived
# estimate, late and slightly low - rather than either the truth it used to
# hand over or the fiction the robot currently computes.
VEL_LAG_STEPS_RANGE = (5, 12)         # 100 to 240 ms, the measured band
VEL_LAG_STEPS_NOMINAL = 8             # 160 ms
VEL_LAG_DEPTH = VEL_LAG_STEPS_RANGE[1] + 1
RAND_VEL_OBS_GAIN = (0.79, 1.01)      # measured encoder-vs-chassis slope
VEL_OBS_LEAD_MS_MODELLED = 300.0      # what the CURRENT robot does instead
POSE_LAG_STEPS_NOMINAL = 8            # 160 ms, near the measured median
POSE_LAG_DEPTH = POSE_LAG_STEPS_RANGE[1] + 1
POSE_LAG_MEASURED_MS = 300.0          # typical, for the record

# Planner replan cadence (plan B.1: "cheap enough to replan every ~2 s").
REPLAN_PERIOD_S = 2.0


def _check_lidar_geometry() -> None:
    """The ray origin must land where the LiDAR physically is.

    sensor_fan.SENSOR_FORWARD_OFFSET_M is measured from the CENTRE OF
    ROTATION (pivot circle fit). BODY_OFFSET_X_M places the chassis box
    relative to that same point. Their difference is the LiDAR's distance
    ahead of the chassis centre, which Pranav tape-measured at 0.09 m.
    Checked here so that changing either constant alone fails loudly.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import sensor_fan as _FAN
    got = _FAN.SENSOR_FORWARD_OFFSET_M - BODY_OFFSET_X_M
    if abs(got - LIDAR_AHEAD_OF_CHASSIS_CENTRE_M) > 1e-6:
        raise AssertionError(
            f"LiDAR geometry inconsistent: sensor offset "
            f"{_FAN.SENSOR_FORWARD_OFFSET_M:+.4f} (from the rotation centre) "
            f"minus body offset {BODY_OFFSET_X_M:+.4f} gives {got:.4f} m "
            f"ahead of the chassis centre, but the tape says "
            f"{LIDAR_AHEAD_OF_CHASSIS_CENTRE_M:.4f} m. Fix one of the three.")


_check_lidar_geometry()


def summary() -> str:
    return (
        f"tank: {LENGTH_M:.4f} x {WIDTH_M:.4f} m, radius {FOOTPRINT_RADIUS_M:.4f} m\n"
        f"body offset {BODY_OFFSET_X_M:+.4f} m, swept radius "
        f"{SWEPT_RADIUS_M:.4f} m, LiDAR {LIDAR_AHEAD_OF_CHASSIS_CENTRE_M:.4f} m "
        f"ahead of the chassis centre\n"
        f"wheels: r={WHEEL_RADIUS_M} virtual, max {WHEEL_MAX_RADPS:.3f} rad/s\n"
        f"speed: V_MAX {V_MAX:.4f} m/s, V_MIN {V_MIN}, W_MAX {W_MAX} rad/s\n"
        f"lag: rise {RISE_TAU_KNOTS[-1][1]} s at speed, fall {FALL_TAU_S} s\n"
        f"yaw gain {YAW_GAIN}, effective track {TRACK_WIDTH_EFF_M} m"
    )


if __name__ == "__main__":
    print(summary())
