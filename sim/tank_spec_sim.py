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
# TAPED 2026-11-03 by Pranav with the enclosure on, Mid-360 fitted: 11.5 x 8 x 18 in.
LENGTH_M = 0.2921               # 11.5 in
WIDTH_M = 0.2032                # 8 in
BARE_BODY_WIDTH_M = 0.1905      # 7.5 in, what is provably on the floor; clear_footprint's width
# TAPED 2026-09-08: 17 in, floor to the top of the camera stack. It read
# 0.3048 (12 in, LiDAR only) until then, and the tank grew when the gimbal,
# the RealSense and the riser that lifts the lens clear of the LiDAR went on.
# HEIGHT is not LENGTH: they agreed at 12 inches by coincidence and the
# coincidence has now ended, which is exactly what self_mask 30S.1 warned
# would one day happen. Nothing in the 2D collision path reads this - the
# footprint is a rectangle in plan - so what it decides is the SENSING LID
# (ray_extractor.BAND_Z_MAX, pinned against this) and the camera self mask.
HEIGHT_M = 0.4572               # 18 in, floor to the top, gimbal tower included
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
#
# +0.021 FROM 2026-11-03, Mid-360 and enclosure fitted. Tape: LiDAR 8.0 cm ahead of the chassis
# centre. Drive 5 pivot fit: LiDAR 10.1 cm ahead of the turning point. So the chassis centre sits
# 2.1 cm AHEAD of the turning point, and the sign has flipped from the L2 robot's -0.0325 above.
# Everything said above about the rear corner being the wide one is therefore about that robot.
BODY_OFFSET_X_M = 0.021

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
LIDAR_AHEAD_OF_CHASSIS_CENTRE_M = 0.0800     # Pranav's tape, 2026-11-03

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
#
# REPLACED 2026-11-03 BY FLOOR MEASUREMENTS. The old table, (2.05, 0.201), (5.11, 0.161),
# (8.18, 0.061), was taken with the tracks in the air and read 98 ms at 7 rad/s, which trained
# 61-162 ms against 160-180 measured on the floor, so a hard start was outside training. On the
# floor tau hardly moves with speed. Drives 3, 4 and 5, wheels, on the log's own clock, with the
# dead time below fitted beside it (tools/mid360/edges.py, MID360_PLAN 7 and 8.10):
#
# REFIT 2026-11-04 against the chassis on one clock, through the chain that will run (CMD_EMA 0.5 and the
# push), with CMD_DEAD_STEPS 5, FALL_TAU_S 0.14 and TRACK_SLACK_RAD 0.55, through this class. Real / sim:
#   first motion, same way    82 / 120      63% same way   232 / 220
#   first motion, reversal   324 / 320      63% reversal   504 / 480-500, by what stopped before it
#   37% on a stop            251 / 260      turn after it  24.4 / 25.5 deg
# (MID360_PLAN 8.14.) The three knots keep the 15 ms steps the floor drives showed; only the pivot is fitted.
RISE_TAU_KNOTS = (
    (2.81, 0.175),              # reverse
    (3.82, 0.190),              # pivot, the fitted one
    (7.04, 0.205),              # forward
)

# WHEEL DEAD TIME, new 2026-11-03. On every start and stop nothing happens for 70-110 ms after
# the command changes, on both straight and pivot, and the sim had none. Replaying the real
# commands through this model, the gyro answered 140-160 ms late with no setting of tau able to
# absorb it (MID360_PLAN 8.3). Cause not known: board, backlash or track slack. The encoder read
# of it is on one clock, so the wheel-log clock doubt cannot touch it, but the same doubt says
# the chassis figure could be 40-80 ms different, hence a range wider than the encoders' own.
CMD_DEAD_STEPS_RANGE = (3, 7)   # body steps at 50 Hz, 60-140 ms
CMD_DEAD_STEPS_NOMINAL = 5      # 100 ms, refit 2026-11-04 with the knots above
CMD_DEAD_DEPTH = CMD_DEAD_STEPS_RANGE[1] + 1
# The encoders see the shaft before the body answers: wheels reach 63% 25-50 ms ahead of the gyro on
# one clock (MID360_PLAN 8.14), so the motor side reads the dead-time ring this many steps sooner.
MOTOR_EARLY_STEPS = 2

# TRACK SLACK, new 2026-11-04. A DISTANCE, not a time: on a reversal the wheels travel 0.53-0.59 real
# radians (6 of 8 moves, 1.5 cm of track) before the body turns at all, against 0.04 going the same way,
# and it adds 243-272 ms on every command setting (MID360_PLAN 8.14). The encoders read that travel as
# speed, which is why obs 13/14 come from the motor side here rather than from the body.
# 0.57 real rad is 0.355 of the virtual radians used everywhere in this file (3177 counts a turn
# against a real 1980). Whether a straight-line reversal has the same slack is assumed, not measured.
# THE MODEL NEEDS MORE THAN THAT: 0.55, fitted to when the body answers. The real wheels start up to 100 ms
# later on a reversal than on a same-way start and this motor side does not, so it would otherwise close
# the slack early. So this is a fit to the delay, about 1.5x the wheel travel measured, not a length.
TRACK_SLACK_RAD = 0.55
RAND_TRACK_SLACK = (0.75, 1.25)     # one evening, one floor, and it may change if anything is tightened

# THE PUSH, the twin of cmd_lead.CommandLead (the robot runs that one; verify_fixlists pins the pair).
# It sits between the command and the wheels. Measured with CMD_EMA 0.5, MID360_PLAN 8.14.
CMD_LEAD_GAIN_UP = 1.2
CMD_LEAD_GAIN_DOWN = 0.6
CMD_LEAD_TAU_S = 0.06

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
# ---------------------------------------------------------------------------
# MASS - 2.8 kg when everything below it was measured, 3.6 kg now
# ---------------------------------------------------------------------------
# THERE IS NO MASS TERM IN THE DYNAMICS AND THAT IS DELIBERATE, so these two
# numbers are not inputs to anything - they are the PROVENANCE of every
# constant in this section. `sim/tank_dynamics.py` says it plainly: "Mass is
# not a parameter here: it is already baked into the time constants and the
# yaw gain, which were measured on the loaded 2.8 kg robot." So a mass change
# does not move a knob; it invalidates measurements.
#
# 2026-09-07: Pranav added payload on the second layer, shifted forward toward
# the LiDAR. Bare chassis 1.4 kg, additions now 2.2 kg (TANK_SPEC.md records
# 1.4 + 1.4 = 2.8 for the old configuration).
#
# 2026-11-04: NOT WEIGHED, there is no scale. Pranav's estimate is about 500 g over the 3.0 kg this
# read, with the enclosure, the Mid-360 and the 3S pack on. The rise, the fall and the dead time were
# fitted on that same robot the same day (MID360_PLAN 8.14), so the estimate moves none of them. It
# only centres the range below, which is +-0.5 kg because the middle of it is a guess.
MASS_KG = 3.5                   # the robot as it drives TODAY, estimated
MASS_RANGE_KG = (3.0, 4.0)      # and how much it could be
MASS_MEASURED_KG = 3.5          # what the timing constants below were measured at, estimated too
MASS_RATIO = MASS_KG / MASS_MEASURED_KG          # 1.071

# THE RANGE IS THE POINT, not the nominal. Set 2026-09-08 on instruction: the
# tank is about 3 kg and carries between 2.5 and 3.3 depending on what is
# bolted to it. Since mass is not a parameter here, the way to "train against
# 2.5 to 3.3 kg" is to make the RANDOMISATION cover that span - which is what
# `RAND_TAU_SCALE` below now derives, rather than being typed.
MASS_SCALE_RANGE = (MASS_RANGE_KG[0] / MASS_MEASURED_KG,
                    MASS_RANGE_KG[1] / MASS_MEASURED_KG)     # 0.893 to 1.179
#
# WHAT IS AND IS NOT ADJUSTED FOR IT, because guessing here is worse than
# saying so. Only the COAST has a physical model clean enough to extrapolate,
# and even that one is bracketed rather than moved:
#
#   the coast          BRACKETED by widening RAND_TAU_SCALE. See its note.
#   yaw gain           NOT adjusted. More weight means more normal force and
#                      more track friction, and the direction of the effect on
#                      a skid-steer gain is not obvious. RAND_YAW_GAIN already
#                      spans +-25%, which is wide.
#   stiction           NOT adjusted. RAND_STICTION_FRAC spans 0.55 to 1.00.
#   top speed          NOT adjusted. The board closes its own speed loop to 1%
#                      (confirmed four times), so it holds speed against load
#                      until it saturates.
#   BODY_OFFSET_X_M    NOT ADJUSTED, AND THIS IS THE ONE THAT NEEDS THE BENCH.
#                      It is the PRESSURE CENTRE, and mass added high and
#                      FORWARD moves it forward, which grows SWEPT_RADIUS_M,
#                      which sizes spawn and goal placement and the collision
#                      rectangle. A rough estimate - 0.8 kg landing 0.09 m
#                      ahead of it - is a 2 cm shift and a 7% larger swept
#                      circle, but that depends entirely on a lever arm nobody
#                      has measured, so it is NOT applied. The five-minute
#                      test is a 360 deg pivot over a floor marker (CLAUDE.md
#                      14.9 is how the current value was obtained).
#
# THE BENCH RUN THAT REPLACES ALL OF THIS: measure_coast_3way.py and
# characterize.py at the new weight, plus the pivot-marker test. Until then
# the randomisation carries the uncertainty, which is CLAUDE.md 16.3's rule -
# an unresolved question smaller than the domain randomisation already applied
# cannot change what the policy learns.

# 0.18 ON 2026-11-03, REFIT TO 0.14 ON 2026-11-04 (see RISE_TAU_KNOTS). The stop has the dead time in front of it, so tau alone must not
# carry the whole coast or it is counted twice. CMD_DEAD 80 ms + 180 ms x 0.36 m/s = 9.4 cm, the
# same chassis coast as before and inside the 8.4-11.1 cm taped on WOOD above, which is the only
# floor this AMR will drive. The wheels alone read 150-170 ms; the difference is the skid.
FALL_TAU_S = 0.14               # CHASSIS, on wood, CMD_DEAD_STEPS in front of it, refit 2026-11-04 above
FALL_TAU_S_2026_11_03 = 0.18    # before the refit, with the 80 ms dead time and CMD_EMA 0.8
FALL_TAU_S_2026_08_22 = 0.2609  # the same coast with no dead time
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
# MOTOR DEADBAND (stiction) - MEASURED AT THE CHASSIS 2026-08-23
# ---------------------------------------------------------------------------
# SUPERSEDED ONCE ALREADY. The first version of this block, written earlier
# the same day, modelled a 28% deadband across 1 and 2 counts on the strength
# of a single row of `characterize.py` phase B1. A direct chassis measurement
# the same evening disagreed, and the direct one wins. The history is kept
# because the reason the first number was wrong is the useful part.
#
# WHAT WAS MEASURED (measure_steering_response.py phase C: command a known
# pivot, a human reads the angle off the floor with a protractor, the
# encoders are read as cumulative counts either side of the window):
#
#   counts  expected  tape  enc   tape/exp  enc/exp
#      1       95      70    80      74%      84%
#      2       95     105    93     110%      98%
#      3       89      90    92     101%     103%
#      5       95      80    94      84%      99%
#      9       86      83    86      97%     100%
#
#   tape     mean 0.93  sd 0.13     <- a hand protractor on a pivoting tank
#   encoder  mean 0.97  sd 0.07     <- 2x tighter, and it agrees on the mean
#
# So: 2 counts and up deliver 98-103%, mean 100%. ONE count delivers 84%.
# That is a real deadband and it is one count wide, not two, and it is 84%
# deep, not 28%.
#
# EXPECTED IS AGAINST THE QUANTISED COMMAND, not the raw one. The board takes
# an integer count, so at these rates rounding alone moves the answer up to
# 6%; scoring against the raw nominal makes an obedient tank look like it
# under-delivers at some rates and over-delivers at others, which is exactly
# what the first pass of this analysis did.
#
# WHY THE OLD 28% LOSES, and it is not just "newer". It came from ONE row of
# `tank_spec.json`, cmd_diff 2, and that row derives an effective track width
# of 0.2326 m where every other row in its own table lands within 4% of
# 0.1665 - a +40% outlier - off a rotation of 4.3 degrees. Today's rotations
# were 70 to 105 degrees, five trials, two instruments that agree to 5%.
# A 4.3 degree rotation is at the edge of what that method resolves, and the
# track-width outlier is the table telling you so.
#
#   > The rule: when two measurements disagree, look for the one whose own
#   > internal consistency check fails. It is usually there, and it is more
#   > decisive than which one is newer.
#
# WHAT THIS MEANS FOR THE POLICY, stated plainly because an earlier draft of
# CLAUDE.md 17.1 got it wrong: the fine-steering range is NOT dead. Only
# commands under about 0.21 rad/s of yaw - one board count - fall short, and
# only to 84%. The deadband is a real but minor effect, not one of the
# reasons the tank cannot hold a heading.
#
# SUPERSEDED 2026-11-04 by the table below. The 84% came from holds up to 15 s on carpet at 2.8 kg, and
# the number thrown out above as a measurement error (28% at 2 counts) is close to what 2 s holds read
# today. They can both be true if a long hold breaks free, which is not tested. 2 s is the one that
# matters to a policy deciding every 80 ms.
#
# WHAT A WHEEL DELIVERS, by counts, wood, enclosure on, 12.27 V, 2 s holds, mean of both ways
# (measure_steering_response.py, MID360_PLAN 8.14). A pivot has to drag both tracks sideways. A track
# that only has to roll does not:
#
#   counts                 1      2      3      4      5      6      8
#   pivot                 3%    15%    20%    42%    85%    98%    99%    n 2 each
#   straight             57%    54%    79%    97%    98%    99%    99%    n 2 each, 0-113% at 1 count
#
# Rolling at 2.5 rad/s with a differential on top, 2, 3 and 4 counts delivered 101, 102 and 97%, so
# above the table's top nothing is lost. 1 count there read 35%, on one trial, not modelled.
DEAD_ZONE_COUNTS = (1, 2, 3, 4, 5, 6, 8)
DEAD_ZONE_PIVOT = (0.03, 0.145, 0.20, 0.42, 0.85, 0.98, 1.0)
DEAD_ZONE_STRAIGHT = (0.565, 0.535, 0.79, 0.97, 1.0, 1.0, 1.0)
RAND_DEAD_ZONE_SCALE = (0.8, 1.25)      # widens or narrows it per episode; n is small

# measure_steering_response.py reads these four to say whether a sweep fits inside training.
STICTION_FLOOR_RADPS = 1 / COUNTS_PER_RADPS      # 0.2046, the 1-count command
STICTION_KNEE_RADPS = 6 / COUNTS_PER_RADPS       # 1.227, the pivot table's 98%
STICTION_FRAC = DEAD_ZONE_PIVOT[0]
# ONE TRIAL at one count, so the range is wide. It contains the measurement
# comfortably and keeps a harsher tail, but it deliberately does NOT reach
# down to the retired 0.28: covering a number whose own table contradicts it
# would train the policy against a machine that does not exist. If the deep
# deadband ever needs covering, `--phase a` resolves it at low noise.
RAND_STICTION_FRAC = (0.0, 0.2)
RAND_STICTION_KNEE = RAND_DEAD_ZONE_SCALE
STICTION_FRAC_RETIRED_2026_08_23 = 0.28   # the characterize.py phase B1 row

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

# 0.8 until 2026-11-04, when the real chassis was timed through four settings on one clock (MID360_PLAN
# 8.14): with the push below, 63% of a turn comes at 232 ms against 358, and the turn after a stop is 24
# deg against 35. Nothing measured ever said why 0.8 was chosen; it came with the first Isaac navigator.
# A policy trained on one setting is not valid on another, because obs 15/16 carry this filter's state.
CMD_EMA = 0.5                   # cmd = 0.5 x cmd_prev + 0.5 x target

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
RAY_NOISE_STD_M = 0.007         # Mid-360, floor spread 5-7 mm, an upper bound. L2 was 0.0145
GRID_RES_M = 0.05               # collision and sensing grid
PLAN_RES_M = 0.10               # wavefront planning grid
# 5 CM, Pranav's choice 2026-11-03. Floor returns have gone by 3 cm on the wood floor (MID360_PLAN
# 8.10), against 2.3 cm RMS on the L2, which is what set the old 7 cm. It closes most of the trap
# between the 3.3 cm belly and the band floor, and moves the limit ahead from 1.50 m to 1.66 m.
BAND_Z_MIN = 0.05
BAND_Z_MAX = 0.505               # MIRROR of ray_extractor.BAND_Z_MAX; the
                                # tank is HEIGHT_M 0.4318 tall and this passes
                                # an overhang only if it leaves 4.8 cm of
                                # headroom. Read by sim/room_eval.py alone -
                                # world_gen has no ceiling and `visible()` no
                                # upper bound, so the TRAINING world has no
                                # overhangs and this lid is not in the
                                # observation the policy learns from.

# ---------------------------------------------------------------------------
# THE SAFETY VETO, MIRRORED FROM THE ROBOT (2026-08-27)
# ---------------------------------------------------------------------------
# On the tank a referee sits between the policy and the wheels. safety.py
# case 5 (line 280) says: if any ray in the forward arc reads closer than
# `stop_distance`, DELETE the forward component of the command and keep the
# pivot. The policy is overruled and never told.
#
# The simulator had no such referee: whatever the policy asked for went
# straight to the wheels. So the policy learned habits in a world where its
# commands always execute, and deployed into one where they are silently
# edited - and the specific failure that produces is the one measured all
# through section 22.12. Nose-on to an obstacle the tank pivots and pivots
# and never resolves, because it is asking for forward, forward is being
# removed, and A PIVOT CANNOT CHANGE THE DISTANCE TO THE THING IN FRONT OF
# IT. Measured inside 0.35 m before the planner fix: 20% of steps driving at
# +0.026 m/s. The policy had no way to know the veto existed.
#
# This matters more at ROOM_MIN_M 1.8 than it ever did at 3.0: in a 7 m room
# a wall is rarely inside 0.30 m, and in a 2.4 m corridor it is constantly.
#
# Both values are MIRRORS, not new numbers, and nothing imports across the
# sim/deployment boundary in either direction (tank_spec_sim must load on the
# Jetson without safety.py, and safety.py is deliberately dependency-free).
# They are pinned equal to their originals by verify_fixlists, the same way
# LOW_CHANNEL_ENABLED is - see CLAUDE.md 22.6.
#
#   STOP_DISTANCE_M       == tank_api.RuntimeConfig.stop_distance   (0.30)
#                            which is what actually reaches the layer;
#                            safety.SafetyConfig's own default is shadowed
#                            every step (CLAUDE.md 20.7b)
#   SAFETY_ARC_HALF_DEG   == control_node_v3.FORWARD_ARC_HALF_DEG   (45.0)
#
# The ARC ITSELF is derived from the ray angle table at import in
# tank_task.py, never typed: a 16-ray literal survived into a 63-ray fan
# once already and left the emergency stop watching the right flank while
# the tank drove into a wall (CLAUDE.md 15.3 item 3).
STOP_DISTANCE_M = 0.30
SAFETY_ARC_HALF_DEG = 45.0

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

# ---------------------------------------------------------------------------
# THE LOW CHANNEL IS OFF, AND IT MUST MATCH THE ROBOT (2026-08-24)
# ---------------------------------------------------------------------------
# The deployed low channel was reading the FLOOR. `_accumulate_low` kept every
# return with 0.0 < z < BAND_Z_MIN, and the floor plane is fitted to z = 0, so
# half of every floor return landed in the band; three scans confirmed it and
# the whole visible floor became a low obstacle. Measured on the real drive
# logs it fired on 80-96% of fan readings, median 0.525 m, on 98-100% of the
# dead-ahead rays, and it kept firing with the tank PARKED.
#
# THIS SIMULATOR HAS NO FLOOR - `world_gen.low_visible()` returns only the low
# boxes it placed - so in training the channel read "nothing low within 1.5 m"
# on 97.3% of fan rays. Fifty of the 258 observation dims were therefore a
# CONSTANT in training and a permanent all-around near-field hazard on the
# robot. Ablated on the real observations they were worth 0.39-0.43 rad/s rms
# of yaw command; closed loop on an open floor with a goal 2 m straight ahead,
# same policy and same timing, model_3000 rotated 15 deg with the channel
# silent and 169 deg with the measured floor profile.
#
# The robot's channel is now OFF by default (ray_extractor_v2.LOW_Z_MIN_M),
# and this flag has to track it, because a policy trained against a channel
# the robot does not send is the whole fault repeating with the sign flipped.
# `verify_fixlists` asserts the two agree; they cannot be a shared import
# because ray_extractor_v2 has to load on the Jetson without the sim package.
#
# TO TURN IT BACK ON, in this order:
#   1. fix the LiDAR mount so the residual floor tilt is under 0.5 deg
#      (CLAUDE.md 20.14 - it has now drifted twice and wants threadlock),
#      and confirm it with dump_near_field.py
#   2. run the robot with --low-channel and check spot_check/dump_near_field
#      report an empty channel on an EMPTY floor
#   3. raise LOW_HEIGHT_M here: the channel can only serve 0.050-0.070 m
#      (above the floor's 2 sigma, below the main band's floor), and the
#      current 0.004-0.030 m boxes are ALL below what the sensor can
#      resolve, so training on them teaches a discrimination that does not
#      physically exist
#   4. model the floor's false-positive residual here, or the sim is once
#      again cleaner than the robot
#   5. set this True and retrain
LOW_CHANNEL_ENABLED = False


# ---------------------------------------------------------------------------
# THE GIMBAL AND ITS CAMERA - two flags, and they are independent on purpose
# ---------------------------------------------------------------------------
# A pan-tilt depth camera fills the one hole the 258-dim observation cannot:
# `world_gen` makes 3 to 6 percent of every room's solid cells FULLY
# COLLIDABLE AND ABSENT FROM EVERY LIDAR RAY (sim/camera_sim.py's docstring
# tabulates it per level), because `visible` is `height >= band_lo` while
# `solid` is `height > GROUND_CLEARANCE_M`. The 63 LOW-channel dims are the
# constant 1.0 on both sides today, so the camera needs no new dims for its
# ranges - it needs dims for WHERE IT IS POINTING, and that is what the tail
# block below is.
#
# WHY TWO FLAGS AND NOT ONE, and this shape is the whole design:
#
#   GIMBAL_ENABLED      False -> OBS_DIM 258 and 2 actions, BYTE-IDENTICAL to
#                                today. `checkpoints/2026-08-30_15-40-11/
#                                model_4000.pt` loads and steps unchanged.
#                       True  -> OBS_DIM 258 + GIMBAL_OBS_N, and 4 actions,
#                                and the camera folds into the low channel.
#
#   GIMBAL_POLICY_AIMS  False -> the gimbal runs `gimbal.sweep_angles`, the
#                                scripted sweep both sides import (phase A)
#                       True  -> the gimbal is driven by actions 2 and 3
#                                (phase B)
#
# THE ACTION COUNT AND THE OBSERVATION WIDTH ARE IDENTICAL IN BOTH PHASES.
# That is not tidiness, it is the warm start: phase B resumes from phase A
# with a plain `--resume_ckpt` and NO INPUT SURGERY. CLAUDE.md section 5
# records that cross-task input-surgery warm starts were declined on this
# project on plasticity grounds - "cheap tasks, plasticity risk" - and this
# design means the question never has to be reopened. Phase A also stays
# DEPLOYABLE on its own if phase B does not beat it, which a design that only
# works once the policy aims does not.
#
# The two gimbal action columns are IGNORED in phase A - not merely unused,
# but excluded from `action_rate` and `action_oob` too, because charging the
# policy for the jitter and the magnitude of two outputs nothing reads prices
# garbage. `sim/tests/test_tank_task.py` group 16 pins that two different
# gimbal action values give a byte-identical trajectory in phase A and
# different gimbal angles in phase B, which is what proves the switch
# actually switches.
GIMBAL_ENABLED = False
GIMBAL_POLICY_AIMS = False


# ---------------------------------------------------------------------------
# GIMBAL LATENCY - measured 2026-09-07, and it was not modelled at all
# ---------------------------------------------------------------------------
# `sim/gimbal_sim.step_towards` moves the gimbal toward its target at the rate
# limit with ZERO dead time, and `obs_block` then hands the policy the exact
# angle it just computed. The policy therefore trained against a camera that
# points where it is told, instantly, and always knows exactly where it is
# looking. The robot does neither.
#
# MEASURED on the real ST3215 pan-tilt over the Pi's GPIO UART, 2026-09-07,
# `measure_gimbal.py --phase afbcs` (see tank_gimbal_calib.json):
#
#     command to first REPORTED motion   0.120 to 0.180 s over 4 bench runs
#                                        and 2 independent traces, both axes
#     feedback frame period              0.0557 s  (17.97 Hz, steady)
#     Pi to Jetson hop                   3.2 to 14.0 ms round trip, direct
#
# TWO RANGES, NOT ONE, because the two halves fail differently and modelling
# only one leaves the other as the gap. This is CLAUDE.md 17.2 and 17.3
# arriving together on a new device: 17.2 is a late POSE, where the command
# acts on stale state, and 17.3 is a fictional PROPRIOCEPTION, where the
# policy cannot see what actually happened. Both cost weeks.
#
# ACTUATION LAG. The measured "first reported motion" already contains up to
# one feedback period of reporting delay, so the true command-to-motion time
# is `T - [0, 0.0557]`. With T in [0.120, 0.180] that is [0.064, 0.180] s,
# which at the 20 ms body step is 3.2 to 9.0 steps. The threshold crossing
# itself costs 0.35 deg at 280 deg/s = 1.3 ms and is ignored. Rounded OUT at
# both ends, because a randomisation that excludes the measurement trains
# against a machine that does not exist - CLAUDE.md 17.1, where
# RAND_STICTION_FRAC did exactly that and had to be widened to contain
# reality.
# AND THERE IS A NETWORK HOP NOW, MEASURED 2026-09-08. The gimbal board is on
# the Pi's UART and the control node runs on the Jetson, so a command crosses
# a link that did not exist when the range above was derived from the servo
# alone. `rtt_probe.py` over real Wi-Fi, 307 samples after the connection
# settled:
#
#     round trip   p50 20.9 ms   p95 41.3 ms   max 41.5 ms
#     one way      p50 10.5 ms   p95 20.7 ms      (half of the above)
#
# The command path pays the one-way figure, so the true span becomes
# [64 + 10, 180 + 21] = [74, 201] ms, which is 3.7 to 10.1 body steps.
#
# TOP 9 -> 11, BOTTOM UNCHANGED AT 3. The top is rounded OUT past 10.1 so the
# band contains the slowest real command; the bottom stays at 3 (60 ms)
# deliberately even though nothing real is that fast, because a band must
# CONTAIN reality and shrinking it toward the measurement would risk
# excluding a quieter link. CLAUDE.md 16.3.
#
# WHAT THIS COSTS IF IT IS WRONG, and it is the reason the number was chased
# rather than estimated: `action_to_target` turns a policy action into a
# camera slew, so a policy trained on a range that excludes the real delay
# learns an eye that answers faster than the one it gets. That is section 22
# with a new device, and it is exactly what the operator flagged when he
# asked to account for the server latency.
#
# THE FIGURE ITSELF NEARLY WENT IN WRONG. The first two attempts to read it
# disagreed by 7x - 21.4 ms against 142.6 - because one sampled every twelfth
# step and the other included a single opening sample of 94,062 ms, a stale
# stamp rather than a slow network. `gimbal_link.RTT_ABSURD_MS` now drops
# that class. Two measurements that disagree are not a measurement.
GIMBAL_CMD_LAG_STEPS_RANGE = (3, 11)         # body steps at 50 Hz, 60-220 ms
GIMBAL_CMD_LAG_STEPS_NOMINAL = 7             # 140 ms, mid-range
GIMBAL_CMD_LAG_DEPTH = GIMBAL_CMD_LAG_STEPS_RANGE[1] + 1

# OBSERVATION LAG. The angle the policy reads is the last frame the DRIVER
# received (`tank_runtime_v3.push_gimbal`, "the gimbal path the policy
# actually reads - and it must be a measurement"). Its age is uniform over the
# feedback period plus one transit, so [0.005, 0.061] s = 0.25 to 3.05 body
# steps. Zero is included because a sample can land immediately before the
# read; it is not the typical case and the range is not centred on it.
GIMBAL_OBS_LAG_STEPS_RANGE = (0, 3)          # body steps at 50 Hz, 0-60 ms
GIMBAL_OBS_LAG_STEPS_NOMINAL = 2             # 40 ms, near the mean age
GIMBAL_OBS_LAG_DEPTH = GIMBAL_OBS_LAG_STEPS_RANGE[1] + 1

# WHAT THIS DOES NOT MODEL, named so it is not mistaken for covered. The
# backlash measured at 1.011 deg (same sign at 6 of 6 positions, against
# 0.088 deg of repeat scatter, so it is real and not noise) is a
# direction-dependent position error, not a delay, and it is left out: at
# CAM_ANGULAR_BUDGET scale it displaces a 6 m point by 10 cm, which matters
# for COLOUR and not for the low channel the policy reads. Model it here only
# with a measurement that shows it changes driving.
GIMBAL_BACKLASH_DEG = 0.982                  # measured, not modelled below


# THE LOOKING REWARD, and it is potential-based because nothing else is safe.
#
#     F = W_LOOK * (Phi_after - Phi_before)
#     Phi = -(cells within CAM_POTENTIAL_RADIUS_M the camera has not observed)
#
# WHY THIS SHAPE. Nothing in the reward set pays for LOOKING, so with
# GIMBAL_POLICY_AIMS the two aiming outputs would be exploration noise on a
# credit path four links long (aim -> camera sees -> low channel -> avoidance
# -> fewer collisions -> more progress). Ng, Harada and Russell (1999) proves
# potential-based shaping leaves the optimal policy unchanged for ANY
# potential, so this term CANNOT be farmed: the reward around any closed loop
# in state space telescopes to zero.
#
# That guarantee is worth more here than in most repos. CLAUDE.md 16.13
# records a reward change that broke the policy outright - the free-reverse
# window, arrivals falling from 145 of 200 iterations to 16 - and the same
# section records an asymmetric-progress alternative REJECTED as a farming
# exploit, +10/m out and -5/m back netting +5 per closed cycle forever. It is
# also house style rather than a new idea: `progress` is already
# W_PROGRESS * (prev_geo - geo), which IS potential-based shaping with
# Phi = -geodesic distance, and this term matches its (prev - cur) form.
#
# THE WEIGHT IS MEASURED, NOT CHOSEN - CLAUDE.md 17.4's procedure, which is
# how W_YAW_RATE was set, and 12.3's rule ("before trusting any reward term,
# measure its actual contribution over a real rollout"). 64 envs over levels
# 0-4, 200 policy steps, phase B, three drivers:
#
#                            per policy step   share of |reward mass|
#     scripted-sweep aim         +0.01881             4.06%
#     random aim                 +0.01414             3.11%
#     parked (no aim, no drive)  +0.00000             0.00%
#
# The three things 17.4 requires a weight to show, and these do:
#   1. NOT INERT. `action_rate` sits at 0.14% and 12.3 calls that class of
#      term "not behaving, not measuring". 4.06% is 29x it, and the same
#      order as W_YAW_RATE's measured 1.80%.
#   2. IT DISCRIMINATES. The scripted sweep - which sweeps the whole 360 and
#      is the best aiming behaviour available without training - earns 1.33x
#      what random aiming earns, on identical driving. A term that could not
#      separate those two would be paying for driving, not for looking.
#   3. IT DOES NOT RE-RANK GOOD DRIVING. Net reward per step moves +0.4633
#      to +0.4821 with the term in, `progress` still leads the mass at 31.0%
#      against this term's 4.06%, and the term is a PURE bonus that a policy
#      cannot avoid by standing still - it simply stops earning.
#
# Raising it was measured and left on the table deliberately: 0.010 reads
# 7.81% / 5.99%, which starts to rival `arrival` and would make sweeping the
# camera competitive with reaching the goal.
#
# IT IS ZERO IN PHASE A, and that is a decision rather than an omission. With
# GIMBAL_POLICY_AIMS False the policy cannot influence Phi at all - the sweep
# is a pure function of time - so the term becomes an uncontrollable random
# variable added to the return, which is variance in the advantage estimate
# and no signal. `tank_task` gates it on the flag and `test_tank_task`
# group 17 asserts the term reads exactly 0.0 in phase A.
W_LOOK = 0.004

# GIMBAL_MODES is the ONE spelling of the three modes, shared by
# `train_v2.py --gimbal`, the logged `Curriculum / gimbal_mode`, and the
# tests. A string typed twice is a string that can be typed wrong once.
GIMBAL_MODES = ("off", "scripted", "learned")


def gimbal_mode() -> str:
    """Which of GIMBAL_MODES the two flags currently describe."""
    if not GIMBAL_ENABLED:
        return "off"
    return "learned" if GIMBAL_POLICY_AIMS else "scripted"


def obs_dim_for(mode: str) -> int:
    """Observation width for a gimbal mode, WITHOUT importing tank_task.

    Anything that has to choose a mode must choose it BEFORE `tank_task` is
    imported - the module derives OBS_DIM and N_ACT at import time and
    `configure_gimbal` refuses to run afterwards. So a tool that reads a
    checkpoint's width and infers the contract from it (play_v2 does, and
    control_node_v3 does the deployment equivalent) cannot ask tank_task
    what the widths ARE. This answers that, from the same two sources
    tank_task derives them from and in the same order.

    The formula is the contract, not the integer - CLAUDE.md 13.3, which
    records this reading 212 while the fan was 40 + 11 earlier the same day.
    `verify_fixlists` asserts this against the live `tank_task.OBS_DIM` for
    whichever mode the run configured, so the two cannot part.
    """
    import sensor_fan as _FAN
    from sim import gimbal_sim as _GS
    base = 19 + 4 * _FAN.N_FAN + 3 * _FAN.N_REAR      # tank_task.O_GIMBAL
    return base + (0 if mode == "off" else int(_GS.GIMBAL_OBS_N))


def configure_gimbal(mode: str) -> None:
    """Set both flags from one mode name, and REFUSE if it is already too late.

    THE REFUSAL IS THE POINT. `sim/tank_task.py` derives OBS_DIM, N_ACT and
    PRICED_ACT from these two flags AT IMPORT, because they are the
    observation and action contract and a contract that can change under a
    running policy is not one. So setting a flag after `sim.tank_task` has
    been imported silently does nothing to the width the task actually uses,
    and the run would train a 4-action policy against a 2-action task, or
    log `learned` for a run that swept.

    That is precisely the shape of CLAUDE.md 18.1 - "a default that names a
    specific artefact goes stale silently, because a stale name is still a
    valid name" - and of 15.3 item 4, where `run_tank.sh` pointed at a tree
    whose SENSOR_DEAD_ZONE_M was 0.15 against the 0.36 the model trained
    under and nothing raised. Neither failed loudly. This one does:

        import sim.tank_spec_sim as S
        S.configure_gimbal("learned")      # BEFORE anything imports the task
        from sim.tank_task import TankTask

    A caller that genuinely wants to re-flip in one process (the test suite
    does) must reload `sim.tank_task` afterwards, and `_reload_for_tests`
    below is the supported way to do it.
    """
    global GIMBAL_ENABLED, GIMBAL_POLICY_AIMS
    if mode not in GIMBAL_MODES:
        raise ValueError(f"--gimbal must be one of {GIMBAL_MODES}, got {mode!r}")
    want = (mode != "off", mode == "learned")
    if (GIMBAL_ENABLED, GIMBAL_POLICY_AIMS) == want:
        return                       # already there; nothing to invalidate
    import sys as _sys
    if "sim.tank_task" in _sys.modules:
        raise RuntimeError(
            f"configure_gimbal({mode!r}) came too late: sim.tank_task is "
            "already imported and has DERIVED its OBS_DIM, N_ACT and "
            "PRICED_ACT from the old flags. Call this before importing the "
            "task, or use tank_spec_sim._reload_for_tests(mode).")
    GIMBAL_ENABLED, GIMBAL_POLICY_AIMS = want


def _reload_for_tests(mode: str):
    """Flip the mode and RELOAD every module that derived a width from it.

    For test suites only. Returns the freshly reloaded `sim.tank_task`.
    Reload order is import order - the task reads the spec, and the runtime
    twin reads both - so a module reloaded out of order would keep a stale
    reference to the value it captured at ITS import.
    """
    import importlib
    import sys as _sys
    global GIMBAL_ENABLED, GIMBAL_POLICY_AIMS
    if mode not in GIMBAL_MODES:
        raise ValueError(f"mode must be one of {GIMBAL_MODES}, got {mode!r}")
    GIMBAL_ENABLED, GIMBAL_POLICY_AIMS = (mode != "off", mode == "learned")
    out = None
    for name in ("sim.gimbal_sim", "sim.tank_task", "tank_runtime_v3",
                 "tank_env_v2"):
        mod = _sys.modules.get(name)
        if mod is not None:
            importlib.reload(mod)
    return _sys.modules.get("sim.tank_task")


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
#
# 0.70 FROM 2026-11-03. With all points the virtual 3 cm pole in real beam directions is hit
# 0.96x as often as a 5 cm cell (sim/mid360_view.THIN_RATIO), and the range limit is now carried by
# HIT_PROB. 0.96 is a model that no real pole has refereed, and a real leg is dark and round, so
# training keeps margin. Everything above is the L2's rosette.
THIN_HIT_PROB = 0.70

CLOUD_HZ = 10.0                 # Mid-360, measured 10.00 Hz on three drives
RAY_HOLD_STEPS = 5              # 50 Hz / 10 Hz, matches the real refresh

# THE POSE ALSO ARRIVES AT 10 Hz, one per scan, so between scans it is held (measured gap 100 ms,
# p95 108), where the sim used to deliver a fresh late pose at 50 Hz.
POSE_HOLD_STEPS = 5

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
#
# MID-360, 2026-11-03: arrival 31 ms + half a 100 ms scan = about 81 ms of age before the hold,
# so one whole 100 ms frame is the closest match, and the tail reaching two frames covers the
# pose gaps measured up to 262 ms. Total age 100-300 ms against a real 31-231.
LATENCY_MS_RANGE = (80.0, 160.0)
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
# WIDENED 2026-09-07 FOR THE 3.6 kg ROBOT. It was (0.7, 1.4), measured at
# 2.8 kg, and the top end is what moved.
#
# THE DERIVATION, because the answer is a BRACKET and not a number. The tank
# is stopped by two things that scale differently with mass: motor back-EMF
# and gearbox friction, which do not care what it weighs, and ground friction,
# which is proportional to the normal force and so does. Stopping distance is
# v^2 / (2a) with a = F/m, so:
#
#   ground friction dominates   F proportional to m   ->   a constant, coast UNCHANGED
#   motor braking dominates     F independent of m    ->   a ~ 1/m, coast x MASS_RATIO
#
# The truth is a mix and nobody has measured which end it sits at, so the
# range has to hold BOTH: the bottom stays where it was (the mass-independent
# case, on a grippy surface) and the top is the old top times MASS_RATIO,
# 1.4 x 1.286 = 1.80 (the fully proportional case on a slippery one).
#
# WHY THE NOMINAL DOES NOT MOVE. FALL_TAU_S 0.2609 is a MEASUREMENT, at 2.8 kg
# and by tape. Scaling it by an unverified model would turn the one honest
# number here into an estimate, and CLAUDE.md 12.2's rule runs the other way.
#
# NOTE WHAT THE OLD RANGE ALREADY DID AND DID NOT DO. 1.286 is inside (0.7,
# 1.4), so the old range did not EXCLUDE the heavier tank - but only 16% of
# episodes drew a scale at or above it, so 84% of training was on a robot
# lighter than the real one. That is skew rather than CLAUDE.md 17.1's
# exclusion, and it is still worth fixing.
#
# CONSEQUENCE FOR THE SAFETY LAYER, re-derived rather than assumed. CLAUDE.md
# 20.7b sizes stop_distance from STOPPING_DISTANCE_M x RAND_TAU_SCALE[1],
# which was 0.0939 x 1.4 = 0.1315 m and is now 0.0939 x 1.8 = 0.169 m. Adding
# the 0.0372 m reaction over a 120 ms stale ray and the 0.062 m from the
# sensor to the bumper gives a floor of 0.268 m against the 0.30 m in force,
# so 0.30 still clears - by 32 mm now rather than 69 mm.
# DERIVED FROM THE MASS RANGE, not typed. (0.7, 1.4) is the spread the COAST
# ITSELF has at a fixed mass - surface, wear, battery, and the unresolved
# scale-versus-skid question - measured on the 2.8 kg robot. Mass multiplies
# it, because a first-order coast has tau = m/b and the braking force sits
# somewhere between fully mass-proportional (coast unchanged) and fully
# mass-independent (coast scales with mass). Taking the worst end of that
# bracket at each end of the mass range:
#
#     bottom  0.7 x (2.5 / 2.8) = 0.625     the lightest it gets
#     top     1.4 x (3.3 / 2.8) = 1.650     the heaviest it gets
#
# It read a typed (0.7, 1.8) before 2026-09-08, which was 1.4 x a 3.6 kg
# nominal. Deriving it means the next mass change moves the band by itself,
# and `verify_fixlists` 30A.9 asserts the band still covers the range so a
# mass edit that outgrows it fails loudly. CLAUDE.md 16.3's rule is the
# standard being met: the randomisation must CONTAIN reality, not start at it.
RAND_TAU_SCALE = (0.7 * MASS_SCALE_RANGE[0], 1.4 * MASS_SCALE_RANGE[1])     # both rise and fall, keeps the asymmetry
RAND_TRACK_WIDTH = (0.95, 1.05)
# WOOD ONLY, Pranav 2026-11-03. Measured on it: pivots 0.2559-0.2600 (0.991-1.006x), arcs up to
# 1.02x. It was (0.8, 1.25) for carpet against hard floor.
RAND_YAW_GAIN = (0.90, 1.12)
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
#
# THE MID-360 IS NOT THE L2. Odometry against the wheels reads 0.98-1.00 on straights, and a
# LiDAR reading long would make the odometry read long by the same amount. A hint rather than a
# measurement, since no board check was taken, so the range stays either side of 1.
RAND_RANGE_SCALE = (0.97, 1.03)

# Mechanical pull, modelled as a YAW-RATE bias proportional to body speed:
#     w = yaw_gain x (wr - wl)  +  yaw_pull x v
# The earlier wheel-speed-bias model (+-0.04 rad/s added before quantisation)
# was broken by the int8 board: the bias was smaller than the 0.2046 rad/s
# quantisation step, so each episode realised either NO pull or a full-count
# 5x pull, never the measured smooth +1.9 deg/m. The pull is track slip, not
# a command error, so it belongs in the body after the board - where the
# board's own 1% speed loop cannot cancel it, exactly as on the real floor.
# Measured +1.9 deg/m = +0.0332 rad/m sits inside the range.
# Mid-360 drives on wood read median +3.0 and +4.3 deg/m, per hold -7 to +7.5, n 24: wider than
# the old +-3.4 and biased left, so the range is -4 to +8 deg/m. A small sample.
RAND_YAW_PULL = (-0.07, 0.14)   # rad of yaw per metre travelled, per episode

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
#
# MID-360, 2026-11-03: FAST-LIO's pose arrives 31 ms after its stamp (p95 35) and shows no trailing
# against the gyro (-5 ms) or the wheels. With the 0-100 ms hold (POSE_HOLD_STEPS) that is 31-131
# ms at the policy. The wheel-log clock doubt says stamps may be 40-80 ms late themselves, so the
# range reaches past it: 20-140 ms here plus the hold is 20-240 ms. The L2's 40-400 is above.
POSE_LAG_STEPS_RANGE = (1, 7)         # body steps at 50 Hz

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
# Encoder window 150 ms, so at least 75 ms, plus the loop. The gyro comparison reads 25-45 ms on a
# clock that may be 40-80 ms off. It was (5, 12) on the L2.
# 2026-11-04: now counted from the MOTOR side, not the body, so it is the 150 ms window's 75 ms plus the
# loop. Against the body that comes out about 40 ms, inside the 25-45 ms the gyro read.
VEL_LAG_STEPS_RANGE = (3, 6)          # 60 to 120 ms
VEL_LAG_STEPS_NOMINAL = 4             # 80 ms
VEL_LAG_DEPTH = VEL_LAG_STEPS_RANGE[1] + 1
RAND_VEL_OBS_GAIN = (0.90, 1.05)      # encoder over gyro on pivots 1.001, wood. L2 era: 0.79-1.01
VEL_OBS_LEAD_MS_MODELLED = 300.0      # what the CURRENT robot does instead
POSE_LAG_STEPS_NOMINAL = 2            # 40 ms, plus the hold is a mean of 90, measured mean 81

# THE AMR LEANS (Pranav 2026-11-02, up to about 2 deg). Parked and driving nose 13.65-15.69, side
# -0.55 to +1.57 deg over the drives. The floor fit follows it, so only the top of the view moves:
# 2 deg of nose is 1.29-2.36 m of limit dead ahead at the 5 cm floor. Drawn per episode.
RAND_LEAN_NOSE_DEG = (-2.0, 2.0)      # + is nose further down, relative to the table's 14.78
# + IS THE LEFT SIDE DOWN (sim_grid.set_lean: d = nose cos a + side sin a, a CCW from the nose). The reports
# read "+y below horizon", and on this inverted sensor +y is the robot's RIGHT, so their side -0.55 to +1.57
# deg is -1.57 to +0.55 here. Corrected 2026-11-04; it read (-1.0, 1.5), the wrong way round.
RAND_LEAN_SIDE_DEG = (-1.5, 1.0)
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
