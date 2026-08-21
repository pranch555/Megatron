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
# chassis, tape-measured 2026-08-12
# ---------------------------------------------------------------------------
LENGTH_M = 0.3048               # 12 in
WIDTH_M = 0.1905                # 7.5 in
HEIGHT_M = 0.3302               # 13 in
GROUND_CLEARANCE_M = 0.0330     # 1.3 in
FOOTPRINT_RADIUS_M = 0.5 * math.hypot(LENGTH_M, WIDTH_M)      # 0.1797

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

# Fall tau. TWO measurements disagree and the disagreement is physical:
#
#   Phase A, tracks IN THE AIR:  tau = 0.261 s
#   Phase B, ON THE FLOOR:       reported 0.164 m from FAST-LIO pose, which
#                                implied tau = 0.456 s. SUPERSEDED - that method
#                                summed |delta position| over 2.0 s of 12 Hz
#                                poses, but the tank stops in ~0.44 s, so ~19 of
#                                the 24 samples were pure noise and added ~0.09 m
#                                of spurious path length.
#   measure_fall_tau.py, FLOOR:  tau 0.195 s, coast 0.079 m, 3 runs at 100 Hz
#                                from the ENCODERS, which have no such noise
#                                floor. Both decay models predict this coast
#                                distance from the measured tau; neither
#                                predicts 0.164 m.
#
# Both are right. In the air only the rotor, gearbox and wheel inertia coast
# against internal friction. On the floor the whole 2.8 kg robot must coast,
# and the board sets PWM to zero rather than braking, so it takes longer.
#
# The tank drives on the floor, so the floor value is the default. The air
# value sits inside the randomisation range, so a policy trained here is
# covered either way. Worth one direct re-measure on the floor.
FALL_TAU_S = 0.195              # on the floor, measured directly 2026-08-12
FALL_TAU_S_AIR = 0.261          # tracks in the air, for reference

STOPPING_DISTANCE_M = 0.079     # from 0.34 m/s, encoder-integrated, 3 runs
DECEL_LINEAR_RADPS2 = 17.10     # the linear-model alternative; R^2 0.965
                                # vs 0.946 exponential, i.e. indistinguishable
MAX_BODY_SPEED_MS = 0.36        # at 11.65 V

MECH_PULL_DEG_PER_M = 1.9       # leftward, both wheels commanded equally

# ---------------------------------------------------------------------------
# task parameters, RETRAIN_PLAN section G
# ---------------------------------------------------------------------------
CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ

W_MAX = 0.6                     # rad/s
# V_MAX is set so the ENTIRE (v, w) box is executable inside the linear region:
#   max track surface speed  = 8.182 x 0.044          = 0.3600 m/s
#   demand at full turn      = 0.6 x 0.168 / 2        = 0.0504 m/s per side
V_MAX = WHEEL_MAX_RADPS * WHEEL_RADIUS_M - 0.5 * W_MAX * TRACK_WIDTH_EFF_M
V_MIN = -0.10                   # reverse, for extraction not travel

CMD_EMA = 0.8                   # cmd = 0.8 x cmd_prev + 0.2 x target

ARRIVAL_RADIUS_M = 0.25         # 0.15 is physically unreachable
SETTLE_V = 0.05                 # m/s, arrival also requires being nearly stopped
SETTLE_W = 0.2                  # rad/s
SETTLE_STEPS = 10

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
BAND_Z_MAX = 0.35               # the tank is 0.3302 m tall, not 0.50

# LOW-OBSTACLE CHANNEL, added 2026-08-17. A second set of 32 rays reporting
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

CLOUD_HZ = 12.0                 # real LiDAR rate
RAY_HOLD_STEPS = 4              # 50 Hz / 12 Hz, matches the real refresh
COLD_START_S = 5.54             # time for the real grid to reach steady coverage

# Observation latency (plan D 3.4). The measured chain is 60-210 ms of total
# age. The ray hold above contributes 0-80 ms; on top of it each episode
# draws an EXTRA delay of 1 or 2 whole refresh frames (80 or 160 ms), so the
# total age spans 80-240 ms, bracketing the measurement. Delivered as
# whole frames because that is how the real chain quantises too: the policy
# always sees a coherent past scan, never an interpolated one.
LATENCY_MS_RANGE = (80.0, 180.0)
LATENCY_FRAME_MS = 1000.0 * RAY_HOLD_STEPS / CONTROL_HZ      # 80 ms

# Fraction of episodes that start COLD: a single forward scan (the measured
# 9/16 coverage) instead of the boot pivot scan. Deployment always pivots at
# boot, but mid-mission the robot constantly faces unswept space, and without
# cold episodes the validity flags sit at 1 forever and the unknown-space
# terms never fire during training.
COLD_START_FRAC = 0.30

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

# Planner replan cadence (plan B.1: "cheap enough to replan every ~2 s").
REPLAN_PERIOD_S = 2.0


def summary() -> str:
    return (
        f"tank: {LENGTH_M:.4f} x {WIDTH_M:.4f} m, radius {FOOTPRINT_RADIUS_M:.4f} m\n"
        f"wheels: r={WHEEL_RADIUS_M} virtual, max {WHEEL_MAX_RADPS:.3f} rad/s\n"
        f"speed: V_MAX {V_MAX:.4f} m/s, V_MIN {V_MIN}, W_MAX {W_MAX} rad/s\n"
        f"lag: rise {RISE_TAU_KNOTS[-1][1]} s at speed, fall {FALL_TAU_S} s\n"
        f"yaw gain {YAW_GAIN}, effective track {TRACK_WIDTH_EFF_M} m"
    )


if __name__ == "__main__":
    print(summary())
