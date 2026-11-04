"""sensor_fan.py - THE ray-fan geometry, shared by the sim and the robot.

Pure standard library, no numpy, no torch: this file is imported by
`sim/sim_grid.py` (torch), `ray_extractor_v2.py` (numpy) and the deployment
runtime, and it is the ONLY place ray directions are defined. The 2026-08-17
collision chain included three reward terms silently reading the wrong
compass directions after a layout change (aug20night.md section 2.6); a
single shared definition plus the direction assertions in the test suites is
the structural fix.

WHY A FORWARD FAN AND NOT THE OLD FULL CIRCLE
---------------------------------------------
The sensor's field of view is 200 degrees. Of the old 32 full-circle rays,
15 pointed into the arc the sensor cannot see: 45 of 144 observation dims
(31%) were constant or replaying memory. Meanwhile resolution is what kills
indoor robots: an object narrower than the gap between adjacent rays slips
through the fan unseen. Measured trade (aug20night.md section 2.5):

    fan / rays   spacing   5 cm chair leg resolvable from
    360 / 32      11.25          0.25 m   (inside the stopping distance!)
    200 / 32       6.25          0.46 m
    150 / 40       3.75          0.76 m
    150 / 50       3.00          0.96 m   (five stopping distances)

So the fan is the front 150 degrees at 50 rays: the SPACING is what buys
the resolution, not the count. The rear is not abandoned:
N_REAR coarse sectors tile the 210 degrees behind the fan and keep
reversing-for-extraction from going blind - they carry range, validity AND
the low channel, because the thing most likely to be behind the tank is a
low object it already drove past.

CONVENTIONS (assert these, never assume them)
---------------------------------------------
Angles are ROBOT-FRAME offsets in radians, CCW positive, 0 = dead ahead.
Fan index 0 is the RIGHTMOST ray and the index advances CCW to the
leftmost at N_FAN-1; rays sit at sector CENTRES, spacing FAN_DEG/N_FAN.
Rear index 0 is the first sector past the fan's left edge, advancing CCW
round the back to the right edge. Print the tables rather than assuming:
    python3 -c "import sensor_fan as F, math; \
        print([round(math.degrees(a),2) for a in F.all_angles_rad()])"

Reward-term sector groups (tank_task.py imports these; aug20night 2.6):
    FWD_SECTORS      the middle third of the fan, |angle| <= FAN_DEG/6
    CENTER_LEFT      the fan's left outer third,  angle >= +FAN_DEG/6
    CENTER_RIGHT     the fan's right outer third, angle <= -FAN_DEG/6
"""

from __future__ import annotations

import math

# GEOMETRY, set by Pranav 2026-08-20. Revised twice the same day:
# 120/32/4 -> 150/40/11 -> 150/50/13, each time on his direct instruction.
#
#   FAN_DEG 150   asked for directly
#   N_FAN   50    asked for directly ("at least 50 in front"). Spacing
#                 150/50 = 3.00 deg, so a 5 cm chair leg - the classic
#                 indoor-robot killer - resolves from 0.96 m, five times
#                 the 0.190 m perceive-decide-stop chain. The count is not
#                 the point; the SPACING is. Adjacent rays stop sharing a
#                 5 cm cell past 0.95 m, so these rays are not resampling.
#   N_REAR  13    asked for directly ("11-15 in the back"), taken at the
#                 middle of the range because the count must be ODD (see
#                 the assertion below) and 13 buys 0.68 m of body-width
#                 rear resolution against 0.57 m at 11.
#
# 150 deg sits entirely inside the 200 deg live FOV (+/-75 < +/-100), so no
# fan dim is structurally dead. OBS_DIM works out at 258.
#
# NOTE the ceiling on all of this: at range the binding constraint is the
# physical rosette, not the fan. A 5 cm leg is only grazed by a ring about
# one scan in four (S.THIN_HIT_PROB). More rays sharpen WHERE a thing is
# once it is in the map; they do not make the beams hit it more often.
N_FAN = 50
FAN_DEG = 150.0                     # total width, centred on dead ahead
N_REAR = 13
# The 210 deg that remains behind the fan, split into N_REAR equal
# sector CENTRES, CCW from forward. Computed, so the table cannot go stale
# the next time a count changes.
REAR_SPAN_DEG = 360.0 - FAN_DEG
REAR_DEG = tuple(0.5 * FAN_DEG + (j + 0.5) * (REAR_SPAN_DEG / N_REAR)
                 for j in range(N_REAR))
N_ALL = N_FAN + N_REAR

# The rear sectors are NOT uniformly blind, and that matters. The live FOV
# is 200 deg, i.e. +/-100: a rear sector centred at 85 deg or at 275 deg
# (-85) sits INSIDE it and is usually live - a happy accident that partly
# recovers the flank vision the fan gives up. Only sectors whose centre
# falls beyond +/-100 deg are true blind rear.
#
# reverse_blind must read ONLY those. Averaging the live flank sectors in
# pins rear_known well above zero on a completely unswept rear and
# permanently weakens the penalty on the exact case it was written for.
#
# DERIVED, never retyped: a literal here is the same class of bug as the
# ray index literals this module exists to remove, and it goes stale the
# moment N_REAR changes.
# 290 DEG, THE MID-360 AS FITTED, 2026-11-03 (MID360_PLAN 8.10). It read 200 for the L2. The
# gimbal tower and the enclosure stop every beam from about +-145-150 deg to dead astern, at
# 0.09-0.16 m from the LiDAR, and the deployed self mask ignores +-145 deg within 0.60 m, so
# +-145 is the honest edge. Raising this shrinks REAR_BLIND_IDX from 9 to 5 of 13 sectors, which
# weakens `reverse_blind` with no weight changed: watch `arrival` in the sanity run (CLAUDE.md
# 16.13). At 340 deg the assertion below fails at import.
LIVE_FOV_DEG = 290.0
REAR_BLIND_IDX = tuple(
    j for j, d in enumerate(REAR_DEG)
    if 0.5 * LIVE_FOV_DEG < d < 360.0 - 0.5 * LIVE_FOV_DEG)

# The near-field DEAD ZONE, a disc on the SENSOR - not on the chassis
# centre. The LiDAR is mounted 0.249 m up, tilted ~32 deg down, so no beam
# lands on the sensing band close in. Grid cells inside this disc can hold
# remembered geometry mapped from further out - rays may READ them - but no
# fresh return can originate there, so map filling and visibility marking
# must not claim them. See sim_grid.update() and
# ray_extractor_v2._visibility().
#
# *** SET FOR TRAINING PARITY 2026-08-20. ***
#
# 0.15 came from "Pranav reports at least 15 cm" - a floor, not a
# measurement. Two later observations both say the real zone is larger:
#
#   - the first floor return was seen landing 14 in (0.356 m) ahead of the
#     BUMPER
#   - working the occlusion geometry from TANK_SPEC (deck 0.249 m, forward
#     overhang 0.108 m, tank top 0.3302 m), the blocker is the tank's own
#     DECK EDGE rather than the sensor's FOV: the steepest beam is 77.8 deg
#     below horizontal and would reach the floor 0.072 m out if nothing
#     were in the way, but an object at the band bottom (0.07 m) is first
#     seen about 0.363 m from the sensor
#
#     (The 0.3302 m "tank top" in that derivation was never the tank's
#     height - it is the chassis LENGTH, copied into a height by hand, the
#     same error ray_extractor.py records at its own band lid. The taped
#     height is 0.4318 m as of 2026-09-08. The derivation is left as
#     written because the DECK EDGE at 0.249 m is what occludes, not the
#     top of the stack, so nothing above the deck enters the arithmetic and
#     0.363 m is unaffected. Do not re-derive it off 0.3302.)
#
# A one-to-one sim cannot train on 0.15 while the robot is plausibly blind
# until ~0.36: that teaches the policy it gets fresh close-in returns that
# hardware may never provide. Until a direct near-field scan says otherwise,
# use the conservative value implied by the body-occlusion geometry. This
# number is shared by sim_grid.py and ray_extractor_v2.py, so sim and robot
# change together.
SENSOR_DEAD_ZONE_M = 0.36

# The sensor sits ahead of the centre of rotation (pivot-fit measurement,
# tank_lidar_offset.json; correct BY CONSTRUCTION for undoing pivot swing).
# The tape measures ~9 cm from the geometric chassis middle - both are
# probably right (the rotation centre sits ~3 cm ahead of the geometric
# centre on this front-heavy tank, aug20night 2.2); the marker test in
# aug20night section 2.2 settles it. Until then everything is referenced to
# the centre of rotation, where 0.0575 is the measured truth.
#
# 0.101 M, THE MID-360 AS FITTED, 2026-11-03 (MID360_PLAN 8.2, 8.10). This is the RAY ORIGIN: the
# LiDAR's optical centre, ahead of the turning point. It read 0.0575 for the L2, where the pose
# and the rays shared one point. They do not here. /Odometry is the IMU, which sits 2.16 cm ahead,
# 2.33 cm right and 4.00 cm above the LiDAR origin, so a pivot fit reads 12.3 cm ahead, 2.0 right
# (drive 5) and the LiDAR is 12.3 - 2.2 = 10.1 cm ahead, on the centre line. The pose offset is a
# separate number and belongs to the node's calibration file, not to this constant.
SENSOR_FORWARD_OFFSET_M = 0.101


def fan_angles_rad() -> tuple:
    """The N_FAN fan directions, robot frame, index 0 rightmost, CCW."""
    half = math.radians(0.5 * FAN_DEG)
    step = math.radians(FAN_DEG) / N_FAN
    return tuple(-half + (i + 0.5) * step for i in range(N_FAN))


def rear_angles_rad() -> tuple:
    """The N_REAR rear directions, robot frame, CCW, wrapped to (-pi, pi]."""
    out = []
    for d in REAR_DEG:
        a = math.radians(d)
        out.append(math.atan2(math.sin(a), math.cos(a)))
    return tuple(out)


def all_angles_rad() -> tuple:
    """Fan then rear: the N_ALL directions extraction actually casts."""
    return fan_angles_rad() + rear_angles_rad()


def _fan_indices(lo_deg: float, hi_deg: float) -> tuple:
    return tuple(i for i, a in enumerate(fan_angles_rad())
                 if lo_deg - 1e-9 <= math.degrees(a) <= hi_deg + 1e-9)


# The middle third and the outer thirds of the fan, BY ANGLE, so they stay
# correct if N_FAN or FAN_DEG ever changes. With 50 rays over 150 deg these
# come out as 16 + 17 + 17 rays (centre, left, right).
FWD_SECTORS = _fan_indices(-FAN_DEG / 6.0, FAN_DEG / 6.0)
CENTER_LEFT = _fan_indices(FAN_DEG / 6.0, FAN_DEG / 2.0)
CENTER_RIGHT = _fan_indices(-FAN_DEG / 2.0, -FAN_DEG / 6.0)

# Sanity, evaluated at import so a bad edit fails loudly and immediately
# rather than silently re-aiming a reward term.
assert (len(FWD_SECTORS) + len(CENTER_LEFT) + len(CENTER_RIGHT)) == N_FAN
assert CENTER_RIGHT[-1] < FWD_SECTORS[0] <= FWD_SECTORS[-1] < CENTER_LEFT[0]
assert len(REAR_DEG) == N_REAR and len(set(REAR_DEG)) == N_REAR
# N_REAR MUST BE ODD, and this is not cosmetic.
#
# With an odd count the middle sector centre lands on
#     0.5 * FAN_DEG + 0.5 * REAR_SPAN_DEG  =  180 deg
# exactly, for ANY fan width - which is why a ray stayed dead astern when
# the rear span changed from 240 to 210. An EVEN count straddles dead
# astern instead, putting the two nearest rays half a sector either side.
#
# WHAT THIS DOES AND DOES NOT BUY. It does NOT close the gaps between rear
# sectors in general - odd or even, a chassis-width object still slips
# between ADJACENT rear rays past a few tens of centimetres. The guarantee
# is purely DIRECTIONAL: it puts a ray ON the one bearing that matters,
# dead astern, which is the direction the tank actually reverses into and
# the whole reason the rear sectors exist (V_MIN is for extraction).
#
# Concretely, with FAN_DEG 150 and a chassis 0.1905 m wide. CHORD FORM,
#     d = (w / 2) / sin(spacing / 2),      w = WIDTH_M = 0.1905
# which asks where the two beams actually LAND at range d: they land on a
# circle of radius d, a chord 2*d*sin(spacing/2) apart, and an object
# narrower than that chord centred between them is missed. Name the form,
# because the obvious alternative - treating the object as a flat plate at
# perpendicular distance d, giving (w/2)/tan(spacing/2) - is 1/cos(spacing/2)
# smaller, about 1.5% here, and someone re-deriving these numbers with the
# plate form would find a mismatch they could not attribute. The chord form
# is the right question for a ray-sampling argument; the plate form quietly
# assumes an infinite plate normal to the bisector.
#     N_REAR   spacing   object slips between ADJACENT rays beyond
#       12     17.50       0.626 m   <- and dead astern IS such a midpoint
#       13     16.15       0.678 m   <- dead astern has a ray ON it
#       14     15.00       0.730 m   <- dead astern is a midpoint again
# For an even count, dead astern falls exactly midway between two rays,
# i.e. on the WORST bearing available. For an odd count it falls on the
# best one.
#
# Note the sign of that column is counterintuitive and easy to write up
# backwards: FINER spacing gives a LARGER clear-beyond distance, because
# the object stays resolvable further out. More sectors is better.
#
# Asserted rather than commented because the failure is silent: someone
# setting N_REAR to 12 or 14 later gets a plausible-looking table whose
# blind spot sits precisely where the tank is about to drive.
assert N_REAR % 2 == 1, "N_REAR must be ODD to keep a ray dead astern"
assert min(abs(d - 180.0) for d in REAR_DEG) < 1e-9
# the fan must not overlap the rear sectors, or a direction is reported twice
assert all(0.5 * FAN_DEG < d < 360.0 - 0.5 * FAN_DEG for d in REAR_DEG)
# and reverse_blind must have something genuinely blind to read
assert len(REAR_BLIND_IDX) >= 2

__all__ = ["N_FAN", "FAN_DEG", "N_REAR", "REAR_DEG", "N_ALL",
           "REAR_BLIND_IDX",
           "SENSOR_DEAD_ZONE_M", "SENSOR_FORWARD_OFFSET_M",
           "fan_angles_rad", "rear_angles_rad", "all_angles_rad",
           "FWD_SECTORS", "CENTER_LEFT", "CENTER_RIGHT"]
