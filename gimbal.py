"""gimbal.py - the ONE definition of the pan-tilt gimbal, imported by both sides.

WHAT THIS IS FOR. The camera rides a 2-axis pan-tilt, and the moment the
POLICY reads where that camera is pointing, the sim and the robot have to
agree about it to the last decimal. REALSENSE_PLAN 18.4 says so directly:

    "The moment the POLICY reads it, the sweep must be deterministic and
    reproducible in the simulator, because a policy trained against one gimbal
    behaviour and deployed against another is section 22 with a new sensor
    attached."

Section 22 is the low channel: fifty of 258 observation dims were a CONSTANT
in training and a permanent near-field hazard field on the robot, and it cost
two weeks. This file exists so that cannot happen to the gimbal. One
definition, both sides import it, and nothing here is allowed to differ
between a Jetson and a training run.

DEPENDENCY-LIGHT ON PURPOSE. numpy and the standard library only. No torch, no
cv2, no serial, no `sim` package, and no `colour_fusion`. `ray_extractor_v2`
has the same constraint for the same reason (CLAUDE.md 22.6: "it has to load
on the Jetson without the sim package"), and the price is the same: values
that must exist here AND somewhere this file cannot import are MIRRORED and
pinned equal by `verify_fixlists.py` section 30 rather than shared.

WHAT THIS FILE DOES NOT DO. It does not talk to a servo, it does not open a
serial port, and it does not steer anything. It is kinematics and a
trajectory. The ESP32 driver that actually writes JSON over USB is somebody
else's file, and it will import this one for its limits rather than carrying
its own copy.

-- THE SIGN CONVENTIONS, NAMED RATHER THAN ASSUMED -------------------------

Four of this project's ten silent killers were frame or sign errors
(CLAUDE.md 11.3 defects 1, 3 and 4, and 19.4), so the sign lives in the NAME:

  pan   is LEFT-POSITIVE, CCW seen from above, the same sense as the robot's
        yaw and the same sense as `colour_fusion.camera_to_odom`'s
        `pan_left_deg`. A positive pan turns the camera toward the tank's
        LEFT. pan = 0 is dead ahead, pan = +-180 is dead astern.

  tilt  is DOWN-POSITIVE, matching `colour_fusion.camera_to_odom`'s
        `tilt_down_deg`. A positive tilt LOWERS the view.

        THIS IS THE OPPOSITE OF `box_inspect.GimbalSpec`, WHICH IS
        UP-POSITIVE ("looking DOWN is negative", box_inspect.py:140). The
        repo genuinely holds both conventions and it always will, because
        `measure_near_field.py` prompts an operator for "tilt below
        horizontal" as a positive number and a human reading a protractor
        should not have to negate. So the two are related by a NEGATION that
        is written down once, here, and pinned by verify_fixlists 30:

            TILT_MIN_DEG (down-positive) == -GimbalSpec.tilt_max_deg
            TILT_MAX_DEG (down-positive) == -GimbalSpec.tilt_min_deg

> CLAUDE.md 14.1: a unit-circle assertion does not test a FRAME. The tests
> for this module assert DIRECTIONS - that a positive tilt fed through
> `colour_fusion.camera_to_odom` really lowers the look vector - and never
> merely that a number is in range.

-- THE NEAR FIELD IS A TILT QUESTION NOW, AND IT WAS NOT BEFORE -----------

REWRITTEN 2026-09-07 on a measurement. What stood here said "NO TILT ANGLE
CHANGES THAT" and it was correct when written. It is false now, and the
reversal is more useful than either statement, so both are kept.

THE OLD ARGUMENT, which was sound. The lens sits at 0.4064 m
(`CAMERA_HEIGHT_M`) and the minimum depth was BELIEVED to be 0.52 m, so the
floor was invisible inside a disc of radius sqrt(0.52^2 - 0.4064^2) = 0.324 m.
A minimum range is a SLANT range, so pointing further down moves that disc's
contents and never its radius: no sweep can reach inside it, and the fix was
mechanical. REALSENSE_PLAN 18.3 named it - raise the lens to 0.52 m and the
disc vanishes.

WHAT CHANGED. `measure_near_field.py` was finally run and the minimum depth is
0.35 m, not 0.52 (the table is beside `colour_fusion.MIN_RANGE_M`). 0.35 is
BELOW the lens height, so the disc does not shrink, it CEASES TO EXIST: the
floor directly under the lens is 0.4064 m away, already outside the minimum
range. `NEAR_FIELD_BLIND_M` computes 0.0 and its `max(0, ...)` is now load
bearing rather than defensive.

SO THE NEAR FLOOR IS BOUNDED BY THE FRAME, NOT BY THE SENSOR, and tilt moves
the frame. The bottom edge sits `tilt + DEPTH_VFOV_HALF_DEG` below horizontal
and meets the floor at `CAMERA_HEIGHT_M / tan(that)`. TRUE tilt, not
commanded - see `colour_fusion.CameraMount.tilt_zero_deg`:

    true tilt below horizontal    bottom edge    floor reached
             20 deg                 49 deg          0.353 m
             25 deg                 54 deg          0.295 m
             30 deg                 59 deg          0.244 m
             36 deg                 65 deg          0.189 m   firmware clamp

TWO COSTS BOUND HOW MUCH OF THAT IS WORTH TAKING. Tilting down spends the
horizon: past about 29 degrees the TOP of the frame dips below level and the
camera stops seeing any floor beyond a finite range. And the tank fills the
picture - `self_mask`'s measured table is 8.42% of the frame at 0 degrees of
tilt, 35.58% at 30 and 51.48% at 45.

AHEAD, NONE OF THIS APPLIES. The LiDAR mast blocks the forward floor to about
0.77 m (`self_mask`, proven with a mask on/off control: a 33 mm object at
0.75 m reads 3.00 m with the mask on and 0.60 m with it off). A fixed occluder
at a fixed elevation is not something a tilt angle reaches around. The near
floor is a REAR-FACING capability on this robot, which is exactly why
`SWEEP_TILT_FRONT_DEG` is shallow and `SWEEP_TILT_REAR_DEG` is not.

-- EVERY LIMIT HERE IS A PLACEHOLDER AND SAYS SO --------------------------

NO GIMBAL HAS BEEN CONNECTED. `LIMITS_MEASURED` is False and stays False
until `tank_gimbal_calib.json` exists. That flag is the whole point: a value
that was checked and a value that was assumed read identically otherwise, and
CLAUDE.md 27.3 records the clock offset defaulting to zero for exactly that
reason. `box_inspect.GimbalSpec` carries the same honesty for the same
hardware and this file matches it.

REALSENSE_PLAN 2.2 is the bench procedure that replaces these:

  - command 30 / 60 / 90 / 180 degrees and READ THE ANGLE BACK, at six
    positions, approached from BOTH directions so backlash shows up as a gap
    rather than as noise
  - measure the feedback rate and the command-to-motion latency
  - measure the settle time after a large slew

Until then: the tilt range comes from REALSENSE_PLAN 11.1's tilt table (via
box_inspect), the pan range is the product's own "360 degree" claim read
conservatively, and the rates are a spec-sheet figure derated. Each is
labelled at its definition.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Tuple

import numpy as np


# ==========================================================================
# MIRRORS - values that also live somewhere this file cannot import
# ==========================================================================

# MIRROR of sim.tank_spec_sim.POLICY_DT (= CONTROL_DT * POLICY_DECIM =
# 0.02 * 4). The policy decides once per 80 ms and its action is HELD for the
# four body steps in between (CLAUDE.md 13.3). `action_to_target` needs that
# number to turn a rate command into a target, and this module must import
# without the `sim` package, so it is mirrored and `verify_fixlists.py` 30
# pins the pair equal. That is the house pattern, same as
# ray_extractor_v2.LOW_ENABLED_DEFAULT against S.LOW_CHANNEL_ENABLED.
POLICY_DT_S = 0.08

# MIRROR of colour_fusion.CameraMount.base_z_m, itself
# measure_near_field.CAMERA_HEIGHT_M. Used only for the geometry in the
# comments below and for `NEAR_FIELD_BLIND_M`; nothing here moves the camera.
# REALSENSE_PLAN 18.3 wants this raised to 0.50 m for the rear view and 0.52 m
# for no blind disc at all, and when it is raised THIS MOVES TOO - pinned by
# verify_fixlists 30 so it cannot be raised in one file only.
CAMERA_HEIGHT_M = 0.4064

# MIRROR of colour_fusion.MIN_RANGE_M. MEASURED on the tank 2026-09-07 by
# `measure_near_field.py`, which CLAUDE.md 27.9 item 3 had open since
# 2026-09-04. The table and the reasoning for 0.35 over the 0.330 hard floor
# are in colour_fusion; verify_fixlists 30 pins the pair equal.
MIN_RANGE_M = 0.35

# DERIVED, and since 2026-09-07 it is ZERO. The minimum range is a SLANT
# range, so the floor would be blind inside a disc of this radius about the
# lens whatever the tilt is - but the MEASURED 0.35 m sits BELOW the 0.4064 m
# lens height, so there is no such disc at all. The `max(0, ...)` is what
# carries that and is now load bearing.
#
# IT READ 0.3244 m UNTIL THE BENCH RAN, and two things were derived against
# that number and are now wrong in their REASONING even where their VALUE has
# not moved yet:
#
#   SCAN_TILT_DOWN_DEG      argues 20 degrees is enough because it reaches
#                           "within 3 cm of the closest floor the camera can
#                           see at all". There is no such floor now, so the
#                           argument is void and the constant is unfinished.
#   REALSENSE_PLAN 18.3     the case for raising the lens to 0.52 m. The
#                           blind-disc half of it is void. The rear-view half
#                           is separate physics and stands.
NEAR_FIELD_BLIND_M = math.sqrt(max(0.0, MIN_RANGE_M ** 2 - CAMERA_HEIGHT_M ** 2))

# MIRROR of colour_fusion.CameraMount.tilt_zero_deg, MEASURED 2026-09-05 by
# `measure_camera_tilt.py` - a RANSAC floor-plane fit from the D455's own
# depth over 10 frames, sd 0.03, cross-checked with an iPhone inclinometer on
# the case reading 4 deg.
#
# WHAT IT MEANS, AND IT IS THE ONE FRAME CONVERSION IN THIS FILE. The camera
# points this much FURTHER DOWN than the servo says it does. So:
#
#     true camera angle = commanded angle + TILT_ZERO_DEG
#
# EVERY ANGLE IN THIS FILE IS A COMMANDED ANGLE, because every one of them is
# on its way to `clamp` and then to a servo, and `TILT_MIN_DEG`/`TILT_MAX_DEG`
# are servo limits. `colour_fusion.camera_to_odom` adds this offset to get the
# direction the lens actually looks, which is why the colour path is right
# without this file knowing anything about it.
#
# A COMMENT HERE CLAIMED "the driver applies it, so commanded equals true by
# the time it reaches this file". THAT WAS WRONG - nothing on the command path
# touches it, only `camera_to_odom` on the way back out. The error was worth
# 4.63 degrees in `_TILT_CLASS_HORIZON_DEG`, which compared a TRUE angle
# against a COMMANDED limit. Same shape as CLAUDE.md 14.1, where obs 6/7
# carried a world-frame angle into a robot-frame observation.
TILT_ZERO_DEG = 4.63

# MIRROR of ray_extractor_v2.BAND_Z_MIN, which `camera_channel` re-exports as
# LOW_Z_MAX_M: the TOP of the class the camera channel reports. Above it the
# LiDAR's own sensing band already sees the obstacle and the main fan keeps
# meaning what it always meant. This file must load on the Jetson with numpy
# alone so it cannot import either; verify_fixlists 30G pins the pair.
LOW_CLASS_TOP_M = 0.07

# MIRROR of camera_channel.CAM_RAY_MAX_M, itself sensor_fan's RAY_MAX: how far
# the camera channel reports at all. Pinned the same way.
CAM_RAY_MAX_M = 3.0

# The D455's DEPTH vertical field of view, 58 degrees, so 29 degrees either
# side of the centre ray. The depth FOV is the one that matters here and it is
# the narrower of the two: a pixel with no depth cannot pass the occlusion
# test, so colour outside the depth frustum is refused anyway
# (colour_fusion, "depth is INVALID (0) -> Refuse").
DEPTH_VFOV_HALF_DEG = 29.0


# ==========================================================================
# the limits, none of which have been measured
# ==========================================================================

@dataclass(frozen=True)
class GimbalLimits:
    """What the pan-tilt can reach and how fast, in this file's conventions.

    EVERY DEFAULT IS A PLACEHOLDER. Nothing here has been on a bench. The
    dataclass exists so `load_calibration` can replace the whole set atomically
    once REALSENSE_PLAN 2.2 has been walked, rather than leaving half the
    numbers measured and half of them typed.

    `measured` is read from the FILE rather than being set true by the act of
    loading one, because a hand-written file of guesses is still guesses. Same
    rule as `colour_fusion.CameraMount.calibrated`.
    """

    # PAN. The unit is Waveshare's "360 degree" 2-axis pan-tilt
    # (REALSENSE_PLAN 2.2), so +-180 is the product's own claim. It is applied
    # as a HARD STOP rather than as a wrap, and that is the conservative
    # choice of the two: refusing to cross a stop that does not exist costs
    # coverage, while commanding through a stop that does exist strips a
    # servo or tears the USB cable out of the camera. If the bench shows
    # continuous rotation, `clamp` becomes a wrap and this comment is the
    # place to say so.
    pan_min_deg: float = -180.0
    pan_max_deg: float = +180.0

    # TILT, DOWN-POSITIVE. box_inspect.GimbalSpec carries the same range
    # UP-POSITIVE as [-25, +65], from REALSENSE_PLAN 11.1's table: "a tilt
    # range of about -25 to +65 degrees covers floor to 1.5 m at the standoff
    # distances this mission uses". Negated once, here:
    #     down-positive min = -(up-positive max) = -65   (looking UP)
    #     down-positive max = -(up-positive min) = +30   (looking DOWN)
    # verify_fixlists 30 pins that negation, so the two files cannot drift.
    #
    # THE DOWN LIMIT WAS +25 UNTIL 2026-09-07 and that was a MISSION figure,
    # not a mechanical stop: REALSENSE_PLAN 11.1's table asks for "-25 to +65"
    # because that covers floor to 1.5 m at the box mission's standoffs. So 25
    # was leaving real near field on the table for no reason, once
    # `measure_near_field.py` showed the near floor is a tilt question at all.
    #
    # +30 IS NOW MEASURED AND IS THE CEILING. 2026-09-08, `find_tilt_stop.py`:
    # with BOTH our clamps opened to 60, the board accepted 30 and refused 35,
    # holding at 29.89 while `clamped` stayed at zero - so the refusal was the
    # board's, not ours. Waveshare's own UI clamps at the same place
    # (`ugv_rpi/cv_ctrl.py:467`). Three independent confirmations.
    #
    # THE BENCH NEVER FOUND THIS. `measure_gimbal.py` phase S logged
    # "commanded +30.0 clamped to +25.0 reached +24.9 ... no stop found": it
    # asked for 30, OUR OWN limit cut it to 25, and it wrote down that it had
    # found nothing. A travel test that cannot exceed the limit it is testing
    # measures the limit, which is why `find_tilt_stop.py` widens both clamps
    # before it asks.
    #
    # CONFIRMED BY THE OPERATOR TOO, which closes the one loose end. Pranav
    # could tilt further with Waveshare's own UI than our commands reached,
    # which would have meant a path we were not using. Checked and settled
    # 2026-09-08: "ya 30 is max". Their UI is UP-POSITIVE, so a LOWER NUMBER
    # there means further down and -30 is already its bottom - the same place.
    #
    # So: 30 degrees down is the limit, from the firmware source, from the
    # board's own refusal, from the vendor's Python, and from the operator.
    # Do not re-open it without a reflash.
    #
    # ONE THING STILL UNSETTLED, and it is not about the limit. A servo
    # CLAMPED at 30 and one pressed against a MECHANICAL stop at 30 report the
    # same angle, so which of the two this is remains unknown. It does not
    # matter for any current decision - either way 30 is what we get - but it
    # would matter to anyone considering a reflash, because a reflash only
    # helps in the first case.
    tilt_min_deg: float = -65.0
    tilt_max_deg: float = +30.0

    # RATES. The ST3215-class serial bus servo's spec sheet is about 0.222 s
    # per 60 degrees at 12 V unloaded, which is 270 deg/s. A camera on the end
    # of a lever is not unloaded, so this is derated by a third:
    #     270 * 2/3 = 180 deg/s
    # A SPEC SHEET IS NOT A MEASUREMENT (box_inspect.CodeSpec says the same
    # about the focal length). REALSENSE_PLAN 2.2 bench step 1 replaces both.
    max_pan_rate_dps: float = 180.0
    max_tilt_rate_dps: float = 180.0

    # Settle time after a large slew, before a frame's angles can be trusted
    # and before its colour is free of motion blur. REALSENSE_PLAN 2.2 lists
    # measuring this as a bench item and names what it decides: "whether
    # frames captured while the gimbal is moving can be coloured at all, or
    # only frames captured while it is parked". 0.15 s is a placeholder with
    # no measurement behind it at all - it is the loosest of these numbers.
    settle_s: float = 0.15

    measured: bool = False

    @classmethod
    def from_dict(cls, d: Dict) -> "GimbalLimits":
        return cls(**{k: d[k] for k in d if k in cls.__dataclass_fields__})

    def as_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ==========================================================================
# THE TWO REGIMES
# ==========================================================================

class SweepRegime(IntEnum):
    """Which sweep the gimbal is running. AN INPUT, NEVER HIDDEN STATE.

    Pranav, 2026-09-06: *"for the most part the tank will use the lidar to
    drive around but there will be times when the tank will be around a lot of
    things and the tank will need to be able to drive out of any situation so
    it should move the gimble to scan the area around the tank QUICKLY and
    drive to the goal."*

    Two cases, and they want opposite things:

      CRUISE  driving normally. The LiDAR is doing the work and the camera is
              topping up the arcs the fan cannot see. SLOW is correct here:
              dwell is what produces usable depth, and REALSENSE_PLAN 2.2
              names the command-to-motion latency as the measurement that
              "decides whether frames captured while the gimbal is moving can
              be coloured at all, or only frames captured while it is parked".
              A frame taken mid-slew may be worth nothing.

      SCAN    the tank needs to know about EVERYTHING around it, quickly.
              Here COVERAGE COMPLETENESS BEATS DWELL BIAS: the statistically
              best-lit part of the surroundings is not the useful part when
              anything might be the thing that matters.

              TWO CONDITIONS PRODUCE IT, added 2026-09-07:

                wedged  `stall_watch.py` already detects it (CLAUDE.md 20.22,
                        and 23.3 where it fired on hardware and the escape
                        worked).
                tight   driving through clutter or a gap the tank has to
                        thread. Pranav, 2026-09-07: *"i want a mode where both
                        the intel cam and the lidar work together to drive the
                        tank. this mode is for driving on high alert where the
                        tank will have to avoid a lot of obstacles and get
                        through tight areas."*

              THERE IS NO THIRD REGIME FOR THE SECOND CONDITION, and that is a
              decision with three reasons behind it rather than a shortcut:

                - the trajectory asked for was "full fast traverse at a deep
                  constant tilt", which IS `_scan_waypoints`. Nothing about
                  its shape differs.
                - the only thing that could differ is the TILT, and the two
                  requirements land within a degree of each other at these
                  limits - inside the 0.98 deg of measured backlash. Wedged
                  wants the deepest reachable; driving wants the deepest at
                  which the top of the camera channel's class is still in
                  frame at the channel's own reporting horizon, which is
                  `_TILT_CLASS_HORIZON_DEG` below. See `SCAN_TILT_DOWN_DEG`.
                - `obs_block` deliberately does NOT put the regime in the
                  observation, so a policy could not tell two regimes apart
                  even if they existed. A member the policy cannot see, whose
                  trajectory is byte-identical, is machinery with no effect.

              WHAT WOULD SPLIT THEM: a measured tilt limit past
              `_TILT_CLASS_HORIZON_DEG`. Then the two requirements stop
              coinciding, ALERT takes the shallower of the two and this
              becomes a real third member. The derivation is already written
              down so that day is an edit and not a rediscovery.

    THE REGIME IS PASSED IN, and that is the part that matters. If the robot
    switched to SCAN on a stall and the simulator never did, the policy would
    meet a gimbal trajectory it had never trained against, which is CLAUDE.md
    section 22 with a new sensor attached. So it is an argument to a pure
    function, both sides derive it from `regime_for()` on the same condition,
    and the condition (`stalled`) is part of the task state the sim also has.

    It is an IntEnum so it survives a trip through a tensor or a JSON log
    without becoming a string nobody can compare.
    """

    CRUISE = 0
    SCAN = 1


def regime_for(stalled: bool, tight: bool = False) -> SweepRegime:
    """The ONE mapping from the tank's situation to which sweep to run.

    A function rather than an `if` at each call site for the same reason
    `sensor_fan` owns the ray angles: two call sites deriving the same thing
    is two places for them to stop agreeing. `stall_watch.py` owns the wedge
    detection and `tight_for` owns the clutter detection; this owns nothing
    but the mapping.

    `tight` DEFAULTS TO FALSE so every existing caller keeps its behaviour
    byte for byte until it is taught the second condition. That matters more
    than it looks: a caller that silently started passing None would flip a
    regime the simulator was not flipping, which is the divergence this whole
    file exists to prevent.

    THE WEDGE WINS WHEN BOTH ARE TRUE. They map to the same regime today so
    the precedence is unobservable, and it is written explicitly anyway,
    because when the two regimes do split (see `SweepRegime`) a tank that is
    BOTH wedged and in clutter is wedged first - that is the condition with an
    escape manoeuvre attached to it.
    """
    if stalled:
        return SweepRegime.SCAN
    return SweepRegime.SCAN if tight else SweepRegime.CRUISE


# -- the second condition, and its threshold is MEASURED off the fan --------
#
# A fan ray reading under this counts as CLOSE. 0.60 m is not a guess: it is
# the value that separates the geometries this robot actually meets, counted
# by marching `sensor_fan.all_angles_rad()` against each one. Rays under the
# threshold, out of 63:
#
#     the real 2.44 m corridor (CLAUDE.md 25.1)     0
#     a 1.2 m corridor                              0
#     driving past one wall at 0.50 m               9
#     a 0.9 m doorway (curriculum level 1-3)       24
#     a 0.7 m doorway (curriculum level 4)         34
#
# That is the discrimination the mode is for: threading a doorway trips it,
# driving alongside a wall does not, and an ordinary room never does.
ALERT_CLOSE_M = 0.60

# ON at 16 and OFF at 8, which is where the table above says to put them: 16
# sits between "one wall at 0.50 m" (9) and "a 0.9 m doorway" (24), so passing
# a wall cannot trip it and threading a gap must.
#
# TWO THRESHOLDS, NOT ONE, and the gap is the whole point. A single threshold
# chatters when the count sits on it, and a gimbal that flips between a dwell
# sweep and a fast traverse every few hundred milliseconds tracks NEITHER
# trajectory - it spends its life slewing between two targets and dwells
# nowhere. Worse for the policy, the sim and the robot would have to agree
# about which side of the threshold a marginal count fell on, and they will
# not, which is a section 22 divergence hiding in a rounding difference.
ALERT_ON_RAYS = 16
ALERT_OFF_RAYS = 8

# The threshold as the OBSERVATION carries it. The fan block is stored divided
# by `sensor_fan.RAY_MAX` and clipped to [0, 1], and `CAM_RAY_MAX_M` above IS
# that same RAY_MAX - `camera_channel` takes its horizon from it precisely so
# the main fan and the camera channel share one scale. Counting in normalised
# units rather than de-normalising means the number compared is the number the
# policy reads, byte for byte, on both sides.
ALERT_CLOSE_NORM = ALERT_CLOSE_M / CAM_RAY_MAX_M


def close_ray_count(rays_norm, valid) -> int:
    """How many rays read closer than `ALERT_CLOSE_M`, from the OBSERVATION.

    `rays_norm` is the fan block as the observation carries it - metres over
    `RAY_MAX`, clipped to [0, 1] - and `valid` is its validity block. Both are
    the whole N_ALL fan, front and rear: a tight place is tight behind you as
    well, and the rear sectors are the half a reversing escape depends on.

    INVALID RAYS DO NOT COUNT, and that is the one judgement in here. An
    unswept bearing has no range to be close, and letting it count would put
    the sweep into SCAN on a cold start in an empty room - every episode
    begins that way since `COLD_START_FRAC` went to 1.0 (CLAUDE.md 14.3), so
    the regime would be wrong for the first seconds of every single episode
    in training and every boot on the robot.

    It lives here rather than at the two call sites because the sim and the
    robot must count the SAME thing: `sim/gimbal_sim.close_ray_count` is the
    batched port and verify_fixlists pins the two against each other, exactly
    as it does for `sweep_angles`.
    """
    r = np.asarray(rays_norm, dtype=np.float64).reshape(-1)
    v = np.asarray(valid, dtype=np.float64).reshape(-1) > 0.5
    if r.shape != v.shape:
        raise ValueError(f"rays {r.shape} and valid {v.shape} must match")
    return int(((r < ALERT_CLOSE_NORM) & v).sum())


def tight_for(n_close: int, was_tight: bool = False) -> bool:
    """Is the tank in clutter tight enough to want full coverage, latched.

    PURE, and the latch state is passed IN rather than kept here, for the same
    reason `regime_for` takes `stalled` rather than reading a stall watcher:
    the simulator runs 4096 of these at once and the robot runs one, and a
    module-level bool would be shared by all of them in the sim and would make
    the two sides disagree on the first marginal count.

    `n_close` is how many rays of the fan read under `ALERT_CLOSE_M`. The
    CALLER counts them, because the caller is the side that owns the fan -
    `sim/tank_task` has it as a tensor and `control_node_v3` has it as the
    observation it just built, and neither should have to hand this module a
    ray array to get one bool back.

    COUNT THEM OFF THE OBSERVATION, not off privileged state. The observation
    is the one thing `test_runtime_v3` pins between the simulator and the
    deployment twin to 1e-6, so a condition derived from it cannot drift the
    way one derived from two separate internal representations can.
    """
    n = int(n_close)
    if was_tight:
        return n > ALERT_OFF_RAYS
    return n >= ALERT_ON_RAYS


# ==========================================================================
# the sweep's shape, and why it is shaped that way
# ==========================================================================
#
# REALSENSE_PLAN 18.4, measured: STRAIGHT ASTERN IS THE WORST DIRECTION THE
# GIMBAL CAN POINT. The occluding silhouette edge is the rear face, 0.185 m
# behind the rotation centre; over the flank it is only 0.095 m off the
# centreline, roughly half as far, so roughly half the shadow:
#
#                        floor shadow beyond the body
#      camera height     over the FLANK      over the REAR
#           0.40 m           0.29 m              0.82 m
#           0.50 m           0.14 m              0.41 m
#           0.60 m           0.10 m              0.27 m
#
# At the 0.50 m height REALSENSE_PLAN 18.3 argues for, the rear shadow is
# 0.41 / 0.14 = 2.93x the flank's. So a CRUISE sweep should spend about 3x as
# long per degree on the flanks and rear quarters as on dead astern, and
# SWEEP_DWELL_RATIO below is exactly that number rounded. That is the
# derivation: the dwell ratio is the shadow ratio.
#
# SCAN drops the bias on purpose. The bias is an argument about which
# direction gives the best picture; a wedged tank needs every direction, and
# the cheapest way to get all of them is a constant-rate traverse.
#
# The bands, by |pan|. These are the SAME constants the CRUISE waypoints are
# built from, so a band boundary and the trajectory cannot drift apart.

# Below this the LiDAR's own 150 degree front fan already looks (CLAUDE.md
# 13.2), so the camera is only in transit here and should not linger.
FRONT_BAND_DEG = 60.0

# 60 to 110 degrees: the FLANK. The live LiDAR FOV is 200 degrees, so beyond
# about 100 degrees the tank is genuinely blind and the camera is the only
# sensor there.
FLANK_BAND_DEG = 110.0

# 110 to 160 degrees: the REAR QUARTER. Blind to the LiDAR, and still cheap in
# shadow terms because the silhouette edge is not yet the full rear face.
QUARTER_BAND_DEG = 160.0

# Beyond 160 degrees is DEAD ASTERN, the 0.41 m shadow. Covered, because the
# rear guard has to be complete, but crossed at transit speed.

# CRUISE transit runs at this fraction of the pan rate ceiling. The remaining
# 30% is headroom, so the policy's own rate command in `action_to_target` has
# somewhere to go on top of a sweep and does not simply saturate against it.
SWEEP_FAST_FRAC = 0.70

# CRUISE dwell speed is this many times slower than its transit speed, which
# makes the dwell per degree this many times higher. Set from the 2.93x shadow
# ratio above.
SWEEP_DWELL_RATIO = 3.0

# SCAN runs the whole traverse at this fraction of the ceiling. Higher than
# CRUISE because getting all the way round quickly is the entire point, and
# still under 1.0 because A SWEEP THE REAL GIMBAL CANNOT TRACK IS A SIM/ROBOT
# DIVERGENCE WITH EXTRA STEPS: the servo would fall behind its own trajectory
# on the robot and not in the simulator. `_apply_limits` asserts the built
# table never demands more than the ceiling, for both regimes.
SCAN_FAST_FRAC = 0.90

# TILT DURING CRUISE. Looking forward the camera should be near level, to see
# far. Looking astern it should be down, to see the floor behind the body, and
# the number is set by the shadow it has to clear: at CAMERA_HEIGHT_M the rear
# floor shadow is 0.82 m, and a tilt of t degrees down puts the centre ray on
# the floor at CAMERA_HEIGHT_M / tan(t) metres out. 20 degrees down lands at
# 1.12 m, comfortably BEYOND the 0.82 m shadow. Raising the camera to the
# 0.50 m REALSENSE_PLAN 18.3 wants shrinks the shadow to 0.41 m and this still
# clears it.
#
# AND THIS IS WHY CRUISE DOES NOT USE THE FULL TILT while SCAN does. Asked
# 2026-09-08 after watching a live sweep reach only +19.7 deg: at 30 degrees
# down the centre ray lands at 0.4064 / tan(30) = 0.70 m, which is INSIDE the
# 0.82 m shadow - the middle of the picture would be aimed at floor the tank's
# own body is blocking. So the two regimes differ on purpose:
#
#     CRUISE  20 deg down astern   centre ray at 1.12 m, clear of the shadow
#     SCAN    30 deg down          near field beats range when you are wedged
#
# The clause that USED to be here, "stays inside the +25 down limit with 5
# degrees to spare", is deleted rather than updated: the limit is +30 now
# (measured 2026-09-08, three ways), so it justified nothing even before it
# went stale. The shadow is the whole reason.
SWEEP_TILT_FRONT_DEG = 5.0
SWEEP_TILT_REAR_DEG = 20.0

# TILT DURING SCAN is CONSTANT, and it is DERIVED. It read a typed 20.0 until
# 2026-09-07, argued from reaching "within 3 cm of the closest floor the
# camera can see at all" - the 0.324 m `NEAR_FIELD_BLIND_M`. That disc is now
# ZERO (`measure_near_field.py` measured the minimum range at 0.35 m, below
# the lens), so the argument is void: there is no closest floor to reach, and
# tilting further down buys near field all the way to the stop.
#
# TWO REQUIREMENTS BOUND IT, and it is the smaller of them:
#
#   the deepest the gimbal can go        `tilt_max_deg`, +30 at the firmware
#   the deepest at which the TOP of the  `_TILT_CLASS_HORIZON_DEG`. Below this
#   camera channel's class is still in   the far edge of the frame climbs
#   frame at the channel's own horizon   inside the 3.0 m the channel reports,
#                                        so the sweep would be throwing away
#                                        range the channel was going to use.
#
# The second is 35.5 degrees, so at today's limits the FIRST binds and this is
# 30.0. They are within a degree of each other, which is inside the measured
# 0.98 degrees of backlash - and that is precisely why the driving-in-clutter
# case does not get a regime of its own (see `SweepRegime`). A measured stop
# past 35.5 separates them.
#
# THE CLASS HORIZON IS A TRUE ANGLE AND THE LIMIT IS A COMMANDED ONE, so one
# has to be converted before they can be compared. `TILT_ZERO_DEG` is that
# conversion and it is applied here rather than left to the reader.
#
#     class horizon, TRUE       35.47 deg   the geometry above
#     the same, as a COMMAND    30.84 deg   minus TILT_ZERO_DEG
#     firmware max command      30.00 deg   -> the camera truly at 34.63
#     so the LIMIT binds        30.00 commanded
#
# At commanded 30 the frame's bottom edge lands 0.201 m from the lens and the
# top of the class stays in frame out to 3.46 m, past the 3.0 m the channel
# reports. So nothing is lost at the far end and this is the whole of the
# available travel.
_TILT_CLASS_HORIZON_TRUE_DEG = (
    math.degrees(math.atan((CAMERA_HEIGHT_M - LOW_CLASS_TOP_M) / CAM_RAY_MAX_M))
    + DEPTH_VFOV_HALF_DEG)
_TILT_CLASS_HORIZON_DEG = _TILT_CLASS_HORIZON_TRUE_DEG - TILT_ZERO_DEG
SCAN_TILT_DOWN_DEG = min(_TILT_CLASS_HORIZON_DEG,
                         GimbalLimits().tilt_max_deg)


# ==========================================================================
# module state, bound by _apply_limits so nothing derived can be skipped
# ==========================================================================

CALIB_PATH = "tank_gimbal_calib.json"

# Every one of these is REBOUND by `_apply_limits`. They are declared here
# only so a reader can see the public surface in one place; the values are set
# at import, below.
PAN_MIN_DEG: float
PAN_MAX_DEG: float
TILT_MIN_DEG: float
TILT_MAX_DEG: float
MAX_PAN_RATE_DPS: float
MAX_TILT_RATE_DPS: float
SETTLE_S: float
SWEEP_PERIOD_S: float
SCAN_PERIOD_S: float
LIMITS_MEASURED: bool

_LIMITS: GimbalLimits
_LIMITS_SOURCE: str

# One (times, pans, coverage_time) table per regime, keyed by the enum.
# Rebuilt by `_apply_limits` because every one depends on the pan limits and
# on the rate ceiling.
_TABLE: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}


def _cruise_waypoints(pan_min: float, pan_max: float
                      ) -> List[Tuple[float, bool]]:
    """(pan_deg, is_fast) waypoints for one CRUISE period, in order.

    `is_fast` is the speed class used to REACH that waypoint from the previous
    one. The left half runs out to the positive stop and back, the right half
    mirrors it, and the cycle closes at 0 so the trajectory is continuous
    across the period boundary as well as inside it.

    Every angle is clamped into the pan range, so a bench that narrows the
    limits shortens the sweep instead of commanding through a stop. A narrowed
    range collapses some segments to zero length, which costs nothing: a
    zero-length segment takes zero time and the table just has a repeat in it.
    """
    def _c(a: float) -> float:
        return min(max(a, pan_min), pan_max)

    out: List[Tuple[float, bool]] = []
    for stop in (pan_max, pan_min):
        s = 1.0 if stop >= 0.0 else -1.0
        # front transit, flank dwell, quarter dwell, astern dash out and back,
        # quarter dwell, flank dwell, front transit.
        out.append((_c(s * FRONT_BAND_DEG), True))
        out.append((_c(s * FLANK_BAND_DEG), False))
        out.append((_c(s * QUARTER_BAND_DEG), False))
        out.append((_c(stop), True))
        out.append((_c(s * QUARTER_BAND_DEG), True))
        out.append((_c(s * FLANK_BAND_DEG), False))
        out.append((_c(s * FRONT_BAND_DEG), False))
        out.append((_c(0.0), True))
    return out


def _scan_waypoints(pan_min: float, pan_max: float
                    ) -> List[Tuple[float, bool]]:
    """(pan_deg, is_fast) waypoints for one SCAN period. No dwell, no bias.

    Straight out to one stop, straight across to the other, straight back to
    centre. Every bearing is visited once on the way out and once on the way
    back, at one constant rate, which is the shortest continuous path that
    covers the whole range from a standing start at 0.

    Everything is `is_fast`, and `_apply_limits` gives SCAN its own rate
    (`SCAN_FAST_FRAC`), so "fast" here is faster than "fast" in CRUISE.
    """
    return [(pan_max, True), (pan_min, True), (0.0, True)]


def _build(wps: List[Tuple[float, bool]], fast: float, slow: float,
           pan_min: float, pan_max: float
           ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Cumulative times, pan waypoints, and the time to cover the whole range.

    Coverage is measured EXACTLY rather than sampled: the running min and max
    of the visited pan can only change at a waypoint, so the first waypoint at
    which both stops have been reached IS the coverage time. That matters
    because the number gets printed for comparison against the bench, and a
    sampled figure would carry the sample spacing as an error nobody could see.
    """
    pans = [0.0]
    times = [0.0]
    lo = hi = 0.0
    cover = float("inf")
    for pan, is_fast in wps:
        d = abs(pan - pans[-1])
        times.append(times[-1] + d / (fast if is_fast else slow))
        pans.append(pan)
        lo, hi = min(lo, pan), max(hi, pan)
        if (cover == float("inf")
                and lo <= pan_min + 1e-9 and hi >= pan_max - 1e-9):
            cover = times[-1]
    return (np.asarray(times, dtype=np.float64),
            np.asarray(pans, dtype=np.float64), float(cover))


def _apply_limits(lim: GimbalLimits, source: str) -> None:
    """Bind every public constant, and everything DERIVED from one, together.

    This is one function rather than a block of assignments so that
    `SWEEP_PERIOD_S`, `SCAN_PERIOD_S` and both sweep tables cannot be left
    stale by a `load_calibration` that only remembered to update the limits.
    CLAUDE.md 18.1 is the lesson from the other direction: version-bumping one
    caller is not version-bumping the project.
    """
    global _LIMITS, _LIMITS_SOURCE, LIMITS_MEASURED, _TABLE
    global PAN_MIN_DEG, PAN_MAX_DEG, TILT_MIN_DEG, TILT_MAX_DEG
    global MAX_PAN_RATE_DPS, MAX_TILT_RATE_DPS, SETTLE_S
    global SWEEP_PERIOD_S, SCAN_PERIOD_S

    # A calibration that cannot be executed is refused, loudly, rather than
    # producing a gimbal that silently cannot move. A zero pan span would also
    # divide by zero when the sweep period is derived.
    if not lim.pan_max_deg > lim.pan_min_deg:
        raise ValueError(f"pan range must be non-empty, got "
                         f"[{lim.pan_min_deg}, {lim.pan_max_deg}]")
    if not lim.tilt_max_deg > lim.tilt_min_deg:
        raise ValueError(f"tilt range must be non-empty, got "
                         f"[{lim.tilt_min_deg}, {lim.tilt_max_deg}]")
    if lim.max_pan_rate_dps <= 0.0 or lim.max_tilt_rate_dps <= 0.0:
        raise ValueError(f"rates must be positive, got "
                         f"{lim.max_pan_rate_dps}, {lim.max_tilt_rate_dps}")

    _LIMITS = lim
    _LIMITS_SOURCE = source
    LIMITS_MEASURED = bool(lim.measured)
    PAN_MIN_DEG = float(lim.pan_min_deg)
    PAN_MAX_DEG = float(lim.pan_max_deg)
    TILT_MIN_DEG = float(lim.tilt_min_deg)
    TILT_MAX_DEG = float(lim.tilt_max_deg)
    MAX_PAN_RATE_DPS = float(lim.max_pan_rate_dps)
    MAX_TILT_RATE_DPS = float(lim.max_tilt_rate_dps)
    SETTLE_S = float(lim.settle_s)

    c_fast = SWEEP_FAST_FRAC * MAX_PAN_RATE_DPS
    s_fast = SCAN_FAST_FRAC * MAX_PAN_RATE_DPS
    table = {
        int(SweepRegime.CRUISE): _build(
            _cruise_waypoints(PAN_MIN_DEG, PAN_MAX_DEG),
            c_fast, c_fast / SWEEP_DWELL_RATIO, PAN_MIN_DEG, PAN_MAX_DEG),
        int(SweepRegime.SCAN): _build(
            _scan_waypoints(PAN_MIN_DEG, PAN_MAX_DEG),
            s_fast, s_fast, PAN_MIN_DEG, PAN_MAX_DEG),
    }
    for reg, (times, pans, _cov) in table.items():
        if times[-1] <= 0.0:
            raise ValueError("pan range is too narrow for the sweep to move")
        # THE SWEEP MUST BE EXECUTABLE BY THE SERVO IT WAS BUILT FOR. This
        # cannot fail at the placeholder limits by construction (both
        # fractions are under 1.0), but a hand-edited waypoint list or a
        # calibration with a lower rate than a sweep assumes fails HERE, at
        # import, rather than out on the floor as a gimbal falling behind its
        # own trajectory on the robot and not in the simulator.
        rate = np.diff(pans) / np.maximum(np.diff(times), 1e-12)
        worst = float(np.max(np.abs(rate))) if len(rate) else 0.0
        if worst > MAX_PAN_RATE_DPS * (1.0 + 1e-9):
            raise ValueError(
                f"{SweepRegime(reg).name} sweep demands {worst:.1f} deg/s of "
                f"pan against a {MAX_PAN_RATE_DPS:.1f} deg/s ceiling")
    _TABLE = table

    # DERIVED, never typed: each is exactly how long its trajectory takes at
    # the rates above. At the placeholder limits CRUISE is 12.06 s and SCAN is
    # 4.44 s.
    SWEEP_PERIOD_S = float(table[int(SweepRegime.CRUISE)][0][-1])
    SCAN_PERIOD_S = float(table[int(SweepRegime.SCAN)][0][-1])


def load_calibration(path: str = CALIB_PATH) -> GimbalLimits:
    """The gimbal limits, from the bench file if there is one.

    Same shape and same reasoning as `colour_fusion.load_mount` and
    `sensor_geom.load_level_rotation`: every calibration on this robot writes a
    JSON the node loads automatically, so there is nothing to copy by hand and
    nothing to forget to copy (CLAUDE.md 11.6).

    Returns the PLACEHOLDER limits, and says so, when the file is absent -
    which is the state the whole gimbal is in until REALSENSE_PLAN 2.2 bench
    step 1 has been walked. `LIMITS_MEASURED` stays False in that case and it
    is the flag a launch banner should key its warning off.

    UNKNOWN KEYS ARE REFUSED. A misspelled `pan_max` silently ignored leaves
    the sweep running to a placeholder limit with a calibration file sitting
    there saying it was measured, which is CLAUDE.md 18.1 exactly: a stale name
    is still a valid name.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            cal = json.load(f)
    except FileNotFoundError:
        _apply_limits(GimbalLimits(), f"PLACEHOLDER (no {path})")
        print(f"[gimbal] no {path}, using PLACEHOLDER limits. Nothing here "
              f"has been on a bench - REALSENSE_PLAN 2.2 step 1.")
        return _LIMITS
    # The extras a bench run legitimately records beside the limits. They are
    # ALLOWED, not parsed: this module owns the kinematic limits and nothing
    # else, so it must not silently drop a key another module needs while
    # still refusing a key nobody does.
    #
    # `driver` is a nested object owned by `gimbal_driver.py`: the board's
    # feedback rate, the command-to-motion latency, the read-back scatter, the
    # settle band, the two firmware sign conventions and the parked pose. None
    # of those is a LIMIT, so none belongs in `GimbalLimits` - but they come
    # off the SAME bench run as the limits do (REALSENSE_PLAN 2.2 measures
    # them in one pass), and splitting one measurement across two files gives
    # them somewhere to disagree. One file, one run, each module reading its
    # own half.
    known = set(GimbalLimits.__dataclass_fields__)
    unknown = sorted(set(cal) - known - {"method", "notes", "backlash_deg",
                                         "positions", "date", "driver"})
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}. Known keys are "
                         f"{sorted(known)}")
    lim = GimbalLimits.from_dict(cal)
    _apply_limits(lim, path)
    print(f"[gimbal] limits from {path}: "
          f"pan [{PAN_MIN_DEG:+.1f}, {PAN_MAX_DEG:+.1f}] deg, "
          f"tilt down [{TILT_MIN_DEG:+.1f}, {TILT_MAX_DEG:+.1f}] deg, "
          f"rates {MAX_PAN_RATE_DPS:.0f}/{MAX_TILT_RATE_DPS:.0f} deg/s, "
          f"cruise {SWEEP_PERIOD_S:.2f} s / scan {SCAN_PERIOD_S:.2f} s, "
          f"{'MEASURED' if LIMITS_MEASURED else 'NOT measured'}")
    return lim


def limits_source() -> str:
    """Which source the limits in force came from, for a banner or a log.

    A drive log that cannot say what contract it ran under is how the low
    channel survived two weeks (CLAUDE.md 17.3, 22.7), so this string belongs
    in the `config` event beside `vsrc` and `low_channel`.
    """
    return _LIMITS_SOURCE


def limits() -> GimbalLimits:
    """The full set in force, for logging or for a caller that wants a copy."""
    return _LIMITS


def sweep_period_s(regime: SweepRegime = SweepRegime.CRUISE) -> float:
    """How long one full cycle of `regime` takes, in seconds. DERIVED."""
    return float(_TABLE[int(regime)][0][-1])


def coverage_time_s(regime: SweepRegime = SweepRegime.CRUISE) -> float:
    """Seconds from the start of a cycle until EVERY bearing has been looked at.

    This is the number the two regimes exist to trade, so it is computed from
    the rate limits rather than asserted, and the test prints it. At the
    placeholder limits:

        CRUISE   9.05 s to cover the full range, 12.06 s per cycle
        SCAN     3.33 s to cover the full range,  4.44 s per cycle

    So SCAN gets all the way round 2.7x sooner, which is the whole point of
    having it. WHEN THE GIMBAL IS FINALLY CONNECTED, compare these against the
    bench: they scale exactly as `1 / max_pan_rate_dps`, so a servo half as
    fast as the derated spec sheet doubles both.
    """
    return float(_TABLE[int(regime)][2])


# Bind the placeholders at import, silently. `load_calibration()` is what
# prints, because a module that talks on import is a module that talks inside
# every test and every subprocess.
_apply_limits(GimbalLimits(), "PLACEHOLDER (never loaded)")


# ==========================================================================
# the state, and the functions everything else imports
# ==========================================================================

@dataclass(frozen=True)
class GimbalState:
    """Where the gimbal is and how fast it is actually moving.

    THE RATES ARE ACHIEVED, NOT COMMANDED, and that is the whole reason this
    is a dataclass rather than two floats. CLAUDE.md 17.3: the policy's
    `obs[13]` and `obs[14]` on the robot were a first-order lag applied to the
    last COMMANDED wheel speeds, so "the policy's sense of its own rotation is
    a 0.986x echo of its own command, by construction. It cannot disagree with
    the command about anything." The observation trained against the exact
    true velocity and deployed against a model of its own output, and it took
    four months to find.

    `step_towards` fills these in from the motion that actually happened after
    the rate limit and the clamp, so `obs_block` reports what the servo DID.
    """

    pan_deg: float
    tilt_deg: float
    pan_rate_dps: float
    tilt_rate_dps: float


def clamp(pan_deg: float, tilt_deg: float) -> Tuple[float, float]:
    """Both angles brought inside the limits in force.

    Pan CLAMPS rather than wrapping. See `GimbalLimits.pan_min_deg` for why
    that is the conservative direction: commanding through a hard stop that
    exists is destructive, refusing to cross one that does not merely costs
    coverage, and which of the two this gimbal has is not yet known.
    """
    p = min(max(float(pan_deg), PAN_MIN_DEG), PAN_MAX_DEG)
    t = min(max(float(tilt_deg), TILT_MIN_DEG), TILT_MAX_DEG)
    return p, t


def sweep_angles(t_s: float,
                 regime: SweepRegime = SweepRegime.CRUISE
                 ) -> Tuple[float, float]:
    """The scripted sweep at time `t_s`. Deterministic, pure, and periodic.

    REALSENSE_PLAN 18.4 is the requirement and it is not a style preference:

        "The moment the POLICY reads it, the sweep must be deterministic and
        reproducible in the simulator, because a policy trained against one
        gimbal behaviour and deployed against another is section 22 with a new
        sensor attached... it is an argument for a scripted, periodic sweep
        rather than a reactive one: it covers everything, it is identical in
        sim and on the robot, and it can be written down in one function that
        both sides import."

    This is that function. No state, no random number generator, no wall
    clock: the same `(t_s, regime)` gives the same angles on a Jetson and
    inside a 4096-environment training batch, forever. BOTH REGIMES COME OUT
    OF THIS ONE FUNCTION rather than out of two that could drift.

    -- CRUISE ------------------------------------------------------------

    THE DWELL IS DELIBERATELY UNEVEN, and the numbers are REALSENSE_PLAN
    18.4's. Dead astern casts a 0.41 m floor shadow beyond the body against
    0.14 m over the flank at the same camera height, because the occluding
    silhouette edge is 0.185 m behind the rotation centre at the rear and only
    0.095 m off the centreline at the flank. So astern is the WORST direction
    the gimbal can point, and CRUISE crosses it at transit speed while
    lingering over the flanks and the rear quarters. At the placeholder
    limits, measured over a full period:

        band            |pan|          share of the period   per degree
        FRONT           0 to 60          15.8%   transit       0.13%/deg
        FLANK          60 to 110         39.5%   DWELL         0.39%/deg
        REAR QUARTER  110 to 160         39.5%   DWELL         0.39%/deg
        DEAD ASTERN   160 to 180          5.3%   transit       0.13%/deg

    Flanks and quarters together get 79% of the period, and 3.0x the dwell per
    degree that astern gets - which is SWEEP_DWELL_RATIO, set from the 2.93x
    shadow ratio. The sweep spends extra time on a direction in proportion to
    how much better that direction sees.

    TILT ramps with |pan|, near level ahead and `SWEEP_TILT_REAR_DEG` down
    astern, so the rear pass looks at the floor behind the body rather than
    over it.

    -- SCAN --------------------------------------------------------------

    Constant rate, no dwell, no bias, tilt pinned at `SCAN_TILT_DOWN_DEG`.
    When the tank is wedged it needs to know about ALL of its surroundings,
    not the statistically best-lit part of them, so completeness beats the
    shadow argument. It gets all the way round in `coverage_time_s(SCAN)`
    against `coverage_time_s(CRUISE)` - 3.33 s against 9.05 s at the
    placeholder limits, 2.7x sooner.

    IT IS FAST IN COVERAGE, NOT IN A WAY THE SERVO CANNOT EXECUTE.
    `SCAN_FAST_FRAC` is 0.90 of the rate ceiling and `_apply_limits` asserts
    the built table never exceeds it, because a sweep the real gimbal cannot
    track is a sim/robot divergence with extra steps.

    -- WHAT THIS CANNOT DO -----------------------------------------------

    NO REGIME REACHES THE IMMEDIATE NEAR FIELD. The floor is blind inside
    `NEAR_FIELD_BLIND_M` (0.324 m at the current lens height) whatever the
    tilt, because the minimum range is a SLANT range. That is mechanical and
    REALSENSE_PLAN 18.3's answer is to raise the lens to 0.52 m, not to point
    it differently.

    -- SWITCHING REGIME --------------------------------------------------

    `sweep_angles(t, CRUISE)` and `sweep_angles(t, SCAN)` are different
    trajectories, so switching mid-flight steps the TARGET. That is fine and
    it is why this function returns a target rather than assigning a position:
    `step_towards` rate-limits the approach, so the gimbal slews to the new
    trajectory over at most `pan span / MAX_PAN_RATE_DPS` seconds instead of
    teleporting. The simulator does exactly the same, because it calls exactly
    the same two functions.
    """
    times, pans, _cov = _TABLE[int(regime)]
    period = float(times[-1])
    u = float(t_s) % period
    # Segment index: the first waypoint whose cumulative time is past `u`.
    i = int(np.searchsorted(times, u, side="right"))
    i = min(max(i, 1), len(times) - 1)
    t0, t1 = times[i - 1], times[i]
    p0, p1 = pans[i - 1], pans[i]
    f = 0.0 if t1 <= t0 else (u - t0) / (t1 - t0)
    pan = float(p0 + f * (p1 - p0))
    if regime == SweepRegime.SCAN:
        tilt = SCAN_TILT_DOWN_DEG
    else:
        span = max(PAN_MAX_DEG, -PAN_MIN_DEG)
        frac = 0.0 if span <= 0.0 else min(abs(pan) / span, 1.0)
        tilt = SWEEP_TILT_FRONT_DEG + frac * (SWEEP_TILT_REAR_DEG
                                              - SWEEP_TILT_FRONT_DEG)
    return clamp(pan, tilt)


def step_towards(state: GimbalState,
                 target_pan_deg: float,
                 target_tilt_deg: float,
                 dt_s: float) -> GimbalState:
    """Advance the gimbal toward a target for `dt_s`, as a SERVO would.

    Not an ideal integrator. Three things a real ST3215 does and a naive
    `state = target` does not:

      RATE LIMIT   each axis moves at most `MAX_*_RATE_DPS * dt_s`, and the
                   two axes are limited INDEPENDENTLY because they are
                   separate servos. A diagonal slew is not slower than an
                   axis-aligned one.
      CLAMP        the result is inside the limits, so a target beyond a stop
                   parks against the stop rather than passing through it.
      ACHIEVED     the returned rates are `(new - old) / dt`, the motion that
                   ACTUALLY happened, never the rate that was asked for.

    That last one is CLAUDE.md 17.3 applied before it can bite a second time.
    On the robot `obs[13]` and `obs[14]` were a model of the wheel COMMAND
    rather than a measurement, so the policy could not disagree with itself
    about a slipping track, a stalled one or a dropped write, and it trained
    against exact truth and deployed against an echo. A gimbal that reports
    its commanded rate while stalled against a stop, or while rate-limited,
    hands the policy the identical lie. Reporting the achieved rate means a
    policy asking for more than the servo can give SEES that it did not get
    it.

    `dt_s <= 0` returns the same angles with zero rates. No time passed, so
    nothing moved, and there is no rate to divide out.
    """
    p_now, t_now = clamp(state.pan_deg, state.tilt_deg)
    if dt_s <= 0.0:
        return GimbalState(p_now, t_now, 0.0, 0.0)

    p_tgt, t_tgt = clamp(target_pan_deg, target_tilt_deg)
    dp_max = MAX_PAN_RATE_DPS * dt_s
    dt_max = MAX_TILT_RATE_DPS * dt_s
    dp = min(max(p_tgt - p_now, -dp_max), dp_max)
    dtil = min(max(t_tgt - t_now, -dt_max), dt_max)
    p_new, t_new = clamp(p_now + dp, t_now + dtil)
    return GimbalState(p_new, t_new,
                       (p_new - p_now) / dt_s,
                       (t_new - t_now) / dt_s)


def action_to_target(state: GimbalState,
                     a_pan: float,
                     a_tilt: float) -> Tuple[float, float]:
    """A policy action in [-1, 1]^2 to a target angle pair.

    THIS IS A RATE COMMAND, NOT A POSITION COMMAND, and the reason is the
    decision rate. The policy decides once per `POLICY_DT_S` (80 ms,
    S.POLICY_DECIM 4 body steps at 50 Hz, CLAUDE.md 13.3) and its action is
    HELD for the four body steps in between. A position command would let
    `a_pan = +1` mean "be at +180 now", which the servo cannot do and the
    simulator would happily do - and a policy trained to teleport its camera
    deploys onto one that cannot, which is section 22 with a new sensor
    attached.

    So the action is a fraction of the rate ceiling, integrated over exactly
    one policy period:

        target = angle_now + a * MAX_RATE * POLICY_DT_S

    and `step_towards` then rate-limits the approach at the body rate. At
    `a = +1` the target is exactly one policy period of travel at full rate
    ahead, so the servo is saturated for the whole period and arrives just as
    the next decision lands. At `a = 0` the target is where it already is, so
    the gimbal HOLDS - which matters, because a zero action must mean "stay"
    and not "return to centre". Identical arithmetic in the sim and on the
    robot, because both call this function.

    The result is clamped, so an action pushing into a stop yields the stop
    and `step_towards` then reports an achieved rate of zero. The policy can
    therefore observe that it is jammed.
    """
    pan = state.pan_deg + float(a_pan) * MAX_PAN_RATE_DPS * POLICY_DT_S
    tilt = state.tilt_deg + float(a_tilt) * MAX_TILT_RATE_DPS * POLICY_DT_S
    return clamp(pan, tilt)


def obs_block(state: GimbalState) -> np.ndarray:
    """The gimbal's contribution to the policy observation. Every entry in [-1, 1].

    PAN IS SIN AND COS, NEVER A RAW ANGLE. Pan wraps: +179 and -179 degrees
    are two degrees apart and a normalised angle reports them as +0.994 and
    -0.994, a step of 1.99 across a boundary the hardware does not have. A
    network cannot learn a discontinuity that is not in the world, and this
    project already shipped exactly that failure - CLAUDE.md 14.1, obs 6/7
    carried a WORLD-frame absolute yaw into a robot-frame observation and the
    test that passed asserted `sin^2 + cos^2 = 1`, which is true in either
    frame. Every other angle in the 258-dim vector is already sin/cos for the
    same reason and this one matches.

    TILT IS NORMALISED, because tilt does NOT wrap - it has hard stops - so
    the two ends are genuinely different places and a single number that hits
    -1 at one stop and +1 at the other is the honest encoding. The range is
    asymmetric (-65 up to +25 down at the placeholder limits), so it is mapped
    through its own midpoint rather than divided by a max:

        mid  = (TILT_MIN + TILT_MAX) / 2      -20.0 deg at the placeholders
        half = (TILT_MAX - TILT_MIN) / 2       45.0 deg
        norm = (tilt - mid) / half            exactly -1 and +1 at the stops

    BOTH RATES ARE INCLUDED, normalised by their own ceiling and clipped. They
    are the ACHIEVED rates `step_towards` measured, not commanded ones, so a
    policy jammed against a stop reads zero and can act on it.

    THE REGIME IS DELIBERATELY NOT IN HERE, and that is a decision rather than
    an oversight. The regime is `regime_for(stalled)`, and `stalled` is task
    state the policy's observation already carries elsewhere; a second copy of
    one bit would be a second thing to keep in sync for no new information.
    Where the camera IS and how fast it is moving is what this block is for.

    The layout, and `GIMBAL_OBS_N` is `len()` of this, computed at import:

        0  sin(pan)          left-positive, wraps cleanly
        1  cos(pan)          +1 dead ahead, -1 dead astern
        2  tilt, normalised  -1 fully up, +1 fully down
        3  pan rate / ceiling
        4  tilt rate / ceiling
    """
    pan = math.radians(float(state.pan_deg))
    mid = 0.5 * (TILT_MIN_DEG + TILT_MAX_DEG)
    half = 0.5 * (TILT_MAX_DEG - TILT_MIN_DEG)
    tilt_n = (float(state.tilt_deg) - mid) / half
    return np.array([
        math.sin(pan),
        math.cos(pan),
        min(max(tilt_n, -1.0), 1.0),
        min(max(float(state.pan_rate_dps) / MAX_PAN_RATE_DPS, -1.0), 1.0),
        min(max(float(state.tilt_rate_dps) / MAX_TILT_RATE_DPS, -1.0), 1.0),
    ], dtype=np.float64)


# DERIVED FROM THE FUNCTION, NEVER TYPED. CLAUDE.md 13.3 is explicit about why
# this cannot be an integer literal: the observation width "read 212 while the
# fan was 40 + 11 earlier the same day, which is exactly why the FORMULA is
# the contract and the integer is not". Adding an entry to `obs_block` moves
# this automatically; typing `GIMBAL_OBS_N = 5` here would let the two drift,
# and verify_fixlists 30 mutation-tests that it is a call rather than a
# constant.
GIMBAL_OBS_N = len(obs_block(GimbalState(0.0, 0.0, 0.0, 0.0)))


__all__ = [
    "GimbalLimits", "GimbalState", "SweepRegime",
    "PAN_MIN_DEG", "PAN_MAX_DEG", "TILT_MIN_DEG", "TILT_MAX_DEG",
    "MAX_PAN_RATE_DPS", "MAX_TILT_RATE_DPS", "SETTLE_S",
    "SWEEP_PERIOD_S", "SCAN_PERIOD_S", "GIMBAL_OBS_N", "POLICY_DT_S",
    "LIMITS_MEASURED", "CAMERA_HEIGHT_M", "MIN_RANGE_M", "NEAR_FIELD_BLIND_M",
    "DEPTH_VFOV_HALF_DEG",
    "FRONT_BAND_DEG", "FLANK_BAND_DEG", "QUARTER_BAND_DEG",
    "SWEEP_FAST_FRAC", "SWEEP_DWELL_RATIO", "SCAN_FAST_FRAC",
    "SWEEP_TILT_FRONT_DEG", "SWEEP_TILT_REAR_DEG", "SCAN_TILT_DOWN_DEG",
    "LOW_CLASS_TOP_M", "CAM_RAY_MAX_M", "TILT_ZERO_DEG",
    "ALERT_CLOSE_M", "ALERT_ON_RAYS", "ALERT_OFF_RAYS", "ALERT_CLOSE_NORM",
    "tight_for", "close_ray_count",
    "clamp", "sweep_angles", "step_towards", "action_to_target", "obs_block",
    "regime_for", "sweep_period_s", "coverage_time_s",
    "load_calibration", "limits", "limits_source", "CALIB_PATH",
]
