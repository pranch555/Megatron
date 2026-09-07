"""The constants, each with the distribution it came from beside it.

CLAUDE.md 13.6b: "write down the distribution, the criterion, or the
derivation NEXT TO the number. A bare constant can only be trusted. A constant
with its derivation beside it can be CHECKED, and checking is what caught all
three."

WHERE THE NUMBERS COME FROM. One honest recorded drive, replayed through the
shipped `DriftWatch` with the alarm levels opened so nothing was gated out:

    sessions/cam_2026-09-05_21-25-02   277 frames over 234 s
    logs/drive_v3_2026-09-05_21-25-02.jsonl   the matching 50 Hz pose stream
    5.68 m of path, 1229 deg of total rotation, 53% of frame pairs parked
    202 windows with an opinion, 68 without

Reproduce all of it with:

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python drift_check.py --measure \
        sessions/cam_2026-09-05_21-25-02 \
        --log logs/drive_v3_2026-09-05_21-25-02.jsonl

ONE SESSION IS ONE SESSION. It is a slow indoor drive on one floor with one
light level, and it is the only session that exists. The alarm levels below
are set from a DERIVATION that covers regimes this drive never entered, with
the measured distribution beside them as the check that the derivation is not
absurdly loose. Re-measure on the next honest drive; the command is above.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as _replace
from typing import Any


@dataclass(frozen=True)
class Thresholds:
    """Everything tunable, in one place, so a run can say what it ran under."""

    # -- the window -------------------------------------------------------
    #
    # Chosen by sweep, not by taste. Measured on the session above, with the
    # count of windows the detector could form an opinion about and the worst
    # honest disagreement in each:
    #
    #   window  pair   opinion/silent   |path_gap| max   vec_gap max
    #     3 s   0.7 s      93 / 179          9.9 cm         12.0 cm
    #     4 s   0.7 s     202 /  68         11.5           12.0
    #     5 s   0.7 s     241 /  27         12.0           17.1
    #     6 s   0.7 s     258 /  10         12.5           18.8
    #
    # 3 s is silent two thirds of the time at this session's frame cadence and
    # 5 s and beyond let `vec_gap` accumulate half again as much noise. 4 s
    # keeps three quarters of the windows and the tightest tail.
    #
    # A DRIFT'S SIGNAL GROWS WITH THE WINDOW AND THE NOISE DOES NOT, which is
    # the whole reason to accumulate at all: the residuals of a real drift
    # point the same way and add as N, while camera noise is zero mean and
    # adds as sqrt(N). The detection floor is therefore threshold / window,
    # and at 0.25 m over 4 s that is 6.3 cm of phantom motion per second, or
    # 20% of V_MAX.
    window_s: float = 4.0

    # HOW FAR APART THE PAIRS ARE, AND IT IS AN OPERATING POINT RATHER THAN A
    # RATE LIMIT. The camera worker fuses at 5 Hz, so pairing every frame
    # would put pairs 0.2 s apart. Two measurements say not to:
    #
    #   FAST-LIO's position JITTERS. On a parked tank the LiDAR reports 3.4 mm
    #   of step per pair (p50) where the camera reports 0.4 mm, so a path
    #   summed over N pairs carries a POSITIVE bias of about 3.7 mm per pair
    #   whatever the spacing. Three times the pairs is three times the bias
    #   against the same real motion. (This is CLAUDE.md 15.9's "a parked tank
    #   accrues 0.033 m/s of fake path" seen from the other end.)
    #
    #   The distribution below was measured at the 0.73 s median cadence the
    #   2026-09-05 session happens to have. Holding the live spacing at 0.70 s
    #   means the threshold is measured AT the operating point instead of
    #   extrapolated to it.
    #
    # It also costs a third as much CPU. A shorter period is defensible and
    # requires re-measuring everything below; a longer one starves the window.
    pair_period_s: float = 0.70

    # A window shorter than this fraction of `window_s` is not a window. The
    # pairs are irregular because the camera cadence is, so demanding a full
    # span would refuse most of them; 0.60 x 4 s is 2.4 s, which still holds
    # at least three pairs.
    min_span_frac: float = 0.60

    # Fewer than three pairs is not an accumulation, it is a sample. With two
    # the `coherence` statistic - the thing that separates a one sided drift
    # from noise - cannot mean anything.
    min_pairs: int = 3

    # Solved pairs over pairs offered. Below this the window is NO OPINION and
    # not OK. Measured on the honest session: p50 0.75, minimum 0.60, and the
    # camera refused only 5 of 201 pairs outright, so this bites on a pose
    # that could not be resolved rather than on a camera that could not see.
    min_coverage: float = 0.60

    # -- the alarm levels -------------------------------------------------
    #
    # THE TRANSLATION CHANNELS, over one `window_s`. Measured on 202 honest
    # windows:
    #
    #                    p50     p90     p99     max
    #   |path_gap|      1.9 cm  5.5 cm  10.0 cm  11.5 cm
    #   vec_gap         2.9     7.4     11.4     12.0
    #
    # and the SIGN is worth having: 154 of the 202 windows have the LiDAR
    # claiming MORE than the camera (max +11.5 cm) and 48 have it claiming
    # less (max -8.5 cm). Both directions are alarmed on, because a pose that
    # freezes is as wrong as one that runs away.
    #
    # 0.25 m is set from the DERIVATION and checked against that table:
    #
    #   pose lag residual   the lead cancels the constant part; what is left
    #                       is a change in speed times the lead error. Worst
    #                       case 2 x V_MAX = 0.62 m/s against a lead error of
    #                       0.17 s (the lag has measured 126 to 330 ms across
    #                       drives, CLAUDE.md 20.11)                 10.5 cm
    #   LiDAR jitter floor  5 pairs x 3.7 mm, one sided                1.9 cm
    #   camera noise        5 pairs x 8 mm, worst case coherent        4.0 cm
    #   uncalibrated mount  measured: the honest tail correlates with
    #                       window rotation at +0.71 and reaches       12.0 cm
    #   ------------------------------------------------------------------
    #   and 0.25 m is above the largest of those with room, and 2.2x the
    #   largest honest window this drive produced.
    #
    # A ROTATION-DEPENDENT ALLOWANCE WAS TRIED AND REJECTED ON MEASUREMENT.
    # Since the tail correlates with rotation, a `base + slope x degrees`
    # envelope should buy sensitivity when driving straight. Fitted to cover
    # all 202 windows it comes out at 12.0 cm + 0.000 cm/deg for `path_gap`
    # and 10.0 cm + 0.040 cm/deg for `vec_gap`: worth about 1 cm at a typical
    # 30 deg window and nothing at all on the channel that matters, because
    # the largest `path_gap` in the whole session (11.5 cm) is in the LOWEST
    # rotation bin. Two thresholds and a fitted slope for 1 cm is not a trade
    # worth taking.
    path_gap_m: float = 0.25
    vec_gap_m: float = 0.25

    # -- the stationary channel -------------------------------------------
    #
    # A SPEED, NOT A DISTANCE. Pairs are 0.7 s apart nominally and longer when
    # the camera cadence stutters, so a fixed per-pair distance means a
    # different speed in every window: a 2 cm per pair gate measured 12.5 cm
    # of honest LiDAR path inside windows it had called still, because 2 cm
    # over 0.7 s is 2.9 cm/s and that is real driving.
    #
    # 2 cm/s is 6.5% of V_MAX. Measured on the honest session's genuinely
    # parked pairs the camera reads 0.36 mm/s (p50) and 0.85 mm/s (p90), so
    # this is more than twenty times the camera's own floor and it is the
    # camera being asked to be SURE rather than merely quiet.
    cam_still_mps: float = 0.02

    # And what the LiDAR must claim, against a camera that says still, before
    # this becomes its own verdict. Measured over the 73 honest windows the
    # camera called still, the LiDAR's own rate reached 3.6 cm/s at most; this
    # is 2.8x that. For scale, in `logs/drive_v3_2026-09-03_21-24-55.jsonl`
    # the pose claimed 5.6 m/s and then 77 m/s with the encoders reading
    # 0.000, which is 56x and 770x this line.
    #
    # NOTE THIS IS NOT THE MORE SENSITIVE CHANNEL, it is the more CERTAIN one.
    # `path_gap_m` over a window trips at 6.3 cm/s of phantom motion, below
    # this 10 cm/s. What the stationary case buys is that it admits no benign
    # explanation - no lag, no acceleration, no calibration produces it - so
    # it earns a louder verdict and a stronger attribution, not an earlier one.
    stationary_lidar_mps: float = 0.10

    # -- persistence ------------------------------------------------------
    #
    # CLAUDE.md 15.8: the `diverged` latch fired on 82.7% of a drive because
    # it latched on a SINGLE sample, and the fix was to require consecutive
    # ones. Windows here SLIDE, so consecutive windows share pairs and "three
    # in a row" would mean almost nothing. Holding for a full window length
    # guarantees the first and last windows of the holding period share NO
    # pairs, which is what makes them two independent looks.
    #
    # The cost is the detection latency: about 2 x window_s, so 8 s. That is
    # the right budget for this job. driftwatch is not the emergency stop -
    # `SafetyLayer` already latches on a teleport within one sample - it is
    # the DIAGNOSIS, and it is the only thing that can see a drift too slow
    # for the safety layer to notice at all.
    hold_s: float = 4.0
    hold_still_s: float = 4.0

    # -- the clock --------------------------------------------------------
    #
    # THE POSE STREAM IS LATE AND THE RING IS READ FORWARD BY THAT MUCH.
    # Measured here by sweeping an offset against the camera's own motion over
    # the whole session and taking the interior minimum:
    #
    #   tau      -100 ms   0 ms   +80 ms  +160 ms  +240 ms  +300 ms
    #   rot gap    4.63    5.12    2.96     1.47     1.89     1.85   deg
    #   |path| p90 49.7    41.6    36.2     35.9     32.7     34.0   mm
    #
    # a clear interior minimum at +160 ms on the rotation channel, which is
    # NOT the edge of its own sweep (CLAUDE.md 20.4). It agrees with three
    # independent measurements of FAST-LIO's internal lag from earlier drive
    # logs: 126 ms (CLAUDE.md 23.4, six segments), 160 to 174 ms (22.9), and
    # 254 ms (21.3). The node's own `POSE_LEAD_S` is 0.24 for the same reason
    # and is applied to the pose the POLICY steers on; this is the same
    # quantity read off a different instrument.
    #
    # Getting it wrong costs sensitivity, not correctness: the residual is a
    # change in speed times the error, which is bounded, and the derivation
    # above already prices it into `path_gap_m`.
    pose_lead_s: float = 0.16

    # HOW BIG A HOLE IN THE POSE STREAM MAY BE INTERPOLATED ACROSS, and it is
    # deliberately NOT `camera_client.MAX_POSE_GAP_S` (0.060). That number is
    # right for COLOUR, where a wrongly placed sample is permanent because it
    # enters a running mean. Here the cost of interpolating across a longer
    # gap is the sagitta of the arc, about 2 mm at V_MAX and W_MAX, which is
    # under the 3.4 mm the pose itself jitters by. The cost of refusing is a
    # THIRD OF ALL PAIRS: measured on the 2026-09-05 pose stream, 8.3% of
    # intervals exceed 60 ms and both ends of a pair have to resolve.
    #
    # 0.25 s is above the 165 ms largest interval that stream contains. A
    # genuinely dead estimator leaves gaps far longer than this and is
    # correctly refused.
    #
    # WORTH KNOWING: the refused pairs were not a random third. Long pose gaps
    # happen when FAST-LIO is struggling, which is when the tank is turning
    # fast, which is the hard case - so the 60 ms gate was quietly measuring
    # an easier session than the one that was recorded, and the distribution
    # above widened when it was opened. That is the honest distribution.
    pose_max_gap_s: float = 0.25

    # How long a solved pair waits for its poses before being given up on.
    # The lead means the pose at `t + 0.16 s` does not exist when a frame
    # arrives about 60 ms after its shutter, so every pair waits. 1.5 s is
    # ten pose publishes at the measured 39 to 41 Hz (CLAUDE.md 23.4).
    pending_timeout_s: float = 1.5

    def replace(self, **kw: Any) -> "Thresholds":
        return _replace(self, **kw)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# What ships. Named so a drive log can record that it ran under the measured
# set rather than under something a flag changed (CLAUDE.md 17.3).
MEASURED = Thresholds()
