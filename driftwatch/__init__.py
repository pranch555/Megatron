"""driftwatch - cross-check FAST-LIO's odometry against the D455.

WHY THIS EXISTS. FAST-LIO estimates motion from the LiDAR plus the IMU. When
the LiDAR constraint goes weak - a bare corridor, a fast pivot, a room that
looks the same from everywhere - the IMU integration takes over and the
estimate can run away without anything in the stack noticing. It has happened:
`logs/drive_v3_2026-09-03_21-24-55.jsonl` claims 1233 m of travel in 298 s
inside a room 7 m across, and HANDOFF_COLOUR.md section 2 records it as
"genuine drift and was never chased down".

THE METHOD IS THIS PROJECT'S OWN. CLAUDE.md 15.9: "two instruments measuring
different things do not disagree. Encoders measure the wheels; the pose
measures the chassis; the difference IS the skid." The D455 is bolted to the
same chassis and can estimate its own motion from RGB-D. Where the two
disagree, one of them is wrong, and that is information nothing else in the
stack produces.

WHAT THIS IS NOT. It does not say the LiDAR is wrong. Neither instrument is
ground truth and the honest output is "these two disagree by X, which is N
times the normal disagreement". `attribution()` says what evidence would
settle which one is at fault; the encoders are a third opinion and a
stationary tank is a strong control, because if the tank is not moving then
both must read zero.

    driftwatch.vo         one RGB-D pair -> relative camera motion
    driftwatch.detector   the windowed comparison and the verdict
    driftwatch.thresholds the measured constants, with their distributions
    driftwatch.replay     offline: run the whole thing over a recorded session

Live, this belongs on the CAMERA THREAD. CLAUDE.md 21.4 is the record of what
100 ms on the control thread costs: the planner ran there, blocked AUTO for
67% of every second, and the policy simply was not running. `camera_client`
already owns a daemon thread and already holds the pose ring, so the detector
adds nothing to the control thread at all. See `INTEGRATION.md` in this
directory for the exact call sites.
"""

from .thresholds import Thresholds, MEASURED
from .vo import VoResult, VisualOdometry
from .detector import DriftWatch, Verdict, Window

__all__ = ["Thresholds", "MEASURED", "VoResult", "VisualOdometry",
           "DriftWatch", "Verdict", "Window"]
