"""Grade phase 2's 200-iteration check from its own event file. Exit 0 = pass.

    python tools/mid360/grade_phase2_check.py <log_root of the check>

Phase 1's grader (C:/Megatron_mid360_runs/grade_gate3.py) required mean_level
never above 4, which is right for a run capped at 4 and wrong for this one:
phase 2 RESUMES the phase 1 model at --start_level 4 with --max_level 7, and
the whole point is that the curriculum puts environments into the movers
(levels 5-7). So the ceiling here is 7, and the curriculum must be seen to
move above 4. Everything else is the same bar (CLAUDE.md 13.8, 49).
"""
import glob
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import read_events                                     # noqa: E402

runs = sorted(glob.glob(os.path.join(sys.argv[1], "*")))
if not runs:
    sys.exit("STOP: no run folder, the check did not start")
d = read_events.load(runs[-1])
g = lambda t: d.get(t, {})                              # noqa: E731
P, A, O = g("Reward / progress"), g("Reward / arrival"), g("Reward / action_oob")
L, N, R = g("Curriculum / mean_level"), g("Policy/mean_noise_std"), g("Train/mean_reward")
if not (P and A and O and L and N):
    sys.exit("STOP: the event file is missing a tag this check reads")
last = max(L)
checks = {
    "progress positive on most iterations": sum(v > 0 for v in P.values()) >= 0.8 * len(P),
    "arrival paying on most iterations": sum(v > 0 for v in A.values()) >= 0.5 * len(A),
    "action_oob under 0.05": abs(O[last]) < 0.05,
    "the curriculum moved into the movers, mean_level above 4.2 at some point":
        max(L.values()) > 4.2,
    "mean_level never above the ceiling of 7": max(L.values()) <= 7 + 1e-6,
    "and it did not collapse below 3": L[last] >= 3.0,
    "noise at or above the 0.15 floor": N[last] >= 0.149,
    "no non-finite reward": all(math.isfinite(v) for v in list(P.values())
                                + list(A.values()) + list(R.values())),
}
for k, v in checks.items():
    print(("ok    " if v else "FAIL  ") + k)
print(f"arrival on {sum(v > 0 for v in A.values())} of {len(A)}, progress on "
      f"{sum(v > 0 for v in P.values())}, mean_level {L[last]:.2f} "
      f"(max {max(L.values()):.2f}), noise {N[last]:.3f}")
sys.exit(0 if all(checks.values()) else 1)
