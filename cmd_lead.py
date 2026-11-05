"""cmd_lead.py - makes the chassis answer the policy sooner, by pushing harder while a command is changing.

WHY. Timed on one clock on 2026-11-04 (tools/mid360/delay_test.py, MID360_PLAN 8.13): after a wheel
command the motor shaft turns within about 35 ms, but the chassis reaches 63% of a pivot at 350-410 ms,
because the slack between motor and body has to be taken up first. A flat 1.6x command for the first 60 ms
brought that down to 235-245 ms with chassis overshoot still 1.03-1.08. So the slack is the delay, and
pushing harder takes it up sooner.

WHAT. The output is the command plus a gain times how far the command is ahead of its own recent past:

    out = cmd + gain * (cmd - lagged)        lagged follows cmd with TAU_S

A steady command gets exactly nothing, which is the property that matters: THE SPEED IT SETTLES AT IS
NEVER CHANGED. Slowing down uses a smaller gain, because going past zero means driving backwards.

THE SIZE OF THE PUSH. What moves the chassis early is extra command-time on a unit step, measured here at
the 50 Hz the node writes (tests/test_delay_test.py pins the peaks and stops). The kick that worked added
0.6 * 60 = +36 ms. The policy's command smoothing (S.CMD_EMA 0.8 at 50 Hz, a 90 ms filter) takes away 80:

    smoothing   gain up, down   extra command-time   peak         on a stop, how far past zero
    0.8         none                 -80 ms          1.00x        none       what the robot does today
    0.8         2.0, 1.0             +61 ms          1.35x        0.07x
    0.5         none                 -20 ms          1.00x        none       a 29 ms filter, lands inside one 80 ms decision
    0.5         1.2, 0.6             +65 ms          1.55x        0.22x      CHOSEN, what the robot runs

tools/mid360/delay_test.py measured all four on the real chassis, MID360_PLAN 8.14. The sim runs the same
filter (TankDynamics._lead), so a policy trained there needs this one on: `--no-cmd-lead` is for comparisons.

ONLY THE POLICY'S COMMAND GOES THROUGH THIS, and it sits after the safety layer, which it never overrides
(TankController._apply_lead). Hand driving and the scripted escape are not smoothed, so a key press would
hit it as a full step, 3x at gain 2.0, which was never measured. Saturation scales both wheels by one
factor, the rule cmd_to_wheels and the safety layer use, so a turn keeps its radius.
"""

from __future__ import annotations

import math

TAU_S = 0.06          # the 60 ms of the kick that was measured
GAIN_UP = 1.2         # chosen 2026-11-04 with S.CMD_EMA 0.5, the table's last row (MID360_PLAN 8.14)
GAIN_DOWN = 0.6       # about 0.22x past zero on a stop; the gyro showed no swing back
MAX_RADPS = 8.18      # the top of the linear region, CLAUDE.md 11.5


class CommandLead:
    """Two wheels, one filter each. Plain Python, no dependencies, called once per control step."""

    def __init__(self, gain_up: float = GAIN_UP, gain_down: float = GAIN_DOWN,
                 tau_s: float = TAU_S, max_radps: float = MAX_RADPS):
        self.gain_up, self.gain_down = float(gain_up), float(gain_down)
        self.tau_s, self.max_radps = float(tau_s), float(max_radps)
        self.lag_l = self.lag_r = 0.0

    def reset(self, wl: float = 0.0, wr: float = 0.0) -> None:
        """Forget the past, as if these speeds had been held for ever."""
        self.lag_l, self.lag_r = float(wl), float(wr)

    def _one(self, cmd: float, lag: float, dt: float):
        err = cmd - lag
        # Rising means moving further from stopped, in the direction of travel. A reversal starts by
        # slowing down, so the first part of it is correctly treated as a stop.
        rising = abs(cmd) > abs(lag) and cmd * lag >= 0.0
        out = cmd + (self.gain_up if rising else self.gain_down) * err
        return out, lag + err * (1.0 - math.exp(-max(dt, 0.0) / self.tau_s))

    def step(self, wl: float, wr: float, dt: float):
        """(wl, wr) in rad/s to (wl, wr) in rad/s. `dt` is the real time since the last call."""
        ol, self.lag_l = self._one(float(wl), self.lag_l, dt)
        or_, self.lag_r = self._one(float(wr), self.lag_r, dt)
        peak = max(abs(ol), abs(or_))
        if peak > self.max_radps:
            k = self.max_radps / peak
            ol, or_ = ol * k, or_ * k
        return ol, or_
