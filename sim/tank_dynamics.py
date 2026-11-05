"""Analytic tank body, batched in torch. Decision D1.

Replaces the PhysX articulation entirely. The sim advances the robot from
constants measured on the real machine rather than from a physics engine tuned
with guessed damping and effort limits.

    (v_cmd, w_cmd)                        the policy's output, after the EMA
        |
        |  exact differential-drive arithmetic, effective track width
        v
    target wheel speeds
        |
        |  saturation: scale BOTH wheels by one factor, never clip each
        |              independently, or the steering differential dies
        v
    the push while a command is changing (cmd_lead.CommandLead on the robot)
        |
        v
    quantise to int8 board units (~0.2 rad/s steps)
        |
        |  the dead zone: what a small count really delivers, pivot or straight
        |
        |  dead time, then asymmetric first-order lag, driving vs coasting
        v
    motor side, what the encoders read (obs 13/14)
        |
        |  track slack: this wheel travel never reaches the body on a reversal
        v
    actual wheel speeds
        |
        |  v = r x mean,   w = YAW_GAIN x difference   (R^2 = 0.99993)
        v
    body velocity  --->  exact arc integration  --->  pose

WHY THIS IS MORE FAITHFUL THAN PhysX HERE
-----------------------------------------
The three PhysX parameters the old sim needed (WHEEL_DAMPING,
WHEEL_EFFORT_LIMIT, SIM_DT/DECIMATION) were guesses that could never be checked
against the robot, because they describe an articulation rather than anything
measurable. The four constants this module needs were all measured directly.
Mass is not a parameter here: it is already baked into the time constants and
the yaw gain, which were measured on the loaded 2.8 kg robot.

All state is (num_envs,) float32 tensors. Nothing here allocates per step.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from . import tank_spec_sim as S


def _lerp_table(x: torch.Tensor,
                xs: Tuple[float, ...],
                ys: Tuple[float, ...]) -> torch.Tensor:
    """Piecewise-linear interpolation, flat outside the knots."""
    out = torch.full_like(x, ys[0])
    out = torch.where(x >= xs[-1], torch.full_like(x, ys[-1]), out)
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
        seg = y0 + t * (y1 - y0)
        out = torch.where((x >= x0) & (x < x1), seg, out)
    return out


class TankDynamics:
    """Batched analytic body. One instance owns all environments."""

    def __init__(self,
                 num_envs: int,
                 device: torch.device | str = "cpu",
                 dt: float = S.CONTROL_DT,
                 quantise: bool = True,
                 rise_tau_variable: bool = True):
        self.n = int(num_envs)
        self.device = torch.device(device)
        self.dt = float(dt)
        self.quantise = bool(quantise)
        self.rise_tau_variable = bool(rise_tau_variable)

        z = lambda: torch.zeros(self.n, dtype=torch.float32, device=self.device)

        # pose and body state
        self.x, self.y, self.yaw = z(), z(), z()
        self.v, self.w = z(), z()
        # actual wheel speeds, virtual rad/s
        self.wl, self.wr = z(), z()
        # the motor side, which is what an encoder reads, and where it sits inside the slack
        self.ml, self.mr = z(), z()
        self.enc_v, self.enc_w = z(), z()
        self.gap_l = torch.full((self.n,), float(S.TRACK_SLACK_RAD), device=self.device)
        self.gap_r = self.gap_l.clone()
        self.lead_l, self.lead_r = z(), z()
        # the EMA-filtered command, which is also observation state
        self.cmd_v, self.cmd_w = z(), z()

        # per-episode randomised parameters
        o = lambda val: torch.full((self.n,), float(val),
                                   dtype=torch.float32, device=self.device)
        self.track_width = o(S.TRACK_WIDTH_EFF_M)
        self.yaw_gain = o(S.YAW_GAIN)
        self.tau_scale = o(1.0)
        self.wheel_max = o(S.WHEEL_MAX_RADPS)
        # Mechanical pull as a yaw-rate bias per metre travelled. The old
        # wheel-speed bias was smaller than the int8 quantisation step, so it
        # rounded away to nothing or a full count - see tank_spec_sim.
        self.yaw_pull = z()              # rad of yaw per metre, + is leftward
        # Motor stiction: a small commanded wheel speed does not fully
        # execute. Measured, and previously not modelled at all - see
        # tank_spec_sim.STICTION_KNEE_RADPS for the table and why the two
        # parameters are randomised rather than pinned.
        self.dead_zone_scale = o(1.0)
        self._dz_x = tuple(c / S.COUNTS_PER_RADPS for c in S.DEAD_ZONE_COUNTS)
        self.slack = o(S.TRACK_SLACK_RAD)
        self._slack_enabled = True
        self._lead_enabled = True
        # Wheel dead time: the board and drivetrain answer a command late.
        # A ring of past wheel targets, read `dead_steps` back. See
        # tank_spec_sim.CMD_DEAD_STEPS_RANGE for the measurement.
        self.dead_steps = torch.full((self.n,), S.CMD_DEAD_STEPS_NOMINAL,
                                     dtype=torch.long, device=self.device)
        self._dead_l = torch.zeros((self.n, S.CMD_DEAD_DEPTH),
                                   dtype=torch.float32, device=self.device)
        self._dead_r = torch.zeros_like(self._dead_l)
        self._dead_head = 0
        self._dead_enabled = True

        self._rise_x = tuple(k[0] for k in S.RISE_TAU_KNOTS)
        self._rise_y = tuple(k[1] for k in S.RISE_TAU_KNOTS)

    # ---------------------------------------------------------------- reset

    def reset_idx(self, idx: torch.Tensor,
                  x: Optional[torch.Tensor] = None,
                  y: Optional[torch.Tensor] = None,
                  yaw: Optional[torch.Tensor] = None,
                  randomise: bool = True) -> None:
        """Reset the given environments. Zeroes motion, optionally re-rolls
        the randomised parameters."""
        if idx.numel() == 0:
            return
        for t in (self.v, self.w, self.wl, self.wr, self.cmd_v, self.cmd_w,
                  self.ml, self.mr, self.enc_v, self.enc_w, self.lead_l, self.lead_r):
            t[idx] = 0.0
        self._dead_l[idx] = 0.0
        self._dead_r[idx] = 0.0
        self.x[idx] = 0.0 if x is None else x
        self.y[idx] = 0.0 if y is None else y
        self.yaw[idx] = 0.0 if yaw is None else yaw
        if randomise:
            self.randomise_idx(idx)
        # Nothing says which way the slack lay when an episode starts, so it is drawn. A deterministic
        # reset closes it toward forward, so a test that drives forward starts engaged.
        if randomise:
            self.gap_l[idx] = torch.rand(idx.numel(), device=self.device) * self.slack[idx]
            self.gap_r[idx] = torch.rand(idx.numel(), device=self.device) * self.slack[idx]
        else:
            self.gap_l[idx] = self.slack[idx]
            self.gap_r[idx] = self.slack[idx]

    def randomise_idx(self, idx: torch.Tensor) -> None:
        """Roll the domain randomisation for these environments."""
        k = idx.numel()
        if k == 0:
            return

        def u(lo, hi):
            return torch.rand(k, device=self.device) * (hi - lo) + lo

        self.track_width[idx] = S.TRACK_WIDTH_EFF_M * u(*S.RAND_TRACK_WIDTH)
        self.yaw_gain[idx] = S.YAW_GAIN * u(*S.RAND_YAW_GAIN)
        self.tau_scale[idx] = u(*S.RAND_TAU_SCALE)
        self.wheel_max[idx] = S.WHEEL_MAX_RADPS * u(*S.RAND_BATTERY)
        self.yaw_pull[idx] = u(*S.RAND_YAW_PULL)
        self.dead_zone_scale[idx] = u(*S.RAND_DEAD_ZONE_SCALE)
        if self._slack_enabled:
            self.slack[idx] = S.TRACK_SLACK_RAD * u(*S.RAND_TRACK_SLACK)
        if self._dead_enabled:
            lo, hi = S.CMD_DEAD_STEPS_RANGE
            self.dead_steps[idx] = torch.randint(lo, hi + 1, (k,),
                                                 device=self.device)

    def set_nominal(self) -> None:
        """Pin every randomised parameter to its measured value. Used by the
        tests and by deterministic evaluation."""
        self.track_width[:] = S.TRACK_WIDTH_EFF_M
        self.yaw_gain[:] = S.YAW_GAIN
        self.tau_scale[:] = 1.0
        self.wheel_max[:] = S.WHEEL_MAX_RADPS
        self.yaw_pull[:] = 0.0
        self.dead_zone_scale[:] = 1.0
        self.slack[:] = S.TRACK_SLACK_RAD if self._slack_enabled else 0.0
        self.dead_steps[:] = (S.CMD_DEAD_STEPS_NOMINAL
                              if self._dead_enabled else 0)

    def set_dead_time(self, enabled: bool) -> None:
        """Turn the wheel dead time on or off. Off is for tests that measure a
        time constant on its own. Same shape as TankTask.set_pose_lag,
        including restoring the NOMINAL on re-enable."""
        self._dead_enabled = bool(enabled)
        self.dead_steps[:] = S.CMD_DEAD_STEPS_NOMINAL if enabled else 0

    def set_slack(self, enabled: bool) -> None:
        """Turn the track slack on or off, for tests that measure something else. Same shape as
        set_dead_time."""
        self._slack_enabled = bool(enabled)
        self.slack[:] = S.TRACK_SLACK_RAD if enabled else 0.0

    def set_lead(self, enabled: bool) -> None:
        """Turn the push off, for tests of a plain step."""
        self._lead_enabled = bool(enabled)
        self.lead_l[:] = 0.0
        self.lead_r[:] = 0.0

    # ------------------------------------------------------------ conversion

    def cmd_to_wheels(self, v: torch.Tensor, w: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(v, w) -> target wheel speeds, saturation included.

        The saturation scales both wheels by a single factor. Clipping each
        wheel independently silently straightens out turns exactly when the
        robot is moving fastest, which is what killed steering on hardware.
        """
        half = 0.5 * self.track_width
        wl = (v - w * half) / S.WHEEL_RADIUS_M
        wr = (v + w * half) / S.WHEEL_RADIUS_M
        peak = torch.maximum(wl.abs(), wr.abs())
        scale = torch.where(peak > self.wheel_max,
                            self.wheel_max / peak.clamp(min=1e-9),
                            torch.ones_like(peak))
        return wl * scale, wr * scale

    def _quantise(self, omega: torch.Tensor) -> torch.Tensor:
        """The board takes an int8 speed. With counts_per_radps near 4.9 the
        smallest increment is about 0.2 rad/s; the sim has infinite
        resolution and must not."""
        if not self.quantise:
            return omega
        counts = torch.round(omega * S.COUNTS_PER_RADPS)
        counts = counts.clamp(-S.MAX_SPEED_COUNTS, S.MAX_SPEED_COUNTS)
        return counts / S.COUNTS_PER_RADPS

    def _lead(self, tl: torch.Tensor, tr: torch.Tensor,
              off: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The push while a command is changing, cmd_lead.CommandLead batched. `off` is where the
        safety layer has acted: as on the robot it writes exactly that, and the filter forgets."""
        if not self._lead_enabled:
            return tl, tr
        keep = 1.0 - torch.exp(torch.as_tensor(-self.dt / S.CMD_LEAD_TAU_S, device=self.device))

        def one(cmd, lag):
            err = cmd - lag
            rising = (cmd.abs() > lag.abs()) & (cmd * lag >= 0.0)
            gain = torch.where(rising, torch.full_like(cmd, S.CMD_LEAD_GAIN_UP),
                               torch.full_like(cmd, S.CMD_LEAD_GAIN_DOWN))
            return cmd + gain * err, lag + err * keep

        ol, self.lead_l = one(tl, self.lead_l)
        or_, self.lead_r = one(tr, self.lead_r)
        peak = torch.maximum(ol.abs(), or_.abs())
        scale = torch.where(peak > self.wheel_max,
                            self.wheel_max / peak.clamp(min=1e-9),
                            torch.ones_like(peak))
        ol, or_ = ol * scale, or_ * scale
        if off is not None:
            ol = torch.where(off, tl, ol)
            or_ = torch.where(off, tr, or_)
            self.lead_l = torch.where(off, tl, self.lead_l)
            self.lead_r = torch.where(off, tr, self.lead_r)
        return ol, or_

    def _dead_zone(self, tl: torch.Tensor, tr: torch.Tensor
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        """What a small count really delivers. Measured; see tank_spec_sim.DEAD_ZONE_COUNTS.

        A pivot drags both tracks sideways and a straight line does not, so the two tables are blended
        by how much the tracks oppose: 1 when they turn the same way, 0 on a pure pivot. The blend between
        those two is a choice and not a measurement. Above the top count nothing is lost, which is what
        rolling with a differential on top measured.
        """
        same = ((tl + tr).abs() / (tl.abs() + tr.abs()).clamp(min=1e-9)).clamp(0.0, 1.0)

        def gain(t):
            x = t.abs() / self.dead_zone_scale
            return (same * _lerp_table(x, self._dz_x, S.DEAD_ZONE_STRAIGHT)
                    + (1.0 - same) * _lerp_table(x, self._dz_x, S.DEAD_ZONE_PIVOT))

        return tl * gain(tl), tr * gain(tr)

    def _through_slack(self, gap: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The command the body gets: all of it once the slack has closed on the side being driven,
        and nothing before that, so the body coasts while the motor runs free."""
        closed = ((target > 0.0) & (gap >= self.slack - 1e-6)) | ((target < 0.0) & (gap <= 1e-6))
        return torch.where(closed, target, torch.zeros_like(target))

    def _lag(self, current: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Asymmetric first-order lag.

        The motor DRIVES when it has to increase wheel speed or reverse it,
        and COASTS when it has to slow down, because the board sets PWM to
        zero rather than braking. Coasting is 4x to 7x slower, and a
        differential drive turns by slowing one track, so this asymmetry is
        what shapes the steering response.
        """
        err = target - current
        driving = (target.abs() > current.abs()) | \
                  (torch.sign(target) * torch.sign(current) < 0)

        # The rise tau is interpolated on the TARGET speed, not on the
        # instantaneous error. That matters: the bench measured the tau of a
        # complete step from zero to a commanded speed, so the tau must stay
        # fixed for the duration of that step to reproduce it. Keying on the
        # shrinking error would slow the tail of every ramp and no measured
        # step response would come out right.
        if self.rise_tau_variable:
            tau_rise = _lerp_table(target.abs(), self._rise_x, self._rise_y)
        else:
            tau_rise = torch.full_like(current, self._rise_y[-1])
        tau = torch.where(driving, tau_rise,
                          torch.full_like(current, S.FALL_TAU_S))
        tau = (tau * self.tau_scale).clamp(min=1e-4)

        alpha = 1.0 - torch.exp(-self.dt / tau)
        return current + alpha * err

    # ----------------------------------------------------------------- step

    def step(self, action_v: torch.Tensor, action_w: torch.Tensor,
             lead_off: Optional[torch.Tensor] = None
             ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one control step.

        `action_v` and `action_w` are the RAW targets in m/s and rad/s. The
        EMA is applied here, so `cmd_v` / `cmd_w` remain the filtered state
        the observation carries.

        Returns the new (v, w).
        """
        self.cmd_v = S.CMD_EMA * self.cmd_v + (1.0 - S.CMD_EMA) * action_v
        self.cmd_w = S.CMD_EMA * self.cmd_w + (1.0 - S.CMD_EMA) * action_w

        tl, tr = self.cmd_to_wheels(self.cmd_v, self.cmd_w)
        tl, tr = self._lead(tl, tr, lead_off)
        # Order matters and is physical: the board receives an integer count
        # (quantise), and the MOTOR then falls short of small counts. Applying
        # the dead zone first would let a command the board cannot even express
        # be rescued by rounding.
        tl, tr = self._dead_zone(self._quantise(tl), self._quantise(tr))

        # The command reaches the wheels late, and the lag below starts from
        # there, so the measured dead time and tau stay separate numbers.
        self._dead_head = (self._dead_head + 1) % S.CMD_DEAD_DEPTH
        self._dead_l[:, self._dead_head] = tl
        self._dead_r[:, self._dead_head] = tr
        b = torch.arange(self.n, device=self.device)
        i = (self._dead_head - self.dead_steps) % S.CMD_DEAD_DEPTH
        tl = self._dead_l[b, i]
        tr = self._dead_r[b, i]
        i_m = (self._dead_head - (self.dead_steps - S.MOTOR_EARLY_STEPS).clamp(min=0)) % S.CMD_DEAD_DEPTH

        self.ml = self._lag(self.ml, self._dead_l[b, i_m])
        self.mr = self._lag(self.mr, self._dead_r[b, i_m])
        self.enc_v = S.WHEEL_RADIUS_M * 0.5 * (self.ml + self.mr)
        self.enc_w = self.yaw_gain * (self.mr - self.ml)
        self.gap_l = torch.minimum((self.gap_l + self.ml * self.dt).clamp(min=0.0), self.slack)
        self.gap_r = torch.minimum((self.gap_r + self.mr * self.dt).clamp(min=0.0), self.slack)

        self.wl = self._lag(self.wl, self._through_slack(self.gap_l, tl))
        self.wr = self._lag(self.wr, self._through_slack(self.gap_r, tr))

        self.v = S.WHEEL_RADIUS_M * 0.5 * (self.wl + self.wr)
        # The pull enters AFTER the wheels: it is track slip the board's own
        # speed loop cannot see, so it survives quantisation, exactly as the
        # measured +1.9 deg/m survives the board tracking both wheels to 1%.
        self.w = self.yaw_gain * (self.wr - self.wl) + self.yaw_pull * self.v

        self._integrate()
        return self.v, self.w

    def _integrate(self) -> None:
        """Exact constant-velocity arc over dt, not an Euler step.

        For a differential drive holding (v, w) constant the path is a
        circular arc, and integrating it exactly removes a per-step error
        that would otherwise accumulate over a 30 second episode.
        """
        dt = self.dt
        yaw0 = self.yaw
        dyaw = self.w * dt
        yaw1 = yaw0 + dyaw

        straight = self.w.abs() < 1e-6
        # arc form: R = v / w
        r = self.v / torch.where(straight, torch.ones_like(self.w), self.w)
        dx_arc = r * (torch.sin(yaw1) - torch.sin(yaw0))
        dy_arc = -r * (torch.cos(yaw1) - torch.cos(yaw0))
        dx_str = self.v * torch.cos(yaw0) * dt
        dy_str = self.v * torch.sin(yaw0) * dt

        self.x = self.x + torch.where(straight, dx_str, dx_arc)
        self.y = self.y + torch.where(straight, dy_str, dy_arc)
        self.yaw = torch.atan2(torch.sin(yaw1), torch.cos(yaw1))

    # ------------------------------------------------------------- helpers

    def wheel_speeds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.wl, self.wr

    def pose(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x, self.y, self.yaw


__all__ = ["TankDynamics"]
