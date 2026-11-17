#!/usr/bin/env python3
"""Three motor gaps the simulator still GUESSES, measured on the bench (MID360_PLAN 8.15, "Still assumed").

Each test moves the AMR for under about 30 s, prints a plain table, saves its raw samples (.npz) and its
results (.json), prints the sim's current value beside the measurement, and names the constant in
sim/tank_spec_sim.py the number goes into. When the data is too thin to say anything it says so and gives
no verdict.

    reversal-straight   Is the track slack on a STRAIGHT reversal the same as on a turn?
    long-hold           Does a 1, 2 or 3 count turn on the spot break free if it is held for 14 s?
    first-move          Is the first move after sitting still slower, and does that depend on how long it sat?

Run on the Jetson with the LiDAR POWERED and its Ethernet in, and with the Livox driver and the motor server
OFF: this reads the IMU off the wire itself and writes the motor board itself, as delay_test.py does.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py --check
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py reversal-straight
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py long-hold --counts 1
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py long-hold --counts 2
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py long-hold --counts 3
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py first-move
    /mnt/ssd/tank_venv/bin/python tools/mid360/motor_gaps.py --report-all

`--fake` adds a pretend AMR with KNOWN gaps (no hardware, real time); `--fake --fast` runs it on a simulated
clock, seconds instead of minutes. The default fake has 0.56 real rad of slack a track, a 1 count turn that breaks
free after 8 s, 2 and 3 counts that never do (0.145 and 0.20 delivered), and a start that waits an extra
0.18 s x (1 - exp(-rest / 5 s)), so its reports show what a right answer looks like. Every run saves to
/mnt/ssd/mid360_captures/gaps_<test>_<time>.npz (raw) and .json (results). Runs of the same test combine in
--report-all, so repeat any of them for a bigger sample.

THE STOPS. The board holds its last speed with no timeout (CLAUDE.md 16.12), so every way this can end stops
the motors: finishing, Ctrl-C, SIGTERM, a dropped ssh connection (SIGHUP), a bus error, and any other error.
Once stopping has begun, a second Ctrl-C cannot interrupt the stop. It refuses to run beside the motor server
(:8080) or the Livox driver (it holds the IMU port), and on a battery under 11.5 V. The openers, the signal
handler and the command chain are delay_test.py's, imported, not copied.

WHAT EACH TEST DOES, AND WHAT IT FEEDS
---------------------------------------
reversal-straight, about 32 s of which about 15 s moving, needs about 0.5 m clear ahead and 0.3 m behind
(it ends one move, about 15 cm, ahead of where it started).
    13 straight moves at 3.82 rad/s a wheel (0.168 m/s), 0.8 s each, 1.2 s apart, in the pattern
    F F R R F F R R ..., so half the starts go the same way as the move before (the slack is already closed)
    and half reverse (forward to reverse 3 times, reverse to forward 3 times). 3.82 rad/s is the wheel speed of
    every pivot in MID360_PLAN 8.13 and 8.14, so the slack is taken up at the same speed as the turn reversals
    it is compared with. Through `light_lead`, the chain the robot runs, unless --variant says otherwise.
    It reports the wheel travel, real radians, from the command until the chassis first moves, and the times.
    The slack is reversal travel minus same-way travel, against 0.561 - 0.042 = 0.519 real rad on turns
    (MID360_PLAN 8.14). Feeds TRACK_SLACK_RAD (0.55 virtual rad). The sim uses that ONE slack for every track
    whether straight or turning (tank_dynamics._through_slack), so if straights differ by more than the
    randomisation RAND_TRACK_SLACK covers (0.75-1.25x) the report gives the straight value and says a second
    constant would be needed.

long-hold, about 42 s per count of which about 29 s moving (one count per run, three runs), on the spot, needs a
clear circle about 0.5 m across. At most 85 deg a count per direction at full delivery, back the other way after.
    Holds exactly N board counts per wheel (a raw command, as measure_steering_response.py phase a did, NOT
    through the smoothing or the push: the push would kick a small step past the dead zone and hide it), left
    for 14 s, then right for 14 s, writing it every 20 ms as the node does. Each hold starts with a short
    0.35 s turn the same way at 3.82 rad/s and 1.5 s of rest, so the slack is already closed and a stuck chassis
    is the dead zone, not the slack (at 1 count the 0.56 rad of slack alone takes 1.7 s to cross). The gyro says
    whether and when the chassis turns, the encoders what the wheels deliver. Feeds DEAD_ZONE_PIVOT (wheel
    delivery from the encoders over 1-2 s, the window phase a measured). The sim has NO hold-time term, so a
    breakaway after T s is reported as T and as the hold value, and the report says no constant carries it.

first-move, about 2.3 minutes with the default rests, of which about 15 s moving; the AMR sits still on purpose
for the rest, so do not walk up to it. On the spot, 0.5 m circle.
    The first move of the run comes right after the board is configured and a 3 s park with nothing written,
    which is how delay_test.py's 534-540 ms first moves were taken. Then for each rest time (0.5, 2, 5, 15, 30 s,
    in a mixed order so rest time is not time-in-run), twice, once each way: a 0.35 s turn to close the slack,
    the rest (zeros written every 20 ms as the node does; --quiet-rest writes nothing), then a 1.0 s turn timed
    on the gyro. Feeds the dead time, CMD_DEAD_STEPS_NOMINAL and CMD_DEAD_STEPS_RANGE (60-140 ms). The sim has
    no rest term, so a rest-dependent delay is reported as an extra dead time in 20 ms body steps, taken from
    the shift in chassis FIRST motion (a dead time moves first motion one for one; the 63% also loses the push
    when a start is held back, so it moves further). The 63% is printed beside it, as that is the 534 vs 358 ms
    figure. The shift in the motor shaft's first count says where the delay sits: a late shaft means the board or
    the motor, a shaft on time with a late chassis means the drivetrain after it. Starts where the chassis was
    still turning (over 3 pct of its speed) at the command are left out: after 0.5 s the AMR is usually still
    coasting from the closing move, so the shortest rest may contribute nothing.

HOW CHASSIS MOTION IS DETECTED
------------------------------
A turn: the gyro about gravity's up, as delay_test.py does (the IMU's own clock is not used; every sample is
stamped on arrival with time.monotonic, the same clock as the encoders and the commands).

A STRAIGHT: the accelerometer, integrated to a speed along the line of travel. The gyro cannot see a straight
and nothing else in this process can: FAST-LIO is not running (the Livox driver would hold the IMU port) and
the encoders sit on the motor side of the slack, which is the very thing being measured. The accelerometer is
on the chassis and on the same clock. How:
  - up is gravity, averaged over the 3 s park.
  - the line of travel is found FROM THE DATA: the speed change over each move, flattened onto the floor plane,
    signed by which way that move was commanded, summed. So it needs no mount calibration, and the report gives
    its angle to the sensor's own +x (the nose is sensor +x within 2 deg, MID360_PLAN 6) as a check.
  - each move's bias is the mean over the 0.4 s before its command, when the AMR is still. That removes gravity
    and any floor slope.
  - a body that pitches tilts gravity into the forward axis: g x 1 deg is 0.17 m/s^2, against about 0.6 m/s^2
    of real acceleration. The gyro's pitch rate, integrated, gives that tilt and it is added back
    (forward reading = a - g sin(pitch), so a = reading + g pitch, pitch nose-down positive about up x forward).
  - the speed is the running sum of what is left, smoothed over 45 ms centred. First motion is the first time it
    passes 6% of the settled speed (delay_test.py's 0.12 rad/s on a 1.97 rad/s pivot is 6.1%) and STAYS above for
    60 ms. The drives measured accelerometer peaks of 2.64-2.84 g (MID360_PLAN 8.7), which is vibration: the
    smoothing takes out its fast part and the 60 ms rule throws away any crossing it causes (on the fake, 0.8 g
    of vibration still gives the slack to 0.01 rad; without the rule it refuses). Vibration that switches on at
    once, rather than growing with the motor, leaves its integral with an offset no smoothing removes; then the
    moves disagree and it REFUSES, and the wheel-dip column below is the number to read.
  - the slack is a DIFFERENCE of two travels found the same way (reversal minus same-way), so what the threshold
    and the smoothing add cancels, as it does for the turn figure it is compared with.
  - it refuses when the moves do not agree on the line of travel, or when the accelerometer's settled speed
    and the encoders' (wheel speed x 0.02743 m) differ by more than 0.6-1.5x: then the accelerometer is not
    measuring the chassis, and no slack figure from it means anything.
A second, independent sign is printed beside it: the wheel DIP. On a reversal the motor spins free through the
slack and then dips when the load lands (MID360_PLAN 8.14: 4.05-4.68 rad/s, then 2.54). The wheel travel at
the top of that dip is another estimate of the slack, from the encoders alone. Same-way starts show no dip.

THE UNITS. Wheel travel is in REAL radians, 1980 counts a real turn (11 PPR x 4 x 45:1, CLAUDE.md 11.2), the unit
of MID360_PLAN 8.14's 0.561. The sim and the motor bridge use VIRTUAL radians, 3177 counts a turn of the virtual
0.044 m wheel (tank_hw_config.json). Same metres per count: 0.02743 m x 2 pi / 1980 = 0.044 m x 2 pi / 3177. So
1 virtual rad = 3177 / 1980 = 1.6045 real rad, and TRACK_SLACK_RAD 0.55 virtual is 0.88 real.

The sim's own numbers (its chassis timing through the same chain, nominal parameters) need torch, which the
Jetson's tank_venv has. Without it the constants are printed alone and the report says the sim was not run.
"""
import argparse
import glob
import json
import math
import os
import random
import signal
import sys
import threading
import time
import traceback
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import delay_test as DT                     # noqa: E402  the openers, the signal handler, the command chain
sys.path.insert(0, ROOT)
from sim import tank_spec_sim as S         # noqa: E402  plain Python, needs no torch

MODES = ("reversal-straight", "long-hold", "first-move")
SAVE_DIR = DT.SAVE_DIR
G = 9.81
REAL_COUNTS = 1980                  # encoder counts a REAL wheel turn: 11 PPR x 4 x 45:1, CLAUDE.md 11.2
VIRT_COUNTS = 3177                  # tank_hw_config.json counts_per_rev, the virtual 0.044 m wheel
REAL_PER_VIRT = VIRT_COUNTS / REAL_COUNTS     # 1.6045: one virtual radian is this many real ones
REAL_RADIUS_M = 0.02743             # 2.0 in sprocket + a 4 mm belt, CLAUDE.md 11.1
PIVOT_RADPS = 3.82                  # virtual rad/s a wheel, every pivot in MID360_PLAN 8.13-8.14 (delay_test MOVES)
FIRST_FRAC = 0.06                   # first motion: delay_test's 0.12 rad/s on a 1.97 rad/s pivot is 6.1%
LAST_S = 0.06                       # a straight's first motion has to last this long, so vibration cannot trigger it
TURN_REV_TRAVEL = 0.561             # real rad before the body turns on a turn REVERSAL, n 8 (MID360_PLAN 8.14)
TURN_SAME_TRAVEL = 0.042            # the same going the same way, n 14 (MID360_PLAN 8.14)
TURN_SLACK = TURN_REV_TRAVEL - TURN_SAME_TRAVEL      # 0.519 real rad
STRAIGHT_HOLD_S, STRAIGHT_REST_S = 0.8, 1.2          # 0.168 m/s x 0.8 s is about 13 cm a move
SET_S = 0.35                        # the short move that closes the slack before a timed one
HOLD_S = 14.0                       # long-hold, per direction
DZ_TOL = 0.02                       # long-hold: a delivery this close to the sim's range counts as inside it. At 1 count a
                                    # wheel makes about 104 counts a second (0.2046 x 3177 / 2 pi), so a 1 s window
                                    # resolves 1 pct; the rest is how much a stuck motor's delivery wanders
HOLD_REST_S = 1.5                   # still between the closing move and the hold: the gyro's quiet check
MOVE_S = 1.0                        # first-move: a timed turn, long enough to settle for its 63%
POLL_S = 0.005                      # encoder poll during long rests and holds: 9.6 ms registers, so nothing is lost
QUIET_AFTER_S = 0.4                 # --quiet-rest keeps writing this long, then one exact zero, then nothing
SIGNALS = tuple(getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n))


# ---------------------------------------------------------------------------------------------- the fake

class GapFake:
    """A pretend AMR with KNOWN gaps, so the sums can be checked against the truth.

    Per track: the board's int8 count, a 35 ms dead time, an extra start delay that grows with how long the
    track sat at zero (rest_extra x (1 - exp(-rest / rest_tau))), the pivot dead zone (`stuck`, delivered
    fraction by count) with a breakaway after a hold (`breakaway`, seconds by count; absent means never), a
    first-order motor, the track slack (`slack_real`, real radians) with the load landing as a dip when it
    closes (the motor drops to 0.6 of its speed), encoders that latch every 9.6 ms as the real board's do. The
    body follows the engaged tracks and pitches nose-up when it accelerates. An IMU mounted upside down with its
    +x 14.42 deg below the horizon and 2.1 deg off the nose (MID360_PLAN's mount table and section 6) reports it
    at 200 Hz with bias, noise, and 37 and 17 Hz vibration that grows with motor speed (`vibration_g` at full;
    `abrupt_vibration` switches it fully on as soon as a motor turns, the case the accelerometer cannot handle).
    `pitch_gain` is how far the body pitches nose-up, rad per m/s^2 of acceleration.
    `fast` puts it on a simulated clock. `fail` = (what, at) injects a fault at a time on its clock: SIGINT,
    SIGTERM, SIGHUP, oserror or runtime. `stop_ok` is what its stop reports; `signal_in_stop` raises a signal
    from inside the stop, a second Ctrl-C."""
    CPRS = S.COUNTS_PER_RADPS
    DEAD, TAU_M, TAU_B, DIP, REG_S = 0.035, 0.12, 0.06, 0.6, 0.0096

    def __init__(self, fast=True, slack_real=0.56, rest_extra=0.18, rest_tau=5.0, stuck=None, breakaway=None,
                 pitch_gain=0.004, vibration_g=0.25, accel_gain=1.0, seed=7, fail=None, stop_ok=True,
                 signal_in_stop=None, abrupt_vibration=False):
        self.abrupt = abrupt_vibration
        self.fast = fast
        self.t = 1000.0 if fast else time.monotonic()
        self.last = self.t
        self.t_configured = self.t
        self.rest_extra, self.rest_tau = float(rest_extra), float(rest_tau)
        self.stuck = {1: .03, 2: .145, 3: .20} if stuck is None else dict(stuck)
        self.breakaway = {1: 8.0} if breakaway is None else dict(breakaway)
        self.slack_v = float(slack_real) / REAL_PER_VIRT
        self.gap = [self.slack_v, self.slack_v]          # closed toward forward, as the sim's own reset
        self.m, self.count, self.reg = [0., 0.], [0., 0.], [0, 0]
        self.next_reg = self.t + .0031
        self.v = self.w = self.a = self.th = self.thdot = 0.
        self.cmds = deque([(self.t - 60., 0, 0)])
        self.cur = (0, 0)
        self.zero_since = [self.t - 60., self.t - 60.]   # it sat a long time before the run: the first move is slow
        self.blocked = [0., 0.]
        self.pivot_cmd, self.pivot_since = None, 0.
        self.pitch_gain, self.vib, self.accel_gain = pitch_gain, vibration_g, accel_gain
        self.rng = random.Random(seed)
        self.phase = self.rng.uniform(0, 2 * math.pi)
        self.gbias = (.002, -.001, .003)
        self.R = _mount_rows(14.42, -2.1)
        self.imu_samples, self.recording, self.next_imu = [], False, self.t
        self.writes = []
        self.fail, self.fired = fail, False
        self.stop_ok, self.signal_in_stop = stop_ok, signal_in_stop
        self.stopped = False

    def extra(self, rest):
        return self.rest_extra * (1 - math.exp(-max(rest, 0.) / self.rest_tau))

    # the rig's interface
    def now(self):
        return self.t if self.fast else time.monotonic()

    def sleep(self, dt):
        if self.fast:
            self._adv(self.t + dt)
        else:
            time.sleep(dt); self._adv(time.monotonic())
        self._fire()

    def read(self):
        if self.fast:
            self._adv(self.t + .0007)
        else:
            time.sleep(.0008); self._adv(time.monotonic())
        self._fire()
        return np.array(self.reg, dtype=np.int64)

    def write(self, wl, wr):
        if self.fast:
            self._adv(self.t + .0006)
        else:
            time.sleep(.0006); self._adv(time.monotonic())
        t = self.now()
        c = tuple(int(max(-40, min(40, round(x * self.CPRS)))) for x in (wl, wr))
        for i in (0, 1):
            if c[i] != 0 and self.cur[i] == 0:      # a start from zero: how long did this track sit?
                self.blocked[i] = t + self.DEAD + self.extra(t - self.zero_since[i])
            if c[i] == 0 and self.cur[i] != 0:
                self.zero_since[i] = t
        self.cur = c
        self.cmds.append((t, c[0], c[1]))
        self.writes.append((t, float(wl), float(wr)))

    def stop(self):
        self.fail = None
        if self.signal_in_stop is not None:       # a second Ctrl-C while stopping
            sig, self.signal_in_stop = self.signal_in_stop, None
            signal.raise_signal(sig)
        self.write(0., 0.)
        self.stopped = True
        return self.stop_ok

    # the physics
    def _fire(self):
        if not self.fail or self.fired or self.now() < self.fail[1]:
            return
        self.fired = True
        what = self.fail[0]
        if what.startswith("SIG"):
            signal.raise_signal(getattr(signal, what))
        elif what == "oserror":
            raise OSError(121, "Remote I/O error (injected)")
        else:
            raise RuntimeError("injected fault")

    def _drives(self, i, m, gap):
        if self.slack_v <= 0:
            return m != 0
        return (m > 0 and gap >= self.slack_v - 1e-9) or (m < 0 and gap <= 1e-9)

    def _adv(self, t_new):
        while self.last < t_new - 1e-12:
            h = min(.001, t_new - self.last)
            self._substep(self.last + h, h)
            self.last += h
        if self.fast:
            self.t = t_new

    def _substep(self, t, h):
        while len(self.cmds) > 1 and self.cmds[1][0] <= t - self.DEAD:
            self.cmds.popleft()
        c = self.cmds[0] if self.cmds[0][0] <= t - self.DEAD else (0, 0, 0)
        app = [c[1] if t >= self.blocked[0] else 0, c[2] if t >= self.blocked[1] else 0]
        frac = 1.
        if app[0] * app[1] < 0:                    # a pivot drags both tracks sideways
            key = (app[0], app[1])
            if key != self.pivot_cmd:
                self.pivot_cmd, self.pivot_since = key, t
            n = max(abs(app[0]), abs(app[1]))
            if n in self.stuck:
                bt = self.breakaway.get(n)
                frac = 1. if bt is not None and t - self.pivot_since >= bt else self.stuck[n]
        else:
            self.pivot_cmd = None
        km = 1 - math.exp(-h / self.TAU_M)
        b = [0., 0.]
        for i in (0, 1):
            self.m[i] += (app[i] / self.CPRS * frac - self.m[i]) * km
            was = self._drives(i, self.m[i], self.gap[i])
            self.gap[i] = min(max(self.gap[i] + self.m[i] * h, 0.), self.slack_v)
            now_ = self._drives(i, self.m[i], self.gap[i])
            if now_ and not was and abs(self.m[i]) >= .5:
                self.m[i] *= self.DIP                # the load lands
            b[i] = self.m[i] if now_ else 0.
            self.count[i] += self.m[i] * h * VIRT_COUNTS / (2 * math.pi)
        while self.next_reg <= t:                    # the board's registers update every 9.6 ms
            self.reg = [int(math.floor(x)) for x in self.count]
            self.next_reg += self.REG_S
        kb = 1 - math.exp(-h / self.TAU_B)
        dv = (S.WHEEL_RADIUS_M * .5 * (b[0] + b[1]) - self.v) * kb
        self.v += dv
        self.a = dv / h
        self.w += (S.YAW_GAIN * (b[1] - b[0]) - self.w) * kb
        dth = (-self.pitch_gain * self.a - self.th) * (1 - math.exp(-h / .04))
        self.th += dth
        self.thdot = dth / h
        level = min(1., .5 * (abs(self.m[0]) + abs(self.m[1])) / PIVOT_RADPS)    # vibration grows with the motors
        if self.abrupt:
            level = 1. if level > .05 else 0.        # or switches on at once: its integral then keeps an offset
        while self.next_imu <= t:
            if self.recording:
                self.imu_samples.append(self._imu(self.next_imu, level))
            self.next_imu += .005

    def _imu(self, ts, level):
        g = self.rng.gauss
        vib = self.vib * level * (math.sin(2 * math.pi * 37 * ts + self.phase) + .6 * math.sin(2 * math.pi * 17 * ts))
        gb = (g(0, .002), self.thdot + g(0, .002), self.w + g(0, .002))
        ab = (self.a * self.accel_gain / G - math.sin(self.th) + vib + g(0, .01), .5 * vib + g(0, .01),
              math.cos(self.th) + vib + g(0, .01))
        rot = lambda v: tuple(r[0] * v[0] + r[1] * v[1] + r[2] * v[2] for r in self.R)
        gs, as_ = rot(gb), rot(ab)
        return (ts, gs[0] + self.gbias[0], gs[1] + self.gbias[1], gs[2] + self.gbias[2], *as_)


def _mount_rows(nose_down_deg, yaw_deg):
    """Rows of the rotation from the body (forward, left, up) to the sensor: upside down, +x tilted down."""
    p, y = math.radians(nose_down_deg), math.radians(yaw_deg)
    xs = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    ref = np.array([0., 0., -1.])
    zs = ref - (ref @ xs) * xs
    zs /= np.linalg.norm(zs)
    return [tuple(xs), tuple(np.cross(zs, xs)), tuple(zs)]


# ---------------------------------------------------------------------------------------------- the rigs

class FakeRig:
    def __init__(self, fake):
        self.f = fake
        self.volts, self.cpr_v, self.cprs = float("nan"), float(VIRT_COUNTS), float(S.COUNTS_PER_RADPS)
        self.t_configured = fake.t_configured
        self.imu = fake.imu_samples
        self.now, self.sleep, self.read, self.write, self.stop = fake.now, fake.sleep, fake.read, fake.write, fake.stop

    def start_imu(self):
        self.f.recording = True

    def close(self):
        self.f.recording = False


class BoardRig:
    """The real motor board and the LiDAR's IMU, opened with delay_test.py's own openers and checks."""

    def __init__(self):
        if DT.port_busy(8080):
            sys.exit("STOP: the motor server is running on :8080. Stop it first: /mnt/ssd/tank_tmp/amr_stop.sh")
        from motor_bridge import MotorBridge
        board, cfg, self.volts = DT.open_board()
        self.u, self.M = DT.open_imu()
        self.bridge = MotorBridge(board, cfg)
        self.bridge.configure_board()                # sets the motor type and writes a stop
        self.t_configured = time.monotonic()
        keys = (self.bridge.left_keys[0], self.bridge.right_keys[0])
        self._ch = [self.bridge.channels[k] for k in keys]
        self._sg = np.array([self.bridge.enc_signs[k] for k in keys])
        self._board = board
        self.cpr_v, self.cprs = float(self.bridge.counts_per_rev), float(self.bridge.counts_per_radps)
        self.imu, self._done, self._th = [], threading.Event(), None
        self.now, self.sleep = time.monotonic, time.sleep

    def read(self):
        return np.array(self._board.read_encoders(), dtype=np.int64)[self._ch] * self._sg

    def write(self, wl, wr):
        self.bridge.set_wheel_speeds(wl, wr)

    def stop(self):
        return self.bridge.stop()

    def start_imu(self):
        import socket
        self.u.setblocking(False)                    # packets queued during the countdown would all be
        try:                                         # stamped NOW, bunched at the start of the park: drop them
            while True:
                self.u.recv(2048)
        except OSError:
            pass
        self.u.settimeout(2.0)

        def loop():
            while not self._done.is_set():
                try:
                    b = self.u.recv(2048)
                except socket.timeout:
                    continue
                except OSError:
                    return
                t = time.monotonic()
                r = np.frombuffer(b, self.M.IMU_REC, count=1, offset=self.M.HDR.itemsize)[0]
                self.imu.append((t, r["gx"], r["gy"], r["gz"], r["ax"], r["ay"], r["az"]))
        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def close(self):
        self._done.set()
        if self._th is not None and self._th.is_alive():
            self._th.join(1.0)
        self.u.close()


# ---------------------------------------------------------------------------------------------- the plans

def _chain(name):
    return next(v[1:] for v in DT.VARIANTS if v[0] == name)


def plan_straight(a, rig):
    n = a.moves or 13
    dirs = [1 if (i // 2) % 2 == 0 else -1 for i in range(n)]       # F F R R F F R R ...
    segs, meta = [], []
    for i, d in enumerate(dirs):
        kind = "warm" if i == 0 else ("same" if d == dirs[i - 1] else "reversal")
        way = "" if i == 0 else f"{'F' if dirs[i - 1] > 0 else 'R'}->{'F' if d > 0 else 'R'}"
        meta.append(dict(i=i, dir=d, kind=kind, way=way, pivot=False, hold=STRAIGHT_HOLD_S, speed=a.speed, chain=a.variant))
        segs.append(dict(kind="move", i=i, target=(a.speed * d, a.speed * d), dur=STRAIGHT_HOLD_S, chain=_chain(a.variant)))
        segs.append(dict(kind="rest", dur=STRAIGHT_REST_S))
    ahead = n // 2 * a.speed * S.WHEEL_RADIUS_M * STRAIGHT_HOLD_S
    covers = f"{n} straight moves at {a.speed:.2f} rad/s a wheel, F F R R ...; keep about {ahead + .3:.1f} m clear ahead, 0.3 m behind"
    return segs, meta, covers


def plan_hold(a, rig):
    n, w = a.counts, a.counts / rig.cprs
    segs, meta = [], []
    for d in (1, -1):                                              # left, then right
        i = len(meta)
        meta.append(dict(i=i, dir=d, kind="set", pivot=True, hold=SET_S, speed=PIVOT_RADPS, chain="light_lead"))
        segs.append(dict(kind="move", i=i, target=(-PIVOT_RADPS * d, PIVOT_RADPS * d), dur=SET_S, chain=_chain("light_lead")))
        segs.append(dict(kind="rest", dur=HOLD_REST_S))
        meta.append(dict(i=i + 1, dir=d, kind="hold", pivot=True, hold=a.hold, counts=n, speed=w, chain=None))
        segs.append(dict(kind="move", i=i + 1, target=(-w * d, w * d), dur=a.hold, chain=None, poll=POLL_S))
        segs.append(dict(kind="rest", dur=2.0))
    return segs, meta, f"{n} count(s) a wheel held {a.hold:.0f} s left, then right, on the spot; keep a 0.5 m circle clear"


def rest_order(rests):
    """Middle, shortest, longest, next shortest, next longest...: so rest time is not time in the run."""
    s = sorted(rests)
    out = [s[len(s) // 2]]
    rest = [x for k, x in enumerate(s) if k != len(s) // 2]
    lo, hi = 0, len(rest) - 1
    while lo <= hi:
        out.append(rest[lo]); lo += 1
        if lo <= hi:
            out.append(rest[hi]); hi -= 1
    return out


def plan_first(a, rig):
    rests = [float(x) for x in a.rest.split(",") if x.strip()]
    ch = _chain(a.variant)
    segs, meta = [], []

    def turn(kind, d, dur, rest=None):
        i = len(meta)
        meta.append(dict(i=i, dir=d, kind=kind, pivot=True, hold=dur, speed=PIVOT_RADPS, rest_s=rest, chain=a.variant))
        segs.append(dict(kind="move", i=i, target=(-PIVOT_RADPS * d, PIVOT_RADPS * d), dur=dur, chain=ch))

    turn("after_configure", 1, MOVE_S)           # right after configure and the 3 s park, as delay_test.py's first move
    segs.append(dict(kind="rest", dur=1.0))
    d = -1
    for r in rest_order(rests):
        for _ in (0, 1):                         # once each way
            turn("set", d, SET_S)
            segs.append(dict(kind="rest", dur=r, quiet=a.quiet_rest, say=f"resting {r:g} s, still on purpose"))
            turn("rested", d, MOVE_S, rest=r)
            segs.append(dict(kind="rest", dur=1.0))
            d = -d
    total = sum(s["dur"] for s in segs)
    return segs, meta, f"turns on the spot after rests of {', '.join(f'{r:g}' for r in rests)} s, each twice; about {total:.0f} s in all; keep a 0.5 m circle clear"


PLANS = {"reversal-straight": plan_straight, "long-hold": plan_hold, "first-move": plan_first}


# ---------------------------------------------------------------------------------------------- running

def spin(rig, until, target, cmd, enc, poll=0., head=0., tail=.6):
    """Write `target` through `cmd` every 20 ms as the node does (none if target is None), and poll the
    encoders as fast as the bus allows; every `poll` s instead between `head` s in and `tail` s from the end."""
    start = last = rig.now()
    while rig.now() < until:
        if target is not None:
            now = rig.now()
            rig.write(*(cmd.step(*target, now - last) if cmd else target))
            last = now
        nxt = min(rig.now() + .02, until)
        while rig.now() < nxt:
            enc.append((rig.now(), *rig.read()))
            if poll and rig.now() - start >= head and until - rig.now() > tail:
                rig.sleep(poll)


def execute(segs, meta, rig, enc, ev):
    cmd, moving = None, None
    for s in segs:
        if s["kind"] == "move":
            cmd = DT.Cmd(*s["chain"]) if s["chain"] else None
            tl, tr = s["target"]
            t0 = rig.now()
            rig.write(*(cmd.step(tl, tr, DT.EMA_DT) if cmd else (tl, tr)))
            ev.append((t0, rig.now(), 1, s["i"]))
            moving = s["i"]
            spin(rig, t0 + s["dur"], (tl, tr), cmd, enc, poll=s.get("poll", 0.), head=1.0, tail=.2)
            m = meta[s["i"]]
            print(f"  move {s['i'] + 1} of {len(meta)} done ({m['kind']}{' ' + m['way'] if m.get('way') else ''})")
        else:
            t0 = rig.now()
            rig.write(*(cmd.step(0., 0., DT.EMA_DT) if cmd else (0., 0.)))
            if moving is not None:
                ev.append((t0, rig.now(), 0, moving))
                moving = None
            if s.get("say"):
                print(f"  {s['say']}")
            until = t0 + s["dur"]
            poll = POLL_S if s["dur"] > 1.5 else 0.
            if s.get("quiet"):
                spin(rig, min(until, t0 + QUIET_AFTER_S), (0., 0.), cmd, enc)
                rig.write(0., 0.)              # exactly zero before going quiet: the board holds its last speed
                spin(rig, until, None, None, enc, poll=poll)
            else:
                spin(rig, until, (0., 0.), cmd, enc, poll=poll)


def _late_signal(signum, _frame):
    print(f"  ({signal.Signals(signum).name} while stopping: the stop carries on)")


def run(a, fake=None):
    """Move, stop on every way out, save, report. Returns dict(rc, result, base, stop_ok)."""
    if a.fake and fake is None:
        fake = GapFake(fast=a.fast)
    rig = FakeRig(fake) if fake is not None else BoardRig()
    segs, meta, covers = PLANS[a.mode](a, rig)
    enc, ev = [], []
    print(f"\n{a.mode.upper()}: {covers}" + (f", battery {rig.volts:.2f} V" if rig.volts == rig.volts else ""))
    print(f"THE AMR WILL MOVE. Ctrl-C stops it. Starting in {DT.COUNTDOWN_S} s, keep your hands off.")
    old = {s: signal.getsignal(s) for s in SIGNALS}
    ok, why = None, None
    try:
        for s in SIGNALS:
            signal.signal(s, DT._on_signal)
        try:
            for k in range(DT.COUNTDOWN_S, 0, -1):
                print(f"  {k}")
                rig.sleep(1.0)
            rig.start_imu()
            spin(rig, rig.now() + DT.PARK_S, None, None, enc)      # still and silent: the gyro and accelerometer baseline
            execute(segs, meta, rig, enc, ev)
        except DT.Stop as e:
            why = str(e)
        except OSError as e:
            why = f"a bus error: {e}"
        finally:
            for s in SIGNALS:                    # nothing may interrupt the stop
                signal.signal(s, _late_signal)
            try:
                ok = rig.stop()
            except Exception as e:               # noqa: BLE001  the stop must never be the thing that escapes
                ok = False
                print(f"the stop raised {e!r}")
            try:
                rig.close()
            except Exception:                    # noqa: BLE001
                pass
            if ok is False:
                print("\n*** THE STOP WAS NOT CONFIRMED. CUT THE MOTOR POWER NOW. ***")
            else:
                print("motors stopped and confirmed")
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    out = dict(rc=1, result=None, base=None, stop_ok=ok)
    if why:
        print(f"stopped early: {why}. Nothing saved from this run." if not ev else f"stopped early: {why}.")
    if not ev:
        return out
    base = a.out or os.path.join(SAVE_DIR if os.path.isdir(SAVE_DIR) else ".", f"gaps_{a.mode}_{time.strftime('%Y-%m-%d_%H-%M-%S')}")
    base = base[:-4] if base.endswith((".npz", ".json")) else base
    params = dict(mode=a.mode, variant=a.variant, speed=a.speed, counts=a.counts, hold=a.hold, rest=a.rest,
                  quiet_rest=bool(a.quiet_rest), cpr_v=rig.cpr_v, cprs=rig.cprs, t_configured=rig.t_configured,
                  fake=fake is not None)
    np.savez_compressed(base + ".npz", imu=np.array(rig.imu, dtype=np.float64).reshape(-1, 7),
                        enc=np.array(enc, dtype=np.float64).reshape(-1, 3), ev=np.array(ev, dtype=np.float64).reshape(-1, 4),
                        meta=json.dumps(meta), params=json.dumps(params), mode=a.mode, volts=rig.volts, complete=why is None)
    print(f"saved {base}.npz")
    out["base"] = base
    try:
        res = report([base + ".npz"]).get(a.mode)
    except Exception:                            # noqa: BLE001  the motors are stopped and the data saved by now
        traceback.print_exc()
        print(f"the analysis failed; the raw data is in {base}.npz")
        return out
    with open(base + ".json", "w") as f:
        json.dump(_clean(dict(params=params, volts=rig.volts, complete=why is None, when=time.strftime("%Y-%m-%d %H:%M:%S"),
                              stopped_early=why, result=res)), f, indent=1)
    print(f"saved {base}.json")
    out["result"] = res
    out["rc"] = 0 if why is None else 1
    return out


# ---------------------------------------------------------------------------------------------- analysis

def _cumint(t, y):
    """Running trapezoid sum along axis 0; works on numpy 1.21, which has no trapezoid helpers."""
    dt = np.diff(t)
    inc = .5 * (y[1:] + y[:-1]) * (dt[:, None] if y.ndim == 2 else dt)
    return np.concatenate([np.zeros((1,) + y.shape[1:]), np.cumsum(inc, axis=0)])


def _first_lasting(tg, x, level, last_s):
    k = tg >= 0
    t, above = tg[k], x[k] > level
    n = max(1, int(round(last_s / (tg[1] - tg[0]))))
    if len(above) < n:
        return float("nan")
    run = np.convolve(above.astype(float), np.ones(n), mode="valid") >= n - .5
    return float(t[np.argmax(run)]) * 1e3 if run.any() else float("nan")


def _command(chain, speed, tg):
    """What was written to a track, real rad/s, the commanded way: the step `speed` (virtual rad/s) through the
    same chain the run used, every 20 ms, replayed. Raw moves (no chain) are the step itself."""
    if not chain:
        return np.where(tg >= 0, speed * REAL_PER_VIRT, 0.)
    cmd, out = DT.Cmd(*chain), []
    for _ in range(int(tg[-1] / DT.EMA_DT) + 2):
        out.append(cmd.step(speed, speed, DT.EMA_DT)[0])
    k = np.clip((tg / DT.EMA_DT).astype(int), 0, len(out) - 1)
    return np.where(tg >= 0, np.array(out)[k] * REAL_PER_VIRT, 0.)


def _dip(tg, resid, settled, travel, hold):
    """The load landing, from the encoders alone: the wheel speed falls a fifth of its settled value BELOW what
    is being written, after it had caught up to within half of it. Against the command, not on its own, because
    the push's own overshoot also falls, and that is the command falling, not a load."""
    k = (tg >= .05) & (tg <= min(hold, .7))
    r, t, tr = resid[k], tg[k], travel[k]
    if settled <= 0 or not len(r):
        return float("nan"), float("nan")
    top = np.maximum.accumulate(r)
    hit = (top - r >= .2 * settled) & (top >= -.5 * settled)
    if not hit.any():
        return float("nan"), float("nan")
    h = int(np.argmax(hit))
    p = int(np.argmax(r[:h + 1]))                       # the top before the fall
    q = h + int(np.argmin(r[h:h + 21]))                 # the bottom, within 100 ms
    j = p + int(np.argmin(np.diff(r[p:q + 1]))) if q > p else p   # the steepest fall: a centred difference
    return float(t[j]) * 1e3, float(tr[j])              # puts the middle of a step at the step itself


REG_S = 0.0096                      # the board's encoder registers update every 9.6 ms (MID360_PLAN 8.13)


def _updates(te, y):
    """The wheel position at the board's register updates, to interpolate between. Polled raw it is a
    staircase that changes every 9.6 ms, so a 30-50 ms speed window catches 3, 4, 5 or 6 updates and reads up to
    a fifth high or low, and a position read off it lags by up to one update. A new value appears within one poll
    of its update, so each change is a point; after a still stretch the update before it held the old value."""
    ch = np.flatnonzero(np.diff(y) != 0) + 1
    if not len(ch):
        return te[[0, -1]], y[[0, -1]]
    tc = te[ch]
    still = np.diff(np.concatenate([[te[0]], tc])) > 2 * REG_S
    T = np.concatenate([[te[0]], tc, tc[still] - REG_S, [te[-1]]])
    Y = np.concatenate([[y[0]], y[ch], y[ch[still] - 1], [y[-1]]])
    o = np.argsort(T, kind="mergesort")
    return T[o], Y[o]


def load(path):
    d = np.load(path, allow_pickle=False)
    return dict(imu=d["imu"], enc=d["enc"], ev=d["ev"], meta=json.loads(str(d["meta"])),
                params=json.loads(str(d["params"])), mode=str(d["mode"]), path=path,
                complete=bool(d["complete"]), volts=float(d["volts"]))


def straight_axis(ti, acc, up, starts):
    """The line of travel, from the data: each move's speed change flattened onto the floor, signed by the
    command, summed. Returns (forward, info); forward is None with info['why'] when the moves disagree."""
    dvs = []
    for t0, d, hold in starts:
        pre = (ti >= t0 - .4) & (ti < t0 - .02)
        seg = (ti >= t0) & (ti <= t0 + hold)
        if pre.sum() < 10 or seg.sum() < 10:
            continue
        dv = _cumint(ti[seg], acc[seg] - acc[pre].mean(0))[-1] * G
        dvs.append(d * (dv - (dv @ up) * up))
    if len(dvs) < 2:
        return None, dict(why="fewer than 2 straight moves with IMU data around them")
    s = np.sum(dvs, axis=0)
    if np.linalg.norm(s) < 1e-6:
        return None, dict(why="the accelerometer shows no speed change along any line")
    fwd = s / np.linalg.norm(s)
    along = [float(v @ fwd) for v in dvs]
    side = [float(np.linalg.norm(v - (v @ fwd) * fwd)) for v in dvs]
    x = np.array([1., 0., 0.]) - up[0] * up
    ang = math.degrees(math.acos(float(np.clip(x @ fwd / max(np.linalg.norm(x), 1e-9), -1, 1))))
    info = dict(angle_to_sensor_x_deg=ang, along=along, side=side, why=None)
    if min(along) < .02:
        info["why"] = f"on {sum(a_ < .02 for a_ in along)} move(s) the accelerometer did not see a speed change the commanded way"
    elif max(sd / al for sd, al in zip(side, along)) > .5:
        info["why"] = "the moves do not agree on the line of travel (sideways change over half the forward change)"
    return (None if info["why"] else fwd), info


def analyse_run(r):
    """Per-start numbers for one saved run, in the same units for every test."""
    imu, enc, ev, meta, P = r["imu"], r["enc"], r["ev"], r["meta"], r["params"]
    info = dict(path=r["path"], why=None)
    if len(imu) < 100 or len(enc) < 100:
        info["why"] = "too few IMU or encoder samples"
        return [], info
    ti, gyro, acc = imu[:, 0], imu[:, 1:4], imu[:, 4:7]
    park = ti < ti[0] + DT.PARK_S - .5
    up = acc[park].mean(0)
    up /= np.linalg.norm(up)
    gbias = gyro[park].mean(0)
    yaw = np.convolve((gyro - gbias) @ up, np.ones(3) / 3, mode="same")
    yaw_noise = float(yaw[park].std())
    info["yaw_noise"] = yaw_noise
    te = enc[:, 0]
    real, cpr_v, cprs = 2 * math.pi / REAL_COUNTS, P["cpr_v"], P["cprs"]
    starts = [(float(t0), int(i)) for t0, _t1, s, i in ev if s == 1]
    stops = {int(i): float(t0) for t0, _t1, s, i in ev if s == 0}
    fwd = None
    straight = [(t0, meta[i]["dir"], meta[i]["hold"]) for t0, i in starts if not meta[i]["pivot"]]
    if straight:
        fwd, ax = straight_axis(ti, acc, up, straight)
        info["axis"] = ax
        lat = np.cross(up, fwd) if fwd is not None else None
    rows = []
    for k, (t0, i) in enumerate(starts):
        m = meta[i]
        d, hold, pivot = m["dir"], m["hold"], m["pivot"]
        row = dict(m, run=os.path.basename(r["path"]), t0=t0)
        pat = np.array([-1., 1.]) if pivot else np.array([1., 1.])
        y = (enc[:, 1:3] @ pat) / 2 * d                          # counts a track, + the commanded way
        y0 = float(np.interp(t0, te, y))
        prev_stop = stops.get(starts[k - 1][1]) if k else None
        row["rest_actual_s"] = t0 - prev_stop if prev_stop is not None else t0 - P["t_configured"]
        if m["kind"] == "hold":
            row.update(_hold_numbers(t0, m, ti, gyro, gbias, up, te, y, cpr_v, cprs))
            rows.append(row)
            continue
        tg = np.arange(-.05, hold + .3, .005)
        near = (te > t0 - 1.) & (te < t0 + hold + .5)
        tu, yu = _updates(te[near], y[near])
        yr = (np.interp(t0 + tg, tu, yu) - np.interp(t0, tu, yu)) * real
        spd = (np.interp(t0 + tg + .015, tu, yu) - np.interp(t0 + tg - .015, tu, yu)) / .03 * real
        after = te > t0
        moved = np.abs(y[after] - y0) >= .99
        row["shaft_ms"] = float(te[after][np.argmax(moved)] - t0) * 1e3 if moved.any() else float("nan")
        early = (te > t0) & (te < t0 + .25)
        row["backwards_rad"] = float(min(0., (y[early] - y0).min() * real)) if early.any() else float("nan")
        end = (tg > hold - .15) & (tg <= hold)
        wset = float(spd[end].mean())
        row["wheel_settled"] = wset
        row["wheel63_ms"] = DT._cross(tg, spd / wset, .63) if wset > 0 else float("nan")
        resid = spd - _command(_chain(m["chain"]) if m.get("chain") else None, m["speed"], tg)
        row["dip_ms"], row["dip_travel"] = _dip(tg, resid, wset, yr, hold)
        if pivot:
            ch = np.interp(t0 + tg, ti, yaw) * d
            noise, vib, last = yaw_noise, 0., 0.
        elif fwd is None:
            for key in ("chassis_first_ms", "chassis63_ms", "travel", "acc_enc", "at_cmd", "vib_frac"):
                row[key] = float("nan")
            rows.append(row)
            continue
        else:
            ch, noise, vib = _straight_speed(t0, d, hold, tg, ti, gyro, acc, fwd, lat)
            last = LAST_S
        cset = float(ch[end].mean())
        row["chassis_settled"] = cset
        row["vib_frac"] = vib / cset if cset > 0 else float("nan")
        row["at_cmd"] = float(ch[(tg >= -.03) & (tg <= 0)].mean() / cset) if cset > 0 else float("nan")
        thr = max(FIRST_FRAC * cset, 5 * noise) if pivot else max(FIRST_FRAC * cset, 3 * noise, .004)
        first = _first_lasting(tg, ch, thr, last) if cset > 0 else float("nan")
        row["chassis_first_ms"] = first
        row["chassis63_ms"] = DT._cross(tg, ch / cset, .63) if cset > 0 else float("nan")
        row["travel"] = float(np.interp(first / 1e3, tg, yr)) if first == first else float("nan")
        row["acc_enc"] = cset / (wset * REAL_RADIUS_M) if not pivot and wset > 0 else float("nan")
        rows.append(row)
    return rows, info


def _straight_speed(t0, d, hold, tg, ti, gyro, acc, fwd, lat):
    """Chassis speed along the line of travel, m/s, + the commanded way, from the accelerometer, smoothed over
    45 ms centred (no lag; it takes out the track and motor vibration, whose period is under that). Returns the
    speed on the grid, the most it wandered in the still 0.4 s before the command, and the fast part the
    smoothing took out over the move (its std), both m/s. Without the tilt term a body that pitches 0.04 rad per
    m/s^2 reads 1.4x fast on the fake, because g x pitch integrates to g x 0.04 x the speed gained."""
    seg = (ti >= t0 - .4) & (ti <= t0 + hold + .35)
    pre = (ti >= t0 - .4) & (ti < t0 - .02)
    t = ti[seg]
    th = _cumint(t, (gyro[seg] - gyro[pre].mean(0)) @ lat)
    th -= np.interp(t0, t, th)
    a = ((acc[seg] - acc[pre].mean(0)) @ fwd) * G + G * th
    v = _cumint(t, a)
    v = (v - np.interp(t0, t, v)) * d
    noise = float(np.abs(v[t < t0]).max()) if (t < t0).any() else 0.
    tt = np.arange(tg[0] - .05, tg[-1] + .05, .005)
    vr = np.interp(t0 + tt, t, v)
    vs = np.convolve(vr, np.ones(9) / 9, mode="same")
    k = (tt > .05) & (tt < hold)
    vib = float(np.std(vr[k] - vs[k])) if k.sum() > 5 else 0.     # the fast part the smoothing takes out
    return np.interp(tg, tt, vs), noise, vib


def _hold_numbers(t0, m, ti, gyro, gbias, up, te, y, cpr_v, cprs):
    """Long-hold: what the chassis and the wheels delivered over time, as fractions of the command."""
    n, d, H = m["counts"], m["dir"], m["hold"]
    ideal_yaw = S.YAW_GAIN * 2 * n / cprs                 # yaw = YAW_GAIN x (wr - wl), wheels at +-n/cprs
    ideal_wheel = n / cprs                                 # virtual rad/s a wheel
    raw = ((gyro - gbias) @ up) * d
    pre = (ti >= t0 - 1.0) & (ti < t0 - .05)
    out = dict(ideal_yaw=ideal_yaw, pre_still=float(np.abs(raw[pre]).mean()) if pre.any() else float("nan"))
    wins = {"1-2": (1., 2.), "2-6": (2., 6.), "6-10": (6., 10.), "10-14": (10., 14.), "last4": (H - 4., H)}
    for name, (lo, hi) in wins.items():
        hi = min(hi, H)
        if hi - lo < .5:
            out[f"chassis_{name}"] = out[f"wheel_{name}"] = float("nan")
            continue
        k = (ti >= t0 + lo) & (ti < t0 + hi)
        out[f"chassis_{name}"] = float(raw[k].mean() / ideal_yaw) if k.any() else float("nan")
        dy = np.interp(t0 + hi, te, y) - np.interp(t0 + lo, te, y)
        out[f"wheel_{name}"] = float(dy / (hi - lo) * 2 * math.pi / cpr_v / ideal_wheel)
    k = (ti >= t0) & (ti < t0 + H)
    out["angle_deg"] = math.degrees(float(_cumint(ti[k], raw[k])[-1])) if k.sum() > 2 else float("nan")
    grid = np.arange(0., H, .05)
    yaw_g = np.interp(t0 + grid, ti, raw)
    sm = np.convolve(yaw_g, np.ones(10) / 10, mode="same")          # 0.5 s centred
    out["breakaway_s"] = _breakaway(grid, sm, .5 * ideal_yaw, H)
    wv = np.gradient(np.interp(t0 + grid, te, y), grid) * 2 * math.pi / cpr_v
    out["wheel_breakaway_s"] = _breakaway(grid, np.convolve(wv, np.ones(5) / 5, mode="same"), .5 * ideal_wheel, H)
    return out


def _breakaway(grid, x, level, H):
    """First time from 0.5 s that x reaches `level` and stays there 2 s (1 s near the end); None if never."""
    for j in np.flatnonzero((grid >= .5) & (x >= level)):
        span = min(2., H - .3 - grid[j])
        if span < 1.:
            return None
        k = (grid >= grid[j]) & (grid <= grid[j] + span)
        if (x[k] >= level).all():
            return float(grid[j])
    return None


# ---------------------------------------------------------------------------------------------- the sim side

def _sim():
    try:
        import torch
        from sim.tank_dynamics import TankDynamics
        return torch, TankDynamics, None
    except Exception as e:                       # noqa: BLE001
        return None, None, f"{type(e).__name__}: {e}"


def sim_moves(dirs, holds, rest, pivot, speed=PIVOT_RADPS):
    """The sim's own chassis timing for these moves (each held `holds[k]` s, `rest` s apart), nominal
    parameters, its own chain (light_lead), starting with the slack closed forward as its reset does.
    Returns (list of dict(kind, first_ms, c63_ms, travel) for every move after the first, None), or
    (None, why) where there is no torch."""
    torch, TD, why = _sim()
    if torch is None:
        return None, why
    d = TD(1)
    d.reset_idx(torch.tensor([0]), randomise=False)
    d.set_nominal()
    dt = S.CONTROL_DT
    nr = int(round(rest / dt))
    w_cmd = speed * S.WHEEL_RADIUS_M / (.5 * S.TRACK_WIDTH_EFF_M)
    out, prev = [], None
    for k, di in enumerate(dirs):
        nh = int(round(holds[k] / dt))
        body, motor = [], []
        for i in range(nh + nr):
            on = di if i < nh else 0.
            v, w = (0., w_cmd * on) if pivot else (speed * S.WHEEL_RADIUS_M * on, 0.)
            d.step(torch.tensor([v]), torch.tensor([w]))
            body.append((float(d.w[0]) if pivot else float(d.v[0])) * di)
            mo = .5 * float(d.mr[0] - d.ml[0]) if pivot else .5 * float(d.ml[0] + d.mr[0])
            motor.append(mo * di)
        if k:
            settled = sum(body[nh - 8:nh]) / 8
            f = next((i for i in range(nh) if body[i] > FIRST_FRAC * settled), None)
            c = next((i for i in range(nh) if body[i] > .63 * settled), None)
            out.append(dict(kind="same" if di == prev else "reversal",
                            first_ms=(f + 1) * dt * 1e3 if f is not None else float("nan"),
                            c63_ms=(c + 1) * dt * 1e3 if c is not None else float("nan"),
                            travel=sum(motor[:f + 1]) * dt * REAL_PER_VIRT if f is not None else float("nan")))
        prev = di
    return out, None


def _lerp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for k in range(len(xs) - 1):
        if xs[k] <= x < xs[k + 1]:
            return ys[k] + (x - xs[k]) / (xs[k + 1] - xs[k]) * (ys[k + 1] - ys[k])
    return ys[-1]


def sim_dead_zone(n):
    """What the sim delivers on a pivot at n counts: nominal, and the range RAND_DEAD_ZONE_SCALE gives it
    (tank_dynamics._dead_zone divides the command by the scale before the table, which is flat outside it)."""
    xs, ys = S.DEAD_ZONE_COUNTS, S.DEAD_ZONE_PIVOT
    lo, hi = S.RAND_DEAD_ZONE_SCALE
    return _lerp(n, xs, ys), _lerp(n / hi, xs, ys), _lerp(n / lo, xs, ys)


# ---------------------------------------------------------------------------------------------- reports

def _f(v, nd=0, unit=""):
    return "-" if v is None or v != v else f"{v:.{nd}f}{unit}"


def _med(xs):
    xs = [x for x in xs if x is not None and x == x]
    return float(np.median(xs)) if xs else float("nan")


def report_straight(items):
    rows = [x for r, rs, info in items for x in rs if x["kind"] != "warm"]
    infos = [info for _r, _rs, info in items]
    print("\nREVERSAL-STRAIGHT. Times in ms from the command. Travel in REAL radians of wheel before the chassis moves.")
    print("  run / move  kind      way    shaft | chassis first | chassis 63% | travel | dip ms | travel at dip | accel/enc speed")
    for x in rows:
        print(f"  {x['run'][-24:]:24s} {x['i']:3d} {x['kind']:9s} {x.get('way', ''):5s} {_f(x['shaft_ms']):>5s} | "
              f"{_f(x['chassis_first_ms']):>13s} | {_f(x['chassis63_ms']):>11s} | {_f(x['travel'], 3):>6s} | "
              f"{_f(x['dip_ms']):>6s} | {_f(x['dip_travel'], 3):>13s} | {_f(x['acc_enc'], 2):>6s}")
    for info in infos:
        ax = info.get("axis", {})
        if "angle_to_sensor_x_deg" in ax:
            print(f"  {os.path.basename(info['path'])}: line of travel {ax['angle_to_sensor_x_deg']:.1f} deg from the sensor's +x"
                  + (" (expected within a few deg: the nose is sensor +x, MID360_PLAN 6)" if ax["angle_to_sensor_x_deg"] > 10 else ""))
    ok = [x for x in rows if x["travel"] == x["travel"]]
    rev = [x for x in ok if x["kind"] == "reversal"]
    same = [x for x in ok if x["kind"] == "same"]
    groups = (("same way", same), ("reversal F->R", [x for x in rev if x["way"] == "F->R"]),
              ("reversal R->F", [x for x in rev if x["way"] == "R->F"]), ("reversal, all", rev))
    print("\n  SUMMARY            n | travel, real rad (median, range) | chassis first | chassis 63% | travel at dip")
    for name, g in groups:
        tr = [x["travel"] for x in g]
        rng = f"{min(tr):.3f}-{max(tr):.3f}" if tr else "-"
        print(f"  {name:16s} {len(g):3d} | {_f(_med(tr), 3):>6s} ({rng:11s})           | {_f(_med([x['chassis_first_ms'] for x in g])):>13s} | "
              f"{_f(_med([x['chassis63_ms'] for x in g])):>11s} | {_f(_med([x['dip_travel'] for x in g]), 3):>6s}")
    res = dict(rows=rows, verdict=None, refused=None)
    why = next((i["axis"]["why"] for i in infos if i.get("axis", {}).get("why")), None) or next((i["why"] for i in infos if i["why"]), None)
    ratio_enc = _med([x["acc_enc"] for x in ok])
    if why is None and len(rev) < 3:
        why = f"only {len(rev)} reversal(s) where the chassis was seen to move; 3 are needed. Run it again, the runs combine"
    if why is None and len(same) < 2:
        why = f"only {len(same)} same-way start(s) where the chassis was seen to move; 2 are needed"
    if why is None and not (.6 <= ratio_enc <= 1.5):
        why = (f"the accelerometer's settled speed is {ratio_enc:.2f}x the encoders' (wheel speed x {REAL_RADIUS_M} m), "
               "outside 0.6-1.5x, so it is not measuring the chassis")
    vf = _med([x["vib_frac"] for x in ok])
    st = [x["travel"] for x in same]
    if why is None and max(st) - min(st) > .2:
        why = (f"the same-way starts disagree: travel {min(st):.3f} to {max(st):.3f} real rad, more than 0.2 apart, "
               "so first motion is not being placed consistently")
    rt = [x["travel"] for x in rev]
    if why is None and (max(rt) - min(rt)) > .5 * _med(rt):
        why = f"the reversals disagree: travel {min(rt):.3f} to {max(rt):.3f} real rad, a spread over half the median"
    if why is None and _med([x["chassis_first_ms"] for x in same]) < _med([x["shaft_ms"] for x in same]):
        why = "on same-way starts the accelerometer says the chassis moved before the motor shaft turned, which cannot be"
    sim, sim_why = sim_moves([1 if (i // 2) % 2 == 0 else -1 for i in range(13)], [STRAIGHT_HOLD_S] * 13, STRAIGHT_REST_S, False)
    slack_sim = S.TRACK_SLACK_RAD * REAL_PER_VIRT
    print(f"\n  ON TURNS (MID360_PLAN 8.14): reversal {TURN_REV_TRAVEL} real rad, same way {TURN_SAME_TRAVEL}, so the slack is {TURN_SLACK:.3f}")
    if sim:
        sr, ss = [x for x in sim if x["kind"] == "reversal"], [x for x in sim if x["kind"] == "same"]
        print(f"  THE SIM, straight, light_lead, nominal: same way first {_med([x['first_ms'] for x in ss]):.0f} ms, 63% "
              f"{_med([x['c63_ms'] for x in ss]):.0f} ms, travel {_med([x['travel'] for x in ss]):.3f}; reversal first "
              f"{_med([x['first_ms'] for x in sr]):.0f} ms, 63% {_med([x['c63_ms'] for x in sr]):.0f} ms, travel {_med([x['travel'] for x in sr]):.3f} real rad")
        res["sim"] = dict(same=ss, reversal=sr)
    else:
        print(f"  THE SIM was not run here ({sim_why}); the Jetson's tank_venv has torch.")
    print(f"  CONSTANT: sim/tank_spec_sim.py TRACK_SLACK_RAD = {S.TRACK_SLACK_RAD} virtual rad = {slack_sim:.2f} real "
          f"(a fit to the turn reversal DELAY, about 1.5x the travel measured), randomised x{S.RAND_TRACK_SLACK[0]}-{S.RAND_TRACK_SLACK[1]} "
          "by RAND_TRACK_SLACK. tank_dynamics._through_slack applies it to every track, straight or turning.")
    if why:
        res["refused"] = why
        print(f"\n  NO VERDICT: {why}.")
        return res
    slack = _med(rt) - _med([x["travel"] for x in same])
    ratio = slack / TURN_SLACK
    lo, hi = S.RAND_TRACK_SLACK
    res.update(slack_straight=slack, slack_turn=TURN_SLACK, ratio=ratio, inside=lo <= ratio <= hi,
               proposed_track_slack_rad=S.TRACK_SLACK_RAD * ratio, accel_over_encoder=ratio_enc,
               travel_reversal=_med(rt), travel_same=_med([x["travel"] for x in same]))
    print(f"\n  STRAIGHT SLACK {slack:.3f} real rad (reversal {_med(rt):.3f} - same way {res['travel_same']:.3f}) against "
          f"{TURN_SLACK:.3f} on turns: {ratio:.2f}x. Accelerometer / encoder speed {ratio_enc:.2f}; the vibration "
          f"the smoothing took out was {vf:.2f} of the settled speed.")
    res["vibration_frac"] = vf
    dips = _med([x["dip_travel"] for x in rev])
    if dips == dips and abs(dips - _med(rt)) > .15:
        print(f"  NOTE: the wheel dip puts the load landing at {dips:.3f} real rad, {abs(dips - _med(rt)):.2f} from the accelerometer's figure.")
    if res["inside"]:
        res["verdict"] = (f"A straight reversal has {ratio:.2f}x the turn slack, inside the {lo}-{hi}x the sim already "
                          "randomises: the sim's single slack covers straights. Change nothing.")
    else:
        res["verdict"] = (f"A straight reversal has {ratio:.2f}x the turn slack, OUTSIDE the {lo}-{hi}x the sim randomises. "
                          f"For straights TRACK_SLACK_RAD would be {S.TRACK_SLACK_RAD * ratio:.3f} (= {S.TRACK_SLACK_RAD} x {ratio:.2f}); "
                          "the sim has one slack for both, so this needs a second constant in tank_dynamics, keyed on how "
                          "much the tracks oppose, as _dead_zone already is.")
    print(f"  VERDICT: {res['verdict']}")
    return res


def report_hold(items):
    rows = [x for r, rs, info in items for x in rs if x["kind"] == "hold"]
    print("\nLONG-HOLD. Delivered = measured / commanded. Chassis from the gyro, wheels from the encoders.")
    print("  run                       counts way  | chassis 1-2 s  2-6   6-10  10-14  last 4 s | wheels 1-2 s  last 4 s | chassis free at | wheels free at | turned")
    for x in rows:
        print(f"  {x['run'][-24:]:24s} {x['counts']:6d} {'L' if x['dir'] > 0 else 'R':>4s} | "
              f"{_f(x['chassis_1-2'], 2):>13s} {_f(x['chassis_2-6'], 2):>5s} {_f(x['chassis_6-10'], 2):>5s} {_f(x['chassis_10-14'], 2):>6s} "
              f"{_f(x['chassis_last4'], 2):>9s} | {_f(x['wheel_1-2'], 2):>12s} {_f(x['wheel_last4'], 2):>9s} | "
              f"{_f(x['breakaway_s'], 1, ' s') if x['breakaway_s'] is not None else 'never':>15s} | "
              f"{_f(x['wheel_breakaway_s'], 1, ' s') if x['wheel_breakaway_s'] is not None else 'never':>14s} | {_f(x['angle_deg'], 0, ' deg')}")
    res = dict(rows=rows, by_counts={})
    for n in sorted({x["counts"] for x in rows}):
        g = [x for x in rows if x["counts"] == n]
        out = dict(n=len(g), verdict=None, refused=None)
        nom, lo, hi = sim_dead_zone(n)
        out.update(sim_nominal=nom, sim_range=(lo, hi))
        why = None
        if min(x["hold"] for x in g) < 6:
            why = f"holds of {min(x['hold'] for x in g):g} s are too short to say anything about a LONG hold; 6 s at least, 14 s by default"
        elif len({x['dir'] for x in g}) < 2:
            why = "only one direction was held; both are needed"
        elif any(not (x["pre_still"] < .03) for x in g):
            why = "the AMR was not still before a hold (gyro over 0.03 rad/s): something moved it"
        early, late = _med([x["chassis_1-2"] for x in g]), _med([x["chassis_last4"] for x in g])
        w12 = _med([x["wheel_1-2"] for x in g])
        out.update(chassis_1_2=early, chassis_last4=late, wheel_1_2=w12, wheel_last4=_med([x["wheel_last4"] for x in g]))
        k = S.DEAD_ZONE_COUNTS.index(n) if n in S.DEAD_ZONE_COUNTS else None
        print(f"\n  {n} COUNT(S): wheels deliver {_f(w12, 2)} over 1-2 s and {_f(out['wheel_last4'], 2)} over the last 4 s; "
              f"the chassis {_f(early, 2)} and {_f(late, 2)}.")
        print(f"  THE SIM delivers {nom:.3f} at {n} count(s) on a pivot, {lo:.3f}-{hi:.3f} over RAND_DEAD_ZONE_SCALE "
              f"{S.RAND_DEAD_ZONE_SCALE}, at any hold time: it has no hold-time term.")
        print(f"  CONSTANT: sim/tank_spec_sim.py DEAD_ZONE_PIVOT" + (f"[{k}] = {S.DEAD_ZONE_PIVOT[k]} (the {n} count knot)" if k is not None else f" (no knot at {n} counts; the knots are {S.DEAD_ZONE_COUNTS})"))
        if why:
            out["refused"] = why
            print(f"  NO VERDICT: {why}.")
            res["by_counts"][n] = out
            continue

        def kind(x):
            """free: turns from the start. breaks: stuck at first, then at half the command or more for 2 s (1 s
            near the end) and it stays so. stuck: never that, and under half over the last 4 s."""
            if x["chassis_1-2"] >= .8:
                return "free"
            if x["chassis_1-2"] < .5 and x["breakaway_s"] is not None:
                return "breaks"
            if x["chassis_1-2"] < .5 and x["chassis_last4"] < .5:
                return "stuck"
            return "partial"
        kinds = {kind(x) for x in g}
        T = _med([x["breakaway_s"] for x in g if x["breakaway_s"] is not None])
        inside = lo - DZ_TOL <= w12 <= hi + DZ_TOL
        tail = ("inside the sim's range, change nothing" if inside else
                f"outside the sim's range: set DEAD_ZONE_PIVOT" + (f"[{k}]" if k is not None else "") + f" = {w12:.3f}")
        if len(kinds) > 1:
            out["verdict"] = f"Mixed: the two directions disagree ({', '.join(sorted(kinds))}). No verdict on breaking free."
        elif "breaks" in kinds:
            out["verdict"] = (f"BREAKS FREE after about {_f(T, 1)} s of hold (turning at half the command or more from then on): the "
                              f"chassis turns at {late:.2f} of the command over the last 4 s against {early:.2f} over 1-2 s. A policy "
                              f"deciding every 80 ms feels the 1-2 s value; the 1-2 s wheel "
                              f"delivery {w12:.3f} is {tail}. The breakaway itself has no constant: the sim would need a hold-time term.")
            out["breakaway_s"] = T
        elif "stuck" in kinds:
            out["verdict"] = (f"STAYS STUCK for the whole {min(x['hold'] for x in g):g} s hold (chassis {late:.2f} over the last 4 s). "
                              f"No breakaway to model. The 1-2 s wheel delivery {w12:.3f} is {tail}.")
        elif "free" in kinds:
            out["verdict"] = f"TURNS FROM THE START at {n} count(s): chassis {early:.2f} over 1-2 s, no dead zone here. The wheel delivery {w12:.3f} is {tail}."
        else:
            out["verdict"] = f"Partial: chassis {early:.2f} over 1-2 s and {late:.2f} at the end, neither stuck nor free. The wheel delivery {w12:.3f} is {tail}."
        out["inside"] = inside
        out["proposed_dead_zone_pivot"] = w12
        print(f"  VERDICT: {out['verdict']}")
        res["by_counts"][n] = out
    return res


def _spearman(x, y):
    def rank(v):
        v = np.asarray(v, dtype=float)
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[o] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            r[v == u] = r[v == u].mean()
        return r
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.
    return float(np.corrcoef(rx, ry)[0, 1])


def report_first(items):
    rows = [x for r, rs, info in items for x in rs if x["kind"] in ("rested", "after_configure")]
    print("\nFIRST-MOVE. Turns on the spot timed on the gyro, ms from the command.")
    print("  run                       kind             rest s | shaft | wheels back | chassis first | chassis 63% | moving at cmd | travel")
    for x in rows:
        rest = x["rest_s"] if x["kind"] == "rested" else x["rest_actual_s"]
        print(f"  {x['run'][-24:]:24s} {x['kind']:16s} {_f(rest, 1):>6s} | {_f(x['shaft_ms']):>5s} | {_f(x['backwards_rad'], 3):>11s} | "
              f"{_f(x['chassis_first_ms']):>13s} | {_f(x['chassis63_ms']):>11s} | {_f(100 * x['at_cmd'], 0, ' pct'):>13s} | {_f(x['travel'], 3)}")
    use = [x for x in rows if x["kind"] == "rested" and x["chassis_first_ms"] == x["chassis_first_ms"]
           and x["chassis63_ms"] == x["chassis63_ms"] and abs(x["at_cmd"]) < .03]
    coasting = [x for x in rows if x["kind"] == "rested" and not abs(x["at_cmd"]) < .03]
    if coasting:
        print(f"  {len(coasting)} start(s) left out: the chassis was still turning at over 3 pct of its speed when "
              "commanded, so not a start from rest (usually the shortest rest)")
    groups = {}
    for x in use:
        groups.setdefault(x["rest_s"], []).append(x)
    med = {k: dict(first=_med([x["chassis_first_ms"] for x in g]), c63=_med([x["chassis63_ms"] for x in g]),
                   shaft=_med([x["shaft_ms"] for x in g])) for k, g in groups.items()}
    print("\n  rest s      n | chassis first, median (range) | chassis 63% | motor shaft first")
    for k in sorted(groups):
        f_ = [x["chassis_first_ms"] for x in groups[k]]
        print(f"  {k:6g} {len(f_):6d} | {med[k]['first']:7.0f} ({min(f_):.0f}-{max(f_):.0f})            | "
              f"{med[k]['c63']:11.0f} | {_f(med[k]['shaft']):>8s}")
    ac = [x for x in rows if x["kind"] == "after_configure" and x["chassis63_ms"] == x["chassis63_ms"]]
    for x in ac:
        print(f"  after the board was configured and a 3 s silent park ({x['rest_actual_s']:.0f} s since configure): chassis first "
              f"{_f(x['chassis_first_ms'])} ms, 63% {x['chassis63_ms']:.0f} ms, travel before it moved {_f(x['travel'], 3)} real rad "
              "(about 0.04 means the slack was already closed, over 0.3 that it had to be taken up)")
    sim, sim_why = sim_moves([1, 1], [SET_S, MOVE_S], 1.2, True)
    res = dict(rows=rows, verdict=None, refused=None)
    if sim:
        print(f"  THE SIM, a same-way turn from rest, light_lead, nominal: first {sim[0]['first_ms']:.0f} ms, 63% "
              f"{sim[0]['c63_ms']:.0f} ms, at ANY rest: it has no rest term.")
        res["sim"] = sim[0]
    else:
        print(f"  THE SIM was not run here ({sim_why}); the Jetson's tank_venv has torch.")
    print(f"  CONSTANT: sim/tank_spec_sim.py CMD_DEAD_STEPS_NOMINAL = {S.CMD_DEAD_STEPS_NOMINAL} ({S.CMD_DEAD_STEPS_NOMINAL * 20} ms) "
          f"and CMD_DEAD_STEPS_RANGE = {S.CMD_DEAD_STEPS_RANGE} ({S.CMD_DEAD_STEPS_RANGE[0] * 20}-{S.CMD_DEAD_STEPS_RANGE[1] * 20} ms), "
          "in 20 ms body steps. A dead time delays FIRST motion one for one, so that is what is converted into steps.")
    good = {k: g for k, g in groups.items() if len(g) >= 2}
    why = None
    if len(good) < 3:
        why = f"{len(good)} rest time(s) with 2 or more clean starts from rest; 3 are needed. Run it again, the runs combine"
    within = 0.
    if why is None:
        within = max(10., 1.4826 * float(np.median([abs(x["chassis_first_ms"] - med[k]["first"]) for k, g in good.items() for x in g])))
        if 3 * within > 120:
            why = f"the starts scatter too much (about {within:.0f} ms either way within a rest time) to see a rest effect under 120 ms"
    if why:
        res["refused"] = why
        print(f"\n  NO VERDICT: {why}.")
        return res
    ks = sorted(good)
    effect = med[ks[-1]]["first"] - med[ks[0]]["first"]
    e63 = med[ks[-1]]["c63"] - med[ks[0]]["c63"]
    eshaft = med[ks[-1]]["shaft"] - med[ks[0]]["shaft"]
    pts = [x for k in ks for x in good[k]]
    rho = _spearman([x["rest_s"] for x in pts], [x["chassis_first_ms"] for x in pts])
    thr = max(40., 3 * within)
    res.update(effect_first_ms=effect, effect_63_ms=e63, effect_shaft_ms=eshaft, spearman=rho, scatter_ms=within,
               medians={k: v for k, v in med.items() if k in good})
    if effect >= thr and rho >= .5:
        firsts = {k: med[k]["first"] for k in ks}
        half, half_rest = firsts[ks[0]] + effect / 2, None
        for a_, b_ in zip(ks, ks[1:]):
            if firsts[a_] < half <= firsts[b_]:
                half_rest = math.exp(math.log(a_) + (half - firsts[a_]) / (firsts[b_] - firsts[a_]) * (math.log(b_) - math.log(a_)))
                break
        steps = int(round(effect / 20))
        where = ("the motor shaft starts that much later too, so the delay is in the board or the motor, before the gearbox"
                 if eshaft >= .7 * effect else
                 "the motor shaft starts on time and the chassis waits, so the delay is in the drivetrain after the motor"
                 if eshaft <= .3 * effect else "the shaft takes part of it, so it sits partly before and partly after the motor")
        res.update(depends=True, extra_steps=steps, half_rest_s=half_rest)
        res["verdict"] = (f"DEPENDS ON REST: first motion {effect:.0f} ms later after {ks[-1]:g} s than after {ks[0]:g} s (63% "
                          f"{e63:.0f} ms later, rank correlation {rho:.2f}), half of it by about {_f(half_rest, 1)} s of rest. "
                          f"That is {steps} extra 20 ms dead-time steps on a first move. The motor shaft: {eshaft:.0f} ms later; {where}. "
                          f"The sim has no rest term: covering it with the constant alone needs CMD_DEAD_STEPS_RANGE's upper end at "
                          f"{S.CMD_DEAD_STEPS_NOMINAL + steps} (it is {S.CMD_DEAD_STEPS_RANGE[1]}), which would slow every start; "
                          "the faithful model is a dead time in tank_dynamics that grows with the time since the track last moved.")
    elif abs(effect) < thr:
        res["depends"] = False
        res["verdict"] = (f"DOES NOT DEPEND ON REST between {ks[0]:g} and {ks[-1]:g} s: first motion {effect:+.0f} ms (63% "
                          f"{e63:+.0f} ms), inside the {thr:.0f} ms this run can resolve. Nothing to add to the dead time for resting.")
    else:
        res["verdict"] = (f"Mixed: first motion {effect:+.0f} ms between the shortest and the longest rest, but not in rest order "
                          f"(rank correlation {rho:.2f}). No verdict.")
    if ac:
        slow = _med([x["chassis_first_ms"] for x in ac]) - max(m_["first"] for k, m_ in med.items() if k in good)
        res["after_configure_extra_ms"] = slow
        if slow > max(60., thr):
            res["verdict"] += (f" The first move after the board is configured starts {slow:.0f} ms later than any rested start: "
                               "a start-up effect, once a drive (one sample a run; repeat the run for more).")
    print(f"\n  VERDICT: {res['verdict']}")
    return res


REPORTS = {"reversal-straight": report_straight, "long-hold": report_hold, "first-move": report_first}


def report(paths):
    by_mode = {}
    for p in paths:
        r = load(p)
        rows, info = analyse_run(r)
        if info["why"]:
            print(f"  {os.path.basename(p)}: {info['why']}")
        by_mode.setdefault(r["mode"], []).append((r, rows, info))
    print(f"\n{len(paths)} run(s)")
    return {m: REPORTS[m](by_mode[m]) for m in MODES if m in by_mode}


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


# ---------------------------------------------------------------------------------------------- the command line

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Three motor gaps the sim still guesses; see the top of this file.")
    ap.add_argument("mode", nargs="?", choices=MODES)
    ap.add_argument("--check", action="store_true", help="nothing moves: is everything ready?")
    ap.add_argument("--report", nargs="+", metavar="NPZ", help="re-analyse saved runs, combined")
    ap.add_argument("--report-all", action="store_true", help=f"combine every saved run in {SAVE_DIR}")
    ap.add_argument("--fake", action="store_true", help="no hardware: a pretend AMR with known gaps")
    ap.add_argument("--fast", action="store_true", help="with --fake: on a simulated clock, seconds instead of minutes")
    ap.add_argument("--out", help="where to save, without an extension")
    ap.add_argument("--variant", default="light_lead", choices=[v[0] for v in DT.VARIANTS],
                    help="the command chain for reversal-straight and first-move (light_lead is what the robot runs)")
    ap.add_argument("--moves", type=int, help="reversal-straight: how many moves, 13 by default (4 to 15)")
    ap.add_argument("--speed", type=float, default=PIVOT_RADPS, help="reversal-straight: rad/s a wheel, 3.82 by default")
    ap.add_argument("--counts", type=int, default=1, help="long-hold: board counts a wheel, 1 to 6")
    ap.add_argument("--hold", type=float, default=HOLD_S, help="long-hold: seconds each way, 14 by default, 15 at most")
    ap.add_argument("--rest", default="0.5,2,5,15,30", help="first-move: rest times in s, comma separated")
    ap.add_argument("--quiet-rest", action="store_true", help="first-move: write nothing during a rest (after one exact zero)")
    a = ap.parse_args(argv)
    if a.fast and not a.fake:
        ap.error("--fast only works with --fake")
    if a.moves is not None and not 4 <= a.moves <= 15:
        ap.error("--moves is 4 to 15: 15 moves is about 30 s")
    if not .5 <= a.speed <= 7.04:
        ap.error("--speed is 0.5 to 7.04 rad/s, the policy's top straight speed")
    if not 1 <= a.counts <= 6:
        ap.error("--counts is 1 to 6; the pivot dead zone ends by 6 (MID360_PLAN 8.14)")
    if not 1. <= a.hold <= 15.:
        ap.error("--hold is 1 to 15 s, so a run moves for about 30 s")
    try:
        rests = [float(x) for x in a.rest.split(",") if x.strip()]
    except ValueError:
        ap.error("--rest is numbers separated by commas")
    if not rests or min(rests) <= 0 or max(rests) > 60:
        ap.error("--rest values are over 0 and at most 60 s")
    return a, ap


def main(argv=None):
    a, ap = parse_args(argv)
    if a.check:
        DT.check()
        print("For motor_gaps: reversal-straight wants 0.5 m clear ahead and 0.3 m behind, the other two a 0.5 m circle.")
        return 0
    if a.report:
        report(a.report)
        return 0
    if a.report_all:
        fs = sorted(glob.glob(os.path.join(SAVE_DIR, "gaps_*.npz")))
        if not fs:
            print("no saved runs yet")
            return 1
        report(fs)
        return 0
    if a.mode:
        return run(a)["rc"]
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
