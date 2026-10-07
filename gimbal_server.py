"""gimbal_server.py - the pan-tilt board, served over the network from the Pi.

    ssh pi5-ts
    cd ~/Megatron
    python3 gimbal_server.py --port /dev/ttyAMA0 --bind tcp://*:5557

    # prove it with no Jetson and no camera: it sweeps nothing, it just
    # reports what the board says
    python3 gimbal_server.py --port /dev/ttyAMA0 --probe

WHY THIS EXISTS. The board is wired to the Pi's GPIO UART and the control node
runs on the Jetson, which has ttyTHS1, ttyTHS2 and no USB serial adapter. So
`control_node_v3 --gimbal /dev/ttyUSB0` cannot work: that flag takes a LOCAL
port and there is no local port. This process is the local port, on the machine
that has one.

IT OPENS THE ONE DRIVER THIS PROJECT HAS. Everything that touches the board -
the JSON protocol, `gimbal.clamp` and the firmware window, the
write-verify-retry, the read-back, the rate estimate, the staleness rule - is
`gimbal_driver.SerialGimbal` and is not reimplemented here. This file is a
loop, a deadman and a wire.

-- THE DEADMAN, WHICH IS THE REASON THIS IS NOT JUST A PIPE ----------------

THE BOARD'S SPEED CONTROLLER HOLDS ITS LAST COMMAND FOREVER. There is no
timeout on it and no deadman in the firmware, and CLAUDE.md 16.12 is what that
cost on the motor board: "the board's speed controller holds its last command
forever - no timeout, no deadman - so a dropped stop write at shutdown leaves
the tank driving with every piece of software that could correct it already
exited". The gimbal is the mild version of the same thing - a servo latched at
whatever angle the sweep last asked for, with the Jetson gone.

So: `DEADMAN_S` (2.0 s) of silence on the command channel and the server PARKS
the servo, once, and keeps publishing with `deadman: true` so an operator can
see why the camera moved. A command re-arms it.

IT MUST BE SILENCE AND NOT A GOODBYE MESSAGE. A node killed with SIGKILL, a
Wi-Fi drop and a Jetson that loses power all leave no packet to send, and those
are the cases that matter; a graceful shutdown was never the problem.
`NetworkGimbal.close` deliberately says nothing for that reason, so this path
is the one that is actually exercised.

The number is derived in `gimbal_link.DEADMAN_S` and the short version is:
the client rewrites its target every 50 ms, so 2.0 s is forty consecutive
missed commands and 83x the worst Pi-to-Jetson transit measured in CLAUDE.md
27.6e. A deadman that fires on a Wi-Fi hiccup parks the camera mid-sweep
several times a minute, which is CLAUDE.md 16.12's false-alarm trap: an
operator who has watched it cry wolf stops believing it the once it matters.

-- WHAT IS PUBLISHED, AND WHY IT IS PUBLISHED EVERY TICK -------------------

A state frame goes out on EVERY tick whether or not the board said anything
new, with a null angle when it did not. CLAUDE.md 26.1: "a health flag that
travels on the channel it reports the health OF cannot report that channel
stopping". Silence on this socket therefore means THIS PROCESS or the LINK is
gone; a stream of null angles means the BOARD is gone. Two faults, two
signatures, and the console can tell them apart.

Every frame carries the server's own read-to-publish delay and the client's
own command stamp quoted back VERBATIM, which is what lets the Jetson measure
a true round trip on ONE clock. See `gimbal_link`'s module docstring for which
clock sits under each number.

-- WHAT HAS NOT BEEN TESTED -----------------------------------------------

NO REAL BOARD, NO REAL PI AND NO REAL JETSON were involved in writing this.
`tests/test_gimbal_link.py` drives this class against `gimbal_driver`'s own
simulated Waveshare board and, where pyzmq is importable, over real sockets.
What is therefore proved is the loop, the deadman, the wire and the clocks;
what is not is a real UART at 115200 on a Pi 5, a real ST3215 under load, or a
real Wi-Fi link. CLAUDE.md 27.6c is why the socket half is tested at all.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

import gimbal_driver as GD
import gimbal_link as GL


# How often the server prints a line to its own console. Once every 10 s: the
# process runs for hours unattended on a Pi with nobody watching, so it has to
# be readable after the fact and must not be a wall of text. The counters are
# cumulative, so one line every 10 s loses nothing.
REPORT_S = 10.0

# How long a single `drain` may block waiting for a command. It is bounded by
# the time left until the next publish, so a command is served the moment it
# arrives rather than on the next tick - which would add half a publish period
# of latency to every move, for nothing. This is only the ceiling.
POLL_MAX_MS = 20


class GimbalServer:
    """The loop. Constructed with a driver so a test can hand it a fake one.

    `tick()` is one iteration and is public on purpose: the test drives it
    directly with a simulated clock, so every timing assertion about the
    deadman is exact rather than slow.
    """

    def __init__(self, driver, link, *,
                 deadman_s: float = GL.DEADMAN_S,
                 clock: Callable[[], float] = time.monotonic,
                 now_ns: Callable[[], int] = time.time_ns,
                 log: Optional[Callable[[str], None]] = None) -> None:
        self.driver = driver
        self.link = link
        self.deadman_s = float(deadman_s)
        self._clock = clock
        self._now_ns = now_ns
        self.log = log or (lambda s: None)

        period = float(getattr(driver, "feedback_period_s", 0.0)
                       or GD.DEFAULT_FEEDBACK_PERIOD_S)
        self.feedback_period_s = period
        self.pub_period_s = GL.publish_period_s(period)

        self.seq = 0                 # our publish counter
        self.commands = 0            # target commands applied
        self.parks = 0               # park commands served
        self.park_repeats = 0        # repeats of one already served
        self.malformed = 0           # commands that would not decode
        self.stale_cmds = 0          # commands older than one already applied
        self.deadman_parks = 0       # times the deadman fired
        self.deadman = False         # currently parked for silence
        self.parked: Optional[bool] = None
        self.park_seq: Optional[int] = None
        # The lamp on the gimbal: the level last SENT to the board and the
        # client sequence number that asked for it, both quoted back on every
        # frame so the client can tell "my request landed" from "an old one
        # did". None until anything has been asked.
        self.light: Optional[int] = None
        self.light_seq: Optional[int] = None
        self.lights = 0              # light commands served
        self.light_unsupported = 0   # asked, and this driver has no lamp

        self._ack_seq: Optional[int] = None
        self._ack_t_cmd_ns: Optional[int] = None
        self._ack_wait_ms: Optional[float] = None
        self._last_cmd_t: Optional[float] = None
        self._cmd_gaps: Deque[float] = deque(maxlen=GL.CMD_GAP_WINDOW)
        self._warned_slow_client = False
        self._next_pub = 0.0
        self._next_report = 0.0
        self._running = False

    # -- one iteration ------------------------------------------------------

    def tick(self, timeout_ms: Optional[int] = None) -> None:
        """Serve whatever is waiting, then publish if it is due.

        ORDER MATTERS AND IT IS COMMANDS FIRST. A target that arrives just
        before a publish should be applied and then reported, so the frame
        that goes out carries the ack for it; the other order delays every
        round trip by a whole publish period and makes the measured latency
        an artifact of this function.
        """
        now = self._clock()
        if timeout_ms is None:
            left_ms = int(max(0.0, self._next_pub - now) * 1000.0)
            timeout_ms = min(POLL_MAX_MS, left_ms)
        self._serve(self.link.drain(timeout_ms))
        now = self._clock()
        self._check_deadman(now)
        if now >= self._next_pub:
            self._publish(now)
            # Advance by whole periods rather than from `now`, so a slow tick
            # does not permanently slip the publish phase; re-base only when
            # it has fallen more than a second behind, the same rule
            # `GimbalWorker._run` uses.
            self._next_pub += self.pub_period_s
            if self._next_pub < now - 1.0:
                self._next_pub = now + self.pub_period_s

    def _serve(self, cmds: List[Dict[str, Any]]) -> None:
        """Apply the NEWEST target, and every park.

        ONLY THE NEWEST TARGET IS APPLIED. The client rewrites its target
        twenty times a second, so a batch that arrives together contains one
        current answer and several obsolete ones, and driving the servo
        through all of them would replay a trajectory the policy asked for a
        moment ago. The older ones are counted as `stale_cmds` rather than
        dropped silently, because a nonzero count means this process is not
        keeping up and nothing else would say so.

        A PARK IS SERVED ONCE PER SEQUENCE NUMBER. The client writes the same
        park `STOP_WRITES` times back to back so that at least one survives a
        dropped datagram - the discipline `MotorBridge.stop()` established
        (CLAUDE.md 16.12), and on a PUB socket, which drops rather than
        queues, it is the only thing there is. The repeats exist so ONE
        arrives, not so the servo parks five times, and `SerialGimbal.park`
        already repeats and confirms internally.

        THIS WAS FOUND BY RUNNING IT, NOT BY READING IT. Two processes over a
        real TCP socket, 2026-09-08: five parks arrived, the server ran five
        CONFIRMING moves back to back at up to 1.4 s each, and the client
        timed out and reported the park FAILED on a board that had obeyed the
        first one perfectly. That is CLAUDE.md 16.12's false alarm exactly -
        a shutdown check that cries wolf teaches an operator to ignore the
        one time it means something.
        """
        newest: Optional[Dict[str, Any]] = None
        for c in cmds:
            t_rx = self._clock()
            if self._last_cmd_t is not None:
                self._cmd_gaps.append(t_rx - self._last_cmd_t)
            self._last_cmd_t = t_rx
            if c.get("kind") == "park":
                self._do_park(c)
                continue
            if c.get("kind") == "light":
                self._do_light(c)
                continue
            if newest is not None:
                self.stale_cmds += 1
                if int(c.get("seq", 0)) < int(newest.get("seq", 0)):
                    continue
            newest = c
        if newest is None:
            return
        self._rearm()
        t0 = self._clock()
        try:
            # THE DRIVER CLAMPS AND COUNTS. `gimbal.clamp` and the firmware
            # window are applied inside `set_target`, which is also what
            # increments `clamped`, so an out-of-range angle is REFUSED by
            # the one piece of code that knows the limits and is NAMED in the
            # counter that rides back to the client.
            #
            # confirm=False, and it is the same argument `GimbalWorker` makes
            # for the local path: confirming a trajectory is wrong because
            # the target has moved again before the last one is reached, and
            # what replaces it is the read-back published every tick and
            # differenced against the command. Confirming here would also
            # block this loop for whole seconds and stop the state channel,
            # which is the one thing that must keep transmitting.
            self.driver.set_target(float(newest.get("pan_left_deg", 0.0)),
                                   float(newest.get("tilt_down_deg", 0.0)),
                                   confirm=False,
                                   speed=float(newest.get("speed", 0.0)),
                                   accel=float(newest.get("accel", 0.0)))
        except Exception as e:                        # noqa: BLE001
            # `SerialGimbal.set_target` already swallows everything and
            # counts, so this only catches a different driver. A server that
            # dies on one bad command stops reporting the angle as well.
            self.log(f"gimbal-server: set_target: {type(e).__name__}: {e}")
            return
        self.commands += 1
        self._ack_seq = int(newest.get("seq", 0))
        # QUOTED BACK VERBATIM AND NEVER TOUCHED. It is the CLIENT's own
        # realtime stamp, and the whole reason its round trip measurement
        # carries no clock offset is that this number makes the journey
        # unmodified. Converting it into Pi time here, however carefully,
        # would put the machines' offset back into the one figure that is
        # free of it.
        t_cmd = newest.get("t_cmd_ns")
        self._ack_t_cmd_ns = int(t_cmd) if isinstance(t_cmd, (int, float)) \
            else None
        self._ack_wait_ms = (self._clock() - t0) * 1e3

    def _do_park(self, cmd: Dict[str, Any]) -> None:
        self._rearm()
        seq = int(cmd.get("seq", 0))
        if seq == self.park_seq:
            self.park_repeats += 1
            return
        self.park_seq = seq
        # THE PREVIOUS RESULT IS NOT THIS ONE'S. Leaving `parked` where it
        # was would publish a frame carrying THIS park's sequence number and
        # the LAST park's outcome, and the client - which waits for exactly
        # that pair - would accept it instantly. A stale True is worse than
        # no answer: it is the difference between "the camera is parked" and
        # "the camera was parked, once, some time ago".
        self.parked = None
        self.parks += 1
        # Say that it ARRIVED before blocking on it. `driver.park()` is a
        # confirming move on the far side of a serial port and takes up to
        # its own deadline, and the state channel is quiet for all of it -
        # the one place in this server where that is true. A frame carrying
        # (park_seq, parked=None) tells the client the command landed without
        # claiming an outcome, and the client keeps waiting because it
        # requires both.
        self._publish(self._clock())
        try:
            self.parked = bool(self.driver.park())
        except Exception:                             # noqa: BLE001
            self.parked = False

    def _do_light(self, cmd: Dict[str, Any]) -> None:
        """Set the lamp, ONCE per sequence number (the client repeats it).

        A light command re-arms the deadman like any other command: it is the
        client talking. It does not move the servo.
        """
        self._rearm()
        seq = int(cmd.get("seq", 0))
        if seq == self.light_seq:
            return
        self._set_light(int(cmd.get("level", 0)), cmd.get("channels"))
        self.light_seq = seq

    def _set_light(self, level: int, channels=None) -> None:
        fn = getattr(self.driver, "set_light", None)
        if not callable(fn):
            self.light_unsupported += 1
            return
        try:
            if fn(level, tuple(channels) if channels else None):
                self.light = int(level)
                self.lights += 1
        except Exception as e:                        # noqa: BLE001
            self.log(f"gimbal-server: set_light: {type(e).__name__}: {e}")

    def _rearm(self) -> None:
        if self.deadman:
            self.log("gimbal-server: commands are back, deadman cleared")
        self.deadman = False

    def _check_deadman(self, now: float) -> None:
        """Park after `deadman_s` of silence, ONCE per silent episode.

        Once, not every tick: parking is `set_target(confirm=True)` on the
        far side of a serial port and repeating it would turn a quiet link
        into a loop that never publishes, which is the exact failure the
        state channel exists to make visible.
        """
        if self.deadman or self._last_cmd_t is None:
            # Never commanded at all is not silence after a conversation, it
            # is a server that has not been spoken to yet. It is already
            # wherever the last run parked it, and parking a servo nobody has
            # asked for anything is a move an operator did not order.
            return
        if (now - self._last_cmd_t) < self.deadman_s:
            return
        self.deadman = True
        self.deadman_parks += 1
        # The lamp goes off with the client. A program that died with the
        # light on would otherwise leave it lit until someone noticed.
        if self.light:
            self._set_light(0)
        self.log(f"gimbal-server: NO COMMAND FOR {self.deadman_s:.1f} s - "
                 f"PARKING. The board holds its last target forever, so "
                 f"silence must not leave the camera latched.")
        try:
            self.parked = bool(self.driver.park())
        except Exception:                             # noqa: BLE001
            self.parked = False

    # -- what goes on the wire ----------------------------------------------

    def _publish(self, now: float) -> None:
        snap: Dict[str, Any] = {}
        counters: Dict[str, Any] = {}
        try:
            # ONE `snapshot()` CALL, which pumps the port and takes the
            # measurement. `SerialGimbal.snapshot` calls `read()` internally,
            # so this is also what applies the driver's own staleness rule:
            # a board that has gone quiet gives a null angle here and the
            # null is what travels, rather than this process deciding for
            # itself what counts as fresh.
            snap = dict(self.driver.snapshot())
            counters = dict(self.driver.counters())
        except Exception as e:                        # noqa: BLE001
            self.log(f"gimbal-server: snapshot: {type(e).__name__}: {e}")

        t_pub_ns = self._now_ns()
        t_g = snap.get("t_gimbal_ns")
        # THE SERVER'S OWN READ-TO-PUBLISH DELAY. Both stamps are the Pi's
        # CLOCK_REALTIME, so this subtraction is like for like and carries no
        # offset. It is the part of an angle's age that happens before the
        # wire, and without it the client could only measure the total and
        # could never say which half was slow.
        read_ms = (None if t_g is None
                   else round((t_pub_ns - int(t_g)) * 1e-6, 3))

        self.seq += 1
        state = {
            "v": GL.WIRE_VERSION,
            "seq": self.seq,
            "t_pi_ns": t_pub_ns,
            "port": getattr(self.driver, "port_name", "?"),
            # MEASURED, or null. Never zero for "no measurement" - null and
            # zero are different claims and camera_link.py:221 keeps them
            # apart all the way to the recorded session.
            "pan_left_deg": snap.get("pan_left_deg"),
            "tilt_down_deg": snap.get("tilt_down_deg"),
            "t_gimbal_ns": t_g,
            "read_ms": read_ms,
            # ACHIEVED rates, differenced ON THIS MACHINE where the samples
            # and the clock that timed them both live. CLAUDE.md 15.8 is what
            # differencing across an arrival gap costs.
            "pan_rate_dps": snap.get("pan_rate_dps", 0.0),
            "tilt_rate_dps": snap.get("tilt_rate_dps", 0.0),
            # COMMANDED, so the two can be differenced in the drive log.
            "target": snap.get("target"),
            "ack_seq": self._ack_seq,
            "ack_t_cmd_ns": self._ack_t_cmd_ns,
            "ack_wait_ms": (None if self._ack_wait_ms is None
                            else round(self._ack_wait_ms, 3)),
            "deadman": bool(self.deadman),
            "deadman_s": self.deadman_s,
            "deadman_parks": self.deadman_parks,
            "parked": self.parked,
            "park_seq": self.park_seq,
            "park_repeats": self.park_repeats,
            "park_deadline_s": self._park_deadline(),
            "light": self.light,
            "light_seq": self.light_seq,
            "feedback_period_s": self.feedback_period_s,
            "pub_period_s": self.pub_period_s,
            "stale_s": float(getattr(self.driver, "stale_s", 0.0)),
            "measured": bool(getattr(self.driver, "calibrated", False)),
            "counters": counters,
            "cmds": self.commands,
            "cmd_stale": self.stale_cmds,
            "cmd_malformed": self.malformed
            + int(getattr(self.link, "malformed", 0)),
            "cmd_period_ms": self._cmd_period_ms(),
            "banner": self._banner_lines(),
        }
        self.link.publish(state)

    def _park_deadline(self) -> Optional[float]:
        try:
            return round(float(self.driver.confirm_deadline_s(
                float(getattr(self.driver, "park_pan_deg", 0.0)),
                float(getattr(self.driver, "park_tilt_down_deg", 0.0)))), 3)
        except Exception:                             # noqa: BLE001
            return None

    def _cmd_period_ms(self) -> Optional[float]:
        """The OBSERVED command interval, and a warning rather than a tune.

        The deadman is a fixed number sized against the client this repo
        ships. A client that commands more slowly than a quarter of it is
        four missed periods from being parked mid-sweep, and the honest
        response is to SAY SO rather than to silently stretch the deadman to
        fit whatever turned up - CLAUDE.md 20.11, instrument first and tune
        second, applied before the mistake instead of after it.
        """
        med = GL._median(self._cmd_gaps)
        if med is None:
            return None
        if (med > self.deadman_s * GL.DEADMAN_WARN_FRAC
                and not self._warned_slow_client):
            self._warned_slow_client = True
            self.log(
                f"gimbal-server: the client is commanding every "
                f"{med * 1e3:.0f} ms against a {self.deadman_s:.1f} s "
                f"deadman. That is only "
                f"{self.deadman_s / max(med, 1e-9):.0f} missed commands from "
                f"a park mid-sweep; raise --deadman or find out why it is "
                f"slow.")
        return round(med * 1e3, 2)

    def _banner_lines(self) -> List[str]:
        """The BOARD's own banner, carried so the Jetson can print the truth.

        The limits, the signs and whether anything has ever been on a bench
        are properties of the board, which is on this machine. Sending them
        every frame costs about 300 bytes at 20 Hz - 0.008% of the 74 Mbps
        the same link carries in video - and it means the Jetson needs no
        configuration step and no startup ordering dependency, which is the
        same reasoning `camera_link.encode_frame` uses for putting the
        intrinsics on every frame.
        """
        try:
            return [str(x) for x in self.driver.banner()]
        except Exception:                             # noqa: BLE001
            return []

    # -- the process --------------------------------------------------------

    def run(self) -> None:
        """Loop until `stop()`. Parks and closes the port on the way out."""
        self._running = True
        now = self._clock()
        self._next_pub = now
        self._next_report = now + REPORT_S
        try:
            while self._running:
                self.tick()
                if self._clock() >= self._next_report:
                    self._next_report = self._clock() + REPORT_S
                    self.log(self.report())
        finally:
            self._shutdown()

    def stop(self) -> None:
        self._running = False

    def _shutdown(self) -> None:
        """PARK, then close the port. Never raises.

        `SerialGimbal.park` and `.close` both swallow everything already, so
        this only catches a different driver - and a shutdown path that
        raises is worse than one that fails (CLAUDE.md 16.12).
        """
        if self.light:
            self._set_light(0)
        try:
            self.parked = bool(self.driver.park())
        except Exception:                             # noqa: BLE001
            self.parked = False
        for fn in (getattr(self.driver, "close", None),
                   getattr(self.link, "close", None)):
            try:
                if callable(fn):
                    fn()
            except Exception:                         # noqa: BLE001
                pass

    def report(self) -> str:
        c: Dict[str, Any] = {}
        try:
            c = dict(self.driver.counters())
        except Exception:                             # noqa: BLE001
            pass
        pan, tilt = None, None
        try:
            pan, tilt, _ = self.driver.read()
        except Exception:                             # noqa: BLE001
            pass
        ang = ("no measurement" if pan is None
               else f"pan {pan:+.1f} tilt {tilt:+.1f} down")
        return (f"gimbal-server: {ang}; pub {self.seq} cmds {self.commands} "
                f"stale_cmds {self.stale_cmds} parks {self.parks} "
                f"park_repeats {self.park_repeats} "
                f"deadman {self.deadman_parks} light {self.light} | board frames "
                f"{c.get('frames', 0)} retries {c.get('retries', 0)} "
                f"failures {c.get('failures', 0)} errors {c.get('errors', 0)} "
                f"read_failures {c.get('read_failures', 0)} "
                f"clamped {c.get('clamped', 0)} pos_ok {c.get('pos_ok')}")


# --------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default="/dev/ttyAMA0",
                    help="serial port the pan-tilt board is wired to. On a "
                         "Pi 5 with the board on the GPIO header this is "
                         "/dev/ttyAMA0; a USB adapter gives /dev/ttyUSB0.")
    ap.add_argument("--baud", type=int, default=GD.BAUD)
    ap.add_argument("--bind", default=GL.DEFAULT_BIND,
                    help="where the STATE goes out. Commands come in on the "
                         "next port up, derived by gimbal_link."
                         "cmd_endpoint_for so both ends compute it the same "
                         "way and neither can be typed wrong alone.")
    ap.add_argument("--deadman", type=float, default=GL.DEADMAN_S,
                    help="seconds of command silence before the servo is "
                         "PARKED. The board holds its last target forever "
                         "with no timeout of its own, so this is the only "
                         "thing that lifts it when the Jetson goes away. "
                         "Zero disables it, which is a bench setting and not "
                         "a drive setting.")
    ap.add_argument("--probe", action="store_true",
                    help="open the board and print what it reports, without "
                         "binding a socket. Proves the UART and the wiring "
                         "before the network is involved at all.")
    ap.add_argument("--probe-s", type=float, default=10.0)
    a = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    try:
        drv = GD.SerialGimbal(a.port, a.baud)
    except Exception as exc:                          # noqa: BLE001
        # OPENING IS ALLOWED TO FAIL LOUDLY. An operator who started this
        # asked for a gimbal, so a port that is not there is a startup error
        # they must see - and unlike the Jetson's client there is nothing to
        # degrade to here, because serving no board is serving nothing.
        log(f"GIMBAL SERVER: {a.port} DID NOT OPEN: "
            f"{type(exc).__name__}: {exc}")
        log("               On a Pi 5 the GPIO UART needs `enable_uart=1` "
            "and the Bluetooth overlay disabled, and the user must be in "
            "the `dialout` group.")
        return 2
    for line in drv.banner():
        log(line)

    if a.probe:
        log(f"GIMBAL SERVER: probing {a.port} for {a.probe_s:.0f} s, no "
            f"socket bound. Ctrl-C to stop.")
        t_end = time.monotonic() + a.probe_s
        try:
            while time.monotonic() < t_end:
                pan, tilt, _t = drv.read()
                ang = ("no measurement" if pan is None
                       else f"pan {pan:+7.2f}  tilt {tilt:+7.2f} down")
                log(f"  {ang}   {drv.counters()}")
                time.sleep(drv.feedback_period_s)
        except KeyboardInterrupt:
            pass
        finally:
            drv.close()
        return 0

    try:
        link = GL.ZmqServerLink(a.bind)
    except Exception as exc:                          # noqa: BLE001
        log(f"GIMBAL SERVER: could not bind {a.bind}: "
            f"{type(exc).__name__}: {exc}")
        drv.close()
        return 2

    srv = GimbalServer(drv, link, deadman_s=a.deadman, log=log)
    log(f"GIMBAL SERVER: state on {link.endpoint}, commands on "
        f"{link.cmd_endpoint}, publishing at "
        f"{1.0 / srv.pub_period_s:.1f} Hz")
    if a.deadman > 0:
        log(f"               deadman PARKS the servo after "
            f"{a.deadman:.1f} s of silence. The board has no timeout of its "
            f"own, so this is what lifts a latched target.")
    else:
        log("               ** DEADMAN DISABLED. A servo left latched by a "
            "Jetson that goes away stays latched until someone cuts power.")
    log(f"               the Jetson end is: ./run_tank.sh --gimbal "
        f"tcp://<this-host>:{link.endpoint.rpartition(':')[2]}")

    def _sig(_signum, _frame):
        srv.stop()

    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(s, _sig)
        except Exception:                             # noqa: BLE001
            pass
    try:
        srv.run()
    except KeyboardInterrupt:
        pass
    log(srv.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
