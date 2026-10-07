"""gimbal_link.py - the gimbal on ANOTHER MACHINE, with the latency MEASURED.

    # on the Pi, where the board is actually wired
    ssh pi5-ts
    cd ~/Megatron
    python3 gimbal_server.py --port /dev/ttyAMA0 --bind tcp://*:5557

    # and on the Jetson, which has no serial link to that board at all
    cd /mnt/ssd/Megatron
    ./run_tank.sh --gimbal tcp://pi5-ts:5557

WHY THIS EXISTS. The pan-tilt board is wired to the Raspberry Pi's GPIO UART
(/dev/ttyAMA0) and the control node runs on the Jetson, which has ttyTHS1 and
ttyTHS2 and no USB serial adapter. `control_node_v3 --gimbal /dev/ttyUSB0`
takes a LOCAL port and there is no local port to give it. So the wire moves,
and nothing else does: `gimbal_server.py` opens the ONE driver this project
has (`gimbal_driver.SerialGimbal`) on the machine the board is attached to,
and `NetworkGimbal` below wears that driver's surface on the machine the
policy runs on.

-- WHAT IS ON THE FAR SIDE OF THE WIRE, AND WHAT IS NOT --------------------

The SERVER owns everything that touches the board: the protocol, the clamp,
the write-verify-retry, the read-back, the rate estimate. `NetworkGimbal`
re-implements none of it. In particular it does NOT clamp: `gimbal.clamp` and
the firmware window are applied by `SerialGimbal.set_target` on the Pi, which
is also what counts `clamped`, and a second clamp here would silently swallow
the out-of-range target before the counter that exists to name it ever saw
it.

THE STATE CHANNEL IS READ-ONLY BY CONSTRUCTION. State goes out on a PUB
socket and commands come in on a separate SUB socket, so a console, a bench
script or a second observer can watch the gimbal without being able to move
it. That is a property of the topology rather than of anyone's discipline,
which is the same argument REALSENSE_PLAN 16.1 makes for the Pi not being
able to drive the tank.

-- THE CLOCKS, WHICH IS THE HALF THAT HAS ALREADY COST THIS PROJECT TWICE --

CLAUDE.md 15.4 and 20.23 are the same bug: two clocks compared that were not
the same clock, in ONE process both times. There are two machines here, so
every subtraction below is labelled with the clocks under it and there is
exactly ONE that crosses:

    rtt_ms    t_now(Jetson realtime) - t_cmd_ns(Jetson realtime, echoed back
              VERBATIM by the server). ONE CLOCK. A true round trip through
              the socket, the server, the serial write and the publish, and
              it carries no clock offset at all because the server never
              touches the number, it only quotes it.

    read_ms   t_pi_publish - t_gimbal(both Pi realtime). ONE CLOCK. The
              server's own read-to-publish delay, which is the part of the
              angle's age that happens before the wire.

    link_ms   t_rx(Jetson realtime) - t_pi_ns(Pi realtime). TWO CLOCKS, and
              it therefore carries their offset as a BIAS. It is reported
              rather than corrected, exactly as `camera_link.Frame.
              link_latency_s` is, because a corrected number hides the
              disagreement it exists to reveal.

    age_ms    t_rx(Jetson realtime) - (t_gimbal + clock_offset_ns). TWO
              CLOCKS with the offset APPLIED, which is the only form the
              angle ring can use. This is the number that decides whether a
              camera frame can be matched to an angle.

`clock_offset_ns` is Jetson realtime minus Pi realtime, the SAME named term
`camera_client.CameraColourWorker._pose_for` uses and applied the same way
(local = pi + offset), so there is one cross-machine constant in the whole
node rather than two that can disagree. CLAUDE.md 27.6e measured it at about
15 ms over Wi-Fi before chrony and about 1 ms after; REALSENSE_PLAN 16.2 puts
the budget at about 4 ms. IT IS NOT ASSUMED HERE. A negative `link_ms` or a
negative `rtt_ms` is physically impossible, so it is NAMED the first time it
happens rather than being allowed to flow into arithmetic that quietly
produces nothing - which is precisely what a negative frame age did to the
camera on 2026-09-04 (CLAUDE.md 27.6d), where every frame was dropped as
`no_pose` while both machines worked perfectly.

-- WHY THE ANGLE RING IS THE REASON THE STAMP MATTERS ----------------------

`control_node_v3.GimbalWorker` pushes `read()`'s timestamp into a
`GimbalAngleRing` that the CAMERA thread matches shutter times against. Those
shutter times are CLOCK_REALTIME on whichever machine took the frame. So
`read()` here returns the measurement time IN THE CALLER'S REALTIME CLOCK,
converted once by `clock_offset_ns`, and never the Pi's raw stamp. Handing
back a Pi stamp would put the ring on one machine's clock and the frames on
another's, and the symptom would be every frame refused for want of a
bracketing angle - a fault that looks exactly like a dead gimbal.

-- NULL IS NOT ZERO, AND A STALE ANGLE IS WORSE THAN NONE ------------------

`read()` returns (None, None, None) when there is nothing fresh, the same
contract `gimbal_driver.SerialGimbal.read` and `pi_camera_node.NoGimbal` both
keep. There are now TWO independent ways to have nothing fresh and each end
judges only the half it can see:

    the SERVER judges the BOARD   it publishes a null angle when its own
                                  driver's staleness window has expired
    the CLIENT judges the LINK    no state frame inside `stale_s` and the
                                  angle is None whatever the last frame said

Neither can judge the other's half, and collapsing them into one number would
make "the board went quiet" and "the network went quiet" indistinguishable,
which is CLAUDE.md 26.1's failure exactly.

-- LIVENESS RIDES A CHANNEL THAT KEEPS TRANSMITTING ------------------------

CLAUDE.md 26.1: "a health flag that travels on the channel it reports the
health OF cannot report that channel stopping". So the server publishes a
state frame EVERY tick whether or not the board said anything new, with the
angle null when it did not. Silence on the state channel therefore means the
SERVER or the LINK is gone, and a stream of null angles means the BOARD is
gone. Two faults, two signatures.

-- WHAT HAS NOT BEEN TESTED -----------------------------------------------

NOTHING HERE HAS TOUCHED THE REAL BOARD, and no Pi and no Jetson were
involved in writing it. `tests/test_gimbal_link.py` exercises the codec, the
deadman, the staleness on both sides, the surface against `SerialGimbal`'s,
and - where pyzmq is importable - a REAL loopback over real sockets. What it
cannot exercise is a real UART, a real ST3215, or a real Wi-Fi link, so the
transport is proved and the SYSTEM is not. CLAUDE.md 27.6c is why the socket
test exists at all: `zmq.TCP_NODELAY` shipped in `camera_link` and passed 70
checks because none of them ever opened a socket. There is no TCP_NODELAY
anywhere in this file for the same reason - libzmq sets it itself on every
TCP connection it opens (`tcp.cpp: tune_tcp_socket`) and there is no such
socket option to set.
"""

from __future__ import annotations

import json
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

# The driver is imported for its CONSTANTS and its GimbalState, never for a
# port: `gimbal_driver` imports `serial` lazily inside `_open_serial`, so this
# costs nothing on a machine with no gimbal and no pyserial. Reusing its
# numbers is the point - a second staleness rule or a second feedback period
# living here is the drift this project keeps paying for.
import gimbal_driver as GD


class LinkError(ValueError):
    """A frame that cannot be trusted. Never raised for one that is merely
    old, only for one that is malformed or of an unknown version."""


# ===========================================================================
# THE WIRE
# ===========================================================================

# Bumped when the SHAPE or the meaning of a field changes, never for an added
# optional field. A consumer refuses a version it does not know rather than
# reading a frame the wrong way round, the same rule `camera_link.WIRE_VERSION`
# keeps and for the same reason: the wrong way round here is a camera angle
# from the wrong moment, and a colour is permanent.
WIRE_VERSION = 1

TOPIC_STATE = b"gimbal"
TOPIC_CMD = b"gimbalcmd"

# The two schemes ZeroMQ offers that this is ever asked for. `is_network` is
# what `control_node_v3 --gimbal` branches on, so anything NOT in this tuple
# is a serial port and takes the byte-identical old path.
NET_SCHEMES = ("tcp://", "ipc://", "inproc://")

# ONE endpoint names both sockets, and BOTH ENDS DERIVE THE SECOND WITH THE
# SAME FUNCTION so they cannot disagree about it. An operator types
# `--gimbal tcp://pi5-ts:5557` and the command channel is 5558; the server's
# `--bind tcp://*:5557` binds 5558 as well. A second flag on each side would
# be two chances to typo one number into a link that half works.
CMD_PORT_OFFSET = 1
CMD_SUFFIX = "-cmd"          # for ipc:// and inproc://, which have no port

# The default state port. `camera_link` owns 5556; 5557 sits beside it so the
# two links read as one family, and they are separate sockets on separate
# processes so nothing is shared but the number space.
DEFAULT_STATE_PORT = 5557
DEFAULT_BIND = f"tcp://*:{DEFAULT_STATE_PORT}"

# High water marks. `camera_link` uses 1 because an RGB-D frame is 300 kB and
# only the newest is ever wanted; THIS IS THE OPPOSITE CASE and the difference
# is deliberate. A state frame is about 600 bytes, and the client's ring wants
# a SEQUENCE of measurements to interpolate between - dropping the middle of
# one widens the gaps and makes `GimbalAngleRing.at` refuse camera frames it
# could have served. 16 frames is 0.8 s of backlog at the 20 Hz publish rate
# derived below, which covers `control_node_v3.GIMBAL_ERROR_BACKOFF_S` (0.2 s)
# four times over, at 10 kB of memory.
STATE_HWM = 16
# Commands are a REWRITTEN stream, so the newest is the only one that matters
# and a queue of stale targets delivered in a burst after a stall is strictly
# worse than a gap. 4 is enough to ride out a scheduling hiccup without
# becoming a replay buffer.
CMD_HWM = 4

# "light" (2026-10-05) sets the lamp on the gimbal, gimbal_driver.CMD_LED_CTRL.
# A server older than this refuses it as malformed, which the client can see:
# the state frame never carries the `light_seq` it is waiting for.
COMMAND_KINDS = ("target", "park", "light")

# Repeats of one light command, all under one sequence number. Three, not
# STOP_WRITES' five: a light that misses is retried by the caller's next
# periodic re-send two seconds later, where a missed park has no next time.
LIGHT_WRITES = 3

# The fields a state frame must carry to be worth reading. Checked on decode
# so a truncated or half-written frame is refused HERE, once, rather than
# surfacing as a None three call sites away.
STATE_REQUIRED = ("v", "seq", "t_pi_ns", "pan_left_deg", "tilt_down_deg",
                  "t_gimbal_ns", "pub_period_s", "counters")
CMD_REQUIRED = ("v", "seq", "t_cmd_ns", "kind")


def is_network(spec: Optional[str]) -> bool:
    """True when `--gimbal` names an ENDPOINT rather than a serial port."""
    return bool(spec) and str(spec).startswith(NET_SCHEMES)


def cmd_endpoint_for(state_endpoint: str) -> str:
    """The command endpoint that goes with a state endpoint. ONE definition.

    Both ends call this, so the server cannot bind 5558 while the client
    talks to 5559. A tcp endpoint gets its port incremented by
    `CMD_PORT_OFFSET`; ipc and inproc have no port and get a suffix.
    """
    s = str(state_endpoint)
    if s.startswith("tcp://"):
        head, sep, port = s.rpartition(":")
        if not sep or not port.isdigit():
            raise LinkError(
                f"{s!r} has no port, so the command endpoint cannot be "
                f"derived from it. Write it as tcp://host:{DEFAULT_STATE_PORT}")
        return f"{head}:{int(port) + CMD_PORT_OFFSET}"
    return s + CMD_SUFFIX


def encode_state(state: Dict[str, Any]) -> List[bytes]:
    """One state frame, ready for `send_multipart`. Topic then JSON."""
    return [TOPIC_STATE,
            json.dumps(state, separators=(",", ":")).encode()]


def decode_state(parts: Sequence[bytes]) -> Dict[str, Any]:
    d = _decode(parts, STATE_REQUIRED, "state")
    if not isinstance(d.get("counters"), dict):
        raise LinkError("state frame has no counters block")
    return d


def encode_command(cmd: Dict[str, Any]) -> List[bytes]:
    return [TOPIC_CMD, json.dumps(cmd, separators=(",", ":")).encode()]


def decode_command(parts: Sequence[bytes]) -> Dict[str, Any]:
    d = _decode(parts, CMD_REQUIRED, "command")
    if d.get("kind") not in COMMAND_KINDS:
        raise LinkError(f"unknown command kind {d.get('kind')!r}, this build "
                        f"speaks {COMMAND_KINDS}")
    return d


def _decode(parts: Sequence[bytes], required: Sequence[str],
            what: str) -> Dict[str, Any]:
    body = parts[-1] if parts else b""
    try:
        d = json.loads(body.decode())
    except Exception as e:                           # noqa: BLE001
        raise LinkError(f"{what} frame is not JSON: {e}") from e
    if not isinstance(d, dict):
        raise LinkError(f"{what} frame is not a JSON object")
    v = int(d.get("v", -1))
    if v != WIRE_VERSION:
        raise LinkError(f"{what} wire version {v}, this build speaks "
                        f"{WIRE_VERSION}")
    missing = [k for k in required if k not in d]
    if missing:
        raise LinkError(f"{what} frame is missing {missing}")
    return d


# ===========================================================================
# CADENCES, all derived from the board's own report rate
# ===========================================================================

# Publishes per feedback period. TWO, so every reported angle is published at
# least once and the heartbeat is finer than the measurement. This is the SAME
# quantity as `control_node_v3.GIMBAL_TICKS_PER_FEEDBACK` seen from the other
# end of the wire - the client rewrites its target twice per report and the
# server answers twice per report - and the two cannot be a shared import,
# because `control_node_v3` will not load on the Pi (torch) and this file must.
# `verify_fixlists` 31.2 pins them equal instead.
PUBLISH_PER_FEEDBACK = 2.0

# Floor on the publish period, and on the server's command service latency.
# One control period, the finest cadence anything on this robot acts at, and
# the same number and reason as `gimbal_driver.POLL_S` and
# `control_node_v3.GIMBAL_TICK_MIN_S`.
TICK_MIN_S = 0.02


def publish_period_s(feedback_period_s: float) -> float:
    """How often the server publishes, DERIVED from the board's report rate.

    At `gimbal_driver.DEFAULT_FEEDBACK_PERIOD_S` (0.1 s, the deliberately
    pessimistic placeholder until `measure_gimbal.py` phase A has measured
    one) that is 20 Hz, which at about 600 bytes a frame is 12 kB/s - 0.016%
    of the 74 Mbps the same link carries in video (pi5-jetson-link-plan
    section 3), so the rate is set by what is useful and not by what fits.
    """
    return max(TICK_MIN_S, float(feedback_period_s) / PUBLISH_PER_FEEDBACK)


# How long the CLIENT may hear nothing before it reports no angle at all.
# Three publish periods, the same `FEEDBACK_STALE_PERIODS` rule the driver
# applies to the board and IMPORTED from it rather than retyped, plus a
# margin for the wire.
#
# THE MARGIN IS SIZED AGAINST A MEASUREMENT, NOT A BELIEF. CLAUDE.md 17.6 is
# the record of what the other kind costs: the odom watchdog sat at 0.15 s
# against a stream whose p90 gap was 0.168 s and zeroed the wheels on 17.5%
# of one drive. CLAUDE.md 27.6e measured this exact link, Pi to Jetson over
# Wi-Fi with chrony running, at a median 11.3 ms of transit with outliers to
# 24 ms. 0.25 s is 10x the worst of those, so a healthy link cannot trip it,
# and the total window at the placeholder feedback rate is 0.4 s.
#
# Erring long is the safe direction here and it is worth saying why, because
# it is not obvious: a generous staleness window does NOT let an old angle
# colour anything. `GimbalWorker.max_gap_s` is two feedback periods and
# `GimbalAngleRing.at` refuses to interpolate across a wider gap than that,
# so the ring is what protects the colour. This window only decides whether
# `read()` returns a number at all, and a false "no angle" costs frames on a
# link that is working.
LINK_STALE_MARGIN_S = 0.25


def link_stale_s(pub_period_s: float) -> float:
    return GD.FEEDBACK_STALE_PERIODS * float(pub_period_s) + LINK_STALE_MARGIN_S


# How long the server may hear nothing before it PARKS. See
# `gimbal_server.GimbalServer` for the whole argument; the number is here
# because the client quotes it in its banner and the test pins one constant.
#
# DERIVATION. The client rewrites its target every `GimbalWorker.tick_s`,
# which is `feedback_period / 2` floored at 20 ms - 50 ms at the placeholder
# feedback rate. 2.0 s is therefore FORTY consecutive missed commands, and
# against the 24 ms worst transit measured in CLAUDE.md 27.6e it is 83x, so
# a Wi-Fi hiccup cannot fire it. That margin is the point rather than
# caution: a deadman that parks the camera mid-sweep a few times a minute is
# CLAUDE.md 16.12's false-alarm trap, and an operator who has watched it do
# that stops believing it the one time it means something.
#
# The other direction is cheap, which is why the number leans long. A gimbal
# left pointing is not a tank left driving - `gimbal_driver.stop` makes
# exactly that argument for not screaming CUT POWER at a gimbal - so two
# seconds of a camera holding an angle nobody is watching costs two seconds
# of colour on one wall.
DEADMAN_S = 2.0

# A ROUND TRIP LONGER THAN THIS IS NOT A NETWORK, IT IS A WRONG SUBTRACTION.
# Derived, not typed: the server parks the servo after `DEADMAN_S` of silence,
# so a command that took longer than that to complete a loop has already been
# overtaken by a park and cannot be a live measurement of anything. Doubling
# it leaves margin for a link that is merely awful.
#
# It exists because only the NEGATIVE impossibility was guarded. On the first
# real bring-up the opening sample read 94,062 ms and dragged the whole-run
# median to 142.6 ms against a true 20.9 - a 7x error in a number that feeds
# a training constant. CLAUDE.md 27.6d's rule, applied to the other end of
# the range: a quantity that can only be produced by a fault should be tested
# for its IMPOSSIBLE values, not just its implausible ones.
RTT_ABSURD_MS = 2.0 * DEADMAN_S * 1e3

# The server WARNS when the observed command period exceeds this fraction of
# the deadman, rather than silently stretching the deadman to fit. CLAUDE.md
# 20.11: instrument first, then tune. A quarter means a client must miss four
# of its own periods before the warning is even possible, so it cannot fire
# on a healthy fast client, and it fires long before the deadman would.
DEADMAN_WARN_FRAC = 0.25

# How long the CLIENT waits at construction for the first state frame. It is
# a STARTUP wait on the main thread, before the sweep thread exists and
# before anything is driving, and it buys two things: the server's MEASURED
# feedback period (so `GimbalWorker.tick_s` and `max_gap_s`, which are frozen
# at construction, are derived from the measurement rather than from the
# placeholder) and a LOUD answer to "is the Pi actually there". ZeroMQ's
# default reconnect interval is 100 ms, so 2.0 s is about 20 attempts.
HANDSHAKE_S = 2.0

# Added to the server's own park deadline to bound the client's park wait.
# Two round trips plus the slack the command channel can hold; at the 11.3 ms
# median transit of CLAUDE.md 27.6e this is 22x a round trip.
PARK_LINK_MARGIN_S = 0.5

# Round trips kept for the reported median. 64 samples at the 20 Hz publish
# rate is about 3 s of history, which is long enough for a median to mean
# something and short enough to follow a link that has just got worse.
RTT_WINDOW = 64

# Command arrival gaps the server keeps, for the same reason and at the same
# size.
CMD_GAP_WINDOW = 64


def _median(xs: Sequence[float]) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ===========================================================================
# THE SOCKETS, thin on purpose and injectable so the logic can be tested
# without one
# ===========================================================================

def _zmq():
    try:
        import zmq                                    # noqa: PLC0415
    except ImportError as e:                          # pragma: no cover
        raise LinkError("the gimbal link needs pyzmq: pip install pyzmq") from e
    return zmq


class ZmqServerLink:
    """PUB the state, SUB the commands. The server BINDS both.

    THE SERVER BINDS BOTH ON PURPOSE. It is the fixed thing - the board is
    bolted to the Pi and the Pi's address does not move - so a Jetson that
    reboots reconnects to it rather than the other way round, and a second
    read-only observer can attach to the state socket at any time.
    """

    def __init__(self, endpoint: str = DEFAULT_BIND,
                 cmd_endpoint: Optional[str] = None,
                 state_hwm: int = STATE_HWM, cmd_hwm: int = CMD_HWM):
        zmq = _zmq()
        self.endpoint = endpoint
        self.cmd_endpoint = (cmd_endpoint if cmd_endpoint
                             else cmd_endpoint_for(endpoint))
        self.ctx = zmq.Context.instance()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, int(state_hwm))
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub.bind(self.endpoint)
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.RCVHWM, int(cmd_hwm))
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, TOPIC_CMD)
        self.sub.bind(self.cmd_endpoint)
        self.published = 0
        self.malformed = 0

    def publish(self, state: Dict[str, Any]) -> bool:
        try:
            self.pub.send_multipart(encode_state(state))
        except Exception:                             # noqa: BLE001
            return False
        self.published += 1
        return True

    def drain(self, timeout_ms: int = 0) -> List[Dict[str, Any]]:
        """Every command waiting, oldest first. Blocks at most `timeout_ms`.

        The timeout is what lets the server serve a command the moment it
        arrives instead of on its next publish tick, which would add half a
        publish period of latency to every move for nothing.
        """
        zmq = _zmq()
        out: List[Dict[str, Any]] = []
        if timeout_ms > 0 and not self.sub.poll(timeout_ms, zmq.POLLIN):
            return out
        while True:
            try:
                parts = self.sub.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return out
            except Exception:                         # noqa: BLE001
                return out
            try:
                out.append(decode_command(parts))
            except LinkError:
                # One malformed command must not take the server down with
                # it, and it must not be silent either.
                self.malformed += 1

    def close(self) -> None:
        for s in (getattr(self, "pub", None), getattr(self, "sub", None)):
            try:
                s.close(0)
            except Exception:                         # noqa: BLE001
                pass


class ZmqClientLink:
    """SUB the state, PUB the commands. The client CONNECTS both.

    THE COMMAND SOCKET IS A PUB, AND THAT IS THE WHOLE OF REQUIREMENT D. A
    PUB never blocks its caller: with no peer or a full high water mark it
    DROPS, where a PUSH would queue and then block. `set_target` is called
    from the sweep thread twenty times a second and the design rule of that
    thread (CLAUDE.md 21.4, and 22.12 where moving the planner off the
    control thread took the loop from 30.1 Hz back to 51.2) is that nothing
    near the port may stall.

    Dropping is also the RIGHT semantics rather than a price paid for not
    blocking. CLAUDE.md 16.4: "the control node rewrites its command every
    20 ms, so a lost write self-heals before anyone notices". This is that
    rewriting caller, and a queue that replayed a burst of obsolete targets
    after a stall would drive the camera through a trajectory the policy
    asked for a second ago.
    """

    def __init__(self, endpoint: str, cmd_endpoint: Optional[str] = None,
                 state_hwm: int = STATE_HWM, cmd_hwm: int = CMD_HWM):
        zmq = _zmq()
        self.endpoint = endpoint
        self.cmd_endpoint = (cmd_endpoint if cmd_endpoint
                             else cmd_endpoint_for(endpoint))
        self.ctx = zmq.Context.instance()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.RCVHWM, int(state_hwm))
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, TOPIC_STATE)
        self.sub.connect(self.endpoint)
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, int(cmd_hwm))
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub.connect(self.cmd_endpoint)
        self.malformed = 0

    def send(self, cmd: Dict[str, Any]) -> bool:
        """Hand one command to the socket. NEVER BLOCKS, never raises."""
        zmq = _zmq()
        try:
            self.pub.send_multipart(encode_command(cmd), zmq.NOBLOCK)
            return True
        except Exception:                             # noqa: BLE001
            return False

    def drain(self, timeout_ms: int = 0) -> List[Dict[str, Any]]:
        zmq = _zmq()
        out: List[Dict[str, Any]] = []
        if timeout_ms > 0 and not self.sub.poll(timeout_ms, zmq.POLLIN):
            return out
        while True:
            try:
                parts = self.sub.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return out
            except Exception:                         # noqa: BLE001
                return out
            try:
                out.append(decode_state(parts))
            except LinkError:
                self.malformed += 1

    def close(self) -> None:
        for s in (getattr(self, "sub", None), getattr(self, "pub", None)):
            try:
                s.close(0)
            except Exception:                         # noqa: BLE001
                pass


# ===========================================================================
# THE CLIENT, which wears gimbal_driver.SerialGimbal's surface
# ===========================================================================

class NetworkGimbal:
    """A gimbal on another machine, shaped exactly like a local driver.

    `control_node_v3.GimbalWorker` needs no change to run against this. It
    touches `read`, `set_target`, `park`, `close`, `counters`, `banner`,
    `confirm_deadline_s`, `feedback_period_s`, `park_pan_deg`,
    `park_tilt_down_deg` and `port_name`, and every one of them means here
    what it means on `SerialGimbal`. `tests/test_gimbal_link.py` group 7
    INTROSPECTS both classes and compares rather than trusting this
    paragraph, because a hand-written list of a surface goes stale the way
    CLAUDE.md 18.1's checkpoint default did - silently, while still being a
    valid name.

    -- THE COUNTERS ARE THE SERVER'S, EXCEPT ONE, AND THE EXCEPTION IS
       DELIBERATE -----------------------------------------------------------

    `write_retries`, `write_failures`, `write_errors`, `read_failures` and
    `clamped` all ride the wire from the Pi, so the `gim` block in a drive
    log means the same thing on both paths and a log taken over the network
    is read exactly like a log taken over a USB cable. `stale_reads` is the
    CLIENT's own, because its question is "how often did the caller ask and
    get nothing", and that is a question about the caller and not about the
    board. The board's own quiet periods ride separately as `srv_stale`.

    -- NO LOCK, AND WHY THAT IS SAFE RATHER THAN LUCKY ---------------------

    Every mutating call comes from ONE thread: `GimbalWorker` runs `read`,
    `set_target` and `snapshot` on its sweep thread, and `park`/`close` from
    that same thread's `finally`. The main thread calls only `banner()` and
    `confirm_deadline_s()`, both of which read `self._state` once - and the
    pump REPLACES that dict rather than mutating one, so a reader sees the
    previous complete frame or the next complete frame and never a half
    built one. That is `GimbalWorker._snap`'s own discipline, copied.
    `gimbal_driver.SerialGimbal` is not internally synchronised either, and
    for the same reason.
    """

    def __init__(self, endpoint: str, *,
                 cmd_endpoint: Optional[str] = None,
                 link: Optional[Any] = None,
                 clock_offset_ns: int = 0,
                 handshake_s: float = HANDSHAKE_S,
                 clock: Callable[[], float] = time.monotonic,
                 now_ns: Callable[[], int] = time.time_ns,
                 sleep: Callable[[float], None] = time.sleep,
                 log: Optional[Callable[[str], None]] = None) -> None:
        self.endpoint = str(endpoint)
        # `GimbalWorker.banner()` prints `driver.port_name`, so it has to be
        # the thing an operator would type to reach this gimbal.
        self.port_name = self.endpoint
        self._clock = clock
        self._now_ns = now_ns
        self._sleep = sleep
        self.log = log or (lambda s: None)
        # THE ONE CROSS-MACHINE TERM, and it is the SAME named value
        # `camera_client` applies, in the same direction: local = pi + offset.
        self.clock_offset_ns = int(clock_offset_ns)

        self.link = (link if link is not None
                     else ZmqClientLink(self.endpoint, cmd_endpoint))

        # -- health, in the same shape MotorBridge and SerialGimbal use -----
        self.write_retries = 0      # the SERVER's: commands that needed a
        self.write_failures = 0     # second go, and ones never confirmed
        self.write_errors = 0       # the SERVER's: its port raised on write
        self.read_failures = 0      # the SERVER's: its port raised, or a bad
        self.clamped = 0            # line; and targets outside the limits
        self.stale_reads = 0        # OURS: read() calls with nothing to say
        self.verify_position = True

        # -- the link's own numbers, which have no local-driver equivalent --
        self.link_frames = 0        # state frames decoded
        self.link_dropped = 0       # gaps in the server's publish sequence
        self.link_sends = 0         # commands handed to the socket
        self.link_send_errors = 0   # ... that the socket would not take
        self.clock_skew = 0         # link_ms negative: TWO clocks disagree
        self.clock_backwards = 0    # rtt_ms negative: OUR clock stepped
        self.rtt_absurd = 0         # rtt_ms past RTT_ABSURD_MS: a stale stamp
        self.rtt_ms: Optional[float] = None
        self.link_ms: Optional[float] = None
        self.read_ms: Optional[float] = None
        self.age_ms: Optional[float] = None
        self._rtt: Deque[float] = deque(maxlen=RTT_WINDOW)
        self._warned_skew = False
        self._warned_backwards = False

        self._state: Optional[Dict[str, Any]] = None   # newest frame, whole
        self._t_rx: Optional[float] = None             # monotonic, arrival
        self._seq = 0                                  # our command counter
        self._ack_seen = -1
        self._park_seq: Optional[int] = None
        self._light_seq: Optional[int] = None
        self._target: Optional[Tuple[float, float]] = None
        self.notes: List[str] = []

        # -- placeholders until the first frame, then the SERVER's numbers --
        # `GimbalWorker` freezes `tick_s` and `max_gap_s` from
        # `feedback_period_s` at construction, so the handshake below exists
        # to make those derive from the board's MEASURED report rate rather
        # than from the placeholder. Without it a 12.5 Hz board would be
        # swept at the 10 Hz placeholder cadence forever with nothing saying
        # so.
        self.feedback_period_s = GD.DEFAULT_FEEDBACK_PERIOD_S
        self.pub_period_s = publish_period_s(self.feedback_period_s)
        self.stale_s = link_stale_s(self.pub_period_s)
        self.park_pan_deg = 0.0
        self.park_tilt_down_deg = 0.0
        self.calibrated = False
        self.handshake_ok = False
        self._server_banner: List[str] = []

        if handshake_s > 0:
            self._handshake(float(handshake_s))

    # -- startup ------------------------------------------------------------

    def _handshake(self, budget_s: float) -> None:
        """Wait, bounded, for the first state frame and adopt its numbers.

        NOT FATAL WHEN IT FAILS, and that is a decision rather than an
        oversight. A serial port that is not there is a startup error the
        operator must see and it kills the gimbal, because there is nothing
        to retry - the device file does not exist. A ZeroMQ endpoint is
        different: `connect` succeeds against nothing and RECONNECTS on its
        own every 100 ms, so a Pi that finishes booting five seconds later
        will start working with no restart. Refusing here would turn a
        recoverable ordering problem into a manual one.

        It is LOUD either way, which is CLAUDE.md 26's rule: silence must not
        look like working.
        """
        deadline = self._clock() + budget_s
        while self._clock() < deadline:
            self.pump()
            if self._state is not None:
                self.handshake_ok = True
                lm = ("-" if self.link_ms is None
                      else f"{self.link_ms:+.1f} ms")
                self.log(
                    f"GIMBAL    : link up, {self.endpoint} -> board "
                    f"{self._state.get('port', '?')}, feedback "
                    f"{1.0 / max(self.feedback_period_s, 1e-9):.1f} Hz, "
                    f"one-way {lm}")
                return
            self._sleep(TICK_MIN_S)
        self.notes.append("no state frame during the handshake window")
        self.log(
            f"GIMBAL    : NO STATE FRAME FROM {self.endpoint} in "
            f"{budget_s:.1f} s. The sweep will still run and every command "
            f"will still be sent,")
        self.log(
            "            and ZeroMQ reconnects by itself, so this recovers "
            "without a restart if the Pi is merely late. Until it does, the")
        self.log(
            "            angles ride as NULL - the drive is recorded as "
            "having had no gimbal, never as having had one at zero. Check "
            "gimbal_server.py is running on the Pi.")

    # -- the wire -----------------------------------------------------------

    def pump(self) -> int:
        """Drain the state socket. Returns frames decoded. Never raises.

        Only the NEWEST frame is kept, exactly as `SerialGimbal.pump` keeps
        only the newest parsed line: `read()` returns one measurement and
        `GimbalWorker` pushes one sample per tick, so holding the older ones
        would buy nothing and cost a queue. Every drained frame still
        contributes its latency numbers, because those are per frame.
        """
        try:
            frames = self.link.drain()
        except Exception:                             # noqa: BLE001
            return 0
        if not frames:
            return 0
        t_rx_ns = self._now_ns()
        t_rx = self._clock()
        for f in frames:
            self.link_frames += 1
            self._measure(f, t_rx_ns)
        newest = max(frames, key=lambda f: int(f.get("seq", 0)))
        prev = self._state
        if prev is not None:
            gap = int(newest.get("seq", 0)) - int(prev.get("seq", 0))
            if gap > len(frames):
                # The server's publish counter jumped further than the
                # frames we just took, so the wire dropped some. It is
                # counted rather than corrected: a gap in the angle history
                # is exactly what `GimbalAngleRing.at` refuses to interpolate
                # across, and it should refuse.
                self.link_dropped += gap - len(frames)
        # REPLACED, never mutated - see the class docstring on locking.
        self._state = newest
        self._t_rx = t_rx
        self._adopt(newest)
        return len(frames)

    def _measure(self, f: Dict[str, Any], t_rx_ns: int) -> None:
        """Every latency in the design, and the two that cannot be negative.

        See the module docstring for which clocks sit under each of these.
        """
        # ONE WAY, TWO CLOCKS. Carries the machines' offset as a bias, which
        # is why it is reported and not corrected.
        t_pi = f.get("t_pi_ns")
        if isinstance(t_pi, (int, float)):
            self.link_ms = (t_rx_ns - int(t_pi)) * 1e-6
            if self.link_ms < 0.0:
                self._name_skew(self.link_ms)

        # THE SERVER'S OWN READ-TO-PUBLISH DELAY. One clock, the Pi's.
        rd = f.get("read_ms")
        self.read_ms = float(rd) if isinstance(rd, (int, float)) else None

        # THE ANGLE'S AGE AS THIS MACHINE SEES IT. Two clocks with the offset
        # APPLIED, because this is the form the angle ring has to use.
        t_g = f.get("t_gimbal_ns")
        self.age_ms = ((t_rx_ns - (int(t_g) + self.clock_offset_ns)) * 1e-6
                       if isinstance(t_g, (int, float)) else None)

        # THE ROUND TRIP. ONE CLOCK, ours, because the server quotes our own
        # stamp back verbatim and never touches it. This is the number that
        # is immune to the offset, and it is the honest answer to "how long
        # does a command take to reach the servo and come back as a
        # measurement".
        ack = f.get("ack_seq")
        t_cmd = f.get("ack_t_cmd_ns")
        if (isinstance(ack, int) and ack > self._ack_seen
                and isinstance(t_cmd, (int, float))):
            self._ack_seen = ack
            rtt = (t_rx_ns - int(t_cmd)) * 1e-6
            self.rtt_ms = rtt
            if rtt < 0.0:
                self._name_backwards(rtt)
            elif rtt > RTT_ABSURD_MS:
                # AN IMPOSSIBLE VALUE IN THE OTHER DIRECTION, and it was only
                # the negative one that was guarded. Measured on the first
                # real link bring-up, 2026-09-08: the very first round trip
                # came back at 94,062 ms - 94 SECONDS - and went straight into
                # the median, where it dragged a whole-run p50 to 142.6 ms
                # against a true 20.9. The cause is a first echo matched
                # against a command stamp from before this client existed.
                #
                # A round trip cannot exceed the deadman that parks the servo,
                # so anything past that is not a slow network, it is a wrong
                # subtraction - the same class as the negative case above and
                # it gets the same treatment: NAMED and DROPPED, never
                # clamped, because a clamped absurd value still poisons a
                # percentile while looking plausible.
                self.rtt_absurd += 1
                if self.rtt_absurd == 1:
                    print(f"[gimbal-link] discarding an impossible round trip "
                          f"of {rtt:.0f} ms (over {RTT_ABSURD_MS:.0f}). A "
                          f"first echo matched against a stale command stamp "
                          f"looks like this. Later samples are unaffected.")
            else:
                self._rtt.append(rtt)

    def _name_skew(self, link_ms: float) -> None:
        """A frame that arrives BEFORE it was sent is a clock, not a network.

        CLAUDE.md 27.6d, on this exact pair of machines: the camera probe
        reported link latencies of -1.2 to -6.6 ms over Wi-Fi, which was the
        Jetson's realtime clock sitting behind the Pi's. Uncorrected there it
        was total and silent - every frame dropped as `no_pose` while both
        machines worked perfectly. Here it is smaller in effect and identical
        in shape: `age_ms` goes negative, the angle's stamp lands in the
        future, and `GimbalAngleRing.at` can never bracket a camera frame
        against it.

        Named ONCE. This runs per frame and a warning per frame at 20 Hz is a
        log nobody reads.
        """
        self.clock_skew += 1
        if self._warned_skew:
            return
        self._warned_skew = True
        self.log(f"GIMBAL    : state frames are arriving {-link_ms:.1f} ms "
                 f"BEFORE they were published, which is a CLOCK OFFSET "
                 f"between the Pi and this machine.")
        self.log(f"            Angles will be stamped in the future and no "
                 f"camera frame can be matched to them. Run chrony over the "
                 f"link, or pass")
        self.log(f"            --clock-offset-ms "
                 f"{self.clock_offset_ns / 1e6 + link_ms:.1f} as a stopgap. "
                 f"The budget is about 4 ms (REALSENSE_PLAN 16.2) and "
                 f"CLAUDE.md 27.6e measured 15 ms before chrony.")

    def _name_backwards(self, rtt_ms: float) -> None:
        """A NEGATIVE ROUND TRIP IS IMPOSSIBLE ON ONE CLOCK.

        `rtt` is `now - t_cmd` with both stamps taken from this machine's own
        realtime clock, so no offset between machines can make it negative.
        The only things that can are our clock stepping backwards under us
        (an NTP correction, which `time.time_ns` does not protect against) or
        a server quoting a stamp it invented. Either is worth a line, and
        neither is worth polluting the median with, so the sample is dropped
        rather than clamped.
        """
        self.clock_backwards += 1
        if self._warned_backwards:
            return
        self._warned_backwards = True
        self.log(f"GIMBAL    : a round trip came back {-rtt_ms:.1f} ms "
                 f"NEGATIVE. Both stamps are this machine's own realtime "
                 f"clock, so no Pi/Jetson offset can")
        self.log(f"            explain it: either this clock stepped "
                 f"backwards (an NTP correction under a running node) or the "
                 f"server is not quoting our stamp. The")
        self.log(f"            sample is DROPPED rather than clamped, so the "
                 f"reported round trip stays a measurement.")

    def _adopt(self, f: Dict[str, Any]) -> None:
        """Take the server's own numbers over the local placeholders."""
        p = f.get("feedback_period_s")
        if isinstance(p, (int, float)) and p > 0:
            self.feedback_period_s = float(p)
        pp = f.get("pub_period_s")
        if isinstance(pp, (int, float)) and pp > 0:
            self.pub_period_s = float(pp)
            self.stale_s = link_stale_s(self.pub_period_s)
        for key, attr in (("park_pan_deg", "park_pan_deg"),
                          ("park_tilt_down_deg", "park_tilt_down_deg")):
            v = f.get(key)
            if isinstance(v, (int, float)):
                setattr(self, attr, float(v))
        c = f.get("counters") or {}
        self.write_retries = int(c.get("retries", self.write_retries))
        self.write_failures = int(c.get("failures", self.write_failures))
        self.write_errors = int(c.get("errors", self.write_errors))
        self.read_failures = int(c.get("read_failures", self.read_failures))
        self.clamped = int(c.get("clamped", self.clamped))
        self.verify_position = bool(c.get("pos_ok", self.verify_position))
        self.calibrated = bool(f.get("measured", self.calibrated))
        b = f.get("banner")
        if isinstance(b, list):
            self._server_banner = [str(x) for x in b]

    # -- the driver surface -------------------------------------------------

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[int]]:
        """(pan_left_deg, tilt_down_deg, t_ns), or Nones. Never blocks.

        THE STAMP IS IN THIS MACHINE'S REALTIME CLOCK, converted from the
        Pi's by the one named `clock_offset_ns`. `GimbalWorker` pushes it
        straight into a `GimbalAngleRing` that the camera thread matches
        shutter times against, and those shutter times are realtime on
        whichever machine took the frame - so returning the Pi's raw stamp
        would put the ring on one clock and the frames on another.

        None means no fresh measurement and never zero, and there are two
        independent ways to get one. The SERVER nulls the angle when its own
        driver's staleness window has expired, which is the board going
        quiet; the check below is the LINK going quiet. Each end judges only
        what it can see.
        """
        self.pump()
        st = self._state
        if st is None or self._t_rx is None:
            self.stale_reads += 1
            return None, None, None
        if (self._clock() - self._t_rx) > self.stale_s:
            self.stale_reads += 1
            return None, None, None
        pan, tilt, t_g = (st.get("pan_left_deg"), st.get("tilt_down_deg"),
                          st.get("t_gimbal_ns"))
        if pan is None or tilt is None or t_g is None:
            self.stale_reads += 1
            return None, None, None
        return (float(pan), float(tilt),
                int(t_g) + self.clock_offset_ns)

    def set_target(self, pan_left_deg: float, tilt_down_deg: float, *,
                   confirm: bool = True, deadline_s: Optional[float] = None,
                   speed: float = 0.0, accel: float = 0.0) -> bool:
        """Send a target. RETURNS AS SOON AS THE SOCKET HAS IT.

        Returns whether the command was handed to the socket, which is the
        only thing that can be known without waiting - and waiting is exactly
        what this method may not do. `GimbalWorker` calls it from the sweep
        thread twenty times a second, and the rule that thread exists to obey
        (CLAUDE.md 21.4, 22.12) is that nothing anywhere near a port stalls
        the loop.

        NO CLAMP HAPPENS HERE. `gimbal.clamp` and the firmware window are
        applied by `SerialGimbal.set_target` on the Pi, which is also what
        counts `clamped`. Clamping here as well would swallow the
        out-of-range target before the counter that names it ever saw one,
        and would put a second copy of the limits on a machine that cannot
        see the board.

        `confirm` IS ACCEPTED AND IS NOT A WAIT, and the argument for that is
        `GimbalWorker`'s own. Confirming a trajectory is wrong even locally -
        the target has moved again before the last one is reached - and what
        replaces it is the same discriminator run continuously: the read-back
        is published every tick and differenced against the command, so a
        board that has stopped obeying shows up as a tracking error that does
        not close. `park()` is the discrete move, and it DOES confirm.
        """
        self._seq += 1
        self._target = (float(pan_left_deg), float(tilt_down_deg))
        ok = self._send({"v": WIRE_VERSION, "seq": self._seq,
                         "t_cmd_ns": self._now_ns(), "kind": "target",
                         "pan_left_deg": float(pan_left_deg),
                         "tilt_down_deg": float(tilt_down_deg),
                         "speed": float(speed), "accel": float(accel)})
        return ok

    def _send(self, cmd: Dict[str, Any]) -> bool:
        self.link_sends += 1
        try:
            ok = bool(self.link.send(cmd))
        except Exception:                             # noqa: BLE001
            ok = False
        if not ok:
            self.link_send_errors += 1
        return ok

    def park(self, confirm: bool = True) -> bool:
        """Go to the parked pose. THE ONE METHOD HERE THAT WAITS.

        Waiting is correct for this one and only this one: it is a discrete
        shutdown move, `SerialGimbal.park` blocks too, and `GimbalWorker`
        calls it from its own thread's `finally` and never from the control
        thread. The wait is bounded by the server's own confirm deadline plus
        one link margin, and it never raises, because a shutdown path that
        throws is worse than one that fails (CLAUDE.md 16.12).

        The command is written `STOP_WRITES` times back to back for the same
        reason `MotorBridge.stop()` is: on a shutdown path there is no next
        tick to correct a dropped one, and a PUB socket drops rather than
        queues by design.
        """
        try:
            self._seq += 1
            seq = self._seq
            self._park_seq = seq
            for _ in range(GD.STOP_WRITES):
                self._send({"v": WIRE_VERSION, "seq": seq,
                            "t_cmd_ns": self._now_ns(), "kind": "park"})
                self._sleep(GD.STOP_GAP_S)
            if not confirm:
                return True
            deadline = self._clock() + self.confirm_deadline_s(
                self.park_pan_deg, self.park_tilt_down_deg)
            while self._clock() < deadline:
                self.pump()
                st = self._state or {}
                if int(st.get("park_seq", -1)) == seq:
                    got = st.get("parked")
                    if got is not None:
                        return bool(got)
                self._sleep(TICK_MIN_S)
            return False
        except Exception:                             # noqa: BLE001
            return False

    def set_light(self, level: int, channels: Optional[Sequence[str]] = None
                  ) -> bool:
        """Ask the server to set the gimbal light, 0 (off) to 255. Never waits.

        Written `LIGHT_WRITES` times under ONE sequence number, because a PUB
        socket drops rather than queues and the server applies a sequence
        number once. Whether it landed is `light_state()`: the server quotes
        back the sequence it applied and the level it sent to the board.
        """
        try:
            lv = max(0, min(GD.LIGHT_MAX, int(round(float(level)))))
        except (TypeError, ValueError):
            return False
        self._seq += 1
        self._light_seq = self._seq
        cmd: Dict[str, Any] = {"v": WIRE_VERSION, "seq": self._seq,
                               "t_cmd_ns": self._now_ns(), "kind": "light",
                               "level": lv}
        if channels:
            cmd["channels"] = [str(c) for c in channels]
        ok = False
        for _ in range(LIGHT_WRITES):
            ok = self._send(cmd) or ok
        return ok

    def light_state(self) -> Tuple[Optional[int], bool]:
        """(level the SERVER last sent to the board, whether that was OUR
        newest request). (None, False) until a server that speaks `light`
        has answered."""
        self.pump()
        st = self._state or {}
        lv = st.get("light")
        seq = st.get("light_seq")
        mine = (self._light_seq is not None and seq is not None
                and int(seq) == int(self._light_seq))
        return (None if lv is None else int(lv)), bool(mine)

    def confirm_deadline_s(self, pan_left_deg: float = 0.0,
                           tilt_down_deg: float = 0.0) -> float:
        """How long an HONEST server may take to park, plus the wire.

        THE GEOMETRY LIVES ON THE SERVER and this deliberately does not
        recompute it. `SerialGimbal.confirm_deadline_s` needs the rates, the
        settle time, the retry budget AND the servo's current position, and
        a second copy of all four on a machine that cannot see the board is
        the drift this project has paid for repeatedly. The server publishes
        its own answer for the PARK pose every frame and this adds the link.

        The arguments are the park pose by construction: the only caller is
        `GimbalWorker._close_timeout`, which passes `driver.park_pan_deg` and
        `driver.park_tilt_down_deg`. They are accepted so the signature
        matches `SerialGimbal`'s and are not used, which is said here rather
        than left to be discovered.
        """
        st = self._state or {}
        base = st.get("park_deadline_s")
        if not isinstance(base, (int, float)) or base <= 0:
            # No frame yet, so there is no server answer to add to. Fall back
            # to the driver's own worst case: a full retry budget plus a
            # settle, which is what `SerialGimbal` charges when it has no
            # position either.
            base = (GD.CONTRACT_SETTLE_S
                    + GD.DEFAULT_REASSERT_S * GD.WRITE_ATTEMPTS)
        rtt = (self.rtt_ms or 0.0) * 1e-3
        return float(base) + 2.0 * rtt + PARK_LINK_MARGIN_S

    def stop(self, confirm: bool = True, deadline_s: float = 1.5) -> bool:
        """Halt where it is. Never raises.

        Expressed as a park rather than as its own command kind, because on
        the far side `SerialGimbal.close()` already calls `stop()` and the
        deadman already parks. What this adds over doing nothing is that the
        servo reaches a KNOWN pose before the link goes quiet rather than
        holding wherever the sweep left it for a deadman period.
        """
        return self.park(confirm=confirm)

    def close(self, timeout: Optional[float] = None) -> None:
        """Close the sockets. Never raises, and DOES NOT SAY GOODBYE.

        THE DEADMAN IS THE GUARANTEE AND A GOODBYE CANNOT BE. A node killed
        with SIGKILL, a Wi-Fi drop or a Jetson that loses power all leave the
        servo latched at its last target with no packet available to say so,
        so the server has to park on SILENCE and not on a message. Sending
        one here as well would work in exactly the cases that were never the
        problem, and would make the deadman look tested when it was not.

        `GimbalWorker._shutdown` calls `park()` and then this, so the ordinary
        path does reach a known pose; `timeout` is accepted for surface
        compatibility and there is nothing here that can take one - closing a
        ZeroMQ socket with LINGER 0 returns immediately.
        """
        try:
            self.link.close()
        except Exception:                             # noqa: BLE001
            pass

    def __enter__(self) -> "NetworkGimbal":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False

    # -- reporting ----------------------------------------------------------

    def link_stats(self) -> Dict[str, Any]:
        """The full link picture, for a banner, a probe or a test."""
        up = (self._t_rx is not None
              and (self._clock() - self._t_rx) <= self.stale_s)
        return {
            "up": bool(up),
            "endpoint": self.endpoint,
            "frames": self.link_frames,
            "dropped": self.link_dropped,
            "sends": self.link_sends,
            "send_errors": self.link_send_errors,
            "malformed": int(getattr(self.link, "malformed", 0)),
            "rtt_ms": None if self.rtt_ms is None else round(self.rtt_ms, 2),
            "rtt_p50_ms": (None if not self._rtt
                           else round(_median(self._rtt), 2)),
            "rtt_max_ms": None if not self._rtt else round(max(self._rtt), 2),
            "link_ms": None if self.link_ms is None else round(self.link_ms, 2),
            "read_ms": None if self.read_ms is None else round(self.read_ms, 2),
            "age_ms": None if self.age_ms is None else round(self.age_ms, 2),
            "offset_ms": round(self.clock_offset_ns / 1e6, 3),
            "clock_skew": self.clock_skew,
            "clock_backwards": self.clock_backwards,
            "stale_s": round(self.stale_s, 3),
            "srv_stale": int((self._state or {}).get("counters", {})
                             .get("stale", 0)),
            "deadman": bool((self._state or {}).get("deadman", False)),
        }

    def counters(self) -> Dict[str, Any]:
        """The drive-log payload, shaped like `SerialGimbal.counters`.

        The five board counters keep their exact meanings so a `gim` block is
        read the same way whichever path took it. `link` is additive:
        `GimbalWorker._build_snapshot` passes it through when it is present
        and `SerialGimbal` never provides one, so the serial path's log is
        byte-identical to what it was.

        THE PER-STEP COST IS NAMED, because this rides the drive log at 50 Hz
        and those logs already reach 778 MB for one session (CLAUDE.md 26.4).
        The `link` block below is five short fields, about 55 bytes a step,
        10 MB an hour on top of the existing block's 23. It carries only the
        numbers that are a SIGNAL - a round trip and an angle age change from
        step to step and are unrecoverable afterwards - while the cumulative
        counters live in `link_stats()`, the banner and the server's own
        periodic line, where they cost nothing per step.
        """
        c = {
            "retries": self.write_retries,
            "failures": self.write_failures,
            "errors": self.write_errors,
            "read_failures": self.read_failures,
            "clamped": self.clamped,
            "frames": int((self._state or {}).get("counters", {})
                          .get("frames", 0)),
            "positionless": int((self._state or {}).get("counters", {})
                                .get("positionless", 0)),
            "stale": self.stale_reads,
            "pos_ok": bool(self.verify_position),
        }
        s = self.link_stats()
        c["link"] = {"up": s["up"], "rtt": s["rtt_ms"], "age": s["age_ms"],
                     "n": s["frames"], "drop": (s["dropped"]
                                                + s["send_errors"]
                                                + s["malformed"])}
        return c

    def snapshot(self) -> Dict[str, Any]:
        """`SerialGimbal.snapshot`'s shape, plus the link.

        The RATES ARE THE SERVER'S. They are differenced on the Pi, where the
        samples and the clock that timed them both live, and never across the
        network: CLAUDE.md 15.8 is what dividing by an ARRIVAL gap costs - the
        safety layer turned 21 to 410 ms of scheduling jitter into 1.3 to
        2.0 m/s of imaginary speed and latched the estop 14 times across two
        drives.
        """
        pan, tilt, t_ns = self.read()
        st = self._state or {}
        return {"pan_left_deg": pan, "tilt_down_deg": tilt,
                "t_gimbal_ns": t_ns,
                "pan_rate_dps": (float(st.get("pan_rate_dps", 0.0))
                                 if pan is not None else 0.0),
                "tilt_rate_dps": (float(st.get("tilt_rate_dps", 0.0))
                                  if pan is not None else 0.0),
                "target": self._target, "measured": self.calibrated,
                "link": self.link_stats()}

    def state(self):
        """A `gimbal.GimbalState`, or None when there is no measurement.

        NONE RATHER THAN ZEROS, exactly as `SerialGimbal.state` does:
        `GimbalState(0, 0, 0, 0)` is a valid state meaning "centred and
        still", and handing it back for "the link is dead" is the
        null-versus-zero confusion camera_link.py:221 exists to prevent.
        """
        pan, tilt, _ = self.read()
        if pan is None:
            return None
        st = self._state or {}
        if GD.GimbalState is None:
            return self.snapshot()
        return GD.GimbalState(
            pan_deg=pan, tilt_deg=tilt,
            pan_rate_dps=float(st.get("pan_rate_dps", 0.0)),
            tilt_rate_dps=float(st.get("tilt_rate_dps", 0.0)))

    def banner(self) -> List[str]:
        """Startup lines, quoting the SERVER's own banner where there is one.

        The limits, the signs and the calibration state are properties of the
        board, which is on the other machine, so this does not restate them
        from a local copy - it prints what the server said. With no frame yet
        it says THAT instead, rather than printing a plausible default.
        """
        s = self.link_stats()
        rtt = "-" if s["rtt_ms"] is None else f"{s['rtt_ms']:.1f} ms"
        link = "-" if s["link_ms"] is None else f"{s['link_ms']:+.1f} ms"
        out = [
            f"  gimbal: NETWORK {self.endpoint} (commands "
            f"{cmd_endpoint_for(self.endpoint)}), deadman parks the servo "
            f"after {DEADMAN_S:.1f} s of silence",
            f"          round trip {rtt}, one-way {link}, clock offset "
            f"{s['offset_ms']:+.3f} ms; the round trip is ONE clock and the "
            f"one-way is TWO, so only the second can go negative",
        ]
        if not self.handshake_ok and not s["up"]:
            out.append(
                "          ** NO STATE FRAME YET. The board's limits below "
                "are unknown to this machine and the angles ride as NULL.")
        out.extend(f"        {ln.strip()}" for ln in self._server_banner)
        return out


def open_gimbal(spec: Optional[str], **kw):
    """`None` gives no gimbal, an endpoint gives a `NetworkGimbal`.

    Mirrors `gimbal_driver.open_gimbal` so the two are interchangeable at the
    call site, and REFUSES a serial port rather than guessing - the caller
    that branches on `is_network` is the one that knows which it wanted.
    """
    if not spec:
        return None
    if not is_network(spec):
        raise LinkError(
            f"{spec!r} is not a network endpoint. Use "
            f"gimbal_driver.open_gimbal for a serial port, or write this as "
            f"tcp://host:{DEFAULT_STATE_PORT}")
    return NetworkGimbal(spec, **kw)
