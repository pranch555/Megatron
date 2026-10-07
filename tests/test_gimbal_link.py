"""gimbal_link and gimbal_server: the gimbal on ANOTHER MACHINE.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_gimbal_link.py

WHAT IS BEING TESTED, AND WHAT CANNOT BE. The board is wired to the Pi's GPIO
UART and the policy runs on the Jetson, so the whole point of these two files
is a wire between them. Nothing here has touched a real UART, a real ST3215 or
a real Wi-Fi link: the SERVER end drives `gimbal_driver.SerialGimbal` against
the same simulated Waveshare board `tests/test_gimbal_driver.py` built - which
parses the JSON, applies `gimbal_module.h`'s own clamps and moves a servo at a
rate - and the CLIENT end is the real `NetworkGimbal`.

TIME IS SIMULATED for everything except group 10. The board advances only when
the bench clock is advanced, so every latency and every deadman assertion here
is EXACT and none of them is slow. That matters more than usual: a round trip
measured against wall time on a loaded test runner is a number nobody can
assert on, and a deadman test that really waited two seconds would be skipped
by the person waiting for it.

GROUP 10 IS THE ONLY ONE THAT OPENS A SOCKET, and it SKIPS LOUDLY without
pyzmq rather than passing quietly. CLAUDE.md 27.6c is the entire reason:

    "a lazy import keeps a module loadable on a machine that cannot exercise
     it, and then the tests report green about a path they never entered."

`zmq.TCP_NODELAY` - a socket option that does not exist - shipped in
`camera_link` and passed 70 checks, because pyzmq was absent and no test had
ever opened a socket. The codec was exhaustively tested and the transport was
not tested at all.

EVERY GATE IS TESTED IN BOTH DIRECTIONS. CLAUDE.md 16.12: "a safety check that
false-alarms is worse than no check, because people learn to ignore it." So a
dead link must report no angle AND a live one must report the angle; a silent
client must be parked AND a talking one must not be.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import gimbal_driver as GD                                    # noqa: E402
import gimbal_link as GL                                      # noqa: E402
import gimbal_server as GS                                    # noqa: E402
from test_gimbal_driver import Bench, approx                  # noqa: E402

try:
    import control_node_v3 as CN                              # noqa: E402
except Exception as _e:                                       # noqa: BLE001
    CN = None
    CN_WHY = f"{type(_e).__name__}: {_e}"


# ===========================================================================
# an in-process stand-in for the two sockets
# ===========================================================================

class Loop:
    """Two queues shaped like the ZeroMQ pair, so the LOGIC can be tested
    with the clock stopped.

    It is deliberately not a mock of what these modules expect: it carries the
    same ENCODED BYTES the sockets would, through the same `encode_state` /
    `decode_state` pair, so a wire-format mistake fails here as well as in
    group 10. What it does not model is the transport, which is exactly why
    group 10 exists.

    `cut` drops traffic in BOTH directions, which is what a Wi-Fi drop or a
    dead server does - not a clean error either end can see.
    """

    def __init__(self) -> None:
        self.to_client: list = []
        self.to_server: list = []
        self.cut = False
        self.dropped = 0

    class _Server:
        def __init__(self, loop): self.loop, self.malformed = loop, 0

        def publish(self, state):
            if self.loop.cut:
                self.loop.dropped += 1
                return False
            self.loop.to_client.append(GL.encode_state(state))
            return True

        def drain(self, timeout_ms=0):
            out, self.loop.to_server = self.loop.to_server, []
            got = []
            for parts in out:
                try:
                    got.append(GL.decode_command(parts))
                except GL.LinkError:
                    self.malformed += 1
            return got

        def close(self): pass

    class _Client:
        def __init__(self, loop): self.loop, self.malformed = loop, 0

        def send(self, cmd):
            if self.loop.cut:
                self.loop.dropped += 1
                # A PUB socket with no reachable peer DROPS and reports
                # success, which is what makes it non-blocking. Modelling it
                # as a failure would let the client notice a dead link through
                # a channel that cannot see one.
                return True
            self.loop.to_server.append(GL.encode_command(cmd))
            return True

        def drain(self, timeout_ms=0):
            out, self.loop.to_client = self.loop.to_client, []
            got = []
            for parts in out:
                try:
                    got.append(GL.decode_state(parts))
                except GL.LinkError:
                    self.malformed += 1
            return got

        def close(self): pass

    @property
    def server(self): return Loop._Server(self)

    @property
    def client(self): return Loop._Client(self)


class Rig:
    """A server, a client and one simulated board, on one simulated clock."""

    def __init__(self, *, offset_ns: int = 0, clock_offset_ns: int = 0,
                 deadman_s: float = GL.DEADMAN_S,
                 handshake_s: float = 0.0, **board_kw) -> None:
        self.bench = Bench(**board_kw)
        self.loop = Loop()
        self.srv_link = self.loop.server
        self.cli_link = self.loop.client
        self.drv = self.bench.gimbal()
        self.log_srv: list = []
        self.log_cli: list = []
        self.srv = GS.GimbalServer(self.drv, self.srv_link,
                                   deadman_s=deadman_s,
                                   clock=self.bench.now,
                                   now_ns=self.bench.now_ns,
                                   log=self.log_srv.append)
        # The CLIENT's clock is its own machine's. `offset_ns` is what a
        # Jetson whose realtime clock sits behind the Pi's looks like, which
        # is the 15 ms CLAUDE.md 27.6e measured before chrony.
        # `offset_ns` moves the CLIENT's own clock, which is the fault.
        # `clock_offset_ns` is the CORRECTION for it, and they are separate
        # arguments on purpose: a test that moved both together could not
        # tell a correction that works from one that is never applied.
        self.cli = GL.NetworkGimbal(
            "inproc://test", link=self.cli_link,
            clock=self.bench.now,
            now_ns=lambda: self.bench.now_ns() + offset_ns,
            clock_offset_ns=clock_offset_ns,
            sleep=self.bench.sleep, handshake_s=handshake_s,
            log=self.log_cli.append)

    def step(self, dt: float = 0.05, *, command=None) -> None:
        """One round: the client commands, time passes, the server serves and
        publishes, time passes, the client receives."""
        if command is not None:
            self.cli.set_target(*command, confirm=False)
        self.bench.sleep(dt * 0.5)
        self.srv.tick(timeout_ms=0)
        self.bench.sleep(dt * 0.5)
        self.cli.pump()

    def settle(self, n: int = 20, dt: float = 0.05, command=(0.0, 0.0)):
        for _ in range(n):
            self.step(dt, command=command)


def main() -> int:                                            # noqa: C901
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{len(results)}] {name}")
        if detail:
            print(f"    {detail}")
        print(f"    {'PASS' if ok else 'FAIL'}")

    # -- 1. the wire, and the ONE derivation of the second endpoint ---------
    check("one endpoint names both sockets, and both ends derive the second "
          "with the same function",
          (GL.cmd_endpoint_for("tcp://*:5557") == "tcp://*:5558"
           and GL.cmd_endpoint_for("tcp://pi5-ts:5557") == "tcp://pi5-ts:5558"
           and GL.cmd_endpoint_for("tcp://[::1]:5557") == "tcp://[::1]:5558"
           and GL.cmd_endpoint_for("inproc://g") == "inproc://g-cmd"),
          "a second flag on each side would be two chances to typo one number "
          "into a link that half works")
    _refused = ""
    try:
        GL.cmd_endpoint_for("tcp://pi5-ts")
    except GL.LinkError as e:
        _refused = str(e)
    check("an endpoint with no port is REFUSED rather than guessed at",
          "no port" in _refused, _refused)

    check("--gimbal tells a port from an endpoint, and a serial path is not "
          "a network one",
          (GL.is_network("tcp://pi5-ts:5557") and GL.is_network("ipc:///t")
           and not GL.is_network("/dev/ttyAMA0")
           and not GL.is_network("/dev/ttyUSB0") and not GL.is_network("")),
          "this is the predicate control_node_v3.build_gimbal_worker branches "
          "on, so a wrong answer either sends a serial port to ZeroMQ or a "
          "hostname to pyserial")

    _st = {"v": GL.WIRE_VERSION, "seq": 3, "t_pi_ns": 7, "pan_left_deg": 1.5,
           "tilt_down_deg": -2.5, "t_gimbal_ns": 5, "pub_period_s": 0.05,
           "counters": {"frames": 1}}
    check("a state frame survives the codec, and a topic rides in front of it",
          (GL.decode_state(GL.encode_state(_st)) == _st
           and GL.encode_state(_st)[0] == GL.TOPIC_STATE),
          f"{GL.TOPIC_STATE!r} then JSON")
    _cmd = {"v": GL.WIRE_VERSION, "seq": 1, "t_cmd_ns": 9, "kind": "target",
            "pan_left_deg": 10.0, "tilt_down_deg": 5.0}
    check("and so does a command, on its OWN topic - the state channel is "
          "read-only by construction",
          (GL.decode_command(GL.encode_command(_cmd)) == _cmd
           and GL.encode_command(_cmd)[0] == GL.TOPIC_CMD
           and GL.TOPIC_CMD != GL.TOPIC_STATE),
          "a console or a bench script can watch the gimbal on the state "
          "socket without being able to move it. That is a property of the "
          "topology and not of anyone's discipline")

    _bad = []
    for _parts, _why in (
            ([GL.TOPIC_STATE, b'{"v":2,"seq":1}'], "wrong version"),
            ([GL.TOPIC_STATE, b'not json'], "not JSON"),
            ([GL.TOPIC_STATE, b'{"v":1,"seq":1}'], "missing fields"),
            ([GL.TOPIC_STATE, json.dumps(
                dict(_st, counters=None)).encode()], "no counters block")):
        try:
            GL.decode_state(_parts)
            _bad.append(_why)
        except GL.LinkError:
            pass
    try:
        GL.decode_command([GL.TOPIC_CMD, json.dumps(
            dict(_cmd, kind="drive")).encode()])
        _bad.append("unknown command kind")
    except GL.LinkError:
        pass
    check("a frame that cannot be trusted is REFUSED at the wire, including a "
          "command kind this build does not speak",
          not _bad,
          "accepted anyway: " + ", ".join(_bad) if _bad else
          "wrong version, not JSON, missing fields, no counters, and a "
          "'drive' command - which a gimbal must never be asked for")

    # -- 2. A TARGET REACHES THE SERVO AND THE READ-BACK COMES HOME --------
    rig = Rig(rate_dps=180.0)
    rig.settle(4)
    check("the client's target reaches the BOARD, converted into firmware "
          "space by the driver on the far side",
          any(int(m.get("T", 0)) == GD.CMD_GIMBAL_CTRL_SIMPLE
              for m in rig.bench.board.commands),
          f"{sum(1 for m in rig.bench.board.commands if int(m.get('T', 0)) == GD.CMD_GIMBAL_CTRL_SIMPLE)} "
          f"gimbal commands parsed by the simulated firmware")

    rig.settle(30, command=(20.0, 10.0))
    pan, tilt, t_ns = rig.cli.read()
    check("and the SERVO'S OWN REPORTED POSITION comes home, not the angle "
          "that was commanded",
          (approx(pan, 20.0, 0.5) and approx(tilt, 10.0, 0.5)
           and t_ns is not None),
          f"commanded pan +20.0 tilt +10.0 down, read back "
          f"{pan:+.2f} / {tilt:+.2f}. REALSENSE_PLAN 2.1: a commanded angle "
          f"is not an angle, and CLAUDE.md 17.3 is the four months this "
          f"project spent with a modelled measurement")

    # The read-back must actually LAG a fast move, or it is being echoed
    # rather than measured. A servo at 180 deg/s cannot cross 90 degrees in
    # one 50 ms round.
    rig.step(0.05, command=(-70.0, 0.0))
    mid_pan, _mt, _mn = rig.cli.read()
    check("a read-back that TRACKS is a measurement; one that jumps would be "
          "the command echoed back",
          mid_pan is not None and mid_pan > -70.0 + 10.0,
          f"one 50 ms round after a 90 degree command the servo reports "
          f"{mid_pan:+.2f}, not -70.00")

    check("the measurement's stamp is in THIS machine's realtime clock, "
          "converted once by clock_offset_ns",
          t_ns is not None and abs(t_ns - rig.bench.now_ns()) < 1e9,
          "GimbalWorker pushes this straight into a GimbalAngleRing that the "
          "camera thread matches SHUTTER times against, and those are "
          "realtime on whichever machine took the frame. Returning the Pi's "
          "raw stamp would put the ring on one clock and the frames on "
          "another")

    _off = 250_000_000                       # 0.25 s, absurd but unambiguous
    rig2 = Rig(clock_offset_ns=_off, rate_dps=180.0)
    rig2.settle(20, command=(5.0, 0.0))
    _, _, t_off = rig2.cli.read()
    pi_stamp = rig2.cli._state["t_gimbal_ns"]
    check("and clock_offset_ns is APPLIED rather than ignored: the stamp is "
          "the Pi's plus exactly the offset",
          t_off is not None and (t_off - pi_stamp) == _off,
          f"the board reported at {pi_stamp}, which reaches the ring as "
          f"{t_off}: local = pi + offset, the same direction and the same "
          f"named term camera_client._pose_for applies. Offset "
          f"{_off / 1e6:.0f} ms")

    # -- 3. A DEAD LINK REPORTS NO ANGLE, AND A LIVE ONE REPORTS THE ANGLE --
    #
    # CLAUDE.md 16.12, both directions. A gate that only ever refuses is not a
    # gate, it is an outage.
    rig3 = Rig(rate_dps=180.0)
    rig3.settle(20, command=(15.0, 5.0))
    live = rig3.cli.read()
    stale_before = rig3.cli.stale_reads
    rig3.loop.cut = True
    for _ in range(int(rig3.cli.stale_s / 0.05) + 4):
        rig3.step(0.05, command=(15.0, 5.0))
    dead = rig3.cli.read()
    check("a link that has gone quiet reports NO ANGLE, never the last one",
          (live[0] is not None and dead == (None, None, None)
           and rig3.cli.stale_reads > stale_before),
          f"live {live[0]:+.2f} deg, then {rig3.cli.stale_s:.2f} s of "
          f"silence -> {dead}. A stale angle is a confident lie and None is "
          f"honest; GimbalWorker then counts `no_read` and falls back exactly "
          f"as it does for a dead serial port")
    check("and the OBEDIENT case still passes, or the check is an outage "
          "rather than a gate",
          live[0] is not None and stale_before == 0,
          f"{stale_before} stale reads across 20 healthy rounds")

    rig3.loop.cut = False
    for _ in range(6):
        rig3.step(0.05, command=(15.0, 5.0))
    check("and it RECOVERS on its own when the link comes back, because "
          "ZeroMQ reconnects and nothing here latches",
          rig3.cli.read()[0] is not None,
          "a latched link failure would need a restart to clear, which is "
          "the CLAUDE.md 15.8 estop trap wearing a different hat")

    # A board that has gone quiet is a DIFFERENT fault from a link that has,
    # and the two must not collapse into one number (CLAUDE.md 26.1).
    # `fixable_module=False` is what keeps it quiet: SerialGimbal re-asserts
    # the module type once on the first positionless frame (which is the
    # right behaviour and is tested in test_gimbal_driver), so a board that
    # would accept it starts reporting again immediately.
    rig4 = Rig(rate_dps=180.0, fixable_module=False)
    rig4.settle(10, command=(0.0, 0.0))
    rig4.bench.board.module_type = 0      # the board stops reporting angles
    for _ in range(int(rig4.drv.stale_s / 0.05) + 6):
        rig4.step(0.05, command=(0.0, 0.0))
    _frames_seen = rig4.cli.link_frames
    _null = rig4.cli.read()
    for _ in range(4):
        rig4.step(0.05, command=(0.0, 0.0))
    check("a BOARD that goes quiet and a LINK that goes quiet are different "
          "faults with different signatures",
          (_null == (None, None, None)
           and rig4.cli.link_frames > _frames_seen
           and rig4.cli.link_stats()["up"] is True),
          "state frames keep arriving with a NULL angle, so the link reads "
          "UP and the angle reads absent. Silence on the state channel means "
          "the server or the wire; null angles mean the board. CLAUDE.md "
          "26.1: a health flag that travels on the channel it reports the "
          "health OF cannot report that channel stopping")

    # -- 4. THE DEADMAN, BOTH DIRECTIONS -----------------------------------
    rig5 = Rig(rate_dps=180.0, deadman_s=2.0)
    rig5.settle(20, command=(40.0, 20.0))
    moved = rig5.cli.read()
    n_ticks = int(3.0 / 0.05)
    for _ in range(n_ticks):
        rig5.step(0.05)                         # no command: silence
    for _ in range(20):                         # let the park slew finish
        rig5.step(0.05)
    parked = rig5.cli.read()
    check("a server that stops hearing commands PARKS the servo - the board "
          "holds its last target forever and nothing else lifts it",
          (rig5.srv.deadman_parks == 1 and rig5.srv.deadman is True
           and moved[0] is not None and abs(moved[0] - 40.0) < 1.0
           and parked[0] is not None
           and abs(parked[0] - rig5.drv.park_pan_deg) < 1.0),
          f"pointed at {moved[0]:+.1f} deg, then "
          f"{rig5.srv.deadman_s:.1f} s of silence -> "
          f"{parked[0]:+.1f} deg (park is "
          f"{rig5.drv.park_pan_deg:+.1f}). CLAUDE.md 16.12: the board's "
          f"controller has no timeout of its own")
    check("it fires ONCE per silent episode, not once per tick",
          rig5.srv.deadman_parks == 1,
          f"{rig5.srv.deadman_parks} parks over {n_ticks + 20} silent ticks. "
          f"Parking is a confirmed move on the far side of a serial port; "
          f"repeating it would stop the state channel, which is the one thing "
          f"that must keep transmitting")

    rig5.step(0.05, command=(10.0, 0.0))
    check("and a command RE-ARMS it",
          rig5.srv.deadman is False,
          "otherwise the first hiccup of a drive would leave the camera "
          "parked for the rest of it")

    rig6 = Rig(rate_dps=180.0, deadman_s=2.0)
    rig6.settle(int(6.0 / 0.05), command=(35.0, 0.0))
    check("A CLIENT THAT KEEPS TALKING IS NEVER PARKED, over three whole "
          "deadman periods",
          (rig6.srv.deadman_parks == 0 and rig6.srv.deadman is False
           and abs(rig6.cli.read()[0] - 35.0) < 1.0),
          f"6.0 s of commands at 20 Hz, {rig6.srv.deadman_parks} deadman "
          f"parks, still pointing at {rig6.cli.read()[0]:+.1f} deg. "
          f"CLAUDE.md 16.12: a check that false-alarms is worse than no "
          f"check, because people learn to ignore it")

    # A REPEATED PARK IS SERVED ONCE, and this check exists because running
    # it found the bug that reading it did not. Two processes over a real TCP
    # socket, 2026-09-08: the client writes the same park STOP_WRITES times so
    # that one survives a dropped datagram (MotorBridge's discipline, and on a
    # PUB socket it is the only thing there is), the server ran five
    # CONFIRMING moves back to back at up to 1.4 s each, and the client timed
    # out and reported the park FAILED on a board that obeyed the first one
    # perfectly. CLAUDE.md 16.12: a shutdown check that cries wolf teaches an
    # operator to ignore the one time it means something.
    rigP = Rig(rate_dps=180.0, deadman_s=5.0)
    rigP.settle(20, command=(40.0, 15.0))
    away = rigP.cli.read()
    # The client's park() waits, so the server has to keep running inside
    # that wait. Nothing about this is special to the test: on the robot the
    # two are separate processes and both are always running.
    rigP.cli._sleep = lambda dt: (rigP.bench.sleep(dt),
                                  rigP.srv.tick(timeout_ms=0))
    ok_park = rigP.cli.park()
    home = rigP.cli.read()
    check("a PARK crosses the wire, is served ONCE however many times it is "
          "repeated, and its result comes back",
          (ok_park is True and rigP.srv.parks == 1
           and rigP.srv.park_repeats == GD.STOP_WRITES - 1
           and away[0] is not None and abs(away[0] - 40.0) < 1.0
           and home[0] is not None
           and abs(home[0] - rigP.drv.park_pan_deg) < 1.0),
          f"{GD.STOP_WRITES} park datagrams -> {rigP.srv.parks} park, "
          f"{rigP.srv.park_repeats} repeats recognised; the servo went "
          f"{away[0]:+.1f} -> {home[0]:+.1f} deg and park() returned "
          f"{ok_park}. The repeats exist so ONE arrives, not so the servo "
          f"parks five times, and SerialGimbal.park already repeats and "
          f"confirms internally")

    rig7 = Rig(rate_dps=180.0, deadman_s=2.0)
    for _ in range(int(5.0 / 0.05)):
        rig7.step(0.05)
    check("a server nobody has EVER commanded does not park either - that is "
          "not silence after a conversation",
          rig7.srv.deadman_parks == 0,
          "it is already wherever the last run left it, and parking a servo "
          "nobody has asked for anything is a move the operator did not order")

    # -- 5. THE LATENCY IS MEASURED, AND AN IMPOSSIBLE ONE IS NAMED --------
    rig8 = Rig(rate_dps=180.0)
    rig8.settle(20, command=(0.0, 0.0))
    s8 = rig8.cli.link_stats()
    check("a ROUND TRIP is measured through the socket, the server, the "
          "serial write and the publish",
          (s8["rtt_ms"] is not None and s8["rtt_ms"] > 0.0
           and approx(s8["rtt_ms"], 50.0, 5.0)),
          f"{s8['rtt_ms']:.1f} ms against a simulated 50 ms round "
          f"(25 ms out, 25 ms back). Both stamps are the CLIENT's own "
          f"realtime clock - the server quotes ours back verbatim and never "
          f"touches it - so no Pi/Jetson offset can bias this one")
    check("the ONE-WAY latency and the SERVER'S OWN read-to-publish delay are "
          "reported separately, so the two halves can be told apart",
          (s8["link_ms"] is not None and s8["read_ms"] is not None
           and s8["age_ms"] is not None),
          f"one-way {s8['link_ms']:+.1f} ms (TWO clocks, carries the offset "
          f"as a bias), server read-to-publish {s8['read_ms']:.1f} ms (ONE "
          f"clock, the Pi's), angle age at this machine {s8['age_ms']:.1f} ms")
    check("a median and a maximum are kept, not just the last sample",
          (s8["rtt_p50_ms"] is not None and s8["rtt_max_ms"] is not None
           and s8["rtt_max_ms"] >= s8["rtt_p50_ms"]),
          f"p50 {s8['rtt_p50_ms']:.1f} ms, max {s8['rtt_max_ms']:.1f} ms over "
          f"a {GL.RTT_WINDOW}-sample window. CLAUDE.md 23.4: one segment is a "
          f"draw and not a measurement")

    # THE JETSON'S CLOCK 15 ms BEHIND THE PI'S, which is what CLAUDE.md 27.6e
    # measured on these exact two machines before chrony.
    # 15 ms of skew against a 10 ms transit, which is the shape CLAUDE.md
    # 27.6e measured on these two machines: 11.3 ms median transit and about
    # 15 ms of offset, giving a NEGATIVE one-way figure.
    rig9 = Rig(offset_ns=-15_000_000, rate_dps=180.0)
    rig9.settle(10, dt=0.02, command=(0.0, 0.0))
    warn = "\n".join(rig9.log_cli)
    check("a state frame that arrives BEFORE it was published is NAMED as a "
          "clock offset, not allowed to flow into arithmetic",
          (rig9.cli.clock_skew > 0
           and "CLOCK OFFSET" in warn and "--clock-offset-ms" in warn),
          f"clock_skew {rig9.cli.clock_skew}, one-way "
          f"{rig9.cli.link_ms:+.1f} ms. CLAUDE.md 27.6d: the camera's "
          f"equivalent was -1.2 to -6.6 ms and dropped EVERY frame as "
          f"`no_pose` while both machines worked perfectly")
    check("and it is named ONCE, not once per frame at 20 Hz",
          sum(1 for ln in rig9.log_cli if "CLOCK OFFSET" in ln) == 1,
          f"{rig9.cli.clock_skew} skewed frames, "
          f"{sum(1 for ln in rig9.log_cli if 'CLOCK OFFSET' in ln)} warning. "
          f"A warning per frame is a log nobody reads")

    # A NEGATIVE ROUND TRIP is impossible on ONE clock, so it means something
    # else entirely and must not be averaged in.
    rigA = Rig(rate_dps=180.0)
    rigA.settle(10, command=(0.0, 0.0))
    good_p50 = rigA.cli.link_stats()["rtt_p50_ms"]
    future = GL.encode_state({
        "v": GL.WIRE_VERSION, "seq": 10_000, "t_pi_ns": rigA.bench.now_ns(),
        "pan_left_deg": 0.0, "tilt_down_deg": 0.0,
        "t_gimbal_ns": rigA.bench.now_ns(), "pub_period_s": 0.05,
        "counters": {}, "ack_seq": 10_000,
        "ack_t_cmd_ns": rigA.bench.now_ns() + 500_000_000})
    rigA.loop.to_client.append(future)
    rigA.cli.pump()
    sA = rigA.cli.link_stats()
    check("a NEGATIVE round trip is named and DROPPED rather than clamped, so "
          "the reported figure stays a measurement",
          (rigA.cli.clock_backwards == 1
           and sA["rtt_p50_ms"] == good_p50
           and any("NEGATIVE" in ln for ln in rigA.log_cli)),
          f"p50 stayed {good_p50:.1f} ms. Both stamps are this machine's own "
          f"clock, so no Pi/Jetson offset can explain it - only our clock "
          f"stepping backwards under a running node, or a server not quoting "
          f"our stamp")

    # -- 6. NULL IS NOT ZERO, ALL THE WAY DOWN -----------------------------
    rigB = Rig(rate_dps=180.0, module_type=0, fixable_module=False)
    rigB.settle(20, command=(0.0, 0.0))
    snapB = rigB.cli.snapshot()
    check("with no measurement anywhere, every angle is NULL and not 0.0",
          (rigB.cli.read() == (None, None, None)
           and snapB["pan_left_deg"] is None and snapB["tilt_down_deg"] is None
           and snapB["pan_rate_dps"] == 0.0
           and rigB.cli.state() is None),
          "camera_link.py:221 - null means NO GIMBAL, which is a different "
          "claim from a gimbal at zero and is recorded as one. "
          "GimbalState(0,0,0,0) is a valid state meaning centred and still")

    rigC = Rig(rate_dps=180.0)
    rigC.settle(20, command=(12.0, 6.0))
    stC = rigC.cli.state()
    check("and with one, `state()` is a gimbal.GimbalState carrying the "
          "ACHIEVED rates the SERVER differenced",
          (stC is not None and approx(stC.pan_deg, 12.0, 0.5)
           and hasattr(stC, "pan_rate_dps")),
          "the rates are differenced on the Pi, where the samples and the "
          "clock that timed them both live, and never across the network - "
          "CLAUDE.md 15.8 is what dividing by an ARRIVAL gap costs")

    # -- 7. THE SURFACE, INTROSPECTED FROM WHAT GimbalWorker ACTUALLY TOUCHES
    if CN is None:
        print("\n[--] THE DRIVER SURFACE: SKIPPED, control_node_v3 will not "
              f"import here ({CN_WHY}).")
        print("     THE SURFACE IS THEREFORE UNCHECKED. NetworkGimbal exists "
              "to be a drop-in for\n     SerialGimbal and nothing has "
              "confirmed that it is. Run this where the node imports.")
    else:
        def driver_attrs() -> set:
            """Every attribute GimbalWorker reads off its driver, from the
            SOURCE.

            Read rather than listed, because a hand-written list of a surface
            goes stale exactly the way CLAUDE.md 18.1's checkpoint default
            did: silently, while still being a valid name. `_tick` aliases
            `self.driver` to `d`, so the aliases are followed too.
            """
            src = inspect.getsource(CN.GimbalWorker)
            src += "\n" + inspect.getsource(CN.build_gimbal_worker)
            tree = ast.parse(inspect.cleandoc(src))
            names = {"driver", "d", "drv"}
            found = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    v = node.value
                    if isinstance(v, ast.Name) and v.id in names:
                        found.add(node.attr)
                    elif (isinstance(v, ast.Attribute) and v.attr == "driver"
                          and isinstance(v.value, ast.Name)
                          and v.value.id == "self"):
                        found.add(node.attr)
                elif (isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Name)
                      and node.func.id == "getattr" and len(node.args) >= 2):
                    tgt, key = node.args[0], node.args[1]
                    ok = ((isinstance(tgt, ast.Name) and tgt.id in names)
                          or (isinstance(tgt, ast.Attribute)
                              and tgt.attr == "driver"))
                    if ok and isinstance(key, ast.Constant):
                        found.add(str(key.value))
            return {a for a in found if not a.startswith("_")}

        touched = driver_attrs()
        check("the surface under test is READ from GimbalWorker rather than "
              "listed, so it cannot go stale",
              len(touched) >= 8 and "read" in touched
              and "set_target" in touched,
              f"{sorted(touched)}")

        serial = GD.SerialGimbal.__new__(GD.SerialGimbal)
        net = Rig(rate_dps=180.0).cli
        missing = [a for a in sorted(touched)
                   if not (hasattr(net, a) or hasattr(GL.NetworkGimbal, a))]
        check("NetworkGimbal answers EVERY attribute GimbalWorker touches, so "
              "the worker needs no change at all",
              not missing, f"missing: {missing}" if missing else
              f"all {len(touched)} of {sorted(touched)}")

        sig_bad = []
        for a in sorted(touched):
            f_ser = getattr(GD.SerialGimbal, a, None)
            f_net = getattr(GL.NetworkGimbal, a, None)
            if not (callable(f_ser) and callable(f_net)):
                continue
            p_ser = inspect.signature(f_ser).parameters
            p_net = inspect.signature(f_net).parameters
            for nm, p in p_ser.items():
                if nm == "self":
                    continue
                if nm not in p_net:
                    sig_bad.append(f"{a}: NetworkGimbal will not take {nm}")
            for nm, p in p_net.items():
                if nm == "self" or nm in p_ser:
                    continue
                if p.default is inspect.Parameter.empty:
                    sig_bad.append(f"{a}: NetworkGimbal demands extra {nm}")
        check("and every shared method takes what SerialGimbal takes, with "
              "any extra parameter optional",
              not sig_bad, "; ".join(sig_bad) if sig_bad else
              "introspected, not asserted from a written list - a call site "
              "that passes confirm= or deadline_s= reaches either class")

        req = ("write_retries", "write_failures", "write_errors",
               "read_failures", "clamped", "stale_reads",
               "park_pan_deg", "park_tilt_down_deg")
        bad_c = [a for a in req if not isinstance(getattr(net, a, None),
                                                  (int, float))]
        check("the health counters exist and are numbers on both classes, so "
              "the `gim` block in a drive log means the same thing whichever "
              "path took it",
              not bad_c and all(hasattr(GD.SerialGimbal, a)
                                or a in GD.SerialGimbal.__init__.__code__.co_names
                                for a in req),
              f"missing or non-numeric: {bad_c}" if bad_c else ", ".join(req))

        # And the worker, driven end to end against the network client.
        rigD = Rig(rate_dps=180.0)
        w = CN.GimbalWorker(rigD.cli, clock=rigD.bench.now)
        w._t0 = rigD.bench.now()
        for i in range(60):
            rigD.srv.tick(timeout_ms=0)
            rigD.bench.sleep(w.tick_s)
            w._tick(rigD.bench.now(), w.tick_s)
        last = w.angles.last()
        snapW = w.snapshot()
        check("GimbalWorker drives the NETWORK gimbal unchanged: the angle "
              "ring fills with MEASURED angles and the tracking error is a "
              "real difference",
              (last is not None and w.reads > 0 and w.ticks > 0
               and snapW["pan"] is not None and snapW["cpan"] is not None
               and snapW["track"] is not None),
              f"{w.reads} measurements pushed over {w.ticks} sweep ticks, "
              f"measured {snapW['pan']:+.2f} against commanded "
              f"{snapW['cpan']:+.2f}, track {snapW['track']:.2f} deg")
        check("and the drive log carries the LINK, because when the gimbal is "
              "on another machine the wire is part of the measurement",
              (isinstance(snapW.get("link"), dict)
               and set(snapW["link"]) == {"up", "rtt", "age", "n", "drop"}),
              f"{snapW.get('link')}. Five short fields, about 55 bytes a "
              f"step: these logs already reach 778 MB for one session "
              f"(CLAUDE.md 26.4), so only the numbers that are a SIGNAL ride "
              f"per step and the cumulative ones live in the banner")

        serial_snap = None
        try:
            bench_s = Bench(rate_dps=180.0)
            gs = bench_s.gimbal()
            serial_snap = CN.GimbalWorker(gs)._build_snapshot()
        except Exception:                             # noqa: BLE001
            pass
        check("and the SERIAL path's log is byte-identical to what it was - "
              "SerialGimbal has no `link` key, so nothing is added",
              serial_snap is not None and "link" not in serial_snap,
              f"{sorted(serial_snap)}" if serial_snap else "could not build")

        # The BRANCH itself: a serial-looking value must not reach ZeroMQ.
        import argparse as _argparse
        said = []
        ns = _argparse.Namespace(gimbal="/dev/nonexistent-tty-for-a-test",
                                 clock_offset_ms=0.0)
        got = CN.build_gimbal_worker(ns, said.append)
        check("--gimbal /dev/... still takes the SERIAL path, and a port that "
              "is not there is still a loud startup failure",
              got is None and any("DID NOT OPEN" in s for s in said)
              and not any("LINK" in s for s in said),
              "; ".join(s.strip() for s in said)[:180])

    # -- 8. THE LIMITS ARE THE DRIVER'S, ON THE SERVER, AND ARE NOT COPIED --
    rigE = Rig(rate_dps=360.0)
    rigE.settle(4, command=(0.0, 0.0))
    over_pan = GD.PAN_MAX_DEG + 40.0
    over_tilt = GD.firmware_window_down_deg()[1] + 40.0
    rigE.cli.set_target(over_pan, over_tilt, confirm=False)
    sent = rigE.loop.to_server[-1]
    wire = GL.decode_command(sent)
    check("the CLIENT does not clamp: the raw target crosses the wire",
          approx(wire["pan_left_deg"], over_pan, 1e-9),
          f"asked for {over_pan:+.1f} deg, sent {wire['pan_left_deg']:+.1f}. "
          f"Clamping here would swallow the out-of-range target before the "
          f"counter that names it ever saw one, and would put a second copy "
          f"of the limits on a machine that cannot see the board")
    rigE.settle(30, command=(over_pan, over_tilt))
    got_pan, got_tilt, _ = rigE.cli.read()
    check("and the SERVER refuses it THROUGH gimbal.clamp and the firmware "
          "window: the servo stops at the limit and never goes past it",
          (got_pan is not None
           and got_pan <= GD.PAN_MAX_DEG + 0.5
           and got_tilt <= GD.firmware_window_down_deg()[1] + 0.5
           and approx(got_pan, GD.PAN_MAX_DEG, 0.5)),
          f"asked for {over_pan:+.1f} / {over_tilt:+.1f} down, the servo "
          f"reports {got_pan:+.1f} / {got_tilt:+.1f} against limits "
          f"{GD.PAN_MAX_DEG:+.0f} / "
          f"{GD.firmware_window_down_deg()[1]:+.0f}. One clamp, in the one "
          f"place that knows the limits")
    check("and the `clamped` counter rides back UNCHANGED - it counts the "
          "FIRMWARE window specifically, and with these limits it cannot "
          "fire, which is a property of the calibration and not of the link",
          rigE.cli.clamped == rigE.drv.clamped,
          f"driver {rigE.drv.clamped}, client {rigE.cli.clamped}. "
          f"gimbal.clamp already brings pan inside "
          f"{GD.PAN_MIN_DEG:+.0f}..{GD.PAN_MAX_DEG:+.0f} and tilt inside "
          f"{GD.TILT_MIN_DEG:+.0f}..{GD.TILT_MAX_DEG:+.0f} down, and the "
          f"firmware window "
          f"{GD.firmware_window_down_deg()[0]:+.0f}.."
          f"{GD.firmware_window_down_deg()[1]:+.0f} contains both, so there "
          f"is nothing left for the second clamp to catch. Asserting a "
          f"nonzero count here would be asserting today's calibration")

    # THE COUNTERS GENUINELY CROSS THE WIRE, proved with a real driver-side
    # fault rather than by reading the code. A line of noise on the board's
    # stream is exactly what `SerialGimbal.pump` counts as a read failure -
    # the firmware prints plain-text notices as well as JSON.
    before_rf = rigE.cli.read_failures
    rigE.bench.board.out += b"not json at all\n"
    rigE.settle(6, command=(0.0, 0.0))
    check("a fault on the SERVER's serial port reaches the client's counters, "
          "so a drive log taken over the network is read exactly like one "
          "taken over a USB cable",
          (rigE.drv.read_failures > 0
           and rigE.cli.read_failures == rigE.drv.read_failures
           and rigE.cli.read_failures > before_rf),
          f"the board emitted one non-JSON line; driver read_failures "
          f"{rigE.drv.read_failures}, client read_failures "
          f"{rigE.cli.read_failures}")

    _srcs = {"gimbal_link.py": open(os.path.join(os.path.dirname(HERE),
                                                 "gimbal_link.py"),
                                    encoding="utf-8").read(),
             "gimbal_server.py": open(os.path.join(os.path.dirname(HERE),
                                                   "gimbal_server.py"),
                                      encoding="utf-8").read()}
    # READ FROM THE AST, NOT GREPPED. A comment that NAMES a limit constant
    # is not a copy of one, and CLAUDE.md 14.10 records this exact trap:
    # "`_inflate` 'contains no roll' failed on the docstring that explains
    # the old bug ... a grep tests the prose; only running the code tests the
    # code."
    _limit_names = {"FW_PAN_MIN_DEG", "FW_PAN_MAX_DEG", "FW_TILT_UP_MIN_DEG",
                    "FW_TILT_UP_MAX_DEG", "PAN_MIN_DEG", "PAN_MAX_DEG",
                    "TILT_MIN_DEG", "TILT_MAX_DEG"}
    _dupes = {}
    for _f, _src in _srcs.items():
        _hit = set()
        for _n in ast.walk(ast.parse(_src)):
            if isinstance(_n, ast.Name) and _n.id in _limit_names:
                _hit.add(_n.id)
            elif isinstance(_n, ast.Attribute) and _n.attr in _limit_names:
                _hit.add(_n.attr)
        if _hit:
            _dupes[_f] = sorted(_hit)
    check("neither new file references a limit constant in CODE, so there is "
          "no second copy of the clamp to keep in agreement",
          not _dupes,
          f"{_dupes}" if _dupes else
          "the clamp lives in gimbal.clamp and gimbal_driver.set_target, and "
          "both new files go through them. Read from the AST rather than "
          "grepped, so the comments that explain the rule do not break it")

    # -- 9. SET_TARGET NEVER WAITS ON THE NETWORK --------------------------
    #
    # The whole design of the sweep thread (CLAUDE.md 21.4, and 22.12 where
    # moving the planner off the control thread took the loop from 30.1 Hz
    # back to 51.2) is that nothing anywhere near a port may stall.
    class Wedged:
        """A link that would block forever if anyone let it."""
        malformed = 0

        def send(self, cmd):
            raise RuntimeError("the socket is wedged")

        def drain(self, timeout_ms=0):
            raise RuntimeError("the socket is wedged")

        def close(self):
            raise RuntimeError("the socket is wedged")

    wedged = GL.NetworkGimbal("inproc://wedged", link=Wedged(),
                              handshake_s=0.0)
    t0 = time.perf_counter()
    for _ in range(200):
        wedged.set_target(1.0, 2.0, confirm=False)
        wedged.read()
    dt = time.perf_counter() - t0
    check("200 set_target and read calls against a WEDGED link return in "
          "well under one control period, and none of them raises",
          dt < 0.02 and wedged.link_send_errors == 200,
          f"{dt * 1e6:.0f} us for 200 rounds, {wedged.link_send_errors} send "
          f"errors counted. The control period is 20 ms; a driver that can "
          f"stall the sweep thread is CLAUDE.md 21.4 with a servo attached")
    check("read() on a link that has never said anything reports NO ANGLE",
          wedged.read() == (None, None, None) and wedged.stale_reads > 0,
          "and GimbalWorker then counts `no_read` and seeds from the parked "
          "pose after the driver's own staleness window, exactly as it does "
          "for a board that never reports")
    try:
        wedged.close()
        closed_ok = True
    except Exception:                                 # noqa: BLE001
        closed_ok = False
    check("and close() on a wedged link does not raise, because it runs in a "
          "shutdown path",
          closed_ok,
          "CLAUDE.md 16.12: a stop that throws is worse than one that fails")

    # -- 9b. THE LIGHT ON THE GIMBAL (2026-10-05) ----------------------------
    rig = Rig()
    rig.settle(5)
    b = rig.bench.board
    sent = rig.cli.set_light(255)
    rig.settle(3)
    lv, mine = rig.cli.light_state()
    check("set_light crosses the wire and lights BOTH outputs by default "
          "(which one the lamp is on is unconfirmed on this board)",
          sent and b.io4 == 255 and b.io5 == 255 and lv == 255 and mine,
          f"IO4 {b.io4} IO5 {b.io5}, server reports {lv}, ours {mine}")
    n_led = sum(1 for c in b.commands if c.get("T") == GD.CMD_LED_CTRL)
    check("the client's repeats are served ONCE (one sequence number), not "
          "once per copy", rig.srv.lights == 1, f"served {rig.srv.lights}, "
          f"board saw {n_led} T:132 lines (the driver writes each twice)")
    rig.cli.set_light(120, channels=["IO5"])
    rig.settle(3)
    check("a named channel gets the level and the other is sent 0, because "
          "the firmware reads a missing key as 0 anyway",
          b.io5 == 120 and b.io4 == 0, f"IO4 {b.io4} IO5 {b.io5}")
    check("a level outside 0-255 is clamped by the client, not refused",
          rig.cli.set_light(999) and (rig.settle(3) or b.io5 == 255),
          f"IO5 {b.io5}")
    # The deadman turns the lamp OFF along with parking the servo.
    for _ in range(int(GL.DEADMAN_S / 0.05) + 10):
        rig.bench.sleep(0.05)
        rig.srv.tick(timeout_ms=0)
    check("a client that goes SILENT has its lamp switched off by the "
          "server's deadman, as well as the servo parked",
          rig.srv.deadman and b.io4 == 0 and b.io5 == 0 and rig.srv.light == 0,
          f"deadman {rig.srv.deadman}, IO4 {b.io4} IO5 {b.io5}")
    rig.cli.set_light(200)
    rig.settle(3)
    rig.srv._shutdown()
    check("and a server shutting down turns it off too",
          b.io4 == 0 and b.io5 == 0, f"IO4 {b.io4} IO5 {b.io5}")
    old_kinds = GL.COMMAND_KINDS
    try:
        GL.COMMAND_KINDS = ("target", "park")           # an older server
        rig2 = Rig()
        rig2.settle(5)
        rig2.cli.set_light(255)
        rig2.settle(5)
        lv2, mine2 = rig2.cli.light_state()
        check("an OLDER server that does not know `light` refuses it, and the "
              "client can SEE that (no light_seq comes back): the runner "
              "prints a warning instead of believing the lamp is on",
              not mine2 and rig2.bench.board.io5 == 0,
              f"level {lv2}, confirmed {mine2}")
    finally:
        GL.COMMAND_KINDS = old_kinds

    # -- 10. THE REAL TRANSPORT. SKIPS LOUDLY. -----------------------------
    #
    # CLAUDE.md 27.6c: `zmq.TCP_NODELAY` shipped in camera_link and passed 70
    # checks because pyzmq was absent and no test had ever opened a socket.
    # Everything above this line runs against an object that merely LOOKS like
    # a pair of sockets.
    skipped_transport = True
    try:
        import zmq                                            # noqa: F401
        have_zmq = True
    except ImportError:
        have_zmq = False
    if not have_zmq:
        print("\n[--] REAL ZEROMQ TRANSPORT: SKIPPED, pyzmq is not installed.")
        print("     THE SOCKETS ARE THEREFORE UNTESTED. Everything above ran "
              "against an\n     in-process pair of queues. `pip install "
              "pyzmq` and re-run before trusting\n     ZmqServerLink, "
              "ZmqClientLink, their high water marks or their topics.")
        print("     This is CLAUDE.md 27.6c: a suite that passes quietly "
              "about a path it\n     never entered is how a nonexistent "
              "socket option shipped.")
    else:
        port = 5595
        ep = f"tcp://127.0.0.1:{port}"
        bench = Bench(rate_dps=360.0)
        drv = bench.gimbal()
        slink = GL.ZmqServerLink(f"tcp://*:{port}")
        srv = GS.GimbalServer(drv, slink, clock=bench.now,
                              now_ns=bench.now_ns, log=lambda s: None)
        cli = None
        try:
            check("a ZmqServerLink and a ZmqClientLink open without raising",
                  slink is not None,
                  "there is no zmq.TCP_NODELAY in either of them: libzmq sets "
                  "TCP_NODELAY itself on every TCP connection it opens "
                  "(tcp.cpp: tune_tcp_socket), and asking for the option "
                  "raises AttributeError the moment a socket is created")
            cli = GL.NetworkGimbal(ep, clock=bench.now, now_ns=bench.now_ns,
                                   sleep=lambda s: None, handshake_s=0.0)
            # PUB/SUB drops anything sent before the peer has connected, so a
            # single exchange is a coin flip. Retrying is the right shape for
            # the test AND for the real thing: this is a broadcast, not a
            # queue, and the client rewrites its target every tick anyway.
            got = None
            for _ in range(200):
                cli.set_target(25.0, 12.0, confirm=False)
                srv.tick(timeout_ms=5)
                bench.sleep(0.02)
                cli.pump()
                if cli.link_frames and srv.commands:
                    got = cli.read()
                    if got[0] is not None and abs(got[0] - 25.0) < 1.0:
                        break
            check("a target crosses a REAL socket, reaches the board, and the "
                  "servo's own reported angle comes back on the other one",
                  (got is not None and got[0] is not None
                   and approx(got[0], 25.0, 1.0)
                   and srv.commands > 0 and cli.link_frames > 0),
                  f"{srv.commands} commands served, {cli.link_frames} state "
                  f"frames received, read back {got[0]:+.2f} deg")
            st = cli.link_stats()
            check("and the round trip is measured over the real wire",
                  st["rtt_ms"] is not None and st["up"] is True,
                  f"round trip {st['rtt_ms']:.1f} ms, one-way "
                  f"{st['link_ms']:+.1f} ms, angle age {st['age_ms']:.1f} ms "
                  f"on loopback")
            check("nothing was malformed on either socket",
                  st["malformed"] == 0 and slink.malformed == 0,
                  f"client malformed {st['malformed']}, server malformed "
                  f"{slink.malformed}, over {cli.link_frames} frames and "
                  f"{srv.commands} commands")
            check("the two sockets are on DIFFERENT endpoints derived by the "
                  "one function, so state cannot be commanded",
                  (slink.cmd_endpoint == GL.cmd_endpoint_for(slink.endpoint)
                   and cli.link.cmd_endpoint
                   == GL.cmd_endpoint_for(cli.link.endpoint)),
                  f"state {slink.endpoint}, commands {slink.cmd_endpoint}")
            skipped_transport = False
        finally:
            if cli is not None:
                cli.close()
            slink.close()
            drv.close()

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    if skipped_transport:
        print("NOTE: the real ZeroMQ transport was NOT exercised. See group 10.")
    if CN is None:
        print("NOTE: the driver surface was NOT checked against "
              "GimbalWorker. See group 7.")
    print("NOTE: NO REAL BOARD, NO PI AND NO JETSON. The server end drove a "
          "simulated\n      Waveshare board; a real UART, a real ST3215 and a "
          "real Wi-Fi link are untested.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
