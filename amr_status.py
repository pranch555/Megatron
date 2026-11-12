#!/usr/bin/env python3
"""amr_status.py - what is online on the AMR, and start and stop for its software.

    GET  /api/status   every part of the AMR, one row each, as JSON
    POST /api/run      {"action": "start", "drive": false} or {"action": "stop"}

Port 8091, for the iPhone app. It runs from boot as a user service
(tools/amr-status.service) and needs nothing else running, which is the only reason
"start" can work at all. Standard library only, plus motor_bridge when it reads the board.

WHAT IT CAN CHANGE IS ONE THING: whether ./run_tank.sh is running. It cannot move a
wheel. There is no path to tank_api.CommandQueue, and the console is followed through
the same `/ws?maps=0&readonly=1` connection the twins use, on which the robot refuses
every command. Starting armed only makes motion possible; someone still has to drive
from the AMR map. `--no-control` removes /api/run altogether.

STOP IS CTRL-C AND NOTHING ELSE. CLAUDE.md 40.3: the node has no SIGTERM handler, so
SIGTERM kills it without stopping the motors, and the board holds its last speed with
no timeout. So this only ever sends SIGINT, and reports plainly if that did not work
rather than reaching for something stronger. The service has KillMode=process for the
same reason: systemd's default would SIGTERM the running AMR software on a restart.

IT IS BUILT TO COST NOTHING WHEN NOBODY IS LOOKING, because it shares a Jetson with a
50 Hz control loop that this project has repeatedly measured being starved (CLAUDE.md
21.4, 38.1). Nobody asking means every thread is blocked with no timer running and no
connection to the robot, so no wakeups at all. A request wakes it, and it goes back to
sleep DEMAND_WINDOW_S after the last one. The app only asks while its home screen is on
screen. While awake the checks run as rarely as they can and still be useful, and on
threads at low priority. See CLAUDE.md 42.8 for what that measures.

SO THE IMPORTS ARE PART OF THE DESIGN. http.server and urllib.request cost 7.5 MB
between them and twin_server 10.7 MB (measured on the Jetson), against 8.3 MB for python
itself, and this needs almost nothing they do. So TinyServer and follow_console below are
small on purpose, and tests/test_amr_status.py fails if a heavy module comes back. The
service also runs it with `python -S` (1.9 MB less) from its compiled cache (3.9 MB less
than compiling the source on every start): see tools/amr-status.service.

WHY IT IS NOT JUST THE CONSOLE'S SNAPSHOT. Three reasons, each of which would
have made the home screen lie:

  1. THE NODE ONLY KNOWS WHAT IT WAS TOLD TO USE. In the default run
     (`--lidar none`, CLAUDE.md 40) the snapshot says `lidar: false` while the
     Mid-360 is powered and streaming 3.0 MB/s (measured 2026-11-04). "Is the
     LiDAR on?" and "is this run using it?" are different questions.
  2. IT IS THE QUESTION YOU ASK BEFORE STARTING ANYTHING. The console only
     exists after ./run_tank.sh, so a home screen built on it cannot say
     whether the sensors are ready to start with.
  3. CLAUDE.md 26.1: a health flag that travels on the channel it reports the
     health of cannot report that channel stopping. This process keeps
     answering when the node has died, which is when the question matters.

WHY THE ROWS ARE BUILT HERE AND NOT IN THE APP. The app draws whatever rows it
is sent. Adding a sensor, or rewording one, is an edit to this file with no
rebuild of the app, which is the same rule the frontend follows.

EACH ROW SAYS HOW IT KNOWS. A row reads the most direct evidence there is, and
the detail text says what that evidence does and does not prove. A parked AMR
cannot prove an encoder's wires are connected, so that row does not claim to.

STATES, and silence is never one of the good ones:

    on       online, and there is positive evidence of it
    off      not there or not running, which may be perfectly normal
    warn     up, but something about it wants a look
    fault    something that should be working is not
    unknown  it could not be checked, which is NOT the same as off

THE I2C RULE. The motor board drops and truncates writes (CLAUDE.md 16.4), and
bench scripts time it to the millisecond (tools/mid360/delay_test.py). So this
reads the board only while NOTHING else has the bus open, checked first through
/proc, and it holds the bus for one read and closes it. While the control node
runs, the node's own report is used and the bus is left alone.
"""
from __future__ import annotations

import binascii
import json
import os
import re
import signal
import socket
import sys
import threading
import time

if False:                                         # for readers and checkers, never at run time
    from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

PORT = 8091
CONSOLE_URL = "http://127.0.0.1:8080"
TWIN_URL = "http://127.0.0.1:8090"

# The Mid-360's own network, MID360_PLAN section 0.
LIDAR_IFACE = "enP8p1s0"
LIDAR_IP = "192.168.1.167"
# Bytes per second on that port that mean "points are arriving". Measured
# 2 995 798 B/s on 2026-11-04 with no driver running, because the sensor streams
# to its factory host regardless. Its IMU alone is 200 Hz of small packets, about
# 12 kB/s (calculated), so this sits well above that and a sixth of the real rate.
LIDAR_STREAM_MIN_BPS = 500_000

# The gimbal's state port on the Pi (gimbal_link.DEFAULT_STATE_PORT) at the Pi's
# Tailscale address, which does not move when DHCP does (CLAUDE.md 28.2).
GIMBAL_HOST = "100.127.194.60"
GIMBAL_PORT = 5557

# How often each check runs WHILE SOMEONE IS LOOKING. Measured on the Jetson: the link and
# byte counter 0.11 ms, the process scan 11 ms before the owner filter, the bus's users 19 ms,
# thermal and disk 1.5 ms. So each runs as rarely as the screen can stand.
LINK_S = 1.0            # the link, and the bytes that say points are arriving
PROCS_S = 2.0           # what is running
NET_S = 5.0             # a ping if the LiDAR is quiet, the twin server, the console's port
RARE_S = 10.0           # USB, the serial ports, temperature, disk, the gimbal
# The motor board, and through it the encoders and the battery, on their own faster clock.
# At RARE_S a pack plugged in while the app was open took up to 10 s to show (Pranav,
# 2026-11-09: "it does not update"). One read costs 21 ms on the Jetson, 19 of them the
# check that nobody else holds the bus (measured 2026-11-09), so every 2 s is about 1% of
# one core, at low priority, and only while someone is looking.
BOARD_S = 2.0
# Asleep this long after the last request. The app asks once a second, so this rides over a
# few dropped answers and still lets everything stop soon after the app leaves the screen.
DEMAND_WINDOW_S = 5.0
# Low priority for this process's worker threads, never for the process: see Prober.
WORKER_NICE = 10
# Older than this and a probe result is not a statement about now. Six slow
# periods, because a slow cycle can legitimately take a couple of seconds.
PROBE_STALE_S = 18.0
# The console's snapshot ships at webserver.STATE_HZ 10, so 2 s is 20 missed
# frames, past any ordinary pause in a healthy loop.
CONSOLE_STALE_S = 2.0
# A pack reading is one I2C read at 10 Hz and the harness glitches (16.4), so one
# None is not a dead board. Same 2 s, for the same reason.
BATTERY_HOLD_S = 2.0
SSD_LOW_GB = 5.0        # the drive log alone grows about 230 MB an hour

ON, OFF, WARN, FAULT, UNKNOWN = "on", "off", "warn", "fault", "unknown"
HARDWARE, SOFTWARE = "Hardware", "Software"

# safety.py's states, typed rather than imported so this stays standard library.
# tests/test_amr_status.py pins them against safety.py.
STATE_ESTOP = "estop"
STATE_SCAN = "watchdog_scan"
STATE_ODOM = "watchdog_odom"
STATE_DIVERGED = "diverged"

# The processes that matter, matched on argv and never on a substring of the
# whole command line. `pgrep -f` matches a shell that merely mentions the name,
# which is the fragility CLAUDE.md 34 records in run_tank.sh's own preflight.
SCRIPTS = {"control_node_v3.py": "node", "sim_server.py": "sim",
           "twin_server.py": "twin"}
EXECUTABLES = {"fastlio_mapping": "fastlio", "livox_ros_driver2_node": "livox",
               "unitree_lidar_ros2_node": "l2"}


# -- what is running ---------------------------------------------------------

def classify(argv: List[str]) -> Optional[str]:
    """Which watched process this argv is, or None. A python interpreter counts
    by the script it runs; a native program counts by its own name."""
    if not argv:
        return None
    exe = os.path.basename(argv[0])
    if exe in EXECUTABLES:
        return EXECUTABLES[exe]
    if exe.lower().startswith("python"):      # a Mac framework build is "Python"
        for a in argv[1:]:
            if not a.startswith("-"):
                return SCRIPTS.get(os.path.basename(a))
    return None


def scan_procs(proc_dir: str = "/proc") -> Optional[Dict[str, Tuple[int, List[str]]]]:
    """{role: (pid, argv)} for every watched process, or None if it cannot be told.
    Where there is no /proc (a Mac, for development) `ps` answers instead."""
    me = os.getpid()
    found: Dict[str, Tuple[int, List[str]]] = {}
    if not os.path.isdir(os.path.join(proc_dir, "self")):
        if proc_dir != "/proc":
            return None
        import subprocess
        try:
            out = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True,
                                 text=True, timeout=3.0).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 2 or not parts[0].isdigit() or int(parts[0]) == me:
                continue
            role = classify(parts[1:])
            if role:
                found[role] = (int(parts[0]), parts[1:])
        return found
    for pid, path in _my_procs(proc_dir):
        try:
            with open(os.path.join(path, "cmdline"), "rb") as fh:
                raw = fh.read(4096)
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        role = classify(argv)
        if role:
            found[role] = (pid, argv)
    return found


def _my_procs(proc_dir: str = "/proc"):
    """(pid, path) for this user's other processes. Most of the 352 on the Jetson are kernel
    threads and root daemons, which are never what is being looked for, and one stat skips
    each of them. Everything watched here runs as this user, and the fds of anything else
    could not be read anyway."""
    me, uid = os.getpid(), os.getuid()
    try:
        with os.scandir(proc_dir) as it:
            for e in it:
                if e.name.isdigit() and int(e.name) != me:
                    try:
                        if e.stat(follow_symlinks=False).st_uid == uid:
                            yield int(e.name), e.path
                    except OSError:
                        continue
    except OSError:
        return


def read_procs(proc_dir: str = "/proc") -> Optional[Dict[str, List[str]]]:
    """{role: argv} for every watched process, or None if it cannot be told."""
    found = scan_procs(proc_dir)
    return None if found is None else {role: argv for role, (_, argv) in found.items()}


def i2c_users(bus: int, proc_dir: str = "/proc") -> List[str]:
    """Who else has /dev/i2c-<bus> open, by name."""
    want = f"/dev/i2c-{bus}"
    users: List[str] = []
    for pid, path in _my_procs(proc_dir):
        fd_dir = os.path.join(path, "fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(os.path.join(fd_dir, fd)) != want:
                    continue
            except OSError:
                continue
            try:
                with open(os.path.join(path, "cmdline"), "rb") as fh:
                    argv = [a.decode("utf-8", "replace")
                            for a in fh.read(4096).split(b"\0") if a]
            except OSError:
                argv = []
            label = next((os.path.basename(a) for a in argv[1:]
                          if not a.startswith("-")),
                         os.path.basename(argv[0]) if argv else f"pid {pid}")
            users.append(label)
            break
    return users


# -- the motor board ---------------------------------------------------------

def _hw_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    try:
        with open(config_path or os.path.join(HERE, "tank_hw_config.json"), "r") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _find_site_packages() -> None:
    """`python -S` leaves the venv's packages off the path, and smbus2 is the one thing here
    that needs them, so they are added only when the board is about to be read."""
    if not sys.flags.no_site:
        return
    lib = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib")
    try:
        for name in os.listdir(lib):
            site = os.path.join(lib, name, "site-packages")
            if os.path.isdir(site) and site not in sys.path:
                sys.path.append(site)
    except OSError:
        pass


def board_users(proc_dir: str = "/proc") -> List[str]:
    """Who has the motor board's bus open right now."""
    return i2c_users(int(_hw_config().get("i2c_bus", 7)), proc_dir)


def read_board(config_path: Optional[str] = None,
               proc_dir: str = "/proc",
               open_bus: Optional[Callable[[int], Any]] = None) -> Dict[str, Any]:
    """One read of the battery and the encoder totals, or why not.

        {"state": "ok", "mv": 12291, "left": 4069, "right": 3896}
        {"state": "busy", "by": ["delay_test.py"]}     something else has the bus
        {"state": "absent", "why": ...}                the board did not answer
        {"state": "unavailable", "why": ...}           no bus or driver on this host

    Only the two read registers are touched, through motor_bridge's own
    HiwonderEMM, so there is one definition of the register map.
    """
    _find_site_packages()
    try:
        import motor_bridge as mb
    except Exception as e:                             # noqa: BLE001
        return {"state": "unavailable", "why": f"motor_bridge: {e}"}
    cfg = _hw_config(config_path)
    bus_no = int(cfg.get("i2c_bus", mb.DEFAULT_BUS))
    address = int(cfg.get("address", mb.DEFAULT_ADDRESS))
    channels = cfg.get("channels") or {"left": 1, "right": 0}

    by = i2c_users(bus_no, proc_dir)
    if by:
        return {"state": "busy", "by": by}
    opener = open_bus or mb.open_smbus
    try:
        bus = opener(bus_no)
    except (SystemExit, OSError, RuntimeError, ImportError):
        # open_smbus raises with several lines of install advice, which is for a
        # person at a terminal and not for a row on a phone.
        return {"state": "unavailable", "why": f"Cannot open I2C bus {bus_no} on this computer."}
    try:
        board = mb.HiwonderEMM(bus, address)
        mv = int(board.read_battery_mv())
        enc = board.read_encoders()
        return {"state": "ok", "mv": mv,
                "left": int(enc[int(channels["left"])]),
                "right": int(enc[int(channels["right"])])}
    except OSError as e:
        return {"state": "absent", "why": str(e)[:80]}
    finally:
        close = getattr(bus, "close", None)
        if close:
            try:
                close()
            except OSError:
                pass


# -- the other direct checks -------------------------------------------------

def read_link(iface: str, net_dir: str = "/sys/class/net") -> Optional[bool]:
    """True or False for the cable, None when this computer has no such port."""
    try:
        with open(os.path.join(net_dir, iface, "carrier"), "r") as fh:
            return fh.read().strip() == "1"
    except FileNotFoundError:
        return None
    except (OSError, TypeError):
        # EINVAL: the kernel refuses to read carrier on an interface that is
        # administratively down, which is a dead link and not a missing port.
        return False


def read_rx_bytes(iface: str, net_dir: str = "/sys/class/net") -> Optional[int]:
    try:
        with open(os.path.join(net_dir, iface, "statistics", "rx_bytes"), "r") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError, TypeError):
        return None


def ping(ip: str) -> Optional[bool]:
    """One ICMP echo through the system's ping, which needs no root here. None when there
    is no ping to run. Only ever called when the LiDAR is quiet."""
    import subprocess
    try:
        return subprocess.run(["ping", "-c", "1", "-W", "1", ip],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=3.0).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return None


def tcp_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _hostport(url: str, default: int = 80) -> Tuple[str, int]:
    """("127.0.0.1", 8080) from "http://127.0.0.1:8080/". urllib.parse is not worth it."""
    host = url.split("://")[-1].split("/")[0]
    name, _, port = host.rpartition(":")
    return (name, int(port)) if name and port.isdigit() else (host, default)


def answers(url: str, path: str, timeout: float = 0.8) -> bool:
    """Something answered this URL with a 2xx. Not merely an open port: a port held by
    some other program is not the twin server. Enough of an HTTP client for that."""
    host, port = _hostport(url)
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(f"GET {path} HTTP/1.0\r\nHost: {host}\r\n\r\n".encode("ascii"))
            status = sock.recv(16).split()
        return len(status) >= 2 and status[1][:1] == b"2"
    except OSError:
        return False


def read_usb_camera(usb_dir: str = "/sys/bus/usb/devices") -> Optional[bool]:
    """Is an Intel RealSense on USB. Vendor 8086, product 0b.. is the D400 family."""
    try:
        names = os.listdir(usb_dir)
    except OSError:
        return None
    for n in names:
        try:
            with open(os.path.join(usb_dir, n, "idVendor"), "r") as fh:
                if fh.read().strip() != "8086":
                    continue
            with open(os.path.join(usb_dir, n, "idProduct"), "r") as fh:
                if fh.read().strip().startswith("0b"):
                    return True
        except (OSError, TypeError):
            continue
    return False


def read_serial_ports(dev_dir: str = "/dev") -> List[str]:
    """USB serial adapters. /dev/ttyAMA0 is left out: it is the Jetson's own UART
    and it exists with nothing connected to it."""
    try:
        return sorted(os.path.join(dev_dir, n) for n in os.listdir(dev_dir)
                      if n.startswith(("ttyUSB", "ttyACM")))
    except OSError:
        return []


def read_machine(proc_dir: str = "/proc",
                 thermal_dir: str = "/sys/class/thermal",
                 disk: str = "/mnt/ssd") -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"uptime_s": None, "temp_c": None,
                                       "ssd_free_gb": None}
    try:
        with open(os.path.join(proc_dir, "uptime"), "r") as fh:
            out["uptime_s"] = float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    hottest = None
    try:
        for n in os.listdir(thermal_dir):
            if not n.startswith("thermal_zone"):
                continue
            # TypeError is not a slip. One zone on this Jetson answers a read with
            # EAGAIN, which reaches a text-mode file as `None` inside the decoder
            # (measured 2026-11-04). Reading a kernel file may simply not work.
            try:
                with open(os.path.join(thermal_dir, n, "temp"), "r") as fh:
                    c = int(fh.read().strip()) / 1000.0
            except (OSError, ValueError, TypeError):
                continue
            hottest = c if hottest is None else max(hottest, c)
    except OSError:
        pass
    out["temp_c"] = hottest
    try:
        st = os.statvfs(disk if os.path.isdir(disk) else "/")
        out["ssd_free_gb"] = st.f_bavail * st.f_frsize / 1e9
    except OSError:
        pass
    return out


# -- turning evidence into rows ----------------------------------------------

def _row(rid: str, name: str, group: str, state: str, detail: str) -> Dict[str, str]:
    return {"id": rid, "name": name, "group": group, "state": state, "detail": detail}


def console_live(console: Dict[str, Any]) -> bool:
    age = console.get("age_s")
    return (console.get("stream") == "live" and console.get("snap") is not None
            and age is not None and age <= CONSOLE_STALE_S)


def _real_console(f: Dict[str, Any], con: Dict[str, Any]) -> bool:
    """A live console that is the real AMR. sim_server speaks the same protocol,
    and its made-up wheels must never be reported as the robot's hardware, so this
    wants POSITIVE proof: the control node seen running on this machine. Asking
    instead whether the simulator is absent passed on a host with no /proc, and
    reported "Battery 11.80 V" from a simulated AMR (found running this on the Mac).
    """
    return console_live(con) and "node" in (f.get("procs") or {})


def _duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "unknown"
    s = int(seconds)
    if s < 90:
        return f"{s} s"
    if s < 5400:
        return f"{s // 60} min"
    return f"{s // 3600} h {(s % 3600) // 60} min"


def _reasons(snap: Dict[str, Any]) -> Tuple[str, List[str]]:
    safety = snap.get("safety")
    if not isinstance(safety, dict):
        return "", []
    return str(safety.get("state") or ""), [str(r) for r in safety.get("reasons") or []]


def _names(board: Dict[str, Any]) -> str:
    return ", ".join(board.get("by") or []) or "another program"


def _armed(f: Dict[str, Any]) -> Optional[bool]:
    argv = (f.get("procs") or {}).get("node")
    return None if argv is None else "--dry-run" not in argv


def lidar_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "LiDAR"
    link, rx, pinged = f.get("lidar_link"), f.get("lidar_rx_bps"), f.get("lidar_ping")
    if link is None:
        return _row("lidar", name, HARDWARE, UNKNOWN,
                    "Cannot see its network port from this computer.")
    if link is False:
        return _row("lidar", name, HARDWARE, OFF,
                    "No network link. Check its power and Ethernet cable.")
    if rx is not None and rx >= LIDAR_STREAM_MIN_BPS:
        state, detail = ON, f"Sending data, {rx / 1e6:.1f} MB/s."
    elif pinged is True:
        state, detail = WARN, "Answers on the network but is not sending points."
    elif pinged is False:
        state, detail = FAULT, "The cable is connected but it does not answer."
    else:
        state, detail = UNKNOWN, "The cable is connected. Still checking for data."
    if _real_console(f, con):
        snap = con["snap"]
        safety, reasons = _reasons(snap)
        if snap.get("lidar") is False:
            detail += " This run is not using it."
        elif safety == STATE_SCAN or STATE_SCAN in reasons:
            state = FAULT
            detail += " The AMR software is getting no scans from it."
    return _row("lidar", name, HARDWARE, state, detail)


def encoders_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Encoders"
    if _real_console(f, con):
        vel = con["snap"].get("vel") or {}
        src = vel.get("src")
        if src == "encoder":
            v, w = float(vel.get("v") or 0.0), float(vel.get("w") or 0.0)
            if abs(v) < 0.005 and abs(w) < 0.01:
                return _row("encoders", name, HARDWARE, ON, "Reading. The AMR is not moving.")
            return _row("encoders", name, HARDWARE, ON, f"Reading, {v:+.2f} m/s.")
        if src == "model":
            return _row("encoders", name, HARDWARE, WARN,
                        "Not reading. The AMR software is guessing from its own commands.")
    board = f.get("board") or {}
    st = board.get("state")
    if st == "ok":
        if board.get("left") and board.get("right"):
            # The unused channels read exactly 0 (measured 2026-11-04: [3896, 4069,
            # 0, 0]), so a nonzero total is a pulse that really arrived on that wire.
            return _row("encoders", name, HARDWARE, ON,
                        "Both have counted since the board powered up.")
        return _row("encoders", name, HARDWARE, ON,
                    "The board answers. Wires not proven until the wheels turn.")
    if st == "busy":
        return _row("encoders", name, HARDWARE, UNKNOWN,
                    f"The motor board is in use by {_names(board)}. Left alone.")
    if st == "absent":
        return _row("encoders", name, HARDWARE, OFF,
                    "The motor board is not answering, so neither are they.")
    return _row("encoders", name, HARDWARE, UNKNOWN, board.get("why") or "Not checked yet.")


def board_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Motor board"
    real = _real_console(f, con)
    if real and con.get("mv_age_s") is not None and con["mv_age_s"] <= BATTERY_HOLD_S:
        return _row("board", name, HARDWARE, ON,
                    "Answering. Motors ARMED." if _armed(f)
                    else "Answering. Motors disabled (dry run).")
    board = f.get("board") or {}
    st = board.get("state")
    if st == "ok":
        return _row("board", name, HARDWARE, ON,
                    "Answering. The AMR software is not using it this run." if real
                    else "Answering. Motors idle.")
    if st == "busy":
        if real:
            return _row("board", name, HARDWARE, FAULT,
                        "Stopped answering the AMR software. Check the wires and battery.")
        return _row("board", name, HARDWARE, ON, f"In use by {_names(board)}.")
    if st == "absent":
        return _row("board", name, HARDWARE, FAULT if real else OFF,
                    "Not answering. Is the battery connected?")
    return _row("board", name, HARDWARE, UNKNOWN, board.get("why") or "Not checked yet.")


def battery_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Battery"
    mv = None
    if _real_console(f, con) and con.get("mv_age_s") is not None \
            and con["mv_age_s"] <= BATTERY_HOLD_S:
        mv = con.get("mv")
    if mv is None:
        board = f.get("board") or {}
        if board.get("state") == "ok":
            mv = board.get("mv")
    if not mv:
        return _row("battery", name, HARDWARE, UNKNOWN,
                    "No reading. It is read through the motor board.")
    try:
        import motor_bridge as mb
        state, msg = mb.battery_state(mv / 1000.0)
    except Exception:                                  # noqa: BLE001
        return _row("battery", name, HARDWARE, UNKNOWN, f"{mv / 1000.0:.2f} V")
    return _row("battery", name, HARDWARE,
                {"ok": ON, "low": WARN, "high": WARN, "critical": FAULT}.get(state, UNKNOWN),
                msg)


def gimbal_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Gimbal"
    if _real_console(f, con) and isinstance(con["snap"].get("gimbal"), dict):
        g = con["snap"]["gimbal"]
        if g.get("ok") and g.get("pan") is not None:
            return _row("gimbal", name, HARDWARE, ON,
                        f"Pan {float(g['pan']):.0f} deg, tilt {float(g.get('tilt') or 0):.0f} deg.")
        return _row("gimbal", name, HARDWARE, FAULT,
                    "The AMR software has it, but it is not reporting a position.")
    if f.get("gimbal_net"):
        return _row("gimbal", name, HARDWARE, ON,
                    "Its server answers on the Pi. This run is not using it."
                    if console_live(con) else "Its server answers on the Pi.")
    # None is "has not been looked at", which must not read as "is not there".
    if f.get("gimbal_net") is None:
        return _row("gimbal", name, HARDWARE, UNKNOWN, "Not checked yet.")
    ports = f.get("serial") or []
    if ports:
        # Not opened: a stray write to an unknown serial device could be anything.
        return _row("gimbal", name, HARDWARE, UNKNOWN,
                    f"A USB serial adapter is plugged in ({os.path.basename(ports[0])}). "
                    "It may be the gimbal.")
    return _row("gimbal", name, HARDWARE, OFF,
                "Not connected. Nothing on USB and no server on the Pi.")


def camera_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Camera"
    if _real_console(f, con) and isinstance(con["snap"].get("camera"), dict):
        c = con["snap"]["camera"]
        quiet = c.get("quiet_s")
        if quiet is None or quiet > 3.0:
            return _row("camera", name, HARDWARE, FAULT,
                        "The AMR software has it, but no frames are arriving.")
        return _row("camera", name, HARDWARE, ON, f"Streaming, {int(c.get('frames') or 0)} frames.")
    if "usb_camera" not in f:
        # Not looked at yet, which is not the same as "cannot be read" (CLAUDE.md 42.3).
        return _row("camera", name, HARDWARE, UNKNOWN, "Not checked yet.")
    usb = f.get("usb_camera")
    if usb is None:
        return _row("camera", name, HARDWARE, UNKNOWN, "Cannot read USB on this computer.")
    if usb:
        return _row("camera", name, HARDWARE, ON, "Connected by USB. This run is not using it."
                    if console_live(con) else "Connected by USB.")
    return _row("camera", name, HARDWARE, OFF, "Not connected.")


def jetson_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Jetson"
    bits = [f"Up {_duration(f.get('uptime_s'))}"] if f.get("uptime_s") is not None else ["Up"]
    if f.get("temp_c") is not None:
        bits.append(f"{f['temp_c']:.0f} C")
    free = f.get("ssd_free_gb")
    if free is not None:
        bits.append(f"{free:.0f} GB free")
    state = WARN if free is not None and free < SSD_LOW_GB else ON
    return _row("jetson", name, SOFTWARE, state, ", ".join(bits) + ".")


def node_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "AMR software"
    procs = f.get("procs")
    if "sim" in (procs or {}) and console_live(con):
        return _row("node", name, SOFTWARE, WARN, "The SIMULATOR is running, not the real AMR.")
    if console_live(con) and not _real_console(f, con):
        return _row("node", name, SOFTWARE, WARN,
                    "A console answers, but the AMR software is not seen on this machine.")
    if console_live(con):
        mode = str(con["snap"].get("mode") or "?")
        return _row("node", name, SOFTWARE, ON,
                    f"Running, mode {mode}. " + ("Motors ARMED." if _armed(f)
                                                 else "Motors disabled."))
    if con.get("stream") == "locked":
        return _row("node", name, SOFTWARE, WARN, "Running, but its console wants a token.")
    if procs is None:
        if con.get("stream") in ("down", None):
            return _row("node", name, SOFTWARE, OFF, "Not answering.")
        return _row("node", name, SOFTWARE, UNKNOWN, "Cannot read processes on this computer.")
    if "node" in procs:
        if con.get("snap") is not None:
            return _row("node", name, SOFTWARE, FAULT,
                        f"Running, but it stopped publishing {_duration(con.get('age_s'))} ago.")
        return _row("node", name, SOFTWARE, WARN, "Starting up. Its console is not answering yet.")
    return _row("node", name, SOFTWARE, OFF, "Not running. Start it with ./run_tank.sh")


def safety_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Safety"
    if not console_live(con):
        return _row("safety", name, SOFTWARE, OFF, "Only known while the AMR software runs.")
    state, reasons = _reasons(con["snap"])
    why = (": " + ", ".join(reasons)) if reasons else ""
    if state == "ok":
        return _row("safety", name, SOFTWARE, ON, "OK. Nothing is holding the AMR.")
    if state in (STATE_ESTOP, STATE_ODOM, STATE_SCAN, STATE_DIVERGED):
        return _row("safety", name, SOFTWARE, FAULT, f"Stopped: {state}{why}")
    if state:
        return _row("safety", name, SOFTWARE, WARN, f"{state}{why}")
    return _row("safety", name, SOFTWARE, UNKNOWN, "Not reported yet.")


def pose_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Position (FAST-LIO)"
    procs = f.get("procs")
    if _real_console(f, con) and con["snap"].get("lidar") is not False:
        state, reasons = _reasons(con["snap"])
        if state == STATE_ODOM or STATE_ODOM in reasons:
            return _row("pose", name, SOFTWARE, FAULT, "FAST-LIO has gone quiet. The AMR is held.")
        if state == STATE_DIVERGED or STATE_DIVERGED in reasons:
            return _row("pose", name, SOFTWARE, FAULT,
                        "The position jumped. Stop and restart FAST-LIO.")
        return _row("pose", name, SOFTWARE, ON, "Live, and the AMR software is using it.")
    if procs is None:
        return _row("pose", name, SOFTWARE, UNKNOWN, "Cannot read processes on this computer.")
    if "fastlio" in procs:
        # A process alive is all that can be seen from here with no ROS. FAST-LIO
        # has gone silent with the process up before (CLAUDE.md 39.4), and the pose
        # can start 1.3 s late (MID360_PLAN 5), so this does not claim more.
        return _row("pose", name, SOFTWARE, ON,
                    "FAST-LIO is running. Its output is not checked here.")
    if {"livox", "l2"} & set(procs):
        return _row("pose", name, SOFTWARE, WARN, "The LiDAR driver is up but FAST-LIO is not.")
    if _real_console(f, con):
        return _row("pose", name, SOFTWARE, OFF,
                    "Not running. Hand driving on wheel position only.")
    return _row("pose", name, SOFTWARE, OFF, "Not running.")


def cloud_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "3-D map"
    if not console_live(con):
        return _row("cloud", name, SOFTWARE, OFF, "Only runs with the AMR software.")
    c = con["snap"].get("cloud")
    if not isinstance(c, dict):
        return _row("cloud", name, SOFTWARE, OFF, "Off in this run.")
    if c.get("full"):
        return _row("cloud", name, SOFTWARE, WARN, f"Full at {int(c.get('vox') or 0):,} points.")
    return _row("cloud", name, SOFTWARE, ON,
                f"{int(c.get('vox') or 0):,} points from {int(c.get('scans') or 0):,} scans.")


def twin_row(f: Dict[str, Any], con: Dict[str, Any]) -> Dict[str, str]:
    name = "Digital twins"
    up = f.get("twin_up")
    if up is None:
        return _row("twin", name, SOFTWARE, UNKNOWN, "Not checked yet.")
    if up:
        return _row("twin", name, SOFTWARE, ON, "Answering.")
    return _row("twin", name, SOFTWARE, OFF, "Not running. ./run_tank.sh starts it.")


ROWS = (lidar_row, encoders_row, board_row, battery_row, gimbal_row, camera_row,
        node_row, safety_row, pose_row, cloud_row, twin_row, jetson_row)


def build_rows(facts: Dict[str, Any], console: Dict[str, Any]) -> List[Dict[str, str]]:
    return [fn(facts, console) for fn in ROWS]


# -- gathering ---------------------------------------------------------------

class Demand:
    """Is anyone looking? The one thing that decides whether anything here does any work.
    Waiting is a blocked lock with no timeout, so a sleeping thread costs no wakeups."""

    def __init__(self, window_s: float = DEMAND_WINDOW_S):
        self.window_s = window_s
        self._last: Optional[float] = None
        self._cond = threading.Condition()

    def touch(self) -> bool:
        """Someone asked. True if everything was asleep until now."""
        with self._cond:
            was_asleep = not self.active()
            self._last = time.monotonic()
            self._cond.notify_all()
        return was_asleep

    def active(self) -> bool:
        return self._last is not None and time.monotonic() - self._last <= self.window_s

    def wait_for_someone(self, stop: threading.Event) -> None:
        with self._cond:
            while not self.active() and not stop.is_set():
                self._cond.wait()

    def release(self) -> None:
        """Wake the sleepers so they can see they were told to stop."""
        with self._cond:
            self._cond.notify_all()


def _lower_my_priority() -> None:
    """Give way to the control loop, for this THREAD only. Linux treats this as per thread,
    so the main thread keeps normal priority, and it is the main thread that starts
    run_tank.sh. A child inherits the nice value of the thread that forked it, and a low
    priority passed down to the control node would starve the very loop this protects.
    That is also why tools/amr-status.service has no Nice= and no CPUQuota=."""
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), WORKER_NICE)
    except (OSError, AttributeError):
        pass


class Prober:
    """The direct checks, on their own thread, and only while someone is looking. The server
    only ever reads the last finished dict, so a slow check can never hold up an answer."""

    def __init__(self, *, iface: str = LIDAR_IFACE, lidar_ip: str = LIDAR_IP,
                 twin_url: str = TWIN_URL, console_url: str = CONSOLE_URL,
                 gimbal_host: str = GIMBAL_HOST, gimbal_port: int = GIMBAL_PORT,
                 demand: Optional[Demand] = None):
        self.iface, self.lidar_ip = iface, lidar_ip
        self.twin_url, self.console_url = twin_url, console_url
        self.gimbal_host, self.gimbal_port = gimbal_host, gimbal_port
        self.demand = demand or Demand()
        self.facts: Dict[str, Any] = {}
        self.t_done: Optional[float] = None
        self.native_id: Optional[int] = None
        self._fresh = threading.Event()
        self._stop = threading.Event()
        self._rx: Optional[Tuple[float, int]] = None
        self._thread = threading.Thread(target=self._run, name="amr-status-probe",
                                        daemon=True)

    def start(self) -> "Prober":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.demand.release()

    def wait_fresh(self, seconds: float) -> None:
        self._fresh.wait(seconds)

    def _rx_rate(self, now: float) -> Optional[float]:
        rx = read_rx_bytes(self.iface)
        if rx is None:
            self._rx = None
            return None
        if self._rx is None:
            # Just woken. A rate needs two readings, and the first answer is waiting for this.
            self._stop.wait(0.25)
            first, now = (now, rx), time.monotonic()
            self._rx, rx = first, read_rx_bytes(self.iface) or rx
        prev, self._rx = self._rx, (now, rx)
        return max(0.0, (rx - prev[1]) / (now - prev[0])) if now > prev[0] else None

    def _link(self, f: Dict[str, Any], now: float) -> None:
        f["lidar_link"] = read_link(self.iface)
        rate = self._rx_rate(now)
        if rate is not None:
            f["lidar_rx_bps"] = rate

    def _net(self, f: Dict[str, Any]) -> None:
        # Data arriving already proves it answers, so only ping when it is quiet.
        rx = f.get("lidar_rx_bps")
        if f.get("lidar_link") and (rx is None or rx < LIDAR_STREAM_MIN_BPS):
            f["lidar_ping"] = ping(self.lidar_ip)
        else:
            f["lidar_ping"] = None
        f["twin_up"] = answers(self.twin_url, "/api/links")
        f["console_port_open"] = tcp_open(*_hostport(self.console_url))

    def _board(self, f: Dict[str, Any]) -> None:
        procs = f.get("procs") or {}
        # While the node runs its own report is the truth and the bus is its own,
        # so this does not even look at it.
        if "node" in procs and "--no-board" not in procs["node"]:
            f["board"] = {"state": "busy", "by": ["AMR software"]}
        else:
            f["board"] = read_board()

    def _rare(self, f: Dict[str, Any]) -> None:
        f["serial"] = read_serial_ports()
        f["usb_camera"] = read_usb_camera()
        f.update(read_machine())
        f["gimbal_net"] = tcp_open(self.gimbal_host, self.gimbal_port)

    def _publish(self, facts: Dict[str, Any]) -> None:
        # A NEW dict every time, so a reader sees one whole cycle.
        self.facts = dict(facts)
        self.t_done = time.monotonic()
        self._fresh.set()

    def _run(self) -> None:
        self.native_id = threading.get_native_id()
        _lower_my_priority()
        facts: Dict[str, Any] = {}
        next_procs = next_net = next_board = next_rare = 0.0
        while not self._stop.is_set():
            if not self.demand.active():
                # Everything known is about to be old, so none of it survives the sleep.
                self._fresh.clear()
                self.demand.wait_for_someone(self._stop)
                if self._stop.is_set():
                    return
                facts, self._rx = {}, None
                next_procs = next_net = next_board = next_rare = 0.0
            now = time.monotonic()
            try:
                self._link(facts, now)
                if now >= next_procs:
                    facts["procs"] = read_procs()
                    next_procs = now + PROCS_S
                self._publish(facts)
                # The board before the network checks, which can take a second or two
                # (a ping, two connects), so the battery is the first thing to show.
                if now >= next_board:
                    self._board(facts)
                    next_board = now + BOARD_S
                    self._publish(facts)
                if now >= next_net:
                    self._net(facts)
                    next_net = now + NET_S
                if now >= next_rare:
                    self._rare(facts)
                    next_rare = now + RARE_S
                self._publish(facts)
            except Exception as e:                     # noqa: BLE001
                # Never die silently: the age check turns a stuck thread into
                # `unknown` rows, and this says why in the service log.
                print(f"amr_status: probe failed: {e!r}", flush=True)
            self._stop.wait(LINK_S)

    def read(self) -> Dict[str, Any]:
        """The last facts, or nothing at all if they are too old to mean anything."""
        if self.t_done is None or time.monotonic() - self.t_done > PROBE_STALE_S:
            return {}
        return self.facts


CONSOLE_STREAM_PATH = "/ws?maps=0&readonly=1"     # state frames only, commands refused
CONSOLE_SILENT_S = 3.0
MAX_FRAME_BYTES = 1 << 20
# The console sends 10 frames a second and the app asks once. So this reads them as one
# batch a second and keeps the newest: one wakeup where ten would do nothing more. The
# kernel holds the others meanwhile (10 frames of about 3 kB, against a receive buffer of at
# least 128 kB). Under CONSOLE_STALE_S, so a healthy console never reads as stale.
CONSOLE_NAP_S = 0.9


def _next_frame(buf: bytearray) -> "Optional[Tuple[bool, int, bytes, int]]":
    """(fin, opcode, payload, bytes used) for the frame at the front, or None if it has not
    all arrived. A server's frames are never masked. Raises ValueError on an absurd size."""
    if len(buf) < 2:
        return None
    fin, op, size, at = bool(buf[0] & 0x80), buf[0] & 0x0F, buf[1] & 0x7F, 2
    if size >= 126:
        extra = 2 if size == 126 else 8
        if len(buf) < at + extra:
            return None
        size, at = int.from_bytes(buf[at:at + extra], "big"), at + extra
    if size > MAX_FRAME_BYTES:
        raise ValueError("frame too large")
    if len(buf) < at + size:
        return None
    return fin, op, bytes(buf[at:at + size]), at + size


def follow_console(base: str, on_state: "Callable[[bytes], None]",
                   keep_going: "Callable[[], bool]") -> str:
    """Follow the console's state stream until it ends or nobody is looking. Returns why:

        down    nothing answered         locked   the console wants a token
        no-ws   it answered, no stream   closed   the stream was closed
        silent  nothing for 3 s          idle     nobody is looking any more
        bad     a frame too large to be ours

    The same connection as twin_server.stream_console, written again here because importing
    that costs 10.7 MB. tests/test_amr_status.py runs this against the real webserver.py.
    It reads only: the only frames it ever sends are a pong and a close, and the connection
    asks for readonly=1, so the robot refuses any command on it anyway.
    """
    host, port = _hostport(base)
    try:
        sock = socket.create_connection((host, port), timeout=1.0)
    except OSError:
        return "down"
    try:
        key = binascii.b2a_base64(os.urandom(16), newline=False).decode("ascii")
        sock.sendall((f"GET {CONSOLE_STREAM_PATH} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                      "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
                     .encode("ascii"))
        sock.settimeout(CONSOLE_SILENT_S)
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk or len(buf) > 16384:
                return "no-ws"
            buf += chunk
        head, _, rest = bytes(buf).partition(b"\r\n\r\n")
        buf = bytearray(rest)
        status = head.split(b"\r\n", 1)[0].split()
        code = status[1] if len(status) > 1 else b""
        if code in (b"401", b"403"):
            return "locked"
        if code != b"101":
            return "no-ws"
        parts = []
        while keep_going():
            newest = None
            while True:
                frame = _next_frame(buf)
                if frame is None:
                    break
                fin, op, data, used = frame
                del buf[:used]
                if op == 0x8:
                    return "closed"
                if op == 0x9:                   # a pong, masked with zeros as a client must
                    sock.sendall(bytes((0x8A, 0x80 | len(data), 0, 0, 0, 0)) + data)
                elif op == 0x1:
                    parts = [data]
                elif op == 0x0 and parts:
                    parts.append(data)
                else:
                    parts = []                  # a map frame from an older console
                if fin and parts:
                    # Only state frames count. The `hello` that opens a connection must not
                    # satisfy anyone waiting to know the state, and is not parsed to find out.
                    if b'"state"' in parts[0][:32]:
                        newest = b"".join(parts)
                    parts = []
            if newest is not None:
                on_state(newest)
                time.sleep(CONSOLE_NAP_S)
            chunk = sock.recv(65536)
            if not chunk:
                return "closed"
            buf += chunk
        try:
            sock.sendall(bytes((0x88, 0x82, 0, 0, 0, 0, 0x03, 0xE8)))    # close, 1000
        except OSError:
            pass
        return "idle"
    except socket.timeout:
        return "silent"
    except ValueError:
        return "bad"
    except (ConnectionError, OSError):
        return "closed"
    finally:
        try:
            sock.close()
        except OSError:
            pass


class ConsoleWatch:
    """The console's state, while someone is looking and not otherwise. Asleep it holds no
    connection, so the control node has one client fewer to serve (webserver.py encodes a
    snapshot for each one, at 10 Hz, inside the node's own process)."""

    RETRY_S = 1.0

    def __init__(self, base: str = CONSOLE_URL, demand: Optional[Demand] = None):
        self.base = base
        self.demand = demand or Demand()
        self.stream = "idle"
        self.snap: Optional[Dict[str, Any]] = None
        self.t_snap: Optional[float] = None
        self.mv: Optional[int] = None
        self.t_mv: Optional[float] = None
        self._raw: Optional[bytes] = None
        self._t_raw = 0.0
        self._parsed: Optional[bytes] = None
        self._settled = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="amr-status-console",
                                        daemon=True)

    def start(self) -> "ConsoleWatch":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.demand.release()

    def wait_settled(self, seconds: float) -> None:
        self._settled.wait(seconds)

    def _on_text(self, payload: bytes) -> None:
        # Kept as bytes, and only ever parsed by whoever asks, in read().
        self._raw, self._t_raw, self.stream = payload, time.monotonic(), "live"
        self._settled.set()

    def _forget(self) -> None:
        self._raw = self._parsed = self.snap = self.t_snap = self.mv = self.t_mv = None

    def _run(self) -> None:
        _lower_my_priority()
        while not self._stop.is_set():
            if not self.demand.active():
                self._settled.clear()
                self.stream = "idle"
                self._forget()
                self.demand.wait_for_someone(self._stop)
                if self._stop.is_set():
                    return
            why = follow_console(self.base, self._on_text,
                                 lambda: self.demand.active() and not self._stop.is_set())
            self.stream = why
            self._settled.set()
            if why in ("down", "locked", "no-ws"):
                self._forget()
            if why != "idle":
                self._stop.wait(self.RETRY_S)

    def read(self) -> Dict[str, Any]:
        raw, t_raw = self._raw, self._t_raw
        if raw is not None and raw is not self._parsed:
            self._parsed = raw
            try:
                msg = json.loads(raw)
            except ValueError:
                msg = None
            if isinstance(msg, dict) and msg.get("type") == "state":
                self.snap, self.t_snap = msg, t_raw
                mv = msg.get("battery_mv")
                if isinstance(mv, (int, float)) and mv > 0:
                    self.mv, self.t_mv = int(mv), t_raw
        now = time.monotonic()
        return {"stream": self.stream, "snap": self.snap,
                "age_s": None if self.t_snap is None else now - self.t_snap,
                "mv": self.mv,
                "mv_age_s": None if self.t_mv is None else now - self.t_mv}


# -- start and stop ----------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def why_it_failed(log_path: str) -> str:
    """The line of a launcher's output that says why it quit. run_tank.sh's own `die`
    prints FAILED: and a reason, and that is written for a person already."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 8192))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return "It stopped straight away, and left no log."
    lines = [_ANSI.sub("", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    for ln in reversed(lines):
        if "FAILED" in ln:
            return ln[:200]
    return (lines[-1][:200] if lines else "It stopped straight away, and said nothing.")


class RunControl:
    """Starts and stops ./run_tank.sh the way a person at a terminal does.

    NEVER BLOCKS THE ANSWER. Both act and return at once; the app watches `state` go
    by on its next polls. A stop that takes 20 s must not look like a dead server.
    """

    STOP_WAIT_S = 20.0      # the same wait as tools/mid360/amr_stop.sh
    START_WAIT_S = 45.0     # --lidar none is up in 5 s (CLAUDE.md 40), this is a ceiling
    FAILURE_SHOWN_S = 120.0

    def __init__(self, *, script: Optional[str] = None, enabled: bool = True,
                 log_dir: Optional[str] = None,
                 scan: Callable[[], Optional[Dict[str, Tuple[int, List[str]]]]] = scan_procs,
                 bus_users: Callable[[], List[str]] = board_users):
        self.script = script or os.path.join(HERE, "run_tank.sh")
        self.enabled = enabled
        self.log_dir = log_dir or os.path.join(HERE, "logs")
        self._scan, self._bus_users = scan, bus_users
        self._lock = threading.Lock()
        self.op: Optional[str] = None           # None, "starting" or "stopping"
        self.t_op = 0.0
        self.proc: Any = None                   # the launcher, a subprocess.Popen
        self.failure: Optional[str] = None
        self.t_failure = 0.0

    def _fail(self, why: str) -> None:
        self.failure, self.t_failure = why, time.monotonic()

    def _running(self) -> Optional[int]:
        """The pid of what holds the console, the node or the simulator, if any."""
        found = self._scan() or {}
        for role in ("node", "sim"):
            if role in found:
                return found[role][0]
        return None

    def start(self, drive: bool) -> Tuple[bool, str]:
        with self._lock:
            if self.op:
                return False, f"Already {self.op}."
            if self._scan() is None:
                return False, "Cannot see what is running on this computer."
            if self._running() is not None:
                return False, "The AMR software is already running."
            # A bench script timing the board must not get a second driver on its bus,
            # and with --drive a second program that can move the wheels.
            users = self._bus_users()
            if users:
                return False, f"{', '.join(users)} has the motor board. Stop that first."
            if not os.path.isfile(self.script):
                return False, f"There is no {os.path.basename(self.script)} here."
            os.makedirs(self.log_dir, exist_ok=True)
            log_path = os.path.join(self.log_dir, "app_start_"
                                    + time.strftime("%Y-%m-%d_%H-%M-%S") + ".log")
            # Only this one flag can ever be added. Nothing from the request reaches the
            # command line.
            cmd = [self.script] + (["--drive"] if drive else [])
            import subprocess
            try:
                with open(log_path, "wb") as log:
                    self.proc = subprocess.Popen(
                        cmd, cwd=os.path.dirname(self.script), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                return False, f"Could not start it: {e}"
            self.op, self.t_op, self.failure = "starting", time.monotonic(), None
            threading.Thread(target=self._watch_start, args=(self.proc, log_path),
                             daemon=True).start()
            return True, "Starting."

    def _watch_start(self, proc: Any, log_path: str) -> None:
        """Reaps the launcher, and turns an early exit into a reason for the app."""
        code = proc.wait()
        with self._lock:
            if self.op == "starting":
                self.op = None
                if code != 0:
                    self._fail(why_it_failed(log_path))
            if self.proc is proc:
                self.proc = None

    def stop(self) -> Tuple[bool, str]:
        with self._lock:
            if self.op == "stopping":
                return False, "Already stopping."
            pid = self._running()
            if pid is None and self.proc is not None:
                pid = self.proc.pid             # started, not at the node yet
            if pid is None:
                return False, "Nothing is running."
            try:
                os.kill(pid, signal.SIGINT)     # Ctrl-C and nothing else. See the header.
            except OSError as e:
                return False, f"Could not stop it: {e}"
            self.op, self.t_op, self.failure = "stopping", time.monotonic(), None
            threading.Thread(target=self._watch_stop, args=(pid,), daemon=True).start()
            return True, "Stopping."

    def _alive(self, pid: int) -> bool:
        proc = self.proc
        if proc is not None and proc.pid == pid:
            return proc.poll() is None
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _watch_stop(self, pid: int) -> None:
        deadline = time.monotonic() + self.STOP_WAIT_S
        while time.monotonic() < deadline:
            if not self._alive(pid):
                with self._lock:
                    self.op = None
                return
            time.sleep(0.1)
        with self._lock:
            self.op = None
            # 16.12: the board can outlive every piece of software, and this cannot
            # know it stopped. It says so rather than sending something stronger.
            self._fail("STILL RUNNING after Ctrl-C. Cut motor power and check the Jetson.")

    def read(self, facts: Dict[str, Any], console: Dict[str, Any]) -> Dict[str, Any]:
        """What the app needs to draw its buttons."""
        procs = facts.get("procs")
        now = time.monotonic()
        with self._lock:
            if self.op == "starting" and (console_live(console)
                                          or now - self.t_op > self.START_WAIT_S):
                if not console_live(console):
                    self._fail("It did not come up in time. Check the Jetson.")
                self.op = None
            op = self.op
            failure = self.failure if now - self.t_failure <= self.FAILURE_SHOWN_S else None
        running = bool(procs) and bool({"node", "sim"} & set(procs))
        if op:
            state = op
        elif procs is None:
            state = "unknown"
        elif running:
            state = "running"
        else:
            state = "stopped"
        return {"control": self.enabled and procs is not None, "state": state,
                "armed": _armed(facts) if "node" in (procs or {}) else None,
                "message": failure}


# -- the answer --------------------------------------------------------------

def build_status(facts: Dict[str, Any], console: Dict[str, Any], *,
                 console_port: int = 8080, twin_port: int = 8090,
                 run: Optional[RunControl] = None,
                 now: Optional[float] = None) -> Dict[str, Any]:
    locked = console.get("stream") == "locked"
    map_up = console_live(console) or locked or bool(facts.get("console_port_open"))
    return {
        "v": 1,
        "t": round(time.time() if now is None else now, 3),
        "host": socket.gethostname(),
        "rows": build_rows(facts, console),
        "links": {"map": {"port": console_port, "up": map_up, "locked": locked},
                  "twin": {"port": twin_port, "up": bool(facts.get("twin_up"))}},
        "simulated": "sim" in (facts.get("procs") or {}),
        "run": run.read(facts, console) if run else {"control": False, "state": "unknown",
                                                     "armed": None, "message": None},
    }


class TinyServer:
    """Just enough HTTP for one app asking once a second. http.server would cost 6.4 MB
    (measured) and a thread for every request, for parsing this does not need.

    One thread, blocked in accept() between requests, so no wakeups when nobody asks. Each
    request is handled before the next is taken, which is fine: the answers come from memory,
    and a client that sends half a request is dropped after READ_S.
    """

    READ_S = 2.0
    MAX_HEAD = 8192
    MAX_BODY = 4096
    REASONS = {200: "OK", 202: "Accepted", 400: "Bad Request", 403: "Forbidden",
               404: "Not Found", 405: "Method Not Allowed", 409: "Conflict",
               415: "Unsupported Media Type"}

    def __init__(self, host: str, port: int, prober: Any, console: Any, run: Optional[RunControl],
                 demand: Demand, console_port: int, twin_port: int):
        self.prober, self.console, self.run, self.demand = prober, console, run, demand
        self.console_port, self.twin_port = console_port, twin_port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(8)
        self.server_address = self._sock.getsockname()
        self._stopping = False

    def serve_forever(self) -> None:
        while not self._stopping:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            try:
                if not self._stopping:
                    conn.settimeout(self.READ_S)
                    self._one(conn)
            except (OSError, ValueError):
                pass                            # a client that went away, or that sent nonsense
            finally:
                conn.close()

    def shutdown(self) -> None:
        self._stopping = True
        try:                                    # accept() has no timeout, so knock to wake it
            socket.create_connection(self.server_address[:2], timeout=1.0).close()
        except OSError:
            pass

    def server_close(self) -> None:
        self._sock.close()

    def _one(self, conn: socket.socket) -> None:
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(2048)
            if not chunk or len(data) > self.MAX_HEAD:
                return
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        words = lines[0].split(" ")
        if len(words) != 3:
            return self._send(conn, 400, {"ok": False, "reason": "not HTTP"})
        method, path = words[0], words[1].split("?", 1)[0]
        headers = {}
        for line in lines[1:]:
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        if method == "GET":
            if path != "/api/status":
                return self._send(conn, 404, {"ok": False, "reason": "try /api/status"})
            return self._send(conn, 200, self._status())
        if method == "POST" and path == "/api/run":
            code, reply = self._run_action(conn, headers, body)
            return self._send(conn, code, reply)
        return self._send(conn, 405, {"ok": False, "reason": "only POST /api/run changes anything"})

    def _status(self) -> Dict[str, Any]:
        if self.demand.touch():
            # The first request after a sleep. Worth a moment, or it answers "unknown" for
            # things that are perfectly well known a fraction of a second later.
            self.prober.wait_fresh(0.5)
            self.console.wait_settled(0.4)
        return build_status(self.prober.read(), self.console.read(),
                            console_port=self.console_port, twin_port=self.twin_port, run=self.run)

    def _run_action(self, conn: socket.socket, headers: Dict[str, str],
                    body: bytes) -> Tuple[int, Dict[str, Any]]:
        run = self.run
        if run is None or not run.enabled:
            return 403, {"ok": False, "reason": "started with --no-control"}
        # Not a simple request, so a web page someone has open on this network cannot send
        # one with fetch(): the browser would have to ask first, and nothing here says yes.
        # There is deliberately no password (Pranav, 2026-11-04), so this is what stops any
        # page anyone happens to be reading from arming the motors.
        if headers.get("content-type", "").split(";")[0].strip() != "application/json":
            return 415, {"ok": False, "reason": "send application/json"}
        try:
            size = int(headers.get("content-length") or 0)
            if not 0 < size <= self.MAX_BODY:
                raise ValueError
            while len(body) < size:
                chunk = conn.recv(2048)
                if not chunk:
                    raise ValueError
                body += chunk
            msg = json.loads(body[:size])
            action = msg["action"]
        except (ValueError, KeyError, TypeError):
            return 400, {"ok": False, "reason": 'send {"action": "start"} or "stop"'}
        if action == "start":
            # `is True`, so that only the app's explicit yes can arm, never "false" or 1.
            ok, reason = run.start(drive=msg.get("drive") is True)
        elif action == "stop":
            ok, reason = run.stop()
        else:
            return 400, {"ok": False, "reason": "action is start or stop"}
        return (202 if ok else 409), {"ok": ok, "reason": reason}

    def _send(self, conn: socket.socket, code: int, obj: Any) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        conn.sendall((f"HTTP/1.1 {code} {self.REASONS.get(code, 'OK')}\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      f"Content-Length: {len(body)}\r\n"
                      "Cache-Control: no-store\r\nConnection: close\r\n\r\n")
                     .encode("ascii") + body)


def make_server(*, host: str = "0.0.0.0", port: int = PORT, prober: Any = None, console: Any = None,
                run: Optional[RunControl] = None, demand: Optional[Demand] = None,
                console_port: int = 8080, twin_port: int = 8090) -> TinyServer:
    demand = demand or Demand()
    return TinyServer(host, port, prober or Prober(demand=demand),
                      console or ConsoleWatch(demand=demand), run, demand,
                      console_port, twin_port)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="What is online on the AMR, and start and stop.")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--console", default=CONSOLE_URL, help="the AMR map's address")
    ap.add_argument("--twin", default=TWIN_URL, help="the twin server's address")
    ap.add_argument("--iface", default=LIDAR_IFACE, help="the LiDAR's network port")
    ap.add_argument("--lidar-ip", default=LIDAR_IP)
    ap.add_argument("--gimbal-host", default=GIMBAL_HOST)
    ap.add_argument("--no-control", action="store_true",
                    help="status only: the app cannot start or stop anything")
    ap.add_argument("--run-script", default="",
                    help="what start runs, for testing. Default: run_tank.sh beside this file")
    a = ap.parse_args()

    # 40.3: a process started in the background inherits SIGINT ignored, its children
    # inherit that across exec, and then a stop can never reach the AMR software. A
    # handler here is reset to the default across exec, so start always gets a stoppable
    # child however this process was launched.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    demand = Demand()
    prober = Prober(iface=a.iface, lidar_ip=a.lidar_ip, twin_url=a.twin.rstrip("/"),
                    console_url=a.console.rstrip("/"), gimbal_host=a.gimbal_host,
                    demand=demand).start()
    console = ConsoleWatch(a.console.rstrip("/"), demand=demand).start()
    run = RunControl(script=a.run_script or None, enabled=not a.no_control)
    srv = make_server(port=a.port, prober=prober, console=console, run=run, demand=demand,
                      console_port=_hostport(a.console, 8080)[1],
                      twin_port=_hostport(a.twin, 8090)[1])
    print(f"amr_status: on port {a.port}, asleep until someone asks, start and stop "
          f"{'OFF' if a.no_control else 'on'}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        prober.stop()
        console.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
