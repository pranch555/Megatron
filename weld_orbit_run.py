"""weld_orbit_run.py - lock the camera on a weld, drive round it, capture from every side.

    cd /mnt/ssd/Megatron-weld
    PY=/mnt/ssd/tank_venv/bin/python

    # 1. PLAN: numbers only, nothing moves, no hardware needed. 50 cm from
    #    the weld (Pranav, 2026-10-05); it says what to focus the lens at.
    $PY weld_orbit_run.py --mode plan --radius-m 0.5 --zone-side 0.30

    # 2. SIM: the whole orbit against a simulated AMR, gimbal and a RENDERED
    #    camera, with the image lock. --tilt-zero 12 stands in for the camera
    #    pitched down on its bracket, which 50 cm needs (the plan says why).
    $PY weld_orbit_run.py --mode orbit --sim --weld 0 0 --radius-m 0.5 \
        --tilt-zero 12 --zone-side 0.30

    # 3. BORESIGHT: once per camera mounting. AMR parked, a printed ArUco
    #    marker centred on a point taped 0.50 m to the AMR's LEFT, square to
    #    its centre (the plan prints the distance; it is where the weld sits
    #    in the orbit, so the marker is in focus and the camera looks
    #    sideways, clear of the LiDAR mast).
    $PY weld_orbit_run.py --mode boresight --weld-left 0.50 --write

    # 4. TRACK: the gimbal locks and shoots; YOU drive (console, MANUAL)
    $PY weld_orbit_run.py --mode track --weld-left 0.50 --radius-m 0.5

    # 5. ORBIT: the scripted lap. Park the AMR with the weld 0.50 m to its
    #    left, square to its centre: that is ON the circle and on heading.
    $PY weld_orbit_run.py --mode orbit --weld-left 0.50 --radius-m 0.5

    # 6. STOP AND SHOOT: the same lap, stopping every 45 deg for 0.6 s
    $PY weld_orbit_run.py --mode orbit --weld-left 0.50 --radius-m 0.5 \
        --station-deg 45 --pause-s 0.6

THE IMAGE LOCK (weld_lock.py), on unless --no-vision. The aim from the pose
alone is a few degrees off at this lens (taped weld position, unmeasured
zeros, backlash, pose drift). So every frame is unwarped to a top-down view
of the floor round the weld and matched against the one taken at lock time;
the gimbal aims at the weld the CAMERA sees, the circle is centred on it (so
the distance, and the focus, holds), the AMR STOPS whenever it is lost, and a
picture is only taken when the weld is measured within --vision-aim-tol of
the middle. Rendered-camera sim at 50 cm with the tape 2.9 cm out and the
zeros 1 deg out: weld 32-40 px off centre at the median shot against 330
without it (tests/test_weld_lock.py).

THE LIVE PAGE, http://<jetson>:8092/ (the URLs are printed). See what the
camera sees and where the lock is. CLICK THE WELD to lock onto it; without a
click the lock holds whatever was at the TAPED position. In --mode orbit on
hardware the AMR does not move until you press Start there (or Enter in this
terminal); --no-confirm skips that.

THE LIGHT on the gimbal (--light 0-255, default full) comes on before the
lock is taken and goes off when the run ends, however it ends. The Pi must
run the gimbal_server.py from this branch (2026-10-05) or later; an older one
refuses the command and this program says so.

HARDWARE IT EXPECTS (all on, before any mode but plan and --sim):
  - the control node with its console on --node (default localhost:8080),
    started WITHOUT --gimbal: this program owns the gimbal for the run, and
    the node's own gimbal thread would fight it for the servo
  - gimbal_server.py on the Pi, --gimbal (default the Pi's Tailscale address)
  - the Blackfly on the Jetson's USB 3, with nothing else holding it
    (stop lens_view.py / focus_assist.py first)

WHAT DRIVES THE WHEELS. Only `--mode orbit`, and only through the console's
own MANUAL path: `set_mode MANUAL`, then a `drive` command every 50 ms. Every
command still passes through the node's safety layer (forward-arc stop at
0.30 m) and the 0.30 s MANUAL heartbeat, so if this program dies or hangs the
AMR stops by itself within 0.3 s. ESTOP on the console (Space) always wins,
and the mission aborts the moment the node leaves MANUAL. The rear is NOT
guarded by the safety layer; the orbit only drives forwards.

WHERE THE WELD IS. `--weld X Y` in the odom frame (read off the console), or
`--weld-ahead D`: the weld is D metres straight ahead of the AMR's chassis
centre as it stands now (tape it). Taught zones and zone tags replace both
(WELD_INSPECTION.md section 4).

THE RUN FOLDER (default /mnt/ssd/weld_captures/orbit_<stamp>/):
  meta.json      the weld, the orbit, the mount, the lens, the camera, the
                 config, and the outcome
  frames.jsonl   one line per saved frame: station, azimuth, pose and gimbal
                 angles at the shutter, where the weld should be in the image,
                 slant distance, aim error, sharpness, timestamps
  images/        s<station>_<burst>.pgm, the sensor's raw Bayer mosaic,
                 lossless, layout in meta.json camera.pixel_format (BayerBG8
                 while the camera is mounted upside down and each frame is
                 turned 180 deg, blackfly.CAMERA_UPSIDE_DOWN).
                 `weld_develop.py` makes PNGs of them.
  track.jsonl    the control log at 20 Hz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import colour_fusion as CF
import gimbal as GB
import weld_orbit as W

TICK_HZ = 20.0                  # the mission's rate; drive heartbeat is 0.30 s
DEFAULT_NODE = "http://localhost:8080"
DEFAULT_GIMBAL = "tcp://100.127.194.60:5557"   # the Pi on Tailscale, CLAUDE.md 28.2
MOUNT_PATH = "weld_camera_mount.json"
AIM_PATH = "weld_aim.json"      # lens_view.py "Record this aim"
OUT_DIR = "/mnt/ssd/weld_captures"
ARUCO_DICT = "DICT_4X4_50"


# ==========================================================================
# the camera mount for the BLACKFLY (not the D455's tank_camera_mount.json)
# ==========================================================================

def load_weld_mount(path: str = MOUNT_PATH) -> Tuple[CF.CameraMount, str]:
    """The Blackfly's pointing geometry, or the tape defaults and a warning.

    Same refusal of unknown keys as colour_fusion.load_mount (CLAUDE.md
    18.1: a stale name is still a valid name), but its OWN file:
    tank_camera_mount.json's tilt_zero 4.63 deg was measured for the D455
    and says nothing about the camera that is on the gimbal now.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            cal = json.load(f)
    except FileNotFoundError:
        return CF.CameraMount(), (f"no {path}: TAPE geometry and ZERO pan/tilt "
                                  f"offsets. Run --mode boresight first or the "
                                  f"weld may sit off centre by the unmeasured "
                                  f"zero (the D455's tilt zero was 4.6 deg).")
    known = set(CF.CameraMount.__dataclass_fields__)
    unknown = sorted(set(cal) - known - {"method", "measured", "notes",
                                         "residual_px", "target"})
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}")
    m = CF.CameraMount.from_dict(cal)
    return m, (f"{path}: pan zero {m.pan_zero_deg:+.2f}, tilt zero "
               f"{m.tilt_zero_deg:+.2f} deg, measured {cal.get('measured', '?')}")


# ==========================================================================
# the node: HTTP, so nothing in control_node_v3 changes
# ==========================================================================

class HttpNode:
    """/api/state and /api/cmd on the console's web server (webserver.py)."""

    def __init__(self, base: str, token: Optional[str] = None,
                 timeout_s: float = 0.4):
        self.base = base.rstrip("/")
        self.q = f"?token={token}" if token else ""
        self.timeout = timeout_s
        self.errors = 0

    def state(self) -> Optional[Dict]:
        try:
            with urllib.request.urlopen(f"{self.base}/api/state{self.q}",
                                        timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, OSError, ValueError):
            self.errors += 1
            return None

    def cmd(self, obj: Dict) -> bool:
        data = json.dumps(obj).encode()
        req = urllib.request.Request(f"{self.base}/api/cmd{self.q}", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return 200 <= r.status < 300
        except (urllib.error.URLError, OSError):
            self.errors += 1
            return False

    def cmd_ack(self, obj: Dict, timeout_s: float = 6.0) -> Dict:
        """POST /api/cmd?wait=1: the control loop's OWN answer (`ok`,
        `reason`), so a refused goal says why ("Can't go there: ..."). The
        console holds the request up to its CMD_WAIT_S (3 s) for the loop. An
        older console answers 202 "queued": reported as sent, not as taken."""
        data = json.dumps(obj).encode()
        sep = "&" if self.q else "?"
        req = urllib.request.Request(f"{self.base}/api/cmd{self.q}{sep}wait=1",
                                     data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                body = json.loads(r.read().decode() or "{}")
                if r.status == 202:
                    body.setdefault("reason", "queued: this console does not "
                                              "say whether the AMR took it")
                return body
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read().decode() or "{}")
            except ValueError:
                return {"ok": False, "reason": f"HTTP {e.code}"}
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.errors += 1
            return {"ok": False, "reason": f"no answer from the AMR's node: {e}"}


class StatePoller:
    """Polls the node at TICK_HZ on its own thread; keeps the newest snapshot
    and WHEN it changed (the node publishes at 10 Hz, so every second poll is
    a repeat and must not count as a fresh pose)."""

    def __init__(self, node):
        self.node = node
        self.snap: Optional[Dict] = None
        self.rx_t: Optional[float] = None
        self._key = None
        self._run = True
        self._lock = threading.Lock()
        self.history: deque = deque(maxlen=200)   # (rx_t, pose, v, w)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._run:
            s = self.node.state()
            now = time.monotonic()
            if s is not None and "pose" in s:
                p = s["pose"]
                key = (s.get("t"), p.get("x"), p.get("y"), p.get("yaw"))
                with self._lock:
                    if key != self._key:
                        self._key = key
                        self.rx_t = now
                        v = s.get("vel", {})
                        self.history.append((now, (p["x"], p["y"], p["yaw"]),
                                             v.get("v", 0.0), v.get("w", 0.0)))
                    self.snap = s
            time.sleep(1.0 / TICK_HZ)

    def get(self) -> Tuple[Optional[Dict], Optional[float]]:
        with self._lock:
            return self.snap, self.rx_t

    def pose_at(self, t: float, pose_age_s: float):
        """The chassis pose at monotonic time `t`, from the newest snapshot
        received before it, carried forward by its age and (v, w)."""
        with self._lock:
            hist = list(self.history)
        best = None
        for rx, pose, v, w in hist:
            if rx <= t:
                best = (rx, pose, v, w)
        if best is None and hist:
            best = hist[0]
        if best is None:
            return None
        rx, pose, v, w = best
        return W.predict(pose, v, w, pose_age_s + (t - rx))

    def pose_bracketed(self, t: float, pose_age_s: float):
        """The chassis pose at time `t`, INTERPOLATED between the two
        snapshots that bracket it, or None if they have not both arrived.

        Each snapshot describes the chassis `pose_age_s` before it was
        received, so the pose at `t` is known for certain only once a
        snapshot describing a LATER time is in. Carrying the newest one
        forward at the reported (v, w) instead is what threw the image lock on
        2026-10-05 14:38 (the encoder w spiked to twice its command). Same
        rule as the colour point cloud: a frame is placed between two
        measured poses or not at all (CLAUDE.md 27.3).
        """
        with self._lock:
            hist = list(self.history)
        if len(hist) < 2:
            return None
        a = b = None
        for i in range(len(hist) - 1):
            ta, tb = hist[i][0] - pose_age_s, hist[i + 1][0] - pose_age_s
            if ta <= t <= tb:
                a, b = hist[i], hist[i + 1]
                break
        if a is None:
            return None
        ta, tb = a[0] - pose_age_s, b[0] - pose_age_s
        f = 0.0 if tb <= ta else (t - ta) / (tb - ta)
        (xa, ya, qa), (xb, yb, qb) = a[1], b[1]
        q = math.atan2((1 - f) * math.sin(qa) + f * math.sin(qb),
                       (1 - f) * math.cos(qa) + f * math.cos(qb))
        return (xa + f * (xb - xa), ya + f * (yb - ya), q)

    def newest_described(self, pose_age_s: float) -> Optional[float]:
        """The latest time any received snapshot describes."""
        with self._lock:
            return (self.history[-1][0] - pose_age_s) if self.history else None

    def stop(self):
        self._run = False
        self._thread.join(timeout=2.0)


# ==========================================================================
# the gimbal: the Pi's server, or a simulated one
# ==========================================================================

# The read-back is noisy by 0.088 deg (tank_gimbal_calib.json read_noise_deg),
# so "still" is three of those. It reaches this process tens of ms after it
# was measured, which still_at() allows for.
STILL_TOL_DEG = 0.3
READBACK_LAG_S = 0.1
# With an operator at the page (Start pressed by hand) a lost lock waits this
# long for a click on the weld before the lap aborts; a click re-locks and
# the lap carries on (2026-10-06: three laps aborted 8 s after a sudden loss,
# with the operator standing beside the AMR).
LOST_WAIT_OPERATOR_S = 60.0
LOSS_SNAPSHOTS = 3          # frames saved when a lock first fails, per run
STILL_TRACK_S = 0.15       # still this long before a frame is tracked
BRACKET_WAIT_S = 1.5       # a frame not bracketed by two poses by then is dropped
STILL_LOCK_S = 0.4         # and this long before one is LOCKED on

# The liquid lens is checked this often during a lap and woken again if it
# has dropped asleep (its driver reset when its supply wire was loose,
# WELD_INSPECTION.md 8.33). One register read, ~1 ms on I2C bus 1.
LENS_CHECK_S = 5.0


def start_lens(code: Optional[int], buses, finder=None, log=print):
    """The liquid lens to the focus recorded with the aim, or why not.

    Returns (lens or None, note). THE LAP NEVER DROVE THE LENS until
    2026-11-18: lens_view.py focuses it, and closing lens_view (which the lap
    needs, for the camera) switches the driver off, so the lens fell back to
    its rest focus and every lap picture was blurred. Every station of a lap
    is the same distance from the weld (0.714-0.784 m measured on the October
    laps, inside the 0.670-0.783 m the 16 mm lens holds sharp at 0.722 m), so
    ONE code, the one lens_view's autofocus found at the recorded circle,
    focuses the whole lap. The lens is repeatable to 2 codes (8.34).
    """
    if code is None:
        return None, ("no focus code: autofocus on the weld in lens_view.py and "
                      "Record this aim (it saves the code), or pass "
                      "--lens-code N (the code lens_view shows). The pictures "
                      "will be at the lens's REST focus: blurred")
    import liquid_lens as LL
    if finder is None:
        def finder():
            return LL.find_lens(buses)
    try:
        lens = finder()
    except Exception as exc:  # noqa: BLE001
        lens, why = None, str(exc)
    else:
        why = ""
    if lens is None:
        return None, (f"no liquid lens driver answered at 0x{LL.LENS_ADDR:02x} on "
                      f"I2C bus {', '.join(str(b) for b in buses)}{': ' + why if why else ''}. "
                      f"The lens sits at its REST focus and every picture will be "
                      f"blurred. Check its 4-pin cable (3.3 V pin 1, GND pin 6, "
                      f"SDA pin 27, SCL pin 28)")
    try:
        ok = lens.start(int(code))
    except Exception as exc:  # noqa: BLE001  (LensWontWake, OSError)
        lens.close()
        return None, f"the liquid lens driver would not start: {exc}"
    if not ok:
        lens.stop()
        lens.close()
        return None, (f"focus code {code} never read back from the lens driver "
                      f"(the I2C writes are not landing)")
    return lens, (f"focus code {int(code)} = {LL.code_volts(int(code)):.2f} V on "
                  f"I2C bus {getattr(lens, 'bus_no', '?')}")


FOCUS_BOX_HALF_PX = 450       # full-res half side of the box focused on: the
                              # plate is ~1000 px across at 0.7 m, and the
                              # carpet round it is at the same distance
CLIP_LEVEL = 250              # raw level counted as clipped (8-bit)
CLIP_FRAC_MAX = 0.02          # more than this of the box clipped: gain down
GAIN_STEP_DB = 6.0            # each step halves the signal
GAIN_STEPS_MAX = 5


def focus_box(poller, gim, mount, weld_xyz) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1), full resolution, round where the weld is in the
    picture now (the believed weld through the pose and the MEASURED gimbal
    angle), or round the centre when that cannot be worked out."""
    u, v = W.CX_PX, W.CY_PX
    try:
        st = poller.get()[0] or {}
        p = st.get("pose")
        g = gim.read()
        if p and g:
            pu, pv, _d = W.project((p["x"], p["y"], p["yaw"]), weld_xyz, mount,
                                   g[0], g[1])
            if (math.isfinite(pu) and math.isfinite(pv)
                    and 0 <= pu < W.IMAGE_W_PX and 0 <= pv < W.IMAGE_H_PX):
                u, v = pu, pv
    except Exception:  # noqa: BLE001
        pass
    h = FOCUS_BOX_HALF_PX
    x0 = int(min(max(u - h, 0), W.IMAGE_W_PX - 2 * h))
    y0 = int(min(max(v - h, 0), W.IMAGE_H_PX - 2 * h))
    return x0, y0, x0 + 2 * h, y0 + 2 * h


def tame_gain(cam, box, log=print) -> Dict:
    """Turn the camera's gain DOWN, never up, until the focus box is not
    clipped. Blown-out steel has no detail to focus on or to inspect (the
    13:41 and 13:52 laps on 2026-11-19, lamp on, 8 ms at 40 dB). The
    autofocus then holds this exposure for its whole sweep."""
    x0, y0, x1, y1 = box
    g0 = float(getattr(cam, "gain_db", 0.0))
    g = g0
    frac = None
    for _ in range(GAIN_STEPS_MAX + 1):
        frs = cam.frames_after(time.monotonic() + 0.05, 1, timeout_s=2.0)
        if not frs:
            return {"gain_db": g, "from_db": g0, "clipped": frac,
                    "note": "no frame from the camera"}
        roi = np.asarray(frs[0].data)[y0:y1, x0:x1]
        frac = float((roi >= CLIP_LEVEL).mean())
        if frac <= CLIP_FRAC_MAX or g <= 0.0 or not hasattr(cam, "cam"):
            break
        g = max(0.0, g - GAIN_STEP_DB)
        try:
            cam.cam.set_gain(float(g))
            g = float(cam.cam.get_gain())
            cam.gain_db = g
        except Exception as exc:  # noqa: BLE001
            return {"gain_db": g0, "from_db": g0, "clipped": frac,
                    "note": f"gain not settable: {exc}"}
        time.sleep(0.15)
    if g != g0:
        log(f"exposure: {100 * frac:.1f}% of the weld clipped after the gain went "
            f"{g0:.0f} -> {g:.0f} dB")
    return {"gain_db": round(g, 2), "from_db": round(g0, 2),
            "clipped": None if frac is None else round(frac, 4)}


def sweep_focus(lens, cam, box, log=print) -> Dict:
    """ONE autofocus sweep on the lap's own camera stream, the AMR stopped on
    its circle (Pranav, 2026-11-19: "i need the AMR to do one sweep when it
    gets to the weld and thats all").

    liquid_lens.autofocus does the search (33 coarse codes over the whole
    range, then every 4 within 48 of the best) and its score is the one
    lens_view uses: detail in the focus box with the SENSOR NOISE measured
    once and subtracted (liquid_lens.focus_terms), so grain at high gain
    cannot pass for sharpness. A frame is scored only if its exposure
    STARTED after the lens was moved and settled (Frame.t_mono is the
    exposure's middle), or it would score the code before. About 60 points
    at roughly 0.15 s each on a 10 fps stream: 10 to 15 s. Leaves the lens
    at the best code, or where it started when nothing had detail."""
    import cv2
    import liquid_lens as LL
    x0, y0, x1, y1 = box
    start = lens.code

    def crop(fr):
        # Area-averaging the Bayer mosaic by an EVEN factor mixes each 2 x 2
        # cell evenly, so it is a fair luminance (blackfly.grey_small).
        a = np.asarray(fr.data, dtype=np.float32)[y0:y1, x0:x1]
        return cv2.resize(a, ((x1 - x0) // 4, (y1 - y0) // 4),
                          interpolation=cv2.INTER_AREA)

    moved = [time.monotonic()]

    def frame_after_move():
        fr = cam.frames_after(moved[0] + LL.SETTLE_S
                              + 0.5 * float(getattr(cam, "exposure_us", 0.0)) * 1e-6,
                              1, timeout_s=2.0)
        if not fr:
            raise LL.NoFrames("the camera stopped delivering frames")
        return fr[0]

    def move(code):
        lens.set_code(int(code))
        moved[0] = time.monotonic()

    try:
        # The noise floor, once, from two consecutive frames of the still
        # scene at the starting code (exposure and gain held from here on).
        a = crop(frame_after_move())
        moved[0] = time.monotonic()
        b = crop(frame_after_move())
        _tot, noise = LL.focus_terms(a, b)
        noise = max(noise, 1e-12)

        def score():
            d = max(LL.total_score(crop(frame_after_move())) - noise, 0.0)
            return d, d / noise

        res = LL.autofocus(move, score)
    except Exception as exc:  # noqa: BLE001
        try:
            if start is not None:
                lens.set_code(int(start))
        except Exception:  # noqa: BLE001
            pass
        return {"found": False, "best": start, "reason": f"autofocus failed: {exc}"}
    if not res.get("found"):
        if start is not None:
            lens.set_code(int(start))
        res["reason"] = ("no detail above the sensor noise anywhere in the "
                         "sweep: is the weld in the box?")
        res["best"] = start
    elif res.get("edge"):
        res["reason"] = "the sharpest code is at the end of the lens's range"
    return res


def develop_jpegs(run_dir: str, fmt: str, log=print) -> int:
    """Every saved frame of the run as a JPEG in <run>/jpg, for looking at.
    The raw .pgm frames stay the record."""
    import cv2
    import blackfly as BF
    src = os.path.join(run_dir, "images")
    dst = os.path.join(run_dir, "jpg")
    n = 0
    try:
        names = sorted(f for f in os.listdir(src) if f.endswith(".pgm"))
        if names:
            os.makedirs(dst, exist_ok=True)
        for name in names:
            raw = cv2.imread(os.path.join(src, name), cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            img = BF.to_bgr(BF.Frame(raw, fmt, 0.0, 0.0, 0, 0, 0.0, 0.0))
            cv2.imwrite(os.path.join(dst, name[:-4] + ".jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
    except Exception as exc:  # noqa: BLE001
        log(f"  (could not develop the pictures to JPEG: {exc})")
    return n


def keep_lens(lens, code: int, log=print) -> bool:
    """Wake the lens again if it has dropped asleep. True if it is awake."""
    try:
        if lens.awake():
            return True
        ok = lens.start(int(code))
        log(f"  ** the liquid lens had dropped asleep; woken again at code "
            f"{code}: {'ok' if ok else 'FAILED'}")
        return bool(ok)
    except Exception as exc:  # noqa: BLE001
        log(f"  ** the liquid lens is not answering: {exc}")
        return False


class GimbalIO:
    """read() -> (pan, tilt, rx_t) of the newest MEASURED angle, or None."""

    def __init__(self, drv):
        self.drv = drv
        self._last_stamp = None
        self._rx = None
        self._val = None
        self.hist: deque = deque(maxlen=64)       # (rx_t, pan, tilt)

    def read(self):
        pan, tilt, stamp = self.drv.read()
        if pan is None:
            # ONE BLANK IS NOT SILENCE. The Pi's server publishes a null angle
            # whenever one serial read from the board fails (read_failures,
            # ~2.5% of frames), and passing that on aborted the 2026-10-05
            # 14:38 lap on a single frame ("the gimbal stopped reporting").
            # Keep the last angle and its receive time: its AGE grows, and the
            # mission aborts only when it passes stale_s.
            if self._val is None:
                return None
            return (self._val[0], self._val[1], self._rx)
        if stamp != self._last_stamp:
            self._last_stamp, self._rx = stamp, time.monotonic()
            self._val = (pan, tilt)
            self.hist.append((self._rx, pan, tilt))
        return (self._val[0], self._val[1], self._rx)

    def angle_at(self, t: float):
        """The newest measured angle received at or before `t`, or None.
        The image lock only uses frames taken while the gimbal is still, so
        the read-back's own few tens of ms of age do not matter there."""
        best = None
        for rx, pan, tilt in list(self.hist):
            if rx <= t:
                best = (pan, tilt)
        return best

    def still_at(self, t: float, window_s: float, tol_deg: float = STILL_TOL_DEG
                 ) -> bool:
        """Did the MEASURED angle stay inside `tol_deg` over the `window_s`
        before `t` (and a little after, for the read-back's own lag)? The
        mission's quiet window counts from the last COMMAND, and a 70 deg
        opening slew outlasts it: a lock taken on a frame still swinging is
        rectified with the wrong angle, and every match after it is weak
        (seen once in --sim, score 0.36 throughout, under CPU load)."""
        pts = [(pan, tilt) for rx, pan, tilt in list(self.hist)
               if t - window_s <= rx <= t + READBACK_LAG_S]
        if len(pts) < 2:
            return False
        pans = [a for a, _b in pts]
        tilts = [b for _a, b in pts]
        return (max(pans) - min(pans) <= tol_deg
                and max(tilts) - min(tilts) <= tol_deg)

    def set_target(self, pan, tilt):
        self.drv.set_target(pan, tilt)

    def close(self):
        try:
            self.drv.close()
        except Exception:  # noqa: BLE001
            pass


# ==========================================================================
# --sim: the same loop against weld_orbit_sim, in real time
# ==========================================================================

class SimBackend:
    """A simulated AMR + node + gimbal stepped at 50 Hz on a thread, wearing
    HttpNode's and the gimbal driver's surfaces, so --sim runs exactly the
    code a real run does from the loop outward."""

    def __init__(self, start_pose, seed=0, randomise=True):
        import weld_orbit_sim as WS
        self.WS = WS
        self.amr = WS.SimAMR(start_pose, seed=seed, randomise=randomise)
        self.gim = WS.SimGimbal(seed=seed)
        self.amr.mode = "IDLE"
        self._lock = threading.Lock()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        nxt = time.monotonic()
        while self._run:
            with self._lock:
                self.amr.step(self.WS.NODE_DT)
                self.gim.step(self.WS.NODE_DT)
            nxt += self.WS.NODE_DT
            time.sleep(max(0.0, nxt - time.monotonic()))

    # node surface
    def state(self):
        with self._lock:
            s = self.amr.snapshot()
            if s is None:
                return None
            s = json.loads(json.dumps(s))
            s["mode"] = self.amr.mode
            return s

    def cmd(self, obj):
        with self._lock:
            c = obj.get("cmd")
            if c == "set_mode":
                self.amr.mode = obj["mode"]
                if self.amr.mode != "MANUAL":
                    self.amr._cmd = (0.0, 0.0)
                return True
            if c == "drive":
                return self.amr.drive(obj.get("v", 0.0), obj.get("w", 0.0))
        return False

    # gimbal driver surface
    def read(self):
        with self._lock:
            r = self.gim.read()
        if r is None:
            return None, None, None
        return r[0], r[1], int(r[2] * 1e9)

    def set_target(self, pan, tilt):
        with self._lock:
            self.gim.set_target(pan, tilt)

    light = 0

    def set_light(self, level, channels=None):
        self.light = int(level)
        return True

    def light_state(self):
        return self.light, True

    def close(self):
        # JOIN, not just flag: a daemon thread still inside a torch op when
        # the interpreter finalises aborts the process ("terminate called
        # without an active exception", 2026-10-02) and apport writes a 41 MB
        # crash file onto the system disk.
        self._run = False
        self._thread.join(timeout=2.0)


def sim_camera(sim: "SimBackend", true_weld, true_mount: CF.CameraMount,
               fps: float, exposure_us: float, gain_db: float):
    """--sim's camera: full-size frames of a synthetic weld on carpet,
    rendered through the simulated AMR's TRUE pose and the gimbal's TRUE
    camera angles (weld_orbit_sim.render_view), so the image lock has
    something real to lock onto. Grey, but laid out as BayerRG8."""
    import blackfly as BF
    import weld_orbit_sim as WS

    class SimCamera(BF._Source):
        def __init__(self):
            super().__init__()
            self.tex = WS.weld_texture(1)
            self.info = {"DeviceModelName": "SimCamera (rendered)",
                         "pixel_format": "BayerRG8",
                         "exposure_us": exposure_us, "gain_db": gain_db,
                         "fps": fps}
            self._id = 0

        def start(self):
            self._run = True

            def loop():
                nxt = time.monotonic()
                while self._run:
                    with sim._lock:
                        pose = sim.amr.true_pose()
                        pan, tilt = sim.gim.true_angles()
                    t = time.monotonic()
                    img = WS.render_view(self.tex, WS.TEX_RES_M, true_weld[:2],
                                         pose, true_mount, pan, tilt,
                                         plane_z=true_weld[2], scale=1,
                                         noise=0.0)
                    self._id += 1
                    self._push(BF.Frame(img, "BayerRG8", t, time.monotonic(),
                                        self._id, int(t * 1e9), exposure_us,
                                        gain_db))
                    nxt += 1.0 / fps
                    time.sleep(max(0.0, nxt - time.monotonic()))
            self._thread = threading.Thread(target=loop, daemon=True)
            self._thread.start()
            return self

    return SimCamera()


def make_geometry(weld_xy, weld_z: float, args, mount: CF.CameraMount,
                  direction: int) -> W.OrbitGeometry:
    """--radius-m sets the circle and the focus follows; otherwise
    --focus-m sets the focus and the circle follows."""
    lim = getattr(args, "tilt_limit", None)
    if args.radius_m:
        return W.OrbitGeometry.at_radius(weld_xy, weld_z, args.radius_m, mount,
                                         direction, args.f_number,
                                         zone_side_m=args.zone_side,
                                         tilt_limit_deg=lim)
    return W.OrbitGeometry.solve(weld_xy, weld_z, args.focus_m, mount,
                                 direction, args.f_number,
                                 zone_side_m=args.zone_side,
                                 tilt_limit_deg=lim)


def apply_aim(args, log=print) -> None:
    """The operator's recorded aim (lens_view.py "Record this aim") as the
    run's DEFAULTS. Pranav, 2026-10-05: "i recorded it and now i want that to
    be set." Anything given on the command line still wins.

    From the record: the circle (`radius_m`, the AMR's centre), the side the
    weld is on (and so the direction: right means clockwise), and the plate
    size. Exposure and gain only when they were set by hand: an auto value is
    whatever the room light was, 100 ms on 2026-10-05, 40 px of smear.

    AND THE TILT. If the record shows the camera on the weld with the gimbal
    at its stop, the orbit is allowed the recorded tilt at the recorded
    radius (and nowhere else), instead of keeping 1.5 deg inside the stop.
    """
    args.tilt_limit = None
    if args.weld_z is None:
        args.weld_z = 0.0
        if not args.no_aim and os.path.exists(args.aim):
            try:
                with open(args.aim, "r", encoding="utf-8") as f:
                    args.weld_z = float(json.load(f).get("weld_z_m", 0.0))
            except (OSError, ValueError):
                pass
    if args.no_aim or not os.path.exists(args.aim):
        if args.zone_side is None:
            args.zone_side = W.ZONE_SIDE_M
        return
    try:
        with open(args.aim, "r", encoding="utf-8") as f:
            aim = json.load(f)
    except (OSError, ValueError) as exc:
        log(f"aim: {args.aim} unreadable ({exc}); not used")
        if args.zone_side is None:
            args.zone_side = W.ZONE_SIDE_M
        return
    r = float(aim["radius_m"])
    side = aim.get("weld_side", "left")
    used = []
    if args.radius_m is None and args.focus_explicit is False:
        args.radius_m = r
        used.append(f"circle {r:.3f} m from the AMR's centre")
    if not any(getattr(args, n) is not None
               for n in ("weld", "weld_ahead", "weld_left", "weld_right")):
        setattr(args, "weld_left" if side == "left" else "weld_right", r)
        used.append(f"weld {r:.3f} m to the AMR's {side}, square to its centre "
                    f"(park it as recorded)")
    if side == "right" and not args.direction_explicit:
        args.direction = "cw"
        used.append("clockwise (weld on the right)")
    if args.zone_side is None:
        args.zone_side = float(aim.get("zone_side_m", 0.145))
        used.append(f"plates {args.zone_side:.3f} m")
    if getattr(args, "lens_code", None) is None and aim.get("lens_code") is not None:
        args.lens_code = int(aim["lens_code"])
        used.append(f"liquid lens code {args.lens_code} (focused at the "
                    f"recorded circle)")
    if args.weld_z:
        used.append(f"weld {100 * args.weld_z:.1f} cm up (the plate's top)")
    if not aim.get("auto_exposure", True):
        if not args.exposure_explicit:
            args.exposure_us = float(aim["exposure_us"])
            args.gain_db = float(aim["gain_db"])
            used.append(f"exposure {args.exposure_us / 1000:.2f} ms, "
                        f"{args.gain_db:.1f} dB")
    else:
        log(f"aim: the recording's exposure was AUTO ({aim.get('exposure_us', 0) / 1000:.0f} "
            f"ms); using --exposure-us {args.exposure_us:.0f} --gain-db "
            f"{args.gain_db:.1f}. Set it by hand on the live page.")
    tilt = float(aim.get("tilt_deg", 0.0))
    if (args.radius_m is not None and abs(args.radius_m - r) <= 0.01
            and tilt > GB.TILT_MAX_DEG - W.TILT_MARGIN_DEG):
        # The recorded MEASURED tilt plus the read-back's own 0.088 deg noise
        # and some backlash: the angle the camera demonstrably sat at.
        args.tilt_limit = tilt + 0.3
        used.append(f"gimbal AT its stop as recorded ({tilt:.2f} deg measured)")
    log(f"aim: {args.aim} recorded {aim.get('recorded')}: " + "; ".join(used))
    if args.tilt_limit is not None:
        log("aim: the gimbal will sit at its stop. If the AMR drifts INSIDE "
            "the circle the weld drops low in the picture and the stop cannot "
            "follow it; shots wait until it is centred again.")


# ==========================================================================
# capture: frames off the camera ring, scored, saved, logged
# ==========================================================================

class Capturer:
    """Serves the mission's capture requests on its own thread, so a disk
    write never delays a drive heartbeat or a gimbal command."""

    def __init__(self, cam, poller: StatePoller, gim: GimbalIO,
                 geo_weld, mount: CF.CameraMount, run_dir: str, burst: int,
                 pose_age_s: float, results: "queue.Queue"):
        self.cam, self.poller, self.gim = cam, poller, gim
        self.weld, self.mount = geo_weld, mount
        self.dir = run_dir
        self.burst = int(burst)
        self.pose_age = pose_age_s
        self.results = results
        self.q: "queue.Queue" = queue.Queue()
        self.saved = 0
        self.bytes = 0
        self._f = open(os.path.join(run_dir, "frames.jsonl"), "a",
                       encoding="utf-8")
        self._sharp_hist: deque = deque(maxlen=12)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def request(self, info: Dict, t_req: float, gimbal_meas):
        self.q.put((info, t_req, gimbal_meas))

    def _loop(self):
        import blackfly as BF
        while True:
            item = self.q.get()
            if item is None:
                return
            info, t_req, gmeas = item
            frames = self.cam.frames_after(t_req, self.burst, timeout_s=2.0)
            weld = (self.weld if "weld_xy" not in info else
                    (info["weld_xy"][0], info["weld_xy"][1], self.weld[2]))
            scores = []
            for i, fr in enumerate(frames):
                pose = self.poller.pose_at(fr.t_mono, self.pose_age)
                g = self.gim.read()
                g = (g[0], g[1]) if g is not None else gmeas
                if pose is not None and g is not None:
                    u, v, depth = W.project(pose, weld, self.mount, g[0], g[1])
                    aim = W.aim_error_deg(pose, weld, self.mount, g[0], g[1])
                    _r, lens, _a = W.camera_axis(pose, self.mount, g[0], g[1])
                    slant = float(np.linalg.norm(np.asarray(weld) - lens))
                else:
                    u = v = depth = aim = slant = float("nan")
                sc = BF.sharpness(fr, (u, v))
                name = f"s{info['station']:02d}_{i}.pgm"
                self.bytes += BF.save_raw(fr, os.path.join(self.dir, "images", name))
                self.saved += 1
                scores.append(sc["weld"] if math.isfinite(sc["weld"]) else sc["whole"])
                rec = dict(info, file=f"images/{name}", burst_index=i,
                           t_mono=round(fr.t_mono, 4), frame_id=fr.frame_id,
                           cam_ts_ns=fr.cam_ts_ns,
                           exposure_us=fr.exposure_us, gain_db=fr.gain_db,
                           pose=[round(c, 4) for c in pose] if pose else None,
                           gimbal_meas=[round(c, 3) for c in g] if g else None,
                           weld_px=[round(u, 1), round(v, 1)],
                           weld_in_frame=bool(0 <= u < W.IMAGE_W_PX
                                              and 0 <= v < W.IMAGE_H_PX),
                           slant_m=round(slant, 4), aim_deg=round(aim, 3),
                           sharp_weld=round(sc["weld"], 2),
                           sharp_whole=round(sc["whole"], 2),
                           mean=round(sc["mean"], 1))
                self._f.write(json.dumps(rec) + "\n")
                self._f.flush()
            ok = len(frames) == self.burst
            blurry = False
            if ok and scores:
                best = max(scores)
                med = float(np.median(self._sharp_hist)) if len(self._sharp_hist) >= 4 else None
                # A burst far blurrier than the recent ones is retaken while
                # its window is still open. RELATIVE, never absolute: the
                # number only compares frames of the same scene.
                if med is not None and best < 0.5 * med:
                    ok = False
                    blurry = True     # the lap refocuses this stop (--autofocus)
                self._sharp_hist.append(best)
            self.results.put((info["station"], ok, len(frames), blurry))

    def close(self):
        self.q.put(None)
        self._thread.join(timeout=10.0)
        self._f.close()


# ==========================================================================
# the light on the gimbal
# ==========================================================================

LIGHT_RESEND_S = 2.0           # re-assert while lit: brings the lamp back
                               # after a dropped write or a board reset
LIGHT_CONFIRM_S = 1.5          # how long the Pi gets to quote it back


class LightKeeper:
    """The lamp: on before the lock is taken, re-sent every LIGHT_RESEND_S,
    off on the way out however the run ends. The Pi's server also turns it
    off on its own deadman, so a run that dies with the light on does not
    leave it lit."""

    def __init__(self, drv, level: int, channels=None, log=print):
        self.drv = drv
        self.level = int(level)
        self.channels = tuple(channels) if channels else None
        self.log = log
        self.ok = callable(getattr(drv, "set_light", None))
        self._sent_t: Optional[float] = None
        self._t_on: Optional[float] = None
        self.confirmed: Optional[bool] = None
        if not self.ok:
            log("light: this gimbal driver has no light command; the lamp "
                "stays as it is")

    def on(self) -> None:
        if not self.ok or self.level <= 0:
            return
        self.drv.set_light(self.level, self.channels)
        self._sent_t = self._t_on = time.monotonic()

    def tick(self, now: float) -> None:
        if not self.ok or self.level <= 0 or self._sent_t is None:
            return
        if now - self._sent_t >= LIGHT_RESEND_S:
            self.drv.set_light(self.level, self.channels)
            self._sent_t = now
        if (self.confirmed is None and self._t_on is not None
                and now - self._t_on >= LIGHT_CONFIRM_S):
            fn = getattr(self.drv, "light_state", None)
            if not callable(fn):
                self.confirmed = True        # a local driver: nothing to ask
                return
            lv, mine = fn()
            self.confirmed = bool(mine and lv == self.level)
            if not self.confirmed:
                self.log("\n  ** LIGHT NOT CONFIRMED by the Pi. If the lamp is "
                         "not on, the Pi is running an older gimbal_server.py "
                         "that does not know the light command: copy "
                         "gimbal_server.py, gimbal_link.py and gimbal_driver.py "
                         "to the Pi's ~/Megatron and restart it.\n")

    def off(self) -> None:
        if not self.ok or self._t_on is None:
            return
        for _ in range(3):
            try:
                self.drv.set_light(0, self.channels)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.05)


# ==========================================================================
# the image lock: weld_lock.FloorTracker on its own thread
# ==========================================================================

class VisionWorker:
    """Frames in, fixes out. The mission reads `state()` each tick.

    Uses the pose AT THE FRAME (StatePoller.pose_at) and the gimbal angle AT
    THE FRAME (GimbalIO.angle_at), and skips frames shot while the gimbal is
    re-aiming (`quiet_fn`, the mission's GimbalLock), because a frame smeared
    by a 280 deg/s burst and paired with an angle from either side of it is a
    measurement of nothing. A lock is only ever taken on a still frame.
    """

    def __init__(self, cam, poller: "StatePoller", gim: "GimbalIO",
                 mount: CF.CameraMount, plane_z: float, pose_age_s: float,
                 quiet_fn, hz: float = 10.0, lock_mode: str = "auto",
                 marker_z: Optional[float] = None):
        import blackfly as BF
        import weld_lock as WL
        self.BF, self.WL = BF, WL
        self.cam, self.poller, self.gim, self.mount = cam, poller, gim, mount
        self.pose_age = float(pose_age_s)
        self.quiet_fn = quiet_fn
        self.period = 1.0 / max(0.5, float(hz))
        # Two ways to lock. "auto": the MARKER when one is in the picture at
        # lock time (a printed ArUco tag on the plate, Pranav 2026-10-05),
        # otherwise the floor patch. `self.trk` is whichever is locked.
        self.floor = WL.FloorTracker(plane_z=plane_z)
        self.marker = WL.MarkerTracker(plane_z=plane_z, marker_z=marker_z)
        # "plate" (Pranav, 2026-11-19: "the weld always has to be in center of
        # the frame"): weld_plate.PlateTracker finds the bare steel coupon by
        # colour in every frame, so nothing is clicked and nothing is laid
        # round the weld. It reads a small COLOUR image, the others grey.
        self.plate = None
        self.WP = None
        if lock_mode == "plate":
            import weld_plate as WP
            self.WP = WP
            self.plate = WP.PlateTracker(plane_z=plane_z)
        self.lock_mode = lock_mode
        self.trk = (self.marker if lock_mode == "marker" else
                    self.plate if lock_mode == "plate" else self.floor)
        self._lk = threading.Lock()
        self._want = None            # ("xy", (x, y)) or ("px", (u, v))
        self.fix = None
        self.note = "no lock yet"
        self.misses = 0
        self.view = None             # (img, pose, (pan, tilt), t) newest frame
        self.frames = self.used = self.skipped = 0
        self.debug_dir: Optional[str] = None   # where loss snapshots go
        self.snapshots = 0
        self.locks: List[Dict] = []
        # True once a lock the OPERATOR asked for (a click, or "Lock at
        # centre") has been taken. The automatic one is on the TAPED spot,
        # which on 2026-10-05 13:06 was carpet beside the plate.
        self.operator_locked = False
        self.ms: deque = deque(maxlen=50)
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # -- requests, from the mission and the page -----------------------------

    def request_lock_xy(self, xy) -> None:
        """The mission asks for a lock on the SAID weld. Ignored once a lock
        exists, so it can never overwrite the operator's click."""
        with self._lk:
            if not self.trk.locked and self._want is None:
                self._want = ("xy", (float(xy[0]), float(xy[1])))

    def request_lock_px(self, u: float, v: float) -> None:
        """The operator clicked full-resolution pixel (u, v): lock there."""
        with self._lk:
            self._want = ("px", (float(u), float(v)))

    def state(self):
        with self._lk:
            return (self.fix, self.note, self.misses,
                    self.trk.lock_id if self.trk.locked else None)

    def stats(self) -> Dict:
        with self._lk:
            last = dict(self.trk.last)
            return {"locked": self.trk.locked, "lock_id": self.trk.lock_id,
                    "by": ("marker " + str(self.trk.marker_id)
                           if self.trk is self.marker else
                           "steel plate" if self.trk is self.plate else
                           "floor patch"),
                    "fixes": self.trk.fixes, "refreshes": self.trk.refreshes,
                    "reanchors": self.trk.reanchors,
                    "operator_locked": self.operator_locked,
                    "misses": self.misses, "note": self.note,
                    "warn": getattr(self.trk, "warn", "") if self.trk.locked else "",
                    "score": last.get("score"), "margin": last.get("margin"),
                    "frames": self.frames, "used": self.used,
                    "skipped_moving": self.skipped,
                    "ms_median": (float(np.median(self.ms)) if self.ms else None),
                    "locks": list(self.locks[-5:])}

    # -- the thread ----------------------------------------------------------

    def _loop(self) -> None:
        WL, BF = self.WL, self.BF
        t_last = time.monotonic()
        t_used = 0.0
        while self._run:
            frs = self.cam.frames_after(t_last + 1e-6, 1, timeout_s=0.5)
            if not frs:
                continue
            fr = frs[0]
            t_last = fr.t_mono
            self.frames += 1
            if fr.t_mono - t_used < self.period:
                continue
            # Wait until the frame's time is BRACKETED by two snapshots (about
            # pose_age_s, 0.3 s), then place it between them. A frame that
            # waits past BRACKET_WAIT_S is dropped, never extrapolated.
            pose = None
            while self._run:
                pose = self.poller.pose_bracketed(fr.t_mono, self.pose_age)
                newest = self.poller.newest_described(self.pose_age)
                if pose is not None or (newest is not None and newest > fr.t_mono
                                        and pose is None):
                    break
                if time.monotonic() - fr.t_mono > BRACKET_WAIT_S:
                    break
                time.sleep(0.02)
            g = self.gim.angle_at(fr.t_mono)
            img = (self.WP.colour_small(fr, WL.DEFAULT_SCALE) if self.plate is not None
                   else BF.grey_small(fr, WL.DEFAULT_SCALE))
            with self._lk:
                self.view = (img, pose, g, fr.t_mono)
            if pose is None or g is None:
                with self._lk:
                    self.note = "no pose or no gimbal angle for the frame"
                continue
            with self._lk:
                locking = self._want is not None
            if not self.quiet_fn(fr.t_mono) or not self.gim.still_at(
                    fr.t_mono, STILL_LOCK_S if locking else STILL_TRACK_S):
                self.skipped += 1
                continue
            t_used = fr.t_mono
            t0 = time.perf_counter()
            with self._lk:
                want, self._want = self._want, None
            if want is not None:
                ok, msg = False, ""
                order = {"auto": (self.marker, self.floor),
                         "marker": (self.marker,),
                         "floor": (self.floor,),
                         "plate": (self.plate,)}[self.lock_mode]
                for tr in order:
                    if want[0] == "xy":
                        ok, msg = tr.lock(img, pose, self.mount, g[0], g[1],
                                          want[1])
                    else:
                        ok, msg = tr.lock_at_pixel(img, pose, self.mount,
                                                   g[0], g[1], *want[1])
                    if ok:
                        with self._lk:
                            self.trk = tr
                        break
                with self._lk:
                    self.note = "" if ok else msg
                    if ok and want[0] == "px":
                        self.operator_locked = True
                    self.locks.append({"t": round(fr.t_mono, 3), "how": want[0],
                                       "ok": ok, "msg": msg,
                                       "xy": (None if self.trk.xy is None else
                                              [round(c, 4) for c in self.trk.xy])})
                    if ok:
                        self.fix = None
                continue
            fx = self.trk.update(img, pose, self.mount, g[0], g[1], fr.t_mono)
            self.ms.append(1e3 * (time.perf_counter() - t0))
            self.used += 1
            if fx is None and self.trk.misses == 1:
                self._snapshot_loss(img, fr.t_mono, g)
            with self._lk:
                if fx is not None:
                    self.fix = fx
                    self.note = ""
                else:
                    self.note = self.trk.last.get("reason", "")
                self.misses = self.trk.misses

    def _snapshot_loss(self, img, t: float, g) -> None:
        """The first frame a working lock fails on, and what it was looking
        for, into the run folder (2026-10-06: three laps lost the floor lock
        suddenly at a stop 115-135 deg round, and nothing showed why). At most
        LOSS_SNAPSHOTS per run, so a long hold cannot fill the disk."""
        if self.debug_dir is None or self.snapshots >= LOSS_SNAPSHOTS:
            return
        try:
            import cv2
            self.snapshots += 1
            stem = os.path.join(self.debug_dir, f"lost_{self.snapshots}_{t:.2f}")
            cv2.imwrite(stem + "_frame.png", img)
            tm = getattr(self.trk, "_tmpl", None)
            if tm is not None:
                tm = np.asarray(tm, dtype=np.float64)
                tm = (255 * (tm - tm.min()) / max(1e-9, np.ptp(tm))).astype(np.uint8)
                cv2.imwrite(stem + "_reference.png", tm)
            with open(stem + ".json", "w", encoding="utf-8") as f:
                json.dump({"t": t, "gimbal": [g[0], g[1]],
                           "why": self.trk.last.get("reason", ""),
                           "lock": self.trk.last, "fixes": self.trk.fixes,
                           "refreshes": self.trk.refreshes}, f, default=float)
        except Exception as exc:  # noqa: BLE001
            print(f"  (could not save the loss snapshot: {exc})")

    def annotated_jpeg(self, phase: str = "") -> Optional[bytes]:
        """The newest frame, small, with the frame centre, the 0.75 deg
        circle and where the tracker puts the weld drawn on it."""
        import cv2
        with self._lk:
            view = self.view
            xy = self.trk.xy if self.trk.locked else None
            note = self.note
        if view is None:
            return None
        img, pose, g, _t = view
        bgr = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        f, cx, cy = self.WL.intrinsics(img.shape, self.WL.DEFAULT_SCALE)
        c = (int(round(cx)), int(round(cy)))
        r_tol = int(round(f * math.tan(math.radians(0.75))))
        cv2.drawMarker(bgr, c, (80, 220, 80), cv2.MARKER_CROSS, 30, 1)
        cv2.circle(bgr, c, r_tol, (80, 220, 80), 1)
        mk = (self.marker.marker_px if self.trk is self.marker
              and self.marker.locked else None)
        if mk is not None:
            cv2.drawMarker(bgr, (int(round(mk[0])), int(round(mk[1]))),
                           (255, 200, 0), cv2.MARKER_SQUARE, 22, 2)
        if xy is not None and pose is not None and g is not None:
            h = self.WL.homography(pose, self.mount, g[0], g[1],
                                   self.trk.plane_z, f, cx, cy)
            u, v = self.WL.floor_to_pixel(h, xy)
            if math.isfinite(u) and math.isfinite(v):
                cv2.circle(bgr, (int(round(u)), int(round(v))), 12,
                           (60, 60, 255), 2)
        txt = (f"{phase}  " + ((f"LOCKED on marker {self.marker.marker_id}"
                                if self.trk is self.marker else "LOCKED")
                               if xy is not None else "not locked"))
        if note:
            txt += f"  {note}"
        cv2.putText(bgr, txt[:80], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    def close(self) -> None:
        self._run = False
        self._thread.join(timeout=2.0)


# ==========================================================================
# the live page: see the lock, click the weld, say start
# ==========================================================================

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weld lock</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#111; color:#ddd; font:15px/1.4 system-ui,sans-serif; }
 header { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center;
          padding:10px 16px; background:#1b1b1b; position:sticky; top:0; }
 .big { font:600 22px/1.1 ui-monospace,monospace; color:#fff; }
 .lab { font-size:12px; color:#999; text-transform:uppercase; letter-spacing:.06em; }
 button { font:inherit; padding:8px 14px; border-radius:8px; border:1px solid #444;
          background:#262626; color:#eee; cursor:pointer; }
 button.go { background:#3fbf6f; color:#111; border-color:#3fbf6f; font-weight:600; }
 button:disabled { opacity:.4; cursor:default; }
 main { padding:12px 16px; }
 img { width:100%; max-width:1224px; height:auto; display:block; background:#000;
       cursor:crosshair; }
 .warn { color:#ffb347; } .ok { color:#3fbf6f; } .bad { color:#ff6b6b; }
 p.help { color:#999; font-size:13px; max-width:70ch; }
</style></head><body>
<header>
 <div><div class="lab">phase</div><div class="big" id="phase">-</div></div>
 <div><div class="lab">lock</div><div class="big" id="lock">-</div></div>
 <div><div class="lab">aim off centre</div><div class="big" id="aim">-</div></div>
 <div><div class="lab">lens to weld</div><div class="big" id="slant">-</div></div>
 <div><div class="lab">stations</div><div class="big" id="st">-</div></div>
 <div><div class="lab">light</div><div class="big" id="light">-</div></div>
 <button id="relock">Lock at centre</button>
 <button id="go" class="go" disabled>Start</button>
 <div id="note" class="warn"></div>
</header>
<main>
 <img id="view" alt="">
 <p class="help">Click the weld to lock onto it. Green cross: middle of the
 frame, green ring: the 0.75 deg capture limit. Red ring: where the lock puts
 the weld. Start lets the AMR move. ESTOP stays on the console (Space).</p>
</main>
<script>
const $ = id => document.getElementById(id);
const img = $('view');
const next = () => setTimeout(() => { img.src = '/view.jpg?t=' + Date.now(); }, 80);
img.onload = next; img.onerror = () => setTimeout(next, 500); next();
img.onclick = ev => {
  const r = img.getBoundingClientRect();
  fetch('/click', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({x: (ev.clientX - r.left) / r.width,
                          y: (ev.clientY - r.top) / r.height})});
};
$('relock').onclick = () => fetch('/relock', {method: 'POST'});
let goNote = '';
$('go').onclick = () => fetch('/go', {method: 'POST'}).then(r => r.json())
  .then(j => { goNote = j.ok ? '' : j.note; }).catch(() => {});
async function poll() {
  try {
    const s = await (await fetch('/status.json')).json();
    $('phase').textContent = s.phase + (s.hold ? ' (HELD)' : '');
    const v = s.vision || {};
    $('lock').textContent = v.locked ? ((v.by || '') + ' ' + (v.score == null ? '' : v.score.toFixed(2))) : 'none';
    $('lock').className = 'big ' + (s.vis_ok ? 'ok' : (v.locked ? 'warn' : 'bad'));
    $('aim').textContent = s.aim_deg == null ? '-' : s.aim_deg.toFixed(2) + ' deg';
    $('slant').textContent = s.slant == null ? '-' : (s.slant * 100).toFixed(1) + ' cm';
    $('st').textContent = (s.taken == null ? '-' : s.taken) + ' / ' + (s.n_stations || '-');
    $('light').textContent = s.light;
    $('go').disabled = !s.waiting_go;
    $('note').textContent = [goNote, v.warn, v.note, s.message].filter(x => x).join('  |  ');
  } catch (e) { $('note').textContent = 'no connection to the Jetson'; }
  setTimeout(poll, 300);
}
poll();
</script></body></html>"""


class LivePage:
    """http://<jetson>:<port>/ while a run is going. The same port as
    lens_view.py, which cannot run at the same time anyway (one process can
    hold the camera)."""

    def __init__(self, port: int, worker: Optional[VisionWorker], status_fn,
                 go_fn):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        page = PAGE.encode()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    return self._send(200, "text/html; charset=utf-8", page)
                if path == "/status.json":
                    return self._send(200, "application/json",
                                      json.dumps(status_fn(), default=float).encode())
                if path == "/view.jpg":
                    jpg = (worker.annotated_jpeg(status_fn().get("phase", ""))
                           if worker else None)
                    if jpg is None:
                        return self._send(503, "text/plain", b"no frame yet")
                    return self._send(200, "image/jpeg", jpg)
                self._send(404, "text/plain", b"not found")

            def do_POST(self):
                path = self.path.split("?")[0]
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(min(n, 4096)) if n > 0 else b""
                if path == "/click" and worker is not None:
                    try:
                        d = json.loads(body.decode() or "{}")
                        x, y = float(d["x"]), float(d["y"])
                    except (ValueError, KeyError, TypeError):
                        return self._send(400, "text/plain", b"x and y")
                    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                        worker.request_lock_px(x * W.IMAGE_W_PX - 0.5,
                                               y * W.IMAGE_H_PX - 0.5)
                    return self._send(204, "text/plain", b"")
                if path == "/relock" and worker is not None:
                    worker.request_lock_px(W.CX_PX, W.CY_PX)
                    return self._send(204, "text/plain", b"")
                if path == "/go":
                    why = go_fn()
                    if why:
                        return self._send(409, "application/json", json.dumps(
                            {"ok": False, "note": why}).encode())
                    return self._send(200, "application/json", b'{"ok":true}')
                self._send(404, "text/plain", b"not found")

        H.timeout = 15
        self.srv = ThreadingHTTPServer(("0.0.0.0", int(port)), H)
        self.srv.daemon_threads = True
        self.port = int(port)
        self._thread = threading.Thread(target=self.srv.serve_forever,
                                        daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self._thread.join(timeout=2.0)


def lan_urls(port: int) -> List[str]:
    """Every IPv4 address this machine has, as page URLs, LAN first."""
    out: List[str] = []
    try:
        import subprocess
        txt = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True,
                             text=True, timeout=2).stdout
        for line in txt.splitlines():
            parts = line.split()
            if "inet" in parts:
                ip = parts[parts.index("inet") + 1].split("/")[0]
                if not ip.startswith("127."):
                    out.append(ip)
    except Exception:  # noqa: BLE001
        pass
    out.sort(key=lambda ip: ip.startswith("100."))
    return [f"http://{ip}:{port}/" for ip in out] or [f"http://localhost:{port}/"]


# ==========================================================================
# the loop
# ==========================================================================

def build_obs(poller: StatePoller, gim: GimbalIO) -> W.Obs:
    snap, rx = poller.get()
    o = W.Obs(t=time.monotonic())
    if snap is not None and "pose" in snap:
        p = snap["pose"]
        o.pose = (p["x"], p["y"], p["yaw"])
        o.pose_rx_t = rx
        o.v = snap.get("vel", {}).get("v", 0.0)
        o.w = snap.get("vel", {}).get("w", 0.0)
        o.mode = snap.get("mode", "?")
        o.safety = (snap.get("safety") or {}).get("state", "?")
    g = gim.read()
    if g is not None:
        o.gimbal, o.gimbal_rx_t = (g[0], g[1]), g[2]
    return o


def status_line(out: "W.Out", saved: int, vis: Optional[Dict] = None) -> str:
    te = out.tele

    def f(key, scale=1.0, fmt="+7.1f"):
        v = te.get(key)
        return "   -   " if v is None else format(v * scale, fmt)
    line = (f"{out.phase:8s} az {f('theta_deg')}  radial {f('e_r', 100, '+5.1f')} cm"
            f"  slant {f('slant', 1, '.3f')} m  aim {f('aim_deg', 1, '.2f')} deg"
            f"  taken {te.get('taken', '-')}  frames {saved}")
    if vis is not None:
        sc = vis.get("score")
        line += (f"  | lock {'ON' if vis.get('locked') else 'off'}"
                 f" fixes {vis.get('fixes')} score "
                 f"{'-' if sc is None else format(sc, '.2f')}"
                 f"{' HELD' if te.get('hold') else ''}"
                 f"{(' ' + vis['note']) if vis.get('note') else ''}")
    return line


def wait_for(cond, timeout_s, step=0.05):
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    return None


def _frames_note(info: Dict) -> str:
    """meta.json's word on images/*.pgm, from what the camera delivered."""
    fmt = info.get("pixel_format", "BayerRG8")
    turned = (" Turned 180 deg as captured: the camera is mounted upside down, "
              f"so the sensor's {info.get('sensor_pixel_format', '')} reads "
              f"as {fmt}." if info.get("turned_180") else "")
    return (f"images/*.pgm are raw {fmt} mosaics.{turned} "
            f"weld_develop.py reads camera.pixel_format and turns them into PNG.")


def resolve_weld(args, poller) -> Tuple[float, float, float]:
    if args.weld is not None:
        return (args.weld[0], args.weld[1], args.weld_z)
    snap = wait_for(lambda: poller.get()[0], 5.0)
    if snap is None:
        sys.exit("no state from the node, so --weld-ahead has no pose to start "
                 "from. Is the control node running on --node?")
    p = snap["pose"]
    d, a = weld_offset(args)
    return (p["x"] + d * math.cos(p["yaw"] + a),
            p["y"] + d * math.sin(p["yaw"] + a), args.weld_z)


def weld_offset(args) -> Tuple[float, float]:
    """(distance, bearing off the nose) from --weld-ahead/-left/-right."""
    if args.weld_left is not None:
        return float(args.weld_left), 0.5 * math.pi
    if args.weld_right is not None:
        return float(args.weld_right), -0.5 * math.pi
    return float(args.weld_ahead), 0.0


def print_plan(geo: W.OrbitGeometry, mis_v: float, args, mount, mount_note):
    st_n = int(round(360.0 / args.station_deg))
    lap_s = geo.circumference_m / mis_v
    print("\nORBIT PLAN")
    if args.radius_m:
        print(f"  ** FOCUS THE LENS AT {geo.focus_m:.3f} m, lens to weld. The "
              f"AMR's centre is {geo.radius_m:.3f} m from the weld and its near "
              f"side {geo.radius_m - W.HALF_WIDTH_M:.3f} m.")
    print(f"  weld              ({geo.cx:+.3f}, {geo.cy:+.3f}) m, z {geo.wz:.3f} m")
    print(f"  direction         {'CCW, weld on the LEFT' if geo.direction > 0 else 'CW, weld on the RIGHT'}")
    print(f"  focus distance    {geo.focus_m:.3f} m lens to weld; sharp "
          f"{geo.near_m:.3f}-{geo.far_m:.3f} m at f/{geo.f_number:g} "
          f"(tolerance +/-{geo.dist_tol_m() * 100:.1f} cm)")
    print(f"  circle            chassis radius {geo.radius_m:.3f} m, "
          f"{geo.circumference_m:.2f} m round; clear floor "
          f"{2 * (geo.radius_m + W.SWEPT_RADIUS_M):.2f} m across")
    print(f"  zone clearance    chassis to the zone's corner circle "
          f"{geo.gap_m:.2f} m ({geo.gap_worst_m:.2f} m with 15 deg of heading error)")
    print(f"  camera            pan {geo.pan_nom_deg:+.1f} deg, tilt "
          f"{geo.tilt_nom_deg:.1f} deg down (limit {GB.TILT_MAX_DEG:.0f})")
    print(f"  picture           {geo.focus_m * 2 * math.tan(math.radians(W.HALF_HFOV_DEG)) * 100:.0f} x "
          f"{geo.focus_m * 2 * math.tan(math.radians(W.HALF_VFOV_DEG)) * 100:.0f} cm at "
          f"{W.mm_per_px(geo.focus_m):.3f} mm/pixel")
    print(f"  speed             {mis_v:.3f} m/s ({math.degrees(mis_v / geo.radius_m):.2f} "
          f"deg/s of yaw = {mis_v / geo.radius_m / W.YAW_PER_COUNT:.2f} board counts); "
          f"lap {lap_s:.0f} s")
    if args.pause_s > 0:
        v_tr = args.transit_speed if args.transit_speed > 0 else W.TRANSIT_SPEED_MS
        # per stop: coast and settle, a fix taken at rest, the burst, the
        # pause; about 1.5 s on the bench, so this is an estimate
        stop_s = W.PAUSE_SETTLE_S + 0.5 + args.pause_s
        print(f"  STOP-AND-SHOOT    drive {v_tr:.2f} m/s between stops, stop "
              f"every {360.0 / st_n:.0f} deg, shoot on a lock fix taken at "
              f"rest; lap about {geo.circumference_m / v_tr + st_n * stop_s:.0f} s "
              f"({geo.circumference_m / v_tr:.0f} s driving + {st_n} stops)")
    print(f"  stations          {st_n}, every {360.0 / st_n:.1f} deg, "
          f"{args.burst} frames each = {st_n * args.burst} raw frames, "
          f"{st_n * args.burst * 5.0:.0f} MB")
    print(f"  pointing          {mount_note}")
    dz = mount.base_z_m - geo.wz
    side = geo.focus_m ** 2 - dz ** 2 - mount.base_x_m ** 2
    if side > 0:
        bore = math.sqrt(side)
        flag = "--weld-left" if geo.direction > 0 else "--weld-right"
        print(f"  boresight         tape the marker {bore:.2f} m to the AMR's "
              f"{'left' if geo.direction > 0 else 'right'} of its centre, "
              f"square to it, so it sits at the focus distance and the camera "
              f"looks the way it will in the orbit (not ahead, where the LiDAR "
              f"mast is): --mode boresight {flag} {bore:.2f}")
    p95, worst, paused = (W.SIM_SHOT_SPEED_P95_PXS, W.SIM_SHOT_SPEED_MAX_PXS,
                          W.SIM_PAUSE_SPEED_MAX_PXS)
    print("\n  SMEAR while driving (bounds asserted by tests/test_weld_orbit.py "
          "in the sim; track vibration NOT modelled):")
    print(f"     exposure    p95 shot      worst shot     (weld image speed "
          f"p95 <= {p95:.0f} px/s, worst <= {worst:.0f})")
    for e_ms in (1.0, 2.0, 5.0, 15.0):
        print(f"     {e_ms:5.1f} ms   {p95 * e_ms / 1000:5.2f} px      "
              f"{worst * e_ms / 1000:5.2f} px")
    print(f"     --pause-s 0.6 (stop at each station): worst <= {paused:.0f} px/s, "
          f"so 15 ms is <= {paused * 0.015:.2f} px")
    print(f"  this run          exposure {args.exposure_us / 1000:.1f} ms -> "
          f"<= {worst * args.exposure_us * 1e-6:.2f} px worst while moving")


# ==========================================================================
# mark and approach: the AMR drives itself to the weld, then the lap
# ==========================================================================
# Pranav, 2026-11-18: the AMR starts away from the weld, drives round a corner
# to it on its own, and does the scripted capture; no marker, and no trained
# detector. So the weld's place on the AMR's map is MARKED once, with the AMR
# parked at the lap's start (the weld on its side at the recorded circle, as
# for "Record this aim"), and --approach sends the AMR there as an ordinary
# goal: the planner and the policy drive, the safety layer guards, the camera
# is aimed at the weld all the way, and the lap starts where it arrives.
#
# A MARK ONLY HOLDS IN THE RUN IT WAS MADE IN. FAST-LIO's map starts again
# every time ./run_tank.sh starts, so the same numbers are somewhere else
# after a restart. `node_started` tells the runs apart.

MARK_S = 1.0                  # poses averaged for a mark
MARK_STILL_V = 0.02           # m/s; faster than this is not parked
MARK_STILL_W = 0.05           # rad/s
MARK_SPREAD_M = 0.02          # the pose moved more than this while marking
SESSION_TOL_S = 5.0           # two node start times this close are one run
APPROACH_TIMEOUT_S = 180.0    # a 5 m route with a corner at the ~0.1 m/s a
                              # cluttered room allows is under a minute
APPROACH_POLL_S = 0.1
APPROACH_AIM_STEP_DEG = 1.0   # re-aim the gimbal past this change only: each
                              # command restarts the servo, and ten 0.1 deg
                              # steps a second only make it buzz
APPROACH_IDLE_GRACE_S = 2.0   # IDLE this soon after the goal may be the
                              # snapshot from BEFORE it was taken
APPROACH_MAX_MISS_M = 0.40    # the policy arrives within 0.25 m (its arrival
                              # radius); the lap's ENTER drives onto the
                              # circle from up to 0.6 m (start_max_m)


def node_started(st: Optional[Dict], wall=time.time) -> Optional[float]:
    """When the AMR's control node started, on this machine's wall clock. Its
    snapshot's `t` is seconds since it started (control_node_v3._publish:
    time.monotonic() - self.t0), so wall - t is the same number for a whole
    run of ./run_tank.sh and a different one after a restart."""
    try:
        return float(wall()) - float(st["t"])
    except (TypeError, KeyError, ValueError):
        return None


def weld_beside(pose, radius_m: float, side: str) -> Tuple[float, float]:
    """The weld in odom for an AMR at `pose` with the weld `radius_m` to its
    `side`, square to its centre: the aim recording's own geometry
    (lens_view.record_aim's target (0, +-radius))."""
    x, y, yaw = pose
    by = float(radius_m) if side == "left" else -float(radius_m)
    return (x - by * math.sin(yaw), y + by * math.cos(yaw))


def mark_site(state_fn, radius_m: float, side: str, clock=time.monotonic,
              sleep=time.sleep, wall=time.time) -> Dict:
    """Where the weld is on the AMR's map, from where the AMR is parked now.
    Raises RuntimeError with the reason when the pose cannot be trusted."""
    samples = []
    t_end = clock() + MARK_S
    while True:
        st = state_fn()
        if st and st.get("pose"):
            samples.append(st)
        if clock() >= t_end:
            break
        sleep(0.1)
    if len(samples) < 3:
        raise RuntimeError("no state from the AMR's node: is ./run_tank.sh "
                           "--lidar mid360 running?")
    last = samples[-1]
    why = W.safety_why((last.get("safety") or {}).get("state"))
    if why:
        raise RuntimeError(f"the AMR's position cannot be trusted now: {why}")
    if last.get("odometry") == "wheels":
        raise RuntimeError("this base drives on wheel odometry (weld_base.py, "
                           "no LiDAR), and its position drifts: a mark needs "
                           "FAST-LIO. Start ./run_tank.sh --lidar mid360")
    for s in samples:
        vel = s.get("vel") or {}
        if (abs(float(vel.get("v", 0.0))) > MARK_STILL_V
                or abs(float(vel.get("w", 0.0))) > MARK_STILL_W):
            raise RuntimeError("the AMR is moving: park it first")
    xs = [float(s["pose"]["x"]) for s in samples]
    ys = [float(s["pose"]["y"]) for s in samples]
    yaws = [float(s["pose"]["yaw"]) for s in samples]
    spread = max(math.hypot(x - xs[0], y - ys[0]) for x, y in zip(xs, ys))
    if spread > MARK_SPREAD_M:
        raise RuntimeError(f"the AMR's position moved {100 * spread:.1f} cm "
                           f"while it was parked: FAST-LIO is not settled")
    yaw = math.atan2(sum(math.sin(a) for a in yaws), sum(math.cos(a) for a in yaws))
    pose = (sum(xs) / len(xs), sum(ys) / len(ys), yaw)
    wx, wy = weld_beside(pose, radius_m, side)
    started = node_started(last, wall)
    return {"weld_odom": [round(wx, 4), round(wy, 4)],
            "mark_pose": [round(pose[0], 4), round(pose[1], 4), round(yaw, 5)],
            "radius_m": round(float(radius_m), 4), "weld_side": side,
            "node_started": None if started is None else round(started, 1),
            "marked": time.strftime("%Y-%m-%d_%H-%M-%S"),
            "note": "odom frame of ONE run of ./run_tank.sh: mark again "
                    "after every restart"}


def save_site(aim_path: str, site: Dict) -> None:
    """The mark, into the recorded aim (weld_aim.json) as `site`."""
    if not os.path.exists(aim_path):
        raise RuntimeError(f"no {aim_path}: record the aim first (lens_view.py, "
                           f"Record this aim) with the AMR parked where the "
                           f"lap starts")
    with open(aim_path, "r", encoding="utf-8") as f:
        aim = json.load(f)
    aim["site"] = site
    tmp = aim_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(aim, f, indent=2)
    os.replace(tmp, aim_path)


def load_site(aim_path: str) -> Dict:
    try:
        with open(aim_path, "r", encoding="utf-8") as f:
            site = json.load(f).get("site")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"no recorded aim in {aim_path}: {exc}")
    if not site or "weld_odom" not in site or "mark_pose" not in site:
        raise RuntimeError(f"no weld marked in {aim_path}: park the AMR at the "
                           f"lap's start and run weld_orbit_run.py --mark")
    return site


def session_problem(site: Dict, st: Optional[Dict], wall=time.time) -> str:
    """'' when the mark was made in THIS run of the AMR software, else why
    the approach is refused."""
    then, now = site.get("node_started"), node_started(st, wall)
    if now is None:
        return "no state from the AMR's node, so the mark cannot be checked"
    if then is None:
        return "the mark does not say which run it was made in: mark it again"
    if abs(float(then) - now) > SESSION_TOL_S:
        return (f"the weld was marked in an EARLIER run of the AMR software "
                f"({site.get('marked', '?')}). FAST-LIO's map starts again "
                f"every time ./run_tank.sh starts, so that spot is somewhere "
                f"else now: park the AMR at the lap's start and --mark again")
    return ""


def approach(node, state_fn, gim, mount, weld, spot, should_stop,
             tilt_limit: Optional[float] = None, tick=None,
             clock=time.monotonic, sleep=time.sleep, log=print,
             timeout_s: float = APPROACH_TIMEOUT_S) -> Tuple[bool, str]:
    """Send the AMR to `spot` (the marked lap start) as a goal, aiming the
    camera at `weld` the whole way, and wait until it arrives. Returns
    (arrived, what happened). Cancels the goal on a stop or a timeout."""
    st = state_fn()
    if not st:
        return False, "no state from the AMR's node"
    if st.get("mode") == "ESTOP":
        return False, "the AMR is stopped (ESTOP): clear it on the AMR map first"
    ack = node.cmd_ack({"cmd": "goto", "x": round(float(spot[0]), 3),
                        "y": round(float(spot[1]), 3)})
    if not ack.get("ok"):
        return False, (f"the AMR refused the goal: "
                       f"{ack.get('reason') or 'no reason given'}")
    log(f"approach: driving to the lap's start ({spot[0]:+.2f}, {spot[1]:+.2f}); "
        f"the camera follows the weld at ({weld[0]:+.2f}, {weld[1]:+.2f})")
    t0 = clock()
    seen_moving = False
    sent = None
    last = st
    tilt_cap = tilt_limit if tilt_limit is not None else GB.TILT_MAX_DEG
    while True:
        if should_stop():
            node.cmd({"cmd": "cancel"})
            return False, "stopped by the operator during the approach"
        st = state_fn()
        if st:
            last = st
            p = st.get("pose")
            if p:
                pan, tilt, _l, _s = W.look_at((p["x"], p["y"], p["yaw"]),
                                              weld, mount)
                tilt = min(tilt, tilt_cap)
                if (sent is None or abs(W.wrap_deg(pan - sent[0])) > APPROACH_AIM_STEP_DEG
                        or abs(tilt - sent[1]) > APPROACH_AIM_STEP_DEG):
                    gim.set_target(pan, tilt)
                    sent = (pan, tilt)
            mode, note = st.get("mode"), str(st.get("note", ""))
            if mode in ("AUTO", "EXPLORE"):
                seen_moving = True
            if mode == "ESTOP":
                return False, f"ESTOP during the approach ({note or 'a stop on the AMR map, or a safety stop'})"
            if mode == "MANUAL":
                return False, "someone took the wheels (MANUAL) during the approach"
            if mode == "IDLE" and (seen_moving or clock() - t0 > APPROACH_IDLE_GRACE_S):
                if note.startswith("arrived"):
                    break
                return False, f"the goal ended without arriving: {note or 'no reason given'}"
        if tick is not None:
            tick(clock())
        if clock() - t0 > timeout_s:
            node.cmd({"cmd": "cancel"})
            return False, f"not there after {timeout_s:.0f} s: goal cancelled"
        sleep(APPROACH_POLL_S)
    p = last.get("pose") or {}
    miss = math.hypot(float(p.get("x", 0.0)) - spot[0], float(p.get("y", 0.0)) - spot[1])
    if miss > APPROACH_MAX_MISS_M:
        return False, (f"arrived {miss:.2f} m from the lap's start, more than "
                       f"{APPROACH_MAX_MISS_M:.2f}: the lap could not enter its "
                       f"circle from there")
    return True, f"arrived {miss:.2f} m from the lap's start in {clock() - t0:.0f} s"


def do_mark(args) -> int:
    """--mark: the weld's place on the AMR's map, from where it is parked."""
    try:
        with open(args.aim, "r", encoding="utf-8") as f:
            aim = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"NOT MARKED: no recorded aim in {args.aim} ({exc}). Record it "
              f"first with lens_view.py (Record this aim), with the AMR parked "
              f"where the lap starts.")
        return 2
    radius = float(args.radius_m) if args.radius_m else float(aim["radius_m"])
    side = ("left" if args.weld_left is not None else
            "right" if args.weld_right is not None else
            str(aim.get("weld_side", "left")))
    node = HttpNode(args.node, args.token, timeout_s=1.0)
    try:
        site = mark_site(node.state, radius, side)
        save_site(args.aim, site)
    except RuntimeError as exc:
        print(f"NOT MARKED: {exc}")
        return 1
    print(f"MARKED: the weld is at ({site['weld_odom'][0]:+.3f}, "
          f"{site['weld_odom'][1]:+.3f}) on the AMR's map, {radius:.3f} m to "
          f"its {side} of where it is parked; the lap starts at "
          f"({site['mark_pose'][0]:+.3f}, {site['mark_pose'][1]:+.3f}). Saved "
          f"in {args.aim}.\nNow drive the AMR away (round the corner) and run "
          f"with --approach. Do NOT restart ./run_tank.sh in between: the "
          f"mark only holds in this run.")
    return 0


def run(args) -> int:
    GB.load_calibration()
    mount, mount_note = load_weld_mount(args.mount)
    if args.tilt_zero is not None:
        mount = CF.CameraMount(**dict(mount.as_dict(),
                                      tilt_zero_deg=float(args.tilt_zero)))
        mount_note += (f"; tilt zero OVERRIDDEN to {args.tilt_zero:+.2f} deg "
                       f"by --tilt-zero")
    direction = +1 if args.direction == "ccw" else -1

    if args.mode == "plan":
        weld = tuple(args.weld) + (args.weld_z,) if args.weld else (0.0, 0.0, args.weld_z)
        try:
            geo = make_geometry(weld[:2], weld[2], args, mount, direction)
        except W.OrbitError as exc:
            print(f"REFUSED: {exc}")
            return 2
        v = args.speed if args.speed > 0 else W.orbit_speed_for_counts(geo, 2)
        print_plan(geo, v, args, mount, mount_note)
        return 0

    # -- connect -------------------------------------------------------------
    sim = None
    if args.sim:
        weld0 = tuple(args.weld) if args.weld else (0.0, 0.0)
        try:
            geo0 = make_geometry(weld0, args.weld_z, args, mount, direction)
        except W.OrbitError as exc:
            print(f"REFUSED: {exc}")
            return 2
        sp = geo0.tangent_pose(math.radians(-90.0))
        sp = (sp[0] + 0.06, sp[1] - 0.04, sp[2] + math.radians(10.0))
        sim = SimBackend(sp, seed=args.seed)
        node, gdrv = sim, sim
        # The simulated world is NOT what the run is told: the weld is 2.9 cm
        # from where it was said to be and the camera's zeros are off by a
        # degree, the errors the image lock exists to remove. Click the real
        # weld on the page to lock onto it.
        true_weld = (weld0[0] - 0.025, weld0[1] + 0.015, args.weld_z)
        true_mount = CF.CameraMount(**dict(
            mount.as_dict(), tilt_zero_deg=mount.tilt_zero_deg + 1.0,
            pan_zero_deg=mount.pan_zero_deg - 1.2))
        cam = sim_camera(sim, true_weld, true_mount, min(args.fps, 8.0),
                         args.exposure_us, args.gain_db).start()
        print(f"SIM: the real weld is at ({true_weld[0]:+.3f}, "
              f"{true_weld[1]:+.3f}), 2.9 cm from where the run is told; the "
              f"camera's zeros are 1 deg off.")
        if args.weld is None:
            args.weld = list(weld0)
    else:
        node = HttpNode(args.node, args.token)
        if node.state() is None:
            sys.exit(f"no answer from the control node at {args.node}/api/state")
        import gimbal_link as GL
        print(f"gimbal: {args.gimbal}")
        gdrv = GL.open_gimbal(args.gimbal, log=print)
        if not getattr(gdrv, "handshake_ok", True):
            sys.exit("the gimbal server did not answer. Is gimbal_server.py "
                     "running on the Pi?")
        import blackfly as BF
        try:
            cam = BF.Blackfly(args.exposure_us, args.gain_db, args.fps,
                              args.pixel_format).start()
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"camera: {exc}")
    # THE LIVE VIDEO (Pranav, 2026-11-19): everything the camera sees from
    # here to the end of the run, approach and lap and the stop, into the run
    # folder as live.mp4 (live_record.py says how). The folder is named NOW,
    # not after the plan, so the video starts when the camera does. A
    # recording that fails is printed and the run carries on.
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(args.out, f"{args.mode}_{stamp}" + ("_sim" if sim else ""))
    live = None
    if args.mode != "boresight" and not args.no_live_video:
        import atexit
        import live_record as LR
        live = LR.LiveRecorder(cam, run_dir, scale=args.live_scale).start()
        atexit.register(live.close)     # also on an early exit; close() runs once
    # WHAT KIND OF POSE IS THIS? The control node's comes from FAST-LIO,
    # ~0.29 s old when read (W.POSE_AGE_S). weld_base.py's comes from the
    # wheels, computed the same tick (it says so in `pose_age_s`), and DRIFTS
    # (`odometry: wheels`), so the image lock must be allowed to move the weld
    # further than a tape error would: a few percent of yaw gain over a lap is
    # 10-20 cm of apparent weld motion at a 0.6 m circle.
    st0 = node.state() or {}
    if args.pose_age is None:
        args.pose_age = float(st0.get("pose_age_s", W.POSE_AGE_S))
    if args.vision_max_shift is None:
        # The plate lock finds THE plate, not a patch of floor near a taped
        # spot, so it may move the weld further from the tape: 2026-11-19's
        # laps had the real weld 6 to 19 cm from where it was recorded.
        args.vision_max_shift = (0.30 if args.lock == "plate" else
                                 0.25 if st0.get("odometry") == "wheels"
                                 else W.VISION_MAX_SHIFT_M)
    if st0.get("odometry") == "wheels":
        print(f"base: WHEEL ODOMETRY, no LiDAR (weld_base.py). Pose age "
              f"{args.pose_age:.2f} s; the image lock may move the weld up to "
              f"{args.vision_max_shift:.2f} m as the wheels drift. NOTHING "
              f"STOPS FOR OBSTACLES.")
    poller = StatePoller(node)
    gim = GimbalIO(gdrv)
    weld = resolve_weld(args, poller)

    light = LightKeeper(gdrv, 0 if args.no_light else args.light,
                        args.light_channels)
    if args.mode == "boresight":
        light.on()
        try:
            return boresight(args, mount, weld, poller, gim, cam, node)
        finally:
            light.off()                 # before the gimbal link closes
            cam.stop()
            poller.stop()
            gim.close()
            if sim is not None:
                sim.close()

    try:
        geo = make_geometry(weld[:2], weld[2], args, mount, direction)
    except W.OrbitError as exc:
        print(f"REFUSED: {exc}")
        return 2
    use_vision = not args.no_vision
    cfg = W.MissionConfig(v_orbit=args.speed, station_deg=args.station_deg,
                          pause_s=args.pause_s, v_transit=args.transit_speed, aim_tol_deg=args.aim_tol,
                          pose_age_s=args.pose_age, vision=use_vision,
                          vision_aim_tol_deg=args.vision_aim_tol,
                          vision_max_shift_m=args.vision_max_shift,
                          vision_coast_deg=args.coast_deg,
                          vision_abort_s=(args.lost_wait if args.lost_wait is not None
                                          else (LOST_WAIT_OPERATOR_S
                                                if args.confirm is not False and not sim
                                                else W.VISION_ABORT_S)))
    if args.mode == "orbit":
        mission = W.OrbitMission(geo, mount, cfg)
        print_plan(geo, mission.v_orbit, args, mount, mount_note)
    else:
        mission = W.TrackSession(weld, mount, geo.focus_m, args.station_deg,
                                 args.f_number,
                                 args.vision_aim_tol if use_vision else args.aim_tol,
                                 pose_age_s=args.pose_age, vision=use_vision,
                                 vision_max_shift_m=args.vision_max_shift)
        print(f"\nTRACK: weld ({weld[0]:+.3f}, {weld[1]:+.3f}, {weld[2]:.3f}); "
              f"the gimbal follows it, you drive. Focus at {geo.focus_m:.3f} m. "
              f"Ctrl-C to finish.")

    os.makedirs(os.path.join(run_dir, "images"), exist_ok=True)
    meta = {"mode": args.mode, "sim": bool(sim), "started": stamp,
            "weld": weld, "geometry": geo.as_dict(), "mount": mount.as_dict(),
            "mount_note": mount_note,
            "lens": {"f_mm": W.LENS_F_MM, "f_px_spec": W.F_PX,
                     "cx_px": W.CX_PX, "cy_px": W.CY_PX, "pixel_um": W.PIXEL_UM,
                     "f_number_assumed": args.f_number,
                     "note": "intrinsics are the SPEC SHEET, not a calibration"},
            "camera": getattr(cam, "info", {}), "args": vars(args),
            "frames_note": _frames_note(getattr(cam, "info", {}))}
    results: "queue.Queue" = queue.Queue()
    capt = Capturer(cam, poller, gim, weld, mount, run_dir, args.burst,
                    args.pose_age, results)
    trk = open(os.path.join(run_dir, "track.jsonl"), "w", encoding="utf-8")

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    drives = args.mode == "orbit"
    outcome = "stopped by operator"

    # -- the image lock, the page, the start button (the lamp is above) ------
    worker = None
    if use_vision:
        worker = VisionWorker(
            cam, poller, gim, mount, weld[2], args.pose_age,
            quiet_fn=lambda tf: tf - mission.lock.changed_t >= W.GIMBAL_QUIET_S,
            hz=args.vision_hz, lock_mode=args.lock, marker_z=args.marker_z)
        worker.debug_dir = run_dir
    confirm = drives and (args.confirm if args.confirm is not None else not sim)
    go = {"go": not confirm}

    def press_start():
        """Start, but only on a weld the OPERATOR chose. Returns the reason
        when it refuses, else ''."""
        if worker is not None and not worker.operator_locked:
            return ("click the weld in the picture first (or Lock at centre): "
                    "the automatic lock is on the TAPED spot, which can be "
                    "carpet beside the plate")
        # The node zeroes the wheels in these states, so a Start would only
        # sit still for 5 s and abort (2026-10-05, three times, LiDAR link
        # down). Say why now instead.
        why = W.safety_why(((poller.get()[0] or {}).get("safety") or {})
                           .get("state"))
        if why:
            return why
        go["go"] = True
        return ""
    shared: Dict[str, Any] = {"phase": "starting"}

    def status():
        d = dict(shared)
        if worker is not None:
            d["vision"] = worker.stats()
        d["light"] = ("off" if light.level <= 0 or not light.ok else
                      f"{light.level}" + ("" if light.confirmed is None else
                                          (" ok" if light.confirmed else " ?")))
        return d

    page = None
    if args.view_port and worker is not None:
        try:
            page = LivePage(args.view_port, worker, status, press_start)
            print("\nLIVE VIEW (see the lock, click the weld"
                  + (", press Start" if confirm else "") + "):")
            for u in lan_urls(args.view_port):
                print(f"    {u}")
        except OSError as exc:
            print(f"live view: port {args.view_port} would not open ({exc}); "
                  f"is lens_view.py still running?")
    if confirm:
        print("\nTHE AMR WILL NOT MOVE until you press Start on the page or "
              "Enter here, once the red ring sits on the weld.")
        if sys.stdin is not None and sys.stdin.isatty():
            def _enter():
                try:
                    while not go["go"]:
                        sys.stdin.readline()
                        why = press_start()
                        if why:
                            print(f"  not started: {why}")
                except Exception:  # noqa: BLE001
                    pass
            threading.Thread(target=_enter, daemon=True).start()
    # THE LIQUID LENS, to the focus recorded with the aim (start_lens says why
    # the lap has to do this itself). A lens that will not start is a LOUD
    # warning, not a stop: the lap still drives and shoots, blurred.
    lens, lens_note = None, ("simulated camera, no lens" if sim
                             else "not driven (--no-lens)")
    if not sim and not args.no_lens:
        if args.autofocus and args.lens_code is None:
            import liquid_lens as _LL
            args.lens_code = _LL.START_CODE     # the sweep finds the real one
        lens, lens_note = start_lens(args.lens_code, args.lens_bus)
        if lens is None:
            print(f"\n  ** LIQUID LENS NOT FOCUSED: {lens_note}\n")
        else:
            print(f"liquid lens: {lens_note}")
    meta["lens"]["liquid_lens"] = {"driven": lens is not None,
                                   "code": args.lens_code, "note": lens_note}
    # --autofocus: ONE sweep once the AMR has settled onto its circle, stopped
    # (the mission's FOCUS phase asks; sweep_focus does it on this thread's
    # camera), then the lap at that code. The answer goes back to the mission
    # as Obs.focus_done.
    focus = {"done": None, "running": False, "runs": []}
    if args.autofocus and args.mode == "orbit":
        if lens is None:
            print("  ** --autofocus: no liquid lens to drive, so no autofocus")
        else:
            mission.cfg.focus = True
            print("autofocus: ON, one sweep when the AMR is on its circle")

    def _focus_target():
        if use_vision and mission.est.n > 0:
            return (mission.est.aim[0], mission.est.aim[1], weld[2])
        return tuple(weld)

    def _run_focus(req_id):
        try:
            box = focus_box(poller, gim, mount, _focus_target())
            exp = tame_gain(cam, box)
            print(f"autofocus: sweeping the lens on the weld (gain "
                  f"{exp.get('gain_db')} dB) ...")
            res = sweep_focus(lens, cam, box)
            res["exposure"], res["box"] = exp, list(box)
            if res.get("found") and res.get("best") is not None:
                args.lens_code = int(res["best"])
                print(f"autofocus: focused at code {res['best']} "
                      f"({res.get('volts', 0.0):.1f} V), detail "
                      f"{res.get('detail_x_noise')} x the noise, "
                      f"{res.get('seconds')} s, {res.get('points')} points"
                      + (f"; NOTE {res['reason']}" if res.get("reason") else ""))
            else:
                print(f"\n  ** AUTOFOCUS FAILED: {res.get('reason')}. The lap "
                      f"goes on at code {args.lens_code}.\n")
        except Exception as exc:  # noqa: BLE001
            res = {"found": False, "reason": f"autofocus crashed: {exc}"}
            print(f"\n  ** AUTOFOCUS FAILED: {exc}\n")
        focus["runs"].append(res)
        focus["running"] = False
        focus["done"] = req_id
    t_lens = 0.0
    approach_failed = ""
    try:
        # THE APPROACH (--approach): the AMR drives itself to the marked lap
        # start as a goal, the camera on the weld, and the lap starts there.
        if getattr(args, "approach", False) and drives:
            if sim:
                print("approach: the simulator has no planner; the lap starts "
                      "where the simulated AMR is")
            else:
                light.on()
                why = session_problem(args.approach_site, node.state())
                if why:
                    ok = False
                else:
                    ok, why = approach(node, lambda: poller.get()[0], gim, mount,
                                       weld, args.approach_spot,
                                       lambda: stop["flag"],
                                       tilt_limit=args.tilt_limit,
                                       tick=light.tick)
                print(f"approach: {why}")
                meta["approach"] = {"spot": list(args.approach_spot),
                                    "site": args.approach_site,
                                    "arrived": ok, "note": why}
                if not ok:
                    approach_failed = why
                    outcome = f"abort: the approach did not reach the lap's start: {why}"
        if drives and not approach_failed:
            if not node.cmd({"cmd": "set_mode", "mode": "MANUAL"}):
                sys.exit("the node refused set_mode MANUAL")
            if not wait_for(lambda: (poller.get()[0] or {}).get("mode") == "MANUAL", 3.0):
                sys.exit("the node did not enter MANUAL (estop latched?)")
        if not wait_for(lambda: gim.read(), 3.0):
            print("warning: no gimbal angle yet")
        light.on()
        t_status = 0.0
        waiting_said = False
        said_safety = ""
        nxt = time.monotonic()
        while not stop["flag"] and not approach_failed:
            obs = build_obs(poller, gim)
            if not drives:
                obs.mode = "MANUAL"
            if worker is not None:
                (obs.vision, obs.vision_note, obs.vision_misses,
                 obs.vision_lock_id) = worker.state()
            obs.go = go["go"]
            obs.focus_done = focus["done"]
            why = W.safety_why(obs.safety) if drives else ""
            if why and why != said_safety:
                print(f"\n  ** THE AMR CANNOT DRIVE: {why}\n")
            said_safety = why
            out = mission.step(obs)
            light.tick(obs.t)
            if getattr(out, "focus_request", None) is not None:
                if lens is None or not getattr(mission.cfg, "focus", False):
                    focus["done"] = out.focus_request      # nothing to do
                elif not focus["running"]:
                    focus["running"] = True
                    threading.Thread(target=_run_focus, args=(out.focus_request,),
                                     daemon=True).start()
            # Not while a sweep is moving the lens: keep_lens would wake it at
            # the OLD code, and the lens driver is one I2C device.
            if (lens is not None and not focus["running"]
                    and obs.t - t_lens >= LENS_CHECK_S):
                t_lens = obs.t
                keep_lens(lens, args.lens_code)
            if worker is not None and out.lock_request is not None:
                worker.request_lock_xy(out.lock_request)
            te = out.tele
            shared.update(phase=out.phase, aim_deg=te.get("aim_deg"),
                          slant=te.get("slant"), taken=te.get("taken"),
                          n_stations=(mission.stations.n
                                      if mission.stations else None),
                          hold=bool(te.get("hold")), vis_ok=te.get("vis_ok"),
                          waiting_go=bool(te.get("waiting_go")),
                          message=getattr(mission, "reason", ""))
            if te.get("waiting_go") and not waiting_said:
                waiting_said = True
                print("  locked and aimed: press Start on the page, or Enter")
            if drives and out.drive is not None:
                node.cmd({"cmd": "drive", "v": round(out.drive[0], 4),
                          "w": round(out.drive[1], 4)})
            if out.gimbal is not None:
                gim.set_target(*out.gimbal)
            if out.capture is not None:
                capt.request(out.capture, time.monotonic(), obs.gimbal)
            while not results.empty():
                k, ok, n, blurry = results.get()
                mission.capture_result(k, ok, blurry=blurry)
            for name, info in out.events:
                print(f"  [{name}] {info}")
            trk.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in dict(out.tele, t=round(obs.t, 3),
                                                   phase=out.phase,
                                                   drive=out.drive).items()}) + "\n")
            if obs.t - t_status >= 1.0:
                t_status = obs.t
                print("  " + status_line(out, capt.saved,
                                         worker.stats() if worker else None))
            if getattr(mission, "phase", "track") in (W.DONE, W.ABORT):
                outcome = mission.phase + (f": {mission.reason}" if mission.reason else "")
                break
            nxt += 1.0 / TICK_HZ
            time.sleep(max(0.0, nxt - time.monotonic()))
    finally:
        if drives:
            for _ in range(3):
                node.cmd({"cmd": "drive", "v": 0.0, "w": 0.0})
                time.sleep(0.05)
            node.cmd({"cmd": "set_mode", "mode": "IDLE"})
        time.sleep(2.5)                  # let the last bursts finish saving
        while not results.empty():
            k, ok, n, blurry = results.get()
            mission.capture_result(k, ok, blurry=blurry)
        light.off()
        if lens is not None:           # after the last bursts are saved
            lens.stop()
            lens.close()
        meta["live_video"] = (live.close() if live is not None else
                              {"note": "not recorded (--no-live-video)"})
        st = mission.stations
        est = getattr(mission, "est", None)
        meta.update(outcome=outcome,
                    stations_taken=sorted(st.done) if st else [],
                    stations_total=st.n if st else 0,
                    frames_saved=capt.saved, bytes_saved=capt.bytes,
                    max_radial_error_m=getattr(mission, "max_abs_er", None),
                    gimbal_moves=mission.lock.changes,
                    light={"level": light.level, "confirmed": light.confirmed},
                    vision=(None if worker is None else dict(
                        worker.stats(), holds=getattr(mission, "holds", None),
                        hold_s=getattr(mission, "hold_s", None),
                        weld_measured=(None if est is None or est.n == 0 else
                                       [round(c, 4) for c in est.aim]),
                        shift_m=(None if est is None else round(est.shift_m(), 4)))),
                    finished=time.strftime("%Y-%m-%d_%H-%M-%S"),
                    autofocus={"on": bool(getattr(mission.cfg, "focus", False)),
                               "final_code": args.lens_code,
                               "runs": focus["runs"],
                               "timeouts": getattr(mission, "focus_timeouts", 0)})
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=float)
        capt.close()
        trk.close()
        if page is not None:
            page.close()
        if worker is not None:
            worker.close()
        poller.stop()
        if cam is not None:
            cam.stop()
        gim.close()
        if sim is not None:
            sim.close()
    print(f"\n{outcome}. {capt.saved} frames, {capt.bytes / 1e6:.0f} MB, "
          f"stations {len(meta['stations_taken'])}/{meta['stations_total']}")
    if capt.saved:
        n_jpg = develop_jpegs(run_dir, (meta.get("camera") or {}).get("pixel_format")
                              or args.pixel_format)
        if n_jpg:
            print(f"pictures as JPEG: {os.path.join(run_dir, 'jpg')} ({n_jpg})")
    print(f"run folder: {run_dir}")
    return 0 if outcome.startswith(("done", "stopped")) else 1


# ==========================================================================
# boresight: measure the new camera's pan and tilt zeros with one marker
# ==========================================================================

def solve_zeros(pose, target, mount: CF.CameraMount, pan_meas, tilt_meas,
                u_obs, v_obs, iters=20) -> Tuple[float, float, float]:
    """(pan_zero, tilt_zero, residual_px) that put `target` at the observed
    pixel, given the gimbal's MEASURED angles. Newton on the real projection,
    so pan/tilt coupling at any tilt is exact rather than small-angle."""
    pz, tz = mount.pan_zero_deg, mount.tilt_zero_deg

    def proj(p, t):
        m = CF.CameraMount(**dict(mount.as_dict(), pan_zero_deg=p, tilt_zero_deg=t))
        u, v, _d = W.project(pose, target, m, pan_meas, tilt_meas)
        return np.array([u, v])

    obs = np.array([u_obs, v_obs])
    for _ in range(iters):
        f0 = proj(pz, tz)
        r = f0 - obs
        if np.linalg.norm(r) < 1e-3:
            break
        h = 1e-3
        jac = np.column_stack([(proj(pz + h, tz) - f0) / h,
                               (proj(pz, tz + h) - f0) / h])
        dz = np.linalg.lstsq(jac, -r, rcond=None)[0]
        pz, tz = pz + float(dz[0]), tz + float(dz[1])
    return pz, tz, float(np.linalg.norm(proj(pz, tz) - obs))


def find_marker(frame) -> Optional[Tuple[float, float, int]]:
    import cv2
    import blackfly as BF
    img = BF.to_bgr(frame)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(grey)
    if ids is None or len(ids) == 0:
        return None
    c = corners[0].reshape(-1, 2).mean(axis=0)
    return float(c[0]), float(c[1]), int(ids.ravel()[0])


def boresight(args, mount, weld, poller, gim, cam, node) -> int:
    print(f"\nBORESIGHT: target ({weld[0]:+.3f}, {weld[1]:+.3f}, {weld[2]:.3f}). "
          f"The AMR must be PARKED; this commands only the gimbal.")
    snap = wait_for(lambda: poller.get()[0], 3.0)
    if snap is None:
        sys.exit("no pose")
    p = snap["pose"]
    pose = (p["x"], p["y"], p["yaw"])
    pan, tilt, _lens, slant = W.look_at(pose, weld, mount)
    print(f"  aiming pan {pan:+.2f} tilt {tilt:+.2f} (slant {slant:.3f} m)")
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end:
        gim.set_target(pan, tilt)
        time.sleep(0.05)
    found = []
    for _ in range(10):
        gim.set_target(pan, tilt)
        fr = cam.frames_after(time.monotonic(), 1, 2.0)
        g = gim.read()
        if not fr or g is None:
            continue
        m = find_marker(fr[0])
        if m is not None:
            found.append((m[0], m[1], g[0], g[1]))
    if not found:
        os.makedirs(args.out, exist_ok=True)
        import cv2
        import blackfly as BF
        last = cam.latest()
        path = os.path.join(args.out, "boresight_nomarker.png")
        if last is not None:
            cv2.imwrite(path, BF.to_bgr(last))
        print(f"  NO MARKER FOUND in 10 frames. Saved what the camera sees: {path}")
        print("  Print one with --print-marker, centre it on the taped point, "
              "and check it is inside the picture and in focus.")
        return 1
    a = np.array(found)
    u, v, pm, tm = np.median(a, axis=0)
    du, dv = u - W.CX_PX, v - W.CY_PX
    print(f"  marker at ({u:.1f}, {v:.1f}) px, {du:+.1f} / {dv:+.1f} px from "
          f"centre = {math.degrees(math.atan(du / W.F_PX)):+.2f} / "
          f"{math.degrees(math.atan(dv / W.F_PX)):+.2f} deg; spread "
          f"{a[:, 0].std():.1f} / {a[:, 1].std():.1f} px over {len(found)} frames")
    pz, tz, res = solve_zeros(pose, weld, mount, pm, tm, u, v)
    print(f"  pan zero  {mount.pan_zero_deg:+.3f} -> {pz:+.3f} deg")
    print(f"  tilt zero {mount.tilt_zero_deg:+.3f} -> {tz:+.3f} deg   "
          f"(residual {res:.2f} px)")
    if args.write:
        out = dict(mount.as_dict(), pan_zero_deg=round(pz, 4),
                   tilt_zero_deg=round(tz, 4), calibrated=False,
                   method="weld_orbit_run.py --mode boresight: one ArUco "
                          "marker at a taped point, spec-sheet focal length",
                   measured=time.strftime("%Y-%m-%d"),
                   residual_px=round(res, 3),
                   target=[round(c, 4) for c in weld],
                   notes="calibrated stays false: base and lever are tape, "
                         "and one target cannot separate a zero from a lever.")
        with open(args.mount, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"  written to {args.mount}")
    else:
        print("  (not written; add --write to save it)")
    return 0


def print_marker_frame(path: str, dpi: int = 300) -> None:
    """The A4 marker frame of weld_lock.marker_frame_layout(): a window for
    the coupon, 16 small ArUco markers round it, a 5 cm bar to check the
    print scale, written as a PNG that carries its DPI and a PDF beside it."""
    import cv2
    import weld_lock as WL
    from PIL import Image
    px_m = dpi / 0.0254
    w_px, h_px = int(round(0.210 * px_m)), int(round(0.297 * px_m))
    page = np.full((h_px, w_px), 255, np.uint8)
    cx, cy = w_px // 2, int(round(0.165 * px_m))     # the window's centre

    def at(dx, dy):
        return int(round(cx + dx * px_m)), int(round(cy - dy * px_m))

    hw, hh = 0.5 * WL.FRAME_WINDOW_M[0], 0.5 * WL.FRAME_WINDOW_M[1]
    # the window, to cut out: a dashed outline
    a, b = at(-hw, hh), at(hw, -hh)
    for x in range(a[0], b[0], 40):
        cv2.line(page, (x, a[1]), (min(x + 22, b[0]), a[1]), 90, 3)
        cv2.line(page, (x, b[1]), (min(x + 22, b[0]), b[1]), 90, 3)
    for y in range(a[1], b[1], 40):
        cv2.line(page, (a[0], y), (a[0], min(y + 22, b[1])), 90, 3)
        cv2.line(page, (b[0], y), (b[0], min(y + 22, b[1])), 90, 3)
    cv2.putText(page, "CUT OUT", at(-0.025, 0.004), cv2.FONT_HERSHEY_SIMPLEX,
                2.0, 150, 5, cv2.LINE_AA)
    cv2.putText(page, "the coupon sits here", at(-0.040, -0.012),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 150, 3, cv2.LINE_AA)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, WL.ARUCO_DICT))
    reach = 0.0
    for k, (dx, dy), side in WL.marker_frame_layout():
        n = int(round(side * px_m))
        tag = cv2.aruco.generateImageMarker(d, int(k), n)
        u, v = at(dx, dy)
        page[v - n // 2:v - n // 2 + n, u - n // 2:u - n // 2 + n] = tag
        cv2.putText(page, str(k), (u + n // 2 + 8, v + n // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, 120, 2, cv2.LINE_AA)
        reach = max(reach, abs(dx) + 0.5 * side, abs(dy) + 0.5 * side)
    # the outer cut line, a white margin of 6 mm beyond the markers
    m = reach + 0.006
    cv2.rectangle(page, at(-m, m), at(m, -m), 170, 2)
    # a 5 cm bar: if it does not measure 5.0 cm the print was scaled
    y0 = int(round(0.284 * px_m))      # below the outer cut line
    x0 = int(round(0.030 * px_m))
    cv2.rectangle(page, (x0, y0), (x0 + int(round(0.05 * px_m)), y0 + 30), 0, -1)
    cv2.putText(page, "this bar must measure 5.0 cm (else the print was scaled)",
                (x0, y0 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    cv2.putText(page, "Megatron weld marker frame: print at 100% (Actual size). Cut "
                "along the outer line and the dashed window.",
                (int(0.012 * px_m), int(0.012 * px_m)), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, 0, 2, cv2.LINE_AA)
    cv2.putText(page, "Lay it FLAT on the floor with the coupon in the window. "
                "Run: ./run_weld.sh --marker-frame",
                (int(0.012 * px_m), int(0.020 * px_m)), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, 0, 2, cv2.LINE_AA)
    Image.fromarray(page).save(path, dpi=(dpi, dpi))
    pdf = os.path.splitext(path)[0] + ".pdf"
    Image.fromarray(page).convert("RGB").save(pdf, "PDF", resolution=float(dpi))
    print(f"marker frame written to {path} and {pdf} (A4, {dpi} dpi). Print the "
          f"PDF at 100% / Actual size and check the 5 cm bar.")


def print_marker_sheet(path: str, side_cm: float = 3.0, dpi: int = 300) -> None:
    """An A4 page of six ArUco markers (ids 0-5) for the weld lock, each
    `side_cm` of black square with a white margin, at `dpi` so the sizes are
    true when printed at 100%. One goes on each plate, within ~5 cm of the
    weld, flat."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    px_cm = dpi / 2.54
    page = np.full((int(29.7 * px_cm), int(21.0 * px_cm)), 255, np.uint8)
    side = int(round(side_cm * px_cm))
    for k in range(6):
        r, c = divmod(k, 2)
        x0 = int((2.5 + c * 9.0) * px_cm)
        y0 = int((3.0 + r * 8.5) * px_cm)
        page[y0:y0 + side, x0:x0 + side] = cv2.aruco.generateImageMarker(d, k, side)
        cv2.rectangle(page, (x0 - int(0.6 * px_cm), y0 - int(0.6 * px_cm)),
                      (x0 + side + int(0.6 * px_cm), y0 + side + int(0.6 * px_cm)),
                      190, 2)
        cv2.putText(page, f"id {k}  {side_cm:.1f} cm", (x0, y0 + side + int(1.4 * px_cm)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3, cv2.LINE_AA)
    cv2.putText(page, f"ArUco {ARUCO_DICT}: print at 100% (no fit to page). "
                f"Cut along the grey line, keep the white margin.",
                (int(1.5 * px_cm), int(1.5 * px_cm)), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, 0, 2, cv2.LINE_AA)
    # The DPI must be IN the file: cv2.imwrite stores none, and a viewer that
    # finds none prints at its own default. On 2026-10-06 the 3.0 cm squares
    # came out 4.5 cm, i.e. printed as if 200 dpi. The lock does not care
    # (it uses the marker's centre, never its size), but the label lied.
    try:
        from PIL import Image
        Image.fromarray(page).save(path, dpi=(dpi, dpi))
    except ImportError:
        cv2.imwrite(path, page)
    print(f"marker sheet written to {path} ({dpi} dpi A4). Print at 100%, cut "
          f"one out and tape it FLAT on the plate within ~5 cm of the weld.")


def print_marker(path: str, size_px: int = 1200) -> None:
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    img = cv2.aruco.generateImageMarker(d, 0, size_px)
    pad = size_px // 4
    canvas = np.full((size_px + 2 * pad, size_px + 2 * pad), 255, np.uint8)
    canvas[pad:pad + size_px, pad:pad + size_px] = img
    cv2.imwrite(path, canvas)
    print(f"marker written to {path}. Print it so the black square is about "
          f"8 cm across (it fills ~25% of the picture at 1.2 m), and tape its "
          f"CENTRE on the target point.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("plan", "track", "orbit", "boresight"),
                    default="plan")
    ap.add_argument("--weld", type=float, nargs=2, metavar=("X", "Y"),
                    help="weld position in the odom frame, metres")
    ap.add_argument("--weld-ahead", type=float, default=None, metavar="D",
                    help="the weld is D metres straight ahead of the AMR's "
                         "centre as it stands now")
    ap.add_argument("--weld-left", type=float, default=None, metavar="D",
                    help="the weld is D metres to the AMR's LEFT, square to "
                         "its centre. With --radius-m D the AMR is then ON the "
                         "circle and on heading for a CCW orbit")
    ap.add_argument("--weld-right", type=float, default=None, metavar="D",
                    help="the same on the right; implies --direction cw")
    ap.add_argument("--weld-z", type=float, default=None,
                    help="weld height above the floor, m: the plate's top "
                         "(default the recorded aim's, else 0)")
    ap.add_argument("--focus-m", type=float, default=None,
                    help="the distance the lens is focused at, lens to weld "
                         "(default 1.2, or the recorded aim's circle)")
    ap.add_argument("--radius-m", type=float, default=None,
                    help="drive the circle at THIS distance from the weld "
                         "(the AMR's centre) instead; the plan then says what "
                         "to focus the lens at. 0.5 for 50 cm")
    ap.add_argument("--zone-side", type=float, default=None,
                    help="the side of the square of floor the tracks must stay "
                         "out of, m (default the 2 ft zone). Flat plates are "
                         "invisible to the LiDAR; give the real plates' size")
    ap.add_argument("--tilt-zero", type=float, default=None,
                    help="the camera's tilt zero in deg, overriding the mount "
                         "file: plan what a bracket wedge would allow")
    ap.add_argument("--f-number", type=float, default=W.DEFAULT_F_NUMBER,
                    help="the iris setting, for the sharp-band arithmetic")
    ap.add_argument("--direction", choices=("ccw", "cw"), default=None,
                    help="ccw keeps the weld on the AMR's left")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="orbit speed m/s; 0 picks the speed whose yaw rate is "
                         "exactly 2 board counts")
    ap.add_argument("--station-deg", type=float, default=10.0)
    ap.add_argument("--burst", type=int, default=3)
    ap.add_argument("--pause-s", type=float, default=0.0,
                    help=">0 stops at every station this long to shoot")
    ap.add_argument("--stop-every", type=float, default=None, metavar="DEG",
                    help="STOP-AND-SHOOT: drive, stop every DEG of the circle, "
                         "shoot when the lock has a fix taken at rest, drive "
                         "on. Sets --station-deg DEG and --pause-s 0.6 (unless "
                         "given). Between stops it drives at --transit-speed")
    ap.add_argument("--marker-frame", action="store_true",
                    help="the printed MARKER FRAME round the coupon "
                         "(--print-marker-frame): locks on its markers "
                         "(--lock marker), knows they lie on the floor 1 cm "
                         "below the weld, and drives on through short "
                         "stretches with none in view")
    ap.add_argument("--marker-z", type=float, default=None, metavar="M",
                    help="the markers' height above the floor, m (default: "
                         "the weld's, i.e. markers taped on the plate; 0 with "
                         "--marker-frame)")
    ap.add_argument("--print-marker-frame", metavar="PNG",
                    help="write the A4 marker frame (and a .pdf beside it): a "
                         "window for the 13 x 14.5 cm coupon with 16 small "
                         "markers round it. Print at 100%%, cut the window "
                         "out, lay it on the floor round the coupon")
    ap.add_argument("--lost-wait", type=float, default=None, metavar="S",
                    help="when the image lock loses the weld, hold this long "
                         "for you to click it again on the live page before "
                         "aborting. Default 60 when you press Start yourself, "
                         f"else {W.VISION_ABORT_S:.0f}")
    ap.add_argument("--coast-deg", type=float, default=None,
                    help="with no fix, keep driving on the last weld position "
                         "for this many degrees round the circle instead of "
                         "stopping. Default: weld_lock.MARKER_COAST_OK_DEG (60) "
                         "with --lock marker (markers take turns in the "
                         "picture), else 0")
    ap.add_argument("--transit-speed", type=float, default=0.0,
                    help="with stops: speed between them, m/s; 0 = "
                         f"{W.TRANSIT_SPEED_MS} (the slow orbit speed only "
                         "matters for shooting while moving)")
    ap.add_argument("--aim-tol", type=float, default=1.5,
                    help="capture only when the gimbal is within this of the "
                         "lock, deg (with --no-vision)")
    ap.add_argument("--mark", action="store_true",
                    help="save where the weld is on the AMR's map, from where "
                         "the AMR is parked NOW (the weld on its side at the "
                         "recorded circle, as for Record this aim), into "
                         "weld_aim.json, then exit. Needs ./run_tank.sh "
                         "--lidar mid360 running, and holds only for that run")
    ap.add_argument("--approach", action="store_true",
                    help="orbit: first drive to the marked lap start as a goal "
                         "(the planner and the policy drive, round corners), "
                         "the camera on the weld, then start the lap there "
                         "with no Start press. --mark first, in the same run "
                         "of ./run_tank.sh")
    ap.add_argument("--autofocus", action="store_true",
                    help="orbit: once the AMR has settled onto its circle, stop "
                         "and do ONE liquid lens focus sweep on the weld (after "
                         "turning the gain down if the steel is clipped), then "
                         "do the lap at that focus. Off by default for now")
    ap.add_argument("--no-live-video", action="store_true",
                    help="do not record the camera's live view to live.mp4 in "
                         "the run folder (recorded by default, from when the "
                         "camera opens to the end of the run)")
    ap.add_argument("--live-scale", type=int, default=2, metavar="N",
                    help="the live video is the camera's picture divided by N "
                         "each way (default 2: 1224 x 1024); 1 is full size "
                         "and four times the encoder's work")
    ap.add_argument("--lens-code", type=int, default=None, metavar="N",
                    help="liquid lens focus code for the lap (0-1023, what "
                         "lens_view.py shows after Autofocus on the weld at "
                         "the circle). Default: the code saved in weld_aim.json")
    ap.add_argument("--no-lens", action="store_true",
                    help="do not drive the liquid lens (it sits at its blurred "
                         "rest focus)")
    ap.add_argument("--lens-bus", type=lambda s: [int(b) for b in s.split(",")],
                    default=[1, 7], metavar="1,7",
                    help="I2C buses to look for the liquid lens driver on")
    ap.add_argument("--no-vision", action="store_true",
                    help="aim from the pose alone, no image lock")
    ap.add_argument("--lock", choices=("auto", "marker", "floor", "plate"),
                    default="auto",
                    help="what the image lock holds: auto = a printed ArUco "
                         "marker if one is in the picture when you click the "
                         "weld, else the floor patch round the weld; plate = "
                         "the bare steel coupon, found by colour in every "
                         "frame, nothing to click or lay down (weld_plate.py)")
    ap.add_argument("--print-markers", metavar="PNG",
                    help="write a printable A4 sheet of ArUco markers for "
                         "the weld lock and exit")
    ap.add_argument("--vision-aim-tol", type=float, default=0.75,
                    help="with the image lock: capture only when the weld is "
                         "MEASURED within this of the frame centre, deg")
    ap.add_argument("--vision-hz", type=float, default=10.0,
                    help="frames a second the image lock looks at")
    ap.add_argument("--light", type=int, default=255,
                    help="the gimbal lamp's level while running, 0-255")
    ap.add_argument("--no-light", action="store_true",
                    help="leave the gimbal lamp alone")
    ap.add_argument("--light-channels", nargs="+", default=None,
                    choices=("IO4", "IO5"),
                    help="the board outputs the lamp is on (default both)")
    ap.add_argument("--confirm", dest="confirm", action="store_true",
                    default=None,
                    help="orbit: wait for Start (page) or Enter before moving. "
                         "On by default on hardware")
    ap.add_argument("--no-confirm", dest="confirm", action="store_false")
    ap.add_argument("--view-port", type=int, default=8092,
                    help="the live page's port, 0 for none")
    ap.add_argument("--pose-age", type=float, default=None,
                    help="how old the node's pose is when read, s (default: "
                         "what the base reports, else FAST-LIO's 0.29)")
    ap.add_argument("--vision-max-shift", type=float, default=None,
                    help="how far the image lock may move the weld from where "
                         "it was given, m (default 0.10; 0.25 on wheel "
                         "odometry)")
    ap.add_argument("--exposure-us", type=float, default=None)
    ap.add_argument("--gain-db", type=float, default=None)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--pixel-format", default="BayerRG8")
    ap.add_argument("--node", default=DEFAULT_NODE)
    ap.add_argument("--token", default=None)
    ap.add_argument("--gimbal", default=DEFAULT_GIMBAL)
    ap.add_argument("--mount", default=MOUNT_PATH)
    ap.add_argument("--aim", default=AIM_PATH,
                    help="the recorded aim used as defaults (lens_view.py "
                         "Record this aim)")
    ap.add_argument("--no-aim", action="store_true",
                    help="ignore the recorded aim")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--write", action="store_true",
                    help="boresight: save the measured zeros to --mount")
    ap.add_argument("--print-marker", metavar="PNG",
                    help="write a printable ArUco marker for --mode boresight and exit")
    ap.add_argument("--sim", action="store_true",
                    help="simulated AMR, node, gimbal and camera; nothing real moves")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.marker_frame:
        import weld_lock as _WLf
        args.lock = "marker"
        if args.marker_z is None:
            args.marker_z = _WLf.FRAME_FLOOR_Z_M
    if args.coast_deg is None:
        import weld_lock as _WL
        args.coast_deg = (_WL.MARKER_COAST_OK_DEG if args.lock == "marker"
                          else 0.0)
    if args.stop_every is not None:
        if not 1.0 <= args.stop_every <= 180.0:
            ap.error("--stop-every wants degrees between 1 and 180")
        args.station_deg = args.stop_every
        if args.pause_s <= 0.0:
            args.pause_s = 0.6
    # Which values were GIVEN, so the recorded aim only fills the rest.
    args.focus_explicit = args.focus_m is not None
    args.direction_explicit = args.direction is not None
    args.exposure_explicit = args.exposure_us is not None or args.gain_db is not None
    if args.direction is None:
        args.direction = "ccw"
    if args.exposure_us is None:
        args.exposure_us = 2000.0
    if args.gain_db is None:
        args.gain_db = 12.0
    if args.print_marker:
        print_marker(args.print_marker)
        return 0
    if args.print_markers:
        print_marker_sheet(args.print_markers)
        return 0
    if args.print_marker_frame:
        print_marker_frame(args.print_marker_frame)
        return 0
    if args.mark:
        return do_mark(args)
    args.approach_site, args.approach_spot = None, None
    if args.approach:
        if args.mode != "orbit":
            ap.error("--approach is for --mode orbit")
        try:
            site = load_site(args.aim)
        except RuntimeError as exc:
            ap.error(str(exc))
        args.approach_site = site
        args.approach_spot = (float(site["mark_pose"][0]), float(site["mark_pose"][1]))
        if all(getattr(args, n) is None for n in
               ("weld", "weld_ahead", "weld_left", "weld_right")):
            args.weld = [float(site["weld_odom"][0]), float(site["weld_odom"][1])]
        if args.radius_m is None and not args.focus_explicit:
            args.radius_m = float(site["radius_m"])
        if site.get("weld_side") == "right" and not args.direction_explicit:
            args.direction = "cw"
        if args.confirm is None:
            args.confirm = False         # it starts itself where it arrives
    if args.mode != "boresight":
        apply_aim(args)
    else:
        if args.zone_side is None:
            args.zone_side = W.ZONE_SIDE_M
        if args.weld_z is None:
            args.weld_z = 0.0
    args.tilt_limit = getattr(args, "tilt_limit", None)
    if args.focus_m is None:
        args.focus_m = 1.2
    given = [n for n in ("weld", "weld_ahead", "weld_left", "weld_right")
             if getattr(args, n) is not None]
    if len(given) > 1:
        ap.error("give the weld ONE way: --weld, --weld-ahead, --weld-left "
                 "or --weld-right")
    if args.mode in ("track", "orbit", "boresight") and not args.sim \
            and not given:
        ap.error("say where the weld is: --weld X Y, --weld-ahead D, "
                 "--weld-left D or --weld-right D")
    if args.weld_right is not None and args.direction == "ccw":
        args.direction = "cw"
        print("--weld-right: orbiting CLOCKWISE so the weld stays on the "
              "camera's side")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
