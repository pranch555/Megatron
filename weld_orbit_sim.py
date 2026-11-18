"""weld_orbit_sim.py - the AMR, the node and the gimbal, simulated, for the orbit.

Used by `tests/test_weld_orbit.py` and by `weld_orbit_run.py --sim`. It
models the things that decide whether the lock holds, each from a measured
number rather than an ideal:

  THE BODY    sim.tank_dynamics.TankDynamics, the training plant: whole-count
              wheel quantisation (3.07 deg/s of yaw per count), stiction, the
              measured coast, and optionally the per-episode randomisation
              (yaw gain 0.8-1.25, tau, mechanical pull). The policy's command
              EMA is switched OFF, because MANUAL drive goes straight to
              cmd_to_wheels in control_node_v3._command_wheels.
  THE NODE    the 0.30 s MANUAL heartbeat (tank_api.MANUAL_HEARTBEAT_S), and a
              /api/state snapshot at 10 Hz (control_node_v3.PUBLISH_HZ)
              carrying a pose `pose_lag_s` old (FAST-LIO's lag at the node:
              0.13-0.24 s on the L2, CLAUDE.md 23.4 and 20.23; 0.105-0.141 s
              on the Mid-360, main CLAUDE.md 48.1, the default since
              2026-11-18) plus jitter. It must agree with
              weld_orbit.POSE_AGE_S less the 0.05 s publish half-period.
              An optional `blocked` flag strips forward motion and keeps the
              turn, which is safety.py case 5.
  THE GIMBAL  command-to-motion lag 0.17 s pan / 0.12 s tilt, slew 280 / 164
              deg/s, read-back at 18 Hz with 0.088 deg of noise, and 0.98 deg
              of backlash between the servo and the camera
              (tank_gimbal_calib.json, all measured 2026-09-07).

Nothing here touches hardware.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch

import colour_fusion as CF
import gimbal as GB
from sim import tank_spec_sim as S
from sim.tank_dynamics import TankDynamics
import weld_orbit as W

MANUAL_HEARTBEAT_S = 0.30      # MIRROR of tank_api.MANUAL_HEARTBEAT_S
PUBLISH_HZ = 10.0              # MIRROR of control_node_v3.PUBLISH_HZ
NODE_DT = 0.02                 # the node's 50 Hz loop


class SimAMR:
    def __init__(self, pose0: Tuple[float, float, float], seed: int = 0,
                 randomise: bool = False, pose_lag_s: float = 0.12,
                 pose_noise_m: float = 0.002, yaw_noise_deg: float = 0.1):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.dyn = TankDynamics(1)
        if randomise:
            self.dyn.randomise_idx(torch.tensor([0]))
        else:
            self.dyn.set_nominal()
        self.dyn.x[0], self.dyn.y[0], self.dyn.yaw[0] = pose0
        self.t = 0.0
        self.mode = "MANUAL"
        self.blocked = False
        # A safety state that zeroes BOTH wheels and freezes the published
        # pose: "watchdog_odom" is FAST-LIO gone silent, the 2026-10-05 LiDAR
        # link drop. None = healthy.
        self.halt: Optional[str] = None
        self.pose_lag_s = float(pose_lag_s)
        self.noise_m = float(pose_noise_m)
        self.noise_yaw = math.radians(yaw_noise_deg)
        self._cmd = (0.0, 0.0)
        self._cmd_t = -1e9
        self._hist: Deque[Tuple[float, float, float, float]] = deque(maxlen=400)
        self._snap: Optional[Dict] = None
        self._next_pub = 0.0
        self._record()

    @property
    def params(self) -> Dict:
        d = self.dyn
        return {"yaw_gain": float(d.yaw_gain[0]), "tau_scale": float(d.tau_scale[0]),
                "yaw_pull": float(d.yaw_pull[0]),
                "stiction_frac": float(getattr(d, "stiction_frac", torch.tensor([1.0]))[0])}

    def true_pose(self) -> Tuple[float, float, float]:
        return (float(self.dyn.x[0]), float(self.dyn.y[0]), float(self.dyn.yaw[0]))

    def drive(self, v: float, w: float) -> bool:
        if self.mode != "MANUAL":
            return False
        self._cmd = (float(v), float(w))
        self._cmd_t = self.t
        return True

    def _record(self) -> None:
        x, y, yaw = self.true_pose()
        self._hist.append((self.t, x, y, yaw))

    def _pose_at(self, t: float) -> Tuple[float, float, float]:
        h = self._hist
        if t <= h[0][0]:
            return h[0][1:]
        for i in range(len(h) - 1, 0, -1):
            if h[i - 1][0] <= t:
                a, b = h[i - 1], h[i]
                f = 0.0 if b[0] <= a[0] else (t - a[0]) / (b[0] - a[0])
                yaw = a[3] + f * W.wrap(b[3] - a[3])
                return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]),
                        W.wrap(yaw))
        return h[-1][1:]

    def step(self, dt: float = NODE_DT) -> None:
        fresh = self.mode == "MANUAL" and self.t - self._cmd_t <= MANUAL_HEARTBEAT_S
        v, w = self._cmd if fresh else (0.0, 0.0)
        if self.blocked and v > 0.0:
            v = 0.0                               # safety.py case 5
        if self.halt is not None:
            v, w = 0.0, 0.0                       # safety.py: watchdog, estop
        # MANUAL has no command EMA (control_node_v3._command_wheels goes
        # straight to cmd_to_wheels), but TankDynamics.step applies the
        # policy's. Pre-invert it so the filtered command lands exactly on
        # (v, w): cmd = EMA cmd_prev + (1 - EMA) a  =>  a = (x - EMA cmd)/(1-EMA)
        k = S.CMD_EMA
        av = (v - k * float(self.dyn.cmd_v[0])) / (1.0 - k)
        aw = (w - k * float(self.dyn.cmd_w[0])) / (1.0 - k)
        self.dyn.step(torch.tensor([av]), torch.tensor([aw]))
        self.t += dt
        self._record()
        if self.t >= self._next_pub:
            self._next_pub = self.t + 1.0 / PUBLISH_HZ
            if self.halt is not None and self._snap is not None:
                self._snap = dict(self._snap, t=self.t,
                                  safety={"state": self.halt})
                return                            # the pose is frozen
            x, y, yaw = self._pose_at(self.t - self.pose_lag_s)
            x += self.rng.normal(0.0, self.noise_m)
            y += self.rng.normal(0.0, self.noise_m)
            yaw = W.wrap(yaw + self.rng.normal(0.0, self.noise_yaw))
            self._snap = {"t": self.t, "mode": self.mode,
                          "pose": {"x": x, "y": y, "yaw": yaw},
                          "vel": {"v": float(self.dyn.v[0]),
                                  "w": float(self.dyn.w[0])},
                          "safety": {"state": "blocked" if self.blocked else "ok"}}

    def snapshot(self) -> Optional[Dict]:
        return self._snap


class SimGimbal:
    """A pan-tilt with the measured lag, rates, noise and backlash.

    The servo follows the target `lag` seconds late at the slew limit. The
    CAMERA sits on the far side of a backlash band from the servo: it only
    moves once the servo has taken up the slack, so it can sit up to half the
    band off the servo's reading, on whichever side it last moved from.
    """

    def __init__(self, seed: int = 0, pan: float = 0.0, tilt: float = 0.0,
                 lag_pan_s: float = 0.17, lag_tilt_s: float = 0.12,
                 fb_hz: float = 18.0, noise_deg: float = 0.088,
                 backlash_deg: float = 0.98):
        GB.load_calibration()
        self.rng = np.random.default_rng(seed + 1000)
        self.t = 0.0
        self.servo = GB.GimbalState(pan, tilt, 0.0, 0.0)
        self.cam_pan, self.cam_tilt = pan, tilt
        self.lag_pan, self.lag_tilt = lag_pan_s, lag_tilt_s
        self.fb_period = 1.0 / fb_hz
        self.noise = noise_deg
        self.half_bl = 0.5 * backlash_deg
        self._qp: Deque[Tuple[float, float]] = deque()
        self._qt: Deque[Tuple[float, float]] = deque()
        self._target = (pan, tilt)
        self._read: Optional[Tuple[float, float, float]] = None
        self._next_fb = 0.0
        self.alive = True

    def set_target(self, pan: float, tilt: float) -> None:
        self._qp.append((self.t, float(pan)))
        self._qt.append((self.t, float(tilt)))

    def step(self, dt: float) -> None:
        self.t += dt
        tp, tt = self._target
        # Each axis obeys a command its own measured lag after it was sent.
        while self._qp and self._qp[0][0] <= self.t - self.lag_pan:
            tp = self._qp.popleft()[1]
        while self._qt and self._qt[0][0] <= self.t - self.lag_tilt:
            tt = self._qt.popleft()[1]
        self._target = (tp, tt)
        self.servo = GB.step_towards(self.servo, tp, tt, dt)
        for name in ("pan", "tilt"):
            sv = getattr(self.servo, f"{name}_deg")
            cam = getattr(self, f"cam_{name}")
            if sv - cam > self.half_bl:
                cam = sv - self.half_bl
            elif cam - sv > self.half_bl:
                cam = sv + self.half_bl
            setattr(self, f"cam_{name}", cam)
        if self.alive and self.t >= self._next_fb:
            self._next_fb = self.t + self.fb_period
            self._read = (self.servo.pan_deg + self.rng.normal(0.0, self.noise),
                          self.servo.tilt_deg + self.rng.normal(0.0, self.noise),
                          self.t)

    def read(self) -> Optional[Tuple[float, float, float]]:
        return self._read if self.alive else None

    def true_angles(self) -> Tuple[float, float]:
        return self.cam_pan, self.cam_tilt


def run_closed_loop(mission, amr: SimAMR, gim: SimGimbal,
                    true_mount: CF.CameraMount, t_max: float = 300.0,
                    tick_hz: float = 20.0, burst: int = 3,
                    frame_hz: float = 10.0, exposure_s: float = 0.002,
                    on_tick=None, vision: Optional["SimVision"] = None,
                    true_weld=None) -> Dict:
    """Run a mission against the simulation until it finishes.

    The runner's own loop, in simulated time: every 1/tick_hz it reads the
    newest snapshot and gimbal report, ticks the mission, sends the drive and
    the gimbal target. A capture request is served the way the camera would
    serve it: `burst` frames at `frame_hz`, each scored with the TRUE weld
    position in the TRUE image and the weld's image speed (blur), then
    reported back as taken.

    `true_mount` is the camera as it REALLY is; the mission may have been
    built with a different (miscalibrated) one. `true_weld` is where the weld
    REALLY is (default: where the mission was told); every shot is scored
    against it. `vision` puts the camera and weld_lock.FloorTracker in the
    loop: frames rendered through the TRUE camera, tracked with the BELIEVED
    pose, mount and gimbal read-back, exactly as the runner does.
    """
    weld = mission.geo.weld if hasattr(mission, "geo") else mission.weld
    if true_weld is not None:
        weld = tuple(float(v) for v in true_weld)
    tick = 1.0 / tick_hz
    next_tick = 0.0
    snap_seen = None
    pose_rx_t = None
    grx = None
    shots = []
    pending = []                  # (t_frame, station, frame index, info)
    trace = []
    prev_uv = None
    worst_true_aim = 0.0
    events = []

    def true_view():
        pose = amr.true_pose()
        pan, tilt = gim.true_angles()
        u, v, depth = W.project(pose, weld, true_mount, pan, tilt)
        aim = W.aim_error_deg(pose, weld, true_mount, pan, tilt)
        _r, t, _a = W.camera_axis(pose, true_mount, pan, tilt)
        slant = float(np.linalg.norm(np.asarray(weld) - t))
        return pose, u, v, aim, slant

    while amr.t < t_max:
        amr.step(NODE_DT)
        gim.step(NODE_DT)
        pose, u, v, aim_true, slant_true = true_view()
        speed = 0.0 if prev_uv is None else math.hypot(u - prev_uv[0],
                                                       v - prev_uv[1]) / NODE_DT
        prev_uv = (u, v)

        if vision is not None:
            vision.step(amr, gim, mission, snap_seen, pose_rx_t, grx)

        while pending and pending[0][0] <= amr.t:
            _tf, k, i, info = pending.pop(0)
            shots.append(dict(info, frame=i, t=amr.t, u=u, v=v,
                              aim_true_deg=aim_true, slant_true=slant_true,
                              img_speed_pxs=speed,
                              blur_px=speed * exposure_s,
                              in_frame=(0 <= u < W.IMAGE_W_PX
                                        and 0 <= v < W.IMAGE_H_PX),
                              v_cmd=amr._cmd[0]))
            if i == burst - 1:
                mission.capture_result(k, True)

        if amr.t + 1e-9 < next_tick:
            continue
        next_tick += tick
        snap = amr.snapshot()
        if snap is not None and snap is not snap_seen:
            snap_seen, pose_rx_t = snap, amr.t
        g = gim.read()
        if g is not None and (grx is None or g[2] != grx[2]):
            grx = (g[0], g[1], g[2], amr.t)
        obs = W.Obs(t=amr.t)
        if snap_seen is not None:
            p = snap_seen["pose"]
            obs.pose = (p["x"], p["y"], p["yaw"])
            obs.pose_rx_t = pose_rx_t
            obs.v, obs.w = snap_seen["vel"]["v"], snap_seen["vel"]["w"]
            obs.mode = amr.mode
            obs.safety = snap_seen["safety"]["state"]
        if grx is not None and gim.alive:
            obs.gimbal = (grx[0], grx[1])
            obs.gimbal_rx_t = grx[3]
        if vision is not None:
            obs.vision, obs.vision_note = vision.fix, vision.note
            obs.vision_misses = vision.tracker.misses
            obs.vision_lock_id = (vision.tracker.lock_id
                                  if vision.tracker.locked else None)
        out = mission.step(obs)
        if vision is not None and out.lock_request is not None:
            vision.request = out.lock_request
        events.extend(out.events)
        if out.drive is not None:
            amr.drive(*out.drive)
        if out.gimbal is not None:
            gim.set_target(*out.gimbal)
        if out.capture is not None:
            for i in range(burst):
                pending.append((amr.t + i / frame_hz, out.capture["station"], i,
                                dict(out.capture)))
        tele = dict(out.tele, t=amr.t, phase=out.phase, aim_true=aim_true,
                    slant_true=slant_true, u=u, v=v, img_speed=speed,
                    v_cmd=amr._cmd[0])
        trace.append(tele)
        if getattr(mission, "phase", "") == W.ORBIT:
            worst_true_aim = max(worst_true_aim, aim_true)
        if on_tick is not None:
            on_tick(amr, gim, mission, out)
        if getattr(mission, "phase", None) in (W.DONE, W.ABORT) and not pending:
            break
    return {"shots": shots, "trace": trace, "events": events,
            "phase": getattr(mission, "phase", None),
            "reason": getattr(mission, "reason", ""),
            "worst_true_aim_orbit": worst_true_aim, "t_end": amr.t}


# ==========================================================================
# what the camera SEES: a synthetic weld on carpet, rendered through the TRUE
# camera, for the image lock (weld_lock.py)
# ==========================================================================

def make_weld_texture(size_m: float = 0.6, res_m: float = 0.00025,
                      seed: int = 0, marker=None) -> np.ndarray:
    """A top-down picture of a butt weld between two plates, on carpet.

    The weld point is the CENTRE of the texture. The seam runs along x, so a
    template round it is mostly one long line, which is the hard case for a
    matcher (a line matches itself all along its length); the bead ripple,
    the plates' brushed grain and scratches, and the carpet are what pin the
    match along it. Nothing here is a photograph: it is the texture classes a
    real coupon has, at about the right scales.
    """
    import cv2
    rng = np.random.default_rng(seed)
    n = int(round(size_m / res_m))
    hs = 0.5 * size_m
    c = (np.arange(n) - 0.5 * (n - 1)) * res_m
    x = c[None, :].repeat(n, 0)
    y = -c[:, None].repeat(n, 1)

    def blur(sig_px, sx=None):
        a = rng.normal(0.0, 1.0, (n, n)).astype(np.float32)
        b = cv2.GaussianBlur(a, (0, 0), sigmaX=sx or sig_px, sigmaY=sig_px)
        return b / max(1e-6, float(b.std()))

    img = 92.0 + 16.0 * blur(0.0006 / res_m) + 9.0 * blur(0.004 / res_m)
    plate = (np.abs(x) < 0.12) & (np.abs(y) < 0.075)
    grain = 7.0 * blur(0.0003 / res_m, sx=0.006 / res_m)
    scale = 9.0 * blur(0.012 / res_m)
    img = np.where(plate, 148.0 + grain + scale, img)
    for _ in range(40):                        # scratches on the plates
        x0, y0 = rng.uniform(-0.11, 0.11), rng.uniform(-0.07, 0.07)
        a = rng.uniform(0, math.pi)
        ln = rng.uniform(0.01, 0.05)
        p0 = (int((x0 + hs) / res_m), int((hs - y0) / res_m))
        p1 = (int((x0 + ln * math.cos(a) + hs) / res_m),
              int((hs - y0 - ln * math.sin(a)) / res_m))
        val = float(rng.choice([90.0, 200.0]))
        tmp = np.zeros((n, n), np.float32)
        cv2.line(tmp, p0, p1, 1.0, 2)
        img = np.where((tmp > 0) & plate, val, img)
    bead_w = 0.008
    bead = (np.abs(y) < 0.5 * bead_w) & (np.abs(x) < 0.11)
    period = 0.0016
    ripple = np.cos(2 * math.pi * (x / period + np.abs(y) / (1.3 * period)))
    prof = np.cos(np.clip(np.abs(y) / (0.5 * bead_w), 0, 1) * 0.5 * math.pi)
    img = np.where(bead, 120.0 + 70.0 * prof + 22.0 * ripple * prof,
                   img).astype(np.float32)
    for _ in range(120):                       # spatter
        px = rng.normal(0.0, 0.05)
        py = rng.normal(0.0, 0.012)
        if abs(px) > 0.11 or abs(py) > 0.07:
            continue
        cv2.circle(img, (int((px + hs) / res_m), int((hs - py) / res_m)),
                   int(rng.uniform(1, 4)), float(rng.uniform(170, 230)), -1)
    # (aruco id, (dx, dy) of its centre from the weld, side in metres), or a
    # list of them: printed ArUco tags, white border and all, flat on the plate.
    marks = ([] if marker is None else
             [marker] if isinstance(marker[0], (int, np.integer)) else list(marker))
    for mid, (mdx, mdy), side in marks:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        px = int(round(side / res_m))
        tag = cv2.aruco.generateImageMarker(d, int(mid), px).astype(np.float32)
        brd = px // 6
        tag = cv2.copyMakeBorder(tag, brd, brd, brd, brd, cv2.BORDER_CONSTANT,
                                 value=245.0)
        cu = int(round((mdx + hs) / res_m))
        cv = int(round((hs - mdy) / res_m))
        hh = tag.shape[0] // 2
        img[cv - hh:cv - hh + tag.shape[0], cu - hh:cu - hh + tag.shape[1]] = tag
    return np.clip(img, 0, 255).astype(np.uint8)


_LAMP: Dict[Tuple[int, int], np.ndarray] = {}


def _lamp(h_px: int, w_px: int, cx: float, cy: float) -> np.ndarray:
    """The lamp's falloff over the frame, built once per frame size."""
    key = (h_px, w_px)
    if key not in _LAMP:
        yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.45 * w_px) ** 2
        _LAMP[key] = (0.55 + 0.45 * np.exp(-0.5 * r2)).astype(np.float32)
    return _LAMP[key]


def render_view(tex: np.ndarray, tex_res_m: float, weld_xy, pose, mount,
                pan: float, tilt: float, plane_z: float = 0.0,
                scale: int = 4, noise: float = 2.0, lamp: bool = True,
                rng=None) -> np.ndarray:
    """The grey picture the camera takes, shrunk `scale` times, exactly as
    `blackfly.grey_small` would hand it to the tracker.

    `pose`, `mount`, `pan` and `tilt` must be the TRUE ones: this is the
    world, not the belief. The texture's centre sits at `weld_xy`. The lamp
    rides on the gimbal, so it lights the middle of every frame brightest.
    """
    import cv2
    import weld_lock as WL
    h_px, w_px = W.IMAGE_H_PX // scale, W.IMAGE_W_PX // scale
    f, cx, cy = WL.intrinsics((h_px, w_px), scale)
    hmg = WL.homography(pose, mount, pan, tilt, plane_z, f, cx, cy)
    n = tex.shape[0]
    half = 0.5 * (n - 1) * tex_res_m
    x0, y0 = float(weld_xy[0]) - half, float(weld_xy[1]) + half
    # floor -> texture pixel
    t_from_floor = np.array([[1.0 / tex_res_m, 0.0, -x0 / tex_res_m],
                             [0.0, -1.0 / tex_res_m, y0 / tex_res_m],
                             [0.0, 0.0, 1.0]])
    m = t_from_floor @ np.linalg.inv(hmg)          # image pixel -> texture
    img = cv2.warpPerspective(tex, m, (w_px, h_px),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    if lamp:
        img *= _lamp(h_px, w_px, cx, cy)
    if noise > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        img += rng.normal(0.0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


_TEXTURE_CACHE: Dict[int, np.ndarray] = {}
TEX_RES_M = 0.00025


def weld_texture(seed: int = 1) -> np.ndarray:
    """make_weld_texture, built once per seed (it takes ~2 s)."""
    if seed not in _TEXTURE_CACHE:
        _TEXTURE_CACHE[seed] = make_weld_texture(res_m=TEX_RES_M, seed=seed)
    return _TEXTURE_CACHE[seed]


class SimVision:
    """The Blackfly, the lamp and the image lock, inside run_closed_loop.

    Frames are rendered through the TRUE pose, TRUE mount and TRUE camera
    angles (backlash included) and handed to `weld_lock.FloorTracker` with
    what the runner would have: the BELIEVED mount, the newest pose snapshot
    carried forward by its age, and the gimbal's READ-BACK. Frames shot while
    the gimbal is moving are skipped, as the runner skips them.

    `click_weld`: answer a lock request the way the operator would, by
    clicking where the weld really is in the picture. Off, the tracker locks
    on the point it was asked for (the believed weld) and holds THAT.
    `blackout`: (t0, t1) during which the picture is a flat grey (a hand over
    the lens, the lamp failing), to make the lock be lost.
    """

    def __init__(self, true_mount: CF.CameraMount,
                 believed_mount: CF.CameraMount, true_weld,
                 frame_hz: float = 10.0, seed: int = 0, tex_seed: int = 1,
                 click_weld: bool = True, blackout=None, noise: float = 2.0,
                 pose_age_s: float = W.POSE_AGE_S, plane_z: float = 0.0,
                 marker=None):
        import weld_lock as WL
        self.WL = WL
        self.tex = (weld_texture(tex_seed) if marker is None else
                    make_weld_texture(res_m=TEX_RES_M, seed=tex_seed,
                                      marker=marker))
        self.true_mount = true_mount
        self.mount = believed_mount
        self.true_weld = tuple(float(v) for v in true_weld)
        self.period = 1.0 / frame_hz
        self.rng = np.random.default_rng(seed + 2000)
        self.click = bool(click_weld)
        self.blackout = blackout
        self.noise = float(noise)
        self.pose_age = float(pose_age_s)
        self.tracker = (WL.FloorTracker(plane_z=plane_z) if marker is None
                        else WL.MarkerTracker(plane_z=plane_z))
        self.fix = None
        self.note = ""
        self.request = None
        self._next = 0.0
        self.frames = 0
        self.skipped_moving = 0
        self.locks = []
        self._rb: Deque[Tuple[float, float, float]] = deque(maxlen=64)

    def _still(self, t: float, window_s: float, tol_deg: float = 0.3) -> bool:
        """weld_orbit_run.GimbalIO.still_at, on the simulated read-back."""
        pts = [(a, b) for tt, a, b in self._rb if t - window_s <= tt <= t]
        if len(pts) < 2:
            return False
        return (max(a for a, _ in pts) - min(a for a, _ in pts) <= tol_deg
                and max(b for _, b in pts) - min(b for _, b in pts) <= tol_deg)

    def step(self, amr: SimAMR, gim: SimGimbal, mission, snap, pose_rx_t,
             grx) -> None:
        if grx is not None and (not self._rb or self._rb[-1][0] != grx[3]):
            self._rb.append((grx[3], grx[0], grx[1]))
        if amr.t < self._next:
            return
        self._next = amr.t + self.period
        if snap is None or grx is None:
            return
        lock = getattr(mission, "lock", None)
        if (lock is not None and not lock.quiet(amr.t)) or not self._still(
                amr.t, 0.4 if self.request is not None else 0.15):
            self.skipped_moving += 1
            return
        tpose = amr.true_pose()
        tpan, ttilt = gim.true_angles()
        if self.blackout and self.blackout[0] <= amr.t <= self.blackout[1]:
            img = np.full((W.IMAGE_H_PX // 4, W.IMAGE_W_PX // 4), 60, np.uint8)
        else:
            img = render_view(self.tex, TEX_RES_M, self.true_weld[:2], tpose,
                              self.true_mount, tpan, ttilt,
                              plane_z=self.true_weld[2], noise=self.noise,
                              rng=self.rng)
        self.frames += 1
        p = snap["pose"]
        bpose = W.predict((p["x"], p["y"], p["yaw"]), snap["vel"]["v"],
                          snap["vel"]["w"],
                          self.pose_age + (amr.t - pose_rx_t))
        pan, tilt = grx[0], grx[1]
        if self.request is not None:
            req, self.request = self.request, None
            if self.click:
                u, v, _d = W.project(tpose, self.true_weld, self.true_mount,
                                     tpan, ttilt)
                ok, msg = self.tracker.lock_at_pixel(img, bpose, self.mount,
                                                     pan, tilt, u, v)
            else:
                ok, msg = self.tracker.lock(img, bpose, self.mount, pan, tilt,
                                            req)
            self.locks.append((amr.t, ok, msg))
            self.note = "" if ok else msg
            return
        fx = self.tracker.update(img, bpose, self.mount, pan, tilt, amr.t)
        if fx is not None:
            self.fix = fx
            self.note = ""
        else:
            self.note = self.tracker.last.get("reason", "")
