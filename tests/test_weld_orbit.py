"""weld_orbit: the camera stays locked on the weld while the AMR drives round it.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_weld_orbit.py

Closed loop against `weld_orbit_sim`: the TRAINING plant (whole-count wheel
quantisation, stiction, coast, optionally randomised yaw gain / tau / pull),
the node's 10 Hz snapshot carrying a pose 0.24 s old, and a gimbal with the
measured 0.17 s lag, 0.98 deg backlash and 0.088 deg read noise. Every check
of the lock is scored against the TRUE camera on the TRUE pose, never against
what the mission believes.

NOT TESTED HERE, and it is the biggest unknown: track vibration. The sim's
chassis is rigid. The smear bounds below are the floor, not the forecast.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np                                            # noqa: E402

import gimbal as GB                                           # noqa: E402
GB.load_calibration()
import colour_fusion as CF                                    # noqa: E402
import weld_orbit as W                                        # noqa: E402
import weld_orbit_sim as WS                                   # noqa: E402

fails = []
n_checks = [0]


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


MOUNT = CF.CameraMount()


def orbit(seed, randomise=True, direction=+1, focus=1.2, lag=0.12,
          pause=0.0, start_off=(0.15, -0.10, 15.0), mount=MOUNT,
          true_mount=None, on_tick=None, t_max=400.0, cfg_kw=None,
          start_radial=None):
    geo = W.OrbitGeometry.solve((0.3, -0.2), 0.0, focus, mount, direction)
    cfg = W.MissionConfig(pause_s=pause, **(cfg_kw or {}))
    mis = W.OrbitMission(geo, mount, cfg)
    rng = np.random.default_rng(seed)
    th = rng.uniform(-math.pi, math.pi)
    st = geo.tangent_pose(th)
    if start_radial is not None:          # straight OUT from the circle
        st = (st[0] + start_radial * math.cos(th),
              st[1] + start_radial * math.sin(th), st[2])
    else:
        st = (st[0] + start_off[0], st[1] + start_off[1],
              st[2] + math.radians(start_off[2]))
    amr = WS.SimAMR(st, seed=seed, randomise=randomise, pose_lag_s=lag)
    gim = WS.SimGimbal(seed=seed)
    res = WS.run_closed_loop(mis, amr, gim, true_mount or mount, t_max=t_max,
                             on_tick=on_tick)
    res["geo"], res["mis"], res["amr"], res["start"] = geo, mis, amr, st
    shots = res["shots"]
    orb = [r for r in res["trace"] if r["phase"] == W.ORBIT]
    res["stations"] = len({s["station"] for s in shots})
    res["max_er"] = max((abs(r["e_r"]) for r in orb), default=float("nan"))
    sp = np.array([s["img_speed_pxs"] for s in shots]) if shots else np.array([0.0])
    res["sp95"], res["spmax"] = float(np.percentile(sp, 95)), float(sp.max())
    res["aim_max"] = max((s["aim_true_deg"] for s in shots), default=float("nan"))
    res["slant"] = (min((s["slant_true"] for s in shots), default=float("nan")),
                    max((s["slant_true"] for s in shots), default=float("nan")))
    return res


# ==========================================================================
print("== 1. the lock's kinematics: the axis goes THROUGH the weld ==")
rng = np.random.default_rng(7)
worst_aim = worst_px = 0.0
for _ in range(300):
    m = CF.CameraMount(base_x_m=rng.uniform(-0.15, 0.05), base_y_m=rng.uniform(-0.03, 0.03),
                       base_z_m=rng.uniform(0.3, 0.55), lever_x_m=rng.uniform(-0.05, 0.08),
                       lever_y_m=rng.uniform(-0.04, 0.04), lever_z_m=rng.uniform(-0.04, 0.04),
                       pan_zero_deg=rng.uniform(-5, 5), tilt_zero_deg=rng.uniform(-5, 5))
    pose = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-math.pi, math.pi))
    ang = rng.uniform(-math.pi, math.pi)
    d = rng.uniform(0.8, 2.0)
    tgt = (pose[0] + d * math.cos(ang), pose[1] + d * math.sin(ang), rng.uniform(0.0, 0.2))
    p, t, _l, _s = W.look_at(pose, tgt, m)
    worst_aim = max(worst_aim, W.aim_error_deg(pose, tgt, m, p, t))
    u, v, _ = W.project(pose, tgt, m, p, t)
    worst_px = max(worst_px, math.hypot(u - W.CX_PX, v - W.CY_PX))
check("300 random mounts (levers to 8 cm, zeros to 5 deg), poses and welds: the "
      "optical axis passes through the weld", worst_aim < 1e-5,
      f"worst {worst_aim:.2e} deg")
check("... and the weld projects to the image centre", worst_px < 1e-3,
      f"worst {worst_px:.2e} px")

pose = (0.0, 0.0, 0.0)
p, t, _l, _s = W.look_at(pose, (0.0, 1.0, 0.0), MOUNT)
check("a weld on the AMR's LEFT needs a POSITIVE pan (pan is left-positive)", p > 60.0,
      f"pan {p:+.1f}")
check("a weld on the floor below the lens needs a POSITIVE tilt (down-positive)",
      0.0 < t < 30.0, f"tilt {t:+.1f}")
u, v, _ = W.project(pose, (0.0, 1.0, 0.0), MOUNT, p + 1.0, t)
check("pan the camera 1 deg further LEFT and the weld moves RIGHT in the image",
      u > W.CX_PX + 0.8 * W.F_PX * math.radians(1.0),
      f"u {u - W.CX_PX:+.0f} px, expected ~+{W.F_PX * math.radians(1):.0f}")
u, v, _ = W.project(pose, (0.0, 1.0, 0.0), MOUNT, p, t - 1.0)
check("tilt the camera 1 deg UP and the weld moves DOWN in the image",
      v > W.CY_PX + 100, f"v {v - W.CY_PX:+.0f} px")
mz = CF.CameraMount(pan_zero_deg=3.0, tilt_zero_deg=-2.0)
p2, t2, _l, _s = W.look_at(pose, (0.0, 1.0, 0.0), mz)
check("the zeros are SUBTRACTED from the command: a +3 deg pan zero commands 3 deg less",
      abs((p - p2) - 3.0) < 1e-6 and abs((t - t2) + 2.0) < 1e-6,
      f"pan {p:.3f} -> {p2:.3f}, tilt {t:.3f} -> {t2:.3f}")

# ==========================================================================
print("\n== 2. optics: the 16 mm liquid lens, WELD_INSPECTION.md 8.31's table ==")
check("the lens is the 16 mm liquid lens at its fixed f/5, not the 25 mm Fujinon",
      W.LENS_F_MM == 16.0 and W.DEFAULT_F_NUMBER == 5.0,
      f"{W.LENS_F_MM} mm f/{W.DEFAULT_F_NUMBER}")
near, far = W.dof_band(1.0)
check("f/5 focused at 1.0 m is sharp 0.903-1.120 m (8.31's table)",
      abs(near - 0.903) < 0.003 and abs(far - 1.120) < 0.003, f"{near:.3f}-{far:.3f}")
near, far = W.dof_band(0.722)
check("... and at the lap's 0.722 m, 0.670-0.783 m: the 0.714-0.784 m the "
      "October laps measured fits in it",
      abs(near - 0.670) < 0.003 and abs(far - 0.783) < 0.003, f"{near:.3f}-{far:.3f}")
check("1 deg/s for 15 ms smears 1.5 px at 5839 px of focal length",
      abs(W.blur_px(1.0, 0.015) - 1.529) < 0.01, f"{W.blur_px(1.0, 0.015):.3f} px")
check("half field of view 11.8 x 9.9 deg (8.31: 23.7 x 19.9 whole)",
      abs(W.HALF_HFOV_DEG - 11.84) < 0.02 and abs(W.HALF_VFOV_DEG - 9.95) < 0.02,
      f"{W.HALF_HFOV_DEG:.2f} x {W.HALF_VFOV_DEG:.2f}")

# ==========================================================================
print("\n== 3. the orbit's geometry, and its refusals ==")
geo = W.OrbitGeometry.solve((0.0, 0.0), 0.0, 1.2, MOUNT, +1)
_p, _t, _l, slant = W.look_at(geo.tangent_pose(1.0), geo.weld, MOUNT)
check("on the solved circle the lens is AT the focus distance, at any azimuth",
      abs(slant - 1.2) < 1e-3, f"slant {slant:.4f} m at R {geo.radius_m:.4f}")
check("1.2 m of focus is a 1.125 m chassis circle (the table in the docstring)",
      abs(geo.radius_m - 1.125) < 0.002, f"R {geo.radius_m:.4f}")
pans = [W.look_at(geo.tangent_pose(th), geo.weld, MOUNT)[0]
        for th in np.linspace(-math.pi, math.pi, 13)]
check("ON THE CIRCLE THE PAN IS CONSTANT: the lock only ever trims",
      max(pans) - min(pans) < 1e-6, f"pan {min(pans):.4f}-{max(pans):.4f} round the whole lap")
try:
    W.OrbitGeometry.solve((0.0, 0.0), 0.0, 0.75, MOUNT, +1)
    check("a focus too close for the 30 deg tilt stop is refused", False)
except W.OrbitError as exc:
    check("a focus too close for the 30 deg tilt stop is refused, NAMING the tilt",
          "tilt" in str(exc), str(exc)[:70])
try:
    W.OrbitGeometry.solve((0.0, 0.0), 0.0, 1.0, MOUNT, +1, zone_side_m=1.6)
    check("a zone too big for the circle is refused", False)
except W.OrbitError as exc:
    check("a zone too big for the circle is refused, NAMING the zone", "zone" in str(exc),
          str(exc)[:70])
gcw = W.OrbitGeometry.solve((0.0, 0.0), 0.0, 1.2, MOUNT, -1)
check("clockwise keeps the weld on the RIGHT: pan negative", gcw.pan_nom_deg < -60,
      f"pan {gcw.pan_nom_deg:+.1f}")
check("the default speed puts the orbit's yaw on a WHOLE board count",
      abs(W.orbit_speed_for_counts(geo, 2) / geo.radius_m / W.YAW_PER_COUNT - 2.0) < 1e-9)

# ==========================================================================
print("\n== 4. the stations ==")
for d in (+1, -1):
    st = W.Stations(10.0, d, math.radians(170.0))
    th = math.radians(170.0)
    got = []
    for _ in range(400):
        th += d * math.radians(1.0)
        st.update(W.wrap(th))
        k = st.owed()
        if k is not None:
            st.take(k)
            got.append(k)
        if st.complete():
            break
    check(f"{'CCW' if d > 0 else 'CW'} across +-180: all 36 stations, in order, once",
          got == list(range(36)), f"{len(got)} taken")
st = W.Stations(10.0, +1, 0.0)
th = 0.0
for _ in range(370):
    th += math.radians(1.0)
    st.update(W.wrap(th))
    k = st.owed()
    if k is not None and k != 5:
        st.take(k)
check("a station whose window passes untaken is MISSED, and only it",
      st.missed == [5] and len(st.done) == 35, f"missed {st.missed}")
for _ in range(60):
    th += math.radians(1.0)
    st.update(W.wrap(th))
    k = st.owed()
    if k is not None:
        st.take(k)
check("the second lap takes ONLY the missed station", st.complete() and st.missed == [],
      f"done {len(st.done)}")

# 45 deg stops (WELD_INSPECTION.md 8.28): with half-spacing windows a stop
# taken the moment its window opened came 22.5 deg early, and stations 0 and
# 1 were shot 5 deg apart. Nothing is taken in the first 20 deg here, as
# ORBIT_SETTLE_S does on the robot, so station 0 must come at the END.
st = W.Stations(45.0, +1, 0.0, W.STATION_TOL_DEG)
th, taken = 0.0, {}
for _ in range(1000):
    th += math.radians(0.5)
    p = st.update(W.wrap(th))
    k = st.owed()
    if k is not None and p >= 20.0:
        st.take(k)
        taken[k] = p
    if p >= st.lap_end():
        break
marks = {k: 360.0 if k == 0 else 45.0 * k for k in range(8)}
worst = max((abs(taken[k] - marks[k]) for k in taken), default=float("nan"))
check("45 deg stops with the 5 deg window: all 8 taken, each within 5 deg of "
      "its mark, station 0 on the way past the start",
      len(taken) == 8 and worst <= W.STATION_TOL_DEG + 1e-9,
      f"{len(taken)} taken, worst {worst:.1f} deg off; at {sorted(round(v, 1) for v in taken.values())}")
check("at 10 deg spacing the 5 deg window IS the old half-spacing one",
      W.Stations(10.0, +1, 0.0, W.STATION_TOL_DEG).tol == W.Stations(10.0, +1, 0.0).tol == 5.0)

# ==========================================================================
print("\n== 5. closed loop, nominal: a full lap with the lock on ==")
r = orbit(1, randomise=False)
check("acquire -> enter -> orbit -> DONE", r["phase"] == W.DONE, r["reason"])
check("36 of 36 stations", r["stations"] == 36, f"{r['stations']}")
tol = r["geo"].dist_tol_m()
check("the circle holds inside the lens's sharp band", r["max_er"] < tol,
      f"max radial {r['max_er'] * 100:.1f} cm vs {tol * 100:.1f}")
check("every frame's TRUE slant is inside the lens's sharp band",
      r["geo"].near_m < r["slant"][0] and r["slant"][1] < r["geo"].far_m,
      f"{r['slant'][0]:.3f}-{r['slant'][1]:.3f} in {r['geo'].near_m:.3f}-{r['geo'].far_m:.3f}")
check("the TRUE aim stays under 1.5 deg at every shot (frame half-height 6.4)",
      r["aim_max"] < 1.5, f"worst {r['aim_max']:.2f} deg")
check("the weld is in the picture in every frame",
      all(s["in_frame"] for s in r["shots"]), f"{len(r['shots'])} frames")
check(f"weld image speed at the shot: p95 under {W.SIM_SHOT_SPEED_P95_PXS:.0f} px/s "
      f"(the plan printout's bound)", r["sp95"] <= W.SIM_SHOT_SPEED_P95_PXS,
      f"p95 {r['sp95']:.0f}")
check(f"... and the worst shot under {W.SIM_SHOT_SPEED_MAX_PXS:.0f} px/s",
      r["spmax"] <= W.SIM_SHOT_SPEED_MAX_PXS, f"worst {r['spmax']:.0f}")
honest = [e for e in r["events"] if e[0] == W.ABORT]
check("an honest lap never aborts (a guard that false-alarms gets ignored, 16.12)",
      not honest)

# ==========================================================================
print("\n== 6. robustness: randomised plant, both directions, wrong lag guess ==")
cases = [(2, {}), (3, {}), (4, {}), (5, {"direction": -1}), (6, {"focus": 1.0}),
         (7, {"lag": 0.13})]
for seed, kw in cases:
    r = orbit(seed, **kw)
    yg = r["amr"].params["yaw_gain"]
    ok = (r["phase"] == W.DONE and r["stations"] == 36
          and r["max_er"] < r["geo"].dist_tol_m() and r["aim_max"] < 1.5
          and r["spmax"] <= W.SIM_SHOT_SPEED_MAX_PXS)
    check(f"seed {seed} {kw or ''}: done, 36/36, inside the band, aim < 1.5, smear bound",
          ok, f"{r['phase']} {r['stations']} er {r['max_er'] * 100:.1f} cm aim "
              f"{r['aim_max']:.2f} speed {r['spmax']:.0f} yaw_gain {yg:.3f} {r['reason']}")

# ==========================================================================
print("\n== 7. stop-and-shoot (--pause-s): the fallback for dim light ==")
r = orbit(8, pause=0.6)
check("done with 36 of 36", r["phase"] == W.DONE and r["stations"] == 36, r["reason"])
check(f"standing still: worst weld image speed under {W.SIM_PAUSE_SPEED_MAX_PXS:.0f} px/s",
      r["spmax"] <= W.SIM_PAUSE_SPEED_MAX_PXS, f"worst {r['spmax']:.1f}")
check("the drive command was ZERO at every shot",
      all(abs(s["v_cmd"]) < 1e-9 for s in r["shots"]))
# The robot's case (WELD_INSPECTION.md 8.28): 45 deg stops at the transit
# speed. Every shot within the 5 deg window of its mark, and the lap over by
# lap_end, never a second lap.
r = orbit(8, pause=0.6, cfg_kw={"station_deg": 45.0})
mk = {k: (360.0 if k == 0 else 45.0 * k) for k in range(8)}
offs = [abs(s["progress_deg"] - mk[s["station"]]) for s in r["shots"]]
st = r["mis"].stations
check("45 deg stop-and-shoot: done with 8 of 8, every shot within 5 deg of "
      "its mark",
      r["phase"] == W.DONE and r["stations"] == 8 and max(offs) <= W.STATION_TOL_DEG,
      f"{r['stations']} stations, worst {max(offs):.1f} deg off, {r['reason'][:40]}")
check("... and it stops after ONE lap (never past 360 + the window)",
      st.progress <= st.lap_end() + 1.0, f"ended at {st.progress:.1f} deg")

# ==========================================================================
print("\n== 8. the guards, which must FIRE (and section 5 shows they stay quiet) ==")


def at_progress(deg, fn):
    def tick(amr, gim, mis, out):
        if mis.phase == W.ORBIT and mis.stations.progress >= deg:
            fn(amr, gim)
    return tick


r = orbit(11, on_tick=at_progress(90.0, lambda a, g: setattr(a, "mode", "ESTOP")))
check("ESTOP mid-lap: ABORT, naming MANUAL", r["phase"] == W.ABORT
      and "MANUAL" in r["reason"], r["reason"][:60])
r = orbit(12, on_tick=at_progress(90.0, lambda a, g: setattr(g, "alive", False)))
check("the gimbal goes silent mid-lap: ABORT, naming the gimbal",
      r["phase"] == W.ABORT and "gimbal" in r["reason"], r["reason"][:60])
r = orbit(13, start_radial=0.9)
moved = math.hypot(r["amr"].true_pose()[0] - r["start"][0],
                   r["amr"].true_pose()[1] - r["start"][1])
check("started 0.9 m off the circle: refused BEFORE moving, with a start point",
      r["phase"] == W.ABORT and "off the circle" in r["reason"] and moved < 0.01,
      f"moved {moved * 100:.1f} cm; {r['reason'][:60]}")
r = orbit(14, on_tick=at_progress(90.0, lambda a, g: setattr(a, "blocked", True)))
check("the safety layer strips forward motion: ABORT on no progress, not a spin forever",
      r["phase"] == W.ABORT and "progress" in r["reason"], r["reason"][:60])
r = orbit(15, on_tick=at_progress(90.0, lambda a, g: setattr(a, "halt", "watchdog_odom")))
check("the LiDAR goes silent mid-lap (2026-10-05: its network link dropped, "
      "the pose froze, the node zeroed the wheels): ABORT naming the LiDAR "
      "cable, not 'blocked?'", r["phase"] == W.ABORT and "LiDAR" in r["reason"]
      and "blocked?" not in r["reason"], r["reason"][:70])
check("... and a healthy or unknown safety state explains nothing",
      W.safety_why("ok") == "" and W.safety_why(None) == ""
      and W.safety_why("blocked") == "")

# ==========================================================================
print("\n== 9. the gimbal deadband is load bearing ==")
# Measured over six randomised seeds on 2026-10-02: the worst shot averaged
# 1914 px/s with the lock chasing every hundredth of a degree and 273 px/s
# with the deadband and quiet window, a 7x drop, ranging 1.5x to 15x per
# run. ONE seed is a draw (seed 1 nominal gave only 1.4x), so this compares
# the SUM over three. "off" also switches off the 0.25 s smoothing of the
# wanted angle (2026-10-05), which is part of the same lock.
saved = (W.GIMBAL_DEADBAND_DEG, W.GIMBAL_QUIET_S, W.GIMBAL_WANT_TAU_S)
worst = {}
for label, (db, q, tau) in (("off", (0.0, 0.0, 0.0)), ("on", saved)):
    W.GIMBAL_DEADBAND_DEG, W.GIMBAL_QUIET_S, W.GIMBAL_WANT_TAU_S = db, q, tau
    worst[label] = [orbit(sd)["spmax"] for sd in (1, 2, 3)]
W.GIMBAL_DEADBAND_DEG, W.GIMBAL_QUIET_S, W.GIMBAL_WANT_TAU_S = saved
ratio = sum(worst["off"]) / max(1e-9, sum(worst["on"]))
check("chasing every hundredth of a degree smears the worst shots far more "
      "(the servo bursts at up to 280 deg/s); over three seeds, > 3x",
      ratio > 3.0, f"worst per seed off {[round(x) for x in worst['off']]} vs on "
                   f"{[round(x) for x in worst['on']]} px/s, {ratio:.1f}x")

# ==========================================================================
print("\n== 10. lock only: the operator drives, the session never does ==")


class OperatorAndTrack:
    """A stand-in operator driving the circle, plus the TrackSession."""

    def __init__(self, geo):
        self.geo = geo
        self.weld = geo.weld
        self.ctl = W.OrbitController(geo)
        self.trk = W.TrackSession(geo.weld, MOUNT, geo.focus_m)
        self.phase = W.ORBIT
        self.reason = ""
        self.drive_from_track = 0

    def capture_result(self, k, ok):
        self.trk.capture_result(k, ok)

    def step(self, obs):
        out = self.trk.step(obs)
        if out.drive is not None:
            self.drive_from_track += 1
        if obs.pose is not None:
            now = W.predict(obs.pose, obs.v, obs.w, 0.29 + obs.t - obs.pose_rx_t)
            v, w, _e, _p = self.ctl.command(now, 0.10)
            out.drive = (v, w)
        st = self.trk.stations
        if st is not None and (st.complete() or abs(st.progress) > 400):
            self.phase = W.DONE
        return out


geo = W.OrbitGeometry.solve((0.3, -0.2), 0.0, 1.2, MOUNT, +1)
op = OperatorAndTrack(geo)
st0 = geo.tangent_pose(0.3)
amr = WS.SimAMR(st0, seed=21, randomise=True)
gim = WS.SimGimbal(seed=21)
r = WS.run_closed_loop(op, amr, gim, MOUNT, t_max=200)
nst = len({s["station"] for s in r["shots"]})
check("the session commanded the wheels ZERO times", op.drive_from_track == 0)
check("the lock and the stations work while someone else drives: >= 34 of 36",
      nst >= 34, f"{nst} stations")
check("... with the weld in every frame",
      all(s["in_frame"] for s in r["shots"]), f"{len(r['shots'])} frames")

# ==========================================================================
print("\n== 11. the camera module (no camera needed) ==")
import blackfly as BF                                         # noqa: E402
import cv2                                                    # noqa: E402
clock = [100.0]
cam = BF.FakeCamera(clock=lambda: clock[0], shape=(64, 96))
for _ in range(30):
    clock[0] += 0.02
    cam.tick()
got = cam.frames_after(100.25, 3, timeout_s=0.0)
check("frames_after returns the first n frames AT or after the time asked",
      len(got) == 3 and got[0].t_mono >= 100.25 and got[0].t_mono < 100.35,
      f"{[round(f.t_mono, 2) for f in got]}")
rng = np.random.default_rng(3)
bay = rng.integers(0, 256, (48, 64), dtype=np.uint8)
fr = BF.Frame(bay, "BayerRG8", 0.0, 0.0, 1, 0, 2000.0, 12.0)
with tempfile.TemporaryDirectory() as td:
    n = BF.save_raw(fr, os.path.join(td, "x.pgm"))
    back = cv2.imread(os.path.join(td, "x.pgm"), cv2.IMREAD_UNCHANGED)
check("a raw frame survives the disk BIT FOR BIT", back is not None
      and np.array_equal(back, bay), f"{n} bytes")
rggb = np.zeros((32, 32), np.uint8)
rggb[0::2, 0::2] = 240          # R at (0,0): GenICam BayerRG
bgr = BF.to_bgr(BF.Frame(rggb, "BayerRG8", 0, 0, 1, 0, 0, 0))
check("BayerRG8 (red at 0,0) develops RED, not blue - the OpenCV name is offset",
      bgr[8:24, 8:24, 2].mean() > 150 and bgr[8:24, 8:24, 0].mean() < 30,
      f"B {bgr[..., 0].mean():.0f} R {bgr[..., 2].mean():.0f}")

# THE CAMERA UPSIDE DOWN (2026-10-13, WELD_INSPECTION.md 8.27). A scene with
# four differently coloured quarters, mosaicked as the sensor would (BayerRG8),
# then turned. Developed under its NEW label it must be the same colour
# picture turned 180 deg: a wrong label swaps red and blue, and a flip in one
# axis puts the wrong quarter in the corner.
import weld_develop as WD                                     # noqa: E402
H_, W_ = 64, 96
scene = np.zeros((H_, W_, 3), np.uint8)                       # BGR
scene[:H_ // 2, :W_ // 2] = (30, 30, 220)     # top left     red
scene[:H_ // 2, W_ // 2:] = (30, 220, 30)     # top right    green
scene[H_ // 2:, :W_ // 2] = (220, 30, 30)     # bottom left  blue
scene[H_ // 2:, W_ // 2:] = (200, 200, 200)   # bottom right grey
mos = np.zeros((H_, W_), np.uint8)
mos[0::2, 0::2] = scene[0::2, 0::2, 2]        # R at (0,0)
mos[0::2, 1::2] = scene[0::2, 1::2, 1]
mos[1::2, 0::2] = scene[1::2, 0::2, 1]
mos[1::2, 1::2] = scene[1::2, 1::2, 0]        # B at (1,1)
turned, fmt_t = BF.turn_180(mos, "BayerRG8")
check("a turned BayerRG8 frame is labelled BayerBG8 (blue lands at 0,0)",
      fmt_t == "BayerBG8" and turned.flags["C_CONTIGUOUS"]
      and not np.shares_memory(turned, mos), fmt_t)


def quarter(img, top, left):
    ys = slice(4, H_ // 2 - 4) if top else slice(H_ // 2 + 4, H_ - 4)
    xs = slice(4, W_ // 2 - 4) if left else slice(W_ // 2 + 4, W_ - 4)
    return img[ys, xs].reshape(-1, 3).mean(axis=0)


for name, dev in (("blackfly.to_bgr", lambda m, f: BF.to_bgr(BF.Frame(m, f, 0, 0, 1, 0, 0, 0))),
                  ("weld_develop.develop", lambda m, f: WD.develop(m, "none", f))):
    up = dev(turned, fmt_t)
    want = scene[::-1, ::-1]
    errs = [float(np.abs(quarter(up, t, l) - quarter(want, t, l)).max())
            for t in (True, False) for l in (True, False)]
    check(f"{name}: the turned frame develops as the scene turned 180 deg, "
          f"every quarter its own colour (top left is the grey that was bottom right)",
          max(errs) < 12, f"worst quarter off by {max(errs):.0f} of 255")
odd_refused = False
try:
    BF.turn_180(np.zeros((63, 96), np.uint8), "BayerRG8")
except ValueError:
    odd_refused = True
check("an odd-sized mosaic is refused, not mislabelled", odd_refused)
with tempfile.TemporaryDirectory() as td:
    old = WD.pixel_format(td)
    with open(os.path.join(td, "meta.json"), "w") as f:
        f.write('{"camera": {"pixel_format": "BayerBG8"}}')
    new = WD.pixel_format(td)
check("weld_develop reads the layout from the run's meta.json; a run with "
      "none is the BayerRG8 every run before 2026-10-13 was",
      old == "BayerRG8" and new == "BayerBG8", f"{old} / {new}")

# ==========================================================================
print("\n== 12. boresight: the zeros come back from one marker ==")
import weld_orbit_run as R                                    # noqa: E402
true = CF.CameraMount(pan_zero_deg=1.7, tilt_zero_deg=4.6)
pose = (0.2, -0.1, 0.4)
tgt = W.predict(pose, 1.2, 0.0, 1.0)[:2] + (0.0,)
p, t, _l, _s = W.look_at(pose, tgt, MOUNT)        # aimed with zeros assumed 0
u, v, _ = W.project(pose, tgt, true, p, t)        # where the REAL camera sees it
pz, tz, res = R.solve_zeros(pose, tgt, MOUNT, p, t, u, v)
check("a camera 1.7 / 4.6 deg off puts the marker off centre, and solve_zeros "
      "recovers both", abs(pz - 1.7) < 1e-3 and abs(tz - 4.6) < 1e-3,
      f"marker at {u - W.CX_PX:+.0f}/{v - W.CY_PX:+.0f} px -> {pz:.4f} / {tz:.4f}, "
      f"residual {res:.4f} px")
with tempfile.TemporaryDirectory() as td:
    pth = os.path.join(td, "m.json")
    with open(pth, "w") as f:
        f.write('{"tilt_zeroo_deg": 4.0}')
    try:
        R.load_weld_mount(pth)
        check("a misspelt key in the mount file is refused", False)
    except ValueError:
        check("a misspelt key in the mount file is refused, not ignored", True)
    m, note = R.load_weld_mount(os.path.join(td, "absent.json"))
    check("no mount file: tape defaults, and a warning that SAYS the zeros are "
          "unmeasured", m.tilt_zero_deg == 0.0 and "boresight" in note)

# ==========================================================================
print("\n== 14. before Start, the image lock WAITS for the operator ==")
# 2026-10-06: the run aborted 8 s after launch with "could not lock onto the
# weld", before anyone had placed the AMR or clicked. The automatic lock had
# found a blank patch, so nothing reset the acquire clock while it waited for
# Start. The clock now runs only after Start.


def acquire_with(go_after_s, total_s):
    geo = W.OrbitGeometry.solve((0.3, -0.2), 0.0, 1.2, MOUNT, +1)
    mis = W.OrbitMission(geo, MOUNT, W.MissionConfig(vision=True))
    pose = geo.tangent_pose(0.3)
    gim, t = None, 100.0
    while t < 100.0 + total_s and mis.phase != W.ABORT:
        o = W.Obs(t=t, pose=pose, pose_rx_t=t, gimbal=gim, gimbal_rx_t=t,
                  vision=None, vision_note="nothing to track at the lock point",
                  go=t >= 100.0 + go_after_s)
        out = mis.step(o)
        gim = out.gimbal or gim             # the gimbal arrives where told
        t += 0.05
    return mis, t - 100.0


mis, ran = acquire_with(go_after_s=1e9, total_s=60.0)
check("no lock and no Start for 60 s: still waiting in ACQUIRE, not aborted",
      mis.phase == W.ACQUIRE, f"phase {mis.phase} after {ran:.0f} s; "
      f"{getattr(mis, 'reason', '')[:50]}")
mis, ran = acquire_with(go_after_s=30.0, total_s=60.0)
check("... and once Start is given with still no lock, it aborts after the "
      "8 s acquire timeout, naming the lock", mis.phase == W.ABORT
      and "lock" in mis.reason and 37.5 < ran < 40.0,
      f"aborted {ran - 30.0:.1f} s after Start: {mis.reason[:60]}")

# ==========================================================================
print("\n== 15. a start INSIDE the circle with the aim at the tilt stop "
      "(no image lock) ==")
# 2026-11-19 12:55, --approach --no-vision: the recorded aim sat AT the 30 deg
# stop, the approach arrived 0.23 m from the lap's start but 0.15 m inside the
# circle and 57 deg off its heading, the weld wanted 46 deg of tilt, and the
# lap aborted after 8 s in ACQUIRE with the pan right. Driving onto the
# circle cures it, so the lap now does that, and still shoots only on aim.
WELD15 = (0.3, -0.2)


def stop_geometry():
    """The circle on which the weld needs the tilt the stop gives, as a
    recorded aim at the stop builds it (tilt_limit_deg)."""
    lo, hi = 0.2, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        tl = W.look_at((WELD15[0] + mid, WELD15[1], 0.5 * math.pi),
                       (WELD15[0], WELD15[1], 0.0), MOUNT)[1]
        lo, hi = (mid, hi) if tl > GB.TILT_MAX_DEG - 0.05 else (lo, mid)
    return W.OrbitGeometry.at_radius(WELD15, 0.0, hi, MOUNT, +1,
                                     tilt_limit_deg=GB.TILT_MAX_DEG)


def inside_start(inside_m, heading_deg, seed=3, t_max=200.0):
    geo = stop_geometry()
    cfg = W.MissionConfig(pause_s=0.6, station_deg=45.0)
    mis = W.OrbitMission(geo, MOUNT, cfg)
    th = 0.7
    st = geo.tangent_pose(th)
    st = (st[0] - inside_m * math.cos(th), st[1] - inside_m * math.sin(th),
          st[2] + math.radians(heading_deg))
    amr = WS.SimAMR(st, seed=seed, randomise=False, pose_lag_s=0.12)
    gim = WS.SimGimbal(seed=seed)
    res = WS.run_closed_loop(mis, amr, gim, MOUNT, t_max=t_max)
    return geo, mis, res


geo15 = stop_geometry()
_p, t_need, _l, _s = W.look_at(
    (WELD15[0] + geo15.radius_m - 0.15, WELD15[1], 0.5 * math.pi),
    (WELD15[0], WELD15[1], 0.0), MOUNT)
check("the setup: 15 cm inside this circle the weld needs more tilt than the "
      "stop gives", t_need > GB.TILT_MAX_DEG + 3.0,
      f"{t_need:.1f} deg against {GB.TILT_MAX_DEG:.0f}, circle "
      f"{geo15.radius_m:.3f} m")
for heading in (+57.0, -57.0):
    geo, mis, res = inside_start(0.15, heading)
    phases = [r["phase"] for r in res["trace"]]
    stations = len({s["station"] for s in res["shots"]})
    check(f"15 cm inside, {heading:+.0f} deg off its heading: it drives onto "
          f"the circle and finishes the lap", mis.phase == W.DONE
          and W.ORBIT in phases, f"phase {mis.phase} "
          f"{getattr(mis, 'reason', '')[:70]}; {stations} stations")
    check(f"... all 8 stations at 45 deg taken ({heading:+.0f})",
          stations == 8, f"{stations}")
    worst = max((s["aim_true_deg"] for s in res["shots"]), default=float("nan"))
    check(f"... and every shot was on aim, as before the change ({heading:+.0f})",
          worst <= mis.cfg.aim_tol_deg + 0.5, f"worst true aim {worst:.2f} deg")

# Nothing else moves: the stop does not excuse a pan that is NOT on the weld,
# or a start OUTSIDE the circle (where more tilt is never wanted).
geo = stop_geometry()
th = 0.7
inside = geo.tangent_pose(th)
inside = (inside[0] - 0.15 * math.cos(th), inside[1] - 0.15 * math.sin(th),
          inside[2])
pan_ok, tilt_want, _l, _s = W.look_at(inside, geo.weld, MOUNT)


def still(pose, gimbal, secs=12.0):
    mis = W.OrbitMission(geo, MOUNT, W.MissionConfig(pause_s=0.6,
                                                     station_deg=45.0))
    t = 100.0
    while t < 100.0 + secs and mis.phase == W.ACQUIRE:
        mis.step(W.Obs(t=t, pose=pose, pose_rx_t=t, gimbal=gimbal,
                       gimbal_rx_t=t))
        t += 0.05
    return mis


mis = still(inside, (pan_ok, GB.TILT_MAX_DEG))
check("still, inside, pan on the weld, tilt at the stop: ENTER after the "
      "settle", mis.phase == W.ENTER, f"phase {mis.phase}")
mis = still(inside, (pan_ok + 5.0, GB.TILT_MAX_DEG))
check("... the same with the pan 5 deg OFF the weld: no excuse, it aborts "
      "after the acquire timeout", mis.phase == W.ABORT
      and "did not settle" in mis.reason, f"{mis.phase} {mis.reason[:50]}")
mis = still(inside, (pan_ok, GB.TILT_MAX_DEG - 3.0))
check("... and with the tilt NOT at the stop (3 deg short of it): no excuse",
      mis.phase == W.ABORT, f"{mis.phase}")
outside = geo.tangent_pose(th)
outside = (outside[0] + 0.15 * math.cos(th), outside[1] + 0.15 * math.sin(th),
           outside[2])
pan_out, tilt_out, _l, _s = W.look_at(outside, geo.weld, MOUNT)
mis = still(outside, (pan_out, GB.TILT_MAX_DEG))
check("... and OUTSIDE the circle, tilt wrongly at the stop: no excuse",
      mis.phase == W.ABORT, f"{mis.phase} (wants {tilt_out:.1f} deg)")

# ==========================================================================
print("\n== 16. --autofocus: one sweep, stopped on the circle, before the lap ==")
# 2026-11-19: the lap set ONE focus code saved with the aim; sharp at 13:15,
# blurred at 13:41 and 13:52. With MissionConfig.focus the mission stops in
# FOCUS once it has settled onto the circle, asks the runner for a sweep
# (Out.focus_request) and starts the lap only when Obs.focus_done answers.
geo16 = W.OrbitGeometry.solve((0.3, -0.2), 0.0, 1.2, MOUNT, +1)
on_circle = geo16.tangent_pose(0.4)


def tick_still(mis, secs, focus_done=None, t0=100.0):
    """Step a mission with the AMR still at `on_circle` and the gimbal where it
    was told; returns (phase timeline, every focus request, end time)."""
    gim_, t, phases, reqs = None, t0, [], []
    while t < t0 + secs:
        fd = focus_done(t, reqs) if callable(focus_done) else focus_done
        out = mis.step(W.Obs(t=t, pose=on_circle, pose_rx_t=t, gimbal=gim_,
                             gimbal_rx_t=t, focus_done=fd))
        gim_ = out.gimbal or gim_
        if out.focus_request is not None:
            reqs.append((t, out.focus_request))
        if not phases or phases[-1][0] != mis.phase:
            phases.append((mis.phase, t))
        t += 0.05
    return phases, reqs, t


mis = W.OrbitMission(geo16, MOUNT, W.MissionConfig(pause_s=0.6, station_deg=45.0,
                                                   focus=True))
phases, reqs, _t = tick_still(mis, 20.0)
names = [p for p, _ in phases]
check("on the circle with focus on: ACQUIRE, ENTER, then FOCUS, and it WAITS "
      "there with no answer", names[:3] == [W.ACQUIRE, W.ENTER, W.FOCUS]
      and mis.phase == W.FOCUS, f"{names}")
check("... asking for exactly one sweep", len(reqs) == 1, f"{reqs}")
fid = reqs[0][1] if reqs else None


def answer_after(delay):
    def fd(t, reqs_):
        return reqs_[0][1] if reqs_ and t >= reqs_[0][0] + delay else None
    return fd


mis = W.OrbitMission(geo16, MOUNT, W.MissionConfig(pause_s=0.6, station_deg=45.0,
                                                   focus=True))
phases, reqs, _t = tick_still(mis, 20.0, focus_done=answer_after(12.0))
t_focus = next((t for p, t in phases if p == W.FOCUS), None)
t_orbit = next((t for p, t in phases if p == W.ORBIT), None)    # the FIRST
check("the sweep answers after 12 s: the lap starts then, not before",
      t_focus is not None and t_orbit is not None
      and 11.9 <= t_orbit - t_focus <= 12.2,
      f"FOCUS at {t_focus}, ORBIT at {t_orbit}")
mis = W.OrbitMission(geo16, MOUNT, W.MissionConfig(pause_s=0.6, station_deg=45.0,
                                                   focus=True, focus_timeout_s=5.0))
phases, reqs, _t = tick_still(mis, 15.0)
check("no answer at all: after focus_timeout_s the lap goes on (and counts it)",
      W.ORBIT in [p for p, _ in phases] and mis.focus_timeouts == 1,
      f"{[p for p, _ in phases]}, timeouts {mis.focus_timeouts}")
mis = W.OrbitMission(geo16, MOUNT, W.MissionConfig(pause_s=0.6, station_deg=45.0))
phases, reqs, _t = tick_still(mis, 8.0)
check("focus OFF (the default): straight from ENTER to ORBIT, no request, as "
      "before", [p for p, _ in phases][:3] == [W.ACQUIRE, W.ENTER, W.ORBIT]
      and not reqs, f"{[p for p, _ in phases]} {reqs}")

# A blurred burst: refocused only with refocus_on_blur, never by default.
for refocus in (False, True):
    mis = W.OrbitMission(geo16, MOUNT, W.MissionConfig(
        pause_s=0.6, station_deg=45.0, focus=True, refocus_on_blur=refocus))
    mis.phase, mis._paused_k = W.PAUSE, 3
    mis.stations = W.Stations(45.0, geo16.direction, 0.4, 5.0)
    mis.capture_result(3, False, blurry=True)
    check(f"a blurred stop with refocus_on_blur={refocus}: "
          f"{'a refocus is asked for' if refocus else 'no refocus'}",
          mis._want_refocus is refocus, f"{mis._want_refocus}")

# ==========================================================================
print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed")
if fails:
    print("FAILED:")
    for f in fails:
        print(f"  {f}")
    sys.exit(1)
print("ALL CHECKS PASSED")
