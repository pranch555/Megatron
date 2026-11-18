"""weld_lock: the weld stays in the middle of the picture because the camera LOOKS.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_weld_lock.py

Pranav, 2026-10-05: "the camera needs to stay locked onto the subject and
constantly adjust as the tank drives in a circle around the weld ... if it's
not, it should make sure it's in the center the entire time", at 50 cm from
the weld.

Every closed-loop check here runs a WORLD that is not what the run believes,
because that is the case the image lock exists for: the weld 2.9 cm from
where it was taped, the camera's pan zero 1.2 deg and tilt zero 1.0 deg off,
the gimbal's measured 0.98 deg backlash, a pose 0.24 s late with 2 mm of
jitter. Frames are rendered through the TRUE camera from a synthetic weld on
carpet (weld_orbit_sim.make_weld_texture) and tracked through the BELIEVED
one; every shot is scored against the TRUE weld in the TRUE image.

NOT TESTED HERE: a real weld (the texture is synthetic), real light (the
lamp is a smooth falloff), track vibration, and a real D455-free gimbal
bracket at 10-12 deg of pitch. The first hardware run is --mode track.
"""

from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np                                            # noqa: E402

import gimbal as GB                                           # noqa: E402
GB.load_calibration()
import colour_fusion as CF                                    # noqa: E402
import weld_lock as WL                                        # noqa: E402
import weld_orbit as W                                        # noqa: E402
import weld_orbit_sim as WS                                   # noqa: E402

fails = []
n_checks = [0]


def check(name, ok, detail=""):
    n_checks[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


# The 50 cm circle needs ~10 deg more tilt than the gimbal's 30 deg stop
# gives, so every run here assumes the camera pitched down 12 deg on its
# bracket (the tilt zero), as the plan printout tells the operator to do.
BELIEVED = CF.CameraMount(tilt_zero_deg=12.0)
TRUE = CF.CameraMount(tilt_zero_deg=13.0, pan_zero_deg=-1.2)
TRUE_WELD = (0.3, -0.2, 0.0)
SAID = (0.3 + 0.025, -0.2 - 0.015)          # the tape is 2.9 cm out
TEX = WS.weld_texture(1)


def px_off(s):
    return math.hypot(s["u"] - W.CX_PX, s["v"] - W.CY_PX)


def lap(seed, vision=True, blackout=None, station=10.0, pause=0.0,
        said=SAID, t_max=300.0, click=True, cfg_kw=None, true_mount=None,
        marker=None, gim_kw=None):
    true_m = true_mount or TRUE
    geo = W.OrbitGeometry.at_radius(said, 0.0, 0.5, BELIEVED, +1,
                                    zone_side_m=0.30)
    mis = W.OrbitMission(geo, BELIEVED, W.MissionConfig(
        vision=vision, station_deg=station, pause_s=pause, **(cfg_kw or {})))
    rng = np.random.default_rng(seed)
    th = rng.uniform(-math.pi, math.pi)
    st = geo.tangent_pose(th)
    st = (st[0] + 0.06, st[1] - 0.04, st[2] + math.radians(10.0))
    amr = WS.SimAMR(st, seed=seed, randomise=True)
    gim = WS.SimGimbal(seed=seed, **(gim_kw or {}))
    sv = (WS.SimVision(true_m, BELIEVED, TRUE_WELD, seed=seed,
                       blackout=blackout, click_weld=click, marker=marker)
          if vision else None)
    r = WS.run_closed_loop(mis, amr, gim, true_m, t_max=t_max, vision=sv,
                           true_weld=TRUE_WELD)
    r["geo"], r["mis"], r["sv"] = geo, mis, sv
    sh = r["shots"]
    r["stations"] = len({s["station"] for s in sh})
    r["off"] = np.array([px_off(s) for s in sh]) if sh else np.array([np.nan])
    r["in_band"] = (np.mean([geo.near_m <= s["slant_true"] <= geo.far_m
                             for s in sh]) if sh else 0.0)
    r["slant_err"] = (float(np.mean([s["slant_true"] for s in sh])) - geo.focus_m
                      if sh else float("nan"))
    return r


# ==========================================================================
print("\n== 1. one homography, the same forward model as the aim ==")
rng = np.random.default_rng(3)
worst = 0.0
worst_inv = 0.0
for _ in range(200):
    m = CF.CameraMount(tilt_zero_deg=rng.uniform(-5, 15),
                       pan_zero_deg=rng.uniform(-5, 5))
    pose = (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-3, 3))
    pan, tilt = rng.uniform(-120, 120), rng.uniform(5, 28)
    f, cx, cy = W.F_PX, W.CX_PX, W.CY_PX
    ray = WL.pixel_to_floor(pose, m, pan, tilt, rng.uniform(0, 2448),
                            rng.uniform(0, 2048), 0.0, f, cx, cy)
    if ray is None:
        continue
    u, v, _d = W.project(pose, (ray[0], ray[1], 0.0), m, pan, tilt)
    h = WL.homography(pose, m, pan, tilt, 0.0, f, cx, cy)
    uh, vh = WL.floor_to_pixel(h, ray)
    worst = max(worst, math.hypot(u - uh, v - vh))
    back = WL.pixel_to_floor(pose, m, pan, tilt, uh, vh, 0.0, f, cx, cy)
    worst_inv = max(worst_inv, math.hypot(back[0] - ray[0], back[1] - ray[1]))
check("the floor homography projects exactly where weld_orbit.project does, "
      "zeros and all (200 random mounts, poses, angles)", worst < 1e-6,
      f"worst {worst:.2e} px")
check("pixel_to_floor is its inverse", worst_inv < 1e-9, f"{worst_inv:.1e} m")
f4, cx4, cy4 = WL.intrinsics((512, 612), 4)
check("a 4x-shrunk frame's intrinsics map pixel centres, not corners",
      abs(f4 - W.F_PX / 4) < 1e-9 and abs(cx4 - ((W.CX_PX + 0.5) / 4 - 0.5)) < 1e-9)
try:
    WL.intrinsics((500, 600), 4)
    check("a frame that is not the sensor shrunk 4x is refused", False)
except ValueError:
    check("a frame that is not the sensor shrunk 4x is refused", True)

# ==========================================================================
print("\n== 2. the unwarp takes the turn out: one reference, every side ==")


def round_trip(true_m, bel_m, n=36, noise=2.0):
    """Lock at azimuth 0 by 'clicking' the true weld, then look from n
    azimuths round a 0.5 m circle aimed by the BELIEVED model at the
    tracker's own estimate, as the mission does. Returns, per frame, how far
    the believed projection of the estimate is from where the true weld
    really is in the picture, in full-resolution pixels."""
    trk = WL.FloorTracker()
    r_ = np.random.default_rng(0)
    errs, fixes = [], 0
    for k, az in enumerate(np.linspace(0.0, 2 * math.pi, n + 1)):
        pose = (0.5 * math.cos(az), 0.5 * math.sin(az), W.wrap(az + math.pi / 2))
        tgt = trk.xy if trk.locked else SAID
        pan, tilt, _l, _s = W.look_at(pose, (tgt[0], tgt[1], 0.0), bel_m)
        img = WS.render_view(TEX, WS.TEX_RES_M, TRUE_WELD[:2], pose, true_m,
                             pan, tilt, noise=noise, rng=r_)
        if not trk.locked:
            u, v, _d = W.project(pose, TRUE_WELD, true_m, pan, tilt)
            ok, msg = trk.lock_at_pixel(img, pose, bel_m, pan, tilt, u, v)
            assert ok, msg
            continue
        fx = trk.update(img, pose, bel_m, pan, tilt, float(k))
        fixes += fx is not None
        f, cx, cy = WL.intrinsics(img.shape, 4)
        ub, vb = WL.floor_to_pixel(WL.homography(pose, bel_m, pan, tilt, 0.0,
                                                 f, cx, cy), trk.xy)
        ut, vt = WL.floor_to_pixel(WL.homography(pose, true_m, pan, tilt, 0.0,
                                                 f, cx, cy), TRUE_WELD[:2])
        errs.append(4.0 * math.hypot(ub - ut, vb - vt))
    return np.array(errs), fixes, trk


e, nfix, trk = round_trip(BELIEVED, BELIEVED)
check("exact model: a fix from every one of 36 sides of the circle",
      nfix == 36, f"{nfix} fixes, {trk.refreshes} reference refreshes")
# 4 px, not 3: the reference is refreshed every 5 deg since the first real
# lap (2026-10-05), 2.4x as often as when this bar was set at 3, and each
# refresh adds a fraction of a pixel. 4 full-size px is 0.025 deg.
check("... and the estimate puts the weld where it really is in the picture, "
      "to 4 full-size pixels everywhere", e.max() < 4.0,
      f"median {np.median(e):.2f}, worst {e.max():.2f} px")
e2, nfix2, _t = round_trip(TRUE, BELIEVED)
check("zeros 1.2 / 1.0 deg off: still a fix from every side", nfix2 == 36,
      f"{nfix2}")
check("... and STILL where the weld really is, to 4 px: the measurement and "
      "the aim go through the same wrong model, so the error cancels",
      e2.max() < 4.0, f"median {np.median(e2):.2f}, worst {e2.max():.2f} px")

# ==========================================================================
print("\n== 3. it refuses what it cannot do, and says why ==")
pose0 = (0.5, 0.0, math.pi / 2)
p0, t0, _l, _s = W.look_at(pose0, (0.0, 0.0, 0.0), BELIEVED)
flat = np.full((512, 612), 128, np.uint8)
ok, msg = WL.FloorTracker().lock(flat, pose0, BELIEVED, p0, t0, (0.0, 0.0))
check("a featureless picture is refused, naming the texture (light, focus, "
      "exposure)", (not ok) and "texture" in msg, msg)
img0 = WS.render_view(TEX, WS.TEX_RES_M, (0.0, 0.0), pose0, BELIEVED, p0, t0)
ok, msg = WL.FloorTracker().lock(img0, pose0, BELIEVED, p0, t0, (0.5, 0.5))
check("a lock point outside the picture is refused", (not ok)
      and "outside" in msg, msg)
t1 = WL.FloorTracker()
t1.lock(img0, pose0, BELIEVED, p0, t0, (0.0, 0.0))
fx = t1.update(flat, pose0, BELIEVED, p0, t0, 1.0)
check("a frame of nothing (a hand over the lens) gives NO fix and a reason, "
      "never a guess", fx is None and t1.last.get("reason"),
      t1.last.get("reason"))

# Parked, the gimbal stepped about with no backlash: the estimate must not
# move. With backlash it moves by the slack, which the aim then absorbs.
for bl, lim, label in ((0.0, 0.5, "no backlash"), (0.98, 12.0, "0.98 deg backlash")):
    g = WS.SimGimbal(seed=0, backlash_deg=bl, noise_deg=0.0)
    tr = WL.FloorTracker()
    wand = []
    for k, d in enumerate([0, 0.6, 1.2, 1.8, 1.2, 0.6, 0, -0.6, 0]):
        g.set_target(p0 + d, t0)
        for _ in range(40):
            g.step(0.02)
        rb = g.read()
        tp, tt = g.true_angles()
        im = WS.render_view(TEX, WS.TEX_RES_M, (0.0, 0.0), pose0, BELIEVED,
                            tp, tt, noise=0.0)
        if k == 0:
            tr.lock(im, pose0, BELIEVED, rb[0], rb[1], (0.0, 0.0))
            continue
        tr.update(im, pose0, BELIEVED, rb[0], rb[1], float(k))
        wand.append(1000 * math.hypot(*tr.xy))
    check(f"parked, gimbal stepped +-1.8 deg, {label}: the estimate wanders "
          f"under {lim} mm", max(wand) < lim, f"worst {max(wand):.1f} mm")

# ==========================================================================
print("\n== 4. the estimate: aim fast, centre slow, never follow a far fix ==")


class F:
    def __init__(self, t, xy, lock_id=1):
        self.t, self.xy, self.lock_id = t, xy, lock_id


est = W.WeldEstimate((0.0, 0.0), max_shift_m=0.10)
est.update(F(0.0, (0.03, 0.0)))
check("the first fix of the first lock sets aim AND centre (the AMR is "
      "parked)", est.aim == (0.03, 0.0) and est.centre == (0.03, 0.0))
check("the same fix handed over twice is used once",
      est.update(F(0.0, (0.03, 0.0))) is False and est.n == 1)
est.update(F(0.1, (0.04, 0.0)))
check("later fixes move the aim at once and the centre slowly (tau 2 s)",
      abs(est.aim[0] - 0.037) < 1e-9 and 0.030 < est.centre[0] < 0.031,
      f"aim {est.aim[0]:.4f} centre {est.centre[0]:.4f}")
used = est.update(F(0.2, (0.15, 0.0)))
check("a fix 15 cm from where the weld was given is REFUSED and counted, "
      "never followed", (not used) and est.far_run == 1 and est.aim[0] < 0.05)
est.update(F(0.3, (0.02, 0.01), lock_id=2))
check("a NEW lock (the operator clicked elsewhere) restarts the count from "
      "its first fix", est.n == 1 and est.aim == (0.02, 0.01))
check("fresh needs a fix inside the window AND fewer than 3 rejected frames",
      est.fresh(1.0) and not est.fresh(1.0, misses=3)
      and not est.fresh(3.0), "")

# ==========================================================================
print("\n== 5. THE LAP: 50 cm, tape 2.9 cm out, zeros 1 deg out ==")
# THE DISTANCE IS ONLY AS GOOD AS THE TILT ZERO, and this is the honest limit
# of the lock: it keeps the weld CENTRED through any model error, but the
# distance comes from the same model. A tilt zero 1 deg out puts the measured
# weld ~1.8 cm too far along the line of sight (h / sin^2 39 deg per rad),
# the circle then runs ~2 cm close, and the 6 cm sharp band at f/8 has 3 cm
# each side. So: zeros off, most shots in band; boresighted, all of them.
on = [lap(s) for s in (0, 1, 2)]
off = [lap(s, vision=False) for s in (0, 1, 2)]
for r, s in zip(on, (0, 1, 2)):
    check(f"seed {s}: done, 36 of 36, at least 95% of shots' TRUE distance "
          f"inside the lens's 6 cm sharp band, the mean within 2.5 cm",
          r["phase"] == W.DONE and r["stations"] == 36 and r["in_band"] >= 0.95
          and abs(r["slant_err"]) < 0.025,
          f"{r['phase']} {r['reason']} stations {r['stations']} in band "
          f"{100 * r['in_band']:.0f}%, mean {100 * r['slant_err']:+.1f} cm")
cal = [lap(s, true_mount=BELIEVED) for s in (0, 4)]
for r, s in zip(cal, (0, 4)):
    check(f"BORESIGHTED (zeros right, tape still 2.9 cm out), seed {s}: every "
          f"shot in band and the mean distance within 1 cm of the focus",
          r["phase"] == W.DONE and r["stations"] == 36 and r["in_band"] == 1.0
          and abs(r["slant_err"]) < 0.01,
          f"{r['phase']} {r['reason']} in band {100 * r['in_band']:.0f}%, "
          f"mean {100 * r['slant_err']:+.1f} cm")
med_on = max(float(np.median(r["off"])) for r in on)
max_on = max(float(r["off"].max()) for r in on)
med_off = min(float(np.median(r["off"])) for r in off)
max_off = min(float(r["off"].max()) for r in off)
check("with the lock the TRUE weld sits within 60 px of the frame centre at "
      "the median shot (the frame is 2448 x 2048)", med_on < 60,
      f"worst seed's median {med_on:.0f} px")
check("... and within 1.5 deg (240 px) at the worst shot of three laps",
      max_on < 240, f"{max_on:.0f} px")
check("WITHOUT the lock, the same world puts it 5x further off at the median "
      "(the control: the lock is what is doing it)", med_off > 5 * med_on,
      f"median {med_off:.0f} px without vs {med_on:.0f} with")
# With the Fujinon (6 cm sharp band at f/8) this lap left the band without the
# lock, and the lock fixed it by re-centring the circle. The 16 mm f/5 liquid
# lens is sharp over 11 cm at the lap's distance (weld_orbit.dof_band), so the
# same world stays in band WITHOUT the lock: the property a lap on the pose
# alone (--no-vision, 2026-11-18) depends on.
check("WITHOUT the lock every shot is still inside the 16 mm lens's sharp "
      "band (it was not with the Fujinon's 6 cm)",
      min(r["in_band"] for r in off) >= 0.95,
      f"in band {[round(100 * r['in_band']) for r in off]}%")
check("the circle's centre moved to the measured weld, inside the 10 cm "
      "bound", all(0.02 < r["mis"].est.shift_m() < 0.10 for r in on),
      f"{[round(100 * r['mis'].est.shift_m(), 1) for r in on]} cm")

# ==========================================================================
print("\n== 6. LOST: the AMR stops, waits, and carries on ==")
r = lap(4, blackout=(20.0, 23.0))
held = [x for x in r["trace"] if x.get("hold")]
check("a 3 s blackout mid-lap: the AMR HOLDS (commanded speed zero while "
      "the weld is not in the picture)", held and all(abs(x["v_cmd"]) < 1e-9
                                                      for x in held[3:]),
      f"{len(held)} held ticks")
check("... and finishes the lap: done, 36 of 36, 95% in band",
      r["phase"] == W.DONE and r["stations"] == 36 and r["in_band"] >= 0.95,
      f"{r['phase']} {r['reason']} {r['stations']} in band "
      f"{100 * r['in_band']:.0f}%")
late = [round(s["t"], 2) for s in r["shots"] if 20.5 <= s["t"] <= 23.0]
check("no picture is taken while the lock is lost (a burst already under way "
      "at 20.0 s may finish by 20.3)", not late, f"{late}")
r = lap(5, blackout=(15.0, 40.0), t_max=60.0)
check("lost for longer than 8 s: ABORT, naming the picture",
      r["phase"] == W.ABORT and "picture" in r["reason"], r["reason"])
# The frame is only ~17 cm across, so a weld 10 cm off is out of the picture
# before the guard can see it; the guard is shown with its bound narrowed to
# 4 cm against a weld taped 6 cm out.
r = lap(6, said=(0.3 + 0.06, -0.2), t_max=40.0,
        cfg_kw={"vision_max_shift_m": 0.04})
check("the camera's weld further from the taped one than the bound: ABORT "
      "naming it, never followed",
      r["phase"] == W.ABORT and "cm from where" in r["reason"], r["reason"])

# ==========================================================================
print("\n== 7. stop and shoot every 45 deg (Pranav's second mode) ==")
r = lap(7, station=45.0, pause=0.6)
sp = max(s["img_speed_pxs"] for s in r["shots"])
check("8 of 8 stations, in band, the weld centred",
      r["phase"] == W.DONE and r["stations"] == 8 and r["in_band"] >= 0.95
      and float(r["off"].max()) < 240,
      f"{r['stations']} stations, worst {r['off'].max():.0f} px")
check(f"standing still at the shot: weld image speed under "
      f"{W.SIM_PAUSE_SPEED_MAX_PXS:.0f} px/s x 2", sp < 2 * W.SIM_PAUSE_SPEED_MAX_PXS,
      f"{sp:.0f} px/s")

r = lap(9, station=30.0, pause=0.6)
v_orbit = max((abs(x["v_cmd"]) for x in r["trace"]
               if x.get("phase") == W.ORBIT), default=0.0)
rest = [s_ for s_ in r["shots"] if s_.get("fix_t") is not None
        and s_.get("stopped_t") is not None]
check("stop every 30 deg (2026-10-06, Pranav: drive, stop, shoot, drive): "
      "12 of 12, in band, the weld centred",
      r["phase"] == W.DONE and r["stations"] == 12 and r["in_band"] >= 0.95
      and float(r["off"].max()) < 240,
      f"{r['stations']} stations, worst {r['off'].max():.0f} px, {r['reason']}")
check(f"... driving {W.TRANSIT_SPEED_MS} m/s between stops, not the "
      f"{W.orbit_speed_for_counts(r['geo'], 2):.3f} m/s crawl shooting while "
      f"moving needs", abs(v_orbit - W.TRANSIT_SPEED_MS) < 0.01,
      f"fastest drive command {v_orbit:.3f} m/s")
check("... and every picture waited for a lock fix from a frame taken AT REST "
      f"(at least {W.PAUSE_SETTLE_S} s after the stop)",
      len(rest) == len(r["shots"]) > 0 and all(
          s_["fix_t"] >= s_["stopped_t"] + W.PAUSE_SETTLE_S - 1e-6 for s_ in rest),
      f"{len(rest)} of {len(r['shots'])} shots carry both times")

# ==========================================================================
print("\n== 8. the MARKER lock: a printed ArUco tag on the plate ==")
# Pranav, 2026-10-05: "I can include something around it to keep it on
# track". A 3 cm DICT_4X4_50 tag, id 3, 6 cm from the weld, on the plate.
MK = (3, (0.05, 0.03), 0.03)
mtex = WS.make_weld_texture(res_m=WS.TEX_RES_M, seed=1, marker=MK)
mt = WL.MarkerTracker()
ok, msg = mt.lock(WS.render_view(TEX, WS.TEX_RES_M, (0, 0), pose0, BELIEVED,
                                 p0, t0), pose0, BELIEVED, p0, t0, (0.0, 0.0))
check("with no marker in the picture the marker lock refuses, and says how "
      "to make one", (not ok) and "print-markers" in msg, msg)
errs, miss = [], 0
mt = WL.MarkerTracker()
for k, az in enumerate(np.linspace(0, 2 * math.pi, 37)):
    pose = (0.5 * math.cos(az), 0.5 * math.sin(az), W.wrap(az + math.pi / 2))
    tgt = mt.xy if mt.locked else (0.0, 0.0)
    pan, tilt, _l, _s = W.look_at(pose, (tgt[0], tgt[1], 0.0), BELIEVED)
    img = WS.render_view(mtex, WS.TEX_RES_M, (0.0, 0.0), pose, TRUE, pan, tilt,
                         noise=6.0, rng=np.random.default_rng(k))
    if not mt.locked:
        u, v, _d = W.project(pose, (0, 0, 0), TRUE, pan, tilt)
        ok, msg = mt.lock_at_pixel(img, pose, BELIEVED, pan, tilt, u, v)
        continue
    if mt.update(img, pose, BELIEVED, pan, tilt, float(k)) is None:
        miss += 1
        continue
    f, cx, cy = WL.intrinsics(img.shape, 4)
    ub, vb = WL.floor_to_pixel(WL.homography(pose, BELIEVED, pan, tilt, 0.0,
                                             f, cx, cy), mt.xy)
    ut, vt = WL.floor_to_pixel(WL.homography(pose, TRUE, pan, tilt, 0.0,
                                             f, cx, cy), (0.0, 0.0))
    errs.append(4.0 * math.hypot(ub - ut, vb - vt))
check("the marker is found from all 36 sides of the circle, in grainy "
      "frames, zeros 1 deg out", ok and miss == 0 and len(errs) == 36,
      f"{msg}; {len(errs)} fixes, {miss} misses")
check("... and puts the weld where it really is to 30 full-size px "
      "(0.2 deg) everywhere", max(errs) < 30.0,
      f"median {np.median(errs):.1f}, worst {max(errs):.1f} px")
r = lap(8, marker=MK)
check("a whole 50 cm lap on the marker lock: done, 36 of 36, 95% in band, "
      "the weld within 60 px at the median shot",
      r["phase"] == W.DONE and r["stations"] == 36 and r["in_band"] >= 0.95
      and float(np.median(r["off"])) < 60,
      f"{r['phase']} {r['reason']} {r['stations']} stations, in band "
      f"{100 * r['in_band']:.0f}%, median {np.median(r['off']):.0f} px, "
      f"{r['sv'].tracker.fixes} fixes")

# ==========================================================================
print("\n== 9. SEVERAL markers round a long weld (2026-10-06) ==")
# The real plate: its weld runs most of its length, so the one marker went on
# a corner, and the clicks landed 8.4 to 13.5 cm from it. The gimbal keeps the
# WELD centred and the picture is 9.7 cm either side of it across, so a lone
# marker that far out leaves the picture for a big part of the lap. Markers at
# the plate's corners take turns instead. 4.5 cm is the size Pranav's print
# came out (the sheet's PNG carried no DPI).


def lock_msg(markers, az=0.4):
    tex = WS.make_weld_texture(res_m=WS.TEX_RES_M, seed=1, marker=markers)
    pose = (0.5 * math.cos(az), 0.5 * math.sin(az), W.wrap(az + math.pi / 2))
    pan, tilt, _l, _s = W.look_at(pose, (0.0, 0.0, 0.0), BELIEVED)
    img = WS.render_view(tex, WS.TEX_RES_M, (0.0, 0.0), pose, TRUE, pan, tilt,
                         noise=6.0, rng=np.random.default_rng(1))
    u, v, _d = W.project(pose, (0, 0, 0), TRUE, pan, tilt)
    return WL.MarkerTracker().lock_at_pixel(img, pose, BELIEVED, pan, tilt, u, v)


ok1, msg1 = lock_msg((4, (-0.06, 0.08), 0.045), az=0.0)
check("ONE 4.5 cm marker 10 cm from the weld: it locks, and the page is told "
      "it will lose the marker round the lap", ok1 and "TOO FEW" in msg1, msg1)
MK4 = [(0, (-0.065, 0.065), 0.045), (1, (0.065, 0.065), 0.045),
       (2, (0.065, -0.065), 0.045), (3, (-0.065, -0.065), 0.045)]
ok4, msg4 = lock_msg(MK4, az=0.0)
# MEASURED with the Fujinon: four 4.5 cm markers at the corners of a 14 cm
# plate sit 9.2 cm from its centre, against a picture 8.7 cm either side of
# the weld on this 0.5 m circle, so at most ONE was whole in the picture and
# a lap on them aborted at 0 stations. With the 16 mm liquid lens the picture
# is 13.6 cm either side here (15.1 on the real 0.595 m circle), so all four
# are in view at the click and there is nothing to warn about.
check("FOUR 4.5 cm markers at a 14 cm plate's corners: with the 16 mm lens "
      "all four lock at the click and nothing warns",
      ok4 and "TOO FEW" not in msg4 and msg4.count(" cm") >= 4, msg4)
# Where several markers DO work: three 3 cm ones 5.5 cm round the weld. From
# any side at least one is whole in the picture and often two, so the ones
# not in view at the click are registered later beside one that is.
MK3 = [(0, (0.055, 0.0), 0.03), (1, (-0.0275, 0.0476), 0.03),
       (2, (-0.0275, -0.0476), 0.03)]
ok3, msg3 = lock_msg(MK3, az=0.0)
check("THREE 3 cm markers 5.5 cm round the weld: no warning at the click",
      ok3 and "TOO FEW" not in msg3, msg3)
r = lap(4, station=30.0, pause=0.6, marker=MK3,
        cfg_kw={"vision_coast_deg": WL.MARKER_COAST_OK_DEG})
coasted = [s_ for s_ in r["shots"] if s_.get("coasted")]
check("... a stop-every-30 lap on them: done, 12 of 12, every marker "
      "registered on the way round",
      r["phase"] == W.DONE and r["stations"] == 12
      and sorted(r["sv"].tracker.offsets) == [0, 1, 2],
      f"{r['phase']} {r['reason']} {r['stations']} stations, "
      f"{len(coasted)} of {len(r['shots'])} shots coasted, "
      f"{r['sv'].tracker.fixes} fixes, markers {sorted(r['sv'].tracker.offsets)}")
# 300 px is 2.4 cm at 0.079 mm/px: the slack each side between a 14.5 cm
# plate and the 19.3 cm picture, so the whole plate is in every picture.
check("... every picture keeps the whole plate in frame, coasted ones "
      "included (weld within 300 px = 2.4 cm of centre)",
      len(r["shots"]) > 0 and float(np.nanmax(r["off"])) <= 300.0,
      f"median {np.nanmedian(r['off']):.0f}, worst {np.nanmax(r['off']):.0f} px; "
      f"coasted worst {max([px_off(s_) for s_ in coasted], default=0):.0f} px")

# THE MARKER FRAME (weld_lock.marker_frame_layout, printed by
# weld_orbit_run.py --print-marker-frame): Pranav's idea of a sheet round the
# coupon. Its exact layout, on this suite's 0.5 m circle, whose picture is
# NARROWER than the real 0.595 m one (8.7 against 9.7 cm a side), so this is
# the harder case. The sim draws everything on one plane; the real frame lies
# 1 cm below the weld and --marker-frame tells the lock so (marker_z).
FRAME = WL.marker_frame_layout()
okf, msgf = lock_msg(FRAME, az=0.0)
# With the Fujinon some of the frame was outside the picture at the click and
# the page said the rest would be added on the way. With the 16 mm lens the
# whole sheet can be in view at once; either way it must not say TOO FEW.
check("the marker FRAME: several markers locked at the click (all 16 with "
      "the 16 mm lens, or the rest added on the way), never 'too few'",
      okf and "TOO FEW" not in msgf and msgf.count("cm") >= 3
      and ("added as they come into view" in msgf
           or msgf.count(" cm") >= len(FRAME)), msgf)
# run_weld.sh's defaults since 2026-10-06 ("drive a little faster and space
# out the images"): stop every 45 deg, 0.15 m/s between stops.
r = lap(4, station=45.0, pause=0.6, marker=FRAME,
        cfg_kw={"vision_coast_deg": WL.MARKER_COAST_OK_DEG, "v_transit": 0.15})
coasted = [s_ for s_ in r["shots"] if s_.get("coasted")]
check("... a lap on the frame at run_weld.sh's defaults (stop every 45 deg, "
      "0.15 m/s): done, 8 of 8, the whole plate in every picture (weld "
      "within 300 px)",
      r["phase"] == W.DONE and r["stations"] == 8
      and r["mis"].stations.laps() >= 0.99
      and len(r["shots"]) > 0 and float(np.nanmax(r["off"])) <= 300.0,
      f"{r['phase']} {r['reason']} {r['stations']} stations, "
      f"{r['mis'].stations.laps():.3f} laps (it must finish the circle), "
      f"{len(coasted)} coasted, {r['sv'].tracker.fixes} fixes, "
      f"{len(r['sv'].tracker.offsets)} markers registered, median "
      f"{np.nanmedian(r['off']):.0f} worst {np.nanmax(r['off']):.0f} px")

print(f"\n{n_checks[0] - len(fails)} of {n_checks[0]} checks passed")
if fails:
    print("FAILED:")
    for f_ in fails:
        print(f"  {f_}")
sys.exit(1 if fails else 0)
