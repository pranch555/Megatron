#!/usr/bin/env python3
"""What the second hand drive says, with the IMU gyro as the referee.

The gyro is on the sensor, at 200 Hz, and measures the chassis's rotation
directly, so it is the one instrument here with no estimator and no 150 ms
window in it. FAST-LIO and the wheels are both graded against it.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "sim"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import tank_spec_sim as S

d = np.load(sys.argv[1])
od, imu, li, L = d["odom"], d["imu"], d["lidar"], d["log"]
W = float(d["wall_minus_log"])
phases = {v: k for k, v in json.loads(str(d["phases"])).items()}
T0 = imu[0, 0]


def pct(x, ps=(50, 95, 99, 100)):
    return " ".join(f"p{p} {np.percentile(x, p):7.1f}" for p in ps)


print("=" * 72)
print("1. THE STREAMS")
print(f"   recording {imu[-1,0]-imu[0,0]:.0f} s; odom {len(od)}, imu {len(imu)}, lidar {len(li)}")
print(f"   lidar  rate {len(li)/(li[-1,0]-li[0,0]):.2f} Hz, points/msg median {np.median(li[:,3]):.0f}")
print(f"   lidar  arrival gap ms   {pct(np.diff(li[:,0])*1e3)}")
print(f"   lidar  arrive - stamp ms {pct((li[:,0]-li[:,1])*1e3)}")
print(f"   imu    arrival gap ms   {pct(np.diff(imu[:,0])*1e3)}")
print(f"   imu    stamp gap ms     {pct(np.diff(imu[:,1])*1e3)}")
print(f"   imu    arrive - stamp ms {pct((imu[:,0]-imu[:,1])*1e3)}")
print(f"   odom   rate {len(od)/(od[-1,0]-od[0,0]):.2f} Hz, arrival gap ms {pct(np.diff(od[:,0])*1e3)}")
print(f"   odom   arrive - stamp ms {pct((od[:,0]-od[:,1])*1e3)}")
j = np.searchsorted(li[:, 0], od[:, 0]) - 1
ok = j >= 0
proc = (od[ok, 0] - li[j[ok], 0]) * 1e3
print(f"   FAST-LIO processing (pose out - newest cloud in) ms {pct(proc)}")
print("   by 4 minute block, odom arrive - stamp p50 / p95 / gaps over 200 ms:")
for k in range(0, int((od[-1, 0] - T0) // 240) + 1):
    m = (od[:, 0] - T0 >= k * 240) & (od[:, 0] - T0 < (k + 1) * 240)
    if m.sum() < 10:
        continue
    a_ = (od[m, 0] - od[m, 1]) * 1e3
    g_ = np.diff(od[m, 0])
    print(f"     min {k*4:2d}-{k*4+4:2d}: {np.percentile(a_,50):6.1f} {np.percentile(a_,95):6.1f}  {int((g_>0.2).sum())}")

g = imu[:, 2:5]
a = imu[:, 5:8]
t_i = imu[:, 0]
mag = np.linalg.norm(g - np.median(g, axis=0), axis=1)
BIN = 0.25
idx = ((t_i - T0) / BIN).astype(int)
nb = idx.max() + 1
peak = np.zeros(nb)
np.maximum.at(peak, idx, mag)
still = peak < 0.06
win = []
i = 0
while i < nb:
    if still[i]:
        k = i
        while k < nb and still[k]:
            k += 1
        if (k - i) * BIN >= 3.0:
            win.append((T0 + (i + 2) * BIN, T0 + k * BIN))
        i = k
    else:
        i += 1
bias = np.median(np.vstack([g[(t_i >= s) & (t_i < e)] for s, e in win]), axis=0)
print("=" * 72)
print(f"2. PARKED, FROM THE IMU: {len(win)} still windows of 3 s or more, "
      f"{sum(e-s for s,e in win):.0f} s total; gyro bias deg/s {np.degrees(bias).round(3)}")
tilts = []
for s, e in win:
    u = a[(t_i >= s) & (t_i < e)].mean(axis=0)
    u = u / np.linalg.norm(u)
    tilts.append((s - T0, e - s, -np.degrees(np.arcsin(u[0])), -np.degrees(np.arcsin(u[1]))))
tilts = np.array(tilts)
for lab, c in (("nose (+x below horizon)", 2), ("side (+y below horizon)", 3)):
    v = tilts[:, c]
    print(f"   {lab}: min {v.min():.2f} p10 {np.percentile(v,10):.2f} median {np.median(v):.2f} p90 {np.percentile(v,90):.2f} max {v.max():.2f} sd {v.std():.2f}")
sc = np.diff(tilts[:, 2:4], axis=0)
print(f"   stop-to-stop change, nose: median |d| {np.median(np.abs(sc[:,0])):.2f}, p90 {np.percentile(np.abs(sc[:,0]),90):.2f}; "
      f"side: median |d| {np.median(np.abs(sc[:,1])):.2f}, p90 {np.percentile(np.abs(sc[:,1]),90):.2f}")
h = 0.26
for lab, nose_ in (("low", np.percentile(tilts[:, 2], 5)), ("median", np.median(tilts[:, 2])), ("high", np.percentile(tilts[:, 2], 95))):
    top = 6.9 + (nose_ - 14.42)
    print(f"   forward reach at nose {nose_:5.2f} deg ({lab}): top beam -{top:.1f} deg -> {h/np.tan(np.radians(top)):.2f} m")

u0 = a[(t_i >= win[0][0]) & (t_i < win[0][1])].mean(axis=0)
u0 = u0 / np.linalg.norm(u0)
gz = (g - bias) @ u0                               # CCW about world up, rad/s
yaw_g = np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t_i))])


def q_mul(p, r):
    ax, ay, az, aw = p.T
    bx, by, bz, bw = r.T
    return np.stack([aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz], axis=1)


q = od[:, 5:9]
qc = q[:-1] * np.array([-1, -1, -1, 1])
rel = q_mul(qc, q[1:])
rel[rel[:, 3] < 0] *= -1
n = np.linalg.norm(rel[:, :3], axis=1)
ang = 2 * np.arctan2(n, rel[:, 3])
vec = np.divide(rel[:, :3], n[:, None], out=np.zeros_like(rel[:, :3]), where=n[:, None] > 1e-12) * ang[:, None]
dyaw_f = vec @ u0
yaw_f = np.concatenate([[0.0], np.cumsum(dyaw_f)])
pos = od[:, 2:5]


def rot(qs, v):
    x, y, z, w = qs.T
    qv = np.stack([x, y, z], 1)
    t = 2 * np.cross(qv, v)
    return v + w[:, None] * t + np.cross(qv, t)


q0 = np.mean(q[:20], axis=0)
q0 = q0 / np.linalg.norm(q0)
up_w = rot(q0[None], u0[None])[0]
dp = np.diff(pos, axis=0)
dp_h = dp - (dp @ up_w)[:, None] * up_w
step_h = np.linalg.norm(dp_h, axis=1)
print("=" * 72)
print("3. FAST-LIO WHILE PARKED, per still window")
rows = []
for s, e in win:
    m = (od[:, 0] >= s) & (od[:, 0] < e)
    if m.sum() < 20:
        continue
    tt = od[m, 0]
    pp = pos[m]
    A = np.vstack([tt - tt[0], np.ones(len(tt))]).T
    sol = np.linalg.lstsq(A, pp, rcond=None)[0]
    res = pp - A @ sol
    ysl = np.polyfit(tt - tt[0], yaw_f[m], 1)[0]
    rows.append((s - T0, e - s, np.linalg.norm(sol[0]) * 100 * 60, res.std(axis=0).max() * 1000, np.degrees(ysl) * 60,
                 np.linalg.norm(pp[-1] - pp[0]) * 100))
rows = np.array(rows)
print("   start s, length s, drift cm/min, jitter mm, yaw drift deg/min, net cm (first 4, then longest 5)")
for r in list(rows[:4]) + list(rows[np.argsort(-rows[:, 1])[:5]]):
    print("    " + " ".join(f"{x:8.1f}" for x in r))
print(f"   all {len(rows)} windows: drift cm/min median {np.median(rows[:,2]):.1f} p90 {np.percentile(rows[:,2],90):.1f}; "
      f"jitter mm median {np.median(rows[:,3]):.1f}; yaw drift deg/min median {np.median(np.abs(rows[:,4])):.1f} p90 {np.percentile(np.abs(rows[:,4]),90):.1f}")

print("=" * 72)
print("4. THE DRIVE, three instruments on the same stretch")
tw = L[:, 0] + W
mw = (tw >= t_i[0]) & (tw <= t_i[-1])
LL = L[mw]
tl = tw[mw]
dtl = np.diff(tl, prepend=tl[0])
mv = np.array([phases[int(p)] == "manual" for p in LL[:, 2]])
aft = tw > t_i[-1]
print(f"   wheel log inside the bag: {mw.sum()*0.02:.0f} s, manual {mv.sum()*0.02:.0f} s; "
      f"after the bag ended: {aft.sum()*0.02:.0f} s, manual {sum(phases[int(p)]=='manual' for p in L[aft,2])*0.02:.0f} s")
v_enc, w_enc = LL[:, 7], LL[:, 8]
wheel_path = np.nansum(np.abs(v_enc) * dtl)
fast_path = step_h.sum()
print(f"   path, wheels {wheel_path:.1f} m; FAST-LIO {fast_path:.1f} m ({fast_path/wheel_path:.3f}x)")
rot_g = np.abs(np.diff(yaw_g)).sum()
rot_f = np.abs(dyaw_f).sum()
rot_w = np.nansum(np.abs(w_enc) * dtl)
print(f"   rotation, gyro {np.degrees(rot_g):.0f} deg; FAST-LIO {np.degrees(rot_f):.0f} deg ({rot_f/rot_g:.3f}x); wheels model {np.degrees(rot_w):.0f} deg ({rot_w/rot_g:.3f}x)")
print(f"   net yaw, gyro {np.degrees(yaw_g[-1]):.0f}, FAST-LIO {np.degrees(yaw_f[-1]):.0f} deg")
print(f"   FAST-LIO first -> last position {np.linalg.norm(pos[-1]-pos[0]):.2f} m; bounding box {np.ptp(pos,axis=0).round(2)} m")
hgt = (pos - pos[0]) @ up_w
print(f"   height against the start {hgt.min():+.3f} to {hgt.max():+.3f} m (a flat floor should read about zero)")
big = np.linalg.norm(dp, axis=1)
print(f"   biggest single pose step {big.max()*100:.1f} cm; steps over 30 cm {int((big>0.30).sum())}; "
      f"implied speed over 1.2 m/s on {int((big/np.maximum(np.diff(od[:,0]),1e-3)>1.2).sum())} steps")
tb = np.arange(od[0, 0], od[-1, 0] - 1.0, 1.0)
ii = np.searchsorted(od[:, 0], tb)
ik = np.searchsorted(od[:, 0], tb + 1.0).clip(max=len(od) - 1)
dd_ = pos[ik] - pos[ii]
nets = np.linalg.norm(dd_ - (dd_ @ up_w)[:, None] * up_w, axis=1)
wp = np.array([np.nansum(np.abs(v_enc[(tl >= s) & (tl < s + 1.0)]) * dtl[(tl >= s) & (tl < s + 1.0)]) for s in tb])
hy_f = yaw_f[ik] - yaw_f[ii]
hy_g = np.interp(od[ik, 0], t_i, yaw_g) - np.interp(od[ii, 0], t_i, yaw_g)
xs = nets - wp
print(f"   1 s windows: pose net > wheel path + 5 cm: {int((xs>0.05).sum())} of {len(tb)} (worst {xs.max()*100:.1f} cm)")
print(f"   1 s windows: pose heading off gyro by > 5 deg: {int((np.abs(hy_f-hy_g)>np.radians(5)).sum())}, > 10 deg: {int((np.abs(hy_f-hy_g)>np.radians(10)).sum())} (worst {np.degrees(np.abs(hy_f-hy_g).max()):.1f})")

print("=" * 72)
print("5. LAG: who is late against the gyro (positive = late), per 15 s stretch")


def sweep(t, rate, tg, yg, taus, mode="diff"):
    cur = []
    for tau in taus:
        if mode == "diff":
            r = (np.interp(t[1:] - tau, tg, yg) - np.interp(t[:-1] - tau, tg, yg)) / np.diff(t)
        else:
            r = np.interp(t - tau, tg, yg)
        cur.append(np.corrcoef(r, rate)[0, 1])
    cur = np.array(cur)
    k = int(np.argmax(cur))
    return taus[k], cur[k], k in (0, len(taus) - 1)


def by_stretch(name, fn):
    out, bad = [], 0
    for s in np.arange(t_i[0], t_i[-1] - 15, 15.0):
        m = (t_i >= s) & (t_i < s + 15)
        r = gz[m]
        if not (r.size and r.std() > 0.25 and (np.abs(r) < 0.1).mean() > 0.05):
            continue
        tau, c, edge = fn(s, s + 15)
        if edge or c < 0.8:
            bad += 1
            continue
        out.append((tau * 1e3, c))
    out = np.array(out) if out else np.zeros((0, 2))
    if len(out):
        print(f"   {name:46s} n {len(out):3d} (+{bad} rejected) ms p10 {np.percentile(out[:,0],10):5.0f} median {np.median(out[:,0]):5.0f} p90 {np.percentile(out[:,0],90):5.0f} corr {np.median(out[:,1]):.3f}")
    else:
        print(f"   {name:46s} no usable stretch ({bad} rejected)")
    return out


t_od_r, t_od_s = od[:, 0], od[:, 1]
taus = np.arange(-0.2, 0.6, 0.005)


def f_stamp(s, e):
    m = (t_od_s[:-1] >= s) & (t_od_s[1:] < e)
    tk = t_od_s[np.r_[m, False] | np.r_[False, m]]
    return sweep(tk, dyaw_f[m] / np.maximum(np.diff(t_od_s)[m], 1e-3), imu[:, 1], yaw_g, taus)


def f_recv(s, e):
    m = (t_od_r[:-1] >= s) & (t_od_r[1:] < e)
    tk = t_od_r[np.r_[m, False] | np.r_[False, m]]
    return sweep(tk, dyaw_f[m] / np.diff(t_od_r)[m], t_i, yaw_g, taus)


by_stretch("FAST-LIO yaw, on its own stamps", f_stamp)
by_stretch("FAST-LIO yaw, when the pose ARRIVES (its age)", f_recv)
gz_f = np.convolve(gz, np.ones(4) / 4, mode="same")
cmd_w = S.YAW_GAIN * (LL[:, 10] - LL[:, 9])
enc_w = S.YAW_GAIN * (LL[:, 12] - LL[:, 11])


def f_enc(s, e):
    m = (tl >= s) & (tl < e) & np.isfinite(enc_w)
    return sweep(tl[m], enc_w[m], t_i, gz_f, taus, mode="val")


def f_cmd(s, e):
    m = (tl >= s) & (tl < e)
    t2 = np.arange(-0.1, 0.8, 0.005)
    c = np.array([np.corrcoef(np.interp(tl[m] + tau, t_i, gz_f), cmd_w[m])[0, 1] for tau in t2])
    k = int(np.argmax(c))
    return t2[k], c[k], k in (0, len(t2) - 1)


by_stretch("encoder yaw rate (the policy's obs 14)", f_enc)
by_stretch("gyro behind the COMMAND (actuator delay)", f_cmd)

print("=" * 72)
print("6. STEADY HOLDS: command held 0.8 s or more, first 0.5 s dropped")
holds, cur = [], [0]
wl, wr = LL[:, 9], LL[:, 10]
for i in range(1, len(LL) + 1):
    if i < len(LL) and mv[i] and mv[i-1] and abs(wl[i]-wl[cur[0]]) < 0.05 and abs(wr[i]-wr[cur[0]]) < 0.05 and tl[i]-tl[i-1] < 0.1:
        cur.append(i)
    else:
        if len(cur) >= 40:
            holds.append(cur)
        cur = [i]
rows = []
for hh in holds:
    hh = np.array(hh)
    b = hh[tl[hh] - tl[hh[0]] > 0.5]
    if len(b) < 10:
        continue
    gyr = np.interp(tl[b], t_i, gz).mean()
    el, er = np.nanmean(LL[b, 11]), np.nanmean(LL[b, 12])
    pa = np.searchsorted(od[:, 0], tl[b[0]] + 0.1)
    pb = np.searchsorted(od[:, 0], tl[b[-1]] + 0.1)
    fs = np.nan
    if pb - pa >= 3 and pb < len(pos):
        dd = pos[pb] - pos[pa]
        dd = dd - (dd @ up_w) * up_w
        fs = np.linalg.norm(dd) / (od[pb, 0] - od[pa, 0])
    rows.append((tl[hh[-1]] - tl[hh[0]], wl[hh[0]], wr[hh[0]], el, er, gyr, fs))
R = np.array(rows)
print(f"   {len(R)} holds, {R[:,0].sum():.0f} s")
trk = np.r_[R[:, 3] / np.where(np.abs(R[:, 1]) > 1, R[:, 1], np.nan), R[:, 4] / np.where(np.abs(R[:, 2]) > 1, R[:, 2], np.nan)]
print(f"   encoder / command: median {np.nanmedian(trk):.3f}, p5 {np.nanpercentile(trk,5):.3f}, p95 {np.nanpercentile(trk,95):.3f}, n {np.isfinite(trk).sum()}")
diff = R[:, 4] - R[:, 3]
pv = (np.abs(R[:, 3] + R[:, 4]) < 1.0) & (np.abs(diff) > 1.0)
arc = (np.abs(R[:, 3] + R[:, 4]) >= 1.0) & (np.abs(diff) > 1.0)
stt = (np.abs(diff) <= 0.3) & (np.abs(R[:, 3] + R[:, 4]) > 4.0)
print(f"   sim YAW_GAIN {S.YAW_GAIN}, trained on x{S.RAND_YAW_GAIN}")
for lab, m in (("pivots", pv), ("arcs", arc)):
    if m.sum():
        k = R[m, 5] / diff[m]
        print(f"   yaw gain, gyro / (right - left), {lab:7s}: n {m.sum():3d} median {np.median(k):.4f} p10 {np.percentile(k,10):.4f} p90 {np.percentile(k,90):.4f} = {np.median(k)/S.YAW_GAIN:.3f}x sim")
if pv.sum():
    for lo, hi in ((1, 4), (4, 8), (8, 12), (12, 20)):
        mm = pv & (np.abs(diff) >= lo) & (np.abs(diff) < hi)
        if mm.sum():
            print(f"      right-left {lo:2d}-{hi:2d}: n {mm.sum():3d} gain {np.median(R[mm,5]/diff[mm]):.4f}")
    ccw, cw = pv & (diff > 0), pv & (diff < 0)
    if ccw.sum() and cw.sum():
        print(f"   left turns {np.median(R[ccw,5]/diff[ccw]):.4f} (n {ccw.sum()}), right turns {np.median(R[cw,5]/diff[cw]):.4f} (n {cw.sum()})")
if stt.sum():
    vw = 0.5 * (R[stt, 3] + R[stt, 4]) * S.WHEEL_RADIUS_M
    ratio = R[stt, 6] / np.abs(vw)
    print(f"   STRAIGHT holds n {stt.sum()}: FAST-LIO speed / wheel speed median {np.nanmedian(ratio):.3f} (p10 {np.nanpercentile(ratio,10):.3f}, p90 {np.nanpercentile(ratio,90):.3f}); peak {np.abs(vw).max():.3f} m/s")
    pull = np.degrees(R[stt, 5]) / vw
    print(f"   yaw pull on straights, deg per metre (+ = left): median {np.median(pull):.1f} p10 {np.percentile(pull,10):.1f} p90 {np.percentile(pull,90):.1f}; sim {S.MECH_PULL_DEG_PER_M}")
else:
    print("   no straight holds with both wheels equal")

print("=" * 72)
print("7. STOPS AND STARTS, from the command edge")
cmd = np.c_[wl, wr]
p_st, s_st, p_rise, s_rise = [], [], [], []
for i in range(30, len(LL) - 100):
    if tl[i] - tl[i - 1] > 0.1:
        continue
    was, now = cmd[i - 1], cmd[i]
    if np.allclose(now, 0) and (np.abs(was) > 0.5).any() and np.allclose(cmd[i - 25:i], was, atol=0.3):
        if not np.allclose(cmd[i:i + 60], 0):
            continue
        t0 = tl[i]
        r0 = np.interp(np.arange(t0 - 0.25, t0, 0.01), t_i, gz).mean()
        if abs(was[1] + was[0]) < 0.8 and abs(was[1] - was[0]) > 2:
            ag = np.interp(t0 + 1.2, t_i, yaw_g) - np.interp(t0, t_i, yaw_g)
            tt = np.arange(t0, t0 + 1.2, 0.005)
            gg = np.interp(tt, t_i, gz_f)
            p_st.append((abs(r0), ag / r0, tt[np.argmax(np.abs(gg) < 0.5 * abs(r0))] - t0))
        if abs(was[1] - was[0]) < 0.6 and abs(was[0] + was[1]) > 4:
            v0 = 0.5 * abs(was[0] + was[1]) * S.WHEEL_RADIUS_M
            m = (tl >= t0) & (tl < t0 + 1.2)
            coast = np.nansum(np.abs(LL[m, 7]) * dtl[m])
            ia, ib = np.searchsorted(od[:, 0], t0), min(np.searchsorted(od[:, 0], t0 + 1.2), len(pos) - 1)
            dd = pos[ib] - pos[ia]
            dd = dd - (dd @ up_w) * up_w
            s_st.append((v0, coast, np.linalg.norm(dd), coast / v0))
    if np.allclose(was, 0) and (np.abs(now) > 2).any() and np.allclose(cmd[i - 25:i], 0):
        if not np.allclose(cmd[i:i + 40], now, atol=0.3):
            continue
        t0 = tl[i]
        if abs(now[1] + now[0]) < 0.8 and abs(now[1] - now[0]) > 2:
            fin = np.interp(np.arange(t0 + 0.55, t0 + 0.8, 0.01), t_i, gz).mean()
            tt = np.arange(t0, t0 + 0.8, 0.005)
            gg = np.interp(tt, t_i, gz_f) * np.sign(fin)
            p_rise.append((abs(fin), tt[np.argmax(gg > 0.63 * abs(fin))] - t0, tt[np.argmax(gg > 0.1 * abs(fin))] - t0))
        if abs(now[1] - now[0]) < 0.6 and abs(now[0] + now[1]) > 4:
            ve = LL[i:i + 40, 7]
            fin = np.nanmean(ve[25:40])
            s_rise.append((abs(fin), tl[i + np.argmax(np.abs(ve) > 0.63 * abs(fin))] - t0))
X = np.array(p_st)
if len(X):
    print(f"   pivot stops: n {len(X)}, rate {np.median(X[:,0]):.2f} rad/s; coast worth {np.median(X[:,1])*1000:.0f} ms of the rate (p10 {np.percentile(X[:,1],10)*1000:.0f} p90 {np.percentile(X[:,1],90)*1000:.0f}); half rate in {np.median(X[:,2])*1000:.0f} ms; at W_MAX {np.degrees(np.median(X[:,1])*S.W_MAX):.0f} deg")
X = np.array(s_st)
if len(X):
    print(f"   straight stops: n {len(X)}, wheels coast {np.median(X[:,1])*100:.1f} cm from {np.median(X[:,0]):.3f} m/s = {np.median(X[:,3])*1000:.0f} ms worth; at {S.MAX_BODY_SPEED_MS} m/s {np.median(X[:,3])*S.MAX_BODY_SPEED_MS*100:.1f} cm; FAST-LIO moved {np.median(X[:,2])*100:.1f} cm")
else:
    print("   straight stops: none clean")
print(f"   sim FALL_TAU_S {S.FALL_TAU_S} s, STOPPING_DISTANCE_M {S.STOPPING_DISTANCE_M} m, tau x{S.RAND_TAU_SCALE}")
X = np.array(p_rise)
if len(X):
    print(f"   pivot starts: n {len(X)}, rate {np.median(X[:,0]):.2f}; first motion {np.median(X[:,2])*1000:.0f} ms; 63% in {np.median(X[:,1])*1000:.0f} ms (p10 {np.percentile(X[:,1],10)*1000:.0f}, p90 {np.percentile(X[:,1],90)*1000:.0f})")
X = np.array(s_rise)
if len(X):
    print(f"   straight starts (encoders, with their 150 ms window): n {len(X)}, 63% in {np.median(X[:,1])*1000:.0f} ms")
print("   sim rise constants:", {k: getattr(S, k) for k in dir(S) if k.startswith("RISE_TAU") and isinstance(getattr(S, k), (int, float, tuple))})

print("=" * 72)
print("8. THE LEAN WHILE DRIVING, from FAST-LIO's attitude (accel is fooled by acceleration)")
up_b = rot(q * np.array([-1, -1, -1, 1]), np.repeat(up_w[None], len(q), 0))
nose = -np.degrees(np.arcsin(up_b[:, 0]))
side = -np.degrees(np.arcsin(up_b[:, 1]))
chk = []
for (s, e), tl_ in zip(win, tilts):
    m = (od[:, 0] >= s) & (od[:, 0] < e)
    if m.sum() >= 5:
        chk.append((nose[m].mean() - tl_[2], side[m].mean() - tl_[3]))
chk = np.array(chk)
print(f"   FAST-LIO attitude minus accel on still windows, nose {np.median(chk[:,0]):+.2f} (sd {chk[:,0].std():.2f}), side {np.median(chk[:,1]):+.2f} (sd {chk[:,1].std():.2f}) deg")
print(f"   first half vs second half, nose {np.median(chk[:len(chk)//2,0]):+.2f} -> {np.median(chk[len(chk)//2:,0]):+.2f}; side {np.median(chk[:len(chk)//2,1]):+.2f} -> {np.median(chk[len(chk)//2:,1]):+.2f}")
ng = np.interp(od[:, 0], tl, np.abs(LL[:, 7]))
wg = np.interp(od[:, 0], t_i, np.abs(gz_f))
for lab, m in (("driving v > 0.15", ng > 0.15), ("stopped", (ng < 0.02) & (wg < 0.05)), ("pivoting > 0.8 rad/s", wg > 0.8)):
    if m.sum():
        print(f"   {lab:22s} nose p5 {np.percentile(nose[m],5):6.2f} median {np.median(nose[m]):6.2f} p95 {np.percentile(nose[m],95):6.2f}; side p5 {np.percentile(side[m],5):6.2f} median {np.median(side[m]):6.2f} p95 {np.percentile(side[m],95):6.2f}")
print("   height against the start, by 4 minute block:")
for k in range(0, int((od[-1, 0] - T0) // 240) + 1):
    m = (od[:, 0] - T0 >= k * 240) & (od[:, 0] - T0 < (k + 1) * 240)
    if m.sum():
        print(f"     min {k*4:2d}: median {np.median(hgt[m]):+.3f}  range {hgt[m].min():+.3f}..{hgt[m].max():+.3f}")
print("=" * 72)
print("9. THE LOG'S OWN HEALTH")
d2 = np.diff(L[:, 0])
print(f"   whole log {L[-1,0]/60:.1f} min, loop dt ms {pct(d2*1e3)}, steps over 40 ms {100*(d2>0.04).mean():.3f}%")
print(f"   i2c {str(d['i2c'])}")
