#!/usr/bin/env python3
"""Nose direction, sensor position, and stops, from the third drive."""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "sim"))
import tank_spec_sim as S

d = np.load(sys.argv[1])
od, imu, L = d["odom"], d["imu"], d["log"]
W = float(d["wall_minus_log"])
ph = {v: k for k, v in json.loads(str(d["phases"])).items()}
t_i = imu[:, 0]
keep = (L[:, 0] + W >= t_i[0]) & (L[:, 0] + W <= t_i[-1])
L = L[keep]
tl = L[:, 0] + W
wl, wr, el, er = L[:, 9], L[:, 10], L[:, 11], L[:, 12]
mv = np.array([ph[int(p)] == "manual" for p in L[:, 2]])
g, a = imu[:, 2:5], imu[:, 5:8]
s0 = t_i < t_i[0] + 45
bias = np.median(g[s0], axis=0)
u = a[s0].mean(axis=0)
u = u / np.linalg.norm(u)
gz = (g - bias) @ u
gz_f = np.convolve(gz, np.ones(4) / 4, mode="same")
yaw_g = np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t_i))])
ex = np.array([1.0, 0, 0]) - u[0] * u          # sensor +x, flattened onto the floor
ex = ex / np.linalg.norm(ex)
ey = np.cross(u, ex)                           # left of it, CCW about up
print(f"up in the sensor frame {u.round(3)}")


def R_of(q):
    x, y, z, w = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], axis=1).reshape(-1, 3, 3)


Rs = R_of(od[:, 5:9])
pos = od[:, 2:5]
up_w = Rs[0] @ u
m = od[:, 0] < t_i[0] + 45
st = np.diff(pos[m], axis=0)
st = st - (st @ up_w)[:, None] * up_w
rate = np.linalg.norm(st, axis=1).sum() / (od[m, 0][-1] - od[m, 0][0])
print(f"parked: fake path {rate*100:.1f} cm/s; over the {od[-1,0]-od[0,0]:.0f} s recording {rate*(od[-1,0]-od[0,0]):.1f} m")

holds, cur = [], [0]
for i in range(1, len(L) + 1):
    if i < len(L) and mv[i] and mv[i-1] and abs(wl[i]-wl[cur[0]]) < .05 and abs(wr[i]-wr[cur[0]]) < .05:
        cur.append(i)
    else:
        if len(cur) >= 25:
            holds.append(np.array(cur))
        cur = [i]
kind = []
for h in holds:
    a0, b0 = wl[h[0]], wr[h[0]]
    kind.append("straight" if abs(a0-b0) < .3 and abs(a0+b0) > 2 else ("pivot" if abs(a0+b0) < .8 and abs(a0-b0) > 1 else ("idle" if abs(a0)+abs(b0) < .1 else "arc")))
print("holds of 0.5 s or more:", {k: kind.count(k) for k in set(kind)})

print("WHICH WAY THE NOSE POINTS: travel direction on straights, in the sensor's frame")
dirs = []
for h, k in zip(holds, kind):
    if k != "straight" or tl[h[-1]]-tl[h[0]] < 0.8:
        continue
    ia, ib = np.searchsorted(od[:, 0], tl[h[0]] + 0.45), np.searchsorted(od[:, 0], tl[h[-1]])
    if ib - ia < 3 or ib >= len(pos):
        continue
    sgn = np.sign(wl[h[0]])
    db = np.array([Rs[i].T @ (pos[i+1]-pos[i]) for i in range(ia, ib)]).sum(axis=0) * sgn
    f = db - (db @ u) * u
    ang = np.degrees(np.arctan2(f @ ey, f @ ex))
    spd = np.linalg.norm(f) / (od[ib, 0]-od[ia, 0])
    wv = 0.5*abs(wl[h[0]]+wr[h[0]])*S.WHEEL_RADIUS_M
    dirs.append((ang, spd, wv))
    print(f"   {tl[h[0]]-t_i[0]:6.1f} s {'fwd' if sgn>0 else 'rev'} direction {ang:+7.1f} deg, speed {spd:.3f} m/s (wheels {wv:.3f})")
mount = 0.0
if dirs:
    D = np.array(dirs)
    c = np.exp(1j*np.radians(D[:, 0])).mean()
    mount = float(np.angle(c))
    print(f"   n {len(D)}, circular mean {np.degrees(mount):+.1f} deg, concentration {abs(c):.3f}; speed / wheels median {np.median(D[:,1]/D[:,2]):.3f}")

print("WHERE THE SENSOR SITS: circle fit on pivots")
out = []
for h, k in zip(holds, kind):
    if k != "pivot":
        continue
    ia, ib = np.searchsorted(od[:, 0], tl[h[0]] + 0.3), np.searchsorted(od[:, 0], tl[h[-1]])
    if ib - ia < 6 or ib >= len(pos):
        continue
    idx = np.arange(ia, ib)
    A = np.zeros((3*len(idx), 6))
    y = np.zeros(3*len(idx))
    for j, i in enumerate(idx):
        A[3*j:3*j+3, :3] = np.eye(3)
        A[3*j:3*j+3, 3:] = Rs[i]
        y[3*j:3*j+3] = pos[i]
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    r = sol[3:]
    res = y - A @ sol
    turn = np.degrees(abs(gz[(t_i >= od[ia, 0]) & (t_i < od[ib, 0])].mean()) * (od[ib, 0]-od[ia, 0]))
    rx, ry = r @ ex, r @ ey
    ahead = rx*np.cos(mount) + ry*np.sin(mount)
    left = -rx*np.sin(mount) + ry*np.cos(mount)
    out.append((ahead, left, turn))
    print(f"   turned {turn:4.0f} deg: sensor {ahead*100:+6.1f} cm ahead, {left*100:+6.1f} cm left of the turning point; rms {res.std()*1000:.1f} mm")
if out:
    O = np.array(out)
    use = O[O[:, 2] > 60] if (O[:, 2] > 60).any() else O
    print(f"   n {len(use)}: ahead median {np.median(use[:,0])*100:+.1f} cm, left median {np.median(use[:,1])*100:+.1f} cm")

print("STOPS")
act = np.abs(wl) + np.abs(wr)
ps, ss = [], []
for h, k in zip(holds, kind):
    if k not in ("pivot", "straight"):
        continue
    e = h[-1]
    if e + 110 >= len(L):
        continue
    after = act[e+1:e+110]
    if not (after < 1e-3).any():
        continue
    z = int(np.argmax(after < 1e-3))
    if not (after[z:z+60] < 1e-3).all():
        continue
    t0, tz = tl[e+1], tl[e+1+z]
    if k == "pivot":
        r0 = np.interp(np.arange(t0-.25, t0, .01), t_i, gz).mean()
        ang = np.interp(tz+1.2, t_i, yaw_g) - np.interp(tz, t_i, yaw_g)
        ps.append((abs(r0), (tz-t0)*1e3, abs(ang)/abs(r0)*1e3, np.degrees(abs(ang))))
    else:
        v0 = 0.5*abs(wl[h[0]]+wr[h[0]])*S.WHEEL_RADIUS_M
        ms = (tl >= tz) & (tl < tz+1.2)
        ev = 0.5*(el+er)*S.WHEEL_RADIUS_M
        coast = np.nansum(np.abs(ev[ms])*np.diff(tl, prepend=tl[0])[ms])
        ss.append((v0, (tz-t0)*1e3, coast/v0*1e3, coast*100))
print(f"   pivots n {len(ps)}, straights n {len(ss)}; sim tau {S.FALL_TAU_S*1e3:.0f} ms, stop {S.STOPPING_DISTANCE_M*100:.1f} cm")
if ps:
    P = np.array(ps)
    print(f"   pivots: rate {np.median(P[:,0]):.2f} rad/s; command ramps to zero in {np.median(P[:,1]):.0f} ms; coast after it worth {np.median(P[:,2]):.0f} ms (p10 {np.percentile(P[:,2],10):.0f} p90 {np.percentile(P[:,2],90):.0f}), {np.median(P[:,3]):.1f} deg")
if ss:
    Q = np.array(ss)
    print(f"   straights: {np.median(Q[:,0]):.3f} m/s; command ramps to zero in {np.median(Q[:,1]):.0f} ms; wheels coast after it {np.median(Q[:,3]):.1f} cm, worth {np.median(Q[:,2]):.0f} ms")
