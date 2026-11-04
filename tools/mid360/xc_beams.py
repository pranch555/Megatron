"""What the Mid-360 can actually see, per direction, in the level frame.
Horizon = range past which the HIGHEST beam in that direction is below the
sensing band floor, so nothing in the band can be painted however tall it is."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import mid360_capture as M
cap = np.load(sys.argv[1]); dec = M.decode(cap)
P, I = dec["pts"], dec["imu"]
xyz = M.xyz_of(P); ok = np.linalg.norm(xyz, axis=1) > 1e-6
acc = np.stack([I["rec"]["ax"], I["rec"]["ay"], I["rec"]["az"]], 1).astype(float)
u = acc.mean(0); u /= np.linalg.norm(u)          # "up" in the sensor frame, parked
print("up in sensor frame", u.round(4), "| nose pitch deg %.2f side deg %.2f" % (math.degrees(math.asin(-u[0]*-1)) if 0 else math.degrees(math.asin(abs(u[0]))), math.degrees(math.asin(u[1]))))
ex = np.array([1., 0, 0]) - u[0]*u; ex /= np.linalg.norm(ex); ey = np.cross(u, ex)
R = np.stack([ex, ey, u])                         # sensor -> level (x along sensor +x flattened, z up)
p = xyz[ok] @ R.T
t = P["t_ns"][ok]
tag = P["rec"]["tag"][ok]
print("valid points", len(p), "of", len(xyz), "tags", dict(zip(*[a.tolist() for a in np.unique(tag, return_counts=True)])))
r2 = np.hypot(p[:,0], p[:,1]); az = np.degrees(np.arctan2(p[:,1], p[:,0])); el = np.degrees(np.arctan2(p[:,2], r2)); r3 = np.linalg.norm(p, axis=1)
# floor height from the lowest dense layer
fl = p[(r2 > .5) & (r2 < 2.0), 2]; h = -np.median(fl[fl < np.percentile(fl, 50)])
print("sensor height above floor (median lower half of near returns) %.3f" % h)
Z0, Z07, Z04 = 0.0, 0.07, 0.04
def horizon(e, h, z):
    return float("inf") if e >= 0 else (h - z) / math.tan(math.radians(-e))
bins = np.arange(-180, 181, 15)
print("\n az bin   n     e_top  e_bot | floor reach | band horizon 7cm | 4cm | lean +1 / +2 deg nose-down, 7cm | nearest return | farthest return")
rows = []
for a0, a1 in zip(bins[:-1], bins[1:]):
    m = (az >= a0) & (az < a1)
    if m.sum() < 50:
        print(f"{a0:5d}..{a1:<5d} {m.sum():6d}  (no returns)"); rows.append((a0, a1, np.nan)); continue
    et, eb = np.percentile(el[m], 99.9), np.percentile(el[m], 0.1)
    c = math.cos(math.radians(0.5*(a0+a1)))
    print(f"{a0:5d}..{a1:<5d} {m.sum():6d} {et:6.1f} {eb:6.1f} | {min(horizon(et,h,0),99):6.2f} | {min(horizon(et,h,Z07),99):6.2f} | {min(horizon(et,h,Z04),99):6.2f} | {min(horizon(et-1*c,h,Z07),99):6.2f} {min(horizon(et-2*c,h,Z07),99):6.2f} / back {min(horizon(et+1*c,h,Z07),99):6.2f} {min(horizon(et+2*c,h,Z07),99):6.2f} | {np.percentile(r2[m],0.5):5.2f} | {np.percentile(r2[m],99.9):5.2f}")
    rows.append((a0, a1, et, eb))
np.save(sys.argv[2], np.array([(r[0], r[1], r[2], r[3] if len(r) > 3 else np.nan) for r in rows]))
# in-band returns: how far away does a parked scene give them, by direction
band = (p[:,2] + h >= .07) & (p[:,2] + h <= .48)
print("\nIn-band returns, farthest (p99) horizontal range by direction, parked scene:")
for a0, a1 in zip(bins[:-1], bins[1:]):
    m = (az >= a0) & (az < a1) & band
    print(f"  {a0:5d}..{a1:<5d} n {m.sum():7d}  r p50 {np.median(r2[m]) if m.sum() else float('nan'):5.2f}  p99 {np.percentile(r2[m],99) if m.sum() else float('nan'):5.2f}")
