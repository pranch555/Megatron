"""Old parked capture against the new one with the enclosure on: mount, height, floor,
and for each direction how much the view is blocked."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import mid360_capture as M
def load(p):
    cap = np.load(p); dec = M.decode(cap); P, I = dec["pts"], dec["imu"]; xyz = M.xyz_of(P); ok = np.linalg.norm(xyz, axis=1) > 1e-6
    acc = np.stack([I["rec"]["ax"], I["rec"]["ay"], I["rec"]["az"]], 1).astype(float); u = acc.mean(0); u /= np.linalg.norm(u)
    ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u]); p = xyz[ok] @ R.T
    r2 = np.hypot(p[:, 0], p[:, 1]); az = (np.degrees(np.arctan2(p[:, 1], p[:, 0]))+2.0+180) % 360-180; el = np.degrees(np.arctan2(p[:, 2], r2))
    fl = p[(r2 > .5) & (r2 < 2.0), 2]; h = -np.median(fl[fl < np.percentile(fl, 50)])
    return dict(u=u, r2=r2, az=az, el=el, z=p[:, 2], h=h, n=len(p), tot=len(xyz), r3=np.linalg.norm(p, axis=1))
a, b = load(sys.argv[1]), load(sys.argv[2])
for name, c in (("before enclosure", a), ("ENCLOSURE ON", b)):
    print(f"{name:18s} nose {math.degrees(math.asin(abs(c['u'][0]))):.2f} deg, side {math.degrees(math.asin(c['u'][1])):+.2f} deg, LiDAR height {c['h']:.3f} m, returns {c['n']} of {c['tot']} ({100*c['n']/c['tot']:.1f}%)")
print("\nbearing   | returns inside 0.30 m of the LiDAR, percent of that bearing's returns | lowest beam (deg) | top beam (deg) | nearest return m, p1")
for lo, hi in ((0, 15), (15, 45), (45, 75), (75, 105), (105, 135), (135, 150), (150, 165), (165, 181)):
    r = []
    for c in (a, b):
        m = (np.abs(c["az"]) >= lo) & (np.abs(c["az"]) < hi)
        r.append((100*(c["r3"][m] < .30).mean(), np.percentile(c["el"][m], .1), np.percentile(c["el"][m], 99.9), np.percentile(c["r2"][m], 1), m.sum()))
    print(f"  {lo:3d}-{hi:<3d}  | {r[0][0]:5.1f} -> {r[1][0]:5.1f} | {r[0][1]:6.1f} -> {r[1][1]:6.1f} | {r[0][2]:6.1f} -> {r[1][2]:6.1f} | {r[0][3]:.2f} -> {r[1][3]:.2f} | n {r[0][4]} -> {r[1][4]}")
print("\ntop of view and band limit at 5 cm, ENCLOSURE ON (sensor height measured):")
for bb in (0, 15, 30, 45, 60):
    for s in ((1, -1) if bb else (1,)):
        m = np.abs((b["az"]-s*bb+180) % 360-180) < 1.5; e = np.percentile(b["el"][m], 99.9)
        print(f"   {s*bb:+4d} deg top {e:6.2f}, band limit 5 cm {(b['h']-.05)/math.tan(math.radians(-e)) if e < 0 else float('inf'):5.2f} m, 7 cm {(b['h']-.07)/math.tan(math.radians(-e)) if e < 0 else float('inf'):5.2f} m")
