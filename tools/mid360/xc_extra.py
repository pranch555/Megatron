"""From existing data only: estimator repeatability, real near-field reach, the robot's
own outline, and range scale inferred from odometry against the wheels."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import floor_plane as FP
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2]); FP.LIDAR_HEIGHT_M = .30
a, b = rep["odom"], drv["odom"]; i = np.searchsorted(b[:, 1], a[:, 1]).clip(0, len(b)-1); ok = np.abs(b[i, 1]-a[:, 1]) < .002
pa, pb = a[ok, 2:5], b[i[ok], 2:5]; ca, cb = pa.mean(0), pb.mean(0)
U, S, Vt = np.linalg.svd((pa-ca).T @ (pb-cb)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); Rk = Vt.T @ D @ U.T
e = np.linalg.norm((pa-ca) @ Rk.T+cb-pb, axis=1); ang = math.degrees(math.acos((np.trace(Rk)-1)/2))
print("two FAST-LIO runs on the same data, after a rigid fit: rotation between frames %.2f deg, residual cm p50 %.2f p95 %.2f max %.2f" % (ang, np.median(e)*100, np.percentile(e, 95)*100, e.max()*100))
imu = drv["imu"]; ac = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = ac/np.linalg.norm(ac)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
floor = FP.FloorPlane(); near = []; cells = {}; hist = []; moving = 0
for k in range(len(sizes)):
    i_ = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i_, 2:5]
    yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i_, 5:9]) @ R.T)+math.radians(-1.5); c, s = math.cos(yaw), math.sin(yaw)
    x = xyz[0]-(.1165*c+.022*s); y = xyz[1]-(.1165*s-.022*c)
    P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T; floor.update(P, (x, y), sensor_z=float(xyz[2]))
    if not floor.ready:
        continue
    P[:, 2] = floor.height_above(P); hist.append((x, y, yaw))
    fx = (P[:, 0]-x)*c+(P[:, 1]-y)*s; fy = -(P[:, 0]-x)*s+(P[:, 1]-y)*c
    # real in-band returns close to the LiDAR, outside the rear body, forward half
    lx, ly = fx-.095, fy; rl = np.hypot(lx, ly); br = np.degrees(np.arctan2(ly, lx)); bm = (P[:, 2] >= .07) & (P[:, 2] <= .48)
    near.append(np.stack([rl[bm & (rl < .6)], br[bm & (rl < .6)], P[bm & (rl < .6), 2]], 1))
    if len(hist) > 10:
        x0, y0, y00 = hist[-11]
        if math.hypot(x-x0, y-y0) > .12 or abs(math.atan2(math.sin(yaw-y00), math.cos(yaw-y00))) > math.radians(25):
            moving += 1; m = (P[:, 2] > .025) & (P[:, 2] < .6) & (np.hypot(fx, fy) < .6)
            for kk in set(zip(np.floor(fx[m]/.025).astype(int).tolist(), np.floor(fy[m]/.025).astype(int).tolist())):
                cells[kk] = cells.get(kk, 0)+1
N = np.concatenate(near)
print("in-band returns close to the LiDAR, by bearing: nearest (p1 of returns) and share of the scans' close returns")
for lo, hi in ((0, 15), (15, 45), (45, 75), (75, 105), (105, 135), (135, 181)):
    m = (np.abs(N[:, 1]) >= lo) & (np.abs(N[:, 1]) < hi)
    print(f"   |b| {lo:3d}-{hi:<3d} n {m.sum():6d}  range p1 {np.percentile(N[m,0],1):.2f} p10 {np.percentile(N[m,0],10):.2f}  height p50 {np.median(N[m,2]):.2f}")
th = [.5, .2, .1]
print("the robot's own outline, 2.5 cm cells hit on >=5/10/20% of moving scans, cm from the turning point (x forward, y left):")
for f in (.20, .10, .05):
    k = np.array([kk for kk, v in cells.items() if v/moving >= f and np.hypot(kk[0]*2.5, kk[1]*2.5) < 35])*2.5+1.25
    if len(k):
        print(f"   >={f*100:.0f}%: n {len(k)}, x {k[:,0].min():.1f}..{k[:,0].max():.1f}, y {k[:,1].min():.1f}..{k[:,1].max():.1f}; rear half width at x<-5: y {k[k[:,0]<-5,1].min():.1f}..{k[k[:,0]<-5,1].max():.1f}")
