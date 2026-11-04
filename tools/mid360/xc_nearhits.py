"""When the forward arc reads under 0.30 m: which cells, how tall, and do they stay put in
the WORLD (real object) or in the ROBOT frame (itself), or flicker (floor tail)?"""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2]); RE.SENSOR_FORWARD_OFFSET_M = .095; FP.LIDAR_HEIGHT_M = .30
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
ang = np.array(FAN.all_angles_rad()); arc = np.array([i for i, x in enumerate(ang) if abs(math.degrees(x)) <= 45])
grid = RE.OccupancyGridV2(z_min=R1.BAND_Z_MIN, z_max=R1.BAND_Z_MAX); floor = FP.FloorPlane(); rows = []; hist = []
for k in range(len(sizes)):
    i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
    yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+math.radians(-1.5); c, s = math.cos(yaw), math.sin(yaw)
    x = xyz[0]-(.1165*c+.022*s); y = xyz[1]-(.1165*s-.022*c)
    P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T; floor.update(P, (x, y), sensor_z=float(xyz[2]))
    if not floor.ready:
        continue
    P[:, 2] = floor.height_above(P); grid.update(P.astype(np.float32), (x, y), yaw); hist.append((x, y, yaw))
    r, v = grid.extract_rays_v2((x, y), yaw, tuple(ang)); j = arc[np.argmin(r[arc])]
    if r[j] < .30:
        sx, sy = grid._sensor_xy((x, y), yaw); hx = sx+r[j]*math.cos(yaw+ang[j]); hy = sy+r[j]*math.sin(yaw+ang[j])
        d = np.hypot(P[:, 0]-hx, P[:, 1]-hy); inb = (d < .05) & (P[:, 2] >= .07) & (P[:, 2] <= .48)
        mv = len(hist) > 11 and (math.hypot(x-hist[-11][0], y-hist[-11][1]) > .08 or abs(math.atan2(math.sin(yaw-hist[-11][2]), math.cos(yaw-hist[-11][2]))) > math.radians(15))
        fx = (hx-x)*c+(hy-y)*s; fy = -(hx-x)*s+(hy-y)*c
        rows.append((k, r[j], math.degrees(ang[j]), hx, hy, fx, fy, inb.sum(), np.median(P[inb, 2]) if inb.any() else np.nan, np.max(P[inb, 2]) if inb.any() else np.nan, mv))
    grid.clear_swept((x, y), yaw)
A = np.array(rows, float); n = len(A); print(f"{sys.argv[1].split('/')[-1]}: {n} scans under 0.30 m of {len(sizes)} ({100*n/len(sizes):.1f}%); moving on {100*A[:,10].mean():.0f}% of them")
print("   ray reading p10 %.2f p50 %.2f; under 0.20 m: %d scans" % (*np.percentile(A[:, 1], [10, 50]), (A[:, 1] < .2).sum()))
wc = {tuple(q) for q in np.floor(A[:, 3:5]/.05).astype(int).tolist()}; rc = {tuple(q) for q in np.floor(A[:, 5:7]/.05).astype(int).tolist()}
print("   distinct WORLD cells %d, distinct ROBOT-frame cells %d; returns near the hit this scan p50 %.0f, none at all on %.0f%% of scans; their height p50 %.3f, max p50 %.3f" % (len(wc), len(rc), np.median(A[:, 7]), 100*(A[:, 7] == 0).mean(), np.nanmedian(A[:, 8]), np.nanmedian(A[:, 9])))
runs = np.split(A[:, 0], np.nonzero(np.diff(A[:, 0]) > 5)[0]+1); print("   episodes %d, seconds each p50 %.1f max %.1f, start scans %s" % (len(runs), np.median([.1*(r[-1]-r[0]+1) for r in runs]), max(.1*(r[-1]-r[0]+1) for r in runs), [int(r[0]) for r in runs][:14]))
for r_ in runs[:10]:
    m = (A[:, 0] >= r_[0]) & (A[:, 0] <= r_[-1]); print("     scan %4d-%4d  ray min %.2f, bearing p50 %+4.0f, world cell spread %.2f m, in-band returns p50 %.0f, height p50 %.3f, moving %.0f%%" % (r_[0], r_[-1], A[m, 1].min(), np.median(A[m, 2]), np.hypot(*np.ptp(A[m, 3:5], axis=0)), np.median(A[m, 7]), np.nanmedian(A[m, 8]) if (A[m, 7] > 0).any() else float("nan"), 100*A[m, 10].mean()))
