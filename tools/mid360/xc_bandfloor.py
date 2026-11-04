"""Does a lower band floor paint phantoms? Run the real grid at 7, 5, 4 and 3 cm on the
real drive. A floor that leaks shows as more near hits and more time inside the stop."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2])
RE.SENSOR_FORWARD_OFFSET_M = .095; FP.LIDAR_HEIGHT_M = .30
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
ang = np.array(FAN.all_angles_rad()); arc = [i for i, x in enumerate(ang) if abs(math.degrees(x)) <= 45]
far_self = {}
print("zmin  occupied cells p50 | arc<0.30 m % | nearest fan ray p5/p50 | new cells ever | first-seen ahead 0-15 p50/max, n")
for zmin in (.07, .05, .04, .03, .02):
    grid = RE.OccupancyGridV2(z_min=zmin, z_max=R1.BAND_Z_MAX); floor = FP.FloorPlane(); rays = []; occs = []; ever = set(); fa = []
    for k in range(len(sizes)):
        i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
        yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+math.radians(-1.5); c, s = math.cos(yaw), math.sin(yaw)
        x = xyz[0]-(.1165*c+.022*s); y = xyz[1]-(.1165*s-.022*c)
        P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T
        floor.update(P, (x, y), sensor_z=float(xyz[2]))
        if not floor.ready:
            continue
        P[:, 2] = floor.height_above(P)
        grid.update(P.astype(np.float32), (x, y), yaw)
        r, v = grid.extract_rays_v2((x, y), yaw, tuple(ang)); rays.append(r)
        occ = grid.occupied_mask(); occs.append(occ.sum()); iy, ix = np.nonzero(occ); sx, sy = grid._sensor_xy((x, y), yaw)
        for a_, b_ in zip((ix+grid._ox).tolist(), (iy+grid._oy).tolist()):
            if (a_, b_) not in ever:
                ever.add((a_, b_)); wx, wy = (a_+.5)*.05, (b_+.5)*.05; th = math.atan2(wy-sy, wx-sx)-yaw; th = math.atan2(math.sin(th), math.cos(th))
                if abs(math.degrees(th)) < 15 and k > 30:
                    fa.append(math.hypot(wx-sx, wy-sy))
        if zmin == .07:
            bm = (P[:, 2] >= .07) & (P[:, 2] <= .48)
            fx = (P[bm, 0]-x)*c+(P[bm, 1]-y)*s; fy = -(P[bm, 0]-x)*s+(P[bm, 1]-y)*c; rr = np.hypot(fx, fy); nb = (rr >= .17) & (rr < .32)
            for kk in set(zip(np.floor(fx[nb]/.05).astype(int).tolist(), np.floor(fy[nb]/.05).astype(int).tolist())):
                far_self[kk] = far_self.get(kk, 0)+1
        grid.clear_swept((x, y), yaw)
    r = np.array(rays); n = len(r)
    print(f"{zmin:.2f}  {np.median(occs):7.0f} | {100*(r[:, arc].min(1) < .30).mean():5.1f} | {np.percentile(r[:, :FAN.N_FAN].min(1), 5):.2f} {np.median(r[:, :FAN.N_FAN].min(1)):.2f} | {len(ever):6d} | {np.median(fa) if fa else float('nan'):.2f} {max(fa) if fa else float('nan'):.2f} n {len(fa)}")
    if zmin == .07:
        top = sorted(far_self.items(), key=lambda kv: -kv[1])[:8]
        print("     robot-frame cells 17-32 cm from the turning point hit in band, % of scans:", [(kk[0]*5+2.5, kk[1]*5+2.5, round(100*v/n)) for kk, v in top])
