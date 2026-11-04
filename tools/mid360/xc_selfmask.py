"""If the near hits come from the robot's own rear corners being painted into the map,
masking those returns must remove them while leaving what is ahead untouched.
Mask: robot-frame points behind the turning point within 0.32 m. Nothing else changes."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
drv = np.load(sys.argv[1]); RE.SENSOR_FORWARD_OFFSET_M = .095; FP.LIDAR_HEIGHT_M = .30
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
ang = np.array(FAN.all_angles_rad()); arc = [i for i, x in enumerate(ang) if abs(math.degrees(x)) <= 45]
print("cloud        band  mask | under 0.30 m %  nearest fan p5  under 0.20 m %  occupied cells p50 | first seen ahead 0-15 p50 max n | 30-45 p50")
for label, path in (("every 3rd", sys.argv[2]), ("all points", sys.argv[3])):
    rep = np.load(path); pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
    for zmin in (.07, .05, .04):
        for mask in (False, True):
            grid = RE.OccupancyGridV2(z_min=zmin, z_max=R1.BAND_Z_MAX); floor = FP.FloorPlane(); rays = []; occ_n = []; ever = set(); fa = []; fb = []
            for k in range(len(sizes)):
                i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
                yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+math.radians(-1.5); c, s = math.cos(yaw), math.sin(yaw)
                x = xyz[0]-(.1165*c+.022*s); y = xyz[1]-(.1165*s-.022*c)
                P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T; floor.update(P, (x, y), sensor_z=float(xyz[2]))
                if not floor.ready:
                    continue
                P[:, 2] = floor.height_above(P)
                if mask:
                    fx = (P[:, 0]-x)*c+(P[:, 1]-y)*s; fy = -(P[:, 0]-x)*s+(P[:, 1]-y)*c
                    P = P[~((fx < 0.0) & (np.hypot(fx, fy) < .32))]
                grid.update(P.astype(np.float32), (x, y), yaw); r, v = grid.extract_rays_v2((x, y), yaw, tuple(ang)); rays.append(r)
                occ = grid.occupied_mask(); occ_n.append(occ.sum()); iy, ix = np.nonzero(occ); sx, sy = grid._sensor_xy((x, y), yaw)
                for a_, b_ in zip((ix+grid._ox).tolist(), (iy+grid._oy).tolist()):
                    if (a_, b_) not in ever:
                        ever.add((a_, b_)); wx, wy = (a_+.5)*.05, (b_+.5)*.05; th = math.atan2(wy-sy, wx-sx)-yaw; th = abs(math.degrees(math.atan2(math.sin(th), math.cos(th))))
                        if k > 30 and th < 15:
                            fa.append(math.hypot(wx-sx, wy-sy))
                        if k > 30 and 30 <= th < 45:
                            fb.append(math.hypot(wx-sx, wy-sy))
                grid.clear_swept((x, y), yaw)
            r = np.array(rays)
            print(f"{label:11s} {zmin*100:3.0f}cm  {'yes' if mask else ' no'} | {100*(r[:, arc].min(1) < .30).mean():6.1f}  {np.percentile(r[:, :FAN.N_FAN].min(1), 5):8.2f}  {100*(r[:, arc].min(1) < .20).mean():8.1f}  {np.median(occ_n):8.0f} | {np.median(fa) if fa else float('nan'):5.2f} {max(fa) if fa else float('nan'):5.2f} {len(fa):4d} | {np.median(fb) if fb else float('nan'):5.2f}")
