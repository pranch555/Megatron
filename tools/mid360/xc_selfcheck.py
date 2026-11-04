"""Is the robot seeing itself? A world object cannot stay still in the robot frame
while the robot moves, so count robot-frame hits on MOVING scans only."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import floor_plane as FP
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2]); FP.LIDAR_HEIGHT_M = .30
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
floor = FP.FloorPlane(); poses = []; bands = {z: {} for z in (.07, .04)}; moving = 0; prev = None; hist = []
for k in range(len(sizes)):
    i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
    yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+math.radians(-1.5); c, s = math.cos(yaw), math.sin(yaw)
    x = xyz[0]-(.1165*c+.022*s); y = xyz[1]-(.1165*s-.022*c)
    P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T
    floor.update(P, (x, y), sensor_z=float(xyz[2]))
    if not floor.ready:
        continue
    P[:, 2] = floor.height_above(P)
    hist.append((x, y, yaw))
    if len(hist) < 11:
        continue
    x0, y0, y00 = hist[-11]
    mv = math.hypot(x-x0, y-y0) > .12 or abs(math.atan2(math.sin(yaw-y00), math.cos(yaw-y00))) > math.radians(25)
    if not mv:
        continue
    moving += 1
    fx = (P[:, 0]-x)*c+(P[:, 1]-y)*s; fy = -(P[:, 0]-x)*s+(P[:, 1]-y)*c; rr = np.hypot(fx, fy)
    for z, tab in bands.items():
        m = (P[:, 2] >= z) & (P[:, 2] <= .48) & (rr < .45)
        for kk in set(zip(np.floor(fx[m]/.05).astype(int).tolist(), np.floor(fy[m]/.05).astype(int).tolist())):
            tab[kk] = tab.get(kk, 0)+1
print("moving scans", moving, "of", len(sizes))
for z, tab in bands.items():
    print(f"band floor {z*100:.0f} cm: robot-frame cells hit on >=4% of moving scans, split by the 0.20 m self filter (cell centre fwd,left cm, %):")
    ins = [(k[0]*5+2.5, k[1]*5+2.5, round(100*v/moving)) for k, v in sorted(tab.items(), key=lambda kv: -kv[1]) if v/moving >= .04 and math.hypot(k[0]*5+2.5, k[1]*5+2.5) < 20]
    out = [(k[0]*5+2.5, k[1]*5+2.5, round(100*v/moving)) for k, v in sorted(tab.items(), key=lambda kv: -kv[1]) if v/moving >= .04 and math.hypot(k[0]*5+2.5, k[1]*5+2.5) >= 20]
    print("   inside  0.20 m:", len(ins), "cells, top", ins[:8]); print("   OUTSIDE 0.20 m:", len(out), "cells", out[:24])
