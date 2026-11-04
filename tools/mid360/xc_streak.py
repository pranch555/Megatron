"""Is the right-rear streak a real thing or a grazing-edge artefact? Look at it from the
LiDAR: a physical wire has its own direction; an edge artefact lies along one bearing,
spread in range. Then compare masks in the real grid, including one defined by bearing."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2])
LID, IMU_F, IMU_L, YO = .101, .123, -.020, math.radians(-2.0); RE.SENSOR_FORWARD_OFFSET_M = LID; FP.LIDAR_HEIGHT_M = .30
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
ang = np.array(FAN.all_angles_rad()); arc = [i for i, x in enumerate(ang) if abs(math.degrees(x)) <= 45]
def frames():
    fl = FP.FloorPlane(); hist = []
    for k in range(len(sizes)):
        i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
        yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+YO; c, s = math.cos(yaw), math.sin(yaw)
        x = xyz[0]-(IMU_F*c-IMU_L*s); y = xyz[1]-(IMU_F*s+IMU_L*c)
        P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T; fl.update(P, (x, y), sensor_z=float(xyz[2]))
        if not fl.ready:
            continue
        P[:, 2] = fl.height_above(P); fx = (P[:, 0]-x)*c+(P[:, 1]-y)*s; fy = -(P[:, 0]-x)*s+(P[:, 1]-y)*c
        hist.append((x, y, yaw)); mv = False
        if len(hist) > 10:
            x0, y0, y00 = hist[-11]; mv = math.hypot(x-x0, y-y0) > .12 or abs(math.atan2(math.sin(yaw-y00), math.cos(yaw-y00))) > math.radians(25)
        yield k, P, fx, fy, x, y, yaw, mv
S = []; nm = 0
for k, P, fx, fy, x, y, yaw, mv in frames():
    if not mv:
        continue
    nm += 1; lx = fx-LID; rl = np.hypot(lx, fy); br = np.degrees(np.arctan2(fy, lx)); m = (P[:, 2] >= .05) & (P[:, 2] <= .48) & (np.abs(br) > 120) & (rl < .7)
    S.append(np.stack([br[m], rl[m], P[m, 2]], 1))
S = np.concatenate(S)
print(f"in-band returns behind the LiDAR on {nm} moving scans, bearing from the LiDAR, count per scan and range:")
for lo in range(120, 180, 5):
    for sgn, nm_ in ((-1, "right"), (1, "left ")):
        m = (sgn*S[:, 0] >= lo) & (sgn*S[:, 0] < lo+5)
        if m.sum() > 5:
            q = np.percentile(S[m, 1], [5, 50, 95]); z = np.percentile(S[m, 2], [5, 50, 95])
            print(f"   {nm_} {lo:3d}-{lo+5:<3d}: {m.sum()/nm:7.2f} per scan, range {q[0]:.2f} {q[1]:.2f} {q[2]:.2f} m, height {z[0]:.2f} {z[1]:.2f} {z[2]:.2f} m")
def run(label, zmin, drop):
    grid = RE.OccupancyGridV2(z_min=zmin, z_max=R1.BAND_Z_MAX)
    rays = []; val = []; near = []
    for k, P, fx, fy, x, y, yaw, mv in frames():
        if drop is not None:
            P = P[~drop(fx, fy, P)]
        grid.update(P.astype(np.float32), (x, y), yaw); r, v = grid.extract_rays_v2((x, y), yaw, tuple(ang)); rays.append(r); val.append(v)
        j = arc[int(np.argmin(r[arc]))]
        if r[j] < .30:
            sx, sy = grid._sensor_xy((x, y), yaw); hx = sx+r[j]*math.cos(yaw+ang[j]); hy = sy+r[j]*math.sin(yaw+ang[j])
            d = np.hypot(P[:, 0]-hx, P[:, 1]-hy); inb = (d < .05) & (P[:, 2] >= zmin) & (P[:, 2] <= .48)
            near.append((k, r[j], math.degrees(ang[j]), inb.sum(), mv, np.median(P[inb, 2]) if inb.any() else np.nan))
        grid.clear_swept((x, y), yaw)
    r = np.array(rays); v = np.array(val); a0 = np.abs(np.degrees(ang)); A = np.array(near) if near else np.zeros((0, 6))
    live = 100*(A[:, 3] > 0).mean() if len(A) else 0
    print(f"   {label:26s} {zmin*100:.0f} cm | under 0.30 m {100*(r[:, arc].min(1) < .30).mean():5.1f}% | under 0.20 m {100*(r[:, arc].min(1) < .20).mean():4.1f}% | nearest fan p5 {np.percentile(r[:, :FAN.N_FAN].min(1), 5):.2f} | ahead valid {100*v[:, a0 <= 15].mean():4.1f}% | near hits with a live return {live:3.0f}%, moving {100*A[:, 4].mean() if len(A) else 0:3.0f}%")
    return A
print("masks in the real grid, all points:")
wedge = lambda fx, fy, P: (np.abs(np.degrees(np.arctan2(fy, fx-LID))) >= 145) & (np.hypot(fx-LID, fy) < .60)
wedge2 = lambda fx, fy, P: (np.abs(np.degrees(np.arctan2(fy, fx-LID))) >= 140) & (np.hypot(fx-LID, fy) < .80)
rear = lambda fx, fy, P: (fx < 0) & (np.hypot(fx, fy) < .32)
run("no mask", .07, None); run("no mask", .05, None); run("rear half within 32 cm", .05, rear); run("wedge 145+, within 60 cm", .05, wedge); A = run("wedge 140+, within 80 cm", .05, wedge2)
runs = np.split(A, np.nonzero(np.diff(A[:, 0]) > 5)[0]+1) if len(A) else []
print("what is left under 0.30 m with the wedge mask, episode by episode:")
for r_ in runs[:12]:
    print(f"     scan {int(r_[0,0]):4d}-{int(r_[-1,0]):4d}  {0.1*(r_[-1,0]-r_[0,0]+1):4.1f} s  ray min {r_[:,1].min():.2f}  bearing p50 {np.median(r_[:,2]):+4.0f}  live return on {100*(r_[:,3]>0).mean():3.0f}% of scans  height {np.nanmedian(r_[:,5]) if (r_[:,3]>0).any() else float('nan'):.2f}  moving {100*r_[:,4].mean():3.0f}%")
