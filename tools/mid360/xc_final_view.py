"""The enclosure drive with Pranav's chosen sensing: all points, 5 cm floor. Does the LiDAR
still see the AMR? Robot-frame returns on MOVING scans, then masks compared in the real grid.
Geometry from this drive: IMU 12.3 ahead, 2.0 right of the turning point; nose -2.0 deg;
LiDAR 10.1 ahead (IMU minus its known offset); tape says 8.0 ahead of the chassis centre."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2]); out = sys.argv[3]
LID, IMU_F, IMU_L, YO = .101, .123, -.020, math.radians(-2.0); RE.SENSOR_FORWARD_OFFSET_M = LID; FP.LIDAR_HEIGHT_M = .30
BODY = dict(f=.021+.146, r=.021-.146, w=.1016)      # turning-point frame, from the tape and this drive
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
ang = np.array(FAN.all_angles_rad()); arc = [i for i, x in enumerate(ang) if abs(math.degrees(x)) <= 45]
print(f"cloud points p50 {np.median(sizes):.0f}, scans {len(sizes)}")
# 1. pass one: the robot-frame map
floor = FP.FloorPlane(); frames = []; hist = []; cells = {}; moving = 0; H = np.zeros(14); ED = np.array([-.03, -.02, -.01, 0, .01, .02, .03, .04, .05, .06, .07, .10, .20, .48, 3.]); tilts = []; hts = []
for k in range(len(sizes)):
    i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
    yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+YO; c, s = math.cos(yaw), math.sin(yaw)
    x = xyz[0]-(IMU_F*c-IMU_L*s); y = xyz[1]-(IMU_F*s+IMU_L*c)
    P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T; floor.update(P, (x, y), sensor_z=float(xyz[2]))
    if not floor.ready:
        continue
    P[:, 2] = floor.height_above(P); tilts.append(floor.residual_tilt_deg()); hts.append(float(xyz[2])-floor.floor_z_at(x, y))
    fx = (P[:, 0]-x)*c+(P[:, 1]-y)*s; fy = -(P[:, 0]-x)*s+(P[:, 1]-y)*c
    H += np.histogram(P[np.hypot(fx, fy) < 1.2, 2], ED)[0]
    frames.append((k, x, y, yaw)); hist.append((x, y, yaw))
    if len(hist) > 10:
        x0, y0, y00 = hist[-11]
        if math.hypot(x-x0, y-y0) > .12 or abs(math.atan2(math.sin(yaw-y00), math.cos(yaw-y00))) > math.radians(25):
            moving += 1; m = (P[:, 2] >= .05) & (P[:, 2] <= .48) & (np.hypot(fx, fy) < .6)
            for kk in set(zip(np.floor(fx[m]/.025).astype(int).tolist(), np.floor(fy[m]/.025).astype(int).tolist())):
                cells[kk] = cells.get(kk, 0)+1
print("floor fit: refusals %d of %d; residual tilt p50 %.2f p95 %.2f; IMU height p50 %.3f p5 %.3f p95 %.3f" % (floor.refusals, floor.updates+floor.refusals, np.median(tilts), np.percentile(tilts, 95), np.median(hts), np.percentile(hts, 5), np.percentile(hts, 95)))
print("heights within 1.2 m, wood floor:"); tot = H.sum()
for j in range(len(H)):
    print(f"   {ED[j]:+.2f}..{ED[j+1]:+.2f}  {100*H[j]/tot:6.2f}%")
print(f"robot-frame map, moving scans n {moving}, in band 5-48 cm, percent of scans hit, 5 cm blocks (x forward, y left, cm from the turning point). '.' under 3%")
G = {}
for (a_, b_), v in cells.items():
    kk = (int(math.floor((a_+.5)*2.5/5)), int(math.floor((b_+.5)*2.5/5))); G[kk] = max(G.get(kk, 0), 100*v/moving)
print("        y: "+" ".join(f"{(j*5+2.5):+5.1f}" for j in range(-7, 7)))
for i_ in range(6, -9, -1):
    print(f"x {i_*5+2.5:+6.1f}  "+" ".join(f"{G.get((i_, j), 0):5.0f}" if G.get((i_, j), 0) >= 3 else "    ." for j in range(-7, 7)))
print(f"taped body in this frame: front {100*BODY['f']:.1f}, rear {100*BODY['r']:.1f}, half width {100*BODY['w']:.1f} cm")
outside = {k: v for k, v in cells.items() if v/moving >= .05 and not (BODY['r']-.03 <= (k[0]+.5)*.025 <= BODY['f']+.03 and abs((k[1]+.5)*.025) <= BODY['w']+.03) and math.hypot((k[0]+.5)*.025, (k[1]+.5)*.025) < .32}
print("2.5 cm cells hit on >=5% of moving scans, outside the taped body + 3 cm and within 32 cm:", sorted([(round((k[0]+.5)*2.5, 1), round((k[1]+.5)*2.5, 1), round(100*v/moving)) for k, v in outside.items()], key=lambda t: -t[2])[:14])
# 2. pass two: masks in the real grid
def run(mask, zmin=.05):
    grid = RE.OccupancyGridV2(z_min=zmin, z_max=R1.BAND_Z_MAX); fl = FP.FloorPlane(); rays = []; val = []; ever = set(); fa = {}
    if mask != "radius":
        grid.self_radius = 0.0
    for k in range(len(sizes)):
        i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
        yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+YO; c, s = math.cos(yaw), math.sin(yaw)
        x = xyz[0]-(IMU_F*c-IMU_L*s); y = xyz[1]-(IMU_F*s+IMU_L*c)
        P = pts[starts[k]:ends[k]].astype(np.float64) @ R.T; fl.update(P, (x, y), sensor_z=float(xyz[2]))
        if not fl.ready:
            continue
        P[:, 2] = fl.height_above(P)
        fx = (P[:, 0]-x)*c+(P[:, 1]-y)*s; fy = -(P[:, 0]-x)*s+(P[:, 1]-y)*c
        if mask.startswith("box"):
            m_ = float(mask[3:])/100
            P = P[~((fx >= BODY['r']-m_) & (fx <= BODY['f']+m_) & (np.abs(fy) <= BODY['w']+m_))]
        grid.update(P.astype(np.float32), (x, y), yaw); r, v = grid.extract_rays_v2((x, y), yaw, tuple(ang)); rays.append(r); val.append(v)
        occ = grid.occupied_mask(); iy, ix = np.nonzero(occ); sx, sy = grid._sensor_xy((x, y), yaw)
        for a_, b_ in zip((ix+grid._ox).tolist(), (iy+grid._oy).tolist()):
            if (a_, b_) not in ever:
                ever.add((a_, b_)); wx, wy = (a_+.5)*.05, (b_+.5)*.05; th = math.atan2(wy-sy, wx-sx)-yaw; th = abs(math.degrees(math.atan2(math.sin(th), math.cos(th))))
                if k > 30:
                    fa.setdefault(int(min(th, 179)//15)*15, []).append(math.hypot(wx-sx, wy-sy))
        grid.clear_swept((x, y), yaw)
    r = np.array(rays); v = np.array(val); a0 = np.abs(np.degrees(ang)); q = fa.get(0, [float("nan")]); q3 = fa.get(30, [float("nan")])
    print(f"   {mask:7s} zmin {zmin*100:.0f} | under 0.30 m {100*(r[:, arc].min(1) < .30).mean():5.1f}% | under 0.20 m {100*(r[:, arc].min(1) < .20).mean():5.1f}% | nearest fan p5 {np.percentile(r[:, :FAN.N_FAN].min(1), 5):.2f} | ahead valid {100*v[:, a0 <= 15].mean():5.1f}% | first seen ahead p50 {np.median(q):.2f} max {np.max(q):.2f} n {len(q)} | 30-45 p50 {np.median(q3):.2f}")
    return r, v
print("in the real grid, all points:")
run("radius", .07); run("radius"); run("box0"); run("box3"); R5, V5 = run("box5")
np.savez(out, rays=R5, valid=V5, angles=ang)
