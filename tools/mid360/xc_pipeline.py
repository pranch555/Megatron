"""The real drive through the REAL floor fit, occupancy grid and ray extraction.
Nothing here is reimplemented except the node's _odom/_cb arithmetic, copied from
control_node_v2.Ros2SourceV2 with Mid-360 calibration values in place of the L2's.
Args: replay_npz drive_npz mode out   mode = shipped | floor_anchor"""
import sys, math, time
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
rep = np.load(sys.argv[1]); drv = np.load(sys.argv[2]); mode = sys.argv[3]; out = sys.argv[4]
LIDAR_FWD, IMU_FWD, IMU_LEFT, YAW_OFF, IMU_H = 0.095, 0.1165, -0.0220, math.radians(-1.5), 0.30
RE.SENSOR_FORWARD_OFFSET_M = LIDAR_FWD
FP.LIDAR_HEIGHT_M = IMU_H       # the anchor reads /Odometry z, which is the IMU's height
imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); ey = np.cross(u, ex)
R = np.stack([ex, ey, u])
print("level rotation up", u.round(3), "det %.3f" % np.linalg.det(R))
pts, sizes, stamps = rep["pts"], rep["sizes"], rep["stamps"]; od = rep["odom"]
ends = np.cumsum(sizes); starts = ends-sizes
class G(RE.OccupancyGridV2):
    pass
if mode == "floor_anchor":
    def vis(self, points, robot_xy, yaw):
        p = np.asarray(points, np.float32); sx, sy = self._sensor_xy(robot_xy, yaw)
        dx, dy = p[:, 0]-sx, p[:, 1]-sy; rng = np.hypot(dx, dy); z = p[:, 2]
        rr = (p[:, 0]-robot_xy[0])**2+(p[:, 1]-robot_xy[1])**2
        ok = (rng >= RE.SENSOR_DEAD_ZONE_M) & (rr >= self.self_radius**2)
        band = ok & (z >= self.z_min) & (z <= self.z_max)
        flr = ok & (np.abs(z) < 0.03)
        az = np.arctan2(dy, dx); b = np.clip(np.floor((az+math.pi)/(2*math.pi)*RE.MARK_BINS).astype(np.int64), 0, RE.MARK_BINS-1)
        near = np.full(RE.MARK_BINS, np.inf, np.float32); np.minimum.at(near, b[band], rng[band].astype(np.float32))
        far = np.full(RE.MARK_BINS, -np.inf, np.float32); np.maximum.at(far, b[flr], rng[flr].astype(np.float32))
        stop = np.where(np.isfinite(near), near, np.where(far > 0, far, np.inf))
        live = np.isfinite(stop)
        if not live.any():
            return None, None
        ang = self._bin_mid[live]; stop = np.minimum(stop[live], RE.MARK_MAX_M); t = self._t
        px = sx+np.cos(ang)[:, None]*t[None, :]; py = sy+np.sin(ang)[:, None]*t[None, :]
        ix, iy, inside = self._cells(px, py)
        reached = inside & (t[None, :] <= stop[:, None]+0.5*self.res)
        seen = reached & (t[None, :] >= RE.SENSOR_DEAD_ZONE_M); fade = reached & (t[None, :] >= RE.RAY_MIN_M)
        o = np.zeros((self.n, self.n), bool); o[iy[seen], ix[seen]] = True
        f = np.zeros((self.n, self.n), bool); f[iy[fade], ix[fade]] = True
        return o, f
    G._visibility = vis
grid = G(z_min=R1.BAND_Z_MIN, z_max=R1.BAND_Z_MAX)
floor = FP.FloorPlane()
ang = np.array(FAN.all_angles_rad()); Rr, Vv, poses, tilts, heights, conf, used = [], [], [], [], [], [], []
hist_edges = np.array([-.10, -.05, -.03, -.02, -.01, 0, .01, .02, .03, .04, .05, .06, .07, .10, .20, .48, 3.0]); H = np.zeros(len(hist_edges)-1)
H_far = H.copy()
ever = set(); firsts = []
selfcells = {}; t0 = time.time()
for k in range(len(sizes)):
    p = pts[starts[k]:ends[k]].astype(np.float64)
    i = np.argmin(np.abs(od[:, 1]-stamps[k]))
    q = od[i, 5:9]; xyz = R @ od[i, 2:5]
    Rc = R @ quat_to_matrix(*q) @ R.T; yaw_s = yaw_from_matrix(Rc); yaw = yaw_s+YAW_OFF
    c, s = math.cos(yaw), math.sin(yaw)
    x = xyz[0]-(IMU_FWD*c-IMU_LEFT*s); y = xyz[1]-(IMU_FWD*s+IMU_LEFT*c)
    P = p @ R.T
    floor.update(P, (x, y), sensor_z=float(xyz[2]))
    if not floor.ready:
        continue
    P[:, 2] = floor.height_above(P)
    rr = np.hypot(P[:, 0]-x, P[:, 1]-y)
    H += np.histogram(P[rr < 1.0, 2], hist_edges)[0]; H_far += np.histogram(P[(rr >= 1.0) & (rr < 3.0), 2], hist_edges)[0]
    used.append(grid.update(P.astype(np.float32), (x, y), yaw))
    rays, valid = grid.extract_rays_v2((x, y), yaw, tuple(ang))
    Rr.append(rays); Vv.append(valid); poses.append((stamps[k], x, y, yaw)); tilts.append(floor.residual_tilt_deg()); conf.append(floor.confidence())
    heights.append(float(xyz[2])-floor.floor_z_at(x, y))
    occ = grid.occupied_mask(); iy, ix = np.nonzero(occ)
    sx, sy = grid._sensor_xy((x, y), yaw); res = grid.res
    wx, wy = (ix+grid._ox+.5)*res, (iy+grid._oy+.5)*res
    for a_, b_, wx_, wy_ in zip(ix+grid._ox, iy+grid._oy, wx, wy):
        key = (int(a_), int(b_))
        if key not in ever:
            ever.add(key); d = math.hypot(wx_-sx, wy_-sy); th = math.atan2(wy_-sy, wx_-sx)-yaw
            firsts.append((stamps[k], d, math.degrees(math.atan2(math.sin(th), math.cos(th)))))
    bm = (P[:, 2] >= .07) & (P[:, 2] <= .48) & (rr < .6)
    fx = (P[bm, 0]-x)*c+(P[bm, 1]-y)*s; fy = -(P[bm, 0]-x)*s+(P[bm, 1]-y)*c
    for kk in set(zip(np.floor(fx/.05).astype(int).tolist(), np.floor(fy/.05).astype(int).tolist())):
        selfcells[kk] = selfcells.get(kk, 0)+1
    grid.clear_swept((x, y), yaw)
Rr, Vv = np.array(Rr), np.array(Vv); poses = np.array(poses); firsts = np.array(firsts)
n = len(Rr); print(f"mode {mode}: {n} scans, {time.time()-t0:.0f} s; points in cloud p50 {np.median(sizes):.0f}; used per scan p50 {np.median(used):.0f}")
print("floor fit: refusals %d, updates %d, reacq %d, residual tilt p50 %.2f p95 %.2f deg; confidence p50 %.2f; IMU height above floor p50 %.3f p5 %.3f p95 %.3f" % (floor.refusals, floor.updates, floor.reacquisitions, np.median(tilts), np.percentile(tilts, 95), np.median(conf), np.median(heights), np.percentile(heights, 5), np.percentile(heights, 95)))
print("heights of all returns, per bin, share of each range class:")
for j in range(len(H)):
    print(f"   {hist_edges[j]:+.2f}..{hist_edges[j+1]:+.2f} m   <1 m {100*H[j]/H.sum():6.2f}%   1-3 m {100*H_far[j]/H_far.sum():6.2f}%   per scan {H[j]/n:7.1f} / {H_far[j]/n:7.1f}")
adeg = np.abs(np.degrees(ang))
groups = [("ahead 0-15", adeg <= 15), ("15-30", (adeg > 15) & (adeg <= 30)), ("30-45", (adeg > 30) & (adeg <= 45)), ("45-60", (adeg > 45) & (adeg <= 60)), ("60-75", (adeg > 60) & (adeg <= 75)), ("rear 75-120", (adeg > 75) & (adeg <= 120)), ("rear 120-150", (adeg > 120) & (adeg <= 150)), ("rear 150-180", adeg > 150)]
print("rays by direction: valid %, hit something %, range of hits p10/p50/p90")
for name, m in groups:
    r = Rr[:, m]; v = Vv[:, m]; hit = r < 2.999
    q = np.percentile(r[hit], [10, 50, 90]) if hit.any() else [float("nan")]*3
    print(f"   {name:14s} valid {100*v.mean():5.1f}%  hit {100*hit.mean():5.1f}%  hits r {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}")
print("first time a cell became occupied: range from the LiDAR by bearing, after the first 3 s")
fm = firsts[firsts[:, 0] > firsts[0, 0]+3]
for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 135), (135, 181)):
    m = (np.abs(fm[:, 2]) >= lo) & (np.abs(fm[:, 2]) < hi)
    if m.sum():
        print(f"   |bearing| {lo:3d}-{hi:<3d}  n {m.sum():5d}  r p10 {np.percentile(fm[m,1],10):.2f} p50 {np.percentile(fm[m,1],50):.2f} p90 {np.percentile(fm[m,1],90):.2f} max {fm[m,1].max():.2f}")
arc = np.array([i for i, a_ in enumerate(ang) if abs(math.degrees(a_)) <= 45])
print("safety arc under 0.30 m: %.1f%% of scans; nearest fan ray p5 %.2f p50 %.2f" % (100*(Rr[:, arc].min(1) < .30).mean(), np.percentile(Rr[:, :FAN.N_FAN].min(1), 5), np.percentile(Rr[:, :FAN.N_FAN].min(1), 50)))
top = sorted(selfcells.items(), key=lambda kv: -kv[1])[:14]
print("robot-frame cells hit most often in band, whole drive (fwd,left cm: % of scans):")
print("   ", [(k[0]*5+2.5, k[1]*5+2.5, round(100*v/n)) for k, v in top])
np.savez(out, rays=Rr, valid=Vv, poses=poses, firsts=firsts, angles=ang)
