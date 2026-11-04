"""Per-scan cost on the control thread on THIS machine: the node's cloud handling
(convert, level, floor fit), then grid.update and ray extraction, as control_node_v3 runs them."""
import sys, math, time
import numpy as np
sys.path.insert(0, "/mnt/ssd/Megatron")
import sensor_fan as FAN, floor_plane as FP, ray_extractor as R1, ray_extractor_v2 as RE
from sensor_geom import quat_to_matrix, yaw_from_matrix
RE.SENSOR_FORWARD_OFFSET_M = .095; FP.LIDAR_HEIGHT_M = .30
drv = np.load("/mnt/ssd/tank_tmp/drive4.npz"); imu = drv["imu"]; a = imu[imu[:, 0] < imu[0, 0]+3, 5:8].mean(0); u = a/np.linalg.norm(a)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); R = np.stack([ex, np.cross(u, ex), u])
ang = tuple(FAN.all_angles_rad())
for label, path, zmin in (("every 3rd, 7 cm", "/mnt/ssd/tank_tmp/xc_drive4_pf3.npz", .07), ("all points, 7 cm", "/mnt/ssd/tank_tmp/xc_drive4_pf1.npz", .07), ("all points, 4 cm", "/mnt/ssd/tank_tmp/xc_drive4_pf1.npz", .04)):
    rep = np.load(path); pts, sizes, stamps, od = rep["pts"], rep["sizes"], rep["stamps"], rep["odom"]; ends = np.cumsum(sizes); starts = ends-sizes
    grid = RE.OccupancyGridV2(z_min=zmin, z_max=R1.BAND_Z_MAX); floor = FP.FloorPlane(); T = []
    for k in range(min(len(sizes), 900)):
        i = np.argmin(np.abs(od[:, 1]-stamps[k])); xyz = R @ od[i, 2:5]
        yaw = yaw_from_matrix(R @ quat_to_matrix(*od[i, 5:9]) @ R.T)+math.radians(-1.5); c, s = math.cos(yaw), math.sin(yaw)
        x = xyz[0]-(.1165*c+.022*s); y = xyz[1]-(.1165*s-.022*c)
        t0 = time.perf_counter()
        P = pts[starts[k]:ends[k]].astype(np.float32).copy() @ R.T.astype(np.float32)
        floor.update(P, (x, y), sensor_z=float(xyz[2]))
        if not floor.ready:
            continue
        P[:, 2] = floor.height_above(P)
        t1 = time.perf_counter()
        grid.update(P, (x, y), yaw); t2 = time.perf_counter()
        grid.extract_rays_v2((x, y), yaw, ang); t3 = time.perf_counter()
        grid.clear_swept((x, y), yaw); T.append((t1-t0, t2-t1, t3-t2, t3-t0))
    T = np.array(T)*1e3
    print(f"{label:18s} points p50 {np.median(sizes):6.0f} | cloud+floor p50 {np.median(T[:,0]):5.1f} p95 {np.percentile(T[:,0],95):5.1f} | grid p50 {np.median(T[:,1]):5.1f} p95 {np.percentile(T[:,1],95):5.1f} | rays p50 {np.median(T[:,2]):4.1f} | TOTAL p50 {np.median(T[:,3]):5.1f} p95 {np.percentile(T[:,3],95):5.1f} max {T[:,3].max():5.1f} ms (control period 20 ms)")
