import sys, math
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import numpy as np, sensor_fan as F
print("rear sector centres", [round(d, 1) for d in F.REAR_DEG])
for fov in (200, 270, 300, 320, 340):
    idx = [j for j, d in enumerate(F.REAR_DEG) if 0.5*fov < d < 360-0.5*fov]
    print(f"  live FOV {fov}: rear-blind sectors {len(idx)} of {F.N_REAR}" + ("   <- sensor_fan assert len >= 2 FAILS at import" if len(idx) < 2 else ""))
c, s = math.cos(math.radians(14.4)), math.sin(math.radians(14.4))
T = np.array((-0.011, -0.02329, 0.04412)); imu = -T
ax = np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]])  # sensor x, y, z axes in chassis frame, inverted, nose 14.4 down
v = imu @ ax
print("IMU relative to the LiDAR origin, chassis frame: forward %.4f left %.4f up %.4f" % tuple(v))
for a, l in ((.110, -.021), (.123, -.023)):
    print(f"  pivot fit {a*100:.1f} ahead {l*100:.1f} left (that is the IMU) -> LiDAR origin {100*(a-v[0]):.1f} ahead, {100*(l-v[1]):+.1f} left of the turning point")
print("  LiDAR height 0.260 + IMU up %.3f = %.3f; replay measured /Odometry height above floor 0.301" % (v[2], .26+v[2]))
d = np.load(sys.argv[1]); L = d["log"]; W = float(d["wall_minus_log"]); od = d["odom"]; imu_ = d["imu"]
print("pose: gaps ms p50 %.0f p95 %.0f max %.0f; rate %.2f Hz" % (*np.percentile(np.diff(od[:, 0])*1e3, [50, 95]), np.diff(od[:, 0]).max()*1e3, (len(od)-1)/(od[-1, 0]-od[0, 0])))
late = (od[:, 0]-od[:, 1])*1e3; print("pose arrival minus its stamp ms p5 %.0f p50 %.0f p95 %.0f" % tuple(np.percentile(late, [5, 50, 95])))
print("pose age the policy reads with no lead: %.0f to %.0f ms, mean %.0f (arrival + 0..100 ms hold)" % (np.median(late), np.median(late)+100, np.median(late)+50))
print("POSE_LEAD_S 0.24 as shipped would read the pose %.0f to %.0f ms IN THE FUTURE" % (240-np.median(late)-100, 240-np.median(late)))
# wheel distance vs FAST-LIO distance over the first second after a straight start: does the pose trail in a transient?
t = L[:, 0]+W; wl, wr, el, er = L[:, 9], L[:, 10], L[:, 11], L[:, 12]; act = np.abs(wl)+np.abs(wr); out = []
p = od[:, 2:5]; to = od[:, 1]
for i in range(60, len(L)-120):
    if act[i] > 3 and act[i-1] < 1e-3 and act[i-25:i].max() < 1e-3 and abs(wl[i]-wr[i]) < .3 and wl[i] > 1 and np.ptp(act[i:i+60]) < .3:
        t0 = t[i]; res = []
        for dt in (0.3, 0.5, 0.8, 1.2):
            a = np.searchsorted(to, t0); b = np.searchsorted(to, t0+dt)
            if b >= len(p): break
            res.append(np.linalg.norm(p[b]-p[a]))
        m = (t >= t0) & (t <= t0+1.2); ws = np.nan_to_num(.5*(el[m]+er[m]))*.044; dwheel = [np.trapezoid(ws[(t[m] <= t0+dt)], t[m][t[m] <= t0+dt]) for dt in (0.3, 0.5, 0.8, 1.2)]
        out.append((*res, *dwheel))
O = np.array(out)
if len(O):
    print("straight starts n %d: FAST-LIO distance cm at 0.3/0.5/0.8/1.2 s" % len(O), np.round(np.median(O[:, :4], 0)*100, 1), "| encoder distance cm", np.round(np.median(O[:, 4:], 0)*100, 1))
yg = imu_[:, 2:5]; a = imu_[imu_[:, 0] < imu_[0, 0]+8, 5:8].mean(0); u = a/np.linalg.norm(a); gz = (yg-np.median(yg[imu_[:, 0] < imu_[0, 0]+8], axis=0)) @ u
m = (t > imu_[0, 0]) & (t < imu_[-1, 0]) & np.isfinite(el) & (np.abs(wr-wl) > 1) & (np.abs(wr+wl) < .5)
ge = np.interp(t[m]-.05, imu_[:, 0], gz); ye = .2583*(er[m]-el[m])
print("on pivots: encoder-model yaw rate / gyro, least squares %.3f (sim obs gain trains 0.79-1.01)" % (float((ye*ge).sum()/(ge*ge).sum())))
