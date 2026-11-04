"""Is each recording fit to use? Stream completeness, gaps, saturation, wheel log
integrity, and whether the replay reproduces the pose recorded live."""
import sys, json
import numpy as np
for name in sys.argv[1:]:
    d = np.load(name); od, imu, li, L = d["odom"], d["imu"], d["lidar"], d["log"]; W = float(d["wall_minus_log"])
    print("=====", name.split("/")[-1])
    T = imu[-1, 0]-imu[0, 0]; print(f"span {T:.1f} s | lidar {len(li)} msgs {len(li)/T:.2f} Hz | imu {len(imu)} {len(imu)/T:.1f} Hz | odom {len(od)} {len(od)/T:.2f} Hz")
    g = lambda x: np.diff(x)*1e3
    print("  gaps ms by recorder time: lidar p99 %.0f max %.0f | imu p99 %.1f max %.0f | odom p99 %.0f max %.0f" % (np.percentile(g(li[:, 0]), 99), g(li[:, 0]).max(), np.percentile(g(imu[:, 0]), 99), g(imu[:, 0]).max(), np.percentile(g(od[:, 0]), 99), g(od[:, 0]).max()))
    print("  lidar points per msg: min %d p50 %d max %d | stamps monotonic: lidar %s imu %s odom %s" % (li[:, 3].min(), np.median(li[:, 3]), li[:, 3].max(), (np.diff(li[:, 1]) > 0).all(), (np.diff(imu[:, 1]) > 0).all(), (np.diff(od[:, 1]) > 0).all()))
    print("  gyro max |%.2f| rad/s, accel norm g p1 %.3f p50 %.3f p99 %.3f max %.3f (Livox accel saturates at 8 g)" % (np.abs(imu[:, 2:5]).max(), *np.percentile(np.linalg.norm(imu[:, 5:8], axis=1), [1, 50, 99]), np.linalg.norm(imu[:, 5:8], axis=1).max()))
    p = od[:, 2:5]; st = np.linalg.norm(np.diff(p, axis=0), axis=1); print("  pose steps cm p50 %.2f p99 %.2f max %.2f; non-finite %d; age ms p50 %.0f max %.0f" % (np.median(st)*100, np.percentile(st, 99)*100, st.max()*100, (~np.isfinite(od)).sum(), np.median(od[:, 0]-od[:, 1])*1e3, (od[:, 0]-od[:, 1]).max()*1e3))
    m = (L[:, 0]+W >= imu[0, 0]) & (L[:, 0]+W <= imu[-1, 0]); Lk = L[m]; dt = np.diff(Lk[:, 0])*1e3
    ph = {v: k for k, v in json.loads(str(d["phases"])).items()}; st_ = {v: k for k, v in json.loads(str(d["states"])).items()}; vs = {v: k for k, v in json.loads(str(d["vsrcs"])).items()}
    print("  wheel log in window: %d steps, dt ms p50 %.1f p99 %.1f max %.1f; i2c %s" % (len(Lk), np.median(dt), np.percentile(dt, 99), dt.max(), str(d["i2c"])))
    print("  phases", {ph[int(k)]: int(v) for k, v in zip(*np.unique(Lk[:, 2], return_counts=True))}, "| safety", {st_[int(k)]: int(v) for k, v in zip(*np.unique(Lk[:, 13], return_counts=True))}, "| vsrc", {vs[int(k)]: int(v) for k, v in zip(*np.unique(Lk[:, 14], return_counts=True))})
    mv = (np.abs(Lk[:, 9])+np.abs(Lk[:, 10])) > 1e-3; print("  driving %.0f s; wheel commands used (rad/s, per wheel, top values): %s" % (mv.sum()*.02, {round(float(k), 2): int(v) for k, v in sorted(zip(*np.unique(np.round(np.abs(Lk[mv, 9:11]).ravel(), 1), return_counts=True)), key=lambda kv: -kv[1])[:6]}))
    print("  encoders NaN %.1f%% while driving; encoder/command on steady p50 computed in the earlier report" % (100*np.isnan(Lk[mv, 11:13]).mean()))
d = np.load(sys.argv[-1]); 
