"""Per-scan hit probability and confirmation range for a real obstacle, from the
sensor's REAL beam directions. A cell is hit if a beam crosses it inside the band.
Grid rule from ray_extractor: hit -> 0.98 V + 1, miss -> 0.80 V, confirmed at 3.0."""
import sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import mid360_capture as M
cap = np.load(sys.argv[1]); dec = M.decode(cap); P, I = dec["pts"], dec["imu"]
xyz = M.xyz_of(P); ok = np.linalg.norm(xyz, axis=1) > 1e-6
acc = np.stack([I["rec"]["ax"], I["rec"]["ay"], I["rec"]["az"]], 1).astype(float); u = acc.mean(0); u /= np.linalg.norm(u)
ex = np.array([1., 0, 0])-u[0]*u; ex /= np.linalg.norm(ex); ey = np.cross(u, ex); R = np.stack([ex, ey, u])
idx = np.nonzero(ok)[0]
p = xyz[ok] @ R.T; t = P["t_ns"][ok]*1e-9; t = t-t[0]
r2 = np.hypot(p[:, 0], p[:, 1]); AZ = np.degrees(np.arctan2(p[:, 1], p[:, 0]))+1.5   # robot-frame bearing, nose at -1.5 deg
AZ = (AZ+180) % 360-180; TE = p[:, 2]/np.maximum(r2, 1e-6); H = 0.26
frame = np.floor(t/0.1).astype(int); nf = frame.max()+1
order = np.argsort(frame, kind="stable"); AZ, TE, FR, IDX = AZ[order], TE[order], frame[order], idx[order]
start = np.searchsorted(FR, np.arange(nf+1))
keep3 = (IDX % 3) == 0
Z_MINS = {"7cm": .07, "4cm": .04}
def hits(frame_i, rng, bearing, width, dec3, zmin):
    a, b = start[frame_i], start[frame_i+1]
    az, te = AZ[a:b], TE[a:b]
    if dec3:
        k = keep3[a:b]; az, te = az[k], te[k]
    half = math.degrees(math.atan2(width/2, rng))
    d = (az-bearing+180) % 360-180
    z = H+rng*te
    return bool(np.any((np.abs(d) < half) & (z >= zmin) & (z <= .48)))
rng_list = [.3, .5, .7, .9, 1.1, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0]
bears = [0, 15, 30, 45, 60, 90, 120, 150, 170]
rs = np.random.default_rng(0)
print("P(a 5 cm cell of a TALL object is hit in one scan), cloud as FAST-LIO publishes it (every 3rd point), 7 cm band floor")
print("  range   "+" ".join(f"{b:5d}" for b in bears))
for rr in rng_list:
    row = []
    for b in bears:
        fr = rs.integers(0, nf-1, 60)
        row.append(np.mean([0.5*(hits(f, rr, b, .05, True, .07)+hits(f, rr, -b, .05, True, .07)) for f in fr]))
    print(f"  {rr:4.1f} m  "+" ".join(f"{x:5.2f}" for x in row))
def confirm(bearing, width, dec3, zmin, n=60, speed=.31):
    out = []
    for _ in range(n):
        f = int(rs.integers(0, nf-125)); V = 0.; rr = 3.6; got = np.nan
        while rr > .12 and f < nf-1:
            V = (0.98*V+1) if hits(f, rr, bearing, width, dec3, zmin) else 0.8*V
            if V >= 3.0:
                got = rr; break
            rr -= speed*0.1; f += 1
        out.append(got)
    return np.array(out)
print("\nRange at which an obstacle approached at V_MAX is first CONFIRMED (grid rule), p50 (p10-p90), by bearing:")
print("  bearing | tall, every 3rd pt 7cm | tall, all pts 7cm | tall, every 3rd 4cm | tall, all pts 4cm | 3 cm pole, every 3rd 7cm | 3 cm pole, all pts 7cm")
for b in bears:
    cols = []
    for w, d3, zm in ((.05, True, .07), (.05, False, .07), (.05, True, .04), (.05, False, .04), (.03, True, .07), (.03, False, .07)):
        c = np.concatenate([confirm(b, w, d3, zm, 30), confirm(-b, w, d3, zm, 30)])
        miss = np.isnan(c).mean(); q = np.nanpercentile(c, [50, 10, 90]) if (~np.isnan(c)).any() else [np.nan]*3
        cols.append(f"{q[0]:.2f} ({q[2]:.2f}-{q[1]:.2f}){'*' if miss > .05 else ' '}")
    print(f"  {b:5d}   | "+" | ".join(cols))
print("   * more than 5% of approaches never confirmed before 0.12 m")
