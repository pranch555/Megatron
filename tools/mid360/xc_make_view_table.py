#!/usr/bin/env python3
"""Write sim/mid360_view.py: what the Mid-360 can see, from REAL beam directions.

For each 100 ms frame of a parked capture, a virtual object at (range, bearing) is hit if a
real beam crosses a 5 cm wide cell at a height inside the sensing band. Beams that stop on the
AMR itself (within 0.30 m, behind the LiDAR) are removed, so the blocked rear reads as blind.
Left and right are averaged so training has no built-in side bias.

    python3 tools/mid360/xc_make_view_table.py <capture.npz>
"""
import datetime
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import mid360_capture as M  # noqa: E402

NOSE_DEG, Z_MIN, Z_MAX = -2.0, 0.05, 0.505
RANGES = np.round(np.arange(0.1, 3.51, 0.1), 2)
BEARINGS = np.arange(0, 181, 10)
cap = np.load(sys.argv[1]); dec = M.decode(cap); P, I = dec["pts"], dec["imu"]
xyz = M.xyz_of(P); ok = np.linalg.norm(xyz, axis=1) > 1e-6
acc = np.stack([I["rec"]["ax"], I["rec"]["ay"], I["rec"]["az"]], 1).astype(float)
u = acc.mean(0); u /= np.linalg.norm(u)
ex = np.array([1., 0, 0]) - u[0]*u; ex /= np.linalg.norm(ex)
R = np.stack([ex, np.cross(u, ex), u])
p = xyz[ok] @ R.T
r2 = np.hypot(p[:, 0], p[:, 1]); r3 = np.linalg.norm(p, axis=1)
az = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) - NOSE_DEG + 180) % 360 - 180
tan_e = p[:, 2] / np.maximum(r2, 1e-6)
fl = p[(r2 > .5) & (r2 < 2.0), 2]; h = float(-np.median(fl[fl < np.percentile(fl, 50)]))
self_hit = (r3 < 0.30) & (np.abs(az) > 140)
print(f"LiDAR height {h:.3f} m, returns {len(p)}, on the AMR itself {100*self_hit.mean():.1f}%")
keep = ~self_hit; az, tan_e, t = az[keep], tan_e[keep], (P["t_ns"][ok][keep]*1e-9)
t = t - t.min(); fr = np.floor(t/0.1).astype(int); o = np.argsort(fr, kind="stable")
az, tan_e, fr = az[o], tan_e[o], fr[o]; nf = fr.max() + 1; st = np.searchsorted(fr, np.arange(nf + 1))
rng = np.random.default_rng(0)
def hit(f, r, b, w):
    a, c = st[f], st[f+1]; d = (az[a:c] - b + 180) % 360 - 180; z = h + r*tan_e[a:c]
    return np.any((np.abs(d) < math.degrees(math.atan2(w/2, r))) & (z >= Z_MIN) & (z <= Z_MAX))
N = 80; T = np.zeros((len(BEARINGS), len(RANGES))); T3 = T.copy()
for i, b in enumerate(BEARINGS):
    for j, r in enumerate(RANGES):
        fs = rng.integers(0, nf-1, N); sg = rng.choice([-1, 1], N); jit = rng.uniform(-5, 5, N)
        T[i, j] = np.mean([hit(f, r, s*b+g, .05) for f, s, g in zip(fs, sg, jit)])
        T3[i, j] = np.mean([hit(f, r, s*b+g, .03) for f, s, g in zip(fs, sg, jit)])
def top_at(b):
    # the highest beam either side of the nose; empty where the AMR blocks every beam
    v = [np.percentile(q, 99.9) for q in (tan_e[np.abs((az - s*b + 180) % 360 - 180) < 2] for s in (-1, 1)) if q.size >= 20]
    return float(np.mean(v)) if v else 1.0
top = np.array([top_at(b) for b in BEARINGS])
m = T > .2
ratio = float((T3[m]/T[m]).mean()); print(f"3 cm pole against a 5 cm cell, chance of a hit: ratio {ratio:.2f}, by range band",
      [round(float((T3[:, (RANGES >= a) & (RANGES < c)].sum()+1e-9)/(T[:, (RANGES >= a) & (RANGES < c)].sum()+1e-9)), 2) for a, c in ((.1, 1.), (1., 2.), (2., 3.6))])
out = os.path.join(ROOT, "sim", "mid360_view.py")
with open(out, "w") as f:
    f.write('"""What the Livox Mid-360 sees on this AMR. GENERATED, do not edit by hand.\n\n')
    f.write(f"Written {datetime.date.today()} by tools/mid360/xc_make_view_table.py from\n{os.path.basename(sys.argv[1])}: parked, enclosure on, all points, LiDAR {h:.3f} m up.\n\n")
    f.write("HIT_PROB[i][j] is the chance that a 5 cm cell of an obstacle at bearing BEARINGS_DEG[i]\nfrom the nose and range RANGES_M[j] from the LiDAR gets a return inside the sensing band in\none 100 ms scan. MODELLED from real beam directions, with left and right averaged: a virtual\nobject, not a measured one. See MID360_PLAN.md section 8.\n\n")
    f.write("TOP_SLOPE[i] is tan(depression) of the highest beam at that bearing. Above zero the beam\npoints below level, so a lean moves where it leaves the band; below zero there is no limit.\n\n")
    f.write(f'THIN_RATIO is how much less often a 3 cm pole is hit than a 5 cm cell.\n"""\n\nLIDAR_HEIGHT_M = {h:.3f}\nTHIN_RATIO = {ratio:.2f}\n')
    f.write("BEARINGS_DEG = (" + ", ".join(str(int(b)) for b in BEARINGS) + ")\n")
    f.write("RANGES_M = (" + ", ".join(f"{r:.1f}" for r in RANGES) + ")\n")
    f.write("TOP_SLOPE = (" + ", ".join(f"{-v:.4f}" for v in top) + ")\n")
    f.write("HIT_PROB = (\n")
    for i, b in enumerate(BEARINGS):
        f.write(f"    # {int(b)} deg\n    (" + ", ".join(f"{v:.2f}" for v in T[i]) + "),\n")
    f.write(")\n")
print("wrote", out)
for b in (0, 20, 30, 45, 60, 90, 130, 140, 150, 160, 170, 180):
    i = list(BEARINGS).index(b); print(f"  {b:3d} deg top {math.degrees(math.atan(top[i])):6.2f}: " + " ".join(f"{T[i, list(np.round(RANGES,1)).index(r)]:.2f}" for r in (.3, .5, 1., 1.3, 1.5, 1.7, 2., 2.5, 3.)))
