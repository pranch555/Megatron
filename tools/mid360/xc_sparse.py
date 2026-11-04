"""dense_publish_en false publishes one point per 0.3 m voxel. Approximate it from the
dense replay (PCL VoxelGrid takes the centroid per voxel) to see what the map gets."""
import sys
import numpy as np
d = np.load(sys.argv[1]); pts, sizes = d["pts"], d["sizes"]; ends = np.cumsum(sizes); starts = ends-sizes
out, ns = [], []
for k in range(len(sizes)):
    p = pts[starts[k]:ends[k]]
    key = np.floor(p/0.3).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    c = np.stack([np.bincount(inv, p[:, j])/np.bincount(inv) for j in range(3)], 1).astype(np.float32)
    out.append(c); ns.append(len(c))
np.savez(sys.argv[2], pts=np.concatenate(out), sizes=np.array(ns), stamps=d["stamps"], recv=d["recv"], odom=d["odom"])
print("sparse points per cloud p5/p50/p95", np.percentile(ns, [5, 50, 95]))
