"""Measure what the room1/room2 capture actually saw.

Everything here is measured from the COLMAP model the trainer was fed
(poses + the LiDAR init cloud), not from a rule of thumb.

Visibility model: a point counts as seen by a camera when it projects inside
the image, is in front of it, and is the nearest point in its own coarse
pixel bin to within VIS_TOL_M. The bin is coarse (BIN px) because the cloud
is a 4 cm carved voxel grid, so a per-pixel z-buffer would reject points that
are simply the far side of the same voxel column.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dgx_ref'))
import colmap_io

BIN = 16          # px per visibility bin. 1280/16 = 80 columns, ~ one 4 cm
                  # voxel at 2.5 m through a 643 px focal length (4cm*643/2.5 = 10 px)
VIS_TOL_M = 0.10  # a point within 10 cm of the nearest surface in its bin is
                  # taken as visible. 2.5 voxel diagonals; anything deeper is
                  # behind a wall rather than on the same surface.

def load(sparse_dir):
    cams, imgs, pts = colmap_io.read_model(sparse_dir)
    cam = list(cams.values())[0]
    K = cam.K()
    order = sorted(imgs.values(), key=lambda im: im.name)
    Rs = np.stack([colmap_io.qvec2rotmat(im.qvec) for im in order])
    ts = np.stack([im.tvec for im in order])
    C = np.einsum('nij,nj->ni', Rs.transpose(0, 2, 1), -ts)      # camera centres, world
    fwd = Rs[:, 2, :]                                            # +Z of camera, in world
    return cam, K, order, Rs, ts, C, fwd, pts

def visibility(K, Rs, ts, P, W, H):
    """(n_cam, n_pt) bool. Chunked over cameras to stay in memory."""
    n_cam, n_pt = len(Rs), len(P)
    vis = np.zeros((n_cam, n_pt), dtype=bool)
    depth = np.zeros((n_cam, n_pt), dtype=np.float32)
    nbx = W // BIN + 1
    for i in range(n_cam):
        Xc = P @ Rs[i].T + ts[i]
        z = Xc[:, 2]
        front = z > 0.05
        uv = (Xc[:, :2] / np.maximum(z, 1e-6)[:, None]) @ K[:2, :2].T + K[:2, 2]
        inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        idx = np.flatnonzero(inside)
        if idx.size == 0:
            continue
        b = (uv[idx, 1].astype(np.int64) // BIN) * nbx + (uv[idx, 0].astype(np.int64) // BIN)
        zi = z[idx]
        # nearest depth per bin
        order = np.argsort(b, kind='stable')
        bs, zs, isort = b[order], zi[order], idx[order]
        starts = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]])
        nearest = np.minimum.reduceat(zs, starts)
        binmin = np.repeat(nearest, np.diff(np.r_[starts, len(bs)]))
        keep = zs <= binmin + VIS_TOL_M
        vis[i, isort[keep]] = True
        depth[i, idx] = zi
    return vis, depth

def main(sparse_dir, label):
    cam, K, order, Rs, ts, C, fwd, pts = load(sparse_dir)
    P = pts.xyz.astype(np.float64)
    W, H = cam.width, cam.height
    print(f"=== {label}")
    print(f"camera {cam.model} {W}x{H} fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    hfov = 2*np.degrees(np.arctan(W/2/K[0,0])); vfov = 2*np.degrees(np.arctan(H/2/K[1,1]))
    print(f"fov {hfov:.1f} x {vfov:.1f} deg")
    print(f"{len(order)} images, {len(P)} init points")

    # --- trajectory
    ext = C.max(0) - C.min(0)
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    print(f"\n-- TRAJECTORY (camera centres, world m)")
    print(f"bbox extent      {ext[0]:.3f} x {ext[1]:.3f} x {ext[2]:.3f}")
    print(f"path length      {seg.sum():.3f} m over {len(C)} views")
    print(f"consecutive step median {np.median(seg)*1000:.1f} mm  p90 {np.percentile(seg,90)*1000:.1f}  max {seg.max()*1000:.1f}")
    # principal direction
    Cc = C - C.mean(0)
    u, s, vt = np.linalg.svd(Cc, full_matrices=False)
    print(f"PCA sing.vals    {s[0]:.3f} {s[1]:.3f} {s[2]:.3f}  (ratio {s[1]/s[0]:.4f}, {s[2]/s[0]:.4f})")
    print(f"rms off the principal LINE  {np.sqrt((s[1]**2+s[2]**2)/len(C))*1000:.1f} mm")
    # view direction spread
    az = np.degrees(np.arctan2(fwd[:,1], fwd[:,0]))
    print(f"\n-- VIEW DIRECTIONS")
    print(f"azimuth spread   {az.max()-az.min():.1f} deg raw; unique-ish below")
    # cluster azimuth into 10-deg bins
    hist, edges = np.histogram(az, bins=36, range=(-180,180))
    occ = [(int(edges[i]), int(h)) for i,h in enumerate(hist) if h]
    print(f"azimuth hist (10 deg bins, deg->count): {occ}")
    el = np.degrees(np.arcsin(np.clip(fwd[:,2],-1,1)))
    print(f"elevation        min {el.min():.2f} med {np.median(el):.2f} max {el.max():.2f} deg")

    # --- coverage
    vis, depth = visibility(K, Rs, ts, P, W, H)
    nseen = vis.sum(0)
    print(f"\n-- COVERAGE of the {len(P)} init points")
    for k in (0,1,2,3,5,10,20,50):
        print(f"  seen by >{k:>3d} views: {(nseen>k).sum():7d}  {(nseen>k).mean()*100:5.1f}%")
    print(f"  views per visible point: median {np.median(nseen[nseen>0]):.0f} mean {nseen[nseen>0].mean():.1f}")

    # --- parallax: max angle between viewing rays, per point
    rng = np.random.default_rng(0)
    cand = np.flatnonzero(nseen >= 2)
    samp = rng.choice(cand, size=min(30000, len(cand)), replace=False)
    maxang = np.zeros(len(samp)); base = np.zeros(len(samp))
    for j, pi in enumerate(samp):
        cs = C[vis[:, pi]]
        d = P[pi] - cs
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        g = np.clip(d @ d.T, -1, 1)
        maxang[j] = np.degrees(np.arccos(g.min()))
        base[j] = np.linalg.norm(cs[:,None,:]-cs[None,:,:],axis=-1).max()
    print(f"\n-- PARALLAX (max triangulation angle per point, {len(samp)} sampled of {len(cand)} multi-view points)")
    for q in (5,10,25,50,75,90,95):
        print(f"  p{q:<3d} {np.percentile(maxang,q):7.2f} deg   baseline {np.percentile(base,q):.3f} m")
    for thr in (2.0,5.0,10.0,20.0):
        frac = (maxang>thr).mean()
        # as a fraction of ALL points, not just the multi-view ones
        fall = frac*len(cand)/len(P)
        print(f"  > {thr:4.1f} deg: {frac*100:5.1f}% of multi-view pts, {fall*100:5.1f}% of all pts")

    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'cov_{label}.npz'),
             C=C, fwd=fwd, nseen=nseen, samp=samp, maxang=maxang, base=base, P=P, rgb=pts.rgb)
    return dict(C=C, nseen=nseen, maxang=maxang)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else 'x')
