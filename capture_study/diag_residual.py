"""Attribute a trained 3DGS model's residual to its causes.

Renders every view from a checkpoint and asks four questions, each with a
control:

 1. Is the error uniform across the frame, or does it grow with radius?
    Radial growth is the signature of an UNMODELLED LENS DISTORTION, because
    the trainer projects with a pinhole and the camera does not.
 2. How much of the error is a per-view brightness/colour offset? Fit the best
    per-view per-channel affine map render->gt and re-measure. What that
    recovers is the EXPOSURE / white-balance share.
 3. Does per-view PSNR track per-view sharpness (motion blur)?
 4. Does it track the view's distance from the trajectory centre?

The synthetic scene is the control for all four: it goes through the identical
code path with perfect poses, no distortion, no blur and fixed exposure.
"""
from __future__ import annotations
import argparse, json, math, os, sys
import numpy as np, torch
sys.path.insert(0, "/home/dgx/splat")
import colmap_io as ci
from train_colmap import ColmapDataset, render_view

def psnr_from_mse(m):
    return 10.0*math.log10(1.0/max(float(m),1e-12))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-every", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda"
    ds = ColmapDataset(a.data, factor=1, test_every=a.test_every, device=dev)
    sd = torch.load(a.ckpt, map_location=dev)
    params = {k: v.to(dev) for k, v in sd.items()}
    W, H = ds.sizes[0]
    viewmats, Ks = ds.viewmats.to(dev), ds.Ks.to(dev)
    images = ds.images.to(dev)
    bg = torch.zeros(1,3,device=dev)

    # radial bins on the normalised radius r = |(u-cx)/fx, (v-cy)/fy|,
    # which is the quantity the distortion polynomial is a function of.
    K0 = Ks[0].cpu().numpy()
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    rx = (uu - K0[0,2]) / K0[0,0]; ry = (vv - K0[1,2]) / K0[1,1]
    rn = np.sqrt(rx**2 + ry**2)
    rt = torch.tensor(rn, device=dev, dtype=torch.float32)
    NB = 12
    redges = np.linspace(0, float(rn.max())+1e-6, NB+1)
    bidx = torch.tensor(np.clip(np.digitize(rn, redges)-1, 0, NB-1), device=dev)

    n = len(ds.paths)
    test = set(int(i) for i in ds.test_idx)
    per = []
    rad_se = torch.zeros(NB, device=dev); rad_n = torch.zeros(NB, device=dev)
    rad_se_gt = torch.zeros(NB, device=dev)   # gt variance per ring, the control
    for i in range(n):
        r,_,_ = render_view(params, viewmats[i:i+1], Ks[i:i+1], W, H, a.sh_degree, bg)
        rgb = r[...,:3].clamp(0,1)[0]
        gt = images[i]
        d = rgb - gt
        se = (d**2).mean(-1)
        mse = float(se.mean())
        # per-view per-channel affine fit  gt ~= s*render + b   (least squares)
        s = torch.zeros(3, device=dev); b = torch.zeros(3, device=dev)
        for c in range(3):
            x = rgb[...,c].reshape(-1); y = gt[...,c].reshape(-1)
            xm, ym = x.mean(), y.mean()
            vx = ((x-xm)**2).mean()
            cov = ((x-xm)*(y-ym)).mean()
            s[c] = cov/vx.clamp(min=1e-8); b[c] = ym - s[c]*xm
        corr = (rgb*s + b).clamp(0,1)
        mse_aff = float(((corr-gt)**2).mean())
        # gt high-frequency energy: a blur proxy measured on the GROUND TRUTH
        gy = gt[1:,:,:]-gt[:-1,:,:]; gx = gt[:,1:,:]-gt[:,:-1,:]
        grad = float((gx**2).mean()+(gy**2).mean())
        per.append(dict(i=i, name=os.path.basename(ds.paths[i]),
                        test=int(i in test), psnr=psnr_from_mse(mse),
                        psnr_affine=psnr_from_mse(mse_aff),
                        gain=[float(x) for x in s], bias=[float(x) for x in b],
                        gt_grad=grad, gt_mean=float(gt.mean())))
        rad_se += torch.zeros(NB, device=dev).index_add_(0, bidx.reshape(-1), se.reshape(-1))
        rad_n  += torch.zeros(NB, device=dev).index_add_(0, bidx.reshape(-1), torch.ones_like(se).reshape(-1))
        gtv = ((gt - gt.mean())**2).mean(-1)
        rad_se_gt += torch.zeros(NB, device=dev).index_add_(0, bidx.reshape(-1), gtv.reshape(-1))

    rad = (rad_se/rad_n.clamp(min=1)).cpu().numpy()
    radgt = (rad_se_gt/rad_n.clamp(min=1)).cpu().numpy()
    out = dict(n=n, W=W, H=H, K=K0.tolist(),
               radial_bins=redges.tolist(),
               radial_mse=rad.tolist(), radial_psnr=[psnr_from_mse(x) for x in rad],
               radial_gt_var=radgt.tolist(),
               per_view=per)
    json.dump(out, open(a.out,"w"))
    tp=[p["psnr"] for p in per if p["test"]]; trp=[p["psnr"] for p in per if not p["test"]]
    ta=[p["psnr_affine"] for p in per if p["test"]]
    print(f"views {n}  test {len(tp)}  train {len(trp)}")
    print(f"  TRAIN psnr mean {np.mean(trp):.2f}   TEST psnr mean {np.mean(tp):.2f}")
    print(f"  TEST psnr after per-view affine colour fit: {np.mean(ta):.2f}  (+{np.mean(ta)-np.mean(tp):.2f} dB)")
    print("  radial profile (normalised radius -> psnr, gt variance):")
    for k in range(NB):
        print(f"    r {redges[k]:.3f}-{redges[k+1]:.3f}  psnr {psnr_from_mse(rad[k]):6.2f}  gtvar {radgt[k]:.5f}")
    print(f"wrote {a.out}")

if __name__ == "__main__":
    main()
