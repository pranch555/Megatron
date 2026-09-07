"""How much of the residual is POSE error?

Two measurements on a trained checkpoint, gaussians FROZEN throughout:

  A. SENSITIVITY. Perturb a view's pose by a known amount and watch PSNR fall.
     This calibrates the axis: it says what a 1 cm or 1 deg error is worth in
     dB for THIS scene, so a later number can be read as a distance rather
     than as a score.

  B. REFINEMENT. Optimise a 6 DOF correction per view to maximise PSNR. The
     gain is a LOWER BOUND on what pose error is costing (lower, because the
     gaussians were themselves fitted to the wrong poses and have absorbed
     some of the error into geometry that a pose tweak cannot undo).

The control is the synthetic scene, whose poses are exact by construction. If
refinement moves its cameras too, the refinement is fitting something other
than pose error and neither number means anything.
"""
from __future__ import annotations
import argparse, json, math, os, sys
import numpy as np, torch
sys.path.insert(0, "/home/dgx/splat")
from train_colmap import ColmapDataset, render_view

def psnr_t(a, b):
    return 10.0*torch.log10(1.0/torch.clamp(((a-b)**2).mean(), min=1e-12))

def so3_exp(w):
    """w: [3] axis-angle -> 3x3 rotation. Rodrigues, differentiable."""
    th = torch.linalg.norm(w) + 1e-12
    k = w/th
    K = torch.zeros(3,3, device=w.device, dtype=w.dtype)
    K[0,1],K[0,2],K[1,0],K[1,2],K[2,0],K[2,1] = -k[2],k[1],k[2],-k[0],-k[1],k[0]
    return torch.eye(3, device=w.device, dtype=w.dtype) + torch.sin(th)*K + (1-torch.cos(th))*(K@K)

@torch.no_grad()
def sensitivity(params, vm, K, W, H, sh, bg, gt, mags_m, mags_deg, rng):
    base = float(psnr_t(render_view(params, vm[None], K[None], W, H, sh, bg)[0][...,:3].clamp(0,1)[0], gt))
    out = {"base": base, "trans": {}, "rot": {}}
    for m in mags_m:
        vals=[]
        for _ in range(6):
            d = torch.tensor(rng.normal(size=3), device=vm.device, dtype=vm.dtype)
            d = d/torch.linalg.norm(d)*m
            v2 = vm.clone(); v2[:3,3] = v2[:3,3] + d       # shift in CAMERA frame
            r = render_view(params, v2[None], K[None], W, H, sh, bg)[0][...,:3].clamp(0,1)[0]
            vals.append(float(psnr_t(r, gt)))
        out["trans"][m] = float(np.mean(vals))
    for a in mags_deg:
        vals=[]
        for _ in range(6):
            d = torch.tensor(rng.normal(size=3), device=vm.device, dtype=vm.dtype)
            d = d/torch.linalg.norm(d)*math.radians(a)
            v2 = vm.clone(); v2[:3,:3] = so3_exp(d) @ v2[:3,:3]
            r = render_view(params, v2[None], K[None], W, H, sh, bg)[0][...,:3].clamp(0,1)[0]
            vals.append(float(psnr_t(r, gt)))
        out["rot"][a] = float(np.mean(vals))
    return out

def refine(params, vm, K, W, H, sh, bg, gt, iters=150, lr=3e-3):
    w = torch.zeros(3, device=vm.device, requires_grad=True)
    t = torch.zeros(3, device=vm.device, requires_grad=True)
    opt = torch.optim.Adam([{"params":[w],"lr":lr},{"params":[t],"lr":lr}])
    best = None
    for it in range(iters):
        v2 = torch.eye(4, device=vm.device)
        v2 = torch.cat([torch.cat([so3_exp(w)@vm[:3,:3], (vm[:3,3]+t)[:,None]],1),
                        vm[3:4,:]],0)
        r = render_view(params, v2[None], K[None], W, H, sh, bg)[0][...,:3].clamp(0,1)[0]
        loss = ((r-gt)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p = float(psnr_t(r, gt))
        if best is None or p > best[0]:
            best = (p, float(torch.linalg.norm(t)), float(math.degrees(float(torch.linalg.norm(w)))))
    return best

@torch.no_grad()
def sharpness_ratio(params, vm, K, W, H, sh, bg, gt):
    r = render_view(params, vm[None], K[None], W, H, sh, bg)[0][...,:3].clamp(0,1)[0]
    def g(x):
        return float(((x[1:,:,:]-x[:-1,:,:])**2).mean() + ((x[:,1:,:]-x[:,:-1,:])**2).mean())
    return g(r), g(gt)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sh-degree", type=int, default=3); ap.add_argument("--out", required=True)
    ap.add_argument("--nviews", type=int, default=12); ap.add_argument("--refine-iters", type=int, default=150)
    a = ap.parse_args()
    dev="cuda"
    ds = ColmapDataset(a.data, factor=1, test_every=8, device=dev)
    params = {k: v.to(dev) for k,v in torch.load(a.ckpt, map_location=dev).items()}
    W,H = ds.sizes[0]; vm = ds.viewmats.to(dev); Ks = ds.Ks.to(dev)
    images = ds.images.to(dev); bg = torch.zeros(1,3,device=dev)
    rng = np.random.default_rng(0)
    idx = np.array(sorted(ds.test_idx))[np.linspace(0, len(ds.test_idx)-1, a.nviews).astype(int)]
    res=[]
    for i in idx:
        i=int(i); gt = images[i]
        s = sensitivity(params, vm[i], Ks[i], W, H, a.sh_degree, bg, gt,
                        [0.005,0.01,0.02,0.05],[0.25,0.5,1.0,2.0], rng)
        b = refine(params, vm[i], Ks[i], W, H, a.sh_degree, bg, gt, a.refine_iters)
        gr, gg = sharpness_ratio(params, vm[i], Ks[i], W, H, a.sh_degree, bg, gt)
        res.append(dict(i=i, sens=s, refined_psnr=b[0], refined_dt_m=b[1], refined_dr_deg=b[2],
                        render_grad=gr, gt_grad=gg))
        print(f"  view {i:4d} base {s['base']:6.2f}  refined {b[0]:6.2f} (+{b[0]-s['base']:.2f}) "
              f"dt {b[1]*1000:6.2f} mm dr {b[2]:5.3f} deg   grad r/gt {gr/gg:.3f}")
    base=np.array([r["sens"]["base"] for r in res]); ref=np.array([r["refined_psnr"] for r in res])
    print(f"\nMEAN base {base.mean():.2f}  refined {ref.mean():.2f}  gain {ref.mean()-base.mean():+.2f} dB")
    print(f"MEAN refined |dt| {np.mean([r['refined_dt_m'] for r in res])*1000:.1f} mm  "
          f"|dr| {np.mean([r['refined_dr_deg'] for r in res]):.3f} deg")
    print(f"MEAN render/gt gradient energy ratio {np.mean([r['render_grad']/r['gt_grad'] for r in res]):.3f}")
    print("\nSENSITIVITY (mean dPSNR vs perturbation)")
    for m in [0.005,0.01,0.02,0.05]:
        print(f"  translate {m*1000:5.1f} mm : {np.mean([r['sens']['trans'][m] for r in res])-base.mean():+.2f} dB")
    for m in [0.25,0.5,1.0,2.0]:
        print(f"  rotate    {m:5.2f} deg: {np.mean([r['sens']['rot'][m] for r in res])-base.mean():+.2f} dB")
    json.dump(res, open(a.out,"w"))

if __name__ == "__main__":
    main()
