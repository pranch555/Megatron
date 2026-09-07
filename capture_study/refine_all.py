"""Refine every Nth camera pose against a FROZEN trained model, and record the
correction VECTOR (not just its norm), so the error can be split into:

  * a CONSTANT part in the CAMERA frame  -> a mis-calibrated extrinsic. One
    tape measurement wrong, the same on every frame. Fixable once, offline.
  * a VARYING part                       -> FAST-LIO odometry error. Fixable
    only by better odometry or by bundle adjustment.

The split matters because it decides which advice is worth giving.
"""
from __future__ import annotations
import argparse, json, math, sys
import numpy as np, torch
sys.path.insert(0, "/home/dgx/splat")
from train_colmap import ColmapDataset, render_view

def so3_exp(w):
    th = torch.linalg.norm(w) + 1e-12
    k = w/th
    K = torch.zeros(3,3, device=w.device, dtype=w.dtype)
    K[0,1],K[0,2],K[1,0],K[1,2],K[2,0],K[2,1] = -k[2],k[1],k[2],-k[0],-k[1],k[0]
    return torch.eye(3, device=w.device, dtype=w.dtype) + torch.sin(th)*K + (1-torch.cos(th))*(K@K)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sh-degree", type=int, default=3); ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=4); ap.add_argument("--iters", type=int, default=140)
    ap.add_argument("--factor", type=int, default=1)
    a = ap.parse_args()
    dev="cuda"
    ds = ColmapDataset(a.data, factor=a.factor, test_every=8, device=dev)
    params = {k: v.to(dev) for k,v in torch.load(a.ckpt, map_location=dev).items()}
    W,H = ds.sizes[0]; vm = ds.viewmats.to(dev); Ks = ds.Ks.to(dev)
    images = ds.images.to(dev); bg = torch.zeros(1,3,device=dev)
    out=[]
    for i in range(0, len(ds.paths), a.every):
        gt = images[i]; V = vm[i]
        w = torch.zeros(3, device=dev, requires_grad=True)
        t = torch.zeros(3, device=dev, requires_grad=True)
        opt = torch.optim.Adam([w,t], lr=3e-3)
        best=(-1,None,None)
        for it in range(a.iters):
            v2 = torch.cat([torch.cat([so3_exp(w)@V[:3,:3], (V[:3,3]+t)[:,None]],1), V[3:4,:]],0)
            r = render_view(params, v2[None], Ks[i][None], W, H, a.sh_degree, bg)[0][...,:3].clamp(0,1)[0]
            mse = ((r-gt)**2).mean()
            opt.zero_grad(); mse.backward(); opt.step()
            with torch.no_grad():
                p = float(10*torch.log10(1/mse.clamp(min=1e-12)))
                if p>best[0]: best=(p, t.detach().cpu().numpy().copy(), w.detach().cpu().numpy().copy())
        with torch.no_grad():
            r0 = render_view(params, V[None], Ks[i][None], W, H, a.sh_degree, bg)[0][...,:3].clamp(0,1)[0]
            p0 = float(10*torch.log10(1/((r0-gt)**2).mean().clamp(min=1e-12)))
        Rw = V[:3,:3].detach().cpu().numpy()
        # camera-frame correction -> world frame:  dC_world = -R^T dt
        dC_world = -(Rw.T @ best[1])
        out.append(dict(i=i, psnr0=p0, psnr1=best[0],
                        dt_cam=best[1].tolist(), dw_cam=best[2].tolist(),
                        dC_world=dC_world.tolist()))
        print(f"  {i:4d} {p0:6.2f} -> {best[0]:6.2f}  dt_cam {best[1]*1000} mm")
    json.dump(out, open(a.out,"w"))
    T=np.array([o["dt_cam"] for o in out]); Wv=np.array([o["dw_cam"] for o in out])
    print("\nCAMERA-FRAME translation correction, mm")
    print("  mean %s"%np.round(T.mean(0)*1000,2), " sd %s"%np.round(T.std(0)*1000,2))
    print("  |mean| %.2f mm   mean|.| %.2f mm   ratio(systematic share) %.2f"%(
        np.linalg.norm(T.mean(0))*1000, np.linalg.norm(T,axis=1).mean()*1000,
        np.linalg.norm(T.mean(0))/max(np.linalg.norm(T,axis=1).mean(),1e-9)))
    print("CAMERA-FRAME rotation correction, deg")
    print("  mean %s"%np.round(np.degrees(Wv.mean(0)),3), " sd %s"%np.round(np.degrees(Wv.std(0)),3))
    print("  |mean| %.3f deg  mean|.| %.3f deg  ratio %.2f"%(
        np.degrees(np.linalg.norm(Wv.mean(0))), np.degrees(np.linalg.norm(Wv,axis=1)).mean(),
        np.linalg.norm(Wv.mean(0))/max(np.linalg.norm(Wv,axis=1).mean(),1e-9)))

if __name__=="__main__": main()
