"""How soft is the reconstruction, in pixels and in millimetres of scene?

PSNR conflates brightness error with sharpness. This measures sharpness alone:
find the Gaussian sigma which, applied to the GROUND TRUTH, reproduces the
render's gradient energy. That sigma is the model's effective blur, and at the
capture's median working distance it converts to a distance on the wall.

The control is the synthetic scene: a pipeline with correct poses should return
a sigma near zero, and if it does not, the estimator is measuring something
other than blur.
"""
import argparse, json, math, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,"/home/dgx/splat")
from train_colmap import ColmapDataset, render_view

def gblur(x, sigma):
    if sigma <= 1e-3: return x
    k = int(2*math.ceil(3*sigma)+1)
    g = torch.arange(k, device=x.device, dtype=x.dtype) - k//2
    g = torch.exp(-(g**2)/(2*sigma**2)); g = g/g.sum()
    c = x.shape[1]
    x = F.conv2d(x, g.view(1,1,1,k).expand(c,1,1,k), padding=(0,k//2), groups=c)
    return F.conv2d(x, g.view(1,1,k,1).expand(c,1,k,1), padding=(k//2,0), groups=c)

def ge(x):
    return float(((x[...,1:,:]-x[...,:-1,:])**2).mean() + ((x[...,:,1:]-x[...,:,:-1])**2).mean())

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True); ap.add_argument("--ckpt",required=True)
    ap.add_argument("--sh-degree",type=int,default=3); ap.add_argument("--nviews",type=int,default=20)
    ap.add_argument("--depth",type=float,default=1.03,help="median working distance, m")
    ap.add_argument("--label",default="")
    a=ap.parse_args(); dev="cuda"
    ds=ColmapDataset(a.data,factor=1,test_every=8,device=dev)
    params={k:v.to(dev) for k,v in torch.load(a.ckpt,map_location=dev).items()}
    W,H=ds.sizes[0]; vm=ds.viewmats.to(dev); Ks=ds.Ks.to(dev); images=ds.images.to(dev)
    bg=torch.zeros(1,3,device=dev); fx=float(Ks[0,0,0])
    idx=np.array(sorted(ds.test_idx))[:a.nviews]
    sig=[]
    for i in idx:
        i=int(i)
        r,_,_=render_view(params,vm[i:i+1],Ks[i:i+1],W,H,a.sh_degree,bg)
        rgb=r[...,:3].clamp(0,1)[0].permute(2,0,1)[None]
        gt=images[i].permute(2,0,1)[None]
        target=ge(rgb)
        lo,hi=0.0,20.0
        for _ in range(30):
            mid=(lo+hi)/2
            if ge(gblur(gt,mid))>target: lo=mid
            else: hi=mid
        sig.append((lo+hi)/2)
    s=np.array(sig)
    mm = s*a.depth/fx*1000
    print(f"{a.label or a.ckpt}")
    print(f"  effective blur sigma: median {np.median(s):.2f} px  (mean {s.mean():.2f}, p90 {np.percentile(s,90):.2f})")
    print(f"  at {a.depth:.2f} m working distance that is {np.median(mm):.1f} mm of scene")
    print(f"  full width at half maximum: {2.355*np.median(s):.1f} px = {2.355*np.median(mm):.1f} mm")
if __name__=="__main__": main()
