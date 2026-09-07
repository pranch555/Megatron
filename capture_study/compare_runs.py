"""Per-test-view comparison between two checkpoints, split by TEST-VIEW quality.

Why this is needed. The 35 held-out views are drawn from the same capture, so
some of them are themselves motion-blurred or 25%-clipped. PSNR against a
flawed reference REWARDS REPRODUCING THE FLAW: a model trained only on clean
frames renders a sharp, correctly-exposed wall and is then scored against a
blurred, blown-out photograph of it, and loses. So an aggregate held-out PSNR
cannot decide whether frame selection helped; it has to be split by whether the
REFERENCE is trustworthy.

good test view := angular rate <= 5 deg/s AND < 5% of pixels clipped, the same
rule used to select training frames (measured in this capture: those frames
average 22.94 dB against 18.82 for the rest).
"""
import argparse, json, math, os, sys
import numpy as np, torch
sys.path.insert(0,"/home/dgx/splat")
from train_colmap import ColmapDataset, render_view

@torch.no_grad()
def per_view(data, ckpt, sh=3):
    dev="cuda"; ds=ColmapDataset(data,factor=1,test_every=8,device=dev)
    params={k:v.to(dev) for k,v in torch.load(ckpt,map_location=dev).items()}
    W,H=ds.sizes[0]; vm=ds.viewmats.to(dev); Ks=ds.Ks.to(dev)
    images=ds.images.to(dev); bg=torch.zeros(1,3,device=dev)
    out={}
    for i in ds.test_idx:
        i=int(i)
        r,_,_=render_view(params,vm[i:i+1],Ks[i:i+1],W,H,sh,bg)
        rgb=r[...,:3].clamp(0,1)
        mse=float(((rgb-images[i:i+1])**2).mean())
        g=lambda x: float(((x[1:]-x[:-1])**2).mean()+((x[:,1:]-x[:,:-1])**2).mean())
        out[i]=(10*math.log10(1/max(mse,1e-12)), g(rgb[0])/g(images[i]))
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--a",required=True); ap.add_argument("--adata",required=True); ap.add_argument("--alabel",default="A")
    ap.add_argument("--b",required=True); ap.add_argument("--bdata",required=True); ap.add_argument("--blabel",default="B")
    ap.add_argument("--quality",default="/home/dgx/capture_study/quality.json")
    a=ap.parse_args()
    A=per_view(a.adata,a.a); B=per_view(a.bdata,a.b)
    q=json.load(open(a.quality))
    names=sorted(q); good={i for i in A if q[names[i]]>=1000}
    ks=sorted(A)
    def rep(sel,label):
        if not sel: print(f"  {label:<28} (none)"); return
        pa=np.mean([A[i][0] for i in sel]); pb=np.mean([B[i][0] for i in sel])
        ga=np.mean([A[i][1] for i in sel]); gb=np.mean([B[i][1] for i in sel])
        print(f"  {label:<28} n={len(sel):2d}   {a.alabel} {pa:6.2f} dB (grad {ga:.3f})   "
              f"{a.blabel} {pb:6.2f} dB (grad {gb:.3f})   delta {pb-pa:+.2f} dB")
    print(f"HELD-OUT VIEWS SPLIT BY WHETHER THE REFERENCE IMAGE IS TRUSTWORTHY")
    rep(ks,"all 35 held-out views")
    rep([i for i in ks if i in good],"GOOD reference (sharp, unclipped)")
    rep([i for i in ks if i not in good],"BAD reference (blurred/clipped)")
