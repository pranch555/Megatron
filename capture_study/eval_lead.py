"""Evaluate a FROZEN trained model against time-shifted poses.

Cheap screen for the timing hypothesis: no retraining, 277 renders per lead.
It is BIASED TOWARDS ZERO, because the gaussians were fitted with lead 0 and
have absorbed some of the error into geometry. A peak away from zero is
therefore evidence in spite of the setup, not because of it.
"""
import argparse, glob, json, math, os, sys
import numpy as np, torch
sys.path.insert(0,"/home/dgx/splat")
import colmap_io as ci
from train_colmap import ColmapDataset, render_view

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True); ap.add_argument("--ckpt",required=True)
    ap.add_argument("--bins",required=True,help="dir of images_<lead>.bin")
    ap.add_argument("--sh-degree",type=int,default=3)
    a=ap.parse_args(); dev="cuda"
    ds=ColmapDataset(a.data,factor=1,test_every=8,device=dev)
    params={k:v.to(dev) for k,v in torch.load(a.ckpt,map_location=dev).items()}
    W,H=ds.sizes[0]; Ks=ds.Ks.to(dev); images=ds.images.to(dev); bg=torch.zeros(1,3,device=dev)
    names=[os.path.basename(p) for p in ds.paths]
    print(f"{'lead s':>8} {'ALL psnr':>9} {'TEST psnr':>10} {'grad ratio':>11}")
    rows=[]
    for f in sorted(glob.glob(os.path.join(a.bins,"images_*.bin")),
                    key=lambda p: float(os.path.basename(p)[7:-4])):
        lead=float(os.path.basename(f)[7:-4])
        imgs=ci.read_images_bin(f)
        by={im.name:im for im in imgs.values()}
        vm=torch.tensor(np.stack([by[n].world_to_camera() for n in names]),dtype=torch.float32,device=dev)
        tot=0.0; tt=0.0; gr=0.0; gg=0.0
        for i in range(len(names)):
            r,_,_=render_view(params,vm[i:i+1],Ks[i:i+1],W,H,a.sh_degree,bg)
            rgb=r[...,:3].clamp(0,1)
            mse=float(((rgb-images[i:i+1])**2).mean()); p=10*math.log10(1/max(mse,1e-12))
            tot+=p
            if i%8==0: tt+=p
            gr+=float(((rgb[0][1:]-rgb[0][:-1])**2).mean()+((rgb[0][:,1:]-rgb[0][:,:-1])**2).mean())
            gg+=float(((images[i][1:]-images[i][:-1])**2).mean()+((images[i][:,1:]-images[i][:,:-1])**2).mean())
        n=len(names); nt=len(range(0,n,8))
        print(f"{lead:8.2f} {tot/n:9.3f} {tt/nt:10.3f} {gr/gg:11.3f}")
        rows.append(dict(lead=lead,all=tot/n,test=tt/nt,grad=gr/gg))
    json.dump(rows,open("/home/dgx/capture_study/lead_screen.json","w"))
if __name__=="__main__": main()
