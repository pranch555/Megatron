"""Render the same held-out view from several checkpoints, side by side with
the ground truth, so the difference can be looked at rather than only scored."""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0,"/home/dgx/splat")
from train_colmap import ColmapDataset, render_view
from PIL import Image
ap=argparse.ArgumentParser()
ap.add_argument("--pairs",nargs="+",required=True,help="label=data=ckpt triples")
ap.add_argument("--view",type=int,default=0); ap.add_argument("--out",required=True)
a=ap.parse_args(); dev="cuda"
tiles=[]; labels=[]
gt=None
for spec in a.pairs:
    label,data,ckpt=spec.split("=")
    ds=ColmapDataset(data,factor=1,test_every=8,device=dev)
    params={k:v.to(dev) for k,v in torch.load(ckpt,map_location=dev).items()}
    W,H=ds.sizes[0]; i=int(ds.test_idx[a.view])
    with torch.no_grad():
        r,_,_=render_view(params,ds.viewmats[i:i+1].to(dev),ds.Ks[i:i+1].to(dev),W,H,3,torch.zeros(1,3,device=dev))
    tiles.append((r[...,:3].clamp(0,1)[0].cpu().numpy()*255).astype(np.uint8)); labels.append(label)
    if gt is None: gt=(ds.images[i].numpy()*255).astype(np.uint8)
tiles=[gt]+tiles; labels=["GROUND TRUTH"]+labels
h,w,_=tiles[0].shape
sc=2
canvas=np.zeros((h//sc,(w//sc)*len(tiles),3),np.uint8)
for k,t in enumerate(tiles):
    canvas[:, k*(w//sc):(k+1)*(w//sc)] = np.asarray(Image.fromarray(t).resize((w//sc,h//sc),Image.LANCZOS))
Image.fromarray(canvas).save(a.out)
print("wrote",a.out,"order:", " | ".join(labels))
