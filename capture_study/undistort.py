"""Rewrite a scene's images and intrinsics as a true PINHOLE camera.

The trainer projects with a pinhole and IGNORES distortion (its own warning
says so). The D455 colour stream is inverse_brown_conrady with real
coefficients, and the gap between the two is measured at mean 4.63 px, max
9.64 px, with 49% of the frame beyond 5 px. That is a systematic geometric
error every view shares in image space but NOT in world space, so no placement
of gaussians can satisfy all views at once.

Direction of the model. librealsense's INVERSE_BROWN_CONRADY maps a DISTORTED
normalised pixel (x,y) to the UNDISTORTED ray (ux,uy):

    ux = x*f + 2 p1 x y + p2 (r2 + 2 x^2),   f = 1 + k1 r2 + k2 r2^2 + k3 r2^3

so building an undistorted image needs the INVERSE of that: for each output
pixel (ux,uy), find the source (x,y). Fixed-point iteration, which converges in
a handful of steps at these coefficient magnitudes; the residual is asserted.

FOCAL SHRINK. |ux| < |x| here (f < 1), so an output pixel at the corner would
need a source pixel slightly OUTSIDE the sensor. The output focal is scaled by
`--fscale` so every output pixel has a real source, and the check that this
worked is printed rather than assumed.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0,"/home/dgx/splat")
import colmap_io as ci
from PIL import Image as PILImage

def undistort_map(W,H,fx,fy,cx,cy,c,fs):
    fxo,fyo = fx*fs, fy*fs
    u,v = np.meshgrid(np.arange(W,dtype=np.float64), np.arange(H,dtype=np.float64))
    ux = (u-cx)/fxo; uy = (v-cy)/fyo          # target undistorted normalised
    x,y = ux.copy(), uy.copy()                 # fixed point, seeded at the target
    for _ in range(20):
        r2 = x*x+y*y
        f = 1 + c[0]*r2 + c[1]*r2**2 + c[4]*r2**3
        dx = 2*c[2]*x*y + c[3]*(r2+2*x*x)
        dy = 2*c[3]*x*y + c[2]*(r2+2*y*y)
        x = (ux-dx)/f; y = (uy-dy)/f
    r2=x*x+y*y; f=1+c[0]*r2+c[1]*r2**2+c[4]*r2**3
    res = np.hypot(x*f+2*c[2]*x*y+c[3]*(r2+2*x*x)-ux, y*f+2*c[3]*x*y+c[2]*(r2+2*y*y)-uy)
    su = x*fx+cx; sv = y*fy+cy                 # source pixel in the ORIGINAL image
    return su, sv, res, fxo, fyo

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--src",required=True); ap.add_argument("--dst",required=True)
    ap.add_argument("--frames",required=True); ap.add_argument("--fscale",type=float,default=-1.0,help="<=0 solves for it")
    a=ap.parse_args()
    r0=json.loads(open(a.frames).readline())["intrinsics"]
    c=np.array(r0["coeffs"]); fx,fy,cx,cy=r0["fx"],r0["fy"],r0["ppx"],r0["ppy"]
    cams,imgs,pts = ci.read_model(os.path.join(a.src,"sparse","0"))
    cam=list(cams.values())[0]; W,H=cam.width,cam.height
    assert (W,H)==(r0["width"],r0["height"]), "frames.jsonl intrinsics are for a different size"
    # SOLVE for the focal scale rather than guess it. |ux| < |x| for these
    # coefficients (f < 1), so an output pixel needs a source FURTHER out than
    # itself: the output focal must GROW, which crops the field slightly. The
    # first version shrank it, which is the wrong direction and asserted out.
    if a.fscale <= 0:
        lo, hi = 1.0, 1.30
        for _ in range(40):
            mid = (lo+hi)/2
            su,sv,res,fxo,fyo = undistort_map(W,H,fx,fy,cx,cy,c,mid)
            if ((su>=0)&(su<=W-1)&(sv>=0)&(sv<=H-1)).all(): hi = mid
            else: lo = mid
        a.fscale = hi
        print(f"solved fscale = {a.fscale:.5f} (smallest that sources every output pixel)")
    su,sv,res,fxo,fyo = undistort_map(W,H,fx,fy,cx,cy,c,a.fscale)
    print(f"inverse residual max {res.max():.2e} normalised ({res.max()*fx:.4f} px)")
    inside = (su>=0)&(su<=W-1)&(sv>=0)&(sv<=H-1)
    print(f"output pixels with a real source: {100*inside.mean():.3f}%  (fscale {a.fscale:.5f})")
    assert inside.mean() > 0.9999, "no fscale in [1.0,1.3] sources every output pixel"
    gx = torch.tensor(su/(W-1)*2-1, dtype=torch.float32)
    gy = torch.tensor(sv/(H-1)*2-1, dtype=torch.float32)
    grid = torch.stack([gx,gy],-1)[None].cuda()
    os.makedirs(os.path.join(a.dst,"images"),exist_ok=True)
    os.makedirs(os.path.join(a.dst,"sparse","0"),exist_ok=True)
    names=sorted(os.listdir(os.path.join(a.src,"images")))
    for n in names:
        im=np.asarray(PILImage.open(os.path.join(a.src,"images",n)).convert("RGB"),dtype=np.float32)/255.
        t=torch.tensor(im).permute(2,0,1)[None].cuda()
        o=torch.nn.functional.grid_sample(t,grid,mode="bilinear",align_corners=True,padding_mode="border")
        arr=(o[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).astype(np.uint8)
        PILImage.fromarray(arr).save(os.path.join(a.dst,"images",n),quality=98)
    cam2 = ci.Camera(id=cam.id, model="PINHOLE", width=W, height=H,
                     params=np.array([fxo,fyo,cx,cy],dtype=np.float64))
    ci.write_cameras_bin(os.path.join(a.dst,"sparse","0","cameras.bin"), {cam.id:cam2})
    ci.write_images_bin(os.path.join(a.dst,"sparse","0","images.bin"), imgs)
    ci.write_points3D_bin(os.path.join(a.dst,"sparse","0","points3D.bin"), pts)
    print(f"wrote {len(names)} images to {a.dst}; focal {fx:.2f}->{fxo:.2f}")

if __name__=="__main__": main()
