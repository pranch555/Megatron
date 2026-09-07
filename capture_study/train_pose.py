"""train_colmap.py plus three interventions, so each can be measured alone.

It IMPORTS the existing trainer's dataset, render, strategy setup, SSIM and
learning rates rather than copying them, so a difference in the result is a
difference in the intervention and not in the harness.

  --opt-pose            optimise a per-image 6 DOF correction jointly with the
                        gaussians. Only TRAINING views get gradient, so a test
                        view's pose stays exactly as the odometry gave it and
                        the held-out number stays honest.
  --sharp-frac F        train only on the sharpest fraction F of frames, ranked
                        by the per-frame sharpness the CAPTURE recorded (a
                        stored JPEG measures the JPEG, so it cannot be
                        recomputed later - CLAUDE.md 27 / HANDOFF_COLOUR 4.2).
  --eval-pose-refine N  at the final eval, also report held-out PSNR after N
                        steps of test-time pose refinement. This separates "the
                        MODEL is blurry" from "the TEST POSE is wrong", which
                        the plain held-out number cannot.

Also reports the render/GT gradient-energy ratio, which is the thing that
actually says whether the model is still soup: PSNR conflates sharpness with
brightness, gradient energy does not.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/dgx/splat")
import colmap_io as ci
from train_colmap import (ColmapDataset, build_gaussians, make_optimizers,
                          render_view, psnr, save_ply, _ssim)
from gsplat.strategy import DefaultStrategy, MCMCStrategy

def so3_exp_batch(w):
    """w [B,3] -> [B,3,3]."""
    th = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-12)
    k = w/th
    B = w.shape[0]
    K = torch.zeros(B,3,3, device=w.device, dtype=w.dtype)
    K[:,0,1],K[:,0,2] = -k[:,2], k[:,1]
    K[:,1,0],K[:,1,2] =  k[:,2],-k[:,0]
    K[:,2,0],K[:,2,1] = -k[:,1], k[:,0]
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand(B,3,3)
    th = th[...,None]
    return I + torch.sin(th)*K + (1-torch.cos(th))*(K@K)

def apply_delta(viewmat, w, t):
    """viewmat [1,4,4] world->cam; w,t [1,3] correction in the CAMERA frame."""
    R = so3_exp_batch(w) @ viewmat[:, :3, :3]
    tr = viewmat[:, :3, 3] + t
    out = torch.eye(4, device=viewmat.device).expand(viewmat.shape[0],4,4).clone()
    out[:, :3, :3] = R; out[:, :3, 3] = tr
    return out

def grad_energy(x):
    return float(((x[...,1:,:,:]-x[...,:-1,:,:])**2).mean()
               + ((x[...,:,1:,:]-x[...,:,:-1,:])**2).mean())

@torch.no_grad()
def eval_plain(params, viewmats, Ks, images, idx, W, H, sh, bg):
    tot=0.0; gr=0.0; gg=0.0
    for i in idx:
        i=int(i)
        r,_,_ = render_view(params, viewmats[i:i+1], Ks[i:i+1], W, H, sh, bg)
        rgb=r[...,:3].clamp(0,1)
        tot += psnr(rgb, images[i:i+1]); gr += grad_energy(rgb[0]); gg += grad_energy(images[i])
    n=len(idx); return tot/n, gr/n, gg/n

def eval_pose_refined(params, viewmats, Ks, images, idx, W, H, sh, bg, steps):
    """Held-out PSNR when the TEST pose is also allowed to move. Isolates model
    quality from test-pose error. Not a substitute for the plain number."""
    tot=0.0
    for i in idx:
        i=int(i); gt=images[i:i+1]
        w=torch.zeros(1,3,device=gt.device,requires_grad=True)
        t=torch.zeros(1,3,device=gt.device,requires_grad=True)
        opt=torch.optim.Adam([w,t], lr=3e-3); best=-1
        for _ in range(steps):
            vm2=apply_delta(viewmats[i:i+1], w, t)
            r,_,_=render_view(params, vm2, Ks[i:i+1], W, H, sh, bg)
            rgb=r[...,:3].clamp(0,1); mse=((rgb-gt)**2).mean()
            opt.zero_grad(); mse.backward(); opt.step()
            with torch.no_grad():
                p=float(10*torch.log10(1/mse.clamp(min=1e-12)))
                best=max(best,p)
        tot+=best
    return tot/len(idx)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--iters",type=int,default=7000); ap.add_argument("--sh-degree",type=int,default=3)
    ap.add_argument("--factor",type=int,default=1); ap.add_argument("--test-every",type=int,default=8)
    ap.add_argument("--eval-every",type=int,default=1000)
    ap.add_argument("--strategy",choices=["default","mcmc"],default="default")
    ap.add_argument("--cap-max",type=int,default=1_000_000)
    ap.add_argument("--init-opacity",type=float,default=0.1); ap.add_argument("--cap-scale",type=float,default=0.5)
    ap.add_argument("--ssim-lambda",type=float,default=0.2); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--opt-pose",action="store_true")
    ap.add_argument("--pose-lr",type=float,default=1e-3)
    ap.add_argument("--pose-start",type=int,default=300)
    ap.add_argument("--sharp-frac",type=float,default=1.0)
    ap.add_argument("--sharp-json",default="/home/dgx/capture_study/sharpness.json")
    ap.add_argument("--eval-pose-refine",type=int,default=0)
    a=ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev="cuda"; os.makedirs(a.out,exist_ok=True); os.makedirs(os.path.join(a.out,"renders"),exist_ok=True)
    ds=ColmapDataset(a.data,factor=a.factor,test_every=a.test_every,device=dev)
    params=build_gaussians(ds.points, ds.points_rgb, a.sh_degree, a.init_opacity, dev, a.cap_scale)
    opts=make_optimizers(params, ds.scene_scale)
    W,H=ds.sizes[0]
    viewmats=ds.viewmats.to(dev); Ks=ds.Ks.to(dev); images=ds.images.to(dev)
    bg=torch.zeros(1,3,device=dev)
    n=len(ds.paths)
    train_idx=ds.train_idx.copy()

    if a.sharp_frac<1.0:
        sm=json.load(open(a.sharp_json))    # {basename: sharpness}
        s=np.array([sm[os.path.basename(p)] for p in ds.paths])
        keep=int(round(a.sharp_frac*len(train_idx)))
        ranked=train_idx[np.argsort(-s[train_idx])][:keep]
        train_idx=np.sort(ranked)
        print(f"  sharp-frac {a.sharp_frac}: training on {len(train_idx)} of "
              f"{len(ds.train_idx)} frames, sharpness >= {s[train_idx].min():.0f}")

    pose_w=torch.zeros(n,3,device=dev,requires_grad=True)
    pose_t=torch.zeros(n,3,device=dev,requires_grad=True)
    pose_opt=torch.optim.Adam([pose_w,pose_t],lr=a.pose_lr) if a.opt_pose else None

    strategy = (DefaultStrategy(refine_start_iter=500,refine_stop_iter=int(a.iters*0.5),
                                refine_every=100,reset_every=3000,verbose=False)
                if a.strategy=="default" else MCMCStrategy(cap_max=a.cap_max,verbose=False))
    strategy.check_sanity(params,opts); state=strategy.initialize_state(scene_scale=ds.scene_scale)

    history=[]; t0=time.time()
    for step in range(a.iters):
        active_sh=min(a.sh_degree, step//1000)
        i=int(train_idx[np.random.randint(len(train_idx))])
        gt=images[i:i+1]
        if pose_opt is not None and step>=a.pose_start:
            vm=apply_delta(viewmats[i:i+1], pose_w[i:i+1], pose_t[i:i+1])
        else:
            vm=viewmats[i:i+1]
        renders,alphas,info=render_view(params,vm,Ks[i:i+1],W,H,active_sh,bg)
        rgb=renders[...,:3].clamp(0,1)
        strategy.step_pre_backward(params=params,optimizers=opts,state=state,step=step,info=info)
        l1=(rgb-gt).abs().mean()
        loss=(1-a.ssim_lambda)*l1 + a.ssim_lambda*(1-_ssim(rgb,gt)) if a.ssim_lambda>0 else l1
        loss.backward()
        for o in opts.values(): o.step(); o.zero_grad(set_to_none=True)
        if pose_opt is not None:
            if step>=a.pose_start: pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
        kw=dict(params=params,optimizers=opts,state=state,step=step,info=info)
        if a.strategy=="mcmc": kw["lr"]=opts["means"].param_groups[0]["lr"]
        strategy.step_post_backward(**kw)
        if step%200==0:
            print(f"  step {step:6d} loss {loss.item():.5f} psnr(train) {psnr(rgb,gt):5.2f} N {params['means'].shape[0]}")
        if a.eval_every and (step+1)%a.eval_every==0 and len(ds.test_idx):
            p,gr,gg=eval_plain(params,viewmats,Ks,images,ds.test_idx,W,H,a.sh_degree,bg)
            print(f"  ---- eval @ {step+1}: test PSNR {p:.2f} dB  grad ratio {gr/gg:.3f}")
            history.append(dict(step=step+1,test_psnr=p,grad_ratio=gr/gg))
    total=time.time()-t0
    torch.save({k:v.detach().cpu() for k,v in params.items()}, os.path.join(a.out,f"ckpt_{a.iters}.pt"))
    save_ply(os.path.join(a.out,"point_cloud.ply"),params,a.sh_degree)
    p,gr,gg=eval_plain(params,viewmats,Ks,images,ds.test_idx,W,H,a.sh_degree,bg)
    pr=None
    if a.eval_pose_refine:
        pr=eval_pose_refined(params,viewmats,Ks,images,ds.test_idx,W,H,a.sh_degree,bg,a.eval_pose_refine)
    pose_stats=None
    if pose_opt is not None:
        tt=pose_t.detach().cpu().numpy()[train_idx]; ww=pose_w.detach().cpu().numpy()[train_idx]
        pose_stats=dict(mean_dt_mm=float(np.linalg.norm(tt,axis=1).mean()*1000),
                        mean_dr_deg=float(np.degrees(np.linalg.norm(ww,axis=1)).mean()),
                        sys_dt_mm=float(np.linalg.norm(tt.mean(0))*1000),
                        sys_dr_deg=float(np.degrees(np.linalg.norm(ww.mean(0)))))
    summary=dict(iters=a.iters,seconds=total,n_gaussians=int(params["means"].shape[0]),
                 final_test_psnr=p,grad_ratio=gr/gg,render_grad=gr,gt_grad=gg,
                 test_psnr_pose_refined=pr,n_train=int(len(train_idx)),n_test=int(len(ds.test_idx)),
                 opt_pose=bool(a.opt_pose),sharp_frac=a.sharp_frac,pose_stats=pose_stats,
                 resolution=[W,H],history=history)
    json.dump(summary,open(os.path.join(a.out,"metrics.json"),"w"),indent=2)
    print(f"\nFINAL held-out PSNR {p:.2f} dB   grad ratio {gr/gg:.3f}   N {params['means'].shape[0]}   {total:.0f}s")
    if pr is not None: print(f"held-out PSNR with test-time pose refinement: {pr:.2f} dB")
    if pose_stats: print("pose deltas:", pose_stats)

if __name__=="__main__": main()
