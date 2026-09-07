"""Self-contained 3D Gaussian Splatting trainer on top of gsplat.

Deliberately small: it depends on gsplat, torch, numpy and Pillow, and nothing
else. No nerfstudio, no viser, no pycolmap, no fused-ssim. Every one of those
is a chance for pip to decide it would like a different torch.

Dataset layout it expects (standard COLMAP):

    <scene>/
      images/                 the RGB frames, any name, .png/.jpg
      sparse/0/               cameras.bin  images.bin  points3D.bin
                              (or the .txt forms; .bin is preferred)

Usage:
    python train_colmap.py --data data/room_synth --out runs/room \
        --iters 7000 --sh-degree 3

Outputs:
    <out>/ckpt_<iter>.pt        gaussian parameters
    <out>/point_cloud.ply       a standard 3DGS .ply (opens in any splat viewer)
    <out>/renders/*.png         held-out renders at each eval step
    <out>/metrics.json          loss / PSNR history
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage

import colmap_io as ci
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy


# --------------------------------------------------------------------- dataset

class ColmapDataset:
    def __init__(self, root: str, factor: int = 1, test_every: int = 8,
                 device: str = "cuda"):
        self.root = root
        self.device = device

        sparse = None
        for cand in (os.path.join(root, "sparse", "0"),
                     os.path.join(root, "sparse"),
                     os.path.join(root, "colmap", "sparse", "0")):
            if os.path.isdir(cand) and any(
                    f.startswith("cameras.") for f in os.listdir(cand)):
                sparse = cand
                break
        if sparse is None:
            raise FileNotFoundError(
                f"no COLMAP sparse model under {root}. Expected {root}/sparse/0/")
        cams, imgs, pts = ci.read_model(sparse)

        img_dir = os.path.join(root, "images")
        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"missing image directory {img_dir}")

        nonpinhole = {c.model for c in cams.values() if not c.is_pinhole}
        if nonpinhole:
            print(f"  !! WARNING: camera model(s) {sorted(nonpinhole)} carry "
                  f"distortion which this trainer IGNORES. Run "
                  f"`colmap image_undistorter` and train on its output, or the "
                  f"reconstruction will be systematically wrong at the frame edges.")

        keys = sorted(imgs.keys(), key=lambda k: imgs[k].name)
        self.viewmats, self.Ks, self.paths, self.sizes = [], [], [], []
        for k in keys:
            im = imgs[k]
            c = cams[im.camera_id]
            p = os.path.join(img_dir, im.name)
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"images.bin names '{im.name}' but {p} does not exist")
            K = c.K().copy()
            W, H = c.width, c.height
            if factor > 1:
                W, H = W // factor, H // factor
                K[:2] /= factor
            self.viewmats.append(im.world_to_camera())
            self.Ks.append(K)
            self.paths.append(p)
            self.sizes.append((W, H))

        self.viewmats = torch.tensor(np.stack(self.viewmats), dtype=torch.float32)
        self.Ks = torch.tensor(np.stack(self.Ks), dtype=torch.float32)

        # Load every image up front. A room capture is a few hundred frames at
        # most; streaming from disk each step would dominate the step time.
        self.images = []
        for p, (W, H) in zip(self.paths, self.sizes):
            im = PILImage.open(p).convert("RGB")
            if im.size != (W, H):
                im = im.resize((W, H), PILImage.LANCZOS)
            self.images.append(torch.from_numpy(np.array(im)).float() / 255.0)
        self.images = torch.stack(self.images)

        self.points = torch.tensor(pts.xyz, dtype=torch.float32)
        self.points_rgb = torch.tensor(pts.rgb.astype(np.float32) / 255.0)

        n = len(self.paths)
        all_idx = np.arange(n)
        self.test_idx = all_idx[::test_every] if test_every > 0 else np.array([], int)
        self.train_idx = np.setdiff1d(all_idx, self.test_idx)

        # Scene scale: median distance of camera centres from their centroid.
        # Used to size the position learning rate, as in the reference 3DGS.
        c2w = torch.linalg.inv(self.viewmats)
        centres = c2w[:, :3, 3]
        self.scene_scale = float(
            (centres - centres.mean(0)).norm(dim=-1).median().clamp(min=1e-3)) * 1.1

        print(f"  {n} views ({len(self.train_idx)} train / {len(self.test_idx)} test), "
              f"{self.sizes[0][0]}x{self.sizes[0][1]}, {len(self.points)} seed points, "
              f"scene_scale={self.scene_scale:.3f}")


# ---------------------------------------------------------------- initialisation

def knn_scale(points: torch.Tensor, k: int = 4, chunk: int = 4096) -> torch.Tensor:
    """Mean distance to the k nearest neighbours, per point. Chunked brute force
    -- exact, and at a few 100k points it costs under a second on this GPU, so
    there is no reason to pull in a KNN library for it."""
    n = points.shape[0]
    out = torch.empty(n, device=points.device)
    for i in range(0, n, chunk):
        blk = points[i:i + chunk]
        d = torch.cdist(blk, points)
        knn = d.topk(min(k + 1, n), largest=False).values[:, 1:]
        out[i:i + chunk] = knn.mean(-1)
    return out.clamp(min=1e-6)


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / 0.28209479177387814


def build_gaussians(points, rgb, sh_degree, init_opacity, device, cap_scale):
    n = points.shape[0]
    dist = knn_scale(points.to(device))
    scales = torch.log(dist.clamp(max=cap_scale))[:, None].repeat(1, 3)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((n,), init_opacity, device=device))
    sh0 = rgb_to_sh0(rgb.to(device))[:, None, :]                      # [N,1,3]
    shN = torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3, device=device)  # [N,K-1,3]
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(points.to(device)),
        "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })
    return params


def make_optimizers(params, scene_scale, lr_scale=1.0):
    # Learning rates are the reference 3DGS values; `means` is scaled by the
    # scene extent because a position step must mean the same thing in a 2 m
    # room as in a 60 m courtyard.
    spec = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    return {k: torch.optim.Adam([{"params": params[k], "lr": v * lr_scale,
                                  "name": k}], eps=1e-15)
            for k, v in spec.items()}


# ----------------------------------------------------------------------- render

def render_view(params, viewmats, Ks, W, H, sh_degree, bg, near=0.01, far=1e10):
    means = params["means"]
    quats = params["quats"]
    scales = torch.exp(params["scales"])
    opacities = torch.sigmoid(params["opacities"])
    colors = torch.cat([params["sh0"], params["shN"]], 1)   # [N, K, 3]
    return rasterization(
        means=means, quats=quats, scales=scales, opacities=opacities,
        colors=colors, viewmats=viewmats, Ks=Ks, width=W, height=H,
        sh_degree=sh_degree, near_plane=near, far_plane=far,
        packed=False, absgrad=False, sparse_grad=False,
        rasterize_mode="classic", backgrounds=bg,
    )


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = torch.mean((a - b) ** 2).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


# -------------------------------------------------------------------------- ply

def save_ply(path, params, sh_degree):
    import struct
    p = {k: v.detach().cpu().numpy() for k, v in params.items()}
    n = p["means"].shape[0]
    sh0 = p["sh0"].reshape(n, -1)
    shN = p["shN"].transpose(0, 2, 1).reshape(n, -1)  # ply wants channel-major
    names = (["x", "y", "z", "nx", "ny", "nz"]
             + [f"f_dc_{i}" for i in range(sh0.shape[1])]
             + [f"f_rest_{i}" for i in range(shN.shape[1])]
             + ["opacity", "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3"])
    data = np.concatenate([
        p["means"], np.zeros((n, 3), np.float32), sh0, shN,
        p["opacities"].reshape(n, 1), p["scales"], p["quats"]], 1).astype(np.float32)
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {n}\n".encode())
        for nm in names:
            f.write(f"property float {nm}\n".encode())
        f.write(b"end_header\n")
        f.write(data.tobytes())


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="scene root holding images/ and sparse/0/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--factor", type=int, default=1, help="integer image downscale")
    ap.add_argument("--test-every", type=int, default=8, help="0 disables the holdout")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=0, help="0 = only at the end")
    ap.add_argument("--strategy", choices=["default", "mcmc"], default="default")
    ap.add_argument("--cap-max", type=int, default=1_000_000,
                    help="mcmc: hard cap on gaussian count")
    ap.add_argument("--init-colour", choices=["true", "grey", "random"],
                    default="true",
                    help="colour to seed the gaussians with; grey simulates a "
                         "point cloud carrying no per-point colour at all")
    ap.add_argument("--init-opacity", type=float, default=0.1)
    ap.add_argument("--cap-scale", type=float, default=0.5,
                    help="max initial gaussian radius, metres")
    ap.add_argument("--ssim-lambda", type=float, default=0.2)
    ap.add_argument("--bg", choices=["black", "white", "random"], default="black")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "renders"), exist_ok=True)

    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}  "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    print(f"loading {a.data}")
    ds = ColmapDataset(a.data, factor=a.factor, test_every=a.test_every, device=dev)

    seed_rgb = ds.points_rgb
    if a.init_colour == "grey":
        seed_rgb = torch.full_like(seed_rgb, 128.0 / 255.0)
    elif a.init_colour == "random":
        seed_rgb = torch.rand_like(seed_rgb)
    params = build_gaussians(ds.points, seed_rgb, a.sh_degree,
                             a.init_opacity, dev, a.cap_scale)
    opts = make_optimizers(params, ds.scene_scale)

    if a.strategy == "default":
        strategy = DefaultStrategy(
            refine_start_iter=500,
            refine_stop_iter=int(a.iters * 0.5),
            refine_every=100,
            reset_every=3000,
            verbose=False,
        )
    else:
        strategy = MCMCStrategy(cap_max=a.cap_max, verbose=False)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=ds.scene_scale)

    viewmats = ds.viewmats.to(dev)
    Ks = ds.Ks.to(dev)
    images = ds.images.to(dev)
    train_idx = ds.train_idx
    W, H = ds.sizes[0]

    if a.bg == "black":
        bg_fixed = torch.zeros(1, 3, device=dev)
    elif a.bg == "white":
        bg_fixed = torch.ones(1, 3, device=dev)
    else:
        bg_fixed = None

    history = []
    t_start = time.time()
    step_times = []
    for step in range(a.iters):
        # SH warm-up: introduce one band every 1000 steps, as in reference 3DGS.
        active_sh = min(a.sh_degree, step // 1000)

        i = int(train_idx[np.random.randint(len(train_idx))])
        gt = images[i:i + 1]
        bg = bg_fixed if bg_fixed is not None else torch.rand(1, 3, device=dev)

        torch.cuda.synchronize()
        t0 = time.time()

        renders, alphas, info = render_view(
            params, viewmats[i:i + 1], Ks[i:i + 1], W, H, active_sh, bg)
        rgb = renders[..., :3].clamp(0, 1)

        strategy.step_pre_backward(params=params, optimizers=opts, state=state,
                                   step=step, info=info)

        l1 = (rgb - gt).abs().mean()
        loss = l1
        if a.ssim_lambda > 0:
            loss = (1 - a.ssim_lambda) * l1 + a.ssim_lambda * (1 - _ssim(rgb, gt))
        if a.strategy == "mcmc":
            loss = loss + 1e-2 * torch.sigmoid(params["opacities"]).abs().mean() \
                        + 1e-2 * torch.exp(params["scales"]).abs().mean()

        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)

        kw = dict(params=params, optimizers=opts, state=state, step=step, info=info)
        if a.strategy == "mcmc":
            kw["lr"] = opts["means"].param_groups[0]["lr"]
        strategy.step_post_backward(**kw)

        torch.cuda.synchronize()
        step_times.append(time.time() - t0)

        if step % 100 == 0 or step == a.iters - 1:
            n_gauss = params["means"].shape[0]
            p = psnr(rgb, gt)
            rate = 1.0 / (np.mean(step_times[-100:]) + 1e-9)
            print(f"  step {step:6d}  loss {loss.item():.5f}  l1 {l1.item():.5f}  "
                  f"psnr(train) {p:5.2f}  N {n_gauss:8d}  {rate:6.1f} it/s")
            history.append(dict(step=step, loss=float(loss.item()),
                                l1=float(l1.item()), train_psnr=p,
                                n_gaussians=int(n_gauss)))

        if a.eval_every and (step + 1) % a.eval_every == 0 and len(ds.test_idx):
            ev = evaluate(params, viewmats, Ks, images, ds.test_idx, W, H,
                          a.sh_degree, bg_fixed if bg_fixed is not None
                          else torch.zeros(1, 3, device=dev), a.out, step)
            print(f"  ---- eval @ {step + 1}: test PSNR {ev:.2f} dB")
            history.append(dict(step=step + 1, test_psnr=ev))

        if a.save_every and (step + 1) % a.save_every == 0:
            torch.save({k: v.detach().cpu() for k, v in params.items()},
                       os.path.join(a.out, f"ckpt_{step + 1}.pt"))

    total = time.time() - t_start
    torch.save({k: v.detach().cpu() for k, v in params.items()},
               os.path.join(a.out, f"ckpt_{a.iters}.pt"))
    save_ply(os.path.join(a.out, "point_cloud.ply"), params, a.sh_degree)

    final_eval = None
    if len(ds.test_idx):
        final_eval = evaluate(params, viewmats, Ks, images, ds.test_idx, W, H,
                              a.sh_degree,
                              bg_fixed if bg_fixed is not None
                              else torch.zeros(1, 3, device=dev), a.out, a.iters)

    summary = dict(
        iters=a.iters, seconds=total, it_per_s=a.iters / total,
        median_step_ms=float(np.median(step_times) * 1000),
        n_gaussians=int(params["means"].shape[0]),
        final_test_psnr=final_eval, resolution=[W, H],
        n_train=int(len(train_idx)), n_test=int(len(ds.test_idx)),
        peak_gpu_mb=torch.cuda.max_memory_allocated() / 1e6,
        history=history,
    )
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\ndone in {total:.1f}s  ({a.iters / total:.1f} it/s, "
          f"median step {np.median(step_times) * 1000:.1f} ms)")
    print(f"gaussians: {params['means'].shape[0]}   "
          f"peak GPU {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
    if final_eval is not None:
        print(f"FINAL HELD-OUT PSNR: {final_eval:.2f} dB")
    print(f"wrote {a.out}/point_cloud.ply and {a.out}/metrics.json")


@torch.no_grad()
def evaluate(params, viewmats, Ks, images, idx, W, H, sh_degree, bg, out, step):
    tot = 0.0
    for j, i in enumerate(idx):
        i = int(i)
        r, _, _ = render_view(params, viewmats[i:i + 1], Ks[i:i + 1], W, H,
                              sh_degree, bg)
        rgb = r[..., :3].clamp(0, 1)
        tot += psnr(rgb, images[i:i + 1])
        if j < 3:
            arr = (rgb[0].cpu().numpy() * 255).astype(np.uint8)
            PILImage.fromarray(arr).save(
                os.path.join(out, "renders", f"step{step + 1:06d}_test{i:04d}.png"))
    return tot / len(idx)


# A small SSIM. gsplat's examples use fused-ssim, which is another CUDA
# extension to compile; this is pure torch, runs on GPU and is fast enough that
# it is not the bottleneck.
_WIN = 11
_SIGMA = 1.5


def _gauss_win(device, dtype):
    g = torch.arange(_WIN, device=device, dtype=dtype) - _WIN // 2
    g = torch.exp(-(g ** 2) / (2 * _SIGMA ** 2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.expand(3, 1, _WIN, _WIN).contiguous()


def _ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b are [B, H, W, 3] in [0, 1]."""
    a = a.permute(0, 3, 1, 2)
    b = b.permute(0, 3, 1, 2)
    w = _gauss_win(a.device, a.dtype)
    pad = _WIN // 2
    mu_a = F.conv2d(a, w, padding=pad, groups=3)
    mu_b = F.conv2d(b, w, padding=pad, groups=3)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sa = F.conv2d(a * a, w, padding=pad, groups=3) - mu_a2
    sb = F.conv2d(b * b, w, padding=pad, groups=3) - mu_b2
    sab = F.conv2d(a * b, w, padding=pad, groups=3) - mu_ab
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_ab + c1) * (2 * sab + c2)) / ((mu_a2 + mu_b2 + c1) * (sa + sb + c2))
    return m.mean()


if __name__ == "__main__":
    main()
