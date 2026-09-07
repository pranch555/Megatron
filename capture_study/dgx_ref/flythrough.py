"""Render a fly-through of a trained splat along its own capture path.

    /home/dgx/splat/venv/bin/python flythrough.py --run runs/room1 --data data/room1

A gaussian fit is photorealistic NEAR the views it was trained on and haze far
outside them, so the path is built FROM the training cameras rather than from
a bounding box: smoothed, so it glides, and staying on the trajectory the
capture actually covered.
"""
import argparse, math, os, sys
import numpy as np, torch
sys.path.insert(0, "/home/dgx/splat")
from train_colmap import render_view
import colmap_io

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", default="")
ap.add_argument("--frames", type=int, default=120)
ap.add_argument("--sh-degree", type=int, default=3)
ap.add_argument("--out", default="")
a = ap.parse_args()

run, data = a.run, a.data
ck = a.ckpt or os.path.join(run, "ckpt_7000.pt")
out = a.out or os.path.join(run, "fly")
os.makedirs(out, exist_ok=True)
dev = "cuda"

p = torch.load(ck, map_location=dev, weights_only=False)
params = {k: v.to(dev) for k, v in p.items()}
print("gaussians:", params["means"].shape[0])

cams, imgs, _ = colmap_io.read_model(os.path.join(data, "sparse", "0"))
recs = sorted(imgs.values(), key=lambda r: r.name)
cam = cams[recs[0].camera_id]
W, H = int(cam.width), int(cam.height)
K = torch.tensor(cam.K(), dtype=torch.float32, device=dev)[None]
print(f"{len(recs)} training views at {W}x{H}")

# camera-to-world for each training view
C2W = []
for r in recs:
    R = colmap_io.qvec2rotmat(r.qvec)          # world -> camera
    t = np.asarray(r.tvec, dtype=np.float64)
    Rw = R.T
    C2W.append((Rw, -Rw @ t))

eyes = np.array([c[1] for c in C2W])
fwds = np.array([c[0] @ np.array([0.0, 0.0, 1.0]) for c in C2W])

def smooth(x, k=21):
    k = min(k, len(x) | 1)
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(xp[:, i], ker, "valid") for i in range(x.shape[1])], 1)

eyes_s, fwds_s = smooth(eyes), smooth(fwds)
fwds_s /= np.linalg.norm(fwds_s, axis=1, keepdims=True)

# resample to the requested frame count
idx = np.linspace(0, len(eyes_s) - 1, a.frames)
def lerp(arr):
    lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, len(arr) - 1)
    f = (idx - lo)[:, None]
    return arr[lo] * (1 - f) + arr[hi] * f
E, F = lerp(eyes_s), lerp(fwds_s)
F /= np.linalg.norm(F, axis=1, keepdims=True)

up_w = np.array([0.0, 0.0, 1.0])
bg = torch.zeros(1, 3, device=dev)
for i in range(a.frames):
    f = F[i]
    r = np.cross(f, up_w)
    n = np.linalg.norm(r)
    r = r / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    u = np.cross(f, r)                       # optical +Y is DOWN
    Rw = np.stack([r, u, f], axis=1)         # columns: camera axes in world
    Rcw = Rw.T
    t = -Rcw @ E[i]
    vm = np.eye(4); vm[:3, :3] = Rcw; vm[:3, 3] = t
    viewmats = torch.tensor(vm, dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        img, _, _ = render_view(params, viewmats, K, W, H, a.sh_degree, bg)
    arr = (img[0].clamp(0, 1) * 255).byte().cpu().numpy()
    from PIL import Image
    Image.fromarray(arr).save(os.path.join(out, f"{i:04d}.png"))
    if i % 20 == 0: print(f"  {i}/{a.frames}")
print("wrote", out)
