# 3D Gaussian Splatting on the DGX Spark (spark-381b)

Everything lives in `/home/dgx/splat`. The RL environment at `/home/dgx/tank_venv`
is **untouched and was never at risk**: this is a separate venv, and every
install was `pip install --dry-run`-ed first and torch re-verified after.

```
/home/dgx/splat/
  setup.sh              reproduces the whole environment from scratch
  venv/                 python 3.12 + torch 2.13.0+cu130 + gsplat 1.6.0 (sm_121)
  gsplat/               source checkout, pinned commit
  colmap_io.py          COLMAP .bin/.txt reader + writer, numpy only
  make_synth_colmap.py  generates a synthetic textured-room COLMAP dataset
  train_colmap.py       THE TRAINER
  verify_gsplat.py      six correctness checks on the CUDA build
  bench_gsplat.py       rasteriser throughput vs gaussian count / resolution
  profile_step.py       where a real training step's time actually goes
  adam_cost.py          optimiser cost vs gaussian count and SH degree
  data/                 synthetic scenes
  runs/                 training outputs
```

## Environment

| | |
|---|---|
| host | spark-381b, NVIDIA GB10 (Blackwell) |
| compute capability | **12.1** (`sm_121`) |
| driver / CUDA | 580.173.02 / 13.0 |
| nvcc | `/usr/local/cuda-13.0/bin/nvcc` 13.0.88 (supports `compute_121`) |
| gcc | 11.5.0 |
| python | 3.12.3 |
| torch | **2.13.0+cu130**, from `https://download.pytorch.org/whl/cu130` |
| gsplat | **1.6.0**, source build, commit `28e794ca` (main @ 2026-09-03) |

Entire dependency surface: numpy, ninja, jaxtyping, rich, nvtx, Pillow. No
nerfstudio, no viser, no pycolmap, no fused-ssim, no opencv, **no torchvision**
(torchvision is the specific package that broke the Jetson — CLAUDE.md 15.10
trap 4 — and nothing here needs it).

## Run it

```bash
PY=/home/dgx/splat/venv/bin/python

$PY /home/dgx/splat/verify_gsplat.py            # environment self-check, ~30 s

$PY /home/dgx/splat/train_colmap.py \
    --data /home/dgx/splat/data/room_synth \
    --out  /home/dgx/splat/runs/room \
    --iters 30000 --sh-degree 3
```

| flag | meaning |
|---|---|
| `--factor N` | integer image downscale; halving resolution roughly halves the render half of the step |
| `--sh-degree {0..3}` | 0 = flat colour, 3 = full view-dependence. Bands fade in one per 1000 steps. **This is the biggest speed lever at high gaussian counts** — see timings |
| `--strategy {default,mcmc}` | `default` = adaptive density control (reference 3DGS); `mcmc` + `--cap-max N` = fixed gaussian budget |
| `--test-every N` | hold out every Nth view (default 8); `0` trains on everything |
| `--eval-every N` | held-out PSNR + sample renders every N steps |
| `--init-colour {true,grey,random}` | what to seed gaussian colour with; `grey` simulates a point cloud with no per-point colour |
| `--bg {black,white,random}` | background composited behind the splats |

Outputs: `ckpt_<iters>.pt`, `point_cloud.ply` (standard 62-property 3DGS PLY —
opens in SuperSplat, antimatter15/splat, the Inria viewer), `renders/*.png`,
`metrics.json`.

---

## Measured results

All on this GB10, sharing the box with an idle-ish sglang server.

### Correctness

`verify_gsplat.py` — **all checks pass**: torch still `2.13.0+cu130` with CUDA
after the gsplat install; `csrc.so` contains **`sm_121`** cubins (checked with
`cuobjdump --list-elf`, not inferred); a single white gaussian at a known 3D
point lands **0.71 px** from its analytically projected pixel; gradients are
finite and non-zero for all five parameter groups.

### Training

Synthetic textured room, 6.0 x 5.0 x 2.6 m, camera inside it. Held-out PSNR is
on views the trainer never saw (every 8th).

| scene | views | res | iters | seed pts | final gaussians | wall time | it/s | median step | peak GPU | **held-out PSNR** |
|---|---|---|---|---|---|---|---|---|---|---|
| room_synth | 40 | 640x480 | 300 | 30 k | 30 k | 2.2 s | 134 | 5.5 ms | 1.0 GB | 25.8 dB |
| room_synth | 40 | 640x480 | 7 000 | 30 k | 705 k | **156 s** | 44.9 | 26.6 ms | 1.3 GB | **34.3 dB** |
| room_hd | 200 | 1280x720 | 30 000 | 150 k | 4.37 M | **4030 s (67 min)** | 7.4 | 161.9 ms | 9.1 GB | **38.9 dB** |

Held-out PSNR trajectory on the 30 k run: 37.4 (5 k), 37.7 (10 k), 37.6 (15 k),
38.6 (20 k), 38.7 (25 k), **38.9 (30 k)**. Most of the quality is there by
10 000 iterations; the last 15 000 buy 1.2 dB.

A held-out render at 7 000 iterations is visually indistinguishable from ground
truth; mean absolute pixel difference **0.0063**.

### Where the time goes — the optimiser, not the rasteriser

Profiled at 4 M gaussians, 1280x720, room-interior geometry:

```
  rasterise forward                15.7 ms
  + backward                       33.1 ms
  + SSIM term                      45.8 ms
  Adam over all 6 tensors          81.6 ms   <-- larger than everything above
```

At 4 M gaussians the parameter tensors hold **236 M scalars**, of which the
degree-3 SH rest coefficients (`shN`, 45 per gaussian) are 76%. Adam touches
every one of them, three times, every step.

| gaussians | SH degree | M scalars | Adam ms/step |
|---|---|---|---|
| 1 M | 0 | 14 | 3.6 |
| 1 M | 1 | 23 | 6.5 |
| 1 M | 3 | 59 | 18.8 |
| 4 M | 0 | 56 | 18.9 |
| 4 M | 1 | 92 | 31.3 |
| 4 M | 3 | 236 | 81.6 |

**Practical consequence:** if a real room run is too slow, drop `--sh-degree`
to 1 or cap the count with `--strategy mcmc --cap-max 1500000` **before**
reaching for `--factor`. Going from degree 3 to degree 1 at 4 M gaussians saves
50 ms/step, which is **25 minutes off a 30 000-iteration run**. Halving
resolution only touches the 46 ms render half.

### Isolated rasteriser throughput (`bench_gsplat.py`)

Forward + backward only, gaussians spread through a cube. **These are
optimistic** — 2-4x faster than a real step, because a room interior puts every
gaussian in the frustum with dense tile overlap, and because Adam and SSIM are
excluded. Use the training table above for planning; use this one for scaling
behaviour.

```
       res    N gauss   ms/step    it/s   peak MB
640x480      100,000      2.03   492.6        63
640x480    1,000,000     15.57    64.2       595
640x480    3,000,000     29.44    34.0      1762
1280x720   1,000,000     22.83    43.8       610
1280x720   3,000,000     38.56    25.9      1797
1920x1080  1,000,000     37.53    26.6       642
1920x1080  3,000,000     58.52    17.1      1862
```

### Estimating a real room

For a 200-frame 720p capture of a domestic room, expect **roughly an hour** for
a full 30 000-iteration run and ~4 M gaussians at 9 GB. That is with the
default adaptive density control; the count is emergent, not chosen. Rules of
thumb from the above:

- 7 000 iterations gets most of the way and takes a few minutes at 640x480.
- Quality plateaus around 10 000-20 000 on a clean scene.
- GPU memory scales with gaussian count, not resolution: 9.1 GB at 4.4 M. The
  GB10's unified 128 GB means memory is not the binding constraint here.

### Initialisation colour — measured, because it was asked

40 views, 640x480, 3 000 iterations, identical seed, held-out PSNR:

| step | true colours, 30 k pts | **grey (128,128,128), 30 k pts** | random, 30 k pts | true colours, only 6 k pts |
|---|---|---|---|---|
| 250 | 25.30 | 16.79 | 22.98 | — |
| 500 | 27.28 | 22.80 | 25.29 | 22.64 |
| 1000 | 31.78 | 29.20 | 29.76 | 27.81 |
| 1500 | 33.44 | 32.12 | 32.34 | 31.48 |
| 2000 | 34.07 | 33.44 | 33.36 | 32.85 |
| 3000 | **34.72** | **34.36** | 34.23 | **33.60** |

Two conclusions, both measured rather than argued:

1. **A wrong initial colour is a warm start, not a constraint.** Grey costs
   8.5 dB at 250 steps, 2.6 dB at 1 000, and **0.36 dB at 3 000** — roughly
   500-750 iterations of delay out of 3 000, and closing. The SH DC term is
   directly optimised, so it simply learns the colour.
2. **Dropping uncoloured points is strictly worse than keeping them grey.**
   Keeping 20% of the points because only those carry colour scores 33.60 dB;
   keeping all of them as grey scores 34.36 dB, and is ahead at every
   checkpoint from 1 000 onward. Missing geometry is expensive; wrong colour is
   cheap. **Emit uncoloured voxels as grey.**

---

## THE DATASET CONTRACT — what the converter must emit

Standard COLMAP layout. Nothing bespoke.

```
<scene>/
  images/
    <anything>.png | .jpg          one file per registered view
  sparse/0/
    cameras.bin                    (or cameras.txt)
    images.bin                     (or images.txt)
    points3D.bin                   (or points3D.txt)
```

`sparse/0` is looked for first, then `sparse/`, then `colmap/sparse/0/`. Binary
and text are both read; **binary is preferred and should be the default** —
`points3D.txt` for a 1 M-point cloud is ~100 MB of ASCII to parse every run.
Emit one form, not both: the reader takes `.bin` and never looks at `.txt`.

### Hard requirements

1. **`images.bin` names must resolve.** The `name` field is joined to
   `<scene>/images/` and must exist verbatim, including any subdirectory. The
   trainer raises rather than silently skipping — a view that quietly vanishes
   is a hole in the reconstruction nobody notices.

2. **Pose convention is COLMAP's, i.e. WORLD-TO-CAMERA.**
   `qvec = (qw, qx, qy, qz)`, `tvec = (tx, ty, tz)`, and

   ```
   X_camera = R(qvec) @ X_world + tvec
   ```

   The camera looks down its own **+Z**; **+X** is right in the image and **+Y**
   is **down**. This is *not* the OpenGL/NeRF convention (+Y up, looking down
   −Z). Robot odometry is normally camera-to-world, so invert it:

   ```python
   R = R_wc.T           # R_wc, C = the camera-to-world rotation and centre
   t = -R @ C
   ```

   If the source is +Y-up / −Z-forward, also negate rows 1 and 2 of `R` and
   entries 1 and 2 of `t`.

3. **Image dimensions must match `cameras.bin`.** The trainer resizes if they
   differ, but then the intrinsics are wrong for the pixels being supervised.

4. **Prefer `PINHOLE` (model id 1, params `fx fy cx cy`) or `SIMPLE_PINHOLE`
   (id 0, params `f cx cy`).** The trainer reads intrinsics from any COLMAP
   model but **ignores distortion coefficients entirely** and warns loudly if it
   sees a distorted model. For a real capture, run `colmap image_undistorter`
   (which rewrites both images and model to `PINHOLE`) and train on its output.
   Note gsplat 1.6 *can* model distortion natively via `radial_coeffs` /
   `tangential_coeffs` with `with_ut=True` (the 3DGUT path) — this trainer does
   not use it, deliberately, to keep the code small.

5. **`points3D` is the initialisation and it matters.** Each point needs `xyz`
   (float64, metres) and `rgb` (uint8), in the **same world frame and the same
   scale** as the poses. Tracks may be empty — the trainer never reads them.
   - 30 k points was enough for a 6 x 5 x 2.6 m room here (densified to 705 k).
     Denser converges faster. There is no hard floor; the job of the
     initialisation is to put at least one primitive near every surface, and
     adaptive density control supplies the rest.
   - The tank's LiDAR `CloudMap` voxel cloud exported as xyz+rgb is a **better**
     initialisation than COLMAP SfM would produce — metrically correct and
     carved. Do not mix in deprojected depth points to raise the count: those
     are uncarved and add primitives in front of and behind real surfaces.
   - Points and poses in different frames or at different scales is the single
     most common way to produce a dataset that trains to grey fog.

### Field-by-field binary layout

Little-endian throughout.

**cameras.bin**
```
uint64  num_cameras
repeat: int32 camera_id, int32 model_id, uint64 width, uint64 height,
        float64 params[num_params_for_model]
```
`model_id` 0 = SIMPLE_PINHOLE (3 params), 1 = PINHOLE (4), 2 = SIMPLE_RADIAL (4),
4 = OPENCV (8).

**images.bin**
```
uint64  num_images
repeat: int32 image_id
        float64 qw, qx, qy, qz
        float64 tx, ty, tz
        int32   camera_id
        char[]  name, NUL-terminated
        uint64  num_points2D
        repeat: float64 x, float64 y, int64 point3D_id     (-1 for no match)
```

**points3D.bin**
```
uint64  num_points
repeat: uint64 point3D_id
        float64 x, y, z
        uint8   r, g, b
        float64 reprojection_error
        uint64  track_length
        repeat: int32 image_id, int32 point2D_idx
```

`colmap_io.py` implements both directions; import it rather than re-deriving the
struct formats. `make_synth_colmap.py` is a worked example of writing a complete
model from scratch.

### Two self-checks the converter should run

1. **Colour reprojection.** Project the points into a few images with the poses
   just written, take the nearest point per pixel, and compare the image's pixel
   colour against the point's own `rgb`. The synthetic scene here scores mean
   absolute error **0.018**; anything above ~0.15 means poses and points are not
   in the same frame. This catches every convention error in two seconds.
   Its blind spot: it is a projection, so it cannot see an error that does not
   move pixels — on a capture that only ever faced one flat wall, a scale error
   passes.
2. **Non-projective scale check.** Distance from each point to its nearest
   camera centre. In a 6 m room nothing should be at 40 m or at 2 cm. This
   catches the gross scale and unit errors the projection test hides.

---

## What went wrong on the way, so it is not re-learned

**The gsplat build silently went serial and took over an hour.** `torch.utils.
cpp_extension` decides whether to use the parallel ninja backend by running
`ninja --version` **as a subprocess**, i.e. by PATH lookup — not by importing
it. Calling `$VENV/bin/pip` directly rather than activating the venv leaves
`$VENV/bin` off PATH, the pip-installed ninja is invisible, and torch prints
*one* warning line and falls back to the serial distutils backend. Measured:
55+ minutes to reach 35 of 50 objects serially, against 12 of 50 in the first
**20 seconds** with ninja. `setup.sh` now exports `PATH="$VENV/bin:..."` and
aborts if `torch.utils.cpp_extension.is_ninja_available()` is False.

> A dependency that is looked up by PATH rather than imported is invisible to
> every "is it installed" check that uses pip.

**One translation unit dominates the build.** `RasterizeToPixelsFromWorld3DGS
ParallelBatchFwd.cu` (1944 lines, heavily templated, added upstream 2026-08-25)
takes **~28 minutes of single-threaded `cicc`** at 7.8 GB RSS. With ninja and
`MAX_JOBS=8` the whole 50-object build is bounded by that one file: **~40
minutes wall**. It is not hung; leave it.

**`--no-build-isolation` is mandatory, not an optimisation.** gsplat's
`[build-system] requires` includes `torch>=2.7`. With isolation, pip creates a
build sandbox, downloads a *different* torch from PyPI, and compiles the CUDA
extension against that ABI. This is the CLAUDE.md 15.10 hazard in its exact
original form.

**No prebuilt gsplat wheel exists for aarch64 + CUDA 13 + sm_121.** Source build
is the only route.

**`colmap` itself is not installed** (`apt-cache policy colmap` offers
3.9.1-2build2 if `image_undistorter` is ever needed).

**Nothing ever touched torch.** Every install was dry-run first; the only
packages added beyond torch's own dependency set were `numpy ninja jaxtyping
rich nvtx Pillow gsplat`. Both venvs verified at the end: `/home/dgx/splat/venv`
and `/home/dgx/tank_venv` both report `2.13.0+cu130`, `cuda True`.
