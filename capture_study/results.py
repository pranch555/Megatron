"""Collect every run into one table. Held-out set is IDENTICAL in all rows:
`--sharp-frac` filters only train_idx, never ds.test_idx, so n_test == 35
everywhere and the PSNRs are like for like."""
import json, os
RUNS = [
 ("room1",       "existing 7k baseline",                 "/home/dgx/splat/runs/room1/metrics.json"),
 ("room2",       "existing 30k, roll corrected",         "/home/dgx/splat/runs/room2/metrics.json"),
 ("cs_base",     "my harness, 7k (control)",             "/home/dgx/splat/runs/cs_base/metrics.json"),
 ("cs_pose",     "+ free per-view pose opt",             "/home/dgx/splat/runs/cs_pose/metrics.json"),
 ("cs_rand121",  "121 RANDOM views (control)",           "/home/dgx/splat/runs/cs_rand121/metrics.json"),
 ("cs_sharp",    "121 SHARPEST views",                   "/home/dgx/splat/runs/cs_sharp/metrics.json"),
 ("cs_both",     "121 sharpest + pose opt",              "/home/dgx/splat/runs/cs_both/metrics.json"),
 ("cs_lead25",   "+ pose lookup shifted 0.25 s",         "/home/dgx/splat/runs/cs_lead25/metrics.json"),
 ("cs_undist",   "+ lens undistorted",                   "/home/dgx/splat/runs/cs_undist/metrics.json"),
 ("cs_ul",       "+ undistorted AND 0.25 s lead",        "/home/dgx/splat/runs/cs_ul/metrics.json"),
 ("cs_best",     "+ both, quality-selected frames",      "/home/dgx/splat/runs/cs_best/metrics.json"),
 ("room_hd_30k", "SYNTHETIC control",                    "/home/dgx/splat/runs/room_hd_30k/metrics.json"),
]
print(f"{'run':<12} {'what':<34} {'train':>6} {'test':>5} {'PSNR':>7} {'grad':>7} {'refined':>8} {'N':>9}")
for name, what, p in RUNS:
    if not os.path.exists(p):
        print(f"{name:<12} {what:<34} {'(not run)':>6}"); continue
    d = json.load(open(p))
    gr = d.get("grad_ratio"); pr = d.get("test_psnr_pose_refined")
    print(f"{name:<12} {what:<34} {d['n_train']:>6} {d['n_test']:>5} "
          f"{d['final_test_psnr']:>7.2f} {('%.3f'%gr) if gr else '     -':>7} "
          f"{('%.2f'%pr) if pr else '       -':>8} {d['n_gaussians']:>9}")
