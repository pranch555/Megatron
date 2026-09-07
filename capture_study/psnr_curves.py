import json, numpy as np
for run in ["room1","room2","room_hd_30k","room7k"]:
    d=json.load(open(f"/home/dgx/splat/runs/{run}/metrics.json"))
    h=d["history"]
    keys=set()
    for e in h: keys|=set(e.keys())
    print("=== %s  final_test_psnr %.2f  n_gauss %d  res %s  ntrain %d ntest %d" % (
        run, d["final_test_psnr"], d["n_gaussians"], d["resolution"], d["n_train"], d["n_test"]))
    print("   history keys:", sorted(keys))
    tr=[(e["step"], e["train_psnr"], e.get("n_gaussians")) for e in h if "train_psnr" in e]
    te=[(e["step"], e[k]) for e in h for k in e if "test" in k and k!="step"]
    ps=np.array([t[1] for t in tr]); st=np.array([t[0] for t in tr])
    nb=10; chunk=max(1,len(tr)//nb)
    for lo in range(0,len(tr),chunk):
        w=ps[lo:lo+chunk]
        print("    step %6d  train_psnr mean %6.2f  min %6.2f max %6.2f  n_g %s" % (
            st[lo], w.mean(), w.min(), w.max(), tr[lo][2]))
    if te: print("    test entries:", [(s,round(p,2)) for s,p in te])
    print()
