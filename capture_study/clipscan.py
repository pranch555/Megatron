import numpy as np, json, os, glob
from PIL import Image
d="/home/dgx/splat/data/room2/images"
rows=[json.loads(l) for l in open("/home/dgx/capture_study/frames.jsonl")]
out=[]
for i,f in enumerate(sorted(glob.glob(os.path.join(d,"*.jpg")))):
    a=np.asarray(Image.open(f).convert("RGB"))
    out.append(dict(i=i, hi=float((a.max(2)>=250).mean()), lo=float((a.max(2)<=6).mean()),
                    luma=rows[i]["meta"]["luma"], sharp=rows[i]["meta"]["sharpness"]))
json.dump(out,open("/home/dgx/capture_study/clip.json","w"))
hi=np.array([o["hi"] for o in out]); lu=np.array([o["luma"] for o in out])
print("clipped-highlight fraction over %d frames:"%len(out))
print("  median %.2f%%  p75 %.2f%%  p90 %.2f%%  max %.2f%%"%(np.median(hi)*100,np.percentile(hi,75)*100,np.percentile(hi,90)*100,hi.max()*100))
for t in (0.02,0.05,0.10,0.25):
    print("  frames with >%2.0f%% of pixels clipped: %3d  (%4.1f%% of the capture)"%(t*100,(hi>t).sum(),100*(hi>t).mean()))
print("  corr(luma, clipped fraction) = %+.3f"%np.corrcoef(lu,hi)[0,1])
lo=np.array([o["lo"] for o in out])
print("  clipped-SHADOW fraction: median %.3f%% max %.2f%%"%(np.median(lo)*100,lo.max()*100))
