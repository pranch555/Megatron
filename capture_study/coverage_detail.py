"""How much of the room was seen, and from how many genuinely different angles.

"Seen from two or more meaningfully different angles" needs a definition that
cannot be inflated. The MAX triangulation angle over all views is a bad one: two
views from opposite ends of a 2.2 m path give 130 deg for a point between them
while sampling only two directions. What a splat needs is angular DIVERSITY, so
the measure used here is the number of distinct 15 deg bins the viewing
directions fall into (15 deg because that is roughly where view-dependent
appearance and silhouette change enough to constrain a gaussian's shape).

The room's surface is taken to be the LiDAR CloudMap init cloud, which is
carved and metric and covers the whole room including the parts the camera
never faced. That is the point: it is the denominator the camera should be
judged against.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),'dgx_ref'))
from analyse_capture import load, visibility

import sys as _s
SPARSE = _s.argv[1] if len(_s.argv)>1 else 'model_room2/0'
cam,K,order,Rs,ts,C,fwd,pts = load(SPARSE)
P = pts.xyz.astype(np.float64)
W,H = cam.width, cam.height
vis,depth = visibility(K,Rs,ts,P,W,H)
nseen = vis.sum(0)
n = len(P)
print(f"room surface = {n} carved LiDAR voxel centres; {len(order)} camera views\n")

rng = np.random.default_rng(0)
cand = np.flatnonzero(nseen>=1)
samp = rng.choice(cand, size=min(40000,len(cand)), replace=False)
nbin = np.zeros(len(samp),int); maxang=np.zeros(len(samp)); spread=np.zeros(len(samp))
for j,pi in enumerate(samp):
    cs = C[vis[:,pi]]
    d = P[pi]-cs; d /= np.linalg.norm(d,axis=1,keepdims=True)
    g = np.clip(d@d.T,-1,1)
    maxang[j] = np.degrees(np.arccos(g.min()))
    # distinct 15 deg direction bins: greedy cover
    kept=[0]
    for q in range(1,len(d)):
        if all(np.degrees(np.arccos(np.clip(d[q]@d[k],-1,1)))>15.0 for k in kept): kept.append(q)
    nbin[j]=len(kept)
    spread[j]=np.degrees(np.arccos(g.min()))
frac_of_all = len(cand)/n
print("ANGULAR DIVERSITY per surface point (distinct viewing directions >15 deg apart)")
print(f"  {'directions':<12}{'% of SEEN surface':>20}{'% of WHOLE room':>18}")
for k in (1,2,3,4,6):
    f=(nbin>=k).mean()
    print(f"  >= {k:<9}{100*f:19.1f}%{100*f*frac_of_all:17.1f}%")
print(f"  median directions per seen point: {np.median(nbin):.0f}   mean {nbin.mean():.1f}")
print()
print("MAX TRIANGULATION ANGLE per seen point")
for q in (10,25,50,75,90):
    print(f"  p{q:<3d} {np.percentile(maxang,q):6.1f} deg")
print()
print("THE HEADLINE NUMBERS")
print(f"  never photographed at all              {100*(nseen==0).mean():5.1f}% of the room")
print(f"  seen, but from ONE direction only      {100*(nbin<2).mean()*frac_of_all:5.1f}%")
print(f"  seen from >=2 directions >15 deg apart {100*(nbin>=2).mean()*frac_of_all:5.1f}%")
print(f"  seen from >=3 directions >15 deg apart {100*(nbin>=3).mean()*frac_of_all:5.1f}%")
print()
# is the unseen part one region or speckle?
un = P[nseen==0]
zc = C[:,2].mean(); ctr = C.mean(0)
print("WHERE THE UNSEEN SURFACE IS")
print(f"  {100*(un[:,2]-zc>0.6).mean():5.1f}% of it is more than 0.6 m ABOVE the camera")
print(f"  {100*(np.linalg.norm(un[:,:2]-ctr[:2],axis=1)>3.0).mean():5.1f}% of it is more than 3 m from the path centre")
b=np.degrees(np.arctan2(un[:,1]-ctr[1],un[:,0]-ctr[0]))
hist,_=np.histogram(b,bins=12,range=(-180,180))
print(f"  bearing histogram (30 deg bins, from -180): {list(hist)}")
print(f"  -> {'CONCENTRATED' if hist.max()>3*np.median(hist[hist>0]) else 'SPREAD'} rather than speckle")
np.savez(SPARSE.replace('/','_')+'_cov.npz', nseen=nseen, samp=samp, nbin=nbin, maxang=maxang)
