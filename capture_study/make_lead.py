"""Rebuild a COLMAP model with the camera poses advanced in TIME by `lead`.

WHY THIS IS THE RIGHT OPERATION. The refined pose corrections measured against
the trained model are proportional to angular velocity with a slope of ~204 ms
(r = +0.66). A correction proportional to velocity is a CLOCK ERROR, not a
calibration error: every frame is being handed the pose from `lead` seconds
before its own shutter. FAST-LIO's internal lag has been measured on this
robot at 126-330 ms four separate times (CLAUDE.md 20.11, 21.3, 23.5), and the
camera path deliberately uses the RAW pose rather than the led one (CLAUDE.md
27.3), so it inherits that lag in full.

WHY SCREW INTERPOLATION AND NOT LERP+SLERP. T_wc(t) = T_wb(t) @ T_bc with a
CONSTANT extrinsic, and

    T_wc(a) @ exp(s log(T_wc(a)^-1 T_wc(b)))
      = T_wb(a) @ exp(s log(T_wb(a)^-1 T_wb(b))) @ T_bc

because exp(Ad_T x) = T exp(x) T^-1, so the extrinsic cancels exactly. That
means interpolating the CAMERA poses in SE(3) is identical to interpolating the
BODY poses and re-composing -- and no session meta.json is needed. Interpolating
the camera CENTRE linearly instead would cut the chord of the arc the camera
swings through on its 0.09-0.4 m lever: at 45 deg of turn over one 0.85 s
sample gap that is r(1-cos(th/2)) = 30 mm of error, which is the size of the
thing being corrected.

WHAT IT CANNOT DO. The recorded poses are 0.85 s apart, so this assumes
constant twist across a sample gap. It recovers the average motion, not the
instantaneous one. The production fix is to look the pose up at the corrected
time in the 40 Hz stream on the robot; this is what can be done offline with
what the session stored.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dgx_ref'))
import colmap_io as ci

def hat(w):
    return np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]])

def se3_log(T):
    R, p = T[:3,:3], T[:3,3]
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3), p.copy()
    w = th/(2*np.sin(th))*np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    W = hat(w)
    Vinv = (np.eye(3) - W/2
            + (1/th**2 - (1+np.cos(th))/(2*th*np.sin(th))) * (W@W))
    return w, Vinv @ p

def se3_exp(w, v):
    th = np.linalg.norm(w)
    if th < 1e-9:
        T = np.eye(4); T[:3,3] = v; return T
    W = hat(w)
    R = np.eye(3) + np.sin(th)/th*W + (1-np.cos(th))/th**2*(W@W)
    V = np.eye(3) + (1-np.cos(th))/th**2*W + (th-np.sin(th))/th**3*(W@W)
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = V @ v
    return T

def c2w(R_wc_to_c, t):
    T = np.eye(4); T[:3,:3] = R_wc_to_c; T[:3,3] = t
    return np.linalg.inv(T)          # camera-to-world

def interp(T_a, T_b, s):
    D = np.linalg.inv(T_a) @ T_b
    w, v = se3_log(D)
    return T_a @ se3_exp(s*w, s*v)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="existing sparse/0 dir")
    ap.add_argument("--frames", required=True, help="frames.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lead", type=float, required=True, help="seconds to advance the pose")
    a = ap.parse_args()
    cams, imgs, pts = ci.read_model(a.src)
    rows = [json.loads(l) for l in open(a.frames)]
    order = sorted(imgs.values(), key=lambda im: im.name)
    assert len(order) == len(rows), f"{len(order)} images vs {len(rows)} rows"
    t = np.array([r["t_node_s"] for r in rows])       # estimated shutter time, node clock
    T = np.stack([c2w(ci.qvec2rotmat(im.qvec), im.tvec) for im in order])  # camera-to-world
    n = len(t)
    out = {}
    nex = 0
    for i, im in enumerate(order):
        tt = t[i] + a.lead
        j = int(np.searchsorted(t, tt) - 1)
        j = max(0, min(n-2, j))
        s = (tt - t[j]) / max(t[j+1]-t[j], 1e-9)
        if s < 0 or s > 1: nex += 1
        Tn = interp(T[j], T[j+1], s)                  # extrapolates when s outside [0,1]
        Tw = np.linalg.inv(Tn)                        # back to world-to-camera
        out[im.id] = ci.Image(id=im.id, qvec=ci.rotmat2qvec(Tw[:3,:3]), tvec=Tw[:3,3],
                              camera_id=im.camera_id, name=im.name,
                              xys=np.zeros((0,2)), point3D_ids=np.zeros((0,), np.int64))
    os.makedirs(a.out, exist_ok=True)
    ci.write_cameras_bin(os.path.join(a.out,"cameras.bin"), cams)
    ci.write_images_bin(os.path.join(a.out,"images.bin"), out)
    ci.write_points3D_bin(os.path.join(a.out,"points3D.bin"), pts)
    # how far did the poses actually move
    C0 = np.stack([T[i][:3,3] for i in range(n)])
    C1 = np.stack([c2w(ci.qvec2rotmat(out[im.id].qvec), out[im.id].tvec)[:3,3] for im in order])
    d = np.linalg.norm(C1-C0, axis=1)
    print(f"lead {a.lead:+.3f} s -> wrote {a.out}; {nex} frames extrapolated; "
          f"camera centre moved median {np.median(d)*1000:.1f} mm, p90 {np.percentile(d,90)*1000:.1f}, max {d.max()*1000:.1f}")

if __name__ == "__main__":
    main()
