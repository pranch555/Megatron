#!/usr/bin/env python3
"""Rise and fall of the wheels, on the log's own clock, so the wheel-log to gyro
question cannot touch it. Fits dead time + first order, seen through the encoder
window (150-170 ms), to the median of the starts or stops."""
import pathlib
import sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "sim"))
import tank_spec_sim as S

d = np.load(sys.argv[1]); L = d["log"]; W = float(d["wall_minus_log"]); t_i = d["imu"][:, 0]
L = L[(L[:, 0]+W >= t_i[0]) & (L[:, 0]+W <= t_i[-1])]
t, wl, wr, el, er = L[:, 0], L[:, 9], L[:, 10], L[:, 11], L[:, 12]
act = np.abs(wl)+np.abs(wr)
tg = np.arange(-.1, 1.0, .02)

def collect(kind, edge):
    out, tgt = [], []
    for i in range(60, len(L)-70):
        if edge == "rise":
            if not (act[i] > 3 and act[i-1] < 1e-3 and act[i-25:i].max() < 1e-3 and np.ptp(act[i:i+35]) < .3):
                continue
            a, b = wl[i], wr[i]
        else:
            if not (act[i] < 1e-3 and act[i-1] > 3 and np.ptp(act[i-40:i-1]) < .3 and act[i:i+25].max() < 1e-3):
                continue
            a, b = wl[i-1], wr[i-1]
        if kind == "pivot" and abs(a+b) < .8:
            y = (er-el)/(b-a); w = abs(b-a)/2
        elif kind == "forward" and abs(a-b) < .3 and a > 0:
            y = (el+er)/(a+b); w = abs(a+b)/2
        elif kind == "reverse" and abs(a-b) < .3 and a < 0:
            y = (el+er)/(a+b); w = abs(a+b)/2
        else:
            continue
        g = np.isfinite(y)
        out.append(np.interp(t[i]+tg, t[g], y[g])); tgt.append(w)
    return np.array(out), np.array(tgt)

def model(edge, d0, tau, win):
    tt = np.arange(-.5, 1.3, .002)
    s = np.where(tt < d0, 0.0, 1-np.exp(-(tt-d0)/tau)) if edge == "rise" else np.where(tt < d0, 1.0, np.exp(-(tt-d0)/tau))
    n = int(win/.002)
    ma = np.convolve(np.concatenate([np.full(n-1, s[0]), s]), np.ones(n)/n, mode="valid")
    return np.interp(tg, tt, ma)

for edge in ("rise", "fall"):
    for kind in ("forward", "reverse", "pivot"):
        Y, T = collect(kind, edge)
        if len(Y) < 2:
            print(f"{edge:4s} {kind:8s} n {len(Y)}, too few"); continue
        m = np.median(Y, axis=0)
        res = []
        for win in (.15, .17):
            best = min(((np.sum((model(edge, d0, tau, win)-m)**2), d0, tau)
                        for d0 in np.arange(0, .31, .01) for tau in np.arange(.02, .61, .01)))
            res.append(best)
        err, d0, tau = res[0]
        rms = (err/len(tg))**.5
        sim = np.interp(np.median(T), [k[0] for k in S.RISE_TAU_KNOTS], [k[1] for k in S.RISE_TAU_KNOTS]) if edge == "rise" else S.FALL_TAU_S
        lo, hi = sim*S.RAND_TAU_SCALE[0], sim*S.RAND_TAU_SCALE[1]
        print(f"{edge:4s} {kind:8s} n {len(Y):2d}, wheel {np.median(T):.2f} rad/s | dead {d0*1e3:3.0f} ms, tau {tau*1e3:3.0f} ms (rms {rms:.3f}; 170 ms window: {res[1][1]*1e3:.0f}, {res[1][2]*1e3:.0f}) | sim tau {sim*1e3:.0f}, trained {lo*1e3:.0f}-{hi*1e3:.0f}")
