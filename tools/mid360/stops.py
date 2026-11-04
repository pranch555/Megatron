#!/usr/bin/env python3
"""Coast after a key release, from a drive's npz (extract_drive3.py).

Integrates only until the AMR has stopped or the next key press, whichever is
first. Pivots read the gyro, straights read the wheels. The wheel figures still
hold the encoder window's 75 ms: subtract it (MID360_PLAN section 7).
"""
import sys

import numpy as np

d = np.load(sys.argv[1]); imu, L = d["imu"], d["log"]; W = float(d["wall_minus_log"])
t_i = imu[:, 0]; s0 = t_i < t_i[0]+25
u = imu[s0, 5:8].mean(axis=0); u /= np.linalg.norm(u)
gz = (imu[:, 2:5]-np.median(imu[s0, 2:5], axis=0))@u
gf = np.convolve(gz, np.ones(4)/4, mode="same")
k = (L[:, 0]+W >= t_i[0]) & (L[:, 0]+W <= t_i[-1]); L = L[k]; t = L[:, 0]+W
wl, wr, el, er = L[:, 9], L[:, 10], L[:, 11], L[:, 12]; act = abs(wl)+abs(wr)
P, S_ = [], []
for i in range(60, len(L)-60):
    if not (act[i] < 1e-3 and act[i-1] > 3 and np.ptp(act[i-50:i-1]) < .3):
        continue
    nxt = np.argmax(act[i:i+200] > 1e-3) if (act[i:i+200] > 1e-3).any() else 200   # steps to the next key
    T = t[i]; pause = nxt*.02
    if abs(wl[i-1]+wr[i-1]) < .8:
        tt = np.arange(T, T+pause, .005); g = np.interp(tt, t_i, gf)
        r0 = np.interp(np.arange(T-.3, T, .01), t_i, gz).mean()
        if abs(r0) < .5 or pause < .6:
            continue
        e = np.argmax(abs(g) < .05*abs(r0)) or len(g)-1
        P.append((abs(r0), pause, np.trapezoid(g[:e], tt[:e])/r0*1e3,
                  (tt[np.argmax(abs(g) < .5*abs(r0))]-T)*1e3, (tt[np.argmax(abs(g) < .1*abs(r0))]-T)*1e3))
    elif abs(wl[i-1]-wr[i-1]) < .3:
        v0 = .5*(wl[i-1]+wr[i-1])*.044; v = .5*(el[i:i+nxt]+er[i:i+nxt])*.044*np.sign(v0)
        if pause < .6:
            continue
        e = np.argmax(np.abs(v) < .03*abs(v0)) or len(v)-1
        c = np.nansum(np.abs(v[:e])*.02); S_.append((abs(v0), pause, c*100, c/abs(v0)*1e3, np.sign(v0)))
P = np.array(P); S_ = np.array(S_)
if len(P):
    print("pivot stops n %d, rate %.2f, pause median %.1f s | coast worth ms %.0f (p10 %.0f p90 %.0f) | half rate %.0f ms, 10%% %.0f ms | at W_MAX %.0f deg" % (
        len(P), np.median(P[:, 0]), np.median(P[:, 1]), np.median(P[:, 2]), np.percentile(P[:, 2], 10),
        np.percentile(P[:, 2], 90), np.median(P[:, 3]), np.median(P[:, 4]), np.degrees(np.median(P[:, 2])*2e-3)))
for sg, lab in ((1, "forward"), (-1, "reverse")):
    X = S_[S_[:, 4] == sg] if len(S_) else []
    if len(X):
        print("%s stops n %d, %.3f m/s, pause %.1f s | wheels coast %.1f cm (p10 %.1f p90 %.1f), worth %.0f ms; at 0.36 m/s %.1f cm" % (
            lab, len(X), np.median(X[:, 0]), np.median(X[:, 1]), np.median(X[:, 2]), np.percentile(X[:, 2], 10),
            np.percentile(X[:, 2], 90), np.median(X[:, 3]), np.median(X[:, 3])*.36e-1))
