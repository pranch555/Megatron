"""Feed the REAL wheel commands through the sim's own wheel model and compare the
yaw rate it predicts against the gyro. Answers: how wrong is the plant, as a whole,
and does an added dead time fix it. Uses sim/tank_dynamics.py itself."""
import sys
import numpy as np, torch
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
from sim import tank_spec_sim as S
from sim.tank_dynamics import TankDynamics
d = np.load(sys.argv[1]); L = d["log"]; imu = d["imu"]; W = float(d["wall_minus_log"])
ti = imu[:, 0]
L = L[(L[:, 0]+W >= ti[0]) & (L[:, 0]+W <= ti[-1])]
t = L[:, 0]+W; wl, wr = L[:, 9], L[:, 10]; el, er = L[:, 11], L[:, 12]
g, a = imu[:, 2:5], imu[:, 5:8]
s0 = ti < ti[0]+8
bias = np.median(g[s0], axis=0); u = a[s0].mean(0); u /= np.linalg.norm(u)
gz = (g-bias) @ u
tg = np.arange(t[0], t[-1], 0.02)
cwl, cwr = np.interp(tg, t, wl), np.interp(tg, t, wr)
gyro = np.interp(tg, ti, np.convolve(gz, np.ones(4)/4, mode="same"))
enc = 0.2583*(np.interp(tg, t, np.nan_to_num(er))-np.interp(tg, t, np.nan_to_num(el)))
def sim_yaw(tau_scale=1.0, dead=0, rise=None, fall=None):
    dyn = TankDynamics(1, "cpu", quantise=False)
    dyn.set_nominal(); dyn.tau_scale[:] = tau_scale
    if rise is not None:
        dyn._rise_y = (rise, rise, rise)
    F = S.FALL_TAU_S
    if fall is not None:
        S.FALL_TAU_S = fall
    out = []
    for i in range(len(tg)):
        j = max(0, i-dead)
        tl, tr = dyn._dead_zone(torch.tensor([float(cwl[j])], dtype=torch.float32),
                                torch.tensor([float(cwr[j])], dtype=torch.float32))
        dyn.wl = dyn._lag(dyn.wl, tl); dyn.wr = dyn._lag(dyn.wr, tr)
        out.append(float(S.YAW_GAIN*(dyn.wr-dyn.wl)[0]))
    S.FALL_TAU_S = F
    return np.array(out)
act_g = np.convolve((np.abs(cwl)+np.abs(cwr) > 1e-3).astype(float), np.ones(100)/100, mode="same") > 0
def score(y, name):
    e = (y-gyro)[act_g]
    best = None
    for lag in range(-40, 41):
        a_ = y[max(0,-lag):len(y)-max(0,lag)]; b_ = gyro[max(0,lag):len(gyro)-max(0,-lag)]
        m = act_g[max(0,lag):len(gyro)-max(0,-lag)]
        rms = np.sqrt(np.mean((a_[m]-b_[m])**2)); c = np.corrcoef(a_[m], b_[m])[0,1]
        if best is None or rms < best[0]:
            best = (rms, lag*20, c)
    print(f"{name:44s} rms {np.sqrt(np.mean(e**2)):.3f} rad/s | best shift {best[1]:+4d} ms -> rms {best[0]:.3f} corr {best[2]:.3f}")
print("active span %.0f s of %.0f s; yaw-rate sd in that span %.3f rad/s" % (act_g.sum()*.02, len(tg)*.02, gyro[act_g].std()))
score(sim_yaw(), "sim nominal, no dead time")
score(sim_yaw(0.625), "sim tau x0.625 (fastest it trains)")
score(sim_yaw(1.65), "sim tau x1.65 (slowest it trains)")
for dead in (2, 4, 5, 6, 8):
    score(sim_yaw(dead=dead), f"sim nominal + {dead*20} ms dead time")
score(sim_yaw(rise=.16, fall=.15, dead=4), "measured rise 160 fall 150 + 80 ms dead")
score(sim_yaw(rise=.16, fall=.15, dead=5), "measured rise 160 fall 150 + 100 ms dead")
score(enc, "encoder yaw rate (obs 14) against gyro")
hold = []; i = 0
while i < len(L)-1:
    j = i
    while j+1 < len(L) and abs(wl[j+1]-wl[i]) < .05 and abs(wr[j+1]-wr[i]) < .05:
        j += 1
    if t[j]-t[i] > 1.0 and abs(wl[i]-wr[i]) < .05 and abs(wl[i]) > 1:
        a0, b0 = t[i]+.5, t[j]
        m = (ti >= a0) & (ti <= b0)
        ang = np.degrees(gz[m].mean()*(b0-a0)); dist = abs(wl[i])*S.WHEEL_RADIUS_M*(b0-a0)
        hold.append((np.sign(wl[i]), wl[i], b0-a0, ang/dist))
    i = j+1
H = np.array(hold)
if len(H):
    f = H[H[:,0] > 0]
    print("straights: n %d fwd, %d rev; pull deg per metre fwd median %.2f mean %.2f sd %.2f (sim trains +-%.1f, measured earlier +1.9)" % (len(f), len(H)-len(f), np.median(f[:,3]), f[:,3].mean(), f[:,3].std(), np.degrees(S.RAND_YAW_PULL[1])))
    print("   per-hold:", np.round(f[:,3],1).tolist())
