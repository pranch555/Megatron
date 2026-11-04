"""What the policy sees in the simulator, with the same statistics as pipeline.py,
so the two columns are comparable. model_4000 (258 dims, no camera), frozen level."""
import sys, math, time
import numpy as np, torch
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
from sim import tank_spec_sim as S
import sensor_fan as FAN
import sim.tank_task as TT
from sim.tank_task import TankTask
lvl = int(sys.argv[1]); out = sys.argv[2]; N = 16; STEPS = int(sys.argv[3])
ck = torch.load("checkpoints/2026-08-30_15-40-11/model_4000.pt", weights_only=False, map_location="cpu")
sd = {k[len("actor."):]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")}
net = torch.nn.Sequential(torch.nn.Linear(TT.OBS_DIM, 128), torch.nn.ELU(), torch.nn.Linear(128, 128), torch.nn.ELU(), torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, 2))
net.load_state_dict(sd, strict=True); net.eval()
torch.manual_seed(0)
task = TankTask(N, n_cells=160, res=S.GRID_RES_M, device="cpu")
lv = torch.full((N,), lvl, dtype=torch.long); task.reset_idx(torch.arange(N), level=lv)
obs = task.observations()
ang = np.array(FAN.all_angles_rad()); Rr, Vv, spd, wz, safety = [], [], [], [], []
ever = torch.zeros_like(task.grid.occupied_mask()); firsts = []; age = torch.zeros(N)
t0 = time.time()
for k in range(STEPS):
    with torch.no_grad():
        a = net(obs).clamp(-1, 1)
    obs, rew, done, info = task.step(a)
    fr = torch.cat([obs[:, TT.O_RAY:TT.O_VALID], obs[:, TT.O_REAR:TT.O_REAR_VALID]], 1)*S.RAY_MAX_M
    fv = torch.cat([obs[:, TT.O_VALID:TT.O_PREV], obs[:, TT.O_REAR_VALID:TT.O_REAR_LOW]], 1)
    Rr.append(fr.numpy().copy()); Vv.append(fv.numpy().copy()); spd.append(task.dyn.v.numpy().copy()); wz.append(task.dyn.w.numpy().copy()); safety.append(task.safety_blocked.numpy().copy())
    occ = task.grid.occupied_mask(); new = occ & ~ever; ever = ever | occ; age += 1
    e, iy, ix = torch.nonzero(new, as_tuple=True)
    if len(e):
        cx, cy = task.grid.cell_centre(ix, iy)
        yaw = task.dyn.yaw[e]; sx = task.dyn.x[e]+FAN.SENSOR_FORWARD_OFFSET_M*torch.cos(yaw); sy = task.dyn.y[e]+FAN.SENSOR_FORWARD_OFFSET_M*torch.sin(yaw)
        d = torch.hypot(cx-sx, cy-sy); th = torch.atan2(cy-sy, cx-sx)-yaw; th = torch.atan2(torch.sin(th), torch.cos(th))
        keep = age[e] > 40
        firsts.append(torch.stack([d[keep], torch.rad2deg(th[keep])], 1).numpy())
    if bool(done.any()):
        di = torch.nonzero(done).flatten(); task.reset_idx(di, level=lv[di]); obs = task.observations(); ever[di] = False; age[di] = 0
Rr, Vv = np.concatenate(Rr), np.concatenate(Vv); firsts = np.concatenate(firsts); spd = np.concatenate(spd); wz = np.concatenate(wz)
print(f"sim level {lvl}: {len(Rr)} env-steps in {time.time()-t0:.0f} s; driving (v>0.05) {100*(spd>0.05).mean():.0f}%; |w| p50 {np.median(np.abs(wz)):.2f}; safety veto {100*np.concatenate(safety).mean():.1f}%")
adeg = np.abs(np.degrees(ang))
groups = [("ahead 0-15", adeg <= 15), ("15-30", (adeg > 15) & (adeg <= 30)), ("30-45", (adeg > 30) & (adeg <= 45)), ("45-60", (adeg > 45) & (adeg <= 60)), ("60-75", (adeg > 60) & (adeg <= 75)), ("rear 75-120", (adeg > 75) & (adeg <= 120)), ("rear 120-150", (adeg > 120) & (adeg <= 150)), ("rear 150-180", adeg > 150)]
for name, m in groups:
    r = Rr[:, m]; v = Vv[:, m]; hit = r < 2.999
    q = np.percentile(r[hit], [10, 50, 90]) if hit.any() else [float("nan")]*3
    print(f"   {name:14s} valid {100*v.mean():5.1f}%  hit {100*hit.mean():5.1f}%  hits r {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}")
print("first time a cell became occupied, range from the sensor by bearing (episode age > 40 decisions):")
for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 135), (135, 181)):
    m = (np.abs(firsts[:, 1]) >= lo) & (np.abs(firsts[:, 1]) < hi)
    if m.sum():
        print(f"   |bearing| {lo:3d}-{hi:<3d}  n {m.sum():5d}  r p10 {np.percentile(firsts[m,0],10):.2f} p50 {np.percentile(firsts[m,0],50):.2f} p90 {np.percentile(firsts[m,0],90):.2f} max {firsts[m,0].max():.2f}")
np.savez(out, rays=Rr, valid=Vv, firsts=firsts, angles=ang)
