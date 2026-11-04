import sys
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
import numpy as np, torch
from sim import tank_spec_sim as S, world_gen as W
from sim.tank_task import TankTask
torch.manual_seed(1)
for lvl in (3, 4):
    t = TankTask(64, n_cells=160, res=S.GRID_RES_M, device="cpu"); t.reset_idx(torch.arange(64), level=torch.full((64,), lvl))
    h = t.world.height; solid = h > S.GROUND_CLEARANCE_M; vis = t.world.visible()
    real7 = h >= .07; real4 = h >= .04; lo = t.world.band_lo
    s = solid.sum((1, 2)).float(); iv = (solid & ~vis).sum((1, 2)).float(); r7 = (solid & ~real7).sum((1, 2)).float(); r4 = (solid & ~real4).sum((1, 2)).float()
    print(f"level {lvl}: band_lo drawn p10 {lo.quantile(.1):.3f} p50 {lo.quantile(.5):.3f} p90 {lo.quantile(.9):.3f}; solid cells invisible to the sim's LiDAR {100*(iv/s).mean():.1f}% | would be invisible on the real sensor at 7 cm {100*(r7/s).mean():.1f}% | at 4 cm {100*(r4/s).mean():.1f}%; non-wall: mean invisible cells per room sim {iv.mean():.0f}, real 7 cm {r7.mean():.0f}, real 4 cm {r4.mean():.0f}")
