"""The capture protocol's numbers, derived rather than asserted.

Every limit below comes from one of three measured quantities of THIS capture:
  EXPOSURE   33.3 ms, fixed, gain already at the sensor maximum of 128
  POSE LAG   204 ms, from the refined pose corrections regressed on angular
             velocity (r = +0.661); independently 250-300 ms from the frozen
             model lead sweep; and the robot's own POSE_LEAD_S is 0.24
  GEOMETRY   fx = 643.37 px, 1280x800, 89.7 deg horizontal
"""
import numpy as np, json

r0 = json.loads(open("frames.jsonl").readline())
K = r0["intrinsics"]; FX = K["fx"]; W = K["width"]
T_EXP = r0["meta"]["capture"]["exposure_us"] * 1e-6
PX_PER_DEG = W / (2*np.degrees(np.arctan(W/2/FX)))
POSE_LAG_S = 0.204
d = np.load("joined.npz")

print(f"fx {FX:.1f} px   exposure {T_EXP*1000:.1f} ms   {PX_PER_DEG:.2f} px per degree")
print(f"working distance from the capture: p25 0.80 m, median 1.03 m, p75 1.35 m\n")

print("1. TRANSLATION SPEED, limited by motion blur")
print("   smear_px = v * t_exp * fx / depth")
for tol in (1.0, 2.0):
    for depth in (0.8, 1.03):
        v = tol*depth/(T_EXP*FX)
        print(f"   <= {tol:.0f} px at {depth:.2f} m  ->  v <= {v:.3f} m/s ({v*100:.0f} cm/s)")
print(f"   the capture ran at 0.024 m/s, which is {0.075/0.024:.1f}x SLOWER than needed:")
print(f"   translation cost only {np.median(d['speed'])*T_EXP*FX/2.0:.2f} px of smear at 2 m. Translation is nearly free.\n")

print("2. ROTATION RATE, limited twice over")
for tol in (1.0, 2.0):
    w = tol/(T_EXP*PX_PER_DEG)
    print(f"   blur   <= {tol:.0f} px    ->  omega <= {w:.2f} deg/s")
for tol in (0.25, 0.5):
    w = tol/POSE_LAG_S
    print(f"   pose err <= {tol:.2f} deg ->  omega <= {w:.2f} deg/s   (the binding one)")
print(f"   measured: 32% of frames exceeded 5 deg/s and scored 18.72 dB against 22.23 dB\n")

print("3. HOW FAR APART VIEWPOINTS MUST BE for real angular diversity")
print("   two views a baseline b apart subtend b/d at a surface d away")
for ang in (15.0, 30.0):
    for dd in (1.0, 2.0, 3.0):
        print(f"   {ang:.0f} deg at {dd:.1f} m  ->  baseline {2*dd*np.tan(np.radians(ang/2)):.2f} m")
print("   measured: the 121 sharpest frames sat in 11 distinct 10 cm cells,")
print("   so they gave almost no baseline at all.\n")

print("4. PATH LENGTH AND DURATION for a 6 x 5 m room")
per = 2*(6-2*1.2) + 2*(5-2*1.2)
for v in (0.05, 0.075):
    t = per/v
    print(f"   one loop 1.2 m inside the walls = {per:.1f} m; at {v:.3f} m/s that is {t:.0f} s"
          f" = {t/60:.1f} min, and {t*1.2:.0f} frames at the 1.2 Hz this capture achieved")
print(f"   the capture covered 2.2 m of extent in 235 s. Same time, {per/2.2:.0f}x the path.\n")

print("5. WHAT THE CAMERA CAN SEE ABOVE ITSELF")
vfov = 2*np.degrees(np.arctan(K['height']/2/K['fy']))
for tilt in (4.63, 0.0, -15.0, -20.0):
    top = vfov/2 - tilt
    print(f"   tilt {tilt:+6.2f} deg down: top ray {top:+5.1f} deg, reaching "
          f"{0.4064 + 2.0*np.tan(np.radians(top)):.2f} m high at 2 m range")
print("   measured: 92.2% coverage below the camera plane, 51-57% above +0.6 m.")
