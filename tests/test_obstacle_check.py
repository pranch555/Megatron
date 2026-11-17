"""tools/mid360/obstacle_check.py against SYNTHETIC captures with known answers.

The captures are written in exactly the npz and packet format mid360_capture.py's
`record` writes (36-byte LivoxLidarEthernetPacket headers, data_type 1 int32 mm points,
data_type 0 IMU records in g, two arrival clocks, meta_json), from a scene built in the
AMR's frame and turned into the SENSOR frame through the real Mid-360 mount: upside down,
the up vector of tank_level_calib_mid360.json, the -2.0 deg nose of
tank_yaw_align_mid360.json, the LiDAR 0.259 m up. The tool must undo all of that from the
capture alone and recover what was put in.

Objects whose hit chance is being tested are FORCED: in the scans where they are "seen"
they get returns on their near face, and every other beam that would have hit them is
dropped (a beam that returns nothing has no direction), so the true per-scan hit fraction
is set exactly. Everything else (floor, walls, a person) is cast physically.

Every claim is tested both ways: a known number is recovered AND a different known number
is not; the tool judges when it should AND refuses when it should.

    python tests/test_obstacle_check.py
"""
import json
import math
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "mid360"))

import numpy as np                                     # noqa: E402

import mid360_capture as M                             # noqa: E402
import obstacle_check as OC                            # noqa: E402
import ray_extractor as RX1                            # noqa: E402
import sensor_geom as SG                               # noqa: E402
from sim import mid360_view as MV                      # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- the synthetic sensor

with open(os.path.join(ROOT, "tank_level_calib_mid360.json")) as f:
    UP = np.asarray(json.load(f)["up_sensor_frame"], dtype=np.float64)
R_LEVEL = SG.level_rotation_from_up(UP)                # sensor -> level, +x kept forward
NOSE = math.degrees(SG.load_yaw_offset(sensor="mid360"))   # -2.0
H = MV.LIDAR_HEIGHT_M                                  # 0.259
FOV_DEG = 59.0                                         # the Mid-360's vertical field
SCAN_NS = 100_000_000
BASE_NS = 10_000_000_000

ROOM = [(0, 4.5, 4.6, -4.0, 4.0, 0.0, 2.5),             # front wall
        (90, 3.5, 3.6, -5.0, 5.0, 0.0, 2.5),            # left
        (-90, 3.5, 3.6, -5.0, 5.0, 0.0, 2.5),           # right
        (180, 3.0, 3.1, -5.0, 5.0, 0.0, 2.5)]           # behind


def ray_box_t(dx, dy, dz, box):
    """3-D distance along unit rays from (0, 0, H) to an axis-aligned box given in its own
    bearing frame (B, u0, u1, v0, v1, z0, z1), inf where they miss. Written here on purpose,
    not borrowed from the tool."""
    B, u0, u1, v0, v1, z0, z1 = box
    b = math.radians(B)
    du = dx * math.cos(b) + dy * math.sin(b)
    dv = -dx * math.sin(b) + dy * math.cos(b)
    tmin = np.full(len(dx), -np.inf)
    tmax = np.full(len(dx), np.inf)
    for d, o, lo, hi in ((du, 0.0, u0, u1), (dv, 0.0, v0, v1), (dz, H, z0, z1)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        par = d == 0
        a = np.where(par, np.where((lo <= o) & (o <= hi), -np.inf, np.inf), np.minimum(t1, t2))
        c = np.where(par, np.where((lo <= o) & (o <= hi), np.inf, -np.inf), np.maximum(t1, t2))
        tmin, tmax = np.maximum(tmin, a), np.minimum(tmax, c)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0)
    return np.where(hit, np.maximum(tmin, 0.0), np.inf)


def make_capture(folder, tag, seconds=20.0, n_beams=6000, boxes=(), forced=(), people=None,
                 seed=0, imu=True, blind=None):
    """Write one capture. boxes: physical every scan. forced: dicts {box, visible(k), n}.
    people(k): extra physical boxes in scan k. blind: (half angle deg, floor distance m): the
    sensor has no beam within that angle of the nose landing nearer than that, a hole in the
    field of view rather than a dark object. Returns the path."""
    rng = np.random.default_rng(seed)
    n_scans = int(round(seconds * 10))
    slope = np.asarray(MV.TOP_SLOPE, dtype=np.float64)
    pkts, t_pk = [], []
    udp = 0
    a_n = math.radians(NOSE)
    for k in range(n_scans):
        az = rng.uniform(-180.0, 180.0, n_beams)
        top = np.arctan(np.interp(np.abs(az), MV.BEARINGS_DEG, slope))
        dep = top + rng.uniform(0.0, 1.0, n_beams) * math.radians(FOV_DEG)
        if blind is not None:
            hole = (np.abs(az) < blind[0]) & (H / np.tan(np.maximum(dep, 1e-6)) < blind[1])
            az, dep = az[~hole], dep[~hole]
        ar = np.radians(az)
        dx, dy, dz = np.cos(dep) * np.cos(ar), np.cos(dep) * np.sin(ar), -np.sin(dep)
        t = np.where(dz < 0, H / np.where(dz < 0, -dz, 1.0), np.inf)
        scene = list(ROOM) + list(boxes) + (list(people(k)) if people else [])
        for bx in scene:
            t = np.minimum(t, ray_box_t(dx, dy, dz, bx))
        keep = np.ones(len(az), bool)
        for fo in forced:
            keep &= ~(ray_box_t(dx, dy, dz, fo["box"]) < t)
        t = t[keep]
        tn = t + rng.normal(0.0, 0.003, len(t))
        pts = np.stack([dx[keep] * tn, dy[keep] * tn, dz[keep] * tn], 1)
        pts[~np.isfinite(t)] = 0.0                     # no return: a zero record, as the sensor sends
        extra = []
        for fo in forced:
            if not fo["visible"](k):
                continue
            B, u0, u1, v0, v1, z0, z1 = fo["box"]
            n = fo.get("n", 20)
            u = u0 + rng.normal(0.0, 0.002, n)
            v = rng.uniform(v0, v1, n)
            z = rng.uniform(max(z0, 0.06), min(z1, 0.49), n)
            b = math.radians(B)
            extra.append(np.stack([u * math.cos(b) - v * math.sin(b),
                                   u * math.sin(b) + v * math.cos(b), z - H], 1))
        if extra:
            pts = np.concatenate([pts] + extra)
        # nose frame -> level frame (azimuth + NOSE) -> sensor frame
        xl = pts[:, 0] * math.cos(a_n) - pts[:, 1] * math.sin(a_n)
        yl = pts[:, 0] * math.sin(a_n) + pts[:, 1] * math.cos(a_n)
        ps = np.stack([xl, yl, pts[:, 2]], 1) @ R_LEVEL
        q = np.round(ps * 1000.0).astype("<i4")
        npk = (len(q) + 95) // 96
        for j in range(npk):
            ch = q[96 * j: 96 * (j + 1)]
            rec = np.zeros(len(ch), M.PT_HIGH)
            rec["x"], rec["y"], rec["z"] = ch[:, 0], ch[:, 1], ch[:, 2]
            rec["refl"] = 100
            hdr = np.zeros(1, M.HDR)
            hdr["length"] = M.HDR.itemsize + rec.nbytes
            hdr["dot_num"] = len(ch)
            hdr["udp_cnt"] = udp % 65536
            hdr["frame_cnt"] = k % 256
            hdr["data_type"] = 1
            ts = BASE_NS + k * SCAN_NS + j * (SCAN_NS // max(npk, 1))
            hdr["timestamp"] = ts
            pkts.append(hdr.tobytes() + rec.tobytes())
            t_pk.append(ts)
            udp += 1
    arrays = {}
    lens = np.array([len(b) for b in pkts], dtype=np.int64)
    arrays["pts_data"] = np.frombuffer(b"".join(pkts), dtype=np.uint8)
    arrays["pts_offs"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    arrays["pts_t_wall_ns"] = np.asarray(t_pk, dtype=np.int64) + 1_000_000
    arrays["pts_t_mono_ns"] = np.asarray(t_pk, dtype=np.int64) + 1_000_000
    ipk, it = [], []
    if imu:
        for i in range(int(seconds * 200)):
            hdr = np.zeros(1, M.HDR)
            rec = np.zeros(1, M.IMU_REC)
            acc = UP + rng.normal(0.0, 0.001, 3)
            rec["ax"], rec["ay"], rec["az"] = acc
            hdr["length"] = M.HDR.itemsize + rec.nbytes
            hdr["dot_num"] = 1
            hdr["data_type"] = 0
            hdr["timestamp"] = BASE_NS + i * 5_000_000
            ipk.append(hdr.tobytes() + rec.tobytes())
            it.append(BASE_NS + i * 5_000_000)
    ilens = np.array([len(b) for b in ipk], dtype=np.int64)
    arrays["imu_data"] = np.frombuffer(b"".join(ipk), dtype=np.uint8) if ipk \
        else np.zeros(0, np.uint8)
    arrays["imu_offs"] = np.concatenate([[0], np.cumsum(ilens)]).astype(np.int64)
    arrays["imu_t_wall_ns"] = np.asarray(it, dtype=np.int64)
    arrays["imu_t_mono_ns"] = np.asarray(it, dtype=np.int64)
    meta = {"host": "192.168.1.50", "seconds": seconds, "stamp": "synthetic", "note": tag,
            "kernel_drops": {"pts": 0, "imu": 0}}
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    path = os.path.join(folder, f"mid360_2026-11-18_10-{seed // 60:02d}-{seed % 60:02d}_{tag}.npz")
    np.savez(path, **arrays)
    return path


def board(r, B=0, W=0.60, Hb=0.60):
    return (B, r, r + 0.02, -W / 2, W / 2, 0.0, Hb)


def pole(r, B=0, W=0.04):
    return (B, r, r + W, -W / 2, W / 2, 0.0, 1.0)


def box(r, B=0, W=0.15, D=0.15, Hb=0.15):
    return (B, r, r + D, -W / 2, W / 2, 0.0, Hb)


ALWAYS = (lambda k: True)
HALF = (lambda k: k % 2 == 0)


def run(c, obj, R, B, W, Hh, D, base=None):
    return OC.analyse(c, obj, R, B, W, Hh, D, base=base)


TMP = tempfile.mkdtemp(prefix="obstacle_check_")
try:
    print("== 1. the synthetic capture is what mid360_capture.decode expects ==")
    p_board = make_capture(TMP, "board_r1.00_b+0_w0.60_h0.60", seed=1,
                           forced=[{"box": board(1.03), "visible": ALWAYS, "n": 240}])
    cap = np.load(p_board)
    dec = M.decode(cap)
    acc = np.stack([dec["imu"]["rec"][k] for k in ("ax", "ay", "az")], 1).mean(0)
    check("the points decode as data_type 1 with no length mismatch",
          dec["pts"]["data_type"] == 1 and dec["pts"]["bad_len"] == 0)
    check("the IMU reads the mount's up vector",
          np.allclose(acc, UP, atol=2e-3), f"{np.round(acc, 4)}")
    c = OC.Capture(p_board)
    check("levelled and floor fitted: the LiDAR at 0.259 m, within 5 mm",
          abs(c.h - H) < 0.005, f"{c.h:.4f} m")
    check("and NOT at some other height (the fit is not just returning the table's value)",
          abs(c.h - 0.30) > 0.03)
    check("200 scans of 100 ms", c.n_scans == 200, f"{c.n_scans}")

    print("\n== 2. the board: range against the tape, both ways ==")
    r = run(c, "board", 1.00, 0, 0.60, 0.60, 0.02)
    rg = r.get("range", {})
    check("judged", r.get("status") == "JUDGED", r.get("reason", ""))
    check("every return near it is on it, edges included",
          r.get("presence", {}).get("clean_frac", 0) > 0.98, f"{r.get('presence')}")
    check("a board 1.03 m out on a 1.00 m tape reads 1.03, within 5 mm",
          rg.get("measured_m") is not None and abs(rg["measured_m"] - 1.03) < 0.005,
          f"{rg.get('measured_m')}")
    check("its error is +30 mm, not zero", abs(rg.get("error_m", 0) - 0.03) < 0.005,
          f"{1e3 * rg.get('error_m', 0):+.1f} mm")
    p_true = make_capture(TMP, "board_r1.00_b+0_w0.60_h0.60", seed=2,
                          forced=[{"box": board(1.00), "visible": ALWAYS, "n": 240}])
    r2 = run(OC.Capture(p_true), "board", 1.00, 0, 0.60, 0.60, 0.02)
    e2 = r2.get("range", {}).get("error_m")
    check("a board where the tape says reads within 5 mm of it",
          e2 is not None and abs(e2) < 0.005, f"{e2}")

    print("\n== 3. the board: hit chance against the table, both ways ==")
    check("seen every scan: measured 1.00 and AGREES with a table of about 1",
          abs(r.get("measured", 0) - 1.0) < 0.02 and r.get("verdict") == "AGREES"
          and r.get("table", 0) > 0.95, f"{r.get('measured')}, table {r.get('table')}")
    p_half = make_capture(TMP, "board_r1.00_b+0_w0.60_h0.60", seed=3,
                          forced=[{"box": board(1.00), "visible": HALF, "n": 240}])
    rh = run(OC.Capture(p_half), "board", 1.00, 0, 0.60, 0.60, 0.02)
    check("seen every other scan: measured 0.50 and DISAGREES",
          abs(rh.get("measured", 0) - 0.5) < 0.02 and rh.get("verdict") == "DISAGREES",
          f"{rh.get('measured')}, {rh.get('verdict')}")
    check("a column table is printed for each 5 cm of board",
          len(rh.get("columns", [])) == int((0.60 - 0.02) // 0.05))

    print("\n== 4. the pole: hit chance, THIN_RATIO, both ways ==")
    p_pole = make_capture(TMP, "pole_r1.00_b+0_w0.04", seed=4,
                          forced=[{"box": pole(1.00), "visible": ALWAYS}])
    rp = run(OC.Capture(p_pole), "pole", 1.00, 0, 0.04, 1.0, 0.04)
    ta = rp.get("table_at", {})
    t5 = OC.table_hit(ta.get("bearing_deg", 0), ta.get("range_m", 0))[0]
    check("seen every scan: measured 1.00, AGREES",
          abs(rp.get("measured", 0) - 1.0) < 0.01 and rp.get("verdict") == "AGREES",
          f"{rp.get('measured')} vs {rp.get('table')}")
    check("the table is HIT_PROB at the pole's centre times THIN_RATIO for 4 cm",
          abs(rp.get("table", 0) - t5 * OC.thin_ratio(0.04)) < 1e-9
          and abs(ta.get("range_m", 0) - 1.02) < 0.01
          and abs(OC.thin_ratio(0.04) - 0.5 * (MV.THIN_RATIO + 1.0)) < 1e-9,
          f"table at {ta.get('range_m', 0):.3f} m: {rp.get('table', 0):.3f}")
    check("THIN_RATIO is the table's at 3 cm and 1 at 5 cm",
          OC.thin_ratio(0.03) == MV.THIN_RATIO and OC.thin_ratio(0.05) == 1.0)
    p_pole_h = make_capture(TMP, "pole_r1.00_b+0_w0.04", seed=5,
                            forced=[{"box": pole(1.00), "visible": HALF}])
    rph = run(OC.Capture(p_pole_h), "pole", 1.00, 0, 0.04, 1.0, 0.04)
    check("seen every other scan: measured 0.50, DISAGREES",
          abs(rph.get("measured", 0) - 0.5) < 0.02 and rph.get("verdict") == "DISAGREES",
          f"{rph.get('measured')}, {rph.get('verdict')}")
    lo, hi = rph.get("measured_ci95", (0, 1))
    check("and its 95% interval holds the truth and not the table",
          lo <= 0.5 <= hi and not (lo <= rph.get("table", 0) <= hi), f"{lo:.2f}-{hi:.2f}")
    p_pole30 = make_capture(TMP, "pole_r1.00_b+30_w0.04", seed=6,
                            forced=[{"box": pole(1.00, B=30), "visible": ALWAYS}])
    rp30 = run(OC.Capture(p_pole30), "pole", 1.00, 30, 0.04, 1.0, 0.04)
    fb = rp30.get("found_at", {}).get("bearing_deg", 99)
    check("a pole at 30 deg left is found at +30 deg, not -30 (the bearing sign survives the "
          "upside-down mount and the nose offset)", abs(fb - 30.0) < 1.0, f"{fb:+.2f} deg")
    rp30w = run(OC.Capture(p_pole30), "pole", 1.00, -30, 0.04, 1.0, 0.04)
    check("and asked for at -30 deg, it is not there", rp30w.get("status") != "JUDGED",
          rp30w.get("status"))

    print("\n== 5. refusing: absent, too sparse, too short ==")
    p_none = make_capture(TMP, "pole_r1.00_b+0_w0.04", seed=7)
    rn = run(OC.Capture(p_none), "pole", 1.00, 0, 0.04, 1.0, 0.04)
    check("nothing placed, beams pass through: NOT_FOUND with no hit number",
          rn.get("status") == "NOT_FOUND" and "measured" not in rn,
          f"{rn.get('status')}, reach {rn.get('reach')}")
    check("and it says the beams did cross that spot", rn.get("reach", 0) >= OC.REACH_MIN,
          f"reach {rn.get('reach'):.2f}")
    p_sparse = make_capture(TMP, "pole_r1.00_b+0_w0.04", seed=8,
                            forced=[{"box": pole(1.00), "visible": (lambda k: k in (10, 90, 150)),
                                     "n": 1}])
    rs = run(OC.Capture(p_sparse), "pole", 1.00, 0, 0.04, 1.0, 0.04)
    check("3 returns in 200 scans: no hit number", rs.get("status") != "JUDGED"
          and "measured" not in rs, f"{rs.get('status')}")
    check("while the same pole with returns in every scan IS judged",
          rp.get("status") == "JUDGED")
    p_short = make_capture(TMP, "pole_r1.00_b+0_w0.04", seconds=8.0, seed=9,
                           forced=[{"box": pole(1.00), "visible": ALWAYS}])
    rsh = run(OC.Capture(p_short), "pole", 1.00, 0, 0.04, 1.0, 0.04)
    check("an 8 s capture is NOT_JUDGED, too few scans",
          rsh.get("status") == "NOT_JUDGED" and "scans" in rsh.get("reason", ""),
          rsh.get("reason", ""))
    p_clut = make_capture(TMP, "pole_r1.00_b+0_w0.04", seed=18, boxes=[(0, 1.0, 1.15, 0.05, 0.20,
                                                                         0.0, 0.15)],
                          forced=[{"box": pole(1.00), "visible": ALWAYS}])
    rcl = run(OC.Capture(p_clut), "pole", 1.00, 0, 0.04, 1.0, 0.04)
    check("a box standing 5 cm beside the pole: NOT_JUDGED as cluttered, no number",
          rcl.get("status") == "NOT_JUDGED" and "something else" in rcl.get("reason", "")
          and "measured" not in rcl, rcl.get("reason", rcl.get("status")))
    check("while the same pole alone is judged, and clean",
          rp.get("presence", {}).get("clean_frac", 0) > 0.98)
    p_noimu = make_capture(TMP, "pole_r1.00_b+0_w0.04", seed=10, imu=False,
                           forced=[{"box": pole(1.00), "visible": ALWAYS}])
    cn = OC.Capture(p_noimu)
    check("no IMU packets: falls back to the level calibration and says so",
          "tank_level_calib_mid360.json" in cn.level_src and abs(cn.h - H) < 0.01,
          f"{cn.level_src}, h {cn.h:.3f}")

    print("\n== 6. the empty-room capture ==")
    p_empty = make_capture(TMP, "empty", seed=11)
    ce = OC.Capture(p_empty)
    rb = run(OC.Capture(p_pole_h), "pole", 1.00, 0, 0.04, 1.0, 0.04, base=ce)
    check("a clean empty room: judged, reach read from the empty room",
          rb.get("status") == "JUDGED" and rb.get("reach_from") == "the empty-room capture",
          f"{rb.get('status')}, {rb.get('reach_from')}")
    check("where the beams really cross the pole spot (dark object or not) more often than "
          "this capture's own beams say", rb.get("reach", 0) > rph.get("reach", 1) + 0.2,
          f"empty room {rb.get('reach'):.2f}, own capture {rph.get('reach'):.2f}")
    p_dirty = make_capture(TMP, "empty", seed=12, boxes=[box(1.00)])
    rd = run(OC.Capture(p_pole), "pole", 1.00, 0, 0.04, 1.0, 0.04, base=OC.Capture(p_dirty))
    check("an 'empty' room with a box left on the spot: NOT_JUDGED",
          rd.get("status") == "NOT_JUDGED" and "empty-room" in rd.get("reason", ""),
          rd.get("reason", ""))
    os.utime(p_dirty, (os.path.getmtime(p_empty) + 5, os.path.getmtime(p_empty) + 5))
    check("auto takes the newest *_empty.npz beside the capture, none takes nothing",
          OC.find_empty(p_pole, "auto") == p_dirty and OC.find_empty(p_pole, "none") is None)
    os.remove(p_dirty)
    check("and with that one gone, the clean one", OC.find_empty(p_pole, "auto") == p_empty)

    print("\n== 7. the box: near field, seen and not seen ==")
    p_box = make_capture(TMP, "box_r0.25_b+0_w0.15_h0.15_d0.15", seed=13,
                         forced=[{"box": box(0.25), "visible": ALWAYS}])
    rbx = run(OC.Capture(p_box), "box", 0.25, 0, 0.15, 0.15, 0.15)
    check("a box 0.25 m ahead seen every scan: JUDGED, the robot paints it, AGREES",
          rbx.get("status") == "JUDGED" and rbx.get("robot_paints", 0) > 0.98
          and rbx.get("verdict") == "AGREES", f"{rbx.get('robot_paints')}, {rbx.get('verdict')}")
    check("its nearest return is its near face, 0.25 m out",
          abs(rbx.get("nearest_from_lidar_m", 0) - 0.25) < 0.02,
          f"{rbx.get('nearest_from_lidar_m')}")
    check("and the band shows it only up to its own top", rbx.get("band_heights_m", [0, 1])[1] <= 0.16)
    p_box_h = make_capture(TMP, "box_r0.25_b+0_w0.15_h0.15_d0.15", seed=14,
                           forced=[{"box": box(0.25), "visible": HALF}])
    rbh = run(OC.Capture(p_box_h), "box", 0.25, 0, 0.15, 0.15, 0.15)
    check("seen every other scan: robot paints 0.50, DISAGREES with the sim's 1.00",
          abs(rbh.get("robot_paints", 0) - 0.5) < 0.02 and rbh.get("verdict") == "DISAGREES",
          f"{rbh.get('robot_paints')}, {rbh.get('verdict')}")
    p_blind = make_capture(TMP, "box_r0.25_b+0_w0.15_h0.15_d0.15", seed=15,
                           boxes=[box(0.25)], blind=(35.0, 1.2))
    rbl = run(OC.Capture(p_blind), "box", 0.25, 0, 0.15, 0.15, 0.15)
    check("no beam ever reaches it: NOT_SEEN, with the sim's verdict beside it",
          rbl.get("status") == "NOT_SEEN" and rbl.get("verdict") is not None
          and "measured" not in rbl, f"{rbl.get('status')}, {rbl.get('verdict')}")
    p_gone = make_capture(TMP, "box_r0.25_b+0_w0.15_h0.15_d0.15", seed=16)
    rbg = run(OC.Capture(p_gone), "box", 0.25, 0, 0.15, 0.15, 0.15)
    check("no box at all, beams pass that spot: NOT_FOUND, not NOT_SEEN",
          rbg.get("status") == "NOT_FOUND", f"{rbg.get('status')}, reach {rbg.get('reach')}")
    check("the sim may paint a box 0.25 m ahead", rbx.get("sim_can_paint_here") is True)
    p_box10 = make_capture(TMP, "box_r0.10_b+0_w0.15_h0.15_d0.15", seed=17,
                           forced=[{"box": box(0.10), "visible": ALWAYS}])
    rb10 = run(OC.Capture(p_box10), "box", 0.10, 0, 0.15, 0.15, 0.15)
    check("but not one 0.10 m ahead, inside NEAR_HIT_M 0.12: the robot paints it (0.20 m from "
          "the turning point) and the sim cannot, so DISAGREES",
          rb10.get("sim_can_paint_here") is False and rb10.get("robot_paints", 0) > 0.9
          and rb10.get("verdict") == "DISAGREES",
          f"robot {rb10.get('robot_paints')}, sim {rb10.get('sim_chance')}, {rb10.get('verdict')}")

    print("\n== 8. the file name, the command line, the JSON ==")
    steps = OC.placements(0.60, 0.60, 0.04, 0.15, 0.15, 0.15)
    back = [OC.parse_tag(f"mid360_2026-11-18_10-00-00_{s['tag']}.npz") for s in steps]
    good = all(bk is not None and bk["object"] == s["object"]
               and (s["range"] is None or (abs(bk["range"] - s["range"]) < 1e-9
                                           and abs(bk["bearing"] - s["bearing"]) < 1e-9))
               for bk, s in zip(back, steps))
    check(f"all {len(steps)} plan tags parse back to their object, range and bearing", good)
    check("a name with no tag parses to nothing",
          OC.parse_tag("mid360_2026-11-18_10-00-00.npz") is None
          and OC.parse_tag("mid360_2026-11-18_10-00-00_parked.npz") is None)
    check("about 30 minutes: 20 to 22 captures, under 9 minutes of recording",
          20 <= len(steps) <= 22 and sum(s["seconds"] for s in steps) <= 540)
    rc = OC.main(["report", p_pole])
    js = os.path.splitext(p_pole)[0] + "_obstacle.json"
    with open(js) as f:
        jd = json.load(f)
    check("`report` on the file alone writes the JSON beside it, judged from the tag",
          rc == 0 and jd.get("status") == "JUDGED" and jd.get("object") == "pole"
          and jd.get("tape_range_m") == 1.0, f"rc {rc}, {jd.get('status')}")
    p_unk = os.path.join(TMP, "mid360_2026-11-18_11-00-00_parked.npz")
    shutil.copy(p_pole, p_unk)
    OC.main(["report", p_unk])
    check("a capture whose name says nothing is skipped, not guessed",
          not os.path.exists(os.path.splitext(p_unk)[0] + "_obstacle.json"))

    print("\n== 9. the mirrors and the table ==")
    try:
        from sim import sim_grid
        check("SIM_NEAR_HIT_M mirrors sim/sim_grid.NEAR_HIT_M",
              OC.SIM_NEAR_HIT_M == sim_grid.NEAR_HIT_M, f"{sim_grid.NEAR_HIT_M}")
    except ImportError as exc:
        print(f"  SKIP  SIM_NEAR_HIT_M against sim_grid: {exc} (torch missing?)")
    check("the band is the robot's, which is the table's", (OC.BAND_LO, OC.BAND_HI) == (0.05, 0.505)
          and (RX1.BAND_Z_MIN, RX1.BAND_Z_MAX) == (0.05, 0.505))
    check("table at 0 deg reads the generated rows: 1.00 at 1.0 m, 0.66 at 1.5 m, 0 at 2 m",
          OC.table_hit(0, 1.0)[0] == MV.HIT_PROB[0][9] and OC.table_hit(0, 1.5)[0] == MV.HIT_PROB[0][14]
          and OC.table_hit(0, 2.0)[0] == 0.0)
    check("left and right read the same row, and bearings interpolate",
          OC.table_hit(-15, 1.5)[0] == OC.table_hit(15, 1.5)[0]
          and abs(OC.table_hit(15, 1.5)[0] - 0.5 * (MV.HIT_PROB[1][14] + MV.HIT_PROB[2][14])) < 1e-9)
    check("outside the table's ranges is flagged", OC.table_hit(0, 4.0)[1] and not OC.table_hit(0, 2.0)[1])

    print("\n== 10. summary: the range scale needs a lever arm ==")
    sdir = os.path.join(TMP, "summary")
    os.makedirs(sdir)
    for i, (tape, scale) in enumerate(((0.5, 1.02), (1.0, 1.02), (3.0, 1.02))):
        with open(os.path.join(sdir, f"b{i}_obstacle.json"), "w") as f:
            json.dump({"object": "board", "tape_range_m": tape, "bearing_deg": 0,
                       "status": "JUDGED", "range": {"tape_m": tape,
                                                     "measured_m": scale * tape + 0.01}}, f)
    OC.main(["summary", sdir])
    with open(os.path.join(sdir, "obstacle_summary.json")) as f:
        sm = json.load(f)["range_scale"]
    check("three boards over 2.5 m: scale 1.020 and offset +10 mm recovered",
          abs(sm.get("scale", 0) - 1.02) < 1e-6 and abs(sm.get("offset_m", 0) - 0.01) < 1e-6,
          f"{sm.get('scale')}, {sm.get('offset_m')}")
    check("1.02 is inside the sim's RAND_RANGE_SCALE (0.97, 1.03)", sm.get("inside_sim_range") is True)
    os.remove(os.path.join(sdir, "b2_obstacle.json"))
    OC.main(["summary", sdir])
    with open(os.path.join(sdir, "obstacle_summary.json")) as f:
        sm2 = json.load(f)["range_scale"]
    check("two boards 0.5 m apart: no scale is claimed", "scale" not in sm2)

    print("\n== 11. walkpast: a person who leaves, through the robot's own grid ==")

    def person_at(stances, w=0.12, legs=2):
        """Legs (two w x w boxes 0.20 m apart, 0.9 m tall, or one w wide) at (forward, left)
        per time window."""
        def f(k):
            t = k * 0.1
            for t0, t1, x, y in stances:
                if t0 <= t < t1:
                    if legs == 1:
                        return [(0, x, x + 0.12, y - w / 2, y + w / 2, 0.0, 0.9)]
                    return [(0, x, x + w, y - 0.10 - w / 2, y - 0.10 + w / 2, 0.0, 0.9),
                            (0, x, x + w, y + 0.10 - w / 2, y + 0.10 + w / 2, 0.0, 0.9)]
            return []
        return f

    walk = [(8.0, 10.0, 1.0, 0.6), (10.0, 12.0, 1.0, 0.0), (12.0, 14.0, 1.0, -0.6)]
    p_walk = make_capture(TMP, "walk", seconds=30.0, seed=20, people=person_at(walk))
    rw = OC.analyse_walk(p_walk)
    sh, old = rw["modes"]["shipped"], rw["modes"]["old"]
    check("the person is found: in view from about 8 s, gone after about 14 s",
          abs(rw["arrived_s"] - 8.0) < 0.3 and abs(rw["left_s"] - 13.9) < 0.3,
          f"{rw['arrived_s']:.1f} to {rw['left_s']:.1f} s")
    check("their cells reached the occupied mark in the live grid", sh["grid"]["occupied_cells"] > 5,
          f"{sh['grid']['occupied_cells']}")
    check("with the floor fade, the live grid is clear 2 to 4 s after they leave "
          "(5.0 decays at 0.98 a scan below 3.0 in 26 scans, 2.6 s)",
          sh["grid"]["all_clear_s"] is not None and 2.0 <= sh["grid"]["all_clear_s"] <= 4.0,
          f"{sh['grid']['all_clear_s']}")
    check("and the planner's map within the claimed 5 s",
          sh["planner"]["all_clear_s"] is not None and sh["planner"]["all_clear_s"] <= 5.5,
          f"{sh['planner']['all_clear_s']}")
    check("verdict AGREES with CLAUDE.md 48.4", rw.get("verdict") == "AGREES")
    check("with FLOOR_FADE_FRAC 0 the same cells are never forgotten (the old fault)",
          old["grid"]["all_clear_s"] is None and old["grid"]["never_cleared"] > 0,
          f"{old['grid']['never_cleared']} cells still occupied "
          f"{old['grid'].get('still_occupied_after_s')} s on")
    check("and the module's FLOOR_FADE_FRAC is restored afterwards",
          __import__("ray_extractor_v2").FLOOR_FADE_FRAC == 0.80)
    rc = OC.main(["walkpast", p_walk])
    with open(os.path.splitext(p_walk)[0] + "_walkpast.json") as f:
        wj = json.load(f)
    check("`walkpast` on the file prints, exits 0 and writes its JSON beside it",
          rc == 0 and wj.get("verdict") == "AGREES", f"rc {rc}, {wj.get('verdict')}")

    def refuses(path, **kw):
        try:
            OC.analyse_walk(path, **kw)
        except OC.Refuse as exc:
            return str(exc)
        return None

    p_late = make_capture(TMP, "walk", seconds=30.0, seed=21,
                          people=person_at([(22.0, 28.0, 1.0, 0.0)]))
    why = refuses(p_late)
    check("they left 2 s before the end: refused, too little after",
          why is not None and "after they left" in why, why or "judged")
    check("while 16 s after is enough", refuses(p_walk) is None)
    p_nobody = make_capture(TMP, "walk", seconds=30.0, seed=22)
    why = refuses(p_nobody)
    check("nobody walked past: refused", why is not None and "nobody" in why, why or "judged")
    rc = OC.main(["walkpast", p_nobody])
    with open(os.path.splitext(p_nobody)[0] + "_walkpast.json") as f:
        wj = json.load(f)
    check("and on the command line: exit 1, NOT_JUDGED in its JSON, no verdict",
          rc == 1 and wj.get("status") == "NOT_JUDGED" and "verdict" not in wj, f"rc {rc}")
    # one 0.20 m body moving 0.10 m a scan covers any 5 cm cell for 2 or 3 scans, and three
    # hits reach only 2.94 (1 + 0.98 + 0.98^2), under OCCUPIED_AT 3.0
    fast = [(8.0 + 0.1 * i, 8.1 + 0.1 * i, 1.0, 1.0 - 0.1 * i) for i in range(20)]
    p_fast = make_capture(TMP, "walk", seconds=30.0, seed=23,
                          people=person_at(fast, w=0.20, legs=1))
    why = refuses(p_fast)
    rf = OC.analyse_walk(p_fast) if why is None else {"status": "REFUSED", "reason": why}
    check("someone who never stopped (1 m/s) never confirms a cell: NOT_JUDGED, no verdict",
          rf.get("status") == "NOT_JUDGED" and rf.get("verdict") is None
          and "occupied mark" in rf.get("reason", ""), rf.get("reason", rf.get("status")))
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL PASS")
