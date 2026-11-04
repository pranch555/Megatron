#!/usr/bin/env python3
"""mid360_capture.py - read the Livox Mid-360 straight off the wire, no driver.

Why this exists (2026-10-31): the driver would not connect. Found 2026-11-02:
the sensor reports device type 35 and the plain Mid-360 config only sets up type
9, so use msg_MID360s_launch.py (MID360_PLAN section 0). This tool stays useful
because it keeps every packet verbatim. The sensor streams with no driver: it
sends points to 192.168.1.50:56301 and IMU samples to 192.168.1.50:56401, measured
at about 2300 packets a second. Binding those two ports needs no driver and no
root, and it cannot run beside the driver, which binds the same ports.

Two subcommands:

    /mnt/ssd/tank_venv/bin/python mid360_capture.py record --seconds 30
    /mnt/ssd/tank_venv/bin/python mid360_capture.py report /mnt/ssd/mid360_captures/<name>.npz

`record` keeps every packet VERBATIM with two arrival clocks, so any later
analysis can re-decode it with different choices. `report` prints what a
PARKED robot can tell the training sim, and writes the numbers beside the
capture as JSON.

Packet layout is LivoxLidarEthernetPacket from Livox-SDK2 include/
livox_lidar_def.h (pragma pack 1): a 36-byte header, then dot_num records.
Point data_type 1 is int32 mm x/y/z, 2 is int16 cm x/y/z, 3 is spherical;
IMU data_type 0 is gyro rad/s then accel in g, all float32.

Frames. Everything here is in the SENSOR frame (x forward of the Mid-360's
own body, y left, z up) or the LEVEL frame, which is the sensor frame rotated
so the measured gravity points straight down, with no yaw added. Neither is
the tank's frame: the yaw between the Mid-360's x axis and the tank's nose is
NOT measurable from a parked cloud alone and is left to a wall-squaring test.
"""

import argparse
import json
import os
import selectors
import socket
import sys
import time

import numpy as np

HOST_IP = "192.168.1.50"
POINT_PORT = 56301
IMU_PORT = 56401
CAPTURE_DIR = "/mnt/ssd/mid360_captures"

HDR = np.dtype([("version", "u1"), ("length", "<u2"), ("time_interval", "<u2"),
                ("dot_num", "<u2"), ("udp_cnt", "<u2"), ("frame_cnt", "u1"),
                ("data_type", "u1"), ("time_type", "u1"), ("rsvd", "u1", (12,)),
                ("crc32", "<u4"), ("timestamp", "<u8")])
assert HDR.itemsize == 36
PT_HIGH = np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("refl", "u1"), ("tag", "u1")])
PT_LOW = np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("refl", "u1"), ("tag", "u1")])
PT_SPH = np.dtype([("depth", "<u4"), ("theta", "<u2"), ("phi", "<u2"), ("refl", "u1"), ("tag", "u1")])
IMU_REC = np.dtype([("gx", "<f4"), ("gy", "<f4"), ("gz", "<f4"),
                    ("ax", "<f4"), ("ay", "<f4"), ("az", "<f4")])
TIME_TYPES = {0: "NOT SYNCED (ns since sensor power-on)", 1: "PTP", 2: "GPS"}

# The sim's sensing band, sim/tank_spec_sim.py BAND_Z_MIN / BAND_Z_MAX: what
# counts as an obstacle, in metres above the floor.
BAND_Z_MIN, BAND_Z_MAX = 0.07, 0.48


# ---------------------------------------------------------------- record

def _udp_drops(inodes):
    """Kernel receive-buffer drops for our sockets, from /proc/net/udp.

    A drop here is a packet the NIC delivered and this process was too slow
    to read, which would otherwise look exactly like a sensor gap."""
    out = {}
    with open("/proc/net/udp") as f:
        next(f)
        for line in f:
            cols = line.split()
            if int(cols[9]) in inodes:
                out[inodes[int(cols[9])]] = int(cols[-1])
    return out


def record(args):
    os.makedirs(args.out_dir, exist_ok=True)
    sel = selectors.DefaultSelector()
    socks, inodes = {}, {}
    for name, port in (("pts", args.point_port), ("imu", args.imu_port)):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        s.bind((args.host, port))
        s.setblocking(False)
        sel.register(s, selectors.EVENT_READ, name)
        socks[name] = s
        inodes[os.fstat(s.fileno()).st_ino] = name
    drops0 = _udp_drops(inodes)
    pkts = {"pts": [], "imu": []}
    t_wall = {"pts": [], "imu": []}
    t_mono = {"pts": [], "imu": []}
    t_end = time.monotonic() + args.seconds
    print(f"recording {args.seconds:.0f} s from {args.host}:{args.point_port} "
          f"and :{args.imu_port} ...", flush=True)
    while time.monotonic() < t_end:
        for key, _ in sel.select(timeout=0.2):
            s, name = key.fileobj, key.data
            while True:
                try:
                    b = s.recv(2048)
                except BlockingIOError:
                    break
                tw, tm = time.time_ns(), time.monotonic_ns()
                pkts[name].append(b)
                t_wall[name].append(tw)
                t_mono[name].append(tm)
    drops1 = _udp_drops(inodes)
    for s in socks.values():
        s.close()

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(args.out_dir, f"mid360_{stamp}{'_' + args.tag if args.tag else ''}.npz")
    arrays = {}
    for name in ("pts", "imu"):
        lens = np.array([len(b) for b in pkts[name]], dtype=np.int64)
        arrays[f"{name}_data"] = np.frombuffer(b"".join(pkts[name]), dtype=np.uint8)
        arrays[f"{name}_offs"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        arrays[f"{name}_t_wall_ns"] = np.array(t_wall[name], dtype=np.int64)
        arrays[f"{name}_t_mono_ns"] = np.array(t_mono[name], dtype=np.int64)
    meta = {"host": args.host, "point_port": args.point_port, "imu_port": args.imu_port,
            "seconds": args.seconds, "stamp": stamp, "hostname": socket.gethostname(),
            "note": args.note,
            "kernel_drops": {n: drops1.get(n, 0) - drops0.get(n, 0) for n in ("pts", "imu")}}
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(path, **arrays)
    print(f"points packets {len(pkts['pts'])}, imu packets {len(pkts['imu'])}, "
          f"kernel drops {meta['kernel_drops']}")
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    if not pkts["pts"]:
        print("NO POINT PACKETS. Is 192.168.1.50 on the LiDAR port, and is the "
              "sensor still sending there?", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------- decode

def decode(cap):
    """-> dict of per-packet headers and per-record arrays for both streams."""
    out = {}
    for name in ("pts", "imu"):
        data, offs = cap[f"{name}_data"], cap[f"{name}_offs"]
        if len(offs) < 2:
            out[name] = None
            continue
        hdrs = np.empty(len(offs) - 1, HDR)
        recs, pkt_idx = [], []
        bad_len = 0
        for i in range(len(offs) - 1):
            b = data[offs[i]:offs[i + 1]]
            h = np.frombuffer(b, HDR, count=1)[0]
            hdrs[i] = h
            if h["length"] != len(b):
                bad_len += 1
            dt = {0: IMU_REC, 1: PT_HIGH, 2: PT_LOW, 3: PT_SPH}.get(int(h["data_type"]))
            if dt is None:
                raise SystemExit(f"unknown data_type {h['data_type']} in {name} packet {i}")
            n = (len(b) - HDR.itemsize) // dt.itemsize
            recs.append(np.frombuffer(b, dt, count=n, offset=HDR.itemsize))
            pkt_idx.append(np.full(n, i, dtype=np.int64))
        types = set(int(t) for t in hdrs["data_type"])
        if len(types) != 1:
            raise SystemExit(f"{name}: mixed data types {types}")
        rec = np.concatenate(recs)
        pkt = np.concatenate(pkt_idx)
        # Per-record time. The packet stamp is its FIRST record; the records
        # are spread evenly over time_interval (unit 0.1 us), which is how
        # livox_ros_driver2 assigns per-point offsets.
        k = np.concatenate([np.arange(len(r)) for r in recs])
        dot = hdrs["dot_num"].astype(np.int64)[pkt]
        span_ns = hdrs["time_interval"].astype(np.int64)[pkt] * 100
        t_ns = hdrs["timestamp"].astype(np.int64)[pkt] + k * span_ns // np.maximum(dot, 1)
        out[name] = {"hdr": hdrs, "rec": rec, "pkt": pkt, "t_ns": t_ns, "bad_len": bad_len,
                     "data_type": types.pop(),
                     "t_wall": cap[f"{name}_t_wall_ns"], "t_mono": cap[f"{name}_t_mono_ns"]}
    return out


def xyz_of(p):
    rec = p["rec"]
    if p["data_type"] == 1:
        return np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64) / 1000.0
    if p["data_type"] == 2:
        return np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64) / 100.0
    # Spherical: depth mm, theta zenith and phi azimuth in 0.01 deg.
    d = rec["depth"].astype(np.float64) / 1000.0
    th = np.radians(rec["theta"].astype(np.float64) / 100.0)
    ph = np.radians(rec["phi"].astype(np.float64) / 100.0)
    return np.stack([d * np.sin(th) * np.cos(ph), d * np.sin(th) * np.sin(ph), d * np.cos(th)], 1)


# ---------------------------------------------------------------- report helpers

def pct(a, qs=(50, 90, 99)):
    a = np.asarray(a)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} if a.size else {}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def level_rotation(up):
    """Rotation taking the measured up vector onto +z, with no yaw added."""
    u = up / np.linalg.norm(up)
    ez = np.array([0.0, 0.0, 1.0])
    c = float(u @ ez)
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(u, ez)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def fit_floor(pl, rng):
    """Floor plane in the LEVEL frame, or None.

    The floor is the most populated height BELOW the sensor. Robust because
    an object on the floor can only push a return up (CLAUDE.md 12.2), so
    the lowest dense level is the floor however much clutter stands on it."""
    z = pl[:, 2]
    horiz = np.hypot(pl[:, 0], pl[:, 1])
    cand = (z < -0.05) & (horiz > 0.25)
    if cand.sum() < 500:
        return None
    hist, edges = np.histogram(z[cand], bins=np.arange(-2.0, -0.05, 0.01))
    if hist.max() < 200:
        return None
    z0 = edges[np.argmax(hist)] + 0.005
    band = cand & (np.abs(z - z0) < 0.06)
    P = pl[band]
    best, best_n = None, 0
    for _ in range(300):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < 0.9:                 # a floor, not a wall
            continue
        d = -n @ s[0]
        inl = np.abs(P @ n + d) < 0.02
        if inl.sum() > best_n:
            best, best_n = (n, d), inl.sum()
    if best is None:
        return None
    n, d = best
    inl = np.abs(P @ n + d) < 0.02
    Q = P[inl]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    d = -n @ c
    mask = np.zeros(len(pl), bool)
    mask[np.flatnonzero(band)[inl]] = True
    return {"normal": n, "height_m": float(d), "residual": Q @ n + d, "mask": mask}


# ---------------------------------------------------------------- report

def report(args):
    cap = np.load(args.path)
    meta = json.loads(bytes(cap["meta_json"]).decode())
    dec = decode(cap)
    P, I = dec["pts"], dec["imu"]
    if P is None:
        raise SystemExit("no point packets in this capture")
    S = {"capture": os.path.basename(args.path), "meta": meta}
    print(f"\n=== {S['capture']}   ({meta.get('note') or 'no note'})")

    # ---------- 1. the stream
    h = P["hdr"]
    xyz = xyz_of(P)
    r3 = np.linalg.norm(xyz, axis=1)
    valid = r3 > 1e-6
    dur = (P["t_mono"][-1] - P["t_mono"][0]) / 1e9
    udp = h["udp_cnt"].astype(np.int64)
    gaps = int(np.count_nonzero((np.diff(udp) % 65536) != 1))
    fc = h["frame_cnt"].astype(np.int64)
    tags, tag_n = np.unique(P["rec"]["tag"], return_counts=True)
    S["stream"] = {
        "seconds": dur, "packets_per_s": len(h) / dur, "points_per_s": len(xyz) / dur,
        "points_per_packet": int(np.median(h["dot_num"])), "data_type": P["data_type"],
        "time_type": sorted(set(int(t) for t in h["time_type"])),
        "length_mismatch": P["bad_len"], "udp_cnt_gaps": gaps,
        "frame_cnt_changes_per_s": int(np.count_nonzero(np.diff(fc) != 0)) / dur,
        "no_return_fraction": float(1 - valid.mean()),
        "kernel_drops": meta.get("kernel_drops"),
        "tags": {int(t): float(n / len(xyz)) for t, n in zip(tags, tag_n)},
    }
    st = S["stream"]
    print("\n1. THE STREAM")
    print(f"   {st['packets_per_s']:.0f} packets/s, {st['points_per_s']:.0f} points/s, "
          f"{st['points_per_packet']} points per packet, data_type {st['data_type']}")
    print(f"   time stamps: {', '.join(TIME_TYPES.get(t, str(t)) for t in st['time_type'])}")
    print(f"   lost packets (udp_cnt gaps) {gaps}, kernel drops {st['kernel_drops']}, "
          f"bad lengths {st['length_mismatch']}")
    print(f"   frame counter changes {st['frame_cnt_changes_per_s']:.1f}/s, "
          f"no-return points {100 * st['no_return_fraction']:.1f}%")
    print(f"   tag values {st['tags']}")

    # ---------- 2. timing
    ts = h["timestamp"].astype(np.int64)
    order = np.argsort(P["t_mono"], kind="stable")
    dts = np.diff(ts[order]) / 1e6
    span_us = h["time_interval"].astype(np.float64) / 10.0
    tm = P["t_mono"].astype(np.float64) / 1e9
    # Arrival minus sensor stamp. With no clock sync the two clocks differ by
    # an unknown constant and drift apart, so fit and remove a line and keep
    # only the VARIABLE part: how much later than its fastest packet each one
    # arrived. That is jitter, not absolute latency.
    dd = (P["t_mono"].astype(np.float64) - ts) / 1e6
    A = np.vstack([tm - tm[0], np.ones_like(tm)]).T
    coef, *_ = np.linalg.lstsq(A, dd, rcond=None)
    jit = dd - A @ coef
    jit -= jit.min()
    S["timing"] = {
        "packet_dt_ms": pct(dts, (1, 50, 99)), "reordered_packets": int((dts < 0).sum()),
        "packet_span_us": pct(span_us, (50,)),
        "sensor_clock_drift_ppm": float(coef[0] * 1e3),
        "arrival_jitter_ms": pct(jit, (50, 90, 99, 100)),
    }
    if I is not None:
        it = I["hdr"]["timestamp"].astype(np.int64)
        io = np.argsort(I["t_mono"], kind="stable")
        idt = np.diff(it[io]) / 1e6
        S["timing"]["imu_rate_hz"] = float(len(it) / ((I["t_mono"][-1] - I["t_mono"][0]) / 1e9))
        S["timing"]["imu_dt_ms"] = pct(idt, (1, 50, 99))
    T = S["timing"]
    print("\n2. TIMING (sensor clock; no sync, so ages are RELATIVE)")
    print(f"   point packets every {T['packet_dt_ms']['p50']:.3f} ms (p1 {T['packet_dt_ms']['p1']:.3f}, "
          f"p99 {T['packet_dt_ms']['p99']:.3f}); each spans {T['packet_span_us']['p50']:.0f} us")
    print(f"   arrival jitter beyond the fastest packet: p50 {T['arrival_jitter_ms']['p50']:.2f} ms, "
          f"p99 {T['arrival_jitter_ms']['p99']:.2f}, max {T['arrival_jitter_ms']['p100']:.2f}")
    print(f"   sensor clock runs {T['sensor_clock_drift_ppm']:+.1f} ppm against the Jetson's")
    if I is not None:
        print(f"   IMU {T['imu_rate_hz']:.1f} Hz, sample gap p1 {T['imu_dt_ms']['p1']:.2f} / "
              f"p50 {T['imu_dt_ms']['p50']:.2f} / p99 {T['imu_dt_ms']['p99']:.2f} ms")

    # ---------- 3. IMU: the mount tilt
    print("\n3. MOUNT TILT FROM THE MID-360's OWN IMU (parked)")
    up = None
    if I is None:
        print("   no IMU packets")
    else:
        rec = I["rec"]
        acc = np.stack([rec["ax"], rec["ay"], rec["az"]], 1).astype(np.float64)
        gyr = np.stack([rec["gx"], rec["gy"], rec["gz"]], 1).astype(np.float64)
        up = acc.mean(0)
        u = up / np.linalg.norm(up)
        # At rest the accelerometer reads the reaction to gravity, i.e. UP.
        # Each sensor axis is reported by how far it points BELOW the
        # horizon, -asin(up . axis). That reads the same for an upright or an
        # inverted mount, where "nose down" and "left up" would not.
        below = lambda c: float(np.degrees(np.arcsin(-c)))
        S["imu"] = {"acc_mean_g": up.tolist(), "acc_norm_g": float(np.linalg.norm(up)),
                    "up_unit": u.tolist(), "inverted": bool(u[2] < 0),
                    "z_axis_from_up_deg": float(np.degrees(np.arccos(np.clip(u[2], -1, 1)))),
                    "x_axis_below_horizon_deg": below(u[0]),
                    "y_axis_below_horizon_deg": below(u[1]),
                    "acc_std_g": acc.std(0).tolist(),
                    "gyro_bias_dps": np.degrees(gyr.mean(0)).tolist(),
                    "gyro_std_dps": np.degrees(gyr.std(0)).tolist()}
        im = S["imu"]
        print(f"   gravity |a| {im['acc_norm_g']:.4f} g, up vector in sensor frame "
              f"({u[0]:+.4f}, {u[1]:+.4f}, {u[2]:+.4f})")
        print(f"   mounted {'UPSIDE DOWN' if im['inverted'] else 'upright'}: its z axis is "
              f"{im['z_axis_from_up_deg']:.2f} deg from straight up")
        print(f"   its +x axis points {im['x_axis_below_horizon_deg']:+.2f} deg below the horizon, "
              f"its +y axis {im['y_axis_below_horizon_deg']:+.2f} deg")
        print(f"   gyro bias {np.round(im['gyro_bias_dps'], 3).tolist()} deg/s, "
              f"noise {np.round(im['gyro_std_dps'], 3).tolist()} deg/s")

    # ---------- 4. the floor: height and an independent tilt
    rng = np.random.default_rng(0)
    R = level_rotation(up) if up is not None else np.eye(3)
    # Turn the level frame about z so azimuth 0 is the horizontal direction
    # of the sensor's own +x. Without this an inverted mount puts +x at 180.
    xh = R @ np.array([1.0, 0.0, 0.0])
    yaw = np.arctan2(xh[1], xh[0])
    cz, sz = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ R
    pl = xyz[valid] @ R.T
    fl = fit_floor(pl, rng)
    h_m = None
    print("\n4. THE FLOOR (level frame)")
    if fl is None:
        print("   no floor plane found: too little floor in view")
    else:
        h_m = fl["height_m"]
        tilt = float(np.degrees(np.arccos(fl["normal"][2])))
        res = fl["residual"]
        fh = np.hypot(pl[fl["mask"], 0], pl[fl["mask"], 1])
        by_r = {}
        for lo, hi in ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 6.0)):
            m = (fh >= lo) & (fh < hi)
            if m.sum() > 200:
                by_r[f"{lo:.0f}-{hi:.0f} m"] = {"n": int(m.sum()), "std_mm": float(1e3 * res[m].std())}
        S["floor"] = {"sensor_height_m": h_m, "imu_vs_floor_tilt_deg": tilt,
                      "inliers": int(fl["mask"].sum()), "residual_std_mm": float(1e3 * res.std()),
                      "residual_by_range": by_r, "nearest_floor_m": pct(fh, (1, 5, 50))}
        F = S["floor"]
        print(f"   sensor optical centre {h_m:.3f} m above the floor")
        print(f"   floor normal vs IMU gravity: {tilt:.2f} deg apart "
              f"({'AGREE' if tilt < 1.0 else 'DISAGREE - one of them is wrong'})")
        print(f"   floor residual std {F['residual_std_mm']:.1f} mm over {F['inliers']} points "
              f"(sensor noise plus floor roughness): "
              + ", ".join(f"{k} {v['std_mm']:.1f}" for k, v in by_r.items()))
        print(f"   nearest floor return: p1 {F['nearest_floor_m']['p1']:.2f} m, "
              f"p5 {F['nearest_floor_m']['p5']:.2f} m")

    # ---------- 5. field of view and what the beams can reach
    az = np.arctan2(pl[:, 1], pl[:, 0])
    horiz = np.hypot(pl[:, 0], pl[:, 1])
    el = np.arctan2(pl[:, 2], horiz)
    rv = r3[valid]
    raw = xyz[valid]
    el_s = np.degrees(np.arctan2(raw[:, 2], np.hypot(raw[:, 0], raw[:, 1])))
    S["fov"] = {"sensor_elevation_deg": pct(el_s, (0.1, 1, 50, 99, 99.9)),
                "level_elevation_deg": pct(np.degrees(el), (0.1, 1, 50, 99, 99.9)),
                "min_range_m": pct(rv, (0.01, 0.1, 1))}
    print("\n5. FIELD OF VIEW")
    fs, fv = S["fov"]["sensor_elevation_deg"], S["fov"]["level_elevation_deg"]
    print(f"   elevation, sensor frame: {fs['p0.1']:+.1f} to {fs['p99.9']:+.1f} deg (0.1-99.9 pct)")
    print(f"   elevation, level frame:  {fv['p0.1']:+.1f} to {fv['p99.9']:+.1f} deg")
    mr = S["fov"]["min_range_m"]
    print(f"   nearest returns: p0.01 {mr['p0.01']:.3f} m, p0.1 {mr['p0.1']:.3f}, p1 {mr['p1']:.3f}")
    # How near an object of height H can be and still be seen: its top must
    # sit above the LOWEST beam in that direction, i.e. (H - h) / d >=
    # tan(lowest elevation), so d >= (h - H) / tan(-lowest) for H < h.
    Hs = (0.03, 0.05, 0.07, 0.10, 0.18, 0.30)
    print("   by direction (level frame, 0 = horizontal direction of the Mid-360's +x, CCW):")
    print("     sector   points  beams from/to (deg)  all beams end  farthest  hits<0.30m  nearest  floor from |  "
          "nearest visible (m), object H tall:")
    print("                                           on floor by    return                                   |  "
          + "  ".join(f"{H:.2f}" for H in Hs))
    sectors = []
    for c in range(-180, 180, 30):
        m = np.abs(wrap(az - np.radians(c))) < np.radians(15)
        n = int(m.sum())
        row = {"centre_deg": c, "points": n}
        if n < 100:
            sectors.append(row)
            print(f"     {c:+5d}  {n:7d}   (too few points)")
            continue
        el_lo = float(np.percentile(el[m], 0.5))
        el_hi = float(np.percentile(el[m], 99.5))
        # A beam below the horizon ends on the floor at h / tan(-e); if even
        # the HIGHEST beam in a direction points down, nothing past that
        # distance can be seen there at any height.
        reach = (float(h_m / np.tan(-el_hi)) if (h_m is not None and el_hi < 0) else float("inf"))
        row.update({"lowest_beam_deg": float(np.degrees(el_lo)),
                    "highest_beam_deg": float(np.degrees(el_hi)),
                    "beams_end_on_floor_by_m": reach,
                    "farthest_return_p99_m": float(np.percentile(horiz[m], 99)),
                    "under_0p30_frac": float((rv[m] < 0.30).mean()),
                    "nearest_p1_m": float(np.percentile(rv[m], 1))})
        ff = None
        if fl is not None:
            fm = m & fl["mask"]
            ff = float(np.percentile(horiz[fm], 2)) if fm.sum() > 50 else None
        row["floor_from_m"] = ff
        vis = []
        for H in Hs:
            if h_m is None:
                vis.append(None)
            elif H >= h_m:
                vis.append(0.0)
            elif el_lo >= 0:
                vis.append(float("inf"))
            else:
                vis.append(float((h_m - H) / np.tan(-el_lo)))
        row["visible_from_m"] = dict(zip([str(H) for H in Hs], vis))
        sectors.append(row)
        rch = "   never  " if np.isinf(reach) else f"  {reach:5.2f} m  "
        print(f"     {c:+5d}  {n:7d}   {np.degrees(el_lo):+6.1f} to {np.degrees(el_hi):+5.1f}  "
              f"{rch}   {row['farthest_return_p99_m']:5.2f} m   "
              f"{100 * row['under_0p30_frac']:5.1f}%    {row['nearest_p1_m']:5.2f} m  "
              f"{'   -   ' if ff is None else f'{ff:5.2f} m'}  |  "
              + "  ".join("  -  " if v is None else (" inf " if np.isinf(v) else f"{v:5.2f}")
                          for v in vis))
    S["fov"]["sectors"] = sectors

    # ---------- 6. thin objects: how often one scan's beams cross a pole
    # A pole of width w at horizontal range d spans an azimuth of
    # 2 atan(w / 2d) and, inside the sim's sensing band, the elevations from
    # atan((BAND_Z_MIN - h) / d) to atan((BAND_Z_MAX - h) / d). It is HIT in
    # a 100 ms frame if any beam that frame points into that box. Direction
    # only, on purpose: whether something in THIS room stood in front of the
    # pole is a fact about the room, not the sensor. Beams that returned
    # nothing have no direction in Cartesian packets, so a blocked bearing
    # reads 0 here, which is right: the sensor is blind there. A real pole
    # is still the referee.
    if h_m is not None:
        tpt = P["t_ns"][valid]
        frame = (tpt - tpt.min()) // 100_000_000
        nfr = int(frame.max()) + 1
        bearings = (0, 45, 90, 135, 180, -135, -90, -45)
        res6 = []
        print("\n6. THIN OBJECTS (virtual pole in the sensing band, real beam directions; per 100 ms frame)")
        print("     width  range   " + "  ".join(f"{b:+4d}" for b in bearings) + "   bearing, deg")
        for w in (0.03, 0.05):
            for d in (0.5, 1.0, 2.0, 3.0):
                half = np.arctan(w / 2 / d)
                e0, e1 = np.arctan((BAND_Z_MIN - h_m) / d), np.arctan((BAND_Z_MAX - h_m) / d)
                cells = []
                for b in bearings:
                    m = (np.abs(wrap(az - np.radians(b))) < half) & (el >= e0) & (el <= e1)
                    p = len(np.unique(frame[m])) / nfr
                    cells.append(p)
                    res6.append({"width_m": w, "range_m": d, "bearing_deg": b, "hit_prob": p,
                                 "beams_per_frame": float(m.sum() / nfr)})
                print(f"     {w * 100:3.0f} cm  {d:3.1f} m   " + "  ".join(f"{p:4.2f}" for p in cells))
        S["thin_pole"] = res6
        print("   the sim today uses THIN_HIT_PROB 0.25 for every thin cell (the L2's figure)")

    # ---------- 7. how the pattern fills in, and where it never reaches
    # The Mid-360 does not repeat its pattern, so coverage of its own field
    # of view grows with time. Cells are 1 x 1 deg in the SENSOR frame over
    # its nominal -7..+52 deg elevation. A cell still empty after the whole
    # capture is a direction that returned nothing: blocked inside 0.1 m,
    # out of range, or a surface that does not reflect.
    tv = P["t_ns"][valid]
    saz = np.degrees(np.arctan2(raw[:, 1], raw[:, 0]))
    cell = ((np.clip(el_s, -7, 51.999) + 7).astype(np.int64) * 360
            + (np.floor(saz) + 180).astype(np.int64) % 360)
    nominal = (el_s >= -7) & (el_s < 52)
    ncell = 59 * 360
    cov = {}
    for win in (0.1, 0.2, 0.5, 1.0):
        span = int(win * 1e9)
        fr = []
        for k in range(min(20, int((tv.max() - tv.min()) // span))):
            m = nominal & (tv >= tv.min() + k * span) & (tv < tv.min() + (k + 1) * span)
            fr.append(len(np.unique(cell[m])) / ncell)
        cov[f"{win:.1f} s"] = float(np.mean(fr)) if fr else None
    seen = np.zeros(ncell, bool)
    seen[np.unique(cell[nominal])] = True
    cov["whole capture"] = float(seen.mean())
    # Where the never-seen cells point, in the level frame.
    ei, ai = np.divmod(np.flatnonzero(~seen), 360)
    he = np.radians(ei - 7 + 0.5)
    ha = np.radians(ai - 180 + 0.5)
    hv = np.stack([np.cos(he) * np.cos(ha), np.cos(he) * np.sin(ha), np.sin(he)], 1) @ R.T
    haz = np.degrees(np.arctan2(hv[:, 1], hv[:, 0]))
    hel = np.degrees(np.arctan2(hv[:, 2], np.hypot(hv[:, 0], hv[:, 1])))
    holes = []
    for c in range(-180, 180, 30):
        m = np.abs((haz - c + 180) % 360 - 180) < 15
        if m.sum():
            holes.append({"centre_deg": c, "cells": int(m.sum()),
                          "elev_deg": [float(hel[m].min()), float(hel[m].max())]})
    S["coverage"] = {"fraction_of_fov": cov, "holes_by_direction": holes}
    print("\n7. HOW THE PATTERN FILLS IN (share of its own 1x1 deg field of view hit)")
    print("   " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in cov.items() if v is not None))
    print("   never hit in the whole capture, by level-frame direction:")
    for hr in holes:
        print(f"     {hr['centre_deg']:+5d} deg: {hr['cells']:5d} cells, "
              f"elevation {hr['elev_deg'][0]:+.0f} to {hr['elev_deg'][1]:+.0f} deg")

    out = os.path.splitext(args.path)[0] + "_report.json"

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, np.generic):
            o = o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    with open(out, "w") as f:
        json.dump(_clean(S), f, indent=1)
    print(f"\nwrote {out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record raw packets")
    r.add_argument("--seconds", type=float, default=30.0)
    r.add_argument("--host", default=HOST_IP)
    r.add_argument("--point-port", type=int, default=POINT_PORT)
    r.add_argument("--imu-port", type=int, default=IMU_PORT)
    r.add_argument("--out-dir", default=CAPTURE_DIR)
    r.add_argument("--tag", default="", help="short word added to the file name")
    r.add_argument("--note", default="", help="what the scene was, kept in the file")
    p = sub.add_parser("report", help="analyse a capture")
    p.add_argument("path")
    a = ap.parse_args()
    return record(a) if a.cmd == "record" else report(a)


if __name__ == "__main__":
    sys.exit(main())
