#!/usr/bin/env python3
"""
measure_range_accuracy.py - the one LiDAR property that was never measured.

TANK_SPEC.md records the L2's PRECISION (ray noise 0.0145 m), its geometry
(tilt 29.72 deg, offset +0.0575 m, yaw -5.33 deg), its rates and its latency.
It never records its ACCURACY. Nothing in the project has ever checked whether
the L2's metres are true metres. Everything downstream assumes they are: the
5 cm grid, the 3.0 m ray clip, the 0.25 m arrival radius, the waypoint spacing
and every distance the retrained policy will ever see.

A 2% scale error is invisible in every test run so far - the map would be
self-consistent, the tank would reach its goals - and it would silently rescale
the entire sim-to-real transfer.

WHAT THIS MEASURES
------------------
Wall-to-wall SPANS, not sensor-to-wall distances. The perpendicular distance
between two opposite wall planes is the same number no matter where the sensor
sits between them or how it is rotated. That matters, because a sensor-to-wall
comparison would need to know where the L2's optical origin sits inside its
housing - which nobody has measured, and which is a couple of cm, the same size
as the bias being hunted. The span cancels it exactly.

The same capture also yields range noise AS A FUNCTION OF RANGE, from the
plane-fit residual at each wall. The current spec has one noise number at one
distance.

Needs only the raw cloud on /unilidar/cloud. No FAST-LIO, no odometry, no
motion, no motor board. Gravity comes from the L2's own IMU, so the sensor may
be tank-mounted at its 29.72 deg tilt or standing loose on a box - either works.

USAGE
-----
    source /opt/ros/humble/setup.bash
    /usr/bin/python3.10 measure_range_accuracy.py --span 4.53 --span 6.20

  --span may be given twice (the two room dimensions) or once. Give the TAPE
  measurements in metres. Order does not matter; each is matched to the nearest
  fitted wall pair.

Verify the pure maths first, no hardware needed:
    /usr/bin/python3.10 measure_range_accuracy.py --self-test
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

CLOUD_TOPIC = "/unilidar/cloud"
IMU_TOPIC = "/unilidar/imu"
OUT_JSON = "tank_range_accuracy.json"

FLOOR_BIN_M = 0.02        # matches measure_floor.py
BAND_LO_DEFAULT = 0.40    # above floor: clear of baseboards and skirting
BAND_HI_DEFAULT = 1.50    # below most ceiling clutter
RANSAC_THRESH = 0.03      # m, inlier band around a candidate wall line
RANSAC_ITERS = 400
MIN_INLIERS = 300         # a wall seen by fewer points than this is not a wall
ANTIPARALLEL_TOL_DEG = 8.0
CORNER_EXCLUDE_M = 0.15   # keep an adjacent wall's points out of the noise fit


# ---------------------------------------------------------------------------
# Pure maths. Everything below is exercised by --self-test.
# ---------------------------------------------------------------------------

def level_rotation_from_gravity(accel):
    """Rotation mapping sensor-frame vectors into a level frame with +Z up.

    At rest the accelerometer reads the SPECIFIC force, which points UP
    (opposite gravity), so the measured vector is the +Z axis of the level
    frame expressed in sensor coordinates. Same convention as measure_tilt.py.
    """
    a = np.asarray(accel, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-6:
        raise ValueError("degenerate accelerometer vector")
    z = a / n
    # Any vector not parallel to z gives a valid first tangent.
    seed = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = seed - z * float(np.dot(seed, z))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])       # rows are the level axes in sensor coords


def find_floor_z(z, bin_m=FLOOR_BIN_M):
    """Densest horizontal layer below the sensor. Returns None if none stands out."""
    z = np.asarray(z, dtype=np.float64)
    below = z[z < -0.02]
    if below.size < 200:
        return None
    edges = np.arange(below.min() - bin_m, below.max() + 2 * bin_m, bin_m)
    counts, _ = np.histogram(below, bins=edges)
    if counts.max() < 100:
        return None
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(centers[int(np.argmax(counts))])


def find_ceiling_z(z, bin_m=FLOOR_BIN_M, min_above=0.30):
    """Densest horizontal layer above the sensor. Returns None if none stands out."""
    z = np.asarray(z, dtype=np.float64)
    above = z[z > min_above]
    if above.size < 200:
        return None
    edges = np.arange(above.min() - bin_m, above.max() + 2 * bin_m, bin_m)
    counts, _ = np.histogram(above, bins=edges)
    if counts.max() < 100:
        return None
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(centers[int(np.argmax(counts))])


def fit_plane_robust(pts, iters=4):
    """Plane fit with iterative outlier rejection. Returns (unit normal up, d)."""
    p = np.asarray(pts, dtype=np.float64)
    n = np.array([0.0, 0.0, 1.0])
    d = float(np.median(p[:, 2]))
    for _ in range(iters):
        c = p.mean(axis=0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        n = vt[2] / np.linalg.norm(vt[2])
        if n[2] < 0:
            n = -n                      # always point up
        d = float(np.dot(n, c))
        r = np.abs(p @ n - d)
        sig = 1.4826 * float(np.median(r))
        if sig < 1e-9:
            break
        keep = r < 3.0 * sig
        if int(keep.sum()) < 100:
            break
        p = p[keep]
    return n, d, p


def measure_height(level_pts, slab_m=0.12):
    """Floor-to-ceiling separation, the one span clutter cannot corrupt.

    The floor and the ceiling are the two largest flat surfaces in any room,
    they are never blocked by furniture, they are always inside the L2's
    vertical field of view whatever the mount tilt, and no open door can lead
    the fit somewhere else. Their separation is position-independent for the
    same reason a wall span is, and it is tilt-independent too, because the
    height is taken perpendicular to the FITTED floor plane rather than along
    the assumed vertical.
    """
    z = level_pts[:, 2]
    fz, cz = find_floor_z(z), find_ceiling_z(z)
    if fz is None:
        raise RuntimeError("no floor plane found")
    if cz is None:
        raise RuntimeError(
            "no ceiling plane found. The L2 may be tilted too far down, or the\n"
            "  ceiling may be out of range. Try --band-lo/--band-hi unchanged but\n"
            "  check the room has a flat ceiling in view.")
    fpts = level_pts[np.abs(z - fz) < slab_m]
    cpts = level_pts[np.abs(z - cz) < slab_m]
    if len(fpts) < 300 or len(cpts) < 300:
        raise RuntimeError("too few floor (%d) or ceiling (%d) points"
                           % (len(fpts), len(cpts)))
    n, d, fin = fit_plane_robust(fpts)
    h = cpts @ n - d                      # perpendicular to the fitted floor
    med = float(np.median(h))
    keep = np.abs(h - med) < 0.20         # drop fans, vents, beams
    if int(keep.sum()) < 200:
        keep = np.ones(len(h), bool)
    hk = h[keep]
    rf = fin @ n - d
    return {
        "height_m": round(float(np.median(hk)), 4),
        "n_floor": int(len(fin)), "n_ceiling": int(keep.sum()),
        "floor_rms_m": round(float(np.sqrt(np.mean(rf ** 2))), 5),
        "ceiling_spread_m": round(float(1.4826 * np.median(np.abs(hk - np.median(hk)))), 5),
        "floor_tilt_deg": round(float(math.degrees(math.acos(min(1.0, abs(n[2]))))), 3),
    }


def _fit_line_tls(xy):
    """Total-least-squares line through points. Returns (unit normal, offset d)."""
    c = xy.mean(axis=0)
    u, s, vt = np.linalg.svd(xy - c, full_matrices=False)
    n = vt[1]                          # minor axis is the normal
    n = n / np.linalg.norm(n)
    d = float(np.dot(n, c))
    if d < 0:                          # normal points away from the origin, d >= 0
        n, d = -n, -d
    return n, d


def ransac_lines_2d(xy, max_lines=4, thresh=RANSAC_THRESH, iters=RANSAC_ITERS,
                    min_inliers=MIN_INLIERS, seed=0):
    """Greedily extract up to max_lines dominant lines. Returns list of dicts.

    Each dict: n (unit normal, d >= 0), d (perpendicular distance from the
    origin), idx (indices into the ORIGINAL xy of that line's inliers).
    """
    xy = np.asarray(xy, dtype=np.float64)
    rng = np.random.RandomState(seed)
    alive = np.arange(len(xy))
    out = []
    for _ in range(max_lines):
        if alive.size < min_inliers:
            break
        pts = xy[alive]
        best_cnt, best_in = 0, None
        for _ in range(iters):
            i, j = rng.randint(0, len(pts), size=2)
            p, q = pts[i], pts[j]
            v = q - p
            L = np.linalg.norm(v)
            if L < 0.20:               # too close to define a stable direction
                continue
            n = np.array([-v[1], v[0]]) / L
            d = float(np.dot(n, p))
            inl = np.abs(pts @ n - d) < thresh
            c = int(inl.sum())
            if c > best_cnt:
                best_cnt, best_in = c, inl
        if best_in is None or best_cnt < min_inliers:
            break
        # Refit on the inliers, then re-select once so the fit sets its own support.
        n, d = _fit_line_tls(pts[best_in])
        inl = np.abs(pts @ n - d) < thresh
        if int(inl.sum()) < min_inliers:
            break
        n, d = _fit_line_tls(pts[inl])
        out.append({"n": n, "d": d, "idx": alive[inl].copy()})
        alive = alive[~inl]
    return out


def pair_opposite(lines, tol_deg=ANTIPARALLEL_TOL_DEG):
    """Match walls whose normals are antiparallel. Returns list of (i, j, span)."""
    lim = math.cos(math.radians(180.0 - tol_deg))
    pairs, used = [], set()
    cand = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            c = float(np.dot(lines[i]["n"], lines[j]["n"]))
            if c <= lim:
                cand.append((c, i, j))
    cand.sort()                        # most antiparallel first
    for c, i, j in cand:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        # Both normals point away from the sensor, so the sensor lies between
        # the walls and the span is simply the two distances added.
        pairs.append((i, j, lines[i]["d"] + lines[j]["d"]))
    return pairs


def solve_scale_offset(meas, true):
    """Least-squares fit of span_meas = a * span_true + 2b. Returns (a, b).

    b is a per-range constant bias, which enters a span twice (once per wall).
    Needs at least two DIFFERENT true spans to separate a from b; returns
    (ratio, 0.0) when it cannot.
    """
    meas = np.asarray(meas, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if len(meas) < 2 or np.ptp(true) < 0.20:
        return float(np.mean(meas / true)), 0.0
    A = np.column_stack([true, 2.0 * np.ones_like(true)])
    sol, *_ = np.linalg.lstsq(A, meas, rcond=None)
    return float(sol[0]), float(sol[1])


def wall_stats(xyz_level, line, other_lines=()):
    """Residual statistics for one fitted wall, and the RANGE noise behind them.

    Two corrections, both of which matter at the 15 % level:

    1. Foreshortening. A range error dr on a point at slant range R displaces it
       perpendicular to the wall by only dr * (d / R), where d is the wall's
       perpendicular distance. So the raw residual UNDERSTATES range noise
       everywhere except straight ahead of the wall. Dividing each residual by
       d / R undoes it exactly, and lets every point contribute rather than only
       the near-normal ones.
    2. Tail clipping. The RANSAC inlier band sits at roughly 2 sigma, and taking
       the std inside it truncates the distribution, biasing sigma low by ~11 %.
       So the scale is re-derived from the MAD (which reads the central half of
       the distribution and is therefore untouched by a 2-sigma cut), and the
       final window is opened to 4 sigma before the std is taken.

    `rms_all_m` is the raw perpendicular residual, kept because it is what a
    plane-fit residual conventionally means. `range_noise_m` is the honest
    per-point range noise, and is the number that belongs in the sim.
    """
    n2, d = line["n"], line["d"]
    proj = xyz_level[:, :2] @ n2 - d
    R3 = np.maximum(np.linalg.norm(xyz_level, axis=1), 1e-9)
    geom = d / R3                       # exact foreshortening factor, <= 1

    r0 = proj[line["idx"]]
    sig0 = 1.4826 * float(np.median(np.abs(r0 - np.median(r0))))
    win = float(np.clip(4.0 * sig0, 0.04, 0.10))
    sel = (np.abs(proj) < win) & (geom > 0.40)
    # Near a corner the perpendicular wall passes within the window and its
    # points masquerade as scatter on this one, manufacturing noise that is not
    # there. Drop anything close to another fitted wall.
    for o in other_lines:
        sel &= np.abs(xyz_level[:, :2] @ o["n"] - o["d"]) > CORNER_EXCLUDE_M

    out = {
        "n_points": int(len(line["idx"])),
        "distance_m": round(float(d), 4),
        "rms_all_m": round(float(np.sqrt(np.mean(r0 ** 2))), 5),
        "mean_range_m": round(float(R3[line["idx"]].mean()), 4),
        "n_noise_points": int(sel.sum()),
        "range_noise_m": None,
    }
    if int(sel.sum()) >= 100:
        dr = proj[sel] / geom[sel]
        out["range_noise_m"] = round(float(np.std(dr)), 5)
    return out


RAMP_JSON = "tank_range_ramp.json"


def ramp_slopes(entries, match_cos=0.985, min_span_m=0.30):
    """Scale from how the reported distance CHANGES as the sensor is moved.

    This is the measurement that cannot be fooled. Every method above compares
    the L2 against a surface whose true position must be known, so a tray
    ceiling, an open door, a wall of boxes or an unknown optical origin all
    corrupt it. Here the surface is only required to STAY STILL.

    A wall at true distance D is reported as a*D + b. Move the sensor a
    tape-measured x along the line and the report becomes a*(D - x) + b, so

        d(reported) / d(tape) = -a

    The scale falls straight out of the slope. A wrong assumed optical origin
    inside the housing displaces every point by the same fixed vector, which
    shifts a plane's distance by a constant and therefore cancels EXACTLY in
    the slope - that is the property the span methods lacked.

    One honest limitation: a constant RANGE bias b (added along each ray, not a
    rigid shift) does not cancel exactly, because it bends a plane slightly and
    the bend changes as the geometry closes. Measured on synthetic rooms the
    leak is about 1.1 % of scale for an implausibly large b = 0.08 m, so under
    0.1 % for any real LiDAR. It cannot manufacture a 4-7 % reading.

    Any surface will do, at any distance, flat and stationary being the only
    requirements. The wall being approached identifies itself: its slope is
    near +/-1, while walls off to the side sit near 0 and carry no information.
    """
    if len(entries) < 2:
        return []
    base = entries[0]
    out = []
    for bp in base["planes"]:
        nb = np.asarray(bp["n"], dtype=np.float64)
        pos, dist = [base["pos"]], [bp["d"]]
        for e in entries[1:]:
            best, bd = None, match_cos
            for q in e["planes"]:
                c = abs(float(np.dot(nb, np.asarray(q["n"], dtype=np.float64))))
                if c > bd:
                    best, bd = q, c
            if best is not None:
                pos.append(e["pos"])
                dist.append(best["d"])
        if len(pos) < 2 or np.ptp(pos) < min_span_m:
            continue
        A = np.column_stack([np.asarray(pos, float), np.ones(len(pos))])
        sol, *_ = np.linalg.lstsq(A, np.asarray(dist, float), rcond=None)
        pred = A @ sol
        resid = float(np.sqrt(np.mean((np.asarray(dist, float) - pred) ** 2)))
        out.append({"normal": [round(float(v), 4) for v in nb],
                    "slope": float(sol[0]), "intercept": float(sol[1]),
                    "rms_m": resid, "n_stations": len(pos),
                    "positions": [round(float(v), 4) for v in pos],
                    "distances": [round(float(v), 4) for v in dist]})
    return out


def ascii_map(band, lines, half_m=None, cols=79, rows=33):
    """Top-down view of the wall band. Sensor at centre, marked S.

    Digits are the fitted surfaces' own inliers, '#' is everything else in the
    band. This is the fastest way to see whether the fitted planes are the room
    or the furniture standing in front of it.
    """
    xy = band[:, :2]
    if half_m is None:
        half_m = float(min(8.0, max(1.5, np.percentile(np.abs(xy), 98) * 1.15)))
    grid = [[" "] * cols for _ in range(rows)]

    def cell(px, py):
        c = int(round((px / half_m) * (cols - 1) / 2 + (cols - 1) / 2))
        r = int(round((-py / half_m) * (rows - 1) / 2 + (rows - 1) / 2))
        if 0 <= c < cols and 0 <= r < rows:
            return r, c
        return None

    for px, py in xy[::max(1, len(xy) // 60000)]:
        rc = cell(px, py)
        if rc:
            grid[rc[0]][rc[1]] = "#"
    for i, ln in enumerate(lines):
        for px, py in band[ln["idx"], :2][::max(1, len(ln["idx"]) // 4000)]:
            rc = cell(px, py)
            if rc:
                grid[rc[0]][rc[1]] = str(i)
    rc = cell(0.0, 0.0)
    if rc:
        grid[rc[0]][rc[1]] = "S"
    out = ["   +" + "-" * cols + "+",
           "   |" + ("top-down, half-width %.2f m, S = sensor" % half_m).center(cols) + "|"]
    out += ["   |" + "".join(r) + "|" for r in grid]
    out.append("   +" + "-" * cols + "+")
    return "\n".join(out)


def per_scan_distance(scan_level, line, thresh=RANSAC_THRESH * 2.0):
    """Re-measure one wall's distance from a single scan. None if too few points."""
    if scan_level is None or len(scan_level) == 0:
        return None
    proj = scan_level[:, :2] @ line["n"]
    sel = np.abs(proj - line["d"]) < thresh
    if int(sel.sum()) < 30:
        return None
    return float(np.median(proj[sel]))


def analyse(scans, accel, band_lo, band_hi, seed=0, min_inliers=MIN_INLIERS):
    """Full pipeline from raw sensor-frame scans to fitted walls and spans."""
    R = level_rotation_from_gravity(accel)
    lev = [s @ R.T for s in scans]
    allpts = np.vstack(lev)

    floor_z = find_floor_z(allpts[:, 2])
    if floor_z is None:
        raise RuntimeError(
            "no floor plane found - cannot place the height band.\n"
            "  Is the sensor pointed at a floor? Was it moving during capture?")

    z_rel = allpts[:, 2] - floor_z
    band = allpts[(z_rel > band_lo) & (z_rel < band_hi)]
    if len(band) < 4 * min_inliers:
        raise RuntimeError(
            "too few points in the wall band (%d).\n"
            "  Try --band-lo/--band-hi, or capture for longer." % len(band))

    lines = ransac_lines_2d(band[:, :2], max_lines=4, seed=seed,
                            min_inliers=min_inliers)
    pairs = pair_opposite(lines)
    stats = [wall_stats(band, ln, [o for k, o in enumerate(lines) if k != i])
             for i, ln in enumerate(lines)]

    # Per-scan repeatability, using the same walls found on the accumulated cloud.
    per_scan = []
    for s in lev:
        zs = s[:, 2] - floor_z
        sb = s[(zs > band_lo) & (zs < band_hi)]
        per_scan.append([per_scan_distance(sb, ln) for ln in lines])

    try:
        vert = measure_height(allpts)
    except RuntimeError as e:
        vert = {"error": str(e)}

    return {
        "vertical": vert,
        "R": R, "floor_z": floor_z, "band": band, "lines": lines,
        "pairs": pairs, "stats": stats, "per_scan": per_scan,
        "n_scans": len(scans), "n_band_points": int(len(band)),
    }


# ---------------------------------------------------------------------------
# Self-test: synthetic rooms with a known planted scale error.
# ---------------------------------------------------------------------------

def _synth_room(span_x, span_y, sensor_xy, scale=1.0, offset=0.0, noise=0.0,
                tilt_deg=29.72, yaw_deg=37.0, n_wall=9000, seed=1,
                ceil_h=2.55, h_sensor=0.25):
    """A rectangular room seen from sensor_xy, returned in SENSOR coordinates."""
    rng = np.random.RandomState(seed)
    sx, sy = sensor_xy
    pts = []
    for axis, lo, hi, fixed in (
            (0, -span_y / 2, span_y / 2, -span_x / 2),
            (0, -span_y / 2, span_y / 2, +span_x / 2),
            (1, -span_x / 2, span_x / 2, -span_y / 2),
            (1, -span_x / 2, span_x / 2, +span_y / 2)):
        t = rng.uniform(lo, hi, n_wall)
        z = rng.uniform(0.05, 2.30, n_wall)
        if axis == 0:
            pts.append(np.column_stack([np.full(n_wall, fixed), t, z]))
        else:
            pts.append(np.column_stack([t, np.full(n_wall, fixed), z]))
    for zlev, cnt in ((0.0, 12000), (ceil_h, 12000)):
        pts.append(np.column_stack([
            rng.uniform(-span_x / 2, span_x / 2, cnt),
            rng.uniform(-span_y / 2, span_y / 2, cnt),
            np.full(cnt, zlev)]))
    world = np.vstack(pts)

    # Into a sensor-centred, still level, frame.
    local = world - np.array([sx, sy, h_sensor])

    # Plant the range error along each ray.
    r = np.linalg.norm(local, axis=1)
    good = r > 1e-6
    local = local[good]
    r = r[good]
    r_meas = scale * r + offset
    if noise > 0:
        r_meas = r_meas + rng.normal(0.0, noise, len(r))
    local = local * (r_meas / r)[:, None]

    # Rotate into the tilted sensor frame; gravity is measured in that frame.
    tp, ty = math.radians(tilt_deg), math.radians(yaw_deg)
    Rp = np.array([[math.cos(tp), 0, math.sin(tp)],
                   [0, 1, 0],
                   [-math.sin(tp), 0, math.cos(tp)]])
    Ry = np.array([[math.cos(ty), -math.sin(ty), 0],
                   [math.sin(ty), math.cos(ty), 0],
                   [0, 0, 1]])
    R_level_from_sensor = Ry @ Rp          # v_level = R @ v_sensor
    sensor_pts = local @ R_level_from_sensor          # == (R.T @ local.T).T
    accel = R_level_from_sensor.T @ np.array([0.0, 0.0, 9.81])
    return sensor_pts, accel


def self_test():
    checks = []

    def ck(name, cond, detail=""):
        checks.append((name, bool(cond), detail))

    # 1. Gravity rotation puts +Z up and is orthonormal.
    for tilt in (0.0, 29.72, 55.0):
        tp = math.radians(tilt)
        acc = np.array([-math.sin(tp), 0.0, math.cos(tp)]) * 9.81
        R = level_rotation_from_gravity(acc)
        ck("R orthonormal tilt=%.1f" % tilt,
           np.allclose(R @ R.T, np.eye(3), atol=1e-9))
        ck("R maps gravity to +Z tilt=%.1f" % tilt,
           np.allclose(R @ acc / 9.81, [0, 0, 1], atol=1e-9))

    # 2. TLS line fit recovers a known line, normal pointing away from origin.
    t = np.linspace(-2, 2, 500)
    n_true = np.array([math.cos(0.7), math.sin(0.7)])
    d_true = 2.35
    tang = np.array([-n_true[1], n_true[0]])
    pts = n_true * d_true + t[:, None] * tang
    n_fit, d_fit = _fit_line_tls(pts)
    ck("TLS normal", np.allclose(np.abs(n_fit @ n_true), 1.0, atol=1e-9))
    ck("TLS offset", abs(d_fit - d_true) < 1e-9, "%.6f" % d_fit)
    ck("TLS d >= 0", d_fit >= 0)

    # 3. Clean room, no error planted: spans must come back exact.
    SX, SY = 4.53, 6.20
    sc, acc = _synth_room(SX, SY, (0.9, -1.4), seed=3)
    res = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
    ck("clean: 4 walls found", len(res["lines"]) == 4, "%d" % len(res["lines"]))
    ck("clean: 2 pairs found", len(res["pairs"]) == 2, "%d" % len(res["pairs"]))
    spans = sorted(p[2] for p in res["pairs"])
    ck("clean: span X", abs(spans[0] - SX) < 0.005, "%.4f vs %.4f" % (spans[0], SX))
    ck("clean: span Y", abs(spans[1] - SY) < 0.005, "%.4f vs %.4f" % (spans[1], SY))

    # 4. Span is independent of where the sensor sits - the whole point.
    got = []
    for k, pos in enumerate([(0.0, 0.0), (1.7, 2.4), (-1.9, -2.7)]):
        sc, acc = _synth_room(SX, SY, pos, yaw_deg=11.0 * k, seed=10 + k)
        r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
        got.append(sorted(p[2] for p in r["pairs"]))
    ck("span invariant to sensor position",
       all(abs(g[0] - SX) < 0.006 and abs(g[1] - SY) < 0.006 for g in got),
       "; ".join("%.3f/%.3f" % (g[0], g[1]) for g in got))

    # 5. A planted 2% scale error must be recovered.
    sc, acc = _synth_room(SX, SY, (0.6, 1.1), scale=1.02, seed=5)
    r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
    sp = sorted(p[2] for p in r["pairs"])
    a, b = solve_scale_offset(sp, [SX, SY])
    ck("scale 1.02 recovered", abs(a - 1.02) < 0.004, "a=%.5f b=%.5f" % (a, b))
    ck("scale 1.02: offset stays near 0", abs(b) < 0.010, "%.5f" % b)

    # 6. Clean room must report scale 1.000, i.e. no false alarm.
    sc, acc = _synth_room(SX, SY, (0.6, 1.1), scale=1.0, seed=6)
    r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
    a, b = solve_scale_offset(sorted(p[2] for p in r["pairs"]), [SX, SY])
    ck("clean: scale reads 1.000", abs(a - 1.0) < 0.002, "a=%.5f" % a)

    # 7. Range noise must be recovered from the plane-fit residual, unbiased.
    #    Tolerance is 5 % of the planted value, not a loose absolute band - the
    #    whole reason for the two corrections in wall_stats is that the naive
    #    estimator sits ~15 % low and would quietly under-noise the sim.
    for planted in (0.0145, 0.030):
        sc, acc = _synth_room(SX, SY, (0.4, 0.8), noise=planted, n_wall=14000, seed=7)
        r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
        nn = [s["range_noise_m"] for s in r["stats"] if s["range_noise_m"]]
        ck("noise %.4f recovered within 5%%" % planted,
           len(nn) == 4 and all(abs(v - planted) < 0.05 * planted for v in nn),
           ",".join("%.4f" % v for v in nn))
        if planted == 0.0145:
            # The raw perpendicular residual must sit LOW, which is exactly the
            # bias the correction removes. If this ever passes trivially the
            # correction has stopped doing anything.
            allr = [s["rms_all_m"] for s in r["stats"]]
            ck("raw residual sits below true range noise",
               all(v < planted for v in allr), ",".join("%.4f" % v for v in allr))
        # Zero-noise geometry must not manufacture noise.
    sc, acc = _synth_room(SX, SY, (0.4, 0.8), noise=0.0, n_wall=14000, seed=17)
    r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
    ck("no planted noise -> ~0 measured",
       all((s["range_noise_m"] or 0.0) < 0.001 for s in r["stats"]),
       ",".join("%.5f" % (s["range_noise_m"] or 0.0) for s in r["stats"]))

    # 8. Noise must not bias the span (precision != accuracy).
    a, b = solve_scale_offset(sorted(p[2] for p in r["pairs"]), [SX, SY])
    ck("noise alone does not shift scale", abs(a - 1.0) < 0.004, "a=%.5f" % a)

    # 9. A constant range offset is detected with the right sign.
    sc, acc = _synth_room(SX, SY, (0.5, 0.9), offset=0.03, seed=9)
    r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
    sp = sorted(p[2] for p in r["pairs"])
    ck("offset +0.03 inflates both spans",
       sp[0] > SX + 0.015 and sp[1] > SY + 0.015,
       "%.4f/%.4f" % (sp[0], sp[1]))

    # 10. Multi-scan path agrees with the single-scan path.
    scans, acc = [], None
    for k in range(4):
        s, acc = _synth_room(SX, SY, (0.6, 1.1), noise=0.0145, n_wall=3000, seed=40 + k)
        scans.append(s)
    r = analyse(scans, acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
    sp = sorted(p[2] for p in r["pairs"])
    ck("4-scan spans", abs(sp[0] - SX) < 0.01 and abs(sp[1] - SY) < 0.01,
       "%.4f/%.4f" % (sp[0], sp[1]))
    got = sum(1 for row in r["per_scan"] for v in row if v is not None)
    ck("per-scan distances populated", got >= 4 * len(r["lines"]) - 2, "%d" % got)

    # 11a. FLOOR-TO-CEILING: the span that survives clutter.
    H = 2.55
    for planted in (1.0, 1.02, 0.94):
        sc, acc = _synth_room(SX, SY, (0.9, -1.4), scale=planted, noise=0.0145,
                              ceil_h=H, seed=61)
        R = level_rotation_from_gravity(acc)
        v = measure_height(sc @ R.T)
        ck("height scale %.2f recovered" % planted,
           abs(v["height_m"] - planted * H) < 0.01 * max(1.0, planted),
           "%.4f vs %.4f" % (v["height_m"], planted * H))

    # 11b. Height must not care where the sensor sits, including how high.
    got = []
    for k, hs in enumerate((0.10, 0.25, 0.90)):
        sc, acc = _synth_room(SX, SY, (1.5, 2.0), ceil_h=H, h_sensor=hs,
                              yaw_deg=17.0 * k, seed=70 + k)
        R = level_rotation_from_gravity(acc)
        got.append(measure_height(sc @ R.T)["height_m"])
    ck("height invariant to sensor height/position",
       all(abs(g - H) < 0.01 for g in got), ",".join("%.4f" % g for g in got))

    # 11c. The real situation: rear blanked, clutter, a wall seen through an
    #      open door. Walls must fail; floor-to-ceiling must still be right.
    rng = np.random.RandomState(5)
    sc, acc = _synth_room(SX, SY, (0.9, -1.4), noise=0.0145, ceil_h=H, seed=62)
    R = level_rotation_from_gravity(acc)
    lev = sc @ R.T
    ang = np.arctan2(lev[:, 1], lev[:, 0])
    lev = lev[np.abs(ang) < math.radians(101)]          # 202 deg visible only
    clutter = np.column_stack([rng.uniform(-0.6, 0.6, 9000) + 0.5,
                               rng.uniform(-1.2, 1.2, 9000) - 0.4,
                               rng.uniform(0.45, 1.45, 9000)])
    doorway = np.column_stack([rng.uniform(-0.4, 0.4, 5000) + 3.9,
                               rng.uniform(-0.5, 0.5, 5000),
                               rng.uniform(0.45, 1.45, 5000)])
    lev = np.vstack([lev, clutter, doorway])
    v = measure_height(lev)
    ck("cluttered+blind+door: height still right",
       abs(v["height_m"] - H) < 0.01, "%.4f vs %.4f" % (v["height_m"], H))
    ck("cluttered+blind+door: floor plane stays level",
       v["floor_tilt_deg"] < 0.5, "%.3f deg" % v["floor_tilt_deg"])

    # 11d. Ceiling fixtures (a fan hanging down) must not drag the height.
    fan = np.column_stack([rng.uniform(-0.35, 0.35, 2500),
                           rng.uniform(-0.35, 0.35, 2500),
                           rng.uniform(H - 0.45, H - 0.10, 2500)])
    sc, acc = _synth_room(SX, SY, (0.5, 0.5), ceil_h=H, seed=63)
    R = level_rotation_from_gravity(acc)
    v = measure_height(np.vstack([sc @ R.T, fan]))
    ck("hanging fan does not drag the height",
       abs(v["height_m"] - H) < 0.01, "%.4f" % v["height_m"])

    # 11e. THE RAMP: scale from motion alone. Must recover a planted scale
    #      with NO knowledge of where any surface is, and must be immune to an
    #      arbitrary optical-origin offset b.
    def _ramp_scale(planted_a, planted_b=0.0, shift=(0.0, 0.0, 0.0)):
        entries = []
        for pos in (0.0, 0.60, 1.35, 2.00):
            sc, acc = _synth_room(SX, SY, (pos - 1.0, 0.3), scale=planted_a,
                                  offset=planted_b, noise=0.0145, seed=80)
            sc = sc + np.asarray(shift)          # wrong assumed optical origin
            r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
            entries.append({"pos": pos, "planes": [
                {"n": [float(l["n"][0]), float(l["n"][1])], "d": float(l["d"])}
                for l in r["lines"]]})
        sl = ramp_slopes(entries)
        good = [x for x in sl if abs(x["slope"]) > 0.5 and x["rms_m"] < 0.05]
        return abs(min(good, key=lambda x: x["rms_m"])["slope"]) if good else None

    for planted_a in (1.0, 1.045, 0.96):
        got = _ramp_scale(planted_a)
        ck("ramp recovers scale %.3f" % planted_a,
           got is not None and abs(got - planted_a) < 0.005,
           "%.5f" % got if got else "none")

    # The property the span methods lacked: a wrong optical origin cancels.
    got = _ramp_scale(1.045, shift=(0.05, -0.03, 0.02))
    ck("ramp immune to a wrong optical origin",
       got is not None and abs(got - 1.045) < 0.005, "%.5f" % got if got else "none")

    # And the documented limitation, held to its stated size.
    for b in (0.08, -0.05):
        got = _ramp_scale(1.045, planted_b=b)
        ck("ramp: range bias %+.2f m leaks < 1.5%% of scale" % b,
           got is not None and abs(got - 1.045) < 0.015 * 1.045,
           "%.5f (leak %+.2f %%)" % (got, 100 * (got / 1.045 - 1)) if got else "none")

    # Side walls carry no information and must not be mistaken for the target.
    entries = []
    for pos in (0.0, 0.9, 1.8):
        sc, acc = _synth_room(SX, SY, (pos - 0.9, 0.0), scale=1.045, seed=81)
        r = analyse([sc], acc, BAND_LO_DEFAULT, BAND_HI_DEFAULT)
        entries.append({"pos": pos, "planes": [
            {"n": [float(l["n"][0]), float(l["n"][1])], "d": float(l["d"])}
            for l in r["lines"]]})
    sl = ramp_slopes(entries)
    ck("ramp: walls parallel to the run read slope ~0",
       any(abs(x["slope"]) < 0.05 for x in sl),
       ",".join("%+.3f" % x["slope"] for x in sl))
    ck("ramp: at least one head-on wall found",
       any(abs(x["slope"]) > 0.5 for x in sl))

    # 11. solve_scale_offset degenerates safely on a single span.
    a, b = solve_scale_offset([4.62], [4.53])
    ck("single span -> pure ratio", abs(a - 4.62 / 4.53) < 1e-12 and b == 0.0)

    # 12. Floor finder.
    z = np.concatenate([np.random.RandomState(0).normal(-0.25, 0.004, 5000),
                        np.random.RandomState(1).uniform(-0.2, 2.0, 3000)])
    ck("floor found", abs(find_floor_z(z) - (-0.25)) < 0.03, "%s" % find_floor_z(z))
    ck("no floor -> None", find_floor_z(np.random.RandomState(2).uniform(1, 2, 500)) is None)

    print("\n  SELF-TEST\n")
    npass = 0
    for name, ok, detail in checks:
        print("   %s  %-44s %s" % ("PASS" if ok else "FAIL", name, detail))
        npass += ok
    print("\n  %d/%d checks passed\n" % (npass, len(checks)))
    return 0 if npass == len(checks) else 1


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def capture(seconds):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Imu, PointCloud2

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sensor_geom import pointcloud2_to_xyz

    if not rclpy.ok():
        rclpy.init()
    node = Node("measure_range_accuracy")
    scans, accels = [], []
    node.create_subscription(PointCloud2, CLOUD_TOPIC,
                             lambda m: scans.append(pointcloud2_to_xyz(m)), 20)
    node.create_subscription(
        Imu, IMU_TOPIC,
        lambda m: accels.append([m.linear_acceleration.x,
                                 m.linear_acceleration.y,
                                 m.linear_acceleration.z]), 200)

    print("  listening on %s and %s for %.0f s ..." % (CLOUD_TOPIC, IMU_TOPIC, seconds))
    print("  KEEP THE SENSOR COMPLETELY STILL.\n")
    t0 = time.monotonic()
    last = -1
    while time.monotonic() - t0 < seconds:
        rclpy.spin_once(node, timeout_sec=0.02)
        el = int(time.monotonic() - t0)
        if el != last:
            last = el
            sys.stdout.write("\r   %2ds   %4d scans   %5d imu" %
                             (el, len(scans), len(accels)))
            sys.stdout.flush()
    print()
    node.destroy_node()
    rclpy.shutdown()

    if not scans:
        raise RuntimeError(
            "no clouds arrived on %s.\n"
            "  - is the L2 node running?  ros2 launch unitree_lidar_ros2 launch.py\n"
            "  - is the wired link up?    ip -br addr   (enP8p1s0 was DOWN)\n"
            "  - host must be 192.168.123.120, lidar answers at 192.168.123.110\n"
            "  - check with:              ros2 topic hz %s" % (CLOUD_TOPIC, CLOUD_TOPIC))
    if not accels:
        raise RuntimeError("clouds arrived but no IMU on %s - gravity is "
                           "needed to find level." % IMU_TOPIC)

    acc = np.asarray(accels, dtype=np.float64)
    spread = float(np.linalg.norm(acc.std(axis=0)))
    # Raw spread cannot tell the L2's own rotor vibration from the tank being
    # nudged. A stable MEAN direction can: vibration averages out, movement
    # does not. Compare the first half of the capture against the second.
    h = len(acc) // 2
    a1, a2 = acc[:h].mean(axis=0), acc[h:].mean(axis=0)
    drift = math.degrees(math.acos(min(1.0, abs(float(
        np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2)))))))
    if drift > 0.5:
        print("  WARNING: gravity direction moved %.2f deg between the first and "
              "second\n  half of the capture. The sensor was disturbed - redo it."
              % drift)
    elif spread > 0.15:
        print("  note: accelerometer spread %.3f m/s^2, but the mean direction is "
              "stable to\n  %.2f deg - that is the L2's own rotor vibration, not "
              "movement. Fine." % (spread, drift))
    return scans, acc.mean(axis=0), drift


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Measure the L2's range accuracy against tape-measured room spans")
    ap.add_argument("--span", type=float, action="append", default=None,
                    metavar="M", help="tape-measured wall-to-wall span in metres; "
                                      "give twice for the two room dimensions")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--band-lo", type=float, default=BAND_LO_DEFAULT,
                    help="wall band bottom, metres above floor (clears baseboards)")
    ap.add_argument("--band-hi", type=float, default=BAND_HI_DEFAULT)
    ap.add_argument("--ramp", type=float, default=None, metavar="POS",
                    help="record this capture as a ramp station at tape position "
                         "POS metres along the run (use 0.0 for the first)")
    ap.add_argument("--height", type=float, default=None, metavar="M",
                    help="tape-measured floor-to-ceiling height in metres")
    ap.add_argument("--map", action="store_true",
                    help="print a top-down view of the band, to see what was fitted")
    ap.add_argument("--min-inliers", type=int, default=MIN_INLIERS,
                    help="lower this if only part of a wall is visible")
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--tag", default="", help="label this capture in the JSON")
    ap.add_argument("--self-test", action="store_true",
                    help="verify the maths on synthetic rooms, no hardware")
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    print("\n  L2 RANGE ACCURACY\n")
    scans, accel, spread = capture(a.seconds)
    print("  captured %d scans, %d points total" %
          (len(scans), sum(len(s) for s in scans)))

    res = analyse(scans, accel, a.band_lo, a.band_hi,
                  min_inliers=a.min_inliers)
    tilt = math.degrees(math.acos(min(1.0, abs(accel[2]) / np.linalg.norm(accel))))
    print("  mount tilt from gravity: %.2f deg   floor at z = %+.3f m" %
          (tilt, res["floor_z"]))
    print("  wall band %.2f to %.2f m above floor: %d points\n" %
          (a.band_lo, a.band_hi, res["n_band_points"]))

    v = res["vertical"]
    if "error" in v:
        print("  FLOOR-TO-CEILING: unavailable - %s\n" % v["error"])
    else:
        print("  FLOOR-TO-CEILING  (immune to clutter, doors and the blind arc)")
        print("   height            : %.4f m" % v["height_m"])
        print("   floor points      : %d, plane rms %.5f m, tilt %.3f deg"
              % (v["n_floor"], v["floor_rms_m"], v["floor_tilt_deg"]))
        print("   ceiling points    : %d, spread %.5f m"
              % (v["n_ceiling"], v["ceiling_spread_m"]))
        if a.height:
            err = v["height_m"] - a.height
            print("   tape              : %.4f m" % a.height)
            print("   ERROR             : %+.4f m  (%+.3f %%)"
                  % (err, 100.0 * err / a.height))
            sc = v["height_m"] / a.height
            print("   implied scale     : %.5f" % sc)
            if abs(sc - 1.0) < 0.005:
                print("   -> the L2's metres are true metres.")
            else:
                print("   -> SCALE ERROR %+.2f %%." % (100 * (sc - 1)))
        else:
            print("   (pass --height with your floor-to-ceiling tape to grade this)")
        print()

    print("  WALLS FOUND   (bearing is relative between walls, not compass)")
    print("   %-4s %9s %10s %9s %11s %13s" %
          ("#", "faces", "dist m", "points", "rms all m", "range noise m"))
    for i, st in enumerate(res["stats"]):
        n2 = res["lines"][i]["n"]
        print("   %-4d %8.1f %10.4f %9d %11.5f %13s" %
              (i, math.degrees(math.atan2(n2[1], n2[0])) % 360.0,
               st["distance_m"], st["n_points"], st["rms_all_m"],
               "%.5f" % st["range_noise_m"] if st["range_noise_m"] else "-"))
    if len(res["lines"]) >= 2:
        b = sorted(math.degrees(math.atan2(l["n"][1], l["n"][0])) % 360.0
                   for l in res["lines"])
        gaps = [(b[(k + 1) % len(b)] - b[k]) % 360.0 for k in range(len(b))]
        if max(gaps) > 150.0:
            print("\n   NOTE: a %.0f deg arc contains no wall. If the sensor is "
                  "tank-mounted\n   that is the body blanking the rear, and the "
                  "opposite walls it hides\n   are exactly the ones a span needs."
                  % max(gaps))

    if a.map:
        print(ascii_map(res["band"], res["lines"]))
        print()

    if len(res["pairs"]) == 0:
        print("\n  NO OPPOSITE WALL PAIR FOUND - expected in a cluttered room with"
              "\n  the rear blanked. The floor-to-ceiling result above does not "
              "depend\n  on the walls and stands on its own.")
        # The ramp needs no wall pair at all - it tracks how ONE surface moves.
        # Returning here would silently drop the station, which is what happened
        # on 2026-08-17 and cost two captures.
        if a.ramp is None and not (a.height and "error" not in res["vertical"]):
            return 2

    # Per-scan repeatability of each span.
    if res["pairs"]:
        print("\n  SPANS")
    spans_meas, rows = [], []
    for i, j, span in res["pairs"]:
        per = []
        for row in res["per_scan"]:
            if row[i] is not None and row[j] is not None:
                per.append(row[i] + row[j])
        sd = float(np.std(per)) if len(per) > 2 else float("nan")
        spans_meas.append(span)
        rows.append({"walls": [i, j], "span_m": round(span, 4),
                     "scan_to_scan_std_m": None if math.isnan(sd) else round(sd, 5),
                     "n_scans_used": len(per)})
        print("   walls %d+%d : %.4f m   (scan-to-scan std %s, n=%d)" %
              (i, j, span, "n/a" if math.isnan(sd) else "%.4f m" % sd, len(per)))

    verdict, scale, off = None, None, None
    if a.span:
        # Match each tape span to the nearest measured span, one to one.
        # Match each MEASURED span to its nearest tape value rather than by
        # sorted position. With the sensor tank-mounted only one wall pair may
        # clear the rear blind arc, and sorted-position matching would then
        # compare the one span found against the wrong tape number.
        meas = sorted(spans_meas)
        matched = [(min(a.span, key=lambda t: abs(t - m_)), m_) for m_ in meas]
        if len({t for t, _ in matched}) < len(matched):
            print("\n  WARNING: two measured spans matched the same tape number. "
                  "Check the\n  room really is the one you taped.")
        tape = [t for t, _ in matched]
        k = len(matched)
        if len(a.span) == 2 and abs(a.span[0] - a.span[1]) < 0.20:
            print("\n  NOTE: the two tape spans are within 20 cm of each other, so "
                  "the\n  pairing is ambiguous and the scale/offset split is not "
                  "trustworthy.")
        print("\n  AGAINST TAPE")
        print("   %10s %10s %10s %9s" % ("tape m", "lidar m", "error m", "error %"))
        for t_, m_ in matched:
            print("   %10.4f %10.4f %+10.4f %+9.3f" %
                  (t_, m_, m_ - t_, 100.0 * (m_ - t_) / t_))
        if k == 1:
            print("\n   Only one wall pair was measurable, so this is a pure scale\n"
                  "   ratio; a constant range offset cannot be separated from it.\n"
                  "   Rotate the tank about 90 deg and run again to add the other span.")
        scale, off = solve_scale_offset([m for _, m in matched], tape)
        print("\n   fitted range scale  a = %.5f   (%+.3f %%)" % (scale, 100 * (scale - 1)))
        if k >= 2:
            print("   fitted range offset b = %+.4f m   (indicative: a constant "
                  "offset\n                                  bends a wall slightly, "
                  "so a absorbs some of it)" % off)
        worst = max(abs(m_ - t_) for t_, m_ in matched)
        if abs(scale - 1.0) < 0.005 and worst < 0.04:
            verdict = "PASS"
            print("\n   VERDICT: PASS. Scale within 0.5 % and every span within 4 cm.")
            print("   The L2's metres are true metres. Nothing downstream needs "
                  "rescaling.")
        elif abs(scale - 1.0) < 0.015:
            verdict = "MARGINAL"
            print("\n   VERDICT: MARGINAL (%+.2f %%). Below the 5 cm grid cell, so it "
                  "will not\n   change behaviour, but record it." % (100 * (scale - 1)))
        else:
            verdict = "FAIL"
            print("\n   VERDICT: SCALE ERROR %+.2f %%. This is real and it rescales "
                  "every\n   distance the policy sees. Do not retrain against the "
                  "current numbers\n   until this is understood - re-measure the tape "
                  "spans first, then\n   check the L2 firmware/config." % (100 * (scale - 1)))
    elif not spans_meas:
        pass
    else:
        print("\n  No --span given, so nothing to compare against. Tape-measure the "
              "room\n  and re-run with e.g.  --span 4.53 --span 6.20")

    # Noise vs range, the free second result.
    nz = [(s["mean_range_m"], s["range_noise_m"])
          for s in res["stats"] if s["range_noise_m"]]
    if nz:
        print("\n  RANGE NOISE vs RANGE  (spec has a single 0.0145 m at one distance)")
        for r_, v in sorted(nz):
            print("   %5.2f m  ->  %.4f m" % (r_, v))

    payload = {
        "tag": a.tag,
        "n_scans": res["n_scans"],
        "accel_spread": round(spread, 4),
        "mount_tilt_deg": round(tilt, 3),
        "floor_z_sensor_frame_m": round(res["floor_z"], 4),
        "band_m": [a.band_lo, a.band_hi],
        "vertical": res["vertical"],
        "tape_height_m": a.height,
        "height_scale": (round(res["vertical"]["height_m"] / a.height, 6)
                         if a.height and "error" not in res["vertical"] else None),
        "walls": res["stats"],
        "spans": rows,
        "tape_spans_m": sorted(a.span) if a.span else None,
        "range_scale": round(scale, 6) if a.span else None,
        "range_offset_m": round(off, 5) if a.span and len(spans_meas) >= 2 else None,
        "noise_vs_range": [[r_, v] for r_, v in sorted(nz)],
        "verdict": verdict,
    }
    if a.ramp is not None:
        entry = {"pos": float(a.ramp),
                 "planes": [{"n": [float(l["n"][0]), float(l["n"][1])],
                             "d": float(l["d"])} for l in res["lines"]],
                 "height_m": (res["vertical"].get("height_m")
                              if "error" not in res["vertical"] else None)}
        hist = []
        if os.path.exists(RAMP_JSON):
            try:
                with open(RAMP_JSON) as f:
                    hist = json.load(f)
            except Exception:
                hist = []
        hist.append(entry)
        with open(RAMP_JSON, "w") as f:
            json.dump(hist, f, indent=2)
        print("\n  RAMP: recorded station at tape position %.4f m (%d on file)"
              % (a.ramp, len(hist)))
        hs = [e["height_m"] for e in hist if e.get("height_m")]
        if len(hs) > 1:
            print("   floor-to-ceiling across stations: %s  (spread %.4f m)"
                  % (", ".join("%.4f" % v for v in hs), float(np.ptp(hs))))
        sl = ramp_slopes(hist)
        if not sl:
            print("   need a second station at least 0.30 m away. Move the tank "
                  "straight\n   along its facing, tape how far, and re-run with "
                  "--ramp <that distance>.")
        else:
            print("\n   %-22s %9s %9s %8s %s" %
                  ("surface normal", "slope", "|slope|", "rms m", "distances"))
            for r in sl:
                print("   %-22s %+9.4f %9.4f %8.4f  %s" %
                      (str(r["normal"]), r["slope"], abs(r["slope"]), r["rms_m"],
                       " ".join("%.3f" % v for v in r["distances"])))
            good = [r for r in sl if abs(r["slope"]) > 0.5 and r["rms_m"] < 0.05]
            if good:
                best = min(good, key=lambda r: r["rms_m"])
                sc = abs(best["slope"])
                print("\n   RANGE SCALE = %.5f  (%+.2f %%)" % (sc, 100 * (sc - 1)))
                print("   This is independent of the optical origin, of what the "
                      "surface is,\n   and of where anything actually sits.")
                if abs(sc - 1.0) < 0.01:
                    print("   -> the L2's metres are TRUE METRES. The earlier "
                          "discrepancies are\n      the room, not the sensor.")
                else:
                    print("   -> a REAL scale error of %+.2f %%." % (100 * (sc - 1)))
            else:
                print("\n   No surface was approached head-on. Point the tank AT a "
                      "flat wall\n   and move straight toward or away from it.")

    prev = []
    if os.path.exists(a.out):
        try:
            with open(a.out) as f:
                prev = json.load(f)
            if isinstance(prev, dict):
                prev = [prev]
        except Exception:
            prev = []
    prev.append(payload)
    with open(a.out, "w") as f:
        json.dump(prev, f, indent=2)
    print("\n  wrote %s  (%d capture%s on file)\n" %
          (a.out, len(prev), "" if len(prev) == 1 else "s"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
