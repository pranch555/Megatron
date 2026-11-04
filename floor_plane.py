"""floor_plane.py - measure where the floor is, every scan, from the cloud.

WHY THIS EXISTS

The sensing band is 0.07 to 0.48 m above the floor. That is 41 cm tall, and
its position depends entirely on knowing where the floor is. Until now that
came from a hand-typed `--floor-z` whose default was 0.0 and whose correct
value is about -0.25, plus a tilt calibration file that was measured once and
had drifted 3 to 4 degrees by the time it mattered.

Both errors have the same shape: they move the band relative to the world, and
the window has no margin to spare. A 4 degree residual tilt displaces a point
3 m away by 21 cm, which is half of the band. Obstacles walk out of it, and
the tank drives into things it reports as clear.

The numbers above were written against the 28 cm band the lid gave before
2026-09-08, when it was raised 0.35 -> 0.48 to follow the tank's own taped
0.4318 m height. A 41 cm window is more forgiving of tilt than a 28 cm one,
so this module is if anything less load-bearing than it was - but only for
the DISPLACEMENT half. The floor HEIGHT half is unchanged: the band's floor
is still 0.07 m, and getting the floor wrong still moves both edges together.

The fix is to stop asserting where the floor is and start measuring it. The
floor is the largest flat surface the LiDAR sees by an enormous margin, and
the mount is tilted 32 degrees DOWN specifically so the tank sees plenty of it
close by. That tilt is a deliberate design choice and is not going to change,
so this module is built to exploit it rather than complain about it.

FITTING A PLANE, NOT A HEIGHT

A scalar floor height corrects an offset and leaves the tilt. A PLANE corrects
both at once, which matters because tilt error is the part that grows with
range. Height above the floor becomes the point's distance from the fitted
plane rather than its z minus a constant.

WHY CLUTTER DOES NOT BREAK IT

This is the property the whole approach rests on:

    an object lying on the floor can only ever push a return UP.
    Nothing puts a return BELOW the floor.

The error is one-sided, so the right estimator is a MINIMUM, not a mean or a
mode. The cloud is binned into 0.25 m patches and only the lowest return in
each patch is offered to the fit. A box sitting in a patch hides that patch's
floor sample, but it cannot forge a lower one, so heavy clutter thins the
sample set without biasing it. RANSAC then throws away whatever patches were
fully covered.

A dense histogram over all points, which is what measure_floor.py does for a
one-shot calibration, does NOT have this property: pile enough boxes into the
scene and the densest layer stops being the floor.

WHAT WILL STILL BREAK IT

Honest list, none of them silent:
  - a genuine drop-off (a stair down, a balcony edge) inside the fit radius
    pulls the minimum below the real floor. RANSAC rejects it as an outlier
    while the floor is still the bigger population, which is the usual case.
  - total floor occlusion, the tank boxed in on all sides at zero range. Then
    there are too few inliers, the fit is REFUSED, and the previous plane is
    held. The mount is rigid, so holding is safe.
  - a large flat surface at a different height that outvotes the floor, for
    example a mattress on the ground covering most of the near field. Rare,
    and `confidence()` drops, which is loggable.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

FIT_RADIUS_M = 3.0        # only the near field; far returns are grazing and noisy
PATCH_M = 0.25            # XY bin for the per-patch minimum
MIN_PATCHES = 12          # below this the scene is too occluded to trust
RANSAC_ITERS = 40
RANSAC_TOL_M = 0.04       # measured floor RMS is 0.023 m, so this is ~2 sigma
MAX_TILT_DEG = 12.0       # a "floor" more slanted than this is not the floor
SMOOTH = 0.85             # EMA on the plane; the mount is rigid, so smooth hard

# MIRROR GHOSTS, measured 2026-08-19 facing a glossy drawer: 3162 points per
# scan, 59% of the cloud, returned from BELOW the floor. A specular surface
# books the bounced path length along the original ray, and with the 32 deg
# downward mount that lands under the real floor. This violates the axiom the
# whole fit rests on ("nothing puts a return below the floor"), and the
# per-patch MINIMUM selects exactly those ghosts. Two defenses, both built on
# the fact that mirrors only ever create support BELOW the true floor:
#   1. once a plane is held, candidates more than GHOST_REJECT_M under it are
#      physically impossible and are discarded before the fit. The mount is
#      rigid, so the real floor cannot drop 8 cm between scans.
#   2. the SENSOR-HEIGHT ANCHOR. The mount is rigid: the floor is always
#      LIDAR_HEIGHT_M below the sensor, and FAST-LIO's registered cloud and
#      its odometry z drift TOGETHER, so "sensor z minus 0.249 m" tracks the
#      true floor through any SLAM drift. Candidate planes outside a +-0.20 m
#      window around that height are rejected outright, whatever their
#      support. This is what kills both failure directions at once: ghost
#      layers sit too low, and the CEILING - a real plane with real support
#      2.8 m too high, which a naive "prefer the highest strong plane" rule
#      promptly locked onto in the first live test of this armor - sits far
#      too high. Within the window, near-best-support ties still prefer the
#      higher plane, because inside the window only mirrors lie below.
# If the held plane is ever wrong enough that everything gets rejected, the
# fit refuses; after REACQUIRE_AFTER consecutive refusals it lets the plane
# go and re-acquires from scratch, so a bad hold cannot last forever.
GHOST_REJECT_M = 0.08     # 2x RANSAC_TOL below the held plane is not floor
NEAR_BEST = 0.8           # "near-best support" for the in-window preference
REACQUIRE_AFTER = 100     # consecutive refusals (~8 s at 12 Hz) before reset
LIDAR_HEIGHT_M = 0.259    # the Mid-360's optical centre above the floor, measured 0.258-0.264
# THE ANCHOR READS /Odometry z, WHICH IS THE IMU, not the LiDAR: 4.0 cm above it through FAST-LIO's
# stock extrinsic and this mount, measured 0.301-0.302 m on three drives. The L2 had one number.
ODOM_HEIGHT_M = 0.30
ANCHOR_WINDOW_M = 0.20    # how far a floor candidate may sit from the anchor


class FloorPlane:
    """Rolling estimate of the floor plane, in the levelled sensor frame.

    Usage per scan, after the level rotation has been applied to the cloud:

        floor.update(points_levelled, robot_xy)
        h = floor.height_above(points_levelled)      # metres above the floor
        band = (h >= 0.07) & (h <= 0.48)
    """

    def __init__(self, fit_radius_m: float = FIT_RADIUS_M,
                 patch_m: float = PATCH_M, smooth: float = SMOOTH):
        self.fit_radius = float(fit_radius_m)
        self.patch = float(patch_m)
        self.smooth = float(smooth)
        # plane as z = a*x + b*y + c, held in the levelled frame
        self.a = 0.0
        self.b = 0.0
        self.c: Optional[float] = None      # None until the first good fit
        self.n_inliers = 0
        self.n_patches = 0
        self.updates = 0
        self.refusals = 0
        self.n_ghost_rejected = 0     # candidates discarded as mirror ghosts
        self.reacquisitions = 0
        self._consec_refusals = 0

    # -- fitting ------------------------------------------------------------

    def _lowest_per_patch(self, pts: np.ndarray, robot_xy) -> np.ndarray:
        """One sample per 0.25 m patch: the LOWEST return in it.

        This is the step that makes clutter harmless. Anything standing on the
        floor raises the returns in its patch; it cannot lower them.
        """
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        dx = pts[:, 0] - rx
        dy = pts[:, 1] - ry
        near = (dx * dx + dy * dy) <= self.fit_radius ** 2
        p = pts[near]
        if len(p) < MIN_PATCHES:
            return np.empty((0, 3), dtype=np.float32)

        gx = np.floor(p[:, 0] / self.patch).astype(np.int64)
        gy = np.floor(p[:, 1] / self.patch).astype(np.int64)
        gx -= gx.min()
        gy -= gy.min()
        key = gx * (gy.max() + 1) + gy

        order = np.lexsort((p[:, 2], key))          # by patch, then by height
        p = p[order]
        key = key[order]
        first = np.ones(len(key), dtype=bool)
        first[1:] = key[1:] != key[:-1]             # lowest point of each patch
        return p[first]

    def update(self, pts: np.ndarray, robot_xy,
               sensor_z: Optional[float] = None) -> bool:
        """Refit from one scan. True if the estimate was updated.

        `pts` is (N, 3) in the LEVELLED sensor frame, i.e. after the tilt
        calibration rotation. `sensor_z` is the LEVELLED odometry height of
        the sensor for this scan; passing it arms the sensor-height anchor,
        which is what protects the fit from mirror ghosts below and the
        ceiling above. Returns False and holds the previous plane when the
        scene is too occluded to fit, which is the safe direction.
        """
        pts = np.asarray(pts, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
            return self._refuse()

        cand = self._lowest_per_patch(pts, robot_xy)
        self.n_ghost_rejected = 0
        if self.c is not None and len(cand):
            # Defense 1: nothing real is this far under the held plane.
            pred = self.a * cand[:, 0] + self.b * cand[:, 1] + self.c
            keep = cand[:, 2] >= pred - GHOST_REJECT_M
            self.n_ghost_rejected = int((~keep).sum())
            cand = cand[keep]
        self.n_patches = len(cand)
        if len(cand) < MIN_PATCHES:
            return self._refuse()

        anchor = None if sensor_z is None else float(sensor_z) - ODOM_HEIGHT_M
        best = self._ransac(cand, robot_xy, anchor)
        if best is None:
            return self._refuse()
        self._consec_refusals = 0
        a, b, c, inl = best
        self.n_inliers = int(inl.sum())

        if self.c is None:
            self.a, self.b, self.c = a, b, c
        else:
            s = self.smooth
            self.a = s * self.a + (1 - s) * a
            self.b = s * self.b + (1 - s) * b
            self.c = s * self.c + (1 - s) * c
        self.updates += 1
        return True

    def _refuse(self) -> bool:
        """Hold the previous plane; let it go if holding stops working."""
        self.refusals += 1
        self._consec_refusals += 1
        if self._consec_refusals >= REACQUIRE_AFTER and self.c is not None:
            # A held plane that rejects everything for this long is not
            # cautious any more, it is stuck. Re-acquire from scratch; the
            # highest-plane preference protects the re-acquisition too.
            self.a = self.b = 0.0
            self.c = None
            self.reacquisitions += 1
            self._consec_refusals = 0
        return False

    def _ransac(self, cand: np.ndarray, robot_xy=(0.0, 0.0),
                anchor: Optional[float] = None):
        """Robust plane through the per-patch minima. Rejects covered patches.

        `anchor` is where the floor MUST be (sensor z minus the rigid mount
        height); planes further than ANCHOR_WINDOW_M from it at the robot's
        position are not the floor, whatever their support.
        """
        n = len(cand)
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        rng = np.random.default_rng(0)
        planes = []                                   # (cnt, a, b, c)
        tan_max = math.tan(math.radians(MAX_TILT_DEG))
        for _ in range(RANSAC_ITERS):
            i = rng.choice(n, size=3, replace=False)
            p0, p1, p2 = cand[i]
            nrm = np.cross(p1 - p0, p2 - p0)
            if abs(nrm[2]) < 1e-6:
                continue
            a = -nrm[0] / nrm[2]
            b = -nrm[1] / nrm[2]
            if math.hypot(a, b) > tan_max:
                continue                              # too slanted to be floor
            c = p0[2] - a * p0[0] - b * p0[1]
            if anchor is not None and                     abs((a * rx + b * ry + c) - anchor) > ANCHOR_WINDOW_M:
                continue                              # not at floor height
            resid = np.abs(cand[:, 2] - (a * cand[:, 0] + b * cand[:, 1] + c))
            cnt = int((resid <= RANSAC_TOL_M).sum())
            if cnt:
                planes.append((cnt, a, b, c))
        if not planes:
            return None
        top = max(pl[0] for pl in planes)
        if top < MIN_PATCHES:
            return None
        # Within the anchor window, near-best ties prefer the higher plane:
        # there, only mirror ghosts lie below the truth. Without an anchor
        # this stays a tie-break among near-equals, never a promotion of a
        # distant plane (the ceiling lesson).
        pool = [pl for pl in planes if pl[0] >= NEAR_BEST * top]
        _, a, b, c = max(pool, key=lambda pl: pl[3] + pl[1] * rx + pl[2] * ry)
        resid = np.abs(cand[:, 2] - (a * cand[:, 0] + b * cand[:, 1] + c))
        best_inl = resid <= RANSAC_TOL_M
        if int(best_inl.sum()) < MIN_PATCHES:
            return None
        # least squares refit on the inliers, which is what sets the accuracy
        q = cand[best_inl]
        A = np.stack([q[:, 0], q[:, 1], np.ones(len(q))], axis=1)
        try:
            coef, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
        except np.linalg.LinAlgError:
            return None
        a, b, c = (float(v) for v in coef)
        if math.hypot(a, b) > tan_max:
            return None
        return a, b, c, best_inl

    # -- use ----------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.c is not None

    def height_above(self, pts: np.ndarray) -> np.ndarray:
        """Height of each point above the fitted floor, in metres."""
        if self.c is None:
            raise RuntimeError("no floor fit yet; call update() first")
        p = np.asarray(pts, dtype=np.float32)
        return p[:, 2] - (self.a * p[:, 0] + self.b * p[:, 1] + self.c)

    def floor_z_at(self, x: float, y: float) -> float:
        if self.c is None:
            raise RuntimeError("no floor fit yet")
        return self.a * x + self.b * y + self.c

    def residual_tilt_deg(self) -> float:
        """How far the fitted floor is off level. Should be near zero once the
        level calibration is right; a growing value means the mount moved."""
        if self.c is None:
            return float("nan")
        return math.degrees(math.atan(math.hypot(self.a, self.b)))

    def confidence(self) -> float:
        """Inlier patches as a fraction of the patches offered. Log this."""
        if self.n_patches == 0:
            return 0.0
        return self.n_inliers / self.n_patches

    def __repr__(self) -> str:
        if self.c is None:
            return "FloorPlane(no fit yet)"
        return (f"FloorPlane(z0={self.c:+.3f} m, tilt={self.residual_tilt_deg():.2f} deg, "
                f"{self.n_inliers}/{self.n_patches} patches, "
                f"{self.updates} updates, {self.refusals} refused)")


__all__ = ["FloorPlane", "FIT_RADIUS_M", "PATCH_M", "MIN_PATCHES"]
