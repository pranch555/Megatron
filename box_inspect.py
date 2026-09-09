"""box_inspect.py - a box is a POSE and up to FIVE faces, and which of them the
tank can actually get to is computed, never assumed.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_box_inspect.py

WHAT THIS IS. The inventory mission (REALSENSE_PLAN.md section 11) has to
answer one question over and over: the camera has seen a box, so where should
the tank stand, in what order, to read the code that is on ONE of its sides?

This module answers it and does nothing else. It takes an oriented box, the
maps that already exist, and a description of the gimbal, and returns an
ORDERED list of face verdicts - each one either a place to drive to, or a
NAMED REASON why that face cannot be inspected. It touches no hardware, opens
no camera, and commands nothing.

WHAT IT IS NOT. It is not a detector: something else finds the box and hands
it over. It is not a driver: the mission turns a verdict into an ordinary
`goto` over `tank_api.CommandQueue`, the same path the browser console uses,
and the safety layer and the operator both outrank it. And it does NOT run on
the 50 Hz control thread - REALSENSE_PLAN.md section 0, and CLAUDE.md 21.4 for
what happens when something heavy does.

THE ONE IDEA THAT MAKES IT SIMPLE. The whole driving stack is 2-D and stays
2-D: world_map is a 5 cm grid over the 0.07-0.48 m band, the wavefront routes
in 2-D, the policy reads a 2-D ray fan. A box on a table is at 0.9 m and none
of those layers can represent it.

    the GOAL is always a 2-D floor point.       ordinary goto, nothing new.
    the HEIGHT is gimbal TILT.                  not the tank's problem at all.

So a box on the floor and a box on a bookcase are the same problem to
everything that drives, and they differ only in one angle. That is why height
costs nothing here.

WHY THE ORDERING IS FREE. `world_planner.build_route` floods a geodesic field
from its anchor over the whole map, and wavefront.py's own docstring argues
the case: "A* gives one path from one start, a wavefront gives the geodesic
distance from EVERY cell." Anchor it at the TANK and one flood gives the true
drive distance to all five candidate viewpoints at once, AND tells you which
are unreachable - an infinite distance is the answer to "can I get there".
One field, not five. Measured cost, CLAUDE.md 22.12: 22.5 ms for the field.

THE BIAS THIS MODULE REFUSES TO HIDE. A box fitted from one viewpoint is seen
from at most two sides, so its extent in the two UNOBSERVED directions is a
LOWER BOUND - the fit cannot know how far back the box goes. A standoff
computed off an undersized box is therefore TOO CLOSE, on the far side, in the
direction that matters. `fit_oriented_box` records which faces it actually
saw, `Face.observed` carries it, and an unobserved face's verdict comes back
`provisional=True` with its standoff pushed out by the residual uncertainty.
The mission must re-fix the box once it has driven somewhere that can see that
side. REALSENSE_PLAN.md 2.4 already requires the re-fix for odom drift; this
is a second, independent reason for it.

    > Two of this project's silent killers were a quantity that was a lower
    > bound being used as if it were a measurement. Say which one you have.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as _field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import wavefront as wf
import world_planner as wp
from world_map import WorldMap

# --------------------------------------------------------------------------
# constants, MIRRORED with their sources named
#
# These are deliberately not imported. `box_inspect` runs on the robot beside
# the planner, and `world_planner.py:43` sets the precedent: it retypes
# FOOTPRINT_RADIUS_M rather than depend on the sim package, because the
# deployment side must load without it. The cost of mirroring is that the two
# copies can drift, so `verify_fixlists.py` pins each pair - the same guard
# CLAUDE.md 21.9 uses for LOW_CHANNEL_ENABLED and 25.2 for STOP_DISTANCE_M.
# --------------------------------------------------------------------------

# tank_api.RuntimeConfig.stop_distance. Measured FROM THE SENSOR: safety.py
# case 5 strips the forward command inside it and keeps the pivot, and a pivot
# cannot change the distance to the thing in front of it (CLAUDE.md 22.12
# measured that deadlock at 14% driving and +0.022 m/s).
STOP_DISTANCE_M = 0.30

# tank_api.RuntimeConfig.arrival_radius. CLAUDE.md 11.1: 0.15 was unreachable
# on hardware, the tank plateaus near 0.155 m and then orbits.
ARRIVAL_RADIUS_M = 0.25

# sensor_fan.SENSOR_FORWARD_OFFSET_M - the LiDAR ahead of the ROTATION CENTRE.
# CLAUDE.md 14.9: this is 0.0575 and NOT the 0.09 tape figure, which is
# measured from the geometric centre. Both are true at once.
SENSOR_FORWARD_OFFSET_M = 0.0575

# sim/tank_spec_sim.SWEPT_RADIUS_M, derived there from the offset body box.
# What a pivot actually sweeps, 15.7% more than the bounding circle of a
# centred body (CLAUDE.md 14.9).
SWEPT_RADIUS_M = 0.2080

# cloud_map.VOXEL_M. The occlusion march quantises to this.
CLOUD_VOXEL_M = 0.04

# Clearance the standoff must leave over the stop distance, so the tank
# arrives and STOPS rather than arriving already inside the safety layer's
# forward veto. 0.05 is one half of a plan cell.
STANDOFF_MARGIN_M = 0.10

# A face whose supporting points spread less than this fraction of the face's
# own smaller dimension was seen edge-on, not seen. See the header.
OBSERVED_SPREAD_FRAC = 0.25

# Below this, the fitted rectangle is a plane rather than a box and the two
# unseen dimensions are UNKNOWN rather than small. A real box the tank is sent
# to inspect is centimetres thick at the very least.
MIN_BOX_EXTENT_M = 0.05

# How far to push an unobserved face's standoff out. The fit cannot bound the
# box's extent on a side it never saw, so this is the honest allowance until a
# re-fix from a viewpoint that CAN see it.
UNOBSERVED_INFLATE_M = 0.15


# --------------------------------------------------------------------------
# the specs a caller supplies, because none of them are known yet
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GimbalSpec:
    """What the camera on the gimbal can do.

    EVERY DEFAULT HERE IS A PLACEHOLDER and REALSENSE_PLAN.md decision 8 says
    so: the camera height and the tilt limits have not been measured, because
    no gimbal has been connected. They are the values 11.1's tilt table was
    computed at. Measure them at bench step 1 and pass the real ones.
    """

    camera_h_m: float = 0.35            # above the LEVELLED floor, z = 0
    # Looking DOWN is negative here, the OPPOSITE of gimbal.py, which is
    # down-positive. The negation is written once in gimbal.py's header and
    # pinned by verify_fixlists 30G.6, so these two cannot drift.
    #
    # tilt_min_deg was -25.0 until 2026-09-07. That came from REALSENSE_PLAN
    # 11.1's table, which asks for "-25 to +65" because it covers floor to
    # 1.5 m at this mission's standoffs - a MISSION requirement, not a
    # mechanical stop. The firmware allows 30 degrees down
    # (`gimbal_driver.FW_TILT_UP_MIN_DEG`), and once `measure_near_field.py`
    # showed the near floor is bounded by the frame rather than by the sensor,
    # those 5 degrees stopped being free to leave on the table: they move the
    # frame's bottom edge from 0.230 m to 0.185 m of the lens.
    tilt_min_deg: float = -30.0         # looking DOWN is negative
    tilt_max_deg: float = 65.0
    # Horizontal offset of the lens from the tank's rotation centre. It is
    # pan-dependent in reality (the lens swings about the pan axis), which is
    # a few cm and matters for COLOUR FUSION, not for choosing a standoff.
    # Left at 0.0 until measured; see REALSENSE_PLAN.md 16.2.
    camera_forward_m: float = 0.0

    def tilt_ok(self, tilt_deg: float) -> bool:
        return self.tilt_min_deg <= tilt_deg <= self.tilt_max_deg


@dataclass(frozen=True)
class CodeSpec:
    """The marker being read, and the range window that follows from it.

    `decode_max_m` is DERIVED, not typed: px_across = f_x * size / range, and
    a decoder wants `px_per_module` px per module over `modules` modules.
    REALSENSE_PLAN.md 10.3 has the derivation and the correction that the
    D455 focal length is 640 px and not the 1040 px an earlier table implied.

    Confirm f_x against the intrinsics the camera REPORTS at bench step 0.
    A spec sheet is not a measurement.
    """

    size_m: float = 0.10                # decided 2026-09-03, REALSENSE 16.5
    modules: int = 21                   # QR version 1
    px_per_module: float = 2.0          # the decoder's floor
    f_x_px: float = 640.0               # D455 RGB 1280 wide, ~90 deg HFOV
    # D455 minimum depth. MEASURED on the tank 2026-09-07 by
    # `measure_near_field.py`, replacing the 0.52 m spec figure this carried
    # from REALSENSE_PLAN 10.4. The table is beside colour_fusion.MIN_RANGE_M
    # and verify_fixlists check 29 pins the two equal. The spec was out by 37%.
    min_range_m: float = 0.35

    @property
    def decode_max_m(self) -> float:
        need_px = self.modules * self.px_per_module
        return self.f_x_px * self.size_m / need_px


@dataclass(frozen=True)
class InspectSpec:
    """Everything else the tour needs."""

    gimbal: GimbalSpec = _field(default_factory=GimbalSpec)
    code: CodeSpec = _field(default_factory=CodeSpec)
    # Distance from the SENSOR to the face at the standoff. The rotation
    # centre is placed further back than this; see `_standoff_centre`.
    standoff_m: float = STOP_DISTANCE_M + ARRIVAL_RADIUS_M + STANDOFF_MARGIN_M
    # Candidate approach directions for the TOP face, which has no outward
    # direction in the plane. The four lateral normals, cheapest wins.
    top_dirs: int = 4


# --------------------------------------------------------------------------
# the box
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OrientedBox:
    """A box in the LEVELLED odom frame - the one floor_plane.py fits every
    scan, floor at z = 0. Not raw odom (CLAUDE.md 19.4 defect 2 mixed the two
    and produced plausible garbage), not camera frame.

    YAW ONLY. The floor is levelled and boxes sit flat on things, so the two
    other rotations are zero by construction. Fitting all three from a partial
    view of two faces is unstable and produces a confidently tilted box.

    `extents` are (l, w, h): l along the box's local +x, which is `yaw`.
    """

    cx: float
    cy: float
    cz: float
    l: float
    w: float
    h: float
    yaw: float
    # Which lateral faces the fit actually SAW, by face name. An extent in a
    # direction not in here is a LOWER BOUND. See the module header.
    observed: Tuple[str, ...] = ()
    n_points: int = 0
    # True when the point set cannot support a box at all - one visible face
    # gives no depth, and the fit collapses to a plane. Every verdict from a
    # degenerate box is provisional.
    degenerate: bool = False

    def with_observed(self, names: Sequence[str]) -> "OrientedBox":
        """Override which sides count as observed.

        THE CALLER USUALLY KNOWS BETTER THAN THE FIT. A face clipped by the
        edge of the camera frustum, or by an occluder, leaves a cut edge in
        the points that is INDISTINGUISHABLE from a real box edge - the
        information that tells them apart is the camera's pose and field of
        view, which lives in the vision node and not in a point cloud. The
        fit's own guess is a floor, not an answer.
        """
        return OrientedBox(self.cx, self.cy, self.cz, self.l, self.w, self.h,
                           self.yaw, tuple(names), self.n_points,
                           self.degenerate)

    @property
    def centre(self) -> Tuple[float, float, float]:
        return (self.cx, self.cy, self.cz)

    @property
    def top_z(self) -> float:
        return self.cz + 0.5 * self.h

    @property
    def bottom_z(self) -> float:
        return self.cz - 0.5 * self.h


@dataclass(frozen=True)
class Face:
    """One face of the box. The BOTTOM is never constructed."""

    name: str                                   # +x -x +y -y top
    centre: Tuple[float, float, float]
    normal: Tuple[float, float, float]          # outward, unit
    width_m: float                              # the face's own dimensions
    height_m: float
    observed: bool

    @property
    def is_top(self) -> bool:
        return self.name == "top"

    def fits_code(self, code: CodeSpec) -> bool:
        """Can the marker physically be on this face at all."""
        return min(self.width_m, self.height_m) >= code.size_m


@dataclass
class FaceVerdict:
    """Inspectable, or a named reason why not. `reason` is empty iff ok."""

    face: Face
    ok: bool
    reason: str = ""
    standoff_xy: Optional[Tuple[float, float]] = None
    tilt_deg: Optional[float] = None
    slant_m: Optional[float] = None
    geodesic_m: float = float("inf")
    # True when the face's own extent was never observed, so this standoff is
    # computed off a lower bound and must be re-fixed on approach.
    provisional: bool = False

    def as_dict(self) -> Dict[str, Any]:
        """For the mission log. Every rejected face carries its reason, which
        is the most useful thing this module produces: 'top rejected, box top
        0.94 m above camera 0.35 m' is actionable and a bare UNREAD is not."""
        return {"face": self.face.name, "ok": self.ok, "reason": self.reason,
                "standoff": self.standoff_xy, "tilt_deg": self.tilt_deg,
                "slant_m": self.slant_m,
                "geodesic_m": (None if math.isinf(self.geodesic_m)
                               else self.geodesic_m),
                "provisional": self.provisional,
                "observed": self.face.observed}


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------

def _closeness_rect(pts: np.ndarray, n_ang: int = 180,
                    d0: float = 0.01, cap: int = 1500
                    ) -> Tuple[float, float, float, float, float]:
    """Yaw-only rectangle fit by the CLOSENESS criterion. Returns
    (cx, cy, l, w, yaw) with l >= w.

    NOT MINIMUM-AREA, and this was measured rather than assumed. A box scanned
    from one side gives an L of points, and the minimum-area rectangle of an L
    TILTS to hug it - the smallest rectangle around an L is not the box. Same
    boxes, same seeds, only the criterion changed:

        observation          min-area yaw error      closeness yaw error
        all 4 faces + top          0.1 to 0.3 deg           0.0 deg
        2 faces, no top           30.8 to 31.0              0.0
        2 faces, CLIPPED          50.6 to 50.8              0.0
        1 face only               89.7 to 89.9              0.0 to 2.0

    A 31 degree yaw error puts the face normal 31 degrees out, so the standoff
    lands somewhere the face is not pointing. Every partial view is a partial
    view, so that was the common case, not the corner case.

    Closeness rewards points lying ON the rectangle's boundary, which is what
    a surface scan is: at the true yaw every point sits on an edge, and the
    score is the sum of 1/distance-to-the-nearest-edge. `d0` floors that
    distance so a point exactly on an edge does not divide by zero and one
    lucky point cannot dominate the sum. (Zhang et al., efficient L-shape
    fitting - the same problem automotive LiDAR has with partially seen cars.)
    """
    p = np.asarray(pts, dtype=np.float64)[:, :2]
    if len(p) > cap:                    # 180 angles x 1500 points is ~1 ms
        p = p[np.linspace(0, len(p) - 1, cap).astype(np.int64)]
    if len(p) < 3:
        lo, hi = p.min(axis=0), p.max(axis=0)
        c = 0.5 * (lo + hi)
        return float(c[0]), float(c[1]), float(hi[0] - lo[0]),             float(hi[1] - lo[1]), 0.0

    best_th, best_sc = 0.0, -np.inf
    for k in range(n_ang):
        th = k * (0.5 * math.pi) / n_ang
        c, s = math.cos(th), math.sin(th)
        bx = p[:, 0] * c + p[:, 1] * s
        by = -p[:, 0] * s + p[:, 1] * c
        d1 = np.minimum(bx - bx.min(), bx.max() - bx)
        d2 = np.minimum(by - by.min(), by.max() - by)
        sc = float((1.0 / np.maximum(np.minimum(d1, d2), d0)).sum())
        if sc > best_sc:
            best_th, best_sc = th, sc

    th = best_th
    c, s = math.cos(th), math.sin(th)
    full = np.asarray(pts, dtype=np.float64)[:, :2]
    bx = full[:, 0] * c + full[:, 1] * s
    by = -full[:, 0] * s + full[:, 1] * c
    cxr, cyr = 0.5 * (bx.min() + bx.max()), 0.5 * (by.min() + by.max())
    cx = cxr * c - cyr * s
    cy = cxr * s + cyr * c
    a, b = float(bx.max() - bx.min()), float(by.max() - by.min())
    if a >= b:
        return float(cx), float(cy), a, b, th
    return float(cx), float(cy), b, a, th + 0.5 * math.pi


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fit_oriented_box(points: np.ndarray, *,
                     z_lo_pct: float = 1.0, z_hi_pct: float = 99.0,
                     face_tol_m: float = 0.03,
                     observed_spread_frac: float = OBSERVED_SPREAD_FRAC
                     ) -> Optional[OrientedBox]:
    """Fit a yaw-only oriented box to a cluster of LEVELLED odom points.

    Returns None for fewer than 8 points, which is not a box, it is noise.

    The z extent uses percentiles rather than min/max: one stray return under
    the table drags a min and nothing corrects it. The XY rectangle uses the
    closeness criterion, for the measured reason in `_closeness_rect`.

    WHAT `observed` MEANS, AND THE ONE THING IT CANNOT SEE. A face counts as
    observed when the points at that extreme form an extended feature - a
    patch (the face was looked at) or a full edge (a complete flank was seen,
    and a flank's far edge IS the far face's plane, so it pins it just as
    well). A face with no supporting points is a lower bound and is reported
    as such.

    It CANNOT tell a real box edge from a view CLIPPED by the edge of the
    frustum or by an occluder: both leave a straight line of points and the
    points do not know which they are. That information is the camera's pose
    and field of view, which lives in the vision node. Use `with_observed`
    to override, and treat the fit's guess as a floor rather than an answer.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 8:
        return None

    z_lo = float(np.percentile(p[:, 2], z_lo_pct))
    z_hi = float(np.percentile(p[:, 2], z_hi_pct))
    cz, h = 0.5 * (z_lo + z_hi), max(z_hi - z_lo, 1e-3)

    cx, cy, l, w, yaw = _closeness_rect(p)
    yaw = _wrap(yaw)

    ca, sa = math.cos(-yaw), math.sin(-yaw)
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    bx = dx * ca - dy * sa
    by = dx * sa + dy * ca
    bz = p[:, 2] - cz

    seen: List[str] = []
    for name, axis, half, cross, cross_dim in (
            ("+x", bx, 0.5 * l, by, w), ("-x", -bx, 0.5 * l, by, w),
            ("+y", by, 0.5 * w, bx, l), ("-y", -by, 0.5 * w, bx, l)):
        near = axis >= (half - face_tol_m)
        if int(near.sum()) < 4:
            continue
        spread_a = float(cross[near].max() - cross[near].min())
        spread_b = float(bz[near].max() - bz[near].min())
        # MAX, not min. A patch spreads both ways and an edge spreads one way,
        # and BOTH pin the plane. Requiring both was the first version and it
        # called a fully-seen flank unobserved.
        ref = max(min(cross_dim, h), 1e-6)
        if max(spread_a, spread_b) >= observed_spread_frac * ref:
            seen.append(name)

    # DEGENERATE: one visible face gives no depth at all and the rectangle
    # collapses onto that face's plane. Measured on a single-face scan of a
    # 0.50 x 0.30 box: the fit returns 0.310 x 0.014, i.e. a plane. Every
    # verdict from a box like that has to be provisional, because the two
    # unseen dimensions are not small, they are UNKNOWN.
    degenerate = (min(l, w) < MIN_BOX_EXTENT_M) or (len(seen) < 2)

    return OrientedBox(cx=cx, cy=cy, cz=cz, l=l, w=w, h=h, yaw=yaw,
                       observed=tuple(seen), n_points=int(len(p)),
                       degenerate=bool(degenerate))


def faces_of(box: OrientedBox) -> List[Face]:
    """The five candidate faces. The BOTTOM is never constructed - it is not
    a face that gets rejected, it is a face that does not exist, and building
    it only to reject it invites somebody to remove the rejection."""
    ca, sa = math.cos(box.yaw), math.sin(box.yaw)
    xh = (ca, sa, 0.0)
    yh = (-sa, ca, 0.0)
    c = np.array(box.centre, dtype=np.float64)

    out: List[Face] = []
    for name, hat, half, fw in (("+x", xh, 0.5 * box.l, box.w),
                                ("-x", tuple(-v for v in xh), 0.5 * box.l, box.w),
                                ("+y", yh, 0.5 * box.w, box.l),
                                ("-y", tuple(-v for v in yh), 0.5 * box.w, box.l)):
        n = np.array(hat, dtype=np.float64)
        out.append(Face(name=name, centre=tuple(c + n * half), normal=tuple(n),
                        width_m=fw, height_m=box.h,
                        observed=name in box.observed))
    out.append(Face(name="top", centre=(box.cx, box.cy, box.top_z),
                    normal=(0.0, 0.0, 1.0), width_m=box.l, height_m=box.w,
                    # the top is observed whenever anything looked down on it,
                    # which the z fit already required; treat it as observed.
                    observed=True))
    return out


# --------------------------------------------------------------------------
# geometry of a viewpoint
# --------------------------------------------------------------------------

def _standoff_centre(face_xy, dir_xy, standoff_sensor_m: float,
                     extra_m: float = 0.0) -> Tuple[float, float]:
    """Where the ROTATION CENTRE goes so the SENSOR is never nearer than
    `standoff_sensor_m` to the face.

    `goto` steers the rotation centre; the ray fan and the safety layer both
    measure from the sensor, 0.0575 m ahead of it (CLAUDE.md 14.9). The tank
    arrives on distance alone, so its heading there is arbitrary and the
    sensor can be anywhere on a circle of that radius about the centre. Push
    the centre out by the whole offset and the sensor lands in
    [standoff, standoff + 2*offset] whatever the heading - conservative in
    the direction that matters, and at most 11.5 cm of extra range, which a
    10 cm code does not notice (it decodes to 1.52 m).
    """
    d = standoff_sensor_m + SENSOR_FORWARD_OFFSET_M + extra_m
    return (float(face_xy[0] + dir_xy[0] * d),
            float(face_xy[1] + dir_xy[1] * d))


def _view_geometry(face: Face, standoff_xy, spec: InspectSpec
                   ) -> Tuple[float, float]:
    """(tilt_deg, slant_m) from the camera at `standoff_xy` to the face.

    The SLANT range is what the decoder gets, not the floor distance. A box
    1.5 m up viewed from 0.65 m away is 1.32 m of slant, so height eats
    decode margin even at a fixed standoff. That is why this returns both.
    """
    fx, fy, fz = face.centre
    dxy = math.hypot(fx - standoff_xy[0], fy - standoff_xy[1])
    dz = fz - spec.gimbal.camera_h_m
    return math.degrees(math.atan2(dz, dxy)), math.hypot(dxy, dz)


# --------------------------------------------------------------------------
# occlusion, in 3-D, against the cloud
# --------------------------------------------------------------------------

class CloudIndex:
    """Voxel-key membership over cloud_map's points, built once and reused.

    world_map cannot answer this: it is 2-D over the 0.07-0.48 m band, so it
    has no opinion about whether a table blocks the view of a box on top of
    it. cloud_map keeps every height from -0.60 to +4.00 m and its own header
    says why. This is the layer the mission reads.
    """

    def __init__(self, points: Optional[np.ndarray],
                 voxel_m: float = CLOUD_VOXEL_M):
        self.voxel_m = float(voxel_m)
        self._keys: set = set()
        if points is None:
            return
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
            return
        idx = np.floor(p / self.voxel_m).astype(np.int64)
        self._keys = set(map(tuple, idx.tolist()))

    def __len__(self) -> int:
        return len(self._keys)

    def blocked_between(self, a, b, *,
                        skip: Optional["_BoxMask"] = None,
                        stop_short_m: float = 0.06) -> bool:
        """True when a non-`skip` voxel sits on the open segment a -> b.

        `stop_short_m` keeps the box's own surface from occluding itself: the
        march ends just before the face. `skip` additionally excludes the
        box's own volume, because a box you can see IS made of voxels and a
        naive march would call every face occluded by its own front.
        """
        if not self._keys:
            return False
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = b - a
        dist = float(np.linalg.norm(d))
        if dist <= stop_short_m:
            return False
        n = max(2, int(math.ceil(dist / (0.5 * self.voxel_m))))
        t = np.linspace(0.0, 1.0 - stop_short_m / dist, n)
        pts = a[None, :] + t[:, None] * d[None, :]
        idx = np.floor(pts / self.voxel_m).astype(np.int64)
        for k in map(tuple, idx.tolist()):
            if k in self._keys:
                if skip is not None and skip.contains_key(k, self.voxel_m):
                    continue
                return True
        return False


class _BoxMask:
    """Is a voxel key inside the box (inflated a little)."""

    def __init__(self, box: OrientedBox, pad_m: float = 0.05):
        self.box, self.pad = box, float(pad_m)

    def contains_key(self, key, voxel_m: float) -> bool:
        p = (np.array(key, dtype=np.float64) + 0.5) * voxel_m
        ca, sa = math.cos(-self.box.yaw), math.sin(-self.box.yaw)
        dx, dy = p[0] - self.box.cx, p[1] - self.box.cy
        bx = dx * ca - dy * sa
        by = dx * sa + dy * ca
        bz = p[2] - self.box.cz
        return (abs(bx) <= 0.5 * self.box.l + self.pad and
                abs(by) <= 0.5 * self.box.w + self.pad and
                abs(bz) <= 0.5 * self.box.h + self.pad)


# --------------------------------------------------------------------------
# the tour
# --------------------------------------------------------------------------

def _judge(face: Face, box: OrientedBox, spec: InspectSpec,
           rf: Optional[wp.RouteField], cloud: CloudIndex,
           geofence) -> FaceVerdict:
    """The seven tests, cheapest and most informative first.

    Order matters for the REASON, not for the answer: a top face that the
    camera can never look down on should say so, rather than saying 'no free
    standoff' because the arithmetic happened to reach that test first.
    """
    g, code = spec.gimbal, spec.code

    if not face.fits_code(code):
        return FaceVerdict(face, False,
                           f"face is {min(face.width_m, face.height_m):.2f} m "
                           f"across, a {code.size_m:.2f} m code does not fit")

    if face.is_top and g.camera_h_m <= face.centre[2]:
        return FaceVerdict(face, False,
                           f"top at {face.centre[2]:.2f} m is above the camera "
                           f"at {g.camera_h_m:.2f} m, it cannot be looked down on")

    # candidate approach directions. A lateral face has exactly one - its own
    # outward normal. The TOP has none in the plane, so try the four lateral
    # normals and let the geodesic pick.
    if face.is_top:
        dirs = [(math.cos(box.yaw + i * 0.5 * math.pi),
                 math.sin(box.yaw + i * 0.5 * math.pi))
                for i in range(max(1, spec.top_dirs))]
    else:
        dirs = [(face.normal[0], face.normal[1])]

    provisional = (not face.observed) or box.degenerate
    extra = UNOBSERVED_INFLATE_M if provisional else 0.0
    best: Optional[FaceVerdict] = None
    reasons: List[str] = []

    for dxy in dirs:
        p = _standoff_centre(face.centre[:2], dxy, spec.standoff_m, extra)
        tilt, slant = _view_geometry(face, p, spec)

        if not g.tilt_ok(tilt):
            reasons.append(f"tilt {tilt:+.0f} deg outside "
                           f"[{g.tilt_min_deg:+.0f}, {g.tilt_max_deg:+.0f}]")
            continue
        if slant > code.decode_max_m:
            reasons.append(f"slant {slant:.2f} m past the "
                           f"{code.decode_max_m:.2f} m decode range")
            continue
        if slant < code.min_range_m:
            reasons.append(f"slant {slant:.2f} m inside the camera's "
                           f"{code.min_range_m:.2f} m minimum")
            continue
        if geofence is not None and getattr(geofence, "type", "none") != "none" \
                and not geofence.contains(p[0], p[1]):
            reasons.append("standoff is outside the geofence")
            continue

        geo = float("inf")
        if rf is not None:
            sp = rf.field.spec
            ix, iy = sp.world_to_cell(p[0], p[1])
            if not sp.in_bounds(ix, iy):
                reasons.append("standoff is off the mapped area")
                continue
            if rf.field.blocked[iy, ix]:
                reasons.append("standoff is inside an obstacle or too close "
                               "to one")
                continue
            geo = float(rf.dist[iy, ix])
            if not math.isfinite(geo):
                reasons.append("no route to the standoff")
                continue

        cam = (p[0] + spec.gimbal.camera_forward_m * dxy[0],
               p[1] + spec.gimbal.camera_forward_m * dxy[1],
               spec.gimbal.camera_h_m)
        if cloud.blocked_between(cam, face.centre, skip=_BoxMask(box)):
            reasons.append("something is in the way of the view")
            continue

        v = FaceVerdict(face, True, "", standoff_xy=p, tilt_deg=tilt,
                        slant_m=slant, geodesic_m=geo,
                        provisional=(not face.observed) or box.degenerate)
        if best is None or v.geodesic_m < best.geodesic_m:
            best = v

    if best is not None:
        return best
    return FaceVerdict(face, False, reasons[0] if reasons else "no viewpoint")


def plan_inspection(box: OrientedBox, world: WorldMap, tank_xy, *,
                    spec: Optional[InspectSpec] = None,
                    cloud_points: Optional[np.ndarray] = None,
                    geofence=None,
                    through_unknown: bool = True
                    ) -> Tuple[List[FaceVerdict], str]:
    """Order the faces the tank should try, nearest first by DRIVE distance.

    Returns (verdicts, note). Verdicts are ALL five faces: the inspectable
    ones first in tour order, then the rejected ones each carrying its reason.
    Nothing is dropped, because the rejections are the audit trail - see
    REALSENSE_PLAN.md 11.6.

    ONE geodesic flood answers reachability and ordering for every face at
    once. Anchor it at the TANK, not at the box: `rf.dist[cell]` is then the
    drive distance from that cell to where the tank is standing, which is
    exactly the tour cost, and an infinite entry is the unreachable test.
    """
    spec = spec or InspectSpec()
    cloud = CloudIndex(cloud_points)

    rf, why = wp.build_route(world, (float(tank_xy[0]), float(tank_xy[1])),
                             geofence=geofence,
                             through_unknown=through_unknown)
    note = "" if rf is not None else f"no geodesic field: {why}"

    judged = [_judge(f, box, spec, rf, cloud, geofence) for f in faces_of(box)]
    ok = sorted([v for v in judged if v.ok], key=lambda v: v.geodesic_m)
    bad = [v for v in judged if not v.ok]
    return ok + bad, note


def inspectable(verdicts: Sequence[FaceVerdict]) -> List[FaceVerdict]:
    """Just the tour, in order."""
    return [v for v in verdicts if v.ok]


def summarise(box: OrientedBox, verdicts: Sequence[FaceVerdict]) -> str:
    """One line per face, for the mission log and for a human.

    This is the record REALSENSE_PLAN.md 11.6 calls the most valuable thing
    the mission produces, and it is why every rejection carries a reason
    rather than a boolean.
    """
    lines = [f"box at ({box.cx:+.2f}, {box.cy:+.2f}, {box.cz:+.2f}) "
             f"{box.l:.2f} x {box.w:.2f} x {box.h:.2f} m, "
             f"yaw {math.degrees(box.yaw):+.0f} deg, "
             f"{len(box.observed)} of 4 sides observed "
             f"({', '.join(box.observed) or 'none'})"
             + ("   DEGENERATE FIT, depth unknown" if box.degenerate else "")]
    for i, v in enumerate(verdicts):
        if v.ok:
            lines.append(
                f"  {i + 1}. {v.face.name:>3}  drive {v.geodesic_m:5.2f} m to "
                f"({v.standoff_xy[0]:+.2f}, {v.standoff_xy[1]:+.2f}), "
                f"tilt {v.tilt_deg:+.0f} deg, slant {v.slant_m:.2f} m"
                + ("   PROVISIONAL, side never seen" if v.provisional else ""))
        else:
            lines.append(f"   -  {v.face.name:>3}  REJECTED: {v.reason}")
    return "\n".join(lines)


__all__ = ["OrientedBox", "Face", "FaceVerdict", "GimbalSpec", "CodeSpec",
           "InspectSpec", "CloudIndex", "fit_oriented_box", "faces_of",
           "plan_inspection", "inspectable", "summarise",
           "MIN_BOX_EXTENT_M", "UNOBSERVED_INFLATE_M",
           "STOP_DISTANCE_M", "ARRIVAL_RADIUS_M", "SENSOR_FORWARD_OFFSET_M",
           "SWEPT_RADIUS_M", "CLOUD_VOXEL_M"]
