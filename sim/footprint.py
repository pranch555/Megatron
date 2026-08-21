"""footprint.py - the tank is a RECTANGLE, not a disc.

The old sim modelled the robot as a circle of radius 0.18 m. Measurement says
the chassis is 0.3048 x 0.1905 m, so that circle is **1.89x wider than the tank
actually is** when driving straight:

    bounding circle   0.359 m across
    real width        0.1905 m

The circle is not merely conservative, it is wrong in a way that changes
behaviour. A 0.5 m doorway leaves 7 cm of modelled margin per side where reality
offers 15 cm, and a robot that believes it barely fits drives through a gap
differently from one that knows it does. CLAUDE.md's 458-trial doorway result
was earned against the pessimistic shape.

The radius itself was never the problem: the true bounding radius is 0.1797 m
against the sim's 0.18, right to 0.2%. **The error was always the shape.**

Everything here is batched torch over environments and evaluated at the robot's
ACTUAL HEADING, which matters: pivoting in place does sweep the full 0.1797 m
radius, so a rectangle is only safe if it rotates with the robot.

The world is the `(B, n, n)` truth occupancy grid that `sim_grid.py` already
uses, so this shares its geometry rather than inventing another one.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from . import tank_spec_sim as S


# Distance from a cell CENTRE to the furthest point inside that cell.
def cell_half_diagonal(res: float) -> float:
    return 0.5 * math.sqrt(2.0) * res


def box_sdf(dx: torch.Tensor, dy: torch.Tensor,
            half_len: float, half_wid: float) -> torch.Tensor:
    """Exact signed distance from a point to an axis-aligned rectangle.

    `dx`, `dy` are already in the rectangle's frame. Negative inside, positive
    outside, and outside it is the true Euclidean distance to the boundary -
    including around the corners, which is where a naive per-axis test is wrong.
    """
    qx = dx.abs() - half_len
    qy = dy.abs() - half_wid
    outside = torch.sqrt(qx.clamp(min=0.0) ** 2 + qy.clamp(min=0.0) ** 2)
    inside = torch.minimum(torch.maximum(qx, qy),
                           torch.zeros_like(qx))
    return outside + inside


def to_body_frame(px: torch.Tensor, py: torch.Tensor,
                  x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """World points into the robot's frame. Broadcasting: x/y/yaw are (B, 1)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    rx, ry = px - x, py - y
    return rx * c + ry * s, -rx * s + ry * c


class RectFootprint:
    """Rectangular footprint against an occupancy grid, batched over envs.

    `margin` is added to both half-extents for the COLLISION test only. It
    defaults to half a cell, because an occupied cell is a square and only its
    centre is known here: any point of that cell lies within `res/2` of the
    centre along each axis. Without it, a corner clip of up to half a cell would
    be missed. Clearance is reported without the margin, so the reward and the
    collision test do not silently disagree about the robot's size.
    """

    def __init__(self,
                 res: float = 0.05,
                 origin_x: float = 0.0,
                 origin_y: float = 0.0,
                 length: float = S.LENGTH_M,
                 width: float = S.WIDTH_M,
                 body_offset_x: float | None = None,
                 window_m: float = 0.60,
                 margin: float | None = None,
                 device: torch.device | str = "cpu"):
        self.res = float(res)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.half_len = 0.5 * float(length)
        self.half_wid = 0.5 * float(width)
        # WHERE THE CHASSIS SITS RELATIVE TO THE POINT THE TANK ROTATES ABOUT.
        # The dynamics rotate about (x, y), so (x, y) IS the centre of
        # rotation. A tracked vehicle turns about its PRESSURE centre, which
        # on this front-heavy tank is not the geometric middle of the box.
        # Positive means the chassis centre is FORWARD of the rotation point.
        # See S.BODY_OFFSET_X_M for the measurement and why it matters.
        self.body_offset_x = (S.BODY_OFFSET_X_M if body_offset_x is None
                              else float(body_offset_x))
        self.device = torch.device(device)
        self.margin = 0.5 * self.res if margin is None else float(margin)

        # Search window. It must cover the footprint plus the largest clearance
        # anyone asks about, or the minimum would be taken over a truncated set
        # and silently reported as "far".
        self.window_m = float(window_m)
        # The window must reach the furthest point of the rectangle FROM
        # (x, y), which the body offset pushes further out on one side.
        self.r_cells = int(math.ceil(
            (self.window_m + abs(self.body_offset_x)
             + math.hypot(self.half_len, self.half_wid))
            / self.res))

        k = 2 * self.r_cells + 1
        off = torch.arange(-self.r_cells, self.r_cells + 1,
                           dtype=torch.long, device=self.device)
        self.off_x = off.view(1, k, 1).expand(1, k, k).reshape(1, -1)
        self.off_y = off.view(1, 1, k).expand(1, k, k).reshape(1, -1)

    # ------------------------------------------------------------------ core

    def _window(self, occ: torch.Tensor, x: torch.Tensor, y: torch.Tensor):
        """Occupied-cell centres in a window around each robot.

        Returns (px, py, valid), each (B, K). `valid` marks cells that are both
        occupied and inside the grid.
        """
        b, n, _ = occ.shape
        ix = torch.floor((x - self.origin_x) / self.res).long().view(b, 1)
        iy = torch.floor((y - self.origin_y) / self.res).long().view(b, 1)

        cx = ix + self.off_x
        cy = iy + self.off_y
        inside = (cx >= 0) & (cx < n) & (cy >= 0) & (cy < n)

        cxc = cx.clamp(0, n - 1)
        cyc = cy.clamp(0, n - 1)
        flat = (cxc * n + cyc)
        occ_flat = occ.reshape(b, -1)
        hit = torch.gather(occ_flat, 1, flat) & inside

        px = self.origin_x + (cx.float() + 0.5) * self.res
        py = self.origin_y + (cy.float() + 0.5) * self.res
        return px, py, hit

    def signed_distance(self, occ: torch.Tensor,
                        x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor,
                        margin: float = 0.0) -> torch.Tensor:
        """Signed distance from the footprint to the nearest occupied cell.

        Negative means overlapping. Cells beyond the window are not considered,
        so the result saturates at roughly `window_m`; that is deliberate and
        the value is clamped so nothing downstream mistakes "nothing nearby"
        for a precise large number.
        """
        b = occ.shape[0]
        px, py, hit = self._window(occ, x.view(b), y.view(b))
        dx, dy = to_body_frame(px, py, x.view(b, 1), y.view(b, 1),
                               yaw.view(b, 1))
        dx = dx - self.body_offset_x          # into the RECTANGLE's frame
        d = box_sdf(dx, dy, self.half_len + margin, self.half_wid + margin)
        far = torch.full_like(d, self.window_m)
        d = torch.where(hit, d, far)
        return d.min(dim=1).values.clamp(max=self.window_m)

    # ------------------------------------------------------------- interface

    def collides(self, occ: torch.Tensor, x: torch.Tensor,
                 y: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """True where the inflated rectangle overlaps an occupied cell."""
        return self.signed_distance(occ, x, y, yaw, margin=self.margin) < 0.0

    def clearance(self, occ: torch.Tensor, x: torch.Tensor,
                  y: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Distance from the true rectangle to the nearest obstacle, >= 0."""
        return self.signed_distance(occ, x, y, yaw).clamp(min=0.0)

    def clearance_and_bearing(self, occ: torch.Tensor, x: torch.Tensor,
                              y: torch.Tensor, yaw: torch.Tensor,
                              bearing_from_x: float | None = None
                              ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(clearance >= 0, robot-frame bearing of the NEAREST obstacle).

        The bearing is what lets a reward term ask whether the thing being
        charged for is in a direction the sensor fan can actually observe
        (CLAUDE.md 12.3: you cannot learn to avoid a penalty you cannot see
        coming). With nothing in the window the bearing is 0 and the
        clearance saturates at the window, so the deficit is 0 and nothing
        downstream reads the bearing anyway.

        THE TWO ORIGINS ARE DIFFERENT ON PURPOSE, added 2026-08-20.

        The CLEARANCE is measured to the rectangle, because that is what
        collides. The BEARING must be measured from wherever the rays are
        cast, because the only question it answers is "could the fan have
        seen this". Those are 0.09 m apart on this tank, and at close range
        that is not a rounding error - measured, an obstacle 0.25 m away at
        60 deg from the chassis centre sits at 80.8 deg from the SENSOR, so
        a +/-75 deg fan gate flips. Every combination of 0.25-0.50 m and
        60-75 deg flips.

        `bearing_from_x` is the body-frame forward offset of the point to
        measure the bearing FROM, in the same frame as (x, y) - i.e. from
        the centre of rotation, which is what the dynamics spin about.
        Pass `sensor_fan.SENSOR_FORWARD_OFFSET_M` to ask the fan question.
        None keeps the rectangle centre, which is the right answer for any
        caller asking a geometric rather than a sensing question.
        """
        b = occ.shape[0]
        px, py, hit = self._window(occ, x.view(b), y.view(b))
        dx0, dy = to_body_frame(px, py, x.view(b, 1), y.view(b, 1),
                                yaw.view(b, 1))
        dx = dx0 - self.body_offset_x         # into the RECTANGLE's frame
        d = box_sdf(dx, dy, self.half_len, self.half_wid)
        far = torch.full_like(d, self.window_m)
        d = torch.where(hit, d, far)
        best = d.argmin(dim=1)
        rows = torch.arange(b, device=d.device)
        clr = d[rows, best].clamp(min=0.0, max=self.window_m)
        # bearing from the requested origin, NOT from the rectangle centre
        bx = self.body_offset_x if bearing_from_x is None else bearing_from_x
        bear = torch.atan2(dy[rows, best], (dx0 - bx)[rows, best])
        return clr, bear

    def max_height(self, hgt: torch.Tensor, x: torch.Tensor,
                   y: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Tallest thing currently UNDER the rectangle, 0 if nothing is.

        `hgt` is a (B, n, n) float height grid rather than a bool occupancy.
        Used for the low clutter the tank drives over: cables, socks, paper.
        Those never enter the solid set, so `collides` cannot see them, but
        they still drag, kick and stall the body - see TankTask.

        A cell counts as under the tank when its CENTRE is inside the true
        rectangle, which is the right test for something being run over
        rather than bumped into.
        """
        b = hgt.shape[0]
        n = hgt.shape[1]
        ix = torch.floor((x.view(b) - self.origin_x) / self.res).long().view(b, 1)
        iy = torch.floor((y.view(b) - self.origin_y) / self.res).long().view(b, 1)
        cx = ix + self.off_x
        cy = iy + self.off_y
        inside = (cx >= 0) & (cx < n) & (cy >= 0) & (cy < n)
        flat = (cx.clamp(0, n - 1) * n + cy.clamp(0, n - 1))
        h = torch.gather(hgt.reshape(b, -1), 1, flat)
        h = torch.where(inside, h, torch.zeros_like(h))

        px = self.origin_x + (cx.float() + 0.5) * self.res
        py = self.origin_y + (cy.float() + 0.5) * self.res
        dx, dy = to_body_frame(px, py, x.view(b, 1), y.view(b, 1),
                               yaw.view(b, 1))
        dx = dx - self.body_offset_x          # into the RECTANGLE's frame
        under = (dx.abs() <= self.half_len) & (dy.abs() <= self.half_wid)
        return torch.where(under, h, torch.zeros_like(h)).max(dim=1).values

    # --------------------------------------------------------------- corners

    def corners(self, x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor
                ) -> torch.Tensor:
        """(B, 4, 2) world-frame corners, for rendering and for tests."""
        b = x.shape[0]
        hl, hw = self.half_len, self.half_wid
        ox = self.body_offset_x
        local = torch.tensor([[ox + hl, hw], [ox + hl, -hw],
                              [ox - hl, -hw], [ox - hl, hw]],
                             dtype=torch.float32, device=x.device)
        c, s = torch.cos(yaw).view(b, 1), torch.sin(yaw).view(b, 1)
        lx = local[:, 0].view(1, 4)
        ly = local[:, 1].view(1, 4)
        wx = x.view(b, 1) + lx * c - ly * s
        wy = y.view(b, 1) + lx * s + ly * c
        return torch.stack([wx, wy], dim=-1)

    # ------------------------------------------------------------------ info

    def widest_gap_needed(self, heading_aligned: bool = True) -> float:
        """Narrowest straight gap the tank fits through, ignoring control.

        Aligned with the gap it needs its width; the disc model needed its
        whole diameter, which is the 1.89x this module exists to remove.
        """
        return 2.0 * (self.half_wid if heading_aligned
                      else math.hypot(self.half_len, self.half_wid))

    def __repr__(self) -> str:
        return (f"RectFootprint({2 * self.half_len:.4f} x "
                f"{2 * self.half_wid:.4f} m, margin {self.margin:.3f}, "
                f"body_offset_x {self.body_offset_x:+.4f} m, "
                f"swept radius {self.swept_radius():.4f} m, "
                f"window {self.window_m:.2f} m / {self.r_cells} cells)")

    def swept_radius(self) -> float:
        """Radius of the circle the tank sweeps when it pivots in place.

        This is the number the body offset actually changes, and it is the
        one that matters when the tank is wedged and has to turn its way
        out. With the chassis centred on the rotation point every corner is
        the same distance out; with an offset the trailing corner swings
        wider than any of them.
        """
        return math.hypot(abs(self.body_offset_x) + self.half_len,
                          self.half_wid)
