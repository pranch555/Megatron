"""cloud_map.py - the LiDAR's own map: every point it has ever returned,
voxelised, accumulated, and streamed to the console as an append-only delta.

WHAT THIS IS AND WHAT IT IS NOT.

    world_map.WorldMap      2-D, 5 cm, three states, the 0.07-0.35 m BAND
                            only. It is what the wavefront routes on and it
                            is the tank's opinion about where it may drive.
    ray_extractor_v2        2-D, rolling, forgets in seconds. What the policy
                            reads.
    CloudMap (this file)    3-D, every height, remembers everything. It is
                            not an opinion about anything and NOTHING STEERS
                            ON IT. It exists so a human can see the room the
                            way rviz shows it.

The two grids above deliberately throw away 90% of the cloud - the floor, the
ceiling, the top of every table, the whole of a person above knee height -
because the policy has no use for it and the band is what it was trained on.
That discarded majority is exactly what makes a room legible to a person, so
this keeps it, and keeps it separately, where it cannot leak into the sensing
path. `CloudMap.add()` is called with the same cloud the grid gets and its
output goes to one place: the browser.

WHY VOXELS AND NOT POINTS. The L2 returns about 20 000 points per scan at
10 Hz. Ten seconds of that is 2 million points, most of them the same
centimetre of the same wall measured again. Quantising to a voxel and keeping
each voxel once turns an unbounded stream into a bounded surface: a 6 x 5 m
room at 4 cm settles at roughly 100 000 voxels and then stops growing, because
the room stops having new surface in it.

WHY A HIT THRESHOLD. A single return can be a dust mote, a reflection off a
glossy floor (measure_glossy.py), or the far edge of a moving person. Requiring
`MIN_HITS` independent scans to agree before a voxel is published costs one
tenth of a second of latency and removes the speckle that would otherwise
accumulate forever, because nothing here ever decays. It is the same argument
as `OCCUPIED_AT` in the occupancy grid, at a tenth of the strength, because
this map is for looking at rather than for driving on.

WHY AN APPEND-ONLY DELTA. The other two layers are re-encoded and re-sent
whole every frame (webserver.py says so, and at a few kB that is right). A
point cloud is one to two orders of magnitude bigger and it is MONOTONIC: a
published voxel is never unpublished. So each client tracks how many voxels it
has, and gets the ones it does not have. That is the whole protocol, and it
means a phone that joins an hour into a session pays for the room once instead
of every 500 ms forever.

THE CURSOR IS (EPOCH, COUNT), NOT COUNT. Clearing the map resets the count to
zero, and a client whose cursor said 5000 would then be told "you are ahead of
me" - which is recoverable - but a map that re-grew past 5000 before the next
frame would silently splice two different rooms together, which is not. The
epoch makes that unrepresentable rather than unlikely.

AND IT DOES NOT RUN ON THE CONTROL THREAD. Folding a 20 000-point scan in
costs 2 to 3 ms vectorised - and cost 7.3 ms before it was, which is a third of
a 20 ms control period. The single worst driving fault this project has
measured was a planner spending 100 ms per call on the control thread while
the motor board sat latched on its last command (CLAUDE.md 21.4, and 22.12 for
the fix). A layer that exists to be LOOKED AT does not get to spend any of that
budget. So `submit()` copies the array, wakes a daemon thread and returns,
`add()` does the work over there, and control_node_v3's `tms` table measures
the `cloudm` stage - which is the copy, and nothing else.

AND THE OPERATOR CAN CUT REGIONS OUT OF IT. An open door lets the LiDAR see
half the hallway, and that half is noise on a picture of the room. `cut()`
takes a convex volume as half-space planes - which is what a rectangle dragged
on the console's 3-D view produces - deletes the voxels inside it and KEEPS
deleting them, because the door is still open and a one-off deletion would be
undone by the next scan. See the note beside MAX_CUTS.

Cuts change the PICTURE and nothing else. Nothing steers on this map, so a cut
cannot make the tank drive into anything; the tool for restricting where it may
drive is the geofence in tank_api.py, which is a different thing in a different
file on purpose.

`delta()` is called from the web server's own writer threads. The lock between
all three is this module's problem.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

# 4 cm. Finer than the 5 cm occupancy grid on purpose: this layer exists to be
# LOOKED AT, and the thing a person reads off a point cloud is shape. Halving
# it quadruples the voxel count for a room, so it is a real cost, not a knob to
# turn idly - see `--cloud-voxel`.
VOXEL_M = 0.04

# The levelled odom frame has the floor at z = 0 (floor_plane.py fits it every
# scan). Below the floor is either noise or a hole; above 4 m is somebody
# else's ceiling. Both ends are clamps against a bad floor fit turning one
# scan into a stripe of voxels a hundred metres tall.
Z_MIN_M = -0.60
Z_MAX_M = 4.00

# Range from the ROBOT, not from the sensor: this is a sanity clamp, not a
# sensor model, and the 5.75 cm difference between the two origins is far
# below anything it is defending against. The L2's useful range is about 10 m
# indoors and the returns past that are mostly noise and glass.
MAX_RANGE_M = 12.0

# Scans that must agree before a voxel is published. See the header.
MIN_HITS = 2

# A hard ceiling on memory, not a tuning value. 400 000 voxels is about 4.8 MB
# of index arrays plus the python set, and it is four times what a room this
# size settles at. Reaching it means something is wrong - a drifting estimator
# smearing the room, or a floor fit that has come loose - so it is reported
# rather than silently forgotten.
MAX_VOXELS = 400_000

# Voxels per wire frame. At 2 Hz and 6 bytes each this caps the cloud layer at
# about 144 kB/s while a fresh room is filling in, and it self-throttles: a
# truncated frame leaves the client's cursor behind the total, so the next tick
# sends the rest. Steady state in a mapped room is a few hundred voxels a
# frame, i.e. nothing.
MAX_PER_FRAME = 24_000

# -- CUTS ------------------------------------------------------------------
#
# The operator can delete a region of the cloud from the console: an open door
# lets the LiDAR see half the hallway and that half is noise on the picture.
#
# A CUT IS A VOLUME, NOT A LIST OF DELETED POINTS, and that distinction is the
# whole design. Deleting points once would be undone by the very next scan,
# because the door is still open and the LiDAR still sees through it. So a cut
# is stored, applied to the voxels already published AND to every scan that
# arrives afterwards, and it stays in force until the operator lifts it.
#
# The shape is a CONVEX VOLUME given as half-space planes: a voxel is inside
# when `a*x + b*y + c*z + d <= 0` holds for EVERY plane. That is what a
# rectangle dragged on the console's 3-D view produces (four side planes plus
# a near plane through the eye), and it is also general enough to express a
# box, a slab or a wedge without a second code path.
#
# THE PLANES ARE EVALUATED AT VOXEL CENTRES, in both places - the rebuild of
# what is already published and the filter on incoming scans. If those two
# disagreed by so much as half a voxel, a cut would keep a rim of points alive
# along its own boundary and look like a cut that "nearly" worked.
MAX_CUTS = 16
MAX_PLANES = 12

# Cursor packing. rev = epoch * EPOCH_STRIDE + n_sent, so a stale cursor from
# before a clear can never be mistaken for a valid one. Both halves stay whole
# inside a float64, which is what JSON gives us.
EPOCH_STRIDE = 1 << 32

# Voxel indices travel as int16 triples. At VOXEL_M that is +/- 1310 m, which
# is not a limit anything here will meet; the assert exists so that if someone
# sets --cloud-voxel 0.001 the failure is a refusal rather than a wrapped
# coordinate drawing a wall in the wrong county.
_I16_MIN, _I16_MAX = -32768, 32767

# Key packing for the dedupe set: (ix, iy, iz) -> one int64. 21 bits each,
# offset to unsigned, which covers +/- 1 048 576 voxels per axis - four
# thousand times the int16 wire range, so the wire is always the binding
# constraint and this can never be the thing that overflows first.
_KEY_OFF = 1 << 20
_KEY_BITS = 21


def parse_planes(raw: Any) -> np.ndarray:
    """A client's plane list -> (k, 4) float64, or ValueError saying why.

    Refusal is the point. A malformed plane set does not draw wrongly, it
    DELETES wrongly, and there is no undo that brings a point back - lifting a
    cut only lets the LiDAR fill the space in again. So every failure mode
    that can be named here is named here rather than reaching numpy as a NaN.
    """
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"planes are not numbers: {exc}") from None
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("planes must be a list of [a, b, c, d]")
    if not (1 <= arr.shape[0] <= MAX_PLANES):
        raise ValueError(f"a cut needs 1 to {MAX_PLANES} planes, got {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise ValueError("a plane has a non-finite coefficient")
    norms = np.linalg.norm(arr[:, :3], axis=1)
    if (norms < 1e-9).any():
        # A zero normal is not a plane. Left alone it is either "everything"
        # or "nothing" depending on the sign of d, which is the difference
        # between a no-op and deleting the room.
        raise ValueError("a plane has a zero normal")
    # Normalised, so `d` is a distance in metres and two clients that sent the
    # same plane at different scales store the same numbers.
    return arr / norms[:, None]


def _inside(planes: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """(n,) bool: which points satisfy EVERY half-space of one cut."""
    if xyz.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    d = xyz @ planes[:, :3].T + planes[:, 3]
    return np.all(d <= 0.0, axis=1)



# The worker's mailbox holds ONE scan. A display map that is a scan behind is
# indistinguishable from one that is not; a control loop that is a scan behind
# is 80 ms of a policy not deciding. So a scan arriving while the previous one
# is still being folded in REPLACES it and the drop is counted, rather than
# queueing and letting a slow host build an unbounded backlog of stale room.
_MAILBOX = 1


class CloudMap:
    """Accumulating 3-D voxel map of every LiDAR return, for display only.

    Two ways in, and the difference matters:

        submit()   hand a scan to the BACKGROUND WORKER and return. This is
                   what the 50 Hz control loop calls, and it costs a copy.
        add()      fold a scan in on the calling thread. Tests, offline
                   replay, and the worker itself.

    THE CONTROL THREAD MUST NOT DO THIS WORK. Measured on a 20 000-point
    synthetic room scan, `add()` costs 2 to 3 ms once vectorised and cost 7.3 ms
    before that - against a 20 ms loop period, on a robot whose single worst
    driving fault to date was a planner taking 100 ms on the control thread
    while the board sat latched on its last command (CLAUDE.md 21.4, 22.12).
    A display feature has no business spending any of that budget, so it does
    not: `submit()` copies the array and wakes a daemon thread, and that copy
    is the whole of the loop's bill.

    Thread-safe throughout: `add()`/`clear()` mutate under the lock, `delta()`
    and `stats()` read under it.
    """

    def __init__(self, res: float = VOXEL_M, *,
                 z_min: float = Z_MIN_M, z_max: float = Z_MAX_M,
                 max_range_m: float = MAX_RANGE_M,
                 min_hits: int = MIN_HITS,
                 max_voxels: int = MAX_VOXELS,
                 max_keys: Optional[int] = None):
        if not (res > 0.0):
            raise ValueError("res must be positive")
        # The wire is int16 voxel indices, so a resolution fine enough to
        # overflow it has to be refused HERE, where the number is still
        # readable, rather than 40 m from the dock where it wraps.
        if res * _I16_MAX < 40.0:
            raise ValueError(
                f"res {res} m gives only +/-{res * _I16_MAX:.1f} m of int16 "
                "wire range; use a coarser voxel")
        self.res = float(res)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.max_range_m = float(max_range_m)
        self.min_hits = max(1, int(min_hits))
        self.max_voxels = int(max_voxels)
        # Every voxel ever SEEN is tracked, published or not, because that is
        # what the hit threshold counts against. Unpublished singletons are
        # speckle and a room generates a bounded amount of it, but "bounded"
        # is not "small" on a bad floor fit, so this has its own ceiling.
        self.max_keys = int(max_keys if max_keys is not None
                            else 3 * self.max_voxels)

        self._lock = threading.Lock()
        self.epoch = 0
        # Published voxels, in publish order. THE ORDER IS THE PROTOCOL: a
        # client's cursor is an index into this array, so nothing may ever be
        # reordered or removed from it without bumping the epoch.
        self._vox = np.zeros((4096, 3), dtype=np.int32)
        self._n = 0
        # Every key ever seen, SORTED, with its hit count alongside. Sorted so
        # membership is a searchsorted rather than 20 000 python dict lookups;
        # parallel arrays rather than a dict for the same reason.
        self._keys = np.zeros(0, dtype=np.int64)
        self._hits = np.zeros(0, dtype=np.uint8)
        self.dropped = 0                # voxels refused because a cap was hit
        # Operator cuts, oldest first. Each is (k, 4) normalised planes plus
        # the bookkeeping the console shows: how many voxels it removed when
        # it landed, and the box that spanned them.
        self._cuts: list = []
        self.cut_removed = 0            # voxels deleted by cuts, ever
        self.scans = 0
        self.scans_dropped = 0          # scans the worker was too busy for
        self.points_seen = 0

        self._mail: Optional[Tuple[np.ndarray, Optional[Tuple[float, float]]]] = None
        self._mail_lock = threading.Lock()
        self._wake = threading.Event()
        self._closing = False
        self._worker: Optional[threading.Thread] = None

    # -- the control loop's half --------------------------------------------

    def submit(self, points: np.ndarray, robot_xy=None) -> bool:
        """Queue a scan for the worker. Never blocks, never raises.

        Returns True if it was queued, False if it replaced an unprocessed
        scan (counted as `scans_dropped`) or if there was nothing to queue.

        THE COPY IS DELIBERATE. `take_cloud()` hands the same array to the
        occupancy grid a line later; nothing downstream mutates it today, and
        relying on that across a thread boundary is a race waiting for someone
        to add an in-place normalisation. 20 000 points is 240 kB and about
        50 us, against the 2-3 ms it buys back.
        """
        if points is None:
            return False
        try:
            p = np.array(points, dtype=np.float32, copy=True)
        except (TypeError, ValueError):
            return False
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
            return False
        xy = None if robot_xy is None else (float(robot_xy[0]), float(robot_xy[1]))
        self._ensure_worker()
        replaced = False
        with self._mail_lock:
            replaced = self._mail is not None
            self._mail = (p, xy)
        if replaced:
            with self._lock:
                self.scans_dropped += 1
        self._wake.set()
        return not replaced

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        with self._mail_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._closing = False
            self._worker = threading.Thread(target=self._run, name="cloud_map",
                                            daemon=True)
            self._worker.start()

    def _run(self) -> None:
        while not self._closing:
            if not self._wake.wait(0.25):
                continue
            self._wake.clear()
            while True:
                with self._mail_lock:
                    job, self._mail = self._mail, None
                if job is None:
                    break
                try:
                    self.add(job[0], job[1])
                except Exception:                       # noqa: BLE001
                    # A display layer must never take the process with it.
                    # The counters below still move, so a stuck cloud is
                    # visible as `scans` not advancing rather than as silence.
                    pass

    def close(self, timeout: float = 1.0) -> None:
        """Stop the worker. Idempotent; safe to call from a `finally`."""
        self._closing = True
        self._wake.set()
        w = self._worker
        if w is not None and w.is_alive():
            w.join(timeout)
        self._worker = None

    def drain(self, timeout: float = 2.0) -> None:
        """Block until the mailbox is empty. FOR TESTS, not for the loop."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._mail_lock:
                empty = self._mail is None
            if empty:
                return
            time.sleep(0.002)

    # -- the work itself -----------------------------------------------------

    def add(self, points: np.ndarray, robot_xy=None) -> int:
        """Fold one cloud in. Returns the number of voxels newly PUBLISHED.

        `points` is (N, 3) odom-frame XYZ with the floor at z = 0 - the exact
        array `OccupancyGridV2.update` is given, unfiltered. This keeps the
        heights that one throws away, which is the entire point of it.

        Fully vectorised on purpose. The obvious version - a python loop over
        the scan's unique keys against a set - is correct and costs 7.3 ms per
        scan, which is a third of a control period. Nothing here is per-point
        python.
        """
        if points is None:
            return 0
        p = np.asarray(points, dtype=np.float32)
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
            return 0

        z = p[:, 2]
        keep = (z >= self.z_min) & (z <= self.z_max)
        if robot_xy is not None:
            dx = p[:, 0] - float(robot_xy[0])
            dy = p[:, 1] - float(robot_xy[1])
            keep &= (dx * dx + dy * dy) <= (self.max_range_m ** 2)
        n_kept = int(keep.sum())
        if n_kept == 0:
            with self._lock:
                self.scans += 1
            return 0

        idx = np.floor(p[keep] * (1.0 / self.res)).astype(np.int64)
        # Anything the wire cannot express is dropped here rather than
        # wrapping into a wall somewhere impossible.
        ok = np.all((idx >= _I16_MIN) & (idx <= _I16_MAX), axis=1)
        if not ok.all():
            idx = idx[ok]
        if idx.shape[0] == 0:
            with self._lock:
                self.scans += 1
            return 0

        # np.unique collapses the scan's own repeats - a wall a metre away is
        # hit by dozens of beams landing in one voxel - before anything else
        # touches them. 20 000 points become 2 000 to 8 000 keys.
        uk = np.unique(_pack(idx))

        with self._lock:
            self.scans += 1
            self.points_seen += n_kept
            # THE CUTS BITE HERE, before anything is counted as seen. A cut
            # region must not accumulate hits either, or lifting the cut would
            # republish a wall of voxels that the operator watched vanish and
            # never watched come back. Evaluated at voxel CENTRES, which is
            # the same geometry `_apply_cut` uses on what is already
            # published - see the note beside MAX_CUTS.
            if self._cuts:
                uk = uk[~self._cut_mask(uk)]
                if uk.size == 0:
                    return 0
            keys, hits = self._keys, self._hits
            pos = np.searchsorted(keys, uk)
            if keys.size:
                known = (pos < keys.size) & (keys[np.minimum(pos, keys.size - 1)] == uk)
            else:
                known = np.zeros(uk.shape, dtype=bool)

            promoted = []
            if known.any():
                kp = pos[known]
                was = hits[kp]
                # Saturating, so a wall hit ten thousand times cannot wrap
                # back through the promotion threshold.
                hits[kp] = np.minimum(was.astype(np.int16) + 1, 255).astype(np.uint8)
                promoted.append(uk[known][was == (self.min_hits - 1)])

            new = ~known
            if new.any():
                nk = uk[new]
                room_keys = self.max_keys - keys.size
                if room_keys <= 0:
                    nk = nk[:0]
                elif nk.size > room_keys:
                    nk = nk[:room_keys]
                if nk.size:
                    npos = np.searchsorted(keys, nk)
                    self._keys = np.insert(keys, npos, nk)
                    self._hits = np.insert(hits, npos,
                                           np.ones(nk.size, dtype=np.uint8))
                    if self.min_hits <= 1:
                        promoted.append(nk)

            fresh = (np.concatenate(promoted) if len(promoted) > 1
                     else (promoted[0] if promoted else None))
            if fresh is None or fresh.size == 0:
                return 0

            room = self.max_voxels - self._n
            if room <= 0:
                self.dropped += int(fresh.size)
                return 0
            if fresh.size > room:
                self.dropped += int(fresh.size - room)
                fresh = fresh[:room]
            self._append(_unpack(fresh))
            return int(fresh.size)

    def _append(self, rows: np.ndarray) -> None:
        """Caller holds the lock."""
        need = self._n + rows.shape[0]
        if need > self._vox.shape[0]:
            cap = self._vox.shape[0]
            while cap < need:
                cap *= 2
            grown = np.zeros((cap, 3), dtype=np.int32)
            grown[:self._n] = self._vox[:self._n]
            self._vox = grown
        self._vox[self._n:need] = rows
        self._n = need

    def clear(self) -> None:
        """Forget everything and invalidate every client's cursor."""
        with self._mail_lock:
            self._mail = None
        with self._lock:
            self.epoch += 1
            self._vox = np.zeros((4096, 3), dtype=np.int32)
            self._n = 0
            self._keys = np.zeros(0, dtype=np.int64)
            self._hits = np.zeros(0, dtype=np.uint8)
            self.dropped = 0
            self.scans = 0
            self.scans_dropped = 0
            self.points_seen = 0

    # -- cuts ----------------------------------------------------------------
    #
    # `clear()` above deliberately does NOT drop the cuts. An operator who
    # cropped the open doorway away wants it cropped in the next room build
    # too; `clear_cuts()` is the separate button for changing their mind.

    def _key_centres(self, keys: np.ndarray) -> np.ndarray:
        return (_unpack(keys).astype(np.float64) + 0.5) * self.res

    def _vox_centres(self) -> np.ndarray:
        """Caller holds the lock."""
        return (self._vox[:self._n].astype(np.float64) + 0.5) * self.res

    def _cut_mask(self, keys: np.ndarray) -> np.ndarray:
        """(n,) bool: packed keys falling inside ANY active cut."""
        if not self._cuts or keys.size == 0:
            return np.zeros(keys.shape, dtype=bool)
        c = self._key_centres(keys)
        out = np.zeros(keys.shape, dtype=bool)
        for cut in self._cuts:
            out |= _inside(cut["planes"], c)
        return out

    def _box_of(self, pts: np.ndarray):
        """The metre box spanning some voxel centres, grown to their corners."""
        if pts.shape[0] == 0:
            return None
        h = 0.5 * self.res
        lo, hi = pts.min(axis=0) - h, pts.max(axis=0) + h
        return [float(lo[0]), float(lo[1]), float(lo[2]),
                float(hi[0]), float(hi[1]), float(hi[2])]

    def _cuts_json_locked(self):
        return [{"removed": int(c["removed"]), "box": c["box"],
                 "planes": [[float(v) for v in row] for row in c["planes"]]}
                for c in self._cuts]

    def cuts(self):
        with self._lock:
            return self._cuts_json_locked()

    def cut(self, planes: Any, *, preview: bool = False) -> Dict[str, Any]:
        """Delete a convex region, and keep deleting it as new scans arrive.

        `planes` is a list of [a, b, c, d]; a voxel is inside when every one
        of them satisfies `a*x + b*y + c*z + d <= 0`. Raises ValueError on
        anything malformed - see `parse_planes` for why refusing loudly
        matters more here than in most places.

        `preview=True` counts and measures without changing anything, which is
        what the console asks for first: a frustum dragged at the wrong angle
        can span the whole room, and a number in front of the operator is the
        only guard against that which does not depend on them being careful.

        THE EPOCH IS BUMPED ON EVERY COMMITTED CHANGE, even one that removed
        no voxels. It costs a full re-send of the cloud, which is a couple of
        seconds of refill at MAP_HZ, and it buys the guarantee that every
        connected console - not just the one that pressed the button - is
        holding the current cut list. Operator actions are rare and manual;
        the consistency is worth more than the bandwidth.
        """
        pl = parse_planes(planes)
        with self._lock:
            if not preview and len(self._cuts) >= MAX_CUTS:
                raise ValueError(f"already at the {MAX_CUTS}-cut limit; "
                                 "undo or clear one first")
            centres = self._vox_centres()
            kill = _inside(pl, centres)
            n = int(kill.sum())
            box = self._box_of(centres[kill])
            if preview:
                return {"preview": True, "removed": n, "total": int(self._n),
                        "box": box, "cuts": self._cuts_json_locked()}
            self._cuts.append({"planes": pl, "removed": n, "box": box})
            self._drop_locked(kill, pl)
            self.cut_removed += n
            self.epoch += 1
            return {"preview": False, "removed": n, "total": int(self._n),
                    "box": box, "cuts": self._cuts_json_locked()}

    def _drop_locked(self, kill: np.ndarray, planes: np.ndarray) -> None:
        """Remove the published voxels in `kill`, and forget their keys.

        The keys go too, so that lifting the cut later lets the region fill in
        from scratch rather than being permanently held down by hit counts
        that are already past the promotion threshold and can therefore never
        promote again. That failure would present as a cut that cannot be
        undone, with nothing in the code saying so.
        """
        if kill.any():
            keep = self._vox[:self._n][~kill]
            cap = max(4096, keep.shape[0])
            grown = np.zeros((cap, 3), dtype=np.int32)
            grown[:keep.shape[0]] = keep
            self._vox = grown
            self._n = int(keep.shape[0])
        if self._keys.size:
            kk = _inside(planes, self._key_centres(self._keys))
            if kk.any():
                self._keys = self._keys[~kk]
                self._hits = self._hits[~kk]

    def undo_cut(self) -> Dict[str, Any]:
        """Lift the most recent cut.

        IT DOES NOT PUT THE POINTS BACK - nothing here could, they were
        deleted. What it does is stop the region being filtered, so the LiDAR
        refills it if and when it looks there again. The console says exactly
        that, because an "undo" that quietly means something weaker is worse
        than no undo at all.
        """
        with self._lock:
            if not self._cuts:
                raise ValueError("there are no cuts to undo")
            gone = self._cuts.pop()
            self.epoch += 1
            return {"lifted": 1, "removed_was": int(gone["removed"]),
                    "total": int(self._n), "cuts": self._cuts_json_locked()}

    def clear_cuts(self) -> Dict[str, Any]:
        """Lift every cut. Same caveat as `undo_cut`: nothing comes back."""
        with self._lock:
            n = len(self._cuts)
            if n == 0:
                raise ValueError("there are no cuts to clear")
            self._cuts = []
            self.epoch += 1
            return {"lifted": n, "total": int(self._n), "cuts": []}

    # -- the web server's half ----------------------------------------------

    @property
    def count(self) -> int:
        return self._n

    def rev(self, n_sent: Optional[int] = None) -> int:
        """The cursor value for `n_sent` voxels of the CURRENT epoch."""
        n = self._n if n_sent is None else int(n_sent)
        return self.epoch * EPOCH_STRIDE + n

    def delta(self, cursor: int = 0,
              max_points: int = MAX_PER_FRAME
              ) -> Optional[Tuple[int, Dict[str, Any], bytes]]:
        """(rev, header, payload) of what this cursor has not seen, or None.

        `cursor` is a previous `rev` from this same method - which is exactly
        what webserver.py remembers per client and hands back. A cursor from a
        different epoch is not "wrong", it is stale, and the answer to it is
        the whole map plus `reset: true`.
        """
        with self._lock:
            epoch, total = self.epoch, self._n
            c_epoch, base = divmod(int(cursor), EPOCH_STRIDE)
            reset = (c_epoch != epoch) or (base > total)
            if reset:
                base = 0
            if base == total and not reset:
                return None
            n = min(int(max_points), total - base)
            payload = self._vox[base:base + n].astype("<i2").tobytes()
            header = {
                "layer": "cloud",
                "encoding": "vox16",
                "res": self.res,
                "base": int(base),
                "count": int(n),
                "total": int(total),
                "epoch": int(epoch),
                "reset": bool(reset),
                "rev": int(epoch * EPOCH_STRIDE + base + n),
                "dropped": int(self.dropped),
                "full": bool(total >= self.max_voxels),
                # The cut list rides every cloud frame, not just the ack of
                # the console that made the cut. A second console showing an
                # uncropped room that the robot is actively cropping would be
                # a view that looks authoritative and is not.
                "cuts": self._cuts_json_locked(),
            }
            return header["rev"], header, payload

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"voxels": self._n, "tracked": int(self._keys.size),
                    "dropped": self.dropped, "scans": self.scans,
                    "cuts": len(self._cuts), "cut_removed": self.cut_removed,
                    "scans_dropped": self.scans_dropped,
                    "points": self.points_seen, "res": self.res,
                    "epoch": self.epoch,
                    "full": self._n >= self.max_voxels}

    def bounds(self) -> Optional[Tuple[float, float, float, float, float, float]]:
        """(x0, y0, z0, x1, y1, z1) in metres, or None while empty."""
        with self._lock:
            if self._n == 0:
                return None
            v = self._vox[:self._n]
            lo = v.min(axis=0).astype(np.float64) * self.res
            hi = (v.max(axis=0).astype(np.float64) + 1.0) * self.res
        return (float(lo[0]), float(lo[1]), float(lo[2]),
                float(hi[0]), float(hi[1]), float(hi[2]))

    # -- the other direction, for tests and for offline replay ---------------

    def points(self) -> np.ndarray:
        """(n, 3) float64 voxel CENTRES in metres. Not on any hot path."""
        with self._lock:
            v = self._vox[:self._n].astype(np.float64)
        return (v + 0.5) * self.res


def _pack(idx: np.ndarray) -> np.ndarray:
    """(n, 3) int64 voxel indices -> (n,) int64 keys."""
    return (((idx[:, 0] + _KEY_OFF) << (2 * _KEY_BITS))
            | ((idx[:, 1] + _KEY_OFF) << _KEY_BITS)
            | (idx[:, 2] + _KEY_OFF))


def _unpack(keys: np.ndarray) -> np.ndarray:
    """(n,) int64 keys -> (n, 3) int32 voxel indices. The inverse of _pack."""
    mask = (1 << _KEY_BITS) - 1
    out = np.empty((keys.size, 3), dtype=np.int32)
    out[:, 0] = ((keys >> (2 * _KEY_BITS)) & mask) - _KEY_OFF
    out[:, 1] = ((keys >> _KEY_BITS) & mask) - _KEY_OFF
    out[:, 2] = (keys & mask) - _KEY_OFF
    return out


def decode_vox16(header: Dict[str, Any], payload: bytes) -> np.ndarray:
    """The wire format read back: (n, 3) float64 voxel centres, in metres.

    The browser has its own copy of this in web/app.js and the two are checked
    against each other by tests/test_frontend.py, for the same reason the RLE
    decoder is: two implementations of one binary format in two languages is
    the pairing that silently draws a plausible room that is not the room.
    """
    n = int(header["count"])
    res = float(header["res"])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    want = n * 6
    if len(payload) < want:
        raise ValueError(f"vox16 payload is {len(payload)} bytes, need {want}")
    idx = np.frombuffer(payload[:want], dtype="<i2").reshape(n, 3)
    return (idx.astype(np.float64) + 0.5) * res


__all__ = ["CloudMap", "decode_vox16", "parse_planes", "VOXEL_M", "Z_MIN_M",
           "Z_MAX_M", "MIN_HITS", "MAX_VOXELS", "MAX_PER_FRAME",
           "EPOCH_STRIDE", "MAX_RANGE_M", "MAX_CUTS", "MAX_PLANES"]
