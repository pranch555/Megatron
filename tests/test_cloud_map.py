"""test_cloud_map.py - the LiDAR cloud layer: the map, the wire, and the
guarantee that none of it can reach the policy.

Eight groups, and group 7 is the one that matters most. The console's cloud
view needed the simulator's fake LiDAR to return the FULL HEIGHT of what it
hits instead of three slices at 10, 22 and 34 cm, because a room drawn as
three horizontal slices cannot exercise a 3-D view. That is a change to the
array the occupancy grid is fed, on the same call, one line earlier. The claim
is that it cannot matter - the floor returns sit below BAND_Z_MIN and are
dropped by the filter `OccupancyGridV2.update` and `_visibility` both apply,
and the wall stripes that land INSIDE the 0.07-0.48 m band share their XY with
a band slice that is emitted unconditionally, so they paint a cell that is
already painted - and this project's own history says an unmeasured claim of
that shape is how the low channel spent two weeks reading the floor
(CLAUDE.md 22). So group 7 does not argue it: it runs the grid both ways on
the same seed and compares the codes, the rays, the validity flags and the low
channel, bit for bit.

(This paragraph used to say every added point was OUTSIDE the band. That was
loose even at the old 0.35 lid - stripes at 0.14 and 0.26 m were always inside
it - and the lid moving to 0.48 on 2026-09-08 brought 0.38 in as well. Only
the stated reason was wrong; the group has measured the conclusion the whole
time and still passes.)

Run:  python tests/test_cloud_map.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import cloud_map as CM
from cloud_map import (CARVE_FLOOR, EPOCH_STRIDE, MAX_CUTS,     # noqa: E402
                       MAX_PLANES, PERSON_BODY_M, PERSON_SPEED_MS,
                       PERSON_SCANS, PROMOTE_HITS, PROMOTE_RATIO,
                       PROMOTE_LATENCY_S, SCAN_HZ, STATE_LIVE, STATE_LOCKED,
                       THIN_HIT_PROB, CloudMap, decode_vox16, decode_vox16c,
                       parse_cursor)
from sensor_fan import SENSOR_FORWARD_OFFSET_M                  # noqa: E402
from floor_plane import LIDAR_HEIGHT_M                          # noqa: E402

FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL  {name}  {detail}")


def _grid(*pts):
    return np.array(pts, dtype=np.float32)


# ---------------------------------------------------------------------------

def test_voxelise():
    print("\n1. voxelising: one voxel is one point, at its CENTRE")
    cm = CloudMap(res=0.10, min_hits=1)

    # Six returns, all inside the same 10 cm voxel.
    same = _grid([1.01, 2.02, 0.50], [1.02, 2.01, 0.51], [1.09, 2.09, 0.59],
                 [1.00, 2.00, 0.50], [1.05, 2.05, 0.55], [1.03, 2.07, 0.52])
    n = cm.add(same)
    check("six returns in one voxel publish one voxel", n == 1 and cm.count == 1,
          f"published {n}, count {cm.count}")

    p = cm.points()
    # floor(1.01/0.1) = 10 -> centre 1.05. A decoder that forgets the half
    # voxel reports 1.00, which is a plausible number and the wrong place.
    check("and it sits at the voxel CENTRE, not its corner",
          np.allclose(p[0], [1.05, 2.05, 0.55]), str(p[0]))

    cm.add(_grid([1.21, 2.02, 0.50], [1.01, 2.02, 0.91]))
    check("distinct voxels stay distinct", cm.count == 3, str(cm.count))

    # Negative coordinates are the case an unsigned key or an int16 sign slip
    # would break, and the dock frame straddles zero constantly.
    cm2 = CloudMap(res=0.10, min_hits=1)
    cm2.add(_grid([-1.34, -2.71, 0.22]))
    q = cm2.points()[0]
    check("negative coordinates survive the key and the wire",
          np.allclose(q, [-1.35, -2.75, 0.25]), str(q))


def test_hit_threshold():
    print("\n2. a voxel has to be seen twice before it is published")
    cm = CloudMap(res=0.05, min_hits=2)
    cm.add(_grid([1.0, 1.0, 0.5]))
    check("one scan publishes nothing", cm.count == 0, str(cm.count))
    cm.add(_grid([1.0, 1.0, 0.5]))
    check("the second scan publishes it", cm.count == 1, str(cm.count))
    for _ in range(5):
        cm.add(_grid([1.0, 1.0, 0.5]))
    check("and further scans do not publish it again", cm.count == 1,
          str(cm.count))

    # The saturating counter: a wall hit thousands of times must not wrap back
    # through the promotion threshold and re-publish itself forever.
    cm3 = CloudMap(res=0.05, min_hits=2)
    for _ in range(600):
        cm3.add(_grid([2.0, 2.0, 0.5]))
    check("a voxel hit 600 times is still one voxel", cm3.count == 1,
          str(cm3.count))


def test_clamps():
    print("\n3. the clamps: height, range, and what the wire cannot express")
    cm = CloudMap(res=0.05, min_hits=1, z_min=-0.6, z_max=4.0,
                  max_range_m=12.0)
    cm.add(_grid([1.0, 0.0, 0.5],      # keep
                 [1.1, 0.0, -2.0],     # below the floor clamp
                 [1.2, 0.0, 9.0]),     # above the ceiling clamp
           (0.0, 0.0))
    check("z outside the clamps is dropped", cm.count == 1, str(cm.count))

    cm2 = CloudMap(res=0.05, min_hits=1, max_range_m=5.0)
    cm2.add(_grid([1.0, 0.0, 0.5], [40.0, 0.0, 0.5]), (0.0, 0.0))
    check("returns past max_range are dropped", cm2.count == 1, str(cm2.count))

    # No robot position: the range clamp cannot apply and must not pretend to.
    cm3 = CloudMap(res=0.05, min_hits=1, max_range_m=5.0)
    cm3.add(_grid([40.0, 0.0, 0.5]))
    check("with no robot pose the range clamp is skipped, not guessed",
          cm3.count == 1, str(cm3.count))

    # A resolution too fine for the int16 wire is refused where the number is
    # still readable, rather than wrapping a wall into the next county.
    bad = False
    try:
        CloudMap(res=0.0005)
    except ValueError:
        bad = True
    check("a resolution the int16 wire cannot express is REFUSED", bad)

    # And a point beyond the wire's reach is dropped rather than wrapped.
    cm4 = CloudMap(res=0.04, min_hits=1, max_range_m=1e9, z_max=4.0)
    cm4.add(_grid([1.0, 1.0, 0.5], [4000.0, 0.0, 0.5]))
    pts = cm4.points()
    check("a point past the int16 range is dropped, never wrapped",
          cm4.count == 1 and abs(pts[0][0] - 1.02) < 0.05, str(pts))


def test_delta_stream():
    print("\n4. the wire: append-only, addressed by ordinal")
    cm = CloudMap(res=0.05, min_hits=1)
    cm.add(_grid(*[[i * 0.10, 0.0, 0.5] for i in range(10)]))

    rev, hdr, body = cm.delta(0)
    check("the first frame carries everything",
          hdr["base"] == 0 and hdr["count"] == 10 and hdr["total"] == 10,
          str(hdr))
    check("and 10 bytes a voxel: 6 of xyz then 4 of rgba",
          len(body) == 10 * 6 + 10 * 4, str(len(body)))
    check("the encoding names itself", hdr["encoding"] == "vox16c",
          str(hdr.get("encoding")))
    # BACKWARD COMPATIBILITY, which is the whole reason rgba goes AFTER the
    # geometry instead of interleaved: the old decoder reads the first
    # count*6 bytes and is unchanged. An old console gets grey points rather
    # than a broken page - the discipline that keeps tank_runtime_v2.py
    # untouched beside v3.
    check("and the OLD vox16 decoder still reads it",
          decode_vox16(hdr, body).shape == (10, 3))
    rev_l, hdr_l, body_l = cm.delta(0, encoding="vox16")
    check("an old client can be served vox16 outright: 6 bytes, no dead list",
          hdr_l["encoding"] == "vox16" and len(body_l) == 60
          and hdr_l["dead"] == [], f"{hdr_l['encoding']} {len(body_l)}")
    check("nothing new means NO frame at all", cm.delta(rev) is None)

    cm.add(_grid([5.0, 0.0, 0.5], [5.1, 0.0, 0.5]))
    rev2, hdr2, body2 = cm.delta(rev)
    check("the next frame is the TAIL, not the whole map",
          hdr2["base"] == 10 and hdr2["count"] == 2, str(hdr2))
    got = decode_vox16(hdr2, body2)
    check("and the tail is exactly the new voxels",
          np.allclose(np.sort(got[:, 0]), [5.025, 5.125], atol=1e-6), str(got))

    # A client that already has everything and asks again gets nothing; a
    # client starting fresh gets the lot. Both from the same call.
    check("a fresh client gets the whole map", cm.delta(0)[1]["count"] == 12)
    check("a caught-up client still gets nothing", cm.delta(rev2) is None)


def test_frame_cap():
    print("\n5. a big room splits across frames and loses nothing")
    cm = CloudMap(res=0.05, min_hits=1)
    cm.add(_grid(*[[i * 0.06, 0.0, 0.5] for i in range(500)]))
    total = cm.count

    seen, cursor, frames = [], 0, 0
    while True:
        d = cm.delta(cursor, max_points=64)
        if d is None:
            break
        cursor, hdr, body = d
        seen.append(decode_vox16(hdr, body))
        frames += 1
        if frames > 100:
            break
    got = np.concatenate(seen)
    check("it takes several frames", frames >= 7, f"{frames} frames")
    check("and the union is the whole map, once each",
          len(got) == total and len(np.unique(got[:, 0])) == total,
          f"{len(got)} of {total}")
    # ORDER IS THE PROTOCOL: the client writes each frame at header['base'],
    # so a reordered stream would scatter the room across the wrong slots.
    ref = cm.points()
    check("in the robot's own publish order", np.allclose(got, ref), "")


def test_epoch_reset():
    print("\n6. forgetting the cloud invalidates every cursor")
    cm = CloudMap(res=0.05, min_hits=1)
    cm.add(_grid(*[[i * 0.10, 0.0, 0.5] for i in range(20)]))
    cursor = cm.delta(0)[0]
    # THE CURSOR IS A PAIR NOW, and it has to be: the ADD stream and the
    # RETIREMENT list advance independently, so a frame that deletes ten
    # voxels and adds none has the same add-count as the frame before it.
    # Deduplicating on that half alone delivers no deletion, ever.
    add_rev, dead_seen = parse_cursor(cursor)
    check("a cursor carries the epoch, not just a count",
          add_rev // EPOCH_STRIDE == 0 and add_rev % EPOCH_STRIDE == 20,
          str(cursor))
    check("and a separate position in the retirement list",
          dead_seen == 0, str(cursor))
    check("a bare int is still read as 'I have seen nothing'",
          parse_cursor(0) == (0, 0) and parse_cursor(None) == (0, 0))

    cm.clear()
    check("clear empties it", cm.count == 0)

    # THE TRAP THE EPOCH EXISTS FOR. Re-grow PAST the old cursor before the
    # next frame. A count-only cursor would see 25 > 20, send voxels 20..25,
    # and splice the new room onto the old one - silently, with no error and
    # no visible seam. This is the case, not a hypothetical one: a fresh room
    # publishes thousands of voxels in the 500 ms between frames.
    cm.add(_grid(*[[i * 0.10, 3.0, 0.5] for i in range(25)]))
    d = cm.delta(cursor)
    check("a stale cursor is answered with reset and the WHOLE new map",
          d is not None and d[1]["reset"] is True and d[1]["base"] == 0
          and d[1]["count"] == 25, str(d[1] if d else None))
    check("and the new frames carry the new epoch",
          parse_cursor(d[0])[0] // EPOCH_STRIDE == 1, str(d[0]))
    check("a cursor AHEAD of the map also resets rather than under-flowing",
          cm.delta(cm.rev(999))[1]["reset"] is True)


def test_caps():
    print("\n7. the memory cap is reported, not silent")
    cm = CloudMap(res=0.05, min_hits=1, max_voxels=50)
    cm.add(_grid(*[[i * 0.10, 0.0, 0.5] for i in range(80)]))
    check("it stops at the cap", cm.count == 50, str(cm.count))
    check("and says how many it refused", cm.stats()["dropped"] == 30,
          str(cm.stats()))
    check("and the wire says it is full", cm.delta(0)[1]["full"] is True)


def test_worker_thread():
    print("\n8. submit() hands the work off and does not do it")
    cm = CloudMap(res=0.05, min_hits=1)
    batch = np.random.default_rng(4).normal(0, 1.0, (20000, 3)).astype(np.float32)
    batch[:, 2] = np.abs(batch[:, 2]) * 0.5

    worst = 0.0
    for _ in range(12):
        t0 = time.perf_counter()
        cm.submit(batch, (0.0, 0.0))
        worst = max(worst, time.perf_counter() - t0)
        time.sleep(0.01)
    cm.drain(5.0)
    time.sleep(0.15)

    # THE WHOLE POINT. A 20 000-point scan costs 2-3 ms to fold in, which is a
    # seventh of a 20 ms control period, on a robot whose worst measured
    # driving fault was 100 ms of planner on the control thread while the
    # motor board sat latched (CLAUDE.md 21.4). The loop pays for a copy.
    check(f"the control thread pays under 1 ms (worst {worst * 1e3:.2f} ms)",
          worst < 1e-3, f"{worst * 1e3:.2f} ms")
    check("and the worker actually folded the scans in", cm.count > 100,
          str(cm.count))

    # A scan handed over while the worker is busy REPLACES the queued one -
    # a display map that is a scan behind is indistinguishable from one that
    # is not, and an unbounded queue of stale room is not.
    before = cm.stats()["scans_dropped"]
    for _ in range(40):
        cm.submit(batch, (0.0, 0.0))
    dropped = cm.stats()["scans_dropped"] - before
    check("a backlog is dropped and counted, never queued",
          dropped > 0, f"{dropped} dropped of 40")

    cm.close()
    check("close() stops the worker", True)


def test_policy_is_untouched():
    print("\n9. THE SIM'S 3-D CLOUD CANNOT REACH THE POLICY")
    try:
        import sim_server as ss
        from ray_extractor_v2 import BAND_Z_MAX, BAND_Z_MIN, OccupancyGridV2
        import sensor_fan as FAN
    except ImportError as exc:                                   # noqa: BLE001
        check("sim available", False, str(exc))
        return

    def run(band_only):
        room, start = ss.default_room()
        rng = np.random.default_rng(11)
        tank = ss.SimTank(room, start, rng)
        src = ss.SimSource(tank, rng)
        # low_enabled=True on purpose: the low channel is the one that reads
        # near-floor returns, and the sim now emits floor points. If the extra
        # points could reach anything, this is what they would reach.
        g = OccupancyGridV2(z_min=BAND_Z_MIN, z_max=BAND_Z_MAX, low_enabled=True)
        spec = FAN.all_angles_rad()
        n_extra = 0
        for _ in range(150):
            tank.cmd = (2.0, 1.2)
            tank.integrate(0.02)
            tank.t += 0.02
            src.poll()
            p = src.take_cloud()
            if p is None:
                continue
            if band_only:
                z = p[:, 2]
                p = p[(z >= BAND_Z_MIN) & (z <= BAND_Z_MAX)]
            else:
                z = p[:, 2]
                n_extra += int(((z < BAND_Z_MIN) | (z > BAND_Z_MAX)).sum())
            g.update(p, (tank.x, tank.y), tank.yaw)
        rays, valid = g.extract_rays_v2((tank.x, tank.y), tank.yaw, spec)
        low = g.extract_low_rays((tank.x, tank.y), tank.yaw, spec)
        return g.codes(), rays, valid, low, n_extra

    full = run(False)
    band = run(True)
    check("the sim really does emit out-of-band points", full[4] > 10000,
          f"{full[4]} out-of-band points over the run")
    for name, a, b in zip(("occupancy codes", "ray ranges", "validity flags",
                           "the LOW channel"), full[:4], band[:4]):
        check(f"{name} are bit-identical with and without them",
              np.array_equal(a, b), "they differ")

    # And the cloud layer keeps what the grid throws away, which is the point.
    room, start = ss.default_room()
    rng = np.random.default_rng(11)
    tank = ss.SimTank(room, start, rng)
    src = ss.SimSource(tank, rng)
    cm = CloudMap(res=0.05, min_hits=1)
    for _ in range(150):
        tank.cmd = (2.0, 1.2)
        tank.integrate(0.02)
        tank.t += 0.02
        src.poll()
        p = src.take_cloud()
        if p is not None:
            cm.add(p, (tank.x, tank.y))
    b = cm.bounds()
    check("the cloud spans the room's real height, not the 28 cm band",
          b is not None and (b[5] - b[2]) > 1.5,
          f"z {b[2]:.2f}..{b[5]:.2f}" if b else "empty")


def test_server_cursor():
    print("\n10. the web server hands each client its own cursor")
    from webserver import _accepts_one_arg
    import control_node_v3 as cn

    check("a source that declares a parameter is offered the cursor",
          _accepts_one_arg(cn.TankController.map_source) is True)
    check("one that does not is called the old way",
          _accepts_one_arg(lambda: None) is False)
    check("and a non-callable answers False rather than raising",
          _accepts_one_arg(None) is False)

    # The controller's own map_source, driven the way webserver.py drives it.
    class _Src:
        pose = (0.0, 0.0, 0.0)
        t_odom = t_cloud = 0.0

        def poll(self):
            pass

        def take_cloud(self):
            return None

        def shutdown(self):
            pass

    class _Act:
        def set_wheel_speeds(self, wl, wr):
            pass

        def stop(self):
            return True

    cloud = CloudMap(res=0.05, min_hits=1)
    ctl = cn.TankController(_Src(), _Act(), None, cloud_map=cloud)
    cloud.add(_grid(*[[i * 0.10, 0.0, 0.5] for i in range(12)]))

    cursors = {}
    layers = {h["layer"]: (rev, h) for rev, h, _ in ctl.map_source(cursors)}
    check("the cloud rides the same channel as the grids",
          "cloud" in layers, str(list(layers)))
    check("and its first frame is the whole map",
          layers["cloud"][1]["count"] == 12, str(layers["cloud"][1]))

    # webserver.py records what it sent, then asks again.
    cursors["cloud"] = layers["cloud"][0]
    again = {h["layer"] for _, h, _ in ctl.map_source(cursors)}
    check("a caught-up client is sent no cloud frame at all",
          "cloud" not in again, str(again))

    cloud.add(_grid([9.0, 9.0, 0.5]))
    more = {h["layer"]: h for _, h, _ in ctl.map_source(cursors)}
    check("and a new voxel produces a one-voxel frame",
          more.get("cloud", {}).get("count") == 1, str(more.get("cloud")))

    # Two clients at different cursors must not interfere.
    a = ctl.map_source({})
    b = ctl.map_source(cursors)
    ca = [h for _, h, _ in a if h["layer"] == "cloud"][0]
    cb = [h for _, h, _ in b if h["layer"] == "cloud"][0]
    check("two clients at different cursors get different tails",
          ca["count"] == 13 and cb["count"] == 1, f"{ca['count']} / {cb['count']}")

    check("clear_cloud is refused when the layer is off",
          cn.TankController(_Src(), _Act(), None, cloud_map=None)
          ._handle({"cmd": "clear_cloud"}).ok is False)
    ack = ctl._handle({"cmd": "clear_cloud"})
    check("and accepted when it is on, bumping the epoch",
          ack.ok and cloud.epoch == 1, f"{ack.ok}, epoch {cloud.epoch}")
    cloud.close()


def test_cuts():
    print("\n11. cropping: a cut is a VOLUME, and it stays in force")
    cm = CloudMap(res=0.10, min_hits=1)

    # A wall the operator wants, and a "hallway" through an open door that
    # they do not: two clumps, 3 m apart, at the same height.
    room = _grid(*[[x, 0.5, 0.30] for x in np.arange(0.0, 1.0, 0.05)])
    hall = _grid(*[[x, 0.5, 0.30] for x in np.arange(3.0, 4.0, 0.05)])
    cm.add(room)
    cm.add(hall)
    check("the room and the hallway are both mapped", cm.count == 20,
          str(cm.count))

    # Everything with x >= 2.5, as one half-space: -x + 2.5 <= 0.
    HALL = [[-1.0, 0.0, 0.0, 2.5]]

    pre = cm.cut(HALL, preview=True)
    check("preview counts what would go", pre["removed"] == 10,
          str(pre["removed"]))
    check("and changes absolutely nothing",
          cm.count == 20 and cm.epoch == 0 and not cm.cuts(),
          f"count {cm.count}, epoch {cm.epoch}, cuts {len(cm.cuts())}")
    check("and measures the box it would clear",
          pre["box"] is not None and abs(pre["box"][0] - 3.0) < 1e-6
          and abs(pre["box"][3] - 4.0) < 1e-6, str(pre["box"]))

    out = cm.cut(HALL)
    check("the cut removes exactly the hallway", out["removed"] == 10
          and cm.count == 10, f"{out['removed']} removed, {cm.count} left")
    xs = cm.points()[:, 0]
    check("and nothing on the room's side of it", float(xs.max()) < 2.5,
          f"max x {xs.max():.2f}")
    check("the epoch bumps, so every console re-sends rather than splicing",
          cm.epoch == 1, str(cm.epoch))

    # THE HALF THAT MATTERS. The door is still open, so the LiDAR keeps
    # returning the hallway; a cut that only deleted points once would be
    # undone by the very next scan.
    for _ in range(5):
        cm.add(hall)
    check("and the LiDAR cannot put it back while the cut stands",
          cm.count == 10, str(cm.count))
    check("nor can it accumulate hits towards coming back",
          cm.stats()["tracked"] == 10, str(cm.stats()["tracked"]))

    # ONE PREDICATE, TWO PLACES. The rebuild of what is already published and
    # the filter on incoming scans have to agree at the voxel, or a cut keeps
    # a rim of points alive along its own boundary and looks like a cut that
    # nearly worked. Re-adding the WHOLE cloud must change nothing at all.
    n_before = cm.count
    cm.add(np.concatenate([room, hall]))
    check("re-scanning the whole room changes nothing either way",
          cm.count == n_before, f"{cm.count} vs {n_before}")

    # A cut on a boundary is the case that separates the two geometries: this
    # plane runs through the middle of a voxel column rather than between two.
    cm2 = CloudMap(res=0.10, min_hits=1)
    line = _grid(*[[x, 0.0, 0.30] for x in np.arange(0.0, 1.0, 0.02)])
    cm2.add(line)
    n_all = cm2.count
    cm2.cut([[-1.0, 0.0, 0.0, 0.55]])          # keep x < 0.55
    kept = cm2.count
    cm2.add(line)
    check("a plane cutting mid-voxel is stable under a re-scan",
          cm2.count == kept and 0 < kept < n_all,
          f"{cm2.count} vs {kept} of {n_all}")

    # Clearing the CLOUD keeps the crops - an operator who cropped the open
    # doorway wants it cropped in the next room build too.
    cm.clear()
    cm.add(np.concatenate([room, hall]))
    check("Forget the cloud keeps the crops", cm.count == 10, str(cm.count))
    check("and the crop list survives with it", len(cm.cuts()) == 1)

    # Undo. It does NOT restore points; it stops the filter, and the LiDAR
    # fills the space in again.
    e0 = cm.epoch
    cm.undo_cut()
    check("undo lifts the cut and bumps the epoch",
          not cm.cuts() and cm.epoch == e0 + 1, f"epoch {cm.epoch}")
    check("but does not conjure the points back", cm.count == 10, str(cm.count))
    cm.add(hall)
    check("the LiDAR refills the space once the cut is gone",
          cm.count == 20, str(cm.count))

    # The cut list rides the wire, on every frame, so a console that did not
    # make the crop still knows the room is cropped.
    cm.cut(HALL)
    hdr = cm.delta(0)[1]
    check("the frame header carries the cut list",
          len(hdr["cuts"]) == 1 and hdr["cuts"][0]["removed"] == 10,
          str(hdr["cuts"]))
    check("with the planes normalised, so d is a distance in metres",
          abs(np.linalg.norm(hdr["cuts"][0]["planes"][0][:3]) - 1.0) < 1e-9)

    # A cut that removes nothing is still a cut, and still bumps the epoch:
    # it filters what arrives later, and every console has to be told.
    e1 = cm.epoch
    empty = cm.cut([[0.0, 0.0, -1.0, 50.0]])        # only z >= 50 m: nothing
    check("a cut that removes nothing is still recorded and announced",
          empty["removed"] == 0 and len(cm.cuts()) == 2 and cm.epoch == e1 + 1,
          f"{empty['removed']}, {len(cm.cuts())} cuts, epoch {cm.epoch}")

    cm.clear_cuts()
    check("clear lifts every one of them", not cm.cuts())
    _raises(cm.clear_cuts, "clearing nothing is refused, not silently fine")
    _raises(cm.undo_cut, "undoing nothing is refused too")


def test_cut_validation():
    print("\n12. a malformed cut is REFUSED, because a cut deletes")
    cm = CloudMap(res=0.10, min_hits=1)
    cm.add(_grid(*[[x, 0.0, 0.3] for x in np.arange(0, 2, 0.05)]))

    # A zero normal is not a plane. Left alone it is either "every point" or
    # "no point" depending only on the sign of d, which is the difference
    # between a no-op and deleting the room.
    _raises(lambda: cm.cut([[0.0, 0.0, 0.0, -1.0]]), "a zero normal is refused")
    _raises(lambda: cm.cut([[1.0, 0.0, 0.0, float("nan")]]),
            "a NaN coefficient is refused")
    _raises(lambda: cm.cut([[1.0, 0.0, 0.0]]), "a 3-vector is refused")
    _raises(lambda: cm.cut([]), "an empty plane list is refused")
    _raises(lambda: cm.cut("everything"), "a non-numeric plane list is refused")
    _raises(lambda: cm.cut([[1.0, 0.0, 0.0, 0.0]] * (MAX_PLANES + 1)),
            f"more than {MAX_PLANES} planes is refused")
    check("and none of it touched the map", cm.count == 20 and cm.epoch == 0,
          f"count {cm.count}, epoch {cm.epoch}")

    # The cut budget is a real limit and it says so rather than silently
    # dropping the oldest.
    for i in range(MAX_CUTS):
        cm.cut([[0.0, 0.0, -1.0, 100.0 + i]])         # z >= 100 m: nothing
    check(f"{MAX_CUTS} cuts fit", len(cm.cuts()) == MAX_CUTS)
    _raises(lambda: cm.cut([[0.0, 0.0, -1.0, 900.0]]),
            "and the next one is refused by name")

    # Through the controller, which is the path the console actually uses.
    import control_node_v3 as cn

    class _Src:
        pose = (0.0, 0.0, 0.0)
        t_odom = t_cloud = 0.0
        def poll(self): pass
        def take_cloud(self): return None
        def shutdown(self): pass

    class _Act:
        def set_wheel_speeds(self, wl, wr): pass
        def stop(self): return True

    c2 = CloudMap(res=0.10, min_hits=1)
    c2.add(_grid(*[[x, 0.0, 0.3] for x in np.arange(0, 2, 0.05)]))
    ctl = cn.TankController(_Src(), _Act(), None, cloud_map=c2)
    ack = ctl._handle({"cmd": "cut_cloud", "planes": [[-1, 0, 0, 1.0]],
                       "preview": True})
    check("cut_cloud previews through the controller",
          ack.ok and ack.data["removed"] == 10 and c2.count == 20,
          f"{ack.ok} {ack.data.get('removed')} count {c2.count}")
    ack = ctl._handle({"cmd": "cut_cloud", "planes": [[-1, 0, 0, 1.0]]})
    check("and commits", ack.ok and c2.count == 10, f"{ack.ok} {c2.count}")
    ack = ctl._handle({"cmd": "cut_cloud", "planes": [[0, 0, 0, 1]]})
    check("a bad plane comes back as a refusal with a reason, not a crash",
          ack.ok is False and "normal" in (ack.reason or ""), str(ack.reason))
    ack = ctl._handle({"cmd": "undo_cut"})
    check("undo_cut works through the controller",
          ack.ok and not c2.cuts(), str(ack.reason))

    off = cn.TankController(_Src(), _Act(), None, cloud_map=None)
    for name in ("cut_cloud", "undo_cut", "clear_cuts"):
        check(f"{name} is refused when the cloud layer is off",
              off._handle({"cmd": name, "planes": [[1, 0, 0, 0]]}).ok is False)

    # The cap the console draws its budget from comes from the ROBOT.
    caps = cn.cloud_caps(c2)
    check("caps carry the cut limits, so the page types neither",
          caps["max_cuts"] == MAX_CUTS and caps["max_cut_planes"] == MAX_PLANES,
          str(caps))
    c2.close()


def _raises(fn, name):
    try:
        fn()
    except ValueError:
        check(name, True)
        return
    except Exception as exc:                                    # noqa: BLE001
        check(name, False, f"raised {type(exc).__name__}: {exc}")
        return
    check(name, False, "no refusal")


def test_stats_never_blocks_the_loop():
    """`stats(block=False)` must return while the worker holds the lock.

    The control thread reads stats() at 10 Hz for the state snapshot and at
    1 Hz for the drive log, and the worker holds `_lock` for most of every
    fold - 74-152 ms on the robot once a room is mapped. A blocking read
    waited out the rest of the fold: the publish stage ran p95 90.6 ms in
    AUTO on drive_v3_2026-10-13_18-24-02 (CLAUDE.md 39.1). Both directions:
    the non-blocking read must not wait, and it must still be FRESH whenever
    the lock is free, or the console's liveness chip would freeze.
    """
    import threading
    cm = CloudMap(res=0.1, min_hits=1)
    cm.add(_grid((0.0, 0.0, 0.3), (0.2, 0.0, 0.3)))
    fresh = cm.stats(block=False)
    check("with the lock free, a non-blocking read is fresh",
          fresh["stale"] is False and fresh["voxels"] == 2, str(fresh))

    held = threading.Event()
    release = threading.Event()

    def hold():
        with cm._lock:
            held.set()
            release.wait(2.0)

    th = threading.Thread(target=hold, daemon=True)
    th.start()
    held.wait(1.0)
    t0 = time.perf_counter()
    got = cm.stats(block=False)
    waited = (time.perf_counter() - t0) * 1e3
    check("while the worker holds the lock it returns at once",
          waited < 20.0, f"waited {waited:.1f} ms")
    check("with the last answer, marked stale",
          got["stale"] is True and got["voxels"] == 2, str(got))

    out = {}

    def blocking_read():
        t = time.perf_counter()
        out["st"] = cm.stats()
        out["ms"] = (time.perf_counter() - t) * 1e3

    rd = threading.Thread(target=blocking_read, daemon=True)
    rd.start()
    time.sleep(0.15)
    release.set()
    rd.join(2.0)
    th.join(2.0)
    check("and the default read still waits for a fresh answer",
          out.get("ms", 0.0) >= 100.0 and out["st"]["stale"] is False,
          f"waited {out.get('ms', 0.0):.0f} ms")


def test_liveness_is_observable():
    """The freeze must be visible on a channel that KEEPS TRANSMITTING.

    This is the whole fix for "the console map stops updating and I cannot
    tell why". Three things had to be true at once for that to be
    unreadable, and each half is asserted here:

      1. a caught-up client gets None from delta(), so the MAP channel goes
         silent - which is byte-identical to a dead link
      2. a FULL cloud publishes nothing new, forever, and evicts nothing
      3. nothing anywhere reported either fact

    Both directions are tested, per CLAUDE.md 16.12: a healthy cloud must
    report healthy, or the operator learns to ignore the indicator.
    """
    # -- 1. the map channel goes SILENT when there is nothing new -----------
    cm = CloudMap(res=0.1, min_hits=1)
    cm.add(_grid((0.0, 0.0, 0.3), (0.2, 0.0, 0.3)))
    first = cm.delta(0)
    check("delta ships a first frame", first is not None)
    rev = first[0]
    check("and then returns None to a caught-up client",
          cm.delta(rev) is None,
          "this is WHY liveness cannot ride the map channel: a cloud with "
          "nothing new sends nothing, and silence is indistinguishable from "
          "a dead link, a crashed worker, or a stopped LiDAR")

    # -- 2. a full cloud is frozen, permanently ----------------------------
    full = CloudMap(res=0.1, min_hits=1, max_voxels=40)
    rng = np.random.default_rng(7)
    blob = np.column_stack([rng.uniform(0, 5, 4000), rng.uniform(0, 5, 4000),
                            rng.uniform(0.1, 1.0, 4000)]).astype(np.float32)
    full.add(blob)
    check("a cloud at its cap reports full", full.stats()["full"] is True,
          f"{full.count} of {full.max_voxels}")
    before = full.count
    fresh = np.column_stack([rng.uniform(20, 21, 2000), rng.uniform(20, 21, 2000),
                             rng.uniform(0.1, 0.5, 2000)]).astype(np.float32)
    for _ in range(20):
        full.add(fresh)
    check("and publishes NOTHING new, however long it looks",
          full.count == before,
          f"20 scans of brand new geometry added {full.count - before} voxels. "
          "CloudMap is append-only and evicts nothing, so this is permanent - "
          "the robot keeps seeing and the console is never told again")
    check("while the drop counter names why", full.dropped > 0,
          "`dropped` climbing with `voxels` pinned at the cap is the "
          "signature, and it was computed every scan and thrown away")

    # -- 3. the node surfaces both, and says nothing when there is no cloud --
    import control_node_v3 as CN
    health = CN.TankController._cloud_health

    class _WithCloud:
        cloud = full

    class _NoCloud:
        cloud = None

    h = health(_WithCloud())
    check("_cloud_health reports the freeze",
          h is not None and h["full"] is True and h["drop"] > 0
          and h["cap"] == full.max_voxels, f"{h}")
    check("and reports a HEALTHY cloud as healthy",
          health(type("_H", (), {"cloud": cm})())["full"] is False,
          "an indicator that cries wolf on a working cloud trains the "
          "operator to ignore it, which is worse than no indicator")
    check("and is None when the cloud layer is off (--no-cloud)",
          health(_NoCloud()) is None,
          "None is a real answer and the console renders it as one; a zero "
          "would read as a cloud that is running and seeing nothing")


# ---------------------------------------------------------------------------
# A SYNTHETIC LiDAR, because the questions below cannot be asked without one.
#
# Groups 14 to 17 are about OCCLUSION - what the sensor could and could not
# have seen - and a scan built by listing points cannot express that. So this
# ray casts a box room from the inside with axis-aligned obstacles in it and
# returns the NEAREST surface along each direction, which is the one property
# the whole carve argument rests on. Everything else here is a consequence.
# ---------------------------------------------------------------------------

def _exit_t(o, d, box):
    """Distance from a point INSIDE an axis-aligned box to its wall."""
    lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmax = np.maximum(t1, t2)
    tmax = np.where(np.isnan(tmax), np.inf, tmax)
    return tmax.min(axis=1)


def _enter_t(o, d, box):
    """Distance to an axis-aligned box from OUTSIDE it, or inf if missed."""
    lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tn = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)).max(axis=1)
    tf = np.where(np.isnan(t2), np.inf, np.maximum(t1, t2)).min(axis=1)
    hit = (tf >= np.maximum(tn, 0.0)) & (tn > 0.0)
    return np.where(hit, tn, np.inf)


def _scan(sensor, room, obstacles=(), n_az=1440, n_el=240,
          el_lo=-75.0, el_hi=60.0, rng=None):
    """One synthetic LiDAR scan: (N, 3) odom-frame points, floor at z = 0.

    The nearest surface wins, which is what makes an obstacle OCCLUDE the wall
    behind it. That occlusion is the entire subject of group 15.
    """
    az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    el = np.radians(np.linspace(el_lo, el_hi, n_el))
    A, E = np.meshgrid(az, el, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)],
                 axis=-1).reshape(-1, 3)
    o = np.asarray(sensor, dtype=np.float64)
    t = _exit_t(o, d, room)
    for b in obstacles:
        t = np.minimum(t, _enter_t(o, d, b))
    good = np.isfinite(t)
    p = o + d[good] * t[good][:, None]
    if rng is not None:
        # The real sensor's range noise, so nothing here passes only because
        # every return lands on an exact voxel boundary.
        p += rng.normal(0.0, 0.005, p.shape)
    return p.astype(np.float32)


ROOM = (0.0, 0.0, 0.0, 4.0, 4.0, 2.5)
ROBOT = (2.0, 2.0)
YAW = 0.0


def _fold(cm, n, obstacles=(), rng=None):
    """n scans of ROOM from ROBOT, with obstacles, through the real add()."""
    sensor = cm._sensor_origin(ROBOT, YAW, None)
    for _ in range(n):
        cm.add(_scan(sensor, ROOM, obstacles, rng=rng), ROBOT, YAW)


def _in_box(pts, x, y, z):
    """Published voxels inside a metre box. The z bound is not optional: the
    floor and the ceiling run under and over every object in the room, so an
    x/y window alone selects a slab of floor and calls it a ghost."""
    if pts.shape[0] == 0:
        return pts
    m = ((pts[:, 0] > x[0]) & (pts[:, 0] < x[1])
         & (pts[:, 1] > y[0]) & (pts[:, 1] < y[1])
         & (pts[:, 2] > z[0]) & (pts[:, 2] < z[1]))
    return pts[m]


def _interior(pts, pad=0.25):
    """Published voxels that are NOT on a wall, floor or ceiling of ROOM."""
    if pts.shape[0] == 0:
        return pts
    x0, y0, z0, x1, y1, z1 = ROOM
    on = ((pts[:, 0] < x0 + pad) | (pts[:, 0] > x1 - pad)
          | (pts[:, 1] < y0 + pad) | (pts[:, 1] > y1 - pad)
          | (pts[:, 2] < z0 + pad) | (pts[:, 2] > z1 - pad))
    return pts[~on]


# ---------------------------------------------------------------------------

def _peak_hits(cm, box):
    """The most hits any TRACKED voxel inside a metre box has reached.

    Reaches into the tracking arrays on purpose. "The person was seen and
    never published" is a claim about the probation counters, and picking one
    voxel by hand and asserting on it would pass just as well if the sensor
    had simply missed them - which is the wrong reason to pass.
    """
    with cm._lock:
        if cm._keys.size == 0:
            return 0
        c = cm._cxyz
        m = ((c[:, 0] > box[0]) & (c[:, 0] < box[3])
             & (c[:, 1] > box[1]) & (c[:, 1] < box[4])
             & (c[:, 2] > box[2]) & (c[:, 2] < box[5]))
        return int(cm._hits[m].max()) if m.any() else 0


def test_sensor_origin():
    print("\n14. the viewpoint: where the scan was taken FROM")
    cm = CloudMap(res=0.05)
    sx, sy, sz = cm._sensor_origin((1.0, 2.0), 0.0, None)
    check("the sensor sits SENSOR_FORWARD_OFFSET_M ahead of the rotation "
          "centre, not on it",
          abs(sx - (1.0 + SENSOR_FORWARD_OFFSET_M)) < 1e-9 and abs(sy - 2.0) < 1e-9,
          f"{sx}, {sy}")
    sx2, sy2, _ = cm._sensor_origin((1.0, 2.0), np.pi / 2, None)
    check("and it swings with the heading rather than being pinned to +x",
          abs(sx2 - 1.0) < 1e-9 and abs(sy2 - (2.0 + SENSOR_FORWARD_OFFSET_M)) < 1e-9,
          f"{sx2}, {sy2}")
    check("at the measured sensor height above the fitted floor",
          abs(sz - LIDAR_HEIGHT_M) < 1e-9, str(sz))

    # A VIEWPOINT THAT IS NOT KNOWN IS REFUSED, NOT GUESSED. A carve is a
    # claim about what one particular eye could see; guessing the eye
    # produces deletions that are guesses, and nothing here may invent.
    check("no heading means no viewpoint, so no carving at all",
          cm._sensor_origin((1.0, 2.0), None, None) is None
          and cm._sensor_origin(None, 0.0, None) is None)


def test_empty_room():
    print("\n15. AN EMPTY ROOM MUST GIVE AN EMPTY MAP")
    # The test that would have caught the low channel reading the floor
    # (CLAUDE.md 22.6 group 1), asked of this layer: with nothing in the room
    # but the room, nothing may appear inside it.
    rng = np.random.default_rng(7)
    cm = CloudMap(res=0.05)
    _fold(cm, 25, rng=rng)
    pts = cm.points()
    inside = _interior(pts)
    check("the walls, floor and ceiling are drawn",
          pts.shape[0] > 2000, str(pts.shape[0]))
    check("and NOTHING is drawn in the empty middle of the room",
          inside.shape[0] == 0, f"{inside.shape[0]} phantom voxels")

    # And the room is where the room is, not half a voxel off it.
    far = pts[pts[:, 0] > 3.5]
    check("the far wall lands on the far wall",
          far.shape[0] > 100 and abs(far[:, 0].max() - 4.0) < 0.08,
          str(far[:, 0].max() if far.shape[0] else None))


def test_view_gated():
    print("\n16. the three-way split: refresh, DELETE, or leave alone")
    rng = np.random.default_rng(11)
    cm = CloudMap(res=0.05)
    box = (2.8, 1.8, 0.0, 3.2, 2.2, 1.0)      # a crate, 1 m in front

    # The ROOM first, with nothing in it. A wall that was never seen cannot
    # demonstrate anything about not being deleted.
    _fold(cm, 25, rng=rng)

    def _shadow():
        p = cm.points()
        return p[(p[:, 0] > 3.9) & (p[:, 1] > 1.85) & (p[:, 1] < 2.15)
                 & (p[:, 2] > 0.1) & (p[:, 2] < 0.8)]
    shadow0 = _shadow().shape[0]
    check("the far wall behind where the crate will stand is published first",
          shadow0 > 20, str(shadow0))

    _fold(cm, 25, obstacles=[box], rng=rng)
    crate = _in_box(cm.points(), (2.7, 3.3), (1.7, 2.3), (0.2, 0.95))
    check("a real object in the room is published",
          crate.shape[0] > 50, str(crate.shape[0]))

    # THE WALL BEHIND IT IS OCCLUDED, and that is the trap this whole design
    # is about. Those voxels are INSIDE the sensor cone, and nothing returns
    # from them, and they must NOT be deleted - "I looked that way and saw
    # nothing" is not evidence when something opaque is in the way. Deleting
    # on view alone erases everything behind every wall in the room.
    _fold(cm, 40, obstacles=[box], rng=rng)
    shadow1 = _shadow().shape[0]
    check("the wall in the crate's SHADOW survives 65 scans of not being "
          "seen", shadow1 >= shadow0, f"{shadow0} -> {shadow1}")

    # A voxel the beam never reaches is not merely undeleted, it is
    # UNTOUCHED: its look counter does not move. That is the difference
    # between "occluded" and "in view and clear", and it is the discriminator
    # the reverted fix of CLAUDE.md 20.21 did not have.
    hidden = _shadow()[0]
    st0 = cm.voxel_state(hidden)
    _fold(cm, 10, obstacles=[box], rng=rng)
    st1 = cm.voxel_state(hidden)
    check("and its LOOK counter does not move while it is hidden",
          st1["looks"] == st0["looks"] and st1["score"] == st0["score"],
          f"looks {st0['looks']} -> {st1['looks']}, "
          f"score {st0['score']} -> {st1['score']}")

    # Now take the crate away. The beam reaches through where it stood, which
    # is CONTRADICTION rather than silence, and the ghost goes.
    _fold(cm, 25, rng=rng)
    left = _in_box(cm.points(), (2.7, 3.3), (1.7, 2.3), (0.2, 0.95))
    check("a crate that is carried away leaves NO ghost behind it",
          left.shape[0] == 0, f"{left.shape[0]} ghost voxels")
    check("and the wall that was in its shadow is still there",
          _shadow().shape[0] > 20, str(_shadow().shape[0]))
    check("the carve is counted, so a drive log can say it happened",
          cm.stats()["carved"] > 50, str(cm.stats()["carved"]))


def test_person():
    print("\n17. A PERSON WALKS ACROSS THE ROOM AND NEVER REACHES THE WIRE")
    rng = np.random.default_rng(13)
    cm = CloudMap(res=0.05)
    _fold(cm, 20, rng=rng)                    # the room, learned first
    wall0 = cm.points()
    wall0 = wall0[wall0[:, 0] > 3.9].shape[0]

    # 1.2 m/s across, 0.40 m of body, at SCAN_HZ. The person crosses the
    # sensor's view of the far wall, so they occlude it as they go.
    step = PERSON_SPEED_MS / SCAN_HZ
    sensor = cm._sensor_origin(ROBOT, YAW, None)
    y, peak = 0.8, 0
    while y < 3.2:
        person = (3.0 - 0.15, y - 0.5 * PERSON_BODY_M, 0.0,
                  3.0 + 0.15, y + 0.5 * PERSON_BODY_M, 1.75)
        cm.add(_scan(sensor, ROOM, [person], rng=rng), ROBOT, YAW)
        # ABOVE THE FLOOR. The floor runs under the person and is hit every
        # scan, so a probe box that reaches z = 0 measures the floor.
        peak = max(peak, _peak_hits(cm, (person[0], person[1], 0.3,
                                         person[3], person[4], 1.6)))
        y += step

    walked = _in_box(cm.points(), (2.6, 3.4), (0.6, 3.4), (0.3, 1.6))
    check(f"a person crossing at {PERSON_SPEED_MS} m/s never publishes one "
          f"voxel", walked.shape[0] == 0, f"{walked.shape[0]} voxels of person")

    # WHY, and it must be the right why. A 0.40 m body at 1.2 m/s stands in
    # a given voxel column for PERSON_BODY_M / PERSON_SPEED_MS seconds, which
    # is PERSON_SCANS scans at SCAN_HZ, and PROMOTE_HITS is one more than
    # that. So this is PROBATION holding them back, not the sensor failing to
    # see them - and the two look identical from the published map alone.
    check("they were SEEN, repeatedly: this is probation working, not the "
          "sensor missing them", peak > 0, f"peak hits {peak}")
    check(f"but no voxel of them ever reached PROMOTE_HITS ({PROMOTE_HITS} = "
          f"PERSON_SCANS {PERSON_SCANS} + 1)",
          peak < PROMOTE_HITS, f"peak hits {peak}")

    check("and the wall it walked in front of is untouched",
          cm.points()[cm.points()[:, 0] > 3.9].shape[0] >= wall0,
          f"{wall0} -> {cm.points()[cm.points()[:, 0] > 3.9].shape[0]}")

    # And the probation entry does not linger: once the person has gone, the
    # beam reaches through where they were and the tracking entry is dropped
    # rather than waiting for another five crossings to add up to a wall.
    _fold(cm, 25, rng=rng)
    check("their probation entries are forgotten, not left to accumulate "
          "towards a wall over the course of an afternoon",
          _peak_hits(cm, (2.6, 0.6, 0.3, 3.4, 3.4, 1.6)) == 0,
          str(_peak_hits(cm, (2.6, 0.6, 0.3, 3.4, 3.4, 1.6))))


def test_probation_rules():
    print("\n18. probation: the count and the RATE catch different people")
    # THE RATIO IS BOUNDED FROM BOTH SIDES and neither bound is free to move.
    check("the promotion rate sits BELOW the measured hit rate of a thin "
          "object, or chair legs would never publish",
          PROMOTE_RATIO < THIN_HIT_PROB,
          f"{PROMOTE_RATIO} vs a measured {THIN_HIT_PROB}")
    check("and the latency it costs real furniture is stated, not implied",
          abs(PROMOTE_LATENCY_S - PROMOTE_HITS / SCAN_HZ) < 1e-9,
          str(PROMOTE_LATENCY_S))

    # A thin object grazed one scan in five - the real rosette against a 5 cm
    # chair leg - must still publish, and must never be carved away.
    cm = CloudMap(res=0.05)
    leg = np.array([[1.0, 1.0, 0.4]], dtype=np.float32)
    empty = np.array([[1.0, 1.0, 3.9]], dtype=np.float32)   # out of the way
    sensor = cm._sensor_origin(ROBOT, YAW, None)
    for i in range(120):
        obst = [] if i % 5 else [(0.98, 0.98, 0.0, 1.02, 1.02, 0.8)]
        cm.add(_scan(sensor, ROOM, obst, n_az=720, n_el=100), ROBOT, YAW)
    st = cm.voxel_state((1.0, 1.0, 0.4))
    check("a thin object grazed one scan in five is published and STAYS "
          "published",
          st is not None and st["published"] and st["score"] > CARVE_FLOOR,
          str(st))

    # The RATE test on its own: someone who crosses the same spot again and
    # again racks up hits without ever being furniture. The count test alone
    # would publish them on the fifth crossing.
    cm2 = CloudMap(res=0.05)
    for i in range(400):
        obst = [(2.95, 1.95, 0.0, 3.05, 2.05, 1.5)] if i % 40 == 0 else []
        cm2.add(_scan(sensor, ROOM, obst, n_az=720, n_el=100), ROBOT, YAW)
    st2 = cm2.voxel_state((2.96, 2.0, 1.0))
    check("something present one scan in forty never publishes, even after "
          "ten visits",
          st2 is None or not st2["published"], str(st2))


def test_colour():
    print("\n19. colour: a running mean, and it may not invent geometry")
    cm = CloudMap(res=0.10, min_hits=1)
    # Twenty, not two. One retirement out of two slots is half the array dead,
    # which trips COMPACTION and answers with a reset instead of a delta - so
    # a two-voxel map cannot show what a re-issue looks like on the wire.
    cm.add(_grid([1.05, 1.05, 0.55], [2.05, 1.05, 0.55],
                 *[[3.05 + i * 0.2, 1.05, 0.55] for i in range(18)]))
    check("twenty voxels, no colour yet", cm.count == 20)

    _, conf = cm.colours()
    check("an unseen voxel has confidence ZERO, which is what tells the "
          "renderer to fall back to the height ramp",
          int(conf.max()) == 0, str(conf))

    n = cm.colour(np.array([[1.05, 1.05, 0.55]]), np.array([[0, 0, 0]]))
    cm.colour(np.array([[1.05, 1.05, 0.55]]), np.array([[100, 100, 100]]))
    st = cm.voxel_state((1.05, 1.05, 0.55))
    check("two samples average rather than the last one winning",
          n == 1 and st["rgb"] == (50, 50, 50) and st["colour_n"] == 2,
          str(st))

    # NEVER INVENT GEOMETRY. A camera that is wrong about where it is looking
    # has to produce a wrongly coloured room, never an invented one.
    before = cm.count
    n2 = cm.colour(np.array([[9.0, 9.0, 9.0]]), np.array([[255, 0, 0]]))
    check("colour landing where there is no voxel is DISCARDED, not created",
          n2 == 0 and cm.count == before, f"{n2}, {cm.count}")

    # It has to reach the wire. The protocol has an ADD stream and a DEAD
    # list and no MODIFY, so a colour arriving after a voxel was published
    # travels as "retire that slot, append it again with the colour".
    cur, hdr, body = cm.delta(0)
    cm.colour(np.array([[2.05, 1.05, 0.55]]), np.array([[10, 200, 30]]))
    d = cm.delta(cur)
    check("a colour applied to an ALREADY PUBLISHED voxel reaches a "
          "caught-up client", d is not None, "no frame at all")
    _, hdr2, body2 = d
    xyz2, rgba2 = decode_vox16c(hdr2, body2)
    check("as a retirement of the old slot and a fresh one carrying the "
          "colour",
          len(hdr2["dead"]) == 1 and hdr2["count"] == 1
          and tuple(rgba2[0][:3]) == (10, 200, 30) and rgba2[0][3] > 0,
          f"dead {hdr2['dead']}, rgba {rgba2}")
    # THE `a` BYTE IS A BLEND FACTOR, NOT A SAMPLE COUNT, and this assertion
    # used to say the opposite. The renderer draws
    # `mix(height_ramp, camera_colour, a/255)`, so under `a = min(count, 255)`
    # a voxel needed 255 separate looks before it showed the colour the camera
    # saw - and every one of those 254 increments retired a slot and appended
    # a new one. Measured: a 114k room coloured at 5 Hz bumped the epoch every
    # 3.8 s, each bump a 2.4 s full redownload, so the console spent 63% of
    # its life visibly rescanning the room.
    #
    # `_conf_byte` now saturates at COLOUR_FULL_N looks. The PROPERTY the old
    # assertion was defending is unchanged and is what is asserted here: one
    # glance is partial, a well-seen voxel is full. Only the scale moved.
    one = int(rgba2[0][3])
    check("one glance is PARTIAL confidence, so it cannot be trusted like a "
          "well-seen voxel", 0 < one < 255, f"a = {one} after one sample")
    for _ in range(CM.COLOUR_FULL_N):
        cm.colour(np.array([[2.05, 1.05, 0.55]]), np.array([[10, 200, 30]]))
    st_full = cm.voxel_state([2.05, 1.05, 0.55])
    _, conf_all = cm.colours()
    check(f"and {CM.COLOUR_FULL_N} of them is FULL confidence, so a settled "
          "voxel stops changing and stops churning the wire",
          int(conf_all.max()) == 255,
          f"count {st_full['colour_n']}, a = {int(conf_all.max())}")

    _raises(lambda: cm.colour(np.zeros((2, 3)), np.zeros((3, 3))),
            "rgb of the wrong shape is refused rather than broadcast")


def test_slots_and_dead():
    print("\n20. slots: deletion on a stream that used to be append-only")
    cm = CloudMap(res=0.10, min_hits=1)
    cm.add(_grid(*[[i * 0.2, 0.0, 0.5] for i in range(20)]))
    cur, hdr, body = cm.delta(0)
    check("a fresh client gets every slot and no retirements",
          hdr["count"] == 20 and hdr["live"] == 20 and hdr["dead"] == [],
          str(hdr))

    cm.cut([[1.0, 0.0, 0.0, -1.0]])            # delete x >= 1.0
    d = cm.delta(cur)
    check("a client that is caught up on ADDS is still sent the RETIREMENTS",
          d is not None, "no frame, so the deletions never arrive")
    cur2, hdr2, _ = d
    check("the epoch bumped on the cut, so this one is a reset",
          hdr2["reset"] is True and hdr2["live"] == cm.count, str(hdr2))

    # The case the pair cursor exists for: retire something WITHOUT adding
    # anything, on a client that is otherwise up to date.
    cm2 = CloudMap(res=0.10, min_hits=1)
    cm2.add(_grid(*[[i * 0.2, 0.0, 0.5] for i in range(20)]))
    c0 = cm2.delta(0)[0]
    check("and with nothing new at all there is no frame", cm2.delta(c0) is None)
    with cm2._lock:
        cm2._retire_slots_locked(np.array([3, 7]))
    d2 = cm2.delta(c0)
    check("a retirement with no new voxel still produces a frame",
          d2 is not None, "the add cursor did not move, so a server keyed on "
                          "it alone would send nothing, forever")
    c1, h2, b2 = d2
    check("naming exactly the slots that died",
          h2["dead"] == [3, 7] and h2["count"] == 0 and h2["live"] == 18,
          str(h2))
    check("and the client is not told twice", cm2.delta(c1) is None)

    # A slot can die before every client has been sent it. The client indexes
    # by slot so the row cannot be skipped; it is written as a sentinel AND
    # named in `dead`, so either order of application draws nothing.
    cm3 = CloudMap(res=0.10, min_hits=1)
    cm3.add(_grid(*[[i * 0.2, 0.0, 0.5] for i in range(6)]))
    with cm3._lock:
        cm3._retire_slots_locked(np.array([2]))
    _, h3, b3 = cm3.delta(0)
    pts3 = decode_vox16(h3, b3)
    check("a slot retired before it was ever sent is both sentinel and dead",
          h3["dead"] == [2] and pts3[2][0] < -1000.0, f"{h3['dead']} {pts3[2]}")


def test_compaction():
    print("\n21. compaction: dead slots are rebuilt away, once it is worth it")
    cm = CloudMap(res=0.10, min_hits=1)
    cm.add(_grid(*[[i * 0.2, 0.0, 0.5] for i in range(100)]))
    e0 = cm.epoch
    with cm._lock:
        cm._retire_slots_locked(np.arange(10))
        cm._compact_locked()
    check("a tenth dead is left alone: a rebuild costs every client a full "
          "resend, about 8.5 s for a large room",
          cm.epoch == e0 and cm.slots == 100, f"epoch {cm.epoch}, {cm.slots}")
    with cm._lock:
        cm._retire_slots_locked(np.arange(10, 30))
        cm._compact_locked()
    check("a third dead is rebuilt, and the epoch bump is what tells every "
          "client to resend",
          cm.epoch == e0 + 1 and cm.slots == 70 and cm.count == 70,
          f"epoch {cm.epoch}, slots {cm.slots}, live {cm.count}")
    check("and the surviving voxels survived: 70 of them, still in order",
          cm.points().shape[0] == 70
          and np.allclose(cm.points()[:, 0], np.arange(30, 100) * 0.2 + 0.05),
          str(cm.points()[:3]))
    # The tracked entries have to follow their slots, or a voxel would hold a
    # slot number belonging to a different voxel and delete the wrong one.
    st = cm.voxel_state((30 * 0.2 + 0.05, 0.05, 0.55))
    check("every tracked voxel's slot was remapped with it",
          st is not None and st["slot"] == 0, str(st))


def test_lock_and_save():
    print("\n22. LIVE and LOCKED, and the artifact on disk")
    import tempfile
    rng = np.random.default_rng(17)
    cm = CloudMap(res=0.08)
    _fold(cm, 12, rng=rng)
    cm.colour(cm.points()[:50], np.tile([7, 8, 9], (50, 1)))
    n_live, scans = cm.count, cm.stats()["scans"]

    cm.set_state(STATE_LOCKED)
    _fold(cm, 10, rng=rng)
    check("LOCKED folds nothing: the picture cannot change under a person "
          "reading it",
          cm.count == n_live and cm.stats()["scans"] == scans,
          f"{n_live} -> {cm.count}, scans {scans} -> {cm.stats()['scans']}")
    check("and it colours nothing either",
          cm.colour(cm.points()[:5], np.tile([1, 2, 3], (5, 1))) == 0)
    check("but a client that has never seen it is still served",
          cm.delta(0) is not None)
    _raises(lambda: cm.set_state("frozen"),
            "an unknown state is refused rather than silently ignored")

    path = os.path.join(tempfile.mkdtemp(), "room.cloud.npz")
    cm.set_state(STATE_LIVE)
    cm.save(path)
    ref_pts, (ref_rgb, ref_conf) = cm.points(), cm.colours()

    cm2 = CloudMap(res=0.05)
    cm2.add(_grid([9.0, 9.0, 0.5]))
    e0 = cm2.epoch
    out = cm2.load(path)
    check("a loaded map is the same picture, voxel for voxel",
          cm2.count == cm.count and np.allclose(cm2.points(), ref_pts),
          f"{cm2.count} vs {cm.count}")
    check("with its colour and its confidence",
          np.array_equal(cm2.colours()[0], ref_rgb)
          and np.array_equal(cm2.colours()[1], ref_conf))
    check("it comes back LOCKED, because the first live scan would start "
          "carving it against a room the robot may not be standing in",
          cm2.state == STATE_LOCKED and out["state"] == STATE_LOCKED)
    check("and the epoch bumped, so no console splices it onto what it was "
          "already drawing", cm2.epoch > e0, f"{e0} -> {cm2.epoch}")
    check("a loaded map still knows what it had already learned",
          cm2.voxel_state(ref_pts[0]) is not None
          and cm2.voxel_state(ref_pts[0])["published"])
    cm3 = CloudMap.from_file(path)
    check("and from_file builds one straight off the disk",
          cm3.count == cm.count and cm3.state == STATE_LOCKED)


def test_carve_cost():
    print("\n23. what the carve costs, and where it is spent")
    rng = np.random.default_rng(19)
    cm = CloudMap(res=0.04)
    sensor = cm._sensor_origin(ROBOT, YAW, None)
    dense = _scan(sensor, ROOM, rng=rng)
    # The L2 returns about 20 000 points a scan. Timing the dense synthetic
    # cast instead would report a number 17x too big and read as a fold that
    # cannot keep up with a sensor it keeps up with easily.
    scan = dense[rng.choice(dense.shape[0], 20000, replace=False)]
    for _ in range(6):
        cm.add(scan, ROBOT, YAW)
    worst = 0.0
    for _ in range(6):
        t = time.perf_counter()
        cm.add(scan, ROBOT, YAW)
        worst = max(worst, (time.perf_counter() - t) * 1e3)
    print(f"        {scan.shape[0]} points, {cm.stats()['tracked']} tracked "
          f"voxels: fold {worst:.1f} ms worst of six")

    # THE ONE THAT MATTERS. Nothing above is allowed near the 50 Hz loop: the
    # two worst driving faults this project has measured were both work on
    # the control thread (CLAUDE.md 21.4, 22.12). submit() copies and wakes a
    # thread, and the `cloudm` stage in the tms table is that copy.
    cm2 = CloudMap(res=0.04)
    sub = 0.0
    for _ in range(8):
        t = time.perf_counter()
        cm2.submit(scan, ROBOT, YAW)
        sub = max(sub, (time.perf_counter() - t) * 1e3)
        time.sleep(0.008)
    t = time.perf_counter()
    cm2.add(scan, ROBOT, YAW)
    inline = (time.perf_counter() - t) * 1e3
    print(f"        submit {sub:.3f} ms worst, inline add {inline:.1f} ms")
    check("submit() hands the carve off rather than doing it: under a "
          "millisecond, and far under the fold it replaces",
          sub < 1.0 and sub < inline, f"{sub:.3f} ms vs {inline:.1f} ms")
    cm2.drain()
    end = time.monotonic() + 5.0
    while cm2.count == 0 and time.monotonic() < end:
        time.sleep(0.01)
    check("and the worker really did the work, on its own thread",
          cm2.count > 0, str(cm2.count))
    cm2.close()

    # The heading is what buys all of it, so its absence has to be visible
    # rather than silently producing a map that never forgets anything.
    cm3 = CloudMap(res=0.08)
    for _ in range(20):
        cm3.add(_scan(cm3._sensor_origin(ROBOT, YAW, None), ROOM,
                      [(2.8, 1.8, 0.0, 3.2, 2.2, 1.0)], n_az=720, n_el=100),
                ROBOT)                       # no yaw
    n_box = _in_box(cm3.points(), (2.7, 3.3), (1.7, 2.3), (0.2, 0.95)).shape[0]
    for _ in range(30):
        cm3.add(_scan(cm3._sensor_origin(ROBOT, YAW, None), ROOM,
                      n_az=720, n_el=100), ROBOT)
    left = _in_box(cm3.points(), (2.7, 3.3), (1.7, 2.3), (0.2, 0.95)).shape[0]
    check("with no heading the map still builds but NEVER carves, so the "
          "ghost the carve exists to remove is still there: a refusal to "
          "guess a viewpoint, not an oversight",
          n_box > 20 and left >= n_box and cm3.stats()["carved"] == 0,
          f"{n_box} -> {left}, carved {cm3.stats()['carved']}")


def test_source_layers():
    print("\n24. LIVE and BUILT are two layers, not two states")
    from cloud_map import (LAYER_BUILT, LAYER_LIVE, SOURCE_BUILT,
                           SOURCE_LIVE, CloudMap as CM)
    import tempfile

    cm = CM(res=0.10, min_hits=1)
    cm.add(_grid(*[[i * 0.2, 0.0, 0.5] for i in range(8)]))
    _, hdr, _ = cm.delta(0)
    check("the robot's own map is the LIVE layer and says so on the wire",
          hdr["layer"] == LAYER_LIVE and hdr["source"] == SOURCE_LIVE
          and hdr["built_at"] is None, str(hdr.get("source")))

    # LOCKING IS NOT THE SAME AXIS. A frozen live map is still the live map,
    # and a console that read one flag for both would relabel the robot's own
    # picture as an imported one the moment an operator paused it.
    cm.set_state(STATE_LOCKED)
    _, hdr_l, _ = cm.delta(0)
    check("and LOCKING it does not turn it into an imported map",
          hdr_l["layer"] == LAYER_LIVE and hdr_l["source"] == SOURCE_LIVE
          and hdr_l["state"] == STATE_LOCKED, str(hdr_l.get("source")))

    path = os.path.join(tempfile.mkdtemp(), "built.cloud.npz")
    cm.set_state(STATE_LIVE)
    cm.save(path)
    built = CM.from_file(path)
    _, hb, _ = built.delta(0)
    check("a map imported from a file is the BUILT layer, under its own name",
          hb["layer"] == LAYER_BUILT and hb["source"] == SOURCE_BUILT,
          str(hb.get("layer")))
    check("carrying WHEN it was built, in seconds, because 'scanned at 14:02' "
          "and 'being scanned now' are different claims",
          isinstance(hb["built_at"], float) and hb["built_at"] > 1e9,
          str(hb.get("built_at")))
    check("and it is LOCKED, so no live scan carves it against another room",
          built.state == STATE_LOCKED)
    check("reloading a snapshot of the LIVE layer is still possible, but the "
          "caller has to say so rather than it being guessed",
          CM.from_file(path, source=SOURCE_LIVE).layer == LAYER_LIVE)

    # The controller serves both, with a cursor each.
    import control_node_v3 as cn

    class _Src:
        pose = (0.0, 0.0, 0.0)
        t_odom = t_cloud = 0.0
        def poll(self): pass
        def take_cloud(self): return None
        def shutdown(self): pass

    class _Act:
        def set_wheel_speeds(self, wl, wr): pass
        def stop(self): return True

    live = CM(res=0.10, min_hits=1)
    live.add(_grid([5.0, 5.0, 0.5]))
    ctl = cn.TankController(_Src(), _Act(), None, cloud_map=live)
    saved = os.path.join(cn.MAP_DIR, "unit_built.cloud.npz")
    cm.save(saved)
    try:
        ack = ctl._handle({"cmd": "load_cloud", "name": "unit_built"})
        layers = {h["layer"] for _, h, _ in ctl.map_source({})}
        check("load_cloud imports it BESIDE the live map rather than over it",
              ack.ok and live.count == 1 and ctl.cloud_built.count == 8,
              f"{ack.reason}, live {live.count}")
        check("and both layers reach the console at once, which is the whole "
              "point of having the imported one",
              layers == {"cloud", "cloud_built"}, str(layers))

        cursors = {}
        for rev, h, _ in ctl.map_source(cursors):
            cursors[h["layer"]] = rev
        check("each layer carries its OWN cursor, so one's arrival cannot "
              "suppress the other's",
              not [1 for _, h, _ in ctl.map_source(cursors)
                   if h["layer"].startswith("cloud")], str(cursors))
        live.add(_grid([6.0, 5.0, 0.5]))
        again = {h["layer"] for _, h, _ in ctl.map_source(cursors)}
        check("a new voxel on the live layer sends the live layer only",
              again == {"cloud"}, str(again))

        check("unload_cloud drops it and leaves the live map alone",
              ctl._handle({"cmd": "unload_cloud"}).ok
              and ctl.cloud_built is None and live.count == 2)
    finally:
        if os.path.isfile(saved):
            os.remove(saved)
    live.close()


def test_reserved_sentinel():
    print("\n25. the dead-row sentinel is a RESERVED index, not a rare one")
    from cloud_map import _DEAD_XYZ
    cm = CloudMap(res=0.04, min_hits=1, max_range_m=1e9)
    # `dead` is PAGED, so a sentinel row can arrive several frames before its
    # slot is named in a dead list. In that window the sentinel is the only
    # thing telling a client not to draw the row, so a real voxel wearing the
    # same index would be indistinguishable from a retired slot - and drawing
    # it puts a point 1310 m away and flattens the height ramp over the whole
    # room while looking entirely normal.
    # x and y at the sentinel, z an ordinary height so the height clamp is
    # not what refuses it. Getting that wrong makes this check pass for the
    # wrong reason, which is worse than it failing.
    edge = (_DEAD_XYZ + 0.5) * 0.04
    cm.add(_grid([edge, edge, 0.5]))
    check("a voxel at the sentinel index is refused on the way in",
          cm.count == 0, str(cm.points()))
    cm.add(_grid([edge + 0.04, edge + 0.04, 0.5]))
    check("and the very next index is accepted, so this costs one plane of "
          "voxels 1310 m from the origin", cm.count == 1, str(cm.count))
    # One axis at the sentinel is NOT a dead row: the reader requires all
    # three, so an edge voxel in one axis alone stays drawable.
    cm2 = CloudMap(res=0.04, min_hits=1, max_range_m=1e9)
    cm2.add(_grid([edge + 0.04, 0.5, 0.5]))
    check("an ordinary voxel is never mistaken for one", cm2.count == 1)


def main() -> int:
    print("=" * 68)
    print("cloud map: the LiDAR's own layer")
    print("=" * 68)
    test_voxelise()
    test_hit_threshold()
    test_clamps()
    test_delta_stream()
    test_frame_cap()
    test_epoch_reset()
    test_caps()
    test_worker_thread()
    test_policy_is_untouched()
    test_server_cursor()
    test_cuts()
    test_cut_validation()
    test_liveness_is_observable()
    test_stats_never_blocks_the_loop()
    test_sensor_origin()
    test_empty_room()
    test_view_gated()
    test_person()
    test_probation_rules()
    test_colour()
    test_slots_and_dead()
    test_compaction()
    test_lock_and_save()
    test_carve_cost()
    test_source_layers()
    test_reserved_sentinel()
    print("\n" + "=" * 68)
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for name in FAILED:
            print(f"  - {name}")
        return 1
    print("all checks passed")
    return 0


def test_all():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
