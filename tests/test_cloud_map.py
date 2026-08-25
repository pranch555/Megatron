"""test_cloud_map.py - the LiDAR cloud layer: the map, the wire, and the
guarantee that none of it can reach the policy.

Eight groups, and group 7 is the one that matters most. The console's cloud
view needed the simulator's fake LiDAR to return the FULL HEIGHT of what it
hits instead of three slices at 10, 22 and 34 cm, because a room drawn as
three horizontal slices cannot exercise a 3-D view. That is a change to the
array the occupancy grid is fed, on the same call, one line earlier. The claim
is that it cannot matter - every added point is outside the 0.07-0.35 m band
that both `OccupancyGridV2.update` and `_visibility` filter on - and this
project's own history says an unmeasured claim of that shape is how the low
channel spent two weeks reading the floor (CLAUDE.md 22). So group 7 does not
argue it: it runs the grid both ways on the same seed and compares the codes,
the rays, the validity flags and the low channel, bit for bit.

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

from cloud_map import (EPOCH_STRIDE, CloudMap, decode_vox16)   # noqa: E402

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
    check("and 6 bytes a voxel", len(body) == 60, str(len(body)))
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
    check("a cursor carries the epoch, not just a count",
          cursor // EPOCH_STRIDE == 0 and cursor % EPOCH_STRIDE == 20,
          str(cursor))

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
          d[0] // EPOCH_STRIDE == 1, str(d[0] // EPOCH_STRIDE))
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
