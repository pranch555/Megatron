"""rtt_probe.py - measure the gimbal link's round trip, properly.

    /mnt/ssd/tank_venv/bin/python rtt_probe.py tcp://100.127.194.60:5557

WHY THIS EXISTS RATHER THAN READING net_sweep's NUMBER. That run reported two
round trips that disagree by 7x:

    sampled every 12th step, by hand   p50  21.4 ms
    the link's own stats, 386 sends    p50 142.6 ms, max 285.2

Both cannot be right and the difference decides a training constant, so this
measures it with neither flaw. It samples EVERY send rather than every
twelfth, and it splits the run into the first second and the rest, because
the leading hypothesis for the gap is that ZeroMQ PUB/SUB drops or delays
early messages while the subscription establishes - the slow-joiner problem -
which would drag a median computed over the whole run while leaving a sparse
later sample untouched.

CLAUDE.md 20.11's rule is the one being followed: instrument first, then
tune. A constant taken from two measurements that disagree is a guess with
arithmetic attached.

WHAT THE ANSWER IS FOR. `S.GIMBAL_CMD_LAG_STEPS_RANGE` is 60 to 180 ms and
was derived from the SERVO alone (tank_gimbal_calib.json, latency_s 0.1696).
The network hop is not in it. Training learned aiming against a range that
excludes the real delay teaches the policy a camera that answers faster than
the one it gets, which is CLAUDE.md 16.3 broken.

IT BARELY MOVES THE GIMBAL. It commands a slow 4 degree oscillation about
where the camera already is, so the servo is demonstrably alive and obeying
without swinging anything around. Parks on exit.
"""
import math
import sys
import time

sys.path.insert(0, "/mnt/ssd/Megatron")
import gimbal_link as GL

STEP_S = 0.02                       # the node's control period
SECONDS = 12.0
AMPLITUDE_DEG = 4.0
PERIOD_S = 3.0


def pct(xs, p):
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))]


def report(name, xs):
    if not xs:
        print(f"  {name:26s} no samples")
        return
    print(f"  {name:26s} n {len(xs):5d}   p50 {pct(xs, 0.50):7.1f}   "
          f"p95 {pct(xs, 0.95):7.1f}   max {max(xs):7.1f} ms")


def main():
    if len(sys.argv) < 2:
        return "usage: rtt_probe.py tcp://HOST:5557"
    g = GL.NetworkGimbal(sys.argv[1])
    print("settling for 1 s, then commanding a 4 degree oscillation")
    time.sleep(1.0)
    base = g.read()
    p0 = 0.0 if base is None or base[0] is None else float(base[0])
    t0_pan = 0.0 if base is None or base[1] is None else float(base[1])
    print(f"starting from pan {p0:+.2f}, tilt {t0_pan:+.2f}\n")

    early, late, allx = [], [], []
    seen = None
    t0 = time.monotonic()
    try:
        while True:
            t = time.monotonic() - t0
            if t > SECONDS:
                break
            pan = p0 + AMPLITUDE_DEG * math.sin(2.0 * math.pi * t / PERIOD_S)
            g.set_target(pan, t0_pan, confirm=False)
            lk = g.snapshot().get("link", {})
            r = lk.get("rtt_ms")
            # Only count a CHANGED value: reading the same sample twice would
            # weight whatever the loop happens to sit on, which is exactly the
            # aliasing that made the first measurement untrustworthy.
            if r is not None and r != seen:
                seen = r
                allx.append(float(r))
                (early if t < 1.0 else late).append(float(r))
            time.sleep(STEP_S)
    except KeyboardInterrupt:
        print("  stopped by hand")
    finally:
        try:
            g.park()
        except Exception:
            pass
        lk = g.snapshot().get("link", {})
        g.close()

    print("ROUND TRIP, every distinct sample:")
    report("first second", early)
    report("after the first second", late)
    report("whole run", allx)
    print()
    print(f"  link says: p50 {lk.get('rtt_p50_ms')} max {lk.get('rtt_max_ms')} "
          f"over {lk.get('sends')} sends, {lk.get('dropped')} dropped")
    print()
    if early and late:
        e, l = pct(early, 0.50), pct(late, 0.50)
        if e > 2.0 * l:
            print(f"  THE START IS THE OUTLIER: {e:.0f} ms early against "
                  f"{l:.0f} ms after. That is the subscription settling, and")
            print(f"  the number to carry into the sim is the LATE one, "
                  f"{pct(late, 0.95):.0f} ms at p95.")
        else:
            print(f"  NOT a startup effect - early {e:.0f} ms and late "
                  f"{l:.0f} ms agree. The link really is that slow, and")
            print(f"  {pct(allx, 0.95):.0f} ms at p95 is what the sim has to "
                  f"model on top of the servo's own 60 to 180 ms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
