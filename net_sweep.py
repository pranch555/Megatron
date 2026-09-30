"""net_sweep.py - drive the REAL sweep from the Jetson, over the network.

    /mnt/ssd/tank_venv/bin/python net_sweep.py tcp://100.127.194.60:5557
    /mnt/ssd/tank_venv/bin/python net_sweep.py tcp://... scan 2

WHAT THIS PROVES, and it is the last untested link in the chain. The policy
can already produce an aim, the control thread already hands it to the gimbal
worker, and the worker already prefers it over the scripted sweep. What was
missing was the wire: the board is on the Pi's UART and the node runs on the
Jetson. This drives `gimbal.sweep_angles` from the Jetson, at the node's own
50 Hz, through `gimbal_link.NetworkGimbal` - the same object the node builds
when `--gimbal` is given a tcp:// endpoint. If the gimbal sweeps while this
runs, the node can drive it.

AND IT MEASURES THE ROUND TRIP, which a read-only test cannot. `rtt_ms` needs
a command to have gone OUT and its effect to have come back, so a loop that
only reads reports None however long it runs. The round trip is measured on
ONE clock - the sender's - so unlike the one-way figure it carries no Pi
versus Jetson offset and needs no chrony.

WHY THE ROUND TRIP MATTERS MORE THAN IT LOOKS. The simulator models the
gimbal's command lag as `S.GIMBAL_CMD_LAG_STEPS_RANGE`, 60 to 180 ms, derived
from the SERVO alone (`tank_gimbal_calib.json`, latency_s 0.1696). Adding a
network hop adds to that, and nothing in the sim knows about it yet. Train
with learned aiming against a range that excludes the real delay and the
policy learns a camera that answers faster than the one it gets, which is
CLAUDE.md 16.3's rule broken: a randomisation that excludes reality trains
against a machine that does not exist. So the p50 and p95 this prints are an
input to the next training run, not a curiosity.

SAFETY. Parks on exit, including Ctrl-C. Watch the cable on the first run.
"""
import sys
import time

sys.path.insert(0, "/mnt/ssd/Megatron")
import gimbal as G
import gimbal_link as GL

STEP_S = 0.02                       # the node's own control period, 50 Hz
PRINT_EVERY = 12


def main():
    if len(sys.argv) < 2:
        return "usage: net_sweep.py tcp://HOST:5557 [cruise|scan] [cycles]"
    endpoint = sys.argv[1]
    which = (sys.argv[2] if len(sys.argv) > 2 else "cruise").lower()
    cycles = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    if which not in ("cruise", "scan"):
        return "second argument must be cruise or scan"
    regime = (G.SweepRegime.SCAN if which == "scan"
              else G.SweepRegime.CRUISE)

    G.load_calibration()
    period = G.sweep_period_s(regime)
    print(f"{which.upper()} over {endpoint}: one cycle {period:.2f} s")
    print(f"limits {G.limits_source()}, {G.MAX_PAN_RATE_DPS:.0f} deg/s")
    print()

    g = GL.NetworkGimbal(endpoint)
    time.sleep(1.0)                 # let the first state frames arrive
    print("      t   commanded pan   tilt      REPORTED pan   tilt"
          "     rtt ms   age ms")

    state = G.GimbalState(0.0, 0.0, 0.0, 0.0)
    t0 = time.monotonic()
    n = 0
    rtts = []
    try:
        while True:
            t = time.monotonic() - t0
            if t > cycles * period:
                break
            tgt_pan, tgt_tilt = G.sweep_angles(t, regime)
            state = G.step_towards(state, tgt_pan, tgt_tilt, STEP_S)
            g.set_target(state.pan_deg, state.tilt_deg, confirm=False)
            if n % PRINT_EVERY == 0:
                pan, tilt, _ = g.read()
                lk = g.snapshot().get("link", {})
                rtt = lk.get("rtt_ms")
                if rtt is not None:
                    rtts.append(float(rtt))
                if pan is None:
                    print(f"  {t:6.2f}   {state.pan_deg:+8.1f} "
                          f"{state.tilt_deg:+7.1f}      no reading")
                else:
                    r = f"{rtt:7.1f}" if rtt is not None else "      -"
                    a = lk.get("age_ms")
                    a = f"{a:7.1f}" if a is not None else "      -"
                    print(f"  {t:6.2f}   {state.pan_deg:+8.1f} "
                          f"{state.tilt_deg:+7.1f}      {pan:+8.1f} "
                          f"{tilt:+7.1f}   {r}  {a}")
            n += 1
            time.sleep(STEP_S)
    except KeyboardInterrupt:
        print("\n  stopped by hand")
    finally:
        try:
            g.park()
        except Exception:
            pass
        lk = g.snapshot().get("link", {})
        g.close()
        print()
        if rtts:
            rtts.sort()
            p50 = rtts[len(rtts) // 2]
            p95 = rtts[min(len(rtts) - 1, int(0.95 * len(rtts)))]
            print(f"  ROUND TRIP over {len(rtts)} samples: "
                  f"p50 {p50:.1f} ms, p95 {p95:.1f} ms, max {rtts[-1]:.1f} ms")
            print(f"  the sim models the SERVO's command lag at 60 to 180 ms "
                  f"and knows nothing about this hop.")
            print(f"  60 to 180 ms + {p95:.0f} ms is what a learned-aiming "
                  f"run has to train against.")
        else:
            print("  NO ROUND TRIP MEASURED. Commands did not complete a "
                  "loop - check `sends` and `send_errors` below.")
        print(f"  link: {lk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
