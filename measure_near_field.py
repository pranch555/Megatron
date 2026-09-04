"""measure_near_field.py - how close can the D455 actually see, on the tank.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python measure_near_field.py

WHY THIS EXISTS. Every depth camera has a distance under which it returns
nothing, because the two lenses see views too different to match. The D455's
advertised figure is not the number that matters here: what matters is the
distance ALONG THE GROUND at which the tank stops seeing an obstacle, and
that is not the same thing, because the camera is 0.4064 m up and looking
down. A spot 0.30 m ahead on the floor at 45 degrees of tilt is 0.50 m away
along the beam. The tilt buys back near field for free, and how much is the
whole question.

This is the same arithmetic as CLAUDE.md 19.1, where FAST-LIO's `blind` 0.30
deleted a tall object out to 0.29 m and a short one not at all, purely
because of the slant. That one cost weeks because nobody did this table.

IT PRINTS A TABLE AND HAS NO VERDICT IN IT. CLAUDE.md 19.3: three
instrumented tests in a row disagreed with the operator about the near field,
and the tool that got the answer on its first clean run had no test, no
threshold and no conclusion - it printed the distribution and a human looked
at it. This does the same.

HOW TO RUN IT. Park the tank facing a flat wall, nothing else in view. Walk
it in and stop at each distance the script asks for, measuring GROUND
distance from the front of the tank to the wall with a tape. It records the
depth at the image centre and the fraction of the frame returning anything.

Run it twice: once with the gimbal level, once tilted down 30 to 45 degrees.
The second table is the one that decides whether the camera can help when the
tank is boxed in, which is the whole reason for putting it there.
"""

from __future__ import annotations

import sys
import time

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 is not installed in this interpreter.\n"
             "  /mnt/ssd/tank_venv/bin/python -m pip install pyrealsense2")

# The camera's height above the floor, measured 2026-09-02. It is what turns
# a beam range into a ground distance, so it is recorded here rather than
# assumed by the reader.
CAMERA_HEIGHT_M = 0.4064          # 16 in, D455 on top of the gimbal

# WHICH FACE YOU BACK INTO THE WALL CHANGES THIS NUMBER, AND NOTHING ELSE.
# The camera's minimum range is a property of its two lenses and does not care
# which way the tank points. But the conversion from a TAPE reading to a BEAM
# range does, because the tape is taken from a bumper and the camera is not at
# either bumper. The gimbal sits toward the REAR:
#
#   total envelope                        0.3048 m (12 in)
#   camera back from the FRONT face       0.2159 m (8.5 in)
#   camera back from the REAR face        0.0889 m (3.5 in)
#
# Using the wrong one biases every row of the table by 0.127 m, which is
# larger than the effect being measured. So it is asked for rather than
# assumed, and it is printed in the table's own header.
CAMERA_FROM_FACE_M = {"front": 0.2159, "rear": 0.0889}

WIDTH, HEIGHT, FPS = 848, 480, 30
PATCH = 21                        # centre patch side, pixels
WARMUP_S = 1.0
SAMPLE_S = 1.5


def open_pipe():
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    prof = pipe.start(cfg)
    ds = prof.get_device().first_depth_sensor()
    return pipe, float(ds.get_depth_scale())


def sample(pipe, scale):
    """(centre_m, valid_fraction, nearest_1pct_m) over SAMPLE_S of frames."""
    t0 = time.time()
    centres, fracs, nears = [], [], []
    cy, cx = HEIGHT // 2, WIDTH // 2
    h = PATCH // 2
    while time.time() - t0 < SAMPLE_S:
        try:
            f = pipe.wait_for_frames(2000).get_depth_frame()
        except Exception:
            continue
        if not f:
            continue
        z = np.asanyarray(f.get_data()).astype(np.float32) * scale
        patch = z[cy - h:cy + h + 1, cx - h:cx + h + 1]
        good = patch[patch > 0]
        centres.append(float(np.median(good)) if good.size else 0.0)
        fracs.append(float((z > 0).mean()))
        allgood = z[z > 0]
        nears.append(float(np.percentile(allgood, 1)) if allgood.size else 0.0)
    if not centres:
        return 0.0, 0.0, 0.0
    return (float(np.median(centres)), float(np.median(fracs)),
            float(np.median(nears)))


def main() -> int:
    steps = [1.50, 1.20, 1.00, 0.80, 0.60, 0.50, 0.40, 0.30, 0.25, 0.20,
             0.15, 0.10]
    print(__doc__.split("HOW TO RUN IT.")[1].strip())
    face = ""
    while face not in CAMERA_FROM_FACE_M:
        face = (input("which face are you driving into the wall, "
                      "front or rear [rear]: ").strip().lower() or "rear")
    offset = CAMERA_FROM_FACE_M[face]
    print(f"\ncamera {CAMERA_HEIGHT_M:.4f} m up, {offset:.4f} m back from "
          f"the {face.upper()} face")
    tilt = input("gimbal tilt below horizontal, in degrees [0]: ").strip()
    tilt_deg = float(tilt) if tilt else 0.0

    pipe, scale = open_pipe()
    time.sleep(WARMUP_S)
    print(f"\ndepth scale {scale:.6f} m per unit, {WIDTH}x{HEIGHT}@{FPS}, "
          f"{face} face, tilt {tilt_deg:.1f} deg\n")
    print(f"  {'ground m':>9} {'beam m':>8} {'hits':>5} {'centre m':>9} "
          f"{'valid %':>8} {'near 1% m':>10}")
    rows = []
    try:
        for g in steps:
            ans = input(f"  place the wall {g:.2f} m from the BUMPER, "
                        f"enter to sample (s to skip, q to stop): ").strip()
            if ans.lower() == "q":
                break
            if ans.lower() == "s":
                continue
            centre, frac, near = sample(pipe, scale)
            # Ground distance from the bumper -> straight-line range along the
            # CENTRE RAY, which is what the sensor is actually limited by.
            #
            # THE DERIVATION, because the first version of this line was wrong
            # and wrong in a way no reader could see. Camera at height h,
            # tilted down by t, wall at horizontal distance D. The centre ray
            # has horizontal component cos(t) and vertical -sin(t), so:
            #
            #   it meets the WALL  at range D / cos(t),   height h - D tan(t)
            #   it meets the FLOOR at range h / sin(t),   horizontal h / tan(t)
            #
            # and it reaches whichever comes first. The old line computed
            # hypot(D, h sin t), which is neither. At t = 30 deg, h = 0.4064,
            # D = 1.0 m it read 1.020 m; the wall is at 1.155 m and the ray
            # never gets there, because it meets the floor at 0.813 m. The
            # printed range was 25% long, in a table whose whole purpose is a
            # near-field threshold.
            #
            # `surf` is reported rather than hidden: with the gimbal tilted
            # down the image centre often lands on the FLOOR rather than on
            # the wall, and a table that does not say which surface it
            # measured is a table of two different experiments.
            horiz = g + offset
            if tilt_deg > 0.0:
                tr = np.radians(tilt_deg)
                r_wall = horiz / np.cos(tr)
                r_floor = CAMERA_HEIGHT_M / np.sin(tr)
                beam = float(min(r_wall, r_floor))
                surf = "wall" if r_wall <= r_floor else "FLOOR"
            else:
                beam, surf = horiz, "wall"
            rows.append((g, beam, centre, frac, near, surf))
            print(f"  {g:9.2f} {beam:8.3f} {surf:>5} {centre:9.3f} "
                  f"{frac * 100:8.1f} {near:10.3f}")
    finally:
        pipe.stop()

    print(f"\n  ground m = tape, {face} face to wall.  beam m = range from "
          "the camera.\n" + "  " + "-" * 60)
    print("  ground m = tape, bumper to wall.  beam m = range from the "
          "camera.\n  centre m = depth at the image centre, 0 means NOTHING "
          "RETURNED.\n  valid % = fraction of the whole frame with any depth "
          "at all.\n")
    if any(r[5] == "FLOOR" for r in rows):
        print("  NOTE: at this tilt the image CENTRE lands on the FLOOR for "
              "the rows marked FLOOR,\n  so those rows measure the floor's "
              "near field and not the wall's. Two different experiments in\n"
              "  one table is how a near-field threshold ends up wrong.\n")
    dead = [r[0] for r in rows if r[2] <= 0.0]
    if dead:
        print(f"  the centre went blank at: "
              f"{', '.join(f'{d:.2f}' for d in dead)} m of ground distance.")
    print("  Record this table beside SENSOR_DEAD_ZONE_M and the camera-fan "
          "min range,\n  with the tilt it was taken at. A near-field number "
          "with no tilt beside it\n  is not a measurement of anything.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
