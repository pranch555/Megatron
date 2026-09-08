"""measure_yaw_align.py - is the LiDAR rotated relative to the tank?

Gravity gives pitch and roll (measure_tilt.py) but says nothing about yaw. If
the L2 is mounted rotated about its vertical axis, every ray and the robot's
whole notion of "forward" is rotated with it, and the tank will drive at a
constant angle to where it believes it is pointing.

The policy cannot be used to measure this: it steers continuously, so there is
never a long enough straight segment. Here the wheels are driven open-loop at
equal speed with no policy in the loop, and the course over ground is compared
against the reported yaw.

Two outcomes, and the script distinguishes them:

  - yaw stays CONSTANT but course differs from it  -> LiDAR yaw mounting offset
  - yaw DRIFTS during the run                      -> the tank pulls mechanically

Needs FAST-LIO running and about 2 m of clear floor ahead.

    cd /mnt/ssd/Megatron
    source /opt/ros/humble/setup.bash
    /mnt/ssd/tank_venv/bin/python measure_yaw_align.py
"""

import json
import math
import sys
import time

import numpy as np

from motor_bridge import MOTOR_TYPE_JGB37_520, HiwonderEMM, load_config, open_smbus

DRIVE_CMD = 30         # board units, both wheels equal
DRIVE_S = 4.0          # about 1.2 m at this command
OUT = "tank_yaw_align.json"


class PoseReader:
    def __init__(self):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node

        from sensor_geom import (load_level_rotation, quat_to_matrix,
                                 yaw_from_matrix)
        self.rclpy = rclpy
        self._q2m, self._yfm = quat_to_matrix, yaw_from_matrix
        self.R = load_level_rotation()
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("measure_yaw_align")
        self.p = None
        self.node.create_subscription(Odometry, "/Odometry", self._cb, 20)

    def _cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        xyz = self.R @ np.array([p.x, p.y, p.z])
        yaw = self._yfm(self.R @ self._q2m(q.x, q.y, q.z, q.w) @ self.R.T)
        self.p = (float(xyz[0]), float(xyz[1]), yaw)

    def record(self, seconds):
        got, last = [], None
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            if self.p is not None and self.p is not last:
                got.append((time.monotonic(), *self.p))
                last = self.p
        return np.array(got, dtype=float) if got else np.zeros((0, 4))


def main():
    cfg = load_config()
    bus = open_smbus(int(cfg["i2c_bus"]))
    board = HiwonderEMM(bus, int(cfg["address"]))
    board.set_motor_type(MOTOR_TYPE_JGB37_520)
    board.set_encoder_polarity(int(cfg["encoder_polarity"]))
    time.sleep(0.2)
    ch_l, ch_r = int(cfg["channels"]["left"]), int(cfg["channels"]["right"])
    sg_l, sg_r = int(cfg["signs"]["left"]), int(cfg["signs"]["right"])

    try:
        pose = PoseReader()
    except Exception as e:                                   # noqa: BLE001
        print(f"could not start the pose reader: {e}\nIs FAST-LIO running?")
        return 1

    print(f"Clear about 2 m AHEAD. The tank drives straight for {DRIVE_S:.0f} s.")
    print("No policy involved - both wheels are commanded at the same speed.")
    input("press Enter to start ")

    pose.record(1.0)
    if pose.p is None:
        print("no /Odometry. Is FAST-LIO running?")
        return 1

    try:
        v = [0, 0, 0, 0]
        v[ch_l] = DRIVE_CMD * sg_l
        v[ch_r] = DRIVE_CMD * sg_r
        board.set_speed(v)
        time.sleep(0.8)                       # skip the startup transient
        S = pose.record(DRIVE_S)
    finally:
        board.stop()

    if len(S) < 15:
        print(f"only {len(S)} poses, not enough")
        return 1

    x, y, yaw = S[:, 1], S[:, 2], np.unwrap(S[:, 3])
    dist = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    print(f"\n  {len(S)} poses, travelled {dist:.3f} m")

    # Sanity gate. FAST-LIO can diverge outright - typically after fast pivots,
    # where rotation within a single 12 Hz scan defeats the matcher and the IMU
    # integration runs away. It keeps publishing, so the numbers look like data.
    plausible = 0.36 * (DRIVE_S + 1.0) * 1.5
    if dist > plausible:
        print(f"\n  FAST-LIO HAS DIVERGED. {dist:.1f} m in {DRIVE_S:.0f} s is")
        print(f"  impossible; this tank tops out at 0.36 m/s (max ~{plausible:.1f} m).")
        print("  Restart FAST-LIO and re-run:")
        print("    ros2 launch fast_lio mapping.launch.py "
              "config_file:=unilidar_l2.yaml rviz:=false")
        return 1
    if dist < 0.3:
        print("  barely moved; check the motors and re-run")
        return 1

    # Course over ground: straight-line direction from start to finish, plus a
    # least-squares line through the path as a cross-check.
    course_ends = math.atan2(y[-1] - y[0], x[-1] - x[0])
    vx, vy = x - x.mean(), y - y.mean()
    course_fit = 0.5 * math.atan2(2 * np.sum(vx * vy),
                                  np.sum(vx * vx) - np.sum(vy * vy))
    # resolve the 180 deg ambiguity of the line fit
    if math.cos(course_fit - course_ends) < 0:
        course_fit += math.pi

    yaw_mean = float(np.mean(yaw))
    yaw_drift = float(math.degrees(yaw[-1] - yaw[0]))

    def wrap_deg(a):
        return math.degrees(math.atan2(math.sin(a), math.cos(a)))

    off_ends = wrap_deg(course_ends - yaw_mean)
    off_fit = wrap_deg(course_fit - yaw_mean)

    print(f"  reported yaw: mean {math.degrees(yaw_mean):+.2f} deg, "
          f"drift over the run {yaw_drift:+.2f} deg")
    print(f"  course over ground: {math.degrees(course_ends):+.2f} deg "
          f"(endpoints), {math.degrees(course_fit):+.2f} deg (line fit)")
    print(f"\n  COURSE MINUS YAW: {off_ends:+.2f} deg (endpoints), "
          f"{off_fit:+.2f} deg (line fit)")

    print("\n  interpretation:")
    if abs(yaw_drift) > 8.0:
        print(f"    Yaw drifted {yaw_drift:+.1f} deg while both wheels were")
        print("    commanded equally: the tank PULLS to one side mechanically.")
        print("    Track tension or motor mismatch. The offset below is then")
        print("    contaminated; fix the pull first.")
    else:
        print(f"    Yaw held to {yaw_drift:+.1f} deg, so the tank drove straight.")
        if abs(off_fit) < 3.0:
            print("    Course matches heading: the LiDAR is square to the tank.")
            print("    No yaw correction needed.")
        else:
            print(f"    Course differs from heading by {off_fit:+.1f} deg with")
            print("    no drift, which is a LiDAR YAW MOUNTING OFFSET. Every ray")
            print("    and the robot's 'forward' are rotated by this much.")

    # THE KEY THE LOADER ACTUALLY READS, and it was missing.
    #
    # `sensor_geom.load_yaw_offset` does `float(cal["yaw_offset_rad"])`. This
    # script used to write only the three diagnostic keys below, so running it
    # OVERWROTE the calibration with a file the loader could not read and the
    # next launch died on a bare KeyError - after the old value had already
    # been destroyed. The one tool that fixes the calibration was the one tool
    # that broke it.
    #
    # The line fit is the value carried forward: it uses every pose rather
    # than two, so a single bad endpoint cannot move it.
    #
    # ONE RUN IS ONE DRAW. Previous runs are carried forward in `runs_deg` and
    # the offset is the MEAN over all of them, which is how the 2026-08-20
    # file with its six runs was built by hand. Re-run this three or four
    # times and watch `spread_deg`; if it is wider than about 1 deg the tank
    # was not driving straight and the runs are contaminated.
    prev, runs = {}, []
    try:
        with open(OUT, "r", encoding="utf-8") as f:
            prev = json.load(f)
        runs = [float(v) for v in prev.get("runs_deg", [])]
    except (FileNotFoundError, ValueError, TypeError):
        pass
    if prev:
        bak = OUT + ".bak"
        with open(bak, "w", encoding="utf-8") as f:
            json.dump(prev, f, indent=2)
            f.write("\n")
        print(f"\n  previous calibration backed up to {bak}")
        if runs:
            print(f"  carrying forward {len(runs)} earlier run(s): "
                  + ", ".join(f"{v:+.2f}" for v in runs))
            print("  DELETE tank_yaw_align.json first if the mount has been")
            print("  disturbed since those runs - they are then stale, and")
            print("  averaging them in hides the change you are looking for.")
    runs.append(round(off_fit, 3))
    mean_deg = sum(runs) / len(runs)
    spread = (max(runs) - min(runs)) if len(runs) > 1 else 0.0

    out = {
        "yaw_offset_deg": round(mean_deg, 3),
        "yaw_offset_rad": round(math.radians(mean_deg), 6),
        "runs_deg": runs,
        "spread_deg": round(spread, 3),
        "course_minus_yaw_deg_endpoints": round(off_ends, 3),
        "course_minus_yaw_deg_linefit": round(off_fit, 3),
        "yaw_drift_deg": round(yaw_drift, 3),
        "distance_m": round(dist, 4),
        "samples": int(len(S)),
        "drive_cmd": DRIVE_CMD,
        "note": ("course-over-ground minus reported yaw, open-loop straight "
                 "runs. ADD yaw_offset_rad to the reported yaw to get the "
                 "chassis heading. Written by measure_yaw_align.py."),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"\n  WROTE {OUT}")
    print(f"  yaw_offset_deg {mean_deg:+.2f} over {len(runs)} run(s), "
          f"spread {spread:.2f} deg")
    if len(runs) > 1 and spread > 1.5:
        print("  SPREAD IS WIDE. Treat this as one draw, not a measurement,")
        print("  and re-run until it settles.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
