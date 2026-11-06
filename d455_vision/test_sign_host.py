"""test_sign_host.py - sign_host.py without a camera, a model or a robot.

    cd d455_vision
    .venv/bin/python test_sign_host.py

1. Where a person is put on the map, against arithmetic done by hand: the torso
   joints, the wrist when there is no torso, and nothing when there is no depth.
2. What reaches the console: FOLLOW sends a goal 0.65 m short of the person,
   STOP sends cancel, MANUAL sends nothing at all, --dry-run sends nothing.
"""

import io
import json
import math
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import colour_fusion as CF          # noqa: E402
import gesture_detector as GD       # noqa: E402
import gesture_vocab as GV          # noqa: E402
import hand_signs as HS             # noqa: E402
import sign_host as SH              # noqa: E402

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    PASS += bool(ok)
    FAIL += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"\n         {detail}" if detail else ""))


W, H = 640, 480
INTR = CF.Intrinsics(W, H, 600.0, 600.0, W / 2, H / 2)
MOUNT = CF.CameraMount(base_x_m=0.10, base_y_m=0.0, base_z_m=0.30, tilt_zero_deg=0.0)


def pose_at(u, v, conf=0.9):
    xy = np.zeros((17, 2), np.float32)
    c = np.zeros(17, np.float32)
    for k in SH.TORSO:
        xy[k] = (u, v)
        c[k] = conf
    return GD.PoseDetection(xy=xy, conf=c, in_frame=np.ones(17, bool), box=(0, 0, W, H), score=0.9)


def test_geometry():
    print("\n1. where the person is put")
    depth = np.full((H, W), 2.0, np.float32)
    # Principal point at 2.0 m is straight ahead along the optical axis: 2.0 m in
    # front of the lens, which is 0.10 m ahead of the turning point. With the AMR
    # at (1, 2) facing +y (yaw 90 deg), ahead is +y: the person is at (1.0, 4.1).
    xy, how = SH.person_in_odom(pose_at(W / 2, H / 2), [], depth, INTR, MOUNT,
                                (1.0, 2.0, math.pi / 2))
    check("torso straight ahead lands 2.1 m ahead of the AMR, in the map frame",
          xy is not None and abs(xy[0] - 1.0) < 0.01 and abs(xy[1] - 4.1) < 0.01,
          f"{xy} from {how}")
    # 60 px right of centre at 2.0 m is 0.2 m to the camera's right: the AMR's
    # right, which facing +y is +x.
    xy, how = SH.person_in_odom(pose_at(W / 2 + 60, H / 2), [], depth, INTR, MOUNT,
                                (1.0, 2.0, math.pi / 2))
    check("to the camera's right is to the AMR's right",
          xy is not None and abs(xy[0] - 1.2) < 0.01 and abs(xy[1] - 4.1) < 0.01, f"{xy}")
    hand = HS.Hand(image_xy=np.tile([[W / 2, H / 2]], (21, 1)).astype(np.float32))
    xy, how = SH.person_in_odom(None, [hand], depth, INTR, MOUNT, (0.0, 0.0, 0.0))
    check("too close for a torso, the wrist stands in",
          xy is not None and abs(xy[0] - 2.1) < 0.01 and "wrist" in how, f"{xy} {how}")
    xy, how = SH.person_in_odom(pose_at(W / 2, H / 2), [], np.zeros((H, W), np.float32),
                                INTR, MOUNT, (0.0, 0.0, 0.0))
    check("no depth, no position: never a guess", xy is None, how)
    xy, how = SH.person_in_odom(pose_at(W / 2, H / 2, conf=0.05), [], depth, INTR, MOUNT,
                                (0.0, 0.0, 0.0))
    check("joints the model is unsure of are not used", xy is None, how)


class FakeCam:
    def __init__(self):
        self.usb, self.mode, self.intr = "test", (W, H, 30), INTR

    def read(self):
        return np.zeros((H, W, 3), np.uint8), np.full((H, W), 2.0, np.float32)

    def close(self):
        pass


class FakeDet:
    def detect(self, rgb):
        return [pose_at(W / 2, H / 2)]


def run_host(script, mode="IDLE", extra=()):
    """Run main() for len(script) frames; script[i] is the command fired on frame i or ''."""
    sent = []

    class FakeConsole:
        def __init__(self, *a, **k):
            pass

        def state(self):
            return {"mode": mode, "pose": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "lidar": True, "note": ""}

        def send(self, cmd):
            sent.append(cmd)
            return {"ok": True}

    frame = {"i": 0}

    def tracker_update(self, t, reading):
        c = script[frame["i"]] if frame["i"] < len(script) else ""
        frame["i"] += 1
        return GV.GestureEvent(command=c or GV.C_NONE, fired=bool(c), held_s=0.9 if c else 0.0)

    saved = (SH.D455, SH.Console, GD.make_pose_detector, GV.GestureTracker.update)
    SH.D455, SH.Console = FakeCam, FakeConsole
    GD.make_pose_detector = lambda *a, **k: FakeDet()
    GV.GestureTracker.update = tracker_update
    with tempfile.TemporaryDirectory() as tmp:
        mount = os.path.join(tmp, "m.json")
        json.dump({"base_x_m": 0.10, "base_y_m": 0.0, "base_z_m": 0.30, "tilt_zero_deg": 0.0},
                  open(mount, "w"))
        sys.argv = ["sign_host.py", "--mount", mount, "--no-hands",
                    "--frames", str(len(script)), *extra]
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                rc = SH.main()
        finally:
            SH.D455, SH.Console, GD.make_pose_detector, GV.GestureTracker.update = saved
    return rc, sent, buf.getvalue()


def test_console():
    print("\n2. what reaches the console")
    rc, sent, out = run_host(["", GV.C_FOLLOW, "", "", GV.C_STOP, ""])
    gotos = [c for c in sent if c.get("cmd") == "goto"]
    # Person straight ahead at 2.0 + 0.10 = 2.1 m; the goal is 0.65 m short of them.
    check("FOLLOW sends one goal, 0.65 m short of the person",
          rc == 0 and len(gotos) == 1 and abs(gotos[0]["x"] - 1.45) < 0.01
          and abs(gotos[0]["y"]) < 0.01, f"rc {rc}, sent {sent}")
    check("STOP sends cancel, after the goal",
          bool(sent) and sent[-1] == {"cmd": "cancel"}, f"{sent}")
    rc, sent, out = run_host(["", GV.C_FOLLOW, GV.C_STOP], mode="MANUAL")
    check("in MANUAL nothing at all is sent, not even a cancel", sent == [], f"{sent}")
    rc, sent, out = run_host(["", GV.C_FOLLOW, "", GV.C_STOP], extra=("--dry-run",))
    check("--dry-run sends nothing, and says what it would have",
          sent == [] and "WOULD SEND" in out, f"{sent}")


if __name__ == "__main__":
    test_geometry()
    test_console()
    print(f"\n{PASS} of {PASS + FAIL} passed")
    sys.stdout.flush()
    os._exit(0 if FAIL == 0 else 1)
