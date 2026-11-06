"""sign_host.py - the arm and finger signs, on the AMR, telling the AMR what to do.

    # on the Jetson, after `./run_tank.sh --lidar mid360 --drive` is up:
    cd /mnt/ssd/Megatron
    /mnt/ssd/vision_venv/bin/python d455_vision/sign_host.py              # signs drive the AMR
    /mnt/ssd/vision_venv/bin/python d455_vision/sign_host.py --dry-run    # read signs, send nothing
    /mnt/ssd/vision_venv/bin/python d455_vision/sign_host.py --log        # also keep every reading

WHAT THIS IS. The same pipeline `live_gestures.py` runs on the Mac, frame for
frame: the robot's pose model and `gesture_vocab.classify` for the arms, the
MediaPipe hand model with wrist close-ups and `hand_signs` for the fingers,
`hand_signs.merge` and `Bridge`, and `gesture_vocab.GestureTracker` for the
dwell. A fired sign goes into `gesture_mission.GestureMission`, the robot's own
state machine, which was written to be hosted and never was (CLAUDE.md 44.2).
Whatever it intends goes to the control node over its console, `/api/cmd`, the
path the browser uses. Nothing here touches the wheels, the policy or the map.

    STOP            both hands up, or an open palm raised    cancel: the AMR stops, IDLE
    FOLLOW          one hand up, or a thumbs-up              goto a point 0.65 m short of you,
                                                             re-sent every 1.5 s while you move
    SCAN_AND_STORE  arms out in a T, or a V sign             save the map
    POINT_TO_GO     one arm straight out to the side         goto the spot on the floor it points at

WHY A SEPARATE PROCESS, IN ITS OWN ENVIRONMENT. MediaPipe and onnxruntime live in
/mnt/ssd/vision_venv so they can never reach /mnt/ssd/tank_venv, which drives
the AMR (decision 28). And the control node's 50 Hz loop must never wait on a
camera (CLAUDE.md 21.4). So the node must NOT be started with `--camera local`:
only one process can open the D455, and it is this one.

THE OPERATOR STILL OUTRANKS IT. The console's STOP, the space bar and MANUAL all
win: in MANUAL or ESTOP the mission is SUSPENDED and sends nothing at all
(gesture_mission rule 5). It resumes one second after the console leaves those
modes, into ARMED or IDLE only, so it never restarts following by itself; a new
sign is needed. A STOP sign takes about 0.4 s of holding plus a frame or two, so
it is not the emergency stop. Keep the AMR in sight.

WHERE YOU ARE. The torso joints that the pose model is sure of, each looked up in
the D455's depth (point_to_go.sample_joint_depth), unprojected, and carried into
the map frame with the AMR's pose from /api/state and the camera's mount
(colour_fusion.camera_to_odom). Too close for a torso, a hand's wrist stands in.
The mount is `d455_mount.json` beside this file. FOLLOW needs it right to a few
centimetres; STOP and SCAN do not use it at all.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import cv2                           # noqa: E402
import colour_fusion as CF           # noqa: E402
import gesture_detector as GD        # noqa: E402
import gesture_mission as GM         # noqa: E402
import gesture_vocab as GV           # noqa: E402
import hand_signs as HS              # noqa: E402
import point_to_go as PG             # noqa: E402
from live_gestures import MODEL, closeup_boxes, pick_person   # noqa: E402
from tank_api import MODE_ESTOP, MODE_MANUAL                  # noqa: E402

MOUNT_PATH = os.path.join(HERE, "d455_mount.json")
CAPTURES = os.path.join(HERE, "captures")
TORSO = (GD.KP_L_SHOULDER, GD.KP_R_SHOULDER, GD.KP_L_HIP, GD.KP_R_HIP)
WRIST = 0                            # MediaPipe hand landmark 0
RESUME_AFTER_S = 1.0                 # out of MANUAL/ESTOP this long before the mission resumes
SELF_NICE = 10                       # below the control node and FAST-LIO, see main()
# Measured on the Jetson 2026-11-05, 640x480, after 5 warm-up frames: the pose
# model 38.4 ms median (p95 55) on the GPU through onnxruntime-gpu 1.24.0 from
# pypi.jetson-ai-lab.io/jp6/cu126, against 300 ms (p95 917) on the CPU; the hand
# model 121 ms (p95 150) on the CPU, where MediaPipe runs here.
STATUS_EVERY_S = 3.0
# Tried in order; USB 2 offers fewer modes, and a sign held 0.4 s needs frames
# more than pixels (d455_camera.SDK_MIN_GOOD_FPS's argument).
CAMERA_MODES = ((640, 480, 30), (640, 480, 15), (424, 240, 30))


class CameraError(RuntimeError):
    pass


class D455:
    """Colour and depth from the D455 through Intel's SDK, depth aligned to the
    colour pixels, so a keypoint's (u, v) indexes the depth image directly."""

    def __init__(self):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise CameraError(f"pyrealsense2 is not installed here: {e}") from e
        ctx = rs.context()
        devs = ctx.query_devices()
        if len(devs) == 0:
            raise CameraError("no RealSense camera found. Is the D455 plugged into the Jetson?")
        dev = devs[0]
        try:
            self.usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        except Exception:                                  # noqa: BLE001
            self.usb = "?"
        last = None
        for w, h, fps in CAMERA_MODES:
            cfg = rs.config()
            cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
            cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            pipe = rs.pipeline(ctx)
            try:
                prof = pipe.start(cfg)
            except RuntimeError as e:
                last = e
                continue
            self.pipe, self.mode = pipe, (w, h, fps)
            break
        else:
            raise CameraError(f"the D455 would start none of {CAMERA_MODES}: {last}")
        self.align = rs.align(rs.stream.color)
        self.scale = float(prof.get_device().first_depth_sensor().get_depth_scale())
        vi = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intr = CF.Intrinsics(vi.width, vi.height, vi.fx, vi.fy, vi.ppx, vi.ppy)

    def read(self):
        try:
            fs = self.align.process(self.pipe.wait_for_frames(3000))
        except RuntimeError as e:
            raise CameraError(f"frames stopped arriving: {e}") from e
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            raise CameraError("a frame set arrived without colour or depth")
        bgr = np.asanyarray(c.get_data()).copy()
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.scale
        return bgr, depth

    def close(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass


class Console:
    """The control node's console: GET /api/state, POST /api/cmd."""

    def __init__(self, base: str, token: str = ""):
        self.base = base.rstrip("/")
        self.token = token

    def _req(self, path, body=None, timeout=2.0):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("X-Tank-Token", self.token)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return json.loads(e.read() or b"{}")

    def state(self):
        return self._req("/api/state")

    def send(self, cmd):
        return self._req("/api/cmd?wait=1", cmd, timeout=4.0)


def load_mount(path: str) -> CF.CameraMount:
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    keys = ("base_x_m", "base_y_m", "base_z_m", "tilt_zero_deg")
    missing = [k for k in keys if k not in m]
    if missing:
        raise SystemExit(f"{path} lacks {missing}")
    return CF.CameraMount(base_x_m=float(m["base_x_m"]), base_y_m=float(m["base_y_m"]),
                          base_z_m=float(m["base_z_m"]),
                          pan_zero_deg=float(m.get("pan_zero_deg", 0.0)),
                          tilt_zero_deg=float(m["tilt_zero_deg"]),
                          calibrated=bool(m.get("calibrated", False)))


def person_in_odom(pose, hands, depth, intr, mount, tank_pose):
    """((x, y) in the map frame, how it was found) or (None, why not)."""
    pts = []
    if pose is not None:
        for k in TORSO:
            if pose.conf[k] >= GD.KP_CONF_MIN and bool(pose.in_frame[k]):
                u, v = float(pose.xy[k][0]), float(pose.xy[k][1])
                jd = PG.sample_joint_depth(depth, u, v, name=GD.KEYPOINT_NAMES[k])
                if jd.ok:
                    pts.append(PG.unproject_pixel(intr, u, v, jd.median_m))
    how = f"{len(pts)} torso joints"
    if not pts:
        for h in hands:
            u, v = float(h.image_xy[WRIST][0]), float(h.image_xy[WRIST][1])
            if 0 <= u < intr.width and 0 <= v < intr.height:
                jd = PG.sample_joint_depth(depth, u, v, name="wrist")
                if jd.ok:
                    pts.append(PG.unproject_pixel(intr, u, v, jd.median_m))
        how = f"{len(pts)} wrists, no torso"
    if not pts:
        return None, "no depth on the torso or a wrist"
    R, t = CF.camera_to_odom(tank_pose, mount)
    P = np.array([R @ np.asarray(p, dtype=np.float64) + t for p in pts])
    return (float(np.median(P[:, 0])), float(np.median(P[:, 1]))), how


def main() -> int:
    ap = argparse.ArgumentParser(description="The arm and finger signs, driving the AMR.")
    ap.add_argument("--console", default="http://127.0.0.1:8080",
                    help="the control node's console (run_tank.sh's --port)")
    ap.add_argument("--token", default="", help="the console's --token, if it has one")
    ap.add_argument("--mount", default=MOUNT_PATH, help="where the D455 sits on the AMR")
    ap.add_argument("--dry-run", action="store_true",
                    help="read signs and print what the mission would send, send nothing")
    ap.add_argument("--no-hands", action="store_true", help="arm signs only")
    ap.add_argument("--log", action="store_true", help="every reading into captures/signs_*.jsonl")
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = never)")
    a = ap.parse_args()

    mount = load_mount(a.mount) if os.path.exists(a.mount) else None
    if mount is None:
        print(f"[mount] no {a.mount}: STOP and SCAN work, FOLLOW and POINT do not, "
              "because where you are cannot be put on the map without it")
    else:
        print(f"[mount] {a.mount}: {mount.base_x_m:+.3f} m ahead, {mount.base_y_m:+.3f} left, "
              f"{mount.base_z_m:.3f} up, tilted {mount.tilt_zero_deg:.1f} deg down"
              + ("" if mount.calibrated else " (tape, not calibrated)"))

    console = Console(a.console, a.token)
    try:
        st = console.state()
    except OSError as e:
        print(f"[console] nothing at {a.console}: {e}. Start run_tank.sh first.")
        return 2
    print(f"[console] {a.console}: mode {st.get('mode')}, lidar {st.get('lidar')}")
    if st.get("lidar") is False:
        print("[console] the node runs with NO LiDAR, so it refuses goals: FOLLOW and POINT "
              "will be refused, STOP still cancels. Start it with --lidar mid360.")

    # SECOND IN LINE FOR THE CPU. The Orin has 6 cores and the control node's
    # 50 Hz loop and FAST-LIO share them with this; drives whose loop stalled to
    # 21-31 Hz were the bad ones (tank_api's model_4000 record). MediaPipe's hand
    # model runs on the CPU (121 ms median, measured on this Jetson), so this
    # process yields whenever they compete.
    try:
        os.nice(SELF_NICE)
    except OSError:
        pass
    providers = ["CPUExecutionProvider"]
    try:
        import onnxruntime
        onnxruntime.set_default_logger_severity(3)
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except ImportError:
        pass
    det = GD.make_pose_detector(MODEL, backend="onnx", providers=providers)
    print(f"[pose] model loaded ({'GPU' if len(providers) > 1 else 'CPU ONLY: about 300 ms a frame on the Jetson, install onnxruntime-gpu'})",
          flush=True)
    hd = None
    if not a.no_hands:
        from hand_detector import HandDetector
        hd = HandDetector()
        print("[hands] model loaded", flush=True)
    cam = D455()
    print(f"[camera] D455 on USB {cam.usb}, {cam.mode[0]}x{cam.mode[1]} at {cam.mode[2]} fps, "
          f"fx {cam.intr.fx:.1f}", flush=True)

    tracker = GV.GestureTracker()
    bridge = HS.Bridge()
    mission = GM.GestureMission()
    log = None
    if a.log:
        os.makedirs(CAPTURES, exist_ok=True)
        path = os.path.join(CAPTURES, f"signs_{dt.datetime.now():%Y%m%d-%H%M%S}.jsonl")
        log = open(path, "w")
        print(f"[log] {path}")

    times = collections.deque(maxlen=30)
    last_status, n = 0.0, 0
    out_of_operator_since = None
    goal_failed, goal_reason = False, ""
    print("\nREADY. Signs are read now. Ctrl-C stops this program (the AMR keeps its"
          " current goal; use STOP first).\n", flush=True)
    try:
        while True:
            bgr, depth = cam.read()
            now = time.monotonic()
            times.append(now)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            poses = det.detect(rgb)
            pose = pick_person(poses)
            reading = GV.classify(pose, fx=cam.intr.fx, frame_width_px=bgr.shape[1])
            hands, hreads = [], []
            if hd is not None:
                hands = hd.detect(rgb, now)
                boxes = closeup_boxes(pose, reading, hands)
                if boxes:
                    hands = hands + hd.detect_in_boxes(rgb, boxes)
                hreads = [HS.classify_hand(h) for h in hands]
            merged = bridge.update(now, HS.merge(reading, hreads))
            ev = tracker.update(now, merged)
            detect_ms = (time.perf_counter() - t0) * 1000.0

            try:
                st = console.state()
            except OSError as e:
                print(f"[console] lost: {e}; sending nothing until it is back", flush=True)
                time.sleep(0.5)
                continue
            p = st.get("pose") or {}
            tank_pose = (float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("yaw", 0.0)))
            mode = str(st.get("mode", ""))
            note = str(st.get("note", ""))

            person, how = (None, "no mount")
            if mount is not None:
                person, how = person_in_odom(pose, hands, depth, cam.intr, mount, tank_pose)
            point = None
            if ev.fired and ev.command == GV.C_POINT_TO_GO and mount is not None:
                point = PG.point_goal(pose, merged.side or reading.side, depth, cam.intr,
                                      tank_pose, mount=mount)

            operator = mode in (MODE_MANUAL, MODE_ESTOP)
            if mission.suspended and not operator:
                out_of_operator_since = out_of_operator_since or now
                if now - out_of_operator_since >= RESUME_AFTER_S:
                    mission.resume()
                    print(f"[mission] resumed: the console left MANUAL/ESTOP ({mode})", flush=True)
            else:
                out_of_operator_since = None

            obs = GM.Observation(
                t=now, mode=mode, estopped=(mode == MODE_ESTOP),
                tank_xy=tank_pose[:2], event=ev, person_xy=person, point=point,
                arrived=(note == "arrived"), goal_failed=goal_failed,
                goal_reason=goal_reason, stalled=note.startswith("stalled"))
            goal_failed, goal_reason = False, ""
            intent = mission.step(obs)
            cmd = GM.to_command(intent)

            if ev.fired:
                print(f"{dt.datetime.now():%H:%M:%S}  SIGN  {ev.command:15s} from {merged.rule:20s}"
                      f" person {('%.2f, %.2f' % person) if person else 'not placed'} ({how})",
                      flush=True)
            if cmd is not None:
                if a.dry_run:
                    print(f"{dt.datetime.now():%H:%M:%S}  WOULD SEND {cmd}  "
                          f"[{intent.note or intent.reason}]", flush=True)
                else:
                    ack = console.send(cmd)
                    ok = bool(ack.get("ok"))
                    print(f"{dt.datetime.now():%H:%M:%S}  SENT  {cmd} -> "
                          f"{'ok' if ok else 'REFUSED: ' + str(ack.get('reason'))}", flush=True)
                    if not ok and cmd.get("cmd") == "goto":
                        goal_failed, goal_reason = True, str(ack.get("reason"))
            if log:
                log.write(json.dumps({
                    "t": round(now, 3), "fired": ev.command if ev.fired else "",
                    "reading": merged.command if merged.ok else f"none: {merged.reason}",
                    "rule": merged.rule, "hands": [hr.sign for hr in hreads if hr.ok],
                    "person": person, "how": how, "mode": mode, "state": mission.state,
                    "intent": intent.as_dict(), "sent": cmd, "detect_ms": round(detect_ms, 1),
                }) + "\n")
            if now - last_status >= STATUS_EVERY_S:
                fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                print(f"  [{fps:4.1f} fps, detect {detect_ms:5.0f} ms]  mission {mission.state:10s}"
                      f" AMR {mode:7s} {note[:24]:24s} seeing: "
                      f"{merged.command if merged.ok else merged.reason}", flush=True)
                last_status = now
            n += 1
            if a.frames and n >= a.frames:
                break
    except KeyboardInterrupt:
        pass
    except CameraError as e:
        print(f"[camera] {e}")
        return 2
    finally:
        cam.close()
        if hd is not None:
            hd.close()
        if log:
            log.close()
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
