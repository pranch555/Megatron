"""live_gestures.py - the robot's own arm signs, run live on the D455 on this Mac.

    cd d455_vision
    .venv/bin/python live_gestures.py                  # a window: q quits, s saves, r turns 180, m mirror
    .venv/bin/python live_gestures.py --rotate 180     # the camera is mounted upside down
    .venv/bin/python live_gestures.py --log            # every reading into captures/gestures_*.jsonl
    .venv/bin/python live_gestures.py --image x.jpg --frames 20 --no-window   # a still photo, no camera
    sudo .venv/bin/python live_gestures.py --source sdk    # colour through Intel's SDK (see below)

TWO WAYS TO THE COLOUR PICTURE (`d455_camera.py` has the detail). The webcam
route needs no password but only works while macOS has attached to the D455's
colour half; after a replug it sometimes attaches to the depth half instead.
The SDK route reads colour directly whatever macOS did, and also hands the
classifier the lens's real focal length instead of a nominal one, but it
needs sudo on macOS. `--source auto` picks the SDK when run as root.

NOTHING HERE DECIDES A SIGN. The detector and the rules are the repo's own
`gesture_detector.py` (YOLO11-pose through onnxruntime) and `gesture_vocab.py`
(`classify` and `GestureTracker`), imported from the repo root UNCHANGED, so
what is proved here is what the robot will run. This file only adds what a
laptop needs: a camera, a picture and a log. If a sign misbehaves, the fix
belongs in `gesture_vocab.py` and its tests, not here.

THE FOUR SIGNS, from `gesture_vocab.py`'s table, said from the signer's side:

    STOP            both hands up, wrists well above the shoulders
    SCAN_AND_STORE  both arms straight out to the sides, level (a T)
    FOLLOW          one hand up, the other arm down by the side
    POINT_TO_GO     one arm straight out to the side, the other down

AND THE FINGER SIGNS, from `hand_signs.py`, for when you are too close for
the camera to see your arms and shoulders (roughly inside 1.2 m; hands read
out to roughly 1.5 m, both estimates, neither measured):

    OPEN_PALM       all four fingers straight            STOP
    THUMB_UP        fist, thumb pointing up              FOLLOW
    VICTORY         index and middle up, others curled   SCAN_AND_STORE
    FIST, POINTING, THUMB_DOWN are shown and command nothing.

Arms and hands are read on every frame and merged by `hand_signs.merge`: a
STOP from either wins at once; otherwise the two must agree, and two
different commands are refused, never picked between.

A sign must be HELD before it fires: 0.4 s for STOP, 0.8 s for the rest
(`GV.STOP_DWELL_S`, `GV.GESTURE_DWELL_S`). It then fires ONCE and cannot fire
again until something else has been held for 0.4 s (`GV.RELEASE_S`). The
tracker is given `time.monotonic()`, and its dwell is in seconds, so a laptop
running faster than the robot's 5 Hz waits the same time, not fewer frames.

WHAT THE PICTURE SHOWS. Beside each confident shoulder are the classifier's
own thresholds, drawn from its constants rather than re-derived: two
horizontal lines at `GV.RAISE_FRAC` shoulder widths above and below it (a
wrist past the top line is UP, past the bottom one is DOWN, between them is
LEVEL), and one vertical line `GV.POINT_LATERAL_FRAC` shoulder widths
outboard (a wrist past it is OUT). Joints the model is sure of are green and
the rest red; a red joint is why a sign is refused, and the refusal says which.

THE MIRROR. The window is mirrored like a bathroom mirror, so a raised right
hand is on the right of the screen. The detector always gets the un-mirrored
frame, which is what the robot's camera sees; `left` and `right` in every
reading are the SIGNER's own.

WHICH PERSON. The biggest box, which is usually the nearest. No robot code
chooses yet, because nothing has run live before; this is a laptop choice
and it is stated here so nobody mistakes it for a decision about the robot.

THE MODEL is `models/yolo11s-pose.onnx`, not in git. Made 2026-11-05 with
ultralytics 8.4.203 using the export line in `gesture_detector.py`'s header,
sha256 0a051ee1cbfb077a3933c3b028cd8849c8b0efc01ee462c2466c4e5431d9bf1c.
`gesture_detector`'s ONNX decode was checked against ultralytics' own decode
of the same file on its two sample photos: worst confident keypoint gap
0.5 px. That check also found the repo's ULTRALYTICS backend hands
ultralytics RGB where it expects BGR (up to 108 px off); it is not used here.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import faulthandler
import json
import os
import sys
import time

# A crash inside native code (Intel's SDK, OpenCV's window, onnxruntime) kills
# the process with "segmentation fault" and nothing else; the first sudo run
# on 2026-11-05 did exactly that. This prints the Python line it died on.
faulthandler.enable()

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)          # the robot's gesture code, imported unchanged

import gesture_detector as GD     # noqa: E402
import gesture_vocab as GV        # noqa: E402

import d455_camera as CAM         # noqa: E402
import hand_detector as HD        # noqa: E402  (MediaPipe itself is only imported by HandDetector)
import hand_signs as HS           # noqa: E402

MODEL = os.path.join(HERE, "models", "yolo11s-pose.onnx")
CAPTURES = os.path.join(HERE, "captures")
PROVIDERS = {"cpu": ["CPUExecutionProvider"],
             "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"]}
WINDOW = "D455 signs"
PANEL_H = 196
FIRED_SHOW_S = 1.5                # how long the big banner stays after a sign fires

SKELETON = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
            ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
            ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
            ("nose", "left_eye"), ("nose", "right_eye"),
            ("left_eye", "left_ear"), ("right_eye", "right_ear")]
SKELETON_IDX = [(GD.KEYPOINT_NAMES.index(a), GD.KEYPOINT_NAMES.index(b)) for a, b in SKELETON]

# BGR
COLOUR = {GV.C_STOP: (40, 40, 230), GV.C_FOLLOW: (60, 200, 60),
          GV.C_SCAN_AND_STORE: (230, 200, 40), GV.C_POINT_TO_GO: (200, 80, 220),
          GV.C_LOCK: (0, 170, 255), GV.C_NONE: (170, 170, 170)}
# Every command gesture_vocab can return needs a colour, or the first frame that
# reads it raises KeyError mid-session. LOCK arrived from the vision branch on the
# 2026-11-12 merge and did exactly that, so a new command now fails here, at import.
assert set(GV.COMMANDS) <= set(COLOUR), sorted(set(GV.COMMANDS) - set(COLOUR))
OK_JOINT, BAD_JOINT, BAND = (80, 220, 80), (60, 60, 230), (255, 255, 255)

PLAIN_REASON = {
    GV.R_NO_PERSON: "nobody seen",
    GV.R_LOW_CONF: "can't see these joints clearly",
    GV.R_OFF_FRAME: "part of you is out of the picture",
    GV.R_TOO_FAR: "too far away",
    GV.R_DEGENERATE: "the skeleton came out wrong",
    GV.R_TILTED: "shoulders not level: face the camera, stand straight",
    GV.R_NO_RULE: "standing fine, but this pose is not one of the four signs",
}
HAND_PLAIN = {
    HS.R_NO_HAND: "no hand seen",
    HS.R_TOO_SMALL: "hand too small",
    HS.R_UNCLEAR: "fingers half bent",
    HS.R_THUMB: "thumb unclear",
    HS.R_NO_SIGN: "not one of the signs",
    HS.R_NOT_RAISED: "open hand, but not raised",
}
HAND_SIGN_NO_CMD = (235, 235, 235)     # a recognised sign that commands nothing
HAND_REFUSED = (200, 160, 90)


# -- drawing ---------------------------------------------------------------

def _text(img, s, org, scale=0.6, colour=(255, 255, 255), thick=1):
    """Text with a dark edge so it reads on any background. The edge is the
    same text at the SAME thickness, nudged 2 px four ways. A thicker black
    copy underneath, the obvious way, left ghost letters past the end of each
    line: OpenCV 5 sets thicker text wider (at scale 0.55, 430 px at
    thickness 1 and 458 at 2 or more, measured 2026-11-05)."""
    x, y = org
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def _p(xy):
    return int(round(float(xy[0]))), int(round(float(xy[1])))


def draw_person(img, pose: GD.PoseDetection, reading: GV.GestureReading):
    """Skeleton, joints and the threshold lines, on the UN-mirrored frame."""
    ok = pose.conf >= GD.KP_CONF_MIN
    col = COLOUR[reading.command]
    x0, y0, x1, y1 = (int(v) for v in pose.box)
    cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
    for a, b in SKELETON_IDX:
        if ok[a] and ok[b]:
            cv2.line(img, _p(pose.xy[a]), _p(pose.xy[b]), col, 3, cv2.LINE_AA)
    for k in range(GD.N_KEYPOINTS):
        cv2.circle(img, _p(pose.xy[k]), 5, OK_JOINT if ok[k] else BAD_JOINT, -1, cv2.LINE_AA)

    sw = reading.shoulder_px
    ls, rs = GD.KP_L_SHOULDER, GD.KP_R_SHOULDER
    if not (np.isfinite(sw) and ok[ls] and ok[rs]):
        return
    for k, other in ((ls, rs), (rs, ls)):
        sx, sy = (float(v) for v in pose.xy[k])
        out = 1.0 if sx >= float(pose.xy[other][0]) else -1.0      # away from the other shoulder
        reach = 1.6 * sw
        for dy in (-GV.RAISE_FRAC * sw, GV.RAISE_FRAC * sw):
            cv2.line(img, _p((sx, sy + dy)), _p((sx + out * reach, sy + dy)), BAND, 1, cv2.LINE_AA)
        xo = sx + out * GV.POINT_LATERAL_FRAC * sw
        cv2.line(img, _p((xo, sy - 1.2 * sw)), _p((xo, sy + 1.2 * sw)), BAND, 1, cv2.LINE_AA)


def draw_hand(img, hand: HS.Hand, hr: HS.HandReading):
    """The hand's 21 points, on the UN-mirrored frame. Returns (x, y, label)
    for the caller to write AFTER mirroring, so the words do not come out
    backwards."""
    if hr.command != GV.C_NONE:
        col = COLOUR[hr.command]
    elif hr.sign != HS.S_NONE:
        col = HAND_SIGN_NO_CMD
    else:
        col = HAND_REFUSED
    xy = hand.image_xy
    for a, b in HS.HAND_EDGES:
        cv2.line(img, _p(xy[a]), _p(xy[b]), col, 2, cv2.LINE_AA)
    for k in range(HS.N_HAND_POINTS):
        cv2.circle(img, _p(xy[k]), 3, col, -1, cv2.LINE_AA)
    label = hr.sign if hr.sign != HS.S_NONE else ""
    x, y = _p(xy[HS.WRIST])
    return x, y + 22, label, col


def _arms_words(r: GV.GestureReading) -> str:
    if r.command != GV.C_NONE:
        return r.command
    why = PLAIN_REASON.get(r.reason, r.reason or "")
    if r.detail and r.reason not in (GV.R_NO_PERSON, GV.R_NO_RULE):
        why = f"{why}: {r.detail}"
    return why


def _hand_words(hr: HS.HandReading) -> str:
    if hr.sign != HS.S_NONE:
        return f"{hr.sign} -> {hr.command}" if hr.command != GV.C_NONE else f"{hr.sign} (no command)"
    w = HAND_PLAIN.get(hr.reason, hr.reason)
    return f"{w}: {hr.detail}" if hr.detail else w


def _arm_words(m: GV.ArmMeasures) -> str:
    if not np.isfinite(m.raise_frac):
        return "not measured"
    words = ["UP" if m.up else "DOWN" if m.down else "level"]
    if m.out:
        words.append("out")
    if m.have_elbow and np.isfinite(m.elbow_deg):
        words.append(f"{'straight' if m.straight else 'bent'} {m.elbow_deg:.0f} deg")
    return ", ".join(words)


def draw_panel(img, merged, body, hreads, ev, stats, last_fire, now, rotate, mirror):
    """Everything that is text, on the frame AFTER any mirroring. `merged` is
    what the tracker was given; `body` and `hreads` are the two sources."""
    h, w = img.shape[:2]
    # see-through, because STOP puts both hands exactly where this panel sits
    shade = img.copy()
    cv2.rectangle(shade, (0, 0), (w, PANEL_H), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.55, img, 0.45, 0, dst=img)
    if merged.command != GV.C_NONE:
        head = f"SIGN: {merged.command}"
        _text(img, head, (14, 36), 1.0, COLOUR[merged.command], 2)
        hw = cv2.getTextSize(head, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
        _text(img, f"from {merged.rule}", (14 + hw + 14, 34), 0.55, (220, 220, 220))
    else:
        _text(img, "no sign", (14, 36), 1.0, COLOUR[GV.C_NONE], 2)
        if merged.reason == HS.R_DISAGREE:
            _text(img, f"arms and hand disagree: {merged.detail}"[:110], (150, 34), 0.55, (90, 180, 255))

    _text(img, f"arms: {_arms_words(body)}"[:120], (14, 62), 0.55)
    if hreads is None:
        hand_txt = "off (--no-hands)"
    elif not hreads:
        hand_txt = "no hand seen"
    else:
        hand_txt = "  |  ".join(_hand_words(r) for r in hreads)
    _text(img, f"hand: {hand_txt}"[:120], (14, 84), 0.55)

    if ev.command != GV.C_NONE and ev.needed_s > 0:
        frac = min(1.0, ev.held_s / ev.needed_s)
        latched = ev.latched == ev.command and not ev.fired
        cv2.rectangle(img, (14, 96), (14 + 300, 112), (90, 90, 90), 1)
        cv2.rectangle(img, (14, 96), (14 + int(300 * frac), 112), COLOUR[ev.command], -1)
        label = ("already fired, let go of it to fire again" if latched
                 else f"hold {ev.held_s:.1f} / {ev.needed_s:.1f} s")
        _text(img, label, (326, 110), 0.55)

    arms = body.arms or {}
    for i, side in enumerate(GD.SIDES):
        if side in arms:
            _text(img, f"your {side} arm: {_arm_words(arms[side])}", (14, 136 + 22 * i), 0.55)
    rng = (f"about {body.range_m:.1f} m away (from shoulder width)"
           if np.isfinite(body.range_m) else "")
    _text(img, rng, (560, 136), 0.55)
    extra = f" (+{stats['closeups']} close-up)" if stats.get("closeups") else ""
    _text(img, f"{stats['fps']:.1f} fps   body {stats['model_ms']:.0f} ms   "
               f"hands {stats['hands_ms']:.0f} ms{extra}", (560, 158), 0.55)
    if last_fire:
        cmd, t, src = last_fire
        _text(img, f"last fired: {cmd} (from {src}), {now - t:.1f} s ago", (14, 184), 0.55, COLOUR[cmd])
    _text(img, f"q quit   s save   r rotate ({rotate})   m mirror ({'on' if mirror else 'off'})",
          (14, h - 14), 0.5, (200, 200, 200))
    if last_fire and now - last_fire[1] < FIRED_SHOW_S:
        cmd = last_fire[0]
        size = cv2.getTextSize(cmd, cv2.FONT_HERSHEY_SIMPLEX, 2.2, 5)[0]
        _text(img, cmd, ((w - size[0]) // 2, h // 2), 2.2, COLOUR[cmd], 5)


# -- the loop ------------------------------------------------------------------

def closeup_boxes(pose, reading, hands):
    """A close-up box for every wrist the BODY model is sure of, in the frame,
    that no hand found on the full frame already sits on. See hand_detector's
    header for why: at arm's length MediaPipe's full-frame search shrinks a
    palm to a few pixels."""
    if pose is None:
        return []
    boxes = []
    for side in GD.SIDES:
        _ksh, kel, kwr = GD.ARM_KEYPOINTS[side]
        if pose.confidence(kwr) < GD.KP_CONF_MIN or not bool(pose.in_frame[kwr]):
            continue
        wr = pose.point(kwr)
        el = pose.point(kel) if pose.confidence(kel) >= GD.KP_CONF_MIN else None
        box = HD.wrist_box(wr, el, reading.shoulder_px)
        if box is None:
            continue
        if any(np.linalg.norm(h.image_xy[HS.WRIST] - wr) <= box[2] / 2 for h in hands):
            continue
        boxes.append(box)
    return boxes


def pick_person(poses):
    """The biggest box, usually the nearest person. A laptop choice; see the header."""
    if not poses:
        return None
    return max(poses, key=lambda p: (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))


def _json_safe(x):
    """inf and NaN become null. The tracker reports `held_s` = inf for NONE
    (its clock starts at -inf), and json.dumps would write `Infinity`, which
    strict readers such as jq refuse."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def _hand_back(path):
    """Under sudo a new file belongs to root; give it to the user who ran sudo."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        try:
            os.chown(path, int(uid), int(gid))
        except OSError:
            pass


def _save(name, img):
    os.makedirs(CAPTURES, exist_ok=True)
    _hand_back(CAPTURES)
    path = os.path.join(CAPTURES, name)
    cv2.imwrite(path, img)
    _hand_back(path)
    return path


def _frames(args):
    """Yields (BGR frame, fx or None) from a still image, the webcam route or the SDK.
    fx None means the classifier falls back to the nominal field of view."""
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"could not read {args.image}")
        while True:
            yield img.copy(), None
    source = args.source
    if source == "auto":
        source = "sdk" if os.geteuid() == 0 else "webcam"
    if source == "sdk":
        try:
            cam = CAM.SdkColour()
        except CAM.CameraError as e:
            raise SystemExit(f"camera: {e}")
        print(f"[camera] D455 colour through Intel's SDK, serial {cam.serial}, USB {cam.usb}, "
              f"{cam.size[0]}x{cam.size[1]} at {cam.fps} fps, fx {cam.fx:.1f} px")
        try:
            while True:
                try:
                    f = cam.read()
                except CAM.CameraError as e:
                    raise SystemExit(f"camera: {e}")
                yield f, cam.fx
        finally:
            cam.close()
    try:
        cap, idx, first = CAM.open_d455(args.index)
    except CAM.CameraError as e:
        raise SystemExit(f"camera: {e}")
    print(f"[camera] D455 colour as a webcam, OpenCV index {idx}, {first.shape[1]}x{first.shape[0]}")
    try:
        yield first, None
        while True:
            ok, f = cap.read()
            if not ok:
                f = CAM.wait_first_frame(cap)
                if f is None:
                    raise SystemExit("camera: frames stopped arriving")
            yield f, None
    finally:
        cap.release()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rotate", type=int, choices=(0, 180), default=0,
                    help="turn the picture before detection; 180 for an upside-down camera")
    # coreml: 36.7 ms median against 93.4 on the CPU, measured 2026-11-05 on
    # this Mac, and the same keypoints as the CPU to within 0.6 px
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="coreml",
                    help="onnxruntime backend for the pose model")
    ap.add_argument("--source", choices=("auto", "webcam", "sdk"), default="auto",
                    help="where colour comes from; auto is the SDK under sudo, else the webcam route")
    ap.add_argument("--index", type=int, default=None, help="force the webcam index")
    ap.add_argument("--image", default="", help="run on a still photo instead of the camera")
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = never)")
    ap.add_argument("--no-window", action="store_true", help="no window; print a summary at the end")
    ap.add_argument("--no-mirror", action="store_true", help="show the picture as the camera sees it")
    ap.add_argument("--log", action="store_true", help="write every reading to captures/gestures_*.jsonl")
    ap.add_argument("--no-hands", action="store_true", help="arm signs only, no finger signs")
    ap.add_argument("--drill", action="store_true",
                    help="guided accuracy test of the finger signs; prints and saves a report")
    ap.add_argument("--no-closeups", action="store_true",
                    help="do not search close-ups around the wrists (to measure what they add)")
    ap.add_argument("--no-bridge", action="store_true",
                    help="do not carry a sign across dropped frames (to measure what it adds)")
    a = ap.parse_args()

    hd = None
    if not a.no_hands:
        from hand_detector import HandDetector, HandDetectorError
        try:
            hd = HandDetector()
        except HandDetectorError as e:
            print(f"[hands] {e}")
            return 2
        print("[hands] model loaded", flush=True)

    try:
        import onnxruntime
        # 3 = errors only. CoreML's "347 of 355 nodes supported" notice is
        # expected: the 8 it cannot take run on the CPU, and the speed above
        # was measured with that split.
        onnxruntime.set_default_logger_severity(3)
    except ImportError:
        pass        # make_pose_detector names the missing package itself
    try:
        det = GD.make_pose_detector(MODEL, backend="onnx", providers=PROVIDERS[a.provider])
    except GD.DetectorError as e:
        print(f"[pose] {e}")
        return 2
    print(f"[pose] model loaded ({a.provider})", flush=True)
    tracker = GV.GestureTracker()
    bridge = None if a.no_bridge else HS.Bridge()
    drill = None
    if a.drill and hd is None:
        print("[drill] the drill tests finger signs; drop --no-hands")
        return 2
    rotate, mirror = a.rotate, not a.no_mirror
    window = not a.no_window
    if window:
        print("[window] opening", flush=True)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print("[window] open", flush=True)

    log = None                      # opened on the first frame, so a camera failure leaves no empty file
    t_start = time.monotonic()
    times = collections.deque(maxlen=30)
    model_ms_all, counts, fires = [], collections.Counter(), []
    hand_counts = collections.Counter()
    closeup_found = 0
    drill_seen_since = None
    last_fire, n, out = None, 0, None
    try:
        for frame, fx in _frames(a):
            now = time.monotonic()
            if n == 0:
                t_start = now       # the camera search before frame 1 is not frame time
            times.append(now)
            if a.log and log is None:
                os.makedirs(CAPTURES, exist_ok=True)
                _hand_back(CAPTURES)
                path = os.path.join(CAPTURES, f"gestures_{dt.datetime.now():%Y%m%d-%H%M%S}.jsonl")
                log = open(path, "w")
                _hand_back(path)
                print(f"[log] {path}")
            if rotate == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            poses = det.detect(rgb)
            model_ms = (time.perf_counter() - t0) * 1000.0
            model_ms_all.append(model_ms)
            pose = pick_person(poses)
            reading = GV.classify(pose, fx=fx, frame_width_px=frame.shape[1])

            hands, hreads, hands_ms, boxes, n_close = [], None, 0.0, [], 0
            if hd is not None:
                t1 = time.perf_counter()
                hands = hd.detect(rgb, now)
                if not a.no_closeups:
                    boxes = closeup_boxes(pose, reading, hands)
                    if boxes:
                        extra = hd.detect_in_boxes(rgb, boxes)
                        n_close = len(extra)
                        closeup_found += n_close
                        hands = hands + extra
                hands_ms = (time.perf_counter() - t1) * 1000.0
                hreads = [HS.classify_hand(hh) for hh in hands]
                for hr in hreads:
                    hand_counts[hr.sign if hr.ok else f"none: {hr.reason}"] += 1
            merged = HS.merge(reading, hreads or [])
            if bridge is not None:
                merged = bridge.update(now, merged)
            ev = tracker.update(now, merged)
            if a.drill:
                import sign_drill as SD
                if drill is None:
                    # wait until a person or a hand has been in view for
                    # START_SEEN_S; see sign_drill's header for why
                    seen = pose is not None or bool(hands)
                    drill_seen_since = (drill_seen_since or now) if seen else None
                    if drill_seen_since is not None and now - drill_seen_since >= SD.START_SEEN_S:
                        drill = SD.Drill(now)
                        print("[drill] you are in view, starting", flush=True)
                if drill is not None:
                    drill.record(now, hreads, ev)
            counts[merged.command if merged.ok else f"none: {merged.reason}"] += 1
            if ev.fired:
                last_fire = (ev.command, now, merged.rule)
                fires.append(f"{ev.command} ({merged.rule})")
                print(f"{dt.datetime.now():%H:%M:%S.%f}"[:-3]
                      + f"  FIRED {ev.command:15s} from {merged.rule:22s} held {ev.held_s:.2f} s",
                      flush=True)
            if log:
                log.write(json.dumps(_json_safe({
                    "t_s": round(now - t_start, 3),
                    "wall": dt.datetime.now().isoformat(timespec="milliseconds"),
                    "people": len(poses), "detect_ms": round(model_ms, 1),
                    "hands_ms": round(hands_ms, 1),
                    "hands": [hr.as_dict() for hr in (hreads or [])],
                    "event": ev.as_dict()}), allow_nan=False) + "\n")

            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
            out = frame.copy()
            if pose is not None:
                draw_person(out, pose, reading)
            for bx, by, bs in boxes:      # where a close-up was searched
                cv2.rectangle(out, (int(bx), int(by)), (int(bx + bs), int(by + bs)), (150, 150, 150), 1)
            labels = [draw_hand(out, hh, hr) for hh, hr in zip(hands, hreads or [])]
            if mirror:
                out = cv2.flip(out, 1)
            fw = out.shape[1]
            for x, y, label, col in labels:
                if label:
                    _text(out, label, ((fw - 1 - x) if mirror else x, y), 0.6, col, 2)
            draw_panel(out, merged, reading, hreads, ev,
                       {"fps": fps, "model_ms": model_ms, "hands_ms": hands_ms, "closeups": n_close},
                       last_fire, now, rotate, mirror)
            if a.drill:
                if drill is not None:
                    big, small = drill.prompt(now)
                else:
                    big, small = ("STEP INTO VIEW",
                                  "stand where you would stand for the robot; it starts when it sees you")
                fh = out.shape[0]
                shade = out.copy()
                cv2.rectangle(shade, (0, fh - 120), (fw, fh - 30), (0, 0, 0), -1)
                cv2.addWeighted(shade, 0.6, out, 0.4, 0, dst=out)
                bw = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)[0][0]
                _text(out, big, ((fw - bw) // 2, fh - 72), 1.4, (80, 220, 255), 3)
                sw_ = cv2.getTextSize(small, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
                _text(out, small, ((fw - sw_) // 2, fh - 40), 0.7, (230, 230, 230), 2)
                snap = drill.snapshot_due(now) if drill is not None else None
                if snap:
                    _save(snap, out)
            n += 1
            if window:
                cv2.imshow(WINDOW, out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    print(f"[saved] {_save(f'gestures_{dt.datetime.now():%Y%m%d-%H%M%S}.jpg', out)}")
                if key == ord("r"):
                    rotate = 0 if rotate == 180 else 180
                if key == ord("m"):
                    mirror = not mirror
            if a.frames and n >= a.frames:
                break
            if drill is not None and drill.done(now):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()
        if hd is not None:
            hd.close()
        if window:
            cv2.destroyAllWindows()

    if n:
        ms = np.array(model_ms_all)
        wall = time.monotonic() - t_start
        print(f"\n{n} frames in {wall:.1f} s ({n / wall:.1f} fps overall); model median "
              f"{np.median(ms):.1f} ms, 95th percentile {np.percentile(ms, 95):.1f} ms ({a.provider})")
        for k, v in counts.most_common():
            print(f"  {v:5d}  {k}")
        if hand_counts:
            print(f"  hands seen, per hand per frame ({closeup_found} found only in a wrist close-up):")
            for k, v in hand_counts.most_common():
                print(f"    {v:5d}  {k}")
        print(f"  fired: {fires or 'nothing'}")
        if drill is not None:
            print("\n" + drill.report())
            print(f"\n[drill] saved {SD.save(drill, CAPTURES, _hand_back)} and its .json")
        if out is not None and not window:
            print(f"  last frame: {_save('gestures_last.jpg', out)}")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    # os._exit, as in check_camera.py: Intel's SDK crashed the interpreter on
    # exit on this Mac (exit 139) after a failed open, burying the real message.
    os._exit(code)
