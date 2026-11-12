"""vision_node.py - faces and hand signals, on the Pi, off the Jetson.

    Try it on any machine with a webcam, no AMR involved:

        python vision_node.py --source webcam --enroll "Pranav" --consent-on-file
        python vision_node.py --source webcam --view

    On the Jetson, where HANDOFF_NEARFIELD records the D455, with
    `gimbal_server.py --port /dev/ttyAMA0 --bind tcp://*:5557` running on the
    Pi (CLAUDE.md 46.5):

        cd /mnt/ssd/Megatron
        /mnt/ssd/tank_venv/bin/python vision_node.py --source d455 \
            --console http://127.0.0.1:8080 --gimbal tcp://100.127.194.60:5557

WHAT THIS IS. One loop at `gesture_vocab.PIPELINE_HZ`:

    camera -> people (gesture_detector) -> who is each one (face_id)
           -> who the camera is locked on (person_lock)
           -> what is each one signalling (gesture_vocab.classify)
           -> whose signal counts (face_id.CommandGate)
           -> has it been held long enough (gesture_vocab.GestureTracker)
           -> what should happen (gesture_mission.GestureMission)
           -> one small HTTP request to the console, if --armed

LOCKING ON. An enrolled person puts one hand flat on their chest with the
other arm down (`gesture_vocab.C_LOCK`) and holds it. The camera nods, and
from then on `--gimbal` keeps it pointed at them while the AMR drives
(`gimbal_tracker`), and only their signs count, STOP excepted. The same sign
again lets go, and the camera shakes. The gimbal touches no wheel:
`ALLOWED_COMMANDS` is still the only way out to the AMR.

THE JETSON GETS NO CAMERA AND NO VISION WORK. It receives the same `cancel` the
browser's button sends, through the same queue, and nothing in the control loop
knows this process exists. If this crashes, or the Pi loses power, the AMR drives
on exactly as it would have.

-- WHAT IT WILL ACTUALLY DO, TODAY ---------------------------------------------

DRY RUN BY DEFAULT. Without `--armed` it prints what it would send and sends
nothing, and `--armed` is refused without `--console`.

ARMED, IT SENDS `cancel` AND NOTHING ELSE (`ALLOWED_COMMANDS`). So a STOP signal
stops the AMR, and that is the whole of the driving authority this has.

    FOLLOW         recognised, refused by the mission: it needs the person's
                   position in the map, which needs D455 depth and the gimbal's
                   angles, and that is not written yet.
    POINT_TO_GO    recognised, refused the same way.
    SCAN_AND_STORE recognised. It stops the AMR, then asks to save the map, and
                   that request is refused here: a hand signal would overwrite
                   maps/room.npz with no way to name it or undo it.

A STOP DOES NOTHING WHILE AN OPERATOR HOLDS MANUAL OR ESTOP. That is
`gesture_mission` rule 5, and it means this is not an emergency stop. The estop
button is.

-- WHAT HAS BEEN RUN ----------------------------------------------------------

See CLAUDE.md section 45. Nothing here has run on the Pi, the D455, the AI cam or
the AMR yet.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import face_enroll as FE
import face_id as FI
import gesture_detector as GD
import gesture_mission as GM
import gesture_vocab as GV
import gimbal_tracker as GT
import person_lock as PL
from tank_api import MODE_ESTOP, MODE_IDLE

#: The only commands this process may send. Everything else the mission asks for
#: is logged and dropped. Widening this is a decision, so it is one line and it
#: is not a flag.
ALLOWED_COMMANDS = ("cancel",)

CONSOLE_POLL_S = 1.0      # the console prints a line per request, so not faster
CONSOLE_TIMEOUT_S = 2.0
SEND_QUEUE_MAX = 16

# How often a person's face is looked at, as a fraction of the readings. Every
# second reading is 2.5 Hz at PIPELINE_HZ, so VOTE_NEED matches take about 1.2 s.
FACE_EVERY = 2

# Do not say hello to the same person twice inside this. A person in and out of
# view all morning should not be greeted forty times.
GREET_AGAIN_S = 300.0

# The AI camera's optics, from its data sheet: 4.74 mm lens, 1.55 um pixels at
# the full 4056 px width. Used only for the range shown in the log.
AI_CAM_FOCAL_MM = 4.74
AI_CAM_PIXEL_UM = 1.55
AI_CAM_FULL_WIDTH = 4056


# --------------------------------------------------------------------------
# cameras. Each has read() -> BGR or None, close(), and .fx (or None).
# --------------------------------------------------------------------------

class WebcamSource:
    """Any camera OpenCV can open. For trying this out on a laptop."""

    name = "webcam"

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        import cv2
        self._cv2 = cv2
        self.cap = cv2.VideoCapture(int(index))
        if not self.cap.isOpened():
            raise SystemExit(f"could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        # Keep the driver from queueing frames. A loop slower than the camera
        # would otherwise read further and further into the past.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fx: Optional[float] = None
        self.lens: Optional[GT.Lens] = None          # nominal, from the frame

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        self.cap.release()


class D455ColourSource:
    """Colour only, off a D455. NO DEPTH STREAM AND NO ALIGNMENT.

    `pi_camera_node.RealSenseSource` aligns depth to colour on every frame,
    which is real CPU this node has no use for until FOLLOW is written. Asking
    for colour alone leaves the Pi nothing to do but copy pixels.
    """

    name = "d455"

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise SystemExit(
                "pyrealsense2 is not installed for this interpreter. The Pi "
                "has it for its system python3 (pi5-jetson-link-plan section "
                "2), so a venv there needs --system-site-packages.") from e
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, int(width), int(height),
                          rs.format.bgr8, int(fps))
        prof = self.pipe.start(cfg)
        vs = prof.get_stream(rs.stream.color).as_video_stream_profile()
        intr = vs.get_intrinsics()
        self.fx = float(intr.fx)
        # The camera's own calibration, so the gimbal aims through the real
        # principal point and not the frame's middle.
        self.lens: Optional[GT.Lens] = GT.Lens(
            fx=float(intr.fx), fy=float(intr.fy),
            cx=float(intr.ppx), cy=float(intr.ppy))

    def read(self) -> Optional[np.ndarray]:
        frames = self.pipe.wait_for_frames(2000)
        c = frames.get_color_frame()
        # A copy: holding a view onto the frame pool is how the pool starves.
        return np.asanyarray(c.get_data()).copy() if c else None

    def close(self) -> None:
        try:
            self.pipe.stop()
        except Exception:                            # noqa: BLE001
            pass


class AiCamSource:
    """The Raspberry Pi AI camera, as a plain camera, through picamera2.

    2028 x 1520 is the sensor's 2x2 binned 30 fps mode, which keeps the whole
    field of view. picamera2's "RGB888" is, despite the name, BGR in memory,
    which is what OpenCV and this file want.
    """

    name = "picam"

    def __init__(self, width: int = 2028, height: int = 1520):
        try:
            from picamera2 import Picamera2
        except ImportError as e:
            raise SystemExit(
                "picamera2 is not installed for this interpreter. It comes "
                "from apt on Raspberry Pi OS: sudo apt install python3-picamera2"
            ) from e
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (int(width), int(height)), "format": "RGB888"}))
        self.cam.start()
        pitch_mm = AI_CAM_PIXEL_UM * 1e-3 * AI_CAM_FULL_WIDTH / int(width)
        self.fx = AI_CAM_FOCAL_MM / pitch_mm
        self.lens: Optional[GT.Lens] = GT.Lens(
            fx=self.fx, fy=self.fx, cx=int(width) / 2.0, cy=int(height) / 2.0)

    def read(self) -> Optional[np.ndarray]:
        return self.cam.capture_array("main")

    def close(self) -> None:
        try:
            self.cam.stop()
        except Exception:                            # noqa: BLE001
            pass


class ImageSource:
    """One image file, over and over. For trying a photo."""

    name = "image"

    def __init__(self, path: str):
        import cv2
        self.frame = cv2.imread(path)
        if self.frame is None:
            raise SystemExit(f"could not read an image from {path}")
        self.fx: Optional[float] = None
        self.lens: Optional[GT.Lens] = None

    def read(self) -> Optional[np.ndarray]:
        return self.frame.copy()

    def close(self) -> None:
        pass


def open_source(args: argparse.Namespace) -> Any:
    s = str(args.source)
    if s == "webcam":
        return WebcamSource(args.camera_index, args.width or 1280,
                            args.height or 720)
    if s == "d455":
        return D455ColourSource(args.width or 1280, args.height or 720,
                                args.fps)
    if s == "picam":
        return AiCamSource(args.width or 2028, args.height or 1520)
    if s.startswith("image:"):
        return ImageSource(s[len("image:"):])
    raise SystemExit(f"unknown --source {s!r}")


# --------------------------------------------------------------------------
# the console
# --------------------------------------------------------------------------

class ConsoleLink:
    """Reads the AMR's mode, and sends commands, on threads of its own.

    A slow or dead console must never stall the vision loop, and the loop must
    never stall a command, so `poll` only reads a stored value and `send` only
    fills a queue. Both network calls happen elsewhere.

    `armed=False` CANNOT POST: the sender thread is not even started.
    """

    def __init__(self, base: str = "", *, token: str = "", armed: bool = False,
                 log: Callable[[Dict[str, Any]], None] = lambda e: None,
                 poll_s: float = CONSOLE_POLL_S):
        self.base = str(base).rstrip("/")
        self.token = str(token)
        self.armed = bool(armed) and bool(self.base)
        self.log = log
        self.poll_s = float(poll_s)
        self.sent = 0
        self.refused = 0
        self.failed = 0
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {"up": False, "mode": "", "xy": None}
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue(SEND_QUEUE_MAX)
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        if self.base:
            self._threads.append(threading.Thread(
                target=self._poll_loop, name="console-poll", daemon=True))
        if self.armed:
            self._threads.append(threading.Thread(
                target=self._send_loop, name="console-send", daemon=True))
        for th in self._threads:
            th.start()

    # -- the loop's side: neither of these can block --------------------------

    def state(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def send(self, cmd: Dict[str, Any]) -> str:
        """What happened to it: 'queued', 'dry-run', 'not-allowed' or 'full'."""
        if str(cmd.get("cmd")) not in ALLOWED_COMMANDS:
            self.refused += 1
            self.log({"kind": "refused", "cmd": cmd.get("cmd"),
                      "why": "not in ALLOWED_COMMANDS"})
            return "not-allowed"
        if not self.armed:
            self.log({"kind": "dry_run", "cmd": cmd})
            return "dry-run"
        try:
            self._q.put_nowait(dict(cmd))
        except queue.Full:
            self.failed += 1
            self.log({"kind": "send_failed", "why": "queue full"})
            return "full"
        return "queued"

    def close(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=CONSOLE_TIMEOUT_S + 0.5)

    # -- the threads ----------------------------------------------------------

    def _url(self, path: str) -> str:
        u = self.base + path
        if self.token:
            sep = "&" if "?" in u else "?"
            u += sep + "token=" + urllib.parse.quote(self.token)
        return u

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            got: Dict[str, Any] = {"up": False, "mode": "", "xy": None}
            try:
                with urllib.request.urlopen(self._url("/api/state"),
                                            timeout=CONSOLE_TIMEOUT_S) as r:
                    snap = json.loads(r.read().decode("utf-8") or "{}")
                pose = snap.get("pose")
                xy = None
                if isinstance(pose, dict) and "x" in pose and "y" in pose:
                    xy = (float(pose["x"]), float(pose["y"]))
                got = {"up": True, "mode": str(snap.get("mode") or ""), "xy": xy}
            except Exception:                        # noqa: BLE001
                pass
            with self._lock:
                self._state = got
            self._stop.wait(self.poll_s)

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            try:
                cmd = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(
                    self._url("/api/cmd?wait=1"),
                    data=json.dumps(cmd).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST")
                with urllib.request.urlopen(req,
                                            timeout=CONSOLE_TIMEOUT_S + 3.0) as r:
                    body = r.read().decode("utf-8")
                self.sent += 1
                self.log({"kind": "sent", "cmd": cmd, "status": r.status,
                          "reply": body[:200],
                          "ms": round((time.monotonic() - t0) * 1e3, 1)})
            except Exception as e:                   # noqa: BLE001
                self.failed += 1
                self.log({"kind": "send_failed", "cmd": cmd,
                          "why": f"{type(e).__name__}: {e}"})


# --------------------------------------------------------------------------
# the node
# --------------------------------------------------------------------------

def _size_px(pose: GD.PoseDetection) -> float:
    """How big a person is in the frame: the shoulder span, or half the box.
    FaceScheduler uses it to notice somebody coming closer."""
    a = PL.aim_point(pose)
    return float(a[2]) if a is not None else 0.0


@dataclass
class PersonView:
    """One person this reading, for the log and the preview."""

    track: int
    who: str
    pose: GD.PoseDetection
    reading: GV.GestureReading
    face: Optional[FI.FaceSeen] = None


@dataclass
class StepResult:
    people: List[PersonView] = field(default_factory=list)
    gate: Optional[FI.GateResult] = None
    event: Optional[GV.GestureEvent] = None
    intent: Optional[GM.Intent] = None
    sent: str = ""
    pose_ms: float = 0.0
    face_ms: float = 0.0
    lock: Dict[str, Any] = field(default_factory=dict)
    aim: Optional[Tuple[float, float]] = None
    looks: Dict[int, str] = field(default_factory=dict)   # track: why looked
    faces_loaded: bool = False


class VisionNode:
    """Everything between a frame and a command, one `step` at a time.

    It holds no camera and reads no clock: the frame and `t` come from the
    caller, so a test can drive a whole session in milliseconds.

    `aimer` is whatever points the camera (`gimbal_tracker.TrackerWorker`), or
    None for a fixed camera. It is told about lock changes and handed the
    locked person's pixel each frame, and nothing else here knows a gimbal
    exists.
    """

    def __init__(self, pose_detector: GD.PoseDetector, engine: FI.FaceEngine,
                 gallery: FI.Gallery, console: ConsoleLink, *,
                 require_identity: bool = True, fx: Optional[float] = None,
                 face_every: int = FACE_EVERY,
                 min_face_px: float = FI.MIN_FACE_PX,
                 aimer: Any = None,
                 log: Callable[[Dict[str, Any]], None] = lambda e: None):
        self.pose_detector = pose_detector
        self.engine = engine
        self.gallery = gallery
        self.console = console
        self.fx = fx
        self.face_every = max(1, int(face_every))
        self.min_face_px = float(min_face_px)
        self.aimer = aimer
        self.log = log
        self.people = FI.PersonTracker()
        self.faces = FI.FaceScheduler()
        self.gate = FI.CommandGate(require_identity=require_identity)
        self.lock = PL.PersonLock(require_identity=require_identity)
        self.tracker = GV.GestureTracker()
        self.mission = GM.GestureMission()
        self.frames = 0
        self._greeted: Dict[str, float] = {}
        self._last_reason = ""

    def step(self, bgr: np.ndarray, t: float) -> StepResult:
        out = StepResult()
        h, w = bgr.shape[:2]

        t0 = time.perf_counter()
        poses = self.pose_detector.detect(GD.bgr_to_rgb(bgr))
        out.pose_ms = (time.perf_counter() - t0) * 1e3

        pairs = self.people.update(t, poses)
        # WHOSE face to look at is FaceScheduler's: nobody who is already
        # known, unless two people cross or a re-check is due. With nobody
        # enrolled there is nobody to recognise, so nobody is looked at.
        if len(self.gallery) > 0:
            out.looks = self.faces.plan(t, [(k, _size_px(p)) for k, p in pairs])
        look_frame = self.frames % self.face_every == 0
        self.frames += 1
        t0 = time.perf_counter()
        graded: List[Tuple[FI.PersonTrack, GV.GestureReading]] = []
        for k, p in pairs:
            seen = None
            if look_frame and k.id in out.looks:
                seen = FI.identify_person(self.engine, self.gallery, bgr, p,
                                          min_face_px=self.min_face_px)
                k.vote.update(t, None if seen is None else seen.vote)
            who = k.identity(t)
            if who:
                self._greet(k, who, t)
            r = GV.classify(p, fx=self.fx, frame_width_px=w)
            graded.append((k, r))
            out.people.append(PersonView(track=k.id, who=who, pose=p, reading=r,
                                         face=seen))
        out.face_ms = (time.perf_counter() - t0) * 1e3
        # OUT OF MEMORY when nobody needs a look (FaceScheduler,
        # LazyFaceEngine). A plain engine has no `release` and stays.
        release = getattr(self.engine, "release", None)
        if callable(release) and getattr(self.engine, "loaded", False) \
                and not self.faces.wants_model(t):
            release("everybody in view is known" if pairs else "nobody in view")
        out.faces_loaded = bool(getattr(self.engine, "loaded", True))

        # Who is locked on, AFTER this frame's identity votes, so a re-find
        # by face sees this frame's faces, and BEFORE the gate, which reads it.
        self.lock.update(t, pairs)
        out.gate = self.gate.choose(
            graded, t, locked_track=self.lock.track if self.lock.active else 0,
            locked_name=self.lock.name)
        out.event = self.tracker.update(t, out.gate.reading)
        if out.event.fired and out.event.command == GV.C_LOCK:
            self._on_lock_sign(out.gate, t)
        out.intent = self._mission_step(out.event, t)
        cmd = GM.to_command(out.intent)
        if cmd is not None:
            out.sent = self.console.send(cmd)
        self._lock_events(t)
        mine = self._locked_pair(pairs)
        if mine is not None:
            aim = PL.aim_point(mine[1])
            if aim is not None:
                out.aim = (aim[0], aim[1])
                if self.aimer is not None:
                    self.aimer.see(t, aim[0], aim[1], bgr.shape)
        out.lock = self.lock.describe(t)
        self._narrate(out, t)
        return out

    # -- the lock -----------------------------------------------------------

    def _locked_pair(self, pairs):
        if self.lock.state != PL.S_LOCKED:
            return None
        for k, p in pairs:
            if k.id == self.lock.track:
                return k, p
        return None

    def _on_lock_sign(self, gate: FI.GateResult, t: float) -> None:
        """LOCK fired. The gate lets only the locked person's signs through
        while locked, so a LOCK from them now means "let go"; unlocked, it
        means "watch me", and the gate has already checked their face."""
        if self.lock.active:
            if gate.track == self.lock.track:
                self.lock.release(t, "LOCK sign again")
            return
        ok, note = self.lock.lock(t, gate.track, gate.who, "LOCK sign")
        if not ok:
            self.log({"kind": "lock_refused", "track": gate.track, "why": note})

    def _lock_events(self, t: float) -> None:
        """Every lock transition to the log, and to the camera."""
        for ev in self.lock.drain():
            self.log(ev.as_dict())
            if self.aimer is None:
                continue
            try:
                {"lock": self.aimer.locked, "unlock": self.aimer.released,
                 "searching": self.aimer.searching,
                 "reacquired": self.aimer.reacquired}[ev.kind](t)
            except Exception as e:                   # noqa: BLE001
                self.log({"kind": "gimbal_error",
                          "why": f"{type(e).__name__}: {e}"})

    def _mission_step(self, event: GV.GestureEvent, t: float) -> GM.Intent:
        c = self.console.state()
        mode = c.get("mode") or MODE_IDLE
        # The operator gave the AMR back, so this process may act again. Nothing
        # restarts: `resume` lands in ARMED and the person signals again.
        if self.mission.suspended and mode not in GM.OPERATOR_MODES:
            self.mission.resume()
        return self.mission.step(GM.Observation(
            t=t, mode=mode, estopped=mode == MODE_ESTOP,
            tank_xy=c.get("xy") or (0.0, 0.0), event=event))

    def _greet(self, k: FI.PersonTrack, who: str, t: float) -> None:
        last = self._greeted.get(who, -float("inf"))
        if t - last >= GREET_AGAIN_S:
            self.log({"kind": "greet", "name": who, "track": k.id})
        self._greeted[who] = float(t)

    def _narrate(self, out: StepResult, t: float) -> None:
        ev = out.event
        if ev is not None and ev.fired:
            self.log({"kind": "signal", "command": ev.command,
                      "who": out.gate.who if out.gate else "",
                      "held_s": round(ev.held_s, 2),
                      "intent": out.intent.kind if out.intent else "",
                      "note": out.intent.note if out.intent else "",
                      "sent": out.sent})
        reason = out.gate.reading.reason if out.gate else ""
        if reason == FI.R_NOT_ENROLLED and reason != self._last_reason:
            self.log({"kind": "ignored", "why": out.gate.reading.detail})
        self._last_reason = reason


# --------------------------------------------------------------------------
# enrolling a person
# --------------------------------------------------------------------------

def enroll(source: Any, engine: FI.FaceEngine, gallery: FI.Gallery, name: str, *,
           timeout_s: float = FE.TIMEOUT_S,
           clock: Callable[[], float] = time.monotonic,
           say: Callable[[str], None] = print,
           on_frame: Optional[Callable[..., None]] = None) -> int:
    """Guided enrolment, a phone's way: straight on, then every side of the
    face one at a time, each direction once (face_enroll.EnrollGuide).
    Returns how many views were added.

    Exactly one face in view, and every view must agree with the ones before
    it, so nobody else ends up in the gallery. On a timeout the views are kept
    only if the centre is done and most of the ring is green
    (`face_enroll.MIN_RING_TO_SAVE`); otherwise nothing is saved. Enrolling a
    name that is already there REPLACES it, so a re-enrolment is a clean set.

    `on_frame(bgr, guide, face)` is called every frame for the preview.
    """
    guide = FE.EnrollGuide(match_cos=gallery.match_cos)
    far: List[np.ndarray] = []          # each straight view as seen from afar
    t_start = clock()
    said = ""
    while not guide.done and clock() - t_start < timeout_s:
        bgr = source.read()
        if bgr is None:
            continue
        t = clock()
        faces = engine.detect(bgr)
        face = faces[0] if len(faces) == 1 else None
        sharp = 0.0
        if face is not None:
            x, y, w, h = (int(round(v)) for v in face.box)
            crop = bgr[max(0, y):max(0, y) + max(h, 1),
                       max(0, x):max(0, x) + max(w, 1)]
            sharp = FE.sharpness(crop)
        step = guide.look(t, face.px if face else 0.0,
                          face.raw if face is not None else None, sharp,
                          n_faces=len(faces))
        if step.take and face is not None:
            if guide.commit(t, step, engine.embed(bgr, face), sharp) \
                    and step.slot == "center":
                far.extend(FI.far_views(engine, bgr, face))
        if guide.note != said and guide.note != "hold":
            p = guide.progress()
            say(f"  [{p['center']} straight, {p['ring']} sides] {guide.note}")
            said = guide.note
        if on_frame is not None:
            on_frame(bgr, guide, face)
    if not guide.done and not guide.complete_enough():
        p = guide.progress()
        say(f"stopped after {timeout_s:.0f} s with {p['center']} straight and "
            f"{p['ring']} sides. Nothing was saved; run it again and roll your "
            f"head slowly round the grey part of the ring.")
        return 0
    if gallery.forget(name):
        say(f"  replacing the {name!r} already enrolled")
    today = datetime.now().strftime("%Y-%m-%d")
    for e in list(guide.embeddings) + far:
        gallery.add(name, e, enrolled_on=today)
    say(f"  {len(guide.embeddings)} views and {len(far)} far-away versions of "
        f"the straight ones")
    return len(guide.embeddings) + len(far)


def draw_enroll(bgr: np.ndarray, guide: FE.EnrollGuide,
                face: Optional[FI.Face]) -> np.ndarray:
    """The phone-style ring, on a MIRRORED copy of the frame: one tick per
    segment of direction, grey until that side of the face is taken, then
    green, and a dot where the head is pointing now."""
    import cv2
    img = cv2.flip(bgr, 1)
    h, w = img.shape[:2]
    if face is not None:
        x, y, fw, fh = face.box
        cx, cy = w - (x + 0.5 * fw), y + 0.5 * fh
        r = 0.95 * max(fw, fh)
    else:
        cx, cy, r = 0.5 * w, 0.45 * h, 0.22 * min(w, h)
    green, grey, amber = (90, 220, 90), (150, 150, 150), (0, 200, 255)
    ticks = 4                                 # per segment, like a phone's dial
    for s in range(FE.N_RING):
        col = green if guide.filled[s] else grey
        for j in range(ticks):
            ang = 2.0 * np.pi * (s + (j - (ticks - 1) / 2.0) / ticks) / FE.N_RING
            r0 = r * 1.05
            r1 = r * (1.22 if guide.filled[s] else 1.14)
            p0 = (int(cx + r0 * np.cos(ang)), int(cy + r0 * np.sin(ang)))
            p1 = (int(cx + r1 * np.cos(ang)), int(cy + r1 * np.sin(ang)))
            cv2.line(img, p0, p1, col, 3, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), int(r), (230, 230, 230), 1, cv2.LINE_AA)
    if guide.dot is not None and guide.phase == "ring":
        dx, dy = guide.dot
        k = min(1.0, float(np.hypot(dx, dy)) / FE.RING_MAX_DEG)
        a = float(np.arctan2(dy, dx))
        cv2.circle(img, (int(cx + k * r * np.cos(a)), int(cy + k * r * np.sin(a))),
                   7, amber, -1, cv2.LINE_AA)
    p = guide.progress()
    top = (f"straight on {p['center']}" if guide.phase in ("neutral", "center")
           else f"sides {p['ring']}")
    cv2.putText(img, top, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, green, 2,
                cv2.LINE_AA)
    cv2.putText(img, guide.note[:70], (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------
# the preview
# --------------------------------------------------------------------------

_LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12))


def draw(bgr: np.ndarray, res: StepResult) -> np.ndarray:
    """A copy of the frame with who, what and how long drawn on it."""
    import cv2
    img = bgr.copy()
    for pv in res.people:
        xy, conf = np.asarray(pv.pose.xy), np.asarray(pv.pose.conf)
        known = bool(pv.who)
        col = (80, 200, 80) if known else (80, 160, 240)
        for a, b in _LIMBS:
            if conf[a] >= GD.KP_CONF_MIN and conf[b] >= GD.KP_CONF_MIN:
                cv2.line(img, tuple(int(v) for v in xy[a]),
                         tuple(int(v) for v in xy[b]), col, 2)
        x0, y0 = int(pv.pose.box[0]), int(pv.pose.box[1])
        label = pv.who or "not recognised"
        if pv.reading.command != GV.C_NONE:
            label += f"  [{pv.reading.command}]"
        cv2.putText(img, label, (x0, max(18, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        if pv.face is not None:
            bx, by, bw, bh = (int(v) for v in pv.face.box)
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), col, 1)
    if res.aim is not None:
        ax, ay = int(res.aim[0]), int(res.aim[1])
        cv2.circle(img, (ax, ay), 14, (0, 220, 255), 2)
        cv2.line(img, (ax - 22, ay), (ax + 22, ay), (0, 220, 255), 1)
        cv2.line(img, (ax, ay - 22), (ax, ay + 22), (0, 220, 255), 1)
    st = res.lock.get("state", PL.S_UNLOCKED) if res.lock else PL.S_UNLOCKED
    if st != PL.S_UNLOCKED:
        who = res.lock.get("name") or f"track {res.lock.get('track')}"
        top = (f"LOCKED on {who}" if st == PL.S_LOCKED
               else f"SEARCHING for {who}, {res.lock.get('unseen_s', 0):.0f} s")
        cv2.putText(img, top, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 220, 255), 2, cv2.LINE_AA)
    ev, line = res.event, ""
    if ev is not None and ev.command != GV.C_NONE:
        line = f"{ev.command} {ev.held_s:.1f}/{ev.needed_s:.1f} s"
        if ev.latched == ev.command:
            line = f"{ev.command} fired, lower your arms to use it again"
    elif res.gate is not None and res.gate.reading.reason:
        line = res.gate.reading.detail or res.gate.reading.reason
    cv2.putText(img, line[:80], (10, img.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    mem = "face model: in memory" if res.faces_loaded else "face model: released"
    cv2.putText(img, mem, (img.shape[1] - 280, img.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 200, 255) if res.faces_loaded else (150, 150, 150), 1,
                cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def make_logger(path: str, t0: float) -> Callable[[Dict[str, Any]], None]:
    """Print each event and append it to a JSONL file. Names, never numbers:
    no embedding is ever handed to this."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "a", encoding="utf-8", buffering=1)

    def log(e: Dict[str, Any]) -> None:
        rec = {"t": round(time.monotonic() - t0, 3), **e}
        f.write(json.dumps(rec, default=str) + "\n")
        kind = e.get("kind", "")
        if kind == "greet":
            print(f"[hello] {e.get('name')}")
        elif kind in ("lock", "unlock", "searching", "reacquired"):
            who = e.get("name") or f"track {e.get('track')}"
            print(f"[{kind}] {who}: {e.get('why')}")
        elif kind == "faces":
            print(f"[faces] model {e.get('state')}"
                  + (f" in {e.get('ms')} ms" if e.get("ms") is not None else "")
                  + (f": {e.get('why')}" if e.get("why") else ""))
        elif kind == "signal":
            print(f"[signal] {e.get('command')} from "
                  f"{e.get('who') or 'someone not enrolled'}: {e.get('note')} "
                  f"({e.get('sent') or 'nothing to send'})")
        elif kind in ("stats", "config"):
            pass
        else:
            print(f"[{kind}] " + ", ".join(
                f"{k}={v}" for k, v in e.items() if k != "kind"))
    return log


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Faces and hand signals on the Pi. Dry run unless --armed.")
    ap.add_argument("--source", default="",
                    help="webcam, d455, picam, or image:PATH. Named on purpose: "
                         "this never opens a camera nobody asked for")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hz", type=float, default=GV.PIPELINE_HZ,
                    help="readings per second; the dwell times are in seconds, "
                         "so a slower machine waits as long, not as many frames")
    ap.add_argument("--models", default=FI.MODEL_DIR)
    ap.add_argument("--gallery", default=FI.GALLERY_PATH)
    ap.add_argument("--min-face-px", type=float, default=FI.MIN_FACE_PX)
    ap.add_argument("--anyone", action="store_true",
                    help="take signals from anybody, for testing the signs alone")
    ap.add_argument("--console", default="",
                    help="the AMR console, e.g. http://100.91.139.105:8080")
    ap.add_argument("--token", default="")
    ap.add_argument("--armed", action="store_true",
                    help="really send commands. Needs --console")
    ap.add_argument("--gimbal", default="", metavar="PORT_OR_ENDPOINT",
                    help="point the camera at whoever is locked on. "
                         "tcp://127.0.0.1:5557 for gimbal_server.py on this "
                         "Pi, tcp://100.127.194.60:5557 for the Pi from "
                         "elsewhere, or a serial port. Do NOT also pass "
                         "--gimbal to run_tank.sh: two owners fight")
    ap.add_argument("--view", action="store_true",
                    help="show a window. Needs a screen")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="stop after this long; 0 runs until Ctrl-C")
    ap.add_argument("--enroll", default="", metavar="NAME",
                    help="add a person, then exit. Needs --consent-on-file")
    ap.add_argument("--consent-on-file", action="store_true",
                    help="you hold this person's written consent")
    ap.add_argument("--forget", default="", metavar="NAME",
                    help="remove a person from the gallery, then exit")
    ap.add_argument("--list", action="store_true",
                    help="show who is enrolled, then exit")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.list or args.forget:
        g = FI.Gallery.load(args.gallery)
        if args.forget:
            if not g.forget(args.forget):
                print(f"{args.forget!r} is not enrolled")
                return 1
            g.save(args.gallery)
            print(f"removed {args.forget!r} from {args.gallery}")
            return 0
        for n in g.names:
            print(f"  {n}: {len(g.people[n])} views, enrolled {g.enrolled[n]}")
        print(f"{len(g)} enrolled in {args.gallery}")
        return 0

    if not args.source:
        raise SystemExit("--source is required: webcam, d455, picam, or image:PATH")
    if args.armed and not args.console:
        raise SystemExit("--armed needs --console, or there is nothing to send to")
    if args.enroll and not args.consent_on_file:
        raise SystemExit(
            "--enroll stores this person's face data. Get their written "
            "consent first, then add --consent-on-file.")

    bad = FI.check_models(args.models)
    if bad:
        raise SystemExit("model files:\n  " + "\n  ".join(bad)
                         + "\nCopy models/vision/ from a machine that has it.")

    gallery = FI.Gallery.load(args.gallery)
    view = bool(args.view)
    if view:
        import cv2

    if args.enroll:
        engine = FI.OpenCvFaceEngine(args.models)
        source = open_source(args)

        def show(bgr: np.ndarray, guide: FE.EnrollGuide,
                 face: Optional[FI.Face]) -> None:
            if view:
                cv2.imshow("vision_node", draw_enroll(bgr, guide, face))
                cv2.waitKey(1)
        try:
            print(f"Enrolling {args.enroll}. Alone, about an arm's length away. "
                  f"Look straight at the camera, then roll your head slowly in "
                  f"a circle until every part of the ring is green."
                  + ("" if view else " Add --view to see the ring."))
            n = enroll(source, engine, gallery, args.enroll, on_frame=show)
        finally:
            source.close()
        if not n:
            return 1
        gallery.save(args.gallery)
        print(f"saved {n} views of {args.enroll} to {args.gallery}. No photos "
              f"were kept.")
        return 0

    if not args.anyone and len(gallery) == 0:
        print("Nobody is enrolled, so only STOP can count. Enrol with --enroll "
              "NAME --consent-on-file, or test the signs alone with --anyone.")

    pose = GD.make_pose_detector(os.path.join(args.models, FI.POSE_FILE),
                                 backend="onnx")
    source = open_source(args)
    t0 = time.monotonic()

    # ONE CLOCK for the frames, the gimbal's angle history and the AMR's yaw:
    # every one of them is compared with the others (gimbal_tracker header).
    def clock() -> float:
        return time.monotonic() - t0

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log = make_logger(os.path.join(FI.DATA_DIR, f"vision_{stamp}.jsonl"), t0)
    # The face models live in memory only while somebody needs recognising
    # (FaceScheduler). Loaded once here and released at once, so a broken
    # install fails NOW, by name, rather than at the first face.
    engine = FI.LazyFaceEngine(lambda: FI.OpenCvFaceEngine(args.models), log=log)
    engine.detect(np.zeros((64, 64, 3), np.uint8))
    engine.release("startup check")
    console = ConsoleLink(args.console, token=args.token, armed=args.armed,
                          log=log)
    yaw = aimer = None
    if args.gimbal:
        GT.GB.load_calibration(GT.CALIB_FILE)
        if args.console:
            yaw = GT.YawFeed(args.console, token=args.token, clock=clock,
                             log=log).start()
        aimer = GT.TrackerWorker(GT.open_gimbal(args.gimbal), yaw=yaw,
                                 lens=getattr(source, "lens", None),
                                 clock=clock, log=log).start()
    node = VisionNode(pose, engine, gallery, console,
                      require_identity=not args.anyone, fx=source.fx,
                      min_face_px=args.min_face_px, aimer=aimer, log=log)
    log({"kind": "config", "source": source.name, "armed": console.armed,
         "console": args.console, "anyone": args.anyone,
         "pose": pose.describe(), "faces": engine.name,
         "enrolled": gallery.names, "allowed": list(ALLOWED_COMMANDS),
         "gimbal": args.gimbal or None,
         "gimbal_limits": GT.GB.limits_source() if args.gimbal else None,
         "yaw_feed": bool(yaw),
         "lens": (None if getattr(source, "lens", None) is None
                  else vars(source.lens))})
    print(f"source {source.name}, pose {pose.name}, faces {engine.name}")
    print(f"enrolled: {', '.join(gallery.names) or 'nobody'}")
    print("ARMED: a STOP signal really cancels the AMR's goal." if console.armed
          else "DRY RUN: nothing will be sent to the AMR.")
    if aimer is not None:
        print(f"GIMBAL: {args.gimbal}. Hand flat on your chest, other arm "
              f"down, to lock on; the camera nods. Again to let go.")
        print("        AMR yaw from the console stream: "
              + ("on, turns are cancelled" if yaw else
                 "OFF (no --console), so it lags a turning AMR"))

    period = 1.0 / max(float(args.hz), 0.1)
    t_report, n_report, pose_ms, face_ms = time.monotonic(), 0, 0.0, 0.0
    try:
        while True:
            t_loop = time.monotonic()
            if args.seconds and t_loop - t0 >= args.seconds:
                break
            bgr = source.read()
            if bgr is None:
                continue
            # Stamped when the frame ARRIVED, on the shared clock. The tracker
            # subtracts the camera's own capture lag from this.
            res = node.step(bgr, clock())
            n_report += 1
            pose_ms += res.pose_ms
            face_ms += res.face_ms
            if view:
                cv2.imshow("vision_node", draw(bgr, res))
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            now = time.monotonic()
            if now - t_report >= 10.0:
                line = {"kind": "stats",
                        "hz": round(n_report / (now - t_report), 2),
                        "pose_ms": round(pose_ms / n_report, 1),
                        "face_ms": round(face_ms / n_report, 1)}
                log(line)
                print(f"[rate] {line['hz']} Hz, pose {line['pose_ms']} ms, "
                      f"faces {line['face_ms']} ms")
                t_report, n_report, pose_ms, face_ms = now, 0, 0.0, 0.0
            left = period - (time.monotonic() - t_loop)
            if left > 0.0:
                time.sleep(left)
    except KeyboardInterrupt:
        pass
    finally:
        if aimer is not None:
            aimer.close(park=True)
        if yaw is not None:
            yaw.close()
        console.close()
        source.close()
        if view:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
