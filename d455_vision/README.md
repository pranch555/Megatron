# d455_vision - hand signs, faces and follow, on the laptop first

Started 2026-11-05. The Intel RealSense D455 is plugged into the Mac so the
detection can be proved here before anything moves to the robot. Nothing in
the repo imports from this folder, and it has its own Python environment, so
it cannot disturb the driving stack or the training. It does READ the robot's
own gesture code from the repo root, unchanged, so what is tested here is what
the robot will run.

## Run it

```
cd d455_vision
.venv/bin/python live_gestures.py                  # the arm signs, live, in a window
.venv/bin/python live_gestures.py --rotate 180     # if the picture is upside down
.venv/bin/python live_gestures.py --log            # also save every reading for later study
.venv/bin/python live_gestures.py --drill          # guided accuracy test of the finger signs (45 s)
.venv/bin/python check_camera.py --webcam          # is the colour camera there
sudo .venv/bin/python check_camera.py --depth      # is depth there (asks for the Mac password)
```

In the window: `q` quits, `s` saves a picture, `r` turns the picture 180
degrees, `m` turns the mirror on and off. Pictures and logs land in
`captures/`, which git ignores.

## On the AMR: `sign_host.py` (2026-11-05)

The same signs, read by the D455 plugged into the Jetson, drive the AMR through
the robot's own `gesture_mission.py`. Start the AMR first, then the signs, in a
second terminal:

```
cd /mnt/ssd/Megatron
./run_tank.sh --lidar mid360 --drive                                   # terminal 1
/mnt/ssd/vision_venv/bin/python d455_vision/sign_host.py --dry-run     # terminal 2: read, send nothing
/mnt/ssd/vision_venv/bin/python d455_vision/sign_host.py               # then for real
```

STOP cancels (the AMR stops, IDLE), FOLLOW drives to 0.65 m short of you and
keeps doing so while you move, SCAN_AND_STORE saves the map, POINT_TO_GO drives
to where an outstretched arm points. The console's STOP and MANUAL always win.
FOLLOW and POINT need `d455_mount.json` (where the camera sits on the AMR);
without it only STOP and SCAN act. Its own environment is `/mnt/ssd/vision_venv`
(`requirements_jetson.txt`), never the AMR's `tank_venv`. `test_sign_host.py`
checks it without a camera or a robot (9 checks). CLAUDE.md 44.2.

## The four arm signs

Stand 1.5 to 4 m away, facing the camera, with your shoulders and arms in the
picture. Hold a sign until the bar fills: 0.4 s for STOP, 0.8 s for the rest.
It fires once, then you have to drop it before it can fire again.

| Sign | How |
|---|---|
| STOP | both hands up, wrists well above your shoulders |
| SCAN_AND_STORE | both arms straight out to the sides, level, like a T |
| FOLLOW | one hand up, the other arm down by your side |
| POINT_TO_GO | one arm straight out to the side, the other arm down |

## The finger signs

For when you are close, roughly inside 1.2 m, where the camera can no longer
see your shoulders. Hands are read out to roughly 1.5 m (both distances are
estimates, not measured), so the two overlap. Hold a sign up toward the
camera, palm or back of the hand facing it.

| Sign | How | Command |
|---|---|---|
| OPEN_PALM | fingers straight and pointing UP (palm raised), thumb either way | STOP |
| THUMB_UP | a fist with the thumb pointing straight up (within 35 deg) | FOLLOW |
| VICTORY | index and middle up, ring and little curled | SCAN_AND_STORE |
| FIST (tight), POINTING, THUMB_DOWN | shown on screen | nothing |

Arms and hands are read on every frame. A STOP from either wins at once;
otherwise they must agree, and if the arms say one thing and a hand another,
nothing fires and the screen says so. The rules are in `hand_signs.py`, the
table of what each sign means is `HAND_COMMANDS` at its top, and
`.venv/bin/python test_hand_signs.py` checks them (37 checks).

The white lines beside each shoulder are the rules' own thresholds. A wrist
above the top line is UP, below the bottom line is DOWN, past the upright
line is OUT. A red dot is a joint the model is unsure of, and the text at the
top says in plain words why a pose is not counting.

The rules live in `../gesture_vocab.py` and none of their numbers has been
measured on a real person yet. `--log` writes every frame's measurements, so
a pose that should count and does not can be looked at in numbers.

## Setting it up again from nothing

```
/usr/local/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The pose model, `models/yolo11s-pose.onnx` (40 MB), is not in git. It is made
from the official weights with the line in `../gesture_detector.py`'s header,
in a separate throwaway environment because it needs torch:

```
pip install ultralytics onnx onnxslim
python -c "from ultralytics import YOLO; YOLO('yolo11s-pose.pt').export(format='onnx', imgsz=640, opset=12, dynamic=False, simplify=True)"
```

The copy made 2026-11-05 used ultralytics 8.4.203, sha256
`0a051ee1cbfb077a3933c3b028cd8849c8b0efc01ee462c2466c4e5431d9bf1c`.

The hand model, `models/hand_landmarker.task` (7.8 MB), comes from Google's
model store; the curl line is in `hand_detector.py`'s header. sha256
`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

MediaPipe brings `opencv-contrib-python`, which REPLACES `opencv-python`:
both install `cv2`, and having both breaks it. `requirements.txt` lists only
the contrib one for that reason.

## What has been checked, 2026-11-05

| Check | Result |
|---|---|
| The Mac sees the camera on USB | yes, "Intel(R) RealSense(TM) Depth Camera 455", USB ID 8086:0b5c |
| USB link speed | 480 Mb/s (USB 2) on the first cable; **5 Gb/s (USB 3) on the short cable**, so the first cable was USB 2 only |
| Colour as a macOS webcam | worked, 1280x800 at 15.0 fps measured, OpenCV index 0 |
| Intel's SDK finds it / opens it without sudo | yes / no, "failed to set power state" |
| Depth with sudo | **crashes**: segmentation fault opening the camera, librealsense issue 14302 |
| The repo's ONNX pose decode against ultralytics' own decode of the same file | worst confident keypoint 0.5 px apart, on ultralytics' two sample photos |
| Pose model speed on this Mac | CoreML 36.7 ms median, CPU 93.4 ms; CoreML is the default |
| The repo's gesture tests on this Python (3.12, numpy 2.5.4) | all pass |
| The arm signs on a real person | **not yet**: needs someone in front of the camera |
| The finger sign rules | 37 checks pass on synthetic hands |
| The finger signs on a real hand | **not yet** |
| Both models live on the D455 | 14.1 fps against the camera's 15; body 35 ms, hands about 14 ms a frame |
| A held sign with every third frame lost (synthetic) | never fired in 2 s before the bridge; fires at 0.43 s with it |
| Wrist close-ups on a real pointing hand (ultralytics' zidane.jpg) | full frame found it in 0 of 15 frames, close-ups in 15 of 15, read correctly as POINTING; about 20 ms per close-up |
| Real curled fingers (that one photo) | 92 to 100 deg, against the assumed 40 to 80; the curled limit is 110 |

## Accuracy: how to measure it

`--drill` prompts each finger sign for 6 s (with 3 s warning), then prints
and saves to `captures/drill_*.txt` and `.json`: for each sign, how often a
hand was found, how often it was read right, whether it fired and when, the
top reasons it was missed, and your real finger angles. `--no-closeups` and
`--no-bridge` turn each fix off, so the same drill measures what each adds.

`replay_drill.py captures/drill_*.json` re-scores a saved drill under the
current rules, without a camera; `--as-recorded` uses the drill's own
thresholds and must reproduce its live counts (it says MATCH or MISMATCH);
`--straight 145 --curled 120 ...` tries other values on the same frames.

### The first drill, Pranav's hand, 2026-11-05 21:01

Hand found in 100% of frames for every sign, so finding the hand was not the
problem; the assumed finger angles were. Read right, live with the assumed
thresholds, then replayed on the same frames with thresholds set from them:

| Sign | Live | Replayed with the new thresholds | What was wrong |
|---|---|---|---|
| OPEN_PALM | 62% | 100% | straight fingers read 150 to 152 deg, on the 150 limit |
| THUMB_UP | 4% | 92% | the ring finger, hidden in a sideways fist, read 112 to 134 deg |
| VICTORY | 100% | 100% | - |
| FIST | 10% | 100% | the tucked thumb sat 0.47 palms out, past the 0.40 limit |
| hands down | 100% | (not replayable) | - |

The replayed column is scored on the frames that chose the thresholds, so it
is an upper bound; the next drill is the real number.

### The second drill, 21:08, on frames the thresholds had never seen

| Sign | Read right | Fired |
|---|---|---|
| OPEN_PALM | 100% | STOP at 0.4 s, the dwell itself |
| THUMB_UP | 74% | FOLLOW; misses were the thumb 0.61 to 0.67 palms out, inside the band |
| VICTORY | 100% | SCAN_AND_STORE |
| FIST | 100% | nothing (right) |
| hands down | 86% | **a false STOP**: a relaxed hanging hand read as OPEN_PALM |

So: the thumb limits moved to 0.58 / 0.60 (both drills together; thumbs-up
then replays at 98% and 96%), and an open palm must now be RAISED, fingers
within 60 deg of up, because a hand hanging at your side points down. The
60 is assumed; the drill now keeps the hands-down frames and the hand's
direction, so the third drill measures both.

### The third drill, 21:15

| Sign | Read right | Notes |
|---|---|---|
| OPEN_PALM | 0% | no hand found in any frame; STOP then fired 0.5 s after the step ended |
| THUMB_UP | 88% | misses read as FIST: thumb plainly up (17 to 21 deg) but only 0.52 palms out |
| VICTORY | 100% | |
| FIST | 100% | |
| hands down | 100% | the raised-palm rule held (hanging hand 79 to 102 deg from up); a STOP fired 0.12 s in, while lowering the hand from the fist |

Two changes followed. Thumbs-up is now decided by the thumb's DIRECTION
(within 35 deg of up, a refused band to 45, otherwise FIST), because its
distance drifted from drill to drill and overlapped the fist's, while its
direction never did (thumbs-up at most 38, 27, 22 deg; fist at least 38, 88,
110). Replayed: thumbs-up 94%, 98%, 100% on the three drills. And the drill
itself now waits until it sees you, saves one picture per step
(`captures/drill_<stamp>_<n>_<SIGN>.jpg`) and says what each fire came from,
because the open-palm 0% and both stray STOPs could not be explained from
what it had kept.

### The fourth drill, 21:27

| Sign | Read right | Fired |
|---|---|---|
| OPEN_PALM | 100% (raised: hand 4 to 9 deg from up) | STOP, from the hand |
| THUMB_UP | 88% | FOLLOW, from the hand |
| VICTORY | 100% | SCAN_AND_STORE, from the hand |
| FIST | 64%, Pranav was not looking at the camera | nothing (right) |
| hands down | 100%, nothing fired | nothing (right) |

What was still wrong, in Pranav's words, was the no-sign step: his hand,
resting loosely closed at his chest, was LABELLED "FIST" on half the frames.
It commanded nothing, but a label on a hand at rest looks like a
misdetection. A resting hand's least-curled finger measured 116 to 132 deg,
a real fist's 56 to 77, so FIST now needs every finger at or under 95 deg.
Replayed: real fists unchanged (100%, 100%, 98%), and the resting hand reads
as no sign on all 50 frames. Replaying with the old
thresholds reproduced THUMB_UP, VICTORY and FIST exactly and OPEN_PALM to 2
of 42 frames, which were 0.1 deg rounding on the 150 line (files now keep
0.01 deg).

## Things that will bite

1. **macOS needs sudo for depth.** Intel's SDK cannot open the camera on macOS
   12 and later without root. This is a Mac rule, not a camera fault; on the
   Jetson or the Pi a udev rule removes it.

2. **The camera is on USB 2.** Only low resolution and frame rate modes exist
   there; colour at full size measured 15 fps. It stayed USB 2 after moving
   ports, so suspect the cable: use the one from the D455 box, and push the
   plug in firmly in one quick move.

3. **After a replug macOS may show the camera's depth output instead of its
   colour output.** It did at 17:38: the list said "Depth Camera 455 Depth"
   where it had said "RGB", the picture was the infrared projector's dots, and
   the viewer found no colour camera. Unplug it and try another port, the
   dock first, where colour worked.

4. **Intel's SDK crashes on this Mac, so there is no depth here.** Under sudo
   it finds the camera and then dies with a segmentation fault the moment it
   opens it, on USB 2 and on USB 3 (2026-11-05). This matches librealsense
   issue 14302 (a D455 on Apple Silicon crashing while setting up its IMU,
   with or without root, on 2.56.5 and 2.57.3, no fix yet). Colour for the
   signs comes from the webcam route, which does not use the SDK. Depth will
   come on the robot, where the SDK runs on Linux.

5. **The camera index is not the name list's order.** ffmpeg listed the D455
   as device 1, but in OpenCV device 1 was the FaceTime camera, and the first
   check passed on the wrong camera. `d455_camera.py` finds the D455 by the one
   thing only it does, deliver 1280x800.

6. **The repo's ULTRALYTICS backend swaps red and blue.** `gesture_detector.py`
   and `box_detector.py` hand ultralytics RGB where it expects BGR, which put
   one wrist 108 px off in the check above. The robot uses the ONNX backend,
   which is correct, so nothing running today is affected; the ultralytics one
   is only for comparisons, and a comparison against it would blame the wrong
   side. Not fixed here because it is robot code outside this folder.

## Does follow need training?

No. The driving model already drives to a goal point, and that is all following
needs. The design is already in the repo root: `gesture_mission.py` FOLLOW
re-sends a "go to" point a set distance short of the person, stops when the
person is lost, and obeys STOP from any state; `point_to_go.py` turns a
pointing arm plus depth into a place on the floor. This folder proves the
detection half first.
